pub(crate) mod attention;
pub(crate) mod prefill;
mod swiglu;
use crate::metal_error;
use safetensors::Dtype;
use std::ffi::{c_char, c_void};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

/// Process and GPU memory telemetry reported directly from macOS Mach/Metal APIs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MemoryStats {
    /// Current physical memory footprint (`task_vm_info.phys_footprint`, matches Activity Monitor).
    pub phys_footprint_bytes: u64,
    /// Lifetime peak physical memory footprint (`task_vm_info.ledger_phys_footprint_peak`).
    pub phys_footprint_peak_bytes: u64,
    /// Lifetime peak resident set size (`rusage.ru_maxrss`).
    pub rss_peak_bytes: u64,
    /// Live Metal GPU allocated memory (`MTLDevice.currentAllocatedSize`).
    pub metal_allocated_bytes: u64,
}

impl MemoryStats {
    pub fn current_process() -> Self {
        let mut s = Self::default();
        // SAFETY: passing NULL handle skips Metal device query and reads Mach/rusage only.
        unsafe {
            emlx_memory_stats(
                ptr::null_mut(),
                &mut s.phys_footprint_bytes,
                &mut s.phys_footprint_peak_bytes,
                &mut s.rss_peak_bytes,
                &mut s.metal_allocated_bytes,
            );
        }
        s
    }
}

pub(crate) struct Linear {
    handle: NonNull<c_void>,
    scratch: std::cell::RefCell<attention::RoutedScratch>,
}

/// A branch-free maximum over absolute bit patterns lets LLVM vectorize
/// validation of long rows. All NaNs sort above infinity, including sNaNs.
pub(crate) fn all_finite(values: &[f32]) -> bool {
    values.iter().map(|x| x.to_bits() & 0x7fff_ffff).fold(0, u32::max) < f32::INFINITY.to_bits()
}

/// A read-only packed Metal buffer (or sub-allocated slab slice) owned by one
/// checkpoint/cache entry. Borrows last through synchronous completion.
#[derive(Debug)]
pub(crate) struct Packed {
    pub(crate) handle: NonNull<c_void>,
    pub bytes: usize,
    pub offset: usize,
    pub gpu_addr: u64,
    pub quant: Option<(crate::quant::QuantFormat, f32)>,
    pub expanded_g64: bool,
    owned: bool,
}

impl Drop for Packed {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: this is the unique owner of the retained buffer.
            unsafe { emlx_drop_weights(self.handle.as_ptr()) };
        }
    }
}

/// A shared-storage Metal slab buffer backing many fixed-size expert slices so
/// `useResources` binds O(slabs) buffers instead of tens of thousands of planes.
#[derive(Debug)]
pub(crate) struct Slab {
    handle: NonNull<c_void>,
    contents: NonNull<u8>,
    pub bytes: usize,
    pub gpu_addr: u64,
}

// SAFETY: shared-storage MTLBuffer handles and base pointers are immutable once
// allocated; disjoint slices are written exclusively by the owner of each slice.
unsafe impl Send for Slab {}
unsafe impl Sync for Slab {}

impl Slab {
    pub(crate) fn handle_ptr(&self) -> *mut c_void { self.handle.as_ptr() }
}

impl Drop for Slab {
    fn drop(&mut self) {
        // SAFETY: last Arc<Slab> owner releases the retained MTLBuffer.
        unsafe { emlx_drop_weights(self.handle.as_ptr()) };
    }
}

/// Returned to the pool when a slab-backed `ExpertBuffer` is dropped rather
/// than immediately recycled during eviction.
pub(crate) type FreeSlabSlices = Arc<Mutex<Vec<(usize, usize, usize)>>>;

/// A single-owner allocation while being filled, immutable once published.
/// The synchronous projection APIs borrow the buffer through completion.
#[derive(Debug)]
pub(crate) struct ExpertBuffer {
    packed: Packed,
    contents: NonNull<u8>,
    slab: Option<(Arc<Slab>, usize, FreeSlabSlices)>,
}

// SAFETY: shared-storage MTLBuffers can be retained, filled and released on
// different threads. Ownership moves via a channel, never with a live borrow.
unsafe impl Send for ExpertBuffer {}

impl Drop for ExpertBuffer {
    fn drop(&mut self) {
        if let Some((_, slab_id, free)) = self.slab.take() {
            if let Ok(mut guard) = free.lock() {
                guard.push((slab_id, self.packed.offset, self.packed.bytes));
            }
        }
    }
}

impl ExpertBuffer {
    pub(crate) fn from_slab(slab: Arc<Slab>, slab_id: usize, offset: usize, bytes: usize,
                            free: FreeSlabSlices) -> Self {
        assert!(offset.checked_add(bytes).is_some_and(|end| end <= slab.bytes));
        // SAFETY: offset + bytes <= slab.bytes; slice is exclusively owned.
        let ptr = unsafe { NonNull::new_unchecked(slab.contents.as_ptr().add(offset)) };
        let packed = Packed {
            handle: slab.handle,
            bytes,
            offset,
            gpu_addr: slab.gpu_addr.saturating_add(offset as u64),
            quant: None,
            expanded_g64: false,
            owned: false,
        };
        Self { packed, contents: ptr, slab: Some((slab, slab_id, free)) }
    }

    pub(crate) fn is_slabbed(&self) -> bool { self.slab.is_some() }

    pub(crate) fn slab_id(&self) -> Option<usize> { self.slab.as_ref().map(|(_, id, _)| *id) }

    pub(crate) fn packed(&self) -> &Packed { &self.packed }

    pub(crate) fn pack_lanes(&mut self, weights: usize) {
        let data = &self.bytes()[..weights];
        assert!(data.len().is_multiple_of(128));
        // Native sequential uint4 layout matches SafeTensors directly; no CPU repacking needed.
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: the retained buffer owns this initialized range; reads only.
        unsafe { std::slice::from_raw_parts(self.contents.as_ptr(), self.packed.bytes) }
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: fresh or exclusively reclaimed shared storage. No commands
        // outlive their borrow and no immutable holder can overlap this write.
        unsafe { std::slice::from_raw_parts_mut(self.contents.as_ptr(), self.packed.bytes) }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Affine<'a> {
    pub bits: usize,
    pub group: usize,
    pub dtype: Dtype,
    pub scales: &'a [u8],
    pub biases: &'a [u8],
}

impl Affine<'_> {
    pub(crate) fn lane_packed(self, width: usize) -> bool {
        self.bits == 4 && self.group == 64 && self.dtype == Dtype::BF16 && width.is_multiple_of(256)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Input<'a> {
    Host(&'a [f32]),
    /// Consume SiLU(scale * previous projection) directly from staging.
    ScaledSilu { width: usize, scale: f32 },
}

pub(crate) struct Projection<'a> {
    pub x: Input<'a>,
    pub packed: Option<&'a Packed>,
    pub rows: usize,
    pub dtype: Dtype,
    pub data: &'a [u8],
    pub affine: Option<Affine<'a>>,
}

// Shared by the bridge and both kernels. Strides are in bytes per row.
#[repr(C)]
#[derive(Clone, Copy)]
struct Layout {
    cols: u32,
    bits: u32,
    group: u32,
    format: u32,
    weight_stride: usize,
    param_stride: usize,
    silu_scale: f32,
    lane_tile: u32,
    quant_fmt: u32,
    tensor_scale: f32,
}

impl Layout {
    fn checked(
        cols: usize,
        rows: usize,
        dtype: Dtype,
        bytes: usize,
        affine: Option<Affine<'_>>,
    ) -> Result<Self, String> {
        if cols == 0 || rows == 0 || cols > u32::MAX as usize {
            return Err(format!("invalid linear shape [{rows}, {cols}]"));
        }
        let (format, size) = match affine.map_or(dtype, |a| a.dtype) {
            Dtype::F32 => (0, 4),
            Dtype::F16 => (1, 2),
            Dtype::BF16 => (2, 2),
            other => return Err(format!("unsupported linear float dtype {other:?}")),
        };
        let (bits, group, weight_stride, param_stride) = if let Some(a) = affine {
            if dtype != Dtype::U32 || !matches!(a.bits, 2 | 3 | 4 | 5 | 6 | 8) {
                return Err("expected U32 affine weights with 2, 3, 4, 5, 6 or 8 bits".into());
            }
            // cols fits u32, so row sizes fit usize on Apple Silicon. MLX
            // stores a whole number of words and parameter groups per row.
            let row_bits = cols * a.bits;
            if !row_bits.is_multiple_of(32) || a.group == 0 || !cols.is_multiple_of(a.group) {
                return Err("affine rows must contain complete U32 words and groups".into());
            }
            let stride = cols / a.group * size;
            if rows.checked_mul(stride) != Some(a.scales.len()) || a.scales.len() != a.biases.len() {
                return Err("affine scale or bias length does not match the groups".into());
            }
            (a.bits, a.group, row_bits / 8, stride)
        } else {
            (0, 0, cols * size, 0)
        };
        if rows.checked_mul(weight_stride) != Some(bytes) {
            return Err(format!("weight length does not match [{rows}, {cols}]"));
        }
        Ok(Self {
            cols: cols as u32,
            bits: bits as u32,
            group: group as u32,
            format,
            weight_stride,
            param_stride,
            silu_scale: 0.,
            lane_tile: 0,
            quant_fmt: 0,
            tensor_scale: 1.0,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NativeProjection {
    layout: Layout,
    rows: usize,
    x: *const f32,
    data: *const u8,
    scales: *const u8,
    biases: *const u8,
    output: *mut f32,
    packed: *mut c_void,
    packed_offset: usize,
}

impl NativeProjection {
    pub(crate) const fn zeroed() -> Self {
        Self {
            layout: Layout {
                cols: 0, bits: 0, group: 0, format: 0,
                weight_stride: 0, param_stride: 0, silu_scale: 0.0, lane_tile: 0,
                quant_fmt: 0, tensor_scale: 1.0,
            },
            rows: 0, x: ptr::null(), data: ptr::null(), scales: ptr::null(), biases: ptr::null(),
            output: ptr::null_mut(), packed: ptr::null_mut(), packed_offset: 0,
        }
    }

    pub(crate) fn matrix(m: &crate::checkpoint::Matrix<'_>) -> Result<Self, String> {
        if let Some((fmt, tensor_scale)) = m.quant {
            return Ok(Self {
                layout: Layout {
                    cols: u32::try_from(m.width).map_err(|_| "quant cols overflow")?,
                    bits: 0,
                    group: 0,
                    format: 0,
                    weight_stride: 0,
                    param_stride: 0,
                    silu_scale: 0.0,
                    lane_tile: 0,
                    quant_fmt: 1 + (fmt as u32),
                    tensor_scale,
                },
                rows: m.rows,
                x: ptr::null(),
                data: m.data.as_ptr(),
                scales: ptr::null(),
                biases: ptr::null(),
                output: ptr::null_mut(),
                packed: m.packed.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
                packed_offset: m.packed.map_or(0, |p| p.offset),
            });
        }
        let mut layout = Layout::checked(m.width, m.rows, m.dtype, m.data.len(), m.affine)?;
        if m.packed.is_some_and(|p| p.expanded_g64) {
            layout.group = 64;
            layout.param_stride *= 2;
        }
        Ok(Self {
            layout,
            rows: m.rows, x: ptr::null(), data: m.data.as_ptr(),
            scales: m.affine.map_or(ptr::null(), |a| a.scales.as_ptr()),
            biases: m.affine.map_or(ptr::null(), |a| a.biases.as_ptr()),
            output: ptr::null_mut(),
            packed: m.packed.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
            packed_offset: m.packed.map_or(0, |p| p.offset),
        })
    }

    pub(crate) fn is_packed(&self) -> bool {
        !self.packed.is_null()
    }
}

unsafe extern "C" {
    fn emlx_expert_storage(handle: *mut c_void, weights: usize, params: usize,
        bytes: usize, data: *mut *mut u8) -> *mut c_void;
    fn emlx_slab_alloc(handle: *mut c_void, bytes: usize, data: *mut *mut u8,
        gpu_addr: *mut u64) -> *mut c_void;
    fn emlx_packed_gpu_addr(buffer: *mut c_void) -> u64;
    fn emlx_pack_weights(handle: *mut c_void, weights: *const u8, bytes: usize,
        scales: *const u8, biases: *const u8, params: usize, budget: usize, used: *mut usize,
        lanes: bool) -> *mut c_void;
    fn emlx_wrap_readonly(handle: *mut c_void, ptr: *const u8, bytes: usize,
        offset_out: *mut usize) -> *mut c_void;
    fn emlx_drop_weights(buffer: *mut c_void);
    fn emlx_linear_create(source: *const c_char, error: *mut c_char, capacity: usize) -> *mut c_void;
    fn emlx_linear_apply_many(
        handle: *mut c_void,
        jobs: *const NativeProjection,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_linear_waits(handle: *mut c_void) -> u64;
    fn emlx_linear_greedy(handle: *mut c_void, job: *const NativeProjection, inputs: *const *const f32,
        count: usize, tokens: *mut u32, submitted: *mut bool, error: *mut c_char, capacity: usize) -> bool;
    fn emlx_linear_apply_batch(
        handle: *mut c_void,
        jobs: *const NativeProjection,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_linear_batched_dispatches(handle: *mut c_void) -> u64;
    fn emlx_linear_destroy(handle: *mut c_void);
    fn emlx_linear_set_act_quant(handle: *mut c_void, mode: u32);
    fn emlx_clone_buffers(handle: *mut c_void, bufs: *const *mut c_void, count: usize) -> *mut c_void;
    fn emlx_restore_buffers(
        handle: *mut c_void,
        snapshot: *mut c_void,
        dst_bufs: *const *mut c_void,
        count: usize,
    ) -> bool;
    fn emlx_drop_snapshot(snapshot: *mut c_void);
    fn emlx_memory_stats(
        handle: *mut c_void,
        phys_cur: *mut u64,
        phys_peak: *mut u64,
        rss_peak: *mut u64,
        metal_cur: *mut u64,
    );
}

pub(crate) struct BufferSnapshot {
    handle: *mut c_void,
}

impl Drop for BufferSnapshot {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: unique owner of retained NSArray<id<MTLBuffer>>.
            unsafe { emlx_drop_snapshot(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

impl Linear {
    pub(crate) fn set_act_quant(&self, mode: crate::quant::ActQuantMode) {
        // SAFETY: `self.handle` is a live `EmlxLinear *`.
        unsafe { emlx_linear_set_act_quant(self.handle.as_ptr(), mode as u32) };
    }

    pub(crate) fn upload_quant_packed(
        &self,
        bytes: &[u8],
        fmt: crate::quant::QuantFormat,
        tensor_scale: f32,
    ) -> Option<Packed> {
        let mut error = [0u8; 256];
        // SAFETY: `bytes` stays live across the synchronous GPU upload.
        let handle = unsafe {
            crate::quant::emlx_quant_upload_raw(
                self.handle.as_ptr(),
                bytes.as_ptr(),
                bytes.len(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        NonNull::new(handle).map(|h| Packed {
            handle: h,
            bytes: bytes.len(),
            offset: 0,
            gpu_addr: 0,
            quant: Some((fmt, tensor_scale)),
            expanded_g64: false,
            owned: true,
        })
    }

    pub(crate) fn clone_buffers(&self, bufs: &[*mut c_void]) -> Option<BufferSnapshot> {
        if bufs.is_empty() || bufs.iter().any(|p| p.is_null()) {
            return None;
        }
        // SAFETY: `self.handle` is live and every element of `bufs` is a valid retained MTLBuffer.
        let handle = unsafe { emlx_clone_buffers(self.handle.as_ptr(), bufs.as_ptr(), bufs.len()) };
        (!handle.is_null()).then_some(BufferSnapshot { handle })
    }

    pub(crate) fn restore_buffers(&self, snap: &BufferSnapshot, dsts: &[*mut c_void]) -> bool {
        if snap.handle.is_null() || dsts.is_empty() || dsts.iter().any(|p| p.is_null()) {
            return false;
        }
        // SAFETY: `snap.handle` and `dsts` are valid Metal objects; synchronous blit completes before return.
        unsafe { emlx_restore_buffers(self.handle.as_ptr(), snap.handle, dsts.as_ptr(), dsts.len()) }
    }

    pub(crate) fn memory_stats(&self) -> MemoryStats {
        let mut s = MemoryStats::default();
        // SAFETY: `self.handle` is a live `EmlxLinear *` for the duration of `&self`.
        unsafe {
            emlx_memory_stats(
                self.handle.as_ptr(),
                &mut s.phys_footprint_bytes,
                &mut s.phys_footprint_peak_bytes,
                &mut s.rss_peak_bytes,
                &mut s.metal_allocated_bytes,
            );
        }
        s
    }
    pub(crate) fn new() -> Result<Self, String> {
        const SOURCE: &str = concat!(include_str!("../native/linear.metal"), "\n",
            include_str!("../native/attention.metal"), "\n", include_str!("../native/hyper.metal"), "\n",
            include_str!("../native/resident_moe.metal"), "\n", include_str!("../native/quant.metal"), "\n",
            include_str!("../native/dflash2.metal"), "\n", include_str!("../native/prefill.metal"), "\n",
            include_str!("../native/muse_glimmer.metal"), "\n", include_str!("../native/mistral5.metal"), "\n", include_str!("../native/qwen35.metal"), "\0");
        let mut error = [0_u8; 4096];
        // SAFETY: the source is NUL-terminated and the error buffer is writable.
        let handle = unsafe {
            emlx_linear_create(SOURCE.as_ptr().cast(), error.as_mut_ptr().cast(), error.len())
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| metal_error(&error))?,
            scratch: std::cell::RefCell::new(attention::RoutedScratch::default()),
        })
    }

    pub(crate) fn routed_selected_buf(&self) -> std::cell::Ref<'_, [u32]> {
        std::cell::Ref::map(self.scratch.borrow(), |s| s.selected_buf())
    }

    pub(crate) fn alloc_slab(&self, bytes: usize) -> Option<Arc<Slab>> {
        if bytes == 0 || bytes > isize::MAX as usize { return None; }
        let mut data = ptr::null_mut();
        let mut gpu_addr = 0u64;
        // SAFETY: bridge returns a retained shared MTLBuffer and its base address.
        let handle = unsafe { emlx_slab_alloc(self.handle.as_ptr(), bytes, &mut data, &mut gpu_addr) };
        let handle = NonNull::new(handle)?;
        let contents = NonNull::new(data)?;
        if gpu_addr == 0 {
            unsafe { emlx_drop_weights(handle.as_ptr()) };
            return None;
        }
        Some(Arc::new(Slab { handle, contents, bytes, gpu_addr }))
    }

    fn packed_storage(&self, weights: usize, params: usize) -> Option<(Packed, NonNull<u8>)> {
        let bytes = weights.checked_add(params.checked_mul(2)?)?;
        if weights == 0 || bytes > isize::MAX as usize { return None; }
        let mut data = ptr::null_mut();
        // SAFETY: the bridge returns a retained, zero-initialized shared
        // buffer and its contents only for an exact, padding-free layout.
        let handle = unsafe { emlx_expert_storage(self.handle.as_ptr(), weights, params, bytes, &mut data) };
        let handle = NonNull::new(handle)?;
        let gpu_addr = unsafe { emlx_packed_gpu_addr(handle.as_ptr()) };
        let packed = Packed { handle, bytes, offset: 0, gpu_addr, quant: None, expanded_g64: false, owned: true };
        Some((packed, NonNull::new(data)?))
    }

    pub(crate) fn expert_storage(&self, weights: usize, params: usize) -> Option<ExpertBuffer> {
        let (packed, contents) = self.packed_storage(weights, params)?;
        Some(ExpertBuffer { packed, contents, slab: None })
    }

    /// Fill a padding-free shared Metal allocation directly from the three SafeTensors planes.
    pub(crate) fn pack_from_files(&self, weights: usize, params: usize,
        sources: [(&std::fs::File, u64); 3]) -> std::io::Result<Option<Packed>>
    {
        use std::os::unix::fs::FileExt;
        let Some((packed, data)) = self.packed_storage(weights, params) else { return Ok(None) };
        // SAFETY: this new, initialized buffer is exclusively owned until all reads finish.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_ptr(), packed.bytes) };
        let (w, rest) = bytes.split_at_mut(weights);
        let (s, b) = rest.split_at_mut(params);
        for ((file, offset), plane) in sources.into_iter().zip([w, s, b]) {
            if plane.len() <= 16 << 20 {
                file.read_exact_at(plane, offset)?;
                continue;
            }
            // Keep at most four independent file reads in flight for large dense matrices.
            let chunk = plane.len().div_ceil(4);
            std::thread::scope(|scope| -> std::io::Result<()> {
                let mut reads = Vec::new();
                for (i, dst) in plane.chunks_mut(chunk).enumerate() {
                    let start = offset + (i * chunk) as u64;
                    reads.push(std::thread::Builder::new().spawn_scoped(scope, move || file.read_exact_at(dst, start))?);
                }
                for read in reads { read.join().expect("weight reader panicked")?; }
                Ok(())
            })?;
        }
        Ok(Some(packed))
    }

    pub(crate) fn pack(&self, width: usize, data: &[u8], affine: Option<Affine<'_>>, budget: usize) -> Option<Packed> {
        let (scales, biases) = affine.map_or((&[][..], &[][..]), |q| (q.scales, q.biases));
        if data.is_empty() || data.len() > budget || scales.len() != biases.len() { return None; }
        // Bit-exact promotion of 8-bit group-128 BF16 affine weights (e.g. Qwen4 oQ4e
        // shared_expert) into 8-bit group-64 layout by duplicating each BF16 scale/bias pair.
        // Enables vectorized 8-bit SIMD, Resident GPU MoE, and batched prefill with zero precision loss.
        let promote_g128 = affine.is_some_and(|q| {
            q.bits == 8
                && q.group == 128
                && q.dtype == Dtype::BF16
                && width > 0
                && width <= 32_768
                && width.is_multiple_of(128)
                && data.len() / width <= 32_768
                && scales.len().is_multiple_of(2)
        });
        let (exp_scales, exp_biases);
        let (s_slice, b_slice, expanded_g64) = if promote_g128 {
            let mut es = Vec::with_capacity(scales.len() * 2);
            for ch in scales.chunks_exact(2) {
                es.extend_from_slice(ch);
                es.extend_from_slice(ch);
            }
            let mut eb = Vec::with_capacity(biases.len() * 2);
            for ch in biases.chunks_exact(2) {
                eb.extend_from_slice(ch);
                eb.extend_from_slice(ch);
            }
            exp_scales = es;
            exp_biases = eb;
            (exp_scales.as_slice(), exp_biases.as_slice(), true)
        } else {
            (scales, biases, false)
        };
        let lanes = affine.is_some_and(|q| q.lane_packed(width));
        let mut bytes = 0;
        // SAFETY: source slices cover all requested bytes. The bridge checks
        // alignment and capacity and copies the slices before returning.
        let handle = unsafe { emlx_pack_weights(self.handle.as_ptr(), data.as_ptr(), data.len(),
            s_slice.as_ptr(), b_slice.as_ptr(), s_slice.len(), budget, &mut bytes, lanes) };
        NonNull::new(handle).map(|handle| {
            let gpu_addr = unsafe { emlx_packed_gpu_addr(handle.as_ptr()) };
            Packed { handle, bytes, offset: 0, gpu_addr, quant: None, expanded_g64, owned: true }
        })
    }

    /// Wrap an immutable memory-mapped byte slice in a zero-copy Metal buffer.
    ///
    /// # Safety
    /// The underlying memory mapping containing `data` must stay mapped and
    /// unmodified until the returned `Packed` buffer is dropped.
    pub(crate) unsafe fn wrap_readonly(&self, data: &[u8]) -> Option<Packed> {
        if data.is_empty() { return None; }
        let mut offset = 0usize;
        let handle = unsafe {
            emlx_wrap_readonly(self.handle.as_ptr(), data.as_ptr(), data.len(), &mut offset)
        };
        NonNull::new(handle).map(|handle| {
            let gpu_addr = unsafe { emlx_packed_gpu_addr(handle.as_ptr()) };
            Packed { handle, bytes: data.len(), offset, gpu_addr, quant: None, expanded_g64: false, owned: true }
        })
    }

    #[cfg(test)]
    fn apply(
        &self,
        x: &[f32],
        rows: usize,
        dtype: Dtype,
        data: &[u8],
        affine: Option<Affine<'_>>,
    ) -> Result<Vec<f32>, String> {
        let mut output = self.apply_many(&[Projection {
            x: Input::Host(x),
            packed: None,
            rows,
            dtype,
            data,
            affine,
        }])?;
        Ok(output.remove(0))
    }

    pub(crate) fn handle_ptr(&self) -> *mut c_void {
        self.handle.as_ptr()
    }

    /// Number of actual synchronous Metal waits, including failed submissions.
    pub(crate) fn waits(&self) -> u64 {
        // SAFETY: the retained handle remains valid for the lifetime of self.
        unsafe { emlx_linear_waits(self.handle.as_ptr()) }
    }

    /// Actual submitted dispatches sharing a matrix across two or more inputs.
    pub(crate) fn batched_dispatches(&self) -> u64 {
        // SAFETY: the retained handle remains valid for the lifetime of self.
        unsafe { emlx_linear_batched_dispatches(self.handle.as_ptr()) }
    }

    pub(crate) fn greedy(&self, m: &crate::checkpoint::Matrix<'_>, xs: &[&[f32]]) -> Result<Vec<u32>, String> {
        if !(1..=4_194_304).contains(&m.rows) || !(1..=attention::MAX_ROUTED_ROWS).contains(&xs.len()) ||
            xs.len() > 4_194_304 / m.rows ||
            xs.iter().any(|x| x.len() != m.width || !all_finite(x)) {
            return Err("invalid greedy head dimensions or input".into());
        }
        if m.packed.is_some() {
            let job = NativeProjection::matrix(m)?;
            let inputs: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut ids = vec![0; xs.len()];
            let mut submitted = false;
            let mut error = [0_u8; 4096];
            // SAFETY: all inputs have the checked matrix width and remain borrowed
            // through the wait. The bridge writes exactly one ID per input on success.
            let ok = unsafe { emlx_linear_greedy(self.handle.as_ptr(), &job, inputs.as_ptr(), xs.len(),
                ids.as_mut_ptr(), &mut submitted, error.as_mut_ptr().cast(), error.len()) };
            if !ok { return Err(metal_error(&error)); }
            if submitted { return Ok(ids); }
        }
        // Staged linear jobs retain their eight-input cap even when the
        // packed vocabulary projection can consume the whole window.
        let mut ids = Vec::with_capacity(xs.len());
        for tile in xs.chunks(8) {
            for row in self.apply_batch(tile, m.packed, m.rows, m.dtype, m.data, m.affine)? {
                ids.push(crate::greedy_token(&row)?);
            }
        }
        Ok(ids)
    }

    /// Project up to eight equal-width inputs against one shared matrix. Each
    /// row fragment stages the weights and affine parameters only once. Empty
    /// groups do not submit; callers must split groups larger than eight.
    pub(crate) fn apply_batch(
        &self,
        inputs: &[&[f32]],
        packed: Option<&Packed>,
        rows: usize,
        dtype: Dtype,
        data: &[u8],
        affine: Option<Affine<'_>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if inputs.len() > 8 {
            return Err("shared linear batch supports at most eight inputs".into());
        }
        if let Some(first) = inputs.first() {
            if inputs.iter().any(|x| x.len() != first.len()) {
                return Err("shared linear inputs must have equal widths".into());
            }
        }
        let jobs: Vec<_> = inputs.iter().map(|x| Projection {
            x: Input::Host(x), packed, rows, dtype, data, affine,
        }).collect();
        self.apply_projections(&jobs, true)
    }

    /// Submit projections in order, sharing bounded staging batches. Adjacent
    /// independent host inputs with identical matrix descriptors share a grid
    /// (up to eight inputs, reduced when necessary to fit one staged row).
    /// A scaled SiLU input fuses the activation into the preceding job's output;
    /// neither the producer nor the dependent input joins a shared grid.
    /// An input plus one row (including affine parameters and alignment) must
    /// fit the 32 MiB staging arena. Empty groups do not submit or wait.
    pub(crate) fn apply_many(&self, jobs: &[Projection<'_>]) -> Result<Vec<Vec<f32>>, String> {
        self.apply_projections(jobs, false)
    }

    fn apply_projections(&self, jobs: &[Projection<'_>], shared: bool) -> Result<Vec<Vec<f32>>, String> {
        let mut native: Vec<NativeProjection> = Vec::new();
        native
            .try_reserve_exact(jobs.len())
            .map_err(|e| e.to_string())?;
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(jobs.len())
            .map_err(|e| e.to_string())?;
        // Validate every job before submitting any work. All output allocations
        // also finish before the bridge can touch their stable backing storage.
        for (index, job) in jobs.iter().enumerate() {
            let (cols, x) = match job.x {
                Input::Host(x) => {
                    if !all_finite(x) {
                        return Err(format!("projection {index}: linear input must be finite"));
                    }
                    (x.len(), x.as_ptr())
                }
                Input::ScaledSilu { width, scale } => {
                    let producer = native.last_mut().ok_or("SiLU input requires a preceding projection")?;
                    if producer.rows != width || !scale.is_finite() || scale <= 0. {
                        return Err(format!("projection {index}: invalid SiLU width or scale"));
                    }
                    producer.layout.silu_scale = scale;
                    // Across a staging split the preceding result has already
                    // been copied to this allocation before the next batch.
                    (width, producer.output.cast_const())
                }
            };
            let mut layout = Layout::checked(
                cols, job.rows, job.dtype, job.data.len(), job.affine,
            )
            .map_err(|e| format!("projection {index}: {e}"))?;
            if let Some((fmt, tensor_scale)) = job.packed.and_then(|p| p.quant) {
                layout.quant_fmt = 1 + (fmt as u32);
                layout.tensor_scale = tensor_scale;
            } else if job.packed.is_some_and(|p| p.expanded_g64) {
                layout.group = 64;
                layout.param_stride *= 2;
            }
            let mut output = Vec::new();
            output.try_reserve_exact(job.rows).map_err(|e| e.to_string())?;
            output.resize(job.rows, 0.);
            native.push(NativeProjection {
                layout,
                rows: job.rows,
                x,
                data: job.data.as_ptr(),
                scales: job.affine.map_or(ptr::null(), |a| a.scales.as_ptr()),
                biases: job.affine.map_or(ptr::null(), |a| a.biases.as_ptr()),
                output: output.as_mut_ptr(),
                packed: job.packed.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
                packed_offset: job.packed.map_or(0, |p| p.offset),
            });
            outputs.push(output);
        }
        if jobs.is_empty() {
            return Ok(outputs);
        }
        let mut error = [0_u8; 4096];
        // SAFETY: Layout checked every row stride and slice length. The bridge
        // only reads parameters for affine weights, writes to distinct output
        // allocations, and completes all submitted work before returning.
        let ok = unsafe {
            let apply = if shared { emlx_linear_apply_batch } else { emlx_linear_apply_many };
            apply(
                self.handle.as_ptr(),
                native.as_ptr(),
                native.len(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        if !outputs.iter().all(|row| all_finite(row)) {
            return Err("non-finite linear result".into());
        }
        Ok(outputs)
    }
}

impl Drop for Linear {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the retained bridge handle.
        unsafe { emlx_linear_destroy(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    const FLOATS: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];

    fn encoded(dtype: Dtype, values: &[f32]) -> Vec<u8> {
        let mut bytes = vec![];
        for &value in values {
            match dtype {
                Dtype::F32 => bytes.extend(value.to_le_bytes()),
                Dtype::F16 => bytes.extend(f16::from_f32(value).to_le_bytes()),
                Dtype::BF16 => bytes.extend(bf16::from_f32(value).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        bytes
    }

    #[test]
    fn packed_file_reads_use_explicit_plane_offsets_and_require_complete_data() {
        let gpu = Linear::new().unwrap();
        let data = vec![0x33; 4096];
        let scales = encoded(Dtype::BF16, &[2.; 128]);
        let biases = encoded(Dtype::BF16, &[-1.; 128]);
        let path = std::env::temp_dir().join(format!("inferrax-packed-{}", std::process::id()));
        let mut file = std::fs::File::options().read(true).write(true).create_new(true).open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        use std::io::Write;
        file.write_all(&biases).unwrap();
        file.write_all(&data).unwrap();
        file.write_all(&scales).unwrap();

        let planes = [(&file, 256), (&file, 4352), (&file, 0)];
        let packed = gpu.pack_from_files(4096, 256, planes).unwrap().unwrap();
        let q = Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases };
        let rows = gpu.apply_batch(&[&[1.; 256]], Some(&packed), 32, Dtype::U32, &data, Some(q)).unwrap();
        assert_eq!(rows[0], [1280.; 32]);
        assert!(gpu.pack_from_files(4096, 128, planes).unwrap().is_none());
        file.set_len(4607).unwrap();
        let err = gpu.pack_from_files(4096, 256, planes).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn packed_greedy_checks_all_logits_and_breaks_ties_across_tiles() {
        let gpu = Linear::new().unwrap();
        for rows in [1, 31, 32, 513, 1057] {
            let mut values = vec![0.25; rows];
            values[rows - 1] = -5.;
            if rows > 512 { values[31] = 7.; values[512] = 7.; }
            let data = encoded(Dtype::F32, &values);
            let packed = gpu.pack(1, &data, None, 8192).unwrap();
            let m = crate::checkpoint::Matrix { rows, width: 1, dtype: Dtype::F32, data: &data, packed: Some(&packed), affine: None, quant: None, native_quant: None };
            let xs: &[&[f32]] = &[&[1.], &[-1.], &[0.]];
            let logits = gpu.apply_batch(xs, m.packed, rows, m.dtype, m.data, None).unwrap();
            let expected: Vec<_> = logits.iter().map(|y| crate::greedy_token(y).unwrap()).collect();
            let before = gpu.waits();
            assert_eq!(gpu.greedy(&m, xs).unwrap(), expected);
            assert_eq!(gpu.waits() - before, 1);
            // A losing -infinity at the very last ID must still reject the row.
            assert!(gpu.greedy(&m, &[&[1.], &[f32::MAX]]).unwrap_err().contains("non-finite"));
            assert_eq!(gpu.greedy(&m, &[&[1.]]).unwrap(), [expected[0]]);
        }
    }

    #[test]
    fn mixed_group_dense_affine_packed_and_singletons_share_one_submission() {
        let linear = Linear::new().unwrap();
        let dense = encoded(Dtype::F32, &[1., -2., 3., 4., 0.5, 6.]);
        let other = encoded(Dtype::F16, &[2., -3.]);
        let mut weights = vec![0];
        weights.extend([0x11; 32]);
        let scales = encoded(Dtype::F32, &[2., 3., 4., 5.]);
        let biases = encoded(Dtype::F32, &[-1., 2., -2., 1.]);
        let affine = Some(Affine { bits: 4, group: 16, dtype: Dtype::F32, scales: &scales, biases: &biases });
        let packed_dense = linear.pack(3, &dense, None, 4096).unwrap();
        let packed_affine = linear.pack(32, &weights[1..], affine, 4096).unwrap();
        for cached in [false, true] {
            let dense_job = |x| Projection { packed: cached.then_some(&packed_dense), x: Input::Host(x), rows: 2, dtype: Dtype::F32, data: &dense, affine: None };
            let affine_job = |x| Projection { packed: cached.then_some(&packed_affine), x: Input::Host(x), rows: 2, dtype: Dtype::U32, data: &weights[1..], affine };
            let single = || Projection { packed: None, x: Input::Host(&[3., 2.]), rows: 1, dtype: Dtype::F16, data: &other, affine: None };
            let jobs = [single(), dense_job(&[2., 3., -1.]), dense_job(&[-1., 2., 4.]), dense_job(&[1., 0., 0.]),
                single(), affine_job(&[1.; 32]), affine_job(&[2.; 32]), single(),
                dense_job(&[2., 3., -1.]), dense_job(&[1., 0., 0.])];
            let before = (linear.waits(), linear.batched_dispatches());
            assert_eq!(linear.apply_many(&jobs).unwrap(), [vec![0.], vec![-7., 3.5], vec![7., 21.], vec![1., 4.],
                vec![0.], vec![96., 128.], vec![192., 256.], vec![0.], vec![-7., 3.5], vec![1., 4.]]);
            assert_eq!(linear.waits() - before.0, 1);
            assert_eq!(linear.batched_dispatches() - before.1, 3);
        }
    }

    #[test]
    fn mixed_group_caps_runs_at_eight_without_joining_nonadjacent_jobs() {
        let linear = Linear::new().unwrap();
        let data = encoded(Dtype::F32, &[2.]);
        let other = encoded(Dtype::F32, &[3.]);
        let inputs: Vec<_> = (1..=12).map(|i| [i as f32]).collect();
        let jobs: Vec<_> = inputs.iter().enumerate().map(|(i, x)| Projection {
            packed: None, x: Input::Host(x), rows: 1, dtype: Dtype::F32,
            data: if i == 10 { &other } else { &data }, affine: None,
        }).collect();
        let expected: Vec<_> = inputs.iter().enumerate().map(|(i, x)| vec![x[0] * if i == 10 { 3. } else { 2. }]).collect();
        assert_eq!(linear.apply_many(&jobs).unwrap(), expected);
        assert_eq!(linear.waits(), 1);
        assert_eq!(linear.batched_dispatches(), 2);
    }

    #[test]
    fn mixed_group_split_tiles_preserve_every_output_and_following_offsets() {
        let linear = Linear::new().unwrap();
        let (rows, cols) = (2048, 4096);
        let mut weights = vec![0; rows * cols * 4];
        let mut x = vec![0.; cols];
        let mut z = vec![0.; cols];
        x[cols - 1] = 1.;
        z[cols - 1] = -2.;
        for row in 0..rows {
            let offset = ((row + 1) * cols - 1) * 4;
            weights[offset..offset + 4].copy_from_slice(&(row as f32).to_le_bytes());
        }
        let arows = 1025;
        let codes = vec![0x11; arows * cols / 2];
        let scales = encoded(Dtype::F32, &vec![1.; arows * cols]);
        let mut biases = vec![0; arows * cols * 4];
        for row in 0..arows {
            let offset = ((row + 1) * cols - 1) * 4;
            biases[offset..offset + 4].copy_from_slice(&(row as f32).to_le_bytes());
        }
        let affine = Some(Affine { bits: 4, group: 1, dtype: Dtype::F32, scales: &scales, biases: &biases });
        let small = encoded(Dtype::F32, &[3.]);
        let dense = |x| Projection { packed: None, x: Input::Host(x), rows, dtype: Dtype::F32, data: &weights, affine: None };
        let quant = |x| Projection { packed: None, x: Input::Host(x), rows: arows, dtype: Dtype::U32, data: &codes, affine };
        let single = || Projection { packed: None, x: Input::Host(&[2.]), rows: 1, dtype: Dtype::F32, data: &small, affine: None };
        let result = linear.apply_many(&[single(), dense(&x), dense(&z), quant(&x), quant(&z), single()]).unwrap();
        assert_eq!(result, [vec![6.], (0..rows).map(|r| r as f32).collect(),
            (0..rows).map(|r| -2. * r as f32).collect(),
            (0..arows).map(|r| r as f32 + 1.).collect(),
            (0..arows).map(|r| -2. * (r as f32 + 1.)).collect(), vec![6.]]);
        assert_eq!(linear.waits(), 3);
        assert_eq!(linear.batched_dispatches(), 4);
    }

    #[test]
    fn mixed_group_shrinks_to_fit_one_row_without_rejecting_valid_jobs() {
        let linear = Linear::new().unwrap();
        // Two activations plus a row fit, but three do not. At the larger
        // width only a singleton fits. Preflight and submission must agree.
        for (cols, expected_waits, expected_grids) in [(2 * 1024 * 1024, 2, 1), (3 * 1024 * 1024, 3, 0)] {
            let mut x = vec![0.; cols];
            x[cols - 1] = 2.;
            let mut data = vec![0; cols * 4];
            data[(cols - 1) * 4..].copy_from_slice(&3_f32.to_le_bytes());
            let jobs: Vec<_> = (0..3).map(|_| Projection { packed: None, x: Input::Host(&x), rows: 1, dtype: Dtype::F32, data: &data, affine: None }).collect();
            let before = (linear.waits(), linear.batched_dispatches());
            assert_eq!(linear.apply_many(&jobs).unwrap(), vec![vec![6.]; 3]);
            assert_eq!(linear.waits() - before.0, expected_waits);
            assert_eq!(linear.batched_dispatches() - before.1, expected_grids);
        }
    }

    #[test]
    fn mixed_group_excludes_silu_producers_and_dependent_inputs() {
        let linear = Linear::new().unwrap();
        let weights = encoded(Dtype::F32, &[1.]);
        let host = || Projection { packed: None, x: Input::Host(&[2.]), rows: 1, dtype: Dtype::F32, data: &weights, affine: None };
        let dependent = || Projection { x: Input::ScaledSilu { width: 1, scale: 0.5 }, ..host() };
        let out = linear.apply_many(&[host(), host(), host(), dependent(), host(), host()]).unwrap();
        let activated = 1. / (1. + (-1_f32).exp());
        assert_eq!(&out[..2], &[vec![2.], vec![2.]]);
        assert!((out[2][0] - activated).abs() < 1e-6);
        assert!((out[3][0] - activated).abs() < 1e-6);
        assert_eq!(&out[4..], &[vec![2.], vec![2.]]);
        assert_eq!(linear.waits(), 1);
        assert_eq!(linear.batched_dispatches(), 2);
    }

    #[test]
    fn mixed_group_requires_identical_matrix_descriptors_not_equal_contents() {
        let linear = Linear::new().unwrap();
        let data = encoded(Dtype::F32, &[2., 3.]);
        let duplicate = data.clone();
        let packed = linear.pack(2, &data, None, 4096).unwrap();
        let other_packed = linear.pack(2, &data, None, 4096).unwrap();
        let dense = || Projection { packed: None, x: Input::Host(&[1., 2.]), rows: 1, dtype: Dtype::F32, data: &data, affine: None };
        for jobs in [
            [dense(), Projection { data: &duplicate, ..dense() }],
            [dense(), Projection { x: Input::Host(&[1.]), rows: 2, ..dense() }],
            [dense(), Projection { packed: Some(&packed), ..dense() }],
            [Projection { packed: Some(&packed), ..dense() }, Projection { packed: Some(&other_packed), ..dense() }],
        ] {
            let before = linear.waits();
            let out = linear.apply_many(&jobs).unwrap();
            assert_eq!(out[0], [8.]);
            assert_eq!(out[1], if jobs[1].rows == 2 { vec![2., 3.] } else { vec![8.] });
            assert_eq!(linear.waits() - before, 1);
            assert_eq!(linear.batched_dispatches(), 0);
        }
        let codes = [0x11; 16];
        let scales = encoded(Dtype::F32, &[2., 3.]);
        let biases = encoded(Dtype::F32, &[-1., 2.]);
        let other_scales = scales.clone();
        let other_biases = biases.clone();
        let affine = Affine { bits: 4, group: 16, dtype: Dtype::F32, scales: &scales, biases: &biases };
        for altered in [Affine { scales: &other_scales, ..affine }, Affine { biases: &other_biases, ..affine }] {
            let job = |a| Projection { packed: None, x: Input::Host(&[1.; 32]), rows: 1, dtype: Dtype::U32, data: &codes, affine: Some(a) };
            assert_eq!(linear.apply_many(&[job(affine), job(altered)]).unwrap(), [vec![96.], vec![96.]]);
            assert_eq!(linear.batched_dispatches(), 0);
        }
        let half = encoded(Dtype::F16, &[1.]);
        let job = |dtype| Projection { packed: None, x: Input::Host(&[1.]), rows: 1, dtype, data: &half, affine: None };
        assert_eq!(linear.apply_many(&[job(Dtype::F16), job(Dtype::BF16)]).unwrap(), [vec![1.], vec![0.0078125]]);
        assert_eq!(linear.batched_dispatches(), 0);
    }

    #[test]
    fn mixed_group_packed_output_split_uses_shared_staged_tiles() {
        let linear = Linear::new().unwrap();
        let rows = 1 << 20;
        let mut data = vec![0; rows * 4];
        data[..4].copy_from_slice(&2_f32.to_le_bytes());
        data[(rows - 1) * 4..].copy_from_slice(&(-3_f32).to_le_bytes());
        let packed = linear.pack(1, &data, None, data.len()).unwrap();
        let inputs = [[1.], [2.], [3.], [4.], [5.], [6.], [7.], [8.]];
        let small = encoded(Dtype::F32, &[4.]);
        let mut jobs: Vec<_> = inputs.iter().map(|x| Projection { packed: Some(&packed), x: Input::Host(x), rows, dtype: Dtype::F32, data: &data, affine: None }).collect();
        jobs.push(Projection { packed: None, x: Input::Host(&[2.]), rows: 1, dtype: Dtype::F32, data: &small, affine: None });
        let result = linear.apply_many(&jobs).unwrap();
        for (i, out) in result[..8].iter().enumerate() {
            assert_eq!((out[0], out[rows - 1]), (2. * inputs[i][0], -3. * inputs[i][0]));
            assert!(out[1..rows - 1].iter().all(|&v| v == 0.));
        }
        assert_eq!(result[8], [8.]);
        assert_eq!(linear.waits(), 2);
        assert_eq!(linear.batched_dispatches(), 2);
    }

    #[test]
    fn shared_dense_inputs_match_reference_with_one_dispatch_and_wait() {
        let linear = Linear::new().unwrap();
        let reference = Linear::new().unwrap();
        let inputs: [&[f32]; 2] = [&[2., 3., -1.], &[-1., 2., 4.]];
        for dtype in FLOATS {
            let data = encoded(dtype, &[1., -2., 3., 4., 0.5, 6.]);
            let expected: Vec<_> = inputs.iter().map(|x| reference.apply(x, 2, dtype, &data, None).unwrap()).collect();
            assert_eq!(linear.apply_batch(&inputs, None, 2, dtype, &data, None).unwrap(), expected);
        }
        assert_eq!(linear.waits(), 3);
        assert_eq!(linear.batched_dispatches(), 3);
        assert_eq!(reference.waits(), 6);
        assert_eq!(reference.batched_dispatches(), 0);
        let data = encoded(Dtype::F32, &[2.]);
        assert_eq!(linear.apply_batch(&[&[3.]], None, 1, Dtype::F32, &data, None).unwrap(), [vec![6.]]);
        assert_eq!(linear.batched_dispatches(), 3);
        assert_eq!(linear.apply_batch(&[&[3.][..]; 8], None, 1, Dtype::F32, &data, None).unwrap(), vec![vec![6.]; 8]);
        assert_eq!(linear.batched_dispatches(), 4);
    }

    #[test]
    fn shared_affine_inputs_match_reference_for_all_formats_and_bits() {
        let linear = Linear::new().unwrap();
        let reference = Linear::new().unwrap();
        let x: Vec<_> = (0..96).map(|i| (i % 7) as f32 - 3.).collect();
        let z: Vec<_> = (0..96).map(|i| (i % 5) as f32 - 1.).collect();
        for bits in [2, 3, 4, 5, 6, 8] {
            let mut data = vec![0u8; 2 * x.len() * bits / 8];
            for i in 0..2 * x.len() {
                let code = (i * 73 + 17) % (1 << bits);
                for bit in 0..bits {
                    let pos = i * bits + bit;
                    data[pos / 8] |= (((code >> bit) & 1) as u8) << (pos % 8);
                }
            }
            for dtype in FLOATS {
                let scales = encoded(dtype, &[0.125, 0.25, 0.5, 1., 2., 4.]);
                let biases = encoded(dtype, &[-1., 2., -3., 4., -5., 6.]);
                let affine = Some(Affine { bits, group: 32, dtype, scales: &scales, biases: &biases });
                let expected = vec![reference.apply(&x, 2, Dtype::U32, &data, affine).unwrap(), reference.apply(&z, 2, Dtype::U32, &data, affine).unwrap()];
                assert_eq!(linear.apply_batch(&[&x, &z], None, 2, Dtype::U32, &data, affine).unwrap(), expected);
                let packed = linear.pack(x.len(), &data, affine, 4096).unwrap();
                assert_eq!(linear.apply_batch(&[&x, &z], Some(&packed), 2, Dtype::U32, &data, affine).unwrap(), expected);
            }
        }
        assert_eq!(linear.waits(), 36);
        assert_eq!(linear.batched_dispatches(), 36);
        assert_eq!(reference.waits(), 36);
    }

    #[test]
    fn affine_group64_matches_generic_lane_order_exactly() {
        // Duplicating the BF16 parameters in adjacent groups of 32 represents
        // the same rows while forcing the generic bit unpacker.
        let gpu = Linear::new().unwrap();
        let rows = 5;
        for (bits, width) in [(3, 64), (3, 256), (3, 512), (3, 768), (3, 4096),
                              (4, 64), (4, 192), (4, 256), (4, 512), (4, 2048),
                              (8, 64), (8, 256), (8, 512), (8, 768), (8, 2048)] {
            let codes: Vec<_> = (0..rows * width * bits / 8).map(|i| (i * 73 + i / 3) as u8).collect();
            let params = |offset, repeat| {
                let values: Vec<_> = (0..rows * width / 64).flat_map(|i| {
                    std::iter::repeat_n(((i + offset) as f32 * 0.13).cos(), repeat)
                }).collect();
                encoded(Dtype::BF16, &values)
            };
            let inputs: Vec<Vec<_>> = (0..8).map(|i| (0..width)
                .map(|j| ((j + i * 7) as f32 * 0.49).sin()).collect()).collect();
            let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
            let make = |group, scales, biases| Some(Affine { bits, group, dtype: Dtype::BF16, scales, biases });
            let (s32, b32) = (params(0, 2), params(11, 2));
            let expected = gpu.apply_batch(&xs, None, rows, Dtype::U32, &codes, make(32, &s32, &b32)).unwrap();
            let (scales, biases) = (params(0, 1), params(11, 1));
            let affine = make(64, &scales, &biases);
            let packed = gpu.pack(width, &codes, affine, 65536).unwrap();
            let mut packed_ref: Option<Vec<Vec<f32>>> = None;
            for binding in [None, Some(&packed)] {
                for n in 1..=8 {
                    let y = gpu.apply_batch(&xs[..n], binding, rows, Dtype::U32, &codes, affine).unwrap();
                    for (row_y, row_e) in y.iter().zip(expected[..n].iter()) {
                        for (&a, &b) in row_y.iter().zip(row_e.iter()) {
                            let tol = 1e-4 * b.abs().max(1.0);
                            assert!((a - b).abs() <= tol, "bits={bits} width={width} n={n}: {a} vs {b}");
                        }
                    }
                    if binding.is_none() && n == 8 { packed_ref = Some(y); }
                    else if let Some(ref pref) = packed_ref { assert_eq!(y, pref[..n]); }
                }
            }
        }
    }

    #[test]
    fn affine_3bit_and_8bit_pairs_match_generic_oracle() {
        let gpu = Linear::new().unwrap();
        for (bits, rows, width) in [(3, 512, 768), (3, 256, 4096), (8, 512, 768), (8, 512, 3072)] {
            let codes: Vec<_> = (0..rows * width * bits / 8).map(|i| (i * 59 + i / 5) as u8).collect();
            let params = |offset, repeat| {
                let values: Vec<_> = (0..rows * width / 64).flat_map(|i| {
                    std::iter::repeat_n(((i + offset) as f32 * 0.17).sin() * 0.02, repeat)
                }).collect();
                encoded(Dtype::BF16, &values)
            };
            let inputs: Vec<Vec<_>> = (0..4).map(|i| (0..width)
                .map(|j| ((j + i * 11) as f32 * 0.31).cos()).collect()).collect();
            let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
            let make = |group, scales, biases| Some(Affine { bits, group, dtype: Dtype::BF16, scales, biases });
            let (s32, b32) = (params(0, 2), params(7, 2));
            let expected = gpu.apply_batch(&xs, None, rows, Dtype::U32, &codes, make(32, &s32, &b32)).unwrap();
            let (scales, biases) = (params(0, 1), params(7, 1));
            let affine = make(64, &scales, &biases);
            let packed = gpu.pack(width, &codes, affine, 4 << 20).unwrap();
            for n in [1, 2, 4] {
                let y = gpu.apply_batch(&xs[..n], Some(&packed), rows, Dtype::U32, &codes, affine).unwrap();
                let y_staged = gpu.apply_batch(&xs[..n], None, rows, Dtype::U32, &codes, affine).unwrap();
                assert_eq!(y, y_staged, "packed vs staged bits={bits} {rows}x{width} n={n}");
                for (row_y, row_e) in y.iter().zip(expected[..n].iter()) {
                    for (&a, &b) in row_y.iter().zip(row_e.iter()) {
                        let tol = 1e-4 * b.abs().max(1.0);
                        assert!((a - b).abs() <= tol, "pairs bits={bits} {rows}x{width} n={n}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn greedy_full_verification_tiles_match_staged_logits() {
        let gpu = Linear::new().unwrap();
        let (rows, width) = (1024, 512);
        let codes: Vec<_> = (0..rows * width / 2).map(|i| (i * 13 + i / 37) as u8).collect();
        let scales = encoded(Dtype::BF16, &vec![0.125; rows * width / 64]);
        let biases = encoded(Dtype::BF16, &vec![-1.; rows * width / 64]);
        let affine = Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases });
        let packed = gpu.pack(width, &codes, affine, 1 << 20).unwrap();
        let inputs: Vec<Vec<_>> = (0..16).map(|i| (0..width)
            .map(|j| ((j + i * 7) as f32 * 0.49).sin()).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let expected: Vec<_> = xs.chunks(8).flat_map(|chunk| {
            gpu.apply_batch(chunk, None, rows, Dtype::U32, &codes, affine).unwrap()
        }).map(|logits| crate::greedy_token(&logits).unwrap()).collect();
        let mut m = crate::checkpoint::Matrix { rows, width, dtype: Dtype::U32, data: &codes, packed: Some(&packed), affine, quant: None, native_quant: None };
        for n in 1..=16 {
            let before = gpu.waits();
            assert_eq!(gpu.greedy(&m, &xs[..n]).unwrap(), expected[..n]);
            assert_eq!(gpu.waits() - before, 1);
        }
        m.packed = None;
        assert_eq!(gpu.greedy(&m, &xs).unwrap(), expected);
    }

    #[test]
    fn packed_group_parameters_preserve_bf16_exponents_and_signs() {
        let gpu = Linear::new().unwrap();
        let (width, rows) = (2048, 1024);
        let codes: Vec<_> = (0..rows * width / 2).map(|i| (i * 13 + i / 37) as u8).collect();
        let params: Vec<_> = (0..rows * width / 64).map(|i| {
            let exponent = 1 + (i / 32 % 229) as u32;
            f32::from_bits((i as u32 & 1) << 31 | exponent << 23 | (i as u32 * 17 & 127) << 16)
        }).collect();
        let scales = encoded(Dtype::BF16, &params);
        let biases = encoded(Dtype::BF16, &params.iter().map(|&x| -2.0 * x).collect::<Vec<_>>());
        let affine = Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases });
        let packed = gpu.pack(width, &codes, affine, 2 << 20).unwrap();
        let inputs: Vec<Vec<_>> = (0..8).map(|t| (0..width)
            .map(|j| ((j + t * 7) as f32 * 0.49).sin()).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let expected = gpu.apply_batch(&xs, None, rows, Dtype::U32, &codes, affine).unwrap();
        for n in [1, 2, 3, 4, 8] {
            let got = gpu.apply_batch(&xs[..n], Some(&packed), rows, Dtype::U32, &codes, affine).unwrap();
            assert!(got == expected[..n], "BF16 parameter conversion changed with {n} inputs");
        }
    }

    #[test]
    fn packed_row_pairs_and_eight_inputs_match_staging_bit_for_bit() {
        let gpu = Linear::new().unwrap();
        for (rows, width) in [(2048, 512), (2049, 256), (1024, 2048), (256, 8192),
                              (4, 8192), (129, 5120), (7, 4352)] {
            let codes: Vec<_> = (0..rows * width / 2).map(|i| (i * 13 + i / 37) as u8).collect();
            let params: Vec<_> = (0..rows * width / 64).map(|i| ((i * 7) as f32 * 0.13).cos()).collect();
            let scales = encoded(Dtype::BF16, &params);
            let biases = encoded(Dtype::BF16, &params.into_iter().rev().collect::<Vec<_>>());
            let affine = Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases });
            let packed = gpu.pack(width, &codes, affine, 2 << 20).unwrap();
            let inputs: Vec<Vec<_>> = (0..8).map(|i| (0..width)
                .map(|j| ((j + i * 7) as f32 * 0.49).sin()).collect()).collect();
            let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
            let expected = gpu.apply_batch(&xs, None, rows, Dtype::U32, &codes, affine).unwrap();
            for n in 1..=8 {
                let result = gpu.apply_batch(&xs[..n], Some(&packed), rows, Dtype::U32, &codes, affine).unwrap();
                assert!(result == expected[..n], "packed {rows}×{width} with {n} inputs");
            }
        }
    }

    #[test]
    fn shared_cached_weights_fall_back_to_staging_for_oversized_batch_outputs() {
        let gpu = Linear::new().unwrap();
        let rows = 1 << 20;
        let mut data = vec![0; rows * 4];
        data[..4].copy_from_slice(&2_f32.to_le_bytes());
        data[(rows - 1) * 4..].copy_from_slice(&(-3_f32).to_le_bytes());
        let packed = gpu.pack(1, &data, None, data.len()).unwrap();
        let inputs = [[1.], [2.], [3.], [4.], [5.], [6.], [7.], [8.]];
        let all = inputs.each_ref().map(|x| x.as_slice());
        for n in [2, 8] {
            let before = gpu.waits();
            let result = gpu.apply_batch(&all[..n], Some(&packed), rows, Dtype::F32, &data, None).unwrap();
            for (i, out) in result.iter().enumerate() {
                assert_eq!((out[0], out[rows - 1]), (2. * inputs[i][0], -3. * inputs[i][0]));
            }
            assert_eq!(gpu.waits() - before, if n == 2 { 1 } else { 2 });
        }
    }

    #[test]
    fn shared_inputs_split_staging_without_repeating_matrix_per_input() {
        let linear = Linear::new().unwrap();
        let (rows, cols) = (2048, 4096);
        let mut data = vec![0; rows * cols * 4];
        for row in 0..rows {
            let offset = ((row + 1) * cols - 1) * 4;
            data[offset..offset + 4].copy_from_slice(&(row as f32).to_le_bytes());
        }
        let mut x = vec![0.; cols];
        let mut z = vec![0.; cols];
        x[cols - 1] = 1.;
        z[cols - 1] = -2.;
        let expected = vec![(0..rows).map(|r| r as f32).collect::<Vec<_>>(), (0..rows).map(|r| -2. * r as f32).collect::<Vec<_>>()];
        assert_eq!(linear.apply_batch(&[&x, &z], None, rows, Dtype::F32, &data, None).unwrap(), expected);
        assert_eq!(linear.waits(), 2);
        assert_eq!(linear.batched_dispatches(), 2);
        // Per-column affine parameters also force a split.
        let rows = 1025;
        let packed = vec![0x11; rows * cols / 2];
        let scales = encoded(Dtype::F32, &vec![1.; rows * cols]);
        let mut biases = vec![0; rows * cols * 4];
        for row in 0..rows {
            let offset = ((row + 1) * cols - 1) * 4;
            biases[offset..offset + 4].copy_from_slice(&(row as f32).to_le_bytes());
        }
        let affine = Some(Affine { bits: 4, group: 1, dtype: Dtype::F32, scales: &scales, biases: &biases });
        let result = linear.apply_batch(&[&x, &z], None, rows, Dtype::U32, &packed, affine).unwrap();
        assert_eq!(result[0], (0..rows).map(|r| r as f32 + 1.).collect::<Vec<_>>());
        assert_eq!(result[1], (0..rows).map(|r| -2. * (r as f32 + 1.)).collect::<Vec<_>>());
        assert_eq!(linear.waits(), 4);
        assert_eq!(linear.batched_dispatches(), 4);
    }

    #[test]
    fn shared_input_validation_and_nonfinite_results() {
        let linear = Linear::new().unwrap();
        let data = encoded(Dtype::F32, &[2.]);
        assert!(linear.apply_batch(&[], None, 1, Dtype::F32, &data, None).unwrap().is_empty());
        for inputs in [vec![&[1.][..]; 9], vec![&[1.][..], &[]], vec![&[1.][..], &[f32::NAN]], vec![&[1.][..], &[f32::INFINITY]]] {
            assert!(linear.apply_batch(&inputs, None, 1, Dtype::F32, &data, None).is_err());
        }
        assert!(linear.apply_batch(&[&[1.], &[2.]], None, 0, Dtype::F32, &[], None).is_err());
        assert!(linear.apply_batch(&[&[1.], &[2.]], None, 2, Dtype::F32, &data, None).is_err());
        assert!(linear.apply_batch(&[&[1.], &[2.]], None, 1, Dtype::U32, &data, None).is_err());
        let affine = Some(Affine { bits: 4, group: 0, dtype: Dtype::F32, scales: &[], biases: &[] });
        assert!(linear.apply_batch(&[&[1.; 32], &[2.; 32]], None, 1, Dtype::U32, &[0; 16], affine).is_err());
        let x = vec![0.; 3 * 1024 * 1024];
        let large = vec![0; x.len() * 4];
        assert!(linear.apply_batch(&[&x, &x], None, 1, Dtype::F32, &large, None).unwrap_err().contains("staging"));
        assert_eq!(linear.waits(), 0);
        assert_eq!(linear.batched_dispatches(), 0);
        assert!(linear.apply_batch(&[&[1.], &[f32::MAX]], None, 1, Dtype::F32, &data, None).unwrap_err().contains("non-finite"));
        assert_eq!(linear.waits(), 1);
        assert_eq!(linear.batched_dispatches(), 1);
        let nan = encoded(Dtype::F32, &[f32::NAN]);
        assert!(linear.apply_batch(&[&[1.], &[2.]], None, 1, Dtype::F32, &nan, None).unwrap_err().contains("non-finite"));
        assert_eq!(linear.waits(), 2);
        assert_eq!(linear.batched_dispatches(), 2);
        assert_eq!(linear.apply_batch(&[&[1.], &[2.]], None, 1, Dtype::F32, &data, None).unwrap(), [vec![2.], vec![4.]]);
    }

    #[test]
    fn raw_unaligned_odd_width() {
        let linear = Linear::new().unwrap();
        for dtype in FLOATS {
            let mut data = vec![0];
            data.extend(encoded(dtype, &[1., -2., 3., 4., 0.5, 6.]));
            let y = linear
                .apply(&[2., 3., -1.], 2, dtype, &data[1..], None)
                .unwrap();
            assert_eq!(y, [-7., 3.5]);
        }
    }

    #[test]
    fn grouped_mixed_projections_share_one_wait_and_reuse_staging() {
        let linear = Linear::new().unwrap();
        let dense = encoded(Dtype::F32, &[1., -2., 3., 4., 0.5, 6.]);
        let half = encoded(Dtype::F16, &[2., -3.]);
        let bf = encoded(Dtype::BF16, &[4.]);
        let mut packed = vec![0];
        packed.extend([0x11; 16]);
        let scales = encoded(Dtype::F32, &[2., 3.]);
        let biases = encoded(Dtype::F32, &[-1., 2.]);
        let jobs = [
            Projection { packed: None, x: Input::Host(&[2., 3., -1.]), rows: 2, dtype: Dtype::F32, data: &dense, affine: None },
            Projection { packed: None, x: Input::Host(&[1.; 32]), rows: 1, dtype: Dtype::U32, data: &packed[1..], affine: Some(Affine {
                bits: 4, group: 16, dtype: Dtype::F32, scales: &scales, biases: &biases,
            }) },
            Projection { packed: None, x: Input::Host(&[3., 2.]), rows: 1, dtype: Dtype::F16, data: &half, affine: None },
            Projection { packed: None, x: Input::Host(&[2.]), rows: 1, dtype: Dtype::BF16, data: &bf, affine: None },
        ];
        assert_eq!(linear.waits(), 0);
        for expected_waits in 1..=3 {
            assert_eq!(linear.apply_many(&jobs).unwrap(), [vec![-7., 3.5], vec![96.], vec![0.], vec![8.]]);
            assert_eq!(linear.waits(), expected_waits);
        }
        assert!(linear.apply_many(&[]).unwrap().is_empty());
        assert_eq!(linear.waits(), 3);
        assert_eq!(linear.apply(&[2.], 1, Dtype::BF16, &bf, None).unwrap(), [8.]);
        assert_eq!(linear.waits(), 4);
    }

    #[test]
    fn scaled_silu_feeds_next_projection_without_an_extra_wait() {
        let linear = Linear::new().unwrap();
        let data = encoded(Dtype::F32, &[1., 0., 0., 1.]);
        let weight = encoded(Dtype::F32, &[3., -2.]);
        let input = [4., -8.];
        let down = || Projection { packed: None, x: Input::Host(&input), rows: 2, dtype: Dtype::F32, data: &data, affine: None };
        let up = |width| Projection {
            packed: None,
            x: Input::ScaledSilu { width, scale: 0.25 }, rows: 1, dtype: Dtype::F32, data: &weight, affine: None,
        };
        assert!(linear.apply_many(&[up(2)]).is_err());
        assert!(linear.apply_many(&[down(), up(1)]).is_err());
        assert_eq!(linear.waits(), 0);
        let result = linear.apply_many(&[down(), up(2), down()]).unwrap();
        let expected = 3. / (1. + (-1_f32).exp()) + 4. / (1. + 2_f32.exp());
        assert!((result[1][0] - expected).abs() < 1e-5);
        assert_eq!(result[2], input);
        assert_eq!(linear.waits(), 1);
    }

    #[test]
    fn affine_silu_and_split_intermediate_keep_all_rows() {
        let linear = Linear::new().unwrap();
        let scale = encoded(Dtype::F32, &[0.25; 32]);
        let bias = encoded(Dtype::F32, &[0.; 32]);
        let weights = [0x11; 512];
        let affine = Affine { bits: 4, group: 32, dtype: Dtype::F32, scales: &scale, biases: &bias };
        let result = linear.apply_many(&[
            Projection { packed: None, x: Input::Host(&[1.; 32]), rows: 32, dtype: Dtype::U32, data: &weights, affine: Some(affine) },
            Projection { packed: None, x: Input::ScaledSilu { width: 32, scale: 0.25 }, rows: 32, dtype: Dtype::U32, data: &weights, affine: Some(affine) },
        ]).unwrap();
        let expected = 16. / (1. + (-2_f32).exp());
        assert!(result[1].iter().all(|v| (v - expected).abs() < 1e-5));
        assert_eq!(linear.waits(), 1);
        let (rows, cols) = (2048, 4096);
        let mut data = vec![0; rows * cols * 4];
        data[..4].copy_from_slice(&4_f32.to_le_bytes());
        data[(rows - 1) * cols * 4..][..4].copy_from_slice(&8_f32.to_le_bytes());
        let up = encoded(Dtype::F32, &vec![1.; rows]);
        let result = linear.apply_many(&[
            Projection { packed: None, x: Input::Host(&vec![1.; cols]), rows, dtype: Dtype::F32, data: &data, affine: None },
            Projection { packed: None, x: Input::ScaledSilu { width: rows, scale: 0.25 }, rows: 1, dtype: Dtype::F32, data: &up, affine: None },
        ]).unwrap();
        let expected = 1. / (1. + (-1_f32).exp()) + 2. / (1. + (-2_f32).exp());
        assert!((result[1][0] - expected).abs() < 1e-5);
    }

    #[test]
    fn split_silu_consumer_restages_input_before_following_shared_jobs() {
        let linear = Linear::new().unwrap();
        let (width, rows) = (2048, 4096);
        let producer = encoded(Dtype::F32, &[4., 8.].repeat(width / 2));
        let packed = linear.pack(1, &producer, None, 16384).unwrap();
        // The weights alone fill the arena. All later fragments must consume
        // the same activated producer, not the overwritten staging buffer.
        let mut consumer = vec![0; rows * width * 4];
        for i in 0..rows {
            let offset = (i * width + i % width) * 4;
            consumer[offset..offset + 4].copy_from_slice(&1_f32.to_le_bytes());
        }
        let tail = encoded(Dtype::F32, &[3.]);
        let last = |x| Projection { packed: None, x: Input::Host(x), rows: 1,
            dtype: Dtype::F32, data: &tail, affine: None };
        for cached in [false, true] {
            let before = (linear.waits(), linear.batched_dispatches());
            let output = linear.apply_many(&[
                Projection { packed: cached.then_some(&packed), x: Input::Host(&[1.]), rows: width,
                    dtype: Dtype::F32, data: &producer, affine: None },
                Projection { packed: None, x: Input::ScaledSilu { width, scale: 0.25 }, rows,
                    dtype: Dtype::F32, data: &consumer, affine: None },
                last(&[2.]), last(&[-1.]),
            ]).unwrap();
            assert_eq!(linear.waits() - before.0, 2);
            assert_eq!(linear.batched_dispatches() - before.1, 1);
            for (i, &v) in output[1].iter().enumerate() {
                let x = if i % 2 == 0 { 1_f32 } else { 2_f32 };
                assert!((v - x / (1. + (-x).exp())).abs() < 1e-5, "row {i}: {v}");
            }
            assert_eq!(output[2], [6.]);
            assert_eq!(output[3], [-3.]);
        }
    }

    #[test]
    fn finite_scan_rejects_all_exceptional_values_including_tail() {
        for n in [0, 1, 15, 16, 17, 256, 511, 248_000] {
            let mut values: Vec<_> = [f32::MIN, -0., f32::from_bits(1), f32::MAX].into_iter().cycle().take(n).collect();
            assert!(all_finite(&values));
            for i in [0, 3, 7, 15, 16, n.saturating_sub(1)].into_iter().filter(|&i| i < n) {
                for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0xff80_0001)] {
                    values[i] = bad;
                    assert!(!all_finite(&values), "len={n} i={i}");
                }
                values[i] = 0.;
            }
        }
    }

    #[test]
    fn grouped_validation_is_atomic_and_nonfinite_results_count_real_waits() {
        let linear = Linear::new().unwrap();
        let data = encoded(Dtype::F32, &[2.]);
        let good = || Projection { packed: None, x: Input::Host(&[1.]), rows: 1, dtype: Dtype::F32, data: &data, affine: None };
        for bad in [
            Projection { rows: 2, ..good() },
            Projection { packed: None, x: Input::Host(&[f32::NAN]), ..good() },
            Projection { packed: None, x: Input::Host(&[f32::INFINITY]), ..good() },
            Projection { dtype: Dtype::U32, ..good() },
            Projection { affine: Some(Affine { bits: 4, group: 0, dtype: Dtype::F32, scales: &[], biases: &[] }), ..good() },
        ] {
            assert!(linear.apply_many(&[good(), bad]).is_err());
            assert_eq!(linear.waits(), 0);
        }
        let overflow = Projection { packed: None, x: Input::Host(&[f32::MAX]), ..good() };
        assert!(linear.apply_many(&[good(), overflow]).unwrap_err().contains("non-finite"));
        assert_eq!(linear.waits(), 1);
        let nan = encoded(Dtype::F32, &[f32::NAN]);
        assert!(linear.apply_many(&[Projection { data: &nan, ..good() }]).is_err());
        assert_eq!(linear.waits(), 2);
        assert_eq!(linear.apply_many(&[good()]).unwrap(), [vec![2.]]);
        assert_eq!(linear.waits(), 3);
    }

    #[test]
    fn staging_limit_rejects_an_oversized_row_before_any_submission() {
        let linear = Linear::new().unwrap();
        let data = encoded(Dtype::F32, &[2.]);
        let x = vec![0.; 4 * 1024 * 1024];
        let large = vec![0; x.len() * 4];
        let error = linear.apply_many(&[
            Projection { packed: None, x: Input::Host(&[1.]), rows: 1, dtype: Dtype::F32, data: &data, affine: None },
            Projection { packed: None, x: Input::Host(&x), rows: 1, dtype: Dtype::F32, data: &large, affine: None },
        ]).unwrap_err();
        assert!(error.contains("staging"), "{error}");
        assert_eq!(linear.waits(), 0);
        assert_eq!(linear.apply(&[1.], 1, Dtype::F32, &data, None).unwrap(), [2.]);
        assert_eq!(linear.waits(), 1);
    }

    #[test]
    fn grouped_split_preserves_affine_rows_and_following_job_offsets() {
        let (rows, cols) = (2048, 4096);
        let mut weights = vec![0; rows * cols * 4];
        let mut x = vec![0.; cols];
        x[cols - 1] = 1.;
        for row in 0..rows {
            let offset = ((row + 1) * cols - 1) * 4;
            weights[offset..offset + 4].copy_from_slice(&(row as f32).to_le_bytes());
        }
        // Per-column affine parameters make this projection exceed the arena too.
        let (arows, acols) = (1025, 4096);
        let packed = vec![0x11; arows * acols / 2];
        let scales = encoded(Dtype::F32, &vec![1.; arows * acols]);
        let mut biases = vec![0; arows * acols * 4];
        let mut ax = vec![0.; acols];
        ax[acols - 1] = 1.;
        for row in 0..arows {
            let offset = ((row + 1) * acols - 1) * 4;
            biases[offset..offset + 4].copy_from_slice(&(row as f32).to_le_bytes());
        }
        let small = encoded(Dtype::F16, &[3., -2.]);
        let linear = Linear::new().unwrap();
        let y = linear.apply_many(&[
            Projection { packed: None, x: Input::Host(&x), rows, dtype: Dtype::F32, data: &weights, affine: None },
            Projection { packed: None, x: Input::Host(&ax), rows: arows, dtype: Dtype::U32, data: &packed, affine: Some(Affine {
                bits: 4, group: 1, dtype: Dtype::F32, scales: &scales, biases: &biases,
            }) },
            Projection { packed: None, x: Input::Host(&[2., 1.]), rows: 1, dtype: Dtype::F16, data: &small, affine: None },
        ]).unwrap();
        assert_eq!(y[0], (0..rows).map(|row| row as f32).collect::<Vec<_>>());
        assert_eq!(y[1], (0..arows).map(|row| row as f32 + 1.).collect::<Vec<_>>());
        assert_eq!(y[2], [4.]);
        assert_eq!(linear.waits(), 3);
    }

    #[test]
    fn final_partial_batch_keeps_row_offsets() {
        // 32 MiB of weights plus results cannot fit in a single staging batch.
        let (rows, cols) = (2048, 4096);
        let mut data = vec![0; rows * cols * 4];
        let mut x = vec![0.; cols];
        x[cols - 1] = 1.;
        data[(rows * cols - 1) * 4..].copy_from_slice(&7_f32.to_le_bytes());
        let linear = Linear::new().unwrap();
        let y = linear.apply(&x, rows, Dtype::F32, &data, None).unwrap();
        assert_eq!(y[rows - 1], 7.);
        assert!(y[..rows - 1].iter().all(|&v| v == 0.));
        assert_eq!(linear.waits(), 2);
    }

    #[test]
    fn three_bit_word_crossings_and_group_offsets() {
        // Codes 7 and 5 start at bits 30 and 63, respectively.
        let row = [0xc0000000_u32, 0x80000001, 2];
        let data: Vec<_> = row
            .repeat(2)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut x = [0.; 32];
        x[10] = 1.;
        x[21] = 2.;
        let params = Affine {
            bits: 3,
            group: 16,
            dtype: Dtype::F32,
            scales: &encoded(Dtype::F32, &[2., 3., 1., -2.]),
            biases: &encoded(Dtype::F32, &[-1., 2., -3., 5.]),
        };
        let linear = Linear::new().unwrap();
        let y = linear.apply(&x, 2, Dtype::U32, &data, Some(params)).unwrap();
        assert_eq!(y, [47., -6.]);
    }

    #[test]
    fn affine_matches_scalar_for_all_formats() {
        let linear = Linear::new().unwrap();
        let x: Vec<_> = (0..96).map(|i| (i % 7) as f32 - 3.).collect();
        let scales: Vec<_> = (0..9).map(|i| (i + 1) as f32 * 0.125).collect();
        let biases: Vec<_> = (0..9).map(|i| (i - 4) as f32 * 0.25).collect();
        for bits in [2, 3, 4, 5, 6, 8] {
            let mut data = vec![0u8; 3 * x.len() * bits / 8];
            let mut expected = [0.; 3];
            for i in 0..3 * x.len() {
                let code = (i * 73 + 17) % (1 << bits);
                for bit in 0..bits {
                    let pos = i * bits + bit;
                    data[pos / 8] |= (((code >> bit) & 1) as u8) << (pos % 8);
                }
                let weight = code as f32 * scales[i / 32] + biases[i / 32];
                expected[i / x.len()] += x[i % x.len()] * weight;
            }
            for dtype in FLOATS {
                let params = Affine {
                    bits,
                    group: 32,
                    dtype,
                    scales: &encoded(dtype, &scales),
                    biases: &encoded(dtype, &biases),
                };
                let y = linear.apply(&x, 3, Dtype::U32, &data, Some(params)).unwrap();
                assert_eq!(y, expected, "{bits} bits, {dtype:?}");
            }
        }
    }

    #[test]
    fn rejects_invalid_shapes_and_formats() {
        let linear = Linear::new().unwrap();
        let params = Affine {
            bits: 4,
            group: 16,
            dtype: Dtype::F16,
            scales: &[0; 4],
            biases: &[0; 4],
        };
        let x = [1.; 32];
        let data = [0; 16];
        for bad in [
            Affine { bits: 7, ..params },
            Affine { group: 0, ..params },
            Affine { group: 17, ..params },
            Affine { dtype: Dtype::U16, ..params },
            Affine { scales: &[0; 2], ..params },
            Affine { biases: &[0; 6], ..params },
        ] {
            assert!(linear.apply(&x, 1, Dtype::U32, &data, Some(bad)).is_err());
        }
        assert!(linear.apply(&x, 1, Dtype::F32, &data, Some(params)).is_err());
        assert!(linear.apply(&x, 1, Dtype::U32, &data[..15], Some(params)).is_err());
        assert!(linear.apply(&x, 1, Dtype::U32, &data, None).is_err());
        assert!(linear.apply(&[], 1, Dtype::F32, &[], None).is_err());
        assert!(linear.apply(&x, 0, Dtype::F32, &[], None).is_err());
        assert!(linear.apply(&x, usize::MAX, Dtype::F16, &[], None).is_err());
        assert!(linear.apply(&x, 1, Dtype::F16, &data, None).is_err());
        let unaligned = Affine { group: 5, ..params };
        assert!(linear.apply(&x[..10], 1, Dtype::U32, &[0; 5], Some(unaligned)).is_err());
    }
}
