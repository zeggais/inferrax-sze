//! Inference-only text decoders and resident MoE kernels for Apple Silicon.

mod checkpoint;
mod decoder;
pub mod dflash2;
mod experts;
mod linear;
mod prism;
pub mod quant;
mod mistral5;
mod muse_glimmer;
mod qwen;
mod qwen35;
mod qwen4;
pub mod scheduler;
pub mod server;
pub mod ui;
pub mod vision;
pub use checkpoint::Checkpoint;
pub use decoder::{Decoder, greedy_token};
pub use dflash2::{DFlash2, DFlash2Stats};
pub use experts::ExpertStats;
pub use linear::MemoryStats;
pub use quant::{ActQuantMode, GpuQuantMatrix, QuantDispatch, QuantEngine, QuantFormat, QuantLayout, QuantMatrix};
pub use server::{Server, ServerConfig, ServerStats};

use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Signal in-flight long-running prefills and engine ticks to abort cleanly.
pub fn request_interrupt() {
    INTERRUPTED.store(true, Ordering::Relaxed);
}

/// Reset the process-wide interrupt flag (called when starting a new server session).
pub fn clear_interrupt() {
    INTERRUPTED.store(false, Ordering::Relaxed);
}

/// Returns `true` if a clean shutdown interrupt (e.g. Ctrl-C) has been requested.
#[inline]
pub(crate) fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

/// Input/output width and per-expert hidden width must be positive multiples of 32.
/// The GPU selector supports at most 128 experts and 8 selected experts.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub width: u32,
    pub hidden: u32,
    pub experts: u32,
    pub top_k: u32,
}

/// Row-major router `[experts, width]` and per-expert gate, up, then down matrices.
/// Two offset-binary weights per byte, low nibble first, one scale per 32 weights.
pub struct Weights {
    pub router: Vec<f32>,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Shape {
    fn validate(self, weights: &Weights) -> Result<(), String> {
        if [self.width, self.hidden]
            .iter()
            .any(|&n| n == 0 || !n.is_multiple_of(32))
        {
            return Err("width and hidden must be positive multiples of 32".into());
        }
        if !(1..=128).contains(&self.experts) || !(1..=self.experts.min(8)).contains(&self.top_k) {
            return Err("expected 1..=128 experts and 1..=min(experts, 8) selections".into());
        }
        // All weight offsets (including intermediate products) in MSL are uint.
        let count = self
            .width
            .checked_mul(self.hidden)
            .and_then(|n| n.checked_mul(3 * self.experts))
            .ok_or("expert weights exceed the 32-bit shader index range")? as usize;
        if weights.router.len() != (self.experts * self.width) as usize
            || weights.packed.len() != count / 2
            || weights.scales.len() != count / 32
        {
            return Err(format!("weight lengths do not match {self:?}"));
        }
        if !weights
            .router
            .iter()
            .chain(&weights.scales)
            .all(|x| x.is_finite())
        {
            return Err("router weights and quantization scales must be finite".into());
        }
        Ok(())
    }
}

unsafe extern "C" {
    fn emlx_create(
        shape: Shape,
        source: *const c_char,
        router: *const f32,
        packed: *const u8,
        scales: *const f32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn emlx_device_name(handle: *mut c_void) -> *const c_char;
    fn emlx_forward(
        handle: *mut c_void,
        input: *const f32,
        output: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_destroy(handle: *mut c_void);
}

fn metal_error(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Owns the Metal pipelines, packed model data and reusable scratch buffers.
pub struct MetalMoe {
    handle: NonNull<c_void>,
    width: usize,
}

impl MetalMoe {
    /// Upload the model once. The caller can drop the original weights after this call.
    pub fn new(shape: Shape, weights: &Weights) -> Result<Self, String> {
        shape.validate(weights)?;
        const SOURCE: &str = concat!(include_str!("../native/moe.metal"), "\0");
        let mut error = [0_u8; 4096];
        // SAFETY: all array lengths were checked above. The bridge copies these
        // arrays and the NUL-terminated source before returning an owned handle.
        let handle = unsafe {
            emlx_create(
                shape,
                SOURCE.as_ptr().cast(),
                weights.router.as_ptr(),
                weights.packed.as_ptr(),
                weights.scales.as_ptr(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| metal_error(&error))?,
            width: shape.width as usize,
        })
    }

    pub fn device_name(&self) -> &str {
        // SAFETY: the name is NUL-terminated and owned by the live bridge object.
        let name = unsafe { CStr::from_ptr(emlx_device_name(self.handle.as_ptr())) };
        name.to_str().unwrap_or("Unknown Metal device")
    }

    /// Synchronously evaluate a single token, without the transformer residual.
    pub fn forward(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        if input.len() != self.width || output.len() != self.width {
            return Err(format!("input and output must have width {}", self.width));
        }
        if !input.iter().all(|x| x.is_finite()) {
            return Err("input must be finite".into());
        }
        let mut error = [0_u8; 4096];
        // SAFETY: self is exclusive, the buffers are width-sized and disjoint,
        // and the bridge waits for completion before releasing these borrows.
        let ok = unsafe {
            emlx_forward(
                self.handle.as_ptr(),
                input.as_ptr(),
                output.as_mut_ptr(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        if !output.iter().all(|x| x.is_finite()) {
            return Err("non-finite MoE result".into());
        }
        Ok(())
    }
}

impl Drop for MetalMoe {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the retained native handle.
        unsafe { emlx_destroy(self.handle.as_ptr()) };
    }
}
