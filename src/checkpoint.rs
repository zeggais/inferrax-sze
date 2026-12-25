//! Read-only SafeTensors access. Keep the packed shards file-backed and slice only
//! the requested projection, expert or embedding row.
use crate::experts::{ExpertCache, ExpertStats, Payload};
use crate::linear::{Affine, Input, Linear, Packed, Projection};
use crate::prism::Prism;
use crate::quant::{ActQuantMode, QuantFormat, QuantMatrix};
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SHARED_ID: AtomicU64 = AtomicU64::new(1);

struct Entry {
    shard: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
    affine: OnceCell<Box<AffineLayout>>,
    native_quant: OnceCell<Box<NativeQuantLayout>>,
    packed: OnceCell<Packed>,
    quant_meta: OnceCell<(QuantFormat, f32)>,
    decoded: OnceCell<Box<[f32]>>,
}

struct NativeQuantLayout {
    format: QuantFormat,
    cols: usize,
    scales: (usize, Range<usize>),
    tensor_scale: f32,
}

// Store only the validated locations, never a borrow into the checkpoint or
// a selected plane. Scales and biases can each reside in a different shard.
struct AffineLayout {
    bits: usize,
    group: usize,
    dtype: Dtype,
    scales: (usize, Range<usize>),
    biases: (usize, Range<usize>),
}

/// The files in a checkpoint directory must remain unchanged while it is open.
pub struct Checkpoint {
    dir: PathBuf,
    pub(crate) config: Value,
    eos: Vec<u32>,
    // Zero-copy Metal wrappers around mmap'd shard ranges; declared BEFORE `shards`
    // so Rust's top-to-bottom drop order releases every MTLBuffer before munmap.
    mmap_metal: RefCell<HashMap<(usize, usize, usize), Packed>>,
    shards: Vec<Mmap>,
    sources: Vec<File>,
    experts: Option<RefCell<ExpertCache>>,
    shared_budget: usize,
    shared_used: Cell<usize>,
    shared_id: u64,
    shared_generation: u64,
    kv_fp16: bool,
    target_quant: Option<QuantFormat>,
    quant_lm_head: bool,
    act_quant: ActQuantMode,
    entries: Vec<Entry>,
    entry_index: HashMap<String, usize>,
    entry_names: Vec<String>,
    aux_buffers: RefCell<HashMap<String, Rc<Packed>>>,
    qwen4_template: RefCell<Option<Rc<crate::qwen4::Qwen4Template>>>,
    prism: Option<Prism>,
    gpu: OnceCell<Linear>,
}

fn json(path: &Path) -> Result<Value, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.metadata().map_err(|e| e.to_string())?.len() > 64 << 20 {
        return Err(format!("oversized metadata: {}", path.display()));
    }
    serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn floats(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() > 64 << 20 {
        return Err("oversized auxiliary tensor; use a projection or row lookup".into());
    }
    let result: Vec<f32> = match dtype {
        Dtype::F32 => bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        Dtype::BF16 => bytes.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        Dtype::F16 => bytes.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        _ => return Err(format!("expected float tensor, found {dtype:?}")),
    };
    if !crate::linear::all_finite(&result) {
        return Err("non-finite checkpoint values".into());
    }
    Ok(result)
}

#[derive(Clone, Copy)]
pub(crate) struct NativeQuant<'a> {
    pub format: QuantFormat,
    pub scales: &'a [u8],
    pub tensor_scale: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Matrix<'a> {
    pub rows: usize,
    pub packed: Option<&'a Packed>,
    pub quant: Option<(QuantFormat, f32)>,
    pub native_quant: Option<NativeQuant<'a>>,
    pub width: usize,
    pub dtype: Dtype,
    pub data: &'a [u8],
    pub affine: Option<Affine<'a>>,
}

/// A selected expert (or dense block) and just the rows that use its weights.
pub(crate) struct SwiGlu<'a> {
    pub names: [String; 3],
    pub expert: Option<usize>,
    pub inputs: Vec<&'a [f32]>,
}

struct Prepared<'a> {
    matrix: Matrix<'a>,
    cached: Option<Rc<Payload>>,
}

impl Prepared<'_> {
    fn view(&self) -> Matrix<'_> {
        let mut m = self.matrix;
        if let Some(bytes) = &self.cached {
            m.packed = bytes.packed();
            // Direct Metal buffers may have lane-transposed nibbles. A split
            // projection must stage the original checkpoint layout instead.
            if m.packed.is_some() { return m; }
            let (weights, params) = bytes.split_at(m.data.len());
            m.data = weights;
            if let Some(q) = &mut m.affine {
                (q.scales, q.biases) = params.split_at(q.scales.len());
            }
        }
        m
    }
}

impl Checkpoint {
    /// Map a trusted local checkpoint. Does not execute checkpoint code.
    ///
    /// # Safety
    /// The caller must ensure that no process modifies or truncates the mapped
    /// SafeTensors files during this call or until the checkpoint is dropped.
    /// A private file mapping does not give a snapshot of the underlying files.
    pub unsafe fn open(dir: &Path) -> Result<Self, String> {
        let config = json(&dir.join("config.json"))?;
        let index = dir.join("model.safetensors.index.json");
        let mut files = BTreeSet::new();
        let mut mapping = HashMap::new();
        if index.try_exists().map_err(|e| e.to_string())? {
            let index = json(&index)?;
            let map = index["weight_map"].as_object().filter(|m| !m.is_empty())
                .ok_or("missing or empty SafeTensors weight_map")?;
            for (tensor, file) in map {
                let file = file.as_str().ok_or("invalid shard name")?;
                let mut components = Path::new(file).components();
                if !matches!(components.next(), Some(Component::Normal(_)))
                    || components.next().is_some() || !file.ends_with(".safetensors")
                {
                    return Err(format!("invalid shard name: {file}"));
                }
                mapping.insert(tensor.clone(), file.to_owned());
                files.insert(file.to_owned());
            }
        } else {
            files.insert("model.safetensors".to_owned());
        }
        let mut entries = Vec::new();
        let mut entry_index = HashMap::new();
        let mut entry_names = Vec::new();
        let mut shards = Vec::new();
        let mut sources = Vec::new();
        for file in files {
            let path = dir.join(&file);
            // Follow symlinks (e.g. Hugging Face hub `snapshots/<rev> -> ../../blobs/<hash>`)
            // and check `fstat` on the open descriptor to ensure the target is a regular file.
            let source = File::open(&path).map_err(|e| format!("{file}: {e}"))?;
            let meta = source.metadata().map_err(|e| format!("{file}: {e}"))?;
            if !meta.is_file() || meta.len() < 8 {
                return Err(format!("not a regular SafeTensors file: {file}"));
            }
            // SAFETY: immutable model shards, mapped privately read-only. The map
            // is retained for every range, and no raw view escapes Checkpoint.
            let mmap = unsafe { MmapOptions::new().map_copy_read_only(&source) }
                .map_err(|e| format!("mapping {file}: {e}"))?;
            let tensors = SafeTensors::deserialize(&mmap).map_err(|e| format!("{file}: {e}"))?;
            for (name, tensor) in tensors.tensors() {
                if !mapping.is_empty() && mapping.get(&name) != Some(&file) {
                    return Err(format!("unexpected tensor {name} in {file}"));
                }
                let data = tensor.data();
                let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
                let entry = Entry {
                    shard: shards.len(), range: start..start + data.len(),
                    dtype: tensor.dtype(), shape: tensor.shape().to_vec(), packed: OnceCell::new(),
                    quant_meta: OnceCell::new(), native_quant: OnceCell::new(),
                    affine: OnceCell::new(), decoded: OnceCell::new(),
                };
                let idx = entries.len();
                if entry_index.insert(name.clone(), idx).is_some() {
                    return Err(format!("duplicate tensor {name}"));
                }
                entry_names.push(name);
                entries.push(entry);
            }
            shards.push(mmap);
            sources.push(source);
        }
        if entries.is_empty() || (!mapping.is_empty() && mapping.len() != entries.len()) {
            return Err("missing tensor(s) in SafeTensors checkpoint".into());
        }
        let prism = (config["model_type"] == "prism_hadamard_qwen35")
            .then(|| Prism::load(dir)).transpose()?;
        let generation = dir.join("generation_config.json");
        let gen_cfg = if generation.try_exists().map_err(|e| e.to_string())? {
            json(&generation)?
        } else { Value::Null };
        let eos = [&gen_cfg, &config, &config["text_config"]].into_iter()
            .find_map(|v| v.get("eos_token_id").filter(|item| !item.is_null()));
        let eos = match eos {
            Some(Value::Array(ids)) => ids.as_slice(),
            Some(id) => std::slice::from_ref(id),
            None => &[],
        }.iter().map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or("invalid eos_token_id"))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { dir: dir.to_path_buf(), config, eos, entries, entry_index, entry_names, aux_buffers: RefCell::new(HashMap::new()),
            qwen4_template: RefCell::new(None),
            mmap_metal: RefCell::new(HashMap::new()),
            shards, sources, experts: None, prism, gpu: OnceCell::new(),
            shared_budget: 0, shared_used: Cell::new(0),
            shared_id: NEXT_SHARED_ID.fetch_add(1, Ordering::Relaxed), shared_generation: 0,
            kv_fp16: false, target_quant: None, quant_lm_head: false, act_quant: ActQuantMode::Auto })
    }

    /// Store GQA KV caches in FP16 (`half`) instead of FP32, halving KV memory
    /// and long-context attention bandwidth while keeping softmax and accumulation in FP32.
    pub fn set_kv_fp16(&mut self, enabled: bool) {
        if self.kv_fp16 != enabled {
            *self.qwen4_template.borrow_mut() = None;
            self.kv_fp16 = enabled;
        }
    }

    pub fn kv_fp16(&self) -> bool { self.kv_fp16 }

    /// Quantize eligible target-model shared/dense projections at load time into `fmt`
    /// (e.g. `QuantFormat::NvFp4`, `MxFp4`, `Int8Row`, `Int4Row`). `None` uses on-disk format.
    pub fn set_target_quant(&mut self, fmt: Option<QuantFormat>) {
        if self.target_quant != fmt {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
            }
            *self.qwen4_template.borrow_mut() = None;
            self.shared_used.set(0);
            self.shared_generation = self.shared_generation.wrapping_add(1);
            self.target_quant = fmt;
        }
    }

    pub fn target_quant(&self) -> Option<QuantFormat> { self.target_quant }

    /// Allow 4-bit `--quant` target requantization to also requantize `lm_head`.
    /// Disabled by default so `lm_head` stays at native precision under 4-bit formats
    /// (preserving output logit fidelity at minimal memory cost).
    pub fn set_quant_lm_head(&mut self, enabled: bool) {
        if self.quant_lm_head != enabled {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
            }
            *self.qwen4_template.borrow_mut() = None;
            self.shared_used.set(0);
            self.shared_generation = self.shared_generation.wrapping_add(1);
            self.quant_lm_head = enabled;
        }
    }

    /// Set dynamic activation quantization mode (`Off`, `Auto`, `Int8`, `Fp8`, `MxFp4`).
    pub fn set_act_quant(&mut self, mode: ActQuantMode) {
        let changed = self.act_quant != mode;
        if changed && self.target_quant.is_none()
            && (self.act_quant == ActQuantMode::Int8 || mode == ActQuantMode::Int8)
        {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
            }
            *self.qwen4_template.borrow_mut() = None;
            self.shared_used.set(0);
            self.shared_generation = self.shared_generation.wrapping_add(1);
        }
        self.act_quant = mode;
        if let Some(gpu) = self.gpu.get() {
            gpu.set_act_quant(mode);
        }
    }

    pub fn act_quant(&self) -> ActQuantMode { self.act_quant }

    /// Reset the immutable projection and auxiliary cache. Tensors are admitted in
    /// first-use order, separately from routed experts. Zero disables it.
    pub fn set_shared_cache_bytes(&mut self, bytes: usize) {
        if self.shared_used.get() != 0 {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
                entry.decoded.take();
            }
            self.aux_buffers.borrow_mut().clear();
        }
        *self.qwen4_template.borrow_mut() = None;
        self.shared_budget = bytes;
        self.shared_used.set(0);
        self.shared_generation = self.shared_generation.wrapping_add(1);
    }

    pub(crate) fn shared_identity(&self) -> (u64, u64) {
        (self.shared_id, self.shared_generation)
    }

    pub(crate) fn qwen4_template(&self) -> Option<Rc<crate::qwen4::Qwen4Template>> {
        self.qwen4_template.borrow().clone()
    }

    pub(crate) fn set_qwen4_template(&self, tpl: Rc<crate::qwen4::Qwen4Template>) {
        *self.qwen4_template.borrow_mut() = Some(tpl);
    }

    /// Retained Metal buffers (including alignment) and decoded auxiliary bytes.
    pub fn shared_cache_bytes(&self) -> usize { self.shared_used.get() }

    /// Snapshot of current and lifetime peak physical memory, RSS, and Metal allocation.
    pub fn memory_stats(&self) -> crate::MemoryStats {
        self.gpu()
            .ok()
            .map_or_else(crate::MemoryStats::current_process, |g| g.memory_stats())
    }

    pub(crate) fn supports_resident_projections(&self) -> bool {
        self.shared_budget != 0 && self.prism.is_none()
    }

    pub(crate) fn expert_cache(&self) -> Option<std::cell::Ref<'_, ExpertCache>> {
        self.experts.as_ref().map(RefCell::borrow).filter(|cache| cache.stable())
    }

    pub(crate) fn slab_expert_cache(&self) -> Option<std::cell::Ref<'_, ExpertCache>> {
        self.experts
            .as_ref()
            .map(RefCell::borrow)
            .filter(|cache| cache.slab_enabled() && cache.budget() >= (64 << 20))
    }

    pub fn preflight_expert_slab(&self) -> Result<(), String> {
        let gpu = self.gpu()?;
        let Some(cache) = &self.experts else {
            return Err("expert cache is disabled (pass --expert-cache-mib >= 64)".into());
        };
        cache.borrow_mut().preflight_slab(gpu)
    }

    /// Return the expert cache budget whenever slab-backed residency is active,
    /// independent of decode's eviction-churn backoff (`stable()`), because
    /// layer-major batched prefill explicitly schedules experts in cache-bounded
    /// groups via `ensure_experts_resident`.
    pub(crate) fn prefill_expert_budget(&self) -> Option<usize> {
        self.experts
            .as_ref()
            .map(RefCell::borrow)
            .filter(|cache| cache.slab_enabled() && cache.budget() >= (64 << 20))
            .map(|cache| cache.budget())
    }

    pub(crate) fn clear_prefill_eviction_backoff(&self) {
        if let Some(cache) = &self.experts {
            cache.borrow_mut().clear_eviction_backoff();
        }
    }

    pub(crate) fn touch_experts_routes(&self, routes: &[crate::linear::attention::Route<'_>]) -> Result<(), String> {
        let gpu = self.gpu()?;
        let selected_buf = gpu.routed_selected_buf();
        let mut cache = self.experts.as_ref().ok_or("missing expert cache")?.borrow_mut();
        let cid = cache.id();
        for route in routes {
            let Some((names, table)) = &route.cache else { continue };
            let ids = &selected_buf[table.selected_start..table.selected_end];
            if ids.is_empty() { continue; }
            if let Some((scid, sgen, slot_map)) = &table.slot_map {
                let cur_gen = [
                    cache.key_generation(&names[0]),
                    cache.key_generation(&names[1]),
                    cache.key_generation(&names[2]),
                ];
                if *scid == cid && *sgen == cur_gen {
                    cache.touch_selected_slots(slot_map, ids)?;
                    continue;
                }
            }
            cache.touch_selected(names, ids)?;
        }
        Ok(())
    }

    /// Limit packed expert bytes, including scheduled reads. Zero restores mmap-only
    /// access. Retain the original file identities rather than reopening shard paths.
    pub fn set_expert_cache_bytes(&mut self, bytes: usize) -> Result<(), String> {
        *self.qwen4_template.borrow_mut() = None;
        self.experts = if bytes == 0 {
            None
        } else {
            let files = self.sources.iter().map(File::try_clone).collect::<Result<_, _>>()
                .map_err(|e| format!("duplicating shard for expert reader: {e}"))?;
            Some(RefCell::new(ExpertCache::new(files, bytes)?))
        };
        Ok(())
    }

    pub fn expert_stats(&self) -> Option<ExpertStats> {
        self.experts.as_ref().map(|cache| cache.borrow().stats())
    }

    /// Cumulative command-buffer waits for projections on this checkpoint.
    pub fn metal_waits(&self) -> u64 {
        self.gpu.get().map_or(0, Linear::waits)
    }

    /// Metal grids that projected multiple sequences against one weight tile.
    pub fn batched_dispatches(&self) -> u64 {
        self.gpu.get().map_or(0, Linear::batched_dispatches)
    }

    pub(crate) fn gpu(&self) -> Result<&Linear, String> {
        if self.gpu.get().is_none() {
            let gpu = Linear::new()?;
            gpu.set_act_quant(self.act_quant);
            self.gpu.set(gpu).map_err(|_| "Metal already initialized")?;
        }
        self.gpu.get().ok_or_else(|| "missing Metal device".into())
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    pub fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    pub fn text(&self) -> &Value {
        self.config.get("text_config").filter(|v| v.is_object()).unwrap_or(&self.config)
    }

    pub fn summary(&self) -> String {
        let cfg = self.text();
        format!("model_type={} text={} layers={} width={} shards={} tensors={} bits={} group={}",
            self.config["model_type"].as_str().unwrap_or("unknown"),
            cfg["model_type"].as_str().unwrap_or("unknown"), cfg["num_hidden_layers"],
            cfg["hidden_size"], self.shards.len(), self.entries.len(),
            self.config["quantization"]["bits"], self.config["quantization"]["group_size"])
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&str, Dtype, &[usize])> {
        self.entry_names.iter().zip(&self.entries).map(|(k, t)| (k.as_str(), t.dtype, t.shape.as_slice()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.entry_index.contains_key(name)
    }

    pub(crate) fn prism(&self) -> Option<&Prism> {
        self.prism.as_ref()
    }

    pub(crate) fn shared_budget(&self) -> usize {
        self.shared_budget
    }

    pub(crate) fn entry_id(&self, name: &str) -> Option<usize> {
        self.entry_index.get(name).copied()
    }

    fn entry(&self, name: &str) -> Result<&Entry, String> {
        self.entry_index.get(name).map(|&id| &self.entries[id])
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    fn data(&self, t: &Entry) -> &[u8] {
        &self.shards[t.shard][t.range.clone()]
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        Ok(&self.entry(name)?.shape)
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn raw_tensor(&self, name: &str) -> Result<(Dtype, &[usize], &[u8]), String> {
        let t = self.entry(name)?;
        Ok((t.dtype, &t.shape, self.data(t)))
    }

    pub(crate) fn values(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.entry(name)?;
        floats(t.dtype, self.data(t)).map_err(|e| format!("{name}: {e}"))
    }

    fn cached_values_entry<'a>(&'a self, entry: &'a Entry, name: &str) -> Result<Cow<'a, [f32]>, String> {
        if let Some(weights) = entry.decoded.get() { return Ok(Cow::Borrowed(weights)); }
        let weights = floats(entry.dtype, self.data(entry)).map_err(|e| format!("{name}: {e}"))?;
        let bytes = std::mem::size_of_val(weights.as_slice());
        let used = self.shared_used.get();
        if bytes > self.shared_budget - used || bytes == 0 { return Ok(Cow::Owned(weights)); }
        let stored = entry.decoded.get_or_init(|| weights.into_boxed_slice());
        self.shared_used.set(used + bytes);
        Ok(Cow::Borrowed(stored))
    }

    /// Decode small, repeatedly used norms and convolution filters once. A budget
    /// miss preserves the ordinary owned-vector path without retaining it.
    pub(crate) fn cached_values(&self, name: &str) -> Result<Cow<'_, [f32]>, String> {
        self.cached_values_entry(self.entry(name)?, name)
    }

    pub(crate) fn cached_values_by_id(&self, id: usize, name: &str) -> Result<Cow<'_, [f32]>, String> {
        self.cached_values_entry(&self.entries[id], name)
    }

    fn cached_f32_buffer_entry<'a>(&'a self, entry: &'a Entry, name: &str) -> Result<Option<&'a Packed>, String> {
        if let Some(packed) = entry.packed.get() { return Ok(Some(packed)); }
        if self.shared_budget == 0 { return Ok(None); }
        let values = self.cached_values_entry(entry, name)?;
        let bytes = std::mem::size_of_val(values.as_ref());
        let used = self.shared_used.get();
        let remaining = self.shared_budget.saturating_sub(used);
        if bytes == 0 || bytes > remaining { return Ok(None); }
        // SAFETY: `values` is a valid contiguous &[f32] slice of `bytes` bytes.
        let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
        if let Some(buffer) = self.gpu()?.pack(values.len(), raw, None, remaining) {
            let alloc = buffer.bytes;
            entry.packed.set(buffer).map_err(|_| "duplicate cached f32 buffer")?;
            self.shared_used.set(used + alloc);
        }
        Ok(entry.packed.get())
    }

    /// Cache a decoded 1D F32 weight vector in a persistent Metal buffer to avoid
    /// copying it into staging on every token. Returns `None` if over budget.
    pub(crate) fn cached_f32_buffer(&self, name: &str) -> Result<Option<&Packed>, String> {
        self.cached_f32_buffer_entry(self.entry(name)?, name)
    }

    pub(crate) fn cached_f32_buffer_by_id(&self, id: usize, name: &str) -> Result<Option<&Packed>, String> {
        self.cached_f32_buffer_entry(&self.entries[id], name)
    }

    /// Cache a composite immutable F32 auxiliary buffer (such as a layer's packed
    /// resident attention weights) across fresh requests when within shared budget.
    pub(crate) fn cached_aux_f32_buffer(&self, key: &str, values: &[f32]) -> Result<Option<Rc<Packed>>, String> {
        if self.shared_budget == 0 || values.is_empty() { return Ok(None); }
        if let Some(buf) = self.aux_buffers.borrow().get(key) {
            return Ok(Some(buf.clone()));
        }
        let bytes = std::mem::size_of_val(values);
        let used = self.shared_used.get();
        let remaining = self.shared_budget.saturating_sub(used);
        if bytes > remaining { return Ok(None); }
        // SAFETY: `values` is a valid contiguous &[f32] slice of `bytes` bytes.
        let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
        let Some(buffer) = self.gpu()?.pack(values.len(), raw, None, remaining) else { return Ok(None) };
        let alloc = buffer.bytes;
        let rc = Rc::new(buffer);
        self.aux_buffers.borrow_mut().insert(key.to_owned(), rc.clone());
        self.shared_used.set(used + alloc);
        Ok(Some(rc))
    }

    fn mmap_metal_range(&self, shard: usize, range: &Range<usize>) -> Result<Option<(*mut std::ffi::c_void, usize)>, String> {
        let key = (shard, range.start, range.end);
        if let Some(buf) = self.mmap_metal.borrow().get(&key) {
            return Ok(Some((buf.handle.as_ptr(), buf.offset)));
        }
        let slice = &self.shards[shard][range.clone()];
        // SAFETY: `self.mmap_metal` exclusively owns `Packed` and is declared
        // strictly before `self.shards`, so every MTLBuffer is dropped before
        // `self.shards` unmaps. Returned raw pointers are only used while `&self`
        // is borrowed.
        let Some(buf) = (unsafe { self.gpu()?.wrap_readonly(slice) }) else {
            return Ok(None);
        };
        let ret = (buf.handle.as_ptr(), buf.offset);
        self.mmap_metal.borrow_mut().insert(key, buf);
        Ok(Some(ret))
    }

    /// Zero-copy Metal buffer handles `(w, s, b)` + `(rows, cols)` for a
    /// 2D 8-bit group-64 BF16-parameter affine tensor (e.g. `embed_tokens`),
    /// copying 0 bytes into RAM. Pointers remain valid while `&self` is borrowed.
    pub(crate) fn q8_affine_mmap_ptrs(
        &self,
        base: &str,
    ) -> Result<Option<([(*mut std::ffi::c_void, usize); 3], usize, usize)>, String> {
        let Some(&id) = self.entry_index.get(&format!("{base}.weight")) else {
            return Ok(None);
        };
        if !self.entry_index.contains_key(&format!("{base}.scales"))
            || !self.entry_index.contains_key(&format!("{base}.biases"))
        {
            return Ok(None);
        }
        let entry = &self.entries[id];
        if entry.shape.len() != 2 || entry.dtype != Dtype::U32 {
            return Ok(None);
        }
        let aff = self.affine_layout(base, entry, entry.shape[1])?;
        if aff.bits != 8 || aff.group != 64 || aff.dtype != Dtype::BF16 {
            return Ok(None);
        }
        let rows = entry.shape[0];
        let cols = entry.shape[1] * 4;
        if cols == 0 || !cols.is_multiple_of(64) {
            return Ok(None);
        }
        let Some(wb) = self.mmap_metal_range(entry.shard, &entry.range)? else { return Ok(None) };
        let Some(sb) = self.mmap_metal_range(aff.scales.0, &aff.scales.1)? else { return Ok(None) };
        let Some(bb) = self.mmap_metal_range(aff.biases.0, &aff.biases.1)? else { return Ok(None) };
        Ok(Some(([wb, sb, bb], rows, cols)))
    }

    pub(crate) fn integers(&self, name: &str) -> Result<Vec<i64>, String> {
        let t = self.entry(name)?;
        let data = self.data(t);
        if data.len() > 1 << 20 {
            return Err(format!("oversized integer table {name}"));
        }
        match t.dtype {
            Dtype::I64 => Ok(data.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()),
            Dtype::I32 => Ok(data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
            Dtype::U32 => Ok(data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
            _ => Err(format!("unsupported integer table {name}: {:?}", t.dtype)),
        }
    }

    fn matrix_entry<'a>(&'a self, t: &'a Entry, base: &str, expert: Option<usize>) -> Result<Matrix<'a>, String> {
        let (count, index, rows, cols) = match (t.shape.as_slice(), expert) {
            (&[r, c], None) => (1, 0, r, c),
            (&[n, r, c], Some(i)) if i < n => (n, i, r, c),
            _ => return Err(format!("{base}: invalid shape {:?} for expert {expert:?}", t.shape)),
        };
        if rows == 0 || cols == 0 || cols > 1_048_576 {
            return Err(format!("invalid matrix size for {base}: {:?}", t.shape));
        }
        let part = |shard: usize, range: &Range<usize>| {
            let bytes = &self.shards[shard][range.clone()];
            let size = bytes.len() / count;
            &bytes[index * size..(index + 1) * size]
        };
        let mut matrix = Matrix {
            rows,
            width: cols,
            dtype: t.dtype,
            data: part(t.shard, &t.range),
            affine: None,
            packed: None,
            quant: None,
            native_quant: None,
        };
        if matches!(t.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
            return Ok(matrix);
        }
        if matches!(t.dtype, Dtype::U32 | Dtype::U8) {
            // Check for native on-disk NVFP4 / MXFP4 / MXFP8 SafeTensors checkpoints first.
            if let Some(nq) = self.try_native_quant_layout(base, t, cols)? {
                matrix.width = nq.cols;
                matrix.native_quant = Some(NativeQuant {
                    format: nq.format,
                    scales: part(nq.scales.0, &nq.scales.1),
                    tensor_scale: nq.tensor_scale,
                });
                return Ok(matrix);
            }
        }
        if t.dtype != Dtype::U32 {
            return Err(format!("unsupported weight dtype {:?} for {base}", t.dtype));
        }
        let layout = match t.affine.get() {
            Some(layout) => layout,
            None => {
                let layout = self.affine_layout(base, t, cols)?;
                t.affine.get_or_init(|| Box::new(layout))
            }
        };
        matrix.width = cols * 32 / layout.bits;
        matrix.affine = Some(Affine {
            bits: layout.bits, group: layout.group, dtype: layout.dtype,
            scales: part(layout.scales.0, &layout.scales.1), biases: part(layout.biases.0, &layout.biases.1),
        });
        Ok(matrix)
    }

    fn quant_spec(&self, base: &str) -> (&Value, &Value) {
        fn lookup<'a>(table: &'a Value, base: &str) -> Option<&'a Value> {
            table
                .get(base)
                .or_else(|| base.strip_prefix("language_model.").and_then(|k| table.get(k)))
                .or_else(|| {
                    if !base.starts_with("language_model.") {
                        table.get(&format!("language_model.{base}"))
                    } else {
                        None
                    }
                })
        }
        let defaults = self
            .config
            .get("quantization")
            .unwrap_or(&self.config["quantization_config"]);
        let spec = lookup(defaults, base)
            .or_else(|| self.config.get("quantization_config").and_then(|t| lookup(t, base)))
            .unwrap_or(defaults);
        (defaults, spec)
    }

    fn try_native_quant_layout<'a>(
        &'a self,
        base: &str,
        t: &'a Entry,
        raw_cols: usize,
    ) -> Result<Option<&'a NativeQuantLayout>, String> {
        if let Some(existing) = t.native_quant.get() {
            return Ok(Some(existing));
        }
        let (defaults, spec) = self.quant_spec(base);
        let Some(mode) = spec.get("mode").or_else(|| defaults.get("mode")).and_then(Value::as_str) else {
            return Ok(None);
        };
        let fmt = match mode {
            "nvfp4" => QuantFormat::NvFp4,
            "mxfp4" => QuantFormat::MxFp4,
            "mxfp8" => QuantFormat::MxFp8,
            _ => return Ok(None),
        };
        let bytes_per_elem_num = match t.dtype {
            Dtype::U32 => 4usize,
            Dtype::U8 => 1usize,
            _ => return Ok(None),
        };
        let cols = match fmt {
            QuantFormat::NvFp4 | QuantFormat::MxFp4 => raw_cols * bytes_per_elem_num * 2,
            QuantFormat::MxFp8 => raw_cols * bytes_per_elem_num,
            _ => return Ok(None),
        };
        let scales = self.entry(&format!("{base}.scales"))?;
        let group = if fmt == QuantFormat::NvFp4 { 16 } else { 32 };
        let mut expected = t.shape.clone();
        *expected.last_mut().unwrap() = cols / group;
        if scales.shape != expected || scales.dtype != Dtype::U8 {
            return Err(format!(
                "invalid {mode} scales for {base}: expected {expected:?} U8, found {:?} {:?}",
                scales.shape, scales.dtype
            ));
        }
        let mut tensor_scale = 1.0f32;
        if fmt == QuantFormat::NvFp4 {
            for suffix in ["tensor_scale", "weight_scale_2", "global_scale"] {
                let sname = format!("{base}.{suffix}");
                if let Some(&sid) = self.entry_index.get(&sname) {
                    let se = &self.entries[sid];
                    let v = floats(se.dtype, self.data(se))?;
                    if let Some(&first) = v.first() {
                        if first > 0.0 && first.is_finite() {
                            tensor_scale = first;
                            break;
                        }
                    }
                }
            }
        }
        let layout = NativeQuantLayout {
            format: fmt,
            cols,
            scales: (scales.shard, scales.range.clone()),
            tensor_scale,
        };
        Ok(Some(t.native_quant.get_or_init(|| Box::new(layout))))
    }

    fn matrix(&self, base: &str, expert: Option<usize>) -> Result<(&Entry, Matrix<'_>), String> {
        let t = self.entry(&format!("{base}.weight"))?;
        Ok((t, self.matrix_entry(t, base, expert)?))
    }

    fn affine_layout(&self, base: &str, t: &Entry, cols: usize) -> Result<AffineLayout, String> {
        let (defaults, spec) = self.quant_spec(base);
        let bits = spec.get("bits").or_else(|| defaults.get("bits")).and_then(Value::as_u64).unwrap_or(0) as usize;
        let group = spec.get("group_size").or_else(|| defaults.get("group_size")).and_then(Value::as_u64).unwrap_or(0) as usize;
        let mode = spec.get("mode").or_else(|| defaults.get("mode"));
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(group, 32 | 64 | 128)
            || mode.is_some_and(|m| m != "affine")
            || !(cols * 32).is_multiple_of(bits * group)
        {
            return Err(format!("unsupported quantization or packed width for {base}: bits={bits}, group={group}, mode={}", mode.unwrap_or(&Value::Null)));
        }
        let scales = self.entry(&format!("{base}.scales"))?;
        let biases = self.entry(&format!("{base}.biases"))?;
        let mut expected = t.shape.clone();
        *expected.last_mut().unwrap() = cols * 32 / bits / group;
        if scales.shape != expected || biases.shape != expected || scales.dtype != biases.dtype
            || !matches!(scales.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        {
            return Err(format!("invalid scales/biases for {base}: expected {expected:?}, found {:?} and {:?}", scales.shape, biases.shape));
        }
        Ok(AffineLayout {
            bits, group, dtype: scales.dtype,
            scales: (scales.shard, scales.range.clone()), biases: (biases.shard, biases.range.clone()),
        })
    }

    fn row_matrix_into(&self, m: Matrix<'_>, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        if row >= m.rows {
            return Err(format!("row {row} outside {base} ({} rows)", m.rows));
        }
        let start = dst.len();
        let bytes = row_bytes(m.data, m.rows, row);
        if let Some(q) = m.affine {
            if q.bits == 4 && q.group == 64 && q.dtype == Dtype::BF16 && m.width.is_multiple_of(64) {
                let s_bytes = row_bytes(q.scales, m.rows, row);
                let b_bytes = row_bytes(q.biases, m.rows, row);
                dst.resize(start + m.width, 0.0);
                let out = &mut dst[start..];
                for g in 0..(m.width / 64) {
                    let s = f32::from_bits(u32::from(u16::from_le_bytes([s_bytes[2 * g], s_bytes[2 * g + 1]])) << 16);
                    let b = f32::from_bits(u32::from(u16::from_le_bytes([b_bytes[2 * g], b_bytes[2 * g + 1]])) << 16);
                    if !s.is_finite() || !b.is_finite() || !(15.0 * s + b).is_finite() {
                        return Err("non-finite checkpoint values".into());
                    }
                    let chunk = &bytes[g * 32..(g + 1) * 32];
                    let gout = &mut out[g * 64..(g + 1) * 64];
                    for (pair, &byte) in gout.chunks_exact_mut(2).zip(chunk) {
                        pair[0] = (byte & 15) as f32 * s + b;
                        pair[1] = (byte >> 4) as f32 * s + b;
                    }
                }
                if let Some(prism) = &self.prism {
                    prism.embedding(&format!("{base}.weight"), out)?;
                    if !out.iter().all(|v| v.is_finite()) {
                        return Err(format!("non-finite embedding row {row} in {base}"));
                    }
                }
                return Ok(out.len());
            } else if q.bits == 8 && q.group == 64 && q.dtype == Dtype::BF16 && m.width.is_multiple_of(64) {
                let s_bytes = row_bytes(q.scales, m.rows, row);
                let b_bytes = row_bytes(q.biases, m.rows, row);
                dst.resize(start + m.width, 0.0);
                let out = &mut dst[start..];
                for g in 0..(m.width / 64) {
                    let s = f32::from_bits(u32::from(u16::from_le_bytes([s_bytes[2 * g], s_bytes[2 * g + 1]])) << 16);
                    let b = f32::from_bits(u32::from(u16::from_le_bytes([b_bytes[2 * g], b_bytes[2 * g + 1]])) << 16);
                    if !s.is_finite() || !b.is_finite() || !(255.0 * s + b).is_finite() {
                        return Err("non-finite checkpoint values".into());
                    }
                    let chunk = &bytes[g * 64..(g + 1) * 64];
                    let gout = &mut out[g * 64..(g + 1) * 64];
                    for (dst_v, &byte) in gout.iter_mut().zip(chunk) {
                        *dst_v = byte as f32 * s + b;
                    }
                }
                if let Some(prism) = &self.prism {
                    prism.embedding(&format!("{base}.weight"), out)?;
                    if !out.iter().all(|v| v.is_finite()) {
                        return Err(format!("non-finite embedding row {row} in {base}"));
                    }
                }
                return Ok(out.len());
            } else {
                let scales = floats(q.dtype, row_bytes(q.scales, m.rows, row))?;
                let biases = floats(q.dtype, row_bytes(q.biases, m.rows, row))?;
                dst.reserve(m.width);
                for i in 0..m.width {
                    let bit = i * q.bits;
                    let pos = bit / 8;
                    let pair = u16::from_le_bytes([bytes[pos], bytes.get(pos + 1).copied().unwrap_or(0)]);
                    let code = (pair >> (bit % 8)) & ((1 << q.bits) - 1);
                    dst.push(code as f32 * scales[i / q.group] + biases[i / q.group]);
                }
            }
        } else {
            let v = floats(m.dtype, bytes)?;
            dst.extend_from_slice(&v);
        }
        let slice = &mut dst[start..];
        if let Some(prism) = &self.prism {
            prism.embedding(&format!("{base}.weight"), slice)?;
        }
        if !slice.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite embedding row {row} in {base}"));
        }
        Ok(slice.len())
    }

    fn row_matrix(&self, m: Matrix<'_>, base: &str, row: usize) -> Result<Vec<f32>, String> {
        let mut x = Vec::with_capacity(m.width);
        self.row_matrix_into(m, base, row, &mut x)?;
        Ok(x)
    }

    /// Lookup an embedding without touching other rows of its weight table.
    pub fn row(&self, base: &str, row: usize) -> Result<Vec<f32>, String> {
        let (_, m) = self.matrix(base, None)?;
        self.row_matrix(m, base, row)
    }

    pub(crate) fn row_by_id(&self, id: usize, base: &str, row: usize) -> Result<Vec<f32>, String> {
        let m = self.matrix_entry(&self.entries[id], base, None)?;
        self.row_matrix(m, base, row)
    }

    pub(crate) fn row_into(&self, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        let (_, m) = self.matrix(base, None)?;
        self.row_matrix_into(m, base, row, dst)
    }

    pub(crate) fn row_into_by_id(&self, id: usize, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        let m = self.matrix_entry(&self.entries[id], base, None)?;
        self.row_matrix_into(m, base, row, dst)
    }

    pub fn linear(&self, base: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        self.project_many(&[(base, None, x)]).map(|mut v| v.remove(0))
    }

    fn projection_matrix_entry<'a>(&'a self, entry: &'a Entry, mut matrix: Matrix<'a>, base: &str, expert: Option<usize>)
        -> Result<Matrix<'a>, String>
    {
        if self.shared_budget == 0 || expert.is_some() || base.contains(".experts.") {
            return Ok(matrix);
        }
        let used = self.shared_used.get();
        let remaining = self.shared_budget.saturating_sub(used);
        if entry.packed.get().is_none() {
            // 1) Native on-disk NVFP4 / MXFP4 / MXFP8 weights (zero re-quantization!)
            if let Some(nq) = matrix.native_quant {
                let qm = QuantMatrix::from_raw_planes(
                    nq.format,
                    matrix.rows,
                    matrix.width,
                    matrix.data,
                    nq.scales,
                    nq.tensor_scale,
                )?;
                if qm.as_bytes().len() <= remaining {
                    if let Some(buffer) = self.gpu()?.upload_quant_packed(qm.as_bytes(), nq.format, qm.tensor_scale()) {
                        let bytes = buffer.bytes;
                        entry.packed.set(buffer).map_err(|_| "duplicate shared projection")?;
                        let _ = entry.quant_meta.set((nq.format, qm.tensor_scale()));
                        self.shared_used.set(used + bytes);
                    }
                }
                matrix.packed = entry.packed.get();
                matrix.quant = entry.quant_meta.get().copied();
                return Ok(matrix);
            }
            // 2) Runtime target quantization (`--quant <fmt>` or `--act-quant int8` on 8-bit shared weights).
            let eff_fmt = match self.target_quant {
                Some(fmt) => Some(fmt),
                None if self.act_quant == ActQuantMode::Int8
                    && matrix.affine.is_some_and(|a| a.bits == 8) =>
                {
                    Some(QuantFormat::Int8Row)
                }
                None => None,
            };
            let is_tiny_router_or_gate = (matrix.affine.is_none()
                && ((matrix.rows <= 512
                    && (base.ends_with(".gate")
                        || base.contains(".w_decay_beta")
                        || base.ends_with(".wk")
                        || base.ends_with(".weights_proj")
                        || base.contains("mix_weight")))
                    || base.ends_with(".eagle_linear")))
                || base.contains(".mtp.");
            // Qwen4's singular `.shared_expert.` runs through resident_moe's affine indirect table.
            let is_qwen4_resident_shared = base.contains(".shared_expert.");
            let is_lm_head = base.ends_with(".lm_head") || base == "lm_head";
            let eligible = eff_fmt.is_some_and(|fmt| {
                let is_4bit = matches!(
                    fmt,
                    QuantFormat::Int4Affine
                        | QuantFormat::MxInt4
                        | QuantFormat::MxFp4
                        | QuantFormat::NvFp4
                        | QuantFormat::Int4Row
                );
                !is_tiny_router_or_gate
                    && !is_qwen4_resident_shared
                    && !(is_lm_head && is_4bit && !self.quant_lm_head)
                    && !base.contains(".switch_mlp.")
                    && matrix.rows >= 64
                    && matrix.width >= 256
                    && matrix.width.is_multiple_of(fmt.cols_alignment())
            });
            if let (Some(fmt), true) = (eff_fmt, eligible) {
                let qm = QuantMatrix::from_checkpoint_matrix(
                    fmt,
                    matrix.rows,
                    matrix.width,
                    matrix.dtype,
                    matrix.data,
                    matrix.affine,
                )?;
                if qm.as_bytes().len() <= remaining {
                    if let Some(buffer) = self.gpu()?.upload_quant_packed(qm.as_bytes(), fmt, qm.tensor_scale()) {
                        let bytes = buffer.bytes;
                        entry.packed.set(buffer).map_err(|_| "duplicate shared projection")?;
                        let _ = entry.quant_meta.set((fmt, qm.tensor_scale()));
                        self.shared_used.set(used + bytes);
                    }
                }
                matrix.packed = entry.packed.get();
                matrix.quant = entry.quant_meta.get().copied();
                return Ok(matrix);
            }
            // 3) Default native affine / dense packing.
            if matrix.data.len() <= remaining {
                let gpu = self.gpu()?;
                // Muse's dense 4-bit projections use the checkpoint layout directly.
                // Read into Metal storage to avoid faulting a second copy into the mmap.
                let direct = if let Some(q) = entry.affine.get().filter(|q| {
                    self.text()["model_type"] == "muse_glimmer_text" && q.bits == 4 && q.group == 64
                        && q.dtype == Dtype::BF16 && q.scales.1.len() <= (remaining - matrix.data.len()) / 2
                }) {
                    gpu.pack_from_files(matrix.data.len(), q.scales.1.len(), [
                        (&self.sources[entry.shard], entry.range.start as u64),
                        (&self.sources[q.scales.0], q.scales.1.start as u64),
                        (&self.sources[q.biases.0], q.biases.1.start as u64),
                    ]).map_err(|e| format!("{base}: reading projection: {e}"))?
                } else { None };
                if let Some(buffer) = direct.or_else(|| gpu.pack(matrix.width, matrix.data, matrix.affine, remaining)) {
                    let bytes = buffer.bytes;
                    entry.packed.set(buffer).map_err(|_| "duplicate shared projection")?;
                    self.shared_used.set(used + bytes);
                }
            }
        }
        matrix.packed = entry.packed.get();
        matrix.quant = entry.quant_meta.get().copied();
        Ok(matrix)
    }

    // Only whole shared projections are candidates. Embedding row reads,
    // attention shape probes and expert slices never populate this cache.
    pub(crate) fn projection_matrix(&self, base: &str, expert: Option<usize>) -> Result<Matrix<'_>, String> {
        let (entry, matrix) = self.matrix(base, expert)?;
        self.projection_matrix_entry(entry, matrix, base, expert)
    }

    pub(crate) fn projection_matrix_by_id(&self, id: usize, base: &str) -> Result<Matrix<'_>, String> {
        let entry = &self.entries[id];
        let matrix = self.matrix_entry(entry, base, None)?;
        self.projection_matrix_entry(entry, matrix, base, None)
    }

    fn prepare_matrix(&self, base: &str, expert: Option<usize>) -> Result<Prepared<'_>, String> {
        let matrix = self.projection_matrix(base, expert)?;
        let cached = match (&self.experts, expert) {
            (Some(cache), Some(i)) => cache.borrow_mut().get(base, i)?,
            _ => None,
        };
        Ok(Prepared { matrix, cached })
    }

    /// Resolve each selected plane once, even when several rows share it.
    /// Rotated checkpoints need the ordinary per-projection input transform.
    pub(crate) fn try_swiglu(&self, groups: &[SwiGlu<'_>]) -> Result<Option<Vec<Vec<f32>>>, String> {
        if self.prism.is_some() { return Ok(None); }
        let mut blocks = Vec::with_capacity(groups.len());
        for g in groups {
            let [gate, up, down] = &g.names;
            blocks.push([self.prepare_matrix(gate, g.expert)?, self.prepare_matrix(up, g.expert)?,
                self.prepare_matrix(down, g.expert)?]);
        }
        let views: Vec<_> = blocks.iter().zip(groups).map(|(block, group)| {
            (block.each_ref().map(Prepared::view), group.inputs.as_slice())
        }).collect();
        let Some(output) = self.gpu()?.swiglu(&views)? else { return Ok(None) };
        let mut rows = output.iter();
        for g in groups {
            if !rows.by_ref().take(g.inputs.len()).flatten().all(|v| v.is_finite()) {
                let plane = g.expert.map(|id| format!(" expert {id}")).unwrap_or_default();
                return Err(format!("{}{plane}: non-finite SwiGLU output", g.names[2]));
            }
        }
        Ok(Some(output))
    }

    /// Resident attention consumes the projections directly, without a host rotation.
    pub(crate) fn attention_matrix(&self, name: &str) -> Result<Matrix<'_>, String> {
        if self.prism.is_some() { return Err("Prism requires transformed projections".into()); }
        self.matrix(name, None).map(|(_, m)| m)
    }

    fn projection_input<'a>(&self, base: &str, x: &'a [f32], width: usize) -> Result<Cow<'a, [f32]>, String> {
        if x.len() != width {
            return Err(format!("{base}: expected width {width}, got {}", x.len()));
        }
        let mut input = Cow::Borrowed(x);
        if let Some(prism) = &self.prism {
            let name = format!("{base}.weight");
            if prism.applies(&name) {
                prism.input(&name, input.to_mut())?;
            }
        }
        Ok(input)
    }

    pub(crate) fn greedy_head(&self, base: &str, vocab: usize, inputs: &[&[f32]]) -> Result<Vec<u32>, String> {
        if inputs.is_empty() { return Ok(Vec::new()); }
        let m = self.projection_matrix(base, None)?;
        if m.rows != vocab || m.rows == 0 || inputs.len() > 4_194_304 / m.rows {
            return Err(format!("{base}: invalid vocabulary projection size"));
        }
        let prepared = inputs.iter().map(|x| self.projection_input(base, x, m.width))
            .collect::<Result<Vec<_>, _>>()?;
        let inputs: Vec<_> = prepared.iter().map(|v| v.as_ref()).collect();
        self.gpu()?.greedy(&m, &inputs)
            .map_err(|e| format!("{base}: {e}"))
    }

    pub fn expert(&self, base: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        self.prefetch_expert(base, expert)?;
        self.project_many(&[(base, Some(expert), x)]).map(|mut v| v.remove(0))
    }

    /// Schedule the exact weight/scale/bias ranges of a selected stacked expert.
    pub(crate) fn prefetch_expert(&self, base: &str, index: usize) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        // A scheduled key already passed the same immutable shape and range checks.
        if cache.borrow().contains(base, index) { return Ok(()); }
        let (_, m) = self.matrix(base, Some(index))?;
        let mut ranges = Vec::with_capacity(3);
        let mut add = |suffix: &str, len: usize| -> Result<(), String> {
            let entry = self.entry(&format!("{base}.{suffix}"))?;
            // matrix validated the expert index and matching leading dimensions.
            let start = entry.range.start + index * len;
            ranges.push((entry.shard, start..start + len));
            Ok(())
        };
        add("weight", m.data.len())?;
        if let Some(q) = m.affine {
            add("scales", q.scales.len())?;
            add("biases", q.biases.len())?;
        }
        let lanes = m.affine.is_some_and(|q| q.lane_packed(m.width));
        cache.borrow_mut().schedule(base, index, ranges, Some((self.gpu()?, lanes)))
    }

    /// Bulk-ensure all `unique_ids` experts of `switch_names` (gate/up/down) are resident
    /// in slab-backed Metal buffers, pipelining disk reads up to 6 planes ahead while
    /// preserving bounded LRU residency and accurate hit/miss/byte counters.
    pub(crate) fn ensure_experts_resident(
        &self,
        switch_names: &[String; 3],
        unique_ids: &[u32],
        hot_ids: &[u32],
        expected_bytes: [u32; 3],
    ) -> Result<([[u64; 3]; 256], Vec<*mut std::ffi::c_void>), String> {
        let Some(cache) = &self.experts else {
            return Err("batched prefill MoE requires an active expert cache".into());
        };
        if !cache.borrow().slab_enabled() {
            return Err("expert cache slabs unavailable".into());
        }
        // Pass 1: promote already-resident planes of this layer to the protected LRU tail
        // BEFORE scheduling missing planes so evictions from probationary head never evict
        // experts needed by this exact layer/group.
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                        if ready {
                            if attempt == 0 {
                                let _ = rw.get_scan(name, id)?;
                            }
                        } else {
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() {
                break;
            }
            // Pipeline up to 24 disk reads ahead across the 4-thread reader pool
            // without blocking the sync_channel(32) queue, then resolve cleanly.
            const PIPE: usize = 64;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let _ = cache.borrow_mut().get(&switch_names[j], id)?;
            }
        }
        // Promote this layer's hottest experts into the protected SLRU segment so
        // bounded-cache prefills retain hot experts across all layers instead of
        // letting late-layer cold tail experts evict early-layer hot experts.
        if !hot_ids.is_empty() {
            let mut rw = cache.borrow_mut();
            for &id_u32 in hot_ids {
                let id = id_u32 as usize;
                for name in switch_names {
                    rw.promote_hot(name, id);
                }
            }
        }
        let rw = cache.borrow();
        let tg = rw.ready_addrs(&switch_names[0]).ok_or("missing gate ready_addrs")?;
        let tu = rw.ready_addrs(&switch_names[1]).ok_or("missing up ready_addrs")?;
        let td = rw.ready_addrs(&switch_names[2]).ok_or("missing down ready_addrs")?;
        let mut addrs = [[0u64; 3]; 256];
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (g, gl) = tg[id];
            let (u, ul) = tu[id];
            let (d, dl) = td[id];
            if g == 0 || u == 0 || d == 0
                || gl != expected_bytes[0] || ul != expected_bytes[1] || dl != expected_bytes[2]
            {
                return Err(format!("expert {id} incomplete after bulk load"));
            }
            addrs[id] = [g, u, d];
        }
        let slabs = rw.slab_handles().to_vec();
        Ok((addrs, slabs))
    }

    /// Touch LRU entries for a completed 2-plane (w1/w2) MoE layer.
    pub(crate) fn touch_experts_2(&self, names: &[String; 2], ids: &[u32]) -> Result<(), String> {
        let mut cache = self.experts.as_ref().ok_or("missing expert cache")?.borrow_mut();
        cache.touch_selected_2(names, ids)
    }

    /// Bulk-ensure `unique_ids` experts of a 2-plane MoE layer (e.g. Mistral 5 w1/w2)
    /// are resident in slabbed Metal storage, pipelining up to 24 concurrent disk reads.
    /// Returns `Ok(true)` if all requested experts fit and are ready in slabbed GPU memory,
    /// or `Ok(false)` if the bounded cache budget is too small to hold them simultaneously.
    /// Non-blocking prefetch of ONLY the exact selected missing experts for a 2-plane MoE
    /// layer into the background reader pool, overlapping storage reads with GPU attention/FFN.
    pub(crate) fn prefetch_experts_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        let missing: Vec<(usize, usize)> = {
            let ro = cache.borrow();
            if !ro.slab_enabled() {
                return Ok(());
            }
            let need = unique_ids.len().saturating_mul(2).saturating_mul(expected_bytes as usize);
            if need > ro.budget() / 4 {
                return Ok(());
            }
            let mut out = Vec::new();
            for &id_u32 in unique_ids {
                let id = id_u32 as usize;
                for (j, name) in switch_names.iter().enumerate() {
                    if !ro.contains(name, id) {
                        out.push((j, id));
                    }
                }
            }
            out
        };
        // Bound non-blocking queue depth to channel capacity (1024 for >=256 MiB cache).
        for &(j, id) in missing.iter().take(1024) {
            self.prefetch_expert(&switch_names[j], id)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_experts_resident_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        self.ensure_experts_resident_2_mode(switch_names, unique_ids, expected_bytes, false)
    }

    pub(crate) fn ensure_experts_resident_2_scan(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        self.ensure_experts_resident_2_mode(switch_names, unique_ids, expected_bytes, true)
    }

    fn ensure_experts_resident_2_mode(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
        scan_mode: bool,
    ) -> Result<bool, String> {
        let Some(cache) = &self.experts else {
            return Ok(false);
        };
        {
            let ro = cache.borrow();
            if !ro.slab_enabled() {
                return Ok(false);
            }
            let need = unique_ids.len().saturating_mul(2).saturating_mul(expected_bytes as usize);
            if need > ro.budget() {
                return Ok(false);
            }
        }
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes);
                        if ready {
                            if attempt == 0 {
                                let _ = if scan_mode { rw.get_scan(name, id)? } else { rw.get(name, id)? };
                            }
                        } else {
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() {
                break;
            }
            const PIPE: usize = 64;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let mut rw = cache.borrow_mut();
                let _ = if scan_mode { rw.get_scan(&switch_names[j], id)? } else { rw.get(&switch_names[j], id)? };
            }
        }
        let rw = cache.borrow();
        let (Some(t0), Some(t1)) = (rw.ready_addrs(&switch_names[0]), rw.ready_addrs(&switch_names[1])) else {
            return Ok(false);
        };
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (a0, l0) = t0[id];
            let (a1, l1) = t1[id];
            if a0 == 0 || a1 == 0 || l0 != expected_bytes || l1 != expected_bytes {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn expert_plane_bytes(&self, base: &str) -> Result<u32, String> {
        let (_, m) = self.matrix(base, Some(0))?;
        let mut total = m.data.len();
        if let Some(q) = m.affine {
            total += q.scales.len() + q.biases.len();
        }
        u32::try_from(total).map_err(|_| format!("{base}: expert plane exceeds u32"))
    }

    pub(crate) fn expert_affine_spec(&self, base: &str) -> Result<Option<(usize, usize, Dtype)>, String> {
        let (_, m) = self.matrix(base, Some(0))?;
        Ok(m.affine.map(|q| (q.bits, q.group, q.dtype)))
    }

    /// Return byte size of one expert plane of an MXFP4 (`bits=4, group=32, U8` scales)
    /// stacked `[experts, rows, cols/8]` weight + `[experts, rows, cols/32]` scales tensor.
    pub(crate) fn mxfp4_plane_bytes(&self, base: &str) -> Result<Option<u32>, String> {
        let (defaults, spec) = self.quant_spec(base);
        let mode = spec.get("mode").or_else(|| defaults.get("mode")).and_then(Value::as_str);
        let bits = spec.get("bits").or_else(|| defaults.get("bits")).and_then(Value::as_u64);
        let group = spec.get("group_size").or_else(|| defaults.get("group_size")).and_then(Value::as_u64);
        if mode != Some("mxfp4") || bits != Some(4) || group != Some(32) {
            return Ok(None);
        }
        let w = self.entry(&format!("{base}.weight"))?;
        let s = self.entry(&format!("{base}.scales"))?;
        if w.dtype != Dtype::U32 || s.dtype != Dtype::U8 || w.shape.len() != 3 || s.shape.len() != 3 {
            return Ok(None);
        }
        let n = w.shape[0];
        if n == 0 || s.shape[0] != n || s.shape[1] != w.shape[1] || w.shape[2] != s.shape[2] * 4 {
            return Ok(None);
        }
        let w_per = w.range.len() / n;
        let s_per = s.range.len() / n;
        if w_per % 256 != 0 || s_per % 256 != 0 {
            return Ok(None);
        }
        Ok(u32::try_from(w_per + s_per).ok())
    }

    pub(crate) fn prefetch_mxfp4_expert(&self, base: &str, index: usize) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        if cache.borrow().contains(base, index) { return Ok(()); }
        let w = self.entry(&format!("{base}.weight"))?;
        let s = self.entry(&format!("{base}.scales"))?;
        let n = w.shape[0];
        if index >= n {
            return Err(format!("{base}: expert {index} out of bounds ({n})"));
        }
        let w_per = w.range.len() / n;
        let s_per = s.range.len() / n;
        let ranges = vec![
            (w.shard, w.range.start + index * w_per..w.range.start + (index + 1) * w_per),
            (s.shard, s.range.start + index * s_per..s.range.start + (index + 1) * s_per),
        ];
        cache.borrow_mut().schedule(base, index, ranges, Some((self.gpu()?, false)))
    }

    pub(crate) fn ensure_mxfp4_experts_resident_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        let Some(cache) = &self.experts else { return Ok(false) };
        {
            let ro = cache.borrow();
            if !ro.slab_enabled() { return Ok(false); }
            let need = unique_ids.len().saturating_mul(2).saturating_mul(expected_bytes as usize);
            if need > ro.budget() { return Ok(false); }
        }
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes);
                        if ready {
                            if attempt == 0 {
                                let _ = rw.get(name, id)?;
                            }
                        } else {
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() { break; }
            const PIPE: usize = 64;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_mxfp4_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let _ = cache.borrow_mut().get(&switch_names[j], id)?;
            }
        }
        let rw = cache.borrow();
        let (Some(t0), Some(t1)) = (rw.ready_addrs(&switch_names[0]), rw.ready_addrs(&switch_names[1])) else {
            return Ok(false);
        };
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (a0, l0) = t0[id];
            let (a1, l1) = t1[id];
            if a0 == 0 || a1 == 0 || l0 != expected_bytes || l1 != expected_bytes {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn has_mistral5_mtp(&self) -> bool {
        self.text()["model_type"] == "mistral_large5"
            && self.has("language_model.mtp.eagle_linear.weight")
            && self.has("language_model.mtp.layers.0.self_attn.qkv_proj.weight")
    }

    pub(crate) fn linears<const N: usize>(
        &self, names: [String; N], x: &[f32],
    ) -> Result<[Vec<f32>; N], String> {
        let jobs = names.each_ref().map(|name| (name.as_str(), None, x));
        self.project_many(&jobs)?.try_into().map_err(|_| "invalid projection count".into())
    }

    /// Every job may have its own layout, input and Prism rotation. Keep the
    /// backing allocations alive until the synchronous Metal group completes.
    pub(crate) fn project_many(
        &self, jobs: &[(&str, Option<usize>, &[f32])],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.project(jobs, None)
    }

    /// Feed the last `count` projections through independent scaled SiLU →
    /// up pairs in the same submission. Keep the original job ordering.
    pub(crate) fn project(
        &self, jobs: &[(&str, Option<usize>, &[f32])], silu_tail: Option<(&str, f32, usize)>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut prepared = Vec::with_capacity(jobs.len());
        let mut total_rows = 0;
        for &(base, expert, x) in jobs {
            let weight = self.prepare_matrix(base, expert)?;
            let m = &weight.matrix;
            if m.rows > 4_194_304 || total_rows + m.rows > 16_777_216 {
                return Err(format!("{base}: oversized projection output"));
            }
            total_rows += m.rows;
            let input = self.projection_input(base, x, m.width)?;
            prepared.push((input, weight));
        }
        let count = silu_tail.map_or(0, |t| t.2);
        let first = jobs.len().checked_sub(count).ok_or("invalid SiLU group length")?;
        let tail = if let Some((base, scale, _)) = silu_tail {
            if self.prism.as_ref().is_some_and(|p| p.applies(&format!("{base}.weight"))) {
                return Err(format!("{base}: fused SiLU cannot bypass a Prism rotation"));
            }
            let m = self.projection_matrix(base, None)?;
            if m.rows > 4_194_304 || total_rows + count * m.rows > 16_777_216 {
                return Err(format!("{base}: oversized projection output"));
            }
            Some((m, scale))
        } else { None };
        let mut projections = Vec::with_capacity(jobs.len() + count);
        for (i, (x, weight)) in prepared.iter().enumerate() {
            let m = weight.view();
            projections.push(Projection { x: Input::Host(x), packed: m.packed, rows: m.rows,
                dtype: m.dtype, data: m.data, affine: m.affine });
            if let Some((m, scale)) = tail.filter(|_| i >= first) {
                projections.push(Projection {
                    x: Input::ScaledSilu { width: m.width, scale }, packed: m.packed, rows: m.rows,
                    dtype: m.dtype, data: m.data, affine: m.affine,
                });
            }
        }
        let mut outputs = self.gpu()?.apply_many(&projections).map_err(|e| {
            let names: Vec<_> = jobs.iter().map(|j| j.0).chain(silu_tail.map(|t| t.0)).collect();
            format!("{names:?}: {e}")
        })?;
        if count > 0 {
            let mut index = 0;
            outputs.retain(|_| {
                let keep = index < first || (index - first) % 2 == 1;
                index += 1;
                keep
            });
        }
        Ok(outputs)
    }
}

fn row_bytes(bytes: &[u8], rows: usize, row: usize) -> &[u8] {
    let stride = bytes.len() / rows;
    &bytes[row * stride..(row + 1) * stride]
}
