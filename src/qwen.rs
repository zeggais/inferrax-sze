//! Hybrid attention and feed-forward layers shared by Qwen3.5, Next and Qwen4.
//! Each model owns its residual stream and composes these layers separately.
pub(crate) use mlp::Mlp;
mod mlp;
mod resident;
use crate::checkpoint::Checkpoint;
use serde_json::Value;

pub(crate) struct Layer {
    pub base: String,
    pub mlp: mlp::Mlp,
    attention: Attention,
}

// Settings are validated once, and each attention kind owns only its own state.
enum Attention {
    Linear { config: DeltaConfig, state: DeltaState },
    Full { config: FullConfig, state: KvState },
    Resident(resident::Block),
}

#[derive(Clone, Default)]
struct DeltaState {
    history: Vec<f32>,
    memory: Vec<f32>,
}

#[derive(Clone, Default)]
struct KvState {
    keys: Vec<f32>,
    values: Vec<f32>,
    qsa_raw_k: Vec<f32>,
    qsa_block_k: Vec<f32>,
}

pub(crate) enum CpuAttentionSnap {
    Linear { history: Vec<f32>, memory: Vec<f32> },
    Full { keys: Vec<f32>, values: Vec<f32>, qsa_raw_k: Vec<f32>, qsa_block_k: Vec<f32> },
}

pub(crate) fn dim(cfg: &Value, key: &str) -> Result<usize, String> {
    cfg[key].as_u64().and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0).ok_or_else(|| format!("invalid or missing {key}"))
}

fn product(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b).ok_or_else(|| "tensor dimensions overflow".into())
}

pub(crate) fn width(name: &str, x: &[f32], n: usize) -> Result<(), String> {
    if x.len() != n || n == 0 {
        return Err(format!("{name}: expected {n} elements, got {}", x.len()));
    }
    Ok(())
}

pub(crate) fn eps(cfg: &Value) -> Result<f32, String> {
    let e = match &cfg["rms_norm_eps"] {
        Value::Null => 1e-6,
        value => value.as_f64().ok_or("invalid rms_norm_eps")? as f32,
    };
    if e.is_finite() && e > 0. { Ok(e) } else { Err("invalid rms_norm_eps".into()) }
}

pub(crate) fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

pub(crate) fn sigmoid(x: f32) -> f32 { 1. / (1. + (-x).exp()) }
fn silu(x: f32) -> f32 { x * sigmoid(x) }

pub(crate) fn rms(x: &mut [f32], w: &[f32], eps: f32, offset: f32) {
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (v, weight) in x.iter_mut().zip(w) {
        *v *= scale * (weight + offset);
    }
}

pub(crate) fn norm(c: &Checkpoint, name: &str, x: &[f32], eps: f32, offset: f32) -> Result<Vec<f32>, String> {
    let w = c.values(&format!("{name}.weight"))?;
    width(name, &w, x.len())?;
    let mut y = x.to_vec();
    rms(&mut y, &w, eps, offset);
    Ok(y)
}

impl Layer {
    pub(crate) fn new(c: &Checkpoint, model: &str, index: usize) -> Result<Self, String> {
        let base = format!("{model}.layers.{index}");
        if c.has(&format!("{base}.mlp.experts.gate_up_proj"))
            || c.has(&format!("{base}.mlp.experts.gate_up_proj.weight"))
        {
            return Err(format!("{base}: fused HF experts unsupported; expected split gate/up/down projections"));
        }
        let cfg = c.text();
        let attention = if is_linear(cfg, index)? {
            Attention::Linear {
                config: DeltaConfig::new(cfg, &format!("{base}.linear_attn"))?,
                state: DeltaState::default(),
            }
        } else {
            Attention::Full {
                config: FullConfig::new(cfg, &format!("{base}.self_attn"))?,
                state: KvState::default(),
            }
        };
        // Select once, before the first token. Never migrate a partially
        // updated recurrence or KV cache to a different execution path.
        let attention = match resident::Block::new(c, &base, &attention)? {
            Some(block) => Attention::Resident(block),
            None => attention,
        };
        Ok(Self {
            mlp: mlp::Mlp::new(c, cfg, &base)?,
            attention, base,
        })
    }

    pub(crate) fn clone_fresh(&self, c: &Checkpoint) -> Result<Option<Self>, String> {
        let Attention::Resident(block) = &self.attention else { return Ok(None) };
        let attention = Attention::Resident(resident::Block::from_template(c, block.template())?);
        Ok(Some(Self { mlp: self.mlp.clone(), attention, base: self.base.clone() }))
    }

    pub(crate) fn is_linear(&self) -> bool {
        match &self.attention {
            Attention::Linear { .. } => true,
            Attention::Full { .. } => false,
            Attention::Resident(block) => block.is_linear(),
        }
    }

    pub(crate) fn snapshot_cpu_state(&self) -> Option<CpuAttentionSnap> {
        match &self.attention {
            Attention::Linear { state, .. } => Some(CpuAttentionSnap::Linear {
                history: state.history.clone(),
                memory: state.memory.clone(),
            }),
            Attention::Full { state, .. } => Some(CpuAttentionSnap::Full {
                keys: state.keys.clone(),
                values: state.values.clone(),
                qsa_raw_k: state.qsa_raw_k.clone(),
                qsa_block_k: state.qsa_block_k.clone(),
            }),
            Attention::Resident(_) => None,
        }
    }

    pub(crate) fn restore_cpu_state(&mut self, snap: &CpuAttentionSnap) -> bool {
        match (&mut self.attention, snap) {
            (Attention::Linear { state, .. }, CpuAttentionSnap::Linear { history, memory }) => {
                state.history = history.clone();
                state.memory = memory.clone();
                true
            }
            (Attention::Full { state, .. }, CpuAttentionSnap::Full { keys, values, qsa_raw_k, qsa_block_k }) => {
                state.keys = keys.clone();
                state.values = values.clone();
                state.qsa_raw_k = qsa_raw_k.clone();
                state.qsa_block_k = qsa_block_k.clone();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn attend_span(&mut self, c: &Checkpoint, xs: &[&[f32]], pos: usize, offset: f32)
        -> Result<Vec<Vec<f32>>, String>
    {
        if let Attention::Resident(block) = &mut self.attention {
            return block.steps(c, xs, pos, offset);
        }
        xs.iter().enumerate().map(|(i, x)| self.attend(c, x, pos + i, offset)
            .map_err(|e| format!("position {}: {e}", pos + i))).collect()
    }

    pub(crate) fn route_cached<'a>(&'a mut self, c: &'a Checkpoint,
        cached: std::rc::Rc<crate::linear::attention::CachedRouteBindings>,
        cache: Option<&crate::experts::ExpertCache>)
        -> Result<Option<crate::linear::attention::Route<'a>>, String>
    {
        let Attention::Resident(block) = &mut self.attention else { return Ok(None) };
        block.state.ensure_weights_buf(c, &block.tpl.weights_key)?;
        let cache = cache.and_then(|cache| {
            self.mlp.resident_experts(c, cache, cached.width, cached.experts)
        });
        Ok(Some(crate::linear::attention::Route {
            states: crate::linear::attention::SmallStates::single(&mut block.state),
            binding: crate::linear::attention::RouteBinding::Cached(cached),
            cache, capture: None, ple: None,
        }))
    }

    pub(crate) fn route<'a>(&'a mut self, c: &'a Checkpoint, mixers: [crate::checkpoint::Matrix<'a>; 8],
        norms: [std::borrow::Cow<'a, [f32]>; 2], norm_bufs: [Option<&'a crate::linear::Packed>; 2],
        cache: Option<&crate::experts::ExpertCache>)
        -> Result<Option<(crate::linear::attention::Route<'a>, Option<std::rc::Rc<crate::linear::attention::CachedRouteBindings>>)>, String>
    {
        let Attention::Resident(block) = &mut self.attention else { return Ok(None) };
        block.state.ensure_weights_buf(c, &block.tpl.weights_key)?;
        let mut attention = [const { None }; 5];
        let attention_len = block.tpl.names.len();
        if attention_len > 5 { return Err("invalid attention projection count".into()); }
        for (i, (name, &id)) in block.tpl.names.iter().zip(&block.tpl.weight_ids).enumerate() {
            attention[i] = Some(match id {
                Some(id) => c.projection_matrix_by_id(id, name)?,
                None => c.projection_matrix(name, None)?,
            });
        }
        let selector = self.mlp.selector(mixers[6].width, mixers[6].rows);
        let cached = crate::linear::attention::build_cached_bindings(
            &block.state, &attention[..attention_len], &mixers, &norms, norm_bufs, selector,
        )?.map(std::rc::Rc::new);
        let cache = cache.and_then(|cache| {
            self.mlp.resident_experts(c, cache, mixers[6].width, mixers[6].rows)
        });
        let binding = match &cached {
            Some(b) => crate::linear::attention::RouteBinding::Cached(b.clone()),
            None => crate::linear::attention::RouteBinding::Dynamic {
                attention, attention_len, mixers, norms, norm_bufs, selector,
            },
        };
        Ok(Some((crate::linear::attention::Route {
            states: crate::linear::attention::SmallStates::single(&mut block.state),
            binding, cache, capture: None, ple: None,
        }, cached)))
    }

    pub(crate) fn resident_state(&mut self) -> Option<&mut crate::linear::attention::State> {
        match &mut self.attention {
            Attention::Resident(block) => Some(&mut block.state),
            _ => None,
        }
    }

    pub(crate) fn resident_matrices<'a>(&self, c: &'a Checkpoint)
        -> Option<Vec<Option<crate::checkpoint::Matrix<'a>>>>
    {
        let Attention::Resident(block) = &self.attention else { return None };
        let mut out = Vec::with_capacity(block.tpl.names.len());
        for (name, &id) in block.tpl.names.iter().zip(&block.tpl.weight_ids) {
            let mat = match id {
                Some(id) => c.projection_matrix_by_id(id, name).ok()?,
                None => c.projection_matrix(name, None).ok()?,
            };
            if mat.packed.is_none() { return None; }
            out.push(Some(mat));
        }
        Some(out)
    }

    pub(crate) fn ensure_resident_weights(&mut self, c: &Checkpoint) -> Result<(), String> {
        if let Attention::Resident(block) = &mut self.attention {
            block.state.ensure_weights_buf(c, &block.tpl.weights_key)?;
        }
        Ok(())
    }

    pub(crate) fn attend(&mut self, c: &Checkpoint, x: &[f32], pos: usize, offset: f32) -> Result<Vec<f32>, String> {
        let base = &self.base;
        let out = match &mut self.attention {
            Attention::Resident(block) => block.step(c, x, pos, offset)?,
            Attention::Linear { config, state } =>
                gated_delta(c, config, &format!("{base}.linear_attn"), x, state)?,
            Attention::Full { config, state } =>
                full_attention(c, config, &format!("{base}.self_attn"), x, pos, state, offset)?,
        };
        width(base, &out, x.len())?;
        Ok(out)
    }
}

fn is_linear(cfg: &Value, i: usize) -> Result<bool, String> {
    if cfg["layer_types"].is_null() {
        let interval = if cfg["full_attention_interval"].is_null() {
            4
        } else {
            dim(cfg, "full_attention_interval")?
        };
        return Ok(i % interval != interval - 1);
    }
    match cfg["layer_types"][i].as_str() {
        Some("linear_attention") => Ok(true),
        Some("full_attention" | "indexed_attention") => Ok(false),
        _ => Err(format!("invalid attention type for layer {i}")),
    }
}

#[derive(Clone, Copy)]
struct DeltaDims { nk: usize, nv: usize, dk: usize, dv: usize }
struct Projections { qkv: Vec<f32>, z: Vec<f32>, b: Vec<f32>, a: Vec<f32> }

impl DeltaDims {
    fn new(cfg: &Value) -> Result<Self, String> {
        let d = Self {
            nk: dim(cfg, "linear_num_key_heads")?, nv: dim(cfg, "linear_num_value_heads")?,
            dk: dim(cfg, "linear_key_head_dim")?, dv: dim(cfg, "linear_value_head_dim")?,
        };
        if !d.nv.is_multiple_of(d.nk) {
            return Err("linear value head count must be a multiple of key head count".into());
        }
        let k = product(d.nk, d.dk)?;
        let v = product(d.nv, d.dv)?;
        product(2, k.checked_add(v).ok_or("GatedDeltaNet width overflow")?)?;
        Ok(d)
    }

    // Next packs [q, k, v..., z...] and [b..., a...] within each key head.
    // Its convolution, like Qwen3.5's, still expects [all q, all k, all v].
    fn split_next(&self, packed: &[f32], ba: &[f32]) -> Result<Projections, String> {
        let Self { nk, nv, dk, dv } = *self;
        let group = nv / nk;
        let vg = group * dv;
        width("in_proj_qkvz", packed, 2 * (nk * dk + nv * dv))?;
        width("in_proj_ba", ba, 2 * nv)?;
        let mut qkv = vec![0.; 2 * nk * dk + nv * dv];
        let mut z = Vec::with_capacity(nv * dv);
        let mut b = Vec::with_capacity(nv);
        let mut a = Vec::with_capacity(nv);
        for (i, h) in packed.chunks_exact(2 * (dk + vg)).enumerate() {
            let k = (nk + i) * dk;
            let v = 2 * nk * dk + i * vg;
            qkv[i * dk..(i + 1) * dk].copy_from_slice(&h[..dk]);
            qkv[k..k + dk].copy_from_slice(&h[dk..2 * dk]);
            qkv[v..v + vg].copy_from_slice(&h[2 * dk..2 * dk + vg]);
            z.extend_from_slice(&h[2 * dk + vg..]);
        }
        for h in ba.chunks_exact(2 * group) {
            b.extend_from_slice(&h[..group]);
            a.extend_from_slice(&h[group..]);
        }
        Ok(Projections { qkv, z, b, a })
    }
}

struct DeltaConfig {
    dims: DeltaDims,
    kernel: usize,
    eps: f32,
    sigmoid_gate: bool,
    memory_size: usize,
}

impl DeltaConfig {
    fn new(cfg: &Value, base: &str) -> Result<Self, String> {
        let dims = DeltaDims::new(cfg)?;
        let DeltaDims { nk, nv, dk, dv } = dims;
        let kernel = dim(cfg, "linear_conv_kernel_dim")?;
        let eps = eps(cfg)?;
        let kind = match &cfg["output_gate_type"] {
            Value::Null => cfg["hidden_act"].as_str(),
            value => Some(value.as_str().ok_or("invalid output_gate_type")?),
        };
        let sigmoid_gate = match kind {
            Some("sigmoid") => true,
            Some("silu" | "swish") | None => false,
            Some(other) => return Err(format!("unsupported linear attention gate: {other}")),
        };
        product(2 * nk * dk + nv * dv, kernel)?;
        let memory_size = product(nv * dv, dk)?;
        if memory_size > 1 << 26 { return Err(format!("oversized recurrent state in {base}")); }
        Ok(Self { dims, kernel, eps, sigmoid_gate, memory_size })
    }
}

fn convolve(x: &mut [f32], w: &[f32], kernel: usize, history: &mut Vec<f32>) -> Result<(), String> {
    let channels = x.len();
    width("conv1d.weight", w, product(channels, kernel)?)?;
    let keep = w.len() - channels;
    if history.is_empty() { history.resize(keep, 0.); }
    if history.len() != keep { return Err("invalid convolution state".into()); }
    history.extend_from_slice(x);
    for (i, weights) in w.chunks_exact(kernel).enumerate() {
        let sum = weights.iter().enumerate().map(|(t, weight)| history[t * channels + i] * weight).sum();
        x[i] = silu(sum);
    }
    history.drain(..channels);
    Ok(())
}

fn delta_step(memory: &mut [f32], q: &[f32], k: &[f32], v: &mut [f32], decay: f32, beta: f32) {
    for (row, value) in memory.chunks_exact_mut(k.len()).zip(v) {
        let correction = (*value - decay * dot(row, k)) * beta;
        for (s, key) in row.iter_mut().zip(k) { *s = decay * *s + key * correction; }
        *value = dot(row, q);
    }
}

fn gated_delta(
    c: &Checkpoint, config: &DeltaConfig, base: &str, x: &[f32], state: &mut DeltaState,
) -> Result<Vec<f32>, String> {
    let DeltaConfig { dims: d, kernel, eps, sigmoid_gate, memory_size: size } = *config;
    let gate: fn(f32) -> f32 = if sigmoid_gate { sigmoid } else { silu };
    let DeltaDims { nk, nv, dk, dv } = d;
    let proj = |p| format!("{base}.in_proj_{p}");
    let Projections { mut qkv, z, b, a } = if c.has(&format!("{base}.in_proj_qkvz.weight")) {
        let [qkvz, ba] = c.linears(["qkvz", "ba"].map(proj), x)?;
        d.split_next(&qkvz, &ba)?
    } else {
        let [qkv, z, b, a] = c.linears(["qkv", "z", "b", "a"].map(proj), x)?;
        Projections { qkv, z, b, a }
    };
    let conv_name = format!("{base}.conv1d.weight");
    let shape = c.shape(&conv_name)?;
    if shape != [qkv.len(), kernel, 1] && shape != [qkv.len(), 1, kernel] {
        return Err(format!("{conv_name}: invalid depthwise filter shape {shape:?}"));
    }
    let conv = c.values(&conv_name)?;
    let dt = c.values(&format!("{base}.dt_bias"))?;
    let log = c.values(&format!("{base}.A_log"))?;
    let norm = c.values(&format!("{base}.norm.weight"))?;
    width("in_proj_qkv", &qkv, 2 * nk * dk + nv * dv)?;
    width("in_proj_z", &z, nv * dv)?;
    width("linear_attn.norm", &norm, dv)?;
    for (name, values) in [("in_proj_a", &a), ("in_proj_b", &b), ("dt_bias", &dt), ("A_log", &log)] {
        width(name, values, nv)?;
    }
    if state.memory.is_empty() {
        state.memory.try_reserve_exact(size).map_err(|e| e.to_string())?;
        state.memory.resize(size, 0.);
    }
    width("recurrent state", &state.memory, size)?;
    convolve(&mut qkv, &conv, kernel, &mut state.history)?;
    let (q, kv) = qkv.split_at_mut(nk * dk);
    let (k, v) = kv.split_at_mut(nk * dk);
    // This is L2, not RMS: epsilon follows the sum; scale only the read query.
    for (heads, scale) in [(&mut *q, (dk as f32).sqrt().recip()), (&mut *k, 1.)] {
        for head in heads.chunks_exact_mut(dk) {
            let factor = scale / (dot(head, head) + 1e-6).sqrt();
            for val in head { *val *= factor; }
        }
    }
    for (i, head) in v.chunks_exact_mut(dv).enumerate() {
        let start = (i / (nv / nk)) * dk;
        let mem = &mut state.memory[i * dv * dk..(i + 1) * dv * dk];
        let t = a[i] + dt[i];
        let softplus = t.max(0.) + (-t.abs()).exp().ln_1p();
        let decay = (-log[i].exp() * softplus).exp();
        delta_step(mem, &q[start..start + dk], &k[start..start + dk], head, decay, sigmoid(b[i]));
        rms(head, &norm, eps, 0.);
        for (val, g) in head.iter_mut().zip(&z[i * dv..]) { *val *= gate(*g); }
    }
    c.linear(&format!("{base}.out_proj"), v)
}

// Text-only mRoPE uses the same position for all three axes.
pub(crate) fn rotate(x: &mut [f32], rotary: usize, theta: f32, pos: usize) {
    let half = rotary / 2;
    for i in 0..half {
        let angle = pos as f32 * theta.powf(-(i as f32) / half as f32);
        let (s, c) = angle.sin_cos();
        let (a, b) = (x[i], x[half + i]);
        x[i] = a * c - b * s;
        x[half + i] = b * c + a * s;
    }
}

pub(crate) fn softmax(x: &mut [f32]) -> Result<(), String> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if !sum.is_finite() || sum == 0. { return Err("invalid softmax scores".into()); }
    for v in x { *v /= sum; }
    Ok(())
}

#[derive(Clone, Copy)]
struct QsaConfig {
    n_heads: usize,
    head_dim: usize,
    compress_ratio: usize,
    block_topk: usize,
}

struct FullConfig {
    nq: usize,
    nk: usize,
    d: usize,
    stride: usize,
    q_width: usize,
    kv_width: usize,
    eps: f32,
    theta: f32,
    rotary: usize,
    attention_bias: bool,
    qsa: Option<QsaConfig>,
}

impl FullConfig {
    fn new(cfg: &Value, base: &str) -> Result<Self, String> {
        let nq = dim(cfg, "num_attention_heads")?;
        let nk = dim(cfg, "num_key_value_heads")?;
        // The residual stream has hidden_size elements; an explicit head_dim
        // may legitimately differ from hidden_size / num_attention_heads.
        let d = if cfg["head_dim"].is_null() {
            let hidden = dim(cfg, "hidden_size")?;
            if !hidden.is_multiple_of(nq) { return Err(format!("invalid GQA dimensions in {base}")); }
            hidden / nq
        } else {
            dim(cfg, "head_dim")?
        };
        if !nq.is_multiple_of(nk) { return Err(format!("invalid GQA dimensions in {base}")); }
        let flag = |name: &str, default| match &cfg[name] {
            Value::Null => Ok(default),
            value => value.as_bool().ok_or_else(|| format!("invalid {name}")),
        };
        let gated = flag("attn_output_gate", true)?;
        let stride = product(d, if gated { 2 } else { 1 })?;
        let q_width = product(nq, stride)?;
        let kv_width = product(nk, d)?;
        let eps = eps(cfg)?;
        let rope = cfg.get("rope_parameters").filter(|v| !v.is_null()).unwrap_or(&cfg["rope_scaling"]);
        if !rope.is_null() && !rope.is_object() { return Err("invalid RoPE configuration".into()); }
        let param = |name: &str, default| {
            let value = rope.get(name).filter(|v| !v.is_null()).unwrap_or(&cfg[name]);
            if value.is_null() { Ok(default) } else { value.as_f64().ok_or_else(|| format!("invalid {name}")) }
        };
        let theta = param("rope_theta", 100_000.)? as f32;
        let factor = param("partial_rotary_factor", 0.25)?;
        let rotary = (factor * d as f64) as usize;
        if !theta.is_finite() || theta <= 0. || !(0.0..=1.0).contains(&factor) || !rotary.is_multiple_of(2) {
            return Err(format!("invalid rotary dimensions in {base}"));
        }
        if let Some(value) = rope.get("rope_type").or_else(|| rope.get("type")).filter(|v| !v.is_null()) {
            let kind = value.as_str().ok_or("invalid RoPE type")?;
            if kind != "default" && kind != "mrope" { return Err(format!("unsupported RoPE type: {kind}")); }
        }
        let qsa = if cfg["model_type"] == "qwen4_moe_text"
            && !cfg["indexer_budget"].is_null()
            && !cfg["indexer_compress_ratio"].is_null()
        {
            let budget = dim(cfg, "indexer_budget")?;
            let ratio = dim(cfg, "indexer_compress_ratio")?;
            if !budget.is_multiple_of(ratio) {
                return Err("Qwen4 indexer_budget must be divisible by indexer_compress_ratio".into());
            }
            let n_heads = if cfg["indexer_n_heads"].is_null() { 4 } else { dim(cfg, "indexer_n_heads")? };
            let head_dim = if cfg["indexer_head_dim"].is_null() { 128 } else { dim(cfg, "indexer_head_dim")? };
            Some(QsaConfig { n_heads, head_dim, compress_ratio: ratio, block_topk: budget / ratio })
        } else {
            None
        };
        Ok(Self { nq, nk, d, stride, q_width, kv_width, eps, theta, rotary,
            attention_bias: flag("attention_bias", false)?, qsa })
    }
}

fn full_attention(
    c: &Checkpoint, config: &FullConfig, base: &str, x: &[f32], pos: usize,
    state: &mut KvState, offset: f32,
) -> Result<Vec<f32>, String> {
    let FullConfig { nq, nk, d, stride, q_width, kv_width, eps, theta, rotary, attention_bias, qsa } = *config;
    let bias = |name: &str, mut y: Vec<f32>| -> Result<Vec<f32>, String> {
        let path = format!("{base}.{name}_proj");
        if attention_bias {
            let bias = c.values(&format!("{path}.bias"))?;
            width(&path, &bias, y.len())?;
            for (v, b) in y.iter_mut().zip(bias) { *v += b; }
        }
        Ok(y)
    };
    let [q, k, v] = c.linears(["q", "k", "v"].map(|p| format!("{base}.{p}_proj")), x)?;
    let mut qg = bias("q", q)?;
    let mut k = bias("k", k)?;
    let v = bias("v", v)?;
    let qw = c.values(&format!("{base}.q_norm.weight"))?;
    let kw = c.values(&format!("{base}.k_norm.weight"))?;
    width("q_proj", &qg, q_width)?;
    width("k_proj", &k, kv_width)?;
    width("v_proj", &v, kv_width)?;
    width("q_norm", &qw, d)?;
    width("k_norm", &kw, d)?;
    if state.keys.len() != product(pos, kv_width)? || state.values.len() != state.keys.len() {
        return Err(format!("{base}: inconsistent KV cache at position {pos}"));
    }
    for head in k.chunks_exact_mut(d) {
        rms(head, &kw, eps, offset);
        rotate(head, rotary, theta, pos);
    }
    state.keys.extend(k);
    state.values.extend(v);

    // Optional Qwen4 Sparse Attention (QSA) indexer selection on host fallback.
    let attended: Option<Vec<usize>> = if let Some(qc) = qsa.filter(|_| c.has(&format!("{base}.indexer.index_qk_proj.weight"))) {
        let mut qk = c.linear(&format!("{base}.indexer.index_qk_proj"), x)?;
        width("index_qk_proj", &qk, (qc.n_heads + 1) * qc.head_dim)?;
        let qnw = c.values(&format!("{base}.indexer.q_layernorm.weight"))?;
        let knw = c.values(&format!("{base}.indexer.k_layernorm.weight"))?;
        width("indexer.q_layernorm", &qnw, qc.head_dim)?;
        width("indexer.k_layernorm", &knw, qc.head_dim)?;
        let raw_k = &qk[qc.n_heads * qc.head_dim..];
        state.qsa_raw_k.truncate(pos * qc.head_dim);
        state.qsa_raw_k.extend_from_slice(raw_k);
        let complete_blocks = (pos + 1) / qc.compress_ratio;
        let have_blocks = state.qsa_block_k.len() / qc.head_dim;
        if have_blocks > complete_blocks {
            state.qsa_block_k.truncate(complete_blocks * qc.head_dim);
        }
        for b in (state.qsa_block_k.len() / qc.head_dim)..complete_blocks {
            let mut pooled = vec![0.0f32; qc.head_dim];
            for r in 0..qc.compress_ratio {
                let src = &state.qsa_raw_k[(b * qc.compress_ratio + r) * qc.head_dim..][..qc.head_dim];
                for (dst, &sv) in pooled.iter_mut().zip(src) { *dst += sv; }
            }
            let inv_r = 1.0 / (qc.compress_ratio as f32);
            for v in &mut pooled { *v *= inv_r; }
            rms(&mut pooled, &knw, eps, offset);
            rotate(&mut pooled, rotary, theta, b * qc.compress_ratio);
            state.qsa_block_k.extend_from_slice(&pooled);
        }
        if complete_blocks > qc.block_topk {
            let q_idx = &mut qk[..qc.n_heads * qc.head_dim];
            for h in q_idx.chunks_exact_mut(qc.head_dim) {
                rms(h, &qnw, eps, offset);
                rotate(h, rotary, theta, pos);
            }
            let inv_sd = (qc.head_dim as f32).sqrt().recip();
            let mut bscores: Vec<(usize, f32)> = (0..complete_blocks).map(|b| {
                let bk = &state.qsa_block_k[b * qc.head_dim..(b + 1) * qc.head_dim];
                let mut sum = 0.0f32;
                for h in q_idx.chunks_exact(qc.head_dim) {
                    sum += dot(h, bk).max(0.0);
                }
                (b, sum * inv_sd)
            }).collect();
            bscores.select_nth_unstable_by(qc.block_topk, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            bscores.truncate(qc.block_topk);
            bscores.sort_unstable_by_key(|&(b, _)| b);
            let mut idxs = Vec::with_capacity(qc.block_topk * qc.compress_ratio + qc.compress_ratio);
            for (b, _) in bscores {
                for r in 0..qc.compress_ratio {
                    idxs.push(b * qc.compress_ratio + r);
                }
            }
            for t in (complete_blocks * qc.compress_ratio)..=pos {
                idxs.push(t);
            }
            Some(idxs)
        } else {
            None
        }
    } else {
        None
    };

    let mut out = vec![0.; nq * d];
    let scale = (d as f32).sqrt().recip();
    if let Some(ref idxs) = attended {
        let mut scores = vec![0.; idxs.len()];
        for (i, packed) in qg.chunks_exact_mut(stride).enumerate() {
            let (q, gate) = packed.split_at_mut(d);
            rms(q, &qw, eps, offset);
            rotate(q, rotary, theta, pos);
            let start = i / (nq / nk) * d;
            for (score, &t) in scores.iter_mut().zip(idxs) {
                let krow = &state.keys[t * kv_width + start..t * kv_width + start + d];
                *score = dot(q, krow) * scale;
            }
            softmax(&mut scores)?;
            let head = &mut out[i * d..(i + 1) * d];
            for (&score, &t) in scores.iter().zip(idxs) {
                let vrow = &state.values[t * kv_width + start..t * kv_width + start + d];
                for (dst, &val) in head.iter_mut().zip(vrow) { *dst += score * val; }
            }
            for (val, g) in head.iter_mut().zip(gate) { *val *= sigmoid(*g); }
        }
    } else {
        let mut scores = vec![0.; pos + 1];
        for (i, packed) in qg.chunks_exact_mut(stride).enumerate() {
            let (q, gate) = packed.split_at_mut(d);
            rms(q, &qw, eps, offset);
            rotate(q, rotary, theta, pos);
            let start = i / (nq / nk) * d;
            for (score, keys) in scores.iter_mut().zip(state.keys.chunks_exact(kv_width)) {
                *score = dot(q, &keys[start..start + d]) * scale;
            }
            softmax(&mut scores)?;
            let head = &mut out[i * d..(i + 1) * d];
            for (score, values) in scores.iter().zip(state.values.chunks_exact(kv_width)) {
                for (dst, val) in head.iter_mut().zip(&values[start..start + d]) { *dst += score * val; }
            }
            for (val, g) in head.iter_mut().zip(gate) { *val *= sigmoid(*g); }
        }
    }
    bias("o", c.linear(&format!("{base}.o_proj"), &out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::mlp::{Mlp, route};
    use serde_json::json;

    #[test]
    fn shared_mlp_rejects_bad_routing_config_before_decoding() {
        for bad in [json!({"num_experts":2, "num_experts_per_tok":3}),
                    json!({"num_experts":2, "num_experts_per_tok":1, "norm_topk_prob":"false"})] {
            assert!(mlp::Routing::parse(&bad).is_err());
        }
    }

    #[test]
    fn layer_schedule_and_invalid_grouping() {
        let cfg = json!({"layer_types":["indexed_attention", "linear_attention"]});
        assert!(!is_linear(&cfg, 0).unwrap());
        assert!(is_linear(&cfg, 1).unwrap());
        assert!(is_linear(&cfg, 2).is_err());
        assert!(is_linear(&json!({"full_attention_interval":0}), 0).is_err());
        assert!(!is_linear(&json!({}), 3).unwrap());
        for n in [0, 3, u64::MAX] {
            let bad = json!({"linear_num_key_heads":2, "linear_num_value_heads":n,
                "linear_key_head_dim":128, "linear_value_head_dim":128});
            assert!(DeltaDims::new(&bad).is_err());
        }
    }

    #[test]
    fn attention_config_preserves_defaults_and_checkpoint_overrides() {
        let mut cfg = json!({"hidden_size":16, "num_attention_heads":2, "num_key_value_heads":1});
        let full = FullConfig::new(&cfg, "attention").unwrap();
        assert_eq!((full.d, full.stride, full.q_width, full.kv_width), (8, 16, 32, 8));
        assert_eq!((full.eps, full.theta, full.rotary), (1e-6, 100_000., 2));
        assert!(!full.attention_bias);

        // Explicit head dimensions need not equal hidden_size / query heads.
        cfg["head_dim"] = json!(16);
        cfg["attn_output_gate"] = json!(false);
        cfg["attention_bias"] = json!(true);
        cfg["rms_norm_eps"] = json!(0.5);
        cfg["rope_theta"] = json!(10_000.);
        cfg["rope_scaling"] = json!({"type":"mrope", "partial_rotary_factor":0.5});
        let full = FullConfig::new(&cfg, "attention").unwrap();
        assert_eq!((full.d, full.stride, full.q_width, full.kv_width), (16, 16, 32, 16));
        assert_eq!((full.eps, full.theta, full.rotary), (0.5, 10_000., 8));
        assert!(full.attention_bias);

        // rope_parameters takes precedence over rope_scaling; individual
        // missing numeric fields still fall back to the top-level config.
        cfg["partial_rotary_factor"] = json!(0.25);
        cfg["rope_parameters"] = json!({"rope_type":"default", "rope_theta":1_000.});
        let full = FullConfig::new(&cfg, "attention").unwrap();
        assert_eq!((full.theta, full.rotary), (1_000., 4));
        cfg["head_dim"] = json!(u64::MAX);
        assert!(FullConfig::new(&cfg, "attention").err().unwrap().contains("overflow"));

        let mut cfg = json!({"linear_num_key_heads":1, "linear_num_value_heads":2,
            "linear_key_head_dim":2, "linear_value_head_dim":3, "linear_conv_kernel_dim":2});
        let linear = DeltaConfig::new(&cfg, "attention").unwrap();
        assert_eq!((linear.eps, linear.memory_size), (1e-6, 12));
        assert!(!linear.sigmoid_gate);
        cfg["hidden_act"] = json!("swish");
        assert!(!DeltaConfig::new(&cfg, "attention").unwrap().sigmoid_gate);
        cfg["output_gate_type"] = json!("sigmoid");
        assert!(DeltaConfig::new(&cfg, "attention").unwrap().sigmoid_gate);
        cfg["linear_conv_kernel_dim"] = json!(u64::MAX);
        assert!(DeltaConfig::new(&cfg, "attention").err().unwrap().contains("overflow"));
    }

    fn resident_fixture(name: &str, hidden: usize, packed: bool) -> (Checkpoint, Value, std::path::PathBuf) {
        use std::fs;
        // Qwen4-sized heads, a narrow residual and two value/query heads per key.
        // Nonuniform weights exercise position, gates, decay and group indexing.
        let mut cfg = json!({"model_type":"qwen4_moe_text", "indexer_budget":2048,
            "hidden_size":hidden, "num_attention_heads":4, "num_key_value_heads":2,
            "head_dim":256, "partial_rotary_factor":0.25, "rope_theta":10000000.,
            "linear_conv_kernel_dim":4, "linear_num_key_heads":2, "linear_num_value_heads":4,
            "linear_key_head_dim":128, "linear_value_head_dim":128, "output_gate_type":"sigmoid",
            "layer_types":["linear_attention", "full_attention"]});
        if packed {
            cfg["quantization"] = json!({"bits":4, "group_size":32, "mode":"affine"});
            cfg["output_gate_type"] = json!("silu");
        }
        let mut header = json!({});
        let mut data = Vec::new();
        let mut add = |name: &str, dims: &[usize], scale: f32, bias: f32| {
            if packed && dims.len() == 2 {
                let (rows, cols) = (dims[0], dims[1]);
                assert_eq!(cols % 32, 0);
                let seed: usize = name.bytes().map(usize::from).sum();
                let start = data.len();
                for i in 0..rows * cols / 8 {
                    let word = (0..8).fold(0_u32, |word, j| {
                        word | (((i * 13 + j * 7 + i / 3 + seed) % 16) as u32) << (j * 4)
                    });
                    data.extend_from_slice(&word.to_le_bytes());
                }
                header[format!("model.layers.{name}")] = json!({
                    "shape":[rows,cols / 8],"dtype":"U32","data_offsets":[start,data.len()]});
                let base = name.strip_suffix(".weight").unwrap();
                for param in ["scales", "biases"] {
                    let start = data.len();
                    for i in 0..rows * cols / 32 {
                        let s = scale * (1. + ((i + seed) % 7) as f32 * 0.1) / 8.;
                        let val = if param == "scales" { s } else { bias - s * (6. + ((i + seed) % 3) as f32) };
                        data.extend_from_slice(&val.to_le_bytes());
                    }
                    header[format!("model.layers.{base}.{param}")] = json!({
                        "shape":[rows,cols / 32],"dtype":"F32","data_offsets":[start,data.len()]});
                }
                return;
            }
            let start = data.len();
            for i in 0..dims.iter().product::<usize>() {
                let val = bias + scale * ((i * 13 + start + i / 7) as f32 * 0.121).sin();
                data.extend_from_slice(&val.to_le_bytes());
            }
            header[format!("model.layers.{name}")] = json!({
                "shape":dims,"dtype":"F32","data_offsets":[start,data.len()]});
        };
        for (name, rows) in [("qkv",1024), ("z",512), ("a",4), ("b",4)] {
            add(&format!("0.linear_attn.in_proj_{name}.weight"), &[rows,hidden], 0.3, 0.);
        }
        add("0.linear_attn.out_proj.weight", &[hidden,512], 0.01, 0.);
        add("0.linear_attn.conv1d.weight", &[1024,4,1], 0.4, 0.1);
        add("0.linear_attn.dt_bias", &[4], 0.6, -1.);
        add("0.linear_attn.A_log", &[4], 0.8, 0.);
        add("0.linear_attn.norm.weight", &[128], 0.2, 1.);
        for (name, rows) in [("q",2048), ("k",512), ("v",512)] {
            add(&format!("1.self_attn.{name}_proj.weight"), &[rows,hidden], 0.3, 0.);
        }
        for name in ["q", "k"] {
            add(&format!("1.self_attn.{name}_norm.weight"), &[256], 0.25, 0.);
        }
        add("1.self_attn.o_proj.weight", &[hidden,1024], 0.01, 0.);
        let mut header = header.to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let path = std::env::temp_dir().join(format!("emlx-resident-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("config.json"), cfg.to_string()).unwrap();
        fs::write(path.join("model.safetensors"), [header.len().to_le_bytes().to_vec(), header, data].concat()).unwrap();
        // SAFETY: this test is the sole owner and doesn't mutate the mapped files.
        let c = unsafe { Checkpoint::open(&path) }.unwrap();
        (c, cfg, path)
    }

    #[test]
    fn resident_attention_matches_independent_states_through_kv_growth() {
        use std::fs;
        let (c, cfg, path) = resident_fixture("independent", 8, false);
        let delta = DeltaConfig::new(&cfg, "delta").unwrap();
        let full = FullConfig::new(&cfg, "full").unwrap();
        let mut sequences = [0, 1].map(|_| (
            Layer::new(&c, "model", 0).unwrap(), Layer::new(&c, "model", 1).unwrap(),
            DeltaState::default(), KvState::default(),
        ));
        for pos in 0..70 {
            for (id, (linear, attn, memory, kv)) in sequences.iter_mut().enumerate() {
                let x: [f32; 8] = std::array::from_fn(|i| ((i + pos * 3 + id * 7) as f32 * 0.43).cos());
                let expected = [gated_delta(&c, &delta, "model.layers.0.linear_attn", &x, memory).unwrap(),
                    full_attention(&c, &full, "model.layers.1.self_attn", &x, pos, kv, 1.).unwrap()];
                for (layer, expected) in [linear, attn].into_iter().zip(expected) {
                    let before = c.metal_waits();
                    let got = layer.attend(&c, &x, pos, 1.).unwrap();
                    assert_eq!(c.metal_waits() - before, 1, "{} at {pos}", layer.base);
                    for (a, b) in got.iter().zip(expected) {
                        assert!((a-b).abs() <= 2e-4 * (1. + b.abs()), "{} at {pos}: {a} vs {b}", layer.base);
                    }
                }
            }
        }
        drop(c);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn resident_attention_packed_affine_silu_matches_reference() {
        let (mut c, cfg, path) = resident_fixture("packed", 32, true);
        let delta = DeltaConfig::new(&cfg, "delta").unwrap();
        assert!(!delta.sigmoid_gate);
        let full = FullConfig::new(&cfg, "full").unwrap();
        let mut layers = [0, 1].map(|i| Layer::new(&c, "model", i).unwrap());
        for layer in &layers {
            assert!(matches!(&layer.attention, Attention::Resident(_)), "{}", layer.base);
        }
        let mut memory = DeltaState::default();
        let mut kv = KvState::default();
        for pos in 0..20 {
            // Same state, first staged, then mixed bindings, then all direct
            // through the first KV reallocation at position 16.
            if pos == 2 { c.set_shared_cache_bytes(24576); }
            if pos == 4 { c.set_shared_cache_bytes(1 << 20); }
            let x: [f32; 32] = std::array::from_fn(|i| ((i + pos * 3) as f32 * 0.43).cos());
            let expected = [gated_delta(&c, &delta, "model.layers.0.linear_attn", &x, &mut memory).unwrap(),
                full_attention(&c, &full, "model.layers.1.self_attn", &x, pos, &mut kv, 1.).unwrap()];
            for (layer, expected) in layers.iter_mut().zip(expected) {
                let before = c.metal_waits();
                let got = layer.attend(&c, &x, pos, 1.).unwrap();
                assert_eq!(c.metal_waits() - before, 1, "{} at {pos}", layer.base);
                assert_eq!(got.len(), expected.len());
                assert!(expected.iter().any(|v| v.abs() > 1e-4), "nontrivial reference output");
                for (a, b) in got.iter().zip(expected) {
                    assert!((a-b).abs() <= 2e-4 * (1. + b.abs()), "{} at {pos}: {a} vs {b}", layer.base);
                }
            }
        }
        assert!(c.shared_cache_bytes() > 24576);
        drop(layers);
        drop(c);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn resident_spans_match_every_serial_result_across_kv_growth() {
        let (mut c, _, path) = resident_fixture("spans", 32, true);
        for i in [0, 1] {
            let mut reference = Layer::new(&c, "model", i).unwrap();
            let mut grouped = Layer::new(&c, "model", i).unwrap();
            let mut pos = 0;
            for (len, cache) in [(7, 0), (8, 24576), (6, 1 << 20), (1, 0)] {
                c.set_shared_cache_bytes(cache);
                let xs: Vec<[f32; 32]> = (pos..pos + len).map(|p| {
                    std::array::from_fn(|j| ((j + p * 3) as f32 * 0.43).cos())
                }).collect();
                let inputs: Vec<_> = xs.iter().map(|x| x.as_slice()).collect();
                let expected: Vec<_> = xs.iter().enumerate().map(|(j, x)| {
                    reference.attend(&c, x, pos + j, 1.).unwrap()
                }).collect();
                let before = (c.metal_waits(), c.batched_dispatches());
                assert_eq!(grouped.attend_span(&c, &inputs, pos, 1.).unwrap(), expected);
                assert_eq!(c.metal_waits() - before.0, 1);
                assert_eq!(c.batched_dispatches() - before.1, if len == 1 { 0 } else { 5 - i as u64 });
                pos += len;
            }
        }
        drop(c);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn resident_span_splits_before_running_out_of_staging() {
        // These four GQA matrices fit for a few positions but not all eight.
        let (c, _, path) = resident_fixture("split", 2034, false);
        let mut reference = Layer::new(&c, "model", 1).unwrap();
        let mut grouped = Layer::new(&c, "model", 1).unwrap();
        let xs: Vec<_> = (0..8).map(|p| vec![(p as f32 + 1.) * 0.001; 2034]).collect();
        let inputs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
        let expected: Vec<_> = inputs.iter().enumerate().map(|(p, x)| {
            reference.attend(&c, x, p, 1.).unwrap()
        }).collect();
        let before = c.metal_waits();
        assert_eq!(grouped.attend_span(&c, &inputs, 0, 1.).unwrap(), expected);
        assert!((2..8).contains(&(c.metal_waits() - before)));
        // A later subspan can fail after earlier positions have committed.
        // Do not claim that the first position of the request was at fault.
        let mut bad = inputs.clone();
        let invalid = vec![f32::NAN; 2034];
        bad[7] = &invalid;
        let error = grouped.attend_span(&c, &bad, 8, 1.).unwrap_err();
        assert!(error.contains("..16:") && error.ends_with("position 15"), "{error}");
        drop((grouped, reference, c));
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn resident_attention_oversized_staging_selects_fallback_before_step() {
        // The delta chain's combined matrices and full attention's Q matrix
        // plus scratch exceed 32 MiB despite otherwise supported shapes.
        let (c, _, path) = resident_fixture("oversized", 4096, false);
        let linear = Layer::new(&c, "model", 0).unwrap();
        let full = Layer::new(&c, "model", 1).unwrap();
        match &linear.attention {
            Attention::Linear { state, .. } => {
                assert!(state.memory.is_empty());
                assert!(state.history.is_empty());
            }
            _ => panic!("oversized delta chain must select fallback before decoding"),
        }
        match &full.attention {
            Attention::Full { state, .. } => {
                assert!(state.keys.is_empty());
                assert!(state.values.is_empty());
            }
            _ => panic!("oversized full attention must select fallback before decoding"),
        }
        assert_eq!(c.metal_waits(), 0);
        drop((linear, full, c));
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn two_token_decode_and_shared_qwen4_blocks() {
        use std::fs;
        let cfg = json!({"model_type":"qwen3_5_text", "num_hidden_layers":2,
            "hidden_size":2, "vocab_size":2, "tie_word_embeddings":true,
            "num_attention_heads":2, "num_key_value_heads":1, "head_dim":1,
            "linear_conv_kernel_dim":2, "linear_num_key_heads":1, "linear_num_value_heads":2,
            "linear_key_head_dim":1, "linear_value_head_dim":1,
            "rms_norm_eps":0.5, "layer_types":["full_attention", "linear_attention"]});
        let mut header = json!({});
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize], values: &[f32]| {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header[format!("language_model.model.{name}")] = json!({
                "shape":shape, "dtype":"F32", "data_offsets":[start,data.len()]
            });
        };
        let eye = [1., 0., 0., 1.];
        add("embed_tokens.weight", &[2,2], &eye);
        add("norm.weight", &[2], &[1.;2]);
        add("layers.0.input_layernorm.weight", &[2], &[1.;2]);
        add("layers.0.post_attention_layernorm.weight", &[2], &[1.;2]);
        add("layers.1.input_layernorm.weight", &[2], &[1.;2]);
        add("layers.1.post_attention_layernorm.weight", &[2], &[1.;2]);
        for proj in ["gate", "up", "down"] {
            add(&format!("layers.0.mlp.{proj}_proj.weight"), &[2,2], &[0.;4]);
            add(&format!("layers.1.mlp.{proj}_proj.weight"), &[2,2], &[0.;4]);
            add(&format!("layers.2.mlp.shared_expert.{proj}_proj.weight"), &[2,2], &eye);
            add(&format!("layers.2.mlp.switch_mlp.{proj}_proj.weight"), &[2,2,2], &[0.,0.,0.,0.,1.,0.,0.,1.]);
        }
        add("layers.0.self_attn.q_proj.weight", &[4,2], &[0.;8]);
        add("layers.0.self_attn.k_proj.weight", &[1,2], &[0.,0.]);
        add("layers.0.self_attn.v_proj.weight", &[1,2], &[1.,0.]);
        add("layers.0.self_attn.o_proj.weight", &[2,2], &eye);
        add("layers.0.self_attn.q_norm.weight", &[1], &[1.]);
        add("layers.0.self_attn.k_norm.weight", &[1], &[1.]);
        add("layers.2.mlp.gate.weight", &[2,2], &eye);
        add("layers.2.mlp.shared_expert_gate.weight", &[1,2], &[0.;2]);
        add("layers.1.linear_attn.in_proj_qkv.weight", &[4,2], &[1.,0.,1.,0.,1.,0.,0.,1.]);
        for proj in ["a", "b", "z"] {
            add(&format!("layers.1.linear_attn.in_proj_{proj}.weight"), &[2,2], &[0.;4]);
        }
        add("layers.1.linear_attn.conv1d.weight", &[4,2,1], &[1.;8]);
        add("layers.1.linear_attn.norm.weight", &[1], &[1.]);
        add("layers.1.linear_attn.dt_bias", &[2], &[0.;2]);
        add("layers.1.linear_attn.A_log", &[2], &[0.;2]);
        add("layers.1.linear_attn.out_proj.weight", &[2,2], &eye);

        let dir = std::env::temp_dir().join(format!("emlx-qwen35-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("config.json"), json!({"text_config":cfg}).to_string()).unwrap();
        let mut header = header.to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let file = [header.len().to_le_bytes().to_vec(), header, data].concat();
        fs::write(dir.join("model.safetensors"), file).unwrap();
        // SAFETY: this test owns the only copy and does not change it during inference.
        let c = unsafe { Checkpoint::open(&dir) }.unwrap();
        let mut decoder = c.decoder().unwrap();
        // Uniform attention over cached values [1] then [1,0], gates both 1/2.
        for (token, y) in [(0, [1.5,0.5]), (1, [0.25,1.25])] {
            let logits = decoder.step(token).unwrap();
            let scale = (dot(&y,&y) / 2. + 0.5).sqrt();
            for (v, expected) in logits.iter().zip(y) { assert!((v - expected / scale).abs() < 1e-5); }
        }
        let cfg = json!({"model_type":"qwen4_moe_text", "num_experts":2, "num_experts_per_tok":1,
            "layer_types":["indexed_attention","linear_attention"], "output_gate_type":"sigmoid",
            "linear_conv_kernel_dim":2, "linear_num_key_heads":1, "linear_num_value_heads":2,
            "linear_key_head_dim":1, "linear_value_head_dim":1});
        let base = "language_model.model.layers.1";
        let before = c.metal_waits();
        let layer = "language_model.model.layers.2";
        let out = Mlp::new(&c, &cfg, layer).unwrap().forward(&c, &[0., 1.]).unwrap();
        assert!(c.metal_waits() - before <= 4);
        assert_eq!(out[0], 0.);
        assert!((out[1] - 1.5 * silu(1.)).abs() < 1e-5);
        let mut cached = unsafe { Checkpoint::open(&dir) }.unwrap();
        cached.set_expert_cache_bytes(96).unwrap();
        let mut top_two = cfg.clone();
        top_two["num_experts_per_tok"] = json!(2);
        let mlp = Mlp::new(&c, &top_two, layer).unwrap();
        let expected = mlp.forward(&c, &[0., 1.]).unwrap();
        for _ in 0..2 {
            let before = cached.metal_waits();
            assert_eq!(mlp.forward(&cached, &[0., 1.]).unwrap(), expected);
            assert!(cached.metal_waits() - before <= 4);
        }
        assert_eq!(cached.expert_stats().unwrap().hits, 6);
        drop(cached);
        let mut state = DeltaState::default();
        let base = format!("{base}.linear_attn");
        let config = DeltaConfig::new(&cfg, &base).unwrap();
        let out = gated_delta(&c, &config, &base, &[1., -1.], &mut state).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-4 && (out[1] + 0.5).abs() < 1e-4);
        drop(c);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn next_deinterleaves_per_key_head_before_convolution() {
        let d = DeltaDims { nk: 2, nv: 4, dk: 1, dv: 1 };
        let packed = [1., 3., 5., 6., 9., 10., 2., 4., 7., 8., 11., 12.];
        let ba = [13., 14., 17., 18., 15., 16., 19., 20.];
        let proj = d.split_next(&packed, &ba).unwrap();
        assert_eq!(proj.qkv, [1., 2., 3., 4., 5., 6., 7., 8.]);
        assert_eq!(proj.z, [9., 10., 11., 12.]);
        assert_eq!(proj.b, [13., 14., 15., 16.]);
        assert_eq!(proj.a, [17., 18., 19., 20.]);
        assert!(d.split_next(&packed[..11], &ba).is_err());
        assert!(d.split_next(&packed, &ba[..7]).is_err());
    }

    #[test]
    fn depthwise_causal_conv_keeps_raw_inputs_oldest_first() {
        let mut history = Vec::new();
        let w = [1., 2., 3., 4., 5., 6.];
        for (input, expected) in [([1., 2.], [3., 12.]), ([3., 4.], [11., 34.]), ([5., 6.], [22., 64.])] {
            let mut x = input;
            convolve(&mut x, &w, 3, &mut history).unwrap();
            assert_eq!(x, expected.map(silu));
        }
        assert!(convolve(&mut [0., 0.], &w[..5], 3, &mut history).is_err());
    }

    #[test]
    fn delta_decays_before_prediction_and_reads_after_update() {
        let mut memory = [2., 4., 6., 8.];
        let mut v = [5., 1.];
        delta_step(&mut memory, &[1., 2.], &[1., 0.], &mut v, 0.5, 0.25);
        assert_eq!(memory, [2., 2., 2.5, 4.]);
        assert_eq!(v, [6., 10.5]);
    }

    #[test]
    fn partial_rope_pairs_halves_and_leaves_tail_alone() {
        let mut x = [1., 2., 3., 4., 5., 6.];
        rotate(&mut x, 4, 100., 1);
        for (i, angle) in [1_f32, 0.1].into_iter().enumerate() {
            let (s, c) = angle.sin_cos();
            assert!((x[i] - ((1 + i) as f32 * c - (3 + i) as f32 * s)).abs() < 1e-6);
            assert!((x[2 + i] - ((1 + i) as f32 * s + (3 + i) as f32 * c)).abs() < 1e-6);
        }
        assert_eq!(&x[4..], &[5., 6.]);
    }

    #[test]
    fn topk_preserves_logit_order_before_softmax_rounding() {
        for logits in [vec![0., 1e-8, -1.], vec![-200., -150., 1.]] {
            let top = route(logits, 2, true).unwrap();
            assert!(top.iter().any(|&(i, _)| i == 1));
            assert_ne!(top[0].0, 0);
        }
        assert_eq!(route(vec![-0., 0.], 1, true).unwrap(), [(0, 1.)]);
    }

    #[test]
    fn topk_keeps_or_renormalizes_selected_softmax_mass() {
        let logits = [2_f32.ln(), 0., 3_f32.ln()];
        for (norm, denom) in [(true, 5.), (false, 6.)] {
            let top = route(logits.to_vec(), 2, norm).unwrap();
            assert_eq!((top[0].0, top[1].0), (2, 0));
            assert!((top[0].1 - 3. / denom).abs() < 1e-6);
            assert!((top[1].1 - 2. / denom).abs() < 1e-6);
        }
        assert!(route(logits.to_vec(), 4, true).is_err());
        assert!(route(logits.to_vec(), 0, true).is_err());
    }
}
