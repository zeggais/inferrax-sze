//! Muse Glimmer 1.5 text decoder for MLX-VLM checkpoints.
//! With resident 4-bit weights the entire transformer runs on Metal. Smaller
//! caches use the reference path with Rust attention and Metal projections.
use crate::linear::{NativeProjection, Slab};
use crate::{
    Checkpoint,
    qwen::{self, Mlp, dim, dot, rms, rotate, sigmoid, softmax, width},
};
use std::{
    collections::VecDeque,
    ffi::{c_char, c_void},
    sync::Arc,
};

const MODEL: &str = "language_model.model";

pub(crate) struct MuseGlimmer {
    pub(crate) limit: usize,
    resident: Option<Resident>,
    layers: Vec<Layer>,
    attention: Attention,
    post_eps: f32,
    output_multiplier: f32,
    softcap: f32,
    final_norm: Vec<f32>,
}

struct Attention {
    heads: usize,
    kv_heads: usize,
    d: usize,
    scale: f32,
    eps: f32,
}

struct Layer {
    base: String,
    cache: KvCache,
    mlp: Mlp,
    input: Vec<f32>,
    post_attn: Vec<f32>,
    pre_ffn: Vec<f32>,
    post_ffn: Vec<f32>,
}

struct KvCache {
    theta: f32,
    window: usize,
    history: VecDeque<(Vec<f32>, Vec<f32>)>,
}

fn normalize(x: &mut [f32], eps: f32) {
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for v in x {
        *v *= scale;
    }
}

impl MuseGlimmer {
    pub(crate) fn new(c: &Checkpoint, limit: usize) -> Result<Self, String> {
        let cfg = c.text();
        let positive = |name: &str| {
            cfg[name]
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or_else(|| format!("invalid {name}"))
        };
        let hidden = dim(cfg, "hidden_size")?;
        let heads = dim(cfg, "num_attention_heads")?;
        let kv_heads = dim(cfg, "num_key_value_heads")?;
        let d = dim(cfg, "head_dim")?;
        if !heads.is_multiple_of(kv_heads) || !d.is_multiple_of(2) || heads.checked_mul(d).is_none() {
            return Err("invalid Muse Glimmer attention dimensions".into());
        }
        if cfg["attention_bias"] == true
            || cfg["hidden_activation"] != "silu"
            || cfg["rope_parameters"]["rope_type"] != "default"
        {
            return Err("unsupported Muse Glimmer attention, activation or RoPE configuration".into());
        }
        let attention = Attention {
            heads,
            kv_heads,
            d,
            eps: qwen::eps(cfg)?,
            scale: positive("qk_scale_factor")? / (d as f32).sqrt(),
        };
        let norm = |name: &str| {
            let w = c.values(&format!("{name}.weight"))?;
            width(name, &w, hidden)?;
            Ok::<_, String>(w)
        };
        let mut layers = Vec::new();
        for i in 0..dim(cfg, "num_hidden_layers")? {
            let base = format!("{MODEL}.layers.{i}");
            let window = match cfg["layer_types"][i].as_str() {
                Some("sliding_attention") => dim(cfg, "sliding_window")?,
                Some("full_attention") => usize::MAX,
                _ => return Err(format!("{base}: invalid attention type")),
            };
            let theta = cfg["layer_rope_theta"][i]
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x >= 0.)
                .ok_or_else(|| format!("{base}: invalid RoPE theta"))?;
            layers.push(Layer {
                input: norm(&format!("{base}.input_layernorm"))?,
                post_attn: norm(&format!("{base}.post_attention_layernorm"))?,
                pre_ffn: norm(&format!("{base}.pre_feedforward_layernorm"))?,
                post_ffn: norm(&format!("{base}.post_feedforward_layernorm"))?,
                mlp: Mlp::new(c, cfg, &base)?,
                base,
                cache: KvCache { window, theta, history: VecDeque::new() },
            });
        }
        Ok(Self {
            limit,
            resident: None,
            layers,
            attention,
            post_eps: positive("post_norm_eps")?,
            output_multiplier: positive("output_multiplier")?,
            softcap: positive("final_logit_softcapping")?,
            final_norm: norm(&format!("{MODEL}.norm"))?,
        })
    }

    pub(crate) fn scale_logits(&self, logits: &mut [f32]) {
        for v in logits {
            *v = (*v * self.output_multiplier / self.softcap).tanh() * self.softcap;
        }
    }

    pub(crate) fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let mut pass = TilePass::default();
        if pos == 0 {
            self.resident = Resident::new(self, c, tokens, &mut pass)?;
        }
        if let Some(gpu) = &mut self.resident {
            let mut last = gpu.forward(c, tokens, pos, &self.attention, self.post_eps, pass)?;
            rms(&mut last, &self.final_norm, self.attention.eps, 0.);
            return Ok(last);
        }
        drop(pass);
        self.forward_reference(c, tokens, pos)
    }

    pub(crate) fn can_rewind(&self, pos: usize) -> bool {
        self.resident.as_ref().is_some_and(|gpu| pos > 0 && pos >= gpu.rewind_floor)
    }

    fn forward_reference(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        mut pos: usize,
    ) -> Result<Vec<f32>, String> {
        let mut last = Vec::new();
        // Eight inputs share one matrix dispatch in the Metal bridge.
        for tile in tokens.chunks(8) {
            let mut rows = Vec::with_capacity(tile.len());
            for &id in tile {
                let mut row = c.row("language_model.model.embed_tokens", id as usize)?;
                width("embed_tokens", &row, self.final_norm.len())?;
                normalize(&mut row, self.attention.eps);
                rows.push(row);
            }
            for layer in &mut self.layers {
                if crate::interrupted() {
                    return Err("interrupted".into());
                }
                layer.forward(c, &self.attention, self.post_eps, pos, &mut rows)?;
            }
            last = rows.pop().ok_or("empty Muse Glimmer tile")?;
            pos += tile.len();
        }
        rms(&mut last, &self.final_norm, self.attention.eps, 0.);
        Ok(last)
    }
}

impl Layer {
    fn forward(
        &mut self,
        c: &Checkpoint,
        a: &Attention,
        post_eps: f32,
        pos: usize,
        rows: &mut [Vec<f32>],
    ) -> Result<(), String> {
        let mut inputs = rows.to_vec();
        for x in &mut inputs {
            rms(x, &self.input, a.eps, 1.);
        }
        let names = ["q", "k", "v", "gate"].map(|p| format!("{}.self_attn.{p}_proj", self.base));
        let jobs: Vec<_> = names
            .iter()
            .flat_map(|name| inputs.iter().map(move |x| (name.as_str(), None, x.as_slice())))
            .collect();
        let mut outputs = c.project_many(&jobs)?.into_iter();
        let [queries, keys, values, gates]: [Vec<_>; 4] =
            std::array::from_fn(|_| outputs.by_ref().take(rows.len()).collect());
        let mut attended = Vec::with_capacity(rows.len());
        // Append one position at a time so a query never sees later rows of its tile.
        for (i, ((q, k), (v, gate))) in
            queries.into_iter().zip(keys).zip(values.into_iter().zip(gates)).enumerate()
        {
            attended.push(a.apply(&mut self.cache, pos + i, [q, k, v, gate])?);
        }
        let out = format!("{}.self_attn.o_proj", self.base);
        let jobs: Vec<_> = attended.iter().map(|x| (out.as_str(), None, x.as_slice())).collect();
        add_residual(rows, c.project_many(&jobs)?, &self.post_attn, post_eps)?;
        inputs.clone_from_slice(rows);
        for x in &mut inputs {
            rms(x, &self.pre_ffn, a.eps, 1.);
        }
        let refs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        add_residual(rows, self.mlp.forward_batch(c, &refs)?, &self.post_ffn, post_eps)
    }
}

fn add_residual(
    rows: &mut [Vec<f32>],
    branch: Vec<Vec<f32>>,
    weight: &[f32],
    eps: f32,
) -> Result<(), String> {
    for (row, mut x) in rows.iter_mut().zip(branch) {
        width("Muse Glimmer residual", &x, row.len())?;
        rms(&mut x, weight, eps, 1.);
        for (r, v) in row.iter_mut().zip(x) {
            *r += v;
        }
    }
    Ok(())
}

impl Attention {
    fn apply(
        &self,
        cache: &mut KvCache,
        pos: usize,
        [mut q, mut k, v, gate]: [Vec<f32>; 4],
    ) -> Result<Vec<f32>, String> {
        let d = self.d;
        width("q_proj", &q, self.heads * d)?;
        width("gate_proj", &gate, q.len())?;
        width("k_proj", &k, self.kv_heads * d)?;
        width("v_proj", &v, k.len())?;
        for head in q.chunks_exact_mut(d).chain(k.chunks_exact_mut(d)) {
            normalize(head, self.eps);
            if cache.theta != 0. {
                rotate(head, d, cache.theta, pos);
            }
        }
        if cache.history.len() == cache.window {
            cache.history.pop_front();
        }
        cache.history.push_back((k, v));
        let mut scores = vec![0.; cache.history.len()];
        let mut out = vec![0.; q.len()];
        for (h, (query, dst)) in q.chunks_exact(d).zip(out.chunks_exact_mut(d)).enumerate() {
            let start = h / (self.heads / self.kv_heads) * d;
            for (s, (key, _)) in scores.iter_mut().zip(&cache.history) {
                *s = dot(query, &key[start..start + d]) * self.scale;
            }
            softmax(&mut scores)?;
            for (&s, (_, value)) in scores.iter().zip(&cache.history) {
                for (o, &v) in dst.iter_mut().zip(&value[start..start + d]) {
                    *o += s * v;
                }
            }
        }
        for (x, g) in out.iter_mut().zip(gate) {
            *x *= sigmoid(g);
        }
        Ok(out)
    }
}

// Three 64-row GEMM blocks fit in the shared Metal staging buffer.
const TILE: usize = 192;

// A ring can replay the prefix at any position whose causal window is still intact.
// The first overwritten slot permanently advances this lower bound, even after a rewind.
fn rewind_floor(end: usize, window: usize, slots: usize) -> usize {
    if end > slots { end - slots + window } else { 0 }
}

#[repr(C)]
struct MetalLayer {
    jobs: [NativeProjection; 8],
    norms: [*mut c_void; 4],
    kv: *mut c_void,
    window: u32,
    slots: u32,
    theta: f32,
}

unsafe extern "C" {
    fn emlx_muse_wait(pending: *mut c_void, error: *mut c_char, capacity: usize) -> bool;
    fn emlx_muse_forward(
        handle: *mut c_void,
        pending: *mut *mut c_void,
        layers: *const MetalLayer,
        n: usize,
        input: *const f32,
        last: *mut f32,
        pos: u32,
        m: u32,
        eps: f32,
        post_eps: f32,
        scale: f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

// During first use Metal can run one group of layers while the next group's
// weights are read. The residual stays in staging until the last group finishes.
#[derive(Default)]
struct TilePass {
    input: Vec<f32>,
    command: *mut c_void,
    submitted: usize,
}

impl Drop for TilePass {
    fn drop(&mut self) {
        if !self.command.is_null() {
            // SAFETY: the retained command owns its resources. Drain it on fallback,
            // cancellation or an IO error before any other operation reuses staging.
            unsafe { emlx_muse_wait(self.command, std::ptr::null_mut(), 0) };
        }
    }
}

impl TilePass {
    fn run(
        &mut self,
        c: &Checkpoint,
        layers: &[MetalLayer],
        tokens: &[u32],
        pos: usize,
        a: &Attention,
        post_eps: f32,
        last: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let mut error = [0u8; 4096];
        let input = &mut self.input;
        let src = if self.command.is_null() {
            input.clear();
            input.reserve(tokens.len() * 6656);
            for &id in tokens {
                let start = input.len();
                c.row_into("language_model.model.embed_tokens", id as usize, input)?;
                let row = &mut input[start..];
                width("embed_tokens", row, 6656)?;
                normalize(row, a.eps);
            }
            input.as_ptr()
        } else {
            let cmd = std::mem::take(&mut self.command);
            // SAFETY: consumes the previous submission exactly once.
            if !unsafe { emlx_muse_wait(cmd, error.as_mut_ptr().cast(), error.len()) } {
                return Err(crate::metal_error(&error));
            }
            std::ptr::null()
        };
        let (pending, dst) = match last {
            Some(row) => {
                assert_eq!(row.len(), 6656);
                (std::ptr::null_mut(), row.as_mut_ptr())
            }
            None => (&mut self.command as *mut _, std::ptr::null_mut()),
        };
        let block = &layers[self.submitted..];
        // SAFETY: new() validated all matrix dimensions. Input is copied before
        // returning. Only the synchronous final pass writes to the host row.
        let ok = unsafe {
            emlx_muse_forward(
                c.gpu()?.handle_ptr(),
                pending,
                block.as_ptr(),
                block.len(),
                src,
                dst,
                pos as u32,
                tokens.len() as u32,
                a.eps,
                post_eps,
                a.scale * (a.d as f32).sqrt(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(crate::metal_error(&error));
        }
        self.submitted = if pending.is_null() { 0 } else { layers.len() };
        Ok(())
    }
}

struct Resident {
    checkpoint: (u64, u64),
    rewind_floor: usize,
    layers: Vec<MetalLayer>,
    // The KV buffers are sequence-private. The checkpoint owns the projection and norm buffers.
    _kv: Vec<Arc<Slab>>,
}

impl Resident {
    fn new(
        model: &MuseGlimmer,
        c: &Checkpoint,
        tokens: &[u32],
        pass: &mut TilePass,
    ) -> Result<Option<Self>, String> {
        let a = &model.attention;
        if (a.heads, a.kv_heads, a.d, model.final_norm.len()) != (32, 2, 128, 6656)
            || model.limit > 8192
            || c.shared_budget() < 14 << 30
            || !c.supports_resident_projections()
            || c.target_quant().is_some()
            || model.layers.iter().any(|l| l.mlp.is_routed())
            || !c.gpu()?.prefill_supported()
        {
            return Ok(None);
        }
        let mut layers = Vec::new();
        let mut buffers = Vec::new();
        let overlap = c.shared_cache_bytes() == 0 && tokens.len() >= 64;
        for l in &model.layers {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let mut jobs = [NativeProjection::zeroed(); 8];
            for (dst, (name, cols, rows)) in jobs.iter_mut().zip([
                ("self_attn.q_proj", 6656, 4096),
                ("self_attn.k_proj", 6656, 256),
                ("self_attn.v_proj", 6656, 256),
                ("self_attn.gate_proj", 6656, 4096),
                ("self_attn.o_proj", 4096, 6656),
                ("mlp.gate_proj", 6656, 19968),
                ("mlp.up_proj", 6656, 19968),
                ("mlp.down_proj", 19968, 6656),
            ]) {
                let w = c.projection_matrix(&format!("{}.{name}", l.base), None)?;
                if (w.width, w.rows) != (cols, rows)
                    || w.packed.is_none()
                    || !w.affine.is_some_and(|q| q.lane_packed(cols))
                {
                    return Ok(None);
                }
                *dst = NativeProjection::matrix(&w)?;
            }
            let mut norms = [std::ptr::null_mut(); 4];
            for (dst, name) in
                norms.iter_mut().zip(["input", "post_attention", "pre_feedforward", "post_feedforward"])
            {
                let Some(buf) = c.cached_f32_buffer(&format!("{}.{name}_layernorm.weight", l.base))? else {
                    return Ok(None);
                };
                if buf.bytes != 6656 * size_of::<f32>() {
                    return Ok(None);
                }
                *dst = buf.handle.as_ptr();
            }
            // Write the entire tile before attention. Reserve an extra tile so the
            // last append cannot evict a key needed by the first query.
            let window = l.cache.window.min(model.limit);
            let slots = (window + TILE).min(model.limit);
            let Some(kv) = c.gpu()?.alloc_slab(slots * 512 * size_of::<f32>()) else {
                return Ok(None);
            };
            layers.push(MetalLayer {
                jobs,
                norms,
                kv: kv.handle_ptr(),
                theta: l.cache.theta,
                window: window as u32,
                slots: slots as u32,
            });
            buffers.push(kv);
            if overlap && layers.len() < model.layers.len() && layers.len() - pass.submitted == 4 {
                pass.run(c, &layers, &tokens[..tokens.len().min(TILE)], 0, a, model.post_eps, None)?;
            }
        }
        Ok(Some(Self { checkpoint: c.shared_identity(), rewind_floor: 0, layers, _kv: buffers }))
    }

    fn forward(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        mut pos: usize,
        a: &Attention,
        post_eps: f32,
        mut pass: TilePass,
    ) -> Result<Vec<f32>, String> {
        if c.shared_identity() != self.checkpoint {
            return Err("Muse Glimmer checkpoint cache changed during decoding".into());
        }
        let mut last = vec![0.; 6656];
        for tile in tokens.chunks(TILE) {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            pass.run(c, &self.layers, tile, pos, a, post_eps, Some(&mut last))?;
            pos += tile.len();
        }
        for layer in &self.layers {
            self.rewind_floor =
                self.rewind_floor.max(rewind_floor(pos, layer.window as usize, layer.slots as usize));
        }
        Ok(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewind_requires_an_intact_causal_window() {
        assert_eq!(rewind_floor(8192, 8192, 8192), 0);
        assert_eq!(rewind_floor(2048 + TILE, 2048, 2048 + TILE), 0);
        assert_eq!(rewind_floor(2048 + TILE + 1, 2048, 2048 + TILE), 2049);
        assert_eq!(rewind_floor(4000, 2048, 2048 + TILE), 4000 - TILE);
    }

    #[test]
    #[ignore = "requires the Muse Glimmer MLX 4-bit checkpoint and 16 GiB of available memory"]
    fn resident_matches_reference() {
        // SAFETY: the local checkpoint must stay immutable while this test runs.
        let mut c = unsafe { Checkpoint::open(std::path::Path::new("scratch/Muse-Glimmer-1.5")) }.unwrap();
        c.set_shared_cache_bytes(14 << 30);
        let mut gpu = MuseGlimmer::new(&c, 8192).unwrap();
        let mut reference = MuseGlimmer::new(&c, 8192).unwrap();
        let compare = |x: &[f32], y: &[f32]| {
            assert_eq!(x.len(), y.len());
            let squared_error: f64 =
                x.iter().zip(y).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum();
            let norm: f64 = y.iter().map(|&v| f64::from(v).powi(2)).sum();
            let relative_error = (squared_error / norm).sqrt();
            eprintln!("relative L2 error {relative_error}");
            assert!(relative_error < 0.01);
        };
        // Include both the single-row FP32 kernel and batched FP16 inputs.
        let tokens =
            [954, 7963, 323, 11698, 373, 13796, 26, 589, 7963, 323, 26049, 373, 30827, 26, 589, 7963, 323];
        // A cold tile crosses a load boundary. A warm replay must produce the
        // identical residual with one submission, including the following KV read.
        {
            let ids = tokens.into_iter().cycle().take(TILE).collect::<Vec<_>>();
            let mut short = MuseGlimmer::new(&c, 512).unwrap();
            short.layers.truncate(5);
            let before = c.metal_waits();
            let cold = short.forward_chunk(&c, &ids, 0).unwrap();
            assert_eq!(c.metal_waits() - before, 2);
            let next = short.forward_chunk(&c, &tokens[..1], TILE).unwrap();
            let before = c.metal_waits();
            assert_eq!(short.forward_chunk(&c, &ids, 0).unwrap(), cold);
            assert_eq!(c.metal_waits() - before, 1);
            assert_eq!(short.forward_chunk(&c, &tokens[..1], TILE).unwrap(), next);
            let mut reference = MuseGlimmer::new(&c, 512).unwrap();
            reference.layers.truncate(5);
            compare(&cold, &reference.forward_reference(&c, &ids, 0).unwrap());
            compare(&next, &reference.forward_reference(&c, &tokens[..1], TILE).unwrap());
        }
        for (pos, chunk) in [(0, &tokens[..]), (tokens.len(), &tokens[3..4])] {
            let before = c.metal_waits();
            let x = gpu.forward_chunk(&c, chunk, pos).unwrap();
            assert!(gpu.resident.is_some());
            assert_eq!(c.metal_waits() - before, 1);
            let y = reference.forward_reference(&c, chunk, pos).unwrap();
            let mut a = c.linear("language_model.lm_head", &x).unwrap();
            let mut b = c.linear("language_model.lm_head", &y).unwrap();
            gpu.scale_logits(&mut a);
            reference.scale_logits(&mut b);
            compare(&a, &b);
            assert_eq!(crate::decoder::greedy_token(&a).unwrap(), crate::decoder::greedy_token(&b).unwrap());
        }
        // Force a physical wrap inside the final query's seven-key window.
        let mut gpu = MuseGlimmer::new(&c, 512).unwrap();
        let mut reference = MuseGlimmer::new(&c, 512).unwrap();
        for model in [&mut gpu, &mut reference] {
            model.layers.truncate(2);
            model.layers[0].cache.window = 7;
        }
        let ids = tokens.into_iter().cycle().take(TILE + 10).collect::<Vec<_>>();
        let x = gpu.forward_chunk(&c, &ids, 0).unwrap();
        let y = reference.forward_reference(&c, &ids, 0).unwrap();
        compare(&x, &y);
        assert!(!gpu.can_rewind(9));
        assert!(gpu.can_rewind(10));
        let x = gpu.forward_chunk(&c, &ids[10..11], 10).unwrap();
        let mut reference = MuseGlimmer::new(&c, 512).unwrap();
        reference.layers.truncate(2);
        reference.layers[0].cache.window = 7;
        let y = reference.forward_reference(&c, &ids[..11], 0).unwrap();
        compare(&x, &y);
        assert!(!gpu.can_rewind(9));
    }

    #[test]
    fn grouped_heads_share_values_and_only_local_layers_evict() {
        let a = Attention { heads: 4, kv_heads: 2, d: 2, scale: 1., eps: 1e-5 };
        for (window, expected) in [(2, 2.5), (usize::MAX, 2.)] {
            let mut cache = KvCache { theta: 0., window, history: VecDeque::new() };
            for pos in 0..3 {
                // Equal scores give a uniform mean, and sigmoid(0) halves it.
                let v = 2. * (pos + 1) as f32;
                let output = a
                    .apply(&mut cache, pos, [vec![1.; 8], vec![1.; 4], vec![v, v, -v, -v], vec![0.; 8]])
                    .unwrap();
                if pos == 2 {
                    assert_eq!(&output[..4], &[expected; 4]);
                    assert_eq!(&output[4..], &[-expected; 4]);
                }
            }
            assert_eq!(cache.history.len(), window.min(3));
        }
    }

    #[test]
    fn local_keys_rotate_at_absolute_positions_after_eviction() {
        let a = Attention { heads: 1, kv_heads: 1, d: 2, scale: 1., eps: 1e-5 };
        let mut cache = KvCache { theta: 500000., window: 1, history: VecDeque::new() };
        for pos in 0..3 {
            a.apply(&mut cache, pos, [vec![1.; 2], vec![1., 0.], vec![0.; 2], vec![0.; 2]]).unwrap();
        }
        let k = &cache.history[0].0;
        let scale = (0.5 + a.eps).sqrt().recip();
        assert!((k[0] - scale * 2f32.cos()).abs() < 1e-6);
        assert!((k[1] - scale * 2f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn post_norm_scales_the_branch_before_residual_addition() {
        let mut rows = vec![vec![3., 4.]];
        add_residual(&mut rows, vec![vec![2., -2.]], &[0., 1.], 1e-8).unwrap();
        assert_eq!(rows[0], [4., 2.]);
    }
}
