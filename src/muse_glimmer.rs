//! Muse Glimmer 1.5 text decoder for MLX-VLM checkpoints.
//! Metal handles batched projections and SwiGLU. Each layer owns its causal KV history.
use crate::{
    Checkpoint,
    qwen::{self, Mlp, dim, dot, rms, rotate, sigmoid, softmax, width},
};
use std::collections::VecDeque;

const MODEL: &str = "language_model.model";

pub(crate) struct MuseGlimmer {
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
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
