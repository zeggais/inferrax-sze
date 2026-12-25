//! Independent Metal DFlash2 speculative draft model execution for Apple Silicon.
//!
//! Reads a local SafeTensors DFlash2 draft checkpoint, keeps its 5-layer BF16 weights
//! resident in a single Metal buffer, keeps the large predecessor/successor codebooks
//! file-backed via mmap (only 17 tiny rows are read per draft position), and shares
//! the target checkpoint's embeddings and packed vocabulary head.
//!
//! All proposed tokens remain non-authoritative hints verified by the target model.

use crate::checkpoint::Checkpoint;
use crate::linear::{NativeProjection, all_finite};
use crate::metal_error;
use crate::quant::{QuantFormat, QuantMatrix};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::cell::Cell;
use std::ffi::{c_char, c_void};
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeConfig {
    hidden: u32,
    intermediate: u32,
    num_layers: u32,
    nq: u32,
    nk: u32,
    hd: u32,
    num_captures: u32,
    block_size: u32,
    window: u32,
    ring_cap: u32,
    conv_ks: u32,
    conv_group: u32,
    selector_rank: u32,
    selector_top_k: u32,
    causal: u32,
    weight_bits: u32,
    weight_format: u32,
    eps: f32,
    theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NativeLayerOffsets {
    input_norm: usize,
    post_norm: usize,
    attn_base: usize,
    attn_kproj: usize,
    mlp_base: usize,
    mlp_kproj: usize,
    q_proj: usize,
    k_proj: usize,
    v_proj: usize,
    o_proj: usize,
    q_norm: usize,
    k_norm: usize,
    gate_proj: usize,
    up_proj: usize,
    down_proj: usize,
    ts_attn_kproj: f32,
    ts_mlp_kproj: f32,
    ts_q_proj: f32,
    ts_k_proj: f32,
    ts_v_proj: f32,
    ts_o_proj: f32,
    ts_gate_proj: f32,
    ts_up_proj: f32,
    ts_down_proj: f32,
}

#[repr(C)]
struct NativeWeightsLayout {
    fc: usize,
    hidden_norm: usize,
    final_norm: usize,
    selector_proj: usize,
    ts_fc: f32,
    ts_selector_proj: f32,
    layers: *const NativeLayerOffsets,
}

unsafe extern "C" {
    fn emlx_dflash2_create(
        linear: *mut c_void,
        cfg: NativeConfig,
        blob: *const u8,
        blob_bytes: usize,
        layout: NativeWeightsLayout,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn emlx_dflash2_destroy(handle: *mut c_void);
    fn emlx_dflash2_state_create(
        linear: *mut c_void,
        model: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn emlx_dflash2_state_destroy(state: *mut c_void);
    fn emlx_dflash2_ingest(
        linear: *mut c_void,
        model: *mut c_void,
        state: *mut c_void,
        ctx_raw: *const f32,
        ctx_base: u32,
        ctx_count: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_dflash2_step(
        linear: *mut c_void,
        model: *mut c_void,
        state: *mut c_void,
        ctx_raw: *const f32,
        ctx_base: u32,
        ctx_count: u32,
        block_embeds: *const f32,
        block_len: u32,
        lm_head: *const NativeProjection,
        head_prefix: u32,
        head_tail_start: u32,
        out_hidden: *mut f32,
        out_proj: *mut f32,
        out_topk_ids: *mut u32,
        out_topk_vals: *mut f32,
        used_gpu_head: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// Cumulative runtime metrics for DFlash2 drafting.
#[derive(Debug, Default, Clone, Copy)]
pub struct DFlash2Stats {
    pub calls: usize,
    pub ingest_tokens: usize,
    pub drafted_tokens: usize,
    pub total_ms: f64,
    pub weight_bytes: usize,
}

/// Shared, immutable DFlash2 draft model bound to a target checkpoint's GPU context.
pub struct DFlash2 {
    handle: NonNull<c_void>,
    linear_ptr: *mut c_void,
    cfg: NativeConfig,
    muse: bool,
    target_layer_ids: Vec<usize>,
    vocab_size: usize,
    mask_token_id: u32,
    embed_base: &'static str,
    head_base: &'static str,
    embed_id: Option<usize>,
    head_id: Option<usize>,
    mask_embedding: Vec<f32>,
    mmap: Mmap,
    pred_cb: Range<usize>,
    succ_cb: Range<usize>,
    use_selector: bool,
    vocab_subset: bool,
    throughput_sizing: bool,
    min_cum_prob: f32,
    min_drafts: usize,
    weight_bytes: usize,
    calls: Cell<usize>,
    ingest_tokens: Cell<usize>,
    drafted_tokens: Cell<usize>,
    total_ms: Cell<f64>,
}

/// Online model-agnostic renewal-reward estimator for speculative depth control.
/// Learns both a smooth linear verification latency fallback `v(j) = v0 + v1 * j`
/// and empirical per-depth latencies `ema_v[j]` (capturing non-linear MoE / NAX
/// regime knees automatically across dense/MoE targets and draft bit-widths).
#[derive(Clone, Copy)]
struct DepthModel {
    v0_ms: f32,
    v1_ms: f32,
    // Damped sufficient statistics for EWLS fit of verify_ms ~ v0 + v1 * j.
    s_w: f32,
    s_j: f32,
    s_j2: f32,
    s_y: f32,
    s_jy: f32,
    ema_v: [f32; 8],
    seen_v: [f32; 8],
    ema_toks: f32,
    ema_ms: f32,
    last_draft_ms: f32,
    // Scale dense target timings to the estimator's MoE latency range.
    // Zero defers calibration until the first verification, after prefill.
    time_unit_ms: f32,
}

impl DepthModel {
    fn new(weight_bits: u32) -> Self {
        let init_draft = match weight_bits {
            4 => 1.05f32,
            8 => 1.25f32,
            _ => 1.75f32,
        };
        // Weak prior centered on typical Apple Silicon Metal 4 MoE verify curve (v0=5.3, v1=1.08).
        // Decays away over ~10 rounds so actual target measurements quickly dominate.
        let v0 = 5.3f32;
        let v1 = 1.08f32;
        let w = 2.0f32;
        let j_mean = 2.0f32;
        let j_var = 2.0f32;
        let s_j = w * j_mean;
        let s_j2 = w * (j_mean * j_mean + j_var);
        let s_y = w * (v0 + v1 * j_mean);
        let s_jy = v0 * s_j + v1 * s_j2;
        Self {
            v0_ms: v0,
            v1_ms: v1,
            s_w: w,
            s_j,
            s_j2,
            s_y,
            s_jy,
            ema_v: [0.0; 8],
            seen_v: [0.0; 8],
            ema_toks: 2.3,
            ema_ms: init_draft + v0 + v1 * 1.8,
            last_draft_ms: init_draft,
            time_unit_ms: 1.0,
        }
    }

    fn verify_cost_ms(&self, j: usize) -> f32 {
        let lin = self.v0_ms + self.v1_ms * (j as f32);
        if j < self.ema_v.len() && self.seen_v[j] > 0.0 {
            let alpha = self.seen_v[j] / (self.seen_v[j] + 1.5);
            alpha * self.ema_v[j] + (1.0 - alpha) * lin
        } else {
            lin
        }
    }

    fn observe_verify(&mut self, verified: usize, accepted: usize, verify_ms: f32) {
        if self.time_unit_ms == 0.0 {
            if verified == 0 || !verify_ms.is_finite() || verify_ms <= 0.1 { return; }
            self.time_unit_ms = (verify_ms / self.verify_cost_ms(verified)).max(1.0);
        }
        let verify_ms = verify_ms / self.time_unit_ms;
        if !verify_ms.is_finite() || verify_ms <= 0.1 || verify_ms > 60.0 {
            return;
        }
        let j = verified as f32;
        let lin = self.v0_ms + self.v1_ms * j;
        // Reject severe cold-cache-miss or background-contention spikes (> 1.75x linear model)
        // from latency fit so noisy runs cannot invert the depth cost curve.
        if verify_ms <= (lin * 1.75).max(12.0) {
            let decay = 0.92f32;
            self.s_w = self.s_w * decay + 1.0;
            self.s_j = self.s_j * decay + j;
            self.s_j2 = self.s_j2 * decay + j * j;
            self.s_y = self.s_y * decay + verify_ms;
            self.s_jy = self.s_jy * decay + j * verify_ms;
            let det = self.s_w * self.s_j2 - self.s_j * self.s_j;
            if det > 0.25 {
                let v0 = (self.s_j2 * self.s_y - self.s_j * self.s_jy) / det;
                let v1 = (self.s_w * self.s_jy - self.s_j * self.s_y) / det;
                if v0.is_finite() && v1.is_finite() {
                    self.v0_ms = v0.clamp(0.5, 40.0);
                    self.v1_ms = v1.clamp(0.02, 5.0);
                }
            }
            if verified < self.ema_v.len() {
                let prev = self.seen_v[verified];
                let w_new = prev * 0.85 + 1.0;
                self.ema_v[verified] = if prev == 0.0 {
                    verify_ms
                } else {
                    (self.ema_v[verified] * prev * 0.85 + verify_ms) / w_new
                };
                self.seen_v[verified] = w_new.min(12.0);
            }
            let toks = 1.0 + accepted as f32;
            let round_ms = self.last_draft_ms + verify_ms;
            self.ema_toks = 0.88 * self.ema_toks + 0.12 * toks;
            self.ema_ms = 0.88 * self.ema_ms + 0.12 * round_ms;
        }
    }

    fn rate_tok_per_ms(&self) -> f32 {
        (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.02, 2.5)
    }
}

/// Independent per-request DFlash2 KV cache and pending captured target context.
pub struct Session {
    state: NonNull<c_void>,
    fed: usize,
    pending: Vec<f32>,
    concat_dim: usize,
    window: usize,
    sharp: f32,
    est_draft_ms: f32,
    depth_model: DepthModel,
    ema_chosen: f32,
    full_accept_streak: u8,
    last_probs: [f32; 8],
    last_proposed: usize,
    seen_max_regular: u32,
    tail_start: u32,
    block_embeds: Vec<f32>,
    out_proj: Vec<f32>,
    topk_ids: Vec<u32>,
    topk_vals: Vec<f32>,
    ph: Vec<f32>,
}

impl Drop for DFlash2 {
    fn drop(&mut self) {
        // SAFETY: unique owner of the retained Metal draft model object.
        unsafe { emlx_dflash2_destroy(self.handle.as_ptr()) };
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: unique owner of this request's private Metal KV ring buffer.
        unsafe { emlx_dflash2_state_destroy(self.state.as_ptr()) };
    }
}

// The Metal pipelines specialize blocks of up to eight rows (anchor included).
// Muse is trained with sixteen positions but can draft on shorter blocks.
fn draft_block_size(cfg: &Value, muse: bool) -> Result<u32, String> {
    let size = cfg["dflash_config"].get("block_size")
        .or_else(|| cfg.get("block_size"))
        .and_then(Value::as_u64);
    match size {
        Some(n @ 2..=8) => Ok(n as u32),
        Some(16) if muse => Ok(8),
        _ => Err("unsupported DFlash2 block_size (expected 2..=8 or Muse's 16)".into()),
    }
}

fn draft_theta(cfg: &Value) -> Result<f32, String> {
    let theta = cfg.get("rope_theta")
        .or_else(|| cfg["rope_parameters"].get("rope_theta"));
    match theta {
        None => Ok(10_000_000.0),
        Some(v) => v.as_f64().map(|n| n as f32)
            .filter(|n| n.is_finite() && *n > 0.0).ok_or_else(|| "invalid DFlash2 rope_theta".into()),
    }
}

fn req_usize(v: &Value, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("DFlash2 config missing or invalid {key}"))
}

fn req_u32(v: &Value, key: &str) -> Result<u32, String> {
    u32::try_from(req_usize(v, key)?).map_err(|_| format!("DFlash2 {key} exceeds u32"))
}

fn push_aligned(blob: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let pad = (256 - blob.len() % 256) % 256;
    blob.resize(blob.len() + pad, 0);
    let offset = blob.len();
    blob.extend_from_slice(bytes);
    offset
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

/// Quantize a row-major BF16 weight matrix `[rows, cols]` (`cols % 128 == 0`) into
/// contiguous group-64 8-bit affine layout: `codes[rows, cols]` u8 (256-byte padded),
/// `scales[rows, cols/64]` bf16 (256-byte padded), `biases[rows, cols/64]` bf16.
fn push_q8_g64_aligned(blob: &mut Vec<u8>, bf16_bytes: &[u8], rows: usize, cols: usize) -> Result<usize, String> {
    if !cols.is_multiple_of(128) || bf16_bytes.len() != rows * cols * 2 {
        return Err(format!("invalid Q8 group-64 shape [{rows}, {cols}]"));
    }
    let pad = (256 - blob.len() % 256) % 256;
    blob.resize(blob.len() + pad, 0);
    let offset = blob.len();
    let groups_per_row = cols / 64;
    let code_bytes = (rows * cols).next_multiple_of(256);
    let param_bytes = (rows * groups_per_row * 2).next_multiple_of(256);
    let total = code_bytes + 2 * param_bytes;
    blob.resize(offset + total, 0);
    let (codes_slice, rest) = blob[offset..].split_at_mut(code_bytes);
    let (scales_slice, biases_slice) = rest.split_at_mut(param_bytes);

    let mut vals = [0.0f32; 64];
    for r in 0..rows {
        let src_row = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        let dst_row = &mut codes_slice[r * cols..(r + 1) * cols];
        for g in 0..groups_per_row {
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for i in 0..64 {
                let b = (g * 64 + i) * 2;
                let v = bf16_to_f32(src_row[b], src_row[b + 1]);
                vals[i] = v;
                if v < min_v { min_v = v; }
                if v > max_v { max_v = v; }
            }
            let bias_u16 = f32_to_bf16_bits(min_v);
            let bias_f = f32::from_bits(u32::from(bias_u16) << 16);
            let span = (max_v - bias_f).max(0.0);
            let scale_u16 = if span == 0.0 { 0u16 } else { f32_to_bf16_bits(span / 255.0) };
            let scale_f = f32::from_bits(u32::from(scale_u16) << 16);
            let inv_scale = if scale_f > 0.0 { 1.0 / scale_f } else { 0.0 };
            let p_idx = (r * groups_per_row + g) * 2;
            scales_slice[p_idx..p_idx + 2].copy_from_slice(&scale_u16.to_le_bytes());
            biases_slice[p_idx..p_idx + 2].copy_from_slice(&bias_u16.to_le_bytes());
            for i in 0..64 {
                let q = ((vals[i] - bias_f) * inv_scale).round().clamp(0.0, 255.0) as u8;
                dst_row[g * 64 + i] = q;
            }
        }
    }
    Ok(offset)
}

/// Quantize a row-major BF16 weight matrix `[rows, cols]` (`cols % 256 == 0`) into
/// contiguous group-64 4-bit affine layout: `codes[rows, cols/2]` u8 (lo nibble = even col,
/// hi nibble = odd col, 256-byte padded), `scales[rows, cols/64]` bf16 (256-byte padded),
/// `biases[rows, cols/64]` bf16.
fn push_q4_g64_aligned(blob: &mut Vec<u8>, bf16_bytes: &[u8], rows: usize, cols: usize) -> Result<usize, String> {
    if !cols.is_multiple_of(256) || bf16_bytes.len() != rows * cols * 2 {
        return Err(format!("invalid Q4 group-64 shape [{rows}, {cols}]"));
    }
    let pad = (256 - blob.len() % 256) % 256;
    blob.resize(blob.len() + pad, 0);
    let offset = blob.len();
    let groups_per_row = cols / 64;
    let code_bytes = (rows * (cols / 2)).next_multiple_of(256);
    let param_bytes = (rows * groups_per_row * 2).next_multiple_of(256);
    let total = code_bytes + 2 * param_bytes;
    blob.resize(offset + total, 0);
    let (codes_slice, rest) = blob[offset..].split_at_mut(code_bytes);
    let (scales_slice, biases_slice) = rest.split_at_mut(param_bytes);

    let mut vals = [0.0f32; 64];
    for r in 0..rows {
        let src_row = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        let dst_row = &mut codes_slice[r * (cols / 2)..(r + 1) * (cols / 2)];
        for g in 0..groups_per_row {
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for i in 0..64 {
                let b = (g * 64 + i) * 2;
                let v = bf16_to_f32(src_row[b], src_row[b + 1]);
                vals[i] = v;
                if v < min_v { min_v = v; }
                if v > max_v { max_v = v; }
            }
            let bias_u16 = f32_to_bf16_bits(min_v);
            let bias_f = f32::from_bits(u32::from(bias_u16) << 16);
            let span = (max_v - bias_f).max(0.0);
            let scale_u16 = if span == 0.0 { 0u16 } else { f32_to_bf16_bits(span / 15.0) };
            let scale_f = f32::from_bits(u32::from(scale_u16) << 16);
            let inv_scale = if scale_f > 0.0 { 1.0 / scale_f } else { 0.0 };
            let p_idx = (r * groups_per_row + g) * 2;
            scales_slice[p_idx..p_idx + 2].copy_from_slice(&scale_u16.to_le_bytes());
            biases_slice[p_idx..p_idx + 2].copy_from_slice(&bias_u16.to_le_bytes());
            for i in 0..32 {
                let q0 = ((vals[2 * i] - bias_f) * inv_scale).round().clamp(0.0, 15.0) as u8;
                let q1 = ((vals[2 * i + 1] - bias_f) * inv_scale).round().clamp(0.0, 15.0) as u8;
                dst_row[g * 32 + i] = q0 | (q1 << 4);
            }
        }
    }
    Ok(offset)
}

fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16)
}

#[inline]
fn bf16_mul_f32(dst: &mut [f32], a: &[f32], b_bf16_bytes: &[u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = dst.len();
        let chunks = n / 8;
        let mut i = 0usize;
        // SAFETY: aarch64 NEON is always available on Apple Silicon; bounds checked by chunks * 8 <= n.
        unsafe {
            let dp = dst.as_mut_ptr();
            let ap = a.as_ptr();
            let bp = b_bf16_bytes.as_ptr();
            for _ in 0..chunks {
                let raw16 = vreinterpretq_u16_u8(vld1q_u8(bp.add(i * 2)));
                let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw16)));
                let hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(raw16)));
                vst1q_f32(dp.add(i), vmulq_f32(vld1q_f32(ap.add(i)), lo));
                vst1q_f32(dp.add(i + 4), vmulq_f32(vld1q_f32(ap.add(i + 4)), hi));
                i += 8;
            }
        }
        while i < n {
            dst[i] = a[i] * bf16_to_f32(b_bf16_bytes[i * 2], b_bf16_bytes[i * 2 + 1]);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, (raw, &av)) in dst.iter_mut().zip(b_bf16_bytes.chunks_exact(2).zip(a)) {
            *d = bf16_to_f32(raw[0], raw[1]) * av;
        }
    }
}

#[inline]
fn bf16_dot_f32(a: &[f32], b_bf16_bytes: &[u8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = a.len();
        let chunks = n / 8;
        let mut i = 0usize;
        // SAFETY: aarch64 NEON is always available on Apple Silicon; bounds checked by chunks * 8 <= n.
        let mut sum = unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let ap = a.as_ptr();
            let bp = b_bf16_bytes.as_ptr();
            for _ in 0..chunks {
                let raw = vld1q_u8(bp.add(i * 2));
                let raw16 = vreinterpretq_u16_u8(raw);
                let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw16)));
                let hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(raw16)));
                let a0 = vld1q_f32(ap.add(i));
                let a1 = vld1q_f32(ap.add(i + 4));
                acc0 = vfmaq_f32(acc0, a0, lo);
                acc1 = vfmaq_f32(acc1, a1, hi);
                i += 8;
            }
            vaddvq_f32(vaddq_f32(acc0, acc1))
        };
        while i < n {
            sum += a[i] * bf16_to_f32(b_bf16_bytes[i * 2], b_bf16_bytes[i * 2 + 1]);
            i += 1;
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a.iter()
            .zip(b_bf16_bytes.chunks_exact(2))
            .map(|(&pv, rc)| pv * bf16_to_f32(rc[0], rc[1]))
            .sum()
    }
}

impl DFlash2 {
    /// Load a local DFlash2 checkpoint in its native BF16 weights and validate
    /// compatibility against `target`.
    ///
    /// # Safety
    /// The caller must ensure that files in `draft_dir` remain unmodified for the
    /// lifetime of the returned `DFlash2` handle.
    pub unsafe fn open(draft_dir: &Path, target: &Checkpoint) -> Result<Self, String> {
        // SAFETY: caller upholds the file-immutability contract.
        unsafe { Self::open_with_bits(draft_dir, target, 16) }
    }

    /// Load a local DFlash2 checkpoint with optional in-memory group-64 8-bit
    /// affine quantization of the non-authoritative draft projection matrices.
    /// Target verification remains unaltered full-vocab IEEE FP32.
    ///
    /// # Safety
    /// The caller must ensure that files in `draft_dir` remain unmodified for the
    /// lifetime of the returned `DFlash2` handle.
    pub unsafe fn open_with_options(
        draft_dir: &Path,
        target: &Checkpoint,
        q8_weights: bool,
    ) -> Result<Self, String> {
        // SAFETY: caller upholds the file-immutability contract.
        unsafe { Self::open_with_bits(draft_dir, target, if q8_weights { 8 } else { 16 }) }
    }

    /// Load a local DFlash2 checkpoint with configurable draft projection weight
    /// precision (`16` = native BF16, `8` = group-64 8-bit affine, `4` = group-64
    /// 4-bit affine). Target verification remains unaltered full-vocab IEEE FP32.
    ///
    /// # Safety
    /// The caller must ensure that files in `draft_dir` remain unmodified for the
    /// lifetime of the returned `DFlash2` handle.
    pub unsafe fn open_with_bits(
        draft_dir: &Path,
        target: &Checkpoint,
        weight_bits: u32,
    ) -> Result<Self, String> {
        let format = match weight_bits {
            16 => QuantFormat::Bf16,
            8 => QuantFormat::Int8Affine,
            4 => QuantFormat::Int4Affine,
            _ => return Err(format!("unsupported DFlash2 weight_bits {weight_bits} (expected 4, 8, or 16)")),
        };
        // SAFETY: forwarded to open_with_format with identical lifetime contract.
        unsafe { Self::open_with_format(draft_dir, target, format) }
    }

    /// Load a local DFlash2 checkpoint with any modular [`QuantFormat`]
    /// (`Bf16`, `Fp16`, `Int8Affine`, `Int8Row`, `MxInt8`, `Int4Affine`, `MxInt4`,
    /// `MxFp8`, `MxFp4`, `NvFp8`, `NvFp4`). Target verification remains unaltered
    /// full-vocab IEEE FP32.
    ///
    /// # Safety
    /// The caller must ensure that files in `draft_dir` remain unmodified for the
    /// lifetime of the returned `DFlash2` handle.
    pub unsafe fn open_with_format(
        draft_dir: &Path,
        target: &Checkpoint,
        weight_format: QuantFormat,
    ) -> Result<Self, String> {
        let weight_bits = weight_format.nominal_bits();
        let cfg_file = File::open(draft_dir.join("config.json"))
            .map_err(|e| format!("{}: {e}", draft_dir.join("config.json").display()))?;
        let cfg: Value = serde_json::from_reader(std::io::BufReader::new(cfg_file))
            .map_err(|e| format!("DFlash2 config.json: {e}"))?;
        let dflash = cfg
            .get("dflash_config")
            .filter(|v| v.is_object())
            .ok_or("DFlash2 config.json missing dflash_config")?;

        let hidden = req_u32(&cfg, "hidden_size")?;
        let intermediate = req_u32(&cfg, "intermediate_size")?;
        let num_layers = req_u32(&cfg, "num_hidden_layers")?;
        let nq = req_u32(&cfg, "num_attention_heads")?;
        let nk = req_u32(&cfg, "num_key_value_heads")?;
        let hd = req_u32(&cfg, "head_dim")?;
        let vocab_size = req_usize(&cfg, "vocab_size")?;
        let tcfg = target.text();
        let muse = tcfg["model_type"] == "muse_glimmer_text";
        let block_size = draft_block_size(&cfg, muse)?;
        let window = cfg
            .get("sliding_window")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(2048);
        if muse && window != 2048 {
            return Err("Muse DFlash2 requires a 2048-token sliding window".into());
        }
        let conv_ks = req_u32(dflash, "conv_kernel_size")?;
        let conv_group = req_u32(dflash, "conv_group_size")?;
        let selector_rank = req_u32(dflash, "selector_rank")?;
        let selector_top_k = req_u32(dflash, "selector_top_k")?;
        let mask_token_id = dflash
            .get("mask_token_id")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&id| (id as usize) < vocab_size)
            .ok_or("invalid DFlash2 mask_token_id")?;
        let causal = cfg.get("is_causal").and_then(Value::as_bool).unwrap_or(false);
        let eps = cfg
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let theta = draft_theta(&cfg)?;

        let target_layer_ids: Vec<usize> = dflash
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or("DFlash2 missing target_layer_ids")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| "invalid target_layer_id".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        if target_layer_ids.is_empty() {
            return Err("DFlash2 target_layer_ids cannot be empty".into());
        }

        // Validate against target checkpoint
        let target_hidden = req_u32(tcfg, "hidden_size")?;
        let target_vocab = req_usize(tcfg, "vocab_size")?;
        let target_layers = req_usize(tcfg, "num_hidden_layers")?;
        if muse && req_usize(&cfg, "num_target_layers")? != target_layers {
            return Err("DFlash2 num_target_layers differs from Muse decoder depth".into());
        }
        if hidden != target_hidden || vocab_size != target_vocab {
            return Err(format!(
                "DFlash2 mismatch with target: hidden {hidden} vs {target_hidden}, vocab {vocab_size} vs {target_vocab}"
            ));
        }
        if target_layer_ids.iter().any(|&id| id >= target_layers) {
            return Err("DFlash2 target_layer_ids exceed target num_hidden_layers".into());
        }
        if cfg.get("use_gemma_norm").and_then(Value::as_bool) == Some(true) {
            return Err("DFlash2 use_gemma_norm=true is not supported".into());
        }
        if hd > 128 || nk == 0 || nq % nk != 0 || conv_group == 0 || hidden % conv_group != 0 || selector_top_k > 16 {
            return Err("unsupported DFlash2 head/conv/selector dimensions".into());
        }

        let embed_base = if target.has("language_model.model.embed_tokens.weight") {
            "language_model.model.embed_tokens"
        } else {
            "model.embed_tokens"
        };
        let head_base = if target.has("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else {
            "lm_head"
        };
        let embed_id = target.entry_id(&format!("{embed_base}.weight"));
        let head_id = target.entry_id(&format!("{head_base}.weight"));
        let mask_embedding = match embed_id {
            Some(id) => target.row_by_id(id, embed_base, mask_token_id as usize)?,
            None => target.row(embed_base, mask_token_id as usize)?,
        };
        if mask_embedding.len() != hidden as usize {
            return Err("target mask embedding width mismatch".into());
        }

        // Map model.safetensors
        let st_path = draft_dir.join("model.safetensors");
        let file = File::open(&st_path).map_err(|e| format!("{}: {e}", st_path.display()))?;
        // SAFETY: caller guarantees immutable checkpoint file.
        let mmap = unsafe { MmapOptions::new().map_copy_read_only(&file) }
            .map_err(|e| format!("mapping {}: {e}", st_path.display()))?;
        let tensors = SafeTensors::deserialize(&mmap)
            .map_err(|e| format!("parsing {}: {e}", st_path.display()))?;

        let get_tensor = |name: &str, expected: &[usize]| -> Result<&[u8], String> {
            let t = tensors
                .tensor(name)
                .or_else(|_| tensors.tensor(&format!("model.{name}")))
                .map_err(|_| format!("DFlash2 missing tensor {name}"))?;
            if t.dtype() != Dtype::BF16 {
                return Err(format!("DFlash2 tensor {name} must be BF16, got {:?}", t.dtype()));
            }
            if t.shape() != expected {
                return Err(format!(
                    "DFlash2 tensor {name} shape {:?} != expected {expected:?}",
                    t.shape()
                ));
            }
            Ok(t.data())
        };
        let get_range = |name: &str, expected: &[usize]| -> Result<Range<usize>, String> {
            let data = get_tensor(name, expected)?;
            let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
            Ok(start..start + data.len())
        };

        let pred_cb = get_range(
            "candidate_selector.predecessor_codebook",
            &[vocab_size, selector_rank as usize],
        )?;
        let succ_cb = get_range(
            "candidate_selector.successor_codebook",
            &[vocab_size, selector_rank as usize],
        )?;

        let h = hidden as usize;
        let inter = intermediate as usize;
        let q_dim = (nq * hd) as usize;
        let kv_dim = (nk * hd) as usize;
        let concat_dim = target_layer_ids.len() * h;
        let dyn_dim = 2 * conv_ks as usize * (h / conv_group as usize);

        let mut blob = Vec::new();
        let push_mat = |blob: &mut Vec<u8>, bytes: &[u8], rows: usize, cols: usize| -> Result<(usize, f32), String> {
            match weight_format {
                QuantFormat::Int4Affine => Ok((push_q4_g64_aligned(blob, bytes, rows, cols)?, 1.0)),
                QuantFormat::Int8Affine => Ok((push_q8_g64_aligned(blob, bytes, rows, cols)?, 1.0)),
                QuantFormat::Bf16 => Ok((push_aligned(blob, bytes), 1.0)),
                other => {
                    let qm = QuantMatrix::from_bf16_bytes(other, rows, cols, bytes)?;
                    let ts = qm.tensor_scale();
                    let off = push_aligned(blob, qm.as_bytes());
                    Ok((off, ts))
                }
            }
        };
        let (off_fc, ts_fc) = push_mat(&mut blob, get_tensor("fc.weight", &[h, concat_dim])?, h, concat_dim)?;
        let off_hidden_norm = push_aligned(&mut blob, get_tensor("hidden_norm.weight", &[h])?);
        let off_final_norm = push_aligned(&mut blob, get_tensor("norm.weight", &[h])?);
        let (off_selector_proj, ts_selector_proj) = push_mat(
            &mut blob,
            get_tensor("candidate_selector.hidden_projection.weight", &[selector_rank as usize, h])?,
            selector_rank as usize,
            h,
        )?;

        let mut layers = Vec::with_capacity(num_layers as usize);
        for l in 0..num_layers as usize {
            let p = |s: &str| format!("layers.{l}.{s}");
            let input_norm = push_aligned(&mut blob, get_tensor(&p("input_layernorm.weight"), &[h])?);
            let post_norm = push_aligned(&mut blob, get_tensor(&p("post_attention_layernorm.weight"), &[h])?);
            let attn_base = push_aligned(&mut blob, get_tensor(&p("attention_conv.base_kernel"), &[2, conv_ks as usize, h])?);
            let (attn_kproj, ts_attn_kproj) = push_mat(&mut blob, get_tensor(&p("attention_conv.kernel_projection.weight"), &[dyn_dim, h])?, dyn_dim, h)?;
            let mlp_base = push_aligned(&mut blob, get_tensor(&p("mlp_conv.base_kernel"), &[2, conv_ks as usize, h])?);
            let (mlp_kproj, ts_mlp_kproj) = push_mat(&mut blob, get_tensor(&p("mlp_conv.kernel_projection.weight"), &[dyn_dim, h])?, dyn_dim, h)?;
            let (q_proj, ts_q_proj) = push_mat(&mut blob, get_tensor(&p("self_attn.q_proj.weight"), &[q_dim, h])?, q_dim, h)?;
            let (k_proj, ts_k_proj) = push_mat(&mut blob, get_tensor(&p("self_attn.k_proj.weight"), &[kv_dim, h])?, kv_dim, h)?;
            let (v_proj, ts_v_proj) = push_mat(&mut blob, get_tensor(&p("self_attn.v_proj.weight"), &[kv_dim, h])?, kv_dim, h)?;
            let (o_proj, ts_o_proj) = push_mat(&mut blob, get_tensor(&p("self_attn.o_proj.weight"), &[h, q_dim])?, h, q_dim)?;
            let q_norm = push_aligned(&mut blob, get_tensor(&p("self_attn.q_norm.weight"), &[hd as usize])?);
            let k_norm = push_aligned(&mut blob, get_tensor(&p("self_attn.k_norm.weight"), &[hd as usize])?);
            let (gate_proj, ts_gate_proj) = push_mat(&mut blob, get_tensor(&p("mlp.gate_proj.weight"), &[inter, h])?, inter, h)?;
            let (up_proj, ts_up_proj) = push_mat(&mut blob, get_tensor(&p("mlp.up_proj.weight"), &[inter, h])?, inter, h)?;
            let (down_proj, ts_down_proj) = push_mat(&mut blob, get_tensor(&p("mlp.down_proj.weight"), &[h, inter])?, h, inter)?;
            layers.push(NativeLayerOffsets {
                input_norm, post_norm, attn_base, attn_kproj, mlp_base, mlp_kproj,
                q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, gate_proj, up_proj, down_proj,
                ts_attn_kproj, ts_mlp_kproj, ts_q_proj, ts_k_proj, ts_v_proj, ts_o_proj,
                ts_gate_proj, ts_up_proj, ts_down_proj,
            });
        }

        let ring_cap = window.max(16);
        let native_cfg = NativeConfig {
            hidden,
            intermediate,
            num_layers,
            nq,
            nk,
            hd,
            num_captures: target_layer_ids.len() as u32,
            block_size,
            window,
            ring_cap,
            conv_ks,
            conv_group,
            selector_rank,
            selector_top_k,
            causal: u32::from(causal),
            weight_bits,
            weight_format: weight_format as u32,
            eps,
            theta,
        };
        let layout = NativeWeightsLayout {
            fc: off_fc,
            hidden_norm: off_hidden_norm,
            final_norm: off_final_norm,
            selector_proj: off_selector_proj,
            ts_fc,
            ts_selector_proj,
            layers: layers.as_ptr(),
        };
        let linear_ptr = target.gpu()?.handle_ptr();
        let mut error = [0_u8; 4096];
        // SAFETY: `blob` and `layers` live across synchronous upload into Metal.
        let handle = unsafe {
            emlx_dflash2_create(
                linear_ptr,
                native_cfg,
                blob.as_ptr(),
                blob.len(),
                layout,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| metal_error(&error))?;
        Ok(Self {
            handle,
            linear_ptr,
            cfg: native_cfg,
            muse,
            target_layer_ids,
            vocab_size,
            mask_token_id,
            embed_base,
            head_base,
            embed_id,
            head_id,
            mask_embedding,
            mmap,
            pred_cb,
            succ_cb,
            use_selector: true,
            vocab_subset: true,
            throughput_sizing: false,
            min_cum_prob: 0.0,
            min_drafts: 1,
            weight_bytes: blob.len(),
            calls: Cell::new(0),
            ingest_tokens: Cell::new(0),
            drafted_tokens: Cell::new(0),
            total_ms: Cell::new(0.0),
        })
    }

    pub fn is_q8(&self) -> bool {
        self.cfg.weight_bits == 8
    }

    pub fn weight_bits(&self) -> u32 {
        self.cfg.weight_bits
    }

    pub fn weight_format(&self) -> QuantFormat {
        QuantFormat::ALL
            .get(self.cfg.weight_format as usize)
            .copied()
            .unwrap_or(QuantFormat::Bf16)
    }

    pub fn set_use_selector(&mut self, enabled: bool) {
        self.use_selector = enabled;
    }

    /// Enable or disable adaptive BPE prefix+tail vocabulary subsetting for the
    /// draft head. The target model always verifies over the full vocabulary.
    pub fn set_vocab_subset(&mut self, enabled: bool) {
        self.vocab_subset = enabled;
    }

    /// Dynamically clip proposed drafts once cumulative top-1 confidence falls
    /// below `threshold` (0.0 disables adaptive clipping). Always proposes at
    /// least `min_drafts.min(max_drafts)` tokens.
    pub fn set_adaptive_clip(&mut self, threshold: f32, min_drafts: usize) {
        self.throughput_sizing = false;
        self.min_cum_prob = threshold.clamp(0.0, 1.0);
        self.min_drafts = min_drafts;
    }

    /// Enable expected-throughput-optimal draft depth selection (`argmax_j E[tok(j)] / cost(j)`)
    /// with online sharpness calibration from verified target acceptance.
    pub fn set_throughput_sizing(&mut self, enabled: bool, min_drafts: usize) {
        self.throughput_sizing = enabled;
        self.min_drafts = min_drafts;
        if enabled {
            self.min_cum_prob = 0.0;
        }
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    pub fn block_size(&self) -> usize {
        self.cfg.block_size as usize
    }

    pub fn max_drafts(&self) -> usize {
        self.block_size().saturating_sub(1)
    }

    pub fn stats(&self) -> DFlash2Stats {
        DFlash2Stats {
            calls: self.calls.get(),
            ingest_tokens: self.ingest_tokens.get(),
            drafted_tokens: self.drafted_tokens.get(),
            total_ms: self.total_ms.get(),
            weight_bytes: self.weight_bytes,
        }
    }

    pub fn reset_stats(&self) {
        self.calls.set(0);
        self.ingest_tokens.set(0);
        self.drafted_tokens.set(0);
        self.total_ms.set(0.0);
    }

    /// Allocate an isolated per-request KV ring buffer for this draft model.
    pub fn session(&self) -> Result<Session, String> {
        let mut error = [0_u8; 4096];
        // SAFETY: linear_ptr and handle remain valid for the session's use.
        let ptr = unsafe {
            emlx_dflash2_state_create(
                self.linear_ptr,
                self.handle.as_ptr(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        let state = NonNull::new(ptr).ok_or_else(|| metal_error(&error))?;
        let tail_start = if self.muse && self.vocab_size == 202_048 {
            // Muse reserves 2,048 IDs above the BPE vocabulary for control tokens.
            200_000
        } else if self.vocab_size >= 163_840 {
            ((self.vocab_size - 512) & !63) as u32
        } else {
            self.vocab_size as u32
        };
        let max_d = self.max_drafts();
        let hidden = self.cfg.hidden as usize;
        let k = self.cfg.selector_top_k as usize;
        let rank = self.cfg.selector_rank as usize;
        let mut depth_model = DepthModel::new(self.cfg.weight_bits);
        if self.muse { depth_model.time_unit_ms = 0.0; }
        Ok(Session {
            state,
            fed: 0,
            pending: Vec::new(),
            concat_dim: self.target_layer_ids.len() * hidden,
            window: self.cfg.window as usize,
            sharp: 1.25,
            est_draft_ms: depth_model.last_draft_ms,
            depth_model,
            ema_chosen: max_d as f32,
            full_accept_streak: 0,
            last_probs: [0.0; 8],
            last_proposed: 0,
            seen_max_regular: 0,
            tail_start,
            block_embeds: Vec::with_capacity((1 + max_d) * hidden),
            out_proj: vec![0.0f32; max_d * rank],
            topk_ids: vec![0u32; max_d * k],
            topk_vals: vec![0.0f32; max_d * k],
            ph: vec![0.0f32; rank],
        })
    }

    /// Benchmark median single-step latency (ms) of the real DFlash2 transformer
    /// (`target = None` measures the 5-layer draft body only; `target = Some(...)`
    /// includes the target's packed `lm_head` + top-K reduction).
    pub fn bench_step_ms(
        &self,
        session: &mut Session,
        target: Option<&Checkpoint>,
        block_len: usize,
        ctx_count: usize,
        iters: usize,
    ) -> Result<f64, String> {
        if !(2..=self.cfg.block_size as usize).contains(&block_len) || ctx_count > 8 || iters == 0 {
            return Err("invalid DFlash2 bench_step_ms parameters".into());
        }
        let hidden = self.cfg.hidden as usize;
        let concat_dim = self.cfg.num_captures as usize * hidden;
        let drafts = block_len - 1;
        let rank = self.cfg.selector_rank as usize;
        let k = self.cfg.selector_top_k as usize;
        let ctx_buf = vec![0.01f32; ctx_count.max(1) * concat_dim];
        let blk_buf = vec![0.01f32; block_len * hidden];
        let mut out_hidden = vec![0.0f32; drafts * hidden];
        let mut out_proj = vec![0.0f32; drafts * rank];
        let mut topk_ids = vec![0u32; drafts * k];
        let mut topk_vals = vec![0.0f32; drafts * k];
        let mut used_gpu = false;
        let mut error = [0u8; 4096];

        let head_m = match target {
            Some(t) => Some(t.projection_matrix(self.head_base, None)?),
            None => None,
        };
        let native_head = match &head_m {
            Some(m) => Some(NativeProjection::matrix(m)?),
            None => None,
        };
        let head_ptr = native_head.as_ref().map_or(ptr::null(), |h| h as *const NativeProjection);
        let head_prefix = if native_head.is_some() && self.vocab_size >= 163_840 { 65_536u32 } else { 0u32 };
        let head_tail = if head_prefix > 0 { session.tail_start } else { 0u32 };

        let mut run_one = |pos: u32| -> Result<f64, String> {
            let t0 = Instant::now();
            let ok = unsafe {
                emlx_dflash2_step(
                    self.linear_ptr,
                    self.handle.as_ptr(),
                    session.state.as_ptr(),
                    if ctx_count > 0 { ctx_buf.as_ptr() } else { ptr::null() },
                    pos,
                    ctx_count as u32,
                    blk_buf.as_ptr(),
                    block_len as u32,
                    head_ptr,
                    head_prefix,
                    head_tail,
                    if head_ptr.is_null() { out_hidden.as_mut_ptr() } else { ptr::null_mut() },
                    out_proj.as_mut_ptr(),
                    topk_ids.as_mut_ptr(),
                    topk_vals.as_mut_ptr(),
                    &mut used_gpu,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        };
        for w in 0..4 {
            let _ = run_one(w * 8)?;
        }
        let mut times = Vec::with_capacity(iters);
        for i in 0..iters {
            times.push(run_one(32 + (i as u32 % 16) * (ctx_count as u32))?);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        Ok(times[times.len() / 2])
    }

    /// Ingest any buffered target context for `session` and propose up to
    /// `max_drafts.min(self.max_drafts())` continuation tokens anchored at `anchor`.
    pub fn propose(
        &self,
        session: &mut Session,
        target: &Checkpoint,
        head_name: &str,
        anchor: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        let cap_drafts = max_drafts.min(self.max_drafts());
        if cap_drafts == 0 {
            return Ok(Vec::new());
        }
        // Online adaptive draft horizon: when throughput_sizing consistently clips
        // to short verify depths (e.g. lower-acceptance chat), run the draft model
        // on a smaller block_len to save draft GPU + lm_head + selector latency,
        // widening immediately whenever all proposed tokens are accepted.
        let drafts = if self.throughput_sizing && cap_drafts > 5 {
            if session.full_accept_streak > 0 {
                session.full_accept_streak -= 1;
                cap_drafts
            } else {
                ((session.ema_chosen + 2.5).ceil() as usize).clamp(4, cap_drafts)
            }
        } else {
            cap_drafts
        };
        if anchor as usize >= self.vocab_size {
            return Err("DFlash2 anchor token outside vocabulary".into());
        }
        let started = Instant::now();
        let block_len = 1 + drafts;
        let hidden = self.cfg.hidden as usize;
        let concat_dim = session.concat_dim;
        let pending_rows = session.pending.len() / concat_dim;

        // Bound pending rows to the sliding window (keep newest `window - 1`).
        let keep_ctx = session.window.saturating_sub(1);
        if pending_rows > keep_ctx {
            let drop_rows = pending_rows - keep_ctx;
            session.pending.drain(..drop_rows * concat_dim);
            session.fed += drop_rows;
        }
        let mut remaining = session.pending.len() / concat_dim;
        let mut offset_rows = 0usize;

        // If more than 8 context rows are pending (e.g., after prompt prefill),
        // ingest the leading chunks first, leaving the tail (<= 8 rows) fused into the draft step.
        if remaining > 8 {
            let bulk = remaining - 8;
            let mut error = [0_u8; 4096];
            // SAFETY: pending slice covers bulk * concat_dim f32 values.
            let ok = unsafe {
                emlx_dflash2_ingest(
                    self.linear_ptr,
                    self.handle.as_ptr(),
                    session.state.as_ptr(),
                    session.pending.as_ptr(),
                    session.fed as u32,
                    bulk as u32,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }
            session.fed += bulk;
            offset_rows = bulk;
            remaining -= bulk;
            self.ingest_tokens.set(self.ingest_tokens.get() + bulk);
        }

        // Build block embeddings: [embed(anchor), embed(MASK), ..., embed(MASK)].
        let anchor_emb = match self.embed_id {
            Some(id) => target.row_by_id(id, self.embed_base, anchor as usize)?,
            None => target.row(self.embed_base, anchor as usize)?,
        };
        if anchor_emb.len() != hidden {
            return Err("DFlash2 anchor embedding width mismatch".into());
        }
        session.block_embeds.clear();
        session.block_embeds.extend_from_slice(&anchor_emb);
        for _ in 1..block_len {
            session.block_embeds.extend_from_slice(&self.mask_embedding);
        }

        let head_m = match self.head_id {
            Some(id) if head_name == self.head_base => target.projection_matrix_by_id(id, head_name)?,
            _ => target.projection_matrix(head_name, None)?,
        };
        if head_m.rows != self.vocab_size || head_m.width != hidden {
            return Err(format!("DFlash2 target head {head_name} shape mismatch"));
        }
        let native_head = NativeProjection::matrix(&head_m)?;
        let k = self.cfg.selector_top_k as usize;
        let rank = self.cfg.selector_rank as usize;
        let mut out_hidden = if native_head.is_packed() {
            Vec::new()
        } else {
            vec![0.0f32; drafts * hidden]
        };
        session.out_proj.resize(drafts * rank, 0.0);
        session.topk_ids.resize(drafts * k, 0);
        session.topk_vals.resize(drafts * k, 0.0);
        let mut used_gpu_head = false;
        let mut error = [0_u8; 4096];

        let tail_ptr = if remaining > 0 {
            unsafe { session.pending.as_ptr().add(offset_rows * concat_dim) }
        } else {
            ptr::null()
        };
        session.observe_tokens(&[anchor]);
        let (head_prefix, head_tail_start) = if self.vocab_subset && self.vocab_size >= 163_840 {
            // Self-adapting BPE prefix+tail tiers: score only frequent prefix rows
            // + added-token tail while all observed regular tokens stay within the tier.
            // Immediately widens if any prompt or target-verified token exceeds it.
            let max_reg = session.seen_max_regular as usize;
            let tail = session.tail_start as usize;
            let tail_len = self.vocab_size - tail;
            if max_reg < 32_768 && 32_768 + tail_len + 256 <= self.vocab_size {
                (32_768u32, session.tail_start)
            } else if max_reg < 49_152 && 49_152 + tail_len + 256 <= self.vocab_size {
                (49_152u32, session.tail_start)
            } else if max_reg < 65_536 && 65_536 + tail_len + 256 <= self.vocab_size {
                (65_536u32, session.tail_start)
            } else if max_reg < 81_920 && 81_920 + tail_len + 256 <= self.vocab_size {
                (81_920u32, session.tail_start)
            } else if max_reg < 98_304 && 98_304 + tail_len + 256 <= self.vocab_size {
                (98_304u32, session.tail_start)
            } else if max_reg < 147_456 && 147_456 + tail_len + 256 <= self.vocab_size {
                (147_456u32, session.tail_start)
            } else {
                (0u32, 0u32)
            }
        } else {
            (0u32, 0u32)
        };
        let out_hidden_ptr = if out_hidden.is_empty() { ptr::null_mut() } else { out_hidden.as_mut_ptr() };
        // SAFETY: all input/output buffers are sized and borrowed through synchronous completion.
        let ok = unsafe {
            emlx_dflash2_step(
                self.linear_ptr,
                self.handle.as_ptr(),
                session.state.as_ptr(),
                tail_ptr,
                session.fed as u32,
                remaining as u32,
                session.block_embeds.as_ptr(),
                block_len as u32,
                &native_head,
                head_prefix,
                head_tail_start,
                out_hidden_ptr,
                session.out_proj.as_mut_ptr(),
                session.topk_ids.as_mut_ptr(),
                session.topk_vals.as_mut_ptr(),
                &mut used_gpu_head,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        session.fed += remaining;
        session.pending.clear();
        self.ingest_tokens.set(self.ingest_tokens.get() + remaining);

        if !all_finite(&session.out_proj[..drafts * rank]) {
            return Err("non-finite DFlash2 selector projection".into());
        }
        if !used_gpu_head {
            if out_hidden.is_empty() {
                return Err("DFlash2 GPU head fallback requires host hidden buffer".into());
            }
            if !all_finite(&out_hidden) {
                return Err("non-finite DFlash2 draft hidden state".into());
            }
            let jobs: Vec<_> = out_hidden
                .chunks_exact(hidden)
                .map(|row| (head_name, None, row))
                .collect();
            let logits = target.project_many(&jobs)?;
            for (p, row) in logits.iter().enumerate() {
                let top = cpu_topk(row, k)?;
                for (c, (id, val)) in top.into_iter().enumerate() {
                    session.topk_ids[p * k + c] = id;
                    session.topk_vals[p * k + c] = val;
                }
            }
        }

        let mut probs = [0.0f32; 8];
        let (mut tokens, n_probs) = if self.use_selector {
            self.select_candidates(
                anchor,
                drafts,
                &session.out_proj[..drafts * rank],
                &session.topk_ids[..drafts * k],
                &session.topk_vals[..drafts * k],
                &mut session.ph,
                &mut probs,
            )?
        } else {
            self.select_unary(
                drafts,
                &session.topk_ids[..drafts * k],
                &session.topk_vals[..drafts * k],
                &mut probs,
            )
        };
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        if offset_rows == 0 && session.depth_model.time_unit_ms > 0.0 {
            let clamped = (elapsed_ms as f32 / session.depth_model.time_unit_ms).clamp(0.3, 8.0);
            session.est_draft_ms = 0.8 * session.est_draft_ms + 0.2 * clamped;
            session.depth_model.last_draft_ms = clamped;
        }
        if self.throughput_sizing {
            let best_j = choose_optimal_depth(
                &probs[..n_probs],
                self.min_drafts.min(n_probs),
                session.sharp,
                session.est_draft_ms,
                &session.depth_model,
            );
            session.ema_chosen = 0.72 * session.ema_chosen + 0.28 * (best_j as f32);
            if best_j == drafts && drafts < cap_drafts {
                session.full_accept_streak = session.full_accept_streak.max(1);
            }
            tokens.truncate(best_j);
        }
        session.last_proposed = tokens.len();
        session.last_probs[..tokens.len()].copy_from_slice(&probs[..tokens.len()]);

        self.calls.set(self.calls.get() + 1);
        self.drafted_tokens.set(self.drafted_tokens.get() + tokens.len());
        self.total_ms.set(self.total_ms.get() + elapsed_ms);
        Ok(tokens)
    }

    fn select_unary(&self, drafts: usize, topk_ids: &[u32], topk_vals: &[f32], probs: &mut [f32; 8]) -> (Vec<u32>, usize) {
        let k = self.cfg.selector_top_k as usize;
        let mut out = Vec::with_capacity(drafts);
        let mut cum_prob = 1.0f32;
        for p in 0..drafts {
            let best_id = topk_ids[p * k];
            let best_val = topk_vals[p * k];
            if self.min_cum_prob > 0.0 || self.throughput_sizing {
                let mut denom = 0.0f32;
                for c in 0..k {
                    denom += (topk_vals[p * k + c] - best_val).exp();
                }
                let prob = 1.0 / denom;
                probs[p] = prob;
                if self.min_cum_prob > 0.0 {
                    cum_prob *= prob;
                    if out.len() >= self.min_drafts && cum_prob < self.min_cum_prob {
                        break;
                    }
                }
            }
            out.push(best_id);
        }
        let n = out.len();
        (out, n)
    }

    fn select_candidates(
        &self,
        anchor: u32,
        drafts: usize,
        proj: &[f32],
        topk_ids: &[u32],
        topk_vals: &[f32],
        ph: &mut [f32],
        probs: &mut [f32; 8],
    ) -> Result<(Vec<u32>, usize), String> {
        let k = self.cfg.selector_top_k as usize;
        let rank = self.cfg.selector_rank as usize;
        let pred_bytes = &self.mmap[self.pred_cb.clone()];
        let succ_bytes = &self.mmap[self.succ_cb.clone()];
        let row_bytes = rank * 2;
        let mut pred = anchor as usize;
        let mut scores = [0.0f32; 16];
        let mut out = Vec::with_capacity(drafts);
        let mut cum_prob = 1.0f32;

        for p in 0..drafts {
            let p_off = pred * row_bytes;
            let p_raw = &pred_bytes[p_off..p_off + row_bytes];
            let proj_row = &proj[p * rank..(p + 1) * rank];
            bf16_mul_f32(&mut ph[..rank], proj_row, p_raw);
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = self.vocab_size as u32;
            for c in 0..k {
                let cid = topk_ids[p * k + c] as usize;
                let u_val = topk_vals[p * k + c];
                if cid >= self.vocab_size || !u_val.is_finite() {
                    return Err("invalid DFlash2 top-k candidate".into());
                }
                let s_off = cid * row_bytes;
                let s_raw = &succ_bytes[s_off..s_off + row_bytes];
                let edge = bf16_dot_f32(&ph[..rank], s_raw);
                let score = u_val + edge;
                if !score.is_finite() {
                    return Err("non-finite DFlash2 candidate selector score".into());
                }
                scores[c] = score;
                if score > best_score {
                    best_score = score;
                    best_id = cid as u32;
                }
            }
            if self.min_cum_prob > 0.0 || self.throughput_sizing {
                let mut denom = 0.0f32;
                for c in 0..k {
                    denom += (scores[c] - best_score).exp();
                }
                let prob = 1.0 / denom;
                probs[p] = prob;
                if self.min_cum_prob > 0.0 {
                    cum_prob *= prob;
                    if out.len() >= self.min_drafts && cum_prob < self.min_cum_prob {
                        break;
                    }
                }
            }
            pred = best_id as usize;
            out.push(best_id);
        }
        let n = out.len();
        Ok((out, n))
    }
}

fn choose_optimal_depth(probs: &[f32], min_drafts: usize, sharp: f32, draft_ms: f32, model: &DepthModel) -> usize {
    // Exact Dinkelbach renewal-reward criterion for maximizing long-run tok/s:
    //   argmax_{j in min_drafts..=n} [ (1 + sum_{i=1..j} prod_{t<i} p_t^sharp) - R * (draft_ms + v0 + v1 * j) ]
    // Marginal token j is kept iff its cumulative acceptance probability exceeds R * v1.
    let rate = model.rate_tok_per_ms();
    let min_step = 0.25 * model.v1_ms;
    let mut best_j = min_drafts.min(probs.len());
    let mut best_val = f32::NEG_INFINITY;
    let mut cum = 1.0f32;
    let mut expected = 1.0f32;
    let mut cur_v = 0.0f32;
    for j in 0..=probs.len() {
        let base = model.verify_cost_ms(j);
        cur_v = if j == 0 { base } else { base.max(cur_v + min_step) };
        if j > 0 {
            cum *= probs[j - 1].clamp(1e-6, 1.0).powf(sharp);
            expected += cum;
        }
        if j >= min_drafts {
            let cost = draft_ms + cur_v;
            let val = expected - rate * cost;
            if val > best_val {
                best_val = val;
                best_j = j;
            }
        }
    }
    best_j
}

impl Session {
    /// Append newly committed captured target feature rows (`[num_captures * hidden]` each).
    pub fn push_context(&mut self, rows: &[Vec<f32>]) -> Result<(), String> {
        for row in rows {
            if row.len() != self.concat_dim {
                return Err(format!(
                    "DFlash2 captured row width {} != expected {}",
                    row.len(),
                    self.concat_dim
                ));
            }
            self.pending.extend_from_slice(row);
        }
        let keep_ctx = self.window.saturating_sub(1);
        let pending_rows = self.pending.len() / self.concat_dim;
        if pending_rows > keep_ctx {
            let drop_rows = pending_rows - keep_ctx;
            self.pending.drain(..drop_rows * self.concat_dim);
            self.fed += drop_rows;
        }
        Ok(())
    }

    pub fn fed_and_pending(&self) -> usize {
        self.fed + self.pending.len() / self.concat_dim
    }

    /// Advance the logical context counter for prompt prefix positions dropped
    /// before DFlash2's sliding window during fast long-context prefill.
    pub fn skip_context(&mut self, rows: usize) {
        self.fed += rows;
    }

    /// Calibrate confidence sharpness online from actual target acceptance.
    pub fn observe_verification(&mut self, verified: usize, accepted: usize) {
        let m = verified.min(self.last_proposed).min(8);
        if m == 0 {
            return;
        }
        let mut cum = 1.0f32;
        let mut pred = 0.0f32;
        for &p in &self.last_probs[..m] {
            cum *= p.clamp(1e-6, 1.0).powf(self.sharp);
            pred += cum;
        }
        let err = (pred - accepted as f32) / (m as f32 + 1.0);
        self.sharp = (self.sharp * (0.35 * err).exp()).clamp(0.5, 2.5);
        if verified > 0 && accepted == verified {
            self.ema_chosen = self.ema_chosen.max((verified + 2) as f32);
            self.full_accept_streak = 2;
        }
    }

    /// Update online target verify latency model and running throughput estimate.
    /// Accepts `verified == 0` when a low-confidence draft clipped to an ordinary 1-token step.
    pub fn observe_verify_timing(&mut self, verified: usize, accepted: usize, verify_ms: f32) {
        self.depth_model.observe_verify(verified, accepted, verify_ms);
    }

    /// Record observed regular token IDs (prompt or target-verified) so draft
    /// vocabulary subsetting widens automatically for non-Latin or rare tokens.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        for &id in tokens {
            if id < self.tail_start && id > self.seen_max_regular {
                self.seen_max_regular = id;
            }
        }
    }

    pub(crate) fn observe_i32(&mut self, tokens: &[i32]) {
        // Use the 92nd percentile of prompt regular tokens so a single isolated
        // chat-template marker (e.g. role name) does not force a wide BPE tier
        // while non-Latin prompts still immediately select their full script range.
        // Any single target-verified output token still widens immediately.
        let mut regs: Vec<u32> = tokens
            .iter()
            .filter_map(|&id| u32::try_from(id).ok().filter(|&u| u < self.tail_start))
            .collect();
        if regs.is_empty() {
            return;
        }
        regs.sort_unstable();
        let idx = (regs.len() * 92 / 100).min(regs.len() - 1);
        if regs[idx] > self.seen_max_regular {
            self.seen_max_regular = regs[idx];
        }
    }
}

fn cpu_topk(logits: &[f32], k: usize) -> Result<Vec<(u32, f32)>, String> {
    if logits.is_empty() || !all_finite(logits) {
        return Err("non-finite DFlash2 logits".into());
    }
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (id, &val) in logits.iter().enumerate() {
        let id = id as u32;
        if top.len() < k || val > top.last().unwrap().1 || (val == top.last().unwrap().1 && id < top.last().unwrap().0) {
            let pos = top.partition_point(|&(oid, ov)| ov > val || (ov == val && oid < id));
            if pos < k {
                top.insert(pos, (id, val));
                if top.len() > k {
                    top.pop();
                }
            }
        }
    }
    Ok(top)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_ID: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn muse_assistant_uses_nested_rope_and_a_shorter_metal_block() {
        let cfg = json!({"rope_parameters":{"rope_theta":500000.0}, "dflash_config":{"block_size":16}});
        assert_eq!(draft_theta(&cfg).unwrap(), 500_000.);
        assert_eq!(draft_block_size(&cfg, true).unwrap(), 8);
        assert!(draft_block_size(&cfg, false).is_err());
        assert!(draft_block_size(&json!({"block_size":17}), true).is_err());
        assert!(draft_theta(&json!({"rope_theta":0})).is_err());
        let legacy = json!({"block_size":5,"rope_theta":10000.0});
        assert_eq!(draft_block_size(&legacy, false).unwrap(), 5);
        assert_eq!(draft_theta(&legacy).unwrap(), 10_000.);
    }

    #[test]
    fn dense_verification_latency_is_not_discarded_as_an_outlier() {
        let mut depth = DepthModel::new(4);
        depth.time_unit_ms = 0.;
        depth.observe_verify(0, 0, 3200.);
        assert_eq!(depth.time_unit_ms, 0.);
        depth.observe_verify(2, 1, 180.);
        depth.observe_verify(3, 2, 205.);
        assert!(depth.time_unit_ms > 1.);
        assert_eq!(depth.seen_v[2], 1.);
        assert_eq!(depth.seen_v[3], 1.);
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &[usize], Vec<f32>)]) {
        let mut header = json!({});
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            for &v in values {
                data.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            header[*name] = json!({
                "shape": shape,
                "dtype": "BF16",
                "data_offsets": [start, data.len()]
            });
        }
        let mut h = header.to_string().into_bytes();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut out = Vec::with_capacity(8 + h.len() + data.len());
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        fs::write(path, out).unwrap();
    }

    fn vals(n: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i * 17 + seed * 31 + i / 7) as f32 * 0.137).sin() * scale;
                bf16::from_f32(x).to_f32()
            })
            .collect()
    }

    fn pos_vals(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = 0.7 + 0.4 * ((i * 11 + seed * 19) as f32 * 0.21).cos();
                bf16::from_f32(x).to_f32()
            })
            .collect()
    }

    fn cpu_mm(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
        let m = x.len() / k;
        let n = w.len() / k;
        let mut y = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0.0f32;
                for j in 0..k {
                    s += x[r * k + j] * w[c * k + j];
                }
                y[r * n + c] = s;
            }
        }
        y
    }

    fn cpu_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let d = w.len();
        let mut y = x.to_vec();
        for g in y.chunks_exact_mut(d) {
            let inv = (g.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt().recip();
            for (a, &b) in g.iter_mut().zip(w) {
                *a *= inv * b;
            }
        }
        y
    }

    fn cpu_rope(x: &mut [f32], hd: usize, pos: usize, theta: f32) {
        let half = hd / 2;
        for h in x.chunks_exact_mut(hd) {
            for i in 0..half {
                let (s, c) = (pos as f32 * theta.powf(-(i as f32) / half as f32)).sin_cos();
                let (a, b) = (h[i], h[i + half]);
                h[i] = a * c - b * s;
                h[i + half] = a * s + b * c;
            }
        }
    }

    fn cpu_conv(x: &[f32], dyn_all: &[f32], base: &[f32], d: usize, gs: usize, ks: usize, set: usize) -> Vec<f32> {
        let len = x.len() / d;
        let groups = d / gs;
        let mut out = vec![0.0f32; x.len()];
        for t in 0..len {
            for o in 0..ks {
                if t < o { continue; }
                for c in 0..d {
                    let g = c / gs;
                    let b = base[(set * ks + o) * d + c];
                    let dv = dyn_all[((t * 2 + set) * ks + o) * groups + g];
                    out[t * d + c] += (b + dv) * x[(t - o) * d + c];
                }
            }
        }
        out
    }

    #[test]
    fn metal_dflash2_matches_cpu_oracle_across_ring_wrap_and_session_isolation() {
        let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("emlx-dflash2-test-{}-{id}", std::process::id()));
        let target_dir = root.join("target");
        let draft_dir = root.join("draft");
        fs::create_dir_all(&target_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();

        let (d, inter, nq, nk, hd, vocab, rank, top_k, gs, ks, window) = (64, 128, 4, 2, 16, 48, 32, 8, 16, 2, 16);
        let eps = 1e-6_f32;
        let theta = 10_000.0_f32;
        let mask_id = 47u32;

        // Target minimal checkpoint (embed_tokens + lm_head)
        let embed_w = vals(vocab * d, 1, 0.25);
        let head_w = vals(vocab * d, 2, 0.2);
        fs::write(
            target_dir.join("config.json"),
            json!({
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": d,
                    "vocab_size": vocab,
                    "num_hidden_layers": 6
                }
            })
            .to_string(),
        )
        .unwrap();
        write_safetensors(
            &target_dir.join("model.safetensors"),
            &[
                ("language_model.model.embed_tokens.weight", &[vocab, d], embed_w.clone()),
                ("language_model.lm_head.weight", &[vocab, d], head_w.clone()),
            ],
        );

        // Draft checkpoint (2 layers, 2 captured target layers)
        let fc = vals(d * (2 * d), 3, 0.15);
        let h_norm = pos_vals(d, 4);
        let f_norm = pos_vals(d, 5);
        let s_proj = vals(rank * d, 6, 0.2);
        let pred_cb = vals(vocab * rank, 7, 0.3);
        let succ_cb = vals(vocab * rank, 8, 0.3);
        let mut st_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("fc.weight".into(), vec![d, 2 * d], fc.clone()),
            ("hidden_norm.weight".into(), vec![d], h_norm.clone()),
            ("norm.weight".into(), vec![d], f_norm.clone()),
            ("candidate_selector.hidden_projection.weight".into(), vec![rank, d], s_proj.clone()),
            ("candidate_selector.predecessor_codebook".into(), vec![vocab, rank], pred_cb.clone()),
            ("candidate_selector.successor_codebook".into(), vec![vocab, rank], succ_cb.clone()),
        ];
        struct LayerW {
            in_norm: Vec<f32>,
            post_norm: Vec<f32>,
            a_base: Vec<f32>,
            a_kp: Vec<f32>,
            m_base: Vec<f32>,
            m_kp: Vec<f32>,
            qp: Vec<f32>,
            kp: Vec<f32>,
            vp: Vec<f32>,
            op: Vec<f32>,
            qn: Vec<f32>,
            kn: Vec<f32>,
            gp: Vec<f32>,
            up: Vec<f32>,
            dp: Vec<f32>,
        }
        let mut lw = Vec::new();
        for l in 0..2 {
            let s = 10 + l * 20;
            let w = LayerW {
                in_norm: pos_vals(d, s),
                post_norm: pos_vals(d, s + 1),
                a_base: vals(2 * ks * d, s + 2, 0.4),
                a_kp: vals((2 * ks * d / gs) * d, s + 3, 0.1),
                m_base: vals(2 * ks * d, s + 4, 0.4),
                m_kp: vals((2 * ks * d / gs) * d, s + 5, 0.1),
                qp: vals(nq * hd * d, s + 6, 0.15),
                kp: vals(nk * hd * d, s + 7, 0.15),
                vp: vals(nk * hd * d, s + 8, 0.15),
                op: vals(d * nq * hd, s + 9, 0.15),
                qn: pos_vals(hd, s + 10),
                kn: pos_vals(hd, s + 11),
                gp: vals(inter * d, s + 12, 0.12),
                up: vals(inter * d, s + 13, 0.12),
                dp: vals(d * inter, s + 14, 0.12),
            };
            let p = |k: &str| format!("layers.{l}.{k}");
            st_tensors.push((p("input_layernorm.weight"), vec![d], w.in_norm.clone()));
            st_tensors.push((p("post_attention_layernorm.weight"), vec![d], w.post_norm.clone()));
            st_tensors.push((p("attention_conv.base_kernel"), vec![2, ks, d], w.a_base.clone()));
            st_tensors.push((p("attention_conv.kernel_projection.weight"), vec![2 * ks * d / gs, d], w.a_kp.clone()));
            st_tensors.push((p("mlp_conv.base_kernel"), vec![2, ks, d], w.m_base.clone()));
            st_tensors.push((p("mlp_conv.kernel_projection.weight"), vec![2 * ks * d / gs, d], w.m_kp.clone()));
            st_tensors.push((p("self_attn.q_proj.weight"), vec![nq * hd, d], w.qp.clone()));
            st_tensors.push((p("self_attn.k_proj.weight"), vec![nk * hd, d], w.kp.clone()));
            st_tensors.push((p("self_attn.v_proj.weight"), vec![nk * hd, d], w.vp.clone()));
            st_tensors.push((p("self_attn.o_proj.weight"), vec![d, nq * hd], w.op.clone()));
            st_tensors.push((p("self_attn.q_norm.weight"), vec![hd], w.qn.clone()));
            st_tensors.push((p("self_attn.k_norm.weight"), vec![hd], w.kn.clone()));
            st_tensors.push((p("mlp.gate_proj.weight"), vec![inter, d], w.gp.clone()));
            st_tensors.push((p("mlp.up_proj.weight"), vec![inter, d], w.up.clone()));
            st_tensors.push((p("mlp.down_proj.weight"), vec![d, inter], w.dp.clone()));
            lw.push(w);
        }
        fs::write(
            draft_dir.join("config.json"),
            json!({
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": nq,
                "num_key_value_heads": nk,
                "head_dim": hd,
                "vocab_size": vocab,
                "block_size": 5,
                "sliding_window": window,
                "is_causal": true,
                "rms_norm_eps": eps,
                "rope_theta": theta,
                "dflash_config": {
                    "block_size": 5,
                    "target_layer_ids": [2, 4],
                    "mask_token_id": mask_id,
                    "conv_kernel_size": ks,
                    "conv_group_size": gs,
                    "selector_rank": rank,
                    "selector_top_k": top_k
                }
            })
            .to_string(),
        )
        .unwrap();
        let refs: Vec<(&str, &[usize], Vec<f32>)> = st_tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.clone()))
            .collect();
        write_safetensors(&draft_dir.join("model.safetensors"), &refs);

        let mut target = unsafe { Checkpoint::open(&target_dir) }.unwrap();
        target.set_shared_cache_bytes(16 << 20);
        let draft = unsafe { DFlash2::open(&draft_dir, &target) }.unwrap();
        let mut sess = draft.session().unwrap();
        let mut peer = draft.session().unwrap();

        // Feed 12 context rows (exercises >8 bulk ingest + tail) then 7 more (exercises sliding window wrap > 16)
        let mut all_ctx: Vec<Vec<f32>> = Vec::new();
        for (step, (add_rows, anchor, drafts_req)) in [(12usize, 5u32, 4usize), (7, 11, 3), (3, 19, 4)].into_iter().enumerate() {
            let batch: Vec<Vec<f32>> = (0..add_rows)
                .map(|j| vals(2 * d, 100 + step * 30 + j, 0.5))
                .collect();
            all_ctx.extend(batch.clone());
            sess.push_context(&batch).unwrap();
            let got = draft.propose(&mut sess, &target, "language_model.lm_head", anchor, drafts_req).unwrap();

            // Pure CPU oracle over all_ctx (with exact causal sliding window)
            let flat_ctx: Vec<f32> = all_ctx.iter().flatten().copied().collect();
            let h_ctx = cpu_norm(&cpu_mm(&flat_ctx, &fc, 2 * d), &h_norm, eps);
            let total_ctx = all_ctx.len();
            let blk = 1 + drafts_req;
            let mut h = Vec::with_capacity(blk * d);
            h.extend_from_slice(&embed_w[anchor as usize * d..(anchor as usize + 1) * d]);
            for _ in 1..blk {
                h.extend_from_slice(&embed_w[mask_id as usize * d..(mask_id as usize + 1) * d]);
            }
            for w in &lw {
                let mut ck = cpu_norm(&cpu_mm(&h_ctx, &w.kp, d), &w.kn, eps);
                let cv = cpu_mm(&h_ctx, &w.vp, d);
                for t in 0..total_ctx {
                    cpu_rope(&mut ck[t * nk * hd..(t + 1) * nk * hd], hd, t, theta);
                }
                let res = h.clone();
                let x = cpu_norm(&h, &w.in_norm, eps);
                let dyn_a = cpu_mm(&x, &w.a_kp, d);
                let xp = cpu_conv(&x, &dyn_a, &w.a_base, d, gs, ks, 0);
                let mut q = cpu_norm(&cpu_mm(&xp, &w.qp, d), &w.qn, eps);
                let mut pk = cpu_norm(&cpu_mm(&xp, &w.kp, d), &w.kn, eps);
                let pv = cpu_mm(&xp, &w.vp, d);
                for b in 0..blk {
                    cpu_rope(&mut q[b * nq * hd..(b + 1) * nq * hd], hd, total_ctx + b, theta);
                    cpu_rope(&mut pk[b * nk * hd..(b + 1) * nk * hd], hd, total_ctx + b, theta);
                }
                let mut attn = vec![0.0f32; blk * nq * hd];
                for b in 0..blk {
                    let q_pos = total_ctx + b;
                    let ctx_lo = (q_pos + 1).saturating_sub(window).min(total_ctx);
                    for head in 0..nq {
                        let kvh = head / (nq / nk);
                        let qh = &q[b * nq * hd + head * hd..][..hd];
                        let mut scores = Vec::new();
                        for c in ctx_lo..total_ctx {
                            let kh = &ck[c * nk * hd + kvh * hd..][..hd];
                            scores.push(qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt());
                        }
                        for j in 0..=b {
                            let kh = &pk[j * nk * hd + kvh * hd..][..hd];
                            scores.push(qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt());
                        }
                        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        let out = &mut attn[b * nq * hd + head * hd..][..hd];
                        for (idx, c) in (ctx_lo..total_ctx).enumerate() {
                            let wt = exps[idx] / sum;
                            let vh = &cv[c * nk * hd + kvh * hd..][..hd];
                            for (o, &v) in out.iter_mut().zip(vh) { *o += wt * v; }
                        }
                        for j in 0..=b {
                            let wt = exps[(total_ctx - ctx_lo) + j] / sum;
                            let vh = &pv[j * nk * hd + kvh * hd..][..hd];
                            for (o, &v) in out.iter_mut().zip(vh) { *o += wt * v; }
                        }
                    }
                }
                let o = cpu_mm(&attn, &w.op, nq * hd);
                let fin = cpu_conv(&o, &dyn_a, &w.a_base, d, gs, ks, 1);
                h = res.iter().zip(fin).map(|(a, b)| a + b).collect();

                let res = h.clone();
                let x = cpu_norm(&h, &w.post_norm, eps);
                let dyn_m = cpu_mm(&x, &w.m_kp, d);
                let xp = cpu_conv(&x, &dyn_m, &w.m_base, d, gs, ks, 0);
                let mut g = cpu_mm(&xp, &w.gp, d);
                let u = cpu_mm(&xp, &w.up, d);
                for (gv, uv) in g.iter_mut().zip(u) { *gv = (*gv / (1.0 + (-*gv).exp())) * uv; }
                let down = cpu_mm(&g, &w.dp, inter);
                let fin = cpu_conv(&down, &dyn_m, &w.m_base, d, gs, ks, 1);
                h = res.iter().zip(fin).map(|(a, b)| a + b).collect();
            }
            let h_normed = cpu_norm(&h[d..], &f_norm, eps);
            let logits = cpu_mm(&h_normed, &head_w, d);
            let proj = cpu_mm(&h_normed, &s_proj, d);
            let mut pred = anchor as usize;
            let mut expected = Vec::new();
            for p in 0..drafts_req {
                let top = cpu_topk(&logits[p * vocab..(p + 1) * vocab], top_k).unwrap();
                let mut best_s = f32::NEG_INFINITY;
                let mut best_id = 0u32;
                for (cid, uv) in top {
                    let edge: f32 = (0..rank)
                        .map(|r| pred_cb[pred * rank + r] * proj[p * rank + r] * succ_cb[cid as usize * rank + r])
                        .sum();
                    if uv + edge > best_s {
                        best_s = uv + edge;
                        best_id = cid;
                    }
                }
                pred = best_id as usize;
                expected.push(best_id);
            }
            assert_eq!(got, expected, "step {step} mismatch");
        }

        // Verify peer session stayed completely independent of sess's history
        let peer_ctx = vec![vals(2 * d, 999, 0.5)];
        peer.push_context(&peer_ctx).unwrap();
        let peer_out = draft.propose(&mut peer, &target, "language_model.lm_head", 3, 2).unwrap();
        assert_eq!(peer_out.len(), 2);
        assert_eq!(peer.fed_and_pending(), 1);
        assert_eq!(sess.fed_and_pending(), 22);

        drop((sess, peer, draft, target));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn metal_dflash2_subrange_head_and_min_drafts_zero_match_cpu_oracle() {
        let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("emlx-dflash2-subrange-{}-{id}", std::process::id()));
        let target_dir = root.join("target");
        let draft_dir = root.join("draft");
        fs::create_dir_all(&target_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();

        // Use vocab=2048, d=256 so 4-bit packed lm_head exercises the GPU subrange path.
        let (d, inter, nq, nk, hd, vocab, rank, top_k, gs, ks, window) = (256, 256, 4, 2, 64, 2048, 32, 8, 16, 2, 16);
        let eps = 1e-6_f32;
        let theta = 10_000.0_f32;
        let mask_id = 2040u32;

        let embed_w = vals(vocab * d, 11, 0.25);
        // Packed 4-bit BF16 group-64 lm_head [vocab, d]
        let mut codes = vec![0u8; vocab * d / 2];
        let mut scales = vec![0u8; vocab * (d / 64) * 2];
        let mut biases = vec![0u8; vocab * (d / 64) * 2];
        let mut head_f32 = vec![0.0f32; vocab * d];
        for r in 0..vocab {
            for g in 0..(d / 64) {
                let sc = bf16::from_f32(0.03 + 0.01 * ((r + g * 3) % 7) as f32).to_f32();
                let bi = bf16::from_f32(-0.2 + 0.02 * ((r * 5 + g) % 5) as f32).to_f32();
                let off = (r * (d / 64) + g) * 2;
                scales[off..off + 2].copy_from_slice(&bf16::from_f32(sc).to_le_bytes());
                biases[off..off + 2].copy_from_slice(&bf16::from_f32(bi).to_le_bytes());
                for j in 0..64 {
                    let c = g * 64 + j;
                    let q = ((r * 7 + c * 13 + g) & 15) as u8;
                    let byte_idx = r * (d / 2) + c / 2;
                    if c % 2 == 0 { codes[byte_idx] |= q; } else { codes[byte_idx] |= q << 4; }
                    head_f32[r * d + c] = f32::from(q) * sc + bi;
                }
            }
        }
        fs::write(
            target_dir.join("config.json"),
            json!({
                "model_type": "qwen4_moe",
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": d,
                    "vocab_size": vocab,
                    "num_hidden_layers": 6
                }
            })
            .to_string(),
        )
        .unwrap();
        // Write embed_tokens (BF16) and quantized lm_head (U32/BF16)
        {
            let mut header = json!({});
            let mut data = Vec::new();
            let start = data.len();
            for &v in &embed_w { data.extend_from_slice(&bf16::from_f32(v).to_le_bytes()); }
            header["language_model.model.embed_tokens.weight"] = json!({"shape": [vocab, d], "dtype": "BF16", "data_offsets": [start, data.len()]});
            let s0 = data.len(); data.extend_from_slice(&codes);
            header["language_model.lm_head.weight"] = json!({"shape": [vocab, d / 8], "dtype": "U32", "data_offsets": [s0, data.len()]});
            let s1 = data.len(); data.extend_from_slice(&scales);
            header["language_model.lm_head.scales"] = json!({"shape": [vocab, d / 64], "dtype": "BF16", "data_offsets": [s1, data.len()]});
            let s2 = data.len(); data.extend_from_slice(&biases);
            header["language_model.lm_head.biases"] = json!({"shape": [vocab, d / 64], "dtype": "BF16", "data_offsets": [s2, data.len()]});
            let mut h = header.to_string().into_bytes();
            h.resize(h.len().next_multiple_of(8), b' ');
            let mut out = Vec::with_capacity(8 + h.len() + data.len());
            out.extend_from_slice(&(h.len() as u64).to_le_bytes());
            out.extend_from_slice(&h);
            out.extend_from_slice(&data);
            fs::write(target_dir.join("model.safetensors"), out).unwrap();
        }

        // Minimal 1-layer draft checkpoint
        let fc = vals(d * d, 3, 0.1);
        let h_norm = pos_vals(d, 4);
        let f_norm = pos_vals(d, 5);
        let s_proj = vals(rank * d, 6, 0.1);
        let pred_cb = vals(vocab * rank, 7, 0.1);
        let succ_cb = vals(vocab * rank, 8, 0.1);
        let mut st_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("fc.weight".into(), vec![d, d], fc),
            ("hidden_norm.weight".into(), vec![d], h_norm),
            ("norm.weight".into(), vec![d], f_norm),
            ("candidate_selector.hidden_projection.weight".into(), vec![rank, d], s_proj),
            ("candidate_selector.predecessor_codebook".into(), vec![vocab, rank], pred_cb),
            ("candidate_selector.successor_codebook".into(), vec![vocab, rank], succ_cb),
            ("layers.0.input_layernorm.weight".into(), vec![d], pos_vals(d, 20)),
            ("layers.0.post_attention_layernorm.weight".into(), vec![d], pos_vals(d, 21)),
            ("layers.0.attention_conv.base_kernel".into(), vec![2, ks, d], vals(2 * ks * d, 22, 0.2)),
            ("layers.0.attention_conv.kernel_projection.weight".into(), vec![2 * ks * d / gs, d], vals((2 * ks * d / gs) * d, 23, 0.1)),
            ("layers.0.mlp_conv.base_kernel".into(), vec![2, ks, d], vals(2 * ks * d, 24, 0.2)),
            ("layers.0.mlp_conv.kernel_projection.weight".into(), vec![2 * ks * d / gs, d], vals((2 * ks * d / gs) * d, 25, 0.1)),
            ("layers.0.self_attn.q_proj.weight".into(), vec![nq * hd, d], vals(nq * hd * d, 26, 0.1)),
            ("layers.0.self_attn.k_proj.weight".into(), vec![nk * hd, d], vals(nk * hd * d, 27, 0.1)),
            ("layers.0.self_attn.v_proj.weight".into(), vec![nk * hd, d], vals(nk * hd * d, 28, 0.1)),
            ("layers.0.self_attn.o_proj.weight".into(), vec![d, nq * hd], vals(d * nq * hd, 29, 0.1)),
            ("layers.0.self_attn.q_norm.weight".into(), vec![hd], pos_vals(hd, 30)),
            ("layers.0.self_attn.k_norm.weight".into(), vec![hd], pos_vals(hd, 31)),
            ("layers.0.mlp.gate_proj.weight".into(), vec![inter, d], vals(inter * d, 32, 0.1)),
            ("layers.0.mlp.up_proj.weight".into(), vec![inter, d], vals(inter * d, 33, 0.1)),
            ("layers.0.mlp.down_proj.weight".into(), vec![d, inter], vals(d * inter, 34, 0.1)),
        ];
        fs::write(
            draft_dir.join("config.json"),
            json!({
                "hidden_size": d, "intermediate_size": inter, "num_hidden_layers": 1,
                "num_attention_heads": nq, "num_key_value_heads": nk, "head_dim": hd,
                "vocab_size": vocab, "block_size": 6, "sliding_window": window,
                "is_causal": true, "rms_norm_eps": eps, "rope_theta": theta,
                "dflash_config": {
                    "block_size": 6, "target_layer_ids": [2], "mask_token_id": mask_id,
                    "conv_kernel_size": ks, "conv_group_size": gs,
                    "selector_rank": rank, "selector_top_k": top_k
                }
            })
            .to_string(),
        )
        .unwrap();
        let refs: Vec<(&str, &[usize], Vec<f32>)> = st_tensors.iter_mut().map(|(n, s, v)| (n.as_str(), s.as_slice(), v.clone())).collect();
        write_safetensors(&draft_dir.join("model.safetensors"), &refs);

        let mut target = unsafe { Checkpoint::open(&target_dir) }.unwrap();
        target.set_shared_cache_bytes(32 << 20);
        let mut draft = unsafe { DFlash2::open(&draft_dir, &target) }.unwrap();
        let mut sess = draft.session().unwrap();
        sess.push_context(&[vals(d, 77, 0.3), vals(d, 78, 0.3)]).unwrap();

        // Direct FFI subrange test: prefix=1024, tail_start=1792 -> scores [0..1024) U [1792..2048).
        let head_m = target.projection_matrix("language_model.lm_head", None).unwrap();
        let native_head = NativeProjection::matrix(&head_m).unwrap();
        assert!(native_head.is_packed());
        let mut blk = Vec::with_capacity(5 * d);
        blk.extend_from_slice(&embed_w[5 * d..6 * d]);
        for _ in 0..4 { blk.extend_from_slice(&embed_w[mask_id as usize * d..(mask_id as usize + 1) * d]); }
        let mut out_hidden = vec![0.0f32; 4 * d];
        let mut out_proj = vec![0.0f32; 4 * rank];
        let mut topk_ids = vec![0u32; 4 * top_k];
        let mut topk_vals = vec![0.0f32; 4 * top_k];
        let mut used_gpu = false;
        let mut err = [0u8; 4096];
        // First run with NULL lm_head to get exact normalized draft hidden states.
        let ok = unsafe {
            emlx_dflash2_step(
                draft.linear_ptr, draft.handle.as_ptr(), sess.state.as_ptr(),
                sess.pending.as_ptr(), 0, 2, blk.as_ptr(), 5,
                ptr::null(), 0, 0,
                out_hidden.as_mut_ptr(), out_proj.as_mut_ptr(),
                topk_ids.as_mut_ptr(), topk_vals.as_mut_ptr(),
                &mut used_gpu, err.as_mut_ptr().cast(), err.len(),
            )
        };
        assert!(ok && !used_gpu);
        // Now run with packed lm_head over subrange [0..1024) U [1792..2048) (using already-ingested KV).
        let ok2 = unsafe {
            emlx_dflash2_step(
                draft.linear_ptr, draft.handle.as_ptr(), sess.state.as_ptr(),
                ptr::null(), 2, 0, blk.as_ptr(), 5,
                &native_head, 1024, 1792,
                ptr::null_mut(), out_proj.as_mut_ptr(),
                topk_ids.as_mut_ptr(), topk_vals.as_mut_ptr(),
                &mut used_gpu, err.as_mut_ptr().cast(), err.len(),
            )
        };
        assert!(ok2 && used_gpu);
        // Compare GPU subrange top-k IDs & values against CPU oracle over [0..1024) U [1792..2048).
        let all_logits = cpu_mm(&out_hidden, &head_f32, d);
        for p in 0..4 {
            let row = &all_logits[p * vocab..(p + 1) * vocab];
            let mut sub = vec![f32::NEG_INFINITY; vocab];
            sub[..1024].copy_from_slice(&row[..1024]);
            sub[1792..].copy_from_slice(&row[1792..]);
            let mut top: Vec<(u32, f32)> = (0..1024).chain(1792..vocab).map(|i| (i as u32, sub[i])).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            top.truncate(top_k);
            for c in 0..top_k {
                let gid = topk_ids[p * top_k + c];
                let gval = topk_vals[p * top_k + c];
                assert!(gid < 1024 || gid >= 1792, "ID {gid} outside subrange");
                assert!((gval - top[c].1).abs() < 0.05, "pos {p} rank {c}: gpu {gval} vs cpu {}", top[c].1);
            }
        }

        // Verify min_drafts=0 clips cleanly to empty when threshold=0.9999.
        let mut sess2 = draft.session().unwrap();
        sess2.push_context(&[vals(d, 77, 0.3)]).unwrap();
        draft.set_adaptive_clip(0.9999, 0);
        let clipped = draft.propose(&mut sess2, &target, "language_model.lm_head", 5, 4).unwrap();
        assert!(clipped.is_empty(), "expected min_drafts=0 to clip low-confidence draft to empty");

        // Verify Q8 group-64 draft mode compiles, shrinks weights, and closely matches BF16 oracle.
        let draft_q8 = unsafe { DFlash2::open_with_options(&draft_dir, &target, true) }.unwrap();
        assert!(draft_q8.is_q8());
        assert!(draft_q8.stats().weight_bytes < draft.stats().weight_bytes);
        let mut sess_q8 = draft_q8.session().unwrap();
        sess_q8.push_context(&[vals(d, 77, 0.3), vals(d, 78, 0.3)]).unwrap();
        let mut out_hidden_q8 = vec![0.0f32; 4 * d];
        let mut out_proj_q8 = vec![0.0f32; 4 * rank];
        let mut topk_ids_q8 = vec![0u32; 4 * top_k];
        let mut topk_vals_q8 = vec![0.0f32; 4 * top_k];
        let ok_q8 = unsafe {
            emlx_dflash2_step(
                draft_q8.linear_ptr, draft_q8.handle.as_ptr(), sess_q8.state.as_ptr(),
                sess_q8.pending.as_ptr(), 0, 2, blk.as_ptr(), 5,
                ptr::null(), 0, 0,
                out_hidden_q8.as_mut_ptr(), out_proj_q8.as_mut_ptr(),
                topk_ids_q8.as_mut_ptr(), topk_vals_q8.as_mut_ptr(),
                &mut used_gpu, err.as_mut_ptr().cast(), err.len(),
            )
        };
        assert!(ok_q8 && !used_gpu);
        let max_abs = out_hidden.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_diff = out_hidden
            .iter()
            .zip(&out_hidden_q8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_num: f32 = out_hidden.iter().zip(&out_hidden_q8).map(|(a, b)| a * b).sum();
        let cos_da: f32 = out_hidden.iter().map(|a| a * a).sum::<f32>().sqrt();
        let cos_db: f32 = out_hidden_q8.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = cos_num / (cos_da * cos_db);
        assert!(cos > 0.99 && max_diff < 0.35,
            "Q8 drift: max_diff={max_diff} max_abs={max_abs} cos={cos} bf16={:?} q8={:?}",
            &out_hidden[..6], &out_hidden_q8[..6]);

        // Verify Q4 group-64 draft mode compiles, shrinks weights further, and matches
        // an independent BF16 model loaded with the exact Q4-dequantized weights.
        let draft_q4 = unsafe { DFlash2::open_with_bits(&draft_dir, &target, 4) }.unwrap();
        assert_eq!(draft_q4.weight_bits(), 4);
        assert!(draft_q4.stats().weight_bytes < draft_q8.stats().weight_bytes);
        let mut sess_q4 = draft_q4.session().unwrap();
        sess_q4.push_context(&[vals(d, 77, 0.3), vals(d, 78, 0.3)]).unwrap();
        let mut out_hidden_q4 = vec![0.0f32; 4 * d];
        let mut out_proj_q4 = vec![0.0f32; 4 * rank];
        let mut topk_ids_q4 = vec![0u32; 4 * top_k];
        let mut topk_vals_q4 = vec![0.0f32; 4 * top_k];
        let ok_q4 = unsafe {
            emlx_dflash2_step(
                draft_q4.linear_ptr, draft_q4.handle.as_ptr(), sess_q4.state.as_ptr(),
                sess_q4.pending.as_ptr(), 0, 2, blk.as_ptr(), 5,
                ptr::null(), 0, 0,
                out_hidden_q4.as_mut_ptr(), out_proj_q4.as_mut_ptr(),
                topk_ids_q4.as_mut_ptr(), topk_vals_q4.as_mut_ptr(),
                &mut used_gpu, err.as_mut_ptr().cast(), err.len(),
            )
        };
        assert!(ok_q4 && !used_gpu);
        // Build an exact BF16 oracle checkpoint with the Q4-dequantized weight matrices.
        let dequant_q4 = |data: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let mut bf16_in = Vec::with_capacity(data.len() * 2);
            for &v in data { bf16_in.extend_from_slice(&bf16::from_f32(v).to_le_bytes()); }
            let mut blob = Vec::new();
            let off = push_q4_g64_aligned(&mut blob, &bf16_in, rows, cols).unwrap();
            let code_bytes = (rows * (cols / 2)).next_multiple_of(256);
            let param_bytes = (rows * (cols / 64) * 2).next_multiple_of(256);
            let codes = &blob[off..off + code_bytes];
            let scales = &blob[off + code_bytes..off + code_bytes + param_bytes];
            let biases = &blob[off + code_bytes + param_bytes..off + code_bytes + 2 * param_bytes];
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for g in 0..(cols / 64) {
                    let p = (r * (cols / 64) + g) * 2;
                    let sc = bf16_to_f32(scales[p], scales[p + 1]);
                    let bi = bf16_to_f32(biases[p], biases[p + 1]);
                    for i in 0..64 {
                        let b = codes[r * (cols / 2) + g * 32 + i / 2];
                        let q = if i % 2 == 0 { b & 15 } else { b >> 4 };
                        out[r * cols + g * 64 + i] = f32::from(q) * sc + bi;
                    }
                }
            }
            out
        };
        let draft_q4_ref_dir = root.join("draft_q4_ref");
        fs::create_dir_all(&draft_q4_ref_dir).unwrap();
        fs::copy(draft_dir.join("config.json"), draft_q4_ref_dir.join("config.json")).unwrap();
        let q4_mat_names = [
            "fc.weight", "candidate_selector.hidden_projection.weight",
            "layers.0.attention_conv.kernel_projection.weight",
            "layers.0.mlp_conv.kernel_projection.weight",
            "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight", "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
        ];
        let q4_ref_tensors: Vec<(&str, &[usize], Vec<f32>)> = st_tensors
            .iter()
            .map(|(n, s, v)| {
                let data = if q4_mat_names.contains(&n.as_str()) {
                    dequant_q4(v, s[0], s[1])
                } else {
                    v.clone()
                };
                (n.as_str(), s.as_slice(), data)
            })
            .collect();
        write_safetensors(&draft_q4_ref_dir.join("model.safetensors"), &q4_ref_tensors);
        let draft_q4_oracle = unsafe { DFlash2::open(&draft_q4_ref_dir, &target) }.unwrap();
        let mut sess_q4_oracle = draft_q4_oracle.session().unwrap();
        sess_q4_oracle.push_context(&[vals(d, 77, 0.3), vals(d, 78, 0.3)]).unwrap();
        let mut out_hidden_q4_ref = vec![0.0f32; 4 * d];
        let mut out_proj_q4_ref = vec![0.0f32; 4 * rank];
        let ok_q4_ref = unsafe {
            emlx_dflash2_step(
                draft_q4_oracle.linear_ptr, draft_q4_oracle.handle.as_ptr(), sess_q4_oracle.state.as_ptr(),
                sess_q4_oracle.pending.as_ptr(), 0, 2, blk.as_ptr(), 5,
                ptr::null(), 0, 0,
                out_hidden_q4_ref.as_mut_ptr(), out_proj_q4_ref.as_mut_ptr(),
                topk_ids_q4.as_mut_ptr(), topk_vals_q4.as_mut_ptr(),
                &mut used_gpu, err.as_mut_ptr().cast(), err.len(),
            )
        };
        assert!(ok_q4_ref && !used_gpu);
        let max_q4_err = out_hidden_q4
            .iter()
            .zip(&out_hidden_q4_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_q4_proj_err = out_proj_q4
            .iter()
            .zip(&out_proj_q4_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q4_err < 0.05 && max_q4_proj_err < 0.05 && all_finite(&out_hidden_q4),
            "Q4 kernel vs dequant oracle mismatch: max_hidden_err={max_q4_err} max_proj_err={max_q4_proj_err}");

        // Verify every modular QuantFormat (MXFP4, NVFP4, MXFP8, NVFP8, MXINT4, MXINT8, INT8-row, FP16)
        // end-to-end inside DFlash2 against an exact FP32 CPU oracle using the format's exact dequantized weights!
        let ctx_rows = [vals(d, 77, 0.3), vals(d, 78, 0.3)];
        let flat_ctx: Vec<f32> = ctx_rows.iter().flatten().copied().collect();
        let find_t = |name: &str| -> (&[usize], &[f32]) {
            let t = st_tensors.iter().find(|(n, _, _)| n == name).unwrap();
            (&t.1, &t.2)
        };
        for fmt in [
            QuantFormat::MxFp4,
            QuantFormat::NvFp4,
            QuantFormat::MxFp8,
            QuantFormat::NvFp8,
            QuantFormat::MxInt4,
            QuantFormat::MxInt8,
            QuantFormat::Int8Row,
            QuantFormat::Fp16,
        ] {
            let df_q = unsafe { DFlash2::open_with_format(&draft_dir, &target, fmt) }.unwrap();
            assert_eq!(df_q.weight_format(), fmt);
            let mut s_q = df_q.session().unwrap();
            s_q.push_context(&ctx_rows).unwrap();
            let mut h_q = vec![0.0f32; 4 * d];
            let mut p_q = vec![0.0f32; 4 * rank];
            let ok_q = unsafe {
                emlx_dflash2_step(
                    df_q.linear_ptr, df_q.handle.as_ptr(), s_q.state.as_ptr(),
                    s_q.pending.as_ptr(), 0, 2, blk.as_ptr(), 5,
                    ptr::null(), 0, 0,
                    h_q.as_mut_ptr(), p_q.as_mut_ptr(),
                    topk_ids_q4.as_mut_ptr(), topk_vals_q4.as_mut_ptr(),
                    &mut used_gpu, err.as_mut_ptr().cast(), err.len(),
                )
            };
            assert!(ok_q && !used_gpu && all_finite(&h_q) && all_finite(&p_q), "{fmt:?} step failed");

            let deq = |name: &str| -> Vec<f32> {
                let (s, v) = find_t(name);
                let mut bf16_in = Vec::with_capacity(v.len() * 2);
                for &x in v { bf16_in.extend_from_slice(&bf16::from_f32(x).to_le_bytes()); }
                QuantMatrix::from_bf16_bytes(fmt, s[0], s[1], &bf16_in).unwrap().dequantize_f32()
            };
            // Exact FP32 CPU forward pass on the exact quantized weights
            let h_ctx = cpu_norm(&cpu_mm(&flat_ctx, &deq("fc.weight"), d), find_t("hidden_norm.weight").1, eps);
            let mut ck = cpu_norm(&cpu_mm(&h_ctx, &deq("layers.0.self_attn.k_proj.weight"), d), find_t("layers.0.self_attn.k_norm.weight").1, eps);
            let cv = cpu_mm(&h_ctx, &deq("layers.0.self_attn.v_proj.weight"), d);
            for t in 0..2 {
                cpu_rope(&mut ck[t * nk * hd..(t + 1) * nk * hd], hd, t, theta);
            }
            let mut h = blk.clone();
            let res = h.clone();
            let x = cpu_norm(&h, find_t("layers.0.input_layernorm.weight").1, eps);
            let dyn_a = cpu_mm(&x, &deq("layers.0.attention_conv.kernel_projection.weight"), d);
            let xp = cpu_conv(&x, &dyn_a, find_t("layers.0.attention_conv.base_kernel").1, d, gs, ks, 0);
            let mut q = cpu_norm(&cpu_mm(&xp, &deq("layers.0.self_attn.q_proj.weight"), d), find_t("layers.0.self_attn.q_norm.weight").1, eps);
            let mut pk = cpu_norm(&cpu_mm(&xp, &deq("layers.0.self_attn.k_proj.weight"), d), find_t("layers.0.self_attn.k_norm.weight").1, eps);
            let pv = cpu_mm(&xp, &deq("layers.0.self_attn.v_proj.weight"), d);
            for b in 0..5 {
                cpu_rope(&mut q[b * nq * hd..(b + 1) * nq * hd], hd, 2 + b, theta);
                cpu_rope(&mut pk[b * nk * hd..(b + 1) * nk * hd], hd, 2 + b, theta);
            }
            let mut attn = vec![0.0f32; 5 * nq * hd];
            for b in 0..5 {
                for head in 0..nq {
                    let kvh = head / (nq / nk);
                    let qh = &q[b * nq * hd + head * hd..][..hd];
                    let mut scores = Vec::new();
                    for c in 0..2 {
                        let kh = &ck[c * nk * hd + kvh * hd..][..hd];
                        scores.push(qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt());
                    }
                    for j in 0..=b {
                        let kh = &pk[j * nk * hd + kvh * hd..][..hd];
                        scores.push(qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt());
                    }
                    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    let out = &mut attn[b * nq * hd + head * hd..][..hd];
                    for c in 0..2 {
                        let wt = exps[c] / sum;
                        for (o, &v) in out.iter_mut().zip(&cv[c * nk * hd + kvh * hd..][..hd]) { *o += wt * v; }
                    }
                    for j in 0..=b {
                        let wt = exps[2 + j] / sum;
                        for (o, &v) in out.iter_mut().zip(&pv[j * nk * hd + kvh * hd..][..hd]) { *o += wt * v; }
                    }
                }
            }
            let o = cpu_mm(&attn, &deq("layers.0.self_attn.o_proj.weight"), nq * hd);
            let fin_a = cpu_conv(&o, &dyn_a, find_t("layers.0.attention_conv.base_kernel").1, d, gs, ks, 1);
            h = res.iter().zip(fin_a).map(|(a, b)| a + b).collect();

            let res = h.clone();
            let x = cpu_norm(&h, find_t("layers.0.post_attention_layernorm.weight").1, eps);
            let dyn_m = cpu_mm(&x, &deq("layers.0.mlp_conv.kernel_projection.weight"), d);
            let xp = cpu_conv(&x, &dyn_m, find_t("layers.0.mlp_conv.base_kernel").1, d, gs, ks, 0);
            let mut g = cpu_mm(&xp, &deq("layers.0.mlp.gate_proj.weight"), d);
            let u = cpu_mm(&xp, &deq("layers.0.mlp.up_proj.weight"), d);
            for (gv, uv) in g.iter_mut().zip(u) { *gv = (*gv / (1.0 + (-*gv).exp())) * uv; }
            let max_mlp_mid = g.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let down = cpu_mm(&g, &deq("layers.0.mlp.down_proj.weight"), inter);
            let fin_m = cpu_conv(&down, &dyn_m, find_t("layers.0.mlp_conv.base_kernel").1, d, gs, ks, 1);
            h = res.iter().zip(fin_m).map(|(a, b)| a + b).collect();
            let h_ref = cpu_norm(&h[d..], find_t("norm.weight").1, eps);
            let p_ref = cpu_mm(&h_ref, &deq("candidate_selector.hidden_projection.weight"), d);

            let rel_err = |a: &[f32], b: &[f32]| -> (f32, f32) {
                let (mut dot, mut na, mut nb, mut se) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in a.iter().zip(b) {
                    let (xf, yf) = (x as f64, y as f64);
                    dot += xf * yf;
                    na += xf * xf;
                    nb += yf * yf;
                    se += (xf - yf) * (xf - yf);
                }
                ((dot / (na.sqrt() * nb.sqrt() + 1e-30)) as f32, (se / (nb + 1e-30)).sqrt() as f32)
            };
            let (h_cos, h_rmse) = rel_err(&h_q, &h_ref);
            let (p_cos, p_rmse) = rel_err(&p_q, &p_ref);
            assert!(
                h_cos > 0.9999 && p_cos > 0.9999 && h_rmse < 0.01 && p_rmse < 0.01,
                "{fmt:?} DFlash2 GPU vs exact FP32 CPU oracle mismatch: h_cos={h_cos:.6} h_rmse={h_rmse:.5} p_cos={p_cos:.6} p_rmse={p_rmse:.5} max_mlp={max_mlp_mid:.1}"
            );
        }

        drop((sess, sess2, sess_q8, sess_q4, sess_q4_oracle, draft, draft_q8, draft_q4, draft_q4_oracle, target));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn depth_model_learns_slope_and_clips_by_dinkelbach() {
        let mut model = DepthModel::new(4);
        // Feed a synthetic linear verify curve v(j) = 4.0 + 1.5 * j plus cold-miss outliers.
        for step in 0..40 {
            let j = step % 6;
            let v_ms = 4.0 + 1.5 * j as f32;
            model.observe_verify(j, j.min(3), v_ms);
        }
        assert!((model.v0_ms - 4.0).abs() < 0.25, "v0_ms={}", model.v0_ms);
        assert!((model.v1_ms - 1.5).abs() < 0.15, "v1_ms={}", model.v1_ms);
        let rate_before = model.rate_tok_per_ms();
        // Extreme cold-miss outlier (> 2.2x expected) must be ignored.
        model.observe_verify(2, 1, 55.0);
        assert!((model.v0_ms - 4.0).abs() < 0.25);
        assert!((model.v1_ms - 1.5).abs() < 0.15);
        assert_eq!(model.rate_tok_per_ms(), rate_before);

        // High-confidence prefix keeps confident tokens and drops the low-confidence tail.
        let high = [0.95f32, 0.92, 0.90, 0.85, 0.10];
        let depth_high = choose_optimal_depth(&high, 0, 1.0, 1.0, &model);
        assert_eq!(depth_high, 4, "expected to keep 4 confident tokens, got {depth_high}");

        // Low-confidence sequence clips to 0 when min_drafts == 0, or respects min_drafts.
        let low = [0.10f32, 0.10, 0.10];
        assert_eq!(choose_optimal_depth(&low, 0, 1.0, 1.0, &model), 0);
        assert_eq!(choose_optimal_depth(&low, 1, 1.0, 1.0, &model), 1);

        // Even if a transient GPU spike inflates ema_v[1] above ema_v[5], monotonic
        // smoothing must prevent low-confidence deeper depths from looking cheaper.
        model.ema_v[1] = 20.0;
        model.seen_v[1] = 10.0;
        model.ema_v[5] = 8.0;
        model.seen_v[5] = 10.0;
        let low5 = [0.05f32, 0.05, 0.05, 0.05, 0.05];
        assert_eq!(choose_optimal_depth(&low5, 1, 1.0, 1.0, &model), 1);
    }
}
