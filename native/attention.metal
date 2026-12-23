// Included after linear.metal. The concurrent encoder separates dependent
// attention stages with buffer barriers.
struct AttentionShape {
    uint nk, heads, dk, dv, conv, gate, rotary, pos;
    float eps, theta, offset;
    int rope_delta;
};

struct MropeParams {
    ulong axis_lo;
    ulong axis_hi;
};

inline uint mrope_axis(MropeParams mp, uint i) {
    return (i < 32u) ? uint((mp.axis_lo >> (2u * i)) & 3u)
                     : uint((mp.axis_hi >> (2u * (i - 32u))) & 3u);
}

inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }

// Validate each raw projection at its first consumer, before in-place writes
// or a saturating sigmoid. Failure bits address the whole flattened batch.
// qk_read / qk_write select ping-pong slots (0 or 1) for shared Q/K conv
// history so per-value-head kernels run race-free in-place across all cores.
struct AttentionWindow { uint span, first, separate, record, qk_read, qk_write; };

inline uint qk_hist_offset(constant AttentionShape &s, uint slot, uint i) {
    uint channels = 2 * s.nk * s.dk + s.heads * s.dv;
    uint base = s.heads * s.dv * s.dk;
    return slot ? (base + (s.conv - 1) * channels + i) : (base + i);
}

inline uint qk_hist_stride(constant AttentionShape &s, uint slot) {
    return slot ? (2 * s.nk * s.dk) : (2 * s.nk * s.dk + s.heads * s.dv);
}

// One row per speculative input: raw convolution channels, normalized
// keys, decay per head, and the rank-one update per value channel.
inline uint delta_stride(constant AttentionShape &s) {
    return 3 * s.nk * s.dk + s.heads * (2 * s.dv + 1);
}

inline void attention_error(device atomic_uint *invalid, uint row) {
    atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
}

// State = [value-head memory, raw channel history oldest first, optional Q/K ping-pong].
// One thread owns a channel across all taps. Keep raw inputs, not the SiLU result.
template <uint T>
inline void convolve_channel(device const float *previous, device float *history, device const float *weights, device float *qkv,
                             constant AttentionWindow &window, device atomic_uint *invalid,
                             uint channels, uint r_stride, uint w_stride, uint length) {
    float taps[T];
    for (uint j = 0; j + 1 < length; ++j) taps[j] = previous[j * r_stride];
    for (uint t = 0; t < window.span; ++t) {
        taps[length - 1] = qkv[t * channels];
        if (!isfinite(taps[length - 1])) attention_error(invalid, window.first + t);
        float sum = 0;
        for (uint j = 0; j < length; ++j) {
            sum += taps[j] * weights[j];
            if (j) taps[j - 1] = taps[j];
        }
        qkv[t * channels] = sum * logistic(sum);
    }
    for (uint j = 0; j + 1 < length; ++j) history[j * w_stride] = taps[j];
}

kernel void delta_conv(constant AttentionShape &s [[buffer(0)]],
                       device float *state [[buffer(1)]],
                       device const float *source [[buffer(12)]],
                       device float *factors [[buffer(13)]],
                       device const float *weights [[buffer(2)]],
                       device float *qkv [[buffer(3)]],
                       device const uint *stop [[buffer(9)]],
                       constant AttentionWindow &window [[buffer(10)]],
                       device atomic_uint *invalid [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    if (*stop) return;
    uint qk_ch = 2 * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    if (i >= channels) return;
    if (window.record) for (uint t = 0; t < window.span; ++t)
        factors[t * delta_stride(s) + i] = qkv[t * channels + i];
    bool is_qk = (s.conv > 1) && (i < qk_ch);
    uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * s.dv * s.dk + (s.conv > 1 ? i : 0));
    uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * s.dv * s.dk + (s.conv > 1 ? i : 0));
    uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
    device float *history = state + w_off;
    device const float *previous = (window.separate ? source : state) + r_off;
    weights += i * s.conv;
    if (s.conv == 4) convolve_channel<4>(previous, history, weights, qkv + i, window, invalid, channels, r_stride, w_stride, 4);
    else convolve_channel<8>(previous, history, weights, qkv + i, window, invalid, channels, r_stride, w_stride, s.conv);
}

// Normalize queries and keys by L2 norm (not RMS); compute each decay once.
kernel void delta_prepare(constant AttentionShape &s [[buffer(0)]],
                          device float *factors [[buffer(13)]],
                          device const float *weights [[buffer(2)]],
                          device float *qkv [[buffer(3)]],
                          device float *b [[buffer(5)]], device float *a [[buffer(6)]],
                          constant AttentionWindow &window [[buffer(10)]],
                          device atomic_uint *invalid [[buffer(11)]],
                          uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint log_keys = pos.y * delta_stride(s) + 2 * s.nk * s.dk + s.heads * s.dv;
    qkv += pos.y * (2 * s.nk * s.dk + s.heads * s.dv);
    a += pos.y * s.heads;
    b += pos.y * s.heads;
    if (h < 2 * s.nk) {
        device float *v = qkv + h * s.dk;
        float sum = 0;
        for (uint i = lane; i < s.dk; i += 32) sum += v[i] * v[i];
        float scale = (h < s.nk ? rsqrt(float(s.dk)) : 1.0f) * rsqrt(simd_sum(sum) + 1e-6f);
        for (uint i = lane; i < s.dk; i += 32) {
            v[i] *= scale;
            if (window.record && h >= s.nk) factors[log_keys + (h - s.nk) * s.dk + i] = v[i];
        }
    } else if (lane == 0) {
        uint i = h - 2 * s.nk;
        if (!isfinite(a[i]) || !isfinite(b[i])) attention_error(invalid, window.first + pos.y);
        device const float *dt = weights + (2 * s.nk * s.dk + s.heads * s.dv) * s.conv;
        float t = a[i] + dt[i];
        // Metal has no log1p. Correct the rounding of 1+x for small x.
        float x = exp(-abs(t)), u = 1.0f + x;
        float softplus = max(t, 0.0f) + (u == 1.0f ? x : log(u) * (x / (u - 1.0f)));
        a[i] = exp(-exp(dt[s.heads + i]) * softplus);
        if (window.record) factors[log_keys + s.nk * s.dk + i] = a[i];
        b[i] = logistic(b[i]);
    }
}

inline float delta_next(float decay, float state, float key, float delta) {
    return decay * state + key * delta;
}

// Reuse Q, K, beta and decay across adjacent value rows of one head.
// Each lane owns its same columns for the entire span. Keep the 128-wide
// path statically sized so its state stays in registers across tokens.
template <uint R, uint Columns>
inline void update_rows(constant AttentionShape &s, device const float *source, device float *state, device float *qkv,
                        device const float *beta, device const float *decay, uint span,
                        uint row, uint lane, uint dk, device float *factors, uint record) {
    uint h = row / s.dv;
    device float *memory = state + row * dk;
    // The aligned specialization has a compile-time trip count, not a
    // runtime loop starting at an arbitrary lane. Tail lanes own fewer words.
    uint words = dk % 32 == 0 ? dk / 32 : (dk + 31 - lane) / 32;
    float local[R][Columns];
    for (uint r = 0; r < R; ++r)
        for (uint i = 0; i < words; ++i) local[r][i] = source[(row + r) * dk + 32 * i + lane];
    for (uint t = 0; t < span; ++t) {
        device const float *q = qkv + (h / (s.heads / s.nk)) * dk;
        device const float *k = q + s.nk * dk;
        device float *values = qkv + 2 * s.nk * dk + row;
        float dot[R] = {}, result[R] = {}, delta[R];
        for (uint i = 0; i < words; ++i)
            for (uint r = 0; r < R; ++r) dot[r] += local[r][i] * k[32 * i + lane];
        uint head = t * s.heads + h;
        for (uint r = 0; r < R; ++r)
            delta[r] = (values[r] - decay[head] * simd_sum(dot[r])) * beta[head];
        if (record && lane == 0) {
            uint first = (t + 1) * delta_stride(s) - s.heads * s.dv + row;
            for (uint r = 0; r < R; ++r) factors[first + r] = delta[r];
        }
        for (uint i = 0; i < words; ++i) for (uint r = 0; r < R; ++r) {
            float next = delta_next(decay[head], local[r][i], k[32 * i + lane], delta[r]);
            local[r][i] = next;
            result[r] += next * q[32 * i + lane];
        }
        for (uint r = 0; r < R; ++r) {
            float y = simd_sum(result[r]);
            if (lane == 0) values[r] = y;
        }
        qkv += 2 * s.nk * dk + s.heads * s.dv;
    }
    for (uint r = 0; r < R; ++r)
        for (uint i = 0; i < words; ++i) memory[r * dk + 32 * i + lane] = local[r][i];
}

// Coalesced float4 update for dk == 128 so fallback delta_update and fused
// delta_update_gate share identical FP32 dot-product order across all dv/conv/span.
template <uint R>
inline void update_rows_128(constant AttentionShape &s, device const float *source, device float *state, device float *qkv,
                            device const float *beta, device const float *decay, uint span,
                            uint row, uint lane, device float *factors, uint record) {
    uint h = row / s.dv;
    device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
    device const float4 *prev4 = reinterpret_cast<device const float4 *>(source + row * 128);
    float4 local[R];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) local[r] = prev4[r * 32 + lane];
    uint kv_h = h / (s.heads / s.nk);
    uint channels = 2 * s.nk * 128 + s.heads * s.dv;
    uint stride = delta_stride(s);
    for (uint t = 0; t < span; ++t) {
        float4 qv = reinterpret_cast<device const float4 *>(qkv + kv_h * 128)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(qkv + (s.nk + kv_h) * 128)[lane];
        device float *values = qkv + 2 * s.nk * 128 + row;
        uint head = t * s.heads + h;
        float dec = decay[head], bet = beta[head];
        float delta[R];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r)
            delta[r] = (values[r] - dec * simd_sum(dot(local[r], kv))) * bet;
        if (record && lane == 0) {
            uint first = (t + 1) * stride - s.heads * s.dv + row;
            for (uint r = 0; r < R; ++r) factors[first + r] = delta[r];
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            local[r] = dec * local[r] + kv * delta[r];
            float y = simd_sum(dot(local[r], qv));
            if (lane == 0) values[r] = y;
        }
        qkv += channels;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) memory4[r * 32 + lane] = local[r];
}

kernel void delta_update(constant AttentionShape &s [[buffer(0)]],
                         device float *state [[buffer(1)]],
                         device const float *source [[buffer(12)]],
                         device float *factors [[buffer(13)]],
                         device float *qkv [[buffer(3)]],
                         device const float *beta [[buffer(5)]], device const float *decay [[buffer(6)]],
                         device const uint *stop [[buffer(9)]],
                         constant AttentionWindow &window [[buffer(10)]],
                         uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    device const float *previous = window.separate ? source : state;
    if (s.dk == 128 && s.dv % 4 == 0)
        update_rows_128<4>(s, previous, state, qkv, beta, decay, window.span, i / 32 * 4, lane, factors, window.record);
    else if (s.dk == 128)
        update_rows_128<1>(s, previous, state, qkv, beta, decay, window.span, i / 32, lane, factors, window.record);
    else update_rows<1, 8>(s, previous, state, qkv, beta, decay, window.span, i / 32, lane, s.dk, factors, window.record);
}

// Reconstruct from the unchanged prefix, never by dividing out a decay.
// One thread owns one matrix entry or one raw convolution-history sample.
// Always writes repaired conv history into slot 0 (window.z = source Q/K slot).
kernel void delta_repair(constant AttentionShape &s [[buffer(0)]],
                         device float *state [[buffer(1)]], device const float *source [[buffer(2)]],
                         device const float *factors [[buffer(3)]], constant uint3 &window [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint keys = s.nk * s.dk, values = s.heads * s.dv, channels = 2 * keys + values;
    uint size = values * s.dk, keep = window.x, stride = delta_stride(s);
    if ((s.dk & 3u) == 0u) {
        uint size4 = size >> 2;
        if (i < size4) {
            uint row = (i << 2) / s.dk;
            uint head = row / s.dv;
            uint k_off = (head / (s.heads / s.nk)) * s.dk + ((i << 2) % s.dk);
            device float4 *state4 = reinterpret_cast<device float4 *>(state);
            device const float4 *source4 = reinterpret_cast<device const float4 *>(source);
            float4 v = window.y ? source4[i] : float4(0.0f);
            for (uint t = 0; t < keep; ++t) {
                device const float *k = factors + t * stride + channels;
                float dec = k[keys + head];
                float u = k[keys + s.heads + row];
                float4 kv = *reinterpret_cast<device const float4 *>(k + k_off);
                v.x = delta_next(dec, v.x, kv.x, u);
                v.y = delta_next(dec, v.y, kv.y, u);
                v.z = delta_next(dec, v.z, kv.z, u);
                v.w = delta_next(dec, v.w, kv.w, u);
            }
            state4[i] = v;
            return;
        }
        uint hi = i - size4;
        uint history = (s.conv - 1) * channels;
        if (hi >= history) return;
        uint index = hi + keep * channels;
        if (index < history) {
            if (!window.y) {
                state[size + hi] = 0.0f;
            } else {
                uint tap = index / channels;
                uint ch = index % channels;
                if (window.z && ch < 2 * keys) {
                    state[size + hi] = source[size + history + tap * (2 * keys) + ch];
                } else {
                    state[size + hi] = source[size + index];
                }
            }
        } else {
            state[size + hi] = factors[((index - history) / channels) * stride + index % channels];
        }
        return;
    }
    if (i >= size) {
        uint index = i - size + keep * channels;
        uint history = (s.conv - 1) * channels;
        if (index < history) {
            if (!window.y) {
                state[i] = 0.0f;
            } else {
                uint tap = index / channels;
                uint ch = index % channels;
                if (window.z && ch < 2 * keys) {
                    state[i] = source[size + history + tap * (2 * keys) + ch];
                } else {
                    state[i] = source[size + index];
                }
            }
        } else {
            state[i] = factors[((index - history) / channels) * stride + index % channels];
        }
        return;
    }
    uint row = i / s.dk, head = row / s.dv;
    uint key = (head / (s.heads / s.nk)) * s.dk + i % s.dk;
    float v = window.y ? source[i] : 0.0f;
    for (uint t = 0; t < keep; ++t) {
        device const float *k = factors + t * stride + channels;
        v = delta_next(k[keys + head], v, k[key], k[keys + s.heads + row]);
    }
    state[i] = v;
}

kernel void delta_gate(constant AttentionShape &s [[buffer(0)]],
                       device const float *weights [[buffer(2)]],
                       device const float *qkv [[buffer(3)]], device const float *z [[buffer(4)]],
                       device float *out [[buffer(7)]],
                       constant AttentionWindow &window [[buffer(10)]],
                       device atomic_uint *invalid [[buffer(11)]],
                       uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    qkv += pos.y * (2 * s.nk * s.dk + s.heads * s.dv);
    z += pos.y * s.heads * s.dv;
    out += pos.y * s.heads * s.dv;
    device const float *v = qkv + 2 * s.nk * s.dk + h * s.dv;
    device const float *norm = weights + (2 * s.nk * s.dk + s.heads * s.dv) * s.conv + 2 * s.heads;
    float sum = 0;
    for (uint i = lane; i < s.dv; i += 32) sum += v[i] * v[i];
    float scale = rsqrt(simd_sum(sum) / float(s.dv) + s.eps);
    for (uint i = lane; i < s.dv; i += 32) {
        uint j = h * s.dv + i;
        if (!isfinite(z[j])) attention_error(invalid, window.first + pos.y);
        float g = logistic(z[j]);
        out[j] = v[i] * (scale * norm[i]) * (s.gate ? g : z[j] * g);
    }
}

// Fused DeltaConv + DeltaPrepare for conv == 4, dk == 128, dv == 128.
// Grid = (2 * nk + heads) threadgroups of 128 threads (1 channel per thread).
// Q/K groups convolve in registers, then L2-normalize in SRAM using exact 32-lane order.
// V groups convolve directly; the first V group also computes per-head decay/beta.
// Eliminates 30 full-GPU barriers and Q/K DRAM round-trips per pass.
kernel void delta_conv_prepare(constant AttentionShape &s [[buffer(0)]],
                               device float *state [[buffer(1)]],
                               device const float *source [[buffer(12)]],
                               device float *factors [[buffer(13)]],
                               device const float *weights [[buffer(2)]],
                               device float *qkv [[buffer(3)]],
                               device float *b [[buffer(5)]],
                               device float *a [[buffer(6)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               device atomic_uint *invalid [[buffer(11)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_v[128];
    threadgroup float tg_scale;
    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint i = g * 128 + tid;
    uint stride = delta_stride(s);
    if (window.record) {
        for (uint t = 0; t < window.span; ++t) {
            factors[t * stride + i] = qkv[t * channels + i];
        }
    }
    bool is_qk = g < 2 * s.nk;
    uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
    uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
    uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
    device float *history = state + w_off;
    device const float *previous = (window.separate ? source : state) + r_off;
    device const float *cw = weights + i * 4;
    float taps[4];
    taps[0] = previous[0];
    taps[1] = previous[r_stride];
    taps[2] = previous[2 * r_stride];

    for (uint t = 0; t < window.span; ++t) {
        float x = qkv[t * channels + i];
        taps[3] = x;
        if (!isfinite(x)) attention_error(invalid, window.first + t);
        float sum = taps[0] * cw[0] + taps[1] * cw[1] + taps[2] * cw[2] + taps[3] * cw[3];
        taps[0] = taps[1];
        taps[1] = taps[2];
        taps[2] = taps[3];
        float act = sum * logistic(sum);
        if (is_qk) {
            tg_v[tid] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float ss = 0.0f;
                for (uint j = 0; j < 4; ++j) {
                    float v = tg_v[j * 32 + lane];
                    ss += v * v;
                }
                float sc = (g < s.nk ? rsqrt(128.0f) : 1.0f) * rsqrt(simd_sum(ss) + 1e-6f);
                if (lane == 0) tg_scale = sc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float norm_v = act * tg_scale;
            qkv[t * channels + i] = norm_v;
            if (window.record && g >= s.nk) {
                factors[t * stride + channels + (g - s.nk) * 128 + tid] = norm_v;
            }
        } else {
            qkv[t * channels + i] = act;
        }
    }
    history[0] = taps[0];
    history[w_stride] = taps[1];
    history[2 * w_stride] = taps[2];

    // Compute per-head decay a and beta b in the first V group (1 thread per head).
    if (g == 2 * s.nk && tid < s.heads) {
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[tid];
        float a_log = exp(dt[s.heads + tid]);
        for (uint t = 0; t < window.span; ++t) {
            uint hi = t * s.heads + tid;
            float av = a[hi], bv = b[hi];
            if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
            float tv = av + dt_bias;
            float ex = exp(-abs(tv)), u = 1.0f + ex;
            float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
            float dec = exp(-a_log * softplus);
            a[hi] = dec;
            if (window.record) factors[t * stride + channels + s.nk * 128 + tid] = dec;
            b[hi] = logistic(bv);
        }
    }
}

// Fused DeltaUpdate + DeltaGate for dk == 128, dv == 128, heads % 2 == 0, span <= 16.
// Coalesced float4 state/Q/K/V loads & stores (4x fewer memory transactions;
// Q/K hoisted once per token instead of reloaded per row) -> 8 KB SRAM ->
// parallel float4 RMSNorm + z-gate without a full-GPU barrier or qkv round-trip.
kernel void delta_update_gate(constant AttentionShape &s [[buffer(0)]],
                              device float *state [[buffer(1)]],
                              device const float *source [[buffer(12)]],
                              device float *factors [[buffer(13)]],
                              device const float *weights [[buffer(2)]],
                              device float *qkv [[buffer(3)]],
                              device const float *z [[buffer(4)]],
                              device const float *beta [[buffer(5)]],
                              device const float *decay [[buffer(6)]],
                              device float *out [[buffer(7)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              device atomic_uint *invalid [[buffer(11)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_v[16 * 128];
    device const float *previous = window.separate ? source : state;
    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint kv_h = h / (s.heads / s.nk);
    uint stride = delta_stride(s);

    uint passes = 32 / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = prev4[r * 32 + lane];
        device const float *qkv_t = qkv;
        for (uint t = 0; t < window.span; ++t) {
            float4 qv = reinterpret_cast<device const float4 *>(qkv_t + kv_h * 128)[lane];
            float4 kv = reinterpret_cast<device const float4 *>(qkv_t + (s.nk + kv_h) * 128)[lane];
            float4 vals = *reinterpret_cast<device const float4 *>(qkv_t + 2 * s.nk * 128 + row);
            uint head = t * s.heads + h;
            float dec = decay[head];
            float bet = beta[head];
            float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
            float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
            float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
            float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
            if (window.record && lane == 0) {
                uint first = (t + 1) * stride - s.heads * 128 + row;
                factors[first + 0] = delta0;
                factors[first + 1] = delta1;
                factors[first + 2] = delta2;
                factors[first + 3] = delta3;
            }
            local[0] = dec * local[0] + kv * delta0;
            local[1] = dec * local[1] + kv * delta1;
            local[2] = dec * local[2] + kv * delta2;
            local[3] = dec * local[3] + kv * delta3;
            float y0 = simd_sum(dot(local[0], qv));
            float y1 = simd_sum(dot(local[1], qv));
            float y2 = simd_sum(dot(local[2], qv));
            float y3 = simd_sum(dot(local[3], qv));
            if (lane == 0) {
                tg_v[t * 128 + local_row + 0] = y0;
                tg_v[t * 128 + local_row + 1] = y1;
                tg_v[t * 128 + local_row + 2] = y2;
                tg_v[t * 128 + local_row + 3] = y3;
            }
            qkv_t += channels;
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) memory4[r * 32 + lane] = local[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel across tokens: SIMD group sg handles token t = sg (for sg < window.span).
    if (sg < window.span) {
        uint t = sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * s.conv + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + h * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Fully fused single-kernel DeltaNet (Conv + Prepare + State Update + RMSNorm + Z-Gate)
// for conv == 4, dk == 128, dv == 128, heads == 2 * nk, span <= 8.
// 1 threadgroup (1024 threads = 32 SIMDs) per KV head processes Q[kv_h], K[kv_h],
// V[2*kv_h], V[2*kv_h+1], and both value heads' recurrent states completely in SRAM:
// race-free for in-place and separate states, exact factor logging, eliminates 30
// full-GPU barriers and staging round-trips per pass.
kernel void delta_all_pair(constant AttentionShape &s [[buffer(0)]],
                           device float *state [[buffer(1)]],
                           device const float *source [[buffer(12)]],
                           device float *factors [[buffer(13)]],
                           device const float *weights [[buffer(2)]],
                           device const float *qkv [[buffer(3)]],
                           device const float *z [[buffer(4)]],
                           device const float *b [[buffer(5)]],
                           device const float *a [[buffer(6)]],
                           device float *out [[buffer(7)]],
                           device const uint *stop [[buffer(9)]],
                           constant AttentionWindow &window [[buffer(10)]],
                           device atomic_uint *invalid [[buffer(11)]],
                           uint kv_h [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[8 * 128];
    threadgroup float tg_k[8 * 128];
    threadgroup float tg_v0[8 * 128];
    threadgroup float tg_v1[8 * 128];
    threadgroup float tg_dec[16];
    threadgroup float tg_bet[16];

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint h0 = kv_h * 2;
    uint h1 = h0 + 1;
    device const float *previous = window.separate ? source : state;

    // Phase 1: 512 threads convolve Q[kv_h], K[kv_h], V[h0], V[h1] across all span tokens
    // and update their conv history rings; 2*span threads compute decay/beta for h0, h1.
    if (tid < 512) {
        uint kind = tid >> 7; // 0=Q, 1=K, 2=V0, 3=V1
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
               : (kind == 2) ? (2 * s.nk * 128 + h0 * 128 + ch)
                             : (2 * s.nk * 128 + h1 * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
        device float *history = state + w_off;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float taps[4];
        taps[0] = prev_h[0];
        taps[1] = prev_h[r_stride];
        taps[2] = prev_h[2 * r_stride];
        threadgroup float *dst = (kind == 0) ? tg_q
                               : (kind == 1) ? tg_k
                               : (kind == 2) ? tg_v0 : tg_v1;
        for (uint t = 0; t < window.span; ++t) {
            float x = qkv[t * channels + i];
            if (window.record) factors[t * stride + i] = x;
            taps[3] = x;
            if (!isfinite(x)) attention_error(invalid, window.first + t);
            float sum = taps[0] * cw[0] + taps[1] * cw[1] + taps[2] * cw[2] + taps[3] * cw[3];
            taps[0] = taps[1];
            taps[1] = taps[2];
            taps[2] = taps[3];
            dst[t * 128 + ch] = sum * logistic(sum);
        }
        history[0] = taps[0];
        history[w_stride] = taps[1];
        history[2 * w_stride] = taps[2];
    } else if (tid < 512 + 2 * window.span) {
        uint idx = tid - 512;
        uint which = idx / window.span;
        uint t = idx % window.span;
        uint hh = h0 + which;
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[hh];
        float a_log = exp(dt[s.heads + hh]);
        uint hi = t * s.heads + hh;
        float av = a[hi], bv = b[hi];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[t * stride + channels + s.nk * 128 + hh] = dec;
        tg_dec[which * 8 + t] = dec;
        tg_bet[which * 8 + t] = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: L2-normalize Q (SIMDs 0..span-1) and K (SIMDs 8..8+span-1) in parallel
    // using the exact 32-lane order of delta_conv_prepare.
    if (sg < window.span) {
        uint t = sg;
        threadgroup float *qt = tg_q + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = qt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) qt[j * 32 + lane] *= sc;
    } else if (sg >= 8 && sg < 8 + window.span) {
        uint t = sg - 8;
        threadgroup float *kt = tg_k + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = kt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        uint fbase = t * stride + channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = kt[j * 32 + lane] * sc;
            kt[j * 32 + lane] = kv;
            if (window.record) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Recurrent state update — SIMDs 0..15 update h0, SIMDs 16..31 update h1
    // (2 passes x 4 rows = 8 rows per SIMD = 128 rows per head).
    uint which = sg >> 4;
    uint local_sg = sg & 15u;
    uint hh = h0 + which;
    threadgroup float *tg_v = which ? tg_v1 : tg_v0;
    threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
    for (uint pass = 0; pass < 2; ++pass) {
        uint local_row = (local_sg * 2 + pass) * 4;
        uint row = hh * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = prev4[r * 32 + lane];
        for (uint t = 0; t < window.span; ++t) {
            float4 qv = q4[t * 32 + lane];
            float4 kv = k4[t * 32 + lane];
            float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128 + local_row);
            float dec = tg_dec[which * 8 + t];
            float bet = tg_bet[which * 8 + t];
            float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
            float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
            float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
            float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
            if (window.record && lane == 0) {
                uint first = (t + 1) * stride - s.heads * 128 + row;
                factors[first + 0] = delta0;
                factors[first + 1] = delta1;
                factors[first + 2] = delta2;
                factors[first + 3] = delta3;
            }
            local[0] = dec * local[0] + kv * delta0;
            local[1] = dec * local[1] + kv * delta1;
            local[2] = dec * local[2] + kv * delta2;
            local[3] = dec * local[3] + kv * delta3;
            float y0 = simd_sum(dot(local[0], qv));
            float y1 = simd_sum(dot(local[1], qv));
            float y2 = simd_sum(dot(local[2], qv));
            float y3 = simd_sum(dot(local[3], qv));
            if (lane == 0) {
                tg_v[t * 128 + local_row + 0] = y0;
                tg_v[t * 128 + local_row + 1] = y1;
                tg_v[t * 128 + local_row + 2] = y2;
                tg_v[t * 128 + local_row + 3] = y3;
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) memory4[r * 32 + lane] = local[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: RMSNorm + z-gate — SIMDs 0..span-1 finish h0, SIMDs 16..16+span-1 finish h1.
    if (local_sg < window.span) {
        uint t = local_sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + hh * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + hh * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Generalized single-kernel DeltaNet across all value heads (1 TG = 512 threads = 16 SIMDs
// per value head, supporting any heads % nk == 0). Used when source != state (verification)
// so read-only Q/K history is race-free while doubling active GPU cores (e.g. 16 -> 32 on M5 Max).
kernel void delta_all_head(constant AttentionShape &s [[buffer(0)]],
                           device float *state [[buffer(1)]],
                           device const float *source [[buffer(12)]],
                           device float *factors [[buffer(13)]],
                           device const float *weights [[buffer(2)]],
                           device const float *qkv [[buffer(3)]],
                           device const float *z [[buffer(4)]],
                           device const float *b [[buffer(5)]],
                           device const float *a [[buffer(6)]],
                           device float *out [[buffer(7)]],
                           device const uint *stop [[buffer(9)]],
                           constant AttentionWindow &window [[buffer(10)]],
                           device atomic_uint *invalid [[buffer(11)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[8 * 128];
    threadgroup float tg_k[8 * 128];
    threadgroup float tg_v[8 * 128];
    threadgroup float tg_dec[8];
    threadgroup float tg_bet[8];

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    bool is_leader = (h % ratio) == 0;
    device const float *previous = window.separate ? source : state;

    if (tid < 384) {
        uint kind = tid >> 7; // 0=Q, 1=K, 2=V[h]
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
                             : (2 * s.nk * 128 + h * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
        device float *history = state + w_off;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float taps[4];
        taps[0] = prev_h[0];
        taps[1] = prev_h[r_stride];
        taps[2] = prev_h[2 * r_stride];
        threadgroup float *dst = (kind == 0) ? tg_q : (kind == 1) ? tg_k : tg_v;
        bool write_hist = (kind == 2) || is_leader;
        for (uint t = 0; t < window.span; ++t) {
            float x = qkv[t * channels + i];
            if (window.record && write_hist) factors[t * stride + i] = x;
            taps[3] = x;
            if (!isfinite(x)) attention_error(invalid, window.first + t);
            float sum = taps[0] * cw[0] + taps[1] * cw[1] + taps[2] * cw[2] + taps[3] * cw[3];
            taps[0] = taps[1];
            taps[1] = taps[2];
            taps[2] = taps[3];
            dst[t * 128 + ch] = sum * logistic(sum);
        }
        if (write_hist) {
            history[0] = taps[0];
            history[w_stride] = taps[1];
            history[2 * w_stride] = taps[2];
        }
    } else if (tid < 384 + window.span) {
        uint t = tid - 384;
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[h];
        float a_log = exp(dt[s.heads + h]);
        uint hi = t * s.heads + h;
        float av = a[hi], bv = b[hi];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[t * stride + channels + s.nk * 128 + h] = dec;
        tg_dec[t] = dec;
        tg_bet[t] = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < window.span) {
        uint t = sg;
        threadgroup float *qt = tg_q + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = qt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) qt[j * 32 + lane] *= sc;
    } else if (sg >= 8 && sg < 8 + window.span) {
        uint t = sg - 8;
        threadgroup float *kt = tg_k + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = kt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        uint fbase = t * stride + channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = kt[j * 32 + lane] * sc;
            kt[j * 32 + lane] = kv;
            if (window.record && is_leader) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
    uint passes = 32u / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = prev4[r * 32 + lane];
        for (uint t = 0; t < window.span; ++t) {
            float4 qv = q4[t * 32 + lane];
            float4 kv = k4[t * 32 + lane];
            float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128 + local_row);
            float dec = tg_dec[t];
            float bet = tg_bet[t];
            float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
            float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
            float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
            float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
            if (window.record && lane == 0) {
                uint first = (t + 1) * stride - s.heads * 128 + row;
                factors[first + 0] = delta0;
                factors[first + 1] = delta1;
                factors[first + 2] = delta2;
                factors[first + 3] = delta3;
            }
            local[0] = dec * local[0] + kv * delta0;
            local[1] = dec * local[1] + kv * delta1;
            local[2] = dec * local[2] + kv * delta2;
            local[3] = dec * local[3] + kv * delta3;
            float y0 = simd_sum(dot(local[0], qv));
            float y1 = simd_sum(dot(local[1], qv));
            float y2 = simd_sum(dot(local[2], qv));
            float y3 = simd_sum(dot(local[3], qv));
            if (lane == 0) {
                tg_v[t * 128 + local_row + 0] = y0;
                tg_v[t * 128 + local_row + 1] = y1;
                tg_v[t * 128 + local_row + 2] = y2;
                tg_v[t * 128 + local_row + 3] = y3;
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) memory4[r * 32 + lane] = local[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < window.span) {
        uint t = sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + h * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Low-SRAM (1.5 KB vs 12 KB) single-token specialization of delta_all_head for
// conv == 4, dk == 128, dv == 128, span == 1 across all value heads (1 TG = 512
// threads per value head, race-free in-place via 2-slot Q/K conv ping-pong).
kernel void delta_all_head_1(constant AttentionShape &s [[buffer(0)]],
                             device float *state [[buffer(1)]],
                             device const float *source [[buffer(12)]],
                             device float *factors [[buffer(13)]],
                             device const float *weights [[buffer(2)]],
                             device const float *qkv [[buffer(3)]],
                             device const float *z [[buffer(4)]],
                             device const float *b [[buffer(5)]],
                             device const float *a [[buffer(6)]],
                             device float *out [[buffer(7)]],
                             device const uint *stop [[buffer(9)]],
                             constant AttentionWindow &window [[buffer(10)]],
                             device atomic_uint *invalid [[buffer(11)]],
                             uint h [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_dec;
    threadgroup float tg_bet;

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    bool is_leader = (h % ratio) == 0;
    device const float *previous = window.separate ? source : state;

    if (tid < 384) {
        uint kind = tid >> 7;
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
                             : (2 * s.nk * 128 + h * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
        device float *history = state + w_off;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float t0 = prev_h[0], t1 = prev_h[r_stride], t2 = prev_h[2 * r_stride];
        float x = qkv[i];
        bool write_hist = (kind == 2) || is_leader;
        if (window.record && write_hist) factors[i] = x;
        if (!isfinite(x)) attention_error(invalid, window.first);
        float sum = t0 * cw[0] + t1 * cw[1] + t2 * cw[2] + x * cw[3];
        threadgroup float *dst = (kind == 0) ? tg_q : (kind == 1) ? tg_k : tg_v;
        dst[ch] = sum * logistic(sum);
        if (write_hist) {
            history[0] = t1;
            history[w_stride] = t2;
            history[2 * w_stride] = x;
        }
    } else if (tid == 384) {
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[h];
        float a_log = exp(dt[s.heads + h]);
        float av = a[h], bv = b[h];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[channels + s.nk * 128 + h] = dec;
        tg_dec = dec;
        tg_bet = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = tg_q[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) tg_q[j * 32 + lane] *= sc;
    } else if (sg == 1) {
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = tg_k[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        uint fbase = channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = tg_k[j * 32 + lane] * sc;
            tg_k[j * 32 + lane] = kv;
            if (window.record && is_leader) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = reinterpret_cast<threadgroup const float4 *>(tg_q)[lane];
    float4 kv = reinterpret_cast<threadgroup const float4 *>(tg_k)[lane];
    float dec = tg_dec, bet = tg_bet;
    uint passes = 32u / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local0 = prev4[lane];
        float4 local1 = prev4[32 + lane];
        float4 local2 = prev4[64 + lane];
        float4 local3 = prev4[96 + lane];
        float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + local_row);
        float delta0 = (vals.x - dec * simd_sum(dot(local0, kv))) * bet;
        float delta1 = (vals.y - dec * simd_sum(dot(local1, kv))) * bet;
        float delta2 = (vals.z - dec * simd_sum(dot(local2, kv))) * bet;
        float delta3 = (vals.w - dec * simd_sum(dot(local3, kv))) * bet;
        if (window.record && lane == 0) {
            uint first = stride - s.heads * 128 + row;
            factors[first + 0] = delta0;
            factors[first + 1] = delta1;
            factors[first + 2] = delta2;
            factors[first + 3] = delta3;
        }
        local0 = dec * local0 + kv * delta0;
        local1 = dec * local1 + kv * delta1;
        local2 = dec * local2 + kv * delta2;
        local3 = dec * local3 + kv * delta3;
        memory4[lane] = local0;
        memory4[32 + lane] = local1;
        memory4[64 + lane] = local2;
        memory4[96 + lane] = local3;
        float y0 = simd_sum(dot(local0, qv));
        float y1 = simd_sum(dot(local1, qv));
        float y2 = simd_sum(dot(local2, qv));
        float y3 = simd_sum(dot(local3, qv));
        if (lane == 0) {
            tg_v[local_row + 0] = y0;
            tg_v[local_row + 1] = y1;
            tg_v[local_row + 2] = y2;
            tg_v[local_row + 3] = y3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + h * 128);
        float4 vv = reinterpret_cast<threadgroup const float4 *>(tg_v)[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Q is packed [head, query | gate]. KV is stored as [position, K | V] (FP32 if s.gate != 2, FP16 if s.gate == 2).
kernel void gqa_prepare(constant AttentionShape &s [[buffer(0)]], device float *kv [[buffer(1)]],
                        device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                        device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                        device const uint *stop [[buffer(9)]],
                        constant AttentionWindow &window [[buffer(10)]],
                        device atomic_uint *invalid [[buffer(11)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    bool kv_fp16 = (s.gate == 2u);
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = query ? q + start : kv + kv_off;
    device half *dst_h = reinterpret_cast<device half *>(kv) + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first + pos.y);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    float rope_time = float(int(time) + s.rope_delta);
    // Each lane reads both members of a rotary pair before overwriting either.
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i+pairs] * (scale * (w[i+pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (!query && kv_fp16) {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        } else {
            dst[i] = r0;
            dst[i+pairs] = r1;
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (!query && kv_fp16) dst_h[i] = half(rv);
        else dst[i] = rv;
    }
    if (!query) {
        if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) dst[width+i] = v[start+i];
        }
    }
}

kernel void gqa_prepare_mrope(constant AttentionShape &s [[buffer(0)]], device float *kv [[buffer(1)]],
                              device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                              device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              device atomic_uint *invalid [[buffer(11)]],
                              device const uint *mrope_pos [[buffer(12)]],
                              constant MropeParams &mp [[buffer(13)]],
                              uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    bool kv_fp16 = (s.gate == 2u);
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = query ? q + start : kv + kv_off;
    device half *dst_h = reinterpret_cast<device half *>(kv) + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first + pos.y);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    device const uint *mp3 = mrope_pos + ulong(pos.y) * 3u;
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i+pairs] * (scale * (w[i+pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (!query && kv_fp16) {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        } else {
            dst[i] = r0;
            dst[i+pairs] = r1;
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (!query && kv_fp16) dst_h[i] = half(rv);
        else dst[i] = rv;
    }
    if (!query) {
        if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) dst[width+i] = v[start+i];
        }
    }
}

kernel void gqa_scores(constant AttentionShape &s [[buffer(0)]], device const float *kv [[buffer(1)]],
                       device const float *q [[buffer(3)]], device float *scores [[buffer(8)]],
                       device const uint *stop [[buffer(9)]],
                       uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint length = s.pos + pos.y + 1, row = pos.x;
    if (row >= s.heads * length) return;
    q += pos.y * 2 * s.heads * s.dk;
    scores += pos.y * s.heads * length;
    uint h = row / length, time = row % length;
    uint base = (2 * time * s.nk + h / (s.heads / s.nk)) * s.dk;
    float sum = 0;
    if (s.gate == 2u) {
        device const half *kvh = reinterpret_cast<device const half *>(kv);
        for (uint i = lane; i < s.dk; i += 32) sum += q[2 * h * s.dk + i] * float(kvh[base + i]);
    } else {
        for (uint i = lane; i < s.dk; i += 32) sum += q[2 * h * s.dk + i] * kv[base + i];
    }
    float score = simd_sum(sum) * rsqrt(float(s.dk));
    if (lane == 0) scores[row] = score;
}

kernel void gqa_softmax(constant AttentionShape &s [[buffer(0)]], device float *scores [[buffer(8)]],
                        device const uint *stop [[buffer(9)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint length = s.pos + pos.y + 1;
    device float *p = scores + (pos.y * s.heads + pos.x) * length;
    float m = -INFINITY;
    for (uint t = lane; t < length; t += 32) m = max(m, p[t]);
    m = simd_max(m);
    float sum = 0;
    for (uint t = lane; t < length; t += 32) {
        float a = exp(p[t] - m);
        p[t] = a;
        sum += a;
    }
    sum = simd_sum(sum);
    for (uint t = lane; t < length; t += 32) p[t] /= sum;
}

kernel void gqa_mix(constant AttentionShape &s [[buffer(0)]], device const float *kv [[buffer(1)]],
                    device const float *q [[buffer(3)]], device float *out [[buffer(7)]],
                    device const float *scores [[buffer(8)]], device const uint *stop [[buffer(9)]],
                    uint2 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint row = pos.x, length = s.pos + pos.y + 1;
    if (row >= s.heads * s.dk) return;
    scores += pos.y * s.heads * length;
    q += pos.y * 2 * s.heads * s.dk;
    out += pos.y * s.heads * s.dk;
    uint h = row / s.dk;
    uint base = (s.nk + h / (s.heads / s.nk)) * s.dk + row % s.dk;
    float y = 0;
    if (s.gate == 2u) {
        device const half *kvh = reinterpret_cast<device const half *>(kv);
        for (uint t = 0; t < length; ++t) y += scores[h * length + t] * float(kvh[2 * t * s.nk * s.dk + base]);
    } else {
        for (uint t = 0; t < length; ++t) y += scores[h * length + t] * kv[2 * t * s.nk * s.dk + base];
    }
    out[row] = y * logistic(q[(2 * h + 1) * s.dk + row % s.dk]);
}

// Fused exact 2-pass GQA (scores + softmax + mix + sigmoid gate) in threadgroup
// SRAM for dk <= 256. Template MaxLen lets lengths <= 512 use 3 KB SRAM (3x occupancy)
// while unrolling the V-mix loop 4x for DRAM MLP with bit-identical reduction order.
template <uint MaxLen>
inline void gqa_fused_impl(constant AttentionShape &s, device const float *kv,
                           device const float *q, device float *out,
                           threadgroup float *tg_scores, threadgroup float *tg_q,
                           uint2 group, uint tid, uint lane, uint sg) {
    uint h = group.x;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    bool kv_fp16 = (s.gate == 2u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    q += tok * 2 * s.heads * s.dk;
    out += tok * s.heads * s.dk;
    if (tid < s.dk) tg_q[tid] = q[2 * h * s.dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h / (s.heads / s.nk);
    float inv_sqrt_dk = rsqrt(float(s.dk));
    for (uint time = sg; time < length; time += 8) {
        uint base = (2 * time * s.nk + kv_h) * s.dk;
        float sum = 0.0f;
        if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * float(kvh[base + i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * kv[base + i];
        }
        float score = simd_sum(sum) * inv_sqrt_dk;
        if (lane == 0) tg_scores[time] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m = -INFINITY;
        for (uint t = lane; t < length; t += 32) m = max(m, tg_scores[t]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint t = lane; t < length; t += 32) {
            float a = exp(tg_scores[t] - m);
            tg_scores[t] = a;
            sum += a;
        }
        sum = simd_sum(sum);
        for (uint t = lane; t < length; t += 32) tg_scores[t] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < s.dk) {
        uint v_base = (s.nk + kv_h) * s.dk + tid;
        uint kv_stride = 2 * s.nk * s.dk;
        float y = 0.0f;
        uint t = 0;
        if (kv_fp16) {
            for (; t + 3 < length; t += 4) {
                float v0 = float(kvh[(t + 0) * kv_stride + v_base]);
                float v1 = float(kvh[(t + 1) * kv_stride + v_base]);
                float v2 = float(kvh[(t + 2) * kv_stride + v_base]);
                float v3 = float(kvh[(t + 3) * kv_stride + v_base]);
                y += tg_scores[t + 0] * v0;
                y += tg_scores[t + 1] * v1;
                y += tg_scores[t + 2] * v2;
                y += tg_scores[t + 3] * v3;
            }
            for (; t < length; ++t) y += tg_scores[t] * float(kvh[t * kv_stride + v_base]);
        } else {
            for (; t + 3 < length; t += 4) {
                float v0 = kv[(t + 0) * kv_stride + v_base];
                float v1 = kv[(t + 1) * kv_stride + v_base];
                float v2 = kv[(t + 2) * kv_stride + v_base];
                float v3 = kv[(t + 3) * kv_stride + v_base];
                y += tg_scores[t + 0] * v0;
                y += tg_scores[t + 1] * v1;
                y += tg_scores[t + 2] * v2;
                y += tg_scores[t + 3] * v3;
            }
            for (; t < length; ++t) y += tg_scores[t] * kv[t * kv_stride + v_base];
        }
        out[h * s.dk + tid] = y * logistic(q[(2 * h + 1) * s.dk + tid]);
    }
}

kernel void gqa_fused(constant AttentionShape &s [[buffer(0)]],
                      device const float *kv [[buffer(1)]],
                      device const float *q [[buffer(3)]],
                      device float *out [[buffer(7)]],
                      device const uint *stop [[buffer(9)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_scores[2048];
    threadgroup float tg_q[256];
    gqa_fused_impl<2048>(s, kv, q, out, tg_scores, tg_q, group, tid, lane, sg);
}

// Tiled online-softmax FlashAttention GQA for arbitrary sequence lengths (> 2048)
// with O(1) SRAM (2 KB) and zero scores staging memory.
kernel void gqa_flash(constant AttentionShape &s [[buffer(0)]],
                      device const float *kv [[buffer(1)]],
                      device const float *q [[buffer(3)]],
                      device float *out [[buffer(7)]],
                      device const uint *stop [[buffer(9)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[256];
    threadgroup float tg_scores[256];
    threadgroup float tg_m_new, tg_alpha, tg_tile_sum;

    uint h = group.x;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    bool kv_fp16 = (s.gate == 2u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    q += tok * 2 * s.heads * s.dk;
    out += tok * s.heads * s.dk;
    if (tid < s.dk) tg_q[tid] = q[2 * h * s.dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h / (s.heads / s.nk);
    ulong kv_stride = (ulong)2 * s.nk * s.dk;
    ulong k_base = (ulong)kv_h * s.dk;
    ulong v_base = (ulong)(s.nk + kv_h) * s.dk + tid;
    float inv_sqrt_dk = rsqrt(float(s.dk));

    float acc = 0.0f;
    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    // Muse (gate 3) stores FP32 KV in a ring. Split tiles at the physical
    // wrap boundary while keeping the same causal softmax accumulator.
    uint first = s.gate == 3u && length > s.conv ? length - s.conv : 0u;
    for (uint t = first; t < length;) {
        uint tile_start = s.gate == 3u ? t % s.dv : t;
        uint tile_len = min(256u, length - t);
        if (s.gate == 3u) tile_len = min(tile_len, s.dv - tile_start);
        t += tile_len;
        for (uint j = sg; j < tile_len; j += 8) {
            ulong base = (ulong)(tile_start + j) * kv_stride + k_base;
            float sum = 0.0f;
            if (kv_fp16) {
                for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * float(kvh[base + i]);
            } else {
                for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * kv[base + i];
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[j] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < tile_len; j += 32) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < tile_len; j += 32) {
                float p = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = p;
                tsum += p;
            }
            tsum = simd_sum(tsum);
            if (lane == 0) {
                tg_m_new = m_new;
                tg_alpha = alpha;
                tg_tile_sum = tsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tile_sum;
        if (tid < s.dk) {
            float y = acc * alpha;
            uint j = 0;
            if (kv_fp16) {
                for (; j + 3 < tile_len; j += 4) {
                    float v0 = float(kvh[(ulong)(tile_start + j + 0) * kv_stride + v_base]);
                    float v1 = float(kvh[(ulong)(tile_start + j + 1) * kv_stride + v_base]);
                    float v2 = float(kvh[(ulong)(tile_start + j + 2) * kv_stride + v_base]);
                    float v3 = float(kvh[(ulong)(tile_start + j + 3) * kv_stride + v_base]);
                    y += tg_scores[j + 0] * v0;
                    y += tg_scores[j + 1] * v1;
                    y += tg_scores[j + 2] * v2;
                    y += tg_scores[j + 3] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * float(kvh[(ulong)(tile_start + j) * kv_stride + v_base]);
                }
            } else {
                for (; j + 3 < tile_len; j += 4) {
                    float v0 = kv[(ulong)(tile_start + j + 0) * kv_stride + v_base];
                    float v1 = kv[(ulong)(tile_start + j + 1) * kv_stride + v_base];
                    float v2 = kv[(ulong)(tile_start + j + 2) * kv_stride + v_base];
                    float v3 = kv[(ulong)(tile_start + j + 3) * kv_stride + v_base];
                    y += tg_scores[j + 0] * v0;
                    y += tg_scores[j + 1] * v1;
                    y += tg_scores[j + 2] * v2;
                    y += tg_scores[j + 3] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * kv[(ulong)(tile_start + j) * kv_stride + v_base];
                }
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < s.dk) {
        out[h * s.dk + tid] = (acc / l_sum) * logistic(q[(2 * h + 1) * s.dk + tid]);
    }
}

// Compile-time-unrolled Zero-Barrier Multi-Token KV-Shared Split-K FlashDecoding (> 2048).
// Dedicated FP16 KV (`gqa_flash_split_h*`, half4 Q + half4 KV -> zero stack spills even at N=4!)
// and FP32 KV (`gqa_flash_split*`, exact FP32 Q + FP32 KV) templates keep register pressure
// strictly minimal with ZERO threadgroup memory and ZERO threadgroup barriers.
template <uint N>
inline void gqa_flash_split_h_impl(constant AttentionShape &s,
                                   device const float *kv,
                                   device const float *q,
                                   device float *partials,
                                   device const uint *stop,
                                   constant AttentionWindow &window,
                                   uint3 group,
                                   uint lane,
                                   uint sg) {
    if (*stop) return;
    uint kv_h = group.x;
    uint sp = group.y;
    uint tok_base = group.z * N;
    uint ntok = min(N, window.span - tok_base);
    uint splits = window.qk_write;
    uint G = s.heads / s.nk;
    if (sg >= G) return;
    uint h = kv_h * G + sg;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    ulong p_stride = ulong(dk + 4u);

    uint max_len = s.pos + tok_base + ntok;
    uint t0 = (max_len * sp) / splits;
    uint t1 = (max_len * (sp + 1u)) / splits;

    if (t0 >= t1) {
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok) {
                    device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                    dst[dk] = -INFINITY;
                    dst[dk + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    ulong kv_stride4 = ulong(2u * s.nk * dk4);
    ulong k_base4 = ulong(kv_h * dk4);
    ulong v_base4 = ulong((s.nk + kv_h) * dk4);
    float inv_sqrt_dk = rsqrt(float(dk));
    uint t_full = min(t1, s.pos + tok_base);

    if (dk == 256u) {
        half4 qha[N], qhb[N];
        float4 acc_a[N], acc_b[N];
        float m[N], l[N];
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            uint tok_clamped = min(tok_base + bi, window.span - 1u);
            device const float4 *qp = reinterpret_cast<device const float4 *>(
                q + (ulong(tok_clamped) * 2u * s.heads + 2u * h) * 256u);
            qha[bi] = half4(qp[lane]);
            qhb[bi] = half4(qp[lane + 32u]);
            acc_a[bi] = float4(0.0f);
            acc_b[bi] = float4(0.0f);
            m[bi] = -INFINITY;
            l[bi] = 0.0f;
        }
        uint t = t0;
        if (N == 1u) {
            float4 qa0 = float4(qha[0]), qb0 = float4(qhb[0]);
            for (; t + 3u < t1; t += 4u) {
                ulong b0 = ulong(t + 0u) * kv_stride4 + k_base4;
                ulong b1 = ulong(t + 1u) * kv_stride4 + k_base4;
                ulong b2 = ulong(t + 2u) * kv_stride4 + k_base4;
                ulong b3 = ulong(t + 3u) * kv_stride4 + k_base4;
                float sc0 = simd_sum(dot(qa0, float4(kvh4[b0 + lane])) + dot(qb0, float4(kvh4[b0 + 32u + lane]))) * inv_sqrt_dk;
                float sc1 = simd_sum(dot(qa0, float4(kvh4[b1 + lane])) + dot(qb0, float4(kvh4[b1 + 32u + lane]))) * inv_sqrt_dk;
                float sc2 = simd_sum(dot(qa0, float4(kvh4[b2 + lane])) + dot(qb0, float4(kvh4[b2 + 32u + lane]))) * inv_sqrt_dk;
                float sc3 = simd_sum(dot(qa0, float4(kvh4[b3 + lane])) + dot(qb0, float4(kvh4[b3 + 32u + lane]))) * inv_sqrt_dk;
                float mt = max(max(sc0, sc1), max(sc2, sc3));
                float mn = max(m[0], mt);
                float alpha = (m[0] == -INFINITY) ? 0.0f : exp(m[0] - mn);
                float p0 = isfinite(mn) ? exp(sc0 - mn) : 0.0f;
                float p1 = isfinite(mn) ? exp(sc1 - mn) : 0.0f;
                float p2 = isfinite(mn) ? exp(sc2 - mn) : 0.0f;
                float p3 = isfinite(mn) ? exp(sc3 - mn) : 0.0f;
                m[0] = mn;
                l[0] = l[0] * alpha + (p0 + p1 + p2 + p3);
                ulong v0 = ulong(t + 0u) * kv_stride4 + v_base4;
                ulong v1 = ulong(t + 1u) * kv_stride4 + v_base4;
                ulong v2 = ulong(t + 2u) * kv_stride4 + v_base4;
                ulong v3 = ulong(t + 3u) * kv_stride4 + v_base4;
                acc_a[0] = fma(p3, float4(kvh4[v3 + lane]),       fma(p2, float4(kvh4[v2 + lane]),       fma(p1, float4(kvh4[v1 + lane]),       fma(p0, float4(kvh4[v0 + lane]),       acc_a[0] * alpha))));
                acc_b[0] = fma(p3, float4(kvh4[v3 + 32u + lane]), fma(p2, float4(kvh4[v2 + 32u + lane]), fma(p1, float4(kvh4[v1 + 32u + lane]), fma(p0, float4(kvh4[v0 + 32u + lane]), acc_b[0] * alpha))));
            }
        } else {
            for (; t + 1u < t_full; t += 2u) {
                ulong b0 = ulong(t + 0u) * kv_stride4 + k_base4;
                float4 ka0 = float4(kvh4[b0 + lane]), kb0 = float4(kvh4[b0 + 32u + lane]);
                float s0[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    s0[bi] = simd_sum(dot(float4(qha[bi]), ka0) + dot(float4(qhb[bi]), kb0)) * inv_sqrt_dk;
                }
                ulong b1 = ulong(t + 1u) * kv_stride4 + k_base4;
                float4 ka1 = float4(kvh4[b1 + lane]), kb1 = float4(kvh4[b1 + 32u + lane]);
                float p0[N], p1[N], al[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    float s1 = simd_sum(dot(float4(qha[bi]), ka1) + dot(float4(qhb[bi]), kb1)) * inv_sqrt_dk;
                    float mn = max(m[bi], max(s0[bi], s1));
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float w0 = isfinite(mn) ? exp(s0[bi] - mn) : 0.0f;
                    float w1 = isfinite(mn) ? exp(s1 - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + (w0 + w1);
                    al[bi] = alpha;
                    p0[bi] = w0;
                    p1[bi] = w1;
                }
                ulong v0 = ulong(t + 0u) * kv_stride4 + v_base4;
                float4 va0 = float4(kvh4[v0 + lane]), vb0 = float4(kvh4[v0 + 32u + lane]);
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p0[bi], va0, acc_a[bi] * al[bi]);
                    acc_b[bi] = fma(p0[bi], vb0, acc_b[bi] * al[bi]);
                }
                ulong v1 = ulong(t + 1u) * kv_stride4 + v_base4;
                float4 va1 = float4(kvh4[v1 + lane]), vb1 = float4(kvh4[v1 + 32u + lane]);
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p1[bi], va1, acc_a[bi]);
                    acc_b[bi] = fma(p1[bi], vb1, acc_b[bi]);
                }
            }
        }
        for (; t < t1; ++t) {
            ulong bk = ulong(t) * kv_stride4 + k_base4;
            float4 ka = float4(kvh4[bk + lane]), kb = float4(kvh4[bk + 32u + lane]);
            ulong bv = ulong(t) * kv_stride4 + v_base4;
            float4 va = float4(kvh4[bv + lane]), vb = float4(kvh4[bv + 32u + lane]);
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok && t <= s.pos + tok_base + bi) {
                    float sc = simd_sum(dot(float4(qha[bi]), ka) + dot(float4(qhb[bi]), kb)) * inv_sqrt_dk;
                    float mn = max(m[bi], sc);
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float p = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + p;
                    acc_a[bi] = fma(p, va, acc_a[bi] * alpha);
                    acc_b[bi] = fma(p, vb, acc_b[bi] * alpha);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok) {
                device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
                dst4[lane] = acc_a[bi];
                dst4[lane + 32u] = acc_b[bi];
                if (lane == 0) {
                    dst[256u] = m[bi];
                    dst[257u] = l[bi];
                }
            }
        }
        return;
    }

    // Generic FP16 KV path for any dk <= 256 with dk % 4 == 0 (e.g., dk = 128, 64, 4).
    ulong q_tok_stride4 = ulong(2u * s.heads * dk4);
    float4 acc_a[N], acc_b[N];
    float m[N], l[N];
    device const float4 *q_base4 = reinterpret_cast<device const float4 *>(
        q + (ulong(tok_base) * 2u * s.heads + 2u * h) * dk);
    bool has_a = lane < dk4;
    bool has_b = (lane + 32u) < dk4;
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        acc_a[bi] = float4(0.0f);
        acc_b[bi] = float4(0.0f);
        m[bi] = -INFINITY;
        l[bi] = 0.0f;
    }
    for (uint t = t0; t < t1; ++t) {
        ulong bk = ulong(t) * kv_stride4 + k_base4;
        float4 ka = has_a ? float4(kvh4[bk + lane]) : float4(0.0f);
        float4 kb = has_b ? float4(kvh4[bk + 32u + lane]) : float4(0.0f);
        ulong bv = ulong(t) * kv_stride4 + v_base4;
        float4 va = has_a ? float4(kvh4[bv + lane]) : float4(0.0f);
        float4 vb = has_b ? float4(kvh4[bv + 32u + lane]) : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok && t <= s.pos + tok_base + bi) {
                device const float4 *qb4 = q_base4 + ulong(bi) * q_tok_stride4;
                float4 q0 = has_a ? qb4[lane] : float4(0.0f);
                float4 q1 = has_b ? qb4[lane + 32u] : float4(0.0f);
                float sc = simd_sum(dot(q0, ka) + dot(q1, kb)) * inv_sqrt_dk;
                float mn = max(m[bi], sc);
                float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m[bi] = mn;
                l[bi] = l[bi] * alpha + pv;
                acc_a[bi] = fma(pv, va, acc_a[bi] * alpha);
                acc_b[bi] = fma(pv, vb, acc_b[bi] * alpha);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        if (bi < ntok) {
            device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
            device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
            if (has_a) dst4[lane] = acc_a[bi];
            if (has_b) dst4[lane + 32u] = acc_b[bi];
            if (lane == 0) {
                dst[dk] = m[bi];
                dst[dk + 1u] = l[bi];
            }
        }
    }
}

template <uint N>
inline void gqa_flash_split_impl(constant AttentionShape &s,
                                 device const float *kv,
                                 device const float *q,
                                 device float *partials,
                                 device const uint *stop,
                                 constant AttentionWindow &window,
                                 uint3 group,
                                 uint lane,
                                 uint sg) {
    if (*stop) return;
    uint kv_h = group.x;
    uint sp = group.y;
    uint tok_base = group.z * N;
    uint ntok = min(N, window.span - tok_base);
    uint splits = window.qk_write;
    uint G = s.heads / s.nk;
    if (sg >= G) return;
    uint h = kv_h * G + sg;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    ulong p_stride = ulong(dk + 4u);

    uint max_len = s.pos + tok_base + ntok;
    uint t0 = (max_len * sp) / splits;
    uint t1 = (max_len * (sp + 1u)) / splits;

    if (t0 >= t1) {
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok) {
                    device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                    dst[dk] = -INFINITY;
                    dst[dk + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
    ulong kv_stride4 = ulong(2u * s.nk * dk4);
    ulong k_base4 = ulong(kv_h * dk4);
    ulong v_base4 = ulong((s.nk + kv_h) * dk4);
    float inv_sqrt_dk = rsqrt(float(dk));
    uint t_full = min(t1, s.pos + tok_base);
    ulong q_tok_stride4 = ulong(2u * s.heads * dk4);

    if (dk == 256u) {
        float4 qa[N], qb[N];
        float4 acc_a[N], acc_b[N];
        float m[N], l[N];
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            uint tok_clamped = min(tok_base + bi, window.span - 1u);
            device const float4 *qp = reinterpret_cast<device const float4 *>(
                q + (ulong(tok_clamped) * 2u * s.heads + 2u * h) * 256u);
            qa[bi] = qp[lane];
            qb[bi] = qp[lane + 32u];
            acc_a[bi] = float4(0.0f);
            acc_b[bi] = float4(0.0f);
            m[bi] = -INFINITY;
            l[bi] = 0.0f;
        }

        uint t = t0;
        if (N == 1u) {
            for (; t + 3u < t1; t += 4u) {
                ulong b0 = ulong(t + 0u) * kv_stride4 + k_base4;
                ulong b1 = ulong(t + 1u) * kv_stride4 + k_base4;
                ulong b2 = ulong(t + 2u) * kv_stride4 + k_base4;
                ulong b3 = ulong(t + 3u) * kv_stride4 + k_base4;
                float sc0 = simd_sum(dot(qa[0], kv4[b0 + lane]) + dot(qb[0], kv4[b0 + 32u + lane])) * inv_sqrt_dk;
                float sc1 = simd_sum(dot(qa[0], kv4[b1 + lane]) + dot(qb[0], kv4[b1 + 32u + lane])) * inv_sqrt_dk;
                float sc2 = simd_sum(dot(qa[0], kv4[b2 + lane]) + dot(qb[0], kv4[b2 + 32u + lane])) * inv_sqrt_dk;
                float sc3 = simd_sum(dot(qa[0], kv4[b3 + lane]) + dot(qb[0], kv4[b3 + 32u + lane])) * inv_sqrt_dk;
                float mt = max(max(sc0, sc1), max(sc2, sc3));
                float mn = max(m[0], mt);
                float alpha = (m[0] == -INFINITY) ? 0.0f : exp(m[0] - mn);
                float p0 = isfinite(mn) ? exp(sc0 - mn) : 0.0f;
                float p1 = isfinite(mn) ? exp(sc1 - mn) : 0.0f;
                float p2 = isfinite(mn) ? exp(sc2 - mn) : 0.0f;
                float p3 = isfinite(mn) ? exp(sc3 - mn) : 0.0f;
                m[0] = mn;
                l[0] = l[0] * alpha + (p0 + p1 + p2 + p3);
                ulong v0 = ulong(t + 0u) * kv_stride4 + v_base4;
                ulong v1 = ulong(t + 1u) * kv_stride4 + v_base4;
                ulong v2 = ulong(t + 2u) * kv_stride4 + v_base4;
                ulong v3 = ulong(t + 3u) * kv_stride4 + v_base4;
                acc_a[0] = fma(p3, kv4[v3 + lane],       fma(p2, kv4[v2 + lane],       fma(p1, kv4[v1 + lane],       fma(p0, kv4[v0 + lane],       acc_a[0] * alpha))));
                acc_b[0] = fma(p3, kv4[v3 + 32u + lane], fma(p2, kv4[v2 + 32u + lane], fma(p1, kv4[v1 + 32u + lane], fma(p0, kv4[v0 + 32u + lane], acc_b[0] * alpha))));
            }
        } else {
            for (; t + 1u < t_full; t += 2u) {
                ulong b0 = ulong(t + 0u) * kv_stride4 + k_base4;
                float4 ka0 = kv4[b0 + lane], kb0 = kv4[b0 + 32u + lane];
                float s0[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    s0[bi] = simd_sum(dot(qa[bi], ka0) + dot(qb[bi], kb0)) * inv_sqrt_dk;
                }
                ulong b1 = ulong(t + 1u) * kv_stride4 + k_base4;
                float4 ka1 = kv4[b1 + lane], kb1 = kv4[b1 + 32u + lane];
                float p0[N], p1[N], al[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    float s1 = simd_sum(dot(qa[bi], ka1) + dot(qb[bi], kb1)) * inv_sqrt_dk;
                    float mn = max(m[bi], max(s0[bi], s1));
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float w0 = isfinite(mn) ? exp(s0[bi] - mn) : 0.0f;
                    float w1 = isfinite(mn) ? exp(s1 - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + (w0 + w1);
                    al[bi] = alpha;
                    p0[bi] = w0;
                    p1[bi] = w1;
                }
                ulong v0 = ulong(t + 0u) * kv_stride4 + v_base4;
                float4 va0 = kv4[v0 + lane], vb0 = kv4[v0 + 32u + lane];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p0[bi], va0, acc_a[bi] * al[bi]);
                    acc_b[bi] = fma(p0[bi], vb0, acc_b[bi] * al[bi]);
                }
                ulong v1 = ulong(t + 1u) * kv_stride4 + v_base4;
                float4 va1 = kv4[v1 + lane], vb1 = kv4[v1 + 32u + lane];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p1[bi], va1, acc_a[bi]);
                    acc_b[bi] = fma(p1[bi], vb1, acc_b[bi]);
                }
            }
        }
        for (; t < t1; ++t) {
            ulong bk = ulong(t) * kv_stride4 + k_base4;
            float4 ka = kv4[bk + lane];
            float4 kb = kv4[bk + 32u + lane];
            ulong bv = ulong(t) * kv_stride4 + v_base4;
            float4 va = kv4[bv + lane];
            float4 vb = kv4[bv + 32u + lane];
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok && t <= s.pos + tok_base + bi) {
                    float sc = simd_sum(dot(qa[bi], ka) + dot(qb[bi], kb)) * inv_sqrt_dk;
                    float mn = max(m[bi], sc);
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float p = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + p;
                    acc_a[bi] = fma(p, va, acc_a[bi] * alpha);
                    acc_b[bi] = fma(p, vb, acc_b[bi] * alpha);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok) {
                device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
                dst4[lane] = acc_a[bi];
                dst4[lane + 32u] = acc_b[bi];
                if (lane == 0) {
                    dst[256u] = m[bi];
                    dst[257u] = l[bi];
                }
            }
        }
        return;
    }

    // Generic FP32 KV path for any dk <= 256 with dk % 4 == 0 (e.g., dk = 128, 64, 4).
    float4 acc_a[N], acc_b[N];
    float m[N], l[N];
    device const float4 *q_base4 = reinterpret_cast<device const float4 *>(
        q + (ulong(tok_base) * 2u * s.heads + 2u * h) * dk);
    bool has_a = lane < dk4;
    bool has_b = (lane + 32u) < dk4;
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        acc_a[bi] = float4(0.0f);
        acc_b[bi] = float4(0.0f);
        m[bi] = -INFINITY;
        l[bi] = 0.0f;
    }
    for (uint t = t0; t < t1; ++t) {
        ulong bk = ulong(t) * kv_stride4 + k_base4;
        float4 ka = has_a ? kv4[bk + lane] : float4(0.0f);
        float4 kb = has_b ? kv4[bk + 32u + lane] : float4(0.0f);
        ulong bv = ulong(t) * kv_stride4 + v_base4;
        float4 va = has_a ? kv4[bv + lane] : float4(0.0f);
        float4 vb = has_b ? kv4[bv + 32u + lane] : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok && t <= s.pos + tok_base + bi) {
                device const float4 *qb4 = q_base4 + ulong(bi) * q_tok_stride4;
                float4 q0 = has_a ? qb4[lane] : float4(0.0f);
                float4 q1 = has_b ? qb4[lane + 32u] : float4(0.0f);
                float sc = simd_sum(dot(q0, ka) + dot(q1, kb)) * inv_sqrt_dk;
                float mn = max(m[bi], sc);
                float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m[bi] = mn;
                l[bi] = l[bi] * alpha + pv;
                acc_a[bi] = fma(pv, va, acc_a[bi] * alpha);
                acc_b[bi] = fma(pv, vb, acc_b[bi] * alpha);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        if (bi < ntok) {
            device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
            device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
            if (has_a) dst4[lane] = acc_a[bi];
            if (has_b) dst4[lane + 32u] = acc_b[bi];
            if (lane == 0) {
                dst[dk] = m[bi];
                dst[dk + 1u] = l[bi];
            }
        }
    }
}

kernel void gqa_flash_split(constant AttentionShape &s [[buffer(0)]],
                            device const float *kv [[buffer(1)]],
                            device const float *q [[buffer(3)]],
                            device float *partials [[buffer(8)]],
                            device const uint *stop [[buffer(9)]],
                            constant AttentionWindow &window [[buffer(10)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<1u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_2(constant AttentionShape &s [[buffer(0)]],
                              device const float *kv [[buffer(1)]],
                              device const float *q [[buffer(3)]],
                              device float *partials [[buffer(8)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<2u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_3(constant AttentionShape &s [[buffer(0)]],
                              device const float *kv [[buffer(1)]],
                              device const float *q [[buffer(3)]],
                              device float *partials [[buffer(8)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<3u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_4(constant AttentionShape &s [[buffer(0)]],
                              device const float *kv [[buffer(1)]],
                              device const float *q [[buffer(3)]],
                              device float *partials [[buffer(8)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<4u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h1(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<1u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h2(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<2u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h3(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<3u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h4(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<4u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_reduce(constant AttentionShape &s [[buffer(0)]],
                             device const float *q [[buffer(3)]],
                             device float *out [[buffer(7)]],
                             device const float *partials [[buffer(8)]],
                             device const uint *stop [[buffer(9)]],
                             constant AttentionWindow &window [[buffer(10)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_m[64];
    threadgroup float tg_l[64];
    threadgroup float tg_w[64];
    threadgroup float tg_ltot;

    uint h = group.x;
    uint tok = group.y;
    uint dk = s.dk;
    uint splits = window.qk_write;
    ulong p_stride = ulong(dk + 4u);
    device const float *p_h = partials + (ulong(tok) * s.heads + h) * splits * p_stride;

    if (tid < splits) {
        tg_m[tid] = p_h[tid * p_stride + dk];
        tg_l[tid] = p_h[tid * p_stride + dk + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m_max = -INFINITY;
        for (uint sp = lane; sp < splits; sp += 32u) m_max = max(m_max, tg_m[sp]);
        m_max = simd_max(m_max);
        float l_tot = 0.0f;
        for (uint sp = lane; sp < splits; sp += 32u) {
            float w = (tg_l[sp] > 0.0f && isfinite(m_max)) ? exp(tg_m[sp] - m_max) : 0.0f;
            tg_w[sp] = w;
            l_tot += tg_l[sp] * w;
        }
        l_tot = simd_sum(l_tot);
        if (lane == 0) tg_ltot = l_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid >= dk) return;
    float y = 0.0f;
    for (uint sp = 0; sp < splits; ++sp) {
        float w = tg_w[sp];
        if (w > 0.0f) y = fma(p_h[sp * p_stride + tid], w, y);
    }
    float l_tot = tg_ltot;
    float val = (l_tot > 0.0f) ? (y / l_tot) : 0.0f;
    device const float *qt = q + ulong(tok) * 2u * s.heads * dk;
    out[(ulong(tok) * s.heads + h) * dk + tid] = val * logistic(qt[(2u * h + 1u) * dk + tid]);
}

// 2-Q-head-per-TG fused GQA for lengths <= 512 when heads/nk is even:
// shares each KV head read across 2 adjacent Q heads (halving KV bandwidth)
// while vectorizing dk == 256 with float4 loads and 8-SIMD parallel-T V-mix
// (reusing an 8 KB threadgroup buffer for scores + reduction).
kernel void gqa_fused512(constant AttentionShape &s [[buffer(0)]],
                         device const float *kv [[buffer(1)]],
                         device const float *q [[buffer(3)]],
                         device float *out [[buffer(7)]],
                         device const uint *stop [[buffer(9)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_mem[2048];
    uint h0 = group.x * 2;
    uint h1 = h0 + 1;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    bool kv_fp16 = (s.gate == 2u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    q += tok * 2 * s.heads * s.dk;
    out += tok * s.heads * s.dk;

    threadgroup float *tg_q0 = tg_mem;
    threadgroup float *tg_q1 = tg_mem + 256;
    threadgroup float *tg_s0 = tg_mem + 512;
    threadgroup float *tg_s1 = tg_mem + 1024;

    if (tid < s.dk) {
        tg_q0[tid] = q[2 * h0 * s.dk + tid];
        tg_q1[tid] = q[2 * h1 * s.dk + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h0 / (s.heads / s.nk);
    float inv_sqrt_dk = rsqrt(float(s.dk));
    if (s.dk == 256) {
        threadgroup const float4 *q0_4 = reinterpret_cast<threadgroup const float4 *>(tg_q0);
        threadgroup const float4 *q1_4 = reinterpret_cast<threadgroup const float4 *>(tg_q1);
        float4 qa0 = q0_4[lane], qb0 = q0_4[32 + lane];
        float4 qa1 = q1_4[lane], qb1 = q1_4[32 + lane];
        device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
        uint kv_stride4 = 2 * s.nk * 64;
        uint k_off4 = kv_h * 64;
        for (uint time = sg; time < length; time += 8) {
            uint base4 = time * kv_stride4 + k_off4;
            float4 ka = kv_fp16 ? float4(kvh4[base4 + lane]) : kv4[base4 + lane];
            float4 kb = kv_fp16 ? float4(kvh4[base4 + 32 + lane]) : kv4[base4 + 32 + lane];
            float sum0 = dot(qa0, ka) + dot(qb0, kb);
            float sum1 = dot(qa1, ka) + dot(qb1, kb);
            float score0 = simd_sum(sum0) * inv_sqrt_dk;
            float score1 = simd_sum(sum1) * inv_sqrt_dk;
            if (lane == 0) {
                tg_s0[time] = score0;
                tg_s1[time] = score1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2) {
            threadgroup float *sc = (sg == 0) ? tg_s0 : tg_s1;
            float m = -INFINITY;
            for (uint t = lane; t < length; t += 32) m = max(m, sc[t]);
            m = simd_max(m);
            float sum = 0.0f;
            for (uint t = lane; t < length; t += 32) {
                float a = exp(sc[t] - m);
                sc[t] = a;
                sum += a;
            }
            sum = simd_sum(sum);
            for (uint t = lane; t < length; t += 32) sc[t] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Direct V-mix for short contexts (<= 64): zero tg_mem round-trips & 4 fewer barriers.
        if (length <= 64) {
            uint v_base = (s.nk + kv_h) * 256 + tid;
            uint kv_stride = 2 * s.nk * 256;
            float y0 = 0.0f, y1 = 0.0f;
            uint t = 0;
            if (kv_fp16) {
                for (; t + 3 < length; t += 4) {
                    float v0 = float(kvh[(t + 0) * kv_stride + v_base]);
                    float v1 = float(kvh[(t + 1) * kv_stride + v_base]);
                    float v2 = float(kvh[(t + 2) * kv_stride + v_base]);
                    float v3 = float(kvh[(t + 3) * kv_stride + v_base]);
                    y0 += tg_s0[t + 0] * v0; y0 += tg_s0[t + 1] * v1;
                    y0 += tg_s0[t + 2] * v2; y0 += tg_s0[t + 3] * v3;
                    y1 += tg_s1[t + 0] * v0; y1 += tg_s1[t + 1] * v1;
                    y1 += tg_s1[t + 2] * v2; y1 += tg_s1[t + 3] * v3;
                }
                for (; t < length; ++t) {
                    float v = float(kvh[t * kv_stride + v_base]);
                    y0 += tg_s0[t] * v;
                    y1 += tg_s1[t] * v;
                }
            } else {
                for (; t + 3 < length; t += 4) {
                    float v0 = kv[(t + 0) * kv_stride + v_base];
                    float v1 = kv[(t + 1) * kv_stride + v_base];
                    float v2 = kv[(t + 2) * kv_stride + v_base];
                    float v3 = kv[(t + 3) * kv_stride + v_base];
                    y0 += tg_s0[t + 0] * v0; y0 += tg_s0[t + 1] * v1;
                    y0 += tg_s0[t + 2] * v2; y0 += tg_s0[t + 3] * v3;
                    y1 += tg_s1[t + 0] * v0; y1 += tg_s1[t + 1] * v1;
                    y1 += tg_s1[t + 2] * v2; y1 += tg_s1[t + 3] * v3;
                }
                for (; t < length; ++t) {
                    float v = kv[t * kv_stride + v_base];
                    y0 += tg_s0[t] * v;
                    y1 += tg_s1[t] * v;
                }
            }
            out[h0 * 256 + tid] = y0 * logistic(q[(2 * h0 + 1) * 256 + tid]);
            out[h1 * 256 + tid] = y1 * logistic(q[(2 * h1 + 1) * 256 + tid]);
            return;
        }
        // 8-SIMD parallel-T V-mix with coalesced float4 loads (2 float4s/lane = 256 floats/SIMD).
        uint v_off4 = (s.nk + kv_h) * 64;
        float4 y0a = float4(0.0f), y0b = float4(0.0f);
        float4 y1a = float4(0.0f), y1b = float4(0.0f);
        uint t = sg;
        for (; t + 8 < length; t += 16) {
            uint b0 = t * kv_stride4 + v_off4;
            uint b1 = (t + 8) * kv_stride4 + v_off4;
            float4 va0 = kv_fp16 ? float4(kvh4[b0 + lane]) : kv4[b0 + lane];
            float4 vb0 = kv_fp16 ? float4(kvh4[b0 + 32 + lane]) : kv4[b0 + 32 + lane];
            float4 va1 = kv_fp16 ? float4(kvh4[b1 + lane]) : kv4[b1 + lane];
            float4 vb1 = kv_fp16 ? float4(kvh4[b1 + 32 + lane]) : kv4[b1 + 32 + lane];
            float w0_0 = tg_s0[t], w1_0 = tg_s1[t];
            float w0_1 = tg_s0[t + 8], w1_1 = tg_s1[t + 8];
            y0a += w0_0 * va0; y0b += w0_0 * vb0;
            y1a += w1_0 * va0; y1b += w1_0 * vb0;
            y0a += w0_1 * va1; y0b += w0_1 * vb1;
            y1a += w1_1 * va1; y1b += w1_1 * vb1;
        }
        if (t < length) {
            uint b0 = t * kv_stride4 + v_off4;
            float4 va0 = kv_fp16 ? float4(kvh4[b0 + lane]) : kv4[b0 + lane];
            float4 vb0 = kv_fp16 ? float4(kvh4[b0 + 32 + lane]) : kv4[b0 + 32 + lane];
            float w0_0 = tg_s0[t], w1_0 = tg_s1[t];
            y0a += w0_0 * va0; y0b += w0_0 * vb0;
            y1a += w1_0 * va0; y1b += w1_0 * vb0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float4 *red4 = reinterpret_cast<threadgroup float4 *>(tg_mem);
        red4[sg * 64 + lane] = y0a;
        red4[sg * 64 + 32 + lane] = y0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot0 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) tot0 += tg_mem[g * 256 + tid];
        out[h0 * 256 + tid] = tot0 * logistic(q[(2 * h0 + 1) * 256 + tid]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        red4[sg * 64 + lane] = y1a;
        red4[sg * 64 + 32 + lane] = y1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) tot1 += tg_mem[g * 256 + tid];
        out[h1 * 256 + tid] = tot1 * logistic(q[(2 * h1 + 1) * 256 + tid]);
        return;
    }
    if (s.dk == 128) {
        threadgroup const float4 *q0_4 = reinterpret_cast<threadgroup const float4 *>(tg_q0);
        threadgroup const float4 *q1_4 = reinterpret_cast<threadgroup const float4 *>(tg_q1);
        float4 qa0 = q0_4[lane], qa1 = q1_4[lane];
        device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
        uint kv_stride4 = 2 * s.nk * 32;
        uint k_off4 = kv_h * 32;
        for (uint time = sg; time < length; time += 8) {
            uint base4 = time * kv_stride4 + k_off4;
            float4 ka = kv_fp16 ? float4(kvh4[base4 + lane]) : kv4[base4 + lane];
            float score0 = simd_sum(dot(qa0, ka)) * inv_sqrt_dk;
            float score1 = simd_sum(dot(qa1, ka)) * inv_sqrt_dk;
            if (lane == 0) {
                tg_s0[time] = score0;
                tg_s1[time] = score1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            threadgroup float *sc = (sg == 0) ? tg_s0 : tg_s1;
            float m = -INFINITY;
            for (uint t = lane; t < length; t += 32) m = max(m, sc[t]);
            m = simd_max(m);
            float sum = 0.0f;
            for (uint t = lane; t < length; t += 32) {
                float a = exp(sc[t] - m);
                sc[t] = a;
                sum += a;
            }
            sum = simd_sum(sum);
            for (uint t = lane; t < length; t += 32) sc[t] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            uint v_base = (s.nk + kv_h) * 128 + tid;
            uint kv_stride = 2 * s.nk * 128;
            float y0 = 0.0f, y1 = 0.0f;
            uint t = 0;
            for (; t + 3 < length; t += 4) {
                float v0 = kv_fp16 ? float(kvh[(t + 0) * kv_stride + v_base]) : kv[(t + 0) * kv_stride + v_base];
                float v1 = kv_fp16 ? float(kvh[(t + 1) * kv_stride + v_base]) : kv[(t + 1) * kv_stride + v_base];
                float v2 = kv_fp16 ? float(kvh[(t + 2) * kv_stride + v_base]) : kv[(t + 2) * kv_stride + v_base];
                float v3 = kv_fp16 ? float(kvh[(t + 3) * kv_stride + v_base]) : kv[(t + 3) * kv_stride + v_base];
                y0 += tg_s0[t + 0] * v0; y0 += tg_s0[t + 1] * v1;
                y0 += tg_s0[t + 2] * v2; y0 += tg_s0[t + 3] * v3;
                y1 += tg_s1[t + 0] * v0; y1 += tg_s1[t + 1] * v1;
                y1 += tg_s1[t + 2] * v2; y1 += tg_s1[t + 3] * v3;
            }
            for (; t < length; ++t) {
                float vt = kv_fp16 ? float(kvh[t * kv_stride + v_base]) : kv[t * kv_stride + v_base];
                y0 += tg_s0[t] * vt;
                y1 += tg_s1[t] * vt;
            }
            out[h0 * 128 + tid] = y0 * logistic(q[(2 * h0 + 1) * 128 + tid]);
            out[h1 * 128 + tid] = y1 * logistic(q[(2 * h1 + 1) * 128 + tid]);
        }
        return;
    }

    for (uint time = sg; time < length; time += 8) {
        uint base = (2 * time * s.nk + kv_h) * s.dk;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (uint i = lane; i < s.dk; i += 32) {
            float kv_val = kv_fp16 ? float(kvh[base + i]) : kv[base + i];
            sum0 += tg_q0[i] * kv_val;
            sum1 += tg_q1[i] * kv_val;
        }
        float score0 = simd_sum(sum0) * inv_sqrt_dk;
        float score1 = simd_sum(sum1) * inv_sqrt_dk;
        if (lane == 0) {
            tg_s0[time] = score0;
            tg_s1[time] = score1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2) {
        threadgroup float *sc = (sg == 0) ? tg_s0 : tg_s1;
        float m = -INFINITY;
        for (uint t = lane; t < length; t += 32) m = max(m, sc[t]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint t = lane; t < length; t += 32) {
            float a = exp(sc[t] - m);
            sc[t] = a;
            sum += a;
        }
        sum = simd_sum(sum);
        for (uint t = lane; t < length; t += 32) sc[t] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < s.dk) {
        uint v_base = (s.nk + kv_h) * s.dk + tid;
        uint kv_stride = 2 * s.nk * s.dk;
        float y0 = 0.0f, y1 = 0.0f;
        uint t = 0;
        for (; t + 3 < length; t += 4) {
            float v0 = kv_fp16 ? float(kvh[(t + 0) * kv_stride + v_base]) : kv[(t + 0) * kv_stride + v_base];
            float v1 = kv_fp16 ? float(kvh[(t + 1) * kv_stride + v_base]) : kv[(t + 1) * kv_stride + v_base];
            float v2 = kv_fp16 ? float(kvh[(t + 2) * kv_stride + v_base]) : kv[(t + 2) * kv_stride + v_base];
            float v3 = kv_fp16 ? float(kvh[(t + 3) * kv_stride + v_base]) : kv[(t + 3) * kv_stride + v_base];
            y0 += tg_s0[t + 0] * v0;
            y0 += tg_s0[t + 1] * v1;
            y0 += tg_s0[t + 2] * v2;
            y0 += tg_s0[t + 3] * v3;
            y1 += tg_s1[t + 0] * v0;
            y1 += tg_s1[t + 1] * v1;
            y1 += tg_s1[t + 2] * v2;
            y1 += tg_s1[t + 3] * v3;
        }
        for (; t < length; ++t) {
            float vt = kv_fp16 ? float(kvh[t * kv_stride + v_base]) : kv[t * kv_stride + v_base];
            y0 += tg_s0[t] * vt;
            y1 += tg_s1[t] * vt;
        }
        out[h0 * s.dk + tid] = y0 * logistic(q[(2 * h0 + 1) * s.dk + tid]);
        out[h1 * s.dk + tid] = y1 * logistic(q[(2 * h1 + 1) * s.dk + tid]);
    }
}

// Generalized single-token fused GQA primitive (Q/K RMSNorm + RoPE + KV write +
// QK^T + Softmax + PV + output gate) for span == 1, dk <= 256, dk % 4 == 0,
// pos < 512, heads % nk == 0. Eliminates the full-GPU barrier and Q staging
// round-trip between gqa_prepare and gqa_fused across any GQA model shape.
kernel void gqa_all_1(constant AttentionShape &s [[buffer(0)]],
                      device float *kv [[buffer(1)]],
                      device const float *norm [[buffer(2)]],
                      device const float *q [[buffer(3)]],
                      device const float *k [[buffer(4)]],
                      device const float *v [[buffer(5)]],
                      device float *out [[buffer(7)]],
                      device const uint *stop [[buffer(9)]],
                      constant AttentionWindow &window [[buffer(10)]],
                      device atomic_uint *invalid [[buffer(11)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[256];
    threadgroup float tg_k[256];
    threadgroup float tg_scores[512];
    threadgroup float tg_red[2048];
    threadgroup float tg_qscale, tg_kscale;

    uint h = group;
    uint dk = s.dk;
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    uint length = s.pos + 1;
    uint pairs = s.rotary / 2;

    float q_raw = 0.0f, g_raw = 0.0f, k_raw = 0.0f, v_raw = 0.0f;
    bool bad = false;
    if (tid < dk) {
        q_raw = q[2 * h * dk + tid];
        g_raw = q[(2 * h + 1) * dk + tid];
        k_raw = k[kv_h * dk + tid];
        v_raw = v[kv_h * dk + tid];
        bad = !isfinite(q_raw) || !isfinite(g_raw) || !isfinite(k_raw) || !isfinite(v_raw);
        tg_q[tid] = q_raw;
        tg_k[tid] = k_raw;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 32-lane RMSNorm order matching gqa_prepare bit-for-bit.
    if (sg == 0) {
        float sum = 0.0f;
        for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * tg_q[i];
        float sc = rsqrt(simd_sum(sum) / float(dk) + s.eps);
        if (lane == 0) tg_qscale = sc;
    } else if (sg == 1) {
        float sum = 0.0f;
        for (uint i = lane; i < dk; i += 32) sum += tg_k[i] * tg_k[i];
        float sc = rsqrt(simd_sum(sum) / float(dk) + s.eps);
        if (lane == 0) tg_kscale = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qsc = tg_qscale, ksc = tg_kscale;
    float rope_time = float(int(s.pos) + s.rope_delta);
    if (tid < pairs) {
        float angle = rope_time * pow(s.theta, -float(tid) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float qa = tg_q[tid] * (qsc * (norm[tid] + s.offset));
        float qb = tg_q[tid + pairs] * (qsc * (norm[tid + pairs] + s.offset));
        tg_q[tid] = qa * cs - qb * sn;
        tg_q[tid + pairs] = qb * cs + qa * sn;
    } else if (tid >= pairs && tid < s.rotary) {
        uint idx = tid - pairs;
        float angle = rope_time * pow(s.theta, -float(idx) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float ka = tg_k[idx] * (ksc * (norm[dk + idx] + s.offset));
        float kb = tg_k[idx + pairs] * (ksc * (norm[dk + idx + pairs] + s.offset));
        tg_k[idx] = ka * cs - kb * sn;
        tg_k[idx + pairs] = kb * cs + ka * sn;
    } else if (tid < dk) {
        tg_q[tid] = q_raw * (qsc * (norm[tid] + s.offset));
        tg_k[tid] = k_raw * (ksc * (norm[dk + tid] + s.offset));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One leader Q head per KV head commits the new KV slot; historical KV is read-only.
    bool kv_fp16 = (s.gate == 2u);
    device half *kvh = reinterpret_cast<device half *>(kv);
    if (tid < dk && (h % ratio) == 0) {
        uint kv_off = (2 * s.pos * s.nk + kv_h) * dk + tid;
        if (kv_fp16) {
            kvh[kv_off] = half(tg_k[tid]);
            kvh[kv_off + s.nk * dk] = half(v_raw);
        } else {
            kv[kv_off] = tg_k[tid];
            kv[kv_off + s.nk * dk] = v_raw;
        }
    }

    float inv_sqrt_dk = rsqrt(float(dk));
    if (dk == 256 || dk == 128) {
        uint dk4 = dk / 4;
        uint kv_stride4 = 2 * s.nk * dk4;
        uint k_off4 = kv_h * dk4;
        device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
        device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
        threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
        threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
        for (uint time = sg; time < length; time += 8) {
            float sum = 0.0f;
            if (time < s.pos) {
                uint base4 = time * kv_stride4 + k_off4;
                if (kv_fp16) {
                    for (uint i = lane; i < dk4; i += 32) sum += dot(q4[i], float4(kvh4[base4 + i]));
                } else {
                    for (uint i = lane; i < dk4; i += 32) sum += dot(q4[i], kv4[base4 + i]);
                }
            } else {
                for (uint i = lane; i < dk4; i += 32) sum += dot(q4[i], k4[i]);
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[time] = score;
        }
    } else {
        for (uint time = sg; time < length; time += 8) {
            float sum = 0.0f;
            if (time < s.pos) {
                uint base = (2 * time * s.nk + kv_h) * dk;
                if (kv_fp16) {
                    for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * float(kvh[base + i]);
                } else {
                    for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * kv[base + i];
                }
            } else {
                for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * tg_k[i];
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[time] = score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m = -INFINITY;
        for (uint t = lane; t < length; t += 32) m = max(m, tg_scores[t]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint t = lane; t < length; t += 32) {
            float a = exp(tg_scores[t] - m);
            tg_scores[t] = a;
            sum += a;
        }
        sum = simd_sum(sum);
        for (uint t = lane; t < length; t += 32) tg_scores[t] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (length <= 64) {
        if (tid < dk) {
            uint v_base = (s.nk + kv_h) * dk + tid;
            uint kv_stride = 2 * s.nk * dk;
            float y = 0.0f;
            uint t = 0;
            if (kv_fp16) {
                for (; t + 3 < s.pos; t += 4) {
                    float v0 = float(kvh[(t + 0) * kv_stride + v_base]);
                    float v1 = float(kvh[(t + 1) * kv_stride + v_base]);
                    float v2 = float(kvh[(t + 2) * kv_stride + v_base]);
                    float v3 = float(kvh[(t + 3) * kv_stride + v_base]);
                    y += tg_scores[t + 0] * v0;
                    y += tg_scores[t + 1] * v1;
                    y += tg_scores[t + 2] * v2;
                    y += tg_scores[t + 3] * v3;
                }
                for (; t < s.pos; ++t) y += tg_scores[t] * float(kvh[t * kv_stride + v_base]);
            } else {
                for (; t + 3 < s.pos; t += 4) {
                    float v0 = kv[(t + 0) * kv_stride + v_base];
                    float v1 = kv[(t + 1) * kv_stride + v_base];
                    float v2 = kv[(t + 2) * kv_stride + v_base];
                    float v3 = kv[(t + 3) * kv_stride + v_base];
                    y += tg_scores[t + 0] * v0;
                    y += tg_scores[t + 1] * v1;
                    y += tg_scores[t + 2] * v2;
                    y += tg_scores[t + 3] * v3;
                }
                for (; t < s.pos; ++t) y += tg_scores[t] * kv[t * kv_stride + v_base];
            }
            y += tg_scores[s.pos] * v_raw;
            out[h * dk + tid] = y * logistic(g_raw);
        }
        return;
    }

    // 8-SIMD parallel-T float4 V-mix for longer contexts (65..=512).
    uint dk4 = dk / 4;
    uint kv_stride4 = 2 * s.nk * dk4;
    uint v_off4 = (s.nk + kv_h) * dk4;
    device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    device const float4 *vnew4 = reinterpret_cast<device const float4 *>(v + kv_h * dk);
    threadgroup float4 *red4 = reinterpret_cast<threadgroup float4 *>(tg_red);
    for (uint i = lane; i < dk4; i += 32) {
        float4 acc = float4(0.0f);
        for (uint t = sg; t < length; t += 8) {
            float4 vv = (t < s.pos) ? (kv_fp16 ? float4(kvh4[t * kv_stride4 + v_off4 + i]) : kv4[t * kv_stride4 + v_off4 + i]) : vnew4[i];
            acc += tg_scores[t] * vv;
        }
        red4[sg * dk4 + i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < dk) {
        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) tot += tg_red[g * dk + tid];
        out[h * dk + tid] = tot * logistic(g_raw);
    }
}

// ---------------------------------------------------------------------------
// Qwen4 Sparse Attention (QSA) Indexer & Block-Sparse GQA Kernels
// ---------------------------------------------------------------------------

struct QsaShape {
    uint n_heads, head_dim, compress_ratio, block_topk;
};

struct QsaRunParams {
    uint pos0, span, score_stride, max_blocks;
    uint tok_first, pad0, pad1, pad2;
};

// Normalize + partial-RoPE indexer queries in-place inside `qk`, and append
// raw indexer keys (FP16) into persistent `raw_k_buf[pos0 + t]`.
// `weights` packs [q_norm (s.dk), k_norm (s.dk), q_layernorm (D), k_layernorm (D)].
kernel void qsa_prepare_qk(constant AttentionShape &s [[buffer(0)]],
                           constant QsaShape &qsa [[buffer(1)]],
                           constant QsaRunParams &p [[buffer(2)]],
                           device const float *weights [[buffer(3)]],
                           device float *qk [[buffer(4)]],
                           device half *raw_k_buf [[buffer(5)]],
                           device const uint *stop [[buffer(6)]],
                           device atomic_uint *invalid [[buffer(7)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h > qsa.n_heads || t >= p.span) return;
    uint D = qsa.head_dim;
    uint time = p.pos0 + t;
    device float *row = qk + (ulong(t) * (qsa.n_heads + 1u) + h) * D;

    if (h == qsa.n_heads) {
        device half *dst = raw_k_buf + ulong(time) * D;
        bool bad = false;
        for (uint i = lane; i < D; i += 32u) {
            float v = row[i];
            bad |= !isfinite(v);
            dst[i] = half(v);
        }
        if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
        return;
    }

    float ss = 0.0f;
    bool bad = false;
    for (uint i = lane; i < D; i += 32u) {
        float v = row[i];
        bad |= !isfinite(v);
        ss += v * v;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    device const float *qnw = weights + 2u * s.dk;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    float rope_time = float(int(time) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32u) {
        float a = row[i] * (scale * (qnw[i] + s.offset));
        float b = row[i + pairs] * (scale * (qnw[i + pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        row[i] = a * cs - b * sn;
        row[i + pairs] = b * cs + a * sn;
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        row[i] = row[i] * (scale * (qnw[i] + s.offset));
    }
}

kernel void qsa_prepare_qk_mrope(constant AttentionShape &s [[buffer(0)]],
                                 constant QsaShape &qsa [[buffer(1)]],
                                 constant QsaRunParams &p [[buffer(2)]],
                                 device const float *weights [[buffer(3)]],
                                 device float *qk [[buffer(4)]],
                                 device half *raw_k_buf [[buffer(5)]],
                                 device const uint *stop [[buffer(6)]],
                                 device atomic_uint *invalid [[buffer(7)]],
                                 device const uint *mrope_pos [[buffer(8)]],
                                 constant MropeParams &mp [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h > qsa.n_heads || t >= p.span) return;
    uint D = qsa.head_dim;
    uint time = p.pos0 + t;
    device float *row = qk + (ulong(t) * (qsa.n_heads + 1u) + h) * D;

    if (h == qsa.n_heads) {
        device half *dst = raw_k_buf + ulong(time) * D;
        bool bad = false;
        for (uint i = lane; i < D; i += 32u) {
            float v = row[i];
            bad |= !isfinite(v);
            dst[i] = half(v);
        }
        if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
        return;
    }

    float ss = 0.0f;
    bool bad = false;
    for (uint i = lane; i < D; i += 32u) {
        float v = row[i];
        bad |= !isfinite(v);
        ss += v * v;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    device const float *qnw = weights + 2u * s.dk;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    device const uint *mp3 = mrope_pos + ulong(t) * 3u;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = row[i] * (scale * (qnw[i] + s.offset));
        float b = row[i + pairs] * (scale * (qnw[i + pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        row[i] = a * cs - b * sn;
        row[i + pairs] = b * cs + a * sn;
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        row[i] = row[i] * (scale * (qnw[i] + s.offset));
    }
}

// Mean-pool each newly completed block b in [pos0/R .. (pos0+span)/R) from
// `raw_k_buf`, apply k_layernorm (1+w) + partial RoPE at pos = b * R, and
// append to `block_k_buf[b]`.
kernel void qsa_pool_blocks(constant AttentionShape &s [[buffer(0)]],
                            constant QsaShape &qsa [[buffer(1)]],
                            constant QsaRunParams &p [[buffer(2)]],
                            device const float *weights [[buffer(3)]],
                            device const half *raw_k_buf [[buffer(4)]],
                            device half *block_k_buf [[buffer(5)]],
                            device const uint *stop [[buffer(6)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint R = qsa.compress_ratio;
    uint b_start = p.pos0 / R;
    uint b_end = (p.pos0 + p.span) / R;
    uint b = b_start + group;
    if (b >= b_end) return;

    uint D = qsa.head_dim;
    threadgroup float tg_k[256];
    float inv_r = 1.0f / float(R);
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float acc = 0.0f;
        for (uint r = 0; r < R; ++r) {
            acc += float(raw_k_buf[ulong(b * R + r) * D + i]);
        }
        float v = acc * inv_r;
        tg_k[i] = v;
        ss += v * v;
    }
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float *knw = weights + 2u * s.dk + D;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    float time = float(int(b * R) + s.rope_delta);
    device half *dst = block_k_buf + ulong(b) * D;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = tg_k[i] * (scale * (knw[i] + s.offset));
        float c = tg_k[i + pairs] * (scale * (knw[i + pairs] + s.offset));
        float angle = time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        dst[i] = half(a * cs - c * sn);
        dst[i + pairs] = half(c * cs + a * sn);
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        dst[i] = half(tg_k[i] * (scale * (knw[i] + s.offset)));
    }
}

kernel void qsa_pool_blocks_mrope(constant AttentionShape &s [[buffer(0)]],
                                  constant QsaShape &qsa [[buffer(1)]],
                                  constant QsaRunParams &p [[buffer(2)]],
                                  device const float *weights [[buffer(3)]],
                                  device const half *raw_k_buf [[buffer(4)]],
                                  device half *block_k_buf [[buffer(5)]],
                                  device const uint *stop [[buffer(6)]],
                                  device const uint *blk_mrope_pos [[buffer(7)]],
                                  constant MropeParams &mp [[buffer(8)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint R = qsa.compress_ratio;
    uint b_start = p.pos0 / R;
    uint b_end = (p.pos0 + p.span) / R;
    uint b = b_start + group;
    if (b >= b_end) return;

    uint D = qsa.head_dim;
    threadgroup float tg_k[256];
    float inv_r = 1.0f / float(R);
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float acc = 0.0f;
        for (uint r = 0; r < R; ++r) {
            acc += float(raw_k_buf[ulong(b * R + r) * D + i]);
        }
        float v = acc * inv_r;
        tg_k[i] = v;
        ss += v * v;
    }
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float *knw = weights + 2u * s.dk + D;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    device const uint *mp3 = blk_mrope_pos + ulong(group) * 3u;
    device half *dst = block_k_buf + ulong(b) * D;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = tg_k[i] * (scale * (knw[i] + s.offset));
        float c = tg_k[i + pairs] * (scale * (knw[i + pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        dst[i] = half(a * cs - c * sn);
        dst[i + pairs] = half(c * cs + a * sn);
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        dst[i] = half(tg_k[i] * (scale * (knw[i] + s.offset)));
    }
}

// Compute FP32 QSA block scores: sum_h max(dot(q_idx[h], block_k[b]), 0) / sqrt(D).
// Grid: ((max_blocks + 3) / 4, span, 1), threads: (128, 1, 1) (4 blocks per TG).
kernel void qsa_score_blocks(constant QsaShape &qsa [[buffer(0)]],
                             constant QsaRunParams &p [[buffer(1)]],
                             device const float *qk [[buffer(2)]],
                             device const half *block_k_buf [[buffer(3)]],
                             device float *scores [[buffer(4)]],
                             device const uint *stop [[buffer(5)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint b = group.x * 4u + sg;
    uint t = group.y;
    if (t >= p.span) return;
    uint complete_blocks = (p.pos0 + t + 1u) / qsa.compress_ratio;
    if (complete_blocks <= qsa.block_topk || b >= complete_blocks) return;

    uint D = qsa.head_dim;
    float inv_sd = rsqrt(float(D));
    float total = 0.0f;
    if (D == 128u) {
        float4 bk = float4(reinterpret_cast<device const half4 *>(block_k_buf)[ulong(b) * 32u + lane]);
        device const float4 *q4 = reinterpret_cast<device const float4 *>(qk + ulong(t) * (qsa.n_heads + 1u) * 128u);
        for (uint h = 0; h < qsa.n_heads; ++h) {
            float d = simd_sum(dot(q4[h * 32u + lane], bk));
            total += max(d, 0.0f);
        }
    } else {
        device const half *bk = block_k_buf + ulong(b) * D;
        device const float *qt = qk + ulong(t) * (qsa.n_heads + 1u) * D;
        for (uint h = 0; h < qsa.n_heads; ++h) {
            float d = 0.0f;
            for (uint i = lane; i < D; i += 32u) d += qt[h * D + i] * float(bk[i]);
            total += max(simd_sum(d), 0.0f);
        }
    }
    if (lane == 0) scores[ulong(t) * p.score_stride + b] = total * inv_sd;
}

inline uint qsa_float_to_ord(float f) {
    uint bits = as_type<uint>(f);
    uint absbits = bits & 0x7fffffffu;
    if (absbits >= 0x7f800000u) return (bits & 0x80000000u) ? 0u : 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact 4-pass 256-bin histogram radix top-k block selection per token.
// Grid: (span, 1, 1), threads: (256, 1, 1).
kernel void qsa_topk_blocks(constant QsaShape &qsa [[buffer(0)]],
                            constant QsaRunParams &p [[buffer(1)]],
                            device const float *scores [[buffer(2)]],
                            device uint *sel_blocks [[buffer(3)]],
                            device const uint *stop [[buffer(4)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    if (*stop || t >= p.span) return;
    uint complete_blocks = (p.pos0 + t + 1u) / qsa.compress_ratio;
    if (complete_blocks <= qsa.block_topk) return;

    device const float *sc = scores + ulong(t) * p.score_stride;
    device uint *dst = sel_blocks + ulong(t) * qsa.block_topk;

    threadgroup atomic_uint hist[256];
    threadgroup uint chosen_prefix;
    threadgroup uint remaining;
    threadgroup atomic_uint out_cnt;

    if (tid == 0) {
        chosen_prefix = 0u;
        remaining = qsa.block_topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 4u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint shift = 24u - pass * 8u;
        uint pfx = chosen_prefix;
        for (uint b = tid; b < complete_blocks; b += 256u) {
            uint k = qsa_float_to_ord(sc[b]);
            if (pass == 0u || (k >> (shift + 8u)) == pfx) {
                uint bin = (k >> shift) & 255u;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint rem = remaining;
            uint bin = 255u;
            for (int i = 255; i >= 0; --i) {
                uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
                if (c >= rem) {
                    bin = uint(i);
                    break;
                }
                rem -= c;
            }
            chosen_prefix = (pfx << 8u) | bin;
            remaining = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = chosen_prefix;
    if (tid == 0) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < complete_blocks; b += 256u) {
        if (qsa_float_to_ord(sc[b]) > thresh) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < qsa.block_topk) dst[pos] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < complete_blocks; b += 256u) {
        if (qsa_float_to_ord(sc[b]) == thresh) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < qsa.block_topk) dst[pos] = b;
        }
    }
}

// Block-sparse online-softmax GQA with sigmoid output gate (works on Metal 3.2/4.0/4.1,
// supports both FP16 KV (s.gate == 2) and FP32 KV, handles both dense prefix tokens and
// top-k block + incomplete-tail sparse tokens).
// Grid: (s.heads, p.span, 1), threads: (256, 1, 1).
kernel void gqa_qsa_sparse_attn(constant AttentionShape &s [[buffer(0)]],
                                constant QsaShape &qsa [[buffer(1)]],
                                constant QsaRunParams &p [[buffer(2)]],
                                device const float *kv [[buffer(3)]],
                                device const float *q [[buffer(4)]],
                                device const uint *sel_blocks [[buffer(5)]],
                                device float *out [[buffer(6)]],
                                device const uint *stop [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h >= s.heads || t >= p.span) return;

    threadgroup float tg_q[256];
    threadgroup float tg_scores[256];
    threadgroup uint tg_pos[256];
    threadgroup float tg_m_new, tg_alpha, tg_tile_sum;

    uint dk = s.dk;
    uint length = p.pos0 + t + 1u;
    uint R = qsa.compress_ratio;
    uint complete_blocks = length / R;
    bool use_sparse = (complete_blocks > qsa.block_topk);
    uint sparse_blk_toks = qsa.block_topk * R;
    uint tail_start = complete_blocks * R;
    uint attend_len = use_sparse ? (sparse_blk_toks + (length - tail_start)) : length;

    device const float *qt = q + ulong(t) * 2u * s.heads * dk;
    device float *ot = out + ulong(t) * s.heads * dk;
    if (tid < dk) tg_q[tid] = qt[2u * h * dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool kv_fp16 = (s.gate == 2u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    uint kv_h = h / (s.heads / s.nk);
    ulong kv_stride = ulong(2u * s.nk * dk);
    ulong k_base = ulong(kv_h * dk);
    ulong v_base = ulong((s.nk + kv_h) * dk + tid);
    bool aligned4 = ((dk & 3u) == 0u);
    uint dk4 = dk >> 2;
    ulong kv_stride4 = ulong(2u * s.nk * dk4);
    ulong k_base4 = ulong(kv_h * dk4);
    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
    threadgroup const float4 *tg_q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;
    float inv_sqrt_dk = rsqrt(float(dk));

    float acc = 0.0f;
    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    for (uint tile_start = 0; tile_start < attend_len; tile_start += 256u) {
        uint tile_len = min(256u, attend_len - tile_start);
        if (tid < tile_len) {
            uint idx = tile_start + tid;
            uint tpos;
            if (!use_sparse) {
                tpos = idx;
            } else if (idx < sparse_blk_toks) {
                tpos = sb[idx / R] * R + (idx % R);
            } else {
                tpos = tail_start + (idx - sparse_blk_toks);
            }
            tg_pos[tid] = tpos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = sg; j < tile_len; j += 8u) {
            uint tpos = tg_pos[j];
            float sum = 0.0f;
            if (aligned4) {
                ulong base4 = ulong(tpos) * kv_stride4 + k_base4;
                if (kv_fp16) {
                    for (uint i = lane; i < dk4; i += 32u) sum += dot(tg_q4[i], float4(kvh4[base4 + i]));
                } else {
                    for (uint i = lane; i < dk4; i += 32u) sum += dot(tg_q4[i], kv4[base4 + i]);
                }
            } else {
                ulong base = ulong(tpos) * kv_stride + k_base;
                if (kv_fp16) {
                    for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * float(kvh[base + i]);
                } else {
                    for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * kv[base + i];
                }
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[j] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < tile_len; j += 32u) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < tile_len; j += 32u) {
                float pv = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = pv;
                tsum += pv;
            }
            tsum = simd_sum(tsum);
            if (lane == 0) {
                tg_m_new = m_new;
                tg_alpha = alpha;
                tg_tile_sum = tsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tile_sum;
        if (tid < dk) {
            float y = acc * alpha;
            uint j = 0;
            if (kv_fp16) {
                for (; j + 3u < tile_len; j += 4u) {
                    float v0 = float(kvh[ulong(tg_pos[j + 0u]) * kv_stride + v_base]);
                    float v1 = float(kvh[ulong(tg_pos[j + 1u]) * kv_stride + v_base]);
                    float v2 = float(kvh[ulong(tg_pos[j + 2u]) * kv_stride + v_base]);
                    float v3 = float(kvh[ulong(tg_pos[j + 3u]) * kv_stride + v_base]);
                    y += tg_scores[j + 0u] * v0;
                    y += tg_scores[j + 1u] * v1;
                    y += tg_scores[j + 2u] * v2;
                    y += tg_scores[j + 3u] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * float(kvh[ulong(tg_pos[j]) * kv_stride + v_base]);
                }
            } else {
                for (; j + 3u < tile_len; j += 4u) {
                    float v0 = kv[ulong(tg_pos[j + 0u]) * kv_stride + v_base];
                    float v1 = kv[ulong(tg_pos[j + 1u]) * kv_stride + v_base];
                    float v2 = kv[ulong(tg_pos[j + 2u]) * kv_stride + v_base];
                    float v3 = kv[ulong(tg_pos[j + 3u]) * kv_stride + v_base];
                    y += tg_scores[j + 0u] * v0;
                    y += tg_scores[j + 1u] * v1;
                    y += tg_scores[j + 2u] * v2;
                    y += tg_scores[j + 3u] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * kv[ulong(tg_pos[j]) * kv_stride + v_base];
                }
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < dk) {
        ot[h * dk + tid] = (acc / l_sum) * logistic(qt[(2u * h + 1u) * dk + tid]);
    }
}
