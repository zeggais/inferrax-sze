// One group per residual row. Only the two post-norms add to the residual.
kernel void muse_norm(device const float4 *src [[buffer(0)]],
                      device const float4 *weight [[buffer(1)]],
                      device float4 *dst [[buffer(2)]],
                      constant float4 &params [[buffer(3)]],
                      device float4 *capture [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    const uint n = 6656 / 4;
    src += row * n;
    dst += row * n;
    float sum = 0;
    for (uint i = tid; i < n; i += 256) sum += dot(src[i], src[i]);
    sum = simd_sum(sum);
    if (!lane) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8 ? partial[lane] : 0.0f) / 6656.0f + params.x);
    for (uint i = tid; i < n; i += 256) {
        float4 v = src[i] * inv * (1.0f + weight[i]);
        if (params.y != 0) v += dst[i];
        dst[i] = v;
        if (params.z != 0) capture[row * uint(params.z) + i] = v;
    }
}

// One SIMD group per head. Interleave query and gate for the existing GQA kernel.
// s.dv is the KV ring capacity, s.offset is the query scale.
kernel void muse_prepare(constant AttentionShape &s [[buffer(0)]],
                         device const float *q [[buffer(1)]], device const float *k [[buffer(2)]],
                         device const float *v [[buffer(3)]], device const float *gate [[buffer(4)]],
                         device float *qg [[buffer(5)]], device float *kv [[buffer(6)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint h = group.x, t = group.y, pos = s.pos + t;
    bool query = h < 32;
    uint src = query ? t * 4096 + h * 128 : t * 256 + (h - 32) * 128;
    uint dst = query ? t * 8192 + h * 256 : (pos % s.dv) * 512 + (h - 32) * 128;
    device const float *x = (query ? q : k) + src;
    device float *out = (query ? qg : kv) + dst;
    float4 a = float4(x[lane], x[lane+32], x[lane+64], x[lane+96]);
    a *= rsqrt(simd_sum(dot(a, a)) / 128.0f + s.eps) * (query ? s.offset : 1.0f);
    if (s.theta > 0) {
        float2 angle = float(pos) * pow(float2(s.theta), -float2(lane, lane+32) / 64.0f);
        a = a * cos(angle).xyxy + float4(-a.zw, a.xy) * sin(angle).xyxy;
    }
    for (uint i = 0; i < 4; ++i) {
        uint j = lane + 32 * i;
        out[j] = a[i];
        if (query) out[128 + j] = gate[src + j];
        else out[256 + j] = v[src + j];
    }
}
