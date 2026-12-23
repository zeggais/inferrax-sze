// Dense 4-bit Muse Glimmer 1.5. All layers share a serial encoder and temporary storage.
typedef struct {
    Projection jobs[8];  // q, k, v, gate, o, MLP gate, up, down
    void *norms[4];
    void *kv;
    uint32_t window, slots;
    float theta;
} MuseLayer;

static bool muse_project(EmlxLinear *l, id<MTLComputeCommandEncoder> enc, const Projection *jobs,
                         size_t count, size_t x, size_t y, uint32_t m, size_t half_x, size_t sums,
                         char *error, size_t capacity) {
    EmlxPrefillArena *a = (EmlxPrefillArena *)l->prefill_arena;
    if (m >= 16) {
        prefill_encode_f32_to_half_sum(enc, a, l->staging, x, l->staging, half_x,
                                       l->staging, sums, m, jobs->layout.cols, 0, 0);
    }
    for (size_t i = 0; i < count; ++i) {
        const Projection *job = &jobs[i];
        if (m >= 16) {
            if (!prefill_encode_proj(enc, a, job, l->staging, x, l->staging, half_x,
                                     l->staging, sums, l->staging, y, m, error, capacity)) return false;
        } else {
            Slice sl = {0};
            if (!plan_direct(job, m, 0, l->staging.length, &sl)) {
                report(error, capacity, @"Invalid Muse projection");
                return false;
            }
            sl.input = x;
            sl.result = y;
            project(l, enc, job, sl, 0, job->rows, m);
        }
        y += m * job->rows * sizeof(float);
    }
    return true;
}

static void muse_norm(EmlxLinear *l, id<MTLComputeCommandEncoder> enc, void *norm,
                      size_t src, size_t dst, uint32_t m, float eps, bool add) {
    float params[] = {eps, add ? 1.f : 0.f};
    [enc setComputePipelineState:l->pipelines[MuseNorm]];
    [enc setBuffer:l->staging offset:src atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm offset:0 atIndex:1];
    [enc setBuffer:l->staging offset:dst atIndex:2];
    [enc setBytes:params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool emlx_muse_forward(void *handle, const MuseLayer *layers, size_t n, const float *input, float *last,
                       uint32_t pos, uint32_t m, float eps, float post_eps, float scale,
                       char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *l = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(l, error, capacity)) return false;
        id<MTLBuffer> buf = l->staging;
        // The three MLP temporaries double as Q/K/V/gate, interleaved QG and attention output.
        const size_t stride = m * sizeof(float);
        size_t cursor = 4, res, norm, branch, tmp, qg, mix, half_x, sums;
        if (!m || m > 128 ||
            !region(&cursor, 6656, stride, buf.length, &res) ||
            !region(&cursor, 6656, stride, buf.length, &norm) ||
            !region(&cursor, 6656, stride, buf.length, &branch) ||
            !region(&cursor, 19968, stride, buf.length, &tmp) ||
            !region(&cursor, 19968, stride, buf.length, &qg) ||
            !region(&cursor, 19968, stride, buf.length, &mix) ||
            !region(&cursor, 19968, stride/2, buf.length, &half_x) ||
            !region(&cursor, 19968/64, stride, buf.length, &sums)) {
            report(error, capacity, @"Invalid Muse staging dimensions");
            return false;
        }
        id<MTLCommandBuffer> cb = sync_command_buffer(l->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { report(error, capacity, @"Could not encode Muse layers"); return false; }
        uint8_t *storage = buf.contents;
        memset(storage, 0, 4);
        memcpy(storage + res, input, 6656 * stride);
        for (size_t i = 0; i < n; ++i) {
            const MuseLayer *layer = &layers[i];
            const Projection *jobs = layer->jobs;
            muse_norm(l, enc, layer->norms[0], res, norm, m, eps, false);
            if (!muse_project(l, enc, jobs, 4, norm, tmp, m, half_x, sums, error, capacity)) return false;
            // gate=3 selects FP32 with a causal window. Global layers use the entire context.
            AttentionShape s = {2, 32, 128, layer->slots, layer->window, 3, 0, pos, eps, layer->theta, scale, 0};
            id<MTLBuffer> kv = (__bridge id<MTLBuffer>)layer->kv;
            [enc setComputePipelineState:l->pipelines[MusePrepare]];
            [enc setBytes:&s length:sizeof(s) atIndex:0];
            [enc setBuffer:buf offset:tmp atIndex:1];
            [enc setBuffer:buf offset:tmp + 4096 * stride atIndex:2];
            [enc setBuffer:buf offset:tmp + 4352 * stride atIndex:3];
            [enc setBuffer:buf offset:tmp + 4608 * stride atIndex:4];
            [enc setBuffer:buf offset:qg atIndex:5];
            [enc setBuffer:kv offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(34, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:l->pipelines[GqaFlash]];
            [enc setBuffer:kv offset:0 atIndex:1];
            [enc setBuffer:buf offset:qg atIndex:3];
            [enc setBuffer:buf offset:mix atIndex:7];
            [enc setBuffer:buf offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(32, m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!muse_project(l, enc, jobs+4, 1, mix, branch, m, half_x, sums, error, capacity)) return false;
            muse_norm(l, enc, layer->norms[1], branch, res, m, post_eps, true);
            muse_norm(l, enc, layer->norms[2], res, norm, m, eps, false);
            if (!muse_project(l, enc, jobs+5, 2, norm, tmp, m, half_x, sums, error, capacity)) return false;
            [enc setComputePipelineState:l->pipelines[SwiGlu]];
            [enc setBuffer:buf offset:tmp atIndex:0];
            [enc setBuffer:buf offset:qg atIndex:1];
            [enc setBuffer:buf offset:mix atIndex:2];
            [enc setBuffer:buf offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(19968*m, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (!muse_project(l, enc, jobs+7, 1, mix, branch, m, half_x, sums, error, capacity)) return false;
            muse_norm(l, enc, layer->norms[3], branch, res, m, post_eps, true);
        }
        [enc endEncoding];
        if (!complete(l, cb, error, capacity)) return false;
        if (*(uint32_t *)storage) { report(error, capacity, @"Non-finite Muse activation"); return false; }
        if (m > 1) l->batched_dispatches += n * 8;
        memcpy(last, storage + res + (m - 1) * 6656 * sizeof(float), 6656 * sizeof(float));
        return true;
    }
}
