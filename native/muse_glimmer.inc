// Dense 4-bit Muse Glimmer 1.5. All layers share a serial encoder and temporary storage.
typedef struct {
    Projection jobs[8];  // q, k, v, gate, o, MLP gate, up, down
    void *norms[4];
    void *kv;
    uint32_t window, slots;
    float theta;
} MuseLayer;

static bool muse_project(EmlxLinear *l, id<MTLComputeCommandEncoder> enc, const Projection *jobs,
                         size_t count, size_t x, size_t y, uint32_t m, size_t half_x,
                         char *error, size_t capacity) {
    EmlxPrefillArena *a = (EmlxPrefillArena *)l->prefill_arena;
    if (m >= 16) {
        // Both group-64 U4 kernels ignore x_sum. Bind x there and skip the reduction.
        uint32_t n4 = m * (jobs->layout.cols / 4);
        [enc setComputePipelineState:a->pso_f32_to_half_bulk];
        [enc setBuffer:l->staging offset:x atIndex:0];
        [enc setBuffer:l->staging offset:half_x atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Slice slices[4] = {0};
    if (count > 4) { report(error, capacity, @"Too many Muse projections"); return false; }
    for (size_t i = 0; i < count; ++i) {
        const Projection *job = &jobs[i];
        if (m >= 16) {
            if (!prefill_encode_proj(enc, a, job, l->staging, x, l->staging, half_x,
                                     l->staging, x, l->staging, y, m, error, capacity)) return false;
        } else {
            if (!plan_direct(job, m, 0, l->staging.length, &slices[i])) {
                report(error, capacity, @"Invalid Muse projection");
                return false;
            }
            slices[i].input = x;
            slices[i].result = y;
        }
        y += m * job->rows * sizeof(float);
    }
    if (m >= 16) return true;
    if (m == 1 && count > 1 && project_multi(l, enc, jobs, slices, count, m)) return true;
    for (size_t i = 0; i < count; ++i)
        project(l, enc, &jobs[i], slices[i], 0, jobs[i].rows, m);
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

// Consume the retained command even if loading a subsequent layer failed.
bool emlx_muse_wait(void *pending, char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)pending;
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusCompleted) return true;
        report(error, capacity, cb.error.localizedDescription ?: @"Muse prefill failed");
        return false;
    }
}

bool emlx_muse_forward(void *handle, void **pending, const MuseLayer *layers, size_t n, const float *input, float *last,
                       uint32_t pos, uint32_t m, float eps, float post_eps, float scale,
                       char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *l = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(l, error, capacity)) return false;
        id<MTLBuffer> buf = l->staging;
        // The three MLP temporaries double as Q/K/V/gate, interleaved QG and attention output.
        const size_t stride = m * sizeof(float);
        size_t cursor = 4, res, norm, tmp, qg, mix, half_x;
        if (!m || m > 192 ||
            !region(&cursor, 6656, stride, buf.length, &res) ||
            !region(&cursor, 6656, stride, buf.length, &norm) ||
            !region(&cursor, 19968, stride, buf.length, &tmp) ||
            !region(&cursor, 19968, stride, buf.length, &qg) ||
            !region(&cursor, 19968, stride, buf.length, &mix) ||
            !region(&cursor, 19968, stride/2, buf.length, &half_x)) {
            report(error, capacity, @"Invalid Muse staging dimensions");
            return false;
        }
        // At decode time each head can reduce up to 64 independent KV spans.
        // The shared split kernel expects a contiguous prefix, not a wrapped ring.
        size_t partials = 0;
        uint32_t splits = MIN(64u, (pos + 16u) / 16u);
        bool split = m == 1 && splits >= 8 &&
                     l->pipelines[GqaFlashSplit].maxTotalThreadsPerThreadgroup >= 512 &&
                     region(&cursor, 32 * splits * (128 + 4), sizeof(float), buf.length, &partials);
        // Each projection consumes norm before the branch output overwrites it.
        const size_t branch = norm;
        // Asynchronous load-time passes keep their bound resources alive.
        id<MTLCommandBuffer> cb = pending ? [l->queue commandBuffer] : sync_command_buffer(l->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { report(error, capacity, @"Could not encode Muse layers"); return false; }
        uint8_t *storage = buf.contents;
        if (input) {
            memset(storage, 0, 4);
            memcpy(storage + res, input, 6656 * stride);
        }
        for (size_t i = 0; i < n; ++i) {
            const MuseLayer *layer = &layers[i];
            const Projection *jobs = layer->jobs;
            muse_norm(l, enc, layer->norms[0], res, norm, m, eps, false);
            if (!muse_project(l, enc, jobs, 4, norm, tmp, m, half_x, error, capacity)) return false;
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

            [enc setBuffer:kv offset:0 atIndex:1];
            [enc setBuffer:buf offset:qg atIndex:3];
            [enc setBuffer:buf offset:mix atIndex:7];
            [enc setBuffer:buf offset:0 atIndex:9];
            if (split && pos < layer->window) {
                uint32_t window[] = {1, 0, 0, 0, 0, splits};
                [enc setBuffer:buf offset:partials atIndex:8];
                [enc setBytes:window length:sizeof(window) atIndex:10];
                [enc setComputePipelineState:l->pipelines[GqaFlashSplit]];
                [enc dispatchThreadgroups:MTLSizeMake(2, splits, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [enc setComputePipelineState:l->pipelines[GqaFlashReduce]];
            } else {
                [enc setComputePipelineState:l->pipelines[GqaFlash]];
            }
            [enc dispatchThreadgroups:MTLSizeMake(32, m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!muse_project(l, enc, jobs+4, 1, mix, branch, m, half_x, error, capacity)) return false;
            muse_norm(l, enc, layer->norms[1], branch, res, m, post_eps, true);
            muse_norm(l, enc, layer->norms[2], res, norm, m, eps, false);
            if (!muse_project(l, enc, jobs+5, 2, norm, tmp, m, half_x, error, capacity)) return false;
            [enc setComputePipelineState:l->pipelines[SwiGlu]];
            [enc setBuffer:buf offset:tmp atIndex:0];
            [enc setBuffer:buf offset:qg atIndex:1];
            [enc setBuffer:buf offset:mix atIndex:2];
            [enc setBuffer:buf offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(19968*m, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (!muse_project(l, enc, jobs+7, 1, mix, branch, m, half_x, error, capacity)) return false;
            muse_norm(l, enc, layer->norms[3], branch, res, m, post_eps, true);
        }
        [enc endEncoding];
        if (pending) {
            [cb commit];
            ++l->waits;
            *pending = (__bridge_retained void *)cb;
            if (m > 1) l->batched_dispatches += n * 8;
            return true;
        }
        if (!complete(l, cb, error, capacity)) return false;
        if (*(uint32_t *)storage) { report(error, capacity, @"Non-finite Muse activation"); return false; }
        if (m > 1) l->batched_dispatches += n * 8;
        memcpy(last, storage + res + (m - 1) * 6656 * sizeof(float), 6656 * sizeof(float));
        return true;
    }
}
