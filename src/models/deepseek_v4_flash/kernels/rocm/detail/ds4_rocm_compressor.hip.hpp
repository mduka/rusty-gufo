__global__ static void compressor_store_kernel(
        const float *kv,
        const float *sc,
        float *state_kv,
        float *state_score,
        const void *model_map,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint32_t head_dim,
        uint32_t ratio,
        uint32_t pos0,
        uint32_t n_tokens) {
    uint32_t coff = ratio == 4u ? 2u : 1u;
    uint32_t width = coff * head_dim;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)n_tokens * width;
    if (gid >= n) return;
    uint32_t t = gid / width;
    uint32_t j = gid - (uint64_t)t * width;
    uint32_t pos_mod = (pos0 + t) % ratio;
    uint32_t dst_row = ratio == 4u ? ratio + pos_mod : pos_mod;
    state_kv[(uint64_t)dst_row * width + j] = kv[(uint64_t)t * width + j];
    state_score[(uint64_t)dst_row * width + j] =
        sc[(uint64_t)t * width + j] + model_ape_value_dev(model_map, ape_offset, ape_type, width, pos_mod, j);
}

__global__ static void compressor_set_rows_kernel(
        float *state_kv,
        float *state_score,
        const float *kv,
        const float *sc,
        const void *model_map,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint32_t width,
        uint32_t ratio,
        uint32_t pos0,
        uint32_t src0,
        uint32_t dst0,
        uint32_t rows) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)rows * width;
    if (gid >= n) return;
    uint32_t r = gid / width;
    uint32_t j = gid - (uint64_t)r * width;
    uint32_t src = src0 + r;
    uint32_t dst = dst0 + r;
    uint32_t phase = (pos0 + src) % ratio;
    state_kv[(uint64_t)dst * width + j] = kv[(uint64_t)src * width + j];
    state_score[(uint64_t)dst * width + j] =
        sc[(uint64_t)src * width + j] + model_ape_value_dev(model_map, ape_offset, ape_type, width, phase, j);
}

__global__ static void compressor_prefill_pool_kernel(
        float *comp,
        const float *kv,
        const float *sc,
        const float *state_kv,
        const float *state_score,
        const void *model_map,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint32_t head_dim,
        uint32_t ratio,
        uint32_t pos0,
        uint32_t n_comp,
        uint32_t replay) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t c = blockIdx.y;
    if (d >= head_dim || c >= n_comp) return;
    uint32_t coff = ratio == 4u ? 2u : 1u;
    uint32_t width = coff * head_dim;
    float vals[DS4_ROCM_COMPRESSOR_MAX_RATIO];
    float scores[DS4_ROCM_COMPRESSOR_MAX_RATIO];
    float max_s = -INFINITY;
    uint32_t n_cand = 0;
    if (ratio == 4u) {
        if (replay && c == 0) {
            for (uint32_t r = 0; r < 4; r++) {
                vals[n_cand] = state_kv[(uint64_t)r * width + d];
                scores[n_cand] = state_score[(uint64_t)r * width + d];
                max_s = fmaxf(max_s, scores[n_cand++]);
            }
        } else if (c > 0) {
            uint32_t base = (c - 1u) * ratio;
            for (uint32_t r = 0; r < 4; r++) {
                uint32_t t = base + r;
                float ape = model_ape_value_dev(model_map, ape_offset, ape_type, width, (pos0 + t) % ratio, d);
                vals[n_cand] = kv[(uint64_t)t * width + d];
                scores[n_cand] = sc[(uint64_t)t * width + d] + ape;
                max_s = fmaxf(max_s, scores[n_cand++]);
            }
        }
        uint32_t base = c * ratio;
        for (uint32_t r = 0; r < 4; r++) {
            uint32_t t = base + r;
            float ape = model_ape_value_dev(model_map, ape_offset, ape_type, width, (pos0 + t) % ratio, head_dim + d);
            vals[n_cand] = kv[(uint64_t)t * width + head_dim + d];
            scores[n_cand] = sc[(uint64_t)t * width + head_dim + d] + ape;
            max_s = fmaxf(max_s, scores[n_cand++]);
        }
    } else {
        uint32_t base = c * ratio;
        for (uint32_t r = 0; r < ratio; r++) {
            uint32_t t = base + r;
            float ape = model_ape_value_dev(model_map, ape_offset, ape_type, width, (pos0 + t) % ratio, d);
            vals[n_cand] = kv[(uint64_t)t * width + d];
            scores[n_cand] = sc[(uint64_t)t * width + d] + ape;
            max_s = fmaxf(max_s, scores[n_cand++]);
        }
    }
    float den = 0.0f, acc = 0.0f;
    for (uint32_t i = 0; i < n_cand; i++) {
        float w = expf(scores[i] - max_s);
        den += w;
        acc += vals[i] * w;
    }
    comp[(uint64_t)c * head_dim + d] = den != 0.0f ? acc / den : 0.0f;
}

/* Score-softmax pool of one dimension over the compressor state window. */
__device__ static float compressor_pool_dim(const float *state_kv, const float *state_score,
                                            uint32_t d, uint32_t head_dim, uint32_t ratio) {
    uint32_t coff = ratio == 4u ? 2u : 1u;
    uint32_t width = coff * head_dim;
    float vals[DS4_ROCM_COMPRESSOR_MAX_RATIO];
    float scores[DS4_ROCM_COMPRESSOR_MAX_RATIO];
    float max_s = -INFINITY;
    uint32_t n_cand = 0;
    if (ratio == 4u) {
        for (uint32_t r = 0; r < 4; r++) {
            vals[n_cand] = state_kv[(uint64_t)r * width + d];
            scores[n_cand] = state_score[(uint64_t)r * width + d];
            max_s = fmaxf(max_s, scores[n_cand++]);
        }
        for (uint32_t r = 0; r < 4; r++) {
            vals[n_cand] = state_kv[(uint64_t)(ratio + r) * width + head_dim + d];
            scores[n_cand] = state_score[(uint64_t)(ratio + r) * width + head_dim + d];
            max_s = fmaxf(max_s, scores[n_cand++]);
        }
    } else {
        for (uint32_t r = 0; r < ratio; r++) {
            vals[n_cand] = state_kv[(uint64_t)r * width + d];
            scores[n_cand] = state_score[(uint64_t)r * width + d];
            max_s = fmaxf(max_s, scores[n_cand++]);
        }
    }
    float den = 0.0f, acc = 0.0f;
    for (uint32_t i = 0; i < n_cand; i++) {
        float w = expf(scores[i] - max_s);
        den += w;
        acc += vals[i] * w;
    }
    return den != 0.0f ? acc / den : 0.0f;
}

__global__ static void compressor_update_pool_kernel(
        float *row,
        const float *state_kv,
        const float *state_score,
        uint32_t head_dim,
        uint32_t ratio) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    row[d] = compressor_pool_dim(state_kv, state_score, d, head_dim, ratio);
}

__global__ static void compressor_shift_ratio4_kernel(float *state_kv, float *state_score, uint32_t width) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t half = 4ull * width;
    if (i >= half) return;
    float v = state_kv[half + i];
    float s = state_score[half + i];
    state_kv[i] = v;
    state_score[i] = s;
    state_kv[half + i] = v;
    state_score[half + i] = s;
}

/* One compressor of a single-token decode step. A non-null mirror also gets
 * the F16 copy of an FP8-rounded row. */
struct ds4_compressor_decode_job {
    const float *kv;
    const float *sc;
    float *state_kv;
    float *state_score;
    float *comp_row;
    __half *comp_mirror;
    const void *ape;
    const float *norm_w;
    uint32_t ape_type;
    uint32_t head_dim;
    uint32_t qat;
};

/* Single-token compressor update, one block per job: store this token's
 * kv/score into the state and, on the token that completes a window, pool it,
 * RMS-normalize, rotate the tail, round the row (FP8 for attention rows, the
 * Hadamard FP4 QAT for indexer rows) and shift the ratio-4 state. Each step
 * repeats its standalone kernel's per-element arithmetic. */
__global__ static void compressor_decode_kernel(ds4_compressor_decode_job job0,
                                                ds4_compressor_decode_job job1,
                                                uint32_t ratio, uint32_t pos, uint32_t emit,
                                                ds4_rope_tail_args rope, float rms_eps) {
    const ds4_compressor_decode_job &job = blockIdx.x == 0u ? job0 : job1;
    const uint32_t tid = threadIdx.x;
    const uint32_t head_dim = job.head_dim;
    const uint32_t width = (ratio == 4u ? 2u : 1u) * head_dim;
    const uint32_t pos_mod = pos % ratio;
    const uint32_t dst_row = ratio == 4u ? ratio + pos_mod : pos_mod;
    for (uint32_t j = tid; j < width; j += blockDim.x) {
        job.state_kv[(uint64_t)dst_row * width + j] = job.kv[j];
        job.state_score[(uint64_t)dst_row * width + j] =
            job.sc[j] + model_ape_value_dev(job.ape, 0, job.ape_type, width, pos_mod, j);
    }
    if (!emit) return;
    __syncthreads();
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        job.comp_row[d] = compressor_pool_dim(job.state_kv, job.state_score, d, head_dim, ratio);
    }
    __syncthreads();
    __shared__ float scratch[256];
    rms_norm_weight_row(job.comp_row, job.comp_row, job.norm_w, head_dim, rms_eps, scratch);
    __syncthreads();
    if (tid < rope.n_rot / 2u) {
        rope_tail_rotate_pair(job.comp_row + head_dim - rope.n_rot, tid, pos + 1u - ratio, rope);
    }
    __syncthreads();
    if (job.qat) {
        __shared__ float absbuf[128];
        indexer_hadamard_fp4_row(job.comp_row, tid, scratch, absbuf);
    } else {
        const uint32_t n_nope = head_dim - rope.n_rot;
        const uint32_t groups = job.comp_mirror ? head_dim / 64u : n_nope / 64u;
        for (uint32_t g0 = 0; g0 < groups; g0 += blockDim.x / 64u) {
            __syncthreads();
            const uint32_t d = g0 * 64u + tid;
            const bool own = d < groups * 64u;
            float v = own ? job.comp_row[d] : 0.0f;
            const float scale = dsv4_fp8_kv_group_scale(
                    scratch + (tid & ~63u), tid & 63u, own && d < n_nope ? fabsf(v) : 0.0f);
            if (own && d < n_nope) {
                v = dsv4_fp8_kv_round(v, scale);
                job.comp_row[d] = v;
            }
            if (own && job.comp_mirror) job.comp_mirror[d] = __float2half(v);
        }
    }
    if (ratio != 4u) return;
    __syncthreads();
    for (uint32_t i = tid; i < 4u * width; i += blockDim.x) {
        const float v = job.state_kv[4u * width + i];
        const float s = job.state_score[4u * width + i];
        job.state_kv[i] = v;
        job.state_score[i] = s;
        job.state_kv[4u * width + i] = v;
        job.state_score[4u * width + i] = s;
    }
}

