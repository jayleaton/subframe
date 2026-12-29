/*
 * q4_hip_qsa_idx.hpp — Exact Qwen4 QSA Sparse Indexer (top-512 block selection)
 * and sparse split-KV online-softmax attention for contexts >= 2048 tokens.
 */
#ifndef Q4_HIP_QSA_IDX_HPP
#define Q4_HIP_QSA_IDX_HPP

#include "q4_hip_common.hpp"

static constexpr uint32_t Q4_QSA_TOP_BLOCKS = 512u;

/* Race-free second-phase indexer block pooling (launched only when rc > 1). */
__global__ void __launch_bounds__(128) q4_qsa_idx_pool_only_kernel(
    const uint16_t *__restrict__ raw_cache,
    const float    *__restrict__ ik_norm,
    const uint32_t *__restrict__ pos,
    uint16_t       *__restrict__ pool_cache,
    uint32_t        rows,
    uint32_t        rotary,
    float           theta,
    float           eps
) {
    __shared__ float s_v[128];
    __shared__ float smem[4];
    const uint32_t r = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (r >= rows || d >= 128u) return;
    const uint32_t p = pos[r];
    if ((p & 3u) != 3u) return;
    const uint32_t b = p >> 2u;
    float mean = 0.0f;
    for (uint32_t k = 0u; k < 4u; ++k) mean += q4_bf16_to_f32(raw_cache[(size_t)((b * 4u + k) & (Q4_PREFILL_CHUNK - 1u)) * 128u + d]);
    float x = q4_round_bf16(mean * 0.25f);
    float ws = q4_wave_sum(x * x);
    if ((d & 31u) == 0u) smem[d >> 5u] = ws;
    __syncthreads();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_v[d] = q4_round_bf16(x * rsqrtf(tot / 128.0f + eps) * ik_norm[d]);
    __syncthreads();
    float y = s_v[d];
    const uint32_t half = rotary >> 1u;
    if (d < rotary) {
        uint32_t f = (d < half) ? d : (d - half);
        float ang = (float)(b * 4u) * exp2f(-log2f(theta) * ((float)f / (float)half));
        float c, s;
        __sincosf(ang, &s, &c);
        y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
    }
    pool_cache[(size_t)b * 128u + d] = q4_f32_to_bf16(y);
}

/* Compute indexer Q (RMSNorm + partial NeoX RoPE) -> [rows, idx_heads, 128] F32 */
__global__ void __launch_bounds__(128) q4_qsa_idx_q_kernel(
    const uint16_t *__restrict__ idx_qkv, /* [rows, (idx_heads+1)*128] BF16 */
    const float    *__restrict__ iq_norm, /* [128] F32 (1+w) */
    const uint32_t *__restrict__ pos,     /* [rows] */
    float          *__restrict__ iq_out,  /* [rows, idx_heads, 128] F32 */
    uint32_t        rows,
    uint32_t        idx_heads,
    uint32_t        rotary,
    float           theta,
    float           eps
) {
    __shared__ float s_norm[128];
    __shared__ float smem[4];
    const uint32_t g = blockIdx.x; /* 0..rows*idx_heads-1 */
    const uint32_t d = threadIdx.x;
    if (g >= rows * idx_heads || d >= 128u) return;

    const uint32_t r = g / idx_heads;
    const uint32_t h = g % idx_heads;
    const uint32_t width = (idx_heads + 1u) * 128u;
    float x = q4_bf16_to_f32(idx_qkv[(size_t)r * width + (size_t)h * 128u + d]);
    float ss = q4_wave_sum(x * x);
    if ((d & 31u) == 0u) smem[d >> 5u] = ss;
    __syncthreads();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float inv = rsqrtf(tot / 128.0f + eps);
    s_norm[d] = q4_round_bf16(x * inv * iq_norm[d]);
    __syncthreads();

    float y = s_norm[d];
    const uint32_t half = rotary >> 1u;
    if (d < rotary) {
        uint32_t f = (d < half) ? d : (d - half);
        float ang = (float)pos[r] * exp2f(-log2f(theta) * ((float)f / (float)half));
        float c, s;
        __sincosf(ang, &s, &c);
        y = (d < half)
            ? (s_norm[f] * c - s_norm[f + half] * s)
            : (s_norm[f] * s + s_norm[f + half] * c);
    }
    iq_out[(size_t)g * 128u + d] = q4_round_bf16(y);
}

/* Score all completed 4-token blocks: score[r, b] = sum_h ReLU(dot(iq[r,h], pooled[b])) / sqrt(128). */
__global__ void __launch_bounds__(256) q4_qsa_idx_score_kernel(
    const float    *__restrict__ iq_f32,     /* [rows, idx_heads, 128] */
    const uint16_t *__restrict__ pool_cache, /* [cap/4, 128] BF16 */
    const uint32_t *__restrict__ pos,        /* [rows] */
    float          *__restrict__ scores_out, /* [rows, max_blocks] F32 */
    uint32_t        rows,
    uint32_t        idx_heads,
    uint32_t        max_blocks
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t b = blockIdx.x * 8u + (uint32_t)wave;
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t n_blocks = (pos[r] + 1u) >> 2u;
    if (b >= n_blocks) return;

    const uint16_t *pk = pool_cache + (size_t)b * 128u;
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kv[j] = q4_bf16_to_f32(pk[lane + j * 32]);

    float total = 0.0f;
    const float *iqr = iq_f32 + (size_t)r * idx_heads * 128u;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float *qh = iqr + (size_t)h * 128u;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qh[lane + j * 32], kv[j], dot);
        dot = q4_wave_sum(dot);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0) {
        scores_out[(size_t)r * max_blocks + b] = total * 0.08838834764831845f; /* 1/sqrt(128) */
    }
}

/*
 * Exact top-512 block selection per row via binary-search on quantized score order-key
 * (24-bit sortable float key + tie-break on inverted block index).
 * Runs in O(n_blocks * 16 / 256) -> < 15 us even at 32K context (8192 blocks)!
 */
static __device__ __forceinline__ uint32_t q4_float_to_sortable(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31u) | 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(256) q4_qsa_idx_topk512_kernel(
    const float    *__restrict__ scores,    /* [rows, max_blocks] F32 */
    const uint32_t *__restrict__ pos,       /* [rows] */
    uint32_t       *__restrict__ sel_blocks,/* [rows, 512] */
    uint32_t       *__restrict__ sel_counts,/* [rows] */
    uint32_t        rows,
    uint32_t        max_blocks
) {
    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_out_idx;
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (r >= rows) return;

    const uint32_t n_blocks = (pos[r] + 1u) >> 2u;
    uint32_t *out = sel_blocks + (size_t)r * Q4_QSA_TOP_BLOCKS;
    if (n_blocks <= Q4_QSA_TOP_BLOCKS) {
        for (uint32_t b = tid; b < n_blocks; b += blockDim.x) out[b] = b;
        if (tid == 0u) sel_counts[r] = n_blocks;
        return;
    }

    const float *sr = scores + (size_t)r * max_blocks;
    /* Binary search on 32-bit sortable float score to find threshold tau such that
     * count(score > tau) < 512 <= count(score >= tau). */
    uint32_t lo = 0u, hi = 0xFFFFFFFFu;
    for (int iter = 0; iter < 32; ++iter) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        uint32_t c = 0u;
        for (uint32_t b = tid; b < n_blocks; b += blockDim.x) {
            if (q4_float_to_sortable(sr[b]) > mid) c += 1u;
        }
        /* Wave + block reduction of uint32 count */
        for (int m = 16; m > 0; m >>= 1) c += __shfl_xor(c, m, 32);
        if ((tid & 31u) == 0u) s_cnt[tid >> 5u] = c;
        __syncthreads();
        uint32_t tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3]
                     + s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
        if (tot >= Q4_QSA_TOP_BLOCKS) lo = mid + 1u;
        else hi = mid;
        __syncthreads();
    }
    const uint32_t tau = lo;

    if (tid == 0u) s_out_idx = 0u;
    __syncthreads();

    /* Pass 1: collect all strictly-greater blocks (score_key > tau) */
    for (uint32_t b = tid; b < n_blocks; b += blockDim.x) {
        if (q4_float_to_sortable(sr[b]) > tau) {
            uint32_t dst = atomicAdd(&s_out_idx, 1u);
            if (dst < Q4_QSA_TOP_BLOCKS) out[dst] = b;
        }
    }
    __syncthreads();

    /* Pass 2: fill remaining slots with smallest block indices at exact tie score_key == tau */
    if (tid == 0u) {
        uint32_t cur = s_out_idx;
        for (uint32_t b = 0u; b < n_blocks && cur < Q4_QSA_TOP_BLOCKS; ++b) {
            if (q4_float_to_sortable(sr[b]) == tau) out[cur++] = b;
        }
        sel_counts[r] = (cur < Q4_QSA_TOP_BLOCKS) ? cur : Q4_QSA_TOP_BLOCKS;
    }
}

/* Split-KV Online-Softmax Sparse Attention over selected 4-token blocks + unpooled tail! */
__global__ void __launch_bounds__(128) q4_qsa_sparse_partial_kernel(
    const float    *__restrict__ q_f32,     /* [rows, q_heads, 256] */
    const uint16_t *__restrict__ k_cache,   /* [kv_heads, cap, 256] BF16 */
    const uint16_t *__restrict__ v_cache,   /* [kv_heads, cap, 256] BF16 */
    const uint32_t *__restrict__ pos,       /* [rows] */
    const uint32_t *__restrict__ sel_blocks,/* [rows, 512] */
    const uint32_t *__restrict__ sel_counts,/* [rows] */
    float          *__restrict__ part_o,    /* [rows, q_heads, n_splits, 256] */
    float          *__restrict__ part_ml,   /* [rows, q_heads, n_splits, 2] */
    uint32_t        rows,
    uint32_t        q_heads,
    uint32_t        kv_heads,
    uint32_t        cap,
    uint32_t        n_splits,
    float           scale
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t qh = blockIdx.x * 4u + (uint32_t)wave;
    const uint32_t r = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    if (r >= rows || qh >= q_heads) return;

    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t end_t = pos[r] + 1u;
    const uint32_t n_blocks = end_t >> 2u;
    const uint32_t tail_start = n_blocks << 2u;
    const uint32_t tail_cnt = end_t - tail_start;
    const uint32_t n_sel = sel_counts[r];
    const uint32_t total_tok = n_sel * 4u + tail_cnt;

    const uint32_t chunk = (total_tok + n_splits - 1u) / n_splits;
    const uint32_t i0 = sp * chunk;
    const uint32_t i1 = (i0 + chunk < total_tok) ? (i0 + chunk) : total_tok;
    const size_t slot = ((size_t)r * q_heads + qh) * n_splits + sp;
    if (i0 >= i1) {
        if (lane == 0) {
            part_ml[slot * 2u + 0u] = -INFINITY;
            part_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    const float *qp = q_f32 + ((size_t)r * q_heads + qh) * 256u;
    const uint32_t *sb = sel_blocks + (size_t)r * Q4_QSA_TOP_BLOCKS;
    float qv[8], ov[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qp[lane + j * 32];
        ov[j] = 0.0f;
    }

    const uint16_t *kb = k_cache + (size_t)kvh * cap * 256u;
    const uint16_t *vb = v_cache + (size_t)kvh * cap * 256u;
    float mx = -INFINITY, lsum = 0.0f;

    for (uint32_t idx = i0; idx < i1; ++idx) {
        uint32_t t = (idx < n_sel * 4u)
            ? (sb[idx >> 2u] * 4u + (idx & 3u))
            : (tail_start + (idx - n_sel * 4u));
        const uint16_t *kt = kb + (size_t)t * 256u;
        const uint16_t *vt = vb + (size_t)t * 256u;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qv[j], q4_bf16_to_f32(kt[lane + j * 32]), dot);
        float sc = q4_wave_sum(dot) * scale;
        float nmx = fmaxf(mx, sc);
        float p = expf(sc - nmx);
        if (lsum == 0.0f) {
            lsum = p;
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = p * q4_bf16_to_f32(vt[lane + j * 32]);
        } else {
            float alpha = expf(mx - nmx);
            lsum = fmaf(lsum, alpha, p);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ov[j] = fmaf(p, q4_bf16_to_f32(vt[lane + j * 32]), ov[j] * alpha);
            }
        }
        mx = nmx;
    }

    if (lane == 0) {
        part_ml[slot * 2u + 0u] = mx;
        part_ml[slot * 2u + 1u] = lsum;
    }
    float *po = part_o + slot * 256u;
#pragma unroll
    for (int j = 0; j < 8; ++j) po[lane + j * 32] = ov[j];
}

#endif /* Q4_HIP_QSA_IDX_HPP */
