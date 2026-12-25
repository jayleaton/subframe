/*
 * qwen35b_kernels_math.cuh — Core BF16/FP32 math, vectorized GEMV, grouped
 * RMSNorm, Hyper-Connections, PLE dilated conv1d, and 2-stage deterministic
 * logits argmax + top-K + exact FP32 LSE reduction kernels.
 */
#ifndef QWEN35B_KERNELS_MATH_CUH
#define QWEN35B_KERNELS_MATH_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifndef QWEN_TOPK_MAX
#define QWEN_TOPK_MAX       64u
#endif
#define QWEN_LOGITS_BLOCKS  512u

struct QwenStepMeta {
    uint32_t slot_ids[16];
    uint32_t pos[16];
    uint32_t token_ids[16];
    uint32_t num_slots;
    uint32_t top_k;
    uint32_t return_topk;
    uint32_t _pad0;
};

__device__ __forceinline__ float q_bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 q_f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float q_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q_silu(float x) {
    return x * q_sigmoid(x);
}

__device__ __forceinline__ float q_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q_block_sum(float v, float *smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = q_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = q_warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

/* Gather embed_tokens[tok] and repeat hc_count=4 times into H[t, 8192]. */
__global__ void k_embed_repeat_prefill(
    const __nv_bfloat16 *__restrict__ embed_w,
    const uint32_t *__restrict__ tokens,
    __nv_bfloat16 *__restrict__ out_h,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t hc_count,
    uint32_t vocab_size
) {
    uint32_t t = blockIdx.y;
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tokens || j >= hidden_size) return;
    uint32_t tok = tokens[t];
    if (tok >= vocab_size) tok = 0u;
    __nv_bfloat16 val = embed_w[(size_t)tok * hidden_size + j];
    __nv_bfloat16 *dst = out_h + (size_t)t * (hidden_size * hc_count);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[(size_t)s * hidden_size + j] = val;
    }
}

__global__ void k_embed_repeat_decode(
    const __nv_bfloat16 *__restrict__ embed_w,
    const QwenStepMeta *__restrict__ meta,
    __nv_bfloat16 *__restrict__ out_h,
    uint32_t hidden_size,
    uint32_t hc_count,
    uint32_t vocab_size
) {
    uint32_t b = blockIdx.y;
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= meta->num_slots || j >= hidden_size) return;
    uint32_t tok = meta->token_ids[b];
    if (tok >= vocab_size) tok = 0u;
    __nv_bfloat16 val = embed_w[(size_t)tok * hidden_size + j];
    __nv_bfloat16 *dst = out_h + (size_t)b * (hidden_size * hc_count);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[(size_t)s * hidden_size + j] = val;
    }
}

/* Vectorized BF16 GEMV (uint4 = 8 BF16s/load), 1 warp per output row, 4 warps/block. */
__global__ void k_gemv_bf16(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ w,
    __nv_bfloat16 *__restrict__ y,
    uint32_t T,
    uint32_t N,
    uint32_t K
) {
    uint32_t b = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4u + warp;
    if (b >= T || row >= N) return;

    const __nv_bfloat16 *xr = x + (size_t)b * K;
    const __nv_bfloat16 *wr = w + (size_t)row * K;
    float acc = 0.0f;

    uint32_t k8 = K >> 3;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(xr);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(wr);
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
        const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __bfloat1622float2(xb[p]);
            float2 wf = __bfloat1622float2(wb[p]);
            acc += xf.x * wf.x + xf.y * wf.y;
        }
    }
    for (uint32_t k = (k8 << 3) + lane; k < K; k += 32u) {
        acc += q_bf16_to_f32(xr[k]) * q_bf16_to_f32(wr[k]);
    }
    acc = q_warp_sum(acc);
    if (lane == 0u) {
        y[(size_t)b * N + row] = q_f32_to_bf16(acc);
    }
}

/* Vectorized BF16 GEMV writing FP32 output (for lm_head and router). */
__global__ void k_gemv_bf16_f32(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ y,
    uint32_t T,
    uint32_t N,
    uint32_t K
) {
    uint32_t b = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4u + warp;
    if (b >= T || row >= N) return;

    const __nv_bfloat16 *xr = x + (size_t)b * K;
    const __nv_bfloat16 *wr = w + (size_t)row * K;
    float acc = 0.0f;
    uint32_t k8 = K >> 3;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(xr);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(wr);
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
        const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __bfloat1622float2(xb[p]);
            float2 wf = __bfloat1622float2(wb[p]);
            acc += xf.x * wf.x + xf.y * wf.y;
        }
    }
    acc = q_warp_sum(acc);
    if (lane == 0u) {
        y[(size_t)b * N + row] = acc;
    }
}

/* Grouped RMSNorm with (1.0 + weight) scaling in FP32. Grid=(groups, T), Block=256. */
__global__ void k_grouped_rmsnorm_1pw(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ w,
    __nv_bfloat16 *__restrict__ y,
    uint32_t T,
    uint32_t groups,
    uint32_t group_dim,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (g >= groups || t >= T) return;
    __shared__ float smem[32];
    size_t row_off = ((size_t)t * groups + g) * group_dim;
    size_t w_off = (size_t)g * group_dim;
    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < group_dim; d += blockDim.x) {
        float v = q_bf16_to_f32(x[row_off + d]);
        sq += v * v;
    }
    float total = q_block_sum(sq, smem);
    float inv = rsqrtf(total / (float)group_dim + eps);
    for (uint32_t d = threadIdx.x; d < group_dim; d += blockDim.x) {
        float v = q_bf16_to_f32(x[row_off + d]) * inv;
        float sc = 1.0f + q_bf16_to_f32(w[w_off + d]);
        y[row_off + d] = q_f32_to_bf16(v * sc);
    }
}

/* Hyper-connection down projection post-op: d = silu(d / hc_count). */
__global__ void k_hc_down_silu(__nv_bfloat16 *__restrict__ d, uint32_t n, float inv_hc) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d[i] = q_f32_to_bf16(q_silu(q_bf16_to_f32(d[i]) * inv_hc));
    }
}

/* Hyper-connection mix: mixed[t, j] = mean_s(sigmoid(u_raw[t, s, j]) * hn[t, s, j]). */
__global__ void k_hc_mix(
    const __nv_bfloat16 *__restrict__ hn,
    const __nv_bfloat16 *__restrict__ u_raw,
    __nv_bfloat16 *__restrict__ mixed,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    uint32_t t = blockIdx.y;
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || j >= hidden_size) return;
    size_t base = (size_t)t * (hidden_size * hc_count);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        size_t idx = base + (size_t)s * hidden_size + j;
        acc += q_sigmoid(q_bf16_to_f32(u_raw[idx])) * q_bf16_to_f32(hn[idx]);
    }
    mixed[(size_t)t * hidden_size + j] = q_f32_to_bf16(acc / (float)hc_count);
}

/* Hyper-connection inject: H[t, s, j] += block_out[t, j] * (2 * sigmoid(inj_raw[t, s] / hc_count)). */
__global__ void k_hc_inject(
    __nv_bfloat16 *__restrict__ h,
    const __nv_bfloat16 *__restrict__ block_out,
    const __nv_bfloat16 *__restrict__ inj_raw,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    uint32_t t = blockIdx.y;
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || j >= hidden_size) return;
    float bo = q_bf16_to_f32(block_out[(size_t)t * hidden_size + j]);
    size_t hbase = (size_t)t * (hidden_size * hc_count);
    float inv_hc = 1.0f / (float)hc_count;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        float w = 2.0f * q_sigmoid(q_bf16_to_f32(inj_raw[(size_t)t * hc_count + s]) * inv_hc);
        size_t idx = hbase + (size_t)s * hidden_size + j;
        h[idx] = q_f32_to_bf16(q_bf16_to_f32(h[idx]) + bo * w);
    }
}

/* PLE gate: gv[t, s, d] = sigmoid(sqrt(max(|dot|, 1e-6)) * sign(dot)) * val[t, d]. */
__global__ void k_ple_gate(
    const __nv_bfloat16 *__restrict__ key_n,
    const __nv_bfloat16 *__restrict__ q_n,
    const __nv_bfloat16 *__restrict__ val,
    __nv_bfloat16 *__restrict__ gv,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t hc_count
) {
    uint32_t s = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (s >= hc_count || t >= T) return;
    __shared__ float smem[32];
    size_t base = ((size_t)t * hc_count + s) * hidden_size;
    float dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        dot += q_bf16_to_f32(key_n[base + d]) * q_bf16_to_f32(q_n[base + d]);
    }
    dot = q_block_sum(dot, smem) * rsqrtf((float)hidden_size);
    float sg = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    float g = q_sigmoid(sqrtf(fmaxf(fabsf(dot), 1e-6f)) * sg);
    const __nv_bfloat16 *vr = val + (size_t)t * hidden_size;
    for (uint32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        gv[base + d] = q_f32_to_bf16(g * q_bf16_to_f32(vr[d]));
    }
}

/* PLE dilated causal conv1d (k=4, d=3, state_len=9) + SiLU + add gv into H (decode, graph-safe). */
__global__ void k_ple_conv_add_decode(
    __nv_bfloat16 *__restrict__ h,
    const __nv_bfloat16 *__restrict__ gv,
    const __nv_bfloat16 *__restrict__ gv_n,
    const __nv_bfloat16 *__restrict__ conv_w,
    __nv_bfloat16 *__restrict__ ple_conv_pool,
    const QwenStepMeta *__restrict__ meta,
    uint32_t hc_dim
) {
    uint32_t b = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= meta->num_slots || c >= hc_dim) return;
    uint32_t slot = meta->slot_ids[b];
    __nv_bfloat16 *st = ple_conv_pool + (size_t)slot * 9u * hc_dim;
    float x_cur = q_bf16_to_f32(gv_n[(size_t)b * hc_dim + c]);
    float s0 = q_bf16_to_f32(st[0u * hc_dim + c]);
    float s3 = q_bf16_to_f32(st[3u * hc_dim + c]);
    float s6 = q_bf16_to_f32(st[6u * hc_dim + c]);
    float acc = s0 * q_bf16_to_f32(conv_w[(size_t)c * 4u + 0u])
              + s3 * q_bf16_to_f32(conv_w[(size_t)c * 4u + 1u])
              + s6 * q_bf16_to_f32(conv_w[(size_t)c * 4u + 2u])
              + x_cur * q_bf16_to_f32(conv_w[(size_t)c * 4u + 3u]);
    for (uint32_t i = 0u; i < 8u; ++i) {
        st[(size_t)i * hc_dim + c] = st[(size_t)(i + 1u) * hc_dim + c];
    }
    st[8u * hc_dim + c] = q_f32_to_bf16(x_cur);
    size_t idx = (size_t)b * hc_dim + c;
    h[idx] = q_f32_to_bf16(q_bf16_to_f32(h[idx]) + q_bf16_to_f32(gv[idx]) + q_silu(acc));
}

/* PLE dilated causal conv1d + SiLU + add gv into H for single-slot prefill (T tokens). */
__global__ void k_ple_conv_add_prefill(
    __nv_bfloat16 *__restrict__ h,
    const __nv_bfloat16 *__restrict__ gv,
    const __nv_bfloat16 *__restrict__ gv_n,
    const __nv_bfloat16 *__restrict__ conv_w,
    __nv_bfloat16 *__restrict__ ple_conv_slot,
    uint32_t T,
    uint32_t hc_dim
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float w0 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 0u]);
    float w1 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 1u]);
    float w2 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 2u]);
    float w3 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 3u]);
    float hist[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        hist[i] = q_bf16_to_f32(ple_conv_slot[(size_t)i * hc_dim + c]);
    }
    for (uint32_t t = 0u; t < T; ++t) {
        size_t idx = (size_t)t * hc_dim + c;
        float x = q_bf16_to_f32(gv_n[idx]);
        float acc = hist[0] * w0 + hist[3] * w1 + hist[6] * w2 + x * w3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[i] = hist[i + 1];
        hist[8] = x;
        h[idx] = q_f32_to_bf16(q_bf16_to_f32(h[idx]) + q_bf16_to_f32(gv[idx]) + q_silu(acc));
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        ple_conv_slot[(size_t)i * hc_dim + c] = q_f32_to_bf16(hist[i]);
    }
}

/* Deterministic 2-stage logits reduction: argmax + exact FP32 LSE + sorted top-K (K <= 64). */
__global__ void k_logits_stage1(
    const float *__restrict__ logits,
    float *__restrict__ part_max,
    float *__restrict__ part_sum,
    uint32_t *__restrict__ part_arg,
    uint32_t T,
    uint32_t V
) {
    uint32_t b = blockIdx.y;
    uint32_t blk = blockIdx.x;
    if (b >= T) return;
    __shared__ float smax[256];
    __shared__ uint32_t sarg[256];
    __shared__ float ssum[256];

    uint32_t chunk = (V + QWEN_LOGITS_BLOCKS - 1u) / QWEN_LOGITS_BLOCKS;
    uint32_t start = blk * chunk;
    uint32_t end = min(V, start + chunk);
    const float *row = logits + (size_t)b * V;

    float lmax = -3.402823466e+38f;
    uint32_t larg = 0u;
    for (uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = row[i];
        if (v > lmax || (v == lmax && i < larg)) {
            lmax = v;
            larg = i;
        }
    }
    smax[threadIdx.x] = lmax;
    sarg[threadIdx.x] = larg;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = smax[threadIdx.x + s];
            uint32_t oa = sarg[threadIdx.x + s];
            if (ov > smax[threadIdx.x] || (ov == smax[threadIdx.x] && oa < sarg[threadIdx.x])) {
                smax[threadIdx.x] = ov;
                sarg[threadIdx.x] = oa;
            }
        }
        __syncthreads();
    }
    float bmax = smax[0];
    float lsum = 0.0f;
    for (uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        lsum += expf(row[i] - bmax);
    }
    ssum[threadIdx.x] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        size_t o = (size_t)b * QWEN_LOGITS_BLOCKS + blk;
        part_max[o] = bmax;
        part_sum[o] = ssum[0];
        part_arg[o] = sarg[0];
    }
}

__global__ void k_logits_stage2(
    const float *__restrict__ logits,
    const float *__restrict__ part_max,
    const float *__restrict__ part_sum,
    const uint32_t *__restrict__ part_arg,
    uint32_t *__restrict__ out_tokens,
    uint32_t *__restrict__ out_top_ids,
    float *__restrict__ out_top_logits,
    float *__restrict__ out_row_lse,
    uint32_t T,
    uint32_t V,
    uint32_t top_k,
    uint32_t return_topk
) {
    uint32_t b = blockIdx.x;
    if (b >= T) return;
    __shared__ float smax[256];
    __shared__ uint32_t sarg[256];
    __shared__ float ssum[256];

    size_t po = (size_t)b * QWEN_LOGITS_BLOCKS;
    float lmax = -3.402823466e+38f;
    uint32_t larg = 0u;
    for (uint32_t i = threadIdx.x; i < QWEN_LOGITS_BLOCKS; i += blockDim.x) {
        float v = part_max[po + i];
        uint32_t a = part_arg[po + i];
        if (v > lmax || (v == lmax && a < larg)) {
            lmax = v;
            larg = a;
        }
    }
    smax[threadIdx.x] = lmax;
    sarg[threadIdx.x] = larg;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = smax[threadIdx.x + s];
            uint32_t oa = sarg[threadIdx.x + s];
            if (ov > smax[threadIdx.x] || (ov == smax[threadIdx.x] && oa < sarg[threadIdx.x])) {
                smax[threadIdx.x] = ov;
                sarg[threadIdx.x] = oa;
            }
        }
        __syncthreads();
    }
    float gmax = smax[0];
    uint32_t garg = sarg[0];
    float lsum = 0.0f;
    for (uint32_t i = threadIdx.x; i < QWEN_LOGITS_BLOCKS; i += blockDim.x) {
        lsum += part_sum[po + i] * expf(part_max[po + i] - gmax);
    }
    ssum[threadIdx.x] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_tokens[b] = garg;
        if (out_row_lse != NULL) {
            out_row_lse[b] = gmax + logf(ssum[0]);
        }
    }
    if (return_topk == 0u || top_k == 0u || out_top_ids == NULL || out_top_logits == NULL) {
        return;
    }

    /* Deterministic exact top-K extraction via K iterative max passes over V (K <= 64). */
    const float *row = logits + (size_t)b * V;
    uint32_t k_eff = min(top_k, min(V, QWEN_TOPK_MAX));
    __shared__ uint32_t chosen_ids[QWEN_TOPK_MAX];
    if (threadIdx.x == 0u) {
        chosen_ids[0] = garg;
        out_top_ids[(size_t)b * top_k + 0u] = garg;
        out_top_logits[(size_t)b * top_k + 0u] = gmax;
    }
    __syncthreads();
    for (uint32_t r = 1u; r < k_eff; ++r) {
        float best_v = -3.402823466e+38f;
        uint32_t best_id = V;
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_id)) {
                bool taken = false;
                for (uint32_t p = 0u; p < r; ++p) {
                    if (chosen_ids[p] == i) {
                        taken = true;
                        break;
                    }
                }
                if (!taken) {
                    best_v = v;
                    best_id = i;
                }
            }
        }
        smax[threadIdx.x] = best_v;
        sarg[threadIdx.x] = best_id;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (threadIdx.x < s) {
                float ov = smax[threadIdx.x + s];
                uint32_t oa = sarg[threadIdx.x + s];
                if (ov > smax[threadIdx.x] || (ov == smax[threadIdx.x] && oa < sarg[threadIdx.x])) {
                    smax[threadIdx.x] = ov;
                    sarg[threadIdx.x] = oa;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            chosen_ids[r] = sarg[0];
            out_top_ids[(size_t)b * top_k + r] = sarg[0];
            out_top_logits[(size_t)b * top_k + r] = smax[0];
        }
        __syncthreads();
    }
}

#endif /* QWEN35B_KERNELS_MATH_CUH */
