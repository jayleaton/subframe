/*
 * qwen35b_kernels_moe.cuh — Sparse MoE router (FP32 softmax + top-8 normalized),
 * fused FP8 block-128 / BF16 expert gate+up SiLU, and deterministic atomic-free
 * expert down projection + shared expert gated residual combine.
 */
#ifndef QWEN35B_KERNELS_MOE_CUH
#define QWEN35B_KERNELS_MOE_CUH

#include "qwen35b_kernels_math.cuh"

/* FP32 softmax over 256 experts + deterministic top-8 normalized selection. Grid=(T), Block=256. */
__global__ void k_moe_router_topk(
    const float *__restrict__ router_logits,
    uint32_t *__restrict__ topk_ids,
    float *__restrict__ topk_w,
    uint32_t T,
    uint32_t num_experts,
    uint32_t top_k
) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_p[256];
    __shared__ float smax[256];
    __shared__ uint32_t sarg[256];

    float val = (threadIdx.x < num_experts)
        ? router_logits[(size_t)t * num_experts + threadIdx.x]
        : -3.402823466e+38f;
    smax[threadIdx.x] = val;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
        __syncthreads();
    }
    float rmax = smax[0];
    float ex = (threadIdx.x < num_experts) ? expf(val - rmax) : 0.0f;
    s_p[threadIdx.x] = ex;
    smax[threadIdx.x] = ex;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s) smax[threadIdx.x] += smax[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / smax[0];
    s_p[threadIdx.x] = (threadIdx.x < num_experts) ? (s_p[threadIdx.x] * inv_sum) : -1.0f;
    __syncthreads();

    __shared__ float sel_w[16];
    for (uint32_t r = 0u; r < top_k; ++r) {
        smax[threadIdx.x] = s_p[threadIdx.x];
        sarg[threadIdx.x] = threadIdx.x;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1) {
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
            uint32_t win = sarg[0];
            topk_ids[(size_t)t * top_k + r] = win;
            sel_w[r] = smax[0];
            s_p[win] = -1.0f;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        float wsum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) wsum += sel_w[r];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            topk_w[(size_t)t * top_k + r] = sel_w[r] * inv_w;
        }
    }
}

/* Fused FP8 block-128 (or BF16) routed expert gate+up -> SiLU(gate)*up. Grid=(ceil(I/4), K, T). */
__global__ void k_moe_gate_up_silu(
    const __nv_bfloat16 *__restrict__ x,
    const uint32_t *__restrict__ topk_ids,
    const uint8_t *__restrict__ w_gate_fp8,
    const float *__restrict__ s_gate_f32,
    const uint8_t *__restrict__ w_up_fp8,
    const float *__restrict__ s_up_f32,
    const __nv_bfloat16 *__restrict__ w_gate_bf16,
    const __nv_bfloat16 *__restrict__ w_up_bf16,
    __nv_bfloat16 *__restrict__ inter_out,
    uint32_t T,
    uint32_t top_k,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t is_fp8
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t ks = blockIdx.y;
    uint32_t t = blockIdx.z;
    if (row >= inter_size || ks >= top_k || t >= T) return;

    uint32_t e = topk_ids[(size_t)t * top_k + ks];
    const __nv_bfloat16 *xr = x + (size_t)t * hidden_size;
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if (is_fp8 != 0u) {
        size_t e_off = ((size_t)e * inter_size + row) * hidden_size;
        const uint8_t *wg = w_gate_fp8 + e_off;
        const uint8_t *wu = w_up_fp8 + e_off;
        uint32_t nb_r = inter_size >> 7;
        uint32_t nb_k = hidden_size >> 7;
        size_t s_row = ((size_t)e * nb_r + (row >> 7)) * nb_k;
        for (uint32_t blk = 0u; blk < nb_k; ++blk) {
            float sg = s_gate_f32[s_row + blk];
            float su = s_up_f32[s_row + blk];
            uint32_t k_off = (blk << 7) + (lane << 2);
            const uint2 xv = *reinterpret_cast<const uint2 *>(xr + k_off);
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
            float2 xf0 = __bfloat1622float2(xb[0]);
            float2 xf1 = __bfloat1622float2(xb[1]);
            uint32_t g4 = *reinterpret_cast<const uint32_t *>(wg + k_off);
            uint32_t u4 = *reinterpret_cast<const uint32_t *>(wu + k_off);
            float4 gf = float4(*reinterpret_cast<const __nv_fp8x4_e4m3 *>(&g4));
            float4 uf = float4(*reinterpret_cast<const __nv_fp8x4_e4m3 *>(&u4));
            g_acc += sg * (xf0.x * gf.x + xf0.y * gf.y + xf1.x * gf.z + xf1.y * gf.w);
            u_acc += su * (xf0.x * uf.x + xf0.y * uf.y + xf1.x * uf.z + xf1.y * uf.w);
        }
    } else {
        size_t e_off = ((size_t)e * inter_size + row) * hidden_size;
        const uint4 *x4 = reinterpret_cast<const uint4 *>(xr);
        const uint4 *g4 = reinterpret_cast<const uint4 *>(w_gate_bf16 + e_off);
        const uint4 *u4 = reinterpret_cast<const uint4 *>(w_up_bf16 + e_off);
        uint32_t k8 = hidden_size >> 3;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 xv = x4[i], gv = g4[i], uv = u4[i];
            const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
            const __nv_bfloat162 *gb = reinterpret_cast<const __nv_bfloat162 *>(&gv);
            const __nv_bfloat162 *ub = reinterpret_cast<const __nv_bfloat162 *>(&uv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xb[p]);
                float2 gf = __bfloat1622float2(gb[p]);
                float2 uf = __bfloat1622float2(ub[p]);
                g_acc += xf.x * gf.x + xf.y * gf.y;
                u_acc += xf.x * uf.x + xf.y * uf.y;
            }
        }
    }
    g_acc = q_warp_sum(g_acc);
    u_acc = q_warp_sum(u_acc);
    if (lane == 0u) {
        inter_out[((size_t)t * top_k + ks) * inter_size + row] = q_f32_to_bf16(q_silu(g_acc) * u_acc);
    }
}

/* Shared expert in-place SiLU(gate) * up elementwise op. */
__global__ void k_silu_mul_bf16(
    __nv_bfloat16 *__restrict__ gate,
    const __nv_bfloat16 *__restrict__ up,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gate[i] = q_f32_to_bf16(q_silu(q_bf16_to_f32(gate[i])) * q_bf16_to_f32(up[i]));
    }
}

/* Deterministic atomic-free expert down_proj + top-8 weighted sum + shared expert gated add. */
__global__ void k_moe_down_combine(
    const __nv_bfloat16 *__restrict__ inter,
    const uint32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_w,
    const uint8_t *__restrict__ w_down_fp8,
    const float *__restrict__ s_down_f32,
    const __nv_bfloat16 *__restrict__ w_down_bf16,
    const __nv_bfloat16 *__restrict__ shared_out,
    const __nv_bfloat16 *__restrict__ shared_gate,
    __nv_bfloat16 *__restrict__ out,
    uint32_t T,
    uint32_t top_k,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t is_fp8
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t t = blockIdx.y;
    if (row >= hidden_size || t >= T) return;

    float total = 0.0f;
    uint32_t nb_r = hidden_size >> 7;
    uint32_t nb_k = inter_size >> 7;

    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        uint32_t e = topk_ids[(size_t)t * top_k + ks];
        float ew = topk_w[(size_t)t * top_k + ks];
        const __nv_bfloat16 *ir = inter + ((size_t)t * top_k + ks) * inter_size;
        float acc = 0.0f;
        if (is_fp8 != 0u) {
            const uint8_t *wd = w_down_fp8 + ((size_t)e * hidden_size + row) * inter_size;
            size_t s_row = ((size_t)e * nb_r + (row >> 7)) * nb_k;
            for (uint32_t blk = 0u; blk < nb_k; ++blk) {
                float sd = s_down_f32[s_row + blk];
                uint32_t k_off = (blk << 7) + (lane << 2);
                const uint2 iv = *reinterpret_cast<const uint2 *>(ir + k_off);
                const __nv_bfloat162 *ib = reinterpret_cast<const __nv_bfloat162 *>(&iv);
                float2 if0 = __bfloat1622float2(ib[0]);
                float2 if1 = __bfloat1622float2(ib[1]);
                uint32_t d4 = *reinterpret_cast<const uint32_t *>(wd + k_off);
                float4 df = float4(*reinterpret_cast<const __nv_fp8x4_e4m3 *>(&d4));
                acc += sd * (if0.x * df.x + if0.y * df.y + if1.x * df.z + if1.y * df.w);
            }
        } else {
            const uint4 *i4 = reinterpret_cast<const uint4 *>(ir);
            const uint4 *d4 = reinterpret_cast<const uint4 *>(
                w_down_bf16 + ((size_t)e * hidden_size + row) * inter_size
            );
            uint32_t k8 = inter_size >> 3;
            for (uint32_t i = lane; i < k8; i += 32u) {
                uint4 iv = i4[i], dv = d4[i];
                const __nv_bfloat162 *ib = reinterpret_cast<const __nv_bfloat162 *>(&iv);
                const __nv_bfloat162 *db = reinterpret_cast<const __nv_bfloat162 *>(&dv);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 iff = __bfloat1622float2(ib[p]);
                    float2 dff = __bfloat1622float2(db[p]);
                    acc += iff.x * dff.x + iff.y * dff.y;
                }
            }
        }
        acc = q_warp_sum(acc);
        if (lane == 0u) total += ew * acc;
    }

    if (lane == 0u) {
        float sg = q_sigmoid(q_bf16_to_f32(shared_gate[t]));
        float sh = q_bf16_to_f32(shared_out[(size_t)t * hidden_size + row]);
        out[(size_t)t * hidden_size + row] = q_f32_to_bf16(total + sg * sh);
    }
}

#endif /* QWEN35B_KERNELS_MOE_CUH */
