/*
 * q4_hip_moe_router.hpp — Fused MoE Router + Shared Expert Gate + Top-8 Softmax Selection.
 */
#ifndef Q4_HIP_MOE_ROUTER_HPP
#define Q4_HIP_MOE_ROUTER_HPP

#include "q4_hip_exl3.hpp"

template <int IS_F16>
__global__ void __launch_bounds__(128) q4_moe_router_shgate_wmma_m16_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ router_w,
    const uint16_t *__restrict__ shgate_w,
    float          *__restrict__ part_buf, /* [4, M, 256] + [4, M] F32 */
    uint32_t        M,
    uint32_t        K,
    uint32_t        num_experts
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using q4_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t nt = blockIdx.x;    /* 0..15 */
    const uint32_t sk = blockIdx.y;    /* 0..3 -> 64 blocks = 1.00 blk/CU */
    const uint32_t m0 = blockIdx.z * 16u;
    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const uint32_t k_part = K >> 2u;
    const uint32_t k_wave = k_part >> 2u;
    const uint32_t k_start = sk * k_part + (uint32_t)wave * k_wave;
    const uint32_t k_end = k_start + k_wave;
    const uint32_t gr = m0 + (uint32_t)lane16;
    const bool m_valid = (gr < M);
    const uint16_t *wr = router_w + (size_t)col * K;

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_sh = 0.0f;

    q4_u32x4 rw_cur = *reinterpret_cast<const q4_u32x4 *>(wr + k_start + (uint32_t)(khalf * 8));
    for (uint32_t k = k_start; k < k_end; k += 16u) {
        q4_u32x4 rw_nxt = rw_cur;
        if (k + 16u < k_end) {
            rw_nxt = *reinterpret_cast<const q4_u32x4 *>(wr + k + 16u + (uint32_t)(khalf * 8));
        }
        q4_dense_f16x8 av = {0,0,0,0,0,0,0,0};
        if (m_valid) {
            av = q4_load_bf16x8_as_f16x8(x_bf16 + (size_t)gr * K + k + (uint32_t)(khalf * 8));
            if (nt == 0u) {
                const uint16_t *sp = shgate_w + k + (uint32_t)(khalf * 8);
                q4_dense_f16x8 sv;
                if constexpr (IS_F16) sv = *reinterpret_cast<const q4_dense_f16x8 *>(sp);
                else sv = q4_load_bf16x8_as_f16x8(sp);
                const uint4 au = __builtin_bit_cast(uint4, av);
                const uint4 su = __builtin_bit_cast(uint4, sv);
                acc_sh = q4_fdot2(su.x, au.x, acc_sh);
                acc_sh = q4_fdot2(su.y, au.y, acc_sh);
                acc_sh = q4_fdot2(su.z, au.z, acc_sh);
                acc_sh = q4_fdot2(su.w, au.w, acc_sh);
            }
        }
        q4_dense_f16x8 bv;
        if constexpr (IS_F16) bv = __builtin_bit_cast(q4_dense_f16x8, rw_cur);
        else bv = q4_load_bf16x8_as_f16x8(reinterpret_cast<const uint16_t *>(&rw_cur));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc);
        rw_cur = rw_nxt;
    }

    __shared__ float s_red[4][16][16];
    __shared__ float s_sh[4][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[e];
    if (nt == 0u) {
        acc_sh += q4_halfwave_partner(acc_sh);
        if (khalf == 0 && m_valid) s_sh[wave][lane16] = acc_sh;
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t out_r = m0 + lr;
            if (out_r < M) {
                part_buf[((size_t)sk * M + out_r) * num_experts + col] =
                    s_red[0][lr][lane16] + s_red[1][lr][lane16] + s_red[2][lr][lane16] + s_red[3][lr][lane16];
            }
        }
        if (nt == 0u && khalf == 0 && m_valid) {
            part_buf[(size_t)4u * M * num_experts + (size_t)sk * M + gr] =
                s_sh[0][lane16] + s_sh[1][lane16] + s_sh[2][lane16] + s_sh[3][lane16];
        }
    }
#else
    (void)x_bf16; (void)router_w; (void)shgate_w; (void)part_buf; (void)M; (void)K; (void)num_experts;
#endif
}

/* Zero-syncthreads 1-wave-per-row Top-8 Softmax (optional Split-K=4 router+sh_gate reduce!). */
template <int SK4 = 0>
__global__ void __launch_bounds__(32) q4_router_topk8_kernel(
    const float *__restrict__ logits,
    uint32_t    *__restrict__ top_ids,
    float       *__restrict__ top_w,
    uint32_t     rows,
    uint32_t     num_experts,
    float       *__restrict__ shgate_out = nullptr
) {
    const uint32_t r = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (r >= rows) return;

    if constexpr (SK4 == 1) {
        if (lane == 0u && shgate_out != nullptr) {
            const size_t sb = (size_t)4u * rows * num_experts + r;
            shgate_out[r] = logits[sb] + logits[sb + rows] + logits[sb + 2u * rows] + logits[sb + 3u * rows];
        }
    } else if constexpr (SK4 == 2) {
        if (lane == 0u && shgate_out != nullptr) {
            shgate_out[r] = logits[(size_t)r * (num_experts + 1u) + num_experts];
        }
    }

    const size_t sk_stride = (size_t)rows * num_experts;
    const size_t row_off = (size_t)r * ((SK4 == 2) ? (num_experts + 1u) : num_experts);
    float v[8];
    float lmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t idx = lane + (uint32_t)(j * 32);
        if (idx < num_experts) {
            float x;
            if constexpr (SK4 == 1) {
                const size_t o = row_off + idx;
                x = logits[o] + logits[sk_stride + o] + logits[2u * sk_stride + o] + logits[3u * sk_stride + o];
            } else {
                x = logits[row_off + idx];
            }
            v[j] = x;
            lmax = fmaxf(lmax, x);
        } else {
            v[j] = -INFINITY;
        }
    }
    const float gmax = q4_wave_max(lmax);

    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t idx = lane + (uint32_t)(j * 32);
        v[j] = (idx < num_experts) ? expf(v[j] - gmax) : 0.0f;
        lsum += v[j];
    }
    const float inv_sum = 1.0f / q4_wave_sum(lsum);

    float bv = -2.0f;
    uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t idx = lane + (uint32_t)(j * 32);
        if (idx < num_experts) {
            v[j] *= inv_sum;
            if (v[j] > bv) { bv = v[j]; bi = idx; }
        } else {
            v[j] = -2.0f;
        }
    }

    float wsum = 0.0f;
    uint32_t my_id = 0u;
    float my_val = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float gv = bv;
        uint32_t gi = bi;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(gv, mask, 32);
            uint32_t oi = __shfl_xor(gi, mask, 32);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        wsum += gv;
        if (lane == (uint32_t)k) { my_id = gi; my_val = gv; }
        if (bi == gi) {
            v[gi >> 5u] = -2.0f;
            bv = -2.0f;
            bi = 0xFFFFFFFFu;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (v[j] > bv) { bv = v[j]; bi = lane + (uint32_t)(j * 32); }
            }
        }
    }

    if (lane < 8u) {
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        top_ids[(size_t)r * 8u + lane] = my_id;
        top_w[(size_t)r * 8u + lane] = my_val * inv;
    }
}

/* Fused 1-block Split-K=4 Top-8 Softmax + Expert Bucket Sort (M <= 16: saves 40 graph nodes/step!). */
__global__ void __launch_bounds__(512) q4_router_topk8_bucket_sort_kernel(
    const float    *__restrict__ logits,
    uint32_t       *__restrict__ top_ids,
    float          *__restrict__ top_w,
    float          *__restrict__ shgate_out,
    uint32_t       *__restrict__ sort_slots,
    uint32_t       *__restrict__ tile_le,
    uint32_t       *__restrict__ tile_start,
    uint32_t       *__restrict__ tile_len,
    uint32_t       *__restrict__ num_tiles,
    uint32_t        rows,
    uint32_t        num_experts,
    uint32_t        expert_start,
    uint32_t        expert_count,
    uint32_t        max_tiles
) {
    __shared__ uint32_t s_cnt[256], s_cur[256], s_wc[8], s_wt[8], s_top[128];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t e_end = expert_start + expert_count;
    if (tid < 256u) s_cnt[tid] = 0u;
    __syncthreads();

    if (wave < rows) {
        const uint32_t r = wave;
        if (lane == 0u && shgate_out != nullptr) {
            const size_t sb = (size_t)4u * rows * num_experts + r;
            shgate_out[r] = logits[sb] + logits[sb + rows] + logits[sb + 2u * rows] + logits[sb + 3u * rows];
        }
        const size_t sk_stride = (size_t)rows * num_experts;
        const size_t row_off = (size_t)r * num_experts;
        float v[8];
        float lmax = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t idx = lane + (uint32_t)(j * 32);
            const size_t o = row_off + idx;
            float x = logits[o] + logits[sk_stride + o] + logits[2u * sk_stride + o] + logits[3u * sk_stride + o];
            v[j] = x;
            lmax = fmaxf(lmax, x);
        }
        const float gmax = q4_wave_max(lmax);
        float lsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = expf(v[j] - gmax); lsum += v[j]; }
        const float inv_sum = 1.0f / q4_wave_sum(lsum);
        float bv = -2.0f; uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] *= inv_sum;
            if (v[j] > bv) { bv = v[j]; bi = lane + (uint32_t)(j * 32); }
        }
        float wsum = 0.0f; uint32_t my_id = 0u; float my_val = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float gv = bv; uint32_t gi = bi;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ov = __shfl_xor(gv, mask, 32);
                uint32_t oi = __shfl_xor(gi, mask, 32);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            wsum += gv;
            if (lane == (uint32_t)k) { my_id = gi; my_val = gv; }
            if (bi == gi) {
                v[gi >> 5u] = -2.0f; bv = -2.0f; bi = 0xFFFFFFFFu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (v[j] > bv) { bv = v[j]; bi = lane + (uint32_t)(j * 32); }
                }
            }
        }
        if (lane < 8u) {
            const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            const uint32_t sl = r * 8u + lane;
            top_ids[sl] = my_id;
            top_w[sl] = my_val * inv;
            s_top[sl] = my_id;
            if (my_id >= expert_start && my_id < e_end) atomicAdd(&s_cnt[my_id - expert_start], 1u);
        }
    }
    __syncthreads();

    uint32_t c = 0u, nt = 0u, ic = 0u, it = 0u;
    if (tid < 256u) {
        c = (tid < expert_count) ? s_cnt[tid] : 0u;
        nt = (c + 15u) >> 4u;
        ic = c; it = nt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t pc = __shfl_up(ic, d, 32), pt = __shfl_up(it, d, 32);
            if (lane >= (uint32_t)d) { ic += pc; it += pt; }
        }
        if (lane == 31u) { s_wc[wave] = ic; s_wt[wave] = it; }
    }
    __syncthreads();
    if (wave == 0u) {
        uint32_t wc = (lane < 8u) ? s_wc[lane] : 0u, wt = (lane < 8u) ? s_wt[lane] : 0u;
        uint32_t sc = wc, st = wt;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            uint32_t pc = __shfl_up(sc, d, 32), pt = __shfl_up(st, d, 32);
            if (lane >= (uint32_t)d) { sc += pc; st += pt; }
        }
        if (lane < 8u) { s_wc[lane] = sc - wc; s_wt[lane] = st - wt; }
        if (lane == 7u) num_tiles[0] = (st < max_tiles) ? st : max_tiles;
    }
    __syncthreads();
    if (tid < 256u) {
        const uint32_t off = s_wc[wave] + ic - c, toff = s_wt[wave] + it - nt;
        s_cur[tid] = off;
        for (uint32_t p = 0u, k = 0u; p < c && (toff + k) < max_tiles; p += 16u, ++k) {
            tile_le[toff + k] = tid;
            tile_start[toff + k] = off + p;
            tile_len[toff + k] = (c - p < 16u) ? (c - p) : 16u;
        }
    }
    __syncthreads();
    const uint32_t total_slots = rows * 8u;
    if (tid < total_slots) {
        uint32_t eid = s_top[tid];
        if (eid >= expert_start && eid < e_end) {
            sort_slots[atomicAdd(&s_cur[eid - expert_start], 1u)] = tid;
        }
    }
}

__global__ void __launch_bounds__(256) q4_swiglu_bf16_kernel(
    const uint16_t *__restrict__ gate_bf16,
    const uint16_t *__restrict__ up_bf16,
    uint16_t       *__restrict__ out_bf16,
    size_t          n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = q4_bf16_to_f32(gate_bf16[i]);
    float u = q4_bf16_to_f32(up_bf16[i]);
    out_bf16[i] = q4_f32_to_bf16(q4_silu(g) * u);
}

/* Fused Split-K=4 Reduce + output fwht128 + svh + SwiGLU + dn_suh in_had -> mid_xh[8, inter] FP16 (M=1). */
__global__ void __launch_bounds__(32) q4_moe_gu_reduce_swiglu_kernel(
    const float    *__restrict__ part_gu,
    const uint32_t *__restrict__ top_ids,
    const uint16_t *__restrict__ exp_gsvh,
    const uint16_t *__restrict__ exp_usvh,
    const uint16_t *__restrict__ exp_dsuh,
    _Float16       *__restrict__ mid_xh,
    uint32_t        expert_start,
    uint32_t        expert_count,
    uint32_t        inter,
    uint32_t        total_slots
) {
    const uint32_t strip = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const uint32_t n0 = strip * 128u;
    if (n0 >= inter) return;

    const uint32_t eid = top_ids[slot];
    if (eid < expert_start || eid >= (expert_start + expert_count)) return;
    const uint32_t le = eid - expert_start;
    const uint16_t *gsvh = exp_gsvh + (size_t)le * inter + n0;
    const uint16_t *usvh = exp_usvh + (size_t)le * inter + n0;
    const uint16_t *dsuh = exp_dsuh + (size_t)le * inter + n0;

    const int lane = threadIdx.x & 31;
    const size_t stride_sk = (size_t)2u * total_slots * inter;
    const size_t off_g = (size_t)slot * inter + n0;
    const size_t off_u = (size_t)(total_slots + slot) * inter + n0;
    float vg[4], vu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t idx = (uint32_t)(lane * 4 + j);
        vg[j] = part_gu[off_g + idx] + part_gu[stride_sk + off_g + idx]
              + part_gu[2u * stride_sk + off_g + idx] + part_gu[3u * stride_sk + off_g + idx];
        vu[j] = part_gu[off_u + idx] + part_gu[stride_sk + off_u + idx]
              + part_gu[2u * stride_sk + off_u + idx] + part_gu[3u * stride_sk + off_u + idx];
    }
    q4_fwht128(vg, lane);
    q4_fwht128(vu, lane);
    float vm[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t idx = (uint32_t)(lane * 4 + j);
        float gv = q4_round_bf16((vg[j] * Q4_HAD_SCALE) * q4_f16_to_f32(gsvh[idx]));
        float uv = q4_round_bf16((vu[j] * Q4_HAD_SCALE) * q4_f16_to_f32(usvh[idx]));
        vm[j] = q4_round_bf16(q4_silu(gv) * uv) * q4_f16_to_f32(dsuh[idx]);
    }
    q4_fwht128(vm, lane);
    _Float16 *dst = mid_xh + (size_t)slot * inter + n0;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = (_Float16)(vm[j] * Q4_HAD_SCALE);
}

/* Fused Grouped Split-K=4 Reduce + output fwht128 + svh + SwiGLU + dn_suh in_had (M=2..16). */
__global__ void __launch_bounds__(128) q4_moe_wmma_sk4_swiglu_kernel(
    const float    *__restrict__ part_gu, /* [4, 2, total_slots, inter] F32 */
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint16_t *__restrict__ exp_gsvh,
    const uint16_t *__restrict__ exp_usvh,
    const uint16_t *__restrict__ exp_dsuh,
    _Float16       *__restrict__ mid_xh,
    uint32_t        total_slots,
    uint32_t        inter
) {
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= num_tiles[0]) return;
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t le = tile_le[t_idx];
    const uint32_t start = tile_start[t_idx];
    const uint32_t cnt = tile_len[t_idx];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint16_t *gsvh = exp_gsvh + (size_t)le * inter + n0;
    const uint16_t *usvh = exp_usvh + (size_t)le * inter + n0;
    const uint16_t *dsuh = exp_dsuh + (size_t)le * inter + n0;
    const size_t stride_sk = (size_t)2u * total_slots * inter;

    for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 4u) {
        const uint32_t sl = sort_slots[start + lr];
        const size_t off_g = (size_t)sl * inter + n0;
        const size_t off_u = (size_t)(total_slots + sl) * inter + n0;
        float vg[4], vu[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            vg[j] = part_gu[off_g + idx] + part_gu[stride_sk + off_g + idx]
                  + part_gu[2u * stride_sk + off_g + idx] + part_gu[3u * stride_sk + off_g + idx];
            vu[j] = part_gu[off_u + idx] + part_gu[stride_sk + off_u + idx]
                  + part_gu[2u * stride_sk + off_u + idx] + part_gu[3u * stride_sk + off_u + idx];
        }
        q4_fwht128(vg, lane);
        q4_fwht128(vu, lane);
        float vm[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            float gv = q4_round_bf16((vg[j] * Q4_HAD_SCALE) * q4_f16_to_f32(gsvh[idx]));
            float uv = q4_round_bf16((vu[j] * Q4_HAD_SCALE) * q4_f16_to_f32(usvh[idx]));
            vm[j] = q4_round_bf16(q4_silu(gv) * uv) * q4_f16_to_f32(dsuh[idx]);
        }
        q4_fwht128(vm, lane);
        _Float16 *dst = mid_xh + (size_t)sl * inter + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = (_Float16)(vm[j] * Q4_HAD_SCALE);
    }
}

/* Fused SwiGLU + TILED INT8/INT4_W32 Down WMMA (saves 40+5 swiglu launches/step!). */
template <int M1, int BITS = 8, int OUT_F32 = 1, int NW_K = 4>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_swiglu_down_m16_kernel(
    const uint16_t *__restrict__ gate_bf16,
    const uint16_t *__restrict__ up_bf16,
    const void     *__restrict__ w_tiled,
    const uint16_t *__restrict__ sc_tiled,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using W_t = typename std::conditional<(BITS == 4 || BITS == 40), uint32_t, uint64_t>::type;
    using S_t = typename std::conditional<(BITS == 40), uint32_t, uint16_t>::type;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t m0 = M1 ? 0u : (blockIdx.y * 16u);
    const uint32_t gr = m0 + (uint32_t)lane16;
    const bool m_valid = M1 ? (lane16 == 0) : (gr < M);
    const uint32_t nt = blockIdx.x;
    if ((nt << 4u) >= N || (!M1 && m0 >= M)) return;
    const uint32_t ng = K >> 5u;
    const S_t *sc_base = reinterpret_cast<const S_t *>(sc_tiled) + ((size_t)nt * ng) * 16u;
    const W_t *w_base = static_cast<const W_t *>(w_tiled) + ((size_t)nt * ng) * 64u;
    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto load_sw = [](const uint16_t *gp, const uint16_t *up) -> q4_dense_f16x8 {
        const uint4 rg = *reinterpret_cast<const uint4 *>(gp);
        const uint4 ru = *reinterpret_cast<const uint4 *>(up);
        const uint16_t *g = reinterpret_cast<const uint16_t *>(&rg);
        const uint16_t *u = reinterpret_cast<const uint16_t *>(&ru);
        q4_dense_f16x8 v;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = (_Float16)q4_round_bf16(q4_silu(q4_bf16_to_f32(g[j])) * q4_bf16_to_f32(u[j]));
        }
        return v;
    };

    for (uint32_t kg = (uint32_t)wave; kg < ng; kg += (uint32_t)NW_K) {
        const S_t sc = __builtin_nontemporal_load(sc_base + (size_t)kg * 16u + (uint32_t)lane16);
        const W_t *wt = w_base + (size_t)kg * 64u;
        const W_t r0 = __builtin_nontemporal_load(wt + lane);
        const W_t r1 = __builtin_nontemporal_load(wt + 32u + lane);
        const size_t off = (size_t)gr * K + (kg << 5u) + (uint32_t)(khalf * 8);

        q4_dense_f16x8 av = {0,0,0,0,0,0,0,0};
        if (m_valid) av = load_sw(gate_bf16 + off, up_bf16 + off);
        if constexpr (BITS == 40) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, q4_dequant_a4x8_to_f16x8(r0, sc), acc);
        else if constexpr (BITS == 4) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, q4_dequant_i4x8_to_f16x8(r0, __builtin_bit_cast(_Float16, sc)), acc);
        else acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, q4_dequant_i8x8_to_f16x8(r0, __builtin_bit_cast(_Float16, sc)), acc);
        __builtin_amdgcn_sched_barrier(0);

        av = {0,0,0,0,0,0,0,0};
        if (m_valid) av = load_sw(gate_bf16 + off + 16u, up_bf16 + off + 16u);
        if constexpr (BITS == 40) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, q4_dequant_a4x8_to_f16x8(r1, sc), acc);
        else if constexpr (BITS == 4) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, q4_dequant_i4x8_to_f16x8(r1, __builtin_bit_cast(_Float16, sc)), acc);
        else acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, q4_dequant_i8x8_to_f16x8(r1, __builtin_bit_cast(_Float16, sc)), acc);
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    if constexpr (M1) {
        __shared__ float s_r1[NW_K][16];
        if (khalf == 0) s_r1[wave][lane16] = acc[0];
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            float tot = s_r1[0][lane16];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_r1[w][lane16];
            if constexpr (OUT_F32) static_cast<float *>(y_out)[col] = tot;
            else static_cast<uint16_t *>(y_out)[col] = q4_f32_to_bf16(tot);
        }
        return;
    }
    __shared__ float s_r[NW_K][16][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_r[wave][r0 + e][lane16] = acc[e];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t r = m0 + lr;
            if (r < M) {
                float tot = s_r[0][lr][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += s_r[w][lr][lane16];
                const size_t idx = (size_t)r * N + col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)gate_bf16; (void)up_bf16; (void)w_tiled; (void)sc_tiled; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

template <int OUT_F32>
__global__ void __launch_bounds__(256) q4_moe_reduce_prefill_kernel(
    const float    *__restrict__ down_tmp,
    const uint32_t *__restrict__ top_ids,
    const float    *__restrict__ sh_out_f32,
    const float    *__restrict__ sh_gate_f32,
    void           *__restrict__ y_out,
    uint32_t        rows,
    uint32_t        D,
    uint32_t        expert_start,
    uint32_t        expert_count
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * D) return;
    const uint32_t r = (uint32_t)(i / D);
    const uint32_t d = (uint32_t)(i % D);
    float acc = 0.0f;
    const uint32_t e_end = expert_start + expert_count;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t slot = r * 8u + k;
        const uint32_t eid = top_ids[slot];
        if (eid >= expert_start && eid < e_end) acc += down_tmp[(size_t)slot * D + d];
    }
    const float v = fmaf(q4_sigmoid(sh_gate_f32[r]), sh_out_f32[i], acc);
    if constexpr (OUT_F32) static_cast<float *>(y_out)[i] = v;
    else static_cast<uint16_t *>(y_out)[i] = q4_f32_to_bf16(v);
}

#endif /* Q4_HIP_MOE_ROUTER_HPP */
