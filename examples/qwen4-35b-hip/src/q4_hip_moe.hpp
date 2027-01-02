/*
 * q4_hip_moe.hpp — Pass 9 Low-VGPR Qwen4-35B-A3B Routed EXL3 MoE + Coalesced TILED Shared Expert
 * on RDNA4 (gfx1201), supporting TP=1 and balanced TP=2 inter-sharded MoE.
 */
#ifndef Q4_HIP_MOE_HPP
#define Q4_HIP_MOE_HPP

#include "q4_hip_moe_prefill.hpp"
#include "q4_hip_moe_prefill_lossless.hpp"
#include "q4_hip_sh_w128.hpp"

template <int K_BITS, int NT, int WAVES_K>
static __device__ __forceinline__ void q4_moe_stream_nt(
    const _Float16 *__restrict__ s_x,
    const uint32_t *__restrict__ tr,
    uint32_t       *__restrict__ s_tw,
    float (&acc)[NT],
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t nt0,
    int lane,
    int wk,
    int khalf
) {
    constexpr int TW = 8 * K_BITS;
    const Q4Exl3LaneWin<K_BITS> win(lane);
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    if ((uint32_t)wk >= k_tiles) return;
    if constexpr (K_BITS == 4) {
        uint32_t cur[1], nxt[1];
        const uint32_t *tb0 = tr + (size_t)wk * k_stride_u32 + (size_t)nt0 * TW;
        q4_exl3_load_reg<4>(tb0, lane, cur);
        for (uint32_t kt = (uint32_t)wk; kt < k_tiles; kt += (uint32_t)WAVES_K) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(s_x + (size_t)kt * 16u + (size_t)khalf * 8u);
            const uint32_t *tb = tr + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t + 1 < NT) {
                    q4_exl3_load_reg<4>(tb + (size_t)(t + 1) * TW, lane, nxt);
                } else if (kt + (uint32_t)WAVES_K < k_tiles) {
                    q4_exl3_load_reg<4>(tr + (size_t)(kt + (uint32_t)WAVES_K) * k_stride_u32 + (size_t)nt0 * TW, lane, nxt);
                }
                uint32_t own[4];
                q4_exl3_decode_reg<4>(cur, win, own);
                float a = q4_fdot2(own[0], xv.x, acc[t]);
                a = q4_fdot2(own[1], xv.y, a);
                a = q4_fdot2(own[2], xv.z, a);
                acc[t] = q4_fdot2(own[3], xv.w, a);
                cur[0] = nxt[0];
            }
        }
    } else {
        uint32_t pf[2];
        q4_exl3_load_lds<K_BITS>(tr + (size_t)wk * k_stride_u32 + (size_t)nt0 * TW, lane, s_tw);
        for (uint32_t kt = (uint32_t)wk; kt < k_tiles; kt += (uint32_t)WAVES_K) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(s_x + (size_t)kt * 16u + (size_t)khalf * 8u);
            const uint32_t *tb = tr + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const bool has_nxt = (t + 1 < NT) || (kt + (uint32_t)WAVES_K < k_tiles);
                if (t + 1 < NT) {
                    q4_exl3_load_reg<K_BITS>(tb + (size_t)(t + 1) * TW, lane, pf);
                } else if (kt + (uint32_t)WAVES_K < k_tiles) {
                    q4_exl3_load_reg<K_BITS>(tr + (size_t)(kt + (uint32_t)WAVES_K) * k_stride_u32 + (size_t)nt0 * TW, lane, pf);
                }
                uint32_t own[4];
                q4_exl3_decode_lds<K_BITS>(s_tw, win, own);
                float a = q4_fdot2(own[0], xv.x, acc[t]);
                a = q4_fdot2(own[1], xv.y, a);
                a = q4_fdot2(own[2], xv.z, a);
                acc[t] = q4_fdot2(own[3], xv.w, a);
                if (has_nxt) {
                    s_tw[lane] = pf[0];
                    if (lane + 32 < TW) s_tw[lane + 32] = pf[1];
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
    }
}

/*
 * Pass 10 Low-VGPR 128-Col Split-K=4 Routed Gate/Up Decode Kernel (M = 1):
 * Grid: (inter / 128, 8, 8) where blockIdx.z = is_up * 4 + sk.
 * 8 waves (256 threads) = 2 N-halves (4 N-tiles, acc[4]) x 4 K-waves -> fwht128 ONCE per 128 cols!
 */
template <int EXP_BITS>
__global__ void __launch_bounds__(256) q4_moe_gu_splitk4_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ top_ids,
    const uint8_t  *__restrict__ exp_gt,
    const uint16_t *__restrict__ exp_gsuh,
    const uint8_t  *__restrict__ exp_ut,
    const uint16_t *__restrict__ exp_usuh,
    float          *__restrict__ part_gu, /* [4, 2, 8, inter] F32 */
    size_t          gu_trellis_stride,
    uint32_t        expert_start,
    uint32_t        expert_count,
    uint32_t        K,
    uint32_t        inter
) {
    constexpr int TW = 8 * EXP_BITS;
    const uint32_t strip = blockIdx.x;
    const uint32_t slot = blockIdx.y; /* 0..7 routed */
    const uint32_t is_up = blockIdx.z >> 2u;
    const uint32_t sk = blockIdx.z & 3u;
    const uint32_t n0 = strip * 128u;
    if (n0 >= inter) return;

    const uint32_t eid = top_ids[slot];
    if (eid < expert_start || eid >= (expert_start + expert_count)) return;
    const uint32_t le = eid - expert_start;
    const uint32_t *tr = reinterpret_cast<const uint32_t *>(
        (is_up ? exp_ut : exp_gt) + (size_t)le * gu_trellis_stride
    );
    const uint16_t *suh = (is_up ? exp_usuh : exp_gsuh) + (size_t)le * K;

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; /* 0..7 */
    const int wn = wave >> 2;          /* 0..1 -> 64 cols (4 N-tiles) */
    const int wk = wave & 3;           /* 0..3 -> 4x K-split */
    const int col16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t k_part = K >> 2u; /* 512 */
    const uint32_t k_base = sk * k_part;
    const uint32_t n_tiles = inter >> 4u;
    const uint32_t nt0 = strip * 8u + (uint32_t)(wn * 4);

    __shared__ _Float16 s_x[512];
    __shared__ float    s_red[4][128];
    __shared__ uint32_t s_tw[8][(EXP_BITS == 4) ? 1 : TW];

    if (wave < 4) {
        const uint32_t blk = (uint32_t)wave * 128u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = k_base + blk + (uint32_t)(lane * 4 + j);
            v[j] = q4_bf16_to_f32(x_bf16[idx]) * q4_f16_to_f32(suh[idx]);
        }
        q4_fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) s_x[blk + (uint32_t)(lane * 4 + j)] = (_Float16)(v[j] * Q4_HAD_SCALE);
    }
    __syncthreads();

    const uint32_t kt_base = k_base >> 4u;
    const uint32_t kt_part = k_part >> 4u;
    float acc[4] = {0, 0, 0, 0};
    const uint32_t *tr_off = tr + (size_t)kt_base * n_tiles * (size_t)TW;
    q4_moe_stream_nt<EXP_BITS, 4, 4>(s_x, tr_off, s_tw[wave], acc, kt_part, n_tiles, nt0, lane, wk, khalf);

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        float s = acc[t] + q4_halfwave_partner(acc[t]);
        if (khalf == 0) s_red[wk][wn * 64 + t * 16 + col16] = s;
    }
    __syncthreads();

    if (threadIdx.x < 128u) {
        const uint32_t c = threadIdx.x;
        float tot = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c];
        part_gu[((((size_t)sk * 2u + is_up) * 8u + slot) * inter) + n0 + c] = tot;
    }
}

/*
 * Pass 10 Balanced 4-Wave (2xN x 2xK, acc[4] ~44 VGPRs!) Routed Down Decode Kernel (M = 1):
 * Grid: (D / 128, 8) = 128 blocks x 4 waves = 512 waves; halves mid_xh loads vs acc[2]!
 */
template <int EXP_BITS>
__global__ void __launch_bounds__(128) q4_moe_down_all_kernel(
    const _Float16 *__restrict__ mid_xh,   /* [8, inter] FP16 */
    const uint32_t *__restrict__ top_ids,
    const float    *__restrict__ top_w,
    const uint8_t  *__restrict__ exp_dt,
    const uint16_t *__restrict__ exp_dsvh,
    float          *__restrict__ down_tmp, /* [8, D] F32 */
    size_t          dn_trellis_stride,
    uint32_t        expert_start,
    uint32_t        expert_count,
    uint32_t        inter,
    uint32_t        D
) {
    constexpr int TW = 8 * EXP_BITS;
    const uint32_t strip = blockIdx.x;
    const uint32_t slot = blockIdx.y; /* 0..7 routed */
    const uint32_t n0 = strip * 128u;

    const uint32_t eid = top_ids[slot];
    if (eid < expert_start || eid >= (expert_start + expert_count)) return;
    const uint32_t le = eid - expert_start;
    const uint32_t *dt = reinterpret_cast<const uint32_t *>(exp_dt + (size_t)le * dn_trellis_stride);
    const uint16_t *dsvh = exp_dsvh + (size_t)le * D + n0;
    const float rw = top_w[slot];

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; /* 0..3 */
    const int wn = wave >> 1;          /* 0..1 -> 4 N-tiles (64 cols) */
    const int wk = wave & 1;           /* 0..1 -> 2x split-K */
    const int col16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t k_tiles = inter >> 4u;
    const uint32_t n_tiles = D >> 4u;
    const uint32_t nt0 = strip * 8u + (uint32_t)(wn * 4);

    __shared__ float    s_red[2][128];
    __shared__ uint32_t s_tw[4][(EXP_BITS == 4) ? 1 : TW];

    const _Float16 *xh_ptr = mid_xh + (size_t)slot * inter;
    float acc[4] = {0, 0, 0, 0};
    q4_moe_stream_nt<EXP_BITS, 4, 2>(xh_ptr, dt, s_tw[wave], acc, k_tiles, n_tiles, nt0, lane, wk, khalf);

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        float sum = acc[t] + q4_halfwave_partner(acc[t]);
        if (khalf == 0) s_red[wk][wn * 64 + t * 16 + col16] = sum;
    }
    __syncthreads();

    if (wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = lane * 4 + j;
            v[j] = s_red[0][c] + s_red[1][c];
        }
        q4_fwht128(v, lane);
        float *dst = down_tmp + (size_t)slot * D + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            dst[idx] = rw * ((v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(dsvh[idx]));
        }
    }
}

static inline void q4_launch_moe_layer(
    const Q4DevMoe &moe, const Q4MoePrefillBufs &pb, Q4W10Scratch *w10,
    const uint16_t *x_bf16, float *router_logits, uint32_t *top_ids, float *top_w,
    _Float16 *mid_xh, _Float16 *xh_scratch, uint16_t *sh_g_bf16, uint16_t *sh_u_bf16,
    float *sh_gate_f32, float *sh_out_f32, float *down_tmp_f32, void *y_out,
    uint32_t M, uint32_t D, uint32_t inter, uint32_t num_experts, int is_tp2, hipStream_t stream,
    void *hc_h = nullptr, const void *hc_inj = nullptr, float *hc_part_sq = nullptr,
    uint32_t h_rs = 0u, uint32_t h_ss = 0u
) {
    /* Wave 10 RDNA4 MoE fast paths (M=1 2-launch, M=2..64 3-launch verify, M>64 W4A8 INT8 WMMA) */
    if (moe.w10.ready && w10 != nullptr && w10->arena != nullptr && (y_out != nullptr || hc_h != nullptr)
        && (inter & 255u) == 0u && num_experts == 256u) {
        if (M == 1u && moe.router257.w != nullptr) {
            q4_project<1>(x_bf16, moe.router257, router_logits, xh_scratch, 1u, stream);
            q4_w10_moe_decode_m1(router_logits, x_bf16, &moe.w10, y_out, is_tp2, D, num_experts, 8u, w10, stream);
            return;
        }
        if (M <= 64u && moe.router257.w != nullptr) {
#ifdef Q4_ENABLE_TP2
            q4_project<1>(x_bf16, moe.router257, router_logits, xh_scratch, M, stream);
            q4_w10_moe_decode_verify(router_logits, x_bf16, &moe.w10, y_out, is_tp2, M, D, num_experts, 8u, w10, stream);
#else
            q4_w10_moe_router_verify(moe.router257.w, moe.router257.kind == Q4_PROJ_F16, router_logits,
                                     x_bf16, &moe.w10, y_out, is_tp2, M, D, num_experts, 8u, w10, stream);
#endif
            return;
        }
        uint32_t wts_stride = 8u;
        if (moe.router257.w != nullptr
            && (moe.router257.kind == Q4_PROJ_BF16 || moe.router257.kind == Q4_PROJ_F16)) {
#ifdef Q4_ENABLE_TP2
            wts_stride = (hc_h != nullptr) ? 9u : 8u;
#endif
            q4_w10_moe_router_prefill(
                x_bf16, moe.router257.w, (moe.router257.kind == Q4_PROJ_F16) ? 1 : 0,
                top_ids, top_w, (wts_stride > 8u) ? nullptr : sh_gate_f32,
                M, D, num_experts, 8u, wts_stride, stream
            );
        } else if (moe.router257.w != nullptr) {
            q4_project<1>(x_bf16, moe.router257, router_logits, xh_scratch, M, stream);
            q4_router_topk8_kernel<2><<<M, 32, 0, stream>>>(router_logits, top_ids, top_w, M, num_experts, sh_gate_f32);
        } else {
            q4_project<1>(x_bf16, moe.router, router_logits, xh_scratch, M, stream);
            q4_project<1>(x_bf16, moe.sh_gate, sh_gate_f32, xh_scratch, M, stream);
            q4_router_topk8_kernel<0><<<M, 32, 0, stream>>>(router_logits, top_ids, top_w, M, num_experts);
        }
#ifndef Q4_ENABLE_TP2
        q4_launch_moe_prefill_lossless(
            moe, w10, x_bf16, top_ids, top_w, sh_gate_f32,
            y_out, is_tp2, hc_h, hc_inj, hc_part_sq, h_rs, h_ss,
            M, D, inter, stream
        );
        return;
#else
        const bool use_sh_w128 = (moe.sh_gate_w128.kind == Q4_PROJ_INT8_W128_TILED
            && moe.sh_up_w128.kind == Q4_PROJ_INT8_W128_TILED
            && moe.sh_down_w128.kind == Q4_PROJ_INT8_W128_TILED
            && (inter & 127u) == 0u && (D & 127u) == 0u);
        q4_w10_w4a8_moe_prefill(
            x_bf16, top_ids, top_w, sh_gate_f32, wts_stride,
            moe.exp_gate_trellis, moe.exp_gate_suh, moe.exp_gate_svh,
            moe.exp_up_trellis, moe.exp_up_suh, moe.exp_up_svh,
            moe.exp_dn_trellis, moe.exp_dn_suh, moe.exp_dn_svh,
            moe.gu_trellis_stride, moe.dn_trellis_stride, moe.w10.gu_halves, moe.w10.dn_halves,
            moe.sh_gate_proj.w, moe.sh_gate_proj.suh, moe.sh_gate_proj.svh,
            moe.sh_up_proj.w, moe.sh_up_proj.suh, moe.sh_up_proj.svh,
            moe.sh_down_proj.w, moe.sh_down_proj.suh, moe.sh_down_proj.svh,
            moe.w10.sh_gu_halves, moe.w10.sh_dn_halves,
            y_out, is_tp2, hc_h, hc_inj, hc_part_sq, h_rs, h_ss,
            M, D, inter, num_experts, w10, stream,
            use_sh_w128 ? q4_w128_shared_expert_prefill_cb : nullptr,
            use_sh_w128 ? (const void *)&moe : nullptr
        );
        return;
#endif
    }

    /* M >= 2: Bucket-sorted Grouped FP16 WMMA MoE + Coalesced TILED shared expert! */
    if (M >= 2u) {
        q4_launch_moe_prefill(
            moe, pb, x_bf16, router_logits, top_ids, top_w, mid_xh, xh_scratch,
            sh_g_bf16, sh_u_bf16, sh_gate_f32, sh_out_f32, down_tmp_f32, y_out,
            M, D, inter, num_experts, is_tp2, stream
        );
        return;
    }

    /* M == 1: 4-way Split-K FP16 WMMA router+sh_gate + 1-wave zero-sync topk8 */
    if (num_experts == 256u && (D & 511u) == 0u
        && (moe.router.kind == Q4_PROJ_F16 || moe.router.kind == Q4_PROJ_BF16)
        && moe.sh_gate.kind == moe.router.kind) {
        if (moe.router.kind == Q4_PROJ_F16)
            q4_moe_router_shgate_wmma_m16_kernel<1><<<dim3(16u, 4u), 128, 0, stream>>>(
                x_bf16, (const uint16_t *)moe.router.w, (const uint16_t *)moe.sh_gate.w,
                down_tmp_f32, 1u, D, num_experts);
        else
            q4_moe_router_shgate_wmma_m16_kernel<0><<<dim3(16u, 4u), 128, 0, stream>>>(
                x_bf16, (const uint16_t *)moe.router.w, (const uint16_t *)moe.sh_gate.w,
                down_tmp_f32, 1u, D, num_experts);
        q4_router_topk8_kernel<1><<<1, 32, 0, stream>>>(down_tmp_f32, top_ids, top_w, 1u, num_experts, sh_gate_f32);
    } else {
        q4_project<1>(x_bf16, moe.router, router_logits, xh_scratch, M, stream);
        q4_project<1>(x_bf16, moe.sh_gate, sh_gate_f32, xh_scratch, M, stream);
        q4_router_topk8_kernel<0><<<1, 32, 0, stream>>>(router_logits, top_ids, top_w, 1u, num_experts);
    }

    /* Shared expert via 100%-coalesced Q4_PROJ_INT8_W32_TILED (fused SwiGLU + sh_down!) */
    const Q4DevProj *sh_ps[2] = { &moe.sh_gate_proj, &moe.sh_up_proj };
    void *sh_os[2] = { sh_g_bf16, sh_u_bf16 };
    q4_project_exl3_multi<0>(x_bf16, sh_ps, sh_os, 2u, xh_scratch, 1u, stream);
    if (moe.sh_down_proj.kind == Q4_PROJ_INT8_W32_TILED) {
        q4_tiled_i8_swiglu_down_m16_kernel<1><<<moe.sh_down_proj.N >> 4u, 128, 0, stream>>>(
            sh_g_bf16, sh_u_bf16, (const uint64_t *)moe.sh_down_proj.w,
            (const uint16_t *)moe.sh_down_proj.suh, sh_out_f32, 1u, moe.sh_down_proj.K, moe.sh_down_proj.N);
    } else {
        const size_t sh_n = (size_t)moe.sh_gate_proj.N;
        q4_swiglu_bf16_kernel<<<(uint32_t)((sh_n + 255u) / 256u), 256, 0, stream>>>(sh_g_bf16, sh_u_bf16, sh_g_bf16, sh_n);
        const Q4DevProj *sh_dp = &moe.sh_down_proj;
        void *sh_do = sh_out_f32;
        q4_project_exl3_multi<1>(sh_g_bf16, &sh_dp, &sh_do, 1u, xh_scratch, 1u, stream, down_tmp_f32);
    }

    /* Routed 8 experts: 128-col 8-wave Split-K=4 gate/up + 4-wave acc[4] down */
    dim3 g_sk(inter / 128u, 8u, 8u);
    if (moe.gu_k_bits == 4u) q4_moe_gu_splitk4_kernel<4><<<g_sk, 256, 0, stream>>>(x_bf16, top_ids, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, down_tmp_f32, moe.gu_trellis_stride, moe.expert_start, moe.expert_count, D, inter);
    else if (moe.gu_k_bits == 6u) q4_moe_gu_splitk4_kernel<6><<<g_sk, 256, 0, stream>>>(x_bf16, top_ids, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, down_tmp_f32, moe.gu_trellis_stride, moe.expert_start, moe.expert_count, D, inter);
    else q4_moe_gu_splitk4_kernel<5><<<g_sk, 256, 0, stream>>>(x_bf16, top_ids, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, down_tmp_f32, moe.gu_trellis_stride, moe.expert_start, moe.expert_count, D, inter);

    dim3 g_rd(inter / 128u, 8u);
    q4_moe_gu_reduce_swiglu_kernel<<<g_rd, 32, 0, stream>>>(
        down_tmp_f32, top_ids,
        (const uint16_t *)moe.exp_gate_svh, (const uint16_t *)moe.exp_up_svh, (const uint16_t *)moe.exp_dn_suh,
        mid_xh, moe.expert_start, moe.expert_count, inter, 8u
    );

    dim3 dn_grid(D / 128u, 8u);
    if (moe.dn_k_bits == 4u) q4_moe_down_all_kernel<4><<<dn_grid, 128, 0, stream>>>(mid_xh, top_ids, top_w, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_tmp_f32, moe.dn_trellis_stride, moe.expert_start, moe.expert_count, inter, D);
    else if (moe.dn_k_bits == 6u) q4_moe_down_all_kernel<6><<<dn_grid, 128, 0, stream>>>(mid_xh, top_ids, top_w, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_tmp_f32, moe.dn_trellis_stride, moe.expert_start, moe.expert_count, inter, D);
    else q4_moe_down_all_kernel<5><<<dn_grid, 128, 0, stream>>>(mid_xh, top_ids, top_w, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_tmp_f32, moe.dn_trellis_stride, moe.expert_start, moe.expert_count, inter, D);

    if (y_out != nullptr) {
        uint32_t cblks = (D + 255u) / 256u;
        if (is_tp2) q4_moe_reduce_prefill_kernel<1><<<cblks, 256, 0, stream>>>(down_tmp_f32, top_ids, sh_out_f32, sh_gate_f32, y_out, 1u, D, moe.expert_start, moe.expert_count);
        else q4_moe_reduce_prefill_kernel<0><<<cblks, 256, 0, stream>>>(down_tmp_f32, top_ids, sh_out_f32, sh_gate_f32, y_out, 1u, D, moe.expert_start, moe.expert_count);
    }
}

#endif /* Q4_HIP_MOE_HPP */
