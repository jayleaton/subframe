/*
 * q4_hip_hc_wmma.hpp — Pass 14 Zero-Fence 128-Block Exact RDNA4 (gfx1201) FP16 WMMA HC Kernels:
 *   - q4_hc_down_wmma_m16_kernel: Exact 128 blocks (2.00 blks/CU, ZERO tail wave, ZERO fence/atomics!),
 *     2-deep prefetched TILED INT8_W32 hc.down + inline fdot2 hc.inject on nt=0..3 reusing av0/av1.
 *   - q4_hc_up_mix_wmma_kernel: 8-wave (256 threads = 16 waves/CU) 2-deep prefetched TILED INT8_W32
 *     hc.up [8192, 256] + L2-cached part_down/part_inj reduce + 4 KB epilogue LDS -> mixed_out.
 *   - q4_moe_reduce_hc_norm_inject_kernel: TP=1 fused MoE reduce + HC residual inject + RMSNorm
 *     to FP16 x_norm (eliminates 40 launches + 40 branch roundtrips per step!).
 */
#ifndef Q4_HIP_HC_WMMA_HPP
#define Q4_HIP_HC_WMMA_HPP

#include "q4_hip_tiled_i8.hpp"

static constexpr uint32_t Q4_HC_DOWN_SK = 8u;

template <int INJ_IS_F16>
__global__ void __launch_bounds__(128) q4_hc_down_wmma_m16_kernel(
    const uint16_t *__restrict__ x_f16,        /* [M, 8192] FP16 (already BF16-rounded) */
    const uint64_t *__restrict__ down_w_tiled, /* [256/16, 8192/32, 2, 32] */
    const uint16_t *__restrict__ down_sc_tiled,/* [256/16, 8192/32, 16] F16 */
    const uint16_t *__restrict__ inj_w,        /* [4, 8192] F16/BF16 nullable */
    float          *__restrict__ part_down,    /* [8, M, 256] F32 */
    float          *__restrict__ part_inj,     /* [8, M, 4] F32 nullable */
    uint32_t        M,
    uint32_t        K,
    uint32_t        low
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t nt = blockIdx.x;    /* 0..15 */
    const uint32_t sk = blockIdx.y;    /* 0..7  -> 128 blocks EXACT = 2.00 blks/CU! */
    const uint32_t m0 = blockIdx.z * 16u;
    const uint32_t ng = K >> 5u;       /* 256 */
    const uint32_t ng_part = ng >> 3u; /* 32 */
    const uint32_t kg_start = sk * ng_part + (uint32_t)wave;
    const uint32_t kg_end = (sk + 1u) * ng_part;
    const uint32_t gr = m0 + (uint32_t)lane16;
    const bool m_valid = (gr < M);
    const uint32_t col = nt * 16u + (uint32_t)lane16;

    const uint64_t *wt_base = down_w_tiled + ((size_t)nt * ng) * 64u;
    const uint16_t *sc_base = down_sc_tiled + ((size_t)nt * ng) * 16u;
    const uint16_t *iwr = (nt < 4u && inj_w != nullptr && part_inj != nullptr)
        ? (inj_w + (size_t)nt * K) : nullptr;

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_inj = 0.0f;

    _Float16 sc_cur = __builtin_bit_cast(_Float16, __builtin_nontemporal_load(sc_base + (size_t)kg_start * 16u + (uint32_t)lane16));
    uint64_t r0_cur = __builtin_nontemporal_load(wt_base + (size_t)kg_start * 64u + lane);
    uint64_t r1_cur = __builtin_nontemporal_load(wt_base + (size_t)kg_start * 64u + 32u + lane);

    for (uint32_t kg = kg_start; kg < kg_end; kg += 4u) {
        const uint32_t kg_nxt = kg + 4u;
        _Float16 sc_nxt = sc_cur;
        uint64_t r0_nxt = r0_cur, r1_nxt = r1_cur;
        if (kg_nxt < kg_end) {
            sc_nxt = __builtin_bit_cast(_Float16, __builtin_nontemporal_load(sc_base + (size_t)kg_nxt * 16u + (uint32_t)lane16));
            const uint64_t *wtn = wt_base + (size_t)kg_nxt * 64u;
            r0_nxt = __builtin_nontemporal_load(wtn + lane);
            r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
        }
        const uint32_t k_grp = kg << 5u;
        q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0};
        q4_dense_f16x8 av1 = {0,0,0,0,0,0,0,0};
        if (m_valid) {
            const uint16_t *xp = x_f16 + (size_t)gr * K + k_grp + (uint32_t)(khalf * 8);
            av0 = *reinterpret_cast<const q4_dense_f16x8 *>(xp);
            av1 = *reinterpret_cast<const q4_dense_f16x8 *>(xp + 16u);
            if (iwr != nullptr) {
                const uint16_t *ip = iwr + k_grp + (uint32_t)(khalf * 8);
                q4_dense_f16x8 iv0, iv1;
                if constexpr (INJ_IS_F16) {
                    iv0 = *reinterpret_cast<const q4_dense_f16x8 *>(ip);
                    iv1 = *reinterpret_cast<const q4_dense_f16x8 *>(ip + 16u);
                } else {
                    iv0 = q4_load_bf16x8_as_f16x8(ip);
                    iv1 = q4_load_bf16x8_as_f16x8(ip + 16u);
                }
                const uint4 au0 = __builtin_bit_cast(uint4, av0);
                const uint4 au1 = __builtin_bit_cast(uint4, av1);
                const uint4 iu0 = __builtin_bit_cast(uint4, iv0);
                const uint4 iu1 = __builtin_bit_cast(uint4, iv1);
                acc_inj = q4_fdot2(iu0.x, au0.x, acc_inj);
                acc_inj = q4_fdot2(iu0.y, au0.y, acc_inj);
                acc_inj = q4_fdot2(iu0.z, au0.z, acc_inj);
                acc_inj = q4_fdot2(iu0.w, au0.w, acc_inj);
                acc_inj = q4_fdot2(iu1.x, au1.x, acc_inj);
                acc_inj = q4_fdot2(iu1.y, au1.y, acc_inj);
                acc_inj = q4_fdot2(iu1.z, au1.z, acc_inj);
                acc_inj = q4_fdot2(iu1.w, au1.w, acc_inj);
            }
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(r0_cur, sc_cur), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(r1_cur, sc_cur), acc);
        sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
    }

    __shared__ float s_red[4][16][16];
    __shared__ float s_inj[4][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[e];
    if (iwr != nullptr) {
        acc_inj += q4_halfwave_partner(acc_inj);
        if (khalf == 0 && m_valid) s_inj[wave][lane16] = acc_inj;
    }
    __syncthreads();
    if (wave == 0) {
        const size_t stride_d = (size_t)M * low;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t out_r = m0 + lr;
            if (out_r < M) {
                part_down[(size_t)sk * stride_d + (size_t)out_r * low + col] =
                    s_red[0][lr][lane16] + s_red[1][lr][lane16]
                  + s_red[2][lr][lane16] + s_red[3][lr][lane16];
            }
        }
        if (iwr != nullptr && khalf == 0 && m_valid) {
            const size_t stride_i = (size_t)M * 4u;
            part_inj[(size_t)sk * stride_i + (size_t)gr * 4u + nt] =
                s_inj[0][lane16] + s_inj[1][lane16] + s_inj[2][lane16] + s_inj[3][lane16];
        }
    }
#else
    (void)x_f16; (void)down_w_tiled; (void)down_sc_tiled; (void)inj_w;
    (void)part_down; (void)part_inj; (void)M; (void)K; (void)low;
#endif
}

/*
 * Pass 14 8-Wave (256 threads = 16 waves/CU, 2-deep weight prefetch, 4 KB epilogue LDS!) HC Up + Mix:
 *   - FUSED_PART == 1: reduces L2-resident part_down[8, M, 256] -> act AND part_inj[8, M, 4] -> inj_bf16_out
 *     with ZERO global fence/atomics, then runs 8-wave (4 streams x 2 wk) WMMA hc.up + sigmoid + mix!
 *   - FUSED_PART == 0: prefill path (M > 16) reading pre-computed BF16 act_in & x_norm.
 */
template <int FUSED_PART>
__global__ void __launch_bounds__(256) q4_hc_up_mix_wmma_kernel(
    const float    *__restrict__ part_down,     /* [8, M, 256] F32 (when FUSED_PART == 1) */
    const float    *__restrict__ part_inj,      /* [8, M, 4] F32 nullable */
    const uint16_t *__restrict__ act_bf16,      /* [M, 256] BF16 (when FUSED_PART == 0) */
    uint16_t       *__restrict__ inj_bf16_out,  /* [M, 4] BF16 nullable */
    const uint64_t *__restrict__ up_w_tiled,    /* [4*D/16, 8, 2, 32] */
    const uint16_t *__restrict__ up_sc_tiled,   /* [4*D/16, 8, 16] F16 */
    const uint16_t *__restrict__ x_norm,        /* [M, 4, D] FP16 (FUSED_PART==1) or BF16 (0) */
    uint16_t       *__restrict__ mixed_out,     /* [M, D] BF16 */
    uint32_t        M,
    uint32_t        D
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; /* 0..7: s = wave >> 1 (0..3), wk = wave & 1 (0..1) */
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t d0 = blockIdx.x * 16u;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t m_active = (M > m0) ? ((M - m0 < 16u) ? (M - m0) : 16u) : 0u;
    if (d0 >= D || m_active == 0u) return;

    __shared__ union {
        _Float16 act[16][256]; /* 8 KB */
        float    wk1[4][16][16]; /* 4 KB */
    } smem;

    if constexpr (FUSED_PART) {
        const uint32_t c = threadIdx.x; /* 0..255 */
        const size_t stride_d = (size_t)M * 256u;
        for (uint32_t r = 0u; r < m_active; ++r) {
            const size_t off = (size_t)(m0 + r) * 256u + c;
            float tot = part_down[0u * stride_d + off] + part_down[1u * stride_d + off]
                      + part_down[2u * stride_d + off] + part_down[3u * stride_d + off]
                      + part_down[4u * stride_d + off] + part_down[5u * stride_d + off]
                      + part_down[6u * stride_d + off] + part_down[7u * stride_d + off];
            float v = q4_round_bf16(q4_round_bf16(tot) * 0.25f);
            smem.act[r][c] = (_Float16)q4_round_bf16(q4_silu(v));
        }
        if (blockIdx.x == 0u && part_inj != nullptr && inj_bf16_out != nullptr && c < 4u) {
            const size_t stride_i = (size_t)M * 4u;
            for (uint32_t r = 0u; r < m_active; ++r) {
                const size_t off = (size_t)(m0 + r) * 4u + c;
                float tot = part_inj[0u * stride_i + off] + part_inj[1u * stride_i + off]
                          + part_inj[2u * stride_i + off] + part_inj[3u * stride_i + off]
                          + part_inj[4u * stride_i + off] + part_inj[5u * stride_i + off]
                          + part_inj[6u * stride_i + off] + part_inj[7u * stride_i + off];
                float v = q4_round_bf16(q4_round_bf16(tot) * 0.25f);
                inj_bf16_out[off] = q4_f32_to_bf16(2.0f * q4_round_bf16(q4_sigmoid(v)));
            }
        }
    } else {
        for (uint32_t r = (uint32_t)wave; r < m_active; r += 8u) {
            *reinterpret_cast<q4_dense_f16x8 *>(smem.act[r] + lane * 8) =
                q4_load_bf16x8_as_f16x8(act_bf16 + (size_t)(m0 + r) * 256u + (uint32_t)(lane * 8));
        }
    }
    __syncthreads();

    const uint32_t s = (uint32_t)(wave >> 1);
    const uint32_t wk = (uint32_t)(wave & 1);
    const uint32_t nt = (s * D + d0) >> 4u;
    const uint64_t *w_base = up_w_tiled + ((size_t)nt * 8u) * 64u;
    const uint16_t *sc_base = up_sc_tiled + ((size_t)nt * 8u) * 16u;

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t g0 = wk * 4u;
    _Float16 sc_cur = __builtin_bit_cast(_Float16, __builtin_nontemporal_load(sc_base + (size_t)g0 * 16u + (uint32_t)lane16));
    uint64_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)g0 * 64u + lane);
    uint64_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)g0 * 64u + 32u + lane);

#pragma unroll
    for (uint32_t gi = 0u; gi < 4u; ++gi) {
        const uint32_t g = g0 + gi;
        _Float16 sc_nxt = sc_cur;
        uint64_t r0_nxt = r0_cur, r1_nxt = r1_cur;
        if (gi + 1u < 4u) {
            sc_nxt = __builtin_bit_cast(_Float16, __builtin_nontemporal_load(sc_base + (size_t)(g + 1u) * 16u + (uint32_t)lane16));
            const uint64_t *wtn = w_base + (size_t)(g + 1u) * 64u;
            r0_nxt = __builtin_nontemporal_load(wtn + lane);
            r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
        }
        const uint32_t k_grp = g * 32u;
        q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0};
        q4_dense_f16x8 av1 = {0,0,0,0,0,0,0,0};
        if ((uint32_t)lane16 < m_active) {
            const _Float16 *ap = smem.act[lane16] + k_grp + (uint32_t)(khalf * 8);
            av0 = *reinterpret_cast<const q4_dense_f16x8 *>(ap);
            av1 = *reinterpret_cast<const q4_dense_f16x8 *>(ap + 16u);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(r0_cur, sc_cur), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(r1_cur, sc_cur), acc);
        sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
    }
    __syncthreads();

    const uint32_t r_base = (uint32_t)(khalf * 8);
    const uint32_t d_col = d0 + (uint32_t)lane16;
    if (wk == 1u) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = r_base + (uint32_t)e;
            if (lr < m_active) smem.wk1[s][lr][lane16] = acc[e];
        }
    }
    __syncthreads();

    if (wk == 0u) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = r_base + (uint32_t)e;
            if (lr < m_active) {
                const float g = q4_round_bf16(q4_sigmoid(q4_round_bf16(acc[e] + smem.wk1[s][lr][lane16])));
                const uint16_t raw_x = x_norm[((size_t)(m0 + lr) * 4u + s) * D + d_col];
                const float xv = FUSED_PART ? (float)__builtin_bit_cast(_Float16, raw_x) : q4_bf16_to_f32(raw_x);
                smem.wk1[s][lr][lane16] = q4_round_bf16(g * xv);
            }
        }
    }
    __syncthreads();

    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = r_base + (uint32_t)e;
            if (lr < m_active) {
                float tot = smem.wk1[0][lr][lane16] + smem.wk1[1][lr][lane16]
                          + smem.wk1[2][lr][lane16] + smem.wk1[3][lr][lane16];
                mixed_out[(size_t)(m0 + lr) * D + d_col] = q4_f32_to_bf16(tot * 0.25f);
            }
        }
    }
#else
    (void)part_down; (void)part_inj; (void)act_bf16; (void)inj_bf16_out;
    (void)up_w_tiled; (void)up_sc_tiled; (void)x_norm; (void)mixed_out; (void)M; (void)D;
#endif
}

/*
 * Pass 14 TP=1 Fused MoE Reduce + HC Residual Inject + RMSNorm -> FP16 x_norm:
 * Grid: dim3(4, M), Block: 256 (each thread handles 8 contiguous dims, 128-bit float4/uint4!).
 * Eliminates 40 q4_hc_norm_inject_kernel launches + 40 branch_bf16 roundtrips per step!
 */
__global__ void __launch_bounds__(256) q4_moe_reduce_hc_norm_inject_kernel(
    const float    *__restrict__ down_tmp,     /* [M * 8, D] F32 */
    const uint32_t *__restrict__ top_ids,      /* [M * 8] */
    const float    *__restrict__ sh_out_f32,   /* [M, D] F32 */
    const float    *__restrict__ sh_gate_f32,  /* [M] F32 */
    uint16_t       *__restrict__ h,            /* [M, 4, D] BF16 in/out */
    const uint16_t *__restrict__ prev_inj,     /* [M, 4] BF16 */
    uint16_t       *__restrict__ x_f16_out,    /* [M, 4, D] FP16 */
    const float    *__restrict__ hc_norm,      /* [D] F32 */
    uint32_t        D,
    uint32_t        expert_start,
    uint32_t        expert_count,
    float           eps
) {
    __shared__ float smem[8];
    __shared__ uint8_t s_ok[8];
    const uint32_t s = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d0 = tid * 8u;
    if (tid < 8u) {
        uint32_t eid = top_ids[(size_t)r * 8u + tid];
        s_ok[tid] = (eid >= expert_start && eid < (expert_start + expert_count)) ? 1u : 0u;
    }
    __syncthreads();

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (d0 < D) {
        const uint32_t e_base = r * 8u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (s_ok[k]) {
                const float *dp = down_tmp + (size_t)(e_base + k) * D + d0;
                const float4 v0 = *reinterpret_cast<const float4 *>(dp);
                const float4 v1 = *reinterpret_cast<const float4 *>(dp + 4u);
                a[0] += v0.x; a[1] += v0.y; a[2] += v0.z; a[3] += v0.w;
                a[4] += v1.x; a[5] += v1.y; a[6] += v1.z; a[7] += v1.w;
            }
        }
        const float sg = q4_sigmoid(sh_gate_f32[r]);
        const float *sp = sh_out_f32 + (size_t)r * D + d0;
        const float4 sh0 = *reinterpret_cast<const float4 *>(sp);
        const float4 sh1 = *reinterpret_cast<const float4 *>(sp + 4u);
        const float b[8] = {
            q4_round_bf16(fmaf(sg, sh0.x, a[0])), q4_round_bf16(fmaf(sg, sh0.y, a[1])),
            q4_round_bf16(fmaf(sg, sh0.z, a[2])), q4_round_bf16(fmaf(sg, sh0.w, a[3])),
            q4_round_bf16(fmaf(sg, sh1.x, a[4])), q4_round_bf16(fmaf(sg, sh1.y, a[5])),
            q4_round_bf16(fmaf(sg, sh1.z, a[6])), q4_round_bf16(fmaf(sg, sh1.w, a[7]))
        };
        const float iw = q4_bf16_to_f32(prev_inj[(size_t)r * 4u + s]);
        uint16_t *hp = h + ((size_t)r * 4u + s) * D + d0;
        const uint4 hr = *reinterpret_cast<const uint4 *>(hp);
        const uint16_t *hu = reinterpret_cast<const uint16_t *>(&hr);
        uint16_t hout[8];
        float hv[8], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            hv[j] = q4_round_bf16(q4_bf16_to_f32(hu[j]) + q4_round_bf16(b[j] * iw));
            hout[j] = q4_f32_to_bf16(hv[j]);
            ss = fmaf(hv[j], hv[j], ss);
        }
        *reinterpret_cast<uint4 *>(hp) = *reinterpret_cast<const uint4 *>(hout);
        const float inv = rsqrtf(q4_block_sum(ss, smem) / (float)D + eps);
        const float4 nw0 = *reinterpret_cast<const float4 *>(hc_norm + (size_t)s * D + d0);
        const float4 nw1 = *reinterpret_cast<const float4 *>(hc_norm + (size_t)s * D + d0 + 4u);
        const float nwa[8] = { nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w };
        _Float16 xo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xo[j] = (_Float16)q4_round_bf16(hv[j] * inv * nwa[j]);
        *reinterpret_cast<uint4 *>(x_f16_out + ((size_t)r * 4u + s) * D + d0) = *reinterpret_cast<const uint4 *>(xo);
    } else {
        (void)q4_block_sum(0.0f, smem);
    }
}

/* Exact INT8_W32_TILED rescore of top-K_cand INT4-screened lm_head candidates (greedy parity!). */
__global__ void __launch_bounds__(256) q4_lm_head_rescore_i8_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint64_t *__restrict__ w_tiled,
    const uint16_t *__restrict__ sc_tiled,
    const uint32_t *__restrict__ cand_ids,
    uint32_t       *__restrict__ out_tok,
    float          *__restrict__ out_max,
    uint32_t        K,
    uint32_t        vocab_start,
    uint32_t        K_cand
) {
    __shared__ _Float16 s_x[2048];
    __shared__ float    s_bv[8];
    __shared__ uint32_t s_bi[8];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t ng = K >> 5u;

    for (uint32_t k = tid * 8u; k < K; k += 2048u) {
        *reinterpret_cast<q4_dense_f16x8 *>(s_x + k) =
            q4_load_bf16x8_as_f16x8(x_bf16 + (size_t)r * K + k);
    }
    __syncthreads();

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t c = wave; c < K_cand; c += 8u) {
        const uint32_t gid = cand_ids[(size_t)r * K_cand + c];
        if (gid < vocab_start) continue;
        const uint32_t lrow = gid - vocab_start;
        const uint32_t nt = lrow >> 4u;
        const uint32_t row16 = lrow & 15u;
        float acc = 0.0f;
        for (uint32_t kg = lane; kg < ng; kg += 32u) {
            const size_t tg = (size_t)nt * ng + kg;
            const _Float16 sc = __builtin_bit_cast(_Float16, sc_tiled[tg * 16u + row16]);
            const uint64_t *wp = w_tiled + tg * 64u;
            const uint32_t k0 = kg << 5u;
            const uint4 x0 = *reinterpret_cast<const uint4 *>(s_x + k0);
            const uint4 x1 = *reinterpret_cast<const uint4 *>(s_x + k0 + 8u);
            const uint4 x2 = *reinterpret_cast<const uint4 *>(s_x + k0 + 16u);
            const uint4 x3 = *reinterpret_cast<const uint4 *>(s_x + k0 + 24u);
            const uint4 w0 = __builtin_bit_cast(uint4, q4_dequant_i8x8_to_f16x8(wp[row16], sc));
            const uint4 w1 = __builtin_bit_cast(uint4, q4_dequant_i8x8_to_f16x8(wp[16u + row16], sc));
            const uint4 w2 = __builtin_bit_cast(uint4, q4_dequant_i8x8_to_f16x8(wp[32u + row16], sc));
            const uint4 w3 = __builtin_bit_cast(uint4, q4_dequant_i8x8_to_f16x8(wp[48u + row16], sc));
            acc = q4_fdot2(w0.x, x0.x, acc); acc = q4_fdot2(w0.y, x0.y, acc);
            acc = q4_fdot2(w0.z, x0.z, acc); acc = q4_fdot2(w0.w, x0.w, acc);
            acc = q4_fdot2(w1.x, x1.x, acc); acc = q4_fdot2(w1.y, x1.y, acc);
            acc = q4_fdot2(w1.z, x1.z, acc); acc = q4_fdot2(w1.w, x1.w, acc);
            acc = q4_fdot2(w2.x, x2.x, acc); acc = q4_fdot2(w2.y, x2.y, acc);
            acc = q4_fdot2(w2.z, x2.z, acc); acc = q4_fdot2(w2.w, x2.w, acc);
            acc = q4_fdot2(w3.x, x3.x, acc); acc = q4_fdot2(w3.y, x3.y, acc);
            acc = q4_fdot2(w3.z, x3.z, acc); acc = q4_fdot2(w3.w, x3.w, acc);
        }
        const float logit = q4_wave_sum(acc);
        if (logit > bv || (logit == bv && gid < bi)) { bv = logit; bi = gid; }
    }
    if (lane == 0u) { s_bv[wave] = bv; s_bi[wave] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_bv[0]; uint32_t gi = s_bi[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_bv[w] > gv || (s_bv[w] == gv && s_bi[w] < gi)) { gv = s_bv[w]; gi = s_bi[w]; }
        }
        out_tok[r] = gi;
        out_max[r] = gv;
    }
}

#endif /* Q4_HIP_HC_WMMA_HPP */
