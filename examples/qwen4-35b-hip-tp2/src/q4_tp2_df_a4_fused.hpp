/*
 * q4_tp2_df_a4_fused.hpp — Single-launch 64-WG fused DFlash2 kernels for TP=2 c=1 (M <= 8):
 *   1. q4_tp2_df_rms_kp_conv_a4_qkv_k: fuses P2P wait + dyn_conv + RMSNorm + kp + conv + Affine-4 QKV.
 *   2. q4_tp2_df_qk_attn_o_proj_p2p_m8_k: fuses Q/K RMSNorm+RoPE+attn (exp2f/__sincosf/pow2 mask) +
 *      Affine-4 o_proj + FP16 P2P push with overlapped o_proj weight prefetch (-5 AQL gaps/step).
 */
#ifndef Q4_TP2_DF_A4_FUSED_HPP
#define Q4_TP2_DF_A4_FUSED_HPP

#if defined(__gfx1200__) || defined(__gfx1201__)
template <int PRE_MODE>
__device__ __forceinline__ void q4_tp2_df_phase01_m8_body(
    const uint16_t *__restrict__ src0, const uint16_t *__restrict__ prev_base_k,
    const uint16_t *__restrict__ local_recv_base, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t rank, size_t slot_u16,
    uint16_t *__restrict__ h_inout, const float *__restrict__ next_w, uint16_t *__restrict__ d_xn,
    const uint64_t *__restrict__ kp_w, const uint16_t *__restrict__ kp_sc,
    const uint16_t *__restrict__ kp_base_k, uint16_t *__restrict__ d_dyn, uint16_t *__restrict__ d_conv_out,
    uint32_t *__restrict__ sync_flags, uint32_t *__restrict__ conv_done, uint32_t cslot,
    uint32_t M, uint32_t block_rows, float eps, float (*s_red)[8][32]
) {
    (void)PRE_MODE;
    constexpr uint32_t D = 2048u, N = 512u, ng = 64u, groups = 128u;
    const uint32_t bx = blockIdx.x;
    if (bx >= 16u) return;

    __shared__ float smem[8];
    __shared__ uint32_t s_gen, s_ep;
    if (threadIdx.x == 0u) s_gen = __scoped_atomic_load_n(&sync_flags[4u], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    __syncthreads();
    const uint32_t target_gen = s_gen;

    const uint32_t t0 = bx;
    if (t0 < M) {
        const uint32_t c0 = threadIdx.x * 8u, g = c0 >> 4u;
        const uint16_t *dr = d_dyn + (size_t)t0 * 4u * groups;
        const float d0 = q4_bf16_to_f32(dr[(size_t)2u * groups + g]);
        const uint4 rb0 = *reinterpret_cast<const uint4 *>(prev_base_k + (size_t)2u * D + c0);
        const uint4 rr  = *reinterpret_cast<const uint4 *>(h_inout + (size_t)t0 * D + c0);
        const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
        const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);
        float acc[8], vf[8], ss = 0.0f;
        if (threadIdx.x == 0u) {
            const uint32_t ep = __scoped_atomic_load_n(dev_epoch + 48u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            s_ep = ep;
            if (bx == 0u) {
                while (__atomic_load_n(local_flag + 128u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                __scoped_atomic_store_n(dev_epoch + 49u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(dev_epoch + 49u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ep)
                    __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        const uint16_t *peer_f16 = local_recv_base + (size_t)(s_ep & 1u) * slot_u16;
        float lv0[8], pv0[8];
        q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(src0 + (size_t)t0 * D + c0), lv0);
        q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)t0 * D + c0), pv0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x0 = q4_round_bf16((rank == 0u) ? (lv0[j] + pv0[j]) : (pv0[j] + lv0[j]));
            acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * x0;
        }
        if ((t0 % block_rows) >= 1u) {
            const float d1 = q4_bf16_to_f32(dr[(size_t)3u * groups + g]);
            const uint4 rb1 = *reinterpret_cast<const uint4 *>(prev_base_k + (size_t)3u * D + c0);
            const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
            float lv1[8], pv1[8];
            q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(src0 + (size_t)(t0 - 1u) * D + c0), lv1);
            q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)(t0 - 1u) * D + c0), pv1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x1 = q4_round_bf16((rank == 0u) ? (lv1[j] + pv1[j]) : (pv1[j] + lv1[j]));
                acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, x1, acc[j]);
            }
        }
        uint16_t yh[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t b = q4_f32_to_bf16(acc[j] + q4_bf16_to_f32(rp[j]));
            yh[j] = b; vf[j] = q4_bf16_to_f32(b); ss = fmaf(vf[j], vf[j], ss);
        }
        *reinterpret_cast<uint4 *>(h_inout + (size_t)t0 * D + c0) = *reinterpret_cast<const uint4 *>(yh);
        const float inv = rsqrtf(q4_block_sum(ss, smem) * (1.0f / 2048.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4 *>(next_w + c0);
        const float4 w1 = *reinterpret_cast<const float4 *>(next_w + c0 + 4u);
        uint16_t yo[8] = {
            q4_f32_to_bf16((vf[0] * inv) * w0.x), q4_f32_to_bf16((vf[1] * inv) * w0.y),
            q4_f32_to_bf16((vf[2] * inv) * w0.z), q4_f32_to_bf16((vf[3] * inv) * w0.w),
            q4_f32_to_bf16((vf[4] * inv) * w1.x), q4_f32_to_bf16((vf[5] * inv) * w1.y),
            q4_f32_to_bf16((vf[6] * inv) * w1.z), q4_f32_to_bf16((vf[7] * inv) * w1.w)
        };
        *reinterpret_cast<uint4 *>(d_xn + (size_t)t0 * D + c0) = *reinterpret_cast<const uint4 *>(yo);
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(&sync_flags[0], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == 15u) {
            __scoped_atomic_store_n(&sync_flags[0], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&sync_flags[4u], target_gen, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&sync_flags[4u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < target_gen)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt_a = (bx < 8u) ? bx : (bx + 8u), nt_b = nt_a + 8u;
    const bool mv = (lane16 < (int)M && lane16 < 8);
    const uint16_t *sca_base = kp_sc + ((size_t)nt_a * ng) * 16u;
    const uint16_t *scb_base = kp_sc + ((size_t)nt_b * ng) * 16u;
    const uint64_t *wa_base  = kp_w  + ((size_t)nt_a * ng) * 64u;
    const uint64_t *wb_base  = kp_w  + ((size_t)nt_b * ng) * 64u;

    q4_f32x8 acc0 = {}, acc1 = {};
    for (uint32_t kg = (uint32_t)wave; kg < ng; kg += 8u) {
        const uint16_t sca = __builtin_nontemporal_load(sca_base + (size_t)kg * 16u + (uint32_t)lane16);
        const uint64_t ra0 = __builtin_nontemporal_load(wa_base  + (size_t)kg * 64u + lane);
        const uint64_t ra1 = __builtin_nontemporal_load(wa_base  + (size_t)kg * 64u + 32u + lane);
        const uint16_t scb = __builtin_nontemporal_load(scb_base + (size_t)kg * 16u + (uint32_t)lane16);
        const uint64_t rb0 = __builtin_nontemporal_load(wb_base  + (size_t)kg * 64u + lane);
        const uint64_t rb1 = __builtin_nontemporal_load(wb_base  + (size_t)kg * 64u + 32u + lane);
        q4_dense_f16x8 av0 = {}, av1 = {};
        if (mv) {
            const uint16_t *xp = d_xn + (size_t)lane16 * D + (kg << 5u) + (uint32_t)(khalf * 8);
            av0 = q4_load_bf16x8_as_f16x8(xp);
            av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
        }
        const _Float16 ha = __builtin_bit_cast(_Float16, sca), hb = __builtin_bit_cast(_Float16, scb);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(ra0, ha), acc0);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(ra1, ha), acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(rb0, hb), acc1);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(rb1, hb), acc1);
    }

    if (khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][e][lane16] = acc0[e];
            s_red[wave][e][16 + lane16] = acc1[e];
        }
    }
    __syncthreads();

    const uint32_t col = ((lane < 16) ? (nt_a << 4u) : (nt_b << 4u)) + (uint32_t)lane16;
    if ((uint32_t)wave < M) {
        const float tot = (s_red[0][wave][lane] + s_red[1][wave][lane]) + (s_red[2][wave][lane] + s_red[3][wave][lane])
                        + (s_red[4][wave][lane] + s_red[5][wave][lane]) + (s_red[6][wave][lane] + s_red[7][wave][lane]);
        const uint16_t bf = q4_f32_to_bf16(tot);
        d_dyn[(size_t)wave * N + col] = bf;
        s_red[0][wave][lane] = q4_bf16_to_f32(bf);
    }
    if (bx >= 8u) return;
    __syncthreads();

    const uint32_t c0 = bx * 256u + (uint32_t)lane * 8u, g_loc = (uint32_t)(lane >> 1);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(kp_base_k + c0);
    const uint4 rb1 = *reinterpret_cast<const uint4 *>(kp_base_k + D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
    if ((uint32_t)wave < M) {
        const float d0 = s_red[0][wave][g_loc];
        const uint4 rx0 = *reinterpret_cast<const uint4 *>(d_xn + (size_t)wave * D + c0);
        const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);
        if (((uint32_t)wave % block_rows) >= 1u) {
            const float d1 = s_red[0][wave][16u + g_loc];
            const uint4 rx1 = *reinterpret_cast<const uint4 *>(d_xn + (size_t)(wave - 1) * D + c0);
            const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
        }
        uint16_t yo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) yo[j] = q4_f32_to_bf16(acc[j]);
        *reinterpret_cast<uint4 *>(d_conv_out + (size_t)wave * D + c0) = *reinterpret_cast<const uint4 *>(yo);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        __scoped_atomic_fetch_add(conv_done + cslot, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
}
#endif

/* 64-WG fused rms_kp_dyn_conv + TP=2 Affine-4 QKV (M <= 8). */
template <int PRE_MODE>
__global__ void __launch_bounds__(256) q4_tp2_df_rms_kp_conv_a4_qkv_k(
    const uint16_t *__restrict__ src0, const uint32_t *__restrict__ tokens,
    const uint16_t *__restrict__ prev_base_k, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ local_flag, uint32_t *__restrict__ dev_epoch,
    uint32_t rank, size_t slot_u16,
    uint16_t *__restrict__ h_inout, const float *__restrict__ next_w, uint16_t *__restrict__ d_xn,
    const uint64_t *__restrict__ kp_w, const uint16_t *__restrict__ kp_sc,
    const uint16_t *__restrict__ kp_base_k, uint16_t *__restrict__ d_dyn, uint16_t *__restrict__ d_conv_out,
    uint32_t *__restrict__ sync_flags, uint32_t *__restrict__ conv_done,
    uint32_t M, uint32_t block_rows, float eps,
    const Q4DfProposeArgs *__restrict__ d_prop_map, Q4DfProposeArgs *__restrict__ d_prop_dst,
    Q4TiledI8MultiArgs qkv_args
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ float s_red[8][8][32];
    __shared__ uint32_t sh_cslot;
    const uint32_t wg = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    if (threadIdx.x == 0u) sh_cslot = __scoped_atomic_load_n(conv_done + 2u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
    __syncthreads();
    const uint32_t cslot = sh_cslot;

    if (wg < 16u) {
        (void)tokens; (void)d_prop_map; (void)d_prop_dst;
        q4_tp2_df_phase01_m8_body<PRE_MODE>(src0, prev_base_k, local_recv_base, local_flag, dev_epoch,
            rank, slot_u16, h_inout, next_w, d_xn, kp_w, kp_sc, kp_base_k, d_dyn, d_conv_out,
            sync_flags, conv_done, cslot, M, block_rows, eps, s_red);
        __syncthreads();
    }

    constexpr uint32_t K = 2048u, ng = 64u;
    const uint32_t tot_nt = qkv_args.nt_off[qkv_args.count];
    const uint32_t w_idx = (wg + 48u) & 63u;
    const bool m_valid = ((uint32_t)lane16 < M) && (lane16 < 8);
    uint32_t pi0 = 0u, nt0 = 0u;
    uint32_t sc_pf = 0u, r0_pf = 0u, r1_pf = 0u;
    const uint32_t *sc_b0 = nullptr, *w_b0 = nullptr;
    if (w_idx < tot_nt) {
        while (pi0 + 1u < qkv_args.count && w_idx >= qkv_args.nt_off[pi0 + 1u]) ++pi0;
        nt0 = w_idx - qkv_args.nt_off[pi0];
        sc_b0 = reinterpret_cast<const uint32_t *>(qkv_args.sc[pi0]) + ((size_t)nt0 * ng) * 16u;
        w_b0 = static_cast<const uint32_t *>(qkv_args.w[pi0]) + ((size_t)nt0 * ng) * 64u;
        sc_pf = __builtin_nontemporal_load(sc_b0 + (size_t)wave * 16u + (uint32_t)lane16);
        r0_pf = __builtin_nontemporal_load(w_b0 + (size_t)wave * 64u + lane);
        r1_pf = __builtin_nontemporal_load(w_b0 + (size_t)wave * 64u + 32u + lane);
    }

    if (threadIdx.x == 0u) {
        while (__scoped_atomic_load_n(conv_done + cslot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 8u)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    for (uint32_t g_nt = w_idx; g_nt < tot_nt; g_nt += 64u) {
        uint32_t pi = pi0, nt = nt0;
        const uint32_t *sc_b = sc_b0, *w_b = w_b0;
        uint32_t sc_c = sc_pf, r0_c = r0_pf, r1_c = r1_pf;
        if (g_nt != w_idx) {
            pi = 0u;
            while (pi + 1u < qkv_args.count && g_nt >= qkv_args.nt_off[pi + 1u]) ++pi;
            nt = g_nt - qkv_args.nt_off[pi];
            sc_b = reinterpret_cast<const uint32_t *>(qkv_args.sc[pi]) + ((size_t)nt * ng) * 16u;
            w_b = static_cast<const uint32_t *>(qkv_args.w[pi]) + ((size_t)nt * ng) * 64u;
            sc_c = __builtin_nontemporal_load(sc_b + (size_t)wave * 16u + (uint32_t)lane16);
            r0_c = __builtin_nontemporal_load(w_b + (size_t)wave * 64u + lane);
            r1_c = __builtin_nontemporal_load(w_b + (size_t)wave * 64u + 32u + lane);
        }
        q4_f32x8 acc = {};
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += 8u) {
            const uint32_t kgn = kg + 8u;
            uint32_t sc_n = 0u, r0_n = 0u, r1_n = 0u;
            if (kgn < ng) {
                sc_n = __builtin_nontemporal_load(sc_b + (size_t)kgn * 16u + (uint32_t)lane16);
                r0_n = __builtin_nontemporal_load(w_b + (size_t)kgn * 64u + lane);
                r1_n = __builtin_nontemporal_load(w_b + (size_t)kgn * 64u + 32u + lane);
            }
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const uint16_t *xp = d_conv_out + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r0_c, sc_c), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r1_c, sc_c), acc);
            sc_c = sc_n; r0_c = r0_n; r1_c = r1_n;
        }
        if (khalf == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[wave][e][lane16] = acc[e];
        }
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            const uint32_t col = (nt << 4u) + (uint32_t)lane16;
            const uint32_t N = qkv_args.N[pi];
            uint16_t *y_out = static_cast<uint16_t *>(qkv_args.y[pi]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if ((uint32_t)e < M) {
                    const float tot = (s_red[0][e][lane16] + s_red[1][e][lane16]) + (s_red[2][e][lane16] + s_red[3][e][lane16])
                                    + (s_red[4][e][lane16] + s_red[5][e][lane16]) + (s_red[6][e][lane16] + s_red[7][e][lane16]);
                    y_out[(size_t)e * N + col] = q4_f32_to_bf16(tot);
                }
            }
        }
        if (g_nt + 64u < tot_nt) __syncthreads();
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(conv_done + 3u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 63u) {
            __scoped_atomic_store_n(conv_done + 3u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            const uint32_t nc = cslot ^ 1u;
            __scoped_atomic_store_n(conv_done + nc, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(conv_done + 2u, nc, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
#else
    (void)src0; (void)tokens; (void)prev_base_k; (void)local_recv_base; (void)local_flag; (void)dev_epoch;
    (void)rank; (void)slot_u16; (void)h_inout; (void)next_w; (void)d_xn; (void)kp_w; (void)kp_sc;
    (void)kp_base_k; (void)d_dyn; (void)d_conv_out; (void)sync_flags; (void)conv_done; (void)M;
    (void)block_rows; (void)eps; (void)d_prop_map; (void)d_prop_dst; (void)qkv_args;
#endif
}

/* 64-WG fused DFlash2 Q/K RMSNorm+RoPE+Attention (48 WGs) + Affine-4 o_proj + FP16 P2P push (M <= 8, c=1). */
__global__ void __launch_bounds__(256) q4_tp2_df_qk_attn_o_proj_p2p_m8_k(
    const uint16_t *__restrict__ q_bf16, const uint16_t *__restrict__ k_bf16, const uint16_t *__restrict__ blk_v_bf16,
    const float *__restrict__ q_norm, const float *__restrict__ k_norm, const Q4DfProposeArgs *__restrict__ args,
    size_t layer_kv_elems, uint16_t *__restrict__ d_attn,
    const uint32_t *__restrict__ o_w, const uint32_t *__restrict__ o_sc,
    uint16_t *__restrict__ y_f16, uint16_t *__restrict__ peer_recv,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    uint32_t *__restrict__ attn_done, size_t slot_u16,
    uint32_t block_rows, uint32_t win, uint32_t is_causal, float neg_log2_theta, float eps, uint32_t rank
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ union {
        struct { float mx[8], ls[8], ov[8][128]; } attn;
        float s_red[8][8][32];
    } sm;
    __shared__ uint32_t sh_aslot, sh_ep;
    const uint32_t wg = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    if (threadIdx.x == 0u) sh_aslot = __scoped_atomic_load_n(attn_done + 2u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
    __syncthreads();
    const uint32_t aslot = sh_aslot;
    const uint32_t n_attn_wgs = 8u * block_rows;

    if (wg < n_attn_wgs) {
        const uint32_t qh = wg & 7u, r = wg >> 3u;
        const uint32_t d0 = (uint32_t)lane, d1 = d0 + 64u, d2 = d0 + 32u, d3 = d0 + 96u;
        auto norm_rope = [&](const uint16_t *src, const float *nw, uint32_t pos, float *dst) __attribute__((always_inline)) {
            const float a0 = q4_bf16_to_f32(src[d0]), a1 = q4_bf16_to_f32(src[d1]);
            const float a2 = q4_bf16_to_f32(src[d2]), a3 = q4_bf16_to_f32(src[d3]);
            const float inv = rsqrtf(q4_wave_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)))) * (1.0f / 128.0f) + eps);
            const float n0 = q4_round_bf16(a0 * inv * nw[d0]), n1 = q4_round_bf16(a1 * inv * nw[d1]);
            const float n2 = q4_round_bf16(a2 * inv * nw[d2]), n3 = q4_round_bf16(a3 * inv * nw[d3]);
            const float fp = (float)pos;
            float s0, c0, s1, c1;
            __sincosf(fp * exp2f(neg_log2_theta * ((float)d0 * (1.0f / 64.0f))), &s0, &c0);
            __sincosf(fp * exp2f(neg_log2_theta * ((float)d2 * (1.0f / 64.0f))), &s1, &c1);
            dst[d0] = fmaf(n0, c0, -n1 * s0); dst[d1] = fmaf(n0, s0, n1 * c0);
            dst[d2] = fmaf(n2, c1, -n3 * s1); dst[d3] = fmaf(n2, s1, n3 * c1);
        };
        if (wave == 0) norm_rope(q_bf16 + (r * 8u + qh) * 128u, q_norm, args->pos[r], sm.attn.ov[0]);
        __syncthreads();
        const float4 qv = reinterpret_cast<const float4 *>(sm.attn.ov[0])[lane];
        __syncthreads();

        const uint32_t ctx_len = args->kv_lens[0];
        constexpr float kScaleLog2 = 0.08838834764831845f * 1.44269504089f;
        const uint32_t win_mask = ((win & (win - 1u)) == 0u) ? (win - 1u) : 0u;
        float ov[4] = {0.f, 0.f, 0.f, 0.f};
        float mx = -INFINITY, lsum = 0.0f;
        const uint32_t end_pos = ctx_len + r;
        uint32_t ctx_start = (end_pos >= win) ? (end_pos + 1u - win) : 0u;
        if (ctx_start > ctx_len) ctx_start = ctx_len;
        const uint16_t *kr = args->k_cache[0] + layer_kv_elems + (size_t)rank * win * 128u;
        const uint16_t *vr = args->v_cache[0] + layer_kv_elems + (size_t)rank * win * 128u;

        for (uint32_t t = ctx_start + (uint32_t)wave; t < ctx_len; t += 8u) {
            const uint32_t rp = (win_mask != 0u) ? (t & win_mask) : (t % win);
            const uint64_t pk = reinterpret_cast<const uint64_t *>(kr + (size_t)rp * 128u)[lane];
            const uint64_t pv = reinterpret_cast<const uint64_t *>(vr + (size_t)rp * 128u)[lane];
            const float dot = fmaf(qv.w, q4_bf16_to_f32((uint16_t)(pk >> 48u)),
                              fmaf(qv.z, q4_bf16_to_f32((uint16_t)((pk >> 32u) & 0xFFFFu)),
                              fmaf(qv.y, q4_bf16_to_f32((uint16_t)((pk >> 16u) & 0xFFFFu)),
                                   qv.x * q4_bf16_to_f32((uint16_t)(pk & 0xFFFFu)))));
            const float sc = q4_wave_sum(dot) * kScaleLog2;
            const float nmx = fmaxf(mx, sc);
            const float p = exp2f(sc - nmx);
            const float a = (lsum > 0.0f) ? exp2f(mx - nmx) : 0.0f;
            lsum = fmaf(lsum, a, p);
            ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
            ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
            ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
            ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
            mx = nmx;
        }
        const uint32_t blk_lim = is_causal ? (r + 1u) : block_rows;
        if ((uint32_t)wave < blk_lim) {
            norm_rope(k_bf16 + (size_t)wave * 128u, k_norm, args->pos[wave], sm.attn.ov[wave]);
            __builtin_amdgcn_wave_barrier();
            const float4 kf = reinterpret_cast<const float4 *>(sm.attn.ov[wave])[lane];
            const uint64_t pv = reinterpret_cast<const uint64_t *>(blk_v_bf16 + (size_t)wave * 128u)[lane];
            const float dot = fmaf(qv.w, kf.w, fmaf(qv.z, kf.z, fmaf(qv.y, kf.y, qv.x * kf.x)));
            const float sc = q4_wave_sum(dot) * kScaleLog2;
            const float nmx = fmaxf(mx, sc);
            const float p = exp2f(sc - nmx);
            const float a = (lsum > 0.0f) ? exp2f(mx - nmx) : 0.0f;
            lsum = fmaf(lsum, a, p);
            ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
            ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
            ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
            ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
            mx = nmx;
        }
        if (lane == 0) { sm.attn.mx[wave] = mx; sm.attn.ls[wave] = lsum; }
        *reinterpret_cast<float4 *>(sm.attn.ov[wave] + lane * 4) = make_float4(ov[0], ov[1], ov[2], ov[3]);
        __syncthreads();
        if (wave == 0) {
            float gmx = sm.attn.mx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, sm.attn.mx[w]);
            float gls = 0.0f, go[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm.attn.ls[w] > 0.0f) {
                    const float sc = exp2f(sm.attn.mx[w] - gmx);
                    gls = fmaf(sm.attn.ls[w], sc, gls);
                    const float4 vo = *reinterpret_cast<const float4 *>(sm.attn.ov[w] + lane * 4);
                    go[0] = fmaf(vo.x, sc, go[0]); go[1] = fmaf(vo.y, sc, go[1]);
                    go[2] = fmaf(vo.z, sc, go[2]); go[3] = fmaf(vo.w, sc, go[3]);
                }
            }
            const float inv = (gls > 0.0f) ? (1.0f / gls) : 0.0f;
            const uint64_t pk = (uint64_t)q4_f32_to_bf16(go[0] * inv)
                              | ((uint64_t)q4_f32_to_bf16(go[1] * inv) << 16u)
                              | ((uint64_t)q4_f32_to_bf16(go[2] * inv) << 32u)
                              | ((uint64_t)q4_f32_to_bf16(go[3] * inv) << 48u);
            reinterpret_cast<uint64_t *>(d_attn + (r * 8u + qh) * 128u)[lane] = pk;
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0u) __scoped_atomic_fetch_add(attn_done + aslot, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }

    /* Pre-issue o_proj kg=wave weight loads BEFORE waiting on attn_done (overlaps HBM fetch with attention!). */
    const uint32_t nt0 = wg * 2u, kg_off = rank * 32u;
    const uint32_t *sc0_b = o_sc + ((size_t)nt0 * 64u + kg_off) * 16u, *sc1_b = sc0_b + 64u * 16u;
    const uint32_t *w0_b = o_w + ((size_t)nt0 * 64u + kg_off) * 64u, *w1_b = w0_b + 64u * 64u;
    uint32_t sc0_c = __builtin_nontemporal_load(sc0_b + (size_t)wave * 16u + (uint32_t)lane16);
    uint32_t r00_c = __builtin_nontemporal_load(w0_b + (size_t)wave * 64u + lane);
    uint32_t r01_c = __builtin_nontemporal_load(w0_b + (size_t)wave * 64u + 32u + lane);

    if (threadIdx.x == 0u) {
        while (__scoped_atomic_load_n(attn_done + aslot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < n_attn_wgs)
            __builtin_amdgcn_s_sleep(1);
        sh_ep = __scoped_atomic_load_n(dev_epoch + 48u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const bool m_valid = ((uint32_t)lane16 < block_rows) && (lane16 < 8);
    q4_f32x8 acc0 = {}, acc1 = {};
    for (uint32_t kg = (uint32_t)wave; kg < 32u; kg += 8u) {
        const uint32_t kgn = kg + 8u;
        const uint32_t sc1_c = __builtin_nontemporal_load(sc1_b + (size_t)kg * 16u + (uint32_t)lane16);
        const uint32_t r10_c = __builtin_nontemporal_load(w1_b + (size_t)kg * 64u + lane);
        const uint32_t r11_c = __builtin_nontemporal_load(w1_b + (size_t)kg * 64u + 32u + lane);
        q4_dense_f16x8 av0 = {}, av1 = {};
        if (m_valid) {
            const uint16_t *xp = d_attn + (size_t)lane16 * 1024u + (kg << 5u) + (uint32_t)(khalf * 8);
            av0 = q4_load_bf16x8_as_f16x8(xp);
            av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
        }
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r00_c, sc0_c), acc0);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r01_c, sc0_c), acc0);
        if (kgn < 32u) {
            sc0_c = __builtin_nontemporal_load(sc0_b + (size_t)kgn * 16u + (uint32_t)lane16);
            r00_c = __builtin_nontemporal_load(w0_b + (size_t)kgn * 64u + lane);
            r01_c = __builtin_nontemporal_load(w0_b + (size_t)kgn * 64u + 32u + lane);
        }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r10_c, sc1_c), acc1);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r11_c, sc1_c), acc1);
    }

    if (khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.s_red[wave][e][lane16] = acc0[e];
            sm.s_red[wave][e][16 + lane16] = acc1[e];
        }
    }
    __syncthreads();
    const uint32_t ep = sh_ep;
    const size_t p2p_off = (size_t)(ep & 1u) * slot_u16;
    const uint32_t col = (nt0 << 4u) + (uint32_t)lane;
    if ((uint32_t)wave < block_rows) {
        const float tot = (sm.s_red[0][wave][lane] + sm.s_red[1][wave][lane]) + (sm.s_red[2][wave][lane] + sm.s_red[3][wave][lane])
                        + (sm.s_red[4][wave][lane] + sm.s_red[5][wave][lane]) + (sm.s_red[6][wave][lane] + sm.s_red[7][wave][lane]);
        const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
        const uint32_t u0 = h_lo | (__shfl_xor(h_lo, 1, 32) << 16u);
        const uint32_t u1 = __shfl_xor(u0, 2, 32);
        const uint32_t u2 = __shfl_xor(u0, 4, 32);
        const uint32_t u3 = __shfl_xor(u1, 4, 32);
        if ((lane & 7) == 0) {
            const uint4 pk = make_uint4(u0, u1, u2, u3);
            const size_t idx = (size_t)wave * 2048u + col;
            *reinterpret_cast<uint4 *>(y_f16 + idx) = pk;
            *reinterpret_cast<uint4 *>(peer_recv + p2p_off + idx) = pk;
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(dev_block_done + 7u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 63u) {
            __scoped_atomic_store_n(dev_block_done + 7u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            const uint32_t nas = aslot ^ 1u;
            __scoped_atomic_store_n(attn_done + nas, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(attn_done + 2u, nas, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch + 48u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(peer_flag + 128u, ep, __ATOMIC_RELEASE);
        }
    }
#else
    (void)q_bf16; (void)k_bf16; (void)blk_v_bf16; (void)q_norm; (void)k_norm; (void)args; (void)layer_kv_elems;
    (void)d_attn; (void)o_w; (void)o_sc; (void)y_f16; (void)peer_recv; (void)peer_flag; (void)dev_epoch;
    (void)dev_block_done; (void)attn_done; (void)slot_u16; (void)block_rows; (void)win; (void)is_causal;
    (void)neg_log2_theta; (void)eps; (void)rank;
#endif
}

template <int PRE_MODE>
static inline bool q4_tp2_df_try_rms_kp_conv_a4_qkv(
    const uint16_t *src0, const uint32_t *tokens, const uint16_t *prev_base_k, const Q4Tp2Comm *comm,
    uint16_t *h_inout, const float *next_w, uint16_t *d_xn, const Q4DevProj &kp, const uint16_t *kp_base_k,
    uint16_t *d_dyn, uint16_t *d_conv_out, uint32_t *sync_flags, uint32_t *conv_done,
    uint32_t M, uint32_t D, uint32_t group_size, uint32_t block_rows, float eps,
    const Q4DevProj &qp, const Q4DevProj &k_proj, const Q4DevProj &vp,
    void *dq, void *dk, void *dv, uint32_t rank, hipStream_t stream,
    const Q4DfProposeArgs *d_prop_map = nullptr, Q4DfProposeArgs *d_prop_dst = nullptr
) {
    if (sync_flags == nullptr || conv_done == nullptr || kp.kind != Q4_PROJ_INT8_W32_TILED || kp.N != 512u || kp.K != 2048u
        || D != 2048u || group_size != 16u || M == 0u || M > 8u || block_rows == 0u || (16u % block_rows) != 0u
        || qp.kind != Q4_TP2_PROJ_AFFINE4 || k_proj.kind != Q4_TP2_PROJ_AFFINE4 || vp.kind != Q4_TP2_PROJ_AFFINE4 || qp.K != 2048u)
        return false;
    const uint32_t ng = 64u;
    const Q4DevProj *src[3] = { &qp, &k_proj, &vp }; void *ys[3] = { dq, dk, dv };
    Q4TiledI8MultiArgs args{}; args.count = 3u; uint32_t tot_nt = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t hn = src[i]->N >> 1u, nt_off = rank * (hn >> 4u);
        args.w[i] = static_cast<const uint32_t *>(src[i]->w) + (size_t)nt_off * ng * 64u;
        args.sc[i] = reinterpret_cast<const uint16_t *>(static_cast<const uint32_t *>(src[i]->suh) + (size_t)nt_off * ng * 16u);
        args.y[i] = ys[i]; args.N[i] = hn; args.nt_off[i] = tot_nt; tot_nt += (hn >> 4u);
    }
    args.nt_off[3] = tot_nt;
    const uint16_t *lr = (comm != nullptr) ? (const uint16_t *)comm->local_recv : nullptr;
    uint32_t *lf = (comm != nullptr) ? comm->local_flag : nullptr;
    uint32_t *de = (comm != nullptr) ? comm->dev_epoch : nullptr;
    const size_t su = (comm != nullptr) ? (comm->slot_bytes / sizeof(uint16_t)) : 0u;
    q4_tp2_df_rms_kp_conv_a4_qkv_k<PRE_MODE><<<64u, 256u, 0, stream>>>(
        src0, tokens, prev_base_k, lr, lf, de, rank, su, h_inout, next_w, d_xn,
        (const uint64_t *)kp.w, (const uint16_t *)kp.suh, kp_base_k, d_dyn, d_conv_out,
        sync_flags, conv_done, M, block_rows, eps, d_prop_map, d_prop_dst, args);
    return true;
}

static inline bool q4_tp2_df_try_qk_attn_o_proj_p2p_m8(
    const uint16_t *d_q, const uint16_t *d_k, const uint16_t *d_v,
    const float *q_norm, const float *k_norm, const Q4DfProposeArgs *args, size_t layer_kv_elems,
    uint16_t *d_attn, const Q4DevProj &o_proj, uint16_t *d_u, const Q4Tp2Comm *comm, uint32_t *attn_done,
    uint32_t block_rows, uint32_t win, uint32_t is_causal, float neg_log2_theta, float eps, hipStream_t stream
) {
    if (comm == nullptr || attn_done == nullptr || block_rows == 0u || block_rows > 8u
        || o_proj.kind != Q4_TP2_PROJ_AFFINE4 || o_proj.K != 2048u || o_proj.N != 2048u) return false;
    q4_tp2_df_qk_attn_o_proj_p2p_m8_k<<<64u, 256u, 0, stream>>>(
        d_q, d_k, d_v, q_norm, k_norm, args, layer_kv_elems, d_attn,
        (const uint32_t *)o_proj.w, (const uint32_t *)o_proj.suh, d_u,
        (uint16_t *)comm->peer_recv, comm->peer_flag, comm->dev_epoch, comm->dev_block_done,
        attn_done, comm->slot_bytes / sizeof(uint16_t), block_rows, win, is_causal, neg_log2_theta, eps, comm->rank);
    return true;
}

#endif /* Q4_TP2_DF_A4_FUSED_HPP */
