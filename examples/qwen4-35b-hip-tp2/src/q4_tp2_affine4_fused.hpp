/*
 * q4_tp2_affine4_fused.hpp — Fused AFFINE-4b-g32 gate+up+SwiGLU (M=1..32) and 2-NT (32 cols/WG)
 * multi-output WMMA kernels for DFlash2 (doubles x_bf16 reuse and eliminates 5 SwiGLU launches/step).
 */
#ifndef Q4_TP2_AFFINE4_FUSED_HPP
#define Q4_TP2_AFFINE4_FUSED_HPP

/* 2-NT (32 cols/WG) coalesced GFX12 FP16 WMMA for AFFINE-4b-g32 (M = 1..16, all N % 32 == 0). */
template <int OUT_F32, int NW_K, int M_CAP>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_multi_m16_nt2_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const bool m_valid = ((uint32_t)lane16 < M) && (lane16 < M_CAP);
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    const uint32_t *sc0_b = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt0 * ng) * 16u;
    const uint32_t *sc1_b = sc0_b + (size_t)ng * 16u;
    const uint32_t *w0_b = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt0 * ng) * 64u;
    const uint32_t *w1_b = w0_b + (size_t)ng * 64u;
    q4_f32x8 acc0 = {}, acc1 = {};

    if ((uint32_t)wave < ng) {
        uint32_t sc0_c = __builtin_nontemporal_load(sc0_b + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t r00_c = __builtin_nontemporal_load(w0_b + (size_t)wave * 64u + lane);
        uint32_t r01_c = __builtin_nontemporal_load(w0_b + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            const uint32_t sc1_c = __builtin_nontemporal_load(sc1_b + (size_t)kg * 16u + (uint32_t)lane16);
            const uint32_t r10_c = __builtin_nontemporal_load(w1_b + (size_t)kg * 64u + lane);
            const uint32_t r11_c = __builtin_nontemporal_load(w1_b + (size_t)kg * 64u + 32u + lane);
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r00_c, sc0_c), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r01_c, sc0_c), acc0);
            if (kgn < ng) {
                sc0_c = __builtin_nontemporal_load(sc0_b + (size_t)kgn * 16u + (uint32_t)lane16);
                r00_c = __builtin_nontemporal_load(w0_b + (size_t)kgn * 64u + lane);
                r01_c = __builtin_nontemporal_load(w0_b + (size_t)kgn * 64u + 32u + lane);
            }
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r10_c, sc1_c), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r11_c, sc1_c), acc1);
        }
    }

    __shared__ float s_red[NW_K][M_CAP][16];
    const int r0 = khalf * 8;
    void *y_out = args.y[pi];
    for (int t = 0; t < 2; ++t) {
        const q4_f32x8 &acc = (t == 0) ? acc0 : acc1;
        if (r0 < M_CAP) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (r0 + e < M_CAP) s_red[wave][r0 + e][lane16] = acc[e];
            }
        }
        __syncthreads();
        if (wave == 0 && r0 < (int)M) {
            const uint32_t col = ((nt0 + (uint32_t)t) << 4u) + (uint32_t)lane16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r = (uint32_t)(r0 + e);
                if (r < M) {
                    float tot = s_red[0][r][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][r][lane16];
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
        if (t == 0) __syncthreads();
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Fused gate_proj + up_proj -> SwiGLU (BF16 out, M = 1..16, 1 barrier via s_red[NW_K][2], optional nt_off for TP=2 split). */
template <int NW_K, int M_CAP>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_gate_up_swiglu_m16_k(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ wg, const uint32_t *__restrict__ scg,
    const uint32_t *__restrict__ wu, const uint32_t *__restrict__ scu,
    uint16_t *__restrict__ y_bf16, uint32_t M, uint32_t K, uint32_t N_out, uint32_t nt_off
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const bool m_valid = ((uint32_t)lane16 < M) && (lane16 < M_CAP);
    const uint32_t nt = nt_off + blockIdx.x, ng = K >> 5u;
    const uint32_t *scg_b = scg + ((size_t)nt * ng) * 16u;
    const uint32_t *scu_b = scu + ((size_t)nt * ng) * 16u;
    const uint32_t *wg_b = wg + ((size_t)nt * ng) * 64u;
    const uint32_t *wu_b = wu + ((size_t)nt * ng) * 64u;
    q4_f32x8 acc_g = {}, acc_u = {};

    if ((uint32_t)wave < ng) {
        uint32_t scg_c = __builtin_nontemporal_load(scg_b + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t rg0_c = __builtin_nontemporal_load(wg_b + (size_t)wave * 64u + lane);
        uint32_t rg1_c = __builtin_nontemporal_load(wg_b + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            const uint32_t scu_c = __builtin_nontemporal_load(scu_b + (size_t)kg * 16u + (uint32_t)lane16);
            const uint32_t ru0_c = __builtin_nontemporal_load(wu_b + (size_t)kg * 64u + lane);
            const uint32_t ru1_c = __builtin_nontemporal_load(wu_b + (size_t)kg * 64u + 32u + lane);
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(rg0_c, scg_c), acc_g);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(rg1_c, scg_c), acc_g);
            if (kgn < ng) {
                scg_c = __builtin_nontemporal_load(scg_b + (size_t)kgn * 16u + (uint32_t)lane16);
                rg0_c = __builtin_nontemporal_load(wg_b + (size_t)kgn * 64u + lane);
                rg1_c = __builtin_nontemporal_load(wg_b + (size_t)kgn * 64u + 32u + lane);
            }
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(ru0_c, scu_c), acc_u);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(ru1_c, scu_c), acc_u);
        }
    }

    __shared__ float s_red[NW_K][2][M_CAP][16];
    const int r0 = khalf * 8;
    if (r0 < M_CAP) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (r0 + e < M_CAP) {
                s_red[wave][0][r0 + e][lane16] = acc_g[e];
                s_red[wave][1][r0 + e][lane16] = acc_u[e];
            }
        }
    }
    __syncthreads();
    if (wave == 0 && r0 < (int)M) {
        const uint32_t col = (blockIdx.x << 4u) + (uint32_t)lane16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            if (r < M) {
                float tg = s_red[0][0][r][lane16], tu = s_red[0][1][r][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) {
                    tg += s_red[w][0][r][lane16];
                    tu += s_red[w][1][r][lane16];
                }
                y_bf16[(size_t)r * N_out + col] = q4_f32_to_bf16(q4_silu(tg) * tu);
            }
        }
    }
#else
    (void)x_bf16; (void)wg; (void)scg; (void)wu; (void)scu; (void)y_bf16; (void)M; (void)K; (void)N_out; (void)nt_off;
#endif
}

/* K-sliced 2-NT (32 cols/WG, 64 WGs, coalesced uint4 P2P push, 1 barrier) AFFINE-4b-g32 GEMM (M=1..16). */
template <int NW_K, int M_CAP>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_down_kslice_f16_p2p_m16_k(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ w, const uint32_t *__restrict__ sc,
    uint16_t *__restrict__ y_f16, uint16_t *__restrict__ peer_recv,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    size_t slot_u16, uint32_t M, uint32_t ng_full, uint32_t kg_off, uint32_t ng_slice, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const bool m_valid = ((uint32_t)lane16 < M) && (lane16 < M_CAP);
    const uint32_t nt0 = blockIdx.x * 2u, K_slice = ng_slice << 5u;
    const uint32_t *sc0_b = sc + ((size_t)nt0 * ng_full + kg_off) * 16u;
    const uint32_t *sc1_b = sc0_b + (size_t)ng_full * 16u;
    const uint32_t *w0_b = w + ((size_t)nt0 * ng_full + kg_off) * 64u;
    const uint32_t *w1_b = w0_b + (size_t)ng_full * 64u;
    q4_f32x8 acc0 = {}, acc1 = {};

    if ((uint32_t)wave < ng_slice) {
        uint32_t sc0_c = __builtin_nontemporal_load(sc0_b + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t r00_c = __builtin_nontemporal_load(w0_b + (size_t)wave * 64u + lane);
        uint32_t r01_c = __builtin_nontemporal_load(w0_b + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng_slice; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            const uint32_t sc1_c = __builtin_nontemporal_load(sc1_b + (size_t)kg * 16u + (uint32_t)lane16);
            const uint32_t r10_c = __builtin_nontemporal_load(w1_b + (size_t)kg * 64u + lane);
            const uint32_t r11_c = __builtin_nontemporal_load(w1_b + (size_t)kg * 64u + 32u + lane);
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K_slice + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r00_c, sc0_c), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r01_c, sc0_c), acc0);
            if (kgn < ng_slice) {
                sc0_c = __builtin_nontemporal_load(sc0_b + (size_t)kgn * 16u + (uint32_t)lane16);
                r00_c = __builtin_nontemporal_load(w0_b + (size_t)kgn * 64u + lane);
                r01_c = __builtin_nontemporal_load(w0_b + (size_t)kgn * 64u + 32u + lane);
            }
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r10_c, sc1_c), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r11_c, sc1_c), acc1);
        }
    }

    __shared__ float s_red[NW_K][M_CAP][32];
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) s_ep = __scoped_atomic_load_n(dev_epoch + 48u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    const int r0 = khalf * 8;
    if (r0 < M_CAP) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (r0 + e < M_CAP) {
                s_red[wave][r0 + e][lane16] = acc0[e];
                s_red[wave][r0 + e][16 + lane16] = acc1[e];
            }
        }
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t p2p_off = (size_t)(ep & 1u) * slot_u16;
    const uint32_t col = (nt0 << 4u) + (uint32_t)lane;
    for (uint32_t r = (uint32_t)wave; r < M; r += (uint32_t)NW_K) {
        float tot = s_red[0][r][lane];
#pragma unroll
        for (int w = 1; w < NW_K; ++w) tot += s_red[w][r][lane];
        const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
        const uint32_t u0 = h_lo | (__shfl_xor(h_lo, 1, 32) << 16u);
        const uint32_t u1 = __shfl_xor(u0, 2, 32);
        const uint32_t u2 = __shfl_xor(u0, 4, 32);
        const uint32_t u3 = __shfl_xor(u1, 4, 32);
        if ((lane & 7) == 0) {
            const uint4 pk = make_uint4(u0, u1, u2, u3);
            const size_t idx = (size_t)r * N + col;
            *reinterpret_cast<uint4 *>(y_f16 + idx) = pk;
            *reinterpret_cast<uint4 *>(peer_recv + p2p_off + idx) = pk;
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = __scoped_atomic_fetch_add(dev_block_done + 7u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 7u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch + 48u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(peer_flag + 128u, ep, __ATOMIC_RELEASE);
        }
    }
#else
    (void)x_bf16; (void)w; (void)sc; (void)y_f16; (void)peer_recv; (void)peer_flag;
    (void)dev_epoch; (void)dev_block_done; (void)slot_u16; (void)M; (void)ng_full; (void)kg_off; (void)ng_slice; (void)N;
#endif
}

/* Fused DFlash2 BF16 embed + Layer-0 RMSNorm (D=2048; eliminates 1 launch + 1 HBM pass/step). */
__global__ void __launch_bounds__(256) q4_tp2_df_embed_rms_k(
    const uint16_t *__restrict__ table, const uint32_t *__restrict__ token_ids,
    const float *__restrict__ norm_w, uint16_t *__restrict__ h_out, uint16_t *__restrict__ xn_out,
    uint32_t rows, float eps
) {
    __shared__ float smem[8];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tok = token_ids[r], d0 = threadIdx.x * 8u;
    const uint4 rv = *reinterpret_cast<const uint4 *>(table + (size_t)tok * 2048u + d0);
    *reinterpret_cast<uint4 *>(h_out + (size_t)r * 2048u + d0) = rv;
    const uint16_t *xp = reinterpret_cast<const uint16_t *>(&rv);
    float vf[8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { vf[j] = q4_bf16_to_f32(xp[j]); ss = fmaf(vf[j], vf[j], ss); }
    const float inv = rsqrtf(q4_block_sum(ss, smem) * (1.0f / 2048.0f) + eps);
    const float4 w0 = *reinterpret_cast<const float4 *>(norm_w + d0);
    const float4 w1 = *reinterpret_cast<const float4 *>(norm_w + d0 + 4u);
    uint16_t yo[8] = {
        q4_f32_to_bf16((vf[0] * inv) * w0.x), q4_f32_to_bf16((vf[1] * inv) * w0.y),
        q4_f32_to_bf16((vf[2] * inv) * w0.z), q4_f32_to_bf16((vf[3] * inv) * w0.w),
        q4_f32_to_bf16((vf[4] * inv) * w1.x), q4_f32_to_bf16((vf[5] * inv) * w1.y),
        q4_f32_to_bf16((vf[6] * inv) * w1.z), q4_f32_to_bf16((vf[7] * inv) * w1.w)
    };
    *reinterpret_cast<uint4 *>(xn_out + (size_t)r * 2048u + d0) = *reinterpret_cast<const uint4 *>(yo);
}

/* Fused P2P FP16 reduce + branch-1 dyn_conv + residual + next RMSNorm (kills 5 ar_f32_to_bf16/step at c=1!). */
__global__ void __launch_bounds__(256) q4_tp2_df_dyn_conv_rms_ar_k(
    const uint16_t *__restrict__ local_f16, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ local_flag, uint32_t *__restrict__ dev_epoch,
    uint32_t rank, size_t slot_u16,
    const uint16_t *__restrict__ dyn, const uint16_t *__restrict__ base_k,
    uint16_t *__restrict__ h_inout, const float *__restrict__ next_w, uint16_t *__restrict__ out_xn,
    uint32_t D, uint32_t group_size, uint32_t block_rows, float eps, uint32_t drop_anchor
) {
    __shared__ float smem[8];
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        const uint32_t ep = __scoped_atomic_load_n(dev_epoch + 48u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s_ep = ep;
        if (blockIdx.x == 0u) {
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
    const uint32_t t = blockIdx.x, c0 = threadIdx.x * 8u;
    const size_t p2p_off = (size_t)(s_ep & 1u) * slot_u16;
    const uint16_t *peer_f16 = local_recv_base + p2p_off;
    const uint32_t groups = D / group_size, g = c0 / group_size;
    const uint16_t *dr = dyn + (size_t)t * 4u * groups;
    const float d0 = q4_bf16_to_f32(dr[(size_t)2u * groups + g]);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(base_k + (size_t)2u * D + c0);
    const uint4 rr  = *reinterpret_cast<const uint4 *>(h_inout + (size_t)t * D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);
    float lv0[8], pv0[8], acc[8];
    q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(local_f16 + (size_t)t * D + c0), lv0);
    q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)t * D + c0), pv0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x0 = q4_round_bf16((rank == 0u) ? (lv0[j] + pv0[j]) : (pv0[j] + lv0[j]));
        acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * x0;
    }
    const uint32_t local_r = t % block_rows;
    if (local_r >= 1u) {
        const float d1 = q4_bf16_to_f32(dr[(size_t)3u * groups + g]);
        const uint4 rb1 = *reinterpret_cast<const uint4 *>(base_k + (size_t)3u * D + c0);
        const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
        float lv1[8], pv1[8];
        q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(local_f16 + (size_t)(t - 1u) * D + c0), lv1);
        q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)(t - 1u) * D + c0), pv1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x1 = q4_round_bf16((rank == 0u) ? (lv1[j] + pv1[j]) : (pv1[j] + lv1[j]));
            acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, x1, acc[j]);
        }
    }
    uint16_t yh[8];
    float vf[8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t b = q4_f32_to_bf16(acc[j] + q4_bf16_to_f32(rp[j]));
        yh[j] = b; vf[j] = q4_bf16_to_f32(b); ss = fmaf(vf[j], vf[j], ss);
    }
    *reinterpret_cast<uint4 *>(h_inout + (size_t)t * D + c0) = *reinterpret_cast<const uint4 *>(yh);
    if (drop_anchor && local_r == 0u) return;
    const float inv = rsqrtf(q4_block_sum(ss, smem) / (float)D + eps);
    const float4 w0 = *reinterpret_cast<const float4 *>(next_w + c0);
    const float4 w1 = *reinterpret_cast<const float4 *>(next_w + c0 + 4u);
    uint16_t yo[8] = {
        q4_f32_to_bf16((vf[0] * inv) * w0.x), q4_f32_to_bf16((vf[1] * inv) * w0.y),
        q4_f32_to_bf16((vf[2] * inv) * w0.z), q4_f32_to_bf16((vf[3] * inv) * w0.w),
        q4_f32_to_bf16((vf[4] * inv) * w1.x), q4_f32_to_bf16((vf[5] * inv) * w1.y),
        q4_f32_to_bf16((vf[6] * inv) * w1.z), q4_f32_to_bf16((vf[7] * inv) * w1.w)
    };
    const uint32_t out_r = drop_anchor ? ((t / block_rows) * (block_rows - 1u) + (local_r - 1u)) : t;
    *reinterpret_cast<uint4 *>(out_xn + (size_t)out_r * D + c0) = *reinterpret_cast<const uint4 *>(yo);
}

/* Fused gate_proj + up_proj -> SwiGLU (BF16 out, M = 17..32, 2 M-waves x NW_K K-waves: 2x occupancy, 1-barrier epilogue). */
template <int NW_K>
__global__ void __launch_bounds__(NW_K * 64) q4_tp2_a4_gate_up_swiglu_m32_2m_k(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ wg, const uint32_t *__restrict__ scg,
    const uint32_t *__restrict__ wu, const uint32_t *__restrict__ scu,
    uint16_t *__restrict__ y_bf16, uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wave_m = wave & 1, wave_k = wave >> 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt = blockIdx.x, m0 = blockIdx.y * 32u, ng = K >> 5u;
    if (m0 >= M) return;
    const uint32_t m_tile = m0 + (uint32_t)(wave_m * 16);
    const bool m_valid = (m_tile + (uint32_t)lane16) < M;
    const uint32_t *scg_b = scg + ((size_t)nt * ng) * 16u;
    const uint32_t *scu_b = scu + ((size_t)nt * ng) * 16u;
    const uint32_t *wg_b = wg + ((size_t)nt * ng) * 64u;
    const uint32_t *wu_b = wu + ((size_t)nt * ng) * 64u;
    q4_f32x8 acc_g = {}, acc_u = {};

    if ((uint32_t)wave_k < ng) {
        uint32_t scg_c = scg_b[(size_t)wave_k * 16u + (uint32_t)lane16];
        uint32_t rg0_c = wg_b[(size_t)wave_k * 64u + lane];
        uint32_t rg1_c = wg_b[(size_t)wave_k * 64u + 32u + lane];
        for (uint32_t kg = (uint32_t)wave_k; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            const uint32_t scu_c = scu_b[(size_t)kg * 16u + (uint32_t)lane16];
            const uint32_t ru0_c = wu_b[(size_t)kg * 64u + lane];
            const uint32_t ru1_c = wu_b[(size_t)kg * 64u + 32u + lane];
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)(m_tile + (uint32_t)lane16) * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(rg0_c, scg_c), acc_g);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(rg1_c, scg_c), acc_g);
            if (kgn < ng) {
                scg_c = scg_b[(size_t)kgn * 16u + (uint32_t)lane16];
                rg0_c = wg_b[(size_t)kgn * 64u + lane];
                rg1_c = wg_b[(size_t)kgn * 64u + 32u + lane];
            }
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(ru0_c, scu_c), acc_u);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(ru1_c, scu_c), acc_u);
        }
    }

    __shared__ float s_red[NW_K][2][2][16][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s_red[wave_k][wave_m][0][r0 + e][lane16] = acc_g[e];
        s_red[wave_k][wave_m][1][r0 + e][lane16] = acc_u[e];
    }
    __syncthreads();

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    constexpr int kStep = 16 / (2 * NW_K);
#pragma unroll
    for (int j = 0; j < kStep; ++j) {
        const uint32_t lr = (uint32_t)((wave_k * 2 + khalf) * kStep + j);
        const uint32_t rg = m_tile + lr;
        if (rg < M) {
            float tg = s_red[0][wave_m][0][lr][lane16], tu = s_red[0][wave_m][1][lr][lane16];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) {
                tg += s_red[w][wave_m][0][lr][lane16];
                tu += s_red[w][wave_m][1][lr][lane16];
            }
            y_bf16[(size_t)rg * N + col] = q4_f32_to_bf16(q4_silu(tg) * tu);
        }
    }
#else
    (void)x_bf16; (void)wg; (void)scg; (void)wu; (void)scu; (void)y_bf16; (void)M; (void)K; (void)N;
#endif
}

template <int OUT_F32>
static inline void q4_tp2_df_project_multi(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, hipStream_t stream
) {
    if (M == 0u || count == 0u) return;
    if (ps[0]->kind != Q4_TP2_PROJ_AFFINE4) {
        q4_project_exl3_multi<OUT_F32>(x_bf16, ps, ys, count, nullptr, M, stream);
        return;
    }
    Q4TiledI8MultiArgs args{};
    args.count = count;
    uint32_t tot_nt = 0u;
    bool all_n32 = true;
    for (uint32_t i = 0u; i < count; ++i) {
        args.w[i] = ps[i]->w; args.sc[i] = (const uint16_t *)ps[i]->suh;
        args.y[i] = ys[i]; args.N[i] = ps[i]->N; args.nt_off[i] = tot_nt;
        if ((ps[i]->N & 31u) != 0u) all_n32 = false;
        tot_nt += (ps[i]->N >> 4u);
    }
    args.nt_off[count] = tot_nt;
    const uint32_t K = ps[0]->K;
    const bool use_8w = (tot_nt <= 256u && (K >> 5u) >= 32u);
    if (M > 32u) {
        bool all_n64 = true;
        for (uint32_t i = 0u; i < count && all_n64; ++i) if ((args.N[i] & 63u) != 0u) all_n64 = false;
        if (all_n64) {
            q4_tp2_a4_multi_m64_k<OUT_F32><<<dim3(tot_nt >> 2u, (M + 63u) >> 6u), 256, 0, stream>>>(x_bf16, args, M, K);
            return;
        }
    }
    if (M <= 16u && all_n32 && tot_nt >= 128u && K < 4096u) {
        const uint32_t g2 = tot_nt >> 1u;
        if (M <= 8u) {
            if (use_8w) q4_tp2_a4_multi_m16_nt2_k<OUT_F32, 8, 8><<<g2, 256, 0, stream>>>(x_bf16, args, M, K);
            else        q4_tp2_a4_multi_m16_nt2_k<OUT_F32, 4, 8><<<g2, 128, 0, stream>>>(x_bf16, args, M, K);
        } else {
            if (use_8w) q4_tp2_a4_multi_m16_nt2_k<OUT_F32, 8, 16><<<g2, 256, 0, stream>>>(x_bf16, args, M, K);
            else        q4_tp2_a4_multi_m16_nt2_k<OUT_F32, 4, 16><<<g2, 128, 0, stream>>>(x_bf16, args, M, K);
        }
        return;
    }
    if (M <= 8u) {
        if (use_8w) q4_tp2_a4_multi_m16_k<OUT_F32, 8, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
        else        q4_tp2_a4_multi_m16_k<OUT_F32, 4, 8><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
    } else if (M <= 16u) {
        if (use_8w) q4_tp2_a4_multi_m16_k<OUT_F32, 8, 16><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
        else        q4_tp2_a4_multi_m16_k<OUT_F32, 4, 16><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
    } else {
        dim3 g(tot_nt, (M + 31u) >> 5u);
        if (use_8w) q4_tp2_a4_multi_m32_k<OUT_F32, 8><<<g, 256, 0, stream>>>(x_bf16, args, M, K);
        else        q4_tp2_a4_multi_m32_k<OUT_F32, 4><<<g, 128, 0, stream>>>(x_bf16, args, M, K);
    }
}

static inline void q4_tp2_df_gate_up_swiglu(
    const uint16_t *x_bf16, const Q4DevProj &gp, const Q4DevProj &up,
    uint16_t *d_g, uint16_t *d_u, uint32_t M, hipStream_t stream
) {
    if (M == 0u) return;
    if (gp.kind == Q4_TP2_PROJ_AFFINE4 && up.kind == Q4_TP2_PROJ_AFFINE4
        && gp.N == up.N && gp.K == up.K && (gp.N & 15u) == 0u && M <= 32u) {
        const uint32_t nt = gp.N >> 4u;
        if (M <= 8u) q4_tp2_a4_gate_up_swiglu_m16_k<4, 8><<<nt, 128, 0, stream>>>(x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh, (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, gp.N, 0u);
        else if (M <= 16u) q4_tp2_a4_gate_up_swiglu_m16_k<4, 16><<<nt, 128, 0, stream>>>(x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh, (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, gp.N, 0u);
        else q4_tp2_a4_gate_up_swiglu_m32_2m_k<4><<<dim3(nt, (M + 31u) >> 5u), 256, 0, stream>>>(x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh, (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, gp.N);
        return;
    }
    const Q4DevProj *gup[2] = { &gp, &up }; void *guo[2] = { d_g, d_u };
    q4_tp2_df_project_multi<0>(x_bf16, gup, guo, 2u, M, stream);
    const uint32_t I = gp.N;
    if ((I & 7u) == 0u) { const size_t sn8 = ((size_t)M * I) >> 3u; q4_tp2_swiglu_bf16_vec_k<<<(uint32_t)((sn8 + 255u) / 256u), 256, 0, stream>>>(d_g, d_u, d_g, sn8); }
    else { const size_t sn = (size_t)M * I; q4_swiglu_bf16_kernel<<<(uint32_t)((sn + 255u) / 256u), 256, 0, stream>>>(d_g, d_u, d_g, sn); }
}

static inline bool q4_tp2_df_can_tp2_s1(bool is_tp2, const Q4DrafterBe *dr, uint32_t num_slots, uint32_t block_rows) {
    return is_tp2 && dr->active && num_slots == 1u && block_rows <= 16u
        && dr->cfg.hidden_size == 2048u && (dr->cfg.intermediate_size & 63u) == 0u
        && dr->layers[0].gate_proj.kind == Q4_TP2_PROJ_AFFINE4
        && dr->layers[0].up_proj.kind == Q4_TP2_PROJ_AFFINE4
        && dr->layers[0].down_proj.kind == Q4_TP2_PROJ_AFFINE4;
}

static inline void q4_tp2_df_qkv_tp2(
    const uint16_t *x_bf16, const Q4DevProj &qp, const Q4DevProj &kp, const Q4DevProj &vp,
    void *dq, void *dk, void *dv, uint32_t M, uint32_t rank, hipStream_t stream
) {
    const uint32_t ng = qp.K >> 5u;
    const Q4DevProj *src[3] = { &qp, &kp, &vp }; void *ys[3] = { dq, dk, dv };
    Q4TiledI8MultiArgs args{}; args.count = 3u; uint32_t tot_nt = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t hn = src[i]->N >> 1u, nt_off = rank * (hn >> 4u);
        args.w[i] = static_cast<const uint32_t *>(src[i]->w) + (size_t)nt_off * ng * 64u;
        args.sc[i] = reinterpret_cast<const uint16_t *>(static_cast<const uint32_t *>(src[i]->suh) + (size_t)nt_off * ng * 16u);
        args.y[i] = ys[i]; args.N[i] = hn; args.nt_off[i] = tot_nt; tot_nt += (hn >> 4u);
    }
    args.nt_off[3] = tot_nt;
    if (M <= 8u) q4_tp2_a4_multi_m16_k<0, 8, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, qp.K);
    else         q4_tp2_a4_multi_m16_k<0, 8, 16><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, qp.K);
}

static inline void q4_tp2_df_o_proj_tp2(
    const uint16_t *x_bf16, const Q4DevProj &op, uint16_t *d_part_f16, uint32_t M, const Q4Tp2Comm *comm, hipStream_t stream
) {
    const uint32_t ng_full = op.K >> 5u, ng_half = ng_full >> 1u;
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    if (M <= 8u) q4_tp2_a4_down_kslice_f16_p2p_m16_k<8, 8><<<op.N >> 5u, 256, 0, stream>>>(x_bf16, (const uint32_t *)op.w, (const uint32_t *)op.suh, d_part_f16, (uint16_t *)comm->peer_recv, comm->peer_flag, comm->dev_epoch, comm->dev_block_done, slot_u16, M, ng_full, comm->rank * ng_half, ng_half, op.N);
    else         q4_tp2_a4_down_kslice_f16_p2p_m16_k<8, 16><<<op.N >> 5u, 256, 0, stream>>>(x_bf16, (const uint32_t *)op.w, (const uint32_t *)op.suh, d_part_f16, (uint16_t *)comm->peer_recv, comm->peer_flag, comm->dev_epoch, comm->dev_block_done, slot_u16, M, ng_full, comm->rank * ng_half, ng_half, op.N);
}

static inline void q4_tp2_df_mlp_tp2(
    const uint16_t *x_bf16, const Q4DevProj &gp, const Q4DevProj &up, const Q4DevProj &dp,
    uint16_t *d_g, uint16_t *d_part_f16, uint32_t M, const Q4Tp2Comm *comm, hipStream_t stream
) {
    const uint32_t half_I = gp.N >> 1u, nt_half = half_I >> 4u, nt_off = comm->rank * nt_half;
    if (M <= 8u) q4_tp2_a4_gate_up_swiglu_m16_k<8, 8><<<nt_half, 256, 0, stream>>>(x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh, (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, half_I, nt_off);
    else         q4_tp2_a4_gate_up_swiglu_m16_k<4, 16><<<nt_half, 128, 0, stream>>>(x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh, (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, half_I, nt_off);
    q4_tp2_df_o_proj_tp2(d_g, dp, d_part_f16, M, comm, stream);
}

#endif /* Q4_TP2_AFFINE4_FUSED_HPP */
