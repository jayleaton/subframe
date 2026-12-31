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

/* Fused gate_proj + up_proj -> SwiGLU (BF16 out, M = 1..16, shares x_bf16 loads 2x). */
template <int NW_K, int M_CAP>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_gate_up_swiglu_m16_k(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ wg, const uint32_t *__restrict__ scg,
    const uint32_t *__restrict__ wu, const uint32_t *__restrict__ scu,
    uint16_t *__restrict__ y_bf16, uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const bool m_valid = ((uint32_t)lane16 < M) && (lane16 < M_CAP);
    const uint32_t nt = blockIdx.x, ng = K >> 5u;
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

    __shared__ float s_red[NW_K][M_CAP][16];
    const int r0 = khalf * 8;
    if (r0 < M_CAP) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (r0 + e < M_CAP) s_red[wave][r0 + e][lane16] = acc_g[e];
        }
    }
    __syncthreads();
    float tg_reg[8];
    if (wave == 0 && r0 < (int)M) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            float tg = 0.0f;
            if (r < M) {
                tg = s_red[0][r][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tg += s_red[w][r][lane16];
            }
            tg_reg[e] = tg;
        }
    }
    __syncthreads();
    if (r0 < M_CAP) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (r0 + e < M_CAP) s_red[wave][r0 + e][lane16] = acc_u[e];
        }
    }
    __syncthreads();
    if (wave == 0 && r0 < (int)M) {
        const uint32_t col = (nt << 4u) + (uint32_t)lane16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            if (r < M) {
                float tu = s_red[0][r][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tu += s_red[w][r][lane16];
                y_bf16[(size_t)r * N + col] = q4_f32_to_bf16(q4_silu(tg_reg[e]) * tu);
            }
        }
    }
#else
    (void)x_bf16; (void)wg; (void)scg; (void)wu; (void)scu; (void)y_bf16; (void)M; (void)K; (void)N;
#endif
}

/* Fused gate_proj + up_proj -> SwiGLU (BF16 out, M = 17..32, 32 rows/block.y). */
template <int NW_K>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_gate_up_swiglu_m32_k(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ wg, const uint32_t *__restrict__ scg,
    const uint32_t *__restrict__ wu, const uint32_t *__restrict__ scu,
    uint16_t *__restrict__ y_bf16, uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt = blockIdx.x, m0 = blockIdx.y * 32u, ng = K >> 5u;
    if (m0 >= M) return;
    const uint32_t *scg_b = scg + ((size_t)nt * ng) * 16u;
    const uint32_t *scu_b = scu + ((size_t)nt * ng) * 16u;
    const uint32_t *wg_b = wg + ((size_t)nt * ng) * 64u;
    const uint32_t *wu_b = wu + ((size_t)nt * ng) * 64u;
    const bool m0_ok = (m0 + (uint32_t)lane16) < M;
    const bool m1_ok = (m0 + 16u + (uint32_t)lane16) < M;
    q4_f32x8 ag0 = {}, ag1 = {}, au0 = {}, au1 = {};

    if ((uint32_t)wave < ng) {
        uint32_t scg_c = __builtin_nontemporal_load(scg_b + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t rg0_c = __builtin_nontemporal_load(wg_b + (size_t)wave * 64u + lane);
        uint32_t rg1_c = __builtin_nontemporal_load(wg_b + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            const uint32_t scu_c = __builtin_nontemporal_load(scu_b + (size_t)kg * 16u + (uint32_t)lane16);
            const uint32_t ru0_c = __builtin_nontemporal_load(wu_b + (size_t)kg * 64u + lane);
            const uint32_t ru1_c = __builtin_nontemporal_load(wu_b + (size_t)kg * 64u + 32u + lane);
            const uint32_t k_grp = (kg << 5u) + (uint32_t)(khalf * 8);
            const uint16_t *xp0 = x_bf16 + (size_t)(m0 + (uint32_t)lane16) * K + k_grp;
            const uint16_t *xp1 = x_bf16 + (size_t)(m0 + 16u + (uint32_t)lane16) * K + k_grp;
            {
                const q4_dense_f16x8 bg = q4_tp2_dequant_a4x8(rg0_c, scg_c);
                const q4_dense_f16x8 bu = q4_tp2_dequant_a4x8(ru0_c, scu_c);
                if (m0_ok) {
                    const q4_dense_f16x8 a0 = q4_load_bf16x8_as_f16x8(xp0);
                    ag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg, ag0);
                    au0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu, au0);
                }
                if (m1_ok) {
                    const q4_dense_f16x8 a1 = q4_load_bf16x8_as_f16x8(xp1);
                    ag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg, ag1);
                    au1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu, au1);
                }
            }
            {
                const q4_dense_f16x8 bg = q4_tp2_dequant_a4x8(rg1_c, scg_c);
                if (kgn < ng) {
                    scg_c = __builtin_nontemporal_load(scg_b + (size_t)kgn * 16u + (uint32_t)lane16);
                    rg0_c = __builtin_nontemporal_load(wg_b + (size_t)kgn * 64u + lane);
                    rg1_c = __builtin_nontemporal_load(wg_b + (size_t)kgn * 64u + 32u + lane);
                }
                const q4_dense_f16x8 bu = q4_tp2_dequant_a4x8(ru1_c, scu_c);
                if (m0_ok) {
                    const q4_dense_f16x8 a0 = q4_load_bf16x8_as_f16x8(xp0 + 16u);
                    ag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg, ag0);
                    au0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu, au0);
                }
                if (m1_ok) {
                    const q4_dense_f16x8 a1 = q4_load_bf16x8_as_f16x8(xp1 + 16u);
                    ag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg, ag1);
                    au1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu, au1);
                }
            }
        }
    }

    __shared__ float s_red[NW_K][16][16];
    const int r0 = khalf * 8;
    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    for (int half = 0; half < 2; ++half) {
        const q4_f32x8 &ag = (half == 0) ? ag0 : ag1;
        const q4_f32x8 &au = (half == 0) ? au0 : au1;
        const uint32_t m_off = m0 + (uint32_t)(half * 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = ag[e];
        __syncthreads();
        float tg_reg[8];
        if (wave == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float tg = s_red[0][r0 + e][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tg += s_red[w][r0 + e][lane16];
                tg_reg[e] = tg;
            }
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = au[e];
        __syncthreads();
        if (wave == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t rg = m_off + (uint32_t)(r0 + e);
                if (rg < M) {
                    float tu = s_red[0][r0 + e][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tu += s_red[w][r0 + e][lane16];
                    y_bf16[(size_t)rg * N + col] = q4_f32_to_bf16(q4_silu(tg_reg[e]) * tu);
                }
            }
        }
        if (half == 0) __syncthreads();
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
    const bool use_8w = (tot_nt <= 128u && (K >> 5u) >= 32u);
    if (M > 32u) {
        bool all_n64 = true;
        for (uint32_t i = 0u; i < count && all_n64; ++i) if ((args.N[i] & 63u) != 0u) all_n64 = false;
        if (all_n64) {
            q4_tp2_a4_multi_m64_k<OUT_F32><<<dim3(tot_nt >> 2u, (M + 63u) >> 6u), 256, 0, stream>>>(x_bf16, args, M, K);
            return;
        }
    }
    if (M <= 16u && all_n32 && tot_nt >= 128u) {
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
        if (M <= 8u) {
            q4_tp2_a4_gate_up_swiglu_m16_k<4, 8><<<nt, 128, 0, stream>>>(
                x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh,
                (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, gp.N);
        } else if (M <= 16u) {
            q4_tp2_a4_gate_up_swiglu_m16_k<4, 16><<<nt, 128, 0, stream>>>(
                x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh,
                (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, gp.N);
        } else {
            q4_tp2_a4_gate_up_swiglu_m32_k<4><<<dim3(nt, (M + 31u) >> 5u), 128, 0, stream>>>(
                x_bf16, (const uint32_t *)gp.w, (const uint32_t *)gp.suh,
                (const uint32_t *)up.w, (const uint32_t *)up.suh, d_g, M, gp.K, gp.N);
        }
        return;
    }
    const Q4DevProj *gup[2] = { &gp, &up };
    void *guo[2] = { d_g, d_u };
    q4_tp2_df_project_multi<0>(x_bf16, gup, guo, 2u, M, stream);
    const uint32_t I = gp.N;
    if ((I & 7u) == 0u) {
        const size_t sn8 = ((size_t)M * I) >> 3u;
        q4_tp2_swiglu_bf16_vec_k<<<(uint32_t)((sn8 + 255u) / 256u), 256, 0, stream>>>(d_g, d_u, d_g, sn8);
    } else {
        const size_t sn = (size_t)M * I;
        q4_swiglu_bf16_kernel<<<(uint32_t)((sn + 255u) / 256u), 256, 0, stream>>>(d_g, d_u, d_g, sn);
    }
}

#endif /* Q4_TP2_AFFINE4_FUSED_HPP */
