/*
 * q4_hip_tiled_i8_w128_small_iu8.hpp — 4-M-wave Low-VGPR LDS Weight-Sharing
 * Native GFX12 iu8 WMMA W128 Kernels for M=33..64 (16 acc VGPRs -> 2 WGs/CU).
 */
#ifndef Q4_HIP_TILED_I8_W128_SMALL_IU8_HPP
#define Q4_HIP_TILED_I8_W128_SMALL_IU8_HPP

/* 4-M-wave (16 rows/wave -> 16 acc VGPRs, 2 WGs/CU!) 2-N-tile LDS weight-sharing W128 iu8 WMMA (M=33..64). */
template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(4 * NW_K * 32) q4_tiled_i8_w128_m64_4mw_nt2_kernel(
    const uint4        *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int mw = wave & 3;
    const int kw = wave >> 2;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t nkb = K >> 7u;
    const uint32_t ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;

    const uint32_t m_tiles = (M + 15u) >> 4u;
    const uint32_t m_base = (uint32_t)(mw * 16);
    const bool mv = (m_base + (uint32_t)lane16) < M;
    q4_iu8_i32x8 da = {0, 0, 0, 0, 0, 0, 0, 0};
    q4_iu8_i32x8 db = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ union {
        struct {
            uint4 w[2][2][NW_K][4][32]; /* 16 KB (NW_K=2) -> 2 WGs/CU */
        } stg;
        float red[4][NW_K][16][32];
    } sm;

    const uint4 *w0_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1_base = w0_base + (size_t)ng * 32u;

    if ((uint32_t)kw < nkb) {
        const size_t k_off = ((size_t)kw * 4u + (size_t)mw) * 32u + (size_t)lane;
        sm.stg.w[0][0][kw][mw][lane] = q4_nt_load_u4(w0_base + k_off);
        sm.stg.w[0][1][kw][mw][lane] = q4_nt_load_u4(w1_base + k_off);
    }

    uint32_t buf = 0u;
    for (uint32_t kb0 = 0u; kb0 < nkb; kb0 += (uint32_t)NW_K, buf ^= 1u) {
        q4_lds_barrier();
        const uint32_t kb_nxt = kb0 + (uint32_t)NW_K + (uint32_t)kw;
        uint4 ra{}, rb{};
        if (kb_nxt < nkb) {
            const size_t kn_off = ((size_t)kb_nxt * 4u + (size_t)mw) * 32u + (size_t)lane;
            ra = q4_nt_load_u4(w0_base + kn_off);
            rb = q4_nt_load_u4(w1_base + kn_off);
        }

        const uint32_t kb = kb0 + (uint32_t)kw;
        if (kb < nkb && (uint32_t)mw < m_tiles) {
#pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t kg = kb * 4u + g;
                const uint4 xv = x_q[((size_t)kg * m_tiles + (uint32_t)mw) * 32u + (uint32_t)lane];
                const q4_iu8_i32x2 xa0 = { (int)xv.x, (int)xv.y };
                const q4_iu8_i32x2 xa1 = { (int)xv.z, (int)xv.w };
                const uint4 wca = sm.stg.w[buf][0][kw][g][lane];
                const q4_iu8_i32x2 wa0 = { (int)wca.x, (int)wca.y }, wa1 = { (int)wca.z, (int)wca.w };
                da = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wa0, da, false);
                da = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wa1, da, false);

                const uint4 wcb = sm.stg.w[buf][1][kw][g][lane];
                const q4_iu8_i32x2 wb0 = { (int)wcb.x, (int)wcb.y }, wb1 = { (int)wcb.z, (int)wcb.w };
                db = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, db, false);
                db = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, db, false);
            }
        }
        if (kb_nxt < nkb) {
            sm.stg.w[buf ^ 1u][0][kw][mw][lane] = ra;
            sm.stg.w[buf ^ 1u][1][kw][mw][lane] = rb;
        }
    }

    const uint32_t col0 = (nt0 << 4u);
    const float wsca = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + (uint32_t)lane16]);
    const float wscb = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + 16u + (uint32_t)lane16]);
    const float xs = (mv && khalf == 0) ? x_sc[m_base + (uint32_t)lane16] : 0.0f;
    const int r0 = khalf * 8;
    q4_lds_barrier();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float xr = __shfl(xs, r0 + e, 32);
        sm.red[mw][kw][r0 + e][lane16] = (float)da[e] * (xr * wsca);
        sm.red[mw][kw][r0 + e][16 + lane16] = (float)db[e] * (xr * wscb);
    }
    q4_lds_barrier();
    if (kw < 2) {
        void *y_out = args.y[pi];
        const uint32_t c_loc = (uint32_t)(kw * 16 + lane16);
        const uint32_t col = col0 + c_loc;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t r = m_base + lr;
            if (r < M) {
                float tot = sm.red[mw][0][lr][c_loc];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += sm.red[mw][w][lr][c_loc];
                const size_t idx = (size_t)r * N + col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

/* 4-M-wave (16 rows/wave -> 8 acc VGPRs, 8 KB LDS!) 1-N-tile LDS weight-sharing W128 iu8 WMMA (out_proj/o_proj). */
template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(4 * NW_K * 32) q4_tiled_i8_w128_m64_4mw_kernel(
    const uint4        *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int mw = wave & 3;
    const int kw = wave >> 2;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t nkb = K >> 7u;
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    const uint32_t m_tiles = (M + 15u) >> 4u;
    const uint32_t m_base = (uint32_t)(mw * 16);
    const bool mv = (m_base + (uint32_t)lane16) < M;
    q4_iu8_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ union {
        struct {
            uint4 w[2][NW_K][4][32]; /* 8 KB (NW_K=2) */
        } stg;
        float red[4][NW_K][16][16];
    } sm;

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;

    if ((uint32_t)kw < nkb) {
        sm.stg.w[0][kw][mw][lane] = q4_nt_load_u4(w_base + ((size_t)kw * 4u + (size_t)mw) * 32u + (size_t)lane);
    }

    uint32_t buf = 0u;
    for (uint32_t kb0 = 0u; kb0 < nkb; kb0 += (uint32_t)NW_K, buf ^= 1u) {
        q4_lds_barrier();
        const uint32_t kb_nxt = kb0 + (uint32_t)NW_K + (uint32_t)kw;
        uint4 rn{};
        if (kb_nxt < nkb) {
            rn = q4_nt_load_u4(w_base + ((size_t)kb_nxt * 4u + (size_t)mw) * 32u + (size_t)lane);
        }

        const uint32_t kb = kb0 + (uint32_t)kw;
        if (kb < nkb && (uint32_t)mw < m_tiles) {
#pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t kg = kb * 4u + g;
                const uint4 xv = x_q[((size_t)kg * m_tiles + (uint32_t)mw) * 32u + (uint32_t)lane];
                const q4_iu8_i32x2 xa0 = { (int)xv.x, (int)xv.y };
                const q4_iu8_i32x2 xa1 = { (int)xv.z, (int)xv.w };
                const uint4 wc = sm.stg.w[buf][kw][g][lane];
                const q4_iu8_i32x2 wb0 = { (int)wc.x, (int)wc.y }, wb1 = { (int)wc.z, (int)wc.w };
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d, false);
            }
        }
        if (kb_nxt < nkb) {
            sm.stg.w[buf ^ 1u][kw][mw][lane] = rn;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    const float xs = (mv && khalf == 0) ? x_sc[m_base + (uint32_t)lane16] : 0.0f;
    const int r0 = khalf * 8;
    q4_lds_barrier();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float xr = __shfl(xs, r0 + e, 32);
        sm.red[mw][kw][r0 + e][lane16] = (float)d[e] * (xr * wsc);
    }
    q4_lds_barrier();
    if (kw == 0) {
        void *y_out = args.y[pi];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t r = m_base + lr;
            if (r < M) {
                float tot = sm.red[mw][0][lr][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += sm.red[mw][w][lr][lane16];
                const size_t idx = (size_t)r * N + col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

/* Zero-dequant pure-iu8 2-N-tile (32 cols/WG) W128 kernel for M = 2..16 (100% coalesced x_q, 2x WMMA rate). */
template <int OUT_F32, int NW_K, int M8>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_w128_m16_iu8_nt2_kernel(
    const uint4        *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi];
    const uint32_t N = args.N[pi], ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;

    q4_iu8_i32x8 d0 = {0, 0, 0, 0, 0, 0, 0, 0}, d1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1 = w0 + (size_t)ng * 32u;
    const uint32_t k_start = (uint32_t)wave, k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 ua = q4_nt_load_u4(w0 + (size_t)k_start * 32u + lane);
        uint4 ub = q4_nt_load_u4(w1 + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            uint4 ua_n{}, ub_n{};
            if (kg_n < ng) {
                ua_n = q4_nt_load_u4(w0 + (size_t)kg_n * 32u + lane);
                ub_n = q4_nt_load_u4(w1 + (size_t)kg_n * 32u + lane);
            }
            const uint4 xv = x_q[(size_t)kg * 32u + (uint32_t)lane];
            const q4_iu8_i32x2 xa0 = { (int)xv.x, (int)xv.y }, xa1 = { (int)xv.z, (int)xv.w };
            const q4_iu8_i32x2 wa0 = { (int)ua.x, (int)ua.y }, wa1 = { (int)ua.z, (int)ua.w };
            const q4_iu8_i32x2 wb0 = { (int)ub.x, (int)ub.y }, wb1 = { (int)ub.z, (int)ub.w };
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wa0, d0, false);
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wa1, d0, false);
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d1, false);
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d1, false);
            ua = ua_n; ub = ub_n;
        }
    }

    const uint32_t col0 = (nt0 << 4u);
    const float wsc0 = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + (uint32_t)lane16]);
    const float wsc1 = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + 16u + (uint32_t)lane16]);
    const float xs = (khalf == 0) ? x_sc[lane16] : 0.0f;
    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][M8 ? 8 : 16][32];
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float xr = __shfl(xs, r0 + e, 32);
            s_red[wave][r0 + e][lane16] = (float)d0[e] * (xr * wsc0);
            s_red[wave][r0 + e][16 + lane16] = (float)d1[e] * (xr * wsc1);
        }
    }
    q4_lds_barrier();
    void *y_out = args.y[pi];
    if constexpr (M8) {
        if (wave == 0) {
            const uint32_t col = col0 + (uint32_t)lane;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if ((uint32_t)e < M) {
                    float tot = s_red[0][e][lane];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][e][lane];
                    const size_t idx = (size_t)e * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    } else if (wave < 2) {
        const uint32_t col = col0 + (uint32_t)(wave * 16 + lane16);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            if (r < M) {
                float tot = s_red[0][r][wave * 16 + lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += s_red[w][r][wave * 16 + lane16];
                const size_t idx = (size_t)r * N + col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

/* Zero-dequant pure-iu8 1-N-tile (16 cols/WG) W128 kernel for M = 2..16 (out_proj / o_proj). */
template <int OUT_F32, int NW_K, int M8>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_w128_m16_iu8_kernel(
    const uint4        *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi], ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    q4_iu8_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave, k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 wc = q4_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            uint4 wn{};
            if (kg_n < ng) wn = q4_nt_load_u4(w_base + (size_t)kg_n * 32u + lane);
            const uint4 xv = x_q[(size_t)kg * 32u + (uint32_t)lane];
            const q4_iu8_i32x2 xa0 = { (int)xv.x, (int)xv.y }, xa1 = { (int)xv.z, (int)xv.w };
            const q4_iu8_i32x2 wb0 = { (int)wc.x, (int)wc.y }, wb1 = { (int)wc.z, (int)wc.w };
            d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d, false);
            d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d, false);
            wc = wn;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    const float xs = (khalf == 0) ? x_sc[lane16] : 0.0f;
    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][M8 ? 8 : 16][16];
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = (float)d[e] * (__shfl(xs, r0 + e, 32) * wsc);
    }
    q4_lds_barrier();
    if (wave == 0 && (!M8 || khalf == 0)) {
        void *y_out = args.y[pi];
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
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

#endif /* Q4_HIP_TILED_I8_W128_SMALL_IU8_HPP */
