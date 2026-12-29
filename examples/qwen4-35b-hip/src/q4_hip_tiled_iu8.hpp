/*
 * q4_hip_tiled_iu8.hpp — Native RDNA4 (gfx1201) INT8 WMMA (`wmma_i32_16x16x16_iu8_w32_gfx12`)
 * for Q4_PROJ_INT8_W32_TILED across M = 1..64:
 *   - 1 tiny L2-resident pre-quant kernel (`q4_quant_x_i8_w32_kernel`, 0 LDS, 0 barriers)
 *     packs BF16 x[M, K] into per-32-K int8 x_q[M, K] + float x_sc[M, K/32] in d_xh scratch.
 *   - Single weight read across ALL M = 1..64:
 *     - M = 1..32: `q4_tiled_iu8_multi_kernel` (`MT = 1/2`, <= 76 VGPRs -> 3+ waves/SIMD).
 *     - M = 33..64: `q4_tiled_iu8_m64_kernel` (2 M-waves x MT=2 sharing weight tiles via 4.5 KiB
 *       double-buffered LDS -> 1x HBM weight read across all 64 rows at ~76 VGPRs!).
 */
#ifndef Q4_HIP_TILED_IU8_HPP
#define Q4_HIP_TILED_IU8_HPP

/* Included by q4_hip_tiled_i8.hpp after Q4TiledI8MultiArgs is defined. */

typedef int q4_iu8_i32x2 __attribute__((ext_vector_type(2)));
typedef int q4_iu8_i32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t q4_iu8_pack_i8x4(
    float a, float b, float c, float d, float inv
) {
    const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

/* Pre-quantize BF16 x[M, K] -> int8 x_q[M, K] + float x_sc[M, K/32] (1 wave = 8 groups of 32 = 256 elems). */
__global__ void __launch_bounds__(32) q4_quant_x_i8_w32_kernel(
    const uint16_t *__restrict__ x_bf16,
    int8_t         *__restrict__ x_q,
    float          *__restrict__ x_sc,
    uint32_t        K,
    uint32_t        ng
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_g = lane >> 2u;
    const uint32_t lane_4 = lane & 3u;
    const uint32_t g = blockIdx.x * 8u + lane_g;
    const uint32_t r = blockIdx.y;
    if (g >= ng) return;

    const size_t base = (size_t)r * K + (size_t)g * 32u + (size_t)lane_4 * 8u;
    const uint4 u = *reinterpret_cast<const uint4 *>(x_bf16 + base);
    float f[8];
    f[0] = __uint_as_float(u.x << 16u);
    f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16u);
    f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16u);
    f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16u);
    f[7] = __uint_as_float(u.w & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane_4 == 0u) x_sc[(size_t)r * ng + g] = amax * (1.0f / 127.0f);
    const uint2 qv = make_uint2(
        q4_iu8_pack_i8x4(f[0], f[1], f[2], f[3], inv),
        q4_iu8_pack_i8x4(f[4], f[5], f[6], f[7], inv)
    );
    *reinterpret_cast<uint2 *>(x_q + base) = qv;
}

/* Native INT8-WMMA Multi-Output Kernel (M = 1..32, MT = 1/2, M1/M8 specializations, <= 72 VGPRs). */
template <int OUT_F32, int NW_K, int MT, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_iu8_multi_kernel(
    const int8_t       *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int M1 = (M_MODE == 1);
    constexpr int M8 = (M_MODE == 8);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * (uint32_t)(MT * 16);
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    bool mv[MT];
    q4_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mv[mt] = M1 ? (lane16 == 0) : (m0 + (uint32_t)(mt * 16 + lane16) < M);
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint16_t *sc_base = args.sc[pi] + ((size_t)nt * ng) * 16u;
    const uint64_t *w_base = static_cast<const uint64_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step  = (uint32_t)NW_K;

    if (k_start < ng) {
        _Float16 sc_cur = __builtin_bit_cast(_Float16, sc_base[(size_t)k_start * 16u + (uint32_t)lane16]);
        uint64_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)k_start * 64u + lane);
        uint64_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)k_start * 64u + 32u + lane);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_nxt = kg + k_step;
            _Float16 sc_nxt = sc_cur;
            uint64_t r0_nxt = r0_cur, r1_nxt = r1_cur;
            if (kg_nxt < ng) {
                sc_nxt = __builtin_bit_cast(_Float16, sc_base[(size_t)kg_nxt * 16u + (uint32_t)lane16]);
                const uint64_t *wtn = w_base + (size_t)kg_nxt * 64u;
                r0_nxt = __builtin_nontemporal_load(wtn + lane);
                r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
            }
            const float wsc = (float)sc_cur;
            const q4_iu8_i32x2 wb0 = { (int)(uint32_t)r0_cur, (int)(uint32_t)(r0_cur >> 32u) };
            const q4_iu8_i32x2 wb1 = { (int)(uint32_t)r1_cur, (int)(uint32_t)(r1_cur >> 32u) };
            const uint32_t k_grp = kg << 5u;

#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                q4_iu8_i32x2 xa0 = {0, 0}, xa1 = {0, 0};
                float xsc_row = 0.0f;
                if (mv[mt]) {
                    const uint32_t row = m0 + (uint32_t)(mt * 16 + lane16);
                    const int8_t *xp = x_q + (size_t)row * K + k_grp + (uint32_t)(khalf * 8);
                    const uint64_t x0 = *reinterpret_cast<const uint64_t *>(xp);
                    const uint64_t x1 = *reinterpret_cast<const uint64_t *>(xp + 16u);
                    xa0 = { (int)(uint32_t)x0, (int)(uint32_t)(x0 >> 32u) };
                    xa1 = { (int)(uint32_t)x1, (int)(uint32_t)(x1 >> 32u) };
                    if (khalf == 0) xsc_row = x_sc[(size_t)row * ng + kg];
                }
                q4_iu8_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d, false);
                if constexpr (M1) {
                    const float xs0 = __shfl(xsc_row, 0, 32);
                    acc[0][0] = fmaf((float)d[0] * xs0, wsc, acc[0][0]);
                } else if constexpr (M8) {
                    if (khalf == 0) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float xs_e = __shfl(xsc_row, e, 32);
                            acc[0][e] = fmaf((float)d[e] * xs_e, wsc, acc[0][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float xs_e = __shfl(xsc_row, khalf * 8 + e, 32);
                        acc[mt][e] = fmaf((float)d[e] * xs_e, wsc, acc[mt][e]);
                    }
                }
            }
            sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    void *y_out = args.y[pi];
    if constexpr (M1) {
        __shared__ float s_red1[NW_K][16];
        if (khalf == 0) s_red1[wave][lane16] = acc[0][0];
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            float tot = s_red1[0][lane16];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red1[w][lane16];
            if constexpr (OUT_F32) static_cast<float *>(y_out)[col] = tot;
            else static_cast<uint16_t *>(y_out)[col] = q4_f32_to_bf16(tot);
        }
        return;
    }

    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][M8 ? 8 : 16][16];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncthreads();
        if (!M8 || khalf == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[mt][e];
        }
        __syncthreads();
        if (wave == 0 && (!M8 || khalf == 0)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(r0 + e);
                const uint32_t r = m0 + (uint32_t)(mt * 16) + lr;
                if (r < M) {
                    float tot = s_red[0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][lr][lane16];
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

/* Ping-pong 2-column (32 cols/WG) INT8-WMMA kernel for wide M=2..16 (halves x_q loads & xsc shuffles!). */
template <int OUT_F32, int NW_K, int M8>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_iu8_multi_nc2_kernel(
    const int8_t       *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt0 << 4u) >= N) return;

    const bool mv = ((uint32_t)lane16 < M);
    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint16_t *sc_a = args.sc[pi] + ((size_t)nt0 * ng) * 16u;
    const uint16_t *sc_b = sc_a + (size_t)ng * 16u;
    const uint64_t *w_a = static_cast<const uint64_t *>(args.w[pi]) + ((size_t)nt0 * ng) * 64u;
    const uint64_t *w_b = w_a + (size_t)ng * 64u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        _Float16 sca = __builtin_bit_cast(_Float16, sc_a[(size_t)k_start * 16u + (uint32_t)lane16]);
        uint64_t r0a = __builtin_nontemporal_load(w_a + (size_t)k_start * 64u + lane);
        uint64_t r1a = __builtin_nontemporal_load(w_a + (size_t)k_start * 64u + 32u + lane);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const _Float16 scb = __builtin_bit_cast(_Float16, sc_b[(size_t)kg * 16u + (uint32_t)lane16]);
            const uint64_t *wtb = w_b + (size_t)kg * 64u;
            const uint64_t r0b = __builtin_nontemporal_load(wtb + lane);
            const uint64_t r1b = __builtin_nontemporal_load(wtb + 32u + lane);

            const uint32_t k_grp = kg << 5u;
            q4_iu8_i32x2 xa0 = {0, 0}, xa1 = {0, 0};
            float xsc_row = 0.0f;
            if (mv) {
                const int8_t *xp = x_q + (size_t)lane16 * K + k_grp + (uint32_t)(khalf * 8);
                const uint64_t x0 = *reinterpret_cast<const uint64_t *>(xp);
                const uint64_t x1 = *reinterpret_cast<const uint64_t *>(xp + 16u);
                xa0 = { (int)(uint32_t)x0, (int)(uint32_t)(x0 >> 32u) };
                xa1 = { (int)(uint32_t)x1, (int)(uint32_t)(x1 >> 32u) };
                if (khalf == 0) xsc_row = x_sc[(size_t)lane16 * ng + kg];
            }

            const q4_iu8_i32x2 wba0 = { (int)(uint32_t)r0a, (int)(uint32_t)(r0a >> 32u) };
            const q4_iu8_i32x2 wba1 = { (int)(uint32_t)r1a, (int)(uint32_t)(r1a >> 32u) };
            q4_iu8_i32x8 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wba0, d0, false);
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wba1, d0, false);

            const uint32_t kg_nxt = kg + k_step;
            _Float16 sca_n = sca;
            uint64_t r0a_n = r0a, r1a_n = r1a;
            if (kg_nxt < ng) {
                sca_n = __builtin_bit_cast(_Float16, sc_a[(size_t)kg_nxt * 16u + (uint32_t)lane16]);
                const uint64_t *wta = w_a + (size_t)kg_nxt * 64u;
                r0a_n = __builtin_nontemporal_load(wta + lane);
                r1a_n = __builtin_nontemporal_load(wta + 32u + lane);
            }

            const q4_iu8_i32x2 wbb0 = { (int)(uint32_t)r0b, (int)(uint32_t)(r0b >> 32u) };
            const q4_iu8_i32x2 wbb1 = { (int)(uint32_t)r1b, (int)(uint32_t)(r1b >> 32u) };
            q4_iu8_i32x8 d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wbb0, d1, false);
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wbb1, d1, false);

            const float wsca = (float)sca, wscb = (float)scb;
            if constexpr (M8) {
                if (khalf == 0) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float xs = __shfl(xsc_row, e, 32);
                        acc0[e] = fmaf((float)d0[e] * xs, wsca, acc0[e]);
                        acc1[e] = fmaf((float)d1[e] * xs, wscb, acc1[e]);
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float xs = __shfl(xsc_row, khalf * 8 + e, 32);
                    acc0[e] = fmaf((float)d0[e] * xs, wsca, acc0[e]);
                    acc1[e] = fmaf((float)d1[e] * xs, wscb, acc1[e]);
                }
            }
            sca = sca_n; r0a = r0a_n; r1a = r1a_n;
        }
    }

    const uint32_t col0 = (nt0 << 4u) + (uint32_t)lane16;
    const uint32_t col1 = col0 + 16u;
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][M8 ? 8 : 16][32];
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][r0 + e][lane16] = acc0[e];
            s_red[wave][r0 + e][16 + lane16] = acc1[e];
        }
    }
    __syncthreads();
    if (wave == 0 && (!M8 || khalf == 0)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            if (r < M) {
                float t0 = s_red[0][r][lane16], t1 = s_red[0][r][16 + lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) {
                    t0 += s_red[w][r][lane16];
                    t1 += s_red[w][r][16 + lane16];
                }
                const size_t i0 = (size_t)r * N + col0;
                const size_t i1 = (size_t)r * N + col1;
                if constexpr (OUT_F32) {
                    static_cast<float *>(y_out)[i0] = t0;
                    static_cast<float *>(y_out)[i1] = t1;
                } else {
                    static_cast<uint16_t *>(y_out)[i0] = q4_f32_to_bf16(t0);
                    static_cast<uint16_t *>(y_out)[i1] = q4_f32_to_bf16(t1);
                }
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

/* 2-M-wave LDS weight-sharing INT8-WMMA kernel (M = 33..64, MT = 2/wave -> <= 80 VGPRs, 1x HBM weight read!). */
template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(2 * NW_K * 32) q4_tiled_iu8_m64_kernel(
    const int8_t       *__restrict__ x_q,
    const float        *__restrict__ x_sc,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int mw = wave & 1;
    const int kw = wave >> 1;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    const uint32_t m_base = (uint32_t)(mw * 32);
    const bool mv0 = (m_base + (uint32_t)lane16) < M;
    const bool mv1 = (m_base + 16u + (uint32_t)lane16) < M;
    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ union {
        struct {
            uint64_t w[2][NW_K][64];
            float sc[2][NW_K][16];
        } stg;
        float red[2][NW_K][16][16];
    } sm;

    const uint16_t *sc_base = args.sc[pi] + ((size_t)nt * ng) * 16u;
    const uint64_t *w_base = static_cast<const uint64_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;

    if ((uint32_t)kw < ng) {
        sm.stg.w[0][kw][mw * 32 + lane] = __builtin_nontemporal_load(w_base + (size_t)kw * 64u + mw * 32 + lane);
        if (mw == 0 && lane < 16) {
            sm.stg.sc[0][kw][lane] = (float)__builtin_bit_cast(_Float16, sc_base[(size_t)kw * 16u + (uint32_t)lane]);
        }
    }

    uint32_t buf = 0u;
    for (uint32_t kg0 = 0u; kg0 < ng; kg0 += (uint32_t)NW_K, buf ^= 1u) {
        __syncthreads();
        const uint32_t kg_nxt = kg0 + (uint32_t)NW_K + (uint32_t)kw;
        uint64_t r_nxt = 0u;
        float sc_nxt = 0.0f;
        if (kg_nxt < ng) {
            r_nxt = __builtin_nontemporal_load(w_base + (size_t)kg_nxt * 64u + mw * 32 + lane);
            if (mw == 0 && lane < 16) {
                sc_nxt = (float)__builtin_bit_cast(_Float16, sc_base[(size_t)kg_nxt * 16u + (uint32_t)lane]);
            }
        }

        const uint32_t kg = kg0 + (uint32_t)kw;
        if (kg < ng) {
            const uint64_t r0 = sm.stg.w[buf][kw][lane];
            const uint64_t r1 = sm.stg.w[buf][kw][32 + lane];
            const float wsc = sm.stg.sc[buf][kw][lane16];
            const q4_iu8_i32x2 wb0 = { (int)(uint32_t)r0, (int)(uint32_t)(r0 >> 32u) };
            const q4_iu8_i32x2 wb1 = { (int)(uint32_t)r1, (int)(uint32_t)(r1 >> 32u) };
            const uint32_t k_grp = kg << 5u;

            {
                q4_iu8_i32x2 xa0 = {0, 0}, xa1 = {0, 0};
                float xsc_row = 0.0f;
                if (mv0) {
                    const uint32_t row = m_base + (uint32_t)lane16;
                    const int8_t *xp = x_q + (size_t)row * K + k_grp + (uint32_t)(khalf * 8);
                    const uint64_t x0 = *reinterpret_cast<const uint64_t *>(xp);
                    const uint64_t x1 = *reinterpret_cast<const uint64_t *>(xp + 16u);
                    xa0 = { (int)(uint32_t)x0, (int)(uint32_t)(x0 >> 32u) };
                    xa1 = { (int)(uint32_t)x1, (int)(uint32_t)(x1 >> 32u) };
                    if (khalf == 0) xsc_row = x_sc[(size_t)row * ng + kg];
                }
                q4_iu8_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d, false);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float xs_e = __shfl(xsc_row, khalf * 8 + e, 32);
                    acc0[e] = fmaf((float)d[e] * xs_e, wsc, acc0[e]);
                }
            }
            {
                q4_iu8_i32x2 xa0 = {0, 0}, xa1 = {0, 0};
                float xsc_row = 0.0f;
                if (mv1) {
                    const uint32_t row = m_base + 16u + (uint32_t)lane16;
                    const int8_t *xp = x_q + (size_t)row * K + k_grp + (uint32_t)(khalf * 8);
                    const uint64_t x0 = *reinterpret_cast<const uint64_t *>(xp);
                    const uint64_t x1 = *reinterpret_cast<const uint64_t *>(xp + 16u);
                    xa0 = { (int)(uint32_t)x0, (int)(uint32_t)(x0 >> 32u) };
                    xa1 = { (int)(uint32_t)x1, (int)(uint32_t)(x1 >> 32u) };
                    if (khalf == 0) xsc_row = x_sc[(size_t)row * ng + kg];
                }
                q4_iu8_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d, false);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float xs_e = __shfl(xsc_row, khalf * 8 + e, 32);
                    acc1[e] = fmaf((float)d[e] * xs_e, wsc, acc1[e]);
                }
            }
        }

        if (kg_nxt < ng) {
            sm.stg.w[buf ^ 1u][kw][mw * 32 + lane] = r_nxt;
            if (mw == 0 && lane < 16) sm.stg.sc[buf ^ 1u][kw][lane] = sc_nxt;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    auto emit_tile = [&](const q4_f32x8 &acc, uint32_t row_off) {
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.red[mw][kw][r0 + e][lane16] = acc[e];
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(r0 + e);
                const uint32_t r = m_base + row_off + lr;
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
    };
    emit_tile(acc0, 0u);
    emit_tile(acc1, 16u);
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

template <int OUT_F32>
static inline int q4_project_tiled_iu8_multi(
    const uint16_t          *x_bf16,
    const Q4TiledI8MultiArgs &args,
    uint32_t                 tot_nt,
    uint32_t                 M,
    uint32_t                 K,
    void                    *xh_scratch,
    hipStream_t              stream,
    int                      pre_quant = 0
) {
    const uint32_t ng = K >> 5u;
    const size_t q_bytes = ((size_t)M * K + 255u) & ~size_t(255u);
    const size_t sc_bytes = (size_t)M * ng * sizeof(float);
    if (xh_scratch == nullptr || M <= 16u || M > 64u || (q_bytes + sc_bytes) > (size_t)64u * 8192u * 2u) return 0;

    int8_t *x_q = static_cast<int8_t *>(xh_scratch);
    float *x_sc = reinterpret_cast<float *>(x_q + q_bytes);
    if (!pre_quant) {
        q4_quant_x_i8_w32_kernel<<<dim3((ng + 7u) >> 3u, M), 32, 0, stream>>>(x_bf16, x_q, x_sc, K, ng);
    }

    const bool use_8w = (tot_nt <= 128u && ng >= 32u);
    bool all_n32 = (tot_nt >= 256u);
    for (uint32_t i = 0u; i < args.count && all_n32; ++i) {
        if ((args.N[i] & 31u) != 0u) all_n32 = false;
    }
    if (M == 1u) {
        if (use_8w) q4_tiled_iu8_multi_kernel<OUT_F32, 8, 1, 1><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, 1u, K);
        else        q4_tiled_iu8_multi_kernel<OUT_F32, 4, 1, 1><<<tot_nt, 128, 0, stream>>>(x_q, x_sc, args, 1u, K);
    } else if (M <= 8u) {
        if (all_n32)     q4_tiled_iu8_multi_nc2_kernel<OUT_F32, 4, 1><<<tot_nt >> 1u, 128, 0, stream>>>(x_q, x_sc, args, M, K);
        else if (use_8w) q4_tiled_iu8_multi_kernel<OUT_F32, 8, 1, 8><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, M, K);
        else             q4_tiled_iu8_multi_kernel<OUT_F32, 4, 1, 8><<<tot_nt, 128, 0, stream>>>(x_q, x_sc, args, M, K);
    } else if (M <= 16u) {
        if (all_n32)     q4_tiled_iu8_multi_nc2_kernel<OUT_F32, 4, 0><<<tot_nt >> 1u, 128, 0, stream>>>(x_q, x_sc, args, M, K);
        else if (use_8w) q4_tiled_iu8_multi_kernel<OUT_F32, 8, 1, 0><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, M, K);
        else             q4_tiled_iu8_multi_kernel<OUT_F32, 4, 1, 0><<<tot_nt, 128, 0, stream>>>(x_q, x_sc, args, M, K);
    } else if (M <= 32u) {
        if (use_8w) q4_tiled_iu8_multi_kernel<OUT_F32, 8, 2, 0><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, M, K);
        else        q4_tiled_iu8_multi_kernel<OUT_F32, 4, 2, 0><<<tot_nt, 128, 0, stream>>>(x_q, x_sc, args, M, K);
    } else {
        if (use_8w) q4_tiled_iu8_m64_kernel<OUT_F32, 4><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, M, K);
        else        q4_tiled_iu8_m64_kernel<OUT_F32, 2><<<tot_nt, 128, 0, stream>>>(x_q, x_sc, args, M, K);
    }
    return 1;
}

#endif /* Q4_HIP_TILED_IU8_HPP */
