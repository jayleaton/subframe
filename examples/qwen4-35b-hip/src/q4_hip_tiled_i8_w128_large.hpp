/*
 * q4_hip_tiled_i8_w128_large.hpp — M=33..64 LDS Weight-Sharing iu8 WMMA, M>64 Prefill LDS,
 * and Multi-Output Dispatcher for Q4_PROJ_INT8_W128_TILED (included by q4_hip_tiled_i8_w128.hpp).
 */
#ifndef Q4_HIP_TILED_I8_W128_LARGE_HPP
#define Q4_HIP_TILED_I8_W128_LARGE_HPP

#include "q4_hip_tiled_i8_w128_small_iu8.hpp"

/* 2-M-wave LDS weight-sharing W128 iu8 WMMA for M = 33..64 (1 barrier per 128-K, 1x HBM read!). */
template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(2 * NW_K * 32) q4_tiled_i8_w128_m64_kernel(
    const uint4        *__restrict__ x_q,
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
    const uint32_t nkb = K >> 7u;
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    const uint32_t m_tiles = (M + 15u) >> 4u;
    const uint32_t m_base = (uint32_t)(mw * 32);
    const bool mv0 = (m_base + (uint32_t)lane16) < M;
    const bool mv1 = (m_base + 16u + (uint32_t)lane16) < M;
    q4_iu8_i32x8 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
    q4_iu8_i32x8 d1 = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ union {
        struct {
            uint4 w[2][NW_K][4][32]; /* 8 KB (NW_K=2) or 16 KB (NW_K=4) */
        } stg;
        float red[2][NW_K][16][16];
    } sm;

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;

    if ((uint32_t)kw < nkb) {
        const uint4 *w_kb = w_base + ((size_t)kw * 4u) * 32u;
        sm.stg.w[0][kw][mw * 2 + 0][lane] = q4_nt_load_u4(w_kb + (size_t)(mw * 2 + 0) * 32u + lane);
        sm.stg.w[0][kw][mw * 2 + 1][lane] = q4_nt_load_u4(w_kb + (size_t)(mw * 2 + 1) * 32u + lane);
    }

    uint32_t buf = 0u;
    for (uint32_t kb0 = 0u; kb0 < nkb; kb0 += (uint32_t)NW_K, buf ^= 1u) {
        q4_lds_barrier();
        const uint32_t kb_nxt = kb0 + (uint32_t)NW_K + (uint32_t)kw;
        uint4 rn0{}, rn1{};
        if (kb_nxt < nkb) {
            const uint4 *w_kn = w_base + ((size_t)kb_nxt * 4u) * 32u;
            rn0 = q4_nt_load_u4(w_kn + (size_t)(mw * 2 + 0) * 32u + lane);
            rn1 = q4_nt_load_u4(w_kn + (size_t)(mw * 2 + 1) * 32u + lane);
        }

        const uint32_t kb = kb0 + (uint32_t)kw;
        if (kb < nkb) {
#pragma unroll 2
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint4 wc = sm.stg.w[buf][kw][g][lane];
                const q4_iu8_i32x2 wb0 = { (int)wc.x, (int)wc.y };
                const q4_iu8_i32x2 wb1 = { (int)wc.z, (int)wc.w };
                const uint32_t kg = kb * 4u + g;
                const uint4 xv0 = x_q[((size_t)kg * m_tiles + (uint32_t)(mw * 2)) * 32u + (uint32_t)lane];
                const q4_iu8_i32x2 xa0 = { (int)xv0.x, (int)xv0.y }, xa1 = { (int)xv0.z, (int)xv0.w };
                d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d0, false);
                d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d0, false);
                const uint4 xv1 = x_q[((size_t)kg * m_tiles + (uint32_t)(mw * 2 + 1)) * 32u + (uint32_t)lane];
                const q4_iu8_i32x2 xb0 = { (int)xv1.x, (int)xv1.y }, xb1 = { (int)xv1.z, (int)xv1.w };
                d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb0, true, wb0, d1, false);
                d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb1, true, wb1, d1, false);
            }
        }
        if (kb_nxt < nkb) {
            sm.stg.w[buf ^ 1u][kw][mw * 2 + 0][lane] = rn0;
            sm.stg.w[buf ^ 1u][kw][mw * 2 + 1][lane] = rn1;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    const float xs0 = (mv0 && khalf == 0) ? x_sc[m_base + (uint32_t)lane16] : 0.0f;
    const float xs1 = (mv1 && khalf == 0) ? x_sc[m_base + 16u + (uint32_t)lane16] : 0.0f;
    q4_f32x8 acc0, acc1;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc0[e] = (float)d0[e] * (__shfl(xs0, khalf * 8 + e, 32) * wsc);
        acc1[e] = (float)d1[e] * (__shfl(xs1, khalf * 8 + e, 32) * wsc);
    }
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    auto emit_tile = [&](const q4_f32x8 &acc, uint32_t row_off) {
        q4_lds_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.red[mw][kw][r0 + e][lane16] = acc[e];
        q4_lds_barrier();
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

/* 2-N-tile (32 cols/WG) 2-M-wave LDS weight-sharing W128 iu8 WMMA (MT_M=1: M=17..32, MT_M=2: M=33..64). */
template <int OUT_F32, int NW_K, int MT_M = 2>
__global__ void __launch_bounds__(2 * NW_K * 32) q4_tiled_i8_w128_m64_nt2_kernel(
    const uint4        *__restrict__ x_q,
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
    const uint32_t m_base = (uint32_t)(mw * (MT_M * 16));
    const bool mv0 = (m_base + (uint32_t)lane16) < M;
    const bool mv1 = (MT_M == 2) && ((m_base + 16u + (uint32_t)lane16) < M);
    q4_iu8_i32x8 d0a = {0, 0, 0, 0, 0, 0, 0, 0}, d1a = {0, 0, 0, 0, 0, 0, 0, 0};
    q4_iu8_i32x8 d0b = {0, 0, 0, 0, 0, 0, 0, 0}, d1b = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ union {
        struct {
            uint4 w[2][2][NW_K][4][32]; /* 16 KB (NW_K=2) or 32 KB (NW_K=4) */
        } stg;
        float red[2][NW_K][16][32];
    } sm;

    const uint4 *w0_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1_base = w0_base + (size_t)ng * 32u;

    if ((uint32_t)kw < nkb) {
        const size_t k_off = ((size_t)kw * 4u) * 32u;
        sm.stg.w[0][0][kw][mw * 2 + 0][lane] = q4_nt_load_u4(w0_base + k_off + (size_t)(mw * 2 + 0) * 32u + lane);
        sm.stg.w[0][0][kw][mw * 2 + 1][lane] = q4_nt_load_u4(w0_base + k_off + (size_t)(mw * 2 + 1) * 32u + lane);
        sm.stg.w[0][1][kw][mw * 2 + 0][lane] = q4_nt_load_u4(w1_base + k_off + (size_t)(mw * 2 + 0) * 32u + lane);
        sm.stg.w[0][1][kw][mw * 2 + 1][lane] = q4_nt_load_u4(w1_base + k_off + (size_t)(mw * 2 + 1) * 32u + lane);
    }

    uint32_t buf = 0u;
    for (uint32_t kb0 = 0u; kb0 < nkb; kb0 += (uint32_t)NW_K, buf ^= 1u) {
        q4_lds_barrier();
        const uint32_t kb_nxt = kb0 + (uint32_t)NW_K + (uint32_t)kw;
        uint4 ra0{}, ra1{}, rb0{}, rb1{};
        if (kb_nxt < nkb) {
            const size_t kn_off = ((size_t)kb_nxt * 4u) * 32u;
            ra0 = q4_nt_load_u4(w0_base + kn_off + (size_t)(mw * 2 + 0) * 32u + lane);
            ra1 = q4_nt_load_u4(w0_base + kn_off + (size_t)(mw * 2 + 1) * 32u + lane);
            rb0 = q4_nt_load_u4(w1_base + kn_off + (size_t)(mw * 2 + 0) * 32u + lane);
            rb1 = q4_nt_load_u4(w1_base + kn_off + (size_t)(mw * 2 + 1) * 32u + lane);
        }

        const uint32_t kb = kb0 + (uint32_t)kw;
        if (kb < nkb) {
#pragma unroll 2
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t kg = kb * 4u + g;
                const uint4 xv0 = x_q[((size_t)kg * m_tiles + (uint32_t)(mw * MT_M)) * 32u + (uint32_t)lane];
                const q4_iu8_i32x2 xa0 = { (int)xv0.x, (int)xv0.y }, xa1 = { (int)xv0.z, (int)xv0.w };
                q4_iu8_i32x2 xb0 = {0, 0}, xb1 = {0, 0};
                if constexpr (MT_M == 2) {
                    const uint4 xv1 = x_q[((size_t)kg * m_tiles + (uint32_t)(mw * 2 + 1)) * 32u + (uint32_t)lane];
                    xb0 = { (int)xv1.x, (int)xv1.y }; xb1 = { (int)xv1.z, (int)xv1.w };
                }
                const uint4 wca = sm.stg.w[buf][0][kw][g][lane];
                const q4_iu8_i32x2 wa0 = { (int)wca.x, (int)wca.y }, wa1 = { (int)wca.z, (int)wca.w };
                d0a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wa0, d0a, false);
                d0a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wa1, d0a, false);
                if constexpr (MT_M == 2) {
                    d1a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb0, true, wa0, d1a, false);
                    d1a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb1, true, wa1, d1a, false);
                }

                const uint4 wcb = sm.stg.w[buf][1][kw][g][lane];
                const q4_iu8_i32x2 wb0 = { (int)wcb.x, (int)wcb.y }, wb1 = { (int)wcb.z, (int)wcb.w };
                d0b = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d0b, false);
                d0b = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d0b, false);
                if constexpr (MT_M == 2) {
                    d1b = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb0, true, wb0, d1b, false);
                    d1b = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb1, true, wb1, d1b, false);
                }
            }
        }
        if (kb_nxt < nkb) {
            sm.stg.w[buf ^ 1u][0][kw][mw * 2 + 0][lane] = ra0;
            sm.stg.w[buf ^ 1u][0][kw][mw * 2 + 1][lane] = ra1;
            sm.stg.w[buf ^ 1u][1][kw][mw * 2 + 0][lane] = rb0;
            sm.stg.w[buf ^ 1u][1][kw][mw * 2 + 1][lane] = rb1;
        }
    }

    const uint32_t col0 = (nt0 << 4u);
    const float wsca = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + (uint32_t)lane16]);
    const float wscb = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + 16u + (uint32_t)lane16]);
    const float xs0 = (mv0 && khalf == 0) ? x_sc[m_base + (uint32_t)lane16] : 0.0f;
    const float xs1 = (MT_M == 2 && mv1 && khalf == 0) ? x_sc[m_base + 16u + (uint32_t)lane16] : 0.0f;
    q4_f32x8 acc0a, acc1a, acc0b, acc1b;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float x0 = __shfl(xs0, khalf * 8 + e, 32);
        acc0a[e] = (float)d0a[e] * (x0 * wsca);
        acc0b[e] = (float)d0b[e] * (x0 * wscb);
        if constexpr (MT_M == 2) {
            const float x1 = __shfl(xs1, khalf * 8 + e, 32);
            acc1a[e] = (float)d1a[e] * (x1 * wsca);
            acc1b[e] = (float)d1b[e] * (x1 * wscb);
        }
    }
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    auto emit_pair = [&](const q4_f32x8 &acca, const q4_f32x8 &accb, uint32_t row_off) {
        q4_lds_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.red[mw][kw][r0 + e][lane16] = acca[e];
            sm.red[mw][kw][r0 + e][16 + lane16] = accb[e];
        }
        q4_lds_barrier();
        if (kw < 2) {
            const uint32_t c_loc = (uint32_t)(kw * 16 + lane16);
            const uint32_t col = col0 + c_loc;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(r0 + e);
                const uint32_t r = m_base + row_off + lr;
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
    };
    emit_pair(acc0a, acc0b, 0u);
    if constexpr (MT_M == 2) emit_pair(acc1a, acc1b, 16u);
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K;
#endif
}

/* ========================================================================= */
/* 4. Prefill LDS Kernel for M > 64 (128x128x64, uint4 weight loads, W128)   */
/* ========================================================================= */

template <int OUT_F32>
__global__ void __launch_bounds__(256, 2) q4_tiled_i8_w128_lds_prefill_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint4    *__restrict__ w_tiled,
    const uint16_t *__restrict__ sc_tiled,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t m0 = by * 128u;
    if (m0 >= M) return;

    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int wm = wave >> 2, wn = wave & 3;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt0 = bx * 8u + (uint32_t)(wn * 2), nt1 = nt0 + 1u;
    const bool nv0 = ((nt0 << 4u) < N), nv1 = ((nt1 << 4u) < N);
    const uint32_t ng = K >> 5u, n64 = ng >> 1u;
    if (n64 == 0u) return;

    const uint4 *w0_base = w_tiled + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1_base = w0_base + (size_t)ng * 32u;
    const _Float16 hs0 = nv0 ? __builtin_bit_cast(_Float16, sc_tiled[(nt0 << 4u) + (uint32_t)lane16]) : (_Float16)0.0f;
    const _Float16 hs1 = nv1 ? __builtin_bit_cast(_Float16, sc_tiled[(nt1 << 4u) + (uint32_t)lane16]) : (_Float16)0.0f;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][128][64];
    const uint32_t r0 = tid >> 3u, c8 = tid & 7u, sw0 = c8 ^ (r0 & 7u);
    bool lv[4]; const uint16_t *lx[4];
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = m0 + r0 + q * 32u;
        lv[q] = (r < M);
        lx[q] = lv[q] ? (x_bf16 + (size_t)r * K + (c8 << 3u)) : nullptr;
    }
    uint4 rx[4];
    auto fetch_x = [&](uint32_t s) {
        const size_t ko = (size_t)s << 6u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) rx[q] = lv[q] ? *reinterpret_cast<const uint4 *>(lx[q] + ko) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash_x = [&](uint32_t buf) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q)
            *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r0 + q * 32u] + (sw0 << 3u)) = q4_bf16u4_to_f16x8(rx[q]);
    };

    fetch_x(0u);
    uint4 w0_c = nv0 ? w0_base[lane] : make_uint4(0,0,0,0);
    uint4 w1_c = nv1 ? w1_base[lane] : make_uint4(0,0,0,0);
    stash_x(0u);
    q4_lds_barrier();

    q4_f32x8 acc[4][2];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    const uint32_t row_off = (uint32_t)(wm * 64 + lane16), rsw = (uint32_t)(lane16 & 7);

    auto run_w32 = [&](uint32_t cur, uint32_t sub, _Float16 s0, _Float16 s1, uint4 u0, uint4 u1) __attribute__((always_inline)) {
        const uint64_t a00 = (uint64_t)u0.x | ((uint64_t)u0.y << 32u);
        const uint64_t a01 = (uint64_t)u0.z | ((uint64_t)u0.w << 32u);
        const q4_dense_f16x8 b00 = q4_dequant_i8x8_to_f16x8(a00, s0);
        const q4_dense_f16x8 b01 = q4_dequant_i8x8_to_f16x8(a01, s0);
        q4_dense_f16x8 b10{}, b11{};
        if (nv1) {
            const uint64_t a10 = (uint64_t)u1.x | ((uint64_t)u1.y << 32u);
            const uint64_t a11 = (uint64_t)u1.z | ((uint64_t)u1.w << 32u);
            b10 = q4_dequant_i8x8_to_f16x8(a10, s1);
            b11 = q4_dequant_i8x8_to_f16x8(a11, s1);
        }
        const uint32_t c8_0 = (sub * 4u + (uint32_t)khalf) ^ rsw;
        const uint32_t c8_1 = (sub * 4u + 2u + (uint32_t)khalf) ^ rsw;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const _Float16 *rp = s_x[cur][row_off + (uint32_t)(mt * 16)];
            const q4_dense_f16x8 av0 = *reinterpret_cast<const q4_dense_f16x8 *>(rp + (c8_0 << 3u));
            const q4_dense_f16x8 av1 = *reinterpret_cast<const q4_dense_f16x8 *>(rp + (c8_1 << 3u));
            acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, b00, acc[mt][0]);
            if (nv1) acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, b10, acc[mt][1]);
            acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, b01, acc[mt][0]);
            if (nv1) acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, b11, acc[mt][1]);
        }
    };

    for (uint32_t s = 0u; s < n64; ++s) {
        const uint32_t cur = s & 1u, g1 = s * 2u + 1u;
        if (s + 1u < n64) fetch_x(s + 1u);
        const uint4 w0_1 = nv0 ? w0_base[(size_t)g1 * 32u + lane] : make_uint4(0,0,0,0);
        const uint4 w1_1 = nv1 ? w1_base[(size_t)g1 * 32u + lane] : make_uint4(0,0,0,0);
        if (nv0) run_w32(cur, 0u, hs0, hs1, w0_c, w1_c);
        if (s + 1u < n64) {
            const uint32_t g2 = (s + 1u) * 2u;
            if (nv0) w0_c = w0_base[(size_t)g2 * 32u + lane];
            if (nv1) w1_c = w1_base[(size_t)g2 * 32u + lane];
        }
        if (nv0) run_w32(cur, 1u, hs0, hs1, w0_1, w1_1);
        if (s + 1u < n64) { stash_x(cur ^ 1u); q4_lds_barrier(); }
    }

    if (!nv0) return;
    const uint32_t col0 = (nt0 << 4u) + (uint32_t)lane16, col1 = col0 + 16u;
    const uint32_t r_base = m0 + (uint32_t)(wm * 64 + khalf * 8);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = r_base + (uint32_t)(mt * 16 + e);
            if (r < M) {
                const size_t base = (size_t)r * N;
                if constexpr (OUT_F32) {
                    static_cast<float *>(y_out)[base + col0] = acc[mt][0][e];
                    if (nv1) static_cast<float *>(y_out)[base + col1] = acc[mt][1][e];
                } else {
                    static_cast<uint16_t *>(y_out)[base + col0] = q4_f32_to_bf16(acc[mt][0][e]);
                    if (nv1) static_cast<uint16_t *>(y_out)[base + col1] = q4_f32_to_bf16(acc[mt][1][e]);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)w_tiled; (void)sc_tiled; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

template <int OUT_F32>
static inline void q4_project_tiled_i8_w128_multi(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, hipStream_t stream, void *xh_scratch, int pre_quant = 0
) {
    const uint32_t K = ps[0]->K, nkb = K >> 7u;
    if (M <= 64u && xh_scratch != nullptr) {
        Q4TiledI8MultiArgs args{};
        args.count = count;
        uint32_t tot_nt = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            args.w[i] = ps[i]->w;
            args.sc[i] = (const uint16_t *)ps[i]->suh;
            args.y[i] = ys[i];
            args.N[i] = ps[i]->N;
            args.nt_off[i] = tot_nt;
            tot_nt += (ps[i]->N >> 4u);
        }
        args.nt_off[count] = tot_nt;

        const bool use_8w = (tot_nt <= 128u && nkb >= 16u);
        bool all_n32 = (tot_nt >= 256u);
        for (uint32_t i = 0u; i < count && all_n32; ++i) if ((args.N[i] & 31u) != 0u) all_n32 = false;
        bool use_8w_n32 = (use_8w && tot_nt >= 128u);
        for (uint32_t i = 0u; i < count && use_8w_n32; ++i) if ((args.N[i] & 31u) != 0u) use_8w_n32 = false;

        if (M == 1u) {
            if (use_8w)       q4_tiled_i8_w128_fp16_kernel<OUT_F32, 8, 1, 1><<<tot_nt, 256, 0, stream>>>(x_bf16, args, 1u, K);
            else if (all_n32) q4_tiled_i8_w128_fp16_nt2_kernel<OUT_F32, 4, 1><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, 1u, K);
            else              q4_tiled_i8_w128_fp16_kernel<OUT_F32, 4, 1, 1><<<tot_nt, 128, 0, stream>>>(x_bf16, args, 1u, K);
            return;
        }
        if (M <= 8u) {
            if (all_n32)         q4_tiled_i8_w128_fp16_nt2_kernel<OUT_F32, 4, 8><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, K);
            else if (use_8w_n32) q4_tiled_i8_w128_fp16_nt2_kernel<OUT_F32, 8, 8><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K);
            else if (use_8w)     q4_tiled_i8_w128_fp16_kernel<OUT_F32, 8, 1, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
            else                 q4_tiled_i8_w128_fp16_kernel<OUT_F32, 4, 1, 8><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
            return;
        }
        if (M <= 16u) {
            if (all_n32)         q4_tiled_i8_w128_fp16_nt2_kernel<OUT_F32, 4, 0><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, K);
            else if (use_8w_n32) q4_tiled_i8_w128_fp16_nt2_kernel<OUT_F32, 8, 0><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K);
            else if (use_8w)     q4_tiled_i8_w128_fp16_kernel<OUT_F32, 8, 1, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
            else                 q4_tiled_i8_w128_fp16_kernel<OUT_F32, 4, 1, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
            return;
        }
        const uint32_t m_pad = (M + 15u) & ~15u;
        const size_t q_bytes = ((size_t)m_pad * K + 255u) & ~size_t(255u);
        uint4 *x_q = static_cast<uint4 *>(xh_scratch);
        float *x_sc = reinterpret_cast<float *>(static_cast<uint8_t *>(xh_scratch) + q_bytes);
        if (!pre_quant) {
            q4_quant_x_i8_w128_kernel<<<m_pad, 256, 0, stream>>>(
                x_bf16, reinterpret_cast<uint2 *>(x_q), x_sc, M, K
            );
        }
        if (M <= 32u) {
            bool m32_n32 = (tot_nt >= 128u);
            for (uint32_t i = 0u; i < count && m32_n32; ++i) if ((args.N[i] & 31u) != 0u) m32_n32 = false;
            if (m32_n32) {
                if (use_8w) q4_tiled_i8_w128_m64_nt2_kernel<OUT_F32, 4, 1><<<tot_nt >> 1u, 256, 0, stream>>>(x_q, x_sc, args, M, K);
                else        q4_tiled_i8_w128_m64_nt2_kernel<OUT_F32, 2, 1><<<tot_nt >> 1u, 128, 0, stream>>>(x_q, x_sc, args, M, K);
            } else {
                if (use_8w) q4_tiled_i8_w128_fp16_kernel<OUT_F32, 8, 2, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
                else        q4_tiled_i8_w128_fp16_kernel<OUT_F32, 4, 2, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
            }
        } else {
            bool m64_n32 = (tot_nt >= 128u);
            for (uint32_t i = 0u; i < count && m64_n32; ++i) if ((args.N[i] & 31u) != 0u) m64_n32 = false;
            if (m64_n32)     q4_tiled_i8_w128_m64_4mw_nt2_kernel<OUT_F32, 2><<<tot_nt >> 1u, 256, 0, stream>>>(x_q, x_sc, args, M, K);
            else if (use_8w) q4_tiled_i8_w128_m64_4mw_kernel<OUT_F32, 4><<<tot_nt, 512, 0, stream>>>(x_q, x_sc, args, M, K);
            else             q4_tiled_i8_w128_m64_4mw_kernel<OUT_F32, 2><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, M, K);
        }
        return;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        dim3 g((ps[i]->N + 127u) / 128u, (M + 127u) / 128u);
        q4_tiled_i8_w128_lds_prefill_kernel<OUT_F32><<<g, 256, 0, stream>>>(
            x_bf16, (const uint4 *)ps[i]->w, (const uint16_t *)ps[i]->suh, ys[i], M, K, ps[i]->N
        );
    }
}

#endif /* Q4_HIP_TILED_I8_W128_LARGE_HPP */
