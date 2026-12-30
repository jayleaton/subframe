/*
 * q4_hip_tiled_i8_prefill.hpp — Pass 18 High-Reuse RDNA4 (gfx1201) FP16 WMMA Kernels
 * for TILED INT8_W32 / INT4_W32:
 *   - q4_tiled_i8_multi_m32_kernel: fused multi-output Split-K WMMA for M = 17..32
 *     (eliminates the c=4/c=8 verify concurrency cliff by reading weights ONCE across 32 rows!)
 *   - q4_tiled_i8_wmma_prefill_mt_kernel<BITS, OUT_F32, MT>: MT=4 (64 rows/blk) &
 *     MT=8 (128 rows/blk) with 2-deep nontemporal weight prefetch (4x fewer DRAM weight reads!)
 */
#ifndef Q4_HIP_TILED_I8_PREFILL_HPP
#define Q4_HIP_TILED_I8_PREFILL_HPP

/* Included by q4_hip_tiled_i8.hpp after Q4TiledI8MultiArgs is defined. */
#include "q4_hip_tiled_i8_lds.hpp"

template <int BITS, int OUT_F32, int NW_K>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_multi_m32_kernel(
    const uint16_t     *__restrict__ x_bf16,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * 32u;
    const bool mv0 = (m0 + (uint32_t)lane16 < M);
    const bool mv1 = (m0 + 16u + (uint32_t)lane16 < M);
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    using S_t = typename std::conditional<(BITS == 40), uint32_t, uint16_t>::type;
    const S_t *sc_base = reinterpret_cast<const S_t *>(args.sc[pi]) + ((size_t)nt * ng) * 16u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step  = (uint32_t)NW_K;
    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (k_start < ng) {
        using W_t = typename std::conditional<(BITS == 4 || BITS == 40), uint32_t, uint64_t>::type;
        const W_t *w_base = static_cast<const W_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
        S_t sc_cur = __builtin_nontemporal_load(sc_base + (size_t)k_start * 16u + (uint32_t)lane16);
        W_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)k_start * 64u + lane);
        W_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)k_start * 64u + 32u + lane);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_nxt = kg + k_step;
            S_t sc_nxt = sc_cur;
            W_t r0_nxt = r0_cur, r1_nxt = r1_cur;
            if (kg_nxt < ng) {
                sc_nxt = __builtin_nontemporal_load(sc_base + (size_t)kg_nxt * 16u + (uint32_t)lane16);
                const W_t *wtn = w_base + (size_t)kg_nxt * 64u;
                r0_nxt = __builtin_nontemporal_load(wtn + lane);
                r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
            }
            const uint32_t k_grp = kg << 5u;
            q4_dense_f16x8 bv0, bv1;
            if constexpr (BITS == 40) {
                bv0 = q4_dequant_a4x8_to_f16x8(r0_cur, sc_cur);
                bv1 = q4_dequant_a4x8_to_f16x8(r1_cur, sc_cur);
            } else if constexpr (BITS == 4) {
                const _Float16 hs = __builtin_bit_cast(_Float16, sc_cur);
                bv0 = q4_dequant_i4x8_to_f16x8(r0_cur, hs);
                bv1 = q4_dequant_i4x8_to_f16x8(r1_cur, hs);
            } else {
                const _Float16 hs = __builtin_bit_cast(_Float16, sc_cur);
                bv0 = q4_dequant_i8x8_to_f16x8(r0_cur, hs);
                bv1 = q4_dequant_i8x8_to_f16x8(r1_cur, hs);
            }
            q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
            if (mv0) {
                const uint16_t *xp0 = x_bf16 + (size_t)(m0 + (uint32_t)lane16) * K + k_grp + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp0);
                av1 = q4_load_bf16x8_as_f16x8(xp0 + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv0, acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv1, acc0);

            q4_dense_f16x8 av2 = {0,0,0,0,0,0,0,0}, av3 = {0,0,0,0,0,0,0,0};
            if (mv1) {
                const uint16_t *xp1 = x_bf16 + (size_t)(m0 + 16u + (uint32_t)lane16) * K + k_grp + (uint32_t)(khalf * 8);
                av2 = q4_load_bf16x8_as_f16x8(xp1);
                av3 = q4_load_bf16x8_as_f16x8(xp1 + 16u);
            }
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av2, bv0, acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av3, bv1, acc1);

            sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][16][16];
    void *y_out = args.y[pi];

#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc0[e];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t r = m0 + lr;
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
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc1[e];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = (uint32_t)(r0 + e);
            const uint32_t r = m0 + 16u + lr;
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
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Pass 20 L2-Cached 64-Row Prefill HC Down + Inline Inject (128 <= M < 512) */
template <int INJ_IS_F16>
__global__ void __launch_bounds__(128) q4_hc_down_prefill_kernel(
    const uint16_t *__restrict__ x_f16,
    const uint64_t *__restrict__ down_w_tiled,
    const uint16_t *__restrict__ down_sc_tiled,
    const uint16_t *__restrict__ inj_w,
    uint16_t       *__restrict__ act_bf16,
    uint16_t       *__restrict__ inj_bf16,
    uint32_t        M,
    uint32_t        K,
    uint32_t        low
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t nt = bx, m0 = by * 64u, ng = K >> 5u;
    const uint32_t col = nt * 16u + (uint32_t)lane16;
    if (col >= low || m0 >= M) return;

    const uint64_t *wt_base = down_w_tiled + ((size_t)nt * ng) * 64u;
    const uint16_t *sc_base = down_sc_tiled + ((size_t)nt * ng) * 16u;
    const uint16_t *iwr = (nt < 4u && inj_w != nullptr && inj_bf16 != nullptr) ? (inj_w + (size_t)nt * K) : nullptr;
    bool mv[4]; q4_f32x8 acc[4]; float acc_inj[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        mv[mt] = (m0 + (uint32_t)(mt * 16 + lane16) < M);
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    _Float16 sc_cur = __builtin_bit_cast(_Float16, sc_base[(size_t)wave * 16u + (uint32_t)lane16]);
    uint64_t r0_cur = wt_base[(size_t)wave * 64u + lane];
    uint64_t r1_cur = wt_base[(size_t)wave * 64u + 32u + lane];
    for (uint32_t kg = (uint32_t)wave; kg < ng; kg += 4u) {
        _Float16 sc_nxt = sc_cur; uint64_t r0_nxt = r0_cur, r1_nxt = r1_cur;
        if (kg + 4u < ng) {
            sc_nxt = __builtin_bit_cast(_Float16, sc_base[(size_t)(kg + 4u) * 16u + (uint32_t)lane16]);
            const uint64_t *wtn = wt_base + (size_t)(kg + 4u) * 64u;
            r0_nxt = wtn[lane]; r1_nxt = wtn[32u + lane];
        }
        const uint32_t k_grp = kg << 5u;
        const q4_dense_f16x8 bv0 = q4_dequant_i8x8_to_f16x8(r0_cur, sc_cur);
        const q4_dense_f16x8 bv1 = q4_dequant_i8x8_to_f16x8(r1_cur, sc_cur);
        uint4 iu0{}, iu1{};
        if (iwr != nullptr) {
            const uint16_t *ip = iwr + k_grp + (uint32_t)(khalf * 8);
            q4_dense_f16x8 iv0, iv1;
            if constexpr (INJ_IS_F16) { iv0 = *reinterpret_cast<const q4_dense_f16x8 *>(ip); iv1 = *reinterpret_cast<const q4_dense_f16x8 *>(ip + 16u); }
            else { iv0 = q4_load_bf16x8_as_f16x8(ip); iv1 = q4_load_bf16x8_as_f16x8(ip + 16u); }
            iu0 = __builtin_bit_cast(uint4, iv0); iu1 = __builtin_bit_cast(uint4, iv1);
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
            if (mv[mt]) {
                const uint16_t *xp = x_f16 + (size_t)(m0 + (uint32_t)(mt * 16 + lane16)) * K + k_grp + (uint32_t)(khalf * 8);
                av0 = *reinterpret_cast<const q4_dense_f16x8 *>(xp); av1 = *reinterpret_cast<const q4_dense_f16x8 *>(xp + 16u);
                if (iwr != nullptr) {
                    const uint4 au0 = __builtin_bit_cast(uint4, av0), au1 = __builtin_bit_cast(uint4, av1);
                    acc_inj[mt] = q4_fdot2(iu0.x, au0.x, acc_inj[mt]); acc_inj[mt] = q4_fdot2(iu0.y, au0.y, acc_inj[mt]);
                    acc_inj[mt] = q4_fdot2(iu0.z, au0.z, acc_inj[mt]); acc_inj[mt] = q4_fdot2(iu0.w, au0.w, acc_inj[mt]);
                    acc_inj[mt] = q4_fdot2(iu1.x, au1.x, acc_inj[mt]); acc_inj[mt] = q4_fdot2(iu1.y, au1.y, acc_inj[mt]);
                    acc_inj[mt] = q4_fdot2(iu1.z, au1.z, acc_inj[mt]); acc_inj[mt] = q4_fdot2(iu1.w, au1.w, acc_inj[mt]);
                }
            }
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv0, acc[mt]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv1, acc[mt]);
        }
        sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
    }

    __shared__ float s_red[4][16][16], s_inj[4][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[mt][e];
        if (iwr != nullptr) {
            float si = acc_inj[mt] + q4_halfwave_partner(acc_inj[mt]);
            if (khalf == 0 && mv[mt]) s_inj[wave][lane16] = si;
        }
        q4_lds_barrier();
        if (wave == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t out_r = m0 + (uint32_t)(mt * 16 + r0 + e);
                if (out_r < M) {
                    float tot = s_red[0][r0 + e][lane16] + s_red[1][r0 + e][lane16] + s_red[2][r0 + e][lane16] + s_red[3][r0 + e][lane16];
                    float v = q4_round_bf16(q4_round_bf16(tot) * 0.25f);
                    act_bf16[(size_t)out_r * low + col] = q4_f32_to_bf16(q4_silu(v));
                }
            }
            if (iwr != nullptr && khalf == 0 && mv[mt]) {
                float tot = s_inj[0][lane16] + s_inj[1][lane16] + s_inj[2][lane16] + s_inj[3][lane16];
                float v = q4_round_bf16(q4_round_bf16(tot) * 0.25f);
                inj_bf16[(size_t)(m0 + (uint32_t)(mt * 16 + lane16)) * 4u + nt] = q4_f32_to_bf16(2.0f * q4_round_bf16(q4_sigmoid(v)));
            }
        }
        q4_lds_barrier();
    }
#else
    (void)x_f16; (void)down_w_tiled; (void)down_sc_tiled; (void)inj_w; (void)act_bf16; (void)inj_bf16; (void)M; (void)K; (void)low;
#endif
}

/*
 * Pass 23 1x-HBM-Read 64x128 BK=64 8-Wave XOR-Swizzled LDS HC Down + Inline Inject (M >= 128).
 * Grid: dim3(low >> 7, (M+63)>>6) = dim3(2, 32) = 64 blocks (ALL 64 CUs busy!), 16 KB LDS,
 * 2x2 WMMA/wave (2x higher M-reuse & half the weight loads/dequants of BM=32 BN=256!).
 */
template <int INJ_IS_F16>
__global__ void __launch_bounds__(256, 2) q4_hc_down_prefill_lds_kernel(
    const uint16_t *__restrict__ x_f16,
    const uint64_t *__restrict__ down_w_tiled,
    const uint16_t *__restrict__ down_sc_tiled,
    const uint16_t *__restrict__ inj_w,
    uint16_t       *__restrict__ act_bf16,
    uint16_t       *__restrict__ inj_bf16,
    uint32_t        M,
    uint32_t        K,
    uint32_t        low
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t m0 = by * 64u, ng = K >> 5u, n64 = ng >> 1u;
    if (m0 >= M || n64 == 0u) return;

    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int wm = wave >> 2, wn = wave & 3;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt0 = bx * 8u + (uint32_t)(wn * 2);
    const uint32_t col0 = nt0 * 16u + (uint32_t)lane16;

    const uint64_t *wt_b0 = down_w_tiled + ((size_t)nt0 * ng) * 64u;
    const uint64_t *wt_b1 = wt_b0 + (size_t)ng * 64u;
    const uint16_t *sc_b0 = down_sc_tiled + ((size_t)nt0 * ng) * 16u;
    const uint16_t *sc_b1 = sc_b0 + (size_t)ng * 16u;
    const uint16_t *iwr = (bx == 0u && inj_w != nullptr && inj_bf16 != nullptr)
        ? (inj_w + (size_t)wn * K) : nullptr;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][64][64]; /* 16 KB XOR-swizzled */

    /* 256 threads load 64 rows x 64 cols (2 uint4 loads/thread; r0 and r0+32 share sw!) */
    const uint32_t r0 = tid >> 3u;
    const uint32_t c8 = tid & 7u;
    const uint32_t sw = c8 ^ (r0 & 7u);
    const bool lv0 = (m0 + r0 < M), lv1 = (m0 + r0 + 32u < M);
    const uint16_t *lx0 = lv0 ? (x_f16 + (size_t)(m0 + r0) * K + (c8 << 3u)) : nullptr;
    const uint16_t *lx1 = lv1 ? (x_f16 + (size_t)(m0 + r0 + 32u) * K + (c8 << 3u)) : nullptr;

    uint4 rx0 = lv0 ? *reinterpret_cast<const uint4 *>(lx0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 rx1 = lv1 ? *reinterpret_cast<const uint4 *>(lx1) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(s_x[0][r0] + (sw << 3u)) = rx0;
    *reinterpret_cast<uint4 *>(s_x[0][r0 + 32u] + (sw << 3u)) = rx1;
    q4_lds_barrier();

    q4_f32x8 acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    float acc_inj[2] = {0.f, 0.f};
    const uint32_t r_off0 = (uint32_t)(wm * 32 + lane16);
    const uint32_t r_off1 = r_off0 + 16u;
    const uint32_t rsw = (uint32_t)(lane16 & 7);

    auto load_w = [&](uint32_t g, _Float16 sc[2], uint64_t w0v[2], uint64_t w1v[2]) __attribute__((always_inline)) {
        sc[0] = __builtin_bit_cast(_Float16, sc_b0[(size_t)g * 16u + (uint32_t)lane16]);
        sc[1] = __builtin_bit_cast(_Float16, sc_b1[(size_t)g * 16u + (uint32_t)lane16]);
        const uint64_t *p0 = wt_b0 + (size_t)g * 64u;
        const uint64_t *p1 = wt_b1 + (size_t)g * 64u;
        w0v[0] = p0[lane]; w1v[0] = p0[32u + lane];
        w0v[1] = p1[lane]; w1v[1] = p1[32u + lane];
    };
    auto mma_w32 = [&](uint32_t cur, uint32_t sub, uint32_t g,
                       const _Float16 sc[2], const uint64_t w0v[2], const uint64_t w1v[2]) __attribute__((always_inline)) {
        const uint32_t c8_0 = (sub * 4u + (uint32_t)khalf) ^ rsw;
        const uint32_t c8_1 = (sub * 4u + 2u + (uint32_t)khalf) ^ rsw;
        const q4_dense_f16x8 a00 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off0] + (c8_0 << 3u));
        const q4_dense_f16x8 a01 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off0] + (c8_1 << 3u));
        const q4_dense_f16x8 a10 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off1] + (c8_0 << 3u));
        const q4_dense_f16x8 a11 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off1] + (c8_1 << 3u));
        if (iwr != nullptr) {
            const uint16_t *ip = iwr + ((size_t)g << 5u) + (uint32_t)(khalf * 8);
            q4_dense_f16x8 iv0, iv1;
            if constexpr (INJ_IS_F16) { iv0 = *reinterpret_cast<const q4_dense_f16x8 *>(ip); iv1 = *reinterpret_cast<const q4_dense_f16x8 *>(ip + 16u); }
            else { iv0 = q4_load_bf16x8_as_f16x8(ip); iv1 = q4_load_bf16x8_as_f16x8(ip + 16u); }
            const uint4 iu0 = __builtin_bit_cast(uint4, iv0), iu1 = __builtin_bit_cast(uint4, iv1);
            const uint4 u00 = __builtin_bit_cast(uint4, a00), u01 = __builtin_bit_cast(uint4, a01);
            const uint4 u10 = __builtin_bit_cast(uint4, a10), u11 = __builtin_bit_cast(uint4, a11);
            acc_inj[0] = q4_fdot2(iu0.x, u00.x, acc_inj[0]); acc_inj[0] = q4_fdot2(iu0.y, u00.y, acc_inj[0]);
            acc_inj[0] = q4_fdot2(iu0.z, u00.z, acc_inj[0]); acc_inj[0] = q4_fdot2(iu0.w, u00.w, acc_inj[0]);
            acc_inj[0] = q4_fdot2(iu1.x, u01.x, acc_inj[0]); acc_inj[0] = q4_fdot2(iu1.y, u01.y, acc_inj[0]);
            acc_inj[0] = q4_fdot2(iu1.z, u01.z, acc_inj[0]); acc_inj[0] = q4_fdot2(iu1.w, u01.w, acc_inj[0]);
            acc_inj[1] = q4_fdot2(iu0.x, u10.x, acc_inj[1]); acc_inj[1] = q4_fdot2(iu0.y, u10.y, acc_inj[1]);
            acc_inj[1] = q4_fdot2(iu0.z, u10.z, acc_inj[1]); acc_inj[1] = q4_fdot2(iu0.w, u10.w, acc_inj[1]);
            acc_inj[1] = q4_fdot2(iu1.x, u11.x, acc_inj[1]); acc_inj[1] = q4_fdot2(iu1.y, u11.y, acc_inj[1]);
            acc_inj[1] = q4_fdot2(iu1.z, u11.z, acc_inj[1]); acc_inj[1] = q4_fdot2(iu1.w, u11.w, acc_inj[1]);
        }
        const q4_dense_f16x8 b00 = q4_dequant_i8x8_to_f16x8(w0v[0], sc[0]);
        const q4_dense_f16x8 b01 = q4_dequant_i8x8_to_f16x8(w1v[0], sc[0]);
        const q4_dense_f16x8 b10 = q4_dequant_i8x8_to_f16x8(w0v[1], sc[1]);
        const q4_dense_f16x8 b11 = q4_dequant_i8x8_to_f16x8(w1v[1], sc[1]);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a00, b00, acc[0][0]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a10, b00, acc[1][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a00, b10, acc[0][1]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a10, b10, acc[1][1]);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a01, b01, acc[0][0]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a11, b01, acc[1][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a01, b11, acc[0][1]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a11, b11, acc[1][1]);
    };

    _Float16 sc_c[2], sc_1[2];
    uint64_t r0_c[2], r1_c[2], r0_1[2], r1_1[2];
    load_w(0u, sc_c, r0_c, r1_c);

    for (uint32_t s = 0u; s < n64; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t g0 = s * 2u, g1 = g0 + 1u;
        if (s + 1u < n64) {
            const size_t ko = (size_t)(s + 1u) << 6u;
            rx0 = lv0 ? *reinterpret_cast<const uint4 *>(lx0 + ko) : make_uint4(0u, 0u, 0u, 0u);
            rx1 = lv1 ? *reinterpret_cast<const uint4 *>(lx1 + ko) : make_uint4(0u, 0u, 0u, 0u);
        }
        load_w(g1, sc_1, r0_1, r1_1);
        mma_w32(cur, 0u, g0, sc_c, r0_c, r1_c);
        if (s + 1u < n64) load_w(g0 + 2u, sc_c, r0_c, r1_c);
        mma_w32(cur, 1u, g1, sc_1, r0_1, r1_1);
        if (s + 1u < n64) {
            *reinterpret_cast<uint4 *>(s_x[cur ^ 1u][r0] + (sw << 3u)) = rx0;
            *reinterpret_cast<uint4 *>(s_x[cur ^ 1u][r0 + 32u] + (sw << 3u)) = rx1;
            q4_lds_barrier();
        }
    }

    const uint32_t r_base = m0 + (uint32_t)(wm * 32 + khalf * 8);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t col = col0 + (uint32_t)(t * 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t out_r = r_base + (uint32_t)(mt * 16 + e);
                const uint32_t b_lo = (uint32_t)q4_f32_to_bf16(q4_silu(q4_round_bf16(q4_round_bf16(acc[mt][t][e]) * 0.25f)));
                const uint32_t b_hi = (uint32_t)__builtin_amdgcn_mov_dpp(b_lo, 0xb1, 0xf, 0xf, true);
                if ((lane16 & 1) == 0 && out_r < M) {
                    *reinterpret_cast<uint32_t *>(act_bf16 + (size_t)out_r * low + col) = b_lo | (b_hi << 16u);
                }
            }
        }
    }
    if (iwr != nullptr) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float si = acc_inj[mt] + q4_halfwave_partner(acc_inj[mt]);
            const uint32_t gr = m0 + (uint32_t)(wm * 32 + mt * 16 + lane16);
            if (khalf == 0 && gr < M) {
                const float v = q4_round_bf16(q4_round_bf16(si) * 0.25f);
                inj_bf16[(size_t)gr * 4u + (uint32_t)wn] = q4_f32_to_bf16(2.0f * q4_round_bf16(q4_sigmoid(v)));
            }
        }
    }
#else
    (void)x_f16; (void)down_w_tiled; (void)down_sc_tiled; (void)inj_w; (void)act_bf16; (void)inj_bf16; (void)M; (void)K; (void)low;
#endif
}

/* Pass 20 64x128 8-Wave XOR-Swizzled LDS L2-Cached HC Up + Mix (8x fewer act loads, 1 barrier, 0 epilogue LDS!) */
__global__ void __launch_bounds__(256, 2) q4_hc_up_mix_prefill_kernel(
    const uint16_t *__restrict__ act_bf16,
    const uint64_t *__restrict__ up_w_tiled,
    const uint16_t *__restrict__ up_sc_tiled,
    const uint16_t *__restrict__ x_f16,
    uint16_t       *__restrict__ mixed_out,
    uint32_t        M,
    uint32_t        D
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t d0 = bx * 128u, m0 = by * 64u;
    if (d0 >= D || m0 >= M) return;

    __shared__ _Float16 s_act[64][256]; /* 32 KB exact, XOR-swizzled (c8 ^ (r&7)) -> 0 bank conflicts, 2 blk/CU! */

    const uint32_t ld_r = threadIdx.x >> 2u;
    const uint32_t ld_c0 = threadIdx.x & 3u;
    const bool lv = (m0 + ld_r < M);
    const uint16_t *ap = lv ? (act_bf16 + (size_t)(m0 + ld_r) * 256u) : nullptr;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t c8 = j * 4u + ld_c0;
        const uint32_t sc8 = c8 ^ (ld_r & 7u);
        *reinterpret_cast<q4_dense_f16x8 *>(s_act[ld_r] + (sc8 << 3u)) =
            lv ? q4_load_bf16x8_as_f16x8(ap + (c8 << 3u)) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
    }
    q4_lds_barrier();

    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wm = wave >> 2, wn = wave & 3;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t d_col0 = d0 + (uint32_t)(wn * 32 + lane16);
    const uint32_t d_col1 = d_col0 + 16u;
    const uint32_t r_base = m0 + (uint32_t)(wm * 32 + khalf * 8);

    q4_f32x8 mix[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        mix[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        mix[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

#pragma nounroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t nt0 = ((s * D + d0) >> 4u) + (uint32_t)(wn * 2);
        const uint64_t *w0 = up_w_tiled + ((size_t)nt0 * 8u) * 64u;
        const uint64_t *w1 = w0 + 8u * 64u;
        const uint16_t *sc0 = up_sc_tiled + ((size_t)nt0 * 8u) * 16u;
        const uint16_t *sc1 = sc0 + 8u * 16u;

        q4_f32x8 acc[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        _Float16 s0_c = __builtin_bit_cast(_Float16, sc0[lane16]);
        _Float16 s1_c = __builtin_bit_cast(_Float16, sc1[lane16]);
        uint64_t w00_c = w0[lane], w01_c = w0[32u + lane];
        uint64_t w10_c = w1[lane], w11_c = w1[32u + lane];
#pragma nounroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            _Float16 s0_n = s0_c, s1_n = s1_c;
            uint64_t w00_n = w00_c, w01_n = w01_c, w10_n = w10_c, w11_n = w11_c;
            if (g + 1u < 8u) {
                s0_n = __builtin_bit_cast(_Float16, sc0[(size_t)(g + 1u) * 16u + (uint32_t)lane16]);
                s1_n = __builtin_bit_cast(_Float16, sc1[(size_t)(g + 1u) * 16u + (uint32_t)lane16]);
                const uint64_t *p0 = w0 + (size_t)(g + 1u) * 64u;
                const uint64_t *p1 = w1 + (size_t)(g + 1u) * 64u;
                w00_n = p0[lane]; w01_n = p0[32u + lane];
                w10_n = p1[lane]; w11_n = p1[32u + lane];
            }
            const q4_dense_f16x8 b00 = q4_dequant_i8x8_to_f16x8(w00_c, s0_c);
            const q4_dense_f16x8 b01 = q4_dequant_i8x8_to_f16x8(w01_c, s0_c);
            const q4_dense_f16x8 b10 = q4_dequant_i8x8_to_f16x8(w10_c, s1_c);
            const q4_dense_f16x8 b11 = q4_dequant_i8x8_to_f16x8(w11_c, s1_c);
            const uint32_t c8_0 = g * 4u + (uint32_t)khalf;
            const uint32_t c8_1 = c8_0 + 2u;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint32_t sr = (uint32_t)(wm * 32 + mt * 16 + lane16);
                const uint32_t sw = sr & 7u;
                const q4_dense_f16x8 av0 = *reinterpret_cast<const q4_dense_f16x8 *>(s_act[sr] + ((c8_0 ^ sw) << 3u));
                const q4_dense_f16x8 av1 = *reinterpret_cast<const q4_dense_f16x8 *>(s_act[sr] + ((c8_1 ^ sw) << 3u));
                acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, b00, acc[mt][0]);
                acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, b10, acc[mt][1]);
                acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, b01, acc[mt][0]);
                acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, b11, acc[mt][1]);
            }
            s0_c = s0_n; s1_c = s1_n;
            w00_c = w00_n; w01_c = w01_n; w10_c = w10_n; w11_c = w11_n;
        }
        /* Issue all 4 hardware-transposed 128-bit x_f16 loads upfront for max MLP! */
        const uint32_t cg = (uint32_t)((lane >> 3) & 1), vj = (uint32_t)(lane & 7);
        const uint32_t cnt = (M - m0 < 64u) ? (M - m0) : 64u;
        uint4 px[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            uint32_t rloc = (uint32_t)(wm * 32 + mt * 16 + khalf * 8) + vj;
            if (rloc >= cnt) rloc = cnt - 1u;
            const uint16_t *xr = x_f16 + ((size_t)(m0 + rloc) * 4u + s) * D + d0 + (uint32_t)(wn * 32) + cg * 8u;
            px[mt][0] = q4_load_tr_b128(xr);
            px[mt][1] = q4_load_tr_b128(xr + 16u);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const q4_dense_f16x8 x0v = __builtin_bit_cast(q4_dense_f16x8, px[mt][0]);
            const q4_dense_f16x8 x1v = __builtin_bit_cast(q4_dense_f16x8, px[mt][1]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float g0 = q4_round_bf16(q4_sigmoid(q4_round_bf16(acc[mt][0][e])));
                const float g1 = q4_round_bf16(q4_sigmoid(q4_round_bf16(acc[mt][1][e])));
                mix[mt][0][e] += q4_round_bf16(g0 * (float)x0v[e]);
                mix[mt][1][e] += q4_round_bf16(g1 * (float)x1v[e]);
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t gr = r_base + (uint32_t)(mt * 16 + e);
            const uint32_t b0_lo = (uint32_t)q4_f32_to_bf16(mix[mt][0][e] * 0.25f);
            const uint32_t b0_hi = (uint32_t)__builtin_amdgcn_mov_dpp(b0_lo, 0xb1, 0xf, 0xf, true);
            const uint32_t b1_lo = (uint32_t)q4_f32_to_bf16(mix[mt][1][e] * 0.25f);
            const uint32_t b1_hi = (uint32_t)__builtin_amdgcn_mov_dpp(b1_lo, 0xb1, 0xf, 0xf, true);
            if ((lane16 & 1) == 0 && gr < M) {
                *reinterpret_cast<uint32_t *>(mixed_out + (size_t)gr * D + d_col0) = b0_lo | (b0_hi << 16u);
                *reinterpret_cast<uint32_t *>(mixed_out + (size_t)gr * D + d_col1) = b1_lo | (b1_hi << 16u);
            }
        }
    }
#else
    (void)act_bf16; (void)up_w_tiled; (void)up_sc_tiled; (void)x_f16; (void)mixed_out; (void)M; (void)D;
#endif
}

#endif /* Q4_HIP_TILED_I8_PREFILL_HPP */
