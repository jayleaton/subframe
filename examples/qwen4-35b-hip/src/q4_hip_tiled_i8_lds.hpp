/*
 * q4_hip_tiled_i8_lds.hpp — Pass 21 Software-Pipelined L2-Cached BM=128xBN=128xBK=64 FP16 WMMA
 * Prefill Kernel for TILED INT8_W32 / INT4_W32 on RDNA4 (gfx1201):
 *   - 128 rows x 128 cols per block (256 threads = 8 waves in 2x4 wave layout -> 64 acc VGPRs).
 *   - XOR-swizzled 32 KB double-buffered s_x[2][128][64]: 0 bank conflicts, 2x fewer barriers,
 *     32 WMMAs/wave per barrier, cvt_pkrtz BF16->FP16, true fetch -> WMMA -> stash pipeline!
 */
#ifndef Q4_HIP_TILED_I8_LDS_HPP
#define Q4_HIP_TILED_I8_LDS_HPP

/* Included by q4_hip_tiled_i8_prefill.hpp after q4_hip_dense.hpp primitives are defined. */

static __device__ __forceinline__ q4_dense_f16x8 q4_bf16u4_to_f16x8(uint4 r) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto pk = [](uint32_t w) -> uint32_t {
        const float f0 = __builtin_bit_cast(float, w << 16u);
        const float f1 = __builtin_bit_cast(float, w & 0xFFFF0000u);
        return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(f0, f1));
    };
    const uint4 out = { pk(r.x), pk(r.y), pk(r.z), pk(r.w) };
    return __builtin_bit_cast(q4_dense_f16x8, out);
#else
    q4_dense_f16x8 v;
    v[0] = (_Float16)__uint_as_float((r.x & 0xFFFFu) << 16u);
    v[1] = (_Float16)__uint_as_float(r.x & 0xFFFF0000u);
    v[2] = (_Float16)__uint_as_float((r.y & 0xFFFFu) << 16u);
    v[3] = (_Float16)__uint_as_float(r.y & 0xFFFF0000u);
    v[4] = (_Float16)__uint_as_float((r.z & 0xFFFFu) << 16u);
    v[5] = (_Float16)__uint_as_float(r.z & 0xFFFF0000u);
    v[6] = (_Float16)__uint_as_float((r.w & 0xFFFFu) << 16u);
    v[7] = (_Float16)__uint_as_float(r.w & 0xFFFF0000u);
    return v;
#endif
}

template <int BITS, int OUT_F32>
__global__ void __launch_bounds__(256, 2) q4_tiled_i8_wmma_lds_prefill_kernel(
    const uint16_t *__restrict__ x_bf16,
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
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t m0 = by * 128u;
    if (m0 >= M) return;

    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t nt0 = bx * 8u + (uint32_t)(wn * 2);
    const uint32_t nt1 = nt0 + 1u;
    const bool nv0 = ((nt0 << 4u) < N);
    const bool nv1 = ((nt1 << 4u) < N);
    const uint32_t ng = K >> 5u;      /* 32-element weight groups */
    const uint32_t n64 = ng >> 1u;    /* 64-element LDS stages */
    if (n64 == 0u) return;

    const W_t *w0_base = static_cast<const W_t *>(w_tiled) + ((size_t)nt0 * ng) * 64u;
    const W_t *w1_base = w0_base + (size_t)ng * 64u;
    const S_t *sc0_base = reinterpret_cast<const S_t *>(sc_tiled) + ((size_t)nt0 * ng) * 16u;
    const S_t *sc1_base = sc0_base + (size_t)ng * 16u;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][128][64]; /* 32 KB XOR-swizzled */

    /* 256 threads load 128 rows x 64 cols (1024 uint4s = 4 loads/thread: 4 rows x 1 c8) */
    const uint32_t r0 = tid >> 3u;     /* 0..31 */
    const uint32_t c8 = tid & 7u;      /* 0..7 -> 8 cols each */
    const uint32_t sw0 = c8 ^ (r0 & 7u);
    bool lv[4];
    const uint16_t *lx[4];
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
        for (uint32_t q = 0u; q < 4u; ++q) {
            rx[q] = lv[q] ? *reinterpret_cast<const uint4 *>(lx[q] + ko) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash_x = [&](uint32_t buf) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r0 + q * 32u] + (sw0 << 3u)) = q4_bf16u4_to_f16x8(rx[q]);
        }
    };

    fetch_x(0u);
    S_t sc0_c = 0, sc1_c = 0;
    W_t w00_c = 0, w01_c = 0, w10_c = 0, w11_c = 0;
    if (nv0) {
        sc0_c = sc0_base[lane16];
        w00_c = w0_base[lane]; w01_c = w0_base[32u + lane];
    }
    if (nv1) {
        sc1_c = sc1_base[lane16];
        w10_c = w1_base[lane]; w11_c = w1_base[32u + lane];
    }
    stash_x(0u);
    q4_lds_barrier();

    q4_f32x8 acc[4][2];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint32_t row_off = (uint32_t)(wm * 64 + lane16);
    const uint32_t rsw = (uint32_t)(lane16 & 7);

    auto run_w32 = [&](uint32_t cur, uint32_t sub, S_t s0, S_t s1,
                       W_t a00, W_t a01, W_t a10, W_t a11) __attribute__((always_inline)) {
        q4_dense_f16x8 b00, b01, b10{}, b11{};
        if constexpr (BITS == 40) {
            b00 = q4_dequant_a4x8_to_f16x8(a00, s0);
            b01 = q4_dequant_a4x8_to_f16x8(a01, s0);
            if (nv1) { b10 = q4_dequant_a4x8_to_f16x8(a10, s1); b11 = q4_dequant_a4x8_to_f16x8(a11, s1); }
        } else if constexpr (BITS == 4) {
            const _Float16 hs0 = __builtin_bit_cast(_Float16, s0), hs1 = __builtin_bit_cast(_Float16, s1);
            b00 = q4_dequant_i4x8_to_f16x8(a00, hs0);
            b01 = q4_dequant_i4x8_to_f16x8(a01, hs0);
            if (nv1) { b10 = q4_dequant_i4x8_to_f16x8(a10, hs1); b11 = q4_dequant_i4x8_to_f16x8(a11, hs1); }
        } else {
            const _Float16 hs0 = __builtin_bit_cast(_Float16, s0), hs1 = __builtin_bit_cast(_Float16, s1);
            b00 = q4_dequant_i8x8_to_f16x8(a00, hs0);
            b01 = q4_dequant_i8x8_to_f16x8(a01, hs0);
            if (nv1) { b10 = q4_dequant_i8x8_to_f16x8(a10, hs1); b11 = q4_dequant_i8x8_to_f16x8(a11, hs1); }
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
        const uint32_t cur = s & 1u;
        const uint32_t g1 = s * 2u + 1u;
        if (s + 1u < n64) fetch_x(s + 1u);

        S_t sc0_1 = sc0_c, sc1_1 = sc1_c;
        W_t w00_1 = w00_c, w01_1 = w01_c, w10_1 = w10_c, w11_1 = w11_c;
        if (nv0) {
            sc0_1 = sc0_base[(size_t)g1 * 16u + (uint32_t)lane16];
            const W_t *p0 = w0_base + (size_t)g1 * 64u;
            w00_1 = p0[lane]; w01_1 = p0[32u + lane];
        }
        if (nv1) {
            sc1_1 = sc1_base[(size_t)g1 * 16u + (uint32_t)lane16];
            const W_t *p1 = w1_base + (size_t)g1 * 64u;
            w10_1 = p1[lane]; w11_1 = p1[32u + lane];
        }
        if (nv0) run_w32(cur, 0u, sc0_c, sc1_c, w00_c, w01_c, w10_c, w11_c);

        if (s + 1u < n64) {
            const uint32_t g2 = (s + 1u) * 2u;
            if (nv0) {
                sc0_c = sc0_base[(size_t)g2 * 16u + (uint32_t)lane16];
                const W_t *p0 = w0_base + (size_t)g2 * 64u;
                w00_c = p0[lane]; w01_c = p0[32u + lane];
            }
            if (nv1) {
                sc1_c = sc1_base[(size_t)g2 * 16u + (uint32_t)lane16];
                const W_t *p1 = w1_base + (size_t)g2 * 64u;
                w10_c = p1[lane]; w11_c = p1[32u + lane];
            }
        }
        if (nv0) run_w32(cur, 1u, sc0_1, sc1_1, w00_1, w01_1, w10_1, w11_1);

        if (s + 1u < n64) {
            stash_x(cur ^ 1u);
            q4_lds_barrier();
        }
    }

    if (!nv0) return;
    const uint32_t col0 = (nt0 << 4u) + (uint32_t)lane16;
    const uint32_t col1 = col0 + 16u;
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

#endif /* Q4_HIP_TILED_I8_LDS_HPP */
