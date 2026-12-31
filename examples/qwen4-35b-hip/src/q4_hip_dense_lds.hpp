/*
 * q4_hip_dense_lds.hpp — High-occupancy double-buffered LDS BF16/F16 WMMA GEMM (BM=64, BN=64, BK=32)
 * for gfx1201 dense projections (moe.router257, etc.) when M >= 32, N >= 64, (K & 63) == 0.
 */
#ifndef Q4_HIP_DENSE_LDS_HPP
#define Q4_HIP_DENSE_LDS_HPP

#include "q4_hip_common.hpp"

typedef __bf16   q4_lds_bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 q4_lds_f16x8  __attribute__((ext_vector_type(8)));
typedef float    q4_lds_f32x8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ q4_lds_f16x8 q4_lds_load_bf16x8_as_f16x8(const uint16_t *p) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(p);
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto pk = [](uint32_t w) -> uint32_t {
        const float f0 = __builtin_bit_cast(float, w << 16u);
        const float f1 = __builtin_bit_cast(float, w & 0xFFFF0000u);
        return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(f0, f1));
    };
    const uint4 out = { pk(raw.x), pk(raw.y), pk(raw.z), pk(raw.w) };
    return __builtin_bit_cast(q4_lds_f16x8, out);
#else
    q4_lds_f16x8 v;
    v[0] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu)); v[1] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.x >> 16u));
    v[2] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu)); v[3] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.y >> 16u));
    v[4] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.z & 0xFFFFu)); v[5] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.z >> 16u));
    v[6] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.w & 0xFFFFu)); v[7] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.w >> 16u));
    return v;
#endif
}

template <int IS_F16, int OUT_F32>
__global__ void __launch_bounds__(256) q4_dense_bf16_lds_wmma_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_u16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 1;      /* 0..3 -> 4 M-tiles (64 rows) */
    const int wn = wave & 1;       /* 0..1 -> 2 N-tiles (64 cols, 32/wave) */
    const int lane16 = lane & 15;
    const int khalf  = lane >> 4;

    const uint32_t m_base = blockIdx.y * 64u;
    const uint32_t n_base = blockIdx.x * 64u;
    const int ld_r = tid >> 2;          /* 0..63 */
    const int ld_c = (tid & 3) * 8;     /* 0, 8, 16, 24 */
    const uint32_t gm = m_base + (uint32_t)ld_r;
    const uint32_t gn = n_base + (uint32_t)ld_r;
    const bool gm_ok = (gm < M);
    const bool gn_ok = (gn < N);

    /* 20 KB total LDS (padded stride 40 = 32+8 u16 -> bank-conflict-free 128B reads!) */
    __shared__ __attribute__((aligned(16))) uint16_t sA[2][64][40];
    __shared__ __attribute__((aligned(16))) uint16_t sB[2][64][40];

    q4_lds_f32x8 acc[2] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}
    };

    uint4 ra = make_uint4(0u, 0u, 0u, 0u);
    uint4 rb = make_uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](uint32_t k0) {
        if (gm_ok) ra = *reinterpret_cast<const uint4 *>(x_bf16 + (size_t)gm * K + k0 + (uint32_t)ld_c);
        else       ra = make_uint4(0u, 0u, 0u, 0u);
        if (gn_ok) rb = *reinterpret_cast<const uint4 *>(w_u16 + (size_t)gn * K + k0 + (uint32_t)ld_c);
        else       rb = make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash = [&](int buf) {
        if constexpr (IS_F16) {
            const uint16_t *p = reinterpret_cast<const uint16_t *>(&ra);
            q4_lds_f16x8 f16v;
#pragma unroll
            for (int j = 0; j < 8; ++j) f16v[j] = (_Float16)q4_bf16_to_f32(p[j]);
            *reinterpret_cast<q4_lds_f16x8 *>(&sA[buf][ld_r][ld_c]) = f16v;
        } else {
            *reinterpret_cast<uint4 *>(&sA[buf][ld_r][ld_c]) = ra;
        }
        *reinterpret_cast<uint4 *>(&sB[buf][ld_r][ld_c]) = rb;
    };

    fetch(0u);
    stash(0);
    __syncthreads();

    int buf = 0;
    const int mr_loc = wm * 16 + lane16;
    const int nr0_loc = wn * 32 + lane16;
    const int nr1_loc = nr0_loc + 16;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        if (k0 + 32u < K) fetch(k0 + 32u);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int koff = kk * 16 + khalf * 8;
            if constexpr (IS_F16) {
                const q4_lds_f16x8 av  = *reinterpret_cast<const q4_lds_f16x8 *>(&sA[buf][mr_loc][koff]);
                const q4_lds_f16x8 bv0 = *reinterpret_cast<const q4_lds_f16x8 *>(&sB[buf][nr0_loc][koff]);
                const q4_lds_f16x8 bv1 = *reinterpret_cast<const q4_lds_f16x8 *>(&sB[buf][nr1_loc][koff]);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv0, acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv1, acc[1]);
            } else {
                const q4_lds_bf16x8 av  = *reinterpret_cast<const q4_lds_bf16x8 *>(&sA[buf][mr_loc][koff]);
                const q4_lds_bf16x8 bv0 = *reinterpret_cast<const q4_lds_bf16x8 *>(&sB[buf][nr0_loc][koff]);
                const q4_lds_bf16x8 bv1 = *reinterpret_cast<const q4_lds_bf16x8 *>(&sB[buf][nr1_loc][koff]);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv0, acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv1, acc[1]);
            }
        }
        if (k0 + 32u < K) {
            buf ^= 1;
            stash(buf);
            __syncthreads();
        }
    }

    const uint32_t out_r0 = m_base + (uint32_t)(wm * 16 + khalf * 8);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t col = n_base + (uint32_t)(wn * 32 + t * 16 + lane16);
        if (col < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r = out_r0 + (uint32_t)e;
                if (r < M) {
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[t][e];
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc[t][e]);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)w_u16; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

/* Fused paired BF16/F16 WMMA projection (N_a == N_b <= 32, e.g. GDN in_a + in_b): 8 waves (2M x 4K), 1x X read. */
template <int IS_F16>
__global__ void __launch_bounds__(256) q4_dense_wmma_pair_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ wa,
    const uint16_t *__restrict__ wb,
    uint16_t       *__restrict__ ya_bf16,
    uint16_t       *__restrict__ yb_bf16,
    uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wm = wave & 1, kw = wave >> 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * 32u + (uint32_t)(wm * 16);
    const uint32_t mr = m0 + (uint32_t)lane16;
    const bool mv = (mr < M);
    const uint32_t col0 = (uint32_t)lane16, col1 = 16u + (uint32_t)lane16;
    const bool cv0 = (col0 < N), cv1 = (col1 < N);
    const uint16_t *xr = mv ? (x_bf16 + (size_t)mr * K + (uint32_t)(khalf * 8)) : nullptr;

    q4_lds_f32x8 aa0 = {0,0,0,0,0,0,0,0}, aa1 = {0,0,0,0,0,0,0,0};
    q4_lds_f32x8 ab0 = {0,0,0,0,0,0,0,0}, ab1 = {0,0,0,0,0,0,0,0};

    const uint32_t k_start = (uint32_t)(kw * 16);
    if (k_start < K) {
        if constexpr (IS_F16) {
            q4_lds_f16x8 av = mv ? q4_lds_load_bf16x8_as_f16x8(xr + k_start) : q4_lds_f16x8{0,0,0,0,0,0,0,0};
            for (uint32_t k0 = k_start; k0 < K; k0 += 64u) {
                const uint32_t kn = k0 + 64u;
                q4_lds_f16x8 av_n = av;
                if (kn < K && mv) av_n = q4_lds_load_bf16x8_as_f16x8(xr + kn);
                const uint32_t koff = k0 + (uint32_t)(khalf * 8);
                const q4_lds_f16x8 wa0 = cv0 ? *reinterpret_cast<const q4_lds_f16x8 *>(wa + (size_t)col0 * K + koff) : q4_lds_f16x8{0,0,0,0,0,0,0,0};
                const q4_lds_f16x8 wa1 = cv1 ? *reinterpret_cast<const q4_lds_f16x8 *>(wa + (size_t)col1 * K + koff) : q4_lds_f16x8{0,0,0,0,0,0,0,0};
                const q4_lds_f16x8 wb0 = cv0 ? *reinterpret_cast<const q4_lds_f16x8 *>(wb + (size_t)col0 * K + koff) : q4_lds_f16x8{0,0,0,0,0,0,0,0};
                const q4_lds_f16x8 wb1 = cv1 ? *reinterpret_cast<const q4_lds_f16x8 *>(wb + (size_t)col1 * K + koff) : q4_lds_f16x8{0,0,0,0,0,0,0,0};
                aa0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, wa0, aa0);
                aa1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, wa1, aa1);
                ab0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, wb0, ab0);
                ab1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, wb1, ab1);
                av = av_n;
            }
        } else {
            q4_lds_bf16x8 av = mv ? *reinterpret_cast<const q4_lds_bf16x8 *>(xr + k_start) : q4_lds_bf16x8{0,0,0,0,0,0,0,0};
            for (uint32_t k0 = k_start; k0 < K; k0 += 64u) {
                const uint32_t kn = k0 + 64u;
                q4_lds_bf16x8 av_n = av;
                if (kn < K && mv) av_n = *reinterpret_cast<const q4_lds_bf16x8 *>(xr + kn);
                const uint32_t koff = k0 + (uint32_t)(khalf * 8);
                const q4_lds_bf16x8 wa0 = cv0 ? *reinterpret_cast<const q4_lds_bf16x8 *>(wa + (size_t)col0 * K + koff) : q4_lds_bf16x8{0,0,0,0,0,0,0,0};
                const q4_lds_bf16x8 wa1 = cv1 ? *reinterpret_cast<const q4_lds_bf16x8 *>(wa + (size_t)col1 * K + koff) : q4_lds_bf16x8{0,0,0,0,0,0,0,0};
                const q4_lds_bf16x8 wb0 = cv0 ? *reinterpret_cast<const q4_lds_bf16x8 *>(wb + (size_t)col0 * K + koff) : q4_lds_bf16x8{0,0,0,0,0,0,0,0};
                const q4_lds_bf16x8 wb1 = cv1 ? *reinterpret_cast<const q4_lds_bf16x8 *>(wb + (size_t)col1 * K + koff) : q4_lds_bf16x8{0,0,0,0,0,0,0,0};
                aa0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, wa0, aa0);
                aa1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, wa1, aa1);
                ab0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, wb0, ab0);
                ab1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, wb1, ab1);
                av = av_n;
            }
        }
    }

    __shared__ float s_red[2][4][16][32]; /* 16 KB -> 4 WGs/CU */
    const int r0 = khalf * 8;
    auto emit_out = [&](const q4_lds_f32x8 &v0, const q4_lds_f32x8 &v1, uint16_t *y_dst) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wm][kw][r0 + e][col0] = v0[e];
            s_red[wm][kw][r0 + e][col1] = v1[e];
        }
        __syncthreads();
        if (kw < 2) {
            const uint32_t col = (uint32_t)(kw * 16 + lane16);
            if (col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t lr = (uint32_t)(r0 + e);
                    const uint32_t r = m0 + lr;
                    if (r < M) {
                        const float tot = (s_red[wm][0][lr][col] + s_red[wm][1][lr][col])
                                        + (s_red[wm][2][lr][col] + s_red[wm][3][lr][col]);
                        y_dst[(size_t)r * N + col] = q4_f32_to_bf16(tot);
                    }
                }
            }
        }
    };
    emit_out(aa0, aa1, ya_bf16);
    __syncthreads();
    emit_out(ab0, ab1, yb_bf16);
#else
    (void)x_bf16; (void)wa; (void)wb; (void)ya_bf16; (void)yb_bf16; (void)M; (void)K; (void)N;
#endif
}

#endif /* Q4_HIP_DENSE_LDS_HPP */
