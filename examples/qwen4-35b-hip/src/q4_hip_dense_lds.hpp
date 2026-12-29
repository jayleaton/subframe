/*
 * q4_hip_dense_lds.hpp — High-occupancy double-buffered LDS BF16/F16 WMMA GEMM (BM=64, BN=64, BK=32)
 * for gfx1201 dense projections (moe.router257, etc.) when M >= 32, N >= 64, (K & 63) == 0.
 */
#ifndef Q4_HIP_DENSE_LDS_HPP
#define Q4_HIP_DENSE_LDS_HPP

#include "q4_hip_common.hpp"

typedef short    q4_lds_bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 q4_lds_f16x8  __attribute__((ext_vector_type(8)));
typedef float    q4_lds_f32x8  __attribute__((ext_vector_type(8)));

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

#endif /* Q4_HIP_DENSE_LDS_HPP */
