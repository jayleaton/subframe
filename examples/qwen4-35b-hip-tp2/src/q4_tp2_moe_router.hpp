/*
 * q4_tp2_moe_router.hpp — Low-VGPR 16x16 GFX12 FP16 WMMA router257 GEMM (M=2..64, K=2048).
 * 8 waves/WG split K=2048 (256 K/wave = 16 WMMAs/wave), 1 accumulator/wave (zero split-K scratch,
 * zero atomics, ~32 VGPRs, full occupancy across M=2..64 -> 5.5..7.0 us vs 9.6 us scalar).
 */
#ifndef Q4_TP2_MOE_ROUTER_HPP
#define Q4_TP2_MOE_ROUTER_HPP

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace q4_tp2_moe {

using r257_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using r257_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using r257_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ r257_f16x8 r257_load_bf16x8_as_f16x8(const uint16_t *p) {
    const r257_u32x4 u = *reinterpret_cast<const r257_u32x4 *>(p);
    r257_f16x8 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = __uint_as_float((u[i] & 0xFFFFu) << 16u);
        const float b = __uint_as_float(u[i] & 0xFFFF0000u);
        r[2 * i + 0] = (_Float16)a;
        r[2 * i + 1] = (_Float16)b;
    }
    return r;
}

/* Grid = (ceil(N/16), ceil(M/16)), Block = 256 (8 waves split K=2048). */
__global__ void __launch_bounds__(256)
q4_tp2_router257_k2048_f16_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    float          *__restrict__ y_out,
    uint32_t M, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t nt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t col = nt * 16u + lane16;
    const uint32_t row = m0 + lane16;
    const bool valid_n = (col < N);
    const bool valid_m = (row < M);

    const uint32_t k_start = wave * 256u + khalf * 8u;
    const uint16_t *xp = x_bf16 + (size_t)(valid_m ? row : 0u) * 2048u + k_start;
    const uint16_t *wp = w_f16  + (size_t)(valid_n ? col : 0u) * 2048u + k_start;

    r257_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    r257_f16x8 av0 = valid_m ? r257_load_bf16x8_as_f16x8(xp) : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
    r257_f16x8 bv0 = valid_n ? *reinterpret_cast<const r257_f16x8 *>(wp) : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        r257_f16x8 avn{}, bvn{};
        if (s + 1 < 16) {
            if (valid_m) avn = r257_load_bf16x8_as_f16x8(xp + (s + 1) * 16);
            if (valid_n) bvn = *reinterpret_cast<const r257_f16x8 *>(wp + (s + 1) * 16);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv0, acc);
        av0 = avn;
        bv0 = bvn;
    }

    __shared__ float s_red[8][16][16];
    const uint32_t r0 = khalf * 8u;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + (uint32_t)e][lane16] = acc[e];
    __syncthreads();
    if (wave == 0u && valid_n) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t lr = r0 + (uint32_t)e;
            const uint32_t gr = m0 + lr;
            if (gr < M) {
                const float v = ((s_red[0][lr][lane16] + s_red[1][lr][lane16])
                               + (s_red[2][lr][lane16] + s_red[3][lr][lane16]))
                              + ((s_red[4][lr][lane16] + s_red[5][lr][lane16])
                               + (s_red[6][lr][lane16] + s_red[7][lr][lane16]));
                y_out[(size_t)gr * N + col] = v;
            }
        }
    }
#else
    (void)x_bf16; (void)w_f16; (void)y_out; (void)M; (void)N;
    __builtin_trap();
#endif
}

} /* namespace q4_tp2_moe */

#endif /* Q4_TP2_MOE_ROUTER_HPP */
