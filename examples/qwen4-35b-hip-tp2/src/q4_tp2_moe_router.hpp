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

/* Grid = (ceil(N/16), 1), Block = 256 (8 waves split K=2048); reads w_f16 ONCE for MT*16 rows! */
template <int MT>
__global__ void __launch_bounds__(256)
q4_tp2_router257_k2048_f16_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    float          *__restrict__ y_out,
    uint32_t M, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t nt = blockIdx.x;
    const uint32_t row_base = blockIdx.y * (uint32_t)(MT * 16);
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t col = nt * 16u + lane16;
    const bool valid_n = (col < N);
    const uint32_t k_start = wave * 256u + khalf * 8u;
    const uint16_t *wp = w_f16 + (size_t)(valid_n ? col : 0u) * 2048u + k_start;

    bool valid_m[MT];
    const uint16_t *xp[MT];
    r257_f32x8 acc[MT];
    r257_f16x8 av0[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const uint32_t row = row_base + (uint32_t)(mt * 16) + lane16;
        valid_m[mt] = (row < M);
        xp[mt] = x_bf16 + (size_t)(valid_m[mt] ? row : 0u) * 2048u + k_start;
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        av0[mt] = valid_m[mt] ? r257_load_bf16x8_as_f16x8(xp[mt]) : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    r257_f16x8 bv0 = valid_n ? *reinterpret_cast<const r257_f16x8 *>(wp) : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        r257_f16x8 bvn{};
        if (s + 1 < 16 && valid_n) bvn = *reinterpret_cast<const r257_f16x8 *>(wp + (s + 1) * 16);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            r257_f16x8 avn{};
            if (s + 1 < 16 && valid_m[mt]) avn = r257_load_bf16x8_as_f16x8(xp[mt] + (s + 1) * 16);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0[mt], bv0, acc[mt]);
            av0[mt] = avn;
        }
        bv0 = bvn;
    }

    __shared__ float s_red[8][16][16];
    const uint32_t r0 = khalf * 8u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][r0 + (uint32_t)e][lane16] = acc[mt][e];
        __syncthreads();
        if (valid_n) {
            const uint32_t lr = wave * 2u + khalf;
            const uint32_t gr = row_base + (uint32_t)(mt * 16) + lr;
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

/* Fused single-launch router257 GEMM + last-WG cooperative select_compact (kills 40 launches/iter!). */
template <int THREADS, int MT, int NWORDS>
__global__ void __launch_bounds__(THREADS)
q4_tp2_router257_select_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    float          *__restrict__ y_out,
    float          *__restrict__ wts,
    int            *__restrict__ members,
    uint32_t       *__restrict__ work_items,
    int            *__restrict__ work_meta,
    unsigned int   *__restrict__ done_flag,
    uint32_t M, uint32_t E, uint32_t top_k, int chunk,
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int NW = THREADS / 32;
    constexpr int K_STEP = 2048 / NW;
    constexpr int N_IT = K_STEP / 16;
    uint32_t M_act = M;
    if (d_actual_M != nullptr) { const uint32_t am = *d_actual_M; if (am > 0u && am < M_act) M_act = am; }
    const uint32_t N = E + 1u;
    const uint32_t nt = blockIdx.x;
    const uint32_t row_base = blockIdx.y * (uint32_t)(MT * 16);
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t col = nt * 16u + lane16;
    const bool valid_n = (col < N);
    const uint32_t k_start = wave * (uint32_t)K_STEP + khalf * 8u;
    const uint16_t *wp = w_f16 + (size_t)(valid_n ? col : 0u) * 2048u + k_start;

    bool valid_m[MT];
    const uint16_t *xp[MT];
    r257_f32x8 acc[MT];
    r257_f16x8 av0[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const uint32_t row = row_base + (uint32_t)(mt * 16) + lane16;
        valid_m[mt] = (row < M_act);
        xp[mt] = x_bf16 + (size_t)(valid_m[mt] ? row : 0u) * 2048u + k_start;
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        av0[mt] = valid_m[mt] ? r257_load_bf16x8_as_f16x8(xp[mt]) : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    r257_f16x8 bv0 = valid_n
        ? *reinterpret_cast<const r257_f16x8 *>(wp)
        : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < N_IT; ++s) {
        r257_f16x8 bvn{};
        if (s + 1 < N_IT && valid_n) {
            bvn = *reinterpret_cast<const r257_f16x8 *>(wp + (s + 1) * 16);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            r257_f16x8 avn{};
            if (s + 1 < N_IT && valid_m[mt]) avn = r257_load_bf16x8_as_f16x8(xp[mt] + (s + 1) * 16);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0[mt], bv0, acc[mt]);
            av0[mt] = avn;
        }
        bv0 = bvn;
    }

    __shared__ union {
        float s_red[NW][16][16];
        RouterCompactSm<NWORDS> rc;
    } sm;
    const uint32_t r0 = khalf * 8u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.s_red[wave][r0 + (uint32_t)e][lane16] = acc[mt][e];
        __syncthreads();
        if constexpr (NW >= 16) {
            if (wave < 16u && valid_n) {
                const uint32_t lr = wave;
                const uint32_t gr = row_base + (uint32_t)(mt * 16) + lr;
                if (gr < M_act) {
                    const int w0 = (int)khalf * (NW / 2);
                    float v = sm.s_red[w0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW / 2; ++w) v += sm.s_red[w0 + w][lr][lane16];
                    v += __shfl_xor(v, 16, 32);
                    if (khalf == 0u) y_out[(size_t)gr * N + col] = v;
                }
            }
        } else {
            if (wave < 8u && valid_n) {
                const uint32_t lr = wave * 2u + khalf;
                const uint32_t gr = row_base + (uint32_t)(mt * 16) + lr;
                if (gr < M_act) {
                    float v = sm.s_red[0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW; ++w) v += sm.s_red[w][lr][lane16];
                    y_out[(size_t)gr * N + col] = v;
                }
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0u) {
        const uint32_t tot = gridDim.x * gridDim.y;
        const uint32_t prev = __scoped_atomic_fetch_add(done_flag, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        s_is_last = (prev == tot - 1u) ? 1 : 0;
        if (s_is_last) __scoped_atomic_store_n(done_flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (s_is_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        router_select_group_compact<THREADS, NWORDS, 1>(
            sm.rc, y_out, wts, members, work_items, work_meta, (int)M_act, (int)E, (int)top_k, 1, chunk);
    }
#else
    (void)x_bf16; (void)w_f16; (void)y_out; (void)wts; (void)members;
    (void)work_items; (void)work_meta; (void)done_flag; (void)M; (void)E; (void)top_k; (void)chunk; (void)d_actual_M;
    __builtin_trap();
#endif
}

} /* namespace q4_tp2_moe */

#endif /* Q4_TP2_MOE_ROUTER_HPP */
