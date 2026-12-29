/*
 * q4_hip_dense.hpp — Vectorized split-K GEMV (M=1 or N<16) and zero-LDS
 * RDNA4 (gfx1201) FP16/BF16 WMMA GEMM (M>=2) for BF16, F16, and INT8_W32 projections.
 */
#ifndef Q4_HIP_DENSE_HPP
#define Q4_HIP_DENSE_HPP

#include "q4_hip_common.hpp"
#include "q4_hip_dense_lds.hpp"
#include <type_traits>

typedef __bf16   q4_bf16x8      __attribute__((ext_vector_type(8)));
typedef _Float16 q4_dense_f16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 q4_dense_f16x8 __attribute__((ext_vector_type(8)));
typedef float    q4_f32x8       __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ q4_dense_f16x8 q4_load_bf16x8_as_f16x8(const uint16_t *p) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(p);
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto pk = [](uint32_t w) -> uint32_t {
        const float f0 = __builtin_bit_cast(float, w << 16u);
        const float f1 = __builtin_bit_cast(float, w & 0xFFFF0000u);
        return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(f0, f1));
    };
    const uint4 out = { pk(raw.x), pk(raw.y), pk(raw.z), pk(raw.w) };
    return __builtin_bit_cast(q4_dense_f16x8, out);
#else
    q4_dense_f16x8 v;
    v[0] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu)); v[1] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.x >> 16u));
    v[2] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu)); v[3] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.y >> 16u));
    v[4] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.z & 0xFFFFu)); v[5] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.z >> 16u));
    v[6] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.w & 0xFFFFu)); v[7] = (_Float16)q4_bf16_to_f32((uint16_t)(raw.w >> 16u));
    return v;
#endif
}

/* Bit-exact 14-op packed INT8x8 -> FP16x8 dequant via IEEE-754 FP16 magic bias (0x6400 | (b^0x80)) - 1152. */
static __device__ __forceinline__ q4_dense_f16x8 q4_dequant_i8x8_to_f16x8(uint64_t raw, _Float16 sc) {
    const uint32_t u_lo = (uint32_t)(raw & 0xFFFFFFFFu) ^ 0x80808080u;
    const uint32_t u_hi = (uint32_t)(raw >> 32u) ^ 0x80808080u;
    const q4_dense_f16x2 bias = {(_Float16)-1152.0f, (_Float16)-1152.0f};
    const q4_dense_f16x2 sc2  = {sc, sc};
    const q4_dense_f16x2 h01 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04010400u)) + bias) * sc2;
    const q4_dense_f16x2 h23 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04030402u)) + bias) * sc2;
    const q4_dense_f16x2 h45 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04010400u)) + bias) * sc2;
    const q4_dense_f16x2 h67 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04030402u)) + bias) * sc2;
    uint4 pack;
    pack.x = __builtin_bit_cast(uint32_t, h01);
    pack.y = __builtin_bit_cast(uint32_t, h23);
    pack.z = __builtin_bit_cast(uint32_t, h45);
    pack.w = __builtin_bit_cast(uint32_t, h67);
    return __builtin_bit_cast(q4_dense_f16x8, pack);
}

/* Bit-exact 14-op packed INT4x8 -> FP16x8 dequant (low nibbles = q0..q3+8, high nibbles = q4..q7+8). */
static __device__ __forceinline__ q4_dense_f16x8 q4_dequant_i4x8_to_f16x8(uint32_t raw, _Float16 sc) {
    const uint32_t u_lo = raw & 0x0F0F0F0Fu;
    const uint32_t u_hi = (raw >> 4u) & 0x0F0F0F0Fu;
    const q4_dense_f16x2 bias = {(_Float16)-1032.0f, (_Float16)-1032.0f};
    const q4_dense_f16x2 sc2  = {sc, sc};
    const q4_dense_f16x2 h01 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04010400u)) + bias) * sc2;
    const q4_dense_f16x2 h23 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04030402u)) + bias) * sc2;
    const q4_dense_f16x2 h45 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04010400u)) + bias) * sc2;
    const q4_dense_f16x2 h67 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04030402u)) + bias) * sc2;
    uint4 pack;
    pack.x = __builtin_bit_cast(uint32_t, h01);
    pack.y = __builtin_bit_cast(uint32_t, h23);
    pack.z = __builtin_bit_cast(uint32_t, h45);
    pack.w = __builtin_bit_cast(uint32_t, h67);
    return __builtin_bit_cast(q4_dense_f16x8, pack);
}

/* ---- Vectorized Multi-Row Split-K INT8_W32 GEMV (M=1 or N<16) ---- */
template <int RM, int SPLIT_K, int OUT_F32>
__global__ void __launch_bounds__(256) q4_dense_int8_mr_kernel(
    const uint16_t *__restrict__ x_bf16,
    const int8_t   *__restrict__ w_i8,
    const uint16_t *__restrict__ scales_f16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N,
    uint32_t        m_offset
) {
    constexpr int COLS_PER_BLK = 8 / SPLIT_K;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int c_local = wave / SPLIT_K;
    const int k_part  = wave % SPLIT_K;
    const uint32_t col = blockIdx.x * (uint32_t)COLS_PER_BLK + (uint32_t)c_local;
    if (col >= N) return;

    const uint32_t m_active = (M > m_offset)
        ? ((M - m_offset < (uint32_t)RM) ? (M - m_offset) : (uint32_t)RM) : 0u;
    if (m_active == 0u) return;

    const uint32_t ng = K >> 5u;
    const int8_t   *wr = w_i8 + (size_t)col * K;
    const uint16_t *sr = scales_f16 + (size_t)col * ng;

    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;

    const uint32_t grp_in_w = (uint32_t)(lane >> 3);
    const uint32_t off_in_g = (uint32_t)((lane & 7) << 2);
    const uint32_t g_step = (uint32_t)SPLIT_K * 4u;

    for (uint32_t g0 = (uint32_t)k_part * 4u; g0 < ng; g0 += g_step) {
        const uint32_t g = g0 + grp_in_w;
        if (g < ng) {
            const uint32_t k = (g << 5u) + off_in_g;
            const float sc = q4_f16_to_f32(__builtin_nontemporal_load(sr + g));
            const uint32_t pw = __builtin_nontemporal_load(reinterpret_cast<const uint32_t *>(wr + k));
            const float w0 = (float)(int8_t)(pw & 0xFFu) * sc;
            const float w1 = (float)(int8_t)((pw >> 8u) & 0xFFu) * sc;
            const float w2 = (float)(int8_t)((pw >> 16u) & 0xFFu) * sc;
            const float w3 = (float)(int8_t)((pw >> 24u) & 0xFFu) * sc;
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if ((uint32_t)r < m_active) {
                    const uint64_t px = *reinterpret_cast<const uint64_t *>(
                        x_bf16 + (size_t)(m_offset + (uint32_t)r) * K + k
                    );
                    float a = acc[r];
                    a = fmaf(q4_bf16_to_f32((uint16_t)(px & 0xFFFFu)), w0, a);
                    a = fmaf(q4_bf16_to_f32((uint16_t)((px >> 16u) & 0xFFFFu)), w1, a);
                    a = fmaf(q4_bf16_to_f32((uint16_t)((px >> 32u) & 0xFFFFu)), w2, a);
                    a = fmaf(q4_bf16_to_f32((uint16_t)((px >> 48u) & 0xFFFFu)), w3, a);
                    acc[r] = a;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = q4_wave_sum(acc[r]);

    if constexpr (SPLIT_K == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if ((uint32_t)r < m_active) {
                    const size_t idx = (size_t)(m_offset + (uint32_t)r) * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[r];
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc[r]);
                }
            }
        }
    } else {
        __shared__ float s_part[COLS_PER_BLK][SPLIT_K][RM];
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) s_part[c_local][k_part][r] = acc[r];
        }
        __syncthreads();
        if (k_part == 0 && lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if ((uint32_t)r < m_active) {
                    float tot = 0.0f;
#pragma unroll
                    for (int p = 0; p < SPLIT_K; ++p) tot += s_part[c_local][p][r];
                    const size_t idx = (size_t)(m_offset + (uint32_t)r) * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
}

/* ---- Vectorized Multi-Row Split-K BF16 / F16 GEMV (M=1 or N<16) ---- */
template <int IS_F16, int RM, int SPLIT_K, int OUT_F32>
__global__ void __launch_bounds__(256) q4_dense_fp16_mr_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_u16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N,
    uint32_t        m_offset
) {
    constexpr int COLS_PER_BLK = 8 / SPLIT_K;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int c_local = wave / SPLIT_K;
    const int k_part  = wave % SPLIT_K;
    const uint32_t col = blockIdx.x * (uint32_t)COLS_PER_BLK + (uint32_t)c_local;
    if (col >= N) return;

    const uint32_t m_active = (M > m_offset)
        ? ((M - m_offset < (uint32_t)RM) ? (M - m_offset) : (uint32_t)RM) : 0u;
    if (m_active == 0u) return;

    const uint16_t *wr = w_u16 + (size_t)col * K;
    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;

    const uint32_t k_step = (uint32_t)SPLIT_K * 128u;
    for (uint32_t k = (uint32_t)k_part * 128u + (uint32_t)lane * 4u; k < K; k += k_step) {
        const uint64_t pw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(wr + k));
        float w0, w1, w2, w3;
        if constexpr (IS_F16) {
            w0 = q4_f16_to_f32((uint16_t)(pw & 0xFFFFu));
            w1 = q4_f16_to_f32((uint16_t)((pw >> 16u) & 0xFFFFu));
            w2 = q4_f16_to_f32((uint16_t)((pw >> 32u) & 0xFFFFu));
            w3 = q4_f16_to_f32((uint16_t)((pw >> 48u) & 0xFFFFu));
        } else {
            w0 = q4_bf16_to_f32((uint16_t)(pw & 0xFFFFu));
            w1 = q4_bf16_to_f32((uint16_t)((pw >> 16u) & 0xFFFFu));
            w2 = q4_bf16_to_f32((uint16_t)((pw >> 32u) & 0xFFFFu));
            w3 = q4_bf16_to_f32((uint16_t)((pw >> 48u) & 0xFFFFu));
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if ((uint32_t)r < m_active) {
                const uint64_t px = *reinterpret_cast<const uint64_t *>(
                    x_bf16 + (size_t)(m_offset + (uint32_t)r) * K + k
                );
                float a = acc[r];
                a = fmaf(q4_bf16_to_f32((uint16_t)(px & 0xFFFFu)), w0, a);
                a = fmaf(q4_bf16_to_f32((uint16_t)((px >> 16u) & 0xFFFFu)), w1, a);
                a = fmaf(q4_bf16_to_f32((uint16_t)((px >> 32u) & 0xFFFFu)), w2, a);
                a = fmaf(q4_bf16_to_f32((uint16_t)((px >> 48u) & 0xFFFFu)), w3, a);
                acc[r] = a;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = q4_wave_sum(acc[r]);

    if constexpr (SPLIT_K == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if ((uint32_t)r < m_active) {
                    const size_t idx = (size_t)(m_offset + (uint32_t)r) * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[r];
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc[r]);
                }
            }
        }
    } else {
        __shared__ float s_part[COLS_PER_BLK][SPLIT_K][RM];
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) s_part[c_local][k_part][r] = acc[r];
        }
        __syncthreads();
        if (k_part == 0 && lane == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if ((uint32_t)r < m_active) {
                    float tot = 0.0f;
#pragma unroll
                    for (int p = 0; p < SPLIT_K; ++p) tot += s_part[c_local][p][r];
                    const size_t idx = (size_t)(m_offset + (uint32_t)r) * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
}

/* ---- Pass 8 RDNA4 WMMA Small-M Kernel (2 <= M <= 16, zero idle waves, intra-block split-K!) ---- */
template <int PROJ_KIND, int OUT_F32, int NW_N, int NW_K>
__global__ void __launch_bounds__(128) q4_dense_wmma_m16_kernel(
    const uint16_t *__restrict__ x_bf16,
    const void     *__restrict__ w_ptr,
    const uint16_t *__restrict__ scales_f16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wn = wave / NW_K;
    const int wk = wave % NW_K;
    const int lane16 = lane & 15;
    const int khalf  = lane >> 4;

    const uint32_t col = blockIdx.x * (uint32_t)(NW_N * 16) + (uint32_t)(wn * 16 + lane16);
    const bool m_valid = ((uint32_t)lane16 < M);
    const bool n_valid = (col < N);
    const uint32_t ng = K >> 5u;

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = (uint32_t)wk * 16u; k0 < K; k0 += (uint32_t)(NW_K * 16)) {
        if constexpr (PROJ_KIND == Q4_PROJ_BF16) {
            q4_bf16x8 av = {0,0,0,0,0,0,0,0};
            if (m_valid) av = *reinterpret_cast<const q4_bf16x8 *>(x_bf16 + (size_t)lane16 * K + k0 + (uint32_t)(khalf * 8));
            q4_bf16x8 bv = {0,0,0,0,0,0,0,0};
            if (n_valid) {
                const uint16_t *wr = static_cast<const uint16_t *>(w_ptr) + (size_t)col * K;
                bv = *reinterpret_cast<const q4_bf16x8 *>(wr + k0 + (uint32_t)(khalf * 8));
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
        } else {
            q4_dense_f16x8 av = {0,0,0,0,0,0,0,0};
            if (m_valid) av = q4_load_bf16x8_as_f16x8(x_bf16 + (size_t)lane16 * K + k0 + (uint32_t)(khalf * 8));
            q4_dense_f16x8 bv = {0,0,0,0,0,0,0,0};
            if (n_valid) {
                if constexpr (PROJ_KIND == Q4_PROJ_F16) {
                    const uint16_t *wr = static_cast<const uint16_t *>(w_ptr) + (size_t)col * K;
                    bv = *reinterpret_cast<const q4_dense_f16x8 *>(wr + k0 + (uint32_t)(khalf * 8));
                } else {
                    const int8_t *wr = static_cast<const int8_t *>(w_ptr) + (size_t)col * K + k0 + (uint32_t)(khalf * 8);
                    const _Float16 sc = __builtin_bit_cast(_Float16, __builtin_nontemporal_load(scales_f16 + (size_t)col * ng + (k0 >> 5u)));
                    const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(wr));
                    bv = q4_dequant_i8x8_to_f16x8(raw, sc);
                }
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc);
        }
    }

    if constexpr (NW_K == 1) {
        if (n_valid) {
            const uint32_t r0 = (uint32_t)(khalf * 8);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r = r0 + (uint32_t)e;
                if (r < M) {
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[e];
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc[e]);
                }
            }
        }
    } else {
        __shared__ float s_red[NW_N][NW_K][16][16];
        const int r0 = khalf * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wn][wk][r0 + e][lane16] = acc[e];
        __syncthreads();
        if (wk == 0 && n_valid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r = (uint32_t)(r0 + e);
                if (r < M) {
                    float tot = s_red[wn][0][r][lane16];
#pragma unroll
                    for (int k = 1; k < NW_K; ++k) tot += s_red[wn][k][r][lane16];
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)w_ptr; (void)scales_f16; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

/* ---- Zero-LDS RDNA4 (gfx1201) WMMA Dense GEMM (M >= 16, M_TILES=1 -> 32 rows, M_TILES=2 -> 64 rows!) ---- */
template <int PROJ_KIND, int OUT_F32, int M_TILES>
__global__ void __launch_bounds__(128) q4_dense_wmma_kernel(
    const uint16_t *__restrict__ x_bf16,
    const void     *__restrict__ w_ptr,
    const uint16_t *__restrict__ scales_f16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int lane16 = lane & 15;
    const int khalf  = lane >> 4;

    const uint32_t m_blk = (uint32_t)(M_TILES * 32);
    const uint32_t m0 = blockIdx.y * m_blk + (uint32_t)(wm * 16);
    const uint32_t n0 = blockIdx.x * 64u + (uint32_t)(wn * 32);
    const uint32_t ng = K >> 5u;

    q4_f32x8 acc[M_TILES][2];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        if constexpr (PROJ_KIND == Q4_PROJ_BF16) {
            q4_bf16x8 av[M_TILES];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint32_t mr = m0 + (uint32_t)(mt * 32 + lane16);
                av[mt] = (mr < M)
                    ? *reinterpret_cast<const q4_bf16x8 *>(x_bf16 + (size_t)mr * K + k0 + (uint32_t)(khalf * 8))
                    : q4_bf16x8{0,0,0,0,0,0,0,0};
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t col = n0 + (uint32_t)(t * 16 + lane16);
                q4_bf16x8 bv = {0,0,0,0,0,0,0,0};
                if (col < N) {
                    const uint16_t *wr = static_cast<const uint16_t *>(w_ptr) + (size_t)col * K;
                    bv = *reinterpret_cast<const q4_bf16x8 *>(wr + k0 + (uint32_t)(khalf * 8));
                }
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[mt], bv, acc[mt][t]);
                }
            }
        } else {
            q4_dense_f16x8 av[M_TILES];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint32_t mr = m0 + (uint32_t)(mt * 32 + lane16);
                av[mt] = (mr < M)
                    ? q4_load_bf16x8_as_f16x8(x_bf16 + (size_t)mr * K + k0 + (uint32_t)(khalf * 8))
                    : q4_dense_f16x8{0,0,0,0,0,0,0,0};
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t col = n0 + (uint32_t)(t * 16 + lane16);
                q4_dense_f16x8 bv = {0,0,0,0,0,0,0,0};
                if (col < N) {
                    if constexpr (PROJ_KIND == Q4_PROJ_F16) {
                        const uint16_t *wr = static_cast<const uint16_t *>(w_ptr) + (size_t)col * K;
                        bv = *reinterpret_cast<const q4_dense_f16x8 *>(wr + k0 + (uint32_t)(khalf * 8));
                    } else if constexpr (PROJ_KIND == Q4_PROJ_INT8_W32) {
                        const int8_t *wr = static_cast<const int8_t *>(w_ptr) + (size_t)col * K + k0 + (uint32_t)(khalf * 8);
                        const _Float16 sc = __builtin_bit_cast(_Float16, __builtin_nontemporal_load(scales_f16 + (size_t)col * ng + (k0 >> 5u)));
                        const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(wr));
                        bv = q4_dequant_i8x8_to_f16x8(raw, sc);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[mt], bv, acc[mt][t]);
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t out_r0 = m0 + (uint32_t)(mt * 32 + khalf * 8);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t col = n0 + (uint32_t)(t * 16 + lane16);
            if (col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t r = out_r0 + (uint32_t)e;
                    if (r < M) {
                        const size_t idx = (size_t)r * N + col;
                        if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[mt][t][e];
                        else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc[mt][t][e]);
                    }
                }
            }
        }
    }
#else
    (void)x_bf16; (void)w_ptr; (void)scales_f16; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

template <int PROJ_KIND, int OUT_F32>
static inline void q4_launch_dense_proj(
    const uint16_t *x_bf16,
    const Q4DevProj &p,
    void           *y_out,
    uint32_t        M,
    hipStream_t     stream
) {
    if (M >= 2u && M <= 16u && p.N >= 16u && (p.K & 15u) == 0u) {
        if (p.N <= 512u && p.K >= 256u) {
            q4_dense_wmma_m16_kernel<PROJ_KIND, OUT_F32, 1, 4><<<(p.N + 15u) / 16u, 128, 0, stream>>>(
                x_bf16, p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N);
        } else if (p.N <= 2048u && p.K >= 128u) {
            q4_dense_wmma_m16_kernel<PROJ_KIND, OUT_F32, 2, 2><<<(p.N + 31u) / 32u, 128, 0, stream>>>(
                x_bf16, p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N);
        } else {
            q4_dense_wmma_m16_kernel<PROJ_KIND, OUT_F32, 4, 1><<<(p.N + 63u) / 64u, 128, 0, stream>>>(
                x_bf16, p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N);
        }
        return;
    }
    if (M > 16u && p.N >= 16u && (p.K & 15u) == 0u) {
        if constexpr (PROJ_KIND == Q4_PROJ_BF16 || PROJ_KIND == Q4_PROJ_F16) {
            if (M >= 32u && p.N >= 64u && (p.K & 63u) == 0u) {
                dim3 g((p.N + 63u) / 64u, (M + 63u) / 64u);
                q4_dense_bf16_lds_wmma_kernel<(PROJ_KIND == Q4_PROJ_F16) ? 1 : 0, OUT_F32><<<g, 256, 0, stream>>>(
                    x_bf16, (const uint16_t *)p.w, y_out, M, p.K, p.N);
                return;
            }
        }
        if (M >= 32u) {
            dim3 g((p.N + 63u) / 64u, (M + 63u) / 64u);
            q4_dense_wmma_kernel<PROJ_KIND, OUT_F32, 2><<<g, 128, 0, stream>>>(
                x_bf16, p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N);
        } else {
            dim3 g((p.N + 63u) / 64u, (M + 31u) / 32u);
            q4_dense_wmma_kernel<PROJ_KIND, OUT_F32, 1><<<g, 128, 0, stream>>>(
                x_bf16, p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N);
        }
        return;
    }
    const int split_k = (p.N <= 16u && p.K >= 1024u) ? 8
                      : ((p.N <= 512u && p.K >= 2048u) ? 4 : 1);
    const uint32_t cols_per_blk = (uint32_t)(8 / split_k);
    const uint32_t gx = (p.N + cols_per_blk - 1u) / cols_per_blk;

    auto dispatch_rm = [&](auto run_fn) {
        if (M == 1u) run_fn(std::integral_constant<int, 1>{}, 0u);
        else if (M <= 4u) run_fn(std::integral_constant<int, 4>{}, 0u);
        else {
            for (uint32_t mo = 0u; mo < M; mo += 8u) {
                run_fn(std::integral_constant<int, 8>{}, mo);
            }
        }
    };

    dispatch_rm([&](auto rm_tag, uint32_t mo) {
        constexpr int RM = decltype(rm_tag)::value;
        if constexpr (PROJ_KIND == Q4_PROJ_INT8_W32) {
            if (split_k == 8) q4_dense_int8_mr_kernel<RM, 8, OUT_F32><<<gx, 256, 0, stream>>>(x_bf16, (const int8_t *)p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N, mo);
            else if (split_k == 4) q4_dense_int8_mr_kernel<RM, 4, OUT_F32><<<gx, 256, 0, stream>>>(x_bf16, (const int8_t *)p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N, mo);
            else q4_dense_int8_mr_kernel<RM, 1, OUT_F32><<<gx, 256, 0, stream>>>(x_bf16, (const int8_t *)p.w, (const uint16_t *)p.suh, y_out, M, p.K, p.N, mo);
        } else {
            constexpr int IS_F16 = (PROJ_KIND == Q4_PROJ_F16) ? 1 : 0;
            if (split_k == 8) q4_dense_fp16_mr_kernel<IS_F16, RM, 8, OUT_F32><<<gx, 256, 0, stream>>>(x_bf16, (const uint16_t *)p.w, y_out, M, p.K, p.N, mo);
            else if (split_k == 4) q4_dense_fp16_mr_kernel<IS_F16, RM, 4, OUT_F32><<<gx, 256, 0, stream>>>(x_bf16, (const uint16_t *)p.w, y_out, M, p.K, p.N, mo);
            else q4_dense_fp16_mr_kernel<IS_F16, RM, 1, OUT_F32><<<gx, 256, 0, stream>>>(x_bf16, (const uint16_t *)p.w, y_out, M, p.K, p.N, mo);
        }
    });
}

template <int IS_F16>
__global__ void __launch_bounds__(128) q4_dense_wmma_pair_bf16_kernel(
    const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ wa,
    const uint16_t *__restrict__ wb, uint16_t *__restrict__ ya,
    uint16_t *__restrict__ yb, uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * 64u + (uint32_t)wave * 16u;
    if (m0 >= M) return;
    const uint32_t mr = m0 + (uint32_t)lane16;
    q4_f32x8 acc_a[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    q4_f32x8 acc_b[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t koff = k0 + (uint32_t)(khalf * 8);
        if constexpr (IS_F16 == 0) {
            const q4_bf16x8 av = (mr < M) ? *reinterpret_cast<const q4_bf16x8 *>(x_bf16 + (size_t)mr * K + koff) : q4_bf16x8{0,0,0,0,0,0,0,0};
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t col = (uint32_t)(t * 16 + lane16);
                if (col < N) {
                    acc_a[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, *reinterpret_cast<const q4_bf16x8 *>(wa + (size_t)col * K + koff), acc_a[t]);
                    acc_b[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, *reinterpret_cast<const q4_bf16x8 *>(wb + (size_t)col * K + koff), acc_b[t]);
                }
            }
        } else {
            const q4_dense_f16x8 av = (mr < M) ? q4_load_bf16x8_as_f16x8(x_bf16 + (size_t)mr * K + koff) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t col = (uint32_t)(t * 16 + lane16);
                if (col < N) {
                    acc_a[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, *reinterpret_cast<const q4_dense_f16x8 *>(wa + (size_t)col * K + koff), acc_a[t]);
                    acc_b[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, *reinterpret_cast<const q4_dense_f16x8 *>(wb + (size_t)col * K + koff), acc_b[t]);
                }
            }
        }
    }
    const uint32_t out_r0 = m0 + (uint32_t)(khalf * 8);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t col = (uint32_t)(t * 16 + lane16);
        if (col < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r = out_r0 + (uint32_t)e;
                if (r < M) { ya[(size_t)r * N + col] = q4_f32_to_bf16(acc_a[t][e]); yb[(size_t)r * N + col] = q4_f32_to_bf16(acc_b[t][e]); }
            }
        }
    }
#else
    (void)x_bf16; (void)wa; (void)wb; (void)ya; (void)yb; (void)M; (void)K; (void)N;
#endif
}

#endif /* Q4_HIP_DENSE_HPP */
