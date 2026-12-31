/*
 * q4_hip_exl3.hpp — RDNA4 (gfx1201) EXL3 mul1 (K_bits = 4, 5, 6, 8) + BF16/F16/INT8_W32
 * projection kernels:
 *   - Input & output 128-point Walsh-Hadamard rotations (fwht128)
 *   - Zero-LDS wave32 register-shuffle trellis decode (`q4_exl3_load_reg` / `q4_exl3_decode_reg`)
 *   - Multi-row fdot2 decode kernel (M = 1..15)
 *   - Direct register-to-WMMA prefill kernel (M >= 16, 2x M-tile reuse for M >= 32)
 */
#ifndef Q4_HIP_EXL3_HPP
#define Q4_HIP_EXL3_HPP

#include "q4_hip_common.hpp"
#include "q4_hip_dense.hpp"

typedef _Float16 q4_h2    __attribute__((ext_vector_type(2)));
typedef _Float16 q4_f16x8 __attribute__((ext_vector_type(8)));

static constexpr float Q4_HAD_SCALE = 0.08838834764831845f; /* 1 / sqrt(128) */

static __device__ __forceinline__ void q4_fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto bfly = [&](int mask, auto xchg) {
        const float s = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __uint_as_float(xchg(__float_as_uint(v[j])));
            v[j] = __builtin_fmaf(v[j], s, o);
        }
    };
    bfly(1, [](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    bfly(2, [](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    bfly(4, [](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    bfly(8, [](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    bfly(16, [](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
#else
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor(v[j], m, 32);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
#endif
}

/* Input Hadamard rotation: xh[r, k] = fp16(fwht128(x[r, k] * suh[k]) * 1/sqrt(128)) */
__global__ void __launch_bounds__(256) q4_exl3_in_had_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ suh_f16,
    _Float16       *__restrict__ xh_f16,
    uint32_t        rows,
    uint32_t        K
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t blk_k = (blockIdx.x * 8u + (uint32_t)wave) * 128u;
    const uint32_t r = blockIdx.y;
    if (r >= rows || blk_k >= K) return;

    const size_t row_off = (size_t)r * K + blk_k;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t idx = (uint32_t)(lane * 4 + j);
        v[j] = q4_bf16_to_f32(x_bf16[row_off + idx]) * q4_f16_to_f32(suh_f16[blk_k + idx]);
    }
    q4_fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        xh_f16[row_off + (uint32_t)(lane * 4 + j)] = (_Float16)(v[j] * Q4_HAD_SCALE);
    }
}

/* Output Hadamard rotation: y[r, n] = (fwht128(z[r, n]) * 1/sqrt(128)) * svh[n] */
template <int OUT_F32>
__global__ void __launch_bounds__(256) q4_exl3_out_had_kernel(
    const float    *__restrict__ z_f32,
    const uint16_t *__restrict__ svh_f16,
    void           *__restrict__ y_out,
    uint32_t        rows,
    uint32_t        N
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t blk_n = (blockIdx.x * 8u + (uint32_t)wave) * 128u;
    const uint32_t r = blockIdx.y;
    if (r >= rows || blk_n >= N) return;

    const size_t row_off = (size_t)r * N + blk_n;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = z_f32[row_off + (uint32_t)(lane * 4 + j)];
    }
    q4_fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t idx = (uint32_t)(lane * 4 + j);
        float val = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh_f16[blk_n + idx]);
        if constexpr (OUT_F32) static_cast<float *>(y_out)[row_off + idx] = val;
        else static_cast<uint16_t *>(y_out)[row_off + idx] = q4_f32_to_bf16(val);
    }
}

/* ---- Exact EXL3 mul1 trellis decode primitives (gfx1201 wave32, zero-LDS!) ---- */
template <int K_BITS>
__device__ __forceinline__ uint32_t q4_exl3_decode_pair(uint32_t u) {
    const uint32_t w0 = u >> 16u;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - K_BITS, 16);
    const uint32_t s0 = __builtin_amdgcn_sad_u8(w0 * 0x83DCD12Du, 0u, 0x64006400u);
    const uint32_t s  = __builtin_amdgcn_sad_hi_u8(w1 * 0x83DCD12Du, 0u, s0);
    q4_h2 hv = __builtin_bit_cast(q4_h2, s);
    hv = __builtin_elementwise_fma(
        hv,
        __builtin_bit_cast(q4_h2, 0x1eee1eeeu),
        __builtin_bit_cast(q4_h2, 0xc931c931u)
    );
    return __builtin_bit_cast(uint32_t, hv);
}

template <int K_BITS>
struct Q4Exl3LaneWin {
    static constexpr int K2 = 2 * K_BITS;
    static constexpr int TW = 4 * K2; /* uint32 words per [16, 16] tile */
    static constexpr int WPT = (TW + 31) / 32;
    int hi[4], lo[4], sh[4];
    __device__ __forceinline__ explicit Q4Exl3LaneWin(int lane) {
        const int c = lane & 15;
        const int h = lane >> 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p0 = 32 * (c & 7) + 8 * q + 4 * (c >> 3) + 2 * h;
            const int end_bit = (p0 + 1) * K_BITS;
            const int s = (end_bit - 16 + 128 * K2) % (128 * K2);
            const int o = s & 31;
            hi[q] = s >> 5;
            lo[q] = o ? ((hi[q] + 1) % TW) : hi[q];
            sh[q] = (32 - o) & 31;
        }
    }
};

template <int K_BITS>
__device__ __forceinline__ void q4_exl3_load_reg(
    const uint32_t *__restrict__ src, int lane, uint32_t (&reg)[(8 * K_BITS + 31) / 32]
) {
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
#pragma unroll
    for (int i = 0; i < WPT; ++i) {
        int w = lane + i * 32;
        reg[i] = (w < TW) ? __builtin_nontemporal_load(src + w) : 0u;
    }
}

template <int K_BITS>
__device__ __forceinline__ uint32_t q4_exl3_fetch_word(
    const uint32_t (&reg)[(8 * K_BITS + 31) / 32], int idx
) {
    constexpr int WPT = (8 * K_BITS + 31) / 32;
    if constexpr (WPT == 1) {
        return __shfl(reg[0], idx, 32);
    } else {
        uint32_t v0 = __shfl(reg[0], idx & 31, 32);
        uint32_t v1 = __shfl(reg[1], idx & 31, 32);
        return (idx < 32) ? v0 : v1;
    }
}

template <int K_BITS>
__device__ __forceinline__ void q4_exl3_decode_reg(
    const uint32_t (&reg)[(8 * K_BITS + 31) / 32],
    const Q4Exl3LaneWin<K_BITS> &w,
    uint32_t (&own)[4]
) {
    if constexpr (K_BITS == 4) {
        const uint32_t w0 = __shfl(reg[0], w.hi[0], 32);
        const uint32_t w1 = __shfl(reg[0], w.hi[1], 32);
        const uint32_t w2 = __shfl(reg[0], w.hi[2], 32);
        const uint32_t w3 = __shfl(reg[0], w.hi[3], 32);
        const uint32_t w4 = __shfl(reg[0], w.lo[3], 32);
        const int sh = w.sh[0];
        own[0] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w0, w1, sh));
        own[1] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w1, w2, sh));
        own[2] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w2, w3, sh));
        own[3] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w3, w4, sh));
        return;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t hi = q4_exl3_fetch_word<K_BITS>(reg, w.hi[q]);
        uint32_t lo = q4_exl3_fetch_word<K_BITS>(reg, w.lo[q]);
        uint32_t u = __builtin_amdgcn_alignbit(hi, lo, w.sh[q]);
        own[q] = q4_exl3_decode_pair<K_BITS>(u);
    }
}

template <int K_BITS>
__device__ __forceinline__ void q4_exl3_load_lds(
    const uint32_t *__restrict__ src, int lane, uint32_t *__restrict__ s_tw
) {
    constexpr int TW = 8 * K_BITS;
    s_tw[lane] = __builtin_nontemporal_load(src + lane);
    if (lane + 32 < TW) s_tw[lane + 32] = __builtin_nontemporal_load(src + lane + 32);
    __builtin_amdgcn_wave_barrier();
}

template <int K_BITS>
__device__ __forceinline__ void q4_exl3_decode_lds(
    const uint32_t *__restrict__ s_tw,
    const Q4Exl3LaneWin<K_BITS> &w,
    uint32_t (&own)[4]
) {
    if constexpr (K_BITS == 4) {
        const uint32_t w0 = s_tw[w.hi[0]];
        const uint32_t w1 = s_tw[w.hi[1]];
        const uint32_t w2 = s_tw[w.hi[2]];
        const uint32_t w3 = s_tw[w.hi[3]];
        const uint32_t w4 = s_tw[w.lo[3]];
        const int sh = w.sh[0];
        own[0] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w0, w1, sh));
        own[1] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w1, w2, sh));
        own[2] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w2, w3, sh));
        own[3] = q4_exl3_decode_pair<4>(__builtin_amdgcn_alignbit(w3, w4, sh));
        return;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t u = __builtin_amdgcn_alignbit(s_tw[w.hi[q]], s_tw[w.lo[q]], w.sh[q]);
        own[q] = q4_exl3_decode_pair<K_BITS>(u);
    }
}

static __device__ __forceinline__ float q4_fdot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(q4_h2, a),
                                  __builtin_bit_cast(q4_h2, b), c, false);
}

static __device__ __forceinline__ float q4_halfwave_partner(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    uint32_t p = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
    return __builtin_bit_cast(float, p);
}

/*
 * Fast Zero-LDS multi-row EXL3 decode kernel (1 <= M <= 8, fused output fwht128!).
 */
template <int K_BITS, int RM, int WAVES, int OUT_F32>
__global__ void __launch_bounds__(WAVES * 32) q4_exl3_decode_strip_kernel(
    const _Float16 *__restrict__ xh,
    const uint32_t *__restrict__ trellis,
    const uint16_t *__restrict__ svh_f16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N,
    uint32_t        m_offset
) {
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t strip = blockIdx.x;
    const uint32_t nt0 = strip * 8u;
    const uint32_t n_tiles = N >> 4u;
    const uint32_t k_tiles = K >> 4u;
    if (nt0 >= n_tiles) return;

    const uint32_t m_active = (M > m_offset)
        ? ((M - m_offset < (uint32_t)RM) ? (M - m_offset) : (uint32_t)RM) : 0u;
    if (m_active == 0u) return;

    __shared__ float s_red[WAVES][RM][128];

    const Q4Exl3LaneWin<K_BITS> win(lane);
    float acc[RM][8];
#pragma unroll
    for (int r = 0; r < RM; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[r][t] = 0.0f;

    const size_t k_stride_u32 = (size_t)n_tiles * TW;
    for (uint32_t kt = (uint32_t)wave; kt < k_tiles; kt += (uint32_t)WAVES) {
        uint4 xv[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if ((uint32_t)r < m_active) {
                xv[r] = *reinterpret_cast<const uint4 *>(
                    xh + (size_t)(m_offset + (uint32_t)r) * K + (size_t)kt * 16u + (size_t)khalf * 8u
                );
            }
        }
        const uint32_t *kt_base = trellis + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
        uint32_t cur[WPT], nxt[WPT];
        q4_exl3_load_reg<K_BITS>(kt_base, lane, cur);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t + 1 < 8) q4_exl3_load_reg<K_BITS>(kt_base + (size_t)(t + 1) * TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<K_BITS>(cur, win, own);
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                if ((uint32_t)r < m_active) {
                    float a = q4_fdot2(own[0], xv[r].x, acc[r][t]);
                    a = q4_fdot2(own[1], xv[r].y, a);
                    a = q4_fdot2(own[2], xv[r].z, a);
                    acc[r][t] = q4_fdot2(own[3], xv[r].w, a);
                }
            }
            if (t + 1 < 8) {
#pragma unroll
                for (int i = 0; i < WPT; ++i) cur[i] = nxt[i];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RM; ++r) {
        if ((uint32_t)r < m_active) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float sum = acc[r][t] + q4_halfwave_partner(acc[r][t]);
                if (khalf == 0) s_red[wave][r][t * 16 + col16] = sum;
            }
        }
    }
    __syncthreads();

    const uint32_t n0 = strip * 128u;
    for (uint32_t r = (uint32_t)wave; r < m_active; r += (uint32_t)WAVES) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = lane * 4 + j;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < WAVES; ++w) tot += s_red[w][r][c];
            v[j] = tot;
        }
        q4_fwht128(v, lane);
        const size_t out_row = (size_t)(m_offset + r) * N + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            float val = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh_f16[n0 + idx]);
            if constexpr (OUT_F32) static_cast<float *>(y_out)[out_row + idx] = val;
            else static_cast<uint16_t *>(y_out)[out_row + idx] = q4_f32_to_bf16(val);
        }
    }
}

/*
 * Pass 8 RDNA4 gfx1201 Zero-LDS Register-Shuffle WMMA EXL3 Prefill Kernel!
 *   - M_TILES = 1: [32, 128] tile (16 <= M < 32)
 *   - M_TILES = 2: [64, 128] tile (M >= 32 -> 2x M-reuse cuts trellis loads & ALU in HALF!)
 *   - Zero s_tw LDS + 2-deep register prefetch across N-tiles!
 */
template <int K_BITS, int OUT_F32, int M_TILES>
__global__ void __launch_bounds__(128) q4_exl3_wmma_prefill_kernel(
    const _Float16 *__restrict__ xh,
    const uint32_t *__restrict__ trellis,
    const uint16_t *__restrict__ svh_f16,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;

    const uint32_t strip = blockIdx.x;
    const uint32_t block_m0 = blockIdx.y * (uint32_t)(M_TILES * 32);
    const uint32_t m0 = block_m0 + (uint32_t)(wm * 16);
    const uint32_t nt0 = strip * 8u + (uint32_t)(wn * 4);
    const uint32_t n_tiles = N >> 4u;
    const uint32_t k_tiles = K >> 4u;
    if (strip * 8u >= n_tiles) return;

    __shared__ float s_out[32][128];

    const Q4Exl3LaneWin<K_BITS> win(lane);
    q4_f32x8 acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[mt][t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        q4_f16x8 av[M_TILES];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t m_row = m0 + (uint32_t)(mt * 32 + lane16);
            av[mt] = (m_row < M)
                ? *reinterpret_cast<const q4_f16x8 *>(xh + (size_t)m_row * K + (size_t)kt * 16u + (size_t)khalf * 8u)
                : q4_f16x8{0,0,0,0,0,0,0,0};
        }
        const uint32_t *kt_base = trellis + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
        uint32_t cur[WPT], nxt[WPT];
        q4_exl3_load_reg<K_BITS>(kt_base, lane, cur);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t + 1 < 4) q4_exl3_load_reg<K_BITS>(kt_base + (size_t)(t + 1) * TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<K_BITS>(cur, win, own);
            const q4_f16x8 bv = __builtin_bit_cast(q4_f16x8, own);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[mt], bv, acc[mt][t]);
            }
            if (t + 1 < 4) {
#pragma unroll
                for (int i = 0; i < WPT; ++i) cur[i] = nxt[i];
            }
        }
    }

    const int row_base = wm * 16 + khalf * 8;
    const int col_base = wn * 64 + lane16;
    const uint32_t n0 = strip * 128u;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_out[row_base + e][col_base + t * 16] = acc[mt][t][e];
        }
        __syncthreads();
        const uint32_t sub_m0 = block_m0 + (uint32_t)(mt * 32);
        for (uint32_t lr = (uint32_t)wave; lr < 32u; lr += 4u) {
            uint32_t gr = sub_m0 + lr;
            if (gr >= M) break;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = s_out[lr][lane * 4 + j];
            q4_fwht128(v, lane);
            const size_t out_row = (size_t)gr * N + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = (uint32_t)(lane * 4 + j);
                float val = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh_f16[n0 + idx]);
                if constexpr (OUT_F32) static_cast<float *>(y_out)[out_row + idx] = val;
                else static_cast<uint16_t *>(y_out)[out_row + idx] = q4_f32_to_bf16(val);
            }
        }
    }
#else
    (void)xh; (void)trellis; (void)svh_f16; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

/* ---- Unified Host Dispatch ---- */
template <int RM, int WAVES, int OUT_F32>
static inline void q4_launch_exl3_strip(
    uint32_t k_bits, dim3 strips, const _Float16 *xh, const Q4DevProj &p,
    void *y_out, uint32_t M, uint32_t mo, hipStream_t stream
) {
    constexpr int TPB = WAVES * 32;
    if (k_bits == 4u) q4_exl3_decode_strip_kernel<4, RM, WAVES, OUT_F32><<<strips, TPB, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N, mo);
    else if (k_bits == 5u) q4_exl3_decode_strip_kernel<5, RM, WAVES, OUT_F32><<<strips, TPB, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N, mo);
    else if (k_bits == 6u) q4_exl3_decode_strip_kernel<6, RM, WAVES, OUT_F32><<<strips, TPB, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N, mo);
    else q4_exl3_decode_strip_kernel<8, RM, WAVES, OUT_F32><<<strips, TPB, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N, mo);
}

template <int OUT_F32>
static inline void q4_launch_exl3_bits(
    uint32_t k_bits, const _Float16 *xh, const Q4DevProj &p, void *y_out,
    uint32_t M, hipStream_t stream
) {
    dim3 strips((p.N + 127u) / 128u, 1u);
    if (M >= 32u) {
        dim3 grid((p.N + 127u) / 128u, (M + 63u) / 64u);
        if (k_bits == 4u) q4_exl3_wmma_prefill_kernel<4, OUT_F32, 2><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        else if (k_bits == 5u) q4_exl3_wmma_prefill_kernel<5, OUT_F32, 2><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        else if (k_bits == 6u) q4_exl3_wmma_prefill_kernel<6, OUT_F32, 2><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        else q4_exl3_wmma_prefill_kernel<8, OUT_F32, 2><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        return;
    }
    if (M >= 16u) {
        dim3 grid((p.N + 127u) / 128u, (M + 31u) / 32u);
        if (k_bits == 4u) q4_exl3_wmma_prefill_kernel<4, OUT_F32, 1><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        else if (k_bits == 5u) q4_exl3_wmma_prefill_kernel<5, OUT_F32, 1><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        else if (k_bits == 6u) q4_exl3_wmma_prefill_kernel<6, OUT_F32, 1><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        else q4_exl3_wmma_prefill_kernel<8, OUT_F32, 1><<<grid, 128, 0, stream>>>(xh, (const uint32_t *)p.w, (const uint16_t *)p.svh, y_out, M, p.K, p.N);
        return;
    }
    const bool use_8w = (p.N <= 4096u && p.K >= 256u);
    if (M == 1u) {
        if (use_8w) q4_launch_exl3_strip<1, 8, OUT_F32>(k_bits, strips, xh, p, y_out, M, 0u, stream);
        else q4_launch_exl3_strip<1, 4, OUT_F32>(k_bits, strips, xh, p, y_out, M, 0u, stream);
    } else if (M <= 4u) {
        if (use_8w) q4_launch_exl3_strip<4, 8, OUT_F32>(k_bits, strips, xh, p, y_out, M, 0u, stream);
        else q4_launch_exl3_strip<4, 4, OUT_F32>(k_bits, strips, xh, p, y_out, M, 0u, stream);
    } else {
        for (uint32_t mo = 0u; mo < M; mo += 8u) {
            q4_launch_exl3_strip<8, 4, OUT_F32>(k_bits, strips, xh, p, y_out, M, mo, stream);
        }
    }
}

#include "q4_hip_tiled_i8.hpp"

template <int OUT_F32>
static inline void q4_project(
    const uint16_t *x_bf16,
    const Q4DevProj &p,
    void           *y_out,
    _Float16       *xh_scratch,
    uint32_t        M,
    hipStream_t     stream,
    int             pre_quant = 0
) {
    if (p.kind == Q4_PROJ_INT8_W32_TILED || p.kind == Q4_PROJ_INT4_W32_TILED
        || p.kind == Q4_PROJ_AFFINE4_W32_TILED || p.kind == Q4_PROJ_INT8_W128_TILED) {
        const Q4DevProj *pp = &p;
        void *yo = y_out;
        q4_project_tiled_i8_multi<OUT_F32>(x_bf16, &pp, &yo, 1u, M, stream, xh_scratch, pre_quant);
        return;
    }
    if (p.kind == Q4_PROJ_EXL3) {
        dim3 hgrid((p.K + 1023u) / 1024u, M);
        q4_exl3_in_had_kernel<<<hgrid, 256, 0, stream>>>(
            x_bf16, (const uint16_t *)p.suh, xh_scratch, M, p.K
        );
        q4_launch_exl3_bits<OUT_F32>(p.k_bits, xh_scratch, p, y_out, M, stream);
        return;
    }
    if (p.kind == Q4_PROJ_BF16) {
        q4_launch_dense_proj<Q4_PROJ_BF16, OUT_F32>(x_bf16, p, y_out, M, stream);
    } else if (p.kind == Q4_PROJ_F16) {
        q4_launch_dense_proj<Q4_PROJ_F16, OUT_F32>(x_bf16, p, y_out, M, stream);
    } else if (p.kind == Q4_PROJ_INT8_W32) {
        q4_launch_dense_proj<Q4_PROJ_INT8_W32, OUT_F32>(x_bf16, p, y_out, M, stream);
    }
}

#endif /* Q4_HIP_EXL3_HPP */
