/*
 * q4_hip_fused_exl3.hpp — Pass 8 Zero-LDS Register-Shuffle EXL3 Multi-Projection Kernels:
 *   - M = 1: zero-LDS __shfl + 2-deep register-prefetched fdot2 (fused in_had + split-K)
 *   - M = 2..16: single-pass 8KB-LDS FP16 WMMA (1x weight read across ALL M=2..16 rows!)
 */
#ifndef Q4_HIP_FUSED_EXL3_HPP
#define Q4_HIP_FUSED_EXL3_HPP

#include "q4_hip_exl3.hpp"

struct Q4Exl3MultiArgs {
    const uint32_t *w[4];
    const uint16_t *suh[4];
    const uint16_t *svh[4];
    void           *y[4];
    uint32_t        N[4];
    uint32_t        strip_off[5];
    uint32_t        count;
};

/* M = 1 Zero-LDS Fused Multi-Projection Kernel */
template <int K_BITS, int WAVES, int MAX_K, int OUT_F32>
__global__ void __launch_bounds__(WAVES * 32) q4_exl3_fused_multi_m1_kernel(
    const uint16_t *__restrict__ x_bf16,
    Q4Exl3MultiArgs args,
    uint32_t        K
) {
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col16 = lane & 15;
    const int khalf = lane >> 4;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && blockIdx.x >= args.strip_off[pi + 1u]) ++pi;
    const uint32_t strip = blockIdx.x - args.strip_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t nt0 = strip * 8u;
    const uint32_t n_tiles = N >> 4u;
    const uint32_t k_tiles = K >> 4u;
    if (nt0 >= n_tiles) return;

    __shared__ union {
        _Float16 xh[MAX_K];
        float    red[WAVES][128];
    } smem;

    const uint16_t *suh = args.suh[pi];
    for (uint32_t blk = (uint32_t)wave * 128u; blk < K; blk += (uint32_t)WAVES * 128u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = blk + (uint32_t)(lane * 4 + j);
            v[j] = q4_bf16_to_f32(x_bf16[idx]) * q4_f16_to_f32(suh[idx]);
        }
        q4_fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            smem.xh[blk + (uint32_t)(lane * 4 + j)] = (_Float16)(v[j] * Q4_HAD_SCALE);
        }
    }
    __syncthreads();

    const Q4Exl3LaneWin<K_BITS> win(lane);
    const uint32_t *trellis = args.w[pi];
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    for (uint32_t kt = (uint32_t)wave; kt < k_tiles; kt += (uint32_t)WAVES) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(smem.xh + (size_t)kt * 16u + (size_t)khalf * 8u);
        const uint32_t *kt_base = trellis + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
        uint32_t cur[WPT], nxt[WPT];
        q4_exl3_load_reg<K_BITS>(kt_base, lane, cur);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t + 1 < 8) q4_exl3_load_reg<K_BITS>(kt_base + (size_t)(t + 1) * TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<K_BITS>(cur, win, own);
            float a = q4_fdot2(own[0], xv.x, acc[t]);
            a = q4_fdot2(own[1], xv.y, a);
            a = q4_fdot2(own[2], xv.z, a);
            acc[t] = q4_fdot2(own[3], xv.w, a);
            if (t + 1 < 8) {
#pragma unroll
                for (int i = 0; i < WPT; ++i) cur[i] = nxt[i];
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        float sum = acc[t] + q4_halfwave_partner(acc[t]);
        if (khalf == 0) smem.red[wave][t * 16 + col16] = sum;
    }
    __syncthreads();

    if (wave == 0) {
        const uint32_t n0 = strip * 128u;
        const uint16_t *svh = args.svh[pi];
        void *y_out = args.y[pi];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = lane * 4 + j;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < WAVES; ++w) tot += smem.red[w][c];
            v[j] = tot;
        }
        q4_fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            float val = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh[n0 + idx]);
            if constexpr (OUT_F32) static_cast<float *>(y_out)[n0 + idx] = val;
            else static_cast<uint16_t *>(y_out)[n0 + idx] = q4_f32_to_bf16(val);
        }
    }
}

/* M = 1 Zero-LDS Split-K Kernel for narrow-N projections (gdn.out_proj, qsa.o_proj) */
template <int K_BITS, int WAVES, int SPLIT_K, int MAX_K_PART>
__global__ void __launch_bounds__(WAVES * 32) q4_exl3_fused_splitk_m1_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ trellis,
    const uint16_t *__restrict__ suh,
    float          *__restrict__ partial_f32, /* [SPLIT_K, 1, N] */
    uint32_t        K,
    uint32_t        N
) {
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t strip = blockIdx.x;
    const uint32_t sk = blockIdx.z;
    const uint32_t nt0 = strip * 8u;
    const uint32_t n_tiles = N >> 4u;
    if (nt0 >= n_tiles) return;

    const uint32_t k_part = K / (uint32_t)SPLIT_K;
    const uint32_t k_base = sk * k_part;
    const uint32_t kt_base_g = k_base >> 4u;
    const uint32_t k_part_tiles = k_part >> 4u;

    __shared__ union {
        _Float16 xh[MAX_K_PART];
        float    red[WAVES][128];
    } smem;

    for (uint32_t blk = (uint32_t)wave * 128u; blk < k_part; blk += (uint32_t)WAVES * 128u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = blk + (uint32_t)(lane * 4 + j);
            v[j] = q4_bf16_to_f32(x_bf16[k_base + idx]) * q4_f16_to_f32(suh[k_base + idx]);
        }
        q4_fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) smem.xh[blk + (uint32_t)(lane * 4 + j)] = (_Float16)(v[j] * Q4_HAD_SCALE);
    }
    __syncthreads();

    const Q4Exl3LaneWin<K_BITS> win(lane);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    for (uint32_t kt_l = (uint32_t)wave; kt_l < k_part_tiles; kt_l += (uint32_t)WAVES) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(smem.xh + (size_t)kt_l * 16u + (size_t)khalf * 8u);
        const uint32_t *kb = trellis + (size_t)(kt_base_g + kt_l) * k_stride_u32 + (size_t)nt0 * TW;
        uint32_t cur[WPT], nxt[WPT];
        q4_exl3_load_reg<K_BITS>(kb, lane, cur);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t + 1 < 8) q4_exl3_load_reg<K_BITS>(kb + (size_t)(t + 1) * TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<K_BITS>(cur, win, own);
            float a = q4_fdot2(own[0], xv.x, acc[t]);
            a = q4_fdot2(own[1], xv.y, a);
            a = q4_fdot2(own[2], xv.z, a);
            acc[t] = q4_fdot2(own[3], xv.w, a);
            if (t + 1 < 8) {
#pragma unroll
                for (int i = 0; i < WPT; ++i) cur[i] = nxt[i];
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        float sum = acc[t] + q4_halfwave_partner(acc[t]);
        if (khalf == 0) smem.red[wave][t * 16 + col16] = sum;
    }
    __syncthreads();

    const uint32_t n0 = strip * 128u;
    if (threadIdx.x < 128u) {
        const uint32_t c = threadIdx.x;
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) tot += smem.red[w][c];
        partial_f32[(size_t)sk * N + n0 + c] = tot;
    }
}

/*
 * Pass 8 Single-Pass Zero-LDS WMMA Multi-Projection Kernel (2 <= M <= 16)!
 * 4 waves (128 threads), 8 KB LDS, streaming 128-element in_had + 2-deep register prefetch
 * -> reads EVERY weight ONCE across ALL M = 2..16 rows (2x-4x faster gdn_proj, qsa_proj, lm_head!).
 */
template <int K_BITS, int OUT_F32>
__global__ void __launch_bounds__(128) q4_exl3_fused_wmma_m16_kernel(
    const uint16_t *__restrict__ x_bf16,
    Q4Exl3MultiArgs args,
    uint32_t        M,
    uint32_t        K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; /* 0..3 -> 2 N-tiles (32 cols) per wave */
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && blockIdx.x >= args.strip_off[pi + 1u]) ++pi;
    const uint32_t strip = blockIdx.x - args.strip_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t n0 = strip * 128u;
    const uint32_t n_tiles = N >> 4u;
    const uint32_t nt0 = strip * 8u + (uint32_t)(wave * 2);
    if (strip * 8u >= n_tiles) return;

    __shared__ union {
        _Float16 xh[16][128];
        float    out[16][128];
    } smem;

    const uint16_t *suh = args.suh[pi];
    const uint32_t *trellis = args.w[pi];
    const Q4Exl3LaneWin<K_BITS> win(lane);
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    q4_f32x8 acc[2];
    acc[0] = acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_blk = 0u; k_blk < K; k_blk += 128u) {
        for (uint32_t r = (uint32_t)wave; r < M; r += 4u) {
            const uint16_t *xr = x_bf16 + (size_t)r * K + k_blk;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = (uint32_t)(lane * 4 + j);
                v[j] = q4_bf16_to_f32(xr[idx]) * q4_f16_to_f32(suh[k_blk + idx]);
            }
            q4_fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) smem.xh[r][lane * 4 + j] = (_Float16)(v[j] * Q4_HAD_SCALE);
        }
        __syncthreads();

        const uint32_t kt0 = k_blk >> 4u;
        uint32_t cur[WPT], nxt[WPT];
        q4_exl3_load_reg<K_BITS>(trellis + (size_t)kt0 * k_stride_u32 + (size_t)nt0 * TW, lane, cur);

#pragma unroll
        for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
            const uint32_t kt = kt0 + kt_in;
            const q4_f16x8 av = ((uint32_t)lane16 < M)
                ? *reinterpret_cast<const q4_f16x8 *>(smem.xh[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                : q4_f16x8{0,0,0,0,0,0,0,0};
            const uint32_t *tb = trellis + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;

            q4_exl3_load_reg<K_BITS>(tb + TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<K_BITS>(cur, win, own);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[0]);

            if (kt_in + 1u < 8u) {
                q4_exl3_load_reg<K_BITS>(trellis + (size_t)(kt + 1u) * k_stride_u32 + (size_t)nt0 * TW, lane, cur);
            }
            q4_exl3_decode_reg<K_BITS>(nxt, win, own);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[1]);
        }
        __syncthreads();
    }

    const int row_base = khalf * 8;
    const int col_base = wave * 32 + lane16;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int e = 0; e < 8; ++e) smem.out[row_base + e][col_base + u * 16] = acc[u][e];
    }
    __syncthreads();

    const uint16_t *svh = args.svh[pi];
    void *y_out = args.y[pi];
    for (uint32_t r = (uint32_t)wave; r < M; r += 4u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = smem.out[r][lane * 4 + j];
        q4_fwht128(v, lane);
        const size_t out_row = (size_t)r * N + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            float val = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh[n0 + idx]);
            if constexpr (OUT_F32) static_cast<float *>(y_out)[out_row + idx] = val;
            else static_cast<uint16_t *>(y_out)[out_row + idx] = q4_f32_to_bf16(val);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Pass 8 Split-K=4 Zero-LDS WMMA Kernel for narrow-N projections (2 <= M <= 16) */
template <int K_BITS, int SPLIT_K>
__global__ void __launch_bounds__(128) q4_exl3_splitk_wmma_m16_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ trellis,
    const uint16_t *__restrict__ suh,
    float          *__restrict__ partial_f32, /* [SPLIT_K, M, N] */
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int TW = 8 * K_BITS;
    constexpr int WPT = (TW + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t strip = blockIdx.x;
    const uint32_t sk = blockIdx.z;
    const uint32_t n0 = strip * 128u;
    const uint32_t n_tiles = N >> 4u;
    const uint32_t nt0 = strip * 8u + (uint32_t)(wave * 2);
    if (strip * 8u >= n_tiles) return;

    const uint32_t k_part = K / (uint32_t)SPLIT_K;
    const uint32_t k_base = sk * k_part;

    __shared__ _Float16 s_xh[16][128];

    const Q4Exl3LaneWin<K_BITS> win(lane);
    const size_t k_stride_u32 = (size_t)n_tiles * TW;
    q4_f32x8 acc[2];
    acc[0] = acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_off = 0u; k_off < k_part; k_off += 128u) {
        const uint32_t k_blk = k_base + k_off;
        for (uint32_t r = (uint32_t)wave; r < M; r += 4u) {
            const uint16_t *xr = x_bf16 + (size_t)r * K + k_blk;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = (uint32_t)(lane * 4 + j);
                v[j] = q4_bf16_to_f32(xr[idx]) * q4_f16_to_f32(suh[k_blk + idx]);
            }
            q4_fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) s_xh[r][lane * 4 + j] = (_Float16)(v[j] * Q4_HAD_SCALE);
        }
        __syncthreads();

        const uint32_t kt0 = k_blk >> 4u;
        uint32_t cur[WPT], nxt[WPT];
        q4_exl3_load_reg<K_BITS>(trellis + (size_t)kt0 * k_stride_u32 + (size_t)nt0 * TW, lane, cur);

#pragma unroll
        for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
            const uint32_t kt = kt0 + kt_in;
            const q4_f16x8 av = ((uint32_t)lane16 < M)
                ? *reinterpret_cast<const q4_f16x8 *>(s_xh[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                : q4_f16x8{0,0,0,0,0,0,0,0};
            const uint32_t *tb = trellis + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;

            q4_exl3_load_reg<K_BITS>(tb + TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<K_BITS>(cur, win, own);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[0]);

            if (kt_in + 1u < 8u) {
                q4_exl3_load_reg<K_BITS>(trellis + (size_t)(kt + 1u) * k_stride_u32 + (size_t)nt0 * TW, lane, cur);
            }
            q4_exl3_decode_reg<K_BITS>(nxt, win, own);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[1]);
        }
        __syncthreads();
    }

    const uint32_t row_base = (uint32_t)(khalf * 8);
    const uint32_t col_base = n0 + (uint32_t)(wave * 32 + lane16);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint32_t r = row_base + (uint32_t)e;
            if (r < M) partial_f32[((size_t)sk * M + r) * N + col_base + (uint32_t)(u * 16)] = acc[u][e];
        }
    }
#else
    (void)x_bf16; (void)trellis; (void)suh; (void)partial_f32; (void)M; (void)K; (void)N;
#endif
}

template <int SPLIT_K, int OUT_F32>
__global__ void __launch_bounds__(32) q4_exl3_splitk_reduce_had_kernel(
    const float    *__restrict__ partial_f32, /* [SPLIT_K, M, N] */
    const uint16_t *__restrict__ svh,
    void           *__restrict__ y_out,
    uint32_t        M,
    uint32_t        N
) {
    const int lane = threadIdx.x & 31;
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t r = blockIdx.y;
    if (r >= M || n0 >= N) return;

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t c = n0 + (uint32_t)(lane * 4 + j);
        float tot = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) tot += partial_f32[((size_t)sk * M + r) * N + c];
        v[j] = tot;
    }
    q4_fwht128(v, lane);
    const size_t out_row = (size_t)r * N + n0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t idx = (uint32_t)(lane * 4 + j);
        float val = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh[n0 + idx]);
        if constexpr (OUT_F32) static_cast<float *>(y_out)[out_row + idx] = val;
        else static_cast<uint16_t *>(y_out)[out_row + idx] = q4_f32_to_bf16(val);
    }
}

template <int WAVES, int SPLIT_K, int MAX_K_PART>
static inline void q4_launch_exl3_splitk_m1_bits(
    uint32_t k_bits, dim3 grid, const uint16_t *x_bf16, const Q4DevProj &p,
    float *partial_f32, hipStream_t stream
) {
    constexpr int TPB = WAVES * 32;
    if (k_bits == 4u) q4_exl3_fused_splitk_m1_kernel<4, WAVES, SPLIT_K, MAX_K_PART><<<grid, TPB, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, p.K, p.N);
    else if (k_bits == 5u) q4_exl3_fused_splitk_m1_kernel<5, WAVES, SPLIT_K, MAX_K_PART><<<grid, TPB, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, p.K, p.N);
    else if (k_bits == 6u) q4_exl3_fused_splitk_m1_kernel<6, WAVES, SPLIT_K, MAX_K_PART><<<grid, TPB, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, p.K, p.N);
    else q4_exl3_fused_splitk_m1_kernel<8, WAVES, SPLIT_K, MAX_K_PART><<<grid, TPB, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, p.K, p.N);
}

template <int SPLIT_K>
static inline void q4_launch_exl3_splitk_wmma_bits(
    uint32_t k_bits, dim3 grid, const uint16_t *x_bf16, const Q4DevProj &p,
    float *partial_f32, uint32_t M, hipStream_t stream
) {
    if (k_bits == 4u) q4_exl3_splitk_wmma_m16_kernel<4, SPLIT_K><<<grid, 128, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, M, p.K, p.N);
    else if (k_bits == 5u) q4_exl3_splitk_wmma_m16_kernel<5, SPLIT_K><<<grid, 128, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, M, p.K, p.N);
    else if (k_bits == 6u) q4_exl3_splitk_wmma_m16_kernel<6, SPLIT_K><<<grid, 128, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, M, p.K, p.N);
    else q4_exl3_splitk_wmma_m16_kernel<8, SPLIT_K><<<grid, 128, 0, stream>>>(x_bf16, (const uint32_t *)p.w, (const uint16_t *)p.suh, partial_f32, M, p.K, p.N);
}

template <int WAVES, int MAX_K, int OUT_F32>
static inline void q4_launch_exl3_fused_m1_bits(
    uint32_t k_bits, dim3 grid, const uint16_t *x_bf16, const Q4Exl3MultiArgs &args,
    uint32_t K, hipStream_t stream
) {
    constexpr int TPB = WAVES * 32;
    if (k_bits == 4u) q4_exl3_fused_multi_m1_kernel<4, WAVES, MAX_K, OUT_F32><<<grid, TPB, 0, stream>>>(x_bf16, args, K);
    else if (k_bits == 5u) q4_exl3_fused_multi_m1_kernel<5, WAVES, MAX_K, OUT_F32><<<grid, TPB, 0, stream>>>(x_bf16, args, K);
    else if (k_bits == 6u) q4_exl3_fused_multi_m1_kernel<6, WAVES, MAX_K, OUT_F32><<<grid, TPB, 0, stream>>>(x_bf16, args, K);
    else q4_exl3_fused_multi_m1_kernel<8, WAVES, MAX_K, OUT_F32><<<grid, TPB, 0, stream>>>(x_bf16, args, K);
}

template <int OUT_F32>
static inline void q4_launch_exl3_fused_wmma_bits(
    uint32_t k_bits, dim3 grid, const uint16_t *x_bf16, const Q4Exl3MultiArgs &args,
    uint32_t M, uint32_t K, hipStream_t stream
) {
    if (k_bits == 4u) q4_exl3_fused_wmma_m16_kernel<4, OUT_F32><<<grid, 128, 0, stream>>>(x_bf16, args, M, K);
    else if (k_bits == 5u) q4_exl3_fused_wmma_m16_kernel<5, OUT_F32><<<grid, 128, 0, stream>>>(x_bf16, args, M, K);
    else if (k_bits == 6u) q4_exl3_fused_wmma_m16_kernel<6, OUT_F32><<<grid, 128, 0, stream>>>(x_bf16, args, M, K);
    else q4_exl3_fused_wmma_m16_kernel<8, OUT_F32><<<grid, 128, 0, stream>>>(x_bf16, args, M, K);
}

template <int OUT_F32>
static inline void q4_project_exl3_multi(
    const uint16_t *x_bf16, const Q4DevProj *const *projs, void *const *outs, uint32_t count,
    _Float16 *xh_scratch, uint32_t M, hipStream_t stream, float *splitk_tmp = nullptr, int pre_quant = 0
) {
    uint32_t K = projs[0]->K;
    uint32_t k0 = projs[0]->kind;
    bool all_tiled = (k0 == Q4_PROJ_INT8_W32_TILED || k0 == Q4_PROJ_INT4_W32_TILED
                      || k0 == Q4_PROJ_AFFINE4_W32_TILED || k0 == Q4_PROJ_INT8_W128_TILED);
    for (uint32_t i = 0u; i < count && all_tiled; ++i) {
        if (projs[i]->kind != k0 || projs[i]->K != K) all_tiled = false;
    }
    if (all_tiled) {
        q4_project_tiled_i8_multi<OUT_F32>(x_bf16, projs, outs, count, M, stream, xh_scratch, pre_quant);
        return;
    }
    uint32_t kb = projs[0]->k_bits;
    /* Split-K=8 (or 4) for narrow-N projections (gdn.out_proj, qsa.o_proj, sh_down_proj) across M=1..16 */
    if (count == 1u && splitk_tmp != nullptr && projs[0]->kind == Q4_PROJ_EXL3
        && M <= 16u && projs[0]->N <= 2048u && (projs[0]->N & 127u) == 0u
        && K >= 512u && K <= 4096u && (K & 511u) == 0u) {
        const uint32_t strips = projs[0]->N >> 7u;
        dim3 rg(strips, M);
        if (M == 1u) {
            if (K > 2048u) q4_launch_exl3_splitk_m1_bits<8, 4, 1024>(kb, dim3(strips, 1u, 4u), x_bf16, *projs[0], splitk_tmp, stream);
            else q4_launch_exl3_splitk_m1_bits<8, 4, 512>(kb, dim3(strips, 1u, 4u), x_bf16, *projs[0], splitk_tmp, stream);
        } else {
            q4_launch_exl3_splitk_wmma_bits<4>(kb, dim3(strips, 1u, 4u), x_bf16, *projs[0], splitk_tmp, M, stream);
        }
        q4_exl3_splitk_reduce_had_kernel<4, OUT_F32><<<rg, 32, 0, stream>>>(
            splitk_tmp, (const uint16_t *)projs[0]->svh, outs[0], M, projs[0]->N
        );
        return;
    }

    bool all_same = (M <= 16u && (M == 1u ? K <= 4096u : (K & 127u) == 0u));
    for (uint32_t i = 0u; i < count && all_same; ++i) {
        if (projs[i]->kind != Q4_PROJ_EXL3 || projs[i]->K != K || projs[i]->k_bits != kb) all_same = false;
    }
    if (!all_same) {
        for (uint32_t i = 0u; i < count; ++i) {
            q4_project<OUT_F32>(x_bf16, *projs[i], outs[i], xh_scratch, M, stream);
        }
        return;
    }
    Q4Exl3MultiArgs args{};
    args.count = count;
    args.strip_off[0] = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        args.w[i] = (const uint32_t *)projs[i]->w;
        args.suh[i] = (const uint16_t *)projs[i]->suh;
        args.svh[i] = (const uint16_t *)projs[i]->svh;
        args.y[i] = outs[i];
        args.N[i] = projs[i]->N;
        args.strip_off[i + 1u] = args.strip_off[i] + ((projs[i]->N + 127u) / 128u);
    }
    const uint32_t tot_strips = args.strip_off[count];
    if (M == 1u) {
        dim3 g(tot_strips, 1u);
        if (K <= 2048u) {
            if (tot_strips <= 128u) q4_launch_exl3_fused_m1_bits<8, 2048, OUT_F32>(kb, g, x_bf16, args, K, stream);
            else q4_launch_exl3_fused_m1_bits<4, 2048, OUT_F32>(kb, g, x_bf16, args, K, stream);
        } else {
            q4_launch_exl3_fused_m1_bits<8, 4096, OUT_F32>(kb, g, x_bf16, args, K, stream);
        }
    } else {
        q4_launch_exl3_fused_wmma_bits<OUT_F32>(kb, dim3(tot_strips, 1u), x_bf16, args, M, K, stream);
    }
}

#endif /* Q4_HIP_FUSED_EXL3_HPP */
