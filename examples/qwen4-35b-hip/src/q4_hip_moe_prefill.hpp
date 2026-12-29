/*
 * q4_hip_moe_prefill.hpp — Grouped FP16 WMMA MoE Kernels (M >= 2) for RDNA4 (gfx1201).
 */
#ifndef Q4_HIP_MOE_PREFILL_HPP
#define Q4_HIP_MOE_PREFILL_HPP

#include "q4_hip_fused_exl3.hpp"
#include "q4_hip_moe_router.hpp"
#include "q4_hip_moe_tile32.hpp"
#include "q4_hip_moe_prefill_f16.hpp"

struct Q4MoePrefillBufs {
    uint32_t *sort_slots; /* [M * 8] */
    uint32_t *tile_le;    /* [4096] */
    uint32_t *tile_start; /* [4096] */
    uint32_t *tile_len;   /* [4096] */
    uint32_t *num_tiles;  /* [1] */
};

#if defined(__gfx1200__) || defined(__gfx1201__)
template <int K_BITS>
__device__ __forceinline__ void q4_moe_wmma_k128(
    const _Float16 (&s_a)[16][128], const uint32_t *__restrict__ tr,
    uint32_t *__restrict__ s_tw_w, const Q4Exl3LaneWin<K_BITS> &win,
    size_t k_stride_u32, uint32_t kt0, uint32_t nt0, uint32_t cnt,
    int lane, int lane16, int khalf, q4_f32x8 (&acc)[2]
) {
    constexpr int TW = 8 * K_BITS;
    if constexpr (K_BITS == 4) {
        uint32_t cur[1], nxt[1];
        q4_exl3_load_reg<4>(tr + (size_t)kt0 * k_stride_u32 + (size_t)nt0 * TW, lane, cur);
#pragma unroll
        for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
            const uint32_t kt = kt0 + kt_in;
            const q4_f16x8 av = ((uint32_t)lane16 < cnt)
                ? *reinterpret_cast<const q4_f16x8 *>(s_a[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                : q4_f16x8{0,0,0,0,0,0,0,0};
            const uint32_t *tb = tr + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
            q4_exl3_load_reg<4>(tb + TW, lane, nxt);
            uint32_t own[4];
            q4_exl3_decode_reg<4>(cur, win, own);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[0]);
            if (kt_in + 1u < 8u) q4_exl3_load_reg<4>(tr + (size_t)(kt + 1u) * k_stride_u32 + (size_t)nt0 * TW, lane, cur);
            q4_exl3_decode_reg<4>(nxt, win, own);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[1]);
        }
    } else {
        uint32_t pf[2];
        q4_exl3_load_lds<K_BITS>(tr + (size_t)kt0 * k_stride_u32 + (size_t)nt0 * TW, lane, s_tw_w);
#pragma unroll
        for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
            const uint32_t kt = kt0 + kt_in;
            const q4_f16x8 av = ((uint32_t)lane16 < cnt)
                ? *reinterpret_cast<const q4_f16x8 *>(s_a[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                : q4_f16x8{0,0,0,0,0,0,0,0};
            const uint32_t *tb = tr + (size_t)kt * k_stride_u32 + (size_t)nt0 * TW;
            uint32_t own[4];
            q4_exl3_load_reg<K_BITS>(tb + TW, lane, pf);
            q4_exl3_decode_lds<K_BITS>(s_tw_w, win, own);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[0]);
            s_tw_w[lane] = pf[0]; if (lane + 32 < TW) s_tw_w[lane + 32] = pf[1];
            __builtin_amdgcn_wave_barrier();
            if (kt_in + 1u < 8u) q4_exl3_load_reg<K_BITS>(tr + (size_t)(kt + 1u) * k_stride_u32 + (size_t)nt0 * TW, lane, pf);
            q4_exl3_decode_lds<K_BITS>(s_tw_w, win, own);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc[1]);
            if (kt_in + 1u < 8u) {
                s_tw_w[lane] = pf[0]; if (lane + 32 < TW) s_tw_w[lane + 32] = pf[1];
                __builtin_amdgcn_wave_barrier();
            }
        }
    }
}
#endif

/* Pass 14 8-Wave Low-VGPR (1 N-tile/wave -> HALF acc VGPRs, 2x occupancy!) Split-K=4 Gate/Up (M=2..16) */
template <int K_BITS>
__global__ void __launch_bounds__(256) q4_moe_wmma_gu_sk4_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint8_t  *__restrict__ exp_gt,
    const uint16_t *__restrict__ exp_gsuh,
    const uint8_t  *__restrict__ exp_ut,
    const uint16_t *__restrict__ exp_usuh,
    float          *__restrict__ part_gu, /* [4, 2, total_slots, inter] F32 */
    size_t          gu_trellis_stride,
    uint32_t        total_slots,
    uint32_t        K,
    uint32_t        inter
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int TW = 8 * K_BITS;
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= num_tiles[0]) return;
    const uint32_t strip = blockIdx.x, is_up = blockIdx.z >> 2u, sk = blockIdx.z & 3u, n0 = strip * 128u;
    const uint32_t le = tile_le[t_idx], start = tile_start[t_idx], cnt = tile_len[t_idx];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = inter >> 4u, nt = strip * 8u + (uint32_t)wave;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;
    const uint32_t k_part = K >> 2u, k_base = sk * k_part;

    __shared__ uint32_t s_slots[16];
    __shared__ _Float16 s_xh[16][128];
    __shared__ uint32_t s_tw[8][(K_BITS == 4) ? 1 : TW];

    if (threadIdx.x < cnt) s_slots[threadIdx.x] = sort_slots[start + threadIdx.x];
    __syncthreads();

    const uint32_t *tr = reinterpret_cast<const uint32_t *>(
        (is_up ? exp_ut : exp_gt) + (size_t)le * gu_trellis_stride
    );
    const uint16_t *suh = (is_up ? exp_usuh : exp_gsuh) + (size_t)le * K;
    const Q4Exl3LaneWin<K_BITS> win(lane);
    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_off = 0u; k_off < k_part; k_off += 128u) {
        const uint32_t k_blk = k_base + k_off;
        for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 8u) {
            const uint32_t row = s_slots[lr] >> 3u;
            const uint16_t *xr = x_bf16 + (size_t)row * K + k_blk;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = (uint32_t)(lane * 4 + j);
                v[j] = q4_bf16_to_f32(xr[idx]) * q4_f16_to_f32(suh[k_blk + idx]);
            }
            q4_fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) s_xh[lr][lane * 4 + j] = (_Float16)(v[j] * Q4_HAD_SCALE);
        }
        __syncthreads();
        const uint32_t kt0 = k_blk >> 4u;
        if constexpr (K_BITS == 4) {
            uint32_t cur[1], nxt[1];
            q4_exl3_load_reg<4>(tr + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, cur);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<4>(tr + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, nxt);
                const q4_f16x8 av = ((uint32_t)lane16 < cnt)
                    ? *reinterpret_cast<const q4_f16x8 *>(s_xh[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                    : q4_f16x8{0,0,0,0,0,0,0,0};
                uint32_t own[4];
                q4_exl3_decode_reg<4>(cur, win, own);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc);
                if (kt_in + 1u < 8u) cur[0] = nxt[0];
            }
        } else {
            uint32_t pf[2];
            uint32_t *tw_w = s_tw[wave];
            q4_exl3_load_lds<K_BITS>(tr + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, tw_w);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<K_BITS>(tr + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, pf);
                const q4_f16x8 av = ((uint32_t)lane16 < cnt)
                    ? *reinterpret_cast<const q4_f16x8 *>(s_xh[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                    : q4_f16x8{0,0,0,0,0,0,0,0};
                uint32_t own[4];
                q4_exl3_decode_lds<K_BITS>(tw_w, win, own);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc);
                if (kt_in + 1u < 8u) {
                    tw_w[lane] = pf[0]; if (lane + 32 < TW) tw_w[lane + 32] = pf[1];
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
        __syncthreads();
    }

    const size_t base_p = ((size_t)sk * 2u + is_up) * total_slots;
    const uint32_t col_base = n0 + (uint32_t)(wave * 16 + lane16);
    const uint32_t r0 = (uint32_t)(khalf * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t lr = r0 + (uint32_t)e;
        if (lr < cnt) part_gu[(base_p + s_slots[lr]) * inter + col_base] = acc[e];
    }
#else
    (void)x_bf16; (void)sort_slots; (void)tile_le; (void)tile_start; (void)tile_len; (void)num_tiles;
    (void)exp_gt; (void)exp_gsuh; (void)exp_ut; (void)exp_usuh; (void)part_gu;
    (void)gu_trellis_stride; (void)total_slots; (void)K; (void)inter;
#endif
}

/* Split Gate/Up Grouped WMMA Kernel (M > 16 prefill, 8 KB LDS!) */
template <int K_BITS>
__global__ void __launch_bounds__(128) q4_moe_wmma_gu_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint8_t  *__restrict__ exp_gt,
    const uint16_t *__restrict__ exp_gsuh,
    const uint16_t *__restrict__ exp_gsvh,
    const uint8_t  *__restrict__ exp_ut,
    const uint16_t *__restrict__ exp_usuh,
    const uint16_t *__restrict__ exp_usvh,
    uint16_t       *__restrict__ gu_bf16, /* [2, M * 8, inter] BF16 */
    size_t          gu_trellis_stride,
    size_t          gu_half_elems,
    uint32_t        K,
    uint32_t        inter
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int TW = 8 * K_BITS;
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= num_tiles[0]) return;

    const uint32_t strip = blockIdx.x, is_up = blockIdx.z, n0 = strip * 128u;
    const uint32_t le = tile_le[t_idx], start = tile_start[t_idx], cnt = tile_len[t_idx];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = inter >> 4u, nt0 = strip * 8u + (uint32_t)(wave * 2);
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    __shared__ uint32_t s_slots[16];
    __shared__ union { _Float16 xh[16][128]; float out[16][128]; } smem;
    __shared__ uint32_t s_tw[4][(K_BITS == 4) ? 1 : TW];

    if (threadIdx.x < cnt) s_slots[threadIdx.x] = sort_slots[start + threadIdx.x];
    __syncthreads();

    const uint32_t *tr = reinterpret_cast<const uint32_t *>(
        (is_up ? exp_ut : exp_gt) + (size_t)le * gu_trellis_stride
    );
    const uint16_t *suh = (is_up ? exp_usuh : exp_gsuh) + (size_t)le * K;
    const Q4Exl3LaneWin<K_BITS> win(lane);

    q4_f32x8 acc[2];
    acc[0] = acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_blk = 0u; k_blk < K; k_blk += 128u) {
        for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 4u) {
            const uint32_t row = s_slots[lr] >> 3u;
            const uint16_t *xr = x_bf16 + (size_t)row * K + k_blk;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = (uint32_t)(lane * 4 + j);
                v[j] = q4_bf16_to_f32(xr[idx]) * q4_f16_to_f32(suh[k_blk + idx]);
            }
            q4_fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) smem.xh[lr][lane * 4 + j] = (_Float16)(v[j] * Q4_HAD_SCALE);
        }
        __syncthreads();
        q4_moe_wmma_k128<K_BITS>(smem.xh, tr, s_tw[wave], win, k_stride_u32, k_blk >> 4u, nt0, cnt, lane, lane16, khalf, acc);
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

    const uint16_t *svh = (is_up ? exp_usvh : exp_gsvh) + (size_t)le * inter + n0;
    const size_t half_off = is_up ? gu_half_elems : 0u;
    for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 4u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = smem.out[lr][lane * 4 + j];
        q4_fwht128(v, lane);
        uint16_t *dst = gu_bf16 + half_off + (size_t)s_slots[lr] * inter + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            dst[idx] = q4_f32_to_bf16((v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh[idx]));
        }
    }
#else
    (void)x_bf16; (void)sort_slots; (void)tile_le; (void)tile_start; (void)tile_len; (void)num_tiles;
    (void)exp_gt; (void)exp_gsuh; (void)exp_gsvh; (void)exp_ut; (void)exp_usuh; (void)exp_usvh;
    (void)gu_bf16; (void)gu_trellis_stride; (void)gu_half_elems; (void)K; (void)inter;
#endif
}

/* Fused Grouped SwiGLU + dn_suh fwht128 -> mid_xh[M*8, inter] FP16 */
__global__ void __launch_bounds__(128) q4_moe_wmma_swiglu_inhad_kernel(
    const uint16_t *__restrict__ gu_bf16,
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint16_t *__restrict__ exp_dsuh,
    _Float16       *__restrict__ mid_xh,
    size_t          gu_half_elems,
    uint32_t        inter
) {
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= num_tiles[0]) return;
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t le = tile_le[t_idx];
    const uint32_t start = tile_start[t_idx];
    const uint32_t cnt = tile_len[t_idx];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint16_t *dsuh = exp_dsuh + (size_t)le * inter + n0;

    for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 4u) {
        const uint32_t sl = sort_slots[start + lr];
        const uint16_t *gp = gu_bf16 + (size_t)sl * inter + n0;
        const uint16_t *up = gu_bf16 + gu_half_elems + (size_t)sl * inter + n0;
        float vm[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            float gv = q4_bf16_to_f32(gp[idx]);
            float uv = q4_bf16_to_f32(up[idx]);
            vm[j] = q4_round_bf16(q4_silu(gv) * uv) * q4_f16_to_f32(dsuh[idx]);
        }
        q4_fwht128(vm, lane);
        _Float16 *dst = mid_xh + (size_t)sl * inter + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = (_Float16)(vm[j] * Q4_HAD_SCALE);
    }
}

/* Pass 13 8-Wave Low-VGPR (1 N-tile/wave -> HALF acc VGPRs, 2x occupancy!) Grouped WMMA Down */
template <int K_BITS>
__global__ void __launch_bounds__(256) q4_moe_wmma_dn_kernel(
    const _Float16 *__restrict__ mid_xh,
    const float    *__restrict__ top_w,
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint8_t  *__restrict__ exp_dt,
    const uint16_t *__restrict__ exp_dsvh,
    float          *__restrict__ down_tmp,
    size_t          dn_trellis_stride,
    uint32_t        inter,
    uint32_t        D
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int TW = 8 * K_BITS;
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= num_tiles[0]) return;
    const uint32_t strip = blockIdx.x, n0 = strip * 128u;
    const uint32_t le = tile_le[t_idx], start = tile_start[t_idx], cnt = tile_len[t_idx];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5; /* 0..7 -> 1 N-tile/wave */
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = D >> 4u;
    const uint32_t nt = strip * 8u + (uint32_t)wave;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    __shared__ uint32_t s_slots[16];
    __shared__ union { _Float16 mid[16][128]; float out[16][128]; } smem;
    __shared__ uint32_t s_tw[8][(K_BITS == 4) ? 1 : TW];

    if (threadIdx.x < cnt) s_slots[threadIdx.x] = sort_slots[start + threadIdx.x];
    __syncthreads();

    const uint32_t *dt = reinterpret_cast<const uint32_t *>(exp_dt + (size_t)le * dn_trellis_stride);
    const Q4Exl3LaneWin<K_BITS> win(lane);
    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_blk = 0u; k_blk < inter; k_blk += 128u) {
        for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 8u) {
            reinterpret_cast<uint64_t *>(smem.mid[lr])[lane] =
                *reinterpret_cast<const uint64_t *>(mid_xh + (size_t)s_slots[lr] * inter + k_blk + (uint32_t)(lane * 4));
        }
        __syncthreads();
        const uint32_t kt0 = k_blk >> 4u;
        if constexpr (K_BITS == 4) {
            uint32_t cur[1], nxt[1];
            q4_exl3_load_reg<4>(dt + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, cur);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<4>(dt + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, nxt);
                const q4_f16x8 av = ((uint32_t)lane16 < cnt)
                    ? *reinterpret_cast<const q4_f16x8 *>(smem.mid[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                    : q4_f16x8{0,0,0,0,0,0,0,0};
                uint32_t own[4];
                q4_exl3_decode_reg<4>(cur, win, own);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc);
                if (kt_in + 1u < 8u) cur[0] = nxt[0];
            }
        } else {
            uint32_t pf[2];
            uint32_t *tw_w = s_tw[wave];
            q4_exl3_load_lds<K_BITS>(dt + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, tw_w);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<K_BITS>(dt + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, pf);
                const q4_f16x8 av = ((uint32_t)lane16 < cnt)
                    ? *reinterpret_cast<const q4_f16x8 *>(smem.mid[lane16] + kt_in * 16u + (uint32_t)khalf * 8u)
                    : q4_f16x8{0,0,0,0,0,0,0,0};
                uint32_t own[4];
                q4_exl3_decode_lds<K_BITS>(tw_w, win, own);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, __builtin_bit_cast(q4_f16x8, own), acc);
                if (kt_in + 1u < 8u) {
                    tw_w[lane] = pf[0]; if (lane + 32 < TW) tw_w[lane + 32] = pf[1];
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
        __syncthreads();
    }

    const int row_base = khalf * 8, col_base = wave * 16 + lane16;
#pragma unroll
    for (int e = 0; e < 8; ++e) smem.out[row_base + e][col_base] = acc[e];
    __syncthreads();

    const uint16_t *dsvh = exp_dsvh + (size_t)le * D + n0;
    for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 8u) {
        const uint32_t sl = s_slots[lr];
        const float rw = top_w[sl];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = smem.out[lr][lane * 4 + j];
        q4_fwht128(v, lane);
        float *dst = down_tmp + (size_t)sl * D + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            dst[idx] = rw * ((v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(dsvh[idx]));
        }
    }
#else
    (void)mid_xh; (void)top_w; (void)sort_slots; (void)tile_le; (void)tile_start; (void)tile_len;
    (void)num_tiles; (void)exp_dt; (void)exp_dsvh; (void)down_tmp; (void)dn_trellis_stride; (void)inter; (void)D;
#endif
}

/* q4_moe_reduce_prefill_kernel lives in q4_hip_moe_router.hpp */

static inline void q4_launch_moe_prefill(
    const Q4DevMoe &moe, const Q4MoePrefillBufs &pb,
    const uint16_t *x_bf16, float *router_logits, uint32_t *top_ids, float *top_w,
    _Float16 *mid_xh, _Float16 *xh_scratch, uint16_t *sh_g_bf16, uint16_t *sh_u_bf16,
    float *sh_gate_f32, float *sh_out_f32, float *down_tmp_f32, void *y_out,
    uint32_t M, uint32_t D, uint32_t inter, uint32_t num_experts, int is_tp2, hipStream_t stream
) {
    const bool use_t128 = (M > 64u);
    const uint32_t total_slots = M * 8u;
    const uint32_t raw_tiles = total_slots / (use_t128 ? 128u : 16u) + moe.expert_count;
    const uint32_t bounded = (total_slots < raw_tiles) ? total_slots : raw_tiles;
    const uint32_t cap_tiles = (bounded < 4096u) ? bounded : 4096u;

    const bool fast_rt = (num_experts == 256u && (D & 511u) == 0u
        && (moe.router.kind == Q4_PROJ_F16 || moe.router.kind == Q4_PROJ_BF16)
        && moe.sh_gate.kind == moe.router.kind);
    if (fast_rt && M >= 128u) {
        const uint32_t m32 = (M + 31u) >> 5u;
        if (moe.router.kind == Q4_PROJ_F16)
            q4_moe_router_shgate_prefill_kernel<1><<<m32, 256, 0, stream>>>(
                x_bf16, (const uint16_t *)moe.router.w, (const uint16_t *)moe.sh_gate.w,
                router_logits, sh_gate_f32, M, D);
        else
            q4_moe_router_shgate_prefill_kernel<0><<<m32, 256, 0, stream>>>(
                x_bf16, (const uint16_t *)moe.router.w, (const uint16_t *)moe.sh_gate.w,
                router_logits, sh_gate_f32, M, D);
        q4_router_topk8_kernel<0><<<M, 32, 0, stream>>>(router_logits, top_ids, top_w, M, num_experts);
    } else if (fast_rt) {
        dim3 rg(16u, 4u, (M + 15u) >> 4u);
        if (moe.router.kind == Q4_PROJ_F16)
            q4_moe_router_shgate_wmma_m16_kernel<1><<<rg, 128, 0, stream>>>(
                x_bf16, (const uint16_t *)moe.router.w, (const uint16_t *)moe.sh_gate.w,
                down_tmp_f32, M, D, num_experts);
        else
            q4_moe_router_shgate_wmma_m16_kernel<0><<<rg, 128, 0, stream>>>(
                x_bf16, (const uint16_t *)moe.router.w, (const uint16_t *)moe.sh_gate.w,
                down_tmp_f32, M, D, num_experts);
        if (M <= 16u) {
            q4_router_topk8_bucket_sort_kernel<<<1, 512, 0, stream>>>(
                down_tmp_f32, top_ids, top_w, sh_gate_f32,
                pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles,
                M, num_experts, moe.expert_start, moe.expert_count, cap_tiles);
        } else {
            q4_router_topk8_kernel<1><<<M, 32, 0, stream>>>(down_tmp_f32, top_ids, top_w, M, num_experts, sh_gate_f32);
        }
    } else {
        q4_project<1>(x_bf16, moe.router, router_logits, xh_scratch, M, stream);
        q4_project<1>(x_bf16, moe.sh_gate, sh_gate_f32, xh_scratch, M, stream);
        q4_router_topk8_kernel<0><<<M, 32, 0, stream>>>(router_logits, top_ids, top_w, M, num_experts);
    }

    /* Shared expert via single-pass WMMA (fused SwiGLU + sh_down for M <= 64!) */
    const Q4DevProj *sh_ps[2] = { &moe.sh_gate_proj, &moe.sh_up_proj };
    void *sh_os[2] = { sh_g_bf16, sh_u_bf16 };
    q4_project_exl3_multi<0>(x_bf16, sh_ps, sh_os, 2u, xh_scratch, M, stream);
    if (M <= 64u && moe.sh_down_proj.kind == Q4_PROJ_INT8_W32_TILED) {
        dim3 shg(moe.sh_down_proj.N >> 4u, (M + 15u) >> 4u);
        q4_tiled_i8_swiglu_down_m16_kernel<0><<<shg, 128, 0, stream>>>(
            sh_g_bf16, sh_u_bf16, (const uint64_t *)moe.sh_down_proj.w,
            (const uint16_t *)moe.sh_down_proj.suh, sh_out_f32, M, moe.sh_down_proj.K, moe.sh_down_proj.N);
    } else {
        const size_t sh_n = (size_t)M * moe.sh_gate_proj.N;
        q4_swiglu_bf16_kernel<<<(uint32_t)((sh_n + 255u) / 256u), 256, 0, stream>>>(sh_g_bf16, sh_u_bf16, sh_g_bf16, sh_n);
        const Q4DevProj *sh_dp = &moe.sh_down_proj; void *sh_do = sh_out_f32;
        q4_project_exl3_multi<1>(sh_g_bf16, &sh_dp, &sh_do, 1u, xh_scratch, M, stream, down_tmp_f32);
    }
    if (!fast_rt || M > 16u) {
        if (use_t128) {
            q4_moe_bucket_sort_tm_kernel<128u><<<1, 256, 0, stream>>>(
                top_ids, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles,
                total_slots, moe.expert_start, moe.expert_count, cap_tiles);
        } else {
            q4_moe_bucket_sort_tm_kernel<16u><<<1, 256, 0, stream>>>(
                top_ids, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles,
                total_slots, moe.expert_start, moe.expert_count, cap_tiles);
        }
    }

    if (M <= 64u && (D & 511u) == 0u) {
        dim3 gu_g(inter / 128u, cap_tiles, 8u);
        if (moe.gu_k_bits == 4u) q4_moe_wmma_gu_sk4_kernel<4><<<gu_g, 256, 0, stream>>>(x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, down_tmp_f32, moe.gu_trellis_stride, total_slots, D, inter);
        else if (moe.gu_k_bits == 6u) q4_moe_wmma_gu_sk4_kernel<6><<<gu_g, 256, 0, stream>>>(x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, down_tmp_f32, moe.gu_trellis_stride, total_slots, D, inter);
        else q4_moe_wmma_gu_sk4_kernel<5><<<gu_g, 256, 0, stream>>>(x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, down_tmp_f32, moe.gu_trellis_stride, total_slots, D, inter);

        dim3 sw_g(inter / 128u, cap_tiles);
        q4_moe_wmma_sk4_swiglu_kernel<<<sw_g, 128, 0, stream>>>(
            down_tmp_f32, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles,
            (const uint16_t *)moe.exp_gate_svh, (const uint16_t *)moe.exp_up_svh,
            (const uint16_t *)moe.exp_dn_suh, mid_xh, total_slots, inter
        );
    } else if (use_t128) {
        _Float16 *xg = reinterpret_cast<_Float16 *>(down_tmp_f32);
        _Float16 *xu = xg + (size_t)total_slots * D;
        q4_moe_prerot_gu_kernel<<<dim3(D / 128u, cap_tiles), 256, 0, stream>>>(
            x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles,
            (const uint16_t *)moe.exp_gate_suh, (const uint16_t *)moe.exp_up_suh, xg, xu, D);
        dim3 gu_g(inter / 128u, cap_tiles);
        if (moe.gu_k_bits == 4u) q4_moe_wmma_gu_fused_t128_kernel<4><<<gu_g, 256, 0, stream>>>(xg, xu, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_svh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_svh, (const uint16_t *)moe.exp_dn_suh, mid_xh, moe.gu_trellis_stride, D, inter);
        else if (moe.gu_k_bits == 6u) q4_moe_wmma_gu_fused_t128_kernel<6><<<gu_g, 256, 0, stream>>>(xg, xu, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_svh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_svh, (const uint16_t *)moe.exp_dn_suh, mid_xh, moe.gu_trellis_stride, D, inter);
        else q4_moe_wmma_gu_fused_t128_kernel<5><<<gu_g, 256, 0, stream>>>(xg, xu, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_svh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_svh, (const uint16_t *)moe.exp_dn_suh, mid_xh, moe.gu_trellis_stride, D, inter);
    } else {
        const size_t gu_half = (size_t)total_slots * inter;
        uint16_t *gu_bf16 = reinterpret_cast<uint16_t *>(down_tmp_f32);
        dim3 gu_g(inter / 128u, cap_tiles, 2u);
        if (moe.gu_k_bits == 4u) q4_moe_wmma_gu_kernel<4><<<gu_g, 128, 0, stream>>>(x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint16_t *)moe.exp_gate_svh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, (const uint16_t *)moe.exp_up_svh, gu_bf16, moe.gu_trellis_stride, gu_half, D, inter);
        else if (moe.gu_k_bits == 6u) q4_moe_wmma_gu_kernel<6><<<gu_g, 128, 0, stream>>>(x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint16_t *)moe.exp_gate_svh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, (const uint16_t *)moe.exp_up_svh, gu_bf16, moe.gu_trellis_stride, gu_half, D, inter);
        else q4_moe_wmma_gu_kernel<5><<<gu_g, 128, 0, stream>>>(x_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_suh, (const uint16_t *)moe.exp_gate_svh, (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_suh, (const uint16_t *)moe.exp_up_svh, gu_bf16, moe.gu_trellis_stride, gu_half, D, inter);
        q4_moe_wmma_swiglu_inhad_kernel<<<dim3(inter / 128u, cap_tiles), 128, 0, stream>>>(
            gu_bf16, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles,
            (const uint16_t *)moe.exp_dn_suh, mid_xh, gu_half, inter);
    }

    dim3 dn_g(D / 128u, cap_tiles);
    if (use_t128) {
        uint16_t *down_bf16 = reinterpret_cast<uint16_t *>(down_tmp_f32);
        if (moe.dn_k_bits == 4u) q4_moe_wmma_dn_t128_kernel<4><<<dn_g, 256, 0, stream>>>(mid_xh, top_w, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_bf16, moe.dn_trellis_stride, inter, D);
        else if (moe.dn_k_bits == 6u) q4_moe_wmma_dn_t128_kernel<6><<<dn_g, 256, 0, stream>>>(mid_xh, top_w, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_bf16, moe.dn_trellis_stride, inter, D);
        else q4_moe_wmma_dn_t128_kernel<5><<<dn_g, 256, 0, stream>>>(mid_xh, top_w, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_bf16, moe.dn_trellis_stride, inter, D);
    } else {
        if (moe.dn_k_bits == 4u) q4_moe_wmma_dn_kernel<4><<<dn_g, 256, 0, stream>>>(mid_xh, top_w, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_tmp_f32, moe.dn_trellis_stride, inter, D);
        else if (moe.dn_k_bits == 6u) q4_moe_wmma_dn_kernel<6><<<dn_g, 256, 0, stream>>>(mid_xh, top_w, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_tmp_f32, moe.dn_trellis_stride, inter, D);
        else q4_moe_wmma_dn_kernel<5><<<dn_g, 256, 0, stream>>>(mid_xh, top_w, pb.sort_slots, pb.tile_le, pb.tile_start, pb.tile_len, pb.num_tiles, (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh, down_tmp_f32, moe.dn_trellis_stride, inter, D);
    }

    if (y_out != nullptr) {
        if (use_t128) {
            if (is_tp2) q4_moe_reduce_prefill_vec_kernel<1, 1><<<M, 256, 0, stream>>>(down_tmp_f32, top_ids, sh_out_f32, sh_gate_f32, y_out, D, moe.expert_start, moe.expert_count);
            else q4_moe_reduce_prefill_vec_kernel<0, 1><<<M, 256, 0, stream>>>(down_tmp_f32, top_ids, sh_out_f32, sh_gate_f32, y_out, D, moe.expert_start, moe.expert_count);
        } else {
            if (is_tp2) q4_moe_reduce_prefill_vec_kernel<1, 0><<<M, 256, 0, stream>>>(down_tmp_f32, top_ids, sh_out_f32, sh_gate_f32, y_out, D, moe.expert_start, moe.expert_count);
            else q4_moe_reduce_prefill_vec_kernel<0, 0><<<M, 256, 0, stream>>>(down_tmp_f32, top_ids, sh_out_f32, sh_gate_f32, y_out, D, moe.expert_start, moe.expert_count);
        }
    }
}

#endif /* Q4_HIP_MOE_PREFILL_HPP */
