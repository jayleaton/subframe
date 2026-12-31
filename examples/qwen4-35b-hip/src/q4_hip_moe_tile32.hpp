/*
 * q4_hip_moe_tile32.hpp — Pass 18 TILE_M=32 8-Wave Grouped FP16 WMMA MoE Prefill (M >= 64).
 *
 * Halves MoE tile splitting at M = 512..1024 (reading 16.5 GB EXL3 weights ~1.4x instead of 2.5x)
 * while keeping 8 waves/block (1 N-tile/wave, 16 acc VGPRs/wave, 17.6 KB LDS) for full CU occupancy.
 */
#ifndef Q4_HIP_MOE_TILE32_HPP
#define Q4_HIP_MOE_TILE32_HPP

/* Included by q4_hip_moe_prefill.hpp. */

template <uint32_t TILE_M>
__global__ void __launch_bounds__(256) q4_moe_bucket_sort_tm_kernel(
    const uint32_t *__restrict__ top_ids,
    uint32_t       *__restrict__ sort_slots,
    uint32_t       *__restrict__ tile_le,
    uint32_t       *__restrict__ tile_start,
    uint32_t       *__restrict__ tile_len,
    uint32_t       *__restrict__ num_tiles,
    uint32_t        total_slots,
    uint32_t        expert_start,
    uint32_t        expert_count,
    uint32_t        max_tiles
) {
    __shared__ uint32_t s_cnt[256], s_cur[256], s_wc[8], s_wt[8];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5u;
    s_cnt[tid] = 0u;
    __syncthreads();

    const uint32_t e_end = expert_start + expert_count;
    for (uint32_t i = tid; i < total_slots; i += 256u) {
        uint32_t eid = top_ids[i];
        if (eid >= expert_start && eid < e_end) atomicAdd(&s_cnt[eid - expert_start], 1u);
    }
    __syncthreads();

    const uint32_t c = (tid < expert_count) ? s_cnt[tid] : 0u;
    const uint32_t nt = (c + TILE_M - 1u) / TILE_M;
    uint32_t ic = c, it = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t pc = __shfl_up(ic, d, 32), pt = __shfl_up(it, d, 32);
        if (lane >= (uint32_t)d) { ic += pc; it += pt; }
    }
    if (lane == 31u) { s_wc[wave] = ic; s_wt[wave] = it; }
    __syncthreads();
    if (wave == 0u) {
        uint32_t wc = (lane < 8u) ? s_wc[lane] : 0u, wt = (lane < 8u) ? s_wt[lane] : 0u;
        uint32_t sc = wc, st = wt;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            uint32_t pc = __shfl_up(sc, d, 32), pt = __shfl_up(st, d, 32);
            if (lane >= (uint32_t)d) { sc += pc; st += pt; }
        }
        if (lane < 8u) { s_wc[lane] = sc - wc; s_wt[lane] = st - wt; }
        if (lane == 7u) num_tiles[0] = (st < max_tiles) ? st : max_tiles;
    }
    __syncthreads();
    const uint32_t off = s_wc[wave] + ic - c, toff = s_wt[wave] + it - nt;
    s_cur[tid] = off;
    for (uint32_t p = 0u, k = 0u; p < c && (toff + k) < max_tiles; p += TILE_M, ++k) {
        tile_le[toff + k] = tid;
        tile_start[toff + k] = off + p;
        tile_len[toff + k] = (c - p < TILE_M) ? (c - p) : TILE_M;
    }
    __syncthreads();

    for (uint32_t i = tid; i < total_slots; i += 256u) {
        uint32_t eid = top_ids[i];
        if (eid >= expert_start && eid < e_end) {
            sort_slots[atomicAdd(&s_cur[eid - expert_start], 1u)] = i;
        }
    }
}

/* 8-Wave TILE_M=32 Grouped Gate/Up WMMA (decodes each trellis tile ONCE for up to 32 rows!) */
template <int K_BITS>
__global__ void __launch_bounds__(256) q4_moe_wmma_gu_t32_kernel(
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
    uint16_t       *__restrict__ gu_bf16,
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
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = inter >> 4u, nt = strip * 8u + (uint32_t)wave;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    __shared__ uint32_t s_slots[32];
    __shared__ union { _Float16 xh[32][128]; float out[32][128]; } smem;
    __shared__ uint32_t s_tw[8][(K_BITS == 4) ? 1 : TW];

    if (threadIdx.x < cnt) s_slots[threadIdx.x] = sort_slots[start + threadIdx.x];
    __syncthreads();

    const uint32_t *tr = reinterpret_cast<const uint32_t *>(
        (is_up ? exp_ut : exp_gt) + (size_t)le * gu_trellis_stride
    );
    const uint16_t *suh = (is_up ? exp_usuh : exp_gsuh) + (size_t)le * K;
    const Q4Exl3LaneWin<K_BITS> win(lane);
    const bool has_hi = (cnt > 16u);
    const bool mv0 = ((uint32_t)lane16 < cnt);
    const bool mv1 = ((uint32_t)(16 + lane16) < cnt);

    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_blk = 0u; k_blk < K; k_blk += 128u) {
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
            for (int j = 0; j < 4; ++j) smem.xh[lr][lane * 4 + j] = (_Float16)(v[j] * Q4_HAD_SCALE);
        }
        __syncthreads();
        const uint32_t kt0 = k_blk >> 4u;
        if constexpr (K_BITS == 4) {
            uint32_t cur[1], nxt[1];
            q4_exl3_load_reg<4>(tr + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, cur);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<4>(tr + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, nxt);
                uint32_t own[4];
                q4_exl3_decode_reg<4>(cur, win, own);
                const q4_f16x8 bv = __builtin_bit_cast(q4_f16x8, own);
                const uint32_t ko = kt_in * 16u + (uint32_t)khalf * 8u;
                const q4_f16x8 av0 = mv0 ? *reinterpret_cast<const q4_f16x8 *>(smem.xh[lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv, acc0);
                if (has_hi) {
                    const q4_f16x8 av1 = mv1 ? *reinterpret_cast<const q4_f16x8 *>(smem.xh[16 + lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv, acc1);
                }
                if (kt_in + 1u < 8u) cur[0] = nxt[0];
            }
        } else {
            uint32_t pf[2];
            uint32_t *tw_w = s_tw[wave];
            q4_exl3_load_lds<K_BITS>(tr + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, tw_w);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<K_BITS>(tr + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, pf);
                uint32_t own[4];
                q4_exl3_decode_lds<K_BITS>(tw_w, win, own);
                const q4_f16x8 bv = __builtin_bit_cast(q4_f16x8, own);
                const uint32_t ko = kt_in * 16u + (uint32_t)khalf * 8u;
                const q4_f16x8 av0 = mv0 ? *reinterpret_cast<const q4_f16x8 *>(smem.xh[lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv, acc0);
                if (has_hi) {
                    const q4_f16x8 av1 = mv1 ? *reinterpret_cast<const q4_f16x8 *>(smem.xh[16 + lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv, acc1);
                }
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
    for (int e = 0; e < 8; ++e) smem.out[row_base + e][col_base] = acc0[e];
    if (has_hi) {
#pragma unroll
        for (int e = 0; e < 8; ++e) smem.out[16 + row_base + e][col_base] = acc1[e];
    }
    __syncthreads();

    const uint16_t *svh = (is_up ? exp_usvh : exp_gsvh) + (size_t)le * inter + n0;
    const size_t half_off = is_up ? gu_half_elems : 0u;
    for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 8u) {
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

/* 8-Wave TILE_M=32 Grouped Down WMMA (decodes each trellis tile ONCE for up to 32 rows!) */
template <int K_BITS>
__global__ void __launch_bounds__(256) q4_moe_wmma_dn_t32_kernel(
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
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = D >> 4u, nt = strip * 8u + (uint32_t)wave;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    __shared__ uint32_t s_slots[32];
    __shared__ union { _Float16 mid[32][128]; float out[32][128]; } smem;
    __shared__ uint32_t s_tw[8][(K_BITS == 4) ? 1 : TW];

    if (threadIdx.x < cnt) s_slots[threadIdx.x] = sort_slots[start + threadIdx.x];
    __syncthreads();

    const uint32_t *dt = reinterpret_cast<const uint32_t *>(exp_dt + (size_t)le * dn_trellis_stride);
    const Q4Exl3LaneWin<K_BITS> win(lane);
    const bool has_hi = (cnt > 16u);
    const bool mv0 = ((uint32_t)lane16 < cnt);
    const bool mv1 = ((uint32_t)(16 + lane16) < cnt);

    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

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
                uint32_t own[4];
                q4_exl3_decode_reg<4>(cur, win, own);
                const q4_f16x8 bv = __builtin_bit_cast(q4_f16x8, own);
                const uint32_t ko = kt_in * 16u + (uint32_t)khalf * 8u;
                const q4_f16x8 av0 = mv0 ? *reinterpret_cast<const q4_f16x8 *>(smem.mid[lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv, acc0);
                if (has_hi) {
                    const q4_f16x8 av1 = mv1 ? *reinterpret_cast<const q4_f16x8 *>(smem.mid[16 + lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv, acc1);
                }
                if (kt_in + 1u < 8u) cur[0] = nxt[0];
            }
        } else {
            uint32_t pf[2];
            uint32_t *tw_w = s_tw[wave];
            q4_exl3_load_lds<K_BITS>(dt + (size_t)kt0 * k_stride_u32 + (size_t)nt * TW, lane, tw_w);
#pragma unroll
            for (uint32_t kt_in = 0u; kt_in < 8u; ++kt_in) {
                if (kt_in + 1u < 8u) q4_exl3_load_reg<K_BITS>(dt + (size_t)(kt0 + kt_in + 1u) * k_stride_u32 + (size_t)nt * TW, lane, pf);
                uint32_t own[4];
                q4_exl3_decode_lds<K_BITS>(tw_w, win, own);
                const q4_f16x8 bv = __builtin_bit_cast(q4_f16x8, own);
                const uint32_t ko = kt_in * 16u + (uint32_t)khalf * 8u;
                const q4_f16x8 av0 = mv0 ? *reinterpret_cast<const q4_f16x8 *>(smem.mid[lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv, acc0);
                if (has_hi) {
                    const q4_f16x8 av1 = mv1 ? *reinterpret_cast<const q4_f16x8 *>(smem.mid[16 + lane16] + ko) : q4_f16x8{0,0,0,0,0,0,0,0};
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv, acc1);
                }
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
    for (int e = 0; e < 8; ++e) smem.out[row_base + e][col_base] = acc0[e];
    if (has_hi) {
#pragma unroll
        for (int e = 0; e < 8; ++e) smem.out[16 + row_base + e][col_base] = acc1[e];
    }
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

#endif /* Q4_HIP_MOE_TILE32_HPP */
