/*
 * q4_hip_moe_prefill_f16.hpp — Pass 20 Software-Pipelined 128-bit LDS TILE_M=128 MoE Prefill
 * (M > 64) for RDNA4 (gfx1201):
 *   1. q4_moe_prerot_gu_kernel: vectorized 64-bit load/store fwht128(x * suh) -> xg/xu FP16.
 *   2. q4_moe_wmma_gu_fused_t128_kernel<K_BITS>: true fetch(kt+1) -> WMMA(cur) -> stash(nxt) ->
 *      q4_lds_barrier() pipeline with 128-bit uint4 trellis loads into double-buffered LDS
 *      smem.k.ws[2][16*TW] (ZERO shfl/wave-barrier overhead, 100% latency hiding!).
 *   3. q4_moe_wmma_dn_t128_kernel<K_BITS>: same 128-bit pipelined LDS trellis + BF16 down_tmp.
 *   4. q4_moe_reduce_prefill_vec_kernel<OUT_F32, DOWN_BF16>: 128-bit vectorized row reduction.
 */
#ifndef Q4_HIP_MOE_PREFILL_F16_HPP
#define Q4_HIP_MOE_PREFILL_F16_HPP

/* Included by q4_hip_moe_prefill.hpp after EXL3 primitives are defined. */

__global__ void __launch_bounds__(256) q4_moe_prerot_gu_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint16_t *__restrict__ exp_gsuh,
    const uint16_t *__restrict__ exp_usuh,
    _Float16       *__restrict__ xg_out,
    _Float16       *__restrict__ xu_out,
    uint32_t        K
) {
    typedef _Float16 q4_h4 __attribute__((ext_vector_type(4)));
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= num_tiles[0]) return;
    const uint32_t k_blk = blockIdx.x * 128u;
    const uint32_t le = tile_le[t_idx];
    const uint32_t start = tile_start[t_idx];
    const uint32_t cnt = tile_len[t_idx];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t loff = (uint32_t)(lane * 4);

    const q4_h4 gs = *reinterpret_cast<const q4_h4 *>(exp_gsuh + (size_t)le * K + k_blk + loff);
    const q4_h4 us = *reinterpret_cast<const q4_h4 *>(exp_usuh + (size_t)le * K + k_blk + loff);

    for (uint32_t lr = (uint32_t)wave; lr < cnt; lr += 8u) {
        const uint32_t s_idx = start + lr;
        const uint32_t row = sort_slots[s_idx] >> 3u;
        const uint2 xr = *reinterpret_cast<const uint2 *>(x_bf16 + (size_t)row * K + k_blk + loff);
        const float xv[4] = {
            __uint_as_float((xr.x & 0xFFFFu) << 16u), __uint_as_float(xr.x & 0xFFFF0000u),
            __uint_as_float((xr.y & 0xFFFFu) << 16u), __uint_as_float(xr.y & 0xFFFF0000u)
        };
        float vg[4] = { xv[0] * (float)gs[0], xv[1] * (float)gs[1], xv[2] * (float)gs[2], xv[3] * (float)gs[3] };
        float vu[4] = { xv[0] * (float)us[0], xv[1] * (float)us[1], xv[2] * (float)us[2], xv[3] * (float)us[3] };
        q4_fwht128(vg, lane);
        q4_fwht128(vu, lane);
        const q4_h4 og = { (_Float16)(vg[0] * Q4_HAD_SCALE), (_Float16)(vg[1] * Q4_HAD_SCALE),
                           (_Float16)(vg[2] * Q4_HAD_SCALE), (_Float16)(vg[3] * Q4_HAD_SCALE) };
        const q4_h4 ou = { (_Float16)(vu[0] * Q4_HAD_SCALE), (_Float16)(vu[1] * Q4_HAD_SCALE),
                           (_Float16)(vu[2] * Q4_HAD_SCALE), (_Float16)(vu[3] * Q4_HAD_SCALE) };
        *reinterpret_cast<q4_h4 *>(xg_out + (size_t)s_idx * K + k_blk + loff) = og;
        *reinterpret_cast<q4_h4 *>(xu_out + (size_t)s_idx * K + k_blk + loff) = ou;
    }
}

template <int K_BITS>
__global__ void __launch_bounds__(256) q4_moe_wmma_gu_fused_t128_kernel(
    const _Float16 *__restrict__ xg_in,
    const _Float16 *__restrict__ xu_in,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint8_t  *__restrict__ exp_gt,
    const uint16_t *__restrict__ exp_gsvh,
    const uint8_t  *__restrict__ exp_ut,
    const uint16_t *__restrict__ exp_usvh,
    const uint16_t *__restrict__ exp_dsuh,
    _Float16       *__restrict__ mid_xh,
    size_t          gu_trellis_stride,
    uint32_t        K,
    uint32_t        inter
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    typedef _Float16 q4_h4 __attribute__((ext_vector_type(4)));
    constexpr int TW = 8 * K_BITS;
    constexpr uint32_t kW16Vec4 = (uint32_t)(2 * TW); /* 8 tiles * TW / 4 uint32s */
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= (uint32_t)__builtin_amdgcn_readfirstlane((int)num_tiles[0])) return;

    const uint32_t strip = blockIdx.x, n0 = strip * 128u;
    const uint32_t le = (uint32_t)__builtin_amdgcn_readfirstlane((int)tile_le[t_idx]);
    const uint32_t start = (uint32_t)__builtin_amdgcn_readfirstlane((int)tile_start[t_idx]);
    const uint32_t cnt = (uint32_t)__builtin_amdgcn_readfirstlane((int)tile_len[t_idx]);
    const uint32_t m_tiles = (cnt + 15u) >> 4u;
    const bool has_hi = (cnt > 64u);
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int mat = wave >> 2;
    const int wn  = wave & 3;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = inter >> 4u, k_tiles = K >> 4u;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            _Float16 xs[2][2][128][24]; /* 24 KB */
            uint32_t ws[2][16 * TW];    /* 4..6 KB */
        } k;
        float epi[2][16][132];          /* 16.5 KB */
    } smem;

    const uint32_t *tg = reinterpret_cast<const uint32_t *>(exp_gt + (size_t)le * gu_trellis_stride) + (size_t)strip * 8u * TW;
    const uint32_t *tu = reinterpret_cast<const uint32_t *>(exp_ut + (size_t)le * gu_trellis_stride) + (size_t)strip * 8u * TW;
    const Q4Exl3LaneWin<K_BITS> win(lane);

    const uint32_t xr = tid >> 1u, xc = (tid & 1u) << 3u;
    const bool x_ok = (xr < cnt);
    const _Float16 *xg_src = xg_in + (size_t)(start + (x_ok ? xr : 0u)) * K + xc;
    const _Float16 *xu_src = xu_in + (size_t)(start + (x_ok ? xr : 0u)) * K + xc;
    const bool w_ok = (tid < 2u * kW16Vec4);
    const uint32_t wm_t = (tid >= kW16Vec4) ? 1u : 0u;
    const uint32_t woff_t = (tid - wm_t * kW16Vec4) * 4u;
    const uint32_t *w_base = (wm_t ? tu : tg) + woff_t;

    uint4 rxg = make_uint4(0u, 0u, 0u, 0u), rxu = make_uint4(0u, 0u, 0u, 0u), rw = make_uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](uint32_t kt) {
        const size_t ko = (size_t)kt * 16u;
        rxg = x_ok ? *reinterpret_cast<const uint4 *>(xg_src + ko) : make_uint4(0u, 0u, 0u, 0u);
        rxu = x_ok ? *reinterpret_cast<const uint4 *>(xu_src + ko) : make_uint4(0u, 0u, 0u, 0u);
        if (w_ok) rw = *reinterpret_cast<const uint4 *>(w_base + (size_t)kt * k_stride_u32);
    };
    auto stash = [&](uint32_t buf) {
        *reinterpret_cast<uint4 *>(smem.k.xs[buf][0][xr] + xc) = rxg;
        *reinterpret_cast<uint4 *>(smem.k.xs[buf][1][xr] + xc) = rxu;
        if (w_ok) *reinterpret_cast<uint4 *>(smem.k.ws[buf] + tid * 4u) = rw;
    };

    q4_f32x8 acc[8][2];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    fetch(0u);
    stash(0u);
    q4_lds_barrier();

    const uint32_t a_off = (uint32_t)(khalf * 8);
    const uint32_t w_off0 = (uint32_t)(mat * 8 + wn * 2) * TW;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t cur = kt & 1u;
        if (kt + 1u < k_tiles) fetch(kt + 1u);

        uint32_t own0[4], own1[4];
        q4_exl3_decode_lds<K_BITS>(smem.k.ws[cur] + w_off0, win, own0);
        q4_exl3_decode_lds<K_BITS>(smem.k.ws[cur] + w_off0 + TW, win, own1);
        const q4_f16x8 bv0 = __builtin_bit_cast(q4_f16x8, own0);
        const q4_f16x8 bv1 = __builtin_bit_cast(q4_f16x8, own1);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if ((uint32_t)mt < m_tiles) {
                const q4_f16x8 av = *reinterpret_cast<const q4_f16x8 *>(smem.k.xs[cur][mat][mt * 16 + lane16] + a_off);
                acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv0, acc[mt][0]);
                acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv1, acc[mt][1]);
            }
        }
        if (has_hi) {
#pragma unroll
            for (int mt = 4; mt < 8; ++mt) {
                if ((uint32_t)mt < m_tiles) {
                    const q4_f16x8 av = *reinterpret_cast<const q4_f16x8 *>(smem.k.xs[cur][mat][mt * 16 + lane16] + a_off);
                    acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv0, acc[mt][0]);
                    acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv1, acc[mt][1]);
                }
            }
        }
        if (kt + 1u < k_tiles) {
            stash(cur ^ 1u);
            q4_lds_barrier();
        }
    }
    q4_lds_barrier();

    const uint32_t loff = (uint32_t)(lane * 4);
    const q4_h4 gsv = *reinterpret_cast<const q4_h4 *>(exp_gsvh + (size_t)le * inter + n0 + loff);
    const q4_h4 usv = *reinterpret_cast<const q4_h4 *>(exp_usvh + (size_t)le * inter + n0 + loff);
    const q4_h4 dsu = *reinterpret_cast<const q4_h4 *>(exp_dsuh + (size_t)le * inter + n0 + loff);
    const int row_base = khalf * 8;
    const int col_base = wn * 32 + lane16;

#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const uint32_t m_off = (uint32_t)(mt * 16);
        if (m_off >= cnt) break;
        if (mt > 0) q4_lds_barrier();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int e = 0; e < 8; ++e) smem.epi[mat][row_base + e][col_base + u * 16] = acc[mt][u][e];
        }
        q4_lds_barrier();
        for (uint32_t lr_in = (uint32_t)wave; lr_in < 16u; lr_in += 8u) {
            const uint32_t lr = m_off + lr_in;
            if (lr >= cnt) break;
            const float4 ug = *reinterpret_cast<const float4 *>(&smem.epi[0][lr_in][loff]);
            const float4 uu = *reinterpret_cast<const float4 *>(&smem.epi[1][lr_in][loff]);
            float vg[4] = { ug.x, ug.y, ug.z, ug.w };
            float vu[4] = { uu.x, uu.y, uu.z, uu.w };
            q4_fwht128(vg, lane);
            q4_fwht128(vu, lane);
            float vm[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = q4_round_bf16((vg[j] * Q4_HAD_SCALE) * (float)gsv[j]);
                const float uv = q4_round_bf16((vu[j] * Q4_HAD_SCALE) * (float)usv[j]);
                vm[j] = q4_round_bf16(q4_silu(gv) * uv) * (float)dsu[j];
            }
            q4_fwht128(vm, lane);
            const q4_h4 om = { (_Float16)(vm[0] * Q4_HAD_SCALE), (_Float16)(vm[1] * Q4_HAD_SCALE),
                               (_Float16)(vm[2] * Q4_HAD_SCALE), (_Float16)(vm[3] * Q4_HAD_SCALE) };
            *reinterpret_cast<q4_h4 *>(mid_xh + (size_t)(start + lr) * inter + n0 + loff) = om;
        }
    }
#else
    (void)xg_in; (void)xu_in; (void)tile_le; (void)tile_start; (void)tile_len; (void)num_tiles;
    (void)exp_gt; (void)exp_gsvh; (void)exp_ut; (void)exp_usvh; (void)exp_dsuh;
    (void)mid_xh; (void)gu_trellis_stride; (void)K; (void)inter;
#endif
}

template <int K_BITS>
__global__ void __launch_bounds__(256) q4_moe_wmma_dn_t128_kernel(
    const _Float16 *__restrict__ mid_xh,
    const float    *__restrict__ top_w,
    const uint32_t *__restrict__ sort_slots,
    const uint32_t *__restrict__ tile_le,
    const uint32_t *__restrict__ tile_start,
    const uint32_t *__restrict__ tile_len,
    const uint32_t *__restrict__ num_tiles,
    const uint8_t  *__restrict__ exp_dt,
    const uint16_t *__restrict__ exp_dsvh,
    uint16_t       *__restrict__ down_tmp_bf16,
    size_t          dn_trellis_stride,
    uint32_t        inter,
    uint32_t        D
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    typedef _Float16 q4_h4 __attribute__((ext_vector_type(4)));
    constexpr int TW = 8 * K_BITS;
    constexpr uint32_t kW8Vec4 = (uint32_t)(2 * TW);
    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= (uint32_t)__builtin_amdgcn_readfirstlane((int)num_tiles[0])) return;

    const uint32_t strip = blockIdx.x, n0 = strip * 128u;
    const uint32_t le = (uint32_t)__builtin_amdgcn_readfirstlane((int)tile_le[t_idx]);
    const uint32_t start = (uint32_t)__builtin_amdgcn_readfirstlane((int)tile_start[t_idx]);
    const uint32_t cnt = (uint32_t)__builtin_amdgcn_readfirstlane((int)tile_len[t_idx]);
    const uint32_t m_tiles = (cnt + 15u) >> 4u;
    const bool has_hi = (cnt > 64u);
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = D >> 4u, k_tiles = inter >> 4u;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            _Float16 xs[2][128][24]; /* 12 KB */
            uint32_t ws[2][8 * TW];  /* 2..3 KB */
        } k;
        struct {
            float    epi[16][132];   /* 8.5 KB */
            uint32_t slots[128];     /* 0.5 KB */
        } e;
    } smem;

    const uint32_t *dt = reinterpret_cast<const uint32_t *>(exp_dt + (size_t)le * dn_trellis_stride) + (size_t)strip * 8u * TW;
    const Q4Exl3LaneWin<K_BITS> win(lane);

    const uint32_t xr = tid >> 1u, xc = (tid & 1u) << 3u;
    const bool x_ok = (xr < cnt);
    const _Float16 *xd_src = mid_xh + (size_t)(start + (x_ok ? xr : 0u)) * inter + xc;
    const bool w_ok = (tid < kW8Vec4);
    const uint32_t *w_base = dt + tid * 4u;

    uint4 rxd = make_uint4(0u, 0u, 0u, 0u), rw = make_uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](uint32_t kt) {
        rxd = x_ok ? *reinterpret_cast<const uint4 *>(xd_src + (size_t)kt * 16u) : make_uint4(0u, 0u, 0u, 0u);
        if (w_ok) rw = *reinterpret_cast<const uint4 *>(w_base + (size_t)kt * k_stride_u32);
    };
    auto stash = [&](uint32_t buf) {
        *reinterpret_cast<uint4 *>(smem.k.xs[buf][xr] + xc) = rxd;
        if (w_ok) *reinterpret_cast<uint4 *>(smem.k.ws[buf] + tid * 4u) = rw;
    };

    q4_f32x8 acc[8];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(0u);
    stash(0u);
    q4_lds_barrier();

    const uint32_t a_off = (uint32_t)(khalf * 8);
    const uint32_t w_off = (uint32_t)(wave * TW);
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t cur = kt & 1u;
        if (kt + 1u < k_tiles) fetch(kt + 1u);

        uint32_t own[4];
        q4_exl3_decode_lds<K_BITS>(smem.k.ws[cur] + w_off, win, own);
        const q4_f16x8 bv = __builtin_bit_cast(q4_f16x8, own);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if ((uint32_t)mt < m_tiles) {
                const q4_f16x8 av = *reinterpret_cast<const q4_f16x8 *>(smem.k.xs[cur][mt * 16 + lane16] + a_off);
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[mt]);
            }
        }
        if (has_hi) {
#pragma unroll
            for (int mt = 4; mt < 8; ++mt) {
                if ((uint32_t)mt < m_tiles) {
                    const q4_f16x8 av = *reinterpret_cast<const q4_f16x8 *>(smem.k.xs[cur][mt * 16 + lane16] + a_off);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[mt]);
                }
            }
        }
        if (kt + 1u < k_tiles) {
            stash(cur ^ 1u);
            q4_lds_barrier();
        }
    }
    q4_lds_barrier();

    if (tid < cnt) smem.e.slots[tid] = sort_slots[start + tid];
    const uint32_t loff = (uint32_t)(lane * 4);
    const q4_h4 dsv = *reinterpret_cast<const q4_h4 *>(exp_dsvh + (size_t)le * D + n0 + loff);
    const int row_base = khalf * 8;
    const int col_base = wave * 16 + lane16;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const uint32_t m_off = (uint32_t)(mt * 16);
        if (m_off >= cnt) break;
        if (mt > 0) q4_lds_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) smem.e.epi[row_base + e][col_base] = acc[mt][e];
        q4_lds_barrier();
        for (uint32_t lr_in = (uint32_t)wave; lr_in < 16u; lr_in += 8u) {
            const uint32_t lr = m_off + lr_in;
            if (lr >= cnt) break;
            const uint32_t sl = smem.e.slots[lr];
            const float rw_s = top_w[sl];
            const float4 u4 = *reinterpret_cast<const float4 *>(&smem.e.epi[lr_in][loff]);
            float v[4] = { u4.x, u4.y, u4.z, u4.w };
            q4_fwht128(v, lane);
            uint16_t bo[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) bo[j] = q4_f32_to_bf16(rw_s * ((v[j] * Q4_HAD_SCALE) * (float)dsv[j]));
            *reinterpret_cast<uint64_t *>(down_tmp_bf16 + (size_t)sl * D + n0 + loff) =
                *reinterpret_cast<const uint64_t *>(bo);
        }
    }
#else
    (void)mid_xh; (void)top_w; (void)sort_slots; (void)tile_le; (void)tile_start; (void)tile_len;
    (void)num_tiles; (void)exp_dt; (void)exp_dsvh; (void)down_tmp_bf16; (void)dn_trellis_stride; (void)inter; (void)D;
#endif
}

template <int OUT_F32, int DOWN_BF16>
__global__ void __launch_bounds__(256) q4_moe_reduce_prefill_vec_kernel(
    const void     *__restrict__ down_tmp,
    const uint32_t *__restrict__ top_ids,
    const float    *__restrict__ sh_out_f32,
    const float    *__restrict__ sh_gate_f32,
    void           *__restrict__ y_out,
    uint32_t        D,
    uint32_t        expert_start,
    uint32_t        expert_count
) {
    __shared__ uint8_t s_ok[8];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        const uint32_t eid = top_ids[(size_t)r * 8u + tid];
        s_ok[tid] = (eid >= expert_start && eid < (expert_start + expert_count)) ? 1u : 0u;
    }
    q4_lds_barrier();

    const float sg = q4_sigmoid(sh_gate_f32[r]);
    const uint32_t e_base = r * 8u;
    for (uint32_t d0 = tid * 8u; d0 < D; d0 += 2048u) {
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (s_ok[k]) {
                if constexpr (DOWN_BF16) {
                    const uint4 br = *reinterpret_cast<const uint4 *>(
                        static_cast<const uint16_t *>(down_tmp) + (size_t)(e_base + k) * D + d0
                    );
                    const uint16_t *bp = reinterpret_cast<const uint16_t *>(&br);
#pragma unroll
                    for (int j = 0; j < 8; ++j) a[j] += q4_bf16_to_f32(bp[j]);
                } else {
                    const float *dp = static_cast<const float *>(down_tmp) + (size_t)(e_base + k) * D + d0;
                    const float4 v0 = *reinterpret_cast<const float4 *>(dp);
                    const float4 v1 = *reinterpret_cast<const float4 *>(dp + 4u);
                    a[0] += v0.x; a[1] += v0.y; a[2] += v0.z; a[3] += v0.w;
                    a[4] += v1.x; a[5] += v1.y; a[6] += v1.z; a[7] += v1.w;
                }
            }
        }
        const float *sp = sh_out_f32 + (size_t)r * D + d0;
        const float4 sh0 = *reinterpret_cast<const float4 *>(sp);
        const float4 sh1 = *reinterpret_cast<const float4 *>(sp + 4u);
        const float o[8] = {
            fmaf(sg, sh0.x, a[0]), fmaf(sg, sh0.y, a[1]),
            fmaf(sg, sh0.z, a[2]), fmaf(sg, sh0.w, a[3]),
            fmaf(sg, sh1.x, a[4]), fmaf(sg, sh1.y, a[5]),
            fmaf(sg, sh1.z, a[6]), fmaf(sg, sh1.w, a[7])
        };
        if constexpr (OUT_F32) {
            float *yp = static_cast<float *>(y_out) + (size_t)r * D + d0;
            *reinterpret_cast<float4 *>(yp) = make_float4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<float4 *>(yp + 4u) = make_float4(o[4], o[5], o[6], o[7]);
        } else {
            uint16_t yo[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) yo[j] = q4_f32_to_bf16(o[j]);
            *reinterpret_cast<uint4 *>(static_cast<uint16_t *>(y_out) + (size_t)r * D + d0) =
                *reinterpret_cast<const uint4 *>(yo);
        }
    }
}

/* Pass 23 1x-HBM-Read BM=32 BN=256 BK=64 FP16 WMMA Router + Shared Gate (M >= 128, no Split-K!). */
template <int IS_F16>
__global__ void __launch_bounds__(256, 2) q4_moe_router_shgate_prefill_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ router_w,
    const uint16_t *__restrict__ shgate_w,
    float          *__restrict__ logits_out, /* [M, 256] F32 */
    float          *__restrict__ shgate_out, /* [M] F32 */
    uint32_t        M,
    uint32_t        K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t m0 = blockIdx.x * 32u;
    if (m0 >= M) return;
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int wm = wave >> 2, wn = wave & 3;
    const int lane16 = lane & 15, khalf = lane >> 4;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][32][64]; /* 8 KB XOR-swizzled */

    const uint32_t lr = tid >> 3u;
    const uint32_t c8 = tid & 7u;
    const uint32_t sw = c8 ^ (lr & 7u);
    const bool lv = (m0 + lr < M);
    const uint16_t *lxp = lv ? (x_bf16 + (size_t)(m0 + lr) * K + (c8 << 3u)) : nullptr;

    q4_dense_f16x8 rx = lv ? q4_load_bf16x8_as_f16x8(lxp) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
    *reinterpret_cast<q4_dense_f16x8 *>(s_x[0][lr] + (sw << 3u)) = rx;
    q4_lds_barrier();

    q4_f32x8 acc[4] = {
        {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},
        {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}
    };
    float acc_sh = 0.f;
    const uint32_t r_off = (uint32_t)(wm * 16 + lane16);
    const uint32_t rsw = (uint32_t)(lane16 & 7);
    const uint32_t col0 = (uint32_t)(wn * 64 + lane16);
    const uint32_t n64 = K >> 6u;

    for (uint32_t s = 0u; s < n64; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n64) {
            rx = lv ? q4_load_bf16x8_as_f16x8(lxp + ((size_t)(s + 1u) << 6u)) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
        }
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t c8_s = (sub * 2u + (uint32_t)khalf) ^ rsw;
            const q4_dense_f16x8 av = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off] + (c8_s << 3u));
            const size_t ko = ((size_t)s << 6u) + sub * 16u + (uint32_t)(khalf * 8);
            if (wn == 0) {
                const uint16_t *sp = shgate_w + ko;
                q4_dense_f16x8 sv;
                if constexpr (IS_F16) sv = *reinterpret_cast<const q4_dense_f16x8 *>(sp);
                else sv = q4_load_bf16x8_as_f16x8(sp);
                const uint4 au = __builtin_bit_cast(uint4, av), su = __builtin_bit_cast(uint4, sv);
                acc_sh = q4_fdot2(su.x, au.x, acc_sh); acc_sh = q4_fdot2(su.y, au.y, acc_sh);
                acc_sh = q4_fdot2(su.z, au.z, acc_sh); acc_sh = q4_fdot2(su.w, au.w, acc_sh);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint16_t *wp = router_w + (size_t)(col0 + (uint32_t)(t * 16)) * K + ko;
                q4_dense_f16x8 bv;
                if constexpr (IS_F16) bv = *reinterpret_cast<const q4_dense_f16x8 *>(wp);
                else bv = q4_load_bf16x8_as_f16x8(wp);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[t]);
            }
        }
        if (s + 1u < n64) {
            *reinterpret_cast<q4_dense_f16x8 *>(s_x[cur ^ 1u][lr] + (sw << 3u)) = rx;
            q4_lds_barrier();
        }
    }

    const uint32_t r_base = m0 + (uint32_t)(wm * 16 + khalf * 8);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t col = col0 + (uint32_t)(t * 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t gr = r_base + (uint32_t)e;
            if (gr < M) logits_out[(size_t)gr * 256u + col] = acc[t][e];
        }
    }
    if (wn == 0) {
        const float si = acc_sh + q4_halfwave_partner(acc_sh);
        const uint32_t gr = m0 + (uint32_t)(wm * 16 + lane16);
        if (khalf == 0 && gr < M) shgate_out[gr] = si;
    }
#else
    (void)x_bf16; (void)router_w; (void)shgate_w; (void)logits_out; (void)shgate_out; (void)M; (void)K;
#endif
}

#endif /* Q4_HIP_MOE_PREFILL_F16_HPP */
