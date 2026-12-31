/*
 * q4_tp2_w128_prefill_rs.hpp — Fused W128 INT8 Prefill GEMM + Coalesced INT8-g16 BF16-scale
 * Sequence-Parallel PCIe Reduce-Scatter Push (for attention out_proj / o_proj) and load-time
 * Q4_PROJ_INT8_W32_TILED -> Q4_TP2_PROJ_INT8_W128 converter (for PLE kv_proj).
 * Included by q4_tp2_w128_prefill.hpp.
 */
#ifndef Q4_TP2_W128_PREFILL_RS_HPP
#define Q4_TP2_W128_PREFILL_RS_HPP

struct Q4Tp2W128PrefillRs {
    uint16_t *peer_recv_base;
    uint32_t *peer_flag;
    uint32_t *local_flag;
    uint32_t *dev_epoch;
    uint32_t *dev_block_done;
    uint32_t  rank;
    size_t    slot_u16;
};

static __device__ __forceinline__ uint32_t q4_tp2_w128_rs_pack4(
    float a, float b, float c, float d, float inv
) {
    const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static __device__ __forceinline__ void q4_tp2_w128_rs_emit_row(
    q4_tp2_p128_f32x4 u4, uint32_t g_row, uint32_t nb_cur, uint32_t N,
    uint32_t peer_r0, uint32_t half_M, float *local_out_f32,
    uint4 *dst_q, uint4 *dst_sc, int lane
) {
    if (g_row >= peer_r0 && g_row < peer_r0 + half_M) {
        const uint32_t pr = g_row - peer_r0;
        const size_t elem_base = (size_t)pr * N + (size_t)nb_cur * 128u;
        float am = fmaxf(fmaxf(fabsf(u4[0]), fabsf(u4[1])), fmaxf(fabsf(u4[2]), fabsf(u4[3])));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        const uint16_t sc_b = q4_f32_to_bf16(am * (1.0f / 127.0f) * 1.004f);
        const float sc_q = q4_bf16_to_f32(sc_b);
        const float inv = (sc_q > 0.0f) ? __builtin_amdgcn_rcpf(sc_q) : 0.0f;
        const uint32_t q0 = q4_tp2_w128_rs_pack4(u4[0], u4[1], u4[2], u4[3], inv);
        const uint32_t q1 = __shfl_down(q0, 1, 32);
        const uint32_t q2 = __shfl_down(q0, 2, 32);
        const uint32_t q3 = __shfl_down(q0, 3, 32);
        if ((lane & 3) == 0) {
            dst_q[(elem_base >> 4u) + (uint32_t)(lane >> 2)] = make_uint4(q0, q1, q2, q3);
        }
        const uint32_t s32 = (uint32_t)sc_b;
        const uint32_t p0 = s32 | (__shfl_down(s32, 4, 32) << 16u);
        const uint32_t p1 = __shfl_down(p0, 8, 32);
        const uint32_t p2 = __shfl_down(p0, 16, 32);
        const uint32_t p3 = __shfl_down(p1, 16, 32);
        if (lane == 0) dst_sc[elem_base >> 7u] = make_uint4(p0, p1, p2, p3);
    } else {
        __builtin_nontemporal_store(
            u4,
            reinterpret_cast<q4_tp2_p128_f32x4 *>(
                local_out_f32 + (size_t)g_row * N + (size_t)nb_cur * 128u + (uint32_t)(4 * lane)
            )
        );
    }
}

static __device__ __forceinline__ uint32_t q4_tp2_w128_rs_peer_y_cnt(
    uint32_t rank, uint32_t half_M, uint32_t gy
) {
    return (rank == 0u) ? (gy - (half_M >> 8u)) : ((half_M + 255u) >> 8u);
}

static __device__ __forceinline__ uint32_t q4_tp2_w128_rs_map_by(
    uint32_t by_raw, uint32_t rank, uint32_t half_M, uint32_t gy
) {
    const uint32_t p_y0 = (rank == 0u) ? (half_M >> 8u) : 0u;
    const uint32_t peer_y = q4_tp2_w128_rs_peer_y_cnt(rank, half_M, gy);
    const uint32_t local_y = gy - peer_y;
    const uint32_t l_y0 = (rank == 0u) ? 0u : peer_y;
    if (local_y == 0u) return by_raw;
    const uint32_t n_tri = ((peer_y >> 1u) < local_y) ? (peer_y >> 1u) : local_y;
    const uint32_t tri_end = 3u * n_tri;
    if (by_raw < tri_end) {
        const uint32_t g = by_raw / 3u, r = by_raw - 3u * g;
        return (r < 2u) ? (p_y0 + 2u * g + r) : (l_y0 + g);
    }
    const uint32_t rem_p = peer_y - 2u * n_tri;
    if (by_raw < tri_end + rem_p) return p_y0 + 2u * n_tri + (by_raw - tri_end);
    return l_y0 + n_tri + (by_raw - tri_end - rem_p);
}

static __device__ __forceinline__ void q4_tp2_w128_rs_sync(
    const Q4Tp2W128PrefillRs &rs, uint32_t ep, uint32_t row0, uint32_t cnt,
    uint32_t peer_r0, uint32_t half_M, uint32_t total_wgs
) {
    const bool tile_has_peer = (row0 + cnt > peer_r0) && (row0 < peer_r0 + half_M);
    const uint32_t peer_y = q4_tp2_w128_rs_peer_y_cnt(rs.rank, half_M, gridDim.y);
    const bool early_sig = (peer_y < gridDim.y);
    if (tile_has_peer) __threadfence_system();
    if (early_sig && tile_has_peer) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t peer_wgs = gridDim.x * peer_y;
            if (__scoped_atomic_fetch_add(rs.dev_block_done + 5u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
                == peer_wgs - 1u) {
                __scoped_atomic_store_n(rs.dev_block_done + 5u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(rs.peer_flag, ep, __ATOMIC_RELEASE);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(rs.dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
            == total_wgs - 1u) {
            __scoped_atomic_store_n(rs.dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(rs.dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            if (!early_sig) __atomic_store_n(rs.peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(rs.local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
}

/* Fused 256x256 BK=64 W128 iu8 WMMA + INT8-g16 PCIe RS push (peer-half tiles scheduled first!). */
__global__ void Q4_TP2_W128_LB512 q4_tp2_w128_rs_256x256_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    float *__restrict__ local_out_f32, Q4Tp2W128PrefillRs rs,
    uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][32][132]; float xsc[256]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const uint32_t ep = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(rs.dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u);

    uint32_t bx, by_raw;
    q4_band_tile(bx, by_raw);
    const uint32_t half_M = M >> 1u;
    const uint32_t peer_r0 = (1u - rs.rank) * half_M;
    const uint32_t by = q4_tp2_w128_rs_map_by(by_raw, rs.rank, half_M, gridDim.y);
    const uint32_t nb_m = N >> 7u, nb0 = bx * 2u;
    const bool has_nb1 = (nb0 + 1u < nb_m);
    const uint32_t nb1 = has_nb1 ? (nb0 + 1u) : nb0;
    const uint32_t row0 = by * 256u;
    const uint32_t cnt = (M - row0 < 256u) ? (M - row0) : 256u;

    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 2, wn = wave & 3;
    const uint32_t n_k32 = K >> 5u;

    const int a_row = tid >> 1, a_half = tid & 1;
    const int8_t *x_tile = x_q + (size_t)row0 * K;
    const size_t x_off = (size_t)((a_row < (int)cnt) ? (uint32_t)a_row : (cnt - 1u)) * K + (size_t)(a_half * 16);
    const int b_nb_sel = tid >> 8, b_t = tid & 255;
    const uint4 *w_base = w_tiled + ((size_t)((b_nb_sel ? nb1 : nb0) * 8u + (uint32_t)(b_t >> 5)) * n_k32) * 32u + (b_t & 31);

    uint4 rx{}, rw{};
    auto fetch32 = [&](uint32_t k32) __attribute__((always_inline)) {
        rx = *reinterpret_cast<const uint4 *>(x_tile + x_off + (size_t)k32 * 32u);
        rw = w_base[(size_t)k32 * 32u];
    };
    auto stash32 = [&](int buf, int s) __attribute__((always_inline)) {
        *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 0) + a_half * 8) = make_uint2(rx.x, rx.y);
        *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 1) + a_half * 8) = make_uint2(rx.z, rx.w);
        *reinterpret_cast<uint4 *>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
    };

    q4_tp2_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int a_lane = q4_tp2_w128_a_off(wm * 64 + l15, h);
    const int b_nb_w = wn >> 1, b_lane_lds = (((wn & 1) * 4) * 32 + lane) * 4;
    auto compute_sub = [&](int buf, int s) __attribute__((always_inline)) {
        q4_tp2_w128_wmma_4x4(sm.k.xs[buf][s] + a_lane, sm.k.ws[buf][s][b_nb_w] + b_lane_lds, acc);
    };

    fetch32(0u); stash32(0, 0);
    fetch32(1u); stash32(0, 1);
    q4_lds_barrier();
    for (uint32_t k32 = 0u; k32 < n_k32; k32 += 4u) {
        if (k32 + 2u < n_k32) fetch32(k32 + 2u);
        compute_sub(0, 0);
        if (k32 + 2u < n_k32) { stash32(1, 0); fetch32(k32 + 3u); }
        compute_sub(0, 1);
        if (k32 + 2u < n_k32) {
            stash32(1, 1); q4_lds_barrier();
            if (k32 + 4u < n_k32) fetch32(k32 + 4u);
            compute_sub(1, 0);
            if (k32 + 4u < n_k32) { stash32(0, 0); fetch32(k32 + 5u); }
            compute_sub(1, 1);
            if (k32 + 4u < n_k32) { stash32(0, 1); q4_lds_barrier(); }
        }
    }
    q4_lds_barrier();

    if (tid < 256) sm.e.xsc[tid] = ((uint32_t)tid < cnt) ? x_sc[row0 + (uint32_t)tid] : 0.f;
    float wsc[4];
    const uint32_t wsc_base = ((b_nb_w ? nb1 : nb0) * 128u) + (uint32_t)((wn & 1) * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);
    q4_lds_barrier();

    uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(rs.peer_recv_base + (size_t)(ep & 1u) * rs.slot_u16);
    uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
    uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + rs.slot_u16);

    const int e_nb_sel = wave >> 3, e_w8 = wave & 7;
    const uint32_t nb_cur = e_nb_sel ? nb1 : nb0;
#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if ((uint32_t)(half_wm * 128) >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if ((uint32_t)(half_wm * 128 + 16 * ti) >= cnt) break;
            if (half_wm > 0 || ti > 0) q4_lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xs = sm.e.xsc[wm * 64 + 16 * ti + 8 * h + r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = (wn & 1) * 64 + j * 16 + l15;
                        sm.e.epi[b_nb_w][rbase + r][col] = (float)acc[ti][j][r] * (xs * wsc[j]);
                    }
                }
            }
            q4_lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 4; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const uint32_t row = (uint32_t)((half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15));
                    if (row < cnt) {
                        const q4_tp2_p128_f32x4 u4 =
                            *reinterpret_cast<const q4_tp2_p128_f32x4 *>(&sm.e.epi[e_nb_sel][rloc][4 * lane]);
                        q4_tp2_w128_rs_emit_row(
                            u4, row0 + row, nb_cur, N, peer_r0, half_M, local_out_f32, dst_q, dst_sc, lane
                        );
                    }
                }
            }
        }
    }
    q4_tp2_w128_rs_sync(rs, ep, row0, cnt, peer_r0, half_M, gridDim.x * gridDim.y);
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)local_out_f32; (void)rs; (void)M; (void)K; (void)N;
#endif
}

/* Fused 256x128 BK=32 W128 iu8 WMMA + INT8-g16 PCIe RS push (for M=256..511 even). */
__global__ void Q4_TP2_W128_LB256 q4_tp2_w128_rs_256x128_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    float *__restrict__ local_out_f32, Q4Tp2W128PrefillRs rs,
    uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][256 * 32]; uint32_t ws[2][1024]; } k;
        struct { float epi[32][132]; float xsc[256]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const uint32_t ep = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(rs.dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u);

    uint32_t nb, by_raw;
    q4_band_tile(nb, by_raw);
    const uint32_t half_M = M >> 1u;
    const uint32_t peer_r0 = (1u - rs.rank) * half_M;
    const uint32_t by = q4_tp2_w128_rs_map_by(by_raw, rs.rank, half_M, gridDim.y);
    const uint32_t row0 = by * 256u;
    const uint32_t cnt = (M - row0 < 256u) ? (M - row0) : 256u;

    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 1, wn = wave & 1;
    const uint32_t n_k32 = K >> 5u;

    const int8_t *x_tile = x_q + (size_t)row0 * K;
    const size_t x_off = (size_t)((tid < (int)cnt) ? (uint32_t)tid : (cnt - 1u)) * K;
    const uint4 *w_base = w_tiled + ((size_t)(nb * 8u + (uint32_t)(tid >> 5)) * n_k32) * 32u + (tid & 31);

    uint4 rx0{}, rx1{}, rw{};
    auto fetch_step = [&](uint32_t k32) __attribute__((always_inline)) {
        const int8_t *xc = x_tile + x_off + (size_t)k32 * 32u;
        rx0 = *reinterpret_cast<const uint4 *>(xc);
        rx1 = *reinterpret_cast<const uint4 *>(xc + 16);
        rw = w_base[(size_t)k32 * 32u];
    };
    auto stash_step = [&](int buf) __attribute__((always_inline)) {
        *reinterpret_cast<uint4 *>(sm.k.xs[buf] + q4_tp2_w128_a_off(tid, 0)) = make_uint4(rx0.x, rx0.y, rx1.x, rx1.y);
        *reinterpret_cast<uint4 *>(sm.k.xs[buf] + q4_tp2_w128_a_off(tid, 1)) = make_uint4(rx0.z, rx0.w, rx1.z, rx1.w);
        *reinterpret_cast<uint4 *>(sm.k.ws[buf] + tid * 4) = rw;
    };

    q4_tp2_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int a_lane = q4_tp2_w128_a_off(wm * 64 + l15, h);
    const int b_lane_lds = ((wn * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) __attribute__((always_inline)) {
        q4_tp2_w128_wmma_4x4(sm.k.xs[buf] + a_lane, sm.k.ws[buf] + b_lane_lds, acc);
    };

    fetch_step(0u); stash_step(0); q4_lds_barrier();
    for (uint32_t k32 = 0u; k32 < n_k32; k32 += 2u) {
        fetch_step(k32 + 1u);
        compute_buf(0);
        stash_step(1); q4_lds_barrier();
        if (k32 + 2u < n_k32) fetch_step(k32 + 2u);
        compute_buf(1);
        if (k32 + 2u < n_k32) { stash_step(0); q4_lds_barrier(); }
    }
    q4_lds_barrier();

    sm.e.xsc[tid] = (tid < (int)cnt) ? x_sc[row0 + (uint32_t)tid] : 0.f;
    float wsc[4];
    const uint32_t wsc_base = nb * 128u + (uint32_t)(wn * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);
    q4_lds_barrier();

    uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(rs.peer_recv_base + (size_t)(ep & 1u) * rs.slot_u16);
    uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
    uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + rs.slot_u16);

#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if ((uint32_t)(half_wm * 128) >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if ((uint32_t)(half_wm * 128 + 16 * ti) >= cnt) break;
            if (half_wm > 0 || ti > 0) q4_lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xs = sm.e.xsc[wm * 64 + 16 * ti + 8 * h + r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = wn * 64 + j * 16 + l15;
                        sm.e.epi[rbase + r][col] = (float)acc[ti][j][r] * (xs * wsc[j]);
                    }
                }
            }
            q4_lds_barrier();
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int rloc = wave + 8 * p;
                const uint32_t row = (uint32_t)((half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15));
                if (row < cnt) {
                    const q4_tp2_p128_f32x4 u4 =
                        *reinterpret_cast<const q4_tp2_p128_f32x4 *>(&sm.e.epi[rloc][4 * lane]);
                    q4_tp2_w128_rs_emit_row(
                        u4, row0 + row, nb, N, peer_r0, half_M, local_out_f32, dst_q, dst_sc, lane
                    );
                }
            }
        }
    }
    q4_tp2_w128_rs_sync(rs, ep, row0, cnt, peer_r0, half_M, gridDim.x * gridDim.y);
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)local_out_f32; (void)rs; (void)M; (void)K; (void)N;
#endif
}

#include "q4_tp2_p6_pf_w128_rs.hpp"

static inline int q4_tp2_w128_prefill_rs_dispatch(
    const uint16_t *x_bf16, const int8_t *pre_xq, const float *pre_xsc,
    const Q4DevProj *p, float *local_out_f32, const Q4Tp2W128PrefillRs &rs,
    uint32_t M, Q4W10Scratch *sc, hipStream_t stream
) {
    if (M < 256u || (M & 1u) != 0u || p == nullptr || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = p->K, N = p->N;
    if ((K & 127u) != 0u || (N & 127u) != 0u) return 0;
    const int8_t *x_q = pre_xq;
    const float *x_sc = pre_xsc;
    if (x_q == nullptr || x_sc == nullptr) {
        const size_t q_bytes = ((size_t)M * K + 255u) & ~size_t(255u);
        const size_t sc_bytes = ((size_t)M * sizeof(float) + 255u) & ~size_t(255u);
        if (q_bytes + sc_bytes > sc->arena_bytes) return 0;
        int8_t *aq = reinterpret_cast<int8_t *>(sc->arena);
        float *asc = reinterpret_cast<float *>(sc->arena + q_bytes);
        q4_tp2_launch_quant_x_w128(x_bf16, aq, asc, M, K, stream);
        x_q = aq; x_sc = asc;
    }
    const uint32_t nb_m = N >> 7u, pairs = (nb_m + 1u) >> 1u, my = (M + 255u) >> 8u;
    const uint32_t half_M = M >> 1u, half_y = (half_M + 255u) >> 8u;
    if (half_y >= 8u && pairs * 8u >= 64u) {
        if ((half_M & 255u) == 0u)
            q4_tp2_w128_rs_256x256_persist_k<true><<<dim3(pairs, 8u), 512, 0, stream>>>(
                x_q, x_sc, (const uint4 *)p->w, (const uint16_t *)p->suh, local_out_f32, rs, M, K, N);
        else
            q4_tp2_w128_rs_256x256_persist_k<false><<<dim3(pairs, 8u), 512, 0, stream>>>(
                x_q, x_sc, (const uint4 *)p->w, (const uint16_t *)p->suh, local_out_f32, rs, M, K, N);
    } else if (M >= 512u && pairs * my >= 64u)
        q4_tp2_w128_rs_256x256_k<<<dim3(pairs, my), 512, 0, stream>>>(
            x_q, x_sc, (const uint4 *)p->w, (const uint16_t *)p->suh, local_out_f32, rs, M, K, N);
    else
        q4_tp2_w128_rs_256x128_k<<<dim3(nb_m, my), 256, 0, stream>>>(
            x_q, x_sc, (const uint4 *)p->w, (const uint16_t *)p->suh, local_out_f32, rs, M, K, N);
    return 1;
}

/* Dequantize Q4_PROJ_INT8_W32_TILED [n_base..n_base+cur_n, K] -> F32 w_tmp[cur_n, K]. */
__global__ void __launch_bounds__(32) q4_tp2_tiled_i8_w32_deq_k(
    const uint64_t *__restrict__ src_w, const uint16_t *__restrict__ src_sc,
    float *__restrict__ w_tmp, uint32_t n_base, uint32_t K
) {
    const uint32_t nt_loc = blockIdx.x, nt_glob = (n_base >> 4u) + nt_loc;
    const uint32_t kg = blockIdx.y, ng = K >> 5u;
    const uint32_t lane = threadIdx.x, lane16 = lane & 15u, khalf = lane >> 4u;
    const size_t tg = (size_t)nt_glob * ng + kg;
    const float s = q4_f16_to_f32(src_sc[tg * 16u + lane16]);
    const uint32_t row_loc = nt_loc * 16u + lane16;
#pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint64_t r = src_w[(tg * 2u + sub) * 32u + lane];
        float *dst = w_tmp + (size_t)row_loc * K + kg * 32u + sub * 16u + khalf * 8u;
#pragma unroll
        for (int b = 0; b < 8; ++b) dst[b] = (float)(int8_t)((r >> (b * 8)) & 0xFFu) * s;
    }
}

/* Fused SwiGLU + per-row INT8 quantizer for W128 Shared Expert prefill (1 wave/row, N=256). */
__global__ void __launch_bounds__(256) q4_tp2_w128_sh_swiglu_quant_k(
    const uint16_t *__restrict__ g_bf16, const uint16_t *__restrict__ u_bf16,
    int8_t *__restrict__ xd_q, float *__restrict__ xd_sc, uint32_t M, uint32_t N
) {
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + wave;
    if (r >= M) return;
    const uint16_t *gp = g_bf16 + (size_t)r * N;
    const uint16_t *up = u_bf16 + (size_t)r * N;
    int8_t *qp = xd_q + (size_t)r * N;
    const uint32_t n8 = N >> 3u;

    if (N == 256u) {
        const uint4 gu = *reinterpret_cast<const uint4 *>(gp + (size_t)lane * 8u);
        const uint4 uu = *reinterpret_cast<const uint4 *>(up + (size_t)lane * 8u);
        const uint32_t gw[4] = { gu.x, gu.y, gu.z, gu.w };
        const uint32_t uw[4] = { uu.x, uu.y, uu.z, uu.w };
        float act[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g0 = __uint_as_float((gw[i] & 0xFFFFu) << 16u);
            const float g1 = __uint_as_float(gw[i] & 0xFFFF0000u);
            const float u0 = __uint_as_float((uw[i] & 0xFFFFu) << 16u);
            const float u1 = __uint_as_float(uw[i] & 0xFFFF0000u);
            const float a0 = (g0 * __builtin_amdgcn_rcpf(1.0f + __expf(-g0))) * u0;
            const float a1 = (g1 * __builtin_amdgcn_rcpf(1.0f + __expf(-g1))) * u1;
            act[2 * i + 0] = a0; act[2 * i + 1] = a1;
            amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if (lane == 0u) xd_sc[r] = amax * (1.0f / 127.0f);
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        *reinterpret_cast<uint2 *>(qp + (size_t)lane * 8u) = make_uint2(
            q4_tp2_w128_rs_pack4(act[0], act[1], act[2], act[3], inv),
            q4_tp2_w128_rs_pack4(act[4], act[5], act[6], act[7], inv)
        );
        return;
    }

    float amax = 0.0f;
    for (uint32_t i = lane; i < n8; i += 32u) {
        const uint4 gu = *reinterpret_cast<const uint4 *>(gp + (size_t)i * 8u);
        const uint4 uu = *reinterpret_cast<const uint4 *>(up + (size_t)i * 8u);
        const uint32_t gw[4] = { gu.x, gu.y, gu.z, gu.w };
        const uint32_t uw[4] = { uu.x, uu.y, uu.z, uu.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g0 = __uint_as_float((gw[j] & 0xFFFFu) << 16u);
            const float g1 = __uint_as_float(gw[j] & 0xFFFF0000u);
            const float u0 = __uint_as_float((uw[j] & 0xFFFFu) << 16u);
            const float u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
            const float a0 = (g0 * __builtin_amdgcn_rcpf(1.0f + __expf(-g0))) * u0;
            const float a1 = (g1 * __builtin_amdgcn_rcpf(1.0f + __expf(-g1))) * u1;
            amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    if (lane == 0u) xd_sc[r] = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    for (uint32_t i = lane; i < n8; i += 32u) {
        const uint4 gu = *reinterpret_cast<const uint4 *>(gp + (size_t)i * 8u);
        const uint4 uu = *reinterpret_cast<const uint4 *>(up + (size_t)i * 8u);
        const uint32_t gw[4] = { gu.x, gu.y, gu.z, gu.w };
        const uint32_t uw[4] = { uu.x, uu.y, uu.z, uu.w };
        float act[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g0 = __uint_as_float((gw[j] & 0xFFFFu) << 16u);
            const float g1 = __uint_as_float(gw[j] & 0xFFFF0000u);
            const float u0 = __uint_as_float((uw[j] & 0xFFFFu) << 16u);
            const float u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
            act[2 * j + 0] = (g0 * __builtin_amdgcn_rcpf(1.0f + __expf(-g0))) * u0;
            act[2 * j + 1] = (g1 * __builtin_amdgcn_rcpf(1.0f + __expf(-g1))) * u1;
        }
        *reinterpret_cast<uint2 *>(qp + (size_t)i * 8u) = make_uint2(
            q4_tp2_w128_rs_pack4(act[0], act[1], act[2], act[3], inv),
            q4_tp2_w128_rs_pack4(act[4], act[5], act[6], act[7], inv)
        );
    }
}

/* High-throughput W128 INT8 Shared Expert prefill (replaces 8-bit EXL3 ptw1 on M >= 128). */
void q4_tp2_w128_shared_expert_prefill(
    const void *x_bf16, const void *const sh_w128[6],
    uint16_t *y_shared, uint8_t *scratch, size_t scratch_bytes,
    uint32_t M, uint32_t D, uint32_t inter_local, hipStream_t stream
) {
    auto al256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
    size_t off = 0u;
    int8_t   *x_q   = reinterpret_cast<int8_t *>(scratch + off);   off += al256((size_t)M * D);
    float    *x_sc  = reinterpret_cast<float *>(scratch + off);    off += al256((size_t)M * sizeof(float));
    uint16_t *g_out = reinterpret_cast<uint16_t *>(scratch + off); off += al256((size_t)M * inter_local * sizeof(uint16_t));
    uint16_t *u_out = reinterpret_cast<uint16_t *>(scratch + off); off += al256((size_t)M * inter_local * sizeof(uint16_t));
    int8_t   *xd_q  = reinterpret_cast<int8_t *>(scratch + off);   off += al256((size_t)M * inter_local);
    float    *xd_sc = reinterpret_cast<float *>(scratch + off);    off += al256((size_t)M * sizeof(float));
    if (off > scratch_bytes) return;

    q4_tp2_launch_quant_x_w128(
        static_cast<const uint16_t *>(x_bf16), x_q, x_sc, M, D, stream);

    const uint32_t my = (M + 255u) >> 8u;
    const uint32_t nb_i = inter_local >> 7u;
    Q4Tp2W128PrefillArgs gu{};
    gu.count = 2u;
    gu.w[0] = (const uint4 *)sh_w128[0]; gu.sc[0] = (const uint16_t *)sh_w128[1]; gu.y[0] = g_out; gu.N[0] = inter_local;
    gu.w[1] = (const uint4 *)sh_w128[2]; gu.sc[1] = (const uint16_t *)sh_w128[3]; gu.y[1] = u_out; gu.N[1] = inter_local;
    gu.nb_off[0] = 0u; gu.nb_off[1] = nb_i; gu.nb_off[2] = 2u * nb_i;
    const uint32_t p_i = (nb_i + 1u) >> 1u;
    gu.pair_off[0] = 0u; gu.pair_off[1] = p_i; gu.pair_off[2] = 2u * p_i;
    q4_tp2_w128_group_256x128_k<0, false><<<dim3(2u * nb_i, my), 256u, 0, stream>>>(x_q, x_sc, gu, M, D);

    q4_tp2_w128_sh_swiglu_quant_k<<<(M + 7u) >> 3u, 256u, 0, stream>>>(g_out, u_out, xd_q, xd_sc, M, inter_local);

    const uint32_t nb_d = D >> 7u, p_d = (nb_d + 1u) >> 1u;
    Q4Tp2W128PrefillArgs dn{};
    dn.count = 1u;
    dn.w[0] = (const uint4 *)sh_w128[4]; dn.sc[0] = (const uint16_t *)sh_w128[5]; dn.y[0] = y_shared; dn.N[0] = D;
    dn.nb_off[0] = 0u; dn.nb_off[1] = nb_d;
    dn.pair_off[0] = 0u; dn.pair_off[1] = p_d;
    q4_tp2_w128_group_256x128_k<0><<<dim3(nb_d, my), 256u, 0, stream>>>(xd_q, xd_sc, dn, M, inter_local);
}

#endif /* Q4_TP2_W128_PREFILL_RS_HPP */
