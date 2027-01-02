/*
 * q4_tp2_moe_verify.hpp — TP=2 compact-worklist MoE router + low-VGPR GFX12 WMMA tile engine (M=2..64).
 * Packs active experts into a 3-bucket worklist (shared first, heavy routed next, single-row routed last)
 * with chunk=16 (halving shared & hot expert reads vs chunk=8) and WN=8, WK=1, NT=1 zero-spill tile runner.
 */
#ifndef Q4_TP2_MOE_VERIFY_HPP
#define Q4_TP2_MOE_VERIFY_HPP

#include "exl3/decode.hpp"
#include "exl3/dense.hpp"
#include "exl3/exl3_common.hpp"
#include "exl3/experts.hpp"
#include "exl3/router_select.hpp"

namespace q4_tp2_moe {

using namespace tf_exl3;

template <int NWORDS>
struct RouterCompactSm {
    __attribute__((aligned(16))) uint32_t mask[256][NWORDS];
    uint32_t wmask[256];
    uint32_t active_bits[8];
    uint32_t sh_items[8];
    uint32_t heavy_items[320];
    uint32_t single_items[256];
    int n_sh;
    int n_heavy;
    int n_single;
    int mem_tot;
};

__device__ __forceinline__ uint32_t pack_work_item(int e, int off_or_p, int sub, int is_shared) {
    return (static_cast<uint32_t>(e) & 0x1ffu)
         | ((static_cast<uint32_t>(off_or_p) & 0x3ffu) << 9)
         | ((static_cast<uint32_t>(sub) & 0x7fu) << 19)
         | ((static_cast<uint32_t>(is_shared) & 1u) << 26);
}

struct WorkItem {
    int e;
    int off_or_p;
    int sub;
    int is_shared;
};

__device__ __forceinline__ WorkItem unpack_work_item(uint32_t w) {
    WorkItem it;
    it.e = __builtin_amdgcn_readfirstlane(static_cast<int>(w & 0x1ffu));
    it.off_or_p = __builtin_amdgcn_readfirstlane(static_cast<int>((w >> 9) & 0x3ffu));
    it.sub = __builtin_amdgcn_readfirstlane(static_cast<int>((w >> 19) & 0x7fu));
    it.is_shared = __builtin_amdgcn_readfirstlane(static_cast<int>((w >> 26) & 1u));
    return it;
}

template <int THREADS, int NWORDS, int SK = 1>
__device__ __forceinline__ void router_select_group_compact(
    RouterCompactSm<NWORDS> &sm, const float *__restrict__ logits, float *__restrict__ wts,
    int *__restrict__ members, uint32_t *__restrict__ work_items, int *__restrict__ work_meta,
    int M, int E, int top_k, int include_shared, int chunk
) {
    constexpr int kWaves = THREADS / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wave = tid >> 5;
    const int slots = top_k + include_shared;
    const bool pack_routed = (top_k == 8 && include_shared == 1);
    const size_t stride_sk = (size_t)M * (size_t)(E + 1);

    for (int e = tid; e < E; e += THREADS) {
        if constexpr (NWORDS == 2) {
            *reinterpret_cast<uint64_t *>(&sm.mask[e][0]) = 0ull;
        } else if constexpr (NWORDS == 4 || NWORDS == 8 || NWORDS == 16) {
            sm.wmask[e] = 0u;
#pragma unroll
            for (int w = 0; w < NWORDS; w += 4) {
                *reinterpret_cast<uint4 *>(&sm.mask[e][w]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            sm.wmask[e] = 0u;
#pragma unroll
            for (int w = 0; w < NWORDS; ++w) sm.mask[e][w] = 0u;
        }
    }
    if (tid < 8) sm.active_bits[tid] = 0u;
    if (tid == 0) {
        sm.n_sh = 0;
        sm.n_heavy = 0;
        sm.n_single = 0;
        sm.mem_tot = 0;
    }
    __syncthreads();

    for (int row = wave; row < M; row += kWaves) {
        const float *row_l = logits + (size_t)row * (E + 1);
        float lv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = lane + j * 32;
            if (id < E) {
                if constexpr (SK == 2) {
                    lv[j] = *gl(row_l + id) + *gl(row_l + stride_sk + id);
                } else if constexpr (SK == 4) {
                    lv[j] = (*gl(row_l + id) + *gl(row_l + stride_sk + id))
                          + (*gl(row_l + 2u * stride_sk + id) + *gl(row_l + 3u * stride_sk + id));
                } else {
                    lv[j] = *gl(row_l + id);
                }
            } else {
                lv[j] = -INFINITY;
            }
        }
        float my_top = 0.f;
        int my_idx = 0;
        if (top_k == 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float best = lv[0];
                int idx = lane;
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (lv[j] > best) { best = lv[j]; idx = lane + j * 32; }
                }
                rt_wave_argmax(best, idx);
                if (lane == k) { my_top = best; my_idx = idx; }
#pragma unroll
                for (int j = 0; j < 8; ++j) { if (lane + j * 32 == idx) lv[j] = -INFINITY; }
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                float best = lv[0];
                int idx = lane;
#pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (lv[j] > best) { best = lv[j]; idx = lane + j * 32; }
                }
                rt_wave_argmax(best, idx);
                if (lane == k) { my_top = best; my_idx = idx; }
#pragma unroll
                for (int j = 0; j < 8; ++j) { if (lane + j * 32 == idx) lv[j] = -INFINITY; }
            }
        }
        const float top0 = rt_readlane(my_top, 0);
        const float my_ev = (lane < top_k) ? expf(my_top - top0) : 0.f;
        float total = my_ev;
        if (top_k <= 8) {
            total += __shfl_xor(total, 4, 32);
            total += __shfl_xor(total, 2, 32);
            total += __shfl_xor(total, 1, 32);
        } else {
            total = 0.f;
            for (int k = 0; k < top_k; ++k) total += rt_readlane(my_ev, k);
        }
        if (lane < top_k) {
            const int q = row * slots + lane;
            const int qb = pack_routed ? (row * 8 + lane) : q;
            const int qw = qb >> 5;
            wts[q] = round_bf16(my_ev / total);
            atomicOr(&sm.mask[my_idx][qw], 1u << (qb & 31));
            if constexpr (NWORDS > 2) atomicOr(&sm.wmask[my_idx], 1u << qw);
            atomicOr(&sm.active_bits[my_idx >> 5], 1u << (my_idx & 31));
        }
        if (lane == top_k && include_shared) {
            float raw_g;
            if constexpr (SK == 2) {
                raw_g = *gl(row_l + E) + *gl(row_l + stride_sk + E);
            } else if constexpr (SK == 4) {
                raw_g = (*gl(row_l + E) + *gl(row_l + stride_sk + E))
                      + (*gl(row_l + 2u * stride_sk + E) + *gl(row_l + 3u * stride_sk + E));
            } else {
                raw_g = *gl(row_l + E);
            }
            const float gate = round_bf16(raw_g);
            const int q = row * slots + top_k;
            wts[q] = round_bf16(1.f / (1.f + expf(-gate)));
        }
    }
    __syncthreads();

    const int w_hi = ((pack_routed ? (M * 8) : (M * slots)) + 31) >> 5;
    if (tid < E) {
        const int e = tid;
        const uint32_t abw = sm.active_bits[e >> 5];
        if (abw & (1u << (e & 31))) {
            int cnt = 0;
            int first_p = 0;
            if constexpr (NWORDS == 2) {
                for (int w = 0; w < w_hi && w < 2; ++w) {
                    const uint32_t m = sm.mask[e][w];
                    if (m) {
                        if (cnt == 0) {
                            const int qr = (w << 5) + (__ffs(m) - 1);
                            first_p = pack_routed ? (qr + (qr >> 3)) : qr;
                        }
                        cnt += __popc(m);
                    }
                }
            } else {
                uint32_t wm = sm.wmask[e];
                while (wm) {
                    const int w = __ffs(wm) - 1;
                    wm &= wm - 1u;
                    const uint32_t m = sm.mask[e][w];
                    if (cnt == 0) {
                        const int qr = (w << 5) + (__ffs(m) - 1);
                        first_p = pack_routed ? (qr + (qr >> 3)) : qr;
                    }
                    cnt += __popc(m);
                }
            }
            if (cnt == 1) {
                const int at = atomicAdd(&sm.n_single, 1);
                sm.single_items[at] = pack_work_item(e, first_p, 1, 0);
            } else if (cnt > 1) {
                const int off = atomicAdd(&sm.mem_tot, cnt);
                int j = 0;
                if constexpr (NWORDS == 2) {
                    for (int w = 0; w < w_hi && w < 2; ++w) {
                        uint32_t m = sm.mask[e][w];
                        while (m) {
                            const int b = __ffs(m) - 1;
                            const int qr = (w << 5) + b;
                            members[off + j++] = pack_routed ? (qr + (qr >> 3)) : qr;
                            m &= m - 1u;
                        }
                    }
                } else {
                    uint32_t wm = sm.wmask[e];
                    while (wm) {
                        const int w = __ffs(wm) - 1;
                        wm &= wm - 1u;
                        uint32_t m = sm.mask[e][w];
                        while (m) {
                            const int b = __ffs(m) - 1;
                            const int qr = (w << 5) + b;
                            members[off + j++] = pack_routed ? (qr + (qr >> 3)) : qr;
                            m &= m - 1u;
                        }
                    }
                }
                const int ch = (chunk > 0) ? chunk : cnt;
                const int nch = (cnt + ch - 1) / ch;
                const int per = (cnt + nch - 1) / nch;
                const int at = atomicAdd(&sm.n_heavy, nch);
                for (int c = 0; c < nch; ++c) {
                    const int lo = c * per;
                    const int sub = (cnt - lo < per) ? (cnt - lo) : per;
                    sm.heavy_items[at + c] = pack_work_item(e, off + lo, sub, 0);
                }
            }
        }
    }
    if (tid == 0 && include_shared && M > 0) {
        int ch = (M > 16) ? 16 : M;
        if (M > ch * 8) ch = (M + 7) / 8;
        const int nch = (M + ch - 1) / ch;
        const int per = (M + nch - 1) / nch;
        sm.n_sh = nch;
        for (int c = 0; c < nch; ++c) {
            const int lo = c * per;
            const int sub = (M - lo < per) ? (M - lo) : per;
            sm.sh_items[c] = pack_work_item(E, lo, sub, 1);
        }
    }
    __syncthreads();

    const int n_sh = sm.n_sh;
    const int n_hv = sm.n_heavy;
    const int n_sg = sm.n_single;
    const int n_tot = n_sh + n_hv + n_sg;
    if (tid == 0) work_meta[0] = n_tot;
    for (int i = tid; i < n_tot; i += THREADS) {
        uint32_t v;
        if (i < n_sh) v = sm.sh_items[i];
        else if (i < n_sh + n_hv) v = sm.heavy_items[i - n_sh];
        else v = sm.single_items[i - n_sh - n_hv];
        work_items[i] = v;
    }
}

struct GateUpVerifyArgs {
    const void *x;
    const __half *suh_g, *suh_u;
    const uint64_t *tp_g, *tp_u;
    const int *k2_g, *k2_u;
    const int *members;
    const uint32_t *work_items;
    const int *work_meta;
    float *z_gu;
    int x_kind, K, N, P, SK, slots, top_k;
    const __half *svh_g, *svh_u, *suh_d;
    __half *xd;
    unsigned int *flags;
    float limit;
};

struct DownVerifyArgs {
    const uint64_t *tp_d;
    const int *k2_d;
    const __half *svh_d;
    const int *members;
    const uint32_t *work_items;
    const int *work_meta;
    __half *y_out;
    int I, D, P, slots, top_k;
    const __half *xd;
    void *out;
    unsigned int *flags;
    const float *comb_wts;
    int out_kind;
    /* Optional fused FP16 P2P push into peer_recv (eliminates 40 hc_push_f16_k launches/step). */
    uint16_t *p2p_peer_recv;
    uint32_t *p2p_peer_flag;
    uint32_t *p2p_dev_epoch;
    uint32_t *p2p_block_done;
    size_t    p2p_slot_u16;
    int       p2p_rows;
    const uint32_t *d_p2p_rows;
};

/* Load lane's pair index `p` for work item `it` (0 DRAM reads for shared & sub==1!). */
__device__ __forceinline__ int item_load_p(
    const WorkItem &it, const int *__restrict__ members, int slots, int top_k, int lane
) {
    if (lane >= it.sub) return -1;
    if (it.is_shared) return (it.off_or_p + lane) * slots + top_k;
    if (it.sub == 1) return it.off_or_p;
    return members[it.off_or_p + lane];
}

/* Stage [0..sub) rows of x[row, k0..k0+kc) * suh -> fwht128 * kHadScale -> xs[m * ldx + off] as FP16. */
template <int NW = 8>
__device__ __forceinline__ void stage_x_rot_f16(
    const void *x, int x_kind, const __half *suh_base, _Float16 *xs,
    int my_p, int sub, int slots, int K, int k0, int kc, int ldx, int wave, int lane
) {
    const int blks = kc >> 7;
    for (int idx = wave; idx < sub * blks; idx += NW) {
        const int m = idx / blks;
        const int off = (idx % blks) * 128 + 4 * lane;
        const int row = __shfl(my_p, m, 32) / slots;
        float vx[4], vs[4], v[4], out[4];
        load4_x(x, x_kind, (long long)row * K + k0 + off, vx);
        load4_h(suh_base, k0 + off, vs);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(reinterpret_cast<__half *>(xs), (long long)m * ldx + off, out);
    }
}

/* Coalesced nontemporal weight-tile prefetch into per-wave LDS ws[wave][0..4*K2-1] (WN=8, NT=1). */
template <int K2>
struct WmmaTileFetch {
    static constexpr int TW = 4 * K2;
    using RegT = typename std::conditional<K2 == 8, uint32_t, u32x2>::type;

    __device__ __forceinline__ static RegT load(const uint32_t *ptr, int lane) {
        if constexpr (K2 == 8) {
            return __builtin_nontemporal_load(gl(ptr) + lane);
        } else if constexpr (K2 == 16) {
            return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2 *>(ptr)) + lane);
        } else {
            constexpr int NL = TW / 2;
            return (lane < NL) ? __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2 *>(ptr)) + lane)
                               : u32x2{ 0u, 0u };
        }
    }

    __device__ __forceinline__ static void store(uint32_t *ws_w, RegT v, int lane) {
        if constexpr (K2 == 8) {
            ws_w[lane] = v;
        } else if constexpr (K2 == 16) {
            *reinterpret_cast<u32x2 *>(ws_w + 2 * lane) = v;
        } else {
            constexpr int NL = TW / 2;
            if (lane < NL) *reinterpret_cast<u32x2 *>(ws_w + 2 * lane) = v;
        }
    }
};

/* 2-deep overlapped VMEM prefetch + ping-pong ws[2] GFX12 WMMA K-loop (<=50 VGPRs, 1 barrier/K-tile). */
#if TF_DEVICE_WMMA_GFX12
template <int K2, typename StageFn>
__device__ __forceinline__ tf::exl3::f32x8 run_wmma_chunked_pp(
    const uint32_t *T, int N, int nb, int wave_l, int lane, int kt0, int n_kt, int chunk_kt,
    _Float16 *xs, int ldx, uint32_t *ws0, uint32_t *ws1, int sub, StageFn &&stage_chunk
) {
    constexpr int TW = 4 * K2;
    using Fetch = WmmaTileFetch<K2>;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t *strip = T + (long long)nb * (8LL * TW) + (long long)kt0 * stride_k + (long long)wave_l * TW;
    const tf::exl3::CompactWin<K2> win(lane);
    const int m = lane & 15, h = lane >> 4;
    const int mr = (m < sub) ? m : 0;

    tf::exl3::f32x8 acc = tf::exl3::f32x8{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (n_kt <= 0) return acc;

    auto pf_load = [&](int jj) -> typename Fetch::RegT {
        return Fetch::load(strip + (long long)jj * stride_k, lane);
    };
    typename Fetch::RegT pf0 = pf_load(0);
    typename Fetch::RegT pf1 = (1 < n_kt) ? pf_load(1) : typename Fetch::RegT{};
    Fetch::store(ws0, pf0, lane);
    if (2 < n_kt) pf0 = pf_load(2);

    for (int c0 = 0; c0 < n_kt; c0 += chunk_kt) {
        if (c0 > 0) lds_barrier();
        stage_chunk(c0);
        lds_barrier();
        const int c_end = (c0 + chunk_kt < n_kt) ? (c0 + chunk_kt) : n_kt;
        const int lim4 = (n_kt >= 4) ? (n_kt - 4) : 0;
        const int main_end = (c_end < lim4) ? c_end : lim4;
        for (int j = c0; j < main_end; j += 2) {
            Fetch::store(ws1, pf1, lane);
            pf1 = pf_load(j + 3);
            {
                const int kx = ((j - c0) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xs + mr * ldx + kx);
                const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws0, win);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc);
            }
            __builtin_amdgcn_wave_barrier();
            Fetch::store(ws0, pf0, lane);
            pf0 = pf_load(j + 4);
            {
                const int kx = (((j + 1) - c0) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xs + mr * ldx + kx);
                const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws1, win);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc);
            }
            __builtin_amdgcn_wave_barrier();
        }
        const int tail_start = (main_end > c0) ? main_end : c0;
        for (int j = tail_start; j < c_end; j += 2) {
            Fetch::store(ws1, pf1, lane);
            if (j + 3 < n_kt) pf1 = pf_load(j + 3);
            {
                const int kx = ((j - c0) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xs + mr * ldx + kx);
                const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws0, win);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc);
            }
            __builtin_amdgcn_wave_barrier();
            if (j + 2 < n_kt) Fetch::store(ws0, pf0, lane);
            {
                const int kx = (((j + 1) - c0) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xs + mr * ldx + kx);
                const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws1, win);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
    return acc;
}
#endif

} /* namespace q4_tp2_moe */

#endif /* Q4_TP2_MOE_VERIFY_HPP */
