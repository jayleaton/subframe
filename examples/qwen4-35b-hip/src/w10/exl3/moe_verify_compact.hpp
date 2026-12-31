/*
 * moe_verify_compact.hpp — Compact 3-bucket worklist MoE router + low-VGPR GFX12 WMMA tile engine (M=2..64)
 * + low-VGPR K=2048 FP16 WMMA router257 GEMM.
 * Packs active experts into (shared -> heavy routed -> single-row routed) with chunk=16
 * and WN=8, WK=1, NT=1 zero-spill tile runner.
 */
#pragma once

#include <type_traits>
#include "exl3/decode.hpp"
#include "exl3/dense.hpp"
#include "exl3/exl3_common.hpp"
#include "exl3/experts.hpp"
#include "exl3/router_select.hpp"

namespace tf_exl3 {

template <int NWORDS>
struct RouterCompactSm {
    uint32_t row_mask_lo[256];
    uint32_t row_mask_hi[256];
    uint32_t row_exp_lo[64];
    uint32_t row_exp_hi[64];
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

template <int THREADS, int NWORDS>
__device__ __forceinline__ void router_select_group_compact(
    RouterCompactSm<NWORDS> &sm, const float *__restrict__ logits, float *__restrict__ wts,
    int *__restrict__ members, uint32_t *__restrict__ work_items, int *__restrict__ work_meta,
    int M, int E, int top_k, int include_shared, int chunk
) {
    constexpr int kWaves = THREADS / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wave = tid >> 5;
    const int slots = top_k + include_shared;

    for (int e = tid; e < E; e += THREADS) {
        sm.row_mask_lo[e] = 0u;
        sm.row_mask_hi[e] = 0u;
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
        const float *row_l = logits + (long long)row * (E + 1);
        float lv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = lane + j * 32;
            lv[j] = (id < E) ? row_l[id] : -INFINITY;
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
        uint32_t b_lo = (lane < 4 && lane < top_k) ? ((uint32_t)my_idx << (lane * 8)) : 0u;
        uint32_t b_hi = (lane >= 4 && lane < top_k) ? ((uint32_t)my_idx << ((lane - 4) * 8)) : 0u;
        b_lo |= __shfl_xor(b_lo, 2, 32);
        b_lo |= __shfl_xor(b_lo, 1, 32);
        b_hi |= __shfl_xor(b_hi, 2, 32);
        b_hi |= __shfl_xor(b_hi, 1, 32);
        if (lane == 0) sm.row_exp_lo[row] = b_lo;
        if (lane == 4) sm.row_exp_hi[row] = b_hi;
        if (lane < top_k) {
            const int q = row * slots + lane;
            wts[q] = round_bf16(my_ev / total);
            if (row < 32) atomicOr(&sm.row_mask_lo[my_idx], 1u << row);
            else          atomicOr(&sm.row_mask_hi[my_idx], 1u << (row - 32));
            atomicOr(&sm.active_bits[my_idx >> 5], 1u << (my_idx & 31));
        }
        if (lane == top_k && include_shared) {
            const float gate = round_bf16(row_l[E]);
            const int q = row * slots + top_k;
            wts[q] = round_bf16(1.f / (1.f + expf(-gate)));
        }
    }
    __syncthreads();

    if (tid < E) {
        const int e = tid;
        const uint32_t abw = sm.active_bits[e >> 5];
        if (abw & (1u << (e & 31))) {
            uint32_t m0 = sm.row_mask_lo[e];
            uint32_t m1 = (M > 32) ? sm.row_mask_hi[e] : 0u;
            const int cnt = __popc(m0) + __popc(m1);
            const uint32_t pat = 0x01010101u * (uint32_t)e;
            auto find_q = [&](int r) -> int {
                const uint32_t x0 = sm.row_exp_lo[r] ^ pat;
                const uint32_t z0 = (x0 - 0x01010101u) & ~x0 & 0x80808080u;
                if (z0) return r * slots + ((__ffs(z0) - 1) >> 3);
                const uint32_t x1 = sm.row_exp_hi[r] ^ pat;
                const uint32_t z1 = (x1 - 0x01010101u) & ~x1 & 0x80808080u;
                return r * slots + 4 + ((__ffs(z1) - 1) >> 3);
            };
            if (cnt == 1) {
                const int r = m0 ? (__ffs(m0) - 1) : (32 + __ffs(m1) - 1);
                const int at = atomicAdd(&sm.n_single, 1);
                sm.single_items[at] = pack_work_item(e, find_q(r), 1, 0);
            } else if (cnt > 1) {
                const int off = atomicAdd(&sm.mem_tot, cnt);
                int j = 0;
                while (m0) {
                    const int r = __ffs(m0) - 1;
                    members[off + j++] = find_q(r);
                    m0 &= m0 - 1u;
                }
                while (m1) {
                    const int r = 32 + (__ffs(m1) - 1);
                    members[off + j++] = find_q(r);
                    m1 &= m1 - 1u;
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
    } else if (tid == E && include_shared && M > 0) {
        const int ch = (chunk > 0) ? chunk : M;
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
    float *y_out;
    int I, D, P, slots, top_k;
    const __half *xd;
    void *out;
    unsigned int *flags;
    const float *comb_wts;
    int out_kind;
};

__device__ __forceinline__ int item_load_p(
    const WorkItem &it, const int *__restrict__ members, int slots, int top_k, int lane
) {
    if (lane >= it.sub) return -1;
    if (it.is_shared) return (it.off_or_p + lane) * slots + top_k;
    if (it.sub == 1) return it.off_or_p;
    return members[it.off_or_p + lane];
}

__device__ __forceinline__ void stage_x_rot_f16(
    const void *x, int x_kind, const __half *suh_base, _Float16 *xs,
    int my_p, int sub, int slots, int K, int k0, int kc, int ldx, int wave, int lane
) {
    const int blks = kc >> 7;
    for (int idx = wave; idx < sub * blks; idx += 8) {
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

#if TF_DEVICE_WMMA_GFX12
template <int K2, typename StageFn>
__device__ __forceinline__ tf::exl3::f32x8 run_wmma_chunked(
    const uint32_t *T, int N, int nb, int wave, int lane, int kt0, int n_kt, int chunk_kt,
    _Float16 *xs, int ldx, uint32_t *ws_w, int sub, StageFn &&stage_chunk
) {
    constexpr int TW = 4 * K2;
    using Fetch = WmmaTileFetch<K2>;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t *strip = T + (long long)nb * (8LL * TW) + (long long)kt0 * stride_k + (long long)wave * TW;
    const tf::exl3::CompactWin<K2> win(lane);
    const int m = lane & 15, h = lane >> 4;
    const int mr = (m < sub) ? m : 0;
    const int last = n_kt - 1;

    tf::exl3::f32x8 acc = tf::exl3::f32x8{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (n_kt <= 0) return acc;

    auto pf_load = [&](int jj) -> typename Fetch::RegT {
        const int cl = (jj < n_kt) ? jj : last;
        return Fetch::load(strip + (long long)cl * stride_k, lane);
    };
    typename Fetch::RegT pf0 = pf_load(0);
    typename Fetch::RegT pf1 = pf_load(1);

    for (int c0 = 0; c0 < n_kt; c0 += chunk_kt) {
        if (c0 > 0) lds_barrier();
        stage_chunk(c0);
        lds_barrier();
        const int c_end = (c0 + chunk_kt < n_kt) ? (c0 + chunk_kt) : n_kt;
        for (int j = c0; j < c_end; j += 2) {
            __builtin_amdgcn_wave_barrier();
            Fetch::store(ws_w, pf0, lane);
            pf0 = pf_load(j + 2);
            __builtin_amdgcn_wave_barrier();
            {
                const int kx = ((j - c0) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xs + mr * ldx + kx);
                const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws_w, win);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc);
            }
            if (j + 1 < c_end) {
                __builtin_amdgcn_wave_barrier();
                Fetch::store(ws_w, pf1, lane);
                pf1 = pf_load(j + 3);
                __builtin_amdgcn_wave_barrier();
                const int kx = (((j + 1) - c0) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xs + mr * ldx + kx);
                const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws_w, win);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ tf::exl3::f16x8 r257_bf16x8_to_f16x8(uint4 u) {
    tf::exl3::f16x8 out;
    out[0] = static_cast<_Float16>(__uint_as_float((u.x & 0xFFFFu) << 16u));
    out[1] = static_cast<_Float16>(__uint_as_float(u.x & 0xFFFF0000u));
    out[2] = static_cast<_Float16>(__uint_as_float((u.y & 0xFFFFu) << 16u));
    out[3] = static_cast<_Float16>(__uint_as_float(u.y & 0xFFFF0000u));
    out[4] = static_cast<_Float16>(__uint_as_float((u.z & 0xFFFFu) << 16u));
    out[5] = static_cast<_Float16>(__uint_as_float(u.z & 0xFFFF0000u));
    out[6] = static_cast<_Float16>(__uint_as_float((u.w & 0xFFFFu) << 16u));
    out[7] = static_cast<_Float16>(__uint_as_float(u.w & 0xFFFF0000u));
    return out;
}

/* Low-VGPR 16x16 GFX12 FP16 WMMA router257 GEMM (M=2..64, K=2048): 8 waves split K=2048. */
__device__ __forceinline__ void router257_k2048_f16_body(
    const uint16_t *x_bf16, const uint16_t *w_f16, float *out_257, uint32_t M
) {
    const uint32_t nt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t col = nt * 16u + lane16;
    const uint32_t row = m0 + lane16;
    const bool valid_n = (col < 257u);
    const bool valid_m = (row < M);
    const uint32_t k_start = wave * 256u + khalf * 8u;
    const uint16_t *xp = x_bf16 + (size_t)(valid_m ? row : 0u) * 2048u + k_start;
    const uint16_t *wp = w_f16  + (size_t)(valid_n ? col : 0u) * 2048u + k_start;

    tf::exl3::f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    tf::exl3::f16x8 av0 = valid_m ? r257_bf16x8_to_f16x8(*reinterpret_cast<const uint4 *>(xp))
                                  : tf::exl3::f16x8{0, 0, 0, 0, 0, 0, 0, 0};
    tf::exl3::f16x8 bv0 = valid_n ? *reinterpret_cast<const tf::exl3::f16x8 *>(wp)
                                  : tf::exl3::f16x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        tf::exl3::f16x8 avn{}, bvn{};
        if (s + 1 < 16) {
            if (valid_m) avn = r257_bf16x8_to_f16x8(*reinterpret_cast<const uint4 *>(xp + (s + 1) * 16));
            if (valid_n) bvn = *reinterpret_cast<const tf::exl3::f16x8 *>(wp + (s + 1) * 16);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv0, acc);
        av0 = avn;
        bv0 = bvn;
    }

    __shared__ float s_red[8][16][16];
    const uint32_t r0 = khalf * 8u;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + (uint32_t)e][lane16] = acc[e];
    lds_barrier();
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
                out_257[(size_t)gr * 257u + col] = v;
            }
        }
    }
}
#endif

}  // namespace tf_exl3
