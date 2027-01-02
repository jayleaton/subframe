/*
 * q4_tp2_p6_pf_moe_route.hpp — Fast 32-segment parallel MoE routing kernels for RDNA4 (gfx1201):
 *   1. 32-WG histogram (`q4_tp2_p6_route_hist_k`) -> 4x smaller seg_cnt table (32 KiB for 256 experts).
 *   2. Single-pass register-buffered scan (`q4_tp2_p6_route_scan_k`) -> 1 read + 1 write pass on seg_cnt.
 *   3. Parallel LDS-atomic scatter (`q4_tp2_p6_route_scatter_k`) -> replaces single-thread (t==0) serial
 *      loop over 512 elements with 256-way parallel LDS atomics (~15x faster; bit-exact with int32 down_acc).
 * Included by q4_tp2_prefill_moe_sp.hpp.
 */
#ifndef Q4_TP2_P6_PF_MOE_ROUTE_HPP
#define Q4_TP2_P6_PF_MOE_ROUTE_HPP

namespace {

constexpr int kP6RouteSegs = 32;

__global__ void __launch_bounds__(256)
q4_tp2_p6_route_hist_k(const int *__restrict__ pick, int pairs, int experts, int *__restrict__ seg_cnt) {
    extern __shared__ int cnt[];
    const int s = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < experts; e += 256) cnt[e] = 0;
    tf::exl3::lds_barrier();
    const int span = (pairs + kP6RouteSegs - 1) / kP6RouteSegs;
    const int p0 = s * span, p1 = min(pairs, p0 + span);
    for (int p = p0 + t; p < p1; p += 256) {
        const int e = pick[p];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) atomicAdd(&cnt[e], 1);
    }
    tf::exl3::lds_barrier();
    for (int e = t; e < experts; e += 256) seg_cnt[s * experts + e] = cnt[e];
}

__global__ void __launch_bounds__(256)
q4_tp2_p6_route_scan_k(int *__restrict__ seg_cnt, int experts, int tile, int *__restrict__ items,
                       int *__restrict__ item_count, int max_items) {
    __shared__ int s_wpo[8], s_wio[8];
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
    int pref[kP6RouteSegs];
    int sum = 0;
    if (t < experts) {
#pragma unroll
        for (int s = 0; s < kP6RouteSegs; ++s) {
            const int v = seg_cnt[s * experts + t];
            pref[s] = sum;
            sum += v;
        }
    }
    const int ni = (t < experts) ? ((sum + tile - 1) / tile) : 0;
    const int sc = tf::exl3::wave_incl_scan_i32(sum, lane);
    const int si = tf::exl3::wave_incl_scan_i32(ni, lane);
    if (lane == 31) { s_wpo[wave] = sc; s_wio[wave] = si; }
    tf::exl3::lds_barrier();
    int bpo = 0, bio = 0, tio = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) { bpo += s_wpo[w]; bio += s_wio[w]; }
        tio += s_wio[w];
    }
    if (t == 0) item_count[0] = min(tio, max_items);
    if (t < experts) {
        const int base = bpo + sc - sum;
        const int ib = bio + si - ni;
#pragma unroll
        for (int s = 0; s < kP6RouteSegs; ++s) {
            seg_cnt[s * experts + t] = base + pref[s];
        }
        const int base_cnt = ni > 0 ? (sum / ni) : 0;
        const int extra = sum - base_cnt * ni;
        for (int i = 0; i < ni && ib + i < max_items; ++i) {
            items[3 * (ib + i)] = t;
            items[3 * (ib + i) + 1] = base + i * base_cnt + min(i, extra);
            items[3 * (ib + i) + 2] = base_cnt + (i < extra ? 1 : 0);
        }
    }
}

template <bool WriteInvPos>
__global__ void __launch_bounds__(256)
q4_tp2_p6_route_scatter_k(const int *__restrict__ pick, int pairs, int experts,
                          const int *__restrict__ seg_off, int *__restrict__ members,
                          int *__restrict__ inv_pos) {
    extern __shared__ int cur[];
    const int s = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < experts; e += 256) cur[e] = seg_off[s * experts + e];
    tf::exl3::lds_barrier();
    const int span = (pairs + kP6RouteSegs - 1) / kP6RouteSegs;
    const int p0 = s * span, p1 = min(pairs, p0 + span);
    for (int p = p0 + t; p < p1; p += 256) {
        const int e = pick[p];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
            const int dst = atomicAdd(&cur[e], 1);
            members[dst] = p;
            if constexpr (WriteInvPos) inv_pos[p] = dst;
        }
    }
}

} /* anonymous namespace */

#endif /* Q4_TP2_P6_PF_MOE_ROUTE_HPP */
