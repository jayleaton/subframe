/*
 * q4_tp2_hc_w128.hpp — Fused Phase-3 W128 INT8 (`iu8` WMMA) attention input projections
 * (`in_qkv+in_z` on GDN, `q+k+v+idx_qkv` on QSA) appended directly onto 64-WG x 512T `hc_wait_iu8_m8/16`.
 * Eliminates 38x AQL barriers (~160 us), overlaps first-pair HBM weight loads with the ahc_done barrier,
 * and loads each wave's 128 K-elements of L2-hot `mixed_q`/`mixed_sc` ONCE into registers across all pairs.
 */
#ifndef Q4_TP2_HC_W128_HPP
#define Q4_TP2_HC_W128_HPP

#include <stdint.h>
#include "q4_tp2_hc_router.hpp"

namespace q4_tp2_hc {

struct Tp2HcW128ProjArgs {
    const void     *w[4];
    const uint16_t *sc[4];
    uint16_t       *y[4];
    uint32_t        N[4];
    uint32_t        pair_off[5];
    uint32_t        count;
    uint32_t       *ahc_done;
};

#if TF_DEVICE_WMMA_GFX12

template <int M_CAP>
__device__ __forceinline__ void tp2_hc_w128_phase3(
    const Tp2HcWaitIu8Args &a, const Tp2HcW128ProjArgs &p, float *sm_red,
    int wg, int tid, int wave, int lane, int R
) {
    using namespace tf_exl3;
    constexpr bool M8 = (M_CAP == 8);
    constexpr int kRows = M8 ? 8 : 16;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const int r0 = khalf * 8;
    const bool m_valid = M8 ? (lane16 < R && lane16 < 8) : (lane16 < R);
    const uint32_t kg0 = (uint32_t)wave * 4u;
    const uint32_t total_pairs = p.pair_off[p.count];

    /* Release Phase-2 mixed_q/mixed_sc writes and signal double-buffered ahc_done barrier. */
    __shared__ uint32_t sh_aslot;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const uint32_t as = __scoped_atomic_load_n(p.ahc_done + 2u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
        sh_aslot = as;
        __scoped_atomic_fetch_add(p.ahc_done + as, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    const uint32_t aslot = sh_aslot;

    auto find_proj = [&](uint32_t gp, uint32_t &pi, uint32_t &nt0) __attribute__((always_inline)) {
        pi = 0u;
        while (pi + 1u < p.count && gp >= p.pair_off[pi + 1u]) ++pi;
        nt0 = (gp - p.pair_off[pi]) * 2u;
    };

    /* Pre-issue pair-0 weight HBM loads BEFORE waiting on ahc_done so HBM latency hides behind barrier! */
    u32x4 u0{}, v0{}, u1{}, v1{};
    uint32_t cur_pi = 0u, cur_nt0 = 0u;
    const u32x4 *cur_w0 = nullptr;
    const u32x4 *cur_w1 = nullptr;
    if ((uint32_t)wg < total_pairs) {
        find_proj((uint32_t)wg, cur_pi, cur_nt0);
        cur_w0 = static_cast<const u32x4 *>(p.w[cur_pi]) + ((size_t)cur_nt0 * 64u) * 32u;
        cur_w1 = cur_w0 + 64u * 32u;
        u0 = __builtin_nontemporal_load(gl(cur_w0 + (size_t)(kg0 + 0u) * 32u + lane));
        v0 = __builtin_nontemporal_load(gl(cur_w1 + (size_t)(kg0 + 0u) * 32u + lane));
        u1 = __builtin_nontemporal_load(gl(cur_w0 + (size_t)(kg0 + 1u) * 32u + lane));
        v1 = __builtin_nontemporal_load(gl(cur_w1 + (size_t)(kg0 + 1u) * 32u + lane));
    }

    if (tid == 0) {
        while (__scoped_atomic_load_n(p.ahc_done + aslot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 64u)
            __builtin_amdgcn_s_sleep(1);
        if (wg == 0) {
            const uint32_t nas = aslot ^ 1u;
            __scoped_atomic_store_n(p.ahc_done + nas, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(p.ahc_done + 2u, nas, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    /* Load wave's 128 K-elements of L2-hot mixed_q + 4 per-32 scales ONCE and reuse across all pairs! */
    const float sc0 = m_valid ? *gl(a.mixed_sc + (size_t)(kg0 + 0u) * 16u + (uint32_t)lane16) : 0.0f;
    const float sc1 = m_valid ? *gl(a.mixed_sc + (size_t)(kg0 + 1u) * 16u + (uint32_t)lane16) : 0.0f;
    const float sc2 = m_valid ? *gl(a.mixed_sc + (size_t)(kg0 + 2u) * 16u + (uint32_t)lane16) : 0.0f;
    const float sc3 = m_valid ? *gl(a.mixed_sc + (size_t)(kg0 + 3u) * 16u + (uint32_t)lane16) : 0.0f;

    hc_out_i32x2 a0 = {0, 0}, a1 = {0, 0}, a2 = {0, 0}, a3 = {0, 0};
    hc_out_i32x2 a4 = {0, 0}, a5 = {0, 0}, a6 = {0, 0}, a7 = {0, 0};
    if (m_valid) {
        const int8_t *xp = a.mixed_q + (size_t)lane16 * 2048u + (kg0 << 5u) + (uint32_t)(khalf * 8);
        a0 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 0u));
        a1 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 16u));
        a2 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 32u));
        a3 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 48u));
        a4 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 64u));
        a5 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 80u));
        a6 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 96u));
        a7 = *gl(reinterpret_cast<const hc_out_i32x2 *>(xp + 112u));
    }

    auto wmma2 = [](const hc_out_i32x2 &xa0, const hc_out_i32x2 &xa1, const u32x4 &w) __attribute__((always_inline)) -> hc_out_i32x8 {
        hc_out_i32x8 d = {};
        const hc_out_i32x2 b0 = { (int)w[0], (int)w[1] };
        const hc_out_i32x2 b1 = { (int)w[2], (int)w[3] };
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, b0, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, b1, d, false);
        return d;
    };

    float *wr = sm_red + (wave * kRows) * 32;
    for (uint32_t gp = (uint32_t)wg; gp < total_pairs; gp += 64u) {
        const u32x4 u2 = __builtin_nontemporal_load(gl(cur_w0 + (size_t)(kg0 + 2u) * 32u + lane));
        const u32x4 v2 = __builtin_nontemporal_load(gl(cur_w1 + (size_t)(kg0 + 2u) * 32u + lane));
        const u32x4 u3 = __builtin_nontemporal_load(gl(cur_w0 + (size_t)(kg0 + 3u) * 32u + lane));
        const u32x4 v3 = __builtin_nontemporal_load(gl(cur_w1 + (size_t)(kg0 + 3u) * 32u + lane));

        float f0[8], f1[8];
        {
            const hc_out_i32x8 d0 = wmma2(a0, a1, u0);
            const hc_out_i32x8 d1 = wmma2(a0, a1, v0);
            if (!M8 || khalf == 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float s = __shfl(sc0, r0 + e, 32);
                    f0[e] = (float)d0[e] * s;
                    f1[e] = (float)d1[e] * s;
                }
            }
        }
        {
            const hc_out_i32x8 d0 = wmma2(a2, a3, u1);
            const hc_out_i32x8 d1 = wmma2(a2, a3, v1);
            if (!M8 || khalf == 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float s = __shfl(sc1, r0 + e, 32);
                    f0[e] = fmaf((float)d0[e], s, f0[e]);
                    f1[e] = fmaf((float)d1[e], s, f1[e]);
                }
            }
        }

        /* Pre-issue next pair's first 4 weight loads while finishing current pair's kg+2/kg+3 WMMAs! */
        const uint32_t gp_n = gp + 64u;
        uint32_t nxt_pi = 0u, nxt_nt0 = 0u;
        const u32x4 *nxt_w0 = nullptr;
        const u32x4 *nxt_w1 = nullptr;
        if (gp_n < total_pairs) {
            find_proj(gp_n, nxt_pi, nxt_nt0);
            nxt_w0 = static_cast<const u32x4 *>(p.w[nxt_pi]) + ((size_t)nxt_nt0 * 64u) * 32u;
            nxt_w1 = nxt_w0 + 64u * 32u;
            u0 = __builtin_nontemporal_load(gl(nxt_w0 + (size_t)(kg0 + 0u) * 32u + lane));
            v0 = __builtin_nontemporal_load(gl(nxt_w1 + (size_t)(kg0 + 0u) * 32u + lane));
            u1 = __builtin_nontemporal_load(gl(nxt_w0 + (size_t)(kg0 + 1u) * 32u + lane));
            v1 = __builtin_nontemporal_load(gl(nxt_w1 + (size_t)(kg0 + 1u) * 32u + lane));
        }

        {
            const hc_out_i32x8 d0 = wmma2(a4, a5, u2);
            const hc_out_i32x8 d1 = wmma2(a4, a5, v2);
            if (!M8 || khalf == 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float s = __shfl(sc2, r0 + e, 32);
                    f0[e] = fmaf((float)d0[e], s, f0[e]);
                    f1[e] = fmaf((float)d1[e], s, f1[e]);
                }
            }
        }
        {
            const hc_out_i32x8 d0 = wmma2(a6, a7, u3);
            const hc_out_i32x8 d1 = wmma2(a6, a7, v3);
            if (!M8 || khalf == 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float s = __shfl(sc3, r0 + e, 32);
                    wr[(r0 + e) * 32 + lane16] = fmaf((float)d0[e], s, f0[e]);
                    wr[(r0 + e) * 32 + 16 + lane16] = fmaf((float)d1[e], s, f1[e]);
                }
            }
        }
        __syncthreads();

        if (wave < kRows && wave < R) {
            const uint32_t col = (cur_nt0 << 4u) + (uint32_t)lane;
            const float wsc = (float)__builtin_bit_cast(_Float16, p.sc[cur_pi][col]);
            const float *rp = sm_red + wave * 32 + lane;
            constexpr int kStep = kRows * 32;
            float tot = ((rp[0 * kStep] + rp[1 * kStep]) + (rp[2 * kStep] + rp[3 * kStep]))
                      + ((rp[4 * kStep] + rp[5 * kStep]) + (rp[6 * kStep] + rp[7 * kStep]))
                      + ((rp[8 * kStep] + rp[9 * kStep]) + (rp[10 * kStep] + rp[11 * kStep]))
                      + ((rp[12 * kStep] + rp[13 * kStep]) + (rp[14 * kStep] + rp[15 * kStep]));
            tot *= wsc;
            p.y[cur_pi][(size_t)wave * p.N[cur_pi] + col] = float_to_bf16(tot);
        }
        if (gp_n < total_pairs) {
            __syncthreads();
            cur_pi = nxt_pi; cur_nt0 = nxt_nt0; cur_w0 = nxt_w0; cur_w1 = nxt_w1;
        }
    }
}

#endif /* TF_DEVICE_WMMA_GFX12 */

} /* namespace q4_tp2_hc */

#endif /* Q4_TP2_HC_W128_HPP */
