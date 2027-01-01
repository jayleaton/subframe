/*
 * q4_tp2_hc_router.hpp — Shared Tp2HcWaitIu8Args + fused Phase-0 out_proj/o_proj (w128_iu8_pq) +
 * zero-Barrier-#0 WG-local packed-FP16 Phase-3 router257 WMMA + 16-WG parallel L2 reduce + select_compact.
 */
#ifndef Q4_TP2_HC_ROUTER_HPP
#define Q4_TP2_HC_ROUTER_HPP

#include "q4_tp2_moe_verify.hpp"

namespace q4_tp2_hc {

struct Tp2HcWaitIu8Args {
    uint16_t *h; const float *local_branch_f32; const uint16_t *inj_in; uint16_t *x_out;
    int8_t *x_q; float *x_sc; const float *scale;
    const int8_t *dn_q; const float *dn_sc; const int8_t *up_q; const float *up_sc;
    uint16_t *act; uint16_t *inj_out; uint16_t *mixed; void *work;
    const uint16_t *local_recv_base; uint32_t *local_flag; uint32_t *dev_epoch;
    const uint32_t *d_actual_M;
    uint16_t *const *tap_rings; const uint32_t *tap_pos; uint32_t tap_slot;
    uint32_t rank; size_t slot_u16; float eps; int rows; int n_down;
    /* Optional zero-launch per-32 int8 prequant outputs for downstream w128_iu8_pq (M <= 16). */
    int8_t *mixed_q;
    float *mixed_sc;
    /* Optional fused Phase-3 MoE router257 + select_compact outputs (M <= 16, wave-tiled w_router_packed). */
    const uint16_t *w_router_packed;
    float *router_part;
    float *router_y_out;
    float *router_wts;
    int *router_members;
    uint32_t *router_work_items;
    int *router_work_meta;
    unsigned int *router_done;
    /* Optional fused Phase-0 out_proj/o_proj (w128_iu8_pq_nt2_g64 -> local_branch_f32 + uint4 P2P push). */
    const int8_t *out_x_q;
    const float *out_x_sc;
    const void *out_w;
    const uint16_t *out_sc;
    float *out_branch_f32;
    uint16_t *peer_recv_base;
    uint32_t *peer_flag;
    uint32_t *dev_block_done;
    /* Optional double-buffered GDN Phase-00 completion barrier ([0..1]=cnt, [2]=slot). */
    uint32_t *gdn_done;
};

#if TF_DEVICE_WMMA_GFX12

using hc_out_i32x2 = int __attribute__((ext_vector_type(2)));
using hc_out_i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 hc_pack_f32x8_to_f16_u4(float4 a, float4 b) {
    const __half2 h0 = __floats2half2_rn(a.x, a.y);
    const __half2 h1 = __floats2half2_rn(a.z, a.w);
    const __half2 h2 = __floats2half2_rn(b.x, b.y);
    const __half2 h3 = __floats2half2_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

__device__ __forceinline__ uint2 hc_pack_f32x4_to_f16_u2(float4 v) {
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1));
}

__device__ __forceinline__ void hc_unpack_f16_u2(uint2 u, float (&v)[4]) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

__device__ __forceinline__ void hc_unpack_bf16x4(uint2 r, float (&v)[4]) {
    v[0] = __uint_as_float(r.x << 16u);
    v[1] = __uint_as_float(r.x & 0xFFFF0000u);
    v[2] = __uint_as_float(r.y << 16u);
    v[3] = __uint_as_float(r.y & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t hc_iu8_pack4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xff);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

__device__ __forceinline__ void hc_norm_quant_stream(
    const Tp2HcWaitIu8Args &a, const float *vals, const float *nw, int r, int s, int d0, int wave, int lane
) {
    using namespace tf_exl3;
    const long long base = ((long long)r * 4 + s) * 2048 + d0;
    const float tot = ((nw[0] + nw[1]) + (nw[2] + nw[3])) + ((nw[4] + nw[5]) + (nw[6] + nw[7]))
                    + ((nw[8] + nw[9]) + (nw[10] + nw[11])) + ((nw[12] + nw[13]) + (nw[14] + nw[15]));
    const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
    const float4 sc = *gl(reinterpret_cast<const float4 *>(a.scale + (long long)s * 2048 + d0));
    const float y0 = round_k<2>((vals[0] * rinv) * sc.x), y1 = round_k<2>((vals[1] * rinv) * sc.y);
    const float y2 = round_k<2>((vals[2] * rinv) * sc.z), y3 = round_k<2>((vals[3] * rinv) * sc.w);
    *reinterpret_cast<uint2 *>(a.x_out + base) = make_uint2(
        (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u),
        (uint32_t)float_to_bf16(y2) | ((uint32_t)float_to_bf16(y3) << 16u));
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) a.x_sc[(long long)r * 64 + s * 16 + wave] = amax * (1.0f / 127.0f);
    *reinterpret_cast<uint32_t *>(a.x_q + base) = hc_iu8_pack4(y0, y1, y2, y3, inv);
}

__device__ __forceinline__ void hc_inject_stream(
    const Tp2HcWaitIu8Args &a, const float *br, float (&vals)[4], float *nw_out, int r, int s, int d0, int lane
) {
    using namespace tf_exl3;
    const long long base = ((long long)r * 4 + s) * 2048 + d0;
    hc_unpack_bf16x4(*gl(reinterpret_cast<const uint2 *>(a.h + base)), vals);
    const float inj = bf16_to_float(a.inj_in[(long long)r * 4 + s]);
#pragma unroll
    for (int j = 0; j < 4; ++j) vals[j] = round_k<2>(vals[j] + round_k<2>(br[j] * inj));
    *reinterpret_cast<uint2 *>(a.h + base) = make_uint2(
        (uint32_t)float_to_bf16(vals[0]) | ((uint32_t)float_to_bf16(vals[1]) << 16u),
        (uint32_t)float_to_bf16(vals[2]) | ((uint32_t)float_to_bf16(vals[3]) << 16u));
    float sum = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) *nw_out = sum;
}

/* Fused Phase 0: 64-WG x 512T out_proj/o_proj (w128_iu8_pq_nt2_g64) -> local_branch_f32 + coalesced uint4 P2P push. */
template <int M_CAP, bool DO_GDN_WAIT = false, uint32_t WAIT_CNT = 16u>
__device__ __forceinline__ void tp2_hc_out_proj_phase0(
    const Tp2HcWaitIu8Args &a, float *sm_red, uint32_t ep, size_t p2p_off,
    int wg, int tid, int wave, int lane, int R, uint32_t gslot = 0u
) {
    using namespace tf_exl3;
    constexpr int M8 = (M_CAP == 8);
    constexpr int kRows = M8 ? 8 : 16;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt0 = (uint32_t)wg * 2u;
    const bool m_valid = M8 ? (lane16 < R && lane16 < 8) : (lane16 < R);
    const u32x4 *w0 = static_cast<const u32x4 *>(a.out_w) + ((size_t)nt0 * 64u) * 32u;
    const u32x4 *w1 = w0 + 64u * 32u;
    const uint32_t kg0 = (uint32_t)wave * 4u, bg0 = (uint32_t)wave * 2u;

    const u32x4 u0 = __builtin_nontemporal_load(gl(w0 + (size_t)(kg0 + 0u) * 32u + lane));
    const u32x4 u1 = __builtin_nontemporal_load(gl(w0 + (size_t)(kg0 + 1u) * 32u + lane));
    const u32x4 v0 = __builtin_nontemporal_load(gl(w1 + (size_t)(kg0 + 0u) * 32u + lane));
    const u32x4 v1 = __builtin_nontemporal_load(gl(w1 + (size_t)(kg0 + 1u) * 32u + lane));
    if constexpr (DO_GDN_WAIT) {
        if (tid == 0) {
            while (__scoped_atomic_load_n(a.gdn_done + gslot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < WAIT_CNT)
                __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    }
    const float sc0_r = m_valid ? a.out_x_sc[(size_t)bg0 * 16u + (uint32_t)lane16] : 0.0f;

    hc_out_i32x2 a0 = {0, 0}, a1 = {0, 0}, a2 = {0, 0}, a3 = {0, 0};
    if (m_valid) {
        const int8_t *xp = a.out_x_q + (size_t)lane16 * 2048u + (kg0 << 5u) + (uint32_t)(khalf * 8);
        a0 = *reinterpret_cast<const hc_out_i32x2 *>(xp);
        a1 = *reinterpret_cast<const hc_out_i32x2 *>(xp + 16u);
        a2 = *reinterpret_cast<const hc_out_i32x2 *>(xp + 32u);
        a3 = *reinterpret_cast<const hc_out_i32x2 *>(xp + 48u);
    }

    auto wmma4 = [&](const u32x4 &wa, const u32x4 &wb) __attribute__((always_inline)) -> hc_out_i32x8 {
        hc_out_i32x8 d = {};
        const hc_out_i32x2 b0 = { (int)wa[0], (int)wa[1] }, b1 = { (int)wa[2], (int)wa[3] };
        const hc_out_i32x2 b2 = { (int)wb[0], (int)wb[1] }, b3 = { (int)wb[2], (int)wb[3] };
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, d, false);
        return d;
    };

    const hc_out_i32x8 d0a = wmma4(u0, u1);
    const u32x4 u2 = __builtin_nontemporal_load(gl(w0 + (size_t)(kg0 + 2u) * 32u + lane));
    const u32x4 u3 = __builtin_nontemporal_load(gl(w0 + (size_t)(kg0 + 3u) * 32u + lane));
    const hc_out_i32x8 d1a = wmma4(v0, v1);
    const u32x4 v2 = __builtin_nontemporal_load(gl(w1 + (size_t)(kg0 + 2u) * 32u + lane));
    const u32x4 v3 = __builtin_nontemporal_load(gl(w1 + (size_t)(kg0 + 3u) * 32u + lane));
    const float sc1_r = m_valid ? a.out_x_sc[(size_t)(bg0 + 1u) * 16u + (uint32_t)lane16] : 0.0f;

    const int r0 = khalf * 8;
    float *wr = sm_red + (wave * kRows) * 32;
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float s0 = __shfl(sc0_r, r0 + e, 32);
            wr[(r0 + e) * 32 + lane16] = (float)d0a[e] * s0;
            wr[(r0 + e) * 32 + 16 + lane16] = (float)d1a[e] * s0;
        }
    }

    if (m_valid) {
        const int8_t *xp = a.out_x_q + (size_t)lane16 * 2048u + ((kg0 + 2u) << 5u) + (uint32_t)(khalf * 8);
        a0 = *reinterpret_cast<const hc_out_i32x2 *>(xp);
        a1 = *reinterpret_cast<const hc_out_i32x2 *>(xp + 16u);
        a2 = *reinterpret_cast<const hc_out_i32x2 *>(xp + 32u);
        a3 = *reinterpret_cast<const hc_out_i32x2 *>(xp + 48u);
    }
    const hc_out_i32x8 d0b = wmma4(u2, u3);
    const hc_out_i32x8 d1b = wmma4(v2, v3);
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float s1 = __shfl(sc1_r, r0 + e, 32);
            wr[(r0 + e) * 32 + lane16] = fmaf((float)d0b[e], s1, wr[(r0 + e) * 32 + lane16]);
            wr[(r0 + e) * 32 + 16 + lane16] = fmaf((float)d1b[e], s1, wr[(r0 + e) * 32 + 16 + lane16]);
        }
    }
    __syncthreads();

    if (wave < kRows && wave < R) {
        const uint32_t col = (nt0 << 4u) + (uint32_t)lane;
        const float wsc = (float)__builtin_bit_cast(_Float16, a.out_sc[col]);
        const float *rp = sm_red + wave * 32 + lane;
        constexpr int kStep = kRows * 32;
        float tot = ((rp[0 * kStep] + rp[1 * kStep]) + (rp[2 * kStep] + rp[3 * kStep]))
                  + ((rp[4 * kStep] + rp[5 * kStep]) + (rp[6 * kStep] + rp[7 * kStep]))
                  + ((rp[8 * kStep] + rp[9 * kStep]) + (rp[10 * kStep] + rp[11 * kStep]))
                  + ((rp[12 * kStep] + rp[13 * kStep]) + (rp[14 * kStep] + rp[15 * kStep]));
        tot *= wsc;
        const size_t idx = (size_t)wave * 2048u + col;
        a.out_branch_f32[idx] = tot;
        const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
        const uint32_t u_0 = h_lo | (__shfl_xor(h_lo, 1, 32) << 16u);
        const uint32_t u_1 = __shfl_xor(u_0, 2, 32);
        const uint32_t u_2 = __shfl_xor(u_0, 4, 32);
        const uint32_t u_3 = __shfl_xor(u_1, 4, 32);
        if ((lane & 7) == 0) {
            *reinterpret_cast<uint4 *>(a.peer_recv_base + p2p_off + idx) = make_uint4(u_0, u_1, u_2, u_3);
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            a.dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == 63u) {
            __scoped_atomic_store_n(a.dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if constexpr (DO_GDN_WAIT) {
                const uint32_t ng = gslot ^ 1u;
                __scoped_atomic_store_n(a.gdn_done + ng, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a.gdn_done + 2u, ng, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __scoped_atomic_store_n(a.dev_epoch + 42u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(a.peer_flag + 64u, ep, __ATOMIC_RELEASE);
        }
    }
}

__device__ __forceinline__ tf::exl3::f16x8 hc_load_bf16x8_as_f16x8(const uint16_t *p) {
    const tf::exl3::u32x4 u = *reinterpret_cast<const tf::exl3::u32x4 *>(p);
    tf::exl3::f16x8 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[2 * i + 0] = (_Float16)__uint_as_float((u[i] & 0xFFFFu) << 16u);
        r[2 * i + 1] = (_Float16)__uint_as_float(u[i] & 0xFFFF0000u);
    }
    return r;
}

/* 4-KS x 16-NT packed-FP16 Phase-3 router257: overlapped 16-WG ks wait -> 32 KiB L2 partial ->
 * lock-free 64->1 exit (0 spin-wait!) -> router_select_group_compact<512, NWORDS, 4>. */
template <int M_CAP>
__device__ __forceinline__ void tp2_hc_router257_phase3_packed(
    const Tp2HcWaitIu8Args &a,
    float *sm_g,
    q4_tp2_moe::RouterCompactSm<(M_CAP <= 8) ? 2 : 4> &sm_rc,
    int &sh_flag,
    int wg, int tid, int wave, int lane, int R
) {
    constexpr int NWORDS = (M_CAP <= 8) ? 2 : 4;
    const int ks = wg >> 4, nt = wg & 15;
    const int lane16 = lane & 15, khalf = lane >> 4;
    __shared__ uint32_t sh_rslot;

    /* Signal this WG's Phase-2 mixed[ks*512..+511] slice done, then OVERLAP w_router_packed HBM loads! */
    if (tid == 0) {
        sh_rslot = __scoped_atomic_load_n(a.router_done + 18u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    const uint32_t rslot = sh_rslot;
    if (tid == 0) {
        __scoped_atomic_fetch_add(a.router_done + rslot * 4u + (uint32_t)ks, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }

    const tf::exl3::u32x4 *wp = reinterpret_cast<const tf::exl3::u32x4 *>(a.w_router_packed)
                              + (size_t)(wg * 16 + wave) * 64u;
    const tf::exl3::u32x4 raw0 = __builtin_nontemporal_load(tf::exl3::gl(wp + lane));
    const tf::exl3::u32x4 raw1 = __builtin_nontemporal_load(tf::exl3::gl(wp + 32 + lane));
    const float w256 = (nt == 0)
        ? static_cast<float>(*tf::exl3::gl(reinterpret_cast<const _Float16 *>(
              a.w_router_packed + (size_t)256u * 2048u + (size_t)(ks * 512 + wave * 32 + lane))))
        : 0.0f;

    if (tid == 0) {
        while (__scoped_atomic_load_n(a.router_done + rslot * 4u + (uint32_t)ks, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const int k_base = ks * 512 + wave * 32;
    tf::exl3::f16x8 av0{ 0, 0, 0, 0, 0, 0, 0, 0 }, av1{ 0, 0, 0, 0, 0, 0, 0, 0 };
    if (lane16 < R) {
        const uint16_t *mp = a.mixed + (size_t)lane16 * 2048u + (size_t)(k_base + khalf * 8);
        av0 = hc_load_bf16x8_as_f16x8(mp);
        av1 = hc_load_bf16x8_as_f16x8(mp + 16);
    }
    tf::exl3::f32x8 acc = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, __builtin_bit_cast(tf::exl3::f16x8, raw0), acc);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, __builtin_bit_cast(tf::exl3::f16x8, raw1), acc);

    /* Reduce 16 waves in LDS sm_g (lower half: 16*M_CAP*16; upper half: 16*M_CAP for row 256). */
    constexpr int kHalf = 16 * M_CAP * 16;
    float *sm_w256 = sm_g + kHalf;
    if (!(M_CAP == 8 && khalf != 0)) {
        const int r0 = khalf * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = r0 + e;
            if (r < R) sm_g[(wave * M_CAP + r) * 16 + lane16] = acc[e];
        }
    }
    if (nt == 0) {
        for (int r = 0; r < R; ++r) {
            float s = bf16_to_float(a.mixed[(size_t)r * 2048u + (size_t)(k_base + lane)]) * w256;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
            if (lane == 0) sm_w256[wave * M_CAP + r] = s;
        }
    }
    __syncthreads();

    if (wave < R) {
        const int r = wave;
        if (lane < 16) {
            const float *sp = sm_g + r * 16 + lane;
            constexpr int kSt = M_CAP * 16;
            const float s0 = (sp[0 * kSt] + sp[1 * kSt]) + (sp[2 * kSt] + sp[3 * kSt]);
            const float s1 = (sp[4 * kSt] + sp[5 * kSt]) + (sp[6 * kSt] + sp[7 * kSt]);
            const float s2 = (sp[8 * kSt] + sp[9 * kSt]) + (sp[10 * kSt] + sp[11 * kSt]);
            const float s3 = (sp[12 * kSt] + sp[13 * kSt]) + (sp[14 * kSt] + sp[15 * kSt]);
            a.router_part[(size_t)(ks * R + r) * 257u + (size_t)(nt * 16 + lane)] = (s0 + s1) + (s2 + s3);
        } else if (nt == 0 && lane == 16) {
            const float *sp = sm_w256 + r;
            const float s0 = (sp[0 * M_CAP] + sp[1 * M_CAP]) + (sp[2 * M_CAP] + sp[3 * M_CAP]);
            const float s1 = (sp[4 * M_CAP] + sp[5 * M_CAP]) + (sp[6 * M_CAP] + sp[7 * M_CAP]);
            const float s2 = (sp[8 * M_CAP] + sp[9 * M_CAP]) + (sp[10 * M_CAP] + sp[11 * M_CAP]);
            const float s3 = (sp[12 * M_CAP] + sp[13 * M_CAP]) + (sp[14 * M_CAP] + sp[15 * M_CAP]);
            a.router_part[(size_t)(ks * R + r) * 257u + 256u] = (s0 + s1) + (s2 + s3);
        }
    }

    /* Single lock-free 64->1 exit counter (63 WGs exit immediately, 0 spin-wait!) -> SK=4 select_compact. */
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(
            a.router_done + 19u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_flag = (prev == 63u) ? 1 : 0;
        if (sh_flag) {
            __scoped_atomic_store_n(a.router_done + 19u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            const uint32_t nr = rslot ^ 1u;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k)
                __scoped_atomic_store_n(a.router_done + nr * 4u + k, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(a.router_done + 18u, nr, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();
    if (!sh_flag) return;

    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    q4_tp2_moe::router_select_group_compact<512, NWORDS, 4>(
        sm_rc, a.router_part, a.router_wts, a.router_members,
        a.router_work_items, a.router_work_meta, R, 256, 8, 1, 0);
}

#endif /* TF_DEVICE_WMMA_GFX12 */

} /* namespace q4_tp2_hc */

#endif /* Q4_TP2_HC_ROUTER_HPP */
