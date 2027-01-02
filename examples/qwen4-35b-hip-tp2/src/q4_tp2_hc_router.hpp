/*
 * q4_tp2_hc_router.hpp — Shared Tp2HcWaitF16Args + lossless exact-FP32 AR stream inject/norm +
 * packed-FP16 Phase-3 router257 WMMA + 16-WG parallel L2 reduce + select_compact.
 */
#ifndef Q4_TP2_HC_ROUTER_HPP
#define Q4_TP2_HC_ROUTER_HPP

#include "q4_tp2_moe_verify.hpp"

namespace q4_tp2_hc {

struct Tp2HcWaitF16Args {
    uint16_t *h; const float *local_branch_f32; const uint16_t *inj_in; uint16_t *x_out;
    const float *scale;
    const uint16_t *dn_f16; const uint16_t *up_f16;
    uint16_t *act; uint16_t *inj_out; uint16_t *mixed; void *work;
    const float *local_recv_f32; uint32_t *local_flag; uint32_t *dev_epoch;
    const uint32_t *d_actual_M;
    uint16_t *const *tap_rings; const uint32_t *tap_pos; uint32_t tap_slot;
    uint32_t rank; size_t slot_f32; float eps; int rows; int n_down;
    /* Optional fused Phase-3 MoE router257 + select_compact outputs (M <= 16, wave-tiled w_router_packed). */
    const uint16_t *w_router_packed;
    float *router_part;
    float *router_y_out;
    float *router_wts;
    int *router_members;
    uint32_t *router_work_items;
    int *router_work_meta;
    unsigned int *router_done;
};

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void hc_unpack_bf16x4(uint2 r, float (&v)[4]) {
    v[0] = __uint_as_float(r.x << 16u);
    v[1] = __uint_as_float(r.x & 0xFFFF0000u);
    v[2] = __uint_as_float(r.y << 16u);
    v[3] = __uint_as_float(r.y & 0xFFFF0000u);
}

__device__ __forceinline__ void hc_norm_stream_bf16(
    const Tp2HcWaitF16Args &a, const float *vals, const float *nw, int r, int s, int d0
) {
    using namespace tf_exl3;
    const long long base = ((long long)r * 4 + s) * 2048 + d0;
    const float tot = ((nw[0] + nw[1]) + (nw[2] + nw[3])) + ((nw[4] + nw[5]) + (nw[6] + nw[7]))
                    + ((nw[8] + nw[9]) + (nw[10] + nw[11])) + ((nw[12] + nw[13]) + (nw[14] + nw[15]));
    const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
    const float4 sc = *gl(reinterpret_cast<const float4 *>(a.scale + (long long)s * 2048 + d0));
    const float y0 = (vals[0] * rinv) * sc.x, y1 = (vals[1] * rinv) * sc.y;
    const float y2 = (vals[2] * rinv) * sc.z, y3 = (vals[3] * rinv) * sc.w;
    *reinterpret_cast<uint2 *>(a.x_out + base) = make_uint2(
        (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u),
        (uint32_t)float_to_bf16(y2) | ((uint32_t)float_to_bf16(y3) << 16u));
}

__device__ __forceinline__ void hc_inject_stream(
    const Tp2HcWaitF16Args &a, const float *br, float (&vals)[4], float *nw_out, int r, int s, int d0, int lane
) {
    using namespace tf_exl3;
    const long long base = ((long long)r * 4 + s) * 2048 + d0;
    hc_unpack_bf16x4(*gl(reinterpret_cast<const uint2 *>(a.h + base)), vals);
    const float inj = bf16_to_float(a.inj_in[(long long)r * 4 + s]);
#pragma unroll
    for (int j = 0; j < 4; ++j) vals[j] = fmaf(br[j], inj, vals[j]);
    *reinterpret_cast<uint2 *>(a.h + base) = make_uint2(
        (uint32_t)float_to_bf16(vals[0]) | ((uint32_t)float_to_bf16(vals[1]) << 16u),
        (uint32_t)float_to_bf16(vals[2]) | ((uint32_t)float_to_bf16(vals[3]) << 16u));
    float sum = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) *nw_out = sum;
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

/* 4-KS x 16-NT packed-FP16 Phase-3 router257 -> 32 KiB L2 partial -> 64->1 exit -> select_compact. */
template <int M_CAP>
__device__ __forceinline__ void tp2_hc_router257_phase3_packed(
    const Tp2HcWaitF16Args &a,
    float *sm_g,
    q4_tp2_moe::RouterCompactSm<(M_CAP <= 8) ? 2 : 4> &sm_rc,
    int &sh_flag,
    int wg, int tid, int wave, int lane, int R
) {
    constexpr int NWORDS = (M_CAP <= 8) ? 2 : 4;
    const int ks = wg >> 4, nt = wg & 15;
    const int lane16 = lane & 15, khalf = lane >> 4;
    __shared__ uint32_t sh_rslot;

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
