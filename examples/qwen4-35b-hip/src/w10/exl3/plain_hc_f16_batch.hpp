// GFX12 1-Launch 64-WG x 16-Wave (512-thread) Native FP16 WMMA HC kernel (M = 2..64)
// plus standalone non-planar FP16 WMMA gates+mix fallback (`q4_w10_hc_gates_mix_f16_wmma`).
// Zero INT8 quantization of weights or activations, inline DFlash2 tap capture, 0 VGPR spills.

#pragma once

#include "plain_hc_f16_m1.hpp"

namespace tf_exl3 {

struct Hc1LaunchF16Args {
    uint16_t *h, *x_out, *x_f16, *act, *inj_out, *mixed;
    const uint16_t *branch, *inj_in, *dn_f16, *up_f16;
    const float *scale;
    void *work;
    float eps;
    int rows, n_down, tap_slot;
    uint16_t* const* tap_slot_rings;
    const uint32_t *tap_pos;
    uint32_t tap_n_taps, tap_ring_rows;
};

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void hc_f16_unpack_bf16x4(uint2 r, float (&v)[4]) {
    v[0] = __uint_as_float(r.x << 16u);
    v[1] = __uint_as_float(r.x & 0xFFFF0000u);
    v[2] = __uint_as_float(r.y << 16u);
    v[3] = __uint_as_float(r.y & 0xFFFF0000u);
}

__device__ __forceinline__ float hc_f16_dpp_sum32(float v) {
    v += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 0xf, 0xf, true)));
    v += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 0xf, 0xf, true)));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0x32107654u, 0xba98fedcu, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0xfedcba98u, 0x76543210u, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false));
    return v;
}

template <int M_CAP>
__device__ __forceinline__ void hc_1launch_f16_wmma_body(const Hc1LaunchF16Args& a) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    constexpr int KS = 4, NW = 16, kTileStride = 272;
    constexpr int MT = (M_CAP == 64) ? 4 : ((M_CAP == 32) ? 2 : 1);
    constexpr int N_MH = (M_CAP == 64) ? 2 : 1;
    constexpr int MT_STEP = (M_CAP == 64) ? 2 : MT;
    constexpr int M_G = (M_CAP == 8) ? 8 : 16;
    constexpr int HALF_ROWS = (M_CAP == 64) ? 32 : M_CAP;
    constexpr int s_stride = MT * kTileStride;

    const int wg = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int R = a.rows;

    __shared__ union {
        float norm[NW];
        __attribute__((aligned(16))) uint16_t xs_f16[NW][HALF_ROWS * 32]; // <= 32 KiB
        __attribute__((aligned(16))) float red[NW][MT_STEP * M_G][17];
        __attribute__((aligned(16))) uint16_t act_f16[HALF_ROWS][LOW];    // <= 16 KiB
        __attribute__((aligned(16))) float g[STREAMS][4][M_G][32];
    } sm;
    __shared__ int sh_last;

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);

    // ===== Phase 0: fused residual inject + RMSNorm -> BF16 x_out + FP16 x_f16[kb, r, 128] =====
    const int n_norm = R * STREAMS;
    const int n_norm_wgs = (n_norm < 64) ? n_norm : 64;
    if (wg < n_norm_wgs) {
        const int d0 = tid * 4;
        const int s_wg = wg & 3;
        const float4 sc = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s_wg * 2048 + d0));
        for (int wi = wg; wi < n_norm; wi += 64) {
            const int r = wi >> 2;
            const long long base = ((long long)r * 4 + s_wg) * 2048 + d0;
            const uint2 rh = *gl(reinterpret_cast<const uint2*>(a.h + base));
            float vals[4];
            hc_f16_unpack_bf16x4(rh, vals);
            if (a.branch != nullptr) {
                const float inj = bf16_to_float(a.inj_in[(long long)r * 4 + s_wg]);
                const uint2 rb = *gl(reinterpret_cast<const uint2*>(a.branch + (long long)r * 2048 + d0));
                float bf[4];
                hc_f16_unpack_bf16x4(rb, bf);
                vals[0] = fmaf(bf[0], inj, vals[0]);
                vals[1] = fmaf(bf[1], inj, vals[1]);
                vals[2] = fmaf(bf[2], inj, vals[2]);
                vals[3] = fmaf(bf[3], inj, vals[3]);
                const uint2 ho = make_uint2(
                    (uint32_t)float_to_bf16(vals[0]) | ((uint32_t)float_to_bf16(vals[1]) << 16u),
                    (uint32_t)float_to_bf16(vals[2]) | ((uint32_t)float_to_bf16(vals[3]) << 16u)
                );
                *reinterpret_cast<uint2*>(a.h + base) = ho;
                hc_f16_unpack_bf16x4(ho, vals);
            }
            float sum = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
            sum = hc_f16_dpp_sum32(sum);
            if (lane == 0) sm.norm[wave] = sum;
            lds_barrier();
            const float tot = ((sm.norm[0] + sm.norm[1]) + (sm.norm[2] + sm.norm[3]))
                            + ((sm.norm[4] + sm.norm[5]) + (sm.norm[6] + sm.norm[7]))
                            + ((sm.norm[8] + sm.norm[9]) + (sm.norm[10] + sm.norm[11]))
                            + ((sm.norm[12] + sm.norm[13]) + (sm.norm[14] + sm.norm[15]));
            const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
            const float y0 = (vals[0] * rinv) * sc.x;
            const float y1 = (vals[1] * rinv) * sc.y;
            const float y2 = (vals[2] * rinv) * sc.z;
            const float y3 = (vals[3] * rinv) * sc.w;
            const uint2 xh = make_uint2(
                __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(
                    fminf(fmaxf(y0, -65504.f), 65504.f), fminf(fmaxf(y1, -65504.f), 65504.f)))),
                __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(
                    fminf(fmaxf(y2, -65504.f), 65504.f), fminf(fmaxf(y3, -65504.f), 65504.f))))
            );
            *reinterpret_cast<uint2*>(a.x_out + base) = xh;
            const int kb_w = s_wg * 16 + wave;
            *reinterpret_cast<uint2*>(a.x_f16 + ((long long)kb_w * R + r) * 128 + lane * 4) = xh;
            if (wi + 64 < n_norm) lds_barrier();
        }
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __scoped_atomic_fetch_add(flags + 16, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }

    // Pre-issue first two dn_f16 512B bursts BEFORE Phase-0 spin-wait.
    const int nt = wg & 15;
    const int ks = wg >> 4;
    const int col0 = nt * 16;
    const int kb_g = ks * NW + wave;
    const int k_wave = kb_g * 128;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;

    const u32x4* dn_kb = reinterpret_cast<const u32x4*>(a.dn_f16)
                       + ((long long)nt * 512 + kb_g * 8) * 32;
    u32x4 dn_pf0 = __builtin_nontemporal_load(gl(dn_kb + 0 * 32 + lane));
    u32x4 dn_pf1 = __builtin_nontemporal_load(gl(dn_kb + 1 * 32 + lane));

    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + 16, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)n_norm_wgs) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();

    // ===== Phase 1: Native FP16 WMMA W_down + gates (4 x c32 sub-passes, 0 VGPR spills) =====
    u32x4 uw0_pf{}, uw1_pf{};
    {
        const int x_r0 = lane >> 2;
        const int x_u8 = lane & 3; // 0..3 -> 8 FP16s = 16B each -> 32 FP16s per row
        float* dst_p = part + ((long long)nt * KS + ks) * s_stride;
        const int rr = tid >> 4;
        const int cc = tid & 15;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 32;
            const int r_hi = ((r_lo + 32) < R) ? (r_lo + 32) : R;
            hc_f32x8 d_blk[MT_STEP], d_inj[MT_STEP];
#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) { d_blk[tl] = hc_f32x8{}; d_inj[tl] = hc_f32x8{}; }

            u32x4 w0 = (mh == 0) ? dn_pf0 : __builtin_nontemporal_load(gl(dn_kb + 0 * 32 + lane));
            u32x4 w1 = (mh == 0) ? dn_pf1 : __builtin_nontemporal_load(gl(dn_kb + 1 * 32 + lane));

#pragma clang loop unroll(disable)
            for (int hh = 0; hh < 4; ++hh) {
                const u32x4 cur0 = w0, cur1 = w1;
                if (hh + 1 < 4) {
                    w0 = __builtin_nontemporal_load(gl(dn_kb + ((hh + 1) * 2 + 0) * 32 + lane));
                    w1 = __builtin_nontemporal_load(gl(dn_kb + ((hh + 1) * 2 + 1) * 32 + lane));
                }
                const uint16_t* xh_kb = a.x_f16 + ((long long)kb_g * R) * 128 + hh * 32 + x_u8 * 8;
                for (int r = r_lo + x_r0; r < r_hi; r += 8) {
                    const int rl = r - r_lo;
                    const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(xh_kb + (long long)r * 128));
                    *reinterpret_cast<u32x4*>(&sm.xs_f16[wave][rl * 32 + ((x_u8 ^ (rl & 3)) * 8)]) = xv;
                }
                __builtin_amdgcn_wave_barrier();

                const hc_f16x8 wb0 = __builtin_bit_cast(hc_f16x8, cur0);
                const hc_f16x8 wb1 = __builtin_bit_cast(hc_f16x8, cur1);
                hc_f16x8 bi0 = hc_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
                hc_f16x8 bi1 = hc_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
                if (do_inj && wm_c == 0) {
                    const uint16_t* ip = a.dn_f16 + (long long)(LOW + nt) * K + k_wave + hh * 32 + 8 * wm_h;
                    bi0 = __builtin_bit_cast(hc_f16x8, *gl(reinterpret_cast<const u32x4*>(ip)));
                    bi1 = __builtin_bit_cast(hc_f16x8, *gl(reinterpret_cast<const u32x4*>(ip + 16)));
                }
#pragma unroll
                for (int tl = 0; tl < MT_STEP; ++tl) {
                    const int rr_l = tl * 16 + wm_m;
                    const int mr = (r_lo + rr_l < r_hi) ? rr_l : 0;
                    const hc_f16x8 xa0 = *reinterpret_cast<const hc_f16x8*>(
                        &sm.xs_f16[wave][mr * 32 + (((0 + wm_h) ^ (mr & 3)) * 8)]);
                    const hc_f16x8 xa1 = *reinterpret_cast<const hc_f16x8*>(
                        &sm.xs_f16[wave][mr * 32 + (((2 + wm_h) ^ (mr & 3)) * 8)]);
                    d_blk[tl] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb0, d_blk[tl]);
                    d_blk[tl] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb1, d_blk[tl]);
                    if (do_inj) {
                        d_inj[tl] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, bi0, d_inj[tl]);
                        d_inj[tl] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, bi1, d_inj[tl]);
                    }
                }
                __builtin_amdgcn_wave_barrier();
            }

            lds_barrier();
#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) {
                const int r_base = (mh * 2 + tl) * 16;
                if (!(M_CAP == 8 && wm_h != 0)) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = 8 * wm_h + e;
                        const int rg = r_base + r;
                        if (rg < R) {
                            sm.red[wave][tl * M_G + r][wm_c] = d_blk[tl][e];
                            if (do_inj && wm_c == 0) sm.red[wave][tl * M_G + r][16] = d_inj[tl][e];
                        }
                    }
                }
            }
            lds_barrier();
            if (rr < MT_STEP * M_G) {
                const int tl = rr >> 4;
                const int rl = rr & 15;
                const int mt = mh * 2 + tl;
                if (mt * 16 + rl < R) {
                    const float s0 = (sm.red[0][rr][cc] + sm.red[1][rr][cc]) + (sm.red[2][rr][cc] + sm.red[3][rr][cc]);
                    const float s1 = (sm.red[4][rr][cc] + sm.red[5][rr][cc]) + (sm.red[6][rr][cc] + sm.red[7][rr][cc]);
                    const float s2 = (sm.red[8][rr][cc] + sm.red[9][rr][cc]) + (sm.red[10][rr][cc] + sm.red[11][rr][cc]);
                    const float s3 = (sm.red[12][rr][cc] + sm.red[13][rr][cc]) + (sm.red[14][rr][cc] + sm.red[15][rr][cc]);
                    dst_p[mt * kTileStride + rl * 16 + cc] = (s0 + s1) + (s2 + s3);
                }
            }
            if (do_inj && tid < MT_STEP * M_G) {
                const int tl = tid >> 4;
                const int rl = tid & 15;
                const int mt = mh * 2 + tl;
                if (mt * 16 + rl < R) {
                    const float s0 = (sm.red[0][tid][16] + sm.red[1][tid][16]) + (sm.red[2][tid][16] + sm.red[3][tid][16]);
                    const float s1 = (sm.red[4][tid][16] + sm.red[5][tid][16]) + (sm.red[6][tid][16] + sm.red[7][tid][16]);
                    const float s2 = (sm.red[8][tid][16] + sm.red[9][tid][16]) + (sm.red[10][tid][16] + sm.red[11][tid][16]);
                    const float s3 = (sm.red[12][tid][16] + sm.red[13][tid][16]) + (sm.red[14][tid][16] + sm.red[15][tid][16]);
                    dst_p[mt * kTileStride + 256 + rl] = (s0 + s1) + (s2 + s3);
                }
            }
            if (mh + 1 < N_MH) lds_barrier();
        }
        __syncthreads();

        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const unsigned int prev = __scoped_atomic_fetch_add(flags + nt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            sh_last = (prev == (unsigned int)(KS - 1)) ? 1 : 0;
            if (sh_last) __scoped_atomic_store_n(flags + nt, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (sh_last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const float* base_p = part + (long long)nt * KS * s_stride;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r_base = mt * 16;
                if (rr < M_G && r_base + rr < R) {
                    const int idx = mt * kTileStride + rr * 16 + cc;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = sum * 0.25f;
                    a.act[(long long)(r_base + rr) * LOW + col0 + cc] =
                        hc_f32_to_f16_clamped(v_out * __builtin_amdgcn_rcpf(1.0f + __expf(-v_out)));
                }
                if (do_inj && a.inj_out != nullptr && tid < M_G && r_base + tid < R) {
                    const int idx = mt * kTileStride + 256 + tid;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = sum * 0.25f;
                    a.inj_out[(long long)(r_base + tid) * STREAMS + nt] =
                        float_to_bf16(2.f * __builtin_amdgcn_rcpf(1.0f + __expf(-v_out)));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __scoped_atomic_fetch_add(flags + 17, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }

        // Pre-issue first pp=0 up_f16 loads (tile A & tile B) before Phase-1 barrier!
        {
            const int q_p = wg >> 5;
            const int dp_p = wg & 31;
            const int s_p = wave >> 2;
            const int sub_p = wave & 3;
            const long long up_off_p = ((long long)s_p * 32 + dp_p) * 64;
            const int bp_p = q_p * 16 + sub_p * 4;
            const u32x4* up_base = reinterpret_cast<const u32x4*>(a.up_f16) + (long long)bp_p * 8192 + up_off_p;
            uw0_pf = __builtin_nontemporal_load(gl(up_base + 0 * 32 + lane));
            uw1_pf = __builtin_nontemporal_load(gl(up_base + 1 * 32 + lane));
        }

        if (tid == 0) {
            while (__scoped_atomic_load_n(flags + 17, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u) {
                __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if (__scoped_atomic_fetch_add(flags + 18, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == 63u) {
                __scoped_atomic_store_n(flags + 16, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 17, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 18, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
    }

    // ===== Phase 2: 4-pp/wave Native FP16 WMMA W_up + sigmoid mix + optional DFlash2 tap =====
    {
        const int d0 = wg * 32;
        const int q_p = wg >> 5;
        const int dp_p = wg & 31;
        const int s = wave >> 2;
        const int sub = wave & 3;
        const long long up_off = ((long long)s * 32 + dp_p) * 64;
        const int bp = q_p * 16 + sub * 4;
        const u32x4* up_base = reinterpret_cast<const u32x4*>(a.up_f16) + (long long)bp * 8192 + up_off;
        const int d = lane;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 32;
            const int r_hi = ((r_lo + 32) < R) ? (r_lo + 32) : R;
            for (int r = r_lo + wave; r < r_hi; r += NW) {
                const int rl = r - r_lo;
                const u32x4 v = *gl(reinterpret_cast<const u32x4*>(a.act + (long long)r * LOW + lane * 8));
                *reinterpret_cast<u32x4*>(&sm.act_f16[rl][((lane ^ (rl & 7)) * 8)]) = v;
            }
            lds_barrier();

            hc_f32x8 da[MT_STEP], db[MT_STEP];
#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) { da[tl] = hc_f32x8{}; db[tl] = hc_f32x8{}; }

            u32x4 wa_r = (mh == 0) ? uw0_pf : __builtin_nontemporal_load(gl(up_base + 0 * 32 + lane));
            u32x4 wb_r = (mh == 0) ? uw1_pf : __builtin_nontemporal_load(gl(up_base + 1 * 32 + lane));
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, wa_r);
                const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, wb_r);
                if (pp + 1 < 4) {
                    const u32x4* np = up_base + (long long)(pp + 1) * 8192;
                    wa_r = __builtin_nontemporal_load(gl(np + 0 * 32 + lane));
                    wb_r = __builtin_nontemporal_load(gl(np + 1 * 32 + lane));
                }
                const int p_g = sub * 4 + pp;
#pragma unroll
                for (int tl = 0; tl < MT_STEP; ++tl) {
                    const int rr_l = tl * 16 + wm_m;
                    const int mr = (r_lo + rr_l < r_hi) ? rr_l : 0;
                    const int u_sw = (p_g * 2 + wm_h) ^ (mr & 7);
                    const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8*>(&sm.act_f16[mr][u_sw * 8]);
                    da[tl] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wa, da[tl]);
                    db[tl] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb, db[tl]);
                }
            }

#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) {
                const int mt = mh * 2 + tl;
                const int r_base = mt * 16;
                lds_barrier();
                if (!(M_CAP == 8 && wm_h != 0) && r_base + 8 * wm_h < R) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = 8 * wm_h + e;
                        if (r_base + r < R) {
                            sm.g[s][sub][r][wm_c] = da[tl][e];
                            sm.g[s][sub][r][16 + wm_c] = db[tl][e];
                        }
                    }
                }
                lds_barrier();
                if (wave < M_G) {
                    const int r = r_base + wave;
                    if (r < R) {
                        const uint16_t* xr = a.x_out + (long long)r * K + d0 + d;
                        const float g0 = (sm.g[0][0][wave][d] + sm.g[0][1][wave][d]) + (sm.g[0][2][wave][d] + sm.g[0][3][wave][d]);
                        const float g1 = (sm.g[1][0][wave][d] + sm.g[1][1][wave][d]) + (sm.g[1][2][wave][d] + sm.g[1][3][wave][d]);
                        const float g2 = (sm.g[2][0][wave][d] + sm.g[2][1][wave][d]) + (sm.g[2][2][wave][d] + sm.g[2][3][wave][d]);
                        const float g3 = (sm.g[3][0][wave][d] + sm.g[3][1][wave][d]) + (sm.g[3][2][wave][d] + sm.g[3][3][wave][d]);
                        const uint16_t mv = hc_mix_one_f16(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
                        a.mixed[(long long)r * DIMS + d0 + d] = mv;
                        if (a.tap_slot >= 0 && a.tap_slot_rings != nullptr) {
                            uint16_t* ring = a.tap_slot_rings[r];
                            if (ring != nullptr) {
                                const uint32_t slot_r = a.tap_pos[r] % a.tap_ring_rows;
                                ring[((size_t)slot_r * a.tap_n_taps + (uint32_t)a.tap_slot) * DIMS + d0 + d] = mv;
                            }
                        }
                    }
                }
            }
            if (mh + 1 < N_MH) lds_barrier();
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

// Standalone non-planar fallback (when x_norm is already materialized, arbitrary rows):
// Grid: dim3(1, (rows + 15) / 16), 256T -> computes act_f16[rows, 256] & inj_out[rows, 4].
__global__ void __launch_bounds__(256)
q4_w10_hc_gates_f16_xnorm_b(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ dn_f16,
    uint16_t*       __restrict__ act_f16,
    uint16_t*       __restrict__ inj_out,
    int rows, int n_down
) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int K = 8192, LOW = 256, STREAMS = 4;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int m0 = blockIdx.y * 16;
    const int R = min(16, rows - m0);
    if (R <= 0) return;

    const int nt0 = wave * 2, nt1 = nt0 + 1;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const bool do_inj = (n_down > LOW && wave == 0);
    __shared__ __attribute__((aligned(16))) uint16_t sm_x[16][64];

    hc_f32x8 acc0 = hc_f32x8{}, acc1 = hc_f32x8{}, inj_acc = hc_f32x8{};
    const u32x4* p0 = reinterpret_cast<const u32x4*>(dn_f16) + (long long)nt0 * 512 * 32 + lane;
    const u32x4* p1 = reinterpret_cast<const u32x4*>(dn_f16) + (long long)nt1 * 512 * 32 + lane;

    const int xr = tid >> 3, xc = (tid & 7) * 8;
    const int rr = min(xr, R - 1);
    for (int k64 = 0; k64 < K / 64; ++k64) {
        if (xr < 16) {
            const u32x4 raw = *gl(reinterpret_cast<const u32x4*>(x_bf16 + (long long)(m0 + rr) * K + k64 * 64 + xc));
            float vf[8];
            unpack_bf16x8(raw, vf);
            *reinterpret_cast<u32x4*>(&sm_x[xr][xc]) = hc_pack8_f16(vf);
        }
        lds_barrier();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kt = k64 * 4 + s;
            const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8*>(&sm_x[wm_m][s * 16 + 8 * wm_h]);
            const hc_f16x8 wb0 = __builtin_bit_cast(hc_f16x8, *gl(p0 + kt * 32));
            const hc_f16x8 wb1 = __builtin_bit_cast(hc_f16x8, *gl(p1 + kt * 32));
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb1, acc1);
            if (do_inj) {
                const hc_f16x8 wi = (wm_c < STREAMS)
                    ? __builtin_bit_cast(hc_f16x8, *gl(reinterpret_cast<const u32x4*>(
                        dn_f16 + (long long)(LOW + wm_c) * K + kt * 16 + 8 * wm_h)))
                    : hc_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
                inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wi, inj_acc);
            }
        }
        lds_barrier();
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) {
            const float v0 = acc0[e] * 0.25f, v1 = acc1[e] * 0.25f;
            act_f16[(long long)(m0 + r) * LOW + nt0 * 16 + wm_c] = hc_f32_to_f16_clamped(silu(v0));
            act_f16[(long long)(m0 + r) * LOW + nt1 * 16 + wm_c] = hc_f32_to_f16_clamped(silu(v1));
            if (do_inj && wm_c < STREAMS && inj_out != nullptr) {
                inj_out[(long long)(m0 + r) * STREAMS + wm_c] = float_to_bf16(2.f * sigmoid(inj_acc[e] * 0.25f));
            }
        }
    }
#else
    (void)x_bf16; (void)dn_f16; (void)act_f16; (void)inj_out; (void)rows; (void)n_down; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256)
q4_w10_hc_mix_f16_xnorm_b(
    const uint16_t* __restrict__ act_f16,
    const uint16_t* __restrict__ up_f16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t*       __restrict__ mixed,
    int rows
) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int m0 = blockIdx.y * 32;
    const int R = min(32, rows - m0);
    if (R <= 0) return;

    __shared__ __attribute__((aligned(16))) uint16_t sm_act[32][LOW];
    const int ar = tid >> 5, au = tid & 31;
    for (int r = ar; r < R; r += 8) {
        *reinterpret_cast<u32x4*>(&sm_act[r][au * 8]) =
            *gl(reinterpret_cast<const u32x4*>(act_f16 + (long long)(m0 + r) * LOW + au * 8));
    }
    lds_barrier();

    const int q = bx >> 3, dp_loc = wave & 3, mt = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc;
    const int d0_w = bx * 128 + dp_loc * 32;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;

    hc_f32x8 pa = hc_f32x8{}, pb = hc_f32x8{};
    const int r_base = mt * 16;
    const int rm = (r_base + wm_m < R) ? (r_base + wm_m) : 0;
    for (int s = 0; s < STREAMS; ++s) {
        hc_f32x8 ga = hc_f32x8{}, gb = hc_f32x8{};
        const u32x4* up_s = reinterpret_cast<const u32x4*>(up_f16)
                          + (long long)q * 16 * 8192 + ((long long)s * 32 + d_pair) * 64;
        for (int p = 0; p < 16; ++p) {
            const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8*>(&sm_act[rm][p * 16 + 8 * wm_h]);
            const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, *gl(up_s + (long long)p * 8192 + 0 * 32 + lane));
            const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, *gl(up_s + (long long)p * 8192 + 1 * 32 + lane));
            ga = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wa, ga);
            gb = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb, gb);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rloc = r_base + 8 * wm_h + e;
            if (rloc < R) {
                const uint16_t* xr = x_bf16 + (long long)(m0 + rloc) * K + s * DIMS + d0_w;
                pa[e] = fmaf(sigmoid(ga[e]), bf16_to_float(xr[wm_c]), pa[e]);
                pb[e] = fmaf(sigmoid(gb[e]), bf16_to_float(xr[16 + wm_c]), pb[e]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int rloc = r_base + 8 * wm_h + e;
        if (rloc < R) {
            mixed[(long long)(m0 + rloc) * DIMS + d0_w + wm_c] = float_to_bf16(pa[e] * 0.25f);
            mixed[(long long)(m0 + rloc) * DIMS + d0_w + 16 + wm_c] = float_to_bf16(pb[e] * 0.25f);
        }
    }
#else
    (void)act_f16; (void)up_f16; (void)x_bf16; (void)mixed; (void)rows; __builtin_trap();
#endif
}

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_f16_wmma_m8_b(const tf_exl3::Hc1LaunchF16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_f16_wmma_body<8>(a);
#else
    (void)a; __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_f16_wmma_mt1_b(const tf_exl3::Hc1LaunchF16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_f16_wmma_body<16>(a);
#else
    (void)a; __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_f16_wmma_mt2_b(const tf_exl3::Hc1LaunchF16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_f16_wmma_body<32>(a);
#else
    (void)a; __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_f16_wmma_m64_b(const tf_exl3::Hc1LaunchF16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_f16_wmma_body<64>(a);
#else
    (void)a; __builtin_trap();
#endif
}
