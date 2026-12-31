// GFX12 1-Launch 64-WG x 16-Wave (512-thread) Fused INT8 WMMA HC kernel (M = 2..64):
//   - 1 WG/CU (100% deadlock-free) with 4 waves/SIMD (2x HBM latency hiding vs 8-wave).
//   - Phase 0: fused residual inject + RMSNorm + 1-wave-per-128 INT8 quantize.
//   - Phase 1 (16 nt x 4 ks x 16 waves = 1024 waves): 1 kb/wave, all 4 dn_q + inj loads up-front.
//   - Phase 2 (64 WGs x 16 waves = 1024 waves): 4 pp/wave, all 4 up_q loads up-front + sigmoid mix.

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct Hc1LaunchIu8Args {
    uint16_t* h;
    const uint16_t* branch;
    const uint16_t* inj_in;
    uint16_t* x_out;
    int8_t* x_q;
    float* x_sc;
    const float* scale;
    const int8_t* dn_q;
    const float* dn_sc;
    const int8_t* up_q;
    const float* up_sc;
    uint16_t* act;
    uint16_t* inj_out;
    uint16_t* mixed;
    void* work;
    float eps;
    int rows;
    int n_down;
    uint16_t* const* tap_slot_rings;
    const uint32_t* tap_pos;
    int tap_slot;
    uint32_t tap_n_taps;
    uint32_t tap_ring_rows;
};

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void hc_unpack_bf16x4(uint2 r, float (&v)[4]) {
    v[0] = __uint_as_float(r.x << 16u);
    v[1] = __uint_as_float(r.x & 0xFFFF0000u);
    v[2] = __uint_as_float(r.y << 16u);
    v[3] = __uint_as_float(r.y & 0xFFFF0000u);
}

__device__ __forceinline__ float hc_dpp_sum32(float v) {
    v += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 0xf, 0xf, true)));
    v += __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 0xf, 0xf, true)));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0x32107654u, 0xba98fedcu, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0xfedcba98u, 0x76543210u, false, false));
    v += __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false));
    return v;
}

__device__ __forceinline__ float hc_dpp_max16(float v) {
    v = fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 0xf, 0xf, true))));
    v = fmaxf(v, __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 0xf, 0xf, true))));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0x32107654u, 0xba98fedcu, false, false)));
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), 0xfedcba98u, 0x76543210u, false, false)));
    return v;
}

__device__ __forceinline__ float hc_dpp_max32(float v) {
    v = hc_dpp_max16(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u, false, false)));
    return v;
}

template <int M_CAP>
__device__ __forceinline__ void hc_1launch_iu8_wmma_body(const Hc1LaunchIu8Args& a) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    constexpr int N_KB = 64, KS = 4, NW = 16, kTileStride = 272;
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
        __attribute__((aligned(16))) int8_t xs_q[NW][HALF_ROWS * 64];
        __attribute__((aligned(16))) float red[NW][MT_STEP * M_G][17];
        __attribute__((aligned(16))) int8_t act_q[HALF_ROWS][LOW];
        __attribute__((aligned(16))) float g[STREAMS][4][M_G][32];
    } sm;
    __shared__ float sh_act_sc[HALF_ROWS][2];
    __shared__ int sh_last;

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);

    // ===== Phase 0: fused residual inject + RMSNorm + per-128 INT8 quantize (4 elems/thread) =====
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
            hc_unpack_bf16x4(rh, vals);
            if (a.branch != nullptr) {
                const float inj = bf16_to_float(a.inj_in[(long long)r * 4 + s_wg]);
                const uint2 rb = *gl(reinterpret_cast<const uint2*>(a.branch + (long long)r * 2048 + d0));
                float bf[4];
                hc_unpack_bf16x4(rb, bf);
                vals[0] = round_k<2>(vals[0] + round_k<2>(bf[0] * inj));
                vals[1] = round_k<2>(vals[1] + round_k<2>(bf[1] * inj));
                vals[2] = round_k<2>(vals[2] + round_k<2>(bf[2] * inj));
                vals[3] = round_k<2>(vals[3] + round_k<2>(bf[3] * inj));
                const uint2 ho = make_uint2(
                    (uint32_t)float_to_bf16(vals[0]) | ((uint32_t)float_to_bf16(vals[1]) << 16u),
                    (uint32_t)float_to_bf16(vals[2]) | ((uint32_t)float_to_bf16(vals[3]) << 16u)
                );
                *reinterpret_cast<uint2*>(a.h + base) = ho;
            }
            float sum = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
            sum = hc_dpp_sum32(sum);
            if (lane == 0) sm.norm[wave] = sum;
            lds_barrier();
            const float tot = ((sm.norm[0] + sm.norm[1]) + (sm.norm[2] + sm.norm[3]))
                            + ((sm.norm[4] + sm.norm[5]) + (sm.norm[6] + sm.norm[7]))
                            + ((sm.norm[8] + sm.norm[9]) + (sm.norm[10] + sm.norm[11]))
                            + ((sm.norm[12] + sm.norm[13]) + (sm.norm[14] + sm.norm[15]));
            const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
            const float y0 = round_k<2>((vals[0] * rinv) * sc.x);
            const float y1 = round_k<2>((vals[1] * rinv) * sc.y);
            const float y2 = round_k<2>((vals[2] * rinv) * sc.z);
            const float y3 = round_k<2>((vals[3] * rinv) * sc.w);
            const uint2 xo = make_uint2(
                (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u),
                (uint32_t)float_to_bf16(y2) | ((uint32_t)float_to_bf16(y3) << 16u)
            );
            *reinterpret_cast<uint2*>(a.x_out + base) = xo;

            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = hc_dpp_max32(amax);
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            const int kb_w = s_wg * 16 + wave;
            if (lane == 0) a.x_sc[(long long)r * 64 + kb_w] = amax * (1.0f / 127.0f);
            *reinterpret_cast<uint32_t*>(a.x_q + ((long long)kb_w * R + r) * 128 + lane * 4) = hc_iu8_pack4(y0, y1, y2, y3, inv);
            if (wi + 64 < n_norm) lds_barrier();
        }
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __scoped_atomic_fetch_add(flags + 16, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    // Pre-issue all 4 dn_q + inj HBM loads BEFORE spinning on Phase 0 barrier (all 16 waves overlap!).
    const int nt = wg & 15;
    const int ks = wg >> 4;
    const int col0 = nt * 16;
    const int kb_g = ks * NW + wave;
    const int k_wave = kb_g * 128;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;

    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)kb_g * 2048);
    const u32x4 w0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    const u32x4 w1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));
    const u32x4 w2 = __builtin_nontemporal_load(gl(dn_wave + 2 * 32 + lane));
    const u32x4 w3 = __builtin_nontemporal_load(gl(dn_wave + 3 * 32 + lane));
    const float wsc = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g];
    const float isc = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_g] : 0.f;
    hc_iu8_i32x2 bi_all[8];
    if (do_inj && wm_c == 0) {
        const int8_t* ip = a.dn_q + (long long)(LOW + nt) * K + k_wave + 8 * wm_h;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint2 ib = *gl(reinterpret_cast<const uint2*>(ip + kk * 16));
            bi_all[kk] = {(int)ib.x, (int)ib.y};
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) bi_all[kk] = hc_iu8_i32x2{0, 0};
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + 16, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)n_norm_wgs) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();

    // ===== Phase 1: 1 kb/wave zero-dequant iu8 WMMA W_down + gates (2-half loop at M=64 -> ZERO spill!) =====
    u32x4 uw[4];
    {
        const int x_r0 = lane >> 2;
        const int x_u4 = lane & 3;
        float* dst_p = part + ((long long)nt * KS + ks) * s_stride;
        const int rr = tid >> 4;
        const int cc = tid & 15;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 32;
            const int r_hi = ((r_lo + 32) < R) ? (r_lo + 32) : R;
            const float xs_lane = (r_lo + lane < R) ? a.x_sc[(long long)(r_lo + lane) * N_KB + kb_g] : 0.0f;

            hc_iu8_i32x8 d_blk[MT_STEP], d_inj[MT_STEP];
#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) { d_blk[tl] = hc_iu8_i32x8{}; d_inj[tl] = hc_iu8_i32x8{}; }

            auto run_c64 = [&](int hh, const u32x4& c0, const u32x4& c1) __attribute__((always_inline)) {
                const int8_t* xq_kb = a.x_q + ((long long)kb_g * R) * 128 + hh * 64 + x_u4 * 16;
                for (int r = r_lo + x_r0; r < r_hi; r += 8) {
                    const int rl = r - r_lo;
                    const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(xq_kb + (long long)r * 128));
                    *reinterpret_cast<uint2*>(&sm.xs_q[wave][rl * 64 + (((x_u4 * 2 + 0) ^ (rl & 7)) * 8)]) = make_uint2(xv[0], xv[1]);
                    *reinterpret_cast<uint2*>(&sm.xs_q[wave][rl * 64 + (((x_u4 * 2 + 1) ^ (rl & 7)) * 8)]) = make_uint2(xv[2], xv[3]);
                }
                __builtin_amdgcn_wave_barrier();
                const hc_iu8_i32x2 wb[4] = {
                    {(int)c0[0], (int)c0[1]}, {(int)c0[2], (int)c0[3]},
                    {(int)c1[0], (int)c1[1]}, {(int)c1[2], (int)c1[3]},
                };
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_iu8_i32x2 bi = bi_all[hh * 4 + kk];
#pragma unroll
                    for (int tl = 0; tl < MT_STEP; ++tl) {
                        const int rr_l = tl * 16 + wm_m;
                        const int mr = (r_lo + rr_l < r_hi) ? rr_l : 0;
                        const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2*>(
                            &sm.xs_q[wave][mr * 64 + ((u ^ (mr & 7)) * 8)]);
                        d_blk[tl] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb[kk], d_blk[tl], false);
                        if (do_inj) d_inj[tl] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, bi, d_inj[tl], false);
                    }
                }
                __builtin_amdgcn_wave_barrier();
            };

            run_c64(0, w0, w1);
            run_c64(1, w2, w3);

            lds_barrier();
#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) {
                const int r_base = (mh * 2 + tl) * 16;
                if (!(M_CAP == 8 && wm_h != 0)) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = 8 * wm_h + e;
                        const int rg = r_base + r;
                        const float xs_r = __shfl(xs_lane, (rg < R) ? (rg & 31) : 0, 32);
                        if (rg < R) {
                            sm.red[wave][tl * M_G + r][wm_c] = ((float)d_blk[tl][e] * xs_r) * wsc;
                            if (do_inj && wm_c == 0) sm.red[wave][tl * M_G + r][16] = ((float)d_inj[tl][e] * xs_r) * isc;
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
                    const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                    a.act[(long long)(r_base + rr) * LOW + col0 + cc] =
                        float_to_bf16(v_out * __builtin_amdgcn_rcpf(1.0f + __expf(-v_out)));
                }
                if (do_inj && a.inj_out != nullptr && tid < M_G && r_base + tid < R) {
                    const int idx = mt * kTileStride + 256 + tid;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                    a.inj_out[(long long)(r_base + tid) * STREAMS + nt] =
                        float_to_bf16(2.f * round_k<2>(__builtin_amdgcn_rcpf(1.0f + __expf(-v_out))));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __scoped_atomic_fetch_add(flags + 17, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        // Pre-issue all 4 Phase-2 up_q HBM loads BEFORE waiting on Phase 1 device barrier!
        {
            const int q_p = wg >> 5;
            const int dp_p = wg & 31;
            const int s_p = wave >> 2;
            const int sub_p = wave & 3;
            const long long up_off_p = ((long long)s_p * 32 + dp_p) * 512;
            const int bp_p = q_p * 16 + sub_p * 4;
            uw[0] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(a.up_q + (long long)(bp_p + 0) * 65536 + up_off_p) + lane));
            uw[1] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(a.up_q + (long long)(bp_p + 1) * 65536 + up_off_p) + lane));
            uw[2] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(a.up_q + (long long)(bp_p + 2) * 65536 + up_off_p) + lane));
            uw[3] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(a.up_q + (long long)(bp_p + 3) * 65536 + up_off_p) + lane));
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

    // ===== Phase 2: 4-pp/wave zero-dequant iu8 WMMA W_up + sigmoid mix (2-half loop at M=64 -> ZERO spill!) =====
    {
        const int d0 = wg * 32;
        const int kb_q = lane >> 4;
        const int u16 = lane & 15;
        const int s = wave >> 2;
        const int sub = wave & 3;
        const int kb = sub >> 1;
        const int half = sub & 1;
        const float sc_a = a.up_sc[((long long)s * DIMS + d0 + wm_c) * 2 + kb];
        const float sc_b = a.up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * 2 + kb];
        const int d = lane;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 32;
            const int r_hi = ((r_lo + 32) < R) ? (r_lo + 32) : R;
            for (int r = r_lo + wave; r < r_hi; r += NW) {
                const int rl = r - r_lo;
                const u32x4 v = *gl(reinterpret_cast<const u32x4*>(
                    a.act + (long long)r * LOW + kb_q * 128 + u16 * 8));
                float af[8];
                unpack_bf16x8(v, af);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(af[j]));
                amax = hc_dpp_max16(amax);
                const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                if (u16 == 0) sh_act_sc[rl][kb_q] = amax * (1.0f / 127.0f);
                const uint2 qv = make_uint2(
                    hc_iu8_pack4(af[0], af[1], af[2], af[3], inv),
                    hc_iu8_pack4(af[4], af[5], af[6], af[7], inv)
                );
                *reinterpret_cast<uint2*>(&sm.act_q[rl][kb_q * 128 + ((u16 ^ (rl & 15)) * 8)]) = qv;
            }
            lds_barrier();

            hc_iu8_i32x8 da[MT_STEP], db[MT_STEP];
#pragma unroll
            for (int tl = 0; tl < MT_STEP; ++tl) { da[tl] = hc_iu8_i32x8{}; db[tl] = hc_iu8_i32x8{}; }
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                const hc_iu8_i32x2 wa = {(int)uw[pp][0], (int)uw[pp][1]};
                const hc_iu8_i32x2 wb = {(int)uw[pp][2], (int)uw[pp][3]};
                const int p_in_kb = half * 4 + pp;
#pragma unroll
                for (int tl = 0; tl < MT_STEP; ++tl) {
                    const int rr_l = tl * 16 + wm_m;
                    const int mr = (r_lo + rr_l < r_hi) ? rr_l : 0;
                    const int u_sw = (p_in_kb * 2 + wm_h) ^ (mr & 15);
                    const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2*>(&sm.act_q[mr][kb * 128 + u_sw * 8]);
                    da[tl] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da[tl], false);
                    db[tl] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db[tl], false);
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
                            const float sf = sh_act_sc[tl * 16 + r][kb];
                            sm.g[s][sub][r][wm_c] = (float)da[tl][e] * (sf * sc_a);
                            sm.g[s][sub][r][16 + wm_c] = (float)db[tl][e] * (sf * sc_b);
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
                        const uint16_t mv = hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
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

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_iu8_wmma_m8_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_iu8_wmma_mt1_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<16>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_iu8_wmma_mt2_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<32>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(512)
tf_exl3_hc_1launch_iu8_wmma_m64_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<64>(a);
#else
    (void)a; __builtin_trap();
#endif
}
