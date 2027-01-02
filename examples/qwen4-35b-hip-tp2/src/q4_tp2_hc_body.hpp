/*
 * q4_tp2_hc_body.hpp — Lossless 64-WG x 512T GFX12 FP16 WMMA HC + exact FP32 P2P + Phase-3 router257 body.
 * Zero INT8 weight/activation quantization; zero VGPR/SGPR spills; shared union LDS (32 KiB).
 */
#ifndef Q4_TP2_HC_BODY_HPP
#define Q4_TP2_HC_BODY_HPP

#include "q4_tp2_hc_util.hpp"
#include "q4_tp2_hc_router.hpp"

namespace q4_tp2_hc {

#if TF_DEVICE_WMMA_GFX12

template <int M_CAP>
union Tp2HcWaitSm {
    static constexpr int STREAMS = 4;
    static constexpr int LOW = 256;
    static constexpr int NW = 16;
    static constexpr int M_G = (M_CAP == 8) ? 8 : 16;
    static constexpr int HALF_ROWS = (M_CAP == 8) ? 8 : 16;
    static constexpr int R_NWORDS = (M_CAP <= 8) ? 2 : 4;

    float norm[STREAMS][NW];
    __attribute__((aligned(16))) _Float16 xs_h[NW][HALF_ROWS * 64];
    struct {
        __attribute__((aligned(16))) float red[NW][HALF_ROWS][16];
        __attribute__((aligned(16))) float inj_red[NW][HALF_ROWS];
    } p1;
    __attribute__((aligned(16))) _Float16 act_h[HALF_ROWS * LOW];
    __attribute__((aligned(16))) float g[STREAMS][4][M_G][32];
    q4_tp2_moe::RouterCompactSm<R_NWORDS> rc;
};

template <int M_CAP, bool DO_TAP, bool DO_ROUTER = false, bool NO_AR = false>
__device__ __forceinline__ void tp2_hc_wait_f16_body_sm(
    const Tp2HcWaitF16Args &a, Tp2HcWaitSm<M_CAP> &sm
) {
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    constexpr int KS = 4, NW = 16, kTileStride = 272;
    constexpr int MT = (M_CAP == 64) ? 4 : ((M_CAP == 32) ? 2 : 1);
    constexpr int N_MH = MT;
    constexpr int M_G = (M_CAP == 8) ? 8 : 16;
    constexpr int HALF_ROWS = (M_CAP == 8) ? 8 : 16;
    constexpr int s_stride = MT * kTileStride;

    const int wg = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    int R = a.rows;
    if (a.d_actual_M != nullptr) {
        const int am = static_cast<int>(*a.d_actual_M);
        if (am > 0 && am < R) R = am;
    }

    __shared__ uint32_t sh_ep, sh_slot;
    __shared__ int sh_last;

    unsigned int *flags = static_cast<unsigned int *>(a.work);
    float *part = reinterpret_cast<float *>(static_cast<uint8_t *>(a.work) + 512);
    if (tid == 0) {
        if constexpr (!NO_AR)
            sh_ep = __scoped_atomic_load_n(a.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
        sh_slot = __scoped_atomic_load_n(flags + 68, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
    }
    __syncthreads();
    const uint32_t ep = NO_AR ? 0u : sh_ep;
    const uint32_t slot = sh_slot;
    /* Exact FP32 P2P tail: 512 KiB = 64 * 2048 * 4B = 131072 floats from end of slot. */
    const size_t p2p_off_f32 = NO_AR ? 0u : ((size_t)(ep & 1u) * a.slot_f32 + (a.slot_f32 - 131072u));

    /* ===== OVERLAP: Issue first half of dn_f16 HBM loads on waves 1..15 while waiting on peer! ===== */
    const int nt = wg & 15;
    const int ks = wg >> 4;
    const int col0 = nt * 16;
    const int kb_g = ks * NW + wave; /* 0..63, each covers 128 K = 8 k16 tiles */
    const int k_wave = kb_g * 128;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;

    const u32x4 *dn_wave = reinterpret_cast<const u32x4 *>(a.dn_f16)
                         + ((size_t)nt * 512u + (size_t)kb_g * 8u) * 32u;
    u32x4 w0{}, w1{}, w2{}, w3{};
    auto load_dn_half = [&](int hh) __attribute__((always_inline)) {
        const u32x4 *base_w = dn_wave + (size_t)(hh * 4) * 32u;
        w0 = __builtin_nontemporal_load(gl(base_w + 0 * 32 + lane));
        w1 = __builtin_nontemporal_load(gl(base_w + 1 * 32 + lane));
        w2 = __builtin_nontemporal_load(gl(base_w + 2 * 32 + lane));
        w3 = __builtin_nontemporal_load(gl(base_w + 3 * 32 + lane));
    };
    constexpr int SPW = (M_CAP <= 16) ? 1 : ((M_CAP <= 32) ? 2 : 4);
    constexpr int WPR = STREAMS / SPW;
    const int n_norm = R * WPR;
    const int n_norm_wgs = (n_norm < 64) ? n_norm : 64;
    if (wave != 0 || wg >= n_norm_wgs) load_dn_half(0);

    /* ===== Phase 0b+0c: Tight-poll peer exact FP32 -> inject + RMSNorm -> BF16 x_out ===== */
    if (wg < n_norm_wgs) {
        if constexpr (!NO_AR) {
            if (tid == 0) {
                if (wg == 0) {
                    while (__atomic_load_n(a.local_flag + 64u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    __scoped_atomic_store_n(a.dev_epoch + 41u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                } else {
                    while (__scoped_atomic_load_n(a.dev_epoch + 41u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ep)
                        __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
        }
        const int d0 = tid * 4;
        for (int wi = wg; wi < n_norm; wi += 64) {
            const int r = wi / WPR, s0 = (wi % WPR) * SPW;
            float vals[SPW][4];
            if constexpr (NO_AR) {
#pragma unroll
                for (int k = 0; k < SPW; ++k) {
                    const long long base = ((long long)r * 4 + (s0 + k)) * 2048 + d0;
                    hc_unpack_bf16x4(*gl(reinterpret_cast<const uint2 *>(a.h + base)), vals[k]);
                    float sum = fmaf(vals[k][0], vals[k][0], fmaf(vals[k][1], vals[k][1], fmaf(vals[k][2], vals[k][2], vals[k][3] * vals[k][3])));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
                    if (lane == 0) sm.norm[k][wave] = sum;
                }
            } else {
                typedef float f32x4_nt __attribute__((ext_vector_type(4)));
                const float4 lv = *reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)r * DIMS + (size_t)d0);
                const f32x4_nt pv = __builtin_nontemporal_load(reinterpret_cast<const f32x4_nt *>(a.local_recv_f32 + p2p_off_f32 + (size_t)r * DIMS + (size_t)d0));
                float br[4];
                if (a.rank == 0u) {
                    br[0] = lv.x + pv[0]; br[1] = lv.y + pv[1];
                    br[2] = lv.z + pv[2]; br[3] = lv.w + pv[3];
                } else {
                    br[0] = pv[0] + lv.x; br[1] = pv[1] + lv.y;
                    br[2] = pv[2] + lv.z; br[3] = pv[3] + lv.w;
                }
#pragma unroll
                for (int k = 0; k < SPW; ++k)
                    hc_inject_stream(a, br, vals[k], &sm.norm[k][wave], r, s0 + k, d0, lane);
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < SPW; ++k)
                hc_norm_stream_bf16(a, vals[k], sm.norm[k], r, s0 + k, d0);
            if (wi + 64 < n_norm) __syncthreads();
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_fetch_add(flags + 64 + slot, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + 64 + slot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)n_norm_wgs) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    if (wave == 0 && wg < n_norm_wgs) load_dn_half(0);

    /* ===== Phase 1: 1 kb/wave native FP16 WMMA W_down + exact FP32 FMA inj ===== */
    u32x4 uw_a0{}, uw_b0{};
    {
        const int x_r0 = lane >> 2;
        const int x_u4 = lane & 3;
        float *dst_p = part + ((long long)nt * KS + ks) * s_stride;
        const int rr = tid >> 4;
        const int cc = tid & 15;
        const uint32_t *w_inj_p = do_inj
            ? reinterpret_cast<const uint32_t *>(a.dn_f16 + (size_t)(LOW + nt) * K + (size_t)k_wave)
            : nullptr;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 16;
            if (r_lo >= R) break;
            const int r_hi = ((r_lo + 16) < R) ? (r_lo + 16) : R;
            if (mh > 0) load_dn_half(0);

            hc_f32x8 d_blk = hc_f32x8{};
            float acc_inj = 0.0f;

            auto run_c64 = [&](int hh) __attribute__((always_inline)) {
                const int koff = k_wave + hh * 64;
                const uint32_t wi_pair = do_inj ? __builtin_nontemporal_load(gl(w_inj_p + hh * 32 + lane)) : 0u;
                for (int r = r_lo + x_r0; r < r_hi; r += 8) {
                    const int rl = r - r_lo;
                    const uint16_t *xp = a.x_out + (long long)r * K + koff + x_u4 * 16;
                    const u32x4 xv0 = hc_bf16_u4_to_f16_u4(*gl(reinterpret_cast<const u32x4 *>(xp)));
                    const u32x4 xv1 = hc_bf16_u4_to_f16_u4(*gl(reinterpret_cast<const u32x4 *>(xp + 8)));
                    *reinterpret_cast<u32x4 *>(&sm.xs_h[wave][hc_swiz64_f16(rl, x_u4 * 2 + 0)]) = xv0;
                    *reinterpret_cast<u32x4 *>(&sm.xs_h[wave][hc_swiz64_f16(rl, x_u4 * 2 + 1)]) = xv1;
                }
                __builtin_amdgcn_wave_barrier();
                const hc_f16x8 wb[4] = {
                    __builtin_bit_cast(hc_f16x8, w0), __builtin_bit_cast(hc_f16x8, w1),
                    __builtin_bit_cast(hc_f16x8, w2), __builtin_bit_cast(hc_f16x8, w3),
                };
                if (hh == 0) load_dn_half(1);
                const int mr = (r_lo + wm_m < r_hi) ? wm_m : 0;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8 *>(&sm.xs_h[wave][hc_swiz64_f16(mr, u)]);
                    d_blk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb[kk], d_blk);
                }
                if (do_inj) {
                    const int rl = (lane < HALF_ROWS && r_lo + lane < r_hi) ? lane : 0;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const u32x4 x4 = *reinterpret_cast<const u32x4 *>(&sm.xs_h[wave][hc_swiz64_f16(rl, u)]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t wp = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(wi_pair), u * 4 + j));
                            const uint32_t xp = x4[j];
                            const float2 wf = __half22float2(*reinterpret_cast<const __half2 *>(&wp));
                            const float2 xf = __half22float2(*reinterpret_cast<const __half2 *>(&xp));
                            acc_inj = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc_inj));
                        }
                    }
                }
                __builtin_amdgcn_wave_barrier();
            };

            run_c64(0);
            run_c64(1);

            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = 8 * wm_h + e;
                    const int rg = r_lo + r;
                    if (rg < R) sm.p1.red[wave][r][wm_c] = d_blk[e];
                }
            }
            if (do_inj && lane < HALF_ROWS && r_lo + lane < R) {
                sm.p1.inj_red[wave][lane] = acc_inj;
            }
            __syncthreads();
            if (rr < HALF_ROWS && r_lo + rr < R) {
                const float s0 = (sm.p1.red[0][rr][cc] + sm.p1.red[1][rr][cc]) + (sm.p1.red[2][rr][cc] + sm.p1.red[3][rr][cc]);
                const float s1 = (sm.p1.red[4][rr][cc] + sm.p1.red[5][rr][cc]) + (sm.p1.red[6][rr][cc] + sm.p1.red[7][rr][cc]);
                const float s2 = (sm.p1.red[8][rr][cc] + sm.p1.red[9][rr][cc]) + (sm.p1.red[10][rr][cc] + sm.p1.red[11][rr][cc]);
                const float s3 = (sm.p1.red[12][rr][cc] + sm.p1.red[13][rr][cc]) + (sm.p1.red[14][rr][cc] + sm.p1.red[15][rr][cc]);
                dst_p[mh * kTileStride + rr * 16 + cc] = (s0 + s1) + (s2 + s3);
            }
            if (do_inj && tid < HALF_ROWS && r_lo + tid < R) {
                const float s0 = (sm.p1.inj_red[0][tid] + sm.p1.inj_red[1][tid]) + (sm.p1.inj_red[2][tid] + sm.p1.inj_red[3][tid]);
                const float s1 = (sm.p1.inj_red[4][tid] + sm.p1.inj_red[5][tid]) + (sm.p1.inj_red[6][tid] + sm.p1.inj_red[7][tid]);
                const float s2 = (sm.p1.inj_red[8][tid] + sm.p1.inj_red[9][tid]) + (sm.p1.inj_red[10][tid] + sm.p1.inj_red[11][tid]);
                const float s3 = (sm.p1.inj_red[12][tid] + sm.p1.inj_red[13][tid]) + (sm.p1.inj_red[14][tid] + sm.p1.inj_red[15][tid]);
                dst_p[mh * kTileStride + 256 + tid] = (s0 + s1) + (s2 + s3);
            }
            if (mh + 1 < N_MH && (mh + 1) * 16 < R) __syncthreads();
        }

        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(flags + nt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            sh_last = (prev == (unsigned int)(KS - 1)) ? 1 : 0;
            if (sh_last) __scoped_atomic_store_n(flags + nt, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();

        const int q_p = wg >> 5;
        const int dp_p = wg & 31;
        const int s_p = wave >> 2;
        const int sub_p = wave & 3;
        const size_t sd_idx = (size_t)(s_p * 32 + dp_p);
        const int bp_p = q_p * 16 + sub_p * 4;
        const u32x4 *up_base = reinterpret_cast<const u32x4 *>(a.up_f16);
        auto load_up_pair = [&](int pp, u32x4 &oa, u32x4 &ob) __attribute__((always_inline)) {
            const size_t off_u4 = ((size_t)(bp_p + pp) * 128u + sd_idx) * 64u;
            oa = __builtin_nontemporal_load(gl(up_base + off_u4 + 0u + lane));
            ob = __builtin_nontemporal_load(gl(up_base + off_u4 + 32u + lane));
        };

        if (sh_last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const float *base_p = part + (long long)nt * KS * s_stride;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r_base = mt * 16;
                if (rr < M_G && r_base + rr < R) {
                    const int idx = mt * kTileStride + rr * 16 + cc;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = sum * 0.25f;
                    a.act[(long long)(r_base + rr) * LOW + col0 + cc] = float_to_bf16(silu(v_out));
                }
                if (do_inj && a.inj_out != nullptr && tid < M_G && r_base + tid < R) {
                    const int idx = mt * kTileStride + 256 + tid;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = sum * 0.25f;
                    a.inj_out[(long long)(r_base + tid) * STREAMS + nt] = float_to_bf16(2.f * sigmoid(v_out));
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                __scoped_atomic_fetch_add(flags + 66 + slot, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        load_up_pair(0, uw_a0, uw_b0);
        if (tid == 0) {
            while (__scoped_atomic_load_n(flags + 66 + slot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u) {
                __builtin_amdgcn_s_sleep(1);
            }
            if (wg == 0) {
                const uint32_t nslot = slot ^ 1u;
                __scoped_atomic_store_n(flags + 64 + nslot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 66 + nslot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 68, nslot, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                if constexpr (!NO_AR)
                    __scoped_atomic_store_n(a.dev_epoch + 40u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    }

    /* ===== Phase 2: 4-pp/wave native FP16 WMMA W_up + exact sigmoid mix ===== */
    {
        const int d0 = wg * 32;
        const int q_p = wg >> 5;
        const int dp_p = wg & 31;
        const int s = wave >> 2;
        const int sub = wave & 3;
        const int bp_p = q_p * 16 + sub * 4;
        const size_t sd_idx = (size_t)(s * 32 + dp_p);
        const u32x4 *up_base = reinterpret_cast<const u32x4 *>(a.up_f16);
        const int d = lane;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 16;
            if (r_lo >= R) break;
            const int r_hi = ((r_lo + 16) < R) ? (r_lo + 16) : R;
            if (r_lo + wave < r_hi) {
                const int r = r_lo + wave;
                const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(a.act + (long long)r * LOW + lane * 8));
                *reinterpret_cast<u32x4 *>(&sm.act_h[hc_swiz256_f16(wave, lane)]) = hc_bf16_u4_to_f16_u4(v);
            }
            __syncthreads();

            u32x4 cur_a = (mh == 0) ? uw_a0 : __builtin_nontemporal_load(gl(up_base + ((size_t)(bp_p + 0) * 128u + sd_idx) * 64u + lane));
            u32x4 cur_b = (mh == 0) ? uw_b0 : __builtin_nontemporal_load(gl(up_base + ((size_t)(bp_p + 0) * 128u + sd_idx) * 64u + 32u + lane));
            hc_f32x8 da = hc_f32x8{}, db = hc_f32x8{};
            const int mr = (r_lo + wm_m < r_hi) ? wm_m : 0;
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, cur_a);
                const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, cur_b);
                if (pp + 1 < 4) {
                    const size_t off_n = ((size_t)(bp_p + pp + 1) * 128u + sd_idx) * 64u;
                    cur_a = __builtin_nontemporal_load(gl(up_base + off_n + lane));
                    cur_b = __builtin_nontemporal_load(gl(up_base + off_n + 32u + lane));
                }
                const int p_in_row = sub * 4 + pp;
                const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8 *>(&sm.act_h[hc_swiz256_f16(mr, p_in_row * 2 + wm_h)]);
                da = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wa, da);
                db = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb, db);
            }

            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0) && r_lo + 8 * wm_h < R) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = 8 * wm_h + e;
                    if (r_lo + r < R) {
                        sm.g[s][sub][r][wm_c] = da[e];
                        sm.g[s][sub][r][16 + wm_c] = db[e];
                    }
                }
            }
            __syncthreads();
            if (wave < M_G) {
                const int r = r_lo + wave;
                if (r < R) {
                    const uint16_t *xr = a.x_out + (long long)r * K + d0 + d;
                    const float g0 = (sm.g[0][0][wave][d] + sm.g[0][1][wave][d]) + (sm.g[0][2][wave][d] + sm.g[0][3][wave][d]);
                    const float g1 = (sm.g[1][0][wave][d] + sm.g[1][1][wave][d]) + (sm.g[1][2][wave][d] + sm.g[1][3][wave][d]);
                    const float g2 = (sm.g[2][0][wave][d] + sm.g[2][1][wave][d]) + (sm.g[2][2][wave][d] + sm.g[2][3][wave][d]);
                    const float g3 = (sm.g[3][0][wave][d] + sm.g[3][1][wave][d]) + (sm.g[3][2][wave][d] + sm.g[3][3][wave][d]);
                    const uint16_t mv =
                        hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
                    a.mixed[(long long)r * DIMS + d0 + d] = mv;
                    if constexpr (DO_TAP) {
                        uint16_t *ring = a.tap_rings[r];
                        if (ring != nullptr) {
                            const size_t sr = (size_t)(__builtin_amdgcn_readfirstlane(a.tap_pos[r]) & 2047u);
                            ring[(sr * 5u + a.tap_slot) * (size_t)DIMS + (size_t)(d0 + d)] = mv;
                        }
                    }
                }
            }
            if constexpr (DO_ROUTER) {
                tp2_hc_router257_phase3_packed<M_CAP>(a, &sm.g[0][0][0][0], sm.rc, sh_last, wg, tid, wave, lane, R);
            }
            if (mh + 1 < N_MH && (mh + 1) * 16 < R) __syncthreads();
        }
    }
}

template <int M_CAP, bool DO_TAP, bool DO_ROUTER = false>
__device__ __forceinline__ void tp2_hc_wait_f16_body(const Tp2HcWaitF16Args &a) {
    __shared__ Tp2HcWaitSm<M_CAP> sm;
    tp2_hc_wait_f16_body_sm<M_CAP, DO_TAP, DO_ROUTER, false>(a, sm);
}

#endif /* TF_DEVICE_WMMA_GFX12 */

} /* namespace q4_tp2_hc */

#endif /* Q4_TP2_HC_BODY_HPP */
