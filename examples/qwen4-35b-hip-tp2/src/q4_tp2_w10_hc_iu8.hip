/*
 * q4_tp2_w10_hc_iu8.hip — TP=2 1-Launch 64-WG x 16-Wave (512T) Fused FP16-Wire P2P AllReduce
 * + Native GFX12 INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) HC kernel for ALL M = 2..64!
 *   - Phase 0a: WGs 0..R-1 push FP16 branch to peer_recv; last WG releases peer_flag+64.
 *   - OVERLAP: ALL 64 WGs pre-issue all 4 dn_q + inj HBM loads while PCIe RTT is in flight!
 *   - Phase 0b+0c: Leader polls local_flag+64, broadcasts dev_epoch[41]; fused reduce+inject+RMSNorm+INT8 quant.
 *   - Phase 1: 16-wave zero-dequant iu8 WMMA W_down + gates + inj_out (1x weight read even at M=64!).
 *   - OVERLAP: ALL 64 WGs pre-issue all 4 up_q HBM loads BEFORE Phase-1 device barrier!
 *   - Phase 2: 16-wave zero-dequant iu8 WMMA W_up + sigmoid mix.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_tp2_hc_util.hpp"

namespace {

using hc_iu8_i32x2 = int __attribute__((ext_vector_type(2)));
using hc_iu8_i32x8 = int __attribute__((ext_vector_type(8)));

struct Tp2Hc1LaunchIu8Args {
    uint16_t       *h;
    const float    *local_branch_f32;
    const uint16_t *inj_in;
    uint16_t       *x_out;
    int8_t         *x_q;
    float          *x_sc;
    const float    *scale;
    const int8_t   *dn_q;
    const float    *dn_sc;
    const int8_t   *up_q;
    const float    *up_sc;
    uint16_t       *act;
    uint16_t       *inj_out;
    uint16_t       *mixed;
    void           *work;
    uint16_t       *peer_recv_base;
    const uint16_t *local_recv_base;
    uint32_t       *peer_flag;
    uint32_t       *local_flag;
    uint32_t       *dev_epoch;
    uint32_t       *dev_block_done;
    uint32_t        rank;
    size_t          slot_u16;
    float           eps;
    int             rows;
    int             n_down;
};

#if TF_DEVICE_WMMA_GFX12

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

template <int M_CAP>
__device__ __forceinline__ void tp2_hc_1launch_iu8_body(const Tp2Hc1LaunchIu8Args &a) {
    using namespace tf_exl3;
    using namespace q4_tp2_hc;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    constexpr int N_KB = 64, KS = 4, NW = 16, kTileStride = 272;
    constexpr int MT = (M_CAP == 64) ? 4 : ((M_CAP == 32) ? 2 : 1);
    constexpr int M_G = (M_CAP == 8) ? 8 : 16;
    constexpr int XS_ROWS = (M_CAP == 64) ? 32 : M_CAP;
    constexpr int s_stride = MT * kTileStride;

    const int wg = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int R = a.rows;

    __shared__ union {
        float norm[NW];
        __attribute__((aligned(16))) int8_t xs_q[NW][XS_ROWS * 64];
        __attribute__((aligned(16))) float red[NW][M_G][17];
        __attribute__((aligned(16))) int8_t act_q[M_CAP][LOW];
        __attribute__((aligned(16))) float g[STREAMS][4][M_G][32];
    } sm;
    __shared__ float sh_act_sc[M_CAP][2];
    __shared__ uint32_t sh_ep;
    __shared__ int sh_last;

    if (tid == 0) {
        sh_ep = __scoped_atomic_load_n(a.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = sh_ep;
    const size_t p2p_off = (size_t)(ep & 1u) * a.slot_u16 + (a.slot_u16 - 262144u);

    unsigned int *flags = static_cast<unsigned int *>(a.work);
    float *part = reinterpret_cast<float *>(static_cast<uint8_t *>(a.work) + 512);

    /* ===== Phase 0a: WGs 0..R-1 push FP16 branch to peer_recv (512T x 4 elems = 2048 = 1 row) ===== */
    int is_p2p_leader = 0;
    if (wg < R) {
        const float4 lv = *reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)wg * DIMS + (size_t)tid * 4u);
        *reinterpret_cast<uint2 *>(a.peer_recv_base + p2p_off + (size_t)wg * DIMS + (size_t)tid * 4u) =
            hc_pack_f32x4_to_f16_u2(lv);
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                a.dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == (uint32_t)(R - 1)) {
                __scoped_atomic_store_n(a.dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(a.peer_flag + 64u, ep, __ATOMIC_RELEASE);
                is_p2p_leader = 1;
            }
        }
    }

    /* ===== OVERLAP: Pre-issue ALL 4 dn_q + inj HBM loads across all 64 WGs during PCIe RTT! ===== */
    const int nt = wg & 15;
    const int ks = wg >> 4;
    const int col0 = nt * 16;
    const int kb_g = ks * NW + wave;
    const int k_wave = kb_g * 128;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;

    const u32x4 *dn_wave = reinterpret_cast<const u32x4 *>(
        a.dn_q + ((long long)nt * K * 16) + (long long)kb_g * 2048);
    const u32x4 w0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    const u32x4 w1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));
    const u32x4 w2 = __builtin_nontemporal_load(gl(dn_wave + 2 * 32 + lane));
    const u32x4 w3 = __builtin_nontemporal_load(gl(dn_wave + 3 * 32 + lane));

    /* ===== Phase 0b+0c: Wait peer FP16 -> fused reduce + inject + RMSNorm + per-128 INT8 quant ===== */
    const int n_norm = R * STREAMS;
    const int n_norm_wgs = (n_norm < 64) ? n_norm : 64;
    if (wg < n_norm_wgs) {
        if (tid == 0) {
            if (is_p2p_leader) {
                while (__atomic_load_n(a.local_flag + 64u, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
                __scoped_atomic_store_n(a.dev_epoch + 41u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(a.dev_epoch + 41u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        __syncthreads();
        const int d0 = tid * 4;
        for (int wi = wg; wi < n_norm; wi += 64) {
            const int r = wi >> 2;
            const int s = wi & 3;
            const long long base = ((long long)r * 4 + s) * DIMS + d0;
            const uint2 rh = *gl(reinterpret_cast<const uint2 *>(a.h + base));
            float vals[4], lv[4], pv[4];
            hc_unpack_bf16x4(rh, vals);
            const float inj = bf16_to_float(a.inj_in[(long long)r * 4 + s]);
            const float4 l4 = *reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)r * DIMS + (size_t)d0);
            hc_unpack_f16_u2(hc_pack_f32x4_to_f16_u2(l4), lv);
            hc_unpack_f16_u2(*reinterpret_cast<const uint2 *>(a.local_recv_base + p2p_off + (size_t)r * DIMS + (size_t)d0), pv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float br = round_k<2>((a.rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));
                vals[j] = round_k<2>(vals[j] + round_k<2>(br * inj));
            }
            const uint2 ho = make_uint2(
                (uint32_t)float_to_bf16(vals[0]) | ((uint32_t)float_to_bf16(vals[1]) << 16u),
                (uint32_t)float_to_bf16(vals[2]) | ((uint32_t)float_to_bf16(vals[3]) << 16u)
            );
            *reinterpret_cast<uint2 *>(a.h + base) = ho;

            float sum = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
            if (lane == 0) sm.norm[wave] = sum;
            __syncthreads();
            const float tot = ((sm.norm[0] + sm.norm[1]) + (sm.norm[2] + sm.norm[3]))
                            + ((sm.norm[4] + sm.norm[5]) + (sm.norm[6] + sm.norm[7]))
                            + ((sm.norm[8] + sm.norm[9]) + (sm.norm[10] + sm.norm[11]))
                            + ((sm.norm[12] + sm.norm[13]) + (sm.norm[14] + sm.norm[15]));
            const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
            const float4 sc = *gl(reinterpret_cast<const float4 *>(a.scale + (long long)s * DIMS + d0));
            const float y0 = round_k<2>((vals[0] * rinv) * sc.x);
            const float y1 = round_k<2>((vals[1] * rinv) * sc.y);
            const float y2 = round_k<2>((vals[2] * rinv) * sc.z);
            const float y3 = round_k<2>((vals[3] * rinv) * sc.w);
            *reinterpret_cast<uint2 *>(a.x_out + base) = make_uint2(
                (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u),
                (uint32_t)float_to_bf16(y2) | ((uint32_t)float_to_bf16(y3) << 16u)
            );
            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) a.x_sc[(long long)r * 64 + s * 16 + wave] = amax * (1.0f / 127.0f);
            *reinterpret_cast<uint32_t *>(a.x_q + base) = hc_iu8_pack4(y0, y1, y2, y3, inv);
            __syncthreads();
        }
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __scoped_atomic_fetch_add(flags + 16, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    const float wsc = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g];
    const float isc = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_g] : 0.f;
    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + 16, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)n_norm_wgs) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();

    /* ===== Phase 1: 1 kb/wave zero-dequant iu8 WMMA W_down + gates (1x weight read for all M<=64!) ===== */
    u32x4 uw[4];
    {
        const int x_r0 = lane >> 2;
        const int x_u4 = lane & 3;
        const float xs_lane0 = (lane < R) ? a.x_sc[(long long)lane * N_KB + kb_g] : 0.0f;
        const float xs_lane1 = (M_CAP == 64 && (lane + 32) < R) ? a.x_sc[(long long)(lane + 32) * N_KB + kb_g] : 0.0f;

        hc_iu8_i32x8 d_blk[MT], d_inj[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { d_blk[mt] = hc_iu8_i32x8{}; d_inj[mt] = hc_iu8_i32x8{}; }

        auto run_c64 = [&](int hh, const u32x4 &c0, const u32x4 &c1) __attribute__((always_inline)) {
            const int koff = k_wave + hh * 64;
            const hc_iu8_i32x2 wb[4] = {
                { (int)c0[0], (int)c0[1] }, { (int)c0[2], (int)c0[3] },
                { (int)c1[0], (int)c1[1] }, { (int)c1[2], (int)c1[3] },
            };
            hc_iu8_i32x2 bi_c[4];
            if (do_inj && wm_c == 0) {
                const int8_t *ip = a.dn_q + (long long)(LOW + nt) * K + koff + 8 * wm_h;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint2 ib = *gl(reinterpret_cast<const uint2 *>(ip + kk * 16));
                    bi_c[kk] = { (int)ib.x, (int)ib.y };
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) bi_c[kk] = hc_iu8_i32x2{ 0, 0 };
            }
            constexpr int N_MH = (M_CAP == 64) ? 2 : 1;
            constexpr int MT_STEP = (M_CAP == 64) ? 2 : MT;
#pragma unroll
            for (int mh = 0; mh < N_MH; ++mh) {
                const int r_lo = mh * 32;
                const int r_hi = ((r_lo + 32) < R) ? (r_lo + 32) : R;
                for (int r = r_lo + x_r0; r < r_hi; r += 8) {
                    const int rl = r - r_lo;
                    const u32x4 xv = *gl(reinterpret_cast<const u32x4 *>(
                        a.x_q + (long long)r * K + koff + x_u4 * 16));
                    *reinterpret_cast<uint2 *>(&sm.xs_q[wave][rl * 64 + (((x_u4 * 2 + 0) ^ (rl & 7)) * 8)]) = make_uint2(xv[0], xv[1]);
                    *reinterpret_cast<uint2 *>(&sm.xs_q[wave][rl * 64 + (((x_u4 * 2 + 1) ^ (rl & 7)) * 8)]) = make_uint2(xv[2], xv[3]);
                }
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_iu8_i32x2 bi = bi_c[kk];
#pragma unroll
                    for (int tl = 0; tl < MT_STEP; ++tl) {
                        const int mt = mh * 2 + tl;
                        const int rr = r_lo + tl * 16 + wm_m;
                        const int mr = (rr < r_hi) ? (rr - r_lo) : 0;
                        const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2 *>(
                            &sm.xs_q[wave][mr * 64 + ((u ^ (mr & 7)) * 8)]);
                        d_blk[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb[kk], d_blk[mt], false);
                        if (do_inj) d_inj[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, bi, d_inj[mt], false);
                    }
                }
                __builtin_amdgcn_wave_barrier();
            }
        };

        run_c64(0, w0, w1);
        run_c64(1, w2, w3);

        float *dst_p = part + ((long long)nt * KS + ks) * s_stride;
        const int rr = tid >> 4;
        const int cc = tid & 15;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r_base = mt * 16;
            const float xsl = (mt < 2) ? xs_lane0 : xs_lane1;
            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = 8 * wm_h + e;
                    const int rg = r_base + r;
                    const float xs_r = __shfl(xsl, (rg < R) ? (rg & 31) : 0, 32);
                    if (rg < R) {
                        sm.red[wave][r][wm_c] = ((float)d_blk[mt][e] * xs_r) * wsc;
                        if (do_inj && wm_c == 0) sm.red[wave][r][16] = ((float)d_inj[mt][e] * xs_r) * isc;
                    }
                }
            }
            __syncthreads();
            if (rr < M_G && r_base + rr < R) {
                const float s0 = (sm.red[0][rr][cc] + sm.red[1][rr][cc]) + (sm.red[2][rr][cc] + sm.red[3][rr][cc]);
                const float s1 = (sm.red[4][rr][cc] + sm.red[5][rr][cc]) + (sm.red[6][rr][cc] + sm.red[7][rr][cc]);
                const float s2 = (sm.red[8][rr][cc] + sm.red[9][rr][cc]) + (sm.red[10][rr][cc] + sm.red[11][rr][cc]);
                const float s3 = (sm.red[12][rr][cc] + sm.red[13][rr][cc]) + (sm.red[14][rr][cc] + sm.red[15][rr][cc]);
                dst_p[mt * kTileStride + rr * 16 + cc] = (s0 + s1) + (s2 + s3);
            }
            if (do_inj && tid < M_G && r_base + tid < R) {
                const float s0 = (sm.red[0][tid][16] + sm.red[1][tid][16]) + (sm.red[2][tid][16] + sm.red[3][tid][16]);
                const float s1 = (sm.red[4][tid][16] + sm.red[5][tid][16]) + (sm.red[6][tid][16] + sm.red[7][tid][16]);
                const float s2 = (sm.red[8][tid][16] + sm.red[9][tid][16]) + (sm.red[10][tid][16] + sm.red[11][tid][16]);
                const float s3 = (sm.red[12][tid][16] + sm.red[13][tid][16]) + (sm.red[14][tid][16] + sm.red[15][tid][16]);
                dst_p[mt * kTileStride + 256 + tid] = (s0 + s1) + (s2 + s3);
            }
        }
        __syncthreads();

        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const unsigned int prev = __scoped_atomic_fetch_add(flags + nt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            sh_last = (prev == (unsigned int)(KS - 1)) ? 1 : 0;
            if (sh_last) __scoped_atomic_store_n(flags + nt, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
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
                    const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                    a.act[(long long)(r_base + rr) * LOW + col0 + cc] = float_to_bf16(silu(v_out));
                }
                if (do_inj && a.inj_out != nullptr && tid < M_G && r_base + tid < R) {
                    const int idx = mt * kTileStride + 256 + tid;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                    a.inj_out[(long long)(r_base + tid) * STREAMS + nt] = float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __scoped_atomic_fetch_add(flags + 17, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        /* Pre-issue all 4 Phase-2 up_q HBM loads BEFORE waiting on Phase 1 device barrier! */
        {
            const int q_p = wg >> 5;
            const int dp_p = wg & 31;
            const int s_p = wave >> 2;
            const int sub_p = wave & 3;
            const long long up_off_p = ((long long)s_p * 32 + dp_p) * 512;
            const int bp_p = q_p * 16 + sub_p * 4;
            uw[0] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + (long long)(bp_p + 0) * 65536 + up_off_p) + lane));
            uw[1] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + (long long)(bp_p + 1) * 65536 + up_off_p) + lane));
            uw[2] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + (long long)(bp_p + 2) * 65536 + up_off_p) + lane));
            uw[3] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + (long long)(bp_p + 3) * 65536 + up_off_p) + lane));
        }
        if (tid == 0) {
            while (__scoped_atomic_load_n(flags + 17, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u) {
                __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if (__scoped_atomic_fetch_add(flags + 18, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 63u) {
                __scoped_atomic_store_n(flags + 16, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 17, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 18, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a.dev_epoch + 40u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
    }

    /* ===== Phase 2: 4-pp/wave zero-dequant iu8 WMMA W_up + sigmoid mix (64 WGs x 16 waves) ===== */
    {
        const int d0 = wg * 32;
        const int kb_q = lane >> 4;
        const int u16 = lane & 15;
        for (int r = wave; r < R; r += NW) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                a.act + (long long)r * LOW + kb_q * 128 + u16 * 8));
            float af[8];
            unpack_bf16x8(v, af);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(af[j]));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (u16 == 0) sh_act_sc[r][kb_q] = amax * (1.0f / 127.0f);
            const uint2 qv = make_uint2(
                hc_iu8_pack4(af[0], af[1], af[2], af[3], inv),
                hc_iu8_pack4(af[4], af[5], af[6], af[7], inv)
            );
            *reinterpret_cast<uint2 *>(&sm.act_q[r][kb_q * 128 + ((u16 ^ (r & 15)) * 8)]) = qv;
        }
        __syncthreads();

        const int s = wave >> 2;
        const int sub = wave & 3;
        const int kb = sub >> 1;
        const int half = sub & 1;

        hc_iu8_i32x8 da[MT], db[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { da[mt] = hc_iu8_i32x8{}; db[mt] = hc_iu8_i32x8{}; }
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            const hc_iu8_i32x2 wa = { (int)uw[pp][0], (int)uw[pp][1] };
            const hc_iu8_i32x2 wb = { (int)uw[pp][2], (int)uw[pp][3] };
            const int p_in_kb = half * 4 + pp;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rr = mt * 16 + wm_m;
                const int mr = (rr < R) ? rr : 0;
                const int u_sw = (p_in_kb * 2 + wm_h) ^ (mr & 15);
                const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2 *>(&sm.act_q[mr][kb * 128 + u_sw * 8]);
                da[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da[mt], false);
                db[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db[mt], false);
            }
        }

        const float sc_a = a.up_sc[((long long)s * DIMS + d0 + wm_c) * 2 + kb];
        const float sc_b = a.up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * 2 + kb];
        const int d = lane;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r_base = mt * 16;
            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0) && r_base + 8 * wm_h < R) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = 8 * wm_h + e;
                    const int rg = r_base + r;
                    if (rg < R) {
                        const float sf = sh_act_sc[rg][kb];
                        sm.g[s][sub][r][wm_c] = (float)da[mt][e] * (sf * sc_a);
                        sm.g[s][sub][r][16 + wm_c] = (float)db[mt][e] * (sf * sc_b);
                    }
                }
            }
            __syncthreads();
            if (wave < M_G) {
                const int r = r_base + wave;
                if (r < R) {
                    const uint16_t *xr = a.x_out + (long long)r * K + d0 + d;
                    const float g0 = (sm.g[0][0][wave][d] + sm.g[0][1][wave][d]) + (sm.g[0][2][wave][d] + sm.g[0][3][wave][d]);
                    const float g1 = (sm.g[1][0][wave][d] + sm.g[1][1][wave][d]) + (sm.g[1][2][wave][d] + sm.g[1][3][wave][d]);
                    const float g2 = (sm.g[2][0][wave][d] + sm.g[2][1][wave][d]) + (sm.g[2][2][wave][d] + sm.g[2][3][wave][d]);
                    const float g3 = (sm.g[3][0][wave][d] + sm.g[3][1][wave][d]) + (sm.g[3][2][wave][d] + sm.g[3][3][wave][d]);
                    a.mixed[(long long)r * DIMS + d0 + d] =
                        hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
                }
            }
        }
    }
}

#endif

} /* anonymous namespace */

extern "C" __global__ void __launch_bounds__(512)
q4_tp2_hc_1launch_iu8_m8_k(const Tp2Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tp2_hc_1launch_iu8_body<8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(512)
q4_tp2_hc_1launch_iu8_m16_k(const Tp2Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tp2_hc_1launch_iu8_body<16>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(512)
q4_tp2_hc_1launch_iu8_m32_k(const Tp2Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tp2_hc_1launch_iu8_body<32>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(512)
q4_tp2_hc_1launch_iu8_m64_k(const Tp2Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tp2_hc_1launch_iu8_body<64>(a);
#else
    (void)a; __builtin_trap();
#endif
}

void q4_tp2_hc_ar_norm_gates_mix_iu8(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
) {
    Tp2Hc1LaunchIu8Args a{};
    a.h = static_cast<uint16_t *>(h_inout);
    a.local_branch_f32 = local_branch_f32;
    a.inj_in = static_cast<const uint16_t *>(inj_in);
    a.x_out = static_cast<uint16_t *>(x_out);
    a.x_q = x_q;
    a.x_sc = x_sc;
    a.scale = scale;
    a.dn_q = w->dn_q;
    a.dn_sc = w->dn_sc;
    a.up_q = w->up_q;
    a.up_sc = w->up_sc;
    a.act = static_cast<uint16_t *>(act);
    a.inj_out = static_cast<uint16_t *>(inj_out);
    a.mixed = static_cast<uint16_t *>(mixed);
    a.work = hc_work;
    a.peer_recv_base = peer_recv_base;
    a.local_recv_base = local_recv_base;
    a.peer_flag = peer_flag;
    a.local_flag = local_flag;
    a.dev_epoch = dev_epoch;
    a.dev_block_done = dev_block_done;
    a.rank = rank;
    a.slot_u16 = slot_u16;
    a.eps = eps;
    a.rows = static_cast<int>(rows);
    a.n_down = static_cast<int>(w->n_down);
    if (rows <= 8u)       q4_tp2_hc_1launch_iu8_m8_k<<<64u, 512u, 0, stream>>>(a);
    else if (rows <= 16u) q4_tp2_hc_1launch_iu8_m16_k<<<64u, 512u, 0, stream>>>(a);
    else if (rows <= 32u) q4_tp2_hc_1launch_iu8_m32_k<<<64u, 512u, 0, stream>>>(a);
    else                  q4_tp2_hc_1launch_iu8_m64_k<<<64u, 512u, 0, stream>>>(a);
}
