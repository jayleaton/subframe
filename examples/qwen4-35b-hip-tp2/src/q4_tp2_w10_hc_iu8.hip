/* q4_tp2_w10_hc_iu8.hip — TP=2 2-launch zero-spill FP16-wire P2P AllReduce + GFX12 INT8 WMMA HC (M=2..64). */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_tp2_hc_util.hpp"

namespace {

using hc_iu8_i32x2 = int __attribute__((ext_vector_type(2)));
using hc_iu8_i32x8 = int __attribute__((ext_vector_type(8)));

struct Tp2HcWaitIu8Args {
    uint16_t *h; const float *local_branch_f32; const uint16_t *inj_in; uint16_t *x_out;
    int8_t *x_q; float *x_sc; const float *scale;
    const int8_t *dn_q; const float *dn_sc; const int8_t *up_q; const float *up_sc;
    uint16_t *act; uint16_t *inj_out; uint16_t *mixed; void *work;
    const uint16_t *local_recv_base; uint32_t *local_flag; uint32_t *dev_epoch;
    const uint32_t *d_actual_M;
    uint16_t *const *tap_rings; const uint32_t *tap_pos; uint32_t tap_slot;
    uint32_t rank; size_t slot_u16; float eps; int rows; int n_down;
};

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

/* Launch 1: Lean R-WG x 256T coalesced uint4 FP16 P2P push -> immediate peer_flag[64] release. */
__global__ void __launch_bounds__(256) q4_tp2_hc_push_f16_k(
    const float *__restrict__ local_branch_f32,
    uint16_t *__restrict__ peer_recv_base,
    uint32_t *__restrict__ peer_flag,
    uint32_t *__restrict__ dev_epoch,
    uint32_t *__restrict__ dev_block_done,
    size_t slot_u16,
    uint32_t rows,
    const uint32_t *__restrict__ d_actual_M
) {
    __shared__ uint32_t sh_ep;
    const uint32_t tid = threadIdx.x;
    const uint32_t r = blockIdx.x;
    if (tid == 0u) {
        sh_ep = __scoped_atomic_load_n(dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = sh_ep;
    uint32_t act_r = rows;
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < act_r) act_r = am;
    }
    if (r < act_r) {
        const size_t p2p_off = (size_t)(ep & 1u) * slot_u16 + (slot_u16 - 262144u);
        const size_t i = (size_t)r * 256u + (size_t)tid;
        const float4 *src = reinterpret_cast<const float4 *>(local_branch_f32);
        uint4 *dst = reinterpret_cast<uint4 *>(peer_recv_base + p2p_off);
        dst[i] = hc_pack_f32x8_to_f16_u4(src[2u * i], src[2u * i + 1u]);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == rows - 1u) {
            __scoped_atomic_store_n(dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(peer_flag + 64u, ep, __ATOMIC_RELEASE);
        }
    }
}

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

__device__ __forceinline__ void hc_norm_quant_stream(
    const Tp2HcWaitIu8Args &a, const float *vals, const float *nw, int r, int s, int d0, int wave, int lane
) {
    using namespace tf_exl3;
    using namespace q4_tp2_hc;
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
    using namespace q4_tp2_hc;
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

/* Launch 2: 64-WG x 512T overlapped dn_q prefetch + wait + fused norm/quant + iu8 WMMA W_down & W_up. */
template <int M_CAP, bool DO_TAP>
__device__ __forceinline__ void tp2_hc_wait_iu8_body(const Tp2HcWaitIu8Args &a) {
    using namespace tf_exl3;
    using namespace q4_tp2_hc;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    constexpr int N_KB = 64, KS = 4, NW = 16, kTileStride = 272;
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

    __shared__ union {
        float norm[STREAMS][NW];
        __attribute__((aligned(16))) int8_t xs_q[NW][HALF_ROWS * 64];
        struct {
            __attribute__((aligned(16))) float red[NW][HALF_ROWS][16];
            __attribute__((aligned(16))) float inj_red[NW][HALF_ROWS];
        } p1;
        __attribute__((aligned(16))) int8_t act_q[HALF_ROWS][LOW];
        __attribute__((aligned(16))) float g[STREAMS][4][M_G][32];
    } sm;
    __shared__ float sh_act_sc[HALF_ROWS][2];
    __shared__ uint32_t sh_ep, sh_slot;
    __shared__ int sh_last;

    /* ===== OVERLAP: Pre-issue ALL 4 dn_q HBM loads + 1-u32 w_inj immediately while PCIe RTT lands! ===== */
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
    const uint32_t w_inj = do_inj
        ? __builtin_nontemporal_load(reinterpret_cast<const uint32_t *>(gl(a.dn_q + (long long)(LOW + nt) * K + k_wave)) + lane)
        : 0u;

    unsigned int *flags = static_cast<unsigned int *>(a.work);
    float *part = reinterpret_cast<float *>(static_cast<uint8_t *>(a.work) + 512);
    if (tid == 0) {
        sh_ep = __scoped_atomic_load_n(a.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
        sh_slot = __scoped_atomic_load_n(flags + 68, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
    }
    __syncthreads();
    const uint32_t ep = sh_ep;
    const uint32_t slot = sh_slot;
    const size_t p2p_off = (size_t)(ep & 1u) * a.slot_u16 + (a.slot_u16 - 262144u);

    /* ===== Phase 0b+0c: Tight-poll peer FP16 -> fused reduce + inject + RMSNorm + per-128 INT8 quant ===== */
    constexpr int SPW = (M_CAP <= 16) ? 1 : ((M_CAP <= 32) ? 2 : 4);
    constexpr int WPR = STREAMS / SPW;
    const int n_norm = R * WPR;
    const int n_norm_wgs = (n_norm < 64) ? n_norm : 64;
    if (wg < n_norm_wgs) {
        if (tid == 0) {
            if (wg == 0) {
                while (__atomic_load_n(a.local_flag + 64u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                __scoped_atomic_store_n(a.dev_epoch + 41u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(a.dev_epoch + 41u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ep)
                    __builtin_amdgcn_s_sleep(1);
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
        const int d0 = tid * 4;
        for (int wi = wg; wi < n_norm; wi += 64) {
            const int r = wi / WPR, s0 = (wi % WPR) * SPW;
            float lv[4], pv[4], br[4];
            hc_unpack_f16_u2(hc_pack_f32x4_to_f16_u2(*reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)r * DIMS + (size_t)d0)), lv);
            hc_unpack_f16_u2(*reinterpret_cast<const uint2 *>(a.local_recv_base + p2p_off + (size_t)r * DIMS + (size_t)d0), pv);
#pragma unroll
            for (int j = 0; j < 4; ++j) br[j] = round_k<2>((a.rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));
            float vals[SPW][4];
#pragma unroll
            for (int k = 0; k < SPW; ++k)
                hc_inject_stream(a, br, vals[k], &sm.norm[k][wave], r, s0 + k, d0, lane);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < SPW; ++k)
                hc_norm_quant_stream(a, vals[k], sm.norm[k], r, s0 + k, d0, wave, lane);
            if (wi + 64 < n_norm) __syncthreads();
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            __scoped_atomic_fetch_add(flags + 64 + slot, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    const float wsc = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g];
    const float isc = do_inj ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_g] : 0.f;
    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + 64 + slot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)n_norm_wgs) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();

    /* ===== Phase 1: 1 kb/wave zero-dequant iu8 WMMA W_down + sdot4 inj (0 d_inj WMMA imbalance, -16 VGPRs!) ===== */
    u32x4 uw[4];
    {
        const int x_r0 = lane >> 2;
        const int x_u4 = lane & 3;
        float *dst_p = part + ((long long)nt * KS + ks) * s_stride;
        const int rr = tid >> 4;
        const int cc = tid & 15;

        for (int mh = 0; mh < N_MH; ++mh) {
            const int r_lo = mh * 16;
            if (r_lo >= R) break;
            const int r_hi = ((r_lo + 16) < R) ? (r_lo + 16) : R;
            const float xsl = (lane < 16 && r_lo + lane < R) ? a.x_sc[(long long)(r_lo + lane) * N_KB + kb_g] : 0.0f;

            hc_iu8_i32x8 d_blk = hc_iu8_i32x8{};
            int acc_inj = 0;

            auto run_c64 = [&](int hh, const u32x4 &c0, const u32x4 &c1) __attribute__((always_inline)) {
                const int koff = k_wave + hh * 64;
                for (int r = r_lo + x_r0; r < r_hi; r += 8) {
                    const int rl = r - r_lo;
                    const u32x4 xv = *gl(reinterpret_cast<const u32x4 *>(
                        a.x_q + (long long)r * K + koff + x_u4 * 16));
                    *reinterpret_cast<uint2 *>(&sm.xs_q[wave][rl * 64 + (((x_u4 * 2 + 0) ^ (rl & 7)) * 8)]) = make_uint2(xv[0], xv[1]);
                    *reinterpret_cast<uint2 *>(&sm.xs_q[wave][rl * 64 + (((x_u4 * 2 + 1) ^ (rl & 7)) * 8)]) = make_uint2(xv[2], xv[3]);
                }
                __builtin_amdgcn_wave_barrier();
                const hc_iu8_i32x2 wb[4] = {
                    { (int)c0[0], (int)c0[1] }, { (int)c0[2], (int)c0[3] },
                    { (int)c1[0], (int)c1[1] }, { (int)c1[2], (int)c1[3] },
                };
                const int mr = (r_lo + wm_m < r_hi) ? wm_m : 0;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2 *>(
                        &sm.xs_q[wave][mr * 64 + ((u ^ (mr & 7)) * 8)]);
                    d_blk = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb[kk], d_blk, false);
                }
                if (do_inj) {
                    const int rl = (lane < HALF_ROWS && r_lo + lane < r_hi) ? lane : 0;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint2 x2 = *reinterpret_cast<const uint2 *>(&sm.xs_q[wave][rl * 64 + ((u ^ (rl & 7)) * 8)]);
                        const int wl = __builtin_amdgcn_readlane(static_cast<int>(w_inj), hh * 16 + u * 2 + 0);
                        const int wh = __builtin_amdgcn_readlane(static_cast<int>(w_inj), hh * 16 + u * 2 + 1);
                        acc_inj = __builtin_amdgcn_sudot4(true, static_cast<int>(x2.x), true, wl, acc_inj, false);
                        acc_inj = __builtin_amdgcn_sudot4(true, static_cast<int>(x2.y), true, wh, acc_inj, false);
                    }
                }
                __builtin_amdgcn_wave_barrier();
            };

            run_c64(0, w0, w1);
            run_c64(1, w2, w3);

            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = 8 * wm_h + e;
                    const int rg = r_lo + r;
                    const float xs_r = __shfl(xsl, (rg < R) ? r : 0, 32);
                    if (rg < R) sm.p1.red[wave][r][wm_c] = ((float)d_blk[e] * xs_r) * wsc;
                }
            }
            if (do_inj && lane < HALF_ROWS && r_lo + lane < R) {
                sm.p1.inj_red[wave][lane] = ((float)acc_inj * xsl) * isc;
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

        /* Pre-issue all 4 Phase-2 up_q HBM loads as soon as w0..w3 are dead (overlaps flags+nt, sh_last & barrier!). */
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
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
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
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                __scoped_atomic_fetch_add(flags + 66 + slot, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        if (tid == 0) {
            while (__scoped_atomic_load_n(flags + 66 + slot, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u) {
                __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if (wg == 0) {
                const uint32_t nslot = slot ^ 1u;
                __scoped_atomic_store_n(flags + 64 + nslot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 66 + nslot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 68, nslot, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a.dev_epoch + 40u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
    }

    /* ===== Phase 2: 4-pp/wave zero-dequant iu8 WMMA W_up + sigmoid mix (2-half loop at M=64 -> ZERO spill!) ===== */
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
            const int r_lo = mh * 16;
            if (r_lo >= R) break;
            const int r_hi = ((r_lo + 16) < R) ? (r_lo + 16) : R;
            if (r_lo + wave < r_hi) {
                const int r = r_lo + wave;
                const int rl = wave;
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
                if (u16 == 0) sh_act_sc[rl][kb_q] = amax * (1.0f / 127.0f);
                const uint2 qv = make_uint2(
                    hc_iu8_pack4(af[0], af[1], af[2], af[3], inv),
                    hc_iu8_pack4(af[4], af[5], af[6], af[7], inv)
                );
                *reinterpret_cast<uint2 *>(&sm.act_q[rl][kb_q * 128 + ((u16 ^ (rl & 15)) * 8)]) = qv;
            }
            __syncthreads();

            hc_iu8_i32x8 da = hc_iu8_i32x8{}, db = hc_iu8_i32x8{};
            const int mr = (r_lo + wm_m < r_hi) ? wm_m : 0;
#pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                const hc_iu8_i32x2 wa = { (int)uw[pp][0], (int)uw[pp][1] };
                const hc_iu8_i32x2 wb = { (int)uw[pp][2], (int)uw[pp][3] };
                const int p_in_kb = half * 4 + pp;
                const int u_sw = (p_in_kb * 2 + wm_h) ^ (mr & 15);
                const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2 *>(&sm.act_q[mr][kb * 128 + u_sw * 8]);
                da = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da, false);
                db = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db, false);
            }

            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0) && r_lo + 8 * wm_h < R) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = 8 * wm_h + e;
                    const int rg = r_lo + r;
                    if (rg < R) {
                        const float sf = sh_act_sc[r][kb];
                        sm.g[s][sub][r][wm_c] = (float)da[e] * (sf * sc_a);
                        sm.g[s][sub][r][16 + wm_c] = (float)db[e] * (sf * sc_b);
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
            if (mh + 1 < N_MH && (mh + 1) * 16 < R) __syncthreads();
        }
    }
}

#endif

} /* anonymous namespace */

#if TF_DEVICE_WMMA_GFX12
#define Q4_DEF_HC_WAIT_IU8(M_) \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_k(const Tp2HcWaitIu8Args a) { tp2_hc_wait_iu8_body<M_, false>(a); } \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_tap_k(const Tp2HcWaitIu8Args a) { tp2_hc_wait_iu8_body<M_, true>(a); }
#else
#define Q4_DEF_HC_WAIT_IU8(M_) \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_k(const Tp2HcWaitIu8Args a) { (void)a; __builtin_trap(); } \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_tap_k(const Tp2HcWaitIu8Args a) { (void)a; __builtin_trap(); }
#endif
Q4_DEF_HC_WAIT_IU8(8) Q4_DEF_HC_WAIT_IU8(16) Q4_DEF_HC_WAIT_IU8(32) Q4_DEF_HC_WAIT_IU8(64)
#undef Q4_DEF_HC_WAIT_IU8

static void q4_tp2_hc_ar_norm_gates_mix_iu8_impl(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, const uint32_t *d_actual_M,
    uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot, hipStream_t stream
) {
    if (!already_pushed) {
        q4_tp2_hc_push_f16_k<<<rows, 256u, 0, stream>>>(
            local_branch_f32, peer_recv_base, peer_flag, dev_epoch, dev_block_done, slot_u16, rows, d_actual_M);
    }
    Tp2HcWaitIu8Args a{};
    a.h = static_cast<uint16_t *>(h_inout); a.local_branch_f32 = local_branch_f32;
    a.inj_in = static_cast<const uint16_t *>(inj_in); a.x_out = static_cast<uint16_t *>(x_out);
    a.x_q = x_q; a.x_sc = x_sc; a.scale = scale;
    a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = static_cast<uint16_t *>(act); a.inj_out = static_cast<uint16_t *>(inj_out);
    a.mixed = static_cast<uint16_t *>(mixed); a.work = hc_work;
    a.local_recv_base = local_recv_base; a.local_flag = local_flag; a.dev_epoch = dev_epoch;
    a.d_actual_M = d_actual_M; a.tap_rings = tap_rings; a.tap_pos = tap_pos; a.tap_slot = tap_slot;
    a.rank = rank; a.slot_u16 = slot_u16; a.eps = eps; a.rows = (int)rows; a.n_down = (int)w->n_down;
    if (tap_rings != nullptr) {
        if (rows <= 8u)       q4_tp2_hc_wait_iu8_m8_tap_k<<<64u, 512u, 0, stream>>>(a);
        else if (rows <= 16u) q4_tp2_hc_wait_iu8_m16_tap_k<<<64u, 512u, 0, stream>>>(a);
        else if (rows <= 32u) q4_tp2_hc_wait_iu8_m32_tap_k<<<64u, 512u, 0, stream>>>(a);
        else                  q4_tp2_hc_wait_iu8_m64_tap_k<<<64u, 512u, 0, stream>>>(a);
    } else if (rows <= 8u) q4_tp2_hc_wait_iu8_m8_k<<<64u, 512u, 0, stream>>>(a);
    else if (rows <= 16u)  q4_tp2_hc_wait_iu8_m16_k<<<64u, 512u, 0, stream>>>(a);
    else if (rows <= 32u)  q4_tp2_hc_wait_iu8_m32_k<<<64u, 512u, 0, stream>>>(a);
    else                   q4_tp2_hc_wait_iu8_m64_k<<<64u, 512u, 0, stream>>>(a);
}

void q4_tp2_hc_ar_norm_gates_mix_iu8(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
) {
    q4_tp2_hc_ar_norm_gates_mix_iu8_impl(
        h_inout, local_branch_f32, inj_in, x_out, x_q, x_sc, scale, w, act, inj_out, mixed, hc_work,
        eps, peer_recv_base, local_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done,
        rank, slot_u16, rows, 0, nullptr, nullptr, nullptr, 0u, stream);
}

void q4_tp2_hc_ar_norm_gates_mix_iu8_pushed(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, const uint32_t *d_actual_M,
    uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot, hipStream_t stream
) {
    q4_tp2_hc_ar_norm_gates_mix_iu8_impl(
        h_inout, local_branch_f32, inj_in, x_out, x_q, x_sc, scale, w, act, inj_out, mixed, hc_work,
        eps, peer_recv_base, local_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done,
        rank, slot_u16, rows, already_pushed, d_actual_M, tap_rings, tap_pos, tap_slot, stream);
}
