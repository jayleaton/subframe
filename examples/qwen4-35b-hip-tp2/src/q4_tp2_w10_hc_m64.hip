/*
 * q4_tp2_w10_hc_m64.hip — 1x-weight-read, 1-wave (64-WG) Packed INT8 WMMA HC Gates + Mix for
 * M = 17..64 (c=4 M=32, c=8 M=64):
 *   - q4_tp2_hc_ar_norm_gates_mix_m64: single-launch fused FP16-wire P2P AllReduce + RMSNorm +
 *     Packed INT8 WMMA HC Gates (folded inj_out) + pipelined W_up Mix (320 -> 80 launches/step!).
 *   - q4_tp2_hc_gates_mix_m64: non-AR 2-launch path for layer 0 (no pending branch).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_tp2_hc_util.hpp"

namespace {

struct Q4Tp2HcArM64Args {
    const void     *h_in;
    const float    *local_branch_f32;
    const void     *inj_in;
    void           *h_out;
    void           *x_out;
    const float    *scale;
    const int8_t   *dn_q;
    const float    *dn_sc;
    const int8_t   *up_q;
    const float    *up_sc;
    void           *act;
    void           *inj_out;
    void           *mixed;
    void           *work;
    uint16_t       *peer_recv_base;
    const uint16_t *local_recv_base;
    uint32_t       *peer_flag;
    uint32_t       *local_flag;
    uint32_t       *dev_epoch;
    uint32_t       *dev_block_done;
    size_t          slot_u16;
    float           eps;
    uint32_t        rank;
    int             rows;
    int             n_down;
};

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ tf_exl3::u32x4 q4_m64_pack_f32x8_f16(float4 a, float4 b) {
    const __half2 h0 = __floats2half2_rn(a.x, a.y);
    const __half2 h1 = __floats2half2_rn(a.z, a.w);
    const __half2 h2 = __floats2half2_rn(b.x, b.y);
    const __half2 h3 = __floats2half2_rn(b.z, b.w);
    tf_exl3::u32x4 o;
    o[0] = *reinterpret_cast<const uint32_t *>(&h0);
    o[1] = *reinterpret_cast<const uint32_t *>(&h1);
    o[2] = *reinterpret_cast<const uint32_t *>(&h2);
    o[3] = *reinterpret_cast<const uint32_t *>(&h3);
    return o;
}

__device__ __forceinline__ void q4_m64_unpack_f16x8(tf_exl3::u32x4 u, float (&v)[8]) {
    const uint32_t w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w3));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}
#endif

template <int MT>
__global__ void __launch_bounds__(256)
q4_tp2_hc_ar_norm_gates_mix_m64_k(const Q4Tp2HcArM64Args a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    using namespace q4_tp2_hc;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = 8192;
    constexpr int N_KB_DN = K >> 7, N_KB_UP = LOW >> 7;
    constexpr int S_PER_WG = (MT == 2) ? 2 : 4;

    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int p = (int)blockIdx.x;  /* 0..15 */
    const int s = (int)blockIdx.y;  /* 0..3 */
    const int wg_id = s * 16 + p;   /* 0..63 */
    const int R = a.rows;           /* 17..32 (MT=2) or 33..64 (MT=4) */

    __shared__ uint32_t s_ep;
    __shared__ int      s_last;
    __shared__ union {
        float sq[8];
        __attribute__((aligned(16))) uint16_t xs[8][16 * 64];
        __attribute__((aligned(16))) float    red[8][16][16];
        __attribute__((aligned(16))) uint16_t act_s[32][LOW];
        __attribute__((aligned(16))) float    g[STREAMS][2][16][32];
    } sm;

    /* 0) Advance per-WG epoch (64..127 -> zero exit barrier!) & push local_branch_f32 -> peer_recv. */
    const uint32_t ep_idx = 64u + (uint32_t)wg_id;
    if (tid == 0) {
        s_ep = a.dev_epoch[ep_idx] + 1u;
        a.dev_epoch[ep_idx] = s_ep;
    }
    u32x4 lb_push{};
    if (wg_id < R) {
        const float4 *ls = reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)wg_id * DIMS);
        lb_push = q4_m64_pack_f32x8_f16(*gl(ls + tid * 2), *gl(ls + tid * 2 + 1));
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * a.slot_u16 + (a.slot_u16 - 262144u);

    int is_leader = 0;
    if (wg_id < R) {
        reinterpret_cast<u32x4 *>(a.peer_recv_base + off + (size_t)wg_id * DIMS)[tid] = lb_push;
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                a.dev_block_done + 8u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if ((int)prev == R - 1) {
                __scoped_atomic_store_n(a.dev_block_done + 8u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(a.peer_flag + 64u, ep, __ATOMIC_RELEASE);
                is_leader = 1;
            }
        }
    }

    /* 0.5) Overlap HBM prefetches (first norm stream, local_branch, first 2 W_down bursts) with PCIe RTT! */
    const int nr = (MT == 2) ? (wg_id >> 1) : wg_id;
    const int ns0 = (MT == 2) ? ((wg_id & 1) * 2) : 0;
    const bool do_norm = (nr < R);
    const int norm_wgs = (MT == 2) ? (2 * R) : R;
    u32x4 h_raw0{}, lb_norm{};
    float inj_v0 = 0.f;
    float4 sc0_0{}, sc1_0{};
    if (do_norm) {
        const size_t h_off0 = (size_t)(nr * 4 + ns0) * DIMS + (size_t)tid * 8u;
        const size_t s_off0 = (size_t)ns0 * DIMS + (size_t)tid * 8u;
        h_raw0 = *gl(reinterpret_cast<const u32x4 *>(static_cast<const uint16_t *>(a.h_in) + h_off0));
        inj_v0 = bf16_to_float(static_cast<const uint16_t *>(a.inj_in)[nr * 4 + ns0]);
        sc0_0 = *gl(reinterpret_cast<const float4 *>(a.scale + s_off0));
        sc1_0 = *gl(reinterpret_cast<const float4 *>(a.scale + s_off0 + 4u));
        if constexpr (MT == 4) {
            lb_norm = lb_push;
        } else {
            const float4 *ls_n = reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)nr * DIMS);
            lb_norm = q4_m64_pack_f32x8_f16(*gl(ls_n + tid * 2), *gl(ls_n + tid * 2 + 1));
        }
    }

    const int col0 = p * 16;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_g0 = k_wave >> 7;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB_DN + kb_g0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB_DN + kb_g0 + 1];
    const u32x4 *dn_wave = reinterpret_cast<const u32x4 *>(
        a.dn_q + ((long long)p * K * 16) + (long long)(s * 8 + wave) * 4096);
    u32x4 pw0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    if (tid == 0) {
        if (is_leader) {
            while (__atomic_load_n(a.local_flag + 64u, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
            __scoped_atomic_store_n(a.dev_epoch + 41u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(a.dev_epoch + 41u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    /* 1) Reduce peer FP16 once per WG, inject into S_PER_WG streams, RMSNorm -> L2-hot x_out. */
    if (do_norm) {
        const u32x4 pb_f16 = reinterpret_cast<const u32x4 *>(a.local_recv_base + off + (size_t)nr * DIMS)[tid];
        float lv[8], pv[8], br[8];
        q4_m64_unpack_f16x8(lb_norm, lv);
        q4_m64_unpack_f16x8(pb_f16, pv);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            br[j] = round_k<2>((a.rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));

        for (int k = 0; k < S_PER_WG; ++k) {
            const int ns = ns0 + k;
            const size_t h_off = (size_t)(nr * 4 + ns) * DIMS + (size_t)tid * 8u;
            const size_t s_off = (size_t)ns * DIMS + (size_t)tid * 8u;
            u32x4 h_raw = h_raw0;
            float inj_v = inj_v0;
            float4 sc0 = sc0_0, sc1 = sc1_0;
            if (k != 0) {
                h_raw = *gl(reinterpret_cast<const u32x4 *>(static_cast<const uint16_t *>(a.h_in) + h_off));
                inj_v = bf16_to_float(static_cast<const uint16_t *>(a.inj_in)[nr * 4 + ns]);
                sc0 = *gl(reinterpret_cast<const float4 *>(a.scale + s_off));
                sc1 = *gl(reinterpret_cast<const float4 *>(a.scale + s_off + 4u));
            }
            float v[8];
            hc_fuse_unpack8<2>(h_raw, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = round_k<2>(v[j] + round_k<2>(br[j] * inj_v));
            *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(a.h_out) + h_off) = hc_fuse_pack8<2>(v);
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) sq += v[2 * j] * v[2 * j] + v[2 * j + 1] * v[2 * j + 1];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
            if (lane == 0) sm.sq[wave] = sq;
            __syncthreads();
            const float total = (sm.sq[0] + sm.sq[1]) + (sm.sq[2] + sm.sq[3])
                              + (sm.sq[4] + sm.sq[5]) + (sm.sq[6] + sm.sq[7]);
            const float rinv = rsqrtf(total / static_cast<float>(DIMS) + a.eps);
            const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
            float xf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xf[j] = round_k<2>((v[j] * rinv) * sc[j]);
            *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(a.x_out) + h_off) = hc_fuse_pack8<2>(xf);
            if (k + 1 < S_PER_WG) __syncthreads();
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                a.dev_block_done + 9u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if ((int)prev == norm_wgs - 1) {
                __scoped_atomic_store_n(a.dev_block_done + 9u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a.dev_epoch + 42u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(a.dev_epoch + 42u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    /* 2) Uniform Packed W_down WMMA (64 WGs, 1x weight read across all MT tiles; inj_out after Phase 3!). */
    const int x_r0 = lane >> 3, x_u = lane & 7;
    hc_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = hc_f32x8{};

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d_blk[mt] = hc_f32x8{};
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
            }
            const hc_bf16x8 wb[4] = {
                hc_i8x8_to_bf16x8(make_uint2(cur0[0], cur0[1])),
                hc_i8x8_to_bf16x8(make_uint2(cur0[2], cur0[3])),
                hc_i8x8_to_bf16x8(make_uint2(cur1[0], cur1[1])),
                hc_i8x8_to_bf16x8(make_uint2(cur1[2], cur1[3])),
            };
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m0 = mt * 16, R_mt = min(16, R - m0);
                if (R_mt <= 0) break;
                for (int r = x_r0; r < R_mt; r += 4) {
                    const u32x4 xv = *gl(reinterpret_cast<const u32x4 *>(
                        static_cast<const uint16_t *>(a.x_out) + (long long)(m0 + r) * K + koff + x_u * 8));
                    *reinterpret_cast<u32x4 *>(&sm.xs[wave][hc_swiz64(r, x_u)]) = xv;
                }
                __builtin_amdgcn_wave_barrier();
                const int wm_mr = (wm_m < R_mt) ? wm_m : 0;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(&sm.xs[wave][hc_swiz64(wm_mr, u)]);
                    d_blk[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, wb[kk], d_blk[mt]);
                }
                __builtin_amdgcn_wave_barrier();
            }
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][e] = fmaf(d_blk[mt][e], wsc, acc[mt][e]);
        }
    }

    unsigned int *flags = static_cast<unsigned int *>(a.work);
    float *part = reinterpret_cast<float *>(static_cast<uint8_t *>(a.work) + 512);
    const int rr = tid >> 4, cc = tid & 15;
    for (int mt = 0; mt < MT; ++mt) {
        const int m0 = mt * 16, R_mt = min(16, R - m0);
        if (R_mt <= 0) break;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = 8 * wm_h + e;
            if (r < R_mt) sm.red[wave][r][wm_c] = acc[mt][e];
        }
        __syncthreads();
        float *dst_p = part + ((long long)(p * 4 + s) * 4 + mt) * 256;
        if (rr < R_mt) {
            const float w01 = sm.red[0][rr][cc] + sm.red[1][rr][cc];
            const float w23 = sm.red[2][rr][cc] + sm.red[3][rr][cc];
            const float w45 = sm.red[4][rr][cc] + sm.red[5][rr][cc];
            const float w67 = sm.red[6][rr][cc] + sm.red[7][rr][cc];
            dst_p[rr * 16 + cc] = (w01 + w23) + (w45 + w67);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        const unsigned int prev = __scoped_atomic_fetch_add(flags + p, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        s_last = (prev == 3u) ? 1 : 0;
        if (s_last) __scoped_atomic_store_n(flags + p, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (s_last) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = mt * 16, R_mt = min(16, R - m0);
            if (R_mt <= 0) break;
            if (rr < R_mt) {
                const int idx = rr * 16 + cc;
                const float s0 = part[((long long)(p * 4 + 0) * 4 + mt) * 256 + idx];
                const float s1 = part[((long long)(p * 4 + 1) * 4 + mt) * 256 + idx];
                const float s2 = part[((long long)(p * 4 + 2) * 4 + mt) * 256 + idx];
                const float s3 = part[((long long)(p * 4 + 3) * 4 + mt) * 256 + idx];
                const float v_out = round_k<2>(round_k<2>((s0 + s1) + (s2 + s3)) * 0.25f);
                static_cast<uint16_t *>(a.act)[(long long)(m0 + rr) * LOW + col0 + cc] = float_to_bf16(silu(v_out));
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            const uint32_t done = __scoped_atomic_fetch_add(
                a.dev_block_done + 10u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (done == 15u) {
                __scoped_atomic_store_n(a.dev_block_done + 10u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a.dev_epoch + 43u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }

    /* Prefetch first W_up burst while waiting for Barrier 3 (cached for MT==4 so chunk 1 hits MALL!). */
    const int bx = wg_id, q = bx >> 5, d_pair = bx & 31, d0 = bx * 32;
    const int su = wave >> 1, kbu = wave & 1, p0 = kbu * 8;
    const long long uoff0 = (((long long)q * 16 + p0) * 65536) + ((long long)su * 32 + d_pair) * 512;
    auto load_up = [&](long long uoff) -> u32x4 {
        const u32x4 *ptr = gl(reinterpret_cast<const u32x4 *>(a.up_q + uoff) + lane);
        if constexpr (MT == 4) return *ptr;
        else return __builtin_nontemporal_load(ptr);
    };
    u32x4 u_pf = load_up(uoff0);
    const float sc_a = a.up_sc[((long long)su * DIMS + d0 + wm_c) * N_KB_UP + kbu];
    const float sc_b = a.up_sc[((long long)su * DIMS + d0 + 16 + wm_c) * N_KB_UP + kbu];

    if (tid == 0) {
        while (__scoped_atomic_load_n(a.dev_epoch + 43u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    /* 3) Pipelined 32-row chunked Packed W_up + Sigmoid Mix (16 KiB LDS, da[2]/db[2] -> 2x occupancy!). */
    const int a_r0 = tid >> 5, a_u = tid & 31;
    const int d = tid & 31;
    constexpr int N_CHUNKS = MT / 2;
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        const int m_base = ch * 32;
        const int R_ch = min(32, R - m_base);
        if (R_ch <= 0) break;
        if (ch > 0) {
            u_pf = load_up(uoff0);
            __syncthreads();
        }
        for (int r = a_r0; r < R_ch; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                static_cast<const uint16_t *>(a.act) + (long long)(m_base + r) * LOW + a_u * 8));
            *reinterpret_cast<u32x4 *>(&sm.act_s[r][a_u * 8]) = v;
        }
        __syncthreads();

        hc_f32x8 da[2] = { {}, {} }, db[2] = { {}, {} };
#pragma unroll 2
        for (int pp = 0; pp < 8; ++pp) {
            const int pu = p0 + pp;
            const u32x4 u = u_pf;
            if (pp + 1 < 8) {
                const long long uoffn = (((long long)q * 16 + pu + 1) * 65536) + ((long long)su * 32 + d_pair) * 512;
                u_pf = load_up(uoffn);
            }
            const hc_bf16x8 wa = hc_i8x8_to_bf16x8(make_uint2(u[0], u[1]));
            const hc_bf16x8 wb = hc_i8x8_to_bf16x8(make_uint2(u[2], u[3]));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rloc = mt * 16 + wm_m;
                const int mr = (rloc < R_ch) ? rloc : 0;
                const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(&sm.act_s[mr][pu * 16 + 8 * wm_h]);
                da[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, wa, da[mt]);
                db[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, wb, db[mt]);
            }
        }

        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = m_base + mt * 16, R_mt = min(16, R - m0);
            if (R_mt <= 0) break;
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 8 * wm_h + e;
                if (r < R_mt) {
                    sm.g[su][kbu][r][wm_c] = da[mt][e] * sc_a;
                    sm.g[su][kbu][r][16 + wm_c] = db[mt][e] * sc_b;
                }
            }
            __syncthreads();
#pragma unroll
            for (int rr2 = 0; rr2 < 2; ++rr2) {
                const int r = rr2 * 8 + (tid >> 5);
                if (r < R_mt) {
                    const uint16_t *xr = static_cast<const uint16_t *>(a.x_out) + (long long)(m0 + r) * K + d0 + d;
                    const float g0 = sm.g[0][0][r][d] + sm.g[0][1][r][d];
                    const float g1 = sm.g[1][0][r][d] + sm.g[1][1][r][d];
                    const float g2 = sm.g[2][0][r][d] + sm.g[2][1][r][d];
                    const float g3 = sm.g[3][0][r][d] + sm.g[3][1][r][d];
                    static_cast<uint16_t *>(a.mixed)[(long long)(m0 + r) * DIMS + d0 + d] =
                        hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
                }
            }
        }
    }
    q4_hc_epilogue_inj_out(a.x_out, a.dn_q, a.dn_sc, a.inj_out, sm.sq, wg_id, tid, wave, lane, R, a.n_down);
#else
    (void)a;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

void q4_tp2_hc_ar_norm_gates_mix_m64(
    const void *h_in, const float *local_branch_f32, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
) {
    Q4Tp2HcArM64Args a{};
    a.h_in = h_in; a.local_branch_f32 = local_branch_f32; a.inj_in = inj_in;
    a.h_out = h_out; a.x_out = x_out; a.scale = scale;
    a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = act; a.inj_out = inj_out; a.mixed = mixed; a.work = hc_work;
    a.peer_recv_base = peer_recv_base; a.local_recv_base = local_recv_base;
    a.peer_flag = peer_flag; a.local_flag = local_flag;
    a.dev_epoch = dev_epoch; a.dev_block_done = dev_block_done;
    a.slot_u16 = slot_u16; a.eps = eps; a.rank = rank;
    a.rows = (int)rows; a.n_down = (int)w->n_down;
    if (rows <= 32u) q4_tp2_hc_ar_norm_gates_mix_m64_k<2><<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(a);
    else             q4_tp2_hc_ar_norm_gates_mix_m64_k<4><<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(a);
}
