/*
 * q4_tp2_w10_hc_m16.hip — Single-launch fused FP16-wire P2P AllReduce + RMSNorm + Packed INT8
 * WMMA HC Gates + Packed INT8 WMMA Mix for M = 2..16 (64 WGs x 256T, 16 KiB LDS).
 * Uses per-stream Phase 1 barrier, 2-deep W_up prefetch, and 64-WG zero-barrier inj_out epilogue.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_tp2_hc_util.hpp"

namespace {

struct Q4Tp2HcArM16Args {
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
__device__ __forceinline__ tf_exl3::u32x4 q4_m16_pack_f32x8_f16(float4 a, float4 b) {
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

__device__ __forceinline__ void q4_m16_unpack_f16x8(tf_exl3::u32x4 u, float (&v)[8]) {
    const uint32_t w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w3));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}
#endif

__global__ void __launch_bounds__(256)
q4_tp2_hc_ar_norm_gates_mix_m16_k(const Q4Tp2HcArM16Args a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    using namespace q4_tp2_hc;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB_DN = K >> 7;
    constexpr int N_KB_UP = LOW >> 7;

    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); /* 0..7 */
    const int lane = tid & 31;
    const int p = (int)blockIdx.x;      /* 0..15 */
    const int s = (int)blockIdx.y;      /* 0..3 */
    const int wg_id = s * 16 + p;       /* 0..63 */
    const int R = a.rows;               /* 2..16 */

    __shared__ uint32_t s_ep;
    __shared__ int      s_last;
    __shared__ union {
        float sq[8];
        __attribute__((aligned(16))) uint16_t xs[8][16 * 64];
        __attribute__((aligned(16))) float    red[8][16][16];
        __attribute__((aligned(16))) uint16_t act_s[16][LOW];
        __attribute__((aligned(16))) float    g[STREAMS][2][16][32];
    } sm;

    /* 0) Advance per-WG epoch (64..127 -> zero exit barrier!) & push local_branch_f32 -> peer_recv. */
    const uint32_t ep_idx = 64u + (uint32_t)wg_id;
    if (tid == 0) {
        s_ep = a.dev_epoch[ep_idx] + 1u;
        a.dev_epoch[ep_idx] = s_ep;
    }
    const bool do_push = (s == 0 && p < R);
    u32x4 lb_push{};
    if (do_push) {
        const float4 *ls = reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)p * DIMS);
        lb_push = q4_m16_pack_f32x8_f16(*gl(ls + tid * 2), *gl(ls + tid * 2 + 1));
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * a.slot_u16 + (a.slot_u16 - 262144u);

    int is_leader = 0;
    if (do_push) {
        reinterpret_cast<u32x4 *>(a.peer_recv_base + off + (size_t)p * DIMS)[tid] = lb_push;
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

    /* 0.5) Overlap HBM prefetches (h_in, scale, local_branch, first 2 W_down bursts) with PCIe RTT! */
    const bool do_norm = (p < R);
    const size_t h_off = (size_t)(p * 4 + s) * DIMS + (size_t)tid * 8u;
    const size_t s_off = (size_t)s * DIMS + (size_t)tid * 8u;
    u32x4 h_raw{}, lb_norm{};
    float inj_v = 0.f;
    float4 sc0{}, sc1{};
    if (do_norm) {
        h_raw = *gl(reinterpret_cast<const u32x4 *>(static_cast<const uint16_t *>(a.h_in) + h_off));
        inj_v = bf16_to_float(static_cast<const uint16_t *>(a.inj_in)[p * 4 + s]);
        sc0 = *gl(reinterpret_cast<const float4 *>(a.scale + s_off));
        sc1 = *gl(reinterpret_cast<const float4 *>(a.scale + s_off + 4u));
        if (s == 0) {
            lb_norm = lb_push;
        } else {
            const float4 *ls_n = reinterpret_cast<const float4 *>(a.local_branch_f32 + (size_t)p * DIMS);
            lb_norm = q4_m16_pack_f32x8_f16(*gl(ls_n + tid * 2), *gl(ls_n + tid * 2 + 1));
        }
    }

    const int col0 = p * 16;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_g0 = k_wave >> 7;
    const int wm_m = lane & 15;
    const int wm_mr = (wm_m < R) ? wm_m : 0;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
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

    /* 1) Reduce peer FP16 + local FP16, inject into h_in, RMSNorm -> L2-hot x_out (per-stream barrier). */
    if (do_norm) {
        const u32x4 pb_f16 = reinterpret_cast<const u32x4 *>(a.local_recv_base + off + (size_t)p * DIMS)[tid];
        float v[8], lv[8], pv[8];
        hc_fuse_unpack8<2>(h_raw, v);
        q4_m16_unpack_f16x8(lb_norm, lv);
        q4_m16_unpack_f16x8(pb_f16, pv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float br = round_k<2>((a.rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));
            v[j] = round_k<2>(v[j] + round_k<2>(br * inj_v));
        }
        *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(a.h_out) + h_off) = hc_fuse_pack8<2>(v);
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sq += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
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
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                a.dev_block_done + 11u + (uint32_t)s, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if ((int)prev == R - 1) {
                __scoped_atomic_store_n(a.dev_block_done + 11u + (uint32_t)s, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a.dev_epoch + 44u + (uint32_t)s, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(a.dev_epoch + 44u + (uint32_t)s, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    /* 2) Uniform Packed W_down WMMA across all 64 WGs (inj_out deferred to post-Phase-3 epilogue!). */
    const int x_r0 = lane >> 3;
    const int x_u = lane & 7;
    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{};
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            for (int r = x_r0; r < R; r += 4) {
                const u32x4 xv = *gl(reinterpret_cast<const u32x4 *>(
                    static_cast<const uint16_t *>(a.x_out) + (long long)r * K + koff + x_u * 8));
                *reinterpret_cast<u32x4 *>(&sm.xs[wave][hc_swiz64(r, x_u)]) = xv;
            }
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
            }
            __builtin_amdgcn_wave_barrier();
            const uint2 wb[4] = {
                make_uint2(cur0[0], cur0[1]), make_uint2(cur0[2], cur0[3]),
                make_uint2(cur1[0], cur1[1]), make_uint2(cur1[2], cur1[3]),
            };
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int u = 2 * kk + wm_h;
                const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(&sm.xs[wave][hc_swiz64(wm_mr, u)]);
                d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, hc_i8x8_to_bf16x8(wb[kk]), d_blk);
            }
            __builtin_amdgcn_wave_barrier();
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(d_blk[e], wsc, acc[e]);
    }

    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) sm.red[wave][r][wm_c] = acc[e];
    }
    __syncthreads();

    unsigned int *flags = static_cast<unsigned int *>(a.work);
    float *part = reinterpret_cast<float *>(static_cast<uint8_t *>(a.work) + 512);
    float *dst_p = part + (long long)(p * 4 + s) * 256;
    const int rr = tid >> 4;
    const int cc = tid & 15;
    if (rr < R) {
        const float w01 = sm.red[0][rr][cc] + sm.red[1][rr][cc];
        const float w23 = sm.red[2][rr][cc] + sm.red[3][rr][cc];
        const float w45 = sm.red[4][rr][cc] + sm.red[5][rr][cc];
        const float w67 = sm.red[6][rr][cc] + sm.red[7][rr][cc];
        dst_p[rr * 16 + cc] = (w01 + w23) + (w45 + w67);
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
        if (rr < R) {
            const float *base_p = part + (long long)p * 4 * 256;
            const int idx = rr * 16 + cc;
            const float sum = (base_p[0 * 256 + idx] + base_p[1 * 256 + idx])
                            + (base_p[2 * 256 + idx] + base_p[3 * 256 + idx]);
            const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
            static_cast<uint16_t *>(a.act)[(long long)rr * LOW + col0 + cc] = float_to_bf16(silu(v_out));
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

    /* Prefetch first TWO W_up bursts while waiting for Barrier 3! */
    const int bx = wg_id;
    const int q = bx >> 5;
    const int d_pair = bx & 31;
    const int d0 = bx * 32;
    const int su = wave >> 1;
    const int kbu = wave & 1;
    const int p0 = kbu * 8;
    const long long uoff0 = (((long long)q * 16 + p0 + 0) * 65536) + ((long long)su * 32 + d_pair) * 512;
    const long long uoff1 = (((long long)q * 16 + p0 + 1) * 65536) + ((long long)su * 32 + d_pair) * 512;
    u32x4 u_pf0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + uoff0) + lane));
    u32x4 u_pf1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + uoff1) + lane));
    const float sc_a = a.up_sc[((long long)su * DIMS + d0 + wm_c) * N_KB_UP + kbu];
    const float sc_b = a.up_sc[((long long)su * DIMS + d0 + 16 + wm_c) * N_KB_UP + kbu];

    if (tid == 0) {
        while (__scoped_atomic_load_n(a.dev_epoch + 43u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    /* 3) 2-deep Pipelined Packed W_up + Sigmoid Mix (all 64 WGs, act + x_out 100% L2-hot!). */
    const int a_r0 = tid >> 5;
    const int a_u = tid & 31;
    for (int r = a_r0; r < R; r += 8) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
            static_cast<const uint16_t *>(a.act) + (long long)r * LOW + a_u * 8));
        *reinterpret_cast<u32x4 *>(&sm.act_s[r][a_u * 8]) = v;
    }
    __syncthreads();

    hc_f32x8 da = hc_f32x8{};
    hc_f32x8 db = hc_f32x8{};
#pragma unroll 2
    for (int pp = 0; pp < 8; ++pp) {
        const int pu = p0 + pp;
        const u32x4 u = u_pf0;
        u_pf0 = u_pf1;
        if (pp + 2 < 8) {
            const long long uoffn = (((long long)q * 16 + pu + 2) * 65536) + ((long long)su * 32 + d_pair) * 512;
            u_pf1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(a.up_q + uoffn) + lane));
        }
        const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(&sm.act_s[wm_mr][pu * 16 + 8 * wm_h]);
        da = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u[0], u[1])), da);
        db = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u[2], u[3])), db);
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) {
            sm.g[su][kbu][r][wm_c] = da[e] * sc_a;
            sm.g[su][kbu][r][16 + wm_c] = db[e] * sc_b;
        }
    }
    __syncthreads();

    const int d = tid & 31;
    for (int r = tid >> 5; r < R; r += 8) {
        const uint16_t *xr = static_cast<const uint16_t *>(a.x_out) + (long long)r * K + d0 + d;
        const float g0 = sm.g[0][0][r][d] + sm.g[0][1][r][d];
        const float g1 = sm.g[1][0][r][d] + sm.g[1][1][r][d];
        const float g2 = sm.g[2][0][r][d] + sm.g[2][1][r][d];
        const float g3 = sm.g[3][0][r][d] + sm.g[3][1][r][d];
        static_cast<uint16_t *>(a.mixed)[(long long)r * DIMS + d0 + d] =
            hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
    }
    q4_hc_epilogue_inj_out(a.x_out, a.dn_q, a.dn_sc, a.inj_out, sm.sq, wg_id, tid, wave, lane, R, a.n_down);
#else
    (void)a;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

void q4_tp2_hc_ar_norm_gates_mix_m16(
    const void *h_in, const float *local_branch_f32, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
) {
    Q4Tp2HcArM16Args a{};
    a.h_in = h_in; a.local_branch_f32 = local_branch_f32; a.inj_in = inj_in;
    a.h_out = h_out; a.x_out = x_out; a.scale = scale;
    a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = act; a.inj_out = inj_out; a.mixed = mixed; a.work = hc_work;
    a.peer_recv_base = peer_recv_base; a.local_recv_base = local_recv_base;
    a.peer_flag = peer_flag; a.local_flag = local_flag;
    a.dev_epoch = dev_epoch; a.dev_block_done = dev_block_done;
    a.slot_u16 = slot_u16; a.eps = eps; a.rank = rank;
    a.rows = (int)rows; a.n_down = (int)w->n_down;
    q4_tp2_hc_ar_norm_gates_mix_m16_k<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(a);
}
