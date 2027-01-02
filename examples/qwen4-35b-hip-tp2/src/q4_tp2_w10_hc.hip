/*
 * q4_tp2_w10_hc.hip — TP=2 Wave 10 GFX12 WMMA INT8 Hyper-Connection kernels:
 *   - M=1: 1-launch fused BF16 P2P AllReduce + WMMA HC using single-WG uncached poll + L2 broadcast
 *   - Prefill SP: full-CU BM=32, BN=64 zero-atomic HC gates (64 WGs at rows=512, 128 WGs at rows=1024)
 */
#include "../../qwen4-35b-hip/src/w10/q4_w10_hc.hip"

namespace {

struct Q4Tp2HcArM1Args {
    tf_exl3::HcNormGatesMixArgs base;
    const float    *local_branch_f32;
    uint16_t       *peer_recv_base;
    const uint16_t *local_recv_base;
    uint32_t       *peer_flag;
    uint32_t       *local_flag;
    uint32_t       *dev_epoch;
    uint32_t        rank;
    size_t          slot_u16;
};

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ tf_exl3::u32x4 q4_hc_pack_f32x8_f16(float4 a, float4 b) {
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
__device__ __forceinline__ void q4_hc_unpack_f16x8(tf_exl3::u32x4 u, float (&v)[8]) {
    const uint32_t w0 = u[0], w1 = u[1], w2 = u[2], w3 = u[3];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w3));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}
#endif

__global__ void __launch_bounds__(1024)
q4_tp2_hc_ar_norm_gates_mix_m1_k(const Q4Tp2HcArM1Args tp) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    constexpr int DIMS_Q = DIMS / 2;
    constexpr int ROWS_Q = DIMS_Q * STREAMS;
    constexpr int STRIDE_P = ROWS_Q + 32;
    constexpr int STRIDE_P4 = STRIDE_P / 4;

    const HcNormGatesMixArgs &a = tp.base;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int p = blockIdx.x;
    const int q = blockIdx.y;
    const int col0 = p * 16;
    const int d_base = q * DIMS_Q;
    const bool write_hx = (p == 0 && q == 0);

    unsigned int *flags = static_cast<unsigned int *>(a.work);
    float *up_part = reinterpret_cast<float *>(static_cast<uint8_t *>(a.work) + 512);

    __shared__ __attribute__((aligned(16))) uint16_t sm_x[STREAMS][DIMS];
    __shared__ int sm_rank;
    __shared__ uint32_t sm_ep;
    __shared__ union {
        float sq[STREAMS][8];
        __attribute__((aligned(16))) float red[16][36];
        struct {
            __attribute__((aligned(16))) int8_t buf[32][256];
            float red[32];
        } inj;
        __attribute__((aligned(16))) float g[STREAMS][DIMS_Q];
    } sm_u;

    /* 0) Advance per-WG epoch (1..32) and IMMEDIATELY push local_branch_f32 -> peer_recv on WG (0,0)! */
    const uint32_t ep_idx = 1u + (uint32_t)q * 16u + (uint32_t)p;
    if (tid == 0) {
        sm_ep = tp.dev_epoch[ep_idx] + 1u;
        tp.dev_epoch[ep_idx] = sm_ep;
    }

    const int s = tid >> 8;
    const int dt = tid & 255;
    const int dn = dt * 8;
    const int nw = dt >> 5;
    const int nlane = dt & 31;
    const long long base = (long long)s * DIMS + dn;

    const float4 *l_src = reinterpret_cast<const float4 *>(tp.local_branch_f32);
    const u32x4 lb_f16 = q4_hc_pack_f32x8_f16(*gl(l_src + dt * 2), *gl(l_src + dt * 2 + 1));
    __syncthreads();
    const uint32_t ep = sm_ep;
    const size_t off = (size_t)(ep & 1u) * tp.slot_u16 + (tp.slot_u16 - 524288u);

    if (write_hx) {
        if (tid < 256) reinterpret_cast<u32x4 *>(tp.peer_recv_base + off)[tid] = lb_f16;
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(tp.peer_flag + 16u, ep, __ATOMIC_RELEASE);
        }
    }

    /* Overlap ALL HBM prefetches (h_in, scale, wsc, first two 512B W_down bursts) with PCIe RTT! */
    const u32x4 h_raw = *gl(reinterpret_cast<const u32x4 *>(static_cast<const uint16_t *>(a.h_in) + base));
    const float inj = bf16_to_float(static_cast<const uint16_t *>(a.inj_in)[s]);
    const float4 sc0 = *gl(reinterpret_cast<const float4 *>(a.scale + base));
    const float4 sc1 = *gl(reinterpret_cast<const float4 *>(a.scale + base + 4));

    const int s_w = wave >> 3;
    const int w_in = wave & 7;
    const int k_wave = s_w * DIMS + w_in * 256;
    const int kb_g0 = k_wave >> 7;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4 *dn_wave = reinterpret_cast<const u32x4 *>(a.dn_q + ((long long)p * K * 16) + (long long)wave * 4096);
    const u32x4 *up_wave = reinterpret_cast<const u32x4 *>(
        a.up_q + (((long long)q * 16 + p) * 65536) + (long long)wave * 2048);
    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_g0 + 1];
    u32x4 pw0 = *gl(dn_wave + 0 * 32 + lane);
    u32x4 pw1 = *gl(dn_wave + 1 * 32 + lane);

    /* ONLY WG (0,0) polls uncached local_flag[16], then broadcasts via L2-cached dev_epoch[33]! */
    if (tid == 0) {
        if (write_hx) {
            while (__atomic_load_n(tp.local_flag + 16u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            __scoped_atomic_store_n(tp.dev_epoch + 33u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(tp.dev_epoch + 33u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ep)
                __builtin_amdgcn_s_sleep(2);
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();

    /* 1) Reduce peer FP16 + local FP16, inject into h_in, RMSNorm all 4 streams in parallel. */
    {
        const u32x4 pb_f16 = reinterpret_cast<const u32x4 *>(tp.local_recv_base + off)[dt];
        float v[8], lv[8], pv[8];
        hc_fuse_unpack8<2>(h_raw, v);
        q4_hc_unpack_f16x8(lb_f16, lv);
        q4_hc_unpack_f16x8(pb_f16, pv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float br = round_k<2>((tp.rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));
            v[j] = round_k<2>(v[j] + round_k<2>(br * inj));
        }
        if (write_hx && a.h_out != nullptr) {
            *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(a.h_out) + base) = hc_fuse_pack8<2>(v);
        }
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sq += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
        if (nlane == 0) sm_u.sq[s][nw] = sq;
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sm_u.sq[s][w];
        const float rinv = rsqrtf(total / static_cast<float>(DIMS) + a.eps);
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = round_k<2>((v[j] * rinv) * sc[j]);
        const u32x4 po = hc_fuse_pack8<2>(xf);
        *reinterpret_cast<u32x4 *>(&sm_x[s][dn]) = po;
        if (write_hx) *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(a.x_out) + base) = po;
    }
    __syncthreads();

    /* 2) Packed W_down WMMA */
    u32x4 u0 = u32x4{}, u1 = u32x4{};
    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = *gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane);
                pw1 = *gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane);
            } else {
                u0 = *gl(up_wave + 0 * 32 + lane);
                u1 = *gl(up_wave + 1 * 32 + lane);
            }
            const int k_in_s = w_in * 256 + c64 * 64;
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8 *>(&sm_x[s_w][k_in_s + 0 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur0[0], cur0[1])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8 *>(&sm_x[s_w][k_in_s + 16 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur0[2], cur0[3])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8 *>(&sm_x[s_w][k_in_s + 32 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur1[0], cur1[1])), d_blk);
            d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                *reinterpret_cast<const hc_bf16x8 *>(&sm_x[s_w][k_in_s + 48 + 8 * wm_h]),
                hc_i8x8_to_bf16x8(make_uint2(cur1[2], cur1[3])), d_blk);
        }
        acc[0] = fmaf(d_blk[0], (kb == 0) ? wsc0 : wsc1, acc[0]);
    }

    if (wm_h == 0) sm_u.red[wm_c][wave] = acc[0];
    __syncthreads();

    uint16_t b_mine = 0;
    if (wm_h == 0) {
        const float4 *rc = reinterpret_cast<const float4 *>(&sm_u.red[wm_c][0]);
        float st[4];
#pragma unroll
        for (int si = 0; si < 4; ++si) {
            const float4 v0 = rc[si * 2 + 0];
            const float4 v1 = rc[si * 2 + 1];
            st[si] = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
        }
        const float sum = (st[0] + st[1]) + (st[2] + st[3]);
        const float v = round_k<2>(round_k<2>(sum) * 0.25f);
        b_mine = float_to_bf16(silu(v));
        if (wave == 0 && q == 0 && a.act != nullptr) static_cast<uint16_t *>(a.act)[col0 + wm_c] = b_mine;
    }
    uint16_t xa_u16[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xa_u16[j] = static_cast<uint16_t>(__shfl(static_cast<int>(b_mine), 8 * wm_h + j, 32));
    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(xa_u16);

    /* 3) Packed W_up WMMA */
    const u32x4 u2 = *gl(up_wave + 2 * 32 + lane);
    const u32x4 u3 = *gl(up_wave + 3 * 32 + lane);
    const int d_up0 = w_in * 128;
    float *dst_p = up_part + ((long long)q * 16 + p) * STRIDE_P + s_w * DIMS_Q;
    const u32x4 u_raw[4] = { u0, u1, u2, u3 };
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const hc_f32x8 da = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u_raw[t][0], u_raw[t][1])), hc_f32x8{});
        const hc_f32x8 db = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u_raw[t][2], u_raw[t][3])), hc_f32x8{});
        const float db_hi = __shfl(db[0], wm_c, 32);
        dst_p[d_up0 + t * 32 + lane] = (wm_h == 0) ? da[0] : db_hi;
    }

    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + q, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm_rank = static_cast<int>(prev);
        if (prev == 15u) __scoped_atomic_store_n(flags + q, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    const int rank = sm_rank;
    if (rank < 2) {
        const int inj_idx = q * 2 + rank;
        if ((LOW + inj_idx) < a.n_down && a.inj_out != nullptr) {
            if (lane < 16) {
                const u32x4 vi =
                    *gl(reinterpret_cast<const u32x4 *>(a.dn_q + (long long)(LOW + inj_idx) * K + k_wave + lane * 16));
                *reinterpret_cast<u32x4 *>(&sm_u.inj.buf[wave][lane * 16]) = vi;
            }
            __builtin_amdgcn_wave_barrier();
            const float isc0 = a.dn_sc[(long long)(LOW + inj_idx) * N_KB + kb_g0];
            const float isc1 = a.dn_sc[(long long)(LOW + inj_idx) * N_KB + kb_g0 + 1];
            float acc_inj = 0.f;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                hc_f32x8 d_inj = hc_f32x8{};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int koff = kb * 128 + kk * 16 + 8 * wm_h;
                    const hc_bf16x8 xa_i = *reinterpret_cast<const hc_bf16x8 *>(&sm_x[s_w][w_in * 256 + koff]);
                    const uint2 wi_raw =
                        (wm_c == 0) ? *reinterpret_cast<const uint2 *>(&sm_u.inj.buf[wave][koff]) : make_uint2(0u, 0u);
                    d_inj = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa_i, hc_i8x8_to_bf16x8(wi_raw), d_inj);
                }
                acc_inj = fmaf(d_inj[0], (kb == 0) ? isc0 : isc1, acc_inj);
            }
            if (lane == 0) sm_u.inj.red[wave] = acc_inj;
            __syncthreads();
            if (tid == 0) {
                float st[4];
#pragma unroll
                for (int si = 0; si < 4; ++si) {
                    const float w01 = sm_u.inj.red[si * 8 + 0] + sm_u.inj.red[si * 8 + 1];
                    const float w23 = sm_u.inj.red[si * 8 + 2] + sm_u.inj.red[si * 8 + 3];
                    const float w45 = sm_u.inj.red[si * 8 + 4] + sm_u.inj.red[si * 8 + 5];
                    const float w67 = sm_u.inj.red[si * 8 + 6] + sm_u.inj.red[si * 8 + 7];
                    st[si] = (w01 + w23) + (w45 + w67);
                }
                const float sum = (st[0] + st[1]) + (st[2] + st[3]);
                const float v = round_k<2>(round_k<2>(sum) * 0.25f);
                static_cast<uint16_t *>(a.inj_out)[inj_idx] = float_to_bf16(2.f * round_k<2>(sigmoid(v)));
            }
        }
        return;
    }

    if (rank != 15) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    /* 4) Last arriver (rank==15): single-round-trip 16-way load + vectorized up_sc + exact mix. */
    const int s_out = tid >> 8;
    const int dl4 = tid & 255;
    const long long rbase = (long long)s_out * DIMS + d_base + dl4 * 4;
    const float4 sc01 = *gl(reinterpret_cast<const float4 *>(a.up_sc + rbase * 2));
    const float4 sc23 = *gl(reinterpret_cast<const float4 *>(a.up_sc + rbase * 2 + 4));
    const float4 *base_q4 = reinterpret_cast<const float4 *>(up_part + (long long)q * 16 * STRIDE_P);
    float4 vals[16];
#pragma unroll
    for (int pp = 0; pp < 16; ++pp) vals[pp] = *gl(base_q4 + (long long)pp * STRIDE_P4 + tid);

    float4 lo = vals[0];
    float4 hi = vals[8];
#pragma unroll
    for (int pp = 1; pp < 8; ++pp) {
        lo = hc_fuse_add4(lo, vals[pp]);
        hi = hc_fuse_add4(hi, vals[pp + 8]);
    }
    const float4 g4 = make_float4(lo.x * sc01.x + hi.x * sc01.y, lo.y * sc01.z + hi.y * sc01.w,
                                  lo.z * sc23.x + hi.z * sc23.y, lo.w * sc23.z + hi.w * sc23.w);
    *reinterpret_cast<float4 *>(&sm_u.g[s_out][dl4 * 4]) = g4;
    __syncthreads();

    static_cast<uint16_t *>(a.mixed)[d_base + tid] = hc_fuse_mix_one<2>(
        sm_u.g[0][tid], sm_u.g[1][tid], sm_u.g[2][tid], sm_u.g[3][tid],
        sm_x[0][d_base + tid], sm_x[1][d_base + tid], sm_x[2][d_base + tid], sm_x[3][d_base + tid]);
#else
    (void)tp;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

void q4_tp2_hc_ar_norm_gates_mix_m1(
    const void *h_in, const float *local_branch_f32, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t rank, size_t slot_u16, hipStream_t stream
) {
    Q4Tp2HcArM1Args tp{};
    tp.base.h_in = h_in; tp.base.branch = nullptr; tp.base.inj_in = inj_in;
    tp.base.h_out = h_out; tp.base.x_out = x_out; tp.base.scale = scale;
    tp.base.dn_q = w->dn_q; tp.base.dn_sc = w->dn_sc;
    tp.base.up_q = w->up_q; tp.base.up_sc = w->up_sc;
    tp.base.act = act; tp.base.inj_out = inj_out; tp.base.mixed = mixed;
    tp.base.work = hc_work; tp.base.eps = eps; tp.base.n_down = (int)w->n_down;
    tp.local_branch_f32 = local_branch_f32;
    tp.peer_recv_base = peer_recv_base; tp.local_recv_base = local_recv_base;
    tp.peer_flag = peer_flag; tp.local_flag = local_flag; tp.dev_epoch = dev_epoch;
    tp.rank = rank; tp.slot_u16 = slot_u16;
    q4_tp2_hc_ar_norm_gates_mix_m1_k<<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(tp);
}
