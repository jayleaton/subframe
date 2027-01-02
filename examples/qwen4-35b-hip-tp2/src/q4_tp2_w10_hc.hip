/*
 * q4_tp2_w10_hc.hip — Lossless TP=2 Wave 10 GFX12 FP16 WMMA Hyper-Connection kernels:
 *   - M=1 AR-fused: 1-launch exact-FP32 P2P AllReduce + FP16 WMMA HC (single-WG uncached poll + L2 broadcast)
 *   - M=1 non-AR: lossless FP16 WMMA q4_w10_hc_norm_gates_mix_m1 (replaces TP=1 INT8 symbol)
 *   - General M>=1 non-AR: lossless FP16 WMMA q4_w10_hc_gates_mix_wmma (replaces TP=1 INT8 symbol)
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_tp2_hc_util.hpp"

extern void q4_tp2_hc_gates_mix_ag_prefill(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out,
    uint16_t *local_mixed, uint16_t *peer_mixed,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rows, hipStream_t stream);

namespace {

struct Q4Tp2HcM1F16Args {
    const void     *h_in;
    const void     *branch_bf16;      /* non-AR optional BF16 branch */
    const void     *inj_in;
    void           *h_out;
    void           *x_out;
    const float    *scale;
    const uint16_t *dn_f16;
    const uint16_t *up_f16;
    void           *act;
    void           *inj_out;
    void           *mixed;
    void           *work;
    float           eps;
    int             n_down;
    /* AR-fused exact FP32 P2P fields */
    const float    *local_branch_f32;
    float          *peer_recv_f32;
    const float    *local_recv_f32;
    uint32_t       *peer_flag;
    uint32_t       *local_flag;
    uint32_t       *dev_epoch;
    uint32_t        rank;
    size_t          slot_f32;
};

template <bool DO_AR>
__global__ void __launch_bounds__(1024)
q4_tp2_hc_m1_f16_k(const Q4Tp2HcM1F16Args tp) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    using namespace q4_tp2_hc;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    constexpr int K = DIMS * STREAMS;
    constexpr int DIMS_Q = DIMS / 2;
    constexpr int ROWS_Q = DIMS_Q * STREAMS;
    constexpr int STRIDE_P = ROWS_Q + 32;
    constexpr int STRIDE_P4 = STRIDE_P / 4;

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int p = blockIdx.x;
    const int q = blockIdx.y;
    const int col0 = p * 16;
    const int d_base = q * DIMS_Q;
    const bool write_hx = (p == 0 && q == 0);

    unsigned int *flags = static_cast<unsigned int *>(tp.work);
    float *up_part = reinterpret_cast<float *>(static_cast<uint8_t *>(tp.work) + 512);

    __shared__ __attribute__((aligned(16))) uint16_t sm_x[STREAMS][DIMS];
    __shared__ __attribute__((aligned(16))) _Float16 sm_xh[STREAMS][DIMS];
    __shared__ int sm_rank;
    __shared__ uint32_t sm_ep;
    __shared__ union {
        float sq[STREAMS][8];
        __attribute__((aligned(16))) float red[16][36];
        float inj_red[32];
        __attribute__((aligned(16))) float g[STREAMS][DIMS_Q];
    } sm_u;

    const int s = tid >> 8;
    const int dt = tid & 255;
    const int dn = dt * 8;
    const int nw = dt >> 5;
    const int nlane = dt & 31;
    const long long base = (long long)s * DIMS + dn;

    float4 la{}, lb{};
    uint32_t ep = 0u;
    size_t off_f32 = 0u;
    if constexpr (DO_AR) {
        const uint32_t ep_idx = 1u + (uint32_t)q * 16u + (uint32_t)p;
        if (tid == 0) {
            sm_ep = tp.dev_epoch[ep_idx] + 1u;
            tp.dev_epoch[ep_idx] = sm_ep;
        }
        const float4 *l_src = reinterpret_cast<const float4 *>(tp.local_branch_f32);
        la = *gl(l_src + dt * 2);
        lb = *gl(l_src + dt * 2 + 1);
        __syncthreads();
        ep = sm_ep;
        off_f32 = (size_t)(ep & 1u) * tp.slot_f32 + (tp.slot_f32 - 131072u);
        if (write_hx) {
            if (tid < 256) {
                float4 *p_dst = reinterpret_cast<float4 *>(tp.peer_recv_f32 + off_f32);
                p_dst[tid * 2] = la;
                p_dst[tid * 2 + 1] = lb;
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                __atomic_store_n(tp.peer_flag + 16u, ep, __ATOMIC_RELEASE);
            }
        }
    }

    /* Overlap HBM prefetches (h_in, scale, first 2 W_down FP16 tiles) with PCIe RTT! */
    const u32x4 h_raw = *gl(reinterpret_cast<const u32x4 *>(static_cast<const uint16_t *>(tp.h_in) + base));
    const bool do_inj_in = DO_AR || (tp.branch_bf16 != nullptr && tp.inj_in != nullptr);
    const float inj = do_inj_in ? bf16_to_float(static_cast<const uint16_t *>(tp.inj_in)[s]) : 0.0f;
    const float4 sc0 = *gl(reinterpret_cast<const float4 *>(tp.scale + base));
    const float4 sc1 = *gl(reinterpret_cast<const float4 *>(tp.scale + base + 4));

    const int s_w = wave >> 3;
    const int w_in = wave & 7;
    const int k_wave = s_w * DIMS + w_in * 256;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4 *dn_wave = reinterpret_cast<const u32x4 *>(tp.dn_f16)
                         + ((size_t)p * 512u + (size_t)wave * 16u) * 32u;
    const u32x4 *up_wave = reinterpret_cast<const u32x4 *>(tp.up_f16)
                         + ((size_t)(q * 16 + p) * 128u + (size_t)(s_w * 32 + w_in * 4)) * 64u;
    u32x4 pw0 = *gl(dn_wave + 0 * 32 + lane);
    u32x4 pw1 = *gl(dn_wave + 1 * 32 + lane);

    if constexpr (DO_AR) {
        if (tid == 0) {
            if (write_hx) {
                while (__atomic_load_n(tp.local_flag + 16u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                __scoped_atomic_store_n(tp.dev_epoch + 33u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(tp.dev_epoch + 33u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ep)
                    __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }

    /* 1) Optional exact FP32 AR / BF16 inject + RMSNorm all 4 streams into sm_x (BF16) & sm_xh (FP16). */
    {
        float v[8];
        hc_fuse_unpack8<2>(h_raw, v);
        if constexpr (DO_AR) {
            typedef float f32x4_nt __attribute__((ext_vector_type(4)));
            const f32x4_nt *p_rcv = reinterpret_cast<const f32x4_nt *>(tp.local_recv_f32 + off_f32);
            const f32x4_nt pa = __builtin_nontemporal_load(p_rcv + dt * 2);
            const f32x4_nt pb = __builtin_nontemporal_load(p_rcv + dt * 2 + 1);
            const float lv[8] = { la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w };
            const float pv[8] = { pa[0], pa[1], pa[2], pa[3], pb[0], pb[1], pb[2], pb[3] };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float br = (tp.rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]);
                v[j] = fmaf(br, inj, v[j]);
            }
        } else if (tp.branch_bf16 != nullptr && tp.inj_in != nullptr) {
            const u32x4 b_raw = *gl(reinterpret_cast<const u32x4 *>(static_cast<const uint16_t *>(tp.branch_bf16) + dn));
            float br[8];
            hc_fuse_unpack8<2>(b_raw, br);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = fmaf(br[j], inj, v[j]);
        }
        if (write_hx && tp.h_out != nullptr && do_inj_in) {
            *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(tp.h_out) + base) = hc_fuse_pack8<2>(v);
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
        const float rinv = rsqrtf(total / static_cast<float>(DIMS) + tp.eps);
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = (v[j] * rinv) * sc[j];
        const u32x4 po = hc_fuse_pack8<2>(xf);
        *reinterpret_cast<u32x4 *>(&sm_x[s][dn]) = po;
        *reinterpret_cast<u32x4 *>(&sm_xh[s][dn]) = hc_f32x8_to_f16_u4(xf);
        if (write_hx && tp.x_out != nullptr)
            *reinterpret_cast<u32x4 *>(static_cast<uint16_t *>(tp.x_out) + base) = po;
    }
    __syncthreads();

    /* 2) Packed FP16 W_down WMMA (16 k16 tiles per wave, zero dequant, zero scales). */
    u32x4 ua0 = u32x4{}, ub0 = u32x4{};
    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 16; kk += 2) {
        const u32x4 cur0 = pw0, cur1 = pw1;
        if (kk + 2 < 16) {
            pw0 = *gl(dn_wave + (kk + 2) * 32 + lane);
            pw1 = *gl(dn_wave + (kk + 3) * 32 + lane);
        } else {
            ua0 = *gl(up_wave + 0 * 64 + 0 * 32 + lane);
            ub0 = *gl(up_wave + 0 * 64 + 1 * 32 + lane);
        }
        const int k_in_s = w_in * 256 + kk * 16;
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            *reinterpret_cast<const hc_f16x8 *>(&sm_xh[s_w][k_in_s + 0 + 8 * wm_h]),
            __builtin_bit_cast(hc_f16x8, cur0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            *reinterpret_cast<const hc_f16x8 *>(&sm_xh[s_w][k_in_s + 16 + 8 * wm_h]),
            __builtin_bit_cast(hc_f16x8, cur1), acc);
    }

    if (wm_h == 0) sm_u.red[wm_c][wave] = acc[0];
    __syncthreads();

    uint16_t h_mine = 0;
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
        const float v = sum * 0.25f;
        const float sv = silu(v);
        const uint16_t b_mine = float_to_bf16(sv);
        if (wave == 0 && q == 0 && tp.act != nullptr) static_cast<uint16_t *>(tp.act)[col0 + wm_c] = b_mine;
        h_mine = __builtin_bit_cast(uint16_t, __float2half_rn(sv));
    }
    uint16_t xa_u16[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xa_u16[j] = static_cast<uint16_t>(__shfl(static_cast<int>(h_mine), 8 * wm_h + j, 32));
    const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8 *>(xa_u16);

    /* 3) Packed FP16 W_up WMMA (4 dp pairs per wave). */
    const int d_up0 = w_in * 128;
    float *dst_p = up_part + ((long long)q * 16 + p) * STRIDE_P + s_w * DIMS_Q;
    u32x4 ca = ua0, cb = ub0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, ca);
        const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, cb);
        if (t + 1 < 4) {
            ca = *gl(up_wave + (t + 1) * 64 + 0 * 32 + lane);
            cb = *gl(up_wave + (t + 1) * 64 + 1 * 32 + lane);
        }
        const hc_f32x8 da = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wa, hc_f32x8{});
        const hc_f32x8 db = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb, hc_f32x8{});
        const float db_hi = __shfl(db[0], wm_c, 32);
        dst_p[d_up0 + t * 32 + lane] = (wm_h == 0) ? da[0] : db_hi;
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(flags + q, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm_rank = static_cast<int>(prev);
        if (prev == 15u) __scoped_atomic_store_n(flags + q, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    const int rank = sm_rank;
    if (rank < 2) {
        const int inj_idx = q * 2 + rank;
        if ((LOW + inj_idx) < tp.n_down && tp.inj_out != nullptr) {
            const u32x4 wi = *gl(reinterpret_cast<const u32x4 *>(
                tp.dn_f16 + (size_t)(LOW + inj_idx) * K + (size_t)k_wave + (size_t)lane * 8u));
            const u32x4 xi = *reinterpret_cast<const u32x4 *>(&sm_xh[s_w][w_in * 256 + lane * 8]);
            float acc_inj = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wj = wi[j], xj = xi[j];
                const float2 wf = __half22float2(*reinterpret_cast<const __half2 *>(&wj));
                const float2 xf = __half22float2(*reinterpret_cast<const __half2 *>(&xj));
                acc_inj = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc_inj));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc_inj += __shfl_xor(acc_inj, o, 32);
            if (lane == 0) sm_u.inj_red[wave] = acc_inj;
            __syncthreads();
            if (tid == 0) {
                float st[4];
#pragma unroll
                for (int si = 0; si < 4; ++si) {
                    const float w01 = sm_u.inj_red[si * 8 + 0] + sm_u.inj_red[si * 8 + 1];
                    const float w23 = sm_u.inj_red[si * 8 + 2] + sm_u.inj_red[si * 8 + 3];
                    const float w45 = sm_u.inj_red[si * 8 + 4] + sm_u.inj_red[si * 8 + 5];
                    const float w67 = sm_u.inj_red[si * 8 + 6] + sm_u.inj_red[si * 8 + 7];
                    st[si] = (w01 + w23) + (w45 + w67);
                }
                const float sum = (st[0] + st[1]) + (st[2] + st[3]);
                const float v = sum * 0.25f;
                static_cast<uint16_t *>(tp.inj_out)[inj_idx] = float_to_bf16(2.f * sigmoid(v));
            }
        }
        return;
    }

    if (rank != 15) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    /* 4) Last arriver (rank==15): exact 16-way FP32 sum + exact mix. */
    const int s_out = tid >> 8;
    const int dl4 = tid & 255;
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
    *reinterpret_cast<float4 *>(&sm_u.g[s_out][dl4 * 4]) = hc_fuse_add4(lo, hi);
    __syncthreads();

    static_cast<uint16_t *>(tp.mixed)[d_base + tid] = hc_fuse_mix_one<2>(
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
    Q4Tp2HcM1F16Args tp{};
    tp.h_in = h_in; tp.inj_in = inj_in; tp.h_out = h_out; tp.x_out = x_out; tp.scale = scale;
    tp.dn_f16 = reinterpret_cast<const uint16_t *>(w->dn_q);
    tp.up_f16 = reinterpret_cast<const uint16_t *>(w->up_q);
    tp.act = act; tp.inj_out = inj_out; tp.mixed = mixed;
    tp.work = hc_work; tp.eps = eps; tp.n_down = (int)w->n_down;
    tp.local_branch_f32 = local_branch_f32;
    tp.peer_recv_f32 = reinterpret_cast<float *>(peer_recv_base);
    tp.local_recv_f32 = reinterpret_cast<const float *>(local_recv_base);
    tp.peer_flag = peer_flag; tp.local_flag = local_flag; tp.dev_epoch = dev_epoch;
    tp.rank = rank; tp.slot_f32 = slot_u16 >> 1u;
    q4_tp2_hc_m1_f16_k<true><<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(tp);
}

void q4_w10_hc_norm_gates_mix_m1(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps, hipStream_t stream
) {
    Q4Tp2HcM1F16Args tp{};
    tp.h_in = h_in; tp.branch_bf16 = branch; tp.inj_in = inj_in;
    tp.h_out = h_out; tp.x_out = x_out; tp.scale = scale;
    tp.dn_f16 = reinterpret_cast<const uint16_t *>(w->dn_q);
    tp.up_f16 = reinterpret_cast<const uint16_t *>(w->up_q);
    tp.act = act; tp.inj_out = inj_out; tp.mixed = mixed;
    tp.work = hc_work; tp.eps = eps; tp.n_down = (int)w->n_down;
    q4_tp2_hc_m1_f16_k<false><<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(tp);
}

void q4_w10_hc_gates_mix_wmma(
    const void *x, const Q4W10HcWeights *w, void *act, void *inj_out,
    void *mixed, void *hc_work, uint32_t rows, hipStream_t stream
) {
    (void)hc_work;
    q4_tp2_hc_gates_mix_ag_prefill(
        x, w, act, inj_out, static_cast<uint16_t *>(mixed), nullptr,
        nullptr, nullptr, nullptr, nullptr, rows, stream);
}
