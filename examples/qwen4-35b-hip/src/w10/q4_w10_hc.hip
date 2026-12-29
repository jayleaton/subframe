/*
 * q4_w10_hc.hip — Wave 10 GFX12 BF16 WMMA INT8 Hyper-Connection kernels:
 *   - M=1: 1-launch fused norm+gates+mix (`tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b`)
 *   - M=2..63: split-K WMMA (`tf_exl3_hc_gates_i8_wmma_b` + `tf_exl3_hc_mix_i8_wmma_b`)
 *   - M>=64: zero-atomic BM=64, BN=128 double-buffered prefill WMMA reading packed `dn_q`/`up_q` directly
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/plain_hc_norm_i8.hpp"

namespace {

typedef short q4_hc_i16x8 __attribute__((ext_vector_type(8)));

/* Zero-atomic BM=64, BN=128 (8 waves = 8x16 N-cols, gx=2 = 64 WGs for M=2048, bx=1 fuses 4 inject cols) HC down+gates prefill. */
__global__ void __launch_bounds__(256)
q4_w10_hc_gates_prefill_b(const tf_exl3::HcGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int STREAMS = 4, LOW = 256, K = 8192, N_KB = 64;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;

    const int bx = blockIdx.x;
    const int m0 = blockIdx.y * 64;
    const int R = min(64, a.rows - m0);
    if (R <= 0) return;

    const int nt = bx * 8 + wave;
    const int col0 = nt * 16;
    const bool do_inj = (a.n_down > LOW) && (bx == 1);
    const bool has_inj = do_inj && (wave < 4);

    __shared__ __attribute__((aligned(16))) uint16_t xs[2][64 * 64];
    __shared__ __attribute__((aligned(16))) int8_t   inj[2][256];

    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int x_r0 = tid >> 3;
    const int x_u  = tid & 7;
    const int mr0 = (x_r0 < R) ? (m0 + x_r0) : (m0 + R - 1);
    const int mr1 = (x_r0 + 32 < R) ? (m0 + x_r0 + 32) : (m0 + R - 1);
    const u32x4 *dn_p = reinterpret_cast<const u32x4 *>(a.dn_q + (long long)nt * K * 16);

    u32x4 xv0{}, xv1{}, iv{};
    const int ir = tid >> 2;
    const int ik = (tid & 3) * 16;
    const bool load_inj = (do_inj && tid < 16);

    auto fetch64 = [&](int step) {
        const int koff = step * 64;
        xv0 = *gl(reinterpret_cast<const u32x4 *>(
            static_cast<const uint16_t *>(a.x) + (long long)mr0 * K + koff + x_u * 8));
        xv1 = *gl(reinterpret_cast<const u32x4 *>(
            static_cast<const uint16_t *>(a.x) + (long long)mr1 * K + koff + x_u * 8));
        if (load_inj) {
            iv = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(
                a.dn_q + (long long)(LOW + ir) * K + koff + ik)));
        }
    };
    auto stash64 = [&](int buf) {
        *reinterpret_cast<u32x4 *>(&xs[buf][hc_swiz64(x_r0, x_u)]) = xv0;
        *reinterpret_cast<u32x4 *>(&xs[buf][hc_swiz64(x_r0 + 32, x_u)]) = xv1;
        if (load_inj) *reinterpret_cast<u32x4 *>(&inj[buf][ir * 64 + ik]) = iv;
    };

    hc_f32x8 acc[4] = {hc_f32x8{}, hc_f32x8{}, hc_f32x8{}, hc_f32x8{}};
    hc_f32x8 inj_acc = hc_f32x8{};

    auto compute64 = [&](int buf, int step, hc_f32x8 (&d_blk)[4], hc_f32x8 &d_inj) {
        const int k32_base = step * 2;
        const u32x4 w0 = __builtin_nontemporal_load(gl(dn_p + (k32_base + 0) * 32 + lane));
        const u32x4 w1 = __builtin_nontemporal_load(gl(dn_p + (k32_base + 1) * 32 + lane));
        const hc_bf16x8 wb[4] = {
            hc_i8x8_to_bf16x8(make_uint2(w0[0], w0[1])),
            hc_i8x8_to_bf16x8(make_uint2(w0[2], w0[3])),
            hc_i8x8_to_bf16x8(make_uint2(w1[0], w1[1])),
            hc_i8x8_to_bf16x8(make_uint2(w1[2], w1[3])),
        };
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int u = 2 * kk + wm_h;
            hc_bf16x8 xa_inj{};
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int rm = mt * 16 + wm_m;
                const int mr = (rm < R) ? rm : 0;
                const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(&xs[buf][hc_swiz64(mr, u)]);
                d_blk[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, wb[kk], d_blk[mt]);
                if (has_inj && mt == wave) xa_inj = xa;
            }
            if (has_inj) {
                const uint2 iraw = (wm_c < STREAMS)
                    ? *reinterpret_cast<const uint2 *>(&inj[buf][wm_c * 64 + kk * 16 + 8 * wm_h])
                    : make_uint2(0u, 0u);
                const hc_bf16x8 bi = hc_i8x8_to_bf16x8(iraw);
                d_inj = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa_inj, bi, d_inj);
            }
        }
    };

    fetch64(0);
    stash64(0);
    __syncthreads();

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < N_KB; ++kb) {
        hc_f32x8 d_blk[4] = {hc_f32x8{}, hc_f32x8{}, hc_f32x8{}, hc_f32x8{}};
        hc_f32x8 d_inj = hc_f32x8{};
        fetch64(kb * 2 + 1);
        compute64(0, kb * 2, d_blk, d_inj);
        stash64(1);
        __syncthreads();

        if (kb + 1 < N_KB) fetch64((kb + 1) * 2);
        compute64(1, kb * 2 + 1, d_blk, d_inj);
        const float wsc = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][e] = fmaf(d_blk[mt][e], wsc, acc[mt][e]);
        if (has_inj && wm_c < STREAMS) {
            const float isc = a.dn_sc[(long long)(LOW + wm_c) * N_KB + kb];
#pragma unroll
            for (int e = 0; e < 8; ++e) inj_acc[e] = fmaf(d_inj[e], isc, inj_acc[e]);
        }
        if (kb + 1 < N_KB) {
            stash64(0);
            __syncthreads();
        }
    }

    const int col = col0 + wm_c;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = mt * 16 + 8 * wm_h + e;
            const uint32_t b_me = (uint32_t)float_to_bf16(silu(round_k<2>(round_k<2>(acc[mt][e]) * 0.25f)));
            const uint32_t b_hi = __shfl_xor(b_me, 1, 32);
            if ((wm_c & 1) == 0 && r < R) {
                *reinterpret_cast<uint32_t *>(static_cast<uint16_t *>(a.act) + (long long)(m0 + r) * LOW + col) =
                    b_me | (b_hi << 16u);
            }
        }
    }
    if (has_inj && wm_c < STREAMS && a.inj_out != nullptr) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = wave * 16 + 8 * wm_h + e;
            if (r < R) {
                const float v_out = round_k<2>(round_k<2>(inj_acc[e]) * 0.25f);
                static_cast<uint16_t *>(a.inj_out)[(long long)(m0 + r) * STREAMS + wm_c] =
                    float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

/* BM=64, BN=128 HC up+mix prefill using hardware global_load_tr_b128 for x_streams + coalesced u32 mixed stores. */
__global__ void __launch_bounds__(256)
q4_w10_hc_mix_prefill_b(
    const void *__restrict__ act, const int8_t *__restrict__ up_q,
    const float *__restrict__ up_sc, const void *__restrict__ x_streams,
    void *__restrict__ mixed, int rows
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = 8192, N_KB = 2;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int m0 = by * 64;
    const int R = min(64, rows - m0);
    if (R <= 0) return;

    __shared__ __attribute__((aligned(16))) uint16_t act_s[64][LOW]; /* 32 KB */
    const int a_r0 = tid >> 5;
    const int a_u  = tid & 31;
    for (int r = a_r0; r < R; r += 8) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
            static_cast<const uint16_t *>(act) + (long long)(m0 + r) * LOW + a_u * 8));
        *reinterpret_cast<u32x4 *>(&act_s[r][a_u * 8]) = v;
    }
    __syncthreads();

    const int q = bx >> 3;
    const int dp_loc = wave & 3;
    const int mh = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc;
    const int d0_w = bx * 128 + dp_loc * 32;
    const int r_base = mh * 32;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int cg = (lane >> 3) & 1;
    const int vj = lane & 7;
    const int xmask = by & 3;

    hc_f32x8 pair0_a[2] = {hc_f32x8{}, hc_f32x8{}};
    hc_f32x8 pair0_b[2] = {hc_f32x8{}, hc_f32x8{}};
    hc_f32x8 pair1_a[2] = {hc_f32x8{}, hc_f32x8{}};
    hc_f32x8 pair1_b[2] = {hc_f32x8{}, hc_f32x8{}};

#pragma clang loop unroll(disable)
    for (int s_i = 0; s_i < STREAMS; ++s_i) {
        const int s = s_i ^ xmask;
        hc_f32x8 ga[2] = {hc_f32x8{}, hc_f32x8{}};
        hc_f32x8 gb[2] = {hc_f32x8{}, hc_f32x8{}};
#pragma clang loop unroll(disable)
        for (int kb = 0; kb < N_KB; ++kb) {
            hc_f32x8 da[2] = {hc_f32x8{}, hc_f32x8{}};
            hc_f32x8 db[2] = {hc_f32x8{}, hc_f32x8{}};
            const int p0 = kb * 8;
#pragma unroll 2
            for (int pp = 0; pp < 8; ++pp) {
                const int p = p0 + pp;
                const long long off = (((long long)q * 16 + p) * 65536) + ((long long)s * 32 + d_pair) * 512;
                const u32x4 u = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(up_q + off) + lane));
                const hc_bf16x8 wa = hc_i8x8_to_bf16x8(make_uint2(u[0], u[1]));
                const hc_bf16x8 wb = hc_i8x8_to_bf16x8(make_uint2(u[2], u[3]));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int rm = r_base + mt * 16 + wm_m;
                    const int mr = (rm < R) ? rm : 0;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8 *>(&act_s[mr][p * 16 + 8 * wm_h]);
                    da[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, wa, da[mt]);
                    db[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, wb, db[mt]);
                }
            }
            const float sc_a = up_sc[((long long)s * DIMS + d0_w + wm_c) * N_KB + kb];
            const float sc_b = up_sc[((long long)s * DIMS + d0_w + 16 + wm_c) * N_KB + kb];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    ga[mt][e] = fmaf(da[mt][e], sc_a, ga[mt][e]);
                    gb[mt][e] = fmaf(db[mt][e], sc_b, gb[mt][e]);
                }
            }
        }
        const uint16_t *h_s = static_cast<const uint16_t *>(x_streams) + (long long)s * DIMS + d0_w;
        q4_hc_i16x8 xta[2], xtb[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rloc_tr = min(r_base + mt * 16 + 8 * wm_h + vj, R - 1);
            const uint16_t *hr = h_s + (long long)(m0 + rloc_tr) * K + 8 * cg;
            xta[mt] = __builtin_amdgcn_global_load_tr_b128_v8i16(
                (__attribute__((address_space(1))) q4_hc_i16x8 *)(uintptr_t)hr);
            xtb[mt] = __builtin_amdgcn_global_load_tr_b128_v8i16(
                (__attribute__((address_space(1))) q4_hc_i16x8 *)(uintptr_t)(hr + 16));
        }
        hc_f32x8 (&dst_a)[2] = (s_i < 2) ? pair0_a : pair1_a;
        hc_f32x8 (&dst_b)[2] = (s_i < 2) ? pair0_b : pair1_b;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t ua = static_cast<uint16_t>(xta[mt][e]);
                const uint16_t ub = static_cast<uint16_t>(xtb[mt][e]);
                dst_a[mt][e] += round_k<2>(round_k<2>(sigmoid(round_k<2>(ga[mt][e]))) * hc_fuse_from_u16<2>(ua));
                dst_b[mt][e] += round_k<2>(round_k<2>(sigmoid(round_k<2>(gb[mt][e]))) * hc_fuse_from_u16<2>(ub));
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = r_base + mt * 16 + 8 * wm_h + e;
            const uint32_t ba_me = (uint32_t)hc_fuse_to_u16<2>((pair0_a[mt][e] + pair1_a[mt][e]) * 0.25f);
            const uint32_t ba_hi = __shfl_xor(ba_me, 1, 32);
            const uint32_t bb_me = (uint32_t)hc_fuse_to_u16<2>((pair0_b[mt][e] + pair1_b[mt][e]) * 0.25f);
            const uint32_t bb_hi = __shfl_xor(bb_me, 1, 32);
            if ((wm_c & 1) == 0 && r < R) {
                uint16_t *mr = static_cast<uint16_t *>(mixed) + (long long)(m0 + r) * DIMS + d0_w + wm_c;
                *reinterpret_cast<uint32_t *>(mr)      = ba_me | (ba_hi << 16u);
                *reinterpret_cast<uint32_t *>(mr + 16) = bb_me | (bb_hi << 16u);
            }
        }
    }
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams; (void)mixed; (void)rows;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

void q4_w10_hc_norm_gates_mix_m1(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps, hipStream_t stream
) {
    tf_exl3::HcNormGatesMixArgs a{};
    a.h_in = h_in;
    a.branch = branch;
    a.inj_in = inj_in;
    a.h_out = h_out;
    a.x_out = x_out;
    a.scale = scale;
    a.dn_q = w->dn_q;
    a.dn_sc = w->dn_sc;
    a.up_q = w->up_q;
    a.up_sc = w->up_sc;
    a.act = act;
    a.inj_out = inj_out;
    a.mixed = mixed;
    a.work = hc_work;
    a.eps = eps;
    a.n_down = (int)w->n_down;
    tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b<<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(a);
}

void q4_w10_hc_gates_mix_wmma(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, hipStream_t stream
) {
    if (rows >= 256u) {
        tf_exl3::HcGatesWmmaArgs ga{};
        ga.x = x_norm;
        ga.dn_q = w->dn_q;
        ga.dn_sc = w->dn_sc;
        ga.act = act;
        ga.inj_out = inj_out;
        ga.work = nullptr;
        ga.rows = (int)rows;
        ga.n_down = (int)w->n_down;
        const uint32_t gy = (rows + 63u) >> 6u;
        q4_w10_hc_gates_prefill_b<<<dim3(2u, gy, 1u), 256u, 0, stream>>>(ga);
        q4_w10_hc_mix_prefill_b<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
            act, w->up_q, w->up_sc, x_norm, mixed, (int)rows
        );
        return;
    }
    constexpr uint32_t kMaxChunk = 112u; /* 7 * 16 rows fits 128 flags + hc_work */
    const uint32_t gx = (w->n_down + 15u) >> 4u;
    const uint16_t *x16 = (const uint16_t *)x_norm;
    uint16_t *act16 = (uint16_t *)act;
    uint16_t *inj16 = (uint16_t *)inj_out;
    for (uint32_t m0 = 0u; m0 < rows; m0 += kMaxChunk) {
        const uint32_t cnt = (rows - m0 < kMaxChunk) ? (rows - m0) : kMaxChunk;
        const uint32_t gz = (cnt + 15u) >> 4u;
        tf_exl3::HcGatesWmmaArgs ga{};
        ga.x = x16 + (size_t)m0 * 8192u;
        ga.dn_q = w->dn_q;
        ga.dn_sc = w->dn_sc;
        ga.act = act16 + (size_t)m0 * 256u;
        ga.inj_out = (inj16 != nullptr) ? (inj16 + (size_t)m0 * 4u) : nullptr;
        ga.work = hc_work;
        ga.rows = (int)cnt;
        ga.n_down = (int)w->n_down;
        tf_exl3_hc_gates_i8_wmma_b<<<dim3(gx, 4u, gz), 256u, 0, stream>>>(ga);
    }
    const uint32_t gy = (rows + 15u) >> 4u;
    tf_exl3_hc_mix_i8_wmma_b<<<dim3(64u, gy, 1u), 256u, 0, stream>>>(
        act, w->up_q, w->up_sc, x_norm, mixed, (int)rows
    );
}
