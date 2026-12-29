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
#include "exl3/plain_hc_norm_wmma_i8.hpp"

namespace {

typedef short q4_hc_i16x8 __attribute__((ext_vector_type(8)));
typedef int   q4_hc_i32x2 __attribute__((ext_vector_type(2)));
typedef int   q4_hc_i32x8 __attribute__((ext_vector_type(8)));

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ uint32_t q4_hc_pack_i8x4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xff);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}
#endif

/* Prefill HC inject + rinv (no d_x_norm write; optionally fuses TP=2 peer BF16 or per-128 INT8 add!). */
__global__ void __launch_bounds__(256)
q4_w10_hc_inject_rinv_b(
    uint16_t *__restrict__ h_cur, const uint16_t *__restrict__ branch,
    const uint16_t *__restrict__ inj_in, float *__restrict__ rinv_out, float eps,
    const uint8_t *__restrict__ peer_recv_base, const uint32_t *__restrict__ dev_epoch,
    size_t slot_bytes, size_t sc_off_bytes, uint32_t tp_rank, size_t m0_rows
) {
    using namespace tf_exl3;
    __shared__ float sm[8];
    const int s = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const long long base = ((long long)r * 4 + s) * 2048 + d0;
    const u32x4 rh = *gl(reinterpret_cast<const u32x4 *>(h_cur + base));
    float hf[8];
    unpack_bf16x8(rh, hf);
    if (branch != nullptr) {
        const float inj = bf16_to_float(inj_in[(long long)r * 4 + s]);
        const u32x4 rb = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(
            branch + (long long)r * 2048 + d0)));
        float bf[8];
        unpack_bf16x8(rb, bf);
        if (peer_recv_base != nullptr) {
            const uint32_t ep = *dev_epoch;
            const uint8_t *slot_p = peer_recv_base + (size_t)(ep & 1u) * slot_bytes;
            const size_t row_g = m0_rows + (size_t)r;
            float pf[8];
            if (sc_off_bytes > 0u) {
                const uint2 p8 = *reinterpret_cast<const uint2 *>(slot_p + row_g * 2048u + (size_t)d0);
                const float psc = reinterpret_cast<const float *>(slot_p + sc_off_bytes)[row_g * 16u + (size_t)(tid >> 4)];
                pf[0] = (float)(int8_t)(p8.x & 0xFFu) * psc;
                pf[1] = (float)(int8_t)((p8.x >> 8u) & 0xFFu) * psc;
                pf[2] = (float)(int8_t)((p8.x >> 16u) & 0xFFu) * psc;
                pf[3] = (float)(int8_t)((p8.x >> 24u) & 0xFFu) * psc;
                pf[4] = (float)(int8_t)(p8.y & 0xFFu) * psc;
                pf[5] = (float)(int8_t)((p8.y >> 8u) & 0xFFu) * psc;
                pf[6] = (float)(int8_t)((p8.y >> 16u) & 0xFFu) * psc;
                pf[7] = (float)(int8_t)((p8.y >> 24u) & 0xFFu) * psc;
            } else {
                const uint16_t *pb_ptr = reinterpret_cast<const uint16_t *>(slot_p) + row_g * 2048u + (size_t)d0;
                const u32x4 rp = *reinterpret_cast<const u32x4 *>(pb_ptr);
                unpack_bf16x8(rp, pf);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bf[j] = round_k<2>((tp_rank == 0u) ? (bf[j] + pf[j]) : (pf[j] + bf[j]));
            }
        }
        u32x4 ho;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = round_k<2>(hf[2 * j] + round_k<2>(bf[2 * j] * inj));
            const float v1 = round_k<2>(hf[2 * j + 1] + round_k<2>(bf[2 * j + 1] * inj));
            hf[2 * j] = v0;
            hf[2 * j + 1] = v1;
            ho[j] = (uint32_t)float_to_bf16(v0) | ((uint32_t)float_to_bf16(v1) << 16u);
        }
        *reinterpret_cast<u32x4 *>(h_cur + base) = ho;
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(hf[j], hf[j], sum);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        rinv_out[(long long)r * 4 + s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
}

/* Prefill INT8-WMMA HC gates (gx=1, BN=256, NT=2, BM=16*MT): single h_cur read + 2x less dn_q traffic at MT=2! */
template <int MT>
__global__ void __launch_bounds__(256)
q4_w10_hc_gates_prefill_b(
    const void *__restrict__ h_cur, const float *__restrict__ rinv_ptr,
    const float *__restrict__ scale, const int8_t *__restrict__ dn_q,
    const float *__restrict__ dn_sc, void *__restrict__ act,
    void *__restrict__ inj_out, int rows, int n_down
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int BM = MT * 16;
    constexpr int STREAMS = 4, LOW = 256, K = 8192, N_KB = 64;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int m0 = blockIdx.y * BM;
    const int R = min(BM, rows - m0);
    if (R <= 0) return;

    const int nt0 = wave * 2;
    const int nt1 = wave * 2 + 1;
    const bool do_inj = (n_down > LOW);
    const bool has_inj = do_inj && (wave == 0);

    __shared__ __attribute__((aligned(16))) int8_t xs_q[2][BM * 128];
    __shared__ float xsc[2][BM];
    __shared__ float s_rinv[BM][4];
    __shared__ __attribute__((aligned(16))) int8_t inj[2][4 * 128];

    for (int i = tid; i < BM * 4; i += 256) {
        const int rr = i >> 2, ss = i & 3;
        s_rinv[rr][ss] = rinv_ptr[(long long)(m0 + min(rr, R - 1)) * 4 + ss];
    }

    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int x_r = tid >> 4;
    const int x_u = tid & 15;
    const u32x4 *dn_p0 = reinterpret_cast<const u32x4 *>(dn_q + (long long)nt0 * K * 16);
    const u32x4 *dn_p1 = reinterpret_cast<const u32x4 *>(dn_q + (long long)nt1 * K * 16);

    u32x4 xv[MT], iv{};
    float4 sc0{}, sc1{};
    const int ir = tid >> 3;
    const int ik = (tid & 7) * 16;
    const bool load_inj = (do_inj && tid < 32);

    auto fetch128 = [&](int kb) {
        const int koff = kb * 128;
        const int s = kb >> 4;
        const int d_off = (kb & 15) * 128 + x_u * 8;
        sc0 = *gl(reinterpret_cast<const float4 *>(scale + (long long)s * 2048 + d_off));
        sc1 = *gl(reinterpret_cast<const float4 *>(scale + (long long)s * 2048 + d_off + 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int mr = m0 + min(mt * 16 + x_r, R - 1);
            xv[mt] = *gl(reinterpret_cast<const u32x4 *>(
                static_cast<const uint16_t *>(h_cur) + (long long)mr * K + koff + x_u * 8));
        }
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(
                dn_q + (long long)(LOW + ir) * K + koff + ik));
        }
    };
    auto stash128 = [&](int buf, int kb) {
        const int s = kb >> 4;
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
        const int u_sw = x_u ^ (x_r & 15);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int lr = mt * 16 + x_r;
            const float rinv = s_rinv[lr][s];
            float hf[8], nf[8];
            unpack_bf16x8(xv[mt], hf);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                nf[j] = (hf[j] * rinv) * sc[j];
                amax = fmaxf(amax, fabsf(nf[j]));
            }
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (x_u == 0) xsc[buf][lr] = amax * (1.0f / 127.0f);
            const uint2 qv = make_uint2(
                q4_hc_pack_i8x4(nf[0], nf[1], nf[2], nf[3], inv),
                q4_hc_pack_i8x4(nf[4], nf[5], nf[6], nf[7], inv)
            );
            *reinterpret_cast<uint2 *>(&xs_q[buf][lr * 128 + u_sw * 8]) = qv;
        }
        if (load_inj) *reinterpret_cast<u32x4 *>(&inj[buf][ir * 128 + ik]) = iv;
    };

    hc_f32x8 acc0[MT], acc1[MT], inj_acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { acc0[mt] = hc_f32x8{}; acc1[mt] = hc_f32x8{}; inj_acc[mt] = hc_f32x8{}; }

    auto compute128_fold = [&](int buf, int kb, float wsc0, float wsc1, float isc) {
        const int k32_base = kb * 4;
        const int sw0 = wm_m & 15;
        q4_hc_i32x8 d0[MT], d1[MT], di[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { d0[mt] = q4_hc_i32x8{}; d1[mt] = q4_hc_i32x8{}; di[mt] = q4_hc_i32x8{}; }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u32x4 w0 = *gl(dn_p0 + (k32_base + c) * 32 + lane);
            const u32x4 w1 = *gl(dn_p1 + (k32_base + c) * 32 + lane);
            const q4_hc_i32x2 w0a = {(int)w0[0], (int)w0[1]}, w0b = {(int)w0[2], (int)w0[3]};
            const q4_hc_i32x2 w1a = {(int)w1[0], (int)w1[1]}, w1b = {(int)w1[2], (int)w1[3]};
            const int c0 = ((4 * c + 0 + wm_h) ^ sw0) * 8;
            const int c1 = ((4 * c + 2 + wm_h) ^ sw0) * 8;
            q4_hc_i32x2 bi0{0, 0}, bi1{0, 0};
            if (has_inj && wm_c < STREAMS) {
                bi0 = *reinterpret_cast<const q4_hc_i32x2 *>(&inj[buf][wm_c * 128 + (2 * c + 0) * 16 + 8 * wm_h]);
                bi1 = *reinterpret_cast<const q4_hc_i32x2 *>(&inj[buf][wm_c * 128 + (2 * c + 1) * 16 + 8 * wm_h]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int lr = mt * 16 + wm_m;
                const q4_hc_i32x2 xa0 = *reinterpret_cast<const q4_hc_i32x2 *>(&xs_q[buf][lr * 128 + c0]);
                const q4_hc_i32x2 xa1 = *reinterpret_cast<const q4_hc_i32x2 *>(&xs_q[buf][lr * 128 + c1]);
                d0[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, w0a, d0[mt], false);
                d0[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, w0b, d0[mt], false);
                d1[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, w1a, d1[mt], false);
                d1[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, w1b, d1[mt], false);
                if (has_inj) {
                    di[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, bi0, di[mt], false);
                    di[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, bi1, di[mt], false);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xs_r = xsc[buf][mt * 16 + 8 * wm_h + e];
                acc0[mt][e] = fmaf((float)d0[mt][e] * xs_r, wsc0, acc0[mt][e]);
                acc1[mt][e] = fmaf((float)d1[mt][e] * xs_r, wsc1, acc1[mt][e]);
                if (has_inj && wm_c < STREAMS) inj_acc[mt][e] = fmaf((float)di[mt][e] * xs_r, isc, inj_acc[mt][e]);
            }
        }
    };

    fetch128(0);
    __syncthreads();
    stash128(0, 0);
    __syncthreads();

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < N_KB; kb += 2) {
        const float wa0 = dn_sc[(long long)(nt0 * 16 + wm_c) * N_KB + kb];
        const float wa1 = dn_sc[(long long)(nt1 * 16 + wm_c) * N_KB + kb];
        const float isa = (has_inj && wm_c < STREAMS) ? dn_sc[(long long)(LOW + wm_c) * N_KB + kb] : 0.0f;
        fetch128(kb + 1);
        compute128_fold(0, kb, wa0, wa1, isa);
        stash128(1, kb + 1);
        __syncthreads();

        const float wb0 = dn_sc[(long long)(nt0 * 16 + wm_c) * N_KB + kb + 1];
        const float wb1 = dn_sc[(long long)(nt1 * 16 + wm_c) * N_KB + kb + 1];
        const float isb = (has_inj && wm_c < STREAMS) ? dn_sc[(long long)(LOW + wm_c) * N_KB + kb + 1] : 0.0f;
        if (kb + 2 < N_KB) fetch128(kb + 2);
        compute128_fold(1, kb + 1, wb0, wb1, isb);
        if (kb + 2 < N_KB) {
            stash128(0, kb + 2);
            __syncthreads();
        }
    }

    const int col0 = nt0 * 16 + wm_c;
    const int col1 = nt1 * 16 + wm_c;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = mt * 16 + 8 * wm_h + e;
            const uint32_t b0_me = (uint32_t)float_to_bf16(silu(round_k<2>(round_k<2>(acc0[mt][e]) * 0.25f)));
            const uint32_t b0_hi = __shfl_xor(b0_me, 1, 32);
            const uint32_t b1_me = (uint32_t)float_to_bf16(silu(round_k<2>(round_k<2>(acc1[mt][e]) * 0.25f)));
            const uint32_t b1_hi = __shfl_xor(b1_me, 1, 32);
            if ((wm_c & 1) == 0 && r < R) {
                uint16_t *ap = static_cast<uint16_t *>(act) + (long long)(m0 + r) * LOW;
                *reinterpret_cast<uint32_t *>(ap + col0) = b0_me | (b0_hi << 16u);
                *reinterpret_cast<uint32_t *>(ap + col1) = b1_me | (b1_hi << 16u);
            }
        }
        if (has_inj && wm_c < STREAMS && inj_out != nullptr) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = mt * 16 + 8 * wm_h + e;
                if (r < R) {
                    const float v_out = round_k<2>(round_k<2>(inj_acc[mt][e]) * 0.25f);
                    static_cast<uint16_t *>(inj_out)[(long long)(m0 + r) * STREAMS + wm_c] =
                        float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
                }
            }
        }
    }
#else
    (void)h_cur; (void)rinv_ptr; (void)scale; (void)dn_q; (void)dn_sc;
    (void)act; (void)inj_out; (void)rows; (void)n_down;
    __builtin_trap();
#endif
}

/* BM=32, BN=128 (MT=1) INT8-WMMA (~112 VGPRs, 8.75 KB LDS -> 2x CU occupancy!) HC up+mix prefill! */
__global__ void __launch_bounds__(256)
q4_w10_hc_mix_prefill_b(
    const void *__restrict__ act, const int8_t *__restrict__ up_q,
    const float *__restrict__ up_sc, const void *__restrict__ h_cur,
    const float *__restrict__ rinv_ptr, const float *__restrict__ scale,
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
    const int m0 = by * 32;
    const int R = min(32, rows - m0);
    if (R <= 0) return;

    __shared__ __attribute__((aligned(16))) int8_t act_q[32][LOW]; /* 8 KB LDS */
    __shared__ float act_sc[32][2];                                /* 256 B */
    __shared__ float s_rinv[32][4];                                /* 512 B */
    if (tid < 128) {
        const int r = tid >> 2;
        const int s = tid & 3;
        s_rinv[r][s] = rinv_ptr[(long long)(m0 + min(r, R - 1)) * 4 + s];
    }
    {
        const int kb_q = lane >> 4; /* 0..1 */
        const int u16  = lane & 15; /* 0..15 (8 elems each = 128 elems/kb) */
        for (int r = wave; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                static_cast<const uint16_t *>(act) + (long long)(m0 + r) * LOW + kb_q * 128 + u16 * 8));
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
            if (u16 == 0) act_sc[r][kb_q] = amax * (1.0f / 127.0f);
            const uint2 qv = make_uint2(
                q4_hc_pack_i8x4(af[0], af[1], af[2], af[3], inv),
                q4_hc_pack_i8x4(af[4], af[5], af[6], af[7], inv)
            );
            *reinterpret_cast<uint2 *>(&act_q[r][kb_q * 128 + ((u16 ^ (r & 15)) * 8)]) = qv;
        }
    }
    __syncthreads();

    const int q = bx >> 3;
    const int dp_loc = wave & 3;
    const int mh = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc;
    const int d0_w = bx * 128 + dp_loc * 32;
    const int r_base = mh * 16;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int cg = (lane >> 3) & 1;
    const int vj = lane & 7;
    const int xmask = by & 3;
    const int rm = r_base + wm_m;
    const int mr = (rm < R) ? rm : 0;

    hc_f32x8 pair0_a = hc_f32x8{}, pair0_b = hc_f32x8{};
    hc_f32x8 pair1_a = hc_f32x8{}, pair1_b = hc_f32x8{};

#pragma clang loop unroll(disable)
    for (int s_i = 0; s_i < STREAMS; ++s_i) {
        const int s = s_i ^ xmask;
        const uint16_t *h_s = static_cast<const uint16_t *>(h_cur) + (long long)s * DIMS + d0_w;
        const int rloc_tr = min(r_base + 8 * wm_h + vj, R - 1);
        const uint16_t *hr = h_s + (long long)(m0 + rloc_tr) * K + 8 * cg;
        const q4_hc_i16x8 xta = __builtin_amdgcn_global_load_tr_b128_v8i16(
            (__attribute__((address_space(1))) q4_hc_i16x8 *)(uintptr_t)hr);
        const q4_hc_i16x8 xtb = __builtin_amdgcn_global_load_tr_b128_v8i16(
            (__attribute__((address_space(1))) q4_hc_i16x8 *)(uintptr_t)(hr + 16));
        const float nsc_a = scale[(long long)s * DIMS + d0_w + wm_c];
        const float nsc_b = scale[(long long)s * DIMS + d0_w + 16 + wm_c];
        hc_f32x8 ga = hc_f32x8{}, gb = hc_f32x8{};
#pragma clang loop unroll(disable)
        for (int kb = 0; kb < N_KB; ++kb) {
            q4_hc_i32x8 da = q4_hc_i32x8{}, db = q4_hc_i32x8{};
            const int p0 = kb * 8;
#pragma unroll 2
            for (int pp = 0; pp < 8; ++pp) {
                const int p = p0 + pp;
                const long long off = (((long long)q * 16 + p) * 65536) + ((long long)s * 32 + d_pair) * 512;
                const u32x4 u = *gl(reinterpret_cast<const u32x4 *>(up_q + off) + lane);
                const q4_hc_i32x2 wa = {(int)u[0], (int)u[1]};
                const q4_hc_i32x2 wb = {(int)u[2], (int)u[3]};
                const int u_sw = (pp * 2 + wm_h) ^ (mr & 15);
                const q4_hc_i32x2 xa = *reinterpret_cast<const q4_hc_i32x2 *>(&act_q[mr][kb * 128 + u_sw * 8]);
                da = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da, false);
                db = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db, false);
            }
            const float sc_a = up_sc[((long long)s * DIMS + d0_w + wm_c) * N_KB + kb];
            const float sc_b = up_sc[((long long)s * DIMS + d0_w + 16 + wm_c) * N_KB + kb];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = min(r_base + 8 * wm_h + e, R - 1);
                const float asc = act_sc[rr][kb];
                ga[e] = fmaf((float)da[e] * asc, sc_a, ga[e]);
                gb[e] = fmaf((float)db[e] * asc, sc_b, gb[e]);
            }
        }
        hc_f32x8 &dst_a = (s_i < 2) ? pair0_a : pair1_a;
        hc_f32x8 &dst_b = (s_i < 2) ? pair0_b : pair1_b;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rr = min(r_base + 8 * wm_h + e, R - 1);
            const float rinv = s_rinv[rr][s];
            const uint16_t ua = static_cast<uint16_t>(xta[e]);
            const uint16_t ub = static_cast<uint16_t>(xtb[e]);
            const float xa = round_k<2>((hc_fuse_from_u16<2>(ua) * rinv) * nsc_a);
            const float xb = round_k<2>((hc_fuse_from_u16<2>(ub) * rinv) * nsc_b);
            dst_a[e] += round_k<2>(round_k<2>(sigmoid(round_k<2>(ga[e]))) * xa);
            dst_b[e] += round_k<2>(round_k<2>(sigmoid(round_k<2>(gb[e]))) * xb);
        }
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = r_base + 8 * wm_h + e;
        const uint32_t ba_me = (uint32_t)hc_fuse_to_u16<2>((pair0_a[e] + pair1_a[e]) * 0.25f);
        const uint32_t ba_hi = __shfl_xor(ba_me, 1, 32);
        const uint32_t bb_me = (uint32_t)hc_fuse_to_u16<2>((pair0_b[e] + pair1_b[e]) * 0.25f);
        const uint32_t bb_hi = __shfl_xor(bb_me, 1, 32);
        if ((wm_c & 1) == 0 && r < R) {
            uint16_t *mrp = static_cast<uint16_t *>(mixed) + (long long)(m0 + r) * DIMS + d0_w + wm_c;
            *reinterpret_cast<uint32_t *>(mrp)      = ba_me | (ba_hi << 16u);
            *reinterpret_cast<uint32_t *>(mrp + 16) = bb_me | (bb_hi << 16u);
        }
    }
#else
    (void)act; (void)up_q; (void)up_sc; (void)h_cur; (void)rinv_ptr; (void)scale; (void)mixed; (void)rows;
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
    a.h_in = h_in; a.branch = branch; a.inj_in = inj_in; a.h_out = h_out; a.x_out = x_out;
    a.scale = scale; a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = act; a.inj_out = inj_out; a.mixed = mixed; a.work = hc_work; a.eps = eps; a.n_down = (int)w->n_down;
    tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b<<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(a);
}

/* Reduce 16 per-nb partial sum-of-squares from fused MoE combine into rinv_out (skips inject_rinv!). */
__global__ void __launch_bounds__(256)
q4_w10_hc_rinv_from_part_sq_k(
    const float *__restrict__ part_sq, float *__restrict__ rinv_out, uint32_t total_rs, float eps
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= total_rs) return;
    const float4 *p = reinterpret_cast<const float4 *>(part_sq + (size_t)i * 16u);
    const float4 a = p[0], b = p[1], c = p[2], d = p[3];
    const float tot = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))
                    + ((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w));
    rinv_out[i] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
}

void q4_w10_hc_prefill_fused(
    void *h_cur, const void *branch, const void *inj_in, const float *scale,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    float *rinv_scratch, uint32_t rows, float eps,
    const Q4W10HcTp2Peer *tp2_peer, const float *part_sq, hipStream_t stream
) {
    /* 2048-row stripes keep h_cur (32 MiB) resident inside the 64 MiB Infinity Cache across all passes! */
    constexpr uint32_t kStripe = 2048u;
    uint16_t *h16 = (uint16_t *)h_cur;
    const uint16_t *b16 = (const uint16_t *)branch;
    const uint16_t *i16 = (const uint16_t *)inj_in;
    uint16_t *a16 = (uint16_t *)act;
    uint16_t *io16 = (uint16_t *)inj_out;
    uint16_t *m16 = (uint16_t *)mixed;
    const uint8_t *peer_base = (tp2_peer != nullptr) ? static_cast<const uint8_t *>(tp2_peer->local_recv) : nullptr;
    const uint32_t *peer_ep   = (tp2_peer != nullptr) ? tp2_peer->dev_epoch : nullptr;
    const size_t    peer_slot = (tp2_peer != nullptr) ? tp2_peer->slot_bytes : 0u;
    const size_t    peer_sc   = (tp2_peer != nullptr) ? tp2_peer->sc_off_bytes : 0u;
    const uint32_t  peer_rank = (tp2_peer != nullptr) ? tp2_peer->rank : 0u;
    for (uint32_t m0 = 0u; m0 < rows; m0 += kStripe) {
        const uint32_t cnt = (rows - m0 < kStripe) ? (rows - m0) : kStripe;
        uint16_t *hs = h16 + (size_t)m0 * 8192u;
        const uint16_t *bs = (b16 != nullptr) ? (b16 + (size_t)m0 * 2048u) : nullptr;
        const uint16_t *is = (i16 != nullptr) ? (i16 + (size_t)m0 * 4u) : nullptr;
        uint16_t *as = a16 + (size_t)m0 * 256u;
        uint16_t *ios = (io16 != nullptr) ? (io16 + (size_t)m0 * 4u) : nullptr;
        uint16_t *ms = m16 + (size_t)m0 * 2048u;
        if (part_sq != nullptr) {
            const uint32_t nrs = cnt * 4u;
            q4_w10_hc_rinv_from_part_sq_k<<<(nrs + 255u) / 256u, 256u, 0, stream>>>(
                part_sq + (size_t)m0 * 64u, rinv_scratch, nrs, eps
            );
        } else {
            q4_w10_hc_inject_rinv_b<<<dim3(4u, cnt, 1u), 256u, 0, stream>>>(
                hs, bs, is, rinv_scratch, eps, peer_base, peer_ep, peer_slot, peer_sc, peer_rank, (size_t)m0
            );
        }
        q4_w10_hc_gates_prefill_b<1><<<dim3(1u, (cnt + 15u) >> 4u, 1u), 256u, 0, stream>>>(
            hs, rinv_scratch, scale, w->dn_q, w->dn_sc, as, ios, (int)cnt, (int)w->n_down
        );
        q4_w10_hc_mix_prefill_b<<<dim3(16u, (cnt + 31u) >> 5u, 1u), 256u, 0, stream>>>(
            as, w->up_q, w->up_sc, hs, rinv_scratch, scale, ms, (int)cnt
        );
    }
}

void q4_w10_hc_norm_gates_mix_wmma(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, float eps, hipStream_t stream
) {
    tf_exl3::HcNormGatesWmmaArgs ga{};
    ga.h_in = h_in; ga.branch = branch; ga.inj_in = inj_in; ga.h_out = h_out; ga.x_out = x_out;
    ga.scale = scale; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
    ga.act = act; ga.inj_out = inj_out; ga.work = hc_work; ga.eps = eps;
    ga.rows = (int)rows; ga.n_down = (int)w->n_down;
    if (rows <= 8u) {
        tf_exl3_hc_norm_gates_i8_wmma_m8_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_i8_wmma_mt1_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(
            act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else if (rows <= 16u) {
        tf_exl3_hc_norm_gates_i8_wmma_mt1_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_i8_wmma_mt1_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(
            act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else if (rows <= 32u) {
        tf_exl3_hc_norm_gates_i8_wmma_mt2_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_i8_wmma_mt2_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(
            act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else {
        const uint32_t mz = (rows + 31u) >> 5u;
        tf_exl3_hc_norm_gates_i8_wmma_mt2_b<<<dim3(16u, 4u, mz), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_i8_wmma_mt2_b<<<dim3(64u, mz, 1u), 256u, 0, stream>>>(
            act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    }
}

void q4_w10_hc_gates_mix_wmma(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, hipStream_t stream
) {
    const uint16_t *x16 = (const uint16_t *)x_norm;
    uint16_t *act16 = (uint16_t *)act;
    uint16_t *inj16 = (uint16_t *)inj_out;
    uint16_t *mix16 = (uint16_t *)mixed;
    for (uint32_t m0 = 0u; m0 < rows; m0 += 64u) {
        const uint32_t cnt = (rows - m0 < 64u) ? (rows - m0) : 64u;
        tf_exl3::HcGatesWmmaArgs ga{};
        ga.x = x16 + (size_t)m0 * 8192u; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
        ga.act = act16 + (size_t)m0 * 256u;
        ga.inj_out = (inj16 != nullptr) ? (inj16 + (size_t)m0 * 4u) : nullptr;
        ga.work = hc_work; ga.rows = (int)cnt; ga.n_down = (int)w->n_down;
        if (cnt <= 16u) {
            tf_exl3_hc_gates_i8_wmma_mt1_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
            tf_exl3_hc_mix_i8_wmma_mt1_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(
                ga.act, w->up_q, w->up_sc, ga.x, mix16 + (size_t)m0 * 2048u, (int)cnt);
        } else {
            const uint32_t mz = (cnt + 31u) >> 5u;
            tf_exl3_hc_gates_i8_wmma_mt2_b<<<dim3(16u, 4u, mz), 256u, 0, stream>>>(ga);
            tf_exl3_hc_mix_i8_wmma_mt2_b<<<dim3(64u, mz, 1u), 256u, 0, stream>>>(
                ga.act, w->up_q, w->up_sc, ga.x, mix16 + (size_t)m0 * 2048u, (int)cnt);
        }
    }
}
