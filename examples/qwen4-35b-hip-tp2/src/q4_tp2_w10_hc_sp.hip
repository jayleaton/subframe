/*
 * q4_tp2_w10_hc_sp.hip — TP=2 Sequence-Parallel Prefill HC Kernels on gfx1201 (384-TOPS iu8 WMMA):
 *   - BM=32, BN=128 full-CU native iu8 WMMA gates prefill (zero i8->bf16 dequant, 4 KiB LDS)
 *   - BM=64, BN=128 native iu8 WMMA mix + zero-copy dual-write PCIe AllGather (16 KiB LDS)
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/plain.hpp"
#include <mutex>

namespace {

typedef short q4_hc_sp_i16x8 __attribute__((ext_vector_type(8)));

struct Q4HcSpGatesIu8Args {
    const int8_t *x_q;
    const float  *x_sc;
    const int8_t *dn_q;
    const float  *dn_sc;
    void         *act;
    void         *inj_out;
    int           rows;
    int           n_down;
};

#if TF_DEVICE_WMMA_GFX12
using hc_f32x8 = float __attribute__((ext_vector_type(8)));
using hc_i32x2 = int   __attribute__((ext_vector_type(2)));
using hc_i32x8 = int   __attribute__((ext_vector_type(8)));

template <int Kind>
__device__ __forceinline__ float round_k(float v) {
    if constexpr (Kind == 2) return bf16_to_float(float_to_bf16(v));
    return __half2float(__float2half_rn(v));
}
template <int Kind>
__device__ __forceinline__ float hc_fuse_from_u16(uint16_t b) {
    if constexpr (Kind == 2) return bf16_to_float(b);
    return __half2float(__builtin_bit_cast(__half, b));
}
template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_to_u16(float v) {
    if constexpr (Kind == 2) return float_to_bf16(v);
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}
__device__ __forceinline__ uint32_t hc_sp_pack4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xff);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}
__device__ __forceinline__ int hc_swiz64_i8(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }
#endif

/* Full-CU BM=32, BN=128 native GFX12 iu8 WMMA gates prefill (64 WGs at rows=1024, 4 KiB LDS). */
__global__ void __launch_bounds__(256)
q4_tp2_hc_gates_prefill_bm32_iu8_k(const Q4HcSpGatesIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int STREAMS = 4, LOW = 256, K = 8192, N_KB = 64;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;

    const int n_half = blockIdx.x;
    const int m0 = blockIdx.y * 32;
    const int R = min(32, a.rows - m0);
    if (R <= 0) return;

    const int nt = n_half * 8 + wave;
    const int col0 = nt * 16;
    const bool do_inj = (n_half == 0 && a.n_down > LOW);
    const bool has_inj = do_inj && (wave == 0);

    __shared__ __attribute__((aligned(16))) int8_t xs[2][32 * 64];
    __shared__ __attribute__((aligned(16))) int8_t inj[2][256];
    __shared__ float xsc_s[32];

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int x_r0 = tid >> 3, x_u = tid & 7;
    const int mr0 = (x_r0 < R) ? (m0 + x_r0) : (m0 + R - 1);
    const u32x4 *dn_p = reinterpret_cast<const u32x4 *>(a.dn_q + (long long)nt * K * 16);

    uint2 xv0{};
    u32x4 iv{};
    const int ir = tid >> 2, ik = (tid & 3) * 16;
    const bool load_inj = (do_inj && tid < 16);

    auto fetch64 = [&](int step) {
        const int koff = step * 64;
        xv0 = *gl(reinterpret_cast<const uint2 *>(a.x_q + (long long)mr0 * K + koff + x_u * 8));
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(
                a.dn_q + (long long)(LOW + ir) * K + koff + ik));
        }
    };
    auto stash64 = [&](int buf) {
        *reinterpret_cast<uint2 *>(&xs[buf][hc_swiz64_i8(x_r0, x_u)]) = xv0;
        if (load_inj) *reinterpret_cast<u32x4 *>(&inj[buf][ir * 64 + ik]) = iv;
    };

    hc_f32x8 acc[2] = { hc_f32x8{}, hc_f32x8{} };
    hc_f32x8 inj_acc[2] = { hc_f32x8{}, hc_f32x8{} };
    u32x4 pw0 = *gl(dn_p + 0 * 32 + lane);
    u32x4 pw1 = *gl(dn_p + 1 * 32 + lane);

    auto compute64 = [&](int buf, int step, hc_i32x8 (&d_blk)[2], hc_i32x8 (&d_inj)[2]) {
        const u32x4 cur0 = pw0, cur1 = pw1;
        if (step + 1 < N_KB * 2) {
            const int nk32 = (step + 1) * 2;
            pw0 = *gl(dn_p + (nk32 + 0) * 32 + lane);
            pw1 = *gl(dn_p + (nk32 + 1) * 32 + lane);
        }
        const hc_i32x2 wb[4] = {
            { (int)cur0[0], (int)cur0[1] }, { (int)cur0[2], (int)cur0[3] },
            { (int)cur1[0], (int)cur1[1] }, { (int)cur1[2], (int)cur1[3] },
        };
        const int mr_a = (wm_m < R) ? wm_m : 0;
        const int mr_b = (16 + wm_m < R) ? (16 + wm_m) : 0;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int u = 2 * kk + wm_h;
            const hc_i32x2 xa0 = *reinterpret_cast<const hc_i32x2 *>(&xs[buf][hc_swiz64_i8(mr_a, u)]);
            const hc_i32x2 xa1 = *reinterpret_cast<const hc_i32x2 *>(&xs[buf][hc_swiz64_i8(mr_b, u)]);
            d_blk[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb[kk], d_blk[0], false);
            d_blk[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb[kk], d_blk[1], false);
            if (has_inj) {
                const uint2 iraw = (wm_c < STREAMS)
                    ? *reinterpret_cast<const uint2 *>(&inj[buf][wm_c * 64 + kk * 16 + 8 * wm_h])
                    : make_uint2(0u, 0u);
                const hc_i32x2 wi = { (int)iraw.x, (int)iraw.y };
                d_inj[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wi, d_inj[0], false);
                d_inj[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wi, d_inj[1], false);
            }
        }
    };

    fetch64(0);
    stash64(0);
    __syncthreads();

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < N_KB; ++kb) {
        hc_i32x8 d_blk[2] = { hc_i32x8{}, hc_i32x8{} };
        hc_i32x8 d_inj[2] = { hc_i32x8{}, hc_i32x8{} };
        fetch64(kb * 2 + 1);
        const float my_xsc = (tid < 32 && tid < R) ? a.x_sc[(long long)(m0 + tid) * N_KB + kb] : 0.0f;
        compute64(0, kb * 2, d_blk, d_inj);
        stash64(1);
        if (tid < 32) xsc_s[tid] = my_xsc;
        __syncthreads();

        if (kb + 1 < N_KB) fetch64((kb + 1) * 2);
        compute64(1, kb * 2 + 1, d_blk, d_inj);
        const float wsc = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float xs0 = xsc_s[8 * wm_h + e];
            const float xs1 = xsc_s[16 + 8 * wm_h + e];
            acc[0][e] = fmaf((float)d_blk[0][e] * xs0, wsc, acc[0][e]);
            acc[1][e] = fmaf((float)d_blk[1][e] * xs1, wsc, acc[1][e]);
        }
        if (has_inj && wm_c < STREAMS) {
            const float isc = a.dn_sc[(long long)(LOW + wm_c) * N_KB + kb];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xs0 = xsc_s[8 * wm_h + e];
                const float xs1 = xsc_s[16 + 8 * wm_h + e];
                inj_acc[0][e] = fmaf((float)d_inj[0][e] * xs0, isc, inj_acc[0][e]);
                inj_acc[1][e] = fmaf((float)d_inj[1][e] * xs1, isc, inj_acc[1][e]);
            }
        }
        if (kb + 1 < N_KB) {
            stash64(0);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = mt * 16 + 8 * wm_h + e;
            const uint32_t b_me = (uint32_t)float_to_bf16(silu(round_k<2>(round_k<2>(acc[mt][e]) * 0.25f)));
            const uint32_t b_hi = __shfl_xor(b_me, 1, 32);
            if ((wm_c & 1) == 0 && r < R) {
                *reinterpret_cast<uint32_t *>(static_cast<uint16_t *>(a.act) + (long long)(m0 + r) * LOW + col0 + wm_c) =
                    b_me | (b_hi << 16u);
            }
        }
    }
    if (has_inj && wm_c < STREAMS && a.inj_out != nullptr) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = mt * 16 + 8 * wm_h + e;
                if (r < R) {
                    const float v_out = round_k<2>(round_k<2>(inj_acc[mt][e]) * 0.25f);
                    static_cast<uint16_t *>(a.inj_out)[(long long)(m0 + r) * STREAMS + wm_c] =
                        float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

/* Persistent 64-WG (16 x min(n_by,4)) BM=64, BN=128 native iu8 WMMA HC mix + coalesced dual-write AG. */
__global__ void __launch_bounds__(256)
q4_tp2_hc_mix_ag_prefill_k(
    const void *__restrict__ act, const int8_t *__restrict__ up_q,
    const float *__restrict__ up_sc, const void *__restrict__ x_streams,
    uint16_t *__restrict__ local_mixed, uint16_t *__restrict__ peer_mixed,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    int rows, uint32_t total_wgs
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = 8192, N_KB = 2;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int n_by = (rows + 63) >> 6;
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
    const int kb_q = lane >> 4;
    const int u16 = lane & 15;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) int8_t q[64][LOW];
            float sc[64][2];
        } act;
        __attribute__((aligned(16))) uint16_t out_s[64][128];
    } sm;

    for (int by = (int)blockIdx.y; by < n_by; by += (int)gridDim.y) {
        const int m0 = by * 64;
        const int R = min(64, rows - m0);
        for (int r = wave; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                static_cast<const uint16_t *>(act) + (long long)(m0 + r) * LOW + kb_q * 128 + u16 * 8));
            float af[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                af[2 * j + 0] = __uint_as_float((v[j] & 0xFFFFu) << 16u);
                af[2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
            }
            float amax = fmaxf(fmaxf(fmaxf(fabsf(af[0]), fabsf(af[1])), fmaxf(fabsf(af[2]), fabsf(af[3]))),
                               fmaxf(fmaxf(fabsf(af[4]), fabsf(af[5])), fmaxf(fabsf(af[6]), fabsf(af[7]))));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (u16 == 0) sm.act.sc[r][kb_q] = amax * (1.0f / 127.0f);
            const uint2 qv = make_uint2(
                hc_sp_pack4(af[0], af[1], af[2], af[3], inv),
                hc_sp_pack4(af[4], af[5], af[6], af[7], inv)
            );
            *reinterpret_cast<uint2 *>(&sm.act.q[r][kb_q * 128 + ((u16 ^ (r & 15)) * 8)]) = qv;
        }
        __syncthreads();

        const int xmask = by & 3;
        hc_f32x8 pair_a[2] = {hc_f32x8{}, hc_f32x8{}};
        hc_f32x8 pair_b[2] = {hc_f32x8{}, hc_f32x8{}};

#pragma clang loop unroll(disable)
        for (int s_i = 0; s_i < STREAMS; ++s_i) {
            const int s = s_i ^ xmask;
            hc_f32x8 ga[2] = {hc_f32x8{}, hc_f32x8{}};
            hc_f32x8 gb[2] = {hc_f32x8{}, hc_f32x8{}};
#pragma clang loop unroll(disable)
            for (int kb = 0; kb < N_KB; ++kb) {
                hc_i32x8 da[2] = {hc_i32x8{}, hc_i32x8{}};
                hc_i32x8 db[2] = {hc_i32x8{}, hc_i32x8{}};
                const int p0 = kb * 8;
                const long long off0 = (((long long)q * 16 + p0) * 65536) + ((long long)s * 32 + d_pair) * 512;
                u32x4 u_pf = *gl(reinterpret_cast<const u32x4 *>(up_q + off0) + lane);
#pragma unroll 2
                for (int pp = 0; pp < 8; ++pp) {
                    const int p = p0 + pp;
                    const u32x4 u = u_pf;
                    if (pp + 1 < 8) {
                        const long long offn = (((long long)q * 16 + p + 1) * 65536) + ((long long)s * 32 + d_pair) * 512;
                        u_pf = *gl(reinterpret_cast<const u32x4 *>(up_q + offn) + lane);
                    }
                    const hc_i32x2 wa = { (int)u[0], (int)u[1] };
                    const hc_i32x2 wb = { (int)u[2], (int)u[3] };
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rm = r_base + mt * 16 + wm_m;
                        const int mr = (rm < R) ? rm : 0;
                        const int u_sw = (pp * 2 + wm_h) ^ (mr & 15);
                        const hc_i32x2 xa = *reinterpret_cast<const hc_i32x2 *>(&sm.act.q[mr][kb * 128 + u_sw * 8]);
                        da[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da[mt], false);
                        db[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db[mt], false);
                    }
                }
                const float sc_a = up_sc[((long long)s * DIMS + d0_w + wm_c) * N_KB + kb];
                const float sc_b = up_sc[((long long)s * DIMS + d0_w + 16 + wm_c) * N_KB + kb];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rr = r_base + mt * 16 + 8 * wm_h + e;
                        const float asc = (rr < R) ? sm.act.sc[rr][kb] : 0.0f;
                        ga[mt][e] = fmaf((float)da[mt][e] * asc, sc_a, ga[mt][e]);
                        gb[mt][e] = fmaf((float)db[mt][e] * asc, sc_b, gb[mt][e]);
                    }
                }
            }
            const uint16_t *h_s = static_cast<const uint16_t *>(x_streams) + (long long)s * DIMS + d0_w;
            q4_hc_sp_i16x8 xta[2], xtb[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rloc_tr = min(r_base + mt * 16 + 8 * wm_h + vj, R - 1);
                const uint16_t *hr = h_s + (long long)(m0 + rloc_tr) * K + 8 * cg;
                xta[mt] = __builtin_amdgcn_global_load_tr_b128_v8i16(
                    (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)hr);
                xtb[mt] = __builtin_amdgcn_global_load_tr_b128_v8i16(
                    (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)(hr + 16));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint16_t ua = static_cast<uint16_t>(xta[mt][e]);
                    const uint16_t ub = static_cast<uint16_t>(xtb[mt][e]);
                    pair_a[mt][e] += round_k<2>(round_k<2>(sigmoid(round_k<2>(ga[mt][e]))) * hc_fuse_from_u16<2>(ua));
                    pair_b[mt][e] += round_k<2>(round_k<2>(sigmoid(round_k<2>(gb[mt][e]))) * hc_fuse_from_u16<2>(ub));
                }
            }
        }

        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r_base + mt * 16 + 8 * wm_h + e;
                if (r < R) {
                    sm.out_s[r][dp_loc * 32 + wm_c]      = hc_fuse_to_u16<2>(pair_a[mt][e] * 0.25f);
                    sm.out_s[r][dp_loc * 32 + 16 + wm_c] = hc_fuse_to_u16<2>(pair_b[mt][e] * 0.25f);
                }
            }
        }
        __syncthreads();
        const int st_r0 = tid >> 4;
        const int st_c8 = (tid & 15) * 8;
        if (peer_mixed != nullptr) {
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const uint4 v = *reinterpret_cast<const uint4 *>(&sm.out_s[rr][st_c8]);
                *reinterpret_cast<uint4 *>(peer_mixed + (long long)(m0 + rr) * DIMS + bx * 128 + st_c8) = v;
            }
        }
#pragma unroll
        for (int rr = st_r0; rr < R; rr += 16) {
            const uint4 v = *reinterpret_cast<const uint4 *>(&sm.out_s[rr][st_c8]);
            *reinterpret_cast<uint4 *>(local_mixed + (long long)(m0 + rr) * DIMS + bx * 128 + st_c8) = v;
        }
        if (by + (int)gridDim.y < n_by) __syncthreads();
    }

    if (peer_mixed != nullptr) {
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                dev_block_done + 3u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == total_wgs - 1u) {
                __scoped_atomic_store_n(dev_block_done + 3u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                const uint32_t ep = __scoped_atomic_load_n(dev_epoch + 36u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
                __scoped_atomic_store_n(dev_epoch + 36u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(peer_flag + 48u, ep, __ATOMIC_RELEASE);
                while (__atomic_load_n(local_flag + 48u, __ATOMIC_ACQUIRE) < ep) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
    }
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams;
    (void)local_mixed; (void)peer_mixed; (void)peer_flag; (void)local_flag;
    (void)dev_epoch; (void)dev_block_done; (void)rows; (void)total_wgs;
    __builtin_trap();
#endif
}

/* Multi-block coalesced uint4 Rank-0 -> Rank-1 P2P BF16 broadcast for prefill d_ple_emb. */
__global__ void __launch_bounds__(256)
q4_tp2_bcast_bf16_large_k(
    const uint16_t *__restrict__ src_bf16, uint16_t *__restrict__ dst_bf16,
    uint16_t *__restrict__ peer_recv_base, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    uint32_t rank, size_t slot_u16, size_t n_u16
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u16;
    const size_t n8 = n_u16 >> 3u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (rank == 0u) {
        uint4 *__restrict__ p_dst = reinterpret_cast<uint4 *>(peer_recv_base + off);
        const uint4 *__restrict__ l_src = reinterpret_cast<const uint4 *>(src_bf16);
        for (size_t i = tid; i < n8; i += stride) p_dst[i] = l_src[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == gridDim.x - 1u) {
                __scoped_atomic_store_n(dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            }
        }
    } else {
        if (threadIdx.x == 0u) {
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        const uint4 *__restrict__ l_rcv = reinterpret_cast<const uint4 *>(local_recv_base + off);
        uint4 *__restrict__ l_dst = reinterpret_cast<uint4 *>(dst_bf16);
        for (size_t i = tid; i < n8; i += stride) l_dst[i] = l_rcv[i];
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == gridDim.x - 1u) {
                __scoped_atomic_store_n(dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
}

} /* anonymous namespace */

#include "q4_tp2_hc_planar.hpp"

void q4_tp2_sp_hc_planar_init(
    const uint16_t *h_interleaved, uint16_t *h_planar, float *rinv,
    uint32_t half_M, float eps, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    q4_tp2_interleaved_to_planar_rinv_k<<<dim3(4u, half_M, 1u), 256u, 0, stream>>>(
        h_interleaved, h_planar, rinv, half_M, h_ss, eps
    );
}

void q4_tp2_sp_hc_planar_1row_final(
    const float *local_last_f32, const uint16_t *local_recv_base, const uint32_t *dev_epoch,
    size_t slot_u16, uint32_t lr, uint32_t half_M, const uint16_t *h_planar, const uint16_t *inj_sp,
    const float *scale, uint16_t *x_out, uint32_t rank, float eps, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    q4_tp2_rs_inject_planar_1row_to_xnorm_k<<<dim3(4u, 1u, 1u), 256u, 0, stream>>>(
        local_last_f32, local_recv_base, dev_epoch, slot_u16, lr,
        h_planar, inj_sp, scale, x_out, rank, h_ss, eps
    );
}

static uint8_t *q4_tp2_get_ag_tmp(size_t need_bytes) {
    static uint8_t *buf[8] = {};
    static size_t cap[8] = {};
    static std::mutex mu;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return nullptr;
    if (cap[dev] < need_bytes) {
        std::lock_guard<std::mutex> lk(mu);
        if (cap[dev] < need_bytes) {
            if (buf[dev] != nullptr) (void)hipFree(buf[dev]);
            buf[dev] = nullptr; cap[dev] = 0u;
            size_t alloc = (need_bytes < (6u * 1024u * 1024u)) ? (6u * 1024u * 1024u) : need_bytes;
            if (hipMalloc((void **)&buf[dev], alloc) == hipSuccess) cap[dev] = alloc;
        }
    }
    return buf[dev];
}

void q4_tp2_sp_hc_planar_step(
    const float *local_my_half, const uint16_t *local_recv_base,
    uint16_t *h_planar, float *rinv, const float *hc_norm,
    const Q4W10HcWeights *w, const uint16_t *inj_in, void *inj_out,
    int8_t *act_q, float *act_sc,
    uint16_t *local_mixed, uint16_t *peer_mixed,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t half_M, float eps, int do_inject, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    constexpr uint32_t kStripe = 2048u;
    for (uint32_t m0 = 0u; m0 < half_M; m0 += kStripe) {
        const uint32_t mc = (half_M - m0 < kStripe) ? (half_M - m0) : kStripe;
        const int is_last = (m0 + mc >= half_M) ? 1 : 0;
        if (do_inject) {
            q4_tp2_rs_inject_planar_rinv_k<<<dim3(1u, mc, 1u), 256u, 0, stream>>>(
                local_my_half, local_recv_base, dev_epoch, slot_u16,
                h_planar, inj_in, rinv, rank, m0, mc, h_ss, eps
            );
        }
        if (mc <= 1280u) {
            q4_tp2_hc_gates_i8_planar_k<1><<<dim3(1u, (mc + 15u) >> 4u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
                (int)m0, (int)mc, (int)w->n_down, h_ss
            );
        } else {
            q4_tp2_hc_gates_i8_planar_k<2><<<dim3(1u, (mc + 31u) >> 5u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
                (int)m0, (int)mc, (int)w->n_down, h_ss
            );
        }
        uint32_t gy = (mc + 63u) >> 6u;
        if (gy > 4u) gy = 4u;
        q4_tp2_hc_mix_ag_planar_k<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
            act_q, act_sc, w->up_q, w->up_sc, h_planar, rinv, hc_norm,
            local_mixed, peer_mixed, peer_flag, local_flag, dev_epoch, dev_block_done,
            (int)m0, (int)mc, half_M, h_ss, 16u * gy, is_last
        );
    }
    if (peer_mixed != nullptr && half_M > 0u) {
        const uint32_t r_split = (half_M * 5u + 7u) >> 3u;
        uint8_t *ag_tmp = q4_tp2_get_ag_tmp((size_t)r_split * 2560u + 4096u);
        uint16_t *peer_buf = (rank == 0u) ? (local_mixed + (size_t)half_M * 2048u)
                                          : (local_mixed - (size_t)half_M * 2048u);
        q4_tp2_ag_unpack_hi_save_lo_k<<<dim3(1u, half_M, 1u), 256u, 0, stream>>>(peer_buf, ag_tmp, half_M, r_split);
        q4_tp2_ag_unpack_lo_k<<<dim3(1u, r_split, 1u), 256u, 0, stream>>>(peer_buf, ag_tmp, r_split);
    }
}

void q4_tp2_bcast_bf16_large(
    const uint16_t *src_bf16, uint16_t *dst_bf16,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, size_t n_u16, hipStream_t stream
) {
    uint32_t blocks = (uint32_t)(((n_u16 >> 3u) + 255u) / 256u);
    if (blocks > 32u) blocks = 32u;
    if (blocks == 0u) blocks = 1u;
    q4_tp2_bcast_bf16_large_k<<<blocks, 256u, 0, stream>>>(
        src_bf16, dst_bf16, peer_recv_base, local_recv_base,
        peer_flag, local_flag, dev_epoch, dev_block_done, rank, slot_u16, n_u16
    );
}

void q4_tp2_hc_gates_mix_ag_prefill(
    const void *x_norm, const int8_t *x_q, const float *x_sc,
    const Q4W10HcWeights *w, void *act, void *inj_out,
    uint16_t *local_mixed, uint16_t *peer_mixed,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rows, hipStream_t stream
) {
    Q4HcSpGatesIu8Args ga{};
    ga.x_q = x_q; ga.x_sc = x_sc; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
    ga.act = act; ga.inj_out = inj_out;
    ga.rows = (int)rows; ga.n_down = (int)w->n_down;
    q4_tp2_hc_gates_prefill_bm32_iu8_k<<<dim3(2u, (rows + 31u) >> 5u, 1u), 256u, 0, stream>>>(ga);
    uint32_t gy = (rows + 63u) >> 6u;
    if (gy > 4u) gy = 4u;
    q4_tp2_hc_mix_ag_prefill_k<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
        act, w->up_q, w->up_sc, x_norm, local_mixed, peer_mixed,
        peer_flag, local_flag, dev_epoch, dev_block_done, (int)rows, 16u * gy
    );
}
