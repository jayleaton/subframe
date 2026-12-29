/*
 * q4_tp2_w10_hc_sp.hip — TP=2 Sequence-Parallel Prefill HC Kernels on gfx1201:
 *   - BM=32, BN=128 full-CU gates prefill (64 WGs at rows=1024, L2-cached dn_q, 2x x_norm reads)
 *   - BM=64, BN=128 fused mix + zero-copy dual-write PCIe AllGather (L2-cached up_q + last-WG sync)
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/plain.hpp"

namespace {

typedef short q4_hc_sp_i16x8 __attribute__((ext_vector_type(8)));

struct Q4HcSpGatesArgs {
    const void *x;
    const int8_t *dn_q;
    const float *dn_sc;
    void *act;
    void *inj_out;
    int rows;
    int n_down;
};

#if TF_DEVICE_WMMA_GFX12
using hc_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using hc_f32x8  = float  __attribute__((ext_vector_type(8)));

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
__device__ __forceinline__ hc_bf16x8 hc_i8x8_to_bf16x8(uint2 w) {
    uint32_t out[4];
    const uint32_t words[2] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u};
    constexpr uint32_t BIAS_HI = 0x00004b00u;
    constexpr float SUB = -8388736.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const float f0 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040600u)) + SUB;
        const float f1 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040601u)) + SUB;
        const float f2 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040602u)) + SUB;
        const float f3 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040603u)) + SUB;
        out[2 * j + 0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        out[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return *reinterpret_cast<const hc_bf16x8 *>(out);
}
__device__ __forceinline__ int hc_swiz64(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }
#endif

/* Full-CU BM=32, BN=128 (8 waves, 256T, grid=(2, rows/32) -> 64 WGs at rows=1024):
 * 2x fewer i8->bf16 VALU dequants & 2x less dn_q L2 traffic vs BM=16, 32 VGPRs, pipelined dn_q! */
__global__ void __launch_bounds__(256)
q4_tp2_hc_gates_prefill_bm32_k(const Q4HcSpGatesArgs a) {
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

    __shared__ __attribute__((aligned(16))) uint16_t xs[2][32 * 64];
    __shared__ __attribute__((aligned(16))) int8_t   inj[2][256];

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int x_r0 = tid >> 3, x_u = tid & 7;
    const int mr0 = (x_r0 < R) ? (m0 + x_r0) : (m0 + R - 1);
    const u32x4 *dn_p = reinterpret_cast<const u32x4 *>(a.dn_q + (long long)nt * K * 16);

    u32x4 xv0{}, iv{};
    const int ir = tid >> 2, ik = (tid & 3) * 16;
    const bool load_inj = (do_inj && tid < 16);

    auto fetch64 = [&](int step) {
        const int koff = step * 64;
        xv0 = *gl(reinterpret_cast<const u32x4 *>(
            static_cast<const uint16_t *>(a.x) + (long long)mr0 * K + koff + x_u * 8));
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(
                a.dn_q + (long long)(LOW + ir) * K + koff + ik));
        }
    };
    auto stash64 = [&](int buf) {
        *reinterpret_cast<u32x4 *>(&xs[buf][hc_swiz64(x_r0, x_u)]) = xv0;
        if (load_inj) *reinterpret_cast<u32x4 *>(&inj[buf][ir * 64 + ik]) = iv;
    };

    hc_f32x8 acc[2] = { hc_f32x8{}, hc_f32x8{} };
    hc_f32x8 inj_acc[2] = { hc_f32x8{}, hc_f32x8{} };
    u32x4 pw0 = *gl(dn_p + 0 * 32 + lane);
    u32x4 pw1 = *gl(dn_p + 1 * 32 + lane);

    auto compute64 = [&](int buf, int step, hc_f32x8 (&d_blk)[2], hc_f32x8 (&d_inj)[2]) {
        const u32x4 cur0 = pw0, cur1 = pw1;
        if (step + 1 < N_KB * 2) {
            const int nk32 = (step + 1) * 2;
            pw0 = *gl(dn_p + (nk32 + 0) * 32 + lane);
            pw1 = *gl(dn_p + (nk32 + 1) * 32 + lane);
        }
        const hc_bf16x8 wb[4] = {
            hc_i8x8_to_bf16x8(make_uint2(cur0[0], cur0[1])),
            hc_i8x8_to_bf16x8(make_uint2(cur0[2], cur0[3])),
            hc_i8x8_to_bf16x8(make_uint2(cur1[0], cur1[1])),
            hc_i8x8_to_bf16x8(make_uint2(cur1[2], cur1[3])),
        };
        const int mr_a = (wm_m < R) ? wm_m : 0;
        const int mr_b = (16 + wm_m < R) ? (16 + wm_m) : 0;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int u = 2 * kk + wm_h;
            const hc_bf16x8 xa0 = *reinterpret_cast<const hc_bf16x8 *>(&xs[buf][hc_swiz64(mr_a, u)]);
            const hc_bf16x8 xa1 = *reinterpret_cast<const hc_bf16x8 *>(&xs[buf][hc_swiz64(mr_b, u)]);
            d_blk[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa0, wb[kk], d_blk[0]);
            d_blk[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa1, wb[kk], d_blk[1]);
            if (has_inj) {
                const uint2 iraw = (wm_c < STREAMS)
                    ? *reinterpret_cast<const uint2 *>(&inj[buf][wm_c * 64 + kk * 16 + 8 * wm_h])
                    : make_uint2(0u, 0u);
                const hc_bf16x8 wi = hc_i8x8_to_bf16x8(iraw);
                d_inj[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa0, wi, d_inj[0]);
                d_inj[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa1, wi, d_inj[1]);
            }
        }
    };

    fetch64(0);
    stash64(0);
    __syncthreads();

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < N_KB; ++kb) {
        hc_f32x8 d_blk[2] = { hc_f32x8{}, hc_f32x8{} };
        hc_f32x8 d_inj[2] = { hc_f32x8{}, hc_f32x8{} };
        fetch64(kb * 2 + 1);
        compute64(0, kb * 2, d_blk, d_inj);
        stash64(1);
        __syncthreads();

        if (kb + 1 < N_KB) fetch64((kb + 1) * 2);
        compute64(1, kb * 2 + 1, d_blk, d_inj);
        const float wsc = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[0][e] = fmaf(d_blk[0][e], wsc, acc[0][e]);
            acc[1][e] = fmaf(d_blk[1][e], wsc, acc[1][e]);
        }
        if (has_inj && wm_c < STREAMS) {
            const float isc = a.dn_sc[(long long)(LOW + wm_c) * N_KB + kb];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                inj_acc[0][e] = fmaf(d_inj[0][e], isc, inj_acc[0][e]);
                inj_acc[1][e] = fmaf(d_inj[1][e], isc, inj_acc[1][e]);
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

/* Persistent 64-WG (16 x min(n_by,4)) BM=64, BN=128 HC mix + coalesced uint4 dual-write AG. */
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
    const int a_r0 = tid >> 5;
    const int a_u  = tid & 31;

    __shared__ __attribute__((aligned(16))) uint16_t act_s[64][LOW];

    for (int by = (int)blockIdx.y; by < n_by; by += (int)gridDim.y) {
        const int m0 = by * 64;
        const int R = min(64, rows - m0);
        for (int r = a_r0; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                static_cast<const uint16_t *>(act) + (long long)(m0 + r) * LOW + a_u * 8));
            *reinterpret_cast<u32x4 *>(&act_s[r][a_u * 8]) = v;
        }
        __syncthreads();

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

        /* Stage 64x128 BF16 tile through LDS (reusing act_s) for 256B-coalesced PCIe bursts! */
        __syncthreads();
        uint16_t (*out_s)[128] = reinterpret_cast<uint16_t (*)[128]>(act_s);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r_base + mt * 16 + 8 * wm_h + e;
                if (r < R) {
                    out_s[r][dp_loc * 32 + wm_c]      = hc_fuse_to_u16<2>((pair0_a[mt][e] + pair1_a[mt][e]) * 0.25f);
                    out_s[r][dp_loc * 32 + 16 + wm_c] = hc_fuse_to_u16<2>((pair0_b[mt][e] + pair1_b[mt][e]) * 0.25f);
                }
            }
        }
        __syncthreads();
        const int st_r0 = tid >> 4;
        const int st_c8 = (tid & 15) * 8;
        if (peer_mixed != nullptr) {
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const uint4 v = *reinterpret_cast<const uint4 *>(&out_s[rr][st_c8]);
                *reinterpret_cast<uint4 *>(peer_mixed + (long long)(m0 + rr) * DIMS + bx * 128 + st_c8) = v;
            }
        }
#pragma unroll
        for (int rr = st_r0; rr < R; rr += 16) {
            const uint4 v = *reinterpret_cast<const uint4 *>(&out_s[rr][st_c8]);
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
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out,
    uint16_t *local_mixed, uint16_t *peer_mixed,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rows, hipStream_t stream
) {
    Q4HcSpGatesArgs ga{};
    ga.x = x_norm; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
    ga.act = act; ga.inj_out = inj_out;
    ga.rows = (int)rows; ga.n_down = (int)w->n_down;
    q4_tp2_hc_gates_prefill_bm32_k<<<dim3(2u, (rows + 31u) >> 5u, 1u), 256u, 0, stream>>>(ga);
    uint32_t gy = (rows + 63u) >> 6u;
    if (gy > 4u) gy = 4u;
    q4_tp2_hc_mix_ag_prefill_k<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
        act, w->up_q, w->up_sc, x_norm, local_mixed, peer_mixed,
        peer_flag, local_flag, dev_epoch, dev_block_done, (int)rows, 16u * gy
    );
}
