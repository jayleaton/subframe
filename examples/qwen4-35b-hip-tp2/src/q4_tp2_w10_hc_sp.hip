/*
 * q4_tp2_w10_hc_sp.hip — Lossless TP=2 Sequence-Parallel Prefill HC Kernels on gfx1201 (FP16 WMMA):
 *   - BM=32, BN=128 full-CU native FP16 WMMA gates prefill (9 KiB LDS, exact BF16 act/inj)
 *   - BM=64, BN=128 native FP16 WMMA mix + zero-copy dual-write exact BF16 PCIe AllGather (32 KiB LDS)
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/plain.hpp"

namespace {

typedef short q4_hc_sp_i16x8 __attribute__((ext_vector_type(8)));

struct Q4HcSpGatesF16Args {
    const uint16_t *x_norm;
    const uint16_t *dn_f16;
    void           *act;
    void           *inj_out;
    int             rows;
    int             n_down;
};

#if TF_DEVICE_WMMA_GFX12
using hc_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using hc_f32x8 = float __attribute__((ext_vector_type(8)));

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
__device__ __forceinline__ tf_exl3::u32x4 hc_sp_bf16_u4_to_f16_u4(tf_exl3::u32x4 raw) {
    auto cvt2 = [](uint32_t p) -> uint32_t {
        const float f0 = __uint_as_float((p & 0xFFFFu) << 16u);
        const float f1 = __uint_as_float(p & 0xFFFF0000u);
        const __half2 h = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<const uint32_t *>(&h);
    };
    return tf_exl3::u32x4{ cvt2(raw[0]), cvt2(raw[1]), cvt2(raw[2]), cvt2(raw[3]) };
}
__device__ __forceinline__ int hc_swiz64_f16(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) * 8); }
__device__ __forceinline__ int hc_swiz256_f16(int r, int c8) { return r * 256 + ((c8 ^ (r & 15)) * 8); }
#endif

/* Full-CU BM=32, BN=128 native GFX12 FP16 WMMA gates prefill (9 KiB LDS, exact BF16 act/inj). */
__global__ void __launch_bounds__(256)
q4_tp2_hc_gates_prefill_bm32_f16_k(const Q4HcSpGatesF16Args a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int STREAMS = 4, LOW = 256, K = 8192, N_STEPS = 128;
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
    __shared__ __attribute__((aligned(16))) uint16_t inj[2][4 * 64];

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int x_r0 = tid >> 3, x_c8 = tid & 7;
    const int mr0 = (x_r0 < R) ? (m0 + x_r0) : (m0 + R - 1);
    const u32x4 *dn_p = reinterpret_cast<const u32x4 *>(a.dn_f16) + (long long)nt * 512 * 32;

    u32x4 xv0{}, iv{};
    const int ir = tid >> 3, ic8 = tid & 7;
    const bool load_inj = (do_inj && tid < 32);

    auto fetch64 = [&](int step) {
        const int koff = step * 64;
        xv0 = *gl(reinterpret_cast<const u32x4 *>(a.x_norm + (long long)mr0 * K + koff + x_c8 * 8));
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(
                a.dn_f16 + (long long)(LOW + ir) * K + koff + ic8 * 8));
        }
    };
    auto stash64 = [&](int buf) {
        *reinterpret_cast<u32x4 *>(&xs[buf][hc_swiz64_f16(x_r0, x_c8)]) = hc_sp_bf16_u4_to_f16_u4(xv0);
        if (load_inj) *reinterpret_cast<u32x4 *>(&inj[buf][ir * 64 + ic8 * 8]) = iv;
    };

    hc_f32x8 acc[2] = { hc_f32x8{}, hc_f32x8{} };
    hc_f32x8 inj_acc[2] = { hc_f32x8{}, hc_f32x8{} };
    u32x4 pw = *gl(dn_p + lane);
    const int mr_a = (wm_m < R) ? wm_m : 0;
    const int mr_b = (16 + wm_m < R) ? (16 + wm_m) : 0;

    auto compute64 = [&](int buf, int step) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const u32x4 cur = pw;
            const int nxt_k16 = step * 4 + kk + 1;
            if (nxt_k16 < 512) pw = *gl(dn_p + (long long)nxt_k16 * 32 + lane);
            const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, cur);
            const int c8 = 2 * kk + wm_h;
            const hc_f16x8 xa0 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&xs[buf][hc_swiz64_f16(mr_a, c8)]));
            const hc_f16x8 xa1 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&xs[buf][hc_swiz64_f16(mr_b, c8)]));
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb, acc[1]);
            if (has_inj) {
                const hc_f16x8 wi = (wm_c < STREAMS)
                    ? __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&inj[buf][wm_c * 64 + c8 * 8]))
                    : hc_f16x8{};
                inj_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wi, inj_acc[0]);
                inj_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wi, inj_acc[1]);
            }
        }
    };

    fetch64(0);
    stash64(0);
    __syncthreads();

#pragma clang loop unroll(disable)
    for (int step = 0; step < N_STEPS; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < N_STEPS) fetch64(step + 1);
        compute64(cur, step);
        if (step + 1 < N_STEPS) {
            stash64(nxt);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = mt * 16 + 8 * wm_h + e;
            const uint32_t b_me = (uint32_t)float_to_bf16(silu(acc[mt][e] * 0.25f));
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
                    const float v_out = inj_acc[mt][e] * 0.25f;
                    static_cast<uint16_t *>(a.inj_out)[(long long)(m0 + r) * STREAMS + wm_c] =
                        float_to_bf16(2.f * sigmoid(v_out));
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

/* Persistent 64-WG (16 x min(n_by,4)) BM=64, BN=128 native FP16 WMMA HC mix + exact BF16 dual-write AG. */
__global__ void __launch_bounds__(256)
q4_tp2_hc_mix_ag_prefill_f16_k(
    const void *__restrict__ act, const uint16_t *__restrict__ up_f16,
    const void *__restrict__ x_streams,
    uint16_t *__restrict__ local_mixed, uint16_t *__restrict__ peer_mixed,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    int rows, uint32_t total_wgs
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = 8192;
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
    const u32x4 *up_u4 = reinterpret_cast<const u32x4 *>(up_f16);

    __shared__ union {
        __attribute__((aligned(16))) uint16_t act_h[64 * LOW];
        __attribute__((aligned(16))) uint16_t out_s[64][136];
    } sm;

    for (int by = (int)blockIdx.y; by < n_by; by += (int)gridDim.y) {
        const int m0 = by * 64;
        const int R = min(64, rows - m0);
        for (int r = wave; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                static_cast<const uint16_t *>(act) + (long long)(m0 + r) * LOW + lane * 8));
            *reinterpret_cast<u32x4 *>(&sm.act_h[hc_swiz256_f16(r, lane)]) = hc_sp_bf16_u4_to_f16_u4(v);
        }
        __syncthreads();

        const int xmask = by & 3;
        hc_f32x8 pair_a[2] = {hc_f32x8{}, hc_f32x8{}};
        hc_f32x8 pair_b[2] = {hc_f32x8{}, hc_f32x8{}};
        const int mr0 = (r_base + wm_m < R) ? (r_base + wm_m) : 0;
        const int mr1 = (r_base + 16 + wm_m < R) ? (r_base + 16 + wm_m) : 0;

#pragma clang loop unroll(disable)
        for (int s_i = 0; s_i < STREAMS; ++s_i) {
            const int s = s_i ^ xmask;
            hc_f32x8 ga[2] = {hc_f32x8{}, hc_f32x8{}};
            hc_f32x8 gb[2] = {hc_f32x8{}, hc_f32x8{}};
            const long long s_dp = (long long)s * 32 + d_pair;
            long long off0 = ((long long)(q * 16) * 128 + s_dp) * 64;
            u32x4 ua_pf = *gl(up_u4 + off0 + lane);
            u32x4 ub_pf = *gl(up_u4 + off0 + 32 + lane);
#pragma unroll 2
            for (int p = 0; p < 16; ++p) {
                const u32x4 ua = ua_pf, ub = ub_pf;
                if (p + 1 < 16) {
                    const long long offn = ((long long)(q * 16 + p + 1) * 128 + s_dp) * 64;
                    ua_pf = *gl(up_u4 + offn + lane);
                    ub_pf = *gl(up_u4 + offn + 32 + lane);
                }
                const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, ua);
                const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, ub);
                const int c8 = p * 2 + wm_h;
                const hc_f16x8 xa0 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.act_h[hc_swiz256_f16(mr0, c8)]));
                const hc_f16x8 xa1 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.act_h[hc_swiz256_f16(mr1, c8)]));
                ga[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wa, ga[0]);
                gb[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb, gb[0]);
                ga[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wa, ga[1]);
                gb[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb, gb[1]);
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
                    pair_a[mt][e] = fmaf(sigmoid(ga[mt][e]), hc_fuse_from_u16<2>(ua), pair_a[mt][e]);
                    pair_b[mt][e] = fmaf(sigmoid(gb[mt][e]), hc_fuse_from_u16<2>(ub), pair_b[mt][e]);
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
    (void)act; (void)up_f16; (void)x_streams;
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
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        typedef uint32_t u32x4_nt __attribute__((ext_vector_type(4)));
        const u32x4_nt *__restrict__ l_rcv = reinterpret_cast<const u32x4_nt *>(local_recv_base + off);
        u32x4_nt *__restrict__ l_dst = reinterpret_cast<u32x4_nt *>(dst_bf16);
        for (size_t i = tid; i < n8; i += stride) l_dst[i] = __builtin_nontemporal_load(l_rcv + i);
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
#include "q4_tp2_p13_pf_hc.hpp"
#include "q4_tp2_ple_sp.hpp"
#include "q4_tp2_prefill_hc_pipe.hpp"
#include "q4_tp2_prefill_router.hpp"
#include "q4_tp2_prefill_moe_sp.hpp"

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
    Q4HcSpGatesF16Args ga{};
    ga.x_norm = static_cast<const uint16_t *>(x_norm);
    ga.dn_f16 = reinterpret_cast<const uint16_t *>(w->dn_q);
    ga.act = act; ga.inj_out = inj_out;
    ga.rows = (int)rows; ga.n_down = (int)w->n_down;
    q4_tp2_hc_gates_prefill_bm32_f16_k<<<dim3(2u, (rows + 31u) >> 5u, 1u), 256u, 0, stream>>>(ga);
    uint32_t gy = (rows + 63u) >> 6u;
    if (gy > 4u) gy = 4u;
    q4_tp2_hc_mix_ag_prefill_f16_k<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
        act, reinterpret_cast<const uint16_t *>(w->up_q), x_norm, local_mixed, peer_mixed,
        peer_flag, local_flag, dev_epoch, dev_block_done, (int)rows, 16u * gy
    );
}

/* Lossless redirects for shared TP=1 fallback declarations in q4_w10_api.hpp. */
void q4_w10_moe_router_prefill(
    const void *x_bf16, const void *router257_w, int w_is_f16,
    uint32_t *top_ids, float *top_w, float *sh_raw,
    uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride,
    hipStream_t stream
) {
    (void)w_is_f16;
    q4_tp2_moe_router_f16_wmma(x_bf16, router257_w, top_ids, top_w, sh_raw, M, K, experts, top_k, wts_stride, stream);
}

void q4_w10_w4a8_moe_prefill(
    const void *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate,
    uint32_t wts_stride,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes, uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves,
    void *out, int out_is_f32,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream,
    Q4W10ShW128Fn sh_w128_fn, const void *sh_w128_ctx
) {
    (void)wts_stride; (void)hc_h; (void)hc_inj; (void)hc_part_sq;
    (void)h_row_stride; (void)h_stream_stride; (void)sh_w128_fn; (void)sh_w128_ctx;
    (void)q4_tp2_moe_prefill_lossless(
        x_bf16, nullptr, const_cast<uint32_t *>(top_ids), const_cast<float *>(top_w),
        const_cast<float *>(sh_gate),
        exp_g_tr, exp_g_suh, exp_g_svh, exp_u_tr, exp_u_suh, exp_u_svh, exp_d_tr, exp_d_suh, exp_d_svh,
        gu_stride_bytes, dn_stride_bytes, gu_halves, dn_halves,
        sh_g_tr, sh_g_suh, sh_g_svh, sh_u_tr, sh_u_suh, sh_u_svh, sh_d_tr, sh_d_suh, sh_d_svh,
        sh_gu_halves, sh_dn_halves, out, out_is_f32, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u,
        M, D, inter_local, experts, sc, stream);
}
