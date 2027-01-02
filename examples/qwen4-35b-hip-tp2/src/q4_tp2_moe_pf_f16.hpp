/*
 * q4_tp2_moe_pf_f16.hpp — Lossless GFX12 Native FP16 WMMA MoE Prefill Kernels (M > 64):
 *   1. q4_tp2_moe_gu_f16_k<K2>: Fused on-the-fly BF16->suh->FWHT128->FP16 + EXL3 Gate/Up (BM=64, BN=256, 0 xg_h/xu_h HBM!)
 *   2. q4_tp2_moe_silu_rot_f16_k: Exact FP32 SwiGLU + suh_d + FWHT128 -> FP16 xd_h
 *   3. q4_tp2_moe_down_yexp_f16_k<K2>: Native FP16 WMMA EXL3 Down -> non-atomic BF16 y_exp slab
 *   4. q4_tp2_moe_gather_combine_f32_k<DO_RS, OUT_F32>: Exact FP32 8-expert + shared combine (+ optional FP32 P2P RS)
 *   5. q4_tp2_sh_swiglu_bf16_k: Exact FP32 SwiGLU for EXL3-8bit shared expert prefill
 * Included by q4_tp2_prefill_moe_sp.hpp.
 */
#ifndef Q4_TP2_MOE_PF_F16_HPP
#define Q4_TP2_MOE_PF_F16_HPP

#include "exl3/exl3_f16_wide.hpp"

namespace {

constexpr int kTp2MoePfBM = 64;

struct Q4Tp2MoeGuF16Args {
    const uint16_t *x_bf16;
    const int      *members;
    const int      *items;
    const int      *item_count;
    const uint32_t *tg_base;
    const uint32_t *tu_base;
    const __half   *suh_g;
    const __half   *suh_u;
    const __half   *svh_g;
    const __half   *svh_u;
    uint16_t       *g_out;
    uint16_t       *u_out;
    long long       stride_e;
    long long       stride_k;
    long long       stride_nb;
    int             K, N;
};

struct Q4Tp2MoeDnF16Args {
    const __half   *xd_h;
    const int      *items;
    const int      *item_count;
    const uint32_t *td_base;
    const __half   *svh_d;
    uint16_t       *y_exp;
    long long       stride_e;
    long long       stride_k;
    long long       stride_nb;
    int             K, D, pairs, nb0;
};

#if TF_DEVICE_WMMA_GFX12
static __device__ __forceinline__ int q4_mpf_swiz128(int r, int c8) {
    return r * 128 + ((c8 ^ (r & 7)) * 8);
}

static __device__ __forceinline__ void q4_mpf_load4_bf16(const uint16_t *p, long long off, float (&o)[4]) {
    const uint2 u = *tf::exl3::gl(reinterpret_cast<const uint2 *>(p + off));
    o[0] = __uint_as_float((u.x & 0xFFFFu) << 16u);
    o[1] = __uint_as_float(u.x & 0xFFFF0000u);
    o[2] = __uint_as_float((u.y & 0xFFFFu) << 16u);
    o[3] = __uint_as_float(u.y & 0xFFFF0000u);
}

static __device__ __forceinline__ uint16_t q4_mpf_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static __device__ __forceinline__ void q4_mpf_store4_bf16_nt(uint16_t *p, long long off, const float (&o)[4]) {
    const uint32_t lo = static_cast<uint32_t>(q4_mpf_f32_to_bf16(o[0]))
                      | (static_cast<uint32_t>(q4_mpf_f32_to_bf16(o[1])) << 16u);
    const uint32_t hi = static_cast<uint32_t>(q4_mpf_f32_to_bf16(o[2]))
                      | (static_cast<uint32_t>(q4_mpf_f32_to_bf16(o[3])) << 16u);
    __builtin_nontemporal_store(tf::exl3::u32x2{lo, hi}, reinterpret_cast<tf::exl3::u32x2 *>(p + off));
}
#endif

/* Fused on-the-fly BF16->suh->FWHT128->FP16 + EXL3 Gate/Up (BM=64, BN=256, 256T, 18 KiB LDS, 0 spills). */
template <int K2>
static __device__ __forceinline__ void q4_tp2_moe_gu_f16_body(const Q4Tp2MoeGuF16Args &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    constexpr int TW = 4 * K2;
    const int n_nb = a.N >> 7;
    const int n_pairs = (n_nb + 1) >> 1;
    const int bx = static_cast<int>(blockIdx.x);
    const int mat = (bx >= n_pairs) ? 1 : 0;
    const int nb0 = (bx - mat * n_pairs) * 2;
    const int nb1 = (nb0 + 1 < n_nb) ? (nb0 + 1) : nb0;
    const bool has_nb1 = (nb0 + 1 < n_nb);

    const int item = static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kTp2MoePfBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        _Float16 xs[kTp2MoePfBM * 128];
        float    epi[2][16][132];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][TW];
    __shared__ int s_tok[kTp2MoePfBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int l15 = lane & 15, khalf = lane >> 4;
    const int c8_lane = lane >> 1, h4_lane = lane & 1;

    if (tid < kTp2MoePfBM) {
        s_tok[tid] = (tid < cnt) ? (a.members[first + tid] >> 3) : -1;
    }
    lds_barrier();

    const uint32_t *t_exp = uniform_ptr((mat ? a.tu_base : a.tg_base) + static_cast<long long>(e) * a.stride_e);
    const __half *suh_e = (mat ? a.suh_u : a.suh_g) + static_cast<long long>(e) * a.K;
    const __half *svh_e = (mat ? a.svh_u : a.svh_g) + static_cast<long long>(e) * a.N;
    uint16_t *y_out = mat ? a.u_out : a.g_out;
    const int nb_w = (wn >= 2) ? nb1 : nb0;
    const int t_base = (wn & 1) * 4;
    const CompactWin<K2> win(lane);

    f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f32x8{};

    const int arow0 = wm * 32 + l15;
    const int arow1 = wm * 32 + 16 + l15;
    const int n_k128 = a.K >> 7;

    for (int kb = 0; kb < n_k128; ++kb) {
        const int kbase = kb * 128;
        float su[4];
        load4_f16(suh_e, kbase + 4 * lane, su);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = p * 8 + wave;
            const int tok = s_tok[r];
            u32x2 h2{0u, 0u};
            if (tok >= 0) {
                float vx[4];
                q4_mpf_load4_bf16(a.x_bf16, static_cast<long long>(tok) * a.K + kbase + 4 * lane, vx);
                float v[4] = { vx[0] * su[0], vx[1] * su[1], vx[2] * su[2], vx[3] * su[3] };
                fwht128(v, lane);
                const __half2 p0 = __floats2half2_rn(v[0] * kHadScale, v[1] * kHadScale);
                const __half2 p1 = __floats2half2_rn(v[2] * kHadScale, v[3] * kHadScale);
                h2 = u32x2{ __builtin_bit_cast(uint32_t, p0), __builtin_bit_cast(uint32_t, p1) };
            }
            *reinterpret_cast<u32x2 *>(&sm.xs[q4_mpf_swiz128(r, c8_lane) + h4_lane * 4]) = h2;
        }
        lds_barrier();

#pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            const int k16 = kb * 8 + ks;
            const int c8 = ks * 2 + khalf;
            const f16x8 a0 = *reinterpret_cast<const f16x8 *>(&sm.xs[q4_mpf_swiz128(arow0, c8)]);
            const f16x8 a1 = *reinterpret_cast<const f16x8 *>(&sm.xs[q4_mpf_swiz128(arow1, c8)]);
            const uint32_t *tk = t_exp + static_cast<long long>(k16) * a.stride_k
                               + static_cast<long long>(nb_w) * a.stride_nb;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (lane < K2) {
                    const uint32_t *src = tk + static_cast<long long>(t_base + j) * TW + lane * 4;
                    *reinterpret_cast<u32x4 *>(ws[wave] + lane * 4) =
                        __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(src)));
                }
                __builtin_amdgcn_wave_barrier();
                const f16x8 bw = decode_tile_b<K2>(ws[wave], win);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bw, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bw, acc[1][j]);
            }
        }
        if (kb + 1 < n_k128) lds_barrier();
    }
    lds_barrier();

    const int e_nb = wave >> 2;
    const int e_w4 = wave & 3;
    const int col_out = (e_nb ? nb1 : nb0) * 128 + 4 * lane;
    float sv[4];
    load4_f16(svh_e, col_out, sv);

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= cnt) break;
        if (mt > 0) lds_barrier();
        if (wm == (mt >> 1)) {
            const int ai = mt & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (wn & 1) * 64 + j * 16 + l15;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.epi[wn >> 1][8 * khalf + r][col] = acc[ai][j][r];
            }
        }
        lds_barrier();
        if (e_nb == 0 || has_nb1) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int rloc = e_w4 + 4 * p;
                const int row = mt * 16 + rloc;
                if (row < cnt) {
                    const float4 u4 = *reinterpret_cast<const float4 *>(&sm.epi[e_nb][rloc][4 * lane]);
                    float v[4] = { u4.x, u4.y, u4.z, u4.w };
                    fwht128(v, lane);
                    float o4[4] = {
                        v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                        v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]
                    };
                    q4_mpf_store4_bf16_nt(y_out, static_cast<long long>(first + row) * a.N + col_out, o4);
                }
            }
        }
    }
#else
    (void)a; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256) q4_tp2_moe_gu_f16_k8(const Q4Tp2MoeGuF16Args a)  { q4_tp2_moe_gu_f16_body<8>(a); }
__global__ void __launch_bounds__(256) q4_tp2_moe_gu_f16_k10(const Q4Tp2MoeGuF16Args a) { q4_tp2_moe_gu_f16_body<10>(a); }

/* Exact FP32 SwiGLU + suh_d + FWHT128 -> FP16 xd_h[pairs, N]. */
__global__ void __launch_bounds__(256)
q4_tp2_moe_silu_rot_f16_k(
    const uint16_t *__restrict__ g_in, const uint16_t *__restrict__ u_in,
    const int *__restrict__ items, const int *__restrict__ item_count,
    const __half *__restrict__ suh_d, __half *__restrict__ xd_h, int N
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int item = static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(item_count[0])) return;
    const int e = uniform_i32(items[3 * item]);
    const int first = uniform_i32(items[3 * item + 1]);
    const int cnt = min(kTp2MoePfBM, uniform_i32(items[3 * item + 2]));
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= cnt) return;

    const long long p_off = static_cast<long long>(first + row) * N;
    const __half *su_e = suh_d + static_cast<long long>(e) * N;
    for (int kbase = 0; kbase < N; kbase += 128) {
        float g[4], u[4], sd[4], v[4];
        q4_mpf_load4_bf16(g_in, p_off + kbase + 4 * lane, g);
        q4_mpf_load4_bf16(u_in, p_off + kbase + 4 * lane, u);
        load4_f16(su_e, kbase + 4 * lane, sd);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float act = (g[j] / (1.0f + expf(-g[j]))) * u[j];
            v[j] = act * sd[j];
        }
        fwht128(v, lane);
        const __half2 h0 = __floats2half2_rn(v[0] * kHadScale, v[1] * kHadScale);
        const __half2 h1 = __floats2half2_rn(v[2] * kHadScale, v[3] * kHadScale);
        *reinterpret_cast<u32x2 *>(xd_h + p_off + kbase + 4 * lane) =
            u32x2{ __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1) };
    }
#else
    (void)g_in; (void)u_in; (void)items; (void)item_count; (void)suh_d; (void)xd_h; (void)N; __builtin_trap();
#endif
}

/* Native FP16 WMMA EXL3 Down -> non-atomic BF16 y_exp[nb_loc][pairs][128] (BM=64, BN=256, 256T). */
template <int K2>
static __device__ __forceinline__ void q4_tp2_moe_down_yexp_f16_body(const Q4Tp2MoeDnF16Args &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    constexpr int TW = 4 * K2;
    const int n_nb_tot = a.D >> 7;
    const int nb_loc0 = static_cast<int>(blockIdx.x) * 2;
    const int nb0 = a.nb0 + nb_loc0;
    const int nb1 = (nb0 + 1 < n_nb_tot) ? (nb0 + 1) : nb0;
    const bool has_nb1 = (nb0 + 1 < n_nb_tot);

    const int item = static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kTp2MoePfBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        _Float16 xs[kTp2MoePfBM * 128];
        float    epi[2][16][132];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][TW];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int l15 = lane & 15, khalf = lane >> 4;
    const int st_r0 = tid >> 4, st_c8 = tid & 15; /* 16 rows x 16 c8 = 256 threads */

    const uint32_t *t_exp = uniform_ptr(a.td_base + static_cast<long long>(e) * a.stride_e);
    const __half *svh_e = a.svh_d + static_cast<long long>(e) * a.D;
    const int nb_w = (wn >= 2) ? nb1 : nb0;
    const int t_base = (wn & 1) * 4;
    const CompactWin<K2> win(lane);

    f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f32x8{};

    const int arow0 = wm * 32 + l15;
    const int arow1 = wm * 32 + 16 + l15;
    const int n_k128 = a.K >> 7;

    for (int kb = 0; kb < n_k128; ++kb) {
        const int kbase = kb * 128;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = st_r0 + p * 16;
            const u32x4 v = (r < cnt)
                ? *gl(reinterpret_cast<const u32x4 *>(
                      a.xd_h + static_cast<long long>(first + r) * a.K + kbase + st_c8 * 8))
                : u32x4{};
            *reinterpret_cast<u32x4 *>(&sm.xs[q4_mpf_swiz128(r, st_c8)]) = v;
        }
        lds_barrier();

#pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            const int k16 = kb * 8 + ks;
            const int c8 = ks * 2 + khalf;
            const f16x8 a0 = *reinterpret_cast<const f16x8 *>(&sm.xs[q4_mpf_swiz128(arow0, c8)]);
            const f16x8 a1 = *reinterpret_cast<const f16x8 *>(&sm.xs[q4_mpf_swiz128(arow1, c8)]);
            const uint32_t *tk = t_exp + static_cast<long long>(k16) * a.stride_k
                               + static_cast<long long>(nb_w) * a.stride_nb;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (lane < K2) {
                    const uint32_t *src = tk + static_cast<long long>(t_base + j) * TW + lane * 4;
                    *reinterpret_cast<u32x4 *>(ws[wave] + lane * 4) =
                        __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(src)));
                }
                __builtin_amdgcn_wave_barrier();
                const f16x8 bw = decode_tile_b<K2>(ws[wave], win);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bw, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bw, acc[1][j]);
            }
        }
        if (kb + 1 < n_k128) lds_barrier();
    }
    lds_barrier();

    const int e_nb = wave >> 2;
    const int e_w4 = wave & 3;
    const int col_out = (e_nb ? nb1 : nb0) * 128 + 4 * lane;
    const long long slab_base = static_cast<long long>(nb_loc0 + e_nb) * a.pairs * 128;
    float sv[4];
    load4_f16(svh_e, col_out, sv);

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= cnt) break;
        if (mt > 0) lds_barrier();
        if (wm == (mt >> 1)) {
            const int ai = mt & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (wn & 1) * 64 + j * 16 + l15;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.epi[wn >> 1][8 * khalf + r][col] = acc[ai][j][r];
            }
        }
        lds_barrier();
        if (e_nb == 0 || has_nb1) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int rloc = e_w4 + 4 * p;
                const int row = mt * 16 + rloc;
                if (row < cnt) {
                    const float4 u4 = *reinterpret_cast<const float4 *>(&sm.epi[e_nb][rloc][4 * lane]);
                    float v[4] = { u4.x, u4.y, u4.z, u4.w };
                    fwht128(v, lane);
                    float o4[4] = {
                        v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                        v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]
                    };
                    q4_mpf_store4_bf16_nt(a.y_exp, slab_base + static_cast<long long>(first + row) * 128 + 4 * lane, o4);
                }
            }
        }
    }
#else
    (void)a; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256) q4_tp2_moe_down_yexp_f16_k8(const Q4Tp2MoeDnF16Args a)  { q4_tp2_moe_down_yexp_f16_body<8>(a); }
__global__ void __launch_bounds__(256) q4_tp2_moe_down_yexp_f16_k10(const Q4Tp2MoeDnF16Args a) { q4_tp2_moe_down_yexp_f16_body<10>(a); }

/* Exact FP32 8-expert + shared gather-combine (+ optional exact FP32 P2P Reduce-Scatter push). */
template <bool DO_RS, bool OUT_F32>
__global__ void __launch_bounds__(256)
q4_tp2_moe_gather_combine_f32_k(
    const uint16_t *__restrict__ y_exp, const int *__restrict__ inv_pos,
    const float *__restrict__ top_w, const uint16_t *__restrict__ y_shared,
    const float *__restrict__ sh_gate, void *__restrict__ out_buf,
    float *__restrict__ peer_recv_f32, uint32_t *__restrict__ peer_flag,
    uint32_t *__restrict__ local_flag, uint32_t *__restrict__ dev_epoch,
    uint32_t *__restrict__ dev_block_done, uint32_t rank, size_t slot_f32,
    uint32_t M, uint32_t D, uint32_t pairs, uint32_t nb0, uint32_t cur_nb, int is_last
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ uint32_t s_ep;
    if constexpr (DO_RS) {
        if (threadIdx.x == 0u) {
            s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
        }
        __syncthreads();
    }
    const uint32_t ep = DO_RS ? s_ep : 0u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t w_stride = gridDim.x * 8u;
    const uint32_t half_M = (M + 1u) >> 1u;
    const uint32_t my_r0 = rank * half_M;
    const uint32_t peer_r0 = (1u - rank) * half_M;
    float *__restrict__ peer_dst = DO_RS ? (peer_recv_f32 + static_cast<size_t>(ep & 1u) * slot_f32) : nullptr;

    auto combine_row = [&](uint32_t m, float *dst_f32, uint16_t *dst_bf16) {
        int ip[8];
        float wt[8];
        float sg = 0.0f;
        if (m < M) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ip[k] = inv_pos[static_cast<size_t>(m) * 8u + k];
                wt[k] = top_w[static_cast<size_t>(m) * 8u + k];
            }
            sg = 1.0f / (1.0f + expf(-sh_gate[m]));
        }
        for (uint32_t s = 0u; s < cur_nb; ++s) {
            const uint32_t col = (nb0 + s) * 128u + lane * 4u;
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (m < M) {
                const long long sb = static_cast<long long>(s) * pairs * 128;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float ev[4];
                    q4_mpf_load4_bf16(y_exp, sb + static_cast<long long>(ip[k]) * 128 + lane * 4u, ev);
                    const float wk = wt[k];
                    acc[0] = fmaf(ev[0], wk, acc[0]);
                    acc[1] = fmaf(ev[1], wk, acc[1]);
                    acc[2] = fmaf(ev[2], wk, acc[2]);
                    acc[3] = fmaf(ev[3], wk, acc[3]);
                }
                float sv[4];
                q4_mpf_load4_bf16(y_shared, static_cast<long long>(m) * D + col, sv);
                acc[0] = fmaf(sv[0], sg, acc[0]);
                acc[1] = fmaf(sv[1], sg, acc[1]);
                acc[2] = fmaf(sv[2], sg, acc[2]);
                acc[3] = fmaf(sv[3], sg, acc[3]);
            }
            if constexpr (OUT_F32) {
                *reinterpret_cast<float4 *>(dst_f32 + col) = make_float4(acc[0], acc[1], acc[2], acc[3]);
            } else {
                q4_mpf_store4_bf16_nt(dst_bf16, col, acc);
            }
        }
    };

    if constexpr (DO_RS) {
        float *out_f32 = static_cast<float *>(out_buf);
        for (uint32_t lr = blockIdx.x * 8u + wave; lr < half_M; lr += w_stride) {
            combine_row(my_r0 + lr, out_f32 + static_cast<size_t>(my_r0 + lr) * D, nullptr);
            combine_row(peer_r0 + lr, peer_dst + static_cast<size_t>(lr) * D, nullptr);
        }
        __threadfence_system();
        if (is_last != 0) {
            __syncthreads();
            if (threadIdx.x == 0u) {
                const uint32_t prev = __scoped_atomic_fetch_add(
                    dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                if (prev == gridDim.x - 1u) {
                    __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
                    while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
            }
        }
    } else {
        for (uint32_t m = blockIdx.x * 8u + wave; m < M; m += w_stride) {
            if constexpr (OUT_F32) {
                combine_row(m, static_cast<float *>(out_buf) + static_cast<size_t>(m) * D, nullptr);
            } else {
                combine_row(m, nullptr, static_cast<uint16_t *>(out_buf) + static_cast<size_t>(m) * D);
            }
        }
    }
#else
    (void)y_exp; (void)inv_pos; (void)top_w; (void)y_shared; (void)sh_gate; (void)out_buf;
    (void)peer_recv_f32; (void)peer_flag; (void)local_flag; (void)dev_epoch; (void)dev_block_done;
    (void)rank; (void)slot_f32; (void)M; (void)D; (void)pairs; (void)nb0; (void)cur_nb; (void)is_last;
    __builtin_trap();
#endif
}

/* Exact FP32 SwiGLU for EXL3-8bit shared expert prefill (BF16 gate/up -> BF16 mid). */
__global__ void __launch_bounds__(256)
q4_tp2_sh_swiglu_bf16_k(
    const uint16_t *__restrict__ g_bf16, const uint16_t *__restrict__ u_bf16,
    uint16_t *__restrict__ mid_bf16, size_t n_elems
) {
#if TF_DEVICE_WMMA_GFX12
    const size_t n4 = n_elems >> 2u;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= n4) return;
    float g[4], u[4], o[4];
    q4_mpf_load4_bf16(g_bf16, static_cast<long long>(idx * 4u), g);
    q4_mpf_load4_bf16(u_bf16, static_cast<long long>(idx * 4u), u);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = (g[j] / (1.0f + expf(-g[j]))) * u[j];
    q4_mpf_store4_bf16_nt(mid_bf16, static_cast<long long>(idx * 4u), o);
#else
    (void)g_bf16; (void)u_bf16; (void)mid_bf16; (void)n_elems; __builtin_trap();
#endif
}

} /* anonymous namespace */

#endif /* Q4_TP2_MOE_PF_F16_HPP */
