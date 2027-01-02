/*
 * q4_tp2_p13_pf_moe2k.hpp — Pass-13 High-Occupancy BM=128 MoE Prefill Kernels (M <= 2048)
 * for RDNA4 (gfx1201):
 *   1. `w4a8_moe_mirror_kloop_bm128`: single-rx0 K-loop (kBM=128, kMT=8, 14.3 KiB LDS,
 *      <=128 VGPRs -> 3-4 WGs/CU vs 2 WGs/CU for BM=256, zero wasted rx1 loads at cnt<=128).
 *   2. `q4_tp2_p13_moe_gu_split_bm128_k{8,10}`: MALL-cached FP16 g_out/u_out stores so
 *      silu_rot_in reads from 64 MiB MALL instead of HBM.
 *   3. `q4_tp2_p13_moe_down_acc_i32_bm128_k{8,10}`: 4x coalesced SOA int32 atomics matching
 *      `q4_tp2_p5_moe_combine_rs_i8g16_k<true>`.
 * Included by q4_tp2_prefill_moe_sp.hpp.
 */
#ifndef Q4_TP2_P13_PF_MOE2K_HPP
#define Q4_TP2_P13_PF_MOE2K_HPP

namespace {

constexpr int kP13MoeBM = 128;
constexpr int kP13MoeMT = 8;

#if TF_DEVICE_WMMA_GFX12
#define Q4_TP2_P13_BM128_12 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12)))
#define Q4_TP2_P13_BM128_8  __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define Q4_TP2_P13_BM128_12 __launch_bounds__(256)
#define Q4_TP2_P13_BM128_8  __launch_bounds__(256)
#endif

#if TF_DEVICE_WMMA_GFX12
template <class Op, int K2, bool USE_NT, typename KMem>
static __device__ __forceinline__ void q4_p13_moe_mirror_kloop_bm128(
    KMem &km, const int8_t *xq, const uint32_t *t_blk, long long stride_k,
    int first, int cnt, int K, typename Op::Acc (&dot)[kP13MoeMT],
    int tid, int wave, int lane
) {
    using namespace tf::exl3;
    constexpr int TW = 4 * K2;
    constexpr int PAD = w4a8_moe_pad<K2>();
    constexpr int WSTRIDE = TW + PAD;
    constexpr int kW16Words = 8 * WSTRIDE;
    constexpr int kWVecsPerWave = TW / 4;
    constexpr int kWVecsPerKs = 8 * kWVecsPerWave;
    constexpr int kW32Vec4 = 2 * kWVecsPerKs;
    constexpr int kPadVecs = PAD / 4;

    const int xc = tid & 1, xr = tid >> 1, r0_s = min(xr, cnt - 1), n_k32 = K >> 5;
    const bool w_ok = (kW32Vec4 == 256) || (tid < kW32Vec4);
    const int w_idx = w_ok ? tid : 0;
    const int wk_t = w_idx / kWVecsPerKs;
    const int in_ks = w_idx - wk_t * kWVecsPerKs;
    const int w_wave = in_ks / kWVecsPerWave;
    const int w_q = in_ks - w_wave * kWVecsPerWave;
    const int w_lds_off = (wk_t * 8 + w_wave) * WSTRIDE + w_q * 4;
    const bool w_pad_ok = w_ok && (w_q < kPadVecs);
    const int w_rel = wk_t * static_cast<int>(stride_k) + in_ks * 4;

    const int8_t *xb = uniform_ptr(xq + static_cast<long long>(first) * K);
    const int x0_rel = r0_s * K + xc * 16;

    u32x4 rx0{}, rw{};
    auto fetch_step = [&](int k32) {
        rx0 = *gl(reinterpret_cast<const u32x4 *>(xb + x0_rel + k32 * 32));
        if (w_ok) {
            const u32x4 *vp = reinterpret_cast<const u32x4 *>(
                t_blk + static_cast<long long>(k32) * (2 * stride_k) + w_rel);
            rw = USE_NT ? __builtin_nontemporal_load(gl(vp)) : *gl(vp);
        }
    };
    auto stash_step = [&](int buf) {
        store_x32_swiz(km.xs[buf], xr, xc, rx0);
        if (w_ok) {
            *reinterpret_cast<u32x4 *>(km.ws[buf] + w_lds_off) = rw;
            if constexpr (PAD > 0) {
                if (w_pad_ok) *reinterpret_cast<u32x4 *>(km.ws[buf] + w_lds_off + TW) = rw;
            }
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    const int active_mt = uniform_i32((cnt + 15) >> 4);
#pragma unroll
    for (int i = 0; i < kP13MoeMT; ++i) dot[i] = typename Op::Acc{};
    stash_step(0);
    lds_barrier();

    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_mirror_sk<Op, K2, kP13MoeMT, 2>(km.xs[0], 0, km.ws[0] + wave * WSTRIDE, win, dot, active_mt, lane);
        w4a8_step32_mirror_sk<Op, K2, kP13MoeMT, 2>(km.xs[0], 1, km.ws[0] + kW16Words + wave * WSTRIDE, win, dot, active_mt, lane);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        w4a8_step32_mirror_sk<Op, K2, kP13MoeMT, 2>(km.xs[1], 0, km.ws[1] + wave * WSTRIDE, win, dot, active_mt, lane);
        w4a8_step32_mirror_sk<Op, K2, kP13MoeMT, 2>(km.xs[1], 1, km.ws[1] + kW16Words + wave * WSTRIDE, win, dot, active_mt, lane);
        if (k32 + 2 < n_k32) { stash_step(0); lds_barrier(); }
    }
    lds_barrier();
}
#endif

template <int K2>
static __device__ __forceinline__ void q4_tp2_p13_moe_gu_split_bm128_body(
    const tf::exl3::Exl3W4A8MoeGateUpSplitArgs &a
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int nb_tot = a.N >> 7, bx = static_cast<int>(blockIdx.x);
    const int mat = bx >= nb_tot ? 1 : 0, nb = bx - mat * nb_tot;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kP13MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const bool use_u = (mat != 0) && (a.xu_q != nullptr);
    const uint64_t *tptrs = mat ? a.tu_ptrs : a.tg_ptrs;
    const uint32_t *tbase = mat ? a.tu_base : a.tg_base;
    const uint32_t *t_blk = uniform_ptr(
        (tptrs ? reinterpret_cast<const uint32_t *>(tptrs[e])
               : tbase + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    void *yout = mat ? a.u_out : a.g_out;

    constexpr int kW32Words = 16 * (4 * K2 + w4a8_moe_pad<K2>());
    union StageMem {
        struct { int8_t xs[2][kP13MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[kW8EpiRows][128]; float sc[kP13MoeBM]; float sm[kP13MoeBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x), wave = uniform_i32(tid >> 5), lane = tid & 31;
    WmmaI8::Acc dot[kP13MoeMT];
    q4_p13_moe_mirror_kloop_bm128<WmmaI8, K2, true>(
        sm.k, use_u ? a.xu_q : a.xg_q, t_blk, a.stride_k, first, cnt, a.K, dot, tid, wave, lane);

    const float *x_scale = use_u ? a.xu_scale : a.xg_scale;
    const float *x_sum = use_u ? a.xu_sum : a.xg_sum;
    if (tid < kP13MoeBM) {
        const bool rok = tid < cnt;
        sm.e.sc[tid] = rok ? (kW8Scale * x_scale[first + tid]) : 0.f;
        sm.e.sm[tid] = rok ? (kW8Bias * x_sum[first + tid]) : 0.f;
    }
    lds_barrier();

    const int h = lane >> 4, col = wave * 16 + (lane & 15), col0 = nb * 128 + 4 * lane;
    float sv0[4];
    load4_f16((mat ? a.svh_u : a.svh_g) + static_cast<long long>(e) * a.N, col0, sv0);

#pragma clang loop unroll(full)
    for (int i = 0; i < kP13MoeMT; ++i) {
        if (16 * i >= cnt) break;
        if (i > 0) lds_barrier();
        const int rbase = 16 * i + 8 * h;
        const f32x4 sc0 = *reinterpret_cast<const f32x4 *>(sm.e.sc + rbase);
        const f32x4 sc1 = *reinterpret_cast<const f32x4 *>(sm.e.sc + rbase + 4);
        const f32x4 sm0 = *reinterpret_cast<const f32x4 *>(sm.e.sm + rbase);
        const f32x4 sm1 = *reinterpret_cast<const f32x4 *>(sm.e.sm + rbase + 4);
        const float scv[8] = {sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3]};
        const float smv[8] = {sm0[0], sm0[1], sm0[2], sm0[3], sm1[0], sm1[1], sm1[2], sm1[3]};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = 8 * h + r;
            sm.e.epi[rloc][col ^ ((rloc & 1) << 4)] = __builtin_fmaf(scv[r], static_cast<float>(dot[i][r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const int col_lds = (4 * lane) ^ ((rloc & 1) << 4);
                const f32x4 u4 = *reinterpret_cast<const f32x4 *>(sm.e.epi[rloc] + col_lds);
                float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                fwht128(v, lane);
                const float o4[4] = {
                    v[0] * kHadScale * sv0[0], v[1] * kHadScale * sv0[1],
                    v[2] * kHadScale * sv0[2], v[3] * kHadScale * sv0[3],
                };
                const h4 o = {
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[0], -65504.f), 65504.f))),
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[1], -65504.f), 65504.f))),
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[2], -65504.f), 65504.f))),
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[3], -65504.f), 65504.f))),
                };
                const long long off = static_cast<long long>(first + row) * a.N + col0;
                *reinterpret_cast<u32x2 *>(static_cast<uint16_t *>(yout) + off) = __builtin_bit_cast(u32x2, o);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

template <int K2>
static __device__ __forceinline__ void q4_tp2_p13_moe_down_acc_i32_bm128_body(
    const tf::exl3::Exl3W4A8MoeDownAccArgs &a
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int nb_loc = static_cast<int>(blockIdx.x), nb = a.nb0 + nb_loc;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kP13MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const uint32_t *t_blk = uniform_ptr(
        (a.td_ptrs ? reinterpret_cast<const uint32_t *>(a.td_ptrs[e])
                   : a.td_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    constexpr int kW32Words = 16 * (4 * K2 + w4a8_moe_pad<K2>());
    union StageMem {
        struct { int8_t xs[2][kP13MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct {
            float epi[kW8EpiRows][128];
            float sc[kP13MoeBM]; float sm[kP13MoeBM];
            int tok[kP13MoeBM];  float wt[kP13MoeBM];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x), wave = uniform_i32(tid >> 5), lane = tid & 31;
    WmmaI8::Acc dot[kP13MoeMT];
    q4_p13_moe_mirror_kloop_bm128<WmmaI8, K2, true>(
        sm.k, a.xd_q, t_blk, a.stride_k, first, cnt, a.K, dot, tid, wave, lane);

    if (tid < kP13MoeBM) {
        const bool rok = tid < cnt;
        sm.e.sc[tid] = rok ? (kW8Scale * a.xd_scale[first + tid]) : 0.f;
        sm.e.sm[tid] = rok ? (kW8Bias * a.xd_sum[first + tid]) : 0.f;
        if (rok) {
            const int pair = a.members[first + tid];
            const int tok = pair >> 3;
            const int slot = pair & 7;
            sm.e.tok[tid] = tok;
            sm.e.wt[tid] = a.wts[static_cast<long long>(tok) * a.wts_stride + slot] * kW8AccScale;
        } else {
            sm.e.tok[tid] = 0;
            sm.e.wt[tid] = 0.f;
        }
    }
    lds_barrier();

    const int h = lane >> 4, col = wave * 16 + (lane & 15), col0 = nb * 128 + 4 * lane;
    float sv0[4];
    load4_f16(a.svh_d + static_cast<long long>(e) * a.D, col0, sv0);
#pragma unroll
    for (int j = 0; j < 4; ++j) sv0[j] *= kHadScale;

#pragma clang loop unroll(full)
    for (int i = 0; i < kP13MoeMT; ++i) {
        if (16 * i >= cnt) break;
        if (i > 0) lds_barrier();
        const int rbase = 16 * i + 8 * h;
        const f32x4 sc0 = *reinterpret_cast<const f32x4 *>(sm.e.sc + rbase);
        const f32x4 sc1 = *reinterpret_cast<const f32x4 *>(sm.e.sc + rbase + 4);
        const f32x4 sm0 = *reinterpret_cast<const f32x4 *>(sm.e.sm + rbase);
        const f32x4 sm1 = *reinterpret_cast<const f32x4 *>(sm.e.sm + rbase + 4);
        const float scv[8] = {sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3]};
        const float smv[8] = {sm0[0], sm0[1], sm0[2], sm0[3], sm1[0], sm1[1], sm1[2], sm1[3]};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = 8 * h + r;
            sm.e.epi[rloc][col ^ ((rloc & 1) << 4)] = __builtin_fmaf(scv[r], static_cast<float>(dot[i][r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const int col_lds = (4 * lane) ^ ((rloc & 1) << 4);
                const f32x4 u4 = *reinterpret_cast<const f32x4 *>(sm.e.epi[rloc] + col_lds);
                float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                fwht128(v, lane);
                const float ws = sm.e.wt[row];
                const int tok = sm.e.tok[row];
                const long long row_id = static_cast<long long>(nb_loc) * a.M + tok;
                const long long off = row_id * 128 + lane;
                float sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[j] = (v[j] * sv0[j]) * ws;
                const float ssum = (fabsf(sc[0]) + fabsf(sc[1])) + (fabsf(sc[2]) + fabsf(sc[3]));
                int *dst = a.acc + off;
                if (__builtin_expect(__ballot(!(ssum <= kW8FastLim8)) == 0u, 1)) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __hip_atomic_fetch_add(dst + j * 32, __float2int_rn(sc[j]),
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                } else {
                    bool wrote_ovf = false;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (fabsf(sc[j]) <= kW8FastLim8) {
                            __hip_atomic_fetch_add(dst + j * 32, __float2int_rn(sc[j]),
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        } else {
                            const float cl = fminf(fmaxf(sc[j], -kW8AccClamp), kW8AccClamp);
                            const long long q = static_cast<long long>(rintf(cl));
                            const uint32_t idx = __hip_atomic_fetch_add(
                                &a.ovf_count[a.slice_idx], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                            if (idx < kW8OvfCap) a.ovf_log[idx] = {q, static_cast<uint32_t>(off + j * 32), 0u};
                            wrote_ovf = true;
                        }
                    }
                    if (__ballot(wrote_ovf) != 0u && lane == 0) {
                        __hip_atomic_store(&a.ovf_row[row_id], static_cast<uint8_t>(1u),
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void Q4_TP2_P13_BM128_12
q4_tp2_p13_moe_gu_split_bm128_k8(const tf::exl3::Exl3W4A8MoeGateUpSplitArgs a) {
    q4_tp2_p13_moe_gu_split_bm128_body<8>(a);
}
__global__ void Q4_TP2_P13_BM128_12
q4_tp2_p13_moe_gu_split_bm128_k10(const tf::exl3::Exl3W4A8MoeGateUpSplitArgs a) {
    q4_tp2_p13_moe_gu_split_bm128_body<10>(a);
}

} /* anonymous namespace */
#endif /* Q4_TP2_P13_PF_MOE2K_HPP */
