/*
 * q4_tp2_p5_pf_moe.hpp — Pass-5 Sequence-Parallel MoE Prefill Kernels for RDNA4 (gfx1201):
 *   1. Single-load 1-wave-per-row rot_in (`q4_tp2_p5_moe_rot_in_1w_k`): caches x_bf16 in
 *      registers across Gate & Up (halves random x_bf16 gathers, 8 KiB LDS, 1 barrier).
 *   2. 512T 256x256 deterministic int32-atomic MoE Down (`q4_tp2_p5_moe_down_acc_i32_256x256_k<K2>`):
 *      reads xd_q ONCE per 256 output cols and accumulates into MALL-hot 16 MiB int32 slab
 *      via native full-rate gfx1201 global_atomic_add_u32 with exact int64 overflow log.
 *   3. Fused int32 Combine + INT8-g16 BF16-scale PCIe RS push (`q4_tp2_p5_moe_combine_rs_i8g16_k`).
 * Included by q4_tp2_prefill_moe_sp.hpp.
 */
#ifndef Q4_TP2_P5_PF_MOE_HPP
#define Q4_TP2_P5_PF_MOE_HPP

namespace {

struct Q4Tp2P5MoeRotIn1wArgs {
    const void   *x_bf16;
    const int    *members;
    const int    *items;
    const int    *item_count;
    const __half *suh_g;
    const __half *suh_u;
    int8_t       *xg_q;
    float        *xg_scale;
    float        *xg_sum;
    int8_t       *xu_q;
    float        *xu_scale;
    float        *xu_sum;
    int           K;
    int           item_start;
};

struct Q4Tp2P5MoeDownAccI32Args {
    const int8_t         *xd_q;
    const float          *xd_scale;
    const float          *xd_sum;
    const uint32_t       *td_base;
    long long             stride_e;
    long long             stride_k;
    long long             stride_nb;
    const int            *items;
    const int            *item_count;
    const int            *members;
    const float          *wts;
    const __half         *svh_d;
    int                  *acc;
    tf::exl3::W8OvfEntry *ovf_log;
    uint8_t              *ovf_row;
    unsigned int         *ovf_count;
    int                   K;
    int                   D;
    int                   M;
    int                   nb0;
    int                   item_start;
    int                   slice_idx;
};

#if TF_DEVICE_WMMA_GFX12
#define Q4_TP2_P5_ROT_LB  __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
#define Q4_TP2_P5_M512_8  __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
#define Q4_TP2_P5_M512_6  __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(6)))
#else
#define Q4_TP2_P5_ROT_LB  __launch_bounds__(256)
#define Q4_TP2_P5_M512_8  __launch_bounds__(512)
#define Q4_TP2_P5_M512_6  __launch_bounds__(512)
#endif

/* 1. Register-cached 1x-x_bf16 expert-item-outer 1-wave-per-row rot_in (K=2048, 8 KiB LDS). */
__global__ void Q4_TP2_P5_ROT_LB
q4_tp2_p5_moe_rot_in_1w_k(const Q4Tp2P5MoeRotIn1wArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));

    const int r_span = (gridDim.x == 1u) ? kW8MoeBM : 128;
    const int r_begin = static_cast<int>(blockIdx.x) * r_span;
    if (r_begin >= cnt) return;
    const int r_end = min(cnt, r_begin + r_span);

    __shared__ __attribute__((aligned(16))) uint16_t s_suh[2][2048];
    const int tid = static_cast<int>(threadIdx.x);
    const long long e_off = static_cast<long long>(e) * 2048;
    *reinterpret_cast<u32x4 *>(s_suh[0] + tid * 8) =
        *gl(reinterpret_cast<const u32x4 *>(reinterpret_cast<const uint16_t *>(a.suh_g) + e_off + tid * 8));
    *reinterpret_cast<u32x4 *>(s_suh[1] + tid * 8) =
        *gl(reinterpret_cast<const u32x4 *>(reinterpret_cast<const uint16_t *>(a.suh_u) + e_off + tid * 8));
    lds_barrier();

    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const uint16_t *x_u16 = static_cast<const uint16_t *>(a.x_bf16);

    for (int r = r_begin + wave; r < r_end; r += 8) {
        const int dst_r = first + r;
        const int tok = a.members[dst_r] >> 3;
        const uint16_t *xb = x_u16 + static_cast<long long>(tok) * 2048;

        u32x2 rx_buf[16];
#pragma unroll
        for (int kb = 0; kb < 16; ++kb) {
            rx_buf[kb] = *gl(reinterpret_cast<const u32x2 *>(xb + kb * 128 + 4 * lane));
        }

        for (int m_idx = 0; m_idx < 2; ++m_idx) {
            float reg[16][4];
            float mg = 0.f;
            const uint16_t *su_m = s_suh[m_idx];
#pragma unroll
            for (int kb = 0; kb < 16; ++kb) {
                const int col = kb * 128 + 4 * lane;
                const u32x2 rx = rx_buf[kb];
                const uint2 su2 = *reinterpret_cast<const uint2 *>(su_m + col);
                const float2 f01 = __half22float2(__builtin_bit_cast(__half2, su2.x));
                const float2 f23 = __half22float2(__builtin_bit_cast(__half2, su2.y));
                float v[4] = {
                    __uint_as_float((rx[0] & 0xFFFFu) << 16u) * f01.x,
                    __uint_as_float(rx[0] & 0xFFFF0000u)      * f01.y,
                    __uint_as_float((rx[1] & 0xFFFFu) << 16u) * f23.x,
                    __uint_as_float(rx[1] & 0xFFFF0000u)      * f23.y,
                };
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg[kb][j] = v[j] * kHadScale;
                    mg = fmaxf(mg, fabsf(reg[kb][j]));
                }
            }
            const float am = wave_max_f32(mg);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int8_t *xq = m_idx ? a.xu_q : a.xg_q;
            float *xsc = m_idx ? a.xu_scale : a.xg_scale;
            float *xsm = m_idx ? a.xu_sum : a.xg_sum;
            const long long dst = static_cast<long long>(dst_r) * 2048;
            int qs = 0;
#pragma unroll
            for (int kb = 0; kb < 16; ++kb) {
                const int col = kb * 128 + 4 * lane;
                __builtin_nontemporal_store(
                    quant4_i8(reg[kb], inv, qs),
                    reinterpret_cast<uint32_t *>(xq + dst + col));
            }
            qs = wave_sum_i32(qs);
            if (lane == 0) {
                xsc[dst_r] = sc;
                xsm[dst_r] = sc * static_cast<float>(qs);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

/* 2. 512T 256x256 wrapped-mirror W4A8 MoE Down with fast gfx1201 int32 atomicAdd + ovf log. */
template <int K2>
static __device__ __forceinline__ void q4_tp2_p5_moe_down_acc_i32_256x256_body(
    const Q4Tp2P5MoeDownAccI32Args &a
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int pair_idx = static_cast<int>(blockIdx.x);
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const int nb_loc0 = pair_idx * 2, nb0 = a.nb0 + nb_loc0;
    const uint32_t *t_blk0 = uniform_ptr(
        a.td_base + static_cast<long long>(e) * a.stride_e + static_cast<long long>(nb0) * a.stride_nb);

    constexpr int TW = 4 * K2;
    constexpr int PAD = w4a8_moe_pad<K2>();
    constexpr int WSTRIDE = TW + PAD;
    constexpr int kW16Words = 8 * WSTRIDE;
    constexpr int kW32Words = 16 * WSTRIDE;
    constexpr int kWVecsPerWave = TW / 4;
    constexpr int kWVecsPerKs = 8 * kWVecsPerWave;
    constexpr int kW32Vec4 = 2 * kWVecsPerKs;
    constexpr int kPadVecs = PAD / 4;

    union StageMem {
        struct { int8_t xs[2][kW8MoeBM * 32]; uint32_t ws[2][2][kW32Words]; } k;
        struct {
            float epi[2][2][kW8EpiRows][128];
            float sc[kW8MoeBM]; float sm[kW8MoeBM];
            int tok[kW8MoeBM];  float wt[kW8MoeBM];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int nb_w = uniform_i32(wave >> 3), w8 = uniform_i32(wave & 7);

    const int xr = tid >> 1, xc = tid & 1, r_s = min(xr, cnt - 1), n_k32 = a.K >> 5;
    const int8_t *xb = uniform_ptr(a.xd_q + static_cast<long long>(first) * a.K);
    const int x_rel = r_s * a.K + xc * 16;

    const bool w_ok = (tid < 2 * kW32Vec4);
    const int b_nb = (tid >= kW32Vec4) ? 1 : 0;
    const int b_t = w_ok ? (tid - b_nb * kW32Vec4) : 0;
    const int wk_t = b_t / kWVecsPerKs;
    const int in_ks = b_t - wk_t * kWVecsPerKs;
    const int w_wave = in_ks / kWVecsPerWave;
    const int w_q = in_ks - w_wave * kWVecsPerWave;
    const int w_lds_off = (wk_t * 8 + w_wave) * WSTRIDE + w_q * 4;
    const bool w_pad_ok = w_ok && (w_q < kPadVecs);
    const uint32_t *t_load = t_blk0 + static_cast<long long>(b_nb) * a.stride_nb
                           + static_cast<long long>(wk_t) * a.stride_k + in_ks * 4;

    u32x4 rx{}, rw{};
    auto fetch_step = [&](int k32) {
        rx = *gl(reinterpret_cast<const u32x4 *>(xb + x_rel + k32 * 32));
        if (w_ok) {
            const u32x4 *vp = reinterpret_cast<const u32x4 *>(t_load + static_cast<long long>(k32) * (2 * a.stride_k));
            rw = __builtin_nontemporal_load(gl(vp));
        }
    };
    auto stash_step = [&](int buf) {
        store_x32_swiz(sm.k.xs[buf], xr, xc, rx);
        if (w_ok) {
            *reinterpret_cast<u32x4 *>(sm.k.ws[buf][b_nb] + w_lds_off) = rw;
            if constexpr (PAD > 0) {
                if (w_pad_ok) *reinterpret_cast<u32x4 *>(sm.k.ws[buf][b_nb] + w_lds_off + TW) = rw;
            }
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    const int active_mt = uniform_i32((cnt + 15) >> 4);
    WmmaI8::Acc dot[kW8MoeMT];
#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) dot[i] = WmmaI8::Acc{};
    stash_step(0);
    lds_barrier();

    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_mirror_sk<WmmaI8, K2, kW8MoeMT, 2>(sm.k.xs[0], 0, sm.k.ws[0][nb_w] + w8 * WSTRIDE, win, dot, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, kW8MoeMT, 2>(sm.k.xs[0], 1, sm.k.ws[0][nb_w] + kW16Words + w8 * WSTRIDE, win, dot, active_mt, lane);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        w4a8_step32_mirror_sk<WmmaI8, K2, kW8MoeMT, 2>(sm.k.xs[1], 0, sm.k.ws[1][nb_w] + w8 * WSTRIDE, win, dot, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, kW8MoeMT, 2>(sm.k.xs[1], 1, sm.k.ws[1][nb_w] + kW16Words + w8 * WSTRIDE, win, dot, active_mt, lane);
        if (k32 + 2 < n_k32) { stash_step(0); lds_barrier(); }
    }
    lds_barrier();

    if (tid < kW8MoeBM) {
        const bool rok = tid < cnt;
        sm.e.sc[tid] = rok ? (kW8Scale * a.xd_scale[first + tid]) : 0.f;
        sm.e.sm[tid] = rok ? (kW8Bias * a.xd_sum[first + tid]) : 0.f;
        if (rok) {
            const int pair = a.members[first + tid];
            const int tok = pair >> 3;
            const int slot = pair & 7;
            sm.e.tok[tid] = tok;
            sm.e.wt[tid] = a.wts[static_cast<long long>(tok) * 8 + slot] * kW8AccScale;
        } else {
            sm.e.tok[tid] = 0;
            sm.e.wt[tid] = 0.f;
        }
    }
    lds_barrier();

    const int h = lane >> 4, col = w8 * 16 + (lane & 15);
    const int nb_loc = nb_loc0 + nb_w;
    float sv0[4];
    load4_f16(a.svh_d + static_cast<long long>(e) * a.D, (nb0 + nb_w) * 128 + 4 * lane, sv0);
#pragma unroll
    for (int j = 0; j < 4; ++j) sv0[j] *= kHadScale;

#pragma clang loop unroll(full)
    for (int i = 0; i < kW8MoeMT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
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
            sm.e.epi[eb][nb_w][rloc][col ^ ((rloc & 1) << 4)] = __builtin_fmaf(scv[r], static_cast<float>(dot[i][r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = w8 + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const int col_lds = (4 * lane) ^ ((rloc & 1) << 4);
                const f32x4 u4 = *reinterpret_cast<const f32x4 *>(sm.e.epi[eb][nb_w][rloc] + col_lds);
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
                        __hip_atomic_fetch_add(dst + j * 32, __float2int_rn(sc[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                } else {
                    bool wrote_ovf = false;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (fabsf(sc[j]) <= kW8FastLim8) {
                            __hip_atomic_fetch_add(dst + j * 32, __float2int_rn(sc[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
                        __hip_atomic_store(&a.ovf_row[row_id], static_cast<uint8_t>(1u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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

__global__ void Q4_TP2_P5_M512_8 q4_tp2_p5_moe_down_acc_i32_256x256_k8(const Q4Tp2P5MoeDownAccI32Args a) {
    q4_tp2_p5_moe_down_acc_i32_256x256_body<8>(a);
}
__global__ void Q4_TP2_P5_M512_6 q4_tp2_p5_moe_down_acc_i32_256x256_k10(const Q4Tp2P5MoeDownAccI32Args a) {
    q4_tp2_p5_moe_down_acc_i32_256x256_body<10>(a);
}

/* 3. Fused int32 MALL-hot Combine + coalesced INT8-g16 BF16-scale PCIe RS push. */
template <bool SOA_ACC, bool NT_LOCAL = true>
static __device__ __forceinline__ void q4_tp2_p5_combine_i32_4(
    int *__restrict__ acc, const tf::exl3::W8OvfEntry *__restrict__ ovf_log,
    uint8_t *__restrict__ ovf_row, uint32_t n_ovf,
    const uint16_t *__restrict__ y_shared, float sg,
    uint32_t nb_loc, uint32_t nb, uint32_t m, uint32_t M, uint32_t D,
    uint32_t lane, bool zero_reuse, float (&v)[4]
) {
    const long long row_id = (long long)nb_loc * M + m;
    int a0, a1, a2, a3;
    uint32_t base_off;
    if constexpr (SOA_ACC) {
        const long long aoff = row_id * 128 + (long long)lane;
        int *ap = acc + aoff;
        a0 = ap[0]; a1 = ap[32]; a2 = ap[64]; a3 = ap[96];
        if (zero_reuse) { ap[0] = 0; ap[32] = 0; ap[64] = 0; ap[96] = 0; }
        base_off = (uint32_t)aoff;
    } else {
        const long long aoff = row_id * 128 + 4 * (long long)lane;
        tf::exl3::u32x4 *ap = reinterpret_cast<tf::exl3::u32x4 *>(acc + aoff);
        const tf::exl3::u32x4 av = *ap;
        if (zero_reuse) *ap = tf::exl3::u32x4{0, 0, 0, 0};
        a0 = (int)av[0]; a1 = (int)av[1]; a2 = (int)av[2]; a3 = (int)av[3];
        base_off = (uint32_t)aoff;
    }
    if (__builtin_expect(n_ovf == 0u || ovf_row[row_id] == 0u, 1)) {
        v[0] = (float)a0 * tf::exl3::kW8AccInv;
        v[1] = (float)a1 * tf::exl3::kW8AccInv;
        v[2] = (float)a2 * tf::exl3::kW8AccInv;
        v[3] = (float)a3 * tf::exl3::kW8AccInv;
    } else {
        if (zero_reuse && lane == 0u) ovf_row[row_id] = 0u;
        long long s[4] = { a0, a1, a2, a3 };
        const uint32_t lim = (n_ovf < tf::exl3::kW8OvfCap) ? n_ovf : tf::exl3::kW8OvfCap;
        for (uint32_t i = 0u; i < lim; ++i) {
            const tf::exl3::W8OvfEntry e = ovf_log[i];
            if constexpr (SOA_ACC) {
                if (e.off == base_off)            s[0] += e.val;
                else if (e.off == base_off + 32u) s[1] += e.val;
                else if (e.off == base_off + 64u) s[2] += e.val;
                else if (e.off == base_off + 96u) s[3] += e.val;
            } else {
                const uint32_t d = e.off - base_off;
                if (d < 4u) s[d] += e.val;
            }
        }
        v[0] = (float)s[0] * tf::exl3::kW8AccInv;
        v[1] = (float)s[1] * tf::exl3::kW8AccInv;
        v[2] = (float)s[2] * tf::exl3::kW8AccInv;
        v[3] = (float)s[3] * tf::exl3::kW8AccInv;
    }
    const uint32_t col = nb * 128u + lane * 4u;
    const tf::exl3::u32x2 *sh_ptr =
        reinterpret_cast<const tf::exl3::u32x2 *>(y_shared + (size_t)m * D + col);
    const tf::exl3::u32x2 sh_raw = NT_LOCAL ? __builtin_nontemporal_load(sh_ptr) : *sh_ptr;
    v[0] = fmaf(sg, __uint_as_float((sh_raw[0] & 0xFFFFu) << 16u), v[0]);
    v[1] = fmaf(sg, __uint_as_float(sh_raw[0] & 0xFFFF0000u), v[1]);
    v[2] = fmaf(sg, __uint_as_float((sh_raw[1] & 0xFFFFu) << 16u), v[2]);
    v[3] = fmaf(sg, __uint_as_float(sh_raw[1] & 0xFFFF0000u), v[3]);
}

template <bool SOA_ACC, bool NT_LOCAL = true>
__global__ void __launch_bounds__(256) q4_tp2_p5_moe_combine_rs_i8g16_k(
    int                        *__restrict__ acc,
    const tf::exl3::W8OvfEntry *__restrict__ ovf_log,
    uint8_t                    *__restrict__ ovf_row,
    unsigned int               *__restrict__ ovf_count,
    const uint16_t             *__restrict__ y_shared,
    const float                *__restrict__ sh_gate,
    float                      *__restrict__ local_out_f32,
    uint16_t                   *__restrict__ peer_recv_base,
    uint32_t                   *__restrict__ peer_flag,
    uint32_t                   *__restrict__ local_flag,
    uint32_t                   *__restrict__ dev_epoch,
    uint32_t                   *__restrict__ dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t M, uint32_t D,
    uint32_t nb0, uint32_t cur_nb, uint32_t slice_idx, uint32_t zero_nb, int is_last_slice
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_M = (M + 1u) >> 1u;
    const uint32_t my_r0 = rank * half_M;
    const uint32_t peer_r0 = (1u - rank) * half_M;
    const uint32_t n_ovf = ovf_count[slice_idx];
    const uint32_t r_per_wg = (cur_nb <= 2u) ? 4u : ((cur_nb <= 4u) ? 2u : 1u);
    const uint32_t nb_step = (r_per_wg == 4u) ? 2u : ((r_per_wg == 2u) ? 4u : 8u);
    const uint32_t wave_r = (r_per_wg == 4u) ? (wave >> 1u) : ((r_per_wg == 2u) ? (wave >> 2u) : 0u);
    const uint32_t nb_w0 = (r_per_wg == 4u) ? (wave & 1u) : ((r_per_wg == 2u) ? (wave & 3u) : wave);

    uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
    uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + slot_u16);

    auto emit_peer = [&](uint32_t r, uint32_t mp, bool p_valid, float p_sg, uint32_t nb_loc, uint32_t nb, bool do_zero) {
        const size_t elem_base = (size_t)r * D + (size_t)nb * 128u;
        if (!p_valid) {
            if ((lane & 3u) == 0u) dst_q[(elem_base >> 4u) + (lane >> 2u)] = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0u) dst_sc[elem_base >> 7u] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            float v[4];
            q4_tp2_p5_combine_i32_4<SOA_ACC, NT_LOCAL>(acc, ovf_log, ovf_row, n_ovf, y_shared, p_sg, nb_loc, nb, mp, M, D, lane, do_zero, v);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            const uint16_t sc_b = float_to_bf16(am * (1.0f / 127.0f) * 1.004f);
            const float sc_q = bf16_to_float(sc_b);
            const float inv = (sc_q > 0.0f) ? __builtin_amdgcn_rcpf(sc_q) : 0.0f;
            const uint32_t q0 = hc_sp_pack4(v[0], v[1], v[2], v[3], inv);
            const uint32_t q1 = __shfl_down(q0, 1, 32);
            const uint32_t q2 = __shfl_down(q0, 2, 32);
            const uint32_t q3 = __shfl_down(q0, 3, 32);
            if ((lane & 3u) == 0u) {
                dst_q[(elem_base >> 4u) + (lane >> 2u)] = make_uint4(q0, q1, q2, q3);
            }
            const uint32_t s32 = (uint32_t)sc_b;
            const uint32_t p0 = s32 | (__shfl_down(s32, 4, 32) << 16u);
            const uint32_t p1 = __shfl_down(p0, 8, 32);
            const uint32_t p2 = __shfl_down(p0, 16, 32);
            const uint32_t p3 = __shfl_down(p1, 16, 32);
            if (lane == 0u) dst_sc[elem_base >> 7u] = make_uint4(p0, p1, p2, p3);
        }
    };
    auto emit_local = [&](uint32_t ml, float l_sg, uint32_t nb_loc, uint32_t nb, bool do_zero) {
        const uint32_t col = nb * 128u + lane * 4u;
        float vl[4];
        q4_tp2_p5_combine_i32_4<SOA_ACC, NT_LOCAL>(acc, ovf_log, ovf_row, n_ovf, y_shared, l_sg, nb_loc, nb, ml, M, D, lane, do_zero, vl);
        const tf::exl3::f32x4 out4 = {vl[0], vl[1], vl[2], vl[3]};
        tf::exl3::f32x4 *lp = reinterpret_cast<tf::exl3::f32x4 *>(local_out_f32 + (size_t)ml * D + col);
        if constexpr (NT_LOCAL) __builtin_nontemporal_store(out4, lp);
        else *lp = out4;
    };

    for (uint32_t r = blockIdx.x * r_per_wg + wave_r; r < half_M; r += gridDim.x * r_per_wg) {
        const uint32_t mp = peer_r0 + r;
        const bool p_valid = (mp < M);
        const float p_sg = p_valid ? __builtin_amdgcn_rcpf(1.0f + __expf(-sh_gate[mp])) : 0.0f;
        const uint32_t ml = my_r0 + r;
        const bool l_valid = (ml < M);
        const float l_sg = l_valid ? __builtin_amdgcn_rcpf(1.0f + __expf(-sh_gate[ml])) : 0.0f;
        for (uint32_t nb_loc = nb_w0; nb_loc < cur_nb; nb_loc += nb_step) {
            const uint32_t nb = nb0 + nb_loc;
            const bool do_zero = (nb_loc < zero_nb);
            emit_peer(r, mp, p_valid, p_sg, nb_loc, nb, do_zero);
            if (l_valid) emit_local(ml, l_sg, nb_loc, nb, do_zero);
        }
    }
    if (!is_last_slice) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
            == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
#else
    (void)acc; (void)ovf_log; (void)ovf_row; (void)ovf_count; (void)y_shared; (void)sh_gate;
    (void)local_out_f32; (void)peer_recv_base; (void)peer_flag; (void)local_flag;
    (void)dev_epoch; (void)dev_block_done; (void)rank; (void)slot_u16; (void)M; (void)D;
    (void)nb0; (void)cur_nb; (void)slice_idx; (void)zero_nb; (void)is_last_slice;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

#endif /* Q4_TP2_P5_PF_MOE_HPP */
