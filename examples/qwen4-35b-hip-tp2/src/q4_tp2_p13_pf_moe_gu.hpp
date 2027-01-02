/*
 * q4_tp2_p13_pf_moe_gu.hpp — Pass-13 256T BM=128, BN=256 (2 WGs/CU, nb=0,1 parallel) MoE
 * Gate/Up W4A8 Kernels for RDNA4 (gfx1201):
 *   Combines 2 WGs/CU barrier/memory latency hiding (`256T`, `16-19 KiB` LDS, `8w/EU`, 0 spills)
 *   with 1x `xg_q`/`xu_q` HBM read (halves activation reads: -10.74 GB/step at M=8192, -2.68 GB
 *   at M=2048). For `moe_bm=256` (`grid.x=4`, `sub_m=bx&1`, `mat=bx>>1`), `sub_m=0,1` co-execute
 *   on the same expert `e` and hit its 262 KiB weights in 64 MiB MALL (`USE_NT_W=false`).
 * Included by q4_tp2_prefill_moe_sp.hpp.
 */
#ifndef Q4_TP2_P13_PF_MOE_GU_HPP
#define Q4_TP2_P13_PF_MOE_GU_HPP

namespace {

#if TF_DEVICE_WMMA_GFX12
#define Q4_TP2_P13_GU256_8 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define Q4_TP2_P13_GU256_6 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
#else
#define Q4_TP2_P13_GU256_8 __launch_bounds__(256)
#define Q4_TP2_P13_GU256_6 __launch_bounds__(256)
#endif

template <int K2, bool USE_NT_W>
static __device__ __forceinline__ void q4_tp2_p13_moe_gu_128x256_256t_body(
    const tf::exl3::Exl3W4A8MoeGateUpSplitArgs &a
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    constexpr int BM = 128, MT = 8;
    const int bx = static_cast<int>(blockIdx.x);
    const int mat = (gridDim.x == 4u) ? (bx >> 1) : bx;
    const int sub_m = (gridDim.x == 4u) ? (bx & 1) : 0;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int item_first = uniform_i32(a.items[3 * item + 1]);
    const int item_cnt = uniform_i32(a.items[3 * item + 2]);
    const int r_start = sub_m * BM;
    if (r_start >= item_cnt) return;
    const int first = item_first + r_start;
    const int cnt = min(BM, item_cnt - r_start);

    const bool use_u = (mat != 0) && (a.xu_q != nullptr);
    const uint32_t *t_e = uniform_ptr(
        (mat ? a.tu_base : a.tg_base) + static_cast<long long>(e) * a.stride_e);
    void *yout = mat ? a.u_out : a.g_out;

    constexpr int TW = 4 * K2;
    constexpr int PAD = w4a8_moe_pad<K2>();
    constexpr int WSTRIDE = TW + PAD;
    constexpr int kW16Words = 8 * WSTRIDE;
    constexpr int kW32Words = 16 * WSTRIDE;
    constexpr int kWVecsPerWave = TW / 4;
    constexpr int kWVecsPerKs = 8 * kWVecsPerWave;
    constexpr int kW32Vec4 = 2 * kWVecsPerKs;   /* 128 (K2=8) or 160 (K2=10) */
    constexpr int kTotWVec4 = 2 * kW32Vec4;     /* 256 (K2=8) or 320 (K2=10) */
    constexpr int kPadVecs = PAD / 4;

    union StageMem {
        struct { int8_t xs[2][BM * 32]; uint32_t ws[2][2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; float sc[BM]; float sm[BM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5), lane = tid & 31;

    const int xr = tid >> 1, xc = tid & 1, r_s = min(xr, cnt - 1), n_k32 = a.K >> 5;
    const int8_t *xb = uniform_ptr((use_u ? a.xu_q : a.xg_q) + static_cast<long long>(first) * a.K);
    const int x_rel = r_s * a.K + xc * 16;

    auto decode_w = [&](int idx, int &b_nb, int &lds_off, int &g_off, bool &pad_ok) {
        b_nb = (idx >= kW32Vec4) ? 1 : 0;
        const int b_t = idx - b_nb * kW32Vec4;
        const int wk_t = b_t / kWVecsPerKs;
        const int in_ks = b_t - wk_t * kWVecsPerKs;
        const int w_wave = in_ks / kWVecsPerWave;
        const int w_q = in_ks - w_wave * kWVecsPerWave;
        lds_off = (wk_t * 8 + w_wave) * WSTRIDE + w_q * 4;
        pad_ok = (w_q < kPadVecs);
        g_off = b_nb * static_cast<int>(a.stride_nb)
              + wk_t * static_cast<int>(a.stride_k) + in_ks * 4;
    };
    int nb0 = 0, lds0 = 0, goff0 = 0; bool pad0 = false;
    decode_w(tid, nb0, lds0, goff0, pad0);
    int nb1 = 0, lds1 = 0, goff1 = 0; bool pad1 = false;
    const bool has_w1 = (kTotWVec4 > 256) && (tid + 256 < kTotWVec4);
    if (has_w1) decode_w(tid + 256, nb1, lds1, goff1, pad1);

    u32x4 rx{}, rw0{}, rw1{};
    auto load_w4 = [&](const u32x4 *vp) -> u32x4 {
        return USE_NT_W ? __builtin_nontemporal_load(gl(vp)) : *gl(vp);
    };
    auto fetch_step = [&](int k32) {
        rx = *gl(reinterpret_cast<const u32x4 *>(xb + x_rel + k32 * 32));
        const uint32_t *tb = t_e + static_cast<long long>(k32) * (2 * a.stride_k);
        rw0 = load_w4(reinterpret_cast<const u32x4 *>(tb + goff0));
        if (has_w1) rw1 = load_w4(reinterpret_cast<const u32x4 *>(tb + goff1));
    };
    auto stash_step = [&](int buf) {
        store_x32_swiz(sm.k.xs[buf], xr, xc, rx);
        *reinterpret_cast<u32x4 *>(sm.k.ws[buf][nb0] + lds0) = rw0;
        if constexpr (PAD > 0) {
            if (pad0) *reinterpret_cast<u32x4 *>(sm.k.ws[buf][nb0] + lds0 + TW) = rw0;
        }
        if (has_w1) {
            *reinterpret_cast<u32x4 *>(sm.k.ws[buf][nb1] + lds1) = rw1;
            if constexpr (PAD > 0) {
                if (pad1) *reinterpret_cast<u32x4 *>(sm.k.ws[buf][nb1] + lds1 + TW) = rw1;
            }
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    const int active_mt = uniform_i32((cnt + 15) >> 4);
    WmmaI8::Acc dot0[MT], dot1[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) { dot0[i] = WmmaI8::Acc{}; dot1[i] = WmmaI8::Acc{}; }
    stash_step(0);
    lds_barrier();

    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[0], 0, sm.k.ws[0][0] + wave * WSTRIDE, win, dot0, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[0], 0, sm.k.ws[0][1] + wave * WSTRIDE, win, dot1, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[0], 1, sm.k.ws[0][0] + kW16Words + wave * WSTRIDE, win, dot0, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[0], 1, sm.k.ws[0][1] + kW16Words + wave * WSTRIDE, win, dot1, active_mt, lane);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[1], 0, sm.k.ws[1][0] + wave * WSTRIDE, win, dot0, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[1], 0, sm.k.ws[1][1] + wave * WSTRIDE, win, dot1, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[1], 1, sm.k.ws[1][0] + kW16Words + wave * WSTRIDE, win, dot0, active_mt, lane);
        w4a8_step32_mirror_sk<WmmaI8, K2, MT, 2>(sm.k.xs[1], 1, sm.k.ws[1][1] + kW16Words + wave * WSTRIDE, win, dot1, active_mt, lane);
        if (k32 + 2 < n_k32) { stash_step(0); lds_barrier(); }
    }
    lds_barrier();

    const float *x_scale = use_u ? a.xu_scale : a.xg_scale;
    const float *x_sum = use_u ? a.xu_sum : a.xg_sum;
    if (tid < BM) {
        const bool rok = tid < cnt;
        sm.e.sc[tid] = rok ? (kW8Scale * x_scale[first + tid]) : 0.f;
        sm.e.sm[tid] = rok ? (kW8Bias * x_sum[first + tid]) : 0.f;
    }
    lds_barrier();

    const int h = lane >> 4, col = wave * 16 + (lane & 15);
    const __half *svh_e = (mat ? a.svh_u : a.svh_g) + static_cast<long long>(e) * a.N;
    float sv0[4], sv1[4];
    load4_f16(svh_e, 4 * lane, sv0);
    load4_f16(svh_e, 128 + 4 * lane, sv1);
#pragma unroll
    for (int j = 0; j < 4; ++j) { sv0[j] *= kHadScale; sv1[j] *= kHadScale; }

    auto emit_nb = [&](int eb, int i, const WmmaI8::Acc &d, int col0, const float (&sv)[4],
                       const float (&scv)[8], const float (&smv)[8]) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = 8 * h + r;
            sm.e.epi[eb][rloc][col ^ ((rloc & 1) << 4)] = __builtin_fmaf(scv[r], static_cast<float>(d[r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const int col_lds = (4 * lane) ^ ((rloc & 1) << 4);
                const f32x4 u4 = *reinterpret_cast<const f32x4 *>(sm.e.epi[eb][rloc] + col_lds);
                float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                fwht128(v, lane);
                const h4 o = {
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(v[0] * sv[0], -65504.f), 65504.f))),
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(v[1] * sv[1], -65504.f), 65504.f))),
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(v[2] * sv[2], -65504.f), 65504.f))),
                    static_cast<_Float16>(__float2half_rn(fminf(fmaxf(v[3] * sv[3], -65504.f), 65504.f))),
                };
                const long long off = static_cast<long long>(first + row) * a.N + col0;
                *reinterpret_cast<u32x2 *>(static_cast<uint16_t *>(yout) + off) = __builtin_bit_cast(u32x2, o);
            }
        }
    };

#pragma clang loop unroll(full)
    for (int i = 0; i < MT; ++i) {
        if (16 * i >= cnt) break;
        const int rbase = 16 * i + 8 * h;
        const f32x4 sc0 = *reinterpret_cast<const f32x4 *>(sm.e.sc + rbase);
        const f32x4 sc1 = *reinterpret_cast<const f32x4 *>(sm.e.sc + rbase + 4);
        const f32x4 sm0 = *reinterpret_cast<const f32x4 *>(sm.e.sm + rbase);
        const f32x4 sm1 = *reinterpret_cast<const f32x4 *>(sm.e.sm + rbase + 4);
        const float scv[8] = {sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3]};
        const float smv[8] = {sm0[0], sm0[1], sm0[2], sm0[3], sm1[0], sm1[1], sm1[2], sm1[3]};
        emit_nb(0, i, dot0[i], 4 * lane, sv0, scv, smv);
        emit_nb(1, i, dot1[i], 128 + 4 * lane, sv1, scv, smv);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void Q4_TP2_P13_GU256_8
q4_tp2_p13_moe_gu_128x256_nt_k8(const tf::exl3::Exl3W4A8MoeGateUpSplitArgs a) {
    q4_tp2_p13_moe_gu_128x256_256t_body<8, true>(a);
}
__global__ void Q4_TP2_P13_GU256_6
q4_tp2_p13_moe_gu_128x256_nt_k10(const tf::exl3::Exl3W4A8MoeGateUpSplitArgs a) {
    q4_tp2_p13_moe_gu_128x256_256t_body<10, true>(a);
}

} /* anonymous namespace */
#endif /* Q4_TP2_P13_PF_MOE_GU_HPP */
