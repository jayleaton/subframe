/*
 * q4_tp2_prefill_router.hpp — Native 1-term FP16 WMMA MoE Router + DPP top-8 + softmax
 * for RDNA4 (gfx1201). Exact FP16 weights with 20 KiB LDS (2 WGs/CU) and half the K-loop
 * barriers vs 2-term split BF16 WMMA. Included by q4_tp2_w10_hc_sp.hip.
 */
#ifndef Q4_TP2_PREFILL_ROUTER_HPP
#define Q4_TP2_PREFILL_ROUTER_HPP

#include "exl3/exl3_w4a8_common.hpp"

namespace {

constexpr int kQ4RtBM = 64;
constexpr int kQ4RtBN = 256;
constexpr int kQ4RtEpiRows = 16;
constexpr int kQ4RtLogLd = kQ4RtBN + 4;

struct Q4Tp2RouterArgs {
    const void *x;
    const uint16_t *rows16;
    uint32_t *pick;
    float *wts;
    float *sh_raw;
    int M, K, experts, top_k, wts_stride;
};

static __device__ __forceinline__ int q4_rt_swiz32_c8(int r, int c8) { return r * 32 + ((c8 ^ (r & 3)) * 8); }

static __device__ __forceinline__ void q4_rt_wave_argmax_f32(float &bv, int &bi) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) {
        const float ov = __uint_as_float(xchg(__float_as_uint(bv)));
        const int oi = static_cast<int>(xchg(static_cast<uint32_t>(bi)));
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(bv, m, 32);
        const int oi = __shfl_xor(bi, m, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
#endif
}

#if TF_DEVICE_WMMA_GFX12
using q4_rt_f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using q4_rt_f32x8 = float __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ tf::exl3::u32x4 q4_tp2_bf16x8_to_f16x8(tf::exl3::u32x4 b) {
    tf::exl3::u32x4 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f0 = fminf(fmaxf(__uint_as_float((b[i] & 0xFFFFu) << 16u), -65504.f), 65504.f);
        const float f1 = fminf(fmaxf(__uint_as_float(b[i] & 0xFFFF0000u), -65504.f), 65504.f);
        out[i] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(f0, f1)));
    }
    return out;
}

static __device__ __forceinline__ void q4_rt_select_epilogue(
    const Q4Tp2RouterArgs &a,
    float (&slog)[kQ4RtEpiRows][kQ4RtLogLd], const float (&sh_log)[kQ4RtBM],
    const q4_rt_f32x8 (&acc)[2][4], int m0, int cnt, int wr, int wc,
    int wave, int lane, int h, int c
) {
    using namespace tf::exl3;
    auto select_16 = [&](int rp) {
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            if (rp + rloc >= cnt) continue;
            const long long grow = m0 + rp + rloc;
            float v0 = (lane < a.experts) ? slog[rloc][lane] : -__builtin_inff();
            float v1 = (lane + 32 < a.experts) ? slog[rloc][lane + 32] : -__builtin_inff();
            float v2 = (lane + 64 < a.experts) ? slog[rloc][lane + 64] : -__builtin_inff();
            float v3 = (lane + 96 < a.experts) ? slog[rloc][lane + 96] : -__builtin_inff();
            float v4 = (lane + 128 < a.experts) ? slog[rloc][lane + 128] : -__builtin_inff();
            float v5 = (lane + 160 < a.experts) ? slog[rloc][lane + 160] : -__builtin_inff();
            float v6 = (lane + 192 < a.experts) ? slog[rloc][lane + 192] : -__builtin_inff();
            float v7 = (lane + 224 < a.experts) ? slog[rloc][lane + 224] : -__builtin_inff();
            float my_v = -__builtin_inff();
            int my_i = 0;
            for (int k = 0; k < a.top_k; ++k) {
                float bv = v0;
                int bi = lane;
                auto upd = [&](float val, int idx) {
                    if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
                };
                upd(v1, lane + 32); upd(v2, lane + 64); upd(v3, lane + 96);
                upd(v4, lane + 128); upd(v5, lane + 160); upd(v6, lane + 192); upd(v7, lane + 224);
                q4_rt_wave_argmax_f32(bv, bi);
                if (lane == k) { my_v = bv; my_i = bi; }
                if (lane == bi) v0 = -__builtin_inff(); if (lane + 32 == bi) v1 = -__builtin_inff();
                if (lane + 64 == bi) v2 = -__builtin_inff(); if (lane + 96 == bi) v3 = -__builtin_inff();
                if (lane + 128 == bi) v4 = -__builtin_inff(); if (lane + 160 == bi) v5 = -__builtin_inff();
                if (lane + 192 == bi) v6 = -__builtin_inff(); if (lane + 224 == bi) v7 = -__builtin_inff();
            }
            const float top0 = __uint_as_float(static_cast<uint32_t>(
                __builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(my_v)), 0)));
            const float my_ex = (lane < a.top_k) ? expf(my_v - top0) : 0.f;
            const float total = wave_sum_f32(my_ex);
            if (lane < a.top_k) {
                a.pick[grow * a.top_k + lane] = static_cast<uint32_t>(my_i);
                a.wts[grow * a.wts_stride + lane] = bf16r(my_ex / total);
            }
            if (lane == 0) {
                const float raw = sh_log[rp + rloc];
                if (a.sh_raw != nullptr) a.sh_raw[grow] = raw;
                if (a.wts_stride > a.top_k) {
                    const float g = bf16r(raw);
                    a.wts[grow * a.wts_stride + a.top_k] = bf16r(1.f / (1.f + expf(-g)));
                }
            }
        }
    };
    auto run_pass = [&](int tw, int rp, const q4_rt_f32x8 (&row_acc)[4]) {
        if (rp >= cnt) return;
        lds_barrier();
        if (wr == tw) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wc * 64 + 16 * j + c;
#pragma unroll
                for (int e = 0; e < 8; ++e) slog[8 * h + e][col] = row_acc[j][e];
            }
        }
        lds_barrier();
        select_16(rp);
    };
    run_pass(0, 0, acc[0]);
    run_pass(0, 16, acc[1]);
    run_pass(1, 32, acc[0]);
    run_pass(1, 48, acc[1]);
}
#endif

/* Native 1-term FP16 WMMA router (64x256x32, 20 KiB LDS -> 2 WGs/CU on gfx1201, exact F16 W). */
__global__ void __launch_bounds__(256)
q4_tp2_router16_f16_wmma_k(const Q4Tp2RouterArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int m0 = static_cast<int>(blockIdx.y) * kQ4RtBM;
    const int cnt = min(kQ4RtBM, a.M - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct { uint16_t xs[kQ4RtBM * 32]; uint16_t ws[kQ4RtBN * 32]; } k;
        struct { float slog[kQ4RtEpiRows][kQ4RtLogLd]; float sh_log[kQ4RtBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int wr = wave >> 2, wc = wave & 3, h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 2, c8 = tid & 3, steps = a.K / 32;
    const u32x4 *xsrc = reinterpret_cast<const u32x4 *>(
                            static_cast<const uint16_t *>(a.x) + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) + c8;
    const uint16_t *w_sh = a.rows16 + static_cast<long long>(a.experts) * a.K;
    const bool load_sh = (wc == 0) && (c == 0);

    q4_rt_f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = q4_rt_f32x8{};
    q4_rt_f32x8 sh_acc[2] = {q4_rt_f32x8{}, q4_rt_f32x8{}};

    u32x4 rx{}, rw[4];
    q4_rt_f16x8 sh0{}, sh1{};
    auto fetch = [&](int step) {
        const int koff = step * 32 + c8 * 8;
        rx = *gl(xsrc + step * 4);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint16_t *p = a.rows16 + static_cast<long long>(min(r0 + 64 * q, a.experts - 1)) * a.K + koff;
            rw[q] = *gl(reinterpret_cast<const u32x4 *>(p));
        }
        if (load_sh) {
            const uint16_t *sp = w_sh + step * 32 + h * 8;
            sh0 = __builtin_bit_cast(q4_rt_f16x8, *gl(reinterpret_cast<const u32x4 *>(sp)));
            sh1 = __builtin_bit_cast(q4_rt_f16x8, *gl(reinterpret_cast<const u32x4 *>(sp + 16)));
        }
    };
    auto stash = [&]() {
        *reinterpret_cast<u32x4 *>(sm.k.xs + q4_rt_swiz32_c8(r0, c8)) = q4_tp2_bf16x8_to_f16x8(rx);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + 64 * q, off = q4_rt_swiz32_c8(r, c8);
            *reinterpret_cast<u32x4 *>(sm.k.ws + off) = (r < a.experts) ? rw[q] : u32x4{0, 0, 0, 0};
        }
    };

    const int arow = wr * 32 + c, bcol = wc * 64 + c;
    fetch(0);
    stash();
    lds_barrier();
    for (int step = 0; step < steps; ++step) {
        const q4_rt_f16x8 cur_sh0 = sh0, cur_sh1 = sh1;
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 2 + h;
            const q4_rt_f16x8 a0 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.xs + q4_rt_swiz32_c8(arow, kc));
            const q4_rt_f16x8 a1 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.xs + q4_rt_swiz32_c8(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const q4_rt_f16x8 b0 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.ws + q4_rt_swiz32_c8(bcol + 16 * j, kc));
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][j]);
            }
            if (wc == 0) {
                const q4_rt_f16x8 sb = ks ? cur_sh1 : cur_sh0;
                sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, sb, sh_acc[0]);
                sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, sb, sh_acc[1]);
            }
        }
        if (step + 1 < steps) { lds_barrier(); stash(); lds_barrier(); }
    }
    lds_barrier();

    if (load_sh) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.e.sh_log[wr * 32 + 8 * h + e] = sh_acc[0][e];
            sm.e.sh_log[wr * 32 + 16 + 8 * h + e] = sh_acc[1][e];
        }
    }
    q4_rt_select_epilogue(a, sm.e.slog, sm.e.sh_log, acc, m0, cnt, wr, wc, wave, lane, h, c);
#else
    (void)a;
    __builtin_trap();
#endif
}

/* 128B-coalesced BK=64 paired-fetch 512T 128x256 FP16 WMMA router (48 KiB LDS, 32 WMMAs/fetch). */
__global__ void __launch_bounds__(512)
q4_tp2_router16_f16_wmma_512_k(const Q4Tp2RouterArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    constexpr int kBM = 128;
    constexpr int kEpi = 32;
    const int m0 = static_cast<int>(blockIdx.y) * kBM;
    const int cnt = min(kBM, a.M - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct { uint16_t xs[2][kBM * 32]; uint16_t ws[2][kQ4RtBN * 32]; } k;
        struct { float slog[kEpi][kQ4RtLogLd]; float sh_log[kBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int wr = uniform_i32(wave >> 2), wc = uniform_i32(wave & 3), h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 3, c8_64 = tid & 7, is_hi = c8_64 >> 2, c8 = c8_64 & 3, steps64 = a.K >> 6;
    const uint16_t *x16 = static_cast<const uint16_t *>(a.x);
    const u32x4 *xsrc0 = reinterpret_cast<const u32x4 *>(x16 + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) + c8_64;
    const u32x4 *xsrc1 = reinterpret_cast<const u32x4 *>(x16 + static_cast<long long>(m0 + min(r0 + 64, cnt - 1)) * a.K) + c8_64;
    const uint16_t *w_sh = a.rows16 + static_cast<long long>(a.experts) * a.K;
    const int sh_ks = uniform_i32(wc >> 1), sh_mt = uniform_i32(wc & 1);
    const bool load_sh = (c == 0);
    const u32x4 *wsrc0 = reinterpret_cast<const u32x4 *>(a.rows16 + static_cast<long long>(min(r0, a.experts - 1)) * a.K) + c8_64;
    const u32x4 *wsrc1 = reinterpret_cast<const u32x4 *>(a.rows16 + static_cast<long long>(min(r0 + 64, a.experts - 1)) * a.K) + c8_64;
    const u32x4 *wsrc2 = reinterpret_cast<const u32x4 *>(a.rows16 + static_cast<long long>(min(r0 + 128, a.experts - 1)) * a.K) + c8_64;
    const u32x4 *wsrc3 = reinterpret_cast<const u32x4 *>(a.rows16 + static_cast<long long>(min(r0 + 192, a.experts - 1)) * a.K) + c8_64;

    q4_rt_f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = q4_rt_f32x8{};
    q4_rt_f32x8 sh_acc = q4_rt_f32x8{};

    u32x4 rx0{}, rx1{}, rw0{}, rw1{}, rw2{}, rw3{};
    q4_rt_f16x8 sh_w0{}, sh_w1{};
    auto fetch64 = [&](int k64) {
        const int off8 = k64 * 8;
        rx0 = *gl(xsrc0 + off8); rx1 = *gl(xsrc1 + off8);
        rw0 = *gl(wsrc0 + off8); rw1 = *gl(wsrc1 + off8);
        rw2 = *gl(wsrc2 + off8); rw3 = *gl(wsrc3 + off8);
        if (load_sh) {
            const uint16_t *sp = w_sh + k64 * 64 + sh_ks * 16 + h * 8;
            sh_w0 = __builtin_bit_cast(q4_rt_f16x8, *gl(reinterpret_cast<const u32x4 *>(sp)));
            sh_w1 = __builtin_bit_cast(q4_rt_f16x8, *gl(reinterpret_cast<const u32x4 *>(sp + 32)));
        }
    };
    const int sw0 = q4_rt_swiz32_c8(r0, c8), sw1 = q4_rt_swiz32_c8(r0 + 64, c8);
    const int sw2 = q4_rt_swiz32_c8(r0 + 128, c8), sw3 = q4_rt_swiz32_c8(r0 + 192, c8);
    auto stash64 = [&]() {
        *reinterpret_cast<u32x4 *>(sm.k.xs[is_hi] + sw0) = q4_tp2_bf16x8_to_f16x8(rx0);
        *reinterpret_cast<u32x4 *>(sm.k.xs[is_hi] + sw1) = q4_tp2_bf16x8_to_f16x8(rx1);
        *reinterpret_cast<u32x4 *>(sm.k.ws[is_hi] + sw0) = (r0 < a.experts) ? rw0 : u32x4{0, 0, 0, 0};
        *reinterpret_cast<u32x4 *>(sm.k.ws[is_hi] + sw1) = (r0 + 64 < a.experts) ? rw1 : u32x4{0, 0, 0, 0};
        *reinterpret_cast<u32x4 *>(sm.k.ws[is_hi] + sw2) = (r0 + 128 < a.experts) ? rw2 : u32x4{0, 0, 0, 0};
        *reinterpret_cast<u32x4 *>(sm.k.ws[is_hi] + sw3) = (r0 + 192 < a.experts) ? rw3 : u32x4{0, 0, 0, 0};
    };

    const int arow = wr * 32 + c, bcol = wc * 64 + c;
    auto compute32 = [&](int sub, q4_rt_f16x8 cur_sh) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 2 + h;
            const q4_rt_f16x8 a0 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.xs[sub] + q4_rt_swiz32_c8(arow, kc));
            const q4_rt_f16x8 a1 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.xs[sub] + q4_rt_swiz32_c8(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const q4_rt_f16x8 b0 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.ws[sub] + q4_rt_swiz32_c8(bcol + 16 * j, kc));
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][j]);
            }
            if (ks == sh_ks) {
                sh_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sh_mt ? a1 : a0, cur_sh, sh_acc);
            }
        }
    };

    fetch64(0);
    stash64();
    lds_barrier();
    for (int k64 = 0; k64 < steps64; ++k64) {
        const q4_rt_f16x8 cur_sh0 = sh_w0, cur_sh1 = sh_w1;
        if (k64 + 1 < steps64) fetch64(k64 + 1);
        compute32(0, cur_sh0);
        compute32(1, cur_sh1);
        if (k64 + 1 < steps64) { lds_barrier(); stash64(); lds_barrier(); }
    }
    lds_barrier();

    if (load_sh && sh_ks == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.e.sh_log[wr * 32 + sh_mt * 16 + 8 * h + e] = sh_acc[e];
    }
    lds_barrier();
    if (load_sh && sh_ks == 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.e.sh_log[wr * 32 + sh_mt * 16 + 8 * h + e] += sh_acc[e];
    }

    auto select_32 = [&](int rp) {
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 16 * p;
            if (rp + rloc >= cnt) continue;
            const long long grow = m0 + rp + rloc;
            float v0 = (lane < a.experts) ? sm.e.slog[rloc][lane] : -__builtin_inff();
            float v1 = (lane + 32 < a.experts) ? sm.e.slog[rloc][lane + 32] : -__builtin_inff();
            float v2 = (lane + 64 < a.experts) ? sm.e.slog[rloc][lane + 64] : -__builtin_inff();
            float v3 = (lane + 96 < a.experts) ? sm.e.slog[rloc][lane + 96] : -__builtin_inff();
            float v4 = (lane + 128 < a.experts) ? sm.e.slog[rloc][lane + 128] : -__builtin_inff();
            float v5 = (lane + 160 < a.experts) ? sm.e.slog[rloc][lane + 160] : -__builtin_inff();
            float v6 = (lane + 192 < a.experts) ? sm.e.slog[rloc][lane + 192] : -__builtin_inff();
            float v7 = (lane + 224 < a.experts) ? sm.e.slog[rloc][lane + 224] : -__builtin_inff();
            float my_v = -__builtin_inff();
            int my_i = 0;
            for (int k = 0; k < a.top_k; ++k) {
                float bv = v0;
                int bi = lane;
                auto upd = [&](float val, int idx) {
                    if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
                };
                upd(v1, lane + 32); upd(v2, lane + 64); upd(v3, lane + 96);
                upd(v4, lane + 128); upd(v5, lane + 160); upd(v6, lane + 192); upd(v7, lane + 224);
                q4_rt_wave_argmax_f32(bv, bi);
                if (lane == k) { my_v = bv; my_i = bi; }
                if (lane == bi) v0 = -__builtin_inff(); if (lane + 32 == bi) v1 = -__builtin_inff();
                if (lane + 64 == bi) v2 = -__builtin_inff(); if (lane + 96 == bi) v3 = -__builtin_inff();
                if (lane + 128 == bi) v4 = -__builtin_inff(); if (lane + 160 == bi) v5 = -__builtin_inff();
                if (lane + 192 == bi) v6 = -__builtin_inff(); if (lane + 224 == bi) v7 = -__builtin_inff();
            }
            const float top0 = __uint_as_float(static_cast<uint32_t>(
                __builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(my_v)), 0)));
            const float my_ex = (lane < a.top_k) ? expf(my_v - top0) : 0.f;
            const float total = wave_sum_f32(my_ex);
            if (lane < a.top_k) {
                a.pick[grow * a.top_k + lane] = static_cast<uint32_t>(my_i);
                a.wts[grow * a.wts_stride + lane] = bf16r(my_ex / total);
            }
            if (lane == 0) {
                const float raw = sm.e.sh_log[rp + rloc];
                if (a.sh_raw != nullptr) a.sh_raw[grow] = raw;
                if (a.wts_stride > a.top_k) {
                    const float g = bf16r(raw);
                    a.wts[grow * a.wts_stride + a.top_k] = bf16r(1.f / (1.f + expf(-g)));
                }
            }
        }
    };

#pragma unroll
    for (int tw = 0; tw < 4; ++tw) {
        const int rp = tw * 32;
        if (rp >= cnt) break;
        lds_barrier();
        if (wr == tw) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wc * 64 + 16 * j + c;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sm.e.slog[8 * h + e][col] = acc[0][j][e];
                    sm.e.slog[16 + 8 * h + e][col] = acc[1][j][e];
                }
            }
        }
        lds_barrier();
        select_32(rp);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

/* Full-CU 2K FP16 WMMA router (BM=32, BN=256, BK=32, 18 KiB LDS -> 48 WGs at 1516, 64 at 2048). */
__global__ void __launch_bounds__(256)
q4_tp2_router16_f16_wmma_bm32_k(const Q4Tp2RouterArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    constexpr int kBM = 32;
    const int m0 = static_cast<int>(blockIdx.y) * kBM;
    const int cnt = min(kBM, a.M - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct { uint16_t xs[kBM * 32]; uint16_t ws[kQ4RtBN * 32]; } k;
        struct { float slog[kQ4RtEpiRows][kQ4RtLogLd]; float sh_log[kBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int wr = wave >> 2, wc = wave & 3, h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 2, c8 = tid & 3, steps = a.K / 32;
    const bool load_x = (r0 < kBM);
    const u32x4 *xsrc = reinterpret_cast<const u32x4 *>(
        static_cast<const uint16_t *>(a.x) + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) + c8;
    const uint16_t *w_sh = a.rows16 + static_cast<long long>(a.experts) * a.K;
    const bool load_sh = (wc == 0) && (c == 0);

    q4_rt_f32x8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = q4_rt_f32x8{};
    q4_rt_f32x8 sh_acc = q4_rt_f32x8{};

    u32x4 rx{}, rw[4];
    q4_rt_f16x8 sh0{}, sh1{};
    auto fetch = [&](int step) {
        const int koff = step * 32 + c8 * 8;
        if (load_x) rx = *gl(xsrc + step * 4);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint16_t *p = a.rows16 + static_cast<long long>(min(r0 + 64 * q, a.experts - 1)) * a.K + koff;
            rw[q] = *gl(reinterpret_cast<const u32x4 *>(p));
        }
        if (load_sh) {
            const uint16_t *sp = w_sh + step * 32 + h * 8;
            sh0 = __builtin_bit_cast(q4_rt_f16x8, *gl(reinterpret_cast<const u32x4 *>(sp)));
            sh1 = __builtin_bit_cast(q4_rt_f16x8, *gl(reinterpret_cast<const u32x4 *>(sp + 16)));
        }
    };
    auto stash = [&]() {
        if (load_x) *reinterpret_cast<u32x4 *>(sm.k.xs + q4_rt_swiz32_c8(r0, c8)) = q4_tp2_bf16x8_to_f16x8(rx);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + 64 * q, off = q4_rt_swiz32_c8(r, c8);
            *reinterpret_cast<u32x4 *>(sm.k.ws + off) = (r < a.experts) ? rw[q] : u32x4{0, 0, 0, 0};
        }
    };

    const int arow = wr * 16 + c, bcol = wc * 64 + c;
    fetch(0);
    stash();
    lds_barrier();
    for (int step = 0; step < steps; ++step) {
        const q4_rt_f16x8 cur_sh0 = sh0, cur_sh1 = sh1;
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 2 + h;
            const q4_rt_f16x8 a0 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.xs + q4_rt_swiz32_c8(arow, kc));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const q4_rt_f16x8 b0 = *reinterpret_cast<const q4_rt_f16x8 *>(sm.k.ws + q4_rt_swiz32_c8(bcol + 16 * j, kc));
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[j]);
            }
            if (wc == 0) {
                const q4_rt_f16x8 sb = ks ? cur_sh1 : cur_sh0;
                sh_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, sb, sh_acc);
            }
        }
        if (step + 1 < steps) { lds_barrier(); stash(); lds_barrier(); }
    }
    lds_barrier();

    if (load_sh) {
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.e.sh_log[wr * 16 + 8 * h + e] = sh_acc[e];
    }
    for (int tw = 0; tw < 2; ++tw) {
        const int rp = tw * 16;
        if (rp >= cnt) break;
        lds_barrier();
        if (wr == tw) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wc * 64 + 16 * j + c;
#pragma unroll
                for (int e = 0; e < 8; ++e) sm.e.slog[8 * h + e][col] = acc[j][e];
            }
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            if (rp + rloc >= cnt) continue;
            const long long grow = m0 + rp + rloc;
            float v0 = (lane < a.experts) ? sm.e.slog[rloc][lane] : -__builtin_inff();
            float v1 = (lane + 32 < a.experts) ? sm.e.slog[rloc][lane + 32] : -__builtin_inff();
            float v2 = (lane + 64 < a.experts) ? sm.e.slog[rloc][lane + 64] : -__builtin_inff();
            float v3 = (lane + 96 < a.experts) ? sm.e.slog[rloc][lane + 96] : -__builtin_inff();
            float v4 = (lane + 128 < a.experts) ? sm.e.slog[rloc][lane + 128] : -__builtin_inff();
            float v5 = (lane + 160 < a.experts) ? sm.e.slog[rloc][lane + 160] : -__builtin_inff();
            float v6 = (lane + 192 < a.experts) ? sm.e.slog[rloc][lane + 192] : -__builtin_inff();
            float v7 = (lane + 224 < a.experts) ? sm.e.slog[rloc][lane + 224] : -__builtin_inff();
            float my_v = -__builtin_inff();
            int my_i = 0;
            for (int k = 0; k < a.top_k; ++k) {
                float bv = v0; int bi = lane;
                auto upd = [&](float val, int idx) { if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; } };
                upd(v1, lane + 32); upd(v2, lane + 64); upd(v3, lane + 96);
                upd(v4, lane + 128); upd(v5, lane + 160); upd(v6, lane + 192); upd(v7, lane + 224);
                q4_rt_wave_argmax_f32(bv, bi);
                if (lane == k) { my_v = bv; my_i = bi; }
                if (lane == bi) v0 = -__builtin_inff(); if (lane + 32 == bi) v1 = -__builtin_inff();
                if (lane + 64 == bi) v2 = -__builtin_inff(); if (lane + 96 == bi) v3 = -__builtin_inff();
                if (lane + 128 == bi) v4 = -__builtin_inff(); if (lane + 160 == bi) v5 = -__builtin_inff();
                if (lane + 192 == bi) v6 = -__builtin_inff(); if (lane + 224 == bi) v7 = -__builtin_inff();
            }
            const float top0 = __uint_as_float(static_cast<uint32_t>(
                __builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(my_v)), 0)));
            const float my_ex = (lane < a.top_k) ? expf(my_v - top0) : 0.f;
            const float total = wave_sum_f32(my_ex);
            if (lane < a.top_k) {
                a.pick[grow * a.top_k + lane] = static_cast<uint32_t>(my_i);
                a.wts[grow * a.wts_stride + lane] = bf16r(my_ex / total);
            }
            if (lane == 0) {
                const float raw = sm.e.sh_log[rp + rloc];
                if (a.sh_raw != nullptr) a.sh_raw[grow] = raw;
                if (a.wts_stride > a.top_k) {
                    const float g = bf16r(raw);
                    a.wts[grow * a.wts_stride + a.top_k] = bf16r(1.f / (1.f + expf(-g)));
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

void q4_tp2_moe_router_f16_wmma(
    const void *x_bf16, const void *router257_f16,
    uint32_t *top_ids, float *top_w, float *sh_raw,
    uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride,
    hipStream_t stream
) {
    Q4Tp2RouterArgs a{};
    a.x = x_bf16;
    a.rows16 = static_cast<const uint16_t *>(router257_f16);
    a.pick = top_ids;
    a.wts = top_w;
    a.sh_raw = sh_raw;
    a.M = (int)M;
    a.K = (int)K;
    a.experts = (int)experts;
    a.top_k = (int)top_k;
    a.wts_stride = (int)wts_stride;
    if (M >= 4096u && (K & 63u) == 0u) {
        const dim3 grid(1u, (M + 127u) / 128u, 1u);
        q4_tp2_router16_f16_wmma_512_k<<<grid, 512u, 0, stream>>>(a);
    } else if (M <= 2560u) {
        const dim3 grid(1u, (M + 31u) / 32u, 1u);
        q4_tp2_router16_f16_wmma_bm32_k<<<grid, 256u, 0, stream>>>(a);
    } else {
        const dim3 grid(1u, (M + (uint32_t)kQ4RtBM - 1u) / (uint32_t)kQ4RtBM, 1u);
        q4_tp2_router16_f16_wmma_k<<<grid, 256u, 0, stream>>>(a);
    }
}

#endif /* Q4_TP2_PREFILL_ROUTER_HPP */
