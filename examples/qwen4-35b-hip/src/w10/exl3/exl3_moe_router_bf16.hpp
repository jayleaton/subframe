#pragma once

// Fused gfx12 WMMA router + DPP exact top-k + softmax + shared sigmoid (reads 16-bit BF16 or F16 router257 directly).

#include "exl3/exl3_w4a8_common.hpp"

namespace tf {
namespace exl3 {

using rt_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using rt_f32x8 = float __attribute__((ext_vector_type(8)));

constexpr int kRtBM = 64;
constexpr int kRtBN = 256;
constexpr int kRtBK = 16;
constexpr int kRtEpiRows = 16;
constexpr int kRtLogLd = kRtBN + 4;

__device__ __forceinline__ int rt_swiz16_c8(int r, int c8) { return r * kRtBK + ((c8 ^ (r & 1)) * 8); }
__device__ __forceinline__ int rt_swiz16_c4(int r, int c4) {
    return r * kRtBK + (((c4 >> 1) ^ (r & 1)) * 8) + (c4 & 1) * 4;
}
__device__ __forceinline__ int rt_swiz32_c8(int r, int c8) { return r * 32 + ((c8 ^ (r & 3)) * 8); }

__device__ __forceinline__ void rt_wave_argmax_f32(float& bv, int& bi) {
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

struct Exl3Router16Args {
    const void* x;           // [M, K] bf16
    const uint16_t* rows16;  // [experts + 1, K] bf16 or f16 (last row = shared gate)
    uint32_t* pick;          // [M, top_k] uint32 routed expert ids
    float* wts;              // [M, wts_stride] fp32 softmax weights (+ shared sigmoid at slot top_k if wts_stride > top_k)
    float* sh_raw;           // [M] optional raw shared gate logit (for legacy/TP2 combine)
    int M;
    int K;
    int experts;             // 1..256
    int top_k;               // 1..31
    int wts_stride;
};

__device__ __forceinline__ void rt_split4_f16_to_bf16x2(u32x2 h4, u32x2& o0, u32x2& o1) {
    const float f[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(h4[0] & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(h4[0] >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(h4[1] & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(h4[1] >> 16))),
    };
    uint16_t u0[4], u1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t b0 = bf16_bits(f[i]);
        const float r1 = f[i] - __uint_as_float(static_cast<uint32_t>(b0) << 16);
        u0[i] = b0;
        u1[i] = bf16_bits(r1);
    }
    o0 = u32x2{static_cast<uint32_t>(u0[0]) | (static_cast<uint32_t>(u0[1]) << 16),
               static_cast<uint32_t>(u0[2]) | (static_cast<uint32_t>(u0[3]) << 16)};
    o1 = u32x2{static_cast<uint32_t>(u1[0]) | (static_cast<uint32_t>(u1[1]) << 16),
               static_cast<uint32_t>(u1[2]) | (static_cast<uint32_t>(u1[3]) << 16)};
}

__device__ __forceinline__ void rt_select_epilogue(const Exl3Router16Args& a,
                                                   float (&slog)[kRtEpiRows][kRtLogLd], const float (&sh_log)[kRtBM],
                                                   const rt_f32x8 (&acc)[2][4], int m0, int cnt, int wr, int wc,
                                                   int wave, int lane, int h, int c) {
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
                rt_wave_argmax_f32(bv, bi);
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
    auto run_pass = [&](int tw, int rp, const rt_f32x8 (&row_acc)[4]) {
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

// 1-term BF16 WMMA router (64x256x32, reads BF16 rows16 directly, K % 32 == 0).
__device__ __forceinline__ void router_select16_bf16_body(const Exl3Router16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    const int m0 = static_cast<int>(blockIdx.y) * kRtBM;
    const int cnt = min(kRtBM, a.M - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct { uint16_t xs[kRtBM * 32]; uint16_t ws[kRtBN * 32]; } k;
        struct { float slog[kRtEpiRows][kRtLogLd]; float sh_log[kRtBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int wr = wave >> 2, wc = wave & 3, h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 2, c8 = tid & 3, steps = a.K / 32;
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(
                            static_cast<const uint16_t*>(a.x) + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) + c8;
    const uint16_t* w_sh = a.rows16 + static_cast<long long>(a.experts) * a.K;
    const bool load_sh = (wc == 0) && (c == 0);

    rt_f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = rt_f32x8{};
    rt_f32x8 sh_acc[2] = {rt_f32x8{}, rt_f32x8{}};

    u32x4 rx, rw[4];
    rt_bf16x8 sh0{}, sh1{};
    auto fetch = [&](int step) {
        const int koff = step * 32 + c8 * 8;
        rx = *gl(xsrc + step * 4);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint16_t* p = a.rows16 + static_cast<long long>(min(r0 + 64 * q, a.experts - 1)) * a.K + koff;
            rw[q] = *gl(reinterpret_cast<const u32x4*>(p));
        }
        if (load_sh) {
            const uint16_t* sp = w_sh + step * 32 + h * 8;
            sh0 = __builtin_bit_cast(rt_bf16x8, *gl(reinterpret_cast<const u32x4*>(sp)));
            sh1 = __builtin_bit_cast(rt_bf16x8, *gl(reinterpret_cast<const u32x4*>(sp + 16)));
        }
    };
    auto stash = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        *reinterpret_cast<u32x4*>(sm.k.xs + rt_swiz32_c8(r0, c8)) = rx;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + 64 * q, off = rt_swiz32_c8(r, c8);
            *reinterpret_cast<u32x4*>(sm.k.ws + off) = (r < a.experts) ? rw[q] : u32x4{0, 0, 0, 0};
        }
    };

    const int arow = wr * 32 + c, bcol = wc * 64 + c;
    fetch(0);
    stash();
    lds_barrier();
    for (int step = 0; step < steps; ++step) {
        const rt_bf16x8 cur_sh0 = sh0, cur_sh1 = sh1;
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 2 + h;
            const rt_bf16x8 a0 = *reinterpret_cast<const rt_bf16x8*>(sm.k.xs + rt_swiz32_c8(arow, kc));
            const rt_bf16x8 a1 = *reinterpret_cast<const rt_bf16x8*>(sm.k.xs + rt_swiz32_c8(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const rt_bf16x8 b0 = *reinterpret_cast<const rt_bf16x8*>(sm.k.ws + rt_swiz32_c8(bcol + 16 * j, kc));
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][j]);
            }
            if (wc == 0) {
                const rt_bf16x8 sb = ks ? cur_sh1 : cur_sh0;
                sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, sb, sh_acc[0]);
                sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, sb, sh_acc[1]);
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
    rt_select_epilogue(a, sm.e.slog, sm.e.sh_log, acc, m0, cnt, wr, wc, wave, lane, h, c);
#else
    (void)a;
    __builtin_trap();
#endif
}

// 2-term F16-exact split BF16 WMMA router (64x256x16, reads F16 rows16 directly, K % 16 == 0).
__device__ __forceinline__ void router_select16_f16_body(const Exl3Router16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    const int m0 = static_cast<int>(blockIdx.y) * kRtBM;
    const int cnt = min(kRtBM, a.M - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct { uint16_t xs[kRtBM * kRtBK]; uint16_t ws[2][kRtBN * kRtBK]; } k;
        struct { float slog[kRtEpiRows][kRtLogLd]; float sh_log[kRtBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int wr = wave >> 2, wc = wave & 3, h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 2, c4 = tid & 3, steps = a.K / kRtBK;
    const u32x2* xsrc = reinterpret_cast<const u32x2*>(
                            static_cast<const uint16_t*>(a.x) + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) + c4;
    const uint16_t* w_sh = a.rows16 + static_cast<long long>(a.experts) * a.K;
    const bool load_sh = (wc == 0) && (c == 0);

    rt_f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = rt_f32x8{};
    rt_f32x8 sh_acc[2] = {rt_f32x8{}, rt_f32x8{}};

    u32x2 rx, rw[4], sh_lo{}, sh_hi{};
    auto fetch = [&](int step) {
        const int koff = step * kRtBK + c4 * 4;
        rx = *gl(xsrc + step * 4);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint16_t* p = a.rows16 + static_cast<long long>(min(r0 + 64 * q, a.experts - 1)) * a.K + koff;
            rw[q] = *gl(reinterpret_cast<const u32x2*>(p));
        }
        if (load_sh) {
            const uint16_t* sp = w_sh + step * kRtBK + h * 8;
            sh_lo = *gl(reinterpret_cast<const u32x2*>(sp));
            sh_hi = *gl(reinterpret_cast<const u32x2*>(sp + 4));
        }
    };
    auto stash = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        *reinterpret_cast<u32x2*>(sm.k.xs + rt_swiz16_c4(r0, c4)) = rx;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + 64 * q, off = rt_swiz16_c4(r, c4);
            if (r < a.experts) {
                u32x2 w0, w1;
                rt_split4_f16_to_bf16x2(rw[q], w0, w1);
                *reinterpret_cast<u32x2*>(sm.k.ws[0] + off) = w0;
                *reinterpret_cast<u32x2*>(sm.k.ws[1] + off) = w1;
            } else {
                *reinterpret_cast<u32x2*>(sm.k.ws[0] + off) = u32x2{0, 0};
                *reinterpret_cast<u32x2*>(sm.k.ws[1] + off) = u32x2{0, 0};
            }
        }
    };

    const int arow = wr * 32 + c, bcol = wc * 64 + c;
    fetch(0);
    stash();
    lds_barrier();
    for (int step = 0; step < steps; ++step) {
        rt_bf16x8 sb0{}, sb1{};
        if (load_sh) {
            u32x2 l0, l1, h0, h1;
            rt_split4_f16_to_bf16x2(sh_lo, l0, l1);
            rt_split4_f16_to_bf16x2(sh_hi, h0, h1);
            sb0 = __builtin_bit_cast(rt_bf16x8, u32x4{l0[0], l0[1], h0[0], h0[1]});
            sb1 = __builtin_bit_cast(rt_bf16x8, u32x4{l1[0], l1[1], h1[0], h1[1]});
        }
        if (step + 1 < steps) fetch(step + 1);
        const rt_bf16x8 a0 = *reinterpret_cast<const rt_bf16x8*>(sm.k.xs + rt_swiz16_c8(arow, h));
        const rt_bf16x8 a1 = *reinterpret_cast<const rt_bf16x8*>(sm.k.xs + rt_swiz16_c8(arow + 16, h));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int boff = rt_swiz16_c8(bcol + 16 * j, h);
            const rt_bf16x8 b0 = *reinterpret_cast<const rt_bf16x8*>(sm.k.ws[0] + boff);
            const rt_bf16x8 b1 = *reinterpret_cast<const rt_bf16x8*>(sm.k.ws[1] + boff);
            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][j]);
            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][j]);
            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc[0][j]);
            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc[1][j]);
        }
        if (wc == 0) {
            sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, sb0, sh_acc[0]);
            sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, sb0, sh_acc[1]);
            sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, sb1, sh_acc[0]);
            sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, sb1, sh_acc[1]);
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
    rt_select_epilogue(a, sm.e.slog, sm.e.sh_log, acc, m0, cnt, wr, wc, wave, lane, h, c);
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace exl3
}  // namespace tf

#if TF_DEVICE_WMMA_GFX12
#define TF_RT16_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_RT16_LB __launch_bounds__(256)
#endif

extern "C" __global__ void TF_RT16_LB tf_exl3_router16_bf16(const tf::exl3::Exl3Router16Args a) {
    tf::exl3::router_select16_bf16_body(a);
}

extern "C" __global__ void TF_RT16_LB tf_exl3_router16_f16(const tf::exl3::Exl3Router16Args a) {
    tf::exl3::router_select16_f16_body(a);
}
#undef TF_RT16_LB
