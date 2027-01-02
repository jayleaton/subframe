#pragma once

// Lossless M > 64 pre-rotated FP16 gfx12 WMMA native EXL3 prefill dense projections:
//   - BM=64, BN=128, 256T (8 waves), 18 KiB LDS (3 WGs/CU), 0 VGPR spills.
//   - Each wave decodes 1 EXL3 16x16 tile and reuses it across 4 M-tiles (4x decode amortization).
//   - Optional HC_FUSE=true epilogue fuses planar-H residual inject + part_sq[128] refresh.

#include "mm32.hpp"

namespace tf_exl3 {

struct Exl3PrefillArgs {
    const __half* xh[4];
    const uint32_t* T[4];
    long long stride_k[4];
    long long stride_nb[4];
    const __half* svh[4];
    void* y[4];
    int y_kind[4];
    int N[4];
    int nb_prefix[5];
    int M;
    int K;
    int count;
    // Planar-H residual inject epilogue (used when HC_FUSE = true)
    uint16_t* hc_h;
    const uint16_t* hc_inj;
    float* hc_part_sq;
    int hc_row_off;
    int hc_h_rs;
    long long hc_h_ss;
};

#if TF_DEVICE_WMMA_GFX12
static __device__ __forceinline__ float mm_pr_wave_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return v;
}

static __device__ __forceinline__ void mm_pr_hc_emit4(
    uint16_t* h_planar, const uint16_t* inj_in, float* part_sq,
    int nb_n, int h_rs, long long h_ss,
    long long g_row, int col_base, const float (&o)[4], int lane
) {
    typedef unsigned int mm_u32x2 __attribute__((ext_vector_type(2)));
    const int nb = col_base >> 7;
    const mm_u32x2 inj_raw = *gl(reinterpret_cast<const mm_u32x2*>(inj_in + g_row * 4));
    uint16_t* hb = h_planar + g_row * h_rs + col_base;
    const mm_u32x2 h0 = __builtin_nontemporal_load(gl(reinterpret_cast<const mm_u32x2*>(hb)));
    const mm_u32x2 h1 = __builtin_nontemporal_load(gl(reinterpret_cast<const mm_u32x2*>(hb + h_ss)));
    const mm_u32x2 h2 = __builtin_nontemporal_load(gl(reinterpret_cast<const mm_u32x2*>(hb + 2 * h_ss)));
    const mm_u32x2 h3 = __builtin_nontemporal_load(gl(reinterpret_cast<const mm_u32x2*>(hb + 3 * h_ss)));
#pragma clang loop unroll(disable)
    for (int s = 0; s < 4; ++s) {
        const mm_u32x2 hr = (s == 0) ? h0 : (s == 1) ? h1 : (s == 2) ? h2 : h3;
        const unsigned int iw = (s < 2) ? inj_raw[0] : inj_raw[1];
        const float injs = __uint_as_float((s & 1) ? (iw & 0xFFFF0000u) : (iw << 16u));
        const float h4[4] = {
            __uint_as_float((hr[0] & 0xFFFFu) << 16u), __uint_as_float(hr[0] & 0xFFFF0000u),
            __uint_as_float((hr[1] & 0xFFFFu) << 16u), __uint_as_float(hr[1] & 0xFFFF0000u),
        };
        unsigned int ob[4];
        float sq = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob[j] = (unsigned int)float_to_bf16(fmaf(o[j], injs, h4[j]));
            const float hn = __uint_as_float(ob[j] << 16u);
            sq += hn * hn;
        }
        __builtin_nontemporal_store(
            mm_u32x2{ob[0] | (ob[1] << 16u), ob[2] | (ob[3] << 16u)},
            reinterpret_cast<mm_u32x2*>(hb + (long long)s * h_ss)
        );
        if (part_sq != nullptr) {
            const float tot = mm_pr_wave_sum(sq);
            if (lane == 0) part_sq[(g_row * 4 + s) * nb_n + nb] = tot;
        }
    }
}
#endif

template <int K2, bool HC_FUSE>
__device__ __forceinline__ void mm_pr_prefill_body(const Exl3PrefillArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int MT = 4;
    static_assert(TW <= 64 && TW % 4 == 0, "mm_pr_prefill tiles a wave");

    const int gnb = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int M = a.M;
    const int R = (M - m0 < 64) ? (M - m0) : 64;
    if (R <= 0) return;

    int mat = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.nb_prefix[i]) mat = i;
    }
    const int nb = gnb - a.nb_prefix[mat];
    const int N = a.N[mat];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave;
    const int m = lane & 15;
    const int h = lane >> 4;
    const int n_kb = a.K >> 7;
    const int total_steps = n_kb * 8;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint32_t ws[kMmWaves][64];
            __attribute__((aligned(16))) _Float16 xs[64 * 128];
        } k;
        __attribute__((aligned(16))) float red[8][128];
    } sm;

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k[mat];
    const uint32_t* strip = a.T[mat] + (long long)nb * a.stride_nb[mat] + (long long)wn * TW;
    const _Float16* xh_base = reinterpret_cast<const _Float16*>(a.xh[mat]);
    const bool do_fetch = (4 * lane < TW);

    tf::exl3::f32x8 acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    auto fetch = [&](int jj) -> u32x4 {
        if (!do_fetch || jj >= total_steps) return u32x4{0u, 0u, 0u, 0u};
        const uint32_t* at = strip + (long long)jj * sk_ + 4 * lane;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(at)));
    };

    const int xr0 = static_cast<int>(threadIdx.x >> 4);
    const int xu = static_cast<int>(threadIdx.x & 15);
    const int xsw = xu ^ (xr0 & 7);

    u32x4 pf0 = fetch(0);
    u32x4 pf1 = fetch(1);
    for (int kb = 0; kb < n_kb; ++kb) {
        const _Float16* xh_kb = xh_base + ((long long)kb * M + m0) * 128;
        if (kb > 0) lds_barrier();
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int rl = t * 16 + xr0;
            const u32x4 xv = (rl < R)
                ? *gl(reinterpret_cast<const u32x4*>(xh_kb + (long long)rl * 128 + (xu << 3)))
                : u32x4{0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(&sm.k.xs[rl * 128 + (xsw << 3)]) = xv;
        }
        lds_barrier();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int jj = (kb << 3) + s;
            const u32x4 cur = (s & 1) ? pf1 : pf0;
            if (s & 1) pf1 = fetch(jj + 2);
            else       pf0 = fetch(jj + 2);
            __builtin_amdgcn_wave_barrier();
            if (do_fetch) *reinterpret_cast<u32x4*>(&sm.k.ws[wave][4 * lane]) = cur;
            __builtin_amdgcn_wave_barrier();
            const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&sm.k.ws[wave][0], win);
            const int sw = ((s << 1) | h) ^ (m & 7);
            const _Float16* xs_s = &sm.k.xs[m * 128 + (sw << 3)];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8*>(xs_s + t * (16 * 128));
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    float sv[4];
    load4_h(a.svh[mat], col, sv);
    const int n_hp = (R + 7) >> 3;
    const int nb_n = N >> 7;
    const int yk = a.y_kind[mat];

#pragma unroll
    for (int hp = 0; hp < MT * 2; ++hp) {
        if (hp < n_hp) {
            const int ti = hp >> 1, hh = hp & 1;
            lds_barrier();
            if (h == hh) {
                const int c = wn * 16 + m;
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.red[i][c] = acc[ti][i];
            }
            lds_barrier();
            const int rl = hp * 8 + wave;
            if (rl < R) {
                const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[wave][4 * lane]);
                float v[4] = {u0.x, u0.y, u0.z, u0.w};
                fwht128(v, lane);
                float o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
                if constexpr (HC_FUSE) {
                    const long long gr = (long long)(a.hc_row_off + m0 + rl);
                    mm_pr_hc_emit4(a.hc_h, a.hc_inj, a.hc_part_sq, nb_n, a.hc_h_rs, a.hc_h_ss, gr, col, o, lane);
                } else {
                    store4_y(a.y[mat], yk, (long long)(m0 + rl) * N + col, o);
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace tf_exl3
