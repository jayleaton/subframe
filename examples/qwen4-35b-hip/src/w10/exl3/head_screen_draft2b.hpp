#pragma once

// Fast 2-bit head screen for the drafter head only (target verify head stays exact).

namespace tf_exl3 {

struct HeadScreen2bArgs {
    const __half* xh;      // [M, K] rotated fp16 rows (rot_in's bits)
    const u32x4* codes;    // [K / 64, N] 64 2-bit codes a column
    const __half* scales;  // [K / 128, N] a column's step for 128 rows of K
    void* y;               // [M, N] screened scores
    float* bmax;           // [M, N / 128] each block's best screened score
    int y_kind;
    int M;
    int K;
    int N;
    int head_blocks;  // 0 = full vocab; >0 = shortlist [0..head_blocks) U [tail_blk0..N/128)
    int tail_blk0;
    int nb_out;       // stride of bmax per row (N/128 when full, head_blocks + N/128 - tail_blk0 when narrow)
};

#if TF_DEVICE_WMMA_GFX12

// A column's 128 weights of K group g (w [128, N], fp32) to symmetric 2-bit codes: level (c - 1.5) * step.
__device__ __forceinline__ void screen_2b_pack_body(const float* w, u32x4* codes, __half* scales, int g, int N) {
    const int j = blockIdx.x * 128 + threadIdx.x;
    if (j >= N) return;
    float ss = 0.f;
    for (int i = 0; i < 128; ++i) {
        const float v = w[(long long)i * N + j];
        ss += v * v;
    }
    float s = 0.9957f * sqrtf(ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s > 0.f; ++it) {
        const float inv = 1.0f / s;
        float num = 0.f, den = 0.f;
        for (int i = 0; i < 128; ++i) {
            const float v = w[(long long)i * N + j];
            const float l = fminf(fmaxf(rintf(v * inv + 1.5f), 0.f), 3.f) - 1.5f;
            num += v * l;
            den += l * l;
        }
        if (!(num > 0.f) || !(den > 0.f)) break;
        s = num / den;
    }
    const __half sh = __float2half_rn(s);
    const float sq = __half2float(sh);
    scales[(long long)g * N + j] = sh;
    const float inv = sq > 0.f ? 1.0f / sq : 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t word[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 64; ++i) {
            const float v = w[(long long)(h * 64 + i) * N + j];
            const uint32_t c = static_cast<uint32_t>(fminf(fmaxf(rintf(v * inv + 1.5f), 0.f), 3.f));
            const int r = i & 15;
            word[i >> 4] |= c << (2 * (r >> 1) + 16 * (r & 1));
        }
        codes[(long long)(2 * g + h) * N + j] = u32x4{word[0], word[1], word[2], word[3]};
    }
}

// Fast 2-bit screened scores of rows [0, M) for this workgroup's 128 columns and each row's block max.
template <int MR, int PF>
__device__ __forceinline__ void screen_2b_body(const HeadScreen2bArgs& a) {
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float wmax[MR][4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int blk = (a.head_blocks > 0 && (int)blockIdx.x >= a.head_blocks)
        ? (a.tail_blk0 + ((int)blockIdx.x - a.head_blocks)) : (int)blockIdx.x;
    const int j = blk * 128 + tid;
    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f;
        for (int k = 0; k < 128; ++k) s += static_cast<float>(xr[k]);
        gsum[r][g] = s;
    }
    lds_barrier();

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.f;
    const u32x4* col = a.codes + j;
    u32x4 ring[PF][2];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const int g = p < G ? p : G - 1;
        ring[p][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * g) * N));
        ring[p][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * g + 1) * N));
    }
    for (int g0 = 0; g0 < G; g0 += PF) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const int g = g0 + pp;
            const u32x4 cur[2] = {ring[pp][0], ring[pp][1]};
            const int gn = (g + PF < G) ? g + PF : G - 1;
            ring[pp][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
            ring[pp][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));
            const float s = __half2float(a.scales[(long long)g * N + j]);
            float acc[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[r] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int k0 = g * 128 + h * 64 + q * 16;
                    uint32_t hb[8];
#pragma unroll
                    for (int p = 0; p < 8; ++p) hb[p] = ((cur[h][q] >> (2 * p)) & 0x00030003u) | 0x64006400u;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < M) {
                            const cu32p xr = (cu32p)(a.xh + (long long)r * K + k0);
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                acc[r] = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, hb[p]),
                                                                __builtin_bit_cast(h2_t, xr[p]), acc[r], false);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) out[r] += s * (acc[r] - 1025.5f * (r < M ? gsum[r][g] : 0.f));
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (r < M) {
            const float v = out[r];
            const long long at = (long long)r * N + j;
            if (a.y != nullptr) {
                if (a.y_kind == 2) {
                    static_cast<uint16_t*>(a.y)[at] = float_to_bf16(v);
                } else if (a.y_kind == 0) {
                    static_cast<float*>(a.y)[at] = v;
                } else {
                    static_cast<__half*>(a.y)[at] = __float2half_rn(v);
                }
            }
            float m = a.y_kind == 2 ? __uint_as_float(static_cast<uint32_t>(float_to_bf16(v)) << 16) : v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0) wmax[r][wave] = m;
        }
    }
    lds_barrier();
    if (tid < M) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const int nb_out = (a.nb_out > 0) ? a.nb_out : (N >> 7);
        a.bmax[(long long)tid * nb_out + blockIdx.x] = m;
    }
}

// WMMA12 2-bit screened scores for MR in {16, 32} rows in a single weight stream (zero layout change).
template <int MR>
__device__ __forceinline__ void screen_2b_w12_body(const HeadScreen2bArgs& a) {
    static_assert(MR == 16 || MR == 32, "screen_2b_w12_body supports MR=16 or 32");
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float wmax[MR][4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int blk = (a.head_blocks > 0 && (int)blockIdx.x >= a.head_blocks)
        ? (a.tail_blk0 + ((int)blockIdx.x - a.head_blocks)) : (int)blockIdx.x;
    const int j0 = blk * 128 + wave * 32 + cl;

    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f;
        for (int k = 0; k < 128; ++k) s += static_cast<float>(xr[k]);
        gsum[r][g] = s;
    }
    lds_barrier();

    float out0[2][8], out1[2][8];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out0[nt][i] = 0.f;
            if constexpr (MR == 32) out1[nt][i] = 0.f;
        }
    }

    const int r_a0 = (cl < M) ? cl : 0;
    const int r_a1 = (16 + cl < M) ? (16 + cl) : 0;
    u32x4 nxt[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const u32x4* col = a.codes + j0 + nt * 16;
        nxt[nt][0] = __builtin_nontemporal_load(gl(col));
        nxt[nt][1] = __builtin_nontemporal_load(gl(col + N));
    }

    for (int g = 0; g < G; ++g) {
        u32x4 cur[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            cur[nt][0] = nxt[nt][0];
            cur[nt][1] = nxt[nt][1];
            const int gn = (g + 1 < G) ? (g + 1) : (G - 1);
            const u32x4* col = a.codes + j0 + nt * 16;
            nxt[nt][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
            nxt[nt][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));
        }

        tf::exl3::f32x8 acc0[2], acc1[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc0[nt] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (MR == 32) acc1[nt] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int k0 = g * 128 + h * 64 + q * 16 + 8 * rh;
                const tf::exl3::f16x8 xa0 =
                    *reinterpret_cast<const tf::exl3::f16x8*>(a.xh + (long long)r_a0 * K + k0);
                tf::exl3::f16x8 xa1;
                if constexpr (MR == 32) {
                    xa1 = *reinterpret_cast<const tf::exl3::f16x8*>(a.xh + (long long)r_a1 * K + k0);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t w = cur[nt][h][q] >> (rh * 8);
                    u32x4 hb;
                    hb[0] = ((w     ) & 0x00030003u) | 0x64006400u;
                    hb[1] = ((w >> 2) & 0x00030003u) | 0x64006400u;
                    hb[2] = ((w >> 4) & 0x00030003u) | 0x64006400u;
                    hb[3] = ((w >> 6) & 0x00030003u) | 0x64006400u;
                    const tf::exl3::f16x8 b = __builtin_bit_cast(tf::exl3::f16x8, hb);
                    acc0[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b, acc0[nt]);
                    if constexpr (MR == 32) {
                        acc1[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b, acc1[nt]);
                    }
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float s = __half2float(a.scales[(long long)g * N + j0 + nt * 16]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r0 = 8 * rh + i;
                out0[nt][i] += s * (acc0[nt][i] - 1025.5f * (r0 < M ? gsum[r0][g] : 0.f));
                if constexpr (MR == 32) {
                    const int r1 = 16 + r0;
                    out1[nt][i] += s * (acc1[nt][i] - 1025.5f * (r1 < M ? gsum[r1][g] : 0.f));
                }
            }
        }
    }

    auto emit_row = [&](int r, float v0, float v1) {
        if (r >= M) return;
        const float vs[2] = {v0, v1};
        float m = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float v = vs[nt];
            const long long at = (long long)r * N + j0 + nt * 16;
            if (a.y != nullptr) {
                if (a.y_kind == 2) {
                    static_cast<uint16_t*>(a.y)[at] = float_to_bf16(v);
                } else if (a.y_kind == 0) {
                    static_cast<float*>(a.y)[at] = v;
                } else {
                    static_cast<__half*>(a.y)[at] = __float2half_rn(v);
                }
            }
            const float mv = a.y_kind == 2 ? __uint_as_float(static_cast<uint32_t>(float_to_bf16(v)) << 16) : v;
            m = fmaxf(m, mv);
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
        if (cl == 0) wmax[r][wave] = m;
    };

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        emit_row(8 * rh + i, out0[0][i], out0[1][i]);
        if constexpr (MR == 32) emit_row(16 + 8 * rh + i, out1[0][i], out1[1][i]);
    }
    lds_barrier();
    if (tid < M) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const int nb_out = (a.nb_out > 0) ? a.nb_out : (N >> 7);
        a.bmax[(long long)tid * nb_out + blockIdx.x] = m;
    }
}

// 8-wave (256T) WMMA12 2-bit screen for M = 33..64 rows in a SINGLE weight pass (1 N-tile/wave, 4 M-tiles/wave).
__device__ __forceinline__ void screen_2b_w12_m64_body(const HeadScreen2bArgs& a) {
    __shared__ float gsum[64][kScreenMaxK / 128];
    __shared__ float wmax[64][8];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int blk = (a.head_blocks > 0 && (int)blockIdx.x >= a.head_blocks)
        ? (a.tail_blk0 + ((int)blockIdx.x - a.head_blocks)) : (int)blockIdx.x;
    const int j0 = blk * 128 + wave * 16 + cl;

    for (int i = tid; i < M * G; i += 256) {
        const int r = i / G, g = i % G;
        const _Float16* xr = reinterpret_cast<const _Float16*>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f;
        for (int k = 0; k < 128; ++k) s += static_cast<float>(xr[k]);
        gsum[r][g] = s;
    }
    lds_barrier();

    float out[4][8];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) out[mt][i] = 0.f;

    int ra[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r = mt * 16 + cl;
        ra[mt] = (r < M) ? r : 0;
    }

    const u32x4* col = a.codes + j0;
    u32x4 nxt0 = __builtin_nontemporal_load(gl(col));
    u32x4 nxt1 = __builtin_nontemporal_load(gl(col + N));

    for (int g = 0; g < G; ++g) {
        const u32x4 cur[2] = {nxt0, nxt1};
        const int gn = (g + 1 < G) ? (g + 1) : (G - 1);
        nxt0 = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
        nxt1 = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));

        tf::exl3::f32x8 acc[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) acc[mt] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int k0 = g * 128 + h * 64 + q * 16 + 8 * rh;
                const uint32_t w = cur[h][q] >> (rh * 8);
                u32x4 hb;
                hb[0] = ((w     ) & 0x00030003u) | 0x64006400u;
                hb[1] = ((w >> 2) & 0x00030003u) | 0x64006400u;
                hb[2] = ((w >> 4) & 0x00030003u) | 0x64006400u;
                hb[3] = ((w >> 6) & 0x00030003u) | 0x64006400u;
                const tf::exl3::f16x8 b = __builtin_bit_cast(tf::exl3::f16x8, hb);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const tf::exl3::f16x8 xa =
                        *reinterpret_cast<const tf::exl3::f16x8*>(a.xh + (long long)ra[mt] * K + k0);
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[mt]);
                }
            }
        }

        const float s = __half2float(a.scales[(long long)g * N + j0]);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = mt * 16 + 8 * rh + i;
                out[mt][i] += s * (acc[mt][i] - 1025.5f * (r < M ? gsum[r][g] : 0.f));
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = mt * 16 + 8 * rh + i;
            if (r < M) {
                float m = out[mt][i];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
                if (cl == 0) wmax[r][wave] = m;
            }
        }
    }
    lds_barrier();
    if (tid < M) {
        const float m0 = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        const float m1 = fmaxf(fmaxf(wmax[tid][4], wmax[tid][5]), fmaxf(wmax[tid][6], wmax[tid][7]));
        const int nb_out = (a.nb_out > 0) ? a.nb_out : (N >> 7);
        a.bmax[(long long)tid * nb_out + blockIdx.x] = fmaxf(m0, m1);
    }
}

#endif

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(128)
    tf_exl3_head_screen_2b_pack(const float* __restrict__ w, tf_exl3::u32x4* __restrict__ codes,
                                __half* __restrict__ scales, int g, int n) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_2b_pack_body(w, codes, scales, g, n);
#else
    (void)w, (void)codes, (void)scales, (void)g, (void)n;
    __builtin_trap();
#endif
}
#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_SCREEN2B_BODY(MR_, PF_) tf_exl3::screen_2b_body<MR_, PF_>(a);
#define TF_EXL3_SCREEN2B_W12_BODY(MR_) tf_exl3::screen_2b_w12_body<MR_>(a);
#else
#define TF_EXL3_SCREEN2B_BODY(MR_, PF_) (void)a, __builtin_trap();
#define TF_EXL3_SCREEN2B_W12_BODY(MR_) (void)a, __builtin_trap();
#endif
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_m1(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_BODY(1, 1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_m4(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_BODY(4, 1)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_m8(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_BODY(8, 2)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_w12_m16(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_W12_BODY(16)
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_head_screen_2b_w12_m32(const tf_exl3::HeadScreen2bArgs a) {
    TF_EXL3_SCREEN2B_W12_BODY(32)
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_head_screen_2b_w12_m64(const tf_exl3::HeadScreen2bArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_2b_w12_m64_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
#undef TF_EXL3_SCREEN2B_W12_BODY
#undef TF_EXL3_SCREEN2B_BODY
