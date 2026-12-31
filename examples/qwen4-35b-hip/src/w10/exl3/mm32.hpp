#pragma once

// Pre-rotated FP16 gfx12 WMMA EXL3 projections (M=1..64, MT=1/2/4):
//   - mm_rot_f16_group_body: rotates x[M, K] * suh[mi] ONCE into L2-resident xh[K/128, M, 128] FP16.
//   - mm_pr_body<K2, MT>: WN=8, WK=1, NT=1, 4 KiB total LDS, ZERO K-loop workgroup barriers, 1x weight read.

#include "mm16.hpp"

namespace tf_exl3 {

constexpr int kMm32Chunk = 256;
constexpr int kMm32Ldx = kMm32Chunk + 8;

template <int K2, bool ROT, int WN>
__device__ __forceinline__ void mm32_body(const Exl3MmArgs& a, int gnb) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2, WK = kMmWaves / WN, NT = 8 / WN, W = NT * TW, D = kMmDepth;
    static_assert(WK == 2 && W <= 128 && W % 4 == 0, "mm32 tiles a wave");
    const int split = blockIdx.y;
    const int m_tile = blockIdx.z;
    const int m0 = m_tile * 32;
    const int M_tot = a.M;
    const int M = (M_tot - m0 < 32) ? (M_tot - m0) : 32;
    if (M <= 0) return;
    int mat = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.nb_prefix[i]) mat = i;
    }
    const int nb = gnb - a.nb_prefix[mat], N = a.N[mat];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave / WK, wk = wave % WK;
    const int K = a.K;
    const void* x_base = (a.x_kind == 0)
        ? (const void*)(static_cast<const float*>(a.x[mat]) + (long long)m0 * K)
        : (const void*)(static_cast<const uint16_t*>(a.x[mat]) + (long long)m0 * K);
    const int kslice = K / a.SK, k0 = split * kslice;
    const int kc = (kslice < kMm32Chunk) ? kslice : kMm32Chunk;
    const int ldx = kc + 8;
    const int mine = (kslice >> 4) / WK, chunk_mine = (kc >> 4) / WK;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[32 * kMm32Ldx];
        __attribute__((aligned(16))) float red[WK][16][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[kMmWaves][128];

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k[mat];
    const uint32_t* strip = a.T[mat] + (long long)nb * a.stride_nb[mat] + (long long)((k0 >> 4) + wk) * sk_ +
                            (long long)wn * W;
    const int m = lane & 15, h = lane >> 4;
    const int mr0 = (m < M) ? m : 0;
    const int mr1 = (16 + m < M) ? (16 + m) : 0;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
    tf::exl3::f32x8 acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    auto fetch = [&](int jj) -> u32x4 {
        const uint32_t* at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * sk_ + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(at)));
    };
    u32x4 pf[D];
#pragma unroll
    for (int p = 0; p < D; ++p) pf[p] = fetch(p);
    mm_stage_x<ROT>(x_base, a.x_kind, a.suh[mat], sm.xs, M, K, k0, kc, ldx, wave, lane);
    lds_barrier();
    for (int c0 = 0; c0 < mine; c0 += chunk_mine) {
        if (c0 > 0) {
            lds_barrier();
            mm_stage_x<ROT>(x_base, a.x_kind, a.suh[mat], sm.xs, M, K, k0 + ((c0 * WK) << 4), kc, ldx, wave, lane);
            lds_barrier();
        }
        for (int j0 = c0; j0 < c0 + chunk_mine; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const int jj = j0 + p;
                __builtin_amdgcn_wave_barrier();
                *reinterpret_cast<u32x4*>(&ws[wave][4 * lane]) = pf[p];
                pf[p] = fetch(jj + D);
                __builtin_amdgcn_wave_barrier();
                const int kx = (((jj - c0) * WK + wk) << 4) + 8 * h;
                const tf::exl3::f16x8 xa0 = *reinterpret_cast<const tf::exl3::f16x8*>(&sm.xs[mr0 * ldx + kx]);
                const tf::exl3::f16x8 xa1 = *reinterpret_cast<const tf::exl3::f16x8*>(&sm.xs[mr1 * ldx + kx]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&ws[wave][t * TW], win);
                    acc0[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, b, acc0[t]);
                    acc1[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, b, acc1[t]);
                }
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const long long zs = (long long)a.nb_prefix[a.count] * 128;
    const int zc = gnb * 128 + 4 * lane;
    auto load_row = [&](int r, float (&v)[4]) {
        const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
        v[0] = u0.x + u1.x;
        v[1] = u0.y + u1.y;
        v[2] = u0.z + u1.z;
        v[3] = u0.w + u1.w;
    };

    auto emit_half = [&](const tf::exl3::f32x8 (&acc)[NT], int r_base, int r_cnt) {
        lds_barrier();
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (8 * h + i < r_cnt) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[t][i];
            }
        lds_barrier();
        for (int rl = wave; rl < r_cnt; rl += kMmWaves) {
            float v[4];
            load_row(rl, v);
            const int r = m0 + r_base + rl;
            if (a.SK == 1) {
                mm_store(v, a.svh[mat], a.y[mat], a.y_kind, (long long)r * N, col, lane);
            } else {
                float* dst = a.z + ((long long)split * M_tot + r) * zs + zc;
                *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
    };

    const int c0_rows = (M < 16) ? M : 16;
    emit_half(acc0, 0, c0_rows);
    if (M > 16) emit_half(acc1, 16, M - 16);
    if (a.SK == 1) return;

    const int flg_idx = m_tile * a.nb_prefix[a.count] + gnb;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[flg_idx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[flg_idx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    for (int rl = wave; rl < M; rl += kMmWaves) {
        const int r = m0 + rl;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(a.z + ((long long)s * M_tot + r) * zs + zc);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        mm_store(v, a.svh[mat], a.y[mat], a.y_kind, (long long)r * N, col, lane);
    }
#else
    (void)a;
    (void)gnb;
    __builtin_trap();
#endif
}

struct Exl3PrRotArgs {
    const void* x;
    const __half* suh[4];
    __half* xh[4];
    int count;
    int x_kind;
    int M;
    int K;
};

__device__ __forceinline__ void mm_rot_f16_group_body(const Exl3PrRotArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int kb = static_cast<int>(blockIdx.x);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.y) * 8 + wave;
    const int mi = static_cast<int>(blockIdx.z);
    if (r >= a.M || mi >= a.count) return;
    const int kbase = kb * 128;
    const long long x_at = static_cast<long long>(r) * a.K + kbase + 4 * lane;
    float vx[4], vs[4], v[4];
    load4_x(a.x, a.x_kind, x_at, vx);
    load4_h(a.suh[mi], kbase + 4 * lane, vs);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
    fwht128(v, lane);
    float out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
    const long long dst_row = static_cast<long long>(kb) * a.M + r;
    store4_h(a.xh[mi], dst_row * 128 + 4 * lane, out);
#else
    (void)a;
    __builtin_trap();
#endif
}

template <int K2, int MT, bool EMIT_BLK = false>
__device__ __forceinline__ void mm_pr_body(const Exl3MmArgs& a, int gnb) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int W = TW;
    static_assert(W <= 64 && W % 4 == 0, "mm_pr tiles a wave");
    const int split = static_cast<int>(blockIdx.y);
    const int M = a.M;
    if (M <= 0 || M > MT * 16) return;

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
    const int K = a.K;
    const int kslice = K / a.SK;
    const int k0 = split * kslice;
    const int kb_start = k0 >> 7;
    const int n_kb = kslice >> 7;
    const int total_steps = n_kb * 8;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint32_t ws[kMmWaves][64];
            __attribute__((aligned(16))) _Float16 xs[MT >= 2 ? (MT * 16 * 128) : 1];
        } k;
        __attribute__((aligned(16))) float red[8][128];
    } sm;

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k[mat];
    const uint32_t* strip = a.T[mat] + (long long)nb * a.stride_nb[mat]
                          + (long long)(k0 >> 4) * sk_ + (long long)wn * W;
    const _Float16* xh_base = static_cast<const _Float16*>(a.x[mat]);
    const bool do_fetch = (4 * lane < W);

    int mr[MT];
    tf::exl3::f32x8 acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int r = t * 16 + m;
        mr[t] = (r < M) ? r : 0;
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
        const _Float16* xh_kb_raw = xh_base + (long long)(kb_start + kb) * M * 128;
        if constexpr (MT >= 2) {
            if (kb > 0) lds_barrier();
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int r = t * 16 + xr0;
                const u32x4 xv = (r < M)
                    ? *gl(reinterpret_cast<const u32x4*>(xh_kb_raw + (long long)r * 128 + (xu << 3)))
                    : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(&sm.k.xs[r * 128 + (xsw << 3)]) = xv;
            }
            lds_barrier();
        }
        const _Float16* xh_kb = xh_kb_raw + 8 * h;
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
            if constexpr (MT >= 2) {
                const int sw = ((s << 1) | h) ^ (m & 7);
                const _Float16* xs_s = &sm.k.xs[m * 128 + (sw << 3)];
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8*>(xs_s + t * (16 * 128));
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
                }
            } else {
                const _Float16* xh_s = xh_kb + (s << 4);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8*>(xh_s + mr[t] * 128);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
                }
            }
        }
    }

    const int col = nb * 128 + 4 * lane;
    const long long zs = (long long)a.nb_prefix[a.count] * 128;
    const int zc = gnb * 128 + 4 * lane;
    const int n_hp = (M + 7) >> 3;

    if (a.SK == 1) {
        float sv[4];
        load4_h(a.svh[mat], col, sv);
        const int nb_tot = N >> 7;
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
                const int r = hp * 8 + wave;
                if (r < M) {
                    const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[wave][4 * lane]);
                    float v[4] = {u0.x, u0.y, u0.z, u0.w};
                    fwht128(v, lane);
                    float o[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
                    if constexpr (EMIT_BLK) {
                        if (!a.skip_y_store) {
                            if (a.y_kind == 0) {
                                typedef float mm32_f32x4 __attribute__((ext_vector_type(4)));
                                const mm32_f32x4 ov = { o[0], o[1], o[2], o[3] };
                                __builtin_nontemporal_store(
                                    ov, reinterpret_cast<mm32_f32x4*>(static_cast<float*>(a.y[mat]) + (long long)r * N + col));
                            } else {
                                store4_y(a.y[mat], a.y_kind, (long long)r * N + col, o);
                            }
                        }
                        float bm = o[0];
                        uint32_t bi = (uint32_t)col;
#pragma unroll
                        for (int j = 1; j < 4; ++j) {
                            const uint32_t cj = (uint32_t)(col + j);
                            if (o[j] > bm || (o[j] == bm && cj < bi)) { bm = o[j]; bi = cj; }
                        }
#pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) {
                            const float ov = __shfl_xor(bm, mask, 32);
                            const uint32_t oi = __shfl_xor(bi, mask, 32);
                            if (ov > bm || (ov == bm && oi < bi)) { bm = ov; bi = oi; }
                        }
                        const long long boff = (long long)r * nb_tot + nb;
                        if (lane == 0) {
                            a.bmax_out[boff] = bm;
                            a.bidx_out[boff] = bi;
                        }
                        if (a.bsum_out != nullptr) {
                            float bs = __expf(o[0] - bm) + __expf(o[1] - bm)
                                     + __expf(o[2] - bm) + __expf(o[3] - bm);
#pragma unroll
                            for (int mask = 16; mask > 0; mask >>= 1) bs += __shfl_xor(bs, mask, 32);
                            if (lane == 0) a.bsum_out[boff] = (double)bs;
                        }
                    } else {
                        store4_y(a.y[mat], a.y_kind, (long long)r * N + col, o);
                    }
                }
            }
        }
        return;
    }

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
            const int r = hp * 8 + wave;
            if (r < M) {
                const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[wave][4 * lane]);
                float* dst = a.z + ((long long)split * M + r) * zs + zc;
                *reinterpret_cast<float4*>(dst) = u0;
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[gnb], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[gnb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    float sv[4];
    load4_h(a.svh[mat], col, sv);
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(a.z + ((long long)s * M + r) * zs + zc);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
        store4_y(a.y[mat], a.y_kind, (long long)r * N + col, o);
    }
#else
    (void)a;
    (void)gnb;
    __builtin_trap();
#endif
}

}  // namespace tf_exl3
