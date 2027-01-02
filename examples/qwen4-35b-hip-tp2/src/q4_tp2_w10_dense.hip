/*
 * q4_tp2_w10_dense.hip — TP=2 tuned Wave 10 GFX12 small/mid-M (M=1..64) native EXL3 WMMA dense projections.
 *   - M <= 16 & narrow (tot_nb <= 128): fused-rot mm16_body (1 launch) with TP=2 split-K (sk=8/4).
 *   - M = 17..64 OR wide (tot_nb > 128, e.g. lm_head): pre-rotated FP16 mm_pr_body<K2, MT=1/2/4>
 *     (1x FWHT128 into L2-resident xh, 4 KiB LDS, ZERO K-loop barriers, 1x weight read across all rows).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/mm16.hpp"

namespace q4_tp2_exl3 {

using namespace tf_exl3;

struct Exl3PrRotArgs {
    const void *x;
    const __half *suh[4];
    __half *xh[4];
    int count, x_kind, M, K;
};

__device__ __forceinline__ void mm_rot_f16_group_body(const Exl3PrRotArgs &a) {
#if TF_DEVICE_WMMA_GFX12
    const int kb = static_cast<int>(blockIdx.x);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.y) * 8 + wave;
    const int mi = static_cast<int>(blockIdx.z);
    if (r >= a.M || mi >= a.count) return;
    const int kbase = kb * 128;
    float vx[4], vs[4], v[4], out[4];
    load4_x(a.x, a.x_kind, static_cast<long long>(r) * a.K + kbase + 4 * lane, vx);
    load4_h(a.suh[mi], kbase + 4 * lane, vs);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = vx[j] * vs[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
    store4_h(a.xh[mi], (static_cast<long long>(kb) * a.M + r) * 128 + 4 * lane, out);
#else
    (void)a; __builtin_trap();
#endif
}

template <int K2, int MT>
__device__ __forceinline__ void mm_pr_body(const Exl3MmArgs &a, int gnb) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int W = 4 * K2;
    static_assert(W <= 64 && W % 4 == 0, "mm_pr tiles a wave");
    const int split = static_cast<int>(blockIdx.y), M = a.M;
    if (M <= 0 || M > MT * 16) return;
    int mat = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) { if (i < a.count && gnb >= a.nb_prefix[i]) mat = i; }
    const int nb = gnb - a.nb_prefix[mat], N = a.N[mat];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave, m = lane & 15, h = lane >> 4;
    const int kslice = a.K / a.SK, k0 = split * kslice;
    const int kb_start = k0 >> 7, n_kb = kslice >> 7, total_steps = n_kb * 8;

    __shared__ union {
        __attribute__((aligned(16))) uint32_t ws[kMmWaves][64];
        __attribute__((aligned(16))) float red[8][128];
    } sm;

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k[mat];
    const uint32_t *strip = a.T[mat] + (long long)nb * a.stride_nb[mat]
                          + (long long)(k0 >> 4) * sk_ + (long long)wn * W;
    const _Float16 *xh_base = static_cast<const _Float16 *>(a.x[mat]);
    const bool do_fetch = (4 * lane < W);

    tf::exl3::f32x8 acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = tf::exl3::f32x8{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    auto fetch = [&](int jj) -> u32x4 {
        if (!do_fetch || jj >= total_steps) return u32x4{ 0u, 0u, 0u, 0u };
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(strip + (long long)jj * sk_ + 4 * lane)));
    };
    auto mma_step = [&](const u32x4 &cur, const _Float16 *xh_s) {
        __builtin_amdgcn_wave_barrier();
        if (do_fetch) *reinterpret_cast<u32x4 *>(&sm.ws[wave][4 * lane]) = cur;
        __builtin_amdgcn_wave_barrier();
        const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&sm.ws[wave][0], win);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int r = (t * 16 + m < M) ? (t * 16 + m) : 0;
            const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(xh_s + r * 128);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
        }
    };
    u32x4 pf0 = fetch(0), pf1 = fetch(1);
    for (int kb = 0; kb < n_kb; ++kb) {
        const _Float16 *xh_kb = xh_base + (long long)(kb_start + kb) * M * 128 + 8 * h;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int jj = (kb << 3) + s;
            const u32x4 cur = (s & 1) ? pf1 : pf0;
            if (s & 1) pf1 = fetch(jj + 2); else pf0 = fetch(jj + 2);
            mma_step(cur, xh_kb + (s << 4));
        }
    }

    const int col = nb * 128 + 4 * lane;
    const long long zs = (long long)a.nb_prefix[a.count] * 128;
    const int zc = gnb * 128 + 4 * lane, n_hp = (M + 7) >> 3;

    if (a.SK == 1) {
        float sv[4]; load4_h(a.svh[mat], col, sv);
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
                    const float4 u0 = *reinterpret_cast<const float4 *>(&sm.red[wave][4 * lane]);
                    float v[4] = { u0.x, u0.y, u0.z, u0.w }, o[4];
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
                    store4_y(a.y[mat], a.y_kind, (long long)r * N + col, o);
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
                const float4 u0 = *reinterpret_cast<const float4 *>(&sm.red[wave][4 * lane]);
                *reinterpret_cast<float4 *>(a.z + ((long long)split * M + r) * zs + zc) = u0;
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

    float sv[4]; load4_h(a.svh[mat], col, sv);
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4] = { 0.f, 0.f, 0.f, 0.f }, o[4];
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4 *>(a.z + ((long long)s * M + r) * zs + zc);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * kHadScale * sv[j];
        store4_y(a.y[mat], a.y_kind, (long long)r * N + col, o);
    }
#else
    (void)a; (void)gnb; __builtin_trap();
#endif
}

} /* namespace q4_tp2_exl3 */

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm16_rot_k12_w4(const tf_exl3::Exl3MmArgs a) { tf_exl3::mm16_body<12, true, 4>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm16_rot_k16_w4(const tf_exl3::Exl3MmArgs a) { tf_exl3::mm16_body<16, true, 4>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_rot_f16_group(const q4_tp2_exl3::Exl3PrRotArgs a) { q4_tp2_exl3::mm_rot_f16_group_body(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt1(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<12, 1>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt1(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<16, 1>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt2(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<12, 2>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt2(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<16, 2>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt3(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<12, 3>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt3(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<16, 3>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt4(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<12, 4>(a, (int)blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt4(const tf_exl3::Exl3MmArgs a) { q4_tp2_exl3::mm_pr_body<16, 4>(a, (int)blockIdx.x); }

int q4_w10_mm16_dense(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, int y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || M > 64u || count < 1 || count > 4 || (K & 127u) != 0u) return 0;
    if (halves != 12u && halves != 16u) return 0;
    if (sc == nullptr || sc->arena == nullptr || sc->exl3_flags == nullptr) return 0;

    tf_exl3::Exl3MmArgs a{};
    a.nb_prefix[0] = 0;
    for (int i = 0; i < count; ++i) {
        if ((ns[i] & 127u) != 0u) return 0;
        a.x[i] = x_bf16;
        a.suh[i] = (const __half *)suh_ptrs[i];
        a.T[i] = (const uint32_t *)t_ptrs[i];
        a.stride_k[i] = (long long)((ns[i] / 4u) * halves);
        a.stride_nb[i] = (long long)(32u * halves);
        a.svh[i] = (const __half *)svh_ptrs[i];
        a.y[i] = y_ptrs[i];
        a.N[i] = (int)ns[i];
        a.nb_prefix[i + 1] = a.nb_prefix[i] + (int)(ns[i] >> 7u);
    }
    const uint32_t tot_nb = (uint32_t)a.nb_prefix[count];
    if (tot_nb == 0u || tot_nb > 16384u) return 0;

    const bool use_pr = (M >= 17u) || (tot_nb > 128u);
    const size_t xh_one = ((size_t)M * K * sizeof(uint16_t) + 255u) & ~size_t(255u);
    const size_t rot_bytes = use_pr ? (xh_one * (size_t)count) : 0u;
    if (rot_bytes > sc->arena_bytes) return 0;
    const size_t z_avail = sc->arena_bytes - rot_bytes;

    uint32_t sk = 1u;
    if (tot_nb <= 32u && K >= 2048u && (K % 1024u) == 0u) {
        sk = 8u;
    } else if (tot_nb <= 64u && K >= 2048u && (K % 512u) == 0u) {
        sk = 4u;
    } else if (tot_nb <= 128u) {
        if (K >= 4096u && (K % 512u) == 0u) sk = 4u;
        else if (K >= 2048u && (K % 256u) == 0u) sk = 2u;
    }
    const uint32_t kslice_mask = use_pr ? 127u : 63u;
    while (sk > 1u) {
        const size_t z_bytes = (size_t)sk * M * tot_nb * 128u * sizeof(float);
        if (z_bytes <= z_avail && ((K / sk) & kslice_mask) == 0u && (K / sk) >= 128u) break;
        sk >>= 1u;
    }

    a.z = (float *)sc->arena;
    a.flags = sc->exl3_flags;
    a.x_kind = 2; /* BF16 */
    a.y_kind = y_is_f32 ? 0 : 2;
    a.M = (int)M;
    a.K = (int)K;
    a.SK = (int)sk;
    a.count = count;

    dim3 grid(tot_nb, sk, 1u);
    if (!use_pr) {
        if (halves == 12u) tf_exl3_mm16_rot_k12_w4<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm16_rot_k16_w4<<<grid, 256u, 0, stream>>>(a);
        return 1;
    }

    uint8_t *xh_base = (uint8_t *)sc->arena + z_avail;
    q4_tp2_exl3::Exl3PrRotArgs ra{};
    ra.x = x_bf16; ra.count = count; ra.x_kind = 2; ra.M = (int)M; ra.K = (int)K;
    for (int i = 0; i < count; ++i) {
        ra.suh[i] = (const __half *)suh_ptrs[i];
        ra.xh[i] = (__half *)(xh_base + (size_t)i * xh_one);
        a.x[i] = ra.xh[i];
    }
    tf_exl3_mm_rot_f16_group<<<dim3(K >> 7u, (M + 7u) >> 3u, (uint32_t)count), 256u, 0, stream>>>(ra);

    if (M <= 16u) {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt1<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt1<<<grid, 256u, 0, stream>>>(a);
    } else if (M <= 32u) {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt2<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt2<<<grid, 256u, 0, stream>>>(a);
    } else if (M <= 48u) {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt3<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt3<<<grid, 256u, 0, stream>>>(a);
    } else {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt4<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt4<<<grid, 256u, 0, stream>>>(a);
    }
    return 1;
}

/*
 * Fast coalesced-LDS GFX12 FP16 WMMA GEMM for BF16 x FP16^T -> F32/BF16 (router257 & GDN in_a/in_b):
 *   - M >= 128: BM=64, BN=64, BK=32 (256T, 8 waves, 1 coalesced u32x4/thread, 20 KiB LDS)
 *   - M = 8..127: BM=16, BN=16, 4-wave split-K inside WG (128T, 10 KiB LDS, 0 atomics, 68 WGs at M=64)
 */
namespace {

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ tf_exl3::u32x4 q4_bf16x8_to_f16x8_u4(tf_exl3::u32x4 raw) {
    auto cvt2 = [](uint32_t pair) -> uint32_t {
        const float f0 = __uint_as_float((pair & 0xFFFFu) << 16u);
        const float f1 = __uint_as_float(pair & 0xFFFF0000u);
        const __half2 h = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<const uint32_t *>(&h);
    };
    return tf_exl3::u32x4{ cvt2(raw[0]), cvt2(raw[1]), cvt2(raw[2]), cvt2(raw[3]) };
}

__device__ __forceinline__ uint16_t q4_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return (uint16_t)(u >> 16u);
}
#endif

template <int OUT_F32>
__global__ void __launch_bounds__(256)
q4_tp2_f16_wmma_64x64_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    void           *__restrict__ y_out,
    uint32_t M, uint32_t K, uint32_t N
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int LD = 40; /* 32 + 8 padding -> 80B/row, 0 LDS bank conflicts */
    __shared__ __attribute__((aligned(16))) _Float16 xs[2][64][LD];
    __shared__ __attribute__((aligned(16))) _Float16 ws[2][64][LD];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave >> 2;  /* 0..1 -> 2 M-tiles of 16 rows each = 32 rows */
    const int wn = wave & 3;   /* 0..3 -> 16 cols each = 64 cols */
    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;
    const int row_l = tid >> 2;      /* 0..63 */
    const int col_l = (tid & 3) * 8; /* 0, 8, 16, 24 */
    const bool x_ok = (m0 + row_l) < (int)M;
    const bool w_ok = (n0 + row_l) < (int)N;
    const uint16_t *xr = x_bf16 + (size_t)(x_ok ? (m0 + row_l) : 0) * K + col_l;
    const uint16_t *wr = w_f16  + (size_t)(w_ok ? (n0 + row_l) : 0) * K + col_l;

    auto load_tile = [&](int k0, u32x4 &rx, u32x4 &rw) {
        rx = x_ok ? q4_bf16x8_to_f16x8_u4(*gl(reinterpret_cast<const u32x4 *>(xr + k0))) : u32x4{};
        rw = w_ok ? *gl(reinterpret_cast<const u32x4 *>(wr + k0)) : u32x4{};
    };
    auto store_tile = [&](int buf, u32x4 rx, u32x4 rw) {
        *reinterpret_cast<u32x4 *>(&xs[buf][row_l][col_l]) = rx;
        *reinterpret_cast<u32x4 *>(&ws[buf][row_l][col_l]) = rw;
    };

    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    tf::exl3::f32x8 acc[2] = { {}, {} };

    u32x4 rx{}, rw{};
    load_tile(0, rx, rw);
    store_tile(0, rx, rw);
    __syncthreads();

    const int n_steps = (int)(K >> 5u);
#pragma clang loop unroll(disable)
    for (int s = 0; s < n_steps; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        if (s + 1 < n_steps) load_tile((s + 1) * 32, rx, rw);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int koff = kk * 16 + khalf * 8;
            const tf::exl3::f16x8 b = *reinterpret_cast<const tf::exl3::f16x8 *>(&ws[cur][wn * 16 + lane16][koff]);
            const tf::exl3::f16x8 a0 = *reinterpret_cast<const tf::exl3::f16x8 *>(&xs[cur][wm * 32 + lane16][koff]);
            const tf::exl3::f16x8 a1 = *reinterpret_cast<const tf::exl3::f16x8 *>(&xs[cur][wm * 32 + 16 + lane16][koff]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1]);
        }
        if (s + 1 < n_steps) {
            store_tile(nxt, rx, rw);
            __syncthreads();
        }
    }

    const int col = n0 + wn * 16 + lane16;
    if (col < (int)N) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = m0 + wm * 32 + mt * 16 + khalf * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r0 + e;
                if (r < (int)M) {
                    const size_t idx = (size_t)r * N + (size_t)col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[mt][e];
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16_rn(acc[mt][e]);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)w_f16; (void)y_out; (void)M; (void)K; (void)N;
    __builtin_trap();
#endif
}

template <int OUT_F32>
__global__ void __launch_bounds__(128)
q4_tp2_f16_wmma_16x16_sk4_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    void           *__restrict__ y_out,
    uint32_t M, uint32_t K, uint32_t N
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int LD = 40;
    __shared__ __attribute__((aligned(16))) _Float16 xs[4][16][LD];
    __shared__ __attribute__((aligned(16))) _Float16 ws[4][16][LD];
    __shared__ __attribute__((aligned(16))) float red[4][16][16];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); /* 0..3 -> split-K across K */
    const int lane = tid & 31;
    const int m0 = (int)blockIdx.y * 16;
    const int n0 = (int)blockIdx.x * 16;
    const int r_in = lane >> 2;      /* 0..7 */
    const int c_in = (lane & 3) * 8; /* 0, 8, 16, 24 */
    const int k_slice = (int)(K >> 2u);
    const int k_start = wave * k_slice;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    tf::exl3::f32x8 acc{};

    for (int k = 0; k < k_slice; k += 32) {
        const int kg = k_start + k + c_in;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = r_in + p * 8;
            const u32x4 rx = (m0 + rr < (int)M)
                ? q4_bf16x8_to_f16x8_u4(*gl(reinterpret_cast<const u32x4 *>(x_bf16 + (size_t)(m0 + rr) * K + kg)))
                : u32x4{};
            const u32x4 rw = (n0 + rr < (int)N)
                ? *gl(reinterpret_cast<const u32x4 *>(w_f16 + (size_t)(n0 + rr) * K + kg))
                : u32x4{};
            *reinterpret_cast<u32x4 *>(&xs[wave][rr][c_in]) = rx;
            *reinterpret_cast<u32x4 *>(&ws[wave][rr][c_in]) = rw;
        }
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int koff = kk * 16 + khalf * 8;
            const tf::exl3::f16x8 a = *reinterpret_cast<const tf::exl3::f16x8 *>(&xs[wave][lane16][koff]);
            const tf::exl3::f16x8 b = *reinterpret_cast<const tf::exl3::f16x8 *>(&ws[wave][lane16][koff]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        }
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) red[wave][khalf * 8 + e][lane16] = acc[e];
    __syncthreads();

    const int col = n0 + (tid & 15);
    const int r_base = tid >> 4; /* 0..7 */
    if (col < (int)N) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rl = r_base + p * 8;
            const int r = m0 + rl;
            if (r < (int)M) {
                const float v = (red[0][rl][tid & 15] + red[1][rl][tid & 15])
                              + (red[2][rl][tid & 15] + red[3][rl][tid & 15]);
                const size_t idx = (size_t)r * N + (size_t)col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = v;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16_rn(v);
            }
        }
    }
#else
    (void)x_bf16; (void)w_f16; (void)y_out; (void)M; (void)K; (void)N;
    __builtin_trap();
#endif
}

/*
 * 1x-weight-read, 256T/col multi-row BF16 x FP16^T GEMV for small-M narrow projections
 * (router257 N=257, K=2048, M=2..16 -> 257 WGs = 4 WGs/CU, 512B LDS, 0 atomics).
 */
template <int OUT_F32, int MAX_M>
__global__ void __launch_bounds__(256)
q4_tp2_f16_mr_gemv_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    void           *__restrict__ y_out,
    uint32_t M, uint32_t K, uint32_t N
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    __shared__ float sm[MAX_M][8];
    const uint32_t col = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (col >= N) return;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint16_t *w_row = w_f16 + (size_t)col * K;
    for (uint32_t k0 = tid * 8u; k0 < K; k0 += 2048u) {
        const u32x4 rw = *gl(reinterpret_cast<const u32x4 *>(w_row + k0));
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = rw[j];
            const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&wj));
            wf[2 * j] = f.x;
            wf[2 * j + 1] = f.y;
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const u32x4 rx = *gl(reinterpret_cast<const u32x4 *>(x_bf16 + (size_t)m * K + k0));
            float s = acc[m];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x0 = __uint_as_float((rx[j] & 0xFFFFu) << 16u);
                const float x1 = __uint_as_float(rx[j] & 0xFFFF0000u);
                s = fmaf(wf[2 * j], x0, s);
                s = fmaf(wf[2 * j + 1], x1, s);
            }
            acc[m] = s;
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0u) sm[m][wave] = v;
    }
    __syncthreads();

    if (tid < M) {
        const float v = ((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]))
                      + ((sm[tid][4] + sm[tid][5]) + (sm[tid][6] + sm[tid][7]));
        const size_t idx = (size_t)tid * N + (size_t)col;
        if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = v;
        else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16_rn(v);
    }
#else
    (void)x_bf16; (void)w_f16; (void)y_out; (void)M; (void)K; (void)N;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

void q4_tp2_dense_f16_wmma(
    const uint16_t *x_bf16, const uint16_t *w_f16, void *y_out,
    int out_is_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
) {
    if (M <= 8u && N <= 512u && (K & 2047u) == 0u) {
        if (out_is_f32) q4_tp2_f16_mr_gemv_k<1, 8><<<N, 256u, 0, stream>>>(x_bf16, w_f16, y_out, M, K, N);
        else            q4_tp2_f16_mr_gemv_k<0, 8><<<N, 256u, 0, stream>>>(x_bf16, w_f16, y_out, M, K, N);
        return;
    }
    if (M >= 128u) {
        dim3 g((N + 63u) >> 6u, (M + 63u) >> 6u, 1u);
        if (out_is_f32) q4_tp2_f16_wmma_64x64_k<1><<<g, 256u, 0, stream>>>(x_bf16, w_f16, y_out, M, K, N);
        else            q4_tp2_f16_wmma_64x64_k<0><<<g, 256u, 0, stream>>>(x_bf16, w_f16, y_out, M, K, N);
    } else {
        dim3 g((N + 15u) >> 4u, (M + 15u) >> 4u, 1u);
        if (out_is_f32) q4_tp2_f16_wmma_16x16_sk4_k<1><<<g, 128u, 0, stream>>>(x_bf16, w_f16, y_out, M, K, N);
        else            q4_tp2_f16_wmma_16x16_sk4_k<0><<<g, 128u, 0, stream>>>(x_bf16, w_f16, y_out, M, K, N);
    }
}
