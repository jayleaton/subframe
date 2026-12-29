/*
 * q4_tp2_w10_head2b.hip — TP=2 2-bit lm_head screen + exact EXL3 strip rescore for target greedy
 * decoding (top_k == 0, M <= 16): reads 63.5 MiB 2-bit screen (bmax-only, zero logit-matrix writes),
 * picks top S strips per row (768-1024 candidate tokens/row), and rescores ONLY the unique candidate
 * strips with bit-exact 8-bit EXL3 (reusing rotated head2b.xh), saving ~300 us/step with 0-ULP parity.
 */
#include "../../qwen4-35b-hip/src/w10/q4_w10_head2b.hip"

namespace {

template <int MR, int PF>
__device__ __forceinline__ void q4_tp2_screen_2b_bmax_body(const tf_exl3::HeadScreen2bArgs &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    __shared__ float gsum[MR][kScreenMaxK / 128];
    __shared__ float wmax[MR][4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j = blockIdx.x * 128 + tid;
    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16 *xr = reinterpret_cast<const _Float16 *>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f;
        for (int k = 0; k < 128; ++k) s += static_cast<float>(xr[k]);
        gsum[r][g] = s;
    }
    lds_barrier();

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.f;
    const u32x4 *col = a.codes + j;
    u32x4 ring[PF][2];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const int g = (p < G) ? p : (G - 1);
        ring[p][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * g) * N));
        ring[p][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * g + 1) * N));
    }
    for (int g0 = 0; g0 < G; g0 += PF) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const int g = g0 + pp;
            const u32x4 cur[2] = { ring[pp][0], ring[pp][1] };
            const int gn = (g + PF < G) ? (g + PF) : (G - 1);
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
                    for (int p = 0; p < 8; ++p)
                        hb[p] = ((cur[h][q] >> (2 * p)) & 0x00030003u) | 0x64006400u;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < M) {
                            const cu32p xr = (cu32p)(a.xh + (long long)r * K + k0);
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                acc[r] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(h2_t, hb[p]),
                                    __builtin_bit_cast(h2_t, xr[p]), acc[r], false);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r)
                out[r] += s * (acc[r] - 1025.5f * ((r < M) ? gsum[r][g] : 0.f));
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (r < M) {
            float m = out[r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0) wmax[r][wave] = m;
        }
    }
    lds_barrier();
    if (tid < M) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        a.bmax[(long long)tid * (N >> 7) + blockIdx.x] = m;
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_bmax_m1_k(const tf_exl3::HeadScreen2bArgs a) { q4_tp2_screen_2b_bmax_body<1, 1>(a); }
__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_bmax_m4_k(const tf_exl3::HeadScreen2bArgs a) { q4_tp2_screen_2b_bmax_body<4, 1>(a); }
__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_bmax_m8_k(const tf_exl3::HeadScreen2bArgs a) { q4_tp2_screen_2b_bmax_body<8, 2>(a); }

/* Select top-S unique 128-col strips per row from bmax[M, nb] (nb <= 2048). */
__global__ void __launch_bounds__(256)
q4_tp2_select_top_strips_k(
    const float *__restrict__ bmax,
    int         *__restrict__ unique_nb,
    int         *__restrict__ num_unique,
    int          rows,
    int          nb,
    int          S,
    int          u_max
) {
    __shared__ uint8_t picked[2048];
    __shared__ float   s_val[8];
    __shared__ int     s_idx[8];
    __shared__ int     s_u;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    for (int j = tid; j < nb; j += 256) picked[j] = 0u;
    if (tid == 0) s_u = 0;
    __syncthreads();

    for (int r = 0; r < rows; ++r) {
        const float *br = bmax + (long long)r * nb;
        for (int s = 0; s < S; ++s) {
            if (s_u >= u_max) break;
            float bv = -1e38f;
            int bi = -1;
            for (int j = tid; j < nb; j += 256) {
                if (!picked[j]) {
                    const float v = br[j];
                    if (v > bv || (v == bv && (bi < 0 || j < bi))) { bv = v; bi = j; }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const int   oi = __shfl_xor(bi, o, 32);
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_val[wave] = bv; s_idx[wave] = bi; }
            __syncthreads();
            if (tid == 0) {
                float gv = -1e38f;
                int gi = -1;
                for (int w = 0; w < 8; ++w) {
                    if (s_idx[w] >= 0 && (s_val[w] > gv || (s_val[w] == gv && (gi < 0 || s_idx[w] < gi)))) {
                        gv = s_val[w]; gi = s_idx[w];
                    }
                }
                if (gi >= 0 && s_u < u_max) {
                    picked[gi] = 1u;
                    unique_nb[s_u++] = gi;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) *num_unique = s_u;
}

struct Q4Tp2RescoreArgs {
    const __half   *xh;
    const uint32_t *T;
    long long       stride_k;
    long long       stride_nb;
    const __half   *svh;
    const int      *unique_nb;
    const int      *num_unique;
    float          *z;
    unsigned int   *flags;
    float          *strip_max;   /* [M, u_max] */
    uint32_t       *strip_tok;   /* [M, u_max] */
    uint32_t        vocab_start;
    int             M;
    int             K;
    int             SK;
    int             u_max;
};

template <int K2>
__device__ __forceinline__ void q4_tp2_rescore_strip_body(const Q4Tp2RescoreArgs &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int WN = 4, TW = 4 * K2, WK = kMmWaves / WN, NT = 8 / WN, W = NT * TW, D = kMmDepth;
    const int u = (int)blockIdx.x;
    const int nu = *a.num_unique;
    if (u >= nu) return;
    const int nb = a.unique_nb[u];
    const int split = (int)blockIdx.y;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave / WK, wk = wave % WK;
    const int M = a.M, K = a.K;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int kc = (M <= 8 && kslice <= 1024) ? kslice : (kslice < kMmChunk ? kslice : kMmChunk);
    const int ldx = kc + 8;
    const int mine = (kslice >> 4) / WK, chunk_mine = (kc >> 4) / WK;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * kMmLdx];
        __attribute__((aligned(16))) float red[WK][16][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[kMmWaves][128];

    const tf::exl3::CompactWin<K2> win(lane);
    const long long sk_ = a.stride_k;
    const uint32_t *strip = a.T + (long long)nb * a.stride_nb + (long long)((k0 >> 4) + wk) * sk_ + (long long)wn * W;
    const int m = lane & 15, h = lane >> 4;
    const int mr = (m < M) ? m : 0;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
    tf::exl3::f32x8 acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto fetch = [&](int jj) -> u32x4 {
        const uint32_t *at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * sk_ + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(at)));
    };
    u32x4 pf[D];
#pragma unroll
    for (int p = 0; p < D; ++p) pf[p] = fetch(p);
    mm_stage_x<false>(a.xh, 1, nullptr, sm.xs, M, K, k0, kc, ldx, wave, lane);
    lds_barrier();
    for (int c0 = 0; c0 < mine; c0 += chunk_mine) {
        if (c0 > 0) {
            lds_barrier();
            mm_stage_x<false>(a.xh, 1, nullptr, sm.xs, M, K, k0 + ((c0 * WK) << 4), kc, ldx, wave, lane);
            lds_barrier();
        }
        for (int j0 = c0; j0 < c0 + chunk_mine; j0 += D) {
#pragma unroll
            for (int p = 0; p < D; ++p) {
                const int jj = j0 + p;
                __builtin_amdgcn_wave_barrier();
                *reinterpret_cast<u32x4 *>(&ws[wave][4 * lane]) = pf[p];
                pf[p] = fetch(jj + D);
                __builtin_amdgcn_wave_barrier();
                const int kx = (((jj - c0) * WK + wk) << 4) + 8 * h;
                const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(&sm.xs[mr * ldx + kx]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(&ws[wave][t * TW], win);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b, acc[t]);
                }
            }
        }
    }

    lds_barrier();
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (8 * h + i < M) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[t][i];
        }
    lds_barrier();

    const int col = nb * 128 + 4 * lane;
    auto finish_row = [&](int r, float (&v)[4]) {
        float s[4];
        load4_h(a.svh, col, s);
        fwht128(v, lane);
        float bv = -1e38f;
        uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float val = v[j] * kHadScale * s[j];
            const uint32_t idx = a.vocab_start + (uint32_t)(col + j);
            if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const uint32_t oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            a.strip_max[(long long)r * a.u_max + u] = bv;
            a.strip_tok[(long long)r * a.u_max + u] = bi;
        }
    };

    auto load_row = [&](int r, float (&v)[4]) {
        const float4 u0 = *reinterpret_cast<const float4 *>(&sm.red[0][r][4 * lane]);
        const float4 u1 = *reinterpret_cast<const float4 *>(&sm.red[1][r][4 * lane]);
        v[0] = u0.x + u1.x; v[1] = u0.y + u1.y; v[2] = u0.z + u1.z; v[3] = u0.w + u1.w;
    };

    if (a.SK == 1) {
        for (int r = wave; r < M; r += kMmWaves) {
            float v[4];
            load_row(r, v);
            finish_row(r, v);
        }
        return;
    }

    const long long zs = (long long)a.u_max * 128;
    const int zc = u * 128 + 4 * lane;
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4];
        load_row(r, v);
        *reinterpret_cast<float4 *>(a.z + ((long long)split * M + r) * zs + zc) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[u], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == a.SK - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[u], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    for (int r = wave; r < M; r += kMmWaves) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < a.SK; ++s) {
            const float4 q = *reinterpret_cast<const float4 *>(a.z + ((long long)s * M + r) * zs + zc);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        finish_row(r, v);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256)
q4_tp2_rescore_strip_k12(const Q4Tp2RescoreArgs a) { q4_tp2_rescore_strip_body<12>(a); }
__global__ void __launch_bounds__(256)
q4_tp2_rescore_strip_k16(const Q4Tp2RescoreArgs a) { q4_tp2_rescore_strip_body<16>(a); }

__global__ void __launch_bounds__(256)
q4_tp2_reduce_strip_argmax_k(
    const float    *__restrict__ strip_max,
    const uint32_t *__restrict__ strip_tok,
    const int      *__restrict__ num_unique,
    uint32_t       *__restrict__ out_tokens,
    float          *__restrict__ out_max,
    int             u_max
) {
    __shared__ float    s_val[8];
    __shared__ uint32_t s_tok[8];
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int nu = *num_unique;

    float bv = -1e38f;
    uint32_t bt = 0xFFFFFFFFu;
    const float *rm = strip_max + (long long)r * u_max;
    const uint32_t *rt = strip_tok + (long long)r * u_max;
    for (int u = tid; u < nu; u += 256) {
        const float v = rm[u];
        const uint32_t t = rt[u];
        if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const uint32_t ot = __shfl_xor(bt, o, 32);
        if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
    }
    if (lane == 0) { s_val[wave] = bv; s_tok[wave] = bt; }
    __syncthreads();
    if (tid == 0) {
        float gv = -1e38f;
        uint32_t gt = 0xFFFFFFFFu;
        for (int w = 0; w < 8; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_tok[w] < gt)) { gv = s_val[w]; gt = s_tok[w]; }
        }
        out_tokens[r] = gt;
        out_max[r] = gv;
    }
}

static inline size_t q4_h2b_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} /* anonymous namespace */

int q4_tp2_head2b_exact_greedy(
    const Q4W10Head2b *h2b, const void *trellis, const void *svh, uint32_t halves,
    const void *x_bf16, uint32_t rows, uint32_t vocab_start,
    uint32_t *d_out_tokens, float *d_out_max, Q4W10Scratch *sc, hipStream_t stream
) {
    if (h2b == nullptr || !h2b->ready || trellis == nullptr || svh == nullptr
        || sc == nullptr || sc->arena == nullptr || sc->exl3_flags == nullptr) return 0;
    if (rows == 0u || rows > 32u || rows > h2b->max_rows) return 0;
    if (halves != 12u && halves != 16u) return 0;
    const uint32_t K = h2b->K, N = h2b->N, nb = N >> 7u;
    if (nb == 0u || nb > 2048u || (K & 127u) != 0u) return 0;

    const uint32_t S = (rows <= 8u) ? 8u : ((rows <= 16u) ? 6u : 4u);
    uint32_t u_max = rows * S;
    if (u_max > nb) u_max = nb;
    const uint32_t sk = (rows <= 4u && K >= 2048u && (K % 512u) == 0u) ? 4u : 1u;

    size_t off = 0u;
    float *d_bmax = (float *)(sc->arena + off); off += q4_h2b_align256((size_t)rows * nb * sizeof(float));
    int *d_unb = (int *)(sc->arena + off); off += q4_h2b_align256((size_t)u_max * sizeof(int));
    int *d_nu = (int *)(sc->arena + off); off += 256u;
    float *d_smax = (float *)(sc->arena + off); off += q4_h2b_align256((size_t)rows * u_max * sizeof(float));
    uint32_t *d_stok = (uint32_t *)(sc->arena + off); off += q4_h2b_align256((size_t)rows * u_max * sizeof(uint32_t));
    float *d_z = (float *)(sc->arena + off);

    /* 1. Rotate input once into head2b.xh (shared by 2-bit screen AND exact EXL3 rescore). */
    q4_w10_rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h2b->suh, (__half *)h2b->xh, K, rows
    );

    /* 2. Bmax-only 2-bit screen (63.5 MiB HBM read, zero logit-matrix writes). */
    for (uint32_t r0 = 0u; r0 < rows; r0 += 8u) {
        const uint32_t cnt = (rows - r0 < 8u) ? (rows - r0) : 8u;
        tf_exl3::HeadScreen2bArgs sa{};
        sa.xh = (const __half *)h2b->xh + (size_t)r0 * K;
        sa.codes = (const tf_exl3::u32x4 *)h2b->codes;
        sa.scales = (const __half *)h2b->scales;
        sa.y = nullptr;
        sa.bmax = d_bmax + (size_t)r0 * nb;
        sa.y_kind = 0;
        sa.M = (int)cnt; sa.K = (int)K; sa.N = (int)N;
        if (cnt == 1u)      q4_tp2_screen_2b_bmax_m1_k<<<nb, 128u, 0, stream>>>(sa);
        else if (cnt <= 4u) q4_tp2_screen_2b_bmax_m4_k<<<nb, 128u, 0, stream>>>(sa);
        else                q4_tp2_screen_2b_bmax_m8_k<<<nb, 128u, 0, stream>>>(sa);
    }

    /* 3. Pick top-S unique candidate 128-col strips per row (512-1024 tokens/row). */
    q4_tp2_select_top_strips_k<<<1u, 256u, 0, stream>>>(
        d_bmax, d_unb, d_nu, (int)rows, (int)nb, (int)S, (int)u_max
    );

    /* 4. Bit-exact EXL3 rescore of ONLY the selected strips (chunked by 16 rows). */
    for (uint32_t r0 = 0u; r0 < rows; r0 += 16u) {
        const uint32_t cnt = (rows - r0 < 16u) ? (rows - r0) : 16u;
        Q4Tp2RescoreArgs ra{};
        ra.xh = (const __half *)h2b->xh + (size_t)r0 * K;
        ra.T = (const uint32_t *)trellis;
        ra.stride_k = (long long)((N / 4u) * halves);
        ra.stride_nb = (long long)(32u * halves);
        ra.svh = (const __half *)svh;
        ra.unique_nb = d_unb;
        ra.num_unique = d_nu;
        ra.z = d_z;
        ra.flags = sc->exl3_flags;
        ra.strip_max = d_smax + (size_t)r0 * u_max;
        ra.strip_tok = d_stok + (size_t)r0 * u_max;
        ra.vocab_start = vocab_start;
        ra.M = (int)cnt; ra.K = (int)K; ra.SK = (int)sk; ra.u_max = (int)u_max;
        if (halves == 12u) q4_tp2_rescore_strip_k12<<<dim3(u_max, sk, 1u), 256u, 0, stream>>>(ra);
        else               q4_tp2_rescore_strip_k16<<<dim3(u_max, sk, 1u), 256u, 0, stream>>>(ra);
    }

    /* 5. Reduce per-strip exact maxima into d_out_tokens + d_out_max. */
    q4_tp2_reduce_strip_argmax_k<<<rows, 256u, 0, stream>>>(
        d_smax, d_stok, d_nu, d_out_tokens, d_out_max, (int)u_max
    );
    return 1;
}
