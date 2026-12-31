/*
 * q4_w10_head2b.hip — Wave 10 GFX12 Unified Head Screen:
 *   - Target greedy (top_k == 0): certified 0-ULP bit-exact 4b+4b residual screen + exact EXL3 rescore.
 *   - Drafter top-k (top_k <= 16): fast 2b screen -> top-32 block pick -> exact EXL3 rescore -> exact top-k.
 * Built once at load time in a single pass over the EXL3 lm_head (works on both TP=1 and TP=2 shards).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/mm32.hpp"
#include "exl3/head_screen.hpp"
#include "exl3/head_screen_draft2b.hpp"
#include "exl3/head_screen_topk.hpp"

namespace {

/* Direct single-pass EXL3 trellis decode + N-FWHT for one 128-row K-group (128x less HBM than eye*W!). */
template <int K2>
__global__ void __launch_bounds__(256)
q4_w10_dequant_group128_k(
    const uint32_t *__restrict__ T, float *__restrict__ d_w,
    uint32_t g, uint32_t N, long long stride_k, long long stride_nb
) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    const uint32_t nb = blockIdx.x;
    const uint32_t kt_sub = blockIdx.y;
    const int wave = (int)(threadIdx.x >> 5u);
    const int lane = (int)(threadIdx.x & 31u);
    __shared__ uint32_t ws[8][64];
    __shared__ float s_blk[16][128];

    const uint32_t kt = g * 8u + kt_sub;
    const uint32_t *tile = T + (size_t)nb * (size_t)stride_nb + (size_t)kt * (size_t)stride_k + (size_t)wave * (size_t)TW;
    for (int i = lane; i < TW; i += 32) ws[wave][i] = tile[i];
    __builtin_amdgcn_wave_barrier();

    const tf::exl3::CompactWin<K2> win(lane);
    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws[wave], win);
    const int col16 = wave * 16 + (lane & 15);
    const int r_base = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) s_blk[r_base + i][col16] = static_cast<float>(b[i]);
    tf_exl3::lds_barrier();

    const uint32_t col = nb * 128u + (uint32_t)(lane * 4);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t r = (uint32_t)(wave + pass * 8);
        float v[4];
        const float4 q = *reinterpret_cast<const float4 *>(&s_blk[r][lane * 4]);
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
        tf_exl3::fwht128(v, lane);
        const float4 o = make_float4(v[0] * tf_exl3::kHadScale, v[1] * tf_exl3::kHadScale,
                                     v[2] * tf_exl3::kHadScale, v[3] * tf_exl3::kHadScale);
        *reinterpret_cast<float4 *>(d_w + (size_t)(kt_sub * 16u + r) * N + col) = o;
    }
#else
    (void)T; (void)d_w; (void)g; (void)N; (void)stride_k; (void)stride_nb;
    __builtin_trap();
#endif
}

static inline void q4_launch_dequant_group128(
    uint32_t k2, const uint32_t *T, float *d_w, uint32_t g, uint32_t N,
    long long stride_k, long long stride_nb, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 8u:  q4_w10_dequant_group128_k<8><<<grid, 256u, 0, s>>>(T, d_w, g, N, stride_k, stride_nb); break;
        case 10u: q4_w10_dequant_group128_k<10><<<grid, 256u, 0, s>>>(T, d_w, g, N, stride_k, stride_nb); break;
        case 12u: q4_w10_dequant_group128_k<12><<<grid, 256u, 0, s>>>(T, d_w, g, N, stride_k, stride_nb); break;
        case 16u: q4_w10_dequant_group128_k<16><<<grid, 256u, 0, s>>>(T, d_w, g, N, stride_k, stride_nb); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256)
q4_w10_scale_w_svh_k(float *__restrict__ w, const __half *__restrict__ svh, uint32_t N) {
    const uint32_t j = blockIdx.x * 256u + threadIdx.x;
    if (j >= N) return;
    const float s = __half2float(svh[j]);
    for (uint32_t i = 0u; i < 128u; ++i) w[(size_t)i * N + j] *= s;
}

__device__ __forceinline__ uint16_t q4_f32_to_f16_ftz(float f) {
    const uint16_t h = __builtin_bit_cast(uint16_t, __float2half_rn(tf_exl3::opaque(f)));
    return ((h & 0x7fffu) < 0x0400u) ? (uint16_t)(h & 0x8000u) : h;
}

__global__ void __launch_bounds__(32)
q4_w10_rot_in_f16_k(
    const void *__restrict__ x_bf16, const __half *__restrict__ suh,
    __half *__restrict__ xh, uint32_t K, uint32_t rows
) {
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u);
    if (r >= rows || g >= (K >> 7u)) return;
    const long long col = (long long)g * 128 + 4 * lane;
    float v[4], s[4];
    tf_exl3::load4_x(x_bf16, 2, (long long)r * K + col, v);
    tf_exl3::load4_h(suh, col, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    tf_exl3::fwht128(v, lane);
    const uint32_t lo = (uint32_t)q4_f32_to_f16_ftz(v[0] * tf_exl3::kHadScale)
                      | ((uint32_t)q4_f32_to_f16_ftz(v[1] * tf_exl3::kHadScale) << 16u);
    const uint32_t hi = (uint32_t)q4_f32_to_f16_ftz(v[2] * tf_exl3::kHadScale)
                      | ((uint32_t)q4_f32_to_f16_ftz(v[3] * tf_exl3::kHadScale) << 16u);
    *reinterpret_cast<tf_exl3::u32x2 *>(xh + (long long)r * K + col) = tf_exl3::u32x2{lo, hi};
}

/* Deduplicate (and optionally remap shortlist->real) block list [total] in [0, nb) -> uniq_list [total]. */
__global__ void __launch_bounds__(256)
q4_w10_dedup_list_k(int *__restrict__ in_list, int *__restrict__ uniq_list, int total, int nb, int head_blocks, int tail_blk0) {
    __shared__ uint32_t seen[tf_exl3::kScreenMaxBlocks];
    const int tid = (int)threadIdx.x;
    for (int b = tid; b < nb; b += 256) seen[b] = 0u;
    tf_exl3::lds_barrier();
    for (int i = tid; i < total; i += 256) {
        int blk = in_list[i];
        if (head_blocks > 0 && blk >= head_blocks) {
            blk = tail_blk0 + (blk - head_blocks);
            in_list[i] = blk;
        }
        int out = -1;
        if (blk >= 0 && blk < nb) {
            if (atomicExch(&seen[blk], 1u) == 0u) out = blk;
        }
        uniq_list[i] = out;
    }
}

/* Exact top-K (K <= 16) over a row's hot rescored exact EXL3 blocks. */
__global__ void __launch_bounds__(256)
q4_w10_head_list_topk_k(
    const float *__restrict__ y, const int *__restrict__ list0,
    int vocab, int nb, int hot, uint32_t top_k, uint32_t vocab_start,
    float *__restrict__ out_max, uint32_t *__restrict__ out_top_ids, float *__restrict__ out_top_vals
) {
    __shared__ uint8_t dup[tf_exl3::kScreenMaxHot];
    __shared__ float s_wv[8][16];
    __shared__ int   s_wi[8][16];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int K = (top_k <= 16u) ? (int)top_k : 16;
    const int *rlist = list0 + row * hot;
    if (tid < hot) {
        const int blk = rlist[tid];
        uint8_t d = (blk < 0 || blk >= nb) ? 1u : 0u;
        for (int p = 0; p < tid && !d; ++p) if (rlist[p] == blk) d = 1u;
        dup[tid] = d;
    }
    tf_exl3::lds_barrier();

    float tv[16];
    int   ti[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) { tv[k] = -INFINITY; ti[k] = -1; }

    const long long rbase = (long long)row * vocab;
    const int n_cols = hot * 128;
    for (int idx = tid; idx < n_cols; idx += 256) {
        const int h = idx >> 7;
        if (dup[h]) continue;
        const int col = rlist[h] * 128 + (idx & 127);
        const float v = y[rbase + col];
        if (v > tv[K - 1] || (v == tv[K - 1] && (ti[K - 1] < 0 || col < ti[K - 1]))) {
            int pos = K - 1;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && col < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = col;
        }
    }

    /* Wave-level top-K extraction: K rounds of wave argmax across 32 lanes (fast, 0 LDS contention). */
    int used = 0;
    for (int k = 0; k < K; ++k) {
        float bv = (used < K) ? tv[used] : -INFINITY;
        int   bi = (used < K) ? ti[used] : -1;
        float wv = bv;
        int   wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(wv, o, 32);
            const int   oi = __shfl_xor(wi, o, 32);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
        if (bi == wi && wi >= 0) ++used;
    }
    tf_exl3::lds_barrier();

    if (tid == 0) {
        int ptr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY;
            int   bi = -1;
            int   bw = -1;
            for (int w = 0; w < 8; ++w) {
                const int p = ptr[w];
                if (p < K) {
                    const float cv = s_wv[w][p];
                    const int   ci = s_wi[w][p];
                    if (ci >= 0 && (bi < 0 || cv > bv || (cv == bv && ci < bi))) {
                        bv = cv; bi = ci; bw = w;
                    }
                }
            }
            if (bw >= 0) ptr[bw]++;
            if (k == 0 && out_max != nullptr) out_max[row] = bv;
            out_top_ids[(size_t)row * top_k + k] = (bi >= 0) ? ((uint32_t)bi + vocab_start) : vocab_start;
            out_top_vals[(size_t)row * top_k + k] = bv;
        }
    }
}

template <int K2>
__global__ void __launch_bounds__(256)
q4_w10_mm16_list_k(const tf_exl3::Exl3MmArgs a, const int *__restrict__ list) {
    const int blk = list[blockIdx.x];
    if (blk < 0) return;
    tf_exl3::mm16_body<K2, false, 4>(a, blk);
}

template <int K2>
__global__ void __launch_bounds__(256)
q4_w10_mm32_list_k(const tf_exl3::Exl3MmArgs a, const int *__restrict__ list) {
    const int blk = list[blockIdx.x];
    if (blk < 0) return;
    tf_exl3::mm32_body<K2, false, 4>(a, blk);
}

static inline void q4_launch_mm_list(
    uint32_t k2, uint32_t cnt, const tf_exl3::Exl3MmArgs &a, const int *list, uint32_t grid_n, hipStream_t s
) {
    if (cnt <= 16u) {
        switch (k2) {
            case 8u:  q4_w10_mm16_list_k<8><<<grid_n, 256u, 0, s>>>(a, list); break;
            case 10u: q4_w10_mm16_list_k<10><<<grid_n, 256u, 0, s>>>(a, list); break;
            case 12u: q4_w10_mm16_list_k<12><<<grid_n, 256u, 0, s>>>(a, list); break;
            case 16u: q4_w10_mm16_list_k<16><<<grid_n, 256u, 0, s>>>(a, list); break;
            default: break;
        }
    } else {
        dim3 g(grid_n, 1u, (cnt + 31u) >> 5u);
        switch (k2) {
            case 8u:  q4_w10_mm32_list_k<8><<<g, 256u, 0, s>>>(a, list); break;
            case 10u: q4_w10_mm32_list_k<10><<<g, 256u, 0, s>>>(a, list); break;
            case 12u: q4_w10_mm32_list_k<12><<<g, 256u, 0, s>>>(a, list); break;
            case 16u: q4_w10_mm32_list_k<16><<<g, 256u, 0, s>>>(a, list); break;
            default: break;
        }
    }
}

static inline tf_exl3::Exl3MmArgs q4_make_head_mm_args(
    const Q4W10HeadScreen *h, const __half *xh_chunk, float *y_chunk, uint32_t cnt
) {
    const uint32_t nb = h->N >> 7u;
    tf_exl3::Exl3MmArgs ma{};
    ma.x[0] = xh_chunk;
    ma.suh[0] = nullptr;
    ma.T[0] = (const uint32_t *)h->trellis;
    ma.stride_k[0] = (long long)((h->N / 4u) * h->halves);
    ma.stride_nb[0] = (long long)(32u * h->halves);
    ma.svh[0] = (const __half *)h->svh;
    ma.y[0] = y_chunk;
    ma.N[0] = (int)h->N;
    ma.nb_prefix[0] = 0;
    ma.nb_prefix[1] = (int)nb;
    ma.x_kind = 1; /* FP16 rotated */
    ma.y_kind = 0; /* FP32 */
    ma.M = (int)cnt;
    ma.K = (int)h->K;
    ma.SK = 1;
    ma.count = 1;
    return ma;
}

}  // namespace

void q4_w10_head_screen_free(Q4W10HeadScreen *h) {
    if (h == nullptr) return;
    auto df = [](void *p) { if (p != nullptr) (void)hipFree(p); };
    df(h->codes4);   df(h->scales4); df(h->codes2);   df(h->scales2);
    df(h->enorm4);   df(h->enorm6);  df(h->codes2b);  df(h->scales2b);
    df(h->xh);       df(h->y_f32);   df(h->bmax);     df(h->bsum);     df(h->bub4);
    df(h->xstats);   df(h->list);    df(h->uniq_list);
    df(h->best_val); df(h->local_best); df(h->k_req);
    df(h->need_s2);  df(h->surv_list);  df(h->flags);
    memset(h, 0, sizeof(*h));
}

int q4_w10_head_screen_build(
    const void *trellis, const void *suh, const void *svh,
    uint32_t halves, uint32_t K, uint32_t N, uint32_t max_rows,
    Q4W10HeadScreen *out, size_t *vram_bytes, hipStream_t stream
) {
    memset(out, 0, sizeof(*out));
    if (trellis == nullptr || suh == nullptr || svh == nullptr) return 0;
    if ((K & 127u) != 0u || (N & 127u) != 0u || K == 0u || K > 4096u || N == 0u) return 0;
    const uint32_t nb = N >> 7u;
    if (nb > (uint32_t)tf_exl3::kScreenMaxBlocks) return 0;
    if (halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;

    const size_t c4_b     = (size_t)(K >> 5u) * N * 16u;
    const size_t s4_b     = (size_t)(K >> 7u) * N * 2u;
    const size_t c2_b     = (size_t)N * (K >> 5u) * 16u;
    const size_t s2_b     = (size_t)N * (K >> 7u) * 2u;
    const size_t en_b     = (size_t)N * sizeof(float);
    const size_t c2b_b    = (size_t)(K >> 6u) * N * 16u;
    const size_t s2b_b    = (size_t)(K >> 7u) * N * 2u;
    const size_t xh_b     = (size_t)max_rows * K * 2u;
    const size_t yf_b     = (size_t)32u * N * sizeof(float);
    const size_t bmax_b   = (size_t)64u * nb * sizeof(float);
    const size_t bub4_b   = (size_t)32u * nb * 4u * sizeof(float);
    const size_t xst_b    = (size_t)(32u + 32u * (K >> 5u)) * sizeof(float);
    const size_t list_b   = (size_t)64u * 64u * sizeof(int);
    const size_t best_b   = (size_t)32u * sizeof(float);
    const size_t kreq_b   = (size_t)32u * sizeof(int);
    const size_t ns2_b    = (size_t)nb;
    const size_t surv_b   = (size_t)nb * sizeof(int);
    const size_t flg_b    = 2u * sizeof(unsigned);

    float *d_w = nullptr, *d_wsq = nullptr;
    auto am = [](auto **p, size_t b) { return hipMalloc((void **)p, b) == hipSuccess; };
    if (!am(&out->codes4, c4_b) || !am(&out->scales4, s4_b)
        || !am(&out->codes2, c2_b) || !am(&out->scales2, s2_b)
        || !am(&out->enorm4, en_b) || !am(&out->enorm6, en_b)
        || !am(&out->codes2b, c2b_b) || !am(&out->scales2b, s2b_b)
        || !am(&out->xh, xh_b) || !am(&out->y_f32, yf_b)
        || !am(&out->bmax, bmax_b) || !am(&out->bsum, bmax_b) || !am(&out->bub4, bub4_b)
        || !am(&out->xstats, xst_b) || !am(&out->list, list_b)
        || !am(&out->uniq_list, list_b) || !am(&out->best_val, best_b)
        || !am(&out->local_best, best_b) || !am(&out->k_req, kreq_b)
        || !am(&out->need_s2, ns2_b) || !am(&out->surv_list, surv_b)
        || !am(&out->flags, flg_b)
        || !am(&d_w, (size_t)128u * N * sizeof(float))
        || !am(&d_wsq, (size_t)3u * N * sizeof(float))) {
        if (d_w)    (void)hipFree(d_w);
        if (d_wsq)  (void)hipFree(d_wsq);
        q4_w10_head_screen_free(out);
        return 0;
    }

    (void)hipMemsetAsync(out->flags, 0, flg_b, stream);

    const uint32_t G = K >> 7u;
    const long long stride_k = (long long)((N / 4u) * halves);
    const long long stride_nb = (long long)(32u * halves);
    for (uint32_t g = 0u; g < G; ++g) {
        q4_launch_dequant_group128(
            halves, (const uint32_t *)trellis, d_w, g, N, stride_k, stride_nb, dim3(nb, 8u, 1u), stream
        );
        tf_exl3::HeadScreenPackArgs pa{};
        pa.w = d_w;
        pa.svh = (const __half *)svh;
        pa.codes4 = (tf_exl3::u32x4 *)out->codes4;
        pa.scales4 = (__half *)out->scales4;
        pa.codes2 = (tf_exl3::u32x4 *)out->codes2;
        pa.scales2 = (__half *)out->scales2;
        pa.enorm4 = out->enorm4;
        pa.enorm6 = out->enorm6;
        pa.wsq = d_wsq;
        pa.g = (int)g;
        pa.n_groups = (int)G;
        pa.N = (int)N;
        tf_exl3_head_screen_pack<<<nb, 128u, 0, stream>>>(pa);

        q4_w10_scale_w_svh_k<<<(N + 255u) / 256u, 256u, 0, stream>>>(d_w, (const __half *)svh, N);
        tf_exl3_head_screen_2b_pack<<<nb, 128u, 0, stream>>>(
            d_w, (tf_exl3::u32x4 *)out->codes2b, (__half *)out->scales2b, (int)g, (int)N
        );
    }

    const hipError_t e = hipStreamSynchronize(stream);
    (void)hipFree(d_w);
    (void)hipFree(d_wsq);
    if (e != hipSuccess) {
        q4_w10_head_screen_free(out);
        return 0;
    }

    out->trellis = trellis;
    out->suh = suh;
    out->svh = svh;
    out->halves = halves;
    out->K = K;
    out->N = N;
    out->max_rows = max_rows;
    out->ready = 1u;
    if (vram_bytes != nullptr) {
        *vram_bytes += c4_b + s4_b + c2_b + s2_b + 2u * en_b + c2b_b + s2b_b
                     + xh_b + yf_b + 2u * bmax_b + bub4_b + xst_b + 2u * list_b + best_b + ns2_b + surv_b + flg_b;
    }
    return 1;
}

int q4_w10_head_screen_step(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    uint32_t *out_tokens, float *out_max, float *out_lse,
    uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, uint32_t vocab_start,
    const Q4W10HeadTp2Peer *tp2, hipStream_t stream
) {
    if (h == nullptr || !h->ready || rows == 0u || rows > h->max_rows || top_k > 64u) return 0;
    const uint32_t K = h->K, N = h->N, nb = N >> 7u;
    const int kHot = (top_k <= 1u) ? 2 : 16;

    if (top_k > 1u) {
        q4_head_screen::fill_kreq_k<<<1u, 64u, 0, stream>>>(h->k_req, (int)top_k, 32);
    }
    q4_w10_rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h->suh, (__half *)h->xh, K, rows
    );

    for (uint32_t r0 = 0u; r0 < rows; r0 += 32u) {
        const uint32_t cnt = (rows - r0 < 32u) ? (rows - r0) : 32u;
        const __half *xh_c = (const __half *)h->xh + (size_t)r0 * K;

        tf_exl3::HeadScreenArgs sa{};
        sa.xh = xh_c; sa.codes = (const tf_exl3::u32x4 *)h->codes4;
        sa.scales = (const __half *)h->scales4; sa.enorm = h->enorm4;
        sa.y = nullptr; sa.y_f32 = h->y_f32; sa.bmax = h->bmax;
        sa.bsum = (out_lse != nullptr) ? h->bsum : nullptr;
        sa.bub = h->bub4; sa.xstats = h->xstats;
        sa.y_kind = 0; sa.M = (int)cnt; sa.K = (int)K; sa.N = (int)N;
        if (cnt == 1u)       tf_exl3_head_screen_m1<<<nb, 128u, 0, stream>>>(sa);
        else if (cnt <= 4u)  tf_exl3_head_screen_m4<<<nb, 128u, 0, stream>>>(sa);
        else if (cnt <= 16u) tf_exl3_head_screen_w12<<<nb, 128u, 0, stream>>>(sa);
        else                 tf_exl3_head_screen_w12_m32<<<nb, 128u, 0, stream>>>(sa);

        tf_exl3_head_screen_pick<<<cnt, 512u, 0, stream>>>(h->bmax, h->list, (int)nb, kHot);
        q4_w10_dedup_list_k<<<1u, 256u, 0, stream>>>(h->list, h->uniq_list, (int)(cnt * kHot), (int)nb, 0, 0);

        const tf_exl3::Exl3MmArgs ma = q4_make_head_mm_args(h, xh_c, y_scratch, cnt);
        q4_launch_mm_list(h->halves, cnt, ma, h->uniq_list, cnt * (uint32_t)kHot, stream);

        tf_exl3::HeadScreenMarkArgs mka{};
        mka.y = y_scratch; mka.list0 = h->list; mka.bub4 = h->bub4;
        mka.best_val = h->best_val; mka.need_s2 = h->need_s2;
        mka.k_req = (top_k > 1u) ? h->k_req : nullptr;
        mka.flags = (cnt >= 2u) ? h->flags : nullptr;
        mka.y_kind = 0; mka.M = (int)cnt; mka.N = (int)N; mka.hot = kHot;
        tf_exl3_head_screen_mark<<<(cnt >= 2u) ? 32u : 1u, 512u, 0, stream>>>(mka);

        if (tp2 != nullptr && tp2->peer_recv_f32 != nullptr) {
            q4_head_screen::tp2_tighten_k<<<1u, 512u, 0, stream>>>(
                h->best_val, h->local_best, h->bub4, h->need_s2,
                tp2->peer_recv_f32, tp2->local_recv_f32, tp2->peer_flag, tp2->local_flag,
                tp2->dev_epoch, tp2->slot_f32, (int)cnt, (int)nb
            );
        }

        tf_exl3::HeadScreenRefineArgs ra{};
        ra.xh = xh_c; ra.codes2 = (const tf_exl3::u32x4 *)h->codes2;
        ra.scales2 = (const __half *)h->scales2; ra.enorm6 = h->enorm6; ra.enorm4 = h->enorm4;
        ra.xstats = h->xstats; ra.y_f32 = h->y_f32; ra.need_s2 = h->need_s2;
        ra.best_val = h->best_val; ra.y = y_scratch; ra.surv_list = h->surv_list;
        ra.y_kind = 0; ra.M = (int)cnt; ra.K = (int)K; ra.N = (int)N;
        if (cnt == 1u)       tf_exl3_head_screen_refine_m1<<<nb, 128u, 0, stream>>>(ra);
        else if (cnt <= 4u)  tf_exl3_head_screen_refine_m4<<<nb, 128u, 0, stream>>>(ra);
        else if (cnt <= 8u)  tf_exl3_head_screen_refine_m8<<<nb, 128u, 0, stream>>>(ra);
        else if (cnt <= 16u) tf_exl3_head_screen_refine_m16<<<nb, 128u, 0, stream>>>(ra);
        else                 tf_exl3_head_screen_refine_m32<<<nb, 128u, 0, stream>>>(ra);

        q4_launch_mm_list(h->halves, cnt, ma, h->surv_list, nb, stream);

        if (top_k == 0u) {
            q4_head_screen::screen_argmax_max_k<<<cnt, 256u, 0, stream>>>(
                y_scratch, h->list, h->surv_list, (int)N, (int)nb, kHot,
                vocab_start, out_tokens + r0, (out_max != nullptr) ? (out_max + r0) : nullptr
            );
        } else {
            const float *lbest = (tp2 != nullptr && tp2->peer_recv_f32 != nullptr) ? h->local_best : h->best_val;
            q4_head_screen::screen_topk_lse_k<<<cnt, 256u, 0, stream>>>(
                y_scratch, h->bmax, h->bsum, h->list, h->surv_list, lbest,
                (int)N, (int)nb, kHot, top_k, vocab_start,
                (out_tokens != nullptr) ? (out_tokens + r0) : nullptr,
                (out_max != nullptr) ? (out_max + r0) : nullptr,
                (out_lse != nullptr) ? (out_lse + r0) : nullptr,
                (out_top_ids != nullptr) ? (out_top_ids + (size_t)r0 * top_k) : nullptr,
                (out_top_vals != nullptr) ? (out_top_vals + (size_t)r0 * top_k) : nullptr
            );
        }
    }
    return 1;
}

int q4_w10_head_screen_greedy(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    uint32_t *out_tokens, float *out_max, uint32_t rows, uint32_t vocab_start,
    hipStream_t stream
) {
    return q4_w10_head_screen_step(
        h, x_bf16, y_scratch, out_tokens, out_max, nullptr, nullptr, nullptr,
        rows, 0u, vocab_start, nullptr, stream
    );
}

int q4_w10_head_screen_draft_topk(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    float *out_max, uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, uint32_t vocab_start, int narrow, hipStream_t stream
) {
    if (h == nullptr || !h->ready || rows == 0u || rows > h->max_rows || top_k == 0u || top_k > 16u) return 0;
    const uint32_t K = h->K, N = h->N, nb = N >> 7u;
    constexpr int kDraftHot = 16;
    const int head_blks = (narrow && N == 248320u) ? 768 : 0;
    const int tail_blk0 = (head_blks > 0) ? 1937 : 0;
    const uint32_t nb_grid = (head_blks > 0) ? (uint32_t)(head_blks + ((int)nb - tail_blk0)) : nb;

    q4_w10_rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h->suh, (__half *)h->xh, K, rows
    );

    for (uint32_t r0 = 0u; r0 < rows; r0 += 64u) {
        const uint32_t cnt = (rows - r0 < 64u) ? (rows - r0) : 64u;
        const __half *xh_c = (const __half *)h->xh + (size_t)r0 * K;

        tf_exl3::HeadScreen2bArgs a{};
        a.xh = xh_c; a.codes = (const tf_exl3::u32x4 *)h->codes2b;
        a.scales = (const __half *)h->scales2b; a.y = nullptr; a.bmax = h->bmax;
        a.y_kind = 0; a.M = (int)cnt; a.K = (int)K; a.N = (int)N;
        a.head_blocks = head_blks; a.tail_blk0 = tail_blk0; a.nb_out = (int)nb_grid;
        if (cnt == 1u)       tf_exl3_head_screen_2b_m1<<<nb_grid, 128u, 0, stream>>>(a);
        else if (cnt <= 4u)  tf_exl3_head_screen_2b_m4<<<nb_grid, 128u, 0, stream>>>(a);
        else if (cnt <= 16u) tf_exl3_head_screen_2b_w12_m16<<<nb_grid, 128u, 0, stream>>>(a);
        else if (cnt <= 32u) tf_exl3_head_screen_2b_w12_m32<<<nb_grid, 128u, 0, stream>>>(a);
        else                 tf_exl3_head_screen_2b_w12_m64<<<nb_grid, 256u, 0, stream>>>(a);

        tf_exl3_head_screen_pick<<<cnt, 512u, 0, stream>>>(h->bmax, h->list, (int)nb_grid, kDraftHot);
        q4_w10_dedup_list_k<<<1u, 256u, 0, stream>>>(h->list, h->uniq_list, (int)(cnt * kDraftHot), (int)nb, head_blks, tail_blk0);

        const tf_exl3::Exl3MmArgs ma = q4_make_head_mm_args(h, xh_c, y_scratch, cnt);
        q4_launch_mm_list(h->halves, cnt, ma, h->uniq_list, cnt * (uint32_t)kDraftHot, stream);

        q4_w10_head_list_topk_k<<<cnt, 256u, 0, stream>>>(
            y_scratch, h->list, (int)N, (int)nb, kDraftHot, top_k, vocab_start,
            (out_max != nullptr) ? (out_max + r0) : nullptr,
            out_top_ids + (size_t)r0 * top_k,
            out_top_vals + (size_t)r0 * top_k
        );
    }
    return 1;
}
