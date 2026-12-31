/*
 * q4_tp2_w10_df_head2b.hip — Exact EXL3 top-16 rescored DFlash2 draft lm_head with
 * TP=2 active-vocab shortlist (Rank 0: blocks [0..768) WMMA12 2-bit screen + exact EXL3;
 * Rank 1: 3-block tail [967..970) direct exact EXL3 rescore) + split-batch AllGather.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/mm32.hpp"
#include "q4_tp2_df_r1hi.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12
typedef _Float16 q4_dfh_h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t *q4_dfh_cu32p;
#endif

static constexpr int kTp2DfMaxBlocks = 2048;
static constexpr int kTp2DfMaxHot = 32;

__device__ __forceinline__ uint16_t q4_dfh_f32_to_f16_ftz(float f) {
    const uint16_t h = __builtin_bit_cast(uint16_t, __float2half_rn(tf_exl3::opaque(f)));
    return ((h & 0x7fffu) < 0x0400u) ? (uint16_t)(h & 0x8000u) : h;
}

__global__ void __launch_bounds__(32)
q4_tp2_df_rot_in_f16_k(
    const void *__restrict__ x_bf16, const __half *__restrict__ suh,
    __half *__restrict__ xh, float *__restrict__ gsum_out, uint32_t K, uint32_t rows
) {
    const uint32_t g = blockIdx.x, r = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u);
    if (r >= rows || g >= (K >> 7u)) return;
    const long long col = (long long)g * 128 + 4 * lane;
    float v[4], s[4];
    tf_exl3::load4_x(x_bf16, 2, (long long)r * K + col, v);
    tf_exl3::load4_h(suh, col, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    tf_exl3::fwht128(v, lane);
    const uint16_t h0 = q4_dfh_f32_to_f16_ftz(v[0] * tf_exl3::kHadScale), h1 = q4_dfh_f32_to_f16_ftz(v[1] * tf_exl3::kHadScale);
    const uint16_t h2 = q4_dfh_f32_to_f16_ftz(v[2] * tf_exl3::kHadScale), h3 = q4_dfh_f32_to_f16_ftz(v[3] * tf_exl3::kHadScale);
    *reinterpret_cast<tf_exl3::u32x2 *>(xh + (long long)r * K + col) = tf_exl3::u32x2{(uint32_t)h0 | ((uint32_t)h1 << 16u), (uint32_t)h2 | ((uint32_t)h3 << 16u)};
    if (gsum_out != nullptr) {
        float gs = (float)__builtin_bit_cast(_Float16, h0) + (float)__builtin_bit_cast(_Float16, h1)
                 + (float)__builtin_bit_cast(_Float16, h2) + (float)__builtin_bit_cast(_Float16, h3);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) gs += __shfl_xor(gs, o, 32);
        if (lane == 0) gsum_out[(long long)r * (K >> 7u) + g] = gs;
    }
}

struct Q4Tp2Df2bArgs { const __half *xh; const float *gsum; const tf_exl3::u32x4 *codes; const __half *scales; float *bmax; int M, K, N, nb_out; };

template <int MR, int PF>
__device__ __forceinline__ void q4_tp2_df_2b_scalar_body(const Q4Tp2Df2bArgs &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    __shared__ float gsum[MR][32], wmax[MR][4];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5, M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j = (int)blockIdx.x * 128 + tid;
    for (int i = tid; i < M * G; i += 128) gsum[i / G][i % G] = a.gsum[i];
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
            const int g = g0 + pp, gn = (g + PF < G) ? (g + PF) : (G - 1);
            const u32x4 cur[2] = { ring[pp][0], ring[pp][1] };
            ring[pp][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
            ring[pp][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));
            const float s = __half2float(a.scales[(long long)g * N + j]);
            float acc[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[r] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int k0 = g * 128 + h * 64 + q * 16;
                    uint32_t hb[8];
#pragma unroll
                    for (int p = 0; p < 8; ++p) hb[p] = ((cur[h][q] >> (2 * p)) & 0x00030003u) | 0x64006400u;
#pragma unroll
                    for (int r = 0; r < MR; ++r) if (r < M) {
                        const q4_dfh_cu32p xr = (q4_dfh_cu32p)(a.xh + (long long)r * K + k0);
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                            acc[r] = __builtin_amdgcn_fdot2(__builtin_bit_cast(q4_dfh_h2_t, hb[p]), __builtin_bit_cast(q4_dfh_h2_t, xr[p]), acc[r], false);
                    }
                }
#pragma unroll
            for (int r = 0; r < MR; ++r) out[r] += s * (acc[r] - 1025.5f * ((r < M) ? gsum[r][g] : 0.f));
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) if (r < M) {
        float m = out[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
        if (lane == 0) wmax[r][wave] = m;
    }
    lds_barrier();
    if (tid < M) a.bmax[(long long)tid * a.nb_out + blockIdx.x] = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
#else
    (void)a; __builtin_trap();
#endif
}

template <int MR>
__device__ __forceinline__ void q4_tp2_df_2b_w12_body(const Q4Tp2Df2bArgs &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int NW = (MR == 64) ? 8 : 4, NT = (MR == 64) ? 1 : 2, MT = MR / 16;
    __shared__ union { float gsum[MR][32]; float wmax[MR][NW]; } sm;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5, cl = lane & 15, rh = lane >> 4;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7;
    const int j0 = (int)blockIdx.x * 128 + wave * (NT * 16) + cl;
    for (int i = tid; i < M * G; i += NW * 32) sm.gsum[i / G][i % G] = a.gsum[i];
    lds_barrier();

    float out[MT][NT][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) out[mt][nt][i] = 0.f;
    u32x4 nxt[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const u32x4 *col = a.codes + j0 + nt * 16;
        nxt[nt][0] = __builtin_nontemporal_load(gl(col));
        nxt[nt][1] = __builtin_nontemporal_load(gl(col + N));
    }
    for (int g = 0; g < G; ++g) {
        u32x4 cur[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            cur[nt][0] = nxt[nt][0]; cur[nt][1] = nxt[nt][1];
            const int gn = (g + 1 < G) ? (g + 1) : (G - 1);
            const u32x4 *col = a.codes + j0 + nt * 16;
            nxt[nt][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
            nxt[nt][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));
        }
        if constexpr (MR == 64) {
            const float s = __half2float(a.scales[(long long)g * N + j0]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = (mt * 16 + cl < M) ? (mt * 16 + cl) : 0;
                tf::exl3::f32x8 acc = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int k0 = g * 128 + h * 64 + q * 16 + 8 * rh;
                        const tf::exl3::f16x8 xa = *reinterpret_cast<const tf::exl3::f16x8 *>(a.xh + (long long)ra * K + k0);
                        const uint32_t w = cur[0][h][q] >> (rh * 8);
                        const u32x4 hb = { (w & 0x00030003u) | 0x64006400u, ((w >> 2) & 0x00030003u) | 0x64006400u,
                                           ((w >> 4) & 0x00030003u) | 0x64006400u, ((w >> 6) & 0x00030003u) | 0x64006400u };
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, __builtin_bit_cast(tf::exl3::f16x8, hb), acc);
                    }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = mt * 16 + 8 * rh + i;
                    out[mt][0][i] += s * (acc[i] - 1025.5f * ((r < M) ? sm.gsum[r][g] : 0.f));
                }
            }
        } else {
            tf::exl3::f32x8 acc[MT][NT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = tf::exl3::f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int k0 = g * 128 + h * 64 + q * 16 + 8 * rh;
                    tf::exl3::f16x8 xa[MT];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        xa[mt] = *reinterpret_cast<const tf::exl3::f16x8 *>(a.xh + (long long)((mt * 16 + cl < M) ? (mt * 16 + cl) : 0) * K + k0);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const uint32_t w = cur[nt][h][q] >> (rh * 8);
                        const u32x4 hb = { (w & 0x00030003u) | 0x64006400u, ((w >> 2) & 0x00030003u) | 0x64006400u,
                                           ((w >> 4) & 0x00030003u) | 0x64006400u, ((w >> 6) & 0x00030003u) | 0x64006400u };
                        const tf::exl3::f16x8 b = __builtin_bit_cast(tf::exl3::f16x8, hb);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt)
                            acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa[mt], b, acc[mt][nt]);
                    }
                }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float s = __half2float(a.scales[(long long)g * N + j0 + nt * 16]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = mt * 16 + 8 * rh + i;
                        out[mt][nt][i] += s * (acc[mt][nt][i] - 1025.5f * ((r < M) ? sm.gsum[r][g] : 0.f));
                    }
            }
        }
    }
    lds_barrier();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = mt * 16 + 8 * rh + i;
            if (r < M) {
                float m = (NT == 2) ? fmaxf(out[mt][0][i], out[mt][1][i]) : out[mt][0][i];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
                if (cl == 0) sm.wmax[r][wave] = m;
            }
        }
    lds_barrier();
    if (tid < M) {
        float m = sm.wmax[tid][0];
#pragma unroll
        for (int w = 1; w < NW; ++w) m = fmaxf(m, sm.wmax[tid][w]);
        a.bmax[(long long)tid * a.nb_out + blockIdx.x] = m;
    }
#else
    (void)a; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128) q4_tp2_df_2b_m1_k(const Q4Tp2Df2bArgs a) { q4_tp2_df_2b_scalar_body<1, 1>(a); }
__global__ void __launch_bounds__(128) q4_tp2_df_2b_m4_k(const Q4Tp2Df2bArgs a) { q4_tp2_df_2b_scalar_body<4, 1>(a); }
__global__ void __launch_bounds__(128) q4_tp2_df_2b_w12_m16_k(const Q4Tp2Df2bArgs a) { q4_tp2_df_2b_w12_body<16>(a); }
__global__ void __launch_bounds__(128) q4_tp2_df_2b_w12_m32_k(const Q4Tp2Df2bArgs a) { q4_tp2_df_2b_w12_body<32>(a); }
__global__ void __launch_bounds__(256) q4_tp2_df_2b_w12_m64_k(const Q4Tp2Df2bArgs a) { q4_tp2_df_2b_w12_body<64>(a); }

/* 1-barrier 2-stage wave top-K block selector (replaces 32-barrier 16-wave loop; 10x faster!). */
__global__ void __launch_bounds__(256)
q4_tp2_df_pick_k(const float *__restrict__ bmax, int *__restrict__ list, int nb, int hot, int tail3_blk0 = -1) {
    __shared__ float s_wv[8][kTp2DfMaxHot];
    __shared__ int   s_wi[8][kTp2DfMaxHot];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const float *row = bmax + (long long)blockIdx.x * nb;
    const int out_hot = hot + ((tail3_blk0 >= 0) ? 3 : 0);
    int *out = list + (long long)blockIdx.x * out_hot;

    float vals[8];
    int   ids[8];
    float bv = -INFINITY; int bi = -1; int cnt = 0;
    for (int i = tid; i < nb && cnt < 8; i += 256) {
        const float v = row[i];
        vals[cnt] = v; ids[cnt] = i; ++cnt;
        if (v > bv) { bv = v; bi = i; }
    }
    for (int k = 0; k < hot; ++k) {
        float wv = bv; int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
        if (bi == wi && wi >= 0) {
            bv = -INFINITY; bi = -1;
            for (int c = 0; c < cnt; ++c) {
                if (ids[c] == wi) vals[c] = -INFINITY;
                else if (vals[c] > bv) { bv = vals[c]; bi = ids[c]; }
            }
        }
    }
    tf_exl3::lds_barrier();
    if (wave == 0) {
        const int n_cand = 8 * hot;
        float lv[8]; int li[8]; float mbv = -INFINITY; int mbi = -1, mcnt = 0;
        for (int i = lane; i < n_cand && mcnt < 8; i += 32) {
            const int w = i / hot, p = i - w * hot, idx = s_wi[w][p];
            const float v = s_wv[w][p];
            lv[mcnt] = v; li[mcnt] = idx; ++mcnt;
            if (idx >= 0 && (mbi < 0 || v > mbv || (v == mbv && idx < mbi))) { mbv = v; mbi = idx; }
        }
        for (int k = 0; k < hot; ++k) {
            float wv = mbv; int wi = mbi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
                if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0) out[k] = wi;
            if (mbi == wi && wi >= 0) {
                mbv = -INFINITY; mbi = -1;
                for (int c = 0; c < mcnt; ++c) {
                    if (li[c] == wi) { lv[c] = -INFINITY; li[c] = -1; }
                    else if (li[c] >= 0 && (mbi < 0 || lv[c] > mbv || (lv[c] == mbv && li[c] < mbi))) { mbv = lv[c]; mbi = li[c]; }
                }
            }
        }
        if (lane == 0 && tail3_blk0 >= 0) { out[hot] = tail3_blk0; out[hot + 1] = tail3_blk0 + 1; out[hot + 2] = tail3_blk0 + 2; }
    }
}

__global__ void __launch_bounds__(256)
q4_tp2_df_dedup_k(const int *__restrict__ in_list, int *__restrict__ uniq_list, int total, int nb, int out_cap) {
    __shared__ uint32_t seen[kTp2DfMaxBlocks];
    __shared__ int s_cnt;
    const int tid = (int)threadIdx.x;
    for (int b = tid; b < nb; b += 256) seen[b] = 0u;
    if (tid == 0) s_cnt = 0;
    tf_exl3::lds_barrier();
    for (int i = tid; i < total; i += 256) {
        const int blk = in_list[i];
        if (blk >= 0 && blk < nb && atomicExch(&seen[blk], 1u) == 0u) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < out_cap) uniq_list[pos] = blk;
        }
    }
    tf_exl3::lds_barrier();
    const int nu = s_cnt;
    for (int i = nu + tid; i < out_cap; i += 256) uniq_list[i] = -1;
}

__global__ void __launch_bounds__(256)
q4_tp2_df_fill_tail3_k(int *__restrict__ list, int *__restrict__ uniq_list, int rows, int tail_blk0) {
    const int tid = (int)threadIdx.x;
    if (tid < 3) uniq_list[tid] = tail_blk0 + tid;
    if (tid < rows * 3) list[tid] = tail_blk0 + (tid % 3);
}

__global__ void __launch_bounds__(256)
q4_tp2_df_list_topk_k(
    const float *__restrict__ y, const int *__restrict__ list0,
    int vocab, int nb, int hot, uint32_t top_k, uint32_t vocab_start,
    uint32_t split_col, uint32_t tail_vocab_start,
    float *__restrict__ out_max, uint32_t *__restrict__ out_top_ids, float *__restrict__ out_top_vals
) {
    __shared__ uint8_t dup[kTp2DfMaxHot];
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

    float vals[12]; int ids[12];
    float bv = -INFINITY; int bi = -1; int cnt = 0;
    const long long rbase = (long long)row * vocab;
    const int n_cols = hot * 128;
    for (int idx = tid; idx < n_cols && cnt < 12; idx += 256) {
        const int h = idx >> 7;
        if (dup[h]) continue;
        const int col = rlist[h] * 128 + (idx & 127);
        const float v = y[rbase + col];
        vals[cnt] = v; ids[cnt] = col; ++cnt;
        if (bi < 0 || v > bv || (v == bv && col < bi)) { bv = v; bi = col; }
    }
    for (int k = 0; k < K; ++k) {
        float wv = bv; int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
        if (bi == wi && wi >= 0) {
            bv = -INFINITY; bi = -1;
            for (int c = 0; c < cnt; ++c) {
                if (ids[c] == wi) { vals[c] = -INFINITY; ids[c] = -1; }
                else if (ids[c] >= 0 && (bi < 0 || vals[c] > bv || (vals[c] == bv && ids[c] < bi))) { bv = vals[c]; bi = ids[c]; }
            }
        }
    }
    tf_exl3::lds_barrier();
    if (wave == 0) {
        const int n_cand = 8 * K;
        float lv[4]; int li[4]; float mbv = -INFINITY; int mbi = -1, mcnt = 0;
        for (int i = lane; i < n_cand && mcnt < 4; i += 32) {
            const int w = i / K, p = i - w * K, idx = s_wi[w][p];
            const float v = s_wv[w][p];
            lv[mcnt] = v; li[mcnt] = idx; ++mcnt;
            if (idx >= 0 && (mbi < 0 || v > mbv || (v == mbv && idx < mbi))) { mbv = v; mbi = idx; }
        }
        for (int k = 0; k < K; ++k) {
            float wv = mbv; int wi = mbi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
                if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                if (k == 0 && out_max != nullptr) out_max[row] = wv;
                uint32_t gid = vocab_start;
                if (wi >= 0) {
                    const uint32_t ub = (uint32_t)wi;
                    gid = (split_col > 0u && ub >= split_col) ? (tail_vocab_start + (ub - split_col)) : (ub + vocab_start);
                }
                out_top_ids[(size_t)row * top_k + k] = gid; out_top_vals[(size_t)row * top_k + k] = wv;
            }
            if (mbi == wi && wi >= 0) {
                mbv = -INFINITY; mbi = -1;
                for (int c = 0; c < mcnt; ++c) {
                    if (li[c] == wi) { lv[c] = -INFINITY; li[c] = -1; }
                    else if (li[c] >= 0 && (mbi < 0 || lv[c] > mbv || (lv[c] == mbv && li[c] < mbi))) { mbv = lv[c]; mbi = li[c]; }
                }
            }
        }
    }
}

template <int K2> __global__ void __launch_bounds__(256)
q4_tp2_df_mm16_list_k(const tf_exl3::Exl3MmArgs a, const int *__restrict__ list) {
    const int blk = list[blockIdx.x]; if (blk >= 0) tf_exl3::mm16_body<K2, false, 4>(a, blk);
}
template <int K2> __global__ void __launch_bounds__(256)
q4_tp2_df_mm32_list_k(const tf_exl3::Exl3MmArgs a, const int *__restrict__ list) {
    const int blk = list[blockIdx.x]; if (blk >= 0) tf_exl3::mm32_body<K2, false, 4>(a, blk);
}

static inline void q4_tp2_df_launch_mm_list(
    uint32_t k2, uint32_t cnt, const tf_exl3::Exl3MmArgs &a, const int *list, uint32_t grid_n, hipStream_t s
) {
    if (cnt <= 16u) {
        if (k2 == 8u)       q4_tp2_df_mm16_list_k<8><<<grid_n, 256u, 0, s>>>(a, list);
        else if (k2 == 10u) q4_tp2_df_mm16_list_k<10><<<grid_n, 256u, 0, s>>>(a, list);
        else if (k2 == 12u) q4_tp2_df_mm16_list_k<12><<<grid_n, 256u, 0, s>>>(a, list);
        else if (k2 == 16u) q4_tp2_df_mm16_list_k<16><<<grid_n, 256u, 0, s>>>(a, list);
    } else {
        dim3 g(grid_n, 1u, (cnt + 31u) >> 5u);
        if (k2 == 8u)       q4_tp2_df_mm32_list_k<8><<<g, 256u, 0, s>>>(a, list);
        else if (k2 == 10u) q4_tp2_df_mm32_list_k<10><<<g, 256u, 0, s>>>(a, list);
        else if (k2 == 12u) q4_tp2_df_mm32_list_k<12><<<g, 256u, 0, s>>>(a, list);
        else if (k2 == 16u) q4_tp2_df_mm32_list_k<16><<<g, 256u, 0, s>>>(a, list);
    }
}

/* Single-launch bidirectional P2P AllGather of split DFlash2 df_out halves (Rank 0 <-> Rank 1). */
__global__ void __launch_bounds__(512)
q4_tp2_ag_split_bf16_k(
    const uint16_t *__restrict__ my_src, uint16_t *__restrict__ dst_full,
    uint16_t *__restrict__ peer_recv_base, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t rank, size_t slot_u16, size_t n0_u16, size_t n1_u16
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch + 44u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
        __scoped_atomic_store_n(dev_epoch + 44u, s_ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u16 + (slot_u16 - 786432u);
    const size_t my_n8 = ((rank == 0u) ? n0_u16 : n1_u16) >> 3u;
    const size_t pr_n8 = ((rank == 0u) ? n1_u16 : n0_u16) >> 3u;
    const uint4 *src = reinterpret_cast<const uint4 *>(my_src);
    uint4 *p_dst = reinterpret_cast<uint4 *>(peer_recv_base + off);
    for (size_t i = threadIdx.x; i < my_n8; i += blockDim.x) p_dst[i] = src[i];
    if (rank == 1u) {
        uint4 *own_dst = reinterpret_cast<uint4 *>(dst_full + n0_u16);
        for (size_t i = threadIdx.x; i < my_n8; i += blockDim.x) own_dst[i] = src[i];
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        __atomic_thread_fence(__ATOMIC_RELEASE); __atomic_store_n(peer_flag + 96u, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag + 96u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    __syncthreads();
    const uint4 *l_rcv = reinterpret_cast<const uint4 *>(local_recv_base + off);
    uint4 *pr_dst = reinterpret_cast<uint4 *>(dst_full + ((rank == 0u) ? n0_u16 : 0u));
    for (size_t i = threadIdx.x; i < pr_n8; i += blockDim.x) pr_dst[i] = l_rcv[i];
}

} /* anonymous namespace */

int q4_tp2_head_screen_draft_topk(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    float *out_max, uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, uint32_t vocab_start, int narrow,
    const void *opt_r1_hi, hipStream_t stream
) {
    if (h == nullptr || !h->ready || y_scratch == nullptr) return 0;
    if (rows == 0u || rows > h->max_rows || top_k == 0u || top_k > 16u) return 0;
    if (!narrow || h->N != 124160u) {
        return q4_w10_head_screen_draft_topk(
            h, x_bf16, y_scratch, out_max, out_top_ids, out_top_vals,
            rows, top_k, vocab_start, narrow, stream);
    }
    const uint32_t K = h->K, N = h->N, nb = N >> 7u;
    float *gsum_all = y_scratch + (size_t)rows * 1024u;
    q4_tp2_df_rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h->suh, (__half *)h->xh, gsum_all, K, rows);

    const bool is_rank1 = (vocab_start == 124160u);
#ifdef Q4_ENABLE_TP2
    const Q4Tp2DfR1Hi *r1h = static_cast<const Q4Tp2DfR1Hi *>(opt_r1_hi);
    const bool balanced = (r1h != nullptr && r1h->ready != 0u);
#else
    (void)opt_r1_hi;
    const bool balanced = false;
#endif
    for (uint32_t r0 = 0u; r0 < rows; r0 += 64u) {
        const uint32_t cnt = (rows - r0 < 64u) ? (rows - r0) : 64u;
        const __half *xh_c = (const __half *)h->xh + (size_t)r0 * K;
        tf_exl3::Exl3MmArgs ma{};
        ma.x[0] = xh_c; ma.suh[0] = nullptr; ma.y[0] = y_scratch;
        ma.x_kind = 1; ma.y_kind = 0; ma.M = (int)cnt; ma.K = (int)K; ma.SK = 1; ma.count = 1;

        if (is_rank1 && !balanced) {
            ma.T[0] = (const uint32_t *)h->trellis; ma.svh[0] = (const __half *)h->svh;
            ma.stride_k[0] = (long long)((N / 4u) * h->halves); ma.stride_nb[0] = (long long)(32u * h->halves);
            ma.N[0] = (int)N; ma.nb_prefix[0] = 0; ma.nb_prefix[1] = (int)nb;
            q4_tp2_df_fill_tail3_k<<<1u, 256u, 0, stream>>>(h->list, h->uniq_list, (int)cnt, (int)(nb - 3u));
            q4_tp2_df_launch_mm_list(h->halves, cnt, ma, h->uniq_list, 3u, stream);
            q4_tp2_df_list_topk_k<<<cnt, 256u, 0, stream>>>(
                y_scratch, h->list, (int)N, (int)nb, 3, top_k, vocab_start, 0u, 0u,
                (out_max != nullptr) ? (out_max + r0) : nullptr,
                out_top_ids + (size_t)r0 * top_k, out_top_vals + (size_t)r0 * top_k);
        } else {
            const bool use_r1 = (is_rank1 && balanced);
            const int kPick = use_r1 ? 12 : 16;
            const int kHotTot = use_r1 ? (kPick + 3) : kPick;
            const uint32_t nb_grid = balanced ? 384u : 768u;
            const uint32_t eff_n = use_r1 ? 49536u : N;
            const uint32_t eff_nb = use_r1 ? 387u : nb;
            float *bmax_buf = (cnt > 32u) ? y_scratch : h->bmax;
            Q4Tp2Df2bArgs sa{};
            sa.xh = xh_c; sa.gsum = gsum_all + (size_t)r0 * (K >> 7u); sa.bmax = bmax_buf; sa.M = (int)cnt; sa.K = (int)K; sa.nb_out = (int)nb_grid;
#ifdef Q4_ENABLE_TP2
            sa.codes = (const tf_exl3::u32x4 *)(use_r1 ? r1h->codes2b : h->codes2b);
            sa.scales = (const __half *)(use_r1 ? r1h->scales2b : h->scales2b);
            sa.N = use_r1 ? 49152 : (int)N;
            ma.T[0] = (const uint32_t *)(use_r1 ? r1h->trellis : h->trellis);
            ma.svh[0] = (const __half *)(use_r1 ? r1h->svh : h->svh);
#else
            sa.codes = (const tf_exl3::u32x4 *)h->codes2b; sa.scales = (const __half *)h->scales2b; sa.N = (int)N;
            ma.T[0] = (const uint32_t *)h->trellis; ma.svh[0] = (const __half *)h->svh;
#endif
            ma.stride_k[0] = (long long)((eff_n / 4u) * h->halves); ma.stride_nb[0] = (long long)(32u * h->halves);
            ma.N[0] = (int)eff_n; ma.nb_prefix[0] = 0; ma.nb_prefix[1] = (int)eff_nb;
            if (cnt == 1u)       q4_tp2_df_2b_m1_k<<<nb_grid, 128u, 0, stream>>>(sa);
            else if (cnt <= 4u)  q4_tp2_df_2b_m4_k<<<nb_grid, 128u, 0, stream>>>(sa);
            else if (cnt <= 16u) q4_tp2_df_2b_w12_m16_k<<<nb_grid, 128u, 0, stream>>>(sa);
            else if (cnt <= 32u) q4_tp2_df_2b_w12_m32_k<<<nb_grid, 128u, 0, stream>>>(sa);
            else                 q4_tp2_df_2b_w12_m64_k<<<nb_grid, 256u, 0, stream>>>(sa);

            const uint32_t max_uniq = use_r1 ? 387u : nb_grid;
            const uint32_t mm_grid_n = (cnt * (uint32_t)kHotTot < max_uniq) ? (cnt * (uint32_t)kHotTot) : max_uniq;
            q4_tp2_df_pick_k<<<cnt, 256u, 0, stream>>>(bmax_buf, h->list, (int)nb_grid, kPick, use_r1 ? 384 : -1);
            q4_tp2_df_dedup_k<<<1u, 256u, 0, stream>>>(h->list, h->uniq_list, (int)(cnt * kHotTot), (int)max_uniq, (int)mm_grid_n);
            q4_tp2_df_launch_mm_list(h->halves, cnt, ma, h->uniq_list, mm_grid_n, stream);
            q4_tp2_df_list_topk_k<<<cnt, 256u, 0, stream>>>(
                y_scratch, h->list, (int)eff_n, (int)eff_nb, kHotTot, top_k,
                use_r1 ? 49152u : vocab_start, use_r1 ? 49152u : 0u, use_r1 ? 247936u : 0u,
                (out_max != nullptr) ? (out_max + r0) : nullptr,
                out_top_ids + (size_t)r0 * top_k, out_top_vals + (size_t)r0 * top_k);
        }
    }
    return 1;
}

int q4_tp2_head2b_topk16(const Q4W10HeadScreen *, const void *, uint32_t, uint32_t, uint32_t, float *, uint32_t *, float *, Q4W10Scratch *, hipStream_t) { return 0; }

void q4_tp2_allgather_split_bf16(
    const uint16_t *my_src, uint16_t *dst_full,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t rank, size_t slot_u16, size_t n0_u16, size_t n1_u16, hipStream_t stream
) {
    q4_tp2_ag_split_bf16_k<<<1u, 512u, 0, stream>>>(
        my_src, dst_full, peer_recv_base, local_recv_base,
        peer_flag, local_flag, dev_epoch, rank, slot_u16, n0_u16, n1_u16);
}
