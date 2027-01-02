#pragma once
/*
 * q4_tp2_head_screen.hpp — Certified 0-ULP TP=2 greedy target lm_head screen
 * (`top_k == 0`, `rows <= 16`) with clean release-only P2P threshold tighten
 * (no `global_inv` / per-WG system fence). Included by `q4_tp2_w10_topk.hip`.
 */

#include "exl3/mm32.hpp"

namespace tf_exl3 {

constexpr int kScreenMaxK = 4096;
constexpr int kScreenMaxRows = 32;
constexpr int kScreenMaxHot = 64;
constexpr int kScreenMaxBlocks = 2048;

#if TF_DEVICE_WMMA_GFX12
typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t *cu32p;

__device__ __forceinline__ uint32_t screen_ord(float v) {
    if (!(v == v)) return 0x007fffffu;
    const uint32_t u = (v == 0.f) ? 0u : __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float screen_unord(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}
#endif

} /* namespace tf_exl3 */

#include "exl3/head_screen_exact.hpp"

namespace q4_tp2_hs {

__device__ __forceinline__ bool logit_better(float a, int ia, float b, int ib) {
    const bool na = !(a == a), nb = !(b == b);
    if (na || nb) return na && (!nb || ia < ib);
    return a > b || (a == b && ia < ib);
}

__device__ __forceinline__ uint16_t f32_to_f16_ftz(float f) {
    const uint16_t h = __builtin_bit_cast(uint16_t, __float2half_rn(tf_exl3::opaque(f)));
    return ((h & 0x7fffu) < 0x0400u) ? (uint16_t)(h & 0x8000u) : h;
}

__global__ void __launch_bounds__(32)
rot_in_f16_k(
    const void *__restrict__ x_bf16, const __half *__restrict__ suh,
    __half *__restrict__ xh, uint32_t K, uint32_t rows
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
    const uint32_t lo = (uint32_t)f32_to_f16_ftz(v[0] * tf_exl3::kHadScale)
                      | ((uint32_t)f32_to_f16_ftz(v[1] * tf_exl3::kHadScale) << 16u);
    const uint32_t hi = (uint32_t)f32_to_f16_ftz(v[2] * tf_exl3::kHadScale)
                      | ((uint32_t)f32_to_f16_ftz(v[3] * tf_exl3::kHadScale) << 16u);
    *reinterpret_cast<tf_exl3::u32x2 *>(xh + (long long)r * K + col) = tf_exl3::u32x2{lo, hi};
}

#if TF_DEVICE_WMMA_GFX12
__global__ void __launch_bounds__(128) screen4_m1_k(const tf_exl3::HeadScreenArgs a) { tf_exl3::screen4_body<1>(a); }
__global__ void __launch_bounds__(128) screen4_m4_k(const tf_exl3::HeadScreenArgs a) { tf_exl3::screen4_body<4>(a); }
__global__ void __launch_bounds__(128) screen4_w12_k(const tf_exl3::HeadScreenArgs a) { tf_exl3::screen4_w12_body(a); }
__global__ void __launch_bounds__(512) mark_k(const tf_exl3::HeadScreenMarkArgs a) { tf_exl3::screen_mark_body(a); }
__global__ void __launch_bounds__(128) refine_m1_k(const tf_exl3::HeadScreenRefineArgs a) { tf_exl3::screen_refine_body<1>(a); }
__global__ void __launch_bounds__(128) refine_m4_k(const tf_exl3::HeadScreenRefineArgs a) { tf_exl3::screen_refine_body<4>(a); }
__global__ void __launch_bounds__(128) refine_m8_k(const tf_exl3::HeadScreenRefineArgs a) { tf_exl3::screen_refine_body<8>(a); }
__global__ void __launch_bounds__(128) refine_m16_k(const tf_exl3::HeadScreenRefineArgs a) { tf_exl3::screen_refine_body<16>(a); }
#else
__global__ void __launch_bounds__(128) screen4_m1_k(const tf_exl3::HeadScreenArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(128) screen4_m4_k(const tf_exl3::HeadScreenArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(128) screen4_w12_k(const tf_exl3::HeadScreenArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(512) mark_k(const tf_exl3::HeadScreenMarkArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(128) refine_m1_k(const tf_exl3::HeadScreenRefineArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(128) refine_m4_k(const tf_exl3::HeadScreenRefineArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(128) refine_m8_k(const tf_exl3::HeadScreenRefineArgs) { __builtin_trap(); }
__global__ void __launch_bounds__(128) refine_m16_k(const tf_exl3::HeadScreenRefineArgs) { __builtin_trap(); }
#endif

__global__ void __launch_bounds__(256)
pick_k(const float *__restrict__ bmax, int *__restrict__ list, int nb, int hot) {
    __shared__ float s_wv[8][16];
    __shared__ int   s_wi[8][16];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const float *row = bmax + (long long)blockIdx.x * nb;
    int *out = list + (long long)blockIdx.x * hot;

    float vals[8]; int ids[8];
    float bv = -INFINITY; int bi = -1; int cnt = 0;
    for (int i = tid; i < nb && cnt < 8; i += 256) {
        const float v = row[i];
        vals[cnt] = v; ids[cnt] = i; ++cnt;
        if (bi < 0 || logit_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    for (int k = 0; k < hot; ++k) {
        float wv = bv; int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
            if (oi >= 0 && (wi < 0 || logit_better(ov, oi, wv, wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
        if (bi == wi && wi >= 0) {
            bv = -INFINITY; bi = -1;
            for (int c = 0; c < cnt; ++c) {
                if (ids[c] == wi) { vals[c] = -INFINITY; ids[c] = -1; }
                else if (ids[c] >= 0 && (bi < 0 || logit_better(vals[c], ids[c], bv, bi))) {
                    bv = vals[c]; bi = ids[c];
                }
            }
        }
    }
    tf_exl3::lds_barrier();
    if (wave == 0) {
        const int n_cand = 8 * hot;
        float lv[4]; int li[4];
        float mbv = -INFINITY; int mbi = -1; int mcnt = 0;
        for (int i = lane; i < n_cand && mcnt < 4; i += 32) {
            const int w = i / hot, p = i - w * hot;
            const float v = s_wv[w][p]; const int idx = s_wi[w][p];
            lv[mcnt] = v; li[mcnt] = idx; ++mcnt;
            if (idx >= 0 && (mbi < 0 || logit_better(v, idx, mbv, mbi))) { mbv = v; mbi = idx; }
        }
        for (int k = 0; k < hot; ++k) {
            float wv = mbv; int wi = mbi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
                if (oi >= 0 && (wi < 0 || logit_better(ov, oi, wv, wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0) out[k] = (wi >= 0) ? wi : 0;
            if (mbi == wi && wi >= 0) {
                mbv = -INFINITY; mbi = -1;
                for (int c = 0; c < mcnt; ++c) {
                    if (li[c] == wi) { lv[c] = -INFINITY; li[c] = -1; }
                    else if (li[c] >= 0 && (mbi < 0 || logit_better(lv[c], li[c], mbv, mbi))) {
                        mbv = lv[c]; mbi = li[c];
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
dedup_k(const int *__restrict__ in_list, int *__restrict__ uniq_list, int total, int nb) {
    __shared__ uint32_t seen[tf_exl3::kScreenMaxBlocks];
    const int tid = (int)threadIdx.x;
    for (int b = tid; b < nb; b += 256) seen[b] = 0u;
    tf_exl3::lds_barrier();
    for (int i = tid; i < total; i += 256) {
        const int blk = in_list[i];
        int out = -1;
        if (blk >= 0 && blk < nb && atomicExch(&seen[blk], 1u) == 0u) out = blk;
        uniq_list[i] = out;
    }
}

template <int K2> __global__ void __launch_bounds__(256)
mm16_list_k(const tf_exl3::Exl3MmArgs a, const int *__restrict__ list) {
    const int blk = list[blockIdx.x]; if (blk >= 0) tf_exl3::mm16_body<K2, false, 4>(a, blk);
}

static inline void launch_mm16_list(
    uint32_t k2, const tf_exl3::Exl3MmArgs &a, const int *list, uint32_t grid_n, hipStream_t s
) {
    if (k2 == 8u)       mm16_list_k<8><<<grid_n, 256u, 0, s>>>(a, list);
    else if (k2 == 10u) mm16_list_k<10><<<grid_n, 256u, 0, s>>>(a, list);
    else if (k2 == 12u) mm16_list_k<12><<<grid_n, 256u, 0, s>>>(a, list);
    else if (k2 == 16u) mm16_list_k<16><<<grid_n, 256u, 0, s>>>(a, list);
}

/* Single-block P2P global threshold tighten (release-only fence, ZERO global_inv!). */
__global__ void __launch_bounds__(512)
tp2_tighten_k(
    float *__restrict__ best_val, float *__restrict__ local_best,
    const float *__restrict__ bub4, uint8_t *__restrict__ need_s2,
    float *__restrict__ peer_recv_base, const float *__restrict__ local_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, size_t slot_f32, int M, int nb
) {
    __shared__ uint32_t s_ep;
    __shared__ float s_best[tf_exl3::kScreenMaxRows];
    const int tid = (int)threadIdx.x;
    if (tid == 0) { s_ep = (*dev_epoch) + 1u; *dev_epoch = s_ep; }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_f32;
    float *__restrict__ p_dst = peer_recv_base + off;
    const float *__restrict__ l_rcv = local_recv_base + off;

    if (tid < M) { const float lv = best_val[tid]; local_best[tid] = lv; p_dst[tid] = lv; }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    __syncthreads();
    if (tid < M) {
        const float lv = local_best[tid], pv = l_rcv[tid];
        const float gv = (!(lv == lv) || !(pv == pv)) ? __int_as_float(0xff800000) : fmaxf(lv, pv);
        s_best[tid] = gv;
        best_val[tid] = gv;
    }
    __syncthreads();

    for (int b = tid; b < nb; b += 512) {
        const uint8_t cur = need_s2[b];
        if (cur != 0u) {
            uint8_t keep = 0u;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (((cur >> w) & 1u) != 0u) {
                    for (int r = 0; r < M; ++r) {
                        if (!(bub4[((long long)r * nb + b) * 4 + w] < s_best[r])) {
                            keep |= (uint8_t)(1u << w);
                            break;
                        }
                    }
                }
            }
            need_s2[b] = keep;
        }
    }
}

__global__ void __launch_bounds__(256)
argmax_max_k(
    const float *__restrict__ y, const int *__restrict__ list0, const int *__restrict__ surv_list,
    int vocab, int nb, int hot, uint32_t vocab_start,
    uint32_t *__restrict__ out_tokens, float *__restrict__ out_max
) {
    __shared__ int s_surv[tf_exl3::kScreenMaxBlocks];
    __shared__ int s_cnt;
    __shared__ float sv[8]; __shared__ int si[8];
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const long long rbase = (long long)row * vocab;
    if (tid == 0) s_cnt = 0;
    tf_exl3::lds_barrier();
    for (int b = tid; b < nb; b += 256) {
        const int sb = surv_list[b];
        if (sb >= 0) s_surv[atomicAdd(&s_cnt, 1)] = sb;
    }
    float best_v = -INFINITY; int best_i = -1;
    const int total_hot = (int)gridDim.x * hot;
    for (int h = tid >> 7; h < total_hot; h += 2) {
        const int blk = list0[h];
        if (blk >= 0 && blk < nb) {
            const int col = blk * 128 + (tid & 127);
            const float v = y[rbase + col];
            if (best_i < 0 || logit_better(v, col, best_v, best_i)) { best_v = v; best_i = col; }
        }
    }
    tf_exl3::lds_barrier();
    const int n_s = s_cnt;
    for (int s = tid >> 7; s < n_s; s += 2) {
        const int blk = s_surv[s];
        const int col = blk * 128 + (tid & 127);
        const float v = y[rbase + col];
        if (best_i < 0 || logit_better(v, col, best_v, best_i)) { best_v = v; best_i = col; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best_v, o, 32); const int oi = __shfl_xor(best_i, o, 32);
        if (oi >= 0 && (best_i < 0 || logit_better(ov, oi, best_v, best_i))) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[wave] = best_v; si[wave] = best_i; }
    tf_exl3::lds_barrier();
    if (tid == 0) {
        float tv = sv[0]; int ti = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
            if (si[w] >= 0 && (ti < 0 || logit_better(sv[w], si[w], tv, ti))) { tv = sv[w]; ti = si[w]; }
        out_tokens[row] = (ti >= 0) ? ((uint32_t)ti + vocab_start) : vocab_start;
        if (out_max != nullptr) out_max[row] = tv;
    }
}

} /* namespace q4_tp2_hs */

int q4_tp2_head_screen_step_devk(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    uint32_t *out_tokens, float *out_max, float *out_lse,
    uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, const uint32_t *d_top_k, uint32_t vocab_start,
    const Q4W10HeadTp2Peer *tp2, hipStream_t stream
) {
    (void)out_lse; (void)out_top_ids; (void)out_top_vals; (void)d_top_k;
    if (h == nullptr || !h->ready || top_k != 0u || rows == 0u || rows > 16u || rows > h->max_rows) return 0;
    const uint32_t K = h->K, N = h->N, nb = N >> 7u;
    const int kHot = 2;

    q4_tp2_hs::rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h->suh, (__half *)h->xh, K, rows);

    const __half *xh_c = (const __half *)h->xh;
    tf_exl3::HeadScreenArgs sa{};
    sa.xh = xh_c; sa.codes = (const tf_exl3::u32x4 *)h->codes4;
    sa.scales = (const __half *)h->scales4; sa.enorm = h->enorm4;
    sa.y = nullptr; sa.y_f32 = h->y_f32; sa.bmax = h->bmax; sa.bsum = nullptr;
    sa.bub = h->bub4; sa.xstats = h->xstats;
    sa.y_kind = 0; sa.M = (int)rows; sa.K = (int)K; sa.N = (int)N;
    if (rows == 1u)       q4_tp2_hs::screen4_m1_k<<<nb, 128u, 0, stream>>>(sa);
    else if (rows <= 4u)  q4_tp2_hs::screen4_m4_k<<<nb, 128u, 0, stream>>>(sa);
    else                  q4_tp2_hs::screen4_w12_k<<<nb, 128u, 0, stream>>>(sa);

    q4_tp2_hs::pick_k<<<rows, 256u, 0, stream>>>(h->bmax, h->list, (int)nb, kHot);
    q4_tp2_hs::dedup_k<<<1u, 256u, 0, stream>>>(h->list, h->uniq_list, (int)(rows * (uint32_t)kHot), (int)nb);

    tf_exl3::Exl3MmArgs ma{};
    ma.x[0] = xh_c; ma.suh[0] = nullptr; ma.T[0] = (const uint32_t *)h->trellis;
    ma.stride_k[0] = (long long)((N / 4u) * h->halves); ma.stride_nb[0] = (long long)(32u * h->halves);
    ma.svh[0] = (const __half *)h->svh; ma.y[0] = y_scratch;
    ma.N[0] = (int)N; ma.nb_prefix[0] = 0; ma.nb_prefix[1] = (int)nb;
    ma.x_kind = 1; ma.y_kind = 0; ma.M = (int)rows; ma.K = (int)K; ma.SK = 1; ma.count = 1;
    q4_tp2_hs::launch_mm16_list(h->halves, ma, h->uniq_list, rows * (uint32_t)kHot, stream);

    tf_exl3::HeadScreenMarkArgs mka{};
    mka.y = y_scratch; mka.list0 = h->list; mka.bub4 = h->bub4;
    mka.best_val = h->best_val; mka.need_s2 = h->need_s2;
    mka.k_req = nullptr; mka.flags = (rows >= 2u) ? h->flags : nullptr;
    mka.y_kind = 0; mka.M = (int)rows; mka.N = (int)N; mka.hot = kHot;
    q4_tp2_hs::mark_k<<<(rows >= 2u) ? 32u : 1u, 512u, 0, stream>>>(mka);

    if (tp2 != nullptr && tp2->peer_recv_f32 != nullptr) {
        q4_tp2_hs::tp2_tighten_k<<<1u, 512u, 0, stream>>>(
            h->best_val, h->local_best, h->bub4, h->need_s2,
            tp2->peer_recv_f32, tp2->local_recv_f32, tp2->peer_flag, tp2->local_flag,
            tp2->dev_epoch, tp2->slot_f32, (int)rows, (int)nb);
    }

    tf_exl3::HeadScreenRefineArgs ra{};
    ra.xh = xh_c; ra.codes2 = (const tf_exl3::u32x4 *)h->codes2;
    ra.scales2 = (const __half *)h->scales2; ra.enorm6 = h->enorm6; ra.enorm4 = h->enorm4;
    ra.xstats = h->xstats; ra.y_f32 = h->y_f32; ra.need_s2 = h->need_s2;
    ra.best_val = h->best_val; ra.y = y_scratch; ra.surv_list = h->surv_list;
    ra.y_kind = 0; ra.M = (int)rows; ra.K = (int)K; ra.N = (int)N;
    if (rows == 1u)       q4_tp2_hs::refine_m1_k<<<nb, 128u, 0, stream>>>(ra);
    else if (rows <= 4u)  q4_tp2_hs::refine_m4_k<<<nb, 128u, 0, stream>>>(ra);
    else if (rows <= 8u)  q4_tp2_hs::refine_m8_k<<<nb, 128u, 0, stream>>>(ra);
    else                  q4_tp2_hs::refine_m16_k<<<nb, 128u, 0, stream>>>(ra);

    q4_tp2_hs::launch_mm16_list(h->halves, ma, h->surv_list, nb, stream);
    q4_tp2_hs::argmax_max_k<<<rows, 256u, 0, stream>>>(
        y_scratch, h->list, h->surv_list, (int)N, (int)nb, kHot, vocab_start, out_tokens, out_max);
    return 1;
}

namespace q4_tp2_hs {

/* Direct 1x-pass EXL3 tile decode + FWHT-N for K-group g (128x less HBM read than 128x eye-GEMM). */
template <int K2>
__global__ void __launch_bounds__(256)
dequant_group_k(const uint32_t *__restrict__ trellis, float *__restrict__ d_w, uint32_t g, uint32_t N) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    const uint32_t nb = blockIdx.x, kt_local = blockIdx.y, kt = g * 8u + kt_local;
    const int t = (int)(threadIdx.x >> 5u), lane = (int)(threadIdx.x & 31u);
    const int m = lane & 15, h = lane >> 4;
    __shared__ uint32_t ws[8][64];
    __shared__ float sm[16][128];

    const long long stride_k = (long long)((N >> 2u) * (uint32_t)K2);
    const long long stride_nb = (long long)(32u * (uint32_t)K2);
    const uint32_t *tile = trellis + (long long)nb * stride_nb + (long long)kt * stride_k + (long long)t * TW;
    for (int i = lane; i < TW; i += 32) ws[t][i] = __builtin_nontemporal_load(tf_exl3::gl(tile + i));
    __builtin_amdgcn_wave_barrier();

    const tf::exl3::CompactWin<K2> win(lane);
    const tf::exl3::f16x8 b = tf::exl3::decode_tile_b<K2>(ws[t], win);
    tf::exl3::f16x8 xa_eye;
#pragma unroll
    for (int e = 0; e < 8; ++e) xa_eye[e] = ((8 * h + e) == m) ? (_Float16)1.0f : (_Float16)0.0f;
    tf::exl3::f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa_eye, b, acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) sm[8 * h + i][t * 16 + m] = acc[i];
    tf_exl3::lds_barrier();

    const uint32_t col = nb * 128u + (uint32_t)(4 * lane);
    for (int r = t; r < 16; r += 8) {
        float v[4] = { sm[r][4 * lane + 0], sm[r][4 * lane + 1], sm[r][4 * lane + 2], sm[r][4 * lane + 3] };
        tf_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= tf_exl3::kHadScale;
        *reinterpret_cast<float4 *>(d_w + (size_t)(kt_local * 16u + (uint32_t)r) * N + col) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
#else
    (void)trellis; (void)d_w; (void)g; (void)N; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128)
pack_4b2b_k(const tf_exl3::HeadScreenPackArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::screen_pack_body(a);
#else
    (void)a; __builtin_trap();
#endif
}

/* Fused svh scale + symmetric 2-bit Lloyd-Max pack (skips 127 MiB scale_w_svh pass). */
__global__ void __launch_bounds__(128)
scale_pack_2b_k(
    const float *__restrict__ w, const __half *__restrict__ svh,
    tf_exl3::u32x4 *__restrict__ codes, __half *__restrict__ scales, int g, int N
) {
    const int j = (int)(blockIdx.x * 128u + threadIdx.x);
    if (j >= N) return;
    const float sv = __half2float(svh[j]);
    float ss = 0.f;
    for (int i = 0; i < 128; ++i) { const float v = w[(long long)i * N + j] * sv; ss += v * v; }
    float s = 0.9957f * sqrtf(ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s > 0.f; ++it) {
        const float inv = 1.0f / s;
        float num = 0.f, den = 0.f;
        for (int i = 0; i < 128; ++i) {
            const float v = w[(long long)i * N + j] * sv;
            const float l = fminf(fmaxf(rintf(v * inv + 1.5f), 0.f), 3.f) - 1.5f;
            num += v * l; den += l * l;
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
            const float v = w[(long long)(h * 64 + i) * N + j] * sv;
            const uint32_t c = static_cast<uint32_t>(fminf(fmaxf(rintf(v * inv + 1.5f), 0.f), 3.f));
            const int r = i & 15;
            word[i >> 4] |= c << (2 * (r >> 1) + 16 * (r & 1));
        }
        codes[(long long)(2 * g + h) * N + j] = tf_exl3::u32x4{word[0], word[1], word[2], word[3]};
    }
}

} /* namespace q4_tp2_hs */

extern "C" int q4_tp2_head_screen_build(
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

    const size_t c4_b = (size_t)(K >> 5u) * N * 16u, s4_b = (size_t)(K >> 7u) * N * 2u;
    const size_t c2_b = (size_t)N * (K >> 5u) * 16u, s2_b = (size_t)N * (K >> 7u) * 2u;
    const size_t en_b = (size_t)N * sizeof(float);
    const size_t c2b_b = (size_t)(K >> 6u) * N * 16u, s2b_b = (size_t)(K >> 7u) * N * 2u;
    const size_t xh_b = (size_t)max_rows * K * 2u, yf_b = (size_t)32u * N * sizeof(float);
    const size_t bmax_b = (size_t)32u * nb * sizeof(float), bub4_b = (size_t)32u * nb * 4u * sizeof(float);
    const size_t xst_b = (size_t)(32u + 32u * (K >> 5u)) * sizeof(float);
    const size_t list_b = (size_t)32u * 64u * sizeof(int), best_b = (size_t)32u * sizeof(float);
    const size_t kreq_b = (size_t)32u * sizeof(int), ns2_b = (size_t)nb;
    const size_t surv_b = (size_t)nb * sizeof(int), flg_b = 2u * sizeof(unsigned);

    float *d_w = nullptr, *d_wsq = nullptr;
    auto am = [](auto **p, size_t b) { return hipMalloc((void **)p, b) == hipSuccess; };
    if (!am(&out->codes4, c4_b) || !am(&out->scales4, s4_b) || !am(&out->codes2, c2_b) || !am(&out->scales2, s2_b)
        || !am(&out->enorm4, en_b) || !am(&out->enorm6, en_b) || !am(&out->codes2b, c2b_b) || !am(&out->scales2b, s2b_b)
        || !am(&out->xh, xh_b) || !am(&out->y_f32, yf_b) || !am(&out->bmax, bmax_b) || !am(&out->bsum, bmax_b)
        || !am(&out->bub4, bub4_b) || !am(&out->xstats, xst_b) || !am(&out->list, list_b) || !am(&out->uniq_list, list_b)
        || !am(&out->best_val, best_b) || !am(&out->local_best, best_b) || !am(&out->k_req, kreq_b)
        || !am(&out->need_s2, ns2_b) || !am(&out->surv_list, surv_b) || !am(&out->flags, flg_b)
        || !am(&d_w, (size_t)128u * N * sizeof(float)) || !am(&d_wsq, (size_t)3u * N * sizeof(float))) {
        if (d_w) (void)hipFree(d_w);
        if (d_wsq) (void)hipFree(d_wsq);
        q4_w10_head_screen_free(out);
        return 0;
    }

    (void)hipMemsetAsync(out->flags, 0, flg_b, stream);
    const uint32_t G = K >> 7u;
    for (uint32_t g = 0u; g < G; ++g) {
        if (halves == 8u)       q4_tp2_hs::dequant_group_k<8><<<dim3(nb, 8u), 256u, 0, stream>>>((const uint32_t *)trellis, d_w, g, N);
        else if (halves == 10u) q4_tp2_hs::dequant_group_k<10><<<dim3(nb, 8u), 256u, 0, stream>>>((const uint32_t *)trellis, d_w, g, N);
        else if (halves == 12u) q4_tp2_hs::dequant_group_k<12><<<dim3(nb, 8u), 256u, 0, stream>>>((const uint32_t *)trellis, d_w, g, N);
        else                    q4_tp2_hs::dequant_group_k<16><<<dim3(nb, 8u), 256u, 0, stream>>>((const uint32_t *)trellis, d_w, g, N);
        tf_exl3::HeadScreenPackArgs pa{};
        pa.w = d_w; pa.svh = (const __half *)svh;
        pa.codes4 = (tf_exl3::u32x4 *)out->codes4; pa.scales4 = (__half *)out->scales4;
        pa.codes2 = (tf_exl3::u32x4 *)out->codes2; pa.scales2 = (__half *)out->scales2;
        pa.enorm4 = out->enorm4; pa.enorm6 = out->enorm6; pa.wsq = d_wsq;
        pa.g = (int)g; pa.n_groups = (int)G; pa.N = (int)N;
        q4_tp2_hs::pack_4b2b_k<<<nb, 128u, 0, stream>>>(pa);
        q4_tp2_hs::scale_pack_2b_k<<<nb, 128u, 0, stream>>>(
            d_w, (const __half *)svh, (tf_exl3::u32x4 *)out->codes2b, (__half *)out->scales2b, (int)g, (int)N);
    }

    const hipError_t e = hipStreamSynchronize(stream);
    (void)hipFree(d_w); (void)hipFree(d_wsq);
    if (e != hipSuccess) { q4_w10_head_screen_free(out); return 0; }
    out->trellis = trellis; out->suh = suh; out->svh = svh;
    out->halves = halves; out->K = K; out->N = N; out->max_rows = max_rows; out->ready = 1u;
    if (vram_bytes != nullptr) {
        *vram_bytes += c4_b + s4_b + c2_b + s2_b + 2u * en_b + c2b_b + s2b_b
                     + xh_b + yf_b + 2u * bmax_b + bub4_b + xst_b + 2u * list_b + best_b + ns2_b + surv_b + flg_b;
    }
    return 1;
}
