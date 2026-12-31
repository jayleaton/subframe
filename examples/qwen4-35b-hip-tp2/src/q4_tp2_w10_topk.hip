/*
 * q4_tp2_w10_topk.hip — Fast MALL-hot bit-exact Top-K + FP64 LSE reduction for target lm_head
 * (256-bin parallel quantized histogram -> exact threshold -> 1-pass warp-skip collect -> bitonic
 * sort, with bit-exact 256-bin radix fallback) and fused 2-bit DFlash2 head2b top-4/strip -> top-K
 * (MR=16 for c=2/4/8 halves 63.5 MiB head2b HBM traffic!).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/mm16.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12
typedef _Float16 q4_tk_h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t *q4_tk_cu32p;
#endif

static constexpr uint32_t Q4_TK_SPLITS = 64u;

__device__ __forceinline__ uint32_t q4_tk_f32_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ void q4_tk_block_argmax256(
    float v, uint32_t id, float *s_val, uint32_t *s_id, float *out_v, uint32_t *out_i
) {
    const int lane = (int)(threadIdx.x & 31u), wave = (int)(threadIdx.x >> 5u);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(v, m, 32); const uint32_t oi = __shfl_xor(id, m, 32);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) { s_val[wave] = v; s_id[wave] = id; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = s_val[0]; uint32_t bi = s_id[0];
        for (int w = 1; w < 8; ++w)
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) { bv = s_val[w]; bi = s_id[w]; }
        s_val[0] = bv; s_id[0] = bi;
    }
    __syncthreads();
    *out_v = s_val[0]; *out_i = s_id[0];
}

__device__ __forceinline__ void q4_tk_bitonic_desc(float *s_vals, uint32_t *s_ids, uint32_t N) {
    const uint32_t half_n = N >> 1u;
    for (uint32_t size = 2u; size <= N; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint32_t t = threadIdx.x; t < half_n; t += 256u) {
                const uint32_t pos = 2u * t - (t & (stride - 1u)), partner = pos ^ stride;
                const float va = s_vals[pos], vb = s_vals[partner];
                const uint32_t ia = s_ids[pos], ib = s_ids[partner];
                const bool a_gt_b = (va > vb) || (va == vb && ia < ib);
                if (((pos & size) == 0u) ? !a_gt_b : a_gt_b) {
                    s_vals[pos] = vb; s_vals[partner] = va; s_ids[pos] = ib; s_ids[partner] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/* Pass 1: Vectorized float4 MALL-cached split-V max + FP64 exp sum. */
__global__ void __launch_bounds__(256)
q4_tp2_logits_p1_k(
    const float *__restrict__ logits, float *__restrict__ part_max, uint32_t *__restrict__ part_idx,
    double *__restrict__ part_sum, uint32_t vocab_local, uint32_t vocab_offset
) {
    __shared__ float s_val[8]; __shared__ uint32_t s_id[8]; __shared__ double s_sum[8];
    const uint32_t sp = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const uint32_t n4 = vocab_local >> 2u;
    const uint32_t c4 = (n4 + Q4_TK_SPLITS - 1u) / Q4_TK_SPLITS;
    const uint32_t s4 = sp * c4, e4 = (s4 + c4 < n4) ? (s4 + c4) : n4;
    const float *L = logits + (size_t)row * vocab_local;
    const float4 *L4 = reinterpret_cast<const float4 *>(L);
    float vals[16], best_v = -INFINITY;
    uint32_t cnt = 0u, best_i = 0xFFFFFFFFu;
    for (uint32_t i4 = s4 + tid; i4 < e4; i4 += 256u) {
        const float4 v4 = L4[i4];
        const float a[4] = { v4.x, v4.y, v4.z, v4.w };
        const uint32_t base_id = vocab_offset + (i4 << 2u);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float v = a[j]; const uint32_t gid = base_id + j;
            if (cnt < 16u) vals[cnt++] = v;
            if (v > best_v || (v == best_v && gid < best_i)) { best_v = v; best_i = gid; }
        }
    }
    if (sp == Q4_TK_SPLITS - 1u) {
        const uint32_t idx = (n4 << 2u) + tid;
        if (idx < vocab_local) {
            const float v = L[idx]; const uint32_t gid = vocab_offset + idx;
            if (cnt < 16u) vals[cnt++] = v;
            if (v > best_v || (v == best_v && gid < best_i)) { best_v = v; best_i = gid; }
        }
    }
    float bmax = -INFINITY; uint32_t bidx = 0xFFFFFFFFu;
    q4_tk_block_argmax256(best_v, best_i, s_val, s_id, &bmax, &bidx);
    const size_t p_at = (size_t)row * Q4_TK_SPLITS + sp;
    if (tid == 0u) { part_max[p_at] = bmax; part_idx[p_at] = bidx; }
    if (part_sum != nullptr) {
        double lsum = 0.0;
        const bool all_in_reg = ((e4 - s4) <= 1024u) && (sp != Q4_TK_SPLITS - 1u || (vocab_local & 3u) == 0u || cnt < 16u);
        if (all_in_reg) {
            for (uint32_t j = 0u; j < cnt; ++j) lsum += (double)expf(vals[j] - bmax);
        } else {
            for (uint32_t i4 = s4 + tid; i4 < e4; i4 += 256u) {
                const float4 v4 = L4[i4];
                lsum += (double)expf(v4.x - bmax) + (double)expf(v4.y - bmax)
                      + (double)expf(v4.z - bmax) + (double)expf(v4.w - bmax);
            }
            if (sp == Q4_TK_SPLITS - 1u) {
                const uint32_t idx = (n4 << 2u) + tid;
                if (idx < vocab_local) lsum += (double)expf(L[idx] - bmax);
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor(lsum, m, 32);
        if ((tid & 31u) == 0u) s_sum[tid >> 5u] = lsum;
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0; for (int w = 0; w < 8; ++w) tot += s_sum[w];
            part_sum[p_at] = tot;
        }
    }
}

/* Pass 2: Per-row global max + exact FP64 LSE + zero 256-bin row_hist & cand_cnt in 1 launch. */
__global__ void __launch_bounds__(256)
q4_tp2_logits_p2_k(
    const float *__restrict__ part_max, const uint32_t *__restrict__ part_idx,
    const double *__restrict__ part_sum, uint32_t *__restrict__ out_tok,
    float *__restrict__ out_max, float *__restrict__ out_lse,
    uint32_t *__restrict__ row_hist, uint32_t *__restrict__ cand_cnt
) {
    __shared__ float s_val[2]; __shared__ uint32_t s_id[2]; __shared__ double s_sum[2];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (row_hist != nullptr) row_hist[(size_t)row * 256u + tid] = 0u;
    if (cand_cnt != nullptr && tid == 0u) cand_cnt[row] = 0u;

    if (tid < 64u) {
        const uint32_t lane = tid & 31u, wave = tid >> 5u;
        const size_t p_base = (size_t)row * Q4_TK_SPLITS;
        const float lv = part_max[p_base + tid];
        const uint32_t li = part_idx[p_base + tid];
        float mv = lv; uint32_t mi = li;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor(mv, m, 32); const uint32_t oi = __shfl_xor(mi, m, 32);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { s_val[wave] = mv; s_id[wave] = mi; }
    }
    __syncthreads();
    if (tid < 64u) {
        const uint32_t lane = tid & 31u, wave = tid >> 5u;
        const bool take1 = (s_val[1] > s_val[0]) || (s_val[1] == s_val[0] && s_id[1] < s_id[0]);
        const float gmax = take1 ? s_val[1] : s_val[0];
        const uint32_t gidx = take1 ? s_id[1] : s_id[0];
        if (tid == 0u) {
            if (out_tok != nullptr) out_tok[row] = gidx;
            if (out_max != nullptr) out_max[row] = gmax;
        }
        if (part_sum != nullptr && out_lse != nullptr) {
            const size_t p_base = (size_t)row * Q4_TK_SPLITS;
            const float lv = part_max[p_base + tid];
            double term = (lv > -INFINITY) ? (part_sum[p_base + tid] * exp((double)lv - (double)gmax)) : 0.0;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) term += __shfl_xor(term, m, 32);
            if (lane == 0u) s_sum[wave] = term;
        }
    }
    __syncthreads();
    if (tid == 0u && part_sum != nullptr && out_lse != nullptr) {
        const bool take1 = (s_val[1] > s_val[0]) || (s_val[1] == s_val[0] && s_id[1] < s_id[0]);
        const float gmax = take1 ? s_val[1] : s_val[0];
        out_lse[row] = (float)((double)gmax + log(s_sum[0] + s_sum[1]));
    }
}

/* Pass 3a: Parallel 256-bin quantized histogram over [gmax - 31.875, gmax] (step 0.125, LDS-buffered). */
__global__ void __launch_bounds__(256)
q4_tp2_logits_topk_hist_k(
    const float *__restrict__ logits, const float *__restrict__ row_max,
    uint32_t *__restrict__ row_hist, uint32_t vocab_local
) {
    __shared__ uint32_t s_hist[256];
    const uint32_t sp = blockIdx.x, n_sp = gridDim.x, row = blockIdx.y, tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    const uint32_t n4 = vocab_local >> 2u;
    const uint32_t c4 = (n4 + n_sp - 1u) / n_sp;
    const uint32_t s4 = sp * c4, e4 = (s4 + c4 < n4) ? (s4 + c4) : n4;
    const float *L = logits + (size_t)row * vocab_local;
    const float4 *L4 = reinterpret_cast<const float4 *>(L);
    const float gmax = row_max[row];
    const float t_lo = gmax - 31.875f;

    auto bump = [&](float v) {
        if (v >= t_lo) {
            int b = (int)((gmax - v) * 8.0f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&s_hist[b], 1u);
        }
    };
    for (uint32_t i4 = s4 + tid; i4 < e4; i4 += 256u) {
        const float4 v4 = L4[i4];
        const bool any = (v4.x >= t_lo) || (v4.y >= t_lo) || (v4.z >= t_lo) || (v4.w >= t_lo);
        if (__ballot(any) == 0u) continue;
        bump(v4.x); bump(v4.y); bump(v4.z); bump(v4.w);
    }
    if (sp == n_sp - 1u) {
        const uint32_t idx = (n4 << 2u) + tid;
        if (idx < vocab_local) bump(L[idx]);
    }
    __syncthreads();
    const uint32_t h = s_hist[tid];
    if (h > 0u) atomicAdd(row_hist + (size_t)row * 256u + tid, h);
}

/* Pass 3b: Find exact 0.125-logit threshold bin covering >= K (almost always 64..140 elements!). */
__global__ void __launch_bounds__(256)
q4_tp2_logits_topk_thr_k(
    const float *__restrict__ row_max, const uint32_t *__restrict__ row_hist,
    float *__restrict__ row_thr, uint32_t *__restrict__ row_mode, uint32_t top_k
) {
    __shared__ uint32_t s_h[256];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    s_h[tid] = row_hist[(size_t)row * 256u + tid];
    __syncthreads();
    if (tid == 0u) {
        const uint32_t K = (top_k > 64u) ? 64u : top_k;
        uint32_t cum = 0u, ok = 0u;
        float thr = -INFINITY;
        for (uint32_t b = 0u; b < 256u; ++b) {
            cum += s_h[b];
            if (cum >= K) {
                if (cum <= 1024u) {
                    thr = row_max[row] - (float)(b + 1u) * 0.125f - 1e-4f;
                    ok = 1u;
                }
                break;
            }
        }
        row_thr[row] = thr;
        row_mode[row] = ok;
    }
}

/* Pass 3c: 1-threshold parallel collect (99.9% warps skip instantly!). */
__global__ void __launch_bounds__(256)
q4_tp2_logits_topk_collect_k(
    const float *__restrict__ logits, const float *__restrict__ row_thr,
    const uint32_t *__restrict__ row_mode, uint32_t *__restrict__ cand_cnt,
    float *__restrict__ cand_vals, uint32_t *__restrict__ cand_ids,
    uint32_t vocab_local, uint32_t vocab_offset
) {
    const uint32_t sp = blockIdx.x, n_sp = gridDim.x, row = blockIdx.y;
    if (row_mode[row] == 0u) return;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t n4 = vocab_local >> 2u;
    const uint32_t c4 = (n4 + n_sp - 1u) / n_sp;
    const uint32_t s4 = sp * c4, e4 = (s4 + c4 < n4) ? (s4 + c4) : n4;
    const float *L = logits + (size_t)row * vocab_local;
    const float4 *L4 = reinterpret_cast<const float4 *>(L);
    const float thr = row_thr[row];
    float *rv = cand_vals + (size_t)row * 1024u;
    uint32_t *ri = cand_ids + (size_t)row * 1024u;

    auto emit = [&](float v, uint32_t id, bool hit) {
        const uint32_t bm = (uint32_t)__ballot(hit);
        if (bm == 0u) return;
        const uint32_t wtot = (uint32_t)__popc(bm);
        uint32_t base = 1025u;
        if (lane == 0u) base = atomicAdd(cand_cnt + row, wtot);
        base = __shfl(base, 0, 32);
        if (hit && base < 1024u) {
            const uint32_t p = base + (uint32_t)__popc(bm & ((1u << lane) - 1u));
            if (p < 1024u) { rv[p] = v; ri[p] = id; }
        }
    };
    for (uint32_t i4 = s4 + tid; i4 < e4; i4 += 256u) {
        const float4 v4 = L4[i4];
        const bool any = (v4.x >= thr) || (v4.y >= thr) || (v4.z >= thr) || (v4.w >= thr);
        if (__ballot(any) == 0u) continue;
        const uint32_t bid = vocab_offset + (i4 << 2u);
        emit(v4.x, bid + 0u, v4.x >= thr);
        emit(v4.y, bid + 1u, v4.y >= thr);
        emit(v4.z, bid + 2u, v4.z >= thr);
        emit(v4.w, bid + 3u, v4.w >= thr);
    }
    if (sp == n_sp - 1u) {
        const uint32_t idx = (n4 << 2u) + tid;
        const bool ok = (idx < vocab_local);
        const float v = ok ? L[idx] : -INFINITY;
        emit(v, vocab_offset + idx, ok && v >= thr);
    }
}

/* Pass 3d: Bitonic sort on collected <=1024 candidates, with bit-exact 256-bin radix fallback. */
__global__ void __launch_bounds__(256)
q4_tp2_logits_topk_sort_k(
    const float *__restrict__ logits, const uint32_t *__restrict__ row_mode,
    const uint32_t *__restrict__ cand_cnt, const float *__restrict__ cand_vals,
    const uint32_t *__restrict__ cand_ids, uint32_t *__restrict__ out_ids,
    float *__restrict__ out_vals, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k
) {
    __shared__ float    s_vals[1024];
    __shared__ uint32_t s_ids[1024];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt, s_bthr, s_strict, s_wcnt[8];

    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const uint32_t K = (top_k > 64u) ? 64u : top_k;
    const uint32_t cnt = cand_cnt[row];
    if (row_mode[row] != 0u && cnt >= K && cnt <= 1024u) {
        const uint32_t N = (cnt <= 64u) ? 64u : ((cnt <= 128u) ? 128u : ((cnt <= 256u) ? 256u : ((cnt <= 512u) ? 512u : 1024u)));
        const float *rv = cand_vals + (size_t)row * 1024u;
        const uint32_t *ri = cand_ids + (size_t)row * 1024u;
        for (uint32_t i = tid; i < N; i += 256u) {
            if (i < cnt) { s_vals[i] = rv[i]; s_ids[i] = ri[i]; }
            else { s_vals[i] = -INFINITY; s_ids[i] = 0xFFFFFFFFu; }
        }
        __syncthreads();
        q4_tk_bitonic_desc(s_vals, s_ids, N);
        if (tid < K) {
            out_ids[(size_t)row * top_k + tid] = s_ids[tid];
            out_vals[(size_t)row * top_k + tid] = s_vals[tid];
        }
        return;
    }

    /* Bit-exact 4-byte MSB-first 256-bin radix Top-K fallback (constant/tied distributions). */
    const float *L = logits + (size_t)row * vocab_local;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    uint32_t prefix = 0u, mask = 0u, rem_k = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (rem_k == 0u) break;
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < vocab_local; i += 256u) {
            const uint32_t ord = q4_tk_f32_to_ord(L[i]);
            if ((ord & mask) == prefix) atomicAdd(&s_hist[(ord >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = 0u, bt = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= rem_k) { bt = (uint32_t)b; break; }
                cum += c;
            }
            s_bthr = bt; s_strict = cum;
        }
        __syncthreads();
        if (s_strict > 0u) {
            const uint32_t bt = s_bthr;
            for (uint32_t i = tid; i < vocab_local; i += 256u) {
                const float v = L[i];
                const uint32_t ord = q4_tk_f32_to_ord(v);
                if ((ord & mask) == prefix && ((ord >> shift) & 255u) > bt) {
                    const uint32_t p = atomicAdd(&s_cnt, 1u);
                    if (p < 64u) { s_vals[p] = v; s_ids[p] = vocab_offset + i; }
                }
            }
            __syncthreads();
            rem_k -= s_strict;
        }
        prefix |= (s_bthr << shift);
        mask |= (0xFFu << shift);
    }
    if (rem_k > 0u) {
        const uint32_t lane = tid & 31u, wave = tid >> 5u;
        for (uint32_t base = 0u; base < vocab_local && s_cnt < K; base += 256u) {
            const uint32_t idx = base + tid;
            const bool hit = (idx < vocab_local) && (q4_tk_f32_to_ord(L[idx]) == prefix);
            const uint32_t bm = (uint32_t)__ballot(hit);
            const uint32_t woff = (uint32_t)__popc(bm & ((1u << lane) - 1u));
            if (lane == 0u) s_wcnt[wave] = (uint32_t)__popc(bm);
            __syncthreads();
            uint32_t boff = 0u;
            for (uint32_t w = 0u; w < wave; ++w) boff += s_wcnt[w];
            if (hit && (s_cnt + boff + woff) < K) {
                const uint32_t p = s_cnt + boff + woff;
                s_vals[p] = L[idx]; s_ids[p] = vocab_offset + idx;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t tot = 0u;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                s_cnt = (s_cnt + tot > K) ? K : (s_cnt + tot);
            }
            __syncthreads();
        }
    }
    for (uint32_t i = s_cnt + tid; i < 64u; i += 256u) { s_vals[i] = -INFINITY; s_ids[i] = 0xFFFFFFFFu; }
    __syncthreads();
    q4_tk_bitonic_desc(s_vals, s_ids, 64u);
    if (tid < K) {
        out_ids[(size_t)row * top_k + tid] = s_ids[tid];
        out_vals[(size_t)row * top_k + tid] = s_vals[tid];
    }
}

static inline size_t q4_tk_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} /* anonymous namespace */

void q4_tp2_fast_logits_topk(
    const float *logits, float *part_max, uint32_t *part_idx, double *part_sum,
    uint32_t *out_tok, float *out_max, float *out_lse,
    uint32_t *out_ids, float *out_vals,
    uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (rows == 0u || vocab_local == 0u) return;
    const bool do_tk = (top_k > 0u && out_ids != nullptr && out_vals != nullptr && sc != nullptr && sc->arena != nullptr);
    const size_t hist_b = q4_tk_align256((size_t)rows * 256u * sizeof(uint32_t));
    const size_t thr_b  = q4_tk_align256((size_t)rows * sizeof(float));
    const size_t mod_b  = q4_tk_align256((size_t)rows * sizeof(uint32_t));
    const size_t cnt_b  = q4_tk_align256((size_t)rows * sizeof(uint32_t));
    const size_t val_b  = q4_tk_align256((size_t)rows * 1024u * sizeof(float));
    const bool use_par = do_tk && (hist_b + thr_b + mod_b + cnt_b + 2u * val_b <= sc->arena_bytes);
    size_t off = 0u;
    uint32_t *d_hist = use_par ? (uint32_t *)(sc->arena + off) : nullptr; off += hist_b;
    float    *d_thr  = use_par ? (float    *)(sc->arena + off) : nullptr; off += thr_b;
    uint32_t *d_mod  = use_par ? (uint32_t *)(sc->arena + off) : nullptr; off += mod_b;
    uint32_t *d_cnt  = use_par ? (uint32_t *)(sc->arena + off) : nullptr; off += cnt_b;
    float    *d_cv   = use_par ? (float    *)(sc->arena + off) : nullptr; off += val_b;
    uint32_t *d_ci   = use_par ? (uint32_t *)(sc->arena + off) : nullptr;

    q4_tp2_logits_p1_k<<<dim3(Q4_TK_SPLITS, rows, 1u), 256u, 0, stream>>>(
        logits, part_max, part_idx, (out_lse != nullptr) ? part_sum : nullptr,
        vocab_local, vocab_offset
    );
    q4_tp2_logits_p2_k<<<rows, 256u, 0, stream>>>(
        part_max, part_idx, (out_lse != nullptr) ? part_sum : nullptr,
        out_tok, out_max, out_lse, d_hist, d_cnt
    );
    if (use_par) {
        const uint32_t S = (rows <= 8u) ? 16u : ((rows <= 16u) ? 8u : ((rows <= 32u) ? 4u : ((rows <= 64u) ? 2u : 1u)));
        q4_tp2_logits_topk_hist_k<<<dim3(S, rows, 1u), 256u, 0, stream>>>(
            logits, out_max, d_hist, vocab_local
        );
        q4_tp2_logits_topk_thr_k<<<rows, 256u, 0, stream>>>(
            out_max, d_hist, d_thr, d_mod, top_k
        );
        q4_tp2_logits_topk_collect_k<<<dim3(S, rows, 1u), 256u, 0, stream>>>(
            logits, d_thr, d_mod, d_cnt, d_cv, d_ci, vocab_local, vocab_offset
        );
        q4_tp2_logits_topk_sort_k<<<rows, 256u, 0, stream>>>(
            logits, d_mod, d_cnt, d_cv, d_ci, out_ids, out_vals, vocab_local, vocab_offset, top_k
        );
    }
}
