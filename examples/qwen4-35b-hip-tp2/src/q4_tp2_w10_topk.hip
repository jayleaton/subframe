/*
 * q4_tp2_w10_topk.hip — Single-pass 2-launch MALL-hot bit-exact Top-K + FP64 LSE reduction
 * for target lm_head (16x512 register-resident p1_topk -> 1x256 p2_topk merge, with bit-exact
 * 256-bin radix fallback) and legacy 6-launch fallback for vocab_local > 131072.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/mm16.hpp"

namespace {

static constexpr uint32_t Q4_TK_SPLITS = 64u;
static constexpr uint32_t Q4_TK_FSPLITS = 16u;
using q4_tk_f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t q4_tk_f32_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

template <uint32_t THREADS>
__device__ __forceinline__ void q4_tk_block_argmax(
    float v, uint32_t id, float *s_val, uint32_t *s_id, float *out_v, uint32_t *out_i
) {
    constexpr int kWaves = (int)(THREADS / 32u);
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
        for (int w = 1; w < kWaves; ++w)
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) { bv = s_val[w]; bi = s_id[w]; }
        s_val[0] = bv; s_id[0] = bi;
    }
    __syncthreads();
    *out_v = s_val[0]; *out_i = s_id[0];
}

template <uint32_t THREADS>
__device__ __forceinline__ void q4_tk_bitonic_desc(float *s_vals, uint32_t *s_ids, uint32_t N) {
    const uint32_t half_n = N >> 1u;
    for (uint32_t size = 2u; size <= N; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint32_t t = threadIdx.x; t < half_n; t += THREADS) {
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

/* Shared bit-exact 4-byte MSB-first 256-bin radix Top-K fallback (256T, constant/tied rows). */
__device__ __forceinline__ void q4_tk_radix_fallback_256(
    const float *__restrict__ L, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    uint32_t *__restrict__ out_ids, float *__restrict__ out_vals, uint32_t row,
    float *s_vals, uint32_t *s_ids, uint32_t *s_hist,
    uint32_t &s_cnt, uint32_t &s_bthr, uint32_t &s_strict, uint32_t *s_wcnt
) {
    const uint32_t tid = threadIdx.x, K = (top_k > 64u) ? 64u : top_k;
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
    q4_tk_bitonic_desc<256>(s_vals, s_ids, 64u);
    if (tid < K) {
        out_ids[(size_t)row * top_k + tid] = s_ids[tid];
        out_vals[(size_t)row * top_k + tid] = s_vals[tid];
    }
}

/* Fused 1-pass split-16 max + FP64 exp sum + in-register split top-K (1x DRAM read of logits!). */
__global__ void __launch_bounds__(512)
q4_tp2_logits_p1_topk_k(
    const float *__restrict__ logits, float *__restrict__ part_max, uint32_t *__restrict__ part_idx,
    double *__restrict__ part_sum, float *__restrict__ part_top_v, uint32_t *__restrict__ part_top_i,
    uint32_t *__restrict__ part_ok, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    const uint32_t *__restrict__ d_top_k, uint32_t part_stride
) {
    __shared__ float s_val[16]; __shared__ uint32_t s_id[16]; __shared__ double s_sum[16];
    __shared__ uint32_t s_hist[256]; __shared__ float s_cv[256]; __shared__ uint32_t s_ci[256];
    __shared__ uint32_t s_cnt, s_ok; __shared__ float s_thr;

    const uint32_t sp = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const uint32_t eff_k = (d_top_k != nullptr) ? *d_top_k : top_k;
    const uint32_t K = (eff_k > 64u) ? 64u : eff_k;
    const uint32_t n4 = vocab_local >> 2u;
    const uint32_t c4 = (n4 + Q4_TK_FSPLITS - 1u) / Q4_TK_FSPLITS;
    const uint32_t s4 = sp * c4, e4 = (s4 + c4 < n4) ? (s4 + c4) : n4;
    const float4 *L4 = reinterpret_cast<const float4 *>(logits + (size_t)row * vocab_local);

    float vals[16], best_v = -INFINITY;
    uint32_t cnt = 0u, best_i = 0xFFFFFFFFu;
    for (uint32_t i4 = s4 + tid; i4 < e4; i4 += 512u) {
        const q4_tk_f32x4 v4 = *reinterpret_cast<const q4_tk_f32x4 *>(L4 + i4);
        const uint32_t base_id = vocab_offset + (i4 << 2u);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float v = v4[j]; const uint32_t gid = base_id + j;
            vals[cnt++] = v;
            if (v > best_v || (v == best_v && gid < best_i)) { best_v = v; best_i = gid; }
        }
    }
    float bmax = -INFINITY; uint32_t bidx = 0xFFFFFFFFu;
    q4_tk_block_argmax<512>(best_v, best_i, s_val, s_id, &bmax, &bidx);
    const size_t p_at = (size_t)row * Q4_TK_FSPLITS + sp;
    if (tid == 0u) { part_max[p_at] = bmax; part_idx[p_at] = bidx; }
    if (K == 0u) return;

    if (part_sum != nullptr) {
        float lsum_f = 0.0f;
        for (uint32_t j = 0u; j < cnt; ++j) lsum_f += expf(vals[j] - bmax);
        double lsum = (double)lsum_f;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor(lsum, m, 32);
        if ((tid & 31u) == 0u) s_sum[tid >> 5u] = lsum;
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            for (int w = 0; w < 16; ++w) tot += s_sum[w];
            part_sum[p_at] = tot;
        }
    }

    if (tid < 256u) s_hist[tid] = 0u;
    if (tid == 0u) { s_cnt = 0u; s_ok = 0u; }
    __syncthreads();
    const float t_lo = bmax - 31.875f;
    for (uint32_t j = 0u; j < cnt; ++j) {
        const float v = vals[j];
        if (v >= t_lo) {
            int b = (int)((bmax - v) * 8.0f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t cum = 0u, ok = 0u; float thr = INFINITY;
        for (uint32_t b = 0u; b < 256u; ++b) {
            cum += s_hist[b];
            if (cum >= K) {
                if (cum <= 256u) { thr = bmax - (float)(b + 1u) * 0.125f - 1e-4f; ok = 1u; }
                break;
            }
        }
        s_thr = thr; s_ok = ok;
    }
    __syncthreads();
    if (s_ok == 0u) {
        if (tid == 0u) part_ok[p_at] = 0u;
        return;
    }
    const float thr = s_thr;
    for (uint32_t j = 0u; j < cnt; ++j) {
        if (vals[j] >= thr) {
            const uint32_t i4 = s4 + tid + (j >> 2u) * 512u;
            const uint32_t gid = vocab_offset + (i4 << 2u) + (j & 3u);
            const uint32_t p = atomicAdd(&s_cnt, 1u);
            if (p < 256u) { s_cv[p] = vals[j]; s_ci[p] = gid; }
        }
    }
    __syncthreads();
    const uint32_t scnt = s_cnt;
    if (scnt < K || scnt > 256u) {
        if (tid == 0u) part_ok[p_at] = 0u;
        return;
    }
    const uint32_t N = (scnt <= 64u) ? 64u : ((scnt <= 128u) ? 128u : 256u);
    if (tid >= scnt && tid < N) { s_cv[tid] = -INFINITY; s_ci[tid] = 0xFFFFFFFFu; }
    __syncthreads();
    q4_tk_bitonic_desc<512>(s_cv, s_ci, N);
    if (tid < K) {
        part_top_v[p_at * part_stride + tid] = s_cv[tid];
        part_top_i[p_at * part_stride + tid] = s_ci[tid];
    }
    if (tid == 0u) part_ok[p_at] = 1u;
}

/* Fused pass 2: reduce 16 splits -> exact argmax, FP64 LSE, and bit-exact Top-K merge! */
__global__ void __launch_bounds__(256)
q4_tp2_logits_p2_topk_k(
    const float *__restrict__ logits, const float *__restrict__ part_max, const uint32_t *__restrict__ part_idx,
    const double *__restrict__ part_sum, const float *__restrict__ part_top_v, const uint32_t *__restrict__ part_top_i,
    const uint32_t *__restrict__ part_ok, uint32_t *__restrict__ out_tok, float *__restrict__ out_max,
    float *__restrict__ out_lse, uint32_t *__restrict__ out_ids, float *__restrict__ out_vals,
    uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    const uint32_t *__restrict__ d_top_k, uint32_t part_stride
) {
    __shared__ float s_vals[1024]; __shared__ uint32_t s_ids[1024];
    __shared__ uint32_t s_hist[256]; __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_cnt, s_bthr, s_strict, s_all_ok;

    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const uint32_t eff_k = (d_top_k != nullptr) ? *d_top_k : top_k;
    const uint32_t K = (eff_k > 64u) ? 64u : eff_k;
    const size_t p_base = (size_t)row * Q4_TK_FSPLITS;
    if (tid < 32u) {
        const bool in_sp = (tid < Q4_TK_FSPLITS);
        const float lv = in_sp ? part_max[p_base + tid] : -INFINITY;
        const uint32_t li = in_sp ? part_idx[p_base + tid] : 0xFFFFFFFFu;
        float mv = lv; uint32_t mi = li;
#pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            const float ov = __shfl_xor(mv, m, 32); const uint32_t oi = __shfl_xor(mi, m, 32);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (tid == 0u) {
            if (out_tok != nullptr) out_tok[row] = mi;
            if (out_max != nullptr) out_max[row] = mv;
        }
        if (K > 0u && part_sum != nullptr && out_lse != nullptr) {
            double term = (in_sp && lv > -INFINITY) ? (part_sum[p_base + tid] * exp((double)lv - (double)mv)) : 0.0;
#pragma unroll
            for (int m = 8; m > 0; m >>= 1) term += __shfl_xor(term, m, 32);
            if (tid == 0u) out_lse[row] = (float)((double)mv + log(term));
        }
        if (K > 0u) {
            const uint32_t ok_mask = (uint32_t)__ballot(in_sp && part_ok[p_base + tid] != 0u);
            if (tid == 0u) s_all_ok = (ok_mask == 0xFFFFu) ? 1u : 0u;
        }
    }
    if (K == 0u) return;
    __syncthreads();

    if (s_all_ok != 0u) {
        const uint32_t cnt = Q4_TK_FSPLITS * K;
        const uint32_t N = (cnt <= 64u) ? 64u : ((cnt <= 128u) ? 128u : ((cnt <= 256u) ? 256u : ((cnt <= 512u) ? 512u : 1024u)));
        const float *pv = part_top_v + p_base * part_stride;
        const uint32_t *pi = part_top_i + p_base * part_stride;
        for (uint32_t i = tid; i < N; i += 256u) {
            if (i < cnt) {
                const uint32_t sp = i / K, j = i - sp * K;
                const uint32_t sidx = sp * part_stride + j;
                s_vals[i] = pv[sidx]; s_ids[i] = pi[sidx];
            } else { s_vals[i] = -INFINITY; s_ids[i] = 0xFFFFFFFFu; }
        }
        __syncthreads();
        q4_tk_bitonic_desc<256>(s_vals, s_ids, N);
        if (tid < K) {
            out_ids[(size_t)row * eff_k + tid] = s_ids[tid];
            out_vals[(size_t)row * eff_k + tid] = s_vals[tid];
        }
        return;
    }
    q4_tk_radix_fallback_256(logits + (size_t)row * vocab_local, vocab_local, vocab_offset, eff_k,
        out_ids, out_vals, row, s_vals, s_ids, s_hist, s_cnt, s_bthr, s_strict, s_wcnt);
}

/* Legacy Pass 1 & 2 (used for top_k == 0 or vocab_local > 131072). */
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
        const q4_tk_f32x4 v4 = *reinterpret_cast<const q4_tk_f32x4 *>(L4 + i4);
        const uint32_t base_id = vocab_offset + (i4 << 2u);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float v = v4[j]; const uint32_t gid = base_id + j;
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
    q4_tk_block_argmax<256>(best_v, best_i, s_val, s_id, &bmax, &bidx);
    const size_t p_at = (size_t)row * Q4_TK_SPLITS + sp;
    if (tid == 0u) { part_max[p_at] = bmax; part_idx[p_at] = bidx; }
    if (part_sum != nullptr) {
        float lsum_f = 0.0f;
        const bool all_in_reg = ((e4 - s4) <= 1024u) && (sp != Q4_TK_SPLITS - 1u || (vocab_local & 3u) == 0u || cnt < 16u);
        if (all_in_reg) {
            for (uint32_t j = 0u; j < cnt; ++j) lsum_f += expf(vals[j] - bmax);
        } else {
            for (uint32_t i4 = s4 + tid; i4 < e4; i4 += 256u) {
                const q4_tk_f32x4 v4 = __builtin_nontemporal_load(reinterpret_cast<const q4_tk_f32x4 *>(L4 + i4));
                lsum_f += (expf(v4[0] - bmax) + expf(v4[1] - bmax))
                        + (expf(v4[2] - bmax) + expf(v4[3] - bmax));
            }
            if (sp == Q4_TK_SPLITS - 1u) {
                const uint32_t idx = (n4 << 2u) + tid;
                if (idx < vocab_local) lsum_f += expf(L[idx] - bmax);
            }
        }
        double lsum = (double)lsum_f;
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

__global__ void __launch_bounds__(256)
q4_tp2_logits_p2_k(
    const float *__restrict__ part_max, const uint32_t *__restrict__ part_idx,
    const double *__restrict__ part_sum, uint32_t *__restrict__ out_tok,
    float *__restrict__ out_max, float *__restrict__ out_lse
) {
    __shared__ float s_val[2]; __shared__ uint32_t s_id[2]; __shared__ double s_sum[2];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (tid < 64u) {
        const uint32_t lane = tid & 31u, wave = tid >> 5u;
        const size_t p_base = (size_t)row * Q4_TK_SPLITS;
        float mv = part_max[p_base + tid]; uint32_t mi = part_idx[p_base + tid];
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

__global__ void __launch_bounds__(256)
q4_tp2_logits_topk_radix_k(
    const float *__restrict__ logits, uint32_t *__restrict__ out_ids, float *__restrict__ out_vals,
    uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k, const uint32_t *__restrict__ d_top_k
) {
    __shared__ float s_vals[64]; __shared__ uint32_t s_ids[64];
    __shared__ uint32_t s_hist[256]; __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_cnt, s_bthr, s_strict;
    const uint32_t row = blockIdx.x;
    const uint32_t eff_k = (d_top_k != nullptr) ? *d_top_k : top_k;
    if (eff_k == 0u) return;
    q4_tk_radix_fallback_256(logits + (size_t)row * vocab_local, vocab_local, vocab_offset, eff_k,
        out_ids, out_vals, row, s_vals, s_ids, s_hist, s_cnt, s_bthr, s_strict, s_wcnt);
}

static inline size_t q4_tk_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} /* anonymous namespace */

void q4_tp2_fast_logits_topk_devk(
    const float *logits, float *part_max, uint32_t *part_idx, double *part_sum,
    uint32_t *out_tok, float *out_max, float *out_lse,
    uint32_t *out_ids, float *out_vals,
    uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    const uint32_t *d_top_k, Q4W10Scratch *sc, hipStream_t stream
) {
    if (rows == 0u || vocab_local == 0u) return;
    const bool do_tk = ((top_k > 0u || d_top_k != nullptr) && out_ids != nullptr && out_vals != nullptr);
    const uint32_t p_stride = (d_top_k != nullptr) ? 64u : ((top_k > 64u) ? 64u : top_k);
    const size_t pt_b = q4_tk_align256((size_t)rows * Q4_TK_FSPLITS * p_stride * sizeof(float));
    const size_t ok_b = q4_tk_align256((size_t)rows * Q4_TK_FSPLITS * sizeof(uint32_t));
    const bool use_fused = do_tk && (top_k <= 64u) && ((vocab_local & 3u) == 0u) && (vocab_local <= 131072u)
                        && (sc != nullptr && sc->arena != nullptr && (2u * pt_b + ok_b <= sc->arena_bytes));
    if (use_fused) {
        float    *d_ptv = (float    *)(sc->arena);
        uint32_t *d_pti = (uint32_t *)(sc->arena + pt_b);
        uint32_t *d_pok = (uint32_t *)(sc->arena + 2u * pt_b);
        q4_tp2_logits_p1_topk_k<<<dim3(Q4_TK_FSPLITS, rows, 1u), 512u, 0, stream>>>(
            logits, part_max, part_idx, (out_lse != nullptr) ? part_sum : nullptr,
            d_ptv, d_pti, d_pok, vocab_local, vocab_offset, top_k, d_top_k, p_stride
        );
        q4_tp2_logits_p2_topk_k<<<rows, 256u, 0, stream>>>(
            logits, part_max, part_idx, (out_lse != nullptr) ? part_sum : nullptr,
            d_ptv, d_pti, d_pok, out_tok, out_max, out_lse, out_ids, out_vals,
            vocab_local, vocab_offset, top_k, d_top_k, p_stride
        );
        return;
    }
    q4_tp2_logits_p1_k<<<dim3(Q4_TK_SPLITS, rows, 1u), 256u, 0, stream>>>(
        logits, part_max, part_idx, (out_lse != nullptr) ? part_sum : nullptr,
        vocab_local, vocab_offset
    );
    q4_tp2_logits_p2_k<<<rows, 256u, 0, stream>>>(
        part_max, part_idx, (out_lse != nullptr) ? part_sum : nullptr,
        out_tok, out_max, out_lse
    );
    if (do_tk) {
        q4_tp2_logits_topk_radix_k<<<rows, 256u, 0, stream>>>(
            logits, out_ids, out_vals, vocab_local, vocab_offset, top_k, d_top_k
        );
    }
}

void q4_tp2_fast_logits_topk(
    const float *logits, float *part_max, uint32_t *part_idx, double *part_sum,
    uint32_t *out_tok, float *out_max, float *out_lse,
    uint32_t *out_ids, float *out_vals,
    uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    q4_tp2_fast_logits_topk_devk(
        logits, part_max, part_idx, part_sum, out_tok, out_max, out_lse,
        out_ids, out_vals, rows, vocab_local, vocab_offset, top_k, nullptr, sc, stream);
}

#include "q4_tp2_head_screen.hpp"
