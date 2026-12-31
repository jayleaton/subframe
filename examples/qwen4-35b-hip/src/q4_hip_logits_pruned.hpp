/*
 * q4_hip_logits_pruned.hpp — Exact 0-ULP Block-Pruned Logits Reduction (argmax, max, FP64 LSE, top-K).
 *
 * Consumes per-128-column block summaries (bmax, bidx, bsum) emitted directly inside
 * `tf_exl3_mm_pr_*` while logits are still in registers:
 *   - Greedy (top_k == 0): reads ONLY 1940 block summaries/row (7.7 KiB/row), zero `d_logits` traffic!
 *   - Sampled (top_k <= 64): computes exact tau = K-th largest bmax across blocks, then reads ONLY
 *     surviving blocks with bmax >= tau (~20 blocks = 2,560 floats instead of 248,320 = 97x less HBM!).
 * Mathematically 100% bit-exact vs full-vocab stage1+stage2 (identical tie-breaking & FP64 LSE).
 */
#ifndef Q4_HIP_LOGITS_PRUNED_HPP
#define Q4_HIP_LOGITS_PRUNED_HPP

#include "q4_hip_common.hpp"
#include "q4_hip_math.hpp"

__global__ void __launch_bounds__(256) q4_logits_pruned_reduce_kernel(
    const float    *__restrict__ logits,       /* [rows, vocab] nullable when top_k == 0 */
    const float    *__restrict__ bmax,         /* [rows, nb] */
    const uint32_t *__restrict__ bidx,         /* [rows, nb] local col index in [0, vocab) */
    const double   *__restrict__ bsum,         /* [rows, nb] FP64 block exp-sum relative to bmax, nullable */
    uint32_t       *__restrict__ out_tok,      /* [rows] nullable */
    float          *__restrict__ out_max,      /* [rows] nullable */
    float          *__restrict__ out_lse,      /* [rows] nullable */
    uint32_t       *__restrict__ out_ids,      /* [rows, top_k] nullable */
    float          *__restrict__ out_vals,     /* [rows, top_k] nullable */
    uint32_t        vocab,
    uint32_t        nb,
    uint32_t        vocab_offset,
    uint32_t        top_k
) {
    __shared__ float    s_max[8];
    __shared__ uint32_t s_idx[8];
    __shared__ double   s_sum[8];
    __shared__ float    s_wv[8][64];
    __shared__ uint32_t s_wi[8][64];
    __shared__ float    s_best_v[64];
    __shared__ uint32_t s_best_i[64];
    __shared__ float    s_merge_v[64];
    __shared__ uint32_t s_merge_i[64];
    __shared__ uint32_t s_surv[2048];
    __shared__ uint32_t s_nsurv;
    __shared__ float    s_tau;

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const size_t b_base = (size_t)row * nb;

    /* 1. Exact global argmax & max across all nb blocks (<= 8 blocks/thread). */
    float bv_reg[8];
    uint32_t bn_reg[8];
    uint32_t n_loc = 0u;
    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    for (uint32_t b = tid; b < nb; b += 256u) {
        const float v = bmax[b_base + b];
        const uint32_t idx = vocab_offset + bidx[b_base + b];
        if (n_loc < 8u) { bv_reg[n_loc] = v; bn_reg[n_loc] = b; ++n_loc; }
        if (v > lmax || (v == lmax && idx < lidx)) { lmax = v; lidx = idx; }
    }
    float gmax = -INFINITY;
    uint32_t gidx = 0xFFFFFFFFu;
    q4_block_argmax_pair(lmax, lidx, s_max, s_idx, &gmax, &gidx);

    if (tid == 0u) {
        if (out_tok != nullptr) out_tok[row] = gidx;
        if (out_max != nullptr) out_max[row] = gmax;
    }

    /* 2. Exact FP64 LSE over all nb blocks. */
    if (bsum != nullptr && out_lse != nullptr) {
        double term = 0.0;
        for (uint32_t b = tid; b < nb; b += 256u) {
            const float bm = bmax[b_base + b];
            if (bm > -INFINITY) {
                term += bsum[b_base + b] * exp((double)bm - (double)gmax);
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) term += __shfl_xor(term, mask, 32);
        if (lane == 0u) s_sum[wave] = term;
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_sum[w];
            out_lse[row] = (float)((double)gmax + log(tot));
        }
    }

    if (top_k == 0u || logits == nullptr || out_ids == nullptr || out_vals == nullptr) return;
    const uint32_t K = (top_k > 64u) ? 64u : top_k;

    /* 3. Find exact tau = K-th largest bmax across nb blocks (certified lower bound on global top-K). */
    uint32_t alive = (1u << n_loc) - 1u;
    float kv = -INFINITY;
    uint32_t kb_i = 0xFFFFFFFFu, kj = 8u;
    for (uint32_t j = 0u; j < n_loc; ++j) {
        if (bv_reg[j] > kv || (bv_reg[j] == kv && bn_reg[j] < kb_i)) {
            kv = bv_reg[j]; kb_i = bn_reg[j]; kj = j;
        }
    }
    for (uint32_t k = 0u; k < K; ++k) {
        float wv = kv;
        uint32_t wi = kb_i;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor(wv, mask, 32);
            const uint32_t oi = __shfl_xor(wi, mask, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
        if (kb_i == wi && wi != 0xFFFFFFFFu) {
            if (kj < 8u) alive &= ~(1u << kj);
            kv = -INFINITY; kb_i = 0xFFFFFFFFu; kj = 8u;
            for (uint32_t j = 0u; j < n_loc; ++j) {
                if ((alive & (1u << j)) && (bv_reg[j] > kv || (bv_reg[j] == kv && bn_reg[j] < kb_i))) {
                    kv = bv_reg[j]; kb_i = bn_reg[j]; kj = j;
                }
            }
        }
    }
    __syncthreads();
    if (wave == 0u) {
        uint32_t ptr = 0u;
        float cv = (lane < 8u) ? s_wv[lane][0] : -INFINITY;
        uint32_t ci = (lane < 8u) ? s_wi[lane][0] : 0xFFFFFFFFu;
        float kth = -INFINITY;
        for (uint32_t k = 0u; k < K; ++k) {
            float mv = cv;
            uint32_t mi = ci;
            uint32_t mw = lane;
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor(mv, mask, 32);
                const uint32_t oi = __shfl_xor(mi, mask, 32);
                const uint32_t ow = __shfl_xor(mw, mask, 32);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mw = ow; }
            }
            if (lane == 0u) kth = mv;
            if (lane == mw && lane < 8u) {
                ++ptr;
                if (ptr < K) { cv = s_wv[lane][ptr]; ci = s_wi[lane][ptr]; }
                else { cv = -INFINITY; ci = 0xFFFFFFFFu; }
            }
        }
        if (lane == 0u) {
            s_tau = kth;
            s_nsurv = 0u;
        }
    }
    if (tid < K) { s_best_v[tid] = -INFINITY; s_best_i[tid] = 0xFFFFFFFFu; }
    __syncthreads();

    /* 4. Compact all surviving blocks with bmax >= tau (usually exactly K blocks!). */
    const float tau = s_tau;
    for (uint32_t j = 0u; j < n_loc; ++j) {
        if (bv_reg[j] >= tau) {
            const uint32_t pos = atomicAdd(&s_nsurv, 1u);
            if (pos < 2048u) s_surv[pos] = bn_reg[j];
        }
    }
    __syncthreads();

    /* 5. Scan surviving blocks in 32-block chunks (<= 16 elems/thread -> zero spill, 100% exact). */
    const uint32_t nsurv = (s_nsurv <= 2048u) ? s_nsurv : 2048u;
    const float *lrow = logits + (size_t)row * vocab;
    for (uint32_t c0 = 0u; c0 < nsurv; c0 += 32u) {
        const uint32_t c_cnt = (nsurv - c0 < 32u) ? (nsurv - c0) : 32u;
        const uint32_t n_elems = c_cnt * 128u;
        const float floor_v = s_best_v[K - 1u];

        float tv[16];
        uint32_t ti[16];
        uint32_t tc = 0u;
        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu, best_j = 16u;
        for (uint32_t idx = tid; idx < n_elems; idx += 256u) {
            const uint32_t blk = s_surv[c0 + (idx >> 7u)];
            const uint32_t col = (blk << 7u) + (idx & 127u);
            if (col < vocab) {
                const float v = lrow[col];
                if (v >= floor_v) {
                    const uint32_t gid = vocab_offset + col;
                    tv[tc] = v; ti[tc] = gid;
                    if (v > best_v || (v == best_v && gid < best_i)) {
                        best_v = v; best_i = gid; best_j = tc;
                    }
                    ++tc;
                }
            }
        }

        uint32_t talive = (1u << tc) - 1u;
        for (uint32_t k = 0u; k < K; ++k) {
            float wv = best_v;
            uint32_t wi = best_i;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor(wv, mask, 32);
                const uint32_t oi = __shfl_xor(wi, mask, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
            if (best_i == wi && wi != 0xFFFFFFFFu) {
                if (best_j < 16u) talive &= ~(1u << best_j);
                best_v = -INFINITY; best_i = 0xFFFFFFFFu; best_j = 16u;
                for (uint32_t j = 0u; j < tc; ++j) {
                    if ((talive & (1u << j)) && (tv[j] > best_v || (tv[j] == best_v && ti[j] < best_i))) {
                        best_v = tv[j]; best_i = ti[j]; best_j = j;
                    }
                }
            }
        }
        __syncthreads();

        /* Merge 8 wave top-K lists + prior s_best[0..K-1] into updated s_best[0..K-1]. */
        if (wave == 0u) {
            uint32_t ptr = 0u;
            float cv = -INFINITY;
            uint32_t ci = 0xFFFFFFFFu;
            if (lane < 8u) { cv = s_wv[lane][0]; ci = s_wi[lane][0]; }
            else if (lane == 8u && c0 > 0u) { cv = s_best_v[0]; ci = s_best_i[0]; }
            for (uint32_t k = 0u; k < K; ++k) {
                float mv = cv;
                uint32_t mi = ci;
                uint32_t mw = lane;
#pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    const float ov = __shfl_xor(mv, mask, 32);
                    const uint32_t oi = __shfl_xor(mi, mask, 32);
                    const uint32_t ow = __shfl_xor(mw, mask, 32);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mw = ow; }
                }
                if (lane == 0u) { s_merge_v[k] = mv; s_merge_i[k] = mi; }
                if (lane == mw && lane < 9u) {
                    ++ptr;
                    if (ptr < K) {
                        if (lane < 8u) { cv = s_wv[lane][ptr]; ci = s_wi[lane][ptr]; }
                        else { cv = s_best_v[ptr]; ci = s_best_i[ptr]; }
                    } else {
                        cv = -INFINITY; ci = 0xFFFFFFFFu;
                    }
                }
            }
            if (lane == 0u) {
                for (uint32_t k = 0u; k < K; ++k) {
                    s_best_v[k] = s_merge_v[k];
                    s_best_i[k] = s_merge_i[k];
                }
            }
        }
        __syncthreads();
    }

    if (tid < K) {
        out_ids[(size_t)row * top_k + tid] = s_best_i[tid];
        out_vals[(size_t)row * top_k + tid] = s_best_v[tid];
    }
}

#endif /* Q4_HIP_LOGITS_PRUNED_HPP */
