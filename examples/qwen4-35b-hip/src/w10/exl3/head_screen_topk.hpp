#pragma once
/*
 * head_screen_topk.hpp — Certified exact top-K (K <= 64) extraction, online LSE, and
 * TP=2 P2P global best_val tightening for the Wave 10 GFX12 unified head screen.
 */

namespace q4_head_screen {

__device__ __forceinline__ bool logit_better(float a, int ia, float b, int ib) {
    const bool na = !(a == a), nb = !(b == b);
    if (na || nb) return na && (!nb || ia < ib);
    return a > b || (a == b && ia < ib);
}

/* Exact argmax + max value over rescored blocks (all rows' list0 + global surv_list >= 0). */
__global__ void __launch_bounds__(256)
screen_argmax_max_k(
    const float *__restrict__ y, const int *__restrict__ list0, const int *__restrict__ surv_list,
    int vocab, int nb, int hot, uint32_t vocab_start,
    uint32_t *__restrict__ out_tokens, float *__restrict__ out_max
) {
    __shared__ int s_surv[tf_exl3::kScreenMaxBlocks];
    __shared__ int s_cnt;
    __shared__ float sv[8];
    __shared__ int si[8];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const long long rbase = (long long)row * vocab;
    if (tid == 0) s_cnt = 0;
    tf_exl3::lds_barrier();
    for (int b = tid; b < nb; b += 256) {
        const int sb = surv_list[b];
        if (sb >= 0) s_surv[atomicAdd(&s_cnt, 1)] = sb;
    }
    float best_v = -INFINITY;
    int best_i = -1;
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
        const float ov = __shfl_xor(best_v, o, 32);
        const int oi = __shfl_xor(best_i, o, 32);
        if (oi >= 0 && (best_i < 0 || logit_better(ov, oi, best_v, best_i))) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[wave] = best_v; si[wave] = best_i; }
    tf_exl3::lds_barrier();
    if (tid == 0) {
        float tv = sv[0];
        int ti = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (si[w] >= 0 && (ti < 0 || logit_better(sv[w], si[w], tv, ti))) { tv = sv[w]; ti = si[w]; }
        }
        out_tokens[row] = (ti >= 0) ? ((uint32_t)ti + vocab_start) : vocab_start;
        if (out_max != nullptr) out_max[row] = tv;
    }
}

__global__ void __launch_bounds__(64)
fill_kreq_k(int *__restrict__ k_req, int val, int M) {
    const int tid = (int)threadIdx.x;
    if (tid < M) k_req[tid] = val;
}

/*
 * Single-block P2P global threshold tighten for TP=2:
 *   1. Saves local best_val[0..M-1] into local_best[0..M-1] (needed for local top-K filtering).
 *   2. Exchanges best_val[0..M-1] (<=128 B) with peer rank via ping-pong IPC slot.
 *   3. Sets best_val[r] = max(local, peer) — mathematically certified for ALL K >= 1 because
 *      global K-th largest of A U B is always >= max(K-th(A), K-th(B)).
 *   4. Clears need_s2 wave bits whose bub4 < global best_val (preserving done[b] == 0).
 */
__global__ void __launch_bounds__(512)
tp2_tighten_k(
    float          *__restrict__ best_val,
    float          *__restrict__ local_best,
    const float    *__restrict__ bub4,
    uint8_t        *__restrict__ need_s2,
    float          *__restrict__ peer_recv_base,
    const float    *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    size_t          slot_f32,
    int             M,
    int             nb
) {
    __shared__ uint32_t s_ep;
    __shared__ float s_best[tf_exl3::kScreenMaxRows];
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_f32;
    float *__restrict__ p_dst = peer_recv_base + off;
    const float *__restrict__ l_rcv = local_recv_base + off;

    if (tid < M) {
        const float lv = best_val[tid];
        local_best[tid] = lv;
        p_dst[tid] = lv;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {}
    }
    __syncthreads();
    if (tid < M) {
        const float lv = local_best[tid];
        const float pv = l_rcv[tid];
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

/*
 * Certified 0-ULP exact top-K (1 <= K <= 64) + argmax + online FP32 LSE over all rescored
 * blocks (union of list0 and surv_list) plus Stage 1 y_f32 for pruned blocks.
 */
__global__ void __launch_bounds__(256)
screen_topk_lse_k(
    const float *__restrict__ y_exact,
    const float *__restrict__ bmax,
    const float *__restrict__ bsum,
    const int   *__restrict__ list0,
    const int   *__restrict__ surv_list,
    const float *__restrict__ local_best,
    int vocab, int nb, int hot, uint32_t top_k, uint32_t vocab_start,
    uint32_t *__restrict__ out_tokens,
    float    *__restrict__ out_max,
    float    *__restrict__ out_lse,
    uint32_t *__restrict__ out_top_ids,
    float    *__restrict__ out_top_vals
) {
    __shared__ uint8_t  s_exact[tf_exl3::kScreenMaxBlocks];
    __shared__ uint16_t s_blks[tf_exl3::kScreenMaxBlocks];
    __shared__ float    s_cv[512];
    __shared__ int      s_ci[512];
    __shared__ int      s_picked[64];
    __shared__ float    s_wv[8][64];
    __shared__ int      s_wi[8][64];
    __shared__ float    s_ws[8];
    __shared__ int      s_nblks;
    __shared__ int      s_ncand;
    __shared__ float    s_top0_v;

    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int K = (top_k <= 64u) ? (int)top_k : 64;
    const long long rbase = (long long)row * vocab;

    for (int b = tid; b < nb; b += 256) s_exact[b] = 0u;
    if (tid == 0) { s_nblks = 0; s_ncand = 0; }
    tf_exl3::lds_barrier();

    const int total_hot = (int)gridDim.x * hot;
    for (int h = tid; h < total_hot; h += 256) {
        const int blk = list0[h];
        if (blk >= 0 && blk < nb) s_exact[blk] = 1u;
    }
    for (int b = tid; b < nb; b += 256) {
        const int sb = surv_list[b];
        if (sb >= 0 && sb < nb) s_exact[sb] = 1u;
    }
    tf_exl3::lds_barrier();

    for (int b = tid; b < nb; b += 256) {
        if (s_exact[b] != 0u) s_blks[atomicAdd(&s_nblks, 1)] = (uint16_t)b;
    }
    tf_exl3::lds_barrier();

    const int n_blks = s_nblks;
    const int n_cols = n_blks * 128;
    const float thr = local_best[row];

    /* Fast candidate filter: every top-K column satisfies !(v < local_best[row]). */
    for (int idx = tid; idx < n_cols; idx += 256) {
        const int col = (int)s_blks[idx >> 7] * 128 + (idx & 127);
        const float v = y_exact[rbase + col];
        if (!(v < thr)) {
            const int pos = atomicAdd(&s_ncand, 1);
            if (pos < 512) { s_cv[pos] = v; s_ci[pos] = col; }
        }
    }
    tf_exl3::lds_barrier();

    const int n_cand = s_ncand;
    if (n_cand >= K && n_cand <= 512) {
        /* 1-barrier wave-parallel register top-K (replaces 2*K block barriers!). */
        const int p0 = wave * 64 + lane;
        const int p1 = p0 + 32;
        float v0 = (p0 < n_cand) ? s_cv[p0] : -INFINITY;
        int   i0 = (p0 < n_cand) ? s_ci[p0] : -1;
        float v1 = (p1 < n_cand) ? s_cv[p1] : -INFINITY;
        int   i1 = (p1 < n_cand) ? s_ci[p1] : -1;
        for (int k = 0; k < K; ++k) {
            const bool pick1 = (i1 >= 0) && (i0 < 0 || logit_better(v1, i1, v0, i0));
            float bv = pick1 ? v1 : v0;
            int   bi = pick1 ? i1 : i0;
            float wv = bv;
            int   wi = bi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(wv, o, 32);
                const int   oi = __shfl_xor(wi, o, 32);
                if (oi >= 0 && (wi < 0 || logit_better(ov, oi, wv, wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
            if (wi >= 0 && bi == wi) {
                if (pick1) { v1 = -INFINITY; i1 = -1; }
                else       { v0 = -INFINITY; i0 = -1; }
            }
        }
        tf_exl3::lds_barrier();
        if (tid == 0) {
            int ptr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int k = 0; k < K; ++k) {
                float tv = -INFINITY;
                int ti = -1, bw = -1;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int p = ptr[w];
                    if (p < K) {
                        const int ci = s_wi[w][p];
                        if (ci >= 0 && (ti < 0 || logit_better(s_wv[w][p], ci, tv, ti))) {
                            tv = s_wv[w][p]; ti = ci; bw = w;
                        }
                    }
                }
                if (bw >= 0) ptr[bw]++;
                s_picked[k] = ti;
                if (k == 0) s_top0_v = tv;
                if (out_top_ids != nullptr)
                    out_top_ids[(size_t)row * top_k + k] = (ti >= 0) ? ((uint32_t)ti + vocab_start) : vocab_start;
                if (out_top_vals != nullptr)
                    out_top_vals[(size_t)row * top_k + k] = tv;
            }
        }
        tf_exl3::lds_barrier();
    } else {
        /* Degenerate fallback (e.g. >512 exact ties or NaNs): K-round exact scan over s_blks. */
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY;
            int bi = -1;
            for (int idx = tid; idx < n_cols; idx += 256) {
                const int col = (int)s_blks[idx >> 7] * 128 + (idx & 127);
                bool used = false;
                for (int p = 0; p < k; ++p) if (s_picked[p] == col) { used = true; break; }
                if (!used) {
                    const float v = y_exact[rbase + col];
                    if (bi < 0 || logit_better(v, col, bv, bi)) { bv = v; bi = col; }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const int   oi = __shfl_xor(bi, o, 32);
                if (oi >= 0 && (bi < 0 || logit_better(ov, oi, bv, bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_wv[wave][0] = bv; s_wi[wave][0] = bi; }
            tf_exl3::lds_barrier();
            if (tid == 0) {
                float tv = s_wv[0][0];
                int ti = s_wi[0][0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_wi[w][0] >= 0 && (ti < 0 || logit_better(s_wv[w][0], s_wi[w][0], tv, ti))) {
                        tv = s_wv[w][0]; ti = s_wi[w][0];
                    }
                }
                s_picked[k] = ti;
                if (k == 0) s_top0_v = tv;
                if (out_top_ids != nullptr)
                    out_top_ids[(size_t)row * top_k + k] = (ti >= 0) ? ((uint32_t)ti + vocab_start) : vocab_start;
                if (out_top_vals != nullptr)
                    out_top_vals[(size_t)row * top_k + k] = tv;
            }
            tf_exl3::lds_barrier();
        }
    }

    if (tid == 0) {
        const int ti = s_picked[0];
        if (out_tokens != nullptr) out_tokens[row] = (ti >= 0) ? ((uint32_t)ti + vocab_start) : vocab_start;
        if (out_max != nullptr) out_max[row] = s_top0_v;
    }

    if (out_lse != nullptr) {
        float lm = -INFINITY;
        float ls = 0.0f;
        const long long bbase = (long long)row * nb;
        for (int b = tid; b < nb; b += 256) {
            if (s_exact[b] == 0u) {
                const float bm = bmax[bbase + b];
                const float bs = bsum[bbase + b];
                if (bs > 0.0f) {
                    const float hi = fmaxf(lm, bm);
                    ls = (lm > -INFINITY ? ls * __expf(lm - hi) : 0.0f) + bs * __expf(bm - hi);
                    lm = hi;
                }
            }
        }
        for (int idx = tid; idx < n_cols; idx += 256) {
            const int col = (int)s_blks[idx >> 7] * 128 + (idx & 127);
            const float v = y_exact[rbase + col];
            if (v > lm) {
                ls = (lm > -INFINITY ? ls * __expf(lm - v) : 0.0f) + 1.0f;
                lm = v;
            } else {
                ls += __expf(v - lm);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor(lm, o, 32);
            const float os = __shfl_xor(ls, o, 32);
            const float hi = fmaxf(lm, om);
            ls = (lm > -INFINITY ? ls * __expf(lm - hi) : 0.0f)
               + (om > -INFINITY ? os * __expf(om - hi) : 0.0f);
            lm = hi;
        }
        if (lane == 0) { s_wv[wave][0] = lm; s_ws[wave] = ls; }
        tf_exl3::lds_barrier();
        if (tid == 0) {
            float gm = s_wv[0][0];
            for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_wv[w][0]);
            float gs = 0.0f;
            for (int w = 0; w < 8; ++w) if (s_wv[w][0] > -INFINITY) gs += s_ws[w] * expf(s_wv[w][0] - gm);
            out_lse[row] = gm + logf(gs);
        }
    }
}

}  // namespace q4_head_screen
