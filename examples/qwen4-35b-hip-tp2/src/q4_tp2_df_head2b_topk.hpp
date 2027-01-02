/*
 * q4_tp2_df_head2b_topk.hpp — Fast zero-spill DFlash2 draft lm_head block pick+dedup
 * and 256-bin histogram + bitonic exact Top-K kernels (included by q4_tp2_w10_df_head2b.hip).
 */
#ifndef Q4_TP2_DF_HEAD2B_TOPK_HPP
#define Q4_TP2_DF_HEAD2B_TOPK_HPP

__device__ __forceinline__ void q4_df_bitonic_desc_128(float *s_v, int *s_i) {
    const int tid = (int)threadIdx.x;
    for (int size = 2; size <= 128; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < 64) {
                const int pos = 2 * tid - (tid & (stride - 1));
                const int partner = pos ^ stride;
                const float va = s_v[pos], vb = s_v[partner];
                const int ia = s_i[pos], ib = s_i[partner];
                const bool a_gt_b = (va > vb) || (va == vb && ia < ib);
                if (((pos & size) == 0) ? !a_gt_b : a_gt_b) {
                    s_v[pos] = vb; s_v[partner] = va;
                    s_i[pos] = ib; s_i[partner] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/*
 * Parallel multi-WG (<<<cnt, 256>>>) 256-bin histogram + 128-bitonic block Top-K + self-resetting
 * last-WG deduplication into uniq_list (for nb <= 512, max_uniq <= 512).
 */
__global__ void __launch_bounds__(256)
q4_tp2_df_pick_dedup_fast_k(
    const float *__restrict__ bmax, int *__restrict__ list, int *__restrict__ uniq_list,
    uint32_t *__restrict__ sync_flag, int cnt, int nb, int hot, int tail3_blk0, int max_uniq, int out_cap
) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_hist[256];
    __shared__ float s_cv[128];
    __shared__ int s_ci[128];
    __shared__ uint32_t s_cnt;
    __shared__ int s_thr_b;
    __shared__ int s_use_fb;
    __shared__ uint32_t s_seen[512];
    __shared__ int s_last;

    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int out_hot = hot + ((tail3_blk0 >= 0) ? 3 : 0);
    const float *r_in = bmax + (long long)row * nb;
    int *r_out = list + (long long)row * out_hot;

    s_hist[tid] = 0u;
    if (tid == 0) { s_cnt = 0u; s_thr_b = 255; s_use_fb = 1; }
    const float v0 = (tid < nb) ? r_in[tid] : -INFINITY;
    const float v1 = (tid + 256 < nb) ? r_in[tid + 256] : -INFINITY;
    float wm = fmaxf(v0, v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor(wm, o, 32));
    if (lane == 0) s_wmax[wave] = wm;
    __syncthreads();

    if (wave == 0) {
        float bm = (lane < 8) ? s_wmax[lane] : -INFINITY;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor(bm, o, 32));
        if (lane == 0) s_wmax[0] = bm;
    }
    __syncthreads();
    const float rmax = s_wmax[0];

    auto to_bin = [&](float v) __attribute__((always_inline)) -> int {
        const float d = rmax - v;
        if (!(d < 15.9375f)) return 255;
        const int b = (int)(d * 16.0f);
        return (b < 0) ? 0 : b;
    };

    if (isfinite(rmax)) {
        if (tid < nb) { const int b = to_bin(v0); if (b < 255) atomicAdd(&s_hist[b], 1u); }
        if (tid + 256 < nb) { const int b = to_bin(v1); if (b < 255) atomicAdd(&s_hist[b], 1u); }
    }
    __syncthreads();

    if (tid == 0 && isfinite(rmax)) {
        uint32_t cum = 0u;
        for (int b = 0; b < 255; ++b) {
            cum += s_hist[b];
            if ((int)cum >= hot) {
                if (cum <= 128u) { s_thr_b = b; s_use_fb = 0; }
                break;
            }
        }
    }
    __syncthreads();

    if (!s_use_fb) {
        const int tb = s_thr_b;
        if (tid < nb && to_bin(v0) <= tb) {
            const uint32_t p = atomicAdd(&s_cnt, 1u);
            if (p < 128u) { s_cv[p] = v0; s_ci[p] = tid; }
        }
        if (tid + 256 < nb && to_bin(v1) <= tb) {
            const uint32_t p = atomicAdd(&s_cnt, 1u);
            if (p < 128u) { s_cv[p] = v1; s_ci[p] = tid + 256; }
        }
        __syncthreads();
        const int nc = (int)s_cnt;
        if (tid >= nc && tid < 128) { s_cv[tid] = -INFINITY; s_ci[tid] = -1; }
        __syncthreads();
        q4_df_bitonic_desc_128(s_cv, s_ci);
        if (tid < hot) r_out[tid] = s_ci[tid];
    } else {
        float tv0 = v0, tv1 = v1;
        int ti0 = (tid < nb) ? tid : -1, ti1 = (tid + 256 < nb) ? (tid + 256) : -1;
        for (int k = 0; k < hot; ++k) {
            float bv = (ti1 >= 0 && (ti0 < 0 || tv1 > tv0)) ? tv1 : tv0;
            int bi = (ti1 >= 0 && (ti0 < 0 || tv1 > tv0)) ? ti1 : ti0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32); const int oi = __shfl_xor(bi, o, 32);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_cv[wave] = bv; s_ci[wave] = bi; }
            __syncthreads();
            if (wave == 0) {
                float wv = (lane < 8) ? s_cv[lane] : -INFINITY;
                int wi = (lane < 8) ? s_ci[lane] : -1;
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
                    if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
                }
                if (lane == 0) { s_ci[16] = wi; r_out[k] = wi; }
            }
            __syncthreads();
            const int win = s_ci[16];
            if (ti0 == win) { tv0 = -INFINITY; ti0 = -1; }
            if (ti1 == win) { tv1 = -INFINITY; ti1 = -1; }
        }
    }
    if (tid == 0 && tail3_blk0 >= 0) {
        r_out[hot] = tail3_blk0; r_out[hot + 1] = tail3_blk0 + 1; r_out[hot + 2] = tail3_blk0 + 2;
    }

    if (sync_flag == nullptr) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __scoped_atomic_fetch_add(sync_flag, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        s_last = ((int)prev == cnt - 1) ? 1 : 0;
        if (s_last) __scoped_atomic_store_n(sync_flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!s_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    for (int i = tid; i < max_uniq; i += 256) s_seen[i] = 0u;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();
    const int total = cnt * out_hot;
    for (int i = tid; i < total; i += 256) {
        const int blk = list[i];
        if (blk >= 0 && blk < max_uniq && atomicExch(&s_seen[blk], 1u) == 0u) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < out_cap) uniq_list[pos] = blk;
        }
    }
    __syncthreads();
    const int nu = (int)s_cnt;
    for (int i = nu + tid; i < out_cap; i += 256) uniq_list[i] = -1;
}

/*
 * Fast 512T (16-wave, 1 wave/hot-block, coalesced float4 load) exact Top-K for hot <= 16:
 * 256-bin histogram over (bmax - v) + 128-element bitonic sort; exact scalar wave fallback if >128 ties/wide spread.
 */
__global__ void __launch_bounds__(512)
q4_tp2_df_list_topk_fast_k(
    const float *__restrict__ y, const int *__restrict__ list0,
    int vocab, int nb, int hot, uint32_t top_k, uint32_t vocab_start,
    uint32_t split_col, uint32_t tail_vocab_start,
    float *__restrict__ out_max, uint32_t *__restrict__ out_top_ids, float *__restrict__ out_top_vals
) {
    __shared__ uint8_t dup[16];
    __shared__ int s_blk[16];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_hist[256];
    __shared__ float s_cv[128];
    __shared__ int s_ci[128];
    __shared__ uint32_t s_cnt;
    __shared__ int s_thr_b;
    __shared__ int s_use_fb;
    __shared__ float s_fb_v[16][16];
    __shared__ int s_fb_i[16][16];

    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int K = (top_k <= 16u) ? (int)top_k : 16;
    const int *rlist = list0 + row * hot;

    if (tid < hot) {
        const int blk = rlist[tid];
        uint8_t d = (blk < 0 || blk >= nb) ? 1u : 0u;
        for (int p = 0; p < tid && !d; ++p) if (rlist[p] == blk) d = 1u;
        dup[tid] = d;
        s_blk[tid] = blk;
    }
    if (tid < 256) s_hist[tid] = 0u;
    if (tid == 0) { s_cnt = 0u; s_thr_b = 255; s_use_fb = 1; }
    __syncthreads();

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int col0 = -1;
    const bool active_wave = (wave < hot && dup[wave] == 0u);
    if (active_wave) {
        col0 = s_blk[wave] * 128 + lane * 4;
        const float4 fv = *reinterpret_cast<const float4 *>(y + (long long)row * vocab + col0);
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }

    float wm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor(wm, o, 32));
    if (lane == 0) s_wmax[wave] = wm;
    __syncthreads();

    if (wave == 0) {
        float bm = (lane < 16) ? s_wmax[lane] : -INFINITY;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor(bm, o, 32));
        if (lane == 0) s_wmax[0] = bm;
    }
    __syncthreads();
    const float bmax = s_wmax[0];

    auto to_bin = [&](float v) __attribute__((always_inline)) -> int {
        const float d = bmax - v;
        if (!(d < 15.9375f)) return 255;
        const int b = (int)(d * 16.0f);
        return (b < 0) ? 0 : b;
    };

    if (active_wave && isfinite(bmax)) {
        const int b0 = to_bin(v0); if (b0 < 255) atomicAdd(&s_hist[b0], 1u);
        const int b1 = to_bin(v1); if (b1 < 255) atomicAdd(&s_hist[b1], 1u);
        const int b2 = to_bin(v2); if (b2 < 255) atomicAdd(&s_hist[b2], 1u);
        const int b3 = to_bin(v3); if (b3 < 255) atomicAdd(&s_hist[b3], 1u);
    }
    __syncthreads();

    if (tid == 0 && isfinite(bmax)) {
        uint32_t cum = 0u;
        for (int b = 0; b < 255; ++b) {
            cum += s_hist[b];
            if ((int)cum >= K) {
                if (cum <= 128u) {
                    s_thr_b = b;
                    s_use_fb = 0;
                }
                break;
            }
        }
    }
    __syncthreads();

    auto emit_out = [&](int k, int wi, float wv) __attribute__((always_inline)) {
        if (k == 0 && out_max != nullptr) out_max[row] = wv;
        uint32_t gid = vocab_start;
        if (wi >= 0) {
            const uint32_t ub = (uint32_t)wi;
            gid = (split_col > 0u && ub >= split_col) ? (tail_vocab_start + (ub - split_col)) : (ub + vocab_start);
        }
        out_top_ids[(size_t)row * top_k + k] = gid;
        out_top_vals[(size_t)row * top_k + k] = wv;
    };

    if (!s_use_fb) {
        const int tb = s_thr_b;
        if (active_wave) {
            auto push_if = [&](float v, int col) __attribute__((always_inline)) {
                if (to_bin(v) <= tb) {
                    const uint32_t p = atomicAdd(&s_cnt, 1u);
                    if (p < 128u) { s_cv[p] = v; s_ci[p] = col; }
                }
            };
            push_if(v0, col0 + 0);
            push_if(v1, col0 + 1);
            push_if(v2, col0 + 2);
            push_if(v3, col0 + 3);
        }
        __syncthreads();
        const int nc = (int)s_cnt;
        if (tid >= nc && tid < 128) { s_cv[tid] = -INFINITY; s_ci[tid] = -1; }
        __syncthreads();
        q4_df_bitonic_desc_128(s_cv, s_ci);
        if (tid < K) emit_out(tid, s_ci[tid], s_cv[tid]);
        return;
    }

    /* Exact scalar-register fallback (degenerate / all-equal / wide-spread rows). */
    float tv[4] = { v0, v1, v2, v3 };
    int ti[4] = { active_wave ? (col0 + 0) : -1, active_wave ? (col0 + 1) : -1,
                  active_wave ? (col0 + 2) : -1, active_wave ? (col0 + 3) : -1 };
    float bv = -INFINITY; int bi = -1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (ti[j] >= 0 && (bi < 0 || tv[j] > bv || (tv[j] == bv && ti[j] < bi))) { bv = tv[j]; bi = ti[j]; }
    }
    for (int k = 0; k < K; ++k) {
        float wv = bv; int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_fb_v[wave][k] = wv; s_fb_i[wave][k] = wi; }
        if (bi == wi && wi >= 0) {
            bv = -INFINITY; bi = -1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ti[j] == wi) { tv[j] = -INFINITY; ti[j] = -1; }
                else if (ti[j] >= 0 && (bi < 0 || tv[j] > bv || (tv[j] == bv && ti[j] < bi))) { bv = tv[j]; bi = ti[j]; }
            }
        }
    }
    __syncthreads();
    if (wave == 0) {
        float lv[8]; int li[8];
        float mbv = -INFINITY; int mbi = -1;
        const int n_cand = 16 * K;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int i = lane + c * 32;
            if (i < n_cand) {
                const int w = i / K, p = i - w * K;
                lv[c] = s_fb_v[w][p]; li[c] = s_fb_i[w][p];
                if (li[c] >= 0 && (mbi < 0 || lv[c] > mbv || (lv[c] == mbv && li[c] < mbi))) { mbv = lv[c]; mbi = li[c]; }
            } else { lv[c] = -INFINITY; li[c] = -1; }
        }
        for (int k = 0; k < K; ++k) {
            float wv = mbv; int wi = mbi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(wv, o, 32); const int oi = __shfl_xor(wi, o, 32);
                if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0) emit_out(k, wi, wv);
            if (mbi == wi && wi >= 0) {
                mbv = -INFINITY; mbi = -1;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (li[c] == wi) { lv[c] = -INFINITY; li[c] = -1; }
                    else if (li[c] >= 0 && (mbi < 0 || lv[c] > mbv || (lv[c] == mbv && li[c] < mbi))) { mbv = lv[c]; mbi = li[c]; }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
q4_tp2_df_dedup_k(const int *__restrict__ in_list, int *__restrict__ uniq_list, int total, int nb, int out_cap) {
    __shared__ uint32_t seen[2048];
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

#endif /* Q4_TP2_DF_HEAD2B_TOPK_HPP */
