/*
 * q4_hip_dflash_batch.hpp — Pass 19 Slot-Agnostic Batched DFlash2 Absorb, Attention & Final
 * RMSNorm+Gather Kernels for RDNA4 (gfx1201).
 */
#ifndef Q4_HIP_DFLASH_BATCH_HPP
#define Q4_HIP_DFLASH_BATCH_HPP

/* Included by q4_hip_dflash.hpp after Q4DfProposeArgs & Q4DfAbsorbArgs are defined. */

/* Batched tap gather across num_slots <= 8 (total_want <= 64) for single-graph draft_absorb! */
__global__ void __launch_bounds__(256) q4_df_gather_taps_batch_kernel(
    const Q4DfAbsorbArgs *__restrict__ args,
    uint16_t             *__restrict__ ctx_out,
    uint32_t             *__restrict__ pos_out,
    uint32_t              ring_rows,
    uint32_t              row_u16
) {
    const uint32_t r = blockIdx.y;
    if (r >= args->total_want) return;
    const uint32_t b = args->slot_of_row[r];
    const uint32_t lr = r - args->row_off[b];
    const uint32_t gp = args->kv_start[b] + lr;
    const uint32_t rp = gp % ring_rows;
    if (blockIdx.x == 0u && threadIdx.x == 0u) pos_out[r] = gp;
    const uint32_t row_u4 = row_u16 >> 3u;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < row_u4) {
        reinterpret_cast<uint4 *>(ctx_out + (size_t)r * row_u16)[idx] =
            reinterpret_cast<const uint4 *>(args->tap_ring[b] + (size_t)rp * row_u16)[idx];
    }
}

/* Batched K RMSNorm + RoPE + ring write across num_slots <= 8 for single-graph draft_absorb! */
__global__ void __launch_bounds__(256) q4_df_qk_rope_batch_kernel(
    const uint16_t       *__restrict__ src,
    const float          *__restrict__ norm_w,
    const uint32_t       *__restrict__ pos,
    const Q4DfAbsorbArgs *__restrict__ args,
    size_t                layer_kv_elems,
    uint32_t              rows,
    uint32_t              heads,
    uint32_t              win,
    float                 theta,
    float                 eps
) {
    __shared__ float s_v[8][128];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t g = blockIdx.x * 8u + (uint32_t)wave;
    if (g >= rows * heads) return;
    const uint32_t r = g / heads;
    if (r >= args->total_want) return;
    const uint32_t h = g % heads;
    const uint32_t b = args->slot_of_row[r];

    const uint16_t *sp = src + (size_t)g * 128u;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        v[j] = q4_bf16_to_f32(sp[d]);
        ss = fmaf(v[j], v[j], ss);
    }
    float inv = rsqrtf(q4_wave_sum(ss) / 128.0f + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        s_v[wave][d] = q4_round_bf16(v[j] * inv * norm_w[d]);
    }
    __builtin_amdgcn_wave_barrier();

    const uint32_t p = pos[r];
    const uint32_t ring_p = p % win;
    const float neg_log2_theta = -log2f(theta);
    const float fp = (float)p;
    uint16_t *kv_ring = args->k_cache[b] + layer_kv_elems;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t f = (uint32_t)lane + (uint32_t)j * 32u;
        float s, c;
        sincosf(fp * exp2f(neg_log2_theta * ((float)f * (1.0f / 64.0f))), &s, &c);
        const float a = s_v[wave][f], bb = s_v[wave][f + 64u];
        kv_ring[((size_t)h * win + ring_p) * 128u + f] = q4_f32_to_bf16(fmaf(a, c, -bb * s));
        kv_ring[((size_t)h * win + ring_p) * 128u + f + 64u] = q4_f32_to_bf16(fmaf(a, s, bb * c));
    }
}

/* Batched V ring write across num_slots <= 8 for single-graph draft_absorb! */
__global__ void __launch_bounds__(256) q4_df_kv_write_v_batch_kernel(
    const uint16_t       *__restrict__ v_in,
    const uint32_t       *__restrict__ pos,
    const Q4DfAbsorbArgs *__restrict__ args,
    size_t                layer_kv_elems,
    uint32_t              rows,
    uint32_t              kv_heads,
    uint32_t              win
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * kv_heads * 128u) return;
    const uint32_t d = (uint32_t)(i & 127u);
    const uint32_t h = (uint32_t)((i >> 7u) % kv_heads);
    const uint32_t r = (uint32_t)(i / ((size_t)kv_heads * 128u));
    if (r >= args->total_want) return;
    const uint32_t b = args->slot_of_row[r];
    uint16_t *v_ring = args->v_cache[b] + layer_kv_elems;
    v_ring[((size_t)h * win + (pos[r] % win)) * 128u + d] = v_in[i];
}

/* Fused Final RMSNorm + Anchor-Drop Gather (replaces final RMSNorm + per-slot D2D memcpy!). */
__global__ void __launch_bounds__(256) q4_df_final_rmsnorm_gather_kernel(
    const uint16_t *__restrict__ x_h,      /* [num_slots * (batch_w + 1), D] BF16 */
    const float    *__restrict__ w,        /* [D] F32 */
    uint16_t       *__restrict__ out,      /* [num_slots * batch_w, D] BF16 */
    uint32_t        batch_w,
    uint32_t        D,
    float           eps
) {
    __shared__ float smem[8];
    const uint32_t out_r = blockIdx.x;
    const uint32_t b = out_r / batch_w;
    const uint32_t d_idx = out_r % batch_w;
    const uint32_t in_r = b * (batch_w + 1u) + 1u + d_idx;
    const uint16_t *xr = x_h + (size_t)in_r * D;
    uint16_t *yr = out + (size_t)out_r * D;

    if (D == 2048u) {
        const uint32_t d0 = threadIdx.x * 8u;
        const uint4 rx = *reinterpret_cast<const uint4 *>(xr + d0);
        const uint16_t *xp = reinterpret_cast<const uint16_t *>(&rx);
        float vf[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { vf[j] = q4_bf16_to_f32(xp[j]); ss = fmaf(vf[j], vf[j], ss); }
        const float inv = rsqrtf(q4_block_sum(ss, smem) * (1.0f / 2048.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4 *>(w + d0);
        const float4 w1 = *reinterpret_cast<const float4 *>(w + d0 + 4u);
        uint16_t yo[8];
        yo[0] = q4_f32_to_bf16((vf[0] * inv) * w0.x); yo[1] = q4_f32_to_bf16((vf[1] * inv) * w0.y);
        yo[2] = q4_f32_to_bf16((vf[2] * inv) * w0.z); yo[3] = q4_f32_to_bf16((vf[3] * inv) * w0.w);
        yo[4] = q4_f32_to_bf16((vf[4] * inv) * w1.x); yo[5] = q4_f32_to_bf16((vf[5] * inv) * w1.y);
        yo[6] = q4_f32_to_bf16((vf[6] * inv) * w1.z); yo[7] = q4_f32_to_bf16((vf[7] * inv) * w1.w);
        *reinterpret_cast<uint4 *>(yr + d0) = *reinterpret_cast<const uint4 *>(yo);
        return;
    }
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = q4_bf16_to_f32(xr[d]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(q4_block_sum(ss, smem) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = q4_f32_to_bf16((q4_bf16_to_f32(xr[d]) * inv) * w[d]);
    }
}

__device__ __forceinline__ uint64_t q4_sm64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t q4_sampling_key_base(uint64_t seed, uint64_t pos) {
    const uint64_t s = q4_sm64_mix(seed + 0x9e3779b97f4a7c15ULL);
    return q4_sm64_mix(s ^ (pos * 0xd1b54a32d192ed03ULL));
}

__device__ __forceinline__ float q4_gumbel_keyed(uint64_t key_base, uint32_t tok) {
    const uint64_t bits = q4_sm64_mix(key_base ^ (uint64_t)tok);
    const double u = ((double)(bits >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(-log(-log(u)));
}

/* In-graph GPU bigram chain decode with optional keyed Gumbel-Max stochastic coupling! */
__global__ void __launch_bounds__(256) q4_df_bigram_decode_kernel(
    const uint16_t       *__restrict__ pred_cb,
    const uint16_t       *__restrict__ succ_cb,
    const Q4DfProposeArgs *__restrict__ args,
    const uint32_t       *__restrict__ cand_ids,
    const float          *__restrict__ cand_vals,
    const float          *__restrict__ sel_proj,
    uint32_t             *__restrict__ out_tokens,
    float                *__restrict__ out_confs,
    uint32_t              batch_w,
    uint32_t              top_k,
    uint32_t              vocab_size
) {
    __shared__ float    s_wp[256];
    __shared__ float    s_raw[Q4_DFLASH_TOPK];
    __shared__ float    s_gumbel[Q4_DFLASH_TOPK];
    __shared__ uint32_t s_cids[Q4_DFLASH_TOPK];
    __shared__ uint32_t s_parent;

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t K = (top_k <= Q4_DFLASH_TOPK) ? top_k : Q4_DFLASH_TOPK;
    const float temp = args->slot_temp[b];
    const float top_p = args->slot_top_p[b];
    const float min_p = args->slot_min_p[b];
    const uint32_t sl_tk = args->slot_top_k[b];
    const uint64_t seed = args->slot_seed[b];
    const uint64_t pos0 = (uint64_t)args->slot_pos0[b];
    const bool sampled = (temp > 0.0f && isfinite(temp));
    const float inv_temp = sampled ? (1.0f / fmaxf(temp, 1e-6f)) : 1.0f;

    if (pred_cb == nullptr || succ_cb == nullptr) {
        if (tid < batch_w) {
            const uint32_t row = b * batch_w + tid;
            out_tokens[row] = cand_ids[(size_t)row * top_k];
            out_confs[row] = 0.5f;
        }
        return;
    }

    uint32_t parent = args->anchors[b];
    for (uint32_t d = 0u; d < batch_w; ++d) {
        const uint32_t row = b * batch_w + d;
        const uint64_t key_base = sampled ? q4_sampling_key_base(seed, pos0 + (uint64_t)d) : 0ULL;
        s_wp[tid] = (parent < vocab_size)
            ? (q4_bf16_to_f32(pred_cb[(size_t)parent * 256u + tid]) * sel_proj[(size_t)row * 256u + tid])
            : 0.0f;
        __syncthreads();

        for (uint32_t k = wave; k < K; k += 8u) {
            const uint32_t tok = cand_ids[(size_t)row * top_k + k];
            float prod = 0.0f;
            if (tok < vocab_size) {
                const uint4 rv = *reinterpret_cast<const uint4 *>(succ_cb + (size_t)tok * 256u + lane * 8u);
                const float4 w0 = *reinterpret_cast<const float4 *>(s_wp + lane * 8u);
                const float4 w1 = *reinterpret_cast<const float4 *>(s_wp + lane * 8u + 4u);
                prod = fmaf(w0.x, __uint_as_float(rv.x << 16u), prod);
                prod = fmaf(w0.y, __uint_as_float(rv.x & 0xFFFF0000u), prod);
                prod = fmaf(w0.z, __uint_as_float(rv.y << 16u), prod);
                prod = fmaf(w0.w, __uint_as_float(rv.y & 0xFFFF0000u), prod);
                prod = fmaf(w1.x, __uint_as_float(rv.z << 16u), prod);
                prod = fmaf(w1.y, __uint_as_float(rv.z & 0xFFFF0000u), prod);
                prod = fmaf(w1.z, __uint_as_float(rv.w << 16u), prod);
                prod = fmaf(w1.w, __uint_as_float(rv.w & 0xFFFF0000u), prod);
            }
            const float edge = q4_wave_sum(prod);
            if (lane == 0u) {
                s_raw[k] = cand_vals[(size_t)row * top_k + k] + edge;
                s_cids[k] = tok;
                s_gumbel[k] = sampled ? q4_gumbel_keyed(key_base, tok) : 0.0f;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t ord[Q4_DFLASH_TOPK];
            for (uint32_t i = 0u; i < K; ++i) ord[i] = i;
            /* Sort candidate indices descending by raw score (K <= 16). */
            for (uint32_t i = 1u; i < K; ++i) {
                const uint32_t cur = ord[i];
                const float rv = s_raw[cur];
                uint32_t j = i;
                while (j > 0u && s_raw[ord[j - 1u]] < rv) {
                    ord[j] = ord[j - 1u];
                    --j;
                }
                ord[j] = cur;
            }
            uint32_t best_tok = s_cids[ord[0]];
            float conf = 1.0f;
            if (!sampled || K <= 1u) {
                const float top0 = s_raw[ord[0]];
                float sum_exp = 0.0f;
                for (uint32_t i = 0u; i < K; ++i) sum_exp += __expf(s_raw[ord[i]] - top0);
                conf = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            } else {
                /* Exact (top_k, min_p, top_p) nucleus matching rk-scheduler sampler.rs, then keyed Gumbel-Max! */
                const uint32_t k_lim = (sl_tk > 0u && sl_tk < K) ? sl_tk : K;
                const float r0 = s_raw[ord[0]];
                const bool use_minp = (min_p > 0.0f && isfinite(min_p));
                float ws[Q4_DFLASH_TOPK];
                float wsum = 0.0f;
                uint32_t kept = 0u;
                for (uint32_t i = 0u; i < k_lim; ++i) {
                    const float diff = s_raw[ord[i]] - r0;
                    if (i > 0u && use_minp && expf(diff) < min_p) break;
                    const float w = expf(diff * inv_temp);
                    ws[i] = w;
                    wsum += w;
                    kept = i + 1u;
                }
                uint32_t nuc = 1u;
                if (kept > 1u && wsum > 0.0f && isfinite(wsum)) {
                    const float inv_w = 1.0f / wsum;
                    const float cp = (top_p > 0.0f && top_p < 1.0f && isfinite(top_p)) ? top_p : 1.0f;
                    float csum = 0.0f;
                    nuc = 0u;
                    for (uint32_t i = 0u; i < kept; ++i) {
                        csum += ws[i] * inv_w;
                        ++nuc;
                        if (csum >= cp) break;
                    }
                    if (nuc < 1u) nuc = 1u;
                }
                if (nuc == 1u) {
                    best_tok = s_cids[ord[0]];
                    conf = 1.0f;
                } else {
                    float sc_n[Q4_DFLASH_TOPK];
                    float best_sc = -1e30f;
                    for (uint32_t i = 0u; i < nuc; ++i) {
                        const uint32_t idx = ord[i];
                        const float sc = s_raw[idx] * inv_temp + 0.7f * s_gumbel[idx];
                        sc_n[i] = sc;
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_tok = s_cids[idx];
                        }
                    }
                    float sum_exp = 0.0f;
                    for (uint32_t i = 0u; i < nuc; ++i) sum_exp += expf(sc_n[i] - best_sc);
                    conf = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                }
            }
            out_tokens[row] = best_tok;
            out_confs[row] = conf;
            s_parent = best_tok;
        }
        __syncthreads();
        parent = s_parent;
    }
}

/* Fused branch-1 dyn_conv + residual update + next RMSNorm (+ optional W32 INT8 pre-quant; D=2048). */
__global__ void __launch_bounds__(256) q4_df_dyn_conv_rms_kernel(
    const uint16_t *__restrict__ x,
    const uint16_t *__restrict__ dyn,
    const uint16_t *__restrict__ base_k,
    uint16_t       *__restrict__ h_inout,
    const float    *__restrict__ next_w,
    uint16_t       *__restrict__ out_xn,
    uint32_t        D,
    uint32_t        group_size,
    uint32_t        block_rows,
    float           eps,
    uint32_t        drop_anchor,
    int8_t         *__restrict__ out_xq = nullptr,
    float          *__restrict__ out_xsc = nullptr
) {
    __shared__ float smem[8];
    const uint32_t t = blockIdx.x;
    const uint32_t c0 = threadIdx.x * 8u;
    const uint32_t groups = D / group_size;
    const uint32_t g = c0 / group_size;

    const uint16_t *dr = dyn + (size_t)t * 4u * groups;
    const float d0 = q4_bf16_to_f32(dr[(size_t)2u * groups + g]);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(base_k + (size_t)2u * D + c0);
    const uint4 rx0 = *reinterpret_cast<const uint4 *>(x + (size_t)t * D + c0);
    const uint4 rr  = *reinterpret_cast<const uint4 *>(h_inout + (size_t)t * D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);
    const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);

    const uint32_t local_r = t % block_rows;
    if (local_r >= 1u) {
        const float d1 = q4_bf16_to_f32(dr[(size_t)3u * groups + g]);
        const uint4 rb1 = *reinterpret_cast<const uint4 *>(base_k + (size_t)3u * D + c0);
        const uint4 rx1 = *reinterpret_cast<const uint4 *>(x + (size_t)(t - 1u) * D + c0);
        const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
        const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
    }
    uint16_t yh[8];
    float vf[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t b = q4_f32_to_bf16(acc[j] + q4_bf16_to_f32(rp[j]));
        yh[j] = b;
        vf[j] = q4_bf16_to_f32(b);
        ss = fmaf(vf[j], vf[j], ss);
    }
    *reinterpret_cast<uint4 *>(h_inout + (size_t)t * D + c0) = *reinterpret_cast<const uint4 *>(yh);
    if (drop_anchor && local_r == 0u) return;

    const float inv = rsqrtf(q4_block_sum(ss, smem) / (float)D + eps);
    const float4 w0 = *reinterpret_cast<const float4 *>(next_w + c0);
    const float4 w1 = *reinterpret_cast<const float4 *>(next_w + c0 + 4u);
    uint16_t yo[8];
    yo[0] = q4_f32_to_bf16((vf[0] * inv) * w0.x); yo[1] = q4_f32_to_bf16((vf[1] * inv) * w0.y);
    yo[2] = q4_f32_to_bf16((vf[2] * inv) * w0.z); yo[3] = q4_f32_to_bf16((vf[3] * inv) * w0.w);
    yo[4] = q4_f32_to_bf16((vf[4] * inv) * w1.x); yo[5] = q4_f32_to_bf16((vf[5] * inv) * w1.y);
    yo[6] = q4_f32_to_bf16((vf[6] * inv) * w1.z); yo[7] = q4_f32_to_bf16((vf[7] * inv) * w1.w);
    const uint32_t out_r = drop_anchor ? ((t / block_rows) * (block_rows - 1u) + (local_r - 1u)) : t;
    *reinterpret_cast<uint4 *>(out_xn + (size_t)out_r * D + c0) = *reinterpret_cast<const uint4 *>(yo);
    if (out_xq != nullptr) q4_df_emit_w32_i8(yo, out_r, D, out_xq, out_xsc);
}

/* Joint Q (16 heads) + K (2 heads) RMSNorm + RoPE (0 LDS, 0 barriers, exp2f + sincosf). */
__global__ void __launch_bounds__(256) q4_df_qk_rope_joint_kernel(
    const uint16_t *__restrict__ q_src,
    const uint16_t *__restrict__ k_src,
    const float    *__restrict__ q_norm,
    const float    *__restrict__ k_norm,
    const uint32_t *__restrict__ pos,
    float          *__restrict__ q_out,
    float          *__restrict__ k_out,
    uint32_t        rows,
    float           neg_log2_theta,
    float           eps
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t g = blockIdx.x * 8u + wave;
    const uint32_t nq = rows * 16u;
    const uint32_t total = rows * 18u;
    if (g >= total) return;

    const bool is_k = (g >= nq);
    const uint32_t idx = is_k ? (g - nq) : g;
    const uint32_t r = is_k ? (idx >> 1u) : (idx >> 4u);
    const uint16_t *sp = (is_k ? k_src : q_src) + (size_t)idx * 128u;
    const float *nw = is_k ? k_norm : q_norm;
    float *dp = (is_k ? k_out : q_out) + (size_t)idx * 128u;

    const uint32_t d0 = lane, d1 = lane + 64u, d2 = lane + 32u, d3 = lane + 96u;
    const float v0 = q4_bf16_to_f32(sp[d0]), v1 = q4_bf16_to_f32(sp[d1]);
    const float v2 = q4_bf16_to_f32(sp[d2]), v3 = q4_bf16_to_f32(sp[d3]);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    const float inv = rsqrtf(q4_wave_sum(ss) * (1.0f / 128.0f) + eps);
    const float n0 = q4_round_bf16(v0 * inv * nw[d0]), n1 = q4_round_bf16(v1 * inv * nw[d1]);
    const float n2 = q4_round_bf16(v2 * inv * nw[d2]), n3 = q4_round_bf16(v3 * inv * nw[d3]);

    const float fp = (float)pos[r];
    float s0, c0, s1, c1;
    sincosf(fp * exp2f(neg_log2_theta * ((float)lane * (1.0f / 64.0f))), &s0, &c0);
    sincosf(fp * exp2f(neg_log2_theta * ((float)(lane + 32u) * (1.0f / 64.0f))), &s1, &c1);
    dp[d0] = fmaf(n0, c0, -n1 * s0);
    dp[d1] = fmaf(n0, s0,  n1 * c0);
    dp[d2] = fmaf(n2, c1, -n3 * s1);
    dp[d3] = fmaf(n2, s1,  n3 * c1);
}

/* GQA K/V-sharing DFlash2 attention (QH_PER_WG in {2, 4, 8}: 2x/4x/8x fewer KV HBM reads + __expf). */
template <int QH_PER_WG>
__global__ void __launch_bounds__(256) q4_df_attn_gqa_kernel(
    const float           *__restrict__ q_f32,
    const float           *__restrict__ blk_k_f32,
    const uint16_t        *__restrict__ blk_v_bf16,
    const Q4DfProposeArgs *__restrict__ args,
    size_t                 layer_kv_elems,
    uint16_t              *__restrict__ out_bf16,
    uint32_t               block_rows,
    uint32_t               win,
    uint32_t               is_causal
) {
    constexpr int KV_SPLITS = 8 / QH_PER_WG;
    union DfAttnSm {
        struct { uint64_t k[8][32], v[8][32]; } kv;
        struct { float mx[8], ls[8], ov[8][128]; } red;
    };
    __shared__ DfAttnSm sm;

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int q_loc = wave & (QH_PER_WG - 1);
    const int ks = wave / QH_PER_WG;
    const uint32_t qh = blockIdx.x * (uint32_t)QH_PER_WG + (uint32_t)q_loc;
    const uint32_t r = blockIdx.y;
    const uint32_t slot_b = blockIdx.z;
    if (r >= block_rows || qh >= 16u) return;

    const size_t r_base = (size_t)slot_b * block_rows;
    const uint32_t ctx_len = args->kv_lens[slot_b];
    const uint32_t kvh = qh >> 3u;
    const float scale = 0.08838834764831845f;
    const float4 qv = reinterpret_cast<const float4 *>(q_f32 + ((r_base + r) * 16u + qh) * 128u)[lane];
    float ov[4] = {0.f, 0.f, 0.f, 0.f};
    float mx = -INFINITY, lsum = 0.0f;

    const uint32_t end_pos = ctx_len + r;
    uint32_t ctx_start = (end_pos >= win) ? (end_pos + 1u - win) : 0u;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    const uint16_t *kr = args->k_cache[slot_b] + layer_kv_elems + (size_t)kvh * win * 128u;
    const uint16_t *vr = args->v_cache[slot_b] + layer_kv_elems + (size_t)kvh * win * 128u;

    for (uint32_t t0 = ctx_start; t0 < ctx_len; t0 += 8u) {
        const uint32_t tc = t0 + (uint32_t)wave;
        if (tc < ctx_len) {
            const uint32_t rp = tc % win;
            sm.kv.k[wave][lane] = reinterpret_cast<const uint64_t *>(kr + (size_t)rp * 128u)[lane];
            sm.kv.v[wave][lane] = reinterpret_cast<const uint64_t *>(vr + (size_t)rp * 128u)[lane];
        }
        __syncthreads();
        const uint32_t n_tile = (ctx_len - t0 < 8u) ? (ctx_len - t0) : 8u;
        for (uint32_t i = (uint32_t)ks; i < n_tile; i += (uint32_t)KV_SPLITS) {
            const uint64_t pk = sm.kv.k[i][lane];
            const uint64_t pv = sm.kv.v[i][lane];
            const float dot = fmaf(qv.w, q4_bf16_to_f32((uint16_t)(pk >> 48u)),
                              fmaf(qv.z, q4_bf16_to_f32((uint16_t)((pk >> 32u) & 0xFFFFu)),
                              fmaf(qv.y, q4_bf16_to_f32((uint16_t)((pk >> 16u) & 0xFFFFu)),
                                   qv.x * q4_bf16_to_f32((uint16_t)(pk & 0xFFFFu)))));
            const float sc = q4_wave_sum(dot) * scale;
            const float nmx = fmaxf(mx, sc);
            const float p = __expf(sc - nmx);
            const float a = (lsum > 0.0f) ? __expf(mx - nmx) : 0.0f;
            lsum = fmaf(lsum, a, p);
            ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
            ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
            ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
            ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
            mx = nmx;
        }
        __syncthreads();
    }

    const uint32_t blk_lim = is_causal ? (r + 1u) : block_rows;
    for (uint32_t b = (uint32_t)ks; b < blk_lim; b += (uint32_t)KV_SPLITS) {
        const float4 kf = reinterpret_cast<const float4 *>(blk_k_f32 + ((r_base + b) * 2u + kvh) * 128u)[lane];
        const uint64_t pv = reinterpret_cast<const uint64_t *>(blk_v_bf16 + ((r_base + b) * 2u + kvh) * 128u)[lane];
        const float dot = fmaf(qv.w, kf.w, fmaf(qv.z, kf.z, fmaf(qv.y, kf.y, qv.x * kf.x)));
        const float sc = q4_wave_sum(dot) * scale;
        const float nmx = fmaxf(mx, sc);
        const float p = __expf(sc - nmx);
        const float a = (lsum > 0.0f) ? __expf(mx - nmx) : 0.0f;
        lsum = fmaf(lsum, a, p);
        ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
        ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
        ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
        ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
        mx = nmx;
    }

    if constexpr (KV_SPLITS == 1) {
        const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        const uint64_t pk = (uint64_t)q4_f32_to_bf16(ov[0] * inv)
                          | ((uint64_t)q4_f32_to_bf16(ov[1] * inv) << 16u)
                          | ((uint64_t)q4_f32_to_bf16(ov[2] * inv) << 32u)
                          | ((uint64_t)q4_f32_to_bf16(ov[3] * inv) << 48u);
        reinterpret_cast<uint64_t *>(out_bf16 + ((r_base + r) * 16u + qh) * 128u)[lane] = pk;
    } else {
        if (lane == 0) { sm.red.mx[wave] = mx; sm.red.ls[wave] = lsum; }
        *reinterpret_cast<float4 *>(sm.red.ov[wave] + lane * 4) = make_float4(ov[0], ov[1], ov[2], ov[3]);
        __syncthreads();
        if (ks == 0) {
            float gmx = sm.red.mx[q_loc];
#pragma unroll
            for (int k = 1; k < KV_SPLITS; ++k) gmx = fmaxf(gmx, sm.red.mx[k * QH_PER_WG + q_loc]);
            float gls = 0.0f, go[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < KV_SPLITS; ++k) {
                const int w = k * QH_PER_WG + q_loc;
                if (sm.red.ls[w] > 0.0f) {
                    const float sc = __expf(sm.red.mx[w] - gmx);
                    gls = fmaf(sm.red.ls[w], sc, gls);
                    const float4 vo = *reinterpret_cast<const float4 *>(sm.red.ov[w] + lane * 4);
                    go[0] = fmaf(vo.x, sc, go[0]); go[1] = fmaf(vo.y, sc, go[1]);
                    go[2] = fmaf(vo.z, sc, go[2]); go[3] = fmaf(vo.w, sc, go[3]);
                }
            }
            const float inv = (gls > 0.0f) ? (1.0f / gls) : 0.0f;
            const uint64_t pk = (uint64_t)q4_f32_to_bf16(go[0] * inv)
                              | ((uint64_t)q4_f32_to_bf16(go[1] * inv) << 16u)
                              | ((uint64_t)q4_f32_to_bf16(go[2] * inv) << 32u)
                              | ((uint64_t)q4_f32_to_bf16(go[3] * inv) << 48u);
            reinterpret_cast<uint64_t *>(out_bf16 + ((r_base + r) * 16u + qh) * 128u)[lane] = pk;
        }
    }
}

#endif /* Q4_HIP_DFLASH_BATCH_HPP */
