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
    uint16_t *kv_ring = args->k_cache[b] + layer_kv_elems;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        uint32_t f = (d < 64u) ? d : (d - 64u);
        float ang = (float)p / powf(theta, (float)f / 64.0f);
        float c = cosf(ang), s = sinf(ang);
        float y = (d < 64u)
            ? (s_v[wave][f] * c - s_v[wave][f + 64u] * s)
            : (s_v[wave][f] * s + s_v[wave][f + 64u] * c);
        kv_ring[((size_t)h * win + ring_p) * 128u + d] = q4_f32_to_bf16(y);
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

/* In-graph GPU bigram chain decode: 8 waves score all K<=16 candidates in parallel (1 barrier/step!). */
__global__ void __launch_bounds__(256) q4_df_bigram_decode_kernel(
    const uint16_t *__restrict__ pred_cb,
    const uint16_t *__restrict__ succ_cb,
    const uint32_t *__restrict__ anchors,
    const uint32_t *__restrict__ cand_ids,
    const float    *__restrict__ cand_vals,
    const float    *__restrict__ sel_proj,
    uint32_t       *__restrict__ out_tokens,
    float          *__restrict__ out_confs,
    uint32_t        batch_w,
    uint32_t        top_k,
    uint32_t        vocab_size
) {
    __shared__ float    s_wp[256];
    __shared__ float    s_scores[Q4_DFLASH_TOPK];
    __shared__ uint32_t s_parent;

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t K = (top_k <= Q4_DFLASH_TOPK) ? top_k : Q4_DFLASH_TOPK;

    if (pred_cb == nullptr || succ_cb == nullptr) {
        if (tid < batch_w) {
            const uint32_t row = b * batch_w + tid;
            out_tokens[row] = cand_ids[(size_t)row * top_k];
            out_confs[row] = 0.5f;
        }
        return;
    }

    uint32_t parent = anchors[b];
    for (uint32_t d = 0u; d < batch_w; ++d) {
        const uint32_t row = b * batch_w + d;
        s_wp[tid] = (parent < vocab_size)
            ? (q4_bf16_to_f32(pred_cb[(size_t)parent * 256u + tid]) * sel_proj[(size_t)row * 256u + tid])
            : 0.0f;
        __syncthreads();

        for (uint32_t k = wave; k < K; k += 8u) {
            const uint32_t tok = cand_ids[(size_t)row * top_k + k];
            float prod = 0.0f;
            if (tok < vocab_size) {
                const uint16_t *sc = succ_cb + (size_t)tok * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t idx = lane + j * 32u;
                    prod = fmaf(s_wp[idx], q4_bf16_to_f32(sc[idx]), prod);
                }
            }
            const float edge = q4_wave_sum(prod);
            if (lane == 0u) s_scores[k] = cand_vals[(size_t)row * top_k + k] + 0.6f * edge;
        }
        __syncthreads();

        if (tid == 0u) {
            float best_sc = -1e30f;
            uint32_t best_tok = cand_ids[(size_t)row * top_k];
            for (uint32_t k = 0u; k < K; ++k) {
                if (s_scores[k] > best_sc) { best_sc = s_scores[k]; best_tok = cand_ids[(size_t)row * top_k + k]; }
            }
            float sum_exp = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) sum_exp += expf(s_scores[k] - best_sc);
            out_tokens[row] = best_tok;
            out_confs[row] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            s_parent = best_tok;
        }
        __syncthreads();
        parent = s_parent;
    }
}

#endif /* Q4_HIP_DFLASH_BATCH_HPP */
