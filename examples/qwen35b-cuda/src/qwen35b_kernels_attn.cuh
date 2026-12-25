/*
 * qwen35b_kernels_attn.cuh — Gated DeltaNet (GDN) causal conv1d + fused
 * recurrent delta rule + RMSNormGated, and Full Attention + QSA Indexer +
 * partial RoPE + GQA online-softmax kernels.
 */
#ifndef QWEN35B_KERNELS_ATTN_CUH
#define QWEN35B_KERNELS_ATTN_CUH

#include "qwen35b_kernels_math.cuh"

#define QWEN_QSA_BUDGET_GROUPS 512u
#define QWEN_QSA_COMP_RATIO    4u

/* GDN causal depthwise conv1d (k=4, state_len=3) + SiLU (decode, graph-safe). */
__global__ void k_gdn_conv_silu_decode(
    __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ conv_w,
    __nv_bfloat16 *__restrict__ conv_pool,
    const QwenStepMeta *__restrict__ meta,
    uint32_t gdn_idx,
    uint32_t num_gdn_layers,
    uint32_t conv_dim
) {
    uint32_t b = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= meta->num_slots || c >= conv_dim) return;
    uint32_t slot = meta->slot_ids[b];
    __nv_bfloat16 *st = conv_pool + ((size_t)slot * num_gdn_layers + gdn_idx) * 3u * conv_dim;
    size_t qoff = (size_t)b * conv_dim + c;
    float x = q_bf16_to_f32(qkv[qoff]);
    float s0 = q_bf16_to_f32(st[0u * conv_dim + c]);
    float s1 = q_bf16_to_f32(st[1u * conv_dim + c]);
    float s2 = q_bf16_to_f32(st[2u * conv_dim + c]);
    float acc = s0 * q_bf16_to_f32(conv_w[(size_t)c * 4u + 0u])
              + s1 * q_bf16_to_f32(conv_w[(size_t)c * 4u + 1u])
              + s2 * q_bf16_to_f32(conv_w[(size_t)c * 4u + 2u])
              + x  * q_bf16_to_f32(conv_w[(size_t)c * 4u + 3u]);
    st[0u * conv_dim + c] = st[1u * conv_dim + c];
    st[1u * conv_dim + c] = st[2u * conv_dim + c];
    st[2u * conv_dim + c] = q_f32_to_bf16(x);
    qkv[qoff] = q_f32_to_bf16(q_silu(acc));
}

/* GDN causal depthwise conv1d + SiLU (single-slot prefill, T tokens). */
__global__ void k_gdn_conv_silu_prefill(
    __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ conv_w,
    __nv_bfloat16 *__restrict__ conv_slot,
    uint32_t T,
    uint32_t conv_dim
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float w0 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 0u]);
    float w1 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 1u]);
    float w2 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 2u]);
    float w3 = q_bf16_to_f32(conv_w[(size_t)c * 4u + 3u]);
    float s0 = q_bf16_to_f32(conv_slot[0u * conv_dim + c]);
    float s1 = q_bf16_to_f32(conv_slot[1u * conv_dim + c]);
    float s2 = q_bf16_to_f32(conv_slot[2u * conv_dim + c]);
    for (uint32_t t = 0u; t < T; ++t) {
        size_t qoff = (size_t)t * conv_dim + c;
        float x = q_bf16_to_f32(qkv[qoff]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        qkv[qoff] = q_f32_to_bf16(q_silu(acc));
    }
    conv_slot[0u * conv_dim + c] = q_f32_to_bf16(s0);
    conv_slot[1u * conv_dim + c] = q_f32_to_bf16(s1);
    conv_slot[2u * conv_dim + c] = q_f32_to_bf16(s2);
}

/* Fused GDN L2-norm(q,k) + recurrent delta rule + RMSNormGated (plain w, sigmoid(z)). */
__device__ __forceinline__ void gdn_step_single_head(
    const __nv_bfloat16 *qkv_row,
    const __nv_bfloat16 *z_row,
    float b_val,
    float a_val,
    float a_log,
    float dt_bias,
    const float *norm_w,
    float *S,
    __nv_bfloat16 *out_row,
    uint32_t hv,
    uint32_t key_dim,
    float eps,
    float *s_q,
    float *s_k,
    float *s_red
) {
    uint32_t v = threadIdx.x;
    uint32_t hk = hv >> 1;
    float qv = q_bf16_to_f32(qkv_row[(size_t)hk * 128u + v]);
    float kv = q_bf16_to_f32(qkv_row[(size_t)key_dim + (size_t)hk * 128u + v]);
    float vv = q_bf16_to_f32(qkv_row[(size_t)(2u * key_dim) + (size_t)hv * 128u + v]);

    float q_sq = q_block_sum(qv * qv, s_red);
    float q_inv = rsqrtf(q_sq + eps) * rsqrtf(128.0f);
    float k_sq = q_block_sum(kv * kv, s_red);
    float k_inv = rsqrtf(k_sq + eps);
    s_q[v] = qv * q_inv;
    s_k[v] = kv * k_inv;
    __syncthreads();

    float beta = q_sigmoid(b_val);
    float x = a_val + dt_bias;
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    float decay = expf(-expf(a_log) * sp);

    float kv_mem = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) {
        kv_mem += (S[(size_t)k * 128u + v] * decay) * s_k[k];
    }
    float delta = (vv - kv_mem) * beta;
    float out_v = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) {
        float s_new = S[(size_t)k * 128u + v] * decay + s_k[k] * delta;
        S[(size_t)k * 128u + v] = s_new;
        out_v += s_new * s_q[k];
    }
    float o_sq = q_block_sum(out_v * out_v, s_red);
    float o_inv = rsqrtf(o_sq / 128.0f + eps);
    float z_v = q_bf16_to_f32(z_row[(size_t)hv * 128u + v]);
    out_row[(size_t)hv * 128u + v] = q_f32_to_bf16(norm_w[v] * (out_v * o_inv) * q_sigmoid(z_v));
}

__global__ void k_gdn_recurrence_decode(
    const __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ z,
    const __nv_bfloat16 *__restrict__ b_proj,
    const __nv_bfloat16 *__restrict__ a_proj,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const float *__restrict__ norm_w,
    float *__restrict__ ssm_pool,
    __nv_bfloat16 *__restrict__ out,
    const QwenStepMeta *__restrict__ meta,
    uint32_t gdn_idx,
    uint32_t num_gdn_layers,
    uint32_t num_v_heads,
    uint32_t key_dim,
    uint32_t conv_dim,
    float eps
) {
    uint32_t hv = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (hv >= num_v_heads || b >= meta->num_slots) return;
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[32];

    uint32_t slot = meta->slot_ids[b];
    float *S = ssm_pool + (((size_t)slot * num_gdn_layers + gdn_idx) * num_v_heads + hv) * 16384u;
    gdn_step_single_head(
        qkv + (size_t)b * conv_dim,
        z + (size_t)b * (num_v_heads * 128u),
        q_bf16_to_f32(b_proj[(size_t)b * num_v_heads + hv]),
        q_bf16_to_f32(a_proj[(size_t)b * num_v_heads + hv]),
        a_log[hv], dt_bias[hv], norm_w, S,
        out + (size_t)b * (num_v_heads * 128u),
        hv, key_dim, eps, s_q, s_k, s_red
    );
}

__global__ void k_gdn_recurrence_prefill(
    const __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ z,
    const __nv_bfloat16 *__restrict__ b_proj,
    const __nv_bfloat16 *__restrict__ a_proj,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const float *__restrict__ norm_w,
    float *__restrict__ ssm_layer_slot,
    __nv_bfloat16 *__restrict__ out,
    uint32_t T,
    uint32_t num_v_heads,
    uint32_t key_dim,
    uint32_t conv_dim,
    float eps
) {
    uint32_t hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[32];

    float *S = ssm_layer_slot + (size_t)hv * 16384u;
    for (uint32_t t = 0u; t < T; ++t) {
        gdn_step_single_head(
            qkv + (size_t)t * conv_dim,
            z + (size_t)t * (num_v_heads * 128u),
            q_bf16_to_f32(b_proj[(size_t)t * num_v_heads + hv]),
            q_bf16_to_f32(a_proj[(size_t)t * num_v_heads + hv]),
            a_log[hv], dt_bias[hv], norm_w, S,
            out + (size_t)t * (num_v_heads * 128u),
            hv, key_dim, eps, s_q, s_k, s_red
        );
        __syncthreads();
    }
}

/* Partial RoPE helper for rotate_half on [0..rotary_dim-1] of a vector in shared memory. */
__device__ __forceinline__ void apply_partial_rope_smem(
    float *vec,
    uint32_t pos,
    uint32_t rotary_dim,
    float rope_theta
) {
    uint32_t half = rotary_dim >> 1;
    if (threadIdx.x < half) {
        float freq = 1.0f / powf(rope_theta, (float)(2u * threadIdx.x) / (float)rotary_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = vec[threadIdx.x];
        float x1 = vec[threadIdx.x + half];
        vec[threadIdx.x] = x0 * c - x1 * s;
        vec[threadIdx.x + half] = x1 * c + x0 * s;
    }
    __syncthreads();
}

/* Prepare Full-Attn Q, gate, K/V cache write, and QSA Indexer Q + raw/compressed K. */
__global__ void k_full_attn_prep(
    const __nv_bfloat16 *__restrict__ q_gate,
    const __nv_bfloat16 *__restrict__ k_raw,
    const __nv_bfloat16 *__restrict__ v_raw,
    const __nv_bfloat16 *__restrict__ idx_qk,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const __nv_bfloat16 *__restrict__ idx_qn_w,
    const __nv_bfloat16 *__restrict__ idx_kn_w,
    __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ gate_out,
    __nv_bfloat16 *__restrict__ idx_q_out,
    __nv_bfloat16 *__restrict__ kv_k_pool,
    __nv_bfloat16 *__restrict__ kv_v_pool,
    __nv_bfloat16 *__restrict__ idx_kr_pool,
    __nv_bfloat16 *__restrict__ idx_kc_pool,
    const QwenStepMeta *__restrict__ opt_meta,
    uint32_t fixed_slot,
    uint32_t fixed_pos0,
    uint32_t T,
    uint32_t fa_idx,
    uint32_t num_fa_layers,
    uint32_t max_seq_len,
    float eps,
    float rope_theta
) {
    /* Grid.x: 0..15 = Q heads, 16..17 = KV heads, 18..21 = idx Q heads, 22 = idx K + compress. */
    uint32_t kind = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (t >= T) return;
    uint32_t slot = (opt_meta != NULL) ? opt_meta->slot_ids[t] : fixed_slot;
    uint32_t pos = (opt_meta != NULL) ? opt_meta->pos[t] : (fixed_pos0 + t);
    if (pos >= max_seq_len) return;

    __shared__ float s_vec[256];
    __shared__ float s_red[32];

    if (kind < 16u) {
        uint32_t h = kind;
        const __nv_bfloat16 *src_q = q_gate + ((size_t)t * 16u + h) * 512u;
        const __nv_bfloat16 *src_g = src_q + 256u;
        float v0 = q_bf16_to_f32(src_q[threadIdx.x]);
        float v1 = q_bf16_to_f32(src_q[threadIdx.x + 128u]);
        float inv = rsqrtf(q_block_sum(v0 * v0 + v1 * v1, s_red) / 256.0f + eps);
        s_vec[threadIdx.x] = v0 * inv * (1.0f + q_bf16_to_f32(q_norm_w[threadIdx.x]));
        s_vec[threadIdx.x + 128u] = v1 * inv * (1.0f + q_bf16_to_f32(q_norm_w[threadIdx.x + 128u]));
        __syncthreads();
        apply_partial_rope_smem(s_vec, pos, 64u, rope_theta);
        __nv_bfloat16 *dq = q_out + ((size_t)t * 16u + h) * 256u;
        __nv_bfloat16 *dg = gate_out + ((size_t)t * 16u + h) * 256u;
        dq[threadIdx.x] = q_f32_to_bf16(s_vec[threadIdx.x]);
        dq[threadIdx.x + 128u] = q_f32_to_bf16(s_vec[threadIdx.x + 128u]);
        dg[threadIdx.x] = src_g[threadIdx.x];
        dg[threadIdx.x + 128u] = src_g[threadIdx.x + 128u];
    } else if (kind < 18u) {
        uint32_t h = kind - 16u;
        const __nv_bfloat16 *sk = k_raw + ((size_t)t * 2u + h) * 256u;
        const __nv_bfloat16 *sv = v_raw + ((size_t)t * 2u + h) * 256u;
        float v0 = q_bf16_to_f32(sk[threadIdx.x]);
        float v1 = q_bf16_to_f32(sk[threadIdx.x + 128u]);
        float inv = rsqrtf(q_block_sum(v0 * v0 + v1 * v1, s_red) / 256.0f + eps);
        s_vec[threadIdx.x] = v0 * inv * (1.0f + q_bf16_to_f32(k_norm_w[threadIdx.x]));
        s_vec[threadIdx.x + 128u] = v1 * inv * (1.0f + q_bf16_to_f32(k_norm_w[threadIdx.x + 128u]));
        __syncthreads();
        apply_partial_rope_smem(s_vec, pos, 64u, rope_theta);
        size_t kv_off = ((((size_t)slot * num_fa_layers + fa_idx) * 2u + h) * max_seq_len + pos) * 256u;
        kv_k_pool[kv_off + threadIdx.x] = q_f32_to_bf16(s_vec[threadIdx.x]);
        kv_k_pool[kv_off + threadIdx.x + 128u] = q_f32_to_bf16(s_vec[threadIdx.x + 128u]);
        kv_v_pool[kv_off + threadIdx.x] = sv[threadIdx.x];
        kv_v_pool[kv_off + threadIdx.x + 128u] = sv[threadIdx.x + 128u];
    } else if (kind < 22u) {
        uint32_t h = kind - 18u;
        const __nv_bfloat16 *sq = idx_qk + (size_t)t * 640u + (size_t)h * 128u;
        float v = q_bf16_to_f32(sq[threadIdx.x]);
        float inv = rsqrtf(q_block_sum(v * v, s_red) / 128.0f + eps);
        s_vec[threadIdx.x] = v * inv * (1.0f + q_bf16_to_f32(idx_qn_w[threadIdx.x]));
        __syncthreads();
        apply_partial_rope_smem(s_vec, pos, 64u, rope_theta);
        idx_q_out[((size_t)t * 4u + h) * 128u + threadIdx.x] = q_f32_to_bf16(s_vec[threadIdx.x]);
    } else {
        size_t kr_base = ((size_t)slot * num_fa_layers + fa_idx) * max_seq_len * 128u;
        idx_kr_pool[kr_base + (size_t)pos * 128u + threadIdx.x] =
            idx_qk[(size_t)t * 640u + 512u + threadIdx.x];
        __syncthreads();
        /* In decode (T=1/slot) or at end of group, compress completed group immediately. */
        if (opt_meta != NULL && ((pos + 1u) & 3u) == 0u) {
            uint32_t g = pos >> 2;
            uint32_t g0 = g << 2;
            float mean = 0.25f * (
                q_bf16_to_f32(idx_kr_pool[kr_base + (size_t)(g0 + 0u) * 128u + threadIdx.x]) +
                q_bf16_to_f32(idx_kr_pool[kr_base + (size_t)(g0 + 1u) * 128u + threadIdx.x]) +
                q_bf16_to_f32(idx_kr_pool[kr_base + (size_t)(g0 + 2u) * 128u + threadIdx.x]) +
                q_bf16_to_f32(idx_kr_pool[kr_base + (size_t)(g0 + 3u) * 128u + threadIdx.x])
            );
            float mv = q_bf16_to_f32(q_f32_to_bf16(mean));
            float inv = rsqrtf(q_block_sum(mv * mv, s_red) / 128.0f + eps);
            s_vec[threadIdx.x] = mv * inv * (1.0f + q_bf16_to_f32(idx_kn_w[threadIdx.x]));
            __syncthreads();
            apply_partial_rope_smem(s_vec, g0, 64u, rope_theta);
            size_t kc_base = ((size_t)slot * num_fa_layers + fa_idx) * (max_seq_len >> 2) * 128u;
            idx_kc_pool[kc_base + (size_t)g * 128u + threadIdx.x] = q_f32_to_bf16(s_vec[threadIdx.x]);
        }
    }
}

/* Compress newly completed QSA groups after prefill raw-K writes. */
__global__ void k_qsa_compress_groups_prefill(
    const __nv_bfloat16 *__restrict__ idx_kr_slot,
    const __nv_bfloat16 *__restrict__ idx_kn_w,
    __nv_bfloat16 *__restrict__ idx_kc_slot,
    uint32_t g_start,
    uint32_t g_count,
    float eps,
    float rope_theta
) {
    uint32_t g = g_start + blockIdx.x;
    if (blockIdx.x >= g_count) return;
    __shared__ float s_vec[128];
    __shared__ float s_red[32];
    uint32_t g0 = g << 2;
    float mean = 0.25f * (
        q_bf16_to_f32(idx_kr_slot[(size_t)(g0 + 0u) * 128u + threadIdx.x]) +
        q_bf16_to_f32(idx_kr_slot[(size_t)(g0 + 1u) * 128u + threadIdx.x]) +
        q_bf16_to_f32(idx_kr_slot[(size_t)(g0 + 2u) * 128u + threadIdx.x]) +
        q_bf16_to_f32(idx_kr_slot[(size_t)(g0 + 3u) * 128u + threadIdx.x])
    );
    float mv = q_bf16_to_f32(q_f32_to_bf16(mean));
    float inv = rsqrtf(q_block_sum(mv * mv, s_red) / 128.0f + eps);
    s_vec[threadIdx.x] = mv * inv * (1.0f + q_bf16_to_f32(idx_kn_w[threadIdx.x]));
    __syncthreads();
    apply_partial_rope_smem(s_vec, g0, 64u, rope_theta);
    idx_kc_slot[(size_t)g * 128u + threadIdx.x] = q_f32_to_bf16(s_vec[threadIdx.x]);
}

/* Score compressed groups and select top-512 groups when complete_groups > 512. */
__global__ void k_qsa_select_groups(
    const __nv_bfloat16 *__restrict__ idx_q,
    const __nv_bfloat16 *__restrict__ idx_kc_pool,
    float *__restrict__ score_scratch,
    uint32_t *__restrict__ sel_groups,
    const QwenStepMeta *__restrict__ opt_meta,
    uint32_t fixed_slot,
    uint32_t fixed_pos0,
    uint32_t T,
    uint32_t fa_idx,
    uint32_t num_fa_layers,
    uint32_t max_seq_len
) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    uint32_t slot = (opt_meta != NULL) ? opt_meta->slot_ids[t] : fixed_slot;
    uint32_t kv_len = ((opt_meta != NULL) ? opt_meta->pos[t] : (fixed_pos0 + t)) + 1u;
    uint32_t n_groups = kv_len >> 2;
    if (n_groups <= QWEN_QSA_BUDGET_GROUPS) return;

    __shared__ float s_q[4 * 128];
    __shared__ float smax[128];
    __shared__ uint32_t sarg[128];

    const __nv_bfloat16 *qr = idx_q + (size_t)t * 512u;
    for (uint32_t i = threadIdx.x; i < 512u; i += blockDim.x) {
        s_q[i] = q_bf16_to_f32(qr[i]);
    }
    __syncthreads();

    uint32_t max_groups = max_seq_len >> 2;
    const __nv_bfloat16 *kc = idx_kc_pool + ((size_t)slot * num_fa_layers + fa_idx) * max_groups * 128u;
    float *scores = score_scratch + (size_t)t * max_groups;
    float scale = rsqrtf(128.0f);

    for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const __nv_bfloat16 *kg = kc + (size_t)g * 128u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t d = 0u; d < 128u; ++d) {
            float kv = q_bf16_to_f32(kg[d]);
            d0 += s_q[0u * 128u + d] * kv;
            d1 += s_q[1u * 128u + d] * kv;
            d2 += s_q[2u * 128u + d] * kv;
            d3 += s_q[3u * 128u + d] * kv;
        }
        scores[g] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * scale;
    }
    __syncthreads();

    uint32_t *dst = sel_groups + (size_t)t * QWEN_QSA_BUDGET_GROUPS;
    for (uint32_t r = 0u; r < QWEN_QSA_BUDGET_GROUPS; ++r) {
        float bv = -3.402823466e+38f;
        uint32_t bi = n_groups;
        for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
            float sc = scores[g];
            if (sc > bv || (sc == bv && g < bi)) {
                bv = sc;
                bi = g;
            }
        }
        smax[threadIdx.x] = bv;
        sarg[threadIdx.x] = bi;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (threadIdx.x < s) {
                float ov = smax[threadIdx.x + s];
                uint32_t oa = sarg[threadIdx.x + s];
                if (ov > smax[threadIdx.x] || (ov == smax[threadIdx.x] && oa < sarg[threadIdx.x])) {
                    smax[threadIdx.x] = ov;
                    sarg[threadIdx.x] = oa;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            uint32_t win = sarg[0];
            dst[r] = win;
            scores[win] = -3.402823466e+38f;
        }
        __syncthreads();
    }
}

/* Online-softmax GQA attention (16 Q / 2 KV, head_dim=256) + sigmoid(gate). Grid=(16, T), Block=128. */
__global__ void k_gqa_attn_gated(
    const __nv_bfloat16 *__restrict__ q_in,
    const __nv_bfloat16 *__restrict__ gate_in,
    const __nv_bfloat16 *__restrict__ kv_k_pool,
    const __nv_bfloat16 *__restrict__ kv_v_pool,
    const uint32_t *__restrict__ sel_groups,
    __nv_bfloat16 *__restrict__ out,
    const QwenStepMeta *__restrict__ opt_meta,
    uint32_t fixed_slot,
    uint32_t fixed_pos0,
    uint32_t T,
    uint32_t fa_idx,
    uint32_t num_fa_layers,
    uint32_t max_seq_len
) {
    uint32_t qh = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (qh >= 16u || t >= T) return;
    uint32_t slot = (opt_meta != NULL) ? opt_meta->slot_ids[t] : fixed_slot;
    uint32_t kv_len = ((opt_meta != NULL) ? opt_meta->pos[t] : (fixed_pos0 + t)) + 1u;
    uint32_t kvh = qh >> 3;
    uint32_t d0 = threadIdx.x;
    uint32_t d1 = threadIdx.x + 128u;
    __shared__ float s_red[32];

    const __nv_bfloat16 *qr = q_in + ((size_t)t * 16u + qh) * 256u;
    float q0 = q_bf16_to_f32(qr[d0]);
    float q1 = q_bf16_to_f32(qr[d1]);
    size_t kv_base = (((size_t)slot * num_fa_layers + fa_idx) * 2u + kvh) * max_seq_len * 256u;
    const __nv_bfloat16 *kp = kv_k_pool + kv_base;
    const __nv_bfloat16 *vp = kv_v_pool + kv_base;

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float scale = 1.0f / 16.0f;

    uint32_t n_groups = kv_len >> 2;
    bool sparse = (n_groups > QWEN_QSA_BUDGET_GROUPS);
    uint32_t tail_len = kv_len - (n_groups << 2);
    uint32_t total_steps = sparse ? (QWEN_QSA_BUDGET_GROUPS * 4u + tail_len) : kv_len;
    const uint32_t *sg = sel_groups + (size_t)t * QWEN_QSA_BUDGET_GROUPS;

    for (uint32_t idx = 0u; idx < total_steps; ++idx) {
        uint32_t pos = idx;
        if (sparse) {
            if (idx < QWEN_QSA_BUDGET_GROUPS * 4u) {
                pos = (sg[idx >> 2] << 2) + (idx & 3u);
            } else {
                pos = (n_groups << 2) + (idx - QWEN_QSA_BUDGET_GROUPS * 4u);
            }
        }
        const __nv_bfloat16 *krow = kp + (size_t)pos * 256u;
        const __nv_bfloat16 *vrow = vp + (size_t)pos * 256u;
        float dot = q0 * q_bf16_to_f32(krow[d0]) + q1 * q_bf16_to_f32(krow[d1]);
        float score = q_block_sum(dot, s_red) * scale;
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc0 = acc0 * alpha + p * q_bf16_to_f32(vrow[d0]);
        acc1 = acc1 * alpha + p * q_bf16_to_f32(vrow[d1]);
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const __nv_bfloat16 *gr = gate_in + ((size_t)t * 16u + qh) * 256u;
    __nv_bfloat16 *dst = out + ((size_t)t * 16u + qh) * 256u;
    dst[d0] = q_f32_to_bf16((acc0 * inv_l) * q_sigmoid(q_bf16_to_f32(gr[d0])));
    dst[d1] = q_f32_to_bf16((acc1 * inv_l) * q_sigmoid(q_bf16_to_f32(gr[d1])));
}

#endif /* QWEN35B_KERNELS_ATTN_CUH */
