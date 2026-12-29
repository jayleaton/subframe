/*
 * q4_hip_attn.hpp — Qwen4-35B-A3B Hybrid Attention kernels on RDNA4 (gfx1201):
 *   1. GDN (Gated DeltaNet Linear Attention):
 *      - Fused causal conv1d + silu + Q/K RMSNorm + gate/beta prep
 *      - Wave32 recurrent delta-rule with per-row replay snapshots for zero-copy verify/commit
 *      - Gated RMSNorm output (direct norm.weight * sigmoid/silu(z))
 *   2. QSA (Full / Indexed Sparse Attention):
 *      - QK RMSNorm + partial NeoX RoPE (rotary=64, theta=1e7) + device-pos KV write
 *      - Indexer block pooling (ratio=4) + ReLU block scoring + top-512 block selection
 *      - Split-KV online-softmax GQA attention + sigmoid output gating
 */
#ifndef Q4_HIP_ATTN_HPP
#define Q4_HIP_ATTN_HPP

#include "q4_hip_common.hpp"

/* ========================================================================= */
/* 1. Gated DeltaNet (GDN) Kernels                                           */
/* ========================================================================= */

/* Causal 4-tap depthwise conv1d + silu over [rows, ch] with 3-row state update. */
__global__ void __launch_bounds__(256) q4_gdn_conv_kernel(
    const uint16_t *__restrict__ qkv_in,    /* [rows, ch] BF16 */
    const float    *__restrict__ conv_w,    /* [ch, 4] F32 */
    uint16_t       *__restrict__ conv_state,/* [3, ch] BF16 (read & optionally updated) */
    uint16_t       *__restrict__ conv_replay,/* [rows, 3, ch] BF16 nullable (verify replay) */
    float          *__restrict__ q_out,     /* [rows, kw] F32 */
    float          *__restrict__ k_out,     /* [rows, kw] F32 */
    float          *__restrict__ v_out,     /* [rows, vw] F32 */
    uint32_t        rows,
    uint32_t        kw,
    uint32_t        vw
) {
    const uint32_t ch = 2u * kw + vw;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;

    float w0 = conv_w[(size_t)c * 4u + 0u];
    float w1 = conv_w[(size_t)c * 4u + 1u];
    float w2 = conv_w[(size_t)c * 4u + 2u];
    float w3 = conv_w[(size_t)c * 4u + 3u];

    float s0 = q4_bf16_to_f32(conv_state[0u * ch + c]);
    float s1 = q4_bf16_to_f32(conv_state[1u * ch + c]);
    float s2 = q4_bf16_to_f32(conv_state[2u * ch + c]);

    for (uint32_t r = 0u; r < rows; ++r) {
        float x = q4_bf16_to_f32(qkv_in[(size_t)r * ch + c]);
        float y = q4_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        if (c < kw) q_out[(size_t)r * kw + c] = y;
        else if (c < 2u * kw) k_out[(size_t)r * kw + (c - kw)] = y;
        else v_out[(size_t)r * vw + (c - 2u * kw)] = y;

        s0 = s1; s1 = s2; s2 = x;
        if (conv_replay != nullptr) {
            uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
            rs[0u * ch + c] = q4_f32_to_bf16(s0);
            rs[1u * ch + c] = q4_f32_to_bf16(s1);
            rs[2u * ch + c] = q4_f32_to_bf16(s2);
        }
    }
    conv_state[0u * ch + c] = q4_f32_to_bf16(s0);
    conv_state[1u * ch + c] = q4_f32_to_bf16(s1);
    conv_state[2u * ch + c] = q4_f32_to_bf16(s2);
}

/* L2/RMS normalize Q (scaled by 1/sqrt(dk)) and K (unit norm) per head (dk = 128). */
__global__ void __launch_bounds__(256) q4_gdn_qk_norm_kernel(
    float   *__restrict__ q,
    float   *__restrict__ k,
    uint32_t rows,
    uint32_t k_heads,
    uint32_t dk,
    float    eps
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t g = blockIdx.x * 8u + (uint32_t)wave;
    if (g >= rows * k_heads) return;

    float *qp = q + (size_t)g * dk;
    float *kp = k + (size_t)g * dk;
    float qv[4], kv[4];
    float sq = 0.0f, sk = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        qv[j] = qp[d]; kv[j] = kp[d];
        sq = fmaf(qv[j], qv[j], sq);
        sk = fmaf(kv[j], kv[j], sk);
    }
    sq = q4_wave_sum(sq);
    sk = q4_wave_sum(sk);
    const float inv_q = rsqrtf(sq + eps) * rsqrtf((float)dk);
    const float inv_k = rsqrtf(sk + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        qp[d] = qv[j] * inv_q;
        kp[d] = kv[j] * inv_k;
    }
}

/* Compute GDN decay gate = exp(-exp(a_log) * softplus(a + dt_bias)) and beta = sigmoid(b). */
__global__ void __launch_bounds__(256) q4_gdn_gate_beta_kernel(
    const uint16_t *__restrict__ a_bf16,
    const uint16_t *__restrict__ b_bf16,
    const float    *__restrict__ a_log,
    const float    *__restrict__ dt_bias,
    float          *__restrict__ gate_out,
    float          *__restrict__ beta_out,
    uint32_t        rows,
    uint32_t        v_heads
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * v_heads) return;
    const uint32_t h = (uint32_t)(i % v_heads);
    beta_out[i] = q4_sigmoid(q4_bf16_to_f32(b_bf16[i]));
    float xa = q4_bf16_to_f32(a_bf16[i]) + dt_bias[h];
    float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
    gate_out[i] = expf(-expf(a_log[h]) * sp);
}

/*
 * Tiled Wave32 GDN Recurrence (DK=128, DV=128, 4 value rows per block = 128 threads).
 * Stages STEPS=8 timesteps of Q/K/gate/beta into LDS so all 4 value-row waves share Q & K!
 * Optionally writes per-step state snapshots into `replay_states` for zero-copy VERIFY_REPLAY.
 */
__global__ void __launch_bounds__(128) q4_gdn_recur_kernel(
    const float *__restrict__ q,             /* [rows, k_heads, 128] */
    const float *__restrict__ k,             /* [rows, k_heads, 128] */
    const float *__restrict__ v,             /* [rows, v_heads, 128] */
    const float *__restrict__ gate,          /* [rows, v_heads] */
    const float *__restrict__ beta,          /* [rows, v_heads] */
    float       *__restrict__ state,         /* [v_heads, 128, 128] F32 */
    float       *__restrict__ replay_states, /* [rows, v_heads, 128, 128] F32 nullable */
    float       *__restrict__ y_out,         /* [rows, v_heads, 128] F32 */
    uint32_t     rows,
    uint32_t     k_heads,
    uint32_t     v_heads
) {
    constexpr int STEPS = 8;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5; /* 0..3 value rows */
    const uint32_t dv_row = blockIdx.x * 4u + (uint32_t)wave;
    const uint32_t vh = blockIdx.y;
    if (dv_row >= 128u || vh >= v_heads) return;
    const uint32_t kh = vh / (v_heads / k_heads);

    __shared__ float sk[STEPS][128];
    __shared__ float sq[STEPS][128];
    __shared__ float sg[STEPS];
    __shared__ float sb[STEPS];

    using f32x4 = float __attribute__((ext_vector_type(4)));
    const size_t state_stride = (size_t)v_heads * 128u * 128u;
    const size_t s_off = ((size_t)vh * 128u + dv_row) * 128u;
    f32x4 *sp = reinterpret_cast<f32x4 *>(state + s_off);
    f32x4 sv = sp[lane];

    for (uint32_t t0 = 0u; t0 < rows; t0 += (uint32_t)STEPS) {
        const uint32_t tn = (rows - t0 < (uint32_t)STEPS) ? (rows - t0) : (uint32_t)STEPS;
        for (uint32_t dt = 0u; dt < tn; ++dt) {
            uint32_t t = t0 + dt;
            uint32_t d = threadIdx.x;
            sk[dt][d] = k[((size_t)t * k_heads + kh) * 128u + d];
            sq[dt][d] = q[((size_t)t * k_heads + kh) * 128u + d];
            if (threadIdx.x == 0) {
                sg[dt] = gate[(size_t)t * v_heads + vh];
                sb[dt] = beta[(size_t)t * v_heads + vh];
            }
        }
        __syncthreads();

        for (uint32_t dt = 0u; dt < tn; ++dt) {
            const uint32_t t = t0 + dt;
            const float g = sg[dt];
            const float b = sb[dt];
            const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[dt])[lane];
            const f32x4 qv = reinterpret_cast<const f32x4 *>(sq[dt])[lane];
            sv *= g;
            float pred = fmaf(sv[3], kv[3], fmaf(sv[2], kv[2], fmaf(sv[1], kv[1], sv[0] * kv[0])));
            pred = q4_wave_sum(pred);
            const float vt = v[((size_t)t * v_heads + vh) * 128u + dv_row];
            const float delta = (vt - pred) * b;
            sv[0] = fmaf(kv[0], delta, sv[0]);
            sv[1] = fmaf(kv[1], delta, sv[1]);
            sv[2] = fmaf(kv[2], delta, sv[2]);
            sv[3] = fmaf(kv[3], delta, sv[3]);
            float out = fmaf(sv[3], qv[3], fmaf(sv[2], qv[2], fmaf(sv[1], qv[1], sv[0] * qv[0])));
            out = q4_wave_sum(out);
            if (lane == 0) y_out[((size_t)t * v_heads + vh) * 128u + dv_row] = out;

            if (replay_states != nullptr) {
                reinterpret_cast<f32x4 *>(replay_states + (size_t)t * state_stride + s_off)[lane] = sv;
            }
        }
        __syncthreads();
    }

    sp[lane] = sv;
}

/* Gated RMSNorm on GDN output: out = rmsnorm(y, direct_w) * gate(z) -> BF16 (+ optional per-32-K INT8). */
template <int WAVES>
__global__ void __launch_bounds__(WAVES * 32) q4_gdn_gnorm_out_kernel(
    const float    *__restrict__ y_f32,    /* [rows * v_heads, 128] */
    const float    *__restrict__ norm_w,   /* [128] F32 (direct, NOT +1) */
    const uint16_t *__restrict__ z_bf16,   /* [rows * v_heads, 128] */
    uint16_t       *__restrict__ out_bf16, /* [rows * v_heads, 128] */
    int8_t         *__restrict__ out_q,    /* optional [rows * v_heads, 128] int8 */
    float          *__restrict__ out_sc,   /* optional [rows * v_heads, 4] f32 */
    uint32_t        total_heads,
    uint32_t        use_silu,
    float           eps
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t g = blockIdx.x * (uint32_t)WAVES + (uint32_t)wave;
    if (g >= total_heads) return;

    const size_t base = (size_t)g * 128u;
    float yv[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        yv[j] = y_f32[base + d];
        ss = fmaf(yv[j], yv[j], ss);
    }
    const float rinv = rsqrtf(q4_wave_sum(ss) / 128.0f + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        float z = q4_bf16_to_f32(z_bf16[base + d]);
        float gate = use_silu ? q4_silu(z) : q4_sigmoid(z);
        float v = (yv[j] * rinv * norm_w[d]) * gate;
        const uint16_t bf = q4_f32_to_bf16(v);
        out_bf16[base + d] = bf;
        if (out_q != nullptr) {
            const float vf = q4_bf16_to_f32(bf);
            float amax = fabsf(vf);
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            out_q[base + d] = (int8_t)__float2int_rn(fminf(fmaxf(vf * inv, -127.0f), 127.0f));
            if (lane == 0) out_sc[(size_t)g * 4u + (uint32_t)j] = amax * (1.0f / 127.0f);
        }
    }
}

/* ========================================================================= */
/* 2. QSA (Full / Indexed Sparse Attention) Kernels                          */
/* ========================================================================= */

/* QK RMSNorm (centred 1+w already baked in weight) + partial NeoX RoPE (rotary=64). */
__global__ void __launch_bounds__(256) q4_qk_rope_kernel(
    const uint16_t *__restrict__ src,     /* [rows, s_row] BF16 */
    size_t          s_row,
    uint32_t        s_head,
    const float    *__restrict__ weight,  /* [head_dim] F32 */
    const uint32_t *__restrict__ pos,     /* [rows] */
    float          *__restrict__ q_out,   /* [rows, heads, head_dim] F32 nullable */
    uint16_t       *__restrict__ kv_cache,/* [heads, cap, head_dim] BF16 nullable */
    uint32_t        rows,
    uint32_t        heads,
    uint32_t        head_dim,
    uint32_t        rotary,
    uint32_t        cap,
    float           theta,
    float           eps
) {
    __shared__ float s_row_v[8][256];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t g = blockIdx.x * 8u + (uint32_t)wave;
    if (g >= rows * heads) return;
    const uint32_t r = g / heads;
    const uint32_t h = g % heads;
    const size_t at = (size_t)r * s_row + (size_t)h * s_head;

    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        v[j] = (d < head_dim) ? q4_bf16_to_f32(src[at + d]) : 0.0f;
        if (d < head_dim) ss = fmaf(v[j], v[j], ss);
    }
    const float inv = rsqrtf(q4_wave_sum(ss) / (float)head_dim + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        if (d < head_dim) s_row_v[wave][d] = q4_round_bf16(v[j] * inv * weight[d]);
    }
    __builtin_amdgcn_wave_barrier();

    const uint32_t p = pos[r];
    const uint32_t half = rotary >> 1u;
    const size_t cache_off = ((size_t)h * cap + p) * head_dim;
    const size_t q_off = (size_t)g * head_dim;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        if (d >= head_dim) continue;
        float y = s_row_v[wave][d];
        if (d < rotary) {
            uint32_t f = (d < half) ? d : (d - half);
            float freq = 1.0f / powf(theta, (float)f / (float)half);
            float ang = (float)p * freq;
            float c = cosf(ang), s = sinf(ang);
            y = (d < half)
                ? (s_row_v[wave][f] * c - s_row_v[wave][f + half] * s)
                : (s_row_v[wave][f] * s + s_row_v[wave][f + half] * c);
        }
        y = q4_round_bf16(y);
        if (q_out != nullptr) q_out[q_off + d] = y;
        if (kv_cache != nullptr) kv_cache[cache_off + d] = q4_f32_to_bf16(y);
    }
}

/* Write V cache [rows, kv_heads, head_dim] BF16 at device positions pos[r]. */
__global__ void __launch_bounds__(256) q4_kv_write_v_kernel(
    const uint16_t *__restrict__ v_in,
    const uint32_t *__restrict__ pos,
    uint16_t       *__restrict__ v_cache,
    uint32_t        rows,
    uint32_t        kv_heads,
    uint32_t        head_dim,
    uint32_t        cap
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * kv_heads * head_dim;
    if (i >= total) return;
    const uint32_t d = (uint32_t)(i % head_dim);
    const uint32_t h = (uint32_t)((i / head_dim) % kv_heads);
    const uint32_t r = (uint32_t)(i / ((size_t)kv_heads * head_dim));
    v_cache[((size_t)h * cap + pos[r]) * head_dim + d] = v_in[i];
}

/* Write raw indexer keys [rows, idx_dim] and pool completed 4-token blocks into pooled cache. */
__global__ void __launch_bounds__(128) q4_idx_write_pool_kernel(
    const uint16_t *__restrict__ idx_qkv,   /* [rows, (idx_heads+1)*128] BF16 */
    const uint32_t *__restrict__ pos,       /* [rows] */
    const float    *__restrict__ ik_norm,   /* [128] F32 */
    uint16_t       *__restrict__ raw_cache, /* [cap, 128] BF16 */
    uint16_t       *__restrict__ pool_cache,/* [cap/4, 128] BF16 */
    uint32_t        rows,
    uint32_t        idx_heads,
    uint32_t        rotary,
    float           theta,
    float           eps
) {
    __shared__ float s_norm[128];
    const uint32_t r = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (r >= rows || d >= 128u) return;

    const uint32_t width = (idx_heads + 1u) * 128u;
    const uint32_t p = pos[r];
    raw_cache[(size_t)(p & (Q4_IDX_RAW_RING - 1u)) * 128u + d] = idx_qkv[(size_t)r * width + (size_t)idx_heads * 128u + d];
    __syncthreads();

    /* If this token completes a 4-token block (p % 4 == 3), pool blocks b = p / 4 */
    if ((p & 3u) != 3u) return;
    const uint32_t b = p >> 2u;
    float mean = 0.0f;
    for (uint32_t k = 0u; k < 4u; ++k) {
        mean += q4_bf16_to_f32(raw_cache[(size_t)((b * 4u + k) & (Q4_IDX_RAW_RING - 1u)) * 128u + d]);
    }
    float x = q4_round_bf16(mean * 0.25f);
    __shared__ float smem[4];
    float ss = q4_wave_sum(x * x);
    if ((d & 31u) == 0u) smem[d >> 5u] = ss;
    __syncthreads();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float rinv = rsqrtf(tot / 128.0f + eps);
    s_norm[d] = q4_round_bf16(x * rinv * ik_norm[d]);
    __syncthreads();

    float y = s_norm[d];
    const uint32_t half = rotary >> 1u;
    if (d < rotary) {
        uint32_t f = (d < half) ? d : (d - half);
        float freq = 1.0f / powf(theta, (float)f / (float)half);
        float ang = (float)(b * 4u) * freq;
        float c = cosf(ang), s = sinf(ang);
        y = (d < half)
            ? (s_norm[f] * c - s_norm[f + half] * s)
            : (s_norm[f] * s + s_norm[f + half] * c);
    }
    pool_cache[(size_t)b * 128u + d] = q4_f32_to_bf16(y);
}

/*
 * Split-KV Online-Softmax Causal GQA Attention (head_dim=256, wave32 per Q head x split).
 * Handles dense attention for pos < 2048 and sparse-indexed attention via optional block_ids.
 */
__global__ void __launch_bounds__(128) q4_qsa_split_partial_kernel(
    const float    *__restrict__ q_f32,     /* [rows, q_heads, 256] */
    const uint16_t *__restrict__ k_cache,   /* [kv_heads, cap, 256] BF16 */
    const uint16_t *__restrict__ v_cache,   /* [kv_heads, cap, 256] BF16 */
    const uint32_t *__restrict__ pos,       /* [rows] */
    float          *__restrict__ part_o,    /* [rows, q_heads, n_splits, 256] */
    float          *__restrict__ part_ml,   /* [rows, q_heads, n_splits, 2] (max, sum) */
    uint32_t        rows,
    uint32_t        q_heads,
    uint32_t        kv_heads,
    uint32_t        cap,
    uint32_t        n_splits,
    float           scale
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t qh = blockIdx.x * 4u + (uint32_t)wave;
    const uint32_t r = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    if (r >= rows || qh >= q_heads) return;

    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t end_t = pos[r] + 1u;
    const uint32_t chunk = (end_t + n_splits - 1u) / n_splits;
    const uint32_t t0 = sp * chunk;
    const uint32_t t1 = (t0 + chunk < end_t) ? (t0 + chunk) : end_t;

    const size_t slot = ((size_t)r * q_heads + qh) * n_splits + sp;
    if (t0 >= t1) {
        if (lane == 0) {
            part_ml[slot * 2u + 0u] = -INFINITY;
            part_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    const float *qp = q_f32 + ((size_t)r * q_heads + qh) * 256u;
    float qv[8], ov[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = qp[lane + j * 32];
        ov[j] = 0.0f;
    }

    const uint16_t *kb = k_cache + (size_t)kvh * cap * 256u;
    const uint16_t *vb = v_cache + (size_t)kvh * cap * 256u;
    float mx = -INFINITY, lsum = 0.0f;

    for (uint32_t t = t0; t < t1; ++t) {
        const uint16_t *kt = kb + (size_t)t * 256u;
        const uint16_t *vt = vb + (size_t)t * 256u;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = fmaf(qv[j], q4_bf16_to_f32(kt[lane + j * 32]), dot);
        }
        float sc = q4_wave_sum(dot) * scale;
        float nmx = fmaxf(mx, sc);
        float p = expf(sc - nmx);
        if (lsum == 0.0f) {
            lsum = p;
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = p * q4_bf16_to_f32(vt[lane + j * 32]);
        } else {
            float alpha = expf(mx - nmx);
            lsum = fmaf(lsum, alpha, p);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ov[j] = fmaf(p, q4_bf16_to_f32(vt[lane + j * 32]), ov[j] * alpha);
            }
        }
        mx = nmx;
    }

    if (lane == 0) {
        part_ml[slot * 2u + 0u] = mx;
        part_ml[slot * 2u + 1u] = lsum;
    }
    float *po = part_o + slot * 256u;
#pragma unroll
    for (int j = 0; j < 8; ++j) po[lane + j * 32] = ov[j];
}

/* Reduce split-KV attention partials + apply sigmoid output gate from q_proj! */
__global__ void __launch_bounds__(256) q4_qsa_reduce_gate_kernel(
    const float    *__restrict__ part_o,   /* [rows, q_heads, n_splits, 256] */
    const float    *__restrict__ part_ml,  /* [rows, q_heads, n_splits, 2] */
    const uint16_t *__restrict__ qg_bf16,  /* [rows, q_heads, 2 * 256] (Q then gate) */
    uint16_t       *__restrict__ out_bf16, /* [rows, q_heads * 256] BF16 */
    uint32_t        rows,
    uint32_t        q_heads,
    uint32_t        n_splits
) {
    const uint32_t d = threadIdx.x; /* 0..255 */
    const uint32_t qh = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows || qh >= q_heads) return;

    const size_t base = ((size_t)r * q_heads + qh) * n_splits;
    float gmax = -INFINITY;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        float l = part_ml[(base + s) * 2u + 1u];
        if (l > 0.0f) gmax = fmaxf(gmax, part_ml[(base + s) * 2u + 0u]);
    }
    float acc = 0.0f, denom = 0.0f;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        float l = part_ml[(base + s) * 2u + 1u];
        if (l > 0.0f) {
            float w = expf(part_ml[(base + s) * 2u + 0u] - gmax);
            denom = fmaf(l, w, denom);
            acc = fmaf(part_o[(base + s) * 256u + d], w, acc);
        }
    }
    float val = (denom > 0.0f) ? (acc / denom) : 0.0f;
    /* Qwen4 QSA gate sits in second half [256..511] of each head's q_proj output */
    float g = q4_sigmoid(q4_bf16_to_f32(qg_bf16[((size_t)r * q_heads + qh) * 512u + 256u + d]));
    out_bf16[((size_t)r * q_heads + qh) * 256u + d] = q4_f32_to_bf16(val * g);
}

#endif /* Q4_HIP_ATTN_HPP */
