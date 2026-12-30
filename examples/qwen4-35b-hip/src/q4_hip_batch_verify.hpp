/*
 * q4_hip_batch_verify.hpp — Pass 19 Slot-Agnostic Batched Meta Kernels (M <= 64, C <= 8)
 * for Qwen4-35B-A3B on RDNA4 (gfx1201):
 *   - Q4SlotExecMeta / Q4SlotCommitMeta device structs updated via 1 tiny H2D DMA before
 *     HIP graph replay, making ALL decode & verify graphs completely slot-ID agnostic!
 *   - Single-launch batched PLE dilated conv, GDN conv+QKnorm, GDN verify/decode recurrence,
 *     QSA prep/pool/dense/sparse attention (vectorized uint4 + fdot2), logit gather, and
 *     multi-slot GDN/PLE verify commit.
 */
#ifndef Q4_HIP_BATCH_VERIFY_HPP
#define Q4_HIP_BATCH_VERIFY_HPP

#include "q4_hip_common.hpp"
#include "q4_slot_meta.h"
#include "q4_hip_exl3.hpp"
#include "q4_hip_qsa_idx.hpp"

/* 1. Single-launch batched PLE dilated causal conv (taps=4, dilation=3, tail=9) + tail update. */
template <int IS_VERIFY>
__global__ void __launch_bounds__(256) q4_ple_conv_meta_kernel(
    const uint16_t       *__restrict__ normed,
    const float          *__restrict__ weight,
    const uint16_t       *__restrict__ gated,
    uint16_t             *__restrict__ h,
    const Q4SlotExecMeta *__restrict__ meta,
    uint32_t              wide,
    uint32_t              max_verify
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= wide || b >= meta->num_slots) return;

    const uint32_t ro = meta->row_off[b];
    const uint32_t rc = meta->row_cnt[b];
    if (rc == 0u) return;

    const float w0 = weight[(size_t)c * 4u + 0u];
    const float w1 = weight[(size_t)c * 4u + 1u];
    const float w2 = weight[(size_t)c * 4u + 2u];
    const float w3 = weight[(size_t)c * 4u + 3u];

    uint16_t *ptail = meta->ple_tail[b];
    uint16_t *prep = (IS_VERIFY && rc <= max_verify) ? meta->ple_tail_rep[b] : nullptr;

    uint16_t t[9];
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) {
        t[k] = ptail[(size_t)k * wide + c];
        if (prep != nullptr) prep[(size_t)k * wide + c] = t[k];
    }

    for (uint32_t r = 0u; r < rc; ++r) {
        const size_t at = (size_t)(ro + r) * wide + c;
        const uint16_t xu = normed[at];
        if (prep != nullptr) prep[(size_t)(9u + r) * wide + c] = xu;
        const float acc = q4_bf16_to_f32(t[0]) * w0 + q4_bf16_to_f32(t[3]) * w1
                        + q4_bf16_to_f32(t[6]) * w2 + q4_bf16_to_f32(xu) * w3;
        const float res = q4_bf16_to_f32(gated[at]) + q4_round_bf16(q4_silu(q4_round_bf16(acc)));
        h[at] = q4_f32_to_bf16(q4_bf16_to_f32(h[at]) + q4_round_bf16(res));
        t[0] = t[1]; t[1] = t[2]; t[2] = t[3]; t[3] = t[4];
        t[4] = t[5]; t[5] = t[6]; t[6] = t[7]; t[7] = t[8]; t[8] = xu;
    }
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) ptail[(size_t)k * wide + c] = t[k];
}

/* 2. Single-launch batched GDN causal conv1d + silu + Q/K RMSNorm across num_slots. */
template <int IS_VERIFY>
__global__ void __launch_bounds__(128) q4_gdn_conv_qknorm_meta_kernel(
    const uint16_t       *__restrict__ qkv_in,
    const float          *__restrict__ conv_w,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                conv_l,
    uint32_t              max_verify,
    float                *__restrict__ q_out,
    float                *__restrict__ k_out,
    float                *__restrict__ v_out,
    uint32_t              k_heads,
    uint32_t              v_heads,
    float                 eps
) {
    __shared__ float smem[4];
    const uint32_t blk = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (b >= meta->num_slots) return;

    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const uint32_t ch = 2u * kw + vw;
    const uint32_t c = blk * 128u + tid;
    if (c >= ch) return;

    const uint32_t ro = meta->row_off[b];
    const uint32_t rc = meta->row_cnt[b];
    if (rc == 0u) return;

    uint16_t *conv_state = meta->gdn_conv[b] + conv_l;
    uint16_t *conv_replay = (IS_VERIFY && rc <= max_verify)
        ? (meta->gdn_conv_rep[b] + conv_l * max_verify) : nullptr;

    const float w0 = conv_w[(size_t)c * 4u + 0u], w1 = conv_w[(size_t)c * 4u + 1u];
    const float w2 = conv_w[(size_t)c * 4u + 2u], w3 = conv_w[(size_t)c * 4u + 3u];
    const uint16_t u_s0 = conv_state[0u * ch + c];
    const uint16_t u_s1 = conv_state[1u * ch + c];
    const uint16_t u_s2 = conv_state[2u * ch + c];
#ifndef Q4_ENABLE_TP2
    if (conv_replay != nullptr) {
        conv_replay[0u * ch + c] = u_s0;
        conv_replay[1u * ch + c] = u_s1;
        conv_replay[2u * ch + c] = u_s2;
    }
#endif
    float s0 = q4_bf16_to_f32(u_s0);
    float s1 = q4_bf16_to_f32(u_s1);
    float s2 = q4_bf16_to_f32(u_s2);
    const float inv_dk = rsqrtf(128.0f);

    for (uint32_t r = 0u; r < rc; ++r) {
        const uint32_t gr = ro + r;
        const uint16_t xu = qkv_in[(size_t)gr * ch + c];
#ifndef Q4_ENABLE_TP2
        if (conv_replay != nullptr) conv_replay[(size_t)(3u + r) * ch + c] = xu;
#endif
        const float x = q4_bf16_to_f32(xu);
        const float y = q4_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        if (blk < 2u * k_heads) {
            float ws = q4_wave_sum(y * y);
            if ((tid & 31u) == 0u) smem[tid >> 5u] = ws;
            __syncthreads();
            float ss = smem[0] + smem[1] + smem[2] + smem[3];
            float inv = rsqrtf(ss + eps);
            if (blk < k_heads) q_out[(size_t)gr * kw + c] = y * inv * inv_dk;
            else k_out[(size_t)gr * kw + (c - kw)] = y * inv;
            __syncthreads();
        } else {
            v_out[(size_t)gr * vw + (c - 2u * kw)] = y;
        }
        s0 = s1; s1 = s2; s2 = x;
#ifdef Q4_ENABLE_TP2
        if (conv_replay != nullptr) {
            uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
            rs[0u * ch + c] = q4_f32_to_bf16(s0);
            rs[1u * ch + c] = q4_f32_to_bf16(s1);
            rs[2u * ch + c] = q4_f32_to_bf16(s2);
        }
#endif
    }
    conv_state[0u * ch + c] = q4_f32_to_bf16(s0);
    conv_state[1u * ch + c] = q4_f32_to_bf16(s1);
    conv_state[2u * ch + c] = q4_f32_to_bf16(s2);
}

/* 3. Batched 2-row-per-wave GDN Verify Recurrence (grid = (16, v_heads, num_slots), zero state mutation). */
__global__ void __launch_bounds__(128) q4_gdn_recur_meta_verify_kernel(
    const float          *__restrict__ q,
    const float          *__restrict__ k,
    const float          *__restrict__ v,
    const float          *__restrict__ gate,
    const float          *__restrict__ beta,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                ssm_l,
    size_t                qkv_rep_l,
    float                *__restrict__ y_out,
    uint32_t              k_heads,
    uint32_t              v_heads
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t dv0 = blockIdx.x * 8u + (uint32_t)(wave * 2);
    const uint32_t vh = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (dv0 >= 128u || vh >= v_heads || b >= meta->num_slots) return;

    const uint32_t ro = meta->row_off[b];
    const uint32_t rc = meta->row_cnt[b];
    if (rc == 0u || rc > 8u) return;

    const uint32_t ratio = v_heads / k_heads;
    const uint32_t kh = vh / ratio;
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const size_t step_f = (size_t)(kw + vw + 2u * v_heads);
    float *state = meta->gdn_ssm[b] + ssm_l;
    float *qkv_replay_layer = meta->gdn_qkv_rep[b] + qkv_rep_l;

    __shared__ float sk[8][128];
    __shared__ float sq[8][128];
    __shared__ float sg[8];
    __shared__ float sb[8];

    using f32x4 = float __attribute__((ext_vector_type(4)));
    f32x4 *sp0 = reinterpret_cast<f32x4 *>(state + ((size_t)vh * 128u + dv0) * 128u);
    f32x4 sv0 = __builtin_nontemporal_load(sp0 + lane);
    f32x4 sv1 = __builtin_nontemporal_load(sp0 + 32u + lane);

    /* Fused lazy GDN SSM commit from previous verify step (0 extra 60MB/slot DRAM reads!). */
    const uint32_t prev_acc = meta->prev_gdn_acc[b];
    if (prev_acc > 0u) {
        const float *prev_rp_layer = meta->prev_gdn_qkv_rep[b] + qkv_rep_l;
        for (uint32_t t = 0u; t < prev_acc; ++t) {
            const float *rp = prev_rp_layer + (size_t)t * step_f;
            sk[t][threadIdx.x] = rp[(size_t)kh * 128u + threadIdx.x];
            if (threadIdx.x == 0u) {
                sg[t] = rp[kw + vw + vh];
                sb[t] = rp[kw + vw + v_heads + vh];
            }
        }
        __syncthreads();
        for (uint32_t t = 0u; t < prev_acc; ++t) {
            const float g = sg[t], bt = sb[t];
            const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[t])[lane];
            const float *rv = prev_rp_layer + (size_t)t * step_f + kw + (size_t)vh * 128u + dv0;
            const float vt0 = rv[0], vt1 = rv[1];
            sv0 *= g; sv1 *= g;
            float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
            float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
            const float d0 = (vt0 - p0) * bt, d1 = (vt1 - p1) * bt;
            sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
            sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
            sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
            sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
        }
        __builtin_nontemporal_store(sv0, sp0 + lane);
        __builtin_nontemporal_store(sv1, sp0 + 32u + lane);
        __syncthreads();
    }

    for (uint32_t t = 0u; t < rc; ++t) {
        const uint32_t gr = ro + t;
        const float kv_d = k[((size_t)gr * k_heads + kh) * 128u + threadIdx.x];
        const float qv_d = q[((size_t)gr * k_heads + kh) * 128u + threadIdx.x];
        sk[t][threadIdx.x] = kv_d;
        sq[t][threadIdx.x] = qv_d;
        if (threadIdx.x == 0u) {
            sg[t] = gate[(size_t)gr * v_heads + vh];
            sb[t] = beta[(size_t)gr * v_heads + vh];
        }
        if (blockIdx.x == 0u) {
            float *rp = qkv_replay_layer + (size_t)t * step_f;
            if ((vh % ratio) == 0u) rp[(size_t)kh * 128u + threadIdx.x] = kv_d;
            if (threadIdx.x == 0u) {
                rp[kw + vw + vh] = gate[(size_t)gr * v_heads + vh];
                rp[kw + vw + v_heads + vh] = beta[(size_t)gr * v_heads + vh];
            }
        }
    }
    __syncthreads();

    for (uint32_t t = 0u; t < rc; ++t) {
        const uint32_t gr = ro + t;
        const float g = sg[t], bt = sb[t];
        const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[t])[lane];
        const f32x4 qv = reinterpret_cast<const f32x4 *>(sq[t])[lane];
        const size_t vb = ((size_t)gr * v_heads + vh) * 128u + dv0;
        const float vt0 = v[vb], vt1 = v[vb + 1u];

        sv0 *= g; sv1 *= g;
        float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
        float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
        const float d0 = (vt0 - p0) * bt, d1 = (vt1 - p1) * bt;
        sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
        sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
        sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
        sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
        float o0 = q4_wave_sum(fmaf(sv0[3], qv[3], fmaf(sv0[2], qv[2], fmaf(sv0[1], qv[1], sv0[0] * qv[0]))));
        float o1 = q4_wave_sum(fmaf(sv1[3], qv[3], fmaf(sv1[2], qv[2], fmaf(sv1[1], qv[1], sv1[0] * qv[0]))));
        if (lane == 0) {
            y_out[vb] = o0; y_out[vb + 1u] = o1;
            float *rv = qkv_replay_layer + (size_t)t * step_f + kw + (size_t)vh * 128u + dv0;
            rv[0] = vt0; rv[1] = vt1;
        }
    }
}

/* 4. Batched 2-row-per-wave GDN Decode / Small-Prefill Recurrence (rc = 1..64, mutates ssm in place). */
__global__ void __launch_bounds__(128) q4_gdn_recur_meta_decode_kernel(
    const float          *__restrict__ q,
    const float          *__restrict__ k,
    const float          *__restrict__ v,
    const float          *__restrict__ gate,
    const float          *__restrict__ beta,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                ssm_l,
    float                *__restrict__ y_out,
    uint32_t              k_heads,
    uint32_t              v_heads
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t dv0 = blockIdx.x * 8u + (uint32_t)(wave * 2);
    const uint32_t vh = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (dv0 >= 128u || vh >= v_heads || b >= meta->num_slots) return;

    const uint32_t ro = meta->row_off[b];
    const uint32_t rc = meta->row_cnt[b];
    if (rc == 0u) return;
    const uint32_t kh = vh / (v_heads / k_heads);

    using f32x4 = float __attribute__((ext_vector_type(4)));
    float *state = meta->gdn_ssm[b] + ssm_l;
    f32x4 *sp0 = reinterpret_cast<f32x4 *>(state + ((size_t)vh * 128u + dv0) * 128u);
    f32x4 sv0 = __builtin_nontemporal_load(sp0 + lane);
    f32x4 sv1 = __builtin_nontemporal_load(sp0 + 32u + lane);

    if (rc == 1u) {
        const f32x4 kv = reinterpret_cast<const f32x4 *>(k + ((size_t)ro * k_heads + kh) * 128u)[lane];
        const f32x4 qv = reinterpret_cast<const f32x4 *>(q + ((size_t)ro * k_heads + kh) * 128u)[lane];
        const float g = gate[(size_t)ro * v_heads + vh];
        const float bt = beta[(size_t)ro * v_heads + vh];
        const size_t vb = ((size_t)ro * v_heads + vh) * 128u + dv0;
        const float vt0 = v[vb], vt1 = v[vb + 1u];

        sv0 *= g; sv1 *= g;
        float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
        float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
        const float d0 = (vt0 - p0) * bt, d1 = (vt1 - p1) * bt;
        sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
        sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
        sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
        sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
        __builtin_nontemporal_store(sv0, sp0 + lane);
        __builtin_nontemporal_store(sv1, sp0 + 32u + lane);
        float o0 = q4_wave_sum(fmaf(sv0[3], qv[3], fmaf(sv0[2], qv[2], fmaf(sv0[1], qv[1], sv0[0] * qv[0]))));
        float o1 = q4_wave_sum(fmaf(sv1[3], qv[3], fmaf(sv1[2], qv[2], fmaf(sv1[1], qv[1], sv1[0] * qv[0]))));
        if (lane == 0) { y_out[vb] = o0; y_out[vb + 1u] = o1; }
        return;
    }

    __shared__ float sk[8][128];
    __shared__ float sq[8][128];
    __shared__ float sg[8];
    __shared__ float sb[8];

    for (uint32_t t0 = 0u; t0 < rc; t0 += 8u) {
        const uint32_t tn = (rc - t0 < 8u) ? (rc - t0) : 8u;
        for (uint32_t dt = 0u; dt < tn; ++dt) {
            const uint32_t gr = ro + t0 + dt;
            sk[dt][threadIdx.x] = k[((size_t)gr * k_heads + kh) * 128u + threadIdx.x];
            sq[dt][threadIdx.x] = q[((size_t)gr * k_heads + kh) * 128u + threadIdx.x];
            if (threadIdx.x == 0u) {
                sg[dt] = gate[(size_t)gr * v_heads + vh];
                sb[dt] = beta[(size_t)gr * v_heads + vh];
            }
        }
        __syncthreads();
        for (uint32_t dt = 0u; dt < tn; ++dt) {
            const uint32_t gr = ro + t0 + dt;
            const float g = sg[dt], bt = sb[dt];
            const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[dt])[lane];
            const f32x4 qv = reinterpret_cast<const f32x4 *>(sq[dt])[lane];
            const size_t vb = ((size_t)gr * v_heads + vh) * 128u + dv0;
            const float vt0 = v[vb], vt1 = v[vb + 1u];

            sv0 *= g; sv1 *= g;
            float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
            float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
            const float d0 = (vt0 - p0) * bt, d1 = (vt1 - p1) * bt;
            sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
            sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
            sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
            sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
            float o0 = q4_wave_sum(fmaf(sv0[3], qv[3], fmaf(sv0[2], qv[2], fmaf(sv0[1], qv[1], sv0[0] * qv[0]))));
            float o1 = q4_wave_sum(fmaf(sv1[3], qv[3], fmaf(sv1[2], qv[2], fmaf(sv1[1], qv[1], sv1[0] * qv[0]))));
            if (lane == 0) { y_out[vb] = o0; y_out[vb + 1u] = o1; }
        }
        __syncthreads();
    }
    __builtin_nontemporal_store(sv0, sp0 + lane);
    __builtin_nontemporal_store(sv1, sp0 + 32u + lane);
}

/* 5. Single-launch batched GDN SSM verify commit across ALL slots x local GDN layers. */
__global__ void __launch_bounds__(128) q4_gdn_commit_batch_kernel(
    const Q4SlotCommitMeta *__restrict__ cm,
    uint32_t                k_heads,
    uint32_t                v_heads,
    uint32_t                max_verify,
    uint32_t                num_gdn_layers = 30u
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t dv0 = blockIdx.x * 8u + (uint32_t)(wave * 2);
    const uint32_t vh = blockIdx.y;
    const uint32_t b = blockIdx.z / num_gdn_layers;
    const uint32_t gl = blockIdx.z % num_gdn_layers;
    if (dv0 >= 128u || vh >= v_heads || b >= cm->num_slots) return;

    const uint32_t acc_steps = cm->acc[b];
    if (acc_steps == 0u || cm->gdn_ssm[b] == nullptr) return;

    const uint32_t kh = vh / (v_heads / k_heads);
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const size_t step_f = (size_t)(kw + vw + 2u * v_heads);
    const float *rp_layer = cm->gdn_qkv_rep[b] + (size_t)gl * max_verify * step_f;

    __shared__ float sk[8][128];
    __shared__ float sg[8];
    __shared__ float sb[8];
    for (uint32_t t = 0u; t < acc_steps; ++t) {
        const float *rp = rp_layer + (size_t)t * step_f;
        sk[t][threadIdx.x] = rp[(size_t)kh * 128u + threadIdx.x];
        if (threadIdx.x == 0u) {
            sg[t] = rp[kw + vw + vh];
            sb[t] = rp[kw + vw + v_heads + vh];
        }
    }
    __syncthreads();

    using f32x4 = float __attribute__((ext_vector_type(4)));
    f32x4 *sp0 = reinterpret_cast<f32x4 *>(
        cm->gdn_ssm[b] + (((size_t)gl * v_heads + vh) * 128u + dv0) * 128u
    );
    f32x4 sv0 = __builtin_nontemporal_load(sp0 + lane);
    f32x4 sv1 = __builtin_nontemporal_load(sp0 + 32u + lane);
    for (uint32_t t = 0u; t < acc_steps; ++t) {
        const float g = sg[t], bt = sb[t];
        const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[t])[lane];
        const float *rv = rp_layer + (size_t)t * step_f + kw + (size_t)vh * 128u + dv0;
        const float vt0 = rv[0], vt1 = rv[1];
        sv0 *= g; sv1 *= g;
        float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
        float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
        const float d0 = (vt0 - p0) * bt, d1 = (vt1 - p1) * bt;
        sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
        sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
        sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
        sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
    }
    __builtin_nontemporal_store(sv0, sp0 + lane);
    __builtin_nontemporal_store(sv1, sp0 + 32u + lane);
}

/* 10. Single-launch batched GDN conv + PLE tail commit/rollback across ALL slots (uint4 vectorized). */
__global__ void __launch_bounds__(256) q4_gdn_conv_ple_commit_batch_kernel(
    const Q4SlotCommitMeta *__restrict__ cm,
    uint32_t                conv_le_u4,
    uint32_t                ple_tail_u4,
    uint32_t                ple_row_u4,
    uint32_t                max_verify,
    uint32_t                num_gdn_layers = 30u
) {
    const uint32_t seg = blockIdx.x; /* 0..num_gdn_layers-1 = GDN conv, num_gdn_layers = PLE tail */
    const uint32_t b = blockIdx.z;
    if (b >= cm->num_slots) return;

    const uint32_t acc = cm->acc[b];
    const uint32_t rc = cm->replay_cnt[b];
    const uint32_t idx = blockIdx.y * 256u + threadIdx.x;

    if (seg < num_gdn_layers) {
        if (idx >= conv_le_u4 || cm->gdn_conv[b] == nullptr) return;
        uint4 *dst = reinterpret_cast<uint4 *>(cm->gdn_conv[b]) + (size_t)seg * conv_le_u4;
        if (acc == 0u) {
            if (!cm->has_snap[b]) return;
            const uint4 *src = reinterpret_cast<const uint4 *>(cm->gdn_conv_snap[b]) + (size_t)seg * conv_le_u4;
            dst[idx] = src[idx];
        } else if (acc < rc) {
#ifdef Q4_ENABLE_TP2
            const uint4 *src = reinterpret_cast<const uint4 *>(cm->gdn_conv_rep[b])
                             + ((size_t)seg * max_verify + (size_t)(acc - 1u)) * conv_le_u4;
#else
            const uint32_t conv_row_u4 = conv_le_u4 / 3u;
            const uint4 *src = reinterpret_cast<const uint4 *>(cm->gdn_conv_rep[b])
                             + (size_t)seg * max_verify * conv_le_u4 + (size_t)acc * conv_row_u4;
#endif
            dst[idx] = src[idx];
        }
        return;
    }

    if (idx >= ple_tail_u4 || cm->ple_tail[b] == nullptr) return;
    uint4 *dst = reinterpret_cast<uint4 *>(cm->ple_tail[b]);
    if (acc == 0u) {
        if (!cm->has_snap[b]) return;
        dst[idx] = reinterpret_cast<const uint4 *>(cm->ple_tail_snap[b])[idx];
    } else if (acc < rc) {
        dst[idx] = reinterpret_cast<const uint4 *>(cm->ple_tail_rep[b])[(size_t)acc * ple_row_u4 + idx];
    }
}

#endif /* Q4_HIP_BATCH_VERIFY_HPP */
