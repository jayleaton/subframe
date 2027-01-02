/*
 * q4_tp2_qsa_prep_fused.hpp — Single-launch fused QSA meta prep for decode/verify (M<=64):
 * combines Q/K RMSNorm+RoPE, V store, idx_raw + race-free inline idx_pool, pos metadata,
 * and sparse idx_q into 1 kernel launch (-20..-30 launches/iter).
 */
#ifndef Q4_TP2_QSA_PREP_FUSED_HPP
#define Q4_TP2_QSA_PREP_FUSED_HPP

__global__ void __launch_bounds__(256) q4_tp2_qsa_prep_meta_fused_k(
    const uint16_t *__restrict__ q_in, const uint16_t *__restrict__ k_in,
    const uint16_t *__restrict__ v_in, const uint16_t *__restrict__ idx_qkv,
    const float *__restrict__ q_norm, const float *__restrict__ k_norm,
    const float *__restrict__ iq_norm, const float *__restrict__ ik_norm,
    const uint32_t *__restrict__ pos, float *__restrict__ q_out, float *__restrict__ iq_out,
    const Q4SlotExecMeta *__restrict__ meta, size_t kv_l, size_t idx_rl, size_t idx_pl,
    int *__restrict__ complete, int *__restrict__ ends, int *__restrict__ count, int *__restrict__ sparse,
    uint32_t q_heads, uint32_t kv_heads, uint32_t idx_heads, uint32_t rotary, uint32_t cap,
    int is_sparse, float theta, float eps
) {
    __shared__ float s_v[256], smem[8];
    const uint32_t blk = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const uint32_t b = meta->slot_of_row[r];
    if (b >= meta->num_slots) {
        if (blk == q_heads + 2u * kv_heads && d == 0u) {
            complete[r] = 0; ends[r] = 0; sparse[r] = 0; count[r] = 0;
        }
        return;
    }
    const uint32_t p = pos[r], half = rotary >> 1u;

    if (blk < q_heads + kv_heads) {
        const bool is_q = (blk < q_heads);
        const uint32_t h = is_q ? blk : (blk - q_heads);
        const float x = is_q
            ? bf16_to_float(q_in[((size_t)r * q_heads + h) * 512u + d])
            : bf16_to_float(k_in[((size_t)r * kv_heads + h) * 256u + d]);
        const float w = is_q ? q_norm[d] : k_norm[d];
        const float ws = fn_wave_sum_dpp(x * x);
        if ((d & 31u) == 0u) smem[d >> 5u] = ws;
        __syncthreads();
        const float ss = (smem[0] + smem[1]) + (smem[2] + smem[3]) + (smem[4] + smem[5]) + (smem[6] + smem[7]);
        s_v[d] = bf16_to_float(float_to_bf16(x * rsqrtf(ss / 256.0f + eps) * w));
        __syncthreads();
        float y = s_v[d];
        if (d < rotary) {
            const uint32_t f = (d < half) ? d : (d - half);
            const float ang = (float)p * exp2f(-log2f(theta) * ((float)f / (float)half));
            float s, c; __sincosf(ang, &s, &c);
            y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
        }
        const uint16_t y16 = float_to_bf16(y);
        if (is_q) q_out[((size_t)r * q_heads + h) * 256u + d] = bf16_to_float(y16);
        else (meta->qsa_k[b] + kv_l)[((size_t)h * cap + p) * 256u + d] = y16;
        return;
    }
    if (blk < q_heads + 2u * kv_heads) {
        const uint32_t h = blk - (q_heads + kv_heads);
        (meta->qsa_v[b] + kv_l)[((size_t)h * cap + p) * 256u + d] = v_in[((size_t)r * kv_heads + h) * 256u + d];
        return;
    }
    const uint32_t width = (idx_heads + 1u) * 128u;
    if (blk == q_heads + 2u * kv_heads) {
        if (d == 0u) {
            const int en = (int)(p + 1u), nb = en >> 2;
            complete[r] = nb; ends[r] = en;
            const int sp = (is_sparse && nb > 512) ? 1 : 0;
            sparse[r] = sp;
            if (!sp) count[r] = en;
        }
        uint16_t *raw_cache = meta->qsa_idx_raw[b] + idx_rl;
        const size_t k_off = (size_t)idx_heads * 128u + d;
        if (d < 128u) raw_cache[(size_t)(p & 2047u) * 128u + d] = idx_qkv[(size_t)r * width + k_off];
        if ((p & 3u) != 3u) return;
        const uint32_t pb = p >> 2u, lr = meta->local_r_of_row[r];
        float x = 0.0f;
        if (d < 128u) {
            float mean = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t delta = 3u - k;
                const uint16_t raw = (delta <= lr)
                    ? idx_qkv[(size_t)(r - delta) * width + k_off]
                    : raw_cache[(size_t)((p - delta) & 2047u) * 128u + d];
                mean += bf16_to_float(raw);
            }
            x = bf16_to_float(float_to_bf16(mean * 0.25f));
        }
        const float ws = fn_wave_sum_dpp(x * x);
        if ((d & 31u) == 0u) smem[d >> 5u] = ws;
        __syncthreads();
        const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
        if (d < 128u) s_v[d] = bf16_to_float(float_to_bf16(x * rsqrtf(tot / 128.0f + eps) * ik_norm[d]));
        __syncthreads();
        if (d < 128u) {
            float y = s_v[d];
            if (d < rotary) {
                const uint32_t f = (d < half) ? d : (d - half);
                const float ang = (float)(pb * 4u) * exp2f(-log2f(theta) * ((float)f / (float)half));
                float s, c; __sincosf(ang, &s, &c);
                y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
            }
            (meta->qsa_idx_pool[b] + idx_pl)[(size_t)pb * 128u + d] = float_to_bf16(y);
        }
        return;
    }
    const uint32_t ih = blk - (q_heads + 2u * kv_heads + 1u);
    float x = (d < 128u) ? bf16_to_float(idx_qkv[(size_t)r * width + (size_t)ih * 128u + d]) : 0.0f;
    const float ws = fn_wave_sum_dpp(x * x);
    if ((d & 31u) == 0u) smem[d >> 5u] = ws;
    __syncthreads();
    const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
    if (d < 128u) s_v[d] = bf16_to_float(float_to_bf16(x * rsqrtf(tot / 128.0f + eps) * iq_norm[d]));
    __syncthreads();
    if (d < 128u) {
        float y = s_v[d];
        if (d < rotary) {
            const uint32_t f = (d < half) ? d : (d - half);
            const float ang = (float)p * exp2f(-log2f(theta) * ((float)f / (float)half));
            float s, c; __sincosf(ang, &s, &c);
            y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
        }
        iq_out[((size_t)r * idx_heads + ih) * 128u + d] = bf16_to_float(float_to_bf16(y));
    }
}

#endif /* Q4_TP2_QSA_PREP_FUSED_HPP */
