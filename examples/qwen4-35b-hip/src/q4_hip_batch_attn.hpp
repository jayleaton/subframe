/*
 * q4_hip_batch_attn.hpp — Slot-Agnostic Batched QSA Meta Kernels (M <= 64, C <= 8),
 * Logit Gather, and HIP Event Phase Profiler for Qwen4-35B-A3B on RDNA4 (gfx1201).
 */
#ifndef Q4_HIP_BATCH_ATTN_HPP
#define Q4_HIP_BATCH_ATTN_HPP

#include "q4_hip_batch_verify.hpp"

/* Single-launch batched QSA Prep (grid = (qh + 2*kvh + 1, M)) + optional pool-only pass. */
template <int DO_POOL_INLINE>
__global__ void __launch_bounds__(256) q4_qsa_prep_meta_kernel(
    const uint16_t       *__restrict__ q_in,
    const uint16_t       *__restrict__ k_in,
    const uint16_t       *__restrict__ v_in,
    const uint16_t       *__restrict__ idx_qkv,
    const float          *__restrict__ q_norm,
    const float          *__restrict__ k_norm,
    const float          *__restrict__ ik_norm,
    const uint32_t       *__restrict__ pos,
    float                *__restrict__ q_out,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                kv_l,
    size_t                idx_rl,
    size_t                idx_pl,
    uint32_t              q_heads,
    uint32_t              kv_heads,
    uint32_t              idx_heads,
    uint32_t              rotary,
    uint32_t              cap,
    float                 theta,
    float                 eps,
    int                  *__restrict__ prep_arena = nullptr,
    int                   is_sparse = 0
) {
    __shared__ float s_v[256];
    __shared__ float smem[8];
    const uint32_t blk = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t b = meta->slot_of_row[r];
    const uint32_t p = pos[r];
    const uint32_t half = rotary >> 1u;

    if (blk < q_heads + kv_heads) {
        const bool is_q = (blk < q_heads);
        const uint32_t h = is_q ? blk : (blk - q_heads);
        const float x = is_q
            ? q4_bf16_to_f32(q_in[((size_t)r * q_heads + h) * 512u + d])
            : q4_bf16_to_f32(k_in[((size_t)r * kv_heads + h) * 256u + d]);
        const float w = is_q ? q_norm[d] : k_norm[d];
        float ss = q4_block_sum(x * x, smem);
        s_v[d] = q4_round_bf16(x * rsqrtf(ss / 256.0f + eps) * w);
        __syncthreads();
        float y = s_v[d];
        if (d < rotary) {
            uint32_t f = (d < half) ? d : (d - half);
            float ang = (float)p / powf(theta, (float)f / (float)half);
            float c = cosf(ang), s = sinf(ang);
            y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
        }
        y = q4_round_bf16(y);
        if (is_q) q_out[((size_t)r * q_heads + h) * 256u + d] = y;
        else (meta->qsa_k[b] + kv_l)[((size_t)h * cap + p) * 256u + d] = q4_f32_to_bf16(y);
        return;
    }
    if (blk < q_heads + 2u * kv_heads) {
        const uint32_t h = blk - (q_heads + kv_heads);
        (meta->qsa_v[b] + kv_l)[((size_t)h * cap + p) * 256u + d] = v_in[((size_t)r * kv_heads + h) * 256u + d];
        return;
    }
    if (d == 0u && prep_arena != nullptr) {
        const int en = (int)(p + 1u), nb = en >> 2;
        const int sp = (is_sparse && nb > 512) ? 1 : 0;
        prep_arena[0 * 64 + r] = nb;
        prep_arena[1 * 64 + r] = en;
        if (!sp) prep_arena[2 * 64 + r] = en;
        prep_arena[3 * 64 + r] = sp;
    }
    uint16_t *raw_cache = meta->qsa_idx_raw[b] + idx_rl;
    const uint32_t width = (idx_heads + 1u) * 128u;
    if (d < 128u) raw_cache[(size_t)(p & (Q4_IDX_RAW_RING - 1u)) * 128u + d] = idx_qkv[(size_t)r * width + (size_t)idx_heads * 128u + d];
    if constexpr (!DO_POOL_INLINE) return;
    if ((p & 3u) != 3u) return;
    uint16_t *pool_cache = meta->qsa_idx_pool[b] + idx_pl;
    const uint32_t pb = p >> 2u;
    const uint32_t lr = r - meta->row_off[b];
    float x = 0.0f;
    if (d < 128u) {
        float mean = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t kb = 3u - k;
            const uint16_t raw = (kb <= lr && pos[r - kb] == p - kb)
                ? idx_qkv[(size_t)(r - kb) * width + (size_t)idx_heads * 128u + d]
                : raw_cache[(size_t)((pb * 4u + k) & (Q4_IDX_RAW_RING - 1u)) * 128u + d];
            mean += q4_bf16_to_f32(raw);
        }
        x = q4_round_bf16(mean * 0.25f);
    }
    float tot = q4_block_sum(x * x, smem);
    if (d < 128u) s_v[d] = q4_round_bf16(x * rsqrtf(tot / 128.0f + eps) * ik_norm[d]);
    __syncthreads();
    if (d < 128u) {
        float y = s_v[d];
        if (d < rotary) {
            uint32_t f = (d < half) ? d : (d - half);
            float ang = (float)(pb * 4u) / powf(theta, (float)f / (float)half);
            float c = cosf(ang), s = sinf(ang);
            y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
        }
        pool_cache[(size_t)pb * 128u + d] = q4_f32_to_bf16(y);
    }
}

__global__ void __launch_bounds__(128) q4_qsa_idx_pool_meta_kernel(
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                idx_rl,
    size_t                idx_pl,
    const float          *__restrict__ ik_norm,
    const uint32_t       *__restrict__ pos,
    uint32_t              rotary,
    float                 theta,
    float                 eps
) {
    __shared__ float s_v[128];
    __shared__ float smem[4];
    const uint32_t r = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const uint32_t p = pos[r];
    if ((p & 3u) != 3u) return;
    const uint32_t b = meta->slot_of_row[r];
    const uint16_t *raw_cache = meta->qsa_idx_raw[b] + idx_rl;
    uint16_t *pool_cache = meta->qsa_idx_pool[b] + idx_pl;
    const uint32_t pb = p >> 2u;
    float mean = 0.0f;
    for (uint32_t k = 0u; k < 4u; ++k) mean += q4_bf16_to_f32(raw_cache[(size_t)((pb * 4u + k) & (Q4_IDX_RAW_RING - 1u)) * 128u + d]);
    float x = q4_round_bf16(mean * 0.25f);
    float ws = q4_wave_sum(x * x);
    if ((d & 31u) == 0u) smem[d >> 5u] = ws;
    __syncthreads();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_v[d] = q4_round_bf16(x * rsqrtf(tot / 128.0f + eps) * ik_norm[d]);
    __syncthreads();
    float y = s_v[d];
    const uint32_t half = rotary >> 1u;
    if (d < rotary) {
        uint32_t f = (d < half) ? d : (d - half);
        float ang = (float)(pb * 4u) / powf(theta, (float)f / (float)half);
        float c = cosf(ang), s = sinf(ang);
        y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
    }
    pool_cache[(size_t)pb * 128u + d] = q4_f32_to_bf16(y);
}

/* Vectorized uint4 + fdot2 Batched Dense QSA Split-KV Attention (grid = ((qh+3)/4, M, n_splits)). */
__global__ void __launch_bounds__(128) q4_qsa_split_partial_meta_kernel(
    const float          *__restrict__ q_f32,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                kv_l,
    const uint32_t       *__restrict__ pos,
    float                *__restrict__ part_o,
    float                *__restrict__ part_ml,
    uint32_t              q_heads,
    uint32_t              kv_heads,
    uint32_t              cap,
    uint32_t              n_splits,
    float                 scale
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t qh = blockIdx.x * 4u + (uint32_t)wave;
    const uint32_t r = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    if (qh >= q_heads) return;

    const uint32_t b = meta->slot_of_row[r];
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t end_t = pos[r] + 1u;
    const uint32_t chunk = (end_t + n_splits - 1u) / n_splits;
    const uint32_t t0 = sp * chunk;
    const uint32_t t1 = (t0 + chunk < end_t) ? (t0 + chunk) : end_t;

    const size_t slot = ((size_t)r * q_heads + qh) * n_splits + sp;
    if (t0 >= t1) {
        if (lane == 0) { part_ml[slot * 2u + 0u] = -INFINITY; part_ml[slot * 2u + 1u] = 0.0f; }
        return;
    }

    const uint32_t d0 = (uint32_t)(lane * 8);
    const float *qp = q_f32 + ((size_t)r * q_heads + qh) * 256u + d0;
    const float4 q0 = *reinterpret_cast<const float4 *>(qp);
    const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4u);
    q4_dense_f16x8 qh8 = {
        (_Float16)q0.x, (_Float16)q0.y, (_Float16)q0.z, (_Float16)q0.w,
        (_Float16)q1.x, (_Float16)q1.y, (_Float16)q1.z, (_Float16)q1.w
    };
    const uint4 qu = __builtin_bit_cast(uint4, qh8);

    float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint16_t *kb = (meta->qsa_k[b] + kv_l) + (size_t)kvh * cap * 256u;
    const uint16_t *vb = (meta->qsa_v[b] + kv_l) + (size_t)kvh * cap * 256u;
    float mx = -INFINITY, lsum = 0.0f;

    for (uint32_t t = t0; t < t1; ++t) {
        const q4_dense_f16x8 kh8 = q4_load_bf16x8_as_f16x8(kb + (size_t)t * 256u + d0);
        const uint4 ku = __builtin_bit_cast(uint4, kh8);
        float dot = q4_fdot2(qu.x, ku.x, 0.0f);
        dot = q4_fdot2(qu.y, ku.y, dot);
        dot = q4_fdot2(qu.z, ku.z, dot);
        dot = q4_fdot2(qu.w, ku.w, dot);
        const float sc = q4_wave_sum(dot) * scale;
        const float nmx = fmaxf(mx, sc);
        const float p = expf(sc - nmx);
        const float alpha = (lsum > 0.0f) ? expf(mx - nmx) : 0.0f;
        lsum = fmaf(lsum, alpha, p);
        const uint4 vr = *reinterpret_cast<const uint4 *>(vb + (size_t)t * 256u + d0);
        const uint16_t *vp = reinterpret_cast<const uint16_t *>(&vr);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = fmaf(p, q4_bf16_to_f32(vp[j]), ov[j] * alpha);
        mx = nmx;
    }

    if (lane == 0) { part_ml[slot * 2u + 0u] = mx; part_ml[slot * 2u + 1u] = lsum; }
    float *po = part_o + slot * 256u + d0;
    *reinterpret_cast<float4 *>(po) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *reinterpret_cast<float4 *>(po + 4u) = make_float4(ov[4], ov[5], ov[6], ov[7]);
}

/* Batched Indexer Block Scoring + Vectorized Sparse Split-KV Attention. */
__global__ void __launch_bounds__(256) q4_qsa_idx_score_meta_kernel(
    const float          *__restrict__ iq_f32,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                idx_pl,
    const uint32_t       *__restrict__ pos,
    float                *__restrict__ scores_out,
    uint32_t              idx_heads,
    uint32_t              max_blocks
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t pb = blockIdx.x * 8u + (uint32_t)wave;
    const uint32_t r = blockIdx.y;
    const uint32_t n_blocks = (pos[r] + 1u) >> 2u;
    if (pb >= n_blocks) return;

    const uint32_t b = meta->slot_of_row[r];
    const uint16_t *pk = (meta->qsa_idx_pool[b] + idx_pl) + (size_t)pb * 128u;
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kv[j] = q4_bf16_to_f32(pk[lane + j * 32]);

    float total = 0.0f;
    const float *iqr = iq_f32 + (size_t)r * idx_heads * 128u;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float *qh = iqr + (size_t)h * 128u;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qh[lane + j * 32], kv[j], dot);
        dot = q4_wave_sum(dot);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0) scores_out[(size_t)r * max_blocks + pb] = total * 0.08838834764831845f;
}

__global__ void __launch_bounds__(128) q4_qsa_sparse_partial_meta_kernel(
    const float          *__restrict__ q_f32,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                kv_l,
    const uint32_t       *__restrict__ pos,
    const uint32_t       *__restrict__ sel_blocks,
    const uint32_t       *__restrict__ sel_counts,
    float                *__restrict__ part_o,
    float                *__restrict__ part_ml,
    uint32_t              q_heads,
    uint32_t              kv_heads,
    uint32_t              cap,
    uint32_t              n_splits,
    float                 scale
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t qh = blockIdx.x * 4u + (uint32_t)wave;
    const uint32_t r = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    if (qh >= q_heads) return;

    const uint32_t b = meta->slot_of_row[r];
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t end_t = pos[r] + 1u;
    const uint32_t tail_start = (end_t >> 2u) << 2u;
    const uint32_t n_sel = sel_counts[r];
    const uint32_t total_tok = n_sel * 4u + (end_t - tail_start);

    const uint32_t chunk = (total_tok + n_splits - 1u) / n_splits;
    const uint32_t i0 = sp * chunk;
    const uint32_t i1 = (i0 + chunk < total_tok) ? (i0 + chunk) : total_tok;
    const size_t slot = ((size_t)r * q_heads + qh) * n_splits + sp;
    if (i0 >= i1) {
        if (lane == 0) { part_ml[slot * 2u + 0u] = -INFINITY; part_ml[slot * 2u + 1u] = 0.0f; }
        return;
    }

    const uint32_t d0 = (uint32_t)(lane * 8);
    const float *qp = q_f32 + ((size_t)r * q_heads + qh) * 256u + d0;
    const float4 q0 = *reinterpret_cast<const float4 *>(qp);
    const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4u);
    q4_dense_f16x8 qh8 = {
        (_Float16)q0.x, (_Float16)q0.y, (_Float16)q0.z, (_Float16)q0.w,
        (_Float16)q1.x, (_Float16)q1.y, (_Float16)q1.z, (_Float16)q1.w
    };
    const uint4 qu = __builtin_bit_cast(uint4, qh8);

    float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t *sb = sel_blocks + (size_t)r * Q4_QSA_TOP_BLOCKS;
    const uint16_t *kb = (meta->qsa_k[b] + kv_l) + (size_t)kvh * cap * 256u;
    const uint16_t *vb = (meta->qsa_v[b] + kv_l) + (size_t)kvh * cap * 256u;
    float mx = -INFINITY, lsum = 0.0f;

    for (uint32_t idx = i0; idx < i1; ++idx) {
        const uint32_t t = (idx < n_sel * 4u)
            ? (sb[idx >> 2u] * 4u + (idx & 3u))
            : (tail_start + (idx - n_sel * 4u));
        const q4_dense_f16x8 kh8 = q4_load_bf16x8_as_f16x8(kb + (size_t)t * 256u + d0);
        const uint4 ku = __builtin_bit_cast(uint4, kh8);
        float dot = q4_fdot2(qu.x, ku.x, 0.0f);
        dot = q4_fdot2(qu.y, ku.y, dot);
        dot = q4_fdot2(qu.z, ku.z, dot);
        dot = q4_fdot2(qu.w, ku.w, dot);
        const float sc = q4_wave_sum(dot) * scale;
        const float nmx = fmaxf(mx, sc);
        const float p = expf(sc - nmx);
        const float alpha = (lsum > 0.0f) ? expf(mx - nmx) : 0.0f;
        lsum = fmaf(lsum, alpha, p);
        const uint4 vr = *reinterpret_cast<const uint4 *>(vb + (size_t)t * 256u + d0);
        const uint16_t *vp = reinterpret_cast<const uint16_t *>(&vr);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = fmaf(p, q4_bf16_to_f32(vp[j]), ov[j] * alpha);
        mx = nmx;
    }

    if (lane == 0) { part_ml[slot * 2u + 0u] = mx; part_ml[slot * 2u + 1u] = lsum; }
    float *po = part_o + slot * 256u + d0;
    *reinterpret_cast<float4 *>(po) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *reinterpret_cast<float4 *>(po + 4u) = make_float4(ov[4], ov[5], ov[6], ov[7]);
}

/* Graph-safe last-row logit gather across slots (1 uint4/thread for D=2048). */
__global__ void __launch_bounds__(256) q4_logit_gather_last_meta_kernel(
    const uint16_t       *__restrict__ mixed,
    uint16_t             *__restrict__ logit_in,
    const Q4SlotExecMeta *__restrict__ meta,
    uint32_t              D
) {
    const uint32_t b = blockIdx.x;
    if (b >= meta->num_slots) return;
    const uint32_t last_r = meta->row_off[b] + meta->row_cnt[b] - 1u;
    const uint32_t d_u4 = D >> 3u;
    for (uint32_t i = threadIdx.x; i < d_u4; i += blockDim.x) {
        reinterpret_cast<uint4 *>(logit_in + (size_t)b * D)[i] =
            reinterpret_cast<const uint4 *>(mixed + (size_t)last_r * D)[i];
    }
}

enum Q4PhaseId {
    Q4_PH_EMBED_PLE = 0,
    Q4_PH_HC        = 1,
    Q4_PH_GDN_PROJ  = 2,
    Q4_PH_GDN_RECUR = 3,
    Q4_PH_QSA_PROJ  = 4,
    Q4_PH_QSA_ATTN  = 5,
    Q4_PH_MOE_SH    = 6,
    Q4_PH_MOE_EXP   = 7,
    Q4_PH_TP2_AR    = 8,
    Q4_PH_LM_HEAD   = 9,
    Q4_PH_COUNT     = 10
};

static const char *const Q4_PHASE_NAMES[Q4_PH_COUNT] = {
    "embed_ple", "hc", "gdn_proj", "gdn_recur", "qsa_proj",
    "qsa_attn", "moe_router_sh", "moe_routed", "tp2_ar", "lm_head"
};

static constexpr uint32_t Q4_PROF_MAX_EV = 420u;

struct Q4EventProf {
    int enabled;
    uint32_t count;
    int ids[Q4_PROF_MAX_EV];
    hipEvent_t *evs;

    static hipEvent_t *pool() {
        static hipEvent_t s_evs[Q4_PROF_MAX_EV];
        static int s_init = 0;
        if (!s_init) {
            for (uint32_t i = 0u; i < Q4_PROF_MAX_EV; ++i) (void)hipEventCreate(&s_evs[i]);
            s_init = 1;
        }
        return s_evs;
    }

    void begin(int en, hipStream_t stream) {
        enabled = en;
        count = 0u;
        evs = en ? pool() : nullptr;
        if (en) { (void)hipEventRecord(evs[0], stream); count = 1u; }
    }

    void mark(int id, hipStream_t stream) {
        if (!enabled || count >= Q4_PROF_MAX_EV) return;
        ids[count - 1u] = id;
        (void)hipEventRecord(evs[count], stream);
        ++count;
    }

    void finish(uint64_t *ph_ns) {
        if (!enabled || ph_ns == nullptr || count < 2u) return;
        (void)hipEventSynchronize(evs[count - 1u]);
        for (uint32_t i = 0u; i + 1u < count; ++i) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, evs[i], evs[i + 1u]) == hipSuccess && ms > 0.0f) {
                ph_ns[ids[i]] += (uint64_t)((double)ms * 1.0e6);
            }
        }
    }
};

#endif /* Q4_HIP_BATCH_ATTN_HPP */
