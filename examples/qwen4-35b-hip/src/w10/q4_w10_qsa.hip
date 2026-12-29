/*
 * q4_w10_qsa.hip — Wave 10 QSA WMMA12 Sparse/Dense Attention (Decode Meta + Prefill Union8).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "../q4_slot_meta.h"
#include "flashnext/indexer_fast_p2.hpp"
#include "flashnext/sparse_vreg1.hpp"
#include "flashnext/sparse_vreg1_gate.hpp"
#include "flashnext/idx_select_wmma12.hpp"
#include "flashnext/sparse_wmma12.hpp"
#include "flashnext/sparse_pair_wmma12.hpp"

static inline size_t q4_qsa_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

/* Populate complete/ends/count/sparse arrays from pos[0..rows-1] without host sync. */
__global__ void __launch_bounds__(256) q4_w10_qsa_prep_pos_k(
    const uint32_t *__restrict__ pos, int *__restrict__ complete, int *__restrict__ ends,
    int *__restrict__ count, int *__restrict__ sparse, uint32_t rows, int is_sparse
) {
    const uint32_t r = blockIdx.x * 256u + threadIdx.x;
    if (r >= rows) return;
    const int en = (int)(pos[r] + 1u);
    const int nb = en >> 2;
    complete[r] = nb;
    ends[r] = en;
    const int sp = (is_sparse && nb > 512) ? 1 : 0;
    sparse[r] = sp;
    if (!sp) count[r] = en;
}

/* Pack FP32 Q [rows, heads, 256] -> BF16 q16 [rows, heads, 256]. */
__global__ void __launch_bounds__(256) q4_w10_pack_q16_bf16_k(
    const float *__restrict__ q_f32, uint16_t *__restrict__ q16, size_t n_vec4
) {
    const size_t i = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4 *>(q_f32)[i];
    const uint32_t lo = (uint32_t)float_to_bf16(v.x) | ((uint32_t)float_to_bf16(v.y) << 16u);
    const uint32_t hi = (uint32_t)float_to_bf16(v.z) | ((uint32_t)float_to_bf16(v.w) << 16u);
    reinterpret_cast<uint2 *>(q16)[i] = make_uint2(lo, hi);
}

/* Slot-agnostic meta indexer scores (identical math to tf_fn_idx_scores_bf16_128_h4). */
extern "C" __global__ void __launch_bounds__(64) q4_w10_idx_scores_meta_k(
    const float *__restrict__ q, const Q4SlotExecMeta *__restrict__ meta, size_t idx_pl,
    const int *__restrict__ complete, float *__restrict__ scores,
    int rows, long long stride, int bound, int top
) {
    constexpr int kDims = 128, kBlk = 4;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int nb = complete[r];
    if (nb <= top) return;
    const int b0 = (blockIdx.x * 2 + wave) * kBlk;
    if (b0 >= nb || b0 >= bound) return;

    float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float *qh = q + (static_cast<long long>(r) * 4 + h) * kDims;
        q0[h] = fn_ld_g(qh + lane + 0);
        q1[h] = fn_ld_g(qh + lane + 32);
        q2[h] = fn_ld_g(qh + lane + 64);
        q3[h] = fn_ld_g(qh + lane + 96);
    }

    const float norm = sqrtf(static_cast<float>(kDims));
    const uint16_t *pooled = meta->qsa_idx_pool[meta->slot_of_row[r]] + idx_pl;
    const __attribute__((address_space(1))) uint16_t *gp =
        (const __attribute__((address_space(1))) uint16_t *)pooled;

    float res[kBlk];
#pragma unroll
    for (int k = 0; k < kBlk; ++k) {
        const int b = b0 + k;
        if (b >= nb) { res[k] = 0.f; continue; }
        const long long base = static_cast<long long>(b) * kDims;
        const float kv0 = bf16_to_float(gp[base + lane + 0]);
        const float kv1 = bf16_to_float(gp[base + lane + 32]);
        const float kv2 = bf16_to_float(gp[base + lane + 64]);
        const float kv3 = bf16_to_float(gp[base + lane + 96]);
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = q0[h] * kv0 + q1[h] * kv1 + q2[h] * kv2 + q3[h] * kv3;
            dot = fn_wave_sum_dpp(dot);
            total += fmaxf(dot, 0.f);
        }
        res[k] = total / norm;
    }
    if (lane == 0) {
        float *dst = scores + r * stride + b0;
        if (b0 + 4 <= nb && ((b0 & 3) == 0)) {
            FnF32x4 v = { res[0], res[1], res[2], res[3] };
            fn_st_g_f4(dst, v);
        } else {
#pragma unroll
            for (int k = 0; k < kBlk; ++k) if (b0 + k < nb) dst[k] = res[k];
        }
    }
}

/* Slot-agnostic wrapper around Wave 10's 1-launch gated sparse/dense VREG1 WMMA decode kernel. */
struct Q4W10VregMetaArgs {
    FnSparseVreg1GateArgs base;
    const Q4SlotExecMeta *meta;
    size_t kv_l;
};

extern "C" __global__ void __launch_bounds__(256)
q4_w10_sparse_vreg1_gate_meta_k(Q4W10VregMetaArgs ma) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    const int r = blockIdx.y;
    const uint8_t s = ma.meta->slot_of_row[r];
    FnSparseVreg1GateArgs a = ma.base;
    a.k = ma.meta->qsa_k[s] + ma.kv_l;
    a.v = ma.meta->qsa_v[s] + ma.kv_l;
    sparse_vreg1_gate_impl<2>(a);
#else
    (void)ma;
    __builtin_trap();
#endif
}

void q4_w10_qsa_decode_meta(
    const float *q_f32, const void *qg_bf16, const float *idx_q_f32,
    const void *slot_meta_ptr, size_t kv_l, size_t idx_pl,
    const uint32_t *pos, void *out_bf16,
    uint32_t M, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream
) {
    constexpr uint32_t kParts = 16u;
    constexpr long long kIdStride = 2052;
    const uint32_t max_blk = (max_seq + 3u) >> 2u;
    const long long score_stride = (long long)((max_blk + 3u) & ~3u);

    size_t off = 0u;
    int *complete = (int *)(sc->arena + off); off += q4_qsa_align256(M * sizeof(int));
    int *ends     = (int *)(sc->arena + off); off += q4_qsa_align256(M * sizeof(int));
    int *count    = (int *)(sc->arena + off); off += q4_qsa_align256(M * sizeof(int));
    int *sparse   = (int *)(sc->arena + off); off += q4_qsa_align256(M * sizeof(int));
    float *scores = (float *)(sc->arena + off); off += q4_qsa_align256((size_t)M * score_stride * sizeof(float));
    int *ids      = (int *)(sc->arena + off); off += q4_qsa_align256((size_t)M * kIdStride * sizeof(int));
    float *parts_o = (float *)(sc->arena + off);
    off += q4_qsa_align256((size_t)M * heads * kParts * 256u * sizeof(float));
    float *parts_ms = (float *)(sc->arena + off);

    q4_w10_qsa_prep_pos_k<<<(M + 255u) / 256u, 256u, 0, stream>>>(
        pos, complete, ends, count, sparse, M, is_sparse);

    const Q4SlotExecMeta *meta = reinterpret_cast<const Q4SlotExecMeta *>(slot_meta_ptr);
    if (is_sparse && idx_q_f32 != nullptr) {
        const uint32_t n_blk_wg = (max_blk + 7u) / 8u;
        q4_w10_idx_scores_meta_k<<<dim3(n_blk_wg, M, 1u), 64u, 0, stream>>>(
            idx_q_f32, meta, idx_pl, complete, scores, (int)M, score_stride, (int)max_blk, 512);
        if (max_blk <= 8192u) {
            tf_fn_idx_select_1wg<<<M, 512u, 0, stream>>>(
                scores, score_stride, complete, ends, ids, kIdStride, count, sparse, 512, 4);
        } else {
            const uint32_t nwg = 16u;
            tf_fn_idx_sel_k1_hist<<<dim3(nwg, M, 1u), 256u, 0, stream>>>(
                scores, score_stride, complete, sc->sel_work, 512);
            tf_fn_idx_sel_k2_gather<<<dim3(nwg, M, 1u), 256u, 0, stream>>>(
                scores, score_stride, complete, sc->sel_work, 512);
            tf_fn_idx_sel_k3_finish<<<M, 512u, 0, stream>>>(
                scores, score_stride, complete, ends, sc->sel_work, ids, kIdStride, count, sparse, 512, 4);
        }
    }

    Q4W10VregMetaArgs ma{};
    ma.base.q = q_f32;
    ma.base.ids = is_sparse ? ids : nullptr;
    ma.base.id_stride = kIdStride;
    ma.base.count = count;
    ma.base.sparse = is_sparse ? sparse : nullptr;
    ma.base.parts_o = parts_o;
    ma.base.parts_ms = parts_ms;
    ma.base.qg = qg_bf16;
    ma.base.out = out_bf16;
    ma.base.flags = sc->exl3_flags;
    ma.base.heads = (int)heads;
    ma.base.kv_heads = (int)kv_heads;
    ma.base.cap = (long long)max_seq;
    ma.base.scale = scale;
    ma.base.parts = (int)kParts;
    ma.meta = meta;
    ma.kv_l = kv_l;
    q4_w10_sparse_vreg1_gate_meta_k<<<dim3(kv_heads, M, kParts), 256u, 0, stream>>>(ma);
}

void q4_w10_qsa_prefill(
    const void *q_in, int q_is_bf16, const void *qg_bf16, const float *idx_q_f32,
    const void *k_bf16, const void *v_bf16, const void *idx_pooled_bf16,
    const uint32_t *pos, void *out_bf16,
    uint32_t rows, uint32_t pos_start, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream
) {
    if (rows == 0u) return;
    constexpr int kTop = 512;
    const uint32_t gqa = heads / kv_heads;
    const uint32_t gz = (gqa + 7u) / 8u;
    const uint32_t end_blk = (pos_start + rows) >> 2u;
    const uint32_t max_stride = (end_blk < 64u) ? 64u : ((end_blk + 63u) & ~63u);

    /* Ensure scores_u16 + ids (+ optional q16) fit comfortably in sc->arena */
    const size_t fixed_per_row = (q_is_bf16 ? 0u : ((size_t)heads * 256u * 2u)) + 520u * 4u
                               + (size_t)max_stride * 2u + 256u;
    const size_t avail = (sc->arena_bytes > 16u * 1024u * 1024u) ? (sc->arena_bytes - 16u * 1024u * 1024u) : sc->arena_bytes;
    uint32_t chunk_cap = (uint32_t)(avail / fixed_per_row);
    if (chunk_cap > 2048u) chunk_cap = 2048u;
    chunk_cap &= ~15u;
    if (chunk_cap < 16u) chunk_cap = 16u;

    for (uint32_t r0 = 0u; r0 < rows; r0 += chunk_cap) {
        const uint32_t rc = (rows - r0 < chunk_cap) ? (rows - r0) : chunk_cap;
        const uint32_t chunk_pos0 = pos_start + r0;
        const uint32_t active_blk = (chunk_pos0 + rc) >> 2u;
        const uint16_t *qg_c = static_cast<const uint16_t *>(qg_bf16) + (size_t)r0 * heads * 512u;
        const float *iq_c = idx_q_f32 ? (idx_q_f32 + (size_t)r0 * 512u) : nullptr;
        uint16_t *out_c = static_cast<uint16_t *>(out_bf16) + (size_t)r0 * heads * 256u;

        size_t off = 0u;
        const uint16_t *q16 = nullptr;
        if (q_is_bf16) {
            q16 = static_cast<const uint16_t *>(q_in) + (size_t)r0 * heads * 256u;
        } else {
            uint16_t *q16_w = (uint16_t *)(sc->arena + off);
            off += q4_qsa_align256((size_t)rc * heads * 256u * sizeof(uint16_t));
            const float *q_c = static_cast<const float *>(q_in) + (size_t)r0 * heads * 256u;
            const size_t n_vec4 = ((size_t)rc * heads * 256u) >> 2u;
            q4_w10_pack_q16_bf16_k<<<(uint32_t)((n_vec4 + 255u) / 256u), 256u, 0, stream>>>(q_c, q16_w, n_vec4);
            q16 = q16_w;
        }
        int *complete = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *ends     = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *count    = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *sparse   = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));

        const int chunk_sparse = (is_sparse && iq_c != nullptr && active_blk > (uint32_t)kTop) ? 1 : 0;
        q4_w10_qsa_prep_pos_k<<<(rc + 255u) / 256u, 256u, 0, stream>>>(
            pos + r0, complete, ends, count, sparse, rc, chunk_sparse);

        if (!chunk_sparse) {
            tf_fn_dense_attn_wmma12_bf16<<<dim3((rc + 15u) / 16u, kv_heads, gz), 256u, 0, stream>>>(
                q16, k_bf16, v_bf16, count, nullptr, qg_c, nullptr, out_c,
                (int)rc, (int)heads, (int)kv_heads, (long long)max_seq, scale);
            continue;
        }

        const uint32_t stride_u = (active_blk < 64u) ? 64u : ((active_blk + 63u) & ~63u);
        const long long score_stride = (long long)stride_u;
        const int compact = (active_blk <= 65535u) ? 2 : 1;
        const long long id_stride = (compact == 2) ? (long long)((kTop + 1) / 2 + 4) : (long long)(kTop + 4);

        uint16_t *scores_u16 = (uint16_t *)(sc->arena + off);
        off += q4_qsa_align256((size_t)rc * stride_u * sizeof(uint16_t));
        int *ids = (int *)(sc->arena + off);

        /* 1. WMMA12 fp16 order-key indexer scores + exact top-512 compact block select */
        const uint32_t tiles = (rc + 63u) / 64u;
        uint32_t segs = (256u + tiles - 1u) / tiles;
        const uint32_t min_segs = (stride_u + 32767u) / 32768u;
        if (segs < min_segs) segs = min_segs;
        const uint32_t max_segs = stride_u / 64u;
        if (segs > max_segs) segs = max_segs;
        if (segs == 0u) segs = 1u;
        const uint32_t seg_blocks = (((stride_u + segs - 1u) / segs) + 63u) & ~63u;
        tf_fn_idx_keys_wmma12_bf16<<<dim3(tiles, segs, 1u), 256u, 0, stream>>>(
            iq_c, idx_pooled_bf16, complete, scores_u16, score_stride,
            (int)rc, kTop, (int)seg_blocks, 0 /* q_is_16 = 0 (FP32) */);
        tf_fn_idx_keys_select_bf16<<<(rc + 3u) / 4u, 128u, 0, stream>>>(
            scores_u16, iq_c, idx_pooled_bf16, score_stride, complete, ends,
            ids, id_stride, count, sparse, (int)rc, kTop, 4, 0, compact);

        /* 2. Dense causal WMMA12 only when this chunk still contains non-sparse prefix rows */
        if (((chunk_pos0 + 1u) >> 2u) <= (uint32_t)kTop) {
            tf_fn_dense_attn_wmma12_bf16<<<dim3((rc + 15u) / 16u, kv_heads, gz), 256u, 0, stream>>>(
                q16, k_bf16, v_bf16, count, sparse, qg_c, nullptr, out_c,
                (int)rc, (int)heads, (int)kv_heads, (long long)max_seq, scale);
        }

        /* 3. Zero-LDS paired-row (BQ=2) WMMA12 sparse QSA prefill (inline SALU merge, no clustering) */
        const uint32_t row_phase = chunk_pos0 & 1u;
        tf_fn_sparse_pair_wmma12_bf16<<<dim3((rc + row_phase + 7u) / 8u, kv_heads, gz), 128u, 0, stream>>>(
            q16, k_bf16, v_bf16, ids, id_stride, count, sparse, qg_c, nullptr, out_c,
            (int)rc, (int)heads, (int)kv_heads, (long long)max_seq, scale,
            kTop, (int)row_phase, compact, nullptr, 0.0f, 0.0f, nullptr);
    }
}
