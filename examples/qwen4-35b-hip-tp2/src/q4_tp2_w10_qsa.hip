/*
 * q4_tp2_w10_qsa.hip — TP=2 tuned Wave 10 QSA WMMA12 Sparse/Dense Attention.
 * Raises kParts to 32 when kv_heads == 1 && M <= 4 to double CU occupancy on sharded KV heads.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_slot_meta.h"
#include "flashnext/indexer_fast_p2.hpp"
#include "flashnext/sparse_vreg1.hpp"
#include "flashnext/sparse_vreg1_gate.hpp"
#include "flashnext/idx_select_wmma12.hpp"
#include "flashnext/sparse_wmma12.hpp"
#include "flashnext/sparse_pair_wmma12.hpp"
#include "q4_tp2_p6_pf_qsa_aux.hpp"

static inline size_t q4_qsa_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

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
    const uint8_t sb = meta->slot_of_row[r];
    if (sb >= meta->num_slots) return;
    const uint16_t *pooled = meta->qsa_idx_pool[sb] + idx_pl;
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
    if (s >= ma.meta->num_slots) return;
    FnSparseVreg1GateArgs a = ma.base;
    a.k = ma.meta->qsa_k[s] + ma.kv_l;
    a.v = ma.meta->qsa_v[s] + ma.kv_l;
    sparse_vreg1_gate_impl<2>(a);
#else
    (void)ma;
    __builtin_trap();
#endif
}

#include "q4_tp2_qsa_prep_fused.hpp"
#include "q4_tp2_qsa_vreg1_fused.hpp"

void q4_tp2_w10_qsa_prep_and_decode_meta(
    const void *q_in, const void *k_in, const void *v_in, const void *idx_qkv,
    const float *q_norm, const float *k_norm, const float *iq_norm, const float *ik_norm,
    const uint32_t *pos, float *q_f32, float *idx_q_f32,
    const void *slot_meta_ptr, size_t kv_l, size_t idx_rl, size_t idx_pl,
    void *out_bf16, uint32_t M, uint32_t heads, uint32_t kv_heads, uint32_t idx_heads,
    uint32_t rotary, uint32_t max_seq, int is_sparse, float scale, float theta, float eps,
    Q4W10Scratch *sc, int8_t *attn_xq, float *attn_xsc, hipStream_t stream
) {
    const Q4SlotExecMeta *meta = reinterpret_cast<const Q4SlotExecMeta *>(slot_meta_ptr);
    const bool do_idx_q = (is_sparse != 0 && idx_q_f32 != nullptr && iq_norm != nullptr);
    if (!do_idx_q && kv_heads == 1u && heads == 8u && rotary == 64u && M >= 1u && M <= 16u) {
        /* 207 VGPRs @ 256T = 1 WG/CU = 64 resident WGs on gfx1201; keep M*kParts_f <= 64 for barrier co-residency. */
        uint32_t kParts_f = 64u / M;
        if (kParts_f > 32u) kParts_f = 32u;
        if (kParts_f < 1u) kParts_f = 1u;
        size_t off = 0u;
        float *parts_o = (float *)(sc->arena + off);
        off += q4_qsa_align256((size_t)M * heads * kParts_f * 256u * sizeof(float));
        float *parts_ms = (float *)(sc->arena + off);
        Q4Tp2QsaFusedArgs fa{};
        fa.q_in = static_cast<const uint16_t *>(q_in);
        fa.k_in = static_cast<const uint16_t *>(k_in);
        fa.v_in = static_cast<const uint16_t *>(v_in);
        fa.idx_qkv = static_cast<const uint16_t *>(idx_qkv);
        fa.q_norm = q_norm; fa.k_norm = k_norm; fa.ik_norm = ik_norm; fa.pos = pos;
        fa.parts_o = parts_o; fa.parts_ms = parts_ms; fa.out = out_bf16;
        fa.attn_xq = attn_xq; fa.attn_xsc = attn_xsc; fa.flags = sc->exl3_flags;
        fa.meta = meta; fa.kv_l = kv_l; fa.idx_rl = idx_rl; fa.idx_pl = idx_pl;
        fa.M = (int)M; fa.heads = (int)heads; fa.kv_heads = (int)kv_heads; fa.idx_heads = (int)idx_heads;
        fa.cap = (long long)max_seq; fa.scale = scale;
        fa.neg_log2_theta_over_32 = -log2f(theta) * (1.0f / 32.0f);
        fa.eps = eps; fa.parts = (int)kParts_f;
        q4_tp2_qsa_prep_vreg1_fused_k<<<dim3(1u, M, kParts_f), 256u, 0, stream>>>(fa);
        return;
    }

    const uint32_t kParts = (kv_heads == 1u && M <= 4u) ? 32u : 16u;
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

    const uint32_t grid_x = heads + 2u * kv_heads + 1u + (do_idx_q ? idx_heads : 0u);
    q4_tp2_qsa_prep_meta_fused_k<<<dim3(grid_x, M, 1u), 256u, 0, stream>>>(
        static_cast<const uint16_t *>(q_in), static_cast<const uint16_t *>(k_in),
        static_cast<const uint16_t *>(v_in), static_cast<const uint16_t *>(idx_qkv),
        q_norm, k_norm, iq_norm, ik_norm, pos, q_f32, idx_q_f32,
        meta, kv_l, idx_rl, idx_pl, complete, ends, count, sparse,
        heads, kv_heads, idx_heads, rotary, max_seq, do_idx_q ? 1 : 0, theta, eps);

    if (do_idx_q) {
        const uint32_t n_blk_wg = (max_blk + 7u) / 8u;
        q4_w10_idx_scores_meta_k<<<dim3(n_blk_wg, M, 1u), 64u, 0, stream>>>(
            idx_q_f32, meta, idx_pl, complete, scores, (int)M, score_stride, (int)max_blk, 512);
        if (max_blk <= 8192u) {
            tf_fn_idx_select_1wg<<<M, 512u, 0, stream>>>(
                scores, score_stride, complete, ends, ids, kIdStride, count, sparse, 512, 4);
        } else {
            const uint32_t nwg = 16u;
            tf_fn_idx_sel_k1_hist<<<dim3(nwg, M, 1u), 256u, 0, stream>>>(scores, score_stride, complete, sc->sel_work, 512);
            tf_fn_idx_sel_k2_gather<<<dim3(nwg, M, 1u), 256u, 0, stream>>>(scores, score_stride, complete, sc->sel_work, 512);
            tf_fn_idx_sel_k3_finish<<<M, 512u, 0, stream>>>(scores, score_stride, complete, ends, sc->sel_work, ids, kIdStride, count, sparse, 512, 4);
        }
    }

    if (kv_heads == 1u && heads == 8u && M <= 16u) {
        Q4Tp2QsaFusedArgs fa{};
        fa.q_in = static_cast<const uint16_t *>(q_in); fa.q_f32 = q_f32;
        fa.ids = is_sparse ? ids : nullptr; fa.id_stride = kIdStride;
        fa.count = count; fa.sparse = is_sparse ? sparse : nullptr;
        fa.parts_o = parts_o; fa.parts_ms = parts_ms; fa.out = out_bf16;
        fa.attn_xq = attn_xq; fa.attn_xsc = attn_xsc; fa.flags = sc->exl3_flags;
        fa.meta = meta; fa.kv_l = kv_l; fa.M = (int)M;
        fa.heads = (int)heads; fa.kv_heads = (int)kv_heads;
        fa.cap = (long long)max_seq; fa.scale = scale; fa.parts = (int)kParts;
        q4_tp2_qsa_vreg1_gate_pq_k<<<dim3(kv_heads, M, kParts), 256u, 0, stream>>>(fa);
        return;
    }

    Q4W10VregMetaArgs ma{};
    ma.base.q = q_f32; ma.base.ids = is_sparse ? ids : nullptr; ma.base.id_stride = kIdStride;
    ma.base.count = count; ma.base.sparse = is_sparse ? sparse : nullptr;
    ma.base.parts_o = parts_o; ma.base.parts_ms = parts_ms;
    ma.base.qg = q_in; ma.base.out = out_bf16; ma.base.flags = sc->exl3_flags;
    ma.base.heads = (int)heads; ma.base.kv_heads = (int)kv_heads;
    ma.base.cap = (long long)max_seq; ma.base.scale = scale; ma.base.parts = (int)kParts;
    ma.meta = meta; ma.kv_l = kv_l;
    q4_w10_sparse_vreg1_gate_meta_k<<<dim3(kv_heads, M, kParts), 256u, 0, stream>>>(ma);
}

void q4_w10_qsa_decode_meta(
    const float *q_f32, const void *qg_bf16, const float *idx_q_f32,
    const void *slot_meta_ptr, size_t kv_l, size_t idx_pl,
    const uint32_t *pos, void *out_bf16,
    uint32_t M, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream
) {
    const uint32_t kParts = (kv_heads == 1u && M <= 4u) ? 32u : 16u;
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
    const float *q_f32, const void *qg_bf16, const float *idx_q_f32,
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

    const size_t fixed_per_row = (size_t)heads * 256u * 2u + 520u * 4u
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
        const float *q_c = q_f32 + (size_t)r0 * heads * 256u;
        const uint16_t *qg_c = static_cast<const uint16_t *>(qg_bf16) + (size_t)r0 * heads * 512u;
        const float *iq_c = idx_q_f32 ? (idx_q_f32 + (size_t)r0 * 512u) : nullptr;
        uint16_t *out_c = static_cast<uint16_t *>(out_bf16) + (size_t)r0 * heads * 256u;

        size_t off = 0u;
        uint16_t *q16 = (uint16_t *)(sc->arena + off);
        off += q4_qsa_align256((size_t)rc * heads * 256u * sizeof(uint16_t));
        int *complete = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *ends     = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *count    = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *sparse   = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));

        const size_t n_vec4 = ((size_t)rc * heads * 256u) >> 2u;
        q4_w10_pack_q16_bf16_k<<<(uint32_t)((n_vec4 + 255u) / 256u), 256u, 0, stream>>>(q_c, q16, n_vec4);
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
            (int)rc, kTop, (int)seg_blocks, 0);
        tf_fn_idx_keys_select_bf16<<<(rc + 3u) / 4u, 128u, 0, stream>>>(
            scores_u16, iq_c, idx_pooled_bf16, score_stride, complete, ends,
            ids, id_stride, count, sparse, (int)rc, kTop, 4, 0, compact);

        if (((chunk_pos0 + 1u) >> 2u) <= (uint32_t)kTop) {
            tf_fn_dense_attn_wmma12_bf16<<<dim3((rc + 15u) / 16u, kv_heads, gz), 256u, 0, stream>>>(
                q16, k_bf16, v_bf16, count, sparse, qg_c, nullptr, out_c,
                (int)rc, (int)heads, (int)kv_heads, (long long)max_seq, scale);
        }

        const uint32_t row_phase = chunk_pos0 & 1u;
        tf_fn_sparse_pair_wmma12_bf16<<<dim3((rc + row_phase + 7u) / 8u, kv_heads, gz), 128u, 0, stream>>>(
            q16, k_bf16, v_bf16, ids, id_stride, count, sparse, qg_c, nullptr, out_c,
            (int)rc, (int)heads, (int)kv_heads, (long long)max_seq, scale,
            kTop, (int)row_phase, compact, nullptr, 0.0f, 0.0f, nullptr);
    }
}

/* Vectorized 128-bit V -> v_cache and incomplete-block tail idx_k -> idx_raw_cache copy. */
__global__ void __launch_bounds__(256) q4_w10_qsa_v_idxraw_k(
    const uint16_t *__restrict__ v_raw, const uint16_t *__restrict__ idx_qkv,
    const uint32_t *__restrict__ pos, uint16_t *__restrict__ v_cache, uint16_t *__restrict__ idx_raw_cache,
    uint32_t rows, uint32_t tail_keep, uint32_t kv_heads, uint32_t idx_heads, uint32_t cap
) {
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u, r = blockIdx.x * 8u + wave;
    if (r >= rows) return;
    const uint32_t p = pos[r];
    for (uint32_t h = 0u; h < kv_heads; ++h) {
        const uint4 v8 = reinterpret_cast<const uint4 *>(v_raw + ((size_t)r * kv_heads + h) * 256u)[lane];
        reinterpret_cast<uint4 *>(v_cache + ((size_t)h * cap + p) * 256u)[lane] = v8;
    }
    if (r + tail_keep >= rows && lane < 16u) {
        const uint32_t width = (idx_heads + 1u) * 128u;
        const uint4 k8 = reinterpret_cast<const uint4 *>(idx_qkv + (size_t)r * width + (size_t)idx_heads * 128u)[lane];
        reinterpret_cast<uint4 *>(idx_raw_cache + (size_t)(p & 2047u) * 128u)[lane] = k8;
    }
}

__global__ void __launch_bounds__(128) q4_w10_qsa_pool_only_k(
    const uint16_t *__restrict__ idx_qkv, const uint16_t *__restrict__ raw_cache,
    const float *__restrict__ ik_norm, const uint32_t *__restrict__ pos, uint16_t *__restrict__ pool_cache,
    uint32_t pos_start, uint32_t first_r, uint32_t idx_heads, float theta, float eps
) {
    __shared__ float s_v[128], smem[4];
    const uint32_t r = first_r + blockIdx.x * 4u, d = threadIdx.x, p = pos[r];
    if ((p & 3u) != 3u) return;
    const uint32_t pb = p >> 2u, width = (idx_heads + 1u) * 128u, k_off = idx_heads * 128u + d;
    float mean = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t pk = pb * 4u + k;
        const uint16_t raw = (pk >= pos_start)
            ? idx_qkv[(size_t)(pk - pos_start) * width + k_off]
            : raw_cache[(size_t)(pk & 2047u) * 128u + d];
        mean += bf16_to_float(raw);
    }
    const float x = bf16_to_float(float_to_bf16(mean * 0.25f));
    const float ws = fn_wave_sum_dpp(x * x);
    if ((d & 31u) == 0u) smem[d >> 5u] = ws;
    __syncthreads();
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_v[d] = bf16_to_float(float_to_bf16(x * rsqrtf(tot / 128.0f + eps) * ik_norm[d]));
    __syncthreads();
    float y = s_v[d];
    if (d < 64u) {
        const uint32_t f = (d < 32u) ? d : (d - 32u);
        const float ang = (float)(pb * 4u) / powf(theta, (float)f * (1.0f / 32.0f));
        const float c = cosf(ang), s = sinf(ang);
        y = (d < 32u) ? (s_v[f] * c - s_v[f + 32u] * s) : (s_v[f] * s + s_v[f + 32u] * c);
    }
    pool_cache[(size_t)pb * 128u + d] = float_to_bf16(y);
}

void q4_tp2_w10_qsa_prefill_v2(
    const void *qg_bf16, const void *k_raw_bf16, const void *v_raw_bf16, const void *idx_qkv_bf16,
    const float *q_norm, const float *k_norm, const float *iq_norm, const float *ik_norm,
    void *k_cache_bf16, void *v_cache_bf16, void *idx_raw_cache_bf16, void *idx_pool_cache_bf16,
    const uint32_t *pos, void *out_bf16,
    uint32_t rows, uint32_t pos_start, uint32_t heads, uint32_t kv_heads, uint32_t idx_heads,
    uint32_t max_seq, int is_sparse, float scale, float theta, float eps,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (rows == 0u) return;
    const uint32_t k_groups = (kv_heads + 7u) / 8u;
    tf_fn_qk_rope_q16_bf16<<<(rows * k_groups + 7u) / 8u, 256u, 0, stream>>>(
        k_raw_bf16, (long long)(kv_heads * 256u), 256, k_norm, eps,
        (int)rows, (int)kv_heads, 256, theta, reinterpret_cast<const int *>(pos),
        k_cache_bf16, (long long)max_seq);
    const uint32_t first_r = (3u - (pos_start & 3u)) & 3u;
    const uint32_t n_pool = (rows > first_r) ? ((rows - first_r + 3u) >> 2u) : 0u;
    if (n_pool > 0u) {
        q4_w10_qsa_pool_only_k<<<n_pool, 128u, 0, stream>>>(
            static_cast<const uint16_t *>(idx_qkv_bf16), static_cast<const uint16_t *>(idx_raw_cache_bf16),
            ik_norm, pos, static_cast<uint16_t *>(idx_pool_cache_bf16), pos_start, first_r, idx_heads, theta, eps);
    }
    const uint32_t tail_keep = (pos_start + rows) & 3u;
    q4_w10_qsa_v_idxraw_k<<<(rows + 7u) / 8u, 256u, 0, stream>>>(
        static_cast<const uint16_t *>(v_raw_bf16), static_cast<const uint16_t *>(idx_qkv_bf16),
        pos, static_cast<uint16_t *>(v_cache_bf16), static_cast<uint16_t *>(idx_raw_cache_bf16),
        rows, tail_keep, kv_heads, idx_heads, max_seq);

    constexpr int kTop = 512;
    const uint32_t gqa = heads / kv_heads, gz = (gqa + 7u) / 8u;
    const uint32_t end_blk = (pos_start + rows) >> 2u;
    const uint32_t max_stride = (end_blk < 64u) ? 64u : ((end_blk + 63u) & ~63u);
    const size_t fixed_per_row = (size_t)idx_heads * 128u * 2u
                               + 520u * 4u + (size_t)max_stride * 2u + 256u;
    const size_t avail = (sc->arena_bytes > 16u * 1024u * 1024u) ? (sc->arena_bytes - 16u * 1024u * 1024u) : sc->arena_bytes;
    uint32_t chunk_cap = (uint32_t)(avail / fixed_per_row);
    if (chunk_cap > 8192u) chunk_cap = 8192u;
    chunk_cap &= ~15u;
    if (chunk_cap < 16u) chunk_cap = 16u;

    for (uint32_t r0 = 0u; r0 < rows; r0 += chunk_cap) {
        const uint32_t rc = (rows - r0 < chunk_cap) ? (rows - r0) : chunk_cap;
        const uint32_t chunk_pos0 = pos_start + r0;
        const uint32_t dense_n = is_sparse
            ? ((chunk_pos0 < 2051u) ? ((2051u - chunk_pos0 < rc) ? (2051u - chunk_pos0) : rc) : 0u) : rc;
        const uint32_t sp_n = rc - dense_n;
        const uint16_t *qg_c = static_cast<const uint16_t *>(qg_bf16) + (size_t)r0 * heads * 512u;
        uint16_t *out_c = static_cast<uint16_t *>(out_bf16) + (size_t)r0 * heads * 256u;

        size_t off = 0u;
        int *complete = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *ends     = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *count    = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        int *sparse   = (int *)(sc->arena + off); off += q4_qsa_align256(rc * sizeof(int));
        q4_w10_qsa_prep_pos_k<<<(rc + 255u) / 256u, 256u, 0, stream>>>(
            pos + r0, complete, ends, count, sparse, rc, (sp_n > 0u) ? 1 : 0);

        const uint32_t sp_pos0 = chunk_pos0 + dense_n;
        const uint32_t active_blk = (sp_n > 0u) ? ((sp_pos0 + sp_n) >> 2u) : 0u;
        const uint32_t stride_u = (active_blk < 64u) ? 64u : ((active_blk + 63u) & ~63u);
        const int compact = (active_blk <= 65535u) ? 2 : 1;
        const long long id_stride = (compact == 2) ? (long long)((kTop + 1) / 2 + 4) : (long long)(kTop + 4);
        const size_t q16_d_b = (dense_n > 0u) ? q4_qsa_align256((size_t)dense_n * heads * 256u * sizeof(uint16_t)) : 0u;
        const size_t sp_sc_b = (sp_n > 0u) ? q4_qsa_align256((size_t)sp_n * stride_u * sizeof(uint16_t)) : 0u;
        const uint32_t idx_sub = (sp_n > 0u && stride_u > 0u)
            ? ((sp_sc_b <= 32u * 1024u * 1024u) ? sp_n
               : ((32u * 1024u * 1024u / ((size_t)stride_u * sizeof(uint16_t))) & ~63u))
            : 0u;
        const uint32_t idx_sub_c = (idx_sub >= 256u) ? ((idx_sub < sp_n) ? idx_sub : sp_n) : sp_n;
        const size_t iq_alloc_b = (sp_n > 0u) ? q4_qsa_align256((size_t)idx_sub_c * idx_heads * 128u * sizeof(uint16_t)) : 0u;
        const size_t sc_alloc_b = (sp_n > 0u) ? q4_qsa_align256((size_t)idx_sub_c * stride_u * sizeof(uint16_t)) : 0u;
        const size_t sp_id_b = (sp_n > 0u) ? q4_qsa_align256((size_t)sp_n * (size_t)id_stride * sizeof(int)) : 0u;
        const bool overlap_idx = (dense_n > 0u && sp_n > 0u && idx_sub_c == sp_n && sc->aux_stream != nullptr
                                  && sc->aux_stream != stream && sc->wy_ready[0] != nullptr
                                  && sc->wy_free[0] != nullptr
                                  && off + q16_d_b + iq_alloc_b + sc_alloc_b + sp_id_b <= sc->arena_bytes);
        uint16_t *q16_d = (dense_n > 0u) ? (uint16_t *)(sc->arena + off) : nullptr;
        const size_t sp_off0 = overlap_idx ? (off + q16_d_b) : off;
        uint16_t *iq16 = nullptr, *scores_u16 = nullptr;
        int *ids = nullptr;
        if (sp_n > 0u) {
            size_t so = sp_off0;
            iq16 = (uint16_t *)(sc->arena + so); so += iq_alloc_b;
            scores_u16 = (uint16_t *)(sc->arena + so); so += sc_alloc_b;
            ids = (int *)(sc->arena + so);
        }
        auto launch_idx_sub = [&](uint32_t sub_off, uint32_t sub_n, uint16_t *s_iq, uint16_t *s_sc, int *s_id, hipStream_t idx_s) {
            const uint32_t g_r0 = r0 + sub_off;
            const uint16_t *iq_raw = static_cast<const uint16_t *>(idx_qkv_bf16) + (size_t)g_r0 * (idx_heads + 1u) * 128u;
            const uint32_t iq_groups = (idx_heads + 3u) / 4u;
            tf_fn_qk_rope_q16_bf16<<<(sub_n * iq_groups + 7u) / 8u, 256u, 0, idx_s>>>(
                iq_raw, (long long)((idx_heads + 1u) * 128u), 128, iq_norm, eps,
                (int)sub_n, (int)idx_heads, 128, theta, reinterpret_cast<const int *>(pos + g_r0), s_iq, 0);
            const uint32_t tiles = (sub_n + 63u) / 64u;
            uint32_t segs = (256u + tiles - 1u) / tiles;
            const uint32_t min_segs = (stride_u + 32767u) / 32768u, max_segs = stride_u / 64u;
            if (segs < min_segs) segs = min_segs;
            if (segs > max_segs) segs = max_segs;
            if (segs == 0u) segs = 1u;
            const uint32_t seg_blocks = (((stride_u + segs - 1u) / segs) + 63u) & ~63u;
            const size_t sub_sc_b = (size_t)sub_n * stride_u * sizeof(uint16_t);
            if (sub_sc_b <= 32u * 1024u * 1024u) {
                q4_tp2_p6_idx_keys_wmma12_bf16_k<false><<<dim3(tiles, segs, 1u), 256u, 0, idx_s>>>(
                    s_iq, idx_pool_cache_bf16, complete + sub_off, s_sc, (long long)stride_u, (int)sub_n, kTop, (int)seg_blocks);
            } else {
                q4_tp2_p6_idx_keys_wmma12_bf16_k<true><<<dim3(tiles, segs, 1u), 256u, 0, idx_s>>>(
                    s_iq, idx_pool_cache_bf16, complete + sub_off, s_sc, (long long)stride_u, (int)sub_n, kTop, (int)seg_blocks);
            }
            tf_fn_idx_keys_select_bf16<<<(sub_n + 3u) / 4u, 128u, 0, idx_s>>>(
                s_sc, s_iq, idx_pool_cache_bf16, (long long)stride_u, complete + sub_off, ends + sub_off,
                s_id, id_stride, count + sub_off, sparse + sub_off, (int)sub_n, kTop, 4, 1, compact);
        };
        auto launch_sp_sub = [&](uint32_t sub_off, uint32_t sub_n, const int *s_id) {
            const uint16_t *qg_sp = qg_c + (size_t)sub_off * heads * 512u;
            uint16_t *out_sp = out_c + (size_t)sub_off * heads * 256u;
            const uint32_t rp = (chunk_pos0 + sub_off) & 1u;
            tf_fn_sparse_pair_wmma12_bf16<<<dim3((sub_n + rp + 7u) / 8u, kv_heads, gz), 128u, 0, stream>>>(
                qg_sp, k_cache_bf16, v_cache_bf16, s_id, id_stride, count + sub_off, sparse + sub_off,
                qg_sp, nullptr, out_sp, (int)sub_n, (int)heads, (int)kv_heads, (long long)max_seq, scale,
                kTop, (int)rp, compact, q_norm, eps, theta, reinterpret_cast<const int *>(pos + r0 + sub_off));
        };

        if (overlap_idx) {
            (void)hipEventRecord(sc->wy_ready[0], stream);
            (void)hipStreamWaitEvent(sc->aux_stream, sc->wy_ready[0], 0);
            launch_idx_sub(dense_n, sp_n, iq16, scores_u16, ids, sc->aux_stream);
            (void)hipEventRecord(sc->wy_free[0], sc->aux_stream);
        }
        if (dense_n > 0u) {
            const uint32_t q_groups = (heads + 7u) / 8u;
            tf_fn_qk_rope_q16_bf16<<<(dense_n * q_groups + 7u) / 8u, 256u, 0, stream>>>(
                qg_c, (long long)(heads * 512u), 512, q_norm, eps,
                (int)dense_n, (int)heads, 256, theta, reinterpret_cast<const int *>(pos + r0), q16_d, 0);
            tf_fn_dense_attn_wmma12_bf16<<<dim3((dense_n + 15u) / 16u, kv_heads, gz), 256u, 0, stream>>>(
                q16_d, k_cache_bf16, v_cache_bf16, count, sparse, qg_c, nullptr, out_c,
                (int)dense_n, (int)heads, (int)kv_heads, (long long)max_seq, scale);
        }
        if (sp_n > 0u) {
            if (overlap_idx) {
                (void)hipStreamWaitEvent(stream, sc->wy_free[0], 0);
            } else {
                for (uint32_t s0 = 0u; s0 < sp_n; s0 += idx_sub_c) {
                    const uint32_t sn = (sp_n - s0 < idx_sub_c) ? (sp_n - s0) : idx_sub_c;
                    launch_idx_sub(dense_n + s0, sn, iq16, scores_u16, ids + (size_t)s0 * (size_t)id_stride, stream);
                }
            }
            launch_sp_sub(dense_n, sp_n, ids);
        }
    }
}
