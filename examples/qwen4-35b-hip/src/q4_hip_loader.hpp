/*
 * q4_hip_loader.hpp — Q4Backend definition, TP=1/TP=2 weight loader, and GPU scratch allocator.
 */
#ifndef Q4_HIP_LOADER_HPP
#define Q4_HIP_LOADER_HPP

#include "q4_hip_common.hpp"
#include "q4_hip_math.hpp"
#include "q4_hip_exl3.hpp"
#include "q4_hip_attn.hpp"
#include "q4_hip_gdn_wy.hpp"
#include "q4_hip_qsa_idx.hpp"
#include "q4_hip_batch_verify.hpp"
#include "q4_hip_moe.hpp"
#include "q4_hip_dflash.hpp"
#include "q4_w10_setup.hpp"
#include "q4_hip_fast_proj.hpp"
#include "q4_hip_logits_pruned.hpp"
#include "q4_hip_pp2.hpp"
#include "../../qwen4-35b-hip-tp2/src/q4_tp2_comm.hpp"

#include <chrono>
#include <vector>

static constexpr uint32_t Q4_H_ROW_STRIDE    = 2176u;
static constexpr uint32_t Q4_H_STREAM_PAD    = 256u;
static constexpr uint32_t Q4_MAX_VERIFY_ROWS = 8u;
static constexpr uint32_t Q4_TAP_RING_ROWS   = 2048u;
static constexpr uint32_t Q4_GRAPH_CACHE_CAP = 256u;
static constexpr uint32_t Q4_QSA_SPLITS      = 16u;

struct Q4PleNextPrefetch {
    const uint32_t *toks;
    uint32_t        slot_id;
    uint32_t        count;
    uint32_t        buf_idx;
    int             active;
};

struct Q4GraphKey {
    uint32_t mode;
    uint32_t num_slots;
    uint32_t total_tokens;
    uint32_t flags;
    uint32_t top_k;
    uint8_t  is_sparse;
    uint8_t  valid;
    uint16_t _pad;
};

struct Q4StepHostBuf {
    uint32_t         tokens[2][Q4_PREFILL_CHUNK];
    uint32_t         pos[2][Q4_PREFILL_CHUNK];
    uint16_t        *rings[2][Q4_PREFILL_CHUNK];
    Q4SlotExecMeta   slot_meta;
    Q4SlotCommitMeta commit_meta;
    uint32_t         ple_ids[2][Q4_PREFILL_CHUNK * Q4_NGRAM_HEADS];
    uint32_t         out_tokens[64u];
    uint32_t         out_top_ids[64u * 64u];
    float            out_top_vals[64u * 64u], out_lse[64u];
};

struct Q4GraphEntry {
    Q4GraphKey     key;
    hipGraph_t     graph;
    hipGraphExec_t exec;
    hipGraph_t     graph_b;
    hipGraphExec_t exec_b;
};

struct Q4Backend {
    uint32_t       device_index;
    uint32_t       max_slots;
    uint32_t       max_seq_len;
    Q4Topo         topo;
    Q4Config       cfg;
    int            has_real_weights;
    size_t         weight_vram_bytes;
    hipStream_t    stream;
    Q4Tp2Comm      comm;
    Q4Pp2Comm      pp2;

    /* Local (possibly TP=2 sharded or PP=2 stage-sliced) dimensions */
    uint32_t       layer_start, layer_end, local_gdn_layers, local_qsa_layers;
    uint32_t       gdn_k_heads, gdn_v_heads, gdn_kw, gdn_vw, gdn_conv_ch;
    uint32_t       qsa_q_heads, qsa_kv_heads, sh_inter_local, vocab_start, vocab_local;

    /* Embeddings (BF16 or INT8_W32) + PLE + 40 layers + final HC + lm_head */
    uint32_t       embed_kind;
    void          *embed_w;
    void          *embed_scales;
    Q4DevPle       ple;
    const Q4StIndex *st_ref;
    Q4DevLayer     layers[Q4_MAX_LAYERS];
    Q4DevHc        final_hc;
    Q4DevProj      lm_head;
    const Q4DevProj *lm_head_i4_ref;
    Q4W10HeadScreen head_screen;
    int            has_lm_head;

    /* Slots (GPU buffers allocated lazily on first slot_alloc) */
    Q4HipSlot      slots[Q4_MAX_SLOTS];
    uint32_t       tap_layer_map[Q4_MAX_LAYERS]; /* 1..5 if layer captures DFlash2 tap (0 = none) */

    /* Reusable GPU scratch sized for Q4_PREFILL_CHUNK rows */
    uint32_t       scratch_cap;
    uint8_t       *d_scratch_slab;
    uint32_t      *d_token_ids;
    uint32_t      *d_pos;
    uint16_t        **d_slot_rings;  /* [Q4_PREFILL_CHUNK] device array of tap_ring ptrs */
    Q4SlotExecMeta   *d_slot_meta;   /* device slot-agnostic execution metadata */
    Q4SlotCommitMeta *d_commit_meta; /* device batched verify-commit metadata */
    uint16_t      *d_h, *d_h_alt, *d_x_norm;
    float         *d_part_sq, *d_hc_rinv;
    Q4W10Scratch   w10;
    float         *d_hc_down, *d_hc_inj_f32, *d_hc_up;
    uint16_t      *d_hc_act, *d_hc_inj, *d_mixed, *d_branch_bf16;
    uint32_t      *d_hc_done;
    float         *d_branch_f32;
    _Float16      *d_xh;

    /* PLE & zero-alloc double-buffered async pipeline scratch */
    hipStream_t    ple_stream;
    hipEvent_t     ple_ready_ev[2], ple_use_done[2], chunk_h2d_done[2];
    uint8_t        ple_use_armed[2], ple_h2d_armed[2], chunk_h2d_armed[2];
    int            ple_async_inflight;
    uint32_t       ple_cur_buf;
    Q4PleNextPrefetch ple_next;
    Q4StepHostBuf *h_step_pinned;
    uint16_t      *h_ple_pinned, *h_ple_pinned_buf[2];
    uint16_t      *d_ple_emb, *d_ple_emb_buf[2];
    uint16_t      *d_ple_kv, *d_ple_gated, *d_ple_normed, *d_ple_conv_in;

    /* GDN / QSA scratch */
    uint16_t      *d_qkv, *d_z, *d_a, *d_b, *d_attn_out, *d_idx_qkv;
    float         *d_q_f32, *d_k_f32, *d_v_f32, *d_gate_f32, *d_beta_f32, *d_gdn_y;
    float         *d_idx_q_f32, *d_idx_scores, *d_qsa_part_o, *d_qsa_part_ml;
    uint32_t      *d_sel_blocks, *d_sel_counts;
    Q4GdnWyBufs    gdn_wy;

    /* MoE scratch */
    float         *d_router_logits, *d_top_w, *d_sh_gate, *d_sh_out, *d_moe_down_tmp;
    uint32_t      *d_top_ids;
    _Float16      *d_moe_mid_xh;
    uint16_t      *d_sh_g, *d_sh_u;
    Q4MoePrefillBufs moe_pb;

    /* Logits / 2-stage split-V reduction scratch (sharded 50/50 on TP=2!) */
    uint32_t       max_logit_rows;
    uint16_t      *d_logit_in;       /* [max_logit_rows, D] BF16 */
    float         *d_logits;         /* [max_logit_rows, vocab_local] F32 */
    float         *d_part_max;       /* [max_logit_rows, 64] F32 */
    uint32_t      *d_part_idx;       /* [max_logit_rows, 64] */
    double        *d_part_sum;       /* [max_logit_rows, 64] F64 */
    uint32_t      *d_part_top_ids;   /* [max_logit_rows, 64, 64] */
    float         *d_part_top_vals;  /* [max_logit_rows, 64, 64] */
    uint32_t      *d_out_tokens;     /* [max_logit_rows] */
    float         *d_out_max;        /* [max_logit_rows] */
    float         *d_out_lse;        /* [max_logit_rows] */
    uint32_t      *d_out_top_ids;    /* [max_logit_rows, 64] */
    float         *d_out_top_vals;   /* [max_logit_rows, 64] */

    /* Single-graph HIP graph cache for decode & verify */
    Q4GraphEntry   graphs[Q4_GRAPH_CACHE_CAP];
    uint32_t       graph_evict_next;
    uint8_t        warmup_capture_only;
    uint8_t        warmup_defer_instantiate;
    uint64_t       total_graphs_replayed;
    uint64_t       total_steps;
};

static inline void q4_free_proj(Q4DevProj *p) {
    if (p->w) (void)hipFree(p->w);
    if (p->suh) (void)hipFree(p->suh);
    if (p->svh) (void)hipFree(p->svh);
    memset(p, 0, sizeof(*p));
}

static void q4_hip_clear_graphs(Q4Backend *be) {
    for (uint32_t i = 0u; i < Q4_GRAPH_CACHE_CAP; ++i) {
        if (be->graphs[i].exec) (void)hipGraphExecDestroy(be->graphs[i].exec);
        if (be->graphs[i].graph) (void)hipGraphDestroy(be->graphs[i].graph);
        if (be->graphs[i].exec_b) (void)hipGraphExecDestroy(be->graphs[i].exec_b);
        if (be->graphs[i].graph_b) (void)hipGraphDestroy(be->graphs[i].graph_b);
        memset(&be->graphs[i], 0, sizeof(be->graphs[i]));
    }
}

/* Lookup cached graph or allocate eviction slot (1-shot prefills excluded upstream via graph_ok). */
static inline int q4_graph_lookup_or_plan(
    Q4Backend *be, const Q4GraphKey &key, int *out_found, int *out_slot
) {
    int found = -1, free_idx = -1;
    for (uint32_t g = 0u; g < Q4_GRAPH_CACHE_CAP; ++g) {
        if (be->graphs[g].key.valid && memcmp(&be->graphs[g].key, &key, sizeof(key)) == 0) { found = (int)g; break; }
        if (free_idx < 0 && !be->graphs[g].key.valid) free_idx = (int)g;
    }
    *out_found = found;
    if (found >= 0) { *out_slot = found; return 1; }
    if (free_idx < 0) {
        free_idx = (int)(be->graph_evict_next % Q4_GRAPH_CACHE_CAP);
        be->graph_evict_next = (be->graph_evict_next + 1u) % Q4_GRAPH_CACHE_CAP;
    }
    *out_slot = free_idx;
    return 1;
}

static SfStatus q4_load_hc(
    const Q4StIndex *st, const char *prefix, int has_inject,
    Q4DevHc *hc, Q4FastLoadCtx *fl, hipStream_t stream,
    size_t *bytes, char *err, size_t err_cap
) {
    char key[256];
    hc->has_inject = (uint32_t)has_inject;
    snprintf(key, sizeof(key), "%s.hc_norm.weight", prefix);
    SfStatus s = q4_upload_f32_vec_fast(st, key, 0u, 8192u, 1, &hc->hc_norm, fl, stream, bytes, err, err_cap);
    if (s != SF_OK) return s;

    /* Prefer GPU-quantized Wave 10 packed INT8 WMMA HC weights (zero duplicate VRAM). */
    if (fl != nullptr && stream != nullptr) {
        s = q4_w10_load_hc_weights_gpu(st, prefix, has_inject, &hc->w10, fl, stream, bytes, err, err_cap);
        if (s != SF_OK) return s;
        if (hc->w10.dn_q != nullptr) return SF_OK;
    }
    s = q4_w10_load_hc_weights(st, prefix, has_inject, &hc->w10, bytes, err, err_cap);
    if (s != SF_OK) return s;
    if (hc->w10.dn_q != nullptr) return SF_OK;

    snprintf(key, sizeof(key), "%s.input_mix_weight_down", prefix);
    s = q4_upload_proj_hc_i8(st, key, &hc->down, bytes, err, err_cap);
    if (s != SF_OK) return s;
    if (has_inject) {
        snprintf(key, sizeof(key), "%s.block_inject_weight", prefix);
        s = q4_upload_proj(st, key, 1, nullptr, 0u, 0u, 0u, &hc->inject, bytes, err, err_cap);
        if (s != SF_OK) return s;
    }
    snprintf(key, sizeof(key), "%s.input_mix_weight_up", prefix);
    return q4_upload_proj_hc_i8(st, key, &hc->up, bytes, err, err_cap);
}

static SfStatus q4_hip_alloc_scratch(Q4Backend *be, char *err, size_t err_cap) {
    const uint32_t M = Q4_PREFILL_CHUNK;
    const uint32_t D = be->cfg.hidden_size;
    const uint32_t max_blk = (be->max_seq_len + 3u) / 4u;
    be->scratch_cap = M;
    be->max_logit_rows = 64u;

    SfStatus s = q4_w10_alloc_scratch(&be->w10, err, err_cap);
    if (s != SF_OK) return s;
#ifdef Q4_ENABLE_TP2
    const uint32_t M_dec = M, M_f32 = M;
#else
    const bool has_planar = (be->topo.tp_size <= 1u && be->w10.arena != nullptr
        && be->layers[be->layer_start].ahc.w10.dn_q != nullptr && be->layers[be->layer_start].moe.w10.ready != 0u);
    const uint32_t M_dec = has_planar ? 128u : M, M_f32 = (be->topo.tp_size > 1u) ? M : 64u;
#endif
    const size_t h_elems = (size_t)4u * ((size_t)M * Q4_H_ROW_STRIDE + Q4_H_STREAM_PAD);
    auto am_all = [&](uint8_t *slab, size_t *out_off) -> SfStatus {
        size_t off = 0u;
        auto am = [&](auto **ptr, size_t count) -> SfStatus {
            const size_t nb = count * sizeof(**ptr);
#ifdef Q4_ENABLE_TP2
            (void)slab; (void)off; Q4_HIP_CK(hipMalloc((void **)ptr, nb), err, err_cap);
#else
            auto *t = *ptr;
            if (slab != nullptr) *ptr = reinterpret_cast<decltype(t)>(slab + off);
            off = (off + nb + 255u) & ~size_t(255u);
#endif
            return SF_OK;
        };
        SfStatus st_a = SF_OK;
        if ((st_a = am(&be->d_token_ids, M)) != SF_OK || (st_a = am(&be->d_pos, M)) != SF_OK
            || (st_a = am(&be->d_slot_rings, M)) != SF_OK || (st_a = am(&be->d_slot_meta, 1u)) != SF_OK
            || (st_a = am(&be->d_commit_meta, 1u)) != SF_OK || (st_a = am(&be->d_h, h_elems)) != SF_OK
            || (st_a = am(&be->d_h_alt, (size_t)64u * 4u * D)) != SF_OK
            || (st_a = am(&be->d_x_norm, (size_t)M_dec * 4u * D)) != SF_OK
            || (st_a = am(&be->d_part_sq, (size_t)M * 4u * 16u)) != SF_OK
            || (st_a = am(&be->d_hc_rinv, (size_t)M * 4u)) != SF_OK
            || (st_a = am(&be->d_hc_down, (size_t)M_dec * 256u)) != SF_OK
            || (st_a = am(&be->d_hc_inj_f32, (size_t)M_dec * 4u * 8u)) != SF_OK
            || (st_a = am(&be->d_hc_act, (size_t)M * 256u)) != SF_OK
            || (st_a = am(&be->d_hc_inj, (size_t)2u * M * 4u)) != SF_OK
            || (st_a = am(&be->d_hc_done, 32u)) != SF_OK
            || (st_a = am(&be->d_hc_up, (size_t)64u * 4u * D)) != SF_OK || (st_a = am(&be->d_mixed, (size_t)M * D)) != SF_OK
            || (st_a = am(&be->d_branch_bf16, (size_t)M * D)) != SF_OK || (st_a = am(&be->d_branch_f32, (size_t)M_f32 * D)) != SF_OK
            || (st_a = am(&be->d_xh, (size_t)64u * 8192u)) != SF_OK
            || (st_a = am(&be->d_ple_emb_buf[0], (size_t)M * D)) != SF_OK
            || (st_a = am(&be->d_ple_emb_buf[1], (size_t)M * D)) != SF_OK
            || (st_a = am(&be->d_ple_kv, (size_t)M_dec * 5u * D)) != SF_OK
            || (st_a = am(&be->d_ple_gated, (size_t)M_dec * 4u * D)) != SF_OK
            || (st_a = am(&be->d_ple_normed, (size_t)M_dec * 4u * D)) != SF_OK || (st_a = am(&be->d_ple_conv_in, (size_t)(M_dec + 9u) * 4u * D)) != SF_OK
            || (st_a = am(&be->d_qkv, (size_t)M * 8192u)) != SF_OK || (st_a = am(&be->d_z, (size_t)M * 4096u)) != SF_OK
            || (st_a = am(&be->d_a, (size_t)M * 32u)) != SF_OK || (st_a = am(&be->d_b, (size_t)M * 32u)) != SF_OK
            || (st_a = am(&be->d_q_f32, (size_t)M_dec * 4096u)) != SF_OK || (st_a = am(&be->d_k_f32, (size_t)M_dec * 2048u)) != SF_OK
            || (st_a = am(&be->d_v_f32, (size_t)M_dec * 4096u)) != SF_OK || (st_a = am(&be->d_gate_f32, (size_t)M_dec * 32u)) != SF_OK
            || (st_a = am(&be->d_beta_f32, (size_t)M_dec * 32u)) != SF_OK || (st_a = am(&be->d_gdn_y, (size_t)M_dec * 4096u)) != SF_OK
            || (st_a = am(&be->d_attn_out, (size_t)M * 4096u)) != SF_OK || (st_a = am(&be->d_idx_qkv, (size_t)M * 640u)) != SF_OK
            || (st_a = am(&be->d_idx_q_f32, (size_t)M_dec * 512u)) != SF_OK || (st_a = am(&be->d_idx_scores, (size_t)16u * max_blk)) != SF_OK
            || (st_a = am(&be->d_sel_blocks, (size_t)16u * Q4_QSA_TOP_BLOCKS)) != SF_OK || (st_a = am(&be->d_sel_counts, 16u)) != SF_OK
            || (st_a = am(&be->d_qsa_part_o, 1u)) != SF_OK || (st_a = am(&be->d_qsa_part_ml, 1u)) != SF_OK
            || (st_a = am(&be->d_router_logits, (size_t)M_dec * 288u)) != SF_OK || (st_a = am(&be->d_top_ids, (size_t)M * 8u)) != SF_OK
            || (st_a = am(&be->d_top_w, (size_t)M * 9u)) != SF_OK || (st_a = am(&be->d_moe_mid_xh, (size_t)64u * 8u * 512u)) != SF_OK
            || (st_a = am(&be->d_sh_g, (size_t)64u * 512u)) != SF_OK || (st_a = am(&be->d_sh_u, (size_t)64u * 512u)) != SF_OK
            || (st_a = am(&be->d_sh_gate, M)) != SF_OK || (st_a = am(&be->d_sh_out, (size_t)64u * D)) != SF_OK
            || (st_a = am(&be->d_moe_down_tmp, (size_t)64u * 9u * D)) != SF_OK || (st_a = am(&be->moe_pb.sort_slots, (size_t)64u * 8u)) != SF_OK
            || (st_a = am(&be->moe_pb.tile_le, 512u)) != SF_OK || (st_a = am(&be->moe_pb.tile_start, 512u)) != SF_OK
            || (st_a = am(&be->moe_pb.tile_len, 512u)) != SF_OK || (st_a = am(&be->moe_pb.num_tiles, 1u)) != SF_OK) return st_a;
        if (be->has_lm_head) {
            const size_t lr = be->max_logit_rows;
            if ((st_a = am(&be->d_logit_in, lr * D)) != SF_OK || (st_a = am(&be->d_logits, lr * be->vocab_local)) != SF_OK
                || (st_a = am(&be->d_part_max, lr * Q4_LOGIT_SPLITS)) != SF_OK || (st_a = am(&be->d_part_idx, lr * Q4_LOGIT_SPLITS)) != SF_OK
                || (st_a = am(&be->d_part_sum, lr * Q4_LOGIT_SPLITS)) != SF_OK || (st_a = am(&be->d_part_top_ids, lr * Q4_LOGIT_SPLITS * 64u)) != SF_OK
                || (st_a = am(&be->d_part_top_vals, lr * Q4_LOGIT_SPLITS * 64u)) != SF_OK || (st_a = am(&be->d_out_tokens, lr)) != SF_OK
                || (st_a = am(&be->d_out_max, lr)) != SF_OK || (st_a = am(&be->d_out_lse, lr)) != SF_OK
                || (st_a = am(&be->d_out_top_ids, lr * 64u)) != SF_OK || (st_a = am(&be->d_out_top_vals, lr * 64u)) != SF_OK) return st_a;
        }
        if (out_off != nullptr) *out_off = off;
        return SF_OK;
    };
#ifdef Q4_ENABLE_TP2
    if ((s = am_all(nullptr, nullptr)) != SF_OK) return s;
#else
    size_t slab_bytes = 0u;
    if ((s = am_all(nullptr, &slab_bytes)) != SF_OK) return s;
    Q4_HIP_CK(hipMalloc((void **)&be->d_scratch_slab, slab_bytes), err, err_cap);
    if ((s = am_all(be->d_scratch_slab, nullptr)) != SF_OK) return s;
#endif
    Q4_HIP_CK(hipMemsetAsync(be->d_hc_done, 0, 32u * sizeof(uint32_t), be->stream), err, err_cap);
    Q4_HIP_CK(hipHostMalloc((void **)&be->h_step_pinned, sizeof(Q4StepHostBuf), 0), err, err_cap);
    for (int bi = 0; bi < 2; ++bi) {
        if (be->h_ple_pinned_buf[bi] == nullptr) {
            Q4_HIP_CK(hipHostMalloc((void **)&be->h_ple_pinned_buf[bi], (size_t)M * D * 2u, 0), err, err_cap);
        }
        Q4_HIP_CK(hipMemsetAsync(be->d_ple_emb_buf[bi], 0, (size_t)M * D * 2u, be->stream), err, err_cap);
    }
    be->h_ple_pinned = be->h_ple_pinned_buf[0]; be->d_ple_emb = be->d_ple_emb_buf[0];
    if (be->w10.arena == nullptr && (s = q4_gdn_wy_alloc(&be->gdn_wy, M, be->gdn_v_heads, err, err_cap)) != SF_OK) return s;
    if (be->has_lm_head && be->lm_head.kind == Q4_PROJ_EXL3) {
        const uint32_t hl = be->lm_head.k_bits * 2u;
        const bool sup = (be->lm_head.K > 0u && be->lm_head.K <= 4096u && (be->lm_head.K & 127u) == 0u
            && be->lm_head.N > 0u && (be->lm_head.N & 127u) == 0u && (be->lm_head.N >> 7u) <= 2048u
            && (hl == 8u || hl == 10u || hl == 12u || hl == 16u));
        if (!q4_w10_head_screen_build(be->lm_head.w, be->lm_head.suh, be->lm_head.svh, hl, be->lm_head.K,
                be->lm_head.N, be->max_logit_rows, &be->head_screen, &be->weight_vram_bytes, be->stream)
            && sup && be->topo.tp_size > 1u) {
            snprintf(err, err_cap, "head_screen build failed on rank %u", be->topo.tp_rank);
            return SF_ERR_OUT_OF_MEMORY;
        }
    }
    return SF_OK;
}

static SfStatus q4_hip_load_all_weights(
    Q4Backend *be, const char *model_dir, const Q4StIndex *st, char *err, size_t err_cap
) {
    const uint32_t tp = (be->topo.tp_size > 1u) ? be->topo.tp_size : 1u;
    const uint32_t rank = be->topo.tp_rank;
    size_t *vb = &be->weight_vram_bytes;
    *vb = 0u;
    q4_fast_load_madvise(st);
    Q4ShardWarmer warmer;
#ifdef Q4_ENABLE_TP2
    warmer.start(model_dir, st, 0u, 0);
#else
    warmer.start(model_dir, st, 3072ULL * 1024ULL * 1024ULL, 1);
#endif
    const size_t ple_pin_b = (size_t)Q4_PREFILL_CHUNK * be->cfg.hidden_size * 2u;
    for (int bi = 0; bi < 2; ++bi) {
        if (be->h_ple_pinned_buf[bi] == nullptr) {
            Q4_HIP_CK(hipHostMalloc((void **)&be->h_ple_pinned_buf[bi], ple_pin_b, 0), err, err_cap);
        }
    }
    Q4FastLoadCtx fl;
    fl.init(4u * 1024u * 1024u, 16u);
    fl.borrow_pin(be->h_ple_pinned_buf[0], be->h_ple_pinned_buf[1], ple_pin_b);
#if defined(__linux__) && !defined(Q4_ENABLE_TP2)
    fl.read_bytes = &warmer.loader_done;
#endif
    struct Q4FlGuard {
        Q4FastLoadCtx *p; hipStream_t s;
        ~Q4FlGuard() { p->destroy(s); }
    } fl_guard{ &fl, be->stream };

    /* 1. Embeddings (BF16 or INT8_W32) */
    Q4TensorView tv_emb{}, tv_esc{};
    if (q4_st_find_lm(st, "embed_tokens.int8_w32", &tv_emb)
        && q4_st_find_lm(st, "embed_tokens.int8_w32_scales", &tv_esc)) {
        be->embed_kind = Q4_PROJ_INT8_W32;
        SfStatus s = fl.upload_tv_parallel_async(&tv_emb, &be->embed_w, be->stream, vb, err, err_cap);
        if (s != SF_OK) return s;
        if ((s = fl.upload_tv_parallel_async(&tv_esc, &be->embed_scales, be->stream, vb, err, err_cap)) != SF_OK) return s;
    } else if (q4_st_find_lm(st, "embed_tokens.weight", &tv_emb)) {
        be->embed_kind = Q4_PROJ_BF16;
        SfStatus s = fl.upload_tv_parallel_async(&tv_emb, &be->embed_w, be->stream, vb, err, err_cap);
        if (s != SF_OK) return s;
    } else { snprintf(err, err_cap, "missing embed_tokens"); return SF_ERR_WEIGHTS; }

    /* 2. Pipelined Layer-by-Layer Load (dense + HC + MoE slab + MoE table + W128 convert
     *    overlapped directly with Q4ShardWarmer NVMe reads of subsequent layers!). */
    float *d_wtmp = nullptr;
    size_t d_wtmp_cap = 0u;
    SfStatus s = SF_OK;
#ifndef Q4_ENABLE_TP2
    std::vector<void *> defer_free;
#endif
    uint32_t ple_lid = be->cfg.ple.layer_id;
    bool ple_wanted = false;
    {
        char pk[256]; Q4TensorView probe{};
        snprintf(pk, sizeof(pk), "layers.%u.ple.key_proj.weight", ple_lid);
        if (!q4_st_find_lm(st, pk, &probe) && ple_lid > 0u) {
            snprintf(pk, sizeof(pk), "layers.%u.ple.key_proj.weight", ple_lid - 1u);
            if (q4_st_find_lm(st, pk, &probe)) ple_lid -= 1u;
        }
        ple_wanted = (be->topo.pp_rank == 0u && st->ple_num_shards > 0u && q4_st_find_lm(st, pk, &probe));
    }
    auto load_ple = [&]() -> SfStatus {
        char k1[256], k2[256];
        be->ple.enabled = 1u;
        be->ple.layer_id = ple_lid;
        snprintf(k1, sizeof(k1), "layers.%u.ple.key_proj.weight", ple_lid);
        snprintf(k2, sizeof(k2), "layers.%u.ple.value_proj.weight", ple_lid);
        SfStatus ps = q4_upload_stacked_f16_proj_fast(st, k1, k2, &be->ple.kv_proj, &fl, be->stream, vb, err, err_cap);
        if (ps != SF_OK) return ps;
        snprintf(k1, sizeof(k1), "layers.%u.ple.norm_key.weight", ple_lid);
        if ((ps = q4_upload_f32_vec_fast(st, k1, 0u, 8192u, 1, &be->ple.key_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) return ps;
        snprintf(k1, sizeof(k1), "layers.%u.ple.norm_query.weight", ple_lid);
        if ((ps = q4_upload_f32_vec_fast(st, k1, 0u, 8192u, 1, &be->ple.query_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) return ps;
        snprintf(k1, sizeof(k1), "layers.%u.ple.norm_conv.weight", ple_lid);
        if ((ps = q4_upload_f32_vec_fast(st, k1, 0u, 8192u, 1, &be->ple.conv_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) return ps;
        snprintf(k1, sizeof(k1), "layers.%u.ple.conv1d.weight", ple_lid);
        if ((ps = q4_upload_f32_vec_fast(st, k1, 0u, 8192u * 4u, 0, &be->ple.conv_w, &fl, be->stream, vb, err, err_cap)) != SF_OK) return ps;
        be->st_ref = st;
        return SF_OK;
    };
    uint32_t gdn_idx = 0u, qsa_idx = 0u;
    for (uint32_t i = be->layer_start; i < be->layer_end; ++i) {
        if (ple_wanted && !be->ple.enabled && i == ple_lid) {
            if ((s = load_ple()) != SF_OK) goto load_done;
        }
        Q4DevLayer *L = &be->layers[i];
        L->is_full_attn = (be->cfg.layer_types[i] == Q4_LAYER_FULL_QSA) ? 1u : 0u;
        L->type_index = L->is_full_attn ? qsa_idx++ : gdn_idx++;
        char pfx[128];
        snprintf(pfx, sizeof(pfx), "layers.%u.attn_hyper_connection", i);
        if ((s = q4_load_hc(st, pfx, 1, &L->ahc, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp_hyper_connection", i);
        if ((s = q4_load_hc(st, pfx, 1, &L->mhc, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;

        if (!L->is_full_attn) {
            /* GDN: TP=2 shards Q[2048]->1024, K[2048]->1024, V[4096]->2048, Z[4096]->2048, A/B[32]->16 */
            Q4SliceSpan qkv_sp[3] = {
                { rank * be->gdn_kw, be->gdn_kw },
                { 2048u + rank * be->gdn_kw, be->gdn_kw },
                { 4096u + rank * be->gdn_vw, be->gdn_vw }
            };
            Q4SliceSpan z_sp = { rank * be->gdn_vw, be->gdn_vw };
            Q4SliceSpan ab_sp = { rank * be->gdn_v_heads, be->gdn_v_heads };
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_qkv", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? qkv_sp : nullptr, (tp > 1u) ? 3u : 0u, 0u, 0u, &L->gdn.in_qkv, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_z", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &z_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->gdn.in_z, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_a", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &ab_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->gdn.in_a, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_b", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &ab_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->gdn.in_b, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.out_proj", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, nullptr, 0u, rank * be->gdn_vw, (tp > 1u) ? be->gdn_vw : 0u, &L->gdn.out_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;

            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.conv1d.weight", i);
            Q4TensorView tv_c{};
            if (!q4_st_find_lm(st, pfx, &tv_c)) { snprintf(err, err_cap, "missing %s", pfx); s = SF_ERR_WEIGHTS; goto load_done; }
            std::vector<float> cf(8192u * 4u);
            if ((s = q4_st_read_f32(&tv_c, cf.data(), 8192u * 4u, 0)) != SF_OK) goto load_done;
            std::vector<float> cl((size_t)be->gdn_conv_ch * 4u);
            if (tp == 1u) {
                memcpy(cl.data(), cf.data(), cl.size() * sizeof(float));
            } else {
                size_t dst = 0u;
                for (int b = 0; b < 3; ++b) {
                    memcpy(cl.data() + dst * 4u, cf.data() + (size_t)qkv_sp[b].start * 4u, (size_t)qkv_sp[b].count * 4u * sizeof(float));
                    dst += qkv_sp[b].count;
                }
            }
            void *dc = nullptr;
            if ((s = fl.upload_small_async(cl.data(), cl.size() * sizeof(float), &dc, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            L->gdn.conv_w = (float *)dc;

            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.A_log", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, rank * be->gdn_v_heads, be->gdn_v_heads, 0, &L->gdn.a_log, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.dt_bias", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, rank * be->gdn_v_heads, be->gdn_v_heads, 0, &L->gdn.dt_bias, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.norm.weight", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, 0u, 128u, 0 /* direct, NOT +1 */, &L->gdn.norm_w, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        } else {
            /* QSA: TP=2 shards Q[8192]->4096 (8 heads+gates), K/V[512]->256 (1 KV head), O row-sliced */
            Q4SliceSpan q_sp = { rank * be->qsa_q_heads * 512u, be->qsa_q_heads * 512u };
            Q4SliceSpan kv_sp = { rank * be->qsa_kv_heads * 256u, be->qsa_kv_heads * 256u };
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_proj", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &q_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->qsa.q_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_proj", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &kv_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->qsa.k_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.v_proj", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &kv_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->qsa.v_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.o_proj", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, nullptr, 0u, rank * be->qsa_q_heads * 256u, (tp > 1u) ? (be->qsa_q_heads * 256u) : 0u, &L->qsa.o_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.index_qk_proj", i);
            if ((s = q4_upload_proj_fast(st, pfx, 1, nullptr, 0u, 0u, 0u, &L->qsa.idx_qkv, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_norm.weight", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, 0u, 256u, 1, &L->qsa.q_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_norm.weight", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, 0u, 256u, 1, &L->qsa.k_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.q_layernorm.weight", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, 0u, 128u, 1, &L->qsa.iq_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.k_layernorm.weight", i);
            if ((s = q4_upload_f32_vec_fast(st, pfx, 0u, 128u, 1, &L->qsa.ik_norm, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        }

        /* MoE: Router, shared expert, routed expert slab, and W10 table in strict file order! */
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.gate", i);
        if ((s = q4_upload_proj_fast(st, pfx, 1, nullptr, 0u, 0u, 0u, &L->moe.router, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert_gate", i);
        if ((s = q4_upload_proj_fast(st, pfx, 1, nullptr, 0u, 0u, 0u, &L->moe.sh_gate, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        Q4SliceSpan sh_sp = { rank * be->sh_inter_local, be->sh_inter_local };
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.gate_proj", i);
        if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &sh_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->moe.sh_gate_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.up_proj", i);
        if ((s = q4_upload_proj_fast(st, pfx, 1, (tp > 1u) ? &sh_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->moe.sh_up_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.down_proj", i);
        if ((s = q4_upload_proj_fast(st, pfx, 1, nullptr, 0u, rank * be->sh_inter_local, (tp > 1u) ? be->sh_inter_local : 0u, &L->moe.sh_down_proj, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        if ((s = q4_load_moe_experts_fast(st, i, be->cfg.num_experts, tp, rank, &L->moe, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        if ((s = q4_w10_build_moe_table(st, i, be->sh_inter_local, &L->moe, vb, err, err_cap, be->stream, &fl)) != SF_OK) goto load_done;

        /* Convert this layer's dense EXL3 projections to W128 right away on GPU (overlaps next layer NVMe!). */
        Q4DevProj *ps[8];
        int np = 0;
#ifndef Q4_ENABLE_TP2
        Q4DevProj *p128[8]; int n128 = 0;
        if (!L->is_full_attn) { p128[n128++] = &L->gdn.in_qkv; p128[n128++] = &L->gdn.in_z; p128[n128++] = &L->gdn.out_proj; }
        else { p128[n128++] = &L->qsa.q_proj; p128[n128++] = &L->qsa.k_proj; p128[n128++] = &L->qsa.v_proj; p128[n128++] = &L->qsa.o_proj; p128[n128++] = &L->qsa.idx_qkv; }
        for (int j = 0; j < n128; ++j) if ((s = q4_convert_proj_to_tiled_i8_w128(p128[j], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap, &defer_free)) != SF_OK) goto load_done;
        if (L->moe.w10.ready) {
            if ((s = q4_build_tiled_i8_w128_copy(&L->moe.sh_gate_proj, &L->moe.sh_gate_w128, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap, &defer_free)) != SF_OK) goto load_done;
            if ((s = q4_build_tiled_i8_w128_copy(&L->moe.sh_up_proj, &L->moe.sh_up_w128, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap, &defer_free)) != SF_OK) goto load_done;
            if ((s = q4_build_tiled_i8_w128_copy(&L->moe.sh_down_proj, &L->moe.sh_down_w128, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap, &defer_free)) != SF_OK) goto load_done;
        }
#endif
        if (!L->ahc.w10.dn_q) { ps[np++] = &L->ahc.down; ps[np++] = &L->ahc.up; }
        if (!L->mhc.w10.dn_q) { ps[np++] = &L->mhc.down; ps[np++] = &L->mhc.up; }
        if (!L->moe.w10.ready) { ps[np++] = &L->moe.sh_gate_proj; ps[np++] = &L->moe.sh_up_proj; ps[np++] = &L->moe.sh_down_proj; }
        for (int j = 0; j < np; ++j) if ((s = q4_convert_proj_to_tiled_i8(ps[j], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK) goto load_done;
#ifndef Q4_ENABLE_TP2
        warmer.advance_layer(i);
#endif
    }

    /* 3. Tail shard weights: PLE fallback (if outside layer range), final HC mixer, and lm_head. */
    if (ple_wanted && !be->ple.enabled) {
        if ((s = load_ple()) != SF_OK) goto load_done;
    }
    if (be->has_lm_head) {
        if ((s = q4_load_hc(st, "hyper_connection_mixer", 0, &be->final_hc, &fl, be->stream, vb, err, err_cap)) != SF_OK) goto load_done;
        Q4SliceSpan lm_sp = { be->vocab_start, be->vocab_local };
        s = q4_upload_proj_fast(st, "lm_head", 0, (tp > 1u) ? &lm_sp : nullptr, (tp > 1u) ? 1u : 0u,
                                0u, 0u, &be->lm_head, &fl, be->stream, vb, err, err_cap);
        if (s != SF_OK) goto load_done;
    }
#ifdef Q4_ENABLE_TP2
    if (be->ple.enabled && (s = q4_convert_proj_to_tiled_i8(&be->ple.kv_proj, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK) goto load_done;
#else
    if (be->ple.enabled && (s = q4_convert_proj_to_tiled_i8_w128(&be->ple.kv_proj, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap, &defer_free)) != SF_OK) goto load_done;
#endif
    if (be->has_lm_head && !be->final_hc.w10.dn_q && ((s = q4_convert_proj_to_tiled_i8(&be->final_hc.down, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK
        || (s = q4_convert_proj_to_tiled_i8(&be->final_hc.up, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK)) goto load_done;
    warmer.finish();
    fl.destroy(be->stream);

load_done:
#ifndef Q4_ENABLE_TP2
    if (!defer_free.empty()) {
        if (s != SF_OK) (void)hipStreamSynchronize(be->stream);
        for (void *ptr : defer_free) (void)hipFree(ptr);
    }
#endif
    if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
    return s;
}

#endif /* Q4_HIP_LOADER_HPP */
