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
#include "../../qwen4-35b-hip-tp2/src/q4_tp2_comm.hpp"
#include "../../qwen4-35b-hip-tp2/src/q4_tp2_shard.hpp"

#include <chrono>
#include <vector>

static constexpr uint32_t Q4_MAX_VERIFY_ROWS = 8u;
static constexpr uint32_t Q4_TAP_RING_ROWS   = 2048u;
static constexpr uint32_t Q4_GRAPH_CACHE_CAP = 128u;
static constexpr uint32_t Q4_QSA_SPLITS      = 16u;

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
    uint32_t         tokens[Q4_PREFILL_CHUNK];
    uint32_t         pos[Q4_PREFILL_CHUNK];
    uint16_t        *rings[Q4_PREFILL_CHUNK];
    Q4SlotExecMeta   slot_meta;
    Q4SlotCommitMeta commit_meta;
    uint32_t         ple_ids[Q4_PREFILL_CHUNK * Q4_NGRAM_HEADS];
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

    /* Local (possibly TP=2 sharded) dimensions */
    uint32_t       gdn_k_heads;
    uint32_t       gdn_v_heads;
    uint32_t       gdn_kw;
    uint32_t       gdn_vw;
    uint32_t       gdn_conv_ch;
    uint32_t       qsa_q_heads;
    uint32_t       qsa_kv_heads;
    uint32_t       sh_inter_local;
    uint32_t       vocab_start;
    uint32_t       vocab_local;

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
    uint32_t      *d_token_ids;
    uint32_t      *d_pos;
    uint16_t        **d_slot_rings;  /* [Q4_PREFILL_CHUNK] device array of tap_ring ptrs */
    Q4SlotExecMeta   *d_slot_meta;   /* device slot-agnostic execution metadata */
    Q4SlotCommitMeta *d_commit_meta; /* device batched verify-commit metadata */
    uint16_t      *d_h;              /* [M, 4 * D] BF16 */
    uint16_t      *d_h_alt;          /* [4 * D] BF16 ping-pong buffer for M=1 fused HC */
    uint16_t      *d_x_norm;         /* [M, 4 * D] BF16 */
    Q4W10Scratch   w10;              /* Wave 10 scratch (hc_work, flags, sel_work, 256MiB arena) */
    float         *d_hc_down;        /* [M, 256] F32 */
    float         *d_hc_inj_f32;     /* [M, 4] F32 */
    uint16_t      *d_hc_act;         /* [M, 256] BF16 */
    uint16_t      *d_hc_inj;         /* [M, 4] BF16 */
    uint32_t      *d_hc_done;        /* [32] self-resetting HC split-K counters */
    float         *d_hc_up;          /* [M, 8192] F32 */
    uint16_t      *d_mixed;          /* [M, D] BF16 */
    uint16_t      *d_branch_bf16;    /* [M, D] BF16 */
    float         *d_branch_f32;     /* [M, D] F32 (TP=2 partial sum before P2P AR) */
    _Float16      *d_xh;             /* [M, max(8192, D)] FP16 EXL3 scratch */

    /* PLE & zero-alloc pinned host step scratch */
    Q4StepHostBuf *h_step_pinned;
    uint16_t      *h_ple_pinned[2];  /* double-buffered pinned host [Q4_PREFILL_CHUNK, 2048] BF16 */
    uint16_t      *d_ple_emb;        /* [M, 2048] BF16 */
    uint16_t      *d_ple_kv;         /* [M, 10240] BF16 */
    uint16_t      *d_ple_gated;      /* [M, 8192] BF16 */
    uint16_t      *d_ple_normed;     /* [M, 8192] BF16 */
    uint16_t      *d_ple_conv_in;    /* [9 + M, 8192] BF16 */

    /* GDN / QSA scratch */
    uint16_t      *d_qkv;            /* [M, 8192] BF16 */
    uint16_t      *d_z;              /* [M, 4096] BF16 */
    uint16_t      *d_a;              /* [M, 32] BF16 */
    uint16_t      *d_b;              /* [M, 32] BF16 */
    float         *d_q_f32;          /* [M, 4096] F32 */
    float         *d_k_f32;          /* [M, 2048] F32 */
    float         *d_v_f32;          /* [M, 4096] F32 */
    float         *d_gate_f32;       /* [M, 32] F32 */
    float         *d_beta_f32;       /* [M, 32] F32 */
    float         *d_gdn_y;          /* [M, 4096] F32 */
    uint16_t      *d_attn_out;       /* [M, 4096] BF16 */
    uint16_t      *d_idx_qkv;        /* [M, 640] BF16 */
    float         *d_idx_q_f32;      /* [M, 512] F32 */
    float         *d_idx_scores;     /* [M, max_seq / 4] F32 */
    uint32_t      *d_sel_blocks;     /* [M, 512] */
    uint32_t      *d_sel_counts;     /* [M] */
    float         *d_qsa_part_o;     /* [max(64*16, M*4), qsa_q_heads, 256] F32 */
    float         *d_qsa_part_ml;    /* [max(64*16, M*4), qsa_q_heads, 2] F32 */
    Q4GdnWyBufs    gdn_wy;           /* Chunkwise WY parallel WMMA GDN prefill scratch */

    /* MoE scratch */
    float         *d_router_logits;  /* [M, 256] F32 */
    uint32_t      *d_top_ids;        /* [M, 8] */
    float         *d_top_w;          /* [M, 8] */
    _Float16      *d_moe_mid_xh;     /* [M * 8, 512] FP16 */
    uint16_t      *d_sh_g;           /* [M, 512] BF16 */
    uint16_t      *d_sh_u;           /* [M, 512] BF16 */
    float         *d_sh_gate;        /* [M] F32 */
    float         *d_sh_out;         /* [M, 2048] F32 */
    float         *d_moe_down_tmp;   /* [M * 9, 2048] F32 */
    Q4MoePrefillBufs moe_pb;         /* GPU bucket-sort scratch for Grouped WMMA MoE Prefill */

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

static SfStatus q4_load_hc(
    const Q4StIndex *st, const char *prefix, int has_inject,
    Q4DevHc *hc, size_t *bytes, char *err, size_t err_cap
) {
    char key[256];
    hc->has_inject = (uint32_t)has_inject;
    snprintf(key, sizeof(key), "%s.hc_norm.weight", prefix);
    SfStatus s = q4_upload_f32_vec(st, key, 0u, 8192u, 1, &hc->hc_norm, bytes, err, err_cap);
    if (s != SF_OK) return s;

    /* Prefer Wave 10 packed INT8 WMMA HC weights (zero duplicate VRAM when present) */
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

static SfStatus q4_load_moe_experts(
    const Q4StIndex *st, uint32_t layer_id, uint32_t e_count, uint32_t tp_size, uint32_t tp_rank,
    Q4DevMoe *moe, size_t *bytes, char *err, size_t err_cap
) {
    char key[256];
    Q4TensorView g0{}, d0{};
    snprintf(key, sizeof(key), "layers.%u.mlp.experts.0.gate_proj.trellis", layer_id);
    if (!q4_st_find_lm(st, key, &g0)) {
        snprintf(err, err_cap, "missing %s", key);
        return SF_ERR_WEIGHTS;
    }
    snprintf(key, sizeof(key), "layers.%u.mlp.experts.0.down_proj.trellis", layer_id);
    if (!q4_st_find_lm(st, key, &d0)) {
        snprintf(err, err_cap, "missing %s", key);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t kt_gu = (uint32_t)g0.shape[0];
    const uint32_t nt_gu_full = (uint32_t)g0.shape[1];
    const uint32_t nt_gu_loc = nt_gu_full / tp_size;
    const size_t gu_tb = (size_t)g0.shape[2] * 2u;
    const size_t gu_stride = g0.nbytes / tp_size;
    const size_t dn_stride = d0.nbytes / tp_size;
    const size_t k_f16 = 2048u * 2u;
    const size_t i_full = (size_t)nt_gu_full * 16u;
    const size_t i_loc = i_full / tp_size;
    const size_t i_f16 = i_loc * 2u;

    moe->expert_start = 0u;
    moe->expert_count = e_count;
    moe->gu_k_bits = (uint32_t)(g0.shape[2] / 16u);
    moe->dn_k_bits = (uint32_t)(d0.shape[2] / 16u);
    moe->gu_trellis_stride = gu_stride;
    moe->dn_trellis_stride = dn_stride;

    std::vector<uint8_t> gt(gu_stride * e_count), ut(gu_stride * e_count), dt(dn_stride * e_count);
    std::vector<uint8_t> gs(k_f16 * e_count), gv(i_f16 * e_count);
    std::vector<uint8_t> us(k_f16 * e_count), uv(i_f16 * e_count);
    std::vector<uint8_t> ds(i_f16 * e_count), dv(k_f16 * e_count);

    for (uint32_t e = 0u; e < e_count; ++e) {
        Q4TensorView tv{};
        auto find_part = [&](const char *proj, const char *part, size_t expect) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.mlp.experts.%u.%s.%s", layer_id, e, proj, part);
            if (!q4_st_find_lm(st, key, &tv) || tv.nbytes != expect) {
                snprintf(err, err_cap, "missing/size-mismatch %s", key);
                return SF_ERR_WEIGHTS;
            }
            return SF_OK;
        };
        auto copy_gu = [&](const char *proj, uint8_t *dst) -> SfStatus {
            SfStatus st_f = find_part(proj, "trellis", g0.nbytes);
            if (st_f != SF_OK) return st_f;
            if (tp_size == 1u) {
                memcpy(dst, tv.data, gu_stride);
            } else {
                for (uint32_t kt = 0u; kt < kt_gu; ++kt) {
                    const uint8_t *src = tv.data + ((size_t)kt * nt_gu_full + tp_rank * nt_gu_loc) * gu_tb;
                    memcpy(dst + (size_t)kt * nt_gu_loc * gu_tb, src, (size_t)nt_gu_loc * gu_tb);
                }
            }
            return SF_OK;
        };
        SfStatus s;
        if ((s = copy_gu("gate_proj", gt.data() + (size_t)e * gu_stride)) != SF_OK) return s;
        if ((s = find_part("gate_proj", "suh", k_f16)) != SF_OK) return s;
        memcpy(gs.data() + (size_t)e * k_f16, tv.data, k_f16);
        if ((s = find_part("gate_proj", "svh", i_full * 2u)) != SF_OK) return s;
        memcpy(gv.data() + (size_t)e * i_f16, tv.data + tp_rank * i_f16, i_f16);

        if ((s = copy_gu("up_proj", ut.data() + (size_t)e * gu_stride)) != SF_OK) return s;
        if ((s = find_part("up_proj", "suh", k_f16)) != SF_OK) return s;
        memcpy(us.data() + (size_t)e * k_f16, tv.data, k_f16);
        if ((s = find_part("up_proj", "svh", i_full * 2u)) != SF_OK) return s;
        memcpy(uv.data() + (size_t)e * i_f16, tv.data + tp_rank * i_f16, i_f16);

        if ((s = find_part("down_proj", "trellis", d0.nbytes)) != SF_OK) return s;
        memcpy(dt.data() + (size_t)e * dn_stride, tv.data + tp_rank * dn_stride, dn_stride);
        if ((s = find_part("down_proj", "suh", i_full * 2u)) != SF_OK) return s;
        memcpy(ds.data() + (size_t)e * i_f16, tv.data + tp_rank * i_f16, i_f16);
        if ((s = find_part("down_proj", "svh", k_f16)) != SF_OK) return s;
        memcpy(dv.data() + (size_t)e * k_f16, tv.data, k_f16);
    }

    SfStatus s;
    if ((s = q4_upload_raw(gt.data(), gt.size(), &moe->exp_gate_trellis, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(gs.data(), gs.size(), &moe->exp_gate_suh, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(gv.data(), gv.size(), &moe->exp_gate_svh, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(ut.data(), ut.size(), &moe->exp_up_trellis, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(us.data(), us.size(), &moe->exp_up_suh, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(uv.data(), uv.size(), &moe->exp_up_svh, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(dt.data(), dt.size(), &moe->exp_dn_trellis, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(ds.data(), ds.size(), &moe->exp_dn_suh, bytes, err, err_cap)) != SF_OK) return s;
    return q4_upload_raw(dv.data(), dv.size(), &moe->exp_dn_svh, bytes, err, err_cap);
}

static SfStatus q4_hip_alloc_scratch(Q4Backend *be, char *err, size_t err_cap) {
    const uint32_t M = Q4_PREFILL_CHUNK;
    const uint32_t D = be->cfg.hidden_size;
    const uint32_t max_blk = (be->max_seq_len + 3u) / 4u;
    be->scratch_cap = M;
    be->max_logit_rows = 64u;

    auto am = [&](auto **ptr, size_t count) -> SfStatus {
        Q4_HIP_CK(hipMalloc((void **)ptr, count * sizeof(**ptr)), err, err_cap);
        return SF_OK;
    };
    SfStatus s = SF_OK;
    if ((s = am(&be->d_token_ids, M)) != SF_OK) return s;
    if ((s = am(&be->d_pos, M)) != SF_OK) return s;
    if ((s = am(&be->d_slot_rings, M)) != SF_OK) return s;
    if ((s = am(&be->d_slot_meta, 1u)) != SF_OK) return s;
    if ((s = am(&be->d_commit_meta, 1u)) != SF_OK) return s;
    if ((s = am(&be->d_h, (size_t)M * 4u * D)) != SF_OK) return s;
    if ((s = am(&be->d_h_alt, (size_t)64u * 4u * D)) != SF_OK) return s;
    if ((s = q4_w10_alloc_scratch(&be->w10, err, err_cap)) != SF_OK) return s;
    if ((s = am(&be->d_x_norm, (size_t)((be->w10.arena != nullptr) ? 256u : M) * 4u * D)) != SF_OK) return s;
    if ((s = am(&be->d_hc_down, (size_t)64u * 256u)) != SF_OK) return s;
    if ((s = am(&be->d_hc_inj_f32, (size_t)64u * 4u * 8u)) != SF_OK) return s;
    if ((s = am(&be->d_hc_act, (size_t)M * 256u)) != SF_OK) return s;
    if ((s = am(&be->d_hc_inj, (size_t)2u * M * 4u)) != SF_OK) return s;
    if ((s = am(&be->d_hc_done, 32u)) != SF_OK) return s;
    Q4_HIP_CK(hipMemset(be->d_hc_done, 0, 32u * sizeof(uint32_t)), err, err_cap);
    if ((s = am(&be->d_hc_up, (size_t)64u * 4u * D)) != SF_OK) return s;
    if ((s = am(&be->d_mixed, (size_t)M * D)) != SF_OK) return s;
    if ((s = am(&be->d_branch_bf16, (size_t)M * D)) != SF_OK) return s;
    if ((s = am(&be->d_branch_f32, (size_t)64u * D)) != SF_OK) return s;
    if ((s = am(&be->d_xh, (size_t)64u * 8192u)) != SF_OK) return s;

    Q4_HIP_CK(hipHostMalloc((void **)&be->h_step_pinned, sizeof(Q4StepHostBuf), 0), err, err_cap);
    Q4_HIP_CK(hipHostMalloc((void **)&be->h_ple_pinned[0], (size_t)M * D * 2u, 0), err, err_cap);
    Q4_HIP_CK(hipHostMalloc((void **)&be->h_ple_pinned[1], (size_t)M * D * 2u, 0), err, err_cap);
    if ((s = am(&be->d_ple_emb, (size_t)M * D)) != SF_OK) return s;
    Q4_HIP_CK(hipMemset(be->d_ple_emb, 0, (size_t)M * D * 2u), err, err_cap);
    if (be->w10.arena != nullptr && be->w10.arena_bytes >= (size_t)M * 13u * D * 2u) {
        /* Layer-2 PLE scratch lifetime is strictly disjoint from w10.arena (-416 MiB VRAM!). */
        be->d_ple_kv     = (uint16_t *)(be->w10.arena);
        be->d_ple_gated  = (uint16_t *)(be->w10.arena + (size_t)M * 5u * D * 2u);
        be->d_ple_normed = (uint16_t *)(be->w10.arena + (size_t)M * 9u * D * 2u);
    } else {
        if ((s = am(&be->d_ple_kv, (size_t)M * 5u * D)) != SF_OK) return s;
        if ((s = am(&be->d_ple_gated, (size_t)M * 4u * D)) != SF_OK) return s;
        if ((s = am(&be->d_ple_normed, (size_t)M * 4u * D)) != SF_OK) return s;
    }
    if ((s = am(&be->d_ple_conv_in, (size_t)(M + 9u) * 4u * D)) != SF_OK) return s;

    if ((s = am(&be->d_qkv, (size_t)M * 8192u)) != SF_OK || (s = am(&be->d_z, (size_t)M * 4096u)) != SF_OK
        || (s = am(&be->d_a, (size_t)M * 32u)) != SF_OK || (s = am(&be->d_b, (size_t)M * 32u)) != SF_OK
        || (s = am(&be->d_q_f32, (size_t)M * 4096u)) != SF_OK || (s = am(&be->d_k_f32, (size_t)64u * 2048u)) != SF_OK
        || (s = am(&be->d_v_f32, (size_t)64u * 4096u)) != SF_OK || (s = am(&be->d_gate_f32, (size_t)64u * 32u)) != SF_OK
        || (s = am(&be->d_beta_f32, (size_t)64u * 32u)) != SF_OK || (s = am(&be->d_gdn_y, (size_t)64u * 4096u)) != SF_OK
        || (s = am(&be->d_attn_out, (size_t)M * 4096u)) != SF_OK || (s = am(&be->d_idx_qkv, (size_t)M * 640u)) != SF_OK
        || (s = am(&be->d_idx_q_f32, (size_t)M * 512u)) != SF_OK || (s = am(&be->d_idx_scores, (size_t)16u * max_blk)) != SF_OK
        || (s = am(&be->d_sel_blocks, (size_t)16u * Q4_QSA_TOP_BLOCKS)) != SF_OK || (s = am(&be->d_sel_counts, 16u)) != SF_OK
        || (s = am(&be->d_qsa_part_o, 1u)) != SF_OK || (s = am(&be->d_qsa_part_ml, 1u)) != SF_OK) return s;
    if (be->w10.arena == nullptr) {
        if ((s = q4_gdn_wy_alloc(&be->gdn_wy, M, be->gdn_v_heads, err, err_cap)) != SF_OK) return s;
    }

    if ((s = am(&be->d_router_logits, (size_t)M * 288u)) != SF_OK || (s = am(&be->d_top_ids, (size_t)M * 8u)) != SF_OK
        || (s = am(&be->d_top_w, (size_t)M * 8u)) != SF_OK || (s = am(&be->d_moe_mid_xh, (size_t)64u * 8u * 512u)) != SF_OK
        || (s = am(&be->d_sh_g, (size_t)64u * 512u)) != SF_OK || (s = am(&be->d_sh_u, (size_t)64u * 512u)) != SF_OK
        || (s = am(&be->d_sh_gate, M)) != SF_OK || (s = am(&be->d_sh_out, (size_t)64u * D)) != SF_OK
        || (s = am(&be->d_moe_down_tmp, (size_t)64u * 9u * D)) != SF_OK
        || (s = am(&be->moe_pb.sort_slots, (size_t)64u * 8u)) != SF_OK || (s = am(&be->moe_pb.tile_le, 512u)) != SF_OK
        || (s = am(&be->moe_pb.tile_start, 512u)) != SF_OK || (s = am(&be->moe_pb.tile_len, 512u)) != SF_OK
        || (s = am(&be->moe_pb.num_tiles, 1u)) != SF_OK) return s;

    if (be->has_lm_head) {
        const size_t lr = be->max_logit_rows;
        if ((s = am(&be->d_logit_in, lr * D)) != SF_OK || (s = am(&be->d_logits, lr * be->vocab_local)) != SF_OK
            || (s = am(&be->d_part_max, lr * Q4_LOGIT_SPLITS)) != SF_OK
            || (s = am(&be->d_part_idx, lr * Q4_LOGIT_SPLITS)) != SF_OK
            || (s = am(&be->d_part_sum, lr * Q4_LOGIT_SPLITS)) != SF_OK
            || (s = am(&be->d_part_top_ids, lr * Q4_LOGIT_SPLITS * 64u)) != SF_OK
            || (s = am(&be->d_part_top_vals, lr * Q4_LOGIT_SPLITS * 64u)) != SF_OK
            || (s = am(&be->d_out_tokens, lr)) != SF_OK || (s = am(&be->d_out_max, lr)) != SF_OK
            || (s = am(&be->d_out_lse, lr)) != SF_OK
            || (s = am(&be->d_out_top_ids, lr * 64u)) != SF_OK
            || (s = am(&be->d_out_top_vals, lr * 64u)) != SF_OK) return s;
        if (be->lm_head.kind == Q4_PROJ_EXL3) {
            (void)q4_w10_head_screen_build(
                be->lm_head.w, be->lm_head.suh, be->lm_head.svh, be->lm_head.k_bits * 2u,
                be->lm_head.K, be->lm_head.N, be->max_logit_rows, &be->head_screen, &be->weight_vram_bytes, be->stream);
        }
    }
    return SF_OK;
}

static SfStatus q4_hip_load_all_weights(
    Q4Backend *be, const char *model_dir, const Q4StIndex *st, char *err, size_t err_cap
) {
    const uint32_t tp = (be->topo.tp_size > 1u) ? be->topo.tp_size : 1u;
    const uint32_t rank = be->topo.tp_rank;
    (void)model_dir;
    size_t *vb = &be->weight_vram_bytes;
    *vb = 0u;

    /* 1. Embeddings (BF16 or INT8_W32) */
    Q4TensorView tv_emb{}, tv_esc{};
    if (q4_st_find_lm(st, "embed_tokens.int8_w32", &tv_emb)
        && q4_st_find_lm(st, "embed_tokens.int8_w32_scales", &tv_esc)) {
        be->embed_kind = Q4_PROJ_INT8_W32;
        SfStatus s = q4_upload_raw(tv_emb.data, tv_emb.nbytes, &be->embed_w, vb, err, err_cap);
        if (s != SF_OK) return s;
        if ((s = q4_upload_raw(tv_esc.data, tv_esc.nbytes, &be->embed_scales, vb, err, err_cap)) != SF_OK) return s;
    } else if (q4_st_find_lm(st, "embed_tokens.weight", &tv_emb)) {
        be->embed_kind = Q4_PROJ_BF16;
        SfStatus s = q4_upload_raw(tv_emb.data, tv_emb.nbytes, &be->embed_w, vb, err, err_cap);
        if (s != SF_OK) return s;
    } else { snprintf(err, err_cap, "missing embed_tokens"); return SF_ERR_WEIGHTS; }

    /* 2. PLE (detect exact 0-based layer index: cfg->ple.layer_id or fallback) */
    uint32_t ple_lid = be->cfg.ple.layer_id;
    char k1[256], k2[256];
    snprintf(k1, sizeof(k1), "layers.%u.ple.key_proj.weight", ple_lid);
    Q4TensorView probe{};
    if (!q4_st_find_lm(st, k1, &probe) && ple_lid > 0u) {
        snprintf(k1, sizeof(k1), "layers.%u.ple.key_proj.weight", ple_lid - 1u);
        if (q4_st_find_lm(st, k1, &probe)) ple_lid = ple_lid - 1u;
    }
    if (st->ple_num_shards > 0u && q4_st_find_lm(st, k1, &probe)) {
        be->ple.enabled = 1u;
        be->ple.layer_id = ple_lid;
        snprintf(k2, sizeof(k2), "layers.%u.ple.value_proj.weight", ple_lid);
        SfStatus s = q4_upload_stacked_f16_proj(st, k1, k2, &be->ple.kv_proj, vb, err, err_cap);
        if (s != SF_OK) return s;
        snprintf(k1, sizeof(k1), "layers.%u.ple.norm_key.weight", ple_lid);
        if ((s = q4_upload_f32_vec(st, k1, 0u, 8192u, 1, &be->ple.key_norm, vb, err, err_cap)) != SF_OK) return s;
        snprintf(k1, sizeof(k1), "layers.%u.ple.norm_query.weight", ple_lid);
        if ((s = q4_upload_f32_vec(st, k1, 0u, 8192u, 1, &be->ple.query_norm, vb, err, err_cap)) != SF_OK) return s;
        snprintf(k1, sizeof(k1), "layers.%u.ple.norm_conv.weight", ple_lid);
        if ((s = q4_upload_f32_vec(st, k1, 0u, 8192u, 1, &be->ple.conv_norm, vb, err, err_cap)) != SF_OK) return s;
        snprintf(k1, sizeof(k1), "layers.%u.ple.conv1d.weight", ple_lid);
        if ((s = q4_upload_f32_vec(st, k1, 0u, 8192u * 4u, 0, &be->ple.conv_w, vb, err, err_cap)) != SF_OK) return s;
        be->st_ref = st;
    }

    /* 3. All 40 Hybrid Layers (TP=1 full OR TP=2 sharded) */
    uint32_t gdn_idx = 0u, qsa_idx = 0u;
    for (uint32_t i = 0u; i < be->cfg.num_layers; ++i) {
        Q4DevLayer *L = &be->layers[i];
        L->is_full_attn = (be->cfg.layer_types[i] == Q4_LAYER_FULL_QSA) ? 1u : 0u;
        L->type_index = L->is_full_attn ? qsa_idx++ : gdn_idx++;
        char pfx[128];
        SfStatus s;
        snprintf(pfx, sizeof(pfx), "layers.%u.attn_hyper_connection", i);
        if ((s = q4_load_hc(st, pfx, 1, &L->ahc, vb, err, err_cap)) != SF_OK) return s;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp_hyper_connection", i);
        if ((s = q4_load_hc(st, pfx, 1, &L->mhc, vb, err, err_cap)) != SF_OK) return s;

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
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? qkv_sp : nullptr, (tp > 1u) ? 3u : 0u, 0u, 0u, &L->gdn.in_qkv, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_z", i);
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &z_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->gdn.in_z, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_a", i);
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &ab_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->gdn.in_a, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_b", i);
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &ab_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->gdn.in_b, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.out_proj", i);
            if ((s = q4_upload_proj(st, pfx, 1, nullptr, 0u, rank * be->gdn_vw, (tp > 1u) ? be->gdn_vw : 0u, &L->gdn.out_proj, vb, err, err_cap)) != SF_OK) return s;

            /* Slice conv1d.weight [8192, 4] matching Q|K|V spans */
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.conv1d.weight", i);
            Q4TensorView tv_c{};
            if (!q4_st_find_lm(st, pfx, &tv_c)) { snprintf(err, err_cap, "missing %s", pfx); return SF_ERR_WEIGHTS; }
            std::vector<float> cf(8192u * 4u);
            if ((s = q4_st_read_f32(&tv_c, cf.data(), 8192u * 4u, 0)) != SF_OK) return s;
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
            if ((s = q4_upload_raw(cl.data(), cl.size() * sizeof(float), &dc, vb, err, err_cap)) != SF_OK) return s;
            L->gdn.conv_w = (float *)dc;

            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.A_log", i);
            if ((s = q4_upload_f32_vec(st, pfx, rank * be->gdn_v_heads, be->gdn_v_heads, 0, &L->gdn.a_log, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.dt_bias", i);
            if ((s = q4_upload_f32_vec(st, pfx, rank * be->gdn_v_heads, be->gdn_v_heads, 0, &L->gdn.dt_bias, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.norm.weight", i);
            if ((s = q4_upload_f32_vec(st, pfx, 0u, 128u, 0 /* direct, NOT +1 */, &L->gdn.norm_w, vb, err, err_cap)) != SF_OK) return s;
        } else {
            /* QSA: TP=2 shards Q[8192]->4096 (8 heads+gates), K/V[512]->256 (1 KV head), O row-sliced */
            Q4SliceSpan q_sp = { rank * be->qsa_q_heads * 512u, be->qsa_q_heads * 512u };
            Q4SliceSpan kv_sp = { rank * be->qsa_kv_heads * 256u, be->qsa_kv_heads * 256u };
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_proj", i);
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &q_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->qsa.q_proj, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_proj", i);
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &kv_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->qsa.k_proj, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.v_proj", i);
            if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &kv_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->qsa.v_proj, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.o_proj", i);
            if ((s = q4_upload_proj(st, pfx, 1, nullptr, 0u, rank * be->qsa_q_heads * 256u, (tp > 1u) ? (be->qsa_q_heads * 256u) : 0u, &L->qsa.o_proj, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.index_qk_proj", i);
            if ((s = q4_upload_proj(st, pfx, 1, nullptr, 0u, 0u, 0u, &L->qsa.idx_qkv, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_norm.weight", i);
            if ((s = q4_upload_f32_vec(st, pfx, 0u, 256u, 1, &L->qsa.q_norm, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_norm.weight", i);
            if ((s = q4_upload_f32_vec(st, pfx, 0u, 256u, 1, &L->qsa.k_norm, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.q_layernorm.weight", i);
            if ((s = q4_upload_f32_vec(st, pfx, 0u, 128u, 1, &L->qsa.iq_norm, vb, err, err_cap)) != SF_OK) return s;
            snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.k_layernorm.weight", i);
            if ((s = q4_upload_f32_vec(st, pfx, 0u, 128u, 1, &L->qsa.ik_norm, vb, err, err_cap)) != SF_OK) return s;
        }

        /* MoE: Router replicated, shared_expert split 512->256 on TP=2, routed experts EP2 (128/rank) */
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.gate", i);
        if ((s = q4_upload_proj(st, pfx, 1, nullptr, 0u, 0u, 0u, &L->moe.router, vb, err, err_cap)) != SF_OK) return s;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert_gate", i);
        if ((s = q4_upload_proj(st, pfx, 1, nullptr, 0u, 0u, 0u, &L->moe.sh_gate, vb, err, err_cap)) != SF_OK) return s;
        Q4SliceSpan sh_sp = { rank * be->sh_inter_local, be->sh_inter_local };
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.gate_proj", i);
        if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &sh_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->moe.sh_gate_proj, vb, err, err_cap)) != SF_OK) return s;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.up_proj", i);
        if ((s = q4_upload_proj(st, pfx, 1, (tp > 1u) ? &sh_sp : nullptr, (tp > 1u) ? 1u : 0u, 0u, 0u, &L->moe.sh_up_proj, vb, err, err_cap)) != SF_OK) return s;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.down_proj", i);
        if ((s = q4_upload_proj(st, pfx, 1, nullptr, 0u, rank * be->sh_inter_local, (tp > 1u) ? be->sh_inter_local : 0u, &L->moe.sh_down_proj, vb, err, err_cap)) != SF_OK) return s;

        if ((s = q4_load_moe_experts(st, i, be->cfg.num_experts, tp, rank, &L->moe, vb, err, err_cap)) != SF_OK) return s;
        if ((s = q4_w10_build_moe_table(st, i, be->sh_inter_local, &L->moe, vb, err, err_cap)) != SF_OK) return s;
    }

    /* 4. Final HC mixer + lm_head (50/50 column-sharded on TP=2: 124160 = 970*128 per rank!) */
    SfStatus s = q4_load_hc(st, "hyper_connection_mixer", 0, &be->final_hc, vb, err, err_cap);
    if (s != SF_OK) return s;
    if (be->has_lm_head) {
        Q4SliceSpan lm_sp = { be->vocab_start, be->vocab_local };
        s = q4_upload_proj(st, "lm_head", 0, (tp > 1u) ? &lm_sp : nullptr, (tp > 1u) ? 1u : 0u,
                           0u, 0u, &be->lm_head, vb, err, err_cap);
        if (s != SF_OK) return s;
    }

    /* 5. Convert 8-bit EXL3 GDN/QSA/PLE dense projections to W128 uint4 tiled INT8; fallbacks to W32. */
    float *d_wtmp = nullptr;
    size_t d_wtmp_cap = 0u;
    for (uint32_t i = 0u; i < be->cfg.num_layers; ++i) {
        Q4DevLayer *L = &be->layers[i];
        Q4DevProj *p128[8], *ps[8];
        int n128 = 0, np = 0;
        if (!L->is_full_attn) { p128[n128++] = &L->gdn.in_qkv; p128[n128++] = &L->gdn.in_z; p128[n128++] = &L->gdn.out_proj; }
        else { p128[n128++] = &L->qsa.q_proj; p128[n128++] = &L->qsa.k_proj; p128[n128++] = &L->qsa.v_proj; p128[n128++] = &L->qsa.o_proj; p128[n128++] = &L->qsa.idx_qkv; }
        if (!L->ahc.w10.dn_q) { ps[np++] = &L->ahc.down; ps[np++] = &L->ahc.up; }
        if (!L->mhc.w10.dn_q) { ps[np++] = &L->mhc.down; ps[np++] = &L->mhc.up; }
        if (!L->moe.w10.ready) { ps[np++] = &L->moe.sh_gate_proj; ps[np++] = &L->moe.sh_up_proj; ps[np++] = &L->moe.sh_down_proj; }
        for (int j = 0; j < n128; ++j) if ((s = q4_convert_proj_to_tiled_i8_w128(p128[j], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK) goto cvt_done;
        for (int j = 0; j < np; ++j) if ((s = q4_convert_proj_to_tiled_i8(ps[j], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK) goto cvt_done;
    }
    if (be->ple.enabled && (s = q4_convert_proj_to_tiled_i8_w128(&be->ple.kv_proj, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK) goto cvt_done;
    if (!be->final_hc.w10.dn_q && ((s = q4_convert_proj_to_tiled_i8(&be->final_hc.down, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK
        || (s = q4_convert_proj_to_tiled_i8(&be->final_hc.up, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK)) goto cvt_done;
cvt_done:
    if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
    return s;
}

#endif /* Q4_HIP_LOADER_HPP */
