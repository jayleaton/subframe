/*
 * q4_tp2_dflash_run.hpp — TP=2 DFlash2 runtime override: reuses be->head_screen 2-bit tables (saves 63.5 MiB
 * VRAM) and uses fused 2-bit top-4/strip -> top-K (eliminates 28 MiB logit write/read + stage1/2).
 */
#ifndef Q4_TP2_DFLASH_RUN_HPP
#define Q4_TP2_DFLASH_RUN_HPP
#define Q4_HIP_DFLASH_RUN_HPP
#define Q4_HIP_DFLASH_ABSORB_HPP

#include "q4_tp2_p4_state.hpp"
#include "q4_tp2_affine4.hpp"
#include "q4_tp2_sp.hpp"

static constexpr uint32_t Q4_TP2_GRAPH_CACHE_CAP = 256u;
static constexpr uint32_t Q4_TP2_DF_GRAPH_CAP = 128u;
static constexpr uint32_t Q4_TP2_GRAPH_FLAG_MASK =
    SF_STEP_FLAG_RETURN_TOPK | SF_STEP_FLAG_ALL_ROW_LOGITS | SF_STEP_FLAG_PREFILL_NO_LOGITS;

struct Q4Tp2GraphCache {
    Q4GraphEntry   entries[Q4_TP2_GRAPH_CACHE_CAP];
    uint32_t       evict_next;
    Q4DfGraphEntry df_graphs[Q4_TP2_DF_GRAPH_CAP];
    uint32_t       df_evict_next;
};

static inline Q4Tp2GraphCache *q4_tp2_get_graph_cache(Q4Backend *be) {
    if (be->comm.tp2_graphs_256 == nullptr) {
        be->comm.tp2_graphs_256 = calloc(1u, sizeof(Q4Tp2GraphCache));
    }
    return static_cast<Q4Tp2GraphCache *>(be->comm.tp2_graphs_256);
}

static inline void q4_tp2_clear_graph_cache(Q4Backend *be) {
    if (be == nullptr || be->comm.tp2_graphs_256 == nullptr) return;
    Q4Tp2GraphCache *gc = static_cast<Q4Tp2GraphCache *>(be->comm.tp2_graphs_256);
    for (uint32_t i = 0u; i < Q4_TP2_GRAPH_CACHE_CAP; ++i) {
        if (gc->entries[i].exec != nullptr) (void)hipGraphExecDestroy(gc->entries[i].exec);
        if (gc->entries[i].graph != nullptr) (void)hipGraphDestroy(gc->entries[i].graph);
    }
    for (uint32_t i = 0u; i < Q4_TP2_DF_GRAPH_CAP; ++i) {
        if (gc->df_graphs[i].exec != nullptr) (void)hipGraphExecDestroy(gc->df_graphs[i].exec);
        if (gc->df_graphs[i].graph != nullptr) (void)hipGraphDestroy(gc->df_graphs[i].graph);
    }
    free(gc);
    be->comm.tp2_graphs_256 = nullptr;
}

extern int q4_tp2_head_screen_draft_topk(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    float *out_max, uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, uint32_t vocab_start, int narrow,
    const void *opt_r1_hi, hipStream_t stream);
extern void q4_tp2_allgather_split_bf16(
    const uint16_t *my_src, uint16_t *dst_full,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t rank, size_t slot_u16, size_t n0_u16, size_t n1_u16, hipStream_t stream);

static void q4_launch_forward_chunk(
    Q4Backend *, const uint32_t *, const uint32_t *, const uint32_t *, uint32_t, uint32_t,
    int, int, int, int, uint32_t, uint64_t *, hipStream_t);
static void q4_tp2_prewarm_graphs(Q4Backend *be, Q4DrafterBe *dr, uint32_t max_slots, uint32_t max_dw);

extern "C" SfStatus q4_backend_draft_load(
    Q4Backend *be, const SfDraftLoadParams *params,
    Q4DrafterBe **out_dr, SfDrafterDesc *out_desc, char *err, size_t err_cap
) {
    Q4DrafterBe *dr = (Q4DrafterBe *)calloc(1u, sizeof(Q4DrafterBe));
    if (dr == nullptr) return SF_ERR_OUT_OF_MEMORY;
    Q4StIndex *st = nullptr;
    float *d_wtmp = nullptr; uint16_t *d_a4tmp = nullptr;
    size_t d_wtmp_cap = 0u, d_a4tmp_cap = 0u;
    size_t *vb = &dr->vram_bytes;
    uint32_t max_w = 7u;
    auto hip_ck = [&](hipError_t e) -> SfStatus {
        if (e != hipSuccess) {
            snprintf(err, err_cap, "HIP error %d: %s", (int)e, hipGetErrorString(e));
            return SF_ERR_BACKEND;
        }
        return SF_OK;
    };

    int found = 0;
    SfStatus s = q4_dflash_config_load(params->drafter_dir, &dr->cfg, &found, err, err_cap);
    if (s != SF_OK) goto fail;

    memset(be->tap_layer_map, 0, sizeof(be->tap_layer_map));
    for (uint32_t t = 0u; t < dr->cfg.num_target_layers && t < Q4_DFLASH_TAPS; ++t) {
        uint32_t cap_l = dr->cfg.target_layer_ids[t] + 1u;
        if (cap_l < be->cfg.num_layers) be->tap_layer_map[cap_l] = t + 1u;
    }
    q4_hip_clear_graphs(be);
    q4_tp2_clear_graph_cache(be);

    max_w = (dr->cfg.block_size > 1u) ? (dr->cfg.block_size - 1u) : 7u;
    if (params->max_draft_width > 0u && params->max_draft_width < max_w) {
        max_w = params->max_draft_width;
    }
    out_desc->max_draft_width = max_w;
    out_desc->step1_width = max_w;
    out_desc->est_draft_us = 700u;
    out_desc->drafter_flags = SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
                            | SF_DRAFTER_FLAG_EMITS_CONFIDENCES
                            | SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB;

    if (be->has_real_weights && be->has_lm_head && be->lm_head.kind == Q4_PROJ_INT8_W32_TILED) {
        if ((s = hip_ck(hipSetDevice((int)be->device_index))) != SF_OK
            || (s = q4_clone_tiled_i8_to_i4(&be->lm_head, &dr->lm_head_i4, &dr->vram_bytes, be->stream, err, err_cap)) != SF_OK) goto fail;
        be->lm_head_i4_ref = &dr->lm_head_i4;
    }
    if (!be->has_real_weights || !found) { dr->active = 0u; *out_dr = dr; return SF_OK; }
    if ((s = hip_ck(hipSetDevice((int)be->device_index))) != SF_OK) goto fail;
    s = q4_st_open(params->drafter_dir, &st, err, err_cap);
    if (s != SF_OK || st == nullptr || st->num_shards == 0u) {
        if (s == SF_OK) { snprintf(err, err_cap, "no safetensors in drafter_dir"); s = SF_ERR_WEIGHTS; }
        goto fail;
    }
    for (uint32_t i = 0u; i < st->num_shards; ++i)
        if (st->shards[i].mmap.data != nullptr && st->shards[i].mmap.size > 0u)
            (void)madvise((void *)st->shards[i].mmap.data, st->shards[i].mmap.size, MADV_WILLNEED);

    if ((s = q4_tp2_df_upload_affine4(st, "fc.weight", &dr->fc, &d_a4tmp, &d_a4tmp_cap, be->stream, vb, err, err_cap)) != SF_OK
        || (s = q4_df_upload_norm(st, "hidden_norm.weight", dr->cfg.hidden_size, &dr->hidden_norm, vb, err, err_cap)) != SF_OK
        || (s = q4_df_upload_norm(st, "norm.weight", dr->cfg.hidden_size, &dr->final_norm, vb, err, err_cap)) != SF_OK) goto fail;
    if (be->topo.tp_rank == 0u) {
        if ((s = q4_tp2_df_upload_i8_gpu(st, "candidate_selector.hidden_projection.weight", &dr->sel_proj, &d_a4tmp, &d_a4tmp_cap, be->stream, vb, err, err_cap)) != SF_OK) goto fail;
        Q4TensorView tv_p{}, tv_s{};
        if (q4_st_find(st, "candidate_selector.predecessor_codebook", &tv_p)
            && q4_st_find(st, "candidate_selector.successor_codebook", &tv_s)) {
            void *dp = nullptr, *ds = nullptr;
            if ((s = q4_upload_raw(tv_p.data, tv_p.nbytes, &dp, vb, err, err_cap)) != SF_OK
                || (s = q4_upload_raw(tv_s.data, tv_s.nbytes, &ds, vb, err, err_cap)) != SF_OK) goto fail;
            dr->d_pred_cb = (uint16_t *)dp; dr->d_succ_cb = (uint16_t *)ds;
        }
    }

    for (uint32_t i = 0u; i < dr->cfg.num_layers; ++i) {
        Q4DfDevLayer *L = &dr->layers[i];
        char key[256];
        auto up_i8 = [&](const char *suf, Q4DevProj *p) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.%s", i, suf);
            return q4_tp2_df_upload_i8_gpu(st, key, p, &d_a4tmp, &d_a4tmp_cap, be->stream, vb, err, err_cap);
        };
        auto up_a4 = [&](const char *suf, Q4DevProj *p) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.%s", i, suf);
            return q4_tp2_df_upload_affine4(st, key, p, &d_a4tmp, &d_a4tmp_cap, be->stream, vb, err, err_cap);
        };
        auto up_n = [&](const char *suf, uint32_t n, float **p) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.%s", i, suf);
            return q4_df_upload_norm(st, key, n, p, vb, err, err_cap);
        };
        if ((s = up_n("input_layernorm.weight", dr->cfg.hidden_size, &L->in_norm)) != SF_OK
            || (s = up_n("post_attention_layernorm.weight", dr->cfg.hidden_size, &L->post_norm)) != SF_OK
            || (s = up_n("self_attn.q_norm.weight", dr->cfg.head_dim, &L->q_norm)) != SF_OK
            || (s = up_n("self_attn.k_norm.weight", dr->cfg.head_dim, &L->k_norm)) != SF_OK) goto fail;
        Q4TensorView tv_b{}; void *db = nullptr;
        snprintf(key, sizeof(key), "layers.%u.attention_conv.base_kernel", i);
        if (!q4_st_find(st, key, &tv_b) || (s = q4_upload_raw(tv_b.data, tv_b.nbytes, &db, vb, err, err_cap)) != SF_OK) { if (s == SF_OK) s = SF_ERR_WEIGHTS; goto fail; }
        L->attn_base_k = (uint16_t *)db;
        snprintf(key, sizeof(key), "layers.%u.mlp_conv.base_kernel", i);
        if (!q4_st_find(st, key, &tv_b) || (s = q4_upload_raw(tv_b.data, tv_b.nbytes, &db, vb, err, err_cap)) != SF_OK) { if (s == SF_OK) s = SF_ERR_WEIGHTS; goto fail; }
        L->mlp_base_k = (uint16_t *)db;
        if ((s = up_i8("attention_conv.kernel_projection.weight", &L->attn_kp)) != SF_OK
            || (s = up_i8("mlp_conv.kernel_projection.weight", &L->mlp_kp)) != SF_OK
            || (s = up_a4("self_attn.q_proj.weight", &L->q_proj)) != SF_OK || (s = up_a4("self_attn.k_proj.weight", &L->k_proj)) != SF_OK
            || (s = up_a4("self_attn.v_proj.weight", &L->v_proj)) != SF_OK || (s = up_a4("self_attn.o_proj.weight", &L->o_proj)) != SF_OK
            || (s = up_a4("mlp.gate_proj.weight", &L->gate_proj)) != SF_OK || (s = up_a4("mlp.up_proj.weight", &L->up_proj)) != SF_OK
            || (s = up_a4("mlp.down_proj.weight", &L->down_proj)) != SF_OK) goto fail;
    }
    if (d_a4tmp != nullptr) { (void)hipStreamSynchronize(be->stream); (void)hipFree(d_a4tmp); d_a4tmp = nullptr; }
    q4_st_close(st); st = nullptr;

    {
        auto cvt8 = [&](Q4DevProj *p) -> SfStatus {
            if (p->kind == Q4_TP2_PROJ_AFFINE4) return SF_OK;
            return q4_convert_proj_to_tiled_i8(p, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap);
        };
        if ((s = cvt8(&dr->fc)) != SF_OK) goto fail;
        if (dr->sel_proj.kind != Q4_PROJ_NONE && (s = cvt8(&dr->sel_proj)) != SF_OK) goto fail;
        for (uint32_t i = 0u; i < dr->cfg.num_layers; ++i) {
            Q4DfDevLayer *L = &dr->layers[i];
            if ((s = cvt8(&L->attn_kp)) != SF_OK || (s = cvt8(&L->mlp_kp)) != SF_OK
                || (s = cvt8(&L->q_proj)) != SF_OK || (s = cvt8(&L->k_proj)) != SF_OK
                || (s = cvt8(&L->v_proj)) != SF_OK || (s = cvt8(&L->o_proj)) != SF_OK
                || (s = cvt8(&L->gate_proj)) != SF_OK || (s = cvt8(&L->up_proj)) != SF_OK
                || (s = cvt8(&L->down_proj)) != SF_OK) goto fail;
        }
        if (d_wtmp != nullptr) { (void)hipFree(d_wtmp); d_wtmp = nullptr; }
    }

    dr->max_slots = be->max_slots;
    dr->max_draft_rows = 128u;
    {
        const uint32_t R = dr->max_draft_rows;
        const uint32_t D = dr->cfg.hidden_size;
        const uint32_t I = dr->cfg.intermediate_size;
        const uint32_t C = Q4_TAP_RING_ROWS;
    auto am = [&](auto **p, size_t n) -> SfStatus { return hip_ck(hipMalloc((void **)p, n * sizeof(**p))); };
        if ((s = hip_ck(hipHostMalloc((void **)&dr->h_prop_args, sizeof(Q4DfProposeArgs), 0))) != SF_OK
            || (s = hip_ck(hipMalloc((void **)&dr->d_prop_args, sizeof(Q4DfProposeArgs)))) != SF_OK
            || (s = hip_ck(hipHostMalloc((void **)&dr->h_abs_args, sizeof(Q4DfAbsorbArgs), 0))) != SF_OK
            || (s = hip_ck(hipMalloc((void **)&dr->d_abs_args, sizeof(Q4DfAbsorbArgs)))) != SF_OK
            || (s = hip_ck(hipHostMalloc((void **)&dr->h_absorb_start, 4u, 0))) != SF_OK
            || (s = am(&dr->d_absorb_start, 1u)) != SF_OK || (s = am(&dr->d_pos, C)) != SF_OK
            || (s = am(&dr->d_ctx_in, (size_t)C * Q4_DFLASH_TAPS * D)) != SF_OK
            || (s = am(&dr->d_ctx_h, (size_t)C * D)) != SF_OK || (s = am(&dr->d_h, (size_t)R * D)) != SF_OK
            || (s = am(&dr->d_xn, (size_t)R * D)) != SF_OK || (s = am(&dr->d_conv_out, (size_t)R * D)) != SF_OK
            || (s = am(&dr->d_dyn, (size_t)R * 512u)) != SF_OK || (s = am(&dr->d_q, (size_t)R * D)) != SF_OK
            || (s = am(&dr->d_k, (size_t)C * 256u)) != SF_OK || (s = am(&dr->d_v, (size_t)C * 256u)) != SF_OK
            || (s = am(&dr->d_qf, (size_t)R * 16u * 128u)) != SF_OK || (s = am(&dr->d_kf, (size_t)R * 2u * 128u)) != SF_OK
            || (s = am(&dr->d_attn, (size_t)R * D)) != SF_OK || (s = am(&dr->d_g, (size_t)R * I)) != SF_OK
            || (s = am(&dr->d_u, (size_t)R * I)) != SF_OK || (s = am(&dr->d_sel, (size_t)R * Q4_DFLASH_SEL_RANK)) != SF_OK
            || (s = am(&dr->d_draft_out, be->max_logit_rows)) != SF_OK || (s = am(&dr->d_conf_out, be->max_logit_rows)) != SF_OK
            || (s = hip_ck(hipHostMalloc((void **)&dr->h_draft_out, (size_t)be->max_logit_rows * 4u, 0))) != SF_OK
            || (s = hip_ck(hipHostMalloc((void **)&dr->h_conf_out, (size_t)be->max_logit_rows * 4u, 0))) != SF_OK) goto fail;
    }

    dr->active = 1u;
    *out_dr = dr;
    return SF_OK;

fail:
    if (d_a4tmp != nullptr) { (void)hipStreamSynchronize(be->stream); (void)hipFree(d_a4tmp); }
    if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
    if (st != nullptr) q4_st_close(st);
    q4_backend_draft_destroy(be, dr);
    return s;
}

static inline void q4_tp2_df_lm_head_topk(
    Q4Backend *be, Q4DrafterBe *dr, const uint16_t *df_in, uint32_t draft_rows, uint32_t tk, int narrow, hipStream_t stream
) {
#ifdef Q4_ENABLE_TP2
    const Q4Tp2P4State *p4_h = static_cast<const Q4Tp2P4State *>(be->comm.p4_state);
    const void *r1h = (p4_h != nullptr && p4_h->df_r1_hi.ready) ? (const void *)&p4_h->df_r1_hi : nullptr;
    if (q4_tp2_head_screen_draft_topk(&be->head_screen, df_in, be->d_logits, be->d_out_max,
            be->d_out_top_ids, be->d_out_top_vals, draft_rows, tk, be->vocab_start, narrow, r1h, stream)) return;
#else
    (void)narrow;
#endif
    const Q4DevProj *df_lmp = (dr->lm_head_i4.kind != Q4_PROJ_NONE) ? &dr->lm_head_i4 : &be->lm_head;
    void *lmo = be->d_logits;
    if (!q4_w10_try_dense_exl3<1>(df_in, &df_lmp, &lmo, 1u, draft_rows, &be->w10, stream))
        q4_project_exl3_multi<1>(df_in, &df_lmp, &lmo, 1u, be->d_xh, draft_rows, stream);
#ifdef Q4_ENABLE_TP2
    q4_tp2_fast_logits_topk(be->d_logits, be->d_part_max, be->d_part_idx, nullptr, nullptr,
        be->d_out_max, nullptr, be->d_out_top_ids, be->d_out_top_vals, draft_rows, be->vocab_local, be->vocab_start, tk, &be->w10, stream);
#else
    q4_logits_stage1_kernel<<<dim3(Q4_LOGIT_SPLITS, draft_rows), 256, 0, stream>>>(
        be->d_logits, be->d_part_max, be->d_part_idx, nullptr, be->d_part_top_ids, be->d_part_top_vals, be->vocab_local, be->vocab_start, tk);
    q4_logits_stage2_kernel<<<draft_rows, 256, 0, stream>>>(
        be->d_part_max, be->d_part_idx, nullptr, be->d_part_top_ids, be->d_part_top_vals, nullptr, be->d_out_max, nullptr, be->d_out_top_ids, be->d_out_top_vals, tk);
#endif
}

static void q4_df_launch_propose_body(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t num_slots, uint32_t batch_w, int narrow, hipStream_t stream
) {
    const uint32_t block_rows = batch_w + 1u;
    const uint32_t draft_rows = num_slots * batch_w;
    const uint32_t D = dr->cfg.hidden_size, I = dr->cfg.intermediate_size, win = dr->cfg.sliding_window;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    const uint32_t tk = dr->cfg.selector_top_k;
    const bool is_tp2 = (be->comm.enabled != 0u);
    const bool is_r0 = (!is_tp2 || be->comm.rank == 0u);
    const bool split = (is_tp2 && dr->active && num_slots >= 2u);
    const uint32_t s0 = split ? ((num_slots + 1u) >> 1u) : num_slots;
    const uint32_t s1 = num_slots - s0;
    const uint32_t my_slots = split ? (is_r0 ? s0 : s1) : (is_r0 ? num_slots : 0u);
    const uint32_t my_total_rows = my_slots * block_rows;

    if (dr->active && my_slots > 0u) {
        if (be->embed_kind == Q4_PROJ_INT8_W32)
            q4_embed_int8_w32_kernel<<<my_total_rows, 256, 0, stream>>>(
                (const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales, dr->d_prop_args->tokens, dr->d_h, my_total_rows, 1u, D);
        else
            q4_embed_bf16_kernel<<<my_total_rows, 256, 0, stream>>>(
                (const uint16_t *)be->embed_w, dr->d_prop_args->tokens, dr->d_h, my_total_rows, 1u, D);

        const float neg_log2_theta = -log2f(dr->cfg.rope_theta);
        q4_df_rmsnorm_kernel<<<my_total_rows, 256, 0, stream>>>(
            dr->d_h, dr->layers[0].in_norm, dr->d_xn, my_total_rows, D, dr->cfg.rms_norm_eps);
        for (uint32_t l = 0u; l < dr->cfg.num_layers; ++l) {
            const Q4DfDevLayer &L = dr->layers[l];
            q4_tp2_df_kp_dyn_conv(dr->d_xn, L.attn_kp, L.attn_base_k, dr->d_dyn, dr->d_conv_out,
                my_total_rows, D, dr->cfg.conv_group_size, block_rows, stream);
            const Q4DevProj *qkvp[3] = { &L.q_proj, &L.k_proj, &L.v_proj };
            void *qkvo[3] = { dr->d_q, dr->d_k, dr->d_v };
            q4_tp2_df_project_multi<0>(dr->d_conv_out, qkvp, qkvo, 3u, my_total_rows, stream);

            q4_tp2_df_qk_rope_joint_k<<<(my_total_rows * 18u + 7u) / 8u, 256, 0, stream>>>(
                dr->d_q, dr->d_k, L.q_norm, L.k_norm, dr->d_prop_args->pos,
                dr->d_qf, dr->d_kf, my_total_rows, neg_log2_theta, dr->cfg.rms_norm_eps);
            q4_df_attn_kernel<<<dim3(16u, block_rows, my_slots), 256, 0, stream>>>(
                dr->d_qf, dr->d_kf, dr->d_v, dr->d_prop_args, (size_t)l * layer_kv_elems, dr->d_attn, block_rows, win, dr->cfg.is_causal);
            const Q4DevProj *op = &L.o_proj; void *oo = dr->d_conv_out;
            q4_tp2_df_project_multi<0>(dr->d_attn, &op, &oo, 1u, my_total_rows, stream);
            q4_tp2_df_dyn_conv_rms_k<<<my_total_rows, 256, 0, stream>>>(
                dr->d_conv_out, dr->d_dyn, L.attn_base_k, dr->d_h, L.post_norm, dr->d_xn,
                D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, 0u);

            q4_tp2_df_kp_dyn_conv(dr->d_xn, L.mlp_kp, L.mlp_base_k, dr->d_dyn, dr->d_conv_out,
                my_total_rows, D, dr->cfg.conv_group_size, block_rows, stream);
            const Q4DevProj *gup[2] = { &L.gate_proj, &L.up_proj };
            void *guo[2] = { dr->d_g, dr->d_u };
            q4_tp2_df_project_multi<0>(dr->d_conv_out, gup, guo, 2u, my_total_rows, stream);
            if ((I & 7u) == 0u) {
                const size_t sn8 = ((size_t)my_total_rows * I) >> 3u;
                q4_tp2_swiglu_bf16_vec_k<<<(uint32_t)((sn8 + 255u) / 256u), 256, 0, stream>>>(dr->d_g, dr->d_u, dr->d_g, sn8);
            } else {
                const size_t sn = (size_t)my_total_rows * I;
                q4_swiglu_bf16_kernel<<<(uint32_t)((sn + 255u) / 256u), 256, 0, stream>>>(dr->d_g, dr->d_u, dr->d_g, sn);
            }
            const Q4DevProj *dp = &L.down_proj; void *do_ = dr->d_conv_out;
            q4_tp2_df_project_multi<0>(dr->d_g, &dp, &do_, 1u, my_total_rows, stream);
            const uint32_t is_last_l = (l + 1u == dr->cfg.num_layers) ? 1u : 0u;
            q4_tp2_df_dyn_conv_rms_k<<<my_total_rows, 256, 0, stream>>>(
                dr->d_conv_out, dr->d_dyn, L.mlp_base_k, dr->d_h,
                is_last_l ? dr->final_norm : dr->layers[l + 1u].in_norm, dr->d_xn,
                D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, is_last_l);
        }
    }

    const uint16_t *df_out = is_r0 ? dr->d_xn : be->d_logit_in;
    if (split) {
        q4_tp2_allgather_split_bf16(
            dr->d_xn, is_r0 ? dr->d_xn : be->d_logit_in,
            (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch,
            be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t),
            (size_t)s0 * batch_w * D, (size_t)s1 * batch_w * D, stream);
    } else if (is_tp2) {
        q4_tp2_bcast_bf16(&be->comm, is_r0 ? dr->d_xn : nullptr, is_r0 ? nullptr : be->d_logit_in, (size_t)draft_rows * D, stream);
    }
    q4_tp2_df_lm_head_topk(be, dr, df_out, draft_rows, tk, narrow, stream);
    if (is_tp2)
        q4_tp2_merge_logits(&be->comm, nullptr, be->d_out_max, nullptr, be->d_out_top_ids, be->d_out_top_vals, draft_rows, tk, stream);
    if (is_r0 && dr->sel_proj.kind != Q4_PROJ_NONE)
        q4_project<1>(df_out, dr->sel_proj, dr->d_sel, nullptr, draft_rows, stream);
    if (is_r0) {
        uint32_t *df_tok_dst = dr->d_draft_out;
        float *df_conf_dst = dr->d_conf_out;
#ifdef Q4_ENABLE_TP2
        Q4Tp2P4State *p4 = static_cast<Q4Tp2P4State *>(be->comm.p4_state);
        if (p4 != nullptr && p4->d_df_out != nullptr && draft_rows <= 64u) {
            df_tok_dst = p4->d_df_out->tokens; df_conf_dst = p4->d_df_out->confs;
        }
#endif
        q4_df_bigram_decode_kernel<<<num_slots, 256, 0, stream>>>(
            dr->d_pred_cb, dr->d_succ_cb, dr->d_prop_args,
            be->d_out_top_ids, be->d_out_top_vals, dr->d_sel,
            df_tok_dst, df_conf_dst, batch_w, tk, dr->cfg.vocab_size);
    }
}

static void q4_tp2_prewarm_graphs(Q4Backend *be, Q4DrafterBe *dr, uint32_t max_slots, uint32_t max_dw) {
    if (be == nullptr || !be->has_real_weights || !be->has_lm_head
        || !be->comm.enabled || be->max_logit_rows < 64u) return;
    if (hipSetDevice((int)be->device_index) != hipSuccess) return;
    Q4Tp2GraphCache *gc = q4_tp2_get_graph_cache(be);
    if (gc == nullptr) return;
    const uint32_t lim_s = (max_slots > 0u && max_slots < be->max_slots) ? max_slots : be->max_slots;
    const uint32_t lim_dw = (max_dw > 0u && max_dw <= 7u) ? max_dw : 7u;

    auto cap_target = [&](uint32_t mode, uint32_t ns, uint32_t M, uint32_t flags, uint32_t top_k, uint8_t is_sp) {
        Q4GraphKey key{};
        key.mode = mode; key.num_slots = ns; key.total_tokens = M;
        key.flags = flags & Q4_TP2_GRAPH_FLAG_MASK; key.top_k = top_k; key.is_sparse = is_sp; key.valid = 1u;
        int free_idx = -1;
        for (uint32_t g = 0u; g < Q4_TP2_GRAPH_CACHE_CAP; ++g) {
            if (gc->entries[g].key.valid && memcmp(&gc->entries[g].key, &key, sizeof(key)) == 0) return;
            if (free_idx < 0 && !gc->entries[g].key.valid) free_idx = (int)g;
        }
        if (free_idx < 0) return;
        Q4GraphEntry *ent = &gc->entries[free_idx];
        if (hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal) != hipSuccess) return;
        q4_launch_forward_chunk(be, nullptr, nullptr, nullptr, ns, M,
            (mode == SF_STEP_VERIFY_REPLAY) ? 1 : 0, (int)is_sp, 1, 0, top_k, nullptr, be->stream);
        if (hipStreamEndCapture(be->stream, &ent->graph) != hipSuccess) { ent->graph = nullptr; return; }
        if (hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0) != hipSuccess) {
            (void)hipGraphDestroy(ent->graph); ent->graph = nullptr; ent->exec = nullptr; return;
        }
        ent->key = key;
    };
    const uint32_t fl_s = SF_STEP_FLAG_RETURN_TOPK, fl_g = 0u;
    cap_target(SF_STEP_DECODE, 1u, 1u, fl_s, 1u, 0u); cap_target(SF_STEP_DECODE, 1u, 1u, fl_s, 1u, 1u);
    cap_target(SF_STEP_DECODE, 1u, 1u, fl_g, 0u, 0u); cap_target(SF_STEP_DECODE, 1u, 1u, fl_g, 0u, 1u);
    for (uint32_t m = 2u; m <= lim_dw + 1u; ++m) {
        cap_target(SF_STEP_VERIFY_REPLAY, 1u, m, fl_s, 1u, 0u); cap_target(SF_STEP_VERIFY_REPLAY, 1u, m, fl_s, 1u, 1u);
        cap_target(SF_STEP_VERIFY_REPLAY, 1u, m, fl_g, 0u, 0u); cap_target(SF_STEP_VERIFY_REPLAY, 1u, m, fl_g, 0u, 1u);
    }
    for (uint32_t ns = 2u; ns <= lim_s; ++ns) cap_target(SF_STEP_DECODE, ns, ns, fl_s, 1u, 0u);
    if (lim_s >= 2u) {
        const uint32_t m2_max = (2u * (lim_dw + 1u) < 16u) ? (2u * (lim_dw + 1u)) : 16u;
        for (uint32_t m = 2u; m <= m2_max; ++m) cap_target(SF_STEP_VERIFY_REPLAY, 2u, m, fl_s, 1u, 0u);
    }
    if (lim_s >= 3u) {
        const uint32_t m8_max = (lim_s * (lim_dw + 1u) < 64u) ? (lim_s * (lim_dw + 1u)) : 64u;
        for (uint32_t m = 4u; m <= m8_max; ++m) cap_target(SF_STEP_VERIFY_REPLAY, 8u, m, fl_s, 1u, 0u);
    }
    if (dr == nullptr || !dr->active) return;
    if (be->comm.df_abs_graphs_64 == nullptr) be->comm.df_abs_graphs_64 = calloc(64u, sizeof(Q4DfAbsorbGraphEntry));
    auto *atbl = static_cast<Q4DfAbsorbGraphEntry *>(be->comm.df_abs_graphs_64);
    const uint32_t hot_tw[] = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 24u, 32u, 48u, 64u };
    for (uint32_t tw : hot_tw) {
        if (atbl == nullptr || tw > lim_s * (lim_dw + 1u)) continue;
        Q4DfAbsorbGraphEntry &e = atbl[tw - 1u];
        if (e.key.valid || hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal) != hipSuccess) continue;
        q4_tp2_df_launch_absorb_batch(dr, tw, be->stream);
        if (hipStreamEndCapture(be->stream, &e.graph) != hipSuccess) { e.graph = nullptr; continue; }
        if (hipGraphInstantiate(&e.exec, e.graph, nullptr, nullptr, 0) != hipSuccess) {
            (void)hipGraphDestroy(e.graph); e.graph = nullptr; e.exec = nullptr; continue;
        }
        e.key.total_want = tw; e.key.valid = 1u;
    }
    auto cap_df = [&](uint32_t ns, uint32_t bw, uint8_t narrow) {
        if (ns > lim_s || ns * (bw + 1u) > 128u || ns * bw > be->max_logit_rows) return;
        Q4DfGraphKey key{}; key.num_slots = ns; key.batch_w = bw; key.narrow = narrow; key.valid = 1u;
        int free_idx = -1;
        for (uint32_t g = 0u; g < Q4_TP2_DF_GRAPH_CAP; ++g) {
            if (gc->df_graphs[g].key.valid && memcmp(&gc->df_graphs[g].key, &key, sizeof(key)) == 0) return;
            if (free_idx < 0 && !gc->df_graphs[g].key.valid) free_idx = (int)g;
        }
        if (free_idx < 0) return;
        Q4DfGraphEntry *ent = &gc->df_graphs[free_idx];
        if (hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal) != hipSuccess) return;
        q4_df_launch_propose_body(be, dr, ns, bw, (int)narrow, be->stream);
        if (hipStreamEndCapture(be->stream, &ent->graph) != hipSuccess) { ent->graph = nullptr; return; }
        if (hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0) != hipSuccess) {
            (void)hipGraphDestroy(ent->graph); ent->graph = nullptr; ent->exec = nullptr; return;
        }
        ent->key = key;
    };
    for (uint32_t bw = 1u; bw <= lim_dw; ++bw) cap_df(1u, bw, 1u);
    for (uint32_t ns = 2u; ns <= lim_s; ++ns) cap_df(ns, lim_dw, 1u);
}

static SfStatus q4_df_run_graphed(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t num_slots, uint32_t batch_w, int narrow, char *err, size_t err_cap
) {
    Q4Tp2GraphCache *gc = q4_tp2_get_graph_cache(be);
    Q4DfGraphEntry *tbl = (gc != nullptr) ? gc->df_graphs : dr->graphs;
    const uint32_t cap = (gc != nullptr) ? Q4_TP2_DF_GRAPH_CAP : Q4_DF_GRAPH_CAP;
    static uint32_t s_df_evict_next = 0u;
    uint32_t &ev_next = (gc != nullptr) ? gc->df_evict_next : s_df_evict_next;
    Q4DfGraphKey key{};
    key.num_slots = num_slots; key.batch_w = batch_w; key.narrow = (uint8_t)(narrow ? 1u : 0u); key.valid = 1u;

    int found = -1, free_idx = -1;
    for (uint32_t g = 0u; g < cap; ++g) {
        if (tbl[g].key.valid && memcmp(&tbl[g].key, &key, sizeof(key)) == 0) { found = (int)g; break; }
        if (free_idx < 0 && !tbl[g].key.valid) free_idx = (int)g;
    }
    if (found >= 0) { Q4_HIP_CK(hipGraphLaunch(tbl[found].exec, be->stream), err, err_cap); return SF_OK; }
    if (free_idx < 0) { free_idx = (int)(ev_next % cap); ev_next = (ev_next + 1u) % cap; }
    Q4DfGraphEntry *ent = &tbl[free_idx];
    if (ent->exec != nullptr) (void)hipGraphExecDestroy(ent->exec);
    if (ent->graph != nullptr) (void)hipGraphDestroy(ent->graph);
    memset(ent, 0, sizeof(*ent));
    Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
    q4_df_launch_propose_body(be, dr, num_slots, batch_w, narrow, be->stream);
    Q4_HIP_CK(hipStreamEndCapture(be->stream, &ent->graph), err, err_cap);
    Q4_HIP_CK(hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0), err, err_cap);
    ent->key = key;
    Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
    return SF_OK;
}

static inline void q4_df_fill_fallback_out(const SfDraftProposeInput *in, uint32_t max_w, SfDraftProposeOutput *out) {
    uint32_t off = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t w = (in->target_widths[b] > max_w) ? max_w : in->target_widths[b];
        out->out_widths[b] = w;
        for (uint32_t d = 0u; d < w && off < out->out_tokens_cap; ++d) {
            if (out->out_confidences != nullptr) out->out_confidences[off] = 0.5f;
            out->out_draft_tokens[off++] = in->anchor_tokens[b];
        }
    }
}

extern "C" SfStatus q4_backend_draft_propose_sampled(
    Q4Backend *be, Q4DrafterBe *dr,
    const SfDraftProposeInput *in, const SfSlotSamplingParamsV1 *slot_sampling,
    SfDraftProposeOutput *out, char *err, size_t err_cap
) {
    uint32_t max_w = (dr->cfg.block_size > 1u) ? (dr->cfg.block_size - 1u) : 7u;
    uint32_t batch_w = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t w = (in->target_widths[b] > max_w) ? max_w : in->target_widths[b];
        if (w > batch_w) batch_w = w;
    }
    if (batch_w == 0u) {
        if (out->out_widths != nullptr) memset(out->out_widths, 0, (size_t)in->num_slots * sizeof(uint32_t));
        return SF_OK;
    }
    const uint32_t block_rows = batch_w + 1u;
    const uint32_t total_rows = in->num_slots * block_rows;
    const uint32_t draft_rows = in->num_slots * batch_w;

    if (!dr->active) { q4_df_fill_fallback_out(in, max_w, out); return SF_OK; }

    if (total_rows > dr->max_draft_rows || draft_rows > be->max_logit_rows || in->num_slots > 8u) {
        snprintf(err, err_cap, "draft batch rows %u > %u", total_rows, dr->max_draft_rows);
        return SF_ERR_INVALID_ARG;
    }

    const bool is_tp2 = (be->comm.enabled != 0u);
    const bool is_r0 = (!is_tp2 || be->comm.rank == 0u);
    const bool split = (is_tp2 && in->num_slots >= 2u);
    const uint32_t s0 = split ? ((in->num_slots + 1u) >> 1u) : in->num_slots;
    const uint32_t my_start = (split && !is_r0) ? s0 : 0u;
    const uint32_t my_slots = split ? (is_r0 ? s0 : (in->num_slots - s0)) : (is_r0 ? in->num_slots : 0u);

    int narrow = (be->head_screen.ready && be->head_screen.N == 124160u) ? 1 : 0;
    Q4DfProposeArgs *pa = dr->h_prop_args;
    bool r1_async_df = false;
#ifdef Q4_ENABLE_TP2
    Q4Tp2P4State *p4d = static_cast<Q4Tp2P4State *>(be->comm.p4_state);
    if (!is_r0 && p4d != nullptr) {
        if (p4d->h_prop_r1_ring == nullptr) (void)hipHostMalloc(&p4d->h_prop_r1_ring, 4u * sizeof(Q4DfProposeArgs), 0);
        if (p4d->h_prop_r1_ring != nullptr) {
            pa = static_cast<Q4DfProposeArgs *>(p4d->h_prop_r1_ring) + (p4d->r1_df_idx++ & 3u);
            r1_async_df = true;
        }
    }
#endif
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        SfStatus s = q4_df_ensure_slot(dr, sid, err, err_cap);
        if (s != SF_OK) return s;
        q4_df_sl_observe(&dr->slots[sid], in->anchor_tokens[b]);
        if (dr->slots[sid].sl_widened) narrow = 0;
        pa->anchors[b] = in->anchor_tokens[b]; pa->slot_pos0[b] = in->pos_offsets[b];
        pa->slot_temp[b] = (slot_sampling != nullptr) ? slot_sampling[b].temperature : 0.0f;
        pa->slot_seed[b] = (slot_sampling != nullptr) ? slot_sampling[b].seed : 0ULL;
    }
    for (uint32_t lb = 0u; lb < my_slots; ++lb) {
        const uint32_t b = my_start + lb, sid = in->slot_ids[b];
        pa->kv_lens[lb] = dr->slots[sid].kv_len;
        pa->k_cache[lb] = dr->slots[sid].k_cache; pa->v_cache[lb] = dr->slots[sid].v_cache;
        pa->tokens[(size_t)lb * block_rows] = in->anchor_tokens[b];
        pa->pos[(size_t)lb * block_rows] = in->pos_offsets[b];
        for (uint32_t d = 1u; d < block_rows; ++d) {
            pa->tokens[(size_t)lb * block_rows + d] = dr->cfg.mask_token_id;
            pa->pos[(size_t)lb * block_rows + d] = in->pos_offsets[b] + d;
        }
    }
    if (is_r0 || my_slots > 0u)
        Q4_HIP_CK(hipMemcpyAsync(dr->d_prop_args, pa, sizeof(Q4DfProposeArgs), hipMemcpyHostToDevice, be->stream), err, err_cap);

    SfStatus gs = q4_df_run_graphed(be, dr, in->num_slots, batch_w, narrow, err, err_cap);
    if (gs != SF_OK) return gs;

    if (!is_r0) {
        if (!r1_async_df) Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
#ifdef Q4_ENABLE_TP2
        else if (p4d != nullptr) p4d->r1_async_pending = 1u;
#endif
        q4_df_fill_fallback_out(in, max_w, out);
        return SF_OK;
    }

    const uint32_t *hd_tok = dr->h_draft_out;
    const float *hd_conf = dr->h_conf_out;
#ifdef Q4_ENABLE_TP2
    Q4Tp2P4State *p4 = static_cast<Q4Tp2P4State *>(be->comm.p4_state);
    if (p4 != nullptr && p4->d_df_out != nullptr && draft_rows <= 64u) {
        Q4_HIP_CK(hipMemcpyAsync(p4->h_df_out, p4->d_df_out, offsetof(Q4Tp2DfOut64, confs) + (size_t)draft_rows * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
        hd_tok = p4->h_df_out->tokens; hd_conf = p4->h_df_out->confs;
    } else
#endif
    {
        Q4_HIP_CK(hipMemcpyAsync(dr->h_draft_out, dr->d_draft_out, (size_t)draft_rows * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(dr->h_conf_out, dr->d_conf_out, (size_t)draft_rows * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
    }
    Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
    uint32_t out_off = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t w = (in->target_widths[b] > max_w) ? max_w : in->target_widths[b];
        out->out_widths[b] = w;
        if (out_off + w > out->out_tokens_cap) return SF_ERR_BUFFER_TOO_SMALL;
        const size_t base = (size_t)b * batch_w;
        for (uint32_t d = 0u; d < w; ++d) {
            out->out_draft_tokens[out_off + d] = hd_tok[base + d];
            if (out->out_confidences != nullptr) out->out_confidences[out_off + d] = hd_conf[base + d];
        }
        out_off += w;
    }
    return SF_OK;
}

extern "C" SfStatus q4_backend_draft_propose(Q4Backend *be, Q4DrafterBe *dr, const SfDraftProposeInput *in, SfDraftProposeOutput *out, char *err, size_t err_cap) {
    return q4_backend_draft_propose_sampled(be, dr, in, nullptr, out, err, err_cap);
}

#endif /* Q4_TP2_DFLASH_RUN_HPP */
