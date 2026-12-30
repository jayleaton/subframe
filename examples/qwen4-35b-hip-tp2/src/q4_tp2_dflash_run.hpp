/*
 * q4_tp2_dflash_run.hpp — TP=2 DFlash2 runtime override: reuses target_head2b (saves 63.5 MiB
 * VRAM) and uses fused 2-bit top-4/strip -> top-K (eliminates 28 MiB logit write/read + stage1/2).
 */
#ifndef Q4_TP2_DFLASH_RUN_HPP
#define Q4_TP2_DFLASH_RUN_HPP
#define Q4_HIP_DFLASH_RUN_HPP
#define Q4_HIP_DFLASH_ABSORB_HPP

#include "q4_tp2_affine4.hpp"
#include "q4_tp2_sp.hpp"

static void q4_launch_forward_chunk(
    Q4Backend *, const uint32_t *, const uint32_t *, const uint32_t *, uint32_t, uint32_t,
    int, int, int, int, uint32_t, uint64_t *, hipStream_t);
static void q4_tp2_prewarm_graphs(Q4Backend *be, Q4DrafterBe *dr);

extern "C" SfStatus q4_backend_draft_load(
    Q4Backend *be, const SfDraftLoadParams *params,
    Q4DrafterBe **out_dr, SfDrafterDesc *out_desc, char *err, size_t err_cap
) {
    Q4DrafterBe *dr = (Q4DrafterBe *)calloc(1u, sizeof(Q4DrafterBe));
    if (dr == nullptr) return SF_ERR_OUT_OF_MEMORY;
    Q4StIndex *st = nullptr;
    float *d_wtmp = nullptr;
    size_t d_wtmp_cap = 0u;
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

    max_w = (dr->cfg.block_size > 1u) ? (dr->cfg.block_size - 1u) : 7u;
    if (params->max_draft_width > 0u && params->max_draft_width < max_w) {
        max_w = params->max_draft_width;
    }
    out_desc->max_draft_width = max_w;
    out_desc->step1_width = max_w;
    out_desc->est_draft_us = 700u;
    out_desc->drafter_flags = SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
                            | SF_DRAFTER_FLAG_EMITS_CONFIDENCES;

    /* Reuse target_head2b on TP=2 EXL3 to avoid duplicating 63.5 MiB VRAM + load build time. */
    if (be->has_real_weights && be->has_lm_head) {
        if ((s = hip_ck(hipSetDevice((int)be->device_index))) != SF_OK) goto fail;
        if (be->lm_head.kind == Q4_PROJ_INT8_W32_TILED) {
            s = q4_clone_tiled_i8_to_i4(&be->lm_head, &dr->lm_head_i4, &dr->vram_bytes, be->stream, err, err_cap);
            if (s != SF_OK) goto fail;
            be->lm_head_i4_ref = &dr->lm_head_i4;
        } else if (be->lm_head.kind == Q4_PROJ_EXL3) {
#ifdef Q4_ENABLE_TP2
            if (!be->comm.target_head2b.ready)
#endif
            {
                (void)q4_w10_head2b_build(
                    be->lm_head.w, be->lm_head.suh, be->lm_head.svh,
                    be->lm_head.k_bits * 2u, be->lm_head.K, be->lm_head.N,
                    be->max_logit_rows, &dr->head2b, &dr->vram_bytes, be->stream
                );
            }
        }
    }

    if (!be->has_real_weights || be->topo.tp_rank != 0u || !found) {
        dr->active = 0u;
        q4_tp2_prewarm_graphs(be, dr);
        *out_dr = dr;
        return SF_OK;
    }

    if ((s = hip_ck(hipSetDevice((int)be->device_index))) != SF_OK) goto fail;
    s = q4_st_open(params->drafter_dir, &st, err, err_cap);
    if (s != SF_OK || st == nullptr || st->num_shards == 0u) {
        if (s == SF_OK) { snprintf(err, err_cap, "no safetensors in drafter_dir"); s = SF_ERR_WEIGHTS; }
        goto fail;
    }

    if ((s = q4_tp2_df_upload_affine4(st, "fc.weight", &dr->fc, vb, err, err_cap)) != SF_OK) goto fail;
    if ((s = q4_df_upload_norm(st, "hidden_norm.weight", dr->cfg.hidden_size, &dr->hidden_norm, vb, err, err_cap)) != SF_OK) goto fail;
    if ((s = q4_df_upload_norm(st, "norm.weight", dr->cfg.hidden_size, &dr->final_norm, vb, err, err_cap)) != SF_OK) goto fail;
    if ((s = q4_df_upload_int8(st, "candidate_selector.hidden_projection.weight", &dr->sel_proj, vb, err, err_cap)) != SF_OK) goto fail;

    {
        Q4TensorView tv_p{}, tv_s{};
        if (q4_st_find(st, "candidate_selector.predecessor_codebook", &tv_p)
            && q4_st_find(st, "candidate_selector.successor_codebook", &tv_s)) {
            void *dp = nullptr, *ds = nullptr;
            if ((s = q4_upload_raw(tv_p.data, tv_p.nbytes, &dp, vb, err, err_cap)) != SF_OK) goto fail;
            if ((s = q4_upload_raw(tv_s.data, tv_s.nbytes, &ds, vb, err, err_cap)) != SF_OK) goto fail;
            dr->d_pred_cb = (uint16_t *)dp;
            dr->d_succ_cb = (uint16_t *)ds;
        }
    }

    for (uint32_t i = 0u; i < dr->cfg.num_layers; ++i) {
        Q4DfDevLayer *L = &dr->layers[i];
        char key[256];
        auto up_i8 = [&](const char *suf, Q4DevProj *p) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.%s", i, suf);
            return q4_df_upload_int8(st, key, p, vb, err, err_cap);
        };
        auto up_a4 = [&](const char *suf, Q4DevProj *p) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.%s", i, suf);
            return q4_tp2_df_upload_affine4(st, key, p, vb, err, err_cap);
        };
        auto up_n = [&](const char *suf, uint32_t n, float **p) -> SfStatus {
            snprintf(key, sizeof(key), "layers.%u.%s", i, suf);
            return q4_df_upload_norm(st, key, n, p, vb, err, err_cap);
        };
        if ((s = up_n("input_layernorm.weight", dr->cfg.hidden_size, &L->in_norm)) != SF_OK) goto fail;
        if ((s = up_n("post_attention_layernorm.weight", dr->cfg.hidden_size, &L->post_norm)) != SF_OK) goto fail;
        if ((s = up_n("self_attn.q_norm.weight", dr->cfg.head_dim, &L->q_norm)) != SF_OK) goto fail;
        if ((s = up_n("self_attn.k_norm.weight", dr->cfg.head_dim, &L->k_norm)) != SF_OK) goto fail;

        Q4TensorView tv_b{};
        snprintf(key, sizeof(key), "layers.%u.attention_conv.base_kernel", i);
        if (!q4_st_find(st, key, &tv_b)) { s = SF_ERR_WEIGHTS; goto fail; }
        void *db = nullptr;
        if ((s = q4_upload_raw(tv_b.data, tv_b.nbytes, &db, vb, err, err_cap)) != SF_OK) goto fail;
        L->attn_base_k = (uint16_t *)db;

        snprintf(key, sizeof(key), "layers.%u.mlp_conv.base_kernel", i);
        if (!q4_st_find(st, key, &tv_b)) { s = SF_ERR_WEIGHTS; goto fail; }
        if ((s = q4_upload_raw(tv_b.data, tv_b.nbytes, &db, vb, err, err_cap)) != SF_OK) goto fail;
        L->mlp_base_k = (uint16_t *)db;

        if ((s = up_i8("attention_conv.kernel_projection.weight", &L->attn_kp)) != SF_OK) goto fail;
        if ((s = up_i8("mlp_conv.kernel_projection.weight", &L->mlp_kp)) != SF_OK) goto fail;
        if ((s = up_a4("self_attn.q_proj.weight", &L->q_proj)) != SF_OK) goto fail;
        if ((s = up_a4("self_attn.k_proj.weight", &L->k_proj)) != SF_OK) goto fail;
        if ((s = up_a4("self_attn.v_proj.weight", &L->v_proj)) != SF_OK) goto fail;
        if ((s = up_a4("self_attn.o_proj.weight", &L->o_proj)) != SF_OK) goto fail;
        if ((s = up_a4("mlp.gate_proj.weight", &L->gate_proj)) != SF_OK) goto fail;
        if ((s = up_a4("mlp.up_proj.weight", &L->up_proj)) != SF_OK) goto fail;
        if ((s = up_a4("mlp.down_proj.weight", &L->down_proj)) != SF_OK) goto fail;
    }
    q4_st_close(st);
    st = nullptr;

    {
        auto cvt8 = [&](Q4DevProj *p) -> SfStatus {
            if (p->kind == Q4_TP2_PROJ_AFFINE4) return SF_OK;
            return q4_convert_proj_to_tiled_i8(p, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap);
        };
        if ((s = cvt8(&dr->fc)) != SF_OK || (s = cvt8(&dr->sel_proj)) != SF_OK) goto fail;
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
        auto am = [&](auto **p, size_t n) -> SfStatus {
            return hip_ck(hipMalloc((void **)p, n * sizeof(**p)));
        };
        if ((s = hip_ck(hipHostMalloc((void **)&dr->h_prop_args, sizeof(Q4DfProposeArgs), 0))) != SF_OK) goto fail;
        if ((s = hip_ck(hipMalloc((void **)&dr->d_prop_args, sizeof(Q4DfProposeArgs)))) != SF_OK) goto fail;
        if ((s = hip_ck(hipHostMalloc((void **)&dr->h_abs_args, sizeof(Q4DfAbsorbArgs), 0))) != SF_OK) goto fail;
        if ((s = hip_ck(hipMalloc((void **)&dr->d_abs_args, sizeof(Q4DfAbsorbArgs)))) != SF_OK) goto fail;
        if ((s = hip_ck(hipHostMalloc((void **)&dr->h_absorb_start, 4u, 0))) != SF_OK) goto fail;
        if ((s = am(&dr->d_absorb_start, 1u)) != SF_OK) goto fail;
        if ((s = am(&dr->d_pos, C)) != SF_OK) goto fail;
        if ((s = am(&dr->d_ctx_in, (size_t)C * Q4_DFLASH_TAPS * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_ctx_h, (size_t)C * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_h, (size_t)R * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_xn, (size_t)R * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_conv_out, (size_t)R * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_dyn, (size_t)R * 512u)) != SF_OK) goto fail;
        if ((s = am(&dr->d_q, (size_t)R * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_k, (size_t)C * 256u)) != SF_OK) goto fail;
        if ((s = am(&dr->d_v, (size_t)C * 256u)) != SF_OK) goto fail;
        if ((s = am(&dr->d_qf, (size_t)R * 16u * 128u)) != SF_OK) goto fail;
        if ((s = am(&dr->d_kf, (size_t)R * 2u * 128u)) != SF_OK) goto fail;
        if ((s = am(&dr->d_attn, (size_t)R * D)) != SF_OK) goto fail;
        if ((s = am(&dr->d_g, (size_t)R * I)) != SF_OK) goto fail;
        if ((s = am(&dr->d_u, (size_t)R * I)) != SF_OK) goto fail;
        if ((s = am(&dr->d_sel, (size_t)R * Q4_DFLASH_SEL_RANK)) != SF_OK) goto fail;
        if ((s = am(&dr->d_draft_out, be->max_logit_rows)) != SF_OK) goto fail;
        if ((s = am(&dr->d_conf_out, be->max_logit_rows)) != SF_OK) goto fail;
        if ((s = hip_ck(hipHostMalloc((void **)&dr->h_draft_out, (size_t)be->max_logit_rows * 4u, 0))) != SF_OK) goto fail;
        if ((s = hip_ck(hipHostMalloc((void **)&dr->h_conf_out, (size_t)be->max_logit_rows * 4u, 0))) != SF_OK) goto fail;
    }

    dr->active = 1u;
    q4_tp2_prewarm_graphs(be, dr);
    *out_dr = dr;
    return SF_OK;

fail:
    if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
    if (st != nullptr) q4_st_close(st);
    q4_backend_draft_destroy(be, dr);
    return s;
}

static inline void q4_tp2_df_lm_head_topk(
    Q4Backend *be, Q4DrafterBe *dr, const uint16_t *df_in, uint32_t draft_rows, uint32_t tk, hipStream_t stream
) {
#ifdef Q4_ENABLE_TP2
    const Q4W10Head2b *h2b = be->comm.target_head2b.ready ? &be->comm.target_head2b : &dr->head2b;
    if (q4_tp2_head2b_topk16(
            h2b, df_in, draft_rows, be->vocab_start, tk,
            be->d_out_max, be->d_out_top_ids, be->d_out_top_vals, &be->w10, stream)) {
        return;
    }
#else
    const Q4W10Head2b *h2b = &dr->head2b;
#endif
    const Q4DevProj *df_lmp = (dr->lm_head_i4.kind != Q4_PROJ_NONE) ? &dr->lm_head_i4 : &be->lm_head;
    void *lmo = be->d_logits;
    if (!q4_w10_head2b_run(h2b, df_in, be->d_logits, draft_rows, stream)
        && !q4_w10_try_dense_exl3<1>(df_in, &df_lmp, &lmo, 1u, draft_rows, &be->w10, stream))
        q4_project_exl3_multi<1>(df_in, &df_lmp, &lmo, 1u, be->d_xh, draft_rows, stream);
#ifdef Q4_ENABLE_TP2
    q4_tp2_fast_logits_topk(
        be->d_logits, be->d_part_max, be->d_part_idx, nullptr,
        nullptr, be->d_out_max, nullptr, be->d_out_top_ids, be->d_out_top_vals,
        draft_rows, be->vocab_local, be->vocab_start, tk, &be->w10, stream
    );
#else
    dim3 s1(Q4_LOGIT_SPLITS, draft_rows);
    q4_logits_stage1_kernel<<<s1, 256, 0, stream>>>(
        be->d_logits, be->d_part_max, be->d_part_idx, nullptr,
        be->d_part_top_ids, be->d_part_top_vals, be->vocab_local, be->vocab_start, tk
    );
    q4_logits_stage2_kernel<<<draft_rows, 256, 0, stream>>>(
        be->d_part_max, be->d_part_idx, nullptr,
        be->d_part_top_ids, be->d_part_top_vals, nullptr, be->d_out_max, nullptr,
        be->d_out_top_ids, be->d_out_top_vals, tk
    );
#endif
}

static void q4_df_launch_propose_body(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t num_slots, uint32_t batch_w, hipStream_t stream
) {
    const uint32_t block_rows = batch_w + 1u;
    const uint32_t total_rows = num_slots * block_rows;
    const uint32_t draft_rows = num_slots * batch_w;
    const uint32_t D = dr->cfg.hidden_size;
    const uint32_t I = dr->cfg.intermediate_size;
    const uint32_t win = dr->cfg.sliding_window;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    const uint32_t tk = dr->cfg.selector_top_k;

    if (!dr->active) {
        q4_tp2_bcast_bf16(&be->comm, nullptr, be->d_logit_in, (size_t)draft_rows * D, stream);
        q4_tp2_df_lm_head_topk(be, dr, be->d_logit_in, draft_rows, tk, stream);
        q4_tp2_merge_logits(&be->comm, nullptr, be->d_out_max, nullptr,
                            be->d_out_top_ids, be->d_out_top_vals, draft_rows, tk, stream);
        return;
    }

    if (be->embed_kind == Q4_PROJ_INT8_W32) {
        q4_embed_int8_w32_kernel<<<total_rows, 256, 0, stream>>>(
            (const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales,
            dr->d_prop_args->tokens, dr->d_h, total_rows, 1u, D
        );
    } else {
        q4_embed_bf16_kernel<<<total_rows, 256, 0, stream>>>(
            (const uint16_t *)be->embed_w, dr->d_prop_args->tokens, dr->d_h, total_rows, 1u, D
        );
    }

    const uint32_t elem_blks = (total_rows * (D >> 3u) + 255u) / 256u;
    const float neg_log2_theta = -log2f(dr->cfg.rope_theta);
    q4_df_rmsnorm_kernel<<<total_rows, 256, 0, stream>>>(
        dr->d_h, dr->layers[0].in_norm, dr->d_xn, total_rows, D, dr->cfg.rms_norm_eps);
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ++l) {
        const Q4DfDevLayer &L = dr->layers[l];
        q4_project<0>(dr->d_xn, L.attn_kp, dr->d_dyn, nullptr, total_rows, stream);
        q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
            dr->d_xn, dr->d_dyn, L.attn_base_k, nullptr, dr->d_conv_out,
            total_rows, D, dr->cfg.conv_group_size, block_rows, 0u
        );
        const Q4DevProj *qkvp[3] = { &L.q_proj, &L.k_proj, &L.v_proj };
        void *qkvo[3] = { dr->d_q, dr->d_k, dr->d_v };
        q4_tp2_df_project_multi<0>(dr->d_conv_out, qkvp, qkvo, 3u, total_rows, stream);

        q4_tp2_df_qk_rope_joint_k<<<(total_rows * 18u + 7u) / 8u, 256, 0, stream>>>(
            dr->d_q, dr->d_k, L.q_norm, L.k_norm, dr->d_prop_args->pos,
            dr->d_qf, dr->d_kf, total_rows, neg_log2_theta, dr->cfg.rms_norm_eps
        );
        dim3 agrid(16u, block_rows, num_slots);
        q4_df_attn_kernel<<<agrid, 256, 0, stream>>>(
            dr->d_qf, dr->d_kf, dr->d_v, dr->d_prop_args,
            (size_t)l * layer_kv_elems, dr->d_attn, block_rows, win, dr->cfg.is_causal
        );
        const Q4DevProj *op = &L.o_proj; void *oo = dr->d_conv_out;
        q4_tp2_df_project_multi<0>(dr->d_attn, &op, &oo, 1u, total_rows, stream);
        q4_tp2_df_dyn_conv_rms_k<<<total_rows, 256, 0, stream>>>(
            dr->d_conv_out, dr->d_dyn, L.attn_base_k, dr->d_h, L.post_norm, dr->d_xn,
            D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, 0u
        );

        q4_project<0>(dr->d_xn, L.mlp_kp, dr->d_dyn, nullptr, total_rows, stream);
        q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
            dr->d_xn, dr->d_dyn, L.mlp_base_k, nullptr, dr->d_conv_out,
            total_rows, D, dr->cfg.conv_group_size, block_rows, 0u
        );
        const Q4DevProj *gup[2] = { &L.gate_proj, &L.up_proj };
        void *guo[2] = { dr->d_g, dr->d_u };
        q4_tp2_df_project_multi<0>(dr->d_conv_out, gup, guo, 2u, total_rows, stream);
        if (total_rows <= 64u && L.down_proj.kind == Q4_TP2_PROJ_AFFINE4) {
            dim3 dg(L.down_proj.N >> 4u, (total_rows + 15u) >> 4u);
            q4_tp2_a4_swiglu_down_m16_k<<<dg, 256, 0, stream>>>(
                dr->d_g, dr->d_u, static_cast<const uint32_t *>(L.down_proj.w),
                static_cast<const uint32_t *>(L.down_proj.suh), dr->d_conv_out, total_rows, I, D);
        } else if (total_rows <= 64u && (L.down_proj.kind == Q4_PROJ_INT8_W32_TILED || L.down_proj.kind == Q4_PROJ_INT4_W32_TILED)) {
            dim3 dg(L.down_proj.N >> 4u, (total_rows + 15u) >> 4u);
            if (L.down_proj.kind == Q4_PROJ_INT4_W32_TILED)
                q4_tiled_i8_swiglu_down_m16_kernel<0, 4, 0, 8><<<dg, 256, 0, stream>>>(
                    dr->d_g, dr->d_u, L.down_proj.w, (const uint16_t *)L.down_proj.suh,
                    dr->d_conv_out, total_rows, I, D);
            else
                q4_tiled_i8_swiglu_down_m16_kernel<0, 8, 0, 8><<<dg, 256, 0, stream>>>(
                    dr->d_g, dr->d_u, L.down_proj.w, (const uint16_t *)L.down_proj.suh,
                    dr->d_conv_out, total_rows, I, D);
        } else {
            size_t sn = (size_t)total_rows * I;
            q4_swiglu_bf16_kernel<<<(uint32_t)((sn + 255u) / 256u), 256, 0, stream>>>(dr->d_g, dr->d_u, dr->d_g, sn);
            const Q4DevProj *dp = &L.down_proj; void *do_ = dr->d_conv_out;
            q4_tp2_df_project_multi<0>(dr->d_g, &dp, &do_, 1u, total_rows, stream);
        }
        const uint32_t is_last_l = (l + 1u == dr->cfg.num_layers) ? 1u : 0u;
        q4_tp2_df_dyn_conv_rms_k<<<total_rows, 256, 0, stream>>>(
            dr->d_conv_out, dr->d_dyn, L.mlp_base_k, dr->d_h,
            is_last_l ? dr->final_norm : dr->layers[l + 1u].in_norm,
            dr->d_xn,
            D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, is_last_l
        );
    }

    const uint16_t *df_out = dr->d_xn;
    if (be->comm.enabled) {
        q4_tp2_bcast_bf16(&be->comm, df_out, nullptr, (size_t)draft_rows * D, stream);
    }
    q4_project<1>(df_out, dr->sel_proj, dr->d_sel, nullptr, draft_rows, stream);
    q4_tp2_df_lm_head_topk(be, dr, df_out, draft_rows, tk, stream);
    if (be->comm.enabled) {
        q4_tp2_merge_logits(&be->comm, nullptr, be->d_out_max, nullptr,
                            be->d_out_top_ids, be->d_out_top_vals, draft_rows, tk, stream);
    }
    q4_df_bigram_decode_kernel<<<num_slots, 256, 0, stream>>>(
        dr->d_pred_cb, dr->d_succ_cb, dr->d_prop_args,
        be->d_out_top_ids, be->d_out_top_vals, dr->d_sel,
        dr->d_draft_out, dr->d_conf_out, batch_w, tk, dr->cfg.vocab_size
    );
}

static void q4_tp2_prewarm_graphs(Q4Backend *be, Q4DrafterBe *dr) {
    if (be == nullptr || dr == nullptr || !be->has_real_weights || !be->has_lm_head
        || !be->comm.enabled || be->max_logit_rows < 64u) return;
    if (hipSetDevice((int)be->device_index) != hipSuccess) return;

    auto cap_target = [&](uint32_t ns, uint32_t M, uint32_t flags, uint32_t top_k) {
        Q4GraphKey key{};
        key.mode = SF_STEP_VERIFY_REPLAY;
        key.num_slots = ns;
        key.total_tokens = M;
        key.flags = flags;
        key.top_k = top_k;
        key.is_sparse = 0u;
        key.valid = 1u;
        int free_idx = -1;
        for (uint32_t g = 0u; g < Q4_GRAPH_CACHE_CAP; ++g) {
            if (be->graphs[g].key.valid && memcmp(&be->graphs[g].key, &key, sizeof(key)) == 0) return;
            if (free_idx < 0 && !be->graphs[g].key.valid) free_idx = (int)g;
        }
        if (free_idx < 0) return;
        Q4GraphEntry *ent = &be->graphs[free_idx];
        if (hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal) != hipSuccess) return;
        q4_launch_forward_chunk(be, nullptr, nullptr, nullptr, ns, M, 1, 0, 1, 0, top_k, nullptr, be->stream);
        if (hipStreamEndCapture(be->stream, &ent->graph) != hipSuccess) { ent->graph = nullptr; return; }
        if (hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0) != hipSuccess) {
            (void)hipGraphDestroy(ent->graph); ent->graph = nullptr; ent->exec = nullptr; return;
        }
        ent->key = key;
    };

    const uint32_t fl_s = SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK;
    const uint32_t fl_g = SF_STEP_FLAG_DETERMINISTIC;
    /* Pre-capture all canonical c=1,2,4,8 sampled verify shapes (94) + tail/greedy (14) = 108/128. */
    for (uint32_t m = 2u; m <= 8u; ++m) cap_target(1u, m, fl_s, 64u);
    for (uint32_t m = 4u; m <= 16u; ++m) cap_target(2u, m, fl_s, 64u);
    for (uint32_t m = 8u; m <= 32u; ++m) cap_target(4u, m, fl_s, 64u);
    for (uint32_t m = 16u; m <= 64u; ++m) cap_target(8u, m, fl_s, 64u);
    const uint32_t tails[10][2] = {
        {3u, 6u}, {3u, 12u}, {3u, 18u}, {3u, 24u},
        {5u, 10u}, {5u, 20u}, {6u, 12u}, {6u, 24u}, {7u, 14u}, {7u, 28u}
    };
    for (int i = 0; i < 10; ++i) cap_target(tails[i][0], tails[i][1], fl_s, 64u);
    cap_target(1u, 8u, fl_g, 0u);
    cap_target(2u, 16u, fl_g, 0u);
    cap_target(4u, 32u, fl_g, 0u);
    cap_target(8u, 64u, fl_g, 0u);

    auto cap_df = [&](uint32_t ns, uint32_t bw) {
        if (ns * (bw + 1u) > 128u || ns * bw > be->max_logit_rows) return;
        Q4DfGraphKey key{};
        key.num_slots = ns;
        key.batch_w = bw;
        key.valid = 1u;
        int free_idx = -1;
        for (uint32_t g = 0u; g < Q4_DF_GRAPH_CAP; ++g) {
            if (dr->graphs[g].key.valid && memcmp(&dr->graphs[g].key, &key, sizeof(key)) == 0) return;
            if (free_idx < 0 && !dr->graphs[g].key.valid) free_idx = (int)g;
        }
        if (free_idx < 0) return;
        Q4DfGraphEntry *ent = &dr->graphs[free_idx];
        if (hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal) != hipSuccess) return;
        q4_df_launch_propose_body(be, dr, ns, bw, be->stream);
        if (hipStreamEndCapture(be->stream, &ent->graph) != hipSuccess) { ent->graph = nullptr; return; }
        if (hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0) != hipSuccess) {
            (void)hipGraphDestroy(ent->graph); ent->graph = nullptr; ent->exec = nullptr; return;
        }
        ent->key = key;
    };
    const uint32_t df_shapes[14][2] = {
        {1u, 7u}, {2u, 7u}, {2u, 5u}, {2u, 3u},
        {4u, 7u}, {4u, 5u}, {4u, 3u}, {4u, 2u}, {4u, 1u},
        {8u, 7u}, {8u, 5u}, {8u, 3u}, {8u, 2u}, {8u, 1u}
    };
    for (int i = 0; i < 14; ++i) cap_df(df_shapes[i][0], df_shapes[i][1]);
}

static SfStatus q4_df_run_graphed(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t num_slots, uint32_t batch_w, char *err, size_t err_cap
) {
    Q4DfGraphKey key{};
    key.num_slots = num_slots;
    key.batch_w = batch_w;
    key.valid = 1u;

    int found = -1, free_idx = 0;
    for (uint32_t g = 0u; g < Q4_DF_GRAPH_CAP; ++g) {
        if (dr->graphs[g].key.valid && memcmp(&dr->graphs[g].key, &key, sizeof(key)) == 0) {
            found = (int)g;
            break;
        }
        if (!dr->graphs[g].key.valid) free_idx = (int)g;
    }
    if (found >= 0) {
        Q4_HIP_CK(hipGraphLaunch(dr->graphs[found].exec, be->stream), err, err_cap);
        return SF_OK;
    }
    Q4DfGraphEntry *ent = &dr->graphs[free_idx];
    if (ent->exec != nullptr) (void)hipGraphExecDestroy(ent->exec);
    if (ent->graph != nullptr) (void)hipGraphDestroy(ent->graph);
    memset(ent, 0, sizeof(*ent));
    Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
    q4_df_launch_propose_body(be, dr, num_slots, batch_w, be->stream);
    Q4_HIP_CK(hipStreamEndCapture(be->stream, &ent->graph), err, err_cap);
    Q4_HIP_CK(hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0), err, err_cap);
    ent->key = key;
    Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
    return SF_OK;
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
        if (out->out_widths != nullptr) {
            memset(out->out_widths, 0, (size_t)in->num_slots * sizeof(uint32_t));
        }
        return SF_OK;
    }
    const uint32_t block_rows = batch_w + 1u;
    const uint32_t total_rows = in->num_slots * block_rows;
    const uint32_t draft_rows = in->num_slots * batch_w;

    if (!dr->active) {
        if (be->comm.enabled && be->has_real_weights && draft_rows <= be->max_logit_rows && in->num_slots <= 8u) {
            SfStatus gs = q4_df_run_graphed(be, dr, in->num_slots, batch_w, err, err_cap);
            if (gs != SF_OK) return gs;
            Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
        }
        uint32_t off = 0u;
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t w = (in->target_widths[b] > max_w) ? max_w : in->target_widths[b];
            out->out_widths[b] = w;
            for (uint32_t d = 0u; d < w && off < out->out_tokens_cap; ++d) {
                if (out->out_confidences != nullptr) out->out_confidences[off] = 0.5f;
                out->out_draft_tokens[off++] = in->anchor_tokens[b];
            }
        }
        return SF_OK;
    }

    if (total_rows > dr->max_draft_rows || draft_rows > be->max_logit_rows || in->num_slots > 8u) {
        snprintf(err, err_cap, "draft batch rows %u > %u", total_rows, dr->max_draft_rows);
        return SF_ERR_INVALID_ARG;
    }

    Q4DfProposeArgs *pa = dr->h_prop_args;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        SfStatus s = q4_df_ensure_slot(dr, sid, err, err_cap);
        if (s != SF_OK) return s;
        pa->kv_lens[b] = dr->slots[sid].kv_len;
        pa->anchors[b] = in->anchor_tokens[b];
        pa->slot_pos0[b] = in->pos_offsets[b];
        pa->slot_temp[b] = (slot_sampling != nullptr) ? slot_sampling[b].temperature : 0.0f;
        pa->slot_seed[b] = (slot_sampling != nullptr) ? slot_sampling[b].seed : 0ULL;
        pa->k_cache[b] = dr->slots[sid].k_cache;
        pa->v_cache[b] = dr->slots[sid].v_cache;
        pa->tokens[(size_t)b * block_rows] = in->anchor_tokens[b];
        pa->pos[(size_t)b * block_rows] = in->pos_offsets[b];
        for (uint32_t d = 1u; d < block_rows; ++d) {
            pa->tokens[(size_t)b * block_rows + d] = dr->cfg.mask_token_id;
            pa->pos[(size_t)b * block_rows + d] = in->pos_offsets[b] + d;
        }
    }
    Q4_HIP_CK(hipMemcpyAsync(dr->d_prop_args, pa, sizeof(Q4DfProposeArgs), hipMemcpyHostToDevice, be->stream), err, err_cap);

    SfStatus gs = q4_df_run_graphed(be, dr, in->num_slots, batch_w, err, err_cap);
    if (gs != SF_OK) return gs;

    Q4_HIP_CK(hipMemcpyAsync(dr->h_draft_out, dr->d_draft_out, (size_t)draft_rows * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
    Q4_HIP_CK(hipMemcpyAsync(dr->h_conf_out, dr->d_conf_out, (size_t)draft_rows * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
    Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);

    uint32_t out_off = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t w = (in->target_widths[b] > max_w) ? max_w : in->target_widths[b];
        out->out_widths[b] = w;
        if (out_off + w > out->out_tokens_cap) return SF_ERR_BUFFER_TOO_SMALL;
        const size_t base = (size_t)b * batch_w;
        for (uint32_t d = 0u; d < w; ++d) {
            out->out_draft_tokens[out_off + d] = dr->h_draft_out[base + d];
            if (out->out_confidences != nullptr) out->out_confidences[out_off + d] = dr->h_conf_out[base + d];
        }
        out_off += w;
    }
    return SF_OK;
}

extern "C" SfStatus q4_backend_draft_propose(
    Q4Backend *be, Q4DrafterBe *dr,
    const SfDraftProposeInput *in, SfDraftProposeOutput *out, char *err, size_t err_cap
) {
    return q4_backend_draft_propose_sampled(be, dr, in, nullptr, out, err, err_cap);
}

#endif /* Q4_TP2_DFLASH_RUN_HPP */
