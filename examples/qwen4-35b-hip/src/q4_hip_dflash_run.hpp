/*
 * q4_hip_dflash_run.hpp — Runtime lifecycle, tap-absorption, and HIP-Graphed batched C=1..8
 * proposal execution for the standalone DFlash2 external drafter.
 */
#ifndef Q4_HIP_DFLASH_RUN_HPP
#define Q4_HIP_DFLASH_RUN_HPP

#include "q4_hip_dflash_absorb.hpp"

/* Direct host BF16 [N, K] -> coalesced WMMA-tiled affine-4bit (g32, scale+bias) uploader. */
static SfStatus q4_df_upload_affine4(
    const Q4StIndex *st, const char *name, Q4DevProj *out_p,
    size_t *total_bytes, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv) || tv.ndim != 2u || tv.dtype != Q4_DTYPE_BF16) {
        snprintf(err, err_cap, "DFlash2 missing/invalid BF16 tensor: %s", name);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t N = (uint32_t)tv.shape[0];
    const uint32_t K = (uint32_t)tv.shape[1];
    if ((N & 15u) != 0u || (K & 31u) != 0u) return q4_df_upload_int8(st, name, out_p, total_bytes, err, err_cap);
    const uint32_t nt_cnt = N >> 4u, ng = K >> 5u;
    std::vector<uint32_t> w_buf((size_t)nt_cnt * ng * 64u);
    std::vector<uint32_t> sc_buf((size_t)nt_cnt * ng * 16u);
    const uint16_t *src = reinterpret_cast<const uint16_t *>(tv.data);
    for (uint32_t nt = 0u; nt < nt_cnt; ++nt) {
        for (uint32_t lane16 = 0u; lane16 < 16u; ++lane16) {
            const uint16_t *sr = src + (size_t)(nt * 16u + lane16) * K;
            for (uint32_t kg = 0u; kg < ng; ++kg) {
                float vals[32], vmin = 1e30f, vmax = -1e30f;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    uint32_t bits = (uint32_t)sr[(size_t)kg * 32u + j] << 16u;
                    float fv = 0.0f; memcpy(&fv, &bits, 4u);
                    vals[j] = fv;
                    if (fv < vmin) vmin = fv;
                    if (fv > vmax) vmax = fv;
                }
                const __half h_bi = __float2half(vmin);
                const float bi_f = __half2float(h_bi);
                const __half h_sc = __float2half((vmax > bi_f) ? ((vmax - bi_f) / 15.0f) : 0.0f);
                const float sc_f = __half2float(h_sc);
                const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                uint16_t sc_b = 0u, bi_b = 0u;
                memcpy(&sc_b, &h_sc, 2u); memcpy(&bi_b, &h_bi, 2u);
                const size_t tg = (size_t)nt * ng + kg;
                sc_buf[tg * 16u + lane16] = (uint32_t)sc_b | ((uint32_t)bi_b << 16u);
                uint8_t q[32];
                for (uint32_t j = 0u; j < 32u; ++j) {
                    int qi = (int)lrintf((vals[j] - bi_f) * inv);
                    q[j] = (uint8_t)((qi < 0) ? 0 : ((qi > 15) ? 15 : qi));
                }
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
                        const uint8_t *qp = q + sub * 16u + khalf * 8u;
                        uint32_t p = 0u;
                        for (uint32_t b = 0u; b < 4u; ++b)
                            p |= ((uint32_t)qp[b] | ((uint32_t)qp[b + 4u] << 4u)) << (b * 8u);
                        w_buf[(tg * 2u + sub) * 32u + khalf * 16u + lane16] = p;
                    }
                }
            }
        }
    }
    out_p->kind = Q4_PROJ_AFFINE4_W32_TILED; out_p->K = K; out_p->N = N;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, w_buf.size() * 4u), err, err_cap);
    Q4_HIP_CK(hipMemcpy(dw, w_buf.data(), w_buf.size() * 4u, hipMemcpyHostToDevice), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sc_buf.size() * 4u), err, err_cap);
    Q4_HIP_CK(hipMemcpy(ds, sc_buf.data(), sc_buf.size() * 4u, hipMemcpyHostToDevice), err, err_cap);
    out_p->w = dw; out_p->suh = ds;
    *total_bytes += w_buf.size() * 4u + sc_buf.size() * 4u;
    return SF_OK;
}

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

    /* Configure DFlash2 tap capture layers on the target model (layers 20, 24, 28, 32, 36). */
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
    out_desc->est_draft_us = 850u;
    /* Per-slot tap_ring + batched draft_absorb: supports concurrent batched prefill! */
    out_desc->drafter_flags = SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
                            | SF_DRAFTER_FLAG_EMITS_CONFIDENCES;

    /* Drafter-only fast lm_head plane for INT8 fallback (EXL3 uses unified be->head_screen!). */
    if (be->has_real_weights && be->has_lm_head && be->lm_head.kind == Q4_PROJ_INT8_W32_TILED) {
        if ((s = hip_ck(hipSetDevice((int)be->device_index))) != SF_OK) goto fail;
        s = q4_clone_tiled_i8_to_i4(&be->lm_head, &dr->lm_head_i4, &dr->vram_bytes, be->stream, err, err_cap);
        if (s != SF_OK) goto fail;
        be->lm_head_i4_ref = &dr->lm_head_i4;
    }

    /* Keep drafter active only on terminal PP stage with tp_rank == 0 and real weights. */
    if (!be->has_real_weights || be->topo.tp_rank != 0u || !be->has_lm_head || !found) {
        dr->active = 0u;
        *out_dr = dr;
        return SF_OK;
    }

    if ((s = hip_ck(hipSetDevice((int)be->device_index))) != SF_OK) goto fail;
    s = q4_st_open(params->drafter_dir, &st, err, err_cap);
    if (s != SF_OK || st == nullptr || st->num_shards == 0u) {
        if (s == SF_OK) { snprintf(err, err_cap, "no safetensors in drafter_dir"); s = SF_ERR_WEIGHTS; }
        goto fail;
    }

    if ((s = q4_df_upload_affine4(st, "fc.weight", &dr->fc, vb, err, err_cap)) != SF_OK) goto fail;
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
            return q4_df_upload_affine4(st, key, p, vb, err, err_cap);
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

    /* Pack remaining INT8 DFlash2 projections to INT8_W32_TILED (layer q/k/v/o/g/u/d are already AFFINE4_W32_TILED). */
    {
        auto cvt8 = [&](Q4DevProj *p) -> SfStatus {
            return q4_convert_proj_to_tiled_i8(p, &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap);
        };
        if ((s = cvt8(&dr->sel_proj)) != SF_OK) goto fail;
        for (uint32_t i = 0u; i < dr->cfg.num_layers; ++i) {
            Q4DfDevLayer *L = &dr->layers[i];
            if ((s = cvt8(&L->attn_kp)) != SF_OK || (s = cvt8(&L->mlp_kp)) != SF_OK) goto fail;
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
    *out_dr = dr;
    return SF_OK;

fail:
    if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
    if (st != nullptr) q4_st_close(st);
    q4_backend_draft_destroy(be, dr);
    return s;
}

static void q4_df_launch_propose_body(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t num_slots, uint32_t batch_w, uint8_t narrow, hipStream_t stream
) {
    const uint32_t block_rows = batch_w + 1u;
    const uint32_t total_rows = num_slots * block_rows;
    const uint32_t draft_rows = num_slots * batch_w;
    const uint32_t D = dr->cfg.hidden_size;
    const uint32_t I = dr->cfg.intermediate_size;
    const uint32_t win = dr->cfg.sliding_window;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    const uint32_t tk = dr->cfg.selector_top_k;

    const Q4DevProj *df_lmp = (dr->lm_head_i4.kind != Q4_PROJ_NONE) ? &dr->lm_head_i4 : &be->lm_head;

    if (!dr->active) {
        q4_tp2_bcast_bf16(&be->comm, nullptr, be->d_logit_in, (size_t)draft_rows * D, stream);
        if (!q4_w10_head_screen_draft_topk(&be->head_screen, be->d_logit_in, be->d_logits, be->d_out_max,
                                           be->d_out_top_ids, be->d_out_top_vals, draft_rows, tk, be->vocab_start, (int)narrow, stream)) {
            void *lmo = be->d_logits;
            if (!q4_w10_try_dense_exl3<1>(be->d_logit_in, &df_lmp, &lmo, 1u, draft_rows, &be->w10, stream))
                q4_project_exl3_multi<1>(be->d_logit_in, &df_lmp, &lmo, 1u, be->d_xh, draft_rows, stream);
            q4_logits_stage1_kernel<<<dim3(Q4_LOGIT_SPLITS, draft_rows), 256, 0, stream>>>(
                be->d_logits, be->d_part_max, be->d_part_idx, nullptr,
                be->d_part_top_ids, be->d_part_top_vals, be->vocab_local, be->vocab_start, tk);
            q4_logits_stage2_kernel<<<draft_rows, 256, 0, stream>>>(
                be->d_part_max, be->d_part_idx, nullptr,
                be->d_part_top_ids, be->d_part_top_vals, nullptr, be->d_out_max, nullptr,
                be->d_out_top_ids, be->d_out_top_vals, tk);
        }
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
    q4_df_rmsnorm_kernel<<<total_rows, 256, 0, stream>>>(dr->d_h, dr->layers[0].in_norm, dr->d_xn, total_rows, D, dr->cfg.rms_norm_eps);
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ++l) {
        const Q4DfDevLayer &L = dr->layers[l];
        q4_project<0>(dr->d_xn, L.attn_kp, dr->d_dyn, be->d_xh, total_rows, stream);
        q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
            dr->d_xn, dr->d_dyn, L.attn_base_k, nullptr, dr->d_conv_out,
            total_rows, D, dr->cfg.conv_group_size, block_rows, 0u
        );
        const Q4DevProj *qkvp[3] = { &L.q_proj, &L.k_proj, &L.v_proj };
        void *qkvo[3] = { dr->d_q, dr->d_k, dr->d_v };
        q4_project_exl3_multi<0>(dr->d_conv_out, qkvp, qkvo, 3u, be->d_xh, total_rows, stream);

        q4_df_qk_rope_joint_kernel<<<(total_rows * 18u + 7u) / 8u, 256, 0, stream>>>(
            dr->d_q, dr->d_k, L.q_norm, L.k_norm, dr->d_prop_args->pos,
            dr->d_qf, dr->d_kf, total_rows, neg_log2_theta, dr->cfg.rms_norm_eps
        );
        dim3 agrid(16u, block_rows, num_slots);
        q4_df_attn_kernel<<<agrid, 256, 0, stream>>>(
            dr->d_qf, dr->d_kf, dr->d_v, dr->d_prop_args,
            (size_t)l * layer_kv_elems, dr->d_attn, block_rows, win, dr->cfg.is_causal
        );
        q4_project<0>(dr->d_attn, L.o_proj, dr->d_conv_out, be->d_xh, total_rows, stream);
        if (D == 2048u) {
            q4_df_dyn_conv_rms_kernel<<<total_rows, 256, 0, stream>>>(
                dr->d_conv_out, dr->d_dyn, L.attn_base_k, dr->d_h, L.post_norm, dr->d_xn,
                D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, 0u);
        } else {
            q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
                dr->d_conv_out, dr->d_dyn, L.attn_base_k, dr->d_h, dr->d_h,
                total_rows, D, dr->cfg.conv_group_size, block_rows, 1u);
            q4_df_rmsnorm_kernel<<<total_rows, 256, 0, stream>>>(dr->d_h, L.post_norm, dr->d_xn, total_rows, D, dr->cfg.rms_norm_eps);
        }

        q4_project<0>(dr->d_xn, L.mlp_kp, dr->d_dyn, be->d_xh, total_rows, stream);
        q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
            dr->d_xn, dr->d_dyn, L.mlp_base_k, nullptr, dr->d_conv_out,
            total_rows, D, dr->cfg.conv_group_size, block_rows, 0u
        );
        const Q4DevProj *gup[2] = { &L.gate_proj, &L.up_proj };
        void *guo[2] = { dr->d_g, dr->d_u };
        q4_project_exl3_multi<0>(dr->d_conv_out, gup, guo, 2u, be->d_xh, total_rows, stream);
        if (total_rows <= 16u && (L.down_proj.kind == Q4_PROJ_INT8_W32_TILED
            || L.down_proj.kind == Q4_PROJ_INT4_W32_TILED || L.down_proj.kind == Q4_PROJ_AFFINE4_W32_TILED)) {
            dim3 dg(L.down_proj.N >> 4u, (total_rows + 15u) >> 4u);
            if (L.down_proj.kind == Q4_PROJ_AFFINE4_W32_TILED)
                q4_tiled_i8_swiglu_down_m16_kernel<0, 40, 0, 8><<<dg, 256, 0, stream>>>(
                    dr->d_g, dr->d_u, L.down_proj.w, (const uint16_t *)L.down_proj.suh,
                    dr->d_conv_out, total_rows, I, D);
            else if (L.down_proj.kind == Q4_PROJ_INT4_W32_TILED)
                q4_tiled_i8_swiglu_down_m16_kernel<0, 4, 0, 8><<<dg, 256, 0, stream>>>(
                    dr->d_g, dr->d_u, L.down_proj.w, (const uint16_t *)L.down_proj.suh,
                    dr->d_conv_out, total_rows, I, D);
            else
                q4_tiled_i8_swiglu_down_m16_kernel<0, 8, 0, 8><<<dg, 256, 0, stream>>>(
                    dr->d_g, dr->d_u, L.down_proj.w, (const uint16_t *)L.down_proj.suh,
                    dr->d_conv_out, total_rows, I, D);
        } else {
            size_t sn = (size_t)total_rows * I;
            if ((sn & 7u) == 0u) {
                size_t n8 = sn >> 3u;
                q4_swiglu_bf16_vec_kernel<<<(uint32_t)((n8 + 255u) / 256u), 256, 0, stream>>>(dr->d_g, dr->d_u, dr->d_g, n8);
            } else {
                q4_swiglu_bf16_kernel<<<(uint32_t)((sn + 255u) / 256u), 256, 0, stream>>>(dr->d_g, dr->d_u, dr->d_g, sn);
            }
            q4_project<0>(dr->d_g, L.down_proj, dr->d_conv_out, be->d_xh, total_rows, stream);
        }
        const bool is_last = (l + 1u == dr->cfg.num_layers);
        if (D == 2048u) {
            q4_df_dyn_conv_rms_kernel<<<total_rows, 256, 0, stream>>>(
                dr->d_conv_out, dr->d_dyn, L.mlp_base_k, dr->d_h,
                is_last ? dr->final_norm : dr->layers[l + 1u].in_norm,
                dr->d_xn,
                D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, is_last ? 1u : 0u);
        } else {
            q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
                dr->d_conv_out, dr->d_dyn, L.mlp_base_k, dr->d_h, dr->d_h,
                total_rows, D, dr->cfg.conv_group_size, block_rows, 1u);
            if (!is_last) {
                q4_df_rmsnorm_kernel<<<total_rows, 256, 0, stream>>>(dr->d_h, dr->layers[l + 1u].in_norm, dr->d_xn, total_rows, D, dr->cfg.rms_norm_eps);
            }
        }
    }

    if (D != 2048u) {
        q4_df_final_rmsnorm_gather_kernel<<<draft_rows, 256, 0, stream>>>(
            dr->d_h, dr->final_norm, dr->d_conv_out, batch_w, D, dr->cfg.rms_norm_eps
        );
    }
    const uint16_t *df_out = (D == 2048u) ? dr->d_xn : dr->d_conv_out;
    if (be->comm.enabled) {
        q4_tp2_bcast_bf16(&be->comm, df_out, nullptr, (size_t)draft_rows * D, stream);
    }
    q4_project<1>(df_out, dr->sel_proj, dr->d_sel, nullptr, draft_rows, stream);
    if (!q4_w10_head_screen_draft_topk(&be->head_screen, df_out, be->d_logits, be->d_out_max,
                                       be->d_out_top_ids, be->d_out_top_vals, draft_rows, tk, be->vocab_start, (int)narrow, stream)) {
        void *lmo = be->d_logits;
        if (!q4_w10_try_dense_exl3<1>(df_out, &df_lmp, &lmo, 1u, draft_rows, &be->w10, stream))
            q4_project_exl3_multi<1>(df_out, &df_lmp, &lmo, 1u, be->d_xh, draft_rows, stream);
        q4_logits_stage1_kernel<<<dim3(Q4_LOGIT_SPLITS, draft_rows), 256, 0, stream>>>(
            be->d_logits, be->d_part_max, be->d_part_idx, nullptr,
            be->d_part_top_ids, be->d_part_top_vals, be->vocab_local, be->vocab_start, tk);
        q4_logits_stage2_kernel<<<draft_rows, 256, 0, stream>>>(
            be->d_part_max, be->d_part_idx, nullptr,
            be->d_part_top_ids, be->d_part_top_vals, nullptr, be->d_out_max, nullptr,
            be->d_out_top_ids, be->d_out_top_vals, tk);
    }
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

static SfStatus q4_df_run_graphed(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t num_slots, uint32_t batch_w, uint8_t narrow, char *err, size_t err_cap
) {
    Q4DfGraphKey key{};
    key.num_slots = num_slots;
    key.batch_w = batch_w;
    key.narrow = narrow;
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
    q4_df_launch_propose_body(be, dr, num_slots, batch_w, narrow, be->stream);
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
            SfStatus gs = q4_df_run_graphed(be, dr, in->num_slots, batch_w, 0u, err, err_cap);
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
    uint8_t narrow = (be->vocab_local == 248320u && !be->comm.enabled) ? 1u : 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        SfStatus s = q4_df_ensure_slot(dr, sid, err, err_cap);
        if (s != SF_OK) return s;
        q4_df_sl_observe(&dr->slots[sid], in->anchor_tokens[b]);
        if (dr->slots[sid].sl_widened) narrow = 0u;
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

    SfStatus gs = q4_df_run_graphed(be, dr, in->num_slots, batch_w, narrow, err, err_cap);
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

#endif /* Q4_HIP_DFLASH_RUN_HPP */
