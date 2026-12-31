/*
 * q4_hip_cleanup.hpp — Full GPU weight and scratch cleanup for Q4Backend.
 */
#ifndef Q4_HIP_CLEANUP_HPP
#define Q4_HIP_CLEANUP_HPP

#include "q4_hip_loader.hpp"

static inline SfStatus q4_ensure_slot_buffers(Q4Backend *be, Q4HipSlot *s, char *err, size_t err_cap) {
    if (!be->has_real_weights || s->gdn_ssm != nullptr) return SF_OK;
    const size_t n_gdn = (size_t)be->local_gdn_layers;
    const size_t n_qsa = (size_t)be->local_qsa_layers;
    const size_t ssm_b = n_gdn * be->gdn_v_heads * 128u * 128u * sizeof(float);
    const size_t conv_b = n_gdn * 3u * be->gdn_conv_ch * sizeof(uint16_t);
    const size_t kv_b = n_qsa * be->qsa_kv_heads * be->max_seq_len * 256u * sizeof(uint16_t);
    const size_t idx_r = n_qsa * Q4_IDX_RAW_RING * 128u * sizeof(uint16_t);
    const size_t idx_p = n_qsa * ((be->max_seq_len + 3u) / 4u) * 128u * sizeof(uint16_t);
    const size_t ple_b = (size_t)9u * 8192u * sizeof(uint16_t);
    const size_t tap_b = (size_t)Q4_TAP_RING_ROWS * Q4_DFLASH_TAPS * be->cfg.hidden_size * sizeof(uint16_t);

    const size_t qkv_rep_b = n_gdn * Q4_MAX_VERIFY_ROWS * (be->gdn_kw + be->gdn_vw + 2u * be->gdn_v_heads) * sizeof(float);
    const bool has_ple = (be->ple.enabled || be->topo.pp_rank == 0u);
    const size_t ple_rep_b = (size_t)(Q4_MAX_VERIFY_ROWS + 9u) * 8192u * 2u;
    auto al256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    size_t off = 0u;
    auto res = [&](size_t nb) { size_t o = off; off += al256(nb); return o; };
    const size_t o_ssm = res(ssm_b), o_conv = res(conv_b), o_csnap = res(conv_b);
    const size_t o_qrep = res(qkv_rep_b), o_qrepa = res(qkv_rep_b), o_crep = res(conv_b * Q4_MAX_VERIFY_ROWS);
    const size_t o_qk = res(kv_b), o_qv = res(kv_b), o_ir = res(idx_r), o_ip = res(idx_p);
    const size_t o_pt = has_ple ? res(ple_b) : 0u;
    const size_t o_ps = has_ple ? res(ple_b) : 0u;
    const size_t o_pr = has_ple ? res(ple_rep_b) : 0u;
    const size_t o_tap = be->has_lm_head ? res(tap_b) : 0u;
    Q4_HIP_CK(hipMalloc((void **)&s->slot_slab, off), err, err_cap);
    uint8_t *b = s->slot_slab;
    s->gdn_ssm = (float *)(b + o_ssm); s->gdn_conv = (uint16_t *)(b + o_conv);
    s->gdn_conv_snap = (uint16_t *)(b + o_csnap); s->gdn_qkv_replay = (float *)(b + o_qrep);
    s->gdn_qkv_replay_alt = (float *)(b + o_qrepa); s->gdn_conv_replay = (uint16_t *)(b + o_crep);
    s->qsa_k = (uint16_t *)(b + o_qk); s->qsa_v = (uint16_t *)(b + o_qv);
    s->qsa_idx_raw = (uint16_t *)(b + o_ir); s->qsa_idx_pooled = (uint16_t *)(b + o_ip);
    if (has_ple) {
        s->ple_tail = (uint16_t *)(b + o_pt); s->ple_tail_snap = (uint16_t *)(b + o_ps);
        s->ple_tail_replay = (uint16_t *)(b + o_pr);
    }
    if (be->has_lm_head) s->tap_ring = (uint16_t *)(b + o_tap);
    return SF_OK;
}

static inline void q4_zero_slot_state(Q4Backend *be, Q4HipSlot *s) {
    s->seq_len = 0u;
    s->has_snap = 0u;
    s->snap_len = 0u;
    s->pooled_blocks = 0u;
    s->replay_count = 0u;
    s->pending_gdn_acc = 0u;
    s->gdn_rep_cur = 0u;
    s->pending_gdn_buf = 0u;
    s->tap_written = 0u;
    for (uint32_t i = 0u; i < Q4_NGRAM_CTX; ++i) s->ngram_hist[i] = be->cfg.ple.eos_token_id;
    if (s->gdn_ssm == nullptr) return;
    const size_t ssm_b = (size_t)be->local_gdn_layers * be->gdn_v_heads * 128u * 128u * sizeof(float);
    const size_t conv_b = (size_t)be->local_gdn_layers * 3u * be->gdn_conv_ch * sizeof(uint16_t);
    (void)hipMemsetAsync(s->gdn_ssm, 0, ssm_b, be->stream);
    (void)hipMemsetAsync(s->gdn_conv, 0, conv_b, be->stream);
    if (s->ple_tail != nullptr) (void)hipMemsetAsync(s->ple_tail, 0, (size_t)9u * 8192u * 2u, be->stream);
}

static inline void q4_free_hc(Q4DevHc *hc) {
    if (hc->hc_norm != nullptr) (void)hipFree(hc->hc_norm);
    q4_free_proj(&hc->down);
    q4_free_proj(&hc->inject);
    q4_free_proj(&hc->up);
    q4_w10_free_hc(&hc->w10);
    memset(hc, 0, sizeof(*hc));
}

static inline void q4_hip_free_slots_and_weights(Q4Backend *be) {
    auto df = [](void *p) { if (p != nullptr) (void)hipFree(p); };
    for (uint32_t s = 0u; s < Q4_MAX_SLOTS; ++s) {
        Q4HipSlot *sl = &be->slots[s];
        if (sl->slot_slab != nullptr) {
            df(sl->slot_slab);
            sl->slot_slab = nullptr;
        } else {
            df(sl->gdn_ssm);         df(sl->gdn_conv);        df(sl->gdn_conv_snap);
            df(sl->gdn_qkv_replay);  df(sl->gdn_qkv_replay_alt); df(sl->gdn_conv_replay); df(sl->qsa_k);
            df(sl->qsa_v);           df(sl->qsa_idx_raw);     df(sl->qsa_idx_pooled);
            df(sl->ple_tail);        df(sl->ple_tail_snap);   df(sl->ple_tail_replay);
            df(sl->tap_ring);
        }
    }

    df(be->embed_w);      be->embed_w = nullptr;
    df(be->embed_scales); be->embed_scales = nullptr;

    q4_free_proj(&be->ple.kv_proj);
    df(be->ple.key_norm);   be->ple.key_norm = nullptr;
    df(be->ple.query_norm); be->ple.query_norm = nullptr;
    df(be->ple.conv_norm);  be->ple.conv_norm = nullptr;
    df(be->ple.conv_w);     be->ple.conv_w = nullptr;

    for (uint32_t i = 0u; i < Q4_MAX_LAYERS; ++i) {
        Q4DevLayer *L = &be->layers[i];
        q4_free_hc(&L->ahc);
        q4_free_hc(&L->mhc);
        q4_free_proj(&L->gdn.in_qkv);
        q4_free_proj(&L->gdn.in_z);
        q4_free_proj(&L->gdn.in_a);
        q4_free_proj(&L->gdn.in_b);
        q4_free_proj(&L->gdn.out_proj);
        df(L->gdn.conv_w);  L->gdn.conv_w = nullptr;
        df(L->gdn.a_log);   L->gdn.a_log = nullptr;
        df(L->gdn.dt_bias); L->gdn.dt_bias = nullptr;
        df(L->gdn.norm_w);  L->gdn.norm_w = nullptr;

        q4_free_proj(&L->qsa.q_proj);
        q4_free_proj(&L->qsa.k_proj);
        q4_free_proj(&L->qsa.v_proj);
        q4_free_proj(&L->qsa.o_proj);
        q4_free_proj(&L->qsa.idx_qkv);
        df(L->qsa.q_norm);  L->qsa.q_norm = nullptr;
        df(L->qsa.k_norm);  L->qsa.k_norm = nullptr;
        df(L->qsa.iq_norm); L->qsa.iq_norm = nullptr;
        df(L->qsa.ik_norm); L->qsa.ik_norm = nullptr;

        q4_free_proj(&L->moe.router);
        q4_free_proj(&L->moe.sh_gate);
        q4_free_proj(&L->moe.router257);
        q4_free_proj(&L->moe.sh_gate_proj);
        q4_free_proj(&L->moe.sh_up_proj);
        q4_free_proj(&L->moe.sh_down_proj);
        q4_free_proj(&L->moe.sh_gate_w128);
        q4_free_proj(&L->moe.sh_up_w128);
        q4_free_proj(&L->moe.sh_down_w128);
        q4_w10_free_moe_table(&L->moe.w10);
        if (L->moe.exp_slab != nullptr) {
            df(L->moe.exp_slab); L->moe.exp_slab = nullptr;
            L->moe.exp_gate_trellis = L->moe.exp_gate_suh = L->moe.exp_gate_svh = nullptr;
            L->moe.exp_up_trellis   = L->moe.exp_up_suh   = L->moe.exp_up_svh   = nullptr;
            L->moe.exp_dn_trellis   = L->moe.exp_dn_suh   = L->moe.exp_dn_svh   = nullptr;
        } else {
            df(L->moe.exp_gate_trellis); L->moe.exp_gate_trellis = nullptr;
            df(L->moe.exp_gate_suh);     L->moe.exp_gate_suh = nullptr;
            df(L->moe.exp_gate_svh);     L->moe.exp_gate_svh = nullptr;
            df(L->moe.exp_up_trellis);   L->moe.exp_up_trellis = nullptr;
            df(L->moe.exp_up_suh);       L->moe.exp_up_suh = nullptr;
            df(L->moe.exp_up_svh);       L->moe.exp_up_svh = nullptr;
            df(L->moe.exp_dn_trellis);   L->moe.exp_dn_trellis = nullptr;
            df(L->moe.exp_dn_suh);       L->moe.exp_dn_suh = nullptr;
            df(L->moe.exp_dn_svh);       L->moe.exp_dn_svh = nullptr;
        }
    }
    q4_free_hc(&be->final_hc);
    q4_w10_head_screen_free(&be->head_screen);
    q4_free_proj(&be->lm_head);

    q4_w10_free_scratch(&be->w10);
    q4_gdn_wy_free(&be->gdn_wy);
    if (be->d_scratch_slab != nullptr) {
        df(be->d_scratch_slab);
        be->d_scratch_slab = nullptr;
    } else {
        df(be->d_token_ids);     df(be->d_pos);          df(be->d_slot_rings);
        df(be->d_slot_meta);     df(be->d_commit_meta);
        df(be->d_h);             df(be->d_h_alt);        df(be->d_x_norm);
        df(be->d_part_sq);       df(be->d_hc_rinv);
        df(be->d_hc_down);
        df(be->d_hc_inj_f32);    df(be->d_hc_act);       df(be->d_hc_inj);
        df(be->d_hc_done);       df(be->d_hc_up);        df(be->d_mixed);
        df(be->d_branch_bf16);   df(be->d_branch_f32);   df(be->d_xh);
        df(be->d_ple_emb_buf[0]); df(be->d_ple_emb_buf[1]);
        df(be->d_ple_kv);        df(be->d_ple_gated);
        df(be->d_ple_normed);    df(be->d_ple_conv_in);
        df(be->d_qkv);           df(be->d_z);            df(be->d_a);
        df(be->d_b);             df(be->d_q_f32);        df(be->d_k_f32);
        df(be->d_v_f32);         df(be->d_gate_f32);     df(be->d_beta_f32);
        df(be->d_gdn_y);         df(be->d_attn_out);     df(be->d_idx_qkv);
        df(be->d_idx_q_f32);     df(be->d_idx_scores);   df(be->d_sel_blocks);
        df(be->d_sel_counts);    df(be->d_qsa_part_o);   df(be->d_qsa_part_ml);
        df(be->d_router_logits); df(be->d_top_ids);      df(be->d_top_w);
        df(be->d_moe_mid_xh);    df(be->d_sh_g);         df(be->d_sh_u);
        df(be->d_sh_gate);       df(be->d_sh_out);       df(be->d_moe_down_tmp);
        df(be->moe_pb.sort_slots); df(be->moe_pb.tile_le);
        df(be->moe_pb.tile_start); df(be->moe_pb.tile_len);
        df(be->moe_pb.num_tiles);
        df(be->d_logit_in);      df(be->d_logits);       df(be->d_part_max);
        df(be->d_part_idx);      df(be->d_part_sum);     df(be->d_part_top_ids);
        df(be->d_part_top_vals); df(be->d_out_tokens);   df(be->d_out_max);
        df(be->d_out_lse);       df(be->d_out_top_ids);  df(be->d_out_top_vals);
    }
}

static inline float *q4_slot_qkv_rep_ptr(const Q4HipSlot *sl, uint8_t buf) {
    return (buf != 0u) ? sl->gdn_qkv_replay_alt : sl->gdn_qkv_replay;
}

static inline void q4_pack_slot_exec_meta(
    Q4Backend *be, const uint32_t *c_sids, const uint32_t *c_rc,
    uint32_t c_nslots, int consume_pending_gdn, Q4SlotExecMeta *sm
) {
    sm->num_slots = c_nslots;
    uint32_t r_off = 0u;
    for (uint32_t b = 0u; b < c_nslots; ++b) {
        Q4HipSlot *sl = &be->slots[c_sids[b]];
        sm->row_off[b] = r_off; sm->row_cnt[b] = c_rc[b];
        sm->gdn_ssm[b] = sl->gdn_ssm; sm->gdn_conv[b] = sl->gdn_conv;
        sm->gdn_conv_rep[b] = sl->gdn_conv_replay;
        sm->gdn_qkv_rep[b] = q4_slot_qkv_rep_ptr(sl, sl->gdn_rep_cur);
        if (consume_pending_gdn && sl->pending_gdn_acc > 0u) {
            sm->prev_gdn_qkv_rep[b] = q4_slot_qkv_rep_ptr(sl, sl->pending_gdn_buf);
            sm->prev_gdn_acc[b] = sl->pending_gdn_acc;
            sl->pending_gdn_acc = 0u;
        } else {
            sm->prev_gdn_qkv_rep[b] = nullptr;
            sm->prev_gdn_acc[b] = 0u;
        }
        sm->qsa_k[b] = sl->qsa_k; sm->qsa_v[b] = sl->qsa_v;
        sm->qsa_idx_raw[b] = sl->qsa_idx_raw; sm->qsa_idx_pool[b] = sl->qsa_idx_pooled;
        sm->ple_tail[b] = sl->ple_tail; sm->ple_tail_rep[b] = sl->ple_tail_replay;
        for (uint32_t r = 0u; r < c_rc[b]; ++r) {
            sm->slot_of_row[r_off + r] = (uint8_t)b;
            sm->local_r_of_row[r_off + r] = (uint8_t)r;
        }
        r_off += c_rc[b];
    }
}

static inline void q4_flush_pending_gdn_commits(Q4Backend *be, const uint32_t *slot_ids, uint32_t num_slots) {
    if (!be->has_real_weights || be->h_step_pinned == nullptr || num_slots == 0u) return;
    Q4SlotCommitMeta *cm = &be->h_step_pinned->commit_meta;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < num_slots && n < 8u; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) continue;
        Q4HipSlot *s = &be->slots[sid];
        if (s->pending_gdn_acc == 0u || s->gdn_ssm == nullptr) continue;
        cm->acc[n] = s->pending_gdn_acc;
        cm->gdn_ssm[n] = s->gdn_ssm;
        cm->gdn_qkv_rep[n] = q4_slot_qkv_rep_ptr(s, s->pending_gdn_buf);
        s->pending_gdn_acc = 0u;
        ++n;
    }
    if (n == 0u) return;
    cm->num_slots = n;
    (void)hipMemcpyAsync(be->d_commit_meta, cm, sizeof(Q4SlotCommitMeta), hipMemcpyHostToDevice, be->stream);
    q4_gdn_commit_batch_kernel<<<dim3(16u, be->gdn_v_heads, be->local_gdn_layers * n), 128, 0, be->stream>>>(
        be->d_commit_meta, be->gdn_k_heads, be->gdn_v_heads, Q4_MAX_VERIFY_ROWS, be->local_gdn_layers);
}

#endif /* Q4_HIP_CLEANUP_HPP */
