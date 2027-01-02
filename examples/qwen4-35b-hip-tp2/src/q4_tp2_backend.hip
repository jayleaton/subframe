/*
 * q4_tp2_backend.hip — TP=2 HIP Model Core Backend wrapper overriding q4_hip_forward.hpp
 * with TP=2-specialized collectives, fused AR+HC, planar-H Sequence-Parallel prefill HC,
 * 8192-token prefill chunking (4x fewer MoE weight reads), and 3-launch verify MoE.
 */
#include "q4_tp2_forward.hpp"
#include "q4_tp2_fast_load.hpp"
#include "q4_hip_prefill_planar.hpp"
#define Q4_HIP_FORWARD_HPP

static inline void q4_launch_forward_chunk(
    Q4Backend *be, const uint32_t *slot_ids, const uint32_t *pos_offsets,
    const uint32_t *row_counts, uint32_t num_slots, uint32_t M,
    int is_verify, int is_sparse, int want_logits, int all_row_logits,
    uint32_t top_k, uint64_t *ph_ns, Q4GraphEntry *split_ent, hipStream_t stream
) {
    (void)split_ent;
    q4_launch_forward_chunk(be, slot_ids, pos_offsets, row_counts, num_slots, M,
                            is_verify, is_sparse, want_logits, all_row_logits, top_k, ph_ns, stream);
}

#ifdef Q4_ENABLE_TP2
struct Q4Tp2StepHostBuf {
    uint32_t tokens[Q4_TP2_PREFILL_CHUNK];
    uint32_t pos[Q4_TP2_PREFILL_CHUNK];
    uint16_t *rings[Q4_TP2_PREFILL_CHUNK];
    uint32_t ple_ids[Q4_TP2_PREFILL_CHUNK * Q4_NGRAM_HEADS];
    Q4SlotExecMeta slot_meta;
    uint32_t out_tokens[64];
    uint32_t out_top_ids[64u * 64u];
    float    out_top_vals[64u * 64u];
    float    out_lse[64u];
};

extern "C" void q4_tp2_start_ple_prefetch(Q4StIndex *idx);
extern "C" int q4_tp2_df_build_r1_hi(
    const Q4W10HeadScreen *h, Q4Tp2DfR1Hi *out,
    void *peer_recv, const void *local_recv, uint32_t *peer_flag, const uint32_t *local_flag,
    size_t slot_bytes, uint32_t rank, size_t *vram_bytes, hipStream_t stream);
static SfStatus q4_tp2_load_all_weights(Q4Backend *be, const char *model_dir, Q4StIndex *st, char *err, size_t err_cap);
static SfStatus q4_tp2_post_alloc_scratch(Q4Backend *be, Q4StIndex *st, const char *model_dir, char *err, size_t err_cap);
static inline void q4_tp2_clear_all_graphs(Q4Backend *be) { q4_hip_clear_graphs(be); q4_tp2_clear_graph_cache(be); }
#define q4_hip_clear_graphs(be_) q4_tp2_clear_all_graphs(be_)
#define q4_hip_load_all_weights(be_, md_, st_, err_, cap_) q4_tp2_load_all_weights((be_), (md_), (st_), (err_), (cap_))
#define q4_hip_alloc_scratch(be_, err_, cap_) q4_tp2_post_alloc_scratch((be_), st, model_dir, (err_), (cap_))
#define q4_backend_create q4_hip_backend_create_orig
#define q4_backend_slot_snapshot q4_hip_backend_slot_snapshot_orig
#define q4_backend_slot_rollback q4_hip_backend_slot_rollback_orig
#define q4_backend_slot_commit_batch q4_hip_backend_slot_commit_batch_orig
#define q4_backend_step q4_hip_backend_step_orig
#define Q4_HIP_WARMUP_HPP
#endif

#include "../../qwen4-35b-hip/src/q4_hip_backend.hip"

#ifdef Q4_ENABLE_TP2
#undef q4_hip_clear_graphs
#undef q4_hip_load_all_weights
#undef q4_hip_alloc_scratch
#undef q4_backend_create
#undef q4_backend_slot_snapshot
#undef q4_backend_slot_rollback
#undef q4_backend_slot_commit_batch
#undef q4_backend_step

static SfStatus q4_tp2_load_all_weights(Q4Backend *be, const char *model_dir, Q4StIndex *st, char *err, size_t err_cap) {
    return q4_tp2_fast_load_all_weights(be, model_dir, st, err, err_cap);
}

extern "C" SfStatus q4_backend_create(
    uint32_t device_index, uint32_t max_slots, uint32_t max_seq_len,
    const Q4Topo *topo, const char *core_options_json,
    Q4Backend **out_be, char *err, size_t err_cap
) {
    SfStatus s = q4_hip_backend_create_orig(
        device_index, max_slots, max_seq_len, topo, core_options_json, out_be, err, err_cap);
    if (s == SF_OK && *out_be != nullptr) {
        const uint32_t slot_cap = (*out_be)->comm.enabled ? 16u : 8u;
        (*out_be)->max_slots = (max_slots > 0u && max_slots <= slot_cap) ? max_slots : slot_cap;
    }
    return s;
}

static inline void q4_tp2_flush_pending_gdn_commits(Q4Backend *be, const uint32_t *slot_ids, uint32_t num_slots) {
    if (!be->has_real_weights || be->h_step_pinned == nullptr || num_slots == 0u) return;
    Q4SlotCommitMeta *cm = &be->h_step_pinned->commit_meta;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < num_slots && n < 16u; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) continue;
        Q4HipSlot *s = &be->slots[sid];
        if (s->pending_gdn_acc == 0u || s->gdn_ssm == nullptr) continue;
        cm->acc[n] = s->pending_gdn_acc; cm->gdn_ssm[n] = s->gdn_ssm;
        cm->gdn_qkv_rep[n] = q4_slot_qkv_rep_ptr(s, s->pending_gdn_buf);
        s->pending_gdn_acc = 0u; ++n;
    }
    if (n == 0u) return;
    cm->num_slots = n;
    (void)hipMemcpyAsync(be->d_commit_meta, cm, sizeof(Q4SlotCommitMeta), hipMemcpyHostToDevice, be->stream);
    q4_gdn_commit_batch_kernel<<<dim3(16u, be->gdn_v_heads, be->local_gdn_layers * n), 128, 0, be->stream>>>(
        be->d_commit_meta, be->gdn_k_heads, be->gdn_v_heads, Q4_MAX_VERIFY_ROWS, be->local_gdn_layers);
}

static inline void q4_tp2_flush_pending_snaps(Q4Backend *be, uint32_t mask) {
    Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
    if (p4 == nullptr) return;
    uint32_t m = p4->pending_snap_mask & mask;
    if (m == 0u) return;
    p4->pending_snap_mask &= ~m;
    for (uint32_t sid = 0u; sid < be->max_slots && m != 0u; ++sid) {
        if ((m & (1u << sid)) != 0u && be->slots[sid].in_use) {
            (void)q4_hip_backend_slot_snapshot_orig(be, sid);
            m &= ~(1u << sid);
        }
    }
}

extern "C" SfStatus q4_backend_slot_snapshot(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
    if (!be->comm.enabled || !be->has_real_weights || p4 == nullptr || p4->d_in64 == nullptr || slot_id >= 32u)
        return q4_hip_backend_slot_snapshot_orig(be, slot_id);
    Q4HipSlot *s = &be->slots[slot_id];
    s->has_snap = 1u; s->snap_len = s->seq_len;
    memcpy(s->snap_ngram_hist, s->ngram_hist, sizeof(s->ngram_hist));
    p4->pending_snap_mask |= (1u << slot_id);
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_rollback(Q4Backend *be, uint32_t slot_id) {
    Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
    if (p4 != nullptr && p4->r1_async_pending) { (void)hipStreamSynchronize(be->stream); p4->r1_async_pending = 0u; }
    if (slot_id < 32u) q4_tp2_flush_pending_snaps(be, 1u << slot_id);
    return q4_hip_backend_slot_rollback_orig(be, slot_id);
}

extern "C" SfStatus q4_backend_warmup(
    Q4Backend *be, Q4DrafterBe *opt_dr,
    const SfWarmupParamsV1 *params, char *err, size_t err_cap
) {
    if (be == nullptr || !be->has_real_weights) return SF_OK;
    Q4_HIP_CK(hipSetDevice((int)be->device_index), err, err_cap);
    if (be->topo.tp_rank == 0u && be->st_ref != nullptr)
        q4_tp2_start_ple_prefetch((Q4StIndex *)be->st_ref);
    const uint32_t ms = (params != nullptr) ? params->max_batch_slots : 0u;
    const uint32_t dw = (params != nullptr) ? params->max_draft_width : 0u;
    q4_tp2_prewarm_graphs(be, opt_dr, ms, dw);
    Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
    return SF_OK;
}

extern "C" void q4_backend_query_limits(const Q4Backend *be, SfCoreLimitsV1 *out_limits) {
    const uint32_t lim = (be != nullptr && be->max_logit_rows > 0u) ? be->max_logit_rows : 64u;
    out_limits->max_verify_tokens = lim;
    out_limits->max_logit_rows = lim;
    out_limits->max_prefill_tokens = 0u;
    out_limits->flags = 0u;
}

extern "C" SfStatus q4_backend_slot_commit_batch(
    Q4Backend *be, const uint32_t *slot_ids, const uint32_t *accepted_tokens, uint32_t num_slots
) {
    if (num_slots > be->max_slots) return SF_ERR_INVALID_ARG;
    uint32_t smask = 0u;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        if (sid < 32u) smask |= (1u << sid);
    }
    q4_tp2_flush_pending_snaps(be, smask);
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        for (uint32_t j = 0u; j < i; ++j) if (slot_ids[j] == sid) return SF_ERR_INVALID_ARG;
        if (accepted_tokens[i] > be->slots[sid].replay_count) return SF_ERR_INVALID_ARG;
    }
    q4_tp2_flush_pending_gdn_commits(be, slot_ids, num_slots);
    int any_conv_ple = 0;
    Q4SlotCommitMeta cm_val{};
    cm_val.num_slots = num_slots;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        Q4HipSlot *s = &be->slots[slot_ids[i]];
        uint32_t acc = accepted_tokens[i];
        if (i < 16u) {
            cm_val.acc[i] = acc; cm_val.replay_cnt[i] = s->replay_count; cm_val.has_snap[i] = s->has_snap;
            cm_val.gdn_ssm[i] = s->gdn_ssm; cm_val.gdn_qkv_rep[i] = q4_slot_qkv_rep_ptr(s, s->gdn_rep_cur);
            cm_val.gdn_conv[i] = s->gdn_conv; cm_val.gdn_conv_snap[i] = s->gdn_conv_snap;
            cm_val.gdn_conv_rep[i] = s->gdn_conv_replay; cm_val.ple_tail[i] = s->ple_tail;
            cm_val.ple_tail_snap[i] = s->ple_tail_snap; cm_val.ple_tail_rep[i] = s->ple_tail_replay;
        }
        if (acc == 0u) {
            if (s->has_snap) {
                s->seq_len = s->snap_len;
                memcpy(s->ngram_hist, s->snap_ngram_hist, sizeof(s->ngram_hist));
                any_conv_ple = 1;
            }
        } else {
            uint32_t step_idx = (acc <= s->replay_count) ? (acc - 1u) : (s->replay_count - 1u);
            s->seq_len = s->snap_len + acc;
            if (s->replay_count > 0u) memcpy(s->ngram_hist, s->replay_ngram_hist[step_idx], sizeof(s->ngram_hist));
            /* Defer GDN SSM commit into next verify step (fused into q4_tp2_gdn_fused_meta_kernel!). */
            s->pending_gdn_acc = acc;
            s->pending_gdn_buf = s->gdn_rep_cur;
            s->gdn_rep_cur ^= 1u;
            if (acc < s->replay_count) any_conv_ple = 1;
        }
        s->has_snap = 0u;
        s->replay_count = 0u;
    }
    if (be->has_real_weights && num_slots > 0u && num_slots <= 16u && any_conv_ple) {
        const uint32_t conv_le_u4 = (3u * be->gdn_conv_ch) >> 3u;
        const uint32_t ple_row_u4 = 8192u >> 3u;
        const uint32_t ple_tail_u4 = 9u * ple_row_u4;
        const uint32_t max_u4 = (conv_le_u4 > ple_tail_u4) ? conv_le_u4 : ple_tail_u4;
        q4_tp2_gdn_conv_ple_commit_val_k<<<dim3(be->local_gdn_layers + 1u, (max_u4 + 255u) / 256u, num_slots), 256, 0, be->stream>>>(
            cm_val, conv_le_u4, ple_tail_u4, ple_row_u4, Q4_MAX_VERIFY_ROWS, be->local_gdn_layers);
    }
    return SF_OK;
}

static SfStatus q4_tp2_post_alloc_scratch(
    Q4Backend *be, Q4StIndex *st, const char *model_dir, char *err, size_t err_cap
) {
    (void)st; (void)model_dir;
    SfStatus s = be->comm.enabled
        ? q4_tp2_alloc_scratch_8k(be, sizeof(Q4Tp2StepHostBuf), err, err_cap)
        : q4_hip_alloc_scratch(be, err, err_cap);
    if (s != SF_OK) return s;
    if (be->has_real_weights) s = q4_tp2_init_w128_and_p4(be, err, err_cap);
    return s;
}

extern "C" SfStatus q4_backend_step(
    Q4Backend *be, const SfStepInput *in, SfStepOutput *out,
    SfStepTelemetry *opt_tel, char *err, size_t err_cap
) {
    if (!be->comm.enabled) return q4_hip_backend_step_orig(be, in, out, opt_tel, err, err_cap);
    const uint64_t t0 = q4_now_ns();
    const int want_topk = (in->flags & SF_STEP_FLAG_RETURN_TOPK) != 0u;
    const int all_rows = (in->flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0u;
    const int no_logits = (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0u;
    const int is_verify = (in->mode == SF_STEP_VERIFY_REPLAY);

    uint32_t needed_out = is_verify ? in->total_tokens : (no_logits ? 0u : in->num_slots);
    if (needed_out > 0u && (out->out_tokens == nullptr || out->out_tokens_cap < needed_out))
        return SF_ERR_BUFFER_TOO_SMALL;
    uint32_t topk_rows = want_topk ? ((is_verify || all_rows) ? in->total_tokens : in->num_slots) : 0u;
    if (want_topk && (in->top_k == 0u || out->out_top_ids == nullptr
                      || out->out_top_logits == nullptr || out->out_row_lse == nullptr
                      || out->out_topk_rows_cap < topk_rows))
        return SF_ERR_BUFFER_TOO_SMALL;
    if (want_topk && in->top_k > 64u) {
        snprintf(err, err_cap, "top_k=%u exceeds supported max top_k=64", in->top_k);
        return SF_ERR_UNSUPPORTED;
    }
    if (in->num_slots > be->max_slots) {
        snprintf(err, err_cap, "num_slots=%u exceeds HIP backend limit %u", in->num_slots, be->max_slots);
        return SF_ERR_INVALID_ARG;
    }
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        if (is_verify && in->row_counts[b] > Q4_MAX_VERIFY_ROWS) {
            snprintf(err, err_cap, "verify row_counts[%u]=%u exceeds max %u", b, in->row_counts[b], Q4_MAX_VERIFY_ROWS);
            return SF_ERR_INVALID_ARG;
        }
    }
    if (is_verify) {
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t sid = in->slot_ids[b];
            if (!be->slots[sid].has_snap) (void)q4_backend_slot_snapshot(be, sid);
            be->slots[sid].replay_count = in->row_counts[b];
        }
    }
    if (!be->has_real_weights) return q4_tp2_mock_step(be, in, out, opt_tel, t0, q4_now_ns);
    Q4Tp2StepHostBuf *hb = (Q4Tp2StepHostBuf *)be->comm.step_host_8k;
    if (hb == nullptr) return SF_ERR_INTERNAL;

    Q4_HIP_CK(hipSetDevice((int)be->device_index), err, err_cap);
    uint32_t graphs_replayed = 0u;
    const int capture_phase = ((in->flags & SF_STEP_FLAG_CAPTURE_PHASE) != 0u
                               && opt_tel != nullptr && opt_tel->phases != nullptr);
    uint64_t ph_ns[Q4_PH_COUNT];
    memset(ph_ns, 0, sizeof(ph_ns));

    auto run_chunk = [&](const uint32_t *c_sids, const uint32_t *c_pos0, const uint32_t *c_rc,
                         uint32_t c_nslots, const uint32_t *c_toks, uint32_t M,
                         int c_want_logits, int c_all_logits, uint32_t c_topk,
                         uint32_t *c_out_toks, uint32_t *c_out_tids, float *c_out_tvals, float *c_out_lse) -> SfStatus {
        Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
        const bool use_in64 = (M <= 64u && c_nslots <= 16u && be->cfg.hidden_size == 2048u
                               && p4 != nullptr && p4->d_in64 != nullptr);
        const bool r1_async = (be->topo.tp_rank != 0u && use_in64 && opt_tel == nullptr && !c_all_logits
                               && p4->h_in64_r1_ring != nullptr);
        Q4Tp2StepIn64 *h_in = r1_async
            ? reinterpret_cast<Q4Tp2StepIn64 *>(static_cast<uint8_t *>(p4->h_in64_r1_ring)
                + (size_t)(p4->r1_in_idx++ & 3u) * offsetof(Q4Tp2StepIn64, ple_emb))
            : (use_in64 ? p4->h_in64 : nullptr);
        uint32_t *h_tok_dst = use_in64 ? h_in->tokens : hb->tokens;
        uint32_t *h_pos_dst = use_in64 ? h_in->pos : hb->pos;
        uint16_t **h_rng_dst = use_in64 ? h_in->rings : hb->rings;
        memcpy(h_tok_dst, c_toks, (size_t)M * 4u);
        uint32_t max_pos = 0u, ro = 0u;
        const int need_ple_io = (be->ple.enabled && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u);
        const int sp_early_ple = (need_ple_io && q4_tp2_can_sp_early_ple(be, c_nslots, M)) ? 1 : 0;
        const int skip_r1_ple = (need_ple_io && !sp_early_ple && be->topo.tp_rank != 0u);
        for (uint32_t b = 0u; b < c_nslots; ++b) {
            Q4HipSlot *sl = &be->slots[c_sids[b]];
            uint32_t rc = c_rc[b];
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t p = c_pos0[b] + r;
                h_pos_dst[ro + r] = p;
                h_rng_dst[ro + r] = sl->tap_ring;
                if (p > max_pos) max_pos = p;
            }
            if (need_ple_io) {
                int64_t next_hist[Q4_NGRAM_CTX];
                if (is_verify && rc <= Q4_MAX_VERIFY_ROWS) {
                    int64_t cur[Q4_NGRAM_CTX] = { sl->ngram_hist[0], sl->ngram_hist[1] };
                    for (uint32_t r = 0u; r < rc; ++r) {
                        q4_ple_hash_ids(&be->cfg.ple, cur, c_toks + ro + r, 1u,
                                        hb->ple_ids + (size_t)(ro + r) * Q4_NGRAM_HEADS, next_hist);
                        cur[0] = next_hist[0]; cur[1] = next_hist[1];
                        sl->replay_ngram_hist[r][0] = cur[0];
                        sl->replay_ngram_hist[r][1] = cur[1];
                    }
                    sl->ngram_hist[0] = cur[0]; sl->ngram_hist[1] = cur[1];
                } else {
                    q4_ple_hash_ids(&be->cfg.ple, sl->ngram_hist, c_toks + ro, rc,
                                    hb->ple_ids + (size_t)ro * Q4_NGRAM_HEADS, next_hist);
                    sl->ngram_hist[0] = next_hist[0]; sl->ngram_hist[1] = next_hist[1];
                }
            }
            ro += rc;
        }
        const int is_sparse = (max_pos >= be->cfg.indexer_budget) ? 1 : 0;
        const int can_graph = (!capture_phase && M <= 64u && c_nslots <= 16u
                               && (in->mode != SF_STEP_PREFILL || M == 1u)
                               && (!c_want_logits || M <= be->max_logit_rows));
        const bool pad_verify = (use_in64 && can_graph && is_verify && M >= 1u && !c_all_logits
                                 && c_want_logits && c_topk <= 64u && p4->d_out64 != nullptr);
        const uint32_t M_run = pad_verify ? ((M + 7u) & ~7u) : M;
        const bool unify_m16 = (pad_verify && M_run > 16u);
        const int do_ple = (need_ple_io && !skip_r1_ple);
        const bool use_ple_map = (use_in64 && be->topo.tp_rank == 0u && p4->d_ple_mapped != nullptr);
        const bool defer_ple = (use_ple_map && do_ple && can_graph && p4->d_ple_ready != nullptr);
        const uint32_t ple_half = (M + 1u) >> 1u;
        const uint32_t ple_rows = sp_early_ple ? ple_half : M;
        const uint32_t ple_r0 = sp_early_ple ? (be->comm.rank * ple_half) : 0u;
        const uint32_t ple_valid = (sp_early_ple && be->comm.rank == 1u && (M & 1u) != 0u) ? (ple_half - 1u) : ple_rows;
        if (use_in64) {
            if (!is_verify) q4_tp2_flush_pending_gdn_commits(be, c_sids, c_nslots);
            q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, is_verify ? 1 : 0, &h_in->slot_meta);
            if (M < 64u) memset(h_in->slot_meta.slot_of_row + M, 0xFF, 64u - M);
            if (M_run > M) {
                memset(h_tok_dst + M, 0, (size_t)(M_run - M) * sizeof(uint32_t));
                memset(h_pos_dst + M, 0, (size_t)(M_run - M) * sizeof(uint32_t));
                memset(h_rng_dst + M, 0, (size_t)(M_run - M) * sizeof(uint16_t *));
            }
            h_in->req_top_k = c_topk;
            h_in->actual_M = M;
            uint32_t snap_m = 0u;
            if (is_verify) {
                for (uint32_t b = 0u; b < c_nslots; ++b) {
                    const uint32_t sid = c_sids[b];
                    h_in->gdn_conv_snap[b] = be->slots[sid].gdn_conv_snap;
                    h_in->ple_tail_snap[b] = be->slots[sid].ple_tail_snap;
                    if (sid < 32u && (p4->pending_snap_mask & (1u << sid)) != 0u) {
                        snap_m |= (1u << b);
                        p4->pending_snap_mask &= ~(1u << sid);
                    }
                }
            }
            h_in->snap_mask = snap_m;
            h_in->ple_epoch = defer_ple ? (++p4->ple_ep_host) : 0u;
            if (p4->pending_snap_mask != 0u) q4_tp2_flush_pending_snaps(be, p4->pending_snap_mask);
            if (do_ple && !defer_ple) {
                uint16_t *ple_dst = use_ple_map ? p4->h_ple_mapped : h_in->ple_emb;
                q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids, M * Q4_NGRAM_HEADS, ple_dst);
                if (M_run > M) memset(ple_dst + (size_t)M * be->cfg.hidden_size, 0, (size_t)(M_run - M) * be->cfg.hidden_size * 2u);
                if (use_ple_map) __atomic_thread_fence(__ATOMIC_RELEASE);
            }
            const bool skip_in64_h2d = (be->topo.tp_rank == 0u && p4->d_in64_map != nullptr
                && is_verify && c_nslots > 0u && (!do_ple || defer_ple || use_ple_map));
            if (skip_in64_h2d) {
                __atomic_thread_fence(__ATOMIC_RELEASE);
            } else {
                const size_t h2d_b = offsetof(Q4Tp2StepIn64, ple_emb)
                                   + ((do_ple && !defer_ple && !use_ple_map) ? (size_t)M_run * be->cfg.hidden_size * 2u : 0u);
                Q4_HIP_CK(hipMemcpyAsync(p4->d_in64, h_in, h2d_b, hipMemcpyHostToDevice, be->stream), err, err_cap);
            }
        } else {
            if (p4 != nullptr && p4->r1_async_pending) { (void)hipStreamSynchronize(be->stream); p4->r1_async_pending = 0u; }
            if (p4 != nullptr && p4->pending_snap_mask != 0u) q4_tp2_flush_pending_snaps(be, p4->pending_snap_mask);
            if (do_ple) {
                q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids + (size_t)ple_r0 * Q4_NGRAM_HEADS,
                                      ple_valid * Q4_NGRAM_HEADS, be->h_ple_pinned);
                if (ple_valid < ple_rows)
                    memset(be->h_ple_pinned + (size_t)ple_valid * be->cfg.hidden_size, 0,
                           (size_t)(ple_rows - ple_valid) * be->cfg.hidden_size * 2u);
            }
            Q4_HIP_CK(hipMemcpyAsync(be->d_token_ids, hb->tokens, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync(be->d_pos, hb->pos, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync(be->d_slot_rings, hb->rings, (size_t)M * sizeof(uint16_t *), hipMemcpyHostToDevice, be->stream), err, err_cap);
            if (M <= 64u && c_nslots <= 16u) {
                if (!is_verify) q4_tp2_flush_pending_gdn_commits(be, c_sids, c_nslots);
                q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, is_verify ? 1 : 0, &hb->slot_meta);
                Q4_HIP_CK(hipMemcpyAsync(be->d_slot_meta, &hb->slot_meta, sizeof(Q4SlotExecMeta), hipMemcpyHostToDevice, be->stream), err, err_cap);
            } else {
                q4_tp2_flush_pending_gdn_commits(be, c_sids, c_nslots);
            }
            if (do_ple) {
                Q4_HIP_CK(hipMemcpyAsync(be->d_ple_emb, be->h_ple_pinned, (size_t)ple_rows * be->cfg.hidden_size * 2u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            }
        }
        Q4Tp2GraphCache *gc = can_graph ? q4_tp2_get_graph_cache(be) : nullptr;
        if (can_graph && gc != nullptr) {
            const uint32_t key_ns = (is_verify && c_nslots >= 2u) ? 16u : c_nslots;
            const uint32_t key_tk = (unify_m16 || (use_in64 && c_topk > 0u && c_topk <= 64u)) ? 1u : c_topk;
            Q4GraphKey key{};
            key.mode = (in->mode == SF_STEP_PREFILL) ? SF_STEP_DECODE : in->mode;
            key.num_slots = key_ns; key.total_tokens = M_run;
            key.flags = (in->flags & Q4_TP2_GRAPH_FLAG_MASK) | (unify_m16 ? SF_STEP_FLAG_RETURN_TOPK : 0u);
            key.top_k = key_tk;
            key.is_sparse = (uint8_t)is_sparse; key.valid = 1u;
            int found = -1, free_idx = -1;
            for (uint32_t g = 0u; g < Q4_TP2_GRAPH_CACHE_CAP; ++g) {
                if (gc->entries[g].key.valid && memcmp(&gc->entries[g].key, &key, sizeof(key)) == 0) { found = (int)g; break; }
                if (free_idx < 0 && !gc->entries[g].key.valid) free_idx = (int)g;
            }
            if (found < 0 && free_idx < 0) {
                free_idx = (int)(gc->evict_next % Q4_TP2_GRAPH_CACHE_CAP);
                gc->evict_next = (gc->evict_next + 1u) % Q4_TP2_GRAPH_CACHE_CAP;
            }
            if (found >= 0) {
                Q4_HIP_CK(hipGraphLaunch(gc->entries[found].exec, be->stream), err, err_cap);
                graphs_replayed = 1u;
                be->total_graphs_replayed += 1u;
            } else {
                Q4GraphEntry *ent = &gc->entries[free_idx];
                if (ent->exec != nullptr) (void)hipGraphExecDestroy(ent->exec);
                if (ent->graph != nullptr) (void)hipGraphDestroy(ent->graph);
                memset(ent, 0, sizeof(*ent));
                Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
                q4_launch_forward_chunk(be, c_sids, c_pos0, c_rc, key_ns, M_run, is_verify, is_sparse,
                                        c_want_logits, c_all_logits, c_topk, nullptr, be->stream);
                Q4_HIP_CK(hipStreamEndCapture(be->stream, &ent->graph), err, err_cap);
                Q4_HIP_CK(hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0), err, err_cap);
                ent->key = key;
                Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
            }
        } else {
            q4_launch_forward_chunk(be, c_sids, c_pos0, c_rc, c_nslots, M, is_verify, is_sparse,
                                    c_want_logits, c_all_logits, c_topk,
                                    capture_phase ? ph_ns : nullptr, be->stream);
        }
        if (defer_ple) {
            q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids, M * Q4_NGRAM_HEADS, p4->h_ple_mapped);
            if (M_run > M) memset(p4->h_ple_mapped + (size_t)M * be->cfg.hidden_size, 0, (size_t)(M_run - M) * be->cfg.hidden_size * 2u);
            __atomic_store_n(p4->h_ple_ready, p4->ple_ep_host, __ATOMIC_RELEASE);
        }

        uint32_t copy_out_n = 0u, copy_topk_lr = 0u;
        const uint32_t lr = (is_verify || c_all_logits) ? M : c_nslots;
        const bool use_out64 = (c_want_logits && be->topo.tp_rank == 0u && use_in64
                                && p4->d_out64 != nullptr && lr <= 64u && c_topk <= 64u);
        if (use_out64) {
            if (p4->d_out64_map == nullptr) {
                const size_t d2h_b = (c_topk > 0u)
                    ? (offsetof(Q4Tp2StepOut64, out_top_vals) + (size_t)lr * c_topk * 4u)
                    : ((size_t)lr * 4u);
                Q4_HIP_CK(hipMemcpyAsync(p4->h_out64, p4->d_out64, d2h_b, hipMemcpyDeviceToHost, be->stream), err, err_cap);
            }
        } else if (c_want_logits && be->topo.tp_rank == 0u) {
            if (c_out_toks != nullptr) {
                if (is_verify || !c_all_logits) {
                    Q4_HIP_CK(hipMemcpyAsync(hb->out_tokens, be->d_out_tokens, (size_t)lr * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    copy_out_n = lr;
                } else {
                    uint32_t r_off = 0u;
                    for (uint32_t b = 0u; b < c_nslots; ++b) {
                        uint32_t last_r = r_off + c_rc[b] - 1u;
                        Q4_HIP_CK(hipMemcpyAsync(hb->out_tokens + b, be->d_out_tokens + last_r, 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                        r_off += c_rc[b];
                    }
                    copy_out_n = c_nslots;
                }
            }
            if (c_topk > 0u) {
                if (lr <= 64u && c_topk <= 64u) {
                    Q4_HIP_CK(hipMemcpyAsync(hb->out_top_ids, be->d_out_top_ids, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    Q4_HIP_CK(hipMemcpyAsync(hb->out_top_vals, be->d_out_top_vals, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    Q4_HIP_CK(hipMemcpyAsync(hb->out_lse, be->d_out_lse, (size_t)lr * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    copy_topk_lr = lr;
                } else {
                    Q4_HIP_CK(hipMemcpyAsync(c_out_tids, be->d_out_top_ids, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    Q4_HIP_CK(hipMemcpyAsync(c_out_tvals, be->d_out_top_vals, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    Q4_HIP_CK(hipMemcpyAsync(c_out_lse, be->d_out_lse, (size_t)lr * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                }
            }
        }
        if (r1_async) {
            p4->r1_async_pending = 1u;
            return SF_OK;
        }
        Q4_HIP_CK((M <= 64u) ? q4_tp2_fast_stream_sync(be->stream) : hipStreamSynchronize(be->stream), err, err_cap);
        if (p4 != nullptr) { p4->r1_async_pending = 0u; p4->r0_abs_idle = 1u; }
        if (use_out64) {
            if (c_out_toks != nullptr) {
                if (is_verify || !c_all_logits) memcpy(c_out_toks, p4->h_out64->out_tokens, (size_t)lr * 4u);
                else {
                    uint32_t r_off = 0u;
                    for (uint32_t b = 0u; b < c_nslots; ++b) { c_out_toks[b] = p4->h_out64->out_tokens[r_off + c_rc[b] - 1u]; r_off += c_rc[b]; }
                }
            }
            if (c_topk > 0u) {
                memcpy(c_out_tids, p4->h_out64->out_top_ids, (size_t)lr * c_topk * 4u);
                memcpy(c_out_tvals, p4->h_out64->out_top_vals, (size_t)lr * c_topk * 4u);
                memcpy(c_out_lse, p4->h_out64->out_lse, (size_t)lr * 4u);
            }
        } else {
            if (copy_out_n > 0u && c_out_toks != nullptr) memcpy(c_out_toks, hb->out_tokens, (size_t)copy_out_n * 4u);
            if (copy_topk_lr > 0u) {
                memcpy(c_out_tids, hb->out_top_ids, (size_t)copy_topk_lr * c_topk * 4u);
                memcpy(c_out_tvals, hb->out_top_vals, (size_t)copy_topk_lr * c_topk * 4u);
                memcpy(c_out_lse, hb->out_lse, (size_t)copy_topk_lr * 4u);
            }
        }
        return SF_OK;
    };

    uint32_t max_rc = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) if (in->row_counts[b] > max_rc) max_rc = in->row_counts[b];
    const bool single_shot_ok = (in->num_slots == 1u || (in->num_slots <= be->max_logit_rows && max_rc <= Q4_TAP_RING_ROWS));
    if (single_shot_ok && in->total_tokens <= Q4_TP2_PREFILL_CHUNK
        && ((!all_rows && !is_verify) || in->total_tokens <= be->max_logit_rows)) {
        SfStatus s = run_chunk(in->slot_ids, in->pos_offsets, in->row_counts, in->num_slots,
            in->token_ids, in->total_tokens, !no_logits, all_rows, want_topk ? in->top_k : 0u,
            out->out_tokens, out->out_top_ids, out->out_top_logits, out->out_row_lse);
        if (s != SF_OK) return s;
    } else if (is_verify) {
        for (uint32_t b0 = 0u, tok_off = 0u; b0 < in->num_slots; ) {
            uint32_t b1 = b0, sub_m = 0u;
            while (b1 < in->num_slots && (sub_m == 0u || sub_m + in->row_counts[b1] <= be->max_logit_rows)) sub_m += in->row_counts[b1++];
            SfStatus s = run_chunk(in->slot_ids + b0, in->pos_offsets + b0, in->row_counts + b0, b1 - b0,
                in->token_ids + tok_off, sub_m, !no_logits, all_rows, want_topk ? in->top_k : 0u,
                (!no_logits && out->out_tokens) ? (out->out_tokens + tok_off) : nullptr,
                want_topk ? (out->out_top_ids + (size_t)tok_off * in->top_k) : nullptr,
                want_topk ? (out->out_top_logits + (size_t)tok_off * in->top_k) : nullptr,
                want_topk ? (out->out_row_lse + tok_off) : nullptr);
            if (s != SF_OK) return s;
            tok_off += sub_m; b0 = b1;
        }
    } else {
        uint32_t tok_off = 0u, tk_off = 0u;
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t sid = in->slot_ids[b], rem = in->row_counts[b], pos = in->pos_offsets[b];
            const uint32_t step_max = all_rows ? be->max_logit_rows : Q4_TP2_PREFILL_CHUNK;
            while (rem > 0u) {
                const uint32_t take = (rem > step_max) ? step_max : rem;
                const int is_last = (rem == take), c_wl = all_rows ? 1 : (is_last && !no_logits);
                SfStatus s = run_chunk(&sid, &pos, &take, 1u, in->token_ids + tok_off, take,
                    c_wl, all_rows, (want_topk && c_wl) ? in->top_k : 0u,
                    (!no_logits && is_last) ? (out->out_tokens + b) : nullptr,
                    (want_topk && c_wl) ? (out->out_top_ids + (size_t)tk_off * in->top_k) : nullptr,
                    (want_topk && c_wl) ? (out->out_top_logits + (size_t)tk_off * in->top_k) : nullptr,
                    (want_topk && c_wl) ? (out->out_row_lse + tk_off) : nullptr);
                if (s != SF_OK) return s;
                if (want_topk && c_wl) tk_off += all_rows ? take : 1u;
                tok_off += take; pos += take; rem -= take;
            }
        }
    }

    if (!is_verify) {
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            be->slots[in->slot_ids[b]].seq_len = in->pos_offsets[b] + in->row_counts[b];
            be->slots[in->slot_ids[b]].prefill_no_logits = (uint8_t)no_logits;
        }
    }
    be->total_steps += 1u;
    if (opt_tel != nullptr) {
        opt_tel->graphs_replayed = graphs_replayed;
        opt_tel->total_launches = graphs_replayed ? 1u : (be->cfg.num_layers * 14u);
        opt_tel->kv_pages_used = in->num_slots * 16u;
        opt_tel->phases_written = 0u;
        if (capture_phase) {
            uint32_t nw = (opt_tel->phases_cap < (uint32_t)Q4_PH_COUNT) ? opt_tel->phases_cap : (uint32_t)Q4_PH_COUNT;
            for (uint32_t p = 0u; p < nw; ++p) {
                opt_tel->phases[p].phase_id = p; opt_tel->phases[p].launches = 1u;
                opt_tel->phases[p].duration_ns = ph_ns[p];
                snprintf(opt_tel->phases[p].name, sizeof(opt_tel->phases[p].name), "%s", Q4_PHASE_NAMES[p]);
            }
            opt_tel->phases_written = nw;
        }
        opt_tel->core_host_ns = q4_now_ns() - t0;
        opt_tel->gpu_step_ns = opt_tel->core_host_ns;
    }
    return SF_OK;
}
#endif
