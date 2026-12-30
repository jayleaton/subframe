/*
 * q4_tp2_backend.hip — TP=2 HIP Model Core Backend wrapper overriding q4_hip_forward.hpp
 * with TP=2-specialized collectives, fused AR+HC, planar-H Sequence-Parallel prefill HC,
 * 8192-token prefill chunking (4x fewer MoE weight reads), and 3-launch verify MoE.
 */
#include "q4_tp2_forward.hpp"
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
};

extern "C" void q4_tp2_release_weight_shards(Q4StIndex *idx, const char *model_dir, int start_ple_prefetch);
static SfStatus q4_tp2_post_alloc_scratch(
    Q4Backend *be, Q4StIndex *st, const char *model_dir, char *err, size_t err_cap
);
#define q4_hip_alloc_scratch(be_, err_, cap_) q4_tp2_post_alloc_scratch((be_), st, model_dir, (err_), (cap_))
#define q4_backend_step q4_hip_backend_step_orig
#endif

#include "../../qwen4-35b-hip/src/q4_hip_backend.hip"

#ifdef Q4_ENABLE_TP2
#undef q4_hip_alloc_scratch
#undef q4_backend_step

static SfStatus q4_tp2_post_alloc_scratch(
    Q4Backend *be, Q4StIndex *st, const char *model_dir, char *err, size_t err_cap
) {
    SfStatus s = q4_hip_alloc_scratch(be, err, err_cap);
    if (s != SF_OK) return s;

    /* Upgrade TP=2 scratch + W10 arena to 8192-token chunk capacity (4x fewer MoE weight reads). */
    if (be->comm.enabled) {
        const uint32_t M = Q4_TP2_PREFILL_CHUNK;
        const uint32_t D = be->cfg.hidden_size;
        auto re = [&](auto **ptr, size_t count) -> SfStatus {
            if (*ptr != nullptr) { (void)hipFree(*ptr); *ptr = nullptr; }
            Q4_HIP_CK(hipMalloc((void **)ptr, count * sizeof(**ptr)), err, err_cap);
            return SF_OK;
        };
        if (be->w10.arena != nullptr) { (void)hipFree(be->w10.arena); be->w10.arena = nullptr; }
        const size_t arena_b = 512u * 1024u * 1024u;
        Q4_HIP_CK(hipMalloc((void **)&be->w10.arena, arena_b), err, err_cap);
        be->w10.arena_bytes = arena_b;
        if (be->h_ple_pinned != nullptr) { (void)hipHostFree(be->h_ple_pinned); be->h_ple_pinned = nullptr; be->h_ple_pinned_buf[0] = nullptr; }
        Q4_HIP_CK(hipHostMalloc((void **)&be->h_ple_pinned, (size_t)M * D * 2u, 0), err, err_cap);
        be->h_ple_pinned_buf[0] = be->h_ple_pinned;
        Q4_HIP_CK(hipHostMalloc(&be->comm.step_host_8k, sizeof(Q4Tp2StepHostBuf), 0), err, err_cap);
        if ((s = re(&be->d_token_ids, M)) != SF_OK
            || (s = re(&be->d_pos, M)) != SF_OK
            || (s = re(&be->d_slot_rings, M)) != SF_OK
            || (s = re(&be->d_h, (size_t)M * 4u * D)) != SF_OK
            || (s = re(&be->d_x_norm, (size_t)M * 4u * D)) != SF_OK
            || (s = re(&be->d_hc_down, (size_t)M * 256u)) != SF_OK
            || (s = re(&be->d_hc_inj_f32, (size_t)M * 4u * 8u)) != SF_OK
            || (s = re(&be->d_hc_act, (size_t)M * 256u)) != SF_OK
            || (s = re(&be->d_hc_inj, (size_t)2u * M * 4u)) != SF_OK
            || (s = re(&be->d_mixed, (size_t)M * D)) != SF_OK
            || (s = re(&be->d_branch_bf16, (size_t)M * D)) != SF_OK
            || (s = re(&be->d_branch_f32, (size_t)M * D)) != SF_OK
            || (s = re(&be->d_ple_emb, (size_t)M * D)) != SF_OK
            || (s = re(&be->d_ple_kv, (size_t)M * 5u * D)) != SF_OK
            || (s = re(&be->d_ple_gated, (size_t)M * 4u * D)) != SF_OK
            || (s = re(&be->d_ple_normed, (size_t)M * 4u * D)) != SF_OK
            || (s = re(&be->d_ple_conv_in, (size_t)(M + 9u) * 4u * D)) != SF_OK
            || (s = re(&be->d_qkv, (size_t)M * 8192u)) != SF_OK
            || (s = re(&be->d_z, (size_t)M * 4096u)) != SF_OK
            || (s = re(&be->d_a, (size_t)M * 32u)) != SF_OK
            || (s = re(&be->d_b, (size_t)M * 32u)) != SF_OK
            || (s = re(&be->d_attn_out, (size_t)M * 4096u)) != SF_OK
            || (s = re(&be->d_idx_qkv, (size_t)M * 640u)) != SF_OK
            || (s = re(&be->d_router_logits, (size_t)M * 288u)) != SF_OK
            || (s = re(&be->d_top_ids, (size_t)M * 8u)) != SF_OK
            || (s = re(&be->d_top_w, (size_t)M * 8u)) != SF_OK
            || (s = re(&be->d_sh_gate, M)) != SF_OK) return s;
        be->d_ple_emb_buf[0] = be->d_ple_emb;
        Q4_HIP_CK(hipMemset(be->d_ple_emb, 0, (size_t)M * D * 2u), err, err_cap);
        be->scratch_cap = M;
    }

    if (be->has_real_weights) {
        float *d_wtmp = nullptr;
        size_t d_wtmp_cap = 0u;
        for (uint32_t i = 0u; i < be->cfg.num_layers && s == SF_OK; ++i) {
            Q4DevLayer *L = &be->layers[i];
            Q4DevProj *ps[5]; int np = 0;
            if (!L->is_full_attn) { ps[np++] = &L->gdn.in_qkv; ps[np++] = &L->gdn.in_z; ps[np++] = &L->gdn.out_proj; }
            else { ps[np++] = &L->qsa.q_proj; ps[np++] = &L->qsa.k_proj; ps[np++] = &L->qsa.v_proj; ps[np++] = &L->qsa.o_proj; ps[np++] = &L->qsa.idx_qkv; }
            for (int j = 0; j < np && s == SF_OK; ++j)
                s = q4_tp2_convert_proj_to_w128(ps[j], &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
        }
        if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
        if (s != SF_OK) return s;
    }
    if (be->has_real_weights && be->has_lm_head && be->lm_head.kind == Q4_PROJ_EXL3)
        (void)q4_w10_head2b_build(be->lm_head.w, be->lm_head.suh, be->lm_head.svh,
            be->lm_head.k_bits * 2u, be->lm_head.K, be->lm_head.N,
            be->max_logit_rows, &be->comm.target_head2b, &be->weight_vram_bytes, be->stream);
    if (be->has_real_weights && st != nullptr)
        q4_tp2_release_weight_shards(st, model_dir, (be->topo.tp_rank == 0u) ? 1 : 0);
    return SF_OK;
}

extern "C" SfStatus q4_backend_step(
    Q4Backend *be, const SfStepInput *in, SfStepOutput *out,
    SfStepTelemetry *opt_tel, char *err, size_t err_cap
) {
    Q4Tp2StepHostBuf *hb = (Q4Tp2StepHostBuf *)be->comm.step_host_8k;
    if (!be->comm.enabled || !be->has_real_weights || hb == nullptr) {
        return q4_hip_backend_step_orig(be, in, out, opt_tel, err, err_cap);
    }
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
    if (in->num_slots > 8u) {
        snprintf(err, err_cap, "num_slots=%u exceeds HIP backend limit 8", in->num_slots);
        return SF_ERR_INVALID_ARG;
    }
    if (is_verify && in->total_tokens > be->max_logit_rows) {
        snprintf(err, err_cap, "verify total_tokens=%u exceeds max_logit_rows=%u", in->total_tokens, be->max_logit_rows);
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
        memcpy(hb->tokens, c_toks, (size_t)M * 4u);
        uint32_t max_pos = 0u, ro = 0u;
        const int need_ple_io = (be->ple.enabled && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u);
        const int skip_r1_ple = (need_ple_io && be->topo.tp_rank != 0u && M > 64u);
        for (uint32_t b = 0u; b < c_nslots; ++b) {
            Q4HipSlot *sl = &be->slots[c_sids[b]];
            uint32_t rc = c_rc[b];
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t p = c_pos0[b] + r;
                hb->pos[ro + r] = p;
                hb->rings[ro + r] = sl->tap_ring;
                if (p > max_pos) max_pos = p;
            }
            if (need_ple_io) {
                int64_t next_hist[Q4_NGRAM_CTX];
                if (is_verify && rc <= Q4_MAX_VERIFY_ROWS) {
                    int64_t cur[Q4_NGRAM_CTX] = { sl->ngram_hist[0], sl->ngram_hist[1] };
                    for (uint32_t r = 0u; r < rc; ++r) {
                        q4_ple_hash_ids(&be->cfg.ple, cur, c_toks + ro + r, 1u,
                                        hb->ple_ids + (size_t)r * Q4_NGRAM_HEADS, next_hist);
                        cur[0] = next_hist[0]; cur[1] = next_hist[1];
                        sl->replay_ngram_hist[r][0] = cur[0];
                        sl->replay_ngram_hist[r][1] = cur[1];
                    }
                    sl->ngram_hist[0] = cur[0]; sl->ngram_hist[1] = cur[1];
                } else {
                    q4_ple_hash_ids(&be->cfg.ple, sl->ngram_hist, c_toks + ro, rc, hb->ple_ids, next_hist);
                    sl->ngram_hist[0] = next_hist[0]; sl->ngram_hist[1] = next_hist[1];
                }
                if (!skip_r1_ple)
                    q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids, rc * Q4_NGRAM_HEADS,
                                          be->h_ple_pinned + (size_t)ro * be->cfg.hidden_size);
            }
            ro += rc;
        }

        Q4_HIP_CK(hipMemcpyAsync(be->d_token_ids, hb->tokens, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(be->d_pos, hb->pos, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(be->d_slot_rings, hb->rings, (size_t)M * sizeof(uint16_t *), hipMemcpyHostToDevice, be->stream), err, err_cap);
        if (M <= 64u && c_nslots <= 8u) {
            q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, 0, &hb->slot_meta);
            Q4_HIP_CK(hipMemcpyAsync(be->d_slot_meta, &hb->slot_meta, sizeof(Q4SlotExecMeta), hipMemcpyHostToDevice, be->stream), err, err_cap);
        }
        if (need_ple_io && !skip_r1_ple) {
            Q4_HIP_CK(hipMemcpyAsync(be->d_ple_emb, be->h_ple_pinned, (size_t)M * be->cfg.hidden_size * 2u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        }

        const int is_sparse = (max_pos >= be->cfg.indexer_budget) ? 1 : 0;
        const int can_graph = (!capture_phase && M <= 64u && c_nslots <= 8u && (!c_want_logits || M <= be->max_logit_rows));
        if (can_graph) {
            Q4GraphKey key{};
            key.mode = in->mode; key.num_slots = c_nslots; key.total_tokens = M;
            key.flags = in->flags; key.top_k = c_topk; key.is_sparse = (uint8_t)is_sparse; key.valid = 1u;
            int found = -1, free_idx = -1;
            for (uint32_t g = 0u; g < Q4_GRAPH_CACHE_CAP; ++g) {
                if (be->graphs[g].key.valid && memcmp(&be->graphs[g].key, &key, sizeof(key)) == 0) { found = (int)g; break; }
                if (free_idx < 0 && !be->graphs[g].key.valid) free_idx = (int)g;
            }
            if (found < 0 && free_idx < 0) {
                free_idx = (int)(be->graph_evict_next % Q4_GRAPH_CACHE_CAP);
                be->graph_evict_next = (be->graph_evict_next + 1u) % Q4_GRAPH_CACHE_CAP;
            }
            if (found >= 0) {
                Q4_HIP_CK(hipGraphLaunch(be->graphs[found].exec, be->stream), err, err_cap);
                graphs_replayed = 1u;
                be->total_graphs_replayed += 1u;
            } else {
                Q4GraphEntry *ent = &be->graphs[free_idx];
                if (ent->exec != nullptr) (void)hipGraphExecDestroy(ent->exec);
                if (ent->graph != nullptr) (void)hipGraphDestroy(ent->graph);
                memset(ent, 0, sizeof(*ent));
                Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
                q4_launch_forward_chunk(be, c_sids, c_pos0, c_rc, c_nslots, M, is_verify, is_sparse,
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

        uint32_t copy_out_n = 0u;
        if (c_want_logits && be->topo.tp_rank == 0u) {
            uint32_t lr = (is_verify || c_all_logits) ? M : c_nslots;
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
                Q4_HIP_CK(hipMemcpyAsync(c_out_tids, be->d_out_top_ids, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                Q4_HIP_CK(hipMemcpyAsync(c_out_tvals, be->d_out_top_vals, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                Q4_HIP_CK(hipMemcpyAsync(c_out_lse, be->d_out_lse, (size_t)lr * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
            }
        }
        Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
        if (copy_out_n > 0u && c_out_toks != nullptr) memcpy(c_out_toks, hb->out_tokens, (size_t)copy_out_n * 4u);
        return SF_OK;
    };

    const bool single_shot_ok = (in->num_slots == 1u || in->total_tokens <= Q4_TAP_RING_ROWS);
    if (single_shot_ok && in->total_tokens <= Q4_TP2_PREFILL_CHUNK
        && ((!all_rows && !is_verify) || in->total_tokens <= be->max_logit_rows)) {
        SfStatus s = run_chunk(
            in->slot_ids, in->pos_offsets, in->row_counts, in->num_slots,
            in->token_ids, in->total_tokens, !no_logits, all_rows,
            want_topk ? in->top_k : 0u,
            out->out_tokens, out->out_top_ids, out->out_top_logits, out->out_row_lse
        );
        if (s != SF_OK) return s;
    } else {
        uint32_t tok_off = 0u, tk_off = 0u;
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t sid = in->slot_ids[b], rem = in->row_counts[b], pos = in->pos_offsets[b];
            uint32_t step_max = all_rows ? be->max_logit_rows : Q4_TP2_PREFILL_CHUNK;
            while (rem > 0u) {
                uint32_t take = (rem > step_max) ? step_max : rem;
                int is_last = (rem == take);
                int c_wl = all_rows ? 1 : (is_last && !no_logits);
                SfStatus s = run_chunk(
                    &sid, &pos, &take, 1u, in->token_ids + tok_off, take,
                    c_wl, all_rows, (want_topk && c_wl) ? in->top_k : 0u,
                    (!no_logits && is_last) ? (out->out_tokens + b) : nullptr,
                    (want_topk && c_wl) ? (out->out_top_ids + (size_t)tk_off * in->top_k) : nullptr,
                    (want_topk && c_wl) ? (out->out_top_logits + (size_t)tk_off * in->top_k) : nullptr,
                    (want_topk && c_wl) ? (out->out_row_lse + tk_off) : nullptr
                );
                if (s != SF_OK) return s;
                if (want_topk && c_wl) tk_off += all_rows ? take : 1u;
                tok_off += take; pos += take; rem -= take;
            }
        }
    }

    if (!is_verify) {
        for (uint32_t b = 0u; b < in->num_slots; ++b)
            be->slots[in->slot_ids[b]].seq_len = in->pos_offsets[b] + in->row_counts[b];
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
