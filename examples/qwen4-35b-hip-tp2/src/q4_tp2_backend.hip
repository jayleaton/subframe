/*
 * q4_tp2_backend.hip — TP=2 HIP Model Core Backend wrapper overriding q4_hip_forward.hpp
 * with TP=2-specialized collectives, fused AR+HC, planar-H Sequence-Parallel prefill HC,
 * 8192-token prefill chunking (4x fewer MoE weight reads), and 3-launch verify MoE.
 */
#include "q4_tp2_forward.hpp"
#include "q4_tp2_shard_prefetch.hpp"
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

extern "C" void q4_tp2_release_weight_shards(Q4StIndex *idx, const char *model_dir, int start_ple_prefetch);
extern "C" int q4_tp2_df_build_r1_hi(
    const Q4W10HeadScreen *h, Q4Tp2DfR1Hi *out,
    void *peer_recv, const void *local_recv, uint32_t *peer_flag, const uint32_t *local_flag,
    size_t slot_bytes, uint32_t rank, size_t *vram_bytes, hipStream_t stream);
static SfStatus q4_tp2_load_all_weights(Q4Backend *be, const char *model_dir, const Q4StIndex *st, char *err, size_t err_cap);
static SfStatus q4_tp2_post_alloc_scratch(Q4Backend *be, Q4StIndex *st, const char *model_dir, char *err, size_t err_cap);
static inline void q4_tp2_clear_all_graphs(Q4Backend *be) { q4_hip_clear_graphs(be); q4_tp2_clear_graph_cache(be); }
#define q4_hip_clear_graphs(be_) q4_tp2_clear_all_graphs(be_)
#define q4_hip_load_all_weights(be_, md_, st_, err_, cap_) q4_tp2_load_all_weights((be_), (md_), (st_), (err_), (cap_))
#define q4_hip_alloc_scratch(be_, err_, cap_) q4_tp2_post_alloc_scratch((be_), st, model_dir, (err_), (cap_))
#define q4_backend_slot_commit_batch q4_hip_backend_slot_commit_batch_orig
#define q4_backend_step q4_hip_backend_step_orig
#endif

#include "../../qwen4-35b-hip/src/q4_hip_backend.hip"

#ifdef Q4_ENABLE_TP2
#undef q4_hip_clear_graphs
#undef q4_hip_load_all_weights
#undef q4_hip_alloc_scratch
#undef q4_backend_slot_commit_batch
#undef q4_backend_step

static SfStatus q4_tp2_load_all_weights(Q4Backend *be, const char *model_dir, const Q4StIndex *st, char *err, size_t err_cap) {
    Q4Tp2ShardPfState pf;
    q4_tp2_shard_pf_start(&pf, st, model_dir, (be->topo.tp_rank == 0u) ? 1 : 0);
    SfStatus s = q4_hip_load_all_weights(be, model_dir, st, err, err_cap);
    q4_tp2_shard_pf_stop(&pf);
    return s;
}

extern "C" SfStatus q4_backend_slot_commit_batch(
    Q4Backend *be, const uint32_t *slot_ids, const uint32_t *accepted_tokens, uint32_t num_slots
) {
    if (num_slots > 8u) return SF_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        for (uint32_t j = 0u; j < i; ++j) if (slot_ids[j] == sid) return SF_ERR_INVALID_ARG;
        if (accepted_tokens[i] > be->slots[sid].replay_count) return SF_ERR_INVALID_ARG;
    }
    q4_flush_pending_gdn_commits(be, slot_ids, num_slots);
    int any_conv_ple = 0;
    Q4SlotCommitMeta *cm = (be->h_step_pinned != nullptr) ? &be->h_step_pinned->commit_meta : nullptr;
    if (cm != nullptr) cm->num_slots = num_slots;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        Q4HipSlot *s = &be->slots[slot_ids[i]];
        uint32_t acc = accepted_tokens[i];
        if (cm != nullptr && i < 8u) {
            cm->acc[i] = acc; cm->replay_cnt[i] = s->replay_count; cm->has_snap[i] = s->has_snap;
            cm->gdn_ssm[i] = s->gdn_ssm; cm->gdn_qkv_rep[i] = q4_slot_qkv_rep_ptr(s, s->gdn_rep_cur);
            cm->gdn_conv[i] = s->gdn_conv; cm->gdn_conv_snap[i] = s->gdn_conv_snap;
            cm->gdn_conv_rep[i] = s->gdn_conv_replay; cm->ple_tail[i] = s->ple_tail;
            cm->ple_tail_snap[i] = s->ple_tail_snap; cm->ple_tail_rep[i] = s->ple_tail_replay;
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
    if (be->has_real_weights && num_slots > 0u && num_slots <= 8u && cm != nullptr && any_conv_ple) {
        (void)hipMemcpyAsync(be->d_commit_meta, cm, sizeof(Q4SlotCommitMeta), hipMemcpyHostToDevice, be->stream);
        const uint32_t conv_le_u4 = (3u * be->gdn_conv_ch) >> 3u;
        const uint32_t ple_row_u4 = 8192u >> 3u;
        const uint32_t ple_tail_u4 = 9u * ple_row_u4;
        const uint32_t max_u4 = (conv_le_u4 > ple_tail_u4) ? conv_le_u4 : ple_tail_u4;
        q4_gdn_conv_ple_commit_batch_kernel<<<dim3(31u, (max_u4 + 255u) / 256u, num_slots), 256, 0, be->stream>>>(
            be->d_commit_meta, conv_le_u4, ple_tail_u4, ple_row_u4, Q4_MAX_VERIFY_ROWS);
    }
    return SF_OK;
}

static SfStatus q4_tp2_convert_tiled_i8_to_w128(
    Q4DevProj *p, float **d_wtmp_cache, size_t *d_wtmp_cap,
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    if (p == nullptr || p->kind != Q4_PROJ_INT8_W32_TILED
        || (p->N & 127u) != 0u || (p->K & 127u) != 0u) return SF_OK;
    const uint32_t nkb = p->K >> 7u;
    const uint32_t chunk_n = (p->N < 4096u) ? p->N : 4096u;
    const size_t need = (size_t)chunk_n * p->K;
    if (*d_wtmp_cap < need) {
        if (*d_wtmp_cache != nullptr) (void)hipFree(*d_wtmp_cache);
        Q4_HIP_CK(hipMalloc((void **)d_wtmp_cache, need * sizeof(float)), err, err_cap);
        *d_wtmp_cap = need;
    }
    void *nw = nullptr, *ns = nullptr;
    const size_t w_bytes = (size_t)p->N * p->K;
    const size_t s_bytes = (size_t)p->N * 2u;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    for (uint32_t n_base = 0u; n_base < p->N; n_base += chunk_n) {
        const uint32_t cur_n = ((p->N - n_base) < chunk_n) ? (p->N - n_base) : chunk_n;
        q4_tp2_tiled_i8_w32_deq_k<<<dim3(cur_n >> 4u, p->K >> 5u), 32, 0, stream>>>(
            (const uint64_t *)p->w, (const uint16_t *)p->suh, *d_wtmp_cache, n_base, p->K
        );
        q4_tp2_row_amax_f32_to_f16_k<<<cur_n, 256, 0, stream>>>(
            *d_wtmp_cache, (uint16_t *)ns, n_base, p->K
        );
        q4_tp2_pack_f32_to_w128_k<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            *d_wtmp_cache, (uint4 *)nw, (const uint16_t *)ns, n_base, p->K
        );
    }
    Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
    const size_t old_bytes = w_bytes + ((size_t)p->N * (p->K >> 5u) * 2u);
    if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
    (void)hipFree(p->w); (void)hipFree(p->suh);
    p->w = nw; p->suh = ns; p->svh = nullptr; p->k_bits = 0u;
    p->kind = Q4_TP2_PROJ_INT8_W128;
    return SF_OK;
}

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
        if (be->d_ple_emb != nullptr) { (void)hipFree(be->d_ple_emb); be->d_ple_emb = nullptr; be->d_ple_emb_buf[0] = nullptr; }
        Q4_HIP_CK(hipMalloc((void **)&be->d_ple_emb, (size_t)M * D * sizeof(*be->d_ple_emb)), err, err_cap);
        be->d_ple_emb_buf[0] = be->d_ple_emb;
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
        Q4_HIP_CK(hipMemset(be->d_ple_emb, 0, (size_t)M * D * 2u), err, err_cap);
        be->scratch_cap = M;
    }

    if (be->has_real_weights) {
        float *d_wtmp = nullptr;
        size_t d_wtmp_cap = 0u;
        void *old_ptrs[48];
        int n_old = 0;
        auto flush_old = [&]() -> SfStatus {
            if (n_old == 0) return SF_OK;
            Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
            for (int k = 0; k < n_old; ++k) if (old_ptrs[k] != nullptr) (void)hipFree(old_ptrs[k]);
            n_old = 0;
            return SF_OK;
        };
        for (uint32_t i = 0u; i < be->cfg.num_layers && s == SF_OK; ++i) {
            Q4DevLayer *L = &be->layers[i];
            Q4DevProj *ps[5]; int np = 0;
            if (!L->is_full_attn) { ps[np++] = &L->gdn.in_qkv; ps[np++] = &L->gdn.in_z; ps[np++] = &L->gdn.out_proj; }
            else { ps[np++] = &L->qsa.q_proj; ps[np++] = &L->qsa.k_proj; ps[np++] = &L->qsa.v_proj; ps[np++] = &L->qsa.o_proj; ps[np++] = &L->qsa.idx_qkv; }
            for (int j = 0; j < np && s == SF_OK; ++j) {
                if (n_old > 42) s = flush_old();
                if (s == SF_OK)
                    s = q4_tp2_convert_proj_to_w128(ps[j], &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes,
                        be->stream, err, err_cap, old_ptrs, &n_old);
            }
        }
        if (s == SF_OK) s = flush_old();
        if (s == SF_OK && be->ple.enabled)
            s = q4_tp2_convert_tiled_i8_to_w128(&be->ple.kv_proj, &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
        if (s == SF_OK && be->comm.enabled && be->cfg.num_layers <= 64u) {
            Q4Tp2P4State *p4 = (Q4Tp2P4State *)calloc(1u, sizeof(Q4Tp2P4State));
            if (p4 != nullptr) {
                p4->num_layers = be->cfg.num_layers;
                be->comm.p4_state = p4;
                be->comm.p4_cleanup = q4_tp2_p4_state_destroy;
                auto p4_ck = [&](hipError_t e) {
                    if (s == SF_OK && e != hipSuccess) {
                        if (err != nullptr && err_cap > 0u)
                            snprintf(err, err_cap, "HIP error %d (%s) at %s:%d", (int)e, hipGetErrorString(e), __FILE__, __LINE__);
                        s = SF_ERR_BACKEND;
                    }
                };
                p4_ck(hipMalloc((void **)&p4->d_in64, sizeof(Q4Tp2StepIn64)));
                if (s == SF_OK) p4_ck(hipHostMalloc((void **)&p4->h_in64, sizeof(Q4Tp2StepIn64), 0));
                if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->d_out64, sizeof(Q4Tp2StepOut64)));
                if (s == SF_OK) p4_ck(hipHostMalloc((void **)&p4->h_out64, sizeof(Q4Tp2StepOut64), 0));
                if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->d_df_out, sizeof(Q4Tp2DfOut64)));
                if (s == SF_OK) p4_ck(hipHostMalloc((void **)&p4->h_df_out, sizeof(Q4Tp2DfOut64), 0));
                if (s == SF_OK) p4_ck(hipMemset(p4->d_in64, 0, sizeof(Q4Tp2StepIn64)));
                for (uint32_t i = 0u; i < be->cfg.num_layers && s == SF_OK; ++i) {
                    const Q4DevMoe &m = be->layers[i].moe;
                    if (m.sh_gate_proj.kind == Q4_PROJ_EXL3 && m.sh_gate_proj.k_bits == 8u
                        && m.sh_up_proj.kind == Q4_PROJ_EXL3 && m.sh_up_proj.k_bits == 8u
                        && m.sh_down_proj.kind == Q4_PROJ_EXL3 && m.sh_down_proj.k_bits == 8u) {
                        s = q4_tp2_clone_exl3_to_w128(&m.sh_gate_proj, &p4->sh_w128[i][0], &p4->sh_w128[i][1],
                            &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
                        if (s == SF_OK)
                            s = q4_tp2_clone_exl3_to_w128(&m.sh_up_proj, &p4->sh_w128[i][2], &p4->sh_w128[i][3],
                                &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
                        if (s == SF_OK)
                            s = q4_tp2_clone_exl3_to_w128(&m.sh_down_proj, &p4->sh_w128[i][4], &p4->sh_w128[i][5],
                                &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
                    }
                }
                if (s == SF_OK && be->head_screen.ready && be->head_screen.N == 124160u && be->head_screen.K == 2048u && be->head_screen.halves == 16u) {
                    (void)q4_tp2_df_build_r1_hi(&be->head_screen, &p4->df_r1_hi,
                        be->comm.peer_recv, be->comm.local_recv, be->comm.peer_flag, be->comm.local_flag,
                        be->comm.slot_bytes, be->comm.rank, &be->weight_vram_bytes, be->stream);
                }
            }
        }
        if (s == SF_OK && d_wtmp != nullptr) Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
        if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
        if (s != SF_OK) return s;
    }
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
        Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
        const bool use_in64 = (M <= 64u && c_nslots <= 8u && be->cfg.hidden_size == 2048u
                               && p4 != nullptr && p4->d_in64 != nullptr);
        uint32_t *h_tok_dst = use_in64 ? p4->h_in64->tokens : hb->tokens;
        uint32_t *h_pos_dst = use_in64 ? p4->h_in64->pos : hb->pos;
        uint16_t **h_rng_dst = use_in64 ? p4->h_in64->rings : hb->rings;
        memcpy(h_tok_dst, c_toks, (size_t)M * 4u);
        uint32_t max_pos = 0u, ro = 0u;
        const int need_ple_io = (be->ple.enabled && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u);
        const int sp_early_ple = (need_ple_io && q4_tp2_can_sp_early_ple(be, c_nslots, M)) ? 1 : 0;
        const int skip_r1_ple = (need_ple_io && !sp_early_ple && be->topo.tp_rank != 0u && M > 64u);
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
        const uint32_t ple_rows = sp_early_ple ? (M >> 1u) : M;
        const uint32_t ple_r0 = sp_early_ple ? (be->comm.rank * ple_rows) : 0u;
        if (use_in64) {
            if (!is_verify) q4_flush_pending_gdn_commits(be, c_sids, c_nslots);
            q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, is_verify ? 1 : 0, &p4->h_in64->slot_meta);
            p4->h_in64->req_top_k = c_topk;
            if (need_ple_io)
                q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids, M * Q4_NGRAM_HEADS, p4->h_in64->ple_emb);
            const size_t h2d_b = offsetof(Q4Tp2StepIn64, ple_emb) + (need_ple_io ? (size_t)M * be->cfg.hidden_size * 2u : 0u);
            Q4_HIP_CK(hipMemcpyAsync(p4->d_in64, p4->h_in64, h2d_b, hipMemcpyHostToDevice, be->stream), err, err_cap);
        } else {
            if (need_ple_io && !skip_r1_ple)
                q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids + (size_t)ple_r0 * Q4_NGRAM_HEADS,
                                      ple_rows * Q4_NGRAM_HEADS, be->h_ple_pinned);
            Q4_HIP_CK(hipMemcpyAsync(be->d_token_ids, hb->tokens, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync(be->d_pos, hb->pos, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync(be->d_slot_rings, hb->rings, (size_t)M * sizeof(uint16_t *), hipMemcpyHostToDevice, be->stream), err, err_cap);
            if (M <= 64u && c_nslots <= 8u) {
                if (!is_verify) q4_flush_pending_gdn_commits(be, c_sids, c_nslots);
                q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, is_verify ? 1 : 0, &hb->slot_meta);
                Q4_HIP_CK(hipMemcpyAsync(be->d_slot_meta, &hb->slot_meta, sizeof(Q4SlotExecMeta), hipMemcpyHostToDevice, be->stream), err, err_cap);
            } else {
                q4_flush_pending_gdn_commits(be, c_sids, c_nslots);
            }
            if (need_ple_io && !skip_r1_ple) {
                Q4_HIP_CK(hipMemcpyAsync(be->d_ple_emb, be->h_ple_pinned, (size_t)ple_rows * be->cfg.hidden_size * 2u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            }
        }

        const int is_sparse = (max_pos >= be->cfg.indexer_budget) ? 1 : 0;
        const int can_graph = (!capture_phase && M <= 64u && c_nslots <= 8u
                               && (in->mode != SF_STEP_PREFILL || M == 1u)
                               && (!c_want_logits || M <= be->max_logit_rows));
        Q4Tp2GraphCache *gc = can_graph ? q4_tp2_get_graph_cache(be) : nullptr;
        if (can_graph && gc != nullptr) {
            const uint32_t key_ns = (is_verify && c_nslots >= 3u) ? 8u : c_nslots;
            const uint32_t key_tk = (use_in64 && c_topk > 0u && c_topk <= 64u) ? 1u : c_topk;
            Q4GraphKey key{};
            key.mode = (in->mode == SF_STEP_PREFILL) ? SF_STEP_DECODE : in->mode;
            key.num_slots = key_ns; key.total_tokens = M;
            key.flags = in->flags & Q4_TP2_GRAPH_FLAG_MASK; key.top_k = key_tk;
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
                q4_launch_forward_chunk(be, c_sids, c_pos0, c_rc, key_ns, M, is_verify, is_sparse,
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

        uint32_t copy_out_n = 0u, copy_topk_lr = 0u;
        const uint32_t lr = (is_verify || c_all_logits) ? M : c_nslots;
        const bool use_out64 = (c_want_logits && be->topo.tp_rank == 0u && use_in64
                                && p4->d_out64 != nullptr && lr <= 64u && c_topk <= 64u);
        if (use_out64) {
            const size_t d2h_b = (c_topk > 0u)
                ? (offsetof(Q4Tp2StepOut64, out_top_vals) + (size_t)lr * c_topk * 4u)
                : ((size_t)lr * 4u);
            Q4_HIP_CK(hipMemcpyAsync(p4->h_out64, p4->d_out64, d2h_b, hipMemcpyDeviceToHost, be->stream), err, err_cap);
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
        Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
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
