/*
 * q4_hip_backend.hip — Standalone HIP Model Core Backend for Qwen4-35B-A3B on RDNA4 (gfx1201).
 *
 * Compiles for BOTH TP=1 (`examples/qwen4-35b-hip`) and TP=2 (`examples/qwen4-35b-hip-tp2`
 * with `-DQ4_ENABLE_TP2=1`), wiring single-graph HIP capture & replay, lazy COW slot pool,
 * speculative verify/replay commit, and DFlash2 external drafting.
 */
#include "q4_hip_forward.hpp"
#include "q4_hip_cleanup.hpp"

static uint64_t q4_now_ns(void) {
    using namespace std::chrono;
    return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

extern "C" SfStatus q4_backend_probe_caps(
    uint32_t device_index, SfIsaCaps *out_isa, SfDeviceCaps *out_dev, char *err, size_t err_cap
) {
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess || count <= 0 || (int)device_index >= count) {
        snprintf(err, err_cap, "HIP device %u unavailable (count=%d)", device_index, count);
        return SF_ERR_BACKEND;
    }
    hipDeviceProp_t prop{};
    Q4_HIP_CK(hipGetDeviceProperties(&prop, (int)device_index), err, err_cap);
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(SfIsaCaps); out_isa->abi_version = SF_ABI_VERSION;
    out_isa->backend_kind = SF_BACKEND_HIP; out_isa->arch_id = (uint32_t)(prop.major * 100 + prop.minor);
    out_isa->wave_size = (uint32_t)prop.warpSize;
    out_isa->feature_flags = SF_ISA_FEAT_FP16_MMA | SF_ISA_FEAT_BF16_MMA | SF_ISA_FEAT_INT8_WMMA | SF_ISA_FEAT_WMMA12;
    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(SfDeviceCaps); out_dev->abi_version = SF_ABI_VERSION;
    out_dev->device_index = device_index; out_dev->sm_or_cu_count = (uint32_t)prop.multiProcessorCount;
    out_dev->vram_bytes = (uint64_t)prop.totalGlobalMem; out_dev->l2_bytes = (uint64_t)prop.l2CacheSize;
    out_dev->mem_bw_gbps_x10 = 6300u;
    out_dev->runtime_flags = SF_DEV_FLAG_P2P_SAME_HOST | SF_DEV_FLAG_GRAPHS_SUPPORTED;
    snprintf(out_dev->device_name, sizeof(out_dev->device_name), "%s", prop.name);
    return SF_OK;
}

extern "C" SfStatus q4_backend_create(
    uint32_t device_index, uint32_t max_slots, uint32_t max_seq_len,
    const Q4Topo *topo, const char *core_options_json,
    Q4Backend **out_be, char *err, size_t err_cap
) {
    (void)core_options_json;
    Q4Backend *be = (Q4Backend *)calloc(1u, sizeof(Q4Backend));
    if (be == nullptr) return SF_ERR_OUT_OF_MEMORY;
    be->device_index = device_index;
    be->max_slots = (max_slots > 0u && max_slots <= 8u) ? max_slots : 8u;
    be->max_seq_len = (max_seq_len > 0u) ? max_seq_len : 32768u;
    if (topo != nullptr) be->topo = *topo; else { be->topo.tp_size = 1u; be->topo.pp_size = 1u; be->topo.world_size = 1u; }
    if (be->topo.tp_size <= 1u && be->topo.pp_size <= 1u && be->max_seq_len > (be->max_slots <= 4u ? 65536u : 36864u)) be->max_seq_len = (be->max_slots <= 4u ? 65536u : 36864u);
    q4_config_init_defaults(&be->cfg);
    q4_pp_stage_range_init(&be->cfg, &be->topo, &be->layer_start, &be->layer_end, &be->local_gdn_layers, &be->local_qsa_layers, &be->has_lm_head);
    Q4_HIP_CK(hipSetDevice((int)device_index), err, err_cap);
    Q4_HIP_CK(hipStreamCreateWithFlags(&be->stream, hipStreamNonBlocking), err, err_cap);
    Q4_HIP_CK(hipStreamCreateWithFlags(&be->ple_stream, hipStreamNonBlocking), err, err_cap);
    for (int bi = 0; bi < 2; ++bi) {
        Q4_HIP_CK(hipEventCreateWithFlags(&be->ple_ready_ev[bi], hipEventDisableTiming), err, err_cap);
        Q4_HIP_CK(hipEventCreateWithFlags(&be->ple_use_done[bi], hipEventDisableTiming), err, err_cap);
        Q4_HIP_CK(hipEventCreateWithFlags(&be->chunk_h2d_done[bi], hipEventDisableTiming), err, err_cap);
    }
    const uint32_t tp = (be->topo.tp_size > 1u) ? be->topo.tp_size : 1u;
    be->gdn_k_heads = be->cfg.linear_key_heads / tp; be->gdn_v_heads = be->cfg.linear_value_heads / tp;
    be->gdn_kw = be->gdn_k_heads * 128u; be->gdn_vw = be->gdn_v_heads * 128u;
    be->gdn_conv_ch = 2u * be->gdn_kw + be->gdn_vw;
    be->qsa_q_heads = be->cfg.num_attention_heads / tp; be->qsa_kv_heads = be->cfg.num_key_value_heads / tp;
    be->sh_inter_local = be->cfg.shared_intermediate_size / tp;
    be->vocab_local = be->cfg.vocab_size / tp; be->vocab_start = be->topo.tp_rank * be->vocab_local;
    SfStatus s = q4_tp2_comm_init(&be->comm, be->device_index, &be->topo, (size_t)Q4_PREFILL_CHUNK * 2048u * 2u + 512u * 1024u, err, err_cap);
    if (s == SF_OK) s = q4_pp2_comm_init(&be->pp2, be->device_index, &be->topo, 36u * 1024u * 1024u, err, err_cap);
    if (s != SF_OK) { q4_backend_destroy(be); return s; }
    *out_be = be;
    return SF_OK;
}

extern "C" void q4_backend_destroy(Q4Backend *be) {
    if (be == nullptr) return;
    (void)hipSetDevice((int)be->device_index);
    if (be->stream) (void)hipStreamSynchronize(be->stream);
    if (be->ple_stream) (void)hipStreamSynchronize(be->ple_stream);
    q4_hip_clear_graphs(be); q4_tp2_comm_destroy(&be->comm); q4_pp2_comm_destroy(&be->pp2); q4_hip_free_slots_and_weights(be);
    if (be->h_step_pinned) (void)hipHostFree(be->h_step_pinned);
    for (int bi = 0; bi < 2; ++bi) {
        if (be->h_ple_pinned_buf[bi]) (void)hipHostFree(be->h_ple_pinned_buf[bi]);
        if (be->ple_ready_ev[bi]) (void)hipEventDestroy(be->ple_ready_ev[bi]);
        if (be->ple_use_done[bi]) (void)hipEventDestroy(be->ple_use_done[bi]);
        if (be->chunk_h2d_done[bi]) (void)hipEventDestroy(be->chunk_h2d_done[bi]);
    }
    if (be->ple_stream) (void)hipStreamDestroy(be->ple_stream);
    if (be->stream) (void)hipStreamDestroy(be->stream);
    free(be);
}

extern "C" SfStatus q4_backend_load_weights(
    Q4Backend *be, const char *model_dir, const Q4Config *cfg,
    Q4StIndex *st, int has_real_weights, char *err, size_t err_cap
) {
    be->cfg = *cfg;
    be->has_real_weights = has_real_weights;
    q4_pp_stage_range_init(&be->cfg, &be->topo, &be->layer_start, &be->layer_end, &be->local_gdn_layers, &be->local_qsa_layers, &be->has_lm_head);
    const uint32_t tp = (be->topo.tp_size > 1u) ? be->topo.tp_size : 1u;
    be->vocab_local = be->cfg.vocab_size / tp;
    be->vocab_start = be->topo.tp_rank * be->vocab_local;
    Q4_HIP_CK(hipSetDevice((int)be->device_index), err, err_cap);
    if (!has_real_weights) return SF_OK;

    SfStatus s = q4_hip_load_all_weights(be, model_dir, st, err, err_cap);
    if (s != SF_OK) return s;
    s = q4_hip_alloc_scratch(be, err, err_cap);
    if (s != SF_OK) return s;
#ifdef Q4_ENABLE_TP2
    Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
#endif
    return SF_OK;
}

extern "C" void q4_backend_describe(const Q4Backend *be, SfModelDesc *desc) {
    desc->vocab_size = be->cfg.vocab_size;
    desc->physical_layers = be->cfg.num_layers; desc->execution_steps = be->cfg.num_layers;
    desc->max_seq_len = be->max_seq_len; desc->max_batch_slots = be->max_slots;
    desc->core_cap_flags |= SF_CORE_CAP_DETERMINISTIC | SF_CORE_CAP_SLOT_COW
                          | SF_CORE_CAP_BATCHED_PREFILL | SF_CORE_CAP_LOGITS_TOPK | SF_CORE_CAP_EXT_DRAFTER;
}

extern "C" size_t q4_backend_caps_json(const Q4Backend *be, char *buf, size_t cap) {
    return (size_t)snprintf(
        buf, cap,
        "{\"backend\":\"hip\",\"arch\":\"gfx1201\",\"tp_size\":%u,\"tp_rank\":%u,"
        "\"pp_size\":%u,\"pp_rank\":%u,\"has_real_weights\":%s,\"weight_vram_mib\":%.1f,"
        "\"p2p_ipc\":%s,\"hip_graph\":true,\"dflash2\":true,\"qsa_sparse_indexer\":true}",
        be->topo.tp_size, be->topo.tp_rank, be->topo.pp_size, be->topo.pp_rank,
        be->has_real_weights ? "true" : "false",
        (double)be->weight_vram_bytes / (1024.0 * 1024.0),
        (be->comm.enabled || be->pp2.enabled) ? "true" : "false"
    );
}

extern "C" SfStatus q4_backend_slot_alloc(Q4Backend *be, uint32_t *out_slot_id, char *err, size_t err_cap) {
    for (uint32_t i = 0u; i < be->max_slots; ++i) {
        if (!be->slots[i].in_use) {
            SfStatus s = q4_ensure_slot_buffers(be, &be->slots[i], err, err_cap);
            if (s != SF_OK) return s;
            be->slots[i].in_use = 1u;
            q4_zero_slot_state(be, &be->slots[i]);
            *out_slot_id = i;
            return SF_OK;
        }
    }
    snprintf(err, err_cap, "no free slots (max_slots=%u)", be->max_slots);
    return SF_ERR_NO_FREE_SLOTS;
}

extern "C" SfStatus q4_backend_slot_free(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].in_use = 0u;
    be->slots[slot_id].seq_len = 0u;
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_reset(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    q4_zero_slot_state(be, &be->slots[slot_id]);
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_clone_cow(
    Q4Backend *be, uint32_t src_slot, uint32_t prefix_tokens,
    uint32_t *out_dst_slot, char *err, size_t err_cap
) {
    if (src_slot >= be->max_slots || !be->slots[src_slot].in_use) return SF_ERR_INVALID_SLOT;
    Q4HipSlot *src = &be->slots[src_slot];
    if (prefix_tokens < src->seq_len) {
        snprintf(err, err_cap, "cannot truncate recurrent GDN/PLE state (%u -> %u)", src->seq_len, prefix_tokens);
        return SF_ERR_STATE_NOT_REPLAYABLE;
    }
    uint32_t dst = 0u;
    SfStatus s = q4_backend_slot_alloc(be, &dst, err, err_cap);
    if (s != SF_OK) return s;
    Q4HipSlot *d = &be->slots[dst];
    d->seq_len = src->seq_len;
    memcpy(d->ngram_hist, src->ngram_hist, sizeof(d->ngram_hist));
    if (be->has_real_weights && src->gdn_ssm != nullptr) {
        q4_flush_pending_gdn_commits(be, &src_slot, 1u);
        const size_t ssm_b = (size_t)be->local_gdn_layers * be->gdn_v_heads * 128u * 128u * sizeof(float);
        const size_t conv_b = (size_t)be->local_gdn_layers * 3u * be->gdn_conv_ch * sizeof(uint16_t);
        const size_t idx_r = (size_t)be->local_qsa_layers * Q4_IDX_RAW_RING * 128u * sizeof(uint16_t);
        const uint32_t slen = src->seq_len;
        const uint32_t tap_rows = (slen < Q4_TAP_RING_ROWS) ? slen : Q4_TAP_RING_ROWS;
        const size_t tap_b = (size_t)tap_rows * Q4_DFLASH_TAPS * be->cfg.hidden_size * sizeof(uint16_t);
        Q4_HIP_CK(hipMemcpyAsync(d->gdn_ssm, src->gdn_ssm, ssm_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->gdn_conv, src->gdn_conv, conv_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        if (slen > 0u) {
            const size_t kv_pitch = (size_t)be->max_seq_len * 256u * sizeof(uint16_t);
            const size_t kv_w = (size_t)slen * 256u * sizeof(uint16_t);
            const size_t kv_h = (size_t)be->local_qsa_layers * be->qsa_kv_heads;
            Q4_HIP_CK(hipMemcpy2DAsync(d->qsa_k, kv_pitch, src->qsa_k, kv_pitch, kv_w, kv_h, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpy2DAsync(d->qsa_v, kv_pitch, src->qsa_v, kv_pitch, kv_w, kv_h, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
            const size_t ip_pitch = (size_t)((be->max_seq_len + 3u) / 4u) * 128u * sizeof(uint16_t);
            const size_t ip_w = (size_t)((slen + 3u) / 4u) * 128u * sizeof(uint16_t);
            Q4_HIP_CK(hipMemcpy2DAsync(d->qsa_idx_pooled, ip_pitch, src->qsa_idx_pooled, ip_pitch, ip_w, be->local_qsa_layers, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        }
        Q4_HIP_CK(hipMemcpyAsync(d->qsa_idx_raw, src->qsa_idx_raw, idx_r, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        if (src->ple_tail != nullptr) Q4_HIP_CK(hipMemcpyAsync(d->ple_tail, src->ple_tail, (size_t)9u * 8192u * 2u, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        if (tap_b > 0u && src->tap_ring != nullptr) Q4_HIP_CK(hipMemcpyAsync(d->tap_ring, src->tap_ring, tap_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
    }
    *out_dst_slot = dst;
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_snapshot(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    Q4HipSlot *s = &be->slots[slot_id];
    s->has_snap = 1u; s->snap_len = s->seq_len;
    memcpy(s->snap_ngram_hist, s->ngram_hist, sizeof(s->ngram_hist));
    if (be->has_real_weights && s->gdn_ssm != nullptr) {
        const size_t conv_b = (size_t)be->local_gdn_layers * 3u * be->gdn_conv_ch * sizeof(uint16_t);
        (void)hipMemcpyAsync(s->gdn_conv_snap, s->gdn_conv, conv_b, hipMemcpyDeviceToDevice, be->stream);
        if (s->ple_tail != nullptr) (void)hipMemcpyAsync(s->ple_tail_snap, s->ple_tail, (size_t)9u * 8192u * 2u, hipMemcpyDeviceToDevice, be->stream);
    }
    return SF_OK;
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
        for (uint32_t j = 0u; j < i; ++j) {
            if (slot_ids[j] == sid) return SF_ERR_INVALID_ARG;
        }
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
            /* Defer GDN SSM commit into the next verify step (fused into gdn_recur_meta_verify_kernel!). */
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
        const uint32_t n_seg = be->local_gdn_layers + (be->ple.enabled ? 1u : 0u);
        q4_gdn_conv_ple_commit_batch_kernel<<<dim3(n_seg, (max_u4 + 255u) / 256u, num_slots), 256, 0, be->stream>>>(
            be->d_commit_meta, conv_le_u4, ple_tail_u4, ple_row_u4, Q4_MAX_VERIFY_ROWS, be->local_gdn_layers);
    }
#ifdef Q4_ENABLE_TP2
    q4_flush_pending_gdn_commits(be, slot_ids, num_slots);
#endif
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_rollback(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    if (!be->slots[slot_id].has_snap) return SF_ERR_STATE_NOT_REPLAYABLE;
    uint32_t zero = 0u;
    return q4_backend_slot_commit_batch(be, &slot_id, &zero, 1u);
}

extern "C" SfStatus q4_backend_slot_stats(const Q4Backend *be, SfSlotStats *out_stats) {
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < be->max_slots; ++i) if (be->slots[i].in_use) ++active;
    out_stats->active_slots = active;
    out_stats->free_slots = be->max_slots - active;
    out_stats->kv_pages_used = active * 16u;
    out_stats->kv_pages_total = be->max_slots * 256u;
    out_stats->spilled_slots = 0u;
    return SF_OK;
}

extern "C" SfStatus q4_backend_step(
    Q4Backend *be, const SfStepInput *in, SfStepOutput *out,
    SfStepTelemetry *opt_tel, char *err, size_t err_cap
) {
    const uint64_t t0 = q4_now_ns();
    const int want_topk = (in->flags & SF_STEP_FLAG_RETURN_TOPK) != 0u;
    const int all_rows = (in->flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0u;
    const int no_logits = (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0u;
    const int is_verify = (in->mode == SF_STEP_VERIFY_REPLAY);

    uint32_t needed_out = is_verify ? in->total_tokens : (no_logits ? 0u : in->num_slots);
    if (needed_out > 0u && (out->out_tokens == nullptr || out->out_tokens_cap < needed_out)) return SF_ERR_BUFFER_TOO_SMALL;
    uint32_t topk_rows = want_topk ? ((is_verify || all_rows) ? in->total_tokens : in->num_slots) : 0u;
    if (want_topk && (in->top_k == 0u || !out->out_top_ids || !out->out_top_logits || !out->out_row_lse || out->out_topk_rows_cap < topk_rows)) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    if (want_topk && in->top_k > 64u) { snprintf(err, err_cap, "top_k=%u > 64", in->top_k); return SF_ERR_UNSUPPORTED; }
    if (in->num_slots > 8u) { snprintf(err, err_cap, "num_slots=%u > 8", in->num_slots); return SF_ERR_INVALID_ARG; }
    const uint32_t max_vr = be->has_real_weights ? be->max_logit_rows : 64u;
    if (is_verify && in->total_tokens > max_vr) { snprintf(err, err_cap, "verify total_tokens=%u > %u", in->total_tokens, max_vr); return SF_ERR_INVALID_ARG; }
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        if (is_verify && in->row_counts[b] > Q4_MAX_VERIFY_ROWS) {
            snprintf(err, err_cap, "verify row_counts[%u]=%u exceeds max %u", b, in->row_counts[b], Q4_MAX_VERIFY_ROWS);
            return SF_ERR_INVALID_ARG;
        }
    }
    if (is_verify && !be->warmup_capture_only) {
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t sid = in->slot_ids[b];
            if (!be->slots[sid].has_snap) (void)q4_backend_slot_snapshot(be, sid);
            be->slots[sid].replay_count = in->row_counts[b];
        }
    }

    if (!be->has_real_weights) {
        uint32_t ro = 0u, tr = 0u;
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t rc = in->row_counts[b];
            uint32_t last_tok = 0u;
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t tok = (in->token_ids[ro + r] * 2654435761u + in->pos_offsets[b] + r) % be->cfg.vocab_size;
                last_tok = tok;
                if (is_verify) out->out_tokens[ro + r] = tok;
                if (want_topk && (is_verify || all_rows || r + 1u == rc)) {
                    for (uint32_t k = 0u; k < in->top_k; ++k) {
                        out->out_top_ids[(size_t)tr * in->top_k + k] = (tok + k) % be->cfg.vocab_size;
                        out->out_top_logits[(size_t)tr * in->top_k + k] = 10.0f - (float)k;
                    }
                    out->out_row_lse[tr++] = 10.45f;
                }
            }
            if (!is_verify) {
                be->slots[in->slot_ids[b]].seq_len = in->pos_offsets[b] + rc;
                be->slots[in->slot_ids[b]].prefill_no_logits = (uint8_t)no_logits;
                if (!no_logits) out->out_tokens[b] = last_tok;
            }
            ro += rc;
        }
        if (opt_tel != nullptr) { opt_tel->core_host_ns = q4_now_ns() - t0; opt_tel->total_launches = 1u; }
        return SF_OK;
    }

    Q4_HIP_CK(hipSetDevice((int)be->device_index), err, err_cap);
    uint32_t graphs_replayed = 0u;
    const int capture_phase = ((in->flags & SF_STEP_FLAG_CAPTURE_PHASE) != 0u
                               && opt_tel != nullptr && opt_tel->phases != nullptr);
    uint64_t ph_ns[Q4_PH_COUNT];
    memset(ph_ns, 0, sizeof(ph_ns));

#ifdef Q4_ENABLE_TP2
    const bool can_planar_be = false, allow_split_ple = false;
#else
    const bool can_planar_be = (be->comm.enabled == 0u && !is_verify && be->cfg.hc_count == 4u
        && be->cfg.hidden_size == 2048u && be->w10.arena != nullptr
        && (be->layers[be->layer_start].ahc.w10.dn_f16 != nullptr || be->layers[be->layer_start].ahc.w10.dn_q != nullptr)
        && be->layers[be->layer_start].moe.w10.ready != 0u), allow_split_ple = true;
#endif
    be->ple_async_inflight = 0; be->ple_next.active = 0;

    auto run_chunk = [&](const uint32_t *c_sids, const uint32_t *c_pos0, const uint32_t *c_rc,
                         uint32_t c_nslots, const uint32_t *c_toks, uint32_t M,
                         int c_want_logits, int c_all_logits, uint32_t c_topk,
                         uint32_t *c_out_toks, uint32_t *c_out_tids, float *c_out_tvals, float *c_out_lse,
                         uint32_t buf_idx, int do_sync, const Q4PleNextPrefetch *next_pf) -> SfStatus {
        const uint32_t bi = buf_idx & 1u;
        const bool ple_ready = (be->ple.enabled && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u);
        const bool use_async_ple = (can_planar_be && M > 64u && ple_ready);
        if (be->chunk_h2d_armed[bi]) {
            Q4_HIP_CK(hipEventSynchronize(be->chunk_h2d_done[bi]), err, err_cap);
            be->chunk_h2d_armed[bi] = 0u;
        }
        Q4StepHostBuf *hb = be->h_step_pinned;
        memcpy(hb->tokens[bi], c_toks, (size_t)M * 4u);
        uint32_t max_pos = 0u, ro = 0u;
        for (uint32_t b = 0u; b < c_nslots; ++b) {
            Q4HipSlot *sl = &be->slots[c_sids[b]];
            uint32_t rc = c_rc[b];
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t p = c_pos0[b] + r;
                hb->pos[bi][ro + r] = p;
                hb->rings[bi][ro + r] = sl->tap_ring;
                if (p > max_pos) max_pos = p;
            }
            ro += rc;
        }
        const int is_sparse = (max_pos >= be->cfg.indexer_budget) ? 1 : 0;
        const Q4GraphKey gkey{ in->mode, c_nslots, M, in->flags & (SF_STEP_FLAG_RETURN_TOPK | SF_STEP_FLAG_ALL_ROW_LOGITS | SF_STEP_FLAG_PREFILL_NO_LOGITS), c_topk, (uint8_t)is_sparse, 1u, 0u };
        int g_found = -1, g_slot = -1;
        const int graph_ok = (!capture_phase && M <= 64u && c_nslots <= 8u && (is_verify || M == c_nslots) && (!c_want_logits || M <= be->max_logit_rows));
        const int can_graph = (graph_ok && q4_graph_lookup_or_plan(be, gkey, &g_found, &g_slot)) ? 1 : 0;
        const bool split_ple = (allow_split_ple && can_graph && ple_ready && be->ple.layer_id < be->cfg.num_layers);
        const bool cap_only = (can_graph && be->warmup_capture_only != 0u);
        int split_ple_pending = 0;
        if (cap_only) {
            /* Warmup capture-only: skip host PLE I/O & H2D staging; only capture + instantiate graph. */
        } else if (split_ple) {
            if (be->ple_h2d_armed[0]) {
                Q4_HIP_CK(hipEventSynchronize(be->ple_ready_ev[0]), err, err_cap);
                be->ple_h2d_armed[0] = 0u;
            }
            q4_ple_hash_slots(be, c_sids, c_rc, c_nslots, c_toks, is_verify, hb->ple_ids[0]);
            q4_st_gather_ple_start(be->st_ref, hb->ple_ids[0], M * Q4_NGRAM_HEADS, be->h_ple_pinned);
            split_ple_pending = 1;
        } else {
            SfStatus ps = q4_ple_stage_chunk(be, c_sids, c_rc, c_nslots, c_toks, M, bi, is_verify, use_async_ple, next_pf, err, err_cap);
            if (ps != SF_OK) return ps;
        }

        if (!cap_only) {
            Q4_HIP_CK(hipMemcpyAsync(be->d_token_ids, hb->tokens[bi], (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync(be->d_pos, hb->pos[bi], (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync(be->d_slot_rings, hb->rings[bi], (size_t)M * sizeof(uint16_t *), hipMemcpyHostToDevice, be->stream), err, err_cap);
            if (!do_sync) { Q4_HIP_CK(hipEventRecord(be->chunk_h2d_done[bi], be->stream), err, err_cap); be->chunk_h2d_armed[bi] = 1u; }
            if (M <= 64u && c_nslots <= 8u && (is_verify || M == c_nslots)) {
                if (!is_verify) q4_flush_pending_gdn_commits(be, c_sids, c_nslots);
                q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, is_verify ? 1 : 0, &hb->slot_meta);
                Q4_HIP_CK(hipMemcpyAsync(be->d_slot_meta, &hb->slot_meta, sizeof(Q4SlotExecMeta), hipMemcpyHostToDevice, be->stream), err, err_cap);
            } else { q4_flush_pending_gdn_commits(be, c_sids, c_nslots); }
            if (ple_ready && !use_async_ple && !split_ple) Q4_HIP_CK(hipMemcpyAsync(be->d_ple_emb, be->h_ple_pinned, (size_t)M * be->cfg.hidden_size * 2u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        }
        if (can_graph) {
            Q4GraphEntry *ent = &be->graphs[g_slot];
            if (g_found < 0) {
                if (ent->exec != nullptr) (void)hipGraphExecDestroy(ent->exec);
                if (ent->graph != nullptr) (void)hipGraphDestroy(ent->graph);
                if (ent->exec_b != nullptr) (void)hipGraphExecDestroy(ent->exec_b);
                if (ent->graph_b != nullptr) (void)hipGraphDestroy(ent->graph_b);
                memset(ent, 0, sizeof(*ent));
                Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
                q4_launch_forward_chunk(be, c_sids, c_pos0, c_rc, c_nslots, M, is_verify, is_sparse,
                                        c_want_logits, c_all_logits, c_topk, nullptr, split_ple ? ent : nullptr, be->stream);
                Q4_HIP_CK(hipStreamEndCapture(be->stream, split_ple ? &ent->graph_b : &ent->graph), err, err_cap);
                if (!be->warmup_defer_instantiate) {
                    Q4_HIP_CK(hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0), err, err_cap);
                    if (split_ple) Q4_HIP_CK(hipGraphInstantiate(&ent->exec_b, ent->graph_b, nullptr, nullptr, 0), err, err_cap);
                }
                ent->key = gkey;
            } else {
                graphs_replayed = 1u;
                be->total_graphs_replayed += 1u;
            }
            if (cap_only) return SF_OK;
            Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
            if (ent->exec_b != nullptr) {
                if (split_ple_pending) { q4_st_gather_ple_wait(be->st_ref); split_ple_pending = 0; }
                Q4_HIP_CK(hipMemcpyAsync(be->d_ple_emb, be->h_ple_pinned, (size_t)M * be->cfg.hidden_size * 2u, hipMemcpyHostToDevice, be->stream), err, err_cap);
                Q4_HIP_CK(hipGraphLaunch(ent->exec_b, be->stream), err, err_cap);
            }
        } else {
            q4_launch_forward_chunk(be, c_sids, c_pos0, c_rc, c_nslots, M, is_verify, is_sparse,
                                    c_want_logits, c_all_logits, c_topk,
                                    capture_phase ? ph_ns : nullptr, nullptr, be->stream);
        }

        uint32_t copy_out_n = 0u, copy_topk_rows = 0u;
        if (c_want_logits && be->topo.tp_rank == 0u && be->has_lm_head) {
            uint32_t lr = (is_verify || c_all_logits) ? M : c_nslots;
            if (c_out_toks != nullptr) {
                if (is_verify || !c_all_logits) {
                    Q4_HIP_CK(hipMemcpyAsync(hb->out_tokens, be->d_out_tokens, (size_t)lr * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    copy_out_n = lr;
                } else {
                    for (uint32_t b = 0u, r_off = 0u; b < c_nslots; r_off += c_rc[b++])
                        Q4_HIP_CK(hipMemcpyAsync(hb->out_tokens + b, be->d_out_tokens + r_off + c_rc[b] - 1u, 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                    copy_out_n = c_nslots;
                }
            }
            if (c_topk > 0u) {
                const bool pin_tk = (lr <= 64u && c_topk <= 64u);
                Q4_HIP_CK(hipMemcpyAsync(pin_tk ? hb->out_top_ids : c_out_tids, be->d_out_top_ids, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                Q4_HIP_CK(hipMemcpyAsync(pin_tk ? hb->out_top_vals : c_out_tvals, be->d_out_top_vals, (size_t)lr * c_topk * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                Q4_HIP_CK(hipMemcpyAsync(pin_tk ? hb->out_lse : c_out_lse, be->d_out_lse, (size_t)lr * 4u, hipMemcpyDeviceToHost, be->stream), err, err_cap);
                if (pin_tk) copy_topk_rows = lr;
            }
        }
        if (do_sync || (c_want_logits && be->has_lm_head)) {
            Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
            be->ple_use_armed[0] = be->ple_use_armed[1] = be->ple_h2d_armed[0] = be->ple_h2d_armed[1] = 0u;
            be->chunk_h2d_armed[0] = be->chunk_h2d_armed[1] = 0u;
            if (copy_out_n > 0u && c_out_toks != nullptr) memcpy(c_out_toks, hb->out_tokens, (size_t)copy_out_n * 4u);
            if (copy_topk_rows > 0u) {
                memcpy(c_out_tids, hb->out_top_ids, (size_t)copy_topk_rows * c_topk * 4u);
                memcpy(c_out_tvals, hb->out_top_vals, (size_t)copy_topk_rows * c_topk * 4u);
                memcpy(c_out_lse, hb->out_lse, (size_t)copy_topk_rows * 4u);
            }
        }
        return SF_OK;
    };

    const uint32_t single_cap = (be->pp2.enabled && !is_verify && !all_rows && in->total_tokens >= 1024u)
        ? q4_pp2_microbatch_cap(in->total_tokens) : Q4_PREFILL_CHUNK;
    if (in->total_tokens <= single_cap && ((!all_rows && !is_verify) || in->total_tokens <= be->max_logit_rows)) {
        const int async_chunk = (!be->pp2.enabled && no_logits && !all_rows && !is_verify && !capture_phase
                                 && can_planar_be && in->total_tokens >= 1024u) ? 1 : 0;
        const uint32_t c_bi = (can_planar_be && !all_rows && !is_verify) ? ((be->ple_cur_buf ^ 1u) & 1u) : 0u;
        SfStatus s = run_chunk(
            in->slot_ids, in->pos_offsets, in->row_counts, in->num_slots,
            in->token_ids, in->total_tokens, !no_logits, all_rows,
            want_topk ? in->top_k : 0u,
            out->out_tokens, out->out_top_ids, out->out_top_logits, out->out_row_lse,
            c_bi, async_chunk ? 0 : 1, nullptr
        );
        if (s != SF_OK) { q4_st_gather_ple_wait(be->st_ref); return s; }
    } else {
        uint32_t tok_off = 0u, tk_off = 0u, chunk_idx = 0u;
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            uint32_t sid = in->slot_ids[b], rem = in->row_counts[b], pos = in->pos_offsets[b];
            uint32_t step_max = all_rows ? be->max_logit_rows : (be->pp2.enabled ? q4_pp2_microbatch_cap(rem) : Q4_PREFILL_CHUNK);
            while (rem > 0u) {
                uint32_t take = (!all_rows && !be->pp2.enabled && can_planar_be && chunk_idx == 0u)
                    ? q4_prefill_first_chunk(rem, step_max) : ((rem > step_max) ? step_max : rem);
                uint32_t next_rem = rem - take;
                uint32_t next_take = (next_rem > step_max) ? step_max : next_rem;
                int is_last = (next_rem == 0u), is_final_all = (is_last && (b + 1u == in->num_slots));
                int c_wl = all_rows ? 1 : (is_last && !no_logits);
                Q4PleNextPrefetch npf{};
                if (can_planar_be && !all_rows && next_take > 64u) {
                    npf.toks = in->token_ids + tok_off + take; npf.slot_id = sid;
                    npf.count = next_take; npf.buf_idx = (chunk_idx + 1u) & 1u; npf.active = 1;
                }
                SfStatus s = run_chunk(
                    &sid, &pos, &take, 1u, in->token_ids + tok_off, take,
                    c_wl, all_rows, (want_topk && c_wl) ? in->top_k : 0u,
                    (!no_logits && is_last) ? (out->out_tokens + b) : nullptr,
                    (want_topk && c_wl) ? (out->out_top_ids + (size_t)tk_off * in->top_k) : nullptr,
                    (want_topk && c_wl) ? (out->out_top_logits + (size_t)tk_off * in->top_k) : nullptr,
                    (want_topk && c_wl) ? (out->out_row_lse + tk_off) : nullptr,
                    chunk_idx & 1u, (is_final_all || (c_wl && be->has_lm_head) || !can_planar_be || all_rows || take <= 64u) ? 1 : 0,
                    npf.active ? &npf : nullptr
                );
                if (s != SF_OK) { q4_st_gather_ple_wait(be->st_ref); return s; }
                if (want_topk && c_wl) tk_off += all_rows ? take : 1u;
                tok_off += take; pos += take; rem -= take; chunk_idx += 1u;
            }
        }
    }
    if (be->ple_async_inflight && be->st_ref != nullptr) {
        q4_st_gather_ple_wait(be->st_ref);
        be->ple_async_inflight = 0;
    }
    if (!is_verify) {
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            be->slots[in->slot_ids[b]].seq_len = in->pos_offsets[b] + in->row_counts[b];
            be->slots[in->slot_ids[b]].prefill_no_logits = (uint8_t)no_logits;
        }
    } else {
        for (uint32_t b = 0u; b < in->num_slots; ++b) be->slots[in->slot_ids[b]].prefill_no_logits = 0u;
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
                opt_tel->phases[p].phase_id = p; opt_tel->phases[p].launches = 1u; opt_tel->phases[p].duration_ns = ph_ns[p];
                snprintf(opt_tel->phases[p].name, sizeof(opt_tel->phases[p].name), "%s", Q4_PHASE_NAMES[p]);
            }
            opt_tel->phases_written = nw;
        }
        opt_tel->core_host_ns = q4_now_ns() - t0;
        opt_tel->gpu_step_ns = opt_tel->core_host_ns;
    }
    return SF_OK;
}

#include "q4_hip_warmup.hpp"
