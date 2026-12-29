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

static SfStatus q4_ensure_slot_buffers(Q4Backend *be, Q4HipSlot *s, char *err, size_t err_cap) {
    if (!be->has_real_weights || s->gdn_ssm != nullptr) return SF_OK;
    const size_t ssm_b = (size_t)30u * be->gdn_v_heads * 128u * 128u * sizeof(float);
    const size_t conv_b = (size_t)30u * 3u * be->gdn_conv_ch * sizeof(uint16_t);
    const size_t kv_b = (size_t)10u * be->qsa_kv_heads * be->max_seq_len * 256u * sizeof(uint16_t);
    const size_t idx_r = (size_t)10u * Q4_PREFILL_CHUNK * 128u * sizeof(uint16_t);
    const size_t idx_p = (size_t)10u * ((be->max_seq_len + 3u) / 4u) * 128u * sizeof(uint16_t);
    const size_t ple_b = (size_t)9u * 8192u * sizeof(uint16_t);
    const size_t tap_b = (size_t)Q4_TAP_RING_ROWS * Q4_DFLASH_TAPS * be->cfg.hidden_size * sizeof(uint16_t);

    const size_t qkv_rep_b = (size_t)30u * Q4_MAX_VERIFY_ROWS * (be->gdn_kw + be->gdn_vw + 2u * be->gdn_v_heads) * sizeof(float);
    Q4_HIP_CK(hipMalloc((void **)&s->gdn_ssm, ssm_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->gdn_conv, conv_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->gdn_conv_snap, conv_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->gdn_qkv_replay, qkv_rep_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->gdn_conv_replay, conv_b * Q4_MAX_VERIFY_ROWS), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->qsa_k, kv_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->qsa_v, kv_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->qsa_idx_raw, idx_r), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->qsa_idx_pooled, idx_p), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->ple_tail, ple_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->ple_tail_snap, ple_b), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->ple_tail_replay, (size_t)(Q4_MAX_VERIFY_ROWS + 9u) * 8192u * 2u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&s->tap_ring, tap_b), err, err_cap);
    return SF_OK;
}

static void q4_zero_slot_state(Q4Backend *be, Q4HipSlot *s) {
    s->seq_len = 0u;
    s->has_snap = 0u;
    s->snap_len = 0u;
    s->pooled_blocks = 0u;
    s->replay_count = 0u;
    s->tap_written = 0u;
    for (uint32_t i = 0u; i < Q4_NGRAM_CTX; ++i) s->ngram_hist[i] = be->cfg.ple.eos_token_id;
    if (s->gdn_ssm == nullptr) return;
    const size_t ssm_b = (size_t)30u * be->gdn_v_heads * 128u * 128u * sizeof(float);
    const size_t conv_b = (size_t)30u * 3u * be->gdn_conv_ch * sizeof(uint16_t);
    (void)hipMemsetAsync(s->gdn_ssm, 0, ssm_b, be->stream);
    (void)hipMemsetAsync(s->gdn_conv, 0, conv_b, be->stream);
    (void)hipMemsetAsync(s->ple_tail, 0, (size_t)9u * 8192u * 2u, be->stream);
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
    out_isa->backend_kind = SF_BACKEND_HIP;
    out_isa->arch_id = (uint32_t)(prop.major * 100 + prop.minor);
    out_isa->arch_variant = 0u;
    out_isa->wave_size = (uint32_t)prop.warpSize;
    out_isa->feature_flags = SF_ISA_FEAT_FP16_MMA | SF_ISA_FEAT_BF16_MMA
                           | SF_ISA_FEAT_INT8_WMMA | SF_ISA_FEAT_WMMA12;

    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = (uint32_t)prop.multiProcessorCount;
    out_dev->vram_bytes = (uint64_t)prop.totalGlobalMem;
    out_dev->l2_bytes = (uint64_t)prop.l2CacheSize;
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
    be->max_slots = (max_slots > 0u && max_slots <= Q4_MAX_SLOTS) ? max_slots : 8u;
    be->max_seq_len = (max_seq_len > 0u) ? max_seq_len : 32768u;
    if (topo != nullptr) be->topo = *topo; else { be->topo.tp_size = 1u; be->topo.world_size = 1u; }
    if (be->topo.tp_size <= 1u && be->max_seq_len > 36864u) be->max_seq_len = 36864u;
    q4_config_init_defaults(&be->cfg);
    Q4_HIP_CK(hipSetDevice((int)device_index), err, err_cap);
    Q4_HIP_CK(hipStreamCreateWithFlags(&be->stream, hipStreamNonBlocking), err, err_cap);
    const uint32_t tp = (be->topo.tp_size > 1u) ? be->topo.tp_size : 1u;
    be->gdn_k_heads = be->cfg.linear_key_heads / tp; be->gdn_v_heads = be->cfg.linear_value_heads / tp;
    be->gdn_kw = be->gdn_k_heads * 128u; be->gdn_vw = be->gdn_v_heads * 128u;
    be->gdn_conv_ch = 2u * be->gdn_kw + be->gdn_vw;
    be->qsa_q_heads = be->cfg.num_attention_heads / tp; be->qsa_kv_heads = be->cfg.num_key_value_heads / tp;
    be->sh_inter_local = be->cfg.shared_intermediate_size / tp;
    be->vocab_local = be->cfg.vocab_size / tp; be->vocab_start = be->topo.tp_rank * be->vocab_local;
    be->has_lm_head = 1;
    SfStatus s = q4_tp2_comm_init(&be->comm, &be->topo, (size_t)Q4_PREFILL_CHUNK * 2048u * 4u, err, err_cap);
    if (s != SF_OK) { q4_backend_destroy(be); return s; }
    *out_be = be;
    return SF_OK;
}

extern "C" void q4_backend_destroy(Q4Backend *be) {
    if (be == nullptr) return;
    (void)hipSetDevice((int)be->device_index);
    q4_hip_clear_graphs(be);
    q4_tp2_comm_destroy(&be->comm);
    q4_hip_free_slots_and_weights(be);
    if (be->h_step_pinned) (void)hipHostFree(be->h_step_pinned);
    if (be->h_ple_pinned) (void)hipHostFree(be->h_ple_pinned);
    if (be->stream) (void)hipStreamDestroy(be->stream);
    free(be);
}

extern "C" SfStatus q4_backend_load_weights(
    Q4Backend *be, const char *model_dir, const Q4Config *cfg,
    Q4StIndex *st, int has_real_weights, char *err, size_t err_cap
) {
    be->cfg = *cfg;
    be->has_real_weights = has_real_weights;
    const uint32_t tp = (be->topo.tp_size > 1u) ? be->topo.tp_size : 1u;
    be->vocab_local = be->cfg.vocab_size / tp;
    be->vocab_start = be->topo.tp_rank * be->vocab_local;
    Q4_HIP_CK(hipSetDevice((int)be->device_index), err, err_cap);
    if (!has_real_weights) return SF_OK;

    SfStatus s = q4_hip_load_all_weights(be, model_dir, st, err, err_cap);
    if (s != SF_OK) return s;
    s = q4_hip_alloc_scratch(be, err, err_cap);
    if (s != SF_OK) return s;
    Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
    return SF_OK;
}

extern "C" void q4_backend_describe(const Q4Backend *be, SfModelDesc *desc) {
    desc->vocab_size = be->cfg.vocab_size;
    desc->physical_layers = be->cfg.num_layers;
    desc->execution_steps = be->cfg.num_layers;
    desc->max_seq_len = be->max_seq_len;
    desc->max_batch_slots = be->max_slots;
    desc->core_cap_flags |= SF_CORE_CAP_DETERMINISTIC
                          | SF_CORE_CAP_SLOT_COW
                          | SF_CORE_CAP_BATCHED_PREFILL
                          | SF_CORE_CAP_LOGITS_TOPK
                          | SF_CORE_CAP_EXT_DRAFTER;
}

extern "C" size_t q4_backend_caps_json(const Q4Backend *be, char *buf, size_t cap) {
    return (size_t)snprintf(
        buf, cap,
        "{\"backend\":\"hip\",\"arch\":\"gfx1201\",\"tp_size\":%u,\"tp_rank\":%u,"
        "\"has_real_weights\":%s,\"weight_vram_mib\":%.1f,\"p2p_ipc\":%s,"
        "\"hip_graph\":true,\"dflash2\":true,\"qsa_sparse_indexer\":true}",
        be->topo.tp_size, be->topo.tp_rank,
        be->has_real_weights ? "true" : "false",
        (double)be->weight_vram_bytes / (1024.0 * 1024.0),
        be->comm.enabled ? "true" : "false"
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
        const size_t ssm_b = (size_t)30u * be->gdn_v_heads * 128u * 128u * sizeof(float);
        const size_t conv_b = (size_t)30u * 3u * be->gdn_conv_ch * sizeof(uint16_t);
        const size_t kv_b = (size_t)10u * be->qsa_kv_heads * be->max_seq_len * 256u * sizeof(uint16_t);
        const size_t idx_r = (size_t)10u * Q4_PREFILL_CHUNK * 128u * sizeof(uint16_t);
        const size_t idx_p = (size_t)10u * ((be->max_seq_len + 3u) / 4u) * 128u * sizeof(uint16_t);
        const size_t tap_b = (size_t)Q4_TAP_RING_ROWS * Q4_DFLASH_TAPS * be->cfg.hidden_size * sizeof(uint16_t);
        Q4_HIP_CK(hipMemcpyAsync(d->gdn_ssm, src->gdn_ssm, ssm_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->gdn_conv, src->gdn_conv, conv_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->qsa_k, src->qsa_k, kv_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->qsa_v, src->qsa_v, kv_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->qsa_idx_raw, src->qsa_idx_raw, idx_r, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->qsa_idx_pooled, src->qsa_idx_pooled, idx_p, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->ple_tail, src->ple_tail, (size_t)9u * 8192u * 2u, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d->tap_ring, src->tap_ring, tap_b, hipMemcpyDeviceToDevice, be->stream), err, err_cap);
    }
    *out_dst_slot = dst;
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_snapshot(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    Q4HipSlot *s = &be->slots[slot_id];
    s->has_snap = 1u;
    s->snap_len = s->seq_len;
    memcpy(s->snap_ngram_hist, s->ngram_hist, sizeof(s->ngram_hist));
    if (be->has_real_weights && s->gdn_ssm != nullptr) {
        const size_t conv_b = (size_t)30u * 3u * be->gdn_conv_ch * sizeof(uint16_t);
        (void)hipMemcpyAsync(s->gdn_conv_snap, s->gdn_conv, conv_b, hipMemcpyDeviceToDevice, be->stream);
        (void)hipMemcpyAsync(s->ple_tail_snap, s->ple_tail, (size_t)9u * 8192u * 2u, hipMemcpyDeviceToDevice, be->stream);
    }
    return SF_OK;
}

extern "C" SfStatus q4_backend_slot_commit_batch(
    Q4Backend *be, const uint32_t *slot_ids, const uint32_t *accepted_tokens, uint32_t num_slots
) {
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
    int any_acc = 0, any_conv_ple = 0;
    Q4SlotCommitMeta *cm = (be->h_step_pinned != nullptr) ? &be->h_step_pinned->commit_meta : nullptr;
    if (cm != nullptr) cm->num_slots = num_slots;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        Q4HipSlot *s = &be->slots[slot_ids[i]];
        uint32_t acc = accepted_tokens[i];
        if (cm != nullptr && i < 8u) {
            cm->acc[i] = acc;
            cm->replay_cnt[i] = s->replay_count;
            cm->has_snap[i] = s->has_snap;
            cm->gdn_ssm[i] = s->gdn_ssm;
            cm->gdn_qkv_rep[i] = s->gdn_qkv_replay;
            cm->gdn_conv[i] = s->gdn_conv;
            cm->gdn_conv_snap[i] = s->gdn_conv_snap;
            cm->gdn_conv_rep[i] = s->gdn_conv_replay;
            cm->ple_tail[i] = s->ple_tail;
            cm->ple_tail_snap[i] = s->ple_tail_snap;
            cm->ple_tail_rep[i] = s->ple_tail_replay;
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
            any_acc = 1;
            if (acc < s->replay_count) any_conv_ple = 1;
        }
        s->has_snap = 0u;
        s->replay_count = 0u;
    }
    if (be->has_real_weights && num_slots > 0u && num_slots <= 8u && cm != nullptr && (any_acc || any_conv_ple)) {
        (void)hipMemcpyAsync(be->d_commit_meta, cm, sizeof(Q4SlotCommitMeta), hipMemcpyHostToDevice, be->stream);
        if (any_acc) {
            q4_gdn_commit_batch_kernel<<<dim3(16u, be->gdn_v_heads, 30u * num_slots), 128, 0, be->stream>>>(
                be->d_commit_meta, be->gdn_k_heads, be->gdn_v_heads, Q4_MAX_VERIFY_ROWS);
        }
        if (any_conv_ple) {
            const uint32_t conv_le_u4 = (3u * be->gdn_conv_ch) >> 3u;
            const uint32_t ple_row_u4 = 8192u >> 3u;
            const uint32_t ple_tail_u4 = 9u * ple_row_u4;
            const uint32_t max_u4 = (conv_le_u4 > ple_tail_u4) ? conv_le_u4 : ple_tail_u4;
            q4_gdn_conv_ple_commit_batch_kernel<<<dim3(31u, (max_u4 + 255u) / 256u, num_slots), 256, 0, be->stream>>>(
                be->d_commit_meta, conv_le_u4, ple_tail_u4, ple_row_u4, Q4_MAX_VERIFY_ROWS);
        }
    }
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
    if (needed_out > 0u && (out->out_tokens == nullptr || out->out_tokens_cap < needed_out)) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    uint32_t topk_rows = want_topk ? ((is_verify || all_rows) ? in->total_tokens : in->num_slots) : 0u;
    if (want_topk && (in->top_k == 0u || out->out_top_ids == nullptr
                      || out->out_top_logits == nullptr || out->out_row_lse == nullptr
                      || out->out_topk_rows_cap < topk_rows)) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }

    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        if (is_verify) {
            if (!be->slots[sid].has_snap) (void)q4_backend_slot_snapshot(be, sid);
            be->slots[sid].replay_count = (in->row_counts[b] <= Q4_MAX_VERIFY_ROWS)
                ? in->row_counts[b] : Q4_MAX_VERIFY_ROWS;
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

    auto run_chunk = [&](const uint32_t *c_sids, const uint32_t *c_pos0, const uint32_t *c_rc,
                         uint32_t c_nslots, const uint32_t *c_toks, uint32_t M,
                         int c_want_logits, int c_all_logits, uint32_t c_topk,
                         uint32_t *c_out_toks, uint32_t *c_out_tids, float *c_out_tvals, float *c_out_lse) -> SfStatus {
        Q4StepHostBuf *hb = be->h_step_pinned;
        memcpy(hb->tokens, c_toks, (size_t)M * 4u);
        uint32_t max_pos = 0u;
        uint32_t ro = 0u;
        for (uint32_t b = 0u; b < c_nslots; ++b) {
            Q4HipSlot *sl = &be->slots[c_sids[b]];
            uint32_t rc = c_rc[b];
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t p = c_pos0[b] + r;
                hb->pos[ro + r] = p;
                hb->rings[ro + r] = sl->tap_ring;
                if (p > max_pos) max_pos = p;
            }
            if (be->ple.enabled && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u) {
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
                q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids, rc * Q4_NGRAM_HEADS,
                                      be->h_ple_pinned + (size_t)ro * be->cfg.hidden_size);
            }
            ro += rc;
        }

        Q4_HIP_CK(hipMemcpyAsync(be->d_token_ids, hb->tokens, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(be->d_pos, hb->pos, (size_t)M * 4u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(be->d_slot_rings, hb->rings, (size_t)M * sizeof(uint16_t *), hipMemcpyHostToDevice, be->stream), err, err_cap);
        if (M <= 64u && c_nslots <= 8u) {
            q4_pack_slot_exec_meta(be, c_sids, c_rc, c_nslots, &hb->slot_meta);
            Q4_HIP_CK(hipMemcpyAsync(be->d_slot_meta, &hb->slot_meta, sizeof(Q4SlotExecMeta), hipMemcpyHostToDevice, be->stream), err, err_cap);
        }
        if (be->ple.enabled && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u) {
            Q4_HIP_CK(hipMemcpyAsync(be->d_ple_emb, be->h_ple_pinned, (size_t)M * be->cfg.hidden_size * 2u, hipMemcpyHostToDevice, be->stream), err, err_cap);
        }

        const int is_sparse = (max_pos >= be->cfg.indexer_budget) ? 1 : 0;
        const int can_graph = (!capture_phase && M <= 64u && c_nslots <= 8u && (!c_want_logits || M <= be->max_logit_rows));

        if (can_graph) {
            Q4GraphKey key{};
            key.mode = in->mode;
            key.num_slots = c_nslots;
            key.total_tokens = M;
            key.flags = in->flags;
            key.top_k = c_topk;
            key.is_sparse = (uint8_t)is_sparse;
            key.valid = 1u;
            int found = -1, free_idx = -1;
            for (uint32_t g = 0u; g < Q4_GRAPH_CACHE_CAP; ++g) {
                if (be->graphs[g].key.valid && memcmp(&be->graphs[g].key, &key, sizeof(key)) == 0) {
                    found = (int)g;
                    break;
                }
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

    if (in->total_tokens <= Q4_PREFILL_CHUNK && (!all_rows || in->total_tokens <= be->max_logit_rows)) {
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
            uint32_t sid = in->slot_ids[b];
            uint32_t rem = in->row_counts[b];
            uint32_t pos = in->pos_offsets[b];
            uint32_t step_max = all_rows ? be->max_logit_rows : Q4_PREFILL_CHUNK;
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
                tok_off += take;
                pos += take;
                rem -= take;
            }
        }
    }

    if (!is_verify) {
        for (uint32_t b = 0u; b < in->num_slots; ++b) {
            be->slots[in->slot_ids[b]].seq_len = in->pos_offsets[b] + in->row_counts[b];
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
                opt_tel->phases[p].phase_id = p;
                opt_tel->phases[p].launches = 1u;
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
