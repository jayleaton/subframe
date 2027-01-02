/*
 * q4_cpu_smoke.c — Deterministic CPU-only smoke backend (`BACKEND=cpu`)
 * for CI ABI verification (`make examples-check`, `subframe check-abi`, `kl-eval`)
 * on hosts without ROCm / HIP GPUs.
 */
#include "q4_types.h"
#include "sf_arena.h"
#include "sf_hip_comm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Q4CpuSlot {
    uint8_t  in_use;
    uint8_t  has_snap;
    uint32_t seq_len;
    uint32_t snap_len;
    uint64_t state_hash;
    uint64_t snap_hash;
    uint64_t replay_hashes[Q4_MAX_DRAFT_WIDTH + 1u];
    uint32_t replay_count;
} Q4CpuSlot;

struct Q4Backend {
    uint32_t  device_index;
    uint32_t  max_slots;
    uint32_t  max_seq_len;
    uint32_t  vocab_size;
    Q4Topo    topo;
    Q4Config  cfg;
    Q4CpuSlot slots[Q4_MAX_SLOTS];
    SfHipPeerSlotsDesc peer_desc;
    SfHipPpStageRingDesc pp_desc;
};

struct Q4DrafterBe {
    uint32_t max_width;
    uint64_t slot_ctx[Q4_MAX_SLOTS];
};

static uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

static uint32_t predict_from_hash(uint64_t h, uint32_t vocab) {
    if (vocab == 0u) return 0u;
    return (uint32_t)(mix64(h ^ 0xA5A5A5A5ull) % (uint64_t)vocab);
}

static void fill_topk(
    uint64_t h,
    uint32_t vocab,
    uint32_t top_k,
    uint32_t *out_ids,
    float *out_logits,
    float *out_lse
) {
    uint32_t best = predict_from_hash(h, vocab);
    double sum_exp = 0.0;
    const float max_logit = 6.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t tok = (best + k) % vocab;
        float logit = max_logit - 0.5f * (float)k;
        out_ids[k] = tok;
        out_logits[k] = logit;
        sum_exp += exp((double)(logit - max_logit));
    }
    /* Account for remaining vocabulary with baseline logit = -4.0f. */
    if (vocab > top_k) {
        sum_exp += (double)(vocab - top_k) * exp((double)(-4.0f - max_logit));
    }
    *out_lse = (float)((double)max_logit + log(sum_exp));
}

SfStatus q4_backend_probe_caps(
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev,
    char *err,
    size_t err_cap
) {
    (void)err;
    (void)err_cap;
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(SfIsaCaps);
    out_isa->abi_version = SF_ABI_VERSION;
    out_isa->backend_kind = SF_BACKEND_CPU_MOCK;
    out_isa->arch_id = 0u;
    out_isa->wave_size = 32u;

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(SfDeviceCaps);
    out_dev->abi_version = SF_ABI_VERSION;
    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = 1u;
    out_dev->vram_bytes = 32ull * 1024ull * 1024ull * 1024ull;
    out_dev->l2_bytes = 8ull * 1024ull * 1024ull;
    out_dev->mem_bw_gbps_x10 = 6300u;
    out_dev->runtime_flags = SF_DEV_FLAG_P2P_SAME_HOST;
#ifdef Q4_ENABLE_TP2
    snprintf(out_dev->device_name, sizeof(out_dev->device_name), "qwen4-35b-hip-tp2-cpu-smoke");
#else
    snprintf(out_dev->device_name, sizeof(out_dev->device_name), "qwen4-35b-hip-cpu-smoke");
#endif
    return SF_OK;
}

SfStatus q4_backend_create(
    uint32_t device_index,
    uint32_t max_slots,
    uint32_t max_seq_len,
    const Q4Topo *topo,
    const char *core_options_json,
    Q4Backend **out_be,
    char *err,
    size_t err_cap
) {
    (void)core_options_json;
    (void)err;
    (void)err_cap;
    Q4Backend *be = (Q4Backend *)calloc(1u, sizeof(Q4Backend));
    if (be == NULL) return SF_ERR_OUT_OF_MEMORY;
    be->device_index = device_index;
    be->max_slots = (max_slots > Q4_MAX_SLOTS) ? Q4_MAX_SLOTS : max_slots;
    be->max_seq_len = max_seq_len;
    be->vocab_size = 248320u;
    if (topo != NULL) be->topo = *topo;
    else { be->topo.tp_size = 1u; be->topo.pp_size = 1u; be->topo.world_size = 1u; }
    q4_config_init_defaults(&be->cfg);
    (void)sf_hip_peer_slots_init(&be->peer_desc, be->topo.tp_size, be->topo.tp_rank,
                                 be->topo.comm_transport, 32768ull);
    if (be->topo.pp_size > 1u) {
        uint32_t prev_r = (be->topo.pp_rank > 0u) ? (be->topo.pp_rank - 1u) : SF_HIP_PP_NO_PEER;
        uint32_t next_r = (be->topo.pp_rank + 1u < be->topo.pp_size) ? (be->topo.pp_rank + 1u) : SF_HIP_PP_NO_PEER;
        (void)sf_hip_pp_stage_ring_init(&be->pp_desc, be->topo.pp_size, be->topo.pp_rank,
                                        prev_r, next_r, be->topo.comm_transport, 2u, 36ull * 1024ull * 1024ull);
    }
    *out_be = be;
    return SF_OK;
}

void q4_backend_destroy(Q4Backend *be) {
    free(be);
}

SfStatus q4_backend_load_weights(
    Q4Backend *be,
    const char *model_dir,
    const Q4Config *cfg,
    Q4StIndex *st,
    int has_real_weights,
    char *err,
    size_t err_cap
) {
    (void)model_dir;
    (void)st;
    (void)has_real_weights;
    (void)err;
    (void)err_cap;
    if (cfg != NULL) {
        be->cfg = *cfg;
        be->vocab_size = cfg->vocab_size;
    }
    return SF_OK;
}

void q4_backend_describe(const Q4Backend *be, SfModelDesc *desc) {
    desc->vocab_size = be->vocab_size;
    desc->weights_bytes = (be->topo.tp_size == 2u || be->topo.pp_size == 2u)
        ? (10ull * 1024ull * 1024ull * 1024ull)
        : (19ull * 1024ull * 1024ull * 1024ull);
    desc->kv_pool_bytes = 256ull * 1024ull * 1024ull;
    desc->recurrent_pool_bytes = 64ull * 1024ull * 1024ull;
    desc->scratch_arena_bytes = 64ull * 1024ull * 1024ull;
}

size_t q4_backend_caps_json(const Q4Backend *be, char *buf, size_t cap) {
    int n = snprintf(
        buf, cap,
        "{\"backend\":\"cpu_smoke\",\"tp_size\":%u,\"tp_rank\":%u,\"pp_size\":%u,\"pp_rank\":%u,"
        "\"drafter\":\"dflash2\",\"quant\":\"exl3\",\"arch\":\"gfx1201\"}",
        be->topo.tp_size, be->topo.tp_rank, be->topo.pp_size, be->topo.pp_rank
    );
    return (n > 0) ? (size_t)n : 0u;
}

SfStatus q4_backend_slot_alloc(Q4Backend *be, uint32_t *out_slot_id, char *err, size_t err_cap) {
    (void)err;
    (void)err_cap;
    for (uint32_t i = 0u; i < be->max_slots; ++i) {
        if (!be->slots[i].in_use) {
            memset(&be->slots[i], 0, sizeof(be->slots[i]));
            be->slots[i].in_use = 1u;
            *out_slot_id = i;
            return SF_OK;
        }
    }
    return SF_ERR_NO_FREE_SLOTS;
}

SfStatus q4_backend_slot_free(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    memset(&be->slots[slot_id], 0, sizeof(be->slots[slot_id]));
    return SF_OK;
}

SfStatus q4_backend_slot_reset(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    memset(&be->slots[slot_id], 0, sizeof(be->slots[slot_id]));
    be->slots[slot_id].in_use = 1u;
    return SF_OK;
}

SfStatus q4_backend_slot_clone_cow(
    Q4Backend *be, uint32_t src_slot, uint32_t prefix_tokens,
    uint32_t *out_dst_slot, char *err, size_t err_cap
) {
    if (src_slot >= be->max_slots || !be->slots[src_slot].in_use) return SF_ERR_INVALID_SLOT;
    SfStatus st = q4_backend_slot_alloc(be, out_dst_slot, err, err_cap);
    if (st != SF_OK) return st;
    be->slots[*out_dst_slot] = be->slots[src_slot];
    be->slots[*out_dst_slot].in_use = 1u;
    if (prefix_tokens < be->slots[*out_dst_slot].seq_len) {
        be->slots[*out_dst_slot].seq_len = prefix_tokens;
    }
    return SF_OK;
}

SfStatus q4_backend_slot_snapshot(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].has_snap = 1u;
    be->slots[slot_id].snap_len = be->slots[slot_id].seq_len;
    be->slots[slot_id].snap_hash = be->slots[slot_id].state_hash;
    return SF_OK;
}

SfStatus q4_backend_slot_commit_batch(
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
    for (uint32_t i = 0u; i < num_slots; ++i) {
        Q4CpuSlot *s = &be->slots[slot_ids[i]];
        uint32_t acc = accepted_tokens[i];
        if (acc == 0u) {
            if (s->has_snap) {
                s->seq_len = s->snap_len;
                s->state_hash = s->snap_hash;
            }
        } else {
            uint32_t idx = (acc <= s->replay_count) ? (acc - 1u) : (s->replay_count - 1u);
            if (s->replay_count > 0u) s->state_hash = s->replay_hashes[idx];
            s->seq_len = s->snap_len + acc;
        }
        s->has_snap = 0u;
        s->replay_count = 0u;
    }
    return SF_OK;
}

SfStatus q4_backend_slot_rollback(Q4Backend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || !be->slots[slot_id].in_use) return SF_ERR_INVALID_SLOT;
    Q4CpuSlot *s = &be->slots[slot_id];
    if (!s->has_snap) return SF_ERR_STATE_NOT_REPLAYABLE;
    s->seq_len = s->snap_len;
    s->state_hash = s->snap_hash;
    s->has_snap = 0u;
    s->replay_count = 0u;
    return SF_OK;
}

SfStatus q4_backend_slot_stats(const Q4Backend *be, SfSlotStats *out_stats) {
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < be->max_slots; ++i) {
        if (be->slots[i].in_use) ++active;
    }
    out_stats->active_slots = active;
    out_stats->free_slots = be->max_slots - active;
    out_stats->kv_pages_used = active * 4u;
    out_stats->kv_pages_total = be->max_slots * 64u;
    out_stats->spilled_slots = 0u;
    return SF_OK;
}

SfStatus q4_backend_step(
    Q4Backend *be, const SfStepInput *in, SfStepOutput *out,
    SfStepTelemetry *opt_tel, char *err, size_t err_cap
) {
    (void)err;
    (void)err_cap;
    const int want_topk = (in->flags & SF_STEP_FLAG_RETURN_TOPK) != 0u;
    const int all_rows = (in->flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0u;
    const int no_logits = (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0u;
    const int is_verify = (in->mode == SF_STEP_VERIFY_REPLAY);

    uint32_t needed_out = is_verify ? in->total_tokens : (no_logits ? 0u : in->num_slots);
    if (needed_out > 0u && (out->out_tokens == NULL || out->out_tokens_cap < needed_out)) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    uint32_t topk_rows = 0u;
    if (want_topk) {
        topk_rows = (is_verify || all_rows) ? in->total_tokens : in->num_slots;
        if (in->top_k == 0u || out->out_top_ids == NULL || out->out_top_logits == NULL
            || out->out_row_lse == NULL || out->out_topk_rows_cap < topk_rows) {
            return SF_ERR_BUFFER_TOO_SMALL;
        }
    }

    uint32_t tok_off = 0u;
    uint32_t topk_row = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        Q4CpuSlot *s = &be->slots[sid];
        uint32_t rc = in->row_counts[b];
        if (is_verify) {
            s->has_snap = 1u;
            s->snap_len = s->seq_len;
            s->snap_hash = s->state_hash;
            s->replay_count = (rc <= Q4_MAX_DRAFT_WIDTH + 1u) ? rc : (Q4_MAX_DRAFT_WIDTH + 1u);
        }
        uint64_t h = s->state_hash;
        for (uint32_t r = 0u; r < rc; ++r) {
            uint32_t tok = in->token_ids[tok_off + r];
            uint32_t pos = in->pos_offsets[b] + r;
            h = mix64(h ^ ((uint64_t)tok << 17u) ^ (uint64_t)pos);
            uint32_t pred = predict_from_hash(h, be->vocab_size);
            if (is_verify) {
                if (r < s->replay_count) s->replay_hashes[r] = h;
                out->out_tokens[tok_off + r] = pred;
            }
            if (want_topk && (is_verify || all_rows || (r + 1u == rc))) {
                fill_topk(h, be->vocab_size, in->top_k,
                          out->out_top_ids + (size_t)topk_row * in->top_k,
                          out->out_top_logits + (size_t)topk_row * in->top_k,
                          &out->out_row_lse[topk_row]);
                ++topk_row;
            }
        }
        if (!is_verify) {
            s->state_hash = h;
            s->seq_len = in->pos_offsets[b] + rc;
            if (!no_logits) out->out_tokens[b] = predict_from_hash(h, be->vocab_size);
        }
        tok_off += rc;
    }

    if (opt_tel != NULL) {
        opt_tel->graphs_replayed = 0u;
        opt_tel->total_launches = 1u;
        opt_tel->kv_pages_used = in->num_slots;
        opt_tel->phases_written = 0u;
        opt_tel->core_host_ns = 1000ull;
        opt_tel->gpu_step_ns = 0ull;
    }
    return SF_OK;
}

SfStatus q4_backend_draft_load(
    Q4Backend *be, const SfDraftLoadParams *params,
    Q4DrafterBe **out_dr, SfDrafterDesc *out_desc, char *err, size_t err_cap
) {
    (void)be;
    (void)err;
    (void)err_cap;
    Q4DrafterBe *dr = (Q4DrafterBe *)calloc(1u, sizeof(Q4DrafterBe));
    if (dr == NULL) return SF_ERR_OUT_OF_MEMORY;
    dr->max_width = (params->max_draft_width > 0u && params->max_draft_width <= 7u)
        ? params->max_draft_width : 7u;
    out_desc->max_draft_width = dr->max_width;
    out_desc->step1_width = dr->max_width;
    out_desc->est_draft_us = 250u;
    out_desc->drafter_flags = SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
                            | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT;
    *out_dr = dr;
    return SF_OK;
}

void q4_backend_draft_destroy(Q4Backend *be, Q4DrafterBe *dr) {
    (void)be;
    free(dr);
}

SfStatus q4_backend_draft_reset_slot(Q4Backend *be, Q4DrafterBe *dr, uint32_t slot_id) {
    if (slot_id >= be->max_slots) return SF_ERR_INVALID_SLOT;
    dr->slot_ctx[slot_id] = 0ull;
    return SF_OK;
}

SfStatus q4_backend_draft_clone_slot(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_tokens
) {
    (void)prefix_tokens;
    if (src_slot >= be->max_slots || dst_slot >= be->max_slots) return SF_ERR_INVALID_SLOT;
    dr->slot_ctx[dst_slot] = dr->slot_ctx[src_slot];
    return SF_OK;
}

SfStatus q4_backend_draft_absorb(
    Q4Backend *be, Q4DrafterBe *dr, const uint32_t *slot_ids,
    const uint32_t *accepted_counts, uint32_t num_slots, char *err, size_t err_cap
) {
    (void)err;
    (void)err_cap;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        dr->slot_ctx[sid] = mix64(dr->slot_ctx[sid] ^ be->slots[sid].state_hash ^ accepted_counts[i]);
    }
    return SF_OK;
}

SfStatus q4_backend_draft_propose(
    Q4Backend *be, Q4DrafterBe *dr,
    const SfDraftProposeInput *in, SfDraftProposeOutput *out, char *err, size_t err_cap
) {
    (void)err;
    (void)err_cap;
    uint32_t total = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t w = (in->target_widths[b] > dr->max_width) ? dr->max_width : in->target_widths[b];
        total += w;
    }
    if (out->out_tokens_cap < total) return SF_ERR_BUFFER_TOO_SMALL;
    uint32_t off = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t sid = in->slot_ids[b];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        uint32_t w = (in->target_widths[b] > dr->max_width) ? dr->max_width : in->target_widths[b];
        out->out_widths[b] = w;
        uint64_t h = be->slots[sid].state_hash;
        uint32_t tok = in->anchor_tokens[b];
        for (uint32_t d = 0u; d < w; ++d) {
            h = mix64(h ^ ((uint64_t)tok << 17u) ^ (uint64_t)(in->pos_offsets[b] + d));
            tok = predict_from_hash(h, be->vocab_size);
            out->out_draft_tokens[off++] = tok;
        }
    }
    return SF_OK;
}

SfStatus q4_backend_draft_propose_sampled(
    Q4Backend *be, Q4DrafterBe *dr,
    const SfDraftProposeInput *in, const SfSlotSamplingParamsV1 *slot_sampling,
    SfDraftProposeOutput *out, char *err, size_t err_cap
) {
    (void)slot_sampling;
    return q4_backend_draft_propose(be, dr, in, out, err, err_cap);
}

SfStatus q4_backend_warmup(
    Q4Backend *be, Q4DrafterBe *opt_dr, const SfWarmupParamsV1 *params,
    char *err, size_t err_cap
) {
    (void)be; (void)opt_dr; (void)params; (void)err; (void)err_cap;
    return SF_OK;
}
