/*
 * q4_core.c — SubFrame v1.0 C11 Model Core ABI entrypoint (`sf_core_export_v1`).
 *
 * Shared by both the standalone TP=1 core (`examples/qwen4-35b-hip`) and the
 * standalone TP=2 core (`examples/qwen4-35b-hip-tp2`, compiled with -DQ4_ENABLE_TP2=1).
 */
#include "subframe_core.h"
#include "sf_comm_topo.h"
#include "q4_safetensors.h"
#include "q4_types.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct SfCore {
    uint32_t     device_index;
    uint32_t     max_slots;
    uint32_t     max_seq_len;
    uint32_t     weights_loaded;
    Q4Topo       topo;
    Q4Config     cfg;
    Q4StIndex   *st;
    Q4Backend   *be;
    char         last_error[Q4_ERR_CAP];
};

struct SfDrafter {
    Q4DrafterBe *be;
};

static _Thread_local char g_thread_err[Q4_ERR_CAP] = "";

static void copy_str(char *dst, size_t cap, const char *src) {
    if (dst == NULL || cap == 0u) return;
    if (src == NULL) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static SfStatus fail_core(SfCore *core, SfStatus code, const char *msg) {
    if (core != NULL) copy_str(core->last_error, sizeof(core->last_error), msg);
    else copy_str(g_thread_err, sizeof(g_thread_err), msg);
    return code;
}

static SfStatus core_probe_caps(
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev
) {
    g_thread_err[0] = '\0';
    if (out_isa == NULL || out_dev == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "probe_caps received NULL pointer");
        return SF_ERR_INVALID_ARG;
    }
    if (out_isa->struct_size < (uint32_t)sizeof(SfIsaCaps)
        || out_dev->struct_size < (uint32_t)sizeof(SfDeviceCaps)) {
        copy_str(g_thread_err, sizeof(g_thread_err), "probe_caps output struct_size too small");
        return SF_ERR_INVALID_ARG;
    }
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(SfIsaCaps);
    out_isa->abi_version = SF_ABI_VERSION;
    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(SfDeviceCaps);
    out_dev->abi_version = SF_ABI_VERSION;
    return q4_backend_probe_caps(device_index, out_isa, out_dev, g_thread_err, sizeof(g_thread_err));
}

static SfStatus init_topo(const SfTopologyConfig *in_topo, Q4Topo *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    out->tp_size = 1u;
    out->pp_size = 1u;
    out->ep_size = 1u;
    out->world_size = 1u;
    out->comm_transport = SF_COMM_NONE;
    out->kv_group_mode = SF_KV_GROUP_EVEN_SHARD;
    out->kv_head_start = 0u;
    out->kv_head_count = 2u;

    if (in_topo == NULL) return SF_OK;
    SfStatus st = sf_topo_validate(in_topo);
    if (st != SF_OK) {
        copy_str(err, err_cap, "invalid SfTopologyConfig");
        return st;
    }
    if (in_topo->ep_size != 1u) {
        copy_str(err, err_cap, "this core supports ep_size=1");
        return SF_ERR_UNSUPPORTED;
    }
#ifdef Q4_ENABLE_TP2
    if (in_topo->pp_size != 1u || (in_topo->tp_size != 1u && in_topo->tp_size != 2u)) {
        copy_str(err, err_cap, "qwen4-35b-hip-tp2 supports pp_size=1 and tp_size=1 or 2");
        return SF_ERR_UNSUPPORTED;
    }
#else
    if (in_topo->tp_size != 1u || (in_topo->pp_size != 1u && in_topo->pp_size != 2u)) {
        copy_str(err, err_cap, "qwen4-35b-hip supports tp_size=1 with pp_size=1 or pp_size=2");
        return SF_ERR_UNSUPPORTED;
    }
#endif
    SfTopoKvShard kv_shard;
    st = sf_topo_kv_shard(in_topo, 2u, &kv_shard);
    if (st != SF_OK) {
        copy_str(err, err_cap, "failed to resolve QSA KV head shard");
        return st;
    }
    out->tp_size = in_topo->tp_size;
    out->tp_rank = in_topo->tp_rank;
    out->pp_size = in_topo->pp_size;
    out->pp_rank = in_topo->pp_rank;
    out->ep_size = in_topo->ep_size;
    out->ep_rank = in_topo->ep_rank;
    out->world_size = in_topo->world_size;
    out->global_rank = in_topo->global_rank;
    out->comm_transport = in_topo->comm_transport;
    out->kv_group_mode = kv_shard.mode;
    out->kv_head_start = kv_shard.head_start;
    out->kv_head_count = kv_shard.head_count;
    out->rendezvous_port = in_topo->rendezvous_port;
    if (in_topo->rendezvous_addr != NULL) {
        copy_str(out->rendezvous_addr, sizeof(out->rendezvous_addr), in_topo->rendezvous_addr);
    }
    return SF_OK;
}

static SfStatus core_create(const SfCoreCreateParams *params, SfCore **out_core) {
    g_thread_err[0] = '\0';
    if (params == NULL || out_core == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "core_create received NULL pointer");
        return SF_ERR_INVALID_ARG;
    }
    if (params->struct_size < (uint32_t)sizeof(SfCoreCreateParams)) {
        copy_str(g_thread_err, sizeof(g_thread_err), "SfCoreCreateParams.struct_size too small");
        return SF_ERR_INVALID_ARG;
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        copy_str(g_thread_err, sizeof(g_thread_err), "ABI major version mismatch");
        return SF_ERR_ABI_MISMATCH;
    }

    SfCore *core = (SfCore *)calloc(1u, sizeof(SfCore));
    if (core == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "out of memory allocating SfCore");
        return SF_ERR_OUT_OF_MEMORY;
    }
    q4_config_init_defaults(&core->cfg);
    SfStatus st = init_topo(params->topology, &core->topo, g_thread_err, sizeof(g_thread_err));
    if (st != SF_OK) { free(core); return st; }

    core->device_index = params->device_index;
    core->max_slots = (params->max_batch_slots == 0u || params->max_batch_slots > 8u)
        ? 8u
        : params->max_batch_slots;
    core->max_seq_len = (params->max_seq_len == 0u) ? 131072u : params->max_seq_len;

    st = q4_backend_create(
        core->device_index,
        core->max_slots,
        core->max_seq_len,
        &core->topo,
        params->core_options_json,
        &core->be,
        g_thread_err,
        sizeof(g_thread_err)
    );
    if (st != SF_OK) { free(core); return st; }
    *out_core = core;
    return SF_OK;
}

static SfStatus core_load_weights(SfCore *core, const SfWeightLoadParams *params) {
    if (core == NULL || params == NULL || params->model_dir == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "core_load_weights received NULL argument");
    }
    if (params->struct_size < (uint32_t)sizeof(SfWeightLoadParams)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return fail_core(core, SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }
    core->last_error[0] = '\0';
    if (core->st != NULL) { q4_st_close(core->st); core->st = NULL; }

    int cfg_found = 0;
    SfStatus st = q4_config_load(params->model_dir, &core->cfg, &cfg_found,
                                 core->last_error, sizeof(core->last_error));
    if (st != SF_OK) return st;

    int is_mock = (strcmp(params->model_dir, "mock/weights") == 0
                   || strcmp(params->model_dir, "mock") == 0);
    if (cfg_found == 0 && !is_mock) {
        return fail_core(core, SF_ERR_IO, "config.json not found in model_dir");
    }

    int has_real = 0;
    if (cfg_found != 0 && !is_mock) {
        st = q4_st_open(params->model_dir, &core->st, core->last_error, sizeof(core->last_error));
        if (st != SF_OK) return st;
        if (core->topo.pp_rank == 0u) {
            st = q4_st_open_ple(core->st, params->model_dir, core->last_error, sizeof(core->last_error));
            if (st != SF_OK) { q4_st_close(core->st); core->st = NULL; return st; }
        }
        has_real = 1;
    }

    st = q4_backend_load_weights(core->be, params->model_dir, &core->cfg, core->st, has_real,
                                 core->last_error, sizeof(core->last_error));
    if (st != SF_OK) {
        if (core->st != NULL) { q4_st_close(core->st); core->st = NULL; }
        return st;
    }
#ifndef Q4_ENABLE_TP2
    if (core->st != NULL) {
        q4_st_release_weight_shards(core->st, params->model_dir);
        if (core->topo.pp_rank == 0u) q4_ple_prefetch_start(core->st);
    }
#endif
    core->weights_loaded = 1u;
    return SF_OK;
}

static SfStatus core_describe(const SfCore *core, SfModelDesc *out_desc) {
    if (core == NULL || out_desc == NULL) return SF_ERR_INVALID_ARG;
    if (out_desc->struct_size < (uint32_t)sizeof(SfModelDesc)) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = (uint32_t)sizeof(SfModelDesc);
    out_desc->abi_version = SF_ABI_VERSION;
    out_desc->execution_kind = SF_EXEC_CAUSAL_LM;
    out_desc->weight_format = (core->st != NULL && core->st->has_exl3 != 0u)
        ? SF_FMT_EXL3 : SF_FMT_BF16;
    out_desc->physical_layers = core->cfg.num_layers;
    out_desc->execution_steps = core->cfg.num_layers;
    out_desc->vocab_size = core->cfg.vocab_size;
    out_desc->max_seq_len = core->max_seq_len;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->max_draft_width = 7u; /* DFlash2 block_size=8 -> up to 7 drafts + 1 anchor */
    out_desc->vision_placement = SF_VISION_NONE;
    out_desc->state_flags = SF_STATE_PAGED_KV
                          | SF_STATE_RECURRENT_SSM
                          | SF_STATE_RECURRENT_REPLAY
                          | SF_STATE_CONV_RING
                          | SF_STATE_AUX_EMBED_CONV;
    out_desc->core_cap_flags = SF_CORE_CAP_SLOT_COW
                             | SF_CORE_CAP_EXT_DRAFTER
                             | SF_CORE_CAP_LOGITS_TOPK
                             | SF_CORE_CAP_BATCHED_PREFILL
                             | SF_CORE_CAP_DETERMINISTIC;
#ifdef Q4_ENABLE_TP2
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "qwen4-35b-hip-tp2");
#else
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "qwen4-35b-hip");
#endif
    q4_backend_describe(core->be, out_desc);
    return SF_OK;
}

static SfStatus core_capabilities_json(
    const SfCore *core,
    char *buf,
    size_t buf_cap,
    size_t *out_len
) {
    if (core == NULL || out_len == NULL) return SF_ERR_INVALID_ARG;
    char tmp[768];
    size_t len = q4_backend_caps_json(core->be, tmp, sizeof(tmp));
    *out_len = len;
    if (buf == NULL || buf_cap < len + 1u) return SF_ERR_BUFFER_TOO_SMALL;
    memcpy(buf, tmp, len + 1u);
    return SF_OK;
}

static void core_destroy(SfCore *core) {
    if (core == NULL) return;
    q4_backend_destroy(core->be);
    if (core->st != NULL) q4_st_close(core->st);
    free(core);
}

static const char *core_last_error(const SfCore *core) {
    return (core == NULL) ? g_thread_err : core->last_error;
}

static SfStatus core_slot_alloc(SfCore *core, uint32_t *out_slot_id) {
    if (core == NULL || out_slot_id == NULL) return SF_ERR_INVALID_ARG;
    core->last_error[0] = '\0';
    return q4_backend_slot_alloc(core->be, out_slot_id, core->last_error, sizeof(core->last_error));
}

static SfStatus core_slot_free(SfCore *core, uint32_t slot_id) {
    if (core == NULL) return SF_ERR_INVALID_ARG;
    return q4_backend_slot_free(core->be, slot_id);
}

static SfStatus core_slot_reset(SfCore *core, uint32_t slot_id) {
    if (core == NULL) return SF_ERR_INVALID_ARG;
    return q4_backend_slot_reset(core->be, slot_id);
}

static SfStatus core_slot_clone_cow(
    SfCore *core, uint32_t src_slot_id, uint32_t prefix_tokens, uint32_t *out_dst_slot_id
) {
    if (core == NULL || out_dst_slot_id == NULL) return SF_ERR_INVALID_ARG;
    core->last_error[0] = '\0';
    return q4_backend_slot_clone_cow(
        core->be, src_slot_id, prefix_tokens, out_dst_slot_id,
        core->last_error, sizeof(core->last_error)
    );
}

static SfStatus core_slot_snapshot(SfCore *core, uint32_t slot_id) {
    if (core == NULL) return SF_ERR_INVALID_ARG;
    return q4_backend_slot_snapshot(core->be, slot_id);
}

static SfStatus core_slot_commit_batch(
    SfCore *core, const uint32_t *slot_ids, const uint32_t *accepted_tokens, uint32_t num_slots
) {
    if (core == NULL || (num_slots > 0u && (slot_ids == NULL || accepted_tokens == NULL))) {
        return SF_ERR_INVALID_ARG;
    }
    return q4_backend_slot_commit_batch(core->be, slot_ids, accepted_tokens, num_slots);
}

static SfStatus core_slot_rollback(SfCore *core, uint32_t slot_id) {
    if (core == NULL) return SF_ERR_INVALID_ARG;
    return q4_backend_slot_rollback(core->be, slot_id);
}

static SfStatus core_slot_spill(SfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return fail_core(core, SF_ERR_UNSUPPORTED, "slot_spill is not enabled");
}

static SfStatus core_slot_restore(SfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return fail_core(core, SF_ERR_UNSUPPORTED, "slot_restore is not enabled");
}

static SfStatus core_slot_stats(const SfCore *core, SfSlotStats *out_stats) {
    if (core == NULL || out_stats == NULL) return SF_ERR_INVALID_ARG;
    if (out_stats->struct_size < (uint32_t)sizeof(SfSlotStats)) return SF_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = (uint32_t)sizeof(SfSlotStats);
    out_stats->abi_version = SF_ABI_VERSION;
    return q4_backend_slot_stats(core->be, out_stats);
}

static SfStatus core_step(
    SfCore *core, const SfStepInput *in, SfStepOutput *out, SfStepTelemetry *opt_tel
) {
    if (core == NULL || in == NULL || out == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "step received NULL pointer");
    }
    if (in->struct_size < (uint32_t)sizeof(SfStepInput)
        || out->struct_size < (uint32_t)sizeof(SfStepOutput)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "step struct_size too small");
    }
    if ((in->abi_version >> 16u) != SF_ABI_VERSION_MAJOR
        || (out->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return fail_core(core, SF_ERR_ABI_MISMATCH, "step ABI major mismatch");
    }
    if (opt_tel != NULL && opt_tel->struct_size < (uint32_t)sizeof(SfStepTelemetry)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "opt_tel struct_size too small");
    }
    const uint32_t allowed = SF_STEP_FLAG_DETERMINISTIC
                           | SF_STEP_FLAG_RETURN_TOPK
                           | SF_STEP_FLAG_CAPTURE_PHASE
                           | SF_STEP_FLAG_ALL_ROW_LOGITS
                           | SF_STEP_FLAG_PREFILL_NO_LOGITS;
    if ((in->flags & ~allowed) != 0u) {
        return fail_core(core, SF_ERR_UNSUPPORTED, "unsupported SF_STEP_FLAG_* bit");
    }
    if (in->mode > SF_STEP_VERIFY_REPLAY) {
        return fail_core(core, SF_ERR_UNSUPPORTED, "unsupported SfStepMode");
    }
    if (in->num_slots == 0u || in->total_tokens == 0u
        || in->slot_ids == NULL || in->pos_offsets == NULL
        || in->row_counts == NULL || in->token_ids == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "invalid step batch arguments");
    }
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        if (in->row_counts[i] == 0u) {
            return fail_core(core, SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (in->mode == SF_STEP_DECODE && in->row_counts[i] != 1u) {
            return fail_core(core, SF_ERR_INVALID_ARG, "DECODE requires row_counts[i] == 1");
        }
        sum += in->row_counts[i];
    }
    if (sum != in->total_tokens) {
        return fail_core(core, SF_ERR_INVALID_ARG, "sum(row_counts) != total_tokens");
    }
    if (in->mode == SF_STEP_DECODE && in->total_tokens != in->num_slots) {
        return fail_core(core, SF_ERR_INVALID_ARG, "DECODE requires total_tokens == num_slots");
    }
    core->last_error[0] = '\0';
    return q4_backend_step(core->be, in, out, opt_tel, core->last_error, sizeof(core->last_error));
}

static SfStatus core_draft_load(
    SfCore *core, const SfDraftLoadParams *params,
    SfDrafter **out_drafter, SfDrafterDesc *out_desc
) {
    if (core == NULL || params == NULL || out_drafter == NULL || out_desc == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "draft_load received NULL argument");
    }
    if (params->struct_size < (uint32_t)sizeof(SfDraftLoadParams)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "SfDraftLoadParams.struct_size too small");
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return fail_core(core, SF_ERR_ABI_MISMATCH, "SfDraftLoadParams ABI major mismatch");
    }
    if (out_desc->struct_size < (uint32_t)sizeof(SfDrafterDesc)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "SfDrafterDesc.struct_size too small");
    }
    SfDrafter *dr = (SfDrafter *)calloc(1u, sizeof(SfDrafter));
    if (dr == NULL) return fail_core(core, SF_ERR_OUT_OF_MEMORY, "OOM allocating SfDrafter");
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = (uint32_t)sizeof(SfDrafterDesc);
    out_desc->abi_version = SF_ABI_VERSION;
    q4_ple_prefetch_pause(core->st, 1);
    SfStatus st = q4_backend_draft_load(core->be, params, &dr->be, out_desc,
                                        core->last_error, sizeof(core->last_error));
    q4_ple_prefetch_pause(core->st, 0);
    if (st != SF_OK) { free(dr); return st; }
    *out_drafter = dr;
    return SF_OK;
}

static void core_draft_destroy(SfCore *core, SfDrafter *drafter) {
    if (drafter == NULL) return;
    if (core != NULL) q4_backend_draft_destroy(core->be, drafter->be);
    free(drafter);
}

static SfStatus core_draft_reset_slot(SfCore *core, SfDrafter *drafter, uint32_t slot_id) {
    if (core == NULL || drafter == NULL) return SF_ERR_INVALID_ARG;
    return q4_backend_draft_reset_slot(core->be, drafter->be, slot_id);
}

static SfStatus core_draft_clone_slot(
    SfCore *core, SfDrafter *drafter, uint32_t src_slot_id,
    uint32_t dst_slot_id, uint32_t prefix_tokens
) {
    if (core == NULL || drafter == NULL) return SF_ERR_INVALID_ARG;
    return q4_backend_draft_clone_slot(core->be, drafter->be, src_slot_id, dst_slot_id, prefix_tokens);
}

static SfStatus core_draft_absorb(
    SfCore *core, SfDrafter *drafter, const uint32_t *slot_ids,
    const uint32_t *accepted_counts, uint32_t num_slots
) {
    if (core == NULL || drafter == NULL) return SF_ERR_INVALID_ARG;
    if (num_slots > 0u && (slot_ids == NULL || accepted_counts == NULL)) return SF_ERR_INVALID_ARG;
    return q4_backend_draft_absorb(core->be, drafter->be, slot_ids, accepted_counts, num_slots,
                                   core->last_error, sizeof(core->last_error));
}

static SfStatus core_draft_propose(
    SfCore *core, SfDrafter *drafter,
    const SfDraftProposeInput *in, SfDraftProposeOutput *out
) {
    if (core == NULL || drafter == NULL || in == NULL || out == NULL) return SF_ERR_INVALID_ARG;
    if (in->struct_size < (uint32_t)sizeof(SfDraftProposeInput)
        || out->struct_size < (uint32_t)sizeof(SfDraftProposeOutput)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "draft_propose struct_size too small");
    }
    return q4_backend_draft_propose(core->be, drafter->be, in, out,
                                    core->last_error, sizeof(core->last_error));
}

static SfStatus core_draft_spill(SfCore *core, SfDrafter *drafter, uint32_t slot_id) {
    (void)slot_id;
    if (core == NULL || drafter == NULL) return SF_ERR_INVALID_ARG;
    return SF_ERR_UNSUPPORTED;
}

static SfStatus core_draft_restore(SfCore *core, SfDrafter *drafter, uint32_t slot_id) {
    (void)slot_id;
    if (core == NULL || drafter == NULL) return SF_ERR_INVALID_ARG;
    return SF_ERR_UNSUPPORTED;
}

static SfStatus core_draft_propose_sampled(
    SfCore *core, SfDrafter *drafter,
    const SfDraftProposeInput *in, const SfSlotSamplingParamsV1 *slot_sampling,
    SfDraftProposeOutput *out
) {
    if (core == NULL || drafter == NULL || in == NULL || out == NULL) return SF_ERR_INVALID_ARG;
    if (in->struct_size < (uint32_t)sizeof(SfDraftProposeInput)
        || out->struct_size < (uint32_t)sizeof(SfDraftProposeOutput)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "draft_propose_sampled struct_size too small");
    }
    return q4_backend_draft_propose_sampled(core->be, drafter->be, in, slot_sampling, out,
                                            core->last_error, sizeof(core->last_error));
}

static SfStatus core_warmup(SfCore *core, SfDrafter *opt_drafter, const SfWarmupParamsV1 *params) {
    if (core == NULL || params == NULL) return fail_core(core, SF_ERR_INVALID_ARG, "core_warmup NULL arg");
    if (params->struct_size < (uint32_t)sizeof(SfWarmupParamsV1))
        return fail_core(core, SF_ERR_INVALID_ARG, "core_warmup struct_size too small");
    if (params->abi_version != SF_ABI_VERSION)
        return fail_core(core, SF_ERR_ABI_MISMATCH, "core_warmup abi_version mismatch");
    if ((params->flags & ~SF_WARMUP_FLAG_DETERMINISTIC) != 0u)
        return fail_core(core, SF_ERR_INVALID_ARG, "core_warmup unknown flags");
    if (!core->weights_loaded) return fail_core(core, SF_ERR_WEIGHTS, "core_warmup before core_load_weights");
    q4_ple_prefetch_pause(core->st, 1);
    SfStatus st = q4_backend_warmup(core->be, (opt_drafter != NULL) ? opt_drafter->be : NULL, params,
                                    core->last_error, sizeof(core->last_error));
    q4_ple_prefetch_pause(core->st, 0);
    return st;
}

static SfStatus core_query_limits(const SfCore *core, SfCoreLimitsV1 *out_limits) {
    if (core == NULL || out_limits == NULL) return SF_ERR_INVALID_ARG;
    if (out_limits->struct_size < (uint32_t)sizeof(SfCoreLimitsV1)) return SF_ERR_INVALID_ARG;
    if (out_limits->abi_version != SF_ABI_VERSION) return SF_ERR_ABI_MISMATCH;
    out_limits->struct_size = (uint32_t)sizeof(SfCoreLimitsV1);
    out_limits->abi_version = SF_ABI_VERSION;
    out_limits->max_verify_tokens = 64u;
    out_limits->max_logit_rows = 64u;
    out_limits->max_prefill_tokens = 0u;
    out_limits->flags = 0u;
    return SF_OK;
}

static const SfDraftProposeSampledExtV1 g_sampled_draft_ext = {
    .header = { .struct_size = (uint32_t)sizeof(SfDraftProposeSampledExtV1), .abi_version = SF_ABI_VERSION },
    .draft_propose_sampled = core_draft_propose_sampled,
};
static const SfWarmupExtV1 g_warmup_ext = {
    .header = { .struct_size = (uint32_t)sizeof(SfWarmupExtV1), .abi_version = SF_ABI_VERSION },
    .core_warmup = core_warmup,
};
static const SfCoreLimitsExtV1 g_core_limits_ext = {
    .header = { .struct_size = (uint32_t)sizeof(SfCoreLimitsExtV1), .abi_version = SF_ABI_VERSION },
    .core_query_limits = core_query_limits,
};

static const SfCoreVtableV1 g_vtable = {
    .struct_size          = (uint32_t)sizeof(SfCoreVtableV1),
    .abi_version          = SF_ABI_VERSION,
    .probe_caps           = core_probe_caps,
    .core_create          = core_create,
    .core_load_weights    = core_load_weights,
    .core_describe        = core_describe,
    .core_capabilities_json = core_capabilities_json,
    .core_destroy         = core_destroy,
    .core_last_error      = core_last_error,
    .slot_alloc           = core_slot_alloc,
    .slot_free            = core_slot_free,
    .slot_reset           = core_slot_reset,
    .slot_clone_cow       = core_slot_clone_cow,
    .slot_snapshot        = core_slot_snapshot,
    .slot_commit_batch    = core_slot_commit_batch,
    .slot_rollback        = core_slot_rollback,
    .slot_spill           = core_slot_spill,
    .slot_restore         = core_slot_restore,
    .slot_stats           = core_slot_stats,
    .step                 = core_step,
    .draft_load           = core_draft_load,
    .draft_destroy        = core_draft_destroy,
    .draft_reset_slot     = core_draft_reset_slot,
    .draft_clone_slot     = core_draft_clone_slot,
    .draft_absorb         = core_draft_absorb,
    .draft_propose        = core_draft_propose,
    .draft_spill          = core_draft_spill,
    .draft_restore        = core_draft_restore,
    .vision_encode        = NULL,
    .vision_span_free     = NULL,
};

const SfCoreVtableV1 *sf_core_export_v1(void) {
    return &g_vtable;
}

const void *sf_core_query_extension_v1(const char *ext_id) {
    if (ext_id == NULL) return NULL;
    if (strcmp(ext_id, SF_EXT_SAMPLED_DRAFT_V1) == 0) return &g_sampled_draft_ext;
    if (strcmp(ext_id, SF_EXT_WARMUP_V1) == 0) return &g_warmup_ext;
    if (strcmp(ext_id, SF_EXT_CORE_LIMITS_V1) == 0) return &g_core_limits_ext;
    return NULL;
}
