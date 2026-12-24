/*
 * Minimal starter C11 model-core template implementing recipe_core.h v1.0.
 *
 * Replace the placeholder slot/step logic with your backend kernels (CUDA,
 * HIP, Metal, or CPU). Optional drafter and vision hooks are left NULL here;
 * populate them when advertising RK_CORE_CAP_EXT_DRAFTER / RK_CORE_CAP_VISION_ENCODE.
 */
#include "recipe_core.h"

#include <stdlib.h>
#include <string.h>

#define TEMPLATE_MAX_SLOTS 8u
#define TEMPLATE_VOCAB_SIZE 32000u
#define TEMPLATE_MAX_SEQ_LEN 4096u

struct RkCore {
    uint32_t max_slots;
    uint32_t active_mask;
    uint32_t seq_lens[TEMPLATE_MAX_SLOTS];
    uint32_t snap_lens[TEMPLATE_MAX_SLOTS];
    char last_error[128];
};

static _Thread_local char g_thread_err[128] = "";

static void set_thread_err(const char *msg) {
    size_t len = strlen(msg);
    if (len >= sizeof(g_thread_err)) {
        len = sizeof(g_thread_err) - 1u;
    }
    memcpy(g_thread_err, msg, len);
    g_thread_err[len] = '\0';
}

static RkStatus fail_core(RkCore *core, RkStatus code, const char *msg) {
    size_t len = strlen(msg);
    if (len >= sizeof(core->last_error)) {
        len = sizeof(core->last_error) - 1u;
    }
    memcpy(core->last_error, msg, len);
    core->last_error[len] = '\0';
    return code;
}

static RkStatus tpl_probe_caps(uint32_t device_index, RkIsaCaps *out_isa, RkDeviceCaps *out_dev) {
    g_thread_err[0] = '\0';
    if (out_isa == NULL || out_dev == NULL) {
        set_thread_err("probe_caps received NULL output pointer");
        return RK_ERR_INVALID_ARG;
    }
    if (device_index != 0u) {
        set_thread_err("starter template only exposes device 0");
        return RK_ERR_INVALID_ARG;
    }
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(RkIsaCaps);
    out_isa->abi_version = RK_ABI_VERSION;
    out_isa->backend_kind = RK_BACKEND_CPU_MOCK;
    out_isa->wave_size = 1u;

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(RkDeviceCaps);
    out_dev->abi_version = RK_ABI_VERSION;
    out_dev->device_index = 0u;
    out_dev->sm_or_cu_count = 1u;
    memcpy(out_dev->device_name, "template-device", sizeof("template-device"));
    return RK_OK;
}

static RkStatus tpl_core_create(const RkCoreCreateParams *params, RkCore **out_core) {
    g_thread_err[0] = '\0';
    if (params == NULL || out_core == NULL) {
        set_thread_err("core_create received NULL pointer");
        return RK_ERR_INVALID_ARG;
    }
    if (params->struct_size < (uint32_t)sizeof(RkCoreCreateParams)) {
        set_thread_err("RkCoreCreateParams.struct_size too small");
        return RK_ERR_INVALID_ARG;
    }
    if ((params->abi_version >> 16u) != RK_ABI_VERSION_MAJOR) {
        set_thread_err("ABI major version mismatch");
        return RK_ERR_ABI_MISMATCH;
    }
    RkCore *core = (RkCore *)calloc(1u, sizeof(RkCore));
    if (core == NULL) {
        set_thread_err("out of memory allocating RkCore");
        return RK_ERR_OUT_OF_MEMORY;
    }
    uint32_t req = params->max_batch_slots;
    core->max_slots = (req == 0u || req > TEMPLATE_MAX_SLOTS) ? TEMPLATE_MAX_SLOTS : req;
    *out_core = core;
    return RK_OK;
}

static RkStatus tpl_core_load_weights(RkCore *core, const RkWeightLoadParams *params) {
    if (core == NULL || params == NULL || params->model_dir == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    core->last_error[0] = '\0';
    return RK_OK;
}

static RkStatus tpl_core_describe(const RkCore *core, RkModelDesc *out_desc) {
    if (core == NULL || out_desc == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = (uint32_t)sizeof(RkModelDesc);
    out_desc->abi_version = RK_ABI_VERSION;
    out_desc->execution_kind = RK_EXEC_CAUSAL_LM;
    out_desc->weight_format = RK_FMT_CUSTOM;
    out_desc->physical_layers = 1u;
    out_desc->execution_steps = 1u;
    out_desc->vocab_size = TEMPLATE_VOCAB_SIZE;
    out_desc->max_seq_len = TEMPLATE_MAX_SEQ_LEN;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->core_cap_flags = RK_CORE_CAP_DETERMINISTIC;
    memcpy(out_desc->model_id, "org/example-core", sizeof("org/example-core"));
    return RK_OK;
}

static RkStatus tpl_core_capabilities_json(const RkCore *core, char *buf, size_t buf_cap, size_t *out_len) {
    static const char kJson[] = "{\"backend\":\"cpu_mock\",\"model_id\":\"org/example-core\"}";
    const size_t len = sizeof(kJson) - 1u;
    if (core == NULL || out_len == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    *out_len = len;
    if (buf == NULL || buf_cap < len + 1u) {
        return RK_ERR_BUFFER_TOO_SMALL;
    }
    memcpy(buf, kJson, len + 1u);
    return RK_OK;
}

static void tpl_core_destroy(RkCore *core) {
    free(core);
}

static const char *tpl_core_last_error(const RkCore *core) {
    return (core == NULL) ? g_thread_err : core->last_error;
}

static RkStatus tpl_slot_alloc(RkCore *core, uint32_t *out_slot_id) {
    if (core == NULL || out_slot_id == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) == 0u) {
            core->active_mask |= (1u << i);
            core->seq_lens[i] = 0u;
            core->snap_lens[i] = 0u;
            *out_slot_id = i;
            return RK_OK;
        }
    }
    return fail_core(core, RK_ERR_NO_FREE_SLOTS, "no free slots");
}

static RkStatus tpl_slot_free(RkCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return RK_ERR_INVALID_SLOT;
    }
    core->active_mask &= ~(1u << slot_id);
    core->seq_lens[slot_id] = 0u;
    return RK_OK;
}

static RkStatus tpl_slot_reset(RkCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return RK_ERR_INVALID_SLOT;
    }
    core->seq_lens[slot_id] = 0u;
    return RK_OK;
}

static RkStatus tpl_slot_clone_cow(RkCore *core, uint32_t src_slot_id, uint32_t prefix_tokens, uint32_t *out_dst_slot_id) {
    (void)src_slot_id;
    (void)prefix_tokens;
    (void)out_dst_slot_id;
    return (core == NULL) ? RK_ERR_INVALID_ARG : fail_core(core, RK_ERR_UNSUPPORTED, "CoW not implemented in template");
}

static RkStatus tpl_slot_snapshot(RkCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return RK_ERR_INVALID_SLOT;
    }
    core->snap_lens[slot_id] = core->seq_lens[slot_id];
    return RK_OK;
}

static RkStatus tpl_slot_commit_batch(RkCore *core, const uint32_t *slot_ids, const uint32_t *accepted_tokens, uint32_t num_slots) {
    if (core == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t id = slot_ids[i];
        if (id >= core->max_slots) {
            return RK_ERR_INVALID_SLOT;
        }
        core->seq_lens[id] = core->snap_lens[id] + accepted_tokens[i];
    }
    return RK_OK;
}

static RkStatus tpl_slot_rollback(RkCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return RK_ERR_INVALID_SLOT;
    }
    core->seq_lens[slot_id] = core->snap_lens[slot_id];
    return RK_OK;
}

static RkStatus tpl_slot_spill(RkCore *core, uint32_t slot_id) {
    (void)slot_id;
    return (core == NULL) ? RK_ERR_INVALID_ARG : fail_core(core, RK_ERR_UNSUPPORTED, "spill not implemented in template");
}

static RkStatus tpl_slot_restore(RkCore *core, uint32_t slot_id) {
    (void)slot_id;
    return (core == NULL) ? RK_ERR_INVALID_ARG : fail_core(core, RK_ERR_UNSUPPORTED, "restore not implemented in template");
}

static RkStatus tpl_slot_stats(const RkCore *core, RkSlotStats *out_stats) {
    if (core == NULL || out_stats == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) != 0u) {
            ++active;
        }
    }
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = (uint32_t)sizeof(RkSlotStats);
    out_stats->abi_version = RK_ABI_VERSION;
    out_stats->active_slots = active;
    out_stats->free_slots = core->max_slots - active;
    return RK_OK;
}

static RkStatus tpl_step(RkCore *core, const RkStepInput *in, RkStepOutput *out, RkStepTelemetry *opt_tel) {
    if (core == NULL || in == NULL || out == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    if (in->num_slots > 0u
        && (in->slot_ids == NULL || in->pos_offsets == NULL || in->row_counts == NULL)) {
        return fail_core(core, RK_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }
    uint64_t total_rows = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        total_rows += (uint64_t)in->row_counts[i];
    }
    if (total_rows > (uint64_t)in->total_tokens) {
        return fail_core(core, RK_ERR_INVALID_ARG, "sum of row_counts exceeds total_tokens");
    }
    if (total_rows > 0u && in->token_ids == NULL) {
        return fail_core(core, RK_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }
    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t id = in->slot_ids[i];
        uint32_t rc = in->row_counts[i];
        if (id >= core->max_slots) {
            return fail_core(core, RK_ERR_INVALID_SLOT, "slot_id out of range");
        }
        uint32_t last_tok = (rc > 0u) ? in->token_ids[cursor + rc - 1u] : 0u;
        core->seq_lens[id] = in->pos_offsets[i] + rc;
        cursor += rc;
        if ((in->flags & RK_STEP_FLAG_PREFILL_NO_LOGITS) == 0u
            && out->out_tokens != NULL
            && i < out->out_tokens_cap) {
            out->out_tokens[i] = (last_tok + 1u) % TEMPLATE_VOCAB_SIZE;
        }
    }
    if (opt_tel != NULL) {
        opt_tel->graphs_replayed = 0u;
        opt_tel->total_launches = 1u;
        opt_tel->phases_written = 0u;
    }
    return RK_OK;
}

static const RkCoreVtableV1 kTemplateVtable = {
    .struct_size = (uint32_t)sizeof(RkCoreVtableV1),
    .abi_version = RK_ABI_VERSION,
    .probe_caps = tpl_probe_caps,
    .core_create = tpl_core_create,
    .core_load_weights = tpl_core_load_weights,
    .core_describe = tpl_core_describe,
    .core_capabilities_json = tpl_core_capabilities_json,
    .core_destroy = tpl_core_destroy,
    .core_last_error = tpl_core_last_error,
    .slot_alloc = tpl_slot_alloc,
    .slot_free = tpl_slot_free,
    .slot_reset = tpl_slot_reset,
    .slot_clone_cow = tpl_slot_clone_cow,
    .slot_snapshot = tpl_slot_snapshot,
    .slot_commit_batch = tpl_slot_commit_batch,
    .slot_rollback = tpl_slot_rollback,
    .slot_spill = tpl_slot_spill,
    .slot_restore = tpl_slot_restore,
    .slot_stats = tpl_slot_stats,
    .step = tpl_step,
    .draft_load = NULL,
    .draft_destroy = NULL,
    .draft_reset_slot = NULL,
    .draft_clone_slot = NULL,
    .draft_absorb = NULL,
    .draft_propose = NULL,
    .vision_encode = NULL,
    .vision_span_free = NULL
};

const RkCoreVtableV1 *rk_core_export_v1(void) {
    return &kTemplateVtable;
}
