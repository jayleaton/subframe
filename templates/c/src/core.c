/*
 * {{NAME}} — LmFrame C11 model core (CPU + CUDA backend modes).
 *
 * Implements include/lmframe_core.h v1.0 (`lmf_core_export_v1`).
 * Build with `make` (default BACKEND={{BACKEND}}) or `make BACKEND=cuda`.
 */
#include "lmframe_core.h"

#include <stdlib.h>
#include <string.h>

#define CORE_MAX_SLOTS 16u
#define CORE_VOCAB_SIZE 32768u
#define CORE_MAX_SEQ_LEN 4096u

#if defined(LMF_TEMPLATE_BACKEND_CUDA)
#define CORE_BACKEND_KIND LMF_BACKEND_CUDA
#define CORE_BACKEND_NAME "cuda"
#define CORE_WAVE_SIZE 32u
#define CORE_DEVICE_NAME "cuda-template-device"
#else
#define CORE_BACKEND_KIND LMF_BACKEND_CPU_MOCK
#define CORE_BACKEND_NAME "cpu_mock"
#define CORE_WAVE_SIZE 1u
#define CORE_DEVICE_NAME "cpu-template-device"
#endif

struct LmfCore {
    uint32_t max_slots;
    uint32_t active_mask;
    uint32_t seq_lens[CORE_MAX_SLOTS];
    uint32_t snap_lens[CORE_MAX_SLOTS];
    char last_error[128];
};

static _Thread_local char g_thread_err[128] = "";

static void copy_str(char *dst, size_t dst_cap, const char *src) {
    size_t len = strlen(src);
    if (len >= dst_cap) {
        len = dst_cap - 1u;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static LmfStatus fail_core(LmfCore *core, LmfStatus code, const char *msg) {
    copy_str(core->last_error, sizeof(core->last_error), msg);
    return code;
}

static LmfStatus core_probe_caps(
    uint32_t device_index,
    LmfIsaCaps *out_isa,
    LmfDeviceCaps *out_dev
) {
    g_thread_err[0] = '\0';
    if (out_isa == NULL || out_dev == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "probe_caps received NULL output pointer");
        return LMF_ERR_INVALID_ARG;
    }
    if (device_index != 0u) {
        copy_str(g_thread_err, sizeof(g_thread_err), "template core only exposes device 0");
        return LMF_ERR_INVALID_ARG;
    }
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(LmfIsaCaps);
    out_isa->abi_version = LMF_ABI_VERSION;
    out_isa->backend_kind = CORE_BACKEND_KIND;
    out_isa->wave_size = CORE_WAVE_SIZE;

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(LmfDeviceCaps);
    out_dev->abi_version = LMF_ABI_VERSION;
    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = 1u;
    copy_str(out_dev->device_name, sizeof(out_dev->device_name), CORE_DEVICE_NAME);
    return LMF_OK;
}

static LmfStatus core_create(const LmfCoreCreateParams *params, LmfCore **out_core) {
    g_thread_err[0] = '\0';
    if (params == NULL || out_core == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "core_create received NULL pointer");
        return LMF_ERR_INVALID_ARG;
    }
    if (params->struct_size < (uint32_t)sizeof(LmfCoreCreateParams)) {
        copy_str(g_thread_err, sizeof(g_thread_err), "LmfCoreCreateParams.struct_size too small");
        return LMF_ERR_INVALID_ARG;
    }
    if ((params->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
        copy_str(g_thread_err, sizeof(g_thread_err), "ABI major version mismatch");
        return LMF_ERR_ABI_MISMATCH;
    }
    LmfCore *core = (LmfCore *)calloc(1u, sizeof(LmfCore));
    if (core == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "out of memory allocating LmfCore");
        return LMF_ERR_OUT_OF_MEMORY;
    }
    uint32_t req = params->max_batch_slots;
    core->max_slots = (req == 0u || req > CORE_MAX_SLOTS) ? CORE_MAX_SLOTS : req;
    *out_core = core;
    return LMF_OK;
}

static LmfStatus core_load_weights(LmfCore *core, const LmfWeightLoadParams *params) {
    if (core == NULL || params == NULL || params->model_dir == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (params->struct_size < (uint32_t)sizeof(LmfWeightLoadParams)) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "LmfWeightLoadParams.struct_size too small");
    }
    if ((params->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
        return fail_core(core, LMF_ERR_ABI_MISMATCH, "LmfWeightLoadParams ABI major mismatch");
    }
    core->last_error[0] = '\0';
    /* Replace with your weight loader (or opt into primitives/common/lmf_mmap_weights.h). */
    return LMF_OK;
}

static LmfStatus core_describe(const LmfCore *core, LmfModelDesc *out_desc) {
    if (core == NULL || out_desc == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = (uint32_t)sizeof(LmfModelDesc);
    out_desc->abi_version = LMF_ABI_VERSION;
    out_desc->execution_kind = LMF_EXEC_CAUSAL_LM;
    out_desc->weight_format = LMF_FMT_CUSTOM;
    out_desc->physical_layers = 1u;
    out_desc->execution_steps = 1u;
    out_desc->vocab_size = CORE_VOCAB_SIZE;
    out_desc->max_seq_len = CORE_MAX_SEQ_LEN;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->core_cap_flags = LMF_CORE_CAP_DETERMINISTIC;
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "{{NAME}}");
    return LMF_OK;
}

static LmfStatus core_capabilities_json(
    const LmfCore *core,
    char *buf,
    size_t buf_cap,
    size_t *out_len
) {
    static const char kJson[] =
        "{\"backend\":\"" CORE_BACKEND_NAME "\",\"lang\":\"c\",\"model_id\":\"{{NAME}}\"}";
    const size_t len = sizeof(kJson) - 1u;
    if (core == NULL || out_len == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    *out_len = len;
    if (buf == NULL || buf_cap < len + 1u) {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    memcpy(buf, kJson, len + 1u);
    return LMF_OK;
}

static void core_destroy(LmfCore *core) {
    free(core);
}

static const char *core_last_error(const LmfCore *core) {
    return (core == NULL) ? g_thread_err : core->last_error;
}

static LmfStatus core_slot_alloc(LmfCore *core, uint32_t *out_slot_id) {
    if (core == NULL || out_slot_id == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) == 0u) {
            core->active_mask |= (1u << i);
            core->seq_lens[i] = 0u;
            core->snap_lens[i] = 0u;
            *out_slot_id = i;
            return LMF_OK;
        }
    }
    return fail_core(core, LMF_ERR_NO_FREE_SLOTS, "no free slots");
}

static LmfStatus core_slot_free(LmfCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->active_mask &= ~(1u << slot_id);
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    return LMF_OK;
}

static LmfStatus core_slot_reset(LmfCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    return LMF_OK;
}

static LmfStatus core_slot_clone_cow(
    LmfCore *core,
    uint32_t src_slot_id,
    uint32_t prefix_tokens,
    uint32_t *out_dst_slot_id
) {
    (void)src_slot_id;
    (void)prefix_tokens;
    (void)out_dst_slot_id;
    return (core == NULL)
        ? LMF_ERR_INVALID_ARG
        : fail_core(core, LMF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core");
}

static LmfStatus core_slot_snapshot(LmfCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->snap_lens[slot_id] = core->seq_lens[slot_id];
    return LMF_OK;
}

static LmfStatus core_slot_commit_batch(
    LmfCore *core,
    const uint32_t *slot_ids,
    const uint32_t *accepted_tokens,
    uint32_t num_slots
) {
    if (core == NULL || (num_slots > 0u && (slot_ids == NULL || accepted_tokens == NULL))) {
        return LMF_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t id = slot_ids[i];
        if (id >= core->max_slots) {
            return LMF_ERR_INVALID_SLOT;
        }
        core->seq_lens[id] = core->snap_lens[id] + accepted_tokens[i];
    }
    return LMF_OK;
}

static LmfStatus core_slot_rollback(LmfCore *core, uint32_t slot_id) {
    if (core == NULL || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->seq_lens[slot_id] = core->snap_lens[slot_id];
    return LMF_OK;
}

static LmfStatus core_slot_spill(LmfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return (core == NULL)
        ? LMF_ERR_INVALID_ARG
        : fail_core(core, LMF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core");
}

static LmfStatus core_slot_restore(LmfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return (core == NULL)
        ? LMF_ERR_INVALID_ARG
        : fail_core(core, LMF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core");
}

static LmfStatus core_slot_stats(const LmfCore *core, LmfSlotStats *out_stats) {
    if (core == NULL || out_stats == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) != 0u) {
            ++active;
        }
    }
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = (uint32_t)sizeof(LmfSlotStats);
    out_stats->abi_version = LMF_ABI_VERSION;
    out_stats->active_slots = active;
    out_stats->free_slots = core->max_slots - active;
    return LMF_OK;
}

static LmfStatus core_step(
    LmfCore *core,
    const LmfStepInput *in,
    LmfStepOutput *out,
    LmfStepTelemetry *opt_tel
) {
    if (core == NULL || in == NULL || out == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (in->struct_size < (uint32_t)sizeof(LmfStepInput)
        || out->struct_size < (uint32_t)sizeof(LmfStepOutput)) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((in->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR
        || (out->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
        return fail_core(core, LMF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel != NULL) {
        if (opt_tel->struct_size < (uint32_t)sizeof(LmfStepTelemetry)) {
            return fail_core(core, LMF_ERR_INVALID_ARG, "LmfStepTelemetry.struct_size too small");
        }
        if ((opt_tel->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
            return fail_core(core, LMF_ERR_ABI_MISMATCH, "LmfStepTelemetry ABI major mismatch");
        }
    }
    if ((in->flags & (LMF_STEP_FLAG_RETURN_TOPK | LMF_STEP_FLAG_USE_MTP)) != 0u) {
        return fail_core(
            core,
            LMF_ERR_UNSUPPORTED,
            "LMF_STEP_FLAG_RETURN_TOPK and LMF_STEP_FLAG_USE_MTP are not implemented in starter core"
        );
    }
    if (in->mode != LMF_STEP_PREFILL
        && in->mode != LMF_STEP_DECODE
        && in->mode != LMF_STEP_VERIFY_REPLAY) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "unknown LmfStepMode");
    }
    if (in->num_slots == 0u) {
        if (in->total_tokens != 0u) {
            return fail_core(core, LMF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel != NULL) {
            opt_tel->graphs_replayed = 0u;
            opt_tel->total_launches = 0u;
            opt_tel->phases_written = 0u;
        }
        return LMF_OK;
    }
    if (in->slot_ids == NULL || in->pos_offsets == NULL || in->row_counts == NULL) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    /* Preflight all slots, token counts, bounds, and output capacities before mutating state. */
    uint64_t total_rows = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t id = in->slot_ids[i];
        uint32_t rc = in->row_counts[i];
        uint32_t pos = in->pos_offsets[i];
        if (id >= core->max_slots || (core->active_mask & (1u << id)) == 0u) {
            return fail_core(core, LMF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (in->mode == LMF_STEP_DECODE) {
            if (rc != 1u) {
                return fail_core(core, LMF_ERR_INVALID_ARG, "LMF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (rc == 0u) {
            return fail_core(core, LMF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (pos > CORE_MAX_SEQ_LEN || rc > CORE_MAX_SEQ_LEN - pos) {
            return fail_core(core, LMF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows += (uint64_t)rc;
    }
    if (total_rows != (uint64_t)in->total_tokens) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if (total_rows > 0u && in->token_ids == NULL) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    uint64_t required_out = 0u;
    if (in->mode == LMF_STEP_VERIFY_REPLAY) {
        required_out = total_rows;
    } else if (in->mode == LMF_STEP_DECODE
               || (in->flags & LMF_STEP_FLAG_PREFILL_NO_LOGITS) == 0u) {
        required_out = (uint64_t)in->num_slots;
    }
    if (required_out > 0u
        && (out->out_tokens == NULL || (uint64_t)out->out_tokens_cap < required_out)) {
        return fail_core(core, LMF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t id = in->slot_ids[i];
        uint32_t rc = in->row_counts[i];
        if (in->mode == LMF_STEP_VERIFY_REPLAY) {
            core->snap_lens[id] = core->seq_lens[id];
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t idx = cursor + r;
                out->out_tokens[idx] = (in->token_ids[idx] + 1u) % CORE_VOCAB_SIZE;
            }
        } else if (required_out > 0u) {
            uint32_t last_tok = in->token_ids[cursor + rc - 1u];
            out->out_tokens[i] = (last_tok + 1u) % CORE_VOCAB_SIZE;
        }
        core->seq_lens[id] = in->pos_offsets[i] + rc;
        cursor += rc;
    }

    if (opt_tel != NULL) {
        opt_tel->graphs_replayed = 0u;
        opt_tel->total_launches = 1u;
        opt_tel->phases_written = 0u;
    }
    return LMF_OK;
}

static const LmfCoreVtableV1 kCoreVtable = {
    .struct_size = (uint32_t)sizeof(LmfCoreVtableV1),
    .abi_version = LMF_ABI_VERSION,
    .probe_caps = core_probe_caps,
    .core_create = core_create,
    .core_load_weights = core_load_weights,
    .core_describe = core_describe,
    .core_capabilities_json = core_capabilities_json,
    .core_destroy = core_destroy,
    .core_last_error = core_last_error,
    .slot_alloc = core_slot_alloc,
    .slot_free = core_slot_free,
    .slot_reset = core_slot_reset,
    .slot_clone_cow = core_slot_clone_cow,
    .slot_snapshot = core_slot_snapshot,
    .slot_commit_batch = core_slot_commit_batch,
    .slot_rollback = core_slot_rollback,
    .slot_spill = core_slot_spill,
    .slot_restore = core_slot_restore,
    .slot_stats = core_slot_stats,
    .step = core_step,
    .draft_load = NULL,
    .draft_destroy = NULL,
    .draft_reset_slot = NULL,
    .draft_clone_slot = NULL,
    .draft_absorb = NULL,
    .draft_propose = NULL,
    .vision_encode = NULL,
    .vision_span_free = NULL
};

const LmfCoreVtableV1 *lmf_core_export_v1(void) {
    return &kCoreVtable;
}
