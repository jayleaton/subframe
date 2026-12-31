/*
 * {{NAME}} — SubFrame C11 model core (CPU + CUDA backend modes).
 *
 * Implements include/subframe_core.h v1.0 (`sf_core_export_v1`).
 * Build with `make` (default BACKEND={{BACKEND}}) or `make BACKEND=cuda`.
 */
#include "subframe_core.h"

#include <stdlib.h>
#include <string.h>

#define CORE_MAX_SLOTS 16u
#define CORE_VOCAB_SIZE 32768u
#define CORE_MAX_SEQ_LEN 4096u
#define CORE_SUPPORTED_STEP_FLAGS \
    (SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_CAPTURE_PHASE | SF_STEP_FLAG_PREFILL_NO_LOGITS)

#if defined(SF_TEMPLATE_BACKEND_CUDA)
#define CORE_BACKEND_KIND SF_BACKEND_CUDA
#define CORE_BACKEND_NAME "cuda"
#define CORE_WAVE_SIZE 32u
#define CORE_DEVICE_NAME "cuda-template-device"
#else
#define CORE_BACKEND_KIND SF_BACKEND_CPU_MOCK
#define CORE_BACKEND_NAME "cpu_mock"
#define CORE_WAVE_SIZE 1u
#define CORE_DEVICE_NAME "cpu-template-device"
#endif

struct SfCore {
    uint32_t max_slots;
    uint32_t active_mask;
    uint32_t seq_lens[CORE_MAX_SLOTS];
    uint32_t snap_lens[CORE_MAX_SLOTS];
    uint32_t verified_counts[CORE_MAX_SLOTS];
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

static SfStatus fail_core(SfCore *core, SfStatus code, const char *msg) {
    copy_str(core->last_error, sizeof(core->last_error), msg);
    return code;
}

static SfStatus check_out_header(uint32_t struct_size, uint32_t abi_version, size_t min_size) {
    if (struct_size < (uint32_t)min_size) {
        return SF_ERR_INVALID_ARG;
    }
    if (abi_version != 0u && (abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return SF_ERR_ABI_MISMATCH;
    }
    return SF_OK;
}

static SfStatus core_probe_caps(
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev
) {
    g_thread_err[0] = '\0';
    if (out_isa == NULL || out_dev == NULL) {
        copy_str(g_thread_err, sizeof(g_thread_err), "probe_caps received NULL output pointer");
        return SF_ERR_INVALID_ARG;
    }
    SfStatus st = check_out_header(out_isa->struct_size, out_isa->abi_version, sizeof(SfIsaCaps));
    if (st != SF_OK) {
        copy_str(g_thread_err, sizeof(g_thread_err), "invalid SfIsaCaps header");
        return st;
    }
    st = check_out_header(out_dev->struct_size, out_dev->abi_version, sizeof(SfDeviceCaps));
    if (st != SF_OK) {
        copy_str(g_thread_err, sizeof(g_thread_err), "invalid SfDeviceCaps header");
        return st;
    }
    if (device_index != 0u) {
        copy_str(g_thread_err, sizeof(g_thread_err), "template core only exposes device 0");
        return SF_ERR_INVALID_ARG;
    }
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(SfIsaCaps);
    out_isa->abi_version = SF_ABI_VERSION;
    out_isa->backend_kind = CORE_BACKEND_KIND;
    out_isa->wave_size = CORE_WAVE_SIZE;

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(SfDeviceCaps);
    out_dev->abi_version = SF_ABI_VERSION;
    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = 1u;
    copy_str(out_dev->device_name, sizeof(out_dev->device_name), CORE_DEVICE_NAME);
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
    uint32_t req = params->max_batch_slots;
    core->max_slots = (req == 0u || req > CORE_MAX_SLOTS) ? CORE_MAX_SLOTS : req;
    *out_core = core;
    return SF_OK;
}

static SfStatus core_load_weights(SfCore *core, const SfWeightLoadParams *params) {
    if (core == NULL || params == NULL || params->model_dir == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (params->struct_size < (uint32_t)sizeof(SfWeightLoadParams)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return fail_core(core, SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }
    core->last_error[0] = '\0';
    /* Replace with your weight loader (or opt into primitives/common/sf_mmap_weights.h). */
    return SF_OK;
}

static SfStatus core_describe(const SfCore *core, SfModelDesc *out_desc) {
    if (core == NULL || out_desc == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    SfStatus st = check_out_header(out_desc->struct_size, out_desc->abi_version, sizeof(SfModelDesc));
    if (st != SF_OK) {
        return st;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = (uint32_t)sizeof(SfModelDesc);
    out_desc->abi_version = SF_ABI_VERSION;
    out_desc->execution_kind = SF_EXEC_CAUSAL_LM;
    out_desc->weight_format = SF_FMT_CUSTOM;
    out_desc->physical_layers = 1u;
    out_desc->execution_steps = 1u;
    out_desc->vocab_size = CORE_VOCAB_SIZE;
    out_desc->max_seq_len = CORE_MAX_SEQ_LEN;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->core_cap_flags = SF_CORE_CAP_DETERMINISTIC;
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "{{NAME}}");
    return SF_OK;
}

static SfStatus core_capabilities_json(
    const SfCore *core,
    char *buf,
    size_t buf_cap,
    size_t *out_len
) {
    static const char kJson[] =
        "{\"backend\":\"" CORE_BACKEND_NAME "\",\"lang\":\"c\",\"model_id\":\"{{NAME}}\"}";
    const size_t len = sizeof(kJson) - 1u;
    if (core == NULL || out_len == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    *out_len = len;
    if (buf == NULL || buf_cap < len + 1u) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    memcpy(buf, kJson, len + 1u);
    return SF_OK;
}

static void core_destroy(SfCore *core) {
    free(core);
}

static const char *core_last_error(const SfCore *core) {
    return (core == NULL) ? g_thread_err : core->last_error;
}

static SfStatus core_slot_alloc(SfCore *core, uint32_t *out_slot_id) {
    if (core == NULL || out_slot_id == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) == 0u) {
            core->active_mask |= (1u << i);
            core->seq_lens[i] = 0u;
            core->snap_lens[i] = 0u;
            core->verified_counts[i] = 0u;
            *out_slot_id = i;
            return SF_OK;
        }
    }
    return fail_core(core, SF_ERR_NO_FREE_SLOTS, "no free slots");
}

static SfStatus core_slot_free(SfCore *core, uint32_t slot_id) {
    if (core == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return fail_core(core, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->active_mask &= ~(1u << slot_id);
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    core->verified_counts[slot_id] = 0u;
    return SF_OK;
}

static SfStatus core_slot_reset(SfCore *core, uint32_t slot_id) {
    if (core == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return fail_core(core, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    core->verified_counts[slot_id] = 0u;
    return SF_OK;
}

static SfStatus core_slot_clone_cow(
    SfCore *core,
    uint32_t src_slot_id,
    uint32_t prefix_tokens,
    uint32_t *out_dst_slot_id
) {
    (void)src_slot_id;
    (void)prefix_tokens;
    (void)out_dst_slot_id;
    return (core == NULL)
        ? SF_ERR_INVALID_ARG
        : fail_core(core, SF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core");
}

static SfStatus core_slot_snapshot(SfCore *core, uint32_t slot_id) {
    if (core == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return fail_core(core, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->snap_lens[slot_id] = core->seq_lens[slot_id];
    return SF_OK;
}

static SfStatus core_slot_commit_batch(
    SfCore *core,
    const uint32_t *slot_ids,
    const uint32_t *accepted_tokens,
    uint32_t num_slots
) {
    if (core == NULL || (num_slots > 0u && (slot_ids == NULL || accepted_tokens == NULL))) {
        return SF_ERR_INVALID_ARG;
    }
    /* Preflight all entries before mutating any slot so failures leave state untouched. */
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t id = slot_ids[i];
        uint32_t acc = accepted_tokens[i];
        if (id >= core->max_slots || (core->active_mask & (1u << id)) == 0u) {
            return fail_core(core, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (slot_ids[j] == id) {
                return fail_core(core, SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
            }
        }
        if (core->verified_counts[id] == 0u) {
            return fail_core(core, SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending verify");
        }
        if (acc > core->verified_counts[id]) {
            return fail_core(core, SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        }
        if (core->snap_lens[id] > CORE_MAX_SEQ_LEN || acc > CORE_MAX_SEQ_LEN - core->snap_lens[id]) {
            return fail_core(core, SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t id = slot_ids[i];
        core->seq_lens[id] = core->snap_lens[id] + accepted_tokens[i];
        core->verified_counts[id] = 0u;
    }
    return SF_OK;
}

static SfStatus core_slot_rollback(SfCore *core, uint32_t slot_id) {
    if (core == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return fail_core(core, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->seq_lens[slot_id] = core->snap_lens[slot_id];
    core->verified_counts[slot_id] = 0u;
    return SF_OK;
}

static SfStatus core_slot_spill(SfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return (core == NULL)
        ? SF_ERR_INVALID_ARG
        : fail_core(core, SF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core");
}

static SfStatus core_slot_restore(SfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return (core == NULL)
        ? SF_ERR_INVALID_ARG
        : fail_core(core, SF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core");
}

static SfStatus core_slot_stats(const SfCore *core, SfSlotStats *out_stats) {
    if (core == NULL || out_stats == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    SfStatus st = check_out_header(out_stats->struct_size, out_stats->abi_version, sizeof(SfSlotStats));
    if (st != SF_OK) {
        return st;
    }
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) != 0u) {
            ++active;
        }
    }
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = (uint32_t)sizeof(SfSlotStats);
    out_stats->abi_version = SF_ABI_VERSION;
    out_stats->active_slots = active;
    out_stats->free_slots = core->max_slots - active;
    return SF_OK;
}

static SfStatus core_step(
    SfCore *core,
    const SfStepInput *in,
    SfStepOutput *out,
    SfStepTelemetry *opt_tel
) {
    if (core == NULL || in == NULL || out == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (in->struct_size < (uint32_t)sizeof(SfStepInput)
        || out->struct_size < (uint32_t)sizeof(SfStepOutput)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((in->abi_version >> 16u) != SF_ABI_VERSION_MAJOR
        || (out->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return fail_core(core, SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel != NULL) {
        if (opt_tel->struct_size < (uint32_t)sizeof(SfStepTelemetry)) {
            return fail_core(core, SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        }
        if ((opt_tel->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
            return fail_core(core, SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
        }
    }
    if ((in->flags & ~CORE_SUPPORTED_STEP_FLAGS) != 0u) {
        return fail_core(
            core,
            SF_ERR_UNSUPPORTED,
            "unsupported or unknown SF_STEP_FLAG_* bit in starter core"
        );
    }
    if (in->mode != SF_STEP_PREFILL
        && in->mode != SF_STEP_DECODE
        && in->mode != SF_STEP_VERIFY_REPLAY) {
        return fail_core(core, SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }
    if (in->num_slots == 0u) {
        if (in->total_tokens != 0u) {
            return fail_core(core, SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel != NULL) {
            opt_tel->graphs_replayed = 0u;
            opt_tel->total_launches = 0u;
            opt_tel->phases_written = 0u;
        }
        return SF_OK;
    }
    if (in->slot_ids == NULL || in->pos_offsets == NULL || in->row_counts == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    /* Preflight all slots, token counts, bounds, and output capacities before mutating state. */
    uint64_t total_rows = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t id = in->slot_ids[i];
        uint32_t rc = in->row_counts[i];
        uint32_t pos = in->pos_offsets[i];
        if (id >= core->max_slots || (core->active_mask & (1u << id)) == 0u) {
            return fail_core(core, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (in->mode == SF_STEP_DECODE) {
            if (rc != 1u) {
                return fail_core(core, SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (rc == 0u) {
            return fail_core(core, SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (pos > CORE_MAX_SEQ_LEN || rc > CORE_MAX_SEQ_LEN - pos) {
            return fail_core(core, SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows += (uint64_t)rc;
    }
    if (total_rows != (uint64_t)in->total_tokens) {
        return fail_core(core, SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if (total_rows > 0u && in->token_ids == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    uint64_t required_out = 0u;
    if (in->mode == SF_STEP_VERIFY_REPLAY) {
        required_out = total_rows;
    } else if (in->mode == SF_STEP_DECODE
               || (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) == 0u) {
        required_out = (uint64_t)in->num_slots;
    }
    if (required_out > 0u
        && (out->out_tokens == NULL || (uint64_t)out->out_tokens_cap < required_out)) {
        return fail_core(core, SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t id = in->slot_ids[i];
        uint32_t rc = in->row_counts[i];
        if (in->mode == SF_STEP_VERIFY_REPLAY) {
            core->snap_lens[id] = core->seq_lens[id];
            core->verified_counts[id] = rc;
            for (uint32_t r = 0u; r < rc; ++r) {
                uint32_t idx = cursor + r;
                out->out_tokens[idx] = (in->token_ids[idx] + 1u) % CORE_VOCAB_SIZE;
            }
        } else {
            core->verified_counts[id] = 0u;
            if (required_out > 0u) {
                uint32_t last_tok = in->token_ids[cursor + rc - 1u];
                out->out_tokens[i] = (last_tok + 1u) % CORE_VOCAB_SIZE;
            }
        }
        core->seq_lens[id] = in->pos_offsets[i] + rc;
        cursor += rc;
    }

    if (opt_tel != NULL) {
        opt_tel->graphs_replayed = 0u;
        opt_tel->total_launches = 1u;
        opt_tel->phases_written = 0u;
    }
    return SF_OK;
}

static const SfCoreVtableV1 kCoreVtable = {
    .struct_size = (uint32_t)sizeof(SfCoreVtableV1),
    .abi_version = SF_ABI_VERSION,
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
    .draft_spill = NULL,
    .draft_restore = NULL,
    .vision_encode = NULL,
    .vision_span_free = NULL
};

const SfCoreVtableV1 *sf_core_export_v1(void) {
    return &kCoreVtable;
}
