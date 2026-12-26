/*
 * qwen35b_core.c — LmFrame v1.0 C11 Model Core ABI entrypoint (`lmf_core_export_v1`).
 *
 * Strictly delegates execution to the selected backend (`qwen35b_cuda.cu` for
 * BACKEND=cuda, or `qwen35b_cpu_smoke.c` for CPU-only CI ABI verification).
 */
#include "lmframe_core.h"
#include "qwen35b_safetensors.h"
#include "qwen35b_types.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct LmfCore {
    uint32_t    device_index;
    uint32_t    max_slots;
    uint32_t    max_seq_len;
    uint32_t    weights_loaded;
    QwenConfig  cfg;
    QwenStIndex st;
    QwenBackend *be;
    char        last_error[QWEN_ERR_CAP];
};

static _Thread_local char g_thread_err[QWEN_ERR_CAP] = "";

static void copy_str(char *dst, size_t cap, const char *src) {
    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static LmfStatus fail_core(LmfCore *core, LmfStatus code, const char *msg) {
    if (core != NULL) {
        copy_str(core->last_error, sizeof(core->last_error), msg);
    } else {
        copy_str(g_thread_err, sizeof(g_thread_err), msg);
    }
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
    return qwen_backend_probe_caps(device_index, out_isa, out_dev, g_thread_err, sizeof(g_thread_err));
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
    qwen_config_init_defaults(&core->cfg);
    core->device_index = params->device_index;
    core->max_slots = (params->max_batch_slots == 0u || params->max_batch_slots > QWEN_MAX_SLOTS)
        ? 8u
        : params->max_batch_slots;
    core->max_seq_len = (params->max_seq_len == 0u) ? 32768u : params->max_seq_len;

    LmfStatus st = qwen_backend_create(
        core->device_index,
        core->max_slots,
        core->max_seq_len,
        &core->be,
        g_thread_err,
        sizeof(g_thread_err)
    );
    if (st != LMF_OK) {
        free(core);
        return st;
    }
    *out_core = core;
    return LMF_OK;
}

static LmfStatus core_load_weights(LmfCore *core, const LmfWeightLoadParams *params) {
    if (core == NULL || params == NULL || params->model_dir == NULL) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "core_load_weights received NULL argument");
    }
    core->last_error[0] = '\0';
    qwen_st_close(&core->st);

    int cfg_found = 0;
    LmfStatus st = qwen_config_load(
        params->model_dir, &core->cfg, &cfg_found, core->last_error, sizeof(core->last_error)
    );
    if (st != LMF_OK) {
        return st;
    }

    int is_mock_dir = (strcmp(params->model_dir, "mock/weights") == 0
                       || strcmp(params->model_dir, "mock") == 0);
    if (cfg_found == 0 && !is_mock_dir) {
        return fail_core(core, LMF_ERR_IO, "config.json not found in model_dir");
    }

    int has_real_weights = 0;
    if (cfg_found != 0 && !is_mock_dir) {
        st = qwen_st_open(
            params->model_dir, &core->cfg, &core->st, core->last_error, sizeof(core->last_error)
        );
        if (st != LMF_OK) {
            return st;
        }
        has_real_weights = 1;
    }

    st = qwen_backend_load_weights(
        core->be,
        params->model_dir,
        &core->cfg,
        &core->st,
        has_real_weights,
        core->last_error,
        sizeof(core->last_error)
    );
    if (st != LMF_OK) {
        qwen_st_close(&core->st);
        return st;
    }
    core->weights_loaded = 1u;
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
    out_desc->weight_format = (core->st.has_fp8_experts != 0u) ? LMF_FMT_FP8_BLOCK128 : LMF_FMT_BF16;
    out_desc->physical_layers = core->cfg.num_layers;
    out_desc->execution_steps = core->cfg.num_layers;
    out_desc->vocab_size = core->cfg.vocab_size;
    out_desc->max_seq_len = core->max_seq_len;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->max_draft_width = 0u;
    out_desc->vision_placement = LMF_VISION_NONE;
    out_desc->state_flags = LMF_STATE_PAGED_KV
                          | LMF_STATE_RECURRENT_SSM
                          | LMF_STATE_RECURRENT_REPLAY
                          | LMF_STATE_CONV_RING
                          | LMF_STATE_PLE_CONV;
    out_desc->core_cap_flags = LMF_CORE_CAP_SLOT_COW
                             | LMF_CORE_CAP_LOGITS_TOPK
                             | LMF_CORE_CAP_DETERMINISTIC;
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "qwen35b-cuda");
    qwen_backend_describe(core->be, out_desc);
    return LMF_OK;
}

static LmfStatus core_capabilities_json(
    const LmfCore *core,
    char *buf,
    size_t buf_cap,
    size_t *out_len
) {
    if (core == NULL || out_len == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    char tmp[512];
    size_t len = qwen_backend_caps_json(core->be, tmp, sizeof(tmp));
    *out_len = len;
    if (buf == NULL || buf_cap < len + 1u) {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    memcpy(buf, tmp, len + 1u);
    return LMF_OK;
}

static void core_destroy(LmfCore *core) {
    if (core == NULL) {
        return;
    }
    qwen_backend_destroy(core->be);
    qwen_st_close(&core->st);
    free(core);
}

static const char *core_last_error(const LmfCore *core) {
    return (core == NULL) ? g_thread_err : core->last_error;
}

static LmfStatus core_slot_alloc(LmfCore *core, uint32_t *out_slot_id) {
    if (core == NULL || out_slot_id == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    core->last_error[0] = '\0';
    return qwen_backend_slot_alloc(core->be, out_slot_id, core->last_error, sizeof(core->last_error));
}

static LmfStatus core_slot_free(LmfCore *core, uint32_t slot_id) {
    if (core == NULL) return LMF_ERR_INVALID_ARG;
    return qwen_backend_slot_free(core->be, slot_id);
}

static LmfStatus core_slot_reset(LmfCore *core, uint32_t slot_id) {
    if (core == NULL) return LMF_ERR_INVALID_ARG;
    return qwen_backend_slot_reset(core->be, slot_id);
}

static LmfStatus core_slot_clone_cow(
    LmfCore *core,
    uint32_t src_slot_id,
    uint32_t prefix_tokens,
    uint32_t *out_dst_slot_id
) {
    if (core == NULL || out_dst_slot_id == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    core->last_error[0] = '\0';
    return qwen_backend_slot_clone_cow(
        core->be, src_slot_id, prefix_tokens, out_dst_slot_id, core->last_error, sizeof(core->last_error)
    );
}

static LmfStatus core_slot_snapshot(LmfCore *core, uint32_t slot_id) {
    if (core == NULL) return LMF_ERR_INVALID_ARG;
    return qwen_backend_slot_snapshot(core->be, slot_id);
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
    return qwen_backend_slot_commit_batch(core->be, slot_ids, accepted_tokens, num_slots);
}

static LmfStatus core_slot_rollback(LmfCore *core, uint32_t slot_id) {
    if (core == NULL) return LMF_ERR_INVALID_ARG;
    return qwen_backend_slot_rollback(core->be, slot_id);
}

static LmfStatus core_slot_spill(LmfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return fail_core(core, LMF_ERR_UNSUPPORTED, "slot_spill is not enabled in qwen35b-cuda");
}

static LmfStatus core_slot_restore(LmfCore *core, uint32_t slot_id) {
    (void)slot_id;
    return fail_core(core, LMF_ERR_UNSUPPORTED, "slot_restore is not enabled in qwen35b-cuda");
}

static LmfStatus core_slot_stats(const LmfCore *core, LmfSlotStats *out_stats) {
    if (core == NULL || out_stats == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = (uint32_t)sizeof(LmfSlotStats);
    out_stats->abi_version = LMF_ABI_VERSION;
    return qwen_backend_slot_stats(core->be, out_stats);
}

static LmfStatus core_step(
    LmfCore *core,
    const LmfStepInput *in,
    LmfStepOutput *out,
    LmfStepTelemetry *opt_tel
) {
    if (core == NULL || in == NULL || out == NULL) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "step received NULL pointer");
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
            return fail_core(core, LMF_ERR_INVALID_ARG, "opt_tel struct_size too small");
        }
        if ((opt_tel->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
            return fail_core(core, LMF_ERR_ABI_MISMATCH, "opt_tel ABI major mismatch");
        }
    }
    if (in->mode != LMF_STEP_PREFILL
        && in->mode != LMF_STEP_DECODE
        && in->mode != LMF_STEP_VERIFY_REPLAY) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "unknown LmfStepMode");
    }
    if ((in->flags & LMF_STEP_FLAG_USE_MTP) != 0u) {
        return fail_core(core, LMF_ERR_UNSUPPORTED, "LMF_STEP_FLAG_USE_MTP not supported");
    }
    if (in->num_slots > 0u
        && (in->slot_ids == NULL || in->pos_offsets == NULL || in->row_counts == NULL)) {
        return fail_core(core, LMF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }
    uint64_t total_rows = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        if (in->mode == LMF_STEP_DECODE) {
            if (in->row_counts[i] != 1u) {
                return fail_core(core, LMF_ERR_INVALID_ARG, "LMF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (in->row_counts[i] == 0u) {
            return fail_core(core, LMF_ERR_INVALID_ARG, "row_counts[i] must be > 0");
        }
        total_rows += (uint64_t)in->row_counts[i];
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
    if ((in->flags & LMF_STEP_FLAG_RETURN_TOPK) != 0u) {
        if (in->top_k == 0u || in->top_k > QWEN_TOPK_MAX) {
            return fail_core(core, LMF_ERR_INVALID_ARG, "RETURN_TOPK top_k must be in 1..64");
        }
        uint64_t required_topk_rows = 0u;
        if (in->mode == LMF_STEP_VERIFY_REPLAY) {
            required_topk_rows = total_rows;
        } else if (in->mode == LMF_STEP_DECODE) {
            required_topk_rows = (uint64_t)in->num_slots;
        } else if ((in->flags & LMF_STEP_FLAG_ALL_ROW_LOGITS) != 0u) {
            required_topk_rows = total_rows;
        } else if ((in->flags & LMF_STEP_FLAG_PREFILL_NO_LOGITS) == 0u) {
            required_topk_rows = (uint64_t)in->num_slots;
        }
        if (required_topk_rows > 0u) {
            if (out->out_top_ids == NULL || out->out_top_logits == NULL
                || out->out_row_lse == NULL) {
                return fail_core(core, LMF_ERR_INVALID_ARG, "RETURN_TOPK requires non-NULL output buffers");
            }
            if ((uint64_t)out->out_topk_rows_cap < required_topk_rows) {
                return fail_core(core, LMF_ERR_BUFFER_TOO_SMALL, "out_topk_rows_cap too small");
            }
        }
    }
    core->last_error[0] = '\0';
    return qwen_backend_step(core->be, in, out, opt_tel, core->last_error, sizeof(core->last_error));
}

static const LmfCoreVtableV1 kQwenCoreVtable = {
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
    return &kQwenCoreVtable;
}
