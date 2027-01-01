/*
 * q4_tp2_core_wrap.c — TP=2 C11 Model Core ABI entrypoint wrapper around q4_core.c.
 *
 * Adds additive v1.x extensions (`subframe.warmup.v1` and `subframe.core_limits.v1`)
 * on top of the shared q4_core.c vtable and `subframe.sampled_draft.v1` without
 * modifying examples/qwen4-35b-hip/src/q4_core.c.
 */
#include "subframe_ext.h"
#include <pthread.h>

#define sf_core_export_v1 q4_base_core_export_v1
#define sf_core_query_extension_v1 q4_base_query_extension_v1
#include "../../qwen4-35b-hip/src/q4_core.c"
#undef sf_core_export_v1
#undef sf_core_query_extension_v1

static SfStatus tp2_core_create(const SfCoreCreateParams *params, SfCore **out_core) {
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
    const uint32_t slot_cap = (core->topo.tp_size > 1u) ? 16u : 8u;
    core->max_slots = (params->max_batch_slots == 0u || params->max_batch_slots > slot_cap)
        ? slot_cap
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

static SfCoreVtableV1 g_tp2_vtable;
static pthread_once_t g_tp2_vtable_once = PTHREAD_ONCE_INIT;

static void tp2_vtable_init(void) {
    g_tp2_vtable = *q4_base_core_export_v1();
    g_tp2_vtable.core_create = tp2_core_create;
}

const SfCoreVtableV1 *sf_core_export_v1(void) {
    (void)pthread_once(&g_tp2_vtable_once, tp2_vtable_init);
    return &g_tp2_vtable;
}

#ifdef Q4_BACKEND_HIP
extern SfStatus q4_backend_warmup(
    Q4Backend *be, Q4DrafterBe *opt_dr,
    const SfWarmupParamsV1 *params, char *err, size_t err_cap
);
extern void q4_backend_query_limits(const Q4Backend *be, SfCoreLimitsV1 *out_limits);
#else
static SfStatus q4_backend_warmup(
    Q4Backend *be, Q4DrafterBe *opt_dr,
    const SfWarmupParamsV1 *params, char *err, size_t err_cap
) {
    (void)be; (void)opt_dr; (void)params; (void)err; (void)err_cap;
    return SF_OK;
}
static void q4_backend_query_limits(const Q4Backend *be, SfCoreLimitsV1 *out_limits) {
    (void)be;
    out_limits->max_verify_tokens = 64u;
    out_limits->max_logit_rows = 64u;
    out_limits->max_prefill_tokens = 0u;
    out_limits->flags = 0u;
}
#endif

static SfStatus core_warmup(
    SfCore *core,
    SfDrafter *opt_drafter,
    const SfWarmupParamsV1 *params
) {
    if (core == NULL || params == NULL) {
        return fail_core(core, SF_ERR_INVALID_ARG, "core_warmup received NULL argument");
    }
    if (params->struct_size < (uint32_t)sizeof(SfWarmupParamsV1)) {
        return fail_core(core, SF_ERR_INVALID_ARG, "SfWarmupParamsV1.struct_size too small");
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return fail_core(core, SF_ERR_ABI_MISMATCH, "SfWarmupParamsV1 ABI major mismatch");
    }
    if ((params->flags & ~SF_WARMUP_FLAG_DETERMINISTIC) != 0u) {
        return fail_core(core, SF_ERR_INVALID_ARG, "unknown SfWarmupParamsV1 flags");
    }
    if (core->weights_loaded == 0u) {
        return fail_core(core, SF_ERR_WEIGHTS, "core_warmup called before core_load_weights");
    }
    core->last_error[0] = '\0';
    return q4_backend_warmup(
        core->be,
        (opt_drafter != NULL) ? opt_drafter->be : NULL,
        params,
        core->last_error,
        sizeof(core->last_error)
    );
}

static SfStatus core_query_limits(const SfCore *core, SfCoreLimitsV1 *out_limits) {
    if (core == NULL || out_limits == NULL) return SF_ERR_INVALID_ARG;
    if (out_limits->struct_size < (uint32_t)sizeof(SfCoreLimitsV1)) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_limits, 0, sizeof(*out_limits));
    out_limits->struct_size = (uint32_t)sizeof(SfCoreLimitsV1);
    out_limits->abi_version = SF_ABI_VERSION;
    q4_backend_query_limits(core->be, out_limits);
    return SF_OK;
}

static const SfWarmupExtV1 g_warmup_ext = {
    .header = {
        .struct_size = (uint32_t)sizeof(SfWarmupExtV1),
        .abi_version = SF_ABI_VERSION,
    },
    .core_warmup = core_warmup,
};

static const SfCoreLimitsExtV1 g_core_limits_ext = {
    .header = {
        .struct_size = (uint32_t)sizeof(SfCoreLimitsExtV1),
        .abi_version = SF_ABI_VERSION,
    },
    .core_query_limits = core_query_limits,
};

const void *sf_core_query_extension_v1(const char *ext_id) {
    if (ext_id == NULL) return NULL;
    if (strcmp(ext_id, SF_EXT_WARMUP_V1) == 0) return &g_warmup_ext;
    if (strcmp(ext_id, SF_EXT_CORE_LIMITS_V1) == 0) return &g_core_limits_ext;
    return q4_base_query_extension_v1(ext_id);
}
