/*
 * {{NAME}} — LmFrame C++17 model core (CUDA / HIP / Metal / CPU backend modes).
 *
 * Implements include/lmframe_core.h v1.0 (`lmf_core_export_v1`).
 * Build with `make`, `make BACKEND=cuda`, `make BACKEND=hip`, or `make BACKEND=metal`.
 */
#include "lmframe_core.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <new>

namespace {

constexpr uint32_t kMaxSlots = 16u;
constexpr uint32_t kVocabSize = 32768u;
constexpr uint32_t kMaxSeqLen = 4096u;

#if defined(LMF_TEMPLATE_BACKEND_CUDA)
constexpr uint32_t kBackendKind = LMF_BACKEND_CUDA;
constexpr const char *kBackendName = "cuda";
constexpr uint32_t kWaveSize = 32u;
constexpr const char *kDeviceName = "cuda-cpp-template-device";
#elif defined(LMF_TEMPLATE_BACKEND_HIP)
constexpr uint32_t kBackendKind = LMF_BACKEND_HIP;
constexpr const char *kBackendName = "hip";
constexpr uint32_t kWaveSize = 32u;
constexpr const char *kDeviceName = "hip-cpp-template-device";
#elif defined(LMF_TEMPLATE_BACKEND_METAL)
constexpr uint32_t kBackendKind = LMF_BACKEND_METAL;
constexpr const char *kBackendName = "metal";
constexpr uint32_t kWaveSize = 32u;
constexpr const char *kDeviceName = "metal-cpp-template-device";
#else
constexpr uint32_t kBackendKind = LMF_BACKEND_CPU_MOCK;
constexpr const char *kBackendName = "cpu_mock";
constexpr uint32_t kWaveSize = 1u;
constexpr const char *kDeviceName = "cpu-cpp-template-device";
#endif

thread_local char g_thread_err[128] = "";

void copy_str(char *dst, size_t dst_cap, const char *src) noexcept {
    size_t len = std::strlen(src);
    if (len >= dst_cap) {
        len = dst_cap - 1u;
    }
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

} // namespace

struct LmfCore {
    uint32_t max_slots = kMaxSlots;
    uint32_t active_mask = 0u;
    std::array<uint32_t, kMaxSlots> seq_lens{};
    std::array<uint32_t, kMaxSlots> snap_lens{};
    char last_error[128]{};

    LmfStatus fail(LmfStatus code, const char *msg) noexcept {
        copy_str(last_error, sizeof(last_error), msg);
        return code;
    }
};

namespace {

LmfStatus core_probe_caps(
    uint32_t device_index,
    LmfIsaCaps *out_isa,
    LmfDeviceCaps *out_dev
) noexcept {
    g_thread_err[0] = '\0';
    if (out_isa == nullptr || out_dev == nullptr) {
        copy_str(g_thread_err, sizeof(g_thread_err), "probe_caps received NULL output pointer");
        return LMF_ERR_INVALID_ARG;
    }
    if (device_index != 0u) {
        copy_str(g_thread_err, sizeof(g_thread_err), "template core only exposes device 0");
        return LMF_ERR_INVALID_ARG;
    }
    std::memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = static_cast<uint32_t>(sizeof(LmfIsaCaps));
    out_isa->abi_version = LMF_ABI_VERSION;
    out_isa->backend_kind = kBackendKind;
    out_isa->wave_size = kWaveSize;

    std::memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = static_cast<uint32_t>(sizeof(LmfDeviceCaps));
    out_dev->abi_version = LMF_ABI_VERSION;
    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = 1u;
    copy_str(out_dev->device_name, sizeof(out_dev->device_name), kDeviceName);
    return LMF_OK;
}

LmfStatus core_create(const LmfCoreCreateParams *params, LmfCore **out_core) noexcept {
    g_thread_err[0] = '\0';
    if (params == nullptr || out_core == nullptr) {
        copy_str(g_thread_err, sizeof(g_thread_err), "core_create received NULL pointer");
        return LMF_ERR_INVALID_ARG;
    }
    if (params->struct_size < static_cast<uint32_t>(sizeof(LmfCoreCreateParams))) {
        copy_str(g_thread_err, sizeof(g_thread_err), "LmfCoreCreateParams.struct_size too small");
        return LMF_ERR_INVALID_ARG;
    }
    if ((params->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
        copy_str(g_thread_err, sizeof(g_thread_err), "ABI major version mismatch");
        return LMF_ERR_ABI_MISMATCH;
    }
    auto *core = new (std::nothrow) LmfCore();
    if (core == nullptr) {
        copy_str(g_thread_err, sizeof(g_thread_err), "out of memory allocating LmfCore");
        return LMF_ERR_OUT_OF_MEMORY;
    }
    const uint32_t req = params->max_batch_slots;
    core->max_slots = (req == 0u || req > kMaxSlots) ? kMaxSlots : req;
    *out_core = core;
    return LMF_OK;
}

LmfStatus core_load_weights(LmfCore *core, const LmfWeightLoadParams *params) noexcept {
    if (core == nullptr || params == nullptr || params->model_dir == nullptr) {
        return LMF_ERR_INVALID_ARG;
    }
    if (params->struct_size < static_cast<uint32_t>(sizeof(LmfWeightLoadParams))) {
        return core->fail(LMF_ERR_INVALID_ARG, "LmfWeightLoadParams.struct_size too small");
    }
    if ((params->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
        return core->fail(LMF_ERR_ABI_MISMATCH, "LmfWeightLoadParams ABI major mismatch");
    }
    core->last_error[0] = '\0';
    return LMF_OK;
}

LmfStatus core_describe(const LmfCore *core, LmfModelDesc *out_desc) noexcept {
    if (core == nullptr || out_desc == nullptr) {
        return LMF_ERR_INVALID_ARG;
    }
    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = static_cast<uint32_t>(sizeof(LmfModelDesc));
    out_desc->abi_version = LMF_ABI_VERSION;
    out_desc->execution_kind = LMF_EXEC_CAUSAL_LM;
    out_desc->weight_format = LMF_FMT_CUSTOM;
    out_desc->physical_layers = 1u;
    out_desc->execution_steps = 1u;
    out_desc->vocab_size = kVocabSize;
    out_desc->max_seq_len = kMaxSeqLen;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->core_cap_flags = LMF_CORE_CAP_DETERMINISTIC;
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "{{NAME}}");
    return LMF_OK;
}

LmfStatus core_capabilities_json(
    const LmfCore *core,
    char *buf,
    size_t buf_cap,
    size_t *out_len
) noexcept {
    if (core == nullptr || out_len == nullptr) {
        return LMF_ERR_INVALID_ARG;
    }
    const char *prefix = "{\"backend\":\"";
    const char *mid = "\",\"lang\":\"cpp\",\"model_id\":\"{{NAME}}\"}";
    const size_t p_len = std::strlen(prefix);
    const size_t b_len = std::strlen(kBackendName);
    const size_t m_len = std::strlen(mid);
    const size_t len = p_len + b_len + m_len;
    *out_len = len;
    if (buf == nullptr || buf_cap < len + 1u) {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    std::memcpy(buf, prefix, p_len);
    std::memcpy(buf + p_len, kBackendName, b_len);
    std::memcpy(buf + p_len + b_len, mid, m_len + 1u);
    return LMF_OK;
}

void core_destroy(LmfCore *core) noexcept {
    delete core;
}

const char *core_last_error(const LmfCore *core) noexcept {
    return (core == nullptr) ? g_thread_err : core->last_error;
}

LmfStatus core_slot_alloc(LmfCore *core, uint32_t *out_slot_id) noexcept {
    if (core == nullptr || out_slot_id == nullptr) {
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
    return core->fail(LMF_ERR_NO_FREE_SLOTS, "no free slots");
}

LmfStatus core_slot_free(LmfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->active_mask &= ~(1u << slot_id);
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    return LMF_OK;
}

LmfStatus core_slot_reset(LmfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    return LMF_OK;
}

LmfStatus core_slot_clone_cow(
    LmfCore *core,
    uint32_t,
    uint32_t,
    uint32_t *
) noexcept {
    return (core == nullptr)
        ? LMF_ERR_INVALID_ARG
        : core->fail(LMF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core");
}

LmfStatus core_slot_snapshot(LmfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->snap_lens[slot_id] = core->seq_lens[slot_id];
    return LMF_OK;
}

LmfStatus core_slot_commit_batch(
    LmfCore *core,
    const uint32_t *slot_ids,
    const uint32_t *accepted_tokens,
    uint32_t num_slots
) noexcept {
    if (core == nullptr || (num_slots > 0u && (slot_ids == nullptr || accepted_tokens == nullptr))) {
        return LMF_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        const uint32_t id = slot_ids[i];
        if (id >= core->max_slots) {
            return LMF_ERR_INVALID_SLOT;
        }
        core->seq_lens[id] = core->snap_lens[id] + accepted_tokens[i];
    }
    return LMF_OK;
}

LmfStatus core_slot_rollback(LmfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr || slot_id >= core->max_slots) {
        return LMF_ERR_INVALID_SLOT;
    }
    core->seq_lens[slot_id] = core->snap_lens[slot_id];
    return LMF_OK;
}

LmfStatus core_slot_spill(LmfCore *core, uint32_t) noexcept {
    return (core == nullptr)
        ? LMF_ERR_INVALID_ARG
        : core->fail(LMF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core");
}

LmfStatus core_slot_restore(LmfCore *core, uint32_t) noexcept {
    return (core == nullptr)
        ? LMF_ERR_INVALID_ARG
        : core->fail(LMF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core");
}

LmfStatus core_slot_stats(const LmfCore *core, LmfSlotStats *out_stats) noexcept {
    if (core == nullptr || out_stats == nullptr) {
        return LMF_ERR_INVALID_ARG;
    }
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) != 0u) {
            ++active;
        }
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = static_cast<uint32_t>(sizeof(LmfSlotStats));
    out_stats->abi_version = LMF_ABI_VERSION;
    out_stats->active_slots = active;
    out_stats->free_slots = core->max_slots - active;
    return LMF_OK;
}

LmfStatus core_step(
    LmfCore *core,
    const LmfStepInput *in,
    LmfStepOutput *out,
    LmfStepTelemetry *opt_tel
) noexcept {
    if (core == nullptr || in == nullptr || out == nullptr) {
        return LMF_ERR_INVALID_ARG;
    }
    if (in->struct_size < static_cast<uint32_t>(sizeof(LmfStepInput))
        || out->struct_size < static_cast<uint32_t>(sizeof(LmfStepOutput))) {
        return core->fail(LMF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((in->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR
        || (out->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
        return core->fail(LMF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel != nullptr) {
        if (opt_tel->struct_size < static_cast<uint32_t>(sizeof(LmfStepTelemetry))) {
            return core->fail(LMF_ERR_INVALID_ARG, "LmfStepTelemetry.struct_size too small");
        }
        if ((opt_tel->abi_version >> 16u) != LMF_ABI_VERSION_MAJOR) {
            return core->fail(LMF_ERR_ABI_MISMATCH, "LmfStepTelemetry ABI major mismatch");
        }
    }
    if ((in->flags & (LMF_STEP_FLAG_RETURN_TOPK | LMF_STEP_FLAG_USE_MTP)) != 0u) {
        return core->fail(
            LMF_ERR_UNSUPPORTED,
            "LMF_STEP_FLAG_RETURN_TOPK and LMF_STEP_FLAG_USE_MTP are not implemented in starter core"
        );
    }
    if (in->mode != LMF_STEP_PREFILL
        && in->mode != LMF_STEP_DECODE
        && in->mode != LMF_STEP_VERIFY_REPLAY) {
        return core->fail(LMF_ERR_INVALID_ARG, "unknown LmfStepMode");
    }
    if (in->num_slots == 0u) {
        if (in->total_tokens != 0u) {
            return core->fail(LMF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel != nullptr) {
            opt_tel->graphs_replayed = 0u;
            opt_tel->total_launches = 0u;
            opt_tel->phases_written = 0u;
        }
        return LMF_OK;
    }
    if (in->slot_ids == nullptr || in->pos_offsets == nullptr || in->row_counts == nullptr) {
        return core->fail(LMF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    // Preflight all slots, token counts, bounds, and output capacities before mutating state.
    uint64_t total_rows = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        const uint32_t id = in->slot_ids[i];
        const uint32_t rc = in->row_counts[i];
        const uint32_t pos = in->pos_offsets[i];
        if (id >= core->max_slots || (core->active_mask & (1u << id)) == 0u) {
            return core->fail(LMF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (in->mode == LMF_STEP_DECODE) {
            if (rc != 1u) {
                return core->fail(LMF_ERR_INVALID_ARG, "LMF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (rc == 0u) {
            return core->fail(LMF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (pos > kMaxSeqLen || rc > kMaxSeqLen - pos) {
            return core->fail(LMF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows += static_cast<uint64_t>(rc);
    }
    if (total_rows != static_cast<uint64_t>(in->total_tokens)) {
        return core->fail(LMF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if (total_rows > 0u && in->token_ids == nullptr) {
        return core->fail(LMF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    uint64_t required_out = 0u;
    if (in->mode == LMF_STEP_VERIFY_REPLAY) {
        required_out = total_rows;
    } else if (in->mode == LMF_STEP_DECODE
               || (in->flags & LMF_STEP_FLAG_PREFILL_NO_LOGITS) == 0u) {
        required_out = static_cast<uint64_t>(in->num_slots);
    }
    if (required_out > 0u
        && (out->out_tokens == nullptr || static_cast<uint64_t>(out->out_tokens_cap) < required_out)) {
        return core->fail(LMF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        const uint32_t id = in->slot_ids[i];
        const uint32_t rc = in->row_counts[i];
        if (in->mode == LMF_STEP_VERIFY_REPLAY) {
            core->snap_lens[id] = core->seq_lens[id];
            for (uint32_t r = 0u; r < rc; ++r) {
                const uint32_t idx = cursor + r;
                out->out_tokens[idx] = (in->token_ids[idx] + 1u) % kVocabSize;
            }
        } else if (required_out > 0u) {
            const uint32_t last_tok = in->token_ids[cursor + rc - 1u];
            out->out_tokens[i] = (last_tok + 1u) % kVocabSize;
        }
        core->seq_lens[id] = in->pos_offsets[i] + rc;
        cursor += rc;
    }

    if (opt_tel != nullptr) {
        opt_tel->graphs_replayed = 0u;
        opt_tel->total_launches = 1u;
        opt_tel->phases_written = 0u;
    }
    return LMF_OK;
}

const LmfCoreVtableV1 kCoreVtable = {
    static_cast<uint32_t>(sizeof(LmfCoreVtableV1)),
    LMF_ABI_VERSION,
    core_probe_caps,
    core_create,
    core_load_weights,
    core_describe,
    core_capabilities_json,
    core_destroy,
    core_last_error,
    core_slot_alloc,
    core_slot_free,
    core_slot_reset,
    core_slot_clone_cow,
    core_slot_snapshot,
    core_slot_commit_batch,
    core_slot_rollback,
    core_slot_spill,
    core_slot_restore,
    core_slot_stats,
    core_step,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

} // namespace

extern "C" const LmfCoreVtableV1 *lmf_core_export_v1(void) {
    return &kCoreVtable;
}
