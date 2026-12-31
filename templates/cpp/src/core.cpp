/*
 * {{NAME}} — SubFrame C++17 model core (CUDA / HIP / Metal / CPU backend modes).
 *
 * Implements include/subframe_core.h v1.0 (`sf_core_export_v1`).
 * Build with `make`, `make BACKEND=cuda`, `make BACKEND=hip`, or `make BACKEND=metal`.
 */
#include "subframe_core.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <new>

namespace {

constexpr uint32_t kMaxSlots = 16u;
constexpr uint32_t kVocabSize = 32768u;
constexpr uint32_t kMaxSeqLen = 4096u;
constexpr uint32_t kSupportedStepFlags =
    SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_CAPTURE_PHASE | SF_STEP_FLAG_PREFILL_NO_LOGITS;

#if defined(SF_TEMPLATE_BACKEND_CUDA)
constexpr uint32_t kBackendKind = SF_BACKEND_CUDA;
constexpr const char *kBackendName = "cuda";
constexpr uint32_t kWaveSize = 32u;
constexpr const char *kDeviceName = "cuda-cpp-template-device";
#elif defined(SF_TEMPLATE_BACKEND_HIP)
constexpr uint32_t kBackendKind = SF_BACKEND_HIP;
constexpr const char *kBackendName = "hip";
constexpr uint32_t kWaveSize = 32u;
constexpr const char *kDeviceName = "hip-cpp-template-device";
#elif defined(SF_TEMPLATE_BACKEND_METAL)
constexpr uint32_t kBackendKind = SF_BACKEND_METAL;
constexpr const char *kBackendName = "metal";
constexpr uint32_t kWaveSize = 32u;
constexpr const char *kDeviceName = "metal-cpp-template-device";
#else
constexpr uint32_t kBackendKind = SF_BACKEND_CPU_MOCK;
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

struct SfCore {
    uint32_t max_slots = kMaxSlots;
    uint32_t active_mask = 0u;
    std::array<uint32_t, kMaxSlots> seq_lens{};
    std::array<uint32_t, kMaxSlots> snap_lens{};
    std::array<uint32_t, kMaxSlots> verified_counts{};
    char last_error[128]{};

    SfStatus fail(SfStatus code, const char *msg) noexcept {
        copy_str(last_error, sizeof(last_error), msg);
        return code;
    }
};

namespace {

SfStatus check_out_header(uint32_t struct_size, uint32_t abi_version, size_t min_size) noexcept {
    if (struct_size < static_cast<uint32_t>(min_size)) {
        return SF_ERR_INVALID_ARG;
    }
    if (abi_version != 0u && (abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return SF_ERR_ABI_MISMATCH;
    }
    return SF_OK;
}

SfStatus core_probe_caps(
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev
) noexcept {
    g_thread_err[0] = '\0';
    if (out_isa == nullptr || out_dev == nullptr) {
        copy_str(g_thread_err, sizeof(g_thread_err), "probe_caps received NULL output pointer");
        return SF_ERR_INVALID_ARG;
    }
    if (SfStatus st = check_out_header(out_isa->struct_size, out_isa->abi_version, sizeof(SfIsaCaps));
        st != SF_OK) {
        copy_str(g_thread_err, sizeof(g_thread_err), "invalid SfIsaCaps header");
        return st;
    }
    if (SfStatus st = check_out_header(out_dev->struct_size, out_dev->abi_version, sizeof(SfDeviceCaps));
        st != SF_OK) {
        copy_str(g_thread_err, sizeof(g_thread_err), "invalid SfDeviceCaps header");
        return st;
    }
    if (device_index != 0u) {
        copy_str(g_thread_err, sizeof(g_thread_err), "template core only exposes device 0");
        return SF_ERR_INVALID_ARG;
    }
    std::memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = static_cast<uint32_t>(sizeof(SfIsaCaps));
    out_isa->abi_version = SF_ABI_VERSION;
    out_isa->backend_kind = kBackendKind;
    out_isa->wave_size = kWaveSize;

    std::memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = static_cast<uint32_t>(sizeof(SfDeviceCaps));
    out_dev->abi_version = SF_ABI_VERSION;
    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = 1u;
    copy_str(out_dev->device_name, sizeof(out_dev->device_name), kDeviceName);
    return SF_OK;
}

SfStatus core_create(const SfCoreCreateParams *params, SfCore **out_core) noexcept {
    g_thread_err[0] = '\0';
    if (params == nullptr || out_core == nullptr) {
        copy_str(g_thread_err, sizeof(g_thread_err), "core_create received NULL pointer");
        return SF_ERR_INVALID_ARG;
    }
    if (params->struct_size < static_cast<uint32_t>(sizeof(SfCoreCreateParams))) {
        copy_str(g_thread_err, sizeof(g_thread_err), "SfCoreCreateParams.struct_size too small");
        return SF_ERR_INVALID_ARG;
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        copy_str(g_thread_err, sizeof(g_thread_err), "ABI major version mismatch");
        return SF_ERR_ABI_MISMATCH;
    }
    auto *core = new (std::nothrow) SfCore();
    if (core == nullptr) {
        copy_str(g_thread_err, sizeof(g_thread_err), "out of memory allocating SfCore");
        return SF_ERR_OUT_OF_MEMORY;
    }
    const uint32_t req = params->max_batch_slots;
    core->max_slots = (req == 0u || req > kMaxSlots) ? kMaxSlots : req;
    *out_core = core;
    return SF_OK;
}

SfStatus core_load_weights(SfCore *core, const SfWeightLoadParams *params) noexcept {
    if (core == nullptr || params == nullptr || params->model_dir == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (params->struct_size < static_cast<uint32_t>(sizeof(SfWeightLoadParams))) {
        return core->fail(SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if ((params->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return core->fail(SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }
    core->last_error[0] = '\0';
    return SF_OK;
}

SfStatus core_describe(const SfCore *core, SfModelDesc *out_desc) noexcept {
    if (core == nullptr || out_desc == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (SfStatus st = check_out_header(out_desc->struct_size, out_desc->abi_version, sizeof(SfModelDesc));
        st != SF_OK) {
        return st;
    }
    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = static_cast<uint32_t>(sizeof(SfModelDesc));
    out_desc->abi_version = SF_ABI_VERSION;
    out_desc->execution_kind = SF_EXEC_CAUSAL_LM;
    out_desc->weight_format = SF_FMT_CUSTOM;
    out_desc->physical_layers = 1u;
    out_desc->execution_steps = 1u;
    out_desc->vocab_size = kVocabSize;
    out_desc->max_seq_len = kMaxSeqLen;
    out_desc->kv_page_tokens = 16u;
    out_desc->max_batch_slots = core->max_slots;
    out_desc->core_cap_flags = SF_CORE_CAP_DETERMINISTIC;
    copy_str(out_desc->model_id, sizeof(out_desc->model_id), "{{NAME}}");
    return SF_OK;
}

SfStatus core_capabilities_json(
    const SfCore *core,
    char *buf,
    size_t buf_cap,
    size_t *out_len
) noexcept {
    if (core == nullptr || out_len == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    const char *prefix = "{\"backend\":\"";
    const char *mid = "\",\"lang\":\"cpp\",\"model_id\":\"{{NAME}}\"}";
    const size_t p_len = std::strlen(prefix);
    const size_t b_len = std::strlen(kBackendName);
    const size_t m_len = std::strlen(mid);
    const size_t len = p_len + b_len + m_len;
    *out_len = len;
    if (buf == nullptr || buf_cap < len + 1u) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    std::memcpy(buf, prefix, p_len);
    std::memcpy(buf + p_len, kBackendName, b_len);
    std::memcpy(buf + p_len + b_len, mid, m_len + 1u);
    return SF_OK;
}

void core_destroy(SfCore *core) noexcept {
    delete core;
}

const char *core_last_error(const SfCore *core) noexcept {
    return (core == nullptr) ? g_thread_err : core->last_error;
}

SfStatus core_slot_alloc(SfCore *core, uint32_t *out_slot_id) noexcept {
    if (core == nullptr || out_slot_id == nullptr) {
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
    return core->fail(SF_ERR_NO_FREE_SLOTS, "no free slots");
}

SfStatus core_slot_free(SfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return core->fail(SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->active_mask &= ~(1u << slot_id);
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    core->verified_counts[slot_id] = 0u;
    return SF_OK;
}

SfStatus core_slot_reset(SfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return core->fail(SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->seq_lens[slot_id] = 0u;
    core->snap_lens[slot_id] = 0u;
    core->verified_counts[slot_id] = 0u;
    return SF_OK;
}

SfStatus core_slot_clone_cow(
    SfCore *core,
    uint32_t,
    uint32_t,
    uint32_t *
) noexcept {
    return (core == nullptr)
        ? SF_ERR_INVALID_ARG
        : core->fail(SF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core");
}

SfStatus core_slot_snapshot(SfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return core->fail(SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->snap_lens[slot_id] = core->seq_lens[slot_id];
    return SF_OK;
}

SfStatus core_slot_commit_batch(
    SfCore *core,
    const uint32_t *slot_ids,
    const uint32_t *accepted_tokens,
    uint32_t num_slots
) noexcept {
    if (core == nullptr || (num_slots > 0u && (slot_ids == nullptr || accepted_tokens == nullptr))) {
        return SF_ERR_INVALID_ARG;
    }
    // Preflight all entries before mutating any slot so failures leave state untouched.
    for (uint32_t i = 0u; i < num_slots; ++i) {
        const uint32_t id = slot_ids[i];
        const uint32_t acc = accepted_tokens[i];
        if (id >= core->max_slots || (core->active_mask & (1u << id)) == 0u) {
            return core->fail(SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (slot_ids[j] == id) {
                return core->fail(SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
            }
        }
        if (core->verified_counts[id] == 0u) {
            return core->fail(SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending verify");
        }
        if (acc > core->verified_counts[id]) {
            return core->fail(SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        }
        if (core->snap_lens[id] > kMaxSeqLen || acc > kMaxSeqLen - core->snap_lens[id]) {
            return core->fail(SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        const uint32_t id = slot_ids[i];
        core->seq_lens[id] = core->snap_lens[id] + accepted_tokens[i];
        core->verified_counts[id] = 0u;
    }
    return SF_OK;
}

SfStatus core_slot_rollback(SfCore *core, uint32_t slot_id) noexcept {
    if (core == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (slot_id >= core->max_slots || (core->active_mask & (1u << slot_id)) == 0u) {
        return core->fail(SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    core->seq_lens[slot_id] = core->snap_lens[slot_id];
    core->verified_counts[slot_id] = 0u;
    return SF_OK;
}

SfStatus core_slot_spill(SfCore *core, uint32_t) noexcept {
    return (core == nullptr)
        ? SF_ERR_INVALID_ARG
        : core->fail(SF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core");
}

SfStatus core_slot_restore(SfCore *core, uint32_t) noexcept {
    return (core == nullptr)
        ? SF_ERR_INVALID_ARG
        : core->fail(SF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core");
}

SfStatus core_slot_stats(const SfCore *core, SfSlotStats *out_stats) noexcept {
    if (core == nullptr || out_stats == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (SfStatus st = check_out_header(out_stats->struct_size, out_stats->abi_version, sizeof(SfSlotStats));
        st != SF_OK) {
        return st;
    }
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < core->max_slots; ++i) {
        if ((core->active_mask & (1u << i)) != 0u) {
            ++active;
        }
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->struct_size = static_cast<uint32_t>(sizeof(SfSlotStats));
    out_stats->abi_version = SF_ABI_VERSION;
    out_stats->active_slots = active;
    out_stats->free_slots = core->max_slots - active;
    return SF_OK;
}

SfStatus core_step(
    SfCore *core,
    const SfStepInput *in,
    SfStepOutput *out,
    SfStepTelemetry *opt_tel
) noexcept {
    if (core == nullptr || in == nullptr || out == nullptr) {
        return SF_ERR_INVALID_ARG;
    }
    if (in->struct_size < static_cast<uint32_t>(sizeof(SfStepInput))
        || out->struct_size < static_cast<uint32_t>(sizeof(SfStepOutput))) {
        return core->fail(SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((in->abi_version >> 16u) != SF_ABI_VERSION_MAJOR
        || (out->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return core->fail(SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel != nullptr) {
        if (opt_tel->struct_size < static_cast<uint32_t>(sizeof(SfStepTelemetry))) {
            return core->fail(SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        }
        if ((opt_tel->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
            return core->fail(SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
        }
    }
    if ((in->flags & ~kSupportedStepFlags) != 0u) {
        return core->fail(
            SF_ERR_UNSUPPORTED,
            "unsupported or unknown SF_STEP_FLAG_* bit in starter core"
        );
    }
    if (in->mode != SF_STEP_PREFILL
        && in->mode != SF_STEP_DECODE
        && in->mode != SF_STEP_VERIFY_REPLAY) {
        return core->fail(SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }
    if (in->num_slots == 0u) {
        if (in->total_tokens != 0u) {
            return core->fail(SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel != nullptr) {
            opt_tel->graphs_replayed = 0u;
            opt_tel->total_launches = 0u;
            opt_tel->phases_written = 0u;
        }
        return SF_OK;
    }
    if (in->slot_ids == nullptr || in->pos_offsets == nullptr || in->row_counts == nullptr) {
        return core->fail(SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    // Preflight all slots, token counts, bounds, and output capacities before mutating state.
    uint64_t total_rows = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        const uint32_t id = in->slot_ids[i];
        const uint32_t rc = in->row_counts[i];
        const uint32_t pos = in->pos_offsets[i];
        if (id >= core->max_slots || (core->active_mask & (1u << id)) == 0u) {
            return core->fail(SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (in->mode == SF_STEP_DECODE) {
            if (rc != 1u) {
                return core->fail(SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (rc == 0u) {
            return core->fail(SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (pos > kMaxSeqLen || rc > kMaxSeqLen - pos) {
            return core->fail(SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows += static_cast<uint64_t>(rc);
    }
    if (total_rows != static_cast<uint64_t>(in->total_tokens)) {
        return core->fail(SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if (total_rows > 0u && in->token_ids == nullptr) {
        return core->fail(SF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    uint64_t required_out = 0u;
    if (in->mode == SF_STEP_VERIFY_REPLAY) {
        required_out = total_rows;
    } else if (in->mode == SF_STEP_DECODE
               || (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) == 0u) {
        required_out = static_cast<uint64_t>(in->num_slots);
    }
    if (required_out > 0u
        && (out->out_tokens == nullptr || static_cast<uint64_t>(out->out_tokens_cap) < required_out)) {
        return core->fail(SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        const uint32_t id = in->slot_ids[i];
        const uint32_t rc = in->row_counts[i];
        if (in->mode == SF_STEP_VERIFY_REPLAY) {
            core->snap_lens[id] = core->seq_lens[id];
            core->verified_counts[id] = rc;
            for (uint32_t r = 0u; r < rc; ++r) {
                const uint32_t idx = cursor + r;
                out->out_tokens[idx] = (in->token_ids[idx] + 1u) % kVocabSize;
            }
        } else {
            core->verified_counts[id] = 0u;
            if (required_out > 0u) {
                const uint32_t last_tok = in->token_ids[cursor + rc - 1u];
                out->out_tokens[i] = (last_tok + 1u) % kVocabSize;
            }
        }
        core->seq_lens[id] = in->pos_offsets[i] + rc;
        cursor += rc;
    }

    if (opt_tel != nullptr) {
        opt_tel->graphs_replayed = 0u;
        opt_tel->total_launches = 1u;
        opt_tel->phases_written = 0u;
    }
    return SF_OK;
}

const SfCoreVtableV1 kCoreVtable = {
    static_cast<uint32_t>(sizeof(SfCoreVtableV1)),
    SF_ABI_VERSION,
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
    nullptr,
    nullptr,
    nullptr
};

} // namespace

extern "C" const SfCoreVtableV1 *sf_core_export_v1(void) {
    return &kCoreVtable;
}
