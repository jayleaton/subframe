//! Exact C11 SubFrame Model Core ABI v1.0-candidate struct definitions & layout assertions.
const std = @import("std");

pub const SF_ABI_VERSION_MAJOR: u32 = 1;
pub const SF_ABI_VERSION_MINOR: u32 = 0;
pub const SF_ABI_VERSION: u32 = (SF_ABI_VERSION_MAJOR << 16) | SF_ABI_VERSION_MINOR;
pub const SF_INVALID_SLOT_ID: u32 = std.math.maxInt(u32);

pub const SfStatus = i32;
pub const SF_OK: SfStatus = 0;
pub const SF_ERR_INVALID_ARG: SfStatus = -1;
pub const SF_ERR_ABI_MISMATCH: SfStatus = -2;
pub const SF_ERR_OUT_OF_MEMORY: SfStatus = -3;
pub const SF_ERR_NO_FREE_SLOTS: SfStatus = -4;
pub const SF_ERR_INVALID_SLOT: SfStatus = -5;
pub const SF_ERR_UNSUPPORTED: SfStatus = -6;
pub const SF_ERR_IO: SfStatus = -7;
pub const SF_ERR_BACKEND: SfStatus = -8;
pub const SF_ERR_WEIGHTS: SfStatus = -9;
pub const SF_ERR_STATE_NOT_REPLAYABLE: SfStatus = -10;
pub const SF_ERR_BUFFER_TOO_SMALL: SfStatus = -11;
pub const SF_ERR_INTERNAL: SfStatus = -12;

pub const SF_BACKEND_CPU_MOCK: u32 = 0;
pub const SF_BACKEND_CUDA: u32 = 1;
pub const SF_BACKEND_HIP: u32 = 2;
pub const SF_BACKEND_METAL: u32 = 3;

pub const SF_ISA_FEAT_FP16_MMA: u64 = 1 << 0;
pub const SF_ISA_FEAT_BF16_MMA: u64 = 1 << 1;
pub const SF_ISA_FEAT_FP8_MMA: u64 = 1 << 2;
pub const SF_ISA_FEAT_MXFP8: u64 = 1 << 3;
pub const SF_ISA_FEAT_FP4_MMA: u64 = 1 << 4;
pub const SF_ISA_FEAT_INT8_WMMA: u64 = 1 << 5;
pub const SF_ISA_FEAT_TCGEN05: u64 = 1 << 6;
pub const SF_ISA_FEAT_PDL: u64 = 1 << 9;
pub const SF_ISA_FEAT_ASYNC_COPY: u64 = 1 << 11;

pub const SF_DEV_FLAG_UNIFIED_MEMORY: u64 = 1 << 0;
pub const SF_DEV_FLAG_P2P_SAME_HOST: u64 = 1 << 1;
pub const SF_DEV_FLAG_GRAPHS_SUPPORTED: u64 = 1 << 5;

pub const SF_EXEC_CAUSAL_LM: u32 = 0;
pub const SF_FMT_NVFP4: u32 = 5;
pub const SF_VISION_NONE: u32 = 0;

pub const SF_STATE_PAGED_KV: u64 = 1 << 0;
pub const SF_STATE_RECURRENT_REPLAY: u64 = 1 << 2;

pub const SF_CORE_CAP_SLOT_COW: u64 = 1 << 0;
pub const SF_CORE_CAP_SLOT_SPILL: u64 = 1 << 1;
pub const SF_CORE_CAP_IN_MODEL_MTP: u64 = 1 << 2;
pub const SF_CORE_CAP_EXT_DRAFTER: u64 = 1 << 3;
pub const SF_CORE_CAP_VISION_ENCODE: u64 = 1 << 4;
pub const SF_CORE_CAP_LOGITS_TOPK: u64 = 1 << 5;
pub const SF_CORE_CAP_BATCHED_PREFILL: u64 = 1 << 6;
pub const SF_CORE_CAP_DETERMINISTIC: u64 = 1 << 7;

pub const SF_STEP_PREFILL: u32 = 0;
pub const SF_STEP_DECODE: u32 = 1;
pub const SF_STEP_VERIFY_REPLAY: u32 = 2;

pub const SF_CORE_CREATE_FLAG_DETERMINISTIC: u32 = 1 << 0;

pub const SF_STEP_FLAG_DETERMINISTIC: u32 = 1 << 0;
pub const SF_STEP_FLAG_USE_MTP: u32 = 1 << 1;
pub const SF_STEP_FLAG_RETURN_TOPK: u32 = 1 << 2;
pub const SF_STEP_FLAG_CAPTURE_PHASE: u32 = 1 << 3;
pub const SF_STEP_FLAG_ALL_ROW_LOGITS: u32 = 1 << 4;
pub const SF_STEP_FLAG_PREFILL_NO_LOGITS: u32 = 1 << 5;

pub const SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB: u32 = 1 << 0;
pub const SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT: u32 = 1 << 1;
pub const SF_DRAFTER_FLAG_EMITS_CONFIDENCES: u32 = 1 << 2;
pub const SF_DRAFTER_FLAG_SUPPORTS_SPILL: u32 = 1 << 3;

pub const SfCore = opaque {};
pub const SfDrafter = opaque {};
pub const SfVisionSpan = opaque {};

pub const SfIsaCaps = extern struct {
    struct_size: u32,
    abi_version: u32,
    backend_kind: u32,
    arch_id: u32,
    arch_variant: u32,
    wave_size: u32,
    feature_flags: u64,
};

pub const SfDeviceCaps = extern struct {
    struct_size: u32,
    abi_version: u32,
    device_index: u32,
    sm_or_cu_count: u32,
    os_major: u32,
    os_minor: u32,
    vram_bytes: u64,
    uma_carveout_bytes: u64,
    l2_bytes: u64,
    mem_bw_gbps_x10: u64,
    runtime_flags: u64,
    device_name: [64]u8,
};

pub const SfTopologyConfig = extern struct {
    struct_size: u32,
    abi_version: u32,
    tp_size: u32,
    pp_size: u32,
    ep_size: u32,
    tp_rank: u32,
    pp_rank: u32,
    ep_rank: u32,
    world_size: u32,
    global_rank: u32,
    comm_transport: u32,
    kv_group_mode: u32,
    kv_group_start: u32,
    kv_group_count: u32,
    rendezvous_port: u32,
    _pad0: u32,
    rendezvous_addr: ?[*:0]const u8,
    comm_ext: ?*const anyopaque,
};

pub const SfModelDesc = extern struct {
    struct_size: u32,
    abi_version: u32,
    execution_kind: u32,
    weight_format: u32,
    physical_layers: u32,
    execution_steps: u32,
    vocab_size: u32,
    max_seq_len: u32,
    kv_page_tokens: u32,
    max_batch_slots: u32,
    max_draft_width: u32,
    vision_placement: u32,
    state_flags: u64,
    core_cap_flags: u64,
    weights_bytes: u64,
    kv_pool_bytes: u64,
    recurrent_pool_bytes: u64,
    scratch_arena_bytes: u64,
    model_id: [64]u8,
};

pub const SfCoreCreateParams = extern struct {
    struct_size: u32,
    abi_version: u32,
    device_index: u32,
    max_batch_slots: u32,
    max_seq_len: u32,
    flags: u32,
    topology: ?*const SfTopologyConfig,
    core_options_json: ?[*:0]const u8,
};

pub const SfWeightLoadParams = extern struct {
    struct_size: u32,
    abi_version: u32,
    flags: u32,
    _pad0: u32,
    model_dir: ?[*:0]const u8,
    aux_dir: ?[*:0]const u8,
    spill_dir: ?[*:0]const u8,
};

pub const SfSlotStats = extern struct {
    struct_size: u32,
    abi_version: u32,
    active_slots: u32,
    free_slots: u32,
    kv_pages_used: u32,
    kv_pages_total: u32,
    spilled_slots: u32,
    _pad0: u32,
};

pub const SfStepInput = extern struct {
    struct_size: u32,
    abi_version: u32,
    mode: u32,
    flags: u32,
    num_slots: u32,
    total_tokens: u32,
    top_k: u32,
    _pad0: u32,
    slot_ids: ?[*]const u32,
    pos_offsets: ?[*]const u32,
    row_counts: ?[*]const u32,
    token_ids: ?[*]const u32,
    vision_span_counts: ?[*]const u32,
    vision_spans: ?[*]const ?*SfVisionSpan,
};

pub const SfStepOutput = extern struct {
    struct_size: u32,
    abi_version: u32,
    out_tokens_cap: u32,
    out_topk_rows_cap: u32,
    out_tokens: ?[*]u32,
    out_accepted_counts: ?[*]u32,
    out_top_ids: ?[*]u32,
    out_top_logits: ?[*]f32,
    out_row_lse: ?[*]f32,
};

pub const SfPhaseSample = extern struct {
    phase_id: u32,
    launches: u32,
    duration_ns: u64,
    name: [24]u8,
};

pub const SfStepTelemetry = extern struct {
    struct_size: u32,
    abi_version: u32,
    graphs_replayed: u32,
    total_launches: u32,
    kv_pages_used: u32,
    phases_cap: u32,
    phases_written: u32,
    _pad0: u32,
    core_host_ns: u64,
    gpu_step_ns: u64,
    phases: ?[*]SfPhaseSample,
};

pub const SfDraftLoadParams = extern struct {
    struct_size: u32,
    abi_version: u32,
    max_draft_width: u32,
    flags: u32,
    drafter_dir: ?[*:0]const u8,
};

pub const SfDrafterDesc = extern struct {
    struct_size: u32,
    abi_version: u32,
    max_draft_width: u32,
    step1_width: u32,
    est_draft_us: u32,
    drafter_flags: u32,
};

pub const SfDraftProposeInput = extern struct {
    struct_size: u32,
    abi_version: u32,
    num_slots: u32,
    flags: u32,
    slot_ids: ?[*]const u32,
    pos_offsets: ?[*]const u32,
    anchor_tokens: ?[*]const u32,
    target_widths: ?[*]const u32,
};

pub const SfDraftProposeOutput = extern struct {
    struct_size: u32,
    abi_version: u32,
    out_tokens_cap: u32,
    _pad0: u32,
    out_draft_tokens: ?[*]u32,
    out_widths: ?[*]u32,
    out_confidences: ?[*]f32,
};

pub const SfVisionInput = extern struct {
    struct_size: u32,
    abi_version: u32,
    dtype: u32,
    width: u32,
    height: u32,
    channels: u32,
    insert_token_pos: u32,
    _pad0: u32,
    data_bytes: u64,
    data: ?*const anyopaque,
};


pub const SF_EXT_SAMPLING_STEP_V1: [:0]const u8 = "subframe.sampling_step.v1";

pub const SfExtensionHeader = extern struct {
    struct_size: u32,
    abi_version: u32,
};

pub const SfSlotSamplingParamsV1 = extern struct {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: u32,
    seed: u64,
};

pub const SfSamplingStepExtV1 = extern struct {
    header: SfExtensionHeader,
    step_sampled: *const fn (
        ?*SfCore,
        ?*const SfStepInput,
        ?[*]const SfSlotSamplingParamsV1,
        ?*SfStepOutput,
        ?*SfStepTelemetry,
    ) callconv(.c) SfStatus,
};

pub const SfCoreVtableV1 = extern struct {
    struct_size: u32,
    abi_version: u32,
    probe_caps: *const fn (u32, ?*SfIsaCaps, ?*SfDeviceCaps) callconv(.c) SfStatus,
    core_create: *const fn (?*const SfCoreCreateParams, ?*?*SfCore) callconv(.c) SfStatus,
    core_load_weights: *const fn (?*SfCore, ?*const SfWeightLoadParams) callconv(.c) SfStatus,
    core_describe: *const fn (?*const SfCore, ?*SfModelDesc) callconv(.c) SfStatus,
    core_capabilities_json: *const fn (?*const SfCore, ?[*]u8, usize, ?*usize) callconv(.c) SfStatus,
    core_destroy: *const fn (?*SfCore) callconv(.c) void,
    core_last_error: *const fn (?*const SfCore) callconv(.c) [*:0]const u8,
    slot_alloc: *const fn (?*SfCore, ?*u32) callconv(.c) SfStatus,
    slot_free: *const fn (?*SfCore, u32) callconv(.c) SfStatus,
    slot_reset: *const fn (?*SfCore, u32) callconv(.c) SfStatus,
    slot_clone_cow: *const fn (?*SfCore, u32, u32, ?*u32) callconv(.c) SfStatus,
    slot_snapshot: *const fn (?*SfCore, u32) callconv(.c) SfStatus,
    slot_commit_batch: *const fn (?*SfCore, ?[*]const u32, ?[*]const u32, u32) callconv(.c) SfStatus,
    slot_rollback: *const fn (?*SfCore, u32) callconv(.c) SfStatus,
    slot_spill: *const fn (?*SfCore, u32) callconv(.c) SfStatus,
    slot_restore: *const fn (?*SfCore, u32) callconv(.c) SfStatus,
    slot_stats: *const fn (?*const SfCore, ?*SfSlotStats) callconv(.c) SfStatus,
    step: *const fn (?*SfCore, ?*const SfStepInput, ?*SfStepOutput, ?*SfStepTelemetry) callconv(.c) SfStatus,
    draft_load: ?*const fn (?*SfCore, ?*const SfDraftLoadParams, ?*?*SfDrafter, ?*SfDrafterDesc) callconv(.c) SfStatus,
    draft_destroy: ?*const fn (?*SfCore, ?*SfDrafter) callconv(.c) void,
    draft_reset_slot: ?*const fn (?*SfCore, ?*SfDrafter, u32) callconv(.c) SfStatus,
    draft_clone_slot: ?*const fn (?*SfCore, ?*SfDrafter, u32, u32, u32) callconv(.c) SfStatus,
    draft_absorb: ?*const fn (?*SfCore, ?*SfDrafter, ?[*]const u32, ?[*]const u32, u32) callconv(.c) SfStatus,
    draft_propose: ?*const fn (?*SfCore, ?*SfDrafter, ?*const SfDraftProposeInput, ?*SfDraftProposeOutput) callconv(.c) SfStatus,
    draft_spill: ?*const fn (?*SfCore, ?*SfDrafter, u32) callconv(.c) SfStatus,
    draft_restore: ?*const fn (?*SfCore, ?*SfDrafter, u32) callconv(.c) SfStatus,
    vision_encode: ?*const fn (?*SfCore, ?*const SfVisionInput, ?*?*SfVisionSpan) callconv(.c) SfStatus,
    vision_span_free: ?*const fn (?*SfCore, ?*SfVisionSpan) callconv(.c) void,
};

comptime {
    if (@sizeOf(SfIsaCaps) != 32) @compileError("SfIsaCaps size");
    if (@offsetOf(SfIsaCaps, "feature_flags") != 24) @compileError("SfIsaCaps.feature_flags offset");
    if (@sizeOf(SfDeviceCaps) != 128) @compileError("SfDeviceCaps size");
    if (@offsetOf(SfDeviceCaps, "vram_bytes") != 24) @compileError("SfDeviceCaps.vram_bytes offset");
    if (@offsetOf(SfDeviceCaps, "device_name") != 64) @compileError("SfDeviceCaps.device_name offset");
    if (@sizeOf(SfModelDesc) != 160) @compileError("SfModelDesc size");
    if (@offsetOf(SfModelDesc, "state_flags") != 48) @compileError("SfModelDesc.state_flags offset");
    if (@offsetOf(SfModelDesc, "model_id") != 96) @compileError("SfModelDesc.model_id offset");
    if (@sizeOf(SfSlotStats) != 32) @compileError("SfSlotStats size");
    if (@sizeOf(SfPhaseSample) != 40) @compileError("SfPhaseSample size");
    if (@sizeOf(SfDrafterDesc) != 24) @compileError("SfDrafterDesc size");
    if (@sizeOf(SfTopologyConfig) != 80) @compileError("SfTopologyConfig size");
    if (@sizeOf(SfCoreCreateParams) != 40) @compileError("SfCoreCreateParams size");
    if (@sizeOf(SfWeightLoadParams) != 40) @compileError("SfWeightLoadParams size");
    if (@sizeOf(SfStepInput) != 80) @compileError("SfStepInput size");
    if (@sizeOf(SfStepOutput) != 56) @compileError("SfStepOutput size");
    if (@sizeOf(SfStepTelemetry) != 56) @compileError("SfStepTelemetry size");
    if (@sizeOf(SfDraftLoadParams) != 24) @compileError("SfDraftLoadParams size");
    if (@sizeOf(SfDraftProposeInput) != 48) @compileError("SfDraftProposeInput size");
    if (@sizeOf(SfDraftProposeOutput) != 40) @compileError("SfDraftProposeOutput size");
    if (@sizeOf(SfExtensionHeader) != 8) @compileError("SfExtensionHeader size");
    if (@sizeOf(SfSlotSamplingParamsV1) != 24) @compileError("SfSlotSamplingParamsV1 size");
    if (@offsetOf(SfSlotSamplingParamsV1, "seed") != 16) @compileError("SfSlotSamplingParamsV1.seed offset");
    if (@sizeOf(SfSamplingStepExtV1) != 16) @compileError("SfSamplingStepExtV1 size");
    if (@offsetOf(SfSamplingStepExtV1, "step_sampled") != 8) @compileError("SfSamplingStepExtV1.step_sampled offset");
    if (@sizeOf(SfVisionInput) != 48) @compileError("SfVisionInput size");
    if (@sizeOf(SfCoreVtableV1) != 232) @compileError("SfCoreVtableV1 size");
    if (@offsetOf(SfCoreVtableV1, "slot_commit_batch") != 104) @compileError("slot_commit_batch offset");
    if (@offsetOf(SfCoreVtableV1, "step") != 144) @compileError("step offset");
    if (@offsetOf(SfCoreVtableV1, "draft_clone_slot") != 176) @compileError("draft_clone_slot offset");
    if (@offsetOf(SfCoreVtableV1, "vision_encode") != 216) @compileError("vision_encode offset");
}
