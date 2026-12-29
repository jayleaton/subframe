//! SubFrame v1.0-candidate C11 Model Core vtable and extension exports for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 CUDA.
const std = @import("std");
const sf = @import("sf_abi.zig");
const lifecycle = @import("cuda_lifecycle.zig");
const slots = @import("cuda_slots.zig");
const step = @import("cuda_step.zig");
const draft_ext = @import("cuda_draft_ext.zig");

const VTABLE: sf.SfCoreVtableV1 = .{
    .struct_size = @sizeOf(sf.SfCoreVtableV1),
    .abi_version = sf.SF_ABI_VERSION,
    .probe_caps = lifecycle.probeCapsFn,
    .core_create = lifecycle.coreCreateFn,
    .core_load_weights = lifecycle.coreLoadWeightsFn,
    .core_describe = lifecycle.coreDescribeFn,
    .core_capabilities_json = lifecycle.coreCapabilitiesJsonFn,
    .core_destroy = lifecycle.coreDestroyFn,
    .core_last_error = lifecycle.coreLastErrorFn,
    .slot_alloc = slots.slotAllocFn,
    .slot_free = slots.slotFreeFn,
    .slot_reset = slots.slotResetFn,
    .slot_clone_cow = slots.slotCloneCowFn,
    .slot_snapshot = slots.slotSnapshotFn,
    .slot_commit_batch = slots.slotCommitBatchFn,
    .slot_rollback = slots.slotRollbackFn,
    .slot_spill = slots.slotSpillFn,
    .slot_restore = slots.slotRestoreFn,
    .slot_stats = slots.slotStatsFn,
    .step = step.stepFn,
    .draft_load = draft_ext.draftLoadFn,
    .draft_destroy = draft_ext.draftDestroyFn,
    .draft_reset_slot = draft_ext.draftResetSlotFn,
    .draft_clone_slot = draft_ext.draftCloneSlotFn,
    .draft_absorb = draft_ext.draftAbsorbFn,
    .draft_propose = draft_ext.draftProposeFn,
    .draft_spill = draft_ext.draftSpillFn,
    .draft_restore = draft_ext.draftRestoreFn,
    .vision_encode = null,
    .vision_span_free = null,
};

export fn sf_core_export_v1() *const sf.SfCoreVtableV1 {
    return &VTABLE;
}

const SAMPLING_STEP_EXT: sf.SfSamplingStepExtV1 = .{
    .header = .{
        .struct_size = @sizeOf(sf.SfSamplingStepExtV1),
        .abi_version = sf.SF_ABI_VERSION,
    },
    .step_sampled = step.stepSampledFn,
};

export fn sf_core_query_extension_v1(ext_id_opt: ?[*:0]const u8) callconv(.c) ?*const anyopaque {
    const ext_id = ext_id_opt orelse return null;
    if (std.mem.eql(u8, std.mem.span(ext_id), sf.SF_EXT_SAMPLING_STEP_V1)) {
        return @ptrCast(&SAMPLING_STEP_EXT);
    }
    return null;
}
