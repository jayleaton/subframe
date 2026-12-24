//! `RkCoreVtableV1` definition and mirrored 44 compile-time ABI layout assertions.

use crate::consts::{RkCore, RkDrafter, RkStatus, RkVisionSpan};
use crate::types::{
    RkCoreCreateParams, RkDeviceCaps, RkDraftLoadParams, RkDraftProposeInput, RkDraftProposeOutput,
    RkDrafterDesc, RkIsaCaps, RkModelDesc, RkPhaseSample, RkSlotStats, RkStepInput, RkStepOutput,
    RkStepTelemetry, RkTopologyConfig, RkVisionInput, RkWeightLoadParams,
};
use core::ffi::c_char;
use core::mem::{offset_of, size_of};

/// Core vtable exported by `rk_core_export_v1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RkCoreVtableV1 {
    pub struct_size: u32,
    pub abi_version: u32,

    // Discovery & lifecycle
    pub probe_caps:
        Option<unsafe extern "C" fn(u32, *mut RkIsaCaps, *mut RkDeviceCaps) -> RkStatus>,
    pub core_create:
        Option<unsafe extern "C" fn(*const RkCoreCreateParams, *mut *mut RkCore) -> RkStatus>,
    pub core_load_weights:
        Option<unsafe extern "C" fn(*mut RkCore, *const RkWeightLoadParams) -> RkStatus>,
    pub core_describe: Option<unsafe extern "C" fn(*const RkCore, *mut RkModelDesc) -> RkStatus>,
    pub core_capabilities_json:
        Option<unsafe extern "C" fn(*const RkCore, *mut c_char, usize, *mut usize) -> RkStatus>,
    pub core_destroy: Option<unsafe extern "C" fn(*mut RkCore)>,
    pub core_last_error: Option<unsafe extern "C" fn(*const RkCore) -> *const c_char>,

    // Opaque slot operations
    pub slot_alloc: Option<unsafe extern "C" fn(*mut RkCore, *mut u32) -> RkStatus>,
    pub slot_free: Option<unsafe extern "C" fn(*mut RkCore, u32) -> RkStatus>,
    pub slot_reset: Option<unsafe extern "C" fn(*mut RkCore, u32) -> RkStatus>,
    pub slot_clone_cow: Option<unsafe extern "C" fn(*mut RkCore, u32, u32, *mut u32) -> RkStatus>,
    pub slot_snapshot: Option<unsafe extern "C" fn(*mut RkCore, u32) -> RkStatus>,
    pub slot_commit_batch:
        Option<unsafe extern "C" fn(*mut RkCore, *const u32, *const u32, u32) -> RkStatus>,
    pub slot_rollback: Option<unsafe extern "C" fn(*mut RkCore, u32) -> RkStatus>,
    pub slot_spill: Option<unsafe extern "C" fn(*mut RkCore, u32) -> RkStatus>,
    pub slot_restore: Option<unsafe extern "C" fn(*mut RkCore, u32) -> RkStatus>,
    pub slot_stats: Option<unsafe extern "C" fn(*const RkCore, *mut RkSlotStats) -> RkStatus>,

    // Hot-path unified batch execution
    pub step: Option<
        unsafe extern "C" fn(
            *mut RkCore,
            *const RkStepInput,
            *mut RkStepOutput,
            *mut RkStepTelemetry,
        ) -> RkStatus,
    >,

    // Optional external drafter hooks
    pub draft_load: Option<
        unsafe extern "C" fn(
            *mut RkCore,
            *const RkDraftLoadParams,
            *mut *mut RkDrafter,
            *mut RkDrafterDesc,
        ) -> RkStatus,
    >,
    pub draft_destroy: Option<unsafe extern "C" fn(*mut RkCore, *mut RkDrafter)>,
    pub draft_reset_slot:
        Option<unsafe extern "C" fn(*mut RkCore, *mut RkDrafter, u32) -> RkStatus>,
    pub draft_clone_slot:
        Option<unsafe extern "C" fn(*mut RkCore, *mut RkDrafter, u32, u32, u32) -> RkStatus>,
    pub draft_absorb: Option<
        unsafe extern "C" fn(*mut RkCore, *mut RkDrafter, *const u32, *const u32, u32) -> RkStatus,
    >,
    pub draft_propose: Option<
        unsafe extern "C" fn(
            *mut RkCore,
            *mut RkDrafter,
            *const RkDraftProposeInput,
            *mut RkDraftProposeOutput,
        ) -> RkStatus,
    >,

    // Optional vision hooks
    pub vision_encode: Option<
        unsafe extern "C" fn(*mut RkCore, *const RkVisionInput, *mut *mut RkVisionSpan) -> RkStatus,
    >,
    pub vision_span_free: Option<unsafe extern "C" fn(*mut RkCore, *mut RkVisionSpan)>,
}

/// Function pointer type of the required `rk_core_export_v1` C export symbol.
pub type RkCoreExportV1Fn = unsafe extern "C" fn() -> *const RkCoreVtableV1;

// Compile-time ABI layout assertions mirroring all 44 RK_STATIC_ASSERTs in include/recipe_core.h.
const _: () = {
    assert!(size_of::<RkIsaCaps>() == 32);
    assert!(offset_of!(RkIsaCaps, feature_flags) == 24);
    assert!(size_of::<RkDeviceCaps>() == 128);
    assert!(offset_of!(RkDeviceCaps, vram_bytes) == 24);
    assert!(offset_of!(RkDeviceCaps, device_name) == 64);
    assert!(size_of::<RkModelDesc>() == 160);
    assert!(offset_of!(RkModelDesc, state_flags) == 48);
    assert!(offset_of!(RkModelDesc, model_id) == 96);
    assert!(size_of::<RkSlotStats>() == 32);
    assert!(size_of::<RkPhaseSample>() == 40);
    assert!(offset_of!(RkPhaseSample, duration_ns) == 8);
    assert!(offset_of!(RkPhaseSample, name) == 16);
    assert!(size_of::<RkDrafterDesc>() == 24);
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<RkTopologyConfig>() == 80);
    assert!(offset_of!(RkTopologyConfig, kv_group_start) == 48);
    assert!(offset_of!(RkTopologyConfig, rendezvous_addr) == 64);
    assert!(size_of::<RkCoreCreateParams>() == 40);
    assert!(offset_of!(RkCoreCreateParams, topology) == 24);
    assert!(size_of::<RkWeightLoadParams>() == 40);
    assert!(offset_of!(RkWeightLoadParams, model_dir) == 16);
    assert!(size_of::<RkStepInput>() == 80);
    assert!(offset_of!(RkStepInput, slot_ids) == 32);
    assert!(offset_of!(RkStepInput, vision_span_counts) == 64);
    assert!(size_of::<RkStepOutput>() == 56);
    assert!(offset_of!(RkStepOutput, out_tokens) == 16);
    assert!(offset_of!(RkStepOutput, out_row_lse) == 48);
    assert!(size_of::<RkStepTelemetry>() == 56);
    assert!(offset_of!(RkStepTelemetry, core_host_ns) == 32);
    assert!(offset_of!(RkStepTelemetry, phases) == 48);
    assert!(size_of::<RkDraftLoadParams>() == 24);
    assert!(offset_of!(RkDraftLoadParams, drafter_dir) == 16);
    assert!(size_of::<RkDraftProposeInput>() == 48);
    assert!(offset_of!(RkDraftProposeInput, pos_offsets) == 24);
    assert!(size_of::<RkDraftProposeOutput>() == 40);
    assert!(offset_of!(RkDraftProposeOutput, out_draft_tokens) == 16);
    assert!(size_of::<RkVisionInput>() == 48);
    assert!(offset_of!(RkVisionInput, data_bytes) == 32);
    assert!(offset_of!(RkVisionInput, data) == 40);
    assert!(size_of::<RkCoreVtableV1>() == 216);
    assert!(offset_of!(RkCoreVtableV1, probe_caps) == 8);
    assert!(offset_of!(RkCoreVtableV1, slot_commit_batch) == 104);
    assert!(offset_of!(RkCoreVtableV1, step) == 144);
    assert!(offset_of!(RkCoreVtableV1, draft_clone_slot) == 176);
    assert!(offset_of!(RkCoreVtableV1, vision_encode) == 200);
};
