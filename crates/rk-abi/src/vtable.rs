//! `LmfCoreVtableV1` definition and mirrored 44 compile-time ABI layout assertions.

use crate::consts::{LmfCore, LmfDrafter, LmfStatus, LmfVisionSpan};
use crate::types::{
    LmfCoreCreateParams, LmfDeviceCaps, LmfDraftLoadParams, LmfDraftProposeInput,
    LmfDraftProposeOutput, LmfDrafterDesc, LmfIsaCaps, LmfModelDesc, LmfPhaseSample, LmfSlotStats,
    LmfStepInput, LmfStepOutput, LmfStepTelemetry, LmfTopologyConfig, LmfVisionInput,
    LmfWeightLoadParams,
};
use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

/// Frozen minimum byte size of the baseline v1.0 `LmfCoreVtableV1`
/// (`struct_size` + `abi_version` + 26 function pointers = 216 bytes on 64-bit).
///
/// Future v1.x minor extensions must be queried via `lmf_core_query_extension_v1` or gated
/// behind `vtable.struct_size` checks rather than raising this baseline minimum.
pub const LMF_CORE_VTABLE_V1_0_MIN_SIZE: u32 = (8 + 26 * size_of::<usize>()) as u32;

/// Optional C symbol exported by v1.x cores to expose named extension tables without
/// altering the baseline v1.0 `LmfCoreVtableV1` layout.
pub const LMF_CORE_QUERY_EXTENSION_V1_SYMBOL: &[u8] = b"lmf_core_query_extension_v1\0";

/// Common leading header shared by every opt-in v1.x extension table returned by
/// `lmf_core_query_extension_v1`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmfExtensionHeader {
    pub struct_size: u32,
    pub abi_version: u32,
}

/// Optional C export symbol (`lmf_core_query_extension_v1`) allowing v1.x cores to expose
/// named extension tables. Unknown extension IDs return `NULL`.
pub type LmfCoreQueryExtensionV1Fn = unsafe extern "C" fn(*const c_char) -> *const c_void;

/// Core vtable exported by `lmf_core_export_v1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LmfCoreVtableV1 {
    pub struct_size: u32,
    pub abi_version: u32,

    // Discovery & lifecycle
    pub probe_caps:
        Option<unsafe extern "C" fn(u32, *mut LmfIsaCaps, *mut LmfDeviceCaps) -> LmfStatus>,
    pub core_create:
        Option<unsafe extern "C" fn(*const LmfCoreCreateParams, *mut *mut LmfCore) -> LmfStatus>,
    pub core_load_weights:
        Option<unsafe extern "C" fn(*mut LmfCore, *const LmfWeightLoadParams) -> LmfStatus>,
    pub core_describe: Option<unsafe extern "C" fn(*const LmfCore, *mut LmfModelDesc) -> LmfStatus>,
    pub core_capabilities_json:
        Option<unsafe extern "C" fn(*const LmfCore, *mut c_char, usize, *mut usize) -> LmfStatus>,
    pub core_destroy: Option<unsafe extern "C" fn(*mut LmfCore)>,
    pub core_last_error: Option<unsafe extern "C" fn(*const LmfCore) -> *const c_char>,

    // Opaque slot operations
    pub slot_alloc: Option<unsafe extern "C" fn(*mut LmfCore, *mut u32) -> LmfStatus>,
    pub slot_free: Option<unsafe extern "C" fn(*mut LmfCore, u32) -> LmfStatus>,
    pub slot_reset: Option<unsafe extern "C" fn(*mut LmfCore, u32) -> LmfStatus>,
    pub slot_clone_cow: Option<unsafe extern "C" fn(*mut LmfCore, u32, u32, *mut u32) -> LmfStatus>,
    pub slot_snapshot: Option<unsafe extern "C" fn(*mut LmfCore, u32) -> LmfStatus>,
    pub slot_commit_batch:
        Option<unsafe extern "C" fn(*mut LmfCore, *const u32, *const u32, u32) -> LmfStatus>,
    pub slot_rollback: Option<unsafe extern "C" fn(*mut LmfCore, u32) -> LmfStatus>,
    pub slot_spill: Option<unsafe extern "C" fn(*mut LmfCore, u32) -> LmfStatus>,
    pub slot_restore: Option<unsafe extern "C" fn(*mut LmfCore, u32) -> LmfStatus>,
    pub slot_stats: Option<unsafe extern "C" fn(*const LmfCore, *mut LmfSlotStats) -> LmfStatus>,

    // Hot-path unified batch execution
    pub step: Option<
        unsafe extern "C" fn(
            *mut LmfCore,
            *const LmfStepInput,
            *mut LmfStepOutput,
            *mut LmfStepTelemetry,
        ) -> LmfStatus,
    >,

    // Optional external drafter hooks
    pub draft_load: Option<
        unsafe extern "C" fn(
            *mut LmfCore,
            *const LmfDraftLoadParams,
            *mut *mut LmfDrafter,
            *mut LmfDrafterDesc,
        ) -> LmfStatus,
    >,
    pub draft_destroy: Option<unsafe extern "C" fn(*mut LmfCore, *mut LmfDrafter)>,
    pub draft_reset_slot:
        Option<unsafe extern "C" fn(*mut LmfCore, *mut LmfDrafter, u32) -> LmfStatus>,
    pub draft_clone_slot:
        Option<unsafe extern "C" fn(*mut LmfCore, *mut LmfDrafter, u32, u32, u32) -> LmfStatus>,
    pub draft_absorb: Option<
        unsafe extern "C" fn(
            *mut LmfCore,
            *mut LmfDrafter,
            *const u32,
            *const u32,
            u32,
        ) -> LmfStatus,
    >,
    pub draft_propose: Option<
        unsafe extern "C" fn(
            *mut LmfCore,
            *mut LmfDrafter,
            *const LmfDraftProposeInput,
            *mut LmfDraftProposeOutput,
        ) -> LmfStatus,
    >,

    // Optional vision hooks
    pub vision_encode: Option<
        unsafe extern "C" fn(
            *mut LmfCore,
            *const LmfVisionInput,
            *mut *mut LmfVisionSpan,
        ) -> LmfStatus,
    >,
    pub vision_span_free: Option<unsafe extern "C" fn(*mut LmfCore, *mut LmfVisionSpan)>,
}

/// Function pointer type of the required `lmf_core_export_v1` C export symbol.
pub type LmfCoreExportV1Fn = unsafe extern "C" fn() -> *const LmfCoreVtableV1;

// Compile-time ABI layout assertions mirroring all 44 LMF_STATIC_ASSERTs in include/lmframe_core.h.
const _: () = {
    assert!(LMF_CORE_VTABLE_V1_0_MIN_SIZE as usize == size_of::<LmfCoreVtableV1>());
    assert!(size_of::<LmfExtensionHeader>() == 8);
    assert!(size_of::<LmfIsaCaps>() == 32);
    assert!(offset_of!(LmfIsaCaps, feature_flags) == 24);
    assert!(size_of::<LmfDeviceCaps>() == 128);
    assert!(offset_of!(LmfDeviceCaps, vram_bytes) == 24);
    assert!(offset_of!(LmfDeviceCaps, device_name) == 64);
    assert!(size_of::<LmfModelDesc>() == 160);
    assert!(offset_of!(LmfModelDesc, state_flags) == 48);
    assert!(offset_of!(LmfModelDesc, model_id) == 96);
    assert!(size_of::<LmfSlotStats>() == 32);
    assert!(size_of::<LmfPhaseSample>() == 40);
    assert!(offset_of!(LmfPhaseSample, duration_ns) == 8);
    assert!(offset_of!(LmfPhaseSample, name) == 16);
    assert!(size_of::<LmfDrafterDesc>() == 24);
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<LmfTopologyConfig>() == 80);
    assert!(offset_of!(LmfTopologyConfig, kv_group_start) == 48);
    assert!(offset_of!(LmfTopologyConfig, rendezvous_addr) == 64);
    assert!(size_of::<LmfCoreCreateParams>() == 40);
    assert!(offset_of!(LmfCoreCreateParams, topology) == 24);
    assert!(size_of::<LmfWeightLoadParams>() == 40);
    assert!(offset_of!(LmfWeightLoadParams, model_dir) == 16);
    assert!(size_of::<LmfStepInput>() == 80);
    assert!(offset_of!(LmfStepInput, slot_ids) == 32);
    assert!(offset_of!(LmfStepInput, vision_span_counts) == 64);
    assert!(size_of::<LmfStepOutput>() == 56);
    assert!(offset_of!(LmfStepOutput, out_tokens) == 16);
    assert!(offset_of!(LmfStepOutput, out_row_lse) == 48);
    assert!(size_of::<LmfStepTelemetry>() == 56);
    assert!(offset_of!(LmfStepTelemetry, core_host_ns) == 32);
    assert!(offset_of!(LmfStepTelemetry, phases) == 48);
    assert!(size_of::<LmfDraftLoadParams>() == 24);
    assert!(offset_of!(LmfDraftLoadParams, drafter_dir) == 16);
    assert!(size_of::<LmfDraftProposeInput>() == 48);
    assert!(offset_of!(LmfDraftProposeInput, pos_offsets) == 24);
    assert!(size_of::<LmfDraftProposeOutput>() == 40);
    assert!(offset_of!(LmfDraftProposeOutput, out_draft_tokens) == 16);
    assert!(size_of::<LmfVisionInput>() == 48);
    assert!(offset_of!(LmfVisionInput, data_bytes) == 32);
    assert!(offset_of!(LmfVisionInput, data) == 40);
    assert!(size_of::<LmfCoreVtableV1>() == 216);
    assert!(offset_of!(LmfCoreVtableV1, probe_caps) == 8);
    assert!(offset_of!(LmfCoreVtableV1, slot_commit_batch) == 104);
    assert!(offset_of!(LmfCoreVtableV1, step) == 144);
    assert!(offset_of!(LmfCoreVtableV1, draft_clone_slot) == 176);
    assert!(offset_of!(LmfCoreVtableV1, vision_encode) == 200);
};
