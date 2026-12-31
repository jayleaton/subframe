//! `SfCoreVtableV1` definition and mirrored 44 compile-time ABI layout assertions.

use crate::consts::{SF_ABI_VERSION, SfCore, SfDrafter, SfStatus, SfVisionSpan};
use crate::types::{
    SfCoreCreateParams, SfDeviceCaps, SfDraftLoadParams, SfDraftProposeInput, SfDraftProposeOutput,
    SfDrafterDesc, SfIsaCaps, SfModelDesc, SfPhaseSample, SfSlotStats, SfStepInput, SfStepOutput,
    SfStepTelemetry, SfTopologyConfig, SfVisionInput, SfWeightLoadParams,
};
use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

/// Baseline minimum byte size of the `v1.0-candidate` (`0.x` pre-freeze) `SfCoreVtableV1`
/// (`struct_size` + `abi_version` + 28 function pointers = 232 bytes on 64-bit).
///
/// Additive v1.x extensions must be queried via `sf_core_query_extension_v1` or gated
/// behind `vtable.struct_size` checks rather than raising this baseline minimum.
pub const SF_CORE_VTABLE_V1_0_MIN_SIZE: u32 = (8 + 28 * size_of::<usize>()) as u32;

/// Optional C symbol exported by v1.x cores to expose named extension tables without
/// altering the baseline v1.0 `SfCoreVtableV1` layout.
pub const SF_CORE_QUERY_EXTENSION_V1_SYMBOL: &[u8] = b"sf_core_query_extension_v1\0";

/// Named v1.x extension ID for per-slot stochastic sampling inside `step()` (including `USE_MTP`).
pub const SF_EXT_SAMPLING_STEP_V1: &str = "subframe.sampling_step.v1";

/// Named v1.x extension ID for per-slot keyed stochastic draft proposal.
pub const SF_EXT_SAMPLED_DRAFT_V1: &str = "subframe.sampled_draft.v1";

/// Named v1.x extension ID for explicit post-load warmup / graph capture / communicator prime.
pub const SF_EXT_WARMUP_V1: &str = "subframe.warmup.v1";

/// Named v1.x extension ID exposing hard per-step verify/prefill/logit limits.
pub const SF_EXT_CORE_LIMITS_V1: &str = "subframe.core_limits.v1";

/// Common leading header shared by every opt-in v1.x extension table returned by
/// `sf_core_query_extension_v1`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfExtensionHeader {
    pub struct_size: u32,
    pub abi_version: u32,
}

/// Per-slot deterministic sampling parameters passed alongside `SfStepInput` via
/// [`SfSamplingStepExtV1::step_sampled`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SfSlotSamplingParamsV1 {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub seed: u64,
}

impl Default for SfSlotSamplingParamsV1 {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 0,
        }
    }
}

/// Function pointer type of [`SfSamplingStepExtV1::step_sampled`].
pub type SfSamplingStepFn = unsafe extern "C" fn(
    *mut SfCore,
    *const SfStepInput,
    *const SfSlotSamplingParamsV1,
    *mut SfStepOutput,
    *mut SfStepTelemetry,
) -> SfStatus;

/// Opt-in v1.x extension table queried via `sf_core_query_extension_v1(SF_EXT_SAMPLING_STEP_V1)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfSamplingStepExtV1 {
    pub header: SfExtensionHeader,
    pub step_sampled: Option<SfSamplingStepFn>,
}

/// Function pointer type of [`SfDraftProposeSampledExtV1::draft_propose_sampled`].
pub type SfDraftProposeSampledFn = unsafe extern "C" fn(
    *mut SfCore,
    *mut SfDrafter,
    *const SfDraftProposeInput,
    *const SfSlotSamplingParamsV1,
    *mut SfDraftProposeOutput,
) -> SfStatus;

/// Opt-in v1.x extension table queried via `sf_core_query_extension_v1(SF_EXT_SAMPLED_DRAFT_V1)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfDraftProposeSampledExtV1 {
    pub header: SfExtensionHeader,
    pub draft_propose_sampled: Option<SfDraftProposeSampledFn>,
}

/// Parameters passed to [`SfWarmupExtV1::core_warmup`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfWarmupParamsV1 {
    pub struct_size: u32,
    pub abi_version: u32,
    pub max_batch_slots: u32,
    pub max_seq_len: u32,
    pub max_draft_width: u32,
    pub flags: u32,
}

impl Default for SfWarmupParamsV1 {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: SF_ABI_VERSION,
            max_batch_slots: 0,
            max_seq_len: 0,
            max_draft_width: 0,
            flags: 0,
        }
    }
}

/// Function pointer type of [`SfWarmupExtV1::core_warmup`].
pub type SfCoreWarmupFn =
    unsafe extern "C" fn(*mut SfCore, *mut SfDrafter, *const SfWarmupParamsV1) -> SfStatus;

/// Opt-in v1.x extension table queried via `sf_core_query_extension_v1(SF_EXT_WARMUP_V1)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfWarmupExtV1 {
    pub header: SfExtensionHeader,
    pub core_warmup: Option<SfCoreWarmupFn>,
}

/// Hard per-step verify/prefill/logit caps returned by [`SfCoreLimitsExtV1::core_query_limits`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfCoreLimitsV1 {
    pub struct_size: u32,
    pub abi_version: u32,
    pub max_verify_tokens: u32,
    pub max_logit_rows: u32,
    pub max_prefill_tokens: u32,
    pub flags: u32,
}

impl Default for SfCoreLimitsV1 {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: SF_ABI_VERSION,
            max_verify_tokens: 0,
            max_logit_rows: 0,
            max_prefill_tokens: 0,
            flags: 0,
        }
    }
}

/// Function pointer type of [`SfCoreLimitsExtV1::core_query_limits`].
pub type SfCoreQueryLimitsFn = unsafe extern "C" fn(*const SfCore, *mut SfCoreLimitsV1) -> SfStatus;

/// Opt-in v1.x extension table queried via `sf_core_query_extension_v1(SF_EXT_CORE_LIMITS_V1)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfCoreLimitsExtV1 {
    pub header: SfExtensionHeader,
    pub core_query_limits: Option<SfCoreQueryLimitsFn>,
}

/// Optional C export symbol (`sf_core_query_extension_v1`) allowing v1.x cores to expose
/// named extension tables. Unknown extension IDs return `NULL`.
pub type SfCoreQueryExtensionV1Fn = unsafe extern "C" fn(*const c_char) -> *const c_void;

/// Core vtable exported by `sf_core_export_v1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfCoreVtableV1 {
    pub struct_size: u32,
    pub abi_version: u32,

    // Discovery & lifecycle
    pub probe_caps:
        Option<unsafe extern "C" fn(u32, *mut SfIsaCaps, *mut SfDeviceCaps) -> SfStatus>,
    pub core_create:
        Option<unsafe extern "C" fn(*const SfCoreCreateParams, *mut *mut SfCore) -> SfStatus>,
    pub core_load_weights:
        Option<unsafe extern "C" fn(*mut SfCore, *const SfWeightLoadParams) -> SfStatus>,
    pub core_describe: Option<unsafe extern "C" fn(*const SfCore, *mut SfModelDesc) -> SfStatus>,
    pub core_capabilities_json:
        Option<unsafe extern "C" fn(*const SfCore, *mut c_char, usize, *mut usize) -> SfStatus>,
    pub core_destroy: Option<unsafe extern "C" fn(*mut SfCore)>,
    pub core_last_error: Option<unsafe extern "C" fn(*const SfCore) -> *const c_char>,

    // Opaque slot operations
    pub slot_alloc: Option<unsafe extern "C" fn(*mut SfCore, *mut u32) -> SfStatus>,
    pub slot_free: Option<unsafe extern "C" fn(*mut SfCore, u32) -> SfStatus>,
    pub slot_reset: Option<unsafe extern "C" fn(*mut SfCore, u32) -> SfStatus>,
    pub slot_clone_cow: Option<unsafe extern "C" fn(*mut SfCore, u32, u32, *mut u32) -> SfStatus>,
    pub slot_snapshot: Option<unsafe extern "C" fn(*mut SfCore, u32) -> SfStatus>,
    pub slot_commit_batch:
        Option<unsafe extern "C" fn(*mut SfCore, *const u32, *const u32, u32) -> SfStatus>,
    pub slot_rollback: Option<unsafe extern "C" fn(*mut SfCore, u32) -> SfStatus>,
    pub slot_spill: Option<unsafe extern "C" fn(*mut SfCore, u32) -> SfStatus>,
    pub slot_restore: Option<unsafe extern "C" fn(*mut SfCore, u32) -> SfStatus>,
    pub slot_stats: Option<unsafe extern "C" fn(*const SfCore, *mut SfSlotStats) -> SfStatus>,

    // Hot-path unified batch execution
    pub step: Option<
        unsafe extern "C" fn(
            *mut SfCore,
            *const SfStepInput,
            *mut SfStepOutput,
            *mut SfStepTelemetry,
        ) -> SfStatus,
    >,

    // Optional external drafter hooks
    pub draft_load: Option<
        unsafe extern "C" fn(
            *mut SfCore,
            *const SfDraftLoadParams,
            *mut *mut SfDrafter,
            *mut SfDrafterDesc,
        ) -> SfStatus,
    >,
    pub draft_destroy: Option<unsafe extern "C" fn(*mut SfCore, *mut SfDrafter)>,
    pub draft_reset_slot:
        Option<unsafe extern "C" fn(*mut SfCore, *mut SfDrafter, u32) -> SfStatus>,
    pub draft_clone_slot:
        Option<unsafe extern "C" fn(*mut SfCore, *mut SfDrafter, u32, u32, u32) -> SfStatus>,
    pub draft_absorb: Option<
        unsafe extern "C" fn(*mut SfCore, *mut SfDrafter, *const u32, *const u32, u32) -> SfStatus,
    >,
    pub draft_propose: Option<
        unsafe extern "C" fn(
            *mut SfCore,
            *mut SfDrafter,
            *const SfDraftProposeInput,
            *mut SfDraftProposeOutput,
        ) -> SfStatus,
    >,
    pub draft_spill: Option<unsafe extern "C" fn(*mut SfCore, *mut SfDrafter, u32) -> SfStatus>,
    pub draft_restore: Option<unsafe extern "C" fn(*mut SfCore, *mut SfDrafter, u32) -> SfStatus>,

    // Optional vision hooks
    pub vision_encode: Option<
        unsafe extern "C" fn(*mut SfCore, *const SfVisionInput, *mut *mut SfVisionSpan) -> SfStatus,
    >,
    pub vision_span_free: Option<unsafe extern "C" fn(*mut SfCore, *mut SfVisionSpan)>,
}

/// Function pointer type of the required `sf_core_export_v1` C export symbol.
pub type SfCoreExportV1Fn = unsafe extern "C" fn() -> *const SfCoreVtableV1;

// Compile-time ABI layout assertions mirroring all SF_STATIC_ASSERTs in include/subframe_core.h.
const _: () = {
    assert!(SF_CORE_VTABLE_V1_0_MIN_SIZE as usize == size_of::<SfCoreVtableV1>());
    assert!(size_of::<SfExtensionHeader>() == 8);
    assert!(size_of::<SfSlotSamplingParamsV1>() == 24);
    assert!(offset_of!(SfSlotSamplingParamsV1, seed) == 16);
    assert!(size_of::<SfWarmupParamsV1>() == 24);
    assert!(offset_of!(SfWarmupParamsV1, max_batch_slots) == 8);
    assert!(offset_of!(SfWarmupParamsV1, flags) == 20);
    assert!(size_of::<SfCoreLimitsV1>() == 24);
    assert!(offset_of!(SfCoreLimitsV1, max_verify_tokens) == 8);
    assert!(offset_of!(SfCoreLimitsV1, flags) == 20);
    assert!(size_of::<SfIsaCaps>() == 32);
    assert!(offset_of!(SfIsaCaps, feature_flags) == 24);
    assert!(size_of::<SfDeviceCaps>() == 128);
    assert!(offset_of!(SfDeviceCaps, vram_bytes) == 24);
    assert!(offset_of!(SfDeviceCaps, device_name) == 64);
    assert!(size_of::<SfModelDesc>() == 160);
    assert!(offset_of!(SfModelDesc, state_flags) == 48);
    assert!(offset_of!(SfModelDesc, model_id) == 96);
    assert!(size_of::<SfSlotStats>() == 32);
    assert!(size_of::<SfPhaseSample>() == 40);
    assert!(offset_of!(SfPhaseSample, duration_ns) == 8);
    assert!(offset_of!(SfPhaseSample, name) == 16);
    assert!(size_of::<SfDrafterDesc>() == 24);
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<SfTopologyConfig>() == 80);
    assert!(offset_of!(SfTopologyConfig, kv_group_start) == 48);
    assert!(offset_of!(SfTopologyConfig, rendezvous_addr) == 64);
    assert!(size_of::<SfCoreCreateParams>() == 40);
    assert!(offset_of!(SfCoreCreateParams, topology) == 24);
    assert!(size_of::<SfWeightLoadParams>() == 40);
    assert!(offset_of!(SfWeightLoadParams, model_dir) == 16);
    assert!(size_of::<SfStepInput>() == 80);
    assert!(offset_of!(SfStepInput, slot_ids) == 32);
    assert!(offset_of!(SfStepInput, vision_span_counts) == 64);
    assert!(size_of::<SfStepOutput>() == 56);
    assert!(offset_of!(SfStepOutput, out_tokens) == 16);
    assert!(offset_of!(SfStepOutput, out_row_lse) == 48);
    assert!(size_of::<SfStepTelemetry>() == 56);
    assert!(offset_of!(SfStepTelemetry, core_host_ns) == 32);
    assert!(offset_of!(SfStepTelemetry, phases) == 48);
    assert!(size_of::<SfDraftLoadParams>() == 24);
    assert!(offset_of!(SfDraftLoadParams, drafter_dir) == 16);
    assert!(size_of::<SfDraftProposeInput>() == 48);
    assert!(offset_of!(SfDraftProposeInput, pos_offsets) == 24);
    assert!(size_of::<SfDraftProposeOutput>() == 40);
    assert!(offset_of!(SfDraftProposeOutput, out_draft_tokens) == 16);
    assert!(size_of::<SfVisionInput>() == 48);
    assert!(offset_of!(SfVisionInput, data_bytes) == 32);
    assert!(offset_of!(SfVisionInput, data) == 40);
    assert!(size_of::<SfCoreVtableV1>() == 232);
    assert!(offset_of!(SfCoreVtableV1, probe_caps) == 8);
    assert!(offset_of!(SfCoreVtableV1, slot_commit_batch) == 104);
    assert!(offset_of!(SfCoreVtableV1, step) == 144);
    assert!(offset_of!(SfCoreVtableV1, draft_clone_slot) == 176);
    assert!(offset_of!(SfCoreVtableV1, vision_encode) == 216);
    assert!(size_of::<SfSamplingStepExtV1>() == 16);
    assert!(offset_of!(SfSamplingStepExtV1, step_sampled) == 8);
    assert!(size_of::<SfDraftProposeSampledExtV1>() == 16);
    assert!(offset_of!(SfDraftProposeSampledExtV1, draft_propose_sampled) == 8);
    assert!(size_of::<SfWarmupExtV1>() == 16);
    assert!(offset_of!(SfWarmupExtV1, core_warmup) == 8);
    assert!(size_of::<SfCoreLimitsExtV1>() == 16);
    assert!(offset_of!(SfCoreLimitsExtV1, core_query_limits) == 8);
};
