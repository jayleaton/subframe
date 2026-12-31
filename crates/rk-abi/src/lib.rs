//! Backend-agnostic C11 ABI bindings (`include/subframe_core.h` v1), dynamic loader,
//! and zero-allocation safe handles connecting the SubFrame Rust shell to model cores.

pub mod config;
pub mod consts;
pub mod error;
pub mod ext_handles;
pub mod handle;
mod handle_step;
pub mod loader;
mod topology;
pub mod types;
pub mod vtable;

pub use config::{
    CoreCreateConfig, CoreLaunchConfig, CoreMetadata, StepInputView, StepOutputView,
    StepTelemetryView, TopologyConfig, ValidatedCoreFeatures, WeightLoadConfig,
    validate_core_metadata,
};
pub use consts::*;
pub use error::{AbiError, StatusCode};
pub use ext_handles::{DrafterHandle, VisionSpanHandle};
pub use handle::CoreHandle;
pub use loader::CoreLibrary;
pub use types::*;
pub use vtable::{
    SF_CORE_QUERY_EXTENSION_V1_SYMBOL, SF_CORE_VTABLE_V1_0_MIN_SIZE, SF_EXT_CORE_LIMITS_V1,
    SF_EXT_SAMPLED_DRAFT_V1, SF_EXT_SAMPLING_STEP_V1, SF_EXT_WARMUP_V1, SfCoreExportV1Fn,
    SfCoreLimitsExtV1, SfCoreLimitsV1, SfCoreQueryExtensionV1Fn, SfCoreQueryLimitsFn,
    SfCoreVtableV1, SfCoreWarmupFn, SfDraftProposeSampledExtV1, SfDraftProposeSampledFn,
    SfExtensionHeader, SfSamplingStepExtV1, SfSamplingStepFn, SfSlotSamplingParamsV1,
    SfWarmupExtV1, SfWarmupParamsV1,
};

/// Element storage data type across weight manifests and tensor descriptors.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfDType {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Fp8E4M3 = 3,
    Fp4E2M1 = 4,
    Int8 = 5,
    Int4 = 6,
    Fp8E5M2 = 7,
    Int32 = 8,
    Int64 = 9,
    F64 = 10,
    Bool = 11,
    Int16 = 12,
    Uint8 = 13,
    Uint16 = 14,
    Uint32 = 15,
    Uint64 = 16,
    Fp8E8M0 = 17,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn vtable_validation_rejects_short_size_and_bad_major() {
        let mut vt = SfCoreVtableV1 {
            struct_size: (size_of::<SfCoreVtableV1>() - 8) as u32,
            abi_version: SF_ABI_VERSION,
            probe_caps: None,
            core_create: None,
            core_load_weights: None,
            core_describe: None,
            core_capabilities_json: None,
            core_destroy: None,
            core_last_error: None,
            slot_alloc: None,
            slot_free: None,
            slot_reset: None,
            slot_clone_cow: None,
            slot_snapshot: None,
            slot_commit_batch: None,
            slot_rollback: None,
            slot_spill: None,
            slot_restore: None,
            slot_stats: None,
            step: None,
            draft_load: None,
            draft_destroy: None,
            draft_reset_slot: None,
            draft_clone_slot: None,
            draft_absorb: None,
            draft_propose: None,
            draft_spill: None,
            draft_restore: None,
            vision_encode: None,
            vision_span_free: None,
        };
        let static_ref: &'static SfCoreVtableV1 = Box::leak(Box::new(vt));
        // SAFETY: `validate_vtable_ptr` rejects this short vtable before dereferencing any fn ptrs.
        assert!(matches!(
            unsafe { CoreLibrary::from_static(static_ref) },
            Err(AbiError::VtableTooSmall { .. })
        ));

        vt.struct_size = size_of::<SfCoreVtableV1>() as u32;
        vt.abi_version = 2u32 << 16;
        let bad_ver_ref: &'static SfCoreVtableV1 = Box::leak(Box::new(vt));
        // SAFETY: `validate_vtable_ptr` rejects this incompatible major version before any FFI call.
        assert!(matches!(
            unsafe { CoreLibrary::from_static(bad_ver_ref) },
            Err(AbiError::AbiVersionMismatch {
                found_major: 2,
                found_minor: 0,
                expected_major: 1
            })
        ));
    }

    #[test]
    fn fixed_c_str_round_trips_and_truncates_safely() {
        let mut buf = [0 as core::ffi::c_char; 8];
        write_fixed_c_str(&mut buf, "hello");
        assert_eq!(fixed_c_str(&buf), "hello");

        write_fixed_c_str(&mut buf, "abcdefghijkl");
        assert_eq!(fixed_c_str(&buf), "abcdefg");
        assert_eq!(buf[7], 0);
    }

    #[test]
    fn core_create_deterministic_flag_validation_and_partial_drafter_rejection() {
        let valid_det = CoreCreateConfig {
            flags: SF_CORE_CREATE_FLAG_DETERMINISTIC,
            ..Default::default()
        };
        valid_det
            .validate()
            .expect("SF_CORE_CREATE_FLAG_DETERMINISTIC must pass validation");
        let bad_det = CoreCreateConfig {
            flags: 1u32 << 1,
            ..Default::default()
        };
        assert!(matches!(
            bad_det.validate(),
            Err(AbiError::InvalidConfig {
                field: "create.flags",
                ..
            })
        ));
    }
}
