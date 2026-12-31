//! Unit and ABI hardening tests for `subframe.warmup.v1` and `subframe.core_limits.v1`.

use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;
use core::ptr;
use rk_abi::*;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

static WARMUP_CALLS: AtomicU32 = AtomicU32::new(0);
static WARMUP_SEEN_DRAFTER: AtomicU32 = AtomicU32::new(0);
static WARMUP_SEEN_FLAGS: AtomicU32 = AtomicU32::new(0);
static WARMUP_STATUS: AtomicI32 = AtomicI32::new(SF_OK);
static LIMITS_FLAGS_OUT: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn stub_probe_caps(
    _dev: u32,
    isa: *mut SfIsaCaps,
    dev: *mut SfDeviceCaps,
) -> SfStatus {
    unsafe {
        *isa = SfIsaCaps {
            struct_size: size_of::<SfIsaCaps>() as u32,
            abi_version: SF_ABI_VERSION,
            backend_kind: SF_BACKEND_CPU_MOCK,
            ..Default::default()
        };
        *dev = SfDeviceCaps {
            struct_size: size_of::<SfDeviceCaps>() as u32,
            abi_version: SF_ABI_VERSION,
            ..Default::default()
        };
    }
    SF_OK
}

unsafe extern "C" fn stub_create(
    _params: *const SfCoreCreateParams,
    out_core: *mut *mut SfCore,
) -> SfStatus {
    let boxed = Box::new(0u64);
    unsafe {
        *out_core = Box::into_raw(boxed).cast::<SfCore>();
    }
    SF_OK
}

unsafe extern "C" fn stub_destroy(core: *mut SfCore) {
    if !core.is_null() {
        unsafe { drop(Box::from_raw(core.cast::<u64>())) };
    }
}

unsafe extern "C" fn stub_load_weights(
    _core: *mut SfCore,
    _params: *const SfWeightLoadParams,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_describe(_core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
    unsafe {
        *out = SfModelDesc {
            struct_size: size_of::<SfModelDesc>() as u32,
            abi_version: SF_ABI_VERSION,
            vocab_size: 1024,
            max_seq_len: 4096,
            max_batch_slots: 8,
            core_cap_flags: SF_CORE_CAP_EXT_DRAFTER,
            ..Default::default()
        };
    }
    SF_OK
}

unsafe extern "C" fn stub_caps_json(
    _core: *const SfCore,
    buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SfStatus {
    let s = b"{}\0";
    unsafe {
        *out_len = 2;
        if cap < s.len() {
            return SF_ERR_BUFFER_TOO_SMALL;
        }
        ptr::copy_nonoverlapping(s.as_ptr().cast::<c_char>(), buf, s.len());
    }
    SF_OK
}

unsafe extern "C" fn stub_last_error(_core: *const SfCore) -> *const c_char {
    c"stub_err".as_ptr()
}

unsafe extern "C" fn stub_slot_alloc(_core: *mut SfCore, out: *mut u32) -> SfStatus {
    unsafe { *out = 0 };
    SF_OK
}

unsafe extern "C" fn stub_slot_op(_core: *mut SfCore, _slot: u32) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_slot_clone(
    _core: *mut SfCore,
    _src: u32,
    _prefix: u32,
    out: *mut u32,
) -> SfStatus {
    unsafe { *out = 1 };
    SF_OK
}

unsafe extern "C" fn stub_slot_commit(
    _core: *mut SfCore,
    _slots: *const u32,
    _counts: *const u32,
    _n: u32,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_slot_stats(_core: *const SfCore, out: *mut SfSlotStats) -> SfStatus {
    unsafe {
        *out = SfSlotStats {
            struct_size: size_of::<SfSlotStats>() as u32,
            abi_version: SF_ABI_VERSION,
            ..Default::default()
        };
    }
    SF_OK
}

unsafe extern "C" fn stub_step(
    _core: *mut SfCore,
    _in: *const SfStepInput,
    _out: *mut SfStepOutput,
    _tel: *mut SfStepTelemetry,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_draft_load(
    _core: *mut SfCore,
    _params: *const SfDraftLoadParams,
    out_drafter: *mut *mut SfDrafter,
    out_desc: *mut SfDrafterDesc,
) -> SfStatus {
    let boxed = Box::new(0u64);
    unsafe {
        *out_drafter = Box::into_raw(boxed).cast::<SfDrafter>();
        *out_desc = SfDrafterDesc {
            struct_size: size_of::<SfDrafterDesc>() as u32,
            abi_version: SF_ABI_VERSION,
            max_draft_width: 4,
            step1_width: 0,
            est_draft_us: 10,
            drafter_flags: SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB,
        };
    }
    SF_OK
}

unsafe extern "C" fn stub_draft_destroy(_core: *mut SfCore, drafter: *mut SfDrafter) {
    if !drafter.is_null() {
        unsafe { drop(Box::from_raw(drafter.cast::<u64>())) };
    }
}

unsafe extern "C" fn stub_draft_reset(
    _core: *mut SfCore,
    _drafter: *mut SfDrafter,
    _slot: u32,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_draft_clone(
    _core: *mut SfCore,
    _drafter: *mut SfDrafter,
    _src: u32,
    _dst: u32,
    _prefix: u32,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_draft_absorb(
    _core: *mut SfCore,
    _drafter: *mut SfDrafter,
    _slots: *const u32,
    _counts: *const u32,
    _n: u32,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_draft_propose(
    _core: *mut SfCore,
    _drafter: *mut SfDrafter,
    _in: *const SfDraftProposeInput,
    _out: *mut SfDraftProposeOutput,
) -> SfStatus {
    SF_OK
}

unsafe extern "C" fn stub_warmup(
    _core: *mut SfCore,
    opt_drafter: *mut SfDrafter,
    params: *const SfWarmupParamsV1,
) -> SfStatus {
    WARMUP_CALLS.fetch_add(1, Ordering::SeqCst);
    WARMUP_SEEN_DRAFTER.store(u32::from(!opt_drafter.is_null()), Ordering::SeqCst);
    WARMUP_SEEN_FLAGS.store(unsafe { (*params).flags }, Ordering::SeqCst);
    WARMUP_STATUS.load(Ordering::SeqCst)
}

unsafe extern "C" fn stub_query_limits(
    _core: *const SfCore,
    out_limits: *mut SfCoreLimitsV1,
) -> SfStatus {
    unsafe {
        *out_limits = SfCoreLimitsV1 {
            struct_size: size_of::<SfCoreLimitsV1>() as u32,
            abi_version: SF_ABI_VERSION,
            max_verify_tokens: 64,
            max_logit_rows: 16,
            max_prefill_tokens: 2048,
            flags: LIMITS_FLAGS_OUT.load(Ordering::SeqCst),
        };
    }
    SF_OK
}

static STUB_VTABLE: SfCoreVtableV1 = SfCoreVtableV1 {
    struct_size: size_of::<SfCoreVtableV1>() as u32,
    abi_version: SF_ABI_VERSION,
    probe_caps: Some(stub_probe_caps),
    core_create: Some(stub_create),
    core_load_weights: Some(stub_load_weights),
    core_describe: Some(stub_describe),
    core_capabilities_json: Some(stub_caps_json),
    core_destroy: Some(stub_destroy),
    core_last_error: Some(stub_last_error),
    slot_alloc: Some(stub_slot_alloc),
    slot_free: Some(stub_slot_op),
    slot_reset: Some(stub_slot_op),
    slot_clone_cow: Some(stub_slot_clone),
    slot_snapshot: Some(stub_slot_op),
    slot_commit_batch: Some(stub_slot_commit),
    slot_rollback: Some(stub_slot_op),
    slot_spill: Some(stub_slot_op),
    slot_restore: Some(stub_slot_op),
    slot_stats: Some(stub_slot_stats),
    step: Some(stub_step),
    draft_load: Some(stub_draft_load),
    draft_destroy: Some(stub_draft_destroy),
    draft_reset_slot: Some(stub_draft_reset),
    draft_clone_slot: Some(stub_draft_clone),
    draft_absorb: Some(stub_draft_absorb),
    draft_propose: Some(stub_draft_propose),
    draft_spill: Some(stub_draft_reset),
    draft_restore: Some(stub_draft_reset),
    vision_encode: None,
    vision_span_free: None,
};

static STUB_WARMUP_EXT: SfWarmupExtV1 = SfWarmupExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfWarmupExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    core_warmup: Some(stub_warmup),
};

static STUB_LIMITS_EXT: SfCoreLimitsExtV1 = SfCoreLimitsExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfCoreLimitsExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    core_query_limits: Some(stub_query_limits),
};

unsafe extern "C" fn stub_query_ext(ext_id: *const c_char) -> *const c_void {
    if ext_id.is_null() {
        return ptr::null();
    }
    let Ok(id) = unsafe { CStr::from_ptr(ext_id) }.to_str() else {
        return ptr::null();
    };
    match id {
        SF_EXT_WARMUP_V1 => ptr::from_ref(&STUB_WARMUP_EXT).cast::<c_void>(),
        SF_EXT_CORE_LIMITS_V1 => ptr::from_ref(&STUB_LIMITS_EXT).cast::<c_void>(),
        _ => ptr::null(),
    }
}

#[test]
fn absent_warmup_and_limits_extensions_return_false_and_none() {
    let lib = unsafe { CoreLibrary::from_static(&STUB_VTABLE) }.expect("load static");
    assert!(!lib.has_warmup_ext());
    assert!(!lib.has_core_limits_ext());

    let mut core = CoreHandle::create(lib, &CoreCreateConfig::default()).expect("create");
    assert!(!core.supports_warmup());
    assert!(!core.warmup(None, &SfWarmupParamsV1::default()).unwrap());
    assert_eq!(core.query_limits().unwrap(), None);

    let meta = core.snapshot_metadata().expect("snapshot");
    assert!(!meta.supports_warmup());
    assert_eq!(meta.max_verify_tokens(), None);
    assert_eq!(meta.max_logit_rows(), None);
    assert_eq!(meta.max_prefill_tokens(), None);
}

#[test]
fn warmup_and_limits_extensions_dispatch_validate_and_propagate_errors() {
    WARMUP_CALLS.store(0, Ordering::SeqCst);
    WARMUP_STATUS.store(SF_OK, Ordering::SeqCst);
    LIMITS_FLAGS_OUT.store(0, Ordering::SeqCst);

    let lib =
        unsafe { CoreLibrary::from_static_with_extensions(&STUB_VTABLE, Some(stub_query_ext)) }
            .expect("load with extensions");
    assert!(lib.has_warmup_ext());
    assert!(lib.has_core_limits_ext());

    let mut core = CoreHandle::create(lib.clone(), &CoreCreateConfig::default()).expect("create");
    let mut core2 = CoreHandle::create(lib, &CoreCreateConfig::default()).expect("create 2");
    let mut drafter = core.load_drafter("/tmp/draft", 4, 0).expect("drafter");
    let mut foreign_drafter = core2.load_drafter("/tmp/draft", 4, 0).expect("drafter 2");

    // Foreign drafter handle must be rejected before crossing FFI.
    let foreign_err = core
        .warmup(Some(&mut foreign_drafter), &SfWarmupParamsV1::default())
        .unwrap_err();
    assert!(matches!(foreign_err, AbiError::InvalidArgument(_)));
    assert_eq!(WARMUP_CALLS.load(Ordering::SeqCst), 0);

    // Unknown warmup flag bits must be rejected before crossing FFI.
    let bad_flags = SfWarmupParamsV1 {
        flags: 1u32 << 7,
        ..Default::default()
    };
    assert!(matches!(
        core.warmup(None, &bad_flags),
        Err(AbiError::InvalidConfig {
            field: "warmup.flags",
            ..
        })
    ));

    // Valid warmup with drafter + deterministic flag succeeds.
    let params = SfWarmupParamsV1 {
        max_batch_slots: 8,
        max_seq_len: 4096,
        max_draft_width: 4,
        flags: SF_WARMUP_FLAG_DETERMINISTIC,
        ..Default::default()
    };
    assert!(core.warmup(Some(&mut drafter), &params).unwrap());
    assert_eq!(WARMUP_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(WARMUP_SEEN_DRAFTER.load(Ordering::SeqCst), 1);
    assert_eq!(
        WARMUP_SEEN_FLAGS.load(Ordering::SeqCst),
        SF_WARMUP_FLAG_DETERMINISTIC
    );

    // Core non-OK status propagates cleanly.
    WARMUP_STATUS.store(SF_ERR_BACKEND, Ordering::SeqCst);
    let err = core.warmup(None, &params).unwrap_err();
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Backend,
            ..
        }
    ));
    WARMUP_STATUS.store(SF_OK, Ordering::SeqCst);

    // Snapshot metadata captures limits from subframe.core_limits.v1.
    let meta = core.snapshot_metadata().expect("snapshot");
    assert!(meta.supports_warmup());
    assert_eq!(meta.max_verify_tokens(), Some(64));
    assert_eq!(meta.max_logit_rows(), Some(16));
    assert_eq!(meta.max_prefill_tokens(), Some(2048));

    // Reserved non-zero limits flags are rejected.
    LIMITS_FLAGS_OUT.store(1, Ordering::SeqCst);
    assert!(matches!(
        core.query_limits(),
        Err(AbiError::InvalidDescriptor {
            descriptor: "SfCoreLimitsV1",
            ..
        })
    ));
    LIMITS_FLAGS_OUT.store(0, Ordering::SeqCst);
}
