//! Unit/integration tests for P1-1 (vtable baseline size + opt-in v1.x extension query),
//! P1-2 (descriptor & capability validation in `snapshot_metadata()`), and P1-3
//! (exact 4095/4096/4097-byte `capabilities_json()` retry).

use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;
use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, LMF_ABI_VERSION, LMF_CORE_CAP_EXT_DRAFTER,
    LMF_CORE_CAP_IN_MODEL_MTP, LMF_CORE_CAP_VISION_ENCODE, LMF_CORE_VTABLE_V1_0_MIN_SIZE,
    LMF_ERR_BUFFER_TOO_SMALL, LMF_ERR_UNSUPPORTED, LMF_OK, LmfCore, LmfCoreCreateParams,
    LmfCoreVtableV1, LmfDeviceCaps, LmfDraftLoadParams, LmfDraftProposeInput,
    LmfDraftProposeOutput, LmfDrafter, LmfDrafterDesc, LmfExtensionHeader, LmfIsaCaps,
    LmfModelDesc, LmfSlotStats, LmfStatus, LmfStepInput, LmfStepOutput, LmfStepTelemetry,
    LmfVisionInput, LmfVisionSpan, LmfWeightLoadParams, StatusCode,
};
use std::sync::atomic::{AtomicUsize, Ordering};

struct StubCore {
    json_len: usize,
    model_desc_override: Option<LmfModelDesc>,
}

static NEXT_JSON_LEN: AtomicUsize = AtomicUsize::new(16);

unsafe extern "C" fn stub_probe_caps(
    _dev: u32,
    out_isa: *mut LmfIsaCaps,
    out_dev: *mut LmfDeviceCaps,
) -> LmfStatus {
    unsafe {
        *out_isa = LmfIsaCaps::default();
        *out_dev = LmfDeviceCaps::default();
    }
    LMF_OK
}

unsafe extern "C" fn stub_create(
    _params: *const LmfCoreCreateParams,
    out_core: *mut *mut LmfCore,
) -> LmfStatus {
    let boxed = Box::new(StubCore {
        json_len: NEXT_JSON_LEN.load(Ordering::SeqCst),
        model_desc_override: None,
    });
    unsafe {
        *out_core = Box::into_raw(boxed).cast::<LmfCore>();
    }
    LMF_OK
}

unsafe extern "C" fn stub_load_weights(
    _core: *mut LmfCore,
    _params: *const LmfWeightLoadParams,
) -> LmfStatus {
    LMF_OK
}

unsafe extern "C" fn stub_describe(core: *const LmfCore, out: *mut LmfModelDesc) -> LmfStatus {
    let st = unsafe { &*core.cast::<StubCore>() };
    if let Some(ov) = st.model_desc_override {
        unsafe { *out = ov };
        return LMF_OK;
    }
    let desc = LmfModelDesc {
        vocab_size: 32000,
        max_batch_slots: 8,
        max_seq_len: 2048,
        max_draft_width: 0,
        ..Default::default()
    };
    unsafe { *out = desc };
    LMF_OK
}

unsafe extern "C" fn stub_capabilities_json(
    core: *const LmfCore,
    buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> LmfStatus {
    let st = unsafe { &*core.cast::<StubCore>() };
    let target_len = st.json_len;
    unsafe { *out_len = target_len };
    if cap <= target_len {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    // Build valid JSON of exact length `target_len`: `{"p":"aaaa..."}` (8 wrapper bytes)
    assert!(target_len >= 8);
    let pad = target_len - 8;
    let payload = format!("{{\"p\":\"{}\"}}", "a".repeat(pad));
    assert_eq!(payload.len(), target_len);
    unsafe {
        core::ptr::copy_nonoverlapping(payload.as_ptr(), buf.cast::<u8>(), target_len);
        *buf.add(target_len) = 0;
    }
    LMF_OK
}

unsafe extern "C" fn stub_destroy(core: *mut LmfCore) {
    if !core.is_null() {
        drop(unsafe { Box::from_raw(core.cast::<StubCore>()) });
    }
}

unsafe extern "C" fn stub_last_error(_core: *const LmfCore) -> *const c_char {
    c"stub error".as_ptr()
}

unsafe extern "C" fn stub_slot_alloc(_core: *mut LmfCore, out: *mut u32) -> LmfStatus {
    unsafe { *out = 0 };
    LMF_OK
}
unsafe extern "C" fn stub_slot_u32(_core: *mut LmfCore, _s: u32) -> LmfStatus {
    LMF_OK
}
unsafe extern "C" fn stub_slot_unsup(_core: *mut LmfCore, _s: u32) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_slot_clone(
    _core: *mut LmfCore,
    _s: u32,
    _p: u32,
    _d: *mut u32,
) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_slot_commit(
    _core: *mut LmfCore,
    _s: *const u32,
    _a: *const u32,
    _n: u32,
) -> LmfStatus {
    LMF_OK
}
unsafe extern "C" fn stub_slot_stats(_core: *const LmfCore, out: *mut LmfSlotStats) -> LmfStatus {
    unsafe { *out = LmfSlotStats::default() };
    LMF_OK
}
unsafe extern "C" fn stub_step(
    _core: *mut LmfCore,
    _i: *const LmfStepInput,
    _o: *mut LmfStepOutput,
    _t: *mut LmfStepTelemetry,
) -> LmfStatus {
    LMF_OK
}

unsafe extern "C" fn stub_draft_load(
    _c: *mut LmfCore,
    _p: *const LmfDraftLoadParams,
    _o: *mut *mut LmfDrafter,
    _d: *mut LmfDrafterDesc,
) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_draft_destroy(_c: *mut LmfCore, _d: *mut LmfDrafter) {}
unsafe extern "C" fn stub_draft_reset(_c: *mut LmfCore, _d: *mut LmfDrafter, _s: u32) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_draft_clone(
    _c: *mut LmfCore,
    _d: *mut LmfDrafter,
    _s: u32,
    _dst: u32,
    _p: u32,
) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_draft_absorb(
    _c: *mut LmfCore,
    _d: *mut LmfDrafter,
    _s: *const u32,
    _n: *const u32,
    _c2: u32,
) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_draft_propose(
    _c: *mut LmfCore,
    _d: *mut LmfDrafter,
    _i: *const LmfDraftProposeInput,
    _o: *mut LmfDraftProposeOutput,
) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_vision_encode(
    _c: *mut LmfCore,
    _i: *const LmfVisionInput,
    _o: *mut *mut LmfVisionSpan,
) -> LmfStatus {
    LMF_ERR_UNSUPPORTED
}
unsafe extern "C" fn stub_vision_free(_c: *mut LmfCore, _s: *mut LmfVisionSpan) {}

fn base_vtable() -> LmfCoreVtableV1 {
    LmfCoreVtableV1 {
        struct_size: LMF_CORE_VTABLE_V1_0_MIN_SIZE,
        abi_version: LMF_ABI_VERSION,
        probe_caps: Some(stub_probe_caps),
        core_create: Some(stub_create),
        core_load_weights: Some(stub_load_weights),
        core_describe: Some(stub_describe),
        core_capabilities_json: Some(stub_capabilities_json),
        core_destroy: Some(stub_destroy),
        core_last_error: Some(stub_last_error),
        slot_alloc: Some(stub_slot_alloc),
        slot_free: Some(stub_slot_u32),
        slot_reset: Some(stub_slot_u32),
        slot_clone_cow: Some(stub_slot_clone),
        slot_snapshot: Some(stub_slot_u32),
        slot_commit_batch: Some(stub_slot_commit),
        slot_rollback: Some(stub_slot_u32),
        slot_spill: Some(stub_slot_unsup),
        slot_restore: Some(stub_slot_unsup),
        slot_stats: Some(stub_slot_stats),
        step: Some(stub_step),
        draft_load: None,
        draft_destroy: None,
        draft_reset_slot: None,
        draft_clone_slot: None,
        draft_absorb: None,
        draft_propose: None,
        vision_encode: None,
        vision_span_free: None,
    }
}

fn leak_vt(vt: LmfCoreVtableV1) -> &'static LmfCoreVtableV1 {
    Box::leak(Box::new(vt))
}

#[repr(C)]
struct DummyExtV1 {
    header: LmfExtensionHeader,
    magic: u64,
}

static GOOD_EXT: DummyExtV1 = DummyExtV1 {
    header: LmfExtensionHeader {
        struct_size: size_of::<DummyExtV1>() as u32,
        abi_version: (1u32 << 16) | 1,
    },
    magic: 0xDEAD_BEEF_CAFE_0001,
};

static SHORT_EXT: LmfExtensionHeader = LmfExtensionHeader {
    struct_size: 8,
    abi_version: LMF_ABI_VERSION,
};

static BAD_MAJOR_EXT: DummyExtV1 = DummyExtV1 {
    header: LmfExtensionHeader {
        struct_size: size_of::<DummyExtV1>() as u32,
        abi_version: 2u32 << 16,
    },
    magic: 0,
};

unsafe extern "C" fn stub_query_ext(ext_id: *const c_char) -> *const c_void {
    let name = unsafe { CStr::from_ptr(ext_id) }.to_str().unwrap_or("");
    match name {
        "lmf.test.good.v1" => core::ptr::from_ref(&GOOD_EXT).cast::<c_void>(),
        "lmf.test.short.v1" => core::ptr::from_ref(&SHORT_EXT).cast::<c_void>(),
        "lmf.test.bad_major.v1" => core::ptr::from_ref(&BAD_MAJOR_EXT).cast::<c_void>(),
        _ => core::ptr::null(),
    }
}

#[test]
fn p1_1_vtable_size_floor_and_extension_query_contract() {
    // Baseline v1.0 size accepted; no extension query symbol -> Ok(None).
    let lib_v10 = CoreLibrary::from_static_vtable(leak_vt(base_vtable())).expect("v1.0 ok");
    assert!(!lib_v10.has_extension_query());
    assert_eq!(
        lib_v10.query_extension_raw("lmf.test.good.v1", 16).unwrap(),
        None
    );

    // Larger minor v1.1 table accepted via baseline floor.
    let mut vt_v11 = base_vtable();
    vt_v11.struct_size = LMF_CORE_VTABLE_V1_0_MIN_SIZE + 16;
    vt_v11.abi_version = (1u32 << 16) | 1;
    let lib_v11 =
        CoreLibrary::from_static_vtable_with_extensions(leak_vt(vt_v11), Some(stub_query_ext))
            .expect("v1.1 with extension query ok");
    assert!(lib_v11.has_extension_query());

    // Unknown extension -> Ok(None).
    assert_eq!(
        lib_v11.query_extension_raw("lmf.unknown.v1", 16).unwrap(),
        None
    );

    // Valid extension -> Ok(Some(ptr)) with intact payload.
    let ptr = lib_v11
        .query_extension_raw("lmf.test.good.v1", size_of::<DummyExtV1>() as u32)
        .unwrap()
        .expect("good extension present");
    let ext = unsafe { &*ptr.cast::<DummyExtV1>() };
    assert_eq!(ext.magic, 0xDEAD_BEEF_CAFE_0001);

    // Short extension table -> InvalidDescriptor.
    assert!(matches!(
        lib_v11.query_extension_raw("lmf.test.short.v1", size_of::<DummyExtV1>() as u32),
        Err(AbiError::InvalidDescriptor { .. })
    ));

    // Wrong major version extension -> AbiVersionMismatch.
    assert!(matches!(
        lib_v11.query_extension_raw("lmf.test.bad_major.v1", size_of::<DummyExtV1>() as u32),
        Err(AbiError::AbiVersionMismatch { found_major: 2, .. })
    ));
}

#[test]
fn p1_2_snapshot_metadata_validates_descriptors_and_capabilities() {
    // 1. Present-but-disabled optional hooks (hooks non-null, capability bits clear) are legal.
    let mut vt_disabled = base_vtable();
    vt_disabled.draft_load = Some(stub_draft_load);
    vt_disabled.draft_destroy = Some(stub_draft_destroy);
    vt_disabled.draft_reset_slot = Some(stub_draft_reset);
    vt_disabled.draft_clone_slot = Some(stub_draft_clone);
    vt_disabled.draft_absorb = Some(stub_draft_absorb);
    vt_disabled.draft_propose = Some(stub_draft_propose);
    vt_disabled.vision_encode = Some(stub_vision_encode);
    vt_disabled.vision_span_free = Some(stub_vision_free);
    let lib_disabled = CoreLibrary::from_static_vtable(leak_vt(vt_disabled)).unwrap();
    let handle = CoreHandle::create(lib_disabled, &CoreCreateConfig::default()).unwrap();
    let meta = handle
        .snapshot_metadata()
        .expect("present-but-disabled hooks are legal");
    assert!(!meta.features.ext_drafter);
    assert!(!meta.features.vision_encode);

    // 2. Advertising EXT_DRAFTER without draft_* hooks fails with CapabilityMismatch.
    unsafe extern "C" fn desc_ext_drafter(_c: *const LmfCore, out: *mut LmfModelDesc) -> LmfStatus {
        let d = LmfModelDesc {
            vocab_size: 32000,
            max_batch_slots: 4,
            max_seq_len: 512,
            core_cap_flags: LMF_CORE_CAP_EXT_DRAFTER,
            ..Default::default()
        };
        unsafe { *out = d };
        LMF_OK
    }
    let mut vt_bad_draft = base_vtable();
    vt_bad_draft.core_describe = Some(desc_ext_drafter);
    let h = CoreHandle::create(
        CoreLibrary::from_static_vtable(leak_vt(vt_bad_draft)).unwrap(),
        &CoreCreateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        h.snapshot_metadata(),
        Err(AbiError::CapabilityMismatch {
            capability: "LMF_CORE_CAP_EXT_DRAFTER",
            ..
        })
    ));

    // 3. Advertising VISION_ENCODE without vision_* hooks fails with CapabilityMismatch.
    unsafe extern "C" fn desc_vision(_c: *const LmfCore, out: *mut LmfModelDesc) -> LmfStatus {
        let d = LmfModelDesc {
            vocab_size: 32000,
            max_batch_slots: 4,
            max_seq_len: 512,
            core_cap_flags: LMF_CORE_CAP_VISION_ENCODE,
            ..Default::default()
        };
        unsafe { *out = d };
        LMF_OK
    }
    let mut vt_bad_vis = base_vtable();
    vt_bad_vis.core_describe = Some(desc_vision);
    let h = CoreHandle::create(
        CoreLibrary::from_static_vtable(leak_vt(vt_bad_vis)).unwrap(),
        &CoreCreateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        h.snapshot_metadata(),
        Err(AbiError::CapabilityMismatch {
            capability: "LMF_CORE_CAP_VISION_ENCODE",
            ..
        })
    ));

    // 4. Advertising IN_MODEL_MTP with max_draft_width == 0 fails with CapabilityMismatch.
    unsafe extern "C" fn desc_mtp_zero(_c: *const LmfCore, out: *mut LmfModelDesc) -> LmfStatus {
        let d = LmfModelDesc {
            vocab_size: 32000,
            max_batch_slots: 4,
            max_seq_len: 512,
            max_draft_width: 0,
            core_cap_flags: LMF_CORE_CAP_IN_MODEL_MTP,
            ..Default::default()
        };
        unsafe { *out = d };
        LMF_OK
    }
    let mut vt_bad_mtp = base_vtable();
    vt_bad_mtp.core_describe = Some(desc_mtp_zero);
    let h = CoreHandle::create(
        CoreLibrary::from_static_vtable(leak_vt(vt_bad_mtp)).unwrap(),
        &CoreCreateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        h.snapshot_metadata(),
        Err(AbiError::CapabilityMismatch {
            capability: "LMF_CORE_CAP_IN_MODEL_MTP",
            ..
        })
    ));

    // 5. Wrong major on LmfModelDesc fails with AbiVersionMismatch; zero vocab fails with InvalidDescriptor.
    unsafe extern "C" fn desc_bad_major(_c: *const LmfCore, out: *mut LmfModelDesc) -> LmfStatus {
        let d = LmfModelDesc {
            abi_version: 2u32 << 16,
            vocab_size: 32000,
            max_batch_slots: 4,
            max_seq_len: 512,
            ..Default::default()
        };
        unsafe { *out = d };
        LMF_OK
    }
    let mut vt_major = base_vtable();
    vt_major.core_describe = Some(desc_bad_major);
    let h = CoreHandle::create(
        CoreLibrary::from_static_vtable(leak_vt(vt_major)).unwrap(),
        &CoreCreateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        h.snapshot_metadata(),
        Err(AbiError::AbiVersionMismatch { found_major: 2, .. })
    ));

    unsafe extern "C" fn desc_zero_vocab(_c: *const LmfCore, out: *mut LmfModelDesc) -> LmfStatus {
        let d = LmfModelDesc {
            vocab_size: 0,
            max_batch_slots: 4,
            max_seq_len: 512,
            ..Default::default()
        };
        unsafe { *out = d };
        LMF_OK
    }
    let mut vt_vocab = base_vtable();
    vt_vocab.core_describe = Some(desc_zero_vocab);
    let h = CoreHandle::create(
        CoreLibrary::from_static_vtable(leak_vt(vt_vocab)).unwrap(),
        &CoreCreateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        h.snapshot_metadata(),
        Err(AbiError::InvalidDescriptor {
            descriptor: "LmfModelDesc",
            ..
        })
    ));
}

#[test]
fn p1_3_capabilities_json_handles_4095_4096_and_4097_byte_payloads() {
    let lib = CoreLibrary::from_static_vtable(leak_vt(base_vtable())).unwrap();
    for len in [4095usize, 4096, 4097] {
        NEXT_JSON_LEN.store(len, Ordering::SeqCst);
        let h = CoreHandle::create(lib.clone(), &CoreCreateConfig::default()).unwrap();
        let json = h
            .capabilities_json()
            .unwrap_or_else(|e| panic!("failed at exact JSON length {len}: {e}"));
        assert_eq!(json.len(), len, "returned JSON length mismatch at {len}");
        assert!(json.starts_with("{\"p\":\""));
        assert!(json.ends_with("\"}"));
    }

    // Buggy core returning LMF_ERR_BUFFER_TOO_SMALL with out_len=0 must surface BufferTooSmall.
    unsafe extern "C" fn buggy_json(
        _c: *const LmfCore,
        _b: *mut c_char,
        _cap: usize,
        out_len: *mut usize,
    ) -> LmfStatus {
        unsafe { *out_len = 0 };
        LMF_ERR_BUFFER_TOO_SMALL
    }
    let mut vt_buggy = base_vtable();
    vt_buggy.core_capabilities_json = Some(buggy_json);
    let h = CoreHandle::create(
        CoreLibrary::from_static_vtable(leak_vt(vt_buggy)).unwrap(),
        &CoreCreateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        h.capabilities_json(),
        Err(AbiError::Status {
            code: StatusCode::BufferTooSmall,
            ..
        })
    ));
}
