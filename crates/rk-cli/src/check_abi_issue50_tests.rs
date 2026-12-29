//! Regression tests for Issue #50 Point 5 in `rk-cli`:
//! - `subframe check-abi` passes on a FAST-only core (without `SF_CORE_CAP_DETERMINISTIC`)
//!   that rejects `SF_STEP_FLAG_DETERMINISTIC` with `SF_ERR_INVALID_ARG` or `SF_ERR_UNSUPPORTED`.
//! - `--deterministic` and `[core].deterministic = true` forward `SF_CORE_CREATE_FLAG_DETERMINISTIC`.

use super::*;
use rk_abi::{
    CoreLibrary, SF_CORE_CAP_DETERMINISTIC, SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_ERR_INVALID_ARG,
    SF_ERR_UNSUPPORTED, SF_OK, SF_STEP_FLAG_DETERMINISTIC, SfCore, SfCoreCreateParams,
    SfCoreVtableV1, SfModelDesc, SfStatus, SfStepInput, SfStepOutput, SfStepTelemetry,
};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

static LOCK: Mutex<()> = Mutex::new(());
static REJECT_CODE: AtomicI32 = AtomicI32::new(SF_ERR_INVALID_ARG);
static DET_STEP_SEEN: AtomicUsize = AtomicUsize::new(0);
static CREATE_FLAGS_SEEN: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn capture_create(
    params: *const SfCoreCreateParams,
    out_core: *mut *mut SfCore,
) -> SfStatus {
    if !params.is_null() {
        CREATE_FLAGS_SEEN.store(unsafe { (*params).flags }, Ordering::Release);
    }
    unsafe { (rk_mock_core::vtable().core_create.unwrap())(params, out_core) }
}

unsafe extern "C" fn fast_only_describe(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
    let st = unsafe { (rk_mock_core::vtable().core_describe.unwrap())(core, out) };
    if st == SF_OK && !out.is_null() {
        unsafe {
            (*out).core_cap_flags &= !SF_CORE_CAP_DETERMINISTIC;
        }
    }
    st
}

unsafe extern "C" fn fast_only_step(
    core: *mut SfCore,
    input: *const SfStepInput,
    output: *mut SfStepOutput,
    opt_tel: *mut SfStepTelemetry,
) -> SfStatus {
    if !input.is_null() && (unsafe { (*input).flags } & SF_STEP_FLAG_DETERMINISTIC) != 0 {
        DET_STEP_SEEN.fetch_add(1, Ordering::AcqRel);
        return REJECT_CODE.load(Ordering::Acquire);
    }
    unsafe { (rk_mock_core::vtable().step.unwrap())(core, input, output, opt_tel) }
}

fn fast_only_lib() -> Arc<CoreLibrary> {
    static VT: std::sync::OnceLock<SfCoreVtableV1> = std::sync::OnceLock::new();
    let vt = VT.get_or_init(|| {
        let mut v = *rk_mock_core::vtable();
        v.core_create = Some(capture_create);
        v.core_describe = Some(fast_only_describe);
        v.step = Some(fast_only_step);
        v
    });
    unsafe { CoreLibrary::from_static(vt) }.expect("fast-only lib")
}

#[test]
fn fast_only_core_rejecting_deterministic_step_flag_passes_check_abi() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for reject in [SF_ERR_INVALID_ARG, SF_ERR_UNSUPPORTED] {
        REJECT_CODE.store(reject, Ordering::Release);
        DET_STEP_SEEN.store(0, Ordering::Release);

        let out = verify_core_library(
            fast_only_lib(),
            "fast-only-mock",
            "mock/weights".to_string(),
            0,
            true,
        )
        .expect("check-abi must pass when core omits SF_CORE_CAP_DETERMINISTIC");
        let doc: Value = serde_json::from_str(&out).expect("valid json");
        assert_eq!(doc["status"], "ok");
        assert_eq!(
            DET_STEP_SEEN.load(Ordering::Acquire),
            0,
            "check-abi must not pass SF_STEP_FLAG_DETERMINISTIC to non-deterministic core (reject={reject})"
        );
    }
}

#[test]
fn manifest_and_cli_deterministic_flag_forwards_create_flag() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    CREATE_FLAGS_SEEN.store(0, Ordering::Release);

    let m = Manifest::parse_with_base(
        "[core]\nlibrary = \"mock\"\nmodel = \"mock/weights\"\ndeterministic = true\n",
        Path::new("."),
    )
    .expect("parse [core].deterministic");
    assert_eq!(m.deterministic, Some(true));

    let launch = Manifest::resolve_launch_config(Some(&m), "mock/weights".to_string(), 0, 4, 256)
        .expect("resolve launch");
    assert_eq!(launch.create.flags, SF_CORE_CREATE_FLAG_DETERMINISTIC);

    verify_core_library_with_launch(fast_only_lib(), "det-create-mock", &launch, false)
        .expect("verify with deterministic create flag");
    assert_eq!(
        CREATE_FLAGS_SEEN.load(Ordering::Acquire),
        SF_CORE_CREATE_FLAG_DETERMINISTIC
    );

    let parsed = parse_args(&["--deterministic".to_string()])
        .expect("parse --deterministic")
        .expect("args");
    assert_eq!(parsed.deterministic, Some(true));
}
