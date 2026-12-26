//! Tests for positive-path `SLOT_COW` and `LOGITS_TOPK` validation in `lmf check-abi`.

use super::*;
use rk_abi::{
    LMF_STEP_FLAG_RETURN_TOPK, LMF_STEP_FLAG_USE_MTP, LmfCore, LmfCoreVtableV1, LmfStatus,
    LmfStepInput, LmfStepOutput, LmfStepTelemetry,
};

fn leak_vtable(vt: LmfCoreVtableV1) -> Arc<CoreLibrary> {
    let static_ref: &'static LmfCoreVtableV1 = Box::leak(Box::new(vt));
    CoreLibrary::from_static_vtable(static_ref).expect("valid vtable")
}

#[test]
fn mock_core_reports_positive_slot_cow_and_logits_topk_checks() {
    let out = cmd_check_abi(&[
        "--core".to_string(),
        "mock".to_string(),
        "--json".to_string(),
    ])
    .expect("check-abi mock --json succeeds");
    let doc: Value = serde_json::from_str(&out).expect("valid json");
    let checks: Vec<&str> = doc["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(checks.contains(&"slot_cow"), "missing slot_cow: {checks:?}");
    assert!(
        checks.contains(&"in_model_mtp"),
        "missing in_model_mtp: {checks:?}"
    );
    assert!(
        checks.contains(&"logits_topk"),
        "missing logits_topk: {checks:?}"
    );
}

#[test]
fn planted_slot_cow_duplicate_dst_fails_check_abi() {
    unsafe extern "C" fn bad_clone_cow(
        _core: *mut LmfCore,
        src_slot_id: u32,
        _prefix_tokens: u32,
        out_dst_slot_id: *mut u32,
    ) -> LmfStatus {
        unsafe {
            *out_dst_slot_id = src_slot_id;
        }
        rk_abi::LMF_OK
    }

    let mut vt = *rk_mock_core::vtable();
    vt.slot_clone_cow = Some(bad_clone_cow);
    let lib = leak_vtable(vt);
    let err = verify_core_library(lib, "bad-cow", "mock/weights".to_string(), 0, false)
        .expect_err("planted duplicate slot_clone_cow must fail");
    assert!(
        err.contains("slot_clone_cow returned invalid/duplicate dst slot"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_topk_unsorted_logits_fails_check_abi() {
    unsafe extern "C" fn bad_step_unsorted(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::LMF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & LMF_STEP_FLAG_RETURN_TOPK) != 0
                && inp.top_k >= 2
                && !out.out_top_logits.is_null()
            {
                unsafe {
                    let l0 = *out.out_top_logits;
                    let l1 = *out.out_top_logits.add(1);
                    *out.out_top_logits = l1 - 1.0;
                    *out.out_top_logits.add(1) = l0 + 1.0;
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(bad_step_unsorted);
    let lib = leak_vtable(vt);
    let err = verify_core_library(lib, "bad-topk-order", "mock/weights".to_string(), 0, false)
        .expect_err("planted non-descending top_logits must fail");
    assert!(err.contains("not descending"), "unexpected error: {err}");
}

#[test]
fn planted_topk_nan_lse_fails_check_abi() {
    unsafe extern "C" fn bad_step_nan_lse(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::LMF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & LMF_STEP_FLAG_RETURN_TOPK) != 0 && !out.out_row_lse.is_null() {
                unsafe {
                    *out.out_row_lse = f32::NAN;
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(bad_step_nan_lse);
    let lib = leak_vtable(vt);
    let err = verify_core_library(lib, "bad-topk-lse", "mock/weights".to_string(), 0, false)
        .expect_err("planted NaN row_lse must fail");
    assert!(
        err.contains("non-finite row_lse"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_topk_argmax_mismatch_fails_check_abi() {
    unsafe extern "C" fn bad_step_argmax(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::LMF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if inp.mode == LMF_STEP_DECODE
                && (inp.flags & LMF_STEP_FLAG_RETURN_TOPK) != 0
                && !out.out_top_ids.is_null()
            {
                unsafe {
                    *out.out_top_ids = (*out.out_top_ids + 1) % 32_768;
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(bad_step_argmax);
    let lib = leak_vtable(vt);
    let err = verify_core_library(lib, "bad-topk-argmax", "mock/weights".to_string(), 0, false)
        .expect_err("planted top_ids[0] != argmax must fail");
    assert!(
        err.contains("top_ids[0]") && err.contains("argmax"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_mtp_zero_accepted_count_fails_check_abi() {
    unsafe extern "C" fn bad_step_mtp_zero(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::LMF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 && !out.out_accepted_counts.is_null() {
                unsafe {
                    *out.out_accepted_counts = 0;
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(bad_step_mtp_zero);
    let lib = leak_vtable(vt);
    let err = verify_core_library(lib, "bad-mtp-zero", "mock/weights".to_string(), 0, false)
        .expect_err("planted zero out_accepted_counts must fail");
    assert!(
        err.contains("out_accepted_counts[0]=0"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_mtp_overflow_accepted_count_fails_check_abi() {
    unsafe extern "C" fn bad_step_mtp_overflow(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::LMF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 && !out.out_accepted_counts.is_null() {
                unsafe {
                    *out.out_accepted_counts = 999;
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(bad_step_mtp_overflow);
    let lib = leak_vtable(vt);
    let err = verify_core_library(
        lib,
        "bad-mtp-overflow",
        "mock/weights".to_string(),
        0,
        false,
    )
    .expect_err("planted overflow out_accepted_counts must fail");
    assert!(
        err.contains("out_accepted_counts[0]=999"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_mtp_token_divergence_fails_check_abi() {
    unsafe extern "C" fn bad_step_mtp_diverge(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::LMF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 && !out.out_tokens.is_null() {
                unsafe {
                    *out.out_tokens = (*out.out_tokens + 1) % 32_768;
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(bad_step_mtp_diverge);
    let lib = leak_vtable(vt);
    let err = verify_core_library(lib, "bad-mtp-diverge", "mock/weights".to_string(), 0, false)
        .expect_err("planted MTP vs plain decode token divergence must fail");
    assert!(
        err.contains("DECODE|USE_MTP diverged from plain DECODE"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_short_verify_buffer_silent_truncation_fails_check_abi() {
    unsafe extern "C" fn silent_trunc_verify(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let inp = unsafe { &*input };
        let out = unsafe { &*output };
        if inp.mode == LMF_STEP_VERIFY_REPLAY && out.out_tokens_cap < inp.total_tokens {
            return rk_abi::LMF_OK;
        }
        let base_step = rk_mock_core::vtable().step.unwrap();
        unsafe { base_step(core, input, output, opt_tel) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(silent_trunc_verify);
    let lib = leak_vtable(vt);
    let err = verify_core_library(
        lib,
        "bad-short-verify",
        "mock/weights".to_string(),
        0,
        false,
    )
    .expect_err("silent verify truncation must fail check-abi");
    assert!(
        err.contains("VERIFY_REPLAY with short-by-one") && err.contains("LMF_ERR_BUFFER_TOO_SMALL"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_short_decode_buffer_state_advance_fails_check_abi() {
    unsafe extern "C" fn mutate_on_short_decode(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let inp = unsafe { &*input };
        let out = unsafe { &*output };
        let base_step = rk_mock_core::vtable().step.unwrap();
        if inp.mode == LMF_STEP_DECODE && out.out_tokens_cap < inp.num_slots {
            // Planted bug: advance slot state even though we return BUFFER_TOO_SMALL.
            let mut scratch_tok = [0u32; 1];
            let mut tmp_out = *out;
            tmp_out.out_tokens = scratch_tok.as_mut_ptr();
            tmp_out.out_tokens_cap = 1;
            let _ = unsafe { base_step(core, input, &mut tmp_out, opt_tel) };
            return rk_abi::LMF_ERR_BUFFER_TOO_SMALL;
        }
        unsafe { base_step(core, input, output, opt_tel) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(mutate_on_short_decode);
    let lib = leak_vtable(vt);
    let err = verify_core_library(
        lib,
        "bad-mutate-on-error",
        "mock/weights".to_string(),
        0,
        false,
    )
    .expect_err("slot state mutation on BUFFER_TOO_SMALL must fail check-abi");
    assert!(
        err.contains("valid DECODE retry after BUFFER_TOO_SMALL failed")
            || err.contains("slot mutated on error"),
        "unexpected error: {err}"
    );
}

#[test]
fn strict_zero_draft_width_core_passes_check_abi() {
    unsafe extern "C" fn zero_draft_describe(
        core: *const LmfCore,
        out_desc: *mut rk_abi::LmfModelDesc,
    ) -> LmfStatus {
        let base_desc = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base_desc(core, out_desc) };
        if st == rk_abi::LMF_OK && !out_desc.is_null() {
            unsafe {
                (*out_desc).max_draft_width = 0;
                (*out_desc).core_cap_flags &= !rk_abi::LMF_CORE_CAP_IN_MODEL_MTP;
            }
        }
        st
    }

    unsafe extern "C" fn zero_draft_step(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        if !input.is_null() {
            let inp = unsafe { &*input };
            if (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 {
                return rk_abi::LMF_ERR_UNSUPPORTED;
            }
            if inp.mode == LMF_STEP_VERIFY_REPLAY && !inp.row_counts.is_null() {
                let rows =
                    unsafe { core::slice::from_raw_parts(inp.row_counts, inp.num_slots as usize) };
                if rows.iter().any(|&rc| rc > 1) {
                    return rk_abi::LMF_ERR_INVALID_ARG;
                }
            }
        }
        let base_step = rk_mock_core::vtable().step.unwrap();
        unsafe { base_step(core, input, output, opt_tel) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.core_describe = Some(zero_draft_describe);
    vt.step = Some(zero_draft_step);
    let lib = leak_vtable(vt);
    let out = verify_core_library(lib, "zero-draft-core", "mock/weights".to_string(), 0, true)
        .expect("strict max_draft_width=0 core must pass check-abi");
    let doc: Value = serde_json::from_str(&out).expect("valid json");
    let checks: Vec<&str> = doc["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        checks.contains(&"step_buffer_and_geometry"),
        "expected step_buffer_and_geometry in {checks:?}"
    );
    assert!(
        !checks.contains(&"in_model_mtp"),
        "in_model_mtp should not run when cap is cleared: {checks:?}"
    );
}
