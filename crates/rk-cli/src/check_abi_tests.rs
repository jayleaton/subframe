//! Tests for positive-path `SLOT_COW` and `LOGITS_TOPK` validation in `subframe check-abi`.

use super::*;
use rk_abi::{
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP, SfCore, SfCoreVtableV1, SfStatus, SfStepInput,
    SfStepOutput, SfStepTelemetry,
};

fn leak_vtable(vt: SfCoreVtableV1) -> Arc<CoreLibrary> {
    let static_ref: &'static SfCoreVtableV1 = Box::leak(Box::new(vt));
    // SAFETY: Test vtables are based on `rk_mock_core::vtable()` with controlled probe overrides.
    unsafe { CoreLibrary::from_static(static_ref) }.expect("valid vtable")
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
    assert!(
        checks.contains(&"unknown_step_flag_rejection"),
        "missing unknown_step_flag_rejection: {checks:?}"
    );
    assert!(
        checks.contains(&"batch_commit_preflight_atomicity"),
        "missing batch_commit_preflight_atomicity: {checks:?}"
    );
}

#[test]
fn planted_slot_cow_duplicate_dst_fails_check_abi() {
    unsafe extern "C" fn bad_clone_cow(
        _core: *mut SfCore,
        src_slot_id: u32,
        _prefix_tokens: u32,
        out_dst_slot_id: *mut u32,
    ) -> SfStatus {
        unsafe {
            *out_dst_slot_id = src_slot_id;
        }
        rk_abi::SF_OK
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::SF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & SF_STEP_FLAG_RETURN_TOPK) != 0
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::SF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & SF_STEP_FLAG_RETURN_TOPK) != 0 && !out.out_row_lse.is_null() {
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::SF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if inp.mode == SF_STEP_DECODE
                && (inp.flags & SF_STEP_FLAG_RETURN_TOPK) != 0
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::SF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 && !out.out_accepted_counts.is_null() {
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::SF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 && !out.out_accepted_counts.is_null() {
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == rk_abi::SF_OK {
            let inp = unsafe { &*input };
            let out = unsafe { &mut *output };
            if (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 && !out.out_tokens.is_null() {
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
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let inp = unsafe { &*input };
        let out = unsafe { &*output };
        if inp.mode == SF_STEP_VERIFY_REPLAY && out.out_tokens_cap < inp.total_tokens {
            return rk_abi::SF_OK;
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
        err.contains("VERIFY_REPLAY with short-by-one") && err.contains("SF_ERR_BUFFER_TOO_SMALL"),
        "unexpected error: {err}"
    );
}

#[test]
fn planted_short_decode_buffer_state_advance_fails_check_abi() {
    unsafe extern "C" fn mutate_on_short_decode(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let inp = unsafe { &*input };
        let out = unsafe { &*output };
        let base_step = rk_mock_core::vtable().step.unwrap();
        if inp.mode == SF_STEP_DECODE && out.out_tokens_cap < inp.num_slots {
            // Planted bug: advance slot state even though we return BUFFER_TOO_SMALL.
            let mut scratch_tok = [0u32; 1];
            let mut tmp_out = *out;
            tmp_out.out_tokens = scratch_tok.as_mut_ptr();
            tmp_out.out_tokens_cap = 1;
            let _ = unsafe { base_step(core, input, &mut tmp_out, opt_tel) };
            return rk_abi::SF_ERR_BUFFER_TOO_SMALL;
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
        core: *const SfCore,
        out_desc: *mut rk_abi::SfModelDesc,
    ) -> SfStatus {
        let base_desc = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base_desc(core, out_desc) };
        if st == rk_abi::SF_OK && !out_desc.is_null() {
            unsafe {
                (*out_desc).max_draft_width = 0;
                (*out_desc).core_cap_flags &= !rk_abi::SF_CORE_CAP_IN_MODEL_MTP;
            }
        }
        st
    }

    unsafe extern "C" fn zero_draft_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        if !input.is_null() {
            let inp = unsafe { &*input };
            if (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 {
                return rk_abi::SF_ERR_UNSUPPORTED;
            }
            if inp.mode == SF_STEP_VERIFY_REPLAY && !inp.row_counts.is_null() {
                let rows =
                    unsafe { core::slice::from_raw_parts(inp.row_counts, inp.num_slots as usize) };
                if rows.iter().any(|&rc| rc > 1) {
                    return rk_abi::SF_ERR_INVALID_ARG;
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

#[test]
fn t13_unknown_flag_and_batch_commit_probes_pass_on_c_template_and_catch_faults() {
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    // 1. Compile the real C starter template (`templates/c/src/core.c`) as a shared library
    //    and prove it passes verify_core_library, unknown-flag rejection, atomic commit
    //    preflight, and output-struct short `struct_size` rejection.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.join("../..");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work_dir = std::env::temp_dir().join(format!("sf_tpl_abi_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&work_dir).expect("mkdir");
    let src = std::fs::read_to_string(repo_root.join("templates/c/src/core.c"))
        .expect("read templates/c/src/core.c")
        .replace("{{NAME}}", "test-c-core")
        .replace("{{BACKEND}}", "cpu");
    let c_path = work_dir.join("core.c");
    let so_path = work_dir.join(if cfg!(target_os = "macos") {
        "libcore.dylib"
    } else {
        "libcore.so"
    });
    std::fs::write(&c_path, src).expect("write core.c");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let out = Command::new(&cc)
        .args([
            "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-I",
        ])
        .arg(repo_root.join("include"))
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .expect("compile C template");
    assert!(
        out.status.success(),
        "C template compile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let lib = unsafe { CoreLibrary::load_dynamic(&so_path) }.expect("load compiled C template");
    let out_json = verify_core_library(
        lib.clone(),
        "c-template",
        "mock/weights".to_string(),
        0,
        true,
    )
    .expect("C template must pass upgraded default check-abi");
    let doc: Value = serde_json::from_str(&out_json).expect("valid json");
    let checks: Vec<&str> = doc["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(checks.contains(&"unknown_step_flag_rejection"));
    assert!(checks.contains(&"batch_commit_preflight_atomicity"));

    // Verify output-struct short struct_size rejection directly via raw vtable.
    let vt = lib.vtable();
    let mut short_isa = SfIsaCaps {
        struct_size: 4,
        ..Default::default()
    };
    let mut ok_dev = SfDeviceCaps::default();
    assert_eq!(
        unsafe { (vt.probe_caps.unwrap())(0, &mut short_isa, &mut ok_dev) },
        rk_abi::SF_ERR_INVALID_ARG
    );
    let _ = std::fs::remove_dir_all(&work_dir);

    // 2. Planted-fault red checks wired through default `verify_core_library`:
    unsafe extern "C" fn step_ignore_unknown_flag(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let mut clean = unsafe { *input };
        clean.flags &= !(1u32 << 31);
        unsafe { (rk_mock_core::vtable().step.unwrap())(core, &clean, output, opt_tel) }
    }
    let mut flag_vt = *rk_mock_core::vtable();
    flag_vt.step = Some(step_ignore_unknown_flag);
    let err = verify_core_library(
        leak_vtable(flag_vt),
        "bad-unknown-flag",
        "mock/weights".to_string(),
        0,
        false,
    )
    .expect_err("default check-abi must fail red when core ignores unknown SF_STEP_FLAG_* bit");
    assert!(err.contains("unknown SF_STEP_FLAG"), "unexpected: {err}");

    // Non-atomic batch commit that silently mutates slot 0 AND lets follow-up commit return SF_OK
    // (proving the deterministic follow-up DECODE check catches state corruption).
    unsafe extern "C" fn commit_silent_mutate(
        core: *mut SfCore,
        slot_ids: *const u32,
        accepted: *const u32,
        num_slots: u32,
    ) -> SfStatus {
        let base_commit = rk_mock_core::vtable().slot_commit_batch.unwrap();
        if num_slots >= 2 && unsafe { *slot_ids.add(1) } == rk_abi::SF_INVALID_SLOT_ID {
            let zero = 0u32;
            let _ = unsafe { base_commit(core, slot_ids, &zero, 1) };
            return rk_abi::SF_ERR_INVALID_SLOT;
        }
        let st = unsafe { base_commit(core, slot_ids, accepted, num_slots) };
        if st == rk_abi::SF_ERR_STATE_NOT_REPLAYABLE {
            // Simulate a core that does not track pending_verify and silently returns SF_OK.
            return rk_abi::SF_OK;
        }
        st
    }
    let mut commit_vt = *rk_mock_core::vtable();
    commit_vt.slot_commit_batch = Some(commit_silent_mutate);
    let err = verify_core_library(
        leak_vtable(commit_vt),
        "bad-commit-drift",
        "mock/weights".to_string(),
        0,
        false,
    )
    .expect_err(
        "default check-abi must fail red on silent state drift after rejected batch commit",
    );
    assert!(
        err.contains("follow-up DECODE"),
        "expected follow-up DECODE check to catch drift, got: {err}"
    );
}
