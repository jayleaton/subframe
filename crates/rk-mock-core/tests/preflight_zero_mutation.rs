//! Preflight zero-mutation tests for `rk-mock-core` (multi-slot `DECODE|USE_MTP` short buffer
//! and malformed `opt_tel` headers).

use core::mem::size_of;
use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, LMF_ABI_VERSION, LMF_ERR_ABI_MISMATCH,
    LMF_ERR_INVALID_ARG, LMF_OK, LMF_STEP_DECODE, LMF_STEP_FLAG_DETERMINISTIC,
    LMF_STEP_FLAG_USE_MTP, LMF_STEP_PREFILL, LMF_STEP_VERIFY_REPLAY, LmfCore, LmfStepInput,
    LmfStepOutput, LmfStepTelemetry, StatusCode, StepInputView, StepOutputView, WeightLoadConfig,
};

fn open_mock() -> CoreHandle {
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("valid mock vtable");
    let mut handle = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 128,
            flags: 0,
            topology: None,
            core_options_json: None,
        },
    )
    .expect("create mock core");
    handle
        .load_weights(&WeightLoadConfig {
            flags: 0,
            model_dir: "mock/weights".into(),
            aux_dir: None,
            spill_dir: None,
        })
        .expect("load mock weights");
    handle
}

#[test]
fn multi_slot_mtp_short_buffer_leaves_all_slots_unmutated() {
    let mut handle = open_mock();
    let mut reference = open_mock();

    // Find a prompt whose slot 0 plans > 1 MTP token so a 2-slot batch requires > 2 output tokens.
    let mut s0_prompt = vec![10u32, 20, 30];
    let probe_s0 = handle.slot_alloc().expect("alloc probe");
    let mut found = false;
    for seed in 1u32..64 {
        s0_prompt = vec![seed, seed + 17, seed + 41];
        handle.slot_reset(probe_s0).expect("reset probe");
        let mut p_out = [0u32; 1];
        handle
            .step(
                &StepInputView {
                    mode: LMF_STEP_PREFILL,
                    flags: LMF_STEP_FLAG_DETERMINISTIC,
                    top_k: 0,
                    slot_ids: &[probe_s0],
                    pos_offsets: &[0],
                    row_counts: &[s0_prompt.len() as u32],
                    token_ids: &s0_prompt,
                    vision_span_counts: None,
                    vision_spans: None,
                },
                &mut StepOutputView {
                    out_tokens: Some(&mut p_out),
                    out_accepted_counts: None,
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )
            .expect("probe prefill");
        let mut mtp_out = [0u32; 4];
        let mut mtp_acc = [0u32; 1];
        handle
            .step(
                &StepInputView {
                    mode: LMF_STEP_DECODE,
                    flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_USE_MTP,
                    top_k: 0,
                    slot_ids: &[probe_s0],
                    pos_offsets: &[s0_prompt.len() as u32],
                    row_counts: &[1],
                    token_ids: &p_out,
                    vision_span_counts: None,
                    vision_spans: None,
                },
                &mut StepOutputView {
                    out_tokens: Some(&mut mtp_out),
                    out_accepted_counts: Some(&mut mtp_acc),
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )
            .expect("probe mtp");
        if mtp_acc[0] >= 2 {
            found = true;
            break;
        }
    }
    assert!(
        found,
        "expected deterministic prompt planning >= 2 MTP tokens"
    );
    handle.slot_free(probe_s0).expect("free probe");

    let s1_prompt = [5u32, 9, 13, 21];
    let s0 = handle.slot_alloc().expect("alloc s0");
    let s1 = handle.slot_alloc().expect("alloc s1");
    let r0 = reference.slot_alloc().expect("alloc r0");
    let r1 = reference.slot_alloc().expect("alloc r1");

    let mut combined = s0_prompt.clone();
    combined.extend_from_slice(&s1_prompt);
    let mut pre_h = [0u32; 2];
    let mut pre_r = [0u32; 2];
    for (core, slots, out) in [
        (&mut handle, [s0, s1], &mut pre_h),
        (&mut reference, [r0, r1], &mut pre_r),
    ] {
        core.step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &slots,
                pos_offsets: &[0, 0],
                row_counts: &[s0_prompt.len() as u32, s1_prompt.len() as u32],
                token_ids: &combined,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("prefill both slots");
    }
    assert_eq!(pre_h, pre_r);

    // Passing out_tokens_cap == 2 (== num_slots) is smaller than planned total (>= 3).
    // Must fail with BUFFER_TOO_SMALL before mutating slot 0 or slot 1.
    let mut short_out = [0u32; 2];
    let mut short_acc = [0u32; 2];
    let err = handle
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_USE_MTP,
                top_k: 0,
                slot_ids: &[s0, s1],
                pos_offsets: &[s0_prompt.len() as u32, s1_prompt.len() as u32],
                row_counts: &[1, 1],
                token_ids: &pre_h,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut short_out),
                out_accepted_counts: Some(&mut short_acc),
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect_err("short multi-slot MTP buffer must fail");
    assert!(
        matches!(
            err,
            AbiError::Status {
                code: StatusCode::BufferTooSmall,
                ..
            }
        ),
        "expected BufferTooSmall, got {err:?}"
    );

    // Both slots must still accept plain decode at their original pos_offsets and match reference.
    let mut dec_h = [0u32; 2];
    let mut dec_r = [0u32; 2];
    for (core, slots, toks, out) in [
        (&mut handle, [s0, s1], pre_h, &mut dec_h),
        (&mut reference, [r0, r1], pre_r, &mut dec_r),
    ] {
        core.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &slots,
                pos_offsets: &[s0_prompt.len() as u32, s1_prompt.len() as u32],
                row_counts: &[1, 1],
                token_ids: &toks,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("subsequent valid decode must succeed without state drift");
    }
    assert_eq!(dec_h, dec_r, "slot state mutated on MTP BUFFER_TOO_SMALL");
}

#[test]
fn invalid_opt_tel_header_fails_in_preflight_without_mutating_slots() {
    let vt = rk_mock_core::vtable();
    let create_fn = vt.core_create.unwrap();
    let load_fn = vt.core_load_weights.unwrap();
    let alloc_fn = vt.slot_alloc.unwrap();
    let step_fn = vt.step.unwrap();
    let destroy_fn = vt.core_destroy.unwrap();

    let mut raw_core: *mut LmfCore = core::ptr::null_mut();
    let create_params = rk_abi::LmfCoreCreateParams {
        struct_size: size_of::<rk_abi::LmfCoreCreateParams>() as u32,
        abi_version: LMF_ABI_VERSION,
        device_index: 0,
        max_batch_slots: 4,
        max_seq_len: 64,
        flags: 0,
        topology: core::ptr::null(),
        core_options_json: core::ptr::null(),
    };
    assert_eq!(unsafe { create_fn(&create_params, &mut raw_core) }, LMF_OK);

    let model_dir = std::ffi::CString::new("mock/weights").unwrap();
    let load_params = rk_abi::LmfWeightLoadParams {
        struct_size: size_of::<rk_abi::LmfWeightLoadParams>() as u32,
        abi_version: LMF_ABI_VERSION,
        flags: 0,
        _pad0: 0,
        model_dir: model_dir.as_ptr(),
        aux_dir: core::ptr::null(),
        spill_dir: core::ptr::null(),
    };
    assert_eq!(unsafe { load_fn(raw_core, &load_params) }, LMF_OK);

    let mut slot_id = 0u32;
    assert_eq!(unsafe { alloc_fn(raw_core, &mut slot_id) }, LMF_OK);

    let prompt = [7u32, 11, 13];
    let pos0 = [0u32];
    let rc_pre = [prompt.len() as u32];
    let slots = [slot_id];
    let mut out_tok = [0u32; 4];

    let pre_in = LmfStepInput {
        struct_size: size_of::<LmfStepInput>() as u32,
        abi_version: LMF_ABI_VERSION,
        mode: LMF_STEP_PREFILL,
        flags: LMF_STEP_FLAG_DETERMINISTIC,
        num_slots: 1,
        total_tokens: prompt.len() as u32,
        top_k: 0,
        _pad0: 0,
        slot_ids: slots.as_ptr(),
        pos_offsets: pos0.as_ptr(),
        row_counts: rc_pre.as_ptr(),
        token_ids: prompt.as_ptr(),
        vision_span_counts: core::ptr::null(),
        vision_spans: core::ptr::null(),
    };
    let mut step_out = LmfStepOutput {
        struct_size: size_of::<LmfStepOutput>() as u32,
        abi_version: LMF_ABI_VERSION,
        out_tokens_cap: out_tok.len() as u32,
        out_topk_rows_cap: 0,
        out_tokens: out_tok.as_mut_ptr(),
        out_accepted_counts: core::ptr::null_mut(),
        out_top_ids: core::ptr::null_mut(),
        out_top_logits: core::ptr::null_mut(),
        out_row_lse: core::ptr::null_mut(),
    };

    // 1. Bad opt_tel struct_size on PREFILL -> LMF_ERR_INVALID_ARG, slot remains at pos 0.
    let mut bad_size_tel = LmfStepTelemetry {
        struct_size: 4,
        abi_version: LMF_ABI_VERSION,
        ..Default::default()
    };
    assert_eq!(
        unsafe { step_fn(raw_core, &pre_in, &mut step_out, &mut bad_size_tel) },
        LMF_ERR_INVALID_ARG
    );

    // 2. Bad opt_tel major ABI version on PREFILL -> LMF_ERR_ABI_MISMATCH, slot still at pos 0.
    let mut bad_abi_tel = LmfStepTelemetry {
        struct_size: size_of::<LmfStepTelemetry>() as u32,
        abi_version: 2u32 << 16,
        ..Default::default()
    };
    assert_eq!(
        unsafe { step_fn(raw_core, &pre_in, &mut step_out, &mut bad_abi_tel) },
        LMF_ERR_ABI_MISMATCH
    );

    // 3. Valid PREFILL at pos 0 succeeds cleanly (proving neither bad opt_tel mutated slot).
    assert_eq!(
        unsafe { step_fn(raw_core, &pre_in, &mut step_out, core::ptr::null_mut()) },
        LMF_OK
    );
    let tok_after_pre = out_tok[0];

    // 4. Bad opt_tel on DECODE and VERIFY_REPLAY must also fail without advancing slot pos.
    let pos_dec = [prompt.len() as u32];
    let rc_dec = [1u32];
    let dec_toks = [tok_after_pre];
    let dec_in = LmfStepInput {
        mode: LMF_STEP_DECODE,
        total_tokens: 1,
        pos_offsets: pos_dec.as_ptr(),
        row_counts: rc_dec.as_ptr(),
        token_ids: dec_toks.as_ptr(),
        ..pre_in
    };
    assert_eq!(
        unsafe { step_fn(raw_core, &dec_in, &mut step_out, &mut bad_size_tel) },
        LMF_ERR_INVALID_ARG
    );

    let ver_toks = [tok_after_pre, tok_after_pre + 1];
    let rc_ver = [2u32];
    let ver_in = LmfStepInput {
        mode: LMF_STEP_VERIFY_REPLAY,
        total_tokens: 2,
        pos_offsets: pos_dec.as_ptr(),
        row_counts: rc_ver.as_ptr(),
        token_ids: ver_toks.as_ptr(),
        ..pre_in
    };
    assert_eq!(
        unsafe { step_fn(raw_core, &ver_in, &mut step_out, &mut bad_abi_tel) },
        LMF_ERR_ABI_MISMATCH
    );

    // Valid DECODE at original pos_dec succeeds (slot was not advanced by bad opt_tel calls).
    assert_eq!(
        unsafe { step_fn(raw_core, &dec_in, &mut step_out, core::ptr::null_mut()) },
        LMF_OK
    );

    unsafe { destroy_fn(raw_core) };
}
