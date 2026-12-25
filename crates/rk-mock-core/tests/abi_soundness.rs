//! Soundness tests for safe `CoreHandle::step` validation, telemetry, vision spans, and error fallback.

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, LMF_DTYPE_U8, LMF_STEP_DECODE,
    LMF_STEP_FLAG_CAPTURE_PHASE, LMF_STEP_PREFILL, LmfPhaseSample, StepInputView, StepOutputView,
    StepTelemetryView, WeightLoadConfig,
};

fn make_core() -> CoreHandle {
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("static vtable");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 128,
            ..Default::default()
        },
    )
    .expect("core_create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    core
}

#[test]
fn step_rejects_mismatched_row_counts_sum_and_short_accepted_counts() {
    let mut core = make_core();
    let s0 = core.slot_alloc().expect("s0");
    let s1 = core.slot_alloc().expect("s1");
    let mut out = [0u32; 2];

    // sum(row_counts) = 5 != token_ids.len() = 3
    let err = core
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: 0,
                top_k: 0,
                slot_ids: &[s0, s1],
                pos_offsets: &[0, 0],
                row_counts: &[3, 2],
                token_ids: &[1, 2, 3],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect_err("mismatched row_counts sum must fail");
    assert!(matches!(err, AbiError::InvalidArgument(_)));

    // Passing out_accepted_counts shorter than num_slots even without USE_MTP must fail.
    let mut short_acc = [0u32; 1];
    let err_acc = core
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: 0,
                top_k: 0,
                slot_ids: &[s0, s1],
                pos_offsets: &[0, 0],
                row_counts: &[1, 1],
                token_ids: &[10, 20],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out),
                out_accepted_counts: Some(&mut short_acc),
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect_err("short out_accepted_counts must fail");
    assert!(matches!(err_acc, AbiError::InvalidArgument(_)));

    core.slot_free(s0).expect("free s0");
    core.slot_free(s1).expect("free s1");
}

#[test]
fn step_rejects_foreign_vision_span_and_captures_safe_telemetry() {
    let mut core_a = make_core();
    let mut core_b = make_core();
    let slot_a = core_a.slot_alloc().expect("slot_a");
    let foreign_span = core_b
        .vision_encode(LMF_DTYPE_U8, 8, 8, 3, 1, &[3u8; 32])
        .expect("foreign vision span");

    let mut out = [0u32; 1];
    let err = core_a
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: 0,
                top_k: 0,
                slot_ids: &[slot_a],
                pos_offsets: &[0],
                row_counts: &[4],
                token_ids: &[1, 2, 3, 4],
                vision_span_counts: Some(&[1]),
                vision_spans: Some(&[&foreign_span]),
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect_err("vision span from another core must be rejected");
    assert!(matches!(err, AbiError::InvalidArgument(_)));

    let own_span = core_a
        .vision_encode(LMF_DTYPE_U8, 8, 8, 3, 1, &[5u8; 32])
        .expect("own vision span");
    let mut phases = [LmfPhaseSample::default(); 4];
    let mut tel = StepTelemetryView::new(Some(&mut phases));
    core_a
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_CAPTURE_PHASE,
                top_k: 0,
                slot_ids: &[slot_a],
                pos_offsets: &[0],
                row_counts: &[4],
                token_ids: &[1, 2, 3, 4],
                vision_span_counts: Some(&[1]),
                vision_spans: Some(&[&own_span]),
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            Some(&mut tel),
        )
        .expect("own vision span + safe telemetry succeeds");
    assert!(tel.phases_written > 0);
    assert_eq!(tel.written_phases().len(), tel.phases_written as usize);

    core_a.slot_free(slot_a).expect("free slot_a");
}

#[test]
fn core_last_error_falls_back_to_thread_local_when_per_core_is_empty() {
    let vt = rk_mock_core::vtable();
    let lib = CoreLibrary::from_static_vtable(vt).expect("static vtable");
    let core = make_core();

    // Trigger a thread-local error without touching `core`'s own per-core `last_err`.
    let err = lib
        .probe_caps(99)
        .expect_err("device_index 99 must fail with thread-local error");
    assert!(matches!(err, AbiError::Status { .. }));

    // `core.last_error()` must fall back to the thread-local error message.
    let msg = core.last_error();
    assert!(
        msg.contains("device_index 0"),
        "expected thread-local error fallback, got `{msg}`"
    );
}
