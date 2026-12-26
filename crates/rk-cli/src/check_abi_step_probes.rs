//! Buffer-capacity, no-state-advance-on-error, and step-geometry probes for `lmf check-abi`.

use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, LMF_CORE_CAP_DETERMINISTIC, LMF_STEP_DECODE,
    LMF_STEP_FLAG_ALL_ROW_LOGITS, LMF_STEP_FLAG_DETERMINISTIC, LMF_STEP_FLAG_PREFILL_NO_LOGITS,
    LMF_STEP_FLAG_RETURN_TOPK, LMF_STEP_PREFILL, LMF_STEP_VERIFY_REPLAY, StatusCode, StepInputView,
    StepOutputView,
};

/// Verify short-by-one output buffer rejection (`LMF_ERR_BUFFER_TOO_SMALL`), no-state-advance
/// on rejected steps with valid retry, `PREFILL_NO_LOGITS`, and bad geometry rejection.
pub(crate) fn check_step_buffer_and_geometry(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    slot_id: u32,
    prompt: &[u32],
    expected_prefill_tok: u32,
    expected_decode_tok: u32,
) -> Result<(), String> {
    assert!(prompt.len() >= 4, "probe prompt must have >= 4 tokens");
    let deterministic = (meta.model.core_cap_flags & LMF_CORE_CAP_DETERMINISTIC) != 0;

    // 1. PREFILL_NO_LOGITS accepts out_tokens = None and advances slot cleanly.
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_PREFILL_NO_LOGITS,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[0],
                row_counts: &[2],
                token_ids: &prompt[..2],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: None,
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("PREFILL|PREFILL_NO_LOGITS with out_tokens=None failed: {e}"))?;

    // 2. Short-by-one PREFILL (with logits, cap=0 for 1 slot) must fail with BUFFER_TOO_SMALL
    //    and leave slot state untouched so an immediate valid retry succeeds identically.
    let mut empty_out = [0u32; 0];
    let short_prefill = handle.step(
        &StepInputView {
            mode: LMF_STEP_PREFILL,
            flags: LMF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[slot_id],
            pos_offsets: &[2],
            row_counts: &[(prompt.len() - 2) as u32],
            token_ids: &prompt[2..],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut empty_out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    );
    expect_status(
        short_prefill,
        StatusCode::BufferTooSmall,
        "PREFILL with short-by-one out_tokens_cap=0",
    )?;

    let mut retry_prefill = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[2],
                row_counts: &[(prompt.len() - 2) as u32],
                token_ids: &prompt[2..],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut retry_prefill),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("valid PREFILL retry after BUFFER_TOO_SMALL failed: {e}"))?;
    if deterministic && retry_prefill[0] != expected_prefill_tok {
        return Err(format!(
            "PREFILL retry after BUFFER_TOO_SMALL diverged (slot mutated on error?): got {} != expected {expected_prefill_tok}",
            retry_prefill[0]
        ));
    }

    // 3. Short-by-one DECODE (cap=0 for 1 slot) must fail with BUFFER_TOO_SMALL and not advance state.
    let short_decode = handle.step(
        &StepInputView {
            mode: LMF_STEP_DECODE,
            flags: LMF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[slot_id],
            pos_offsets: &[prompt.len() as u32],
            row_counts: &[1],
            token_ids: &retry_prefill,
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut empty_out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    );
    expect_status(
        short_decode,
        StatusCode::BufferTooSmall,
        "DECODE with short-by-one out_tokens_cap=0",
    )?;

    let mut retry_decode = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[prompt.len() as u32],
                row_counts: &[1],
                token_ids: &retry_prefill,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut retry_decode),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("valid DECODE retry after BUFFER_TOO_SMALL failed: {e}"))?;
    if deterministic && retry_decode[0] != expected_decode_tok {
        return Err(format!(
            "DECODE retry after BUFFER_TOO_SMALL diverged (slot mutated on error?): got {} != expected {expected_decode_tok}",
            retry_decode[0]
        ));
    }

    // 4. Short-by-one VERIFY_REPLAY (`verify_rows` input tokens, `out_tokens_cap = verify_rows - 1`)
    //    must fail with BUFFER_TOO_SMALL and leave slot state untouched so an immediate valid retry
    //    with `verify_rows` succeeds. Respects `max_draft_width == 0` cores (`verify_rows = 1`).
    let verify_rows: usize = if meta.model.max_draft_width > 0 { 2 } else { 1 };
    let verify_toks_buf = [
        retry_decode[0],
        (retry_decode[0] + 1) % meta.model.vocab_size,
    ];
    let verify_toks = &verify_toks_buf[..verify_rows];
    let short_verify_cap = verify_rows - 1;
    let mut short_verify_buf = [0u32; 2];
    let short_verify = handle.step(
        &StepInputView {
            mode: LMF_STEP_VERIFY_REPLAY,
            flags: LMF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[slot_id],
            pos_offsets: &[(prompt.len() + 1) as u32],
            row_counts: &[verify_rows as u32],
            token_ids: verify_toks,
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut short_verify_buf[..short_verify_cap]),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    );
    expect_status(
        short_verify,
        StatusCode::BufferTooSmall,
        &format!(
            "VERIFY_REPLAY with short-by-one out_tokens_cap={short_verify_cap} for {verify_rows} token(s)"
        ),
    )?;

    let mut retry_verify_buf = [0u32; 2];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_VERIFY_REPLAY,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[(prompt.len() + 1) as u32],
                row_counts: &[verify_rows as u32],
                token_ids: verify_toks,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut retry_verify_buf[..verify_rows]),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("valid VERIFY_REPLAY retry after BUFFER_TOO_SMALL failed: {e}"))?;
    handle
        .slot_rollback(slot_id)
        .map_err(|e| format!("slot_rollback after VERIFY_REPLAY retry failed: {e}"))?;

    // 5. Bad geometry probes: DECODE with row_counts=[2] and PREFILL with row_counts=[0].
    let mut bad_out = [0u32; 2];
    let bad_decode = handle.step(
        &StepInputView {
            mode: LMF_STEP_DECODE,
            flags: LMF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[slot_id],
            pos_offsets: &[(prompt.len() + 1) as u32],
            row_counts: &[2],
            token_ids: &verify_toks_buf,
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut bad_out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    );
    expect_status(
        bad_decode,
        StatusCode::InvalidArg,
        "DECODE with row_counts[0]=2",
    )?;

    let bad_prefill_zero = handle.step(
        &StepInputView {
            mode: LMF_STEP_PREFILL,
            flags: LMF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[slot_id],
            pos_offsets: &[(prompt.len() + 1) as u32],
            row_counts: &[0],
            token_ids: &[],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut bad_out[..1]),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    );
    expect_status(
        bad_prefill_zero,
        StatusCode::InvalidArg,
        "PREFILL with row_counts[0]=0",
    )?;

    // 6. Short out_topk_rows_cap on PREFILL|RETURN_TOPK|ALL_ROW_LOGITS (when LOGITS_TOPK is
    //    supported): must fail with BUFFER_TOO_SMALL before mutating slot state.
    if meta.supports_logits_topk() {
        handle
            .slot_reset(slot_id)
            .map_err(|e| format!("slot_reset before short topk probe failed: {e}"))?;
        let top_k = 4u32.min(meta.model.vocab_size).max(1);
        let mut out_tok = [0u32; 1];
        let mut top_ids = vec![0u32; top_k as usize];
        let mut top_logits = vec![0.0f32; top_k as usize];
        let mut row_lse = [0.0f32; 1];
        let short_topk = handle.step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_DETERMINISTIC
                    | LMF_STEP_FLAG_RETURN_TOPK
                    | LMF_STEP_FLAG_ALL_ROW_LOGITS,
                top_k,
                slot_ids: &[slot_id],
                pos_offsets: &[0],
                row_counts: &[prompt.len() as u32],
                token_ids: prompt,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut top_ids),
                out_top_logits: Some(&mut top_logits),
                out_row_lse: Some(&mut row_lse),
                out_topk_rows_cap: 1,
            },
            None,
        );
        expect_status(
            short_topk,
            StatusCode::BufferTooSmall,
            "PREFILL|RETURN_TOPK|ALL_ROW_LOGITS with out_topk_rows_cap=1 < total_tokens",
        )?;

        let mut retry_tok = [0u32; 1];
        handle
            .step(
                &StepInputView {
                    mode: LMF_STEP_PREFILL,
                    flags: LMF_STEP_FLAG_DETERMINISTIC,
                    top_k: 0,
                    slot_ids: &[slot_id],
                    pos_offsets: &[0],
                    row_counts: &[prompt.len() as u32],
                    token_ids: prompt,
                    vision_span_counts: None,
                    vision_spans: None,
                },
                &mut StepOutputView {
                    out_tokens: Some(&mut retry_tok),
                    out_accepted_counts: None,
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )
            .map_err(|e| {
                format!("valid PREFILL retry after short topk BUFFER_TOO_SMALL failed: {e}")
            })?;
        if deterministic && retry_tok[0] != expected_prefill_tok {
            return Err(format!(
                "PREFILL retry after short topk BUFFER_TOO_SMALL diverged (slot mutated on error?): got {} != expected {expected_prefill_tok}",
                retry_tok[0]
            ));
        }
    }

    Ok(())
}

fn expect_status(
    res: Result<(), AbiError>,
    expected: StatusCode,
    context: &str,
) -> Result<(), String> {
    match res {
        Err(AbiError::Status { code, .. }) if code == expected => Ok(()),
        other => Err(format!("{context}: expected {expected}, got {other:?}")),
    }
}
