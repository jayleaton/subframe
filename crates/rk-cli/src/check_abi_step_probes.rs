//! Buffer-capacity, no-state-advance-on-error, and step-geometry probes for `subframe check-abi`.

use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, SF_CORE_CAP_DETERMINISTIC, SF_STEP_DECODE,
    SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, StatusCode, StepInputView,
    StepOutputView,
};

/// Verify short-by-one output buffer rejection (`SF_ERR_BUFFER_TOO_SMALL`), no-state-advance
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
    let deterministic = (meta.model.core_cap_flags & SF_CORE_CAP_DETERMINISTIC) != 0;

    // 1. PREFILL_NO_LOGITS accepts out_tokens = None and advances slot cleanly.
    step_slot(
        handle,
        SF_STEP_PREFILL,
        SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_PREFILL_NO_LOGITS,
        slot_id,
        0,
        2,
        &prompt[..2],
        None,
    )
    .map_err(|e| format!("PREFILL|PREFILL_NO_LOGITS with out_tokens=None failed: {e}"))?;

    // 2. Short-by-one PREFILL (with logits, cap=0 for 1 slot) must fail with BUFFER_TOO_SMALL
    //    and leave slot state untouched so an immediate valid retry succeeds identically.
    let mut empty_out = [0u32; 0];
    let tail = &prompt[2..];
    expect_status(
        step_slot(
            handle,
            SF_STEP_PREFILL,
            SF_STEP_FLAG_DETERMINISTIC,
            slot_id,
            2,
            tail.len() as u32,
            tail,
            Some(&mut empty_out),
        ),
        StatusCode::BufferTooSmall,
        "PREFILL with short-by-one out_tokens_cap=0",
    )?;

    let mut retry_prefill = [0u32; 1];
    step_slot(
        handle,
        SF_STEP_PREFILL,
        SF_STEP_FLAG_DETERMINISTIC,
        slot_id,
        2,
        tail.len() as u32,
        tail,
        Some(&mut retry_prefill),
    )
    .map_err(|e| format!("valid PREFILL retry after BUFFER_TOO_SMALL failed: {e}"))?;
    if deterministic && retry_prefill[0] != expected_prefill_tok {
        return Err(format!(
            "PREFILL retry after BUFFER_TOO_SMALL diverged (slot mutated on error?): got {} != expected {expected_prefill_tok}",
            retry_prefill[0]
        ));
    }

    // 3. Short-by-one DECODE (cap=0 for 1 slot) must fail with BUFFER_TOO_SMALL and not advance state.
    expect_status(
        step_slot(
            handle,
            SF_STEP_DECODE,
            SF_STEP_FLAG_DETERMINISTIC,
            slot_id,
            prompt.len() as u32,
            1,
            &retry_prefill,
            Some(&mut empty_out),
        ),
        StatusCode::BufferTooSmall,
        "DECODE with short-by-one out_tokens_cap=0",
    )?;

    let retry_decode = run_decode_one(
        handle,
        slot_id,
        prompt.len() as u32,
        retry_prefill[0],
        SF_STEP_FLAG_DETERMINISTIC,
    )
    .map_err(|e| format!("valid DECODE retry after BUFFER_TOO_SMALL failed: {e}"))?;
    if deterministic && retry_decode != expected_decode_tok {
        return Err(format!(
            "DECODE retry after BUFFER_TOO_SMALL diverged (slot mutated on error?): got {retry_decode} != expected {expected_decode_tok}"
        ));
    }

    // 4. Short-by-one VERIFY_REPLAY (`verify_rows` input tokens, `out_tokens_cap = verify_rows - 1`)
    //    must fail with BUFFER_TOO_SMALL and leave slot state untouched so an immediate valid retry
    //    with `verify_rows` succeeds. Respects `max_draft_width == 0` cores (`verify_rows = 1`).
    let verify_rows: usize = if meta.model.max_draft_width > 0 { 2 } else { 1 };
    let verify_toks_buf = [retry_decode, (retry_decode + 1) % meta.model.vocab_size];
    let verify_toks = &verify_toks_buf[..verify_rows];
    let short_verify_cap = verify_rows - 1;
    let mut short_verify_buf = [0u32; 2];
    expect_status(
        step_slot(
            handle,
            SF_STEP_VERIFY_REPLAY,
            SF_STEP_FLAG_DETERMINISTIC,
            slot_id,
            (prompt.len() + 1) as u32,
            verify_rows as u32,
            verify_toks,
            Some(&mut short_verify_buf[..short_verify_cap]),
        ),
        StatusCode::BufferTooSmall,
        &format!(
            "VERIFY_REPLAY with short-by-one out_tokens_cap={short_verify_cap} for {verify_rows} token(s)"
        ),
    )?;

    let mut retry_verify_buf = [0u32; 2];
    step_slot(
        handle,
        SF_STEP_VERIFY_REPLAY,
        SF_STEP_FLAG_DETERMINISTIC,
        slot_id,
        (prompt.len() + 1) as u32,
        verify_rows as u32,
        verify_toks,
        Some(&mut retry_verify_buf[..verify_rows]),
    )
    .map_err(|e| format!("valid VERIFY_REPLAY retry after BUFFER_TOO_SMALL failed: {e}"))?;
    handle
        .slot_rollback(slot_id)
        .map_err(|e| format!("slot_rollback after VERIFY_REPLAY retry failed: {e}"))?;

    // 5. Bad geometry probes: DECODE with row_counts=[2] and PREFILL with row_counts=[0].
    let mut bad_out = [0u32; 2];
    expect_status(
        step_slot(
            handle,
            SF_STEP_DECODE,
            SF_STEP_FLAG_DETERMINISTIC,
            slot_id,
            (prompt.len() + 1) as u32,
            2,
            &verify_toks_buf,
            Some(&mut bad_out),
        ),
        StatusCode::InvalidArg,
        "DECODE with row_counts[0]=2",
    )?;
    expect_status(
        step_slot(
            handle,
            SF_STEP_PREFILL,
            SF_STEP_FLAG_DETERMINISTIC,
            slot_id,
            (prompt.len() + 1) as u32,
            0,
            &[],
            Some(&mut bad_out[..1]),
        ),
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
                mode: SF_STEP_PREFILL,
                flags: SF_STEP_FLAG_DETERMINISTIC
                    | SF_STEP_FLAG_RETURN_TOPK
                    | SF_STEP_FLAG_ALL_ROW_LOGITS,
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

        let retry_tok = run_prefill_one(handle, slot_id, prompt).map_err(|e| {
            format!("valid PREFILL retry after short topk BUFFER_TOO_SMALL failed: {e}")
        })?;
        if deterministic && retry_tok != expected_prefill_tok {
            return Err(format!(
                "PREFILL retry after short topk BUFFER_TOO_SMALL diverged (slot mutated on error?): got {retry_tok} != expected {expected_prefill_tok}"
            ));
        }
    }

    Ok(())
}

/// Probe unknown/reserved `SF_STEP_FLAG_*` bit rejection (`SF_ERR_UNSUPPORTED`) without
/// advancing slot state.
pub(crate) fn check_unknown_step_flag_rejection(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    slot_id: u32,
    pos_offset: u32,
    input_tok: u32,
    expected_decode_tok: u32,
) -> Result<(), String> {
    const UNKNOWN_STEP_FLAG: u32 = 1u32 << 31;
    let res = run_decode_one(
        handle,
        slot_id,
        pos_offset,
        input_tok,
        SF_STEP_FLAG_DETERMINISTIC | UNKNOWN_STEP_FLAG,
    )
    .map(|_| ());
    expect_status(
        res,
        StatusCode::Unsupported,
        "DECODE with unknown SF_STEP_FLAG bit (1<<31)",
    )?;

    let retry_tok = run_decode_one(
        handle,
        slot_id,
        pos_offset,
        input_tok,
        SF_STEP_FLAG_DETERMINISTIC,
    )
    .map_err(|e| format!("valid DECODE retry after unknown step flag failed: {e}"))?;
    if retry_tok >= meta.model.vocab_size {
        return Err(format!(
            "DECODE retry after unknown step flag emitted out-of-range token {retry_tok} >= vocab_size {}",
            meta.model.vocab_size
        ));
    }
    if (meta.model.core_cap_flags & SF_CORE_CAP_DETERMINISTIC) != 0
        && retry_tok != expected_decode_tok
    {
        return Err(format!(
            "DECODE retry after unknown step flag diverged (slot mutated on error?): got {retry_tok} != expected {expected_decode_tok}"
        ));
    }
    Ok(())
}

/// Probe `slot_commit_batch` preflight validation and atomicity:
/// 1. `[valid_slot, SF_INVALID_SLOT_ID]` with `[0, 1]` must fail with `SF_ERR_INVALID_SLOT`,
///    leave `valid_slot`'s pending verify intact so a valid commit(`1`) succeeds, and preserve
///    deterministic follow-up `DECODE` output.
/// 2. `[valid_slot, valid_slot]` must fail with `SF_ERR_INVALID_ARG`, leave `valid_slot`'s
///    pending verify intact so a valid rollback commit(`0`) succeeds, and preserve deterministic
///    follow-up `DECODE` output.
/// 3. `accepted_tokens > verified_count` must fail with `SF_ERR_INVALID_ARG`, leave `valid_slot`'s
///    pending verify intact so a valid commit(`1`) succeeds, and preserve deterministic follow-up
///    `DECODE` output.
pub(crate) fn check_batch_commit_preflight_atomicity(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    slot_id: u32,
    prompt: &[u32],
) -> Result<(), String> {
    let deterministic = (meta.model.core_cap_flags & SF_CORE_CAP_DETERMINISTIC) != 0;
    let verify_rows: usize = if meta.model.max_draft_width > 0 { 2 } else { 1 };
    let prompt_len = prompt.len() as u32;

    // Establish clean reference tokens: PREFILL(prompt) -> DECODE(pos=len) -> DECODE(pos=len+1).
    handle
        .slot_reset(slot_id)
        .map_err(|e| format!("slot_reset before commit preflight reference failed: {e}"))?;
    let ref_prefill = run_prefill_one(handle, slot_id, prompt)
        .map_err(|e| format!("reference PREFILL before commit preflight failed: {e}"))?;
    let ref_dec1 = run_decode_one(
        handle,
        slot_id,
        prompt_len,
        ref_prefill,
        SF_STEP_FLAG_DETERMINISTIC,
    )
    .map_err(|e| format!("reference DECODE #1 before commit preflight failed: {e}"))?;
    let ref_dec2 = run_decode_one(
        handle,
        slot_id,
        prompt_len + 1,
        ref_dec1,
        SF_STEP_FLAG_DETERMINISTIC,
    )
    .map_err(|e| format!("reference DECODE #2 before commit preflight failed: {e}"))?;

    let mut verify_out = [0u32; 2];
    let run_verify = |h: &mut CoreHandle, out: &mut [u32; 2]| -> Result<u32, String> {
        h.slot_reset(slot_id)
            .map_err(|e| format!("slot_reset before commit preflight failed: {e}"))?;
        let pf = run_prefill_one(h, slot_id, prompt)
            .map_err(|e| format!("PREFILL before commit preflight failed: {e}"))?;
        let verify_toks_buf = [pf, (pf + 1) % meta.model.vocab_size];
        h.step(
            &StepInputView {
                mode: SF_STEP_VERIFY_REPLAY,
                flags: SF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[prompt_len],
                row_counts: &[verify_rows as u32],
                token_ids: &verify_toks_buf[..verify_rows],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out[..verify_rows]),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("VERIFY_REPLAY before commit preflight failed: {e}"))?;
        Ok(pf)
    };

    let check_followup_decode = |h: &mut CoreHandle,
                                 pos: u32,
                                 tok: u32,
                                 expected: u32,
                                 ctx: &str|
     -> Result<(), String> {
        let got = run_decode_one(h, slot_id, pos, tok, SF_STEP_FLAG_DETERMINISTIC)
            .map_err(|e| format!("{ctx}: follow-up DECODE failed: {e}"))?;
        if got >= meta.model.vocab_size {
            return Err(format!(
                "{ctx}: follow-up DECODE emitted out-of-range token {got} >= vocab_size {}",
                meta.model.vocab_size
            ));
        }
        if deterministic && got != expected {
            return Err(format!(
                "{ctx}: follow-up DECODE diverged (slot state mutated on rejected commit): got {got} != expected {expected}"
            ));
        }
        Ok(())
    };

    // 1. Mixed valid + invalid slot batch must fail without rolling back/committing slot 0.
    let _ = run_verify(handle, &mut verify_out)?;
    expect_status(
        handle.slot_commit_batch(&[slot_id, rk_abi::SF_INVALID_SLOT_ID], &[0, 1]),
        StatusCode::InvalidSlot,
        "slot_commit_batch with trailing SF_INVALID_SLOT_ID",
    )?;
    handle.slot_commit_batch(&[slot_id], &[1]).map_err(|e| {
        format!(
            "slot_commit_batch mutated slot 0 before failing on trailing invalid slot \
             (valid follow-up commit failed: {e})"
        )
    })?;
    check_followup_decode(
        handle,
        prompt_len + 1,
        verify_out[0],
        ref_dec2,
        "post-invalid-slot commit(1)",
    )?;

    // 2. Duplicate slot_id in batch must fail with InvalidArg without mutating slot 0.
    let pf_dup = run_verify(handle, &mut verify_out)?;
    expect_status(
        handle.slot_commit_batch(&[slot_id, slot_id], &[1, 1]),
        StatusCode::InvalidArg,
        "slot_commit_batch with duplicate slot_id",
    )?;
    handle.slot_commit_batch(&[slot_id], &[0]).map_err(|e| {
        format!(
            "slot_commit_batch mutated slot 0 before failing on duplicate slot_id \
             (valid follow-up rollback failed: {e})"
        )
    })?;
    check_followup_decode(
        handle,
        prompt_len,
        pf_dup,
        ref_dec1,
        "post-duplicate-slot rollback(0)",
    )?;

    // 3. accepted_tokens > verified_count must fail with InvalidArg without mutating slot 0.
    let _ = run_verify(handle, &mut verify_out)?;
    expect_status(
        handle.slot_commit_batch(&[slot_id], &[(verify_rows as u32) + 1]),
        StatusCode::InvalidArg,
        "slot_commit_batch with accepted_tokens > verified_count",
    )?;
    handle.slot_commit_batch(&[slot_id], &[1]).map_err(|e| {
        format!(
            "slot_commit_batch mutated slot after rejecting accepted_tokens > verified_count \
             (valid follow-up commit failed: {e})"
        )
    })?;
    check_followup_decode(
        handle,
        prompt_len + 1,
        verify_out[0],
        ref_dec2,
        "post-overflow-accepted commit(1)",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn step_slot(
    handle: &mut CoreHandle,
    mode: u32,
    flags: u32,
    slot_id: u32,
    pos_offset: u32,
    row_count: u32,
    token_ids: &[u32],
    out_tokens: Option<&mut [u32]>,
) -> Result<(), AbiError> {
    handle.step(
        &StepInputView {
            mode,
            flags,
            top_k: 0,
            slot_ids: &[slot_id],
            pos_offsets: &[pos_offset],
            row_counts: &[row_count],
            token_ids,
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens,
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
}

fn run_prefill_one(handle: &mut CoreHandle, slot_id: u32, prompt: &[u32]) -> Result<u32, AbiError> {
    let mut out = [0u32; 1];
    step_slot(
        handle,
        SF_STEP_PREFILL,
        SF_STEP_FLAG_DETERMINISTIC,
        slot_id,
        0,
        prompt.len() as u32,
        prompt,
        Some(&mut out),
    )?;
    Ok(out[0])
}

fn run_decode_one(
    handle: &mut CoreHandle,
    slot_id: u32,
    pos_offset: u32,
    input_tok: u32,
    flags: u32,
) -> Result<u32, AbiError> {
    let mut out = [0u32; 1];
    step_slot(
        handle,
        SF_STEP_DECODE,
        flags,
        slot_id,
        pos_offset,
        1,
        &[input_tok],
        Some(&mut out),
    )?;
    Ok(out[0])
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
