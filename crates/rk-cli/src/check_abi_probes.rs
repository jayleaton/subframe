//! Positive and negative optional-capability probes for `lmf check-abi`.

use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, LMF_CORE_CAP_DETERMINISTIC, LMF_INVALID_SLOT_ID,
    LMF_STEP_DECODE, LMF_STEP_FLAG_ALL_ROW_LOGITS, LMF_STEP_FLAG_DETERMINISTIC,
    LMF_STEP_FLAG_RETURN_TOPK, LMF_STEP_FLAG_USE_MTP, LMF_STEP_PREFILL, StatusCode, StepInputView,
    StepOutputView,
};

pub(crate) fn validate_topk_rows(
    label: &str,
    rows: usize,
    k: usize,
    vocab_size: u32,
    top_ids: &[u32],
    top_logits: &[f32],
    row_lse: &[f32],
) -> Result<(), String> {
    for (row, &lse) in row_lse.iter().enumerate().take(rows) {
        if !lse.is_finite() {
            return Err(format!(
                "{label}: row {row} emitted non-finite row_lse={lse}"
            ));
        }
        let base = row * k;
        for j in 0..k {
            let tid = top_ids[base + j];
            if tid >= vocab_size {
                return Err(format!(
                    "{label}: row {row} top_ids[{j}]={tid} >= vocab_size {vocab_size}"
                ));
            }
            let logit = top_logits[base + j];
            if !logit.is_finite() {
                return Err(format!(
                    "{label}: row {row} top_logits[{j}] is non-finite ({logit})"
                ));
            }
            if j > 0 && top_logits[base + j - 1] < logit {
                return Err(format!(
                    "{label}: row {row} top_logits not descending at index {j} ({} < {logit})",
                    top_logits[base + j - 1]
                ));
            }
        }
        if k > 0 && lse + 1e-4 < top_logits[base] {
            return Err(format!(
                "{label}: row {row} row_lse ({lse}) < top_logits[0] ({})",
                top_logits[base]
            ));
        }
    }
    Ok(())
}

pub(crate) fn clone_cow_if_supported(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    slot_id: u32,
    prefix_tokens: u32,
) -> Result<Option<u32>, String> {
    if !meta.supports_slot_cow() {
        return Ok(None);
    }
    let cloned = handle
        .slot_clone_cow(slot_id, prefix_tokens)
        .map_err(|e| format!("slot_clone_cow failed despite LMF_CORE_CAP_SLOT_COW: {e}"))?;
    if cloned == slot_id || cloned == LMF_INVALID_SLOT_ID {
        return Err(format!(
            "slot_clone_cow returned invalid/duplicate dst slot {cloned} (src={slot_id})"
        ));
    }
    let stats = handle
        .slot_stats()
        .map_err(|e| format!("slot_stats after slot_clone_cow failed: {e}"))?;
    if stats.active_slots < 2 {
        return Err(format!(
            "slot_stats reported active_slots={} after slot_clone_cow (expected >= 2)",
            stats.active_slots
        ));
    }
    Ok(Some(cloned))
}

pub(crate) fn verify_and_free_cow_slot(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    cow_slot: u32,
    pos_offset: u32,
    input_tok: u32,
    expected_src_tok: u32,
) -> Result<(), String> {
    let mut cow_decode_out = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &[cow_slot],
                pos_offsets: &[pos_offset],
                row_counts: &[1],
                token_ids: &[input_tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut cow_decode_out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("DECODE on slot_clone_cow dst slot failed: {e}"))?;
    if cow_decode_out[0] >= meta.model.vocab_size {
        return Err(format!(
            "slot_clone_cow dst emitted out-of-range token {} >= vocab_size {}",
            cow_decode_out[0], meta.model.vocab_size
        ));
    }
    if (meta.model.core_cap_flags & LMF_CORE_CAP_DETERMINISTIC) != 0
        && cow_decode_out[0] != expected_src_tok
    {
        return Err(format!(
            "slot_clone_cow dst diverged from src under LMF_CORE_CAP_DETERMINISTIC: dst={} != src={expected_src_tok}",
            cow_decode_out[0]
        ));
    }
    handle
        .slot_free(cow_slot)
        .map_err(|e| format!("slot_free(cow_slot) failed: {e}"))
}

pub(crate) fn check_positive_logits_topk(
    handle: &mut CoreHandle,
    slot_id: u32,
    prompt: &[u32],
    vocab_size: u32,
) -> Result<(), String> {
    let k = 4u32.min(vocab_size) as usize;
    let n_rows = prompt.len();

    let mut prefill_tok = [0u32; 1];
    let mut prefill_ids = vec![0u32; n_rows * k];
    let mut prefill_logits = vec![0.0f32; n_rows * k];
    let mut prefill_lse = vec![0.0f32; n_rows];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_DETERMINISTIC
                    | LMF_STEP_FLAG_RETURN_TOPK
                    | LMF_STEP_FLAG_ALL_ROW_LOGITS,
                top_k: k as u32,
                slot_ids: &[slot_id],
                pos_offsets: &[0],
                row_counts: &[n_rows as u32],
                token_ids: prompt,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut prefill_tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut prefill_ids),
                out_top_logits: Some(&mut prefill_logits),
                out_row_lse: Some(&mut prefill_lse),
                out_topk_rows_cap: n_rows as u32,
            },
            None,
        )
        .map_err(|e| format!("PREFILL|RETURN_TOPK|ALL_ROW_LOGITS failed: {e}"))?;

    validate_topk_rows(
        "PREFILL|RETURN_TOPK|ALL_ROW_LOGITS",
        n_rows,
        k,
        vocab_size,
        &prefill_ids,
        &prefill_logits,
        &prefill_lse,
    )?;
    let last_top0 = prefill_ids[(n_rows - 1) * k];
    if last_top0 != prefill_tok[0] {
        return Err(format!(
            "PREFILL|RETURN_TOPK|ALL_ROW_LOGITS: last row top_ids[0]={last_top0} != argmax out_tokens[0]={}",
            prefill_tok[0]
        ));
    }

    let mut decode_tok = [0u32; 1];
    let mut decode_ids = vec![0u32; k];
    let mut decode_logits = vec![0.0f32; k];
    let mut decode_lse = [0.0f32; 1];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_RETURN_TOPK,
                top_k: k as u32,
                slot_ids: &[slot_id],
                pos_offsets: &[n_rows as u32],
                row_counts: &[1],
                token_ids: &prefill_tok,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut decode_tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut decode_ids),
                out_top_logits: Some(&mut decode_logits),
                out_row_lse: Some(&mut decode_lse),
                out_topk_rows_cap: 1,
            },
            None,
        )
        .map_err(|e| format!("DECODE|RETURN_TOPK failed: {e}"))?;

    validate_topk_rows(
        "DECODE|RETURN_TOPK",
        1,
        k,
        vocab_size,
        &decode_ids,
        &decode_logits,
        &decode_lse,
    )?;
    if decode_ids[0] != decode_tok[0] {
        return Err(format!(
            "DECODE|RETURN_TOPK: top_ids[0]={} != argmax out_tokens[0]={}",
            decode_ids[0], decode_tok[0]
        ));
    }
    Ok(())
}

pub(crate) fn check_positive_in_model_mtp(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    slot_id: u32,
    prompt: &[u32],
) -> Result<(), String> {
    if meta.model.max_draft_width == 0 {
        return Err(
            "core advertises LMF_CORE_CAP_IN_MODEL_MTP but reports max_draft_width=0".to_string(),
        );
    }
    let max_emit = meta.model.max_draft_width as usize + 1;
    let vocab_size = meta.model.vocab_size;

    let mut prefill_tok = [0u32; 1];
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
                out_tokens: Some(&mut prefill_tok),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("PREFILL before IN_MODEL_MTP probe failed: {e}"))?;

    let mut mtp_out = vec![0u32; max_emit];
    let mut accepted = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_USE_MTP,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[prompt.len() as u32],
                row_counts: &[1],
                token_ids: &prefill_tok,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut mtp_out),
                out_accepted_counts: Some(&mut accepted),
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("DECODE|USE_MTP failed despite LMF_CORE_CAP_IN_MODEL_MTP: {e}"))?;

    let emitted = accepted[0] as usize;
    if emitted == 0 || emitted > max_emit {
        return Err(format!(
            "DECODE|USE_MTP returned out_accepted_counts[0]={emitted}, expected 1..={max_emit}"
        ));
    }
    for (j, &tok) in mtp_out.iter().enumerate().take(emitted) {
        if tok >= vocab_size {
            return Err(format!(
                "DECODE|USE_MTP emitted out-of-range token[{j}]={tok} >= vocab_size {vocab_size}"
            ));
        }
    }

    if (meta.model.core_cap_flags & LMF_CORE_CAP_DETERMINISTIC) != 0 {
        handle
            .slot_reset(slot_id)
            .map_err(|e| format!("slot_reset for MTP parity check failed: {e}"))?;
        let mut ref_prefill = [0u32; 1];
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
                    out_tokens: Some(&mut ref_prefill),
                    out_accepted_counts: None,
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )
            .map_err(|e| format!("reference PREFILL for MTP parity failed: {e}"))?;

        let mut feed = ref_prefill[0];
        let mut plain_tok = [0u32; 1];
        for (j, &mtp_tok) in mtp_out.iter().enumerate().take(emitted) {
            handle
                .step(
                    &StepInputView {
                        mode: LMF_STEP_DECODE,
                        flags: LMF_STEP_FLAG_DETERMINISTIC,
                        top_k: 0,
                        slot_ids: &[slot_id],
                        pos_offsets: &[(prompt.len() + j) as u32],
                        row_counts: &[1],
                        token_ids: &[feed],
                        vision_span_counts: None,
                        vision_spans: None,
                    },
                    &mut StepOutputView {
                        out_tokens: Some(&mut plain_tok),
                        out_accepted_counts: None,
                        out_top_ids: None,
                        out_top_logits: None,
                        out_row_lse: None,
                        out_topk_rows_cap: 0,
                    },
                    None,
                )
                .map_err(|e| format!("reference DECODE step {j} for MTP parity failed: {e}"))?;
            if plain_tok[0] != mtp_tok {
                return Err(format!(
                    "DECODE|USE_MTP diverged from plain DECODE at offset {j}: mtp={mtp_tok} != plain={}",
                    plain_tok[0]
                ));
            }
            feed = plain_tok[0];
        }
    }
    Ok(())
}

pub(crate) fn check_unsupported_flags(
    handle: &mut CoreHandle,
    meta: &CoreMetadata,
    slot_id: u32,
    pos_offset: u32,
    tok: u32,
) -> Result<(), String> {
    if !meta.supports_logits_topk() {
        let mut out_tok = [0u32; 1];
        let mut ids = [0u32; 4];
        let mut logits = [0.0f32; 4];
        let mut lse = [0.0f32; 1];
        let res = handle.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_RETURN_TOPK,
                top_k: 4,
                slot_ids: &[slot_id],
                pos_offsets: &[pos_offset],
                row_counts: &[1],
                token_ids: &[tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut ids),
                out_top_logits: Some(&mut logits),
                out_row_lse: Some(&mut lse),
                out_topk_rows_cap: 1,
            },
            None,
        );
        match res {
            Err(AbiError::Status {
                code: StatusCode::Unsupported,
                ..
            }) => {}
            other => {
                return Err(format!(
                    "core does not advertise LMF_CORE_CAP_LOGITS_TOPK, expected \
                     LMF_ERR_UNSUPPORTED on LMF_STEP_FLAG_RETURN_TOPK, got {other:?}"
                ));
            }
        }
    }
    if !meta.supports_in_model_mtp() {
        let mut out_tok = [0u32; 4];
        let mut accepted = [0u32; 1];
        let res = handle.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_USE_MTP,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[pos_offset],
                row_counts: &[1],
                token_ids: &[tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: Some(&mut accepted),
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        );
        match res {
            Err(AbiError::Status {
                code: StatusCode::Unsupported,
                ..
            }) => {}
            other => {
                return Err(format!(
                    "core does not advertise LMF_CORE_CAP_IN_MODEL_MTP, expected \
                     LMF_ERR_UNSUPPORTED on LMF_STEP_FLAG_USE_MTP, got {other:?}"
                ));
            }
        }
    }
    Ok(())
}
