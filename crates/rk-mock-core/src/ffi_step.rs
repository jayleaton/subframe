//! Hot-path unified `step` execution entrypoint for `rk-mock-core` (zero heap allocations).

use crate::ffi_core::{check_header, core_mut, fail_core};
use crate::state::{
    MAX_VERIFY_TOKENS, MOCK_VOCAB_SIZE, MockVisionSpanState, PP_NON_TERMINAL_SENTINEL_LOGIT,
    advance_state, argmax_token, write_topk_row,
};
use core::mem::size_of;
use rk_abi::{
    SF_ERR_BUFFER_TOO_SMALL, SF_ERR_INVALID_ARG, SF_ERR_INVALID_SLOT, SF_ERR_UNSUPPORTED, SF_OK,
    SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_CAPTURE_PHASE,
    SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_FLAG_RETURN_TOPK,
    SF_STEP_FLAG_USE_MTP, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, SfCore, SfPhaseSample, SfStatus,
    SfStepInput, SfStepOutput, SfStepTelemetry, SfVisionSpan, write_fixed_c_str,
};

pub(crate) const KNOWN_STEP_FLAGS: u32 = SF_STEP_FLAG_DETERMINISTIC
    | SF_STEP_FLAG_USE_MTP
    | SF_STEP_FLAG_RETURN_TOPK
    | SF_STEP_FLAG_CAPTURE_PHASE
    | SF_STEP_FLAG_ALL_ROW_LOGITS
    | SF_STEP_FLAG_PREFILL_NO_LOGITS;
use std::time::Instant;

#[inline]
fn vision_mix_for_pos(spans: &[*mut SfVisionSpan], pos: u32) -> u64 {
    let mut mix = 0u64;
    for &sp in spans {
        if !sp.is_null() {
            // SAFETY: Non-null span pointers came from `mock_vision_encode`.
            let v = unsafe { &*sp.cast::<MockVisionSpanState>() };
            if v.insert_token_pos == pos {
                mix ^= v.digest;
            }
        }
    }
    mix
}

#[inline]
pub(crate) fn emit_topk_into(
    state: u64,
    row_idx: usize,
    top_k: u32,
    non_terminal_pp: bool,
    sentinel_tok: u32,
    out: &mut SfStepOutput,
) -> Result<(), SfStatus> {
    if row_idx >= out.out_topk_rows_cap as usize {
        return Err(SF_ERR_BUFFER_TOO_SMALL);
    }
    if out.out_top_ids.is_null() || out.out_top_logits.is_null() || out.out_row_lse.is_null() {
        return Err(SF_ERR_INVALID_ARG);
    }
    let k = top_k as usize;
    let base = row_idx * k;
    // SAFETY: Caller sized top-K buffers for `out_topk_rows_cap * top_k`.
    let ids = unsafe { core::slice::from_raw_parts_mut(out.out_top_ids.add(base), k) };
    let logits = unsafe { core::slice::from_raw_parts_mut(out.out_top_logits.add(base), k) };
    let lse = unsafe { &mut *out.out_row_lse.add(row_idx) };
    if non_terminal_pp {
        ids.fill(sentinel_tok);
        logits.fill(PP_NON_TERMINAL_SENTINEL_LOGIT);
        *lse = PP_NON_TERMINAL_SENTINEL_LOGIT;
    } else {
        write_topk_row(state, top_k, ids, logits, lse);
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn mock_step(
    core: *mut SfCore,
    input: *const SfStepInput,
    output: *mut SfStepOutput,
    opt_tel: *mut SfStepTelemetry,
) -> SfStatus {
    let start = if opt_tel.is_null() {
        None
    } else {
        Some(Instant::now())
    };
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if input.is_null() || output.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "step input or output is NULL");
    }
    // SAFETY: Non-null `input` and `output` pointers.
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    if let Err(code) = check_header(inp.struct_size, inp.abi_version, size_of::<SfStepInput>()) {
        return fail_core(c, code, "invalid SfStepInput header");
    }
    if let Err(code) = check_header(out.struct_size, out.abi_version, size_of::<SfStepOutput>()) {
        return fail_core(c, code, "invalid SfStepOutput header");
    }
    if !opt_tel.is_null() {
        // SAFETY: `opt_tel` is non-null.
        let tel = unsafe { &*opt_tel };
        if let Err(code) = check_header(
            tel.struct_size,
            tel.abi_version,
            size_of::<SfStepTelemetry>(),
        ) {
            return fail_core(c, code, "invalid SfStepTelemetry header");
        }
    }
    if (inp.flags & !KNOWN_STEP_FLAGS) != 0 {
        return fail_core(c, SF_ERR_UNSUPPORTED, "unknown SF_STEP_FLAG_* bit");
    }

    let n = inp.num_slots as usize;
    let total = inp.total_tokens as usize;
    if n == 0 {
        return SF_OK;
    }
    if inp.slot_ids.is_null()
        || inp.pos_offsets.is_null()
        || inp.row_counts.is_null()
        || (total > 0 && inp.token_ids.is_null())
    {
        return fail_core(c, SF_ERR_INVALID_ARG, "step input array pointer is NULL");
    }

    // SAFETY: Caller guarantees arrays match `num_slots` / `total_tokens`.
    let slot_ids = unsafe { core::slice::from_raw_parts(inp.slot_ids, n) };
    let pos_offsets = unsafe { core::slice::from_raw_parts(inp.pos_offsets, n) };
    let row_counts = unsafe { core::slice::from_raw_parts(inp.row_counts, n) };
    let token_ids = if total == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(inp.token_ids, total) }
    };

    let sum_rows: usize = row_counts.iter().map(|&r| r as usize).sum();
    if sum_rows != total {
        return fail_core(c, SF_ERR_INVALID_ARG, "sum(row_counts) != total_tokens");
    }

    let return_topk = (inp.flags & SF_STEP_FLAG_RETURN_TOPK) != 0;
    if return_topk && (inp.top_k == 0 || inp.top_k > MOCK_VOCAB_SIZE) {
        return fail_core(c, SF_ERR_INVALID_ARG, "invalid top_k for RETURN_TOPK");
    }

    let vision_counts = if !inp.vision_span_counts.is_null() && !inp.vision_spans.is_null() {
        // SAFETY: Both vision pointers are non-null and sized by `num_slots`.
        Some(unsafe { core::slice::from_raw_parts(inp.vision_span_counts, n) })
    } else {
        None
    };

    let mut tok_cursor = 0usize;
    let mut vision_cursor = 0usize;
    let mut out_cursor = 0usize;
    let mut topk_cursor = 0usize;
    let non_terminal_pp = c.topology.is_non_terminal_pp_stage();
    let sentinel_tok = c.topology.sentinel_token();

    match inp.mode {
        SF_STEP_PREFILL => {
            let no_logits = (inp.flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
            let all_rows = (inp.flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
            if !no_logits && (out.out_tokens.is_null() || (out.out_tokens_cap as usize) < n) {
                return fail_core(c, SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
            }
            if return_topk && !no_logits {
                let needed_topk_rows = if all_rows { total } else { n };
                if out.out_top_ids.is_null()
                    || out.out_top_logits.is_null()
                    || out.out_row_lse.is_null()
                {
                    return fail_core(c, SF_ERR_INVALID_ARG, "prefill RETURN_TOPK buffer is NULL");
                }
                if (out.out_topk_rows_cap as usize) < needed_topk_rows {
                    return fail_core(
                        c,
                        SF_ERR_BUFFER_TOO_SMALL,
                        "prefill topk rows buffer too small",
                    );
                }
            }
            for i in 0..n {
                let rc = row_counts[i] as usize;
                let pos0 = pos_offsets[i] as usize;
                if rc == 0 {
                    return fail_core(c, SF_ERR_INVALID_ARG, "prefill requires row_counts[i] >= 1");
                }
                let Some(slot) = c.slots.get(slot_ids[i] as usize) else {
                    return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
                };
                if !slot.active || slot.spilled {
                    return fail_core(c, SF_ERR_INVALID_SLOT, "slot inactive or spilled");
                }
                if pos0 != slot.seq_len || pos0 + rc > c.max_seq_len {
                    return fail_core(c, SF_ERR_INVALID_ARG, "prefill pos_offset out of bounds");
                }
            }
            for i in 0..n {
                let rc = row_counts[i] as usize;
                let pos0 = pos_offsets[i] as usize;
                let span_slice: &[*mut SfVisionSpan] = if let Some(vc) = vision_counts {
                    let sc = vc[i] as usize;
                    // SAFETY: Caller provided flattened `vision_spans`.
                    let s = unsafe {
                        core::slice::from_raw_parts(inp.vision_spans.add(vision_cursor), sc)
                    };
                    vision_cursor += sc;
                    s
                } else {
                    &[]
                };

                let slot = &mut c.slots[slot_ids[i] as usize];

                let mut cur = slot.state_history[pos0];
                for j in 0..rc {
                    let pos = (pos0 + j) as u32;
                    let vmix = vision_mix_for_pos(span_slice, pos);
                    cur = advance_state(cur, pos, token_ids[tok_cursor + j], vmix);
                    slot.state_history[pos0 + 1 + j] = cur;
                    if return_topk && all_rows {
                        if let Err(code) = emit_topk_into(
                            cur,
                            topk_cursor,
                            inp.top_k,
                            non_terminal_pp,
                            sentinel_tok,
                            out,
                        ) {
                            return fail_core(c, code, "prefill ALL_ROW_LOGITS buffer error");
                        }
                        topk_cursor += 1;
                    }
                }
                slot.seq_len = pos0 + rc;
                tok_cursor += rc;

                if !no_logits {
                    // SAFETY: `out_tokens` capacity `>= n` verified above.
                    unsafe {
                        *out.out_tokens.add(i) = if non_terminal_pp {
                            sentinel_tok
                        } else {
                            argmax_token(cur)
                        };
                    }
                    if return_topk && !all_rows {
                        if let Err(code) = emit_topk_into(
                            cur,
                            topk_cursor,
                            inp.top_k,
                            non_terminal_pp,
                            sentinel_tok,
                            out,
                        ) {
                            return fail_core(c, code, "prefill RETURN_TOPK buffer error");
                        }
                        topk_cursor += 1;
                    }
                }
            }
        }
        SF_STEP_DECODE => {
            let use_mtp = (inp.flags & SF_STEP_FLAG_USE_MTP) != 0;
            if use_mtp && out.out_accepted_counts.is_null() {
                return fail_core(
                    c,
                    SF_ERR_INVALID_ARG,
                    "DECODE|USE_MTP requires out_accepted_counts",
                );
            }
            if out.out_tokens.is_null() || (out.out_tokens_cap as usize) < n {
                return fail_core(c, SF_ERR_BUFFER_TOO_SMALL, "decode out_tokens too small");
            }
            if return_topk && !use_mtp {
                if out.out_top_ids.is_null()
                    || out.out_top_logits.is_null()
                    || out.out_row_lse.is_null()
                {
                    return fail_core(c, SF_ERR_INVALID_ARG, "decode RETURN_TOPK buffer is NULL");
                }
                if (out.out_topk_rows_cap as usize) < n {
                    return fail_core(
                        c,
                        SF_ERR_BUFFER_TOO_SMALL,
                        "decode topk rows buffer too small",
                    );
                }
            }
            let mut total_planned_mtp = 0usize;
            for i in 0..n {
                if row_counts[i] != 1 {
                    return fail_core(c, SF_ERR_INVALID_ARG, "decode requires row_counts[i] == 1");
                }
                let pos0 = pos_offsets[i] as usize;
                let Some(slot) = c.slots.get(slot_ids[i] as usize) else {
                    return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
                };
                if !slot.active || slot.spilled {
                    return fail_core(c, SF_ERR_INVALID_SLOT, "slot inactive or spilled");
                }
                if pos0 != slot.seq_len || pos0 + 1 > c.max_seq_len {
                    return fail_core(c, SF_ERR_INVALID_ARG, "decode pos_offset out of bounds");
                }
                if use_mtp {
                    let remaining_seq = c.max_seq_len - pos0;
                    let desired = 1 + ((slot.state_history[pos0] >> 48) as usize % 4);
                    total_planned_mtp += desired.min(remaining_seq);
                }
            }
            if use_mtp && (out.out_tokens_cap as usize) < total_planned_mtp {
                return fail_core(
                    c,
                    SF_ERR_BUFFER_TOO_SMALL,
                    "MTP out_tokens_cap smaller than planned batch emission",
                );
            }

            for i in 0..n {
                let pos0 = pos_offsets[i] as usize;
                let slot = &mut c.slots[slot_ids[i] as usize];

                let first_tok = token_ids[tok_cursor];
                tok_cursor += 1;

                if !use_mtp {
                    let next_state =
                        advance_state(slot.state_history[pos0], pos0 as u32, first_tok, 0);
                    slot.state_history[pos0 + 1] = next_state;
                    slot.seq_len = pos0 + 1;
                    // SAFETY: `out_tokens` has capacity `>= n`.
                    unsafe {
                        *out.out_tokens.add(i) = if non_terminal_pp {
                            sentinel_tok
                        } else {
                            argmax_token(next_state)
                        };
                    }
                    if return_topk {
                        if let Err(code) = emit_topk_into(
                            next_state,
                            topk_cursor,
                            inp.top_k,
                            non_terminal_pp,
                            sentinel_tok,
                            out,
                        ) {
                            return fail_core(c, code, "decode RETURN_TOPK buffer error");
                        }
                        topk_cursor += 1;
                    }
                } else {
                    let remaining_seq = c.max_seq_len - pos0;
                    let desired = 1 + ((slot.state_history[pos0] >> 48) as usize % 4);
                    let emitted = desired.min(remaining_seq);

                    let mut cur_state = slot.state_history[pos0];
                    let mut feed_tok = first_tok;
                    for m in 0..emitted {
                        cur_state = advance_state(cur_state, (pos0 + m) as u32, feed_tok, 0);
                        slot.state_history[pos0 + 1 + m] = cur_state;
                        let pred = argmax_token(cur_state);
                        // SAFETY: Preflight verified `sum(emitted) <= out_tokens_cap`.
                        unsafe {
                            *out.out_tokens.add(out_cursor + m) =
                                if non_terminal_pp { sentinel_tok } else { pred };
                        }
                        feed_tok = pred;
                    }
                    slot.seq_len = pos0 + emitted;
                    out_cursor += emitted;
                    // SAFETY: `out_accepted_counts` has length `>= n`.
                    unsafe {
                        *out.out_accepted_counts.add(i) = emitted as u32;
                    }
                }
            }
        }
        SF_STEP_VERIFY_REPLAY => {
            if out.out_tokens.is_null() || (out.out_tokens_cap as usize) < total {
                return fail_core(
                    c,
                    SF_ERR_BUFFER_TOO_SMALL,
                    "VERIFY_REPLAY out_tokens_cap < total_tokens",
                );
            }
            if return_topk {
                if out.out_top_ids.is_null()
                    || out.out_top_logits.is_null()
                    || out.out_row_lse.is_null()
                {
                    return fail_core(c, SF_ERR_INVALID_ARG, "verify RETURN_TOPK buffer is NULL");
                }
                if (out.out_topk_rows_cap as usize) < total {
                    return fail_core(
                        c,
                        SF_ERR_BUFFER_TOO_SMALL,
                        "verify topk rows buffer too small",
                    );
                }
            }
            for i in 0..n {
                let rc = row_counts[i] as usize;
                let pos0 = pos_offsets[i] as usize;
                if rc == 0 || rc > MAX_VERIFY_TOKENS {
                    return fail_core(
                        c,
                        SF_ERR_INVALID_ARG,
                        "VERIFY_REPLAY row_count outside 1..=max_draft_width+1",
                    );
                }
                let Some(slot) = c.slots.get(slot_ids[i] as usize) else {
                    return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
                };
                if !slot.active || slot.spilled {
                    return fail_core(c, SF_ERR_INVALID_SLOT, "slot inactive or spilled");
                }
                if pos0 != slot.seq_len || pos0 + rc > c.max_seq_len {
                    return fail_core(c, SF_ERR_INVALID_ARG, "verify pos_offset out of bounds");
                }
            }
            for i in 0..n {
                let rc = row_counts[i] as usize;
                let pos0 = pos_offsets[i] as usize;
                let slot = &mut c.slots[slot_ids[i] as usize];

                slot.has_snapshot = true;
                slot.snapshot_len = pos0;
                slot.pending_verify = true;
                slot.pending_verify_base_len = pos0;
                slot.pending_verify_len = rc;

                let mut cur = slot.state_history[pos0];
                for j in 0..rc {
                    cur = advance_state(cur, (pos0 + j) as u32, token_ids[tok_cursor + j], 0);
                    slot.pending_verify_states[j] = cur;
                    // SAFETY: `tok_cursor + j < total <= out_tokens_cap`.
                    unsafe {
                        *out.out_tokens.add(tok_cursor + j) = if non_terminal_pp {
                            sentinel_tok
                        } else {
                            argmax_token(cur)
                        };
                    }
                    if return_topk {
                        if let Err(code) = emit_topk_into(
                            cur,
                            topk_cursor,
                            inp.top_k,
                            non_terminal_pp,
                            sentinel_tok,
                            out,
                        ) {
                            return fail_core(c, code, "VERIFY_REPLAY RETURN_TOPK buffer error");
                        }
                        topk_cursor += 1;
                    }
                }
                tok_cursor += rc;
            }
        }
        _ => return fail_core(c, SF_ERR_INVALID_ARG, "unknown SfStepMode"),
    }

    write_step_telemetry(c, inp.mode, inp.flags, start, opt_tel);
    SF_OK
}

pub(crate) fn write_step_telemetry(
    c: &crate::state::MockCoreState,
    mode: u32,
    flags: u32,
    start: Option<Instant>,
    opt_tel: *mut SfStepTelemetry,
) {
    if !opt_tel.is_null() {
        // SAFETY: `opt_tel` is non-null and header was validated in preflight.
        let tel = unsafe { &mut *opt_tel };
        let elapsed_ns = start.map_or(0, |t| t.elapsed().as_nanos() as u64);
        tel.graphs_replayed = u32::from(mode != SF_STEP_PREFILL);
        tel.total_launches = 1;
        tel.kv_pages_used = c.kv_pages_used();
        tel.core_host_ns = elapsed_ns;
        tel.gpu_step_ns = 0;
        tel.phases_written = 0;
        if (flags & SF_STEP_FLAG_CAPTURE_PHASE) != 0 && !tel.phases.is_null() && tel.phases_cap > 0
        {
            const PHASE_NAMES: [&str; 3] = ["mock_embed", "mock_layers", "mock_lm_head"];
            let count = (tel.phases_cap as usize).min(PHASE_NAMES.len());
            // SAFETY: Caller sized `tel.phases` to `tel.phases_cap`.
            let dst = unsafe { core::slice::from_raw_parts_mut(tel.phases, count) };
            for (idx, sample) in dst.iter_mut().enumerate() {
                *sample = SfPhaseSample {
                    phase_id: idx as u32,
                    launches: u32::from(idx == 1),
                    duration_ns: elapsed_ns / (count as u64).max(1),
                    name: [0; 24],
                };
                write_fixed_c_str(&mut sample.name, PHASE_NAMES[idx]);
            }
            tel.phases_written = count as u32;
        }
    }
}
