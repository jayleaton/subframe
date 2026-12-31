//! Pre-allocated scratch buffers and hot-path `step` / `draft_propose` handlers for followers.

use crate::api::EngineError;
use crate::dist_proto::{
    Decoder, FLAG_HAS_CONFIDENCES, FLAG_HAS_SLOT_SAMPLING, FLAG_REQUIRE_ACK, FLAG_RETURN_OUTPUT,
    OP_ACK, OP_ASYNC_ERROR, OP_DRAFT_OUTPUT, OP_STEP_OUTPUT, begin_frame, encode_status_frame,
    finish_frame, put_bytes_u32_len, put_f32_slice, put_i32, put_u8, put_u32, put_u32_slice,
    write_frame,
};
use rk_abi::{
    AbiError, CoreHandle, DrafterHandle, SF_ERR_INTERNAL, SF_OK, SF_STEP_DECODE,
    SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_FLAG_RETURN_TOPK,
    SF_STEP_FLAG_USE_MTP, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, SfSlotSamplingParamsV1,
    StepInputView, StepOutputView, VisionSpanHandle,
};
use std::collections::HashMap;
use std::net::TcpStream;

pub(crate) struct FollowerScratch {
    pub(crate) rx_buf: Vec<u8>,
    pub(crate) tx_buf: Vec<u8>,
    pub(crate) slot_ids: Vec<u32>,
    pub(crate) pos_offsets: Vec<u32>,
    pub(crate) row_counts: Vec<u32>,
    pub(crate) token_ids: Vec<u32>,
    pub(crate) vision_counts: Vec<u32>,
    pub(crate) vision_ids: Vec<u64>,
    pub(crate) accepted_counts: Vec<u32>,
    pub(crate) draft_anchors: Vec<u32>,
    pub(crate) draft_target_widths: Vec<u32>,
    pub(crate) out_tokens: Vec<u32>,
    pub(crate) out_accepted_counts: Vec<u32>,
    pub(crate) out_top_ids: Vec<u32>,
    pub(crate) out_top_logits: Vec<f32>,
    pub(crate) out_row_lse: Vec<f32>,
    pub(crate) draft_out_tokens: Vec<u32>,
    pub(crate) draft_out_widths: Vec<u32>,
    pub(crate) draft_out_confidences: Vec<f32>,
    pub(crate) slot_sampling: Vec<SfSlotSamplingParamsV1>,
}

impl FollowerScratch {
    pub(crate) fn new(max_slots: usize, max_draft_width: usize) -> Self {
        let slots = max_slots.max(16);
        let w = max_draft_width.max(1);
        let out_cap = slots * (w + 1);
        let topk_cap = slots * 64;
        Self {
            rx_buf: Vec::with_capacity(256 * 1024),
            tx_buf: Vec::with_capacity(256 * 1024),
            slot_ids: Vec::with_capacity(slots),
            pos_offsets: Vec::with_capacity(slots),
            row_counts: Vec::with_capacity(slots),
            token_ids: Vec::with_capacity(out_cap.max(8192)),
            vision_counts: Vec::with_capacity(slots),
            vision_ids: Vec::with_capacity(64),
            accepted_counts: Vec::with_capacity(slots),
            draft_anchors: Vec::with_capacity(slots),
            draft_target_widths: Vec::with_capacity(slots),
            out_tokens: vec![0u32; out_cap.max(256)],
            out_accepted_counts: vec![0u32; slots],
            out_top_ids: vec![0u32; topk_cap],
            out_top_logits: vec![0.0f32; topk_cap],
            out_row_lse: vec![0.0f32; slots],
            draft_out_tokens: vec![0u32; slots * w],
            draft_out_widths: vec![0u32; slots],
            draft_out_confidences: vec![0.0f32; slots * w],
            slot_sampling: Vec::with_capacity(slots),
        }
    }
}

pub(crate) fn handle_step_cmd(
    stream: &mut TcpStream,
    core: &mut CoreHandle,
    vision_spans: &HashMap<u64, VisionSpanHandle>,
    flags: u8,
    scratch: &mut FollowerScratch,
) -> Result<(), EngineError> {
    let mut dec = Decoder::new(&scratch.rx_buf);
    let mode = dec.read_u32().map_err(proto_err)?;
    let step_flags = dec.read_u32().map_err(proto_err)?;
    let top_k = dec.read_u32().map_err(proto_err)?;
    let num_slots = dec.read_u32().map_err(proto_err)? as usize;
    let total_tokens = dec.read_u32().map_err(proto_err)? as usize;
    let out_tokens_cap = dec.read_u32().map_err(proto_err)? as usize;
    let out_topk_rows_cap = dec.read_u32().map_err(proto_err)? as usize;
    let num_vision_spans = dec.read_u32().map_err(proto_err)? as usize;

    scratch.slot_ids.resize(num_slots, 0);
    scratch.pos_offsets.resize(num_slots, 0);
    scratch.row_counts.resize(num_slots, 0);
    scratch.token_ids.resize(total_tokens, 0);
    dec.read_u32_into(&mut scratch.slot_ids)
        .map_err(proto_err)?;
    dec.read_u32_into(&mut scratch.pos_offsets)
        .map_err(proto_err)?;
    dec.read_u32_into(&mut scratch.row_counts)
        .map_err(proto_err)?;
    dec.read_u32_into(&mut scratch.token_ids)
        .map_err(proto_err)?;

    let mut vision_refs: Vec<&VisionSpanHandle> = Vec::new();
    if num_vision_spans > 0 {
        scratch.vision_counts.resize(num_slots, 0);
        scratch.vision_ids.resize(num_vision_spans, 0);
        dec.read_u32_into(&mut scratch.vision_counts)
            .map_err(proto_err)?;
        dec.read_u64_into(&mut scratch.vision_ids)
            .map_err(proto_err)?;
        vision_refs.reserve(num_vision_spans);
        for &id in &scratch.vision_ids {
            let h = vision_spans.get(&id).ok_or_else(|| {
                EngineError::Execution(format!("unknown vision span id {id} on follower"))
            })?;
            vision_refs.push(h);
        }
    }

    let no_logits = (step_flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    let use_mtp = mode == SF_STEP_DECODE && (step_flags & SF_STEP_FLAG_USE_MTP) != 0;
    let return_topk = (step_flags & SF_STEP_FLAG_RETURN_TOPK) != 0 && !no_logits;

    if out_tokens_cap > scratch.out_tokens.len() {
        scratch.out_tokens.resize(out_tokens_cap, 0);
    }
    if use_mtp && num_slots > scratch.out_accepted_counts.len() {
        scratch.out_accepted_counts.resize(num_slots, 0);
    }
    let topk_elems = out_topk_rows_cap.saturating_mul(top_k as usize);
    if return_topk {
        if topk_elems > scratch.out_top_ids.len() {
            scratch.out_top_ids.resize(topk_elems, 0);
        }
        if topk_elems > scratch.out_top_logits.len() {
            scratch.out_top_logits.resize(topk_elems, 0.0);
        }
        if out_topk_rows_cap > scratch.out_row_lse.len() {
            scratch.out_row_lse.resize(out_topk_rows_cap, 0.0);
        }
    }

    let has_slot_sampling = (flags & FLAG_HAS_SLOT_SAMPLING) != 0;
    if has_slot_sampling {
        scratch.slot_sampling.clear();
        for _ in 0..num_slots {
            scratch.slot_sampling.push(SfSlotSamplingParamsV1 {
                temperature: dec.read_f32().map_err(proto_err)?,
                top_p: dec.read_f32().map_err(proto_err)?,
                min_p: dec.read_f32().map_err(proto_err)?,
                top_k: dec.read_u32().map_err(proto_err)?,
                seed: dec.read_u64().map_err(proto_err)?,
            });
        }
    }

    let step_in = StepInputView {
        mode,
        flags: step_flags,
        top_k,
        slot_ids: &scratch.slot_ids,
        pos_offsets: &scratch.pos_offsets,
        row_counts: &scratch.row_counts,
        token_ids: &scratch.token_ids,
        vision_span_counts: (num_vision_spans > 0).then_some(&scratch.vision_counts),
        vision_spans: (num_vision_spans > 0).then_some(&vision_refs),
    };
    let mut step_out = StepOutputView {
        out_tokens: (!no_logits && out_tokens_cap > 0)
            .then_some(&mut scratch.out_tokens[..out_tokens_cap]),
        out_accepted_counts: use_mtp.then_some(&mut scratch.out_accepted_counts[..num_slots]),
        out_top_ids: return_topk.then_some(&mut scratch.out_top_ids[..topk_elems]),
        out_top_logits: return_topk.then_some(&mut scratch.out_top_logits[..topk_elems]),
        out_row_lse: return_topk.then_some(&mut scratch.out_row_lse[..out_topk_rows_cap]),
        out_topk_rows_cap: if return_topk {
            out_topk_rows_cap as u32
        } else {
            0
        },
    };
    let step_res = if has_slot_sampling {
        core.step_sampled(&step_in, &scratch.slot_sampling, &mut step_out, None)
    } else {
        core.step(&step_in, &mut step_out, None)
    };

    if (flags & FLAG_RETURN_OUTPUT) != 0 {
        begin_frame(&mut scratch.tx_buf, OP_STEP_OUTPUT, 0);
        match step_res {
            Ok(()) => {
                let num_out_tokens = if no_logits {
                    0
                } else if use_mtp {
                    scratch.out_accepted_counts[..num_slots]
                        .iter()
                        .map(|&c| c as usize)
                        .sum()
                } else if mode == SF_STEP_VERIFY_REPLAY {
                    total_tokens
                } else {
                    num_slots
                };
                let num_accepted = if use_mtp { num_slots } else { 0 };
                let num_topk_rows = if return_topk {
                    if (mode == SF_STEP_PREFILL && (step_flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0)
                        || mode == SF_STEP_VERIFY_REPLAY
                    {
                        total_tokens
                    } else {
                        num_slots
                    }
                } else {
                    0
                };
                let topk_total = num_topk_rows * (top_k as usize);

                put_i32(&mut scratch.tx_buf, SF_OK);
                put_u32(&mut scratch.tx_buf, num_out_tokens as u32);
                put_u32(&mut scratch.tx_buf, num_accepted as u32);
                put_u32(&mut scratch.tx_buf, num_topk_rows as u32);
                put_u32(&mut scratch.tx_buf, if return_topk { top_k } else { 0 });
                put_u32_slice(&mut scratch.tx_buf, &scratch.out_tokens[..num_out_tokens]);
                if num_accepted > 0 {
                    put_u32_slice(
                        &mut scratch.tx_buf,
                        &scratch.out_accepted_counts[..num_accepted],
                    );
                }
                if num_topk_rows > 0 {
                    put_u32_slice(&mut scratch.tx_buf, &scratch.out_top_ids[..topk_total]);
                    put_f32_slice(&mut scratch.tx_buf, &scratch.out_top_logits[..topk_total]);
                    put_f32_slice(&mut scratch.tx_buf, &scratch.out_row_lse[..num_topk_rows]);
                }
            }
            Err(err) => {
                put_i32(&mut scratch.tx_buf, abi_err_raw(&err));
                put_bytes_u32_len(&mut scratch.tx_buf, err.to_string().as_bytes());
            }
        }
        finish_frame(&mut scratch.tx_buf);
        write_frame(stream, &scratch.tx_buf)
            .map_err(|e| EngineError::Execution(format!("follower StepOutput write: {e}")))?;
        return Ok(());
    }

    send_unit_result(stream, &mut scratch.tx_buf, flags, step_res)
}

pub(crate) fn handle_draft_propose_cmd(
    stream: &mut TcpStream,
    drafter: Option<&mut DrafterHandle>,
    flags: u8,
    scratch: &mut FollowerScratch,
) -> Result<(), EngineError> {
    let mut dec = Decoder::new(&scratch.rx_buf);
    let n = dec.read_u32().map_err(proto_err)? as usize;
    let draft_flags = dec.read_u32().map_err(proto_err)?;
    let out_cap = dec.read_u32().map_err(proto_err)? as usize;
    scratch.slot_ids.resize(n, 0);
    scratch.pos_offsets.resize(n, 0);
    scratch.draft_anchors.resize(n, 0);
    scratch.draft_target_widths.resize(n, 0);
    dec.read_u32_into(&mut scratch.slot_ids)
        .map_err(proto_err)?;
    dec.read_u32_into(&mut scratch.pos_offsets)
        .map_err(proto_err)?;
    dec.read_u32_into(&mut scratch.draft_anchors)
        .map_err(proto_err)?;
    dec.read_u32_into(&mut scratch.draft_target_widths)
        .map_err(proto_err)?;

    let has_slot_sampling = (flags & FLAG_HAS_SLOT_SAMPLING) != 0;
    if has_slot_sampling {
        scratch.slot_sampling.clear();
        for _ in 0..n {
            scratch.slot_sampling.push(SfSlotSamplingParamsV1 {
                temperature: dec.read_f32().map_err(proto_err)?,
                top_p: dec.read_f32().map_err(proto_err)?,
                min_p: dec.read_f32().map_err(proto_err)?,
                top_k: dec.read_u32().map_err(proto_err)?,
                seed: dec.read_u64().map_err(proto_err)?,
            });
        }
    }

    if out_cap > scratch.draft_out_tokens.len() {
        scratch.draft_out_tokens.resize(out_cap, 0);
    }
    if n > scratch.draft_out_widths.len() {
        scratch.draft_out_widths.resize(n, 0);
    }
    let want_conf = (flags & FLAG_HAS_CONFIDENCES) != 0;
    if want_conf && out_cap > scratch.draft_out_confidences.len() {
        scratch.draft_out_confidences.resize(out_cap, 0.0);
    }

    let res = match drafter {
        Some(d) if has_slot_sampling => d.propose_sampled(
            &scratch.slot_ids,
            &scratch.pos_offsets,
            &scratch.draft_anchors,
            &scratch.draft_target_widths,
            &scratch.slot_sampling,
            draft_flags,
            &mut scratch.draft_out_tokens[..out_cap],
            &mut scratch.draft_out_widths[..n],
            want_conf.then_some(&mut scratch.draft_out_confidences[..out_cap]),
        ),
        Some(d) => d.propose(
            &scratch.slot_ids,
            &scratch.pos_offsets,
            &scratch.draft_anchors,
            &scratch.draft_target_widths,
            draft_flags,
            &mut scratch.draft_out_tokens[..out_cap],
            &mut scratch.draft_out_widths[..n],
            want_conf.then_some(&mut scratch.draft_out_confidences[..out_cap]),
        ),
        None => Err(AbiError::Unsupported("follower has no drafter loaded")),
    };

    if (flags & FLAG_RETURN_OUTPUT) != 0 {
        begin_frame(&mut scratch.tx_buf, OP_DRAFT_OUTPUT, 0);
        match res {
            Ok(()) => {
                let total: usize = scratch.draft_out_widths[..n]
                    .iter()
                    .map(|&w| w as usize)
                    .sum();
                put_i32(&mut scratch.tx_buf, SF_OK);
                put_u32(&mut scratch.tx_buf, n as u32);
                put_u32(&mut scratch.tx_buf, total as u32);
                put_u8(&mut scratch.tx_buf, u8::from(want_conf));
                put_u32_slice(&mut scratch.tx_buf, &scratch.draft_out_widths[..n]);
                put_u32_slice(&mut scratch.tx_buf, &scratch.draft_out_tokens[..total]);
                if want_conf {
                    put_f32_slice(&mut scratch.tx_buf, &scratch.draft_out_confidences[..total]);
                }
            }
            Err(err) => {
                put_i32(&mut scratch.tx_buf, abi_err_raw(&err));
                put_bytes_u32_len(&mut scratch.tx_buf, err.to_string().as_bytes());
            }
        }
        finish_frame(&mut scratch.tx_buf);
        write_frame(stream, &scratch.tx_buf)
            .map_err(|e| EngineError::Execution(format!("follower DraftOutput write: {e}")))?;
        return Ok(());
    }

    send_unit_result(stream, &mut scratch.tx_buf, flags, res)
}

pub(crate) fn send_ack(
    stream: &mut TcpStream,
    tx_buf: &mut Vec<u8>,
    status: i32,
    value: u32,
    msg: &str,
) -> Result<(), EngineError> {
    encode_status_frame(tx_buf, OP_ACK, status, value, msg);
    write_frame(stream, tx_buf)
        .map_err(|e| EngineError::Execution(format!("follower Ack write failed: {e}")))
}

pub(crate) fn send_abi_err(
    stream: &mut TcpStream,
    tx_buf: &mut Vec<u8>,
    flags: u8,
    err: &AbiError,
) -> Result<(), EngineError> {
    let op = if (flags & FLAG_REQUIRE_ACK) != 0 {
        OP_ACK
    } else {
        OP_ASYNC_ERROR
    };
    encode_status_frame(tx_buf, op, abi_err_raw(err), 0, &err.to_string());
    write_frame(stream, tx_buf)
        .map_err(|e| EngineError::Execution(format!("follower error write failed: {e}")))
}

pub(crate) fn send_unit_result(
    stream: &mut TcpStream,
    tx_buf: &mut Vec<u8>,
    flags: u8,
    res: Result<(), AbiError>,
) -> Result<(), EngineError> {
    match res {
        Ok(()) => {
            if (flags & FLAG_REQUIRE_ACK) != 0 {
                send_ack(stream, tx_buf, SF_OK, 0, "")
            } else {
                Ok(())
            }
        }
        Err(err) => send_abi_err(stream, tx_buf, flags, &err),
    }
}

pub(crate) fn abi_err_raw(err: &AbiError) -> i32 {
    err.status_code().map_or(SF_ERR_INTERNAL, |c| c.as_raw())
}

pub(crate) fn proto_err(err: std::io::Error) -> EngineError {
    EngineError::Execution(format!("follower control-plane decode error: {err}"))
}
