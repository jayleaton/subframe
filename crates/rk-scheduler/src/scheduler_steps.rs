//! Hot-path zero-allocation decode, speculative verify-replay, native MTP, and seeded sampling steps.

use crate::api::{EngineError, FinishReason, TokenEvent};
use crate::policy::{DecodeRoute, DecodeRouteContext, sanitize_decode_route};
use crate::sampler::sample_from_topk_keyed;
pub(crate) use crate::scheduler::record_step_telemetry_parts;
use crate::scheduler::{Scheduler, SlotPhase};
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP,
    SfSlotSamplingParamsV1, StepInputView, StepOutputView, StepTelemetryView,
};
use std::sync::atomic::Ordering;
use std::time::Instant;

impl Scheduler {
    /// Execute one decode/verify step across all active `SlotPhase::Decode` requests.
    ///
    /// Performs zero heap allocations in steady state (when no slot completes).
    pub(crate) fn run_decode_step(&mut self) -> Result<(), EngineError> {
        self.scratch.clear_decode_buckets();
        let max_seq = self.model_desc.max_seq_len;
        let has_ext_drafter = self.cluster.has_drafter();

        for idx in 0..self.active.len() {
            let Some(slot) = self.active[idx].as_ref() else {
                continue;
            };
            if slot.phase != SlotPhase::Decode || slot.sender.is_backpressured() {
                continue;
            }
            if slot.pos >= max_seq {
                self.finish_slot(idx, FinishReason::Length)?;
                continue;
            }

            let remaining = slot
                .max_tokens
                .saturating_sub(slot.generated_tokens)
                .min(max_seq.saturating_sub(slot.pos));
            if remaining == 0 {
                self.finish_slot(idx, FinishReason::Length)?;
                continue;
            }

            let route_ctx = DecodeRouteContext {
                request_id: slot.request_id,
                active_batch_size: self.active_count,
                remaining_tokens: remaining,
                generated_tokens: slot.generated_tokens,
                temperature: slot.temperature,
                allow_speculation: slot.allow_speculation,
                enable_speculation: self.config.enable_speculation,
                spec_mode: self.config.spec_mode,
                has_ext_drafter,
                enable_copy_draft: self.config.enable_copy_draft,
                verify_max_draft_width: self.spec_limits.verify_max_draft_width,
                mtp_max_draft_width: self.spec_limits.mtp_max_draft_width,
                core_supports_sampled_step: self.core_supports_sampled_step,
                spec_accept_ema: slot.spec_accept_ema,
            };
            let mut route =
                sanitize_decode_route(self.policy.select_decode_route(&route_ctx), &route_ctx);
            if slot.temperature > 0.0
                && route == DecodeRoute::VerifyReplay
                && !self.core_supports_logits_topk
            {
                route = DecodeRoute::Sampled;
            }
            match route {
                DecodeRoute::Plain => self.scratch.decode_plain_idx.push(idx),
                DecodeRoute::Sampled => self.scratch.decode_sampled_idx.push(idx),
                DecodeRoute::NativeMtp => self.scratch.decode_mtp_idx.push(idx),
                DecodeRoute::VerifyReplay => self.scratch.decode_verify_idx.push(idx),
            }
        }

        if !self.scratch.decode_verify_idx.is_empty() {
            self.run_verify_replay_batch()?;
        }
        if !self.scratch.decode_mtp_idx.is_empty() {
            self.run_mtp_batch()?;
        }
        if !self.scratch.decode_plain_idx.is_empty() {
            self.run_plain_decode_batch()?;
        }
        if !self.scratch.decode_sampled_idx.is_empty() {
            self.run_sampled_decode_batch()?;
        }

        Ok(())
    }

    #[inline]
    fn decode_step_flags(&self, extra: u32) -> u32 {
        self.deterministic_step_flag()
            | extra
            | (u32::from(self.config.capture_phase) * SF_STEP_FLAG_CAPTURE_PHASE)
    }

    fn run_mtp_batch(&mut self) -> Result<(), EngineError> {
        let total = self.scratch.decode_mtp_idx.len();
        let step = self.decode_slot_budget(total);
        for start in (0..total).step_by(step) {
            self.run_mtp_range(start, (start + step).min(total))?;
        }
        Ok(())
    }

    fn run_mtp_range(&mut self, batch_start: usize, batch_end: usize) -> Result<(), EngineError> {
        let mtp_max_w = self.spec_limits.mtp_max_draft_width;
        assert!(
            mtp_max_w > 0,
            "run_mtp_batch requires positive mtp_max_draft_width"
        );
        let n = batch_end - batch_start;
        self.scratch.clear_step_inputs();

        let mut any_sampled = false;
        for i in 0..n {
            let idx = self.scratch.decode_mtp_idx[batch_start + i];
            let slot = self.active[idx].as_ref().expect("active slot");
            self.scratch.slot_ids.push(slot.core_slot_id);
            self.scratch.pos_offsets.push(slot.pos);
            self.scratch.row_counts.push(1);
            self.scratch.token_ids.push(slot.anchor_token);
            any_sampled |= slot.temperature > 0.0;
        }
        if any_sampled {
            for i in 0..n {
                let idx = self.scratch.decode_mtp_idx[batch_start + i];
                let slot = self.active[idx].as_mut().expect("active slot");
                let params = if slot.temperature > 0.0 {
                    SfSlotSamplingParamsV1 {
                        temperature: slot.temperature,
                        top_p: slot.top_p,
                        min_p: slot.min_p,
                        top_k: slot.top_k.unwrap_or(0),
                        seed: slot.rng.next_u64(),
                    }
                } else {
                    SfSlotSamplingParamsV1::default()
                };
                self.scratch.slot_sampling.push(params);
            }
        }

        let flags = self.decode_step_flags(SF_STEP_FLAG_USE_MTP);
        let mut tel = StepTelemetryView::new(
            self.config
                .capture_phase
                .then_some(self.scratch.phases.as_mut_slice()),
        );
        let step_in = StepInputView {
            mode: SF_STEP_DECODE,
            flags,
            top_k: 0,
            slot_ids: &self.scratch.slot_ids,
            pos_offsets: &self.scratch.pos_offsets,
            row_counts: &self.scratch.row_counts,
            token_ids: &self.scratch.token_ids,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: Some(&mut self.scratch.out_tokens),
            out_accepted_counts: Some(&mut self.scratch.out_accepted_counts[..n]),
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        let t0 = Instant::now();
        if any_sampled {
            self.cluster.step_sampled(
                &step_in,
                &self.scratch.slot_sampling,
                None,
                &mut step_out,
                Some(&mut tel),
            )?;
        } else {
            self.cluster
                .step(&step_in, None, &mut step_out, Some(&mut tel))?;
        }
        let caller_ns = t0.elapsed().as_nanos() as u64;
        record_step_telemetry_parts(
            &mut self.phase_ring,
            self.metrics.as_deref(),
            self.config.capture_phase,
            SF_STEP_DECODE,
            n as u32,
            n as u32,
            caller_ns,
            &tel,
        );

        let max_seq = self.model_desc.max_seq_len;
        let mut cursor = 0usize;
        for i in 0..n {
            let idx = self.scratch.decode_mtp_idx[batch_start + i];
            let raw_emitted = self.scratch.out_accepted_counts[i] as usize;
            if raw_emitted == 0 {
                continue;
            }
            let max_emit = self.active[idx].as_ref().map_or(0, |slot| {
                slot.max_tokens
                    .saturating_sub(slot.generated_tokens)
                    .min(max_seq.saturating_sub(slot.pos)) as usize
            });
            let to_emit = raw_emitted
                .min(max_emit)
                .min(self.scratch.out_tokens.len().saturating_sub(cursor));

            let prev_anchor = self.scratch.token_ids[i];
            if to_emit > 0 {
                self.copy_indices[idx].push_token(prev_anchor);
            }
            if let Some(slot) = self.active[idx].as_mut() {
                slot.first_decode_step = false;
            }

            let mut done_reason = None;
            let mut actual_emitted = 0usize;
            for j in 0..to_emit {
                let tok = self.scratch.out_tokens[cursor + j];
                if j > 0 {
                    self.copy_indices[idx].push_token(self.scratch.out_tokens[cursor + j - 1]);
                }
                if let Some(slot) = self.active[idx].as_mut() {
                    slot.pos += 1;
                    slot.anchor_token = tok;
                }
                actual_emitted += 1;
                let is_step_end = j + 1 == to_emit;
                done_reason = self.emit_token_inner(idx, tok, is_step_end, false);
                if done_reason.is_some() {
                    break;
                }
            }

            let bonus_emitted = raw_emitted.saturating_sub(1) as u64;
            let bonus_delivered = actual_emitted.saturating_sub(1) as u64;
            let capacity = u64::from(mtp_max_w).max(bonus_emitted);
            if let Some(m) = &self.metrics {
                m.record_native_mtp(capacity, bonus_emitted, bonus_delivered);
            }
            if let Some(slot) = self.active[idx].as_mut() {
                slot.mtp_capacity_tokens += capacity;
                slot.mtp_bonus_emitted += bonus_emitted;
                slot.mtp_bonus_delivered += bonus_delivered;
            }

            if let Some(reason) = done_reason {
                self.finish_slot(idx, reason)?;
            } else if actual_emitted > 0
                && let Some(slot) = self.active[idx].as_ref()
            {
                slot.sender.notify();
            }
            cursor += raw_emitted;
        }
        Ok(())
    }

    fn run_plain_decode_batch(&mut self) -> Result<(), EngineError> {
        let total = self.scratch.decode_plain_idx.len();
        let step = self.decode_slot_budget(total);
        for start in (0..total).step_by(step) {
            self.run_plain_decode_range(start, (start + step).min(total))?;
        }
        Ok(())
    }

    fn run_plain_decode_range(
        &mut self,
        batch_start: usize,
        batch_end: usize,
    ) -> Result<(), EngineError> {
        let n = batch_end - batch_start;
        self.scratch.clear_step_inputs();

        for i in 0..n {
            let idx = self.scratch.decode_plain_idx[batch_start + i];
            let slot = self.active[idx].as_ref().expect("active slot");
            self.scratch.slot_ids.push(slot.core_slot_id);
            self.scratch.pos_offsets.push(slot.pos);
            self.scratch.row_counts.push(1);
            self.scratch.token_ids.push(slot.anchor_token);
        }

        let flags = self.decode_step_flags(0);
        let mut tel = StepTelemetryView::new(
            self.config
                .capture_phase
                .then_some(self.scratch.phases.as_mut_slice()),
        );
        let t0 = Instant::now();
        self.cluster.step(
            &StepInputView {
                mode: SF_STEP_DECODE,
                flags,
                top_k: 0,
                slot_ids: &self.scratch.slot_ids,
                pos_offsets: &self.scratch.pos_offsets,
                row_counts: &self.scratch.row_counts,
                token_ids: &self.scratch.token_ids,
                vision_span_counts: None,
                vision_spans: None,
            },
            None,
            &mut StepOutputView {
                out_tokens: Some(&mut self.scratch.out_tokens[..n]),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            Some(&mut tel),
        )?;
        let caller_ns = t0.elapsed().as_nanos() as u64;
        record_step_telemetry_parts(
            &mut self.phase_ring,
            self.metrics.as_deref(),
            self.config.capture_phase,
            SF_STEP_DECODE,
            n as u32,
            n as u32,
            caller_ns,
            &tel,
        );

        for i in 0..n {
            let idx = self.scratch.decode_plain_idx[batch_start + i];
            let tok = self.scratch.out_tokens[i];
            let prev_anchor = self.scratch.token_ids[i];
            self.copy_indices[idx].push_token(prev_anchor);
            if let Some(slot) = self.active[idx].as_mut() {
                slot.first_decode_step = false;
                slot.pos += 1;
                slot.anchor_token = tok;
            }
            if let Some(reason) = self.emit_token(idx, tok) {
                self.finish_slot(idx, reason)?;
            }
        }
        Ok(())
    }

    fn run_sampled_decode_batch(&mut self) -> Result<(), EngineError> {
        let total = self.scratch.decode_sampled_idx.len();
        let step = self.decode_slot_budget(total);
        for start in (0..total).step_by(step) {
            self.run_sampled_decode_range(start, (start + step).min(total))?;
        }
        Ok(())
    }

    fn run_sampled_decode_range(
        &mut self,
        batch_start: usize,
        batch_end: usize,
    ) -> Result<(), EngineError> {
        let n = batch_end - batch_start;
        self.scratch.clear_step_inputs();

        for i in 0..n {
            let idx = self.scratch.decode_sampled_idx[batch_start + i];
            let slot = self.active[idx].as_ref().expect("active slot");
            self.scratch.slot_ids.push(slot.core_slot_id);
            self.scratch.pos_offsets.push(slot.pos);
            self.scratch.row_counts.push(1);
            self.scratch.token_ids.push(slot.anchor_token);
        }

        let mut max_req_k = 0u32;
        let mut any_unbounded = false;
        for i in 0..n {
            let idx = self.scratch.decode_sampled_idx[batch_start + i];
            if let Some(s) = self.active[idx].as_ref() {
                match s.top_k {
                    Some(tk) => max_req_k = max_req_k.max(tk.clamp(1, self.sampling_policy.top_k)),
                    None => any_unbounded = true,
                }
            }
        }
        let top_k = if any_unbounded || max_req_k == 0 {
            self.sampling_policy.top_k
        } else {
            max_req_k
        };
        let flags = self.decode_step_flags(SF_STEP_FLAG_RETURN_TOPK);
        let mut tel = StepTelemetryView::new(
            self.config
                .capture_phase
                .then_some(self.scratch.phases.as_mut_slice()),
        );
        let t0 = Instant::now();
        self.cluster.step(
            &StepInputView {
                mode: SF_STEP_DECODE,
                flags,
                top_k,
                slot_ids: &self.scratch.slot_ids,
                pos_offsets: &self.scratch.pos_offsets,
                row_counts: &self.scratch.row_counts,
                token_ids: &self.scratch.token_ids,
                vision_span_counts: None,
                vision_spans: None,
            },
            None,
            &mut StepOutputView {
                out_tokens: Some(&mut self.scratch.out_tokens[..n]),
                out_accepted_counts: None,
                out_top_ids: Some(self.scratch.out_top_ids.as_mut_slice()),
                out_top_logits: Some(self.scratch.out_top_logits.as_mut_slice()),
                out_row_lse: Some(self.scratch.out_row_lse.as_mut_slice()),
                out_topk_rows_cap: n as u32,
            },
            Some(&mut tel),
        )?;
        let caller_ns = t0.elapsed().as_nanos() as u64;
        record_step_telemetry_parts(
            &mut self.phase_ring,
            self.metrics.as_deref(),
            self.config.capture_phase,
            SF_STEP_DECODE,
            n as u32,
            n as u32,
            caller_ns,
            &tel,
        );

        let k_usize = top_k as usize;
        for i in 0..n {
            let idx = self.scratch.decode_sampled_idx[batch_start + i];
            let prev_anchor = self.scratch.token_ids[i];
            self.copy_indices[idx].push_token(prev_anchor);
            let base = i * k_usize;
            let sampled_tok = {
                let slot = self.active[idx].as_mut().expect("active slot");
                let eff_k = slot
                    .top_k
                    .map_or(k_usize, |tk| (tk as usize).clamp(1, k_usize));
                let tok = sample_from_topk_keyed(
                    &self.scratch.out_top_ids[base..base + eff_k],
                    &self.scratch.out_top_logits[base..base + eff_k],
                    self.scratch.out_row_lse[i],
                    slot.temperature,
                    slot.top_p,
                    slot.min_p,
                    slot.seed,
                    u64::from(slot.pos),
                    &mut self.scratch.probs_scratch,
                );
                slot.first_decode_step = false;
                slot.pos += 1;
                slot.anchor_token = tok;
                tok
            };
            if let Some(reason) = self.emit_token(idx, sampled_tok) {
                self.finish_slot(idx, reason)?;
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn is_stop_token(&self, slot_idx: usize, token_id: u32) -> bool {
        let Some(slot) = self.active[slot_idx].as_ref() else {
            return false;
        };
        if !slot.ignore_eos && self.config.eos_token_ids.contains(&token_id) {
            return true;
        }
        slot.stop_token_ids.contains(&token_id)
    }

    #[inline]
    pub(crate) fn emit_token(&mut self, slot_idx: usize, token_id: u32) -> Option<FinishReason> {
        self.emit_token_inner(slot_idx, token_id, true, true)
    }

    #[inline]
    pub(crate) fn emit_token_inner(
        &mut self,
        slot_idx: usize,
        token_id: u32,
        step_end: bool,
        notify_now: bool,
    ) -> Option<FinishReason> {
        let is_stop = self.is_stop_token(slot_idx, token_id);
        let max_seq = self.model_desc.max_seq_len;
        let slot = self.active[slot_idx].as_mut()?;

        slot.hasher.push_token(token_id);
        slot.generated_tokens += 1;
        let emit_pos = slot.pos;

        if !slot.recorded_ttft {
            slot.recorded_ttft = true;
            if let Some(m) = &self.metrics {
                let ttft_ms = slot.submitted_at.elapsed().as_millis() as u64;
                m.ttft_ms.observe(ttft_ms);
            }
        }
        if let Some(m) = &self.metrics {
            m.tokens_generated_total.fetch_add(1, Ordering::Relaxed);
        }

        let finish = if is_stop {
            Some(FinishReason::Stop)
        } else if slot.generated_tokens >= slot.max_tokens || slot.pos >= max_seq {
            Some(FinishReason::Length)
        } else {
            None
        };
        let ev = TokenEvent::Token {
            token_id,
            pos: emit_pos,
        };
        if !slot
            .sender
            .try_enqueue_step(ev, step_end || finish.is_some(), notify_now)
        {
            return Some(FinishReason::Cancelled);
        }
        finish
    }

    pub(crate) fn finish_slot(
        &mut self,
        slot_idx: usize,
        reason: FinishReason,
    ) -> Result<(), EngineError> {
        let Some(mut slot) = self.active[slot_idx].take() else {
            return Ok(());
        };
        // Retire scheduler accounting BEFORE fallible teardown so `active_count` never stays > 0
        // with an empty slot entry if `slot_free` fails.
        self.active_count = self.active_count.saturating_sub(1);
        self.active_context_tokens = self
            .active_context_tokens
            .saturating_sub(slot.prompt_tokens.len());

        self.cluster.release_vision_spans(&mut slot.vision_spans);
        if slot.in_verify {
            let _ = self.cluster.slot_rollback(slot.core_slot_id);
        }
        if let Err(err) = self.cluster.slot_free(slot.core_slot_id) {
            let _ = self.cluster.draft_reset_slot(slot.core_slot_id);
            let err_msg = self.mark_slot_free_uncertain(slot.core_slot_id, &err);
            if let Some(m) = &self.metrics {
                m.requests_failed_total.fetch_add(1, Ordering::Relaxed);
            }
            self.sync_load_gauges();
            slot.sender.try_send_error(err_msg);
            return Err(err.into());
        }
        let _ = self.cluster.draft_reset_slot(slot.core_slot_id);

        let digest = slot.hasher.digest();
        let ev = TokenEvent::Finished {
            reason,
            prompt_tokens: slot.prompt_tokens.len() as u32,
            cached_tokens: slot.cached_tokens,
            generated_tokens: slot.generated_tokens,
            token_sha256: digest.0,
            spec_drafted: slot.spec_drafted,
            spec_accepted: slot.spec_accepted,
            spec_delivered: slot.spec_delivered,
            mtp_capacity_tokens: slot.mtp_capacity_tokens,
            mtp_bonus_emitted: slot.mtp_bonus_emitted,
            mtp_bonus_delivered: slot.mtp_bonus_delivered,
        };
        if reason == FinishReason::Cancelled {
            slot.sender.try_send_best_effort(ev);
        } else if slot.sender.try_enqueue(ev) && slot.sender.is_backpressured() {
            self.draining.push(crate::scheduler::DrainingStream {
                sender: slot.sender,
                cancel_flag: slot.cancel_flag,
            });
        }

        if let Some(m) = &self.metrics {
            m.requests_completed_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
}
