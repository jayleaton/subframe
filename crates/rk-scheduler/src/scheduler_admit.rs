//! Waiting-queue admission and cooperative cancellation helpers for `Scheduler`.

use crate::api::{EngineError, FinishReason, TokenEvent, VisionPayload};
use crate::core_cluster::{CoreCluster, TrackedVisionSpan};
use crate::policy::{AdmissionContext, WaitingCandidate};
use crate::sampler::DEFAULT_SAMPLING_SEED;
use crate::scheduler::{NotifyingSender, Scheduler, SlotPhase, WaitingRequest};
use rk_abi::{AbiError, StatusCode};
use rk_kv::VisionHashSpan;
use rk_telemetry::TokenHasher;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl Scheduler {
    fn send_empty_finish(sender: &NotifyingSender, reason: FinishReason, prompt_tokens: u32) {
        sender.try_send_best_effort(TokenEvent::Finished {
            reason,
            prompt_tokens,
            cached_tokens: 0,
            generated_tokens: 0,
            token_sha256: TokenHasher::new().digest().0,
            spec_drafted: 0,
            spec_accepted: 0,
            spec_delivered: 0,
            mtp_capacity_tokens: 0,
            mtp_bonus_emitted: 0,
            mtp_bonus_delivered: 0,
        });
    }

    pub(crate) fn drain_cancellations(&mut self) -> Result<(), EngineError> {
        let mut idx = 0;
        while idx < self.waiting.len() {
            let stopped = self.waiting[idx].stop_flag.load(Ordering::Acquire);
            let cancelled = !stopped && self.waiting[idx].cancel_flag.load(Ordering::Acquire);
            if stopped || cancelled {
                let w = self.waiting.remove(idx).expect("index in bounds");
                let reason = if stopped {
                    FinishReason::Stop
                } else {
                    FinishReason::Cancelled
                };
                Self::send_empty_finish(&w.sender, reason, w.req.prompt_tokens.len() as u32);
                if cancelled && let Some(m) = &self.metrics {
                    m.record_disconnect();
                }
            } else {
                idx += 1;
            }
        }

        for slot_idx in 0..self.active.len() {
            let stop_or_cancel = self.active[slot_idx].as_ref().and_then(|s| {
                if s.stop_flag.load(Ordering::Acquire) {
                    Some(FinishReason::Stop)
                } else if s.cancel_flag.load(Ordering::Acquire) {
                    Some(FinishReason::Cancelled)
                } else {
                    None
                }
            });
            if let Some(reason) = stop_or_cancel {
                self.finish_slot(slot_idx, reason)?;
                if reason == FinishReason::Cancelled
                    && let Some(m) = &self.metrics
                {
                    m.record_disconnect();
                }
            }
        }
        Ok(())
    }

    fn send_waiting_err(waiting: &WaitingRequest, msg: String) {
        waiting.sender.try_send_error(msg);
    }

    pub(crate) fn admit_waiting(&mut self) -> Result<(), EngineError> {
        let max_batch = self.active.len();
        let max_ctx = self.config.scheduler.max_context_tokens;

        while self.active_count < max_batch && !self.waiting.is_empty() {
            let now = Instant::now();
            self.scratch.admission_candidates.clear();
            for (index, w) in self.waiting.iter().enumerate() {
                self.scratch.admission_candidates.push(WaitingCandidate {
                    index,
                    request_id: w.request_id,
                    prompt_tokens: w.req.prompt_tokens.len(),
                    max_tokens: w.req.sampling.max_tokens,
                    temperature: w.req.sampling.temperature,
                    has_vision: !w.req.vision_inputs.is_empty(),
                    wait_ms: now.saturating_duration_since(w.submitted_at).as_millis() as u64,
                });
            }
            let ctx = AdmissionContext {
                active_count: self.active_count,
                max_batch_size: max_batch,
                active_context_tokens: self.active_context_tokens,
                max_context_tokens: max_ctx,
            };
            let Some(chosen_idx) = self
                .policy
                .select_next_admission(&ctx, &self.scratch.admission_candidates)
            else {
                break;
            };
            if chosen_idx >= self.waiting.len() {
                break;
            }
            let prompt_len = self.waiting[chosen_idx].req.prompt_tokens.len();
            if self.active_count > 0 && self.active_context_tokens + prompt_len > max_ctx {
                break;
            }

            let Some(free_idx) = self.active.iter().position(Option::is_none) else {
                break;
            };
            let waiting = self.waiting.remove(chosen_idx).expect("checked chosen_idx");
            let stopped = waiting.stop_flag.load(Ordering::Acquire);
            let cancelled = !stopped && waiting.cancel_flag.load(Ordering::Acquire);
            if stopped || cancelled {
                let reason = if stopped {
                    FinishReason::Stop
                } else {
                    FinishReason::Cancelled
                };
                Self::send_empty_finish(&waiting.sender, reason, prompt_len as u32);
                if cancelled && let Some(m) = &self.metrics {
                    m.record_disconnect();
                }
                continue;
            }

            let vision_hashes: Vec<VisionHashSpan> = waiting
                .req
                .vision_inputs
                .iter()
                .map(|v| {
                    VisionHashSpan::from_raw(
                        v.dtype,
                        v.width,
                        v.height,
                        v.channels,
                        v.insert_token_pos,
                        &v.data,
                    )
                })
                .collect();

            let allow_exact = waiting.req.sampling.temperature <= 0.0;
            let prefix_hit = if self.config.enable_prefix_cache {
                match self.prefix_cache.clone_prefix_slot_exec(
                    &mut self.cluster,
                    &waiting.req.prompt_tokens,
                    &vision_hashes,
                    allow_exact,
                    self.metrics.as_deref(),
                ) {
                    Ok(hit) => hit,
                    Err(AbiError::Status {
                        code: StatusCode::NoFreeSlots,
                        ..
                    }) => {
                        self.waiting.push_front(waiting);
                        break;
                    }
                    Err(err) => {
                        Self::send_waiting_err(&waiting, err.to_string());
                        if let Some(m) = &self.metrics {
                            m.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                        }
                        return Err(err.into());
                    }
                }
            } else {
                None
            };

            let (
                core_slot_id,
                matched_tokens,
                exact_first_token,
                had_prefix_hit,
                drafter_state_synced,
            ) = if let Some(hit) = prefix_hit {
                (
                    hit.dst_slot_id,
                    hit.matched_tokens,
                    hit.first_greedy_token,
                    true,
                    hit.drafter_state_synced,
                )
            } else {
                match self
                    .prefix_cache
                    .alloc_slot_with_eviction_exec(&mut self.cluster, self.metrics.as_deref())
                {
                    Ok(slot_id) => (slot_id, 0usize, None, false, true),
                    Err(AbiError::Status {
                        code: StatusCode::NoFreeSlots,
                        ..
                    }) => {
                        self.waiting.push_front(waiting);
                        break;
                    }
                    Err(err) => {
                        Self::send_waiting_err(&waiting, err.to_string());
                        if let Some(m) = &self.metrics {
                            m.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                        }
                        return Err(err.into());
                    }
                }
            };

            let vision_spans = match encode_vision_spans(
                &mut self.cluster,
                &waiting.req.vision_inputs,
                matched_tokens as u32,
            ) {
                Ok(spans) => spans,
                Err(err) => {
                    let free_res = self.cluster.slot_free(core_slot_id);
                    let _ = self.cluster.draft_reset_slot(core_slot_id);
                    Self::send_waiting_err(&waiting, err.to_string());
                    if let Some(m) = &self.metrics {
                        m.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Err(free_err) = free_res {
                        self.mark_slot_free_uncertain(core_slot_id, &free_err);
                        return Err(free_err.into());
                    }
                    continue;
                }
            };

            let drafter_unsynced = self.cluster.has_drafter() && !drafter_state_synced;
            let allow_speculation =
                waiting.req.allow_speculation && !(had_prefix_hit && drafter_unsynced);

            let seed = waiting.req.sampling.seed.unwrap_or(DEFAULT_SAMPLING_SEED);
            let mut slot = waiting.into_active_slot(
                core_slot_id,
                vision_hashes,
                vision_spans,
                matched_tokens,
                allow_speculation,
                !drafter_unsynced,
                seed,
            );

            self.copy_indices[free_idx].reset();
            self.active_context_tokens += slot.prompt_tokens.len();
            self.active_count += 1;

            if let Some(first_tok) = exact_first_token {
                // Exact greedy prefix cache hit: skip prefill completely!
                self.copy_indices[free_idx].push_slice(&slot.prompt_tokens);
                slot.phase = SlotPhase::Decode;
                slot.anchor_token = first_tok;
                self.active[free_idx] = Some(slot);
                let done_reason = self.emit_token(free_idx, first_tok);
                if let Some(reason) = done_reason {
                    self.finish_slot(free_idx, reason)?;
                }
            } else {
                assert!(
                    slot.prefill_cursor < slot.prompt_tokens.len(),
                    "non-exact admission must leave at least 1 token to prefill"
                );
                self.active[free_idx] = Some(slot);
            }
        }
        Ok(())
    }
}

fn encode_vision_spans(
    cluster: &mut CoreCluster,
    payloads: &[VisionPayload],
    skip_before_pos: u32,
) -> Result<Vec<(u32, TrackedVisionSpan)>, AbiError> {
    if payloads.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(payloads.len());
    for v in payloads {
        if v.insert_token_pos < skip_before_pos {
            continue;
        }
        let span = cluster.vision_encode(
            v.dtype,
            v.width,
            v.height,
            v.channels,
            v.insert_token_pos,
            &v.data,
        )?;
        out.push((v.insert_token_pos, span));
    }
    Ok(out)
}
