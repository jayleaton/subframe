//! Chunked prefill execution, vision span encoding, and teacher-force diagnostics.

use crate::api::{
    EngineError, FinishReason, MAX_TEACHER_FORCE_ENTRIES, TeacherForceMode, TeacherForceRequest,
    TeacherForceResponse, VisionPayload,
};
use crate::core_cluster::{CoreCluster, TrackedVisionSpan};
use crate::sampler::sample_from_topk;
use crate::scheduler::{Scheduler, SlotPhase};
use crate::scheduler_steps::record_step_telemetry_parts;
use rk_abi::{
    AbiError, SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_CAPTURE_PHASE,
    SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, StepInputView,
    StepOutputView, StepTelemetryView, VisionSpanHandle,
};
use std::time::Instant;

impl Scheduler {
    /// Execute `/v1/internal/teacher_force` on a temporary slot (freeing it before returning).
    pub fn teacher_force(
        &mut self,
        req: TeacherForceRequest,
    ) -> Result<TeacherForceResponse, EngineError> {
        if !self.core_supports_logits_topk {
            return Err(EngineError::InvalidRequest(
                "teacher_force requires SF_CORE_CAP_LOGITS_TOPK".to_string(),
            ));
        }
        if req.token_ids.is_empty() {
            return Err(EngineError::InvalidRequest(
                "teacher_force token_ids must not be empty".to_string(),
            ));
        }
        let max_seq = self.model_desc.max_seq_len as usize;
        if req.token_ids.len() > max_seq {
            return Err(EngineError::InvalidRequest(format!(
                "teacher_force length {} exceeds max_seq_len {}",
                req.token_ids.len(),
                max_seq
            )));
        }
        if req.top_k == 0 || req.top_k > self.model_desc.vocab_size {
            return Err(EngineError::InvalidRequest(format!(
                "teacher_force top_k {} outside 1..={}",
                req.top_k, self.model_desc.vocab_size
            )));
        }
        let entries = req.token_ids.len().saturating_mul(req.top_k as usize);
        if entries > MAX_TEACHER_FORCE_ENTRIES {
            return Err(EngineError::InvalidRequest(format!(
                "teacher_force rows * top_k ({entries}) exceeds limit {MAX_TEACHER_FORCE_ENTRIES}"
            )));
        }
        let top_k = req.top_k;
        let slot_id = self
            .prefix_cache
            .alloc_slot_with_eviction_exec(&mut self.cluster, self.metrics.as_deref())?;

        let result = self.run_teacher_force_on_slot(slot_id, &req.token_ids, req.mode, top_k);
        let free_res = self.cluster.slot_free(slot_id);
        let _ = self.cluster.draft_reset_slot(slot_id);
        if let Err(free_err) = free_res {
            self.mark_slot_free_uncertain(slot_id, &free_err);
            if result.is_ok() {
                return Err(free_err.into());
            }
        }
        result
    }

    fn run_teacher_force_on_slot(
        &mut self,
        slot_id: u32,
        token_ids: &[u32],
        mode: TeacherForceMode,
        top_k: u32,
    ) -> Result<TeacherForceResponse, EngineError> {
        let rows = token_ids.len();
        let k = top_k as usize;
        let mut out_top_ids = vec![0u32; rows * k];
        let mut out_top_logits = vec![0.0f32; rows * k];
        let mut out_row_lse = vec![0.0f32; rows];
        let mut out_tok = [0u32; 1];

        let det_flag = self.deterministic_step_flag();
        match mode {
            TeacherForceMode::Prefill => {
                self.cluster.step(
                    &StepInputView {
                        mode: SF_STEP_PREFILL,
                        flags: det_flag | SF_STEP_FLAG_RETURN_TOPK | SF_STEP_FLAG_ALL_ROW_LOGITS,
                        top_k,
                        slot_ids: &[slot_id],
                        pos_offsets: &[0],
                        row_counts: &[rows as u32],
                        token_ids,
                        vision_span_counts: None,
                        vision_spans: None,
                    },
                    None,
                    &mut StepOutputView {
                        out_tokens: Some(&mut out_tok),
                        out_accepted_counts: None,
                        out_top_ids: Some(&mut out_top_ids),
                        out_top_logits: Some(&mut out_top_logits),
                        out_row_lse: Some(&mut out_row_lse),
                        out_topk_rows_cap: rows as u32,
                    },
                    None,
                )?;
            }
            TeacherForceMode::Decode => {
                for (pos, &tok) in token_ids.iter().enumerate() {
                    let id_slice = &mut out_top_ids[pos * k..(pos + 1) * k];
                    let logit_slice = &mut out_top_logits[pos * k..(pos + 1) * k];
                    let lse_slice = &mut out_row_lse[pos..=pos];
                    let step_mode = if pos == 0 {
                        SF_STEP_PREFILL
                    } else {
                        SF_STEP_DECODE
                    };
                    self.cluster.step(
                        &StepInputView {
                            mode: step_mode,
                            flags: det_flag | SF_STEP_FLAG_RETURN_TOPK,
                            top_k,
                            slot_ids: &[slot_id],
                            pos_offsets: &[pos as u32],
                            row_counts: &[1],
                            token_ids: &[tok],
                            vision_span_counts: None,
                            vision_spans: None,
                        },
                        None,
                        &mut StepOutputView {
                            out_tokens: Some(&mut out_tok),
                            out_accepted_counts: None,
                            out_top_ids: Some(id_slice),
                            out_top_logits: Some(logit_slice),
                            out_row_lse: Some(lse_slice),
                            out_topk_rows_cap: 1,
                        },
                        None,
                    )?;
                }
            }
        }

        Ok(TeacherForceResponse {
            rows,
            top_k,
            top_ids: out_top_ids,
            top_logits: out_top_logits,
            row_lse: out_row_lse,
        })
    }

    pub(crate) fn run_prefill_step(&mut self) -> Result<(), EngineError> {
        let has_active_decode = self.active.iter().any(|s| {
            s.as_ref()
                .is_some_and(|a| a.phase == SlotPhase::Decode && !a.sender.is_backpressured())
        });
        let chunk_budget = self
            .policy
            .prefill_chunk_budget(
                has_active_decode,
                self.config.prefill_chunk_cold,
                self.config.prefill_chunk_mixed,
            )
            .max(1);

        self.scratch.clear_prefill_buckets();
        for (idx, slot_opt) in self.active.iter().enumerate() {
            let Some(slot) = slot_opt else { continue };
            if slot.phase != SlotPhase::Prefill || slot.sender.is_backpressured() {
                continue;
            }
            let remaining = slot.prompt_tokens.len().saturating_sub(slot.prefill_cursor);
            assert!(
                remaining > 0,
                "prefill slot {} has zero remaining prompt tokens",
                slot.core_slot_id
            );
            if remaining > chunk_budget {
                self.scratch.prefill_nonfinal_idx.push(idx);
            } else if slot.temperature > 0.0 {
                self.scratch.prefill_final_sampled_idx.push(idx);
            } else {
                self.scratch.prefill_final_greedy_idx.push(idx);
            }
        }

        // When an external drafter requires immediate prefill tap absorption, prefill one slot
        // at a time and absorb its hidden-state taps before the next slot overwrites tap scratch.
        let serial = self.drafter_requires_prefill_absorb;
        let batched = self.core_supports_batched_prefill;

        // 1. Intermediate prefill chunks (SF_STEP_FLAG_PREFILL_NO_LOGITS — skips HC/LM-head).
        let n_nonfinal = self.scratch.prefill_nonfinal_idx.len();
        if serial {
            for k in 0..n_nonfinal {
                self.execute_prefill_nonfinal_range(k, k + 1, chunk_budget)?;
            }
        } else if n_nonfinal > 0 {
            self.execute_prefill_nonfinal_range(
                0,
                if batched { n_nonfinal } else { 1 },
                chunk_budget,
            )?;
        }

        // 2. Final greedy & stochastic prefill chunks.
        for sampled in [false, true] {
            let total = if sampled {
                self.scratch.prefill_final_sampled_idx.len()
            } else {
                self.scratch.prefill_final_greedy_idx.len()
            };
            if serial {
                for k in 0..total {
                    self.execute_prefill_final_range(k, k + 1, sampled)?;
                }
            } else if total > 0 {
                self.execute_prefill_final_range(0, if batched { total } else { 1 }, sampled)?;
            }
        }

        Ok(())
    }

    fn execute_prefill_nonfinal_range(
        &mut self,
        start_k: usize,
        end_k: usize,
        chunk_budget: usize,
    ) -> Result<(), EngineError> {
        let count = end_k.saturating_sub(start_k);
        if count == 0 {
            return Ok(());
        }
        self.scratch.clear_step_inputs();
        let mut vision_refs: Vec<&VisionSpanHandle> = Vec::new();
        let mut vision_ids: Vec<u64> = Vec::new();
        let per_slot_cap = (self.scratch.max_step_tokens / count.max(1))
            .min(chunk_budget)
            .max(1);

        for k in start_k..end_k {
            let idx = self.scratch.prefill_nonfinal_idx[k];
            let slot = self.active[idx].as_ref().expect("active slot");
            let start = slot.prefill_cursor;
            let remaining = slot.prompt_tokens.len() - start;
            // Ensure nonfinal leaves at least 1 token for the final chunk.
            let take = per_slot_cap.min(remaining.saturating_sub(1)).max(1);
            let end = start + take;

            self.scratch.slot_ids.push(slot.core_slot_id);
            self.scratch.pos_offsets.push(start as u32);
            self.scratch.row_counts.push(take as u32);
            self.scratch
                .token_ids
                .extend_from_slice(&slot.prompt_tokens[start..end]);

            let mut vcount = 0u32;
            for (vpos, span) in &slot.vision_spans {
                let p = *vpos as usize;
                if p >= start && p < end {
                    vision_refs.push(&span.handle);
                    vision_ids.push(span.span_id);
                    vcount += 1;
                }
            }
            self.scratch.vision_counts.push(vcount);
        }

        assert!(
            !self.scratch.token_ids.is_empty() && self.scratch.row_counts.iter().all(|&r| r > 0),
            "nonfinal prefill dispatch requires positive row counts and non-empty token_ids"
        );
        let any_vision = !vision_refs.is_empty();
        let flags = self.deterministic_step_flag()
            | SF_STEP_FLAG_PREFILL_NO_LOGITS
            | if self.config.capture_phase {
                SF_STEP_FLAG_CAPTURE_PHASE
            } else {
                0
            };

        let mut tel = StepTelemetryView::new(
            self.config
                .capture_phase
                .then_some(self.scratch.phases.as_mut_slice()),
        );
        let t0 = Instant::now();
        self.cluster.step(
            &StepInputView {
                mode: SF_STEP_PREFILL,
                flags,
                top_k: 0,
                slot_ids: &self.scratch.slot_ids,
                pos_offsets: &self.scratch.pos_offsets,
                row_counts: &self.scratch.row_counts,
                token_ids: &self.scratch.token_ids,
                vision_span_counts: any_vision.then_some(self.scratch.vision_counts.as_slice()),
                vision_spans: any_vision.then_some(vision_refs.as_slice()),
            },
            any_vision.then_some(vision_ids.as_slice()),
            &mut StepOutputView {
                out_tokens: None,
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
            SF_STEP_PREFILL,
            self.scratch.slot_ids.len() as u32,
            self.scratch.token_ids.len() as u32,
            caller_ns,
            &tel,
        );

        // Absorb intermediate prefill chunk hidden-state taps for slots with synced drafter state.
        self.absorb_synced_prefill_slots(0, start_k, count)?;

        for k in 0..count {
            let idx = self.scratch.prefill_nonfinal_idx[start_k + k];
            let take = self.scratch.row_counts[k] as usize;
            let slot = self.active[idx].as_mut().expect("active slot");
            slot.prefill_cursor += take;
            slot.pos = slot.prefill_cursor as u32;
        }
        Ok(())
    }

    fn execute_prefill_final_range(
        &mut self,
        start_k: usize,
        end_k: usize,
        sampled: bool,
    ) -> Result<(), EngineError> {
        if end_k <= start_k {
            return Ok(());
        }
        self.scratch.clear_step_inputs();
        let mut vision_refs: Vec<&VisionSpanHandle> = Vec::new();
        let mut vision_ids: Vec<u64> = Vec::new();

        for k in start_k..end_k {
            let idx = if sampled {
                self.scratch.prefill_final_sampled_idx[k]
            } else {
                self.scratch.prefill_final_greedy_idx[k]
            };
            let slot = self.active[idx].as_ref().expect("active slot");
            let start = slot.prefill_cursor;
            let end = slot.prompt_tokens.len();
            let take = end.saturating_sub(start);
            assert!(
                take > 0,
                "final prefill slot {} has zero remaining prompt tokens",
                slot.core_slot_id
            );
            if k > start_k && self.scratch.token_ids.len() + take > self.scratch.max_step_tokens {
                break;
            }

            self.scratch.slot_ids.push(slot.core_slot_id);
            self.scratch.pos_offsets.push(start as u32);
            self.scratch.row_counts.push(take as u32);
            self.scratch
                .token_ids
                .extend_from_slice(&slot.prompt_tokens[start..end]);

            let mut vcount = 0u32;
            for (vpos, span) in &slot.vision_spans {
                let p = *vpos as usize;
                if p >= start && p < end {
                    vision_refs.push(&span.handle);
                    vision_ids.push(span.span_id);
                    vcount += 1;
                }
            }
            self.scratch.vision_counts.push(vcount);
        }

        let admitted = self.scratch.slot_ids.len();
        assert!(
            admitted > 0
                && !self.scratch.token_ids.is_empty()
                && self.scratch.row_counts.iter().all(|&r| r > 0),
            "final prefill dispatch requires positive row counts and non-empty token_ids"
        );
        let any_vision = !vision_refs.is_empty();
        let top_k = if sampled {
            let mut max_req_k = 0u32;
            let mut any_unbounded = false;
            for k in 0..admitted {
                let idx = self.scratch.prefill_final_sampled_idx[start_k + k];
                if let Some(s) = self.active[idx].as_ref() {
                    match s.top_k {
                        Some(tk) => {
                            max_req_k = max_req_k.max(tk.clamp(1, self.sampling_policy.top_k))
                        }
                        None => any_unbounded = true,
                    }
                }
            }
            if any_unbounded || max_req_k == 0 {
                self.sampling_policy.top_k
            } else {
                max_req_k
            }
        } else {
            0
        };
        let flags = self.deterministic_step_flag()
            | if sampled { SF_STEP_FLAG_RETURN_TOPK } else { 0 }
            | if self.config.capture_phase {
                SF_STEP_FLAG_CAPTURE_PHASE
            } else {
                0
            };

        let mut tel = StepTelemetryView::new(
            self.config
                .capture_phase
                .then_some(self.scratch.phases.as_mut_slice()),
        );
        let t0 = Instant::now();
        self.cluster.step(
            &StepInputView {
                mode: SF_STEP_PREFILL,
                flags,
                top_k,
                slot_ids: &self.scratch.slot_ids,
                pos_offsets: &self.scratch.pos_offsets,
                row_counts: &self.scratch.row_counts,
                token_ids: &self.scratch.token_ids,
                vision_span_counts: any_vision.then_some(self.scratch.vision_counts.as_slice()),
                vision_spans: any_vision.then_some(vision_refs.as_slice()),
            },
            any_vision.then_some(vision_ids.as_slice()),
            &mut StepOutputView {
                out_tokens: Some(&mut self.scratch.out_tokens[..admitted]),
                out_accepted_counts: None,
                out_top_ids: sampled.then_some(self.scratch.out_top_ids.as_mut_slice()),
                out_top_logits: sampled.then_some(self.scratch.out_top_logits.as_mut_slice()),
                out_row_lse: sampled.then_some(self.scratch.out_row_lse.as_mut_slice()),
                out_topk_rows_cap: if sampled { admitted as u32 } else { 0 },
            },
            Some(&mut tel),
        )?;
        let caller_ns = t0.elapsed().as_nanos() as u64;
        record_step_telemetry_parts(
            &mut self.phase_ring,
            self.metrics.as_deref(),
            self.config.capture_phase,
            SF_STEP_PREFILL,
            admitted as u32,
            self.scratch.token_ids.len() as u32,
            caller_ns,
            &tel,
        );

        // Emit the first token immediately after prefill sampling so TTFT excludes
        // post-prefill drafter tap absorption and prefix-cache COW snapshotting.
        let top_k_usize = top_k as usize;
        let mut finish_reasons: [Option<FinishReason>; 64] = [None; 64];
        for k in 0..admitted {
            let idx = if sampled {
                self.scratch.prefill_final_sampled_idx[start_k + k]
            } else {
                self.scratch.prefill_final_greedy_idx[start_k + k]
            };
            let greedy_tok = self.scratch.out_tokens[k];
            let first_tok = if sampled {
                let slot = self.active[idx].as_mut().expect("active slot");
                let base = k * top_k_usize;
                let eff_k = slot
                    .top_k
                    .map_or(top_k_usize, |tk| (tk as usize).clamp(1, top_k_usize));
                sample_from_topk(
                    &self.scratch.out_top_ids[base..base + eff_k],
                    &self.scratch.out_top_logits[base..base + eff_k],
                    self.scratch.out_row_lse[k],
                    slot.temperature,
                    slot.top_p,
                    slot.min_p,
                    &mut slot.rng,
                    &mut self.scratch.probs_scratch,
                )
            } else {
                greedy_tok
            };

            let mut released_spans = {
                let slot = self.active[idx].as_mut().expect("active slot");
                slot.prefill_cursor = slot.prompt_tokens.len();
                slot.pos = slot.prompt_tokens.len() as u32;
                slot.phase = SlotPhase::Decode;
                slot.anchor_token = first_tok;
                self.copy_indices[idx].push_slice(&slot.prompt_tokens);
                std::mem::take(&mut slot.vision_spans)
            };
            self.cluster.release_vision_spans(&mut released_spans);
            if k < finish_reasons.len() {
                finish_reasons[k] = self.emit_token(idx, first_tok);
            } else if let Some(reason) = self.emit_token(idx, first_tok) {
                self.finish_slot(idx, reason)?;
            }
        }

        // Absorb target hidden-state taps post-prefill for synced drafter slots before snapshotting.
        self.absorb_synced_prefill_slots(if sampled { 2 } else { 1 }, start_k, admitted)?;

        for k in 0..admitted {
            let idx = if sampled {
                self.scratch.prefill_final_sampled_idx[start_k + k]
            } else {
                self.scratch.prefill_final_greedy_idx[start_k + k]
            };
            if self.active[idx].is_none() {
                continue;
            }
            if self.config.enable_prefix_cache {
                let greedy_tok = self.scratch.out_tokens[k];
                let (core_slot_id, prompt_ref, vision_ref, drafter_synced) = {
                    let slot = self.active[idx].as_ref().expect("active slot");
                    (
                        slot.core_slot_id,
                        slot.prompt_tokens.as_slice(),
                        slot.vision_hashes.as_slice(),
                        slot.drafter_state_synced,
                    )
                };
                let _ = self
                    .prefix_cache
                    .cache_post_prefill_with_drafter_sync_exec(
                        &mut self.cluster,
                        core_slot_id,
                        prompt_ref,
                        vision_ref,
                        greedy_tok,
                        drafter_synced,
                        self.metrics.as_deref(),
                    )?;
            }
            if k < finish_reasons.len()
                && let Some(reason) = finish_reasons[k]
            {
                self.finish_slot(idx, reason)?;
            }
        }
        Ok(())
    }

    fn absorb_synced_prefill_slots(
        &mut self,
        bucket: u8,
        start_k: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        if !self.cluster.has_drafter() {
            return Ok(());
        }
        self.scratch.commit_slot_ids.clear();
        self.scratch.commit_accepted_counts.clear();
        for k in 0..count {
            let idx = match bucket {
                0 => self.scratch.prefill_nonfinal_idx[start_k + k],
                1 => self.scratch.prefill_final_greedy_idx[start_k + k],
                _ => self.scratch.prefill_final_sampled_idx[start_k + k],
            };
            if self.active[idx]
                .as_ref()
                .is_some_and(|s| s.drafter_state_synced)
            {
                self.scratch.commit_slot_ids.push(self.scratch.slot_ids[k]);
                self.scratch
                    .commit_accepted_counts
                    .push(self.scratch.row_counts[k]);
            }
        }
        if !self.scratch.commit_slot_ids.is_empty() {
            self.cluster.draft_absorb(
                &self.scratch.commit_slot_ids,
                &self.scratch.commit_accepted_counts,
            )?;
        }
        Ok(())
    }
}

pub(crate) fn encode_vision_spans(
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
