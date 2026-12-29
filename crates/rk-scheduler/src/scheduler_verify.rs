//! Hot-path zero-allocation speculative `VERIFY_REPLAY` batch step:
//! draft proposal, VL3 width calibration, `CopyIndex` tail grafting, target verification,
//! single batched `slot_commit_batch`, and post-commit `draft_absorb`.

use crate::api::EngineError;
use crate::policy::DraftWidthContext;
use crate::sampler::sample_from_topk_keyed;
use crate::scheduler::Scheduler;
use crate::scheduler_steps::record_step_telemetry_parts;
use crate::spec::{allocate_batch_widths_marginal, allocate_batch_widths_with_draft};
use rk_abi::{
    SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_VERIFY_REPLAY,
    SfSlotSamplingParamsV1, StepInputView, StepOutputView, StepTelemetryView,
};
use std::time::Instant;

impl Scheduler {
    pub(crate) fn run_verify_replay_batch(&mut self) -> Result<(), EngineError> {
        let n = self.scratch.decode_verify_idx.len();
        let max_w = self.spec_limits.verify_max_draft_width as usize;
        let stride = self.scratch.draft_stride;
        assert!(
            max_w > 0 && max_w <= stride,
            "run_verify_replay_batch requires 0 < verify_max_draft_width <= draft_stride"
        );
        let max_seq = self.model_desc.max_seq_len;

        self.scratch.draft_slot_ids.clear();
        self.scratch.draft_pos_offsets.clear();
        self.scratch.draft_anchors.clear();
        self.scratch.draft_desired_widths.clear();
        self.scratch.draft_max_rem.clear();

        let batched_cap = self.pair_state.step1_width.min(max_w as u32).max(1);
        let single_pass_block_drafter =
            self.drafter_emits_confidences && self.pair_state.step1_width >= max_w as u32;
        for i in 0..n {
            let idx = self.scratch.decode_verify_idx[i];
            let slot = self.active[idx].as_ref().expect("active slot");
            let rem = slot
                .max_tokens
                .saturating_sub(slot.generated_tokens)
                .min(max_seq.saturating_sub(slot.pos));
            let default_width =
                if single_pass_block_drafter || (n > 1 && self.drafter_emits_confidences) {
                    // Confidence-emitting block drafters propose at step1_width in one GPU pass,
                    // then marginal dE(k)/dT water-filling selects the optimal per-slot verify width.
                    batched_cap.min(rem.saturating_sub(1))
                } else if n == 1 {
                    self.pair_state.select_width(rem, slot.first_decode_step)
                } else {
                    self.pair_state
                        .select_width(rem, slot.first_decode_step)
                        .min(batched_cap)
                };
            let desired = self
                .policy
                .select_draft_width(&DraftWidthContext {
                    request_id: slot.request_id,
                    verify_batch_size: n,
                    remaining_tokens: rem,
                    first_decode_step: slot.first_decode_step,
                    max_draft_width: max_w as u32,
                    batched_cap,
                    drafter_emits_confidences: self.drafter_emits_confidences,
                    spec_accept_ema: slot.spec_accept_ema,
                    default_width,
                })
                .min(max_w as u32)
                .min(rem.saturating_sub(1));
            self.scratch.draft_slot_ids.push(slot.core_slot_id);
            self.scratch.draft_pos_offsets.push(slot.pos);
            self.scratch.draft_anchors.push(slot.anchor_token);
            self.scratch.draft_desired_widths.push(desired);
            self.scratch.draft_max_rem.push(rem);
        }

        let draft_budget = if n > 1 {
            self.scratch.max_step_tokens.min(256).max(n)
        } else {
            self.scratch.max_step_tokens
        };
        allocate_batch_widths_with_draft(
            &self.scratch.draft_desired_widths,
            &self.scratch.draft_max_rem,
            max_w as u32,
            draft_budget,
            &mut self.scratch.draft_target_widths[..n],
        );

        // When batching multiple slots with a drafter that does not emit per-step confidences,
        // cap each slot's draft target width via the verify latency curve BEFORE invoking the
        // drafter so high-concurrency batches do not waste drafter rows that marginal allocation
        // would immediately discard.
        if n > 1 && self.cluster.has_drafter() && !self.drafter_emits_confidences {
            for i in 0..n {
                let idx = self.scratch.decode_verify_idx[i];
                let slot_p = self.active[idx]
                    .as_ref()
                    .map_or(0.65, |s| s.spec_accept_ema.clamp(0.10, 0.92));
                let avail = (self.scratch.draft_target_widths[i] as usize).min(max_w);
                let grid_base = i * stride;
                let mut surv = 1.0f32;
                for j in 0..avail {
                    surv *= slot_p;
                    self.scratch.verify_step_surv[grid_base + j] = surv;
                }
                self.scratch.verify_avail_widths[i] = avail as u32;
            }
            let min_k_floor = if n >= 4 { 1 } else { 3 };
            let _ = allocate_batch_widths_marginal(
                &self.verify_curve,
                &self.scratch.verify_avail_widths[..n],
                &self.scratch.verify_step_surv,
                stride,
                draft_budget,
                self.pair_state.window.ema_draft_us,
                min_k_floor,
                &mut self.scratch.draft_target_widths[..n],
            );
        }

        let mut draft_us = 0.0f32;
        let mut have_confs = false;

        if self.cluster.has_drafter() {
            let mut draft_any_sampled = false;
            self.scratch.slot_sampling.clear();
            for i in 0..n {
                let idx = self.scratch.decode_verify_idx[i];
                let slot = self.active[idx].as_ref().expect("active slot");
                if slot.temperature > 0.0 {
                    draft_any_sampled = true;
                    self.scratch.slot_sampling.push(SfSlotSamplingParamsV1 {
                        temperature: slot.temperature,
                        top_p: slot.top_p,
                        min_p: slot.min_p,
                        top_k: slot.top_k.unwrap_or(0),
                        seed: slot.seed,
                    });
                } else {
                    self.scratch
                        .slot_sampling
                        .push(SfSlotSamplingParamsV1::default());
                }
            }
            let t_draft = Instant::now();
            let emits_conf = self.drafter_emits_confidences;
            let conf_opt = emits_conf.then_some(self.scratch.draft_out_confidences.as_mut_slice());
            if draft_any_sampled {
                self.cluster.draft_propose_sampled(
                    &self.scratch.draft_slot_ids,
                    &self.scratch.draft_pos_offsets,
                    &self.scratch.draft_anchors,
                    &self.scratch.draft_target_widths[..n],
                    &self.scratch.slot_sampling,
                    0,
                    &mut self.scratch.draft_out_tokens,
                    &mut self.scratch.draft_out_widths[..n],
                    conf_opt,
                )?;
            } else {
                self.cluster.draft_propose(
                    &self.scratch.draft_slot_ids,
                    &self.scratch.draft_pos_offsets,
                    &self.scratch.draft_anchors,
                    &self.scratch.draft_target_widths[..n],
                    0,
                    &mut self.scratch.draft_out_tokens,
                    &mut self.scratch.draft_out_widths[..n],
                    conf_opt,
                )?;
            }
            draft_us = t_draft.elapsed().as_secs_f32() * 1_000_000.0;
            have_confs = emits_conf;

            let mut cursor = 0usize;
            let draft_buf_len = self.scratch.draft_out_tokens.len();
            let conf_buf_len = self.scratch.draft_out_confidences.len();
            for i in 0..n {
                let idx = self.scratch.decode_verify_idx[i];
                let raw_reported = self.scratch.draft_out_widths[i] as usize;
                let avail = draft_buf_len.saturating_sub(cursor);
                let raw_k = raw_reported.min(max_w).min(avail);
                let grid_base = i * stride;
                let max_for_slot = (self.scratch.draft_target_widths[i] as usize).min(max_w);

                let calibrated_k =
                    if n == 1 && have_confs && raw_k > 0 && !single_pass_block_drafter {
                        let conf_end = (cursor + raw_k).min(conf_buf_len);
                        let conf_slice = &self.scratch.draft_out_confidences[cursor..conf_end];
                        let vl3_k = self.vl3.select_width(
                            conf_slice,
                            max_for_slot as u32,
                            self.scratch.draft_max_rem[i],
                            raw_k as u32,
                        ) as usize;
                        vl3_k.min(raw_k).min(max_for_slot)
                    } else {
                        raw_k.min(max_for_slot)
                    };
                self.scratch.verify_calibrated_widths[i] = calibrated_k as u32;

                self.scratch.verify_draft_grid[grid_base..grid_base + calibrated_k]
                    .copy_from_slice(&self.scratch.draft_out_tokens[cursor..cursor + calibrated_k]);

                let final_k = if self.config.enable_copy_draft {
                    let confs = have_confs.then(|| {
                        let c_end = (cursor + calibrated_k).min(conf_buf_len);
                        &self.scratch.draft_out_confidences[cursor..c_end]
                    });
                    self.copy_indices[idx].graft_tail(
                        self.scratch.draft_anchors[i],
                        &mut self.scratch.verify_draft_grid[grid_base..grid_base + max_w],
                        calibrated_k,
                        max_for_slot,
                        confs,
                        0.45,
                    )
                } else {
                    calibrated_k
                };

                let slot_p = self.active[idx]
                    .as_ref()
                    .map_or(0.65, |s| s.spec_accept_ema.clamp(0.10, 0.92));
                let mut surv = 1.0f32;
                let mut best_k = 1usize;
                let mut exp_toks = 1.0f32;
                let base_d = draft_us.max(0.0);
                let mut best_rate = -1.0f32;
                let prune_single = n == 1 && have_confs && final_k > 0 && single_pass_block_drafter;
                if n > 1 || prune_single {
                    for j in 0..final_k {
                        let step_p = if have_confs && j < calibrated_k && cursor + j < conf_buf_len
                        {
                            self.vl3.prob_for_with_prior(
                                self.scratch.draft_out_confidences[cursor + j],
                                slot_p,
                            )
                        } else if j >= calibrated_k {
                            0.72
                        } else {
                            slot_p
                        };
                        surv *= step_p;
                        if n > 1 {
                            self.scratch.verify_step_surv[grid_base + j] = surv;
                        } else {
                            exp_toks += surv;
                            let rate = exp_toks
                                / (base_d + self.verify_curve.verify_us(1, (j + 2) as u32))
                                    .max(1.0);
                            if rate > best_rate {
                                best_rate = rate;
                                best_k = j + 1;
                            }
                        }
                    }
                    if n > 1 {
                        self.scratch.verify_avail_widths[i] = final_k as u32;
                    }
                }
                self.scratch.verify_draft_widths[i] = if prune_single {
                    best_k as u32
                } else {
                    final_k as u32
                };
                cursor = cursor.saturating_add(raw_reported).min(draft_buf_len);
            }
        } else {
            // Pure CopyIndex speculative drafting (no external drafter).
            for i in 0..n {
                let idx = self.scratch.decode_verify_idx[i];
                let grid_base = i * stride;
                let cap = (self.scratch.draft_target_widths[i] as usize).min(max_w);
                let k = self.copy_indices[idx].propose_copy(
                    self.scratch.draft_anchors[i],
                    &mut self.scratch.verify_draft_grid[grid_base..grid_base + max_w],
                    cap,
                );
                if n > 1 {
                    let slot_p = self.active[idx]
                        .as_ref()
                        .map_or(0.65, |s| s.spec_accept_ema.clamp(0.10, 0.92));
                    let mut surv = 1.0f32;
                    for j in 0..k {
                        surv *= slot_p;
                        self.scratch.verify_step_surv[grid_base + j] = surv;
                    }
                    self.scratch.verify_avail_widths[i] = k as u32;
                }
                self.scratch.verify_calibrated_widths[i] = 0;
                self.scratch.verify_draft_widths[i] = k as u32;
            }
        }

        if n > 1 {
            let max_batch_rows = self.scratch.max_step_tokens.min(256).max(n);
            let min_k_floor = if self.cluster.has_drafter() {
                if n < 4 {
                    3
                } else {
                    1
                }
            } else {
                0
            };
            let _ = allocate_batch_widths_marginal(
                &self.verify_curve,
                &self.scratch.verify_avail_widths[..n],
                &self.scratch.verify_step_surv,
                stride,
                max_batch_rows,
                draft_us,
                min_k_floor,
                &mut self.scratch.verify_draft_widths[..n],
            );
        }

        // Flatten `[anchor, d_0..d_{k-1}]` into `StepScratchBuffers` for one `VERIFY_REPLAY` step.
        self.scratch.clear_step_inputs();
        for i in 0..n {
            let k = self.scratch.verify_draft_widths[i] as usize;
            let grid_base = i * stride;
            self.scratch.slot_ids.push(self.scratch.draft_slot_ids[i]);
            self.scratch
                .pos_offsets
                .push(self.scratch.draft_pos_offsets[i]);
            self.scratch.row_counts.push((k + 1) as u32);
            self.scratch.token_ids.push(self.scratch.draft_anchors[i]);
            self.scratch
                .token_ids
                .extend_from_slice(&self.scratch.verify_draft_grid[grid_base..grid_base + k]);

            let idx = self.scratch.decode_verify_idx[i];
            if let Some(slot) = self.active[idx].as_mut() {
                slot.in_verify = true;
            }
        }

        let mut any_sampled = false;
        let mut max_req_k = 0u32;
        let mut any_unbounded = false;
        for i in 0..n {
            let idx = self.scratch.decode_verify_idx[i];
            if let Some(s) = self.active[idx].as_ref()
                && s.temperature > 0.0
            {
                any_sampled = true;
                match s.top_k {
                    Some(tk) => max_req_k = max_req_k.max(tk.clamp(1, self.sampling_policy.top_k)),
                    None => any_unbounded = true,
                }
            }
        }
        let top_k = if !any_sampled {
            0
        } else if any_unbounded || max_req_k == 0 {
            self.sampling_policy.top_k
        } else {
            max_req_k
        };
        let total_tokens = self.scratch.token_ids.len();
        let flags = self.deterministic_step_flag()
            | if any_sampled {
                SF_STEP_FLAG_RETURN_TOPK
            } else {
                0
            }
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
        let t_verify = Instant::now();
        self.cluster.step(
            &StepInputView {
                mode: SF_STEP_VERIFY_REPLAY,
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
                out_tokens: Some(&mut self.scratch.out_tokens[..total_tokens]),
                out_accepted_counts: None,
                out_top_ids: any_sampled.then_some(self.scratch.out_top_ids.as_mut_slice()),
                out_top_logits: any_sampled.then_some(self.scratch.out_top_logits.as_mut_slice()),
                out_row_lse: any_sampled.then_some(self.scratch.out_row_lse.as_mut_slice()),
                out_topk_rows_cap: if any_sampled { total_tokens as u32 } else { 0 },
            },
            Some(&mut tel),
        )?;
        let caller_ns = t_verify.elapsed().as_nanos() as u64;
        let verify_us = (caller_ns as f32) / 1000.0;
        self.verify_curve
            .observe(n as u32, total_tokens as u32, verify_us);
        record_step_telemetry_parts(
            &mut self.phase_ring,
            self.metrics.as_deref(),
            self.config.capture_phase,
            SF_STEP_VERIFY_REPLAY,
            n as u32,
            total_tokens as u32,
            caller_ns,
            &tel,
        );

        // Host verifies every slot's drafts against target argmaxes and prepares one batched commit.
        self.scratch.commit_slot_ids.clear();
        self.scratch.commit_accepted_counts.clear();
        let mut out_offset = 0usize;
        let mut conf_offset = 0usize;
        let conf_buf_len = self.scratch.draft_out_confidences.len();
        for i in 0..n {
            let idx = self.scratch.decode_verify_idx[i];
            let k = self.scratch.verify_draft_widths[i] as usize;
            let raw_reported = self.scratch.draft_out_widths[i] as usize;
            let calibrated_k = self.scratch.verify_calibrated_widths[i] as usize;
            let grid_base = i * stride;

            let is_sampled = self.active[idx]
                .as_ref()
                .is_some_and(|s| s.temperature > 0.0);
            let max_emit = self.scratch.draft_max_rem[i] as usize;
            let (accepted_drafts, commit_count) = if is_sampled {
                let k_usize = top_k as usize;
                let pos0 = u64::from(self.scratch.draft_pos_offsets[i]);
                let mut acc = 0usize;
                let mut commit = 0usize;
                for j in 0..=k {
                    let row = out_offset + j;
                    let base = row * k_usize;
                    let sampled_tok = {
                        let slot = self.active[idx].as_mut().expect("active slot");
                        let eff_k = slot
                            .top_k
                            .map_or(k_usize, |tk| (tk as usize).clamp(1, k_usize));
                        sample_from_topk_keyed(
                            &self.scratch.out_top_ids[base..base + eff_k],
                            &self.scratch.out_top_logits[base..base + eff_k],
                            self.scratch.out_row_lse[row],
                            slot.temperature,
                            slot.top_p,
                            slot.min_p,
                            slot.seed,
                            pos0 + j as u64,
                            &mut self.scratch.probs_scratch,
                        )
                    };
                    self.scratch.out_tokens[row] = sampled_tok;
                    commit = j + 1;
                    let matched =
                        j < k && sampled_tok == self.scratch.verify_draft_grid[grid_base + j];
                    if matched {
                        acc += 1;
                    }
                    if commit >= max_emit || self.is_stop_token(idx, sampled_tok) || !matched {
                        break;
                    }
                }
                (acc, commit)
            } else {
                let mut acc = 0usize;
                while acc < k
                    && self.scratch.verify_draft_grid[grid_base + acc]
                        == self.scratch.out_tokens[out_offset + acc]
                {
                    acc += 1;
                }
                let mut commit = (acc + 1).min(max_emit);
                // Stop immediately if a committed token triggers EOS/stop.
                for j in 0..commit {
                    let tok = self.scratch.out_tokens[out_offset + j];
                    if self.is_stop_token(idx, tok) {
                        commit = j + 1;
                        break;
                    }
                }
                (acc, commit)
            };

            self.scratch
                .commit_slot_ids
                .push(self.scratch.draft_slot_ids[i]);
            self.scratch
                .commit_accepted_counts
                .push(commit_count as u32);

            if k > 0 {
                self.policy
                    .on_verify_observation(k as u32, accepted_drafts as u32, n);
                if n == 1 {
                    self.pair_state
                        .observe(k as u32, accepted_drafts as u32, draft_us, verify_us);
                }
                let observed_k = k.min(calibrated_k);
                if have_confs && observed_k > 0 {
                    let c_end = (conf_offset + observed_k).min(conf_buf_len);
                    self.vl3.observe(
                        &self.scratch.draft_out_confidences[conf_offset..c_end],
                        accepted_drafts.min(observed_k),
                    );
                }
                let delivered_drafts = commit_count.saturating_sub(1);
                if let Some(m) = &self.metrics {
                    m.record_speculative_verify(
                        k as u64,
                        accepted_drafts as u64,
                        delivered_drafts as u64,
                    );
                }
                if let Some(slot) = self.active[idx].as_mut() {
                    let trials = (accepted_drafts + usize::from(accepted_drafts < k)) as f32;
                    slot.spec_acc_ema = 0.85 * slot.spec_acc_ema + 0.15 * (accepted_drafts as f32);
                    slot.spec_trials_ema = 0.85 * slot.spec_trials_ema + 0.15 * trials;
                    slot.spec_accept_ema =
                        (slot.spec_acc_ema / slot.spec_trials_ema.max(1e-3)).clamp(0.05, 0.95);
                    slot.spec_drafted += k as u64;
                    slot.spec_accepted += accepted_drafts as u64;
                    slot.spec_delivered += delivered_drafts as u64;
                }
            }

            out_offset += k + 1;
            conf_offset = conf_offset.saturating_add(raw_reported).min(conf_buf_len);
        }

        // Single batched commit + post-commit drafter absorb.
        self.cluster.slot_commit_batch(
            &self.scratch.commit_slot_ids,
            &self.scratch.commit_accepted_counts,
        )?;
        self.cluster.draft_absorb(
            &self.scratch.commit_slot_ids,
            &self.scratch.commit_accepted_counts,
        )?;

        // Emit verified tokens, advance anchor/pos/CopyIndex, and retire completed slots.
        let mut out_offset = 0usize;
        for i in 0..n {
            let idx = self.scratch.decode_verify_idx[i];
            let k = self.scratch.verify_draft_widths[i] as usize;
            let commit_count = self.scratch.commit_accepted_counts[i] as usize;
            let prev_anchor = self.scratch.draft_anchors[i];

            // Push every token fed into the model (`prev_anchor` + matched drafts up to commit-1).
            self.copy_indices[idx].push_token(prev_anchor);
            for j in 0..commit_count.saturating_sub(1) {
                self.copy_indices[idx].push_token(self.scratch.out_tokens[out_offset + j]);
            }

            if let Some(slot) = self.active[idx].as_mut() {
                slot.in_verify = false;
                slot.first_decode_step = false;
            }

            let mut done_reason = None;
            let mut emitted_any = false;
            for j in 0..commit_count {
                let tok = self.scratch.out_tokens[out_offset + j];
                if let Some(slot) = self.active[idx].as_mut() {
                    slot.pos += 1;
                    slot.anchor_token = tok;
                }
                emitted_any = true;
                let is_step_end = j + 1 == commit_count;
                done_reason = self.emit_token_inner(idx, tok, is_step_end, false);
                if done_reason.is_some() {
                    break;
                }
            }
            if let Some(reason) = done_reason {
                self.finish_slot(idx, reason)?;
            } else if emitted_any && let Some(slot) = self.active[idx].as_ref() {
                slot.sender.notify();
            }

            out_offset += k + 1;
        }

        Ok(())
    }
}
