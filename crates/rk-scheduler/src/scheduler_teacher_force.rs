//! Teacher-force top-K logit evaluation (`decode`, chunked `prefill`, and `verify16` replay)
//! with optional `SF_STEP_FLAG_PREFILL_NO_LOGITS` prefix warm-up (`eval_start`).

use crate::api::{EngineError, TeacherForceMode, TeacherForceRequest, TeacherForceResponse};
use crate::scheduler::Scheduler;
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, StepInputView,
    StepOutputView,
};

const DEFAULT_PREFILL_ALL_ROW_CHUNK: usize = 64;
const DEFAULT_VERIFY_CHUNK: usize = 16;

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
        let eval_start = req.eval_start.unwrap_or(0) as usize;
        if eval_start >= req.token_ids.len() {
            return Err(EngineError::InvalidRequest(format!(
                "teacher_force eval_start {eval_start} must be < token_ids.len() ({})",
                req.token_ids.len()
            )));
        }
        let eval_rows = req.token_ids.len() - eval_start;
        let entries = eval_rows.saturating_mul(req.top_k as usize);
        let max_entries = self.config.max_teacher_force_entries.max(1);
        if entries > max_entries {
            return Err(EngineError::InvalidRequest(format!(
                "teacher_force eval_rows * top_k ({entries}) exceeds limit {max_entries}"
            )));
        }
        if req.mode == TeacherForceMode::Verify16
            && (!self.metadata.features.recurrent_replay || self.model_desc.max_draft_width == 0)
        {
            return Err(EngineError::InvalidRequest(
                "teacher_force mode=verify16 requires SF_CORE_CAP_RECURRENT_REPLAY and max_draft_width >= 1"
                    .to_string(),
            ));
        }

        let slot_id = self
            .prefix_cache
            .alloc_slot_with_eviction_exec(&mut self.cluster, self.metrics.as_deref())?;

        let result = self.run_teacher_force_on_slot(
            slot_id,
            &req.token_ids,
            req.mode,
            req.top_k,
            req.chunk_size,
            eval_start,
        );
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
        chunk_size: Option<u32>,
        eval_start: usize,
    ) -> Result<TeacherForceResponse, EngineError> {
        let det_flag = self.deterministic_step_flag();
        let cold_chunk = self
            .config
            .prefill_chunk_cold
            .min(self.prefill_token_budget())
            .max(1);

        // Warm up prefix [0..eval_start) without computing/returning logits.
        let mut warm_pos = 0usize;
        while warm_pos < eval_start {
            let take = (eval_start - warm_pos).min(cold_chunk);
            self.cluster.step(
                &StepInputView {
                    mode: SF_STEP_PREFILL,
                    flags: det_flag | SF_STEP_FLAG_PREFILL_NO_LOGITS,
                    top_k: 0,
                    slot_ids: &[slot_id],
                    pos_offsets: &[warm_pos as u32],
                    row_counts: &[take as u32],
                    token_ids: &token_ids[warm_pos..warm_pos + take],
                    vision_span_counts: None,
                    vision_spans: None,
                },
                None,
                &mut StepOutputView {
                    out_tokens: None,
                    out_accepted_counts: None,
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )?;
            warm_pos += take;
        }

        let eval_slice = &token_ids[eval_start..];
        let rows = eval_slice.len();
        let k = top_k as usize;
        let mut out_top_ids = vec![0u32; rows * k];
        let mut out_top_logits = vec![0.0f32; rows * k];
        let mut out_row_lse = vec![0.0f32; rows];

        match mode {
            TeacherForceMode::Prefill => {
                let logit_cap = self.core_max_logit_rows.map_or(cold_chunk, |l| l.max(1));
                let chunk = chunk_size
                    .map_or(DEFAULT_PREFILL_ALL_ROW_CHUNK, |c| (c as usize).max(1))
                    .min(cold_chunk)
                    .min(logit_cap)
                    .max(1);
                let mut out_tok = [0u32; 1];
                let mut offset = 0usize;
                while offset < rows {
                    let take = (rows - offset).min(chunk);
                    self.cluster.step(
                        &StepInputView {
                            mode: SF_STEP_PREFILL,
                            flags: det_flag
                                | SF_STEP_FLAG_RETURN_TOPK
                                | SF_STEP_FLAG_ALL_ROW_LOGITS,
                            top_k,
                            slot_ids: &[slot_id],
                            pos_offsets: &[(eval_start + offset) as u32],
                            row_counts: &[take as u32],
                            token_ids: &eval_slice[offset..offset + take],
                            vision_span_counts: None,
                            vision_spans: None,
                        },
                        None,
                        &mut StepOutputView {
                            out_tokens: Some(&mut out_tok),
                            out_accepted_counts: None,
                            out_top_ids: Some(&mut out_top_ids[offset * k..(offset + take) * k]),
                            out_top_logits: Some(
                                &mut out_top_logits[offset * k..(offset + take) * k],
                            ),
                            out_row_lse: Some(&mut out_row_lse[offset..offset + take]),
                            out_topk_rows_cap: take as u32,
                        },
                        None,
                    )?;
                    offset += take;
                }
            }
            TeacherForceMode::Decode => {
                let mut out_tok = [0u32; 1];
                for (rel, &tok) in eval_slice.iter().enumerate() {
                    let pos = eval_start + rel;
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
                            out_top_ids: Some(&mut out_top_ids[rel * k..(rel + 1) * k]),
                            out_top_logits: Some(&mut out_top_logits[rel * k..(rel + 1) * k]),
                            out_row_lse: Some(&mut out_row_lse[rel..=rel]),
                            out_topk_rows_cap: 1,
                        },
                        None,
                    )?;
                }
            }
            TeacherForceMode::Verify16 => {
                let max_verify = (self.model_desc.max_draft_width as usize)
                    .saturating_add(1)
                    .min(self.verify_row_budget(1))
                    .max(1);
                let width = chunk_size
                    .map_or(DEFAULT_VERIFY_CHUNK, |c| (c as usize).max(2))
                    .min(max_verify)
                    .max(1);
                let mut out_tok_buf = vec![0u32; width];
                let mut offset = 0usize;

                // Position 0 must be prefilled before SF_STEP_VERIFY_REPLAY can snapshot/commit.
                if eval_start == 0 {
                    self.cluster.step(
                        &StepInputView {
                            mode: SF_STEP_PREFILL,
                            flags: det_flag | SF_STEP_FLAG_RETURN_TOPK,
                            top_k,
                            slot_ids: &[slot_id],
                            pos_offsets: &[0],
                            row_counts: &[1],
                            token_ids: &eval_slice[..1],
                            vision_span_counts: None,
                            vision_spans: None,
                        },
                        None,
                        &mut StepOutputView {
                            out_tokens: Some(&mut out_tok_buf[..1]),
                            out_accepted_counts: None,
                            out_top_ids: Some(&mut out_top_ids[..k]),
                            out_top_logits: Some(&mut out_top_logits[..k]),
                            out_row_lse: Some(&mut out_row_lse[..1]),
                            out_topk_rows_cap: 1,
                        },
                        None,
                    )?;
                    offset = 1;
                }

                while offset < rows {
                    let take = (rows - offset).min(width);
                    let pos = (eval_start + offset) as u32;
                    let step_mode = if take == 1 {
                        SF_STEP_DECODE
                    } else {
                        SF_STEP_VERIFY_REPLAY
                    };
                    self.cluster.step(
                        &StepInputView {
                            mode: step_mode,
                            flags: det_flag | SF_STEP_FLAG_RETURN_TOPK,
                            top_k,
                            slot_ids: &[slot_id],
                            pos_offsets: &[pos],
                            row_counts: &[take as u32],
                            token_ids: &eval_slice[offset..offset + take],
                            vision_span_counts: None,
                            vision_spans: None,
                        },
                        None,
                        &mut StepOutputView {
                            out_tokens: Some(&mut out_tok_buf[..take]),
                            out_accepted_counts: None,
                            out_top_ids: Some(&mut out_top_ids[offset * k..(offset + take) * k]),
                            out_top_logits: Some(
                                &mut out_top_logits[offset * k..(offset + take) * k],
                            ),
                            out_row_lse: Some(&mut out_row_lse[offset..offset + take]),
                            out_topk_rows_cap: take as u32,
                        },
                        None,
                    )?;
                    if step_mode == SF_STEP_VERIFY_REPLAY {
                        self.cluster.slot_commit_batch(&[slot_id], &[take as u32])?;
                    }
                    offset += take;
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
}
