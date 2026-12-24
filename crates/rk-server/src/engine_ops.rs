//! Teacher-forcing, hot-reload, and deterministic top-K sampling helpers for `EngineLoop`.

use crate::backend::{
    BackendError, ReloadRequest, TeacherForceRequest, TeacherForceResponse, TeacherForceRow,
};
use crate::engine::{CachedPrefix, EngineLoop};
use rk_abi::{
    CoreHandle, CoreLibrary, CoreMetadata, RK_STEP_DECODE, RK_STEP_FLAG_ALL_ROW_LOGITS,
    RK_STEP_FLAG_DETERMINISTIC, RK_STEP_FLAG_RETURN_TOPK, RK_STEP_PREFILL, StatusCode,
    StepInputView, StepOutputView,
};
use std::sync::Arc;

impl EngineLoop {
    fn max_cache_slots(&self) -> usize {
        let total = self.metadata.model.max_batch_slots as usize;
        (total / 2).clamp(2, 12).min(total.saturating_sub(1))
    }

    pub(crate) fn alloc_slot_with_eviction(&mut self) -> Result<u32, String> {
        match self.core.slot_alloc() {
            Ok(id) => Ok(id),
            Err(rk_abi::AbiError::Status {
                code: StatusCode::NoFreeSlots,
                ..
            }) => {
                if self.evict_one_cached() {
                    self.core.slot_alloc().map_err(|e| e.to_string())
                } else {
                    Err("no free slots available".to_string())
                }
            }
            Err(err) => Err(err.to_string()),
        }
    }

    fn evict_one_cached(&mut self) -> bool {
        if self.prefix_cache.is_empty() {
            return false;
        }
        let mut victim_idx = 0;
        let mut best_key = (
            self.prefix_cache[0].last_used,
            self.prefix_cache[0].tokens.len(),
        );
        for (i, entry) in self.prefix_cache.iter().enumerate().skip(1) {
            let key = (entry.last_used, entry.tokens.len());
            if key < best_key {
                best_key = key;
                victim_idx = i;
            }
        }
        let victim = self.prefix_cache.swap_remove(victim_idx);
        let _ = self.core.slot_free(victim.slot_id);
        true
    }

    pub(crate) fn open_slot_for_prompt(&mut self, prompt: &[u32]) -> Result<(u32, usize), String> {
        if self.metadata.supports_slot_cow() && prompt.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for (idx, entry) in self.prefix_cache.iter().enumerate() {
                let common = entry
                    .tokens
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(prompt.len() - 1);
                if common > 0 && best.is_none_or(|(_, b_len)| common > b_len) {
                    best = Some((idx, common));
                }
            }
            if let Some((idx, common)) = best {
                self.cache_tick += 1;
                self.prefix_cache[idx].last_used = self.cache_tick;
                let src_slot = self.prefix_cache[idx].slot_id;
                match self.core.slot_clone_cow(src_slot, common as u32) {
                    Ok(dst) => return Ok((dst, common)),
                    Err(rk_abi::AbiError::Status {
                        code: StatusCode::NoFreeSlots,
                        ..
                    }) => {
                        if self.prefix_cache.len() > 1
                            && self.evict_one_cached()
                            && let Ok(dst) = self.core.slot_clone_cow(src_slot, common as u32)
                        {
                            return Ok((dst, common));
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        let slot_id = self.alloc_slot_with_eviction()?;
        Ok((slot_id, 0))
    }

    pub(crate) fn cache_prefix_slot(&mut self, src_slot: u32, tokens: &[u32]) {
        if !self.metadata.supports_slot_cow() || tokens.len() < 4 {
            return;
        }
        let max_cache = self.max_cache_slots();
        if max_cache == 0 {
            return;
        }
        if let Some(existing) = self.prefix_cache.iter_mut().find(|e| e.tokens == tokens) {
            self.cache_tick += 1;
            existing.last_used = self.cache_tick;
            return;
        }
        while self.prefix_cache.len() >= max_cache {
            if !self.evict_one_cached() {
                break;
            }
        }
        if let Ok(cloned) = self.core.slot_clone_cow(src_slot, tokens.len() as u32) {
            self.cache_tick += 1;
            self.prefix_cache.push(CachedPrefix {
                slot_id: cloned,
                tokens: tokens.to_vec(),
                last_used: self.cache_tick,
            });
        }
    }

    pub(crate) fn run_teacher_force(
        &mut self,
        req: &TeacherForceRequest,
    ) -> Result<TeacherForceResponse, BackendError> {
        if req.token_ids.is_empty() {
            return Err(BackendError::invalid("token_ids must be non-empty"));
        }
        let max_seq = self.metadata.model.max_seq_len as usize;
        if req.token_ids.len() > max_seq {
            return Err(BackendError::invalid(format!(
                "token_ids length {} exceeds max_seq_len {max_seq}",
                req.token_ids.len()
            )));
        }
        if req.top_k == 0 || req.top_k > self.metadata.model.vocab_size {
            return Err(BackendError::invalid(format!(
                "top_k {} outside 1..={}",
                req.top_k, self.metadata.model.vocab_size
            )));
        }
        if !matches!(req.mode.as_str(), "decode" | "decode16" | "prefill") {
            return Err(BackendError::invalid(format!(
                "unsupported teacher_force mode `{}` (expected decode, decode16, or prefill)",
                req.mode
            )));
        }

        let slot_id = self
            .alloc_slot_with_eviction()
            .map_err(BackendError::internal)?;
        let res = self.teacher_force_with_slot(slot_id, req);
        let _ = self.core.slot_free(slot_id);
        res
    }

    fn teacher_force_with_slot(
        &mut self,
        slot_id: u32,
        req: &TeacherForceRequest,
    ) -> Result<TeacherForceResponse, BackendError> {
        let k = req.top_k as usize;
        let n = req.token_ids.len();
        let mut rows = Vec::with_capacity(n);

        if req.mode == "prefill" {
            let mut out_tok = [0u32; 1];
            let mut out_ids = vec![0u32; n * k];
            let mut out_logits = vec![0.0f32; n * k];
            let mut out_lse = vec![0.0f32; n];
            let step_in = StepInputView {
                mode: RK_STEP_PREFILL,
                flags: RK_STEP_FLAG_DETERMINISTIC
                    | RK_STEP_FLAG_RETURN_TOPK
                    | RK_STEP_FLAG_ALL_ROW_LOGITS,
                top_k: req.top_k,
                slot_ids: &[slot_id],
                pos_offsets: &[0],
                row_counts: &[n as u32],
                token_ids: &req.token_ids,
                vision_span_counts: None,
                vision_spans: None,
            };
            let mut step_out = StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut out_ids),
                out_top_logits: Some(&mut out_logits),
                out_row_lse: Some(&mut out_lse),
                out_topk_rows_cap: n as u32,
            };
            self.core
                .step(&step_in, &mut step_out, None)
                .map_err(|e| BackendError::internal(e.to_string()))?;
            for r in 0..n {
                rows.push(TeacherForceRow {
                    top_ids: out_ids[r * k..(r + 1) * k].to_vec(),
                    top_logits: out_logits[r * k..(r + 1) * k].to_vec(),
                    row_lse: out_lse[r],
                });
            }
        } else {
            let mut out_tok = [0u32; 1];
            let mut out_ids = vec![0u32; k];
            let mut out_logits = vec![0.0f32; k];
            let mut out_lse = [0.0f32; 1];
            for (pos, &tok) in req.token_ids.iter().enumerate() {
                let mode = if pos == 0 {
                    RK_STEP_PREFILL
                } else {
                    RK_STEP_DECODE
                };
                let step_in = StepInputView {
                    mode,
                    flags: RK_STEP_FLAG_DETERMINISTIC | RK_STEP_FLAG_RETURN_TOPK,
                    top_k: req.top_k,
                    slot_ids: &[slot_id],
                    pos_offsets: &[pos as u32],
                    row_counts: &[1],
                    token_ids: &[tok],
                    vision_span_counts: None,
                    vision_spans: None,
                };
                let mut step_out = StepOutputView {
                    out_tokens: Some(&mut out_tok),
                    out_accepted_counts: None,
                    out_top_ids: Some(&mut out_ids),
                    out_top_logits: Some(&mut out_logits),
                    out_row_lse: Some(&mut out_lse),
                    out_topk_rows_cap: 1,
                };
                self.core
                    .step(&step_in, &mut step_out, None)
                    .map_err(|e| BackendError::internal(e.to_string()))?;
                rows.push(TeacherForceRow {
                    top_ids: out_ids.clone(),
                    top_logits: out_logits.clone(),
                    row_lse: out_lse[0],
                });
            }
        }

        Ok(TeacherForceResponse {
            mode: req.mode.clone(),
            top_k: req.top_k,
            backend: self.metadata.backend_name().to_string(),
            model_id: self.metadata.model_id().to_string(),
            rows,
        })
    }

    pub(crate) fn run_reload(
        &mut self,
        req: &ReloadRequest,
    ) -> Result<Arc<CoreMetadata>, BackendError> {
        for entry in self.prefix_cache.drain(..) {
            let _ = self.core.slot_free(entry.slot_id);
        }
        let next_lib = if let Some(path) = req.core_path.as_deref() {
            // SAFETY: Admin explicitly enabled `--allow-reload` for core library swap.
            unsafe { CoreLibrary::load_dynamic(path) }
                .map_err(|e| BackendError::internal(e.to_string()))?
        } else {
            Arc::clone(&self.library)
        };
        let mut next_weight_cfg = self.weight_cfg.clone();
        if let Some(dir) = &req.model_dir {
            next_weight_cfg.model_dir = dir.clone();
        }
        let mut next_core = CoreHandle::create(Arc::clone(&next_lib), &self.create_cfg)
            .map_err(|e| BackendError::internal(e.to_string()))?;
        next_core
            .load_weights(&next_weight_cfg)
            .map_err(|e| BackendError::internal(e.to_string()))?;
        let next_meta = next_core
            .snapshot_metadata()
            .map_err(|e| BackendError::internal(e.to_string()))?;
        self.core = next_core;
        self.library = next_lib;
        self.weight_cfg = next_weight_cfg;
        self.metadata = next_meta.clone();
        let arc_meta = Arc::new(next_meta);
        if let Ok(mut guard) = self.shared_meta.write() {
            *guard = Arc::clone(&arc_meta);
        }
        Ok(arc_meta)
    }
}

#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(crate) fn sample_topk_deterministic(
    ids: &[u32],
    logits: &[f32],
    row_lse: f32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rng_state: &mut u64,
) -> u32 {
    if ids.is_empty() {
        return 0;
    }
    let temp = f64::from(temperature).max(1e-6);
    let lse = f64::from(row_lse);
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(ids.len());
    let mut max_scaled = f64::NEG_INFINITY;
    for &logit in logits {
        let lp = (f64::from(logit) - lse) / temp;
        if lp > max_scaled {
            max_scaled = lp;
        }
    }
    let mut sum = 0.0f64;
    for (&id, &logit) in ids.iter().zip(logits.iter()) {
        let lp = (f64::from(logit) - lse) / temp;
        let p = (lp - max_scaled).exp();
        sum += p;
        probs.push((id, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return ids[0];
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    let min_thresh = probs[0].1 * f64::from(min_p);
    let mut kept = Vec::with_capacity(probs.len());
    let mut cum = 0.0f64;
    for (id, p) in probs {
        if !kept.is_empty() && p < min_thresh {
            break;
        }
        kept.push((id, p));
        cum += p;
        if cum >= f64::from(top_p) {
            break;
        }
    }
    let renorm: f64 = kept.iter().map(|(_, p)| *p).sum();
    *rng_state = splitmix64(*rng_state);
    let u = ((*rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut acc = 0.0f64;
    let target = u * renorm;
    for (id, p) in &kept {
        acc += *p;
        if acc >= target {
            return *id;
        }
    }
    kept.last().map_or(ids[0], |(id, _)| *id)
}
