//! Dedicated `!Sync` continuous-batching scheduler driving `rk_abi::CoreHandle`
//! (and optional `DrafterHandle`) with chunked prefill, prefix caching, and cancellation.

use crate::api::{
    EngineConfig, EngineError, FinishReason, RequestId, RequestStream, SubmitRequest, TokenEvent,
    bounded_token_channel,
};
use crate::core_cluster::CoreCluster;
use crate::dist_coordinator::CoordinatorCluster;
use crate::sampler::DEFAULT_SAMPLING_SEED;
use crate::scheduler_prefill::encode_vision_spans;
use crate::scratch::{SamplingPolicy, SpeculationLimits, StepScratchBuffers};
pub(crate) use crate::slot::{ActiveSlot, SlotPhase, WaitingRequest};
use crate::spec::{CopyIndex, PairState, VerifyLatencyCurve, Vl3Calibrator};
use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, DrafterHandle, SF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT, SfModelDesc,
    StatusCode,
};
use rk_kv::{PrefixCache, PrefixCacheConfig, VisionHashSpan};
use rk_telemetry::{MetricsRegistry, PhaseRing, TokenHasher};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Dedicated `!Send + !Sync` engine-thread scheduler.
pub struct Scheduler {
    pub(crate) cluster: CoreCluster,
    pub(crate) model_desc: SfModelDesc,
    pub(crate) metadata: Arc<CoreMetadata>,
    pub(crate) config: EngineConfig,
    pub(crate) prefix_cache: PrefixCache,
    pub(crate) metrics: Option<Arc<MetricsRegistry>>,
    pub(crate) phase_ring: PhaseRing,
    pub(crate) scratch: StepScratchBuffers,
    pub(crate) spec_limits: SpeculationLimits,
    pub(crate) sampling_policy: SamplingPolicy,
    pub(crate) pair_state: PairState,
    pub(crate) vl3: Vl3Calibrator,
    pub(crate) verify_curve: VerifyLatencyCurve,
    pub(crate) copy_indices: Vec<CopyIndex>,
    pub(crate) active: Vec<Option<ActiveSlot>>,
    pub(crate) active_count: usize,
    pub(crate) active_context_tokens: usize,
    pub(crate) waiting: VecDeque<WaitingRequest>,
    pub(crate) next_request_id: u64,
    pub(crate) core_supports_batched_prefill: bool,
    pub(crate) core_supports_logits_topk: bool,
    pub(crate) core_supports_vision: bool,
    pub(crate) drafter_emits_confidences: bool,
    pub(crate) drafter_requires_prefill_absorb: bool,
}

impl Scheduler {
    /// Construct a single-rank scheduler owning `core` (and optional `drafter`) on the engine thread.
    pub fn new(
        core: CoreHandle,
        drafter: Option<DrafterHandle>,
        config: EngineConfig,
        metrics: Option<Arc<MetricsRegistry>>,
    ) -> Result<Self, EngineError> {
        Self::new_distributed(core, drafter, None, config, metrics)
    }

    /// Construct a scheduler owning `core`, optional `drafter`, and optional multi-rank coordinator.
    pub fn new_distributed(
        core: CoreHandle,
        drafter: Option<DrafterHandle>,
        coordinator: Option<CoordinatorCluster>,
        config: EngineConfig,
        metrics: Option<Arc<MetricsRegistry>>,
    ) -> Result<Self, EngineError> {
        let cluster = CoreCluster::new(core, drafter, coordinator);
        let metadata = Arc::new(cluster.snapshot_metadata()?);
        let model_desc = metadata.model;
        let max_batch_slots = config
            .scheduler
            .max_batch_size
            .min(model_desc.max_batch_slots.max(1) as usize)
            .max(1);
        let features = metadata.features;
        let d_desc = cluster.drafter_desc();
        let spec_limits = SpeculationLimits::new(
            model_desc.max_draft_width,
            d_desc.map(|d| d.max_draft_width),
            features.in_model_mtp,
            features.recurrent_replay,
        );
        let verify_w = spec_limits.verify_max_draft_width;
        let step1_width = d_desc.map_or(verify_w.min(7), |d| d.step1_width.min(verify_w));
        let est_draft_us = d_desc.map_or(25, |d| d.est_draft_us);
        let drafter_emits_confidences =
            d_desc.is_some_and(|d| (d.drafter_flags & SF_DRAFTER_FLAG_EMITS_CONFIDENCES) != 0);
        let drafter_requires_prefill_absorb = d_desc
            .is_some_and(|d| (d.drafter_flags & SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB) != 0);

        let kv_cfg = config.prefix_cache_override.unwrap_or_else(|| {
            PrefixCacheConfig::from_model_desc(&model_desc, config.scheduler.kv_budget)
        });

        let max_enabled_w = spec_limits.max_enabled_width() as usize;
        let max_step_tokens = config
            .prefill_chunk_cold
            .max(config.prefill_chunk_mixed)
            .max(max_batch_slots * (max_enabled_w + 1));
        let top_k = config.sampling_top_k.clamp(1, model_desc.vocab_size.max(1));
        let sampling_policy = SamplingPolicy { top_k };

        let mut copy_indices = Vec::with_capacity(max_batch_slots);
        let mut active = Vec::with_capacity(max_batch_slots);
        for _ in 0..max_batch_slots {
            copy_indices.push(CopyIndex::with_capacity(config.copy_history_len));
            active.push(None);
        }

        let phase_ring = PhaseRing::with_capacity(config.phase_ring_capacity);

        Ok(Self {
            cluster,
            model_desc,
            metadata,
            config: EngineConfig {
                sampling_top_k: top_k,
                ..config
            },
            prefix_cache: PrefixCache::new(kv_cfg),
            metrics,
            phase_ring,
            scratch: StepScratchBuffers::new(
                max_batch_slots,
                max_step_tokens,
                max_enabled_w,
                top_k as usize,
            ),
            spec_limits,
            sampling_policy,
            pair_state: PairState::new(verify_w.max(1), step1_width.max(1), est_draft_us),
            vl3: Vl3Calibrator::new(),
            verify_curve: VerifyLatencyCurve::new(100.0),
            copy_indices,
            active,
            active_count: 0,
            active_context_tokens: 0,
            waiting: VecDeque::new(),
            next_request_id: 1,
            core_supports_batched_prefill: features.batched_prefill,
            core_supports_logits_topk: features.logits_topk,
            core_supports_vision: features.vision_encode,
            drafter_emits_confidences,
            drafter_requires_prefill_absorb,
        })
    }

    #[must_use]
    pub fn metadata(&self) -> &Arc<CoreMetadata> {
        &self.metadata
    }

    #[must_use]
    pub fn prefix_cache(&self) -> &PrefixCache {
        &self.prefix_cache
    }

    #[must_use]
    pub fn phase_ring(&self) -> &PhaseRing {
        &self.phase_ring
    }

    #[must_use]
    pub fn pair_state(&self) -> PairState {
        self.pair_state
    }

    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.active_count > 0 || !self.waiting.is_empty()
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Return the `RequestId`s currently occupying active scheduler slots.
    #[must_use]
    pub fn active_request_ids(&self) -> Vec<RequestId> {
        self.active
            .iter()
            .filter_map(|s| s.as_ref().map(|a| a.request_id))
            .collect()
    }

    #[must_use]
    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn core_slot_stats(&self) -> Result<rk_abi::SfSlotStats, AbiError> {
        self.cluster.slot_stats()
    }

    /// Validate and enqueue a request, returning a `RequestStream` for token events and cancel.
    pub fn submit(&mut self, req: SubmitRequest) -> Result<RequestStream, EngineError> {
        if req.prompt_tokens.is_empty() {
            return Err(EngineError::InvalidRequest(
                "prompt_tokens must not be empty".to_string(),
            ));
        }
        if req.sampling.max_tokens == 0 {
            return Err(EngineError::InvalidRequest(
                "max_tokens must be >= 1".to_string(),
            ));
        }
        let max_ctx = self
            .config
            .scheduler
            .max_context_tokens
            .min(self.model_desc.max_seq_len as usize);
        if req.prompt_tokens.len() > max_ctx {
            return Err(EngineError::InvalidRequest(format!(
                "prompt length {} exceeds max_context_tokens {}",
                req.prompt_tokens.len(),
                max_ctx
            )));
        }
        if req.sampling.temperature > 0.0 && !self.core_supports_logits_topk {
            return Err(EngineError::InvalidRequest(
                "stochastic sampling requires SF_CORE_CAP_LOGITS_TOPK".to_string(),
            ));
        }
        if !req.vision_inputs.is_empty() && !self.core_supports_vision {
            return Err(EngineError::InvalidRequest(
                "vision inputs require SF_CORE_CAP_VISION_ENCODE".to_string(),
            ));
        }

        let request_id = RequestId(self.next_request_id);
        self.next_request_id += 1;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let cap = self
            .config
            .token_channel_capacity
            .max(req.sampling.max_tokens as usize + 4);
        let (tx, rx) = bounded_token_channel(cap);

        if let Some(m) = &self.metrics {
            m.requests_total.fetch_add(1, Ordering::Relaxed);
            m.prompt_tokens_total
                .fetch_add(req.prompt_tokens.len() as u64, Ordering::Relaxed);
        }

        self.waiting.push_back(WaitingRequest {
            request_id,
            req,
            cancel_flag: Arc::clone(&cancel_flag),
            stop_flag: Arc::clone(&stop_flag),
            tx,
            submitted_at: Instant::now(),
        });
        self.sync_load_gauges();
        Ok(RequestStream::new(request_id, cancel_flag, stop_flag, rx))
    }

    /// Execute one scheduler tick (cancellation -> admission -> prefill chunk -> decode/verify step).
    ///
    /// Returns `true` if work was performed or remains pending. In steady-state decode/verify
    /// (no admission or completion), this performs zero heap allocations.
    pub fn tick(&mut self) -> Result<bool, EngineError> {
        self.drain_cancellations()?;
        if !self.waiting.is_empty() {
            self.admit_waiting()?;
        }
        if self.active_count == 0 {
            self.sync_load_gauges();
            return Ok(!self.waiting.is_empty());
        }

        let has_prefill = self
            .active
            .iter()
            .any(|s| s.as_ref().is_some_and(|a| a.phase == SlotPhase::Prefill));
        if has_prefill {
            self.run_prefill_step()?;
        }

        let has_decode = self
            .active
            .iter()
            .any(|s| s.as_ref().is_some_and(|a| a.phase == SlotPhase::Decode));
        if has_decode {
            self.run_decode_step()?;
        }

        self.sync_load_gauges();
        Ok(self.has_pending_work())
    }

    /// Release all active and cached core slots cleanly prior to dropping `Scheduler`.
    pub fn shutdown(&mut self) -> Result<(), AbiError> {
        let res = self.shutdown_slots_only();
        self.cluster.shutdown_cluster();
        res
    }

    /// Release all active/cached slots while preserving the connected follower cluster for reload.
    pub(crate) fn shutdown_keep_cluster(&mut self) -> Option<CoordinatorCluster> {
        let _ = self.shutdown_slots_only();
        self.cluster.take_coordinator()
    }

    fn shutdown_slots_only(&mut self) -> Result<(), AbiError> {
        for idx in 0..self.active.len() {
            if let Some(mut slot) = self.active[idx].take() {
                self.cluster.release_vision_spans(&mut slot.vision_spans);
                if slot.in_verify {
                    let _ = self.cluster.slot_rollback(slot.core_slot_id);
                }
                let _ = self.cluster.slot_free(slot.core_slot_id);
                let _ = self.cluster.draft_reset_slot(slot.core_slot_id);
                self.active_count = self.active_count.saturating_sub(1);
                self.active_context_tokens = self
                    .active_context_tokens
                    .saturating_sub(slot.prompt_tokens.len());
            }
        }
        self.waiting.clear();
        self.prefix_cache.clear_exec(&mut self.cluster)?;
        self.sync_load_gauges();
        Ok(())
    }

    pub(crate) fn sync_load_gauges(&self) {
        if let Some(m) = &self.metrics {
            m.load.set_running(self.active_count as u64);
            m.load.set_waiting(self.waiting.len() as u64);
            m.active_slots.store(
                (self.active_count + self.prefix_cache.len()) as u64,
                Ordering::Relaxed,
            );
        }
    }

    fn send_empty_finish(
        tx: &std::sync::mpsc::SyncSender<TokenEvent>,
        on_event: Option<&crate::api::EventNotifier>,
        reason: FinishReason,
        prompt_tokens: u32,
    ) {
        let _ = tx.try_send(TokenEvent::Finished {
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
        if let Some(n) = on_event {
            n.notify();
        }
    }

    fn drain_cancellations(&mut self) -> Result<(), EngineError> {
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
                Self::send_empty_finish(
                    &w.tx,
                    w.req.on_event.as_ref(),
                    reason,
                    w.req.prompt_tokens.len() as u32,
                );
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
        let _ = waiting.tx.try_send(TokenEvent::Error(msg));
        if let Some(n) = &waiting.req.on_event {
            n.notify();
        }
    }

    fn admit_waiting(&mut self) -> Result<(), EngineError> {
        let max_batch = self.active.len();
        let max_ctx = self.config.scheduler.max_context_tokens;

        while self.active_count < max_batch {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let prompt_len = front.req.prompt_tokens.len();
            if self.active_count > 0 && self.active_context_tokens + prompt_len > max_ctx {
                break;
            }

            let Some(free_idx) = self.active.iter().position(Option::is_none) else {
                break;
            };
            let waiting = self.waiting.pop_front().expect("checked front");
            let stopped = waiting.stop_flag.load(Ordering::Acquire);
            let cancelled = !stopped && waiting.cancel_flag.load(Ordering::Acquire);
            if stopped || cancelled {
                let reason = if stopped {
                    FinishReason::Stop
                } else {
                    FinishReason::Cancelled
                };
                Self::send_empty_finish(
                    &waiting.tx,
                    waiting.req.on_event.as_ref(),
                    reason,
                    prompt_len as u32,
                );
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
                        return Err(err.into());
                    }
                }
            } else {
                None
            };

            let (core_slot_id, matched_tokens, exact_first_token, had_prefix_hit) =
                if let Some(hit) = prefix_hit {
                    (
                        hit.dst_slot_id,
                        hit.matched_tokens,
                        hit.first_greedy_token,
                        true,
                    )
                } else {
                    match self
                        .prefix_cache
                        .alloc_slot_with_eviction_exec(&mut self.cluster, self.metrics.as_deref())
                    {
                        Ok(slot_id) => (slot_id, 0usize, None, false),
                        Err(AbiError::Status {
                            code: StatusCode::NoFreeSlots,
                            ..
                        }) => {
                            self.waiting.push_front(waiting);
                            break;
                        }
                        Err(err) => {
                            Self::send_waiting_err(&waiting, err.to_string());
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
                    let _ = self.cluster.slot_free(core_slot_id);
                    let _ = self.cluster.draft_reset_slot(core_slot_id);
                    Self::send_waiting_err(&waiting, err.to_string());
                    if let Some(m) = &self.metrics {
                        m.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
            };

            let drafter_lacks_clone = self
                .cluster
                .drafter_desc()
                .is_some_and(|d| (d.drafter_flags & SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT) == 0);
            let allow_speculation =
                waiting.req.allow_speculation && !(had_prefix_hit && drafter_lacks_clone);

            let seed = waiting.req.sampling.seed.unwrap_or(DEFAULT_SAMPLING_SEED);
            let mut slot = waiting.into_active_slot(
                core_slot_id,
                vision_hashes,
                vision_spans,
                matched_tokens,
                allow_speculation,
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
