//! Dedicated `!Sync` continuous-batching scheduler driving `rk_abi::CoreHandle`
//! (and optional `DrafterHandle`) with chunked prefill, prefix caching, and cancellation.

use crate::api::{
    EngineConfig, EngineError, RequestId, RequestStream, SubmitRequest, bounded_token_channel,
};
use crate::core_cluster::CoreCluster;
use crate::dist_coordinator::CoordinatorCluster;
use crate::health::EngineHealthTracker;
use crate::policy::{DefaultSchedulerPolicy, SchedulerPolicy};
use crate::scratch::{SamplingPolicy, SpeculationLimits, StepScratchBuffers};
pub(crate) use crate::slot::{
    ActiveSlot, DrainingStream, FlushState, NotifyingSender, SlotPhase, WaitingRequest,
};
use crate::spec::{CopyIndex, PairState, VerifyLatencyCurve, Vl3Calibrator};
use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, DrafterHandle, SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB,
    SF_DRAFTER_FLAG_EMITS_CONFIDENCES, SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SfModelDesc,
    StepTelemetryView,
};
use rk_kv::{PrefixCache, PrefixCacheConfig};
use rk_telemetry::{MetricsRegistry, PhaseRing};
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
    pub(crate) policy: Arc<dyn SchedulerPolicy>,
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
    pub(crate) draining: Vec<DrainingStream>,
    pub(crate) next_request_id: u64,
    pub(crate) core_supports_batched_prefill: bool,
    pub(crate) core_supports_deterministic: bool,
    pub(crate) core_supports_logits_topk: bool,
    pub(crate) core_supports_sampled_step: bool,
    pub(crate) core_supports_vision: bool,
    pub(crate) drafter_emits_confidences: bool,
    pub(crate) drafter_requires_prefill_absorb: bool,
    pub(crate) drafter_supports_batched_prefill_absorb: bool,
    pub(crate) core_max_verify_tokens: Option<usize>,
    pub(crate) core_max_logit_rows: Option<usize>,
    pub(crate) core_max_prefill_tokens: Option<usize>,
    pub(crate) generation: u64,
    pub(crate) physical_slot_state_uncertain: Option<String>,
    pub(crate) health: Option<Arc<EngineHealthTracker>>,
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
        let drafter_supports_batched_prefill_absorb =
            d_desc.is_some_and(|d| (d.drafter_flags & SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB) != 0);
        let core_max_verify_tokens = features.max_verify_tokens.map(|v| v as usize);
        let core_max_logit_rows = features.max_logit_rows.map(|v| v as usize);
        let core_max_prefill_tokens = features.max_prefill_tokens.map(|v| v as usize);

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
        let policy = config
            .scheduler_policy
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultSchedulerPolicy));
        let prefix_cache = match config.kv_spill_store.clone() {
            Some(store) => PrefixCache::with_spill_store(kv_cfg, store),
            None => PrefixCache::new(kv_cfg),
        };

        Ok(Self {
            cluster,
            model_desc,
            metadata,
            config: EngineConfig {
                sampling_top_k: top_k,
                ..config
            },
            policy,
            prefix_cache,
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
            draining: Vec::new(),
            next_request_id: 1,
            core_supports_batched_prefill: features.batched_prefill,
            core_supports_deterministic: features.deterministic,
            core_supports_logits_topk: features.logits_topk,
            core_supports_sampled_step: features.sampled_step,
            core_supports_vision: features.vision_encode,
            drafter_emits_confidences,
            drafter_requires_prefill_absorb,
            drafter_supports_batched_prefill_absorb,
            core_max_verify_tokens,
            core_max_logit_rows,
            core_max_prefill_tokens,
            generation: 0,
            physical_slot_state_uncertain: None,
            health: None,
        })
    }

    #[inline]
    pub(crate) const fn deterministic_step_flag(&self) -> u32 {
        if self.core_supports_deterministic {
            rk_abi::SF_STEP_FLAG_DETERMINISTIC
        } else {
            0
        }
    }

    #[inline]
    pub(crate) fn verify_row_budget(&self, n: usize) -> usize {
        let mut budget = self.scratch.max_step_tokens;
        if n > 1 {
            budget = budget.min(256);
        }
        if let Some(lim) = self.core_max_verify_tokens {
            budget = budget.min(lim.max(1));
        }
        if let Some(lim) = self.core_max_logit_rows {
            budget = budget.min(lim.max(1));
        }
        budget.max(1)
    }

    #[inline]
    pub(crate) fn prefill_token_budget(&self) -> usize {
        let mut budget = self.scratch.max_step_tokens;
        if let Some(lim) = self.core_max_prefill_tokens {
            budget = budget.min(lim.max(1));
        }
        budget.max(1)
    }

    #[inline]
    pub(crate) fn decode_slot_budget(&self, total: usize) -> usize {
        self.core_max_logit_rows
            .map_or(total, |lim| total.min(lim.max(1)))
            .max(1)
    }

    pub(crate) fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }

    pub(crate) fn set_health_tracker(&mut self, health: Arc<EngineHealthTracker>) {
        self.health = Some(health);
    }

    #[must_use]
    pub fn unhealthy_reason(&self) -> Option<&str> {
        if let Some(reason) = self.physical_slot_state_uncertain.as_deref() {
            return Some(reason);
        }
        self.cluster.poisoned_reason()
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

    pub(crate) fn mark_slot_free_uncertain(&mut self, slot_id: u32, err: &AbiError) -> String {
        let msg = format!("slot {slot_id} free failed: {err}");
        if self.physical_slot_state_uncertain.is_none() {
            self.physical_slot_state_uncertain = Some(msg.clone());
        }
        if let Some(h) = &self.health {
            h.set_unavailable(msg.clone());
        }
        msg
    }

    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.active_count > 0 || !self.waiting.is_empty() || !self.draining.is_empty()
    }

    /// Returns `true` when at least one request can make forward progress immediately without
    /// waiting on a backpressured consumer channel to drain.
    #[must_use]
    pub fn has_runnable_work(&self) -> bool {
        if !self.waiting.is_empty() && self.active_count < self.active.len() {
            return true;
        }
        if self
            .waiting
            .iter()
            .any(|w| w.cancel_flag.load(Ordering::Acquire) || w.stop_flag.load(Ordering::Acquire))
        {
            return true;
        }
        self.active.iter().any(|s| {
            s.as_ref().is_some_and(|a| {
                !a.sender.is_backpressured()
                    || a.cancel_flag.load(Ordering::Acquire)
                    || a.stop_flag.load(Ordering::Acquire)
            })
        })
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
    pub fn submit(&mut self, mut req: SubmitRequest) -> Result<RequestStream, EngineError> {
        if let Some(reason) = self.unhealthy_reason() {
            return Err(EngineError::Unavailable(reason.to_string()));
        }
        if let Some(expected) = req.expected_generation
            && expected != self.generation
        {
            return Err(EngineError::Unavailable(format!(
                "stale model generation {expected} (current {})",
                self.generation
            )));
        }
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
        let max_pending = self.config.max_pending_requests.max(1);
        if self.waiting.len() >= max_pending {
            return Err(EngineError::Overloaded(format!(
                "request queue full (max_pending_requests={max_pending})"
            )));
        }

        let request_id = RequestId(self.next_request_id);
        self.next_request_id += 1;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let remaining_ctx = max_ctx
            .saturating_sub(req.prompt_tokens.len())
            .saturating_add(1);
        let cap = self
            .config
            .token_channel_capacity
            .min(remaining_ctx.saturating_add(4))
            .max(8);
        let (tx, rx) = bounded_token_channel(cap);
        let sender = NotifyingSender::new(tx, req.on_event.take());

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
            sender,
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
        self.drain_backpressure()?;
        if !self.waiting.is_empty() {
            self.admit_waiting()?;
        }
        if self.active_count == 0 {
            self.sync_load_gauges();
            return Ok(self.has_pending_work());
        }

        let has_prefill = self.active.iter().any(|s| {
            s.as_ref()
                .is_some_and(|a| a.phase == SlotPhase::Prefill && !a.sender.is_backpressured())
        });
        if has_prefill {
            self.run_prefill_step()?;
        }

        let has_decode = self.active.iter().any(|s| {
            s.as_ref()
                .is_some_and(|a| a.phase == SlotPhase::Decode && !a.sender.is_backpressured())
        });
        if has_decode {
            self.run_decode_step()?;
        }

        self.sync_load_gauges();
        Ok(self.has_pending_work())
    }

    fn drain_backpressure(&mut self) -> Result<(), EngineError> {
        if !self.draining.is_empty() {
            let mut i = 0;
            while i < self.draining.len() {
                let cancelled = self.draining[i].cancel_flag.load(Ordering::Acquire);
                let keep = !cancelled
                    && matches!(
                        self.draining[i].sender.try_flush(),
                        FlushState::Backpressured
                    );
                if keep {
                    i += 1;
                } else {
                    self.draining.swap_remove(i);
                }
            }
        }
        for idx in 0..self.active.len() {
            let disconnected = match self.active[idx].as_mut() {
                Some(slot) if slot.sender.is_backpressured() => {
                    matches!(slot.sender.try_flush(), FlushState::Disconnected)
                }
                _ => false,
            };
            if disconnected {
                self.finish_slot(idx, crate::api::FinishReason::Cancelled)?;
                if let Some(m) = &self.metrics {
                    m.record_disconnect();
                }
            }
        }
        Ok(())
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
        let mut first_err: Option<AbiError> = None;
        for idx in 0..self.active.len() {
            if let Some(mut slot) = self.active[idx].take() {
                self.active_count = self.active_count.saturating_sub(1);
                self.active_context_tokens = self
                    .active_context_tokens
                    .saturating_sub(slot.prompt_tokens.len());
                slot.sender
                    .try_send_error("engine shutting down".to_string());
                self.cluster.release_vision_spans(&mut slot.vision_spans);
                if slot.in_verify {
                    let _ = self.cluster.slot_rollback(slot.core_slot_id);
                }
                if let Err(err) = self.cluster.slot_free(slot.core_slot_id)
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
                let _ = self.cluster.draft_reset_slot(slot.core_slot_id);
            }
        }
        while let Some(w) = self.waiting.pop_front() {
            w.sender.try_send_error("engine shutting down".to_string());
        }
        self.draining.clear();
        if let Err(err) = self.prefix_cache.clear_exec(&mut self.cluster)
            && first_err.is_none()
        {
            first_err = Some(err);
        }
        self.sync_load_gauges();
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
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
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn record_step_telemetry_parts(
    phase_ring: &mut PhaseRing,
    metrics: Option<&MetricsRegistry>,
    capture_phase: bool,
    mode: u32,
    num_slots: u32,
    total_tokens: u32,
    caller_total_ns: u64,
    tel: &StepTelemetryView<'_>,
) {
    if capture_phase {
        phase_ring.record_step(mode, num_slots, total_tokens, caller_total_ns, tel);
    }
    if let Some(m) = metrics {
        let host_us = tel.core_host_ns / 1_000;
        let total_us = caller_total_ns / 1_000;
        m.record_step(
            mode,
            host_us,
            total_us,
            u64::from(tel.graphs_replayed),
            u64::from(tel.total_launches),
            u64::from(tel.kv_pages_used),
        );
    }
}
