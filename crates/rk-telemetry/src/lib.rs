//! Lock-free counters, histograms, SHA-256 token hasher, phase ring, and `/v1/load` telemetry.

pub mod histogram;
pub mod phase_ring;
pub mod sha256;

pub use histogram::{
    HISTOGRAM_BUCKETS, HOST_OVERHEAD_US_BOUNDS, LatencyHistogram, STEP_DURATION_US_BOUNDS,
    TTFT_MS_BOUNDS,
};
pub use phase_ring::{MAX_PHASES_PER_STEP, PhaseRecord, PhaseRing};
pub use sha256::{Sha256, TokenHashDigest, TokenHasher};

use rk_abi::{SF_STEP_DECODE, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY};
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot of active request counts returned by `/v1/load`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoadSnapshot {
    pub running: u64,
    pub waiting: u64,
    pub chat_completions_active: u64,
    pub completions_active: u64,
}

impl LoadSnapshot {
    /// Serialize directly to the `/v1/load` JSON schema consumed by `testkit/`.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"running\":{},\"waiting\":{},\"http_active\":{{\"chat_completions\":{},\"completions\":{}}}}}",
            self.running, self.waiting, self.chat_completions_active, self.completions_active
        )
    }
}

/// Lock-free atomic backing for `LoadSnapshot`.
#[derive(Debug)]
pub struct LoadTracker {
    running: AtomicU64,
    waiting: AtomicU64,
    chat_completions_active: AtomicU64,
    completions_active: AtomicU64,
    ingress_preparing: AtomicU64,
}

impl Default for LoadTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl LoadTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            chat_completions_active: AtomicU64::new(0),
            completions_active: AtomicU64::new(0),
            ingress_preparing: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn set_running(&self, n: u64) {
        self.running.store(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_waiting(&self, n: u64) {
        self.waiting.store(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_chat_active(&self) {
        self.chat_completions_active.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn dec_chat_active(&self) {
        dec_saturating(&self.chat_completions_active);
    }

    #[inline]
    pub fn inc_completions_active(&self) {
        self.completions_active.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn dec_completions_active(&self) {
        dec_saturating(&self.completions_active);
    }

    #[inline]
    pub fn inc_ingress_preparing(&self) {
        self.ingress_preparing.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn dec_ingress_preparing(&self) {
        dec_saturating_acq_rel(&self.ingress_preparing);
    }

    #[inline]
    #[must_use]
    pub fn ingress_preparing(&self) -> u64 {
        self.ingress_preparing.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn snapshot(&self) -> LoadSnapshot {
        LoadSnapshot {
            running: self.running.load(Ordering::Relaxed),
            waiting: self.waiting.load(Ordering::Relaxed),
            chat_completions_active: self.chat_completions_active.load(Ordering::Relaxed),
            completions_active: self.completions_active.load(Ordering::Relaxed),
        }
    }
}

#[inline]
fn dec_saturating(counter: &AtomicU64) {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

#[inline]
fn dec_saturating_acq_rel(counter: &AtomicU64) {
    let mut cur = counter.load(Ordering::Acquire);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

/// Process-wide lock-free atomic telemetry registry rendered on `/metrics` and `/v1/load`.
///
/// Preserves the canonical five `rk:` series verbatim and extends them additively.
#[derive(Debug)]
pub struct MetricsRegistry {
    // Original five canonical series (exact names preserved).
    // `speculative_draft_*` measure strictly verified draft proposals (`VERIFY_REPLAY`).
    pub client_disconnections_total: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub prefix_cache_cached_tokens_total: AtomicU64,
    pub speculative_draft_accepted_total: AtomicU64,
    pub speculative_draft_tokens_total: AtomicU64,

    // Additive verified-draft delivery & native in-model MTP capacity/bonus counters.
    pub speculative_draft_delivered_total: AtomicU64,
    pub speculative_mtp_capacity_tokens_total: AtomicU64,
    pub speculative_mtp_bonus_emitted_total: AtomicU64,
    pub speculative_mtp_bonus_delivered_total: AtomicU64,
    pub speculative_mtp_steps_total: AtomicU64,

    // Additive request & token counters.
    pub requests_total: AtomicU64,
    pub requests_completed_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub prompt_tokens_cached_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,

    // Additive prefix-cache lifecycle counters.
    pub prefix_cache_misses_total: AtomicU64,
    pub prefix_cache_evictions_total: AtomicU64,
    pub prefix_cache_spills_total: AtomicU64,
    pub prefix_cache_restores_total: AtomicU64,

    // Additive scheduler & ABI step counters/gauges.
    pub step_batches_total: AtomicU64,
    pub step_prefill_batches_total: AtomicU64,
    pub step_decode_batches_total: AtomicU64,
    pub step_verify_batches_total: AtomicU64,
    pub step_graphs_replayed_total: AtomicU64,
    pub step_kernel_launches_total: AtomicU64,
    pub kv_pages_used: AtomicU64,
    pub active_slots: AtomicU64,

    // Live concurrency tracker & lock-free latency histograms.
    pub load: LoadTracker,
    pub step_host_overhead_us: LatencyHistogram,
    pub step_duration_us: LatencyHistogram,
    pub ttft_ms: LatencyHistogram,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    /// Create a zeroed registry with zero heap allocations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            client_disconnections_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            prefix_cache_cached_tokens_total: AtomicU64::new(0),
            speculative_draft_accepted_total: AtomicU64::new(0),
            speculative_draft_tokens_total: AtomicU64::new(0),
            speculative_draft_delivered_total: AtomicU64::new(0),
            speculative_mtp_capacity_tokens_total: AtomicU64::new(0),
            speculative_mtp_bonus_emitted_total: AtomicU64::new(0),
            speculative_mtp_bonus_delivered_total: AtomicU64::new(0),
            speculative_mtp_steps_total: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            requests_completed_total: AtomicU64::new(0),
            requests_failed_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            prompt_tokens_cached_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            prefix_cache_misses_total: AtomicU64::new(0),
            prefix_cache_evictions_total: AtomicU64::new(0),
            prefix_cache_spills_total: AtomicU64::new(0),
            prefix_cache_restores_total: AtomicU64::new(0),
            step_batches_total: AtomicU64::new(0),
            step_prefill_batches_total: AtomicU64::new(0),
            step_decode_batches_total: AtomicU64::new(0),
            step_verify_batches_total: AtomicU64::new(0),
            step_graphs_replayed_total: AtomicU64::new(0),
            step_kernel_launches_total: AtomicU64::new(0),
            kv_pages_used: AtomicU64::new(0),
            active_slots: AtomicU64::new(0),
            load: LoadTracker::new(),
            step_host_overhead_us: LatencyHistogram::new(HOST_OVERHEAD_US_BOUNDS),
            step_duration_us: LatencyHistogram::new(STEP_DURATION_US_BOUNDS),
            ttft_ms: LatencyHistogram::new(TTFT_MS_BOUNDS),
        }
    }

    #[inline]
    pub fn record_prefix_hit(&self, cached_tokens: u64) {
        self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
        self.prefix_cache_cached_tokens_total
            .fetch_add(cached_tokens, Ordering::Relaxed);
        self.prompt_tokens_cached_total
            .fetch_add(cached_tokens, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_prefix_miss(&self) {
        self.prefix_cache_misses_total
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_prefix_eviction(&self) {
        self.prefix_cache_evictions_total
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_prefix_spill(&self) {
        self.prefix_cache_spills_total
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_prefix_restore(&self) {
        self.prefix_cache_restores_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record measured draft proposals, verified accepted drafts, and caller-delivered drafts
    /// for one `SF_STEP_VERIFY_REPLAY` slot-step.
    #[inline]
    pub fn record_speculative_verify(&self, drafted: u64, accepted: u64, delivered: u64) {
        if drafted > 0 {
            self.speculative_draft_tokens_total
                .fetch_add(drafted, Ordering::Relaxed);
        }
        if accepted > 0 {
            self.speculative_draft_accepted_total
                .fetch_add(accepted, Ordering::Relaxed);
        }
        if delivered > 0 {
            self.speculative_draft_delivered_total
                .fetch_add(delivered, Ordering::Relaxed);
        }
    }

    /// Shorthand for `record_speculative_verify(drafted, accepted, accepted)`.
    #[inline]
    pub fn record_speculative(&self, drafted: u64, accepted: u64) {
        self.record_speculative_verify(drafted, accepted, accepted);
    }

    /// Record one native in-model `USE_MTP` slot-step separately from measured draft proposals.
    ///
    /// `capacity_upper_bound` is the advertised `mtp_max_draft_width` upper bound (not a measured
    /// internal draft proposal count), while `bonus_emitted` and `bonus_delivered` track bonus
    /// tokens produced by the core and delivered to the caller respectively.
    #[inline]
    pub fn record_native_mtp(
        &self,
        capacity_upper_bound: u64,
        bonus_emitted: u64,
        bonus_delivered: u64,
    ) {
        self.speculative_mtp_steps_total
            .fetch_add(1, Ordering::Relaxed);
        if capacity_upper_bound > 0 {
            self.speculative_mtp_capacity_tokens_total
                .fetch_add(capacity_upper_bound, Ordering::Relaxed);
        }
        if bonus_emitted > 0 {
            self.speculative_mtp_bonus_emitted_total
                .fetch_add(bonus_emitted, Ordering::Relaxed);
        }
        if bonus_delivered > 0 {
            self.speculative_mtp_bonus_delivered_total
                .fetch_add(bonus_delivered, Ordering::Relaxed);
        }
    }

    /// Measured draft acceptance rate (`accepted / drafted`) across `VERIFY_REPLAY` steps.
    ///
    /// Returns `None` when no measured draft proposals occurred (including pure native MTP runs,
    /// where internal proposal count is unobserved by the v1.0 ABI).
    #[must_use]
    pub fn measured_draft_acceptance_rate(&self) -> Option<f64> {
        let drafted = self.speculative_draft_tokens_total.load(Ordering::Relaxed);
        if drafted == 0 {
            return None;
        }
        let accepted = self
            .speculative_draft_accepted_total
            .load(Ordering::Relaxed);
        Some((accepted as f64) / (drafted as f64))
    }

    #[inline]
    pub fn record_disconnect(&self) {
        self.client_disconnections_total
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_step(
        &self,
        mode: u32,
        host_overhead_us: u64,
        step_duration_us: u64,
        graphs_replayed: u64,
        total_launches: u64,
        kv_pages_used: u64,
    ) {
        self.step_batches_total.fetch_add(1, Ordering::Relaxed);
        match mode {
            SF_STEP_PREFILL => {
                self.step_prefill_batches_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            SF_STEP_DECODE => {
                self.step_decode_batches_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            SF_STEP_VERIFY_REPLAY => {
                self.step_verify_batches_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        if graphs_replayed > 0 {
            self.step_graphs_replayed_total
                .fetch_add(graphs_replayed, Ordering::Relaxed);
        }
        if total_launches > 0 {
            self.step_kernel_launches_total
                .fetch_add(total_launches, Ordering::Relaxed);
        }
        self.kv_pages_used.store(kv_pages_used, Ordering::Relaxed);
        self.step_host_overhead_us.observe(host_overhead_us);
        self.step_duration_us.observe(step_duration_us);
    }

    /// Snapshot live concurrency counters for `/v1/load`.
    #[must_use]
    pub fn load_snapshot(&self) -> LoadSnapshot {
        self.load.snapshot()
    }

    /// Render counters, gauges, and histograms in Prometheus text exposition format (`rk:` prefix).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let load = self.load.snapshot();
        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "rk:client_disconnections_total {}\n\
             rk:prefix_cache_hits_total {}\n\
             rk:prefix_cache_cached_tokens_total {}\n\
             rk:speculative_draft_accepted_total {}\n\
             rk:speculative_draft_tokens_total {}\n\
             rk:speculative_draft_delivered_total {}\n\
             rk:speculative_mtp_capacity_tokens_total {}\n\
             rk:speculative_mtp_bonus_emitted_total {}\n\
             rk:speculative_mtp_bonus_delivered_total {}\n\
             rk:speculative_mtp_steps_total {}\n\
             rk:requests_total {}\n\
             rk:requests_completed_total {}\n\
             rk:requests_failed_total {}\n\
             rk:prompt_tokens_total {}\n\
             rk:prompt_tokens_cached_total {}\n\
             rk:tokens_generated_total {}\n\
             rk:prefix_cache_misses_total {}\n\
             rk:prefix_cache_evictions_total {}\n\
             rk:prefix_cache_spills_total {}\n\
             rk:prefix_cache_restores_total {}\n\
             rk:step_batches_total {}\n\
             rk:step_prefill_batches_total {}\n\
             rk:step_decode_batches_total {}\n\
             rk:step_verify_batches_total {}\n\
             rk:step_graphs_replayed_total {}\n\
             rk:step_kernel_launches_total {}\n\
             rk:kv_pages_used {}\n\
             rk:active_slots {}\n\
             rk:load_running {}\n\
             rk:load_waiting {}\n\
             rk:step_host_overhead_us {}",
            self.client_disconnections_total.load(Ordering::Relaxed),
            self.prefix_cache_hits_total.load(Ordering::Relaxed),
            self.prefix_cache_cached_tokens_total
                .load(Ordering::Relaxed),
            self.speculative_draft_accepted_total
                .load(Ordering::Relaxed),
            self.speculative_draft_tokens_total.load(Ordering::Relaxed),
            self.speculative_draft_delivered_total
                .load(Ordering::Relaxed),
            self.speculative_mtp_capacity_tokens_total
                .load(Ordering::Relaxed),
            self.speculative_mtp_bonus_emitted_total
                .load(Ordering::Relaxed),
            self.speculative_mtp_bonus_delivered_total
                .load(Ordering::Relaxed),
            self.speculative_mtp_steps_total.load(Ordering::Relaxed),
            self.requests_total.load(Ordering::Relaxed),
            self.requests_completed_total.load(Ordering::Relaxed),
            self.requests_failed_total.load(Ordering::Relaxed),
            self.prompt_tokens_total.load(Ordering::Relaxed),
            self.prompt_tokens_cached_total.load(Ordering::Relaxed),
            self.tokens_generated_total.load(Ordering::Relaxed),
            self.prefix_cache_misses_total.load(Ordering::Relaxed),
            self.prefix_cache_evictions_total.load(Ordering::Relaxed),
            self.prefix_cache_spills_total.load(Ordering::Relaxed),
            self.prefix_cache_restores_total.load(Ordering::Relaxed),
            self.step_batches_total.load(Ordering::Relaxed),
            self.step_prefill_batches_total.load(Ordering::Relaxed),
            self.step_decode_batches_total.load(Ordering::Relaxed),
            self.step_verify_batches_total.load(Ordering::Relaxed),
            self.step_graphs_replayed_total.load(Ordering::Relaxed),
            self.step_kernel_launches_total.load(Ordering::Relaxed),
            self.kv_pages_used.load(Ordering::Relaxed),
            self.active_slots.load(Ordering::Relaxed),
            load.running,
            load.waiting,
            self.step_host_overhead_us.last(),
        );
        self.step_host_overhead_us
            .render_prometheus("rk:step_host_overhead_us", &mut out);
        self.step_duration_us
            .render_prometheus("rk:step_duration_us", &mut out);
        self.ttft_ms.render_prometheus("rk:ttft_ms", &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_expected_prometheus_series() {
        let reg = MetricsRegistry::new();
        reg.prefix_cache_hits_total.fetch_add(3, Ordering::Relaxed);
        reg.prefix_cache_cached_tokens_total
            .fetch_add(4096, Ordering::Relaxed);
        reg.record_speculative_verify(10, 7, 5);
        reg.record_native_mtp(14, 3, 2);
        reg.record_step(SF_STEP_DECODE, 2, 120, 1, 1, 8);
        reg.load.set_running(2);
        reg.load.set_waiting(1);
        reg.load.inc_chat_active();

        assert_eq!(reg.measured_draft_acceptance_rate(), Some(0.7));
        let mtp_only = MetricsRegistry::new();
        mtp_only.record_native_mtp(14, 3, 3);
        assert_eq!(mtp_only.measured_draft_acceptance_rate(), None);

        let text = reg.render_prometheus();
        assert!(text.contains("rk:prefix_cache_hits_total 3\n"));
        assert!(text.contains("rk:prefix_cache_cached_tokens_total 4096\n"));
        assert!(text.contains("rk:client_disconnections_total 0\n"));
        assert!(text.contains("rk:speculative_draft_accepted_total 7\n"));
        assert!(text.contains("rk:speculative_draft_tokens_total 10\n"));
        assert!(text.contains("rk:speculative_draft_delivered_total 5\n"));
        assert!(text.contains("rk:speculative_mtp_capacity_tokens_total 14\n"));
        assert!(text.contains("rk:speculative_mtp_bonus_emitted_total 3\n"));
        assert!(text.contains("rk:speculative_mtp_bonus_delivered_total 2\n"));
        assert!(text.contains("rk:speculative_mtp_steps_total 1\n"));
        assert!(text.contains("rk:step_decode_batches_total 1\n"));
        assert!(text.contains("rk:step_host_overhead_us_count 1\n"));
        assert!(text.contains("rk:load_running 2\n"));
        assert_eq!(
            reg.load_snapshot().to_json(),
            r#"{"running":2,"waiting":1,"http_active":{"chat_completions":1,"completions":0}}"#
        );
    }
}
