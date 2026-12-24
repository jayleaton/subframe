//! Lock-free counters for Prometheus `/metrics` (`rk:` prefix) and `/v1/load`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot of active request counts returned by `/v1/load`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoadSnapshot {
    pub running: u64,
    pub waiting: u64,
    pub chat_completions_active: u64,
    pub completions_active: u64,
}

/// Process-wide atomic telemetry registry rendered on `/metrics`.
#[derive(Debug, Default)]
pub struct MetricsRegistry {
    pub client_disconnections_total: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub prefix_cache_cached_tokens_total: AtomicU64,
    pub speculative_draft_accepted_total: AtomicU64,
    pub speculative_draft_tokens_total: AtomicU64,
}

impl MetricsRegistry {
    /// Create a zeroed registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            client_disconnections_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            prefix_cache_cached_tokens_total: AtomicU64::new(0),
            speculative_draft_accepted_total: AtomicU64::new(0),
            speculative_draft_tokens_total: AtomicU64::new(0),
        }
    }

    /// Render counters in Prometheus text exposition format under the `rk:` prefix.
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        format!(
            "rk:client_disconnections_total {}\n\
             rk:prefix_cache_hits_total {}\n\
             rk:prefix_cache_cached_tokens_total {}\n\
             rk:speculative_draft_accepted_total {}\n\
             rk:speculative_draft_tokens_total {}\n",
            self.client_disconnections_total.load(Ordering::Relaxed),
            self.prefix_cache_hits_total.load(Ordering::Relaxed),
            self.prefix_cache_cached_tokens_total
                .load(Ordering::Relaxed),
            self.speculative_draft_accepted_total
                .load(Ordering::Relaxed),
            self.speculative_draft_tokens_total.load(Ordering::Relaxed),
        )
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
        let text = reg.render_prometheus();
        assert!(text.contains("rk:prefix_cache_hits_total 3\n"));
        assert!(text.contains("rk:prefix_cache_cached_tokens_total 4096\n"));
        assert!(text.contains("rk:client_disconnections_total 0\n"));
    }
}
