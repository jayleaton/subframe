//! Lock-free fixed-bucket Prometheus histogram with zero hot-path allocations.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Number of finite upper bounds per `LatencyHistogram`.
pub const HISTOGRAM_BUCKETS: usize = 12;

/// Default microsecond bucket bounds for host FFI and step overhead tracking.
pub const HOST_OVERHEAD_US_BOUNDS: [u64; HISTOGRAM_BUCKETS] =
    [1, 2, 5, 10, 25, 50, 100, 250, 500, 1_000, 5_000, 25_000];

/// Default microsecond bucket bounds for full step durations.
pub const STEP_DURATION_US_BOUNDS: [u64; HISTOGRAM_BUCKETS] = [
    50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 500_000,
];

/// Default millisecond bucket bounds for time-to-first-token (TTFT).
pub const TTFT_MS_BOUNDS: [u64; HISTOGRAM_BUCKETS] = [
    5, 10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000, 15_000, 60_000,
];

/// Lock-free fixed-bucket histogram backed entirely by inline `AtomicU64` counters.
#[derive(Debug)]
pub struct LatencyHistogram {
    bounds: [u64; HISTOGRAM_BUCKETS],
    buckets: [AtomicU64; HISTOGRAM_BUCKETS],
    overflow: AtomicU64,
    sum: AtomicU64,
    count: AtomicU64,
    last: AtomicU64,
}

impl LatencyHistogram {
    /// Construct a zeroed histogram with static ascending integer upper bounds.
    #[must_use]
    pub const fn new(bounds: [u64; HISTOGRAM_BUCKETS]) -> Self {
        Self {
            bounds,
            buckets: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            overflow: AtomicU64::new(0),
            sum: AtomicU64::new(0),
            count: AtomicU64::new(0),
            last: AtomicU64::new(0),
        }
    }

    /// Observe one non-negative integer measurement with zero heap allocations.
    #[inline]
    pub fn observe(&self, value: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(value, Ordering::Relaxed);
        self.last.store(value, Ordering::Relaxed);

        let mut placed = false;
        for (idx, &bound) in self.bounds.iter().enumerate() {
            if value <= bound {
                self.buckets[idx].fetch_add(1, Ordering::Relaxed);
                placed = true;
                break;
            }
        }
        if !placed {
            self.overflow.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[must_use]
    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn sum(&self) -> u64 {
        self.sum.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn last(&self) -> u64 {
        self.last.load(Ordering::Relaxed)
    }

    /// Append cumulative Prometheus histogram series (`_bucket`, `_sum`, `_count`).
    pub fn render_prometheus(&self, metric_name: &str, out: &mut String) {
        let mut cumulative = 0u64;
        for (idx, &bound) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[idx].load(Ordering::Relaxed);
            let _ = writeln!(out, "{metric_name}_bucket{{le=\"{bound}\"}} {cumulative}");
        }
        cumulative += self.overflow.load(Ordering::Relaxed);
        let _ = writeln!(out, "{metric_name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let _ = writeln!(out, "{metric_name}_sum {}", self.sum());
        let _ = writeln!(out, "{metric_name}_count {}", self.count());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_accumulates_buckets_monotonically() {
        let hist = LatencyHistogram::new(HOST_OVERHEAD_US_BOUNDS);
        hist.observe(1);
        hist.observe(4);
        hist.observe(40_000);
        assert_eq!(hist.count(), 3);
        assert_eq!(hist.sum(), 40_005);
        assert_eq!(hist.last(), 40_000);

        let mut rendered = String::new();
        hist.render_prometheus("rk:step_host_overhead_us", &mut rendered);
        assert!(rendered.contains("rk:step_host_overhead_us_bucket{le=\"1\"} 1\n"));
        assert!(rendered.contains("rk:step_host_overhead_us_bucket{le=\"5\"} 2\n"));
        assert!(rendered.contains("rk:step_host_overhead_us_bucket{le=\"+Inf\"} 3\n"));
        assert!(rendered.contains("rk:step_host_overhead_us_sum 40005\n"));
        assert!(rendered.contains("rk:step_host_overhead_us_count 3\n"));
    }
}
