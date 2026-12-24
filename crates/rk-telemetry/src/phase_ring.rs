//! Fixed-capacity, zero-allocation ring buffer for per-step ABI phase telemetry.

use rk_abi::{RkPhaseSample, RkStepTelemetry, fixed_c_str};

/// Maximum per-step phase samples captured inline per `PhaseRecord`.
pub const MAX_PHASES_PER_STEP: usize = 16;

/// Captured step-level timing and per-phase kernel launch summary.
#[derive(Debug, Clone, Copy)]
pub struct PhaseRecord {
    pub step_seq: u64,
    pub mode: u32,
    pub num_slots: u32,
    pub total_tokens: u32,
    pub graphs_replayed: u32,
    pub total_launches: u32,
    pub kv_pages_used: u32,
    pub core_host_ns: u64,
    pub gpu_step_ns: u64,
    pub caller_total_ns: u64,
    pub phases_len: usize,
    pub phases: [RkPhaseSample; MAX_PHASES_PER_STEP],
}

impl Default for PhaseRecord {
    fn default() -> Self {
        Self {
            step_seq: 0,
            mode: 0,
            num_slots: 0,
            total_tokens: 0,
            graphs_replayed: 0,
            total_launches: 0,
            kv_pages_used: 0,
            core_host_ns: 0,
            gpu_step_ns: 0,
            caller_total_ns: 0,
            phases_len: 0,
            phases: [RkPhaseSample::default(); MAX_PHASES_PER_STEP],
        }
    }
}

impl PhaseRecord {
    /// Active captured phases in this step.
    #[must_use]
    pub fn active_phases(&self) -> &[RkPhaseSample] {
        &self.phases[..self.phases_len]
    }

    /// Format a compact single-line profile summary for CLI `--profile` output.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let mut s = format!(
            "step={} mode={} slots={} toks={} launches={} graphs={} host_ns={} gpu_ns={}",
            self.step_seq,
            self.mode,
            self.num_slots,
            self.total_tokens,
            self.total_launches,
            self.graphs_replayed,
            self.core_host_ns,
            self.gpu_step_ns,
        );
        for sample in self.active_phases() {
            s.push_str(&format!(
                " {}={}ns/{}L",
                fixed_c_str(&sample.name),
                sample.duration_ns,
                sample.launches
            ));
        }
        s
    }
}

/// Pre-allocated ring buffer storing recent `PhaseRecord`s with zero hot-path allocations.
#[derive(Debug)]
pub struct PhaseRing {
    entries: Vec<PhaseRecord>,
    write_pos: usize,
    len: usize,
    next_seq: u64,
}

impl PhaseRing {
    /// Allocate a fixed-capacity phase ring once at engine startup.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: vec![PhaseRecord::default(); cap],
            write_pos: 0,
            len: 0,
            next_seq: 1,
        }
    }

    /// Record one step directly from `RkStepTelemetry` + phase slice with zero heap allocations.
    #[inline]
    pub fn record_step(
        &mut self,
        mode: u32,
        num_slots: u32,
        total_tokens: u32,
        caller_total_ns: u64,
        tel: &RkStepTelemetry,
        captured_phases: &[RkPhaseSample],
    ) {
        let dst = &mut self.entries[self.write_pos];
        dst.step_seq = self.next_seq;
        dst.mode = mode;
        dst.num_slots = num_slots;
        dst.total_tokens = total_tokens;
        dst.graphs_replayed = tel.graphs_replayed;
        dst.total_launches = tel.total_launches;
        dst.kv_pages_used = tel.kv_pages_used;
        dst.core_host_ns = tel.core_host_ns;
        dst.gpu_step_ns = tel.gpu_step_ns;
        dst.caller_total_ns = caller_total_ns;
        let copy_len = (tel.phases_written as usize)
            .min(captured_phases.len())
            .min(MAX_PHASES_PER_STEP);
        dst.phases_len = copy_len;
        dst.phases[..copy_len].copy_from_slice(&captured_phases[..copy_len]);

        self.next_seq += 1;
        self.write_pos = (self.write_pos + 1) % self.entries.len();
        if self.len < self.entries.len() {
            self.len += 1;
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Return the most recent `PhaseRecord`, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&PhaseRecord> {
        if self.len == 0 {
            return None;
        }
        let idx = if self.write_pos == 0 {
            self.entries.len() - 1
        } else {
            self.write_pos - 1
        };
        Some(&self.entries[idx])
    }

    /// Iterate records from oldest to newest.
    pub fn iter_oldest_first(&self) -> impl Iterator<Item = &PhaseRecord> {
        let cap = self.entries.len();
        let start = if self.len == cap { self.write_pos } else { 0 };
        (0..self.len).map(move |offset| &self.entries[(start + offset) % cap])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rk_abi::write_fixed_c_str;

    #[test]
    fn phase_ring_wraps_oldest_first_without_losing_latest() {
        let mut ring = PhaseRing::with_capacity(2);
        let mut sample = RkPhaseSample {
            phase_id: 1,
            launches: 3,
            duration_ns: 420,
            name: [0; 24],
        };
        write_fixed_c_str(&mut sample.name, "layers");

        for seq in 0u32..3 {
            let tel = RkStepTelemetry {
                graphs_replayed: 1,
                total_launches: seq + 1,
                kv_pages_used: 4,
                phases_written: 1,
                core_host_ns: 900,
                gpu_step_ns: 1200,
                ..Default::default()
            };
            ring.record_step(1, 1, 1, 1500, &tel, &[sample]);
        }

        assert_eq!(ring.len(), 2);
        let seqs: Vec<u64> = ring.iter_oldest_first().map(|r| r.step_seq).collect();
        assert_eq!(seqs, vec![2, 3]);
        let latest = ring.latest().expect("latest");
        assert_eq!(latest.total_launches, 3);
        assert!(latest.summary_line().contains("layers=420ns/3L"));
    }
}
