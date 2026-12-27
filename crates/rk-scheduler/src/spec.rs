//! Speculative decoding controller: Option B (`PairState` + `LiveWindow`),
//! `Vl3Calibrator` over `{1, 3, 5, 7, 10, 14, 15}`, `CopyIndex` + `graft_tail`,
//! and zero-allocation water-filling batch width allocation.

pub use crate::copy_index::CopyIndex;
pub use crate::verify_budget::{
    VERIFY_ROW_BUCKETS, VerifyLatencyCurve, allocate_batch_widths_marginal,
};

/// Canonical discrete speculative draft width ladder (bounded by `max_draft_width.min(15)`).
pub const VL3_LADDER: [u32; 7] = [1, 3, 5, 7, 10, 14, 15];

const NUM_CONF_BINS: usize = 16;

/// Sliding EMA window tracking live acceptance rates, per-arm pull counts, and step latencies.
#[derive(Debug, Clone, Copy)]
pub struct LiveWindow {
    pub ema_accept_rate: f32,
    pub ema_draft_us: f32,
    pub ema_verify_us: f32,
    pub observations: u64,
    pub ladder_accept_ema: [f32; VL3_LADDER.len()],
    pub ladder_pulls: [u32; VL3_LADDER.len()],
    pub ladder_step_us_ema: [f32; VL3_LADDER.len()],
    pub ladder_last_obs: [u64; VL3_LADDER.len()],
    pub last_bucket: u8,
    pub last_drafted: u32,
    pub last_accepted: u32,
}

impl LiveWindow {
    #[must_use]
    pub const fn new(est_draft_us: u32) -> Self {
        Self {
            ema_accept_rate: 0.65,
            ema_draft_us: if est_draft_us == 0 {
                25.0
            } else {
                est_draft_us as f32
            },
            ema_verify_us: 100.0,
            observations: 0,
            ladder_accept_ema: [0.0; VL3_LADDER.len()],
            ladder_pulls: [0; VL3_LADDER.len()],
            ladder_step_us_ema: [0.0; VL3_LADDER.len()],
            ladder_last_obs: [0; VL3_LADDER.len()],
            last_bucket: 0,
            last_drafted: 0,
            last_accepted: 0,
        }
    }

    #[inline]
    pub fn record(&mut self, drafted: u32, accepted: u32, draft_us: f32, verify_us: f32) {
        if drafted == 0 {
            return;
        }
        let rate = ((accepted as f32) / (drafted as f32)).clamp(0.0, 1.0);
        let global_alpha = if self.observations < 8 { 0.35 } else { 0.15 };
        self.ema_accept_rate = (1.0 - global_alpha) * self.ema_accept_rate + global_alpha * rate;

        let d_us = if draft_us.is_finite() {
            draft_us.max(0.0)
        } else {
            0.0
        };
        let v_us = if verify_us.is_finite() {
            verify_us.max(0.0)
        } else {
            0.0
        };
        let has_timing = d_us > 0.0 || v_us > 0.0;
        let raw_step = (d_us + v_us).max(1.0);

        // Snapshot pre-update baseline so a transient spike on this step cannot inflate its own
        // clamp bound. Re-anchor on first observation or when exiting a cold capture/cache spike.
        let mut prev_baseline = (self.ema_draft_us + self.ema_verify_us).max(1.0);
        if has_timing {
            if self.observations == 0 || (self.observations < 4 && raw_step < prev_baseline * 0.78)
            {
                self.ema_draft_us = d_us;
                self.ema_verify_us = v_us;
                prev_baseline = raw_step;
            } else {
                let cd = if self.ema_draft_us > 0.0 {
                    d_us.clamp(self.ema_draft_us * 0.65, self.ema_draft_us * 1.45)
                } else {
                    d_us
                };
                let cv = if self.ema_verify_us > 0.0 {
                    v_us.clamp(self.ema_verify_us * 0.65, self.ema_verify_us * 1.45)
                } else {
                    v_us
                };
                self.ema_draft_us = (1.0 - global_alpha) * self.ema_draft_us + global_alpha * cd;
                self.ema_verify_us = (1.0 - global_alpha) * self.ema_verify_us + global_alpha * cv;
            }
        }

        let bucket = nearest_ladder_index(drafted);
        let pulls = self.ladder_pulls[bucket];
        if pulls == 0 {
            let step_us = if !has_timing {
                prev_baseline
            } else if self.observations > 0 {
                raw_step.clamp(prev_baseline * 0.65, prev_baseline * 1.45)
            } else {
                raw_step
            };
            self.ladder_accept_ema[bucket] = rate;
            self.ladder_step_us_ema[bucket] = step_us;
        } else {
            let stale = self
                .observations
                .saturating_sub(self.ladder_last_obs[bucket])
                >= 16;
            let acc_alpha = if stale {
                0.50
            } else if pulls < 4 {
                0.45
            } else {
                0.20
            };
            let lat_alpha = if stale {
                0.35
            } else if pulls < 4 {
                0.25
            } else {
                0.20
            };
            self.ladder_accept_ema[bucket] =
                (1.0 - acc_alpha) * self.ladder_accept_ema[bucket] + acc_alpha * rate;
            if has_timing {
                let prev_arm = self.ladder_step_us_ema[bucket].max(1.0);
                if pulls < 3 && raw_step < prev_arm * 0.75 {
                    // Cold-capture / warmup exit on this arm.
                    self.ladder_step_us_ema[bucket] = raw_step.max(prev_baseline * 0.65);
                } else {
                    let clamped = raw_step.clamp(prev_arm * 0.65, prev_arm * 1.45);
                    self.ladder_step_us_ema[bucket] =
                        (1.0 - lat_alpha) * prev_arm + lat_alpha * clamped;
                }
            }
        }
        self.ladder_pulls[bucket] = pulls.saturating_add(1);
        self.observations += 1;
        self.ladder_last_obs[bucket] = self.observations;
        self.last_bucket = bucket as u8;
        self.last_drafted = drafted;
        self.last_accepted = accepted;
    }
}

/// Option B online bandit / progressive-climb renewal-reward width selector over `VL3_LADDER`.
#[derive(Debug, Clone, Copy)]
pub struct PairState {
    pub window: LiveWindow,
    pub step1_width: u32,
    pub max_draft_width: u32,
    pub last_selected_width: u32,
}

impl PairState {
    #[must_use]
    pub const fn new(max_draft_width: u32, step1_width: u32, est_draft_us: u32) -> Self {
        let clamped_max = if max_draft_width == 0 {
            1
        } else {
            max_draft_width
        };
        let clamped_step1 = if step1_width == 0 {
            1
        } else if step1_width > clamped_max {
            clamped_max
        } else {
            step1_width
        };
        Self {
            window: LiveWindow::new(est_draft_us),
            step1_width: clamped_step1,
            max_draft_width: clamped_max,
            last_selected_width: clamped_step1,
        }
    }

    /// Select the renewal-reward maximizing width `k` in `VL3_LADDER` bounded by `remaining`.
    ///
    /// Uses zero-allocation per-arm visit counts, measured step latencies, progressive rung
    /// probing on high-acceptance arms, and bounded UCB exploration without static-prior lock.
    #[inline]
    pub fn select_width(&mut self, remaining_tokens: u32, is_first_step: bool) -> u32 {
        let cap = self.max_draft_width.min(remaining_tokens.saturating_sub(1));
        if cap == 0 {
            return 0;
        }
        if is_first_step || self.window.observations == 0 {
            let w = snap_to_ladder(self.step1_width.min(cap), cap);
            self.last_selected_width = w;
            return w;
        }

        let mut max_idx = 0usize;
        for (idx, &k) in VL3_LADDER.iter().enumerate() {
            if k <= cap {
                max_idx = idx;
            }
        }

        // Progressive climb: when the most recently observed rung is saturated (high acceptance),
        // actively probe the next higher rung instead of staying locked behind unvisited arms.
        let last_idx = (self.window.last_bucket as usize).min(max_idx);
        let last_rate = if self.window.last_drafted > 0 {
            (self.window.last_accepted as f32) / (self.window.last_drafted as f32)
        } else {
            0.0
        };
        if last_idx < max_idx {
            let next_idx = last_idx + 1;
            let arm_ema = self.window.ladder_accept_ema[last_idx];
            let next_stale = self.window.ladder_pulls[next_idx] < 2
                || self
                    .window
                    .observations
                    .saturating_sub(self.window.ladder_last_obs[next_idx])
                    >= 8;
            let saturated = (last_rate >= 0.80 && arm_ema >= 0.78)
                || (self.window.last_accepted >= self.window.last_drafted.saturating_sub(1)
                    && arm_ema >= 0.65
                    && self.window.ladder_pulls[next_idx] == 0);
            if saturated && next_stale {
                let w = VL3_LADDER[next_idx];
                self.last_selected_width = w;
                return w;
            }
        }

        // Anchor unvisited-arm estimates to the highest visited rung so low-acceptance streams
        // never waste steps on large unvisited widths while high-acceptance streams climb freely.
        let mut hi_visited: Option<usize> = None;
        for idx in 0..=max_idx {
            if self.window.ladder_pulls[idx] > 0 {
                hi_visited = Some(idx);
            }
        }
        let ref_idx = hi_visited.unwrap_or(last_idx);
        let ref_k = VL3_LADDER[ref_idx] as f32;
        let ref_rate = self.window.ladder_accept_ema[ref_idx].clamp(0.0, 1.0);
        let ref_acc = ref_k * ref_rate;
        let q_est = (ref_acc / (ref_acc + 1.0)).max(ref_rate).clamp(0.05, 0.96);

        let total_obs = (self.window.observations.max(2)) as f32;
        let ln_total = total_obs.ln();
        let baseline_us = (self.window.ema_draft_us + self.window.ema_verify_us).max(1.0);
        // Unweighted cross-arm mean of visited arms' step latency keeps shrinkage arm-invariant
        // so repeated pulls of one slow arm cannot drag low-pull arms' latency estimates upward.
        let mut visited_us_sum = 0.0f32;
        let mut visited_count = 0u32;
        for idx in 0..VL3_LADDER.len() {
            if self.window.ladder_pulls[idx] > 0 {
                visited_us_sum += self.window.ladder_step_us_ema[idx].max(1.0);
                visited_count += 1;
            }
        }
        let shrink_prior_us = if visited_count > 0 {
            visited_us_sum / (visited_count as f32)
        } else {
            baseline_us
        };

        let mut best_k = VL3_LADDER[0];
        let mut best_score = -1.0f32;
        for (idx, &k) in VL3_LADDER.iter().enumerate().take(max_idx + 1) {
            let kf = k as f32;
            let pulls = self.window.ladder_pulls[idx];
            let score = if pulls > 0 {
                let acc_ema = self.window.ladder_accept_ema[idx].clamp(0.0, 1.0);
                let mean_comm = 1.0 + kf * acc_ema;
                let arm_us = self.window.ladder_step_us_ema[idx].max(1.0);
                // Empirical-Bayes shrinkage toward the cross-arm mean prevents 1-2 noisy
                // wall-clock samples on an arm from swamping true renewal throughput.
                let pulls_f = pulls as f32;
                let shrunk_us = (arm_us * pulls_f + shrink_prior_us * 2.0) / (pulls_f + 2.0);
                // Small monotone tie-breaker favors narrower widths when acceptance/latency tie.
                let step_cost = shrunk_us * (1.0 + 0.005 * kf);
                let mean_tps = mean_comm / step_cost;
                // Only speculative draft tokens carry acceptance upside; anchor token is fixed.
                let spec_tps = (kf * acc_ema) / step_cost;
                let ucb = 0.08 * spec_tps * (ln_total / pulls_f).sqrt();
                mean_tps + ucb
            } else {
                // Anchor unvisited arm latency monotonically to the closest visited rung below
                // (or to `ref_idx` above when no narrower rung has been observed yet).
                let mut lo_idx: Option<usize> = None;
                for j in (0..idx).rev() {
                    if self.window.ladder_pulls[j] > 0 {
                        lo_idx = Some(j);
                        break;
                    }
                }
                let anchor_idx = lo_idx.unwrap_or(ref_idx);
                let anchor_k = VL3_LADDER[anchor_idx] as f32;
                let anchor_step = if self.window.ladder_pulls[anchor_idx] > 0 {
                    self.window.ladder_step_us_ema[anchor_idx].max(1.0)
                } else {
                    baseline_us
                };
                let est_cost = (anchor_step * (1.0 + 0.04 * kf) / (1.0 + 0.04 * anchor_k)).max(1.0);
                let est_comm = if idx > ref_idx {
                    if ref_rate >= 0.60 && idx == ref_idx + 1 {
                        // Optimistic adjacent-rung probe when the highest visited arm is strong.
                        1.0 + kf * ref_rate
                    } else if ref_rate < 0.45 {
                        // Prefix-coupled ceiling: failing early at ref_k cannot improve at k > ref_k.
                        1.0 + ref_acc
                    } else {
                        (1.0 - q_est.powi((k as i32) + 1)) / (1.0 - q_est)
                    }
                } else if let Some(lo) = lo_idx
                    && self.window.ladder_accept_ema[lo] < 0.45
                {
                    1.0 + (VL3_LADDER[lo] as f32) * self.window.ladder_accept_ema[lo].max(0.0)
                } else {
                    (1.0 - q_est.powi((k as i32) + 1)) / (1.0 - q_est)
                };
                est_comm / est_cost
            };
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        self.last_selected_width = best_k;
        best_k
    }

    #[inline]
    pub fn observe(&mut self, drafted: u32, accepted: u32, draft_us: f32, verify_us: f32) {
        self.window.record(drafted, accepted, draft_us, verify_us);
    }
}

/// 16-bin confidence calibrator selecting discrete draft width over `{1, 3, 5, 7, 10, 14, 15}`.
#[derive(Debug, Clone, Copy)]
pub struct Vl3Calibrator {
    bin_accept_ema: [f32; NUM_CONF_BINS],
    bin_counts: [u32; NUM_CONF_BINS],
    pub marginal_cost_lambda: f32,
}

impl Default for Vl3Calibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl Vl3Calibrator {
    #[must_use]
    pub const fn new() -> Self {
        let mut bins = [0.0f32; NUM_CONF_BINS];
        let mut i = 0;
        while i < NUM_CONF_BINS {
            bins[i] = ((i as f32) + 0.5) / (NUM_CONF_BINS as f32);
            i += 1;
        }
        Self {
            bin_accept_ema: bins,
            bin_counts: [0; NUM_CONF_BINS],
            marginal_cost_lambda: 0.18,
        }
    }

    #[inline]
    fn bin_for(conf: f32) -> usize {
        let clamped = conf.clamp(0.0, 0.999_999);
        ((clamped * (NUM_CONF_BINS as f32)) as usize).min(NUM_CONF_BINS - 1)
    }

    /// Update bin acceptance probabilities from the observed prefix of drafted confidences.
    #[inline]
    pub fn observe(&mut self, confidences: &[f32], accepted: usize) {
        let check_len = (accepted + 1).min(confidences.len());
        for (idx, &conf) in confidences.iter().take(check_len).enumerate() {
            let bin = Self::bin_for(conf);
            let outcome = if idx < accepted { 1.0f32 } else { 0.0f32 };
            let count = self.bin_counts[bin];
            let alpha = if count < 8 { 0.30 } else { 0.12 };
            self.bin_accept_ema[bin] = (1.0 - alpha) * self.bin_accept_ema[bin] + alpha * outcome;
            self.bin_counts[bin] = count.saturating_add(1);
        }
    }

    /// Choose the largest width in `VL3_LADDER` whose calibrated cumulative marginal gain
    /// exceeds `marginal_cost_lambda` (or falls back to `fallback_width` when confidences are empty).
    #[inline]
    #[must_use]
    pub fn select_width(
        &self,
        confidences: &[f32],
        max_draft_width: u32,
        remaining_tokens: u32,
        fallback_width: u32,
    ) -> u32 {
        let cap = max_draft_width.min(remaining_tokens.saturating_sub(1));
        if cap == 0 {
            return 0;
        }
        if confidences.is_empty() {
            return snap_to_ladder(fallback_width.min(cap), cap);
        }
        let mut survival = 1.0f32;
        let mut useful = 1usize;
        for (pos, &conf) in confidences.iter().take(cap as usize).enumerate() {
            let p = self.bin_accept_ema[Self::bin_for(conf)];
            survival *= p;
            if survival >= self.marginal_cost_lambda {
                useful = pos + 1;
            } else {
                break;
            }
        }
        snap_to_ladder((useful as u32).min(cap), cap)
    }

    #[must_use]
    pub const fn bin_ema(&self, bin: usize) -> f32 {
        self.bin_accept_ema[bin]
    }

    /// Calibrated single-position acceptance probability for a raw drafter confidence score.
    #[inline]
    #[must_use]
    pub fn prob_for(&self, conf: f32) -> f32 {
        self.bin_accept_ema[Self::bin_for(conf)].clamp(0.01, 0.995)
    }
}

/// Zero-allocation water-filling draft width allocator across a batch of active speculative slots.
///
/// Each slot receives `out_widths[i] <= min(desired[i], max_remaining[i], max_draft_width)` such
/// that `sum(out_widths[i] + 1) <= batch_token_budget` (while guaranteeing at least width 0 when
/// budget only covers anchors).
#[inline]
pub fn allocate_batch_widths_with_draft(
    desired: &[u32],
    max_remaining: &[u32],
    max_draft_width: u32,
    batch_token_budget: usize,
    out_widths: &mut [u32],
) {
    let n = desired.len().min(max_remaining.len()).min(out_widths.len());
    if n == 0 {
        return;
    }
    for w in &mut out_widths[..n] {
        *w = 0;
    }

    let mut remaining_budget = batch_token_budget.saturating_sub(n);
    if remaining_budget == 0 {
        return;
    }

    loop {
        let mut progressed = false;
        for i in 0..n {
            if remaining_budget == 0 {
                return;
            }
            let cap = desired[i]
                .min(max_remaining[i].saturating_sub(1))
                .min(max_draft_width);
            if out_widths[i] < cap {
                out_widths[i] += 1;
                remaining_budget -= 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
}

#[inline]
fn nearest_ladder_index(width: u32) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = u32::MAX;
    for (idx, &k) in VL3_LADDER.iter().enumerate() {
        let d = width.abs_diff(k);
        if d < best_dist {
            best_dist = d;
            best_idx = idx;
        }
    }
    best_idx
}

#[inline]
fn snap_to_ladder(target: u32, cap: u32) -> u32 {
    if cap == 0 {
        return 0;
    }
    let mut best = 1u32.min(cap);
    let mut best_dist = target.abs_diff(best);
    for &k in &VL3_LADDER {
        if k > cap {
            break;
        }
        let dist = target.abs_diff(k);
        if dist < best_dist || (dist == best_dist && k > best) {
            best = k;
            best_dist = dist;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_b_and_vl3_select_valid_ladder_widths() {
        let mut pair = PairState::new(14, 7, 25);
        assert_eq!(pair.select_width(64, true), 7);
        for _ in 0..10 {
            pair.observe(7, 6, 20.0, 100.0);
        }
        let next = pair.select_width(64, false);
        assert!(VL3_LADDER.contains(&next));

        let mut cal = Vl3Calibrator::new();
        let confs = [0.95, 0.92, 0.90, 0.88, 0.85, 0.10, 0.05];
        cal.observe(&confs, 5);
        let w = cal.select_width(&confs, 14, 32, 7);
        assert!(VL3_LADDER.contains(&w));
        assert!(w <= 7);
    }

    #[test]
    fn copy_index_finds_4gram_and_grafts_low_confidence_tail() {
        let mut idx = CopyIndex::with_capacity(128);
        idx.push_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30]);
        let mut out = [0u32; 4];
        let n = idx.propose_copy(40, &mut out, 4);
        assert_eq!(n, 4);
        assert_eq!(out, [50, 60, 70, 80]);

        let mut draft = [50u32, 999, 999, 999];
        let confs = [0.95f32, 0.20, 0.10, 0.05];
        let mut idx2 = CopyIndex::with_capacity(128);
        idx2.push_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 30, 40]);
        let grafted = idx2.graft_tail(40, &mut draft, 4, 4, Some(&confs), 0.5);
        assert!(grafted >= 3);
        assert_eq!(draft[0], 50);
        assert_eq!(draft[1], 60);
        assert_eq!(draft[2], 70);
    }

    #[test]
    fn water_filling_respects_budget_and_per_slot_caps() {
        let desired = [7u32, 7, 7];
        let rem = [20u32, 3, 20];
        let mut out = [0u32; 3];
        // Total budget 12 tokens -> 3 anchors + 9 draft tokens across 3 slots.
        allocate_batch_widths_with_draft(&desired, &rem, 14, 12, &mut out);
        // Slot 1 is capped at rem-1 = 2; slots 0 and 2 split the remaining 7 -> (4, 2, 3).
        assert_eq!(out, [4, 2, 3]);
        assert!(out.iter().map(|&w| (w + 1) as usize).sum::<usize>() <= 12);
    }

    #[test]
    fn vl3_ladder_reaches_width_15_when_drafter_supports_it() {
        let mut pair15 = PairState::new(15, 14, 25);
        assert_eq!(pair15.select_width(64, true), 14);
        pair15.observe(14, 14, 20.0, 100.0);
        assert_eq!(pair15.select_width(64, false), 15);
        let mut pair16 = PairState::new(16, 16, 25);
        assert_eq!(pair16.select_width(64, true), 15);
        let cal = Vl3Calibrator::new();
        let confs = [0.99f32; 16];
        assert_eq!(cal.select_width(&confs, 15, 64, 15), 15);
        assert_eq!(cal.select_width(&confs, 16, 64, 16), 15);
        assert_eq!(cal.select_width(&confs, 14, 64, 14), 14);
    }
}
