//! Speculative decoding controller: Option B (`PairState` + `LiveWindow`),
//! `Vl3Calibrator` over `{1, 3, 5, 7, 10, 14}`, `CopyIndex` + `graft_tail`,
//! and zero-allocation water-filling batch width allocation.

/// Canonical discrete speculative draft width ladder.
pub const VL3_LADDER: [u32; 6] = [1, 3, 5, 7, 10, 14];

const NUM_CONF_BINS: usize = 16;
const COPY_TABLE_SIZE: usize = 1024;
const COPY_TABLE_MASK: usize = COPY_TABLE_SIZE - 1;

/// Sliding EMA window tracking live acceptance rates and step/draft latencies.
#[derive(Debug, Clone, Copy)]
pub struct LiveWindow {
    pub ema_accept_rate: f32,
    pub ema_draft_us: f32,
    pub ema_verify_us: f32,
    pub observations: u64,
    pub ladder_accept_ema: [f32; VL3_LADDER.len()],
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
            ladder_accept_ema: [0.80, 0.72, 0.64, 0.56, 0.48, 0.40],
        }
    }

    #[inline]
    pub fn record(&mut self, drafted: u32, accepted: u32, draft_us: f32, verify_us: f32) {
        if drafted == 0 {
            return;
        }
        let alpha = if self.observations < 8 { 0.35 } else { 0.15 };
        let rate = (accepted as f32) / (drafted as f32);
        self.ema_accept_rate = (1.0 - alpha) * self.ema_accept_rate + alpha * rate;
        if draft_us > 0.0 {
            self.ema_draft_us = (1.0 - alpha) * self.ema_draft_us + alpha * draft_us;
        }
        if verify_us > 0.0 {
            self.ema_verify_us = (1.0 - alpha) * self.ema_verify_us + alpha * verify_us;
        }
        let bucket = nearest_ladder_index(drafted);
        self.ladder_accept_ema[bucket] =
            (1.0 - alpha) * self.ladder_accept_ema[bucket] + alpha * rate;
        self.observations += 1;
    }
}

/// Option B renewal-reward width selector over `VL3_LADDER`.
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
    #[inline]
    pub fn select_width(&mut self, remaining_tokens: u32, is_first_step: bool) -> u32 {
        let cap = self.max_draft_width.min(remaining_tokens.saturating_sub(1));
        if cap == 0 {
            return 0;
        }
        if is_first_step {
            let w = snap_to_ladder(self.step1_width.min(cap), cap);
            self.last_selected_width = w;
            return w;
        }

        let mut best_k = 1u32.min(cap);
        let mut best_reward = -1.0f32;
        for (idx, &k) in VL3_LADDER.iter().enumerate() {
            if k > cap {
                break;
            }
            let p = self.window.ladder_accept_ema[idx].clamp(0.05, 0.98);
            // Expected tokens emitted in a geometric acceptance model: (1 - p^(k+1)) / (1 - p).
            let expected_tokens = (1.0 - p.powi((k as i32) + 1)) / (1.0 - p);
            let est_cost =
                self.window.ema_draft_us + self.window.ema_verify_us * (1.0 + 0.04 * (k as f32));
            let reward = expected_tokens / est_cost.max(1.0);
            if reward > best_reward {
                best_reward = reward;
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

/// 16-bin confidence calibrator selecting discrete draft width over `{1, 3, 5, 7, 10, 14}`.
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
}

/// Zero-allocation fixed-capacity n-gram (`4-gram` + `2-gram`) copy index for speculative drafting.
#[derive(Debug, Clone)]
pub struct CopyIndex {
    history: Vec<u32>,
    len: usize,
    pos: usize,
    table4: [u32; COPY_TABLE_SIZE],
    table2: [u32; COPY_TABLE_SIZE],
    generation: u32,
    gen4: [u32; COPY_TABLE_SIZE],
    gen2: [u32; COPY_TABLE_SIZE],
}

impl CopyIndex {
    /// Allocate fixed history storage once (no further allocations during `reset` / `push` / `graft_tail`).
    #[must_use]
    pub fn with_capacity(max_history: usize) -> Self {
        let cap = max_history.max(64);
        Self {
            history: vec![0u32; cap],
            len: 0,
            pos: 0,
            table4: [0; COPY_TABLE_SIZE],
            table2: [0; COPY_TABLE_SIZE],
            generation: 1,
            gen4: [0; COPY_TABLE_SIZE],
            gen2: [0; COPY_TABLE_SIZE],
        }
    }

    /// Clear logical history in O(1) without heap allocation.
    #[inline]
    pub fn reset(&mut self) {
        self.len = 0;
        self.pos = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.gen4.fill(0);
            self.gen2.fill(0);
            self.generation = 1;
        }
    }

    /// Push one committed token into the ring history and update 4-gram / 2-gram lookup tables.
    #[inline]
    pub fn push_token(&mut self, token: u32) {
        let cap = self.history.len();
        let idx = self.pos;
        self.history[idx] = token;
        self.pos = (self.pos + 1) % cap;
        if self.len < cap {
            self.len += 1;
        }

        if self.len >= 2 {
            let t0 = self.at_rev(1);
            let t1 = self.at_rev(0);
            let h2 = hash2(t0, t1);
            self.table2[h2] = idx as u32;
            self.gen2[h2] = self.generation;
        }
        if self.len >= 4 {
            let t0 = self.at_rev(3);
            let t1 = self.at_rev(2);
            let t2 = self.at_rev(1);
            let t3 = self.at_rev(0);
            let h4 = hash4(t0, t1, t2, t3);
            self.table4[h4] = idx as u32;
            self.gen4[h4] = self.generation;
        }
    }

    #[inline]
    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    #[inline]
    fn at_rev(&self, back: usize) -> u32 {
        let cap = self.history.len();
        let idx = (self.pos + cap - 1 - back) % cap;
        self.history[idx]
    }

    /// Look up up to `max_width` continuation tokens after `anchor` using 4-gram then 2-gram match.
    #[inline]
    pub fn propose_copy(&self, anchor: u32, out: &mut [u32], max_width: usize) -> usize {
        let cap = self.history.len();
        let limit = max_width.min(out.len());
        if limit == 0 || self.len < 2 {
            return 0;
        }

        // Try 4-gram ending at `[rev(2), rev(1), rev(0), anchor]`.
        let mut match_end: Option<usize> = None;
        if self.len >= 3 {
            let t0 = self.at_rev(2);
            let t1 = self.at_rev(1);
            let t2 = self.at_rev(0);
            let h4 = hash4(t0, t1, t2, anchor);
            if self.gen4[h4] == self.generation {
                let end_idx = self.table4[h4] as usize;
                if self.history[end_idx] == anchor
                    && self.history[(end_idx + cap - 1) % cap] == t2
                    && self.history[(end_idx + cap - 2) % cap] == t1
                    && self.history[(end_idx + cap - 3) % cap] == t0
                {
                    match_end = Some(end_idx);
                }
            }
        }

        // Fallback to 2-gram ending at `[rev(0), anchor]`.
        if match_end.is_none() {
            let t0 = self.at_rev(0);
            let h2 = hash2(t0, anchor);
            if self.gen2[h2] == self.generation {
                let end_idx = self.table2[h2] as usize;
                if self.history[end_idx] == anchor && self.history[(end_idx + cap - 1) % cap] == t0
                {
                    match_end = Some(end_idx);
                }
            }
        }

        let Some(end_idx) = match_end else {
            return 0;
        };

        let mut written = 0usize;
        let mut cursor = (end_idx + 1) % cap;
        let newest = self.pos;
        while written < limit && cursor != newest {
            out[written] = self.history[cursor];
            written += 1;
            cursor = (cursor + 1) % cap;
        }
        written
    }

    /// Graft n-gram copy continuation onto a draft buffer after the high-confidence prefix.
    ///
    /// Returns the resulting draft width `<= max_width`.
    #[inline]
    pub fn graft_tail(
        &self,
        anchor: u32,
        draft_buf: &mut [u32],
        current_len: usize,
        max_width: usize,
        confidences: Option<&[f32]>,
        min_conf: f32,
    ) -> usize {
        let limit = max_width.min(draft_buf.len());
        if limit == 0 {
            return 0;
        }
        let keep_len = if let Some(confs) = confidences {
            let mut k = 0usize;
            while k < current_len.min(confs.len()).min(limit) && confs[k] >= min_conf {
                k += 1;
            }
            k
        } else {
            current_len.min(limit)
        };

        let rem = limit.saturating_sub(keep_len);
        if rem == 0 {
            return keep_len;
        }

        let graft_anchor = if keep_len == 0 {
            anchor
        } else {
            draft_buf[keep_len - 1]
        };
        let grafted = self.propose_copy(graft_anchor, &mut draft_buf[keep_len..limit], rem);
        if grafted > 0 {
            keep_len + grafted
        } else {
            current_len.min(limit)
        }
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

#[inline]
const fn hash2(a: u32, b: u32) -> usize {
    let x = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((x ^ (x >> 32)) as usize) & COPY_TABLE_MASK
}

#[inline]
const fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
    let x = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (d as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    ((x ^ (x >> 33)) as usize) & COPY_TABLE_MASK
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
}
