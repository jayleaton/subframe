//! Online batch-aware verify latency model and zero-allocation marginal `dE(k)/dT`
//! water-filling batch width allocator for concurrent speculative verification.

/// Canonical batch-size anchor buckets (`n` active slots) separating per-slot state/KV cost
/// from per-draft-row GEMM marginal cost.
pub const VERIFY_ROW_BUCKETS: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];

/// Dimensionless anchor-verify prior ratios `T(n, n) / T(1, 1)` across concurrent slot counts.
const SLOT_ANCHOR_RATIOS: [f32; 7] = [1.00, 1.12, 1.35, 1.85, 2.85, 5.20, 9.80];

/// Dimensionless initial marginal per-draft-row slope relative to single-row latency `T(1, 1)`.
const PRIOR_ROW_SLOPE_RATIO: f32 = 0.025;
const MIN_ROW_SLOPE_RATIO: f32 = 0.004;
const MAX_ROW_SLOPE_RATIO: f32 = 0.150;
const SINGLE_ROW_MAX: usize = 16;

/// Zero-allocation online batch-aware verify latency model:
/// `T_verify(n_slots, total_rows) = T_anchor(n_slots) + row_slope_us(n_slots) * (total_rows - n_slots)`.
/// For single-slot verify (`n_slots == 1`, `1..=16` rows), an exact per-width EMA table captures
/// non-linear single-stream tile steps without linear bias.
#[derive(Debug, Clone, Copy)]
pub struct VerifyLatencyCurve {
    base_1r_us: f32,
    anchor_us: [f32; VERIFY_ROW_BUCKETS.len()],
    row_slope_us: [f32; VERIFY_ROW_BUCKETS.len()],
    last_n_by_bucket: [u32; VERIFY_ROW_BUCKETS.len()],
    last_rows_by_bucket: [u32; VERIFY_ROW_BUCKETS.len()],
    last_us_by_bucket: [f32; VERIFY_ROW_BUCKETS.len()],
    single_row_us: [f32; SINGLE_ROW_MAX],
    single_row_obs: [u32; SINGLE_ROW_MAX],
    observations: u64,
}

impl VerifyLatencyCurve {
    #[must_use]
    pub fn new(base_1r_us: f32) -> Self {
        let base = base_1r_us.max(1.0);
        let mut anchor_us = [0.0f32; VERIFY_ROW_BUCKETS.len()];
        for (dst, &ratio) in anchor_us.iter_mut().zip(&SLOT_ANCHOR_RATIOS) {
            *dst = base * ratio;
        }
        Self {
            base_1r_us: base,
            anchor_us,
            row_slope_us: [base * PRIOR_ROW_SLOPE_RATIO; VERIFY_ROW_BUCKETS.len()],
            last_n_by_bucket: [0; VERIFY_ROW_BUCKETS.len()],
            last_rows_by_bucket: [0; VERIFY_ROW_BUCKETS.len()],
            last_us_by_bucket: [0.0; VERIFY_ROW_BUCKETS.len()],
            single_row_us: [0.0; SINGLE_ROW_MAX],
            single_row_obs: [0; SINGLE_ROW_MAX],
            observations: 0,
        }
    }

    #[inline]
    fn reanchor(&mut self, base_1r_us: f32) {
        let base = base_1r_us.max(1.0);
        self.base_1r_us = base;
        for (dst, &ratio) in self.anchor_us.iter_mut().zip(&SLOT_ANCHOR_RATIOS) {
            *dst = base * ratio;
        }
        self.row_slope_us = [base * PRIOR_ROW_SLOPE_RATIO; VERIFY_ROW_BUCKETS.len()];
        self.single_row_us = [0.0; SINGLE_ROW_MAX];
        self.single_row_obs = [0; SINGLE_ROW_MAX];
    }

    /// Interpolated anchor verify latency `T(n_slots, n_slots)` in microseconds.
    #[inline]
    #[must_use]
    pub fn anchor_us(&self, n_slots: u32) -> f32 {
        let n = n_slots.max(1);
        let len = VERIFY_ROW_BUCKETS.len();
        if n <= VERIFY_ROW_BUCKETS[0] {
            return self.anchor_us[0];
        }
        for i in 1..len {
            let hi = VERIFY_ROW_BUCKETS[i];
            if n <= hi {
                let lo = VERIFY_ROW_BUCKETS[i - 1];
                let t = ((n - lo) as f32) / ((hi - lo) as f32);
                return self.anchor_us[i - 1] + t * (self.anchor_us[i] - self.anchor_us[i - 1]);
            }
        }
        let last = len - 1;
        let prev = len - 2;
        let slope = (self.anchor_us[last] - self.anchor_us[prev])
            / ((VERIFY_ROW_BUCKETS[last] - VERIFY_ROW_BUCKETS[prev]) as f32);
        self.anchor_us[last] + slope.max(0.0) * ((n - VERIFY_ROW_BUCKETS[last]) as f32)
    }

    /// Predicted verify latency `T(n_slots, total_rows)` in microseconds.
    #[inline]
    #[must_use]
    pub fn verify_us(&self, n_slots: u32, total_rows: u32) -> f32 {
        let n = n_slots.max(1);
        if n == 1 && (1..=(SINGLE_ROW_MAX as u32)).contains(&total_rows) {
            let r = (total_rows - 1) as usize;
            if self.single_row_obs[r] > 0 {
                return self.single_row_us[r];
            }
            let lo = (0..r).rev().find(|&i| self.single_row_obs[i] > 0);
            let hi = ((r + 1)..SINGLE_ROW_MAX).find(|&i| self.single_row_obs[i] > 0);
            if let (Some(li), Some(hi_i)) = (lo, hi) {
                let t = ((r - li) as f32) / ((hi_i - li) as f32);
                return self.single_row_us[li]
                    + t * (self.single_row_us[hi_i] - self.single_row_us[li]);
            }
        }
        let extra_rows = total_rows.saturating_sub(n) as f32;
        self.anchor_us(n) + self.marginal_us(n, total_rows) * extra_rows
    }

    #[inline]
    fn observe_single_row(&mut self, total_rows: u32, observed_us: f32, pred_us: f32) {
        if !(1..=(SINGLE_ROW_MAX as u32)).contains(&total_rows) {
            return;
        }
        let r = (total_rows - 1) as usize;
        let obs = self.single_row_obs[r];
        if obs == 0 {
            if observed_us <= pred_us * 1.45 || self.observations == 0 {
                self.single_row_us[r] = observed_us;
                self.single_row_obs[r] = 1;
            }
            return;
        }
        let cur = self.single_row_us[r];
        if obs < 3 && observed_us < cur * 0.85 {
            self.single_row_us[r] = observed_us;
        } else if observed_us <= cur * 1.35 {
            let alpha = if obs < 6 { 0.35 } else { 0.20 };
            self.single_row_us[r] = (1.0 - alpha) * cur + alpha * observed_us.max(cur * 0.50);
        }
        self.single_row_obs[r] = obs.saturating_add(1);
    }

    /// Marginal verify cost in microseconds to add one draft row at fixed `n_slots`.
    #[inline]
    #[must_use]
    pub fn marginal_us(&self, n_slots: u32, _current_rows: u32) -> f32 {
        let idx = nearest_slot_bucket(n_slots.max(1));
        self.row_slope_us[idx]
            .clamp(
                self.base_1r_us * MIN_ROW_SLOPE_RATIO,
                self.base_1r_us * MAX_ROW_SLOPE_RATIO,
            )
            .max(0.01)
    }

    /// Update the model from one measured verify batch `(n_slots, total_rows, observed_us)`.
    #[inline]
    pub fn observe(&mut self, n_slots: u32, total_rows: u32, observed_us: f32) {
        if n_slots == 0 || total_rows == 0 || !observed_us.is_finite() || observed_us <= 0.0 {
            return;
        }
        let extra = total_rows.saturating_sub(n_slots) as f32;
        let prior_factor = prior_anchor_ratio(n_slots) + PRIOR_ROW_SLOPE_RATIO * extra;
        let implied_base = (observed_us / prior_factor.max(1.0)).max(1.0);

        if self.observations == 0
            || (self.observations < 4 && implied_base < self.base_1r_us * 0.78)
        {
            // Re-anchor cleanly on first observation or when exiting a cold graph-capture spike.
            self.reanchor(implied_base);
            if n_slots == 1 {
                self.observe_single_row(total_rows, observed_us, observed_us);
            }
            let idx = nearest_slot_bucket(n_slots);
            self.last_n_by_bucket[idx] = n_slots;
            self.last_rows_by_bucket[idx] = total_rows;
            self.last_us_by_bucket[idx] = observed_us;
            self.observations += 1;
            return;
        }

        let pred = self.verify_us(n_slots, total_rows).max(1.0);
        if n_slots == 1 {
            self.observe_single_row(total_rows, observed_us, pred);
        }
        // Clamp transient capture/GC spikes so one anomalous step cannot skew the curve.
        let is_spike = self.observations >= 4 && observed_us > pred * 1.35;
        let clamped_obs = if self.observations >= 4 {
            observed_us.clamp(pred * 0.50, pred * 1.80)
        } else {
            observed_us
        };

        let idx = nearest_slot_bucket(n_slots);
        if !is_spike {
            let prev_n = self.last_n_by_bucket[idx];
            let prev_rows = self.last_rows_by_bucket[idx];
            let prev_us = self.last_us_by_bucket[idx];
            let min_row_diff = if n_slots == 1 { 2 } else { 4 };
            let min_extra_anchor = if n_slots == 1 { 3 } else { 8 };
            if prev_n == n_slots && prev_rows > 0 && prev_rows.abs_diff(total_rows) >= min_row_diff
            {
                let dr = (total_rows as f32) - (prev_rows as f32);
                let dt = clamped_obs - prev_us;
                let raw_slope = dt / dr;
                if raw_slope.is_finite() {
                    let bounded = raw_slope.clamp(
                        self.base_1r_us * MIN_ROW_SLOPE_RATIO,
                        self.base_1r_us * MAX_ROW_SLOPE_RATIO,
                    );
                    let s_alpha = if self.observations < 16 { 0.35 } else { 0.20 };
                    self.row_slope_us[idx] =
                        (1.0 - s_alpha) * self.row_slope_us[idx] + s_alpha * bounded;
                }
            } else if total_rows >= n_slots + min_extra_anchor {
                let anchor_est = self.anchor_us(n_slots);
                let raw_slope = (clamped_obs - anchor_est) / extra;
                if raw_slope.is_finite() {
                    let bounded = raw_slope.clamp(
                        self.base_1r_us * MIN_ROW_SLOPE_RATIO,
                        self.base_1r_us * MAX_ROW_SLOPE_RATIO,
                    );
                    let s_alpha = if self.observations < 16 { 0.30 } else { 0.15 };
                    self.row_slope_us[idx] =
                        (1.0 - s_alpha) * self.row_slope_us[idx] + s_alpha * bounded;
                }
            }
            self.last_n_by_bucket[idx] = n_slots;
            self.last_rows_by_bucket[idx] = total_rows;
            self.last_us_by_bucket[idx] = clamped_obs;
        }

        let implied_anchor = (clamped_obs - self.marginal_us(n_slots, total_rows) * extra)
            .max(self.base_1r_us * 0.5);
        let pred_anchor = self.anchor_us(n_slots).max(1.0);
        let scaled_anchor = implied_anchor * (self.anchor_us[idx] / pred_anchor);
        let alpha = if self.observations < 8 { 0.30 } else { 0.18 };
        self.anchor_us[idx] = (1.0 - alpha) * self.anchor_us[idx] + alpha * scaled_anchor;
        if idx == 0 {
            self.base_1r_us = self.anchor_us[0].max(1.0);
        }

        // Preserve non-decreasing anchor latency across slot counts.
        for i in (idx + 1)..VERIFY_ROW_BUCKETS.len() {
            if self.anchor_us[i] < self.anchor_us[i - 1] {
                self.anchor_us[i] = self.anchor_us[i - 1];
            }
        }
        for j in (1..=idx).rev() {
            if self.anchor_us[j - 1] > self.anchor_us[j] {
                self.anchor_us[j - 1] = self.anchor_us[j];
            }
        }
        self.observations += 1;
    }
}

#[inline]
fn nearest_slot_bucket(n_slots: u32) -> usize {
    let mut best_i = 0usize;
    let mut best_d = u32::MAX;
    for (i, &b) in VERIFY_ROW_BUCKETS.iter().enumerate() {
        let d = b.abs_diff(n_slots);
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn prior_anchor_ratio(n_slots: u32) -> f32 {
    let n = n_slots.max(1);
    let len = VERIFY_ROW_BUCKETS.len();
    if n <= VERIFY_ROW_BUCKETS[0] {
        return SLOT_ANCHOR_RATIOS[0];
    }
    for i in 1..len {
        let hi = VERIFY_ROW_BUCKETS[i];
        if n <= hi {
            let lo = VERIFY_ROW_BUCKETS[i - 1];
            let t = ((n - lo) as f32) / ((hi - lo) as f32);
            return SLOT_ANCHOR_RATIOS[i - 1]
                + t * (SLOT_ANCHOR_RATIOS[i] - SLOT_ANCHOR_RATIOS[i - 1]);
        }
    }
    let last = len - 1;
    let prev = len - 2;
    let slope = (SLOT_ANCHOR_RATIOS[last] - SLOT_ANCHOR_RATIOS[prev])
        / ((VERIFY_ROW_BUCKETS[last] - VERIFY_ROW_BUCKETS[prev]) as f32);
    SLOT_ANCHOR_RATIOS[last] + slope * ((n - VERIFY_ROW_BUCKETS[last]) as f32)
}

/// Zero-allocation marginal `dE(k)/dT` water-filling batch width allocator.
///
/// Starting from anchor-only rows (`total_rows = n`, `total_exp = n`), adds one draft row at a
/// time to the slot with highest marginal survival probability `surv_grid[i * surv_stride + k]`
/// while `best_gain / curve.marginal_us(n, total_rows) > cur_rate * 1.005`.
///
/// When `min_k_floor > 0` (sunk batched drafter pass already executed), guarantees that slots
/// with healthy first-token survival (`>= 0.25`) are not starved below `min_k_floor` while
/// staying within `max_batch_rows`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn allocate_batch_widths_marginal(
    curve: &VerifyLatencyCurve,
    available_widths: &[u32],
    surv_grid: &[f32],
    surv_stride: usize,
    max_batch_rows: usize,
    draft_us: f32,
    min_k_floor: u32,
    out_widths: &mut [u32],
) -> usize {
    let n = available_widths.len().min(out_widths.len());
    if n == 0 || surv_stride == 0 {
        return 0;
    }
    for w in &mut out_widths[..n] {
        *w = 0;
    }
    let n_u32 = n as u32;
    let mut total_rows = n_u32;
    let mut total_exp = n as f32;
    let budget = (max_batch_rows as u32).max(total_rows);
    let base_draft_us = draft_us.max(0.0);

    loop {
        if total_rows >= budget {
            break;
        }
        let cur_rate = total_exp / (base_draft_us + curve.verify_us(n_u32, total_rows)).max(1.0);
        let mut best_slot = n;
        let mut best_gain = 0.0f32;
        for i in 0..n {
            let cur_k = out_widths[i] as usize;
            let avail = (available_widths[i] as usize).min(surv_stride);
            if cur_k < avail {
                let idx = i * surv_stride + cur_k;
                if let Some(&gain) = surv_grid.get(idx)
                    && gain > best_gain
                {
                    best_gain = gain;
                    best_slot = i;
                }
            }
        }
        if best_slot >= n || best_gain <= 0.02 {
            break;
        }
        let marg_rate = best_gain / curve.marginal_us(n_u32, total_rows);
        if marg_rate <= cur_rate * 1.005 {
            break;
        }
        out_widths[best_slot] += 1;
        total_rows += 1;
        total_exp += best_gain;
    }

    if min_k_floor > 0 && total_rows < budget {
        for i in 0..n {
            let first_surv = surv_grid.get(i * surv_stride).copied().unwrap_or(0.0);
            if first_surv < 0.25 {
                continue;
            }
            let tgt = available_widths[i].min(min_k_floor).min(surv_stride as u32);
            while out_widths[i] < tgt && total_rows < budget {
                out_widths[i] += 1;
                total_rows += 1;
            }
        }
    }

    total_rows as usize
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_latency_curve_separates_slot_cost_from_row_slope() {
        let mut curve = VerifyLatencyCurve::new(100.0);
        // Simulate cold capture spike followed by real steady-state 1-slot and 32-slot steps.
        curve.observe(1, 8, 60_000.0);
        curve.observe(1, 8, 16_000.0);
        curve.observe(16, 16, 40_000.0);
        curve.observe(32, 32, 80_000.0);
        curve.observe(32, 96, 98_000.0);

        // Jumping n from 1 -> 16 -> 32 or draining n=8 -> n=7 must NOT inflate marginal_us.
        curve.observe(8, 28, 36_000.0);
        curve.observe(7, 24, 31_000.0);
        let m8 = curve.marginal_us(8, 24);
        let m16 = curve.marginal_us(16, 16);
        let m32 = curve.marginal_us(32, 64);
        assert!(m8 > 50.0 && m8 < 450.0, "unexpected marginal_us(8)={m8}");
        assert!(
            m16 > 50.0 && m16 < 450.0,
            "unexpected marginal_us(16)={m16}"
        );
        assert!(
            m32 > 50.0 && m32 < 450.0,
            "unexpected marginal_us(32)={m32}"
        );
        for w in VERIFY_ROW_BUCKETS.windows(2) {
            assert!(curve.anchor_us(w[1]) >= curve.anchor_us(w[0]));
        }
    }

    #[test]
    fn marginal_water_filling_scales_n8_n16_n32_without_starvation() {
        let mut curve = VerifyLatencyCurve::new(100.0);
        curve.observe(1, 1, 13_720.0);
        curve.observe(16, 16, 42_000.0);
        curve.observe(32, 32, 80_000.0);
        curve.observe(32, 84, 94_000.0);

        let stride = 7usize;

        // n=16 moderate acceptance (p=0.72) must NOT starve to k=0; should draft ~3-5 per slot.
        let avail16 = [7u32; 16];
        let mut surv16 = vec![0.0f32; 16 * stride];
        for i in 0..16 {
            let mut s = 1.0f32;
            for j in 0..stride {
                s *= 0.72;
                surv16[i * stride + j] = s;
            }
        }
        let mut out16 = [0u32; 16];
        let rows16 = allocate_batch_widths_marginal(
            &curve, &avail16, &surv16, stride, 256, 8_000.0, 2, &mut out16,
        );
        assert!(
            (64..=128).contains(&rows16),
            "n=16 moderate should allocate k=3..7 (got rows={rows16}, out={out16:?})"
        );

        // n=32 moderate acceptance (p=0.68): allocates k=3..6 (~128-224 rows), trimming low tail.
        let avail32 = [7u32; 32];
        let mut mod_surv = vec![0.0f32; 32 * stride];
        for i in 0..32 {
            let mut s = 1.0f32;
            for j in 0..stride {
                s *= 0.68;
                mod_surv[i * stride + j] = s;
            }
        }
        let mut mod_out = [0u32; 32];
        let mod_rows = allocate_batch_widths_marginal(
            &curve,
            &avail32,
            &mod_surv,
            stride,
            256,
            11_000.0,
            2,
            &mut mod_out,
        );
        assert!(
            (128..=224).contains(&mod_rows),
            "n=32 moderate should allocate k=3..6 (got rows={mod_rows}, out={mod_out:?})"
        );

        // n=32 high acceptance (p=0.92): keeps full wide drafts near 256-row ceiling.
        let mut hi_surv = vec![0.0f32; 32 * stride];
        for i in 0..32 {
            let mut s = 1.0f32;
            for j in 0..stride {
                s *= 0.92;
                hi_surv[i * stride + j] = s;
            }
        }
        let mut hi_out = [0u32; 32];
        let hi_rows = allocate_batch_widths_marginal(
            &curve,
            &avail32,
            &hi_surv,
            stride,
            256,
            11_000.0,
            2,
            &mut hi_out,
        );
        assert!(
            hi_rows >= 224,
            "high-acceptance n=32 should stay wide (got {hi_rows} rows, out={hi_out:?})"
        );
    }

    #[test]
    fn verify_latency_curve_resists_capture_spikes_and_recovers_slope() {
        let mut curve = VerifyLatencyCurve::new(100.0);
        for _ in 0..5 {
            curve.observe(1, 8, 12_000.0);
        }
        // Inject a cold HIP graph capture spike on a narrower row count and verify it does
        // not poison row_slope_us or leave last_us_by_bucket corrupted for subsequent steps.
        curve.observe(1, 4, 30_000.0);
        curve.observe(1, 8, 12_100.0);
        curve.observe(1, 5, 11_400.0);
        let m1 = curve.marginal_us(1, 8);
        assert!(m1 < 400.0, "capture spike poisoned marginal_us(1)={m1}");
    }

    #[test]
    fn verify_latency_curve_tracks_single_row_table_and_resists_capture_spikes() {
        let mut curve = VerifyLatencyCurve::new(100.0);
        for _ in 0..5 {
            curve.observe(1, 8, 12_500.0);
        }
        curve.observe(1, 4, 30_000.0);
        curve.observe(1, 4, 10_300.0);
        curve.observe(1, 1, 7_500.0);
        assert!((curve.verify_us(1, 1) - 7_500.0).abs() < 100.0);
        assert!((curve.verify_us(1, 4) - 10_300.0).abs() < 100.0);
        let v6 = curve.verify_us(1, 6);
        assert!(v6 > 11_000.0 && v6 < 11_800.0, "unexpected 1x6={v6}");
    }
}
