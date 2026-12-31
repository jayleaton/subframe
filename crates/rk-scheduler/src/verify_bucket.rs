//! Zero-allocation bucketed multi-slot verify width allocation.
//!
//! Maps marginal `dE(k)/dT` water-filling widths onto compact canonical total-row buckets
//! `M = n * (k + 1)` aligned with `VERIFY_BATCH_WIDTH_RUNGS` (and uniform per-slot widths when
//! within tolerance of marginal expected throughput), preventing CUDA/HIP graph-cache thrashing
//! under concurrent bursts while respecting `max_batch_rows` / `max_verify_tokens`.

use crate::verify_budget::{VerifyLatencyCurve, allocate_batch_widths_marginal};

/// Canonical per-slot draft width rungs for multi-slot verify shape bucketing.
///
/// For `n > 1` concurrent slots, snapping total verify rows to `M = n * (r + 1)` collapses the
/// `(num_slots, total_tokens)` shape space to a compact set of prewarmable graph buckets while
/// aligning with `VL3_LADDER` (`{1, 3, 5, 7, 10, 14, 15}`) plus `0` and `2`.
pub const VERIFY_BATCH_WIDTH_RUNGS: [u32; 9] = [0, 1, 2, 3, 5, 7, 10, 14, 15];

/// Minimum ratio of uniform-width expected tokens to marginal expected tokens required to
/// equalize per-slot widths to a uniform `k` at the same canonical total row count.
const UNIFORM_EQUALIZE_MIN_RATIO: f32 = 0.985;

#[inline]
fn is_canonical_verify_bucket(n: usize, rows: usize, budget: usize, cap_rows: usize) -> bool {
    if rows < n || rows > cap_rows {
        return false;
    }
    if rows == n {
        return true;
    }
    if rows.is_multiple_of(n) {
        let k = (rows / n) - 1;
        if VERIFY_BATCH_WIDTH_RUNGS
            .iter()
            .any(|&rung| rung as usize == k)
        {
            return true;
        }
        // Support cores advertising max_draft_width > 15 with 8-token coarse rungs.
        if k > 15 && k % 8 == 7 {
            return true;
        }
        // Allow the largest uniform multiple of `n` fitting inside `budget` as the top bucket.
        let max_uniform = (budget / n) * n;
        if rows == max_uniform {
            return true;
        }
    }
    // When `budget` is too tight for `2 * n`, allow `budget.min(cap_rows)` so speculation is not
    // forced to width 0 across the entire batch.
    budget < n.saturating_mul(2) && rows == budget.min(cap_rows)
}

#[inline]
fn floor_canonical_bucket(n: usize, target_rows: usize, budget: usize, cap_rows: usize) -> usize {
    let clamped = target_rows.clamp(n, cap_rows);
    for rows in clamped..=cap_rows {
        if is_canonical_verify_bucket(n, rows, budget, cap_rows) {
            return rows;
        }
    }
    for rows in (n..=clamped).rev() {
        if is_canonical_verify_bucket(n, rows, budget, cap_rows) {
            return rows;
        }
    }
    n
}

#[inline]
fn expected_tokens_for_widths(widths: &[u32], surv_grid: &[f32], surv_stride: usize) -> f32 {
    let mut exp = widths.len() as f32;
    for (i, &w) in widths.iter().enumerate() {
        let base = i * surv_stride;
        for j in 0..(w as usize).min(surv_stride) {
            exp += surv_grid.get(base + j).copied().unwrap_or(0.0);
        }
    }
    exp
}

/// Compute the per-slot `CopyIndex` graft width ceiling.
///
/// Uncaps `CopyIndex::graft_tail` from `step1_width` up to `rem_cap` (`min(rem - 1, max_w)`)
/// while honoring explicit `SchedulerPolicy::select_draft_width` reductions (`desired == 0` or
/// `desired < default_width`) and single-slot `verify_budget`.
#[inline]
pub(crate) fn compute_graft_cap(
    desired: u32,
    default_width: u32,
    rem_cap: u32,
    n: usize,
    verify_budget: usize,
) -> u32 {
    let mut cap = if desired == 0 {
        0
    } else if desired < default_width {
        desired
    } else {
        rem_cap
    };
    if n == 1 {
        cap = cap.min(verify_budget.saturating_sub(1) as u32);
    }
    cap
}

/// Fill geometric survival probabilities `p^1, p^2, ..., p^avail` into `surv_grid[grid_base..]`.
#[inline]
pub(crate) fn fill_geometric_surv(
    surv_grid: &mut [f32],
    grid_base: usize,
    avail: usize,
    slot_p: f32,
) {
    let mut surv = 1.0f32;
    for j in 0..avail {
        surv *= slot_p;
        surv_grid[grid_base + j] = surv;
    }
}

/// Count matching greedy draft prefix tokens against target argmax outputs.
#[inline]
pub(crate) fn match_greedy_drafts(drafts: &[u32], targets: &[u32]) -> usize {
    let mut acc = 0usize;
    let lim = drafts.len().min(targets.len());
    while acc < lim && drafts[acc] == targets[acc] {
        acc += 1;
    }
    acc
}

/// Zero-allocation bucketed marginal `dE(k)/dT` batch width allocator for `SF_STEP_VERIFY_REPLAY`.
///
/// For `n == 1`, delegates directly to [`allocate_batch_widths_marginal`].
/// For `n > 1`, sweeps marginal water-filling allocations across canonical total-row buckets
/// (`M = n * (r + 1)` for `r` in [`VERIFY_BATCH_WIDTH_RUNGS`], plus the largest uniform ceiling
/// `<= max_batch_rows`), picks the renewal-rate-maximizing bucket `>= min_k_floor`, and equalizes
/// per-slot widths to uniform `k` whenever all slots have capacity and uniformity stays within
/// 1.5% of the marginal expected accepted tokens.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn allocate_batch_widths_bucketed(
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
    if n == 1 {
        return allocate_batch_widths_marginal(
            curve,
            available_widths,
            surv_grid,
            surv_stride,
            max_batch_rows,
            draft_us,
            min_k_floor,
            out_widths,
        );
    }

    for w in &mut out_widths[..n] {
        *w = 0;
    }

    let budget = max_batch_rows.max(n);
    let mut avail_sum = n;
    for &aw in &available_widths[..n] {
        avail_sum = avail_sum.saturating_add((aw as usize).min(surv_stride));
    }
    let cap_rows = budget.min(avail_sum);
    if cap_rows <= n {
        return n;
    }

    let mut raw_floor_rows = n;
    if min_k_floor > 0 {
        for (i, &aw) in available_widths[..n].iter().enumerate() {
            let first_surv = surv_grid.get(i * surv_stride).copied().unwrap_or(0.0);
            if first_surv >= 0.25 {
                let add = aw.min(min_k_floor).min(surv_stride as u32) as usize;
                raw_floor_rows = raw_floor_rows.saturating_add(add);
            }
        }
    }
    let floor_bucket = floor_canonical_bucket(n, raw_floor_rows, budget, cap_rows);

    let n_u32 = n as u32;
    let base_draft_us = draft_us.max(0.0);
    let mut total_rows = n;
    let mut total_exp = n as f32;
    let mut best_bucket_rows = n;
    let mut best_bucket_rate = -1.0f32;
    let mut past_marginal_peak = false;

    loop {
        if total_rows >= floor_bucket && is_canonical_verify_bucket(n, total_rows, budget, cap_rows)
        {
            let step_us = (base_draft_us + curve.verify_us(n_u32, total_rows as u32)).max(1.0);
            let rate = total_exp / step_us;
            if rate > best_bucket_rate {
                best_bucket_rate = rate;
                best_bucket_rows = total_rows;
            }
            if past_marginal_peak {
                break;
            }
        }

        if total_rows >= cap_rows {
            break;
        }

        let mut best_slot = n;
        let mut best_gain = -1.0f32;
        for i in 0..n {
            let cur_k = out_widths[i] as usize;
            let avail = (available_widths[i] as usize).min(surv_stride);
            if cur_k < avail {
                let gain = surv_grid
                    .get(i * surv_stride + cur_k)
                    .copied()
                    .unwrap_or(0.0);
                if gain > best_gain {
                    best_gain = gain;
                    best_slot = i;
                }
            }
        }
        if best_slot >= n {
            break;
        }

        if total_rows >= floor_bucket && !past_marginal_peak {
            let step_us = (base_draft_us + curve.verify_us(n_u32, total_rows as u32)).max(1.0);
            let cur_rate = total_exp / step_us;
            let marg_rate = best_gain / curve.marginal_us(n_u32, total_rows as u32);
            if best_gain <= 0.02 || marg_rate <= cur_rate * 1.005 {
                past_marginal_peak = true;
                if best_gain <= 0.02 && is_canonical_verify_bucket(n, total_rows, budget, cap_rows)
                {
                    break;
                }
            }
        }

        out_widths[best_slot] += 1;
        total_rows += 1;
        total_exp += best_gain.max(0.0);
    }

    if best_bucket_rate < 0.0 {
        best_bucket_rows = floor_canonical_bucket(n, total_rows, budget, cap_rows);
    }

    // Trim excess rows from the lowest-survival positions back to `best_bucket_rows`.
    while total_rows > best_bucket_rows {
        let mut worst_slot = n;
        let mut worst_gain = f32::INFINITY;
        let mut worst_width = 0u32;
        for (i, &w) in out_widths.iter().enumerate().take(n) {
            if w == 0 {
                continue;
            }
            let gain = surv_grid
                .get(i * surv_stride + (w as usize - 1))
                .copied()
                .unwrap_or(0.0);
            if gain < worst_gain - 1e-6 || ((gain - worst_gain).abs() <= 1e-6 && w > worst_width) {
                worst_gain = gain;
                worst_width = w;
                worst_slot = i;
            }
        }
        if worst_slot >= n {
            break;
        }
        out_widths[worst_slot] -= 1;
        total_rows -= 1;
    }

    // Equalize to uniform per-slot width `k` when feasible and within 1.5% of marginal E[tokens].
    if total_rows.is_multiple_of(n) {
        let k_unif = (total_rows / n - 1) as u32;
        let all_fit = available_widths[..n]
            .iter()
            .all(|&aw| aw.min(surv_stride as u32) >= k_unif);
        if all_fit {
            let marg_exp = expected_tokens_for_widths(&out_widths[..n], surv_grid, surv_stride);
            let mut unif_exp = n as f32;
            for i in 0..n {
                let base = i * surv_stride;
                for j in 0..(k_unif as usize) {
                    unif_exp += surv_grid.get(base + j).copied().unwrap_or(0.0);
                }
            }
            if unif_exp >= marg_exp * UNIFORM_EQUALIZE_MIN_RATIO {
                out_widths[..n].fill(k_unif);
            }
        }
    }

    total_rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_surv(probs: &[f32], stride: usize) -> Vec<f32> {
        let mut grid = vec![0.0f32; probs.len() * stride];
        for (i, &p) in probs.iter().enumerate() {
            let mut s = 1.0f32;
            for j in 0..stride {
                s *= p;
                grid[i * stride + j] = s;
            }
        }
        grid
    }

    fn realistic_curve() -> VerifyLatencyCurve {
        let mut curve = VerifyLatencyCurve::new(100.0);
        curve.observe(1, 1, 13_720.0);
        curve.observe(8, 8, 25_000.0);
        curve.observe(8, 64, 39_000.0);
        curve.observe(16, 16, 42_000.0);
        curve.observe(32, 32, 80_000.0);
        curve.observe(32, 84, 94_000.0);
        curve
    }

    #[test]
    fn burst_c4_to_c8_emits_uniform_canonical_buckets_and_respects_max_verify_tokens() {
        let curve = realistic_curve();
        let stride = 7usize;

        // c=8 slightly varying realistic acceptance rates: must equalize to uniform canonical bucket.
        let probs8 = [0.68, 0.72, 0.75, 0.70, 0.74, 0.69, 0.76, 0.71];
        let surv8 = make_surv(&probs8, stride);
        let avail8 = [7u32; 8];
        let mut out8 = [0u32; 8];
        let rows8 = allocate_batch_widths_bucketed(
            &curve, &avail8, &surv8, stride, 64, 3_000.0, 1, &mut out8,
        );
        assert_eq!(
            rows8 % 8,
            0,
            "c=8 total_rows={rows8} must be a multiple of 8"
        );
        assert!(rows8 <= 64);
        assert!(
            out8.iter().all(|&w| w == out8[0]),
            "comparable c=8 slots should equalize to uniform widths, got {out8:?}"
        );
        let k8 = out8[0];
        assert!(
            VERIFY_BATCH_WIDTH_RUNGS.contains(&k8),
            "uniform width {k8} must lie on canonical rung list"
        );
        assert!(
            k8 >= 3,
            "moderate acceptance should keep wide drafts, got k={k8}"
        );

        // Tighter max_verify_tokens = 40 -> top bucket 40 (uniform k=4), never exceeds 40.
        let hi_probs = [0.90; 8];
        let hi_surv = make_surv(&hi_probs, stride);
        let mut capped = [0u32; 8];
        let capped_rows = allocate_batch_widths_bucketed(
            &curve,
            &avail8,
            &hi_surv,
            stride,
            40,
            3_000.0,
            1,
            &mut capped,
        );
        assert_eq!(capped_rows, 40);
        assert_eq!(capped, [4; 8]);

        // Awkward non-multiple max_verify_tokens = 44 -> snaps cleanly to 40 (uniform k=4 <= 44).
        let mut capped44 = [0u32; 8];
        let rows44 = allocate_batch_widths_bucketed(
            &curve,
            &avail8,
            &hi_surv,
            stride,
            44,
            3_000.0,
            1,
            &mut capped44,
        );
        assert!(rows44 <= 44 && rows44.is_multiple_of(8), "rows44={rows44}");
        assert_eq!(capped44, [4; 8]);
    }

    #[test]
    fn bimodal_and_finishing_slots_hit_canonical_bucket_without_acceptance_loss() {
        let curve = realistic_curve();
        let stride = 7usize;

        // 1. Strongly bimodal c=8 (4 high-acceptance + 4 low-acceptance): must preserve wide
        //    drafts on high-acceptance slots while landing on an exact canonical total_rows bucket.
        let bimodal = [0.92, 0.91, 0.90, 0.92, 0.15, 0.15, 0.15, 0.15];
        let surv_bi = make_surv(&bimodal, stride);
        let avail8 = [7u32; 8];
        let mut out_bi = [0u32; 8];
        let rows_bi = allocate_batch_widths_bucketed(
            &curve,
            &avail8,
            &surv_bi,
            stride,
            64,
            3_000.0,
            1,
            &mut out_bi,
        );
        assert_eq!(
            rows_bi % 8,
            0,
            "bimodal batch must still hit canonical bucket: {rows_bi}"
        );
        assert!(
            out_bi[..4].iter().all(|&w| w >= 5) && out_bi[..4].iter().sum::<u32>() >= 24,
            "high-acceptance slots must not be cut down by low-acceptance peers: {out_bi:?}"
        );
        assert!(
            out_bi[4..].iter().all(|&w| w <= 2),
            "low-acceptance slots must not waste rows: {out_bi:?}"
        );

        // 2. Finishing slot (avail[7] = 1) alongside 7 healthy slots: must never starve the
        //    7 healthy slots down to k=1 AND must still hit a canonical bucket <= 64.
        let avail_fin = [7u32, 7, 7, 7, 7, 7, 7, 1];
        let surv_fin = make_surv(&[0.82; 8], stride);
        let mut out_fin = [0u32; 8];
        let rows_fin = allocate_batch_widths_bucketed(
            &curve,
            &avail_fin,
            &surv_fin,
            stride,
            64,
            3_000.0,
            1,
            &mut out_fin,
        );
        assert_eq!(
            rows_fin % 8,
            0,
            "finishing batch must hit canonical bucket: {rows_fin}"
        );
        assert!(out_fin[7] <= 1);
        assert!(
            out_fin[..7].iter().all(|&w| w >= 4),
            "finishing slot must not drag healthy slots down: {out_fin:?}"
        );
    }

    #[test]
    fn bucketed_shape_cardinality_stays_compact_across_c4_to_c8_sweeps() {
        let curve = realistic_curve();
        let stride = 7usize;
        let mut seen_shapes = std::collections::BTreeSet::new();
        for n in 2..=8usize {
            let avail = vec![7u32; n];
            let mut out = vec![0u32; n];
            for step in 0..40usize {
                let mut probs = Vec::with_capacity(n);
                for i in 0..n {
                    let p = 0.20 + (((step * 17 + i * 29) % 75) as f32) / 100.0;
                    probs.push(p);
                }
                let surv = make_surv(&probs, stride);
                let rows = allocate_batch_widths_bucketed(
                    &curve, &avail, &surv, stride, 64, 3_000.0, 1, &mut out,
                );
                assert!(rows >= n && rows <= 64);
                assert_eq!(rows % n, 0);
                seen_shapes.insert((n, rows));
            }
        }
        // Across 7 batch sizes (n=2..8) x 6 canonical rungs <= 7, at most 42 distinct shapes
        // (vs 252+ ragged shapes without bucketing).
        assert!(
            seen_shapes.len() <= 42,
            "too many verify shapes ({}): {seen_shapes:?}",
            seen_shapes.len()
        );
    }
}
