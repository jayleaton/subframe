//! Deterministic host-side SplitMix64 sampling over `RETURN_TOPK` + full-vocab `out_row_lse`.

/// Default deterministic seed used when a stochastic request omits an explicit `seed`.
pub const DEFAULT_SAMPLING_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Deterministic 64-bit SplitMix64 PRNG (zero allocations, identical across all platforms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)` using the top 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

/// Deterministically sample one token ID from descending top-K logits and exact `row_lse`.
///
/// Uses caller-owned `probs_scratch` (sized `>= top_ids.len()`) so this hot-path function
/// performs zero heap allocations.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sample_from_topk(
    top_ids: &[u32],
    top_logits: &[f32],
    row_lse: f32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rng: &mut SplitMix64,
    probs_scratch: &mut [f64],
) -> u32 {
    let k = top_ids.len().min(top_logits.len()).min(probs_scratch.len());
    if k == 0 {
        return 0;
    }
    if temperature <= 0.0 || !temperature.is_finite() || k == 1 {
        return top_ids[0];
    }

    let lse = f64::from(row_lse);
    let temp = f64::from(temperature).max(1e-6);
    let log_p0 = f64::from(top_logits[0]) - lse;
    let max_untemp_prob = log_p0.exp();
    let min_p_threshold = if min_p > 0.0 && min_p.is_finite() {
        f64::from(min_p) * max_untemp_prob
    } else {
        0.0
    };

    // Apply min_p filter (always retaining rank 0) and temperature-scaled softmax weights.
    let mut kept = 0usize;
    let mut weight_sum = 0.0f64;
    for i in 0..k {
        let log_p = f64::from(top_logits[i]) - lse;
        if i > 0 && min_p_threshold > 0.0 && log_p.exp() < min_p_threshold {
            break;
        }
        let w = ((log_p - log_p0) / temp).exp();
        probs_scratch[i] = w;
        weight_sum += w;
        kept = i + 1;
    }

    if kept <= 1 || weight_sum <= 0.0 || !weight_sum.is_finite() {
        return top_ids[0];
    }

    let inv_sum = 1.0 / weight_sum;
    for w in &mut probs_scratch[..kept] {
        *w *= inv_sum;
    }

    // Apply top_p nucleus cutoff (always retaining rank 0).
    let clamped_top_p = if top_p > 0.0 && top_p < 1.0 && top_p.is_finite() {
        f64::from(top_p)
    } else {
        1.0
    };
    let mut nucleus_len = 0usize;
    let mut nucleus_sum = 0.0f64;
    for &p in &probs_scratch[..kept] {
        nucleus_sum += p;
        nucleus_len += 1;
        if nucleus_sum >= clamped_top_p {
            break;
        }
    }

    let draw = rng.next_f64() * nucleus_sum;
    let mut acc = 0.0f64;
    for i in 0..nucleus_len {
        acc += probs_scratch[i];
        if draw < acc {
            return top_ids[i];
        }
    }
    top_ids[nucleus_len.saturating_sub(1)]
}

/// SplitMix64 bit-mixing finalizer shared across keyed stochastic sampling and draft proposal.
#[inline]
#[must_use]
pub const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Position-keyed base hash derived from `(seed, pos)`.
#[inline]
#[must_use]
pub const fn sampling_key_base(seed: u64, pos: u64) -> u64 {
    let s = splitmix64_mix(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    splitmix64_mix(s ^ pos.wrapping_mul(0xd1b5_4a32_d192_ed03))
}

/// Standard Gumbel(0, 1) variate `-ln(-ln(u))` keyed strictly by `(key_base, token_id)`.
#[inline]
#[must_use]
pub fn gumbel_keyed(key_base: u64, token_id: u32) -> f64 {
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    const HALF_ULP: f64 = 0.5 * SCALE;
    let bits = splitmix64_mix(key_base ^ u64::from(token_id));
    let u = ((bits >> 11) as f64) * SCALE + HALF_ULP;
    -(-u.ln()).ln()
}

/// Deterministically sample one token ID via position- and token-keyed Gumbel-Max over the
/// `min_p`/`top_p`-filtered top-K support.
///
/// By the Gumbel-Max theorem, `argmax_{i in S} (logit_i / T + G_i)` with i.i.d. `G_i ~ Gumbel(0, 1)`
/// draws from the exact categorical distribution `softmax(logit / T)` over `S`, while keeping
/// plain decode and speculative verify bit-identical and allowing coupled draft proposals.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sample_from_topk_keyed(
    top_ids: &[u32],
    top_logits: &[f32],
    row_lse: f32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    seed: u64,
    position: u64,
    probs_scratch: &mut [f64],
) -> u32 {
    let k = top_ids.len().min(top_logits.len()).min(probs_scratch.len());
    if k == 0 {
        return 0;
    }
    if temperature <= 0.0 || !temperature.is_finite() || k == 1 {
        return top_ids[0];
    }

    let lse = f64::from(row_lse);
    let temp = f64::from(temperature).max(1e-6);
    let log_p0 = f64::from(top_logits[0]) - lse;
    let max_untemp_prob = log_p0.exp();
    let min_p_threshold = if min_p > 0.0 && min_p.is_finite() {
        f64::from(min_p) * max_untemp_prob
    } else {
        0.0
    };

    let mut kept = 0usize;
    let mut weight_sum = 0.0f64;
    for i in 0..k {
        let log_p = f64::from(top_logits[i]) - lse;
        if i > 0 && min_p_threshold > 0.0 && log_p.exp() < min_p_threshold {
            break;
        }
        let w = ((log_p - log_p0) / temp).exp();
        probs_scratch[i] = w;
        weight_sum += w;
        kept = i + 1;
    }

    if kept <= 1 || weight_sum <= 0.0 || !weight_sum.is_finite() {
        return top_ids[0];
    }

    let inv_sum = 1.0 / weight_sum;
    let clamped_top_p = if top_p > 0.0 && top_p < 1.0 && top_p.is_finite() {
        f64::from(top_p)
    } else {
        1.0
    };
    let mut nucleus_len = 0usize;
    let mut nucleus_sum = 0.0f64;
    for &w in &probs_scratch[..kept] {
        nucleus_sum += w * inv_sum;
        nucleus_len += 1;
        if nucleus_sum >= clamped_top_p {
            break;
        }
    }
    if nucleus_len <= 1 {
        return top_ids[0];
    }

    let key_base = sampling_key_base(seed, position);
    let mut best_id = top_ids[0];
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..nucleus_len {
        let id = top_ids[i];
        let score = f64::from(top_logits[i]) / temp + gumbel_keyed(key_base, id);
        if score > best_score {
            best_score = score;
            best_id = id;
        }
    }
    best_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_is_deterministic_and_bounded() {
        let mut a = SplitMix64::new(12345);
        let mut b = SplitMix64::new(12345);
        let mut c = SplitMix64::new(12346);
        let seq_a: Vec<u64> = (0..16).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..16).map(|_| b.next_u64()).collect();
        let seq_c: Vec<u64> = (0..16).map(|_| c.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);

        for _ in 0..1000 {
            let v = a.next_f64();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn sampler_is_deterministic_per_seed_and_respects_greedy_and_min_p() {
        let ids = [10u32, 20, 30, 40, 50, 60];
        let logits = [5.0f32, 4.8, 4.6, 4.4, 1.0, -2.0];
        let max_l = 5.0f64;
        let lse = (max_l
            + logits
                .iter()
                .map(|&l| (f64::from(l) - max_l).exp())
                .sum::<f64>()
                .ln()) as f32;
        let mut scratch = [0.0f64; 8];

        // Greedy always returns rank 0.
        let mut r_g = SplitMix64::new(99);
        assert_eq!(
            sample_from_topk(&ids, &logits, lse, 0.0, 1.0, 0.0, &mut r_g, &mut scratch),
            10
        );

        // Identical seeds produce identical sequences; different seeds diverge.
        let mut r1 = SplitMix64::new(101);
        let mut r2 = SplitMix64::new(101);
        let mut r3 = SplitMix64::new(202);
        let s1: Vec<u32> = (0..32)
            .map(|_| sample_from_topk(&ids, &logits, lse, 0.9, 0.95, 0.05, &mut r1, &mut scratch))
            .collect();
        let s2: Vec<u32> = (0..32)
            .map(|_| sample_from_topk(&ids, &logits, lse, 0.9, 0.95, 0.05, &mut r2, &mut scratch))
            .collect();
        let s3: Vec<u32> = (0..32)
            .map(|_| sample_from_topk(&ids, &logits, lse, 0.9, 0.95, 0.05, &mut r3, &mut scratch))
            .collect();
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
        // min_p = 0.05 filters out logit 1.0 and -2.0 relative to 5.0 (exp(-4) ~= 0.018 < 0.05).
        assert!(s1.iter().all(|&t| t != 50 && t != 60));
    }

    #[test]
    fn keyed_gumbel_sampler_matches_exact_categorical_distribution() {
        let ids = [10u32, 20, 30, 40];
        let logits = [3.0f32, 2.3, 1.6, 0.2];
        let temp = 0.7f32;
        let max_l = 3.0f64;
        let lse = (max_l
            + logits
                .iter()
                .map(|&l| (f64::from(l) - max_l).exp())
                .sum::<f64>()
                .ln()) as f32;
        let mut scratch = [0.0f64; 8];

        let mut counts = [0u64; 4];
        let trials = 20_000u64;
        for pos in 0..trials {
            let tok = sample_from_topk_keyed(
                &ids,
                &logits,
                lse,
                temp,
                1.0,
                0.0,
                42,
                pos,
                &mut scratch,
            );
            let idx = ids.iter().position(|&id| id == tok).expect("valid id");
            counts[idx] += 1;
        }
        let exps: Vec<f64> = logits
            .iter()
            .map(|&l| (f64::from(l) / f64::from(temp)).exp())
            .collect();
        let sum: f64 = exps.iter().sum();
        for (i, &c) in counts.iter().enumerate() {
            let got = (c as f64) / (trials as f64);
            let want = exps[i] / sum;
            assert!(
                (got - want).abs() < 0.02,
                "idx {i}: got {got:.4} vs want {want:.4}"
            );
        }
    }
}
