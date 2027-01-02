//! Argument parsing, independent-reference enforcement, KL math, and regime scoring for `kl-eval`.

use crate::kl_eval::{
    DEFAULT_RELEASE_MIN_TOP_K, DEFAULT_RELEASE_MIN_TOP1_RATE, KlArgs, RowKlSample,
    TeacherForceTrace, TopKRow,
};
use crate::kl_eval_io::normalize_http_url;
use crate::kl_eval_regime::{RegimeKind, RegimeSpec};
use crate::provenance::{RELEASE_MIN_SCORED_POSITIONS, core_build_sha256, is_valid_sha256_hex};
use crate::topology::try_parse_topology_flag;
use crate::{next_arg, parse_u32, parse_u64, parse_usize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    let v = val
        .parse::<f64>()
        .map_err(|_| format!("invalid float `{val}` for {flag}"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("{flag} must be a finite non-negative float"));
    }
    Ok(v)
}

pub(crate) fn parse_args(args: &[String]) -> Result<Option<KlArgs>, String> {
    let mut cfg = KlArgs::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, a)?.into()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-core" => cfg.ref_core = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-logits" => cfg.ref_logits = Some(next_arg(args, &mut i, a)?.into()),
            "--url" => cfg.url = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-url" => cfg.ref_url = Some(next_arg(args, &mut i, a)?.into()),
            "--mode" => cfg.mode = next_arg(args, &mut i, a)?.into(),
            "--regimes" => {
                for item in next_arg(args, &mut i, a)?.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        cfg.regimes.push(t.to_string());
                    }
                }
            }
            "--release-matrix" => cfg.release_matrix = true,
            "--allow-self-reference" => cfg.allow_self_reference = true,
            "--tokens" => {
                cfg.tokens = parse_usize(next_arg(args, &mut i, a)?, a)?;
                cfg.tokens_explicit = true;
            }
            "--tokens-file" => cfg.tokens_file = Some(next_arg(args, &mut i, a)?.into()),
            "--prompt-file" => cfg.prompt_file = Some(next_arg(args, &mut i, a)?.into()),
            "--tokenizer" => cfg.tokenizer = Some(next_arg(args, &mut i, a)?.into()),
            "--chunk-size" => cfg.chunk_size = Some(parse_u32(next_arg(args, &mut i, a)?, a)?),
            "--batch-size" | "--slots" => {
                cfg.batch_size = Some(parse_usize(next_arg(args, &mut i, a)?, a)?);
            }
            "--eval-tail" => cfg.eval_tail = Some(parse_usize(next_arg(args, &mut i, a)?, a)?),
            "--top-k" => cfg.top_k = parse_u32(next_arg(args, &mut i, a)?, a)?,
            "--device" => cfg.device = Some(parse_u32(next_arg(args, &mut i, a)?, a)?),
            "--deterministic" => cfg.deterministic = Some(true),
            "--model" => cfg.model = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-model" => cfg.ref_model = Some(next_arg(args, &mut i, a)?.into()),
            "--seed" => cfg.seed = Some(parse_u64(next_arg(args, &mut i, a)?, a)?),
            "--max-mean-kl" => cfg.max_mean_kl = parse_f64(next_arg(args, &mut i, a)?, a)?,
            "--max-p99-kl" => cfg.max_p99_kl = parse_f64(next_arg(args, &mut i, a)?, a)?,
            "--max-peak-kl" => cfg.max_peak_kl = parse_f64(next_arg(args, &mut i, a)?, a)?,
            "--max-tail-kl" => cfg.max_tail_kl = parse_f64(next_arg(args, &mut i, a)?, a)?,
            "--min-top1-rate" => {
                cfg.min_top1_rate = parse_f64(next_arg(args, &mut i, a)?, a)?;
                cfg.min_top1_explicit = true;
                if cfg.min_top1_rate > 1.0 {
                    return Err("--min-top1-rate must be <= 1.0".into());
                }
            }
            "--min-scored-positions" => {
                cfg.min_scored_positions = Some(parse_usize(next_arg(args, &mut i, a)?, a)?);
            }
            "--precision-matrix" => {
                cfg.precision_matrix = Some(next_arg(args, &mut i, a)?.into());
            }
            "--out" => cfg.out = Some(next_arg(args, &mut i, a)?.into()),
            "--json" => {}
            "--help" | "-h" => return Ok(None),
            other => {
                if !try_parse_topology_flag(args, &mut i, &mut cfg.topology)? {
                    return Err(format!("unknown `subframe kl-eval` option `{other}`"));
                }
            }
        }
        i += 1;
    }

    if cfg.release_matrix && cfg.allow_self_reference {
        return Err("--release-matrix cannot be combined with --allow-self-reference".into());
    }
    if cfg.release_matrix {
        if !cfg.tokens_explicit && cfg.tokens_file.is_none() && cfg.prompt_file.is_none() {
            cfg.tokens = RELEASE_MIN_SCORED_POSITIONS + 16;
        }
        if !cfg.min_top1_explicit {
            cfg.min_top1_rate = DEFAULT_RELEASE_MIN_TOP1_RATE;
        }
        if cfg.top_k < DEFAULT_RELEASE_MIN_TOP_K {
            return Err(format!(
                "--release-matrix requires --top-k >= {DEFAULT_RELEASE_MIN_TOP_K} (got {})",
                cfg.top_k
            ));
        }
    }
    let ref_sources = usize::from(cfg.ref_logits.is_some())
        + usize::from(cfg.ref_core.is_some())
        + usize::from(cfg.ref_url.is_some());
    if ref_sources > 1 {
        return Err("specify only one of --ref-logits, --ref-core, or --ref-url".into());
    }
    if cfg.regimes.is_empty() && !cfg.release_matrix {
        RegimeSpec::from_single_mode(&cfg)?;
    } else {
        for r in &cfg.regimes {
            RegimeSpec::parse(r)?;
        }
    }
    if cfg.tokens_file.is_some() && cfg.prompt_file.is_some() {
        return Err("cannot pass both --tokens-file and --prompt-file".into());
    }
    if cfg.tokens == 0 || cfg.top_k == 0 {
        return Err("--tokens and --top-k must both be >= 1".into());
    }
    if cfg.chunk_size == Some(0) || cfg.eval_tail == Some(0) || cfg.batch_size == Some(0) {
        return Err("--chunk-size, --eval-tail, and --batch-size must be >= 1".into());
    }
    Ok(Some(cfg))
}

fn validate_log_probs(
    label: &str,
    row: &TopKRow,
    vocab: Option<u32>,
    need_mass: bool,
) -> Result<Vec<(u32, f64, f64)>, String> {
    if row.top_ids.is_empty() || row.top_ids.len() != row.top_logits.len() {
        return Err(format!("{label} empty or mismatched top-K widths"));
    }
    if !row.row_lse.is_finite() {
        return Err(format!("{label} non-finite row_lse"));
    }
    let lse = f64::from(row.row_lse);
    let mut seen = HashSet::with_capacity(row.top_ids.len());
    let mut out = Vec::with_capacity(row.top_ids.len());
    let mut prob_sum = 0.0f64;
    for (j, (&id, &logit)) in row.top_ids.iter().zip(row.top_logits.iter()).enumerate() {
        if vocab.is_some_and(|v| id >= v) {
            return Err(format!("{label} top_ids[{j}]={id} out of vocab"));
        }
        if !seen.insert(id) {
            return Err(format!("{label} duplicate token id {id}"));
        }
        if !logit.is_finite() {
            return Err(format!("{label} non-finite logit at {j}"));
        }
        let lp = f64::from(logit) - lse;
        let prob = lp.exp();
        if !lp.is_finite() || !prob.is_finite() {
            return Err(format!("{label} non-finite prob at {j}"));
        }
        prob_sum += prob;
        out.push((id, lp, prob));
    }
    if !prob_sum.is_finite() || prob_sum > 1.0 + 1e-2 {
        return Err(format!("{label} prob sum {prob_sum} > 1.0"));
    }
    if need_mass && prob_sum <= 0.0 {
        return Err(format!("{label} zero probability mass on top-K"));
    }
    Ok(out)
}

/// Fail-closed float64 top-K truncated KL approximation (`KL(ref || cand)`) for one row.
pub(crate) fn row_top_and_kld(
    reference: &TopKRow,
    candidate: &TopKRow,
    ref_vocab: Option<u32>,
    cand_vocab: Option<u32>,
) -> Result<RowKlSample, String> {
    let ref_entries = validate_log_probs("reference", reference, ref_vocab, true)?;
    let cand_entries = validate_log_probs("candidate", candidate, cand_vocab, false)?;
    if ref_entries.len() != cand_entries.len() {
        return Err("top-K width mismatch between reference and candidate".into());
    }
    let mut cand_map = HashMap::with_capacity(cand_entries.len());
    let mut cand_min_lp = f64::INFINITY;
    for &(id, lp, _) in &cand_entries {
        cand_min_lp = cand_min_lp.min(lp);
        cand_map.insert(id, lp);
    }
    let fallback_lp = cand_min_lp - 2.0;
    if !fallback_lp.is_finite() {
        return Err("non-finite candidate fallback log-probability".into());
    }
    let (mut p_sum, mut q_sum, mut kl, mut miss) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for &(id, log_p, p) in &ref_entries {
        let log_q = cand_map.get(&id).copied().unwrap_or_else(|| {
            miss += 1;
            fallback_lp
        });
        let q = log_q.exp();
        if !q.is_finite() {
            return Err("non-finite candidate probability".into());
        }
        if p > 0.0 {
            p_sum += p;
            q_sum += q;
            kl += p * (log_p - log_q);
        }
    }
    let p_tail = (1.0 - p_sum).max(0.0);
    let tail_kl = if p_tail > 1e-12 {
        let tk = p_tail * (p_tail.ln() - (1.0 - q_sum).max(1e-12).ln());
        kl += tk;
        tk.max(0.0)
    } else {
        0.0
    };
    if !kl.is_finite() || kl < -1e-4 {
        return Err(format!(
            "invalid KL divergence {kl}; check logits and row_lse"
        ));
    }
    Ok(RowKlSample {
        kl: if kl < 1e-12 { 0.0 } else { kl },
        tail_kl: if tail_kl < 1e-12 { 0.0 } else { tail_kl },
        missing_support: miss,
        ref_support: ref_entries.len(),
    })
}

fn percentile_f64(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let last = sorted.len() - 1;
    sorted[((last as f64) * pct).round().min(last as f64) as usize]
}

pub(crate) fn validate_reference_args(cfg: &KlArgs, cand_core: &str) -> Result<(), String> {
    if cfg.allow_self_reference {
        return Ok(());
    }
    if cfg.url.is_none() && cand_core == "mock" {
        return Err(
            "candidate `mock` core is forbidden without --allow-self-reference; pass a real --core or --url (or --allow-self-reference for SELF_CONSISTENCY_ONLY diagnostics)"
                .into(),
        );
    }
    if cfg.ref_logits.is_none() && cfg.ref_core.is_none() && cfg.ref_url.is_none() {
        return Err(
            "independent reference required: pass --ref-logits <file>, --ref-core <independent-core>, or --ref-url <url> --ref-model <id> (never defaults to mock or candidate; use --allow-self-reference only for SELF_CONSISTENCY_ONLY diagnostics)"
                .into(),
        );
    }
    if let Some(rc) = cfg.ref_core.as_deref() {
        if rc == "mock" {
            return Err(
                "--ref-core mock is forbidden without --allow-self-reference (mock is not an independent reference)"
                    .into(),
            );
        }
        if cfg.url.is_none() {
            let cp = std::fs::canonicalize(Path::new(cand_core)).ok();
            let rp = std::fs::canonicalize(Path::new(rc)).ok();
            if cp.is_some() && cp == rp {
                return Err(
                    "--ref-core resolves to the same library as candidate --core (self-reference/symlink rejected; pass --allow-self-reference for SELF_CONSISTENCY_ONLY diagnostics)"
                        .into(),
                );
            }
            if let (Ok(c_sha), Ok(r_sha)) = (core_build_sha256(cand_core), core_build_sha256(rc))
                && c_sha == r_sha
            {
                return Err(format!(
                    "--ref-core has identical binary SHA-256 ({c_sha}) as candidate --core (copy/hardlink self-reference rejected)"
                ));
            }
        }
    }
    if let Some(ru) = cfg.ref_url.as_deref() {
        if cfg
            .ref_model
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            return Err(
                "--ref-url requires an explicit --ref-model <id> to verify independent reference identity"
                    .into(),
            );
        }
        let (_, _, ref_canon) = normalize_http_url(ru)?;
        if let Some(cu) = cfg.url.as_deref() {
            let (_, _, cand_canon) = normalize_http_url(cu)?;
            if cand_canon == ref_canon {
                return Err(format!(
                    "--ref-url `{ru}` normalizes to the same endpoint as candidate --url `{cu}` ({cand_canon}); self-reference rejected"
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn verify_independent_traces(
    cand: &TeacherForceTrace,
    refr: &TeacherForceTrace,
    cfg: &KlArgs,
) -> Result<(), String> {
    if cfg.allow_self_reference {
        return Ok(());
    }
    for (label, tr) in [("candidate", cand), ("reference", refr)] {
        if tr.backend.trim().is_empty() || tr.backend.eq_ignore_ascii_case("unknown") {
            return Err(format!("{label} has missing or unverifiable `backend`"));
        }
        if tr.backend.eq_ignore_ascii_case("cpu_mock") {
            return Err(format!(
                "{label} backend `cpu_mock` is forbidden in release quality mode"
            ));
        }
        if tr.model_id.trim().is_empty() || tr.model_id.eq_ignore_ascii_case("unknown") {
            return Err(format!("{label} has missing or unverifiable `model_id`"));
        }
        if !is_valid_sha256_hex(tr.build_sha256.as_deref().unwrap_or("")) {
            return Err(format!(
                "{label} missing verifiable 64-hex `build_sha256` provenance"
            ));
        }
        if tr
            .backend_identity
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            return Err(format!("{label} missing verifiable `backend_identity`"));
        }
    }
    if cand.build_sha256 == refr.build_sha256 {
        return Err(format!(
            "candidate and reference share identical build_sha256 `{}` (circular/self-reference rejected)",
            cand.build_sha256.as_deref().unwrap_or("")
        ));
    }
    if cand.backend_identity == refr.backend_identity {
        return Err(format!(
            "candidate and reference share identical backend_identity `{}` (self-reference rejected)",
            cand.backend_identity.as_deref().unwrap_or("")
        ));
    }
    if let (Some(cs), Some(rs)) = (&cand.server_instance_id, &refr.server_instance_id)
        && cs == rs
    {
        return Err(format!(
            "candidate and reference URLs served by the same server_instance_id `{cs}` (alias/proxy self-reference rejected)"
        ));
    }
    if cfg.ref_url.is_some()
        && let Some(want_model) = cfg.ref_model.as_deref()
        && refr.model_id != want_model
    {
        return Err(format!(
            "--ref-model `{want_model}` does not match reference endpoint model_id `{}`",
            refr.model_id
        ));
    }
    Ok(())
}

pub(crate) struct RegimeScore {
    pub(crate) entry: Value,
    pub(crate) failures: Vec<String>,
    pub(crate) mean_kl: f64,
    pub(crate) p95_kl: f64,
    pub(crate) p99_kl: f64,
    pub(crate) peak_kl: f64,
    pub(crate) tail_kl_mean: f64,
    pub(crate) tail_kl_peak: f64,
    pub(crate) bit_identical: bool,
    pub(crate) top1: usize,
    pub(crate) n: usize,
    pub(crate) miss_c: usize,
    pub(crate) miss_r: usize,
    pub(crate) ref_e: usize,
}

pub(crate) fn score_regime(
    spec: &RegimeSpec,
    eval_start: usize,
    cand: &TeacherForceTrace,
    refr: &TeacherForceTrace,
    cfg: &KlArgs,
    required_min_scored: usize,
) -> Result<RegimeScore, String> {
    if cand.rows.len() != refr.rows.len() {
        return Err(format!(
            "regime `{}` row count mismatch: cand={}, ref={}",
            spec.name,
            cand.rows.len(),
            refr.rows.len()
        ));
    }
    if cand.rows.is_empty() {
        return Err(format!("regime `{}` produced 0 scored rows", spec.name));
    }
    let n = cand.rows.len();
    let mut kls = Vec::with_capacity(n);
    let mut tail_kls = Vec::with_capacity(n);
    let (mut top1, mut miss_c, mut miss_r, mut ref_e) = (0, 0, 0, 0);
    let mut all_ids_eq = true;
    for (i, (r, c)) in refr.rows.iter().zip(cand.rows.iter()).enumerate() {
        let s = row_top_and_kld(r, c, refr.vocab_size, cand.vocab_size)
            .map_err(|e| format!("regime `{}` row {i}: {e}", spec.name))?;
        kls.push(s.kl);
        tail_kls.push(s.tail_kl);
        miss_c += s.missing_support;
        miss_r += usize::from(s.missing_support > 0);
        ref_e += s.ref_support;
        top1 += usize::from(r.top_ids[0] == c.top_ids[0]);
        if r.top_ids != c.top_ids || s.kl != 0.0 {
            all_ids_eq = false;
        }
    }
    let mean_kl = kls.iter().sum::<f64>() / (n as f64);
    let tail_kl_mean = tail_kls.iter().sum::<f64>() / (n as f64);
    kls.sort_by(f64::total_cmp);
    tail_kls.sort_by(f64::total_cmp);
    let peak_kl = kls.last().copied().unwrap_or(0.0);
    let p95_kl = percentile_f64(&kls, 0.95);
    let p99_kl = percentile_f64(&kls, 0.99);
    let tail_kl_peak = tail_kls.last().copied().unwrap_or(0.0);
    let top1_rate = (top1 as f64) / (n as f64);

    let mut reg_failures = Vec::new();
    if n < required_min_scored {
        reg_failures.push(format!(
            "regime `{}` tokens_compared={n} < required {required_min_scored}",
            spec.name
        ));
    }
    if cfg.release_matrix && eval_start == 0 {
        reg_failures.push(format!(
            "regime `{}` has eval_start=0 (warmup required in --release-matrix)",
            spec.name
        ));
    }
    if mean_kl > cfg.max_mean_kl {
        reg_failures.push(format!(
            "regime `{}` mean_kl={mean_kl:.6} > max {}",
            spec.name, cfg.max_mean_kl
        ));
    }
    if p99_kl > cfg.max_p99_kl {
        reg_failures.push(format!(
            "regime `{}` p99_kl={p99_kl:.6} > max {}",
            spec.name, cfg.max_p99_kl
        ));
    }
    if peak_kl > cfg.max_peak_kl {
        reg_failures.push(format!(
            "regime `{}` peak_kl={peak_kl:.6} > max {}",
            spec.name, cfg.max_peak_kl
        ));
    }
    if tail_kl_peak > cfg.max_tail_kl {
        reg_failures.push(format!(
            "regime `{}` tail_kl_peak={tail_kl_peak:.6} > max {}",
            spec.name, cfg.max_tail_kl
        ));
    }
    if top1_rate < cfg.min_top1_rate {
        reg_failures.push(format!(
            "regime `{}` top1_match_rate={top1_rate:.4} < min {}",
            spec.name, cfg.min_top1_rate
        ));
    }
    if let Some(d) = &cand.dispatch {
        if d.logits_capture_off_mismatches > 0 {
            reg_failures.push(format!(
                "regime `{}` logits_capture_off_mismatches={} (instrumentation diverges from production path)",
                spec.name, d.logits_capture_off_mismatches
            ));
        }
        if d.cross_slot_mismatches > 0 {
            reg_failures.push(format!(
                "regime `{}` cross_slot_mismatches={}",
                spec.name, d.cross_slot_mismatches
            ));
        }
        if d.paired_greedy_mismatches > 0 {
            reg_failures.push(format!(
                "regime `{}` paired_greedy_mismatches={} (MTP acceptance/rollback diverged from plain decode)",
                spec.name, d.paired_greedy_mismatches
            ));
        }
        if spec.kind == RegimeKind::Verify && n >= 4 && d.rollback_commits == 0 {
            reg_failures.push(format!(
                "regime `{}` observed 0 verify rollback commits",
                spec.name
            ));
        }
        if spec.kind == RegimeKind::Mtp && d.mtp_steps == 0 {
            reg_failures.push(format!("regime `{}` observed 0 MTP steps", spec.name));
        }
    }

    let passed = reg_failures.is_empty();
    let observed_m = cand
        .dispatch
        .as_ref()
        .map(|d| match spec.kind {
            RegimeKind::Prefill | RegimeKind::Verify => d.max_row_count.max(1),
            RegimeKind::Decode | RegimeKind::BatchedDecode | RegimeKind::Mtp => {
                d.slots.max(1).saturating_mul(d.max_row_count.max(1))
            }
        })
        .unwrap_or_else(|| spec.slots.max(1));
    let trace_digest = cand
        .dispatch
        .as_ref()
        .filter(|d| !d.dispatch_signature.is_empty())
        .map(|d| format!("sha256:{}", d.dispatch_signature));
    let (g_tokens, g_div) = cand
        .dispatch
        .as_ref()
        .filter(|d| d.paired_greedy_tokens > 0)
        .map(|d| (d.paired_greedy_tokens, d.paired_greedy_mismatches))
        .unwrap_or((n, n.saturating_sub(top1)));
    let g_rate = if g_tokens > 0 {
        ((g_tokens.saturating_sub(g_div)) as f64) / (g_tokens as f64)
    } else {
        0.0
    };
    let bit_identical = all_ids_eq
        && mean_kl == 0.0
        && p99_kl == 0.0
        && peak_kl == 0.0
        && miss_c == 0
        && g_div == 0;
    let entry = json!({
        "regime": spec.name,
        "name": spec.name,
        "mode": spec.canonical_mode_name(),
        "observed_m": observed_m,
        "trace_digest": trace_digest,
        "eval_start": eval_start,
        "tokens_compared": n,
        "scored_positions": n,
        "top_k": cfg.top_k,
        "mean_kl": mean_kl,
        "peak_kl": peak_kl,
        "p95_kl": p95_kl,
        "p99_kl": p99_kl,
        "tail_kl_mean": tail_kl_mean,
        "tail_kl_peak": tail_kl_peak,
        "top1_matches": top1,
        "top1_match_rate": top1_rate,
        "paired_greedy": {
            "tokens": g_tokens,
            "divergences": g_div,
            "match_rate": g_rate,
        },
        "greedy_match_rate": g_rate,
        "bit_identical_logits": bit_identical,
        "missing_support_count": miss_c,
        "missing_support_rows": miss_r,
        "ref_support_entries": ref_e,
        "logits_capture_off_mismatches": cand.dispatch.as_ref().map(|d| d.logits_capture_off_mismatches).unwrap_or(0),
        "dispatch": cand.dispatch.as_ref().map(crate::kl_eval_regime::DispatchTrace::to_json),
        "passed": passed,
        "failures": reg_failures,
    });
    Ok(RegimeScore {
        entry,
        failures: reg_failures,
        mean_kl,
        p95_kl,
        p99_kl,
        peak_kl,
        tail_kl_mean,
        tail_kl_peak,
        bit_identical,
        top1,
        n,
        miss_c,
        miss_r,
        ref_e,
    })
}
