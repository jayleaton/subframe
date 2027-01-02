//! Fail-closed validation for release-candidate KL receipts and speed-to-quality joins.
//! Supports both the canonical SubFrame CLI array-form `regimes` schema and the PR #71
//! testkit dict-form `regimes` schema (`kl_release.py`).

use crate::precision_validate::validate_precision_matrix_if_present;
use crate::provenance::{
    ELIGIBILITY_RELEASE, RELEASE_MIN_SCORED_POSITIONS, is_valid_sha256_hex, strip_sha256_prefix,
};
use serde_json::{Map, Value};
use std::collections::HashSet;

const SELF_KINDS: &[&str] = &[
    "SELF_CONSISTENCY_ONLY",
    "SELF",
    "MOCK",
    "MOCK_SELF",
    "REPEATABILITY_ONLY",
];
const INVALID_ENGINES: &[&str] = &[
    "", "mock", "cpu_mock", "self", "none", "unknown", "default", "n/a",
];

const RC_MAX_MEAN_KL: f64 = 0.05;
const RC_MAX_P99_KL: f64 = 0.25;
const RC_MAX_PEAK_KL: f64 = 0.50;
const RC_MIN_TOP1_RATE: f64 = 0.96;
const RC_MIN_GREEDY_MATCH: f64 = 0.96;

fn finite_nonneg(v: Option<&Value>) -> Option<f64> {
    let f = v.and_then(Value::as_f64)?;
    (f.is_finite() && f >= 0.0).then_some(f)
}

fn finite_unit(v: Option<&Value>) -> Option<f64> {
    finite_nonneg(v).filter(|&f| f <= 1.0)
}

fn pick_str<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> &'a str {
    for &k in keys {
        if let Some(s) = obj.get(k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return t;
            }
        }
    }
    ""
}

fn pick_sha256<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = obj.get(k).and_then(Value::as_str)
            && is_valid_sha256_hex(s)
        {
            return Some(strip_sha256_prefix(s));
        }
    }
    None
}

fn effective_budget(
    reg: &Map<String, Value>,
    key: &str,
    default_limit: f64,
    name: &str,
) -> Result<f64, String> {
    match reg.get(key) {
        None | Some(Value::Null) => Ok(default_limit),
        Some(v) => finite_nonneg(Some(v))
            .map(|parsed| default_limit.min(parsed))
            .ok_or_else(|| format!("regime `{name}` has invalid `{key}`")),
    }
}

fn validate_regime_budgets(
    name: &str,
    reg: &Map<String, Value>,
    tokens: usize,
) -> Result<(), String> {
    let mean_kl = finite_nonneg(reg.get("mean_kl"))
        .ok_or_else(|| format!("regime `{name}` has missing or non-finite `mean_kl`"))?;
    let peak_kl = finite_nonneg(reg.get("peak_kl"))
        .ok_or_else(|| format!("regime `{name}` has missing or non-finite `peak_kl`"))?;
    let max_mean = effective_budget(reg, "max_mean_kl", RC_MAX_MEAN_KL, name)?;
    let max_p99 = effective_budget(reg, "max_p99_kl", RC_MAX_P99_KL, name)?;
    let max_peak = effective_budget(reg, "max_peak_kl", RC_MAX_PEAK_KL, name)?;

    if mean_kl > max_mean {
        return Err(format!(
            "regime `{name}` mean_kl={mean_kl:.6} > {max_mean:.6}"
        ));
    }
    if peak_kl > max_peak {
        return Err(format!(
            "regime `{name}` peak_kl={peak_kl:.6} > {max_peak:.6}"
        ));
    }
    if let Some(raw_p99) = reg.get("p99_kl") {
        let p99 = finite_nonneg(Some(raw_p99))
            .ok_or_else(|| format!("regime `{name}` has invalid non-finite `p99_kl`"))?;
        if p99 > max_p99 {
            return Err(format!("regime `{name}` p99_kl={p99:.6} > {max_p99:.6}"));
        }
    }
    for opt_field in ["tail_kl_mean", "tail_kl_peak"] {
        if reg.contains_key(opt_field) && finite_nonneg(reg.get(opt_field)).is_none() {
            return Err(format!(
                "regime `{name}` has invalid non-finite `{opt_field}`"
            ));
        }
    }
    let top1 = finite_unit(reg.get("top1_match_rate"))
        .ok_or_else(|| format!("regime `{name}` has invalid `top1_match_rate`"))?;
    let top1_matches = reg
        .get("top1_matches")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("regime `{name}` missing `top1_matches`"))?;
    if top1_matches > tokens as u64 {
        return Err(format!(
            "regime `{name}` top1_matches={top1_matches} > tokens_compared={tokens}"
        ));
    }
    let derived_top1 = top1_matches as f64 / tokens as f64;
    if (derived_top1 - top1).abs() > 1e-4 {
        return Err(format!(
            "regime `{name}` top1_match_rate={top1:.4} disagrees with {top1_matches}/{tokens}"
        ));
    }
    if derived_top1 < RC_MIN_TOP1_RATE || top1 < RC_MIN_TOP1_RATE {
        return Err(format!(
            "regime `{name}` top1_match_rate={top1:.4} < {RC_MIN_TOP1_RATE:.4}"
        ));
    }

    let pg = reg.get("paired_greedy").and_then(Value::as_object);
    let g_tokens = pg
        .and_then(|o| o.get("tokens"))
        .or_else(|| reg.get("greedy_tokens"))
        .and_then(Value::as_u64);
    let g_div = pg
        .and_then(|o| o.get("divergences"))
        .or_else(|| reg.get("greedy_divergences"))
        .and_then(Value::as_u64);
    let raw_g_rate = pg
        .and_then(|o| o.get("match_rate"))
        .or_else(|| reg.get("greedy_match_rate"));
    let mut g_rate = match raw_g_rate {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            finite_unit(Some(v))
                .ok_or_else(|| format!("regime `{name}` has invalid `greedy_match_rate`"))?,
        ),
    };
    if let (Some(gt), Some(gd)) = (g_tokens, g_div) {
        if gt == 0 || gd > gt {
            return Err(format!(
                "regime `{name}` has invalid paired_greedy counts ({gd}/{gt})"
            ));
        }
        let derived = (gt - gd) as f64 / gt as f64;
        if let Some(r) = g_rate
            && (derived - r).abs() > 1e-4
        {
            return Err(format!(
                "regime `{name}` greedy_match_rate={r:.4} disagrees with {gd}/{gt}"
            ));
        }
        g_rate = Some(derived);
    } else if g_div.is_some() {
        return Err(format!(
            "regime `{name}` has greedy_divergences without greedy_tokens"
        ));
    }
    if let Some(rate) = g_rate
        && rate < RC_MIN_GREEDY_MATCH
    {
        return Err(format!(
            "regime `{name}` greedy_match_rate={rate:.4} < {RC_MIN_GREEDY_MATCH:.4}"
        ));
    }
    Ok(())
}

type RegimeEntry<'a> = (String, &'a Map<String, Value>);

fn extract_regime_entries(obj: &Map<String, Value>) -> Result<Vec<RegimeEntry<'_>>, String> {
    let raw = obj
        .get("regimes")
        .ok_or("release KL receipt missing multi-regime `regimes`")?;
    if let Some(arr) = raw.as_array() {
        if arr.is_empty() {
            return Err("release KL receipt has empty `regimes` array".into());
        }
        let mut out = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let m = item
                .as_object()
                .ok_or_else(|| format!("regimes[{idx}] must be an object"))?;
            let name = pick_str(m, &["regime", "name", "mode"]);
            let label = if name.is_empty() {
                format!("regime[{idx}]")
            } else {
                name.to_string()
            };
            out.push((label, m));
        }
        return Ok(out);
    }
    if let Some(map) = raw.as_object() {
        if map.is_empty() {
            return Err("release KL receipt has empty `regimes` object".into());
        }
        let mut out = Vec::with_capacity(map.len());
        for (k, v) in map {
            let m = v
                .as_object()
                .ok_or_else(|| format!("regimes[{k}] must be an object"))?;
            out.push((k.clone(), m));
        }
        return Ok(out);
    }
    Err("release KL receipt `regimes` must be a JSON array or object".into())
}

/// Fail-closed validator for a release-candidate KL + precision matrix JSON receipt.
pub(crate) fn validate_release_kl_receipt(doc: &Value) -> Result<(), String> {
    let obj = doc.as_object().ok_or("KL receipt must be a JSON object")?;

    let comp_kind = obj
        .get("comparison_kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    if obj.get("self_consistency_only").and_then(Value::as_bool) == Some(true)
        || SELF_KINDS.contains(&comp_kind.as_str())
    {
        return Err("KL receipt is SELF_CONSISTENCY_ONLY (independent reference required)".into());
    }
    if obj.get("circular_reference").and_then(Value::as_bool) == Some(true) {
        return Err("KL receipt marks circular_reference=true".into());
    }
    if obj.get("passed").and_then(Value::as_bool) == Some(false) {
        return Err("KL receipt did not pass (`passed == false`)".into());
    }

    let has_cli_elig = obj.get("eligibility").and_then(Value::as_str) == Some(ELIGIBILITY_RELEASE)
        && obj
            .get("independent_reference_verified")
            .and_then(Value::as_bool)
            == Some(true)
        && obj.get("passed").and_then(Value::as_bool) == Some(true);
    let has_testkit_elig = comp_kind == "INDEPENDENT_REFERENCE"
        && obj.get("eligibility").and_then(Value::as_str) != Some("SELF_CONSISTENCY_ONLY");
    if !has_cli_elig && !has_testkit_elig {
        return Err(
            "KL receipt does not attest release-eligible independent reference (`RELEASE_ELIGIBLE` or `INDEPENDENT_REFERENCE`)"
                .into(),
        );
    }

    let cand = obj
        .get("candidate")
        .and_then(Value::as_object)
        .ok_or("missing `candidate` provenance")?;
    let refr = obj
        .get("reference")
        .and_then(Value::as_object)
        .ok_or("missing `reference` provenance")?;
    if refr.get("independent").and_then(Value::as_bool) == Some(false)
        || refr.get("circular").and_then(Value::as_bool) == Some(true)
    {
        return Err("reference marked non-independent or circular".into());
    }

    let cand_sha = pick_sha256(cand, &["build_sha256", "build_digest", "binary_sha256"])
        .ok_or("candidate missing valid 64-hex `build_sha256`/`build_digest`")?;
    let ref_sha = pick_sha256(refr, &["build_sha256", "build_digest", "binary_sha256"])
        .ok_or("reference missing valid 64-hex `build_sha256`/`build_digest`")?;
    if cand_sha.eq_ignore_ascii_case(ref_sha) {
        return Err("candidate and reference share identical build digest (self-reference)".into());
    }

    let cand_bk = pick_str(cand, &["backend", "engine", "engine_name"]);
    let ref_bk = pick_str(refr, &["backend", "engine", "engine_name"]);
    if INVALID_ENGINES.contains(&cand_bk.to_ascii_lowercase().as_str())
        || INVALID_ENGINES.contains(&ref_bk.to_ascii_lowercase().as_str())
    {
        return Err("release KL receipt cannot use mock or empty backend/engine".into());
    }

    let cand_id = pick_str(cand, &["backend_identity", "engine", "backend"]);
    let ref_id = pick_str(refr, &["backend_identity", "engine", "backend"]);
    if cand_id.is_empty() || ref_id.is_empty() || cand_id.eq_ignore_ascii_case(ref_id) {
        return Err("candidate and reference identity missing or identical".into());
    }
    let cand_ep = pick_str(cand, &["server_instance_id", "endpoint_id"]);
    let ref_ep = pick_str(refr, &["server_instance_id", "endpoint_id"]);
    if !cand_ep.is_empty() && !ref_ep.is_empty() && cand_ep == ref_ep {
        return Err("candidate and reference share identical endpoint/server_instance_id".into());
    }
    if let Some(derived) = refr.get("derived_from").and_then(Value::as_str)
        && !derived.trim().is_empty()
    {
        return Err("reference carries `derived_from` (circular baseline)".into());
    }

    validate_precision_matrix_if_present(obj)?;
    let has_prec_matrix = obj
        .get("precision_matrix")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());

    let regimes = extract_regime_entries(obj)?;
    let mut seen_sigs = HashSet::new();
    let (mut has_decode, mut has_prefill_ge8, mut has_batched) = (false, false, false);

    for (idx, (name, reg)) in regimes.iter().enumerate() {
        if reg.get("passed").and_then(Value::as_bool) == Some(false) {
            return Err(format!("regime `{name}`[{idx}] failed (`passed == false`)"));
        }
        let tokens = reg
            .get("tokens_compared")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        if tokens < RELEASE_MIN_SCORED_POSITIONS {
            return Err(format!(
                "regime `{name}` has tokens_compared={tokens} < {RELEASE_MIN_SCORED_POSITIONS}"
            ));
        }
        validate_regime_budgets(name, reg, tokens)?;
        if reg
            .get("logits_capture_off_mismatches")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0
        {
            return Err(format!(
                "regime `{name}` has non-zero logits_capture_off_mismatches"
            ));
        }

        let disp = reg.get("dispatch").and_then(Value::as_object);
        let sig = disp
            .map(|d| pick_str(d, &["dispatch_signature", "trace_digest"]))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| pick_str(reg, &["trace_digest", "trace_id"]));
        if sig.is_empty() {
            return Err(format!(
                "regime `{name}` missing `dispatch.dispatch_signature` or `trace_digest`"
            ));
        }
        let norm_sig = strip_sha256_prefix(sig).to_string();
        if !seen_sigs.insert(norm_sig) {
            return Err(format!(
                "duplicated dispatch/trace signature `{sig}` at regime `{name}`"
            ));
        }

        if let Some(d) = disp {
            let wf = d.get("weight_format").and_then(Value::as_str).unwrap_or("");
            if wf.is_empty() || wf == "undisclosed" {
                return Err(format!(
                    "regime `{name}` missing disclosed `dispatch.weight_format` precision metadata"
                ));
            }
            let step_kind = d
                .get("canonical_step_kind")
                .and_then(Value::as_str)
                .unwrap_or("");
            let slots = d.get("slots").and_then(Value::as_u64).unwrap_or(0);
            let max_rc = d.get("max_row_count").and_then(Value::as_u64).unwrap_or(0);
            if step_kind == "SF_STEP_DECODE" && slots == 1 {
                has_decode = true;
            }
            if step_kind == "SF_STEP_PREFILL" && max_rc >= 8 {
                has_prefill_ge8 = true;
            }
            if step_kind == "SF_STEP_DECODE" && slots >= 2 {
                has_batched = true;
            }
        } else {
            if !has_prec_matrix {
                return Err(format!(
                    "regime `{name}` missing both `dispatch` and top-level `precision_matrix`"
                ));
            }
            let lower = name.to_ascii_lowercase();
            let obs_m = reg
                .get("observed_m")
                .or_else(|| reg.get("row_count"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if lower == "decode" || lower.starts_with("decode_") {
                has_decode = true;
            }
            if (lower == "prefill" || lower.starts_with("prefill_")) && obs_m >= 8 {
                has_prefill_ge8 = true;
            }
            if (lower == "batched_decode" || lower.starts_with("batched_decode_")) && obs_m >= 2 {
                has_batched = true;
            }
        }
    }

    if !has_decode {
        return Err("release KL receipt missing single-slot decode regime".into());
    }
    if !has_prefill_ge8 {
        return Err("release KL receipt missing prefill (M>=8) regime".into());
    }
    if !has_batched {
        return Err("release KL receipt missing batched decode (slots>=2) regime".into());
    }
    Ok(())
}

/// Bind a speed receipt (`bench-decode`) to a verified release KL receipt.
/// Validates the KL receipt fail-closed and rejects missing/null/mismatched digests or uncovered regimes.
pub(crate) fn verify_speed_quality_join(bench_doc: &Value, kl_doc: &Value) -> Result<(), String> {
    validate_release_kl_receipt(kl_doc)
        .map_err(|e| format!("cannot join speed receipt to invalid KL receipt: {e}"))?;

    let b_prov = bench_doc
        .get("provenance")
        .and_then(Value::as_object)
        .ok_or("speed receipt missing `provenance` object")?;
    let k_cand = kl_doc
        .get("candidate")
        .and_then(Value::as_object)
        .ok_or("KL receipt missing `candidate` provenance")?;

    for (b_keys, k_keys, label) in [
        (
            &["core_build_sha256", "build_sha256", "build_digest"][..],
            &["build_sha256", "build_digest", "core_build_sha256"][..],
            "core build SHA-256",
        ),
        (
            &["weights_sha256", "weights_digest"][..],
            &["weights_sha256", "weights_digest"][..],
            "weights SHA-256",
        ),
        (
            &["config_digest"][..],
            &["config_digest"][..],
            "config digest",
        ),
        (&["flags_digest"][..], &["flags_digest"][..], "flags digest"),
    ] {
        let bv = pick_sha256(b_prov, b_keys)
            .ok_or_else(|| format!("speed receipt missing valid 64-hex {label}"))?;
        let kv = pick_sha256(k_cand, k_keys)
            .ok_or_else(|| format!("KL receipt candidate missing valid 64-hex {label}"))?;
        if !bv.eq_ignore_ascii_case(kv) {
            return Err(format!(
                "speed/quality {label} mismatch: bench={bv}, kl={kv}"
            ));
        }
    }

    let traced = bench_doc
        .get("traced_regime")
        .and_then(Value::as_object)
        .ok_or("speed receipt missing `traced_regime`")?;
    let want_step = traced
        .get("canonical_step_kind")
        .and_then(Value::as_str)
        .unwrap_or("");
    let want_slots = traced.get("slots").and_then(Value::as_u64).unwrap_or(1);
    let want_rows = traced.get("row_count").and_then(Value::as_u64).unwrap_or(1);
    let want_width = traced.get("verify_width").and_then(Value::as_u64);

    let kl_obj = kl_doc.as_object().ok_or("KL receipt must be an object")?;
    let candidate_regimes = extract_regime_entries(kl_obj)?;

    let matched = candidate_regimes.iter().any(|(_, reg)| {
        if reg.get("passed").and_then(Value::as_bool) == Some(false) {
            return false;
        }
        if reg
            .get("logits_capture_off_mismatches")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0
        {
            return false;
        }
        let Some(disp) = reg.get("dispatch").and_then(Value::as_object) else {
            return false;
        };
        let got_step = disp
            .get("canonical_step_kind")
            .and_then(Value::as_str)
            .unwrap_or("");
        let got_slots = disp.get("slots").and_then(Value::as_u64).unwrap_or(0);
        let got_max_rows = disp
            .get("max_row_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let got_width = disp.get("verify_width").and_then(Value::as_u64);

        if got_step != want_step {
            return false;
        }
        if want_slots == 1 {
            if got_slots != 1 {
                return false;
            }
        } else if got_slots < want_slots {
            return false;
        }
        if want_step == "SF_STEP_PREFILL" {
            let need_rows = if want_rows >= 256 {
                256
            } else if want_rows >= 8 {
                8
            } else {
                want_rows
            };
            if got_max_rows < need_rows {
                return false;
            }
        }
        if let Some(w) = want_width
            && got_width.is_none_or(|gw| gw < w)
        {
            return false;
        }
        true
    });

    if !matched {
        return Err(format!(
            "KL receipt does not cover bench traced_regime (step={want_step}, slots={want_slots}, row_count={want_rows}, verify_width={want_width:?})"
        ));
    }
    Ok(())
}
