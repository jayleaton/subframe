//! Fail-closed validation for release-candidate KL receipts and speed-to-quality joins.

use crate::provenance::{ELIGIBILITY_RELEASE, RELEASE_MIN_SCORED_POSITIONS, is_valid_sha256_hex};
use serde_json::Value;
use std::collections::HashSet;

fn finite_nonneg(v: Option<&Value>) -> Option<f64> {
    let f = v.and_then(Value::as_f64)?;
    (f.is_finite() && f >= 0.0).then_some(f)
}

/// Fail-closed validator for a release-candidate KL + precision matrix JSON receipt.
pub(crate) fn validate_release_kl_receipt(doc: &Value) -> Result<(), String> {
    let obj = doc.as_object().ok_or("KL receipt must be a JSON object")?;
    let elig = obj.get("eligibility").and_then(Value::as_str).unwrap_or("");
    if elig != ELIGIBILITY_RELEASE {
        return Err(format!(
            "KL receipt eligibility `{elig}` is not `{ELIGIBILITY_RELEASE}`"
        ));
    }
    if obj
        .get("independent_reference_verified")
        .and_then(Value::as_bool)
        != Some(true)
    {
        return Err("KL receipt does not attest `independent_reference_verified: true`".into());
    }
    if obj.get("passed").and_then(Value::as_bool) != Some(true) {
        return Err("KL receipt did not pass (`passed != true`)".into());
    }

    let cand = obj
        .get("candidate")
        .and_then(Value::as_object)
        .ok_or("missing `candidate` provenance")?;
    let refr = obj
        .get("reference")
        .and_then(Value::as_object)
        .ok_or("missing `reference` provenance")?;
    let cand_sha = cand
        .get("build_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    let ref_sha = refr
        .get("build_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !is_valid_sha256_hex(cand_sha) || !is_valid_sha256_hex(ref_sha) {
        return Err("candidate or reference missing valid 64-hex `build_sha256`".into());
    }
    if cand_sha == ref_sha {
        return Err(
            "candidate and reference share identical `build_sha256` (self-reference)".into(),
        );
    }
    let cand_id = cand
        .get("backend_identity")
        .and_then(Value::as_str)
        .unwrap_or("");
    let ref_id = refr
        .get("backend_identity")
        .and_then(Value::as_str)
        .unwrap_or("");
    if cand_id.is_empty() || ref_id.is_empty() || cand_id == ref_id {
        return Err("candidate and reference backend_identity missing or identical".into());
    }
    let cand_bk = cand.get("backend").and_then(Value::as_str).unwrap_or("");
    let ref_bk = refr.get("backend").and_then(Value::as_str).unwrap_or("");
    if cand_bk.is_empty() || ref_bk.is_empty() || cand_bk == "cpu_mock" || ref_bk == "cpu_mock" {
        return Err("release KL receipt cannot use mock or empty backend".into());
    }

    let regimes = obj
        .get("regimes")
        .and_then(Value::as_array)
        .ok_or("release KL receipt missing multi-regime `regimes` array")?;
    if regimes.is_empty() {
        return Err("release KL receipt has empty `regimes` array".into());
    }

    let mut seen_sigs = HashSet::new();
    let (mut has_decode, mut has_prefill_ge8, mut has_batched) = (false, false, false);
    for (idx, reg) in regimes.iter().enumerate() {
        let name = reg.get("name").and_then(Value::as_str).unwrap_or("unnamed");
        if reg.get("passed").and_then(Value::as_bool) != Some(true) {
            return Err(format!("regime `{name}`[{idx}] failed (`passed != true`)"));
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
        for field in ["mean_kl", "peak_kl", "tail_kl_mean", "tail_kl_peak"] {
            if finite_nonneg(reg.get(field)).is_none() {
                return Err(format!(
                    "regime `{name}` has missing or non-finite `{field}`"
                ));
            }
        }
        let top1 = finite_nonneg(reg.get("top1_match_rate"))
            .filter(|&v| v <= 1.0)
            .ok_or_else(|| format!("regime `{name}` has invalid `top1_match_rate`"))?;
        let top1_matches = reg.get("top1_matches").and_then(Value::as_u64);
        if top1_matches.is_none() || (top1 == 0.0 && tokens > 0 && top1_matches == Some(0)) {
            return Err(format!(
                "regime `{name}` has missing or zero `top1_matches` (top1_match_rate={top1})"
            ));
        }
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
        let disp = reg
            .get("dispatch")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("regime `{name}` missing `dispatch` metadata"))?;
        let sig = disp
            .get("dispatch_signature")
            .and_then(Value::as_str)
            .unwrap_or("");
        if sig.is_empty() {
            return Err(format!(
                "regime `{name}` missing `dispatch.dispatch_signature`"
            ));
        }
        if !seen_sigs.insert(sig.to_string()) {
            return Err(format!(
                "duplicated dispatch replay signature `{sig}` at regime `{name}`"
            ));
        }
        let wf = disp
            .get("weight_format")
            .and_then(Value::as_str)
            .unwrap_or("");
        if wf.is_empty() || wf == "undisclosed" {
            return Err(format!(
                "regime `{name}` missing disclosed `dispatch.weight_format` precision metadata"
            ));
        }
        let step_kind = disp
            .get("canonical_step_kind")
            .and_then(Value::as_str)
            .unwrap_or("");
        let slots = disp.get("slots").and_then(Value::as_u64).unwrap_or(0);
        let max_rc = disp
            .get("max_row_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if step_kind == "SF_STEP_DECODE" && slots == 1 {
            has_decode = true;
        }
        if step_kind == "SF_STEP_PREFILL" && max_rc >= 8 {
            has_prefill_ge8 = true;
        }
        if step_kind == "SF_STEP_DECODE" && slots >= 2 {
            has_batched = true;
        }
    }
    if !has_decode {
        return Err(
            "release KL receipt missing single-slot decode (`SF_STEP_DECODE`, slots=1) regime"
                .into(),
        );
    }
    if !has_prefill_ge8 {
        return Err(
            "release KL receipt missing prefill (`SF_STEP_PREFILL`, max_row_count>=8) regime"
                .into(),
        );
    }
    if !has_batched {
        return Err(
            "release KL receipt missing batched decode (`SF_STEP_DECODE`, slots>=2) regime".into(),
        );
    }
    Ok(())
}

/// Bind a speed receipt (`bench-decode`) to a verified release KL receipt.
/// Rejects mismatched artifact/config/flag digests or uncovered regimes.
pub(crate) fn verify_speed_quality_join(bench_doc: &Value, kl_doc: &Value) -> Result<(), String> {
    if kl_doc.get("eligibility").and_then(Value::as_str) != Some(ELIGIBILITY_RELEASE)
        || kl_doc
            .get("independent_reference_verified")
            .and_then(Value::as_bool)
            != Some(true)
        || kl_doc.get("passed").and_then(Value::as_bool) != Some(true)
    {
        return Err("cannot join speed receipt to non-eligible or failing KL receipt".into());
    }

    let b_prov = bench_doc
        .get("provenance")
        .and_then(Value::as_object)
        .ok_or("speed receipt missing `provenance` object")?;
    let k_cand = kl_doc
        .get("candidate")
        .and_then(Value::as_object)
        .ok_or("KL receipt missing `candidate` provenance")?;

    for (b_key, k_key, label) in [
        ("core_build_sha256", "build_sha256", "core build SHA-256"),
        ("weights_sha256", "weights_sha256", "weights SHA-256"),
        ("config_digest", "config_digest", "config digest"),
        ("flags_digest", "flags_digest", "flags digest"),
    ] {
        let bv = b_prov.get(b_key);
        let kv = k_cand.get(k_key);
        if bv.is_none() || bv != kv {
            return Err(format!(
                "speed/quality {label} mismatch: bench={bv:?}, kl={kv:?}"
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

    let candidate_regimes: Vec<&Value> =
        if let Some(arr) = kl_doc.get("regimes").and_then(Value::as_array) {
            arr.iter().collect()
        } else if kl_doc.get("dispatch").is_some() {
            vec![kl_doc]
        } else {
            return Err("KL receipt contains neither `regimes` nor `dispatch` metadata".into());
        };

    let matched = candidate_regimes.iter().any(|reg| {
        if reg.get("passed").and_then(Value::as_bool) != Some(true) {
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
