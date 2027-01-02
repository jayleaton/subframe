//! Precision-matrix drop and format-change validation for release-candidate KL receipts.
//! Mirrors `testkit`'s `kl_release.py` ordinal rank table and alphanumeric-boundary matching.

use serde_json::{Map, Value};

// Higher rank = higher effective numerical precision.
const PRECISION_RANK_TIERS: &[(u32, &[&str])] = &[
    (64, &["fp64", "float64"]),
    (32, &["fp32", "float32"]),
    (24, &["tf32"]),
    (16, &["bf16", "bfloat16", "fp16", "float16", "w16a16"]),
    (12, &["fp8_w8a16", "int8_w8a16", "w8a16"]),
    (8, &["mxfp8", "fp8", "e4m3", "e5m2", "w8a8", "int8", "q8"]),
    (7, &["q6"]),
    (
        6,
        &[
            "nvfp4_w4a16",
            "mxfp4_w4a16",
            "fp4_w4a16",
            "int4_w4a16",
            "q4_w4a16",
            "w4a16",
        ],
    ),
    (5, &["nvfp4_w4a8", "fp4_w4a8", "int4_w4a8", "w4a8", "q5"]),
    (
        4,
        &[
            "nvfp4_w4a4",
            "mxfp4_w4a4",
            "fp4_w4a4",
            "w4a4",
            "nvfp4",
            "mxfp4",
            "fp4",
            "e2m1",
            "int4",
            "q4",
        ],
    ),
    (3, &["q3", "int3"]),
    (2, &["w2a16", "int2", "fp2", "q2"]),
];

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

fn norm_precision(label: &str) -> String {
    label
        .trim()
        .chars()
        .filter(|c| !c.is_ascii_whitespace() && *c != '_' && *c != '-')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Map a precision format string to its lowest effective ordinal rank for drop detection.
pub(crate) fn precision_rank(label: &str) -> Option<u32> {
    let mut rem = label.trim().to_ascii_lowercase().into_bytes();
    if rem.is_empty() {
        return None;
    }
    let mut min_rank: Option<u32> = None;
    for &(rank, tokens) in PRECISION_RANK_TIERS {
        let mut tier_hit = false;
        for &tok in tokens {
            let tb = tok.as_bytes();
            if tb.len() > rem.len() {
                continue;
            }
            let mut i = 0;
            while i + tb.len() <= rem.len() {
                let left_ok = i == 0 || !rem[i - 1].is_ascii_alphanumeric();
                let right_ok =
                    i + tb.len() == rem.len() || !rem[i + tb.len()].is_ascii_alphanumeric();
                if left_ok && right_ok && &rem[i..i + tb.len()] == tb {
                    tier_hit = true;
                    rem[i..i + tb.len()].fill(b' ');
                    i += tb.len();
                } else {
                    i += 1;
                }
            }
        }
        if tier_hit {
            min_rank = Some(min_rank.map_or(rank, |cur| cur.min(rank)));
        }
    }
    min_rank
}

fn check_precision_pair(
    idx: usize,
    axis: Option<&str>,
    ref_p: &str,
    cand_p: &str,
) -> Result<(), String> {
    let scope = axis.map_or(String::new(), |a| format!(" {a}"));
    match (precision_rank(ref_p), precision_rank(cand_p)) {
        (Some(rr), Some(cr)) => {
            if cr < rr {
                return Err(format!(
                    "precision_matrix[{idx}] undisclosed{scope} precision drop ({ref_p} -> {cand_p})"
                ));
            }
            Ok(())
        }
        _ => {
            if norm_precision(cand_p) != norm_precision(ref_p) {
                return Err(format!(
                    "precision_matrix[{idx}] unverified{scope} precision change ({ref_p} -> {cand_p})"
                ));
            }
            Ok(())
        }
    }
}

pub(crate) fn validate_precision_matrix_if_present(obj: &Map<String, Value>) -> Result<(), String> {
    let Some(raw) = obj.get("precision_matrix") else {
        return Ok(());
    };
    let rows = raw
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("precision_matrix must be a non-empty JSON array")?;
    for (idx, row) in rows.iter().enumerate() {
        let m = row
            .as_object()
            .ok_or_else(|| format!("precision_matrix[{idx}] must be an object"))?;
        let verdict = m
            .get("verdict")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        if !matches!(verdict.as_str(), "LOSSLESS" | "PRECISION_MATCHED" | "LOSSY") {
            return Err(format!(
                "precision_matrix[{idx}] has invalid verdict `{verdict}`"
            ));
        }
        if verdict == "LOSSY"
            || m.get("lossy_shortcut").and_then(Value::as_bool) == Some(true)
            || m.get("precision_drop").and_then(Value::as_bool) == Some(true)
        {
            return Err(format!(
                "precision_matrix[{idx}] reports LOSSY precision drop"
            ));
        }
        let rp = pick_str(m, &["reference_precision", "reference"]);
        let cp = pick_str(m, &["candidate_precision", "candidate"]);
        if rp.is_empty() || cp.is_empty() {
            return Err(format!(
                "precision_matrix[{idx}] missing reference_precision or candidate_precision"
            ));
        }
        check_precision_pair(idx, None, rp, cp)?;
        for axis in ["weights", "activations", "kv", "accumulation"] {
            let rk = format!("reference_{axis}");
            let ck = format!("candidate_{axis}");
            let r_ax = pick_str(m, &[rk.as_str()]);
            let c_ax = pick_str(m, &[ck.as_str()]);
            if !r_ax.is_empty() && !c_ax.is_empty() {
                check_precision_pair(idx, Some(axis), r_ax, c_ax)?;
            }
        }
        if verdict == "LOSSLESS" && norm_precision(cp) != norm_precision(rp) {
            return Err(format!(
                "precision_matrix[{idx}] claims LOSSLESS despite format change ({rp} -> {cp})"
            ));
        }
    }
    Ok(())
}
