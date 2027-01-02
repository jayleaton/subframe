//! Release-candidate interop, verify:2 rollback, p99 aggregation, ref-logits hardening,
//! and speed-to-quality join regression tests for `subframe kl-eval`.

use super::*;
use crate::kl_eval_io::{DEFAULT_CANONICAL_SEED, canonical_prompt_tokens, load_ref_logits_file};
use crate::receipt_validate::{validate_release_kl_receipt, verify_speed_quality_join};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn tmp_dir(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("rk_kl_rc_{tag}_{}_{ns}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_tf_rows(n: usize, shift: f32) -> Value {
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let l0 = 2.0f32 + shift;
        let l1 = 1.0f32;
        let m = l0.max(l1);
        let lse = m + ((l0 - m).exp() + (l1 - m).exp()).ln();
        rows.push(json!({"top_ids": [7, 8], "top_logits": [l0, l1], "row_lse": lse}));
    }
    Value::Array(rows)
}

fn spawn_tf_stub(
    max_reqs: usize,
    handler: impl Fn(Value) -> Value + Send + 'static,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let h = std::thread::spawn(move || {
        let mut handled_post = 0usize;
        while handled_post < max_reqs {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = s.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..pos]);
                    let cl: usize = head
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + cl {
                        let is_post = head.starts_with("POST ");
                        let resp = if is_post {
                            handled_post += 1;
                            let req: Value =
                                serde_json::from_slice(&buf[pos + 4..pos + 4 + cl]).unwrap();
                            handler(req).to_string()
                        } else {
                            json!({"backend": "stub", "model_id": "stub", "hardware": {}})
                                .to_string()
                        };
                        let out = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                            resp.len()
                        );
                        let _ = s.write_all(out.as_bytes());
                        break;
                    }
                }
            }
        }
    });
    (format!("http://{addr}"), h)
}

#[test]
fn verify_width_2_exercises_rollback_and_passes() {
    let out = cmd_kl_eval(
        &[
            "--core",
            "mock",
            "--allow-self-reference",
            "--regimes",
            "verify:2",
            "--tokens",
            "16",
            "--top-k",
            "8",
        ]
        .map(str::to_string),
    )
    .expect("verify:2 must exercise rollback and pass");
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(doc["passed"], true);
    let reg = &doc["regimes"][0];
    assert_eq!(reg["regime"], "verify_w2");
    assert_eq!(reg["dispatch"]["verify_width"], 2);
    assert!(reg["dispatch"]["rollback_commits"].as_u64().unwrap() >= 1);
    assert!(reg["dispatch"]["full_commits"].as_u64().unwrap() >= 1);
}

#[test]
fn ref_logits_rejects_null_token_ids_missing_eval_start_and_circular_markers() {
    let dir = tmp_dir("ref_logits_hardening");
    let ids = canonical_prompt_tokens(12, DEFAULT_CANONICAL_SEED);
    let base = || {
        json!({
            "backend": "fp16_ref",
            "model_id": "ref-clean",
            "build_sha256": "a".repeat(64),
            "token_ids": ids,
            "eval_start": 4,
            "rows": make_tf_rows(8, 0.0),
        })
    };

    // 1. token_ids: null must be rejected even without token_ids_sha256.
    let mut null_ids = base();
    null_ids["token_ids"] = Value::Null;
    let p_null = dir.join("null_ids.json");
    std::fs::write(&p_null, null_ids.to_string()).unwrap();
    let err = load_ref_logits_file(p_null.to_str().unwrap(), &ids, 4, None, false).unwrap_err();
    assert!(err.contains("JSON array"), "{err}");

    // 2. Omitted eval_start when expected_eval_start > 0 must be rejected.
    let mut no_es = base();
    no_es.as_object_mut().unwrap().remove("eval_start");
    let p_es = dir.join("no_eval_start.json");
    std::fs::write(&p_es, no_es.to_string()).unwrap();
    let err = load_ref_logits_file(p_es.to_str().unwrap(), &ids, 4, None, false).unwrap_err();
    assert!(err.contains("missing explicit `eval_start`"), "{err}");

    // 3. Circular & self-consistency markers must all be rejected.
    for (tag, mutate) in [
        (
            "comparison_kind_self",
            Box::new(|d: &mut Value| d["comparison_kind"] = json!("SELF_CONSISTENCY_ONLY"))
                as Box<dyn Fn(&mut Value)>,
        ),
        (
            "self_consistency_only_flag",
            Box::new(|d: &mut Value| d["self_consistency_only"] = json!(true)),
        ),
        (
            "circular_reference_flag",
            Box::new(|d: &mut Value| d["circular_reference"] = json!(true)),
        ),
        (
            "derived_from_marker",
            Box::new(|d: &mut Value| d["derived_from"] = json!("cand_build")),
        ),
    ] {
        let mut d = base();
        mutate(&mut d);
        let p = dir.join(format!("{tag}.json"));
        std::fs::write(&p, d.to_string()).unwrap();
        let err = load_ref_logits_file(p.to_str().unwrap(), &ids, 4, None, false).unwrap_err();
        assert!(err.contains("self-consistency/circular"), "{tag}: {err}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn top_level_p95_p99_report_worst_case_across_regimes_and_enforce_max_p99_kl() {
    let (u_cand, hc) = spawn_tf_stub(2, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        let is_prefill = req["mode"].as_str() == Some("prefill");
        let shift = if is_prefill { -2.0 } else { 0.0 };
        json!({
            "backend": "cuda_cand", "model_id": "cand-v2", "vocab_size": 32,
            "build_sha256": "1".repeat(64), "server_instance_id": "srv-p99-c",
            "backend_identity": "cuda_cand:cand-v2:1111", "hardware": {},
            "dispatch": {
                "canonical_mode": if is_prefill { "prefill" } else { "decode" },
                "canonical_step_kind": if is_prefill { "SF_STEP_PREFILL" } else { "SF_STEP_DECODE" },
                "slots": 1, "max_row_count": if is_prefill { 16 } else { 1 },
                "weight_format": "bf16",
                "dispatch_signature": if is_prefill { "sig_p99_prefill" } else { "sig_p99_decode" },
            },
            "rows": make_tf_rows(n, shift),
        })
    });
    let (u_ref, hr) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "fp16_ref", "model_id": "ref-v2", "vocab_size": 32,
            "build_sha256": "2".repeat(64), "server_instance_id": "srv-p99-r",
            "backend_identity": "fp16_ref:ref-v2:2222", "hardware": {},
            "rows": make_tf_rows(n, 0.0),
        })
    });
    let dir = tmp_dir("p99_worst");
    let out_p = dir.join("p99.json");
    let err = cmd_kl_eval(&[
        "--url".into(),
        u_cand,
        "--ref-url".into(),
        u_ref,
        "--ref-model".into(),
        "ref-v2".into(),
        "--regimes".into(),
        "decode,prefill:16".into(),
        "--tokens".into(),
        "16".into(),
        "--top-k".into(),
        "2".into(),
        "--max-mean-kl".into(),
        "5.0".into(),
        "--max-peak-kl".into(),
        "5.0".into(),
        "--max-tail-kl".into(),
        "5.0".into(),
        "--min-top1-rate".into(),
        "0.0".into(),
        "--max-p99-kl".into(),
        "0.10".into(),
        "--out".into(),
        out_p.display().to_string(),
    ])
    .unwrap_err();
    let _ = (hc.join(), hr.join());
    assert!(err.contains("p99_kl="), "{err}");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&out_p).unwrap()).unwrap();
    assert_eq!(doc["regimes"][0]["p99_kl"].as_f64().unwrap(), 0.0);
    let pf_p99 = doc["regimes"][1]["p99_kl"].as_f64().unwrap();
    let pf_p95 = doc["regimes"][1]["p95_kl"].as_f64().unwrap();
    assert!(pf_p99 > 0.10);
    assert!((doc["p99_kl"].as_f64().unwrap() - pf_p99).abs() < 1e-12);
    assert!((doc["p95_kl"].as_f64().unwrap() - pf_p95).abs() < 1e-12);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validate_release_kl_receipt_accepts_pr71_dict_form_and_join_rejects_null_digests() {
    // PR #71 dict-form receipt (kl_fixtures.clean_independent_control_doc shape) passes.
    let mk_cell = |mode: &str, obs_m: u64, trace: &str| {
        json!({
            "mode": mode, "observed_m": obs_m, "trace_digest": trace,
            "tokens_compared": 256, "top_k": 64,
            "ref_support_entries": 256 * 64, "missing_support_count": 0, "missing_support_rows": 0,
            "mean_kl": 0.0012, "p99_kl": 0.0085, "peak_kl": 0.014,
            "top1_matches": 255, "top1_match_rate": 255.0 / 256.0,
            "paired_greedy": {"tokens": 256, "divergences": 1, "match_rate": 255.0 / 256.0},
            "bit_identical_logits": false,
        })
    };
    let pr71_doc = json!({
        "backend": "candidate-core",
        "comparison_kind": "INDEPENDENT_REFERENCE",
        "candidate": {
            "engine": "candidate-core",
            "build_digest": format!("sha256:{}", "a".repeat(64)),
            "weights_digest": format!("sha256:{}", "c".repeat(64)),
            "tokenizer_digest": format!("sha256:{}", "d".repeat(64)),
            "endpoint_id": "cand-ep-01",
        },
        "reference": {
            "engine": "independent-ref-core",
            "build_digest": format!("sha256:{}", "b".repeat(64)),
            "weights_digest": format!("sha256:{}", "c".repeat(64)),
            "tokenizer_digest": format!("sha256:{}", "d".repeat(64)),
            "endpoint_id": "ref-ep-01",
            "independent": true,
        },
        "regimes": {
            "decode": mk_cell("decode", 1, "sha256:trace_decode_m1"),
            "prefill": mk_cell("prefill", 256, "sha256:trace_prefill_m256"),
            "batched_decode": mk_cell("batched_decode", 8, "sha256:trace_batched_m8"),
        },
        "precision_matrix": [{
            "op": "embeddings_and_projections", "regime": "*",
            "reference_precision": "BF16", "candidate_precision": "BF16",
            "verdict": "PRECISION_MATCHED",
        }],
    });
    validate_release_kl_receipt(&pr71_doc).expect("PR #71 dict-form receipt must pass");

    // Speed-quality join tests: valid baseline + negative controls for null == null and invalid KL.
    let mk_reg = |name: &str, step_kind: &str, slots: u64, max_rc: u64, sig: &str| {
        json!({
            "regime": name, "name": name, "tokens_compared": 256,
            "mean_kl": 0.002, "p99_kl": 0.02, "peak_kl": 0.05,
            "tail_kl_mean": 0.001, "tail_kl_peak": 0.01,
            "top1_matches": 254, "top1_match_rate": 254.0 / 256.0,
            "logits_capture_off_mismatches": 0, "passed": true,
            "dispatch": {
                "canonical_step_kind": step_kind, "slots": slots, "max_row_count": max_rc,
                "weight_format": "bf16", "dispatch_signature": sig,
            },
        })
    };
    let base_kl = || {
        json!({
            "eligibility": "RELEASE_ELIGIBLE",
            "comparison_kind": "INDEPENDENT_REFERENCE",
            "independent_reference_verified": true,
            "passed": true,
            "candidate": {
                "backend": "cuda_custom", "model_id": "cand-v1",
                "build_sha256": "a".repeat(64), "weights_sha256": "1".repeat(64),
                "config_digest": "c".repeat(64), "flags_digest": "f".repeat(64),
                "backend_identity": "cuda_custom:cand-v1:aaaa",
            },
            "reference": {
                "backend": "fp16_ref", "model_id": "ref-v1",
                "build_sha256": "b".repeat(64), "weights_sha256": "1".repeat(64),
                "backend_identity": "fp16_ref:ref-v1:bbbb", "independent": true,
            },
            "regimes": [
                mk_reg("decode", "SF_STEP_DECODE", 1, 1, "sig_dec"),
                mk_reg("prefill", "SF_STEP_PREFILL", 1, 16, "sig_pf16"),
                mk_reg("batched_decode", "SF_STEP_DECODE", 2, 1, "sig_bd2"),
            ],
        })
    };
    let base_bench = || {
        json!({
            "benchmark_kind": "in_process_microbenchmark",
            "provenance": {
                "core_build_sha256": "a".repeat(64), "weights_sha256": "1".repeat(64),
                "config_digest": "c".repeat(64), "flags_digest": "f".repeat(64),
            },
            "traced_regime": {
                "regime_kind": "decode", "canonical_step_kind": "SF_STEP_DECODE",
                "slots": 1, "row_count": 1, "verify_width": null, "mtp_enabled": false, "logits_capture": false,
            }
        })
    };
    verify_speed_quality_join(&base_bench(), &base_kl()).expect("matching join passes");

    // null == null on weights_sha256 must fail closed.
    let mut b_null = base_bench();
    let mut k_null = base_kl();
    b_null["provenance"]["weights_sha256"] = Value::Null;
    k_null["candidate"]["weights_sha256"] = Value::Null;
    assert!(verify_speed_quality_join(&b_null, &k_null).is_err());

    // Self-referenced KL receipt (identical cand/ref build_sha256) must fail closed inside join.
    let mut k_self = base_kl();
    k_self["reference"]["build_sha256"] = json!("a".repeat(64));
    assert!(verify_speed_quality_join(&base_bench(), &k_self).is_err());

    // Digest mismatch and uncovered regimes still fail closed.
    for field in [
        "core_build_sha256",
        "weights_sha256",
        "config_digest",
        "flags_digest",
    ] {
        let mut b = base_bench();
        b["provenance"][field] = json!("9".repeat(64));
        assert!(verify_speed_quality_join(&b, &base_kl()).is_err());
    }
    let mut batched = base_bench();
    batched["traced_regime"]["slots"] = json!(4);
    assert!(verify_speed_quality_join(&batched, &base_kl()).is_err());
    let mut prefill = base_bench();
    prefill["traced_regime"]["canonical_step_kind"] = json!("SF_STEP_PREFILL");
    prefill["traced_regime"]["row_count"] = json!(256);
    assert!(verify_speed_quality_join(&prefill, &base_kl()).is_err());
    let mut kl_off = base_kl();
    kl_off["regimes"][0]["logits_capture_off_mismatches"] = json!(1);
    assert!(verify_speed_quality_join(&base_bench(), &kl_off).is_err());

    // Dict-form failing_minority_m8 (out-of-budget batched_decode) must fail closed.
    let mut bad_m8 = pr71_doc.clone();
    bad_m8["regimes"]["batched_decode"]["mean_kl"] = json!(1.423667);
    bad_m8["regimes"]["batched_decode"]["p99_kl"] = json!(6.12);
    bad_m8["regimes"]["batched_decode"]["peak_kl"] = json!(8.886328);
    bad_m8["regimes"]["batched_decode"]["top1_matches"] = json!(140);
    bad_m8["regimes"]["batched_decode"]["top1_match_rate"] = json!(140.0 / 256.0);
    assert!(validate_release_kl_receipt(&bad_m8).is_err());

    // Tighter per-cell budget (including 0.0) and paired_greedy < 0.96 must fail closed.
    let mut tight_zero = pr71_doc.clone();
    tight_zero["regimes"]["decode"]["max_mean_kl"] = json!(0.0);
    assert!(validate_release_kl_receipt(&tight_zero).is_err());

    let mut bad_greedy = pr71_doc.clone();
    bad_greedy["regimes"]["decode"]["paired_greedy"] =
        json!({"tokens": 256, "divergences": 20, "match_rate": 236.0 / 256.0});
    assert!(validate_release_kl_receipt(&bad_greedy).is_err());

    // CLI-form out-of-budget receipt with passed: true must still fail closed.
    for (field, bad_val) in [
        ("mean_kl", json!(0.12)),
        ("p99_kl", json!(0.40)),
        ("peak_kl", json!(0.90)),
    ] {
        let mut kl_oob = base_kl();
        kl_oob["regimes"][1][field] = bad_val;
        assert!(
            validate_release_kl_receipt(&kl_oob).is_err(),
            "out-of-budget CLI receipt `{field}` with passed=true must be rejected"
        );
    }
    let mut kl_low_top1 = base_kl();
    kl_low_top1["regimes"][2]["top1_matches"] = json!(230);
    kl_low_top1["regimes"][2]["top1_match_rate"] = json!(230.0 / 256.0);
    assert!(validate_release_kl_receipt(&kl_low_top1).is_err());

    // Undisclosed precision drops, per-axis drops, unverified format shifts, and LOSSLESS format mismatches must fail closed.
    let mut prec_drop = pr71_doc.clone();
    prec_drop["precision_matrix"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "op": "router_experts_m_ge_8", "regime": "batched_decode",
            "reference_precision": "W4A16", "candidate_precision": "W4A4",
            "verdict": "PRECISION_MATCHED",
        }));
    let err = validate_release_kl_receipt(&prec_drop).unwrap_err();
    assert!(err.contains("precision drop"), "{err}");

    let mut axis_drop = pr71_doc.clone();
    axis_drop["precision_matrix"][0]["reference_activations"] = json!("BF16");
    axis_drop["precision_matrix"][0]["candidate_activations"] = json!("FP8_E4M3");
    assert!(validate_release_kl_receipt(&axis_drop).is_err());

    let mut unverified_fmt = pr71_doc.clone();
    unverified_fmt["precision_matrix"][0]["reference_precision"] = json!("CUSTOM_A");
    unverified_fmt["precision_matrix"][0]["candidate_precision"] = json!("CUSTOM_B");
    assert!(validate_release_kl_receipt(&unverified_fmt).is_err());

    let mut lossless_change = pr71_doc.clone();
    lossless_change["precision_matrix"][0]["reference_precision"] = json!("W4A16");
    lossless_change["precision_matrix"][0]["candidate_precision"] = json!("BF16");
    lossless_change["precision_matrix"][0]["verdict"] = json!("LOSSLESS");
    assert!(validate_release_kl_receipt(&lossless_change).is_err());
}
