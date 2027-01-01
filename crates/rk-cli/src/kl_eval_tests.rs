use super::*;
use crate::kl_eval_io::{decode_chunked_bytes, parse_http_trace};
use crate::kl_eval_policy::row_top_and_kld;
use crate::receipt_validate::verify_speed_quality_join;
use serde_json::Value;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("rk_kl_{tag}_{}_{ns}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn row(ids: &[u32], logits: &[f32], row_lse: f32) -> TopKRow {
    TopKRow {
        top_ids: ids.to_vec(),
        top_logits: logits.to_vec(),
        row_lse,
    }
}

fn spawn_tf_stub(
    post_requests: usize,
    responder: impl Fn(&Value) -> Value + Send + 'static,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let mut served = 0usize;
        while served < post_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let (mut header_end, mut content_len) = (None, 0usize);
            loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    for line in String::from_utf8_lossy(&buf[..pos]).lines() {
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(he) = header_end
                    && buf.len() >= he + content_len
                {
                    break;
                }
            }
            let head = header_end
                .map(|he| String::from_utf8_lossy(&buf[..he]).into_owned())
                .unwrap_or_default();
            let resp_body = if head.starts_with("GET ") {
                json!({"device": {}, "isa": {}, "topology": {}}).to_string()
            } else {
                served += 1;
                let body_slice = header_end.map(|he| &buf[he..]).unwrap_or(&[]);
                let req_json: Value = serde_json::from_slice(body_slice).unwrap_or(json!({}));
                responder(&req_json).to_string()
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (format!("http://{addr}"), handle)
}

fn make_tf_rows(n: usize, shift: f32) -> Value {
    Value::Array(
        (0..n)
            .map(|_| {
                let (l0, l1) = (2.0f32 + shift, 0.0f32);
                let lse = ((f64::from(l0)).exp() + (f64::from(l1)).exp()).ln() as f32;
                json!({"top_ids": [1, 2], "top_logits": [l0, l1], "row_lse": lse})
            })
            .collect(),
    )
}

#[test]
fn kld_controls_reversed_ids_tail_kl_and_missing_support() {
    let ctrl = row(&[1, 2], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
    let same = row_top_and_kld(&ctrl, &ctrl, Some(16), Some(16)).unwrap();
    assert_eq!((same.kl, same.tail_kl, same.missing_support), (0.0, 0.0, 0));
    let rev_row = row(&[2, 1], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
    let rev = row_top_and_kld(&ctrl, &rev_row, Some(16), Some(16)).unwrap();
    assert!((rev.kl - 1.757_779_7).abs() < 1e-3);
    let lse = (2.0f64.exp() + 1.0f64.exp()).ln() as f32;
    let m_row = row(&[3, 4], &[2.0, 1.0], lse);
    let miss = row_top_and_kld(&ctrl, &m_row, Some(16), Some(16)).unwrap();
    assert!(miss.missing_support == 2 && miss.kl > 0.5 && miss.kl.is_finite());
}

#[test]
fn kld_rejects_empty_bad_width_duplicate_oob_nan_and_overflow() {
    let ctrl = row(&[1, 2], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
    let empty = row(&[], &[], 0.0);
    assert!(row_top_and_kld(&empty, &empty, Some(16), Some(16)).is_err());
    for bad in [
        row(&[1], &[-0.1], 0.0),
        row(&[1, 1], &[-0.7, -0.7], 0.0),
        row(&[1, 16], &[-0.1, -2.3], 0.0),
        row(&[1, 2], &[f32::NAN, 0.0], 0.0),
        row(&[1, 2], &[f32::INFINITY, 0.0], 0.0),
        row(&[1, 2], &[1e30, 0.0], 0.0),
    ] {
        assert!(row_top_and_kld(&ctrl, &bad, Some(16), Some(16)).is_err());
    }
    for doc in [
        json!({"rows":[{"top_ids":[1,2],"top_logits":[1e50,0.0],"row_lse":0.0}]}),
        json!({"rows":[{"top_ids":[1,"x"],"top_logits":[-0.1,-2.3],"row_lse":0.0}]}),
    ] {
        assert!(parse_http_trace(&doc).is_err());
    }
}

#[test]
fn decode_chunked_bytes_and_cli_flags_reject_decode16() {
    let payload = "{\"sym\":\"€🚀\"}".as_bytes();
    let mut wire = Vec::new();
    for part in [&payload[..9], &payload[9..12], &payload[12..]] {
        wire.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
        wire.extend_from_slice(part);
        wire.extend_from_slice(b"\r\n");
    }
    wire.extend_from_slice(b"0\r\n\r\n");
    let decoded = decode_chunked_bytes(&wire).unwrap();
    assert_eq!(std::str::from_utf8(&decoded).unwrap(), "{\"sym\":\"€🚀\"}");
    for bad in [
        &b""[..],
        b"2\r\n{}\r\n",
        b"2\r\n{}",
        b"2\r\n{}EXTRA\r\n0\r\n\r\n",
    ] {
        assert!(decode_chunked_bytes(bad).is_err());
    }
    let err = parse_args(&["--mode".into(), "decode16".into()]).unwrap_err();
    assert!(err.contains("decode16") && err.contains("removed"), "{err}");
    assert!(parse_args(&["--release-matrix".into(), "--allow-self-reference".into()]).is_err());
}

#[test]
fn p0_1_rejects_absent_mock_alias_copy_circular_and_unverifiable_refs() {
    let dir = tmp_dir("p0_1");
    let (fake_a, fake_copy, fake_link) = (
        dir.join("libcand.so"),
        dir.join("libcopy.so"),
        dir.join("liblink.so"),
    );
    std::fs::write(&fake_a, b"identical-core-binary-bytes").unwrap();
    std::fs::write(&fake_copy, b"identical-core-binary-bytes").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&fake_a, &fake_link).unwrap();
    let (fa, fc, fl) = (
        fake_a.display().to_string(),
        fake_copy.display().to_string(),
        fake_link.display().to_string(),
    );

    assert!(cmd_kl_eval(&["--core".into(), fa.clone()]).is_err());
    assert!(
        cmd_kl_eval(&[
            "--core".into(),
            "mock".into(),
            "--tokens".into(),
            "8".into()
        ])
        .is_err()
    );
    assert!(
        cmd_kl_eval(&[
            "--core".into(),
            fa.clone(),
            "--ref-core".into(),
            "mock".into()
        ])
        .is_err()
    );
    assert!(cmd_kl_eval(&["--core".into(), fa.clone(), "--ref-core".into(), fa.clone()]).is_err());
    #[cfg(unix)]
    assert!(cmd_kl_eval(&["--core".into(), fa.clone(), "--ref-core".into(), fl]).is_err());
    let copy_err = cmd_kl_eval(&["--core".into(), fa, "--ref-core".into(), fc]).unwrap_err();
    assert!(copy_err.contains("identical binary SHA-256"), "{copy_err}");

    let no_model = cmd_kl_eval(&[
        "--url".into(),
        "http://127.0.0.1:9991".into(),
        "--ref-url".into(),
        "http://127.0.0.1:9992".into(),
    ])
    .unwrap_err();
    assert!(no_model.contains("--ref-model"), "{no_model}");

    let alias_err = cmd_kl_eval(&[
        "--url".into(),
        "http://127.0.0.1:9991".into(),
        "--ref-url".into(),
        "http://localhost:9991".into(),
        "--ref-model".into(),
        "ref-m".into(),
    ])
    .unwrap_err();
    assert!(
        alias_err.contains("normalizes to the same endpoint"),
        "{alias_err}"
    );

    // Different URLs serving the same server_instance_id rejected
    let (u1, h1) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "cuda_a", "model_id": "m-a", "vocab_size": 32,
            "build_sha256": "a".repeat(64), "server_instance_id": "srv-shared-1",
            "backend_identity": "cuda_a:m-a:aaaa", "hardware": {}, "rows": make_tf_rows(n, 0.0),
        })
    });
    let (u2, h2) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "cuda_b", "model_id": "m-b", "vocab_size": 32,
            "build_sha256": "b".repeat(64), "server_instance_id": "srv-shared-1",
            "backend_identity": "cuda_b:m-b:bbbb", "hardware": {}, "rows": make_tf_rows(n, 0.0),
        })
    });
    let shared_err = cmd_kl_eval(&[
        "--url".into(),
        u1,
        "--ref-url".into(),
        u2,
        "--ref-model".into(),
        "m-b".into(),
        "--tokens".into(),
        "8".into(),
        "--top-k".into(),
        "2".into(),
    ])
    .unwrap_err();
    let _ = (h1.join(), h2.join());
    assert!(shared_err.contains("server_instance_id"), "{shared_err}");

    // Circular --ref-logits (SELF_CONSISTENCY_ONLY or same build_sha256) rejected
    let ids =
        crate::kl_eval_io::canonical_prompt_tokens(8, crate::kl_eval_io::DEFAULT_CANONICAL_SEED);
    let self_logits = dir.join("self_logits.json");
    std::fs::write(
        &self_logits,
        json!({
            "eligibility": "SELF_CONSISTENCY_ONLY", "backend": "fp16_ref",
            "model_id": "m-ref", "build_sha256": "b".repeat(64),
            "token_ids": ids, "rows": make_tf_rows(8, 0.0),
        })
        .to_string(),
    )
    .unwrap();
    let circ_logits = dir.join("circ_logits.json");
    std::fs::write(
        &circ_logits,
        json!({
            "backend": "fp16_ref", "model_id": "m-ref", "build_sha256": "c".repeat(64),
            "token_ids": ids, "rows": make_tf_rows(8, 0.0),
        })
        .to_string(),
    )
    .unwrap();
    let (u3, h3) = spawn_tf_stub(2, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "cuda_cand", "model_id": "m-cand", "vocab_size": 32,
            "build_sha256": "c".repeat(64), "server_instance_id": "srv-c",
            "backend_identity": "cuda_cand:m-cand:cccc", "hardware": {}, "rows": make_tf_rows(n, 0.0),
        })
    });
    assert!(
        cmd_kl_eval(&[
            "--url".into(),
            u3.clone(),
            "--ref-logits".into(),
            self_logits.display().to_string(),
            "--tokens".into(),
            "8".into(),
            "--top-k".into(),
            "2".into(),
        ])
        .is_err()
    );
    let circ_err = cmd_kl_eval(&[
        "--url".into(),
        u3,
        "--ref-logits".into(),
        circ_logits.display().to_string(),
        "--tokens".into(),
        "8".into(),
        "--top-k".into(),
        "2".into(),
    ])
    .unwrap_err();
    let _ = h3.join();
    assert!(circ_err.contains("identical build_sha256"), "{circ_err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p0_1_positive_controls_independent_http_and_ref_logits_succeed() {
    let dir = tmp_dir("p0_1_pos");
    let (u_cand, hc) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "cuda_cand", "model_id": "cand-v1", "vocab_size": 32,
            "build_sha256": "1".repeat(64), "server_instance_id": "srv-cand-1",
            "backend_identity": "cuda_cand:cand-v1:1111111111111111", "hardware": {},
            "rows": make_tf_rows(n, 0.05),
        })
    });
    let (u_ref, hr) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "fp16_ref", "model_id": "ref-v1", "vocab_size": 32,
            "build_sha256": "2".repeat(64), "server_instance_id": "srv-ref-2",
            "backend_identity": "fp16_ref:ref-v1:2222222222222222", "hardware": {},
            "rows": make_tf_rows(n, 0.0),
        })
    });
    let out = cmd_kl_eval(&[
        "--url".into(),
        u_cand,
        "--ref-url".into(),
        u_ref,
        "--ref-model".into(),
        "ref-v1".into(),
        "--tokens".into(),
        "12".into(),
        "--top-k".into(),
        "2".into(),
    ])
    .expect("independent HTTP positive control");
    let _ = (hc.join(), hr.join());
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(doc["eligibility"], "RELEASE_ELIGIBLE");
    assert_eq!(doc["independent_reference_verified"], true);
    assert_eq!(doc["passed"], true);
    assert_eq!(doc["candidate"]["build_sha256"], "1".repeat(64));
    assert_eq!(doc["reference"]["build_sha256"], "2".repeat(64));

    let ids =
        crate::kl_eval_io::canonical_prompt_tokens(12, crate::kl_eval_io::DEFAULT_CANONICAL_SEED);
    let ref_path = dir.join("ref_logits.json");
    std::fs::write(
        &ref_path,
        json!({
            "backend": "bf16_reference_engine", "model_id": "ref-bf16", "vocab_size": 32,
            "build_sha256": "9".repeat(64), "token_ids": ids, "rows": make_tf_rows(12, 0.0),
        })
        .to_string(),
    )
    .unwrap();
    let (u_c2, hc2) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "cuda_cand", "model_id": "cand-v2", "vocab_size": 32,
            "build_sha256": "8".repeat(64), "server_instance_id": "srv-c2",
            "backend_identity": "cuda_cand:cand-v2:8888888888888888", "hardware": {},
            "rows": make_tf_rows(n, 0.02),
        })
    });
    let out2 = cmd_kl_eval(&[
        "--url".into(),
        u_c2,
        "--ref-logits".into(),
        ref_path.display().to_string(),
        "--tokens".into(),
        "12".into(),
        "--top-k".into(),
        "2".into(),
    ])
    .expect("independent --ref-logits positive control");
    let _ = hc2.join();
    let doc2: Value = serde_json::from_str(&out2).unwrap();
    assert_eq!(doc2["eligibility"], "RELEASE_ELIGIBLE");
    assert_eq!(doc2["reference"]["source"], "logits_file");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p0_2_multi_regime_dispatch_coverage_and_negative_controls() {
    let out = cmd_kl_eval(
        &[
            "--core",
            "mock",
            "--allow-self-reference",
            "--regimes",
            "decode,prefill:7,prefill:8,prefill:9,prefill:32,batched_decode:2,batched_decode:4,verify:8,mtp",
            "--tokens",
            "40",
            "--eval-tail",
            "32",
            "--top-k",
            "16",
        ]
        .map(str::to_string),
    )
    .expect("multi-regime self-consistency matrix succeeds");
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(doc["eligibility"], "SELF_CONSISTENCY_ONLY");
    assert_eq!(doc["passed"], true);
    let regimes = doc["regimes"].as_array().unwrap();
    assert_eq!(regimes.len(), 9);
    let mut sigs = HashSet::new();
    for r in regimes {
        assert_eq!(r["passed"], true, "regime failed: {r}");
        assert_eq!(r["logits_capture_off_mismatches"], 0);
        let sig = r["dispatch"]["dispatch_signature"].as_str().unwrap();
        assert!(sigs.insert(sig.to_string()), "duplicate signature {sig}");
    }
    let verify_reg = regimes.iter().find(|r| r["name"] == "verify_w8").unwrap();
    assert!(verify_reg["dispatch"]["rollback_commits"].as_u64().unwrap() >= 1);
    let mtp_reg = regimes.iter().find(|r| r["name"] == "mtp_c1").unwrap();
    assert!(mtp_reg["dispatch"]["mtp_steps"].as_u64().unwrap() >= 1);
    assert_eq!(mtp_reg["dispatch"]["paired_greedy_mismatches"], 0);

    // Duplicated replay rejected
    let dup_err = cmd_kl_eval(
        &[
            "--core",
            "mock",
            "--allow-self-reference",
            "--regimes",
            "prefill:8,prefill:8",
            "--tokens",
            "16",
            "--top-k",
            "8",
        ]
        .map(str::to_string),
    )
    .unwrap_err();
    assert!(
        dup_err.contains("duplicated dispatch_signature"),
        "{dup_err}"
    );

    // Silent fallback rejected (verify width > max_draft_width + 1)
    let fb_err = cmd_kl_eval(
        &[
            "--core",
            "mock",
            "--allow-self-reference",
            "--regimes",
            "verify:99",
            "--tokens",
            "16",
            "--top-k",
            "8",
        ]
        .map(str::to_string),
    )
    .unwrap_err();
    assert!(fb_err.contains("refusing silent fallback"), "{fb_err}");

    // Failing minority path (M=1 decode passes, M=16 prefill diverges) rejected
    let (u_cand, hc) = spawn_tf_stub(2, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        let shift = if req["mode"].as_str() == Some("prefill") {
            -12.0
        } else {
            0.0
        };
        json!({
            "backend": "cuda_cand", "model_id": "cand-minority-bug", "vocab_size": 32,
            "build_sha256": "3".repeat(64), "server_instance_id": "srv-min-c",
            "backend_identity": "cuda_cand:cand-minority-bug:3333", "hardware": {},
            "rows": make_tf_rows(n, shift),
        })
    });
    let (u_ref, hr) = spawn_tf_stub(1, |req| {
        let n = req["token_ids"].as_array().unwrap().len();
        json!({
            "backend": "fp16_ref", "model_id": "ref-clean", "vocab_size": 32,
            "build_sha256": "4".repeat(64), "server_instance_id": "srv-min-r",
            "backend_identity": "fp16_ref:ref-clean:4444", "hardware": {},
            "rows": make_tf_rows(n, 0.0),
        })
    });
    let dir = tmp_dir("minority");
    let out_file = dir.join("minority_fail.json");
    let min_err = cmd_kl_eval(&[
        "--url".into(),
        u_cand,
        "--ref-url".into(),
        u_ref,
        "--ref-model".into(),
        "ref-clean".into(),
        "--regimes".into(),
        "decode,prefill:16".into(),
        "--tokens".into(),
        "16".into(),
        "--top-k".into(),
        "2".into(),
        "--out".into(),
        out_file.display().to_string(),
    ])
    .unwrap_err();
    let _ = (hc.join(), hr.join());
    assert!(min_err.contains("prefill_m16"), "{min_err}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&out_file).unwrap()).unwrap();
    assert_eq!(saved["passed"], false);
    assert_eq!(saved["regimes"][0]["passed"], true);
    assert_eq!(saved["regimes"][1]["passed"], false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p1_3_speed_quality_join_rejects_mismatched_digests_and_uncovered_regimes() {
    let base_kl = || {
        json!({
            "eligibility": "RELEASE_ELIGIBLE",
            "independent_reference_verified": true,
            "passed": true,
            "candidate": {
                "build_sha256": "a".repeat(64), "weights_sha256": "w".repeat(64),
                "config_digest": "c".repeat(64), "flags_digest": "f".repeat(64),
            },
            "regimes": [{
                "name": "decode_m1", "passed": true, "logits_capture_off_mismatches": 0,
                "dispatch": {"canonical_step_kind": "SF_STEP_DECODE", "slots": 1, "max_row_count": 1},
            }],
        })
    };
    let base_bench = || {
        json!({
            "benchmark_kind": "in_process_microbenchmark",
            "provenance": {
                "core_build_sha256": "a".repeat(64), "weights_sha256": "w".repeat(64),
                "config_digest": "c".repeat(64), "flags_digest": "f".repeat(64),
            },
            "traced_regime": {
                "regime_kind": "decode", "canonical_step_kind": "SF_STEP_DECODE",
                "slots": 1, "row_count": 1, "verify_width": null, "mtp_enabled": false, "logits_capture": false,
            }
        })
    };
    verify_speed_quality_join(&base_bench(), &base_kl()).expect("matching join passes");
    for field in [
        "core_build_sha256",
        "weights_sha256",
        "config_digest",
        "flags_digest",
    ] {
        let mut b = base_bench();
        b["provenance"][field] = json!("z".repeat(64));
        assert!(verify_speed_quality_join(&b, &base_kl()).is_err());
    }
    let mut batched = base_bench();
    batched["traced_regime"]["slots"] = json!(4);
    assert!(verify_speed_quality_join(&batched, &base_kl()).is_err());
    let mut mtp = base_bench();
    mtp["traced_regime"]["canonical_step_kind"] = json!("SF_STEP_DECODE_MTP");
    mtp["traced_regime"]["mtp_enabled"] = json!(true);
    assert!(verify_speed_quality_join(&mtp, &base_kl()).is_err());
    let mut prefill = base_bench();
    prefill["traced_regime"]["canonical_step_kind"] = json!("SF_STEP_PREFILL");
    prefill["traced_regime"]["row_count"] = json!(256);
    assert!(verify_speed_quality_join(&prefill, &base_kl()).is_err());
    let mut kl_off = base_kl();
    kl_off["regimes"][0]["logits_capture_off_mismatches"] = json!(1);
    assert!(verify_speed_quality_join(&base_bench(), &kl_off).is_err());
}
