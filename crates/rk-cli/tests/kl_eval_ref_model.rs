//! Integration tests against the compiled `subframe` binary for P0-1/P0-2/P0-3/P1-3 controls.

use serde_json::{Value, json};
use std::process::Command;

#[test]
fn kl_eval_binary_enforces_independent_ref_and_allows_explicit_self_consistency() {
    let bin = env!("CARGO_BIN_EXE_subframe");

    // 1. Default mock/self-reference without --allow-self-reference MUST fail
    let rejected = Command::new(bin)
        .args([
            "kl-eval",
            "--core",
            "mock",
            "--model",
            "mock/weights",
            "--ref-model",
            "mock/weights",
            "--tokens",
            "8",
        ])
        .output()
        .expect("run subframe kl-eval without opt-in");
    assert!(
        !rejected.status.success(),
        "expected kl-eval without independent reference to fail, got stdout={}",
        String::from_utf8_lossy(&rejected.stdout)
    );

    // 2. Removed decode16 alias MUST fail even with --allow-self-reference
    let d16 = Command::new(bin)
        .args([
            "kl-eval",
            "--core",
            "mock",
            "--allow-self-reference",
            "--mode",
            "decode16",
            "--tokens",
            "8",
        ])
        .output()
        .expect("run subframe kl-eval decode16");
    assert!(!d16.status.success(), "decode16 should be rejected");
    assert!(
        String::from_utf8_lossy(&d16.stderr).contains("decode16"),
        "stderr={}",
        String::from_utf8_lossy(&d16.stderr)
    );

    // 3. Explicit --allow-self-reference succeeds and tags receipt SELF_CONSISTENCY_ONLY
    let self_ok = Command::new(bin)
        .args([
            "kl-eval",
            "--core",
            "mock",
            "--model",
            "mock/weights",
            "--ref-model",
            "mock/weights",
            "--allow-self-reference",
            "--tokens",
            "16",
        ])
        .output()
        .expect("run subframe kl-eval --allow-self-reference");
    assert!(
        self_ok.status.success(),
        "subframe kl-eval --allow-self-reference failed: stderr={}",
        String::from_utf8_lossy(&self_ok.stderr)
    );
    let doc: Value = serde_json::from_slice(&self_ok.stdout).expect("parse kl-eval json");
    assert_eq!(doc["eligibility"], "SELF_CONSISTENCY_ONLY");
    assert_eq!(doc["independent_reference_verified"], false);
    assert_eq!(doc["tokens_compared"].as_u64(), Some(16));
    assert_eq!(doc["mean_kl"].as_f64(), Some(0.0));
    assert_eq!(doc["top1_match_rate"].as_f64(), Some(1.0));
}

#[test]
fn gate_release_candidate_and_bench_decode_microbenchmark_controls() {
    let bin = env!("CARGO_BIN_EXE_subframe");

    // 1. gate --release-candidate without KL MUST fail
    let gate_no_kl = Command::new(bin)
        .args([
            "gate",
            "--release-candidate",
            "--url",
            "http://127.0.0.1:9999",
        ])
        .output()
        .expect("run subframe gate --release-candidate");
    assert!(!gate_no_kl.status.success());
    let stderr = String::from_utf8_lossy(&gate_no_kl.stderr);
    assert!(
        stderr.contains("KL cannot be silently skipped"),
        "unexpected stderr: {stderr}"
    );

    // 2. gate --release-candidate --mock MUST fail
    let gate_mock = Command::new(bin)
        .args(["gate", "--release-candidate", "--mock"])
        .output()
        .expect("run subframe gate --release-candidate --mock");
    assert!(!gate_mock.status.success());

    // 3. bench-decode emits benchmark_kind + provenance + traced_regime
    let bench = Command::new(bin)
        .args([
            "bench-decode",
            "--core",
            "mock",
            "--mode",
            "decode",
            "--batch-size",
            "2",
            "--steps",
            "4",
            "--warmup",
            "1",
            "--json",
        ])
        .output()
        .expect("run subframe bench-decode");
    assert!(
        bench.status.success(),
        "bench-decode failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bdoc: Value = serde_json::from_slice(&bench.stdout).expect("parse bench-decode json");
    assert_eq!(bdoc["benchmark_kind"], "in_process_microbenchmark");
    assert!(bdoc["provenance"]["core_build_sha256"].is_string());
    assert!(bdoc["provenance"]["flags_digest"].is_string());
    assert_eq!(bdoc["traced_regime"]["regime_kind"], "batched_decode");
    assert_eq!(bdoc["traced_regime"]["slots"], json!(2));
}
