//! Integration test for `subframe kl-eval --ref-model <dir>` sequential single-GPU comparison.

use serde_json::Value;
use std::process::Command;

#[test]
fn kl_eval_supports_ref_model_with_same_core_sequentially() {
    let bin = env!("CARGO_BIN_EXE_subframe");
    let output = Command::new(bin)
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
        .expect("run subframe kl-eval");
    assert!(
        output.status.success(),
        "subframe kl-eval failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let doc: Value = serde_json::from_slice(&output.stdout).expect("parse kl-eval json");
    assert_eq!(doc["tokens_compared"].as_u64(), Some(8));
    assert_eq!(doc["mean_kl"].as_f64(), Some(0.0));
    assert_eq!(doc["top1_match_rate"].as_f64(), Some(1.0));
}
