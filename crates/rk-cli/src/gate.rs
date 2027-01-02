//! `subframe gate` & `subframe bench` wrappers invoking `python3 -m recipe_testkit`,
//! with fail-closed `--release-candidate` enforcement for KL + precision matrix gates.

use crate::receipt_validate::validate_release_kl_receipt;
use crate::{help, next_arg};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_testkit_src(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        let p = PathBuf::from(dir);
        if p.join("recipe_testkit").is_dir() {
            return Some(p);
        }
        if p.join("src/recipe_testkit").is_dir() {
            return Some(p.join("src"));
        }
        return Some(p);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("testkit/src");
            if candidate.join("recipe_testkit").is_dir() {
                return Some(candidate);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("testkit/src");
            if candidate.join("recipe_testkit").is_dir() {
                return Some(candidate);
            }
        }
    }
    None
}

fn build_pythonpath(extra: &Path) -> String {
    match std::env::var("PYTHONPATH") {
        Ok(existing) if !existing.is_empty() => format!("{}:{existing}", extra.display()),
        _ => extra.display().to_string(),
    }
}

fn missing_testkit_error(explicit: Option<&str>) -> String {
    match explicit {
        Some(dir) => format!(
            "`recipe_testkit` is not importable from `--testkit-dir {dir}`\n  \
             fix: pass `--testkit-dir <path/to/testkit/src>` pointing at the directory containing `recipe_testkit`"
        ),
        None => "`recipe_testkit` is not importable by `python3` (running out-of-tree)\n  \
             fix: pass `--testkit-dir <path/to/testkit/src>` or set `PYTHONPATH=<path/to/testkit/src>`"
            .to_string(),
    }
}

fn recipe_testkit_importable(pythonpath: Option<&str>) -> bool {
    let mut probe = Command::new("python3");
    probe.args(["-c", "import recipe_testkit"]);
    if let Some(pp) = pythonpath {
        probe.env("PYTHONPATH", pp);
    }
    probe
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

fn probe_testkit_gate_help(pythonpath: Option<&str>) -> String {
    let mut probe = Command::new("python3");
    probe.args(["-m", "recipe_testkit", "gate", "--help"]);
    if let Some(pp) = pythonpath {
        probe.env("PYTHONPATH", pp);
    }
    probe
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

fn shlex_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

fn parse_csv_gate_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let prefix = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(val) = args[i].strip_prefix(&prefix) {
            return Some(val);
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub(crate) fn validate_release_candidate_gate_args(
    forward: &[String],
    kl_receipt_path: Option<&str>,
) -> Result<(), String> {
    if has_flag(forward, "--mock") {
        return Err(
            "`subframe gate --release-candidate` forbids `--mock` (release candidate verification requires a real served candidate)"
                .into(),
        );
    }
    if has_flag(forward, "--quick") {
        return Err(
            "`subframe gate --release-candidate` forbids `--quick` (full gate suite + multi-regime KL required)"
                .into(),
        );
    }
    if let Some(skip_raw) = flag_value(forward, "--skip") {
        let skipped = parse_csv_gate_list(skip_raw);
        if skipped.iter().any(|g| g == "kl_eval") {
            return Err("`subframe gate --release-candidate` forbids skipping `kl_eval`".into());
        }
    }
    if let Some(only_raw) = flag_value(forward, "--only") {
        let selected = parse_csv_gate_list(only_raw);
        if !selected.iter().any(|g| g == "kl_eval") {
            return Err(
                "`subframe gate --release-candidate` requires `kl_eval` in `--only`".into(),
            );
        }
    }

    let kl_cmd = flag_value(forward, "--kl-cmd");
    if kl_cmd.is_none() && kl_receipt_path.is_none() {
        return Err(
            "`subframe gate --release-candidate` requires an independent-reference multi-regime KL gate (`--kl-cmd <cmd>` or `--kl-receipt <path>`); KL cannot be silently skipped"
                .into(),
        );
    }
    if let Some(cmd) = kl_cmd {
        let lower = cmd.to_ascii_lowercase();
        for forbidden in [
            "--allow-self-reference",
            "--ref-core mock",
            "--ref-core=mock",
            "_mock-kl",
        ] {
            if lower.contains(forbidden) {
                return Err(format!(
                    "`subframe gate --release-candidate` rejects `--kl-cmd` containing `{forbidden}`"
                ));
            }
        }
    }
    if let Some(path) = kl_receipt_path {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read --kl-receipt `{path}`: {e}"))?;
        let doc: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid JSON in --kl-receipt `{path}`: {e}"))?;
        validate_release_kl_receipt(&doc).map_err(|e| {
            format!("--kl-receipt `{path}` failed release-candidate validation: {e}")
        })?;
    }
    Ok(())
}

pub(crate) fn cmd_gate(args: &[String]) -> Result<String, String> {
    run_testkit_subcommand("gate", help::gate_wrapper_header(), args)
}

pub(crate) fn cmd_bench(args: &[String]) -> Result<String, String> {
    run_testkit_subcommand("bench", help::bench_wrapper_header(), args)
}

fn run_testkit_subcommand(
    subcommand: &str,
    help_header: String,
    args: &[String],
) -> Result<String, String> {
    let mut testkit_dir: Option<String> = None;
    let mut release_candidate = false;
    let mut kl_receipt: Option<String> = None;
    let mut forward: Vec<String> = Vec::with_capacity(args.len());

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--testkit-dir" {
            testkit_dir = Some(next_arg(args, &mut i, "--testkit-dir")?.to_string());
        } else if let Some(val) = a.strip_prefix("--testkit-dir=") {
            if val.is_empty() {
                return Err("--testkit-dir= requires a non-empty path".into());
            }
            testkit_dir = Some(val.to_string());
        } else if subcommand == "gate" && a == "--release-candidate" {
            release_candidate = true;
        } else if subcommand == "gate" && a == "--kl-receipt" {
            kl_receipt = Some(next_arg(args, &mut i, "--kl-receipt")?.to_string());
        } else if subcommand == "gate"
            && let Some(val) = a.strip_prefix("--kl-receipt=")
        {
            if val.is_empty() {
                return Err("--kl-receipt= requires a non-empty path".into());
            }
            kl_receipt = Some(val.to_string());
        } else {
            forward.push(args[i].clone());
        }
        i += 1;
    }

    let wants_help = forward.iter().any(|a| a == "-h" || a == "--help");
    if subcommand == "gate" && !wants_help {
        if release_candidate {
            validate_release_candidate_gate_args(&forward, kl_receipt.as_deref())?;
        } else if let Some(path) = kl_receipt.as_deref() {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read --kl-receipt `{path}`: {e}"))?;
            let doc: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid JSON in --kl-receipt `{path}`: {e}"))?;
            validate_release_kl_receipt(&doc)
                .map_err(|e| format!("--kl-receipt `{path}` invalid: {e}"))?;
        }
    }

    let located = locate_testkit_src(testkit_dir.as_deref());
    let pythonpath = located.as_deref().map(build_pythonpath);

    if subcommand == "gate" && !wants_help && (release_candidate || kl_receipt.is_some()) {
        let help_text = probe_testkit_gate_help(pythonpath.as_deref());
        let supports_rc = help_text.contains("--release-candidate");
        let supports_receipt = help_text.contains("--kl-receipt");
        if release_candidate && supports_rc {
            forward.push("--release-candidate".to_string());
        }
        if let Some(path) = kl_receipt.as_deref() {
            if supports_receipt {
                forward.push("--kl-receipt".to_string());
                forward.push(path.to_string());
            } else if flag_value(&forward, "--kl-cmd").is_none() {
                let q = shlex_single_quote(path);
                let kl_cmd = format!(
                    "python3 -c 'import pathlib,sys; pathlib.Path(sys.argv[2]).write_text(pathlib.Path(sys.argv[1]).read_text())' {q} {{out}}"
                );
                forward.push("--kl-cmd".to_string());
                forward.push(kl_cmd);
            }
        }
    }

    let mut cmd = Command::new("python3");
    cmd.arg("-m").arg("recipe_testkit").arg(subcommand);
    cmd.args(&forward);

    if let Some(pp) = &pythonpath {
        cmd.env("PYTHONPATH", pp);
    }

    if wants_help {
        let output = cmd.output().map_err(|e| {
            format!(
                "failed to invoke `python3 -m recipe_testkit {subcommand}`: {e}\n  \
                 fix: ensure Python 3.11+ is on PATH and either install `recipe_testkit` or pass `--testkit-dir <path/to/testkit/src>`"
            )
        })?;
        if output.status.success() {
            let body = String::from_utf8_lossy(&output.stdout);
            return Ok(format!("{help_header}\n\n{}", body.trim_end()));
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No module named") && stderr.contains("recipe_testkit") {
            return Err(missing_testkit_error(testkit_dir.as_deref()));
        }
        let code = output.status.code().unwrap_or(1);
        return Err(format!(
            "`recipe_testkit {subcommand}` exited with status {code}"
        ));
    }

    let status = cmd.status().map_err(|e| {
        format!(
            "failed to invoke `python3 -m recipe_testkit {subcommand}`: {e}\n  \
             fix: ensure Python 3.11+ is on PATH and either install `recipe_testkit` or pass `--testkit-dir <path/to/testkit/src>`"
        )
    })?;

    if status.success() {
        Ok(String::new())
    } else {
        if !recipe_testkit_importable(pythonpath.as_deref()) {
            return Err(missing_testkit_error(testkit_dir.as_deref()));
        }
        let code = status.code().unwrap_or(1);
        Err(format!(
            "`recipe_testkit {subcommand}` exited with status {code}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_json(tag: &str, doc: &Value) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p =
            std::env::temp_dir().join(format!("rk_gate_{tag}_{}_{ns}.json", std::process::id()));
        std::fs::write(&p, serde_json::to_string_pretty(doc).unwrap()).unwrap();
        p
    }

    fn valid_release_kl_receipt() -> Value {
        let mk_regime = |name: &str, step_kind: &str, slots: u64, max_rc: u64, sig: &str| {
            json!({
                "name": name,
                "tokens_compared": 256,
                "mean_kl": 0.008,
                "peak_kl": 0.09,
                "tail_kl_mean": 0.001,
                "tail_kl_peak": 0.02,
                "top1_matches": 248,
                "top1_match_rate": 0.96875,
                "logits_capture_off_mismatches": 0,
                "passed": true,
                "dispatch": {
                    "canonical_step_kind": step_kind,
                    "slots": slots,
                    "max_row_count": max_rc,
                    "weight_format": "fp4_block",
                    "dispatch_signature": sig,
                }
            })
        };
        json!({
            "schema_version": "subframe.kl_eval.v2",
            "eligibility": "RELEASE_ELIGIBLE",
            "independent_reference_verified": true,
            "passed": true,
            "candidate": {
                "backend": "cuda_custom",
                "model_id": "cand-model",
                "build_sha256": "a".repeat(64),
                "backend_identity": "cuda_custom:cand-model:aaaaaaaaaaaaaaaa",
            },
            "reference": {
                "backend": "fp16_reference",
                "model_id": "ref-model",
                "build_sha256": "b".repeat(64),
                "backend_identity": "fp16_reference:ref-model:bbbbbbbbbbbbbbbb",
            },
            "regimes": [
                mk_regime("decode_m1", "SF_STEP_DECODE", 1, 1, "sig_decode_m1"),
                mk_regime("prefill_m256", "SF_STEP_PREFILL", 1, 256, "sig_prefill_m256"),
                mk_regime("batched_decode_c4", "SF_STEP_DECODE", 4, 1, "sig_batched_c4"),
            ],
        })
    }

    #[test]
    fn locates_workspace_testkit_and_runs_mock_quick_gate() {
        let found = locate_testkit_src(None).expect("workspace testkit/src should be discoverable");
        assert!(found.join("recipe_testkit").is_dir());

        let out = cmd_gate(&["--mock".to_string(), "--quick".to_string()]);
        assert!(out.is_ok(), "subframe gate --mock --quick failed: {out:?}");

        let bench_ok = cmd_bench(&["--mock".to_string()]);
        assert!(
            bench_ok.is_ok(),
            "subframe bench --mock failed: {bench_ok:?}"
        );

        let bench_rejected = cmd_bench(&["--benchmark".to_string(), "custom".to_string()]);
        assert!(bench_rejected.is_err());
    }

    #[test]
    fn release_candidate_gate_rejects_omitted_kl_mock_quick_skip_and_bad_receipts() {
        // Missing KL cmd and receipt
        let err = validate_release_candidate_gate_args(&[], None).unwrap_err();
        assert!(err.contains("KL cannot be silently skipped"), "{err}");

        // --mock and --quick rejected
        assert!(validate_release_candidate_gate_args(&["--mock".into()], None).is_err());
        assert!(validate_release_candidate_gate_args(&["--quick".into()], None).is_err());
        assert!(
            validate_release_candidate_gate_args(&["--skip".into(), "kl_eval".into()], None)
                .is_err()
        );
        assert!(
            validate_release_candidate_gate_args(
                &["--only".into(), "health,determinism".into()],
                None
            )
            .is_err()
        );
        // Self-reference command rejected
        assert!(
            validate_release_candidate_gate_args(
                &[
                    "--kl-cmd".into(),
                    "subframe kl-eval --core lib.so --allow-self-reference".into()
                ],
                None
            )
            .is_err()
        );

        // Positive control: complete independent multi-regime receipt passes validation
        let good = valid_release_kl_receipt();
        let good_p = tmp_json("good", &good);
        validate_release_candidate_gate_args(&[], Some(&good_p.display().to_string()))
            .expect("valid release receipt passes");
        // Equals-form --kl-receipt=<path> is parsed (reports read error on nonexistent path, not missing-KL)
        let eq_err = cmd_gate(&[
            "--release-candidate".into(),
            "--kl-receipt=/nonexistent/kl_rc_receipt.json".into(),
        ])
        .unwrap_err();
        assert!(
            eq_err.contains("failed to read --kl-receipt `/nonexistent/kl_rc_receipt.json`"),
            "{eq_err}"
        );

        // Equals-form --kl-cmd=<cmd> with forbidden self-ref is rejected
        assert!(
            validate_release_candidate_gate_args(
                &["--kl-cmd=subframe kl-eval --core lib.so --allow-self-reference".into()],
                None
            )
            .is_err()
        );

        let _ = std::fs::remove_file(&good_p);

        // Negative controls on receipts:
        let mut self_only = valid_release_kl_receipt();
        self_only["eligibility"] = json!("SELF_CONSISTENCY_ONLY");
        let mut one_tok = valid_release_kl_receipt();
        one_tok["regimes"][0]["tokens_compared"] = json!(1);
        let mut missing_prefill = valid_release_kl_receipt();
        missing_prefill["regimes"] =
            json!([missing_prefill["regimes"][0], missing_prefill["regimes"][2]]);
        let mut failing_minority = valid_release_kl_receipt();
        failing_minority["regimes"][1]["passed"] = json!(false);
        let mut missing_precision = valid_release_kl_receipt();
        missing_precision["regimes"][0]["dispatch"]["weight_format"] = json!("undisclosed");
        let mut dup_replay = valid_release_kl_receipt();
        dup_replay["regimes"][2]["dispatch"]["dispatch_signature"] = json!("sig_decode_m1");
        let mut zero_top1 = valid_release_kl_receipt();
        zero_top1["regimes"][0]["top1_matches"] = json!(0);
        zero_top1["regimes"][0]["top1_match_rate"] = json!(0.0);

        for (name, bad) in [
            ("self_only", self_only),
            ("one_tok", one_tok),
            ("missing_prefill", missing_prefill),
            ("failing_minority", failing_minority),
            ("missing_precision", missing_precision),
            ("dup_replay", dup_replay),
            ("zero_top1", zero_top1),
        ] {
            let p = tmp_json(name, &bad);
            let res = validate_release_candidate_gate_args(&[], Some(&p.display().to_string()));
            let _ = std::fs::remove_file(&p);
            assert!(res.is_err(), "expected `{name}` receipt to fail validation");
        }
    }

    #[test]
    fn surfaces_testkit_dir_hint_when_recipe_testkit_not_importable() {
        let err = cmd_gate(&[
            "--testkit-dir".to_string(),
            "/nonexistent/testkit/src".to_string(),
            "--help".to_string(),
        ])
        .unwrap_err();
        assert!(err.contains("--testkit-dir <path/to/testkit/src>"), "{err}");
        let msg = missing_testkit_error(None);
        assert!(msg.contains("--testkit-dir <path/to/testkit/src>"));
    }
}
