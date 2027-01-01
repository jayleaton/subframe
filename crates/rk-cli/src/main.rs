//! `subframe` CLI entrypoint: `new`, `check-abi`, `serve`, `bench`, `bench-decode`, `kl-eval`,
//! `capabilities`, `inspect`, `gate`, and `info`.

mod bench;
mod bench_decode;
mod bench_modes;
mod bench_verify;
mod check_abi;
mod dp_serve;
mod gate;
mod help;
mod inspect;
mod kl_eval;
mod kl_eval_exec;
mod kl_eval_io;
mod kl_eval_policy;
mod kl_eval_regime;
mod kl_eval_session;
mod kl_eval_spec_exec;
mod manifest;
mod new_cmd;
mod precision_validate;
mod profile;
mod provenance;
mod receipt_validate;
mod serve;
mod topology;
mod worker;

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLaunchConfig, CoreLibrary, SF_ABI_VERSION_MAJOR,
    SF_ABI_VERSION_MINOR, WeightLoadConfig,
};
use rk_server::ENDPOINTS;
use std::process::ExitCode;
use std::sync::Arc;

pub(crate) fn load_core_library(spec: &str) -> Result<Arc<CoreLibrary>, String> {
    if spec == "mock" {
        rk_mock_core::load_static().map_err(|e| e.to_string())
    } else {
        // SAFETY: Caller explicitly selected a core shared library path via `--core` or `subframe.toml`.
        unsafe { CoreLibrary::load_dynamic(spec) }.map_err(|e| e.to_string())
    }
}

pub(crate) fn open_loaded_core_with_launch(
    core_spec: &str,
    launch: &CoreLaunchConfig,
) -> Result<(Arc<CoreLibrary>, CoreHandle), String> {
    launch
        .validate()
        .map_err(|e| format!("invalid core launch config: {e}"))?;
    let lib = load_core_library(core_spec)?;
    let mut handle = CoreHandle::create(Arc::clone(&lib), &launch.create)
        .map_err(|e| format!("core_create failed: {e}"))?;
    handle
        .load_weights(&launch.weights)
        .map_err(|e| format!("core_load_weights failed: {e}"))?;
    Ok((lib, handle))
}

pub(crate) fn open_loaded_core(
    core_spec: &str,
    model_dir: &str,
    device_index: u32,
    max_batch_slots: u32,
    max_seq_len: u32,
) -> Result<(Arc<CoreLibrary>, CoreHandle), String> {
    let launch = CoreLaunchConfig {
        create: CoreCreateConfig {
            device_index,
            max_batch_slots,
            max_seq_len,
            ..Default::default()
        },
        weights: WeightLoadConfig {
            model_dir: model_dir.to_string(),
            ..Default::default()
        },
    };
    open_loaded_core_with_launch(core_spec, &launch)
}

pub(crate) fn next_arg<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

pub(crate) fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer `{val}` for {flag}"))
}

pub(crate) fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|_| format!("invalid u32 `{val}` for {flag}"))
}

pub(crate) fn parse_u64(val: &str, flag: &str) -> Result<u64, String> {
    val.parse::<u64>()
        .map_err(|_| format!("invalid u64 `{val}` for {flag}"))
}

pub(crate) fn parse_u16(val: &str, flag: &str) -> Result<u16, String> {
    val.parse::<u16>()
        .map_err(|_| format!("invalid port `{val}` for {flag}"))
}

fn load_mock_metadata() -> Result<rk_abi::CoreMetadata, String> {
    let (_, core) = open_loaded_core("mock", "mock/weights", 0, 0, 0)?;
    core.snapshot_metadata().map_err(|err| err.to_string())
}

fn cmd_info(args: &[String]) -> Result<String, String> {
    if let Some(arg) = args.first() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(help::info_help()),
            other => {
                return Err(format!(
                    "unknown `subframe info` option `{other}` (run `subframe info --help`)"
                ));
            }
        }
    }
    let meta = load_mock_metadata()?;
    Ok(format!(
        "subframe {} (abi v{}.{}, default mock backend={}, model={}, endpoints={})",
        env!("CARGO_PKG_VERSION"),
        SF_ABI_VERSION_MAJOR,
        SF_ABI_VERSION_MINOR,
        meta.backend_name(),
        meta.model_id(),
        ENDPOINTS.join(",")
    ))
}

fn run(args: &[String]) -> Result<String, String> {
    match args.first().map(String::as_str) {
        None => cmd_info(&[]),
        Some("info") => cmd_info(&args[1..]),
        Some("--version" | "-V") => Ok(format!("subframe {}", env!("CARGO_PKG_VERSION"))),
        Some("--help" | "-h" | "help") => Ok(help::usage()),
        Some("new") => new_cmd::cmd_new(&args[1..]),
        Some("check-abi") => check_abi::cmd_check_abi(&args[1..]),
        Some("serve") => serve::cmd_serve(&args[1..]),
        Some("worker") => worker::cmd_worker(&args[1..]),
        Some("bench") => gate::cmd_bench(&args[1..]),
        Some("bench-decode") => bench::cmd_bench_decode(&args[1..]),
        Some("kl-eval") => kl_eval::cmd_kl_eval(&args[1..]),
        Some("capabilities") => inspect::cmd_capabilities(&args[1..]),
        Some("inspect") => inspect::cmd_inspect(&args[1..]),
        Some("gate") => gate::cmd_gate(&args[1..]),
        Some(other) => Err(format!(
            "unknown subcommand `{other}`\n  fix: run `subframe --help` for available subcommands"
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(out) => {
            if !out.is_empty() {
                println!("{out}");
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("subframe: {err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rk_weights::safetensors::encode_safetensors;
    use serde_json::Value;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cli_info_abi_capabilities_bench_and_kl_eval_succeed() {
        let info = run(&["info".to_string()]).expect("info succeeds");
        assert!(info.contains("abi v1.0"));
        assert!(info.contains("cpu_mock"));
        assert!(info.contains("/v1/chat/completions"));

        let abi = run(&[
            "check-abi".to_string(),
            "--core".to_string(),
            "mock".to_string(),
        ])
        .expect("check-abi succeeds");
        assert!(abi.starts_with("abi v1.0: ok"));

        let caps_str = run(&[
            "capabilities".to_string(),
            "--core".to_string(),
            "mock".to_string(),
        ])
        .expect("capabilities succeeds");
        let caps: Value = serde_json::from_str(&caps_str).unwrap();
        assert_eq!(caps["backend"], "cpu_mock");
        assert_eq!(caps["core_capabilities"]["supports_logits_topk"], true);
        assert!(caps["model"]["weights_bytes"].is_u64());
        assert!(caps["model"]["kv_pool_bytes"].is_u64());
        assert!(caps["model"]["recurrent_pool_bytes"].is_u64());
        assert!(caps["model"]["scratch_arena_bytes"].is_u64());
        assert!(caps["model"]["core_cap_flag_names"].is_array());
        assert!(caps["model"]["state_flag_names"].is_array());
        assert!(caps["device"]["runtime_flag_names"].is_array());
        assert!(caps["isa"]["feature_flag_names"].is_array());

        let bench_str = run(&[
            "bench-decode".to_string(),
            "--core".to_string(),
            "mock".to_string(),
            "--steps".to_string(),
            "16".to_string(),
            "--warmup".to_string(),
            "2".to_string(),
            "--profile".to_string(),
            "--json".to_string(),
        ])
        .expect("bench-decode succeeds");
        let bench: Value = serde_json::from_str(&bench_str).unwrap();
        assert_eq!(bench["benchmark_kind"], "in_process_microbenchmark");
        assert!(bench["provenance"]["core_build_sha256"].is_string());
        assert_eq!(
            bench["traced_regime"]["canonical_step_kind"],
            "SF_STEP_DECODE"
        );
        assert_eq!(bench["steps"], 16);
        assert!(bench["tokens_per_sec"].as_f64().unwrap() > 0.0);
        assert!(bench["wall_step_p50_us"].as_f64().unwrap() >= 0.0);
        assert!(bench["wall_step_p99_us"].as_f64().unwrap() >= 0.0);
        assert!(bench["graphs_replayed_total"].is_u64());
        assert!(bench["graphs_replayed_per_step"].as_f64().unwrap() >= 0.0);
        assert!(bench["launches_per_step"].as_f64().unwrap() >= 0.0);

        let dir = tmp_dir("rk_cli_kl");
        let out_path = dir.join("kl.json");
        let kl_str = run(&[
            "kl-eval".to_string(),
            "--core".to_string(),
            "mock".to_string(),
            "--allow-self-reference".to_string(),
            "--mode".to_string(),
            "verify16".to_string(),
            "--tokens".to_string(),
            "32".to_string(),
            "--out".to_string(),
            out_path.display().to_string(),
        ])
        .expect("kl-eval succeeds");
        let kl: Value = serde_json::from_str(&kl_str).unwrap();
        assert_eq!(kl["eligibility"], "SELF_CONSISTENCY_ONLY");
        assert_eq!(kl["independent_reference_verified"], false);
        assert_eq!(kl["tokens_compared"], 32);
        assert_eq!(kl["mean_kl"].as_f64().unwrap(), 0.0);
        assert_eq!(kl["peak_kl"].as_f64().unwrap(), 0.0);
        assert_eq!(kl["top1_match_rate"].as_f64().unwrap(), 1.0);
        assert!(out_path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_inspect_reads_safetensors_fixture() {
        let dir = tmp_dir("rk_cli_inspect");
        let raw_w: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes = encode_safetensors(&[("model.embed.weight", "F32", &[2, 2], &raw_w)], None);
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"example","hidden_size":2,"vocab_size":2}"#,
        )
        .unwrap();

        let out = run(&[
            "inspect".to_string(),
            dir.display().to_string(),
            "--json".to_string(),
            "--tensors".to_string(),
        ])
        .expect("inspect succeeds");
        let doc: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(doc["tensor_count"], 1);
        assert_eq!(doc["total_bytes"], 16);
        assert_eq!(doc["tensors"][0]["name"], "model.embed.weight");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_subcommands_accept_help_with_ok_and_usage() {
        let subcommands = [
            "new",
            "check-abi",
            "serve",
            "worker",
            "bench",
            "bench-decode",
            "kl-eval",
            "capabilities",
            "inspect",
            "gate",
            "info",
        ];
        for sub in subcommands {
            for flag in ["-h", "--help"] {
                let out = run(&[sub.to_string(), flag.to_string()])
                    .unwrap_or_else(|e| panic!("`subframe {sub} {flag}` failed: {e}"));
                assert!(
                    out.contains(&format!("Usage: subframe {sub}")),
                    "`subframe {sub} {flag}` missing usage header:\n{out}"
                );
            }
        }
        let top = run(&["--help".to_string()]).expect("top --help");
        assert!(top.contains("Usage: subframe <subcommand>"));
        let err = run(&["info".to_string(), "--bogus".to_string()]).unwrap_err();
        assert!(err.contains("unknown `subframe info` option"));
    }
}
