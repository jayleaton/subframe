//! `rk serve` subcommand: boot OpenAI-compatible HTTP/SSE server over `rk-scheduler`.

use crate::profile::HardwareProfile;
use crate::{load_core_library, next_arg, parse_u16, parse_u32, parse_usize};
use rk_abi::{CoreCreateConfig, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{DrafterLoadConfig, EngineConfig, SchedulerConfig, SpecMode};
use rk_server::{AppState, InferenceBackend, SchedulerBackend, ServerConfig, serve};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig, load_from_dir};
use std::path::Path;
use std::sync::Arc;

const DEFAULT_MAX_BATCH_SIZE: usize = 16;
const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ServeArgs {
    core: String,
    model: String,
    model_name: Option<String>,
    profile: Option<String>,
    drafter: Option<String>,
    spec_mode: Option<SpecMode>,
    host: String,
    port: u16,
    allow_reload: bool,
    max_batch_size: Option<usize>,
    max_context_tokens: Option<usize>,
    device: u32,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            core: "mock".to_string(),
            model: "mock/weights".to_string(),
            model_name: None,
            profile: None,
            drafter: None,
            spec_mode: None,
            host: "127.0.0.1".to_string(),
            port: 8080,
            allow_reload: false,
            max_batch_size: None,
            max_context_tokens: None,
            device: 0,
        }
    }
}

fn parse_args(args: &[String]) -> Result<ServeArgs, String> {
    let mut cfg = ServeArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--core" => cfg.core = next_arg(args, &mut i, "--core")?.to_string(),
            "--model" => cfg.model = next_arg(args, &mut i, "--model")?.to_string(),
            "--model-name" => {
                cfg.model_name = Some(next_arg(args, &mut i, "--model-name")?.to_string());
            }
            "--profile" => cfg.profile = Some(next_arg(args, &mut i, "--profile")?.to_string()),
            "--drafter" => cfg.drafter = Some(next_arg(args, &mut i, "--drafter")?.to_string()),
            "--spec-mode" => {
                let raw = next_arg(args, &mut i, "--spec-mode")?;
                cfg.spec_mode = Some(SpecMode::parse(raw)?);
            }
            "--host" => cfg.host = next_arg(args, &mut i, "--host")?.to_string(),
            "--port" => cfg.port = parse_u16(next_arg(args, &mut i, "--port")?, "--port")?,
            "--allow-reload" => cfg.allow_reload = true,
            "--max-batch-size" => {
                cfg.max_batch_size = Some(parse_usize(
                    next_arg(args, &mut i, "--max-batch-size")?,
                    "--max-batch-size",
                )?);
            }
            "--max-context-tokens" => {
                cfg.max_context_tokens = Some(parse_usize(
                    next_arg(args, &mut i, "--max-context-tokens")?,
                    "--max-context-tokens",
                )?);
            }
            "--device" => cfg.device = parse_u32(next_arg(args, &mut i, "--device")?, "--device")?,
            "--help" | "-h" => {
                return Err(
                    "usage: rk serve [--core <path|mock>] [--model <dir>] [--model-name <name>] \
                     [--profile <hardware.toml>] [--drafter <path|mock|none>] \
                     [--spec-mode <auto|off|mtp|draft>] [--host <addr>] [--port <port>] \
                     [--allow-reload] [--max-batch-size <n>] [--max-context-tokens <n>] \
                     [--device <idx>]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown `rk serve` option `{other}`")),
        }
        i += 1;
    }
    Ok(cfg)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedServeConfig {
    max_batch_size: usize,
    max_context_tokens: usize,
    spec_mode: SpecMode,
    drafter_spec: Option<String>,
    prefill_chunk_cold: usize,
    prefill_chunk_mixed: usize,
}

fn resolve_serve_config(
    args: &ServeArgs,
    profile: Option<&HardwareProfile>,
) -> Result<ResolvedServeConfig, String> {
    let max_batch_size = args
        .max_batch_size
        .or_else(|| profile.and_then(|p| p.max_batch_size))
        .unwrap_or(DEFAULT_MAX_BATCH_SIZE);
    if max_batch_size == 0 {
        return Err("--max-batch-size must be >= 1".to_string());
    }
    let max_context_tokens = args
        .max_context_tokens
        .or_else(|| profile.and_then(|p| p.max_context_tokens))
        .unwrap_or(DEFAULT_MAX_CONTEXT_TOKENS);
    if max_context_tokens == 0 {
        return Err("--max-context-tokens must be >= 1".to_string());
    }
    let spec_mode = args
        .spec_mode
        .or_else(|| profile.and_then(|p| p.spec_mode))
        .unwrap_or(SpecMode::Auto);
    let drafter_raw = args
        .drafter
        .clone()
        .or_else(|| profile.and_then(|p| p.drafter.clone()));
    let drafter_spec = match drafter_raw.as_deref() {
        None => None,
        Some(s) if s.trim().is_empty() || s.eq_ignore_ascii_case("none") => None,
        Some(other) => Some(other.to_string()),
    };

    let prefill_chunk_cold = profile.map_or(
        rk_scheduler::DEFAULT_PREFILL_CHUNK_COLD,
        HardwareProfile::prefill_chunk_cold,
    );
    let prefill_chunk_mixed = profile.map_or(
        rk_scheduler::DEFAULT_PREFILL_CHUNK_MIXED,
        HardwareProfile::prefill_chunk_mixed,
    );

    Ok(ResolvedServeConfig {
        max_batch_size,
        max_context_tokens,
        spec_mode,
        drafter_spec,
        prefill_chunk_cold,
        prefill_chunk_mixed,
    })
}

fn build_drafter_config(
    spec_mode: SpecMode,
    drafter_spec: Option<&str>,
) -> Option<DrafterLoadConfig> {
    if spec_mode == SpecMode::Off || spec_mode == SpecMode::Mtp {
        return None;
    }
    let spec = drafter_spec?;
    let drafter_dir = if spec == "mock" {
        "mock/drafter".to_string()
    } else {
        spec.to_string()
    };
    Some(DrafterLoadConfig {
        drafter_dir,
        max_draft_width: 0,
        flags: 0,
    })
}

fn load_tokenizer_for_model(
    model_dir: &str,
) -> Result<(Arc<dyn Tokenizer>, TokenizerConfig), String> {
    let dir = Path::new(model_dir);
    let tok_json = dir.join("tokenizer.json");
    if tok_json.is_file() {
        let (tok, cfg) =
            load_from_dir(dir).map_err(|e| format!("failed to load tokenizer: {e}"))?;
        Ok((Arc::from(tok), cfg))
    } else {
        Ok((Arc::new(MockTokenizer), TokenizerConfig::default()))
    }
}

pub(crate) fn cmd_serve(args: &[String]) -> Result<String, String> {
    let cfg = parse_args(args)?;
    let profile = match &cfg.profile {
        Some(path) => Some(HardwareProfile::load(Path::new(path))?),
        None => None,
    };
    let resolved = resolve_serve_config(&cfg, profile.as_ref())?;

    let lib = load_core_library(&cfg.core)?;
    let (_, dev_caps) = lib
        .probe_caps(cfg.device)
        .map_err(|e| format!("probe_caps failed: {e}"))?;
    let kv_budget = match &profile {
        Some(prof) => prof.kv_budget(&dev_caps),
        None => KvBudget {
            device_bytes: dev_caps.vram_bytes,
            host_ram_bytes: dev_caps.uma_carveout_bytes,
            nvme_bytes: 0,
        },
    };

    let (tokenizer, tokenizer_config) = load_tokenizer_for_model(&cfg.model)?;
    let metrics = Arc::new(MetricsRegistry::new());

    let create_cfg = CoreCreateConfig {
        device_index: cfg.device,
        max_batch_slots: resolved.max_batch_size as u32,
        max_seq_len: resolved.max_context_tokens.min(u32::MAX as usize) as u32,
        ..Default::default()
    };
    let weight_cfg = WeightLoadConfig {
        model_dir: cfg.model.clone(),
        ..Default::default()
    };
    let drafter_cfg = build_drafter_config(resolved.spec_mode, resolved.drafter_spec.as_deref());

    let sched_cfg = SchedulerConfig {
        max_batch_size: resolved.max_batch_size,
        max_context_tokens: resolved.max_context_tokens,
        kv_budget,
    };
    let mut engine_cfg = EngineConfig::from_scheduler(sched_cfg);
    engine_cfg.spec_mode = resolved.spec_mode;
    engine_cfg.enable_speculation = resolved.spec_mode != SpecMode::Off;
    engine_cfg.prefill_chunk_cold = resolved.prefill_chunk_cold;
    engine_cfg.prefill_chunk_mixed = resolved.prefill_chunk_mixed;
    engine_cfg.eos_token_ids = vec![tokenizer.eos_token_id()];

    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            create_cfg,
            weight_cfg,
            drafter_cfg.clone(),
            engine_cfg,
            Arc::clone(&metrics),
        )
        .map_err(|e| format!("failed to start scheduler backend: {e}"))?,
    );
    let meta = backend.metadata();
    let model_name = cfg
        .model_name
        .unwrap_or_else(|| meta.model_id().to_string());

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let mut server_cfg = ServerConfig::new(
        bind_addr.clone(),
        model_name.clone(),
        SchedulerConfig {
            max_batch_size: resolved.max_batch_size,
            max_context_tokens: resolved
                .max_context_tokens
                .min(meta.model.max_seq_len as usize),
            kv_budget,
        },
    );
    server_cfg.allow_reload = cfg.allow_reload;

    let state = AppState::new(server_cfg, backend, tokenizer, tokenizer_config, metrics);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;

    let drafter_label = drafter_cfg
        .as_ref()
        .map_or("none", |d| d.drafter_dir.as_str());
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query local addr: {e}"))?;
        eprintln!(
            "rk serve listening on http://{local_addr} (backend={}, model={model_name}, \
             spec_mode={}, drafter={drafter_label}, allow_reload={})",
            meta.backend_name(),
            resolved.spec_mode.as_str(),
            cfg.allow_reload
        );
        serve(listener, state, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| format!("server exited with error: {e}"))
    })?;

    Ok(String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parses_drafter_and_spec_mode_flags() {
        let args = parse_args(&s(&[
            "--core",
            "mock",
            "--drafter",
            "mock",
            "--spec-mode",
            "draft",
            "--max-batch-size",
            "8",
            "--port",
            "9090",
        ]))
        .expect("parse args");
        assert_eq!(args.drafter.as_deref(), Some("mock"));
        assert_eq!(args.spec_mode, Some(SpecMode::Draft));
        assert_eq!(args.max_batch_size, Some(8));
        assert_eq!(args.port, 9090);

        let err = parse_args(&s(&["--spec-mode", "bogus"])).unwrap_err();
        assert!(err.contains("invalid spec mode"));
    }

    #[test]
    fn cli_flags_override_profile_defaults() {
        let prof = HardwareProfile::parse(
            r#"
            [scheduler]
            max_batch_size = 4
            max_context_tokens = 8192
            spec_mode = "mtp"
            drafter = "mock"
            "#,
        )
        .unwrap();

        // Profile defaults apply when CLI flags are omitted.
        let r1 = resolve_serve_config(&ServeArgs::default(), Some(&prof)).unwrap();
        assert_eq!(r1.max_batch_size, 4);
        assert_eq!(r1.max_context_tokens, 8192);
        assert_eq!(r1.spec_mode, SpecMode::Mtp);
        assert_eq!(r1.drafter_spec.as_deref(), Some("mock"));
        // MTP mode intentionally does not load an external drafter.
        assert!(build_drafter_config(r1.spec_mode, r1.drafter_spec.as_deref()).is_none());

        // Explicit CLI flags win over profile values.
        let cli = parse_args(&s(&[
            "--max-batch-size",
            "12",
            "--spec-mode",
            "off",
            "--drafter",
            "none",
        ]))
        .unwrap();
        let r2 = resolve_serve_config(&cli, Some(&prof)).unwrap();
        assert_eq!(r2.max_batch_size, 12);
        assert_eq!(r2.max_context_tokens, 8192);
        assert_eq!(r2.spec_mode, SpecMode::Off);
        assert_eq!(r2.drafter_spec, None);
        assert!(build_drafter_config(r2.spec_mode, r2.drafter_spec.as_deref()).is_none());

        // Auto mode + mock drafter maps to `mock/drafter`.
        let d = build_drafter_config(SpecMode::Auto, Some("mock")).expect("drafter cfg");
        assert_eq!(d.drafter_dir, "mock/drafter");
    }
}
