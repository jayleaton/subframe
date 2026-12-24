//! `rk serve` subcommand: boot OpenAI-compatible HTTP/SSE server over a model core.

use crate::{load_core_library, next_arg, parse_u16, parse_u32, parse_usize};
use rk_abi::{CoreCreateConfig, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::SchedulerConfig;
use rk_server::{
    AppState, CoreThreadBackend, InferenceBackend, ServerConfig, ServerMetrics, serve,
};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig, load_from_dir};
use std::path::Path;
use std::sync::Arc;

struct ServeArgs {
    core: String,
    model: String,
    model_name: Option<String>,
    profile: Option<String>,
    host: String,
    port: u16,
    allow_reload: bool,
    max_batch_size: usize,
    max_context_tokens: usize,
    device: u32,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            core: "mock".to_string(),
            model: "mock/weights".to_string(),
            model_name: None,
            profile: None,
            host: "127.0.0.1".to_string(),
            port: 8080,
            allow_reload: false,
            max_batch_size: 16,
            max_context_tokens: 49_152,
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
            "--host" => cfg.host = next_arg(args, &mut i, "--host")?.to_string(),
            "--port" => cfg.port = parse_u16(next_arg(args, &mut i, "--port")?, "--port")?,
            "--allow-reload" => cfg.allow_reload = true,
            "--max-batch-size" => {
                cfg.max_batch_size = parse_usize(
                    next_arg(args, &mut i, "--max-batch-size")?,
                    "--max-batch-size",
                )?;
            }
            "--max-context-tokens" => {
                cfg.max_context_tokens = parse_usize(
                    next_arg(args, &mut i, "--max-context-tokens")?,
                    "--max-context-tokens",
                )?;
            }
            "--device" => cfg.device = parse_u32(next_arg(args, &mut i, "--device")?, "--device")?,
            "--help" | "-h" => {
                return Err(
                    "usage: rk serve [--core <path|mock>] [--model <dir>] [--model-name <name>] \
                     [--profile <hardware.toml>] [--host <addr>] [--port <port>] [--allow-reload] \
                     [--max-batch-size <n>] [--max-context-tokens <n>] [--device <idx>]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown `rk serve` option `{other}`")),
        }
        i += 1;
    }
    Ok(cfg)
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
    if let Some(profile_path) = &cfg.profile
        && !Path::new(profile_path).is_file()
    {
        return Err(format!("hardware profile not found: {profile_path}"));
    }

    let lib = load_core_library(&cfg.core)?;
    let metrics = Arc::new(MetricsRegistry::new());
    let server_metrics = Arc::new(ServerMetrics::new());

    let create_cfg = CoreCreateConfig {
        device_index: cfg.device,
        max_batch_slots: cfg.max_batch_size as u32,
        max_seq_len: cfg.max_context_tokens.min(u32::MAX as usize) as u32,
        ..Default::default()
    };
    let weight_cfg = WeightLoadConfig {
        model_dir: cfg.model.clone(),
        ..Default::default()
    };

    let backend = Arc::new(
        CoreThreadBackend::start(
            lib,
            create_cfg,
            weight_cfg,
            Arc::clone(&metrics),
            Arc::clone(&server_metrics),
        )
        .map_err(|e| format!("failed to start inference backend: {e}"))?,
    );
    let meta = backend.metadata();
    let model_name = cfg
        .model_name
        .unwrap_or_else(|| meta.model_id().to_string());
    let (tokenizer, tokenizer_config) = load_tokenizer_for_model(&cfg.model)?;

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let mut server_cfg = ServerConfig::new(
        bind_addr.clone(),
        model_name.clone(),
        SchedulerConfig {
            max_batch_size: cfg.max_batch_size,
            max_context_tokens: cfg.max_context_tokens.min(meta.model.max_seq_len as usize),
            kv_budget: KvBudget {
                device_bytes: meta.device.vram_bytes,
                host_ram_bytes: meta.device.uma_carveout_bytes,
                nvme_bytes: 0,
            },
        },
    );
    server_cfg.allow_reload = cfg.allow_reload;

    let state = AppState::new(
        server_cfg,
        backend,
        tokenizer,
        tokenizer_config,
        metrics,
        server_metrics,
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;

    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query local addr: {e}"))?;
        eprintln!(
            "rk serve listening on http://{local_addr} (backend={}, model={model_name}, allow_reload={})",
            meta.backend_name(),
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
