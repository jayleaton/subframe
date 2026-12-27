//! `subframe serve` subcommand: boot the OpenAI-compatible HTTP/SSE server.

use crate::manifest::Manifest;
use crate::profile::HardwareProfile;
use crate::topology::{
    TopologyCliArgs, WorkerProcessGroup, WorkerSpawnSpec, generate_ephemeral_rendezvous_token,
    initial_probe_device, resolve_topology, try_parse_topology_flag,
};
use crate::{help, load_core_library, next_arg, parse_u16, parse_u32, parse_usize};
use rk_abi::{CoreCreateConfig, CoreLaunchConfig, SF_BACKEND_CPU_MOCK, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{
    CoordinatorRendezvous, DEFAULT_RENDEZVOUS_TIMEOUT, DrafterLoadConfig, EngineConfig,
    SchedulerConfig, SpecMode,
};
use rk_server::{AppState, InferenceBackend, SchedulerBackend, ServerConfig, serve};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{
    MockTokenizer, ThinkTags, Tokenizer, TokenizerConfig, load_from_dir,
    load_from_path_with_model_dir,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8080;
const DEFAULT_MAX_BATCH_SIZE: usize = 16;
const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ServeArgs {
    manifest: Option<String>,
    core: Option<String>,
    model: Option<String>,
    tokenizer: Option<String>,
    think_tags: Option<Option<ThinkTags>>,
    aux_dir: Option<String>,
    spill_dir: Option<String>,
    core_options_json: Option<String>,
    model_name: Option<String>,
    profile: Option<String>,
    drafter: Option<String>,
    spec_mode: Option<SpecMode>,
    host: Option<String>,
    port: Option<u16>,
    allow_reload: Option<bool>,
    allow_teacher_force: Option<bool>,
    reload_allowed_dirs: Vec<String>,
    max_batch_size: Option<usize>,
    max_context_tokens: Option<usize>,
    max_pending_requests: Option<usize>,
    prefill_chunk_cold: Option<usize>,
    device: Option<u32>,
    topology: TopologyCliArgs,
}

fn parse_args(args: &[String]) -> Result<Option<ServeArgs>, String> {
    let mut cfg = ServeArgs::default();
    let mut i = 0;
    while i < args.len() {
        let f = args[i].as_str();
        match f {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, f)?.to_string()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, f)?.to_string()),
            "--model" => cfg.model = Some(next_arg(args, &mut i, f)?.to_string()),
            "--tokenizer" => cfg.tokenizer = Some(next_arg(args, &mut i, f)?.to_string()),
            "--think-tags" => {
                cfg.think_tags = Some(parse_think_tags_flag(next_arg(args, &mut i, f)?)?);
            }
            "--aux-dir" => cfg.aux_dir = Some(next_arg(args, &mut i, f)?.to_string()),
            "--spill-dir" => cfg.spill_dir = Some(next_arg(args, &mut i, f)?.to_string()),
            "--core-options-json" => {
                cfg.core_options_json = Some(next_arg(args, &mut i, f)?.to_string());
            }
            "--model-name" => cfg.model_name = Some(next_arg(args, &mut i, f)?.to_string()),
            "--profile" => cfg.profile = Some(next_arg(args, &mut i, f)?.to_string()),
            "--drafter" => cfg.drafter = Some(next_arg(args, &mut i, f)?.to_string()),
            "--spec-mode" => cfg.spec_mode = Some(SpecMode::parse(next_arg(args, &mut i, f)?)?),
            "--host" => cfg.host = Some(next_arg(args, &mut i, f)?.to_string()),
            "--port" => cfg.port = Some(parse_u16(next_arg(args, &mut i, f)?, f)?),
            "--allow-reload" => cfg.allow_reload = Some(true),
            "--allow-teacher-force" => cfg.allow_teacher_force = Some(true),
            "--reload-allowed-dir" => cfg
                .reload_allowed_dirs
                .push(next_arg(args, &mut i, f)?.to_string()),
            "--max-batch-size" => {
                cfg.max_batch_size = Some(parse_usize(next_arg(args, &mut i, f)?, f)?)
            }
            "--max-context-tokens" => {
                cfg.max_context_tokens = Some(parse_usize(next_arg(args, &mut i, f)?, f)?)
            }
            "--max-pending-requests" => {
                cfg.max_pending_requests = Some(parse_usize(next_arg(args, &mut i, f)?, f)?)
            }
            "--prefill-chunk-cold" => {
                cfg.prefill_chunk_cold = Some(parse_usize(next_arg(args, &mut i, f)?, f)?)
            }
            "--device" => cfg.device = Some(parse_u32(next_arg(args, &mut i, f)?, f)?),
            "--help" | "-h" => return Ok(None),
            other => {
                if !try_parse_topology_flag(args, &mut i, &mut cfg.topology)? {
                    return Err(format!(
                        "unknown `subframe serve` option `{other}`\n  fix: run `subframe serve --help`"
                    ));
                }
            }
        }
        i += 1;
    }
    Ok(Some(cfg))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedServeConfig {
    core: String,
    model: String,
    tokenizer: Option<String>,
    think_tags: Option<Option<ThinkTags>>,
    aux_dir: Option<String>,
    spill_dir: Option<String>,
    core_options_json: Option<String>,
    topology: Option<rk_abi::TopologyConfig>,
    model_name: Option<String>,
    host: String,
    port: u16,
    device: u32,
    allow_reload: bool,
    allow_teacher_force: Option<bool>,
    reload_allowed_dirs: Vec<PathBuf>,
    max_batch_size: usize,
    max_context_tokens: usize,
    max_pending_requests: Option<usize>,
    spec_mode: SpecMode,
    drafter_spec: Option<String>,
    prefill_chunk_cold: usize,
    prefill_chunk_mixed: usize,
}

fn opt_str(cli: &Option<String>, from_manifest: Option<&String>) -> Option<String> {
    cli.clone().or_else(|| from_manifest.cloned())
}

fn resolve_serve_config(
    args: &ServeArgs,
    manifest: Option<&Manifest>,
    profile: Option<&HardwareProfile>,
) -> Result<ResolvedServeConfig, String> {
    let topology = manifest.and_then(|m| m.topology.clone());
    if let Some(topo) = &topology {
        topo.validate().map_err(|e| e.to_string())?;
    }
    let max_batch_size = args
        .max_batch_size
        .or_else(|| manifest.and_then(|m| m.max_batch_size))
        .or_else(|| profile.and_then(|p| p.max_batch_size))
        .unwrap_or(DEFAULT_MAX_BATCH_SIZE);
    if max_batch_size == 0 {
        return Err("--max-batch-size must be >= 1".to_string());
    }
    let max_context_tokens = args
        .max_context_tokens
        .or_else(|| manifest.and_then(|m| m.max_context_tokens))
        .or_else(|| profile.and_then(|p| p.max_context_tokens))
        .unwrap_or(DEFAULT_MAX_CONTEXT_TOKENS);
    if max_context_tokens == 0 {
        return Err("--max-context-tokens must be >= 1".to_string());
    }
    if args.max_pending_requests == Some(0) {
        return Err("--max-pending-requests must be >= 1".to_string());
    }
    if args.prefill_chunk_cold == Some(0) {
        return Err("--prefill-chunk-cold must be >= 1".to_string());
    }
    let spec_mode = args
        .spec_mode
        .or_else(|| manifest.and_then(|m| m.spec_mode))
        .or_else(|| profile.and_then(|p| p.spec_mode))
        .unwrap_or(SpecMode::Auto);
    let drafter_raw = opt_str(&args.drafter, manifest.and_then(|m| m.drafter.as_ref()))
        .or_else(|| profile.and_then(|p| p.drafter.clone()));
    let drafter_spec = match drafter_raw.as_deref() {
        None => None,
        Some(s) if s.trim().is_empty() || s.eq_ignore_ascii_case("none") => None,
        Some(other) => Some(other.to_string()),
    };
    let mut aux_dir = opt_str(&args.aux_dir, manifest.and_then(|m| m.aux_dir.as_ref()));
    if spec_mode == SpecMode::Mtp && aux_dir.is_none() {
        aux_dir = drafter_spec
            .clone()
            .filter(|s| !s.trim().eq_ignore_ascii_case("mock"));
    }

    Ok(ResolvedServeConfig {
        core: opt_str(&args.core, manifest.and_then(|m| m.core_library.as_ref()))
            .unwrap_or_else(|| "mock".to_string()),
        model: opt_str(&args.model, manifest.and_then(|m| m.model.as_ref()))
            .unwrap_or_else(|| "mock/weights".to_string()),
        tokenizer: opt_str(&args.tokenizer, manifest.and_then(|m| m.tokenizer.as_ref())),
        think_tags: args.think_tags.clone(),
        aux_dir,
        spill_dir: opt_str(&args.spill_dir, manifest.and_then(|m| m.spill_dir.as_ref())),
        core_options_json: opt_str(
            &args.core_options_json,
            manifest.and_then(|m| m.core_options_json.as_ref()),
        ),
        topology,
        model_name: opt_str(
            &args.model_name,
            manifest.and_then(|m| m.model_name.as_ref()),
        ),
        host: opt_str(&args.host, manifest.and_then(|m| m.host.as_ref()))
            .unwrap_or_else(|| DEFAULT_HOST.to_string()),
        port: args
            .port
            .or_else(|| manifest.and_then(|m| m.port))
            .unwrap_or(DEFAULT_PORT),
        device: args
            .device
            .or_else(|| manifest.and_then(|m| m.device))
            .unwrap_or(0),
        allow_reload: args
            .allow_reload
            .or_else(|| manifest.and_then(|m| m.allow_reload))
            .unwrap_or(false),
        allow_teacher_force: args.allow_teacher_force,
        reload_allowed_dirs: args
            .reload_allowed_dirs
            .iter()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .collect(),
        max_batch_size,
        max_context_tokens,
        max_pending_requests: args.max_pending_requests,
        spec_mode,
        drafter_spec,
        prefill_chunk_cold: args
            .prefill_chunk_cold
            .or_else(|| profile.map(HardwareProfile::prefill_chunk_cold))
            .unwrap_or(rk_scheduler::DEFAULT_PREFILL_CHUNK_COLD),
        prefill_chunk_mixed: profile.map_or(
            rk_scheduler::DEFAULT_PREFILL_CHUNK_MIXED,
            HardwareProfile::prefill_chunk_mixed,
        ),
    })
}

fn parse_think_tags_flag(raw: &str) -> Result<Option<ThinkTags>, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    let Some((open, close)) = trimmed.split_once(',') else {
        return Err(format!(
            "invalid --think-tags value `{raw}` (expected `<open>,<close>` or `none`)"
        ));
    };
    if open.is_empty() || close.is_empty() {
        return Err(format!(
            "invalid --think-tags value `{raw}` (both open and close tags must be non-empty)"
        ));
    }
    Ok(Some(ThinkTags::new(open, close)))
}

#[cfg(unix)]
fn install_shutdown_signal()
-> Result<impl std::future::Future<Output = ()> + Send + 'static, String> {
    use std::future::Future;
    use std::pin::pin;
    use std::task::Poll;
    use tokio::signal::unix::{SignalKind, signal};

    let mut sigterm = signal(SignalKind::terminate())
        .map_err(|e| format!("failed to install SIGTERM handler: {e}"))?;
    Ok(async move {
        let mut ctrl_c = pin!(tokio::signal::ctrl_c());
        let mut term = pin!(sigterm.recv());
        std::future::poll_fn(|cx| {
            if ctrl_c.as_mut().poll(cx).is_ready() || term.as_mut().poll(cx).is_ready() {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
    })
}

#[cfg(not(unix))]
fn install_shutdown_signal()
-> Result<impl std::future::Future<Output = ()> + Send + 'static, String> {
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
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
    Some(DrafterLoadConfig {
        drafter_dir: if spec == "mock" {
            "mock/drafter".to_string()
        } else {
            spec.to_string()
        },
        max_draft_width: 0,
        flags: 0,
    })
}

fn load_serve_tokenizer(
    model_dir: &str,
    tokenizer_path: Option<&str>,
) -> Result<(Arc<dyn Tokenizer>, TokenizerConfig), String> {
    let dir = Path::new(model_dir);
    let is_mock = {
        let t = model_dir.trim();
        t.is_empty() || t.eq_ignore_ascii_case("mock") || t.eq_ignore_ascii_case("mock/weights")
    };
    let (tok, cfg): (Arc<dyn Tokenizer>, TokenizerConfig) = if let Some(tok_path) = tokenizer_path {
        let (tok, cfg) = load_from_path_with_model_dir(tok_path, dir.is_dir().then_some(dir))
            .map_err(|e| format!("failed to load tokenizer from `{tok_path}`: {e}"))?;
        (Arc::from(tok), cfg)
    } else if dir.join("tokenizer.json").is_file()
        || dir
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .is_file()
    {
        let (tok, cfg) =
            load_from_dir(dir).map_err(|e| format!("failed to load tokenizer: {e}"))?;
        (Arc::from(tok), cfg)
    } else if is_mock {
        (Arc::new(MockTokenizer), TokenizerConfig::default())
    } else {
        return Err(format!(
            "no tokenizer.json (or tokenizer-compat/tokenizer.json) found in `{model_dir}`\n  \
             fix: place HuggingFace `tokenizer.json` in `{model_dir}` or pass `--tokenizer <path>`"
        ));
    };
    if cfg.has_chat_template() {
        cfg.validate_chat_template()
            .map_err(|e| format!("invalid chat template at startup: {e}"))?;
    }
    Ok((tok, cfg))
}

pub(crate) fn cmd_serve(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::serve_help());
    };
    let manifest_opt = Manifest::discover(cfg.manifest.as_deref())?;
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);

    let profile_path = cfg
        .profile
        .clone()
        .or_else(|| manifest.and_then(|m| m.profile.clone()));
    let profile = match &profile_path {
        Some(path) => Some(HardwareProfile::load(Path::new(path))?),
        None => None,
    };
    let resolved = resolve_serve_config(&cfg, manifest, profile.as_ref())?;

    if resolved.core != "mock" && !Path::new(&resolved.core).exists() {
        let hint = manifest.map_or("make / cargo build / zig build", Manifest::build_hint);
        return Err(format!(
            "core library `{}` not found\n  \
             fix: build your core (`{hint}`) or pass `--core <path|mock>`",
            resolved.core
        ));
    }

    let lib = load_core_library(&resolved.core).map_err(|e| {
        format!(
            "failed to load core `{}`: {e}\n  fix: run `subframe check-abi --core {}`",
            resolved.core, resolved.core
        )
    })?;
    let probe_dev = initial_probe_device(cfg.topology.devices.as_deref(), resolved.device);
    let (isa_caps, dev_caps) = lib
        .probe_caps(probe_dev)
        .map_err(|e| format!("probe_caps(device={probe_dev}) failed: {e}"))?;
    let resolved_topo = resolve_topology(
        &cfg.topology,
        manifest,
        cfg.device,
        resolved.device,
        isa_caps.backend_kind == SF_BACKEND_CPU_MOCK,
        false,
    )?;
    let rank0_device = resolved_topo.device_for_rank;
    let rank0_dev_caps = if rank0_device == probe_dev {
        dev_caps
    } else {
        lib.probe_caps(rank0_device)
            .map_err(|e| format!("probe_caps(device={rank0_device}) failed: {e}"))?
            .1
    };
    let kv_budget = match &profile {
        Some(prof) => prof.kv_budget(&rank0_dev_caps),
        None => KvBudget {
            device_bytes: rank0_dev_caps.vram_bytes,
            host_ram_bytes: rank0_dev_caps.uma_carveout_bytes,
            nvme_bytes: 0,
        },
    };
    let drafter_cfg = build_drafter_config(resolved.spec_mode, resolved.drafter_spec.as_deref());
    let bind_addr = format!("{}:{}", resolved.host, resolved.port);
    let active_topology = resolved_topo.topology.clone().unwrap_or_default();
    let launch = CoreLaunchConfig {
        create: CoreCreateConfig {
            device_index: rank0_device,
            max_batch_slots: resolved.max_batch_size.min(u32::MAX as usize) as u32,
            max_seq_len: resolved.max_context_tokens.min(u32::MAX as usize) as u32,
            topology: if active_topology.is_distributed() {
                Some(active_topology.clone())
            } else {
                resolved.topology.clone()
            },
            core_options_json: resolved.core_options_json.clone(),
            ..Default::default()
        },
        weights: WeightLoadConfig {
            model_dir: resolved.model.clone(),
            aux_dir: resolved.aux_dir.clone(),
            spill_dir: resolved.spill_dir.clone(),
            flags: 0,
        },
    };
    launch
        .validate()
        .map_err(|e| format!("invalid core launch config: {e}"))?;

    let (tokenizer, mut tokenizer_config) =
        load_serve_tokenizer(&resolved.model, resolved.tokenizer.as_deref())?;
    let metrics = Arc::new(MetricsRegistry::new());
    let mut engine_cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: resolved.max_batch_size,
        max_context_tokens: resolved.max_context_tokens,
        kv_budget,
    });
    if let Some(cap) = resolved.max_pending_requests {
        engine_cfg.max_pending_requests = cap;
    }
    engine_cfg.spec_mode = resolved.spec_mode;
    engine_cfg.enable_speculation = resolved.spec_mode != SpecMode::Off;
    engine_cfg.prefill_chunk_cold = resolved.prefill_chunk_cold;
    engine_cfg.prefill_chunk_mixed = resolved.prefill_chunk_mixed;
    engine_cfg.eos_token_ids = tokenizer.eos_token_ids();

    let mut worker_group: Option<WorkerProcessGroup> = None;
    let backend = Arc::new(if let Some(topo) = resolved_topo.topology.clone() {
        let rdv_token = if resolved_topo.external_workers {
            resolved_topo.rendezvous_token.clone()
        } else {
            Some(
                resolved_topo
                    .rendezvous_token
                    .clone()
                    .unwrap_or_else(generate_ephemeral_rendezvous_token),
            )
        };
        let rdv = CoordinatorRendezvous::bind(
            topo,
            resolved_topo.rendezvous_addr.as_deref(),
            DEFAULT_RENDEZVOUS_TIMEOUT,
        )
        .map_err(|e| e.to_string())?
        .with_token(rdv_token.clone());
        if !resolved_topo.external_workers {
            worker_group = Some(WorkerProcessGroup::spawn_local_with_token(
                &WorkerSpawnSpec {
                    manifest_path: manifest_opt.as_ref().map(|(p, _)| p.as_path()),
                    core: &resolved.core,
                    model: &resolved.model,
                    aux_dir: resolved.aux_dir.as_deref(),
                    spill_dir: resolved.spill_dir.as_deref(),
                    core_options_json: resolved.core_options_json.as_deref(),
                    drafter: resolved.drafter_spec.as_deref(),
                    spec_mode: resolved.spec_mode,
                    max_batch_size: resolved.max_batch_size,
                    max_context_tokens: resolved.max_context_tokens,
                    topology: rdv.topology(),
                    worker_devices: &resolved_topo.worker_devices,
                    rendezvous_local_addr: rdv.local_addr(),
                },
                rdv_token.as_deref(),
            )?);
        }
        SchedulerBackend::start_distributed(
            lib,
            launch.create,
            launch.weights,
            drafter_cfg.clone(),
            engine_cfg,
            Arc::clone(&metrics),
            rdv,
        )
        .map_err(|e| format!("failed to start distributed scheduler backend: {e}"))?
    } else {
        SchedulerBackend::start(
            lib,
            launch.create,
            launch.weights,
            drafter_cfg.clone(),
            engine_cfg,
            Arc::clone(&metrics),
        )
        .map_err(|e| format!("failed to start scheduler backend: {e}"))?
    });

    let meta = backend.metadata();
    let model_name = resolved
        .model_name
        .clone()
        .unwrap_or_else(|| meta.model_id().to_string());
    let effective_ctx = if meta.model.max_seq_len > 0 {
        resolved
            .max_context_tokens
            .min(meta.model.max_seq_len as usize)
    } else {
        resolved.max_context_tokens
    };
    let mut server_cfg = ServerConfig::new(
        bind_addr.clone(),
        model_name.clone(),
        SchedulerConfig {
            max_batch_size: resolved.max_batch_size,
            max_context_tokens: effective_ctx,
            kv_budget,
        },
    );
    server_cfg.topology = active_topology.clone();
    server_cfg.allow_reload = resolved.allow_reload;
    server_cfg.allow_teacher_force = resolved.allow_teacher_force;
    server_cfg.reload_allowed_dirs = resolved.reload_allowed_dirs;
    server_cfg.initial_core_path = (resolved.core != "mock").then(|| PathBuf::from(&resolved.core));
    match resolved.think_tags {
        Some(Some(tags)) => server_cfg.think_tags = Some(tags),
        Some(None) => {
            tokenizer_config.think_tags = None;
            server_cfg.think_tags = None;
        }
        None => {}
    }

    let state = AppState::new(server_cfg, backend, tokenizer, tokenizer_config, metrics);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;
    let drafter_label = drafter_cfg
        .as_ref()
        .map_or("none", |d| d.drafter_dir.as_str());
    let serve_res = rt.block_on(async move {
        let shutdown = install_shutdown_signal()?;
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| {
                format!(
                    "failed to bind {bind_addr}: {e}\n  \
                     fix: pass a free port with `--port <port>`"
                )
            })?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query local addr: {e}"))?;
        eprintln!(
            "subframe serve listening on http://{local_addr} (backend={}, model={model_name}, \
             tp={}, pp={}, ep={}, world={}, spec_mode={}, drafter={drafter_label}, allow_reload={})",
            meta.backend_name(),
            active_topology.tp_size,
            active_topology.pp_size,
            active_topology.ep_size,
            active_topology.world_size,
            resolved.spec_mode.as_str(),
            resolved.allow_reload
        );
        serve(listener, state, shutdown)
            .await
            .map_err(|e| e.to_string())
    });
    if let Some(mut workers) = worker_group {
        workers.shutdown();
    }
    serve_res?;
    Ok(String::new())
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;
