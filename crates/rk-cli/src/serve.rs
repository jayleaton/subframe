//! `subframe serve` subcommand: boot OpenAI-compatible HTTP/SSE server via `subframe::Server::builder`.

use crate::manifest::Manifest;
use crate::profile::HardwareProfile;
use crate::topology::{
    TopologyCliArgs, WorkerProcessGroup, WorkerSpawnSpec, initial_probe_device, resolve_topology,
    try_parse_topology_flag,
};
use crate::{help, load_core_library, next_arg, parse_u16, parse_u32, parse_usize};
use rk_abi::SF_BACKEND_CPU_MOCK;
use rk_kv::KvBudget;
use rk_scheduler::{
    CoordinatorRendezvous, DEFAULT_RENDEZVOUS_TIMEOUT, DrafterLoadConfig, SpecMode,
};
use rk_tokenizer::ThinkTags;
use std::path::Path;
use subframe::Server;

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
    max_batch_size: Option<usize>,
    max_context_tokens: Option<usize>,
    device: Option<u32>,
    topology: TopologyCliArgs,
}

fn parse_args(args: &[String]) -> Result<Option<ServeArgs>, String> {
    let mut cfg = ServeArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--model" => cfg.model = Some(next_arg(args, &mut i, "--model")?.to_string()),
            "--tokenizer" => {
                cfg.tokenizer = Some(next_arg(args, &mut i, "--tokenizer")?.to_string());
            }
            "--think-tags" => {
                let raw = next_arg(args, &mut i, "--think-tags")?;
                cfg.think_tags = Some(parse_think_tags_flag(raw)?);
            }
            "--aux-dir" => cfg.aux_dir = Some(next_arg(args, &mut i, "--aux-dir")?.to_string()),
            "--spill-dir" => {
                cfg.spill_dir = Some(next_arg(args, &mut i, "--spill-dir")?.to_string());
            }
            "--core-options-json" => {
                cfg.core_options_json =
                    Some(next_arg(args, &mut i, "--core-options-json")?.to_string());
            }
            "--model-name" => {
                cfg.model_name = Some(next_arg(args, &mut i, "--model-name")?.to_string());
            }
            "--profile" => cfg.profile = Some(next_arg(args, &mut i, "--profile")?.to_string()),
            "--drafter" => cfg.drafter = Some(next_arg(args, &mut i, "--drafter")?.to_string()),
            "--spec-mode" => {
                let raw = next_arg(args, &mut i, "--spec-mode")?;
                cfg.spec_mode = Some(SpecMode::parse(raw)?);
            }
            "--host" => cfg.host = Some(next_arg(args, &mut i, "--host")?.to_string()),
            "--port" => cfg.port = Some(parse_u16(next_arg(args, &mut i, "--port")?, "--port")?),
            "--allow-reload" => cfg.allow_reload = Some(true),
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
            "--device" => {
                cfg.device = Some(parse_u32(next_arg(args, &mut i, "--device")?, "--device")?);
            }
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
    max_batch_size: usize,
    max_context_tokens: usize,
    spec_mode: SpecMode,
    drafter_spec: Option<String>,
    prefill_chunk_cold: usize,
    prefill_chunk_mixed: usize,
}

fn resolve_serve_config(
    args: &ServeArgs,
    manifest: Option<&Manifest>,
    profile: Option<&HardwareProfile>,
) -> Result<ResolvedServeConfig, String> {
    let core = args
        .core
        .clone()
        .or_else(|| manifest.and_then(|m| m.core_library.clone()))
        .unwrap_or_else(|| "mock".to_string());
    let model = args
        .model
        .clone()
        .or_else(|| manifest.and_then(|m| m.model.clone()))
        .unwrap_or_else(|| "mock/weights".to_string());
    let tokenizer = args
        .tokenizer
        .clone()
        .or_else(|| manifest.and_then(|m| m.tokenizer.clone()));
    let think_tags = args.think_tags.clone();
    let aux_dir = args
        .aux_dir
        .clone()
        .or_else(|| manifest.and_then(|m| m.aux_dir.clone()));
    let spill_dir = args
        .spill_dir
        .clone()
        .or_else(|| manifest.and_then(|m| m.spill_dir.clone()));
    let core_options_json = args
        .core_options_json
        .clone()
        .or_else(|| manifest.and_then(|m| m.core_options_json.clone()));
    let topology = manifest.and_then(|m| m.topology.clone());
    if let Some(topo) = &topology {
        topo.validate().map_err(|e| e.to_string())?;
    }
    let model_name = args
        .model_name
        .clone()
        .or_else(|| manifest.and_then(|m| m.model_name.clone()));
    let host = args
        .host
        .clone()
        .or_else(|| manifest.and_then(|m| m.host.clone()))
        .unwrap_or_else(|| DEFAULT_HOST.to_string());
    let port = args
        .port
        .or_else(|| manifest.and_then(|m| m.port))
        .unwrap_or(DEFAULT_PORT);
    let device = args
        .device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);
    let allow_reload = args
        .allow_reload
        .or_else(|| manifest.and_then(|m| m.allow_reload))
        .unwrap_or(false);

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
    let spec_mode = args
        .spec_mode
        .or_else(|| manifest.and_then(|m| m.spec_mode))
        .or_else(|| profile.and_then(|p| p.spec_mode))
        .unwrap_or(SpecMode::Auto);
    let drafter_raw = args
        .drafter
        .clone()
        .or_else(|| manifest.and_then(|m| m.drafter.clone()))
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
        core,
        model,
        tokenizer,
        think_tags,
        aux_dir,
        spill_dir,
        core_options_json,
        topology,
        model_name,
        host,
        port,
        device,
        allow_reload,
        max_batch_size,
        max_context_tokens,
        spec_mode,
        drafter_spec,
        prefill_chunk_cold,
        prefill_chunk_mixed,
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

    let mut worker_group: Option<WorkerProcessGroup> = None;
    let mut builder = Server::builder(lib)
        .model_dir(resolved.model.clone())
        .bind_addr(bind_addr.clone())
        .device(rank0_device)
        .max_batch_size(resolved.max_batch_size)
        .max_context_tokens(resolved.max_context_tokens)
        .spec_mode(resolved.spec_mode)
        .kv_budget(kv_budget)
        .prefill_chunks(resolved.prefill_chunk_cold, resolved.prefill_chunk_mixed)
        .allow_reload(resolved.allow_reload);
    if let Some(name) = resolved.model_name.clone() {
        builder = builder.model_name(name);
    }
    if let Some(tok_path) = resolved.tokenizer.clone() {
        builder = builder.tokenizer_path(tok_path);
    }
    if let Some(think_override) = resolved.think_tags.clone() {
        builder = builder.think_tags(think_override);
    }
    if let Some(aux_dir) = resolved.aux_dir.clone() {
        builder = builder.aux_dir(aux_dir);
    }
    if let Some(spill_dir) = resolved.spill_dir.clone() {
        builder = builder.spill_dir(spill_dir);
    }
    if let Some(opts) = resolved.core_options_json.clone() {
        builder = builder.core_options_json(opts);
    }
    if let Some(drafter) = drafter_cfg.clone() {
        builder = builder.drafter(drafter);
    }
    if let Some(topo) = resolved_topo.topology.clone() {
        let rdv = CoordinatorRendezvous::bind(
            topo,
            resolved_topo.rendezvous_addr.as_deref(),
            DEFAULT_RENDEZVOUS_TIMEOUT,
        )
        .map_err(|e| e.to_string())?;
        if !resolved_topo.external_workers {
            worker_group = Some(WorkerProcessGroup::spawn_local(&WorkerSpawnSpec {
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
            })?);
        }
        builder = builder.rendezvous(rdv);
    }

    let server = builder.build().map_err(|e| e.to_string())?;
    let meta = server.metadata();
    let model_name = server.state().config.model_name.clone();
    let active_topo = server.state().config.topology.clone();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;

    let drafter_label = drafter_cfg
        .as_ref()
        .map_or("none", |d| d.drafter_dir.as_str());
    let serve_res = rt.block_on(async move {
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
            active_topo.tp_size,
            active_topo.pp_size,
            active_topo.ep_size,
            active_topo.world_size,
            resolved.spec_mode.as_str(),
            resolved.allow_reload
        );
        server
            .serve_on(listener, async {
                let _ = tokio::signal::ctrl_c().await;
            })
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
        .expect("parse args")
        .expect("serve args");
        assert_eq!(args.drafter.as_deref(), Some("mock"));
        assert_eq!(args.spec_mode, Some(SpecMode::Draft));
        assert_eq!(args.max_batch_size, Some(8));
        assert_eq!(args.port, Some(9090));

        let err = parse_args(&s(&["--spec-mode", "bogus"])).unwrap_err();
        assert!(err.contains("invalid spec mode"));
    }

    #[test]
    fn cli_flags_override_manifest_and_profile_defaults() {
        let manifest = Manifest::parse_with_base(
            r#"
            [core]
            library = "libdemo.so"
            spec_mode = "draft"
            [serve]
            port = 8123
            max_batch_size = 6
            "#,
            Path::new("."),
        )
        .unwrap();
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

        // Manifest wins over profile, profile fills unset values.
        let r1 = resolve_serve_config(&ServeArgs::default(), Some(&manifest), Some(&prof)).unwrap();
        assert_eq!(r1.core, "libdemo.so");
        assert_eq!(r1.port, 8123);
        assert_eq!(r1.max_batch_size, 6);
        assert_eq!(r1.max_context_tokens, 8192);
        assert_eq!(r1.spec_mode, SpecMode::Draft);
        assert_eq!(r1.drafter_spec.as_deref(), Some("mock"));

        // Explicit CLI flags win over both manifest and profile.
        let cli = parse_args(&s(&[
            "--core",
            "mock",
            "--max-batch-size",
            "12",
            "--spec-mode",
            "off",
            "--drafter",
            "none",
        ]))
        .unwrap()
        .unwrap();
        let r2 = resolve_serve_config(&cli, Some(&manifest), Some(&prof)).unwrap();
        assert_eq!(r2.core, "mock");
        assert_eq!(r2.max_batch_size, 12);
        assert_eq!(r2.max_context_tokens, 8192);
        assert_eq!(r2.spec_mode, SpecMode::Off);
        assert_eq!(r2.drafter_spec, None);
        assert!(build_drafter_config(r2.spec_mode, r2.drafter_spec.as_deref()).is_none());

        let d = build_drafter_config(SpecMode::Auto, Some("mock")).expect("drafter cfg");
        assert_eq!(d.drafter_dir, "mock/drafter");
    }

    #[test]
    fn parses_tokenizer_and_think_tags_cli_flags_and_manifest_defaults() {
        let cli = parse_args(&s(&[
            "--core",
            "mock",
            "--tokenizer",
            "/tmp/custom-tok",
            "--think-tags",
            "<thought>,</thought>",
        ]))
        .expect("parse flags")
        .expect("serve args");
        assert_eq!(cli.tokenizer.as_deref(), Some("/tmp/custom-tok"));
        assert_eq!(
            cli.think_tags,
            Some(Some(ThinkTags::new("<thought>", "</thought>")))
        );

        let disabled = parse_args(&s(&["--think-tags", "none"]))
            .expect("parse none")
            .expect("args");
        assert_eq!(disabled.think_tags, Some(None));

        let bad = parse_args(&s(&["--think-tags", "missing-comma"])).unwrap_err();
        assert!(bad.contains("invalid --think-tags"), "got {bad}");

        let manifest = Manifest::parse_with_base(
            "[core]\nlibrary = \"mock\"\ntokenizer = \"alt-tok\"\n",
            Path::new("proj"),
        )
        .unwrap();
        let resolved = resolve_serve_config(&ServeArgs::default(), Some(&manifest), None).unwrap();
        assert_eq!(resolved.tokenizer.as_deref(), Some("proj/alt-tok"));
        let overridden = resolve_serve_config(&cli, Some(&manifest), None).unwrap();
        assert_eq!(overridden.tokenizer.as_deref(), Some("/tmp/custom-tok"));
        assert_eq!(
            overridden.think_tags,
            Some(Some(ThinkTags::new("<thought>", "</thought>")))
        );
    }
}
