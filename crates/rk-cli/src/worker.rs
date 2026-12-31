//! `subframe worker` subcommand: headless multi-rank follower process for ranks `1..world_size-1`.

use crate::manifest::Manifest;
use crate::profile::HardwareProfile;
use crate::topology::{TopologyCliArgs, resolve_topology, try_parse_topology_flag};
use crate::{help, load_core_library, next_arg, parse_u32, parse_usize};
use rk_abi::{
    CoreCreateConfig, CoreLaunchConfig, SF_BACKEND_CPU_MOCK, SF_CORE_CREATE_FLAG_DETERMINISTIC,
    WeightLoadConfig,
};
use rk_scheduler::{DrafterLoadConfig, FollowerConfig, SpecMode, run_follower};
use std::path::Path;

const DEFAULT_MAX_BATCH_SIZE: usize = 16;
const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

#[derive(Debug, Clone, Default)]
struct WorkerArgs {
    manifest: Option<String>,
    no_manifest: bool,
    core: Option<String>,
    model: Option<String>,
    aux_dir: Option<String>,
    spill_dir: Option<String>,
    core_options_json: Option<String>,
    profile: Option<String>,
    drafter: Option<String>,
    spec_mode: Option<SpecMode>,
    max_batch_size: Option<usize>,
    max_context_tokens: Option<usize>,
    device: Option<u32>,
    deterministic: Option<bool>,
    topology: TopologyCliArgs,
}

fn parse_args(args: &[String]) -> Result<Option<WorkerArgs>, String> {
    let mut cfg = WorkerArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string()),
            "--no-manifest" => cfg.no_manifest = true,
            "--core" => cfg.core = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--model" => cfg.model = Some(next_arg(args, &mut i, "--model")?.to_string()),
            "--aux-dir" => cfg.aux_dir = Some(next_arg(args, &mut i, "--aux-dir")?.to_string()),
            "--spill-dir" => {
                cfg.spill_dir = Some(next_arg(args, &mut i, "--spill-dir")?.to_string());
            }
            "--core-options-json" => {
                cfg.core_options_json =
                    Some(next_arg(args, &mut i, "--core-options-json")?.to_string());
            }
            "--profile" => cfg.profile = Some(next_arg(args, &mut i, "--profile")?.to_string()),
            "--drafter" => cfg.drafter = Some(next_arg(args, &mut i, "--drafter")?.to_string()),
            "--spec-mode" => {
                cfg.spec_mode = Some(SpecMode::parse(next_arg(args, &mut i, "--spec-mode")?)?);
            }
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
            "--deterministic" => cfg.deterministic = Some(true),
            "--help" | "-h" => return Ok(None),
            other => {
                if !try_parse_topology_flag(args, &mut i, &mut cfg.topology)? {
                    return Err(format!(
                        "unknown `subframe worker` option `{other}`\n  fix: run `subframe worker --help`"
                    ));
                }
            }
        }
        i += 1;
    }
    Ok(Some(cfg))
}

fn build_drafter_config(
    spec_mode: SpecMode,
    drafter_spec: Option<&str>,
) -> Option<DrafterLoadConfig> {
    if spec_mode == SpecMode::Off || spec_mode == SpecMode::Mtp {
        return None;
    }
    let spec = drafter_spec?;
    if spec.trim().is_empty() || spec.eq_ignore_ascii_case("none") {
        return None;
    }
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

pub(crate) fn cmd_worker(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::worker_help());
    };
    let manifest_opt = if cfg.no_manifest {
        None
    } else {
        Manifest::discover(cfg.manifest.as_deref())?
    };
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);

    let profile_path = cfg
        .profile
        .clone()
        .or_else(|| manifest.and_then(|m| m.profile.clone()));
    let profile = match &profile_path {
        Some(path) => Some(HardwareProfile::load(Path::new(path))?),
        None => None,
    };

    let core_spec = cfg
        .core
        .clone()
        .or_else(|| manifest.and_then(|m| m.core_library.clone()))
        .unwrap_or_else(|| "mock".to_string());
    let model_dir = cfg
        .model
        .clone()
        .or_else(|| manifest.and_then(|m| m.model.clone()))
        .unwrap_or_else(|| "mock/weights".to_string());
    let mut aux_dir = cfg
        .aux_dir
        .clone()
        .or_else(|| manifest.and_then(|m| m.aux_dir.clone()));
    let spill_dir = cfg
        .spill_dir
        .clone()
        .or_else(|| manifest.and_then(|m| m.spill_dir.clone()));
    let core_options_json = cfg
        .core_options_json
        .clone()
        .or_else(|| manifest.and_then(|m| m.core_options_json.clone()));
    let max_batch_size = cfg
        .max_batch_size
        .or_else(|| manifest.and_then(|m| m.max_batch_size))
        .or_else(|| profile.as_ref().and_then(|p| p.max_batch_size))
        .unwrap_or(DEFAULT_MAX_BATCH_SIZE);
    let max_context_tokens = cfg
        .max_context_tokens
        .or_else(|| manifest.and_then(|m| m.max_context_tokens))
        .or_else(|| profile.as_ref().and_then(|p| p.max_context_tokens))
        .unwrap_or(DEFAULT_MAX_CONTEXT_TOKENS);
    let spec_mode = cfg
        .spec_mode
        .or_else(|| manifest.and_then(|m| m.spec_mode))
        .or_else(|| profile.as_ref().and_then(|p| p.spec_mode))
        .unwrap_or(SpecMode::Auto);
    let drafter_raw = cfg
        .drafter
        .clone()
        .or_else(|| manifest.and_then(|m| m.drafter.clone()))
        .or_else(|| profile.as_ref().and_then(|p| p.drafter.clone()));
    if spec_mode == SpecMode::Mtp
        && aux_dir.is_none()
        && let Some(spec) = drafter_raw.as_deref().filter(|s| {
            let trimmed = s.trim();
            !trimmed.is_empty()
                && !trimmed.eq_ignore_ascii_case("none")
                && !trimmed.eq_ignore_ascii_case("mock")
        })
    {
        aux_dir = Some(spec.to_string());
    }

    if core_spec != "mock" && !Path::new(&core_spec).exists() {
        let hint = manifest.map_or("make / cargo build / zig build", Manifest::build_hint);
        return Err(format!(
            "core library `{core_spec}` not found\n  fix: build your core (`{hint}`) or pass `--core <path|mock>`"
        ));
    }
    let lib = load_core_library(&core_spec)?;
    let initial_probe_device = cfg
        .device
        .or_else(|| {
            let r = cfg.topology.rank? as usize;
            cfg.topology
                .devices
                .as_deref()
                .or_else(|| manifest.and_then(|m| m.topology_devices.as_deref()))?
                .get(r)
                .copied()
        })
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);
    let is_mock_backend = lib
        .probe_caps(initial_probe_device)
        .map(|(isa, _)| isa.backend_kind == SF_BACKEND_CPU_MOCK)
        .unwrap_or(core_spec == "mock");

    let resolved_topo = resolve_topology(
        &cfg.topology,
        manifest,
        cfg.device,
        manifest.and_then(|m| m.device).unwrap_or(0),
        is_mock_backend,
        true,
    )?;
    let topo = resolved_topo
        .topology
        .expect("worker topology must be present");
    let rdv = resolved_topo
        .rendezvous_addr
        .expect("worker rendezvous must be present");

    let deterministic = cfg
        .deterministic
        .or_else(|| manifest.and_then(|m| m.deterministic))
        .unwrap_or(false);
    let launch = CoreLaunchConfig {
        create: CoreCreateConfig {
            device_index: resolved_topo.device_for_rank,
            max_batch_slots: max_batch_size.min(u32::MAX as usize) as u32,
            max_seq_len: max_context_tokens.min(u32::MAX as usize) as u32,
            flags: if deterministic {
                SF_CORE_CREATE_FLAG_DETERMINISTIC
            } else {
                0
            },
            topology: Some(topo),
            core_options_json,
        },
        weights: WeightLoadConfig {
            model_dir,
            aux_dir,
            spill_dir,
            flags: 0,
        },
    };
    launch
        .validate()
        .map_err(|e| format!("invalid worker launch config: {e}"))?;
    let mut follower_cfg = FollowerConfig::new(lib, launch.create, launch.weights, rdv)
        .with_token(resolved_topo.rendezvous_token);
    follower_cfg.drafter_cfg = build_drafter_config(spec_mode, drafter_raw.as_deref());
    run_follower(follower_cfg).map_err(|e| e.to_string())?;
    Ok(String::new())
}
