//! CLI argument parsing and manifest/profile resolution for `subframe serve`.

use crate::manifest::Manifest;
use crate::profile::HardwareProfile;
use crate::topology::{TopologyCliArgs, try_parse_topology_flag};
use crate::{next_arg, parse_u16, parse_u32, parse_u64, parse_usize};
use rk_scheduler::{DEFAULT_BURST_COALESCE_MS, DrafterLoadConfig, SpecMode};
use rk_tokenizer::ThinkTags;
use std::path::PathBuf;

pub(super) const DEFAULT_HOST: &str = "127.0.0.1";
pub(super) const DEFAULT_PORT: u16 = 8080;
pub(super) const DEFAULT_MAX_BATCH_SIZE: usize = 16;
pub(super) const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ServeArgs {
    pub manifest: Option<String>,
    pub core: Option<String>,
    pub model: Option<String>,
    pub tokenizer: Option<String>,
    pub think_tags: Option<Option<ThinkTags>>,
    pub reasoning_open: Option<String>,
    pub reasoning_close: Option<String>,
    pub aux_dir: Option<String>,
    pub spill_dir: Option<String>,
    pub core_options_json: Option<String>,
    pub model_name: Option<String>,
    pub profile: Option<String>,
    pub drafter: Option<String>,
    pub spec_mode: Option<SpecMode>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub allow_reload: Option<bool>,
    pub allow_teacher_force: Option<bool>,
    pub reload_allowed_dirs: Vec<String>,
    pub max_batch_size: Option<usize>,
    pub max_context_tokens: Option<usize>,
    pub max_pending_requests: Option<usize>,
    pub prefill_chunk_cold: Option<usize>,
    pub prefill_chunk_mixed: Option<usize>,
    pub no_prefix_cache: bool,
    pub dp: Option<usize>,
    pub burst_coalesce_ms: Option<u64>,
    pub device: Option<u32>,
    pub deterministic: Option<bool>,
    pub topology: TopologyCliArgs,
}

pub(super) fn parse_args(args: &[String]) -> Result<Option<ServeArgs>, String> {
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
            "--reasoning-open" => {
                cfg.reasoning_open = Some(next_arg(args, &mut i, f)?.to_string());
            }
            "--reasoning-close" => {
                cfg.reasoning_close = Some(next_arg(args, &mut i, f)?.to_string());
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
            "--prefill-chunk-mixed" => {
                cfg.prefill_chunk_mixed = Some(parse_usize(next_arg(args, &mut i, f)?, f)?)
            }
            "--no-prefix-cache" => cfg.no_prefix_cache = true,
            "--dp" => cfg.dp = Some(parse_usize(next_arg(args, &mut i, f)?, f)?),
            "--burst-coalesce-ms" => {
                cfg.burst_coalesce_ms = Some(parse_u64(next_arg(args, &mut i, f)?, f)?)
            }
            "--device" => cfg.device = Some(parse_u32(next_arg(args, &mut i, f)?, f)?),
            "--deterministic" => cfg.deterministic = Some(true),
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
    validate_reasoning_args(&cfg)?;
    Ok(Some(cfg))
}

fn validate_reasoning_args(cfg: &ServeArgs) -> Result<(), String> {
    if cfg.reasoning_open.is_none() && cfg.reasoning_close.is_none() {
        return Ok(());
    }
    if cfg.think_tags.is_some() {
        return Err(
            "cannot combine --think-tags with --reasoning-open / --reasoning-close".to_string(),
        );
    }
    match (
        cfg.reasoning_open.as_deref(),
        cfg.reasoning_close.as_deref(),
    ) {
        (Some(open), Some(close)) => {
            if open.is_empty() || close.is_empty() {
                return Err(
                    "--reasoning-open and --reasoning-close must both be non-empty".to_string(),
                );
            }
            Ok(())
        }
        _ => Err(
            "--reasoning-open and --reasoning-close must both be specified together".to_string(),
        ),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedServeConfig {
    pub core: String,
    pub model: String,
    pub tokenizer: Option<String>,
    pub think_tags: Option<Option<ThinkTags>>,
    pub aux_dir: Option<String>,
    pub spill_dir: Option<String>,
    pub core_options_json: Option<String>,
    pub topology: Option<rk_abi::TopologyConfig>,
    pub model_name: Option<String>,
    pub host: String,
    pub port: u16,
    pub device: u32,
    pub deterministic: bool,
    pub allow_reload: bool,
    pub allow_teacher_force: Option<bool>,
    pub reload_allowed_dirs: Vec<PathBuf>,
    pub max_batch_size: usize,
    pub max_context_tokens: usize,
    pub max_pending_requests: Option<usize>,
    pub spec_mode: SpecMode,
    pub drafter_spec: Option<String>,
    pub prefill_chunk_cold: usize,
    pub prefill_chunk_mixed: usize,
    pub enable_prefix_cache: bool,
    pub dp: usize,
    pub burst_coalesce_ms: u64,
}

fn opt_str(cli: &Option<String>, from_manifest: Option<&String>) -> Option<String> {
    cli.clone().or_else(|| from_manifest.cloned())
}

pub(crate) fn resolve_serve_config(
    args: &ServeArgs,
    manifest: Option<&Manifest>,
    profile: Option<&HardwareProfile>,
) -> Result<ResolvedServeConfig, String> {
    validate_reasoning_args(args)?;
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
    if args.prefill_chunk_mixed == Some(0) {
        return Err("--prefill-chunk-mixed must be >= 1".to_string());
    }
    if args.dp == Some(0) {
        return Err("--dp must be >= 1".to_string());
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

    let think_tags =
        if let (Some(open), Some(close)) = (&args.reasoning_open, &args.reasoning_close) {
            Some(Some(ThinkTags::new(open.clone(), close.clone())))
        } else if let Some(explicit) = &args.think_tags {
            Some(explicit.clone())
        } else {
            manifest.and_then(Manifest::reasoning_tags).map(Some)
        };

    Ok(ResolvedServeConfig {
        core: opt_str(&args.core, manifest.and_then(|m| m.core_library.as_ref()))
            .unwrap_or_else(|| "mock".to_string()),
        model: opt_str(&args.model, manifest.and_then(|m| m.model.as_ref()))
            .unwrap_or_else(|| "mock/weights".to_string()),
        tokenizer: opt_str(&args.tokenizer, manifest.and_then(|m| m.tokenizer.as_ref())),
        think_tags,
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
        deterministic: args
            .deterministic
            .or_else(|| manifest.and_then(|m| m.deterministic))
            .unwrap_or(false),
        allow_reload: args
            .allow_reload
            .or_else(|| manifest.and_then(|m| m.allow_reload))
            .unwrap_or(false),
        allow_teacher_force: args
            .allow_teacher_force
            .or_else(|| manifest.and_then(|m| m.allow_teacher_force)),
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
            .or_else(|| manifest.and_then(|m| m.prefill_chunk_cold))
            .or_else(|| profile.map(HardwareProfile::prefill_chunk_cold))
            .unwrap_or(rk_scheduler::DEFAULT_PREFILL_CHUNK_COLD),
        prefill_chunk_mixed: args
            .prefill_chunk_mixed
            .or_else(|| manifest.and_then(|m| m.prefill_chunk_mixed))
            .or_else(|| profile.map(HardwareProfile::prefill_chunk_mixed))
            .unwrap_or(rk_scheduler::DEFAULT_PREFILL_CHUNK_MIXED),
        enable_prefix_cache: if args.no_prefix_cache {
            false
        } else {
            manifest.and_then(|m| m.enable_prefix_cache).unwrap_or(true)
        },
        dp: args.dp.unwrap_or(1),
        burst_coalesce_ms: args
            .burst_coalesce_ms
            .or_else(|| manifest.and_then(|m| m.burst_coalesce_ms))
            .unwrap_or(DEFAULT_BURST_COALESCE_MS),
    })
}

pub(super) fn parse_think_tags_flag(raw: &str) -> Result<Option<ThinkTags>, String> {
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

pub(super) fn build_drafter_config(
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
