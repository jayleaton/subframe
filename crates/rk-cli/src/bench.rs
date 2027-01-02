//! `subframe bench-decode` subcommand: direct in-process decode, prefill, verify-replay,
//! and in-model MTP microbenchmarks over `CoreHandle` (+ optional `DrafterHandle` & multi-rank).

use crate::bench_decode::run_decode_mode;
use crate::bench_modes::{run_mtp_mode, run_prefill_mode};
use crate::bench_verify::run_verify_mode;
use crate::manifest::Manifest;
use crate::provenance::{ArtifactProvenance, attach_microbenchmark_envelope};
use crate::receipt_validate::verify_speed_quality_join;
use crate::topology::{
    TopologyCliArgs, WorkerProcessGroup, WorkerSpawnSpec, generate_ephemeral_rendezvous_token,
    initial_probe_device, resolve_topology, try_parse_topology_flag,
};
use crate::{
    help, load_core_library, next_arg, open_loaded_core_with_launch, parse_u32, parse_usize,
};
use rk_abi::{
    CoreHandle, CoreMetadata, DrafterHandle, SF_BACKEND_CPU_MOCK,
    SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_STEP_FLAG_DETERMINISTIC, StepInputView, StepOutputView,
    StepTelemetryView, TopologyConfig,
};
use rk_scheduler::{
    CoordinatorCluster, CoordinatorRendezvous, DEFAULT_RENDEZVOUS_TIMEOUT, SpecMode,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BenchMode {
    Decode,
    Prefill,
    Verify,
    Mtp,
}

impl BenchMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "decode" | "plain_decode" => Ok(Self::Decode),
            "prefill" => Ok(Self::Prefill),
            "verify" | "verify_replay" => Ok(Self::Verify),
            "mtp" | "in_model_mtp" => Ok(Self::Mtp),
            other => Err(format!(
                "unsupported --mode `{other}` (expected decode, prefill, verify, or mtp)"
            )),
        }
    }
}

pub(crate) struct BenchArgs {
    pub(crate) manifest: Option<String>,
    pub(crate) core: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) mode: BenchMode,
    pub(crate) drafter: Option<String>,
    pub(crate) aux_dir: Option<String>,
    pub(crate) verify_width: Option<u32>,
    pub(crate) prefill_lengths: Vec<usize>,
    pub(crate) prefill_chunk: usize,
    pub(crate) batch_size: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) steps: usize,
    pub(crate) steps_explicit: bool,
    pub(crate) warmup: usize,
    pub(crate) warmup_explicit: bool,
    pub(crate) profile: bool,
    pub(crate) device: Option<u32>,
    pub(crate) deterministic: Option<bool>,
    pub(crate) json_out: bool,
    pub(crate) verify_kl_receipt: Option<String>,
    pub(crate) topology: TopologyCliArgs,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            manifest: None,
            core: None,
            model: None,
            mode: BenchMode::Decode,
            drafter: None,
            aux_dir: None,
            verify_width: None,
            prefill_lengths: Vec::new(),
            prefill_chunk: 8192,
            batch_size: 1,
            prompt_tokens: 64,
            steps: 64,
            steps_explicit: false,
            warmup: 8,
            warmup_explicit: false,
            profile: false,
            device: None,
            deterministic: None,
            json_out: false,
            verify_kl_receipt: None,
            topology: TopologyCliArgs::default(),
        }
    }
}

pub(crate) struct BenchCtx<'a> {
    pub(crate) core: &'a mut CoreHandle,
    pub(crate) drafter: Option<&'a mut DrafterHandle>,
    pub(crate) coord: Option<&'a mut CoordinatorCluster>,
    pub(crate) meta: &'a CoreMetadata,
    pub(crate) active_topo: &'a TopologyConfig,
    pub(crate) det_flag: u32,
    pub(crate) provenance: &'a ArtifactProvenance,
}

fn parse_csv_usize(raw: &str, flag: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_usize(trimmed, flag)?;
        if val == 0 {
            return Err(format!("{flag} values must be >= 1"));
        }
        out.push(val);
    }
    if out.is_empty() {
        return Err(format!("{flag} requires at least one positive integer"));
    }
    Ok(out)
}

fn parse_args(args: &[String]) -> Result<Option<BenchArgs>, String> {
    let mut cfg = BenchArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--model" => cfg.model = Some(next_arg(args, &mut i, "--model")?.to_string()),
            "--mode" => cfg.mode = BenchMode::parse(next_arg(args, &mut i, "--mode")?)?,
            "--drafter" => cfg.drafter = Some(next_arg(args, &mut i, "--drafter")?.to_string()),
            "--aux-dir" => cfg.aux_dir = Some(next_arg(args, &mut i, "--aux-dir")?.to_string()),
            "--verify-width" => {
                cfg.verify_width = Some(parse_u32(
                    next_arg(args, &mut i, "--verify-width")?,
                    "--verify-width",
                )?);
            }
            "--prefill-lengths" => {
                cfg.prefill_lengths = parse_csv_usize(
                    next_arg(args, &mut i, "--prefill-lengths")?,
                    "--prefill-lengths",
                )?;
            }
            "--prefill-chunk" => {
                cfg.prefill_chunk = parse_usize(
                    next_arg(args, &mut i, "--prefill-chunk")?,
                    "--prefill-chunk",
                )?;
            }
            "--batch-size" => {
                cfg.batch_size =
                    parse_usize(next_arg(args, &mut i, "--batch-size")?, "--batch-size")?;
            }
            "--prompt-tokens" => {
                cfg.prompt_tokens = parse_usize(
                    next_arg(args, &mut i, "--prompt-tokens")?,
                    "--prompt-tokens",
                )?;
            }
            "--steps" => {
                cfg.steps = parse_usize(next_arg(args, &mut i, "--steps")?, "--steps")?;
                cfg.steps_explicit = true;
            }
            "--warmup" => {
                cfg.warmup = parse_usize(next_arg(args, &mut i, "--warmup")?, "--warmup")?;
                cfg.warmup_explicit = true;
            }
            "--profile" => cfg.profile = true,
            "--device" => {
                cfg.device = Some(parse_u32(next_arg(args, &mut i, "--device")?, "--device")?);
            }
            "--deterministic" => cfg.deterministic = Some(true),
            "--json" => cfg.json_out = true,
            "--verify-kl-receipt" => {
                cfg.verify_kl_receipt =
                    Some(next_arg(args, &mut i, "--verify-kl-receipt")?.to_string());
            }
            "--help" | "-h" => return Ok(None),
            other => {
                if !try_parse_topology_flag(args, &mut i, &mut cfg.topology)? {
                    return Err(format!("unknown `subframe bench-decode` option `{other}`"));
                }
            }
        }
        i += 1;
    }
    if cfg.batch_size == 0 || cfg.prompt_tokens == 0 || cfg.steps == 0 || cfg.prefill_chunk == 0 {
        return Err(
            "batch-size, prompt-tokens, prefill-chunk, and steps must all be >= 1".to_string(),
        );
    }
    if cfg.verify_width == Some(0) {
        return Err("--verify-width must be >= 1".to_string());
    }
    Ok(Some(cfg))
}

pub(crate) fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn topology_json(active_topo: &TopologyConfig) -> Value {
    json!({
        "tp_size": active_topo.tp_size,
        "pp_size": active_topo.pp_size,
        "ep_size": active_topo.ep_size,
        "world_size": active_topo.world_size,
        "comm_transport": active_topo.comm_transport_name(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_bench_receipt(
    mut doc: Value,
    ctx: &BenchCtx<'_>,
    cfg: &BenchArgs,
    regime_kind: &str,
    canonical_step_kind: &str,
    slots: usize,
    row_count: usize,
    verify_width: Option<usize>,
    mtp_enabled: bool,
) -> Result<Value, String> {
    attach_microbenchmark_envelope(
        &mut doc,
        ctx.provenance,
        regime_kind,
        canonical_step_kind,
        slots,
        row_count,
        verify_width,
        mtp_enabled,
    );
    if let Some(kl_path) = cfg.verify_kl_receipt.as_deref() {
        let raw = std::fs::read_to_string(kl_path)
            .map_err(|e| format!("failed to read --verify-kl-receipt `{kl_path}`: {e}"))?;
        let kl_doc: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid JSON in --verify-kl-receipt `{kl_path}`: {e}"))?;
        verify_speed_quality_join(&doc, &kl_doc)?;
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("quality_join_verified".into(), json!(true));
        }
    }
    Ok(doc)
}

pub(crate) fn accumulate_phases(tel: &StepTelemetryView<'_>, totals: &mut BTreeMap<String, u64>) {
    for sample in tel.written_phases() {
        let raw_bytes: Vec<u8> = sample
            .name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        let name = String::from_utf8_lossy(&raw_bytes).into_owned();
        let key = if name.is_empty() {
            format!("phase_{}", sample.phase_id)
        } else {
            name
        };
        *totals.entry(key).or_insert(0) += sample.duration_ns;
    }
}

pub(crate) fn exec_slot_alloc(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
) -> Result<u32, String> {
    match coord {
        Some(c) => c.slot_alloc(core).map_err(|e| e.to_string()),
        None => core.slot_alloc().map_err(|e| e.to_string()),
    }
}

pub(crate) fn exec_slot_free(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
    slot_id: u32,
) {
    match coord {
        Some(c) => {
            let _ = c.slot_free(core, slot_id);
        }
        None => {
            let _ = core.slot_free(slot_id);
        }
    }
}

pub(crate) fn exec_step(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
    input: &StepInputView<'_>,
    output: &mut StepOutputView<'_>,
    tel: Option<&mut StepTelemetryView<'_>>,
) -> Result<(), String> {
    match coord {
        Some(c) => c
            .step(core, input, None, output, tel)
            .map_err(|e| e.to_string()),
        None => core.step(input, output, tel).map_err(|e| e.to_string()),
    }
}

fn normalize_drafter_spec(raw: Option<&str>) -> Option<&str> {
    let trimmed = raw?.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("off")
    {
        return None;
    }
    Some(trimmed)
}

pub(crate) fn resolve_bench_drafter_and_aux(
    mode: BenchMode,
    cli_drafter: Option<&str>,
    cli_aux_dir: Option<&str>,
    manifest: Option<&Manifest>,
) -> (Option<String>, Option<String>) {
    let manifest_drafter = manifest.and_then(|m| m.drafter.as_deref());
    let manifest_aux = manifest.and_then(|m| m.aux_dir.as_deref());
    let effective_drafter = match cli_drafter {
        Some(raw) => normalize_drafter_spec(Some(raw)),
        None => normalize_drafter_spec(manifest_drafter),
    };
    let mut aux_dir = cli_aux_dir
        .map(str::to_string)
        .or_else(|| manifest_aux.map(str::to_string));

    match mode {
        BenchMode::Verify => {
            let drafter_dir = effective_drafter.map(|s| {
                if s.eq_ignore_ascii_case("mock") {
                    "mock/drafter".to_string()
                } else {
                    s.to_string()
                }
            });
            (drafter_dir, aux_dir)
        }
        BenchMode::Mtp => {
            if aux_dir.is_none()
                && let Some(spec) = effective_drafter.filter(|s| !s.eq_ignore_ascii_case("mock"))
            {
                aux_dir = Some(spec.to_string());
            }
            (None, aux_dir)
        }
        BenchMode::Decode | BenchMode::Prefill => (None, aux_dir),
    }
}

pub(crate) fn cmd_bench_decode(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::bench_decode_help());
    };
    let manifest_opt = Manifest::discover(cfg.manifest.as_deref())?;
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);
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
    let default_device = cfg
        .device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);

    let (drafter_dir, resolved_aux_dir) = resolve_bench_drafter_and_aux(
        cfg.mode,
        cfg.drafter.as_deref(),
        cfg.aux_dir.as_deref(),
        manifest,
    );
    let has_drafter = drafter_dir.is_some();

    let probe_lib = load_core_library(&core_spec)?;
    let probe_dev = initial_probe_device(
        cfg.topology.devices.as_deref(),
        manifest.and_then(|m| m.topology_devices.as_deref()),
        default_device,
    );
    let is_mock_backend = probe_lib
        .probe_caps(probe_dev)
        .map(|(isa, _)| isa.backend_kind == SF_BACKEND_CPU_MOCK)
        .unwrap_or(core_spec == "mock");
    drop(probe_lib);

    let resolved_topo = resolve_topology(
        &cfg.topology,
        manifest,
        cfg.device,
        default_device,
        is_mock_backend,
        false,
    )?;

    let max_slots = (cfg.batch_size + 2) as u32;
    let max_prompt = cfg
        .prefill_lengths
        .iter()
        .copied()
        .max()
        .unwrap_or(cfg.prompt_tokens)
        .max(cfg.prompt_tokens);
    let max_step_growth = match cfg.mode {
        BenchMode::Verify => {
            (cfg.warmup + cfg.steps) * (cfg.verify_width.unwrap_or(16) as usize + 1)
        }
        BenchMode::Mtp => (cfg.warmup + cfg.steps) * 16,
        _ => cfg.warmup + cfg.steps,
    };
    let min_seq = ((max_prompt + max_step_growth + 32) as u32).max(256);
    let mut launch = Manifest::resolve_launch_config(
        manifest,
        model_dir.clone(),
        resolved_topo.device_for_rank,
        max_slots,
        min_seq,
    )?;
    launch.weights.aux_dir = resolved_aux_dir;
    if cfg.deterministic == Some(true) {
        launch.create.flags |= SF_CORE_CREATE_FLAG_DETERMINISTIC;
    }

    let worker_spec_mode = match cfg.mode {
        BenchMode::Verify => SpecMode::Draft,
        BenchMode::Mtp => SpecMode::Mtp,
        _ => SpecMode::Off,
    };

    let mut worker_group: Option<WorkerProcessGroup> = None;
    let (active_topo, _lib, mut core, mut drafter, mut coord) = if let Some(topo) =
        resolved_topo.topology
    {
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
        let rdv_topo = rdv.topology().clone();
        if !resolved_topo.external_workers {
            worker_group = Some(WorkerProcessGroup::spawn_local_with_token(
                &WorkerSpawnSpec {
                    manifest_path: manifest_opt.as_ref().map(|(p, _)| p.as_path()),
                    core: &core_spec,
                    model: &model_dir,
                    aux_dir: launch.weights.aux_dir.as_deref(),
                    spill_dir: launch.weights.spill_dir.as_deref(),
                    core_options_json: launch.create.core_options_json.as_deref(),
                    deterministic: (launch.create.flags & SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0,
                    drafter: drafter_dir.as_deref(),
                    spec_mode: worker_spec_mode,
                    max_batch_size: max_slots as usize,
                    max_context_tokens: min_seq as usize,
                    topology: &rdv_topo,
                    worker_devices: &resolved_topo.worker_devices,
                    rendezvous_local_addr: rdv.local_addr(),
                },
                rdv_token.as_deref(),
            )?);
        }
        launch.create.topology = Some(rdv_topo.clone());
        let accepted = rdv
            .accept_all(has_drafter, max_slots, min_seq)
            .map_err(|e| e.to_string())?;
        let (lib, mut core) = match open_loaded_core_with_launch(&core_spec, &launch) {
            Ok(pair) => pair,
            Err(err) => {
                accepted.abort_startup();
                return Err(err);
            }
        };
        let drafter = if let Some(dir) = drafter_dir.as_deref() {
            let mw = cfg.verify_width.unwrap_or(0);
            match core.load_drafter(dir, mw, 0) {
                Ok(d) => Some(d),
                Err(e) => {
                    accepted.abort_startup();
                    return Err(format!("draft_load failed: {e}"));
                }
            }
        } else {
            None
        };
        let local_desc = core.describe().map_err(|e| e.to_string())?;
        let coord = accepted
            .wait_all_ready_matching(
                local_desc.max_batch_slots,
                local_desc.max_seq_len,
                has_drafter,
            )
            .map_err(|e| e.to_string())?;
        (rdv_topo, lib, core, drafter, Some(coord))
    } else {
        let (lib, mut core) = open_loaded_core_with_launch(&core_spec, &launch)?;
        let drafter = if let Some(dir) = drafter_dir.as_deref() {
            let mw = cfg.verify_width.unwrap_or(0);
            Some(
                core.load_drafter(dir, mw, 0)
                    .map_err(|e| format!("draft_load failed: {e}"))?,
            )
        } else {
            None
        };
        (TopologyConfig::default(), lib, core, drafter, None)
    };

    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
    let det_flag = if meta.supports_deterministic() {
        SF_STEP_FLAG_DETERMINISTIC
    } else {
        0
    };
    let provenance = ArtifactProvenance::from_loaded_core(
        &core_spec,
        &model_dir,
        None,
        launch.weights.aux_dir.as_deref(),
        launch.create.core_options_json.as_deref(),
        launch.create.flags,
        det_flag != 0,
        &active_topo,
        &meta,
    )?;

    let res = {
        let mut ctx = BenchCtx {
            core: &mut core,
            drafter: drafter.as_mut(),
            coord: coord.as_mut(),
            meta: &meta,
            active_topo: &active_topo,
            det_flag,
            provenance: &provenance,
        };
        match cfg.mode {
            BenchMode::Decode => run_decode_mode(&mut ctx, &cfg),
            BenchMode::Prefill => run_prefill_mode(&mut ctx, &cfg),
            BenchMode::Verify => run_verify_mode(&mut ctx, &cfg),
            BenchMode::Mtp => run_mtp_mode(&mut ctx, &cfg),
        }
    };

    if let Some(mut c) = coord {
        c.shutdown();
    }
    drop(drafter);
    drop(core);
    if let Some(mut workers) = worker_group {
        workers.shutdown();
    }
    res
}
