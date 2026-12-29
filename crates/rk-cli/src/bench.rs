//! `subframe bench-decode` subcommand: direct in-process decode microbenchmark over `CoreHandle`.

use crate::manifest::Manifest;
use crate::topology::{
    TopologyCliArgs, WorkerProcessGroup, WorkerSpawnSpec, generate_ephemeral_rendezvous_token,
    initial_probe_device, resolve_topology, try_parse_topology_flag,
};
use crate::{
    help, load_core_library, next_arg, open_loaded_core_with_launch, parse_u32, parse_usize,
};
use rk_abi::{
    CoreHandle, SF_BACKEND_CPU_MOCK, SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_STEP_DECODE,
    SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_PREFILL, SfPhaseSample,
    StepInputView, StepOutputView, StepTelemetryView, TopologyConfig,
};
use rk_scheduler::{
    CoordinatorCluster, CoordinatorRendezvous, DEFAULT_RENDEZVOUS_TIMEOUT, SpecMode,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;

struct BenchArgs {
    manifest: Option<String>,
    core: Option<String>,
    model: Option<String>,
    batch_size: usize,
    prompt_tokens: usize,
    steps: usize,
    warmup: usize,
    profile: bool,
    device: Option<u32>,
    deterministic: Option<bool>,
    json_out: bool,
    topology: TopologyCliArgs,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            manifest: None,
            core: None,
            model: None,
            batch_size: 1,
            prompt_tokens: 64,
            steps: 64,
            warmup: 8,
            profile: false,
            device: None,
            deterministic: None,
            json_out: false,
            topology: TopologyCliArgs::default(),
        }
    }
}

fn parse_args(args: &[String]) -> Result<Option<BenchArgs>, String> {
    let mut cfg = BenchArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--model" => cfg.model = Some(next_arg(args, &mut i, "--model")?.to_string()),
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
            "--steps" => cfg.steps = parse_usize(next_arg(args, &mut i, "--steps")?, "--steps")?,
            "--warmup" => {
                cfg.warmup = parse_usize(next_arg(args, &mut i, "--warmup")?, "--warmup")?;
            }
            "--profile" => cfg.profile = true,
            "--device" => {
                cfg.device = Some(parse_u32(next_arg(args, &mut i, "--device")?, "--device")?);
            }
            "--deterministic" => cfg.deterministic = Some(true),
            "--json" => cfg.json_out = true,
            "--help" | "-h" => return Ok(None),
            other => {
                if !try_parse_topology_flag(args, &mut i, &mut cfg.topology)? {
                    return Err(format!("unknown `subframe bench-decode` option `{other}`"));
                }
            }
        }
        i += 1;
    }
    if cfg.batch_size == 0 || cfg.prompt_tokens == 0 || cfg.steps == 0 {
        return Err("batch-size, prompt-tokens, and steps must all be >= 1".to_string());
    }
    Ok(Some(cfg))
}

fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn exec_slot_alloc(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
) -> Result<u32, String> {
    match coord {
        Some(c) => c.slot_alloc(core).map_err(|e| e.to_string()),
        None => core.slot_alloc().map_err(|e| e.to_string()),
    }
}

fn exec_slot_free(core: &mut CoreHandle, coord: Option<&mut CoordinatorCluster>, slot_id: u32) {
    match coord {
        Some(c) => {
            let _ = c.slot_free(core, slot_id);
        }
        None => {
            let _ = core.slot_free(slot_id);
        }
    }
}

fn exec_step(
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

pub(crate) fn cmd_bench_decode(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::bench_decode_help());
    };
    let manifest_opt = Manifest::discover(cfg.manifest.as_deref())?;
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);
    let core_spec = cfg
        .core
        .or_else(|| manifest.and_then(|m| m.core_library.clone()))
        .unwrap_or_else(|| "mock".to_string());
    let model_dir = cfg
        .model
        .or_else(|| manifest.and_then(|m| m.model.clone()))
        .unwrap_or_else(|| "mock/weights".to_string());
    let default_device = cfg
        .device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);

    let probe_lib = load_core_library(&core_spec)?;
    let probe_dev = initial_probe_device(cfg.topology.devices.as_deref(), default_device);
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
    let min_seq = ((cfg.prompt_tokens + cfg.warmup + cfg.steps + 16) as u32).max(256);
    let mut launch = Manifest::resolve_launch_config(
        manifest,
        model_dir.clone(),
        resolved_topo.device_for_rank,
        max_slots,
        min_seq,
    )?;
    if cfg.deterministic == Some(true) {
        launch.create.flags |= SF_CORE_CREATE_FLAG_DETERMINISTIC;
    }

    let mut worker_group: Option<WorkerProcessGroup> = None;
    let (active_topo, _lib, mut core, mut coord) = if let Some(topo) = resolved_topo.topology {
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
                    drafter: None,
                    spec_mode: SpecMode::Off,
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
            .accept_all(false, max_slots, min_seq)
            .map_err(|e| e.to_string())?;
        let (lib, core) = match open_loaded_core_with_launch(&core_spec, &launch) {
            Ok(pair) => pair,
            Err(err) => {
                accepted.abort_startup();
                return Err(err);
            }
        };
        let local_desc = core.describe().map_err(|e| e.to_string())?;
        let coord = accepted
            .wait_all_ready_matching(local_desc.max_batch_slots, local_desc.max_seq_len, false)
            .map_err(|e| e.to_string())?;
        (rdv_topo, lib, core, Some(coord))
    } else {
        let (lib, core) = open_loaded_core_with_launch(&core_spec, &launch)?;
        (TopologyConfig::default(), lib, core, None)
    };
    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;

    let mut slots = Vec::with_capacity(cfg.batch_size);
    for _ in 0..cfg.batch_size {
        slots.push(exec_slot_alloc(&mut core, coord.as_mut())?);
    }

    let prompt: Vec<u32> = (0..cfg.prompt_tokens)
        .map(|i| ((i * 31 + 7) % (meta.model.vocab_size as usize).max(1)) as u32)
        .collect();
    let mut next_tokens = vec![0u32; cfg.batch_size];

    let det_flag = if meta.supports_deterministic() {
        SF_STEP_FLAG_DETERMINISTIC
    } else {
        0
    };

    // Prefill each slot once.
    for (idx, &slot_id) in slots.iter().enumerate() {
        let slot_arr = [slot_id];
        let pos_arr = [0u32];
        let rows_arr = [prompt.len() as u32];
        let mut out = [0u32; 1];
        let step_in = StepInputView {
            mode: SF_STEP_PREFILL,
            flags: det_flag,
            top_k: 0,
            slot_ids: &slot_arr,
            pos_offsets: &pos_arr,
            row_counts: &rows_arr,
            token_ids: &prompt,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: Some(&mut out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        exec_step(&mut core, coord.as_mut(), &step_in, &mut step_out, None)
            .map_err(|e| format!("prefill failed: {e}"))?;
        next_tokens[idx] = out[0];
    }

    let mut pos_offsets = vec![prompt.len() as u32; cfg.batch_size];
    let row_counts = vec![1u32; cfg.batch_size];
    let mut out_tokens = vec![0u32; cfg.batch_size];
    let flags = if cfg.profile {
        det_flag | SF_STEP_FLAG_CAPTURE_PHASE
    } else {
        det_flag
    };

    // Warmup decode steps.
    for _ in 0..cfg.warmup {
        let step_in = StepInputView {
            mode: SF_STEP_DECODE,
            flags,
            top_k: 0,
            slot_ids: &slots,
            pos_offsets: &pos_offsets,
            row_counts: &row_counts,
            token_ids: &next_tokens,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: Some(&mut out_tokens),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        exec_step(&mut core, coord.as_mut(), &step_in, &mut step_out, None)
            .map_err(|e| format!("warmup decode failed: {e}"))?;
        next_tokens.copy_from_slice(&out_tokens);
        for p in &mut pos_offsets {
            *p += 1;
        }
    }

    let mut host_ns = Vec::with_capacity(cfg.steps);
    let mut wall_step_ns = Vec::with_capacity(cfg.steps);
    let mut gpu_ns_sum = 0u64;
    let mut graphs_replayed_total = 0u64;
    let mut total_launches_sum = 0u64;
    let mut phase_buf = [SfPhaseSample::default(); 64];
    let mut phase_totals_ns: BTreeMap<String, u64> = BTreeMap::new();

    let t0 = Instant::now();
    for _ in 0..cfg.steps {
        let step_in = StepInputView {
            mode: SF_STEP_DECODE,
            flags,
            top_k: 0,
            slot_ids: &slots,
            pos_offsets: &pos_offsets,
            row_counts: &row_counts,
            token_ids: &next_tokens,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: Some(&mut out_tokens),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        let mut tel = StepTelemetryView::new(cfg.profile.then_some(&mut phase_buf[..]));
        let step_t0 = Instant::now();
        exec_step(
            &mut core,
            coord.as_mut(),
            &step_in,
            &mut step_out,
            Some(&mut tel),
        )
        .map_err(|e| format!("decode step failed: {e}"))?;
        let wall_ns = step_t0.elapsed().as_nanos() as u64;
        wall_step_ns.push(wall_ns);
        let effective_host_ns = if tel.core_host_ns > 0 {
            tel.core_host_ns
        } else {
            wall_ns.saturating_sub(tel.gpu_step_ns)
        };
        host_ns.push(effective_host_ns);
        gpu_ns_sum += tel.gpu_step_ns;
        graphs_replayed_total += u64::from(tel.graphs_replayed);
        total_launches_sum += u64::from(tel.total_launches);
        if cfg.profile {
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
                *phase_totals_ns.entry(key).or_insert(0) += sample.duration_ns;
            }
        }
        next_tokens.copy_from_slice(&out_tokens);
        for p in &mut pos_offsets {
            *p += 1;
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);

    for slot_id in slots {
        exec_slot_free(&mut core, coord.as_mut(), slot_id);
    }
    if let Some(mut c) = coord {
        c.shutdown();
    }
    drop(core);
    if let Some(mut workers) = worker_group {
        workers.shutdown();
    }

    let total_tokens = cfg.batch_size * cfg.steps;
    let tok_s = (total_tokens as f64) / elapsed_s;
    let ms_per_tok = (elapsed_s * 1000.0) / (total_tokens as f64);
    host_ns.sort_unstable();
    wall_step_ns.sort_unstable();
    let p50_us = (percentile_sorted(&host_ns, 0.50) as f64) / 1000.0;
    let p99_us = (percentile_sorted(&host_ns, 0.99) as f64) / 1000.0;
    let wall_p50_us = (percentile_sorted(&wall_step_ns, 0.50) as f64) / 1000.0;
    let wall_p99_us = (percentile_sorted(&wall_step_ns, 0.99) as f64) / 1000.0;
    let steps_f = cfg.steps as f64;
    let graphs_replayed_per_step = (graphs_replayed_total as f64) / steps_f;
    let launches_per_step = (total_launches_sum as f64) / steps_f;
    let phase_mean_us: BTreeMap<String, f64> = phase_totals_ns
        .iter()
        .map(|(k, &v)| (k.clone(), (v as f64) / (steps_f * 1000.0)))
        .collect();

    if cfg.json_out {
        let doc = json!({
            "mode": "plain_decode",
            "backend": meta.backend_name(),
            "model_id": meta.model_id(),
            "topology": {
                "tp_size": active_topo.tp_size,
                "pp_size": active_topo.pp_size,
                "ep_size": active_topo.ep_size,
                "world_size": active_topo.world_size,
                "comm_transport": active_topo.comm_transport_name(),
            },
            "batch_size": cfg.batch_size,
            "prompt_tokens": cfg.prompt_tokens,
            "steps": cfg.steps,
            "warmup": cfg.warmup,
            "total_tokens": total_tokens,
            "elapsed_sec": elapsed_s,
            "tokens_per_sec": tok_s,
            "ms_per_token": ms_per_tok,
            "host_overhead_p50_us": p50_us,
            "host_overhead_p99_us": p99_us,
            "wall_step_p50_us": wall_p50_us,
            "wall_step_p99_us": wall_p99_us,
            "gpu_step_mean_us": (gpu_ns_sum as f64) / (steps_f * 1000.0),
            "graphs_replayed_total": graphs_replayed_total,
            "graphs_replayed_per_step": graphs_replayed_per_step,
            "launches_per_step": launches_per_step,
            "profile": cfg.profile,
            "phase_mean_us": phase_mean_us,
        });
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }

    let mut out = format!(
        "bench-decode mode=plain_decode backend={} model={} batch={} prompt={} steps={} total_toks={} tok/s={:.1} ms/tok={:.4} host_p50_us={:.2} host_p99_us={:.2} graphs/step={:.2} launches/step={:.2}",
        meta.backend_name(),
        meta.model_id(),
        cfg.batch_size,
        cfg.prompt_tokens,
        cfg.steps,
        total_tokens,
        tok_s,
        ms_per_tok,
        p50_us,
        p99_us,
        graphs_replayed_per_step,
        launches_per_step,
    );
    if cfg.profile && !phase_mean_us.is_empty() {
        let parts: Vec<String> = phase_mean_us
            .iter()
            .map(|(k, v)| format!("{k}={v:.2}"))
            .collect();
        out.push_str(&format!("\nphase_mean_us: {}", parts.join(" ")));
    }
    Ok(out)
}
