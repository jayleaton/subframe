//! `lmf bench-decode` subcommand: direct in-process decode microbenchmark over `CoreHandle`.

use crate::manifest::Manifest;
use crate::{help, next_arg, open_loaded_core_with_launch, parse_u32, parse_usize};
use rk_abi::{
    LMF_STEP_DECODE, LMF_STEP_FLAG_CAPTURE_PHASE, LMF_STEP_FLAG_DETERMINISTIC, LMF_STEP_PREFILL,
    LmfPhaseSample, StepInputView, StepOutputView, StepTelemetryView,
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
    json_out: bool,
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
            json_out: false,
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
            "--json" => cfg.json_out = true,
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown `lmf bench-decode` option `{other}`")),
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
    let device = cfg
        .device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);

    let min_seq = (cfg.prompt_tokens + cfg.warmup + cfg.steps + 16) as u32;
    let launch = Manifest::resolve_launch_config(
        manifest,
        model_dir,
        device,
        (cfg.batch_size + 2) as u32,
        min_seq.max(256),
    )?;
    let (_lib, mut core) = open_loaded_core_with_launch(&core_spec, &launch)?;
    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;

    let mut slots = Vec::with_capacity(cfg.batch_size);
    for _ in 0..cfg.batch_size {
        slots.push(core.slot_alloc().map_err(|e| e.to_string())?);
    }

    let prompt: Vec<u32> = (0..cfg.prompt_tokens)
        .map(|i| ((i * 31 + 7) % (meta.model.vocab_size as usize).max(1)) as u32)
        .collect();
    let mut next_tokens = vec![0u32; cfg.batch_size];

    // Prefill each slot once.
    for (idx, &slot_id) in slots.iter().enumerate() {
        let slot_arr = [slot_id];
        let pos_arr = [0u32];
        let rows_arr = [prompt.len() as u32];
        let mut out = [0u32; 1];
        let step_in = StepInputView {
            mode: LMF_STEP_PREFILL,
            flags: LMF_STEP_FLAG_DETERMINISTIC,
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
        core.step(&step_in, &mut step_out, None)
            .map_err(|e| format!("prefill failed: {e}"))?;
        next_tokens[idx] = out[0];
    }

    let mut pos_offsets = vec![prompt.len() as u32; cfg.batch_size];
    let row_counts = vec![1u32; cfg.batch_size];
    let mut out_tokens = vec![0u32; cfg.batch_size];
    let flags = if cfg.profile {
        LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_CAPTURE_PHASE
    } else {
        LMF_STEP_FLAG_DETERMINISTIC
    };

    // Warmup decode steps.
    for _ in 0..cfg.warmup {
        let step_in = StepInputView {
            mode: LMF_STEP_DECODE,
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
        core.step(&step_in, &mut step_out, None)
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
    let mut phase_buf = [LmfPhaseSample::default(); 64];
    let mut phase_totals_ns: BTreeMap<String, u64> = BTreeMap::new();

    let t0 = Instant::now();
    for _ in 0..cfg.steps {
        let step_in = StepInputView {
            mode: LMF_STEP_DECODE,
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
        core.step(&step_in, &mut step_out, Some(&mut tel))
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
        let _ = core.slot_free(slot_id);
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
