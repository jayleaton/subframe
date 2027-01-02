//! Prefill and in-model MTP microbenchmark modes for `subframe bench-decode`.

use crate::bench::{
    BenchArgs, BenchCtx, accumulate_phases, exec_slot_alloc, exec_slot_free, exec_step,
    finalize_bench_receipt, percentile_sorted, topology_json,
};
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_FLAG_USE_MTP, SF_STEP_PREFILL, SfPhaseSample, StepInputView, StepOutputView,
    StepTelemetryView,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_slots_once(
    ctx: &mut BenchCtx<'_>,
    slots: &[u32],
    prompt: &[u32],
    chunk_size: usize,
    det_flag: u32,
    capture_phase: bool,
    phase_buf: &mut [SfPhaseSample],
    mut phase_totals_ns: Option<&mut BTreeMap<String, u64>>,
    mut gpu_ns_sum: Option<&mut u64>,
    mut graphs_total: Option<&mut u64>,
    mut launches_total: Option<&mut u64>,
) -> Result<Vec<u32>, String> {
    let mut first_tokens = vec![0u32; slots.len()];
    let phase_flag = if capture_phase {
        SF_STEP_FLAG_CAPTURE_PHASE
    } else {
        0
    };
    let chunk = chunk_size.max(1);
    for (idx, &slot_id) in slots.iter().enumerate() {
        let mut pos = 0usize;
        while pos < prompt.len() {
            let take = (prompt.len() - pos).min(chunk);
            let is_final = pos + take == prompt.len();
            let flags = det_flag
                | phase_flag
                | if is_final {
                    0
                } else {
                    SF_STEP_FLAG_PREFILL_NO_LOGITS
                };
            let mut out = [0u32; 1];
            let step_in = StepInputView {
                mode: SF_STEP_PREFILL,
                flags,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[pos as u32],
                row_counts: &[take as u32],
                token_ids: &prompt[pos..pos + take],
                vision_span_counts: None,
                vision_spans: None,
            };
            let mut step_out = StepOutputView {
                out_tokens: is_final.then_some(&mut out[..]),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            };
            let mut tel = StepTelemetryView::new(capture_phase.then_some(&mut phase_buf[..]));
            exec_step(
                ctx.core,
                ctx.coord.as_deref_mut(),
                &step_in,
                &mut step_out,
                Some(&mut tel),
            )
            .map_err(|e| format!("prefill failed at pos {pos}: {e}"))?;
            if let Some(g) = gpu_ns_sum.as_deref_mut() {
                *g += tel.gpu_step_ns;
            }
            if let Some(gr) = graphs_total.as_deref_mut() {
                *gr += u64::from(tel.graphs_replayed);
            }
            if let Some(ln) = launches_total.as_deref_mut() {
                *ln += u64::from(tel.total_launches);
            }
            if capture_phase && let Some(map) = phase_totals_ns.as_deref_mut() {
                accumulate_phases(&tel, map);
            }
            if is_final {
                first_tokens[idx] = out[0];
            }
            pos += take;
        }
    }
    Ok(first_tokens)
}

pub(crate) fn run_prefill_mode(ctx: &mut BenchCtx<'_>, cfg: &BenchArgs) -> Result<String, String> {
    let lengths = if cfg.prefill_lengths.is_empty() {
        vec![cfg.prompt_tokens]
    } else {
        cfg.prefill_lengths.clone()
    };
    let iters = if cfg.steps_explicit { cfg.steps } else { 5 };
    let warmups = if cfg.warmup_explicit { cfg.warmup } else { 1 };
    let vocab = (ctx.meta.model.vocab_size as usize).max(1);
    let mut phase_buf = [SfPhaseSample::default(); 64];
    let mut results: Vec<Value> = Vec::with_capacity(lengths.len());
    let mut text_lines: Vec<String> = Vec::with_capacity(lengths.len());

    for &seq_len in &lengths {
        let prompt: Vec<u32> = (0..seq_len)
            .map(|i| ((i * 31 + 7) % vocab) as u32)
            .collect();
        for _ in 0..warmups {
            let mut slots = Vec::with_capacity(cfg.batch_size);
            for _ in 0..cfg.batch_size {
                slots.push(exec_slot_alloc(ctx.core, ctx.coord.as_deref_mut())?);
            }
            let r = prefill_slots_once(
                ctx,
                &slots,
                &prompt,
                cfg.prefill_chunk,
                ctx.det_flag,
                false,
                &mut phase_buf,
                None,
                None,
                None,
                None,
            );
            for s in slots {
                exec_slot_free(ctx.core, ctx.coord.as_deref_mut(), s);
            }
            r?;
        }

        let mut wall_ns = Vec::with_capacity(iters);
        let mut gpu_ns_sum = 0u64;
        let mut graphs_total = 0u64;
        let mut launches_total = 0u64;
        let mut phase_totals_ns: BTreeMap<String, u64> = BTreeMap::new();
        let t_all = Instant::now();
        for _ in 0..iters {
            let mut slots = Vec::with_capacity(cfg.batch_size);
            for _ in 0..cfg.batch_size {
                slots.push(exec_slot_alloc(ctx.core, ctx.coord.as_deref_mut())?);
            }
            let t0 = Instant::now();
            let r = prefill_slots_once(
                ctx,
                &slots,
                &prompt,
                cfg.prefill_chunk,
                ctx.det_flag,
                cfg.profile,
                &mut phase_buf,
                Some(&mut phase_totals_ns),
                Some(&mut gpu_ns_sum),
                Some(&mut graphs_total),
                Some(&mut launches_total),
            );
            wall_ns.push(t0.elapsed().as_nanos() as u64);
            for s in slots {
                exec_slot_free(ctx.core, ctx.coord.as_deref_mut(), s);
            }
            r?;
        }
        let elapsed_s = t_all.elapsed().as_secs_f64().max(1e-9);
        wall_ns.sort_unstable();
        let wall_sum_s = (wall_ns.iter().sum::<u64>() as f64) / 1e9;
        let total_tokens = cfg.batch_size * seq_len * iters;
        let tok_s = (total_tokens as f64) / wall_sum_s.max(1e-9);
        let iters_f = iters as f64;
        let phase_mean_us: BTreeMap<String, f64> = phase_totals_ns
            .iter()
            .map(|(k, &v)| (k.clone(), (v as f64) / (iters_f * 1000.0)))
            .collect();
        let p50_us = (percentile_sorted(&wall_ns, 0.50) as f64) / 1000.0;
        let p99_us = (percentile_sorted(&wall_ns, 0.99) as f64) / 1000.0;

        results.push(json!({
            "prompt_tokens": seq_len,
            "batch_size": cfg.batch_size,
            "prefill_chunk": cfg.prefill_chunk,
            "iterations": iters,
            "total_tokens": total_tokens,
            "elapsed_sec": elapsed_s,
            "prefill_tokens_per_sec": tok_s,
            "wall_iter_p50_us": p50_us,
            "wall_iter_p99_us": p99_us,
            "gpu_iter_mean_us": (gpu_ns_sum as f64) / (iters_f * 1000.0),
            "graphs_replayed_per_iter": (graphs_total as f64) / iters_f,
            "launches_per_iter": (launches_total as f64) / iters_f,
            "phase_mean_us": phase_mean_us,
        }));
        let mut line = format!(
            "bench-decode benchmark_kind=in_process_microbenchmark mode=prefill backend={} model={} batch={} prompt={} chunk={} iters={} tok/s={:.1} p50_ms={:.3} p99_ms={:.3}",
            ctx.meta.backend_name(),
            ctx.meta.model_id(),
            cfg.batch_size,
            seq_len,
            cfg.prefill_chunk,
            iters,
            tok_s,
            p50_us / 1000.0,
            p99_us / 1000.0,
        );
        if cfg.profile && !phase_mean_us.is_empty() {
            let parts: Vec<String> = phase_mean_us
                .iter()
                .map(|(k, v)| format!("{k}={v:.2}"))
                .collect();
            line.push_str(&format!("\nphase_mean_us: {}", parts.join(" ")));
        }
        text_lines.push(line);
    }

    let max_chunk_rows = lengths
        .iter()
        .map(|&l| l.min(cfg.prefill_chunk))
        .max()
        .unwrap_or(1);
    let doc = finalize_bench_receipt(
        json!({
            "mode": "prefill",
            "backend": ctx.meta.backend_name(),
            "model_id": ctx.meta.model_id(),
            "topology": topology_json(ctx.active_topo),
            "batch_size": cfg.batch_size,
            "prefill_chunk": cfg.prefill_chunk,
            "iterations": iters,
            "warmup": warmups,
            "profile": cfg.profile,
            "results": results,
        }),
        ctx,
        cfg,
        "prefill",
        "SF_STEP_PREFILL",
        1,
        max_chunk_rows,
        None,
        false,
    )?;
    if cfg.json_out {
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }
    Ok(text_lines.join("\n"))
}

pub(crate) fn run_mtp_mode(ctx: &mut BenchCtx<'_>, cfg: &BenchArgs) -> Result<String, String> {
    if !ctx.meta.features.in_model_mtp {
        return Err("--mode mtp requires SF_CORE_CAP_IN_MODEL_MTP".into());
    }
    let vocab = (ctx.meta.model.vocab_size as usize).max(1);
    let mut slots = Vec::with_capacity(cfg.batch_size);
    for _ in 0..cfg.batch_size {
        slots.push(exec_slot_alloc(ctx.core, ctx.coord.as_deref_mut())?);
    }
    let prompt: Vec<u32> = (0..cfg.prompt_tokens)
        .map(|i| ((i * 31 + 7) % vocab) as u32)
        .collect();
    let mut phase_buf = [SfPhaseSample::default(); 64];
    let mut next_tokens = prefill_slots_once(
        ctx,
        &slots,
        &prompt,
        cfg.prefill_chunk,
        ctx.det_flag,
        false,
        &mut phase_buf,
        None,
        None,
        None,
        None,
    )?;

    let mut pos_offsets = vec![prompt.len() as u32; cfg.batch_size];
    let row_counts = vec![1u32; cfg.batch_size];
    let max_per_slot = (ctx.meta.model.max_draft_width as usize)
        .saturating_add(1)
        .max(2);
    let mut out_tokens = vec![0u32; cfg.batch_size * max_per_slot];
    let mut out_accepted = vec![0u32; cfg.batch_size];
    let flags = ctx.det_flag
        | SF_STEP_FLAG_USE_MTP
        | if cfg.profile {
            SF_STEP_FLAG_CAPTURE_PHASE
        } else {
            0
        };

    let mut wall_ns = Vec::with_capacity(cfg.steps);
    let mut gpu_ns_sum = 0u64;
    let mut graphs_total = 0u64;
    let mut launches_total = 0u64;
    let mut total_tokens = 0usize;
    let mut phase_totals_ns: BTreeMap<String, u64> = BTreeMap::new();
    let total_iters = cfg.warmup + cfg.steps;
    let mut measured_start = Instant::now();

    for step in 0..total_iters {
        let measured = step >= cfg.warmup;
        if step == cfg.warmup {
            measured_start = Instant::now();
        }
        let step_t0 = Instant::now();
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
            out_accepted_counts: Some(&mut out_accepted),
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        let mut tel =
            StepTelemetryView::new((measured && cfg.profile).then_some(&mut phase_buf[..]));
        exec_step(
            ctx.core,
            ctx.coord.as_deref_mut(),
            &step_in,
            &mut step_out,
            Some(&mut tel),
        )
        .map_err(|e| format!("MTP decode step failed: {e}"))?;

        let mut cursor = 0usize;
        for i in 0..cfg.batch_size {
            let emitted = (out_accepted[i] as usize).max(1);
            next_tokens[i] = out_tokens[cursor + emitted - 1];
            pos_offsets[i] += emitted as u32;
            cursor += emitted;
            if measured {
                total_tokens += emitted;
            }
        }
        if measured {
            wall_ns.push(step_t0.elapsed().as_nanos() as u64);
            gpu_ns_sum += tel.gpu_step_ns;
            graphs_total += u64::from(tel.graphs_replayed);
            launches_total += u64::from(tel.total_launches);
            if cfg.profile {
                accumulate_phases(&tel, &mut phase_totals_ns);
            }
        }
    }
    let elapsed_s = measured_start.elapsed().as_secs_f64().max(1e-9);
    for s in slots {
        exec_slot_free(ctx.core, ctx.coord.as_deref_mut(), s);
    }

    wall_ns.sort_unstable();
    let steps_f = cfg.steps as f64;
    let tok_s = (total_tokens as f64) / elapsed_s;
    let mean_per_slot_step = (total_tokens as f64) / (steps_f * cfg.batch_size as f64);
    let wall_p50_us = (percentile_sorted(&wall_ns, 0.50) as f64) / 1000.0;
    let wall_p99_us = (percentile_sorted(&wall_ns, 0.99) as f64) / 1000.0;
    let phase_mean_us: BTreeMap<String, f64> = phase_totals_ns
        .iter()
        .map(|(k, &v)| (k.clone(), (v as f64) / (steps_f * 1000.0)))
        .collect();

    let doc = finalize_bench_receipt(
        json!({
            "mode": "in_model_mtp",
            "backend": ctx.meta.backend_name(),
            "model_id": ctx.meta.model_id(),
            "topology": topology_json(ctx.active_topo),
            "batch_size": cfg.batch_size,
            "prompt_tokens": cfg.prompt_tokens,
            "steps": cfg.steps,
            "warmup": cfg.warmup,
            "total_tokens": total_tokens,
            "mean_tokens_per_slot_step": mean_per_slot_step,
            "elapsed_sec": elapsed_s,
            "tokens_per_sec": tok_s,
            "wall_step_p50_us": wall_p50_us,
            "wall_step_p99_us": wall_p99_us,
            "gpu_step_mean_us": (gpu_ns_sum as f64) / (steps_f * 1000.0),
            "graphs_replayed_per_step": (graphs_total as f64) / steps_f,
            "launches_per_step": (launches_total as f64) / steps_f,
            "profile": cfg.profile,
            "phase_mean_us": phase_mean_us,
        }),
        ctx,
        cfg,
        "mtp",
        "SF_STEP_DECODE_MTP",
        cfg.batch_size,
        1,
        None,
        true,
    )?;
    if cfg.json_out {
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }
    let mut out = format!(
        "bench-decode benchmark_kind=in_process_microbenchmark mode=in_model_mtp backend={} model={} batch={} steps={} total_toks={} tok/s={:.1} tok/slot_step={:.2} wall_p50_us={:.2}",
        ctx.meta.backend_name(),
        ctx.meta.model_id(),
        cfg.batch_size,
        cfg.steps,
        total_tokens,
        tok_s,
        mean_per_slot_step,
        wall_p50_us,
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
