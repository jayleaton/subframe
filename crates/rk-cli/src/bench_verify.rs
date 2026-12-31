//! Speculative verify-replay microbenchmark mode for `subframe bench-decode`.

use crate::bench::{
    BenchArgs, BenchCtx, accumulate_phases, exec_slot_alloc, exec_slot_free, exec_step,
    percentile_sorted, topology_json,
};
use crate::bench_modes::prefill_slots_once;
use rk_abi::{
    DrafterHandle, SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_STEP_FLAG_CAPTURE_PHASE,
    SF_STEP_VERIFY_REPLAY, SfPhaseSample, StepInputView, StepOutputView, StepTelemetryView,
};
use rk_scheduler::CoordinatorCluster;
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
fn exec_draft_propose(
    drafter: &mut DrafterHandle,
    coord: Option<&mut CoordinatorCluster>,
    slot_ids: &[u32],
    pos_offsets: &[u32],
    anchors: &[u32],
    target_widths: &[u32],
    out_tokens: &mut [u32],
    out_widths: &mut [u32],
) -> Result<(), String> {
    match coord {
        Some(c) => c
            .draft_propose(
                drafter,
                slot_ids,
                pos_offsets,
                anchors,
                target_widths,
                0,
                out_tokens,
                out_widths,
                None,
            )
            .map_err(|e| e.to_string()),
        None => drafter
            .propose(
                slot_ids,
                pos_offsets,
                anchors,
                target_widths,
                0,
                out_tokens,
                out_widths,
                None,
            )
            .map_err(|e| e.to_string()),
    }
}

fn exec_commit_and_absorb(
    core: &mut rk_abi::CoreHandle,
    drafter: Option<&mut DrafterHandle>,
    coord: Option<&mut CoordinatorCluster>,
    slot_ids: &[u32],
    accepted: &[u32],
) -> Result<(), String> {
    match coord {
        Some(c) => c
            .slot_commit_and_absorb(core, drafter, slot_ids, accepted)
            .map_err(|e| e.to_string()),
        None => {
            core.slot_commit_batch(slot_ids, accepted)
                .map_err(|e| e.to_string())?;
            if let Some(d) = drafter {
                d.absorb(slot_ids, accepted).map_err(|e| e.to_string())?;
            }
            Ok(())
        }
    }
}

fn exec_draft_absorb(
    drafter: &mut DrafterHandle,
    coord: Option<&mut CoordinatorCluster>,
    slot_ids: &[u32],
    counts: &[u32],
) -> Result<(), String> {
    match coord {
        Some(c) => c
            .draft_absorb(drafter, slot_ids, counts)
            .map_err(|e| e.to_string()),
        None => drafter.absorb(slot_ids, counts).map_err(|e| e.to_string()),
    }
}

pub(crate) fn run_verify_mode(ctx: &mut BenchCtx<'_>, cfg: &BenchArgs) -> Result<String, String> {
    if !ctx.meta.features.recurrent_replay || ctx.meta.model.max_draft_width == 0 {
        return Err(
            "--mode verify requires SF_CORE_CAP_RECURRENT_REPLAY and max_draft_width >= 1".into(),
        );
    }
    let max_w = match ctx.drafter.as_deref() {
        Some(d) => ctx.meta.model.max_draft_width.min(d.desc().max_draft_width),
        None => ctx.meta.model.max_draft_width,
    };
    if max_w == 0 {
        return Err("effective verify draft width is 0".into());
    }
    let width = cfg.verify_width.unwrap_or(4).clamp(1, max_w) as usize;
    let vocab = (ctx.meta.model.vocab_size as usize).max(1);
    let mut slots = Vec::with_capacity(cfg.batch_size);
    for _ in 0..cfg.batch_size {
        slots.push(exec_slot_alloc(ctx.core, ctx.coord.as_deref_mut())?);
    }
    let prompt: Vec<u32> = (0..cfg.prompt_tokens)
        .map(|i| ((i * 31 + 7) % vocab) as u32)
        .collect();
    let mut phase_buf = [SfPhaseSample::default(); 64];
    let mut anchors = prefill_slots_once(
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

    if let Some(d) = ctx.drafter.as_deref_mut()
        && (d.desc().drafter_flags & SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB) != 0
    {
        let counts = vec![prompt.len() as u32; slots.len()];
        exec_draft_absorb(d, ctx.coord.as_deref_mut(), &slots, &counts)?;
    }

    let mut pos_offsets = vec![prompt.len() as u32; cfg.batch_size];
    let target_widths = vec![width as u32; cfg.batch_size];
    let mut draft_tokens = vec![0u32; cfg.batch_size * width];
    let mut draft_widths = vec![0u32; cfg.batch_size];
    let mut step_tokens = Vec::with_capacity(cfg.batch_size * (width + 1));
    let mut row_counts = vec![0u32; cfg.batch_size];
    let mut out_tokens = vec![0u32; cfg.batch_size * (width + 1)];
    let mut accepted_counts = vec![0u32; cfg.batch_size];
    let flags = ctx.det_flag
        | if cfg.profile {
            SF_STEP_FLAG_CAPTURE_PHASE
        } else {
            0
        };

    let mut wall_ns = Vec::with_capacity(cfg.steps);
    let mut draft_ns_sum = 0u64;
    let mut gpu_ns_sum = 0u64;
    let mut graphs_total = 0u64;
    let mut launches_total = 0u64;
    let mut total_verify_toks = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted_drafts = 0usize;
    let mut total_committed = 0usize;
    let mut phase_totals_ns: BTreeMap<String, u64> = BTreeMap::new();
    let total_iters = cfg.warmup + cfg.steps;
    let mut measured_start = Instant::now();

    for step in 0..total_iters {
        let measured = step >= cfg.warmup;
        if step == cfg.warmup {
            measured_start = Instant::now();
        }
        let step_t0 = Instant::now();
        if let Some(d) = ctx.drafter.as_deref_mut() {
            let dt0 = Instant::now();
            exec_draft_propose(
                d,
                ctx.coord.as_deref_mut(),
                &slots,
                &pos_offsets,
                &anchors,
                &target_widths,
                &mut draft_tokens,
                &mut draft_widths,
            )?;
            if measured {
                draft_ns_sum += dt0.elapsed().as_nanos() as u64;
            }
        } else {
            for i in 0..cfg.batch_size {
                draft_widths[i] = width as u32;
                for j in 0..width {
                    draft_tokens[i * width + j] = ((anchors[i] as usize + j + 1) % vocab) as u32;
                }
            }
        }

        step_tokens.clear();
        let mut cursor = 0usize;
        for i in 0..cfg.batch_size {
            let k = (draft_widths[i] as usize).min(width);
            row_counts[i] = (k + 1) as u32;
            step_tokens.push(anchors[i]);
            step_tokens.extend_from_slice(&draft_tokens[cursor..cursor + k]);
            cursor += draft_widths[i] as usize;
        }
        let total_step_toks = step_tokens.len();
        let step_in = StepInputView {
            mode: SF_STEP_VERIFY_REPLAY,
            flags,
            top_k: 0,
            slot_ids: &slots,
            pos_offsets: &pos_offsets,
            row_counts: &row_counts,
            token_ids: &step_tokens,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: Some(&mut out_tokens[..total_step_toks]),
            out_accepted_counts: None,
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
        .map_err(|e| format!("verify step failed: {e}"))?;

        let mut out_off = 0usize;
        let mut draft_off = 0usize;
        for i in 0..cfg.batch_size {
            let k = (row_counts[i] as usize) - 1;
            let mut matched = 0usize;
            for j in 0..k {
                if out_tokens[out_off + j] == draft_tokens[draft_off + j] {
                    matched += 1;
                } else {
                    break;
                }
            }
            let commit = matched + 1;
            accepted_counts[i] = commit as u32;
            anchors[i] = out_tokens[out_off + matched];
            pos_offsets[i] += commit as u32;
            if measured {
                total_drafted += k;
                total_accepted_drafts += matched;
                total_committed += commit;
            }
            out_off += k + 1;
            draft_off += draft_widths[i] as usize;
        }
        exec_commit_and_absorb(
            ctx.core,
            ctx.drafter.as_deref_mut(),
            ctx.coord.as_deref_mut(),
            &slots,
            &accepted_counts,
        )?;
        if measured {
            wall_ns.push(step_t0.elapsed().as_nanos() as u64);
            gpu_ns_sum += tel.gpu_step_ns;
            graphs_total += u64::from(tel.graphs_replayed);
            launches_total += u64::from(tel.total_launches);
            total_verify_toks += total_step_toks;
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
    let tok_s = (total_committed as f64) / elapsed_s;
    let verify_tok_s = (total_verify_toks as f64) / elapsed_s;
    let acc_rate = if total_drafted > 0 {
        (total_accepted_drafts as f64) / (total_drafted as f64)
    } else {
        0.0
    };
    let mean_acc_per_slot_step = (total_committed as f64) / (steps_f * cfg.batch_size as f64);
    let wall_p50_us = (percentile_sorted(&wall_ns, 0.50) as f64) / 1000.0;
    let wall_p99_us = (percentile_sorted(&wall_ns, 0.99) as f64) / 1000.0;
    let phase_mean_us: BTreeMap<String, f64> = phase_totals_ns
        .iter()
        .map(|(k, &v)| (k.clone(), (v as f64) / (steps_f * 1000.0)))
        .collect();

    if cfg.json_out {
        let doc = json!({
            "mode": "verify_replay",
            "backend": ctx.meta.backend_name(),
            "model_id": ctx.meta.model_id(),
            "topology": topology_json(ctx.active_topo),
            "batch_size": cfg.batch_size,
            "prompt_tokens": cfg.prompt_tokens,
            "verify_width": width,
            "has_drafter": ctx.drafter.is_some(),
            "steps": cfg.steps,
            "warmup": cfg.warmup,
            "total_tokens": total_committed,
            "total_verify_tokens": total_verify_toks,
            "mean_accepted_per_slot_step": mean_acc_per_slot_step,
            "acceptance_rate": acc_rate,
            "elapsed_sec": elapsed_s,
            "tokens_per_sec": tok_s,
            "verify_tokens_per_sec": verify_tok_s,
            "draft_mean_us": (draft_ns_sum as f64) / (steps_f * 1000.0),
            "wall_step_p50_us": wall_p50_us,
            "wall_step_p99_us": wall_p99_us,
            "gpu_step_mean_us": (gpu_ns_sum as f64) / (steps_f * 1000.0),
            "graphs_replayed_per_step": (graphs_total as f64) / steps_f,
            "launches_per_step": (launches_total as f64) / steps_f,
            "profile": cfg.profile,
            "phase_mean_us": phase_mean_us,
        });
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }
    let mut out = format!(
        "bench-decode mode=verify_replay backend={} model={} batch={} width={} drafter={} steps={} tok/s={:.1} verify_tok/s={:.1} acc_per_step={:.2} acc_rate={:.2} wall_p50_us={:.2}",
        ctx.meta.backend_name(),
        ctx.meta.model_id(),
        cfg.batch_size,
        width,
        ctx.drafter.is_some(),
        cfg.steps,
        tok_s,
        verify_tok_s,
        mean_acc_per_slot_step,
        acc_rate,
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
