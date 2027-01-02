//! Speculative verify-replay microbenchmark mode for `subframe bench-decode`.

use crate::bench::{
    BenchArgs, BenchCtx, accumulate_phases, exec_slot_alloc, exec_slot_free, exec_step,
    finalize_bench_receipt, percentile_sorted, topology_json,
};
use crate::bench_modes::prefill_slots_once;
use rk_abi::{
    DrafterHandle, SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_STEP_FLAG_CAPTURE_PHASE,
    SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, SfPhaseSample,
    StepInputView, StepOutputView, StepTelemetryView,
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

fn prefill_slots_with_per_chunk_absorb(
    ctx: &mut BenchCtx<'_>,
    slots: &[u32],
    prompt: &[u32],
    chunk_size: usize,
) -> Result<Vec<u32>, String> {
    let mut first_tokens = vec![0u32; slots.len()];
    let chunk = chunk_size.max(1);
    for (idx, &slot_id) in slots.iter().enumerate() {
        let mut pos = 0usize;
        while pos < prompt.len() {
            let take = (prompt.len() - pos).min(chunk);
            let is_final = pos + take == prompt.len();
            let flags = ctx.det_flag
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
            exec_step(
                ctx.core,
                ctx.coord.as_deref_mut(),
                &step_in,
                &mut step_out,
                None,
            )
            .map_err(|e| format!("verify prefill failed at pos {pos}: {e}"))?;
            if let Some(d) = ctx.drafter.as_deref_mut() {
                exec_draft_absorb(d, ctx.coord.as_deref_mut(), &[slot_id], &[take as u32])?;
            }
            if is_final {
                first_tokens[idx] = out[0];
            }
            pos += take;
        }
    }
    Ok(first_tokens)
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
    let requires_prefill_absorb = ctx
        .drafter
        .as_deref()
        .is_some_and(|d| (d.desc().drafter_flags & SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB) != 0);
    let mut anchors = if requires_prefill_absorb {
        prefill_slots_with_per_chunk_absorb(ctx, &slots, &prompt, cfg.prefill_chunk)?
    } else {
        prefill_slots_once(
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
        )?
    };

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

    let doc = finalize_bench_receipt(
        json!({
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
        }),
        ctx,
        cfg,
        "verify",
        "SF_STEP_VERIFY_REPLAY",
        cfg.batch_size,
        width + 1,
        Some(width + 1),
        false,
    )?;
    if cfg.json_out {
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }
    let mut out = format!(
        "bench-decode benchmark_kind=in_process_microbenchmark mode=verify_replay backend={} model={} batch={} width={} drafter={} steps={} tok/s={:.1} verify_tok/s={:.1} acc_per_step={:.2} acc_rate={:.2} wall_p50_us={:.2}",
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

#[cfg(test)]
mod tests {
    use super::*;
    use rk_abi::{
        CoreCreateConfig, CoreHandle, CoreLibrary, SfCore, SfCoreVtableV1, SfDrafter, SfStatus,
        SfStepInput, SfStepOutput, SfStepTelemetry, TopologyConfig, WeightLoadConfig,
    };
    use std::sync::Mutex;

    static TRACE_EVENTS: Mutex<Vec<(&'static str, u32, u32, u32)>> = Mutex::new(Vec::new());

    unsafe extern "C" fn traced_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        telemetry: *mut SfStepTelemetry,
    ) -> SfStatus {
        if !input.is_null() {
            // SAFETY: Test harness passes valid `SfStepInput`.
            let inp = unsafe { &*input };
            if inp.mode == SF_STEP_PREFILL && inp.num_slots > 0 {
                let slots =
                    unsafe { std::slice::from_raw_parts(inp.slot_ids, inp.num_slots as usize) };
                let offsets =
                    unsafe { std::slice::from_raw_parts(inp.pos_offsets, inp.num_slots as usize) };
                let counts =
                    unsafe { std::slice::from_raw_parts(inp.row_counts, inp.num_slots as usize) };
                TRACE_EVENTS
                    .lock()
                    .unwrap()
                    .push(("prefill", slots[0], offsets[0], counts[0]));
            }
        }
        let f = rk_mock_core::vtable().step.unwrap();
        unsafe { f(core, input, output, telemetry) }
    }

    unsafe extern "C" fn traced_draft_absorb(
        core: *mut SfCore,
        drafter: *mut SfDrafter,
        slot_ids: *const u32,
        accepted_counts: *const u32,
        num_slots: u32,
    ) -> SfStatus {
        if num_slots > 0 && !slot_ids.is_null() && !accepted_counts.is_null() {
            let slots = unsafe { std::slice::from_raw_parts(slot_ids, num_slots as usize) };
            let counts = unsafe { std::slice::from_raw_parts(accepted_counts, num_slots as usize) };
            for i in 0..num_slots as usize {
                TRACE_EVENTS
                    .lock()
                    .unwrap()
                    .push(("absorb", slots[i], 0, counts[i]));
            }
        }
        let f = rk_mock_core::vtable().draft_absorb.unwrap();
        unsafe { f(core, drafter, slot_ids, accepted_counts, num_slots) }
    }

    static TRACED_VTABLE: SfCoreVtableV1 = SfCoreVtableV1 {
        step: Some(traced_step),
        draft_absorb: Some(traced_draft_absorb),
        ..*rk_mock_core::vtable()
    };

    #[test]
    fn verify_mode_absorbs_drafter_immediately_after_every_prefill_chunk() {
        TRACE_EVENTS.lock().unwrap().clear();
        // SAFETY: `TRACED_VTABLE` delegates to the static mock core vtable.
        let lib = unsafe { CoreLibrary::from_static(&TRACED_VTABLE) }.unwrap();
        let mut core = CoreHandle::create(
            lib,
            &CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 256,
                ..Default::default()
            },
        )
        .unwrap();
        core.load_weights(&WeightLoadConfig {
            model_dir: "mock/weights".into(),
            ..Default::default()
        })
        .unwrap();
        let mut drafter = core.load_drafter("mock/drafter", 4, 0).unwrap();
        let meta = core.snapshot_metadata().unwrap();
        let topo = TopologyConfig::default();

        let cfg = BenchArgs {
            mode: crate::bench::BenchMode::Verify,
            batch_size: 2,
            prompt_tokens: 25,
            prefill_chunk: 10,
            verify_width: Some(4),
            steps: 2,
            warmup: 0,
            json_out: true,
            ..Default::default()
        };
        let prov = crate::provenance::ArtifactProvenance::from_loaded_core(
            "mock",
            "mock/weights",
            None,
            None,
            None,
            0,
            false,
            &topo,
            &meta,
        )
        .unwrap();
        let mut ctx = BenchCtx {
            core: &mut core,
            drafter: Some(&mut drafter),
            coord: None,
            meta: &meta,
            active_topo: &topo,
            det_flag: 0,
            provenance: &prov,
        };
        let out = run_verify_mode(&mut ctx, &cfg).expect("verify mode succeeds");
        assert!(out.contains("\"verify_replay\""), "{out}");

        let events = TRACE_EVENTS.lock().unwrap().clone();
        assert!(
            events.len() >= 12,
            "expected 6 prefill + 6 absorb events, got {events:?}"
        );
        let expected_prefix = vec![
            ("prefill", 0, 0, 10),
            ("absorb", 0, 0, 10),
            ("prefill", 0, 10, 10),
            ("absorb", 0, 0, 10),
            ("prefill", 0, 20, 5),
            ("absorb", 0, 0, 5),
            ("prefill", 1, 0, 10),
            ("absorb", 1, 0, 10),
            ("prefill", 1, 10, 10),
            ("absorb", 1, 0, 10),
            ("prefill", 1, 20, 5),
            ("absorb", 1, 0, 5),
        ];
        assert_eq!(&events[..12], expected_prefix.as_slice());
    }
}
