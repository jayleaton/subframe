//! Plain decode microbenchmark mode and unit tests for `subframe bench-decode`.

use crate::bench::{
    BenchArgs, BenchCtx, accumulate_phases, exec_slot_alloc, exec_slot_free, exec_step,
    finalize_bench_receipt, percentile_sorted, topology_json,
};
use crate::bench_modes::prefill_slots_once;
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_CAPTURE_PHASE, SfPhaseSample, StepInputView, StepOutputView,
    StepTelemetryView,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;

pub(crate) fn run_decode_mode(ctx: &mut BenchCtx<'_>, cfg: &BenchArgs) -> Result<String, String> {
    let mut slots = Vec::with_capacity(cfg.batch_size);
    for _ in 0..cfg.batch_size {
        slots.push(exec_slot_alloc(ctx.core, ctx.coord.as_deref_mut())?);
    }

    let prompt: Vec<u32> = (0..cfg.prompt_tokens)
        .map(|i| ((i * 31 + 7) % (ctx.meta.model.vocab_size as usize).max(1)) as u32)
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
    let mut out_tokens = vec![0u32; cfg.batch_size];
    let flags = if cfg.profile {
        ctx.det_flag | SF_STEP_FLAG_CAPTURE_PHASE
    } else {
        ctx.det_flag
    };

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
        exec_step(
            ctx.core,
            ctx.coord.as_deref_mut(),
            &step_in,
            &mut step_out,
            None,
        )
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
            ctx.core,
            ctx.coord.as_deref_mut(),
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
            accumulate_phases(&tel, &mut phase_totals_ns);
        }
        next_tokens.copy_from_slice(&out_tokens);
        for p in &mut pos_offsets {
            *p += 1;
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    for slot_id in slots {
        exec_slot_free(ctx.core, ctx.coord.as_deref_mut(), slot_id);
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

    let regime_kind = if cfg.batch_size > 1 {
        "batched_decode"
    } else {
        "decode"
    };
    let doc = finalize_bench_receipt(
        json!({
            "mode": "plain_decode",
            "backend": ctx.meta.backend_name(),
            "model_id": ctx.meta.model_id(),
            "topology": topology_json(ctx.active_topo),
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
        }),
        ctx,
        cfg,
        regime_kind,
        "SF_STEP_DECODE",
        cfg.batch_size,
        1,
        None,
        false,
    )?;
    if cfg.json_out {
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }

    let mut out = format!(
        "bench-decode benchmark_kind=in_process_microbenchmark mode=plain_decode backend={} model={} batch={} prompt={} steps={} total_toks={} tok/s={:.1} ms/tok={:.4} host_p50_us={:.2} host_p99_us={:.2} graphs/step={:.2} launches/step={:.2}",
        ctx.meta.backend_name(),
        ctx.meta.model_id(),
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

#[cfg(test)]
mod tests {
    use crate::bench::{BenchMode, cmd_bench_decode, resolve_bench_drafter_and_aux};
    use crate::manifest::Manifest;
    use serde_json::Value;

    #[test]
    fn resolve_bench_drafter_only_enables_drafter_in_verify_and_forwards_mtp_aux() {
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Verify, Some("mock"), None, None),
            (Some("mock/drafter".to_string()), None)
        );
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Decode, Some("mock"), None, None),
            (None, None)
        );
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Prefill, Some("/tmp/draft"), None, None),
            (None, None)
        );
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Mtp, Some("/tmp/mtp-aux"), None, None),
            (None, Some("/tmp/mtp-aux".to_string()))
        );
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Mtp, Some("mock"), None, None),
            (None, None)
        );
        assert_eq!(
            resolve_bench_drafter_and_aux(
                BenchMode::Mtp,
                Some("/tmp/mtp-aux"),
                Some("/tmp/explicit-aux"),
                None
            ),
            (None, Some("/tmp/explicit-aux".to_string()))
        );
        let manifest = Manifest {
            drafter: Some("/manifest/drafter".to_string()),
            ..Default::default()
        };
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Decode, None, None, Some(&manifest)),
            (None, None)
        );
        assert_eq!(
            resolve_bench_drafter_and_aux(BenchMode::Mtp, None, None, Some(&manifest)),
            (None, Some("/manifest/drafter".to_string()))
        );
    }

    #[test]
    fn bench_decode_honors_prefill_chunk_and_ignores_drafter_in_decode_mode() {
        let decode_out = cmd_bench_decode(
            &[
                "--core",
                "mock",
                "--mode",
                "decode",
                "--drafter",
                "mock",
                "--prompt-tokens",
                "48",
                "--prefill-chunk",
                "16",
                "--steps",
                "4",
                "--warmup",
                "1",
                "--json",
            ]
            .map(str::to_string),
        )
        .expect("decode bench with chunked prefill");
        let dec: Value = serde_json::from_str(&decode_out).unwrap();
        assert_eq!(dec["mode"], "plain_decode");
        assert!(dec["tokens_per_sec"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn bench_decode_prefill_verify_and_mtp_modes_work_on_mock() {
        let prefill_out = cmd_bench_decode(
            &[
                "--core",
                "mock",
                "--mode",
                "prefill",
                "--prefill-lengths",
                "32,64",
                "--prefill-chunk",
                "16",
                "--steps",
                "2",
                "--warmup",
                "1",
                "--profile",
                "--json",
            ]
            .map(str::to_string),
        )
        .expect("prefill bench");
        let pf: Value = serde_json::from_str(&prefill_out).unwrap();
        assert_eq!(pf["mode"], "prefill");
        assert_eq!(pf["results"].as_array().unwrap().len(), 2);
        assert!(pf["results"][0]["prefill_tokens_per_sec"].as_f64().unwrap() > 0.0);

        let verify_out = cmd_bench_decode(
            &[
                "--core",
                "mock",
                "--mode",
                "verify",
                "--drafter",
                "mock/drafter",
                "--verify-width",
                "4",
                "--steps",
                "6",
                "--warmup",
                "1",
                "--profile",
                "--json",
            ]
            .map(str::to_string),
        )
        .expect("verify bench");
        let vr: Value = serde_json::from_str(&verify_out).unwrap();
        assert_eq!(vr["mode"], "verify_replay");
        assert_eq!(vr["verify_width"], 4);
        assert_eq!(vr["has_drafter"], true);
        assert!(vr["tokens_per_sec"].as_f64().unwrap() > 0.0);

        let mtp_out = cmd_bench_decode(
            &[
                "--core",
                "mock",
                "--mode",
                "mtp",
                "--steps",
                "6",
                "--warmup",
                "1",
                "--profile",
                "--json",
            ]
            .map(str::to_string),
        )
        .expect("mtp bench");
        let mtp: Value = serde_json::from_str(&mtp_out).unwrap();
        assert_eq!(mtp["mode"], "in_model_mtp");
        assert!(mtp["mean_tokens_per_slot_step"].as_f64().unwrap() >= 1.0);
        assert!(mtp["tokens_per_sec"].as_f64().unwrap() > 0.0);
    }
}
