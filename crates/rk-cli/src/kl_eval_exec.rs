//! Regime executors (`decode`, `prefill`, `batched_decode`, plus dispatch to `verify`/`mtp`)
//! over `OpenedCoreSession`, recording observed dispatch traces and logits-capture-off parity.

use crate::kl_eval::{TeacherForceTrace, TopKRow};
use crate::kl_eval_regime::{DEFAULT_PREFILL_CHUNK_SIZE, DispatchTrace, RegimeKind, RegimeSpec};
use crate::kl_eval_session::OpenedCoreSession;
use crate::kl_eval_spec_exec::{run_mtp, run_verify};
use crate::provenance::{decode_create_flags, decode_step_flags, sha256_bytes_hex};
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP,
    SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY,
};
use rk_server::weight_format_name;
use std::collections::BTreeSet;

pub(crate) fn step_mode_name(mode: u32) -> &'static str {
    match mode {
        SF_STEP_PREFILL => "SF_STEP_PREFILL",
        SF_STEP_DECODE => "SF_STEP_DECODE",
        SF_STEP_VERIFY_REPLAY => "SF_STEP_VERIFY_REPLAY",
        _ => "SF_STEP_UNKNOWN",
    }
}

#[derive(Default)]
pub(crate) struct RunStats {
    pub(crate) modes_seen: BTreeSet<&'static str>,
    pub(crate) rows_seen: BTreeSet<usize>,
    pub(crate) step_count: usize,
    pub(crate) warmup_steps: usize,
    pub(crate) full_commits: usize,
    pub(crate) rollback_commits: usize,
    pub(crate) mtp_steps: usize,
    pub(crate) mtp_total_emitted: usize,
    pub(crate) mtp_rollbacks: usize,
    pub(crate) logits_off_steps: usize,
    pub(crate) logits_off_mismatches: usize,
    pub(crate) cross_slot_mismatches: usize,
    pub(crate) paired_greedy_mismatches: usize,
    pub(crate) paired_greedy_tokens: usize,
    pub(crate) verify_width: Option<usize>,
}

fn run_decode(
    sess: &mut OpenedCoreSession,
    ids: &[u32],
    eval_start: usize,
    k: usize,
    flags: u32,
    st: &mut RunStats,
) -> Result<Vec<TopKRow>, String> {
    let eval_slice = &ids[eval_start..];
    let slot = sess.slot_alloc()?;
    let mut rows = Vec::with_capacity(eval_slice.len());
    let res = sess.warmup_slots(&[slot], ids, eval_start).and_then(|ws| {
        st.warmup_steps = ws;
        for (rel, &tok) in eval_slice.iter().enumerate() {
            let pos = eval_start + rel;
            let sm = if pos == 0 {
                SF_STEP_PREFILL
            } else {
                SF_STEP_DECODE
            };
            st.modes_seen.insert(step_mode_name(sm));
            st.rows_seen.insert(1);
            let mut one = sess.run_topk_step(&[slot], &[pos as u32], &[1], sm, flags, &[tok], k)?;
            rows.append(&mut one);
            st.step_count += 1;
        }
        Ok(())
    });
    sess.slot_free(slot);
    res?;

    let check_n = eval_slice.len().min(32);
    let slot2 = sess.slot_alloc()?;
    let det = sess.det_flag;
    let off = sess.warmup_slots(&[slot2], ids, eval_start).and_then(|_| {
        let mut out_tok = [0u32; 1];
        for (rel, &tok) in eval_slice[..check_n].iter().enumerate() {
            let pos = eval_start + rel;
            let sm = if pos == 0 {
                SF_STEP_PREFILL
            } else {
                SF_STEP_DECODE
            };
            sess.run_greedy_step(&[slot2], &[pos as u32], &[1], sm, det, &[tok], &mut out_tok)?;
            st.logits_off_steps += 1;
            if out_tok[0] != rows[rel].top_ids[0] {
                st.logits_off_mismatches += 1;
            }
        }
        Ok(())
    });
    sess.slot_free(slot2);
    off?;
    Ok(rows)
}

fn run_prefill(
    sess: &mut OpenedCoreSession,
    spec: &RegimeSpec,
    ids: &[u32],
    eval_start: usize,
    k: usize,
    flags: u32,
    st: &mut RunStats,
) -> Result<Vec<TopKRow>, String> {
    let eval_slice = &ids[eval_start..];
    let chunk = spec.chunk_size.unwrap_or(DEFAULT_PREFILL_CHUNK_SIZE).max(1);
    let slot = sess.slot_alloc()?;
    let mut rows = Vec::with_capacity(eval_slice.len());
    let res = sess.warmup_slots(&[slot], ids, eval_start).and_then(|ws| {
        st.warmup_steps = ws;
        let mut offset = 0usize;
        while offset < eval_slice.len() {
            let take = (eval_slice.len() - offset).min(chunk);
            st.modes_seen.insert("SF_STEP_PREFILL");
            st.rows_seen.insert(take);
            let mut part = sess.run_topk_step(
                &[slot],
                &[(eval_start + offset) as u32],
                &[take as u32],
                SF_STEP_PREFILL,
                flags,
                &eval_slice[offset..offset + take],
                k,
            )?;
            rows.append(&mut part);
            st.step_count += 1;
            offset += take;
        }
        Ok(())
    });
    sess.slot_free(slot);
    res?;
    if eval_slice.len() >= chunk && !st.rows_seen.contains(&chunk) {
        return Err(format!(
            "prefill regime `{}` silently fell back: requested chunk {chunk} not observed ({:?})",
            spec.name, st.rows_seen
        ));
    }

    let first_take = eval_slice.len().min(chunk);
    let slot2 = sess.slot_alloc()?;
    let det = sess.det_flag;
    let off = sess.warmup_slots(&[slot2], ids, eval_start).and_then(|_| {
        let mut out_tok = [0u32; 1];
        sess.run_greedy_step(
            &[slot2],
            &[eval_start as u32],
            &[first_take as u32],
            SF_STEP_PREFILL,
            det,
            &eval_slice[..first_take],
            &mut out_tok,
        )?;
        st.logits_off_steps += 1;
        if out_tok[0] != rows[first_take - 1].top_ids[0] {
            st.logits_off_mismatches += 1;
        }
        Ok(())
    });
    sess.slot_free(slot2);
    off?;
    Ok(rows)
}

fn run_batched_decode(
    sess: &mut OpenedCoreSession,
    c: usize,
    ids: &[u32],
    eval_start: usize,
    k: usize,
    flags: u32,
    st: &mut RunStats,
) -> Result<Vec<TopKRow>, String> {
    if c < 2 {
        return Err("batched_decode requires slots >= 2".into());
    }
    if c > sess.meta.model.max_batch_slots as usize {
        return Err(format!(
            "batched_decode slots={c} exceeds core max_batch_slots={} (refusing silent fallback)",
            sess.meta.model.max_batch_slots
        ));
    }
    let eval_slice = &ids[eval_start..];
    let mut slots = Vec::with_capacity(c);
    for _ in 0..c {
        slots.push(sess.slot_alloc()?);
    }
    let mut rows = Vec::with_capacity(eval_slice.len());
    let row_counts = vec![1u32; c];
    let res = sess.warmup_slots(&slots, ids, eval_start).and_then(|ws| {
        st.warmup_steps = ws;
        for (rel, &tok) in eval_slice.iter().enumerate() {
            let pos = eval_start + rel;
            let sm = if pos == 0 {
                SF_STEP_PREFILL
            } else {
                SF_STEP_DECODE
            };
            let pos_offs = vec![pos as u32; c];
            let toks = vec![tok; c];
            st.modes_seen.insert(step_mode_name(sm));
            st.rows_seen.insert(1);
            let part = sess.run_topk_step(&slots, &pos_offs, &row_counts, sm, flags, &toks, k)?;
            st.cross_slot_mismatches += part[1..]
                .iter()
                .filter(|o| o.top_ids[0] != part[0].top_ids[0])
                .count();
            rows.push(part[0].clone());
            st.step_count += 1;
        }
        Ok(())
    });
    for s in slots {
        sess.slot_free(s);
    }
    res?;

    let check_n = eval_slice.len().min(16);
    let mut slots2 = Vec::with_capacity(c);
    for _ in 0..c {
        slots2.push(sess.slot_alloc()?);
    }
    let det = sess.det_flag;
    let off = sess.warmup_slots(&slots2, ids, eval_start).and_then(|_| {
        let mut out_tok = vec![0u32; c];
        for (rel, &tok) in eval_slice[..check_n].iter().enumerate() {
            let pos = eval_start + rel;
            let sm = if pos == 0 {
                SF_STEP_PREFILL
            } else {
                SF_STEP_DECODE
            };
            let (pos_offs, toks) = (vec![pos as u32; c], vec![tok; c]);
            sess.run_greedy_step(
                &slots2,
                &pos_offs,
                &row_counts,
                sm,
                det,
                &toks,
                &mut out_tok,
            )?;
            st.logits_off_steps += 1;
            st.logits_off_mismatches += out_tok
                .iter()
                .filter(|&&t| t != rows[rel].top_ids[0])
                .count();
        }
        Ok(())
    });
    for s in slots2 {
        sess.slot_free(s);
    }
    off?;
    Ok(rows)
}

pub(crate) fn execute_regime_in_session(
    sess: &mut OpenedCoreSession,
    spec: &RegimeSpec,
    ids: &[u32],
    eval_start: usize,
    top_k: u32,
) -> Result<TeacherForceTrace, String> {
    let k = top_k.min(sess.meta.model.vocab_size) as usize;
    let base_flags = sess.det_flag | SF_STEP_FLAG_RETURN_TOPK;
    let mut st = RunStats::default();
    let (rows, canonical_step_kind, observed_flags) = match spec.kind {
        RegimeKind::Decode => (
            run_decode(sess, ids, eval_start, k, base_flags, &mut st)?,
            "SF_STEP_DECODE",
            base_flags,
        ),
        RegimeKind::Prefill => {
            let f = base_flags | SF_STEP_FLAG_ALL_ROW_LOGITS;
            (
                run_prefill(sess, spec, ids, eval_start, k, f, &mut st)?,
                "SF_STEP_PREFILL",
                f,
            )
        }
        RegimeKind::BatchedDecode => (
            run_batched_decode(sess, spec.slots, ids, eval_start, k, base_flags, &mut st)?,
            "SF_STEP_DECODE",
            base_flags,
        ),
        RegimeKind::Verify => (
            run_verify(sess, spec, ids, eval_start, k, base_flags, &mut st)?,
            "SF_STEP_VERIFY_REPLAY",
            base_flags,
        ),
        RegimeKind::Mtp => (
            run_mtp(sess, spec.slots, ids, eval_start, k, base_flags, &mut st)?,
            "SF_STEP_DECODE_MTP",
            sess.det_flag | SF_STEP_FLAG_USE_MTP,
        ),
    };

    let row_counts_observed: Vec<usize> = st.rows_seen.into_iter().collect();
    let min_row_count = row_counts_observed.first().copied().unwrap_or(0);
    let max_row_count = row_counts_observed.last().copied().unwrap_or(0);
    let step_flags = decode_step_flags(observed_flags);
    let create_flags = decode_create_flags(sess.create_flags);
    let step_modes_observed: Vec<String> = st.modes_seen.into_iter().map(str::to_string).collect();
    let mtp_mean_accepted = (st.mtp_steps > 0)
        .then(|| (st.mtp_total_emitted as f64) / ((st.mtp_steps * spec.slots) as f64));
    let sig_input = format!(
        "{canonical_step_kind}|slots={}|rows={row_counts_observed:?}|vw={:?}|es={eval_start}|mtp={}|flags={step_flags:?}",
        spec.slots,
        st.verify_width,
        st.mtp_steps > 0
    );
    let dispatch_signature = sha256_bytes_hex(sig_input.as_bytes())[..24].to_string();

    let dispatch = DispatchTrace {
        canonical_mode: spec.name.clone(),
        canonical_step_kind: canonical_step_kind.to_string(),
        step_modes_observed,
        step_count: st.step_count,
        warmup_steps: st.warmup_steps,
        warmup_tokens: eval_start,
        scored_positions: rows.len(),
        slots: spec.slots,
        min_row_count,
        max_row_count,
        row_counts_observed,
        verify_width: st.verify_width,
        full_commits: st.full_commits,
        rollback_commits: st.rollback_commits,
        mtp_steps: st.mtp_steps,
        mtp_total_emitted: st.mtp_total_emitted,
        mtp_mean_accepted,
        mtp_rollbacks: st.mtp_rollbacks,
        logits_capture_on_steps: st.step_count,
        logits_capture_off_steps: st.logits_off_steps,
        logits_capture_off_mismatches: st.logits_off_mismatches,
        cross_slot_mismatches: st.cross_slot_mismatches,
        paired_greedy_mismatches: st.paired_greedy_mismatches,
        paired_greedy_tokens: st.paired_greedy_tokens,
        step_flags: step_flags.clone(),
        create_flags,
        weight_format: weight_format_name(sess.meta.model.weight_format).to_string(),
        dispatch_signature,
    };

    let prov = sess.provenance();
    Ok(TeacherForceTrace {
        source: "core".into(),
        backend: prov.backend.clone(),
        model_id: prov.model_id.clone(),
        vocab_size: Some(sess.meta.model.vocab_size),
        build_sha256: Some(prov.core_build_sha256.clone()),
        weights_sha256: prov.weights_sha256.clone(),
        tokenizer_sha256: prov.tokenizer_sha256.clone(),
        template_sha256: prov.template_sha256.clone(),
        config_digest: Some(prov.config_digest.clone()),
        flags_digest: Some(prov.flags_digest.clone()),
        server_instance_id: None,
        backend_identity: Some(prov.backend_identity.clone()),
        hardware: prov.hardware.clone(),
        weight_format: Some(prov.weight_format.clone()),
        flags: step_flags,
        dispatch: Some(dispatch),
        rows,
    })
}
