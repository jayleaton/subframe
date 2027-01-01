//! Speculative `verify` (with partial-commit rollback) and `mtp` regime executors for `kl-eval`.

use crate::kl_eval::TopKRow;
use crate::kl_eval_exec::{RunStats, step_mode_name};
use crate::kl_eval_regime::{DEFAULT_VERIFY_CHUNK_SIZE, RegimeSpec};
use crate::kl_eval_session::OpenedCoreSession;
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_USE_MTP, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, StepInputView,
    StepOutputView,
};

pub(crate) fn run_verify(
    sess: &mut OpenedCoreSession,
    spec: &RegimeSpec,
    ids: &[u32],
    eval_start: usize,
    k: usize,
    flags: u32,
    st: &mut RunStats,
) -> Result<Vec<TopKRow>, String> {
    if !sess.meta.features.recurrent_replay || sess.meta.model.max_draft_width == 0 {
        return Err(
            "regime `verify` requires SF_CORE_CAP_RECURRENT_REPLAY and max_draft_width >= 1 (refusing silent fallback)"
                .into(),
        );
    }
    let max_verify = (sess.meta.model.max_draft_width as usize).saturating_add(1);
    let width = match spec.chunk_size {
        Some(w) => {
            if w < 2 || w > max_verify {
                return Err(format!(
                    "verify width {w} outside core supported 2..={max_verify} (refusing silent fallback)"
                ));
            }
            w
        }
        None => DEFAULT_VERIFY_CHUNK_SIZE.min(max_verify),
    };
    if width < 2 {
        return Err(format!("core supported verify width {width} < 2"));
    }
    st.verify_width = Some(width);
    let eval_slice = &ids[eval_start..];
    let slot = sess.slot_alloc()?;
    let mut rows = Vec::with_capacity(eval_slice.len());
    let res = sess.warmup_slots(&[slot], ids, eval_start).and_then(|ws| {
        st.warmup_steps = ws;
        let mut offset = 0usize;
        if eval_start == 0 {
            st.modes_seen.insert("SF_STEP_PREFILL");
            st.rows_seen.insert(1);
            let mut first = sess.run_topk_step(
                &[slot],
                &[0],
                &[1],
                SF_STEP_PREFILL,
                flags,
                &eval_slice[..1],
                k,
            )?;
            rows.append(&mut first);
            st.step_count += 1;
            offset = 1;
        }
        let mut block_idx = 0usize;
        while offset < eval_slice.len() {
            let take = (eval_slice.len() - offset).min(width);
            let pos = (eval_start + offset) as u32;
            let sm = if take == 1 {
                SF_STEP_DECODE
            } else {
                SF_STEP_VERIFY_REPLAY
            };
            st.modes_seen.insert(step_mode_name(sm));
            st.rows_seen.insert(take);
            let part = sess.run_topk_step(
                &[slot],
                &[pos],
                &[take as u32],
                sm,
                flags,
                &eval_slice[offset..offset + take],
                k,
            )?;
            st.step_count += 1;
            if sm == SF_STEP_VERIFY_REPLAY {
                let do_rollback =
                    block_idx.is_multiple_of(2) && take >= 3 && offset + take < eval_slice.len();
                let commit = if do_rollback { take - 1 } else { take };
                sess.slot_commit(slot, commit as u32)?;
                if do_rollback {
                    st.rollback_commits += 1;
                } else {
                    st.full_commits += 1;
                }
                rows.extend_from_slice(&part[..commit]);
                offset += commit;
            } else {
                rows.extend_from_slice(&part);
                offset += take;
            }
            block_idx += 1;
        }
        Ok(())
    });
    sess.slot_free(slot);
    res?;
    if eval_slice.len() >= 3 && !st.modes_seen.contains("SF_STEP_VERIFY_REPLAY") {
        return Err("verify regime did not observe any SF_STEP_VERIFY_REPLAY step".into());
    }

    let start_off = usize::from(eval_start == 0);
    if eval_slice.len() > start_off + 1 {
        let take = (eval_slice.len() - start_off).min(width);
        let slot2 = sess.slot_alloc()?;
        let det = sess.det_flag;
        let off = sess.warmup_slots(&[slot2], ids, eval_start).and_then(|_| {
            if eval_start == 0 {
                let mut t0 = [0u32; 1];
                sess.run_greedy_step(
                    &[slot2],
                    &[0],
                    &[1],
                    SF_STEP_PREFILL,
                    det,
                    &eval_slice[..1],
                    &mut t0,
                )?;
            }
            let mut out_tok = vec![0u32; take];
            sess.run_greedy_step(
                &[slot2],
                &[(eval_start + start_off) as u32],
                &[take as u32],
                SF_STEP_VERIFY_REPLAY,
                det,
                &eval_slice[start_off..start_off + take],
                &mut out_tok,
            )?;
            sess.slot_commit(slot2, take as u32)?;
            st.logits_off_steps += 1;
            st.logits_off_mismatches += (0..take)
                .filter(|&j| out_tok[j] != rows[start_off + j].top_ids[0])
                .count();
            Ok(())
        });
        sess.slot_free(slot2);
        off?;
    }
    Ok(rows)
}

pub(crate) fn run_mtp(
    sess: &mut OpenedCoreSession,
    c: usize,
    ids: &[u32],
    eval_start: usize,
    k: usize,
    topk_flags: u32,
    st: &mut RunStats,
) -> Result<Vec<TopKRow>, String> {
    if !sess.meta.features.in_model_mtp {
        return Err(
            "regime `mtp` requires SF_CORE_CAP_IN_MODEL_MTP (refusing silent fallback)".into(),
        );
    }
    if c > sess.meta.model.max_batch_slots as usize {
        return Err(format!(
            "mtp slots={c} exceeds core max_batch_slots={}",
            sess.meta.model.max_batch_slots
        ));
    }
    let eval_slice = &ids[eval_start..];
    let max_per_slot = (sess.meta.model.max_draft_width as usize)
        .saturating_add(1)
        .max(2);
    let rollout_target = eval_slice.len().clamp(8, 64);
    let prefix_len = eval_start.max(1).min(ids.len());
    let seed_tok = ids[prefix_len - 1];
    let det = sess.det_flag;

    let mut mtp_slots = Vec::with_capacity(c);
    for _ in 0..c {
        mtp_slots.push(sess.slot_alloc()?);
    }
    let mut mtp_tokens = Vec::with_capacity(rollout_target);
    let mtp_res = sess
        .warmup_slots(&mtp_slots, ids, prefix_len)
        .and_then(|_| {
            let mut pos_offs = vec![prefix_len as u32; c];
            let row_counts = vec![1u32; c];
            let mut next_toks = vec![seed_tok; c];
            let mut out_tok = vec![0u32; c * max_per_slot];
            let mut out_acc = vec![0u32; c];
            while mtp_tokens.len() < rollout_target {
                let sin = StepInputView {
                    mode: SF_STEP_DECODE,
                    flags: det | SF_STEP_FLAG_USE_MTP,
                    top_k: 0,
                    slot_ids: &mtp_slots,
                    pos_offsets: &pos_offs,
                    row_counts: &row_counts,
                    token_ids: &next_toks,
                    vision_span_counts: None,
                    vision_spans: None,
                };
                let mut sout = StepOutputView {
                    out_tokens: Some(&mut out_tok),
                    out_accepted_counts: Some(&mut out_acc),
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                };
                sess.step(&sin, &mut sout)?;
                st.modes_seen.insert("SF_STEP_DECODE_MTP");
                st.rows_seen.insert(1);
                st.mtp_steps += 1;
                st.logits_off_steps += 1;
                let mut cursor = 0usize;
                for i in 0..c {
                    let emitted = (out_acc[i] as usize).max(1);
                    st.mtp_rollbacks += usize::from(emitted < max_per_slot);
                    if i == 0 {
                        mtp_tokens.extend_from_slice(&out_tok[cursor..cursor + emitted]);
                    } else if out_tok[..out_acc[0].max(1) as usize]
                        != out_tok[cursor..cursor + emitted]
                    {
                        st.cross_slot_mismatches += 1;
                    }
                    next_toks[i] = out_tok[cursor + emitted - 1];
                    pos_offs[i] += emitted as u32;
                    cursor += emitted;
                    st.mtp_total_emitted += emitted;
                }
            }
            Ok(())
        });
    for s in mtp_slots {
        sess.slot_free(s);
    }
    mtp_res?;
    mtp_tokens.truncate(rollout_target);

    let plain_slot = sess.slot_alloc()?;
    let plain_res = sess
        .warmup_slots(&[plain_slot], ids, prefix_len)
        .and_then(|_| {
            let mut feed = seed_tok;
            let mut out_tok = [0u32; 1];
            for (pos, &expected) in (prefix_len as u32..).zip(mtp_tokens.iter()) {
                sess.run_greedy_step(
                    &[plain_slot],
                    &[pos],
                    &[1],
                    SF_STEP_DECODE,
                    det,
                    &[feed],
                    &mut out_tok,
                )?;
                st.paired_greedy_tokens += 1;
                if out_tok[0] != expected {
                    st.paired_greedy_mismatches += 1;
                }
                feed = out_tok[0];
            }
            Ok(())
        });
    sess.slot_free(plain_slot);
    plain_res?;

    let slot = sess.slot_alloc()?;
    let mut rows = Vec::with_capacity(eval_slice.len());
    let tf_res = sess.warmup_slots(&[slot], ids, eval_start).and_then(|ws| {
        st.warmup_steps = ws;
        for (rel, &tok) in eval_slice.iter().enumerate() {
            let pos = eval_start + rel;
            let sm = if pos == 0 {
                SF_STEP_PREFILL
            } else {
                SF_STEP_DECODE
            };
            let mut one =
                sess.run_topk_step(&[slot], &[pos as u32], &[1], sm, topk_flags, &[tok], k)?;
            rows.append(&mut one);
            st.step_count += 1;
        }
        Ok(())
    });
    sess.slot_free(slot);
    tf_res?;
    Ok(rows)
}
