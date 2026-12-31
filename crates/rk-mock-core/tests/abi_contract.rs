//! Full v1 C ABI contract tests exercising `rk-mock-core` both statically and via `dlopen`.

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, SF_BACKEND_CPU_MOCK,
    SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB, SF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_DRAFTER_FLAG_SUPPORTS_SPILL, SF_DTYPE_U8, SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS,
    SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY,
    SfPhaseSample, StatusCode, StepInputView, StepOutputView, StepTelemetryView, WeightLoadConfig,
    fixed_c_str,
};
use rk_mock_core::state::{INIT_STATE, MOCK_VOCAB_SIZE, advance_state, exact_vocab_logit};
use std::path::PathBuf;
use std::sync::Arc;

fn locate_mock_cdylib() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("target/<profile>/deps directory");
    let target_dir = deps_dir.parent().expect("target/<profile> directory");
    let lib_name = if cfg!(target_os = "macos") {
        "librk_mock_core.dylib"
    } else if cfg!(target_os = "windows") {
        "rk_mock_core.dll"
    } else {
        "librk_mock_core.so"
    };
    let in_deps = deps_dir.join(lib_name);
    if in_deps.exists() {
        return in_deps;
    }
    let direct = target_dir.join(lib_name);
    assert!(
        direct.exists(),
        "expected built cdylib at {} or {}",
        in_deps.display(),
        direct.display()
    );
    direct
}

fn run_full_abi_suite(lib: Arc<CoreLibrary>) {
    // 1. probe_caps + thread-local core_last_error(NULL) on error
    let (isa, dev) = lib.probe_caps(0).expect("probe_caps(0)");
    assert_eq!(isa.backend_kind, SF_BACKEND_CPU_MOCK);
    assert_eq!(fixed_c_str(&dev.device_name), "cpu-mock-device");

    let bad_probe = lib.probe_caps(7).expect_err("device 7 must fail");
    assert!(matches!(
        bad_probe,
        AbiError::Status {
            code: StatusCode::InvalidArg,
            ref message
        } if !message.is_empty()
    ));

    // Failed core_create populates thread-local error readable via core_last_error(NULL)
    let bad_create = CoreHandle::create(
        Arc::clone(&lib),
        &CoreCreateConfig {
            device_index: 9,
            ..Default::default()
        },
    );
    assert!(matches!(
        bad_create,
        Err(AbiError::Status {
            code: StatusCode::InvalidArg,
            ref message
        }) if !message.is_empty()
    ));

    // 2. core_create, load_weights, startup metadata snapshot
    let mut core = CoreHandle::create(
        Arc::clone(&lib),
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 16,
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("core_create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");

    let meta = core.snapshot_metadata().expect("snapshot_metadata");
    assert!(meta.is_compatible());
    assert_eq!(meta.backend_name(), "cpu_mock");
    assert_eq!(meta.model_id(), "mock/reference-core-v1");
    assert!(meta.supports_slot_cow());
    assert!(meta.supports_slot_spill());
    assert!(meta.supports_in_model_mtp());
    assert!(meta.supports_ext_drafter());
    assert!(meta.supports_vision_encode());
    assert!(meta.supports_logits_topk());
    assert!(meta.capabilities_json.contains("\"cpu_mock\""));

    // 3. Slot pool lifecycle: alloc, stats, spill/restore, snapshot/rollback, reset, free
    let s0 = core.slot_alloc().expect("slot_alloc");
    let stats = core.slot_stats().expect("slot_stats");
    assert_eq!(stats.active_slots, 1);
    assert_eq!(stats.free_slots, 15);
    core.slot_spill(s0).expect("slot_spill");
    assert_eq!(core.slot_stats().expect("stats").spilled_slots, 1);
    core.slot_restore(s0).expect("slot_restore");
    assert_eq!(core.slot_stats().expect("stats").spilled_slots, 0);

    // 4. Chunked PREFILL (PREFILL_NO_LOGITS) vs single-shot PREFILL bit-exact parity
    let prompt: [u32; 10] = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111];
    let mut single_tok = [0u32; 1];
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: SF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[s0],
            pos_offsets: &[0],
            row_counts: &[10],
            token_ids: &prompt,
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut single_tok),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("single prefill");

    let s1 = core.slot_alloc().expect("slot_alloc s1");
    // Chunk 1 with PREFILL_NO_LOGITS and out_tokens == None
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: SF_STEP_FLAG_PREFILL_NO_LOGITS,
            top_k: 0,
            slot_ids: &[s1],
            pos_offsets: &[0],
            row_counts: &[6],
            token_ids: &prompt[..6],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: None,
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("chunk1 prefill");

    // Chunk 2 emits final greedy token + ALL_ROW_LOGITS + RETURN_TOPK
    let top_k = 8usize;
    let mut chunk_tok = [0u32; 1];
    let mut top_ids = vec![0u32; 4 * top_k];
    let mut top_logits = vec![0.0f32; 4 * top_k];
    let mut row_lse = vec![0.0f32; 4];
    let mut phases = [SfPhaseSample::default(); 4];
    let mut tel = StepTelemetryView::new(Some(&mut phases));
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: SF_STEP_FLAG_RETURN_TOPK
                | SF_STEP_FLAG_ALL_ROW_LOGITS
                | SF_STEP_FLAG_CAPTURE_PHASE,
            top_k: top_k as u32,
            slot_ids: &[s1],
            pos_offsets: &[6],
            row_counts: &[4],
            token_ids: &prompt[6..],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut chunk_tok),
            out_accepted_counts: None,
            out_top_ids: Some(&mut top_ids),
            out_top_logits: Some(&mut top_logits),
            out_row_lse: Some(&mut row_lse),
            out_topk_rows_cap: 4,
        },
        Some(&mut tel),
    )
    .expect("chunk2 prefill");
    assert_eq!(chunk_tok[0], single_tok[0]);
    assert_eq!(top_ids[3 * top_k], single_tok[0]);
    assert_eq!(tel.phases_written, 3);
    assert_eq!(fixed_c_str(&tel.written_phases()[0].name), "mock_embed");

    // Verify exact full-vocab log_sum_exp normalization on the final row
    let mut expected_state = INIT_STATE;
    for (pos, &tok) in prompt.iter().enumerate() {
        expected_state = advance_state(expected_state, pos as u32, tok, 0);
    }
    let lse = f64::from(row_lse[3]);
    let prob_sum: f64 = (0..MOCK_VOCAB_SIZE)
        .map(|v| (f64::from(exact_vocab_logit(expected_state, v)) - lse).exp())
        .sum();
    assert!(
        (prob_sum - 1.0).abs() < 1e-4,
        "full-vocab exp(logit - lse) sum must equal 1.0, got {prob_sum}"
    );
    // Strictly descending logits within row
    for k in 1..top_k {
        assert!(top_logits[3 * top_k + k - 1] > top_logits[3 * top_k + k]);
    }

    // 5. Plain DECODE baseline vs CoW-cloned DECODE|USE_MTP vs VERIFY_REPLAY + external drafter
    let s_mtp = core.slot_clone_cow(s0, 10).expect("clone for mtp");
    let s_spec = core.slot_clone_cow(s0, 10).expect("clone for spec");

    let gen_count = 32usize;
    let mut plain_tokens = Vec::with_capacity(gen_count);
    let mut cur_tok = single_tok[0];
    let mut out_one = [0u32; 1];
    let mut dec_top_ids = [0u32; 4];
    let mut dec_top_logits = [0.0f32; 4];
    let mut dec_lse = [0.0f32; 1];
    for cur_pos in (10u32..).take(gen_count) {
        core.step(
            &StepInputView {
                mode: SF_STEP_DECODE,
                flags: SF_STEP_FLAG_RETURN_TOPK,
                top_k: 4,
                slot_ids: &[s0],
                pos_offsets: &[cur_pos],
                row_counts: &[1],
                token_ids: &[cur_tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out_one),
                out_accepted_counts: None,
                out_top_ids: Some(&mut dec_top_ids),
                out_top_logits: Some(&mut dec_top_logits),
                out_row_lse: Some(&mut dec_lse),
                out_topk_rows_cap: 1,
            },
            None,
        )
        .expect("plain decode");
        assert_eq!(dec_top_ids[0], out_one[0]);
        plain_tokens.push(out_one[0]);
        cur_tok = out_one[0];
    }

    // Native MTP decode parity
    let mut mtp_tokens = Vec::with_capacity(gen_count);
    let mut mtp_tok = single_tok[0];
    let mut mtp_pos = 10u32;
    let mut mtp_buf = [0u32; 16];
    let mut mtp_acc = [0u32; 1];
    while mtp_tokens.len() < gen_count {
        core.step(
            &StepInputView {
                mode: SF_STEP_DECODE,
                flags: SF_STEP_FLAG_USE_MTP,
                top_k: 0,
                slot_ids: &[s_mtp],
                pos_offsets: &[mtp_pos],
                row_counts: &[1],
                token_ids: &[mtp_tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut mtp_buf),
                out_accepted_counts: Some(&mut mtp_acc),
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("mtp decode");
        let n_emit = mtp_acc[0] as usize;
        assert!((1..=4).contains(&n_emit));
        for &tok in &mtp_buf[..n_emit] {
            if mtp_tokens.len() < gen_count {
                mtp_tokens.push(tok);
            }
        }
        mtp_tok = mtp_buf[n_emit - 1];
        mtp_pos += n_emit as u32;
    }
    assert_eq!(
        mtp_tokens, plain_tokens,
        "USE_MTP must match plain decode bit-for-bit"
    );

    // External drafter + VERIFY_REPLAY + slot_commit_batch (including 0-rollback test)
    let mut drafter = core
        .load_drafter("mock/drafter", 14, 0)
        .expect("load_drafter");
    assert_eq!(drafter.desc().max_draft_width, 14);
    assert_eq!(drafter.desc().step1_width, 7);
    assert_eq!(
        drafter.desc().drafter_flags,
        SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
            | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
            | SF_DRAFTER_FLAG_EMITS_CONFIDENCES
            | SF_DRAFTER_FLAG_SUPPORTS_SPILL
            | SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB
    );

    // Post-prefill absorb passes chunk_tokens (10)
    drafter
        .absorb(&[s_spec], &[10])
        .expect("post-prefill absorb");

    // Verify drafter spill/restore round-trip preserves slot state and rejects spilled ops.
    drafter.spill_slot(s_spec).expect("draft_spill");
    assert!(drafter.absorb(&[s_spec], &[1]).is_err());
    drafter.restore_slot(s_spec).expect("draft_restore");

    // Verify 0-commit rollback path leaves slot cleanly at pos 10
    let mut rollback_out = [0u32; 4];
    core.step(
        &StepInputView {
            mode: SF_STEP_VERIFY_REPLAY,
            flags: 0,
            top_k: 0,
            slot_ids: &[s_spec],
            pos_offsets: &[10],
            row_counts: &[4],
            token_ids: &[single_tok[0], 1, 2, 3],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut rollback_out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("verify before rollback");
    core.slot_commit_batch(&[s_spec], &[0])
        .expect("commit 0 rolls back");

    // Verify pos_offsets affects draft_propose output
    let mut p_a = [0u32; 4];
    let mut p_b = [0u32; 4];
    let mut w_a = [0u32; 1];
    let mut w_b = [0u32; 1];
    let mut conf = [0.0f32; 4];
    drafter
        .propose(
            &[s_spec],
            &[10],
            &[single_tok[0]],
            &[4],
            0,
            &mut p_a,
            &mut w_a,
            Some(&mut conf),
        )
        .expect("propose pos 10");
    drafter
        .propose(
            &[s_spec],
            &[11],
            &[single_tok[0]],
            &[4],
            0,
            &mut p_b,
            &mut w_b,
            None,
        )
        .expect("propose pos 11");
    assert_ne!(p_a, p_b, "draft_propose must honor pos_offsets");

    // Full speculative verify loop must match plain decode bit-for-bit
    let mut spec_tokens = Vec::with_capacity(gen_count);
    let mut spec_anchor = single_tok[0];
    let mut spec_pos = 10u32;
    let mut draft_toks = [0u32; 7];
    let mut draft_w = [0u32; 1];
    let mut verify_in = [0u32; 8];
    let mut verify_out = [0u32; 8];
    let mut saw_partial_accept = false;
    while spec_tokens.len() < gen_count {
        drafter
            .propose(
                &[s_spec],
                &[spec_pos],
                &[spec_anchor],
                &[7],
                0,
                &mut draft_toks,
                &mut draft_w,
                None,
            )
            .expect("draft_propose");
        let k = draft_w[0] as usize;
        verify_in[0] = spec_anchor;
        verify_in[1..=k].copy_from_slice(&draft_toks[..k]);
        core.step(
            &StepInputView {
                mode: SF_STEP_VERIFY_REPLAY,
                flags: 0,
                top_k: 0,
                slot_ids: &[s_spec],
                pos_offsets: &[spec_pos],
                row_counts: &[(k + 1) as u32],
                token_ids: &verify_in[..=k],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut verify_out[..=k]),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("verify_replay");

        let mut accepted_drafts = 0usize;
        while accepted_drafts < k && draft_toks[accepted_drafts] == verify_out[accepted_drafts] {
            accepted_drafts += 1;
        }
        if accepted_drafts < k {
            saw_partial_accept = true;
        }
        let commit_count = accepted_drafts + 1; // anchor + matched drafts
        core.slot_commit_batch(&[s_spec], &[commit_count as u32])
            .expect("slot_commit_batch");
        drafter
            .absorb(&[s_spec], &[commit_count as u32])
            .expect("post-commit absorb");

        for &tok in &verify_out[..commit_count] {
            if spec_tokens.len() < gen_count {
                spec_tokens.push(tok);
            }
        }
        spec_anchor = verify_out[commit_count - 1];
        spec_pos += commit_count as u32;
    }
    assert!(
        saw_partial_accept,
        "mock drafter should exercise partial acceptance"
    );
    assert_eq!(
        spec_tokens, plain_tokens,
        "VERIFY_REPLAY + slot_commit_batch must match plain decode bit-for-bit"
    );

    // Clone drafter slot & reset
    let s_cloned = core.slot_clone_cow(s_spec, spec_pos).expect("clone spec");
    drafter
        .clone_slot(s_spec, s_cloned, spec_pos)
        .expect("draft_clone_slot");
    drafter.reset_slot(s_cloned).expect("draft_reset_slot");

    // 6. Multi-span vision encode affects prefill output deterministically
    let span_a = core
        .vision_encode(SF_DTYPE_U8, 16, 16, 3, 2, &[1u8; 64])
        .expect("vision_encode a");
    let span_b = core
        .vision_encode(SF_DTYPE_U8, 16, 16, 3, 5, &[2u8; 64])
        .expect("vision_encode b");
    let span_alt = core
        .vision_encode(SF_DTYPE_U8, 16, 16, 3, 2, &[9u8; 64])
        .expect("vision_encode alt");

    let sv0 = core.slot_alloc().expect("slot sv0");
    let sv1 = core.slot_alloc().expect("slot sv1");
    let mut vis_out = [0u32; 2];
    let safe_spans = [&span_a, &span_b, &span_alt];
    let mut batch_prompt = Vec::with_capacity(20);
    batch_prompt.extend_from_slice(&prompt);
    batch_prompt.extend_from_slice(&prompt);
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: 0,
            top_k: 0,
            slot_ids: &[sv0, sv1],
            pos_offsets: &[0, 0],
            row_counts: &[10, 10],
            token_ids: &batch_prompt,
            vision_span_counts: Some(&[2, 1]),
            vision_spans: Some(&safe_spans),
        },
        &mut StepOutputView {
            out_tokens: Some(&mut vis_out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("multimodal batched prefill");
    assert_ne!(vis_out[0], single_tok[0]);
    assert_ne!(vis_out[0], vis_out[1]);

    // Verify explicit drop order safety: dropping CoreHandle before DrafterHandle & VisionSpanHandle
    // must still destroy drafter & spans cleanly before core_destroy runs.
    core.slot_free(s0).expect("free s0");
    core.slot_free(s1).expect("free s1");
    core.slot_free(s_mtp).expect("free s_mtp");
    core.slot_free(s_spec).expect("free s_spec");
    core.slot_free(s_cloned).expect("free s_cloned");
    core.slot_free(sv0).expect("free sv0");
    core.slot_free(sv1).expect("free sv1");
    drop(core);
    drop(drafter);
    drop(span_a);
    drop(span_b);
    drop(span_alt);
}

#[test]
fn static_vtable_full_abi_contract() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static vtable");
    run_full_abi_suite(lib);
}

#[test]
fn dynamic_dlopen_full_abi_contract() {
    let path = locate_mock_cdylib();
    // SAFETY: Loading the freshly built `rk-mock-core` cdylib from Cargo's target dir.
    let lib = unsafe { CoreLibrary::load_dynamic(&path) }.expect("load_dynamic");
    run_full_abi_suite(lib);
}
