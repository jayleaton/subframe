//! Regression tests for `rk-scheduler` review findings B1, B3, B5, B6, S1, S3, S6, and S8.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, LMF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT, LMF_OK, LMF_STEP_DECODE, LMF_STEP_PREFILL, LmfCore,
    LmfCoreCreateParams, LmfCoreVtableV1, LmfDraftLoadParams, LmfDraftProposeInput,
    LmfDraftProposeOutput, LmfDrafter, LmfDrafterDesc, LmfStatus, LmfStepInput, LmfStepOutput,
    LmfStepTelemetry, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    DrafterLoadConfig, EngineConfig, EngineHandle, FinishReason, ReloadConfig, SamplingParams,
    Scheduler, SchedulerConfig, SpecMode, SubmitRequest, TeacherForceMode, TeacherForceRequest,
    TokenEvent, VisionPayload,
};
use rk_telemetry::MetricsRegistry;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn base_engine_cfg(max_batch: usize, max_ctx: usize) -> EngineConfig {
    EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: max_batch,
        max_context_tokens: max_ctx,
        kv_budget: KvBudget {
            device_bytes: 32 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    })
}

fn collect_stream(
    stream: rk_scheduler::RequestStream,
) -> (Vec<(u32, u32)>, Option<FinishReason>, Option<String>) {
    let mut toks = Vec::new();
    let mut reason = None;
    let mut err = None;
    while let Ok(ev) = stream.recv() {
        match ev {
            TokenEvent::Token { token_id, pos } => toks.push((token_id, pos)),
            TokenEvent::Finished { reason: r, .. } => {
                reason = Some(r);
                break;
            }
            TokenEvent::Error(m) => {
                err = Some(m);
                break;
            }
        }
    }
    (toks, reason, err)
}

#[test]
fn b1_max_seq_len_parity_and_sequential_positions_across_plain_verify_and_mtp() {
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("mock vtable");
    let prompt: Vec<u32> = (10..30).collect(); // 20 tokens
    let max_seq_len = 25u32; // only 5 tokens can be emitted before max_seq_len!
    let params = SamplingParams {
        max_tokens: 32, // larger than remaining max_seq_len budget
        temperature: 0.0,
        top_p: 1.0,
        seed: Some(7),
        ignore_eos: true,
    };

    let run_mode = |mode: SpecMode, with_drafter: bool| {
        let mut cfg = base_engine_cfg(4, max_seq_len as usize);
        cfg.spec_mode = mode;
        cfg.enable_speculation = mode != SpecMode::Off;
        let metrics = Arc::new(MetricsRegistry::new());
        let drafter_cfg = with_drafter.then(|| DrafterLoadConfig {
            drafter_dir: "mock/drafter".to_string(),
            max_draft_width: 4,
            flags: 0,
        });
        let engine = EngineHandle::spawn(
            Arc::clone(&lib),
            CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len,
                ..Default::default()
            },
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            drafter_cfg,
            cfg,
            Arc::clone(&metrics),
        )
        .expect("spawn");
        let stream = engine
            .submit(SubmitRequest::new(prompt.clone(), params))
            .expect("submit");
        let (pairs, reason, err) = collect_stream(stream);
        assert!(err.is_none(), "unexpected error: {err:?}");
        assert_eq!(reason, Some(FinishReason::Length));
        let drafted = metrics
            .speculative_draft_tokens_total
            .load(Ordering::Relaxed);
        let accepted = metrics
            .speculative_draft_accepted_total
            .load(Ordering::Relaxed);
        let mtp_cap = metrics
            .speculative_mtp_capacity_tokens_total
            .load(Ordering::Relaxed);
        let mtp_bonus = metrics
            .speculative_mtp_bonus_delivered_total
            .load(Ordering::Relaxed);
        engine.shutdown().expect("shutdown");
        (pairs, drafted, accepted, mtp_cap, mtp_bonus)
    };

    let (plain, _, _, _, _) = run_mode(SpecMode::Off, false);
    let (verify, _, _, _, _) = run_mode(SpecMode::Draft, true);
    let (mtp, mtp_drafted, mtp_accepted, mtp_cap, mtp_bonus) = run_mode(SpecMode::Mtp, false);

    let expected_len = 1 + (max_seq_len as usize - prompt.len());
    assert_eq!(
        plain.len(),
        expected_len,
        "must emit 1 prefill token + (max_seq_len - prompt_len) decode tokens"
    );
    assert_eq!(
        verify, plain,
        "VERIFY_REPLAY must match plain on max_seq_len"
    );
    assert_eq!(mtp, plain, "USE_MTP must match plain on max_seq_len");

    // Verify strictly sequential TokenEvent::Token.pos values (20..=25).
    for (idx, &(_, pos)) in plain.iter().enumerate() {
        assert_eq!(pos, prompt.len() as u32 + idx as u32);
    }
    assert_eq!(
        mtp_drafted, 0,
        "native MTP must not increment draft_tokens_total"
    );
    assert_eq!(
        mtp_accepted, 0,
        "native MTP must not increment draft_accepted_total"
    );
    assert!(
        mtp_bonus <= mtp_cap && mtp_bonus <= expected_len as u64,
        "MTP bonus counters must reflect capped emissions: cap={mtp_cap} bonus={mtp_bonus}"
    );
}

#[test]
fn b5_vision_encode_failure_frees_slot_emits_error_and_allows_subsequent_request() {
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("mock vtable");
    let metrics = Arc::new(MetricsRegistry::new());
    let mut cfg = base_engine_cfg(1, 128); // single slot to prove zero slot leak!
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_speculation = false;

    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            max_batch_slots: 1,
            max_seq_len: 128,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        cfg,
        Arc::clone(&metrics),
    )
    .expect("spawn");

    let mut bad_req = SubmitRequest::new(
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 4,
            ignore_eos: true,
            ..Default::default()
        },
    );
    bad_req.vision_inputs.push(VisionPayload {
        dtype: 99, // invalid dtype triggers core.vision_encode error
        height: 8,
        width: 8,
        channels: 3,
        insert_token_pos: 1,
        data: vec![0u8; 32],
    });
    let bad_stream = engine.submit(bad_req).expect("submit bad");
    let (_, _, err) = collect_stream(bad_stream);
    assert!(
        err.is_some(),
        "invalid vision span must emit TokenEvent::Error"
    );
    assert_eq!(metrics.requests_failed_total.load(Ordering::Relaxed), 1);

    // Follow-up valid request on the single-slot engine must succeed!
    let good_stream = engine
        .submit(SubmitRequest::new(
            vec![5, 6, 7, 8],
            SamplingParams {
                max_tokens: 4,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit good");
    let (toks, reason, err2) = collect_stream(good_stream);
    assert!(err2.is_none());
    assert_eq!(reason, Some(FinishReason::Length));
    assert_eq!(toks.len(), 4);
    engine.shutdown().expect("shutdown");
}

// --- Spy vtable shared across B3, B6, S1, S6, S8 tests (serialized by SPY_LOCK) ---

static SPY_LOCK: Mutex<()> = Mutex::new(());
static ABSORBED_TOKENS: AtomicUsize = AtomicUsize::new(0);
static PROPOSE_CALLS: AtomicUsize = AtomicUsize::new(0);
static RESET_CALLS: AtomicUsize = AtomicUsize::new(0);
static LIVE_CORES: AtomicUsize = AtomicUsize::new(0);
static MAX_CONCURRENT_CORES: AtomicUsize = AtomicUsize::new(0);
static MAX_STEP_TOKENS_SEEN: AtomicUsize = AtomicUsize::new(0);
static STRIP_CLONE_FLAG: AtomicBool = AtomicBool::new(false);
static RECORDED_MODES: Mutex<Vec<u32>> = Mutex::new(Vec::new());

unsafe extern "C" fn spy_core_create(
    cfg: *const LmfCoreCreateParams,
    out_core: *mut *mut LmfCore,
) -> LmfStatus {
    let base = rk_mock_core::vtable()
        .core_create
        .expect("base core_create");
    let st = unsafe { base(cfg, out_core) };
    if st == LMF_OK {
        let now = LIVE_CORES.fetch_add(1, Ordering::AcqRel) + 1;
        MAX_CONCURRENT_CORES.fetch_max(now, Ordering::AcqRel);
    }
    st
}

unsafe extern "C" fn spy_core_destroy(core: *mut LmfCore) {
    let base = rk_mock_core::vtable()
        .core_destroy
        .expect("base core_destroy");
    unsafe { base(core) };
    LIVE_CORES.fetch_sub(1, Ordering::AcqRel);
}

unsafe extern "C" fn spy_step(
    core: *mut LmfCore,
    step_in: *const LmfStepInput,
    step_out: *mut LmfStepOutput,
    telemetry: *mut LmfStepTelemetry,
) -> LmfStatus {
    if !step_in.is_null() {
        let sin = unsafe { &*step_in };
        MAX_STEP_TOKENS_SEEN.fetch_max(sin.total_tokens as usize, Ordering::AcqRel);
        if let Ok(mut guard) = RECORDED_MODES.lock() {
            guard.push(sin.mode);
        }
    }
    let base = rk_mock_core::vtable().step.expect("base step");
    unsafe { base(core, step_in, step_out, telemetry) }
}

unsafe extern "C" fn spy_draft_load(
    core: *mut LmfCore,
    params: *const LmfDraftLoadParams,
    out_drafter: *mut *mut LmfDrafter,
    out_desc: *mut LmfDrafterDesc,
) -> LmfStatus {
    let base = rk_mock_core::vtable().draft_load.expect("base draft_load");
    let st = unsafe { base(core, params, out_drafter, out_desc) };
    if st == LMF_OK && !out_desc.is_null() && STRIP_CLONE_FLAG.load(Ordering::Acquire) {
        unsafe {
            (*out_desc).drafter_flags = LMF_DRAFTER_FLAG_EMITS_CONFIDENCES;
        }
    }
    st
}

unsafe extern "C" fn spy_draft_absorb(
    core: *mut LmfCore,
    drafter: *mut LmfDrafter,
    slot_ids: *const u32,
    accepted_counts: *const u32,
    num_slots: u32,
) -> LmfStatus {
    if !accepted_counts.is_null() {
        let slice = unsafe { std::slice::from_raw_parts(accepted_counts, num_slots as usize) };
        let sum: usize = slice.iter().map(|&c| c as usize).sum();
        ABSORBED_TOKENS.fetch_add(sum, Ordering::AcqRel);
    }
    let base = rk_mock_core::vtable()
        .draft_absorb
        .expect("base draft_absorb");
    unsafe { base(core, drafter, slot_ids, accepted_counts, num_slots) }
}

unsafe extern "C" fn spy_draft_propose(
    core: *mut LmfCore,
    drafter: *mut LmfDrafter,
    input: *const LmfDraftProposeInput,
    output: *mut LmfDraftProposeOutput,
) -> LmfStatus {
    PROPOSE_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable()
        .draft_propose
        .expect("base draft_propose");
    unsafe { base(core, drafter, input, output) }
}

unsafe extern "C" fn spy_draft_reset_slot(
    core: *mut LmfCore,
    drafter: *mut LmfDrafter,
    slot_id: u32,
) -> LmfStatus {
    RESET_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable()
        .draft_reset_slot
        .expect("base draft_reset_slot");
    unsafe { base(core, drafter, slot_id) }
}

fn spy_vtable() -> &'static LmfCoreVtableV1 {
    static VTABLE: std::sync::OnceLock<LmfCoreVtableV1> = std::sync::OnceLock::new();
    VTABLE.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.core_create = Some(spy_core_create);
        vt.core_destroy = Some(spy_core_destroy);
        vt.step = Some(spy_step);
        vt.draft_load = Some(spy_draft_load);
        vt.draft_absorb = Some(spy_draft_absorb);
        vt.draft_propose = Some(spy_draft_propose);
        vt.draft_reset_slot = Some(spy_draft_reset_slot);
        vt
    })
}

fn reset_spies() {
    ABSORBED_TOKENS.store(0, Ordering::Release);
    PROPOSE_CALLS.store(0, Ordering::Release);
    RESET_CALLS.store(0, Ordering::Release);
    LIVE_CORES.store(0, Ordering::Release);
    MAX_CONCURRENT_CORES.store(0, Ordering::Release);
    MAX_STEP_TOKENS_SEEN.store(0, Ordering::Release);
    STRIP_CLONE_FLAG.store(false, Ordering::Release);
    if let Ok(mut g) = RECORDED_MODES.lock() {
        g.clear();
    }
}

fn make_spy_core(draft_width: u32) -> (CoreHandle, rk_abi::DrafterHandle) {
    let lib = CoreLibrary::from_static_vtable(spy_vtable()).expect("spy lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 128,
            ..Default::default()
        },
    )
    .expect("create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load");
    let drafter = core
        .load_drafter("mock/drafter", draft_width, 0)
        .expect("drafter");
    (core, drafter)
}

#[test]
fn b3_multi_chunk_prefill_absorbs_all_prompt_tokens_into_drafter() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_spies();

    let mut cfg = base_engine_cfg(4, 128);
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_speculation = true;
    cfg.prefill_chunk_cold = 4; // forces 4 chunks for 15-token prompt (4 + 4 + 4 + 3)
    cfg.prefill_chunk_mixed = 4;

    let (core, drafter) = make_spy_core(4);
    let mut sched = Scheduler::new(core, Some(drafter), cfg, None).expect("sched");

    let prompt: Vec<u32> = (10..25).collect(); // 15 tokens
    let stream = sched
        .submit(SubmitRequest::new(
            prompt.clone(),
            SamplingParams {
                max_tokens: 1,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit");
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let (toks, _, _) = collect_stream(stream);
    assert_eq!(toks.len(), 1);
    assert_eq!(
        ABSORBED_TOKENS.load(Ordering::Acquire),
        prompt.len(),
        "every prefill chunk (including PREFILL_NO_LOGITS) must be absorbed by the drafter"
    );
}

#[test]
fn b6_scheduler_disables_speculation_on_prefix_hit_when_drafter_lacks_clone_slot() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_spies();
    STRIP_CLONE_FLAG.store(true, Ordering::Release);

    let mut cfg = base_engine_cfg(4, 128);
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_speculation = true;
    let (core, drafter) = make_spy_core(4);
    assert_eq!(
        drafter.desc().drafter_flags & LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
        0
    );
    let mut sched = Scheduler::new(core, Some(drafter), cfg, None).expect("sched");

    let prompt: Vec<u32> = (50..74).collect();
    // Cold request populates prefix cache.
    let s1 = sched
        .submit(SubmitRequest::new(
            prompt.clone(),
            SamplingParams {
                max_tokens: 6,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit 1");
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let (toks1, _, _) = collect_stream(s1);

    // Prefix-cached request must reset drafter slot and NOT call draft_propose.
    PROPOSE_CALLS.store(0, Ordering::Release);
    RESET_CALLS.store(0, Ordering::Release);
    let s2 = sched
        .submit(SubmitRequest::new(
            prompt,
            SamplingParams {
                max_tokens: 6,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit 2");
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let (toks2, _, _) = collect_stream(s2);
    assert_eq!(toks2, toks1);
    assert!(RESET_CALLS.load(Ordering::Acquire) >= 1);
    assert_eq!(
        PROPOSE_CALLS.load(Ordering::Acquire),
        0,
        "external-drafter speculation must be disabled on prefix-hit slot without SUPPORTS_CLONE_SLOT"
    );
}

#[test]
fn s1_batched_final_prefill_respects_max_step_tokens_and_s3_clamps_draft_width() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_spies();

    // max_batch_slots = 4, max_draft_width = 7 -> max_step_tokens = 32;
    // submit 4 prompts of 12 tokens each (total 48 > 32) so final prefill must split across ticks.
    let mut cfg = base_engine_cfg(4, 128);
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_speculation = true;
    cfg.prefill_chunk_cold = 12;
    cfg.prefill_chunk_mixed = 12;
    let metrics = Arc::new(MetricsRegistry::new());
    let (core, drafter) = make_spy_core(7);
    let mut sched =
        Scheduler::new(core, Some(drafter), cfg, Some(Arc::clone(&metrics))).expect("sched");

    // S1: 4 concurrent 12-token prompts (48 tokens total > max_step_tokens=32).
    // S3: max_tokens=3 < max_draft_width=7 exercises draft-width clamping & VL3 calibration bounds.
    let mut streams = Vec::new();
    for i in 0..4u32 {
        let p: Vec<u32> = (0..12).map(|k| 100 + i * 20 + k).collect();
        streams.push(
            sched
                .submit(SubmitRequest::new(
                    p,
                    SamplingParams {
                        max_tokens: 3,
                        ignore_eos: true,
                        ..Default::default()
                    },
                ))
                .expect("submit"),
        );
    }
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    for s in streams {
        let (toks, reason, err) = collect_stream(s);
        assert!(err.is_none());
        assert_eq!(reason, Some(FinishReason::Length));
        assert_eq!(toks.len(), 3);
    }
    assert!(
        MAX_STEP_TOKENS_SEEN.load(Ordering::Acquire) <= 32,
        "batched final prefill exceeded max_step_tokens=32: saw {}",
        MAX_STEP_TOKENS_SEEN.load(Ordering::Acquire)
    );
    let drafted = metrics
        .speculative_draft_tokens_total
        .load(Ordering::Relaxed);
    let accepted = metrics
        .speculative_draft_accepted_total
        .load(Ordering::Relaxed);
    assert!(accepted <= drafted);
}

#[test]
fn s6_reload_drops_old_core_before_loading_replacement_and_s8_teacher_force_pos0_prefill() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_spies();
    let lib = CoreLibrary::from_static_vtable(spy_vtable()).expect("spy lib");

    let mut cfg = base_engine_cfg(4, 128);
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_speculation = false;
    let metrics = Arc::new(MetricsRegistry::new());
    let engine = EngineHandle::spawn(
        Arc::clone(&lib),
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 128,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        cfg,
        metrics,
    )
    .expect("spawn");

    // S8: teacher_force in Decode mode must use LMF_STEP_PREFILL at pos == 0 and LMF_STEP_DECODE after.
    if let Ok(mut g) = RECORDED_MODES.lock() {
        g.clear();
    }
    let tf = engine
        .teacher_force(TeacherForceRequest {
            token_ids: vec![11, 22, 33, 44],
            mode: TeacherForceMode::Decode,
            top_k: 8,
        })
        .expect("teacher_force");
    assert_eq!(tf.rows, 4);
    let modes = RECORDED_MODES.lock().unwrap().clone();
    assert_eq!(
        modes,
        vec![
            LMF_STEP_PREFILL,
            LMF_STEP_DECODE,
            LMF_STEP_DECODE,
            LMF_STEP_DECODE
        ],
        "teacher_force(Decode) must use LMF_STEP_PREFILL at pos 0 and LMF_STEP_DECODE for pos > 0"
    );

    // S6: hot-reload must drop old CoreHandle BEFORE creating replacement (peak live cores == 1).
    engine
        .reload(ReloadConfig {
            library: Some(Arc::clone(&lib)),
            model_dir: Some("mock/weights".to_string()),
            ..Default::default()
        })
        .expect("reload");
    assert_eq!(
        MAX_CONCURRENT_CORES.load(Ordering::Acquire),
        1,
        "reload must destroy old core before creating new core (no 2x VRAM overlap)"
    );

    engine.shutdown().expect("shutdown");
    assert_eq!(LIVE_CORES.load(Ordering::Acquire), 0);
}
