//! Unit tests for native in-model MTP tail handling (`remaining > 1` keeps MTP active,
//! plain decode fallback only at `remaining == 1`) and honest speculative draft-token accounting.

use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_OK, SF_STEP_DECODE, SF_STEP_FLAG_USE_MTP, SF_STEP_PREFILL,
    SfCore, SfCoreVtableV1, SfModelDesc, SfStatus, SfStepInput, SfStepOutput, SfStepTelemetry,
    WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    DrafterLoadConfig, EngineConfig, EngineHandle, FinishReason, SamplingParams, SchedulerConfig,
    SpecMode, SubmitRequest,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MOCK_DRAFT_WIDTH: u64 = 14;

fn greedy_params(max_tokens: u32, ignore_eos: bool) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        seed: None,
        ignore_eos,
    }
}

fn leak_vtable(vt: SfCoreVtableV1) -> Arc<CoreLibrary> {
    let static_ref: &'static SfCoreVtableV1 = Box::leak(Box::new(vt));
    unsafe { CoreLibrary::from_static(static_ref) }.expect("valid vtable")
}

fn spawn_mtp_engine(lib: Arc<CoreLibrary>, spec_mode: SpecMode) -> EngineHandle {
    let scheduler = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 8 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut cfg = EngineConfig::from_scheduler(scheduler);
    cfg.enable_speculation = !matches!(spec_mode, SpecMode::Off);
    cfg.spec_mode = spec_mode;
    cfg.enable_prefix_cache = false;
    cfg.enable_copy_draft = false;

    EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 1024,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        cfg,
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine")
}

#[test]
fn native_mtp_falls_back_to_plain_decode_near_max_tokens_without_state_desync() {
    static TAIL_MTP_STEPS: AtomicU64 = AtomicU64::new(0);
    static TAIL_PLAIN_DECODE_STEPS: AtomicU64 = AtomicU64::new(0);
    static TAIL_DESYNC_COUNT: AtomicU64 = AtomicU64::new(0);
    static EXPECTED_POS: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn tracking_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let inp = unsafe { &*input };
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st != SF_OK || inp.num_slots == 0 {
            return st;
        }
        let pos = u64::from(unsafe { *inp.pos_offsets });
        let rc = u64::from(unsafe { *inp.row_counts });
        if inp.mode == SF_STEP_PREFILL {
            EXPECTED_POS.store(pos + rc, Ordering::Relaxed);
        } else if inp.mode == SF_STEP_DECODE {
            let expected = EXPECTED_POS.load(Ordering::Relaxed);
            if pos != expected {
                TAIL_DESYNC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
            if (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 {
                TAIL_MTP_STEPS.fetch_add(1, Ordering::Relaxed);
                let out = unsafe { &*output };
                let accepted = if !out.out_accepted_counts.is_null() {
                    u64::from(unsafe { *out.out_accepted_counts })
                } else {
                    1
                };
                EXPECTED_POS.store(pos + accepted, Ordering::Relaxed);
            } else {
                TAIL_PLAIN_DECODE_STEPS.fetch_add(1, Ordering::Relaxed);
                EXPECTED_POS.store(pos + rc, Ordering::Relaxed);
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(tracking_step);
    let lib = leak_vtable(vt);
    let mtp_engine = spawn_mtp_engine(lib, SpecMode::Mtp);
    let plain_lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let plain_engine = spawn_mtp_engine(plain_lib, SpecMode::Off);

    let prompt = vec![10u32, 20, 30, 40, 50];

    // Case 1: max_tokens == 2 (prefill emits 1 token, leaving remaining == 1).
    // Scheduler falls back to plain DECODE when only 1 token remains (zero USE_MTP calls).
    {
        TAIL_MTP_STEPS.store(0, Ordering::Relaxed);
        TAIL_PLAIN_DECODE_STEPS.store(0, Ordering::Relaxed);
        TAIL_DESYNC_COUNT.store(0, Ordering::Relaxed);

        let mtp_res = mtp_engine
            .submit(SubmitRequest::new(prompt.clone(), greedy_params(2, true)))
            .expect("submit mtp")
            .collect()
            .expect("collect mtp");
        let plain_res = plain_engine
            .submit(SubmitRequest::new(prompt.clone(), greedy_params(2, true)))
            .expect("submit plain")
            .collect()
            .expect("collect plain");

        assert_eq!(mtp_res.reason, FinishReason::Length);
        assert_eq!(mtp_res.tokens, plain_res.tokens);
        assert_eq!(
            TAIL_MTP_STEPS.load(Ordering::Relaxed),
            0,
            "max_tokens=2 (remaining == 1) must fall back to plain decode"
        );
        assert_eq!(TAIL_PLAIN_DECODE_STEPS.load(Ordering::Relaxed), 1);
        assert_eq!(TAIL_DESYNC_COUNT.load(Ordering::Relaxed), 0);
    }

    // Case 2: 1 < remaining <= max_draft_width keeps MTP active, clamps emission to max_tokens,
    // and finishes cleanly without slot/core state desync or overshoot.
    for max_tokens in [3u32, 5, 14, 15] {
        TAIL_MTP_STEPS.store(0, Ordering::Relaxed);
        TAIL_PLAIN_DECODE_STEPS.store(0, Ordering::Relaxed);
        TAIL_DESYNC_COUNT.store(0, Ordering::Relaxed);

        let mtp_res = mtp_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                greedy_params(max_tokens, true),
            ))
            .expect("submit mtp")
            .collect()
            .expect("collect mtp");
        let plain_res = plain_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                greedy_params(max_tokens, true),
            ))
            .expect("submit plain")
            .collect()
            .expect("collect plain");

        assert_eq!(mtp_res.reason, FinishReason::Length);
        assert_eq!(mtp_res.tokens.len(), max_tokens as usize);
        assert_eq!(mtp_res.tokens, plain_res.tokens);
        assert!(
            TAIL_MTP_STEPS.load(Ordering::Relaxed) > 0,
            "max_tokens={max_tokens}: remaining > 1 must stay on MTP"
        );
        assert!(mtp_res.mtp_bonus_emitted >= mtp_res.mtp_bonus_delivered);
        assert_eq!(
            TAIL_DESYNC_COUNT.load(Ordering::Relaxed),
            0,
            "max_tokens={max_tokens}: slot pos drifted from core seq_len"
        );
    }

    // Case 3: max_tokens > max_draft_width + 1 stays on MTP throughout (falling back to plain
    // decode only if a final 1-token remainder occurs), maintaining zero overshoot and parity.
    for max_tokens in [16u32, 21, 32] {
        TAIL_MTP_STEPS.store(0, Ordering::Relaxed);
        TAIL_PLAIN_DECODE_STEPS.store(0, Ordering::Relaxed);
        TAIL_DESYNC_COUNT.store(0, Ordering::Relaxed);

        let mtp_res = mtp_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                greedy_params(max_tokens, true),
            ))
            .expect("submit mtp")
            .collect()
            .expect("collect mtp");
        let plain_res = plain_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                greedy_params(max_tokens, true),
            ))
            .expect("submit plain")
            .collect()
            .expect("collect plain");

        assert_eq!(mtp_res.reason, FinishReason::Length);
        assert_eq!(mtp_res.tokens.len(), max_tokens as usize);
        assert_eq!(mtp_res.tokens, plain_res.tokens);
        assert!(
            TAIL_MTP_STEPS.load(Ordering::Relaxed) > 0,
            "max_tokens={max_tokens}: expected MTP steps"
        );
        assert!(
            TAIL_PLAIN_DECODE_STEPS.load(Ordering::Relaxed) <= 1,
            "max_tokens={max_tokens}: plain decode fallback should only occur for remaining == 1"
        );
        assert_eq!(
            TAIL_DESYNC_COUNT.load(Ordering::Relaxed),
            0,
            "max_tokens={max_tokens}: slot pos drifted from core seq_len"
        );
    }

    mtp_engine.shutdown().expect("shutdown mtp");
    plain_engine.shutdown().expect("shutdown plain");
}

#[test]
fn native_mtp_records_honest_proposed_upper_bound_not_fake_100_percent() {
    // 1. Standard mock core (max_draft_width=14, emits variable 0..=3 bonus tokens per MTP step).
    static STANDARD_MTP_STEPS: AtomicU64 = AtomicU64::new(0);
    static STANDARD_MTP_BONUS: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn count_mtp_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let inp = unsafe { &*input };
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == SF_OK && inp.mode == SF_STEP_DECODE && (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 {
            STANDARD_MTP_STEPS.fetch_add(1, Ordering::Relaxed);
            let out = unsafe { &*output };
            if !out.out_accepted_counts.is_null() {
                let emitted = u64::from(unsafe { *out.out_accepted_counts });
                STANDARD_MTP_BONUS.fetch_add(emitted.saturating_sub(1), Ordering::Relaxed);
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(count_mtp_step);
    let engine = spawn_mtp_engine(leak_vtable(vt), SpecMode::Mtp);

    let res = engine
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            greedy_params(40, true),
        ))
        .expect("submit")
        .collect()
        .expect("collect");
    assert_eq!(res.tokens.len(), 40);

    let mtp_steps = STANDARD_MTP_STEPS.load(Ordering::Relaxed);
    let expected_bonus = STANDARD_MTP_BONUS.load(Ordering::Relaxed);
    let m = engine.metrics();
    assert_eq!(
        m.speculative_draft_tokens_total.load(Ordering::Relaxed),
        0,
        "native MTP must not increment measured speculative_draft_tokens_total"
    );
    assert_eq!(
        m.speculative_draft_accepted_total.load(Ordering::Relaxed),
        0,
        "native MTP must not increment measured speculative_draft_accepted_total"
    );
    assert_eq!(
        m.measured_draft_acceptance_rate(),
        None,
        "native MTP alone has no measured draft proposal denominator"
    );
    assert!(mtp_steps > 0, "expected MTP steps > 0");
    assert!(expected_bonus > 0, "expected at least one MTP bonus token");
    assert_eq!(
        m.speculative_mtp_steps_total.load(Ordering::Relaxed),
        mtp_steps
    );
    assert_eq!(
        m.speculative_mtp_capacity_tokens_total
            .load(Ordering::Relaxed),
        mtp_steps * MOCK_DRAFT_WIDTH,
        "MTP capacity upper bound must equal mtp_steps * max_draft_width"
    );
    assert_eq!(
        m.speculative_mtp_bonus_emitted_total
            .load(Ordering::Relaxed),
        expected_bonus,
        "MTP emitted bonus tokens must match core output"
    );
    assert_eq!(
        m.speculative_mtp_bonus_delivered_total
            .load(Ordering::Relaxed),
        res.mtp_bonus_delivered
    );
    assert!(
        res.mtp_bonus_delivered > 0 && res.mtp_bonus_delivered <= expected_bonus,
        "delivered bonus ({}) must be in 1..={expected_bonus}",
        res.mtp_bonus_delivered
    );
    assert_eq!(res.spec_drafted, 0);
    assert_eq!(res.spec_accepted, 0);
    assert_eq!(res.mtp_capacity_tokens, mtp_steps * MOCK_DRAFT_WIDTH);
    assert_eq!(res.mtp_bonus_emitted, expected_bonus);
    engine.shutdown().expect("shutdown");

    // 2. Zero-bonus MTP core (accepted_count = 1, bonus = 0): capacity & steps still record
    // while measured VERIFY_REPLAY draft counters remain 0.
    static ZERO_BONUS_MTP_STEPS: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn zero_bonus_mtp_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let inp = unsafe { &*input };
        if inp.mode == SF_STEP_DECODE && (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 {
            ZERO_BONUS_MTP_STEPS.fetch_add(1, Ordering::Relaxed);
            // Strip USE_MTP so core advances by 1 token (0 bonus), then report accepted_counts[0]=1.
            let mut plain_in = *inp;
            plain_in.flags &= !SF_STEP_FLAG_USE_MTP;
            let st = unsafe { base_step(core, &plain_in, output, opt_tel) };
            if st == SF_OK {
                let out = unsafe { &mut *output };
                if !out.out_accepted_counts.is_null() {
                    unsafe {
                        *out.out_accepted_counts = 1;
                    }
                }
            }
            return st;
        }
        unsafe { base_step(core, input, output, opt_tel) }
    }

    let mut vt_zero = *rk_mock_core::vtable();
    vt_zero.step = Some(zero_bonus_mtp_step);
    let zero_engine = spawn_mtp_engine(leak_vtable(vt_zero), SpecMode::Mtp);

    let res_zero = zero_engine
        .submit(SubmitRequest::new(
            vec![5, 6, 7, 8],
            greedy_params(24, true),
        ))
        .expect("submit zero-bonus")
        .collect()
        .expect("collect zero-bonus");
    assert_eq!(res_zero.tokens.len(), 24);

    let zero_steps = ZERO_BONUS_MTP_STEPS.load(Ordering::Relaxed);
    let zm = zero_engine.metrics();
    assert!(zero_steps > 0, "expected zero-bonus MTP steps > 0");
    assert_eq!(zm.speculative_draft_tokens_total.load(Ordering::Relaxed), 0);
    assert_eq!(zm.measured_draft_acceptance_rate(), None);
    assert_eq!(
        zm.speculative_mtp_capacity_tokens_total
            .load(Ordering::Relaxed),
        zero_steps * MOCK_DRAFT_WIDTH
    );
    assert_eq!(
        zm.speculative_mtp_bonus_emitted_total
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        zm.speculative_mtp_bonus_delivered_total
            .load(Ordering::Relaxed),
        0
    );
    zero_engine.shutdown().expect("shutdown zero-bonus");
}

#[test]
fn native_mtp_two_widths_with_identical_bonus_emit_distinct_capacity_and_no_fake_rate() {
    unsafe extern "C" fn desc_width_4(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
        let base = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base(core, out) };
        if st == SF_OK {
            unsafe {
                (*out).max_draft_width = 4;
            }
        }
        st
    }
    unsafe extern "C" fn desc_width_12(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
        let base = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base(core, out) };
        if st == SF_OK {
            unsafe {
                (*out).max_draft_width = 12;
            }
        }
        st
    }

    let mut vt4 = *rk_mock_core::vtable();
    vt4.core_describe = Some(desc_width_4);
    let mut vt12 = *rk_mock_core::vtable();
    vt12.core_describe = Some(desc_width_12);

    let eng4 = spawn_mtp_engine(leak_vtable(vt4), SpecMode::Mtp);
    let eng12 = spawn_mtp_engine(leak_vtable(vt12), SpecMode::Mtp);

    let prompt = vec![11u32, 22, 33, 44];
    let r4 = eng4
        .submit(SubmitRequest::new(prompt.clone(), greedy_params(48, true)))
        .expect("submit 4")
        .collect()
        .expect("collect 4");
    let r12 = eng12
        .submit(SubmitRequest::new(prompt, greedy_params(48, true)))
        .expect("submit 12")
        .collect()
        .expect("collect 12");

    assert_eq!(r4.tokens, r12.tokens);
    let m4 = eng4.metrics();
    let m12 = eng12.metrics();
    assert_eq!(m4.measured_draft_acceptance_rate(), None);
    assert_eq!(m12.measured_draft_acceptance_rate(), None);
    assert_eq!(m4.speculative_draft_tokens_total.load(Ordering::Relaxed), 0);
    assert_eq!(
        m12.speculative_draft_tokens_total.load(Ordering::Relaxed),
        0
    );
    let cap4 = m4
        .speculative_mtp_capacity_tokens_total
        .load(Ordering::Relaxed);
    let cap12 = m12
        .speculative_mtp_capacity_tokens_total
        .load(Ordering::Relaxed);
    let steps4 = m4.speculative_mtp_steps_total.load(Ordering::Relaxed);
    let steps12 = m12.speculative_mtp_steps_total.load(Ordering::Relaxed);
    assert_eq!(cap4, steps4 * 4);
    assert_eq!(cap12, steps12 * 12);
    assert_ne!(cap4, cap12);
    eng4.shutdown().expect("shutdown 4");
    eng12.shutdown().expect("shutdown 12");
}

#[test]
fn verify_replay_stop_token_truncation_separates_accepted_from_delivered_drafts() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let scheduler = SchedulerConfig {
        max_batch_size: 2,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 8 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut plain_cfg = EngineConfig::from_scheduler(scheduler);
    plain_cfg.enable_speculation = false;
    plain_cfg.spec_mode = SpecMode::Off;
    plain_cfg.enable_prefix_cache = false;
    let plain = EngineHandle::spawn(
        Arc::clone(&lib),
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        plain_cfg,
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn plain");

    let prompt = vec![10u32, 20, 30, 40];
    let baseline = plain
        .submit(SubmitRequest::new(prompt.clone(), greedy_params(16, true)))
        .expect("submit baseline")
        .collect()
        .expect("collect baseline");
    plain.shutdown().expect("shutdown plain");

    // Pick the 2nd generated token (index 1, emitted on first VERIFY_REPLAY step where mock
    // external drafter matches multiple consecutive drafts) as stop token so accepted > delivered.
    let stop_tok = baseline.tokens[1];

    let mut spec_cfg = EngineConfig::from_scheduler(scheduler);
    spec_cfg.enable_speculation = true;
    spec_cfg.spec_mode = SpecMode::Draft;
    spec_cfg.enable_prefix_cache = false;
    spec_cfg.enable_copy_draft = false;
    let metrics = Arc::new(MetricsRegistry::new());
    let spec = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        Some(DrafterLoadConfig {
            drafter_dir: "mock/drafter".to_string(),
            max_draft_width: 6,
            flags: 0,
        }),
        spec_cfg,
        Arc::clone(&metrics),
    )
    .expect("spawn spec");

    let mut req = SubmitRequest::new(
        prompt,
        SamplingParams {
            max_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: false,
        },
    );
    req.stop_token_ids = vec![stop_tok];
    let res = spec
        .submit(req)
        .expect("submit spec")
        .collect()
        .expect("collect spec");

    assert_eq!(res.reason, FinishReason::Stop);
    assert_eq!(res.tokens, baseline.tokens[..2]);
    let drafted = metrics
        .speculative_draft_tokens_total
        .load(Ordering::Relaxed);
    let accepted = metrics
        .speculative_draft_accepted_total
        .load(Ordering::Relaxed);
    let delivered = metrics
        .speculative_draft_delivered_total
        .load(Ordering::Relaxed);
    assert!(drafted > 0, "expected drafted > 0");
    assert!(
        accepted > delivered,
        "stop-token truncation must keep accepted ({accepted}) > delivered ({delivered})"
    );
    assert_eq!(res.spec_drafted, drafted);
    assert_eq!(res.spec_accepted, accepted);
    assert_eq!(res.spec_delivered, delivered);
    assert!(metrics.measured_draft_acceptance_rate().is_some());
    assert_eq!(
        metrics.speculative_mtp_steps_total.load(Ordering::Relaxed),
        0
    );
    spec.shutdown().expect("shutdown spec");
}
