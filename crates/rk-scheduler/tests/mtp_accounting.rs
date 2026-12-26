//! Unit tests for native in-model MTP tail fallback (`remaining <= max_draft_width`)
//! and honest speculative draft-token accounting (`max_draft_width` upper bound).

use rk_abi::{
    CoreCreateConfig, CoreLibrary, LMF_OK, LMF_STEP_DECODE, LMF_STEP_FLAG_USE_MTP,
    LMF_STEP_PREFILL, LmfCore, LmfCoreVtableV1, LmfStatus, LmfStepInput, LmfStepOutput,
    LmfStepTelemetry, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    EngineConfig, EngineHandle, FinishReason, SamplingParams, SchedulerConfig, SpecMode,
    SubmitRequest,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MOCK_DRAFT_WIDTH: u64 = 14;

fn leak_vtable(vt: LmfCoreVtableV1) -> Arc<CoreLibrary> {
    let static_ref: &'static LmfCoreVtableV1 = Box::leak(Box::new(vt));
    CoreLibrary::from_static_vtable(static_ref).expect("valid vtable")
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
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let inp = unsafe { &*input };
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st != LMF_OK || inp.num_slots == 0 {
            return st;
        }
        let pos = u64::from(unsafe { *inp.pos_offsets });
        let rc = u64::from(unsafe { *inp.row_counts });
        if inp.mode == LMF_STEP_PREFILL {
            EXPECTED_POS.store(pos + rc, Ordering::Relaxed);
        } else if inp.mode == LMF_STEP_DECODE {
            let expected = EXPECTED_POS.load(Ordering::Relaxed);
            if pos != expected {
                TAIL_DESYNC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
            if (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 {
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
    let plain_lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("static");
    let plain_engine = spawn_mtp_engine(plain_lib, SpecMode::Off);

    let prompt = vec![10u32, 20, 30, 40, 50];

    // Case 1: max_tokens <= max_draft_width + 1 (prefill emits 1 token, leaving remaining <= 14).
    // Scheduler must fall back to plain DECODE for every decode step (zero USE_MTP calls).
    for max_tokens in [5u32, 14, 15] {
        TAIL_MTP_STEPS.store(0, Ordering::Relaxed);
        TAIL_PLAIN_DECODE_STEPS.store(0, Ordering::Relaxed);
        TAIL_DESYNC_COUNT.store(0, Ordering::Relaxed);

        let mtp_res = mtp_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                SamplingParams {
                    max_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                },
            ))
            .expect("submit mtp")
            .collect()
            .expect("collect mtp");
        let plain_res = plain_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                SamplingParams {
                    max_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                },
            ))
            .expect("submit plain")
            .collect()
            .expect("collect plain");

        assert_eq!(mtp_res.reason, FinishReason::Length);
        assert_eq!(mtp_res.tokens, plain_res.tokens);
        assert_eq!(
            TAIL_MTP_STEPS.load(Ordering::Relaxed),
            0,
            "max_tokens={max_tokens}: remaining <= max_draft_width must fall back to plain decode"
        );
        assert_eq!(
            TAIL_PLAIN_DECODE_STEPS.load(Ordering::Relaxed),
            u64::from(max_tokens - 1)
        );
        assert_eq!(
            TAIL_DESYNC_COUNT.load(Ordering::Relaxed),
            0,
            "max_tokens={max_tokens}: slot pos drifted from core seq_len"
        );
    }

    // Case 2: max_tokens > max_draft_width + 1 exercises MTP on early steps and plain DECODE on
    // the tail (remaining <= max_draft_width), maintaining zero overshoot and exact parity.
    for max_tokens in [16u32, 21, 32] {
        TAIL_MTP_STEPS.store(0, Ordering::Relaxed);
        TAIL_PLAIN_DECODE_STEPS.store(0, Ordering::Relaxed);
        TAIL_DESYNC_COUNT.store(0, Ordering::Relaxed);

        let mtp_res = mtp_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                SamplingParams {
                    max_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                },
            ))
            .expect("submit mtp")
            .collect()
            .expect("collect mtp");
        let plain_res = plain_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                SamplingParams {
                    max_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                },
            ))
            .expect("submit plain")
            .collect()
            .expect("collect plain");

        assert_eq!(mtp_res.reason, FinishReason::Length);
        assert_eq!(mtp_res.tokens, plain_res.tokens);
        assert!(
            TAIL_MTP_STEPS.load(Ordering::Relaxed) > 0,
            "max_tokens={max_tokens}: expected early steps to use MTP"
        );
        assert!(
            TAIL_PLAIN_DECODE_STEPS.load(Ordering::Relaxed) > 0,
            "max_tokens={max_tokens}: expected tail steps to fall back to plain DECODE"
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
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let inp = unsafe { &*input };
        let st = unsafe { base_step(core, input, output, opt_tel) };
        if st == LMF_OK && inp.mode == LMF_STEP_DECODE && (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 {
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
            SamplingParams {
                max_tokens: 40,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit")
        .collect()
        .expect("collect");
    assert_eq!(res.tokens.len(), 40);

    let mtp_steps = STANDARD_MTP_STEPS.load(Ordering::Relaxed);
    let expected_bonus = STANDARD_MTP_BONUS.load(Ordering::Relaxed);
    let drafted = engine
        .metrics()
        .speculative_draft_tokens_total
        .load(Ordering::Relaxed);
    let accepted = engine
        .metrics()
        .speculative_draft_accepted_total
        .load(Ordering::Relaxed);
    assert!(mtp_steps > 0, "expected MTP steps > 0");
    assert!(expected_bonus > 0, "expected at least one MTP bonus token");
    assert_eq!(
        drafted,
        mtp_steps * MOCK_DRAFT_WIDTH,
        "proposed draft tokens must count max_draft_width per MTP step"
    );
    assert_eq!(
        accepted, expected_bonus,
        "accepted bonus tokens must match exact bonus count emitted by core"
    );
    assert!(
        accepted < drafted,
        "partial MTP acceptance must not report fake 100% ({accepted}/{drafted})"
    );
    engine.shutdown().expect("shutdown");

    // 2. Zero-bonus MTP core (accepted_count = 1, bonus = 0): drafted must still reflect
    // max_draft_width per MTP step so 0% acceptance is recorded honestly instead of omitted.
    static ZERO_BONUS_MTP_STEPS: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn zero_bonus_mtp_step(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let base_step = rk_mock_core::vtable().step.unwrap();
        let inp = unsafe { &*input };
        if inp.mode == LMF_STEP_DECODE && (inp.flags & LMF_STEP_FLAG_USE_MTP) != 0 {
            ZERO_BONUS_MTP_STEPS.fetch_add(1, Ordering::Relaxed);
            // Strip USE_MTP so core advances by 1 token (0 bonus), then report accepted_counts[0]=1.
            let mut plain_in = *inp;
            plain_in.flags &= !LMF_STEP_FLAG_USE_MTP;
            let st = unsafe { base_step(core, &plain_in, output, opt_tel) };
            if st == LMF_OK {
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
            SamplingParams {
                max_tokens: 24,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit zero-bonus")
        .collect()
        .expect("collect zero-bonus");
    assert_eq!(res_zero.tokens.len(), 24);

    let zero_steps = ZERO_BONUS_MTP_STEPS.load(Ordering::Relaxed);
    let zero_drafted = zero_engine
        .metrics()
        .speculative_draft_tokens_total
        .load(Ordering::Relaxed);
    let zero_accepted = zero_engine
        .metrics()
        .speculative_draft_accepted_total
        .load(Ordering::Relaxed);
    assert!(zero_steps > 0, "expected zero-bonus MTP steps > 0");
    assert_eq!(zero_drafted, zero_steps * MOCK_DRAFT_WIDTH);
    assert_eq!(zero_accepted, 0);
    zero_engine.shutdown().expect("shutdown zero-bonus");
}
