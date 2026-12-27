//! Regression tests for P0-2: strict separation of semantic speculation limits (`0` disables
//! speculation) from scratch storage stride, and route-specific width caps (target vs drafter).

use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_CORE_CAP_IN_MODEL_MTP, SF_OK, SF_STEP_DECODE,
    SF_STEP_FLAG_USE_MTP, SF_STEP_VERIFY_REPLAY, SfCore, SfCoreVtableV1, SfDraftLoadParams,
    SfDraftProposeInput, SfDraftProposeOutput, SfDrafter, SfDrafterDesc, SfModelDesc, SfStatus,
    SfStepInput, SfStepOutput, SfStepTelemetry, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    DrafterLoadConfig, EngineConfig, EngineHandle, SamplingParams, SchedulerConfig, SpecMode,
    SubmitRequest,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

fn leak_vtable(vt: SfCoreVtableV1) -> Arc<CoreLibrary> {
    let static_ref: &'static SfCoreVtableV1 = Box::leak(Box::new(vt));
    unsafe { CoreLibrary::from_static(static_ref) }.expect("valid vtable")
}

fn spawn_engine(
    lib: Arc<CoreLibrary>,
    spec_mode: SpecMode,
    enable_copy_draft: bool,
    drafter: Option<DrafterLoadConfig>,
) -> EngineHandle {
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
    cfg.enable_copy_draft = enable_copy_draft;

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
        drafter,
        cfg,
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine")
}

fn greedy_req(prompt: Vec<u32>, max_tokens: u32) -> SubmitRequest {
    SubmitRequest::new(
        prompt,
        SamplingParams {
            temperature: 0.0,
            max_tokens,
            ignore_eos: true,
            ..Default::default()
        },
    )
}

#[test]
fn zero_target_max_draft_width_disables_all_speculation_including_copy_draft() {
    static VERIFY_CALLS: AtomicU64 = AtomicU64::new(0);
    static MTP_CALLS: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn desc_width_zero(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
        let base = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base(core, out) };
        if st == SF_OK {
            unsafe {
                (*out).max_draft_width = 0;
                (*out).core_cap_flags &= !SF_CORE_CAP_IN_MODEL_MTP;
            }
        }
        st
    }

    unsafe extern "C" fn counting_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let inp = unsafe { &*input };
        if inp.mode == SF_STEP_VERIFY_REPLAY {
            VERIFY_CALLS.fetch_add(1, Ordering::Relaxed);
        } else if inp.mode == SF_STEP_DECODE && (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 {
            MTP_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        let base = rk_mock_core::vtable().step.unwrap();
        unsafe { base(core, input, output, opt_tel) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.core_describe = Some(desc_width_zero);
    vt.step = Some(counting_step);
    let lib = leak_vtable(vt);

    // Repetitive prompt that strongly triggers CopyIndex if CopyIndex were allowed to run.
    let prompt = vec![10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40];
    let baseline = spawn_engine(
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap(),
        SpecMode::Off,
        false,
        None,
    );
    let expected = baseline
        .submit(greedy_req(prompt.clone(), 24))
        .unwrap()
        .collect()
        .unwrap();

    for mode in [SpecMode::Auto, SpecMode::Draft, SpecMode::Mtp] {
        VERIFY_CALLS.store(0, Ordering::Relaxed);
        MTP_CALLS.store(0, Ordering::Relaxed);
        let engine = spawn_engine(Arc::clone(&lib), mode, true, None);
        let got = engine
            .submit(greedy_req(prompt.clone(), 24))
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(
            got.tokens, expected.tokens,
            "greedy mismatch for mode {mode:?}"
        );
        assert_eq!(
            VERIFY_CALLS.load(Ordering::Relaxed),
            0,
            "target max_draft_width=0 must never call VERIFY_REPLAY in {mode:?}"
        );
        assert_eq!(
            MTP_CALLS.load(Ordering::Relaxed),
            0,
            "target max_draft_width=0 must never call USE_MTP in {mode:?}"
        );
        engine.shutdown().unwrap();
    }
    baseline.shutdown().unwrap();
}

#[test]
fn target_width_one_never_exceeds_two_verify_rows() {
    static MAX_VERIFY_ROW_COUNT: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn desc_width_one(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
        let base = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base(core, out) };
        if st == SF_OK {
            unsafe {
                (*out).max_draft_width = 1;
            }
        }
        st
    }

    unsafe extern "C" fn tracking_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let inp = unsafe { &*input };
        if inp.mode == SF_STEP_VERIFY_REPLAY && inp.num_slots > 0 {
            let rcs = unsafe { std::slice::from_raw_parts(inp.row_counts, inp.num_slots as usize) };
            for &rc in rcs {
                MAX_VERIFY_ROW_COUNT.fetch_max(rc, Ordering::Relaxed);
            }
        }
        let base = rk_mock_core::vtable().step.unwrap();
        unsafe { base(core, input, output, opt_tel) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.core_describe = Some(desc_width_one);
    vt.step = Some(tracking_step);
    let lib = leak_vtable(vt);

    let prompt = vec![10, 20, 30, 40, 10, 20, 30, 40];
    let baseline = spawn_engine(
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap(),
        SpecMode::Off,
        false,
        None,
    );
    let expected = baseline
        .submit(greedy_req(prompt.clone(), 20))
        .unwrap()
        .collect()
        .unwrap();

    let engine = spawn_engine(
        lib,
        SpecMode::Draft,
        true,
        Some(DrafterLoadConfig {
            drafter_dir: "mock/drafter".to_string(),
            max_draft_width: 4,
            flags: 0,
        }),
    );
    let got = engine
        .submit(greedy_req(prompt, 20))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(got.tokens, expected.tokens);
    assert!(
        MAX_VERIFY_ROW_COUNT.load(Ordering::Relaxed) <= 2,
        "target max_draft_width=1 must never submit row_count > 2, saw {}",
        MAX_VERIFY_ROW_COUNT.load(Ordering::Relaxed)
    );
    engine.shutdown().unwrap();
    baseline.shutdown().unwrap();
}

#[test]
fn explicit_mtp_uses_target_width_even_with_narrower_or_zero_width_external_drafter() {
    static MTP_STEPS: AtomicU64 = AtomicU64::new(0);
    static VERIFY_STEPS: AtomicU64 = AtomicU64::new(0);
    static MAX_MTP_EMIT: AtomicU32 = AtomicU32::new(0);
    static DRAFTER_PROPOSE_CALLS: AtomicU64 = AtomicU64::new(0);
    static DRAFTER_OVERRIDE_WIDTH: AtomicU32 = AtomicU32::new(1);

    unsafe extern "C" fn target_desc_w4(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
        let base = rk_mock_core::vtable().core_describe.unwrap();
        let st = unsafe { base(core, out) };
        if st == SF_OK {
            unsafe {
                (*out).max_draft_width = 4;
                (*out).core_cap_flags |= SF_CORE_CAP_IN_MODEL_MTP;
            }
        }
        st
    }

    unsafe extern "C" fn drafter_load_override(
        core: *mut SfCore,
        params: *const SfDraftLoadParams,
        out_drafter: *mut *mut SfDrafter,
        out_desc: *mut SfDrafterDesc,
    ) -> SfStatus {
        let base = rk_mock_core::vtable().draft_load.unwrap();
        let st = unsafe { base(core, params, out_drafter, out_desc) };
        if st == SF_OK && !out_desc.is_null() {
            let w = DRAFTER_OVERRIDE_WIDTH.load(Ordering::Relaxed);
            unsafe {
                (*out_desc).max_draft_width = w;
                (*out_desc).step1_width = w;
            }
        }
        st
    }

    unsafe extern "C" fn tracking_propose(
        core: *mut SfCore,
        drafter: *mut SfDrafter,
        input: *const SfDraftProposeInput,
        output: *mut SfDraftProposeOutput,
    ) -> SfStatus {
        DRAFTER_PROPOSE_CALLS.fetch_add(1, Ordering::Relaxed);
        let base = rk_mock_core::vtable().draft_propose.unwrap();
        unsafe { base(core, drafter, input, output) }
    }

    unsafe extern "C" fn tracking_step(
        core: *mut SfCore,
        input: *const SfStepInput,
        output: *mut SfStepOutput,
        opt_tel: *mut SfStepTelemetry,
    ) -> SfStatus {
        let inp = unsafe { &*input };
        let base = rk_mock_core::vtable().step.unwrap();
        let st = unsafe { base(core, input, output, opt_tel) };
        if st == SF_OK {
            if inp.mode == SF_STEP_VERIFY_REPLAY {
                VERIFY_STEPS.fetch_add(1, Ordering::Relaxed);
            } else if inp.mode == SF_STEP_DECODE && (inp.flags & SF_STEP_FLAG_USE_MTP) != 0 {
                MTP_STEPS.fetch_add(1, Ordering::Relaxed);
                let out = unsafe { &*output };
                if !out.out_accepted_counts.is_null() {
                    let c = unsafe { *out.out_accepted_counts };
                    MAX_MTP_EMIT.fetch_max(c, Ordering::Relaxed);
                }
            }
        }
        st
    }

    let mut vt = *rk_mock_core::vtable();
    vt.core_describe = Some(target_desc_w4);
    vt.draft_load = Some(drafter_load_override);
    vt.draft_propose = Some(tracking_propose);
    vt.step = Some(tracking_step);
    let lib = leak_vtable(vt);

    let prompt = vec![5, 15, 25, 35, 45];
    let baseline = spawn_engine(
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap(),
        SpecMode::Off,
        false,
        None,
    );
    let expected = baseline
        .submit(greedy_req(prompt.clone(), 25))
        .unwrap()
        .collect()
        .unwrap();

    // Case A: Narrower external drafter (width=1) attached, explicit SpecMode::Mtp.
    // Must use target width 4 (buffer sized for 5 tokens per slot), NOT clamped to drafter width 1.
    DRAFTER_OVERRIDE_WIDTH.store(1, Ordering::Relaxed);
    MTP_STEPS.store(0, Ordering::Relaxed);
    VERIFY_STEPS.store(0, Ordering::Relaxed);
    MAX_MTP_EMIT.store(0, Ordering::Relaxed);
    DRAFTER_PROPOSE_CALLS.store(0, Ordering::Relaxed);

    let mtp_engine = spawn_engine(
        Arc::clone(&lib),
        SpecMode::Mtp,
        false,
        Some(DrafterLoadConfig {
            drafter_dir: "mock/drafter".to_string(),
            max_draft_width: 1,
            flags: 0,
        }),
    );
    let got_mtp = mtp_engine
        .submit(greedy_req(prompt.clone(), 25))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(got_mtp.tokens, expected.tokens);
    assert!(
        MTP_STEPS.load(Ordering::Relaxed) > 0,
        "explicit Mtp must run native MTP"
    );
    assert_eq!(VERIFY_STEPS.load(Ordering::Relaxed), 0);
    assert_eq!(DRAFTER_PROPOSE_CALLS.load(Ordering::Relaxed), 0);
    mtp_engine.shutdown().unwrap();

    // Case B: External drafter declares width=0 -> Draft/Auto must fall back to plain decode with
    // zero VERIFY_REPLAY and zero draft_propose calls.
    DRAFTER_OVERRIDE_WIDTH.store(0, Ordering::Relaxed);
    for mode in [SpecMode::Draft, SpecMode::Auto] {
        VERIFY_STEPS.store(0, Ordering::Relaxed);
        DRAFTER_PROPOSE_CALLS.store(0, Ordering::Relaxed);
        let engine = spawn_engine(
            Arc::clone(&lib),
            mode,
            true,
            Some(DrafterLoadConfig {
                drafter_dir: "mock/drafter".to_string(),
                max_draft_width: 1,
                flags: 0,
            }),
        );
        let got = engine
            .submit(greedy_req(prompt.clone(), 20))
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(got.tokens, expected.tokens[..20]);
        assert_eq!(VERIFY_STEPS.load(Ordering::Relaxed), 0);
        assert_eq!(DRAFTER_PROPOSE_CALLS.load(Ordering::Relaxed), 0);
        engine.shutdown().unwrap();
    }

    baseline.shutdown().unwrap();
}
