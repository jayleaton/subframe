//! Regression tests for pre-freeze ABI fixes (Issue #50 Points 3 & 5):
//! - Point 5: `SF_CORE_CREATE_FLAG_DETERMINISTIC` and gating `SF_STEP_FLAG_DETERMINISTIC`
//!   strictly on `SF_CORE_CAP_DETERMINISTIC` in `Scheduler`.
//! - Point 3: external-drafter `draft_spill`/`draft_restore` lockstep parity and safe
//!   fallback when `SF_DRAFTER_FLAG_SUPPORTS_SPILL` is absent.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, SF_CORE_CAP_DETERMINISTIC,
    SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_DRAFTER_FLAG_SUPPORTS_SPILL, SF_ERR_INVALID_ARG,
    SF_ERR_UNSUPPORTED, SF_OK, SF_STEP_FLAG_DETERMINISTIC, SfCore, SfCoreCreateParams,
    SfCoreVtableV1, SfDraftLoadParams, SfDraftProposeInput, SfDraftProposeOutput, SfDrafter,
    SfDrafterDesc, SfModelDesc, SfStatus, SfStepInput, SfStepOutput, SfStepTelemetry,
    WeightLoadConfig,
};
use rk_kv::{KvBudget, PrefixCacheConfig};
use rk_scheduler::{
    EngineConfig, RequestStream, SamplingParams, Scheduler, SchedulerConfig, SpecMode,
    SubmitRequest, TeacherForceMode, TeacherForceRequest, TokenEvent,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

static TEST_LOCK: Mutex<()> = Mutex::new(());
static REJECT_DET_STATUS: AtomicI32 = AtomicI32::new(SF_ERR_INVALID_ARG);
static DET_FLAG_SEEN: AtomicUsize = AtomicUsize::new(0);
static LAST_CREATE_FLAGS: AtomicU32 = AtomicU32::new(0);
static STRIP_SPILL_FLAG: AtomicBool = AtomicBool::new(false);
static DRAFT_SPILL_CALLS: AtomicUsize = AtomicUsize::new(0);
static DRAFT_RESTORE_CALLS: AtomicUsize = AtomicUsize::new(0);
static DRAFT_CLONE_CALLS: AtomicUsize = AtomicUsize::new(0);
static DRAFT_PROPOSE_CALLS: AtomicUsize = AtomicUsize::new(0);
static DRAFT_ABSORB_CALLS: AtomicUsize = AtomicUsize::new(0);
static SLOT_SPILL_CALLS: AtomicUsize = AtomicUsize::new(0);
static SLOT_RESTORE_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn fast_only_describe(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
    let base = rk_mock_core::vtable().core_describe.unwrap();
    let st = unsafe { base(core, out) };
    if st == SF_OK && !out.is_null() {
        unsafe {
            (*out).core_cap_flags &= !SF_CORE_CAP_DETERMINISTIC;
        }
    }
    st
}

unsafe extern "C" fn fast_only_step(
    core: *mut SfCore,
    input: *const SfStepInput,
    output: *mut SfStepOutput,
    opt_tel: *mut SfStepTelemetry,
) -> SfStatus {
    if !input.is_null() && (unsafe { (*input).flags } & SF_STEP_FLAG_DETERMINISTIC) != 0 {
        DET_FLAG_SEEN.fetch_add(1, Ordering::AcqRel);
        return REJECT_DET_STATUS.load(Ordering::Acquire);
    }
    let base = rk_mock_core::vtable().step.unwrap();
    unsafe { base(core, input, output, opt_tel) }
}

unsafe extern "C" fn spy_core_create(
    params: *const SfCoreCreateParams,
    out_core: *mut *mut SfCore,
) -> SfStatus {
    if !params.is_null() {
        LAST_CREATE_FLAGS.store(unsafe { (*params).flags }, Ordering::Release);
    }
    let base = rk_mock_core::vtable().core_create.unwrap();
    unsafe { base(params, out_core) }
}

unsafe extern "C" fn spy_draft_load(
    core: *mut SfCore,
    params: *const SfDraftLoadParams,
    out_drafter: *mut *mut SfDrafter,
    out_desc: *mut SfDrafterDesc,
) -> SfStatus {
    let base = rk_mock_core::vtable().draft_load.unwrap();
    let st = unsafe { base(core, params, out_drafter, out_desc) };
    if st == SF_OK && !out_desc.is_null() && STRIP_SPILL_FLAG.load(Ordering::Acquire) {
        unsafe {
            (*out_desc).drafter_flags &= !SF_DRAFTER_FLAG_SUPPORTS_SPILL;
        }
    }
    st
}

unsafe extern "C" fn spy_draft_spill(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_id: u32,
) -> SfStatus {
    DRAFT_SPILL_CALLS.fetch_add(1, Ordering::AcqRel);
    if STRIP_SPILL_FLAG.load(Ordering::Acquire) {
        return SF_ERR_UNSUPPORTED;
    }
    let base = rk_mock_core::vtable().draft_spill.unwrap();
    unsafe { base(core, drafter, slot_id) }
}

unsafe extern "C" fn spy_draft_restore(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_id: u32,
) -> SfStatus {
    DRAFT_RESTORE_CALLS.fetch_add(1, Ordering::AcqRel);
    if STRIP_SPILL_FLAG.load(Ordering::Acquire) {
        return SF_ERR_UNSUPPORTED;
    }
    let base = rk_mock_core::vtable().draft_restore.unwrap();
    unsafe { base(core, drafter, slot_id) }
}

unsafe extern "C" fn spy_draft_clone_slot(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    src: u32,
    dst: u32,
    prefix: u32,
) -> SfStatus {
    DRAFT_CLONE_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable().draft_clone_slot.unwrap();
    unsafe { base(core, drafter, src, dst, prefix) }
}

unsafe extern "C" fn spy_draft_propose(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    input: *const SfDraftProposeInput,
    output: *mut SfDraftProposeOutput,
) -> SfStatus {
    DRAFT_PROPOSE_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable().draft_propose.unwrap();
    unsafe { base(core, drafter, input, output) }
}

unsafe extern "C" fn spy_draft_absorb(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_ids: *const u32,
    accepted_counts: *const u32,
    num_slots: u32,
) -> SfStatus {
    DRAFT_ABSORB_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable().draft_absorb.unwrap();
    unsafe { base(core, drafter, slot_ids, accepted_counts, num_slots) }
}

fn fast_only_vtable() -> &'static SfCoreVtableV1 {
    static VT: std::sync::OnceLock<SfCoreVtableV1> = std::sync::OnceLock::new();
    VT.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.core_create = Some(spy_core_create);
        vt.core_describe = Some(fast_only_describe);
        vt.step = Some(fast_only_step);
        vt
    })
}

unsafe extern "C" fn spy_slot_spill(core: *mut SfCore, slot_id: u32) -> SfStatus {
    SLOT_SPILL_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable().slot_spill.unwrap();
    unsafe { base(core, slot_id) }
}

unsafe extern "C" fn spy_slot_restore(core: *mut SfCore, slot_id: u32) -> SfStatus {
    SLOT_RESTORE_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable().slot_restore.unwrap();
    unsafe { base(core, slot_id) }
}

fn spill_spy_vtable() -> &'static SfCoreVtableV1 {
    static VT: std::sync::OnceLock<SfCoreVtableV1> = std::sync::OnceLock::new();
    VT.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.slot_spill = Some(spy_slot_spill);
        vt.slot_restore = Some(spy_slot_restore);
        vt.draft_load = Some(spy_draft_load);
        vt.draft_spill = Some(spy_draft_spill);
        vt.draft_restore = Some(spy_draft_restore);
        vt.draft_clone_slot = Some(spy_draft_clone_slot);
        vt.draft_propose = Some(spy_draft_propose);
        vt.draft_absorb = Some(spy_draft_absorb);
        vt
    })
}

fn reset_spill_counters() {
    SLOT_SPILL_CALLS.store(0, Ordering::Release);
    SLOT_RESTORE_CALLS.store(0, Ordering::Release);
    DRAFT_SPILL_CALLS.store(0, Ordering::Release);
    DRAFT_RESTORE_CALLS.store(0, Ordering::Release);
    DRAFT_CLONE_CALLS.store(0, Ordering::Release);
    DRAFT_PROPOSE_CALLS.store(0, Ordering::Release);
    DRAFT_ABSORB_CALLS.store(0, Ordering::Release);
}

fn collect_tokens(stream: RequestStream) -> (Vec<u32>, u64) {
    let mut out = Vec::new();
    let mut spec_drafted = 0;
    while let Ok(ev) = stream.recv() {
        match ev {
            TokenEvent::Token { token_id, .. } => out.push(token_id),
            TokenEvent::Finished {
                spec_drafted: sd, ..
            } => {
                spec_drafted = sd;
                break;
            }
            TokenEvent::Error(e) => panic!("unexpected stream error: {e}"),
        }
    }
    (out, spec_drafted)
}

fn run_one(sched: &mut Scheduler, prompt: Vec<u32>, sampling: SamplingParams) -> Vec<u32> {
    run_one_with_spec(sched, prompt, sampling).0
}

fn run_one_with_spec(
    sched: &mut Scheduler,
    prompt: Vec<u32>,
    sampling: SamplingParams,
) -> (Vec<u32>, u64) {
    let rx = sched
        .submit(SubmitRequest::new(prompt, sampling))
        .expect("submit");
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    collect_tokens(rx)
}

#[test]
fn fast_only_core_rejecting_deterministic_flag_runs_cleanly_through_scheduler() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for reject_code in [SF_ERR_INVALID_ARG, SF_ERR_UNSUPPORTED] {
        REJECT_DET_STATUS.store(reject_code, Ordering::Release);
        DET_FLAG_SEEN.store(0, Ordering::Release);

        let lib = unsafe { CoreLibrary::from_static(fast_only_vtable()) }.expect("lib");
        let mut core = CoreHandle::create(
            lib,
            &CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 128,
                flags: SF_CORE_CREATE_FLAG_DETERMINISTIC,
                ..Default::default()
            },
        )
        .expect("create with SF_CORE_CREATE_FLAG_DETERMINISTIC");
        assert_eq!(
            LAST_CREATE_FLAGS.load(Ordering::Acquire),
            SF_CORE_CREATE_FLAG_DETERMINISTIC
        );
        core.load_weights(&WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        })
        .expect("load_weights");
        let meta = core.snapshot_metadata().expect("meta");
        assert!(!meta.supports_deterministic());

        let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 128,
            kv_budget: KvBudget {
                device_bytes: 64 << 20,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        });
        cfg.burst_coalesce_window = Duration::ZERO;
        cfg.enable_prefix_cache = false;
        cfg.spec_mode = SpecMode::Auto;
        cfg.enable_speculation = true;
        cfg.prefill_chunk_cold = 4;

        let mut sched = Scheduler::new(core, None, cfg, None).expect("sched");

        // 1. Multi-chunk greedy prefill + MTP decode.
        let greedy = run_one(
            &mut sched,
            vec![10, 11, 12, 13, 14, 15],
            SamplingParams {
                max_tokens: 6,
                ignore_eos: true,
                ..Default::default()
            },
        );
        assert_eq!(greedy.len(), 6);

        // 2. Sampled prefill + decode (RETURN_TOPK).
        let sampled = run_one(
            &mut sched,
            vec![20, 21, 22, 23, 24],
            SamplingParams {
                max_tokens: 4,
                temperature: 0.7,
                top_p: 0.9,
                seed: Some(42),
                ignore_eos: true,
            },
        );
        assert_eq!(sampled.len(), 4);

        // 3. Teacher-force in both Prefill and Decode modes.
        let tf_p = sched
            .teacher_force(TeacherForceRequest {
                token_ids: vec![1, 2, 3, 4],
                mode: TeacherForceMode::Prefill,
                top_k: 4,
            })
            .expect("teacher_force prefill");
        assert_eq!(tf_p.rows, 4);
        let tf_d = sched
            .teacher_force(TeacherForceRequest {
                token_ids: vec![1, 2, 3, 4],
                mode: TeacherForceMode::Decode,
                top_k: 4,
            })
            .expect("teacher_force decode");
        assert_eq!(tf_d.rows, 4);

        // 4. Verify-replay path (SpecMode::Draft with CopyIndex n-gram).
        let lib2 = unsafe { CoreLibrary::from_static(fast_only_vtable()) }.expect("lib2");
        let mut core2 = CoreHandle::create(
            lib2,
            &CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 128,
                ..Default::default()
            },
        )
        .expect("create2");
        core2
            .load_weights(&WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            })
            .expect("load2");
        let mut cfg2 = EngineConfig::from_scheduler(SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 128,
            kv_budget: KvBudget {
                device_bytes: 64 << 20,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        });
        cfg2.burst_coalesce_window = Duration::ZERO;
        cfg2.spec_mode = SpecMode::Draft;
        cfg2.enable_speculation = true;
        let mut sched2 = Scheduler::new(core2, None, cfg2, None).expect("sched2");
        let verify_toks = run_one(
            &mut sched2,
            vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3],
            SamplingParams {
                max_tokens: 8,
                ignore_eos: true,
                ..Default::default()
            },
        );
        assert_eq!(verify_toks.len(), 8);

        assert_eq!(
            DET_FLAG_SEEN.load(Ordering::Acquire),
            0,
            "scheduler must never send SF_STEP_FLAG_DETERMINISTIC when SF_CORE_CAP_DETERMINISTIC is clear (reject_code={reject_code})"
        );
    }
}

fn build_spill_scheduler(strip_spill: bool) -> Scheduler {
    STRIP_SPILL_FLAG.store(strip_spill, Ordering::Release);
    reset_spill_counters();
    let lib = unsafe { CoreLibrary::from_static(spill_spy_vtable()) }.expect("spy lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 8,
            max_seq_len: 128,
            ..Default::default()
        },
    )
    .expect("create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    let drafter = core.load_drafter("mock/drafter", 4, 0).expect("drafter");

    // Give device budget room for only ONE 24-token prefix (24 KiB <= 32 KiB) so caching a
    // second 24-token prefix forces spilling the first to HostRam.
    let budget = KvBudget {
        device_bytes: 32 * 1024,
        host_ram_bytes: 512 * 1024,
        nvme_bytes: 0,
    };
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 128,
        kv_budget: budget,
    });
    cfg.prefix_cache_override = Some(PrefixCacheConfig {
        budget,
        kv_page_tokens: 4,
        max_cached_slots: 4,
        bytes_per_token: 1024,
        hybrid_ssm: false,
        supports_slot_cow: true,
        supports_slot_spill: true,
        min_prefix_tokens: 4,
    });
    cfg.burst_coalesce_window = Duration::ZERO;
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_speculation = true;
    cfg.enable_prefix_cache = true;
    Scheduler::new(core, Some(drafter), cfg, None).expect("sched")
}

#[test]
fn external_drafter_with_spill_restores_and_speculates_after_pressure_spill() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut sched = build_spill_scheduler(false);

    let prompt_a: Vec<u32> = (100..124).collect();
    let prompt_b: Vec<u32> = (200..224).collect();
    let greedy = SamplingParams {
        max_tokens: 6,
        ignore_eos: true,
        ..Default::default()
    };

    let cold_a = run_one(&mut sched, prompt_a.clone(), greedy);
    let _cold_b = run_one(&mut sched, prompt_b, greedy);
    assert!(
        DRAFT_SPILL_CALLS.load(Ordering::Acquire) >= 1,
        "pressure spill of prefix A must invoke draft_spill"
    );

    reset_spill_counters();
    let warm_a = run_one(&mut sched, prompt_a, greedy);
    assert_eq!(
        warm_a, cold_a,
        "restored prefix hit must match cold greedy output"
    );
    assert!(
        DRAFT_RESTORE_CALLS.load(Ordering::Acquire) >= 1,
        "restoring spilled prefix A must invoke draft_restore"
    );
    assert!(
        DRAFT_CLONE_CALLS.load(Ordering::Acquire) >= 1,
        "restored prefix A with synced drafter must clone drafter slot"
    );
    assert!(
        DRAFT_PROPOSE_CALLS.load(Ordering::Acquire) >= 1,
        "restored prefix A with SUPPORTS_SPILL must continue external-drafter speculation"
    );
}

#[test]
fn external_drafter_without_spill_reuses_target_kv_and_disables_speculation_safely() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut sched = build_spill_scheduler(true);

    let prompt_a: Vec<u32> = (300..324).collect();
    let mut prompt_a_ext = prompt_a.clone();
    prompt_a_ext.extend_from_slice(&[901, 902, 903, 904]);
    let prompt_b: Vec<u32> = (400..424).collect();
    let greedy = SamplingParams {
        max_tokens: 6,
        ignore_eos: true,
        ..Default::default()
    };

    // Cold baseline for prompt_a_ext on a fresh scheduler without prefix cache.
    let cold_a_ext = {
        let mut baseline = build_spill_scheduler(true);
        run_one(&mut baseline, prompt_a_ext.clone(), greedy)
    };
    reset_spill_counters();

    let cold_a = run_one(&mut sched, prompt_a.clone(), greedy);
    let _cold_b = run_one(&mut sched, prompt_b.clone(), greedy);
    assert!(
        SLOT_SPILL_CALLS.load(Ordering::Acquire) >= 1,
        "pressure spill of prefix A must invoke target slot_spill"
    );
    assert_eq!(
        DRAFT_SPILL_CALLS.load(Ordering::Acquire),
        0,
        "must not call draft_spill when SF_DRAFTER_FLAG_SUPPORTS_SPILL is clear"
    );

    // 1. Exact restored prefix hit: target slot_restore runs, zero draft_restore, zero stale draft_clone_slot, zero draft_propose.
    reset_spill_counters();
    let (warm_a, warm_a_drafted) = run_one_with_spec(&mut sched, prompt_a, greedy);
    assert_eq!(warm_a, cold_a);
    assert!(
        SLOT_RESTORE_CALLS.load(Ordering::Acquire) >= 1,
        "exact prefix hit must restore spilled target KV slot"
    );
    assert_eq!(
        warm_a_drafted, 0,
        "speculation must be disabled on restored hit"
    );
    assert_eq!(DRAFT_RESTORE_CALLS.load(Ordering::Acquire), 0);
    assert_eq!(DRAFT_CLONE_CALLS.load(Ordering::Acquire), 0);
    assert_eq!(DRAFT_PROPOSE_CALLS.load(Ordering::Acquire), 0);
    assert_eq!(DRAFT_ABSORB_CALLS.load(Ordering::Acquire), 0);

    // Re-spill prefix A via a new distinct prompt_c, then test partial-prefix hit (suffix prefill).
    let prompt_c: Vec<u32> = (500..524).collect();
    let _ = run_one(&mut sched, prompt_c, greedy);
    reset_spill_counters();
    let (warm_a_ext, warm_a_ext_drafted) = run_one_with_spec(&mut sched, prompt_a_ext, greedy);
    assert_eq!(
        warm_a_ext, cold_a_ext,
        "partial-prefix hit after spill without SUPPORTS_SPILL must match cold greedy output"
    );
    assert!(
        SLOT_RESTORE_CALLS.load(Ordering::Acquire) >= 1,
        "partial prefix hit must restore spilled target KV slot"
    );
    assert_eq!(
        warm_a_ext_drafted, 0,
        "speculation must remain disabled on unsynced suffix hit"
    );
    assert_eq!(DRAFT_SPILL_CALLS.load(Ordering::Acquire), 0);
    assert_eq!(DRAFT_RESTORE_CALLS.load(Ordering::Acquire), 0);
    assert_eq!(
        DRAFT_CLONE_CALLS.load(Ordering::Acquire),
        0,
        "unsynced partial-prefix hit must not clone or cache stale drafter state"
    );
    assert_eq!(
        DRAFT_ABSORB_CALLS.load(Ordering::Acquire),
        0,
        "unsynced partial-prefix hit must not absorb suffix taps into a reset drafter"
    );
    assert_eq!(DRAFT_PROPOSE_CALLS.load(Ordering::Acquire), 0);
}
