//! Integration tests proving `subframe.warmup.v1` lifecycle across single-rank,
//! hot-reload, failure propagation, clean-slot enforcement, and multi-rank TP=2 lockstep.

use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;
use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_ABI_VERSION, SF_COMM_PCIE_P2P,
    SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_ERR_BACKEND, SF_EXT_WARMUP_V1, SF_OK,
    SF_WARMUP_FLAG_DETERMINISTIC, SfCore, SfDrafter, SfExtensionHeader, SfStatus, SfWarmupExtV1,
    SfWarmupParamsV1, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    CoordinatorRendezvous, DrafterLoadConfig, EngineConfig, EngineHandle, FollowerConfig,
    ReloadConfig, SamplingParams, SchedulerConfig, SpecMode, SubmitRequest, run_follower,
};
use rk_telemetry::MetricsRegistry;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

static TEST_LOCK: Mutex<()> = Mutex::new(());
static INTERCEPT_WARMUP_CALLS: AtomicU32 = AtomicU32::new(0);
static INTERCEPT_SEEN_DRAFTER: AtomicU32 = AtomicU32::new(0);
static INTERCEPT_SEEN_FLAGS: AtomicU32 = AtomicU32::new(0);
static INTERCEPT_RETURN_STATUS: AtomicI32 = AtomicI32::new(SF_OK);
static INTERCEPT_LEAK_SLOT: AtomicU32 = AtomicU32::new(0);
static INTERCEPT_FAIL_ON_CALL: AtomicU32 = AtomicU32::new(0);
static INTERCEPT_BARRIER: OnceLock<Mutex<Option<Arc<Barrier>>>> = OnceLock::new();

fn reset_intercepts() {
    INTERCEPT_WARMUP_CALLS.store(0, Ordering::SeqCst);
    INTERCEPT_SEEN_DRAFTER.store(0, Ordering::SeqCst);
    INTERCEPT_SEEN_FLAGS.store(0, Ordering::SeqCst);
    INTERCEPT_RETURN_STATUS.store(SF_OK, Ordering::SeqCst);
    INTERCEPT_LEAK_SLOT.store(0, Ordering::SeqCst);
    INTERCEPT_FAIL_ON_CALL.store(0, Ordering::SeqCst);
    let slot = INTERCEPT_BARRIER.get_or_init(|| Mutex::new(None));
    *slot.lock().unwrap() = None;
}

unsafe extern "C" fn intercept_core_warmup(
    core: *mut SfCore,
    opt_drafter: *mut SfDrafter,
    params: *const SfWarmupParamsV1,
) -> SfStatus {
    let call_num = INTERCEPT_WARMUP_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
    if !opt_drafter.is_null() {
        INTERCEPT_SEEN_DRAFTER.fetch_add(1, Ordering::SeqCst);
    }
    if !params.is_null() {
        INTERCEPT_SEEN_FLAGS.store(unsafe { (*params).flags }, Ordering::SeqCst);
    }
    let bar_opt = INTERCEPT_BARRIER
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(bar) = bar_opt {
        bar.wait();
    }
    let fail_on = INTERCEPT_FAIL_ON_CALL.load(Ordering::SeqCst);
    if fail_on != 0 && call_num == fail_on {
        return SF_ERR_BACKEND;
    }
    let forced = INTERCEPT_RETURN_STATUS.load(Ordering::SeqCst);
    if forced != SF_OK {
        return forced;
    }
    let base_warmup = rk_mock_core::MOCK_WARMUP_EXT_V1.core_warmup.unwrap();
    let st = unsafe { base_warmup(core, opt_drafter, params) };
    if st != SF_OK {
        return st;
    }
    if INTERCEPT_LEAK_SLOT.load(Ordering::SeqCst) != 0 {
        let mut leaked_slot = 0u32;
        let alloc = rk_mock_core::vtable().slot_alloc.unwrap();
        let _ = unsafe { alloc(core, &mut leaked_slot) };
    }
    SF_OK
}

static INTERCEPT_WARMUP_EXT: SfWarmupExtV1 = SfWarmupExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfWarmupExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    core_warmup: Some(intercept_core_warmup),
};

unsafe extern "C" fn intercept_query_extension(ext_id: *const c_char) -> *const c_void {
    if !ext_id.is_null()
        && let Ok(name) = unsafe { CStr::from_ptr(ext_id) }.to_str()
        && name == SF_EXT_WARMUP_V1
    {
        return core::ptr::from_ref(&INTERCEPT_WARMUP_EXT).cast::<c_void>();
    }
    unsafe { rk_mock_core::sf_core_query_extension_v1(ext_id) }
}

fn intercept_lib() -> Arc<CoreLibrary> {
    unsafe {
        CoreLibrary::from_static_with_extensions(
            rk_mock_core::vtable(),
            Some(intercept_query_extension),
        )
    }
    .expect("load intercept mock lib")
}

fn weight_cfg(dir: &str) -> WeightLoadConfig {
    WeightLoadConfig {
        model_dir: dir.to_string(),
        ..Default::default()
    }
}

fn drafter_cfg(dir: &str, width: u32) -> DrafterLoadConfig {
    DrafterLoadConfig {
        drafter_dir: dir.to_string(),
        max_draft_width: width,
        flags: 0,
    }
}

fn engine_cfg(enable_warmup: bool) -> EngineConfig {
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 512,
        kv_budget: KvBudget {
            device_bytes: 64 << 20,
            host_ram_bytes: 64 << 20,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_warmup = enable_warmup;
    cfg
}

#[test]
fn single_rank_warmup_runs_before_ready_on_startup_and_reload() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_intercepts();

    let lib = intercept_lib();
    let create_cfg = CoreCreateConfig {
        max_batch_slots: 4,
        max_seq_len: 512,
        flags: SF_CORE_CREATE_FLAG_DETERMINISTIC,
        ..Default::default()
    };
    let engine = EngineHandle::spawn(
        lib,
        create_cfg,
        weight_cfg("mock/model"),
        Some(drafter_cfg("mock/drafter", 4)),
        engine_cfg(true),
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn with warmup");

    assert_eq!(INTERCEPT_WARMUP_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(INTERCEPT_SEEN_DRAFTER.load(Ordering::SeqCst), 1);
    assert_eq!(
        INTERCEPT_SEEN_FLAGS.load(Ordering::SeqCst),
        SF_WARMUP_FLAG_DETERMINISTIC
    );
    let meta = engine.metadata();
    assert!(meta.supports_warmup());
    assert!(meta.capabilities_json.contains("\"warmup_calls\":1"));
    assert!(
        meta.capabilities_json
            .contains("\"warmup_had_drafter\":true")
    );
    assert_eq!(meta.max_verify_tokens(), Some(4 * 15));

    // Hot-reload must also run core_warmup before returning Ready metadata.
    let reloaded = engine
        .reload(ReloadConfig {
            model_dir: Some("mock/model-v2".to_string()),
            ..Default::default()
        })
        .expect("reload with warmup");
    assert_eq!(INTERCEPT_WARMUP_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(INTERCEPT_SEEN_DRAFTER.load(Ordering::SeqCst), 2);
    assert!(reloaded.capabilities_json.contains("\"warmup_calls\":1"));

    // Serve a real request after warmup+reload to confirm clean slot pool.
    let req = SubmitRequest::new(
        vec![10, 20, 30],
        SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: true,
        },
    );
    let stream = engine.submit(req).expect("submit");
    let completed = stream.collect().expect("collect");
    assert_eq!(completed.tokens.len(), 4);
    engine.shutdown().expect("shutdown");
}

#[test]
fn single_rank_warmup_can_be_disabled_and_failures_abort_startup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_intercepts();

    // Disabled warmup skips core_warmup cleanly.
    let engine = EngineHandle::spawn(
        intercept_lib(),
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 512,
            ..Default::default()
        },
        weight_cfg("mock/model"),
        None,
        engine_cfg(false),
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn with warmup disabled");
    assert_eq!(INTERCEPT_WARMUP_CALLS.load(Ordering::SeqCst), 0);
    assert!(
        engine
            .metadata()
            .capabilities_json
            .contains("\"warmup_calls\":0")
    );
    engine.shutdown().expect("shutdown");

    // Non-OK status from core_warmup aborts startup cleanly (never Ready).
    reset_intercepts();
    INTERCEPT_RETURN_STATUS.store(SF_ERR_BACKEND, Ordering::SeqCst);
    let err = EngineHandle::spawn(
        intercept_lib(),
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 512,
            ..Default::default()
        },
        weight_cfg("mock/model"),
        None,
        engine_cfg(true),
        Arc::new(MetricsRegistry::new()),
    )
    .err()
    .expect("warmup failure must abort startup");
    assert!(
        matches!(
            err,
            rk_scheduler::EngineError::Abi(rk_abi::AbiError::Status {
                code: rk_abi::StatusCode::Backend,
                ..
            })
        ),
        "unexpected error: {err}"
    );

    // Leaking an active slot during warmup violates clean-slot invariant and aborts startup.
    reset_intercepts();
    INTERCEPT_LEAK_SLOT.store(1, Ordering::SeqCst);
    let leak_err = EngineHandle::spawn(
        intercept_lib(),
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 512,
            ..Default::default()
        },
        weight_cfg("mock/model"),
        None,
        engine_cfg(true),
        Arc::new(MetricsRegistry::new()),
    )
    .err()
    .expect("leaked warmup slot must abort startup");
    assert!(leak_err.to_string().contains("clean-slot invariant"));
}

#[test]
fn distributed_tp2_runs_warmup_in_lockstep_across_ranks_before_ready() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_intercepts();

    // A 2-party barrier inside core_warmup proves Rank 0 and Rank 1 execute warmup
    // concurrently in lockstep BEFORE Ready (if serialized, this would deadlock).
    *INTERCEPT_BARRIER
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap() = Some(Arc::new(Barrier::new(2)));

    let r0_topo = TopologyConfig::from_dims(
        2,
        1,
        1,
        0,
        SF_COMM_PCIE_P2P,
        Some("127.0.0.1".to_string()),
        0,
    )
    .expect("topo r0");
    let rdv = CoordinatorRendezvous::bind(r0_topo, None, Duration::from_secs(10))
        .expect("bind rendezvous");
    let addr = rdv.local_addr().to_string();
    let port = u32::from(rdv.local_addr().port());
    let resolved_r0 = rdv.topology().clone();

    let r1_topo = TopologyConfig::from_dims(
        2,
        1,
        1,
        1,
        SF_COMM_PCIE_P2P,
        Some("127.0.0.1".to_string()),
        port,
    )
    .expect("topo r1");

    let follower_handle = thread::spawn(move || {
        let mut fcfg = FollowerConfig::new(
            intercept_lib(),
            CoreCreateConfig {
                device_index: 1,
                max_batch_slots: 4,
                max_seq_len: 512,
                topology: Some(r1_topo),
                ..Default::default()
            },
            weight_cfg("mock/model"),
            addr,
        );
        fcfg.drafter_cfg = Some(drafter_cfg("mock/drafter", 4));
        run_follower(fcfg)
    });

    let engine = EngineHandle::spawn_distributed(
        intercept_lib(),
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 512,
            topology: Some(resolved_r0),
            ..Default::default()
        },
        weight_cfg("mock/model"),
        Some(drafter_cfg("mock/drafter", 4)),
        engine_cfg(true),
        Arc::new(MetricsRegistry::new()),
        rdv,
    )
    .expect("spawn distributed TP2 with lockstep warmup");

    assert_eq!(INTERCEPT_WARMUP_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(INTERCEPT_SEEN_DRAFTER.load(Ordering::SeqCst), 2);

    // Distributed hot-reload also executes core_warmup in lockstep across both ranks.
    engine
        .reload(ReloadConfig {
            model_dir: Some("mock/model-v2".to_string()),
            ..Default::default()
        })
        .expect("distributed reload with lockstep warmup");
    assert_eq!(INTERCEPT_WARMUP_CALLS.load(Ordering::SeqCst), 4);
    assert_eq!(INTERCEPT_SEEN_DRAFTER.load(Ordering::SeqCst), 4);

    engine.shutdown().expect("shutdown TP2");
    follower_handle
        .join()
        .expect("join follower")
        .expect("follower exit clean");
}

#[test]
fn distributed_tp2_aborts_cleanly_when_one_rank_fails_warmup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_intercepts();
    INTERCEPT_FAIL_ON_CALL.store(2, Ordering::SeqCst);

    let r0_topo = TopologyConfig::from_dims(
        2,
        1,
        1,
        0,
        SF_COMM_PCIE_P2P,
        Some("127.0.0.1".to_string()),
        0,
    )
    .expect("topo r0");
    let rdv = CoordinatorRendezvous::bind(r0_topo, None, Duration::from_secs(10))
        .expect("bind rendezvous");
    let addr = rdv.local_addr().to_string();
    let port = u32::from(rdv.local_addr().port());
    let resolved_r0 = rdv.topology().clone();

    let r1_topo = TopologyConfig::from_dims(
        2,
        1,
        1,
        1,
        SF_COMM_PCIE_P2P,
        Some("127.0.0.1".to_string()),
        port,
    )
    .expect("topo r1");

    let follower_handle = thread::spawn(move || {
        let fcfg = FollowerConfig::new(
            intercept_lib(),
            CoreCreateConfig {
                device_index: 1,
                max_batch_slots: 4,
                max_seq_len: 512,
                topology: Some(r1_topo),
                ..Default::default()
            },
            weight_cfg("mock/model"),
            addr,
        );
        run_follower(fcfg)
    });

    let err = EngineHandle::spawn_distributed(
        intercept_lib(),
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 512,
            topology: Some(resolved_r0),
            ..Default::default()
        },
        weight_cfg("mock/model"),
        None,
        engine_cfg(true),
        Arc::new(MetricsRegistry::new()),
        rdv,
    )
    .err()
    .expect("TP2 startup must fail when a rank fails warmup");
    let _ = follower_handle.join();
    assert!(!err.to_string().is_empty());
}

#[test]
fn accept_all_skips_follower_warmup_when_rank0_does_not_warmup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_intercepts();

    // A 2-party collective barrier inside core_warmup would deadlock if the follower ran
    // warmup while a Rank-0 caller using CoordinatorRendezvous::accept_all() (such as
    // `subframe bench-decode`) did not execute Rank-0 core_warmup().
    *INTERCEPT_BARRIER
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap() = Some(Arc::new(Barrier::new(2)));

    let r0_topo = TopologyConfig::from_dims(
        2,
        1,
        1,
        0,
        SF_COMM_PCIE_P2P,
        Some("127.0.0.1".to_string()),
        0,
    )
    .expect("topo r0");
    let rdv = CoordinatorRendezvous::bind(r0_topo, None, Duration::from_secs(5))
        .expect("bind rendezvous");
    let addr = rdv.local_addr().to_string();
    let port = u32::from(rdv.local_addr().port());

    let r1_topo = TopologyConfig::from_dims(
        2,
        1,
        1,
        1,
        SF_COMM_PCIE_P2P,
        Some("127.0.0.1".to_string()),
        port,
    )
    .expect("topo r1");

    let follower_handle = thread::spawn(move || {
        let fcfg = FollowerConfig::new(
            intercept_lib(),
            CoreCreateConfig {
                device_index: 1,
                max_batch_slots: 4,
                max_seq_len: 512,
                topology: Some(r1_topo),
                ..Default::default()
            },
            weight_cfg("mock/model"),
            addr,
        );
        run_follower(fcfg)
    });

    let accepted = rdv.accept_all(false, 4, 512).expect("accept_all");
    let mut cluster = accepted
        .wait_all_ready()
        .expect("wait_all_ready must succeed without follower warmup deadlock");
    assert_eq!(INTERCEPT_WARMUP_CALLS.load(Ordering::SeqCst), 0);
    cluster.shutdown();
    follower_handle
        .join()
        .expect("join follower")
        .expect("follower exit clean");
}
