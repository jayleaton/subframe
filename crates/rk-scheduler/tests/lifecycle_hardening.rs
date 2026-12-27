//! Regression tests for scheduler/engine lifecycle, distributed reload isolation,
//! backpressure bounds, rendezvous authentication/hardening, and capacity validation
//! (T02, T04, T09, T15, P1-D, P1-E, P2-B, P1-S4).

use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_COMM_PCIE_P2P, SF_ERR_BACKEND, SF_ERR_IO, SfCore,
    SfCoreVtableV1, SfModelDesc, SfStatus, SfStepInput, SfStepOutput, SfStepTelemetry,
    SfWeightLoadParams, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    CoordinatorRendezvous, DrafterLoadConfig, EngineConfig, EngineError, EngineHandle,
    EngineHealth, EventNotifier, FollowerConfig, ReloadConfig, SamplingParams, SchedulerConfig,
    SpecMode, SubmitRequest, TokenEvent, run_follower,
};
use rk_telemetry::MetricsRegistry;
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

static FAULT_TEST_LOCK: Mutex<()> = Mutex::new(());
static FAIL_SLOT_FREE: AtomicBool = AtomicBool::new(false);
static PANIC_IN_STEP: AtomicBool = AtomicBool::new(false);
static FAIL_LOAD_WEIGHTS: AtomicBool = AtomicBool::new(false);
static PAUSE_STEP_MS: AtomicUsize = AtomicUsize::new(0);
static STEP_ENTERED: AtomicUsize = AtomicUsize::new(0);

struct FaultGuard {
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl FaultGuard {
    fn acquire() -> Self {
        let _guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_faults();
        Self { _guard }
    }
}

impl Drop for FaultGuard {
    fn drop(&mut self) {
        reset_faults();
    }
}

fn reset_faults() {
    FAIL_SLOT_FREE.store(false, Ordering::SeqCst);
    PANIC_IN_STEP.store(false, Ordering::SeqCst);
    FAIL_LOAD_WEIGHTS.store(false, Ordering::SeqCst);
    PAUSE_STEP_MS.store(0, Ordering::SeqCst);
    STEP_ENTERED.store(0, Ordering::SeqCst);
}

unsafe extern "C" fn wrap_slot_free(core: *mut SfCore, slot_id: u32) -> SfStatus {
    if FAIL_SLOT_FREE.load(Ordering::SeqCst) {
        return SF_ERR_BACKEND;
    }
    let f = rk_mock_core::MOCK_VTABLE_V1.slot_free.unwrap();
    unsafe { f(core, slot_id) }
}

unsafe extern "C" fn wrap_step(
    core: *mut SfCore,
    inp: *const SfStepInput,
    out: *mut SfStepOutput,
    tele: *mut SfStepTelemetry,
) -> SfStatus {
    STEP_ENTERED.fetch_add(1, Ordering::SeqCst);
    if PANIC_IN_STEP.load(Ordering::SeqCst) {
        panic!("injected core step panic");
    }
    let pause = PAUSE_STEP_MS.load(Ordering::SeqCst);
    if pause > 0 {
        thread::sleep(Duration::from_millis(pause as u64));
    }
    let f = rk_mock_core::MOCK_VTABLE_V1.step.unwrap();
    unsafe { f(core, inp, out, tele) }
}

unsafe extern "C" fn wrap_load_weights(
    core: *mut SfCore,
    params: *const SfWeightLoadParams,
) -> SfStatus {
    if FAIL_LOAD_WEIGHTS.load(Ordering::SeqCst) {
        return SF_ERR_IO;
    }
    let f = rk_mock_core::MOCK_VTABLE_V1.core_load_weights.unwrap();
    unsafe { f(core, params) }
}

unsafe extern "C" fn wrap_describe(core: *const SfCore, out: *mut SfModelDesc) -> SfStatus {
    let f = rk_mock_core::MOCK_VTABLE_V1.core_describe.unwrap();
    unsafe { f(core, out) }
}

static FAULT_VTABLE: SfCoreVtableV1 = SfCoreVtableV1 {
    slot_free: Some(wrap_slot_free),
    step: Some(wrap_step),
    core_load_weights: Some(wrap_load_weights),
    core_describe: Some(wrap_describe),
    ..rk_mock_core::MOCK_VTABLE_V1
};

fn fault_lib() -> Arc<CoreLibrary> {
    unsafe { CoreLibrary::from_static(&FAULT_VTABLE) }.expect("fault vtable")
}

fn mock_lib() -> Arc<CoreLibrary> {
    unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock vtable")
}

fn base_cfg(max_batch_size: usize) -> EngineConfig {
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size,
        max_context_tokens: 512,
        kv_budget: KvBudget {
            device_bytes: 64 << 20,
            host_ram_bytes: 64 << 20,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_speculation = false;
    cfg.enable_prefix_cache = true;
    cfg
}

fn create_cfg(max_batch_slots: u32, topo: Option<TopologyConfig>) -> CoreCreateConfig {
    CoreCreateConfig {
        device_index: 0,
        max_batch_slots,
        max_seq_len: 512,
        topology: topo,
        ..Default::default()
    }
}

fn weight_cfg() -> WeightLoadConfig {
    WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    }
}

fn greedy(max_tokens: u32) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        seed: None,
        ignore_eos: true,
    }
}

#[test]
fn t02_slot_free_error_cleans_metrics_sends_terminal_error_and_marks_unhealthy() {
    let _g = FaultGuard::acquire();
    let metrics = Arc::new(MetricsRegistry::new());
    let engine = EngineHandle::spawn(
        fault_lib(),
        create_cfg(4, None),
        weight_cfg(),
        None,
        base_cfg(4),
        Arc::clone(&metrics),
    )
    .expect("start engine");

    assert_eq!(engine.health(), EngineHealth::Ready);
    FAIL_SLOT_FREE.store(true, Ordering::SeqCst);

    let stream = engine
        .submit(SubmitRequest::new(vec![10, 20, 30], greedy(2)))
        .expect("submit");
    let mut saw_err = false;
    while let Ok(ev) = stream.recv() {
        if matches!(ev, TokenEvent::Error(_)) {
            saw_err = true;
        }
    }
    assert!(
        saw_err,
        "caller must receive terminal TokenEvent::Error on slot_free failure"
    );
    assert!(
        matches!(engine.health(), EngineHealth::Unavailable(_)),
        "expected Unavailable health, got {:?}",
        engine.health()
    );
    assert_eq!(
        metrics.load.snapshot().running,
        0,
        "running gauge must return to 0"
    );
    assert!(
        metrics.requests_failed_total.load(Ordering::Relaxed) >= 1,
        "requests_failed_total must increment"
    );

    let rej = engine.submit(SubmitRequest::new(vec![1, 2, 3], greedy(1)));
    assert!(matches!(rej, Err(EngineError::Unavailable(_))));

    FAIL_SLOT_FREE.store(false, Ordering::SeqCst);
    let _ = engine.shutdown();
}

#[test]
fn p1_s4_notifying_sender_wakes_sleeping_consumer_on_engine_shutdown() {
    let _g = FaultGuard::acquire();
    PAUSE_STEP_MS.store(60, Ordering::SeqCst);
    let metrics = Arc::new(MetricsRegistry::new());
    let engine = EngineHandle::spawn(
        fault_lib(),
        create_cfg(4, None),
        weight_cfg(),
        None,
        base_cfg(4),
        metrics,
    )
    .expect("start engine");

    let wake_pair = Arc::new((Mutex::new(0usize), Condvar::new()));
    let wp = Arc::clone(&wake_pair);
    let mut req = SubmitRequest::new(vec![1, 2, 3, 4], greedy(32));
    req.on_event = Some(EventNotifier::new(move || {
        let mut g = wp.0.lock().unwrap();
        *g += 1;
        wp.1.notify_all();
    }));
    let stream = engine.submit(req).expect("submit");

    let mut waited = 0;
    while STEP_ENTERED.load(Ordering::SeqCst) == 0 && waited < 200 {
        thread::sleep(Duration::from_millis(5));
        waited += 1;
    }
    PAUSE_STEP_MS.store(0, Ordering::SeqCst);
    let _ = engine.shutdown();

    let (g, _) = wake_pair
        .1
        .wait_timeout_while(wake_pair.0.lock().unwrap(), Duration::from_secs(2), |c| {
            *c == 0
        })
        .unwrap();
    assert!(
        *g >= 1,
        "EventNotifier must wake sleeping consumer on shutdown"
    );
    let _ = stream.collect();
}

#[test]
fn t15_shutdown_propagates_engine_panic_and_cleanup_error() {
    let _g = FaultGuard::acquire();
    let metrics = Arc::new(MetricsRegistry::new());

    // Normal shutdown returns Ok(()).
    let ok_engine = EngineHandle::spawn(
        fault_lib(),
        create_cfg(4, None),
        weight_cfg(),
        None,
        base_cfg(4),
        Arc::clone(&metrics),
    )
    .expect("start ok engine");
    assert!(ok_engine.shutdown().is_ok());

    // Engine panic (via Rust callback on engine thread) sets EngineHealth::Dead and shutdown() returns Err.
    let panic_engine = EngineHandle::spawn(
        fault_lib(),
        create_cfg(4, None),
        weight_cfg(),
        None,
        base_cfg(4),
        Arc::clone(&metrics),
    )
    .expect("start panic engine");
    let mut panic_req = SubmitRequest::new(vec![5, 6, 7], greedy(4));
    panic_req.on_event = Some(EventNotifier::new(|| {
        panic!("injected engine notifier panic");
    }));
    let stream = panic_engine.submit(panic_req).expect("submit");
    let _ = stream.collect();
    let mut ok_dead = false;
    for _ in 0..100 {
        if matches!(panic_engine.health(), EngineHealth::Dead(_)) {
            ok_dead = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        ok_dead,
        "expected Dead health, got {:?}",
        panic_engine.health()
    );
    let shutdown_err = panic_engine
        .shutdown()
        .expect_err("shutdown() must propagate engine panic");
    assert!(
        shutdown_err.to_string().contains("panic") || shutdown_err.to_string().contains("closed"),
        "unexpected panic shutdown error: {shutdown_err}"
    );

    // Cleanup slot_free error during shutdown() propagates Err.
    let cleanup_engine = EngineHandle::spawn(
        fault_lib(),
        create_cfg(4, None),
        weight_cfg(),
        None,
        base_cfg(4),
        Arc::clone(&metrics),
    )
    .expect("start cleanup engine");
    let _ = cleanup_engine
        .submit(SubmitRequest::new(vec![10, 11, 12, 13, 14, 15], greedy(2)))
        .expect("populate prefix cache")
        .collect()
        .expect("collect");
    FAIL_SLOT_FREE.store(true, Ordering::SeqCst);
    let cleanup_err = cleanup_engine
        .shutdown()
        .expect_err("shutdown() must propagate prefix-cache slot_free failure");
    let cleanup_msg = cleanup_err.to_string().to_ascii_lowercase();
    assert!(
        cleanup_msg.contains("cleanup") || cleanup_msg.contains("backend"),
        "unexpected cleanup error: {cleanup_err}"
    );
}

#[test]
fn t04_failed_distributed_reload_never_falls_back_to_local_execution() {
    let _g = FaultGuard::acquire();
    let topo0 =
        TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let rdv =
        CoordinatorRendezvous::bind(topo0.clone(), Some("127.0.0.1:0"), Duration::from_secs(5))
            .expect("bind");
    let addr = rdv.local_addr().to_string();
    let topo1 =
        TopologyConfig::from_dims(2, 1, 1, 1, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let follower_handle = thread::spawn(move || {
        run_follower(FollowerConfig::new(
            fault_lib(),
            create_cfg(4, Some(topo1)),
            weight_cfg(),
            addr,
        ))
    });

    let metrics = Arc::new(MetricsRegistry::new());
    let engine = EngineHandle::spawn_distributed(
        fault_lib(),
        create_cfg(4, Some(topo0)),
        weight_cfg(),
        None,
        base_cfg(4),
        metrics,
        rdv,
    )
    .expect("start distributed");

    FAIL_LOAD_WEIGHTS.store(true, Ordering::SeqCst);
    let err1 = engine
        .reload(ReloadConfig {
            weight_cfg: Some(weight_cfg()),
            ..Default::default()
        })
        .expect_err("first distributed reload must fail");
    assert!(!err1.to_string().is_empty());
    assert!(matches!(engine.health(), EngineHealth::Unavailable(_)));

    // Retry reload with fault cleared: MUST STILL refuse local fallback.
    FAIL_LOAD_WEIGHTS.store(false, Ordering::SeqCst);
    let err2 = engine
        .reload(ReloadConfig {
            weight_cfg: Some(weight_cfg()),
            ..Default::default()
        })
        .expect_err("retry reload after failed distributed reload must never fall back to local");
    assert!(err2.to_string().contains("distributed"), "got: {err2}");
    assert!(matches!(engine.health(), EngineHealth::Unavailable(_)));
    let _ = engine.shutdown();
    let _ = follower_handle.join();
}

#[test]
fn p1_d_max_pending_requests_cap_and_bounded_token_channel() {
    let _g = FaultGuard::acquire();
    PAUSE_STEP_MS.store(120, Ordering::SeqCst);
    let mut cfg = base_cfg(1);
    cfg.max_pending_requests = 2;
    let engine = EngineHandle::spawn(
        fault_lib(),
        create_cfg(1, None),
        weight_cfg(),
        None,
        cfg,
        Arc::new(MetricsRegistry::new()),
    )
    .expect("start engine");

    let s1 = engine
        .submit(SubmitRequest::new(vec![1, 2, 3], greedy(4)))
        .expect("submit 1");
    let mut waited = 0;
    while STEP_ENTERED.load(Ordering::SeqCst) == 0 && waited < 200 {
        thread::sleep(Duration::from_millis(5));
        waited += 1;
    }
    let s2 = engine
        .submit(SubmitRequest::new(vec![4, 5, 6], greedy(2)))
        .expect("submit 2");
    let s3 = engine
        .submit(SubmitRequest::new(vec![7, 8, 9], greedy(2)))
        .expect("submit 3");
    let s4 = engine.submit(SubmitRequest::new(vec![10, 11, 12], greedy(2)));
    assert!(matches!(s4, Err(EngineError::Overloaded(_))));

    PAUSE_STEP_MS.store(0, Ordering::SeqCst);
    let _ = s1.collect();
    let _ = s2.collect();
    let _ = s3.collect();

    let mut huge_req = SubmitRequest::new(vec![1, 2, 3], greedy(u32::MAX));
    huge_req.sampling.ignore_eos = false;
    let _ = engine
        .submit(huge_req)
        .expect("bounded channel must admit u32::MAX without OOM")
        .collect();
    engine.shutdown().expect("clean shutdown");
}

#[test]
fn p1_e_p2_b_stray_http_and_bad_token_peers_are_skipped_by_rendezvous() {
    let topo0 =
        TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let rdv = CoordinatorRendezvous::bind(topo0, Some("127.0.0.1:0"), Duration::from_secs(5))
        .expect("bind")
        .with_token(Some("cluster-secret-42".to_string()));
    let addr = rdv.local_addr();
    let addr_str = addr.to_string();

    let stray_http = thread::spawn(move || {
        if let Ok(mut s) = TcpStream::connect(addr) {
            let _ = s.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let _ = s.flush();
        }
    });
    let topo_bad =
        TopologyConfig::from_dims(2, 1, 1, 1, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let addr_bad = addr_str.clone();
    let bad_follower = thread::spawn(move || {
        run_follower(
            FollowerConfig::new(
                mock_lib(),
                create_cfg(4, Some(topo_bad)),
                weight_cfg(),
                addr_bad,
            )
            .with_token(Some("wrong-token".to_string())),
        )
    });
    let topo_good =
        TopologyConfig::from_dims(2, 1, 1, 1, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let good_follower = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        run_follower(
            FollowerConfig::new(
                mock_lib(),
                create_cfg(4, Some(topo_good)),
                weight_cfg(),
                addr_str,
            )
            .with_token(Some("cluster-secret-42".to_string())),
        )
    });

    let accepted = rdv
        .accept_all(false, 4, 512)
        .expect("strays must not abort accept_all");
    let cluster = accepted
        .wait_all_ready_matching(4, 512, false)
        .expect("valid authenticated follower must complete ready");
    drop(cluster);

    let _ = stray_http.join();
    assert!(bad_follower.join().expect("bad follower thread").is_err());
    good_follower
        .join()
        .expect("good follower thread")
        .expect("good follower exits cleanly on coordinator drop");
}

#[test]
fn t09_follower_capacity_and_drafter_mismatch_fails_startup_cleanly() {
    let topo0 =
        TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let rdv = CoordinatorRendezvous::bind(topo0, Some("127.0.0.1:0"), Duration::from_secs(5))
        .expect("bind");
    let addr = rdv.local_addr().to_string();
    let topo1 =
        TopologyConfig::from_dims(2, 1, 1, 1, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let f1 = thread::spawn(move || {
        run_follower(FollowerConfig::new(
            mock_lib(),
            create_cfg(2, Some(topo1)),
            weight_cfg(),
            addr,
        ))
    });
    let err = rdv
        .accept_all(false, 8, 512)
        .expect("accept_all")
        .wait_all_ready_matching(8, 512, false)
        .err()
        .expect("must reject smaller follower max_batch_slots");
    assert!(err.to_string().contains("max_batch_slots"), "{err}");
    f1.join()
        .expect("follower thread")
        .expect("follower exits cleanly on OP_SHUTDOWN");

    let topo0b =
        TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let rdv_b = CoordinatorRendezvous::bind(topo0b, Some("127.0.0.1:0"), Duration::from_secs(5))
        .expect("bind");
    let addr_b = rdv_b.local_addr().to_string();
    let topo1b =
        TopologyConfig::from_dims(2, 1, 1, 1, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let f2 = thread::spawn(move || {
        run_follower(FollowerConfig::new(
            mock_lib(),
            create_cfg(8, Some(topo1b)),
            weight_cfg(),
            addr_b,
        ))
    });
    let err_b = rdv_b
        .accept_all(true, 8, 512)
        .expect("accept_all with drafter")
        .wait_all_ready_matching(8, 512, true)
        .err()
        .expect("must reject follower missing required drafter");
    assert!(err_b.to_string().contains("drafter"), "{err_b}");
    let _ = f2.join();
    let _d = DrafterLoadConfig {
        drafter_dir: "mock/drafter".into(),
        max_draft_width: 0,
        flags: 0,
    };
}
