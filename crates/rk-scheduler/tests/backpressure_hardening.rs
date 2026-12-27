//! Regression tests for non-blocking engine-thread backpressure isolation and `slot_free`
//! health propagation (Round 1 Blocking 1 + Improvement 5).

use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_ERR_BACKEND, SfCore, SfCoreVtableV1, SfStatus,
    WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    EngineConfig, EngineHandle, EngineHealth, FinishReason, ReloadConfig, SamplingParams,
    SchedulerConfig, SpecMode, SubmitRequest, TeacherForceMode, TeacherForceRequest, TokenEvent,
};
use rk_telemetry::MetricsRegistry;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

fn base_engine_cfg(max_batch_size: usize) -> EngineConfig {
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size,
        max_context_tokens: 256,
        kv_budget: KvBudget {
            device_bytes: 64 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_speculation = false;
    cfg.token_channel_capacity = 8;
    cfg
}

fn make_req(prompt: Vec<u32>, max_tokens: u32) -> SubmitRequest {
    SubmitRequest::new(
        prompt,
        SamplingParams {
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            seed: Some(7),
            ignore_eos: true,
        },
    )
}

fn collect_within(
    stream: &rk_scheduler::RequestStream,
    timeout: Duration,
) -> (Vec<u32>, Option<FinishReason>) {
    let deadline = Instant::now() + timeout;
    let mut toks = Vec::new();
    let mut finish = None;
    while Instant::now() < deadline {
        match stream.try_recv() {
            Ok(TokenEvent::Token { token_id, .. }) => toks.push(token_id),
            Ok(TokenEvent::Finished { reason, .. }) => {
                finish = Some(reason);
                break;
            }
            Ok(TokenEvent::Error(e)) => panic!("unexpected stream error: {e}"),
            Err(TryRecvError::Empty) => std::thread::sleep(Duration::from_millis(2)),
            Err(TryRecvError::Disconnected) => break,
        }
    }
    (toks, finish)
}

#[test]
fn stalled_consumer_does_not_block_sibling_requests_reload_or_shutdown() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap();
    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".into(),
            ..Default::default()
        },
        None,
        base_engine_cfg(4),
        Arc::new(MetricsRegistry::new()),
    )
    .unwrap();

    // 1) Submit a long stream and intentionally NEVER read from it while keeping it alive.
    let stalled_stream = engine.submit(make_req(vec![1, 2, 3, 4], 48)).unwrap();
    std::thread::sleep(Duration::from_millis(25));

    // 2) Sibling requests must complete rapidly without ever stalling behind `stalled_stream`.
    let t_sib = Instant::now();
    let sibling_1 = engine.submit(make_req(vec![10, 11, 12], 16)).unwrap();
    let (toks_1, fin_1) = collect_within(&sibling_1, Duration::from_secs(2));
    assert_eq!(toks_1.len(), 16, "sibling_1 incomplete under backpressure");
    assert_eq!(fin_1, Some(FinishReason::Length));
    assert!(
        t_sib.elapsed() < Duration::from_secs(2),
        "sibling_1 took too long: {:?}",
        t_sib.elapsed()
    );

    let sibling_2 = engine.submit(make_req(vec![20, 21, 22], 12)).unwrap();
    let (toks_2, fin_2) = collect_within(&sibling_2, Duration::from_secs(2));
    assert_eq!(toks_2.len(), 12);
    assert_eq!(fin_2, Some(FinishReason::Length));

    // 3) `/v1/internal/reload` must complete promptly even while `stalled_stream` stays unread.
    let t_rel = Instant::now();
    let _meta = engine
        .reload(ReloadConfig {
            model_dir: Some("mock/weights".into()),
            ..Default::default()
        })
        .expect("reload should complete despite stalled consumer");
    assert!(
        t_rel.elapsed() < Duration::from_secs(2),
        "reload stalled behind unread consumer: {:?}",
        t_rel.elapsed()
    );
    assert_eq!(engine.generation(), 1);
    assert_eq!(engine.health(), EngineHealth::Ready);
    drop(stalled_stream);

    // 4) After reload, create another stalled consumer and prove `shutdown()` never hangs.
    let stalled_after_reload = engine.submit(make_req(vec![30, 31, 32], 48)).unwrap();
    std::thread::sleep(Duration::from_millis(25));

    let t_sd = Instant::now();
    engine.shutdown().expect("shutdown should succeed");
    assert!(
        t_sd.elapsed() < Duration::from_secs(2),
        "shutdown hung behind unread consumer: {:?}",
        t_sd.elapsed()
    );
    drop(stalled_after_reload);
}

static FAIL_SLOT_FREE: AtomicBool = AtomicBool::new(false);
static FAULT_VTABLE: OnceLock<SfCoreVtableV1> = OnceLock::new();

unsafe extern "C" fn fault_slot_free(core: *mut SfCore, slot_id: u32) -> SfStatus {
    if FAIL_SLOT_FREE.load(Ordering::Acquire) {
        return SF_ERR_BACKEND;
    }
    let orig = rk_mock_core::MOCK_VTABLE_V1.slot_free.unwrap();
    unsafe { orig(core, slot_id) }
}

fn fault_vtable() -> &'static SfCoreVtableV1 {
    FAULT_VTABLE.get_or_init(|| {
        let mut vt = rk_mock_core::MOCK_VTABLE_V1;
        vt.slot_free = Some(fault_slot_free);
        vt
    })
}

#[test]
fn teacher_force_slot_free_failure_marks_engine_unavailable() {
    FAIL_SLOT_FREE.store(false, Ordering::Release);
    let lib = unsafe { CoreLibrary::from_static(fault_vtable()) }.unwrap();
    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".into(),
            ..Default::default()
        },
        None,
        base_engine_cfg(4),
        Arc::new(MetricsRegistry::new()),
    )
    .unwrap();

    FAIL_SLOT_FREE.store(true, Ordering::Release);
    let _ = engine.teacher_force(TeacherForceRequest {
        token_ids: vec![1, 2, 3, 4],
        mode: TeacherForceMode::Prefill,
        top_k: 4,
    });
    FAIL_SLOT_FREE.store(false, Ordering::Release);

    match engine.health() {
        EngineHealth::Unavailable(reason) => {
            assert!(
                reason.contains("free failed"),
                "expected slot free failure reason, got: {reason}"
            );
        }
        other => {
            panic!("expected EngineHealth::Unavailable after slot_free failure, got {other:?}")
        }
    }
    let _ = engine.shutdown();
}
