//! Regression tests for idle-wakeup burst prefill admission coalescing (P2-1).

use rk_abi::{CoreCreateConfig, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, EngineHandle, SamplingParams, SchedulerConfig, SubmitRequest};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

fn spawn_engine(burst_coalesce_window: Duration) -> (EngineHandle, Arc<MetricsRegistry>) {
    let lib = rk_mock_core::load_static().expect("mock static");
    let metrics = Arc::new(MetricsRegistry::new());
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 512,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.enable_prefix_cache = false;
    cfg.burst_coalesce_window = burst_coalesce_window;

    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 512,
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
    .expect("spawn engine");
    (engine, metrics)
}

#[test]
fn idle_wakeup_burst_coalesces_staggered_arrivals_into_single_first_prefill() {
    let (engine, metrics) = spawn_engine(Duration::from_millis(50));
    let burst_size = 4usize;

    // Simulate 4 concurrent HTTP requests entering request parsing / Jinja / tokenization.
    for _ in 0..burst_size {
        metrics.load.inc_ingress_preparing();
    }

    let mut reply_rxs = Vec::with_capacity(burst_size);
    let submit_one = |i: usize, rxs: &mut Vec<mpsc::Receiver<_>>| {
        let (tx, rx) = mpsc::sync_channel(1);
        let req = SubmitRequest::new(
            vec![10 + i as u32, 20 + i as u32, 30 + i as u32, 40 + i as u32],
            SamplingParams {
                max_tokens: 6,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        );
        engine.submit_with_callback(req, move |res| {
            let _ = tx.send(res);
        });
        metrics.load.dec_ingress_preparing();
        rxs.push(rx);
    };

    // Request #1 finishes tokenization first and wakes the idle engine thread.
    submit_one(0, &mut reply_rxs);
    // Sibling peers #2..#4 finish tokenization ~2ms behind (matching real HTTP/Jinja jitter).
    thread::sleep(Duration::from_millis(2));
    for i in 1..burst_size {
        submit_one(i, &mut reply_rxs);
    }

    for rx in reply_rxs {
        let stream = rx.recv().expect("reply").expect("admitted");
        let done = stream.collect().expect("collect");
        assert_eq!(done.generated_tokens, 6);
    }

    assert_eq!(
        metrics.step_prefill_batches_total.load(Ordering::Relaxed),
        1,
        "all 4 concurrent burst arrivals must coalesce into the first batched prefill"
    );
    engine.shutdown().expect("shutdown");
}

#[test]
fn single_request_with_zero_ingress_preparing_does_not_sleep_on_coalesce_window() {
    // Use an intentionally large window: any unintended wait would exceed the latency bound.
    let (engine, metrics) = spawn_engine(Duration::from_millis(500));
    assert_eq!(metrics.load.ingress_preparing(), 0);

    let t0 = Instant::now();
    let stream = engine
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit");
    let done = stream.collect().expect("collect");
    let elapsed = t0.elapsed();

    assert_eq!(done.generated_tokens, 4);
    assert!(
        elapsed < Duration::from_millis(150),
        "single request waited {elapsed:?} despite ingress_preparing == 0"
    );
    engine.shutdown().expect("shutdown");
}

#[test]
fn burst_coalesce_window_zero_disables_idle_coalescing() {
    let (engine, metrics) = spawn_engine(Duration::ZERO);
    for _ in 0..2 {
        metrics.load.inc_ingress_preparing();
    }

    let (tx1, rx1) = mpsc::sync_channel(1);
    engine.submit_with_callback(
        SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ),
        move |res| {
            let _ = tx1.send(res);
        },
    );
    metrics.load.dec_ingress_preparing();

    // Give engine thread enough time to admit & prefill request #1 immediately without waiting.
    let s1 = rx1.recv().expect("reply 1").expect("admitted 1");
    let d1 = s1.collect().expect("collect 1");
    assert_eq!(d1.generated_tokens, 4);

    let (tx2, rx2) = mpsc::sync_channel(1);
    engine.submit_with_callback(
        SubmitRequest::new(
            vec![5, 6, 7, 8],
            SamplingParams {
                max_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ),
        move |res| {
            let _ = tx2.send(res);
        },
    );
    metrics.load.dec_ingress_preparing();
    let s2 = rx2.recv().expect("reply 2").expect("admitted 2");
    let d2 = s2.collect().expect("collect 2");
    assert_eq!(d2.generated_tokens, 4);

    assert_eq!(
        metrics.step_prefill_batches_total.load(Ordering::Relaxed),
        2
    );
    engine.shutdown().expect("shutdown");
}
