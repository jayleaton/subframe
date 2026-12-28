//! Verification tests for stochastic native MTP speculation (`subframe.sampling_step.v1`),
//! seed determinism, greedy parity (`top_k = 1`), mixed-batch routing, clean fallback on v1.0
//! cores without the sampling extension, and multi-rank TP lockstep execution.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, SF_COMM_PCIE_P2P, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    CoordinatorRendezvous, EngineConfig, EngineHandle, FollowerConfig, SamplingParams, Scheduler,
    SchedulerConfig, SpecMode, SubmitRequest, run_follower,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

fn make_scheduler(with_extensions: bool, spec_mode: SpecMode) -> (Scheduler, Arc<MetricsRegistry>) {
    let lib = if with_extensions {
        rk_mock_core::load_static().expect("mock with ext")
    } else {
        // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock v1.0")
    };
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("create core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load weights");

    let metrics = Arc::new(MetricsRegistry::new());
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 512,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.enable_speculation = spec_mode != SpecMode::Off;
    cfg.spec_mode = spec_mode;
    cfg.enable_prefix_cache = false;
    let sched = Scheduler::new(core, None, cfg, Some(Arc::clone(&metrics))).expect("scheduler");
    (sched, metrics)
}

fn drain_to_completion(sched: &mut Scheduler) {
    for _ in 0..256 {
        if !sched.tick().expect("tick") {
            break;
        }
    }
    assert!(!sched.has_pending_work(), "scheduler did not drain");
}

#[test]
fn stochastic_requests_route_through_mtp_when_extension_supported() {
    for mode in [SpecMode::Auto, SpecMode::Mtp] {
        let (mut sched, metrics) = make_scheduler(true, mode);
        assert!(sched.metadata().supports_sampled_step());
        let stream = sched
            .submit(SubmitRequest::new(
                vec![11, 22, 33, 44],
                SamplingParams {
                    max_tokens: 32,
                    temperature: 0.7,
                    top_p: 0.95,
                    seed: Some(42),
                    ignore_eos: true,
                },
            ))
            .expect("submit");
        drain_to_completion(&mut sched);
        let done = stream.collect().expect("collect");

        assert_eq!(done.generated_tokens, 32);
        assert!(
            done.mtp_bonus_emitted > 0,
            "expected stochastic MTP bonus tokens in mode {mode:?}"
        );
        assert!(
            metrics.speculative_mtp_steps_total.load(Ordering::Relaxed) > 0,
            "expected speculative_mtp_steps_total > 0 in mode {mode:?}"
        );
        assert!(
            metrics.step_decode_batches_total.load(Ordering::Relaxed) < 31,
            "expected fewer decode batches than 1-token-per-step in mode {mode:?}"
        );
        sched.shutdown().expect("shutdown");
    }
}

#[test]
fn stochastic_mtp_seed_determinism_divergence_topk1_and_mixed_batch() {
    let run_one = |temp: f32, seed: Option<u64>, top_k: Option<u32>| {
        let (mut sched, _) = make_scheduler(true, SpecMode::Auto);
        let mut req = SubmitRequest::new(
            vec![7, 8, 9, 10],
            SamplingParams {
                max_tokens: 24,
                temperature: temp,
                top_p: 0.95,
                seed,
                ignore_eos: true,
            },
        );
        req.top_k = top_k;
        let stream = sched.submit(req).expect("submit");
        drain_to_completion(&mut sched);
        let done = stream.collect().expect("collect");
        sched.shutdown().expect("shutdown");
        done
    };

    let greedy = run_one(0.0, None, None);
    let s1 = run_one(0.7, Some(1337), None);
    let s2 = run_one(0.7, Some(1337), None);
    let s3 = run_one(0.7, Some(7331), None);
    let topk1 = run_one(0.7, Some(1337), Some(1));

    assert_eq!(s1.tokens, s2.tokens, "same seed must reproduce identically");
    assert_eq!(s1.digest, s2.digest);
    assert_ne!(s1.tokens, s3.tokens, "different seeds must diverge");
    assert_eq!(
        topk1.tokens, greedy.tokens,
        "top_k=1 stochastic MTP must match greedy MTP bit-for-bit"
    );

    // Mixed batch: one greedy slot and one stochastic slot routed together in `decode_mtp_idx`.
    let (mut sched, metrics) = make_scheduler(true, SpecMode::Mtp);
    let g_stream = sched
        .submit(SubmitRequest::new(
            vec![7, 8, 9, 10],
            SamplingParams {
                max_tokens: 24,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit greedy");
    let st_stream = sched
        .submit(SubmitRequest::new(
            vec![7, 8, 9, 10],
            SamplingParams {
                max_tokens: 24,
                temperature: 0.7,
                top_p: 0.95,
                seed: Some(1337),
                ignore_eos: true,
            },
        ))
        .expect("submit stochastic");
    drain_to_completion(&mut sched);
    let g_done = g_stream.collect().expect("greedy collect");
    let st_done = st_stream.collect().expect("stochastic collect");

    assert_eq!(
        g_done.tokens, greedy.tokens,
        "greedy slot in mixed MTP batch must match standalone greedy MTP"
    );
    assert_eq!(
        st_done.tokens, s1.tokens,
        "stochastic slot in mixed MTP batch must match standalone stochastic MTP"
    );
    assert!(metrics.speculative_mtp_steps_total.load(Ordering::Relaxed) > 0);
    sched.shutdown().expect("shutdown");
}

#[test]
fn stochastic_falls_back_cleanly_without_sampling_extension_or_when_spec_off() {
    // 1. v1.0 core without `subframe.sampling_step.v1` falls back to RETURN_TOPK sampled decode.
    for mode in [SpecMode::Auto, SpecMode::Mtp] {
        let (mut sched, metrics) = make_scheduler(false, mode);
        assert!(!sched.metadata().supports_sampled_step());
        let stream = sched
            .submit(SubmitRequest::new(
                vec![11, 22, 33, 44],
                SamplingParams {
                    max_tokens: 16,
                    temperature: 0.7,
                    top_p: 0.95,
                    seed: Some(99),
                    ignore_eos: true,
                },
            ))
            .expect("submit");
        drain_to_completion(&mut sched);
        let done = stream.collect().expect("collect");

        assert_eq!(done.generated_tokens, 16);
        assert_eq!(done.mtp_bonus_emitted, 0);
        assert_eq!(
            metrics.speculative_mtp_steps_total.load(Ordering::Relaxed),
            0
        );
        sched.shutdown().expect("shutdown");
    }

    // 2. Core with extension but SpecMode::Off disables MTP speculation.
    let (mut sched, metrics) = make_scheduler(true, SpecMode::Off);
    let stream = sched
        .submit(SubmitRequest::new(
            vec![11, 22, 33, 44],
            SamplingParams {
                max_tokens: 16,
                temperature: 0.7,
                top_p: 0.95,
                seed: Some(99),
                ignore_eos: true,
            },
        ))
        .expect("submit");
    drain_to_completion(&mut sched);
    let done = stream.collect().expect("collect");
    assert_eq!(done.generated_tokens, 16);
    assert_eq!(done.mtp_bonus_emitted, 0);
    assert_eq!(
        metrics.speculative_mtp_steps_total.load(Ordering::Relaxed),
        0
    );
    sched.shutdown().expect("shutdown");
}

#[test]
fn distributed_tp2_stochastic_mtp_matches_single_rank_bit_for_bit() {
    let lib = rk_mock_core::load_static().expect("mock with ext");
    let single_metrics = Arc::new(MetricsRegistry::new());
    let mut engine_cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 256,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    engine_cfg.spec_mode = SpecMode::Mtp;
    engine_cfg.enable_prefix_cache = false;

    let single = EngineHandle::spawn(
        Arc::clone(&lib),
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        engine_cfg.clone(),
        single_metrics,
    )
    .expect("spawn single");
    let ref_done = single
        .submit(SubmitRequest::new(
            vec![5, 6, 7, 8],
            SamplingParams {
                max_tokens: 20,
                temperature: 0.7,
                top_p: 0.95,
                seed: Some(2026),
                ignore_eos: true,
            },
        ))
        .expect("submit ref")
        .collect()
        .expect("collect ref");
    single.shutdown().expect("shutdown single");

    let topo = TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
        .expect("topo");
    let rdv =
        CoordinatorRendezvous::bind(topo, Some("127.0.0.1:0"), Duration::from_secs(10)).unwrap();
    let rdv_addr = rdv.local_addr().to_string();
    let r0_topo = rdv.topology().clone();
    let r1_topo = r0_topo.for_rank(1).expect("rank 1");
    let follower_lib = Arc::clone(&lib);
    let follower = thread::spawn(move || {
        run_follower(FollowerConfig::new(
            follower_lib,
            CoreCreateConfig {
                device_index: 1,
                max_batch_slots: 4,
                max_seq_len: 256,
                topology: Some(r1_topo),
                ..Default::default()
            },
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            rdv_addr,
        ))
    });

    let dist_metrics = Arc::new(MetricsRegistry::new());
    let dist = EngineHandle::spawn_distributed(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 256,
            topology: Some(r0_topo),
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        engine_cfg,
        Arc::clone(&dist_metrics),
        rdv,
    )
    .expect("spawn dist");
    let dist_done = dist
        .submit(SubmitRequest::new(
            vec![5, 6, 7, 8],
            SamplingParams {
                max_tokens: 20,
                temperature: 0.7,
                top_p: 0.95,
                seed: Some(2026),
                ignore_eos: true,
            },
        ))
        .expect("submit dist")
        .collect()
        .expect("collect dist");
    dist.shutdown().expect("shutdown dist");
    follower.join().expect("join").expect("follower ok");

    assert_eq!(dist_done.tokens, ref_done.tokens);
    assert!(dist_done.mtp_bonus_emitted > 0);
    assert!(
        dist_metrics
            .speculative_mtp_steps_total
            .load(Ordering::Relaxed)
            > 0
    );
}
