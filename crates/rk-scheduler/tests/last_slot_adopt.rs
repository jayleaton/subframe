//! Scheduler regression tests for last-slot prefix-cache adoption and partial-prefix fallback.
//!
//! Proves that when `max_batch_slots == N` and 1 physical slot is held by `prefix_cache`, a
//! burst of `N` concurrent matching-prefix requests is admitted in a single tick with zero
//! `NoFreeSlots` starvation, bit-for-bit token parity, and zero slot leaks.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, SF_COMM_PCIE_P2P, TopologyConfig, WeightLoadConfig,
};
use rk_kv::{KvBudget, PrefixCacheConfig};
use rk_scheduler::{
    CoordinatorRendezvous, EngineConfig, FollowerConfig, SamplingParams, Scheduler,
    SchedulerConfig, SpecMode, SubmitRequest, run_follower,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

fn build_scheduler(
    max_batch_slots: u32,
    enable_prefix_cache: bool,
    hybrid_ssm: bool,
    with_drafter: bool,
) -> (Scheduler, Arc<MetricsRegistry>) {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static mock");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots,
            max_seq_len: 1024,
            ..Default::default()
        },
    )
    .expect("core_create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    let drafter = with_drafter.then(|| core.load_drafter("mock/drafter", 7, 0).expect("drafter"));

    let scheduler_cfg = SchedulerConfig {
        max_batch_size: max_batch_slots as usize,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut cfg = EngineConfig::from_scheduler(scheduler_cfg);
    cfg.enable_speculation = with_drafter;
    cfg.spec_mode = if with_drafter {
        SpecMode::Draft
    } else {
        SpecMode::Off
    };
    cfg.enable_prefix_cache = enable_prefix_cache;
    cfg.enable_copy_draft = false;
    if enable_prefix_cache {
        cfg.prefix_cache_override = Some(PrefixCacheConfig {
            budget: scheduler_cfg.kv_budget,
            kv_page_tokens: 16,
            max_cached_slots: 4,
            bytes_per_token: 1024,
            hybrid_ssm,
            supports_slot_cow: true,
            supports_slot_spill: false,
            min_prefix_tokens: 16,
        });
    }

    let metrics = Arc::new(MetricsRegistry::new());
    let sched = Scheduler::new(core, drafter, cfg, Some(Arc::clone(&metrics))).expect("scheduler");
    (sched, metrics)
}

fn greedy_req(prompt: Vec<u32>, max_tokens: u32) -> SubmitRequest {
    SubmitRequest::new(
        prompt,
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            max_tokens,
            seed: None,
            ignore_eos: true,
        },
    )
}

fn run_to_completion(sched: &mut Scheduler) {
    let mut guard = 0usize;
    while sched.has_pending_work() {
        sched.tick().expect("tick");
        guard += 1;
        assert!(guard < 2000, "scheduler failed to drain within 2000 ticks");
    }
}

fn run_baseline(prompts: &[Vec<u32>], max_tokens: u32) -> Vec<Vec<u32>> {
    let (mut base, _) = build_scheduler(4, false, false, false);
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        let stream = base
            .submit(greedy_req(p.clone(), max_tokens))
            .expect("submit");
        run_to_completion(&mut base);
        out.push(stream.collect().expect("collect").tokens);
    }
    base.shutdown().expect("shutdown baseline");
    out
}

#[test]
fn burst_of_n_matching_prefix_requests_admits_all_in_single_tick_paged_hybrid_and_drafter() {
    let prefix: Vec<u32> = (100..116).collect();
    let ext_prompts: Vec<Vec<u32>> = (0u32..4)
        .map(|i| {
            let mut p = prefix.clone();
            p.extend_from_slice(&[500 + i, 600 + i, 700 + i]);
            p
        })
        .collect();
    let exact_prompts = vec![prefix.clone(); 4];

    let expected_ext = run_baseline(&ext_prompts, 20);
    let expected_exact = run_baseline(&exact_prompts, 20);

    for (hybrid_ssm, with_drafter) in [(false, false), (true, false), (true, true)] {
        // 1. Burst of 4 concurrent prefix-extension requests: ALL 4 must admit in 1 tick!
        let (mut sched, _) = build_scheduler(4, true, hybrid_ssm, with_drafter);

        let prime_stream = sched.submit(greedy_req(prefix.clone(), 4)).expect("prime");
        run_to_completion(&mut sched);
        let _ = prime_stream.collect().expect("prime collect");
        assert_eq!(sched.prefix_cache().len(), 1);
        assert_eq!(sched.core_slot_stats().unwrap().active_slots, 1);

        let streams: Vec<_> = ext_prompts
            .iter()
            .map(|p| sched.submit(greedy_req(p.clone(), 20)).expect("submit ext"))
            .collect();
        sched.tick().expect("burst tick");
        assert_eq!(
            sched.active_count(),
            4,
            "hybrid={hybrid_ssm} drafter={with_drafter}: all 4 concurrent requests must admit immediately"
        );
        assert_eq!(
            sched.waiting_count(),
            0,
            "hybrid={hybrid_ssm} drafter={with_drafter}: request #4 must not starve in waiting"
        );
        assert_eq!(sched.prefix_cache().len(), 0);
        assert_eq!(sched.core_slot_stats().unwrap().active_slots, 4);

        run_to_completion(&mut sched);
        for (i, s) in streams.into_iter().enumerate() {
            let done = s.collect().expect("ext collect");
            assert_eq!(done.cached_tokens, prefix.len() as u32);
            assert_eq!(
                done.tokens, expected_ext[i],
                "hybrid={hybrid_ssm} drafter={with_drafter} ext item {i} token mismatch"
            );
        }
        sched.shutdown().expect("shutdown ext");
        assert_eq!(sched.core_slot_stats().unwrap().active_slots, 0);

        // 2. Burst of 4 concurrent EXACT greedy hits: ALL 4 admit in 1 tick with 0 prefills!
        let (mut sched2, metrics2) = build_scheduler(4, true, hybrid_ssm, with_drafter);
        let prime2 = sched2
            .submit(greedy_req(prefix.clone(), 4))
            .expect("prime2");
        run_to_completion(&mut sched2);
        let _ = prime2.collect().expect("prime2 collect");
        assert_eq!(sched2.prefix_cache().len(), 1);
        assert_eq!(sched2.core_slot_stats().unwrap().active_slots, 1);
        let prefills_before = metrics2.step_prefill_batches_total.load(Ordering::Relaxed);

        let exact_streams: Vec<_> = exact_prompts
            .iter()
            .map(|p| {
                sched2
                    .submit(greedy_req(p.clone(), 20))
                    .expect("submit exact")
            })
            .collect();
        sched2.tick().expect("exact burst tick");
        assert_eq!(sched2.active_count(), 4);
        assert_eq!(sched2.waiting_count(), 0);
        assert_eq!(sched2.prefix_cache().len(), 0);
        assert_eq!(sched2.core_slot_stats().unwrap().active_slots, 4);

        run_to_completion(&mut sched2);
        assert_eq!(
            metrics2.step_prefill_batches_total.load(Ordering::Relaxed),
            prefills_before,
            "exact greedy burst including adopted last slot must skip prefill completely"
        );
        for (i, s) in exact_streams.into_iter().enumerate() {
            let done = s.collect().expect("exact collect");
            assert_eq!(done.cached_tokens, prefix.len() as u32);
            assert_eq!(
                done.tokens, expected_exact[i],
                "hybrid={hybrid_ssm} drafter={with_drafter} exact item {i} token mismatch"
            );
        }

        sched2.shutdown().expect("shutdown exact");
        assert_eq!(sched2.core_slot_stats().unwrap().active_slots, 0);
    }
}

#[test]
fn burst_partial_prefix_last_slot_evicts_and_admits_all_n_in_single_tick() {
    let p32: Vec<u32> = (100..132).collect();
    let partial_prompts: Vec<Vec<u32>> = (0u32..4)
        .map(|i| {
            let mut p = p32[..16].to_vec();
            p.extend_from_slice(&[800 + i, 810 + i, 820 + i, 830 + i]);
            p
        })
        .collect();
    let expected = run_baseline(&partial_prompts, 6);

    let (mut sched, _metrics) = build_scheduler(4, true, false, false);

    // Prime cache with 32-token entry (page=16).
    let prime = sched.submit(greedy_req(p32, 4)).expect("prime");
    run_to_completion(&mut sched);
    let _ = prime.collect().expect("prime collect");
    assert_eq!(sched.prefix_cache().len(), 1);
    assert_eq!(sched.core_slot_stats().unwrap().active_slots, 1);

    // Submit 4 concurrent 20-token prompts matching 16 < 32 tokens:
    // #1..#3 clone at matched_tokens=16; #4 evicts the 32-token entry and allocates fresh in the same tick.
    let streams: Vec<_> = partial_prompts
        .iter()
        .map(|p| {
            sched
                .submit(greedy_req(p.clone(), 6))
                .expect("submit partial")
        })
        .collect();
    sched.tick().expect("partial burst tick");
    assert_eq!(
        sched.active_count(),
        4,
        "partial-prefix fallback must admit request #4 in the same burst tick"
    );
    assert_eq!(sched.waiting_count(), 0);
    assert_eq!(sched.prefix_cache().len(), 0);
    assert_eq!(sched.core_slot_stats().unwrap().active_slots, 4);

    run_to_completion(&mut sched);
    for (i, s) in streams.into_iter().enumerate() {
        let done = s.collect().expect("collect partial");
        if i < 3 {
            assert_eq!(done.cached_tokens, 16);
        } else {
            assert_eq!(
                done.cached_tokens, 0,
                "request #4 must fall back to fresh uncached prefill after evicting 32-token slot"
            );
        }
        assert_eq!(done.tokens, expected[i], "partial item {i} mismatch");
    }

    sched.shutdown().expect("shutdown");
    assert_eq!(sched.core_slot_stats().unwrap().active_slots, 0);
}

#[test]
fn tp2_lockstep_burst_adopts_last_cached_slot_without_poisoning_or_starvation() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static mock");
    let topo = TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
        .expect("topo");
    let rdv = CoordinatorRendezvous::bind(topo, Some("127.0.0.1:0"), Duration::from_secs(10))
        .expect("bind");
    let addr = rdv.local_addr().to_string();
    let rdv_topo = rdv.topology().clone();
    let f_topo = rdv_topo.for_rank(1).expect("rank 1");

    let follower_lib = Arc::clone(&lib);
    let follower = thread::spawn(move || {
        run_follower(FollowerConfig::new(
            follower_lib,
            CoreCreateConfig {
                device_index: 1,
                max_batch_slots: 4,
                max_seq_len: 512,
                topology: Some(f_topo),
                ..Default::default()
            },
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            addr,
        ))
    });

    let accepted = rdv.accept_all(false, 4, 512).expect("accept");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 4,
            max_seq_len: 512,
            topology: Some(rdv_topo),
            ..Default::default()
        },
    )
    .expect("rank 0 core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("rank 0 weights");
    let coord = accepted.wait_all_ready().expect("ready");

    let sched_cfg = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut cfg = EngineConfig::from_scheduler(sched_cfg);
    cfg.enable_speculation = false;
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_prefix_cache = true;
    cfg.enable_copy_draft = false;
    cfg.prefix_cache_override = Some(PrefixCacheConfig {
        budget: sched_cfg.kv_budget,
        kv_page_tokens: 16,
        max_cached_slots: 4,
        bytes_per_token: 1024,
        hybrid_ssm: true,
        supports_slot_cow: true,
        supports_slot_spill: false,
        min_prefix_tokens: 16,
    });

    let mut sched = Scheduler::new_distributed(
        core,
        None,
        Some(coord),
        cfg,
        Some(Arc::new(MetricsRegistry::new())),
    )
    .expect("tp2 scheduler");

    let prefix: Vec<u32> = (100..116).collect();
    let prompts: Vec<Vec<u32>> = (0u32..4)
        .map(|i| {
            let mut p = prefix.clone();
            p.extend_from_slice(&[900 + i, 910 + i]);
            p
        })
        .collect();
    let expected = run_baseline(&prompts, 5);

    let prime = sched.submit(greedy_req(prefix.clone(), 4)).expect("prime");
    run_to_completion(&mut sched);
    let _ = prime.collect().expect("prime collect");
    assert_eq!(sched.prefix_cache().len(), 1);

    let streams: Vec<_> = prompts
        .iter()
        .map(|p| sched.submit(greedy_req(p.clone(), 5)).expect("submit"))
        .collect();
    sched.tick().expect("tp2 burst tick");
    assert_eq!(sched.active_count(), 4);
    assert_eq!(sched.waiting_count(), 0);
    assert_eq!(sched.prefix_cache().len(), 0);
    assert!(sched.unhealthy_reason().is_none());

    run_to_completion(&mut sched);
    for (i, s) in streams.into_iter().enumerate() {
        let done = s.collect().expect("tp2 collect");
        assert_eq!(done.cached_tokens, prefix.len() as u32);
        assert_eq!(done.tokens, expected[i]);
    }
    assert!(sched.unhealthy_reason().is_none());

    sched.shutdown().expect("tp2 shutdown");
    assert_eq!(sched.core_slot_stats().unwrap().active_slots, 0);
    follower
        .join()
        .expect("follower join")
        .expect("follower clean exit");
}
