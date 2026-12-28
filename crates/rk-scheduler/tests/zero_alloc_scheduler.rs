//! Counting-allocator zero-allocation proof for `Scheduler::tick()` in steady-state
//! decode/verify loops (plain decode, speculative `VERIFY_REPLAY` + Option B + VL3 + CopyIndex,
//! native MTP, and seeded SplitMix64 `RETURN_TOPK` sampling).

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SamplingParams, Scheduler, SchedulerConfig, SubmitRequest};
use rk_telemetry::MetricsRegistry;
use std::alloc::System;
use std::sync::Arc;

struct CountingAlloc;

thread_local! {
    static COUNTING_ARMED: Cell<bool> = const { Cell::new(false) };
}

static ARMED_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` while counting armed allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ARMED.with(Cell::get) {
            ARMED_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding to system allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding to system allocator with identical pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ARMED.with(Cell::get) {
            ARMED_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding to system allocator with identical args.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    ARMED_ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ARMED.with(|c| c.set(true));
    f();
    COUNTING_ARMED.with(|c| c.set(false));
    ARMED_ALLOC_COUNT.load(Ordering::SeqCst)
}

fn build_scheduler(enable_speculation: bool, with_drafter: bool) -> Scheduler {
    build_scheduler_with_ext(enable_speculation, with_drafter, false)
}

fn build_scheduler_with_ext(
    enable_speculation: bool,
    with_drafter: bool,
    with_extensions: bool,
) -> Scheduler {
    let lib = if with_extensions {
        rk_mock_core::load_static().expect("static with extensions")
    } else {
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static")
    };
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 16,
            max_seq_len: 2048,
            ..Default::default()
        },
    )
    .expect("core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    let drafter = with_drafter.then(|| core.load_drafter("mock/drafter", 14, 0).expect("drafter"));

    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.enable_speculation = enable_speculation;
    cfg.enable_prefix_cache = true;
    cfg.enable_copy_draft = true;
    cfg.capture_phase = true;
    cfg.token_channel_capacity = 2048;

    Scheduler::new(core, drafter, cfg, Some(Arc::new(MetricsRegistry::new()))).expect("scheduler")
}

#[test]
fn steady_state_scheduler_decode_and_verify_loops_allocate_zero_bytes() {
    // 1. Plain greedy decode (4 concurrent slots x 100 steady-state ticks) -> 0 allocs
    let mut plain_sched = build_scheduler(false, false);
    let plain_streams: Vec<_> = (0u32..4)
        .map(|i| {
            plain_sched
                .submit(SubmitRequest::new(
                    vec![10 + i, 20 + i, 30 + i, 40 + i],
                    SamplingParams {
                        max_tokens: 512,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit plain")
        })
        .collect();
    // Warm up admission + prefill + first decode step
    plain_sched.tick().expect("warmup 1");
    plain_sched.tick().expect("warmup 2");

    let plain_allocs = measure_allocs(|| {
        for _ in 0..100 {
            plain_sched.tick().expect("plain tick");
        }
    });
    assert_eq!(
        plain_allocs, 0,
        "steady-state plain decode tick() allocated {plain_allocs} times"
    );
    drop(plain_streams);
    plain_sched.shutdown().expect("shutdown plain");

    // 2. Speculative VERIFY_REPLAY + external drafter + Option B + VL3 + CopyIndex (4 slots x 50 ticks) -> 0 allocs
    let mut spec_sched = build_scheduler(true, true);
    let spec_streams: Vec<_> = (0u32..4)
        .map(|i| {
            spec_sched
                .submit(SubmitRequest::new(
                    vec![1 + i, 2 + i, 3 + i, 4 + i, 1 + i, 2 + i, 3 + i, 4 + i],
                    SamplingParams {
                        max_tokens: 1024,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit spec")
        })
        .collect();
    spec_sched.tick().expect("spec warmup 1");
    spec_sched.tick().expect("spec warmup 2");

    let verify_allocs = measure_allocs(|| {
        for _ in 0..50 {
            spec_sched.tick().expect("verify tick");
        }
    });
    assert_eq!(
        verify_allocs, 0,
        "steady-state VERIFY_REPLAY + Option B + VL3 + CopyIndex tick() allocated {verify_allocs} times"
    );
    drop(spec_streams);
    spec_sched.shutdown().expect("shutdown spec");

    // 3. Native in-model MTP decode (2 slots x 50 ticks) -> 0 allocs
    let mut mtp_sched = build_scheduler(true, false);
    let mtp_streams: Vec<_> = (0u32..2)
        .map(|i| {
            mtp_sched
                .submit(SubmitRequest::new(
                    vec![100 + i, 101 + i, 102 + i, 103 + i],
                    SamplingParams {
                        max_tokens: 1024,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit mtp")
        })
        .collect();
    mtp_sched.tick().expect("mtp warmup 1");
    mtp_sched.tick().expect("mtp warmup 2");

    let mtp_allocs = measure_allocs(|| {
        for _ in 0..50 {
            mtp_sched.tick().expect("mtp tick");
        }
    });
    assert_eq!(
        mtp_allocs, 0,
        "steady-state native MTP tick() allocated {mtp_allocs} times"
    );
    drop(mtp_streams);
    mtp_sched.shutdown().expect("shutdown mtp");

    // 4. Deterministic SplitMix64 sampled decode (`temperature > 0`, 2 slots x 50 ticks) -> 0 allocs
    let mut samp_sched = build_scheduler(false, false);
    let samp_streams: Vec<_> = (0u32..2)
        .map(|i| {
            samp_sched
                .submit(SubmitRequest::new(
                    vec![200 + i, 201 + i, 202 + i, 203 + i],
                    SamplingParams {
                        max_tokens: 512,
                        temperature: 0.8,
                        top_p: 0.95,
                        seed: Some(100 + u64::from(i)),
                        ignore_eos: true,
                    },
                ))
                .expect("submit samp")
        })
        .collect();
    samp_sched.tick().expect("samp warmup 1");
    samp_sched.tick().expect("samp warmup 2");

    let sampled_allocs = measure_allocs(|| {
        for _ in 0..50 {
            samp_sched.tick().expect("samp tick");
        }
    });
    assert_eq!(
        sampled_allocs, 0,
        "steady-state SplitMix64 sampled decode tick() allocated {sampled_allocs} times"
    );
    drop(samp_streams);
    samp_sched.shutdown().expect("shutdown samp");

    // 5. Stochastic native in-model MTP decode (`temperature > 0` with `subframe.sampling_step.v1`, 2 slots x 50 ticks) -> 0 allocs
    let mut samp_mtp_sched = build_scheduler_with_ext(true, false, true);
    let samp_mtp_streams: Vec<_> = (0u32..2)
        .map(|i| {
            samp_mtp_sched
                .submit(SubmitRequest::new(
                    vec![300 + i, 301 + i, 302 + i, 303 + i],
                    SamplingParams {
                        max_tokens: 1024,
                        temperature: 0.7,
                        top_p: 0.95,
                        seed: Some(777 + u64::from(i)),
                        ignore_eos: true,
                    },
                ))
                .expect("submit samp_mtp")
        })
        .collect();
    samp_mtp_sched.tick().expect("samp_mtp warmup 1");
    samp_mtp_sched.tick().expect("samp_mtp warmup 2");

    let sampled_mtp_allocs = measure_allocs(|| {
        for _ in 0..50 {
            samp_mtp_sched.tick().expect("samp_mtp tick");
        }
    });
    assert_eq!(
        sampled_mtp_allocs, 0,
        "steady-state stochastic MTP tick() allocated {sampled_mtp_allocs} times"
    );
    drop(samp_mtp_streams);
    samp_mtp_sched.shutdown().expect("shutdown samp_mtp");

    eprintln!(
        "ZERO_ALLOC_SCHEDULER_RECEIPT: plain={plain_allocs} verify_replay={verify_allocs} mtp={mtp_allocs} sampled={sampled_allocs} sampled_mtp={sampled_mtp_allocs}"
    );
}

#[test]
fn custom_scheduler_policy_allocates_zero_bytes_in_steady_state() {
    use rk_scheduler::{DecodeRoute, DecodeRouteContext, DraftWidthContext, SchedulerPolicy};

    struct FixedCapPolicy {
        cap: u32,
        observations: AtomicUsize,
    }

    impl SchedulerPolicy for FixedCapPolicy {
        fn select_decode_route(&self, ctx: &DecodeRouteContext) -> DecodeRoute {
            if ctx.temperature > 0.0 {
                DecodeRoute::Sampled
            } else if ctx.has_ext_drafter && ctx.verify_max_draft_width > 0 {
                DecodeRoute::VerifyReplay
            } else {
                DecodeRoute::Plain
            }
        }

        fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
            ctx.default_width.min(self.cap)
        }

        fn on_verify_observation(&self, _drafted: u32, _accepted: u32, _verify_batch_size: usize) {
            self.observations.fetch_add(1, Ordering::Relaxed);
        }
    }

    let policy = Arc::new(FixedCapPolicy {
        cap: 3,
        observations: AtomicUsize::new(0),
    });
    // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 16,
            max_seq_len: 2048,
            ..Default::default()
        },
    )
    .expect("core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    let drafter = Some(core.load_drafter("mock/drafter", 14, 0).expect("drafter"));
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.enable_speculation = true;
    cfg.token_channel_capacity = 2048;
    cfg.scheduler_policy = Some(Arc::clone(&policy) as Arc<dyn SchedulerPolicy>);
    let mut sched = Scheduler::new(core, drafter, cfg, None).expect("scheduler");

    let streams: Vec<_> = (0u32..2)
        .map(|i| {
            sched
                .submit(SubmitRequest::new(
                    vec![10 + i, 20 + i, 30 + i, 40 + i],
                    SamplingParams {
                        max_tokens: 512,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit")
        })
        .collect();
    sched.tick().expect("warmup 1");
    sched.tick().expect("warmup 2");

    let allocs = measure_allocs(|| {
        for _ in 0..40 {
            sched.tick().expect("policy tick");
        }
    });
    assert_eq!(
        allocs, 0,
        "custom SchedulerPolicy allocated {allocs} times in steady-state tick()"
    );
    assert!(policy.observations.load(Ordering::Relaxed) >= 40);
    drop(streams);
    sched.shutdown().expect("shutdown");
}
