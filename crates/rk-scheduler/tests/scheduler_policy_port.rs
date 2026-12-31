//! Tests proving the `SchedulerPolicy` port cleanly controls admission ordering, prefill chunk
//! budgets, decode routing (with capability safety rails), and speculative draft widths.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{
    AdmissionContext, DecodeRoute, DecodeRouteContext, DraftWidthContext, EngineConfig,
    SamplingParams, Scheduler, SchedulerConfig, SchedulerPolicy, SpecMode, SubmitRequest,
    WaitingCandidate,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

fn build_scheduler(
    max_batch_size: usize,
    with_drafter: bool,
    spec_mode: SpecMode,
    policy: Arc<dyn SchedulerPolicy>,
) -> Scheduler {
    // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 16,
            max_seq_len: 1024,
            ..Default::default()
        },
    )
    .expect("create core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load weights");
    let drafter = with_drafter.then(|| core.load_drafter("mock/drafter", 14, 0).expect("drafter"));

    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = spec_mode;
    cfg.enable_speculation = spec_mode != SpecMode::Off;
    cfg.scheduler_policy = Some(policy);
    Scheduler::new(core, drafter, cfg, None).expect("scheduler")
}

struct ShortestPromptFirstPolicy;

impl SchedulerPolicy for ShortestPromptFirstPolicy {
    fn select_next_admission(
        &self,
        ctx: &AdmissionContext,
        candidates: &[WaitingCandidate],
    ) -> Option<usize> {
        candidates
            .iter()
            .filter(|c| {
                ctx.active_count == 0
                    || ctx.active_context_tokens + c.prompt_tokens <= ctx.max_context_tokens
            })
            .min_by_key(|c| c.prompt_tokens)
            .map(|c| c.index)
    }

    fn prefill_chunk_budget(
        &self,
        _has_active_decode: bool,
        _cold_default: usize,
        _mixed_default: usize,
    ) -> usize {
        2
    }
}

#[test]
fn custom_policy_controls_admission_order_and_prefill_chunk_budget() {
    let mut sched = build_scheduler(1, false, SpecMode::Off, Arc::new(ShortestPromptFirstPolicy));

    // Enqueue a long prompt first, then a short prompt second.
    let long_stream = sched
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            SamplingParams {
                max_tokens: 4,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit long");
    let short_stream = sched
        .submit(SubmitRequest::new(
            vec![10, 11, 12],
            SamplingParams {
                max_tokens: 2,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit short");

    // Tick 1 admits the shorter request ahead of the longer one, and chunk_budget=2 splits the
    // 3-token prompt across two ticks before decode finishes.
    sched.tick().expect("tick 1");
    assert_eq!(sched.active_request_ids(), vec![short_stream.request_id()]);
    assert!(
        short_stream.try_recv().is_err(),
        "3-token prompt with chunk_budget=2 must not emit first token on tick 1"
    );

    // Tick 2 finishes prefill for short_stream and emits token 1; tick 3 emits token 2 and retires.
    sched.tick().expect("tick 2");
    sched.tick().expect("tick 3");
    let short_done = short_stream.collect().expect("short collect");
    assert_eq!(short_done.generated_tokens, 2);

    // Subsequent ticks drain long_stream cleanly.
    while sched.has_pending_work() {
        sched.tick().expect("drain long");
    }
    let long_done = long_stream.collect().expect("long collect");
    assert_eq!(long_done.generated_tokens, 4);
    assert_ne!(short_done.request_id, long_done.request_id);
    sched.shutdown().expect("shutdown");
}

struct CappedDraftPolicy {
    max_width: u32,
    force_plain: bool,
    max_observed_draft: AtomicU32,
    verify_observations: AtomicUsize,
}

impl SchedulerPolicy for CappedDraftPolicy {
    fn select_decode_route(&self, ctx: &DecodeRouteContext) -> DecodeRoute {
        if self.force_plain {
            // Even when forcing Plain on a stochastic request, Scheduler must safely clamp to Sampled.
            DecodeRoute::Plain
        } else if ctx.temperature > 0.0 {
            DecodeRoute::Sampled
        } else {
            DecodeRoute::VerifyReplay
        }
    }

    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width.min(self.max_width)
    }

    fn on_verify_observation(&self, drafted: u32, _accepted: u32, _verify_batch_size: usize) {
        self.verify_observations.fetch_add(1, Ordering::Relaxed);
        self.max_observed_draft
            .fetch_max(drafted, Ordering::Relaxed);
    }
}

#[test]
fn custom_policy_caps_draft_width_and_receives_verify_observations() {
    let policy = Arc::new(CappedDraftPolicy {
        max_width: 2,
        force_plain: false,
        max_observed_draft: AtomicU32::new(0),
        verify_observations: AtomicUsize::new(0),
    });
    let mut sched = build_scheduler(
        2,
        true,
        SpecMode::Draft,
        Arc::clone(&policy) as Arc<dyn SchedulerPolicy>,
    );

    let stream = sched
        .submit(SubmitRequest::new(
            vec![5, 6, 7, 8],
            SamplingParams {
                max_tokens: 16,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit");
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let done = stream.collect().expect("collect");
    assert_eq!(done.generated_tokens, 16);
    assert!(policy.verify_observations.load(Ordering::Relaxed) >= 1);
    assert!(
        policy.max_observed_draft.load(Ordering::Relaxed) <= 2,
        "policy capped draft width to 2, observed {}",
        policy.max_observed_draft.load(Ordering::Relaxed)
    );
    sched.shutdown().expect("shutdown");
}

#[test]
fn custom_policy_can_force_plain_and_scheduler_clamps_stochastic_routes_safely() {
    let policy = Arc::new(CappedDraftPolicy {
        max_width: 4,
        force_plain: true,
        max_observed_draft: AtomicU32::new(0),
        verify_observations: AtomicUsize::new(0),
    });
    let mut sched = build_scheduler(
        2,
        true,
        SpecMode::Auto,
        Arc::clone(&policy) as Arc<dyn SchedulerPolicy>,
    );

    let greedy = sched
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 8,
                temperature: 0.0,
                ignore_eos: true,
                ..Default::default()
            },
        ))
        .expect("submit greedy");
    let sampled = sched
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 8,
                temperature: 0.8,
                top_p: 0.95,
                seed: Some(42),
                ignore_eos: true,
            },
        ))
        .expect("submit sampled");

    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let g_done = greedy.collect().expect("greedy");
    let s_done = sampled.collect().expect("sampled");
    assert_eq!(g_done.generated_tokens, 8);
    assert_eq!(g_done.spec_drafted, 0, "forced Plain must not speculate");
    assert_eq!(s_done.generated_tokens, 8);
    assert_eq!(policy.verify_observations.load(Ordering::Relaxed), 0);
    sched.shutdown().expect("shutdown");
}

struct AlwaysSpeculatePolicy {
    route: DecodeRoute,
    verify_observations: AtomicUsize,
}

impl SchedulerPolicy for AlwaysSpeculatePolicy {
    fn select_decode_route(&self, _ctx: &DecodeRouteContext) -> DecodeRoute {
        self.route
    }

    fn on_verify_observation(&self, _drafted: u32, _accepted: u32, _verify_batch_size: usize) {
        self.verify_observations.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn custom_policy_cannot_force_speculation_when_slot_disallows_it() {
    for route in [DecodeRoute::VerifyReplay, DecodeRoute::NativeMtp] {
        let policy = Arc::new(AlwaysSpeculatePolicy {
            route,
            verify_observations: AtomicUsize::new(0),
        });
        let mut sched = build_scheduler(
            2,
            true,
            SpecMode::Auto,
            Arc::clone(&policy) as Arc<dyn SchedulerPolicy>,
        );

        let mut greedy_req = SubmitRequest::new(
            vec![11, 12, 13, 14],
            SamplingParams {
                max_tokens: 8,
                temperature: 0.0,
                ignore_eos: true,
                ..Default::default()
            },
        );
        greedy_req.allow_speculation = false;

        let mut sampled_req = SubmitRequest::new(
            vec![11, 12, 13, 14],
            SamplingParams {
                max_tokens: 8,
                temperature: 0.7,
                top_p: 0.95,
                seed: Some(7),
                ignore_eos: true,
            },
        );
        sampled_req.allow_speculation = false;

        let g_stream = sched.submit(greedy_req).expect("submit greedy");
        let s_stream = sched.submit(sampled_req).expect("submit sampled");
        while sched.has_pending_work() {
            sched.tick().expect("tick");
        }

        let g_done = g_stream.collect().expect("greedy collect");
        let s_done = s_stream.collect().expect("sampled collect");
        assert_eq!(g_done.generated_tokens, 8);
        assert_eq!(
            g_done.spec_drafted, 0,
            "route {route:?} must not speculate on greedy slot with allow_speculation=false"
        );
        assert_eq!(s_done.generated_tokens, 8);
        assert_eq!(
            s_done.spec_drafted, 0,
            "route {route:?} must not speculate on sampled slot with allow_speculation=false"
        );
        assert_eq!(policy.verify_observations.load(Ordering::Relaxed), 0);
        sched.shutdown().expect("shutdown");
    }
}

#[test]
fn sampled_verify_replay_is_bit_exact_with_non_speculative_sampled_decode() {
    use rk_scheduler::DefaultSchedulerPolicy;

    let run = |mode: SpecMode, with_drafter: bool| {
        let mut sched = build_scheduler(2, with_drafter, mode, Arc::new(DefaultSchedulerPolicy));
        let stream = sched
            .submit(SubmitRequest::new(
                vec![7, 11, 13, 17, 19],
                SamplingParams {
                    max_tokens: 24,
                    temperature: 0.7,
                    top_p: 0.95,
                    seed: Some(4242),
                    ignore_eos: true,
                },
            ))
            .expect("submit");
        while sched.has_pending_work() {
            sched.tick().expect("tick");
        }
        let done = stream.collect().expect("collect");
        sched.shutdown().expect("shutdown");
        done
    };

    let base = run(SpecMode::Off, false);
    let spec = run(SpecMode::Draft, true);
    assert_eq!(base.generated_tokens, 24);
    assert_eq!(spec.generated_tokens, 24);
    assert_eq!(base.tokens, spec.tokens);
    assert!(
        spec.spec_drafted > 0,
        "expected sampled VerifyReplay to draft"
    );
}
