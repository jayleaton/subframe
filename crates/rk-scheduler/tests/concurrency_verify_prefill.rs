//! End-to-end regression tests for `rk-scheduler` concurrency & ragged-verify hardening:
//! 1. Bucketed multi-slot `VERIFY_REPLAY` shapes + `subframe.core_limits.v1` enforcement.
//! 2. Batched concurrent prefill + `draft_absorb` with `SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB`
//!    and serial fallback when absent, plus `max_prefill_tokens` / `max_logit_rows`.
//! 3. `CopyIndex::graft_tail` true trailing-context lookup and uncapping past `step1_width`
//!    while honoring `verify_max_draft_width`, `max_verify_tokens`, and `SchedulerPolicy` caps.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, SF_ABI_VERSION,
    SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB, SF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_EXT_CORE_LIMITS_V1, SF_OK, SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_PREFILL,
    SF_STEP_VERIFY_REPLAY, SfCore, SfCoreLimitsExtV1, SfCoreLimitsV1, SfCoreVtableV1,
    SfDraftLoadParams, SfDraftProposeInput, SfDraftProposeOutput, SfDrafter, SfDrafterDesc,
    SfExtensionHeader, SfStatus, SfStepInput, SfStepOutput, SfStepTelemetry, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    CopyIndex, DraftWidthContext, EngineConfig, FinishReason, SamplingParams, Scheduler,
    SchedulerConfig, SchedulerPolicy, SpecMode, SubmitRequest, TokenEvent,
};
use std::collections::BTreeSet;
use std::ffi::{CStr, c_char, c_void};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
enum TraceEvent {
    Prefill {
        num_slots: u32,
        total_tokens: u32,
        flags: u32,
    },
    Verify {
        num_slots: u32,
        total_tokens: u32,
        row_counts: Vec<u32>,
    },
    Absorb {
        num_slots: u32,
        counts: Vec<u32>,
    },
}

static SPY_LOCK: Mutex<()> = Mutex::new(());
static TRACE: Mutex<Vec<TraceEvent>> = Mutex::new(Vec::new());
static LIMIT_MAX_PREFILL: AtomicU32 = AtomicU32::new(0);
static LIMIT_MAX_VERIFY: AtomicU32 = AtomicU32::new(0);
static LIMIT_MAX_LOGIT_ROWS: AtomicU32 = AtomicU32::new(0);
static STRIP_BATCHED_ABSORB: AtomicBool = AtomicBool::new(false);
static FORCE_STEP1_WIDTH: AtomicU32 = AtomicU32::new(0);
static FORCE_GRAFT_PATTERN: AtomicBool = AtomicBool::new(false);

fn reset_spy(prefill: u32, verify: u32, logits: u32, strip_batched: bool, step1: u32) {
    LIMIT_MAX_PREFILL.store(prefill, Ordering::Release);
    LIMIT_MAX_VERIFY.store(verify, Ordering::Release);
    LIMIT_MAX_LOGIT_ROWS.store(logits, Ordering::Release);
    STRIP_BATCHED_ABSORB.store(strip_batched, Ordering::Release);
    FORCE_STEP1_WIDTH.store(step1, Ordering::Release);
    FORCE_GRAFT_PATTERN.store(false, Ordering::Release);
    TRACE.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn take_trace() -> Vec<TraceEvent> {
    std::mem::take(&mut *TRACE.lock().unwrap_or_else(|e| e.into_inner()))
}

unsafe extern "C" fn spy_step(
    core: *mut SfCore,
    step_in: *const SfStepInput,
    step_out: *mut SfStepOutput,
    telemetry: *mut SfStepTelemetry,
) -> SfStatus {
    if !step_in.is_null() {
        let sin = unsafe { &*step_in };
        let rows = if !sin.row_counts.is_null() && sin.num_slots > 0 {
            unsafe { std::slice::from_raw_parts(sin.row_counts, sin.num_slots as usize) }.to_vec()
        } else {
            Vec::new()
        };
        if let Ok(mut g) = TRACE.lock() {
            if sin.mode == SF_STEP_PREFILL {
                g.push(TraceEvent::Prefill {
                    num_slots: sin.num_slots,
                    total_tokens: sin.total_tokens,
                    flags: sin.flags,
                });
            } else if sin.mode == SF_STEP_VERIFY_REPLAY {
                g.push(TraceEvent::Verify {
                    num_slots: sin.num_slots,
                    total_tokens: sin.total_tokens,
                    row_counts: rows,
                });
            }
        }
    }
    unsafe { rk_mock_core::vtable().step.expect("step")(core, step_in, step_out, telemetry) }
}

unsafe extern "C" fn spy_draft_load(
    core: *mut SfCore,
    params: *const SfDraftLoadParams,
    out_drafter: *mut *mut SfDrafter,
    out_desc: *mut SfDrafterDesc,
) -> SfStatus {
    let st = unsafe {
        rk_mock_core::vtable().draft_load.expect("draft_load")(core, params, out_drafter, out_desc)
    };
    if st == SF_OK && !out_desc.is_null() {
        let desc = unsafe { &mut *out_desc };
        let mut flags = SF_DRAFTER_FLAG_EMITS_CONFIDENCES
            | SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
            | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT;
        if !STRIP_BATCHED_ABSORB.load(Ordering::Acquire) {
            flags |= SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB;
        }
        desc.drafter_flags = flags;
        let s1 = FORCE_STEP1_WIDTH.load(Ordering::Acquire);
        if s1 > 0 {
            desc.step1_width = s1.min(desc.max_draft_width);
        }
    }
    st
}

unsafe extern "C" fn spy_draft_absorb(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_ids: *const u32,
    accepted_counts: *const u32,
    num_slots: u32,
) -> SfStatus {
    if !accepted_counts.is_null() && num_slots > 0 {
        let counts =
            unsafe { std::slice::from_raw_parts(accepted_counts, num_slots as usize) }.to_vec();
        if let Ok(mut g) = TRACE.lock() {
            g.push(TraceEvent::Absorb { num_slots, counts });
        }
    }
    unsafe {
        rk_mock_core::vtable().draft_absorb.expect("draft_absorb")(
            core,
            drafter,
            slot_ids,
            accepted_counts,
            num_slots,
        )
    }
}

unsafe extern "C" fn spy_draft_propose(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    input: *const SfDraftProposeInput,
    output: *mut SfDraftProposeOutput,
) -> SfStatus {
    let st = unsafe {
        rk_mock_core::vtable().draft_propose.expect("draft_propose")(core, drafter, input, output)
    };
    if st == SF_OK
        && FORCE_GRAFT_PATTERN.load(Ordering::Acquire)
        && !input.is_null()
        && !output.is_null()
    {
        let (inp, out) = unsafe { (&*input, &mut *output) };
        let widths = unsafe { std::slice::from_raw_parts(out.out_widths, inp.num_slots as usize) };
        let mut cursor = 0usize;
        const PREFIX: [u32; 4] = [101, 102, 103, 104];
        for &w in widths {
            for j in 0..(w as usize) {
                let (tok, conf) = PREFIX
                    .get(j)
                    .map_or((770 + j as u32, 0.10f32), |&t| (t, 0.95f32));
                unsafe {
                    *out.out_draft_tokens.add(cursor + j) = tok;
                    if !out.out_confidences.is_null() {
                        *out.out_confidences.add(cursor + j) = conf;
                    }
                }
            }
            cursor += w as usize;
        }
    }
    st
}

unsafe extern "C" fn spy_query_limits(
    _core: *const SfCore,
    out_limits: *mut SfCoreLimitsV1,
) -> SfStatus {
    if out_limits.is_null() {
        return rk_abi::SF_ERR_INVALID_ARG;
    }
    unsafe {
        *out_limits = SfCoreLimitsV1 {
            struct_size: size_of::<SfCoreLimitsV1>() as u32,
            abi_version: SF_ABI_VERSION,
            max_verify_tokens: LIMIT_MAX_VERIFY.load(Ordering::Acquire),
            max_logit_rows: LIMIT_MAX_LOGIT_ROWS.load(Ordering::Acquire),
            max_prefill_tokens: LIMIT_MAX_PREFILL.load(Ordering::Acquire),
            flags: 0,
        };
    }
    SF_OK
}

static SPY_LIMITS_EXT: SfCoreLimitsExtV1 = SfCoreLimitsExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfCoreLimitsExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    core_query_limits: Some(spy_query_limits),
};

unsafe extern "C" fn spy_query_extension(name: *const c_char) -> *const c_void {
    if !name.is_null()
        && let Ok(s) = unsafe { CStr::from_ptr(name) }.to_str()
        && s == SF_EXT_CORE_LIMITS_V1
    {
        return core::ptr::from_ref(&SPY_LIMITS_EXT).cast::<c_void>();
    }
    unsafe { rk_mock_core::sf_core_query_extension_v1(name) }
}

fn spy_vtable() -> &'static SfCoreVtableV1 {
    static VTABLE: std::sync::OnceLock<SfCoreVtableV1> = std::sync::OnceLock::new();
    VTABLE.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.step = Some(spy_step);
        vt.draft_load = Some(spy_draft_load);
        vt.draft_absorb = Some(spy_draft_absorb);
        vt.draft_propose = Some(spy_draft_propose);
        vt
    })
}

fn run_spy_batch(
    max_batch: usize,
    spec_mode: SpecMode,
    draft_width: Option<u32>,
    prefill_chunk: usize,
    policy: Option<Arc<dyn SchedulerPolicy>>,
    prompts: &[Vec<u32>],
    max_tokens: u32,
) -> (Vec<Vec<u32>>, Vec<TraceEvent>) {
    let lib = unsafe {
        CoreLibrary::from_static_with_extensions(spy_vtable(), Some(spy_query_extension))
    }
    .expect("spy lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: (max_batch as u32).max(16),
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load weights");
    let drafter = draft_width.map(|w| core.load_drafter("mock/drafter", w, 0).expect("drafter"));

    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: max_batch,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 32 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = spec_mode;
    cfg.enable_speculation = spec_mode != SpecMode::Off;
    cfg.enable_prefix_cache = false;
    cfg.prefill_chunk_cold = prefill_chunk;
    cfg.prefill_chunk_mixed = prefill_chunk;
    cfg.scheduler_policy = policy;
    let mut sched = Scheduler::new(core, drafter, cfg, None).expect("scheduler");

    let streams: Vec<_> = prompts
        .iter()
        .map(|p| {
            sched
                .submit(SubmitRequest::new(
                    p.clone(),
                    SamplingParams {
                        max_tokens,
                        ignore_eos: true,
                        ..Default::default()
                    },
                ))
                .expect("submit")
        })
        .collect();
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let mut outputs = Vec::with_capacity(streams.len());
    for s in streams {
        let mut toks = Vec::new();
        let mut reason = None;
        while let Ok(ev) = s.recv() {
            match ev {
                TokenEvent::Token { token_id, .. } => toks.push(token_id),
                TokenEvent::Finished { reason: r, .. } => {
                    reason = Some(r);
                    break;
                }
                TokenEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(reason, Some(FinishReason::Length));
        assert_eq!(toks.len(), max_tokens as usize);
        outputs.push(toks);
    }
    sched.shutdown().expect("shutdown");
    (outputs, take_trace())
}

#[test]
fn concurrent_verify_burst_buckets_shapes_and_enforces_core_limits_with_parity() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prompts: Vec<Vec<u32>> = (0..8u32)
        .map(|i| (0..12u32).map(|k| 10 + i * 31 + k).collect())
        .collect();

    reset_spy(0, 0, 0, false, 0);
    let (baseline, _) = run_spy_batch(8, SpecMode::Off, None, 256, None, &prompts, 24);

    // 1A. c=8 burst with max_verify_tokens=64: canonical uniform buckets, compact shapes, parity.
    reset_spy(0, 64, 64, false, 7);
    let (got64, trace64) = run_spy_batch(8, SpecMode::Draft, Some(7), 256, None, &prompts, 24);
    assert_eq!(got64, baseline);
    let mut shapes64 = BTreeSet::new();
    let mut saw_c8_uniform = false;
    for ev in &trace64 {
        if let TraceEvent::Verify {
            num_slots,
            total_tokens,
            row_counts,
        } = ev
        {
            assert!(*total_tokens <= 64, "exceeded max_verify_tokens=64: {ev:?}");
            if *num_slots > 1 {
                assert_eq!(
                    *total_tokens % *num_slots,
                    0,
                    "non-canonical bucket: {ev:?}"
                );
                shapes64.insert((*num_slots, *total_tokens));
            }
            if *num_slots == 8
                && row_counts.len() == 8
                && row_counts.iter().all(|&r| r == row_counts[0] && r > 1)
            {
                saw_c8_uniform = true;
            }
        }
    }
    assert!(saw_c8_uniform, "expected uniform c=8 verify step in trace");
    assert!(
        shapes64.len() <= 8,
        "shape cardinality too high: {shapes64:?}"
    );

    // 1B. Tighter max_verify_tokens=40 on c=8 burst.
    reset_spy(0, 40, 40, false, 7);
    let (got40, trace40) = run_spy_batch(8, SpecMode::Draft, Some(7), 256, None, &prompts, 20);
    for (g, b) in got40.iter().zip(baseline.iter()) {
        assert_eq!(g.as_slice(), &b[..20]);
    }
    for ev in trace40 {
        if let TraceEvent::Verify {
            num_slots,
            total_tokens,
            ..
        } = ev
        {
            assert!(total_tokens <= 40);
            if num_slots > 1 {
                assert_eq!(total_tokens % num_slots, 0);
            }
        }
    }

    // 1C. Tiny max_verify_tokens=4 with c=6 -> sub-batches cleanly without exceeding cap.
    reset_spy(0, 4, 4, false, 7);
    let (got4, trace4) = run_spy_batch(6, SpecMode::Draft, Some(7), 256, None, &prompts[..6], 12);
    for (g, b) in got4.iter().zip(baseline[..6].iter()) {
        assert_eq!(g.as_slice(), &b[..12]);
    }
    let mut saw_verify = false;
    for ev in trace4 {
        if let TraceEvent::Verify {
            num_slots,
            total_tokens,
            ..
        } = ev
        {
            saw_verify = true;
            assert!(num_slots <= 4 && total_tokens <= 4);
        }
    }
    assert!(saw_verify);
}

#[test]
fn batched_prefill_absorb_batches_concurrent_prefill_and_enforces_max_prefill_tokens() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prompts: Vec<Vec<u32>> = (0..4u32)
        .map(|i| (0..30u32).map(|k| 200 + i * 40 + k).collect())
        .collect();

    reset_spy(0, 0, 0, false, 0);
    let (baseline, _) = run_spy_batch(4, SpecMode::Off, None, 16, None, &prompts, 8);

    // 2A. With BATCHED_PREFILL_ABSORB: 4-slot batched prefill + paired 4-slot draft_absorb.
    reset_spy(0, 0, 0, false, 7);
    let (got_b, trace_b) = run_spy_batch(4, SpecMode::Draft, Some(7), 16, None, &prompts, 8);
    assert_eq!(got_b, baseline);
    let (mut batched_prefills, mut batched_absorbs, mut absorbed_toks, mut in_verify) =
        (0usize, 0usize, 0u32, false);
    for ev in &trace_b {
        match ev {
            TraceEvent::Prefill { num_slots, .. } if *num_slots == 4 => batched_prefills += 1,
            TraceEvent::Absorb { num_slots, counts } if !in_verify => {
                if *num_slots == 4 {
                    batched_absorbs += 1;
                }
                absorbed_toks += counts.iter().sum::<u32>();
            }
            TraceEvent::Verify { .. } => in_verify = true,
            _ => {}
        }
    }
    assert!(
        batched_prefills >= 2,
        "expected >=2 batched 4-slot prefills: {trace_b:?}"
    );
    assert!(
        batched_absorbs >= 2,
        "expected >=2 batched 4-slot absorbs: {trace_b:?}"
    );
    assert_eq!(
        absorbed_toks, 120,
        "all 4*30 prompt tokens must be absorbed"
    );

    // 2B. Without BATCHED_PREFILL_ABSORB: strict serial 1-slot prefill + absorb fallback.
    reset_spy(0, 0, 0, true, 7);
    let (got_s, trace_s) = run_spy_batch(4, SpecMode::Draft, Some(7), 16, None, &prompts, 8);
    assert_eq!(got_s, baseline);
    let mut in_verify_s = false;
    for ev in &trace_s {
        match ev {
            TraceEvent::Prefill { num_slots, .. } => assert_eq!(*num_slots, 1),
            TraceEvent::Absorb { num_slots, .. } if !in_verify_s => assert_eq!(*num_slots, 1),
            TraceEvent::Verify { .. } => in_verify_s = true,
            _ => {}
        }
    }

    // 2C. Core limits max_prefill_tokens=24 + max_logit_rows=2 enforced on batched prefill.
    reset_spy(24, 0, 2, false, 7);
    let (got_l, trace_l) = run_spy_batch(4, SpecMode::Draft, Some(7), 64, None, &prompts, 6);
    for (g, b) in got_l.iter().zip(baseline.iter()) {
        assert_eq!(g.as_slice(), &b[..6]);
    }
    for ev in trace_l {
        if let TraceEvent::Prefill {
            num_slots,
            total_tokens,
            flags,
        } = ev
        {
            assert!(
                total_tokens <= 24,
                "exceeded max_prefill_tokens=24: {total_tokens}"
            );
            if (flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) == 0 {
                assert!(
                    num_slots <= 2,
                    "final prefill exceeded max_logit_rows=2: {num_slots}"
                );
            }
        }
    }
}

#[test]
fn copy_index_graft_tail_uses_true_context_and_extends_past_step1_width() {
    let mut ci = CopyIndex::with_capacity(256);
    let mut hist = vec![100u32, 101, 102, 103];
    hist.extend(200u32..212);
    hist.extend_from_slice(&[900, 901, 902]);
    ci.push_slice(&hist);

    // Anchor=100, keep_len=3 ([101,102,103]) -> true 4-gram [100,101,102,103] grafts to width 15.
    let mut draft = [0u32; 15];
    draft[0..7].copy_from_slice(&[101, 102, 103, 777, 778, 779, 780]);
    let confs = [0.95f32, 0.92, 0.90, 0.10, 0.10, 0.10, 0.10];
    let width = ci.graft_tail(100, &mut draft, 7, 15, Some(&confs), 0.45);
    assert_eq!(width, 15);
    assert_eq!(
        &draft[..15],
        &[
            101, 102, 103, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211
        ]
    );

    // keep_len=1 spans [history[rev(1)], history[rev(0)], anchor, draft[0]].
    let mut ci1 = CopyIndex::with_capacity(256);
    ci1.push_slice(&[50, 51, 52, 53, 60, 61, 62, 63, 64, 65, 66, 67, 50, 51]);
    let mut d1 = [0u32; 12];
    d1[0..2].copy_from_slice(&[53, 999]);
    let w1 = ci1.graft_tail(52, &mut d1, 2, 12, Some(&[0.9, 0.1]), 0.45);
    assert_eq!(w1, 11);
    assert_eq!(&d1[..11], &[53, 60, 61, 62, 63, 64, 65, 66, 67, 50, 51]);
}

struct CapDraftPolicy(u32);
impl SchedulerPolicy for CapDraftPolicy {
    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width.min(self.0)
    }
}

#[test]
fn scheduler_copy_graft_extends_beyond_step1_width_while_respecting_caps_and_policy() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rep = vec![101u32, 102, 103, 104];
    rep.extend(200u32..216);
    rep.extend_from_slice(&[300, 301, 302, 303]);
    let prompts = [rep];

    reset_spy(0, 0, 0, false, 0);
    let (baseline, _) = run_spy_batch(1, SpecMode::Off, None, 256, None, &prompts, 20);

    // step1_width=7, verify_max_draft_width=14: CopyIndex::graft_tail must extend past 7 to 14.
    reset_spy(0, 0, 0, false, 7);
    FORCE_GRAFT_PATTERN.store(true, Ordering::Release);
    let (got, trace) = run_spy_batch(1, SpecMode::Draft, Some(14), 256, None, &prompts, 20);
    assert_eq!(got, baseline);
    let first_rows = trace
        .iter()
        .find_map(|ev| match ev {
            TraceEvent::Verify { row_counts, .. } => row_counts.first().copied(),
            _ => None,
        })
        .expect("expected VERIFY_REPLAY");
    assert_eq!(
        first_rows, 15,
        "step 1 graft_tail must extend beyond step1_width=7 to full width 14 (15 rows)"
    );

    // max_verify_tokens=11 still bounds graft_tail to <=11 rows (draft <=10).
    reset_spy(0, 11, 11, false, 7);
    FORCE_GRAFT_PATTERN.store(true, Ordering::Release);
    let (got_l, trace_l) = run_spy_batch(1, SpecMode::Draft, Some(14), 256, None, &prompts, 20);
    assert_eq!(got_l, baseline);
    for ev in trace_l {
        if let TraceEvent::Verify { total_tokens, .. } = ev {
            assert!(total_tokens <= 11);
        }
    }

    // Custom SchedulerPolicy capping select_draft_width=3 keeps graft_tail <=3 (rows <=4).
    reset_spy(0, 0, 0, false, 7);
    FORCE_GRAFT_PATTERN.store(true, Ordering::Release);
    let (got_p, trace_p) = run_spy_batch(
        1,
        SpecMode::Draft,
        Some(14),
        256,
        Some(Arc::new(CapDraftPolicy(3))),
        &prompts,
        20,
    );
    assert_eq!(got_p, baseline);
    for ev in trace_p {
        if let TraceEvent::Verify { row_counts, .. } = ev {
            assert!(row_counts.iter().all(|&r| r <= 4));
        }
    }
}
