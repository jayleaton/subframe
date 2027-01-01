//! Regression tests for PR #67 review findings:
//! 1. Custom `SchedulerPolicy::select_draft_width` caps are never bypassed by `CopyIndex`
//!    grafting/copying even when `default_width <= policy_cap`, while explicit
//!    `select_graft_width` overrides remain supported.
//! 2. `subframe.core_limits.v1` caps (`max_logit_rows`, `max_prefill_tokens`, `max_verify_tokens`)
//!    are enforced across plain/sampled/MTP `SF_STEP_DECODE` and `Scheduler::teacher_force`.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, SF_ABI_VERSION,
    SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB, SF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_EXT_CORE_LIMITS_V1, SF_OK, SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS,
    SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, SfCore,
    SfCoreLimitsExtV1, SfCoreLimitsV1, SfCoreVtableV1, SfDraftLoadParams, SfDraftProposeInput,
    SfDraftProposeOutput, SfDrafter, SfDrafterDesc, SfExtensionHeader, SfStatus, SfStepInput,
    SfStepOutput, SfStepTelemetry, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    DraftWidthContext, EngineConfig, FinishReason, SamplingParams, Scheduler, SchedulerConfig,
    SchedulerPolicy, SpecMode, SubmitRequest, TeacherForceMode, TeacherForceRequest, TokenEvent,
};
use std::ffi::{CStr, c_char, c_void};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
struct StepRecord {
    mode: u32,
    flags: u32,
    num_slots: u32,
    total_tokens: u32,
    row_counts: Vec<u32>,
}

static SPY_LOCK: Mutex<()> = Mutex::new(());
static STEPS: Mutex<Vec<StepRecord>> = Mutex::new(Vec::new());
static LIM_PREFILL: AtomicU32 = AtomicU32::new(0);
static LIM_VERIFY: AtomicU32 = AtomicU32::new(0);
static LIM_LOGITS: AtomicU32 = AtomicU32::new(0);
static FORCE_STEP1: AtomicU32 = AtomicU32::new(0);
static FORCE_GRAFT_HIT: AtomicBool = AtomicBool::new(false);

fn reset_spy(prefill: u32, verify: u32, logits: u32, step1: u32, graft_hit: bool) {
    LIM_PREFILL.store(prefill, Ordering::Release);
    LIM_VERIFY.store(verify, Ordering::Release);
    LIM_LOGITS.store(logits, Ordering::Release);
    FORCE_STEP1.store(step1, Ordering::Release);
    FORCE_GRAFT_HIT.store(graft_hit, Ordering::Release);
    STEPS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn take_steps() -> Vec<StepRecord> {
    std::mem::take(&mut *STEPS.lock().unwrap_or_else(|e| e.into_inner()))
}

unsafe extern "C" fn spy_step(
    core: *mut SfCore,
    step_in: *const SfStepInput,
    step_out: *mut SfStepOutput,
    telemetry: *mut SfStepTelemetry,
) -> SfStatus {
    if !step_in.is_null() {
        let sin = unsafe { &*step_in };
        let row_counts = if !sin.row_counts.is_null() && sin.num_slots > 0 {
            unsafe { std::slice::from_raw_parts(sin.row_counts, sin.num_slots as usize) }.to_vec()
        } else {
            Vec::new()
        };
        if let Ok(mut g) = STEPS.lock() {
            g.push(StepRecord {
                mode: sin.mode,
                flags: sin.flags,
                num_slots: sin.num_slots,
                total_tokens: sin.total_tokens,
                row_counts,
            });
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
        desc.drafter_flags = SF_DRAFTER_FLAG_EMITS_CONFIDENCES
            | SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
            | SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB
            | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT;
        let s1 = FORCE_STEP1.load(Ordering::Acquire);
        if s1 > 0 {
            desc.step1_width = s1.min(desc.max_draft_width);
        }
    }
    st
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
        && FORCE_GRAFT_HIT.load(Ordering::Acquire)
        && !input.is_null()
        && !output.is_null()
    {
        let (inp, out) = unsafe { (&*input, &mut *output) };
        let widths = unsafe { std::slice::from_raw_parts(out.out_widths, inp.num_slots as usize) };
        let mut cursor = 0usize;
        // 2-gram [101, 102] appears in `rep` followed by 16 tokens so CopyIndex always hits even
        // when `w <= 3` (keep_len = 2, confs = [0.95, 0.95, 0.10, ...]).
        const PREFIX: [u32; 2] = [101, 102];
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
            max_verify_tokens: LIM_VERIFY.load(Ordering::Acquire),
            max_logit_rows: LIM_LOGITS.load(Ordering::Acquire),
            max_prefill_tokens: LIM_PREFILL.load(Ordering::Acquire),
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
        vt.draft_propose = Some(spy_draft_propose);
        vt
    })
}

fn build_spy_scheduler(
    max_batch: usize,
    spec_mode: SpecMode,
    draft_width: Option<u32>,
    policy: Option<Arc<dyn SchedulerPolicy>>,
) -> Scheduler {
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
    cfg.prefill_chunk_cold = 64;
    cfg.prefill_chunk_mixed = 64;
    cfg.scheduler_policy = policy;
    Scheduler::new(core, drafter, cfg, None).expect("scheduler")
}

fn run_prompts(
    sched: &mut Scheduler,
    prompts: &[Vec<u32>],
    params: SamplingParams,
) -> Vec<Vec<u32>> {
    let streams: Vec<_> = prompts
        .iter()
        .map(|p| {
            sched
                .submit(SubmitRequest::new(p.clone(), params))
                .expect("submit")
        })
        .collect();
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let mut out = Vec::with_capacity(streams.len());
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
        assert_eq!(toks.len(), params.max_tokens as usize);
        out.push(toks);
    }
    out
}

struct CapDraftPolicy(u32);
impl SchedulerPolicy for CapDraftPolicy {
    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width.min(self.0)
    }
}

struct FixedDraftPolicy(u32);
impl SchedulerPolicy for FixedDraftPolicy {
    fn select_draft_width(&self, _ctx: &DraftWidthContext) -> u32 {
        self.0
    }
}

struct ExplicitUncappedGraftPolicy(u32);
impl SchedulerPolicy for ExplicitUncappedGraftPolicy {
    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width.min(self.0)
    }

    fn select_graft_width(&self, ctx: &DraftWidthContext, desired: u32) -> u32 {
        if desired == 0 { 0 } else { ctx.max_draft_width }
    }
}

#[test]
fn custom_policy_cap_holds_when_default_width_at_or_below_cap_with_copy_hit() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rep = vec![101u32, 102];
    rep.extend(200u32..216);
    rep.extend_from_slice(&[300, 301, 302, 303]);
    let prompts = [rep];
    let greedy = SamplingParams {
        max_tokens: 20,
        ignore_eos: true,
        ..Default::default()
    };

    reset_spy(0, 0, 0, 0, false);
    let mut base = build_spy_scheduler(1, SpecMode::Off, None, None);
    let baseline = run_prompts(&mut base, &prompts, greedy);
    base.shutdown().expect("shutdown");

    // 1. step1_width == 3 == cap: `default_width == desired == 3`, CopyIndex matches [101, 102]
    //    with 16 continuation tokens. CapDraftPolicy(3) must NEVER exceed 3 drafts (4 rows).
    reset_spy(0, 0, 0, 3, true);
    let mut s_cap = build_spy_scheduler(
        1,
        SpecMode::Draft,
        Some(14),
        Some(Arc::new(CapDraftPolicy(3))),
    );
    let got_cap = run_prompts(&mut s_cap, &prompts, greedy);
    s_cap.shutdown().expect("shutdown");
    assert_eq!(got_cap, baseline);
    let cap_steps = take_steps();
    let mut saw_verify = false;
    for st in &cap_steps {
        if st.mode == SF_STEP_VERIFY_REPLAY {
            saw_verify = true;
            assert!(
                st.row_counts.iter().all(|&r| r <= 4),
                "CapDraftPolicy(3) bypassed when default_width<=3: {st:?}"
            );
        }
    }
    assert!(saw_verify);

    // 2. FixedDraftPolicy(4) with step1_width=3 (`desired = 4 > default_width = 3`): must stay <= 5 rows.
    reset_spy(0, 0, 0, 3, true);
    let mut s_fix = build_spy_scheduler(
        1,
        SpecMode::Draft,
        Some(14),
        Some(Arc::new(FixedDraftPolicy(4))),
    );
    let got_fix = run_prompts(&mut s_fix, &prompts, greedy);
    s_fix.shutdown().expect("shutdown");
    assert_eq!(got_fix, baseline);
    for st in take_steps() {
        if st.mode == SF_STEP_VERIFY_REPLAY {
            assert!(
                st.row_counts.iter().all(|&r| r <= 5),
                "FixedDraftPolicy(4) bypassed by graft_tail: {st:?}"
            );
        }
    }

    // 3. Explicit `select_graft_width` override allows custom policy to opt into full CopyIndex grafting.
    reset_spy(0, 0, 0, 3, true);
    let mut s_opt = build_spy_scheduler(
        1,
        SpecMode::Draft,
        Some(14),
        Some(Arc::new(ExplicitUncappedGraftPolicy(3))),
    );
    let got_opt = run_prompts(&mut s_opt, &prompts, greedy);
    s_opt.shutdown().expect("shutdown");
    assert_eq!(got_opt, baseline);
    let first_rows = take_steps()
        .into_iter()
        .find_map(|st| (st.mode == SF_STEP_VERIFY_REPLAY).then(|| st.row_counts[0]))
        .expect("expected verify step");
    assert_eq!(
        first_rows, 15,
        "explicit select_graft_width override should reach full verify_max_draft_width (15 rows)"
    );
}

#[test]
fn core_limits_enforced_across_plain_sampled_mtp_decode_and_teacher_force() {
    let _guard = SPY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prompts: Vec<Vec<u32>> = (0..6u32)
        .map(|i| (0..8u32).map(|k| 10 + i * 20 + k).collect())
        .collect();
    let greedy = SamplingParams {
        max_tokens: 10,
        ignore_eos: true,
        ..Default::default()
    };
    let sampled = SamplingParams {
        max_tokens: 10,
        temperature: 0.8,
        top_p: 0.95,
        seed: Some(42),
        ignore_eos: true,
    };

    // Un-limited baselines.
    reset_spy(0, 0, 0, 0, false);
    let mut b_plain = build_spy_scheduler(6, SpecMode::Off, None, None);
    let base_greedy = run_prompts(&mut b_plain, &prompts, greedy);
    b_plain.shutdown().expect("shutdown");

    reset_spy(0, 0, 0, 0, false);
    let mut b_samp = build_spy_scheduler(6, SpecMode::Off, None, None);
    let base_sampled = run_prompts(&mut b_samp, &prompts, sampled);
    b_samp.shutdown().expect("shutdown");

    // 1. Plain decode with c=6 and max_logit_rows=2 -> every SF_STEP_DECODE has num_slots <= 2.
    reset_spy(0, 0, 2, 0, false);
    let mut s_plain = build_spy_scheduler(6, SpecMode::Off, None, None);
    let got_plain = run_prompts(&mut s_plain, &prompts, greedy);
    s_plain.shutdown().expect("shutdown");
    assert_eq!(got_plain, base_greedy);
    let plain_steps = take_steps();
    assert!(plain_steps.iter().any(|s| s.mode == SF_STEP_DECODE));
    for s in plain_steps {
        if s.mode == SF_STEP_DECODE {
            assert!(
                s.num_slots <= 2 && s.total_tokens <= 2,
                "plain decode exceeded cap: {s:?}"
            );
        }
    }

    // 2. Sampled decode with c=6 and max_logit_rows=2 -> num_slots <= 2 and bit-exact parity.
    reset_spy(0, 0, 2, 0, false);
    let mut s_samp = build_spy_scheduler(6, SpecMode::Off, None, None);
    let got_samp = run_prompts(&mut s_samp, &prompts, sampled);
    s_samp.shutdown().expect("shutdown");
    assert_eq!(got_samp, base_sampled);
    let samp_steps = take_steps();
    assert!(samp_steps.iter().any(|s| s.mode == SF_STEP_DECODE));
    for s in samp_steps {
        if s.mode == SF_STEP_DECODE {
            assert!(
                s.num_slots <= 2 && s.total_tokens <= 2,
                "sampled decode exceeded cap: {s:?}"
            );
        }
    }

    // 3. Native MTP decode with c=6 and max_logit_rows=2 -> num_slots <= 2 and greedy parity.
    reset_spy(0, 0, 2, 0, false);
    let mut s_mtp = build_spy_scheduler(6, SpecMode::Mtp, None, None);
    let got_mtp = run_prompts(&mut s_mtp, &prompts, greedy);
    s_mtp.shutdown().expect("shutdown");
    assert_eq!(got_mtp, base_greedy);
    let mtp_steps = take_steps();
    assert!(mtp_steps.iter().any(|s| s.mode == SF_STEP_DECODE));
    for s in mtp_steps {
        if s.mode == SF_STEP_DECODE {
            assert!(
                s.num_slots <= 2 && s.total_tokens <= 2,
                "MTP decode exceeded cap: {s:?}"
            );
        }
    }

    // 4. `Scheduler::teacher_force` under tight SfCoreLimitsV1:
    //    max_prefill_tokens=10, max_logit_rows=6, max_verify_tokens=5.
    let tf_tokens: Vec<u32> = (100u32..132).collect();
    let mut tf_prefill_req =
        TeacherForceRequest::new(tf_tokens.clone(), TeacherForceMode::Prefill, 8);
    tf_prefill_req.eval_start = Some(14);
    let mut tf_verify_req = TeacherForceRequest::new(tf_tokens, TeacherForceMode::Verify16, 8);
    tf_verify_req.eval_start = Some(12);

    reset_spy(0, 0, 0, 0, false);
    let mut b_tf = build_spy_scheduler(2, SpecMode::Off, None, None);
    let base_tf_prefill = b_tf
        .teacher_force(tf_prefill_req.clone())
        .expect("base tf prefill");
    let base_tf_verify = b_tf
        .teacher_force(tf_verify_req.clone())
        .expect("base tf verify");
    b_tf.shutdown().expect("shutdown");

    reset_spy(10, 5, 6, 0, false);
    let mut l_tf = build_spy_scheduler(2, SpecMode::Off, None, None);
    let got_tf_prefill = l_tf.teacher_force(tf_prefill_req).expect("lim tf prefill");
    let tf_prefill_steps = take_steps();
    assert_eq!(got_tf_prefill.top_ids, base_tf_prefill.top_ids);
    assert_eq!(got_tf_prefill.top_logits, base_tf_prefill.top_logits);
    assert_eq!(got_tf_prefill.row_lse, base_tf_prefill.row_lse);
    for s in tf_prefill_steps {
        if s.mode == SF_STEP_PREFILL {
            assert!(
                s.total_tokens <= 10,
                "teacher_force warmup/prefill exceeded max_prefill_tokens=10: {s:?}"
            );
            if (s.flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0 {
                assert!(
                    s.total_tokens <= 6,
                    "teacher_force ALL_ROW_LOGITS exceeded max_logit_rows=6: {s:?}"
                );
            }
            if (s.flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0 {
                assert!(s.total_tokens <= 10);
            }
        }
    }

    let got_tf_verify = l_tf.teacher_force(tf_verify_req).expect("lim tf verify");
    l_tf.shutdown().expect("shutdown");
    let tf_verify_steps = take_steps();
    assert_eq!(got_tf_verify.top_ids, base_tf_verify.top_ids);
    assert_eq!(got_tf_verify.top_logits, base_tf_verify.top_logits);
    assert_eq!(got_tf_verify.row_lse, base_tf_verify.row_lse);
    assert!(
        tf_verify_steps
            .iter()
            .any(|s| s.mode == SF_STEP_VERIFY_REPLAY)
    );
    for s in tf_verify_steps {
        if s.mode == SF_STEP_PREFILL {
            assert!(
                s.total_tokens <= 10,
                "teacher_force verify warmup exceeded max_prefill_tokens=10: {s:?}"
            );
        } else if s.mode == SF_STEP_VERIFY_REPLAY {
            assert!(
                s.total_tokens <= 5,
                "teacher_force verify16 exceeded max_verify_tokens=5: {s:?}"
            );
        }
    }
}
