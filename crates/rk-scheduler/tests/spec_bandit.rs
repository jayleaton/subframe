//! Regression tests for `PairState` online bandit / progressive-climb draft width selection
//! and full `Scheduler` (`PairState` + `Vl3Calibrator` + `VERIFY_REPLAY`) width escalation.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, LMF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT, LMF_OK,
    LmfCore, LmfCoreVtableV1, LmfDraftLoadParams, LmfDraftProposeInput, LmfDraftProposeOutput,
    LmfDrafter, LmfDrafterDesc, LmfStatus, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_mock_core::state::{advance_state, argmax_token};
use rk_scheduler::{
    EngineConfig, PairState, SamplingParams, Scheduler, SchedulerConfig, SpecMode, SubmitRequest,
    VL3_LADDER,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

#[test]
fn pair_state_high_acceptance_climbs_to_max_ladder_width_within_12_steps() {
    // 1. Exact 100% acceptance starting from k=3 climbs to k=14 well within 12 steps.
    let mut pair = PairState::new(14, 3, 25);
    let mut widths = Vec::new();
    for step in 0..12 {
        let k = pair.select_width(256, step == 0);
        widths.push(k);
        pair.observe(
            k,
            k,
            20.0 + 2.0 * (k as f32),
            100.0 * (1.0 + 0.04 * (k as f32)),
        );
    }
    assert!(
        widths.contains(&14),
        "expected 100% acceptance stream to reach k=14 within 12 steps: {widths:?}"
    );
    assert_eq!(
        *widths.last().unwrap(),
        14,
        "expected settled width k=14 on 100% acceptance: {widths:?}"
    );

    // 2. High (>= 0.85 * k) acceptance starting from k=3 also climbs to k >= 10 / 14 within 12 steps.
    let mut pair85 = PairState::new(14, 3, 25);
    let mut widths85 = Vec::new();
    for step in 0..12 {
        let k = pair85.select_width(256, step == 0);
        widths85.push(k);
        let acc = ((k as f32) * 0.85).floor() as u32;
        pair85.observe(
            k,
            acc,
            20.0 + 2.0 * (k as f32),
            100.0 * (1.0 + 0.04 * (k as f32)),
        );
    }
    assert!(
        widths85.iter().any(|&w| w >= 10) && *widths85.last().unwrap() == 14,
        "expected >=85% acceptance stream to reach k=14 within 12 steps: {widths85:?}"
    );
}

#[test]
fn pair_state_low_acceptance_converges_down_to_small_width() {
    // 1. Zero acceptance starting from k=7 drops immediately to k=1.
    let mut pair0 = PairState::new(14, 7, 25);
    let mut widths0 = Vec::new();
    for step in 0..12 {
        let k = pair0.select_width(256, step == 0);
        widths0.push(k);
        pair0.observe(k, 0, 25.0, 100.0);
    }
    assert!(
        widths0[1..].iter().all(|&w| w <= 3),
        "expected zero-acceptance stream to drop to k<=3 immediately: {widths0:?}"
    );
    assert_eq!(
        *widths0.last().unwrap(),
        1,
        "expected zero-acceptance stream to settle at k=1: {widths0:?}"
    );

    // 2. Low (<= 0.15 * k) acceptance converges to k <= 3 without probing k >= 10.
    let mut pair15 = PairState::new(14, 7, 25);
    let mut widths15 = Vec::new();
    for step in 0..16 {
        let k = pair15.select_width(256, step == 0);
        widths15.push(k);
        let acc = if step % 7 == 0 { 1.min(k) } else { 0 };
        pair15.observe(k, acc, 25.0, 100.0 * (1.0 + 0.04 * (k as f32)));
    }
    assert!(
        *widths15.last().unwrap() <= 3,
        "expected <=15% acceptance stream to converge to k<=3: {widths15:?}"
    );
    assert!(
        widths15.iter().all(|&w| w < 10),
        "low-acceptance stream must not waste steps on k>=10: {widths15:?}"
    );
}

#[test]
fn pair_state_mid_acceptance_selects_intermediate_width_without_thrashing() {
    // Realistic geometric mid-acceptance stream (per-token survival q=0.68 -> expected accepted
    // ~2.1 tokens, i.e. ~40-55% accept rate around k=3..5).
    let mut pair = PairState::new(14, 7, 25);
    let mut settled = Vec::new();
    let expected_accepted = |k: u32, step: usize| -> u32 {
        // Deterministic sequence matching geometric q=0.68 (mean ~2.12 capped by k).
        let raw = match step % 8 {
            0 | 4 => 1,
            1 | 3 | 6 => 2,
            2 | 5 => 3,
            _ => 4,
        };
        raw.min(k)
    };
    for step in 0..32 {
        let k = pair.select_width(256, step == 0);
        assert!(VL3_LADDER.contains(&k));
        let acc = expected_accepted(k, step);
        pair.observe(
            k,
            acc,
            20.0 + 3.0 * (k as f32),
            100.0 * (1.0 + 0.04 * (k as f32)),
        );
        if step >= 12 {
            settled.push(k);
        }
    }
    // Must stay in intermediate widths {3, 5, 7} (neither collapsed to 1 nor blown up to 14).
    assert!(
        settled.iter().all(|&w| (3..=7).contains(&w)),
        "expected mid-acceptance stream to settle in 3..=7: {settled:?}"
    );
    // Count width switches after warmup to verify no wild thrashing.
    let switches = settled.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(
        switches <= 4,
        "mid-acceptance stream thrashed ({switches} switches): {settled:?}"
    );
}

#[test]
fn pair_state_resists_fast_core_prior_bias_and_transient_latency_spikes() {
    // 1. Sub-3us fast-core timings with cold first step: unanchored 100us verify prior and
    //    double-counted verify penalty must not pull a 100%-acceptance stream off k=14.
    let mut fast = PairState::new(14, 3, 25);
    let mut fast_widths = Vec::new();
    for step in 0..12 {
        let k = fast.select_width(256, step == 0);
        fast_widths.push(k);
        let d = 0.7 + 0.04 * (k as f32);
        let v = if step == 0 {
            3.8
        } else {
            0.6 + 0.04 * (k as f32)
        };
        fast.observe(k, k, d, v);
    }
    assert_eq!(
        &fast_widths[4..],
        &[14; 8],
        "fast-core 100% stream must stay locked at k=14 after climbing: {fast_widths:?}"
    );

    // 2. Single transient OS jitter / cold CUDA-graph-capture spike on k=14 must not lock it out.
    let mut spiked = PairState::new(14, 3, 25);
    let mut spiked_widths = Vec::new();
    for step in 0..12 {
        let k = spiked.select_width(256, step == 0);
        spiked_widths.push(k);
        let d = 800.0 + 150.0 * (k as f32);
        let v = if k == 14 && step == 4 {
            60_000.0
        } else {
            14_000.0 * (1.0 + 0.012 * (k as f32))
        };
        spiked.observe(k, k, d, v);
    }
    assert_eq!(
        *spiked_widths.last().unwrap(),
        14,
        "single cold-capture spike on k=14 must not permanently lock out k=14: {spiked_widths:?}"
    );

    // 3. Sustained real latency cliff (3x slower at k=14 on every step) must still step down.
    let mut cliff = PairState::new(14, 3, 25);
    let mut cliff_widths = Vec::new();
    for step in 0..20 {
        let k = cliff.select_width(256, step == 0);
        cliff_widths.push(k);
        let d = 800.0 + 150.0 * (k as f32);
        let v = if k == 14 {
            45_000.0
        } else {
            14_000.0 * (1.0 + 0.012 * (k as f32))
        };
        cliff.observe(k, k, d, v);
    }
    assert_eq!(
        *cliff_widths.last().unwrap(),
        10,
        "sustained 3x cliff at k=14 must still settle down to k=10: {cliff_widths:?}"
    );
}

#[test]
fn pair_state_detects_moderate_cliffs_and_handles_missing_timings() {
    // 1. 2.0x sustained cliff at k=14 must step down promptly to k=10 (not stay locked on k=14).
    let mut cliff_2x = PairState::new(14, 3, 25);
    let mut w_2x = Vec::new();
    for step in 0..30 {
        let k = cliff_2x.select_width(256, step == 0);
        w_2x.push(k);
        let d = 800.0 + 150.0 * (k as f32);
        let v = if k == 14 {
            28_000.0
        } else {
            14_000.0 * (1.0 + 0.012 * (k as f32))
        };
        cliff_2x.observe(k, k, d, v);
    }
    let first_down_2x = w_2x[5..].iter().position(|&w| w == 10).map(|i| i + 5);
    assert!(
        first_down_2x.is_some_and(|s| s <= 12),
        "2.0x cliff at k=14 must step down to k=10 within 12 steps (got {first_down_2x:?}): {w_2x:?}"
    );
    assert!(
        w_2x[10..].iter().filter(|&&w| w == 10).count() >= 15,
        "2.0x cliff at k=14 must remain mostly at k=10 after stepping down: {w_2x:?}"
    );

    // 2. 1.7x sustained cliff at k=14 (+9% tok/s for k=10) must also step down promptly.
    let mut cliff_17x = PairState::new(14, 3, 25);
    let mut w_17x = Vec::new();
    for step in 0..40 {
        let k = cliff_17x.select_width(256, step == 0);
        w_17x.push(k);
        let d = 800.0 + 150.0 * (k as f32);
        let v = if k == 14 {
            23_800.0
        } else {
            14_000.0 * (1.0 + 0.012 * (k as f32))
        };
        cliff_17x.observe(k, k, d, v);
    }
    let first_down_17x = w_17x[5..].iter().position(|&w| w == 10).map(|i| i + 5);
    assert!(
        first_down_17x.is_some_and(|s| s <= 15),
        "1.7x cliff at k=14 must step down to k=10 promptly (got {first_down_17x:?}): {w_17x:?}"
    );
    assert!(
        w_17x[15..].iter().filter(|&&w| w == 10).count() >= 18,
        "1.7x cliff at k=14 must settle predominantly on k=10: {w_17x:?}"
    );

    // 3. GPU tile cliff (draft=1.5ms*k, verify=34ms at k=14 vs 14ms+0.2ms*k at k<=10, 60 steps).
    let mut tile = PairState::new(14, 3, 25);
    let mut tile_k10 = 0usize;
    let mut tok_sum = 0u64;
    let mut us_sum = 0.0f64;
    for step in 0..60 {
        let k = tile.select_width(256, step == 0);
        if k == 10 {
            tile_k10 += 1;
        }
        let d = 1_500.0 * (k as f32);
        let v = if k == 14 {
            34_000.0
        } else {
            14_000.0 + 200.0 * (k as f32)
        };
        tile.observe(k, k, d, v);
        tok_sum += u64::from(k + 1);
        us_sum += f64::from(d + v);
    }
    let tile_tps = (tok_sum as f64) / (us_sum / 1_000_000.0);
    assert!(
        tile_k10 >= 40 && tile_tps >= 320.0,
        "tile cliff must favor k=10 ({tile_k10}/60 steps, {tile_tps:.1} tok/s)"
    );

    // 4. Missing/NaN timing on newly-visited k=14 during a 15ms GPU run must seed from baseline
    //    (not 1.0 us), and all-zero / all-NaN timings must not drop a 100% stream from k=14 to k=1.
    let mut nan_once = PairState::new(14, 3, 25);
    for step in 0..8 {
        let k = nan_once.select_width(256, step == 0);
        if k == 14 && step == 4 {
            nan_once.observe(k, k, f32::NAN, 0.0);
            assert!(
                nan_once.window.ladder_step_us_ema[5] > 10_000.0,
                "missing/NaN first-pull timing must seed from prev_baseline, got {}",
                nan_once.window.ladder_step_us_ema[5]
            );
        } else {
            nan_once.observe(
                k,
                k,
                800.0 + 150.0 * (k as f32),
                14_000.0 * (1.0 + 0.012 * (k as f32)),
            );
        }
    }
    assert_eq!(nan_once.last_selected_width, 14);

    for (d, v) in [(0.0f32, 0.0f32), (f32::NAN, f32::NAN), (-5.0f32, -1.0f32)] {
        let mut missing = PairState::new(14, 3, 25);
        let mut ws = Vec::new();
        for step in 0..12 {
            let k = missing.select_width(256, step == 0);
            ws.push(k);
            missing.observe(k, k, d, v);
        }
        assert_eq!(
            &ws[4..],
            &[14; 8],
            "100% stream with missing timing ({d}, {v}) must stay at k=14: {ws:?}"
        );
    }
}

// --- Full Scheduler + Vl3Calibrator + PairState end-to-end climb test ---

static PERFECT_LOCK: Mutex<()> = Mutex::new(());
static MAX_PROPOSED_WIDTH: AtomicU32 = AtomicU32::new(0);
static MAX_ABSORB_SLOTS_ON_PREFILL: AtomicU32 = AtomicU32::new(0);
static ABSORB_CALLS: AtomicU32 = AtomicU32::new(0);
static LAST_ABSORBED_STATE: Mutex<Vec<u64>> = Mutex::new(Vec::new());

struct PerfectDrafter {
    max_width: u32,
}

unsafe extern "C" fn perfect_draft_load(
    _core: *mut LmfCore,
    params: *const LmfDraftLoadParams,
    out_drafter: *mut *mut LmfDrafter,
    out_desc: *mut LmfDrafterDesc,
) -> LmfStatus {
    let p = unsafe { &*params };
    let width = if p.max_draft_width == 0 {
        14
    } else {
        p.max_draft_width.min(14)
    };
    let d = Box::new(PerfectDrafter { max_width: width });
    unsafe {
        *out_drafter = Box::into_raw(d).cast::<LmfDrafter>();
        (*out_desc).max_draft_width = width;
        (*out_desc).step1_width = 3;
        (*out_desc).est_draft_us = 25;
        (*out_desc).drafter_flags = LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
            | LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
            | LMF_DRAFTER_FLAG_EMITS_CONFIDENCES;
    }
    LMF_OK
}

unsafe extern "C" fn perfect_draft_destroy(_core: *mut LmfCore, drafter: *mut LmfDrafter) {
    if !drafter.is_null() {
        drop(unsafe { Box::from_raw(drafter.cast::<PerfectDrafter>()) });
    }
}

unsafe extern "C" fn perfect_draft_reset(
    _core: *mut LmfCore,
    _drafter: *mut LmfDrafter,
    _slot_id: u32,
) -> LmfStatus {
    LMF_OK
}

unsafe extern "C" fn perfect_draft_absorb(
    _core: *mut LmfCore,
    _drafter: *mut LmfDrafter,
    _slot_ids: *const u32,
    _accepted_counts: *const u32,
    num_slots: u32,
) -> LmfStatus {
    ABSORB_CALLS.fetch_add(1, Ordering::AcqRel);
    MAX_ABSORB_SLOTS_ON_PREFILL.fetch_max(num_slots, Ordering::AcqRel);
    LMF_OK
}

unsafe extern "C" fn perfect_draft_propose(
    _core: *mut LmfCore,
    drafter: *mut LmfDrafter,
    input: *const LmfDraftProposeInput,
    output: *mut LmfDraftProposeOutput,
) -> LmfStatus {
    let d = unsafe { &*drafter.cast::<PerfectDrafter>() };
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    let n = inp.num_slots as usize;
    let pos_offsets = unsafe { std::slice::from_raw_parts(inp.pos_offsets, n) };
    let anchors = unsafe { std::slice::from_raw_parts(inp.anchor_tokens, n) };
    let widths = unsafe { std::slice::from_raw_parts(inp.target_widths, n) };

    let states = LAST_ABSORBED_STATE.lock().unwrap();
    let mut cursor = 0usize;
    for i in 0..n {
        let k = widths[i].min(d.max_width) as usize;
        MAX_PROPOSED_WIDTH.fetch_max(k as u32, Ordering::AcqRel);
        let pos0 = pos_offsets[i] as usize;
        let base_state = states
            .get(pos0)
            .copied()
            .unwrap_or(rk_mock_core::state::INIT_STATE);
        let mut cur = advance_state(base_state, pos0 as u32, anchors[i], 0);
        for j in 0..k {
            let exact_tok = argmax_token(cur);
            unsafe {
                *out.out_draft_tokens.add(cursor + j) = exact_tok;
                if !out.out_confidences.is_null() {
                    *out.out_confidences.add(cursor + j) = 0.96;
                }
            }
            cur = advance_state(cur, (pos0 + 1 + j) as u32, exact_tok, 0);
        }
        unsafe {
            *out.out_widths.add(i) = k as u32;
        }
        cursor += k;
    }
    LMF_OK
}

fn perfect_vtable() -> &'static LmfCoreVtableV1 {
    static VT: std::sync::OnceLock<LmfCoreVtableV1> = std::sync::OnceLock::new();
    VT.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.draft_load = Some(perfect_draft_load);
        vt.draft_destroy = Some(perfect_draft_destroy);
        vt.draft_reset_slot = Some(perfect_draft_reset);
        vt.draft_absorb = Some(perfect_draft_absorb);
        vt.draft_propose = Some(perfect_draft_propose);
        vt
    })
}

#[test]
fn scheduler_with_high_acceptance_drafter_reaches_target_width_14() {
    let _guard = PERFECT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    MAX_PROPOSED_WIDTH.store(0, Ordering::Release);

    // Precompute exact mock-core states along the greedy trajectory for a 4-token prompt so our
    // oracle drafter achieves 100% acceptance at every step.
    let prompt = vec![10u32, 20, 30, 40];
    {
        let mut states = LAST_ABSORBED_STATE.lock().unwrap();
        states.clear();
        let mut s = rk_mock_core::state::INIT_STATE;
        states.push(s);
        for (pos, &tok) in prompt.iter().enumerate() {
            s = advance_state(s, pos as u32, tok, 0);
            states.push(s);
        }
        let mut tok = argmax_token(s);
        for step in 0..200u32 {
            let pos = prompt.len() as u32 + step;
            s = advance_state(s, pos, tok, 0);
            states.push(s);
            tok = argmax_token(s);
        }
    }

    let lib = CoreLibrary::from_static_vtable(perfect_vtable()).expect("perfect lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load");
    let drafter = core.load_drafter("mock/drafter", 14, 0).expect("drafter");

    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 512,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_speculation = true;
    cfg.enable_prefix_cache = false;

    let mut sched = Scheduler::new(core, Some(drafter), cfg, None).expect("sched");
    let stream = sched
        .submit(SubmitRequest::new(
            prompt,
            SamplingParams {
                max_tokens: 120,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit");
    while sched.has_pending_work() {
        sched.tick().expect("tick");
    }
    let res = stream.collect().expect("collect");
    assert_eq!(res.tokens.len(), 120);
    assert_eq!(
        MAX_PROPOSED_WIDTH.load(Ordering::Acquire),
        14,
        "high-acceptance stream with max_draft_width=14 must reach target_width=14"
    );
    assert_eq!(
        sched.pair_state().last_selected_width,
        14,
        "PairState must settle at k=14 on high-acceptance stream"
    );
}

#[test]
fn prefill_absorb_drafter_absorbs_each_concurrent_slot_immediately() {
    let _guard = PERFECT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    MAX_ABSORB_SLOTS_ON_PREFILL.store(0, Ordering::Release);
    ABSORB_CALLS.store(0, Ordering::Release);

    let lib = CoreLibrary::from_static_vtable(perfect_vtable()).expect("perfect lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 8,
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load");
    let drafter = core.load_drafter("mock/drafter", 14, 0).expect("drafter");

    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 512,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = SpecMode::Draft;
    cfg.enable_speculation = true;
    cfg.enable_prefix_cache = false;

    let mut sched = Scheduler::new(core, Some(drafter), cfg, None).expect("sched");
    let _streams: Vec<_> = (0u32..4)
        .map(|i| {
            sched
                .submit(SubmitRequest::new(
                    vec![10 + i, 20 + i, 30 + i, 40 + i],
                    SamplingParams {
                        max_tokens: 1,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit")
        })
        .collect();
    sched.tick().expect("prefill tick");
    assert_eq!(
        ABSORB_CALLS.load(Ordering::Acquire),
        4,
        "each of the 4 concurrent prefills must trigger its own immediate draft_absorb"
    );
    assert_eq!(
        MAX_ABSORB_SLOTS_ON_PREFILL.load(Ordering::Acquire),
        1,
        "prefill with LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB must never overwrite shared taps across slots"
    );
}
