//! Regression tests for P0-1: prefix cache page-aligned shorter prompts, exact-hit boundaries,
//! sampled requests, mixed batches, and hybrid-SSM whole-state cloning.

use rk_abi::{
    CoreCreateConfig, CoreLibrary, LMF_STEP_PREFILL, LmfCore, LmfCoreVtableV1, LmfStatus,
    LmfStepInput, LmfStepOutput, LmfStepTelemetry, WeightLoadConfig,
};
use rk_kv::{KvBudget, PrefixCacheConfig};
use rk_scheduler::{
    EngineConfig, EngineHandle, SamplingParams, SchedulerConfig, SpecMode, SubmitRequest,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

fn leak_vtable(vt: LmfCoreVtableV1) -> Arc<CoreLibrary> {
    let static_ref: &'static LmfCoreVtableV1 = Box::leak(Box::new(vt));
    CoreLibrary::from_static_vtable(static_ref).expect("valid vtable")
}

fn spawn_engine(
    lib: Arc<CoreLibrary>,
    enable_prefix_cache: bool,
    hybrid_ssm: bool,
    kv_page_tokens: u32,
    min_prefix_tokens: usize,
) -> EngineHandle {
    let scheduler = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut cfg = EngineConfig::from_scheduler(scheduler);
    cfg.enable_speculation = false;
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_prefix_cache = enable_prefix_cache;
    cfg.enable_copy_draft = false;
    if enable_prefix_cache {
        cfg.prefix_cache_override = Some(PrefixCacheConfig {
            budget: scheduler.kv_budget,
            kv_page_tokens,
            max_cached_slots: 6,
            bytes_per_token: 1024,
            hybrid_ssm,
            supports_slot_cow: true,
            supports_slot_spill: false,
            min_prefix_tokens,
        });
    }

    EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 12,
            max_seq_len: 1024,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        cfg,
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine")
}

fn req_greedy(prompt: Vec<u32>, max_tokens: u32) -> SubmitRequest {
    SubmitRequest::new(
        prompt,
        SamplingParams {
            temperature: 0.0,
            max_tokens,
            ignore_eos: true,
            ..Default::default()
        },
    )
}

fn req_sampled(prompt: Vec<u32>, max_tokens: u32, seed: u64) -> SubmitRequest {
    SubmitRequest::new(
        prompt,
        SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            max_tokens,
            seed: Some(seed),
            ignore_eos: true,
        },
    )
}

#[test]
fn paged_prefix_cache_never_dispatches_zero_prefill_rows_and_matches_uncached() {
    static PREFILL_CALLS: AtomicU64 = AtomicU64::new(0);
    static ZERO_ROW_PREFILLS: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn checking_step(
        core: *mut LmfCore,
        input: *const LmfStepInput,
        output: *mut LmfStepOutput,
        opt_tel: *mut LmfStepTelemetry,
    ) -> LmfStatus {
        let inp = unsafe { &*input };
        if inp.mode == LMF_STEP_PREFILL {
            PREFILL_CALLS.fetch_add(1, Ordering::Relaxed);
            if inp.total_tokens == 0 || inp.num_slots == 0 {
                ZERO_ROW_PREFILLS.fetch_add(1, Ordering::Relaxed);
            } else {
                let rcs =
                    unsafe { std::slice::from_raw_parts(inp.row_counts, inp.num_slots as usize) };
                if rcs.contains(&0) {
                    ZERO_ROW_PREFILLS.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let base_step = rk_mock_core::vtable().step.unwrap();
        unsafe { base_step(core, input, output, opt_tel) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.step = Some(checking_step);
    let cached = spawn_engine(leak_vtable(vt), true, false, 16, 16);
    let baseline = spawn_engine(
        CoreLibrary::from_static_vtable(rk_mock_core::vtable()).unwrap(),
        false,
        false,
        16,
        16,
    );

    let full_32: Vec<u32> = (100..132).collect();

    // Prime cache with a 32-token prompt.
    let base_32 = baseline
        .submit(req_greedy(full_32.clone(), 8))
        .unwrap()
        .collect()
        .unwrap();
    let warm_32 = cached
        .submit(req_greedy(full_32.clone(), 8))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(warm_32.tokens, base_32.tokens);

    // Sweep N = 15, 16 (page-aligned shorter than cached 32!), 17, 32 (exact greedy hit).
    for n in [15usize, 16, 17, 32] {
        let prompt = full_32[..n].to_vec();
        let before_prefills = PREFILL_CALLS.load(Ordering::Relaxed);
        let got = cached
            .submit(req_greedy(prompt.clone(), 8))
            .unwrap()
            .collect()
            .unwrap();
        let prefills_delta = PREFILL_CALLS.load(Ordering::Relaxed) - before_prefills;
        let expected = baseline
            .submit(req_greedy(prompt, 8))
            .unwrap()
            .collect()
            .unwrap();

        assert_eq!(
            got.tokens, expected.tokens,
            "greedy mismatch at N={n} with cached len 32 and page_size=16"
        );
        if n == 32 {
            assert_eq!(
                got.cached_tokens, 32,
                "exact greedy hit must reuse all 32 tokens"
            );
            assert_eq!(
                prefills_delta, 0,
                "exact greedy hit must skip prefill completely"
            );
        } else if n == 17 {
            assert_eq!(
                got.cached_tokens, 16,
                "N=17 must reuse 1 full page and prefill 1 token"
            );
            assert!(prefills_delta > 0);
        } else if n == 16 {
            assert_eq!(
                got.cached_tokens, 0,
                "N=16 against cached 32 must NOT claim 16 cached tokens without exact match"
            );
            assert!(prefills_delta > 0);
        } else {
            assert_eq!(got.cached_tokens, 0);
        }
    }

    // Sampled requests at N=16 and N=32 must NEVER take exact-greedy skip; must match baseline.
    for n in [16usize, 32] {
        let prompt = full_32[..n].to_vec();
        let got = cached
            .submit(req_sampled(prompt.clone(), 8, 777 + n as u64))
            .unwrap()
            .collect()
            .unwrap();
        let expected = baseline
            .submit(req_sampled(prompt, 8, 777 + n as u64))
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(got.tokens, expected.tokens, "sampled mismatch at N={n}");
        assert!(
            (got.cached_tokens as usize) < n,
            "sampled request at N={n} must leave >=1 unprefilled token for top-k logits"
        );
    }

    // Mixed concurrent batch combining greedy N=16, N=17, N=32 and sampled N=32.
    let prompts = vec![
        req_greedy(full_32[..16].to_vec(), 6),
        req_greedy(full_32[..17].to_vec(), 6),
        req_greedy(full_32.clone(), 6),
        req_sampled(full_32.clone(), 6, 4242),
    ];
    let cached_streams: Vec<_> = prompts
        .iter()
        .map(|r| cached.submit(r.clone()).unwrap())
        .collect();
    let base_streams: Vec<_> = prompts
        .into_iter()
        .map(|r| baseline.submit(r).unwrap())
        .collect();
    for (idx, (cs, bs)) in cached_streams.into_iter().zip(base_streams).enumerate() {
        let cg = cs.collect().unwrap();
        let bg = bs.collect().unwrap();
        assert_eq!(cg.tokens, bg.tokens, "mixed batch mismatch at item {idx}");
    }

    assert_eq!(
        ZERO_ROW_PREFILLS.load(Ordering::Relaxed),
        0,
        "scheduler must never dispatch a 0-row prefill step"
    );
    cached.shutdown().unwrap();
    baseline.shutdown().unwrap();
}

#[test]
fn hybrid_ssm_whole_state_clone_and_exact_boundaries() {
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).unwrap();
    let cached = spawn_engine(Arc::clone(&lib), true, true, 16, 16);
    let baseline = spawn_engine(lib, false, true, 16, 16);

    let p16: Vec<u32> = (200..216).collect();
    let p20: Vec<u32> = (200..220).collect();

    // Prime cache with len-16 entry (exact min_prefix_tokens == 16).
    let base16 = baseline
        .submit(req_greedy(p16.clone(), 6))
        .unwrap()
        .collect()
        .unwrap();
    let warm16 = cached
        .submit(req_greedy(p16.clone(), 6))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(warm16.tokens, base16.tokens);

    // Exact greedy hit at len == min_prefix_tokens (16) must succeed and reuse all 16 tokens.
    let hit16 = cached
        .submit(req_greedy(p16.clone(), 6))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(hit16.tokens, base16.tokens);
    assert_eq!(hit16.cached_tokens, 16);

    // Sampled request at exact len 16 must NOT reuse whole state (would leave 0 tokens for top-k).
    let samp_base = baseline
        .submit(req_sampled(p16.clone(), 6, 99))
        .unwrap()
        .collect()
        .unwrap();
    let samp_got = cached
        .submit(req_sampled(p16.clone(), 6, 99))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(samp_got.tokens, samp_base.tokens);
    assert_eq!(samp_got.cached_tokens, 0);

    // Longer prompt (len 20) extends exact len-16 hybrid state and prefills remaining 4 tokens.
    let base20 = baseline
        .submit(req_greedy(p20.clone(), 6))
        .unwrap()
        .collect()
        .unwrap();
    let got20 = cached
        .submit(req_greedy(p20, 6))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(got20.tokens, base20.tokens);
    assert_eq!(got20.cached_tokens, 16);

    cached.shutdown().unwrap();
    baseline.shutdown().unwrap();
}
