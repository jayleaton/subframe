//! 24-prompt SHA-256 exact parity test comparing plain greedy decode vs speculative
//! `VERIFY_REPLAY` (+ external drafter + Option B + VL3 + CopyIndex) and native MTP,
//! plus an automated negative control verifying mismatch detection fails red.

use rk_abi::{CoreCreateConfig, CoreLibrary, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{
    DrafterLoadConfig, EngineConfig, EngineHandle, FinishReason, SamplingParams, SchedulerConfig,
    SubmitRequest,
};
use rk_telemetry::{MetricsRegistry, TokenHashDigest, TokenHasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn locate_mock_cdylib() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("target/<profile>/deps");
    let target_dir = deps_dir.parent().expect("target/<profile>");
    let lib_name = if cfg!(target_os = "macos") {
        "librk_mock_core.dylib"
    } else if cfg!(target_os = "windows") {
        "rk_mock_core.dll"
    } else {
        "librk_mock_core.so"
    };
    let in_deps = deps_dir.join(lib_name);
    if in_deps.exists() {
        return in_deps;
    }
    target_dir.join(lib_name)
}

/// Build 24 deterministic prompts covering short, medium, multi-chunk, and repetitive n-gram shapes.
fn build_24_prompts() -> Vec<Vec<u32>> {
    let mut prompts = Vec::with_capacity(24);
    for idx in 0u32..24 {
        let len = match idx % 6 {
            0 => 4,
            1 => 16,
            2 => 37,
            3 => 64,
            4 => 96,  // exercises multi-chunk prefill with chunk_cold=32
            _ => 128, // exercises repetitive n-grams + multi-chunk prefill
        };
        let mut p = Vec::with_capacity(len);
        for pos in 0..len {
            let tok = if idx % 3 == 0 {
                // Repetitive motif exercising CopyIndex 4-gram/2-gram lookups
                ((idx * 17 + (pos as u32 % 8)) * 13 + 7) % 32_000
            } else {
                ((idx.wrapping_mul(131) ^ (pos as u32).wrapping_mul(31)) + 41) % 32_000
            };
            p.push(tok);
        }
        prompts.push(p);
    }
    prompts
}

fn verify_24_prompt_parity(
    baseline: &[TokenHashDigest],
    candidate: &[TokenHashDigest],
) -> Result<(), String> {
    if baseline.len() != 24 || candidate.len() != 24 {
        return Err(format!(
            "expected 24 digests, got baseline={} candidate={}",
            baseline.len(),
            candidate.len()
        ));
    }
    for (idx, (a, b)) in baseline.iter().zip(candidate.iter()).enumerate() {
        if a != b {
            return Err(format!(
                "prompt {idx} SHA-256 mismatch: baseline={} candidate={}",
                a.hex64(),
                b.hex64()
            ));
        }
    }
    Ok(())
}

fn spawn_engine(
    lib: Arc<CoreLibrary>,
    enable_speculation: bool,
    with_drafter: bool,
) -> EngineHandle {
    let scheduler = SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut cfg = EngineConfig::from_scheduler(scheduler);
    cfg.prefill_chunk_cold = 32;
    cfg.prefill_chunk_mixed = 16;
    cfg.enable_speculation = enable_speculation;
    cfg.enable_prefix_cache = true;
    cfg.enable_copy_draft = true;

    let drafter_cfg = with_drafter.then(|| DrafterLoadConfig {
        drafter_dir: "mock/drafter".to_string(),
        max_draft_width: 14,
        flags: 0,
    });

    EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 16,
            max_seq_len: 1024,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        drafter_cfg,
        cfg,
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine")
}

fn run_parity_suite(label: &str, lib: Arc<CoreLibrary>) {
    let prompts = build_24_prompts();
    let max_tokens = 32u32;

    // 1. Plain greedy decode baseline (sequential, speculation disabled)
    let plain_engine = spawn_engine(Arc::clone(&lib), false, false);
    let mut plain_digests = Vec::with_capacity(24);
    let mut plain_tokens = Vec::with_capacity(24);
    for prompt in &prompts {
        let res = plain_engine
            .submit(SubmitRequest::new(
                prompt.clone(),
                SamplingParams {
                    max_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                },
            ))
            .expect("submit plain")
            .collect()
            .expect("collect plain");
        assert_eq!(res.reason, FinishReason::Length);
        assert_eq!(res.tokens.len(), max_tokens as usize);
        assert_eq!(res.digest, TokenHasher::hash_tokens(&res.tokens));
        plain_digests.push(res.digest);
        plain_tokens.push(res.tokens);
    }
    plain_engine.shutdown().expect("shutdown plain");

    // 2. Speculative VERIFY_REPLAY + external drafter + Option B + VL3 + CopyIndex (concurrent batch!)
    let spec_engine = spawn_engine(Arc::clone(&lib), true, true);
    let streams: Vec<_> = prompts
        .iter()
        .map(|prompt| {
            spec_engine
                .submit(SubmitRequest::new(
                    prompt.clone(),
                    SamplingParams {
                        max_tokens,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit spec")
        })
        .collect();

    let mut spec_digests = Vec::with_capacity(24);
    for (idx, stream) in streams.into_iter().enumerate() {
        let res = stream.collect().expect("collect spec");
        assert_eq!(res.reason, FinishReason::Length);
        assert_eq!(res.tokens, plain_tokens[idx], "prompt {idx} token mismatch");
        assert_eq!(res.digest, TokenHasher::hash_tokens(&res.tokens));
        spec_digests.push(res.digest);
    }
    let drafted = spec_engine
        .metrics()
        .speculative_draft_tokens_total
        .load(Ordering::Relaxed);
    let accepted = spec_engine
        .metrics()
        .speculative_draft_accepted_total
        .load(Ordering::Relaxed);
    assert!(drafted > 0, "expected speculative draft tokens > 0");
    assert!(accepted > 0, "expected speculative accepted tokens > 0");
    assert!(
        accepted < drafted,
        "expected partial draft rejections (accepted={accepted} < drafted={drafted}) to prove rollback/partial-commit parity"
    );
    assert_eq!(spec_engine.load_snapshot().running, 0);
    assert_eq!(spec_engine.load_snapshot().waiting, 0);
    spec_engine.shutdown().expect("shutdown spec");

    verify_24_prompt_parity(&plain_digests, &spec_digests)
        .expect("24/24 plain vs VERIFY_REPLAY parity must pass");

    // 3. Native in-model MTP decode (`SF_STEP_DECODE | SF_STEP_FLAG_USE_MTP`, no external drafter)
    let mtp_engine = spawn_engine(Arc::clone(&lib), true, false);
    let mtp_streams: Vec<_> = prompts
        .iter()
        .map(|prompt| {
            mtp_engine
                .submit(SubmitRequest::new(
                    prompt.clone(),
                    SamplingParams {
                        max_tokens,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit mtp")
        })
        .collect();
    let mut mtp_digests = Vec::with_capacity(24);
    for stream in mtp_streams {
        let res = stream.collect().expect("collect mtp");
        assert_eq!(res.tokens.len(), max_tokens as usize);
        mtp_digests.push(res.digest);
    }
    let mtp_bonus = mtp_engine
        .metrics()
        .speculative_mtp_bonus_delivered_total
        .load(Ordering::Relaxed);
    assert!(mtp_bonus > 0, "expected native MTP bonus tokens > 0");
    assert_eq!(
        mtp_engine
            .metrics()
            .speculative_draft_tokens_total
            .load(Ordering::Relaxed),
        0,
        "native MTP must not pollute measured VERIFY_REPLAY draft token counters"
    );
    mtp_engine.shutdown().expect("shutdown mtp");

    verify_24_prompt_parity(&plain_digests, &mtp_digests)
        .expect("24/24 plain vs native MTP parity must pass");

    // 4. Automated negative control: perturb 1 token in prompt 13 and verify parity gate fails red!
    let mut corrupted_tokens = plain_tokens[13].clone();
    corrupted_tokens[17] ^= 1;
    let mut bad_digests = spec_digests.clone();
    bad_digests[13] = TokenHasher::hash_tokens(&corrupted_tokens);
    let neg_err = verify_24_prompt_parity(&plain_digests, &bad_digests)
        .expect_err("negative control MUST fail red on single-token perturbation");
    assert!(neg_err.contains("prompt 13 SHA-256 mismatch"));

    eprintln!(
        "PARITY_24_RECEIPT [{label}]: verify_replay=24/24 mtp=24/24 drafted={drafted} accepted={accepted} mtp_bonus={mtp_bonus} negative_control=RED_OK"
    );
}

#[test]
fn parity_24_prompts_static_and_dynamic_with_negative_control() {
    let static_lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    run_parity_suite("static", static_lib);

    let cdylib = locate_mock_cdylib();
    // SAFETY: Loading freshly compiled `rk-mock-core` cdylib from Cargo's target directory.
    let dyn_lib = unsafe { CoreLibrary::load_dynamic(&cdylib) }.expect("dlopen");
    run_parity_suite("dlopen", dyn_lib);
}
