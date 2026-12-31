//! Integration tests for deterministic SplitMix64 seeded sampling, teacher-force,
//! chunk-boundary & step-boundary cancellation, and multimodal prefix caching via `EngineHandle`.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, SF_DTYPE_U8, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_mock_core::state::{INIT_STATE, MOCK_VOCAB_SIZE, advance_state, exact_vocab_logit};
use rk_scheduler::{
    DrafterLoadConfig, EngineConfig, EngineHandle, FinishReason, SamplingParams, Scheduler,
    SchedulerConfig, SubmitRequest, TeacherForceMode, TeacherForceRequest, TokenEvent,
    VisionPayload,
};
use rk_telemetry::MetricsRegistry;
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

fn default_engine_cfg() -> EngineConfig {
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.prefill_chunk_cold = 32;
    cfg.prefill_chunk_mixed = 16;
    cfg
}

fn run_sampling_and_teacher_force(lib: Arc<CoreLibrary>) {
    let engine = EngineHandle::spawn(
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
        Some(DrafterLoadConfig {
            drafter_dir: "mock/drafter".to_string(),
            max_draft_width: 7,
            flags: 0,
        }),
        default_engine_cfg(),
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine");

    let prompt: Vec<u32> = (10..34).collect();

    // 1. Seeded SplitMix64 sampling (`temperature > 0`): identical seeds match across concurrent batch;
    // different seed diverges.
    let mut same_seed_streams = Vec::new();
    for _ in 0..4 {
        let mut req = SubmitRequest::new(
            prompt.clone(),
            SamplingParams {
                max_tokens: 24,
                temperature: 0.85,
                top_p: 0.95,
                seed: Some(101),
                ignore_eos: true,
            },
        );
        req.min_p = 0.02;
        same_seed_streams.push(engine.submit(req).expect("submit seed 101"));
    }
    let mut diff_req = SubmitRequest::new(
        prompt.clone(),
        SamplingParams {
            max_tokens: 24,
            temperature: 0.85,
            top_p: 0.95,
            seed: Some(202),
            ignore_eos: true,
        },
    );
    diff_req.min_p = 0.02;
    let diff_stream = engine.submit(diff_req).expect("submit seed 202");

    let results_101: Vec<_> = same_seed_streams
        .into_iter()
        .map(|s| s.collect().expect("collect 101"))
        .collect();
    let result_202 = diff_stream.collect().expect("collect 202");

    for r in &results_101[1..] {
        assert_eq!(
            r.tokens, results_101[0].tokens,
            "identical seeds must yield identical tokens across concurrent batch"
        );
        assert_eq!(r.digest, results_101[0].digest);
    }
    assert_ne!(
        result_202.tokens, results_101[0].tokens,
        "different seeds must diverge under temperature > 0"
    );

    // 2. Greedy (`temperature == 0.0`) ignores seed
    let g1 = engine
        .submit(SubmitRequest::new(
            prompt.clone(),
            SamplingParams {
                max_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: Some(101),
                ignore_eos: true,
            },
        ))
        .expect("g1")
        .collect()
        .expect("g1");
    let g2 = engine
        .submit(SubmitRequest::new(
            prompt.clone(),
            SamplingParams {
                max_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: Some(202),
                ignore_eos: true,
            },
        ))
        .expect("g2")
        .collect()
        .expect("g2");
    assert_eq!(g1.tokens, g2.tokens);
    assert_eq!(g1.digest, g2.digest);
    assert_eq!(g2.cached_tokens, prompt.len() as u32);

    // 3. Multimodal vision prompt + prefix cache disambiguation through EngineHandle
    let mm_prompt: Vec<u32> = (50..70).collect();
    let mut req_img_a = SubmitRequest::new(
        mm_prompt.clone(),
        SamplingParams {
            max_tokens: 12,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: true,
        },
    );
    req_img_a.vision_inputs.push(VisionPayload {
        dtype: SF_DTYPE_U8,
        width: 8,
        height: 8,
        channels: 3,
        insert_token_pos: 5,
        data: vec![7u8; 32],
    });
    let res_img_a1 = engine
        .submit(req_img_a.clone())
        .expect("img a1")
        .collect()
        .expect("a1");
    let res_img_a2 = engine
        .submit(req_img_a)
        .expect("img a2")
        .collect()
        .expect("a2");
    assert_eq!(res_img_a1.tokens, res_img_a2.tokens);
    assert_eq!(res_img_a2.cached_tokens, mm_prompt.len() as u32);

    let mut req_img_b = SubmitRequest::new(
        mm_prompt.clone(),
        SamplingParams {
            max_tokens: 12,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: true,
        },
    );
    req_img_b.vision_inputs.push(VisionPayload {
        dtype: SF_DTYPE_U8,
        width: 8,
        height: 8,
        channels: 3,
        insert_token_pos: 5,
        data: vec![9u8; 32],
    });
    let res_img_b = engine
        .submit(req_img_b)
        .expect("img b")
        .collect()
        .expect("b");
    assert_eq!(res_img_b.cached_tokens, 0);
    assert_ne!(res_img_b.tokens, res_img_a1.tokens);

    // 4. Teacher-force decode vs chunked prefill vs verify16 vs eval_start parity
    let tf_tokens: Vec<u32> = (11..43).collect();
    let mut tf_prefill_req =
        TeacherForceRequest::new(tf_tokens.clone(), TeacherForceMode::Prefill, 8);
    tf_prefill_req.chunk_size = Some(7);
    let tf_prefill = engine.teacher_force(tf_prefill_req).expect("tf prefill");
    let tf_decode = engine
        .teacher_force(TeacherForceRequest::new(
            tf_tokens.clone(),
            TeacherForceMode::Decode,
            8,
        ))
        .expect("tf decode");
    let tf_verify = engine
        .teacher_force(TeacherForceRequest::new(
            tf_tokens.clone(),
            TeacherForceMode::Verify16,
            8,
        ))
        .expect("tf verify16");
    let mut tf_tail_req = TeacherForceRequest::new(tf_tokens.clone(), TeacherForceMode::Prefill, 8);
    tf_tail_req.chunk_size = Some(5);
    tf_tail_req.eval_start = Some(20);
    let tf_tail = engine.teacher_force(tf_tail_req).expect("tf tail");
    assert_eq!(tf_prefill.rows, tf_tokens.len());
    assert_eq!(tf_prefill.top_ids, tf_decode.top_ids);
    assert_eq!(tf_prefill.top_logits, tf_decode.top_logits);
    assert_eq!(tf_prefill.row_lse, tf_decode.row_lse);
    assert_eq!(tf_verify.top_ids, tf_decode.top_ids);
    assert_eq!(tf_verify.top_logits, tf_decode.top_logits);
    assert_eq!(tf_verify.row_lse, tf_decode.row_lse);
    assert_eq!(tf_tail.rows, tf_tokens.len() - 20);
    assert_eq!(tf_tail.top_ids, tf_decode.top_ids[20 * 8..]);
    assert_eq!(tf_tail.row_lse, tf_decode.row_lse[20..]);

    // Verify full-vocab log-sum-exp normalization on last row
    let mut state = INIT_STATE;
    for (pos, &tok) in tf_tokens.iter().enumerate() {
        state = advance_state(state, pos as u32, tok, 0);
    }
    let lse = f64::from(tf_decode.row_lse[tf_tokens.len() - 1]);
    let prob_sum: f64 = (0..MOCK_VOCAB_SIZE)
        .map(|v| (f64::from(exact_vocab_logit(state, v)) - lse).exp())
        .sum();
    assert!((prob_sum - 1.0).abs() < 1e-4);

    engine.shutdown().expect("shutdown");
}

#[test]
fn seeded_sampling_and_teacher_force_static_and_dynamic() {
    let static_lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    run_sampling_and_teacher_force(static_lib);

    let cdylib = locate_mock_cdylib();
    // SAFETY: Loading freshly compiled `rk-mock-core` cdylib from Cargo's target directory.
    let dyn_lib = unsafe { CoreLibrary::load_dynamic(&cdylib) }.expect("dlopen");
    run_sampling_and_teacher_force(dyn_lib);
}

#[test]
fn chunk_and_step_boundary_cancellation_frees_slots_cleanly() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    let drafter = core.load_drafter("mock/drafter", 7, 0).expect("drafter");

    let mut cfg = default_engine_cfg();
    cfg.prefill_chunk_cold = 4;
    cfg.prefill_chunk_mixed = 4;
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched =
        Scheduler::new(core, Some(drafter), cfg, Some(Arc::clone(&metrics))).expect("scheduler");

    // A. Chunk-boundary cancellation during multi-chunk prefill (16 tokens, chunk=4)
    let prompt_long: Vec<u32> = (100..116).collect();
    let stream_prefill = sched
        .submit(SubmitRequest::new(
            prompt_long,
            SamplingParams {
                max_tokens: 32,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit prefill cancel");

    // Tick 1 executes chunk 1 (tokens 0..4 with PREFILL_NO_LOGITS)
    assert!(sched.tick().expect("tick 1"));
    assert_eq!(sched.active_count(), 1);
    assert_eq!(sched.core_slot_stats().expect("stats").active_slots, 1);

    // Flip cancel before chunk 2!
    stream_prefill.cancel();
    let _ = sched.tick().expect("tick 2 cancels");
    assert_eq!(sched.active_count(), 0);
    assert_eq!(
        sched.core_slot_stats().expect("stats").active_slots,
        0,
        "chunk-boundary cancel must free core slot cleanly"
    );
    assert!(
        sched.prefix_cache().is_empty(),
        "cancelled partial prefill must not leak dirty prefix state"
    );
    assert_eq!(
        metrics.client_disconnections_total.load(Ordering::Relaxed),
        1
    );
    let ev = stream_prefill.recv().expect("cancelled event");
    assert!(matches!(
        ev,
        TokenEvent::Finished {
            reason: FinishReason::Cancelled,
            generated_tokens: 0,
            ..
        }
    ));

    // B. Step-boundary cancellation mid-decode (both explicit cancel and dropped stream)
    let stream_decode = sched
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 64,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit decode cancel");

    // Run prefill + 2 decode steps
    sched.tick().expect("prefill+decode");
    sched.tick().expect("decode 2");
    assert_eq!(sched.active_count(), 1);

    stream_decode.cancel();
    sched.tick().expect("cancel mid-decode");
    assert_eq!(sched.active_count(), 0);
    // Only the 1 completed prompt's prefix cache slot remains allocated in core!
    assert_eq!(sched.prefix_cache().len(), 1);
    assert_eq!(sched.core_slot_stats().expect("stats").active_slots, 1);
    assert_eq!(
        metrics.client_disconnections_total.load(Ordering::Relaxed),
        2
    );

    let mut saw_cancelled = false;
    while let Ok(event) = stream_decode.try_recv() {
        if let TokenEvent::Finished {
            reason: FinishReason::Cancelled,
            generated_tokens,
            ..
        } = event
        {
            assert!(generated_tokens > 0);
            saw_cancelled = true;
        }
    }
    assert!(saw_cancelled, "expected FinishReason::Cancelled mid-decode");

    sched.shutdown().expect("shutdown");
    assert_eq!(sched.core_slot_stats().expect("stats").active_slots, 0);
}

#[test]
fn per_request_top_k_restricts_stochastic_sampling_and_top_k_1_matches_greedy() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 1024,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        default_engine_cfg(),
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine");
    let prompt = vec![11u32, 22, 33, 44, 55];

    let greedy = engine
        .submit(SubmitRequest::new(
            prompt.clone(),
            SamplingParams {
                max_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit greedy")
        .collect()
        .expect("collect greedy");

    let mut top_k_1_req = SubmitRequest::new(
        prompt.clone(),
        SamplingParams {
            max_tokens: 16,
            temperature: 1.2,
            top_p: 1.0,
            seed: Some(77),
            ignore_eos: true,
        },
    );
    top_k_1_req.top_k = Some(1);
    let top_k_1 = engine
        .submit(top_k_1_req)
        .expect("submit top_k=1")
        .collect()
        .expect("collect top_k=1");
    assert_eq!(
        top_k_1.tokens, greedy.tokens,
        "top_k=1 under temperature>0 must select rank-0 greedy tokens"
    );

    let mut top_k_wide_req = SubmitRequest::new(
        prompt,
        SamplingParams {
            max_tokens: 16,
            temperature: 1.2,
            top_p: 1.0,
            seed: Some(77),
            ignore_eos: true,
        },
    );
    top_k_wide_req.top_k = Some(32);
    let top_k_wide = engine
        .submit(top_k_wide_req)
        .expect("submit top_k=32")
        .collect()
        .expect("collect top_k=32");
    assert_ne!(
        top_k_wide.tokens, greedy.tokens,
        "top_k=32 under temperature=1.2 should sample beyond rank-0"
    );

    engine.shutdown().expect("shutdown");
}
