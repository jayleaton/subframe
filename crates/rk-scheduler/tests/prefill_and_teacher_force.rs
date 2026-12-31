//! Integration tests for >64 prefill slot finishing/caching (F9a) and uniform
//! position-keyed sampling on prefill token 0 (F10).

use rk_abi::{CoreCreateConfig, CoreLibrary, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{
    EngineConfig, EngineHandle, FinishReason, SamplingParams, SchedulerConfig, SubmitRequest,
    TeacherForceMode, TeacherForceRequest,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;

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

#[test]
fn prefill_over_64_slots_caches_and_finishes_cleanly() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 72,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.prefill_chunk_cold = 1024;
    cfg.prefill_chunk_mixed = 1024;
    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 160,
            max_seq_len: 512,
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
    .expect("spawn engine");

    let mut streams = Vec::with_capacity(70);
    for i in 0u32..70 {
        let prompt = vec![10 + i, 20 + i, 30 + i, 40 + i];
        streams.push(
            engine
                .submit(SubmitRequest::new(
                    prompt,
                    SamplingParams {
                        max_tokens: 1,
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: None,
                        ignore_eos: true,
                    },
                ))
                .expect("submit"),
        );
    }
    for s in streams {
        let res = s.collect().expect("collect");
        assert_eq!(res.tokens.len(), 1);
        assert_eq!(res.reason, FinishReason::Length);
    }

    // Slot index 69 (>= 64) must have been cached after prefill and finished cleanly.
    let rehit = engine
        .submit(SubmitRequest::new(
            vec![79, 89, 99, 109],
            SamplingParams {
                max_tokens: 1,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("rehit")
        .collect()
        .expect("collect rehit");
    assert_eq!(rehit.cached_tokens, 4);

    engine.shutdown().expect("shutdown");
}

#[test]
fn prefill_token_0_matches_position_keyed_sampler_contract() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static");
    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 512,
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
    let seed = 4242u64;
    let tf = engine
        .teacher_force(TeacherForceRequest::new(
            prompt.clone(),
            TeacherForceMode::Prefill,
            64,
        ))
        .expect("tf");
    let last = prompt.len() - 1;
    let expected_tok0 = rk_scheduler::sampler::sample_from_topk_keyed(
        &tf.top_ids[last * 64..(last + 1) * 64],
        &tf.top_logits[last * 64..(last + 1) * 64],
        tf.row_lse[last],
        0.9,
        0.95,
        0.02,
        seed,
        last as u64,
        &mut vec![0.0; 64],
    );

    let mut req = SubmitRequest::new(
        prompt,
        SamplingParams {
            max_tokens: 4,
            temperature: 0.9,
            top_p: 0.95,
            seed: Some(seed),
            ignore_eos: true,
        },
    );
    req.min_p = 0.02;
    let got = engine
        .submit(req)
        .expect("submit")
        .collect()
        .expect("collect");
    assert_eq!(got.tokens[0], expected_tok0);

    engine.shutdown().expect("shutdown");
}
