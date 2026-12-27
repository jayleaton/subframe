//! Multi-rank TP, PP, and hybrid TPxPP distributed control-plane integration tests.
//!
//! Proves bit-for-bit parity against single-rank baseline across TP2/TP4/TP8, PP2/PP4/PP8,
//! hybrid TP2xPP2 (world=4) and TP4xPP2 (world=8), CoW prefix cache, native MTP, external
//! drafter VERIFY_REPLAY, seeded sampling, teacher_force, hot-reload, and fail-closed
//! follower disconnect handling.

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, SF_COMM_PCIE_P2P, SF_STEP_DECODE,
    SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, StepInputView,
    StepOutputView, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    CoordinatorRendezvous, DrafterLoadConfig, EngineConfig, EngineError, EngineHandle,
    FollowerConfig, ReloadConfig, SamplingParams, SchedulerConfig, SpecMode, SubmitRequest,
    TeacherForceMode, TeacherForceRequest, VisionPayload, run_follower,
};
use rk_telemetry::MetricsRegistry;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const PP_SENTINEL_TOKEN: u32 = 0xFFFF_FF00;
const PP_SENTINEL_LOGIT: f32 = -9999.0;

#[derive(Debug, PartialEq)]
struct SuiteReceipt {
    cold_tokens: Vec<u32>,
    cold_digest: [u8; 32],
    prefix_hit_tokens: Vec<u32>,
    prefix_hit_cached: u32,
    sampled_tokens: Vec<u32>,
    tf_prefill_ids: Vec<u32>,
    tf_prefill_logits: Vec<f32>,
    tf_prefill_lse: Vec<f32>,
    tf_decode_ids: Vec<u32>,
    tf_decode_logits: Vec<f32>,
    tf_decode_lse: Vec<f32>,
}

fn mock_lib() -> Arc<CoreLibrary> {
    unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock vtable")
}

fn greedy(max_tokens: u32) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        seed: None,
        ignore_eos: true,
    }
}

fn mock_create_cfg(
    device_index: u32,
    max_batch_slots: u32,
    max_seq_len: u32,
    topo: TopologyConfig,
) -> CoreCreateConfig {
    CoreCreateConfig {
        device_index,
        max_batch_slots,
        max_seq_len,
        topology: Some(topo),
        ..Default::default()
    }
}

fn mock_weight_cfg() -> WeightLoadConfig {
    WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    }
}

fn base_engine_cfg(spec_mode: SpecMode) -> EngineConfig {
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 256 << 20,
            host_ram_bytes: 256 << 20,
            nvme_bytes: 0,
        },
    });
    cfg.spec_mode = spec_mode;
    cfg.enable_speculation = spec_mode != SpecMode::Off;
    cfg.enable_prefix_cache = true;
    cfg.prefill_chunk_cold = 64;
    cfg.prefill_chunk_mixed = 32;
    cfg
}

fn execute_suite(engine: &EngineHandle) -> SuiteReceipt {
    let prompt_a: Vec<u32> = (10..34).collect();
    let mut prompt_b = prompt_a.clone();
    prompt_b.extend_from_slice(&[99, 101, 103, 105]);

    let cold = engine
        .submit(SubmitRequest::new(prompt_a, greedy(16)))
        .expect("submit cold")
        .collect()
        .expect("collect cold");

    let hit = engine
        .submit(SubmitRequest::new(prompt_b, greedy(16)))
        .expect("submit prefix hit")
        .collect()
        .expect("collect prefix hit");

    let sampled = engine
        .submit(SubmitRequest::new(
            vec![5, 11, 17, 23, 29, 31],
            SamplingParams {
                max_tokens: 12,
                temperature: 0.8,
                top_p: 0.9,
                seed: Some(42),
                ignore_eos: true,
            },
        ))
        .expect("submit sampled")
        .collect()
        .expect("collect sampled");

    let tf_prefill = engine
        .teacher_force(TeacherForceRequest {
            token_ids: vec![7, 13, 19, 25, 31, 37],
            mode: TeacherForceMode::Prefill,
            top_k: 16,
        })
        .expect("teacher_force prefill");

    let tf_decode = engine
        .teacher_force(TeacherForceRequest {
            token_ids: vec![7, 13, 19, 25, 31, 37],
            mode: TeacherForceMode::Decode,
            top_k: 16,
        })
        .expect("teacher_force decode");

    for &tok in cold
        .tokens
        .iter()
        .chain(hit.tokens.iter())
        .chain(sampled.tokens.iter())
    {
        assert_ne!(
            tok, PP_SENTINEL_TOKEN,
            "received non-terminal PP sentinel token in coordinator output!"
        );
    }
    for &logit in tf_prefill
        .top_logits
        .iter()
        .chain(tf_decode.top_logits.iter())
    {
        assert_ne!(
            logit, PP_SENTINEL_LOGIT,
            "received non-terminal PP sentinel logit in teacher_force!"
        );
    }

    SuiteReceipt {
        cold_tokens: cold.tokens,
        cold_digest: cold.digest.0,
        prefix_hit_tokens: hit.tokens,
        prefix_hit_cached: hit.cached_tokens,
        sampled_tokens: sampled.tokens,
        tf_prefill_ids: tf_prefill.top_ids,
        tf_prefill_logits: tf_prefill.top_logits,
        tf_prefill_lse: tf_prefill.row_lse,
        tf_decode_ids: tf_decode.top_ids,
        tf_decode_logits: tf_decode.top_logits,
        tf_decode_lse: tf_decode.row_lse,
    }
}

fn run_single_rank_suite(spec_mode: SpecMode, use_drafter: bool) -> SuiteReceipt {
    let drafter_cfg = use_drafter.then(|| DrafterLoadConfig {
        drafter_dir: "mock/drafter".to_string(),
        max_draft_width: 0,
        flags: 0,
    });
    let engine = EngineHandle::spawn(
        mock_lib(),
        CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 16,
            max_seq_len: 1024,
            ..Default::default()
        },
        mock_weight_cfg(),
        drafter_cfg,
        base_engine_cfg(spec_mode),
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn single-rank engine");
    let receipt = execute_suite(&engine);
    engine.shutdown().expect("shutdown single-rank");
    receipt
}

fn spawn_cluster(
    tp: u32,
    pp: u32,
    ep: u32,
    spec_mode: SpecMode,
    drafter_cfg: Option<DrafterLoadConfig>,
) -> (
    EngineHandle,
    Vec<thread::JoinHandle<Result<(), EngineError>>>,
) {
    let lib = mock_lib();
    let rank0_topo =
        TopologyConfig::from_dims(tp, pp, ep, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .expect("valid rank0 topology");
    let rdv = CoordinatorRendezvous::bind(rank0_topo, Some("127.0.0.1:0"), Duration::from_secs(15))
        .expect("bind rendezvous");
    let (rdv_addr, rdv_topo) = (rdv.local_addr().to_string(), rdv.topology().clone());
    let mut followers = Vec::new();
    for rank in 1..rdv_topo.world_size {
        let (f_lib, f_topo, f_addr, f_drafter) = (
            Arc::clone(&lib),
            rdv_topo.for_rank(rank).expect("follower topology"),
            rdv_addr.clone(),
            drafter_cfg.clone(),
        );
        followers.push(thread::spawn(move || {
            let mut fcfg = FollowerConfig::new(
                f_lib,
                mock_create_cfg(rank, 16, 1024, f_topo),
                mock_weight_cfg(),
                f_addr,
            );
            fcfg.drafter_cfg = f_drafter;
            fcfg.connect_timeout = Duration::from_secs(15);
            run_follower(fcfg)
        }));
    }
    let engine = EngineHandle::spawn_distributed(
        lib,
        mock_create_cfg(0, 16, 1024, rdv_topo),
        mock_weight_cfg(),
        drafter_cfg,
        base_engine_cfg(spec_mode),
        Arc::new(MetricsRegistry::new()),
        rdv,
    )
    .expect("spawn distributed engine");
    (engine, followers)
}

fn run_distributed_suite(
    tp: u32,
    pp: u32,
    ep: u32,
    spec_mode: SpecMode,
    use_drafter: bool,
) -> SuiteReceipt {
    let drafter_cfg = use_drafter.then(|| DrafterLoadConfig {
        drafter_dir: "mock/drafter".to_string(),
        max_draft_width: 0,
        flags: 0,
    });
    let (engine, followers) = spawn_cluster(tp, pp, ep, spec_mode, drafter_cfg);

    let meta = engine.metadata();
    let expected_topo = format!(
        "\"topology\":{{\"tp_size\":{tp},\"pp_size\":{pp},\"ep_size\":{ep},\"tp_rank\":0,\"pp_rank\":0,\"ep_rank\":0,\"world_size\":{},\"global_rank\":0,\"comm_transport\":\"pcie_p2p\",\"is_pp_terminal\":{}}}",
        tp * pp * ep,
        pp == 1
    );
    assert!(
        meta.capabilities_json.contains(&expected_topo),
        "capabilities_json missing expected topology {expected_topo}: {}",
        meta.capabilities_json
    );

    let receipt = execute_suite(&engine);
    engine.shutdown().expect("shutdown distributed engine");

    for (idx, handle) in followers.into_iter().enumerate() {
        let res = handle.join().expect("follower thread panicked");
        assert!(
            res.is_ok(),
            "follower rank {} exited with error: {:?}",
            idx + 1,
            res
        );
    }
    receipt
}

#[test]
fn pp_non_terminal_mock_core_emits_unmistakable_sentinel_negative_control() {
    let topo = TopologyConfig::from_dims(1, 2, 1, 0, SF_COMM_PCIE_P2P, None, 0).unwrap();
    let mut core =
        CoreHandle::create(mock_lib(), &mock_create_cfg(0, 4, 128, topo)).expect("pp2 rank0");
    core.load_weights(&mock_weight_cfg()).expect("load weights");

    let slot = core.slot_alloc().expect("slot_alloc");
    let mut out_tok = [0u32; 1];
    let mut top_ids = [0u32; 4];
    let mut top_logits = [0.0f32; 4];
    let mut row_lse = [0.0f32; 1];
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK,
            top_k: 4,
            slot_ids: &[slot],
            pos_offsets: &[0],
            row_counts: &[3],
            token_ids: &[10, 20, 30],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut out_tok),
            out_accepted_counts: None,
            out_top_ids: Some(&mut top_ids),
            out_top_logits: Some(&mut top_logits),
            out_row_lse: Some(&mut row_lse),
            out_topk_rows_cap: 1,
        },
        None,
    )
    .expect("prefill");
    assert_eq!(out_tok[0], PP_SENTINEL_TOKEN);
    assert_eq!(top_logits[0], PP_SENTINEL_LOGIT);

    core.step(
        &StepInputView {
            mode: SF_STEP_DECODE,
            flags: SF_STEP_FLAG_DETERMINISTIC,
            top_k: 0,
            slot_ids: &[slot],
            pos_offsets: &[3],
            row_counts: &[1],
            token_ids: &[40],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut out_tok),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("decode");
    assert_eq!(out_tok[0], PP_SENTINEL_TOKEN);
    core.slot_free(slot).expect("slot_free");
}

#[test]
fn tp2_tp4_tp8_match_single_rank_across_all_modes() {
    let base_plain = run_single_rank_suite(SpecMode::Off, false);
    let base_mtp = run_single_rank_suite(SpecMode::Mtp, false);
    let base_draft = run_single_rank_suite(SpecMode::Draft, true);
    assert!(base_plain.prefix_hit_cached > 0, "expected CoW prefix hit");

    for tp in [2u32, 4, 8] {
        assert_eq!(
            run_distributed_suite(tp, 1, 1, SpecMode::Off, false),
            base_plain,
            "TP{tp} plain decode mismatch"
        );
        assert_eq!(
            run_distributed_suite(tp, 1, 1, SpecMode::Mtp, false),
            base_mtp,
            "TP{tp} MTP mismatch"
        );
        assert_eq!(
            run_distributed_suite(tp, 1, 1, SpecMode::Draft, true),
            base_draft,
            "TP{tp} external drafter VERIFY_REPLAY mismatch"
        );
    }
}

#[test]
fn pp2_pp4_pp8_collect_terminal_stage_output_and_match_single_rank() {
    let base_plain = run_single_rank_suite(SpecMode::Off, false);
    let base_mtp = run_single_rank_suite(SpecMode::Mtp, false);
    let base_draft = run_single_rank_suite(SpecMode::Draft, true);

    for pp in [2u32, 4, 8] {
        assert_eq!(
            run_distributed_suite(1, pp, 1, SpecMode::Off, false),
            base_plain,
            "PP{pp} plain decode mismatch"
        );
        assert_eq!(
            run_distributed_suite(1, pp, 1, SpecMode::Mtp, false),
            base_mtp,
            "PP{pp} MTP mismatch"
        );
        assert_eq!(
            run_distributed_suite(1, pp, 1, SpecMode::Draft, true),
            base_draft,
            "PP{pp} external drafter VERIFY_REPLAY mismatch"
        );
    }
}

#[test]
fn hybrid_tp2_pp2_and_tp4_pp2_match_single_rank() {
    let base_plain = run_single_rank_suite(SpecMode::Off, false);
    let base_mtp = run_single_rank_suite(SpecMode::Mtp, false);
    let base_draft = run_single_rank_suite(SpecMode::Draft, true);

    for (tp, pp) in [(2u32, 2u32), (4, 2)] {
        assert_eq!(
            run_distributed_suite(tp, pp, 1, SpecMode::Off, false),
            base_plain,
            "TP{tp}xPP{pp} plain decode mismatch"
        );
        assert_eq!(
            run_distributed_suite(tp, pp, 1, SpecMode::Mtp, false),
            base_mtp,
            "TP{tp}xPP{pp} MTP mismatch"
        );
        assert_eq!(
            run_distributed_suite(tp, pp, 1, SpecMode::Draft, true),
            base_draft,
            "TP{tp}xPP{pp} external drafter VERIFY_REPLAY mismatch"
        );
    }
}

#[test]
fn distributed_hot_reload_tp2_pp2_preserves_parity() {
    let baseline = run_single_rank_suite(SpecMode::Off, false);
    let (engine, followers) = spawn_cluster(2, 2, 1, SpecMode::Off, None);
    assert_eq!(execute_suite(&engine), baseline);
    engine
        .reload(ReloadConfig {
            model_dir: Some("mock/weights".to_string()),
            ..Default::default()
        })
        .expect("multi-rank reload succeeds");
    assert_eq!(execute_suite(&engine), baseline);
    engine.shutdown().expect("shutdown");
    for h in followers {
        h.join().expect("join").expect("follower ok");
    }
}

#[test]
fn recoverable_vision_encode_error_keeps_tp2_and_pp2_healthy() {
    let baseline = run_single_rank_suite(SpecMode::Off, false);
    for (tp, pp) in [(2u32, 1u32), (1, 2)] {
        let (engine, followers) = spawn_cluster(tp, pp, 1, SpecMode::Off, None);
        let mut bad_req = SubmitRequest::new(vec![10, 20, 30, 40], greedy(4));
        bad_req.vision_inputs.push(VisionPayload {
            dtype: 999,
            width: 4,
            height: 4,
            channels: 3,
            insert_token_pos: 0,
            data: vec![0u8; 16],
        });
        let err = engine
            .submit(bad_req)
            .expect("submit bad vision")
            .collect()
            .expect_err("invalid vision dtype must fail");
        assert!(
            matches!(err, EngineError::Execution(_)),
            "TP{tp}xPP{pp} expected Execution error, got {err:?}"
        );
        // Cluster framing must remain synchronized after the recoverable error + slot_free cleanup.
        assert_eq!(
            execute_suite(&engine),
            baseline,
            "TP{tp}xPP{pp} healthy request failed or diverged after recoverable vision_encode error"
        );
        engine.shutdown().expect("shutdown");
        for h in followers {
            h.join().expect("join").expect("follower ok");
        }
    }
}

fn spawn_dropping_fake_follower(addr: String, topo: TopologyConfig) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut s = TcpStream::connect(&addr).expect("connect fake follower");
        let mut payload = Vec::with_capacity(44);
        payload.extend_from_slice(b"SFCP");
        for v in [
            2u32,
            topo.tp_size,
            topo.pp_size,
            topo.ep_size,
            topo.world_size,
            topo.global_rank,
            topo.tp_rank,
            topo.pp_rank,
            topo.ep_rank,
            0u32, // empty rendezvous token
        ] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut frame = Vec::with_capacity(8 + payload.len());
        frame.extend_from_slice(&[0x01, 0, 0, 0]);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&payload);
        s.write_all(&frame).expect("write hello");

        let mut hdr = [0u8; 8];
        s.read_exact(&mut hdr).expect("read welcome hdr");
        let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).expect("read welcome body");

        let mut ready = Vec::with_capacity(29);
        ready.extend_from_slice(&[0x03, 0, 0, 0]);
        ready.extend_from_slice(&21u32.to_le_bytes());
        ready.extend_from_slice(&0i32.to_le_bytes());
        ready.extend_from_slice(&0u32.to_le_bytes());
        ready.extend_from_slice(&0u32.to_le_bytes());
        ready.extend_from_slice(&8u32.to_le_bytes());
        ready.extend_from_slice(&256u32.to_le_bytes());
        ready.push(0u8);
        s.write_all(&ready).expect("write ready");
        drop(s);
    })
}

#[test]
fn follower_disconnect_fails_closed_without_hanging_for_tp_and_pp() {
    for (tp, pp) in [(2u32, 1u32), (1, 2)] {
        let lib = mock_lib();
        let rank0_topo =
            TopologyConfig::from_dims(tp, pp, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
                .unwrap();
        let rdv =
            CoordinatorRendezvous::bind(rank0_topo, Some("127.0.0.1:0"), Duration::from_secs(10))
                .unwrap();
        let rdv_addr = rdv.local_addr().to_string();
        let rdv_topo = rdv.topology().clone();
        let f_topo = rdv_topo.for_rank(1).unwrap();

        let fake = spawn_dropping_fake_follower(rdv_addr, f_topo);
        let engine = EngineHandle::spawn_distributed(
            lib,
            mock_create_cfg(0, 8, 256, rdv_topo),
            mock_weight_cfg(),
            None,
            base_engine_cfg(SpecMode::Off),
            Arc::new(MetricsRegistry::new()),
            rdv,
        )
        .expect("engine starts after Ready");
        fake.join().expect("fake follower exited");

        let t0 = Instant::now();
        let res = engine
            .submit(SubmitRequest::new(vec![1, 2, 3, 4], greedy(4)))
            .expect("submit")
            .collect();
        let elapsed = t0.elapsed();
        assert!(
            matches!(res, Err(EngineError::Execution(_))),
            "TP{tp}xPP{pp} expected fail-closed Execution error after follower drop, got {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "TP{tp}xPP{pp} took too long ({elapsed:?}) to detect dead follower"
        );
        engine.shutdown().expect("clean shutdown after fault");
    }
}
