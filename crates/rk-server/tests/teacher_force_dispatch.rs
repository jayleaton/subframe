//! Integration tests for `/v1/internal/teacher_force` dispatch metadata, provenance,
//! and removal of the misleading `decode16` alias for `verify16`.

use rk_abi::{CoreCreateConfig, CoreMetadata, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SchedulerConfig};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    SchedulerBackend, ServerConfig, TeacherForceRequest, TeacherForceResponse, TeacherForceRow,
    serve,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, Sha256, TokenHashDigest};
use rk_tokenizer::{MockTokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

struct RunningServer {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }
}

async fn spawn_server_with_cold_chunk(prefill_chunk_cold: Option<usize>) -> RunningServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let lib = rk_mock_core::load_static().unwrap();
    let sched_cfg = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 256,
        kv_budget: KvBudget {
            device_bytes: 1 << 30,
            host_ram_bytes: 1 << 30,
            nvme_bytes: 0,
        },
    };
    let mut eng_cfg = EngineConfig::from_scheduler(sched_cfg);
    if let Some(c) = prefill_chunk_cold {
        eng_cfg.prefill_chunk_cold = c;
    }
    let backend = SchedulerBackend::start(
        lib,
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".into(),
            ..Default::default()
        },
        None,
        eng_cfg,
        Arc::clone(&metrics),
    )
    .unwrap();
    let cfg = ServerConfig::new(addr.to_string(), "mock-model".into(), sched_cfg);
    let state = AppState::new(
        cfg,
        Arc::new(backend),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        metrics,
    );
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve(listener, state, async {
            let _ = rx.await;
        })
        .await;
    });
    RunningServer {
        addr,
        stop: Some(tx),
    }
}

async fn spawn_server() -> RunningServer {
    spawn_server_with_cold_chunk(None).await
}

async fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    };
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, rest.to_string())
}

#[tokio::test]
async fn teacher_force_splits_verify_from_removed_decode16_and_emits_dispatch_and_identity() {
    let srv_a = spawn_server().await;
    let srv_b = spawn_server().await;

    // 1. decode emits SF_STEP_DECODE dispatch metadata + verifiable identity.
    let decode_req =
        json!({"token_ids": [10, 20, 30, 40], "top_k": 8, "mode": "decode"}).to_string();
    let (st, body) = http_req(
        srv_a.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&decode_req),
    )
    .await;
    assert_eq!(st, 200, "body={body}");
    let dec: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(dec["mode"], "decode");
    assert_eq!(dec["dispatch"]["canonical_step_kind"], "SF_STEP_DECODE");
    assert_eq!(dec["dispatch"]["slots"], 1);
    assert_eq!(dec["dispatch"]["scored_positions"], 4);
    assert_eq!(dec["dispatch"]["logits_capture_enabled"], true);
    assert!(
        dec["server_instance_id"]
            .as_str()
            .is_some_and(|s| s.len() == 32)
    );
    assert!(dec["build_sha256"].as_str().is_some_and(|s| s.len() == 64));
    assert!(
        dec["backend_identity"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );
    assert!(
        dec["dispatch"]["dispatch_signature"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );
    assert!(
        dec["dispatch"]["trace_digest"]
            .as_str()
            .is_some_and(|s| s.starts_with("sha256:"))
    );

    // 1b. /v1/capabilities and /v1/internal/teacher_force share the exact same server_instance_id.
    let (st_cap, body_cap) = http_req(srv_a.addr, "GET", "/v1/capabilities", None).await;
    assert_eq!(st_cap, 200);
    let caps: Value = serde_json::from_str(&body_cap).unwrap();
    assert_eq!(caps["server_instance_id"], dec["server_instance_id"]);
    assert_eq!(caps["endpoint_id"], dec["server_instance_id"]);
    assert_eq!(caps["build_sha256"], dec["build_sha256"]);
    assert_eq!(caps["backend_identity"], dec["backend_identity"]);

    // 2. Distinct server instance has distinct server_instance_id.
    let (st_b, body_b) = http_req(
        srv_b.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&decode_req),
    )
    .await;
    assert_eq!(st_b, 200);
    let dec_b: Value = serde_json::from_str(&body_b).unwrap();
    assert_ne!(dec["server_instance_id"], dec_b["server_instance_id"]);

    // 3. prefill emits SF_STEP_PREFILL + ALL_ROW_LOGITS flag.
    let prefill_req = json!({"token_ids": [10, 20, 30, 40, 50, 60, 70, 80], "top_k": 8, "mode": "prefill", "chunk_size": 8}).to_string();
    let (st, body) = http_req(
        srv_a.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&prefill_req),
    )
    .await;
    assert_eq!(st, 200, "body={body}");
    let pf: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(pf["dispatch"]["canonical_step_kind"], "SF_STEP_PREFILL");
    assert_eq!(pf["dispatch"]["max_row_count"], 8);
    assert!(
        pf["dispatch"]["step_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "SF_STEP_FLAG_ALL_ROW_LOGITS")
    );

    // 4. verify / verify16 emits SF_STEP_VERIFY_REPLAY.
    for m in ["verify", "verify16"] {
        let req =
            json!({"token_ids": [10, 20, 30, 40, 50], "top_k": 8, "mode": m, "chunk_size": 4})
                .to_string();
        let (st, body) =
            http_req(srv_a.addr, "POST", "/v1/internal/teacher_force", Some(&req)).await;
        assert_eq!(st, 200, "mode={m} body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["mode"], "verify");
        assert_eq!(
            v["dispatch"]["canonical_step_kind"],
            "SF_STEP_VERIFY_REPLAY"
        );
        assert_eq!(v["dispatch"]["verify_width"], 4);
    }

    // 5. decode16 alias is rejected (HTTP 400).
    let bad_req =
        json!({"token_ids": [10, 20, 30, 40], "top_k": 8, "mode": "decode16"}).to_string();
    let (st, body) = http_req(
        srv_a.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&bad_req),
    )
    .await;
    assert_eq!(st, 400, "decode16 must fail closed: {body}");
    assert!(body.contains("decode16"));
}

#[tokio::test]
async fn teacher_force_prefill_dispatch_respects_prefill_chunk_cold_clamp() {
    let srv = spawn_server_with_cold_chunk(Some(4)).await;
    let req = json!({
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "top_k": 8,
        "mode": "prefill",
        "chunk_size": 16
    })
    .to_string();
    let (st, body) = http_req(srv.addr, "POST", "/v1/internal/teacher_force", Some(&req)).await;
    assert_eq!(st, 200, "body={body}");
    let pf: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(pf["dispatch"]["canonical_step_kind"], "SF_STEP_PREFILL");
    assert_eq!(pf["dispatch"]["max_row_count"], 4);
    assert_eq!(pf["dispatch"]["min_row_count"], 2);
    assert_eq!(pf["dispatch"]["step_count"], 3);
    assert_eq!(pf["dispatch"]["row_counts_observed"], json!([2, 4]));
    assert!(
        pf["dispatch"]["dispatch_signature"]
            .as_str()
            .is_some_and(|s| s.len() == 24)
    );
}

struct ReloadStubBackend {
    meta: Arc<CoreMetadata>,
    generation: AtomicU64,
}

impl InferenceBackend for ReloadStubBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }
    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }
    fn instance_id(&self) -> Option<&str> {
        Some("stub-reload-instance-01")
    }
    fn submit(&self, _req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        Err(BackendError::unavailable("stub"))
    }
    fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Ok(TeacherForceResponse {
            mode: req.mode,
            top_k: req.top_k,
            backend: self.meta.backend_name().to_string(),
            model_id: self.meta.model_id().to_string(),
            vocab_size: Some(self.meta.model.vocab_size),
            server_instance_id: None,
            build_sha256: None,
            backend_identity: None,
            dispatch: None,
            rows: vec![TeacherForceRow {
                top_ids: vec![1, 2],
                top_logits: vec![2.0, 1.0],
                row_lse: 2.313_261_7,
            }],
        }));
        rx
    }
    fn reload(
        &self,
        _req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        self.generation.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Ok(Arc::clone(&self.meta)));
        rx
    }
}

#[tokio::test]
async fn reload_refreshes_build_sha256_on_capabilities_and_teacher_force() {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rk_srv_reload_sha_{}_{ns}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib_a = dir.join("core_a.so");
    let lib_b = dir.join("core_b.so");
    std::fs::write(&lib_a, b"core-image-alpha").unwrap();
    std::fs::write(&lib_b, b"core-image-beta-v2").unwrap();
    let sha_a = TokenHashDigest(Sha256::digest(b"core-image-alpha")).hex64();
    let sha_b = TokenHashDigest(Sha256::digest(b"core-image-beta-v2")).hex64();

    let lib = rk_mock_core::load_static().unwrap();
    let mut core = rk_abi::CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 2,
            max_seq_len: 64,
            ..Default::default()
        },
    )
    .unwrap();
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".into(),
        ..Default::default()
    })
    .unwrap();
    let meta = Arc::new(core.snapshot_metadata().unwrap());
    drop(core);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mut cfg = ServerConfig::new(
        addr.to_string(),
        "reload-test".into(),
        SchedulerConfig {
            max_batch_size: 2,
            max_context_tokens: 64,
            kv_budget: KvBudget {
                device_bytes: 1 << 20,
                host_ram_bytes: 1 << 20,
                nvme_bytes: 0,
            },
        },
    );
    cfg.allow_reload = true;
    cfg.initial_core_path = Some(lib_a.clone());
    cfg.reload_allowed_dirs = vec![dir.clone()];
    let state = AppState::new(
        cfg,
        Arc::new(ReloadStubBackend {
            meta,
            generation: AtomicU64::new(0),
        }),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    );
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve(listener, state, async {
            let _ = rx.await;
        })
        .await;
    });

    let (_, cap_before) = http_req(addr, "GET", "/v1/capabilities", None).await;
    let cap_before: Value = serde_json::from_str(&cap_before).unwrap();
    assert_eq!(cap_before["build_sha256"], sha_a);
    assert_eq!(cap_before["server_instance_id"], "stub-reload-instance-01");

    let reload_body = json!({"core_path": lib_b.display().to_string()}).to_string();
    let (st_rel, body_rel) =
        http_req(addr, "POST", "/v1/internal/reload", Some(&reload_body)).await;
    assert_eq!(st_rel, 200, "reload failed: {body_rel}");

    let (_, cap_after) = http_req(addr, "GET", "/v1/capabilities", None).await;
    let cap_after: Value = serde_json::from_str(&cap_after).unwrap();
    assert_eq!(cap_after["build_sha256"], sha_b);
    assert_eq!(cap_after["build_digest"], sha_b);

    let tf_req = json!({"token_ids": [1], "top_k": 2, "mode": "decode"}).to_string();
    let (st_tf, tf_after) =
        http_req(addr, "POST", "/v1/internal/teacher_force", Some(&tf_req)).await;
    assert_eq!(st_tf, 200);
    let tf_after: Value = serde_json::from_str(&tf_after).unwrap();
    assert_eq!(tf_after["build_sha256"], sha_b);
    assert_eq!(tf_after["server_instance_id"], "stub-reload-instance-01");

    let _ = tx.send(());
    let _ = std::fs::remove_dir_all(&dir);
}
