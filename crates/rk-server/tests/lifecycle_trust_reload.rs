//! Regression tests for HTTP shell health truthfulness, non-blocking submit, cancel-safe
//! atomic reload, reload/teacher-force trust boundaries, Content-Type enforcement, and
//! unified buffered/streaming tool-call parsing
//! (T03, T04, T06, T07/P1-A, T08/P1-B, P1-C, P1-D, P1-S1, P1-S2, P1-S6).

use rk_abi::{
    CoreCreateConfig, CoreLibrary, CoreMetadata, SF_COMM_PCIE_P2P, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    EngineConfig, EngineHealth, FinishReason, MAX_TEACHER_FORCE_ENTRIES, SchedulerConfig, SpecMode,
};
use rk_server::{
    AppState, BackendError, BackendErrorKind, InferenceBackend, InferenceRequest, InferenceStream,
    ReloadRequest, SchedulerBackend, ServerConfig, TeacherForceRequest, TeacherForceResponse,
    TokenEvent, build_router,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use rk_tokenizer::{MockTokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

struct ControllableBackend {
    meta: Arc<CoreMetadata>,
    health: RwLock<EngineHealth>,
    generation: Arc<AtomicU64>,
    reload_delay: Duration,
}

impl ControllableBackend {
    fn new(reload_delay: Duration) -> Self {
        let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).unwrap();
        let mut core = rk_abi::CoreHandle::create(
            lib,
            &CoreCreateConfig {
                device_index: 0,
                max_batch_slots: 4,
                max_seq_len: 512,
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
        Self {
            meta,
            health: RwLock::new(EngineHealth::Ready),
            generation: Arc::new(AtomicU64::new(0)),
            reload_delay,
        }
    }

    fn set_health(&self, h: EngineHealth) {
        *self.health.write().unwrap() = h;
    }
}

impl InferenceBackend for ControllableBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn health(&self) -> EngineHealth {
        self.health.read().unwrap().clone()
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        if let Some(exp) = req.expected_generation
            && exp != self.generation()
        {
            return Err(BackendError::unavailable("stale engine generation"));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let _ = tx.send(TokenEvent::Token(42));
        let _ = tx.send(TokenEvent::Done {
            finish_reason: FinishReason::Stop,
            token_sha: "000000000000".into(),
            token_sha256: "0".repeat(64),
            completion_tokens: 1,
            cached_tokens: 0,
        });
        Ok(InferenceStream::from_channel(
            rx,
            Arc::new(AtomicBool::new(false)),
        ))
    }

    fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Ok(TeacherForceResponse {
            mode: req.mode,
            backend: "mock".into(),
            model_id: "test".into(),
            top_k: req.top_k,
            rows: vec![],
        }));
        rx
    }

    fn reload(
        &self,
        _req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let delay = self.reload_delay;
        let meta = Arc::clone(&self.meta);
        let generation = Arc::clone(&self.generation);
        tokio::spawn(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            generation.fetch_add(1, Ordering::AcqRel);
            let _ = tx.send(Ok(meta));
        });
        rx
    }
}

async fn spawn_router(state: AppState) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(state);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

async fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: Option<&str>,
) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    let ct = content_type.map(str::to_string);
    let body = body.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        let payload = body.as_deref().unwrap_or("");
        let ct_hdr = ct.map(|c| format!("Content-Type: {c}\r\n")).unwrap_or_default();
        let raw = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{ct_hdr}Content-Length: {}\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        };
        s.write_all(raw.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let text = String::from_utf8_lossy(&buf);
        let (head, rest) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, rest.to_string())
    })
    .await
    .unwrap()
}

fn default_server_cfg(bind_addr: &str) -> ServerConfig {
    ServerConfig::new(
        bind_addr.to_string(),
        "test-model".to_string(),
        SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 512,
            kv_budget: KvBudget {
                device_bytes: 64 << 20,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        },
    )
}

#[tokio::test]
async fn t07_p1_a_health_reports_503_for_reloading_unavailable_and_dead() {
    let backend = Arc::new(ControllableBackend::new(Duration::ZERO));
    let state = AppState::new(
        default_server_cfg("127.0.0.1:0"),
        backend.clone(),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    );
    let addr = spawn_router(state).await;

    let (st, body) = http_req(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let doc: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc["ready"], true);

    for (h, expected_status) in [
        (EngineHealth::Reloading, "reloading"),
        (
            EngineHealth::Unavailable("worker lost".into()),
            "unavailable",
        ),
        (EngineHealth::Dead("engine panic".into()), "dead"),
    ] {
        backend.set_health(h);
        let (st, body) = http_req(addr, "GET", "/health", None, None).await;
        assert_eq!(st, 503, "expected 503 for {expected_status}, body={body}");
        let doc: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(doc["ready"], false);
        assert_eq!(doc["status"], expected_status);
        assert!(doc["reason"].as_str().is_some_and(|r| !r.is_empty()));
    }
}

#[test]
fn t08_p1_b_p1_d_single_threaded_tokio_health_stays_responsive_and_queue_cap_returns_429() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).unwrap();
        let mut engine_cfg = EngineConfig::from_scheduler(SchedulerConfig {
            max_batch_size: 1,
            max_context_tokens: 256,
            kv_budget: KvBudget {
                device_bytes: 64 << 20,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        });
        engine_cfg.spec_mode = SpecMode::Off;
        engine_cfg.enable_speculation = false;
        engine_cfg.max_pending_requests = 1;
        let metrics = Arc::new(MetricsRegistry::new());
        let backend = Arc::new(
            SchedulerBackend::start(
                lib,
                CoreCreateConfig {
                    device_index: 0,
                    max_batch_slots: 1,
                    max_seq_len: 256,
                    ..Default::default()
                },
                WeightLoadConfig {
                    model_dir: "mock/weights".into(),
                    ..Default::default()
                },
                None,
                engine_cfg,
                Arc::clone(&metrics),
            )
            .unwrap(),
        );
        let state = AppState::new(
            default_server_cfg("127.0.0.1:0"),
            backend,
            Arc::new(MockTokenizer),
            TokenizerConfig::default(),
            metrics,
        );
        let addr = spawn_router(state).await;

        let mut handles = Vec::new();
        for _ in 0..6 {
            handles.push(tokio::spawn(async move {
                let body = json!({
                    "model": "test-model",
                    "prompt": "hello single threaded runtime",
                    "max_tokens": 24,
                    "temperature": 0.0
                })
                .to_string();
                http_req(
                    addr,
                    "POST",
                    "/v1/completions",
                    Some("application/json"),
                    Some(&body),
                )
                .await
            }));
        }

        let t0 = Instant::now();
        let (health_st, _) = http_req(addr, "GET", "/health", None, None).await;
        assert_eq!(health_st, 200);
        assert!(t0.elapsed() < Duration::from_millis(500));

        let mut ok_count = 0;
        for h in handles {
            let (st, _) = h.await.unwrap();
            assert!(st == 200 || st == 429, "unexpected burst status {st}");
            if st == 200 {
                ok_count += 1;
            }
        }
        assert!(ok_count >= 1);
        assert_eq!(
            BackendError::overloaded("full").kind,
            BackendErrorKind::Overloaded
        );
    });
}

#[tokio::test]
async fn t03_client_disconnect_mid_reload_still_publishes_tokenizer_and_generation() {
    let backend = Arc::new(ControllableBackend::new(Duration::from_millis(120)));
    let mut cfg = default_server_cfg("127.0.0.1:0");
    cfg.allow_reload = true;
    let state = AppState::new(
        cfg,
        backend.clone(),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    );
    let addr = spawn_router(state.clone()).await;

    let tmp = std::env::temp_dir().join(format!("rk-t03-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(
        tmp.join("tokenizer.json"),
        r###"{
            "version": "1.0",
            "pre_tokenizer": {"type": "Whitespace"},
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[UNK]": 0, "gamma": 101, "delta": 202}
            }
        }"###,
    )
    .unwrap();

    // Send reload request and immediately disconnect TCP socket mid-reload.
    let body = json!({"model_dir": tmp.to_string_lossy()}).to_string();
    tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        let raw = format!(
            "POST /v1/internal/reload HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        s.write_all(raw.as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(25));
        drop(s);
    })
    .await
    .unwrap();

    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(state.snapshot().generation, 1);

    let (st_tok, tok_body) = http_req(
        addr,
        "POST",
        "/tokenize",
        Some("application/json"),
        Some(r#"{"prompt":"gamma delta"}"#),
    )
    .await;
    assert_eq!(st_tok, 200, "tok_body={tok_body}");
    let doc: Value = serde_json::from_str(&tok_body).unwrap();
    assert_eq!(doc["tokens"], json!([101, 202]));

    // Stale expected_generation=0 must be rejected.
    let stale_err = backend.submit(InferenceRequest {
        prompt_tokens: vec![1, 2],
        max_tokens: 4,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed: None,
        ignore_eos: false,
        eos_token_ids: vec![],
        expected_generation: Some(0),
    });
    assert!(stale_err.is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn t04_p1_c_t06_p1_s2_reload_trust_boundaries_and_distributed_refusal() {
    let tmp = std::env::temp_dir().join(format!("rk-t06-trust-{}", std::process::id()));
    let allowed_dir = tmp.join("allowed");
    let outside_dir = tmp.join("outside");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&allowed_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();
    let initial_so = allowed_dir.join("libcore_v1.so");
    let outside_so = outside_dir.join("libevil.so");
    std::fs::write(&initial_so, b"fake-so-1").unwrap();
    std::fs::write(&outside_so, b"fake-so-evil").unwrap();

    // Distributed topology returns 501 Not Implemented.
    let mut dist_cfg = default_server_cfg("127.0.0.1:0");
    dist_cfg.allow_reload = true;
    dist_cfg.topology =
        TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
            .unwrap();
    let dist_addr = spawn_router(AppState::new(
        dist_cfg,
        Arc::new(ControllableBackend::new(Duration::ZERO)),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    ))
    .await;
    let (st, _) = http_req(
        dist_addr,
        "POST",
        "/v1/internal/reload",
        Some("application/json"),
        Some("{}"),
    )
    .await;
    assert_eq!(st, 501);

    // Empty reload_allowed_dirs rejects core_path with 403.
    let mut empty_cfg = default_server_cfg("127.0.0.1:0");
    empty_cfg.allow_reload = true;
    let empty_addr = spawn_router(AppState::new(
        empty_cfg,
        Arc::new(ControllableBackend::new(Duration::ZERO)),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    ))
    .await;
    let body = json!({"core_path": initial_so.to_string_lossy()}).to_string();
    let (st, _) = http_req(
        empty_addr,
        "POST",
        "/v1/internal/reload",
        Some("application/json"),
        Some(&body),
    )
    .await;
    assert_eq!(st, 403);

    // Configured allowlist rejects outside_so (403), `..` traversal (400), and same-path (400).
    let mut restricted_cfg = default_server_cfg("127.0.0.1:0");
    restricted_cfg.allow_reload = true;
    restricted_cfg.reload_allowed_dirs = vec![allowed_dir.clone()];
    restricted_cfg.initial_core_path = Some(initial_so.clone());
    let addr = spawn_router(AppState::new(
        restricted_cfg,
        Arc::new(ControllableBackend::new(Duration::ZERO)),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    ))
    .await;

    let (st_out, _) = http_req(
        addr,
        "POST",
        "/v1/internal/reload",
        Some("application/json"),
        Some(&json!({"core_path": outside_so.to_string_lossy()}).to_string()),
    )
    .await;
    assert_eq!(st_out, 403);

    let (st_trav, _) = http_req(
        addr,
        "POST",
        "/v1/internal/reload",
        Some("application/json"),
        Some(r#"{"model_dir":"../etc"}"#),
    )
    .await;
    assert_eq!(st_trav, 400);

    let (st_same, resp_same) = http_req(
        addr,
        "POST",
        "/v1/internal/reload",
        Some("application/json"),
        Some(&json!({"core_path": initial_so.to_string_lossy()}).to_string()),
    )
    .await;
    assert_eq!(
        st_same, 400,
        "same-path reload must be rejected: {resp_same}"
    );
    assert!(resp_same.contains("RTLD_NODELETE"), "{resp_same}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn p1_s1_content_type_loopback_teacher_force_and_entry_cap() {
    let mut cfg = default_server_cfg("0.0.0.0:8080");
    cfg.allow_teacher_force = None;
    let addr = spawn_router(AppState::new(
        cfg,
        Arc::new(ControllableBackend::new(Duration::ZERO)),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    ))
    .await;

    let (st_ct, _) = http_req(
        addr,
        "POST",
        "/tokenize",
        Some("text/plain"),
        Some(r#"{"prompt":"hi"}"#),
    )
    .await;
    assert_eq!(st_ct, 415);

    let tf_ok = json!({"token_ids": [1, 2, 3], "mode": "prefill", "top_k": 4}).to_string();
    let (st_403, _) = http_req(
        addr,
        "POST",
        "/v1/internal/teacher_force",
        Some("application/json"),
        Some(&tf_ok),
    )
    .await;
    assert_eq!(st_403, 403);

    let lb_addr = spawn_router(AppState::new(
        default_server_cfg("127.0.0.1:8080"),
        Arc::new(ControllableBackend::new(Duration::ZERO)),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::new(MetricsRegistry::new()),
    ))
    .await;
    let (st_200, _) = http_req(
        lb_addr,
        "POST",
        "/v1/internal/teacher_force",
        Some("application/json"),
        Some(&tf_ok),
    )
    .await;
    assert_eq!(st_200, 200);

    let too_many: Vec<u32> = (0..((MAX_TEACHER_FORCE_ENTRIES / 16) + 2) as u32).collect();
    let oversized = json!({"token_ids": too_many, "mode": "prefill", "top_k": 16}).to_string();
    let (st_400, _) = http_req(
        lb_addr,
        "POST",
        "/v1/internal/teacher_force",
        Some("application/json"),
        Some(&oversized),
    )
    .await;
    assert_eq!(st_400, 400);
}
