//! Regression tests for `rk-server` review findings B4, S6, S7, and N4.

use rk_abi::{CoreCreateConfig, CoreLibrary, CoreMetadata, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, FinishReason, SchedulerConfig};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    SchedulerBackend, ServerConfig, TeacherForceRequest, TeacherForceResponse, TokenEvent,
    build_router,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

struct TestServer {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

/// Custom tokenizer mapping each token ID 1..=N to a scripted text piece.
struct PieceTokenizer {
    pieces: Vec<String>,
}

impl Tokenizer for PieceTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        vec![1; text.len().clamp(1, 8)]
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(p) = self.pieces.get(id as usize) {
                out.push_str(p);
            }
        }
        out
    }

    fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn eos_token_id(&self) -> u32 {
        9999
    }
}

struct ScriptedBackend {
    meta: Arc<CoreMetadata>,
    token_ids: Vec<u32>,
    hold_open: bool,
    reported_running: u64,
}

impl InferenceBackend for ScriptedBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot {
            running: self.reported_running,
            waiting: 0,
            ..Default::default()
        }
    }

    fn submit(&self, _req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let ids = self.token_ids.clone();
        let hold_open = self.hold_open;
        tokio::spawn(async move {
            for &id in &ids {
                let _ = tx.send(TokenEvent::Token(id));
            }
            if hold_open {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            let _ = tx.send(TokenEvent::Done {
                finish_reason: FinishReason::Stop,
                token_sha: "000000000000".to_string(),
                token_sha256: "0".repeat(64),
                completion_tokens: ids.len(),
                cached_tokens: 0,
            });
        });
        Ok(InferenceStream::from_channel(rx, cancel))
    }

    fn teacher_force(
        &self,
        _req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::internal("unused")));
        rx
    }

    fn reload(
        &self,
        _req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Ok(Arc::clone(&self.meta)));
        rx
    }
}

fn mock_metadata() -> Arc<CoreMetadata> {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock");
    let mut core = rk_abi::CoreHandle::create(lib, &CoreCreateConfig::default()).expect("create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load");
    Arc::new(core.snapshot_metadata().expect("meta"))
}

async fn spawn_scripted(
    pieces: Vec<&str>,
    token_ids: Vec<u32>,
    hold_open: bool,
    reported_running: u64,
) -> TestServer {
    let sched_cfg = SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "mock-reference-0.1b".to_string(),
        sched_cfg,
    );
    let backend = Arc::new(ScriptedBackend {
        meta: mock_metadata(),
        token_ids,
        hold_open,
        reported_running,
    });
    let tokenizer = Arc::new(PieceTokenizer {
        pieces: pieces.into_iter().map(str::to_string).collect(),
    });
    let state = AppState::new(
        cfg,
        backend,
        tokenizer,
        TokenizerConfig::mock_default(),
        Arc::new(MetricsRegistry::new()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state))
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    TestServer {
        addr,
        shutdown: Some(tx),
    }
}

async fn http_raw(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    let body = body.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let req = match body.as_deref() {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
        };
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read");
        let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("sep");
        let head = String::from_utf8_lossy(&raw[..sep]);
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status");
        let body_bytes = &raw[sep + 4..];
        let decoded = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            decode_chunked_bytes(body_bytes)
        } else {
            String::from_utf8_lossy(body_bytes).into_owned()
        };
        (status, decoded)
    })
    .await
    .expect("blocking")
}

fn decode_chunked_bytes(mut b: &[u8]) -> String {
    let mut out = Vec::new();
    while let Some(pos) = b.windows(2).position(|w| w == b"\r\n") {
        let hex = std::str::from_utf8(&b[..pos])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let Ok(len) = usize::from_str_radix(hex, 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        let rest = &b[pos + 2..];
        if rest.len() < len {
            break;
        }
        out.extend_from_slice(&rest[..len]);
        b = rest[len..].strip_prefix(b"\r\n").unwrap_or(&rest[len..]);
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_sse(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data:").map(str::trim))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("valid sse json"))
        .collect()
}

#[tokio::test]
async fn b4_sse_extracts_xml_and_bracket_tool_calls_without_leaking_tags() {
    // XML `<tool_call>` split across chunks + leaked control tag `<|python_tag|>`.
    let srv = spawn_scripted(
        vec![
            "",
            "Sure! ",
            "<tool_ca",
            "ll>{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}",
            "</tool_",
            "call><|python_tag|>",
        ],
        vec![1, 2, 3, 4, 5],
        false,
        0,
    )
    .await;

    let req = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": "read README"}],
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
        "stream": true
    })
    .to_string();
    let (st, body) = http_raw(srv.addr, "POST", "/v1/chat/completions", Some(&req)).await;
    assert_eq!(st, 200, "body={body}");
    let events = parse_sse(&body);
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut finish = None;
    for ev in &events {
        let c = &ev["choices"][0];
        if let Some(s) = c["delta"]["content"].as_str() {
            content.push_str(s);
        }
        if let Some(arr) = c["delta"]["tool_calls"].as_array() {
            calls.extend(arr.clone());
        }
        if let Some(f) = c["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(content, "Sure! ");
    assert!(!content.contains("<tool_call>") && !content.contains("<|python_tag|>"));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["index"], 0);
    assert_eq!(calls[0]["function"]["name"], "read_file");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"path":"README.md"}"#);
    assert_eq!(finish.as_deref(), Some("tool_calls"));

    // Bracket `[TOOL_CALLS]` format flushed at stream end.
    let srv2 = spawn_scripted(
        vec![
            "",
            "[TOOL_",
            "CALLS][{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}]",
        ],
        vec![1, 2],
        false,
        0,
    )
    .await;
    let (st2, body2) = http_raw(srv2.addr, "POST", "/v1/chat/completions", Some(&req)).await;
    assert_eq!(st2, 200);
    let events2 = parse_sse(&body2);
    let mut calls2 = Vec::new();
    let mut finish2 = None;
    for ev in &events2 {
        if let Some(arr) = ev["choices"][0]["delta"]["tool_calls"].as_array() {
            calls2.extend(arr.clone());
        }
        if let Some(f) = ev["choices"][0]["finish_reason"].as_str() {
            finish2 = Some(f.to_string());
        }
    }
    assert_eq!(calls2.len(), 1);
    assert_eq!(calls2[0]["function"]["name"], "list_dir");
    assert_eq!(finish2.as_deref(), Some("tool_calls"));
}

#[tokio::test]
async fn s7_done_tail_includes_assistant_role_and_load_reports_scheduler_running() {
    // 1. All content buffered until Done (partial tag prefix "<tool_" with tools offered) -> role included.
    let srv = spawn_scripted(vec!["", "<tool_"], vec![1], false, 0).await;
    let req_with_tools = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "noop", "parameters": {}}}],
        "stream": true
    })
    .to_string();
    let (st, body) = http_raw(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(&req_with_tools),
    )
    .await;
    assert_eq!(st, 200);
    let events = parse_sse(&body);
    assert!(
        events
            .iter()
            .any(|ev| ev["choices"][0]["delta"]["role"].as_str() == Some("assistant")),
        "Done-tail-only SSE stream must emit role=assistant: {events:?}"
    );

    let req = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true
    })
    .to_string();

    // 2. /v1/load must report snap.running directly (0) even while an HTTP request is active (1).
    let srv_load = spawn_scripted(vec!["", "hi"], vec![1], true, 0).await;
    let addr = srv_load.addr;
    let req_clone = req.clone();
    let inflight = tokio::spawn(async move {
        http_raw(addr, "POST", "/v1/chat/completions", Some(&req_clone)).await
    });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let (st_l, load_body) = http_raw(addr, "GET", "/v1/load", None).await;
    assert_eq!(st_l, 200);
    let load: Value = serde_json::from_str(&load_body).unwrap();
    assert_eq!(
        load["http_active"]["chat_completions"], 1,
        "expected active HTTP chat request"
    );
    assert_eq!(
        load["running"], 0,
        "/v1/load running must reflect scheduler snap.running directly, not HTTP active count"
    );
    let (st_done, _) = inflight.await.unwrap();
    assert_eq!(st_done, 200);
}

#[tokio::test]
async fn s6_reload_refreshes_tokenizer_and_n4_rejects_unsupported_sampling_fields() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock");
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig::default(),
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            None,
            EngineConfig::from_scheduler(sched_cfg),
            Arc::clone(&metrics),
        )
        .expect("start"),
    );
    let tmp = std::env::temp_dir().join(format!("rk-s6-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let mut cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "mock-reference-0.1b".to_string(),
        sched_cfg,
    );
    cfg.allow_reload = true;
    cfg.reload_allowed_dirs = vec![tmp.clone()];
    let state = AppState::new(
        cfg,
        backend,
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        metrics,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state))
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    let _srv = TestServer {
        addr,
        shutdown: Some(tx),
    };

    // N4: non-zero presence_penalty, non-zero frequency_penalty, and logprobs: true -> HTTP 400.
    for payload in [
        r#"{"model":"mock-reference-0.1b","prompt":"hi","max_tokens":4,"presence_penalty":0.5}"#,
        r#"{"model":"mock-reference-0.1b","prompt":"hi","max_tokens":4,"frequency_penalty":-0.5}"#,
        r#"{"model":"mock-reference-0.1b","prompt":"hi","max_tokens":4,"logprobs":true}"#,
    ] {
        let (st, body) = http_raw(addr, "POST", "/v1/completions", Some(payload)).await;
        assert_eq!(st, 400, "payload={payload} body={body}");
    }
    // Zero penalties & logprobs: false remain accepted.
    let (st_ok, body_ok) = http_raw(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"mock-reference-0.1b","prompt":"hi","max_tokens":2,"presence_penalty":0.0,"frequency_penalty":0.0,"logprobs":false}"#),
    )
    .await;
    assert_eq!(st_ok, 200, "body={body_ok}");

    // S6: reload with a model_dir carrying a custom tokenizer.json swaps AppState's tokenizer!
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
                "vocab": {"[UNK]": 0, "alpha": 77, "beta": 88}
            }
        }"###,
    )
    .expect("write tokenizer.json");

    let rel_body = json!({"model_dir": tmp.to_string_lossy()}).to_string();
    let (st_rel, rel_resp) = http_raw(addr, "POST", "/v1/internal/reload", Some(&rel_body)).await;
    assert_eq!(st_rel, 200, "reload resp={rel_resp}");

    let (st_tok, tok_resp) = http_raw(
        addr,
        "POST",
        "/tokenize",
        Some(r#"{"prompt":"alpha beta"}"#),
    )
    .await;
    assert_eq!(st_tok, 200, "tok resp={tok_resp}");
    let tok_doc: Value = serde_json::from_str(&tok_resp).unwrap();
    assert_eq!(tok_doc["tokens"], json!([77, 88]));

    let _ = std::fs::remove_dir_all(&tmp);
}
