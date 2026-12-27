//! Pre-launch HTTP/SSE parity tests covering:
//! - P0-1: Real Jinja chat templates (fail-closed missing/broken template, custom kwargs).
//! - P0-3: Fail-closed HTTP 400 on multimodal content parts and unsupported parameters, plus
//!   `stop` string matching (scalar & array) across JSON and SSE for completions and chat.
//! - P0-4: Tool-call parser never strips markup when `allow_tools == false`, and reasoning
//!   `<think>` splitting is strictly opt-in (off by default).
//! - P0-5: Wire metadata field renamed from `recipe_kit` to `subframe`.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, FinishReason, SchedulerConfig, SpecMode};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    SchedulerBackend, ServerConfig, TeacherForceRequest, TeacherForceResponse, TokenEvent,
    build_router,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHasher};
use rk_tokenizer::{ByteTokenizer, ThinkTags, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

fn test_sched_cfg() -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    }
}

fn mock_metadata() -> Arc<CoreMetadata> {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock lib");
    let core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 1024,
            ..Default::default()
        },
    )
    .expect("create mock core");
    Arc::new(core.snapshot_metadata().expect("snapshot metadata"))
}

struct ScriptedBackend {
    output_text: String,
    meta: Arc<CoreMetadata>,
}

impl ScriptedBackend {
    fn new(output_text: impl Into<String>) -> Self {
        Self {
            output_text: output_text.into(),
            meta: mock_metadata(),
        }
    }
}

impl InferenceBackend for ScriptedBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let bytes = self.output_text.as_bytes();
        let limit = bytes.len().min(req.max_tokens as usize);
        let mut hasher = TokenHasher::new();
        for &b in &bytes[..limit] {
            let tok = u32::from(b);
            hasher.push_token(tok);
            let _ = tx.send(TokenEvent::Token(tok));
        }
        let digest = hasher.digest();
        let finish_reason = if limit < bytes.len() {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        let _ = tx.send(TokenEvent::Done {
            finish_reason,
            token_sha: digest.hex12(),
            token_sha256: digest.hex64(),
            completion_tokens: limit,
            cached_tokens: 0,
        });
        Ok(InferenceStream::from_channel(rx, cancel_flag))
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
        let _ = tx.send(Err(BackendError::internal("unused")));
        rx
    }
}

struct LiveServer {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

async fn boot_router(router: axum::Router) -> LiveServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    LiveServer {
        addr,
        shutdown: Some(tx),
    }
}

async fn boot_scripted(
    output_text: &str,
    tok_cfg: TokenizerConfig,
    think_tags: Option<ThinkTags>,
) -> LiveServer {
    let mut cfg = ServerConfig::new(
        "127.0.0.1:0".into(),
        "parity-model".into(),
        test_sched_cfg(),
    );
    cfg.think_tags = think_tags;
    let state = AppState::new(
        cfg,
        Arc::new(ScriptedBackend::new(output_text)),
        Arc::new(ByteTokenizer),
        tok_cfg,
        Arc::new(MetricsRegistry::new()),
    );
    boot_router(build_router(state)).await
}

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, rest)) = s.split_once("\r\n") {
        let Ok(len) = usize::from_str_radix(len_hex.split(';').next().unwrap_or("").trim(), 16)
        else {
            break;
        };
        if len == 0 {
            break;
        }
        if rest.len() < len {
            out.push_str(rest);
            break;
        }
        out.push_str(&rest[..len]);
        s = rest[len..].strip_prefix("\r\n").unwrap_or(&rest[len..]);
    }
    out
}

async fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    payload: Option<String>,
) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let req = match payload {
            Some(body) => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = text.split_once("\r\n\r\n").expect("http split");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status");
        let decoded = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            decode_chunked(body)
        } else {
            body.to_string()
        };
        (status, decoded)
    })
    .await
    .expect("http task")
}

async fn post_json(addr: SocketAddr, path: &str, body: Value) -> (u16, String) {
    http_req(addr, "POST", path, Some(body.to_string())).await
}

fn j(raw: &str) -> Value {
    serde_json::from_str(raw).expect("valid json")
}

fn parse_sse(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data:").map(str::trim))
        .filter(|d| *d != "[DONE]")
        .map(j)
        .collect()
}

fn join_sse(chunks: &[Value], field: Option<&str>) -> String {
    chunks
        .iter()
        .filter_map(|c| match field {
            Some(f) => c["choices"][0]["delta"][f].as_str(),
            None => c["choices"][0]["text"].as_str(),
        })
        .collect()
}

async fn assert_400(addr: SocketAddr, path: &str, body: Value, param: &str, needle: &str) {
    let (st, raw) = post_json(addr, path, body).await;
    assert_eq!(st, 400, "param={param} body={raw}");
    let doc = j(&raw);
    assert_eq!(doc["error"]["param"], param, "body={raw}");
    let msg = doc["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
}

#[tokio::test]
async fn p0_1_chat_template_fails_closed_when_missing_or_broken_and_supports_custom_kwargs() {
    let hi = json!({"model": "parity-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4});
    let srv_missing = boot_scripted("ok", TokenizerConfig::without_template(), None).await;
    assert_400(
        srv_missing.addr,
        "/v1/chat/completions",
        hi.clone(),
        "chat_template",
        "chat_template",
    )
    .await;
    let (st_tok, raw_tok) = post_json(
        srv_missing.addr,
        "/tokenize",
        json!({"messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(st_tok, 400, "body={raw_tok}");

    let broken =
        TokenizerConfig::from_json_str(r#"{"chat_template": "{% if unclosed %}"}"#).unwrap();
    let srv_broken = boot_scripted("ok", broken, None).await;
    assert_400(
        srv_broken.addr,
        "/v1/chat/completions",
        hi,
        "chat_template",
        "chat_template",
    )
    .await;

    let custom = TokenizerConfig::from_json_str(
        r#"{"chat_template": "{% if custom_tag %}[{{ custom_tag }}]{% endif %}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"}"#,
    )
    .unwrap();
    let srv_custom = boot_scripted("pong", custom, None).await;
    let (st_t, raw_t) = post_json(
        srv_custom.addr,
        "/tokenize",
        json!({"messages": [{"role": "user", "content": "ping"}], "chat_template_kwargs": {"custom_tag": "FAST"}}),
    )
    .await;
    assert_eq!(st_t, 200, "body={raw_t}");
    assert_eq!(j(&raw_t)["count"], "[FAST]user:ping".len());
}

#[tokio::test]
async fn p0_3_rejects_multimodal_parts_and_unsupported_params_with_400() {
    let srv = boot_scripted("ok", TokenizerConfig::mock_default(), None).await;
    for part_type in ["image_url", "input_audio", "video_url"] {
        let req = json!({"model": "parity-model", "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": part_type, "data": "s"}]}], "max_tokens": 8});
        assert_400(srv.addr, "/v1/chat/completions", req, "messages", part_type).await;
    }

    let bad_chat: [(&str, Value); 10] = [
        ("top_k", json!(-1)),
        ("repetition_penalty", json!(1.15)),
        ("logit_bias", json!({"1": 2.0})),
        ("response_format", json!({"type": "json_object"})),
        (
            "response_format",
            json!({"type": "json_schema", "json_schema": {"name": "s"}}),
        ),
        (
            "tool_choice",
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ),
        ("tool_choice", json!("required")),
        ("parallel_tool_calls", json!(false)),
        ("stop", json!("")),
        ("stop", json!(["a", "b", "c", "d", "e"])),
    ];
    for (field, val) in bad_chat {
        let mut body = json!({"model": "parity-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8});
        body.as_object_mut().unwrap().insert(field.into(), val);
        assert_400(srv.addr, "/v1/chat/completions", body, field, field).await;
    }

    let (st_ok, raw_ok) = post_json(
        srv.addr,
        "/v1/chat/completions",
        json!({"model": "parity-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "top_k": 40, "response_format": {"type": "text"}, "parallel_tool_calls": true}),
    )
    .await;
    assert_eq!(st_ok, 200, "body={raw_ok}");

    for (field, val) in [
        ("top_k", json!(-5)),
        ("repetition_penalty", json!(1.2)),
        ("logit_bias", json!({"2": -1.0})),
        ("stop", json!(["1", "2", "3", "4", "5"])),
    ] {
        let mut body = json!({"model": "parity-model", "prompt": "hi", "max_tokens": 8});
        body.as_object_mut().unwrap().insert(field.into(), val);
        assert_400(srv.addr, "/v1/completions", body, field, field).await;
    }
}

#[tokio::test]
async fn p0_3_stop_strings_match_identically_in_json_and_sse_for_completions_and_chat() {
    let srv = boot_scripted(
        "alpha beta\ngamma STOP delta END tail",
        TokenizerConfig::mock_default(),
        None,
    )
    .await;

    for stream in [false, true] {
        let (st, raw) = post_json(
            srv.addr,
            "/v1/completions",
            json!({"model": "parity-model", "prompt": "go", "max_tokens": 64, "stop": "\n", "stream": stream}),
        )
        .await;
        assert_eq!(st, 200, "stream={stream} body={raw}");
        if stream {
            let chunks = parse_sse(&raw);
            assert_eq!(join_sse(&chunks, None), "alpha beta");
            assert_eq!(
                chunks.last().unwrap()["choices"][0]["finish_reason"],
                "stop"
            );
        } else {
            let doc = j(&raw);
            assert_eq!(doc["choices"][0]["text"], "alpha beta");
            assert_eq!(doc["choices"][0]["finish_reason"], "stop");
        }

        let (st_ch, raw_ch) = post_json(
            srv.addr,
            "/v1/chat/completions",
            json!({"model": "parity-model", "messages": [{"role": "user", "content": "go"}], "max_tokens": 64, "stop": ["END", "STOP"], "stream": stream}),
        )
        .await;
        assert_eq!(st_ch, 200, "stream={stream} body={raw_ch}");
        if stream {
            let chunks = parse_sse(&raw_ch);
            assert_eq!(join_sse(&chunks, Some("content")), "alpha beta\ngamma ");
            assert_eq!(
                chunks.last().unwrap()["choices"][0]["finish_reason"],
                "stop"
            );
        } else {
            let doc = j(&raw_ch);
            assert_eq!(
                doc["choices"][0]["message"]["content"],
                "alpha beta\ngamma "
            );
            assert_eq!(doc["choices"][0]["finish_reason"], "stop");
        }
    }
}

#[tokio::test]
async fn p0_3_scheduler_stop_sequence_does_not_increment_client_disconnections() {
    let sched_cfg = test_sched_cfg();
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let mut engine_cfg = EngineConfig::from_scheduler(sched_cfg);
    engine_cfg.spec_mode = SpecMode::Off;
    engine_cfg.enable_speculation = false;
    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 1024,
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
        .expect("start backend"),
    );
    let tok: Arc<dyn Tokenizer> = Arc::new(rk_tokenizer::MockTokenizer);
    let srv = boot_router(build_router(AppState::new(
        ServerConfig::new("127.0.0.1:0".into(), "mock".into(), sched_cfg),
        backend,
        tok,
        TokenizerConfig::mock_default(),
        metrics,
    )))
    .await;

    let (st0, raw0) = post_json(
        srv.addr,
        "/v1/completions",
        json!({"model": "mock", "prompt": "hello", "max_tokens": 16, "temperature": 0.0}),
    )
    .await;
    assert_eq!(st0, 200, "body={raw0}");
    let full: Value = serde_json::from_str(&raw0).unwrap();
    let stop_tok = full["choices"][0]["text"]
        .as_str()
        .unwrap()
        .split_whitespace()
        .nth(2)
        .expect("word");

    for stream in [false, true] {
        let (st, raw) = post_json(
            srv.addr,
            "/v1/completions",
            json!({"model": "mock", "prompt": "hello", "max_tokens": 16, "temperature": 0.0, "stop": stop_tok, "stream": stream}),
        )
        .await;
        assert_eq!(st, 200, "stream={stream} body={raw}");
        if stream {
            let chunks = parse_sse(&raw);
            assert!(!join_sse(&chunks, None).contains(stop_tok));
            assert_eq!(
                chunks.last().unwrap()["choices"][0]["finish_reason"],
                "stop"
            );
        } else {
            let doc = j(&raw);
            assert!(
                !doc["choices"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains(stop_tok)
            );
            assert_eq!(doc["choices"][0]["finish_reason"], "stop");
        }
    }

    let (st_m, metrics_body) = http_req(srv.addr, "GET", "/metrics", None).await;
    assert_eq!(st_m, 200);
    assert!(
        metrics_body.contains("rk:client_disconnections_total 0"),
        "stop sequence must not count as disconnect:\n{metrics_body}"
    );
}

#[tokio::test]
async fn p0_4_and_p0_5_no_tool_stripping_opt_in_think_tags_and_subframe_wire_field() {
    let exact_text = "Hermes format example:\n<tool_call>{\"name\":\"x\"}</tool_call>\nand XML: <function=foo> done. Mistral uses [TOOL_CALLS] [{}]";
    let srv = boot_scripted(exact_text, TokenizerConfig::mock_default(), None).await;

    for stream in [false, true] {
        let (st, raw) = post_json(
            srv.addr,
            "/v1/chat/completions",
            json!({"model": "parity-model", "messages": [{"role": "user", "content": "explain"}], "max_tokens": 256, "stream": stream}),
        )
        .await;
        assert_eq!(st, 200, "stream={stream} body={raw}");
        if stream {
            let chunks = parse_sse(&raw);
            assert_eq!(join_sse(&chunks, Some("content")), exact_text);
            assert!(chunks.last().unwrap()["subframe"]["token_sha256"].is_string());
            assert!(chunks.last().unwrap().get("recipe_kit").is_none());
        } else {
            let doc = j(&raw);
            assert_eq!(doc["choices"][0]["message"]["content"], exact_text);
            assert!(doc["choices"][0]["message"].get("tool_calls").is_none());
            assert!(doc["subframe"]["token_sha"].is_string());
            assert!(doc["subframe"]["token_sha256"].is_string());
            assert!(doc.get("recipe_kit").is_none());
        }
    }

    let think_text = "<think>chain of thought</think>final answer";
    let srv_def = boot_scripted(think_text, TokenizerConfig::mock_default(), None).await;
    let (st_d, raw_d) = post_json(
        srv_def.addr,
        "/v1/chat/completions",
        json!({"model": "parity-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128}),
    )
    .await;
    assert_eq!(st_d, 200);
    let doc_d = j(&raw_d);
    assert_eq!(doc_d["choices"][0]["message"]["content"], think_text);
    assert!(
        doc_d["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );

    let srv_opt = boot_scripted(
        think_text,
        TokenizerConfig::mock_default(),
        Some(ThinkTags::angle_think()),
    )
    .await;
    for stream in [false, true] {
        let (st, raw) = post_json(
            srv_opt.addr,
            "/v1/chat/completions",
            json!({"model": "parity-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128, "stream": stream}),
        )
        .await;
        assert_eq!(st, 200);
        if stream {
            let chunks = parse_sse(&raw);
            assert_eq!(
                join_sse(&chunks, Some("reasoning_content")),
                "chain of thought"
            );
            assert_eq!(join_sse(&chunks, Some("content")), "final answer");
        } else {
            let doc = j(&raw);
            assert_eq!(
                doc["choices"][0]["message"]["reasoning_content"],
                "chain of thought"
            );
            assert_eq!(doc["choices"][0]["message"]["content"], "final answer");
        }
    }
}
