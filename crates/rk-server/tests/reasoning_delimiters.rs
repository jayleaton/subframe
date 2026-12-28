//! Integration tests for configurable reasoning channel delimiters (SSE streaming +
//! non-streaming JSON, split chunks, comma/whitespace delimiters, prompt-opened reasoning)
//! and HTTP-level ingress-preparing burst guard hygiene.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreMetadata, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, FinishReason, SchedulerConfig};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    SchedulerBackend, ServerConfig, TeacherForceRequest, TeacherForceResponse, TokenEvent,
    build_router,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHasher};
use rk_tokenizer::{ByteTokenizer, MockTokenizer, ThinkTags, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

struct ChunkedEmitBackend {
    meta: Arc<CoreMetadata>,
    chunks: Vec<Vec<u32>>,
}

impl ChunkedEmitBackend {
    fn new(chunks: Vec<Vec<u32>>) -> Self {
        let lib = rk_mock_core::load_static().expect("load mock core");
        let core = CoreHandle::create(
            lib,
            &CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 4096,
                ..Default::default()
            },
        )
        .expect("create mock core");
        let meta = Arc::new(core.snapshot_metadata().expect("metadata"));
        Self { meta, chunks }
    }
}

impl InferenceBackend for ChunkedEmitBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn submit(&self, _req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let chunks = self.chunks.clone();
        tokio::spawn(async move {
            let mut hasher = TokenHasher::new();
            let mut total = 0usize;
            for chunk in chunks {
                if cancel_bg.load(Ordering::Acquire) {
                    break;
                }
                for id in chunk {
                    hasher.push_token(id);
                    total += 1;
                    let _ = tx.send(TokenEvent::Token(id));
                }
                tokio::task::yield_now().await;
            }
            let d = hasher.digest();
            let _ = tx.send(TokenEvent::Done {
                finish_reason: FinishReason::Stop,
                token_sha: d.hex12(),
                token_sha256: d.hex64(),
                completion_tokens: total,
                cached_tokens: 0,
            });
        });
        Ok(InferenceStream::from_channel(rx, cancel))
    }

    fn teacher_force(
        &self,
        _: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::not_implemented("mock")));
        rx
    }

    fn reload(
        &self,
        _: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::not_implemented("mock")));
        rx
    }
}

fn http_post_json(addr: SocketAddr, path: &str, body: &Value) -> (u16, String) {
    let payload = serde_json::to_string(body).expect("serialize");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let mut stream = StdTcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    stream.write_all(req.as_bytes()).expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    let (head, body_str) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let decoded_body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body_str)
    } else {
        body_str.to_string()
    };
    (status, decoded_body)
}

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_line, rest)) = s.split_once("\r\n") {
        let len_hex = len_line.split(';').next().unwrap_or("").trim();
        let Ok(len) = usize::from_str_radix(len_hex, 16) else {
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

fn collect_sse_reasoning_and_content(sse_body: &str) -> (String, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("valid SSE json");
        let delta = &chunk["choices"][0]["delta"];
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            content.push_str(c);
        }
    }
    (reasoning, content)
}

fn test_kv_budget() -> KvBudget {
    KvBudget {
        device_bytes: 16 << 20,
        host_ram_bytes: 0,
        nvme_bytes: 0,
    }
}

async fn spawn_chat_server(
    chunks: Vec<Vec<u32>>,
    tags: ThinkTags,
    chat_template: Option<String>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let backend = Arc::new(ChunkedEmitBackend::new(chunks));
    let mut server_cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "mock-chat".to_string(),
        SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 4096,
            kv_budget: test_kv_budget(),
        },
    );
    server_cfg.think_tags = Some(tags);
    let mut tok_cfg = TokenizerConfig::default();
    tok_cfg.chat_template = chat_template;
    let state = AppState::new(
        server_cfg,
        backend,
        Arc::new(ByteTokenizer),
        tok_cfg,
        Arc::new(MetricsRegistry::new()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    (addr, handle)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn custom_channel_reasoning_delimiters_split_sse_and_json_cleanly() {
    let tok = ByteTokenizer;
    // Arbitrary multi-char channel delimiters containing whitespace, commas, and markers.
    let open = "<|channel|>thought,v1\n";
    let close = "<|end|> ";
    let chunks: Vec<Vec<u32>> = [
        "<|chan",
        "nel|>thought,",
        "v1\nstep ",
        "1; step 2",
        "<|en",
        "d|> final ",
        "answer.",
    ]
    .iter()
    .map(|piece| tok.encode(piece))
    .collect();

    let (addr, server_handle) = spawn_chat_server(
        chunks,
        ThinkTags::new(open, close),
        Some(
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ".into(),
        ),
    )
    .await;

    // 1. Streaming SSE must populate `delta.reasoning_content` and `delta.content` cleanly.
    let (status_sse, sse_body) = tokio::task::spawn_blocking(move || {
        http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "mock-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "stream": true
            }),
        )
    })
    .await
    .expect("sse task");
    assert_eq!(status_sse, 200, "sse body: {sse_body}");
    let (sse_reasoning, sse_content) = collect_sse_reasoning_and_content(&sse_body);
    assert_eq!(sse_reasoning, "step 1; step 2");
    assert_eq!(sse_content, "final answer.");
    assert!(!sse_content.contains("<|channel|>"));
    assert!(!sse_content.contains("<|end|>"));

    // 2. Non-streaming JSON must populate `message.reasoning_content` and `message.content`.
    let (status_json, json_body) = tokio::task::spawn_blocking(move || {
        http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "mock-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "stream": false
            }),
        )
    })
    .await
    .expect("json task");
    assert_eq!(status_json, 200, "json body: {json_body}");
    let doc: Value = serde_json::from_str(&json_body).expect("parse json");
    assert_eq!(
        doc["choices"][0]["message"]["reasoning_content"].as_str(),
        Some("step 1; step 2")
    );
    assert_eq!(
        doc["choices"][0]["message"]["content"].as_str(),
        Some("final answer.")
    );

    server_handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_opened_custom_reasoning_delimiters_split_sse_and_json() {
    let tok = ByteTokenizer;
    let open = "<|channel|>analysis\n";
    let close = "<|end|>\n";
    // Model starts directly inside reasoning because the chat template emitted `open` at the tail.
    let chunks: Vec<Vec<u32>> = ["derive ", "result", "<|en", "d|>\n42 is ", "the answer."]
        .iter()
        .map(|piece| tok.encode(piece))
        .collect();

    let template = format!(
        "{{% for m in messages %}}{{{{ m.role }}}}: {{{{ m.content }}}}\n{{% endfor %}}assistant: {open}"
    );
    let (addr, server_handle) =
        spawn_chat_server(chunks, ThinkTags::new(open, close), Some(template)).await;

    let (status_sse, sse_body) = tokio::task::spawn_blocking(move || {
        http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "mock-chat",
                "messages": [{"role": "user", "content": "solve"}],
                "max_tokens": 64,
                "stream": true
            }),
        )
    })
    .await
    .expect("sse task");
    assert_eq!(status_sse, 200, "sse body: {sse_body}");
    let (sse_reasoning, sse_content) = collect_sse_reasoning_and_content(&sse_body);
    assert_eq!(sse_reasoning, "derive result");
    assert_eq!(sse_content, "42 is the answer.");

    let (status_json, json_body) = tokio::task::spawn_blocking(move || {
        http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "mock-chat",
                "messages": [{"role": "user", "content": "solve"}],
                "max_tokens": 64,
                "stream": false
            }),
        )
    })
    .await
    .expect("json task");
    assert_eq!(status_json, 200, "json body: {json_body}");
    let doc: Value = serde_json::from_str(&json_body).expect("parse json");
    assert_eq!(
        doc["choices"][0]["message"]["reasoning_content"].as_str(),
        Some("derive result")
    );
    assert_eq!(
        doc["choices"][0]["message"]["content"].as_str(),
        Some("42 is the answer.")
    );

    server_handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn http_ingress_preparing_guard_cleans_up_on_burst_and_error_paths() {
    let lib = rk_mock_core::load_static().expect("load mock core");
    let metrics = Arc::new(MetricsRegistry::new());
    let mut engine_cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 8,
        max_context_tokens: 4096,
        kv_budget: test_kv_budget(),
    });
    engine_cfg.burst_coalesce_window = Duration::from_millis(4);
    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig {
                max_batch_slots: 8,
                max_seq_len: 4096,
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
    let model_name = backend.metadata().model_id().to_string();
    let server_cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        model_name.clone(),
        SchedulerConfig {
            max_batch_size: 8,
            max_context_tokens: 4096,
            kv_budget: test_kv_budget(),
        },
    );
    let state = AppState::new(
        server_cfg,
        backend,
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        Arc::clone(&metrics),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // Fire 4 concurrent valid requests + 1 invalid request (early 400 error path).
    let mut tasks = Vec::new();
    for i in 0..4 {
        let model = model_name.clone();
        tasks.push(tokio::task::spawn_blocking(move || {
            http_post_json(
                addr,
                "/v1/completions",
                &json!({
                    "model": model,
                    "prompt": format!("burst request number {i}"),
                    "max_tokens": 4,
                    "temperature": 0.7,
                    "seed": 100 + i
                }),
            )
        }));
    }
    let bad_task = tokio::task::spawn_blocking(move || {
        http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": model_name,
                "messages": [],
                "max_tokens": 4
            }),
        )
    });

    for t in tasks {
        let (status, body) = t.await.expect("join burst req");
        assert_eq!(status, 200, "body: {body}");
    }
    let (bad_status, _) = bad_task.await.expect("join bad req");
    assert_eq!(bad_status, 400);

    // After all valid and error requests finish, ingress_preparing must return to 0.
    assert_eq!(metrics.load.ingress_preparing(), 0);
    server_handle.abort();
}
