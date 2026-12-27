//! End-to-end HTTP/SSE regression tests for real open-weights serving hardening:
//! - Prompt-opened `<think>` reasoning separation (JSON + SSE) & `/v1/models` `thinking_applicable`.
//! - `add_bos_token: true` prepending BOS on raw `/v1/completions` without double-BOS.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata};
use rk_kv::KvBudget;
use rk_scheduler::{FinishReason, SchedulerConfig};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    ServerConfig, TeacherForceRequest, TeacherForceResponse, TokenEvent, build_router,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHasher};
use rk_tokenizer::{HfTokenizer, ThinkTags, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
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
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("mock lib");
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

struct RecordingBackend {
    output_tokens: Vec<u32>,
    seen_prompts: Arc<Mutex<Vec<Vec<u32>>>>,
    meta: Arc<CoreMetadata>,
}

impl RecordingBackend {
    fn new(output_tokens: Vec<u32>, seen_prompts: Arc<Mutex<Vec<Vec<u32>>>>) -> Self {
        Self {
            output_tokens,
            seen_prompts,
            meta: mock_metadata(),
        }
    }
}

impl InferenceBackend for RecordingBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        self.seen_prompts.lock().unwrap().push(req.prompt_tokens);
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let limit = self.output_tokens.len().min(req.max_tokens as usize);
        let mut hasher = TokenHasher::new();
        for &tok in &self.output_tokens[..limit] {
            hasher.push_token(tok);
            let _ = tx.send(TokenEvent::Token(tok));
        }
        let digest = hasher.digest();
        let _ = tx.send(TokenEvent::Done {
            finish_reason: FinishReason::Stop,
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

async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    let payload = body.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let req = match payload {
            Some(ref p) => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{p}",
                p.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read");
        let text = String::from_utf8(raw).expect("utf8");
        let (head, body_part) = text.split_once("\r\n\r\n").expect("http framing");
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .expect("status code");
        let decoded = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            let mut out = String::new();
            let mut rest = body_part;
            while let Some((len_hex, tail)) = rest.split_once("\r\n") {
                let len = usize::from_str_radix(len_hex.trim(), 16).unwrap_or(0);
                if len == 0 {
                    break;
                }
                out.push_str(&tail[..len]);
                rest = tail[len..].strip_prefix("\r\n").unwrap_or(&tail[len..]);
            }
            out
        } else {
            body_part.to_string()
        };
        (status, decoded)
    })
    .await
    .expect("http task")
}

fn build_ascii_hf_tokenizer(cfg: &TokenizerConfig) -> HfTokenizer {
    let mut vocab = serde_json::Map::new();
    // Map printable ASCII + newline directly with Metaspace/no-op WordLevel/BPE? Use ByteLevel alphabet.
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0u16..256 {
        let ch = if is_direct[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(256 + extra).expect("valid scalar");
            extra += 1;
            c
        };
        vocab.insert(ch.to_string(), json!(b));
    }
    let doc = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 256, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 257, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 258, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 259, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    HfTokenizer::from_json_str(&doc.to_string(), cfg).expect("build ascii hf tokenizer")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_opened_think_and_completions_add_bos_work_end_to_end() {
    let cfg = TokenizerConfig::from_json_str(
        &json!({
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "add_bos_token": true,
            "chat_template": "{{ bos_token }}{% for m in messages %}[{{ m.role }}]{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[assistant]<think>\n{% endif %}",
            "added_tokens_decoder": {
                "256": {"content": "<bos>", "special": true},
                "257": {"content": "<eos>", "special": true},
                "258": {"content": "<think>", "special": true},
                "259": {"content": "</think>", "special": true}
            }
        })
        .to_string(),
    )
    .expect("parse cfg");
    assert_eq!(cfg.think_tags, Some(ThinkTags::angle_think()));
    assert!(cfg.add_bos_token);

    let tok = Arc::new(build_ascii_hf_tokenizer(&cfg));
    assert_eq!(tok.bos_token_id(), Some(256));
    assert!(tok.add_bos_token());

    // Model outputs reasoning directly (since prompt opened <think>\n), then </think> + answer.
    let model_output_tokens = tok.encode("plan step 1</think>The answer is 42.");
    let seen_prompts = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(RecordingBackend::new(
        model_output_tokens,
        Arc::clone(&seen_prompts),
    ));

    let state = AppState::new(
        ServerConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            model_name: "demo-reasoning-model".to_string(),
            scheduler: test_sched_cfg(),
            topology: rk_abi::TopologyConfig::default(),
            allow_reload: false,
            think_tags: None,
        },
        backend,
        tok.clone(),
        cfg,
        Arc::new(MetricsRegistry::new()),
    );
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    let join = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
    });

    // 1. /v1/models reports capabilities.thinking_applicable: true
    let (status, models_body) = http_request(addr, "GET", "/v1/models", None).await;
    assert_eq!(status, 200);
    let models_doc: Value = serde_json::from_str(&models_body).expect("models json");
    assert_eq!(
        models_doc["data"][0]["capabilities"]["thinking_applicable"],
        json!(true)
    );
    assert_eq!(
        models_doc["data"][0]["capabilities"]["thinking_switch"],
        json!(true)
    );

    // 2. Non-streaming chat completion splits prompt-opened <think> cleanly without leaking </think>.
    let chat_req = json!({
        "model": "demo-reasoning-model",
        "messages": [{"role": "user", "content": "What is 6*7?"}],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, chat_body) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
    assert_eq!(status, 200, "chat body: {chat_body}");
    let chat_doc: Value = serde_json::from_str(&chat_body).expect("chat json");
    assert_eq!(
        chat_doc["choices"][0]["message"]["reasoning_content"],
        json!("plan step 1")
    );
    assert_eq!(
        chat_doc["choices"][0]["message"]["content"],
        json!("The answer is 42.")
    );

    // 3. Streaming SSE chat completion also splits prompt-opened <think> cleanly.
    let sse_req = json!({
        "model": "demo-reasoning-model",
        "messages": [{"role": "user", "content": "What is 6*7?"}],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (status, sse_body) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(status, 200, "sse body: {sse_body}");
    let mut sse_reasoning = String::new();
    let mut sse_content = String::new();
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk: Value = serde_json::from_str(data).expect("sse chunk json");
        if let Some(r) = chunk["choices"][0]["delta"]["reasoning_content"].as_str() {
            sse_reasoning.push_str(r);
        }
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
            sse_content.push_str(c);
        }
    }
    assert_eq!(sse_reasoning, "plan step 1");
    assert_eq!(sse_content, "The answer is 42.");
    assert!(!sse_content.contains("</think>"));

    // 4. Raw /v1/completions prepends BOS once when add_bos_token is true.
    seen_prompts.lock().unwrap().clear();
    let comp_req = json!({
        "model": "demo-reasoning-model",
        "prompt": "hello",
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, comp_body) = http_request(addr, "POST", "/v1/completions", Some(&comp_req)).await;
    assert_eq!(status, 200, "comp body: {comp_body}");

    // 5. Raw /v1/completions does NOT double-prepend BOS if prompt already starts with <bos>.
    let comp_bos_req = json!({
        "model": "demo-reasoning-model",
        "prompt": "<bos>hello",
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, comp_bos_body) =
        http_request(addr, "POST", "/v1/completions", Some(&comp_bos_req)).await;
    assert_eq!(status, 200, "comp bos body: {comp_bos_body}");

    {
        let prompts = seen_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        assert_eq!(prompts[0][0], 256, "BOS must be prepended when missing");
        assert_ne!(prompts[0][1], 256, "BOS must not be duplicated");
        assert_eq!(prompts[1][0], 256, "existing BOS preserved");
        assert_ne!(prompts[1][1], 256, "existing BOS must not be doubled");
        assert_eq!(prompts[0], prompts[1]);
    }

    let _ = tx.send(());
    join.await.expect("join").expect("serve clean exit");
}
