//! End-to-end HTTP tests proving custom `OutputCodec` and `PromptFormatter` ports work across
//! `/v1/models`, `/tokenize`, and `/v1/chat/completions` (both `stream: false` and `stream: true`).

use rk_abi::{CoreMetadata, SfDeviceCaps, SfIsaCaps, SfModelDesc};
use rk_kv::KvBudget;
use rk_scheduler::{FinishReason, SchedulerConfig};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, OutputCodec,
    OutputCodecStream, OutputParseConfig, OutputStreamDelta, ReloadRequest, ServerConfig,
    TeacherForceRequest, TeacherForceResponse, TokenEvent, ToolCallFunction, ToolCallOutput, serve,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHasher};
use rk_tokenizer::{
    ByteTokenizer, ChatFormatOptions, ChatMessage, PromptFormatter, ThinkTags, Tokenizer,
    TokenizerConfig, TokenizerError,
};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

struct ScriptedBackend {
    meta: Arc<CoreMetadata>,
    scripted_output: String,
    seen_prompts: Mutex<Vec<Vec<u32>>>,
}

impl InferenceBackend for ScriptedBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        self.seen_prompts
            .lock()
            .unwrap()
            .push(req.prompt_tokens.clone());
        let (tx, rx) = mpsc::unbounded_channel();
        let tokens = ByteTokenizer.encode(&self.scripted_output);
        tokio::spawn(async move {
            let mut hasher = TokenHasher::new();
            for &id in &tokens {
                hasher.push_token(id);
                let _ = tx.send(TokenEvent::Token(id));
            }
            let digest = hasher.digest();
            let _ = tx.send(TokenEvent::Done {
                finish_reason: FinishReason::Stop,
                token_sha: digest.hex12(),
                token_sha256: digest.hex64(),
                completion_tokens: tokens.len(),
                cached_tokens: 0,
            });
        });
        Ok(InferenceStream::from_channel(
            rx,
            Arc::new(AtomicBool::new(false)),
        ))
    }

    fn teacher_force(
        &self,
        _req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::not_implemented("test stub")));
        rx
    }

    fn reload(
        &self,
        _req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::not_implemented("test stub")));
        rx
    }
}

/// Non-Jinja custom prompt formatter verifying both `/tokenize` and `/v1/chat/completions`.
struct CustomProtocolFormatter;

impl PromptFormatter for CustomProtocolFormatter {
    fn format_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatFormatOptions,
        _config: &TokenizerConfig,
    ) -> Result<String, TokenizerError> {
        let mut out = String::from("PROTO:v1|");
        for m in messages {
            out.push_str(&format!("{}={};", m.role, m.content));
        }
        if options.tools.as_ref().is_some_and(|t| !t.is_empty()) {
            out.push_str("TOOLS=on;");
        }
        if options.add_generation_prompt {
            out.push_str("GEN>");
        }
        Ok(out)
    }
}

/// Custom output codec parsing `[[REASON]]...[[/REASON]]` and `[[CALL:name:json]]`.
struct CustomWireCodec;

struct CustomWireStream {
    allow_tools: bool,
    buf: String,
    in_reason: bool,
    next_idx: usize,
    emitted_tool: bool,
}

impl CustomWireStream {
    fn drain(&mut self, is_final: bool) -> OutputStreamDelta {
        let mut out = OutputStreamDelta::default();
        loop {
            if self.in_reason {
                if let Some(end) = self.buf.find("[[/REASON]]") {
                    out.reasoning.push_str(&self.buf[..end]);
                    self.buf.drain(..end + "[[/REASON]]".len());
                    self.in_reason = false;
                    continue;
                }
                if is_final {
                    out.reasoning.push_str(&self.buf);
                    self.buf.clear();
                }
                break;
            }
            if let Some(pos) = self.buf.find("[[REASON]]") {
                out.content.push_str(&self.buf[..pos]);
                self.buf.drain(..pos + "[[REASON]]".len());
                self.in_reason = true;
                continue;
            }
            if self.allow_tools
                && let Some(pos) = self.buf.find("[[CALL:")
            {
                if let Some(rel_end) = self.buf[pos + 7..].find("]]") {
                    out.content.push_str(&self.buf[..pos]);
                    let spec = self.buf[pos + 7..pos + 7 + rel_end].to_string();
                    self.buf.drain(..pos + 7 + rel_end + 2);
                    if let Some((name, args)) = spec.split_once(':') {
                        let idx = self.next_idx;
                        self.next_idx += 1;
                        self.emitted_tool = true;
                        out.tool_calls.push((
                            idx,
                            ToolCallOutput {
                                id: format!("wire_call_{idx}"),
                                kind: "function".to_string(),
                                function: ToolCallFunction {
                                    name: name.to_string(),
                                    arguments: args.to_string(),
                                },
                            },
                        ));
                    }
                    continue;
                }
                if is_final {
                    out.content.push_str(&self.buf);
                    self.buf.clear();
                }
                break;
            }
            if is_final {
                out.content.push_str(&self.buf);
                self.buf.clear();
            } else if let Some(hold_pos) = self.buf.rfind('[') {
                if hold_pos > 0 {
                    out.content.push_str(&self.buf[..hold_pos]);
                    self.buf.drain(..hold_pos);
                }
            } else {
                out.content.push_str(&self.buf);
                self.buf.clear();
            }
            break;
        }
        out
    }
}

impl OutputCodecStream for CustomWireStream {
    fn push(&mut self, piece: &str) -> OutputStreamDelta {
        self.buf.push_str(piece);
        self.drain(false)
    }

    fn finish(&mut self) -> OutputStreamDelta {
        self.drain(true)
    }

    fn has_tool_calls(&self) -> bool {
        self.emitted_tool
    }
}

impl OutputCodec for CustomWireCodec {
    fn supports_thinking(&self, _think_tags: Option<&ThinkTags>) -> bool {
        true
    }

    fn new_stream(&self, cfg: &OutputParseConfig<'_>) -> Box<dyn OutputCodecStream> {
        Box::new(CustomWireStream {
            allow_tools: cfg.allow_tools,
            buf: String::new(),
            in_reason: false,
            next_idx: 0,
            emitted_tool: false,
        })
    }
}

async fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    let payload = body.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).expect("connect");
        let req = match payload {
            Some(ref p) => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{p}",
                p.len()
            ),
            None => format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
        };
        s.write_all(req.as_bytes()).expect("write");
        let mut raw = String::new();
        s.read_to_string(&mut raw).expect("read");
        let (head, body_part) = raw.split_once("\r\n\r\n").expect("http framing");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status");
        let body = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            let mut rest = body_part;
            let mut out = String::new();
            while let Some((hex, tail)) = rest.split_once("\r\n") {
                let len = usize::from_str_radix(hex.trim(), 16).unwrap_or(0);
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
        (status, body)
    })
    .await
    .expect("http task")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn custom_prompt_formatter_and_output_codec_work_for_buffered_and_streaming_chat() {
    let model = SfModelDesc {
        max_seq_len: 2048,
        ..Default::default()
    };
    let backend = Arc::new(ScriptedBackend {
        meta: Arc::new(CoreMetadata {
            isa: SfIsaCaps::default(),
            device: SfDeviceCaps::default(),
            model,
            capabilities_json: "{}".to_string(),
            features: Default::default(),
        }),
        scripted_output:
            "[[REASON]]checking forecast[[/REASON]]Done [[CALL:get_weather:{\"city\":\"oslo\"}]]"
                .to_string(),
        seen_prompts: Mutex::new(Vec::new()),
    });

    let cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "codec-test-model".to_string(),
        SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 2048,
            kv_budget: KvBudget {
                device_bytes: 1 << 20,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        },
    );
    let state = AppState::new(
        cfg,
        Arc::clone(&backend) as Arc<dyn InferenceBackend>,
        Arc::new(ByteTokenizer),
        TokenizerConfig::without_template(),
        Arc::new(MetricsRegistry::new()),
    )
    .with_prompt_formatter(Arc::new(CustomProtocolFormatter))
    .with_output_codec(Arc::new(CustomWireCodec));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        serve(listener, state, async move {
            let _ = rx.await;
        })
        .await
    });

    // 1. `/v1/models` reflects custom OutputCodec::supports_thinking().
    let (status, models_body) = http_req(addr, "GET", "/v1/models", None).await;
    assert_eq!(status, 200);
    let models_doc: Value = serde_json::from_str(&models_body).expect("models json");
    assert_eq!(
        models_doc["data"][0]["capabilities"]["thinking_switch"],
        true
    );

    // 2. `/tokenize` routes through CustomProtocolFormatter (without needing a Jinja template!).
    let tok_req = json!({
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (status, tok_body) = http_req(addr, "POST", "/tokenize", Some(&tok_req)).await;
    assert_eq!(status, 200, "unexpected tokenize body: {tok_body}");
    let tok_doc: Value = serde_json::from_str(&tok_body).expect("tok json");
    let expected_tok = ByteTokenizer.encode("PROTO:v1|user=hi;GEN>");
    assert_eq!(tok_doc["tokens"], json!(expected_tok));

    // 3. Buffered chat (`stream: false`) uses CustomProtocolFormatter + CustomWireCodec.
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }]);
    let chat_req = json!({
        "model": "codec-test-model",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": tools,
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, chat_body) = http_req(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
    assert_eq!(status, 200, "unexpected chat body: {chat_body}");
    let chat_doc: Value = serde_json::from_str(&chat_body).expect("chat json");
    assert_eq!(
        chat_doc["choices"][0]["message"]["reasoning_content"],
        "checking forecast"
    );
    assert_eq!(chat_doc["choices"][0]["message"]["content"], "Done");
    assert_eq!(
        chat_doc["choices"][0]["message"]["tool_calls"][0]["id"],
        "wire_call_0"
    );
    assert_eq!(
        chat_doc["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(chat_doc["choices"][0]["finish_reason"], "tool_calls");

    // Verify backend received exact prompt rendered by CustomProtocolFormatter.
    {
        let seen = backend.seen_prompts.lock().unwrap();
        assert_eq!(
            ByteTokenizer.decode(&seen[0]),
            "PROTO:v1|user=weather?;TOOLS=on;GEN>"
        );
    }

    // 4. Streaming chat (`stream: true`) uses CustomWireCodec incrementally across SSE chunks.
    let sse_req = json!({
        "model": "codec-test-model",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": tools,
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (status, sse_body) = http_req(addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(status, 200, "unexpected sse body: {sse_body}");

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_names = Vec::new();
    let mut final_finish = None;
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk: Value = serde_json::from_str(data).expect("sse chunk json");
        let choice = &chunk["choices"][0];
        if let Some(r) = choice["delta"]["reasoning_content"].as_str() {
            reasoning.push_str(r);
        }
        if let Some(c) = choice["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
            for tc in arr {
                if let Some(name) = tc["function"]["name"].as_str() {
                    tool_names.push(name.to_string());
                }
            }
        }
        if let Some(fr) = choice["finish_reason"].as_str() {
            final_finish = Some(fr.to_string());
        }
    }
    assert_eq!(reasoning, "checking forecast");
    assert_eq!(content.trim(), "Done");
    assert_eq!(tool_names, vec!["get_weather"]);
    assert_eq!(final_finish.as_deref(), Some("tool_calls"));

    let _ = tx.send(());
    srv.await.expect("join").expect("serve exit");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_output_codec_strips_user_channel_headers_with_and_without_tools() {
    let model = SfModelDesc {
        max_seq_len: 2048,
        ..Default::default()
    };
    let backend = Arc::new(ScriptedBackend {
        meta: Arc::new(CoreMetadata {
            isa: SfIsaCaps::default(),
            device: SfDeviceCaps::default(),
            model,
            capabilities_json: "{}".to_string(),
            features: Default::default(),
        }),
        scripted_output: "<|start|>assistant to=user<|message|>NOT STATED<|eom|>".to_string(),
        seen_prompts: Mutex::new(Vec::new()),
    });

    let cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "channel-strip-model".to_string(),
        SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 2048,
            kv_budget: KvBudget {
                device_bytes: 1 << 20,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        },
    );
    let mut tok_cfg = TokenizerConfig::default();
    tok_cfg.chat_template = Some("{% for m in messages %}{{ m.content }}{% endfor %}".to_string());
    let state = AppState::new(
        cfg,
        Arc::clone(&backend) as Arc<dyn InferenceBackend>,
        Arc::new(ByteTokenizer),
        tok_cfg,
        Arc::new(MetricsRegistry::new()),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        serve(listener, state, async move {
            let _ = rx.await;
        })
        .await
    });

    for (with_tools, stream) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut req_val = json!({
            "model": "channel-strip-model",
            "messages": [{"role": "user", "content": "answer"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": stream
        });
        if with_tools {
            req_val["tools"] = json!([{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]);
        }
        let (status, body) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&req_val.to_string()),
        )
        .await;
        assert_eq!(status, 200, "unexpected body: {body}");
        if !stream {
            let doc: Value = serde_json::from_str(&body).expect("json");
            assert_eq!(
                doc["choices"][0]["message"]["content"], "NOT STATED",
                "with_tools={with_tools}"
            );
        } else {
            let mut content = String::new();
            for line in body.lines() {
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    break;
                }
                let chunk: Value = serde_json::from_str(data).expect("chunk");
                if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
                    content.push_str(c);
                }
            }
            assert_eq!(content, "NOT STATED", "sse with_tools={with_tools}");
        }
    }

    let _ = tx.send(());
    srv.await.expect("join").expect("serve exit");
}
