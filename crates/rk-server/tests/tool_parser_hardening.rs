//! Regression tests for P1-S6: strict buffered & streaming tool-call parser parity,
//! raw text preservation on malformed/unclosed blocks, string-aware tag scanning, and
//! rejection of missing or non-object arguments.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata};
use rk_kv::KvBudget;
use rk_scheduler::{FinishReason, SchedulerConfig};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    ServerConfig, StreamingToolParser, TeacherForceRequest, TeacherForceResponse, TokenEvent,
    build_router, extract_tool_calls,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHasher};
use rk_tokenizer::{ByteTokenizer, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

#[test]
fn p1_s6_tool_parser_buffered_and_streaming_parity() {
    let cases: Vec<(&str, usize, &str)> = vec![
        (
            r#"before <tool_call>{bad json</tool_call> after"#,
            0,
            r#"before <tool_call>{bad json</tool_call> after"#,
        ),
        (
            r#"prefix <tool_call>{"name":"f","arguments":{"a":1}"#,
            0,
            r#"prefix <tool_call>{"name":"f","arguments":{"a":1}"#,
        ),
        (
            r#"<tool_call>{"name":"no_args"}</tool_call>"#,
            0,
            r#"<tool_call>{"name":"no_args"}</tool_call>"#,
        ),
        (
            r#"<tool_call>{"name":"bad_args","arguments":"nope"}</tool_call>"#,
            0,
            r#"<tool_call>{"name":"bad_args","arguments":"nope"}</tool_call>"#,
        ),
        (
            r#"<tool_call>{"name":"echo","arguments":{"text":"a </tool_call> b"}}</tool_call>"#,
            1,
            "",
        ),
        (
            r#"[TOOL_CALLS][{"name":"ping","arguments":{"k":1}}] done!"#,
            1,
            "done!",
        ),
        (
            "Use [ARGS] and </function> literally in docs.",
            0,
            "Use [ARGS] and </function> literally in docs.",
        ),
        (
            "<function=run><parameter=cmd>ls",
            0,
            "<function=run><parameter=cmd>ls",
        ),
    ];

    for (input, expected_calls, expected_text) in cases {
        let (buf_text, buf_calls) = extract_tool_calls(input, true);
        assert_eq!(
            buf_calls.len(),
            expected_calls,
            "buffered calls for: {input}"
        );
        assert_eq!(buf_text.trim(), expected_text, "buffered text for: {input}");
        if input.contains("a </tool_call> b") {
            let parsed_args: Value =
                serde_json::from_str(&buf_calls[0].function.arguments).unwrap();
            assert_eq!(parsed_args["text"], "a </tool_call> b");
        }

        for chunk_sz in [1usize, 3, 7, input.len().max(1)] {
            let mut parser = StreamingToolParser::new(true);
            let mut streamed_text = String::new();
            let mut streamed_calls = Vec::new();
            let bytes = input.as_bytes();
            let mut pos = 0;
            while pos < bytes.len() {
                let end = (pos + chunk_sz).min(bytes.len());
                let d = parser.push(&input[pos..end]);
                streamed_text.push_str(&d.content);
                streamed_calls.extend(d.tool_calls.into_iter().map(|(_, c)| c));
                pos = end;
            }
            let d_fin = parser.finish();
            streamed_text.push_str(&d_fin.content);
            streamed_calls.extend(d_fin.tool_calls.into_iter().map(|(_, c)| c));

            assert_eq!(
                streamed_calls.len(),
                buf_calls.len(),
                "chunk={chunk_sz} input={input}"
            );
            for (sc, bc) in streamed_calls.iter().zip(buf_calls.iter()) {
                assert_eq!(sc.function.name, bc.function.name);
                assert_eq!(sc.function.arguments, bc.function.arguments);
            }
            assert_eq!(
                streamed_text.trim(),
                buf_text.trim(),
                "chunk={chunk_sz} input={input}"
            );
        }
    }
}

fn run_stream_chunks(
    input: &str,
    allow_tools: bool,
    chunk_sz: usize,
) -> (String, Vec<rk_server::tools::ToolCallOutput>, bool) {
    let mut parser = StreamingToolParser::new(allow_tools);
    let mut streamed_text = String::new();
    let mut streamed_calls = Vec::new();
    let bytes = input.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let end = (pos + chunk_sz).min(bytes.len());
        let d = parser.push(&input[pos..end]);
        streamed_text.push_str(&d.content);
        streamed_calls.extend(d.tool_calls.into_iter().map(|(_, c)| c));
        pos = end;
    }
    let d_fin = parser.finish();
    streamed_text.push_str(&d_fin.content);
    streamed_calls.extend(d_fin.tool_calls.into_iter().map(|(_, c)| c));
    (streamed_text, streamed_calls, parser.has_tool_calls())
}

#[test]
fn namespaced_xml_function_calls_buffered_and_streaming_parity() {
    // 1. Namespaced XML `<atem:function_calls>` with typed + string + multiline HTML params.
    let html_doc = "<!doctype html>\n<html><body><canvas></canvas><script>if (a < b && c > d) { const r = /\\d+\\n/; }</script></body></html>";
    let typed_block = format!(
        concat!(
            "<atem:function_calls>\n",
            "<atem:invoke name=\"configure_service\">\n",
            "<atem:parameter name=\"service\">worker-api</atem:parameter>\n",
            "<atem:parameter name=\"port\">8443</atem:parameter>\n",
            "<atem:parameter name=\"port_str\" string=\"true\">8443</atem:parameter>\n",
            "<atem:parameter name=\"dry_run\">true</atem:parameter>\n",
            "<atem:parameter name=\"tags\">[\"blue\", \"canary\"]</atem:parameter>\n",
            "<atem:parameter name=\"limits\">{{\"retries\": 3, \"mode\": \"strict\"}}</atem:parameter>\n",
            "<atem:parameter name=\"html\">\n{html}\n</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls>"
        ),
        html = html_doc
    );
    let (buf_text, buf_calls) = extract_tool_calls(&typed_block, true);
    assert!(buf_text.is_empty(), "got {buf_text:?}");
    assert_eq!(buf_calls.len(), 1);
    assert_eq!(buf_calls[0].function.name, "configure_service");
    let args: Value = serde_json::from_str(&buf_calls[0].function.arguments).unwrap();
    assert_eq!(args["service"], "worker-api");
    assert_eq!(args["port"], 8443);
    assert_eq!(args["port_str"], "8443");
    assert_eq!(args["dry_run"], true);
    assert_eq!(args["tags"], json!(["blue", "canary"]));
    assert_eq!(args["limits"], json!({"retries": 3, "mode": "strict"}));
    assert_eq!(args["html"], html_doc);

    for chunk_sz in [1usize, 2, 5, 13, typed_block.len()] {
        let (st_text, st_calls, has_calls) = run_stream_chunks(&typed_block, true, chunk_sz);
        assert!(has_calls);
        assert!(
            st_text.trim().is_empty(),
            "chunk={chunk_sz} text={st_text:?}"
        );
        assert_eq!(st_calls, buf_calls, "chunk={chunk_sz}");
    }

    // 2. Generic namespace `<ns:function_calls>`, unprefixed `<function_calls>`, self-closing invoke,
    //    parallel invokes, and multi-channel tool wrapper preambles.
    let cases: Vec<(&str, usize, &str)> = vec![
        (
            "<ns:function_calls><ns:invoke name=\"list_dir\"><ns:parameter name=\"path\">.</ns:parameter></ns:invoke><ns:invoke name=\"ping\" /></ns:function_calls>",
            2,
            "",
        ),
        (
            "<function_calls><invoke name=\"read_file\"><parameter name=\"path\">README.md</parameter></invoke></function_calls>",
            1,
            "",
        ),
        (
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">README.md</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            1,
            "",
        ),
        (
            " to=read_file<|message|><atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">README.md</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
            1,
            "",
        ),
        (
            "Reading README.md<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">README.md</atem:parameter></atem:invoke></atem:function_calls><|eom|><|start|>assistant to=list_dir<|message|><atem:function_calls><atem:invoke name=\"list_dir\"><atem:parameter name=\"path\">.</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
            2,
            "Reading README.md",
        ),
        // Malformed / unclosed / mismatched prefix / non-tool preamble preserve raw text verbatim.
        (
            "<atem:function_calls><atem:invoke name=\"x\">",
            0,
            "<atem:function_calls><atem:invoke name=\"x\">",
        ),
        (
            "<atem:function_calls><other:invoke name=\"x\"></other:invoke></atem:function_calls>",
            0,
            "<atem:function_calls><other:invoke name=\"x\"></other:invoke></atem:function_calls>",
        ),
        (
            "<atem:function_calls></atem:function_calls>",
            0,
            "<atem:function_calls></atem:function_calls>",
        ),
        (
            "<|start|>assistant to=read_file<|message|><atem:function_calls>bad</atem:function_calls>",
            0,
            "<|start|>assistant to=read_file<|message|><atem:function_calls>bad</atem:function_calls>",
        ),
        (
            "<|start|>assistant to=user<|message|>Hello world",
            0,
            "<|start|>assistant to=user<|message|>Hello world",
        ),
    ];

    for (input, expected_calls, expected_text) in cases {
        let (bt, bc) = extract_tool_calls(input, true);
        assert_eq!(bc.len(), expected_calls, "buffered calls for: {input}");
        assert_eq!(bt.trim(), expected_text, "buffered text for: {input}");
        for chunk_sz in [1usize, 3, 9, input.len().max(1)] {
            let (st, sc, _) = run_stream_chunks(input, true, chunk_sz);
            assert_eq!(sc, bc, "chunk={chunk_sz} input={input}");
            assert_eq!(st.trim(), bt.trim(), "chunk={chunk_sz} input={input}");
        }
    }

    // 3. When allow_tools=false, namespaced XML and channel preambles are preserved untouched.
    let wrapped = "<|start|>assistant to=read_file<|message|><atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">README.md</atem:parameter></atem:invoke></atem:function_calls>";
    let (raw_text, raw_calls) = extract_tool_calls(wrapped, false);
    assert!(raw_calls.is_empty());
    assert_eq!(raw_text, wrapped);
    let (raw_st, raw_sc, has_calls) = run_stream_chunks(wrapped, false, 4);
    assert!(!has_calls);
    assert!(raw_sc.is_empty());
    assert_eq!(raw_st, wrapped);
}

struct FixedTextBackend {
    meta: Arc<CoreMetadata>,
    tokens: Vec<u32>,
}

impl InferenceBackend for FixedTextBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let limit = self.tokens.len().min(req.max_tokens as usize);
        let mut hasher = TokenHasher::new();
        for &tok in &self.tokens[..limit] {
            hasher.push_token(tok);
            let _ = tx.send(TokenEvent::Token(tok));
        }
        let d = hasher.digest();
        let _ = tx.send(TokenEvent::Done {
            finish_reason: FinishReason::Stop,
            token_sha: d.hex12(),
            token_sha256: d.hex64(),
            completion_tokens: limit,
            cached_tokens: 0,
        });
        Ok(InferenceStream::from_channel(rx, cancel))
    }

    fn teacher_force(
        &self,
        _: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::internal("unused")));
        rx
    }

    fn reload(
        &self,
        _: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::internal("unused")));
        rx
    }
}

async fn post_json(addr: SocketAddr, path: &str, body: Value) -> (u16, String) {
    let payload = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let raw = tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    })
    .await
    .unwrap();
    let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut out = String::new();
        let mut cur = rest;
        while let Some((sz, tail)) = cur.split_once("\r\n") {
            let n = usize::from_str_radix(sz.trim(), 16).unwrap_or(0);
            if n == 0 {
                break;
            }
            out.push_str(&tail[..n]);
            cur = &tail[n + 2..];
        }
        out
    } else {
        rest.to_string()
    };
    (status, decoded)
}

#[tokio::test]
async fn namespaced_xml_tool_calls_and_tool_choice_required_http_and_sse() {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap();
    let core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 4096,
            ..Default::default()
        },
    )
    .unwrap();
    let meta = Arc::new(core.snapshot_metadata().unwrap());
    let output_text = concat!(
        "<|start|>assistant to=read_file<|message|>",
        "<atem:function_calls>\n",
        "<atem:invoke name=\"read_file\">\n",
        "<atem:parameter name=\"path\">README.md</atem:parameter>\n",
        "</atem:invoke>\n",
        "</atem:function_calls>"
    );
    let backend = Arc::new(FixedTextBackend {
        meta,
        tokens: ByteTokenizer.encode(output_text),
    });
    let state = AppState::new(
        ServerConfig::new(
            "127.0.0.1:0".into(),
            "test-model".into(),
            SchedulerConfig {
                max_batch_size: 4,
                max_context_tokens: 4096,
                kv_budget: KvBudget {
                    device_bytes: 0,
                    host_ram_bytes: 0,
                    nvme_bytes: 0,
                },
            },
        ),
        backend,
        Arc::new(ByteTokenizer),
        TokenizerConfig::mock_default(),
        Arc::new(MetricsRegistry::new()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    let join = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state))
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }
    }]);

    // 1. tool_choice="required" with non-empty tools succeeds (non-streaming) and parses ATEM XML.
    let (st_ns, raw_ns) = post_json(
        addr,
        "/v1/chat/completions",
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "read README"}],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 512,
            "stream": false
        }),
    )
    .await;
    assert_eq!(st_ns, 200, "body={raw_ns}");
    let doc_ns: Value = serde_json::from_str(&raw_ns).unwrap();
    assert_eq!(doc_ns["choices"][0]["finish_reason"], "tool_calls");
    assert!(doc_ns["choices"][0]["message"]["content"].is_null());
    assert_eq!(
        doc_ns["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "read_file"
    );
    assert_eq!(
        doc_ns["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        r#"{"path":"README.md"}"#
    );

    // 2. tool_choice="required" with non-empty tools succeeds (streaming SSE) without leaking XML/preamble.
    let (st_s, raw_s) = post_json(
        addr,
        "/v1/chat/completions",
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "read README"}],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 512,
            "stream": true
        }),
    )
    .await;
    assert_eq!(st_s, 200, "body={raw_s}");
    let events: Vec<Value> = raw_s
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(str::trim))
        .filter(|d| !d.is_empty() && *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let streamed_content: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    let streamed_calls: Vec<Value> = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .cloned()
        .collect();
    assert!(streamed_content.is_empty(), "leaked={streamed_content:?}");
    assert_eq!(streamed_calls.len(), 1);
    assert_eq!(streamed_calls[0]["function"]["name"], "read_file");
    assert_eq!(
        streamed_calls[0]["function"]["arguments"],
        r#"{"path":"README.md"}"#
    );
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );

    // 3. tool_choice="required" fails closed (HTTP 400) when tools is missing or empty.
    for bad_body in [
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "tool_choice": "required", "max_tokens": 16}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "tools": [], "tool_choice": "required", "max_tokens": 16}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": {"type": "function", "function": {"name": "read_file"}}, "max_tokens": 16}),
    ] {
        let (st, raw) = post_json(addr, "/v1/chat/completions", bad_body).await;
        assert_eq!(st, 400, "body={raw}");
        let err_doc: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err_doc["error"]["param"], "tool_choice");
    }

    let _ = tx.send(());
    let _ = join.await;
}
