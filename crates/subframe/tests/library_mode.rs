//! End-to-end integration test proving Rust library-mode serving via `subframe::Server::builder`.

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use subframe::{CoreSource, Server, SpecMode};
use tokio::net::TcpListener;

fn mock_core_source() -> CoreSource {
    // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
    unsafe { CoreSource::from_static_vtable(rk_mock_core::vtable()) }.expect("mock vtable")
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
            decode_chunked(body_part)
        } else {
            body_part.to_string()
        };
        (status, decoded)
    })
    .await
    .expect("http task")
}

fn decode_chunked(mut rest: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, tail)) = rest.split_once("\r\n") {
        let len = usize::from_str_radix(len_hex.trim(), 16).unwrap_or(0);
        if len == 0 {
            break;
        }
        out.push_str(&tail[..len]);
        rest = tail[len..].strip_prefix("\r\n").unwrap_or(&tail[len..]);
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn library_mode_server_serves_health_models_and_chat_completions() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let running = Server::builder(mock_core_source())
        .model_name("example-embedded-model")
        .max_batch_size(4)
        .max_context_tokens(2048)
        .spec_mode(SpecMode::Auto)
        .build()
        .expect("build embedded server")
        .spawn_on(listener)
        .expect("spawn server");

    let addr = running.local_addr();

    let (status, health) = http_request(addr, "GET", "/health", None).await;
    assert_eq!(status, 200);
    let health_doc: Value = serde_json::from_str(&health).expect("health json");
    assert_eq!(health_doc["status"], "ok");

    let (status, models) = http_request(addr, "GET", "/v1/models", None).await;
    assert_eq!(status, 200);
    let models_doc: Value = serde_json::from_str(&models).expect("models json");
    assert_eq!(models_doc["data"][0]["id"], "example-embedded-model");

    let (status, caps) = http_request(addr, "GET", "/v1/capabilities", None).await;
    assert_eq!(status, 200);
    let caps_doc: Value = serde_json::from_str(&caps).expect("caps json");
    assert_eq!(caps_doc["backend"], "cpu_mock");

    let chat_req = json!({
        "model": "example-embedded-model",
        "messages": [{"role": "user", "content": "hello from subframe library mode"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, chat) = http_request(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
    assert_eq!(status, 200, "unexpected chat body: {chat}");
    let chat_doc: Value = serde_json::from_str(&chat).expect("chat json");
    assert_eq!(chat_doc["choices"][0]["message"]["role"], "assistant");
    assert!(chat_doc["usage"]["completion_tokens"].as_u64().unwrap() >= 1);

    let sse_req = json!({
        "model": "example-embedded-model",
        "messages": [{"role": "user", "content": "stream test"}],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (status, sse_body) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(status, 200);
    assert!(
        sse_body.contains("data: [DONE]"),
        "SSE missing [DONE]: {sse_body}"
    );

    running.shutdown().await.expect("clean shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn library_mode_router_merges_with_reexported_axum() {
    let server = Server::builder(mock_core_source())
        .model_name("router-merge-model")
        .max_batch_size(2)
        .max_context_tokens(1024)
        .build()
        .expect("build server");

    let sf_router: subframe::axum::Router = server.router();
    let app = subframe::axum::Router::new()
        .route(
            "/custom-ping",
            subframe::axum::routing::get(|| async { "pong" }),
        )
        .merge(sf_router);

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let join = tokio::spawn(async move {
        subframe::axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
    });

    let (status, ping) = http_request(addr, "GET", "/custom-ping", None).await;
    assert_eq!(status, 200);
    assert_eq!(ping, "pong");

    let (status, health) = http_request(addr, "GET", "/health", None).await;
    assert_eq!(status, 200);
    let health_doc: Value = serde_json::from_str(&health).expect("health json");
    assert_eq!(health_doc["status"], "ok");
    assert_eq!(health_doc["model"], "router-merge-model");

    let _ = tx.send(());
    join.await.expect("join").expect("axum serve clean exit");
}

#[test]
fn builder_rejects_zero_batch_and_context_limits_and_invalid_topology() {
    let err = Server::builder(mock_core_source())
        .max_batch_size(0)
        .build()
        .err()
        .expect("zero batch size should fail");
    assert!(err.to_string().contains("max_batch_size"));

    let err = Server::builder(mock_core_source())
        .max_context_tokens(0)
        .build()
        .err()
        .expect("zero context should fail");
    assert!(err.to_string().contains("max_context_tokens"));

    let err = Server::builder(mock_core_source())
        .topology(subframe::abi::TopologyConfig {
            tp_size: 2,
            world_size: 2,
            comm_transport: subframe::abi::SF_COMM_NONE,
            ..Default::default()
        })
        .build()
        .err()
        .expect("invalid multi-rank topology should fail");
    assert!(err.to_string().contains("topology.comm_transport"));
}

#[test]
fn builder_initializes_from_static_vtable_and_library() {
    let server = Server::builder(mock_core_source())
        .model_name("embedded-example")
        .max_batch_size(4)
        .max_context_tokens(1024)
        .spec_mode(SpecMode::Off)
        .build()
        .expect("build from static vtable");
    assert_eq!(server.state().config.model_name, "embedded-example");
    assert_eq!(server.metadata().backend_name(), "cpu_mock");

    let lib =
        // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
        unsafe { subframe::abi::CoreLibrary::from_static(rk_mock_core::vtable()) }
            .expect("static lib");
    let server2 = Server::builder(lib)
        .max_batch_size(2)
        .build()
        .expect("build from Arc<CoreLibrary>");
    assert_eq!(server2.metadata().backend_name(), "cpu_mock");
}

fn write_minimal_tokenizer(path: &std::path::Path) {
    let doc = json!({
        "version": "1.0",
        "added_tokens": [{
            "id": 2,
            "content": "<|im_end|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "vocab": {"h": 0, "i": 1},
            "merges": []
        }
    });
    std::fs::write(path, doc.to_string()).expect("write tokenizer.json");
}

#[test]
fn builder_fails_closed_without_tokenizer_and_validates_chat_template_at_startup() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("sf_tok_failclosed_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");

    // 1. Real model_dir without tokenizer.json must fail closed (never MockTokenizer).
    let err = Server::builder(mock_core_source())
        .model_dir(dir.to_string_lossy().to_string())
        .build()
        .err()
        .expect("missing tokenizer.json must fail closed");
    assert!(
        err.to_string().contains("no tokenizer.json"),
        "unexpected error: {err}"
    );

    // 2. Providing tokenizer-compat/tokenizer.json unblocks loading automatically.
    let compat = dir.join("tokenizer-compat");
    std::fs::create_dir_all(&compat).expect("mkdir compat");
    write_minimal_tokenizer(&compat.join("tokenizer.json"));
    let server = Server::builder(mock_core_source())
        .model_dir(dir.to_string_lossy().to_string())
        .think_tags(Some(subframe::tokenizer::ThinkTags::new("[T]", "[/T]")))
        .build()
        .expect("build with tokenizer-compat");
    assert_eq!(
        server.state().effective_think_tags(),
        Some(subframe::tokenizer::ThinkTags::new("[T]", "[/T]"))
    );

    // 3. Explicit tokenizer_path works even when model_dir has no tokenizer at all.
    let empty_dir =
        std::env::temp_dir().join(format!("sf_tok_explicit_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&empty_dir).expect("mkdir empty");
    let server_explicit = Server::builder(mock_core_source())
        .model_dir(empty_dir.to_string_lossy().to_string())
        .tokenizer_path(compat.join("tokenizer.json").to_string_lossy().to_string())
        .think_tags(None)
        .build()
        .expect("build with explicit tokenizer_path");
    assert_eq!(server_explicit.state().effective_think_tags(), None);

    // 4. Broken chat_template.jinja fails fast at startup build(), not on first request.
    std::fs::write(dir.join("chat_template.jinja"), "{% for m in messages %}{{")
        .expect("write broken template");
    let tpl_err = Server::builder(mock_core_source())
        .model_dir(dir.to_string_lossy().to_string())
        .build()
        .err()
        .expect("broken chat template must fail at startup");
    assert!(
        tpl_err
            .to_string()
            .contains("invalid chat template at startup"),
        "unexpected template err: {tpl_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&empty_dir);
}
