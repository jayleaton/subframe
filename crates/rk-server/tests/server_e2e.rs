//! End-to-end HTTP + SSE integration tests for `rk-server` over an ephemeral loopback port.

use rk_abi::{CoreCreateConfig, CoreLibrary, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SchedulerConfig};
use rk_server::{AppState, SchedulerBackend, ServerConfig, build_router};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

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

async fn spawn_server(allow_reload: bool) -> TestServer {
    let lib =
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock core vtable");
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig {
        max_batch_size: 16,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 512 << 20,
            host_ram_bytes: 1 << 28,
            nvme_bytes: 0,
        },
    };
    let mut engine_cfg = EngineConfig::from_scheduler(sched_cfg);
    engine_cfg.eos_token_ids = vec![rk_tokenizer::Tokenizer::eos_token_id(&MockTokenizer)];
    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig::default(),
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            None,
            engine_cfg,
            Arc::clone(&metrics),
        )
        .expect("start scheduler backend"),
    );
    let tokenizer = Arc::new(MockTokenizer);
    let mut cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "mock-reference-0.1b".to_string(),
        sched_cfg,
    );
    cfg.allow_reload = allow_reload;
    let state = AppState::new(cfg, backend, tokenizer, TokenizerConfig::default(), metrics);
    let router = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router)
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

async fn http_raw(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String, String) {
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
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).expect("write req");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read resp");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body_part) = text.split_once("\r\n\r\n").expect("http header separator");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("http status code");
        let decoded = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            decode_chunked(body_part)
        } else {
            body_part.to_string()
        };
        (status, head.to_string(), decoded)
    })
    .await
    .expect("blocking http task")
}

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, rest)) = s.split_once("\r\n") {
        let len_str = len_hex.split(';').next().unwrap_or("").trim();
        let Ok(len) = usize::from_str_radix(len_str, 16) else {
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

fn parse_sse_events(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|line| {
            line.strip_prefix("data:")
                .map(|rest| rest.trim().to_string())
        })
        .collect()
}

fn parse_metric(prom: &str, name: &str) -> u64 {
    for line in prom.lines() {
        if let Some(rest) = line.strip_prefix(name)
            && let Some(val) = rest.split_whitespace().next()
            && let Ok(n) = val.parse::<u64>()
        {
            return n;
        }
    }
    0
}

#[tokio::test]
async fn control_endpoints_and_tokenize_work() {
    let srv = spawn_server(false).await;

    let (st, _, body) = http_raw(srv.addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "ok");

    let (st, _, body) = http_raw(srv.addr, "GET", "/v1/models", None).await;
    assert_eq!(st, 200);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "mock-reference-0.1b");

    let (st, _, body) = http_raw(srv.addr, "GET", "/v1/capabilities", None).await;
    assert_eq!(st, 200);
    let caps: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(caps["backend"], "cpu_mock");
    assert_eq!(caps["core_capabilities"]["backend"], "cpu_mock");
    assert_eq!(caps["core_capabilities"]["supports_logits_topk"], true);

    let (st, _, body) = http_raw(srv.addr, "GET", "/v1/load", None).await;
    assert_eq!(st, 200);
    let load: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(load["running"], 0);
    assert_eq!(load["http_active"]["chat_completions"], 0);
    assert_eq!(load["http_active"]["completions"], 0);

    let (st, _, body) = http_raw(
        srv.addr,
        "POST",
        "/tokenize",
        Some(r#"{"prompt":"deterministic token count check"}"#),
    )
    .await;
    assert_eq!(st, 200);
    let tok: Value = serde_json::from_str(&body).unwrap();
    assert!(tok["count"].as_u64().unwrap() > 0);
    assert_eq!(
        tok["tokens"].as_array().unwrap().len(),
        tok["count"].as_u64().unwrap() as usize
    );

    let (st, _, prom) = http_raw(srv.addr, "GET", "/metrics", None).await;
    assert_eq!(st, 200);
    assert!(prom.contains("rk:prefix_cache_hits_total"));
    assert!(prom.contains("rk:client_disconnections_total"));
}

#[tokio::test]
async fn completions_chat_sse_prefix_cache_and_seeded_parity() {
    let srv = spawn_server(false).await;
    let prompt = "The quick brown fox jumps over the lazy dog repeatedly to test prefix caching in recipe-kit.";

    let req_body = json!({
        "model": "mock-reference-0.1b",
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();

    let (st1, _, b1) = http_raw(srv.addr, "POST", "/v1/completions", Some(&req_body)).await;
    assert_eq!(st1, 200, "body={b1}");
    let r1: Value = serde_json::from_str(&b1).unwrap();
    assert_eq!(r1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let sha1 = r1["subframe"]["token_sha"].as_str().unwrap().to_string();
    assert_eq!(sha1.len(), 12);
    assert_eq!(r1["subframe"]["token_sha256"].as_str().unwrap().len(), 64);

    // Repeat identical prompt -> prefix cache hit + bit-exact token SHA parity.
    let (st2, _, b2) = http_raw(srv.addr, "POST", "/v1/completions", Some(&req_body)).await;
    assert_eq!(st2, 200);
    let r2: Value = serde_json::from_str(&b2).unwrap();
    assert!(
        r2["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(r2["subframe"]["token_sha"], sha1);

    // Streaming SSE must emit [DONE], usage, and identical token_sha.
    let sse_req = json!({
        "model": "mock-reference-0.1b",
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st3, head3, b3) = http_raw(srv.addr, "POST", "/v1/completions", Some(&sse_req)).await;
    assert_eq!(st3, 200);
    assert!(head3.to_ascii_lowercase().contains("text/event-stream"));
    let events = parse_sse_events(&b3);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let final_ev: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(final_ev["subframe"]["token_sha"], sha1);
    assert_eq!(final_ev["usage"]["completion_tokens"], 16);

    // Seeded stochastic sampling must be deterministic across repeats and match SSE.
    let chat_req = |stream: bool| {
        json!({
            "model": "mock-reference-0.1b",
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Explain deterministic decoding in one paragraph."}
            ],
            "max_tokens": 12,
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": 42,
            "stream": stream,
            "stream_options": {"include_usage": true}
        })
        .to_string()
    };
    let (sc1, _, cb1) = http_raw(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(&chat_req(false)),
    )
    .await;
    assert_eq!(sc1, 200);
    let cr1: Value = serde_json::from_str(&cb1).unwrap();
    let (sc2, _, cb2) = http_raw(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(&chat_req(true)),
    )
    .await;
    assert_eq!(sc2, 200);
    let cevents = parse_sse_events(&cb2);
    assert_eq!(cevents.last().map(String::as_str), Some("[DONE]"));
    let cfinal: Value = serde_json::from_str(&cevents[cevents.len() - 2]).unwrap();
    assert_eq!(
        cr1["subframe"]["token_sha256"],
        cfinal["subframe"]["token_sha256"]
    );
}

#[tokio::test]
async fn validation_errors_return_openai_400_shape() {
    let srv = spawn_server(false).await;

    let cases = [
        ("/v1/completions", "{bad json"),
        (
            "/v1/completions",
            r#"{"model":"wrong-model","prompt":"hi","max_tokens":4}"#,
        ),
        (
            "/v1/completions",
            r#"{"model":"mock-reference-0.1b","prompt":"hi","max_tokens":0}"#,
        ),
        (
            "/v1/completions",
            r#"{"model":"mock-reference-0.1b","prompt":"hi","n":2}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"mock-reference-0.1b","messages":[]}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"mock-reference-0.1b","messages":[{"role":"user","content":"hi"}],"top_logprobs":2}"#,
        ),
        (
            "/v1/completions",
            r#"{"model":"mock-reference-0.1b","prompt":"hi","max_tokens":999999}"#,
        ),
    ];

    for (path, payload) in cases {
        let (st, _, body) = http_raw(srv.addr, "POST", path, Some(payload)).await;
        assert_eq!(st, 400, "path={path} payload={payload} body={body}");
        let doc: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(doc["error"]["type"], "invalid_request_error");
        assert!(
            doc["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty())
        );
    }
}

#[tokio::test]
async fn sse_client_disconnect_increments_counter_and_drains_load() {
    let srv = spawn_server(false).await;
    let body = json!({
        "model": "mock-reference-0.1b",
        "prompt": "Generate a long response so we can abort mid-stream.",
        "max_tokens": 1024,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();

    let addr = srv.addr;
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut buf = [0u8; 256];
        let n = stream.read(&mut buf).unwrap();
        assert!(n > 0);
        // Drop `stream` here to close the TCP connection mid-SSE.
    })
    .await
    .unwrap();

    let mut observed = false;
    for _ in 0..40 {
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        let (st, _, prom) = http_raw(srv.addr, "GET", "/metrics", None).await;
        assert_eq!(st, 200);
        if parse_metric(&prom, "rk:client_disconnections_total") >= 1 {
            observed = true;
            break;
        }
    }
    assert!(
        observed,
        "expected rk:client_disconnections_total >= 1 after mid-SSE disconnect"
    );

    let (st, _, load_body) = http_raw(srv.addr, "GET", "/v1/load", None).await;
    assert_eq!(st, 200);
    let load: Value = serde_json::from_str(&load_body).unwrap();
    assert_eq!(load["running"], 0);
    assert_eq!(load["http_active"]["completions"], 0);
}

#[tokio::test]
async fn teacher_force_and_reload_gating() {
    let srv_locked = spawn_server(false).await;
    let (st, _, _) = http_raw(srv_locked.addr, "POST", "/v1/internal/reload", Some("{}")).await;
    assert_eq!(st, 403);

    let tf_req = json!({
        "token_ids": [10, 20, 30, 40],
        "top_k": 8,
        "mode": "decode"
    })
    .to_string();
    let (st, _, body) = http_raw(
        srv_locked.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&tf_req),
    )
    .await;
    assert_eq!(st, 200, "body={body}");
    let tf: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(tf["rows"].as_array().unwrap().len(), 4);
    assert_eq!(tf["rows"][0]["top_ids"].as_array().unwrap().len(), 8);
    assert!(tf["rows"][0]["row_lse"].as_f64().unwrap().is_finite());

    let tf_prefill = json!({
        "token_ids": [10, 20, 30, 40],
        "top_k": 8,
        "mode": "prefill"
    })
    .to_string();
    let (st, _, body) = http_raw(
        srv_locked.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&tf_prefill),
    )
    .await;
    assert_eq!(st, 200);
    let tfp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(tfp["rows"].as_array().unwrap().len(), 4);

    let srv_reload = spawn_server(true).await;
    let (st, _, body) = http_raw(srv_reload.addr, "POST", "/v1/internal/reload", Some("{}")).await;
    assert_eq!(st, 200, "body={body}");
    let rel: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(rel["status"], "reloaded");
    assert_eq!(rel["backend"], "cpu_mock");
}

#[tokio::test]
async fn multimodal_image_url_fails_closed_without_breaking_prefix_cache() {
    let srv = spawn_server(false).await;

    // 1. /v1/models explicitly advertises vision=false for text-only HTTP ingress.
    let (st, _, models_body) = http_raw(srv.addr, "GET", "/v1/models", None).await;
    assert_eq!(st, 200);
    let models: Value = serde_json::from_str(&models_body).unwrap();
    assert_eq!(models["data"][0]["capabilities"]["vision"], false);

    // 2. Establish a shared KV prefix cache entry with a long coding context.
    let shared_prefix = "shared repository digest token ".repeat(24);
    let cold_user = format!("{shared_prefix} turn1");
    let cold_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    })
    .to_string();
    let (st, _, body) = http_raw(srv.addr, "POST", "/v1/chat/completions", Some(&cold_req)).await;
    assert_eq!(st, 200, "cold body={body}");
    let cold_doc: Value = serde_json::from_str(&body).unwrap();
    let cold_prompt_tokens = cold_doc["usage"]["prompt_tokens"].as_u64().unwrap();
    let reply1 = cold_doc["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(cold_prompt_tokens > 32);

    // 3. Text-only content array (with cache_control metadata) extending Turn 1 hits the exact same KV prefix cache.
    let array_warm_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Concise assistant.", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": &cold_user}]},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": [{"type": "text", "text": "Follow-up coding check."}]}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    })
    .to_string();
    let (st, _, body) = http_raw(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(&array_warm_req),
    )
    .await;
    assert_eq!(st, 200, "array warm body={body}");
    let warm_before: Value = serde_json::from_str(&body).unwrap();
    let cached_before = warm_before["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        cached_before > 0,
        "expected cached_tokens > 0 for text array shared prefix, got {warm_before}"
    );

    // 4. Interleaved OpenAI image_url request fails closed with HTTP 400.
    let img_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": [
                {"type": "text", "text": &cold_user},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ]}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    })
    .to_string();
    let (st, _, err_body) =
        http_raw(srv.addr, "POST", "/v1/chat/completions", Some(&img_req)).await;
    assert_eq!(st, 400, "expected 400 for image_url, got {st}: {err_body}");
    let err_doc: Value = serde_json::from_str(&err_body).unwrap();
    assert_eq!(err_doc["error"]["type"], "invalid_request_error");
    assert!(
        err_doc["error"]["message"]
            .as_str()
            .unwrap()
            .contains("image_url")
    );

    // 5. Subsequent shared-prefix text turn still hits the intact KV prefix cache with zero slot leaks.
    let post_img_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": "Post-image follow-up check."}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    })
    .to_string();
    let (st, _, body) = http_raw(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(&post_img_req),
    )
    .await;
    assert_eq!(st, 200, "post-image body={body}");
    let warm_after: Value = serde_json::from_str(&body).unwrap();
    let cached_after = warm_after["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        cached_after >= cached_before,
        "expected intact prefix cache after 400 image_url (before={cached_before}, after={cached_after})"
    );

    let (st, _, load_body) = http_raw(srv.addr, "GET", "/v1/load", None).await;
    assert_eq!(st, 200);
    let load: Value = serde_json::from_str(&load_body).unwrap();
    assert_eq!(load["running"], 0);
    assert_eq!(load["http_active"]["chat_completions"], 0);
}
