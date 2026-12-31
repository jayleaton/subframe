use rk_abi::{CoreCreateConfig, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SchedulerConfig};
use rk_server::dp_proxy::serve_dp_router;
use rk_server::{AppState, SchedulerBackend, ServerConfig, serve};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn spawn_mock_replica() -> SocketAddr {
    let lib = rk_mock_core::load_static().expect("mock core");
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 1 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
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
            EngineConfig::from_scheduler(sched_cfg),
            Arc::clone(&metrics),
        )
        .expect("start mock scheduler"),
    );
    let cfg = ServerConfig::new("127.0.0.1:0".into(), "mock-dp".into(), sched_cfg);
    let state = AppState::new(
        cfg,
        backend,
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        metrics,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, state, std::future::pending()).await;
    });
    addr
}

async fn http_raw(addr: SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).await.unwrap();
    String::from_utf8_lossy(&raw).into_owned()
}

fn json_body(raw: &str) -> Value {
    let sep = raw.find("\r\n\r\n").expect("http header sep");
    let head = &raw[..sep];
    let body = &raw[sep + 4..];
    if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut out = String::new();
        let mut rest = body;
        while let Some(end) = rest.find("\r\n") {
            let n = usize::from_str_radix(rest[..end].trim(), 16).unwrap();
            rest = &rest[end + 2..];
            if n == 0 {
                break;
            }
            out.push_str(&rest[..n]);
            rest = &rest[n + 2..];
        }
        serde_json::from_str(&out).unwrap()
    } else {
        serde_json::from_str(body).unwrap()
    }
}

#[tokio::test]
async fn dp_router_aggregates_health_load_and_streams_sse() {
    let r0 = spawn_mock_replica().await;
    let r1 = spawn_mock_replica().await;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve_dp_router(listener, vec![r0, r1], true, std::future::pending()).await;
    });

    let health_raw = http_raw(
        proxy_addr,
        &format!("GET /health HTTP/1.1\r\nHost: {proxy_addr}\r\nConnection: close\r\n\r\n"),
    )
    .await;
    assert!(health_raw.starts_with("HTTP/1.1 200"), "{health_raw}");
    let health = json_body(&health_raw);
    assert_eq!(health["ready"], true);
    assert_eq!(health["dp_size"], 2);
    assert_eq!(health["healthy_replicas"], 2);

    let load_raw = http_raw(
        proxy_addr,
        &format!("GET /v1/load HTTP/1.1\r\nHost: {proxy_addr}\r\nConnection: close\r\n\r\n"),
    )
    .await;
    assert!(load_raw.starts_with("HTTP/1.1 200"), "{load_raw}");
    let load = json_body(&load_raw);
    assert_eq!(load["running"], 0);

    // Buffered completion
    let req_body = json!({
        "model": "mock-dp",
        "messages": [{"role": "user", "content": "hello dp router"}],
        "max_tokens": 4,
        "stream": false
    })
    .to_string();
    let resp = http_raw(
        proxy_addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {proxy_addr}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_body}",
            req_body.len()
        ),
    )
    .await;
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    let doc = json_body(&resp);
    assert!(doc["choices"][0]["message"]["content"].is_string());

    // Streaming SSE completion
    let sse_body = json!({
        "model": "mock-dp",
        "messages": [{"role": "user", "content": "stream dp router"}],
        "max_tokens": 4,
        "stream": true
    })
    .to_string();
    let sse_resp = http_raw(
        proxy_addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {proxy_addr}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
            sse_body.len()
        ),
    )
    .await;
    assert!(sse_resp.starts_with("HTTP/1.1 200"), "{sse_resp}");
    assert!(sse_resp.contains("data: [DONE]"), "{sse_resp}");
}

#[tokio::test]
async fn dp_router_enforces_teacher_force_guard() {
    let r0 = spawn_mock_replica().await;
    let tf_body = json!({
        "token_ids": [1, 2, 3, 4],
        "top_k": 4
    })
    .to_string();

    // Disallowed (e.g., proxy bound to 0.0.0.0 without --allow-teacher-force)
    let l_denied = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let denied_addr = l_denied.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve_dp_router(l_denied, vec![r0], false, std::future::pending()).await;
    });
    let denied_resp = http_raw(
        denied_addr,
        &format!(
            "POST /v1/internal/teacher_force HTTP/1.1\r\nHost: {denied_addr}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{tf_body}",
            tf_body.len()
        ),
    )
    .await;
    assert!(denied_resp.starts_with("HTTP/1.1 403"), "{denied_resp}");
    assert!(
        denied_resp.contains("teacher_force_disabled"),
        "{denied_resp}"
    );

    // Allowed (loopback bind or explicit --allow-teacher-force)
    let l_allowed = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let allowed_addr = l_allowed.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve_dp_router(l_allowed, vec![r0], true, std::future::pending()).await;
    });
    let allowed_resp = http_raw(
        allowed_addr,
        &format!(
            "POST /v1/internal/teacher_force HTTP/1.1\r\nHost: {allowed_addr}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{tf_body}",
            tf_body.len()
        ),
    )
    .await;
    assert!(allowed_resp.starts_with("HTTP/1.1 200"), "{allowed_resp}");
    let doc = json_body(&allowed_resp);
    assert_eq!(doc["rows"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn dp_router_aborts_truncated_chunked_upstream_without_terminal_chunk() {
    let up = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut srv, _) = up.accept().await.unwrap();
        let mut req = [0u8; 512];
        let _ = srv.read(&mut req).await;
        let _ = srv
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n",
            )
            .await;
        let _ = srv.shutdown().await;
    });

    let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve_dp_router(proxy, vec![up_addr], true, std::future::pending()).await;
    });

    let resp = http_raw(
        proxy_addr,
        &format!("GET /v1/models HTTP/1.1\r\nHost: {proxy_addr}\r\nConnection: close\r\n\r\n"),
    )
    .await;
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    assert!(
        !resp.ends_with("0\r\n\r\n"),
        "truncated upstream must not terminate downstream chunked body cleanly: {resp:?}"
    );
}

async fn assert_client_disconnect_closes_upstream(chunked: bool) {
    let up = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up.local_addr().unwrap();
    let (eof_tx, eof_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let (mut srv, _) = up.accept().await.unwrap();
        let mut req = [0u8; 512];
        let _ = srv.read(&mut req).await;
        let head: &[u8] = if chunked {
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\ne\r\ndata: token1\n\n\r\n"
        } else {
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: token1\n\n"
        };
        let _ = srv.write_all(head).await;
        let mut buf = [0u8; 64];
        while let Ok(n) = srv.read(&mut buf).await {
            if n == 0 {
                let _ = eof_tx.send(());
                break;
            }
        }
    });

    let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve_dp_router(proxy, vec![up_addr], true, std::future::pending()).await;
    });

    let mut client = TcpStream::connect(proxy_addr).await.unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {proxy_addr}\r\n\
         Content-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    );
    client.write_all(req.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    let mut tmp = [0u8; 512];
    while !String::from_utf8_lossy(&got).contains("token1") {
        let n = client.read(&mut tmp).await.unwrap();
        assert!(n > 0, "unexpected EOF waiting for first SSE token");
        got.extend_from_slice(&tmp[..n]);
    }
    drop(client);

    tokio::time::timeout(std::time::Duration::from_secs(1), eof_rx)
        .await
        .expect("upstream TCP stream must close promptly when client disconnects")
        .expect("eof oneshot");
}

#[tokio::test]
async fn dp_router_disconnect_closes_upstream_for_raw_and_chunked_streams() {
    assert_client_disconnect_closes_upstream(false).await;
    assert_client_disconnect_closes_upstream(true).await;
}
