//! Lightweight least-inflight HTTP/SSE data-parallel (`--dp N`) replica router.

use crate::types::{ApiError, HttpActiveLoad, LoadResponse};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_core::Stream;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

const CONTROL_TIMEOUT: Duration = Duration::from_secs(3);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

struct DpReplica {
    addr: SocketAddr,
    inflight: AtomicUsize,
}

#[derive(Clone)]
pub struct DpProxyState {
    replicas: Arc<Vec<DpReplica>>,
    rr: Arc<AtomicUsize>,
}

struct InflightGuard {
    replicas: Arc<Vec<DpReplica>>,
    idx: usize,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.replicas[self.idx]
            .inflight
            .fetch_sub(1, Ordering::Relaxed);
    }
}

impl DpProxyState {
    #[must_use]
    pub fn new(addrs: Vec<SocketAddr>) -> Self {
        let replicas = addrs
            .into_iter()
            .map(|addr| DpReplica {
                addr,
                inflight: AtomicUsize::new(0),
            })
            .collect();
        Self {
            replicas: Arc::new(replicas),
            rr: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn select_replica(&self, prefix_hash: Option<u64>) -> (SocketAddr, InflightGuard) {
        let mut min_load = usize::MAX;
        for r in self.replicas.iter() {
            min_load = min_load.min(r.inflight.load(Ordering::Relaxed));
        }
        let mut tied = Vec::with_capacity(self.replicas.len());
        for (i, r) in self.replicas.iter().enumerate() {
            if r.inflight.load(Ordering::Relaxed) == min_load {
                tied.push(i);
            }
        }
        let idx = if tied.is_empty() {
            0
        } else if tied.len() == 1 {
            tied[0]
        } else if let Some(h) = prefix_hash {
            tied[(h as usize) % tied.len()]
        } else {
            let slot = self.rr.fetch_add(1, Ordering::Relaxed);
            tied[slot % tied.len()]
        };
        self.replicas[idx].inflight.fetch_add(1, Ordering::Relaxed);
        (
            self.replicas[idx].addr,
            InflightGuard {
                replicas: Arc::clone(&self.replicas),
                idx,
            },
        )
    }
}

/// Build an Axum HTTP/SSE reverse-proxy router spanning `replicas`.
pub fn build_dp_router(replicas: Vec<SocketAddr>) -> Router {
    assert!(!replicas.is_empty(), "dp router requires >= 1 replica");
    let state = DpProxyState::new(replicas);
    Router::new()
        .route("/health", get(dp_health_handler))
        .route("/v1/load", get(dp_load_handler))
        .route("/metrics", get(dp_metrics_handler))
        .route("/v1/models", get(dp_forward_get))
        .route("/v1/capabilities", get(dp_forward_get))
        .route("/tokenize", post(dp_forward_post))
        .route("/v1/completions", post(dp_forward_post))
        .route("/v1/chat/completions", post(dp_forward_post))
        .route("/v1/internal/teacher_force", post(dp_forward_post))
        .route("/v1/internal/reload", post(dp_reload_unsupported))
        .with_state(state)
}

/// Serve the DP router on an already-bound `TcpListener` until `shutdown` resolves.
pub async fn serve_dp_router(
    listener: TcpListener,
    replicas: Vec<SocketAddr>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, build_dp_router(replicas))
        .with_graceful_shutdown(shutdown)
        .await
}

fn fnv1a_prefix(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes.iter().take(256) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Hash the leading prompt/messages bytes of an OpenAI JSON request for KV-cache locality.
fn extract_prefix_hash(body: &[u8]) -> Option<u64> {
    if body.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_slice(body).ok()?;
    if let Some(p) = val.get("prompt") {
        let s = p.to_string();
        return Some(fnv1a_prefix(s.as_bytes()));
    }
    if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
        let mut buf = Vec::with_capacity(256);
        for m in msgs {
            if let Some(c) = m.get("content") {
                let s = c.to_string();
                let take = 256usize.saturating_sub(buf.len()).min(s.len());
                buf.extend_from_slice(&s.as_bytes()[..take]);
                if buf.len() >= 256 {
                    break;
                }
            }
        }
        if !buf.is_empty() {
            return Some(fnv1a_prefix(&buf));
        }
    }
    None
}

async fn fetch_buffered(
    addr: SocketAddr,
    path: &str,
    timeout: Duration,
) -> Result<(u16, Vec<u8>), String> {
    let fut = async {
        let mut stream = TcpStream::connect(addr)
            .await
            .map_err(|e| format!("connect {addr}: {e}"))?;
        let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .await
            .map_err(|e| e.to_string())?;
        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| "malformed HTTP response".to_string())?;
        let head = String::from_utf8_lossy(&raw[..sep]);
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(502);
        let chunked = head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked");
        let body = if chunked {
            decode_chunked_full(&raw[sep + 4..])?
        } else {
            raw[sep + 4..].to_vec()
        };
        Ok((status, body))
    };
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| format!("timeout querying {addr}{path}"))?
}

fn decode_chunked_full(mut src: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while let Some(end) = src.windows(2).position(|w| w == b"\r\n") {
        let line = std::str::from_utf8(&src[..end]).map_err(|_| "bad chunk utf8")?;
        let len_s = line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(len_s, 16).map_err(|_| "bad chunk length")?;
        let rest = &src[end + 2..];
        if len == 0 {
            return Ok(out);
        }
        if rest.len() < len + 2 {
            return Err("truncated chunked body".into());
        }
        out.extend_from_slice(&rest[..len]);
        src = &rest[len + 2..];
    }
    Err("missing terminal chunk".into())
}

async fn dp_health_handler(State(state): State<DpProxyState>) -> impl IntoResponse {
    let mut handles = Vec::with_capacity(state.replicas.len());
    for (idx, r) in state.replicas.iter().enumerate() {
        let addr = r.addr;
        handles.push(tokio::spawn(async move {
            let res = fetch_buffered(addr, "/health", CONTROL_TIMEOUT).await;
            (idx, addr, res)
        }));
    }
    let mut all_ok = true;
    let mut healthy = 0usize;
    let mut details = Vec::with_capacity(handles.len());
    for h in handles {
        match h.await {
            Ok((idx, addr, Ok((200, body)))) => {
                healthy += 1;
                let doc: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
                details.push(json!({ "replica": idx, "addr": addr.to_string(), "ready": true, "health": doc }));
            }
            Ok((idx, addr, Ok((code, _)))) => {
                all_ok = false;
                details.push(json!({ "replica": idx, "addr": addr.to_string(), "ready": false, "status_code": code }));
            }
            Ok((idx, addr, Err(err))) => {
                all_ok = false;
                details.push(json!({ "replica": idx, "addr": addr.to_string(), "ready": false, "error": err }));
            }
            Err(_) => {
                all_ok = false;
            }
        }
    }
    let code = if all_ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({
            "status": if all_ok { "ok" } else { "degraded" },
            "ready": all_ok,
            "dp_size": state.replicas.len(),
            "healthy_replicas": healthy,
            "replicas": details,
        })),
    )
}

async fn dp_load_handler(
    State(state): State<DpProxyState>,
) -> Result<Json<LoadResponse>, ApiError> {
    let mut handles = Vec::with_capacity(state.replicas.len());
    for r in state.replicas.iter() {
        let addr = r.addr;
        handles.push(tokio::spawn(async move {
            fetch_buffered(addr, "/v1/load", CONTROL_TIMEOUT).await
        }));
    }
    let (mut running, mut waiting, mut chat_act, mut cmpl_act) = (0u64, 0u64, 0u64, 0u64);
    for h in handles {
        let (code, body) = h
            .await
            .map_err(|_| ApiError::internal("dp load probe task cancelled"))?
            .map_err(|e| ApiError::internal(format!("dp load probe failed: {e}")))?;
        if code != 200 {
            return Err(ApiError::internal(format!(
                "dp replica /v1/load returned HTTP {code}"
            )));
        }
        let doc: Value = serde_json::from_slice(&body)
            .map_err(|e| ApiError::internal(format!("invalid /v1/load JSON: {e}")))?;
        running += doc["running"].as_u64().unwrap_or(0);
        waiting += doc["waiting"].as_u64().unwrap_or(0);
        chat_act += doc["chat_completions_active"].as_u64().unwrap_or(0);
        cmpl_act += doc["completions_active"].as_u64().unwrap_or(0);
    }
    Ok(Json(LoadResponse {
        running,
        waiting,
        chat_completions_active: chat_act,
        completions_active: cmpl_act,
        http_active: HttpActiveLoad {
            chat_completions: chat_act,
            completions: cmpl_act,
        },
    }))
}

async fn dp_metrics_handler(State(state): State<DpProxyState>) -> Result<Response, ApiError> {
    let addr = state.replicas[0].addr;
    let (code, body) = fetch_buffered(addr, "/metrics", CONTROL_TIMEOUT)
        .await
        .map_err(|e| ApiError::internal(format!("dp metrics forward failed: {e}")))?;
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    Ok((
        status,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
    )
        .into_response())
}

async fn dp_reload_unsupported() -> ApiError {
    ApiError::bad_request(
        "/v1/internal/reload is unsupported when running with --dp > 1",
        None,
    )
}

async fn dp_forward_get(
    State(state): State<DpProxyState>,
    uri: Uri,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let (addr, guard) = state.select_replica(None);
    forward_http_streaming(addr, guard, Method::GET, &uri, &headers, Bytes::new()).await
}

async fn dp_forward_post(
    State(state): State<DpProxyState>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let pfx = extract_prefix_hash(&body);
    let (addr, guard) = state.select_replica(pfx);
    forward_http_streaming(addr, guard, Method::POST, &uri, &headers, body).await
}

struct GuardedReceiverStream {
    rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
    _guard: InflightGuard,
}

impl Stream for GuardedReceiverStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

async fn forward_http_streaming(
    addr: SocketAddr,
    guard: InflightGuard,
    method: Method,
    uri: &Uri,
    req_headers: &HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let mut stream = tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect(addr))
        .await
        .map_err(|_| ApiError::internal(format!("timeout connecting to dp replica {addr}")))?
        .map_err(|e| ApiError::internal(format!("connect dp replica {addr} failed: {e}")))?;
    let _ = stream.set_nodelay(true);

    let path_and_query = uri.path_and_query().map_or("/", |pq| pq.as_str());
    let mut wire = format!("{method} {path_and_query} HTTP/1.1\r\nHost: {addr}\r\n");
    for name in [header::CONTENT_TYPE, header::ACCEPT, header::AUTHORIZATION] {
        if let Some(val) = req_headers.get(&name).and_then(|v| v.to_str().ok()) {
            wire.push_str(&format!("{name}: {val}\r\n"));
        }
    }
    if !body.is_empty() || method == Method::POST {
        wire.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    wire.push_str("Connection: close\r\n\r\n");
    stream
        .write_all(wire.as_bytes())
        .await
        .map_err(|e| ApiError::internal(format!("write request head to {addr}: {e}")))?;
    if !body.is_empty() {
        stream
            .write_all(&body)
            .await
            .map_err(|e| ApiError::internal(format!("write request body to {addr}: {e}")))?;
    }

    let mut head_buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let sep = loop {
        let n = stream
            .read(&mut tmp)
            .await
            .map_err(|e| ApiError::internal(format!("read response head from {addr}: {e}")))?;
        if n == 0 {
            return Err(ApiError::internal(format!(
                "dp replica {addr} closed connection before HTTP headers"
            )));
        }
        head_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if head_buf.len() > 64 * 1024 {
            return Err(ApiError::internal(
                "upstream response headers exceeded 64 KiB",
            ));
        }
    };

    let head_str = String::from_utf8_lossy(&head_buf[..sep]);
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .and_then(|c| StatusCode::from_u16(c).ok())
        .unwrap_or(StatusCode::BAD_GATEWAY);

    let mut resp_builder = Response::builder().status(status_code);
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key_lc = k.trim().to_ascii_lowercase();
            let val_s = v.trim();
            if key_lc == "transfer-encoding" && val_s.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
                continue;
            }
            if matches!(
                key_lc.as_str(),
                "connection" | "keep-alive" | "content-length" | "transfer-encoding"
            ) {
                continue;
            }
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(key_lc.as_bytes()),
                HeaderValue::from_str(val_s),
            ) {
                resp_builder = resp_builder.header(hn, hv);
            }
        }
    }

    let initial_body = head_buf[sep + 4..].to_vec();
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::spawn(async move {
        if is_chunked {
            pump_chunked(stream, initial_body, tx).await;
        } else {
            pump_raw(stream, initial_body, tx).await;
        }
    });

    let body_stream = GuardedReceiverStream { rx, _guard: guard };
    resp_builder
        .body(Body::from_stream(body_stream))
        .map_err(|e| ApiError::internal(format!("build proxy response: {e}")))
}

async fn pump_raw(
    mut stream: TcpStream,
    initial: Vec<u8>,
    tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
) {
    if !initial.is_empty() && tx.send(Ok(Bytes::from(initial))).await.is_err() {
        return;
    }
    let mut buf = [0u8; 8192];
    loop {
        match stream.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                if tx
                    .send(Ok(Bytes::copy_from_slice(&buf[..n])))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Err(e) => {
                let _ = tx.send(Err(e)).await;
                break;
            }
        }
    }
}

async fn pump_chunked(
    mut stream: TcpStream,
    mut buf: Vec<u8>,
    tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
) {
    let mut tmp = [0u8; 8192];
    loop {
        while let Some(line_end) = buf.windows(2).position(|w| w == b"\r\n") {
            let line = match std::str::from_utf8(&buf[..line_end]) {
                Ok(s) => s,
                Err(_) => return,
            };
            let len_hex = line.split(';').next().unwrap_or("").trim();
            let Ok(chunk_len) = usize::from_str_radix(len_hex, 16) else {
                return;
            };
            if chunk_len == 0 {
                return;
            }
            let total_needed = line_end + 2 + chunk_len + 2;
            if buf.len() < total_needed {
                break;
            }
            let payload = Bytes::copy_from_slice(&buf[line_end + 2..line_end + 2 + chunk_len]);
            buf.drain(..total_needed);
            if tx.send(Ok(payload)).await.is_err() {
                return;
            }
        }
        match stream.read(&mut tmp).await {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) => {
                let _ = tx.send(Err(e)).await;
                break;
            }
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn dp_proxy_select_replica_balances_inflight_and_uses_prefix_locality() {
        let a0: SocketAddr = "127.0.0.1:9001".parse().unwrap();
        let a1: SocketAddr = "127.0.0.1:9002".parse().unwrap();
        let st = DpProxyState::new(vec![a0, a1]);

        let (first, g0) = st.select_replica(Some(42));
        let (second, g1) = st.select_replica(Some(42));
        assert_ne!(first, second);
        drop(g0);
        drop(g1);

        let (p1, gp1) = st.select_replica(Some(99));
        drop(gp1);
        let (p2, gp2) = st.select_replica(Some(99));
        drop(gp2);
        assert_eq!(p1, p2);
    }
}
