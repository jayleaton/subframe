//! Lightweight least-inflight HTTP/SSE data-parallel (`--dp N`) replica router.

#[path = "dp_proxy_io.rs"]
mod io;

use self::io::{fetch_buffered, forward_http_streaming};
use crate::types::{ApiError, HttpActiveLoad, LoadResponse};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::net::TcpListener;

const CONTROL_TIMEOUT: Duration = Duration::from_secs(3);

struct DpReplica {
    addr: SocketAddr,
    inflight: AtomicUsize,
}

#[derive(Clone)]
pub struct DpProxyState {
    replicas: Arc<Vec<DpReplica>>,
    rr: Arc<AtomicUsize>,
    teacher_force_allowed: bool,
}

pub(super) struct InflightGuard {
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
    pub fn new(addrs: Vec<SocketAddr>, teacher_force_allowed: bool) -> Self {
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
            teacher_force_allowed,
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
pub fn build_dp_router(replicas: Vec<SocketAddr>, teacher_force_allowed: bool) -> Router {
    assert!(!replicas.is_empty(), "dp router requires >= 1 replica");
    let state = DpProxyState::new(replicas, teacher_force_allowed);
    Router::new()
        .route("/health", get(dp_health_handler))
        .route("/v1/load", get(dp_load_handler))
        .route("/metrics", get(dp_metrics_handler))
        .route("/v1/models", get(dp_forward_get))
        .route("/v1/capabilities", get(dp_forward_get))
        .route("/tokenize", post(dp_forward_post))
        .route("/v1/completions", post(dp_forward_post))
        .route("/v1/chat/completions", post(dp_forward_post))
        .route("/v1/internal/teacher_force", post(dp_teacher_force_handler))
        .route("/v1/internal/reload", post(dp_reload_unsupported))
        .with_state(state)
}

/// Serve the DP router on an already-bound `TcpListener` until `shutdown` resolves.
pub async fn serve_dp_router(
    listener: TcpListener,
    replicas: Vec<SocketAddr>,
    teacher_force_allowed: bool,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, build_dp_router(replicas, teacher_force_allowed))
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

async fn dp_teacher_force_handler(
    State(state): State<DpProxyState>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    if !state.teacher_force_allowed {
        return Err(ApiError::forbidden(
            "teacher_force endpoint is restricted to loopback binds; start server with --allow-teacher-force to enable on non-loopback addresses",
            "teacher_force_disabled",
        ));
    }
    dp_forward_post(State(state), uri, headers, body).await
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

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn dp_proxy_select_replica_balances_inflight_and_uses_prefix_locality() {
        let a0: SocketAddr = "127.0.0.1:9001".parse().unwrap();
        let a1: SocketAddr = "127.0.0.1:9002".parse().unwrap();
        let st = DpProxyState::new(vec![a0, a1], true);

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
