//! HTTP/1.1 upstream forwarding and streaming body pumps for the DP replica router.

use super::InflightGuard;
use crate::types::ApiError;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::Response;
use futures_core::Stream;
use std::io::{Error as IoError, ErrorKind};
use std::net::SocketAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CHUNK_LINE_BYTES: usize = 16 * 1024;

fn io_invalid_data(msg: &'static str) -> IoError {
    IoError::new(ErrorKind::InvalidData, msg)
}

pub(super) async fn fetch_buffered(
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
        let frame_len = len
            .checked_add(2)
            .ok_or_else(|| "chunk length overflow".to_string())?;
        if rest.len() < frame_len {
            return Err("truncated chunked body".into());
        }
        if &rest[len..frame_len] != b"\r\n" {
            return Err("missing CRLF after chunk payload".into());
        }
        out.extend_from_slice(&rest[..len]);
        src = &rest[frame_len..];
    }
    Err("missing terminal chunk".into())
}

struct ReceiverStream {
    rx: mpsc::Receiver<Result<Bytes, IoError>>,
}

impl Stream for ReceiverStream {
    type Item = Result<Bytes, IoError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

pub(super) async fn forward_http_streaming(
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
    let (tx, rx) = mpsc::channel::<Result<Bytes, IoError>>(16);
    tokio::spawn(async move {
        if is_chunked {
            pump_chunked(stream, initial_body, tx, guard).await;
        } else {
            pump_raw(stream, initial_body, tx, guard).await;
        }
    });

    resp_builder
        .body(Body::from_stream(ReceiverStream { rx }))
        .map_err(|e| ApiError::internal(format!("build proxy response: {e}")))
}

async fn pump_raw(
    mut stream: TcpStream,
    initial: Vec<u8>,
    tx: mpsc::Sender<Result<Bytes, IoError>>,
    guard: InflightGuard,
) {
    if !initial.is_empty() && tx.send(Ok(Bytes::from(initial))).await.is_err() {
        drop(stream);
        drop(guard);
        return;
    }
    let mut buf = [0u8; 8192];
    loop {
        tokio::select! {
            biased;
            () = tx.closed() => break,
            res = stream.read(&mut buf) => match res {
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
    drop(stream);
    drop(guard);
}

async fn pump_chunked(
    mut stream: TcpStream,
    mut buf: Vec<u8>,
    tx: mpsc::Sender<Result<Bytes, IoError>>,
    guard: InflightGuard,
) {
    let mut tmp = [0u8; 8192];
    loop {
        let mut parse_err: Option<IoError> = None;
        let mut done = false;
        while let Some(line_end) = buf.windows(2).position(|w| w == b"\r\n") {
            let Ok(line) = std::str::from_utf8(&buf[..line_end]) else {
                parse_err = Some(io_invalid_data("non-UTF-8 HTTP chunk size header"));
                break;
            };
            let len_hex = line.split(';').next().unwrap_or("").trim();
            if len_hex.is_empty() {
                parse_err = Some(io_invalid_data("empty HTTP chunk size header"));
                break;
            }
            let Ok(chunk_len) = usize::from_str_radix(len_hex, 16) else {
                parse_err = Some(io_invalid_data("malformed HTTP chunk size header"));
                break;
            };
            let Some(data_start) = line_end.checked_add(2) else {
                parse_err = Some(io_invalid_data("HTTP chunk offset overflow"));
                break;
            };
            if chunk_len == 0 {
                done = true;
                break;
            }
            let Some(data_end) = data_start.checked_add(chunk_len) else {
                parse_err = Some(io_invalid_data("HTTP chunk length overflow"));
                break;
            };
            let Some(total_needed) = data_end.checked_add(2) else {
                parse_err = Some(io_invalid_data("HTTP chunk frame size overflow"));
                break;
            };
            if buf.len() < total_needed {
                break;
            }
            if &buf[data_end..total_needed] != b"\r\n" {
                parse_err = Some(io_invalid_data("missing CRLF after HTTP chunk payload"));
                break;
            }
            let payload = Bytes::copy_from_slice(&buf[data_start..data_end]);
            buf.drain(..total_needed);
            if tx.send(Ok(payload)).await.is_err() {
                done = true;
                break;
            }
        }
        if let Some(err) = parse_err {
            let _ = tx.send(Err(err)).await;
            break;
        }
        if done {
            break;
        }
        if !buf.windows(2).any(|w| w == b"\r\n") && buf.len() > MAX_CHUNK_LINE_BYTES {
            let _ = tx
                .send(Err(io_invalid_data(
                    "HTTP chunk header line exceeded limit",
                )))
                .await;
            break;
        }
        tokio::select! {
            biased;
            () = tx.closed() => break,
            res = stream.read(&mut tmp) => match res {
                Ok(0) => {
                    let _ = tx
                        .send(Err(IoError::new(
                            ErrorKind::UnexpectedEof,
                            "upstream chunked response truncated before terminal chunk",
                        )))
                        .await;
                    break;
                }
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    break;
                }
            }
        }
    }
    drop(stream);
    drop(guard);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp_proxy::DpProxyState;
    use std::sync::atomic::Ordering;
    use tokio::net::TcpListener;

    async fn run_chunked_pump_fixture(wire_body: &'static [u8]) -> Vec<Result<Bytes, ErrorKind>> {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut srv, _) = listener.accept().await.unwrap();
            let _ = srv.write_all(wire_body).await;
            let _ = srv.shutdown().await;
        });
        let stream = TcpStream::connect(addr).await.unwrap();
        let st = DpProxyState::new(vec![addr], true);
        let (_, guard) = st.select_replica(None);
        let (tx, mut rx) = mpsc::channel(8);
        tokio::spawn(pump_chunked(stream, Vec::new(), tx, guard));
        let mut items = Vec::new();
        while let Some(item) = rx.recv().await {
            items.push(item.map_err(|e| e.kind()));
        }
        items
    }

    #[tokio::test]
    async fn pump_chunked_reports_unexpected_eof_and_invalid_data() {
        let trunc = run_chunked_pump_fixture(b"5\r\nhello\r\n").await;
        assert_eq!(trunc.len(), 2, "{trunc:?}");
        assert_eq!(trunc[0].as_ref().unwrap(), &Bytes::from_static(b"hello"));
        assert_eq!(trunc[1].as_ref().unwrap_err(), &ErrorKind::UnexpectedEof);

        let bad_hex = run_chunked_pump_fixture(b"ZZ\r\nhello\r\n").await;
        assert_eq!(bad_hex, vec![Err(ErrorKind::InvalidData)]);

        let bad_crlf = run_chunked_pump_fixture(b"5\r\nhelloXX0\r\n\r\n").await;
        assert_eq!(bad_crlf, vec![Err(ErrorKind::InvalidData)]);
    }

    #[tokio::test]
    async fn pump_raw_holds_inflight_guard_and_closes_upstream_on_receiver_drop() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (eof_tx, eof_rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let (mut srv, _) = listener.accept().await.unwrap();
            let _ = srv.write_all(b"first").await;
            let mut buf = [0u8; 32];
            while let Ok(n) = srv.read(&mut buf).await {
                if n == 0 {
                    let _ = eof_tx.send(());
                    break;
                }
            }
        });

        let stream = TcpStream::connect(addr).await.unwrap();
        let st = DpProxyState::new(vec![addr], true);
        let (_, guard) = st.select_replica(None);
        assert_eq!(st.replicas[0].inflight.load(Ordering::Relaxed), 1);

        let (tx, mut rx) = mpsc::channel(8);
        let handle = tokio::spawn(pump_raw(stream, Vec::new(), tx, guard));
        let first = rx.recv().await.unwrap().unwrap();
        assert_eq!(first, Bytes::from_static(b"first"));
        assert_eq!(st.replicas[0].inflight.load(Ordering::Relaxed), 1);

        drop(rx);
        tokio::time::timeout(Duration::from_secs(1), eof_rx)
            .await
            .expect("upstream must observe EOF promptly on client disconnect")
            .expect("eof oneshot");
        handle.await.unwrap();
        assert_eq!(st.replicas[0].inflight.load(Ordering::Relaxed), 0);
    }
}
