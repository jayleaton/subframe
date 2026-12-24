//! SSE streaming adapters and active-request / client-disconnect accounting.

use crate::backend::{InferenceStream, TokenEvent};
use crate::types::{PromptTokensDetails, ServerMetrics, UsageInfo};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use rk_scheduler::FinishReason;
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{StreamingDetokenizer, ThinkSplitter, Tokenizer};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use tokio::sync::mpsc;

pub(crate) fn finish_reason_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Cancelled => "stop",
    }
}

pub(crate) struct ActiveCounterGuard {
    counter: Arc<ServerMetrics>,
    is_chat: bool,
}

impl ActiveCounterGuard {
    pub(crate) fn enter(metrics: Arc<ServerMetrics>, is_chat: bool) -> Self {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if is_chat {
            metrics
                .chat_completions_active
                .fetch_add(1, Ordering::Relaxed);
        } else {
            metrics.completions_active.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            counter: metrics,
            is_chat,
        }
    }
}

impl Drop for ActiveCounterGuard {
    fn drop(&mut self) {
        if self.is_chat {
            self.counter
                .chat_completions_active
                .fetch_sub(1, Ordering::Relaxed);
        } else {
            self.counter
                .completions_active
                .fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// SSE response stream that flips `cancelled` and increments `rk:client_disconnections_total`
/// if dropped by the HTTP server before emitting `[DONE]`.
struct CancellableSseStream {
    rx: mpsc::Receiver<String>,
    cancelled: Arc<AtomicBool>,
    metrics: Arc<MetricsRegistry>,
    completed: bool,
    _guard: ActiveCounterGuard,
}

impl Stream for CancellableSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(payload)) => {
                if payload == "[DONE]" {
                    self.completed = true;
                }
                Poll::Ready(Some(Ok(Event::default().data(payload))))
            }
            Poll::Ready(None) => {
                self.completed = true;
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for CancellableSseStream {
    fn drop(&mut self) {
        if !self.completed {
            self.cancelled.store(true, Ordering::Release);
            self.metrics
                .client_disconnections_total
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(crate) struct SseContext {
    pub(crate) req_id: String,
    pub(crate) created: u64,
    pub(crate) model_name: String,
    pub(crate) prompt_len: usize,
    pub(crate) include_usage: bool,
    pub(crate) tokenizer: Arc<dyn Tokenizer>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) cancelled: Arc<AtomicBool>,
    pub(crate) guard: ActiveCounterGuard,
}

pub(crate) fn completion_sse_response(stream: InferenceStream, ctx: SseContext) -> Response {
    let (tx, rx) = mpsc::channel::<String>(64);
    let SseContext {
        req_id,
        created,
        model_name,
        prompt_len,
        include_usage,
        tokenizer,
        metrics,
        cancelled,
        guard,
    } = ctx;

    tokio::spawn(async move {
        let mut backend_rx = stream.rx;
        let mut detok = StreamingDetokenizer::new();
        while let Some(ev) = backend_rx.recv().await {
            match ev {
                TokenEvent::PromptStats { .. } => {}
                TokenEvent::Token(id) => {
                    let text = detok.push_token(tokenizer.as_ref(), id);
                    if !text.is_empty() {
                        let chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": text, "finish_reason": Value::Null}],
                        });
                        if tx.send(chunk.to_string()).await.is_err() {
                            break;
                        }
                    }
                }
                TokenEvent::Done {
                    finish_reason,
                    token_sha,
                    token_sha256,
                    completion_tokens,
                    cached_tokens,
                } => {
                    let tail = detok.finish();
                    let usage = UsageInfo {
                        prompt_tokens: prompt_len,
                        completion_tokens,
                        total_tokens: prompt_len + completion_tokens,
                        prompt_tokens_details: PromptTokensDetails { cached_tokens },
                    };
                    let mut final_chunk = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": tail, "finish_reason": finish_reason_str(finish_reason)}],
                        "recipe_kit": {"token_sha": token_sha, "token_sha256": token_sha256},
                    });
                    if include_usage && let Some(obj) = final_chunk.as_object_mut() {
                        obj.insert(
                            "usage".to_string(),
                            serde_json::to_value(&usage).unwrap_or(Value::Null),
                        );
                    }
                    let _ = tx.send(final_chunk.to_string()).await;
                    let _ = tx.send("[DONE]".to_string()).await;
                    break;
                }
                TokenEvent::Error(msg) => {
                    let err_chunk = json!({"error": {"message": msg, "type": "server_error"}});
                    let _ = tx.send(err_chunk.to_string()).await;
                    break;
                }
            }
        }
    });

    Sse::new(CancellableSseStream {
        rx,
        cancelled,
        metrics,
        completed: false,
        _guard: guard,
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}

pub(crate) fn chat_sse_response(stream: InferenceStream, ctx: SseContext) -> Response {
    let (tx, rx) = mpsc::channel::<String>(64);
    let SseContext {
        req_id,
        created,
        model_name,
        prompt_len,
        include_usage,
        tokenizer,
        metrics,
        cancelled,
        guard,
    } = ctx;

    tokio::spawn(async move {
        let mut backend_rx = stream.rx;
        let mut detok = StreamingDetokenizer::new();
        let mut think = ThinkSplitter::new();
        let mut sent_role = false;

        while let Some(ev) = backend_rx.recv().await {
            match ev {
                TokenEvent::PromptStats { .. } => {}
                TokenEvent::Token(id) => {
                    let piece = detok.push_token(tokenizer.as_ref(), id);
                    let delta = think.push(&piece);
                    if !delta.is_empty() {
                        let mut delta_obj = serde_json::Map::new();
                        if !sent_role {
                            delta_obj.insert("role".to_string(), json!("assistant"));
                            sent_role = true;
                        }
                        if !delta.reasoning.is_empty() {
                            delta_obj
                                .insert("reasoning_content".to_string(), json!(delta.reasoning));
                        }
                        if !delta.content.is_empty() {
                            delta_obj.insert("content".to_string(), json!(delta.content));
                        }
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}],
                        });
                        if tx.send(chunk.to_string()).await.is_err() {
                            break;
                        }
                    }
                }
                TokenEvent::Done {
                    finish_reason,
                    token_sha,
                    token_sha256,
                    completion_tokens,
                    cached_tokens,
                } => {
                    let tail = detok.finish();
                    let mut d = think.push(&tail);
                    let d2 = think.finish();
                    d.reasoning.push_str(&d2.reasoning);
                    d.content.push_str(&d2.content);
                    if !d.is_empty() {
                        let mut delta_obj = serde_json::Map::new();
                        if !d.reasoning.is_empty() {
                            delta_obj.insert("reasoning_content".to_string(), json!(d.reasoning));
                        }
                        if !d.content.is_empty() {
                            delta_obj.insert("content".to_string(), json!(d.content));
                        }
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}],
                        });
                        let _ = tx.send(chunk.to_string()).await;
                    }
                    let usage = UsageInfo {
                        prompt_tokens: prompt_len,
                        completion_tokens,
                        total_tokens: prompt_len + completion_tokens,
                        prompt_tokens_details: PromptTokensDetails { cached_tokens },
                    };
                    let mut final_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason_str(finish_reason)}],
                        "recipe_kit": {"token_sha": token_sha, "token_sha256": token_sha256},
                    });
                    if include_usage && let Some(obj) = final_chunk.as_object_mut() {
                        obj.insert(
                            "usage".to_string(),
                            serde_json::to_value(&usage).unwrap_or(Value::Null),
                        );
                    }
                    let _ = tx.send(final_chunk.to_string()).await;
                    let _ = tx.send("[DONE]".to_string()).await;
                    break;
                }
                TokenEvent::Error(msg) => {
                    let err_chunk = json!({"error": {"message": msg, "type": "server_error"}});
                    let _ = tx.send(err_chunk.to_string()).await;
                    break;
                }
            }
        }
    });

    Sse::new(CancellableSseStream {
        rx,
        cancelled,
        metrics,
        completed: false,
        _guard: guard,
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}
