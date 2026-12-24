//! SSE streaming adapters and active-request / client-disconnect accounting.

use crate::backend::{InferenceStream, TokenEvent};
use crate::tools::{StreamToolDelta, StreamingToolParser, ToolCallOutput};
use crate::types::{PromptTokensDetails, UsageInfo};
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
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::task::{Context, Poll};
use tokio::sync::mpsc;

const STREAM_OPEN: u8 = 0;
const STREAM_TASK_DONE: u8 = 1;
const STREAM_CLIENT_DROPPED: u8 = 2;

pub(crate) fn finish_reason_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Cancelled => "stop",
    }
}

pub(crate) struct ActiveCounterGuard {
    metrics: Arc<MetricsRegistry>,
    is_chat: bool,
}

impl ActiveCounterGuard {
    pub(crate) fn enter(metrics: Arc<MetricsRegistry>, is_chat: bool) -> Self {
        if is_chat {
            metrics.load.inc_chat_active();
        } else {
            metrics.load.inc_completions_active();
        }
        Self { metrics, is_chat }
    }
}

impl Drop for ActiveCounterGuard {
    fn drop(&mut self) {
        if self.is_chat {
            self.metrics.load.dec_chat_active();
        } else {
            self.metrics.load.dec_completions_active();
        }
    }
}

/// SSE response stream that flips the scheduler's `cancel_flag` and ensures
/// `rk:client_disconnections_total` increments exactly once if dropped before `[DONE]`.
struct CancellableSseStream {
    rx: mpsc::Receiver<String>,
    cancel_flag: Arc<AtomicBool>,
    metrics: Arc<MetricsRegistry>,
    handoff: Arc<AtomicU8>,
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
            self.cancel_flag.store(true, Ordering::Release);
            // If the forwarding task already finished cleanly before we dropped,
            // it will not see a send error, so record the disconnect here once.
            if self
                .handoff
                .compare_exchange(
                    STREAM_OPEN,
                    STREAM_CLIENT_DROPPED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                self.metrics.record_disconnect();
            }
        }
    }
}

pub(crate) struct SseContext {
    pub(crate) req_id: String,
    pub(crate) created: u64,
    pub(crate) model_name: String,
    pub(crate) prompt_len: usize,
    pub(crate) include_usage: bool,
    pub(crate) allow_tools: bool,
    pub(crate) stop_token_ids: Vec<u32>,
    pub(crate) tokenizer: Arc<dyn Tokenizer>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) guard: ActiveCounterGuard,
}

fn tool_calls_delta_json(calls: &[(usize, ToolCallOutput)]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|(idx, tc)| {
                json!({
                    "index": idx,
                    "id": tc.id,
                    "type": tc.kind,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })
            })
            .collect(),
    )
}

/// After an SSE client drops mid-stream, signal scheduler cancellation and wait for the
/// terminal `TokenEvent::Done` so `rk:client_disconnections_total` is recorded exactly once
/// (by `rk-scheduler` if cancelled in-flight, or here if generation had already completed).
async fn drain_after_disconnect(mut stream: InferenceStream, metrics: &MetricsRegistry) {
    stream.cancel();
    let mut scheduler_recorded = false;
    while let Some(ev) = stream.recv().await {
        if let TokenEvent::Done { finish_reason, .. } = ev {
            if finish_reason == FinishReason::Cancelled {
                scheduler_recorded = true;
            }
            break;
        }
    }
    if !scheduler_recorded {
        metrics.record_disconnect();
    }
}

fn finalize_task_handoff(
    handoff: &AtomicU8,
    finish_reason: FinishReason,
    metrics: &MetricsRegistry,
) {
    if handoff
        .compare_exchange(
            STREAM_OPEN,
            STREAM_TASK_DONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
        && finish_reason != FinishReason::Cancelled
    {
        metrics.record_disconnect();
    }
}

pub(crate) fn completion_sse_response(mut stream: InferenceStream, ctx: SseContext) -> Response {
    let (tx, rx) = mpsc::channel::<String>(64);
    let cancel_flag = stream.cancel_flag();
    let handoff = Arc::new(AtomicU8::new(STREAM_OPEN));
    let handoff_task = Arc::clone(&handoff);
    let SseContext {
        req_id,
        created,
        model_name,
        prompt_len,
        include_usage,
        allow_tools: _,
        stop_token_ids,
        tokenizer,
        metrics,
        guard,
    } = ctx;
    let metrics_task = Arc::clone(&metrics);

    tokio::spawn(async move {
        let mut detok = StreamingDetokenizer::new();
        while let Some(ev) = stream.recv().await {
            match ev {
                TokenEvent::Token(id) => {
                    if stop_token_ids.contains(&id) {
                        continue;
                    }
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
                            drain_after_disconnect(stream, &metrics_task).await;
                            return;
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
                    let sent_ok = tx.send(final_chunk.to_string()).await.is_ok()
                        && tx.send("[DONE]".to_string()).await.is_ok();
                    if sent_ok {
                        finalize_task_handoff(&handoff_task, finish_reason, &metrics_task);
                    } else if finish_reason != FinishReason::Cancelled {
                        metrics_task.record_disconnect();
                    }
                    return;
                }
                TokenEvent::Error(msg) => {
                    let err_chunk = json!({"error": {"message": msg, "type": "server_error"}});
                    let _ = tx.send(err_chunk.to_string()).await;
                    let _ = handoff_task.compare_exchange(
                        STREAM_OPEN,
                        STREAM_TASK_DONE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    return;
                }
            }
        }
    });

    Sse::new(CancellableSseStream {
        rx,
        cancel_flag,
        metrics,
        handoff,
        completed: false,
        _guard: guard,
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}

pub(crate) fn chat_sse_response(mut stream: InferenceStream, ctx: SseContext) -> Response {
    let (tx, rx) = mpsc::channel::<String>(64);
    let cancel_flag = stream.cancel_flag();
    let handoff = Arc::new(AtomicU8::new(STREAM_OPEN));
    let handoff_task = Arc::clone(&handoff);
    let SseContext {
        req_id,
        created,
        model_name,
        prompt_len,
        include_usage,
        allow_tools,
        stop_token_ids,
        tokenizer,
        metrics,
        guard,
    } = ctx;
    let metrics_task = Arc::clone(&metrics);

    tokio::spawn(async move {
        let mut detok = StreamingDetokenizer::new();
        let mut think = ThinkSplitter::new();
        let mut tool_parser = StreamingToolParser::new(allow_tools);
        let mut sent_role = false;

        while let Some(ev) = stream.recv().await {
            match ev {
                TokenEvent::Token(id) => {
                    if stop_token_ids.contains(&id) {
                        continue;
                    }
                    let piece = detok.push_token(tokenizer.as_ref(), id);
                    let delta = think.push(&piece);
                    let tool_delta = if !delta.content.is_empty() {
                        tool_parser.push(&delta.content)
                    } else {
                        StreamToolDelta::default()
                    };
                    if !delta.reasoning.is_empty() || !tool_delta.is_empty() {
                        let mut delta_obj = serde_json::Map::new();
                        if !sent_role {
                            delta_obj.insert("role".to_string(), json!("assistant"));
                            sent_role = true;
                        }
                        if !delta.reasoning.is_empty() {
                            delta_obj
                                .insert("reasoning_content".to_string(), json!(delta.reasoning));
                        }
                        if !tool_delta.content.is_empty() {
                            delta_obj.insert("content".to_string(), json!(tool_delta.content));
                        }
                        if !tool_delta.tool_calls.is_empty() {
                            delta_obj.insert(
                                "tool_calls".to_string(),
                                tool_calls_delta_json(&tool_delta.tool_calls),
                            );
                        }
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}],
                        });
                        if tx.send(chunk.to_string()).await.is_err() {
                            drain_after_disconnect(stream, &metrics_task).await;
                            return;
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
                    let mut td = if !d.content.is_empty() {
                        tool_parser.push(&d.content)
                    } else {
                        StreamToolDelta::default()
                    };
                    let td2 = tool_parser.finish();
                    td.content.push_str(&td2.content);
                    td.tool_calls.extend(td2.tool_calls);
                    if !d.reasoning.is_empty() || !td.is_empty() {
                        let mut delta_obj = serde_json::Map::new();
                        if !sent_role {
                            delta_obj.insert("role".to_string(), json!("assistant"));
                            sent_role = true;
                        }
                        if !d.reasoning.is_empty() {
                            delta_obj.insert("reasoning_content".to_string(), json!(d.reasoning));
                        }
                        if !td.content.is_empty() {
                            delta_obj.insert("content".to_string(), json!(td.content));
                        }
                        if !td.tool_calls.is_empty() {
                            delta_obj.insert(
                                "tool_calls".to_string(),
                                tool_calls_delta_json(&td.tool_calls),
                            );
                        }
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}],
                        });
                        if tx.send(chunk.to_string()).await.is_err() {
                            if finish_reason != FinishReason::Cancelled {
                                metrics_task.record_disconnect();
                            }
                            return;
                        }
                    }
                    let effective_finish = if tool_parser.has_tool_calls() {
                        FinishReason::ToolCalls
                    } else {
                        finish_reason
                    };
                    let final_delta = if !sent_role {
                        json!({"role": "assistant"})
                    } else {
                        json!({})
                    };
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
                        "choices": [{"index": 0, "delta": final_delta, "finish_reason": finish_reason_str(effective_finish)}],
                        "recipe_kit": {"token_sha": token_sha, "token_sha256": token_sha256},
                    });
                    if include_usage && let Some(obj) = final_chunk.as_object_mut() {
                        obj.insert(
                            "usage".to_string(),
                            serde_json::to_value(&usage).unwrap_or(Value::Null),
                        );
                    }
                    let sent_ok = tx.send(final_chunk.to_string()).await.is_ok()
                        && tx.send("[DONE]".to_string()).await.is_ok();
                    if sent_ok {
                        finalize_task_handoff(&handoff_task, finish_reason, &metrics_task);
                    } else if finish_reason != FinishReason::Cancelled {
                        metrics_task.record_disconnect();
                    }
                    return;
                }
                TokenEvent::Error(msg) => {
                    let err_chunk = json!({"error": {"message": msg, "type": "server_error"}});
                    let _ = tx.send(err_chunk.to_string()).await;
                    let _ = handoff_task.compare_exchange(
                        STREAM_OPEN,
                        STREAM_TASK_DONE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    return;
                }
            }
        }
    });

    Sse::new(CancellableSseStream {
        rx,
        cancel_flag,
        metrics,
        handoff,
        completed: false,
        _guard: guard,
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}
