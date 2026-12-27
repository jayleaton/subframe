//! SSE frame emitter, active-request counter guard, and disconnect/stop drain helpers.

use crate::backend::{InferenceStream, TokenEvent};
use crate::types::{PromptTokensDetails, UsageInfo};
use axum::response::sse::Event;
use futures_core::Stream;
use rk_scheduler::FinishReason;
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{ThinkTags, Tokenizer};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::task::{Context, Poll};
use tokio::sync::mpsc;

pub(crate) const STREAM_OPEN: u8 = 0;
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
pub(crate) struct CancellableSseStream {
    pub(crate) rx: mpsc::Receiver<String>,
    pub(crate) cancel_flag: Arc<AtomicBool>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) handoff: Arc<AtomicU8>,
    pub(crate) completed: bool,
    pub(crate) _guard: ActiveCounterGuard,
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
    pub(crate) stop_sequences: Vec<String>,
    pub(crate) think_tags: Option<ThinkTags>,
    pub(crate) think_open_in_prompt: bool,
    pub(crate) tokenizer: Arc<dyn Tokenizer>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) guard: ActiveCounterGuard,
}

pub(crate) struct TerminalStats {
    pub(crate) finish_reason: FinishReason,
    pub(crate) token_sha: String,
    pub(crate) token_sha256: String,
    pub(crate) completion_tokens: usize,
    pub(crate) cached_tokens: usize,
}

pub(crate) struct SseEmitter {
    tx: mpsc::Sender<String>,
    handoff: Arc<AtomicU8>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    req_id: String,
    created: u64,
    model_name: String,
    prompt_len: usize,
    include_usage: bool,
}

impl SseEmitter {
    pub(crate) fn from_ctx(
        tx: mpsc::Sender<String>,
        handoff: Arc<AtomicU8>,
        metrics: Arc<MetricsRegistry>,
        ctx: &SseContext,
    ) -> Self {
        Self {
            tx,
            handoff,
            metrics,
            req_id: ctx.req_id.clone(),
            created: ctx.created,
            model_name: ctx.model_name.clone(),
            prompt_len: ctx.prompt_len,
            include_usage: ctx.include_usage,
        }
    }

    pub(crate) async fn send_completion_delta(&self, text: &str) -> bool {
        let chunk = json!({
            "id": self.req_id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": Value::Null}],
        });
        self.tx.send(chunk.to_string()).await.is_ok()
    }

    pub(crate) async fn send_chat_delta(&self, delta_obj: serde_json::Map<String, Value>) -> bool {
        let chunk = json!({
            "id": self.req_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_name,
            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}],
        });
        self.tx.send(chunk.to_string()).await.is_ok()
    }

    async fn send_final_chunk(&self, mut final_chunk: Value, stats: &TerminalStats) {
        if self.include_usage
            && let Some(obj) = final_chunk.as_object_mut()
        {
            let usage = UsageInfo {
                prompt_tokens: self.prompt_len,
                completion_tokens: stats.completion_tokens,
                total_tokens: self.prompt_len + stats.completion_tokens,
                prompt_tokens_details: PromptTokensDetails {
                    cached_tokens: stats.cached_tokens,
                },
            };
            obj.insert(
                "usage".to_string(),
                serde_json::to_value(&usage).unwrap_or(Value::Null),
            );
        }
        let sent_ok = self.tx.send(final_chunk.to_string()).await.is_ok()
            && self.tx.send("[DONE]".to_string()).await.is_ok();
        if sent_ok {
            finalize_task_handoff(&self.handoff, stats.finish_reason, &self.metrics);
        } else if stats.finish_reason != FinishReason::Cancelled {
            self.metrics.record_disconnect();
        }
    }

    pub(crate) async fn send_completion_final(&self, tail: &str, stats: TerminalStats) {
        let chunk = json!({
            "id": self.req_id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model_name,
            "choices": [{"index": 0, "text": tail, "finish_reason": finish_reason_str(stats.finish_reason)}],
            "subframe": {"token_sha": stats.token_sha, "token_sha256": stats.token_sha256},
        });
        self.send_final_chunk(chunk, &stats).await;
    }

    pub(crate) async fn send_chat_final(&self, sent_role: bool, stats: TerminalStats) {
        let final_delta = if !sent_role {
            json!({"role": "assistant"})
        } else {
            json!({})
        };
        let chunk = json!({
            "id": self.req_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_name,
            "choices": [{"index": 0, "delta": final_delta, "finish_reason": finish_reason_str(stats.finish_reason)}],
            "subframe": {"token_sha": stats.token_sha, "token_sha256": stats.token_sha256},
        });
        self.send_final_chunk(chunk, &stats).await;
    }

    pub(crate) async fn send_error(&self, msg: String) {
        let err_chunk = json!({"error": {"message": msg, "type": "server_error"}});
        let _ = self.tx.send(err_chunk.to_string()).await;
        let _ = self.handoff.compare_exchange(
            STREAM_OPEN,
            STREAM_TASK_DONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

pub(crate) async fn drain_after_disconnect(mut stream: InferenceStream, metrics: &MetricsRegistry) {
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

pub(crate) async fn drain_after_stop(mut stream: InferenceStream) -> usize {
    stream.stop();
    while let Some(ev) = stream.recv().await {
        if let TokenEvent::Done { cached_tokens, .. } = ev {
            return cached_tokens;
        }
    }
    0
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
