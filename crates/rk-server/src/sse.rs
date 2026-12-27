//! SSE streaming adapters and active-request / client-disconnect accounting.

use crate::backend::{InferenceStream, TokenEvent};
use crate::stop::StopStringMatcher;
use crate::tools::{StreamToolDelta, StreamingToolParser, TokenHasher, ToolCallOutput};
use crate::types::{PromptTokensDetails, UsageInfo};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use rk_scheduler::FinishReason;
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{StreamingDetokenizer, ThinkSplitter, ThinkTags, Tokenizer};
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

struct SseEmitter {
    tx: mpsc::Sender<String>,
    handoff: Arc<AtomicU8>,
    metrics: Arc<MetricsRegistry>,
    req_id: String,
    created: u64,
    model_name: String,
    prompt_len: usize,
    include_usage: bool,
}

impl SseEmitter {
    fn from_ctx(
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

    async fn send_completion_delta(&self, text: &str) -> bool {
        let chunk = json!({
            "id": self.req_id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": Value::Null}],
        });
        self.tx.send(chunk.to_string()).await.is_ok()
    }

    async fn send_chat_delta(&self, delta_obj: serde_json::Map<String, Value>) -> bool {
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

    async fn send_completion_final(&self, tail: &str, stats: TerminalStats) {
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

    async fn send_chat_final(&self, sent_role: bool, stats: TerminalStats) {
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

    async fn send_error(&self, msg: String) {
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

struct TerminalStats {
    finish_reason: FinishReason,
    token_sha: String,
    token_sha256: String,
    completion_tokens: usize,
    cached_tokens: usize,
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

fn process_chat_piece(
    piece: &str,
    flush: bool,
    think: &mut ThinkSplitter,
    tool_parser: &mut StreamingToolParser,
    sent_role: &mut bool,
) -> Option<serde_json::Map<String, Value>> {
    let mut d = think.push(piece);
    if flush {
        let d2 = think.finish();
        d.reasoning.push_str(&d2.reasoning);
        d.content.push_str(&d2.content);
    }
    let mut td = if !d.content.is_empty() {
        tool_parser.push(&d.content)
    } else {
        StreamToolDelta::default()
    };
    if flush {
        let td2 = tool_parser.finish();
        td.content.push_str(&td2.content);
        td.tool_calls.extend(td2.tool_calls);
    }
    if d.reasoning.is_empty() && td.is_empty() {
        return None;
    }
    let mut delta_obj = serde_json::Map::new();
    if !*sent_role {
        delta_obj.insert("role".to_string(), json!("assistant"));
        *sent_role = true;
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
    Some(delta_obj)
}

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

async fn drain_after_stop(mut stream: InferenceStream) -> usize {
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

pub(crate) fn completion_sse_response(mut stream: InferenceStream, ctx: SseContext) -> Response {
    let (tx, rx) = mpsc::channel::<String>(64);
    let cancel_flag = stream.cancel_flag();
    let handoff = Arc::new(AtomicU8::new(STREAM_OPEN));
    let emitter = SseEmitter::from_ctx(tx, Arc::clone(&handoff), Arc::clone(&ctx.metrics), &ctx);
    let SseContext {
        stop_token_ids,
        stop_sequences,
        tokenizer,
        metrics,
        guard,
        ..
    } = ctx;

    tokio::spawn(async move {
        let mut detok = StreamingDetokenizer::new();
        let mut stop_matcher = StopStringMatcher::new(stop_sequences);
        let mut hasher = TokenHasher::new();
        let mut matched_tokens = 0usize;

        while let Some(ev) = stream.recv().await {
            match ev {
                TokenEvent::Token(id) => {
                    matched_tokens += 1;
                    hasher.push_token(id);
                    if stop_token_ids.contains(&id) {
                        continue;
                    }
                    let piece = detok.push_token(tokenizer.as_ref(), id);
                    let (text, hit) = stop_matcher.push(&piece);
                    if !text.is_empty() && !emitter.send_completion_delta(&text).await {
                        drain_after_disconnect(stream, &emitter.metrics).await;
                        return;
                    }
                    if hit {
                        let cached_tokens = drain_after_stop(stream).await;
                        let digest = hasher.digest();
                        emitter
                            .send_completion_final(
                                "",
                                TerminalStats {
                                    finish_reason: FinishReason::Stop,
                                    token_sha: digest.hex12(),
                                    token_sha256: digest.hex64(),
                                    completion_tokens: matched_tokens,
                                    cached_tokens,
                                },
                            )
                            .await;
                        return;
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
                    let (mut out_tail, hit) = stop_matcher.push(&tail);
                    if !hit {
                        out_tail.push_str(&stop_matcher.finish());
                    }
                    let effective_finish = if stop_matcher.is_matched() {
                        FinishReason::Stop
                    } else {
                        finish_reason
                    };
                    emitter
                        .send_completion_final(
                            &out_tail,
                            TerminalStats {
                                finish_reason: effective_finish,
                                token_sha,
                                token_sha256,
                                completion_tokens,
                                cached_tokens,
                            },
                        )
                        .await;
                    return;
                }
                TokenEvent::Error(msg) => {
                    emitter.send_error(msg).await;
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
    let emitter = SseEmitter::from_ctx(tx, Arc::clone(&handoff), Arc::clone(&ctx.metrics), &ctx);
    let SseContext {
        allow_tools,
        stop_token_ids,
        stop_sequences,
        think_tags,
        think_open_in_prompt,
        tokenizer,
        metrics,
        guard,
        ..
    } = ctx;

    tokio::spawn(async move {
        let mut detok = StreamingDetokenizer::new();
        let mut stop_matcher = StopStringMatcher::new(stop_sequences);
        let mut think = ThinkSplitter::from_option_in_think(think_tags, think_open_in_prompt);
        let mut tool_parser = StreamingToolParser::new(allow_tools);
        let mut hasher = TokenHasher::new();
        let mut matched_tokens = 0usize;
        let mut sent_role = false;

        while let Some(ev) = stream.recv().await {
            match ev {
                TokenEvent::Token(id) => {
                    matched_tokens += 1;
                    hasher.push_token(id);
                    if stop_token_ids.contains(&id) {
                        continue;
                    }
                    let piece = detok.push_token(tokenizer.as_ref(), id);
                    let (safe, hit) = stop_matcher.push(&piece);
                    if let Some(delta_obj) =
                        process_chat_piece(&safe, hit, &mut think, &mut tool_parser, &mut sent_role)
                        && !emitter.send_chat_delta(delta_obj).await
                    {
                        drain_after_disconnect(stream, &emitter.metrics).await;
                        return;
                    }
                    if hit {
                        let cached_tokens = drain_after_stop(stream).await;
                        let digest = hasher.digest();
                        let effective_finish = if tool_parser.has_tool_calls() {
                            FinishReason::ToolCalls
                        } else {
                            FinishReason::Stop
                        };
                        emitter
                            .send_chat_final(
                                sent_role,
                                TerminalStats {
                                    finish_reason: effective_finish,
                                    token_sha: digest.hex12(),
                                    token_sha256: digest.hex64(),
                                    completion_tokens: matched_tokens,
                                    cached_tokens,
                                },
                            )
                            .await;
                        return;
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
                    let (mut safe, hit) = stop_matcher.push(&tail);
                    if !hit {
                        safe.push_str(&stop_matcher.finish());
                    }
                    if let Some(delta_obj) = process_chat_piece(
                        &safe,
                        true,
                        &mut think,
                        &mut tool_parser,
                        &mut sent_role,
                    ) && !emitter.send_chat_delta(delta_obj).await
                    {
                        if finish_reason != FinishReason::Cancelled {
                            emitter.metrics.record_disconnect();
                        }
                        return;
                    }
                    let effective_finish = if tool_parser.has_tool_calls() {
                        FinishReason::ToolCalls
                    } else if stop_matcher.is_matched() {
                        FinishReason::Stop
                    } else {
                        finish_reason
                    };
                    emitter
                        .send_chat_final(
                            sent_role,
                            TerminalStats {
                                finish_reason: effective_finish,
                                token_sha,
                                token_sha256,
                                completion_tokens,
                                cached_tokens,
                            },
                        )
                        .await;
                    return;
                }
                TokenEvent::Error(msg) => {
                    emitter.send_error(msg).await;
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
