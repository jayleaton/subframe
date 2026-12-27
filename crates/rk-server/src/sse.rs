//! Coalesced step-level SSE streaming adapters for `/v1/completions` and `/v1/chat/completions`.

pub(crate) use crate::sse_emit::{ActiveCounterGuard, SseContext, finish_reason_str};

use crate::backend::{CoalescedEvent, InferenceStream};
use crate::sse_emit::{
    CancellableSseStream, STREAM_OPEN, SseEmitter, TerminalStats, drain_after_disconnect,
    drain_after_stop,
};
use crate::stop::StopStringMatcher;
use crate::tools::{StreamToolDelta, StreamingToolParser, TokenHasher, ToolCallOutput};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use rk_scheduler::FinishReason;
use rk_tokenizer::{StreamingDetokenizer, ThinkSplitter, Tokenizer};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicU8;
use tokio::sync::mpsc;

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

/// Stateful batch decoder collapsing one speculative step's tokens into a single safe text chunk.
struct CoalescedDecoder {
    tokenizer: Arc<dyn Tokenizer>,
    stop_token_ids: Vec<u32>,
    detok: StreamingDetokenizer,
    stop_matcher: StopStringMatcher,
    hasher: TokenHasher,
    matched_tokens: usize,
}

impl CoalescedDecoder {
    fn new(
        tokenizer: Arc<dyn Tokenizer>,
        stop_token_ids: Vec<u32>,
        stop_sequences: Vec<String>,
    ) -> Self {
        Self {
            tokenizer,
            stop_token_ids,
            detok: StreamingDetokenizer::new(),
            stop_matcher: StopStringMatcher::new(stop_sequences),
            hasher: TokenHasher::new(),
            matched_tokens: 0,
        }
    }

    fn decode_batch(&mut self, token_batch: &[u32], out_text: &mut String) -> bool {
        out_text.clear();
        for &id in token_batch {
            self.matched_tokens += 1;
            self.hasher.push_token(id);
            if self.stop_token_ids.contains(&id) {
                continue;
            }
            let piece = self.detok.push_token(self.tokenizer.as_ref(), id);
            let (safe, hit) = self.stop_matcher.push(&piece);
            out_text.push_str(&safe);
            if hit {
                return true;
            }
        }
        false
    }

    fn finish_tail(&mut self) -> String {
        let tail = self.detok.finish();
        let (mut out_tail, hit) = self.stop_matcher.push(&tail);
        if !hit {
            out_tail.push_str(&self.stop_matcher.finish());
        }
        out_tail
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
        let mut dec = CoalescedDecoder::new(tokenizer, stop_token_ids, stop_sequences);
        let mut token_batch = Vec::with_capacity(16);
        let mut chunk_text = String::new();

        while let Some(ev) = stream.recv_coalesced(&mut token_batch).await {
            match ev {
                CoalescedEvent::Tokens => {
                    let hit = dec.decode_batch(&token_batch, &mut chunk_text);
                    if !chunk_text.is_empty() && !emitter.send_completion_delta(&chunk_text).await {
                        drain_after_disconnect(stream, &emitter.metrics).await;
                        return;
                    }
                    if hit {
                        let cached_tokens = drain_after_stop(stream).await;
                        let digest = dec.hasher.digest();
                        emitter
                            .send_completion_final(
                                "",
                                TerminalStats {
                                    finish_reason: FinishReason::Stop,
                                    token_sha: digest.hex12(),
                                    token_sha256: digest.hex64(),
                                    completion_tokens: dec.matched_tokens,
                                    cached_tokens,
                                },
                            )
                            .await;
                        return;
                    }
                }
                CoalescedEvent::Done {
                    finish_reason,
                    token_sha,
                    token_sha256,
                    completion_tokens,
                    cached_tokens,
                } => {
                    let out_tail = dec.finish_tail();
                    let effective_finish = if dec.stop_matcher.is_matched() {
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
                CoalescedEvent::Error(msg) => {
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
        let mut dec = CoalescedDecoder::new(tokenizer, stop_token_ids, stop_sequences);
        let mut think = ThinkSplitter::from_option_in_think(think_tags, think_open_in_prompt);
        let mut tool_parser = StreamingToolParser::new(allow_tools);
        let mut sent_role = false;
        let mut token_batch = Vec::with_capacity(16);
        let mut chunk_text = String::new();

        while let Some(ev) = stream.recv_coalesced(&mut token_batch).await {
            match ev {
                CoalescedEvent::Tokens => {
                    let hit = dec.decode_batch(&token_batch, &mut chunk_text);
                    if let Some(delta_obj) = process_chat_piece(
                        &chunk_text,
                        hit,
                        &mut think,
                        &mut tool_parser,
                        &mut sent_role,
                    ) && !emitter.send_chat_delta(delta_obj).await
                    {
                        drain_after_disconnect(stream, &emitter.metrics).await;
                        return;
                    }
                    if hit {
                        let cached_tokens = drain_after_stop(stream).await;
                        let digest = dec.hasher.digest();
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
                                    completion_tokens: dec.matched_tokens,
                                    cached_tokens,
                                },
                            )
                            .await;
                        return;
                    }
                }
                CoalescedEvent::Done {
                    finish_reason,
                    token_sha,
                    token_sha256,
                    completion_tokens,
                    cached_tokens,
                } => {
                    let safe = dec.finish_tail();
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
                    } else if dec.stop_matcher.is_matched() {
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
                CoalescedEvent::Error(msg) => {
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
