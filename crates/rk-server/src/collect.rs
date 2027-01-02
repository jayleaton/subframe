//! Non-streaming response collection for JSON chat/completion responses.

use crate::backend::{InferenceStream, TokenEvent};
use crate::sse::ActiveCounterGuard;
use crate::stop::StopStringMatcher;
use crate::tools::TokenHasher;
use crate::types::ApiError;
use rk_scheduler::FinishReason;
use rk_tokenizer::{StreamingDetokenizer, Tokenizer};

pub(crate) type CollectedStream = (String, FinishReason, String, String, usize, usize);

pub(crate) async fn collect_non_stream(
    mut stream: InferenceStream,
    guard: ActiveCounterGuard,
    tokenizer: &dyn Tokenizer,
    stop_token_ids: &[u32],
    stop_sequences: Vec<String>,
) -> Result<CollectedStream, ApiError> {
    let mut stop_matcher = StopStringMatcher::new(stop_sequences);
    let mut detok = StreamingDetokenizer::new();
    let mut hasher = TokenHasher::new();
    let mut emitted_ids = Vec::new();
    let mut out_text = String::new();
    let mut matched_tokens = 0usize;
    let mut final_info = None;

    while let Some(ev) = stream.recv().await {
        match ev {
            TokenEvent::Token(id) => {
                if stop_matcher.is_active() {
                    matched_tokens += 1;
                    hasher.push_token(id);
                    if stop_token_ids.contains(&id) {
                        continue;
                    }
                    let piece = detok.push_token(tokenizer, id);
                    let (safe, hit) = stop_matcher.push(&piece);
                    out_text.push_str(&safe);
                    if hit {
                        stream.stop();
                        let mut cached_tokens = 0;
                        while let Some(tail_ev) = stream.recv().await {
                            if let TokenEvent::Done {
                                cached_tokens: c, ..
                            } = tail_ev
                            {
                                cached_tokens = c;
                                break;
                            }
                        }
                        let digest = hasher.digest();
                        drop(guard);
                        return Ok((
                            out_text,
                            FinishReason::Stop,
                            digest.hex12(),
                            digest.hex64(),
                            matched_tokens,
                            cached_tokens,
                        ));
                    }
                } else {
                    emitted_ids.push(id);
                }
            }
            TokenEvent::Done {
                finish_reason,
                token_sha,
                token_sha256,
                completion_tokens,
                cached_tokens,
            } => {
                final_info = Some((
                    finish_reason,
                    token_sha,
                    token_sha256,
                    completion_tokens,
                    cached_tokens,
                ));
                break;
            }
            TokenEvent::Error(msg) => return Err(ApiError::internal(msg)),
        }
    }
    drop(guard);
    let (finish_reason, token_sha, token_sha256, completion_tokens, cached_tokens) =
        final_info.ok_or_else(|| ApiError::internal("backend stream closed unexpectedly"))?;

    let (text, effective_finish) = if stop_matcher.is_active() {
        let tail = detok.finish();
        let (safe, hit) = stop_matcher.push(&tail);
        out_text.push_str(&safe);
        if !hit {
            out_text.push_str(&stop_matcher.finish());
        }
        let reason = if stop_matcher.is_matched() {
            FinishReason::Stop
        } else {
            finish_reason
        };
        (out_text, reason)
    } else {
        let visible_ids: Vec<u32> = if stop_token_ids.is_empty() {
            emitted_ids
        } else {
            emitted_ids
                .into_iter()
                .filter(|id| !stop_token_ids.contains(id))
                .collect()
        };
        (tokenizer.decode(&visible_ids), finish_reason)
    };

    Ok((
        text,
        effective_finish,
        token_sha,
        token_sha256,
        completion_tokens,
        cached_tokens,
    ))
}
