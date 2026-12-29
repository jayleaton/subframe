//! OpenAI `/v1/completions` and `/v1/chat/completions` JSON + SSE handlers.

use crate::backend::{InferenceRequest, InferenceStream, TokenEvent};
use crate::codec::OutputParseConfig;
use crate::routes::{AppState, parse_json_body, require_json_content_type};
use crate::sse::{
    ActiveCounterGuard, SseContext, chat_sse_response, completion_sse_response, finish_reason_str,
};
use crate::stop::StopStringMatcher;
use crate::tools::TokenHasher;
use crate::types::{
    ApiError, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatResponseMessage,
    CompletionChoice, CompletionRequest, CompletionResponse, PromptTokensDetails,
    SubframeRuntimeInfo, UsageInfo, extract_prompt_text, normalize_messages,
    parse_chat_template_kwargs, parse_stop_sequences, validate_common, validate_unsupported_params,
};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use rk_scheduler::FinishReason;
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{ChatFormatOptions, StreamingDetokenizer, Tokenizer, TokenizerConfig};
use serde_json::Value;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// RAII guard tracking an HTTP request currently parsing/tokenizing before engine submission.
struct IngressPreparingGuard {
    metrics: Option<Arc<MetricsRegistry>>,
}

impl IngressPreparingGuard {
    fn enter(metrics: Arc<MetricsRegistry>) -> Self {
        metrics.load.inc_ingress_preparing();
        Self {
            metrics: Some(metrics),
        }
    }

    fn finish(mut self) {
        if let Some(m) = self.metrics.take() {
            m.load.dec_ingress_preparing();
        }
    }
}

impl Drop for IngressPreparingGuard {
    fn drop(&mut self) {
        if let Some(m) = self.metrics.take() {
            m.load.dec_ingress_preparing();
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn resolve_request_eos_ids(tokenizer: &dyn Tokenizer, config: &TokenizerConfig) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut push_unique = |id: u32| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };
    for id in tokenizer.eos_token_ids() {
        push_unique(id);
    }
    for &id in &config.eos_token_ids {
        push_unique(id);
    }
    if let Some(eos) = config.eos_token.as_deref() {
        if let Some(id) = tokenizer.token_id(eos) {
            push_unique(id);
        }
        if let Some(id) = config.added_token_id(eos) {
            push_unique(id);
        }
    }
    ids
}

fn maybe_prepend_bos(
    prompt_tokens: &mut Vec<u32>,
    tokenizer: &dyn Tokenizer,
    tokenizer_config: &TokenizerConfig,
) {
    if (tokenizer_config.add_bos_token || tokenizer.add_bos_token())
        && let Some(bos_id) = tokenizer.bos_token_id().or(tokenizer_config.bos_token_id)
        && prompt_tokens.first().copied() != Some(bos_id)
    {
        prompt_tokens.insert(0, bos_id);
    }
}

pub(crate) async fn completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let ingress_guard = IngressPreparingGuard::enter(Arc::clone(&state.metrics));
    require_json_content_type(&headers)?;
    let req: CompletionRequest = parse_json_body(&body)?;
    let snap = state.snapshot();
    let meta = state.backend.metadata();
    let tokenizer = Arc::clone(&snap.tokenizer);
    let tokenizer_config = Arc::clone(&snap.tokenizer_config);
    let logprobs_on = req
        .logprobs
        .as_ref()
        .is_some_and(|v| !v.is_null() && *v != Value::Bool(false));
    let mut sampling = validate_common(
        req.model.as_deref(),
        &state.config.model_name,
        meta.model_id(),
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.min_p,
        req.top_k.as_ref(),
        req.n,
        req.presence_penalty,
        req.frequency_penalty,
        req.top_logprobs,
        logprobs_on,
        req.seed,
        req.ignore_eos,
    )?;
    if sampling.temperature > 0.0 {
        if req.top_p.is_none()
            && let Some(tp) = tokenizer_config.default_top_p
        {
            sampling.top_p = tp;
        }
        if req.min_p.is_none()
            && let Some(mp) = tokenizer_config.default_min_p
        {
            sampling.min_p = mp;
        }
        if req.top_k.is_none()
            && let Some(tk) = tokenizer_config.default_top_k
        {
            sampling.top_k = Some(tk);
        }
    }
    validate_unsupported_params(
        req.repetition_penalty.as_ref(),
        req.logit_bias.as_ref(),
        None,
        None,
        false,
        None,
    )?;
    let stop_sequences = parse_stop_sequences(req.stop.as_ref())?;

    let prompt_text = extract_prompt_text(&req.prompt)?;
    let mut prompt_tokens = tokenizer.encode(&prompt_text);
    if prompt_tokens.is_empty() {
        return Err(ApiError::bad_request(
            "prompt must produce at least one token",
            Some("prompt"),
        ));
    }
    maybe_prepend_bos(&mut prompt_tokens, tokenizer.as_ref(), &tokenizer_config);
    let max_ctx = state
        .config
        .scheduler
        .max_context_tokens
        .min(meta.model.max_seq_len as usize);
    if prompt_tokens.len() + sampling.max_tokens as usize > max_ctx {
        return Err(ApiError::bad_request(
            format!("This server's maximum context length is {max_ctx} tokens"),
            Some("max_tokens"),
        ));
    }

    let prompt_len = prompt_tokens.len();
    let eos_token_ids = resolve_request_eos_ids(tokenizer.as_ref(), &tokenizer_config);
    let stop_token_ids = if sampling.ignore_eos {
        Vec::new()
    } else {
        eos_token_ids.clone()
    };
    let guard = ActiveCounterGuard::enter(Arc::clone(&state.metrics), false);
    let submit_rx = state.backend.submit_async(InferenceRequest {
        prompt_tokens,
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        min_p: sampling.min_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        ignore_eos: sampling.ignore_eos,
        eos_token_ids,
        expected_generation: Some(snap.generation),
    });
    ingress_guard.finish();
    let stream = submit_rx
        .await
        .map_err(|_| ApiError::service_unavailable("engine submission cancelled"))?
        .map_err(ApiError::from_backend)?;

    let req_id = state.next_id("cmpl");
    let created = unix_now();
    let model_name = state.config.model_name.clone();

    if req.stream {
        return Ok(completion_sse_response(
            stream,
            SseContext {
                req_id,
                created,
                model_name,
                prompt_len,
                include_usage: req.stream_options.is_some_and(|s| s.include_usage),
                stop_token_ids,
                stop_sequences,
                output_codec_stream: None,
                tokenizer,
                metrics: Arc::clone(&state.metrics),
                guard,
            },
        ));
    }

    let (text, finish_reason, token_sha, token_sha256, completion_tokens, cached_tokens) =
        collect_non_stream(
            stream,
            guard,
            tokenizer.as_ref(),
            &stop_token_ids,
            stop_sequences,
        )
        .await?;

    Ok(Json(CompletionResponse {
        id: req_id,
        object: "text_completion",
        created,
        model: model_name,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason: finish_reason_str(finish_reason),
        }],
        usage: UsageInfo {
            prompt_tokens: prompt_len,
            completion_tokens,
            total_tokens: prompt_len + completion_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens },
        },
        subframe: SubframeRuntimeInfo {
            token_sha,
            token_sha256,
        },
    })
    .into_response())
}

pub(crate) async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let ingress_guard = IngressPreparingGuard::enter(Arc::clone(&state.metrics));
    require_json_content_type(&headers)?;
    let req: ChatCompletionRequest = parse_json_body(&body)?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(
            "messages must be a non-empty array",
            Some("messages"),
        ));
    }
    let snap = state.snapshot();
    let meta = state.backend.metadata();
    let tokenizer = Arc::clone(&snap.tokenizer);
    let tokenizer_config = Arc::clone(&snap.tokenizer_config);
    let max_tok_req = req.max_completion_tokens.or(req.max_tokens);
    let mut sampling = validate_common(
        req.model.as_deref(),
        &state.config.model_name,
        meta.model_id(),
        max_tok_req,
        req.temperature,
        req.top_p,
        req.min_p,
        req.top_k.as_ref(),
        req.n,
        req.presence_penalty,
        req.frequency_penalty,
        req.top_logprobs,
        req.logprobs.unwrap_or(false),
        req.seed,
        req.ignore_eos,
    )?;
    if sampling.temperature > 0.0 {
        if req.top_p.is_none()
            && let Some(tp) = tokenizer_config.default_top_p
        {
            sampling.top_p = tp;
        }
        if req.min_p.is_none()
            && let Some(mp) = tokenizer_config.default_min_p
        {
            sampling.min_p = mp;
        }
        if req.top_k.is_none()
            && let Some(tk) = tokenizer_config.default_top_k
        {
            sampling.top_k = Some(tk);
        }
    }
    let tools = req.tools.filter(|t| !t.is_empty());
    validate_unsupported_params(
        req.repetition_penalty.as_ref(),
        req.logit_bias.as_ref(),
        req.response_format.as_ref(),
        req.tool_choice.as_ref(),
        tools.is_some(),
        req.parallel_tool_calls,
    )?;
    let stop_sequences = parse_stop_sequences(req.stop.as_ref())?;
    let chat_template_kwargs = parse_chat_template_kwargs(req.chat_template_kwargs.as_ref())?;

    let enable_thinking = chat_template_kwargs
        .as_ref()
        .and_then(|m| m.get("enable_thinking"))
        .and_then(Value::as_bool);
    let tool_choice_str = req.tool_choice.as_ref().and_then(Value::as_str);
    let allow_tools = tools.is_some() && tool_choice_str != Some("none");
    let prompt_tools = allow_tools.then_some(tools).flatten();

    let think_tags = state.effective_think_tags_for(&tokenizer_config);
    let prompt_formatter = state.prompt_formatter();
    let output_codec = state.output_codec();
    let normalized = normalize_messages(&req.messages)?;
    let prompt_text = prompt_formatter
        .format_chat(
            &normalized,
            &ChatFormatOptions {
                add_generation_prompt: true,
                enable_thinking,
                tools: prompt_tools,
                chat_template_kwargs,
            },
            &tokenizer_config,
        )
        .map_err(|err| ApiError::bad_request(err.to_string(), Some("chat_template")))?;
    let mut prompt_tokens = tokenizer.encode(&prompt_text);
    maybe_prepend_bos(&mut prompt_tokens, tokenizer.as_ref(), &tokenizer_config);
    let max_ctx = state
        .config
        .scheduler
        .max_context_tokens
        .min(meta.model.max_seq_len as usize);
    if prompt_tokens.len() + sampling.max_tokens as usize > max_ctx {
        return Err(ApiError::bad_request(
            format!("This server's maximum context length is {max_ctx} tokens"),
            Some("max_tokens"),
        ));
    }

    let prompt_len = prompt_tokens.len();
    let eos_token_ids = resolve_request_eos_ids(tokenizer.as_ref(), &tokenizer_config);
    let stop_token_ids = if sampling.ignore_eos {
        Vec::new()
    } else {
        eos_token_ids.clone()
    };
    let guard = ActiveCounterGuard::enter(Arc::clone(&state.metrics), true);
    let submit_rx = state.backend.submit_async(InferenceRequest {
        prompt_tokens,
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        min_p: sampling.min_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        ignore_eos: sampling.ignore_eos,
        eos_token_ids,
        expected_generation: Some(snap.generation),
    });
    ingress_guard.finish();
    let stream = submit_rx
        .await
        .map_err(|_| ApiError::service_unavailable("engine submission cancelled"))?
        .map_err(ApiError::from_backend)?;

    let req_id = state.next_id("chatcmpl");
    let created = unix_now();
    let model_name = state.config.model_name.clone();

    let parse_cfg = OutputParseConfig {
        allow_tools,
        think_tags: think_tags.as_ref(),
        prompt_text: &prompt_text,
    };

    if req.stream {
        let codec_stream = output_codec.new_stream(&parse_cfg);
        return Ok(chat_sse_response(
            stream,
            SseContext {
                req_id,
                created,
                model_name,
                prompt_len,
                include_usage: req.stream_options.is_some_and(|s| s.include_usage),
                stop_token_ids,
                stop_sequences,
                output_codec_stream: Some(codec_stream),
                tokenizer,
                metrics: Arc::clone(&state.metrics),
                guard,
            },
        ));
    }

    let (raw_text, finish_reason, token_sha, token_sha256, completion_tokens, cached_tokens) =
        collect_non_stream(
            stream,
            guard,
            tokenizer.as_ref(),
            &stop_token_ids,
            stop_sequences,
        )
        .await?;
    let parsed = output_codec.parse_buffered(&raw_text, &parse_cfg);
    let effective_finish = if !parsed.tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else {
        finish_reason
    };
    let content = if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
        None
    } else {
        Some(parsed.content)
    };

    Ok(Json(ChatCompletionResponse {
        id: req_id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant",
                content,
                reasoning_content: parsed.reasoning_content,
                tool_calls: parsed.tool_calls,
            },
            finish_reason: finish_reason_str(effective_finish),
        }],
        usage: UsageInfo {
            prompt_tokens: prompt_len,
            completion_tokens,
            total_tokens: prompt_len + completion_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens },
        },
        subframe: SubframeRuntimeInfo {
            token_sha,
            token_sha256,
        },
    })
    .into_response())
}

type CollectedStream = (String, FinishReason, String, String, usize, usize);

async fn collect_non_stream(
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
