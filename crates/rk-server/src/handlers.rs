//! OpenAI `/v1/completions` and `/v1/chat/completions` JSON + SSE handlers.

use crate::backend::{InferenceRequest, InferenceStream, TokenEvent};
use crate::routes::{AppState, parse_json_body};
use crate::sse::{
    ActiveCounterGuard, SseContext, chat_sse_response, completion_sse_response, finish_reason_str,
};
use crate::tools::extract_tool_calls;
use crate::types::{
    ApiError, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatResponseMessage,
    CompletionChoice, CompletionRequest, CompletionResponse, PromptTokensDetails,
    RecipeKitRuntimeInfo, UsageInfo, extract_prompt_text, normalize_messages, validate_common,
};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use rk_scheduler::FinishReason;
use rk_tokenizer::{
    ChatFormatOptions, Tokenizer, TokenizerConfig, render_chat_prompt, split_think,
};
use serde_json::Value;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn resolve_request_eos_ids(
    tokenizer: &dyn Tokenizer,
    config: &TokenizerConfig,
    is_chat: bool,
) -> Vec<u32> {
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
    if is_chat && let Some(stop_tok) = config.template_kind.stop_token_str() {
        if let Some(id) = tokenizer.token_id(stop_tok) {
            push_unique(id);
        }
        if let Some(id) = config.added_token_id(stop_tok) {
            push_unique(id);
        }
    }
    ids
}

pub(crate) async fn completions_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let req: CompletionRequest = parse_json_body(&body)?;
    let meta = state.backend.metadata();
    let tokenizer = state.tokenizer();
    let logprobs_on = req
        .logprobs
        .as_ref()
        .is_some_and(|v| !v.is_null() && *v != Value::Bool(false));
    let sampling = validate_common(
        req.model.as_deref(),
        &state.config.model_name,
        meta.model_id(),
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.min_p,
        req.n,
        req.presence_penalty,
        req.frequency_penalty,
        req.top_logprobs,
        logprobs_on,
        req.seed,
        req.ignore_eos,
    )?;

    let prompt_text = extract_prompt_text(&req.prompt)?;
    let prompt_tokens = tokenizer.encode(&prompt_text);
    if prompt_tokens.is_empty() {
        return Err(ApiError::bad_request(
            "prompt must produce at least one token",
            Some("prompt"),
        ));
    }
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
    let tokenizer_config = state.tokenizer_config();
    let eos_token_ids = resolve_request_eos_ids(tokenizer.as_ref(), &tokenizer_config, false);
    let stop_token_ids = if sampling.ignore_eos {
        Vec::new()
    } else {
        eos_token_ids.clone()
    };
    let guard = ActiveCounterGuard::enter(Arc::clone(&state.metrics), false);
    let stream = state
        .backend
        .submit(InferenceRequest {
            prompt_tokens,
            max_tokens: sampling.max_tokens,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
            seed: sampling.seed,
            ignore_eos: sampling.ignore_eos,
            eos_token_ids,
        })
        .map_err(|e| {
            if e.invalid_request {
                ApiError::bad_request(e.message, None)
            } else {
                ApiError::internal(e.message)
            }
        })?;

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
                allow_tools: false,
                stop_token_ids,
                tokenizer,
                metrics: Arc::clone(&state.metrics),
                guard,
            },
        ));
    }

    let (emitted_ids, finish_reason, token_sha, token_sha256, completion_tokens, cached_tokens) =
        collect_non_stream(stream, guard).await?;
    let visible_ids: Vec<u32> = if stop_token_ids.is_empty() {
        emitted_ids
    } else {
        emitted_ids
            .into_iter()
            .filter(|id| !stop_token_ids.contains(id))
            .collect()
    };
    let text = tokenizer.decode(&visible_ids);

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
        recipe_kit: RecipeKitRuntimeInfo {
            token_sha,
            token_sha256,
        },
    })
    .into_response())
}

pub(crate) async fn chat_completions_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let req: ChatCompletionRequest = parse_json_body(&body)?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(
            "messages must be a non-empty array",
            Some("messages"),
        ));
    }
    let meta = state.backend.metadata();
    let max_tok_req = req.max_completion_tokens.or(req.max_tokens);
    let sampling = validate_common(
        req.model.as_deref(),
        &state.config.model_name,
        meta.model_id(),
        max_tok_req,
        req.temperature,
        req.top_p,
        req.min_p,
        req.n,
        req.presence_penalty,
        req.frequency_penalty,
        req.top_logprobs,
        req.logprobs.unwrap_or(false),
        req.seed,
        req.ignore_eos,
    )?;

    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool);
    let tools_json = req
        .tools
        .as_ref()
        .filter(|t| !t.is_empty())
        .and_then(|t| serde_json::to_string(t).ok());
    let tool_choice_str = req.tool_choice.as_ref().and_then(Value::as_str);
    let allow_tools = tools_json.is_some() && tool_choice_str != Some("none");
    let prompt_tools_json = allow_tools.then_some(tools_json).flatten();
    let tool_choice_required = allow_tools && tool_choice_str == Some("required");

    let tokenizer = state.tokenizer();
    let tokenizer_config = state.tokenizer_config();
    let normalized = normalize_messages(&req.messages);
    let prompt_text = render_chat_prompt(
        &normalized,
        &ChatFormatOptions {
            add_generation_prompt: true,
            enable_thinking,
            tools_json: prompt_tools_json,
            tool_choice_required,
        },
        &tokenizer_config,
    );
    let prompt_tokens = tokenizer.encode(&prompt_text);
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
    let eos_token_ids = resolve_request_eos_ids(tokenizer.as_ref(), &tokenizer_config, true);
    let stop_token_ids = if sampling.ignore_eos {
        Vec::new()
    } else {
        eos_token_ids.clone()
    };
    let guard = ActiveCounterGuard::enter(Arc::clone(&state.metrics), true);
    let stream = state
        .backend
        .submit(InferenceRequest {
            prompt_tokens,
            max_tokens: sampling.max_tokens,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
            seed: sampling.seed,
            ignore_eos: sampling.ignore_eos,
            eos_token_ids,
        })
        .map_err(|e| {
            if e.invalid_request {
                ApiError::bad_request(e.message, None)
            } else {
                ApiError::internal(e.message)
            }
        })?;

    let req_id = state.next_id("chatcmpl");
    let created = unix_now();
    let model_name = state.config.model_name.clone();

    if req.stream {
        return Ok(chat_sse_response(
            stream,
            SseContext {
                req_id,
                created,
                model_name,
                prompt_len,
                include_usage: req.stream_options.is_some_and(|s| s.include_usage),
                allow_tools,
                stop_token_ids,
                tokenizer,
                metrics: Arc::clone(&state.metrics),
                guard,
            },
        ));
    }

    let (emitted_ids, finish_reason, token_sha, token_sha256, completion_tokens, cached_tokens) =
        collect_non_stream(stream, guard).await?;
    let visible_ids: Vec<u32> = if stop_token_ids.is_empty() {
        emitted_ids
    } else {
        emitted_ids
            .into_iter()
            .filter(|id| !stop_token_ids.contains(id))
            .collect()
    };
    let raw_text = tokenizer.decode(&visible_ids);
    let (reasoning_content, visible) = split_think(&raw_text);
    let (clean_content, tool_calls) = extract_tool_calls(&visible, allow_tools);
    let effective_finish = if !tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else {
        finish_reason
    };
    let content = if clean_content.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(clean_content)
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
                reasoning_content,
                tool_calls,
            },
            finish_reason: finish_reason_str(effective_finish),
        }],
        usage: UsageInfo {
            prompt_tokens: prompt_len,
            completion_tokens,
            total_tokens: prompt_len + completion_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens },
        },
        recipe_kit: RecipeKitRuntimeInfo {
            token_sha,
            token_sha256,
        },
    })
    .into_response())
}

type CollectedStream = (Vec<u32>, FinishReason, String, String, usize, usize);

async fn collect_non_stream(
    mut stream: InferenceStream,
    guard: ActiveCounterGuard,
) -> Result<CollectedStream, ApiError> {
    let mut emitted_ids = Vec::new();
    let mut final_info = None;
    while let Some(ev) = stream.recv().await {
        match ev {
            TokenEvent::Token(id) => emitted_ids.push(id),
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
    Ok((
        emitted_ids,
        finish_reason,
        token_sha,
        token_sha256,
        completion_tokens,
        cached_tokens,
    ))
}
