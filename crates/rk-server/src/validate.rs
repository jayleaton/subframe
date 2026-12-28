//! Strict fail-closed validation and normalization for OpenAI HTTP request payloads.

use crate::types::{ApiError, IncomingChatMessage, ValidatedSampling};
use rk_tokenizer::ChatMessage;
use serde_json::{Map, Value};

/// Maximum number of `stop` sequences accepted per OpenAI request.
const MAX_STOP_SEQUENCES: usize = 4;

/// Validate common OpenAI request fields and return normalized sampling config.
#[allow(clippy::too_many_arguments)]
pub fn validate_common(
    requested_model: Option<&str>,
    served_model: &str,
    core_model_id: &str,
    max_tokens_opt: Option<i64>,
    temperature_opt: Option<f32>,
    top_p_opt: Option<f32>,
    min_p_opt: Option<f32>,
    top_k_opt: Option<&Value>,
    n_opt: Option<i64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    top_logprobs: Option<i64>,
    logprobs_enabled: bool,
    seed: Option<u64>,
    ignore_eos: bool,
) -> Result<ValidatedSampling, ApiError> {
    if let Some(m) = requested_model
        && !m.is_empty()
        && m != served_model
        && m != core_model_id
        && m != "default"
    {
        return Err(ApiError::bad_request(
            format!("unknown model `{m}` (served model is `{served_model}`)"),
            Some("model"),
        ));
    }
    if let Some(n) = n_opt
        && n != 1
    {
        return Err(ApiError::bad_request(
            "n must be 1; multiple choices are not supported",
            Some("n"),
        ));
    }
    if top_logprobs.is_some() && !logprobs_enabled {
        return Err(ApiError::bad_request(
            "top_logprobs requires logprobs: true",
            Some("top_logprobs"),
        ));
    }
    if logprobs_enabled {
        return Err(ApiError::bad_request(
            "logprobs are not yet supported",
            Some("logprobs"),
        ));
    }
    if let Some(p) = presence_penalty {
        if !p.is_finite() || !(-2.0..=2.0).contains(&p) {
            return Err(ApiError::bad_request(
                "presence_penalty must be between -2 and 2",
                Some("presence_penalty"),
            ));
        }
        if p != 0.0 {
            return Err(ApiError::bad_request(
                "non-zero presence_penalty is not yet supported",
                Some("presence_penalty"),
            ));
        }
    }
    if let Some(p) = frequency_penalty {
        if !p.is_finite() || !(-2.0..=2.0).contains(&p) {
            return Err(ApiError::bad_request(
                "frequency_penalty must be between -2 and 2",
                Some("frequency_penalty"),
            ));
        }
        if p != 0.0 {
            return Err(ApiError::bad_request(
                "non-zero frequency_penalty is not yet supported",
                Some("frequency_penalty"),
            ));
        }
    }
    let max_tokens = match max_tokens_opt {
        None => 256u32,
        Some(v) if v <= 0 => {
            return Err(ApiError::bad_request(
                "max_tokens must be a positive integer",
                Some("max_tokens"),
            ));
        }
        Some(v) => u32::try_from(v).map_err(|_| {
            ApiError::bad_request("max_tokens exceeds u32 range", Some("max_tokens"))
        })?,
    };
    let temperature = temperature_opt.unwrap_or(0.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(ApiError::bad_request(
            "temperature must be finite and >= 0",
            Some("temperature"),
        ));
    }
    let top_p = top_p_opt.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(ApiError::bad_request(
            "top_p must be in (0, 1]",
            Some("top_p"),
        ));
    }
    let min_p = min_p_opt.unwrap_or(0.0);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(ApiError::bad_request(
            "min_p must be in [0, 1]",
            Some("min_p"),
        ));
    }
    let top_k = parse_top_k(top_k_opt)?;
    Ok(ValidatedSampling {
        max_tokens,
        temperature,
        top_p,
        min_p,
        top_k,
        seed,
        ignore_eos,
    })
}

/// Parse and validate optional `top_k` sampling cutoff (`0` or `null` means default/unrestricted).
pub fn parse_top_k(top_k: Option<&Value>) -> Result<Option<u32>, ApiError> {
    let Some(val) = top_k else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::Number(n) => {
            let Some(v) = n.as_i64() else {
                return Err(ApiError::bad_request(
                    "top_k must be a non-negative integer",
                    Some("top_k"),
                ));
            };
            if v < 0 {
                return Err(ApiError::bad_request(
                    "top_k must be a non-negative integer",
                    Some("top_k"),
                ));
            }
            if v == 0 {
                return Ok(None);
            }
            u32::try_from(v)
                .map(Some)
                .map_err(|_| ApiError::bad_request("top_k exceeds u32 range", Some("top_k")))
        }
        _ => Err(ApiError::bad_request(
            "top_k must be a non-negative integer",
            Some("top_k"),
        )),
    }
}

/// Fail closed with HTTP 400 on unsupported OpenAI/serving request parameters.
pub fn validate_unsupported_params(
    repetition_penalty: Option<&Value>,
    logit_bias: Option<&Value>,
    response_format: Option<&Value>,
    tool_choice: Option<&Value>,
    has_tools: bool,
    parallel_tool_calls: Option<bool>,
) -> Result<(), ApiError> {
    if repetition_penalty.is_some_and(|v| !v.is_null()) {
        return Err(ApiError::bad_request(
            "repetition_penalty is not supported",
            Some("repetition_penalty"),
        ));
    }
    if logit_bias.is_some_and(|v| !v.is_null()) {
        return Err(ApiError::bad_request(
            "logit_bias is not supported",
            Some("logit_bias"),
        ));
    }
    if let Some(rf) = response_format
        && !rf.is_null()
    {
        let kind = rf.get("type").and_then(Value::as_str);
        if kind != Some("text") {
            let label = kind.unwrap_or("invalid");
            return Err(ApiError::bad_request(
                format!(
                    "response_format `{label}` is not supported; only `{{\"type\": \"text\"}}` is supported"
                ),
                Some("response_format"),
            ));
        }
    }
    if let Some(tc) = tool_choice
        && !tc.is_null()
    {
        match tc.as_str() {
            Some("auto" | "none") => {}
            Some("required") => {
                if !has_tools {
                    return Err(ApiError::bad_request(
                        "tool_choice=\"required\" requires a non-empty `tools` list",
                        Some("tool_choice"),
                    ));
                }
            }
            _ => {
                return Err(ApiError::bad_request(
                    "named or unsupported tool_choice is not supported; only \"auto\", \"none\", and \"required\" are supported",
                    Some("tool_choice"),
                ));
            }
        }
    }
    if parallel_tool_calls == Some(false) {
        return Err(ApiError::bad_request(
            "parallel_tool_calls=false is not supported",
            Some("parallel_tool_calls"),
        ));
    }
    Ok(())
}

/// Parse and validate OpenAI `stop` sequences (a non-empty string or array of up to 4 strings).
pub fn parse_stop_sequences(stop: Option<&Value>) -> Result<Vec<String>, ApiError> {
    let Some(val) = stop else {
        return Ok(Vec::new());
    };
    match val {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => {
            if s.is_empty() {
                return Err(ApiError::bad_request(
                    "stop sequences must be non-empty strings",
                    Some("stop"),
                ));
            }
            Ok(vec![s.clone()])
        }
        Value::Array(items) => {
            if items.len() > MAX_STOP_SEQUENCES {
                return Err(ApiError::bad_request(
                    format!("stop supports at most {MAX_STOP_SEQUENCES} sequences"),
                    Some("stop"),
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(ApiError::bad_request(
                        "stop array elements must be strings",
                        Some("stop"),
                    ));
                };
                if s.is_empty() {
                    return Err(ApiError::bad_request(
                        "stop sequences must be non-empty strings",
                        Some("stop"),
                    ));
                }
                if !out.iter().any(|existing| existing == s) {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err(ApiError::bad_request(
            "stop must be a string or an array of up to 4 strings",
            Some("stop"),
        )),
    }
}

/// Validate optional `chat_template_kwargs` (must be a JSON object or null).
pub fn parse_chat_template_kwargs(
    kwargs: Option<&Value>,
) -> Result<Option<Map<String, Value>>, ApiError> {
    match kwargs {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map.clone())),
        Some(_) => Err(ApiError::bad_request(
            "chat_template_kwargs must be a JSON object",
            Some("chat_template_kwargs"),
        )),
    }
}

/// Convert OpenAI chat message JSON into normalized `rk_tokenizer::ChatMessage`s.
///
/// Fails closed with HTTP 400 if any message contains unsupported non-text content parts
/// (such as `image_url` or `input_audio`).
pub fn normalize_messages(incoming: &[IncomingChatMessage]) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(incoming.len());
    for m in incoming {
        let content = extract_content_text(m.content.as_ref())?;
        out.push(ChatMessage {
            role: m.role.clone(),
            content,
            tool_call_id: m.tool_call_id.clone(),
            tool_calls: m.tool_calls.clone().unwrap_or_default(),
        });
    }
    Ok(out)
}

/// Extract text content from a chat message, failing closed on any non-text multimodal part.
pub fn extract_content_text(content: Option<&Value>) -> Result<String, ApiError> {
    let Some(val) = content else {
        return Ok(String::new());
    };
    match val {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut pieces = Vec::with_capacity(parts.len());
            for part in parts {
                let Some(obj) = part.as_object() else {
                    return Err(ApiError::bad_request(
                        "content parts must be objects with `type: \"text\"`",
                        Some("messages"),
                    ));
                };
                let Some(kind) = obj.get("type").and_then(Value::as_str) else {
                    return Err(ApiError::bad_request(
                        "content part must include a string `type` field",
                        Some("messages"),
                    ));
                };
                if kind != "text" {
                    return Err(ApiError::bad_request(
                        format!(
                            "unsupported content part type `{kind}`; only `text` content parts are supported"
                        ),
                        Some("messages"),
                    ));
                }
                let Some(text) = obj.get("text").and_then(Value::as_str) else {
                    return Err(ApiError::bad_request(
                        "text content part must include a string `text` field",
                        Some("messages"),
                    ));
                };
                pieces.push(text.to_string());
            }
            Ok(pieces.join(" "))
        }
        _ => Err(ApiError::bad_request(
            "message content must be a string, array of text parts, or null",
            Some("messages"),
        )),
    }
}

/// Extract prompt text from `/v1/completions` `prompt` (string or array of strings).
pub fn extract_prompt_text(prompt: &Value) -> Result<String, ApiError> {
    match prompt {
        Value::String(s) => Ok(s.clone()),
        Value::Array(items) if !items.is_empty() => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::String(s) => parts.push(s.clone()),
                    other => parts.push(other.to_string()),
                }
            }
            Ok(parts.join(" "))
        }
        _ => Err(ApiError::bad_request(
            "prompt must be a string or non-empty array",
            Some("prompt"),
        )),
    }
}
