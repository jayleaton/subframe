//! OpenAI HTTP/SSE request/response DTOs, strict validation, and server metrics.

use crate::tools::{ToolCallOutput, sha256_bytes};
use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use rk_tokenizer::{ChatMessage, ToolCallRef};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide server HTTP/step metrics complementing `rk_telemetry::MetricsRegistry`.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub last_step_host_overhead_us: AtomicU64,
    pub chat_completions_active: AtomicU64,
    pub completions_active: AtomicU64,
}

impl ServerMetrics {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            last_step_host_overhead_us: AtomicU64::new(0),
            chat_completions_active: AtomicU64::new(0),
            completions_active: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn render_extra_prometheus(&self) -> String {
        format!(
            "rk:requests_total {}\n\
             rk:tokens_generated_total {}\n\
             rk:step_host_overhead_us {}\n",
            self.requests_total.load(Ordering::Relaxed),
            self.tokens_generated_total.load(Ordering::Relaxed),
            self.last_step_host_overhead_us.load(Ordering::Relaxed),
        )
    }
}

/// OpenAI-compatible HTTP error response wrapper.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
    pub error_type: &'static str,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
}

impl ApiError {
    #[must_use]
    pub fn bad_request(message: impl Into<String>, param: Option<&'static str>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            error_type: "invalid_request_error",
            param,
            code: None,
        }
    }

    #[must_use]
    pub fn forbidden(message: impl Into<String>, code: &'static str) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            message: message.into(),
            error_type: "permission_error",
            param: None,
            code: Some(code),
        }
    }

    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            error_type: "server_error",
            param: None,
            code: None,
        }
    }
}

#[derive(Serialize)]
struct OpenAiErrorEnvelope<'a> {
    error: OpenAiErrorBody<'a>,
}

#[derive(Serialize)]
struct OpenAiErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    error_type: &'a str,
    param: Option<&'a str>,
    code: Option<&'a str>,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = OpenAiErrorEnvelope {
            error: OpenAiErrorBody {
                message: &self.message,
                error_type: self.error_type,
                param: self.param,
                code: self.code,
            },
        };
        (self.status, Json(body)).into_response()
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IncomingChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallRef>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<IncomingChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub n: Option<i64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<i64>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: Value,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub n: Option<i64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub top_logprobs: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<IncomingChatMessage>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizeResponse {
    pub tokens: Vec<u32>,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeKitRuntimeInfo {
    pub token_sha: String,
    pub token_sha256: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResponseMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallOutput>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageInfo,
    pub recipe_kit: RecipeKitRuntimeInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageInfo,
    pub recipe_kit: RecipeKitRuntimeInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct HttpActiveLoad {
    pub chat_completions: u64,
    pub completions: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadResponse {
    pub running: u64,
    pub waiting: u64,
    pub chat_completions_active: u64,
    pub completions_active: u64,
    pub http_active: HttpActiveLoad,
}

/// Validated sampling parameters extracted from an OpenAI request.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedSampling {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
}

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
    if let Some(p) = presence_penalty
        && (!p.is_finite() || !(-2.0..=2.0).contains(&p))
    {
        return Err(ApiError::bad_request(
            "presence_penalty must be between -2 and 2",
            Some("presence_penalty"),
        ));
    }
    if let Some(p) = frequency_penalty
        && (!p.is_finite() || !(-2.0..=2.0).contains(&p))
    {
        return Err(ApiError::bad_request(
            "frequency_penalty must be between -2 and 2",
            Some("frequency_penalty"),
        ));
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
    Ok(ValidatedSampling {
        max_tokens,
        temperature,
        top_p,
        min_p,
        seed,
        ignore_eos,
    })
}

/// Convert OpenAI chat message JSON into normalized `rk_tokenizer::ChatMessage`s.
pub fn normalize_messages(incoming: &[IncomingChatMessage]) -> Vec<ChatMessage> {
    incoming
        .iter()
        .map(|m| ChatMessage {
            role: m.role.clone(),
            content: extract_content_text(m.content.as_ref()),
            tool_call_id: m.tool_call_id.clone(),
            tool_calls: m.tool_calls.clone().unwrap_or_default(),
        })
        .collect()
}

/// Flatten string or multimodal content array into deterministic text with image content digests.
#[must_use]
pub fn extract_content_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut pieces = Vec::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    pieces.push(s.to_string());
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "text" {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        pieces.push(t.to_string());
                    }
                } else if kind == "image_url" {
                    let url = part
                        .get("image_url")
                        .and_then(|v| v.get("url"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let digest = sha256_bytes(url.as_bytes());
                    let mut hex = String::with_capacity(12);
                    for byte in &digest[..6] {
                        use std::fmt::Write;
                        let _ = write!(&mut hex, "{byte:02x}");
                    }
                    pieces.push(format!("[image:{hex}]"));
                }
            }
            pieces.join(" ")
        }
        Value::Null => String::new(),
        other => other.to_string(),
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
