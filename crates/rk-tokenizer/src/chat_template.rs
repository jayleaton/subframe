//! Offline `tokenizer_config.json` loader and real Jinja2 chat template renderer (`minijinja`).

use crate::TokenizerError;
use crate::jinja_compat::{build_jinja_env, strip_generation_tags};
use crate::stream::ThinkTags;
use minijinja::Value as JinjaValue;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fs;
use std::path::Path;

/// Standard turn-end stop tokens recognized automatically when referenced by the chat template.
pub(crate) const TURN_END_STOP_TOKENS: &[&str] =
    &["<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"];

/// Valid ChatML Jinja2 template used solely by synthetic `MockTokenizer` fixtures.
///
/// Real model directories must supply a `chat_template` in `tokenizer_config.json` or a sibling
/// `chat_template.jinja` file; missing or broken templates fail closed.
pub const DEFAULT_MOCK_CHAT_TEMPLATE: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages[0].role == 'system' %}
{{- messages[0].content + '\n\n' }}
{%- endif %}
{{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
{%- for tool in tools %}
{{- '\n' }}
{{- tool | tojson }}
{%- endfor %}
{{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n' }}
{%- else %}
{%- if messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- endif %}
{%- for message in messages %}
{%- if message.role == 'user' or (message.role == 'system' and not loop.first) %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' }}
{%- if message.content %}
{{- message.content }}
{%- endif %}
{%- if message.tool_calls %}
{%- for tool_call in message.tool_calls %}
{%- if (loop.first and message.content) or not loop.first %}
{{- '\n' }}
{%- endif %}
{{- '<tool_call>\n{"name": "' + tool_call.function.name + '", "arguments": ' }}
{%- if tool_call.function.arguments is string %}
{{- tool_call.function.arguments }}
{%- else %}
{{- tool_call.function.arguments | tojson }}
{%- endif %}
{{- '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{%- if loop.first or messages[loop.index0 - 1].role != 'tool' %}
{{- '<|im_start|>user' }}
{%- endif %}
{{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}
{%- if loop.last or messages[loop.index0 + 1].role != 'tool' %}
{{- '<|im_end|>\n' }}
{%- endif %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n' }}
{%- endif %}
{%- endif %}"#;

/// Subset of HuggingFace `tokenizer_config.json` (plus sibling `chat_template.jinja`,
/// `generation_config.json`, and `config.json`) relevant to serving.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub eos_token: Option<String>,
    pub bos_token: Option<String>,
    pub bos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub pad_token: Option<String>,
    pub chat_template: Option<String>,
    /// Named Jinja2 chat templates when `tokenizer_config.json` provides a list of
    /// `{"name": "...", "template": "..."}` entries (e.g. `"default"`, `"tool_use"`).
    pub chat_templates: Vec<(String, String)>,
    /// Reasoning block markers (auto-detected for real HF configs with `<think>`/`</think>`
    /// or explicitly configured).
    pub think_tags: Option<ThinkTags>,
    /// Numeric EOS/stop token IDs resolved from `tokenizer_config.json`, `added_tokens_decoder`,
    /// `generation_config.json`, `config.json`, and template-referenced turn-end tokens.
    pub eos_token_ids: Vec<u32>,
    /// Token string -> numeric ID entries extracted from `added_tokens_decoder`.
    pub added_token_ids: Vec<(String, u32)>,
    /// Optional default stochastic sampling parameters from `generation_config.json`.
    pub default_top_p: Option<f32>,
    pub default_top_k: Option<u32>,
    pub default_min_p: Option<f32>,
    add_bos_token_explicit: Option<bool>,
    explicit_config: bool,
}

impl TokenizerConfig {
    /// Construct a mock configuration with an explicit valid ChatML Jinja2 template.
    #[must_use]
    pub fn mock_default() -> Self {
        Self {
            eos_token: Some("<|im_end|>".to_string()),
            chat_template: Some(DEFAULT_MOCK_CHAT_TEMPLATE.to_string()),
            explicit_config: true,
            ..Self::default()
        }
    }

    /// Construct an explicit configuration with no chat template (chat requests fail closed).
    #[must_use]
    pub fn without_template() -> Self {
        Self {
            explicit_config: true,
            ..Self::default()
        }
    }

    /// Returns true when this configuration was loaded from disk/JSON or constructed explicitly.
    #[must_use]
    pub const fn is_explicit_config(&self) -> bool {
        self.explicit_config
    }

    /// Mark this configuration as explicitly loaded (preventing synthetic mock template fallback).
    pub fn mark_explicit_config(&mut self) {
        self.explicit_config = true;
    }

    /// Returns `Some(b)` when `tokenizer_config.json` explicitly set `"add_bos_token": b`,
    /// or `None` when omitted so callers may fall back to `tokenizer.json` `post_processor`.
    #[must_use]
    pub const fn add_bos_token_explicit(&self) -> Option<bool> {
        self.add_bos_token_explicit
    }

    /// Read and parse `tokenizer_config.json`, falling back to sibling `chat_template.jinja`
    /// and loading EOS IDs from sibling `generation_config.json` when present.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path)?;
        let mut cfg = Self::from_json_str(&raw)?;
        if let Some(dir) = path.parent() {
            cfg.load_siblings_from_dir(dir)?;
        }
        Ok(cfg)
    }

    /// Load sibling `chat_template.jinja` (when `chat_template` is absent/empty),
    /// `generation_config.json`, and `config.json` (`eos_token_id`, `text_config.eos_token_id`,
    /// `bos_token_id`) from `dir`.
    pub fn load_siblings_from_dir(&mut self, dir: &Path) -> Result<(), TokenizerError> {
        if !self.has_chat_template() {
            let jinja_path = dir.join("chat_template.jinja");
            if jinja_path.is_file() {
                let jinja = fs::read_to_string(&jinja_path)?;
                if !jinja.trim().is_empty() {
                    self.chat_template = Some(jinja);
                }
            }
        }
        let gen_cfg_path = dir.join("generation_config.json");
        if gen_cfg_path.is_file() {
            let raw = fs::read_to_string(&gen_cfg_path)?;
            let doc: Value = serde_json::from_str(&raw)?;
            for id in extract_token_ids(doc.get("eos_token_id")) {
                push_unique_u32(&mut self.eos_token_ids, id);
            }
            if self.bos_token_id.is_none() {
                self.bos_token_id = extract_single_token_id(doc.get("bos_token_id"));
            }
            if self.default_top_p.is_none()
                && let Some(tp) = doc.get("top_p").and_then(Value::as_f64).map(|v| v as f32)
                && tp.is_finite()
                && tp > 0.0
                && tp <= 1.0
            {
                self.default_top_p = Some(tp);
            }
            if self.default_top_k.is_none()
                && let Some(tk) = doc.get("top_k").and_then(Value::as_u64)
                && tk > 0
                && let Ok(tk_u32) = u32::try_from(tk)
            {
                self.default_top_k = Some(tk_u32);
            }
            if self.default_min_p.is_none()
                && let Some(mp) = doc.get("min_p").and_then(Value::as_f64).map(|v| v as f32)
                && mp.is_finite()
                && (0.0..=1.0).contains(&mp)
            {
                self.default_min_p = Some(mp);
            }
        }
        let model_cfg_path = dir.join("config.json");
        if model_cfg_path.is_file() {
            let raw = fs::read_to_string(&model_cfg_path)?;
            if let Ok(doc) = serde_json::from_str::<Value>(&raw) {
                for id in extract_token_ids(doc.get("eos_token_id")) {
                    push_unique_u32(&mut self.eos_token_ids, id);
                }
                let text_cfg = doc.get("text_config");
                for id in extract_token_ids(text_cfg.and_then(|tc| tc.get("eos_token_id"))) {
                    push_unique_u32(&mut self.eos_token_ids, id);
                }
                if self.bos_token_id.is_none() {
                    self.bos_token_id =
                        extract_single_token_id(doc.get("bos_token_id")).or_else(|| {
                            extract_single_token_id(text_cfg.and_then(|tc| tc.get("bos_token_id")))
                        });
                }
            }
        }
        self.resolve_known_eos_ids();
        self.detect_think_tags();
        Ok(())
    }

    /// Parse `tokenizer_config.json` text.
    pub fn from_json_str(raw: &str) -> Result<Self, TokenizerError> {
        let doc: Value = serde_json::from_str(raw)?;
        let eos_token = extract_token_str(doc.get("eos_token"));
        let bos_token = extract_token_str(doc.get("bos_token"));
        let bos_token_id = extract_single_token_id(doc.get("bos_token_id"));
        let add_bos_token_explicit = doc.get("add_bos_token").and_then(Value::as_bool);
        let add_bos_token = add_bos_token_explicit.unwrap_or(false);
        let pad_token = extract_token_str(doc.get("pad_token"));
        let (chat_template, chat_templates) = parse_chat_templates(doc.get("chat_template"));
        let think_tags = doc.get("think_tags").and_then(|v| {
            let open = v.get("open").and_then(Value::as_str)?;
            let close = v.get("close").and_then(Value::as_str)?;
            (!open.is_empty() && !close.is_empty()).then(|| ThinkTags::new(open, close))
        });

        let mut added_token_ids = Vec::new();
        if let Some(map) = doc.get("added_tokens_decoder").and_then(Value::as_object) {
            for (id_str, entry) in map {
                let Ok(id) = id_str.parse::<u32>() else {
                    continue;
                };
                if let Some(content) = extract_token_str(Some(entry))
                    && !content.is_empty()
                {
                    added_token_ids.push((content, id));
                }
            }
            added_token_ids.sort_by_key(|a| a.1);
        }

        let mut eos_token_ids = extract_token_ids(doc.get("eos_token_id"));
        let mut cfg = Self {
            eos_token,
            bos_token,
            bos_token_id,
            add_bos_token,
            pad_token,
            chat_template,
            chat_templates,
            think_tags,
            eos_token_ids: Vec::new(),
            added_token_ids,
            add_bos_token_explicit,
            explicit_config: true,
            ..Self::default()
        };
        for id in eos_token_ids.drain(..) {
            push_unique_u32(&mut cfg.eos_token_ids, id);
        }
        if cfg.bos_token_id.is_none()
            && let Some(bos) = cfg.bos_token.as_deref()
        {
            cfg.bos_token_id = cfg.added_token_id(bos);
        }
        cfg.resolve_known_eos_ids();
        cfg.detect_think_tags();
        Ok(cfg)
    }

    /// Returns true if any non-empty default or named chat template is configured.
    #[must_use]
    pub fn has_chat_template(&self) -> bool {
        self.chat_template
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || self
                .chat_templates
                .iter()
                .any(|(_, tpl)| !tpl.trim().is_empty())
    }

    /// Returns true if any configured chat template mentions `needle`.
    #[must_use]
    pub fn any_chat_template_contains(&self, needle: &str) -> bool {
        self.chat_template
            .as_deref()
            .is_some_and(|t| t.contains(needle))
            || self.chat_templates.iter().any(|(_, t)| t.contains(needle))
    }

    /// Look up a token string in `added_tokens_decoder`.
    #[must_use]
    pub fn added_token_id(&self, token: &str) -> Option<u32> {
        self.added_token_ids
            .iter()
            .find(|(content, _)| content == token)
            .map(|(_, id)| *id)
    }

    /// Validate that every configured Jinja2 chat template compiles cleanly.
    pub fn validate_chat_template(&self) -> Result<(), TokenizerError> {
        let primary = select_template_str(self, false)?;
        compile_template("chat", primary)?;
        for (name, tpl) in &self.chat_templates {
            if !tpl.trim().is_empty() {
                compile_template(name, tpl)?;
            }
        }
        Ok(())
    }

    fn resolve_known_eos_ids(&mut self) {
        if let Some(eos) = self.eos_token.as_deref()
            && let Some(id) = self.added_token_id(eos)
        {
            push_unique_u32(&mut self.eos_token_ids, id);
        }
        for &tok in TURN_END_STOP_TOKENS {
            if self.any_chat_template_contains(tok)
                && let Some(id) = self.added_token_id(tok)
            {
                push_unique_u32(&mut self.eos_token_ids, id);
            }
        }
    }

    fn detect_think_tags(&mut self) {
        if self.think_tags.is_some() {
            return;
        }
        let in_template = self.any_chat_template_contains("<think>")
            && self.any_chat_template_contains("</think>");
        let in_added =
            self.added_token_id("<think>").is_some() && self.added_token_id("</think>").is_some();
        if in_template || in_added {
            self.think_tags = Some(ThinkTags::angle_think());
        }
    }
}

fn parse_chat_templates(val: Option<&Value>) -> (Option<String>, Vec<(String, String)>) {
    let Some(val) = val else {
        return (None, Vec::new());
    };
    if let Some(s) = val.as_str() {
        let trimmed = (!s.trim().is_empty()).then(|| s.to_string());
        return (trimmed, Vec::new());
    }
    let Some(arr) = val.as_array() else {
        return (None, Vec::new());
    };
    let mut named = Vec::new();
    for item in arr {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(tpl) = item.get("template").and_then(Value::as_str) else {
            continue;
        };
        if !name.trim().is_empty() && !tpl.trim().is_empty() {
            named.push((name.to_string(), tpl.to_string()));
        }
    }
    let default_tpl = named
        .iter()
        .find(|(name, _)| name == "default")
        .or_else(|| named.first())
        .map(|(_, tpl)| tpl.clone());
    (default_tpl, named)
}

fn select_template_str(config: &TokenizerConfig, has_tools: bool) -> Result<&str, TokenizerError> {
    if has_tools
        && let Some((_, tpl)) = config
            .chat_templates
            .iter()
            .find(|(name, tpl)| name == "tool_use" && !tpl.trim().is_empty())
    {
        return Ok(tpl.as_str());
    }
    if let Some(tpl) = config
        .chat_template
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(tpl);
    }
    if let Some((_, tpl)) = config
        .chat_templates
        .iter()
        .find(|(name, tpl)| name == "default" && !tpl.trim().is_empty())
        .or_else(|| {
            config
                .chat_templates
                .iter()
                .find(|(_, tpl)| !tpl.trim().is_empty())
        })
    {
        return Ok(tpl.as_str());
    }
    Err(TokenizerError::ChatTemplate(
        "missing chat_template in tokenizer_config.json or chat_template.jinja".to_string(),
    ))
}

fn compile_template(name: &str, tpl: &str) -> Result<(), TokenizerError> {
    let cleaned = strip_generation_tags(tpl);
    let mut env = build_jinja_env();
    env.add_template(name, &cleaned).map_err(|err| {
        TokenizerError::ChatTemplate(format!("failed to compile chat_template `{name}`: {err}"))
    })
}

fn extract_single_token_id(val: Option<&Value>) -> Option<u32> {
    val.and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

fn push_unique_u32(out: &mut Vec<u32>, id: u32) {
    if !out.contains(&id) {
        out.push(id);
    }
}

fn extract_token_ids(val: Option<&Value>) -> Vec<u32> {
    let Some(val) = val else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(id) = val.as_u64().and_then(|v| u32::try_from(v).ok()) {
        out.push(id);
    } else if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok()) {
                push_unique_u32(&mut out, id);
            }
        }
    }
    out
}

fn extract_token_str(val: Option<&Value>) -> Option<String> {
    let val = val?;
    if let Some(s) = val.as_str() {
        return Some(s.to_string());
    }
    val.get("content")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Tool call function reference stored on assistant messages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunctionRef {
    pub name: String,
    pub arguments: String,
}

/// Tool call entry stored on assistant messages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRef {
    pub id: String,
    #[serde(rename = "type", default = "default_fn_type")]
    pub kind: String,
    pub function: ToolFunctionRef,
}

fn default_fn_type() -> String {
    "function".to_string()
}

/// Normalized chat message for Jinja template rendering.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<ToolCallRef>,
}

/// Options controlling Jinja chat prompt formatting.
#[derive(Debug, Clone, Default)]
pub struct ChatFormatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub tools: Option<Vec<Value>>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
}

fn message_to_json(msg: &ChatMessage) -> Value {
    let mut obj = Map::new();
    obj.insert("role".to_string(), Value::String(msg.role.clone()));
    obj.insert("content".to_string(), Value::String(msg.content.clone()));
    if let Some(id) = &msg.tool_call_id {
        obj.insert("tool_call_id".to_string(), Value::String(id.clone()));
    }
    if !msg.tool_calls.is_empty() {
        let calls: Vec<Value> = msg
            .tool_calls
            .iter()
            .map(|tc| {
                let args = serde_json::from_str::<Value>(&tc.function.arguments)
                    .ok()
                    .filter(|v| v.is_object() || v.is_array())
                    .unwrap_or_else(|| Value::String(tc.function.arguments.clone()));
                serde_json::json!({
                    "id": tc.id,
                    "type": tc.kind,
                    "function": {
                        "name": tc.function.name,
                        "arguments": args,
                    }
                })
            })
            .collect();
        obj.insert("tool_calls".to_string(), Value::Array(calls));
    }
    Value::Object(obj)
}

/// Render chat messages using the model's Jinja2 `chat_template` via `minijinja`.
///
/// Fails closed with [`TokenizerError::ChatTemplate`] when `config.chat_template` is missing,
/// fails to compile, or fails to render. Never falls back to an invented plain-text format.
pub fn render_chat_prompt(
    messages: &[ChatMessage],
    options: &ChatFormatOptions,
    config: &TokenizerConfig,
) -> Result<String, TokenizerError> {
    let has_tools = options.tools.as_ref().is_some_and(|t| !t.is_empty());
    let tpl_src = select_template_str(config, has_tools)?;
    let cleaned = strip_generation_tags(tpl_src);
    let mut env = build_jinja_env();
    env.add_template("chat", &cleaned).map_err(|err| {
        TokenizerError::ChatTemplate(format!("failed to compile chat_template: {err}"))
    })?;
    let tmpl = env.get_template("chat").map_err(|err| {
        TokenizerError::ChatTemplate(format!("failed to load compiled chat_template: {err}"))
    })?;

    let mut ctx = Map::new();
    ctx.insert(
        "messages".to_string(),
        Value::Array(messages.iter().map(message_to_json).collect()),
    );
    ctx.insert(
        "add_generation_prompt".to_string(),
        Value::Bool(options.add_generation_prompt),
    );
    ctx.insert(
        "bos_token".to_string(),
        Value::String(config.bos_token.clone().unwrap_or_default()),
    );
    ctx.insert(
        "eos_token".to_string(),
        Value::String(config.eos_token.clone().unwrap_or_default()),
    );
    ctx.insert(
        "pad_token".to_string(),
        Value::String(config.pad_token.clone().unwrap_or_default()),
    );
    if let Some(tools) = &options.tools
        && !tools.is_empty()
    {
        ctx.insert("tools".to_string(), Value::Array(tools.clone()));
    }
    if let Some(et) = options.enable_thinking {
        ctx.insert("enable_thinking".to_string(), Value::Bool(et));
    }
    if let Some(kwargs) = &options.chat_template_kwargs {
        for (k, v) in kwargs {
            if k != "messages" {
                ctx.insert(k.clone(), v.clone());
            }
        }
    }

    tmpl.render(JinjaValue::from_serialize(&ctx))
        .map_err(|err| {
            TokenizerError::ChatTemplate(format!("failed to render chat_template: {err}"))
        })
}
