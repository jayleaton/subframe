//! Offline `tokenizer_config.json` loader and real Jinja2 chat template renderer (`minijinja`).

use crate::TokenizerError;
use crate::stream::ThinkTags;
use minijinja::{
    Environment, Error as JinjaError, ErrorKind as JinjaErrorKind, Value as JinjaValue,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fs;
use std::path::Path;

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

/// Subset of HuggingFace `tokenizer_config.json` (plus sibling `chat_template.jinja` and
/// `generation_config.json`) relevant to serving.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub eos_token: Option<String>,
    pub bos_token: Option<String>,
    pub pad_token: Option<String>,
    pub chat_template: Option<String>,
    /// Opt-in reasoning block markers (disabled by default unless explicitly configured).
    pub think_tags: Option<ThinkTags>,
    /// Numeric EOS/stop token IDs resolved from `tokenizer_config.json`, `added_tokens_decoder`,
    /// and sibling `generation_config.json`.
    pub eos_token_ids: Vec<u32>,
    /// Token string -> numeric ID entries extracted from `added_tokens_decoder`.
    pub added_token_ids: Vec<(String, u32)>,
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

    /// Load sibling `chat_template.jinja` (when `chat_template` is absent/empty) and
    /// `generation_config.json` (`eos_token_id` scalar or array) from `dir`.
    pub fn load_siblings_from_dir(&mut self, dir: &Path) -> Result<(), TokenizerError> {
        if self.chat_template.is_none() {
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
        }
        self.resolve_known_eos_ids();
        Ok(())
    }

    /// Parse `tokenizer_config.json` text.
    pub fn from_json_str(raw: &str) -> Result<Self, TokenizerError> {
        let doc: Value = serde_json::from_str(raw)?;
        let eos_token = extract_token_str(doc.get("eos_token"));
        let bos_token = extract_token_str(doc.get("bos_token"));
        let pad_token = extract_token_str(doc.get("pad_token"));
        let chat_template = doc
            .get("chat_template")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string);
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
            pad_token,
            chat_template,
            think_tags,
            eos_token_ids: Vec::new(),
            added_token_ids,
            explicit_config: true,
        };
        for id in eos_token_ids.drain(..) {
            push_unique_u32(&mut cfg.eos_token_ids, id);
        }
        cfg.resolve_known_eos_ids();
        Ok(cfg)
    }

    /// Look up a token string in `added_tokens_decoder`.
    #[must_use]
    pub fn added_token_id(&self, token: &str) -> Option<u32> {
        self.added_token_ids
            .iter()
            .find(|(content, _)| content == token)
            .map(|(_, id)| *id)
    }

    /// Validate that a non-empty Jinja2 `chat_template` is configured and compiles cleanly.
    pub fn validate_chat_template(&self) -> Result<(), TokenizerError> {
        let tpl = require_template_str(self)?;
        let mut env = build_jinja_env();
        env.add_template("chat", tpl).map_err(|err| {
            TokenizerError::ChatTemplate(format!("failed to compile chat_template: {err}"))
        })?;
        Ok(())
    }

    fn resolve_known_eos_ids(&mut self) {
        if let Some(eos) = self.eos_token.as_deref()
            && let Some(id) = self.added_token_id(eos)
        {
            push_unique_u32(&mut self.eos_token_ids, id);
        }
    }
}

fn require_template_str(config: &TokenizerConfig) -> Result<&str, TokenizerError> {
    config
        .chat_template
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            TokenizerError::ChatTemplate(
                "missing chat_template in tokenizer_config.json or chat_template.jinja".to_string(),
            )
        })
}

fn build_jinja_env<'a>() -> Environment<'a> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, JinjaError> {
            Err(JinjaError::new(JinjaErrorKind::InvalidOperation, msg))
        },
    );
    env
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
    let tpl_src = require_template_str(config)?;
    let mut env = build_jinja_env();
    env.add_template("chat", tpl_src).map_err(|err| {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_call_id: None,
            tool_calls: vec![],
        }
    }

    #[test]
    fn fails_closed_when_template_is_missing_or_broken() {
        let missing = TokenizerConfig::default();
        let err = render_chat_prompt(
            &[msg("user", "hello")],
            &ChatFormatOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
            &missing,
        )
        .unwrap_err();
        assert!(
            matches!(err, TokenizerError::ChatTemplate(_)),
            "got {err:?}"
        );

        let broken = TokenizerConfig::from_json_str(
            r#"{"chat_template": "{% for m in messages %}{{ m.content"}"#,
        )
        .expect("json parses");
        let err2 = render_chat_prompt(
            &[msg("user", "hello")],
            &ChatFormatOptions::default(),
            &broken,
        )
        .unwrap_err();
        assert!(
            matches!(err2, TokenizerError::ChatTemplate(_)),
            "got {err2:?}"
        );
    }

    #[test]
    fn renders_inst_style_jinja_template() {
        let cfg = TokenizerConfig::from_json_str(
            r#"{
                "bos_token": "<s>",
                "eos_token": "</s>",
                "chat_template": "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% elif m.role == 'assistant' %} {{ m.content }}{{ eos_token }}{% endif %}{% endfor %}"
            }"#,
        )
        .expect("parse config");
        let rendered = render_chat_prompt(
            &[
                msg("user", "What is 2+2?"),
                msg("assistant", "4"),
                msg("user", "And 3+3?"),
            ],
            &ChatFormatOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
            &cfg,
        )
        .expect("render [INST]");
        assert_eq!(
            rendered,
            "<s>[INST] What is 2+2? [/INST] 4</s>[INST] And 3+3? [/INST]"
        );
    }

    #[test]
    fn renders_user_tag_style_jinja_template() {
        let bos = "<|begin_of_sentence|>";
        let eos = "<|end_of_sentence|>";
        let raw = serde_json::json!({
            "bos_token": bos,
            "eos_token": eos,
            "chat_template": "{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ m.content }}\n\n{% elif m.role == 'user' %}<|User|>{{ m.content }}{% elif m.role == 'assistant' %}<|Assistant|>{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}<|Assistant|>{% endif %}"
        })
        .to_string();
        let cfg = TokenizerConfig::from_json_str(&raw).expect("parse config");
        let rendered = render_chat_prompt(
            &[msg("system", "Be brief."), msg("user", "hello")],
            &ChatFormatOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
            &cfg,
        )
        .expect("render <|User|>");
        assert_eq!(
            rendered,
            "<|begin_of_sentence|>Be brief.\n\n<|User|>hello<|Assistant|>"
        );
    }

    #[test]
    fn renders_llama3_and_chatml_with_tools_and_arbitrary_kwargs() {
        let llama3 = TokenizerConfig::from_json_str(
            r#"{
                "eos_token": "<|eot_id|>",
                "chat_template": "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
            }"#,
        )
        .expect("llama3");
        let l3 = render_chat_prompt(
            &[msg("user", "ping")],
            &ChatFormatOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
            &llama3,
        )
        .expect("render llama3");
        assert_eq!(
            l3,
            "<|start_header_id|>user<|end_header_id|>\n\nping<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );

        let mut cfg = TokenizerConfig::mock_default();
        cfg.chat_template = Some(format!(
            "{}{}",
            DEFAULT_MOCK_CHAT_TEMPLATE,
            "{%- if reasoning_effort is defined %}[effort={{ reasoning_effort }}]{%- endif %}"
        ));
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
        kwargs.insert(
            "reasoning_effort".to_string(),
            Value::String("low".to_string()),
        );
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "read_file", "parameters": {"type": "object"}}
        })];
        let rendered = render_chat_prompt(
            &[msg("system", "Be concise."), msg("user", "Inspect repo.")],
            &ChatFormatOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                tools: Some(tools),
                chat_template_kwargs: Some(kwargs),
            },
            &cfg,
        )
        .expect("render chatml with tools + kwargs");
        assert!(rendered.starts_with("<|im_start|>system\nBe concise.\n\n# Tools\n"));
        assert!(rendered.contains("\"name\":\"read_file\""));
        assert!(rendered.contains("<|im_start|>user\nInspect repo.<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n[effort=low]"));
    }
}
