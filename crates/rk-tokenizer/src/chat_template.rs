//! Offline `tokenizer_config.json` loader and deterministic chat template formatter.

use crate::TokenizerError;
use crate::chatml::render_chatml_prompt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Detected chat template dialect from `tokenizer_config.json` or sibling `chat_template.jinja`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplateKind {
    #[default]
    ChatMl,
    Llama3,
    Plain,
}

impl ChatTemplateKind {
    /// End-of-turn special stop token associated with this chat template dialect, if any.
    #[must_use]
    pub const fn stop_token_str(self) -> Option<&'static str> {
        match self {
            Self::ChatMl => Some("<|im_end|>"),
            Self::Llama3 => Some("<|eot_id|>"),
            Self::Plain => None,
        }
    }
}

const KNOWN_STOP_SPECIAL_TOKENS: &[&str] = &["<|im_end|>", "<|eot_id|>", "<|endoftext|>"];

/// Subset of HuggingFace `tokenizer_config.json` (plus sibling `chat_template.jinja` and
/// `generation_config.json`) relevant to serving.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub eos_token: Option<String>,
    pub bos_token: Option<String>,
    pub pad_token: Option<String>,
    pub chat_template: Option<String>,
    pub template_kind: ChatTemplateKind,
    /// True when the loaded chat template defines `<function=...><parameter=...>` XML tool calls.
    pub xml_function_tool_calls: bool,
    /// Numeric EOS/stop token IDs resolved from `tokenizer_config.json`, `added_tokens_decoder`,
    /// and sibling `generation_config.json`.
    pub eos_token_ids: Vec<u32>,
    /// Token string -> numeric ID entries extracted from `added_tokens_decoder`.
    pub added_token_ids: Vec<(String, u32)>,
    /// Well-known stop token strings encountered in `additional_special_tokens`.
    pub extra_stop_tokens: Vec<String>,
}

impl TokenizerConfig {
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
                    self.template_kind = detect_template_kind(Some(&jinja));
                    self.xml_function_tool_calls = detect_xml_function_tool_calls(Some(&jinja));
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
        let template_kind = detect_template_kind(chat_template.as_deref());
        let xml_function_tool_calls = detect_xml_function_tool_calls(chat_template.as_deref());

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

        let mut extra_stop_tokens = Vec::new();
        if let Some(arr) = doc
            .get("additional_special_tokens")
            .and_then(Value::as_array)
        {
            for item in arr {
                if let Some(tok) = extract_token_str(Some(item))
                    && KNOWN_STOP_SPECIAL_TOKENS.contains(&tok.as_str())
                    && !extra_stop_tokens.contains(&tok)
                {
                    extra_stop_tokens.push(tok);
                }
            }
        }

        let mut eos_token_ids = extract_token_ids(doc.get("eos_token_id"));
        let mut cfg = Self {
            eos_token,
            bos_token,
            pad_token,
            chat_template,
            template_kind,
            xml_function_tool_calls,
            eos_token_ids: Vec::new(),
            added_token_ids,
            extra_stop_tokens,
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

    fn resolve_known_eos_ids(&mut self) {
        if let Some(eos) = self.eos_token.as_deref()
            && let Some(id) = self.added_token_id(eos)
        {
            push_unique_u32(&mut self.eos_token_ids, id);
        }
        if let Some(tpl_stop) = self.template_kind.stop_token_str()
            && let Some(id) = self.added_token_id(tpl_stop)
        {
            push_unique_u32(&mut self.eos_token_ids, id);
        }
        let extra: Vec<u32> = self
            .extra_stop_tokens
            .iter()
            .filter_map(|tok| self.added_token_id(tok))
            .collect();
        for id in extra {
            push_unique_u32(&mut self.eos_token_ids, id);
        }
    }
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

fn detect_template_kind(tpl: Option<&str>) -> ChatTemplateKind {
    let Some(tpl) = tpl else {
        return ChatTemplateKind::Plain;
    };
    if tpl.contains("<|im_start|>") {
        ChatTemplateKind::ChatMl
    } else if tpl.contains("<|start_header_id|>") {
        ChatTemplateKind::Llama3
    } else {
        ChatTemplateKind::Plain
    }
}

fn detect_xml_function_tool_calls(tpl: Option<&str>) -> bool {
    tpl.is_some_and(|t| t.contains("<function=") && t.contains("<parameter="))
}

/// OpenAI multimodal content part.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlRef },
}

/// Image URL wrapper inside a multimodal content part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrlRef {
    pub url: String,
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

/// Normalized chat message for template rendering.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<ToolCallRef>,
}

/// Options controlling chat prompt formatting.
#[derive(Debug, Clone, Default)]
pub struct ChatFormatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub tools_json: Option<String>,
    pub tool_choice_required: bool,
}

/// Render chat messages into a strictly prefix-preserving prompt string.
#[must_use]
pub fn render_chat_prompt(
    messages: &[ChatMessage],
    options: &ChatFormatOptions,
    config: &TokenizerConfig,
) -> String {
    let mut out = String::new();
    if config.template_kind == ChatTemplateKind::ChatMl {
        render_chatml_prompt(&mut out, messages, options, config);
        return out;
    }

    if let Some(tools_json) = &options.tools_json {
        match config.template_kind {
            ChatTemplateKind::ChatMl => unreachable!(),
            ChatTemplateKind::Llama3 => {
                out.push_str("<|start_header_id|>system<|end_header_id|>\n\nAvailable tools: ");
                out.push_str(tools_json);
                out.push_str("<|eot_id|>");
            }
            ChatTemplateKind::Plain => {
                out.push_str("tools: ");
                out.push_str(tools_json);
                out.push('\n');
            }
        }
    }

    for msg in messages {
        let mut body = msg.content.clone();
        if !msg.tool_calls.is_empty() {
            if !body.is_empty() {
                body.push('\n');
            }
            for tc in &msg.tool_calls {
                body.push_str("tool_call:");
                body.push_str(&tc.id);
                body.push(':');
                body.push_str(&tc.function.name);
                body.push('(');
                body.push_str(&tc.function.arguments);
                body.push_str(")\n");
            }
        }
        if let Some(tc_id) = &msg.tool_call_id {
            body = format!("[tool_call_id={tc_id}] {body}");
        }
        match config.template_kind {
            ChatTemplateKind::ChatMl => unreachable!(),
            ChatTemplateKind::Llama3 => {
                out.push_str("<|start_header_id|>");
                out.push_str(&msg.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&body);
                out.push_str("<|eot_id|>");
            }
            ChatTemplateKind::Plain => {
                out.push_str(&msg.role);
                out.push_str(": ");
                out.push_str(&body);
                out.push('\n');
            }
        }
    }

    if options.add_generation_prompt {
        match config.template_kind {
            ChatTemplateKind::ChatMl => unreachable!(),
            ChatTemplateKind::Llama3 => {
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateKind::Plain => {
                out.push_str("assistant: ");
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tokenizer_config_and_renders_chatml() {
        let cfg = TokenizerConfig::from_json_str(
            r#"{
                "eos_token": {"content": "<|im_end|>"},
                "bos_token": "<s>",
                "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            }"#,
        )
        .expect("parse config");
        assert_eq!(cfg.bos_token.as_deref(), Some("<s>"));
        assert_eq!(cfg.eos_token.as_deref(), Some("<|im_end|>"));
        assert_eq!(cfg.template_kind, ChatTemplateKind::ChatMl);

        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
            tool_call_id: None,
            tool_calls: vec![],
        }];
        let rendered = render_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                tools_json: None,
                tool_choice_required: false,
            },
            &cfg,
        );
        assert!(rendered.contains("<|im_start|>user\nhello<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
    }
}
