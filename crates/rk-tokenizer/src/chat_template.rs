//! Offline `tokenizer_config.json` loader and deterministic chat template formatter.

use crate::TokenizerError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Detected chat template dialect from `tokenizer_config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplateKind {
    #[default]
    ChatMl,
    Llama3,
    Plain,
}

/// Subset of HuggingFace `tokenizer_config.json` relevant to serving.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub eos_token: Option<String>,
    pub bos_token: Option<String>,
    pub pad_token: Option<String>,
    pub chat_template: Option<String>,
    pub template_kind: ChatTemplateKind,
}

impl TokenizerConfig {
    /// Read and parse `tokenizer_config.json`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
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
            .map(str::to_string);
        let template_kind = detect_template_kind(chat_template.as_deref());
        Ok(Self {
            eos_token,
            bos_token,
            pad_token,
            chat_template,
            template_kind,
        })
    }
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
}

/// Render chat messages into a strictly prefix-preserving prompt string.
#[must_use]
pub fn render_chat_prompt(
    messages: &[ChatMessage],
    options: &ChatFormatOptions,
    config: &TokenizerConfig,
) -> String {
    let mut out = String::new();
    if let Some(tools_json) = &options.tools_json {
        match config.template_kind {
            ChatTemplateKind::ChatMl => {
                out.push_str("<|im_start|>system\nAvailable tools: ");
                out.push_str(tools_json);
                out.push_str("\n<|im_end|>\n");
            }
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
            ChatTemplateKind::ChatMl => {
                out.push_str("<|im_start|>");
                out.push_str(&msg.role);
                out.push('\n');
                out.push_str(&body);
                out.push_str("<|im_end|>\n");
            }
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
            ChatTemplateKind::ChatMl => {
                out.push_str("<|im_start|>assistant\n");
                if options.enable_thinking == Some(false) {
                    out.push_str("<think>\n\n</think>\n");
                }
            }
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
            },
            &cfg,
        );
        assert!(rendered.contains("<|im_start|>user\nhello<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
    }
}
