//! Pluggable prompt formatter port (`PromptFormatter`) and default `minijinja` Jinja2 adapter.

use crate::{ChatFormatOptions, ChatMessage, TokenizerConfig, TokenizerError, render_chat_prompt};

/// Port for rendering OpenAI chat messages (plus tools and template kwargs) into a prompt string
/// prior to [`crate::Tokenizer::encode`].
///
/// The shipped [`JinjaPromptFormatter`] renders HuggingFace `chat_template` / `chat_template.jinja`
/// via `minijinja` and fails closed on missing or invalid templates. Custom adapters can implement
/// non-Jinja wire protocols, custom system-prompt wrappers, or specialized tool-schema framing
/// without modifying `rk-server`.
pub trait PromptFormatter: Send + Sync {
    /// Validate formatter configuration at server startup or hot-reload.
    fn validate(&self, config: &TokenizerConfig) -> Result<(), TokenizerError> {
        let _ = config;
        Ok(())
    }

    /// Render normalized chat messages into a prompt string ready for tokenization.
    fn format_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatFormatOptions,
        config: &TokenizerConfig,
    ) -> Result<String, TokenizerError>;
}

/// Default [`PromptFormatter`] adapter rendering HuggingFace Jinja2 chat templates via `minijinja`.
#[derive(Debug, Clone, Copy, Default)]
pub struct JinjaPromptFormatter;

impl PromptFormatter for JinjaPromptFormatter {
    fn validate(&self, config: &TokenizerConfig) -> Result<(), TokenizerError> {
        if config.has_chat_template() {
            config.validate_chat_template()?;
        }
        Ok(())
    }

    fn format_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatFormatOptions,
        config: &TokenizerConfig,
    ) -> Result<String, TokenizerError> {
        render_chat_prompt(messages, options, config)
    }
}
