//! Offline tokenization (`tokenizers`), Jinja2 chat template rendering (`minijinja`),
//! incremental UTF-8 detokenization, and opt-in reasoning-content splitting outside the hot path.

pub mod chat_template;
pub mod hf;
mod jinja_compat;
pub mod prompt_formatter;
pub mod stream;
mod strftime;

pub use chat_template::{
    ChatFormatOptions, ChatMessage, DEFAULT_MOCK_CHAT_TEMPLATE, TokenizerConfig, ToolCallRef,
    ToolFunctionRef, render_chat_prompt,
};
pub use hf::HfTokenizer;
pub use prompt_formatter::{JinjaPromptFormatter, PromptFormatter};
pub use stream::{
    StreamingDetokenizer, ThinkDelta, ThinkSplitter, ThinkTags, split_think, split_think_with_tags,
    split_think_with_tags_in_think,
};

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::OnceLock;

/// Minimal tokenizer contract implemented by HuggingFace `tokenizers` and mock adapters.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Optional byte-offset token spans `(token_id, start_byte, end_byte)` for `text`.
    /// Implementations that cannot report offsets return `None`; callers fall back to
    /// prefix tokenization.
    fn encode_with_offsets(&self, _text: &str) -> Option<Vec<(u32, usize, usize)>> {
        None
    }

    fn decode(&self, tokens: &[u32]) -> String;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;

    /// All EOS/stop token IDs recognized by this tokenizer (primary EOS plus any
    /// additional EOS IDs from `tokenizer_config.json` or `generation_config.json`).
    fn eos_token_ids(&self) -> Vec<u32> {
        vec![self.eos_token_id()]
    }

    /// Look up the numeric token ID for an exact vocabulary or added special token string.
    fn token_id(&self, _token: &str) -> Option<u32> {
        None
    }

    /// Optional beginning-of-sequence token ID.
    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    /// Whether raw text completions should prepend `bos_token_id()` when not already present.
    fn add_bos_token(&self) -> bool {
        false
    }

    /// Built-in Jinja2 chat template for synthetic mock tokenizers only. Real tokenizers
    /// return `None` so missing templates always fail closed.
    fn mock_chat_template(&self) -> Option<&'static str> {
        None
    }

    /// Decode a single token to raw UTF-8/byte payload for incremental streaming.
    fn decode_token_bytes(&self, token: u32) -> Vec<u8> {
        self.decode(&[token]).into_bytes()
    }

    /// Returns true when incremental streaming should decode via a stateful sliding token
    /// window (`decode`) rather than independent per-token bytes (e.g., Metaspace/Strip,
    /// WordPiece, ByteFallback/Fuse, or composite `Sequence` decoders).
    fn prefers_stateful_streaming(&self) -> bool {
        false
    }
}

/// Errors produced when loading offline tokenizer definitions or rendering chat templates.
#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Parse(String),
    Unsupported(String),
    ChatTemplate(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "tokenizer I/O error: {err}"),
            Self::Json(err) => write!(f, "tokenizer JSON parse error: {err}"),
            Self::Parse(msg) => write!(f, "tokenizer parse error: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported tokenizer definition: {msg}"),
            Self::ChatTemplate(msg) => write!(f, "chat template error: {msg}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

/// Byte-level reference tokenizer for offline shell tests without external vocab files.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter_map(|&id| u8::try_from(id).ok())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        257
    }

    fn eos_token_id(&self) -> u32 {
        256
    }

    fn decode_token_bytes(&self, token: u32) -> Vec<u8> {
        u8::try_from(token).map(|b| vec![b]).unwrap_or_default()
    }
}

const MOCK_VOCAB_SIZE: usize = 32_768;
const MOCK_EOS_TOKEN_ID: u32 = 32_767;
const MOCK_WORD_BASE: u32 = 256;

const MOCK_WORDS: &[&str] = &[
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "return",
    "value",
    "token",
    "batch",
    "cache",
    "state",
    "model",
    "layer",
    "graph",
    "kernel",
    "memory",
    "stream",
    "server",
    "client",
    "prompt",
    "output",
    "prefix",
    "suffix",
    "index",
    "table",
    "vector",
    "matrix",
    "harbor",
    "basin",
    "lumen",
    "orbit",
    "grove",
    "pine",
    "quay",
    "ridge",
    "amber",
    "flint",
    "anchor",
    "beacon",
    "cinder",
    "delta",
    "ember",
    "fjord",
    "granite",
    "ivory",
    "jasper",
    "ok",
    "true",
    "false",
    "null",
    "none",
    "user",
    "system",
    "assistant",
    "tool",
    "function",
    "path",
    "read",
    "write",
    "list",
    "check",
    "ready",
    "result",
    "config",
    "service",
    "worker",
    "port",
    "strict",
    "blue",
    "canary",
    "python",
    "rust",
    "code",
    "test",
    "step",
    "slot",
    "page",
    "block",
    "count",
    "total",
    "mean",
    "peak",
    "rate",
    "time",
    "fast",
    "clean",
    "exact",
    "valid",
    "error",
    "parse",
    "build",
    "run",
    "load",
    "save",
    "open",
    "close",
    "next",
    "prev",
    "first",
    "last",
    "short",
    "long",
    "cold",
    "warm",
    "fresh",
    "copy",
    "clone",
    "commit",
    "replay",
    "draft",
    "verify",
    "accept",
    "reject",
    "limit",
    "budget",
    "metric",
    "sample",
    "seed",
    "score",
    "guard",
    "alpha",
    "beta",
    "gamma",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "omega",
    "segment",
    "session",
    "context",
    "digest",
    "follow",
    "confirm",
    "reply",
    "hello",
    "world",
    "summary",
    "data",
    "file",
    "line",
    "text",
    "json",
    "http",
    "status",
    "health",
    "version",
    "format",
];

fn mock_word_lookup() -> &'static HashMap<&'static str, u32> {
    static MAP: OnceLock<HashMap<&'static str, u32>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::with_capacity(MOCK_WORDS.len());
        for (idx, &word) in MOCK_WORDS.iter().enumerate() {
            map.insert(word, MOCK_WORD_BASE + idx as u32);
        }
        map
    })
}

/// Deterministic 32,768-vocab tokenizer aligned with `rk-mock-core`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MockTokenizer;

impl Tokenizer for MockTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let lookup = mock_word_lookup();
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2 + 1);
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let word = &text[start..i];
                if let Some(&id) = lookup.get(word) {
                    out.push(id);
                } else {
                    out.extend(word.bytes().map(u32::from));
                }
            } else {
                out.push(u32::from(bytes[i]));
                i += 1;
            }
        }
        out
    }

    fn encode_with_offsets(&self, text: &str) -> Option<Vec<(u32, usize, usize)>> {
        let lookup = mock_word_lookup();
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2 + 1);
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let word = &text[start..i];
                if let Some(&id) = lookup.get(word) {
                    out.push((id, start, i));
                } else {
                    for (offset, b) in word.bytes().enumerate() {
                        out.push((u32::from(b), start + offset, start + offset + 1));
                    }
                }
            } else {
                out.push((u32::from(bytes[i]), i, i + 1));
                i += 1;
            }
        }
        Some(out)
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &tok in tokens {
            bytes.extend_from_slice(&self.decode_token_bytes(tok));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        MOCK_VOCAB_SIZE
    }

    fn eos_token_id(&self) -> u32 {
        MOCK_EOS_TOKEN_ID
    }

    fn mock_chat_template(&self) -> Option<&'static str> {
        Some(DEFAULT_MOCK_CHAT_TEMPLATE)
    }

    fn decode_token_bytes(&self, token: u32) -> Vec<u8> {
        if token == MOCK_EOS_TOKEN_ID {
            return Vec::new();
        }
        if token < MOCK_WORD_BASE {
            return vec![token as u8];
        }
        let offset = (token - MOCK_WORD_BASE) as usize;
        if let Some(&word) = MOCK_WORDS.get(offset) {
            return word.as_bytes().to_vec();
        }
        let word = MOCK_WORDS[offset % MOCK_WORDS.len()];
        let mut buf = Vec::with_capacity(word.len() + 1);
        buf.push(b' ');
        buf.extend_from_slice(word.as_bytes());
        buf
    }
}

/// Load a tokenizer from a model directory containing `tokenizer.json` (or fallback
/// `tokenizer-compat/tokenizer.json`, plus optional `tokenizer_config.json`,
/// `chat_template.jinja`, `generation_config.json`, `config.json`), returning both
/// the tokenizer and config.
pub fn load_from_dir(
    dir: impl AsRef<Path>,
) -> Result<(Box<dyn Tokenizer>, TokenizerConfig), TokenizerError> {
    load_from_dir_with_extra(dir.as_ref(), None)
}

/// Load a tokenizer from either a directory or a direct `tokenizer.json` file path.
pub fn load_from_path(
    path: impl AsRef<Path>,
) -> Result<(Box<dyn Tokenizer>, TokenizerConfig), TokenizerError> {
    load_from_path_with_model_dir(path.as_ref(), None)
}

/// Load a tokenizer from an explicit directory or `tokenizer.json` file path, merging
/// sibling metadata (`chat_template.jinja`, `generation_config.json`, `config.json`) from
/// `model_dir` when absent from the tokenizer's own directory.
pub fn load_from_path_with_model_dir(
    path: impl AsRef<Path>,
    model_dir: Option<&Path>,
) -> Result<(Box<dyn Tokenizer>, TokenizerConfig), TokenizerError> {
    let path = path.as_ref();
    if path.is_dir() {
        return load_from_dir_with_extra(path, model_dir);
    }
    if path.is_file() {
        let tok_dir = path.parent();
        let mut config = load_config_for_dirs(tok_dir, model_dir)?;
        let tok = HfTokenizer::from_file(path, &config)?;
        finalize_loaded_config(&mut config, &tok);
        return Ok((Box::new(tok), config));
    }
    Err(TokenizerError::Unsupported(format!(
        "tokenizer path does not exist: {}",
        path.display()
    )))
}

fn load_from_dir_with_extra(
    dir: &Path,
    extra_dir: Option<&Path>,
) -> Result<(Box<dyn Tokenizer>, TokenizerConfig), TokenizerError> {
    let root_tok = dir.join("tokenizer.json");
    if root_tok.is_file() {
        let mut config = load_config_for_dirs(Some(dir), extra_dir)?;
        let tok = HfTokenizer::from_file(&root_tok, &config)?;
        finalize_loaded_config(&mut config, &tok);
        return Ok((Box::new(tok), config));
    }

    let compat_dir = dir.join("tokenizer-compat");
    let compat_tok = compat_dir.join("tokenizer.json");
    if compat_tok.is_file() {
        eprintln!(
            "subframe: root tokenizer.json absent in {}; using {}",
            dir.display(),
            compat_tok.display()
        );
        let mut config = load_config_for_dirs(Some(&compat_dir), Some(dir))?;
        if let Some(extra) = extra_dir
            && extra != dir
            && extra != compat_dir
        {
            config.load_siblings_from_dir(extra)?;
        }
        let tok = HfTokenizer::from_file(&compat_tok, &config)?;
        finalize_loaded_config(&mut config, &tok);
        return Ok((Box::new(tok), config));
    }

    Err(TokenizerError::Unsupported(format!(
        "no tokenizer.json (or tokenizer-compat/tokenizer.json) found in {} — pass `--tokenizer <path>` to specify a tokenizer directory or tokenizer.json file",
        dir.display()
    )))
}

fn load_config_for_dirs(
    primary: Option<&Path>,
    fallback: Option<&Path>,
) -> Result<TokenizerConfig, TokenizerError> {
    let primary_cfg = primary.map(|d| d.join("tokenizer_config.json"));
    let fallback_cfg = fallback.map(|d| d.join("tokenizer_config.json"));
    let mut config = if let Some(p) = primary_cfg.as_deref()
        && p.is_file()
    {
        TokenizerConfig::from_file(p)?
    } else if let Some(f) = fallback_cfg.as_deref()
        && f.is_file()
    {
        TokenizerConfig::from_file(f)?
    } else {
        TokenizerConfig::without_template()
    };
    if let Some(d) = primary {
        config.load_siblings_from_dir(d)?;
    }
    if let Some(d) = fallback
        && Some(d) != primary
    {
        config.load_siblings_from_dir(d)?;
    }
    Ok(config)
}

fn finalize_loaded_config(config: &mut TokenizerConfig, tok: &HfTokenizer) {
    if config.think_tags.is_none()
        && tok.token_id("<think>").is_some()
        && tok.token_id("</think>").is_some()
    {
        config.think_tags = Some(ThinkTags::angle_think());
    }
    if config.add_bos_token_explicit().is_none() && tok.add_bos_token() {
        config.add_bos_token = true;
    }
    if config.bos_token_id.is_none() {
        config.bos_token_id = tok.bos_token_id();
    }
    for id in tok.eos_token_ids() {
        if !config.eos_token_ids.contains(&id) {
            config.eos_token_ids.push(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_round_trips_utf8() {
        let tok = ByteTokenizer;
        let ids = tok.encode("subframe");
        assert_eq!(tok.decode(&ids), "subframe");
        assert_eq!(tok.eos_token_id(), 256);
    }

    #[test]
    fn mock_tokenizer_round_trips_and_preserves_prefix() {
        let tok = MockTokenizer;
        let sample = "system: harbor basin lumen\nuser: Write Python code for 17*23 — café!";
        let ids = tok.encode(sample);
        assert_eq!(tok.decode(&ids), sample);

        let extended = format!("{sample}\nassistant: ready");
        let ext_ids = tok.encode(&extended);
        assert!(ext_ids.starts_with(&ids));
        assert_eq!(tok.vocab_size(), 32_768);
        assert_eq!(tok.eos_token_id(), 32_767);
    }

    #[test]
    fn mock_tokenizer_decodes_all_valid_vocab_ids_cleanly() {
        let tok = MockTokenizer;
        let ids: Vec<u32> = (256..4096).step_by(37).collect();
        let text = tok.decode(&ids);
        assert!(!text.is_empty());
        assert!(!text.contains("[TOOL_CALLS]"));
        assert!(!text.contains("<tool_call>"));
    }
}
