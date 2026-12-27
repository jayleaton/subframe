//! Incremental UTF-8 streaming detokenizer and opt-in reasoning-block splitter.

use crate::Tokenizer;

/// Incremental UTF-8 decoder that preserves context-dependent decoder semantics
/// (SentencePiece/Metaspace, WordPiece, ByteFallback/Fuse, etc.) and reassembles
/// split multi-byte UTF-8 sequences across tokens.
#[derive(Debug, Default, Clone)]
pub struct StreamingDetokenizer {
    pending: Vec<u8>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    unflushed_tail: String,
}

impl StreamingDetokenizer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one token ID decoded via `tokenizer` and return any newly complete UTF-8 text.
    pub fn push_token(&mut self, tokenizer: &dyn Tokenizer, token: u32) -> String {
        if tokenizer.prefers_stateful_streaming() {
            return self.push_token_stateful(tokenizer, token);
        }
        let bytes = tokenizer.decode_token_bytes(token);
        self.push_bytes(&bytes)
    }

    fn push_token_stateful(&mut self, tokenizer: &dyn Tokenizer, token: u32) -> String {
        self.ids.push(token);
        let decoded = tokenizer.decode(&self.ids);
        if decoded.len() > self.prefix.len() && !decoded.ends_with('\u{FFFD}') {
            let new_text = if let Some(rest) = decoded.strip_prefix(&self.prefix) {
                rest.to_string()
            } else {
                let common = common_char_prefix_len(&self.prefix, &decoded);
                decoded[common..].to_string()
            };
            let new_prefix_index = self.ids.len().saturating_sub(self.prefix_index);
            self.ids.drain(..self.prefix_index);
            self.prefix = tokenizer.decode(&self.ids);
            self.prefix_index = new_prefix_index;
            self.unflushed_tail.clear();
            new_text
        } else {
            if let Some(rest) = decoded.strip_prefix(&self.prefix) {
                self.unflushed_tail.clear();
                self.unflushed_tail.push_str(rest);
            }
            String::new()
        }
    }

    /// Push raw bytes and emit all complete leading UTF-8 code points while buffering
    /// any trailing incomplete multi-byte sequence.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid UTF-8 prefix");
                        out.push_str(prefix);
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid_up_to + error_len);
                    } else {
                        // Incomplete multi-byte sequence at tail: keep buffered for next chunk.
                        self.pending.drain(..valid_up_to);
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flush any trailing incomplete bytes/tokens at end-of-stream with U+FFFD replacement.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        if !self.pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending));
            self.pending.clear();
        }
        if !self.unflushed_tail.is_empty() {
            out.push_str(&std::mem::take(&mut self.unflushed_tail));
        }
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        out
    }
}

fn common_char_prefix_len(a: &str, b: &str) -> usize {
    let mut len = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        len += ca.len_utf8();
    }
    len
}

/// Configured opening/closing tags for opt-in reasoning-block splitting.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ThinkTags {
    pub open: String,
    pub close: String,
}

impl ThinkTags {
    #[must_use]
    pub fn new(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            open: open.into(),
            close: close.into(),
        }
    }

    /// Standard `<think>` / `</think>` reasoning markers.
    #[must_use]
    pub fn angle_think() -> Self {
        Self::new("<think>", "</think>")
    }
}

/// Output delta emitted by `ThinkSplitter`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ThinkDelta {
    pub reasoning: String,
    pub content: String,
}

impl ThinkDelta {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

/// Streaming opt-in reasoning splitter handling arbitrary tag splits across chunks.
///
/// Defaults to disabled (pass-through): no characters are stripped or buffered unless
/// explicit [`ThinkTags`] are configured.
#[derive(Debug, Default, Clone)]
pub struct ThinkSplitter {
    tags: Option<ThinkTags>,
    in_think: bool,
    pending: String,
}

impl ThinkSplitter {
    /// Create a disabled pass-through splitter that never strips reasoning markers.
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Create an enabled splitter using explicit opening/closing tags.
    #[must_use]
    pub fn with_tags(tags: ThinkTags) -> Self {
        Self::with_tags_in_think(tags, false)
    }

    /// Create an enabled splitter with explicit initial `in_think` state (e.g. `true` when
    /// the rendered chat prompt ended with the opening `<think>` marker).
    #[must_use]
    pub fn with_tags_in_think(tags: ThinkTags, in_think: bool) -> Self {
        if tags.open.is_empty() || tags.close.is_empty() {
            return Self::disabled();
        }
        Self {
            tags: Some(tags),
            in_think,
            pending: String::new(),
        }
    }

    /// Create a splitter enabled when `tags` is `Some`, or disabled pass-through when `None`.
    #[must_use]
    pub fn from_option(tags: Option<ThinkTags>) -> Self {
        Self::from_option_in_think(tags, false)
    }

    /// Create a splitter enabled when `tags` is `Some` with explicit initial `in_think` state.
    #[must_use]
    pub fn from_option_in_think(tags: Option<ThinkTags>, in_think: bool) -> Self {
        match tags {
            Some(t) => Self::with_tags_in_think(t, in_think),
            None => Self::disabled(),
        }
    }

    /// Create a splitter using `<think>` / `</think>` markers explicitly.
    #[must_use]
    pub fn new() -> Self {
        Self::with_tags(ThinkTags::angle_think())
    }

    /// Push a newly decoded UTF-8 text chunk and receive separated reasoning/content deltas.
    pub fn push(&mut self, chunk: &str) -> ThinkDelta {
        let mut delta = ThinkDelta::default();
        if chunk.is_empty() {
            return delta;
        }
        let Some(tags) = self.tags.as_ref() else {
            delta.content.push_str(chunk);
            return delta;
        };
        let open_tag = tags.open.as_str();
        let close_tag = tags.close.as_str();
        self.pending.push_str(chunk);

        loop {
            let tag = if self.in_think { close_tag } else { open_tag };
            if let Some(pos) = self.pending.find(tag) {
                let before = self.pending[..pos].to_string();
                if self.in_think {
                    delta.reasoning.push_str(&before);
                } else {
                    delta.content.push_str(&before);
                }
                self.pending.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                continue;
            }
            let keep = trailing_tag_prefix_len(&self.pending, tag);
            let flush_len = self.pending.len() - keep;
            if flush_len > 0 {
                let flushed = self.pending[..flush_len].to_string();
                if self.in_think {
                    delta.reasoning.push_str(&flushed);
                } else {
                    delta.content.push_str(&flushed);
                }
                self.pending.drain(..flush_len);
            }
            break;
        }
        delta
    }

    /// Flush any buffered partial tag text at end-of-stream.
    pub fn finish(&mut self) -> ThinkDelta {
        let mut delta = ThinkDelta::default();
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            if self.in_think {
                delta.reasoning.push_str(&tail);
            } else {
                delta.content.push_str(&tail);
            }
        }
        delta
    }
}

/// One-shot opt-in reasoning separation for non-streaming responses.
///
/// When `tags` is `None`, returns `(None, text.to_string())` with zero modifications.
#[must_use]
pub fn split_think_with_tags(text: &str, tags: Option<&ThinkTags>) -> (Option<String>, String) {
    split_think_with_tags_in_think(text, tags, false)
}

/// One-shot reasoning separation with explicit `initial_in_think` state (e.g. `true` when
/// the rendered chat prompt opened the reasoning block).
#[must_use]
pub fn split_think_with_tags_in_think(
    text: &str,
    tags: Option<&ThinkTags>,
    initial_in_think: bool,
) -> (Option<String>, String) {
    let Some(tags) = tags else {
        return (None, text.to_string());
    };
    let mut splitter = ThinkSplitter::with_tags_in_think(tags.clone(), initial_in_think);
    let mut d1 = splitter.push(text);
    let d2 = splitter.finish();
    d1.reasoning.push_str(&d2.reasoning);
    d1.content.push_str(&d2.content);
    let reasoning = if d1.reasoning.is_empty() {
        None
    } else {
        Some(d1.reasoning)
    };
    (reasoning, d1.content)
}

/// One-shot `<think>...</think>` separation helper when angle-bracket markers are explicitly desired.
#[must_use]
pub fn split_think(text: &str) -> (Option<String>, String) {
    split_think_with_tags(text, Some(&ThinkTags::angle_think()))
}

fn trailing_tag_prefix_len(buf: &str, tag: &str) -> usize {
    let max_check = buf.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if buf.is_char_boundary(buf.len() - len) && tag.starts_with(&buf[buf.len() - len..]) {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_detokenizer_reassembles_split_multibyte_utf8() {
        let mut detok = StreamingDetokenizer::new();
        let emoji = "🚀".as_bytes();
        assert_eq!(detok.push_bytes(&emoji[..2]), "");
        assert_eq!(detok.push_bytes(&emoji[2..3]), "");
        assert_eq!(detok.push_bytes(&emoji[3..]), "🚀");
        assert_eq!(detok.finish(), "");
    }

    #[test]
    fn disabled_think_splitter_passes_think_tags_through_unchanged() {
        let sample = "Explain <think>step one</think> in detail.";
        let (r, c) = split_think_with_tags(sample, None);
        assert_eq!(r, None);
        assert_eq!(c, sample);

        let mut splitter = ThinkSplitter::disabled();
        let d1 = splitter.push("Explain <thi");
        let d2 = splitter.push("nk>step one</think> in detail.");
        let d3 = splitter.finish();
        assert!(d1.reasoning.is_empty() && d2.reasoning.is_empty() && d3.reasoning.is_empty());
        assert_eq!(
            format!("{}{}{}", d1.content, d2.content, d3.content),
            sample
        );
    }

    #[test]
    fn think_splitter_handles_fragmented_tags_and_custom_markers() {
        let mut splitter = ThinkSplitter::with_tags(ThinkTags::angle_think());
        let mut reasoning = String::new();
        let mut content = String::new();
        for piece in [
            "pre ",
            "<thi",
            "nk>step ",
            "one</th",
            "ink>final ",
            "answer",
        ] {
            let d = splitter.push(piece);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let tail = splitter.finish();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        assert_eq!(reasoning, "step one");
        assert_eq!(content, "pre final answer");

        let custom = ThinkTags::new("[THINK]", "[/THINK]");
        let (r, c) = split_think_with_tags("[THINK]draft[/THINK]done", Some(&custom));
        assert_eq!(r.as_deref(), Some("draft"));
        assert_eq!(c, "done");
    }

    #[test]
    fn think_splitter_handles_multibyte_utf8_custom_tags_across_chunks() {
        // Multi-byte CJK tags with ASCII surrounding text: `buf.len() - 1` is a char
        // boundary in `buf` even when byte index 1 is mid-character in `tag`.
        let cjk_tags = ThinkTags::new("《思考》", "《/思考》");
        let mut splitter = ThinkSplitter::with_tags(cjk_tags);
        let mut reasoning = String::new();
        let mut content = String::new();
        for piece in [
            "abc ", "《思", "考》", "inner ", "step", "《/思", "考》", "xyz",
        ] {
            let d = splitter.push(piece);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let tail = splitter.finish();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        assert_eq!(reasoning, "inner step");
        assert_eq!(content, "abc xyz");

        // Single 4-byte emoji markers split around ASCII content must never panic.
        let emoji_tags = ThinkTags::new("🧠", "🔚");
        let mut sp2 = ThinkSplitter::with_tags(emoji_tags);
        let mut r2 = String::new();
        let mut c2 = String::new();
        for piece in ["hello ", "🧠", "thought", "🔚", " world"] {
            let d = sp2.push(piece);
            r2.push_str(&d.reasoning);
            c2.push_str(&d.content);
        }
        let tail2 = sp2.finish();
        r2.push_str(&tail2.reasoning);
        c2.push_str(&tail2.content);
        assert_eq!(r2, "thought");
        assert_eq!(c2, "hello  world");
    }

    #[test]
    fn split_think_handles_plain_and_reasoning_text() {
        let (r, c) = split_think("<think>plan</think>answer");
        assert_eq!(r.as_deref(), Some("plan"));
        assert_eq!(c, "answer");

        let (r2, c2) = split_think("plain text");
        assert_eq!(r2, None);
        assert_eq!(c2, "plain text");
    }

    #[test]
    fn think_splitter_handles_prompt_opened_think_state() {
        let tags = ThinkTags::angle_think();
        let (r, c) = split_think_with_tags_in_think(
            "internal chain of thought</think>\nFinal answer.",
            Some(&tags),
            true,
        );
        assert_eq!(r.as_deref(), Some("internal chain of thought"));
        assert_eq!(c, "\nFinal answer.");
        assert!(!c.contains("</think>"));

        let mut sp = ThinkSplitter::with_tags_in_think(tags, true);
        let mut reasoning = String::new();
        let mut content = String::new();
        for piece in ["step ", "1</th", "ink>clean ", "reply"] {
            let d = sp.push(piece);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let tail = sp.finish();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        assert_eq!(reasoning, "step 1");
        assert_eq!(content, "clean reply");
        assert!(!content.contains("</think>"));
    }
}
