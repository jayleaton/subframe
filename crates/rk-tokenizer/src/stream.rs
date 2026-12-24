//! Incremental UTF-8 streaming detokenizer and `<think>...</think>` reasoning splitter.

use crate::Tokenizer;

/// Incremental UTF-8 decoder that buffers split multi-byte UTF-8 sequences across tokens.
#[derive(Debug, Default, Clone)]
pub struct StreamingDetokenizer {
    pending: Vec<u8>,
}

impl StreamingDetokenizer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one token ID decoded via `tokenizer` and return any newly complete UTF-8 text.
    pub fn push_token(&mut self, tokenizer: &dyn Tokenizer, token: u32) -> String {
        let bytes = tokenizer.decode_token_bytes(token);
        self.push_bytes(&bytes)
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
                        // SAFETY: `from_utf8` verified `..valid_up_to` is valid UTF-8.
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

    /// Flush any trailing incomplete bytes at end-of-stream with U+FFFD replacement.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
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

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";

/// Streaming `<think>...</think>` splitter handling arbitrary tag splits across chunks.
#[derive(Debug, Default, Clone)]
pub struct ThinkSplitter {
    in_think: bool,
    pending: String,
}

impl ThinkSplitter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a newly decoded UTF-8 text chunk and receive separated reasoning/content deltas.
    pub fn push(&mut self, chunk: &str) -> ThinkDelta {
        let mut delta = ThinkDelta::default();
        if chunk.is_empty() {
            return delta;
        }
        self.pending.push_str(chunk);

        loop {
            let tag = if self.in_think { CLOSE_TAG } else { OPEN_TAG };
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

/// One-shot `<think>...</think>` separation for non-streaming responses.
#[must_use]
pub fn split_think(text: &str) -> (Option<String>, String) {
    let mut splitter = ThinkSplitter::new();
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

fn trailing_tag_prefix_len(buf: &str, tag: &str) -> usize {
    let max_check = buf.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if buf.is_char_boundary(buf.len() - len) && buf.ends_with(&tag[..len]) {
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
    fn think_splitter_handles_fragmented_tags_across_chunks() {
        let mut splitter = ThinkSplitter::new();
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
}
