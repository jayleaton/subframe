//! Streaming and buffered multi-channel answer-header stripper (`<|start|>assistant to=user<|message|>`,
//! start-of-stream `to=user<|message|>`, and closing `<|eom|>`).
//!
//! Runs inside [`crate::DefaultOutputCodec`] independently of `allow_tools` so plain-text answers
//! never leak channel routing headers while non-`user` channels (such as tool channels) and
//! unknown or truncated framing pass through verbatim.

use crate::tools_scan::leading_ascii_ws;

const START_TAG: &str = "<|start|>";
const EOM_TAG: &str = "<|eom|>";
const MSG_TAG: &str = "<|message|>";
const MAX_START_WS_HOLD: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderMatch {
    Invalid,
    Incomplete,
    Complete(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Normal,
    /// Holding a `<|eom|>` seen outside an open user channel until we know whether a
    /// `<|start|>assistant to=user<|message|>` header immediately follows it.
    PendingEom {
        raw: String,
    },
    /// Holding a candidate user-channel header (`<|start|>...` or start-of-stream `to=...`).
    InHeader {
        raw: String,
        at_start_to: bool,
    },
}

/// Incremental multi-channel answer-header stripper with exact streaming/buffered parity.
#[derive(Debug)]
pub struct ChannelFramingStripper {
    state: State,
    buf: String,
    at_stream_start: bool,
    in_user_channel: bool,
}

impl Default for ChannelFramingStripper {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelFramingStripper {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: State::Normal,
            buf: String::new(),
            at_stream_start: true,
            in_user_channel: false,
        }
    }

    /// Push the next visible text fragment and return text with user-channel headers stripped.
    #[must_use]
    pub fn push(&mut self, piece: &str) -> String {
        if piece.is_empty() {
            return String::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    /// Flush any held trailing bytes at end-of-stream (incomplete headers are preserved verbatim).
    #[must_use]
    pub fn finish(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, is_final: bool) -> String {
        let mut out = String::new();
        loop {
            let state = std::mem::replace(&mut self.state, State::Normal);
            let keep_going = match state {
                State::Normal => self.handle_normal(is_final, &mut out),
                State::PendingEom { raw } => self.handle_pending_eom(raw, is_final, &mut out),
                State::InHeader { raw, at_start_to } => {
                    self.handle_in_header(raw, at_start_to, is_final, &mut out)
                }
            };
            if !keep_going {
                break;
            }
        }
        out
    }

    fn handle_normal(&mut self, is_final: bool, out: &mut String) -> bool {
        if self.at_stream_start {
            let ws = leading_ascii_ws(&self.buf);
            let tail = &self.buf[ws..];
            if tail.is_empty() {
                if is_final {
                    out.push_str(&self.buf);
                    self.buf.clear();
                    self.at_stream_start = false;
                    return false;
                }
                if ws <= MAX_START_WS_HOLD {
                    return false;
                }
                self.at_stream_start = false;
            } else if tail.starts_with("to=") {
                let raw = self.buf[..ws + 3].to_string();
                self.buf.drain(..ws + 3);
                self.at_stream_start = false;
                self.state = State::InHeader {
                    raw,
                    at_start_to: true,
                };
                return true;
            } else if !is_final && "to=".starts_with(tail) {
                return false;
            } else {
                self.at_stream_start = false;
            }
        }

        if let Some((pos, tag)) = find_earliest_tag(&self.buf) {
            out.push_str(&self.buf[..pos]);
            self.buf.drain(..pos + tag.len());
            if tag == START_TAG {
                self.state = State::InHeader {
                    raw: START_TAG.to_string(),
                    at_start_to: false,
                };
            } else if self.in_user_channel {
                // Closing `<|eom|>` of an active stripped user channel.
                self.in_user_channel = false;
            } else {
                self.state = State::PendingEom {
                    raw: EOM_TAG.to_string(),
                };
            }
            return true;
        }

        if is_final {
            out.push_str(&self.buf);
            self.buf.clear();
        } else {
            let hold = longest_tag_hold_suffix(&self.buf);
            let emit_len = self.buf.len() - hold;
            if emit_len > 0 {
                out.push_str(&self.buf[..emit_len]);
                self.buf.drain(..emit_len);
            }
        }
        false
    }

    fn handle_pending_eom(&mut self, mut raw: String, is_final: bool, out: &mut String) -> bool {
        let ws = leading_ascii_ws(&self.buf);
        let tail = &self.buf[ws..];
        if tail.is_empty() {
            if is_final {
                out.push_str(&raw);
                out.push_str(&self.buf);
                self.buf.clear();
                return false;
            }
            if ws <= MAX_START_WS_HOLD {
                self.state = State::PendingEom { raw };
                return false;
            }
            out.push_str(&raw);
            return true;
        }
        if tail.starts_with(START_TAG) {
            raw.push_str(&self.buf[..ws + START_TAG.len()]);
            self.buf.drain(..ws + START_TAG.len());
            self.state = State::InHeader {
                raw,
                at_start_to: false,
            };
            return true;
        }
        if !is_final && START_TAG.starts_with(tail) {
            self.state = State::PendingEom { raw };
            return false;
        }
        out.push_str(&raw);
        true
    }

    fn handle_in_header(
        &mut self,
        raw: String,
        at_start_to: bool,
        is_final: bool,
        out: &mut String,
    ) -> bool {
        match match_user_header_tail(&self.buf, at_start_to) {
            HeaderMatch::Complete(consumed) => {
                self.buf.drain(..consumed);
                self.in_user_channel = true;
                true
            }
            HeaderMatch::Incomplete => {
                if is_final {
                    out.push_str(&raw);
                    out.push_str(&self.buf);
                    self.buf.clear();
                    false
                } else {
                    self.state = State::InHeader { raw, at_start_to };
                    false
                }
            }
            HeaderMatch::Invalid => {
                out.push_str(&raw);
                true
            }
        }
    }
}

/// Strip user-channel answer framing from a complete buffered visible string.
#[must_use]
pub fn strip_channel_framing(text: &str) -> String {
    let mut stripper = ChannelFramingStripper::new();
    let mut out = stripper.push(text);
    out.push_str(&stripper.finish());
    out
}

fn find_earliest_tag(s: &str) -> Option<(usize, &'static str)> {
    match (s.find(START_TAG), s.find(EOM_TAG)) {
        (Some(a), Some(b)) => {
            if a <= b {
                Some((a, START_TAG))
            } else {
                Some((b, EOM_TAG))
            }
        }
        (Some(a), None) => Some((a, START_TAG)),
        (None, Some(b)) => Some((b, EOM_TAG)),
        (None, None) => None,
    }
}

fn longest_tag_hold_suffix(s: &str) -> usize {
    let mut best = 0usize;
    for tag in [START_TAG, EOM_TAG] {
        let max_len = s.len().min(tag.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if s.is_char_boundary(s.len() - len) && tag.starts_with(&s[s.len() - len..]) {
                best = best.max(len);
                break;
            }
        }
    }
    best
}

fn match_literal(s: &str, pos: &mut usize, lit: &str) -> HeaderMatch {
    let rest = &s[*pos..];
    if rest.starts_with(lit) {
        *pos += lit.len();
        HeaderMatch::Complete(*pos)
    } else if lit.starts_with(rest) {
        HeaderMatch::Incomplete
    } else {
        HeaderMatch::Invalid
    }
}

/// Match `assistant<ws>to=user<|message|>` (when `at_start_to == false`) or `user<|message|>`
/// (when `at_start_to == true`).
fn match_user_header_tail(s: &str, at_start_to: bool) -> HeaderMatch {
    let mut pos = 0usize;
    if !at_start_to {
        match match_literal(s, &mut pos, "assistant") {
            HeaderMatch::Complete(_) => {}
            other => return other,
        }
        if pos == s.len() {
            return HeaderMatch::Incomplete;
        }
        let ws = leading_ascii_ws(&s[pos..]);
        if ws == 0 {
            return HeaderMatch::Invalid;
        }
        pos += ws;
        if pos == s.len() {
            return HeaderMatch::Incomplete;
        }
        match match_literal(s, &mut pos, "to=") {
            HeaderMatch::Complete(_) => {}
            other => return other,
        }
    }
    match match_literal(s, &mut pos, "user") {
        HeaderMatch::Complete(_) => {}
        other => return other,
    }
    let ws = leading_ascii_ws(&s[pos..]);
    pos += ws;
    if pos == s.len() {
        return HeaderMatch::Incomplete;
    }
    match_literal(s, &mut pos, MSG_TAG)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_chunked(input: &str, chunk_size: usize) -> String {
        let mut s = ChannelFramingStripper::new();
        let mut out = String::new();
        let bytes = input.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut end = (i + chunk_size).min(bytes.len());
            while end < bytes.len() && !input.is_char_boundary(end) {
                end += 1;
            }
            out.push_str(&s.push(&input[i..end]));
            i = end;
        }
        out.push_str(&s.finish());
        out
    }

    #[test]
    fn strips_user_channel_header_and_closing_eom_across_chunk_sizes() {
        let cases = [
            (
                "<|start|>assistant to=user<|message|>NOT STATED",
                "NOT STATED",
            ),
            (
                "<|start|>assistant to=user<|message|>NOT STATED<|eom|>",
                "NOT STATED",
            ),
            ("to=user<|message|>Paris<|eom|>", "Paris"),
            ("  to=user<|message|>42", "42"),
            (
                "<|eom|>\n<|start|>assistant to=user<|message|>Hello<|eom|>",
                "Hello",
            ),
            (
                "<|start|>assistant to=user<|message|>Part 1.<|eom|><|start|>assistant to=read_file<|message|><tool_call>{}</tool_call><|eom|>",
                "Part 1.<|start|>assistant to=read_file<|message|><tool_call>{}</tool_call><|eom|>",
            ),
            // Non-user channel and malformed/truncated headers pass through verbatim.
            (
                "<|start|>assistant to=read_file<|message|>raw",
                "<|start|>assistant to=read_file<|message|>raw",
            ),
            ("<|start|>assistant to=user", "<|start|>assistant to=user"),
            ("plain text without framing", "plain text without framing"),
            ("<|eom|>stray text", "<|eom|>stray text"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                strip_channel_framing(input),
                expected,
                "buffered: {input:?}"
            );
            for chunk in [1, 2, 3, 5, 7, 13] {
                assert_eq!(
                    run_chunked(input, chunk),
                    expected,
                    "chunk={chunk} input={input:?}"
                );
            }
        }
    }
}
