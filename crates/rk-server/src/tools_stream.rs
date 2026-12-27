//! Streaming and string-aware tool-call block parser shared by SSE and buffered responses.

use crate::tools::{ToolCallOutput, parse_tool_payload_strict};

const START_AND_SPECIAL_TAGS: &[&str] = &[
    "<tool_call>",
    "<function=",
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|tool_call|>",
    "<|tool_calls_section_begin|>",
];

/// Incremental output chunk emitted by [`StreamingToolParser`].
#[derive(Debug, Default, PartialEq, Eq)]
pub struct StreamToolDelta {
    pub content: String,
    pub tool_calls: Vec<(usize, ToolCallOutput)>,
}

impl StreamToolDelta {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.tool_calls.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Normal,
    InXmlToolCall,
    InXmlFunction,
    InBracketToolCalls,
    AfterBracketToolCalls,
}

/// Incremental parser extracting validated `<tool_call>`, `<function=...>`, and `[TOOL_CALLS]`
/// blocks across arbitrary chunk boundaries while preserving raw text on malformed or unclosed blocks.
#[derive(Debug)]
pub struct StreamingToolParser {
    allow_tools: bool,
    state: ParserState,
    buf: String,
    next_call_index: usize,
    extracted_any: bool,
}

impl StreamingToolParser {
    #[must_use]
    pub fn new(allow_tools: bool) -> Self {
        Self {
            allow_tools,
            state: ParserState::Normal,
            buf: String::new(),
            next_call_index: 0,
            extracted_any: false,
        }
    }

    #[must_use]
    pub fn has_tool_calls(&self) -> bool {
        self.extracted_any
    }

    /// Push the next visible text fragment and return content plus any validated tool calls.
    #[must_use]
    pub fn push(&mut self, piece: &str) -> StreamToolDelta {
        if !self.allow_tools {
            return StreamToolDelta {
                content: piece.to_string(),
                tool_calls: Vec::new(),
            };
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    /// Flush any buffered tail at end-of-stream (unclosed tool blocks are preserved as content).
    #[must_use]
    pub fn finish(&mut self) -> StreamToolDelta {
        if !self.allow_tools {
            return StreamToolDelta::default();
        }
        self.drain(true)
    }

    fn drain(&mut self, is_final: bool) -> StreamToolDelta {
        let mut out = StreamToolDelta::default();
        loop {
            match self.state {
                ParserState::Normal => {
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, START_AND_SPECIAL_TAGS) {
                        out.content.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + tag.len());
                        match tag {
                            "<tool_call>" => self.state = ParserState::InXmlToolCall,
                            "<function=" => self.state = ParserState::InXmlFunction,
                            "[TOOL_CALLS]" => self.state = ParserState::InBracketToolCalls,
                            _ => {}
                        }
                        continue;
                    }
                    if is_final {
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                    } else {
                        let hold = longest_tag_prefix(&self.buf, START_AND_SPECIAL_TAGS);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            out.content.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                    }
                    break;
                }
                ParserState::InXmlToolCall => {
                    if let Some(end) =
                        find_close_tag_outside_json_strings(&self.buf, "</tool_call>")
                    {
                        let raw_payload = self.buf[..end].to_string();
                        self.buf.drain(..end + "</tool_call>".len());
                        if !parse_tool_payload_strict(
                            raw_payload.trim(),
                            &mut self.next_call_index,
                            &mut out.tool_calls,
                        ) {
                            out.content.push_str("<tool_call>");
                            out.content.push_str(&raw_payload);
                            out.content.push_str("</tool_call>");
                        }
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if is_final {
                        out.content.push_str("<tool_call>");
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                        self.state = ParserState::Normal;
                    }
                    break;
                }
                ParserState::InXmlFunction => {
                    if let Some(end) = self.buf.find("</function>") {
                        let block = format!("<function={}</function>", &self.buf[..end]);
                        self.buf.drain(..end + "</function>".len());
                        if !parse_tool_payload_strict(
                            &block,
                            &mut self.next_call_index,
                            &mut out.tool_calls,
                        ) {
                            out.content.push_str(&block);
                        }
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if is_final {
                        out.content.push_str("<function=");
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                        self.state = ParserState::Normal;
                    }
                    break;
                }
                ParserState::InBracketToolCalls => {
                    let ws = leading_ascii_ws(&self.buf);
                    if ws == self.buf.len() {
                        if is_final {
                            out.content.push_str("[TOOL_CALLS]");
                            out.content.push_str(&self.buf);
                            self.buf.clear();
                            self.state = ParserState::Normal;
                        }
                        break;
                    }
                    match scan_json_container_end(&self.buf[ws..]) {
                        JsonScan::NotJson => {
                            out.content.push_str("[TOOL_CALLS]");
                            self.state = ParserState::Normal;
                            continue;
                        }
                        JsonScan::Incomplete => {
                            if is_final {
                                out.content.push_str("[TOOL_CALLS]");
                                out.content.push_str(&self.buf);
                                self.buf.clear();
                                self.state = ParserState::Normal;
                            }
                            break;
                        }
                        JsonScan::Complete(rel_end) => {
                            let abs_end = ws + rel_end;
                            let json_slice = self.buf[ws..abs_end].to_string();
                            let valid = parse_tool_payload_strict(
                                &json_slice,
                                &mut self.next_call_index,
                                &mut out.tool_calls,
                            );
                            if valid {
                                self.buf.drain(..abs_end);
                                self.state = ParserState::AfterBracketToolCalls;
                            } else {
                                out.content.push_str("[TOOL_CALLS]");
                                out.content.push_str(&self.buf[..abs_end]);
                                self.buf.drain(..abs_end);
                                self.state = ParserState::Normal;
                            }
                            continue;
                        }
                    }
                }
                ParserState::AfterBracketToolCalls => {
                    let ws = leading_ascii_ws(&self.buf);
                    let tail = &self.buf[ws..];
                    if tail.starts_with("[/TOOL_CALLS]") {
                        self.buf.drain(..ws + "[/TOOL_CALLS]".len());
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if !is_final && "[/TOOL_CALLS]".starts_with(tail) {
                        break;
                    }
                    self.state = ParserState::Normal;
                    continue;
                }
            }
        }
        if !out.tool_calls.is_empty() {
            self.extracted_any = true;
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonScan {
    NotJson,
    Incomplete,
    Complete(usize),
}

fn leading_ascii_ws(s: &str) -> usize {
    s.bytes()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(s.len())
}

/// Scan a JSON object `{...}` or array `[...]` starting at byte 0 of `s`, respecting string escapes.
fn scan_json_container_end(s: &str) -> JsonScan {
    let bytes = s.as_bytes();
    let Some(&first) = bytes.first() else {
        return JsonScan::Incomplete;
    };
    if first != b'{' && first != b'[' {
        return JsonScan::NotJson;
    }
    let mut stack: Vec<u8> = Vec::with_capacity(8);
    let mut in_string = false;
    let mut escaped = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'}' | b']' => match stack.pop() {
                Some(expected) if expected == b => {
                    if stack.is_empty() {
                        return JsonScan::Complete(i + 1);
                    }
                }
                _ => return JsonScan::NotJson,
            },
            _ => {}
        }
    }
    JsonScan::Incomplete
}

/// Locate `close_tag` inside `s`, ignoring occurrences inside JSON double-quoted string literals
/// when `s` begins with a JSON container (`{` or `[`).
fn find_close_tag_outside_json_strings(s: &str, close_tag: &str) -> Option<usize> {
    let ws = leading_ascii_ws(s);
    let first = s.as_bytes().get(ws).copied();
    if !matches!(first, Some(b'{' | b'[')) {
        return s.find(close_tag);
    }

    let bytes = s.as_bytes();
    let needle = close_tag.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut i = ws;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(needle) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag)
            && best.is_none_or(|(bpos, btag)| pos < bpos || (pos == bpos && tag.len() > btag.len()))
        {
            best = Some((pos, tag));
        }
    }
    best
}

fn longest_tag_prefix(s: &str, tags: &[&str]) -> usize {
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    if max_tag <= 1 || s.is_empty() {
        return 0;
    }
    let min_start = s.len().saturating_sub(max_tag - 1);
    for start in min_start..s.len() {
        if !s.is_char_boundary(start) {
            continue;
        }
        let suffix = &s[start..];
        if tags
            .iter()
            .any(|t| t.len() > suffix.len() && t.starts_with(suffix))
        {
            return suffix.len();
        }
    }
    0
}
