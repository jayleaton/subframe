//! OpenAI tool-call extractor/sanitizer and re-exported `rk-telemetry` SHA-256 helpers.

pub use rk_telemetry::{Sha256, TokenHashDigest, TokenHasher};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Compute standard FIPS 180-4 SHA-256 digest of a byte slice using `rk_telemetry::Sha256`.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data)
}

/// Structured OpenAI tool call function descriptor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// Structured OpenAI tool call item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallOutput {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

const CONTROL_TAGS: &[&str] = &[
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "[CALL_ID]",
    "[ARGS]",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|tool_calls_section_begin|>",
    "<|python_tag|>",
];

/// Extract structured tool calls from `<tool_call>{...}</tool_call>` or `[TOOL_CALLS][...]`
/// markup and strip any leaked control tags from remaining text.
#[must_use]
pub fn extract_tool_calls(raw: &str, allow_tools: bool) -> (String, Vec<ToolCallOutput>) {
    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(raw.len());
    let mut rest = raw;

    while let Some(start) = rest.find("<tool_call>") {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            if allow_tools {
                parse_tool_payload(after[..end].trim(), &mut calls);
            }
            rest = &after[end + "</tool_call>".len()..];
        } else {
            if allow_tools {
                parse_tool_payload(after.trim(), &mut calls);
            }
            rest = "";
            break;
        }
    }
    cleaned.push_str(rest);

    if let Some(idx) = cleaned.find("[TOOL_CALLS]") {
        let before = cleaned[..idx].to_string();
        let after = cleaned[idx + "[TOOL_CALLS]".len()..].trim();
        let payload = after.strip_suffix("[/TOOL_CALLS]").unwrap_or(after).trim();
        if allow_tools {
            parse_tool_payload(payload, &mut calls);
        }
        cleaned = before;
    }

    for tag in CONTROL_TAGS {
        if cleaned.contains(tag) {
            cleaned = cleaned.replace(tag, "");
        }
    }

    (cleaned.trim().to_string(), calls)
}

fn parse_tool_payload(payload: &str, out: &mut Vec<ToolCallOutput>) {
    let Ok(val) = serde_json::from_str::<Value>(payload) else {
        return;
    };
    let mut next_idx = out.len();
    match val {
        Value::Object(_) => {
            if let Some(call) = parse_tool_obj(&val, next_idx) {
                out.push(call);
            }
        }
        Value::Array(items) => {
            for item in &items {
                if let Some(call) = parse_tool_obj(item, next_idx) {
                    next_idx += 1;
                    out.push(call);
                }
            }
        }
        _ => {}
    }
}

fn parse_tool_payload_indexed(
    payload: &str,
    next_idx: &mut usize,
    out: &mut Vec<(usize, ToolCallOutput)>,
) {
    let Ok(val) = serde_json::from_str::<Value>(payload) else {
        return;
    };
    match val {
        Value::Object(_) => {
            let idx = *next_idx;
            if let Some(call) = parse_tool_obj(&val, idx) {
                *next_idx += 1;
                out.push((idx, call));
            }
        }
        Value::Array(items) => {
            for item in &items {
                let idx = *next_idx;
                if let Some(call) = parse_tool_obj(item, idx) {
                    *next_idx += 1;
                    out.push((idx, call));
                }
            }
        }
        _ => {}
    }
}

fn parse_tool_obj(obj: &Value, idx: usize) -> Option<ToolCallOutput> {
    let name = obj.get("name").and_then(Value::as_str)?;
    if name.trim().is_empty() {
        return None;
    }
    let args_val = obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let arguments = match args_val {
        Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
    };
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| format!("call_{idx}"), str::to_string);
    Some(ToolCallOutput {
        id,
        kind: "function".to_string(),
        function: ToolCallFunction {
            name: name.to_string(),
            arguments,
        },
    })
}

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
    InBracketToolCalls,
}

/// Incremental SSE parser that extracts `<tool_call>` and `[TOOL_CALLS]` blocks across
/// arbitrary chunk boundaries while stripping leaked control tags from streamed `content`.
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

    /// Push the next visible text fragment and return sanitized content plus any complete tool calls.
    #[must_use]
    pub fn push(&mut self, piece: &str) -> StreamToolDelta {
        self.buf.push_str(piece);
        self.drain(false)
    }

    /// Flush any buffered tail at end-of-stream.
    #[must_use]
    pub fn finish(&mut self) -> StreamToolDelta {
        self.drain(true)
    }

    fn drain(&mut self, is_final: bool) -> StreamToolDelta {
        let mut out = StreamToolDelta::default();
        loop {
            match self.state {
                ParserState::Normal => {
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, CONTROL_TAGS) {
                        out.content.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + tag.len());
                        if tag == "<tool_call>" {
                            self.state = ParserState::InXmlToolCall;
                        } else if tag == "[TOOL_CALLS]" {
                            self.state = ParserState::InBracketToolCalls;
                        }
                        continue;
                    }
                    if is_final {
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                    } else {
                        let hold = longest_tag_prefix(&self.buf, CONTROL_TAGS);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            out.content.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                    }
                    break;
                }
                ParserState::InXmlToolCall => {
                    if let Some(end) = self.buf.find("</tool_call>") {
                        let payload = self.buf[..end].trim().to_string();
                        self.buf.drain(..end + "</tool_call>".len());
                        if self.allow_tools {
                            parse_tool_payload_indexed(
                                &payload,
                                &mut self.next_call_index,
                                &mut out.tool_calls,
                            );
                        }
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if is_final {
                        let payload = self.buf.trim().to_string();
                        self.buf.clear();
                        if self.allow_tools && !payload.is_empty() {
                            parse_tool_payload_indexed(
                                &payload,
                                &mut self.next_call_index,
                                &mut out.tool_calls,
                            );
                        }
                        self.state = ParserState::Normal;
                    }
                    break;
                }
                ParserState::InBracketToolCalls => {
                    if let Some(end) = self.buf.find("[/TOOL_CALLS]") {
                        let payload = self.buf[..end].trim().to_string();
                        self.buf.drain(..end + "[/TOOL_CALLS]".len());
                        if self.allow_tools {
                            parse_tool_payload_indexed(
                                &payload,
                                &mut self.next_call_index,
                                &mut out.tool_calls,
                            );
                        }
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if is_final {
                        let payload = self.buf.trim().to_string();
                        self.buf.clear();
                        if self.allow_tools && !payload.is_empty() {
                            parse_tool_payload_indexed(
                                &payload,
                                &mut self.next_call_index,
                                &mut out.tool_calls,
                            );
                        }
                        self.state = ParserState::Normal;
                    }
                    break;
                }
            }
        }
        if !out.tool_calls.is_empty() {
            self.extracted_any = true;
        }
        out
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_bytes_delegates_to_rk_telemetry() {
        assert_eq!(
            TokenHashDigest(sha256_bytes(b"abc")).hex64(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn extracts_xml_and_bracket_tool_calls_without_leaking_tags() {
        let raw = r#"<tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>"#;
        let (content, calls) = extract_tool_calls(raw, true);
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, r#"{"path":"README.md"}"#);

        let raw2 = r#"Checking [TOOL_CALLS][{"name":"list_dir","arguments":{"path":"."}}]"#;
        let (c2, calls2) = extract_tool_calls(raw2, true);
        assert_eq!(c2, "Checking");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].function.name, "list_dir");
    }

    #[test]
    fn streaming_parser_extracts_split_xml_and_bracket_tool_calls() {
        let mut p = StreamingToolParser::new(true);
        let mut content = String::new();
        let mut calls = Vec::new();
        let raw = concat!(
            "Sure! <tool_ca",
            "ll>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_c",
            "all><|python_tag|>Done"
        );
        for chunk in raw.as_bytes().chunks(3) {
            let d = p.push(std::str::from_utf8(chunk).unwrap());
            content.push_str(&d.content);
            calls.extend(d.tool_calls);
        }
        let tail = p.finish();
        content.push_str(&tail.content);
        calls.extend(tail.tool_calls);
        assert_eq!(content, "Sure! Done");
        assert!(p.has_tool_calls());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1.function.name, "read_file");

        let mut p2 = StreamingToolParser::new(true);
        let mut content2 = String::new();
        let mut calls2 = Vec::new();
        let raw2 =
            r#"Hi [TOOL_CALLS][{"name":"a","arguments":{}},{"name":"b","arguments":{"x":1}}]"#;
        for chunk in raw2.as_bytes().chunks(4) {
            let d = p2.push(std::str::from_utf8(chunk).unwrap());
            content2.push_str(&d.content);
            calls2.extend(d.tool_calls);
        }
        let tail2 = p2.finish();
        content2.push_str(&tail2.content);
        calls2.extend(tail2.tool_calls);
        assert_eq!(content2, "Hi ");
        assert_eq!(calls2.len(), 2);
        assert_eq!(calls2[0].0, 0);
        assert_eq!(calls2[1].0, 1);
        assert_eq!(calls2[1].1.function.name, "b");
    }
}
