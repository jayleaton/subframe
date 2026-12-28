//! Streaming and string-aware tool-call block parser shared by SSE and buffered responses.

use crate::tools::{ToolCallOutput, parse_tool_payload_strict};
use crate::tools_scan::{
    FIXED_TOOL_START_TAGS, JsonScan, NormalTrigger, PreambleScan,
    find_close_tag_outside_json_strings, find_earliest_normal_trigger, leading_ascii_ws,
    longest_normal_hold_suffix, scan_channel_preamble_tail, scan_json_container_end,
};
use crate::tools_xml::{
    is_function_calls_open_prefix, match_function_calls_open,
    parse_namespaced_xml_function_calls_strict,
};

const MAX_START_WS_HOLD: usize = 16;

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

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParserState {
    Normal,
    PendingEom {
        raw: String,
    },
    InChannelPreamble {
        raw: String,
        at_start_to: bool,
    },
    AfterChannelPreamble {
        preamble: String,
    },
    InXmlToolCall {
        preamble: String,
    },
    InXmlFunction {
        preamble: String,
    },
    InXmlFunctionCalls {
        preamble: String,
        open_tag: String,
        prefix: String,
    },
    AfterToolCallEom,
    InBracketToolCalls {
        preamble: String,
    },
    AfterBracketToolCalls,
}

/// Incremental parser extracting validated `<tool_call>`, `<function=...>`,
/// `<[ns:]function_calls>`, and `[TOOL_CALLS]` blocks across arbitrary chunk boundaries while
/// preserving raw text on malformed or unclosed blocks.
#[derive(Debug)]
pub struct StreamingToolParser {
    allow_tools: bool,
    state: ParserState,
    buf: String,
    next_call_index: usize,
    extracted_any: bool,
    at_stream_start: bool,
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
            at_stream_start: true,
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
            let state = std::mem::replace(&mut self.state, ParserState::Normal);
            let keep_going = match state {
                ParserState::Normal => self.handle_normal(is_final, &mut out),
                ParserState::PendingEom { raw } => self.handle_pending_eom(raw, is_final, &mut out),
                ParserState::InChannelPreamble { raw, at_start_to } => {
                    self.handle_in_channel_preamble(raw, at_start_to, is_final, &mut out)
                }
                ParserState::AfterChannelPreamble { preamble } => {
                    self.handle_after_channel_preamble(preamble, is_final, &mut out)
                }
                ParserState::InXmlToolCall { preamble } => {
                    self.handle_in_xml_tool_call(preamble, is_final, &mut out)
                }
                ParserState::InXmlFunction { preamble } => {
                    self.handle_in_xml_function(preamble, is_final, &mut out)
                }
                ParserState::InXmlFunctionCalls {
                    preamble,
                    open_tag,
                    prefix,
                } => self
                    .handle_in_xml_function_calls(preamble, open_tag, prefix, is_final, &mut out),
                ParserState::AfterToolCallEom => self.handle_after_tool_call_eom(is_final),
                ParserState::InBracketToolCalls { preamble } => {
                    self.handle_in_bracket_tool_calls(preamble, is_final, &mut out)
                }
                ParserState::AfterBracketToolCalls => {
                    self.handle_after_bracket_tool_calls(is_final)
                }
            };
            if !keep_going {
                break;
            }
        }
        if !out.tool_calls.is_empty() {
            self.extracted_any = true;
        }
        out
    }

    fn handle_normal(&mut self, is_final: bool, out: &mut StreamToolDelta) -> bool {
        if self.at_stream_start {
            let ws = leading_ascii_ws(&self.buf);
            let tail = &self.buf[ws..];
            if tail.is_empty() {
                if is_final {
                    out.content.push_str(&self.buf);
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
                self.state = ParserState::InChannelPreamble {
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

        if let Some((pos, trigger)) = find_earliest_normal_trigger(&self.buf) {
            out.content.push_str(&self.buf[..pos]);
            match trigger {
                NormalTrigger::Fixed(tag) => {
                    self.buf.drain(..pos + tag.len());
                    match tag {
                        "<tool_call>" => {
                            self.state = ParserState::InXmlToolCall {
                                preamble: String::new(),
                            };
                        }
                        "<function=" => {
                            self.state = ParserState::InXmlFunction {
                                preamble: String::new(),
                            };
                        }
                        "[TOOL_CALLS]" => {
                            self.state = ParserState::InBracketToolCalls {
                                preamble: String::new(),
                            };
                        }
                        "<|eom|>" => {
                            self.state = ParserState::PendingEom {
                                raw: "<|eom|>".to_string(),
                            };
                        }
                        "<|start|>" => {
                            self.state = ParserState::InChannelPreamble {
                                raw: "<|start|>".to_string(),
                                at_start_to: false,
                            };
                        }
                        _ => {}
                    }
                }
                NormalTrigger::FunctionCalls { open_tag, prefix } => {
                    self.buf.drain(..pos + open_tag.len());
                    self.state = ParserState::InXmlFunctionCalls {
                        preamble: String::new(),
                        open_tag,
                        prefix,
                    };
                }
            }
            return true;
        }

        if is_final {
            out.content.push_str(&self.buf);
            self.buf.clear();
        } else {
            let hold = longest_normal_hold_suffix(&self.buf);
            let emit_len = self.buf.len() - hold;
            if emit_len > 0 {
                out.content.push_str(&self.buf[..emit_len]);
                self.buf.drain(..emit_len);
            }
        }
        false
    }

    fn handle_pending_eom(
        &mut self,
        mut raw: String,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        let ws = leading_ascii_ws(&self.buf);
        let tail = &self.buf[ws..];
        if tail.is_empty() {
            if is_final {
                out.content.push_str(&raw);
                out.content.push_str(&self.buf);
                self.buf.clear();
                return false;
            }
            self.state = ParserState::PendingEom { raw };
            return false;
        }
        if tail.starts_with("<|start|>") {
            raw.push_str(&self.buf[..ws + "<|start|>".len()]);
            self.buf.drain(..ws + "<|start|>".len());
            self.state = ParserState::InChannelPreamble {
                raw,
                at_start_to: false,
            };
            return true;
        }
        if !is_final && "<|start|>".starts_with(tail) {
            self.state = ParserState::PendingEom { raw };
            return false;
        }
        out.content.push_str(&raw);
        true
    }

    fn handle_in_channel_preamble(
        &mut self,
        mut raw: String,
        at_start_to: bool,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        match scan_channel_preamble_tail(&self.buf, at_start_to) {
            PreambleScan::Complete(end) => {
                raw.push_str(&self.buf[..end]);
                self.buf.drain(..end);
                self.state = ParserState::AfterChannelPreamble { preamble: raw };
                true
            }
            PreambleScan::Incomplete => {
                if is_final {
                    out.content.push_str(&raw);
                    out.content.push_str(&self.buf);
                    self.buf.clear();
                    return false;
                }
                self.state = ParserState::InChannelPreamble { raw, at_start_to };
                false
            }
            PreambleScan::Invalid => {
                out.content.push_str(&raw);
                true
            }
        }
    }

    fn handle_after_channel_preamble(
        &mut self,
        mut preamble: String,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        let ws = leading_ascii_ws(&self.buf);
        let tail = &self.buf[ws..];
        if tail.is_empty() {
            if is_final {
                out.content.push_str(&preamble);
                out.content.push_str(&self.buf);
                self.buf.clear();
                return false;
            }
            self.state = ParserState::AfterChannelPreamble { preamble };
            return false;
        }
        if tail.starts_with("<tool_call>") {
            preamble.push_str(&self.buf[..ws]);
            self.buf.drain(..ws + "<tool_call>".len());
            self.state = ParserState::InXmlToolCall { preamble };
            return true;
        }
        if tail.starts_with("<function=") {
            preamble.push_str(&self.buf[..ws]);
            self.buf.drain(..ws + "<function=".len());
            self.state = ParserState::InXmlFunction { preamble };
            return true;
        }
        if tail.starts_with("[TOOL_CALLS]") {
            preamble.push_str(&self.buf[..ws]);
            self.buf.drain(..ws + "[TOOL_CALLS]".len());
            self.state = ParserState::InBracketToolCalls { preamble };
            return true;
        }
        if let Some((open_len, prefix)) = match_function_calls_open(tail) {
            preamble.push_str(&self.buf[..ws]);
            let open_tag = tail[..open_len].to_string();
            self.buf.drain(..ws + open_len);
            self.state = ParserState::InXmlFunctionCalls {
                preamble,
                open_tag,
                prefix,
            };
            return true;
        }
        if !is_final
            && (FIXED_TOOL_START_TAGS.iter().any(|t| t.starts_with(tail))
                || is_function_calls_open_prefix(tail))
        {
            self.state = ParserState::AfterChannelPreamble { preamble };
            return false;
        }
        out.content.push_str(&preamble);
        true
    }

    fn handle_in_xml_tool_call(
        &mut self,
        preamble: String,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        if let Some(end) = find_close_tag_outside_json_strings(&self.buf, "</tool_call>") {
            let raw_payload = self.buf[..end].to_string();
            self.buf.drain(..end + "</tool_call>".len());
            if parse_tool_payload_strict(
                raw_payload.trim(),
                &mut self.next_call_index,
                &mut out.tool_calls,
            ) {
                if !preamble.is_empty() {
                    self.state = ParserState::AfterToolCallEom;
                }
            } else {
                out.content.push_str(&preamble);
                out.content.push_str("<tool_call>");
                out.content.push_str(&raw_payload);
                out.content.push_str("</tool_call>");
            }
            return true;
        }
        if is_final {
            out.content.push_str(&preamble);
            out.content.push_str("<tool_call>");
            out.content.push_str(&self.buf);
            self.buf.clear();
            return false;
        }
        self.state = ParserState::InXmlToolCall { preamble };
        false
    }

    fn handle_in_xml_function(
        &mut self,
        preamble: String,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        if let Some(end) = self.buf.find("</function>") {
            let block = format!("<function={}</function>", &self.buf[..end]);
            self.buf.drain(..end + "</function>".len());
            if parse_tool_payload_strict(&block, &mut self.next_call_index, &mut out.tool_calls) {
                if !preamble.is_empty() {
                    self.state = ParserState::AfterToolCallEom;
                }
            } else {
                out.content.push_str(&preamble);
                out.content.push_str(&block);
            }
            return true;
        }
        if is_final {
            out.content.push_str(&preamble);
            out.content.push_str("<function=");
            out.content.push_str(&self.buf);
            self.buf.clear();
            return false;
        }
        self.state = ParserState::InXmlFunction { preamble };
        false
    }

    fn handle_in_xml_function_calls(
        &mut self,
        preamble: String,
        open_tag: String,
        prefix: String,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        let close_tag = format!("</{prefix}function_calls>");
        if let Some(end) = self.buf.find(&close_tag) {
            let block = format!("{open_tag}{}{close_tag}", &self.buf[..end]);
            self.buf.drain(..end + close_tag.len());
            if parse_namespaced_xml_function_calls_strict(
                &block,
                &mut self.next_call_index,
                &mut out.tool_calls,
            ) {
                self.state = ParserState::AfterToolCallEom;
            } else {
                out.content.push_str(&preamble);
                out.content.push_str(&block);
            }
            return true;
        }
        if is_final {
            out.content.push_str(&preamble);
            out.content.push_str(&open_tag);
            out.content.push_str(&self.buf);
            self.buf.clear();
            return false;
        }
        self.state = ParserState::InXmlFunctionCalls {
            preamble,
            open_tag,
            prefix,
        };
        false
    }

    fn handle_after_tool_call_eom(&mut self, is_final: bool) -> bool {
        let ws = leading_ascii_ws(&self.buf);
        let tail = &self.buf[ws..];
        if tail.starts_with("<|eom|>") {
            self.buf.drain(..ws + "<|eom|>".len());
            return true;
        }
        if !is_final && (tail.is_empty() || "<|eom|>".starts_with(tail)) {
            self.state = ParserState::AfterToolCallEom;
            return false;
        }
        true
    }

    fn handle_in_bracket_tool_calls(
        &mut self,
        preamble: String,
        is_final: bool,
        out: &mut StreamToolDelta,
    ) -> bool {
        let ws = leading_ascii_ws(&self.buf);
        if ws == self.buf.len() {
            if is_final {
                out.content.push_str(&preamble);
                out.content.push_str("[TOOL_CALLS]");
                out.content.push_str(&self.buf);
                self.buf.clear();
                return false;
            }
            self.state = ParserState::InBracketToolCalls { preamble };
            return false;
        }
        match scan_json_container_end(&self.buf[ws..]) {
            JsonScan::NotJson => {
                out.content.push_str(&preamble);
                out.content.push_str("[TOOL_CALLS]");
                true
            }
            JsonScan::Incomplete => {
                if is_final {
                    out.content.push_str(&preamble);
                    out.content.push_str("[TOOL_CALLS]");
                    out.content.push_str(&self.buf);
                    self.buf.clear();
                    return false;
                }
                self.state = ParserState::InBracketToolCalls { preamble };
                false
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
                    out.content.push_str(&preamble);
                    out.content.push_str("[TOOL_CALLS]");
                    out.content.push_str(&self.buf[..abs_end]);
                    self.buf.drain(..abs_end);
                }
                true
            }
        }
    }

    fn handle_after_bracket_tool_calls(&mut self, is_final: bool) -> bool {
        let ws = leading_ascii_ws(&self.buf);
        let tail = &self.buf[ws..];
        if tail.starts_with("[/TOOL_CALLS]") {
            self.buf.drain(..ws + "[/TOOL_CALLS]".len());
            return true;
        }
        if !is_final && "[/TOOL_CALLS]".starts_with(tail) {
            self.state = ParserState::AfterBracketToolCalls;
            return false;
        }
        true
    }
}
