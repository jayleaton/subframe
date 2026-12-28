//! Stateless lexical scanners for streaming tool-call tag, preamble, and JSON boundaries.

use crate::tools_xml::{
    MAX_FUNCTION_CALLS_OPEN_LEN, is_function_calls_open_prefix, match_function_calls_open,
};

pub(crate) const START_AND_SPECIAL_TAGS: &[&str] = &[
    "<tool_call>",
    "<function=",
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|tool_call|>",
    "<|tool_calls_section_begin|>",
    "<|eom|>",
    "<|start|>",
];

pub(crate) const FIXED_TOOL_START_TAGS: &[&str] = &["<tool_call>", "<function=", "[TOOL_CALLS]"];
const MAX_CHANNEL_TARGET_LEN: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NormalTrigger {
    Fixed(&'static str),
    FunctionCalls { open_tag: String, prefix: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreambleScan {
    Invalid,
    Incomplete,
    Complete(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JsonScan {
    NotJson,
    Incomplete,
    Complete(usize),
}

pub(crate) fn leading_ascii_ws(s: &str) -> usize {
    s.bytes()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(s.len())
}

/// Scan the tail of a multi-channel tool wrapper preamble (`assistant to=<target><|message|>`
/// or start-of-stream `<target><|message|>` after `to=`).
pub(crate) fn scan_channel_preamble_tail(s: &str, at_start_to: bool) -> PreambleScan {
    let mut pos = 0usize;
    if !at_start_to {
        let rest = &s[pos..];
        if rest.starts_with("assistant") {
            pos += "assistant".len();
        } else if "assistant".starts_with(rest) {
            return PreambleScan::Incomplete;
        } else {
            return PreambleScan::Invalid;
        }
        if pos == s.len() {
            return PreambleScan::Incomplete;
        }
        let ws = leading_ascii_ws(&s[pos..]);
        if ws == 0 {
            return PreambleScan::Invalid;
        }
        pos += ws;
        if pos == s.len() {
            return PreambleScan::Incomplete;
        }
        let rest_to = &s[pos..];
        if rest_to.starts_with("to=") {
            pos += "to=".len();
        } else if "to=".starts_with(rest_to) {
            return PreambleScan::Incomplete;
        } else {
            return PreambleScan::Invalid;
        }
    }

    let target_start = pos;
    let bytes = s.as_bytes();
    while pos < bytes.len() {
        let b = bytes[pos];
        if b.is_ascii_whitespace() || matches!(b, b'<' | b'>' | b'|') {
            break;
        }
        pos += 1;
        if pos - target_start > MAX_CHANNEL_TARGET_LEN {
            return PreambleScan::Invalid;
        }
    }
    if pos == bytes.len() {
        return PreambleScan::Incomplete;
    }
    if pos == target_start {
        return PreambleScan::Invalid;
    }
    let after = &s[pos..];
    if after.starts_with("<|message|>") {
        PreambleScan::Complete(pos + "<|message|>".len())
    } else if "<|message|>".starts_with(after) {
        PreambleScan::Incomplete
    } else {
        PreambleScan::Invalid
    }
}

/// Scan a JSON object `{...}` or array `[...]` starting at byte 0 of `s`, respecting string escapes.
pub(crate) fn scan_json_container_end(s: &str) -> JsonScan {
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
pub(crate) fn find_close_tag_outside_json_strings(s: &str, close_tag: &str) -> Option<usize> {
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

pub(crate) fn find_earliest_normal_trigger(haystack: &str) -> Option<(usize, NormalTrigger)> {
    let mut best = find_earliest_tag(haystack, START_AND_SPECIAL_TAGS)
        .map(|(pos, tag)| (pos, NormalTrigger::Fixed(tag)));
    let limit = best.as_ref().map_or(haystack.len(), |(pos, _)| *pos);
    let mut offset = 0usize;
    while offset < limit {
        let Some(rel) = haystack[offset..limit].find('<') else {
            break;
        };
        let pos = offset + rel;
        if let Some((len, prefix)) = match_function_calls_open(&haystack[pos..]) {
            best = Some((
                pos,
                NormalTrigger::FunctionCalls {
                    open_tag: haystack[pos..pos + len].to_string(),
                    prefix,
                },
            ));
            break;
        }
        offset = pos + 1;
    }
    best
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

pub(crate) fn longest_normal_hold_suffix(s: &str) -> usize {
    longest_tag_prefix(s, START_AND_SPECIAL_TAGS).max(longest_function_calls_open_prefix(s))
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

fn longest_function_calls_open_prefix(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    let min_start = s.len().saturating_sub(MAX_FUNCTION_CALLS_OPEN_LEN - 1);
    for start in min_start..s.len() {
        if s.as_bytes()[start] == b'<' && is_function_calls_open_prefix(&s[start..]) {
            return s.len() - start;
        }
    }
    0
}
