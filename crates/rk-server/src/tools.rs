//! OpenAI tool-call extractor/sanitizer and re-exported `rk-telemetry` SHA-256 helpers.

pub use crate::tools_stream::{StreamToolDelta, StreamingToolParser};
use crate::tools_xml::{
    match_function_calls_open, parse_namespaced_xml_function_calls_strict,
    parse_xml_function_calls_strict,
};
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

/// Extract validated tool calls from `<tool_call>{...}</tool_call>`,
/// `<tool_call><function=...>...</function></tool_call>`, bare `<function=...>...</function>`,
/// namespaced or unprefixed `<[ns:]function_calls><[ns:]invoke ...>...</[ns:]invoke></[ns:]function_calls>`,
/// or `[TOOL_CALLS][...]` markup.
///
/// Malformed JSON, missing/non-object arguments, and unclosed blocks are preserved verbatim
/// in the returned content rather than dropped or replaced with `{}`.
#[must_use]
pub fn extract_tool_calls(raw: &str, allow_tools: bool) -> (String, Vec<ToolCallOutput>) {
    if !allow_tools {
        return (raw.to_string(), Vec::new());
    }
    let mut parser = StreamingToolParser::new(true);
    let mut delta = parser.push(raw);
    let tail = parser.finish();
    delta.content.push_str(&tail.content);
    delta.tool_calls.extend(tail.tool_calls);
    let calls = delta.tool_calls.into_iter().map(|(_, c)| c).collect();
    (delta.content.trim().to_string(), calls)
}

/// Strictly validate and parse a single tool-call block payload (XML function or JSON object/array).
///
/// Returns `true` iff at least one valid tool call was extracted and every entry in the payload
/// passed schema validation. On failure, `next_idx` and `out` are unchanged.
pub(crate) fn parse_tool_payload_strict(
    payload: &str,
    next_idx: &mut usize,
    out: &mut Vec<(usize, ToolCallOutput)>,
) -> bool {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with("<function=") {
        return parse_xml_function_calls_strict(trimmed, next_idx, out);
    }
    if match_function_calls_open(trimmed).is_some() {
        return parse_namespaced_xml_function_calls_strict(trimmed, next_idx, out);
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    let saved_idx = *next_idx;
    let saved_len = out.len();
    match val {
        Value::Object(_) => {
            let idx = *next_idx;
            if let Some(call) = parse_tool_obj(&val, idx) {
                *next_idx += 1;
                out.push((idx, call));
                true
            } else {
                false
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return false;
            }
            for item in &items {
                let idx = *next_idx;
                let Some(call) = parse_tool_obj(item, idx) else {
                    *next_idx = saved_idx;
                    out.truncate(saved_len);
                    return false;
                };
                *next_idx += 1;
                out.push((idx, call));
            }
            true
        }
        _ => false,
    }
}

fn parse_tool_obj(obj: &Value, idx: usize) -> Option<ToolCallOutput> {
    let name = obj.get("name").and_then(Value::as_str)?;
    if name.trim().is_empty() {
        return None;
    }
    let args_val = obj.get("arguments").or_else(|| obj.get("parameters"))?;
    let arguments = match args_val {
        Value::Object(_) => serde_json::to_string(args_val).ok()?,
        Value::String(s) => {
            let parsed = serde_json::from_str::<Value>(s).ok()?;
            if !parsed.is_object() {
                return None;
            }
            s.clone()
        }
        _ => return None,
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

    #[test]
    fn extracts_xml_function_tool_calls_typed_multiline_and_streaming() {
        let raw = concat!(
            "<tool_call>\n<function=configure_service>\n",
            "<parameter=service>\nworker-api\n</parameter>\n",
            "<parameter=port>\n8443\n</parameter>\n",
            "<parameter=dry_run>\nTrue\n</parameter>\n",
            "<parameter=tags>\n[\"blue\", \"canary\"]\n</parameter>\n",
            "<parameter=limits>\n{\"retries\": 3, \"mode\": \"strict\"}\n</parameter>\n",
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=apply_patch>\n",
            "<parameter=path>\nparser.py\n</parameter>\n",
            "<parameter=patch>\nline1 \"q\"\nre.compile(r\"\\d+\\n\")\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let (content, calls) = extract_tool_calls(raw, true);
        assert!(content.is_empty());
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "configure_service");
        let a0: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(a0["service"], "worker-api");
        assert_eq!(a0["port"], 8443);
        assert_eq!(a0["dry_run"], true);
        assert_eq!(a0["tags"], serde_json::json!(["blue", "canary"]));
        assert_eq!(a0["limits"]["retries"], 3);

        assert_eq!(calls[1].function.name, "apply_patch");
        let a1: Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
        let patch = a1["patch"].as_str().unwrap();
        assert!(patch.contains('\n') && patch.contains('"') && patch.contains('\\'));

        let mut p = StreamingToolParser::new(true);
        let mut streamed_calls = Vec::new();
        let mut streamed_text = String::new();
        for chunk in raw.as_bytes().chunks(7) {
            let d = p.push(std::str::from_utf8(chunk).unwrap());
            streamed_text.push_str(&d.content);
            streamed_calls.extend(d.tool_calls);
        }
        let tail = p.finish();
        streamed_text.push_str(&tail.content);
        streamed_calls.extend(tail.tool_calls);
        assert!(streamed_text.trim().is_empty());
        assert_eq!(streamed_calls.len(), 2);
        assert_eq!(streamed_calls[0].1.function.name, "configure_service");
        assert_eq!(streamed_calls[1].1.function.name, "apply_patch");
    }

    #[test]
    fn preserves_exact_content_when_allow_tools_is_false() {
        let raw = "Hermes format example:\n<tool_call>{\"name\":\"x\"}</tool_call>\nand XML: <function=foo> done. Mistral uses [TOOL_CALLS] [{}]";
        let (content, calls) = extract_tool_calls(raw, false);
        assert!(calls.is_empty());
        assert_eq!(content, raw);

        let mut p = StreamingToolParser::new(false);
        let mut streamed = String::new();
        let mut streamed_calls = Vec::new();
        for chunk in raw.as_bytes().chunks(5) {
            let d = p.push(std::str::from_utf8(chunk).unwrap());
            streamed.push_str(&d.content);
            streamed_calls.extend(d.tool_calls);
        }
        let tail = p.finish();
        streamed.push_str(&tail.content);
        streamed_calls.extend(tail.tool_calls);
        assert!(streamed_calls.is_empty());
        assert!(!p.has_tool_calls());
        assert_eq!(streamed, raw);
    }
}
