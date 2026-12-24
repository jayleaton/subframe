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
    match val {
        Value::Object(_) => push_tool_obj(&val, out),
        Value::Array(items) => {
            for item in &items {
                push_tool_obj(item, out);
            }
        }
        _ => {}
    }
}

fn push_tool_obj(obj: &Value, out: &mut Vec<ToolCallOutput>) {
    let Some(name) = obj.get("name").and_then(Value::as_str) else {
        return;
    };
    if name.trim().is_empty() {
        return;
    }
    let args_val = obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let arguments = match args_val {
        Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
    };
    let idx = out.len();
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| format!("call_{idx}"), str::to_string);
    out.push(ToolCallOutput {
        id,
        kind: "function".to_string(),
        function: ToolCallFunction {
            name: name.to_string(),
            arguments,
        },
    });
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
}
