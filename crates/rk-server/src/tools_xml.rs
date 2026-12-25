//! Parser for XML `<function=name><parameter=k>v</parameter></function>` tool-call payloads.

use crate::tools::{ToolCallFunction, ToolCallOutput};
use serde_json::Value;

pub(crate) fn parse_xml_function_calls(
    payload: &str,
    next_idx: &mut usize,
    out: &mut Vec<(usize, ToolCallOutput)>,
) {
    let mut rest = payload;
    while let Some(start) = rest.find("<function=") {
        let after_eq = &rest[start + "<function=".len()..];
        let Some(gt) = after_eq.find('>') else {
            break;
        };
        let name = after_eq[..gt].trim();
        let body_start = &after_eq[gt + 1..];
        let (body, next_rest) = if let Some(end) = body_start.find("</function>") {
            (&body_start[..end], &body_start[end + "</function>".len()..])
        } else {
            (body_start, "")
        };
        if !name.is_empty() {
            let mut args = serde_json::Map::new();
            let mut param_rest = body;
            while let Some(p_start) = param_rest.find("<parameter=") {
                let p_after = &param_rest[p_start + "<parameter=".len()..];
                let Some(p_gt) = p_after.find('>') else {
                    break;
                };
                let p_name = p_after[..p_gt].trim();
                let val_start = &p_after[p_gt + 1..];
                let (raw_val, after_param) = if let Some(p_end) = val_start.find("</parameter>") {
                    (
                        &val_start[..p_end],
                        &val_start[p_end + "</parameter>".len()..],
                    )
                } else {
                    (val_start, "")
                };
                if !p_name.is_empty() {
                    let stripped = strip_single_edge_newlines(raw_val);
                    args.insert(p_name.to_string(), parse_xml_param_value(stripped));
                }
                param_rest = after_param;
            }
            let idx = *next_idx;
            *next_idx += 1;
            let arguments =
                serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
            out.push((
                idx,
                ToolCallOutput {
                    id: format!("call_{idx}"),
                    kind: "function".to_string(),
                    function: ToolCallFunction {
                        name: name.to_string(),
                        arguments,
                    },
                },
            ));
        }
        rest = next_rest;
    }
}

fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn parse_xml_param_value(val: &str) -> Value {
    let trimmed = val.trim();
    if trimmed.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if trimmed.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    if trimmed.eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
    {
        return parsed;
    }
    let numeric_body = trimmed.strip_prefix('-').unwrap_or(trimmed);
    let no_leading_zero =
        numeric_body == "0" || numeric_body.starts_with("0.") || !numeric_body.starts_with('0');
    if !numeric_body.is_empty()
        && no_leading_zero
        && numeric_body
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
        && let Ok(parsed @ Value::Number(_)) = serde_json::from_str::<Value>(trimmed)
    {
        return parsed;
    }
    Value::String(val.to_string())
}
