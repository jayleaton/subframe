//! Strict parser for XML `<function=name><parameter=k>v</parameter></function>` tool-call payloads.

use crate::tools::{ToolCallFunction, ToolCallOutput};
use serde_json::Value;

/// Strictly parse one or more complete `<function=name>...</function>` blocks.
///
/// Returns `true` only if at least one valid function call was parsed and no malformed/unclosed
/// `<function=` or `<parameter=` tags or trailing non-whitespace garbage remained. On failure,
/// `next_idx` and `out` are rolled back completely so callers can preserve the raw text.
pub(crate) fn parse_xml_function_calls_strict(
    payload: &str,
    next_idx: &mut usize,
    out: &mut Vec<(usize, ToolCallOutput)>,
) -> bool {
    let saved_idx = *next_idx;
    let saved_len = out.len();
    let mut rest = payload.trim();
    if rest.is_empty() {
        return false;
    }

    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix("<function=") else {
            *next_idx = saved_idx;
            out.truncate(saved_len);
            return false;
        };
        let Some(gt) = after_open.find('>') else {
            *next_idx = saved_idx;
            out.truncate(saved_len);
            return false;
        };
        let name = after_open[..gt].trim();
        if name.is_empty() || name.contains('<') {
            *next_idx = saved_idx;
            out.truncate(saved_len);
            return false;
        }
        let body_start = &after_open[gt + 1..];
        let Some(end) = body_start.find("</function>") else {
            *next_idx = saved_idx;
            out.truncate(saved_len);
            return false;
        };
        let body = &body_start[..end];
        let Some(args) = parse_xml_parameters_strict(body) else {
            *next_idx = saved_idx;
            out.truncate(saved_len);
            return false;
        };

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
        rest = body_start[end + "</function>".len()..].trim();
    }

    out.len() > saved_len
}

fn parse_xml_parameters_strict(body: &str) -> Option<serde_json::Map<String, Value>> {
    let mut args = serde_json::Map::new();
    let mut rest = body.trim();
    while !rest.is_empty() {
        let after_open = rest.strip_prefix("<parameter=")?;
        let gt = after_open.find('>')?;
        let p_name = after_open[..gt].trim();
        if p_name.is_empty() || p_name.contains('<') {
            return None;
        }
        let val_start = &after_open[gt + 1..];
        let p_end = val_start.find("</parameter>")?;
        let raw_val = &val_start[..p_end];
        let stripped = strip_single_edge_newlines(raw_val);
        args.insert(p_name.to_string(), parse_xml_param_value(stripped));
        rest = val_start[p_end + "</parameter>".len()..].trim();
    }
    Some(args)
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
