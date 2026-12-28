//! Strict parsers for XML tool-call payloads:
//! - `<function=name><parameter=k>v</parameter></function>`
//! - `<[ns:]function_calls><[ns:]invoke name="..."><[ns:]parameter name="...">v</[ns:]parameter></[ns:]invoke></[ns:]function_calls>`

use crate::tools::{ToolCallFunction, ToolCallOutput};
use serde_json::Value;

/// Maximum length of an XML namespace prefix before `:function_calls>`.
pub(crate) const MAX_NS_PREFIX_LEN: usize = 32;
/// Maximum byte length of an opening `<[ns:]function_calls>` tag.
pub(crate) const MAX_FUNCTION_CALLS_OPEN_LEN: usize =
    1 + MAX_NS_PREFIX_LEN + 1 + "function_calls>".len();

const FUNCTION_CALLS_CLOSE_SUFFIX: &str = "function_calls>";

fn is_ns_prefix_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ns_prefix_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_valid_ns_prefix(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_NS_PREFIX_LEN
        && is_ns_prefix_start(bytes[0])
        && bytes[1..].iter().all(|&b| is_ns_prefix_char(b))
}

/// Match an opening `<function_calls>` or `<ns:function_calls>` tag at byte 0 of `s`.
///
/// Returns `(byte_len, prefix_with_colon)` where `prefix_with_colon` is `""` for unprefixed
/// `<function_calls>` or `"ns:"` for `<ns:function_calls>`.
pub(crate) fn match_function_calls_open(s: &str) -> Option<(usize, String)> {
    let rest = s.strip_prefix('<')?;
    if rest.starts_with(FUNCTION_CALLS_CLOSE_SUFFIX) {
        return Some((1 + FUNCTION_CALLS_CLOSE_SUFFIX.len(), String::new()));
    }
    let bytes = rest.as_bytes();
    let colon = bytes
        .iter()
        .take(MAX_NS_PREFIX_LEN + 1)
        .position(|&b| b == b':')?;
    let prefix = &rest[..colon];
    if !is_valid_ns_prefix(prefix) {
        return None;
    }
    if rest[colon + 1..].starts_with(FUNCTION_CALLS_CLOSE_SUFFIX) {
        let total = 1 + colon + 1 + FUNCTION_CALLS_CLOSE_SUFFIX.len();
        return Some((total, format!("{prefix}:")));
    }
    None
}

/// Return `true` if `suffix` is a non-empty proper prefix of `<function_calls>` or `<ns:function_calls>`.
pub(crate) fn is_function_calls_open_prefix(suffix: &str) -> bool {
    let Some(rest) = suffix.strip_prefix('<') else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if rest.len() < FUNCTION_CALLS_CLOSE_SUFFIX.len()
        && FUNCTION_CALLS_CLOSE_SUFFIX.starts_with(rest)
    {
        return true;
    }
    if let Some(colon) = rest.find(':') {
        let prefix = &rest[..colon];
        let after = &rest[colon + 1..];
        is_valid_ns_prefix(prefix)
            && after.len() < FUNCTION_CALLS_CLOSE_SUFFIX.len()
            && FUNCTION_CALLS_CLOSE_SUFFIX.starts_with(after)
    } else {
        is_valid_ns_prefix(rest)
    }
}

/// Strictly parse one or more `<[ns:]function_calls>...</[ns:]function_calls>` blocks.
///
/// Each block must contain at least one valid `<[ns:]invoke name="...">` with matching namespace
/// prefix and zero or more `<[ns:]parameter name="...">...</[ns:]parameter>` children. On any
/// syntax error or trailing non-whitespace text, `next_idx` and `out` are rolled back completely.
pub(crate) fn parse_namespaced_xml_function_calls_strict(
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
        let Some((open_len, prefix)) = match_function_calls_open(rest) else {
            *next_idx = saved_idx;
            out.truncate(saved_len);
            return false;
        };
        let close_block = format!("</{prefix}function_calls>");
        let mut inner = rest[open_len..].trim_start();
        let mut block_calls = 0usize;

        loop {
            if let Some(after_close) = inner.strip_prefix(&close_block) {
                if block_calls == 0 {
                    *next_idx = saved_idx;
                    out.truncate(saved_len);
                    return false;
                }
                rest = after_close.trim();
                break;
            }
            let idx = *next_idx;
            let Some((call, next_inner)) = parse_xml_invoke_strict(inner, &prefix, idx) else {
                *next_idx = saved_idx;
                out.truncate(saved_len);
                return false;
            };
            *next_idx += 1;
            out.push((idx, call));
            block_calls += 1;
            inner = next_inner.trim_start();
        }
    }

    out.len() > saved_len
}

fn parse_xml_invoke_strict<'a>(
    input: &'a str,
    prefix: &str,
    idx: usize,
) -> Option<(ToolCallOutput, &'a str)> {
    let open_prefix = format!("<{prefix}invoke");
    let after_tag = input.strip_prefix(&open_prefix)?;
    if !after_tag.starts_with(|c: char| c.is_ascii_whitespace()) {
        return None;
    }
    let open = parse_xml_open_tag_attrs(after_tag)?;
    let name = open
        .attrs
        .iter()
        .find_map(|&(k, v)| (k == "name").then_some(v.trim()))?;
    if name.is_empty() || name.contains('<') {
        return None;
    }

    let mut args = serde_json::Map::new();
    let mut cur = open.rest;
    if !open.self_closing {
        let close_invoke = format!("</{prefix}invoke>");
        let param_open_prefix = format!("<{prefix}parameter");
        let param_close = format!("</{prefix}parameter>");
        cur = cur.trim_start();
        loop {
            if let Some(after_close) = cur.strip_prefix(&close_invoke) {
                cur = after_close;
                break;
            }
            let after_p_tag = cur.strip_prefix(&param_open_prefix)?;
            if !after_p_tag.starts_with(|c: char| c.is_ascii_whitespace()) {
                return None;
            }
            let p_open = parse_xml_open_tag_attrs(after_p_tag)?;
            let p_name = p_open
                .attrs
                .iter()
                .find_map(|&(k, v)| (k == "name").then_some(v.trim()))?;
            if p_name.is_empty() || p_name.contains('<') {
                return None;
            }
            let force_string = p_open
                .attrs
                .iter()
                .any(|&(k, v)| k == "string" && v.trim().eq_ignore_ascii_case("true"));
            if p_open.self_closing {
                args.insert(p_name.to_string(), Value::String(String::new()));
                cur = p_open.rest.trim_start();
            } else {
                let p_end = p_open.rest.find(&param_close)?;
                let stripped = strip_single_edge_newlines(&p_open.rest[..p_end]);
                let value = if force_string {
                    Value::String(stripped.to_string())
                } else {
                    parse_xml_param_value(stripped)
                };
                args.insert(p_name.to_string(), value);
                cur = p_open.rest[p_end + param_close.len()..].trim_start();
            }
        }
    }

    let arguments =
        serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
    Some((
        ToolCallOutput {
            id: format!("call_{idx}"),
            kind: "function".to_string(),
            function: ToolCallFunction {
                name: name.to_string(),
                arguments,
            },
        },
        cur,
    ))
}

struct ParsedOpenTag<'a> {
    attrs: Vec<(&'a str, &'a str)>,
    self_closing: bool,
    rest: &'a str,
}

fn parse_xml_open_tag_attrs(mut s: &str) -> Option<ParsedOpenTag<'_>> {
    let mut attrs = Vec::new();
    loop {
        s = s.trim_start();
        if let Some(after) = s.strip_prefix("/>") {
            return Some(ParsedOpenTag {
                attrs,
                self_closing: true,
                rest: after,
            });
        }
        if let Some(after) = s.strip_prefix('>') {
            return Some(ParsedOpenTag {
                attrs,
                self_closing: false,
                rest: after,
            });
        }
        let name_end = s
            .bytes()
            .position(|b| !(b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.')))
            .unwrap_or(s.len());
        if name_end == 0 {
            return None;
        }
        let attr_name = &s[..name_end];
        s = s[name_end..].trim_start().strip_prefix('=')?.trim_start();
        let quote = s.as_bytes().first().copied()?;
        if quote != b'"' && quote != b'\'' {
            return None;
        }
        let rest = &s[1..];
        let val_end = rest.find(char::from(quote))?;
        let attr_val = &rest[..val_end];
        attrs.push((attr_name, attr_val));
        s = &rest[val_end + 1..];
        if !s.starts_with(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/') {
            return None;
        }
    }
}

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
