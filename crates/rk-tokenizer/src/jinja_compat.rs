//! HuggingFace Jinja2 compatibility helpers for `minijinja`:
//! - Strips HF `{%-? (end)?generation -?%}` assistant-masking tags while preserving exact
//!   Jinja2 `lstrip_blocks`/`trim_blocks`/`-` whitespace semantics.
//! - Registers Python/Jinja2-compatible `tojson` (`indent`, `sort_keys`, `ensure_ascii`,
//!   `separators`) and `dictsort` (`case_sensitive`, `by`, `reverse`) filters.

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{
    Environment, Error as JinjaError, ErrorKind as JinjaErrorKind, Value as JinjaValue,
};
use std::cmp::Ordering;

/// Build a `minijinja::Environment` configured with HuggingFace Python/Jinja2 compatibility.
pub(crate) fn build_jinja_env<'a>() -> Environment<'a> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, JinjaError> {
            Err(JinjaError::new(JinjaErrorKind::InvalidOperation, msg))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        crate::strftime::strftime_now(&fmt)
    });
    env.add_filter("tojson", python_tojson_filter);
    env.add_filter("dictsort", python_dictsort_filter);
    env
}

/// Strip HuggingFace `{%-? generation -?%}` and `{%-? endgeneration -?%}` assistant-masking
/// tags so `transformers >= 4.46` templates compile cleanly under `minijinja`.
pub(crate) fn strip_generation_tags(src: &str) -> String {
    if !src.contains("generation") {
        return src.to_string();
    }
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut last_tag_end = 0usize;
    let mut in_raw = false;

    while i < bytes.len() {
        if bytes[i] == b'{' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if in_raw {
                if next == b'%'
                    && let Some(end) = find_tag_close(src, i + 2, b'%')
                {
                    let inner = &src[i + 2..end - 2];
                    let trimmed = strip_ws_control(inner).0.trim();
                    if trimmed == "endraw" {
                        in_raw = false;
                    }
                    out.push_str(&src[i..end]);
                    i = end;
                    last_tag_end = out.len();
                    continue;
                }
                let ch = src[i..].chars().next().expect("non-empty");
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            if next == b'#' {
                let end = find_comment_close(src, i + 2).unwrap_or(bytes.len());
                out.push_str(&src[i..end]);
                i = end;
                last_tag_end = out.len();
                continue;
            }
            if next == b'{' {
                let end = find_tag_close(src, i + 2, b'}').unwrap_or(bytes.len());
                out.push_str(&src[i..end]);
                i = end;
                last_tag_end = out.len();
                continue;
            }
            if next == b'%'
                && let Some(end) = find_tag_close(src, i + 2, b'%')
            {
                let inner = &src[i + 2..end - 2];
                let (core, left_trim, right_trim) = strip_ws_control(inner);
                let keyword = core.trim();
                if keyword == "generation" || keyword == "endgeneration" {
                    if left_trim {
                        trim_trailing_ws_after(&mut out, last_tag_end);
                    } else {
                        lstrip_line_indent(&mut out, last_tag_end);
                    }
                    i = end;
                    if right_trim {
                        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                            i += 1;
                        }
                    } else if i + 1 < bytes.len() && bytes[i] == b'\r' && bytes[i + 1] == b'\n' {
                        i += 2;
                    } else if i < bytes.len() && bytes[i] == b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if keyword == "raw" {
                    in_raw = true;
                }
                out.push_str(&src[i..end]);
                i = end;
                last_tag_end = out.len();
                continue;
            }
        }
        let ch = src[i..].chars().next().expect("non-empty");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_ws_control(inner: &str) -> (&str, bool, bool) {
    let mut s = inner;
    let mut left_trim = false;
    let mut right_trim = false;
    if let Some(rest) = s.strip_prefix('-') {
        left_trim = true;
        s = rest;
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('-') {
        right_trim = true;
        s = rest;
    } else if let Some(rest) = s.strip_suffix('+') {
        s = rest;
    }
    (s, left_trim, right_trim)
}

fn trim_trailing_ws_after(out: &mut String, floor: usize) {
    let bytes = out.as_bytes();
    let mut end = bytes.len();
    while end > floor && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    out.truncate(end);
}

fn lstrip_line_indent(out: &mut String, floor: usize) {
    let bytes = out.as_bytes();
    let mut line_start = bytes.len();
    while line_start > 0 && bytes[line_start - 1] != b'\n' {
        line_start -= 1;
    }
    if line_start < floor {
        return;
    }
    if bytes[line_start..].iter().all(|&b| b == b' ' || b == b'\t') {
        out.truncate(line_start);
    }
}

fn find_comment_close(src: &str, start: usize) -> Option<usize> {
    src[start..].find("#}").map(|pos| start + pos + 2)
}

fn find_tag_close(src: &str, start: usize, close_lead: u8) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = start;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            i += 1;
            continue;
        }
        if b == close_lead && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
            return Some(i + 2);
        }
        i += 1;
    }
    None
}

struct JsonFmtOpts {
    indent: Option<String>,
    sort_keys: bool,
    ensure_ascii: bool,
    item_sep: String,
    key_sep: String,
}

fn parse_indent_opt(val: Option<JinjaValue>) -> Result<Option<String>, JinjaError> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_none() || v.is_undefined() {
        return Ok(None);
    }
    if v.kind() == ValueKind::Bool {
        return Ok(v.is_true().then(|| "  ".to_string()));
    }
    if let Some(s) = v.as_str() {
        return Ok(Some(s.to_string()));
    }
    if let Some(n) = v.as_i64() {
        return Ok(Some(" ".repeat(n.max(0) as usize)));
    }
    Err(JinjaError::new(
        JinjaErrorKind::InvalidOperation,
        format!("tojson indent must be int, bool, string, or none; got {v:?}"),
    ))
}

fn parse_separators_opt(
    val: Option<JinjaValue>,
    has_indent: bool,
) -> Result<(String, String), JinjaError> {
    let Some(v) = val else {
        return Ok(if has_indent {
            (",".to_string(), ": ".to_string())
        } else {
            (",".to_string(), ":".to_string())
        });
    };
    if v.is_none() || v.is_undefined() {
        return Ok(if has_indent {
            (",".to_string(), ": ".to_string())
        } else {
            (",".to_string(), ":".to_string())
        });
    }
    let items: Vec<JinjaValue> = v
        .try_iter()
        .map_err(|_| {
            JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                "tojson separators must be a 2-tuple of strings",
            )
        })?
        .collect();
    if items.len() != 2 {
        return Err(JinjaError::new(
            JinjaErrorKind::InvalidOperation,
            "tojson separators must have length 2",
        ));
    }
    let item_sep = items[0]
        .as_str()
        .ok_or_else(|| {
            JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                "tojson separators[0] must be a string",
            )
        })?
        .to_string();
    let key_sep = items[1]
        .as_str()
        .ok_or_else(|| {
            JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                "tojson separators[1] must be a string",
            )
        })?
        .to_string();
    Ok((item_sep, key_sep))
}

fn python_tojson_filter(
    value: JinjaValue,
    indent: Option<JinjaValue>,
    kwargs: Kwargs,
) -> Result<String, JinjaError> {
    let kw_indent: Option<JinjaValue> = kwargs.get("indent")?;
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let ensure_ascii: bool = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let sep_val: Option<JinjaValue> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;

    let indent_str = parse_indent_opt(kw_indent.or(indent))?;
    let (item_sep, key_sep) = parse_separators_opt(sep_val, indent_str.is_some())?;
    let opts = JsonFmtOpts {
        indent: indent_str,
        sort_keys,
        ensure_ascii,
        item_sep,
        key_sep,
    };
    let mut out = String::new();
    write_json_value(&value, &mut out, 0, &opts)?;
    Ok(out)
}

fn write_json_string(s: &str, out: &mut String, ensure_ascii: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !c.is_ascii() => {
                use std::fmt::Write;
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", unit);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_indent(out: &mut String, indent: &str, depth: usize) {
    for _ in 0..depth {
        out.push_str(indent);
    }
}

fn write_json_value(
    val: &JinjaValue,
    out: &mut String,
    depth: usize,
    opts: &JsonFmtOpts,
) -> Result<(), JinjaError> {
    match val.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if val.is_true() { "true" } else { "false" }),
        ValueKind::String => {
            let s = val.as_str().unwrap_or_default();
            write_json_string(s, out, opts.ensure_ascii);
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<JinjaValue> = val.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(&opts.item_sep);
                }
                if let Some(ind) = &opts.indent {
                    out.push('\n');
                    push_indent(out, ind, depth + 1);
                }
                write_json_value(item, out, depth + 1, opts)?;
            }
            if let Some(ind) = &opts.indent {
                out.push('\n');
                push_indent(out, ind, depth);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut entries: Vec<(String, JinjaValue)> = Vec::new();
            for k in val.try_iter()? {
                let v = val.get_item(&k)?;
                let key_str = k
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| k.to_string());
                entries.push((key_str, v));
            }
            if opts.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if entries.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push_str(&opts.item_sep);
                }
                if let Some(ind) = &opts.indent {
                    out.push('\n');
                    push_indent(out, ind, depth + 1);
                }
                write_json_string(k, out, opts.ensure_ascii);
                out.push_str(&opts.key_sep);
                write_json_value(v, out, depth + 1, opts)?;
            }
            if let Some(ind) = &opts.indent {
                out.push('\n');
                push_indent(out, ind, depth);
            }
            out.push('}');
        }
        _ => {
            let serialized = serde_json::to_string(val).map_err(|err| {
                JinjaError::new(
                    JinjaErrorKind::InvalidOperation,
                    format!("tojson serialization failed: {err}"),
                )
            })?;
            out.push_str(&serialized);
        }
    }
    Ok(())
}

fn compare_jinja_values(a: &JinjaValue, b: &JinjaValue, case_sensitive: bool) -> Ordering {
    if !case_sensitive && let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
        return sa
            .to_lowercase()
            .cmp(&sb.to_lowercase())
            .then_with(|| sa.cmp(sb));
    }
    a.cmp(b)
}

fn python_dictsort_filter(
    value: JinjaValue,
    case_sensitive: Option<bool>,
    by: Option<String>,
    reverse: Option<bool>,
    kwargs: Kwargs,
) -> Result<Vec<JinjaValue>, JinjaError> {
    let cs = kwargs
        .get::<Option<bool>>("case_sensitive")?
        .or(case_sensitive)
        .unwrap_or(false);
    let by_mode = kwargs
        .get::<Option<String>>("by")?
        .or(by)
        .unwrap_or_else(|| "key".to_string());
    let rev = kwargs
        .get::<Option<bool>>("reverse")?
        .or(reverse)
        .unwrap_or(false);
    kwargs.assert_all_used()?;

    let by_value = match by_mode.as_str() {
        "key" => false,
        "value" => true,
        other => {
            return Err(JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                format!("dictsort `by` must be 'key' or 'value', got '{other}'"),
            ));
        }
    };
    if value.kind() != ValueKind::Map {
        return Err(JinjaError::new(
            JinjaErrorKind::InvalidOperation,
            "dictsort requires a mapping",
        ));
    }
    let mut pairs: Vec<(JinjaValue, JinjaValue)> = Vec::new();
    for k in value.try_iter()? {
        let v = value.get_item(&k)?;
        pairs.push((k, v));
    }
    pairs.sort_by(|a, b| {
        let ord = if by_value {
            compare_jinja_values(&a.1, &b.1, cs)
        } else {
            compare_jinja_values(&a.0, &b.0, cs)
        };
        if rev { ord.reverse() } else { ord }
    });
    Ok(pairs
        .into_iter()
        .map(|(k, v)| JinjaValue::from(vec![k, v]))
        .collect())
}
