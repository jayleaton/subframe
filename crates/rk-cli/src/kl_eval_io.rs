//! Token-source loading and HTTP `/v1/internal/teacher_force` client for `subframe kl-eval`.

use crate::kl_eval::{KlArgs, TeacherForceTrace, TopKRow};
use rk_tokenizer::{MockTokenizer, Tokenizer, load_from_dir, load_from_path_with_model_dir};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

pub(crate) fn canonical_prompt_tokens(count: usize) -> Vec<u32> {
    let mut s: u64 = 0x524b_4b4c_4556_414cu64;
    (0..count)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (((z ^ (z >> 31)) as u32) % 4092) + 4
        })
        .collect()
}

pub(crate) fn resolve_input_tokens(cfg: &KlArgs, model_dir: &str) -> Result<Vec<u32>, String> {
    let mut ids = if let Some(path) = cfg.tokens_file.as_deref() {
        load_tokens_file(path)?
    } else if let Some(path) = cfg.prompt_file.as_deref() {
        load_prompt_file_tokens(path, model_dir, cfg.tokenizer.as_deref())?
    } else {
        canonical_prompt_tokens(cfg.tokens)
    };
    if cfg.tokens_explicit && ids.len() > cfg.tokens {
        ids.truncate(cfg.tokens);
    }
    if ids.is_empty() {
        return Err("resolved kl-eval token sequence is empty".into());
    }
    Ok(ids)
}

fn load_tokens_file(path: &str) -> Result<Vec<u32>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read --tokens-file `{path}`: {e}"))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in --tokens-file `{path}`: {e}"))?;
    let arr = match &val {
        Value::Array(a) => a,
        Value::Object(map) => map
            .get("tokens")
            .or_else(|| map.get("token_ids"))
            .and_then(Value::as_array)
            .ok_or_else(|| {
                format!(
                    "--tokens-file `{path}` JSON object must contain a `tokens` or `token_ids` array"
                )
            })?,
        _ => {
            return Err(format!(
                "--tokens-file `{path}` must be a JSON array or object with `tokens`/`token_ids`"
            ));
        }
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("--tokens-file `{path}` entry[{idx}] is not a u32: {item}"))?;
        out.push(id);
    }
    Ok(out)
}

fn load_prompt_file_tokens(
    path: &str,
    model_dir: &str,
    tokenizer_path: Option<&str>,
) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read --prompt-file `{path}`: {e}"))?;
    let dir = Path::new(model_dir);
    let is_mock = {
        let t = model_dir.trim();
        t.is_empty() || t.eq_ignore_ascii_case("mock") || t.eq_ignore_ascii_case("mock/weights")
    };
    let tok: Arc<dyn Tokenizer> = if let Some(tp) = tokenizer_path {
        let (t, _) = load_from_path_with_model_dir(tp, dir.is_dir().then_some(dir))
            .map_err(|e| format!("failed to load tokenizer from `{tp}`: {e}"))?;
        Arc::from(t)
    } else if dir.join("tokenizer.json").is_file()
        || dir
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .is_file()
    {
        let (t, _) = load_from_dir(dir).map_err(|e| format!("failed to load tokenizer: {e}"))?;
        Arc::from(t)
    } else if is_mock {
        Arc::new(MockTokenizer)
    } else {
        return Err(format!(
            "--prompt-file requires a tokenizer (`{model_dir}/tokenizer.json` not found); pass `--tokenizer <path>`"
        ));
    };
    Ok(tok.encode(&text))
}

pub(crate) fn decode_chunked_bytes(mut bytes: &[u8]) -> Result<Vec<u8>, String> {
    let (mut out, mut saw_eof) = (Vec::new(), false);
    while let Some(end) = bytes.windows(2).position(|w| w == b"\r\n") {
        let line = std::str::from_utf8(&bytes[..end]).map_err(|_| "bad chunk UTF-8")?;
        let len_s = line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(len_s, 16).map_err(|_| format!("bad chunk `{len_s}`"))?;
        let rest = &bytes[end + 2..];
        if len == 0 {
            if rest != b"\r\n" && !rest.ends_with(b"\r\n\r\n") {
                return Err("truncated chunked trailer".into());
            }
            saw_eof = true;
            break;
        }
        if rest.len() < len {
            return Err(format!("truncated chunk: need {len}, got {}", rest.len()));
        }
        out.extend_from_slice(&rest[..len]);
        bytes = rest[len..]
            .strip_prefix(b"\r\n")
            .ok_or("missing chunk CRLF")?;
    }
    if !saw_eof {
        return Err("truncated chunked response: missing 0 chunk".into());
    }
    Ok(out)
}

fn parse_f32_finite(v: &Value, ctx: &str) -> Result<f32, String> {
    let x = v.as_f64().ok_or_else(|| format!("{ctx} not finite: {v}"))?;
    let f = x as f32;
    if !x.is_finite() || !f.is_finite() {
        return Err(format!("{ctx} non-finite f32: {x}"));
    }
    Ok(f)
}

pub(crate) fn parse_http_trace(doc: &Value) -> Result<TeacherForceTrace, String> {
    let vocab_size = match doc.get("vocab_size") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_u64().and_then(|x| u32::try_from(x).ok()).unwrap_or(0);
            if n == 0 {
                return Err(format!("invalid vocab_size: {v}"));
            }
            Some(n)
        }
    };
    let rows_arr = doc["rows"].as_array().ok_or("missing `rows`")?;
    let mut rows = Vec::with_capacity(rows_arr.len());
    for (r, row) in rows_arr.iter().enumerate() {
        let ids_a = row["top_ids"].as_array().ok_or("missing top_ids")?;
        let log_a = row["top_logits"].as_array().ok_or("missing top_logits")?;
        let mut top_ids = Vec::with_capacity(ids_a.len());
        let mut top_logits = Vec::with_capacity(log_a.len());
        for (j, v) in ids_a.iter().enumerate() {
            let id = v.as_u64().and_then(|n| u32::try_from(n).ok());
            top_ids.push(id.ok_or_else(|| format!("row {r} bad top_ids[{j}]: {v}"))?);
        }
        for (j, v) in log_a.iter().enumerate() {
            top_logits.push(parse_f32_finite(v, &format!("row {r} top_logits[{j}]"))?);
        }
        let row_lse = parse_f32_finite(&row["row_lse"], &format!("row {r} row_lse"))?;
        rows.push(TopKRow {
            top_ids,
            top_logits,
            row_lse,
        });
    }
    Ok(TeacherForceTrace {
        backend: doc["backend"].as_str().unwrap_or("unknown").into(),
        model_id: doc["model_id"].as_str().unwrap_or("unknown").into(),
        vocab_size,
        rows,
    })
}

pub(crate) fn trace_via_http(
    url: &str,
    mode: &str,
    ids: &[u32],
    k: u32,
    chunk_size: Option<u32>,
    eval_start: usize,
) -> Result<TeacherForceTrace, String> {
    let s = url.strip_prefix("http://").ok_or("only http://")?;
    let (hp, pfx) = s
        .find('/')
        .map_or((s, ""), |i| (&s[..i], s[i..].trim_end_matches('/')));
    let addr = if hp.contains(':') {
        hp.to_string()
    } else {
        format!("{hp}:80")
    };
    let mut payload = json!({ "token_ids": ids, "top_k": k, "mode": mode });
    if let Some(cs) = chunk_size {
        payload["chunk_size"] = json!(cs);
    }
    if eval_start > 0 {
        payload["eval_start"] = json!(eval_start as u32);
    }
    let body = payload.to_string();
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let req = format!(
        "POST {pfx}/v1/internal/teacher_force HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("bad HTTP")?;
    let head = String::from_utf8_lossy(&raw[..sep]);
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let bytes = if chunked {
        decode_chunked_bytes(&raw[sep + 4..])?
    } else {
        raw[sep + 4..].to_vec()
    };
    let text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
    if status != 200 {
        return Err(format!("teacher_force HTTP {status}: {text}"));
    }
    parse_http_trace(&serde_json::from_str(&text).map_err(|e| e.to_string())?)
}
