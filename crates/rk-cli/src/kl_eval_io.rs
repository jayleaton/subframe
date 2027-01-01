//! Token loading, independent `--ref-logits` parsing, and HTTP `/v1/internal/teacher_force` I/O.

use crate::kl_eval::{DispatchTrace, KlArgs, TeacherForceTrace, TopKRow};
use crate::provenance::{
    ELIGIBILITY_SELF_ONLY, is_valid_sha256_hex, sha256_file_hex, sha256_tokens_hex,
    strip_sha256_prefix,
};
use rk_tokenizer::{MockTokenizer, Tokenizer, load_from_dir, load_from_path_with_model_dir};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

pub(crate) const DEFAULT_CANONICAL_SEED: u64 = 0x524b_4b4c_4556_414c;

#[derive(Debug, Clone)]
pub(crate) struct ResolvedInputTokens {
    pub(crate) ids: Vec<u32>,
    pub(crate) corpus: String,
    pub(crate) corpus_sha256: Option<String>,
    pub(crate) seed: Option<u64>,
}

pub(crate) fn canonical_prompt_tokens(count: usize, seed: u64) -> Vec<u32> {
    let mut s: u64 = seed;
    (0..count)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (((z ^ (z >> 31)) as u32) % 4092) + 4
        })
        .collect()
}

pub(crate) fn resolve_input_tokens(
    cfg: &KlArgs,
    model_dir: &str,
) -> Result<ResolvedInputTokens, String> {
    let (mut ids, corpus, corpus_sha256, seed) = if let Some(path) = cfg.tokens_file.as_deref() {
        let sha = sha256_file_hex(Path::new(path)).ok();
        (load_tokens_file(path)?, "tokens_file".into(), sha, cfg.seed)
    } else if let Some(path) = cfg.prompt_file.as_deref() {
        let sha = sha256_file_hex(Path::new(path)).ok();
        (
            load_prompt_file_tokens(path, model_dir, cfg.tokenizer.as_deref())?,
            "prompt_file".into(),
            sha,
            cfg.seed,
        )
    } else {
        let s = cfg.seed.unwrap_or(DEFAULT_CANONICAL_SEED);
        (
            canonical_prompt_tokens(cfg.tokens, s),
            "canonical_prng".into(),
            None,
            Some(s),
        )
    };
    if cfg.tokens_explicit && ids.len() > cfg.tokens {
        ids.truncate(cfg.tokens);
    }
    if ids.is_empty() {
        return Err("resolved kl-eval token sequence is empty".into());
    }
    Ok(ResolvedInputTokens {
        ids,
        corpus,
        corpus_sha256,
        seed,
    })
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

fn parse_rows(rows_arr: &[Value]) -> Result<Vec<TopKRow>, String> {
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
    Ok(rows)
}

pub(crate) fn normalize_http_url(url: &str) -> Result<(String, String, String), String> {
    let s = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported URL `{url}` (only http:// is supported)"))?;
    let (hp, pfx) = s
        .find('/')
        .map_or((s, ""), |i| (&s[..i], s[i..].trim_end_matches('/')));
    let (host, port) = if let Some(rest) = hp.strip_prefix('[') {
        let (h, after) = rest
            .split_once(']')
            .ok_or_else(|| format!("malformed IPv6 host in `{url}`"))?;
        let p = after.strip_prefix(':').unwrap_or("80");
        (h.to_ascii_lowercase(), p.to_string())
    } else if let Some((h, p)) = hp.rsplit_once(':') {
        (h.to_ascii_lowercase(), p.to_string())
    } else {
        (hp.to_ascii_lowercase(), "80".to_string())
    };
    let canon_host = match host.as_str() {
        "localhost" | "::1" | "0.0.0.0" => "127.0.0.1".to_string(),
        other => other.to_string(),
    };
    let addr = if hp.contains(':') {
        hp.to_string()
    } else {
        format!("{hp}:80")
    };
    let canonical = format!("http://{canon_host}:{port}{pfx}");
    Ok((addr, pfx.to_string(), canonical))
}

fn http_exchange(addr: &str, req: &str) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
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
    Ok((status, text))
}

fn fetch_http_capabilities(addr: &str, pfx: &str) -> Option<Value> {
    let req =
        format!("GET {pfx}/v1/capabilities HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    let (status, text) = http_exchange(addr, &req).ok()?;
    (status == 200)
        .then(|| serde_json::from_str::<Value>(&text).ok())
        .flatten()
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
    let rows = parse_rows(rows_arr)?;
    let dispatch = doc.get("dispatch").and_then(DispatchTrace::from_json);
    let opt_s = |k: &str| doc.get(k).and_then(Value::as_str).map(str::to_string);
    Ok(TeacherForceTrace {
        source: "http".into(),
        backend: doc["backend"].as_str().unwrap_or("unknown").into(),
        model_id: doc["model_id"].as_str().unwrap_or("unknown").into(),
        vocab_size,
        build_sha256: opt_s("build_sha256").or_else(|| opt_s("build_digest")),
        weights_sha256: opt_s("weights_sha256").or_else(|| opt_s("weights_digest")),
        tokenizer_sha256: opt_s("tokenizer_sha256").or_else(|| opt_s("tokenizer_digest")),
        template_sha256: opt_s("template_sha256").or_else(|| opt_s("template_digest")),
        config_digest: opt_s("config_digest"),
        flags_digest: opt_s("flags_digest"),
        server_instance_id: opt_s("server_instance_id").or_else(|| opt_s("endpoint_id")),
        backend_identity: opt_s("backend_identity"),
        hardware: doc.get("hardware").cloned().unwrap_or(Value::Null),
        weight_format: opt_s("weight_format")
            .or_else(|| dispatch.as_ref().map(|d| d.weight_format.clone())),
        flags: doc
            .get("flags")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        dispatch,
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
    let (addr, pfx, _canon) = normalize_http_url(url)?;
    let mut payload = json!({ "token_ids": ids, "top_k": k, "mode": mode });
    if let Some(cs) = chunk_size {
        payload["chunk_size"] = json!(cs);
    }
    if eval_start > 0 {
        payload["eval_start"] = json!(eval_start as u32);
    }
    let body = payload.to_string();
    let req = format!(
        "POST {pfx}/v1/internal/teacher_force HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (status, text) = http_exchange(&addr, &req)?;
    if status != 200 {
        return Err(format!("teacher_force HTTP {status}: {text}"));
    }
    let doc: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let mut trace = parse_http_trace(&doc)?;
    if (trace.build_sha256.is_none()
        || trace.server_instance_id.is_none()
        || trace.hardware.is_null())
        && let Some(caps) = fetch_http_capabilities(&addr, &pfx)
    {
        if trace.build_sha256.is_none() {
            trace.build_sha256 = caps
                .get("build_sha256")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if trace.server_instance_id.is_none() {
            trace.server_instance_id = caps
                .get("server_instance_id")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if trace.backend_identity.is_none() {
            trace.backend_identity = caps
                .get("backend_identity")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if trace.hardware.is_null() {
            trace.hardware = json!({
                "device": caps.get("device").cloned().unwrap_or(Value::Null),
                "isa": caps.get("isa").cloned().unwrap_or(Value::Null),
                "topology": caps.get("topology").cloned().unwrap_or(Value::Null),
            });
        }
    }
    Ok(trace)
}

/// Load and strictly validate an offline independent reference logits JSON file (`--ref-logits`).
pub(crate) fn load_ref_logits_file(
    path: &str,
    expected_ids: &[u32],
    expected_eval_start: usize,
    regime_name: Option<&str>,
    allow_self_ref: bool,
) -> Result<TeacherForceTrace, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read --ref-logits `{path}`: {e}"))?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in --ref-logits `{path}`: {e}"))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| format!("--ref-logits `{path}` must be a JSON object"))?;

    if !allow_self_ref {
        let comp_kind = obj
            .get("comparison_kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let ref_obj = obj.get("reference").and_then(Value::as_object);
        let has_derived = obj
            .get("derived_from")
            .or_else(|| ref_obj.and_then(|r| r.get("derived_from")))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if obj.get("eligibility").and_then(Value::as_str) == Some(ELIGIBILITY_SELF_ONLY)
            || matches!(
                comp_kind.as_str(),
                "SELF_CONSISTENCY_ONLY" | "SELF" | "MOCK" | "MOCK_SELF" | "REPEATABILITY_ONLY"
            )
            || obj.get("self_reference").and_then(Value::as_bool) == Some(true)
            || obj.get("self_consistency_only").and_then(Value::as_bool) == Some(true)
            || obj.get("circular_reference").and_then(Value::as_bool) == Some(true)
            || obj.get("source_role").and_then(Value::as_str) == Some("candidate")
            || ref_obj
                .and_then(|r| r.get("independent"))
                .and_then(Value::as_bool)
                == Some(false)
            || ref_obj
                .and_then(|r| r.get("circular"))
                .and_then(Value::as_bool)
                == Some(true)
            || has_derived
        {
            return Err(format!(
                "--ref-logits `{path}` is marked self-consistency/circular/candidate-only and cannot be used as an independent reference"
            ));
        }
    }

    let sub = regime_name
        .and_then(|rn| obj.get("regimes").and_then(|r| r.get(rn)))
        .and_then(Value::as_object);

    let pick_str = |key: &str| -> Option<String> {
        sub.and_then(|m| m.get(key))
            .or_else(|| obj.get(key))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };

    let backend = pick_str("backend")
        .or_else(|| pick_str("engine"))
        .ok_or_else(|| format!("--ref-logits `{path}` missing verifiable `backend`/`engine`"))?;
    if backend.eq_ignore_ascii_case("unknown")
        || (!allow_self_ref && backend.eq_ignore_ascii_case("cpu_mock"))
    {
        return Err(format!(
            "--ref-logits `{path}` has invalid or mock backend `{backend}`"
        ));
    }
    let model_id = pick_str("model_id")
        .ok_or_else(|| format!("--ref-logits `{path}` missing verifiable `model_id`"))?;
    if model_id.eq_ignore_ascii_case("unknown") {
        return Err(format!("--ref-logits `{path}` has unverifiable `model_id`"));
    }
    let build_sha256 = pick_str("build_sha256")
        .or_else(|| pick_str("build_digest"))
        .or_else(|| pick_str("binary_sha256"))
        .filter(|s| is_valid_sha256_hex(s))
        .map(|s| strip_sha256_prefix(&s).to_ascii_lowercase())
        .ok_or_else(|| {
            format!(
                "--ref-logits `{path}` missing valid 64-hex `build_sha256`/`build_digest` provenance"
            )
        })?;

    // Verify exact input alignment (non-null token_ids array or valid 64-hex token_ids_sha256 + eval_start).
    let expected_sha = sha256_tokens_hex(expected_ids);
    let raw_ids = sub
        .and_then(|m| m.get("token_ids"))
        .or_else(|| obj.get("token_ids"));
    let raw_sha = sub
        .and_then(|m| m.get("token_ids_sha256"))
        .or_else(|| obj.get("token_ids_sha256"));
    let (mut verified_ids, mut verified_sha) = (false, false);
    if let Some(val) = raw_ids {
        let arr = val.as_array().ok_or_else(|| {
            format!("--ref-logits `{path}` `token_ids` must be a JSON array, got {val}")
        })?;
        let file_ids: Result<Vec<u32>, _> = arr
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| format!("--ref-logits `{path}` invalid token_id {v}"))
            })
            .collect();
        let file_ids = file_ids?;
        if file_ids != expected_ids {
            return Err(format!(
                "--ref-logits `{path}` token_ids do not match candidate inputs (len {} vs {})",
                file_ids.len(),
                expected_ids.len()
            ));
        }
        verified_ids = true;
    }
    if let Some(val) = raw_sha {
        let sha = val
            .as_str()
            .filter(|s| is_valid_sha256_hex(s))
            .ok_or_else(|| {
                format!(
                    "--ref-logits `{path}` `token_ids_sha256` must be a valid 64-hex SHA-256 string"
                )
            })?;
        if !strip_sha256_prefix(sha).eq_ignore_ascii_case(&expected_sha) {
            return Err(format!(
                "--ref-logits `{path}` token_ids_sha256 mismatch (file={sha}, expected={expected_sha})"
            ));
        }
        verified_sha = true;
    }
    if !verified_ids && !verified_sha {
        return Err(format!(
            "--ref-logits `{path}` must include a valid `token_ids` array or 64-hex `token_ids_sha256` to prove identical inputs"
        ));
    }
    let raw_es = sub
        .and_then(|m| m.get("eval_start"))
        .or_else(|| obj.get("eval_start"));
    match raw_es {
        Some(v) => {
            let es = v.as_u64().ok_or_else(|| {
                format!("--ref-logits `{path}` `eval_start` must be a non-negative integer")
            })? as usize;
            if es != expected_eval_start {
                return Err(format!(
                    "--ref-logits `{path}` eval_start={es} does not match candidate eval_start={expected_eval_start}"
                ));
            }
        }
        None if expected_eval_start > 0 => {
            return Err(format!(
                "--ref-logits `{path}` missing explicit `eval_start` (candidate eval_start={expected_eval_start})"
            ));
        }
        None => {}
    }

    let rows_val = sub
        .and_then(|m| m.get("rows"))
        .or_else(|| obj.get("rows"))
        .and_then(Value::as_array)
        .ok_or_else(|| format!("--ref-logits `{path}` missing `rows` array"))?;
    let rows = parse_rows(rows_val)?;
    let vocab_size = sub
        .and_then(|m| m.get("vocab_size"))
        .or_else(|| obj.get("vocab_size"))
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok());
    let backend_identity = pick_str("backend_identity")
        .unwrap_or_else(|| format!("{backend}:{model_id}:{}", &build_sha256[..16]));
    let flags = sub
        .and_then(|m| m.get("flags"))
        .or_else(|| obj.get("flags"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    Ok(TeacherForceTrace {
        source: "logits_file".into(),
        backend,
        model_id,
        vocab_size,
        build_sha256: Some(build_sha256),
        weights_sha256: pick_str("weights_sha256").or_else(|| pick_str("weights_digest")),
        tokenizer_sha256: pick_str("tokenizer_sha256").or_else(|| pick_str("tokenizer_digest")),
        template_sha256: pick_str("template_sha256").or_else(|| pick_str("template_digest")),
        config_digest: pick_str("config_digest"),
        flags_digest: pick_str("flags_digest"),
        server_instance_id: pick_str("server_instance_id").or_else(|| pick_str("endpoint_id")),
        backend_identity: Some(backend_identity),
        hardware: obj.get("hardware").cloned().unwrap_or(Value::Null),
        weight_format: pick_str("weight_format").or_else(|| pick_str("precision")),
        flags,
        dispatch: None,
        rows,
    })
}
