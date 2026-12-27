//! `subframe kl-eval` subcommand: exact float64 Top-and-KLD teacher-forced KL evaluation.

use crate::manifest::Manifest;
use crate::{help, next_arg, open_loaded_core_with_launch, parse_u32, parse_usize};
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_DETERMINISTIC,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, StepInputView, StepOutputView,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;

#[derive(Debug, Clone)]
pub(crate) struct TopKRow {
    pub(crate) top_ids: Vec<u32>,
    pub(crate) top_logits: Vec<f32>,
    pub(crate) row_lse: f32,
}

#[derive(Debug, Clone)]
struct TeacherForceTrace {
    backend: String,
    model_id: String,
    rows: Vec<TopKRow>,
}

struct KlArgs {
    manifest: Option<String>,
    core: Option<String>,
    ref_core: Option<String>,
    url: Option<String>,
    ref_url: Option<String>,
    mode: String,
    tokens: usize,
    top_k: u32,
    device: Option<u32>,
    model: Option<String>,
    ref_model: Option<String>,
    out: Option<String>,
}

impl Default for KlArgs {
    fn default() -> Self {
        Self {
            manifest: None,
            core: None,
            ref_core: None,
            url: None,
            ref_url: None,
            mode: "decode16".to_string(),
            tokens: 256,
            top_k: 64,
            device: None,
            model: None,
            ref_model: None,
            out: None,
        }
    }
}

fn parse_args(args: &[String]) -> Result<Option<KlArgs>, String> {
    let mut cfg = KlArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--ref-core" => cfg.ref_core = Some(next_arg(args, &mut i, "--ref-core")?.to_string()),
            "--url" => cfg.url = Some(next_arg(args, &mut i, "--url")?.to_string()),
            "--ref-url" => cfg.ref_url = Some(next_arg(args, &mut i, "--ref-url")?.to_string()),
            "--mode" => cfg.mode = next_arg(args, &mut i, "--mode")?.to_string(),
            "--tokens" => {
                cfg.tokens = parse_usize(next_arg(args, &mut i, "--tokens")?, "--tokens")?;
            }
            "--top-k" => cfg.top_k = parse_u32(next_arg(args, &mut i, "--top-k")?, "--top-k")?,
            "--device" => {
                cfg.device = Some(parse_u32(next_arg(args, &mut i, "--device")?, "--device")?);
            }
            "--model" => cfg.model = Some(next_arg(args, &mut i, "--model")?.to_string()),
            "--ref-model" => {
                cfg.ref_model = Some(next_arg(args, &mut i, "--ref-model")?.to_string());
            }
            "--out" => cfg.out = Some(next_arg(args, &mut i, "--out")?.to_string()),
            "--json" => {}
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown `subframe kl-eval` option `{other}`")),
        }
        i += 1;
    }
    if !matches!(cfg.mode.as_str(), "decode" | "decode16" | "prefill") {
        return Err(format!(
            "unsupported --mode `{}` (expected decode, decode16, or prefill)",
            cfg.mode
        ));
    }
    if cfg.tokens == 0 || cfg.top_k == 0 {
        return Err("--tokens and --top-k must both be >= 1".to_string());
    }
    Ok(Some(cfg))
}

fn canonical_prompt_tokens(count: usize) -> Vec<u32> {
    let mut state: u64 = 0x524b_4b4c_4556_414cu64;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // Keep token IDs within a safe lower range valid for all standard vocabs (>= 4096).
        out.push(((z as u32) % 4092) + 4);
    }
    out
}

fn trace_in_process(
    core_spec: &str,
    manifest: Option<&Manifest>,
    model_dir: &str,
    device: u32,
    mode: &str,
    token_ids: &[u32],
    top_k: u32,
) -> Result<TeacherForceTrace, String> {
    let launch = Manifest::resolve_launch_config(
        manifest,
        model_dir.to_string(),
        device,
        4,
        (token_ids.len() + 16) as u32,
    )?;
    let (_lib, mut core) = open_loaded_core_with_launch(core_spec, &launch)?;
    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
    if !meta.supports_logits_topk() {
        return Err(format!(
            "core `{core_spec}` (model `{}`, backend `{}`) does not advertise \
             SF_CORE_CAP_LOGITS_TOPK required by `subframe kl-eval`",
            meta.model_id(),
            meta.backend_name()
        ));
    }
    let slot_id = core.slot_alloc().map_err(|e| e.to_string())?;
    let k = top_k.min(meta.model.vocab_size) as usize;
    let n = token_ids.len();
    let mut rows = Vec::with_capacity(n);

    if mode == "prefill" {
        let mut out_tok = [0u32; 1];
        let mut out_ids = vec![0u32; n * k];
        let mut out_logits = vec![0.0f32; n * k];
        let mut out_lse = vec![0.0f32; n];
        let step_in = StepInputView {
            mode: SF_STEP_PREFILL,
            flags: SF_STEP_FLAG_DETERMINISTIC
                | SF_STEP_FLAG_RETURN_TOPK
                | SF_STEP_FLAG_ALL_ROW_LOGITS,
            top_k: k as u32,
            slot_ids: &[slot_id],
            pos_offsets: &[0],
            row_counts: &[n as u32],
            token_ids,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: Some(&mut out_tok),
            out_accepted_counts: None,
            out_top_ids: Some(&mut out_ids),
            out_top_logits: Some(&mut out_logits),
            out_row_lse: Some(&mut out_lse),
            out_topk_rows_cap: n as u32,
        };
        let res = core.step(&step_in, &mut step_out, None);
        let _ = core.slot_free(slot_id);
        res.map_err(|e| format!("prefill teacher_force failed: {e}"))?;
        for r in 0..n {
            rows.push(TopKRow {
                top_ids: out_ids[r * k..(r + 1) * k].to_vec(),
                top_logits: out_logits[r * k..(r + 1) * k].to_vec(),
                row_lse: out_lse[r],
            });
        }
    } else {
        let mut out_tok = [0u32; 1];
        let mut out_ids = vec![0u32; k];
        let mut out_logits = vec![0.0f32; k];
        let mut out_lse = [0.0f32; 1];
        for (pos, &tok) in token_ids.iter().enumerate() {
            let step_mode = if pos == 0 {
                SF_STEP_PREFILL
            } else {
                SF_STEP_DECODE
            };
            let step_in = StepInputView {
                mode: step_mode,
                flags: SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK,
                top_k: k as u32,
                slot_ids: &[slot_id],
                pos_offsets: &[pos as u32],
                row_counts: &[1],
                token_ids: &[tok],
                vision_span_counts: None,
                vision_spans: None,
            };
            let mut step_out = StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut out_ids),
                out_top_logits: Some(&mut out_logits),
                out_row_lse: Some(&mut out_lse),
                out_topk_rows_cap: 1,
            };
            if let Err(err) = core.step(&step_in, &mut step_out, None) {
                let _ = core.slot_free(slot_id);
                return Err(format!("decode teacher_force failed at pos {pos}: {err}"));
            }
            rows.push(TopKRow {
                top_ids: out_ids.clone(),
                top_logits: out_logits.clone(),
                row_lse: out_lse[0],
            });
        }
        let _ = core.slot_free(slot_id);
    }

    Ok(TeacherForceTrace {
        backend: meta.backend_name().to_string(),
        model_id: meta.model_id().to_string(),
        rows,
    })
}

fn parse_http_host_port(url: &str) -> Result<(String, String), String> {
    let stripped = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported, got `{url}`"))?;
    let (host_port, path_prefix) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], stripped[idx..].trim_end_matches('/')),
        None => (stripped, ""),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    Ok((addr, format!("{path_prefix}/v1/internal/teacher_force")))
}

fn decode_chunked_bytes(mut bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while let Some(line_end) = bytes.windows(2).position(|w| w == b"\r\n") {
        let len_line = std::str::from_utf8(&bytes[..line_end])
            .map_err(|_| "invalid UTF-8 in HTTP chunk size".to_string())?;
        let len_str = len_line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(len_str, 16)
            .map_err(|_| format!("invalid HTTP chunk size `{len_str}`"))?;
        let rest = &bytes[line_end + 2..];
        if len == 0 {
            break;
        }
        if rest.len() < len {
            return Err(format!(
                "truncated HTTP chunk: expected {len} bytes, got {}",
                rest.len()
            ));
        }
        out.extend_from_slice(&rest[..len]);
        let after = &rest[len..];
        bytes = after.strip_prefix(b"\r\n").unwrap_or(after);
    }
    Ok(out)
}

fn trace_via_http(
    url: &str,
    mode: &str,
    token_ids: &[u32],
    top_k: u32,
) -> Result<TeacherForceTrace, String> {
    let (addr, path) = parse_http_host_port(url)?;
    let body = json!({
        "token_ids": token_ids,
        "top_k": top_k,
        "mode": mode,
    })
    .to_string();
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("HTTP read failed: {e}"))?;
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let head = String::from_utf8_lossy(&raw[..sep]);
    let resp_bytes = &raw[sep + 4..];
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let body_bytes = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked_bytes(resp_bytes)?
    } else {
        resp_bytes.to_vec()
    };
    let decoded = String::from_utf8(body_bytes)
        .map_err(|e| format!("invalid UTF-8 in teacher_force response: {e}"))?;
    if status != 200 {
        return Err(format!("teacher_force HTTP {status}: {decoded}"));
    }
    let doc: Value =
        serde_json::from_str(&decoded).map_err(|e| format!("invalid teacher_force JSON: {e}"))?;
    let backend = doc["backend"].as_str().unwrap_or("unknown").to_string();
    let model_id = doc["model_id"].as_str().unwrap_or("unknown").to_string();
    let rows_arr = doc["rows"]
        .as_array()
        .ok_or_else(|| "teacher_force response missing `rows`".to_string())?;
    let mut rows = Vec::with_capacity(rows_arr.len());
    for row in rows_arr {
        let top_ids = row["top_ids"]
            .as_array()
            .ok_or_else(|| "row missing top_ids".to_string())?
            .iter()
            .filter_map(|v| v.as_u64().map(|n| n as u32))
            .collect();
        let top_logits = row["top_logits"]
            .as_array()
            .ok_or_else(|| "row missing top_logits".to_string())?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let row_lse = row["row_lse"]
            .as_f64()
            .ok_or_else(|| "row missing row_lse".to_string())? as f32;
        rows.push(TopKRow {
            top_ids,
            top_logits,
            row_lse,
        });
    }
    Ok(TeacherForceTrace {
        backend,
        model_id,
        rows,
    })
}

/// Compute exact float64 Top-and-KLD (`KL(ref || cand)`) for one token position.
pub(crate) fn row_top_and_kld(reference: &TopKRow, candidate: &TopKRow) -> f64 {
    let ref_lse = f64::from(reference.row_lse);
    let cand_lse = f64::from(candidate.row_lse);
    let mut cand_map: HashMap<u32, f64> = HashMap::with_capacity(candidate.top_ids.len());
    let mut cand_min_lp = f64::INFINITY;
    for (&id, &logit) in candidate.top_ids.iter().zip(candidate.top_logits.iter()) {
        let lp = f64::from(logit) - cand_lse;
        if lp < cand_min_lp {
            cand_min_lp = lp;
        }
        cand_map.insert(id, lp);
    }
    let fallback_lp = if cand_min_lp.is_finite() {
        cand_min_lp - 2.0
    } else {
        -30.0
    };

    let mut p_sum = 0.0f64;
    let mut q_on_ref_sum = 0.0f64;
    let mut kl = 0.0f64;

    for (&id, &ref_logit) in reference.top_ids.iter().zip(reference.top_logits.iter()) {
        let log_p = f64::from(ref_logit) - ref_lse;
        let p = log_p.exp();
        if p <= 0.0 || !p.is_finite() {
            continue;
        }
        let log_q = cand_map.get(&id).copied().unwrap_or(fallback_lp);
        p_sum += p;
        q_on_ref_sum += log_q.exp();
        kl += p * (log_p - log_q);
    }

    let p_tail = (1.0 - p_sum).max(0.0);
    if p_tail > 1e-12 {
        let q_tail = (1.0 - q_on_ref_sum).max(1e-12);
        kl += p_tail * (p_tail.ln() - q_tail.ln());
    }
    if !kl.is_finite() || kl < 1e-12 {
        0.0
    } else {
        kl
    }
}

fn percentile_f64(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn cmd_kl_eval(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::kl_eval_help());
    };
    let manifest_opt = Manifest::discover(cfg.manifest.as_deref())?;
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);
    let core_spec = cfg
        .core
        .or_else(|| manifest.and_then(|m| m.core_library.clone()))
        .unwrap_or_else(|| "mock".to_string());
    let model_dir = cfg
        .model
        .or_else(|| manifest.and_then(|m| m.model.clone()))
        .unwrap_or_else(|| "mock/weights".to_string());
    let ref_core = cfg.ref_core.unwrap_or_else(|| {
        if cfg.ref_model.is_some() {
            core_spec.clone()
        } else {
            "mock".to_string()
        }
    });
    let ref_model_dir = cfg.ref_model.unwrap_or_else(|| model_dir.clone());
    let ref_manifest = if ref_core == core_spec {
        manifest
    } else {
        None
    };
    let device = cfg
        .device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);

    let token_ids = canonical_prompt_tokens(cfg.tokens);

    let cand = if let Some(url) = &cfg.url {
        trace_via_http(url, &cfg.mode, &token_ids, cfg.top_k)?
    } else {
        trace_in_process(
            &core_spec, manifest, &model_dir, device, &cfg.mode, &token_ids, cfg.top_k,
        )?
    };
    let reference = if let Some(ref_url) = &cfg.ref_url {
        trace_via_http(ref_url, &cfg.mode, &token_ids, cfg.top_k)?
    } else {
        trace_in_process(
            &ref_core,
            ref_manifest,
            &ref_model_dir,
            device,
            &cfg.mode,
            &token_ids,
            cfg.top_k,
        )?
    };

    if cand.rows.len() != reference.rows.len() || cand.rows.is_empty() {
        return Err(format!(
            "teacher_force row mismatch: candidate={}, reference={}",
            cand.rows.len(),
            reference.rows.len()
        ));
    }

    let mut row_kls = Vec::with_capacity(cand.rows.len());
    let mut top1_matches = 0usize;
    for (r, c) in reference.rows.iter().zip(cand.rows.iter()) {
        row_kls.push(row_top_and_kld(r, c));
        if r.top_ids.first() == c.top_ids.first() {
            top1_matches += 1;
        }
    }

    let n = row_kls.len();
    let mean_kl = row_kls.iter().sum::<f64>() / (n as f64);
    let mut sorted = row_kls;
    sorted.sort_by(f64::total_cmp);
    let peak_kl = sorted.last().copied().unwrap_or(0.0);
    let p95_kl = percentile_f64(&sorted, 0.95);
    let p99_kl = percentile_f64(&sorted, 0.99);
    let top1_match_rate = (top1_matches as f64) / (n as f64);

    let doc = json!({
        "backend": cand.backend,
        "model_id": cand.model_id,
        "mode": cfg.mode,
        "tokens_compared": n,
        "top_k": cfg.top_k,
        "mean_kl": mean_kl,
        "peak_kl": peak_kl,
        "p95_kl": p95_kl,
        "p99_kl": p99_kl,
        "top1_match_rate": top1_match_rate,
    });
    let pretty = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    if let Some(out_path) = &cfg.out {
        if let Some(parent) = std::path::Path::new(out_path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir: {e}"))?;
        }
        std::fs::write(out_path, format!("{pretty}\n"))
            .map_err(|e| format!("failed to write {out_path}: {e}"))?;
    }
    Ok(pretty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kld_is_zero_on_identical_and_positive_on_perturbed_distributions() {
        let lse = (2.0f64.exp() + 1.0f64.exp() + 0.0f64.exp()).ln() as f32;
        let r = TopKRow {
            top_ids: vec![1, 2, 3],
            top_logits: vec![2.0, 1.0, 0.0],
            row_lse: lse,
        };
        assert_eq!(row_top_and_kld(&r, &r), 0.0);

        let lse_p = (0.0f64.exp() + 2.0f64.exp() + 1.0f64.exp()).ln() as f32;
        let c = TopKRow {
            top_ids: vec![1, 2, 3],
            top_logits: vec![0.0, 2.0, 1.0],
            row_lse: lse_p,
        };
        let kl = row_top_and_kld(&r, &c);
        assert!(kl > 0.5 && kl.is_finite(), "expected positive KL, got {kl}");
    }

    #[test]
    fn decode_chunked_bytes_reassembles_split_multibyte_utf8() {
        // Multi-byte UTF-8 sequences ("€" = E2 82 AC, "🚀" = F0 9F 9A 80) split across chunks.
        let payload = "{\"sym\":\"€🚀\"}".as_bytes();
        let split1 = 9; // splits right inside "€"
        let split2 = 12; // splits right inside "🚀"
        let mut wire = Vec::new();
        for part in [
            &payload[..split1],
            &payload[split1..split2],
            &payload[split2..],
        ] {
            wire.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            wire.extend_from_slice(part);
            wire.extend_from_slice(b"\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");

        let decoded = decode_chunked_bytes(&wire).expect("chunked decode");
        assert_eq!(std::str::from_utf8(&decoded).unwrap(), "{\"sym\":\"€🚀\"}");
    }

    #[test]
    fn parses_device_override_flag() {
        let args = vec![
            "--core".to_string(),
            "mock".to_string(),
            "--device".to_string(),
            "2".to_string(),
            "--tokens".to_string(),
            "8".to_string(),
        ];
        let cfg = parse_args(&args)
            .expect("parse kl-eval args")
            .expect("kl-eval config");
        assert_eq!(cfg.device, Some(2));
        assert_eq!(cfg.tokens, 8);
    }

    #[test]
    fn accepts_json_noop_flag() {
        let args: Vec<String> = ["--core", "mock", "--tokens", "4", "--json"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let cfg = parse_args(&args).expect("parse --json").expect("config");
        assert_eq!(cfg.tokens, 4);
    }
}
