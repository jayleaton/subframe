//! `subframe kl-eval` subcommand: fail-closed float64 top-K truncated teacher-forced KL approximation.

use crate::manifest::Manifest;
use crate::{help, next_arg, open_loaded_core_with_launch, parse_u32, parse_usize};
use rk_abi::{
    SF_STEP_DECODE, SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_DETERMINISTIC,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, StepInputView, StepOutputView,
};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::TcpStream;

const ESTIMATOR_NAME: &str = "topk_truncated_kl_approx";
const FALLBACK_POLICY: &str = "cand_min_log_prob_minus_2";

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
    vocab_size: Option<u32>,
    rows: Vec<TopKRow>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RowKlSample {
    pub(crate) kl: f64,
    pub(crate) missing_support: usize,
    pub(crate) ref_support: usize,
}

#[derive(Default)]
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

fn parse_args(args: &[String]) -> Result<Option<KlArgs>, String> {
    let mut cfg = KlArgs {
        mode: "decode16".into(),
        tokens: 256,
        top_k: 64,
        ..Default::default()
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--manifest" => cfg.manifest = Some(next_arg(args, &mut i, a)?.into()),
            "--core" => cfg.core = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-core" => cfg.ref_core = Some(next_arg(args, &mut i, a)?.into()),
            "--url" => cfg.url = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-url" => cfg.ref_url = Some(next_arg(args, &mut i, a)?.into()),
            "--mode" => cfg.mode = next_arg(args, &mut i, a)?.into(),
            "--tokens" => cfg.tokens = parse_usize(next_arg(args, &mut i, a)?, a)?,
            "--top-k" => cfg.top_k = parse_u32(next_arg(args, &mut i, a)?, a)?,
            "--device" => cfg.device = Some(parse_u32(next_arg(args, &mut i, a)?, a)?),
            "--model" => cfg.model = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-model" => cfg.ref_model = Some(next_arg(args, &mut i, a)?.into()),
            "--out" => cfg.out = Some(next_arg(args, &mut i, a)?.into()),
            "--json" => {}
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown `subframe kl-eval` option `{other}`")),
        }
        i += 1;
    }
    if !matches!(cfg.mode.as_str(), "decode" | "decode16" | "prefill") {
        return Err(format!("unsupported --mode `{}`", cfg.mode));
    }
    if cfg.tokens == 0 || cfg.top_k == 0 {
        return Err("--tokens and --top-k must both be >= 1".into());
    }
    Ok(Some(cfg))
}

fn canonical_prompt_tokens(count: usize) -> Vec<u32> {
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

fn run_topk_step(
    core: &mut rk_abi::CoreHandle,
    slot_id: u32,
    mode: u32,
    flags: u32,
    pos: u32,
    tokens: &[u32],
    k: usize,
) -> Result<Vec<TopKRow>, String> {
    let n = tokens.len();
    let (mut tok, mut ids, mut logits, mut lse) = (
        [0u32; 1],
        vec![0u32; n * k],
        vec![0.0f32; n * k],
        vec![0.0f32; n],
    );
    let step_in = StepInputView {
        mode,
        flags,
        top_k: k as u32,
        slot_ids: &[slot_id],
        pos_offsets: &[pos],
        row_counts: &[n as u32],
        token_ids: tokens,
        vision_span_counts: None,
        vision_spans: None,
    };
    let mut step_out = StepOutputView {
        out_tokens: Some(&mut tok),
        out_accepted_counts: None,
        out_top_ids: Some(&mut ids),
        out_top_logits: Some(&mut logits),
        out_row_lse: Some(&mut lse),
        out_topk_rows_cap: n as u32,
    };
    core.step(&step_in, &mut step_out, None)
        .map_err(|e| e.to_string())?;
    Ok((0..n)
        .map(|r| TopKRow {
            top_ids: ids[r * k..(r + 1) * k].to_vec(),
            top_logits: logits[r * k..(r + 1) * k].to_vec(),
            row_lse: lse[r],
        })
        .collect())
}

fn trace_in_process(
    spec: &str,
    m: Option<&Manifest>,
    model: &str,
    dev: u32,
    cfg: &KlArgs,
    ids: &[u32],
) -> Result<TeacherForceTrace, String> {
    let launch = Manifest::resolve_launch_config(m, model.into(), dev, 4, (ids.len() + 16) as u32)?;
    let (_lib, mut core) = open_loaded_core_with_launch(spec, &launch)?;
    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
    if !meta.supports_logits_topk() {
        return Err(format!("core `{spec}` lacks SF_CORE_CAP_LOGITS_TOPK"));
    }
    let slot = core.slot_alloc().map_err(|e| e.to_string())?;
    let k = cfg.top_k.min(meta.model.vocab_size) as usize;
    let flags = SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK;
    let res = if cfg.mode == "prefill" {
        let f = flags | SF_STEP_FLAG_ALL_ROW_LOGITS;
        run_topk_step(&mut core, slot, SF_STEP_PREFILL, f, 0, ids, k)
    } else {
        let mut rows = Vec::with_capacity(ids.len());
        let mut err = None;
        for (pos, &tok) in ids.iter().enumerate() {
            let sm = [SF_STEP_PREFILL, SF_STEP_DECODE][usize::from(pos > 0)];
            match run_topk_step(&mut core, slot, sm, flags, pos as u32, &[tok], k) {
                Ok(mut one) => rows.append(&mut one),
                Err(e) => {
                    err = Some(format!("pos {pos}: {e}"));
                    break;
                }
            }
        }
        err.map_or(Ok(rows), Err)
    };
    let _ = core.slot_free(slot);
    Ok(TeacherForceTrace {
        backend: meta.backend_name().into(),
        model_id: meta.model_id().into(),
        vocab_size: Some(meta.model.vocab_size),
        rows: res?,
    })
}

fn decode_chunked_bytes(mut bytes: &[u8]) -> Result<Vec<u8>, String> {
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

fn parse_http_trace(doc: &Value) -> Result<TeacherForceTrace, String> {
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

fn trace_via_http(url: &str, mode: &str, ids: &[u32], k: u32) -> Result<TeacherForceTrace, String> {
    let s = url.strip_prefix("http://").ok_or("only http://")?;
    let (hp, pfx) = s
        .find('/')
        .map_or((s, ""), |i| (&s[..i], s[i..].trim_end_matches('/')));
    let addr = if hp.contains(':') {
        hp.to_string()
    } else {
        format!("{hp}:80")
    };
    let body = json!({ "token_ids": ids, "top_k": k, "mode": mode }).to_string();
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

fn validate_log_probs(
    label: &str,
    row: &TopKRow,
    vocab: Option<u32>,
    need_mass: bool,
) -> Result<Vec<(u32, f64, f64)>, String> {
    if row.top_ids.is_empty() || row.top_ids.len() != row.top_logits.len() {
        return Err(format!("{label} empty or mismatched top-K widths"));
    }
    if !row.row_lse.is_finite() {
        return Err(format!("{label} non-finite row_lse"));
    }
    let lse = f64::from(row.row_lse);
    let mut seen = HashSet::with_capacity(row.top_ids.len());
    let mut out = Vec::with_capacity(row.top_ids.len());
    let mut prob_sum = 0.0f64;
    for (j, (&id, &logit)) in row.top_ids.iter().zip(row.top_logits.iter()).enumerate() {
        if vocab.is_some_and(|v| id >= v) {
            return Err(format!("{label} top_ids[{j}]={id} out of vocab"));
        }
        if !seen.insert(id) {
            return Err(format!("{label} duplicate token id {id}"));
        }
        if !logit.is_finite() {
            return Err(format!("{label} non-finite logit at {j}"));
        }
        let lp = f64::from(logit) - lse;
        let prob = lp.exp();
        if !lp.is_finite() || !prob.is_finite() {
            return Err(format!("{label} non-finite prob at {j}"));
        }
        prob_sum += prob;
        out.push((id, lp, prob));
    }
    if !prob_sum.is_finite() || prob_sum > 1.0 + 1e-2 {
        return Err(format!("{label} prob sum {prob_sum} > 1.0"));
    }
    if need_mass && prob_sum <= 0.0 {
        return Err(format!("{label} zero probability mass on top-K"));
    }
    Ok(out)
}

/// Fail-closed float64 top-K truncated KL approximation (`KL(ref || cand)`) for one row.
pub(crate) fn row_top_and_kld(
    reference: &TopKRow,
    candidate: &TopKRow,
    ref_vocab: Option<u32>,
    cand_vocab: Option<u32>,
) -> Result<RowKlSample, String> {
    let ref_entries = validate_log_probs("reference", reference, ref_vocab, true)?;
    let cand_entries = validate_log_probs("candidate", candidate, cand_vocab, false)?;
    if ref_entries.len() != cand_entries.len() {
        return Err("top-K width mismatch between reference and candidate".into());
    }
    let mut cand_map = HashMap::with_capacity(cand_entries.len());
    let mut cand_min_lp = f64::INFINITY;
    for &(id, lp, _) in &cand_entries {
        cand_min_lp = cand_min_lp.min(lp);
        cand_map.insert(id, lp);
    }
    let fallback_lp = cand_min_lp - 2.0;
    if !fallback_lp.is_finite() {
        return Err("non-finite candidate fallback log-probability".into());
    }
    let (mut p_sum, mut q_sum, mut kl, mut miss) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for &(id, log_p, p) in &ref_entries {
        let log_q = cand_map.get(&id).copied().unwrap_or_else(|| {
            miss += 1;
            fallback_lp
        });
        let q = log_q.exp();
        if !q.is_finite() {
            return Err("non-finite candidate probability".into());
        }
        if p > 0.0 {
            p_sum += p;
            q_sum += q;
            kl += p * (log_p - log_q);
        }
    }
    let p_tail = (1.0 - p_sum).max(0.0);
    if p_tail > 1e-12 {
        kl += p_tail * (p_tail.ln() - (1.0 - q_sum).max(1e-12).ln());
    }
    if !kl.is_finite() || kl < -1e-4 {
        return Err(format!(
            "invalid KL divergence {kl}; check logits and row_lse"
        ));
    }
    Ok(RowKlSample {
        kl: if kl < 1e-12 { 0.0 } else { kl },
        missing_support: miss,
        ref_support: ref_entries.len(),
    })
}

fn percentile_f64(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let last = sorted.len() - 1;
    sorted[((last as f64) * pct).round().min(last as f64) as usize]
}

fn load_trace(
    url: Option<&str>,
    core: &str,
    m: Option<&Manifest>,
    model: &str,
    dev: u32,
    cfg: &KlArgs,
    ids: &[u32],
) -> Result<TeacherForceTrace, String> {
    match url {
        Some(u) => trace_via_http(u, &cfg.mode, ids, cfg.top_k),
        None => trace_in_process(core, m, model, dev, cfg, ids),
    }
}

pub(crate) fn cmd_kl_eval(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::kl_eval_help());
    };
    let manifest_opt = Manifest::discover(cfg.manifest.as_deref())?;
    let m = manifest_opt.as_ref().map(|(_, m)| m);
    let core = cfg
        .core
        .clone()
        .or_else(|| m.and_then(|x| x.core_library.clone()))
        .unwrap_or_else(|| "mock".into());
    let model = cfg
        .model
        .clone()
        .or_else(|| m.and_then(|x| x.model.clone()))
        .unwrap_or_else(|| "mock/weights".into());
    let ref_core = cfg.ref_core.clone().unwrap_or_else(|| {
        if cfg.ref_model.is_some() {
            core.clone()
        } else {
            "mock".into()
        }
    });
    let ref_model = cfg.ref_model.clone().unwrap_or_else(|| model.clone());
    let ref_m = (ref_core == core).then_some(m).flatten();
    let dev = cfg.device.or_else(|| m.and_then(|x| x.device)).unwrap_or(0);

    let ids = canonical_prompt_tokens(cfg.tokens);
    let cand = load_trace(cfg.url.as_deref(), &core, m, &model, dev, &cfg, &ids)?;
    let refr = load_trace(
        cfg.ref_url.as_deref(),
        &ref_core,
        ref_m,
        &ref_model,
        dev,
        &cfg,
        &ids,
    )?;
    if cand.rows.len() != ids.len() || refr.rows.len() != ids.len() {
        return Err(format!(
            "row count mismatch: need {}, cand {}, ref {}",
            ids.len(),
            cand.rows.len(),
            refr.rows.len()
        ));
    }

    let mut kls = Vec::with_capacity(cand.rows.len());
    let (mut top1, mut miss_c, mut miss_r, mut ref_e) = (0, 0, 0, 0);
    for (i, (r, c)) in refr.rows.iter().zip(cand.rows.iter()).enumerate() {
        let s = row_top_and_kld(r, c, refr.vocab_size, cand.vocab_size)
            .map_err(|e| format!("row {i}: {e}"))?;
        kls.push(s.kl);
        miss_c += s.missing_support;
        miss_r += usize::from(s.missing_support > 0);
        ref_e += s.ref_support;
        top1 += usize::from(r.top_ids[0] == c.top_ids[0]);
    }
    let n = kls.len();
    let mean_kl = kls.iter().sum::<f64>() / (n as f64);
    kls.sort_by(f64::total_cmp);
    let doc = json!({
        "backend": cand.backend, "model_id": cand.model_id, "mode": cfg.mode,
        "estimator": ESTIMATOR_NAME, "fallback_policy": FALLBACK_POLICY,
        "tokens_compared": n, "top_k": cfg.top_k,
        "missing_support_count": miss_c, "missing_support_rows": miss_r, "ref_support_entries": ref_e,
        "mean_kl": mean_kl, "peak_kl": kls.last().copied().unwrap_or(0.0),
        "p95_kl": percentile_f64(&kls, 0.95), "p99_kl": percentile_f64(&kls, 0.99),
        "top1_match_rate": (top1 as f64) / (n as f64),
    });
    let pretty = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    if let Some(out) = &cfg.out {
        if let Some(p) = std::path::Path::new(out).parent()
            && !p.as_os_str().is_empty()
        {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        std::fs::write(out, format!("{pretty}\n")).map_err(|e| e.to_string())?;
    }
    Ok(pretty)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(ids: &[u32], logits: &[f32], row_lse: f32) -> TopKRow {
        TopKRow {
            top_ids: ids.to_vec(),
            top_logits: logits.to_vec(),
            row_lse,
        }
    }

    #[test]
    fn kld_controls_reversed_ids_and_missing_support() {
        let ctrl = row(&[1, 2], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
        let same = row_top_and_kld(&ctrl, &ctrl, Some(16), Some(16)).unwrap();
        assert_eq!((same.kl, same.missing_support), (0.0, 0));
        let rev_row = row(&[2, 1], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
        let rev = row_top_and_kld(&ctrl, &rev_row, Some(16), Some(16)).unwrap();
        assert!((rev.kl - 1.757_779_7).abs() < 1e-3);
        let lse = (2.0f64.exp() + 1.0f64.exp()).ln() as f32;
        let m_row = row(&[3, 4], &[2.0, 1.0], lse);
        let miss = row_top_and_kld(&ctrl, &m_row, Some(16), Some(16)).unwrap();
        assert!(miss.missing_support == 2 && miss.kl > 0.5 && miss.kl.is_finite());
    }

    #[test]
    fn kld_rejects_empty_bad_width_duplicate_oob_nan_and_overflow() {
        let ctrl = row(&[1, 2], &[0.9f32.ln(), 0.1f32.ln()], 0.0);
        let empty = row(&[], &[], 0.0);
        assert!(row_top_and_kld(&empty, &empty, Some(16), Some(16)).is_err());
        for bad in [
            row(&[1], &[-0.1], 0.0),
            row(&[1, 1], &[-0.7, -0.7], 0.0),
            row(&[1, 16], &[-0.1, -2.3], 0.0),
            row(&[1, 2], &[f32::NAN, 0.0], 0.0),
            row(&[1, 2], &[f32::INFINITY, 0.0], 0.0),
            row(&[1, 2], &[1e30, 0.0], 0.0),
        ] {
            assert!(row_top_and_kld(&ctrl, &bad, Some(16), Some(16)).is_err());
        }
        for doc in [
            json!({"rows":[{"top_ids":[1,2],"top_logits":[1e50,0.0],"row_lse":0.0}]}),
            json!({"rows":[{"top_ids":[1,"x"],"top_logits":[-0.1,-2.3],"row_lse":0.0}]}),
        ] {
            assert!(parse_http_trace(&doc).is_err());
        }
    }

    #[test]
    fn decode_chunked_bytes_and_cli_flags() {
        let payload = "{\"sym\":\"€🚀\"}".as_bytes();
        let mut wire = Vec::new();
        for part in [&payload[..9], &payload[9..12], &payload[12..]] {
            wire.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            wire.extend_from_slice(part);
            wire.extend_from_slice(b"\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");
        let decoded = decode_chunked_bytes(&wire).unwrap();
        assert_eq!(std::str::from_utf8(&decoded).unwrap(), "{\"sym\":\"€🚀\"}");
        let bads: &[&[u8]] = &[
            b"",
            b"2\r\n{}\r\n",
            b"2\r\n{}",
            b"2\r\n{}EXTRA",
            b"2\r\n{}EXTRA\r\n0\r\n\r\n",
            b"2\r\n{}\r\n0\r\n",
        ];
        for bad in bads {
            assert!(decode_chunked_bytes(bad).is_err());
        }
        let args =
            ["--core", "mock", "--device", "2", "--tokens", "8", "--json"].map(str::to_string);
        let cfg = parse_args(&args).unwrap().unwrap();
        assert_eq!((cfg.device, cfg.tokens), (Some(2), 8));
    }
}
