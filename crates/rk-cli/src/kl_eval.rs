//! `subframe kl-eval` subcommand: fail-closed float64 top-K truncated teacher-forced KL approximation.

use crate::kl_eval_exec::trace_in_process;
use crate::kl_eval_io::{resolve_input_tokens, trace_via_http};
use crate::manifest::Manifest;
use crate::topology::{TopologyCliArgs, try_parse_topology_flag};
use crate::{help, next_arg, parse_u32, parse_usize};
use serde_json::json;
use std::collections::{HashMap, HashSet};

const ESTIMATOR_NAME: &str = "topk_truncated_kl_approx";
const FALLBACK_POLICY: &str = "cand_min_log_prob_minus_2";

#[derive(Debug, Clone)]
pub(crate) struct TopKRow {
    pub(crate) top_ids: Vec<u32>,
    pub(crate) top_logits: Vec<f32>,
    pub(crate) row_lse: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct TeacherForceTrace {
    pub(crate) backend: String,
    pub(crate) model_id: String,
    pub(crate) vocab_size: Option<u32>,
    pub(crate) rows: Vec<TopKRow>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RowKlSample {
    pub(crate) kl: f64,
    pub(crate) missing_support: usize,
    pub(crate) ref_support: usize,
}

#[derive(Default)]
pub(crate) struct KlArgs {
    pub(crate) manifest: Option<String>,
    pub(crate) core: Option<String>,
    pub(crate) ref_core: Option<String>,
    pub(crate) url: Option<String>,
    pub(crate) ref_url: Option<String>,
    pub(crate) mode: String,
    pub(crate) tokens: usize,
    pub(crate) tokens_explicit: bool,
    pub(crate) tokens_file: Option<String>,
    pub(crate) prompt_file: Option<String>,
    pub(crate) tokenizer: Option<String>,
    pub(crate) chunk_size: Option<u32>,
    pub(crate) eval_tail: Option<usize>,
    pub(crate) top_k: u32,
    pub(crate) device: Option<u32>,
    pub(crate) deterministic: Option<bool>,
    pub(crate) model: Option<String>,
    pub(crate) ref_model: Option<String>,
    pub(crate) out: Option<String>,
    pub(crate) topology: TopologyCliArgs,
}

pub(crate) fn parse_args(args: &[String]) -> Result<Option<KlArgs>, String> {
    let mut cfg = KlArgs {
        mode: "decode".into(),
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
            "--tokens" => {
                cfg.tokens = parse_usize(next_arg(args, &mut i, a)?, a)?;
                cfg.tokens_explicit = true;
            }
            "--tokens-file" => cfg.tokens_file = Some(next_arg(args, &mut i, a)?.into()),
            "--prompt-file" => cfg.prompt_file = Some(next_arg(args, &mut i, a)?.into()),
            "--tokenizer" => cfg.tokenizer = Some(next_arg(args, &mut i, a)?.into()),
            "--chunk-size" => cfg.chunk_size = Some(parse_u32(next_arg(args, &mut i, a)?, a)?),
            "--eval-tail" => cfg.eval_tail = Some(parse_usize(next_arg(args, &mut i, a)?, a)?),
            "--top-k" => cfg.top_k = parse_u32(next_arg(args, &mut i, a)?, a)?,
            "--device" => cfg.device = Some(parse_u32(next_arg(args, &mut i, a)?, a)?),
            "--deterministic" => cfg.deterministic = Some(true),
            "--model" => cfg.model = Some(next_arg(args, &mut i, a)?.into()),
            "--ref-model" => cfg.ref_model = Some(next_arg(args, &mut i, a)?.into()),
            "--out" => cfg.out = Some(next_arg(args, &mut i, a)?.into()),
            "--json" => {}
            "--help" | "-h" => return Ok(None),
            other => {
                if !try_parse_topology_flag(args, &mut i, &mut cfg.topology)? {
                    return Err(format!("unknown `subframe kl-eval` option `{other}`"));
                }
            }
        }
        i += 1;
    }
    if !matches!(
        cfg.mode.as_str(),
        "decode" | "prefill" | "verify16" | "decode16"
    ) {
        return Err(format!(
            "unsupported --mode `{}` (expected decode, prefill, verify16, or decode16)",
            cfg.mode
        ));
    }
    if cfg.tokens_file.is_some() && cfg.prompt_file.is_some() {
        return Err("cannot pass both --tokens-file and --prompt-file".into());
    }
    if cfg.tokens == 0 || cfg.top_k == 0 {
        return Err("--tokens and --top-k must both be >= 1".into());
    }
    if cfg.chunk_size == Some(0) {
        return Err("--chunk-size must be >= 1".into());
    }
    if cfg.eval_tail == Some(0) {
        return Err("--eval-tail must be >= 1".into());
    }
    Ok(Some(cfg))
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

#[allow(clippy::too_many_arguments)]
fn load_trace(
    url: Option<&str>,
    core: &str,
    manifest_opt: Option<&(std::path::PathBuf, Manifest)>,
    model: &str,
    dev: u32,
    cfg: &KlArgs,
    ids: &[u32],
    eval_start: usize,
    use_topology: bool,
) -> Result<TeacherForceTrace, String> {
    match url {
        Some(u) => trace_via_http(u, &cfg.mode, ids, cfg.top_k, cfg.chunk_size, eval_start),
        None => trace_in_process(
            core,
            manifest_opt,
            model,
            dev,
            cfg,
            ids,
            eval_start,
            use_topology,
        ),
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
    let ref_manifest = (ref_core == core)
        .then_some(manifest_opt.as_ref())
        .flatten();
    let dev = cfg.device.or_else(|| m.and_then(|x| x.device)).unwrap_or(0);

    let ids = resolve_input_tokens(&cfg, &model)?;
    let eval_start = match cfg.eval_tail {
        Some(tail) => ids.len().saturating_sub(tail),
        None => 0,
    };
    let expected_rows = ids.len() - eval_start;

    let cand = load_trace(
        cfg.url.as_deref(),
        &core,
        manifest_opt.as_ref(),
        &model,
        dev,
        &cfg,
        &ids,
        eval_start,
        true,
    )?;
    let refr = load_trace(
        cfg.ref_url.as_deref(),
        &ref_core,
        ref_manifest,
        &ref_model,
        dev,
        &cfg,
        &ids,
        eval_start,
        false,
    )?;
    if cand.rows.len() != expected_rows || refr.rows.len() != expected_rows {
        return Err(format!(
            "row count mismatch: need {expected_rows}, cand {}, ref {}",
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
        "prompt_tokens": ids.len(), "eval_start": eval_start,
        "tokens_compared": n, "top_k": cfg.top_k, "missing_support_count": miss_c,
        "missing_support_rows": miss_r, "ref_support_entries": ref_e, "mean_kl": mean_kl,
        "peak_kl": kls.last().copied().unwrap_or(0.0), "p95_kl": percentile_f64(&kls, 0.95),
        "p99_kl": percentile_f64(&kls, 0.99), "top1_match_rate": (top1 as f64) / (n as f64),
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
#[path = "kl_eval_tests.rs"]
mod tests;
