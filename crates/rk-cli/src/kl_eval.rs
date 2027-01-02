//! `subframe kl-eval` subcommand: fail-closed float64 top-K truncated teacher-forced KL evaluation
//! with independent reference enforcement, full provenance, and multi-regime dispatch coverage.

use crate::help;
use crate::kl_eval_exec::execute_regime_in_session;
use crate::kl_eval_io::{load_ref_logits_file, resolve_input_tokens, trace_via_http};
pub(crate) use crate::kl_eval_policy::parse_args;
use crate::kl_eval_policy::{score_regime, validate_reference_args, verify_independent_traces};
pub(crate) use crate::kl_eval_regime::DispatchTrace;
use crate::kl_eval_regime::{RegimeKind, RegimeSpec, default_release_regimes};
use crate::kl_eval_session::OpenedCoreSession;
use crate::manifest::Manifest;
use crate::provenance::{
    ELIGIBILITY_RELEASE, ELIGIBILITY_SELF_ONLY, RELEASE_MIN_SCORED_POSITIONS, sha256_tokens_hex,
    trace_provenance_json,
};
use crate::topology::TopologyCliArgs;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const SCHEMA_VERSION: &str = "subframe.kl_eval.v2";
const ESTIMATOR_NAME: &str = "topk_truncated_kl_approx";
const FALLBACK_POLICY: &str = "cand_min_log_prob_minus_2";
const DEFAULT_MAX_MEAN_KL: f64 = 0.05;
const DEFAULT_MAX_P99_KL: f64 = 0.25;
const DEFAULT_MAX_PEAK_KL: f64 = 0.50;
const DEFAULT_MAX_TAIL_KL: f64 = 0.50;
const DEFAULT_MIN_TOP1_RATE: f64 = 0.85;
pub(crate) const DEFAULT_RELEASE_MIN_TOP1_RATE: f64 = 0.96;
pub(crate) const DEFAULT_RELEASE_MIN_TOP_K: u32 = 32;

#[derive(Debug, Clone)]
pub(crate) struct TopKRow {
    pub(crate) top_ids: Vec<u32>,
    pub(crate) top_logits: Vec<f32>,
    pub(crate) row_lse: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct TeacherForceTrace {
    pub(crate) source: String,
    pub(crate) backend: String,
    pub(crate) model_id: String,
    pub(crate) vocab_size: Option<u32>,
    pub(crate) build_sha256: Option<String>,
    pub(crate) weights_sha256: Option<String>,
    pub(crate) tokenizer_sha256: Option<String>,
    pub(crate) template_sha256: Option<String>,
    pub(crate) config_digest: Option<String>,
    pub(crate) flags_digest: Option<String>,
    pub(crate) server_instance_id: Option<String>,
    pub(crate) backend_identity: Option<String>,
    pub(crate) hardware: Value,
    pub(crate) weight_format: Option<String>,
    pub(crate) flags: Vec<String>,
    pub(crate) dispatch: Option<DispatchTrace>,
    pub(crate) rows: Vec<TopKRow>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RowKlSample {
    pub(crate) kl: f64,
    pub(crate) tail_kl: f64,
    pub(crate) missing_support: usize,
    pub(crate) ref_support: usize,
}

#[derive(Debug)]
pub(crate) struct KlArgs {
    pub(crate) manifest: Option<String>,
    pub(crate) core: Option<String>,
    pub(crate) ref_core: Option<String>,
    pub(crate) ref_logits: Option<String>,
    pub(crate) url: Option<String>,
    pub(crate) ref_url: Option<String>,
    pub(crate) mode: String,
    pub(crate) regimes: Vec<String>,
    pub(crate) release_matrix: bool,
    pub(crate) allow_self_reference: bool,
    pub(crate) tokens: usize,
    pub(crate) tokens_explicit: bool,
    pub(crate) tokens_file: Option<String>,
    pub(crate) prompt_file: Option<String>,
    pub(crate) tokenizer: Option<String>,
    pub(crate) chunk_size: Option<u32>,
    pub(crate) batch_size: Option<usize>,
    pub(crate) eval_tail: Option<usize>,
    pub(crate) top_k: u32,
    pub(crate) device: Option<u32>,
    pub(crate) deterministic: Option<bool>,
    pub(crate) model: Option<String>,
    pub(crate) ref_model: Option<String>,
    pub(crate) seed: Option<u64>,
    pub(crate) max_mean_kl: f64,
    pub(crate) max_p99_kl: f64,
    pub(crate) max_peak_kl: f64,
    pub(crate) max_tail_kl: f64,
    pub(crate) min_top1_rate: f64,
    pub(crate) min_top1_explicit: bool,
    pub(crate) min_scored_positions: Option<usize>,
    pub(crate) precision_matrix: Option<String>,
    pub(crate) out: Option<String>,
    pub(crate) topology: TopologyCliArgs,
}

impl Default for KlArgs {
    fn default() -> Self {
        Self {
            manifest: None,
            core: None,
            ref_core: None,
            ref_logits: None,
            url: None,
            ref_url: None,
            mode: "decode".into(),
            regimes: Vec::new(),
            release_matrix: false,
            allow_self_reference: false,
            tokens: 256,
            tokens_explicit: false,
            tokens_file: None,
            prompt_file: None,
            tokenizer: None,
            chunk_size: None,
            batch_size: None,
            eval_tail: None,
            top_k: 64,
            device: None,
            deterministic: None,
            model: None,
            ref_model: None,
            seed: None,
            max_mean_kl: DEFAULT_MAX_MEAN_KL,
            max_p99_kl: DEFAULT_MAX_P99_KL,
            max_peak_kl: DEFAULT_MAX_PEAK_KL,
            max_tail_kl: DEFAULT_MAX_TAIL_KL,
            min_top1_rate: DEFAULT_MIN_TOP1_RATE,
            min_top1_explicit: false,
            min_scored_positions: None,
            precision_matrix: None,
            out: None,
            topology: TopologyCliArgs::default(),
        }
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
    validate_reference_args(&cfg, &core)?;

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

    let resolved_in = resolve_input_tokens(&cfg, &model)?;
    let ids = &resolved_in.ids;
    let token_ids_sha256 = sha256_tokens_hex(ids);
    let required_min_scored = if cfg.release_matrix {
        cfg.min_scored_positions
            .unwrap_or(RELEASE_MIN_SCORED_POSITIONS)
            .max(RELEASE_MIN_SCORED_POSITIONS)
    } else {
        cfg.min_scored_positions.unwrap_or(1)
    };

    let explicit_regimes = !cfg.regimes.is_empty();
    let multi_regime = cfg.release_matrix || explicit_regimes;
    let min_seq = ((ids.len() + 64) as u32).max(256);

    let mut cand_sess = if cfg.url.is_none() {
        let prelim_slots = cfg
            .regimes
            .iter()
            .filter_map(|r| RegimeSpec::parse(r).ok().map(|s| s.slots))
            .max()
            .unwrap_or(1)
            .max(cfg.batch_size.unwrap_or(1))
            .max(if cfg.release_matrix { 8 } else { 1 }) as u32
            + 2;
        Some(OpenedCoreSession::open(
            &core,
            manifest_opt.as_ref(),
            &model,
            dev,
            &cfg,
            prelim_slots,
            min_seq,
            true,
        )?)
    } else {
        None
    };

    let regimes: Vec<RegimeSpec> = if cfg.release_matrix {
        if let Some(sess) = cand_sess.as_ref() {
            default_release_regimes(&sess.meta)
        } else {
            return Err(
                "--release-matrix requires an in-process --core to exercise batched_decode/verify/MTP dispatch paths"
                    .into(),
            );
        }
    } else if explicit_regimes {
        cfg.regimes
            .iter()
            .map(|r| RegimeSpec::parse(r))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![RegimeSpec::from_single_mode(&cfg)?]
    };

    let mut ref_sess = if cfg.ref_logits.is_none() && cfg.ref_url.is_none() {
        Some(OpenedCoreSession::open(
            &ref_core,
            ref_manifest,
            &ref_model,
            dev,
            &cfg,
            4,
            min_seq,
            false,
        )?)
    } else {
        None
    };

    let mut ref_cache: HashMap<usize, TeacherForceTrace> = HashMap::new();
    let mut seen_sigs: HashSet<String> = HashSet::new();
    let mut regime_entries = Vec::with_capacity(regimes.len());
    let mut all_failures: Vec<String> = Vec::new();
    let mut first_cand_meta: Option<TeacherForceTrace> = None;
    let mut first_ref_meta: Option<TeacherForceTrace> = None;
    let (
        mut worst_mean,
        mut worst_p95,
        mut worst_p99,
        mut worst_peak,
        mut worst_tail_mean,
        mut worst_tail_peak,
    ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut worst_top1 = 1.0f64;
    let mut all_bit_identical = true;
    let (mut total_top1, mut total_n, mut total_miss_c, mut total_miss_r, mut total_ref_e) =
        (0usize, 0usize, 0usize, 0usize, 0usize);

    for spec in &regimes {
        let eval_start = spec
            .eval_start_override
            .unwrap_or_else(|| match cfg.eval_tail {
                Some(tail) => ids.len().saturating_sub(tail),
                None if cfg.release_matrix => 16.min(ids.len().saturating_sub(1)),
                None => 0,
            });
        if eval_start >= ids.len() {
            return Err(format!(
                "regime `{}` eval_start={eval_start} >= prompt len {}",
                spec.name,
                ids.len()
            ));
        }

        let cand_trace = if let Some(u) = cfg.url.as_deref() {
            let http_mode = spec.http_mode_str()?;
            trace_via_http(
                u,
                http_mode,
                ids,
                cfg.top_k,
                spec.chunk_size.map(|x| x as u32),
                eval_start,
            )?
        } else {
            execute_regime_in_session(
                cand_sess.as_mut().expect("cand session"),
                spec,
                ids,
                eval_start,
                cfg.top_k,
            )?
        };

        let ref_trace = if let Some(path) = cfg.ref_logits.as_deref() {
            load_ref_logits_file(
                path,
                ids,
                eval_start,
                Some(&spec.name),
                cfg.allow_self_reference,
            )?
        } else if let Some(cached) = ref_cache.get(&eval_start) {
            cached.clone()
        } else {
            let tr = if let Some(ru) = cfg.ref_url.as_deref() {
                let http_mode = if multi_regime {
                    "decode"
                } else {
                    spec.http_mode_str()?
                };
                trace_via_http(ru, http_mode, ids, cfg.top_k, cfg.chunk_size, eval_start)?
            } else {
                let ref_spec = RegimeSpec {
                    name: "decode".into(),
                    kind: RegimeKind::Decode,
                    chunk_size: Some(1),
                    slots: 1,
                    eval_start_override: Some(eval_start),
                };
                execute_regime_in_session(
                    ref_sess.as_mut().expect("ref session"),
                    &ref_spec,
                    ids,
                    eval_start,
                    cfg.top_k,
                )?
            };
            ref_cache.insert(eval_start, tr.clone());
            tr
        };

        verify_independent_traces(&cand_trace, &ref_trace, &cfg)?;
        if let Some(d) = &cand_trace.dispatch
            && !d.dispatch_signature.is_empty()
            && !seen_sigs.insert(d.dispatch_signature.clone())
        {
            all_failures.push(format!(
                "regime `{}` duplicated dispatch_signature `{}` (silent replay aliasing)",
                spec.name, d.dispatch_signature
            ));
        }

        let sc = score_regime(
            spec,
            eval_start,
            &cand_trace,
            &ref_trace,
            &cfg,
            required_min_scored,
        )?;
        worst_mean = worst_mean.max(sc.mean_kl);
        worst_p95 = worst_p95.max(sc.p95_kl);
        worst_p99 = worst_p99.max(sc.p99_kl);
        worst_peak = worst_peak.max(sc.peak_kl);
        worst_tail_mean = worst_tail_mean.max(sc.tail_kl_mean);
        worst_tail_peak = worst_tail_peak.max(sc.tail_kl_peak);
        worst_top1 = worst_top1.min((sc.top1 as f64) / (sc.n as f64));
        all_bit_identical = all_bit_identical && sc.bit_identical;
        total_top1 += sc.top1;
        total_n += sc.n;
        total_miss_c += sc.miss_c;
        total_miss_r += sc.miss_r;
        total_ref_e += sc.ref_e;
        all_failures.extend(sc.failures);
        regime_entries.push(sc.entry);
        if first_cand_meta.is_none() {
            first_cand_meta = Some(cand_trace);
            first_ref_meta = Some(ref_trace);
        }
    }

    let cand_m = first_cand_meta.expect("at least one regime");
    let ref_m = first_ref_meta.expect("at least one ref");
    let eligibility = if cfg.allow_self_reference {
        ELIGIBILITY_SELF_ONLY
    } else {
        ELIGIBILITY_RELEASE
    };
    let comparison_kind = if cfg.allow_self_reference {
        "SELF_CONSISTENCY_ONLY"
    } else {
        "INDEPENDENT_REFERENCE"
    };
    let passed = all_failures.is_empty();
    let single_eval_start = regime_entries[0]["eval_start"].as_u64().unwrap_or(0) as usize;
    let first_n = regime_entries[0]["tokens_compared"].as_u64().unwrap_or(0) as usize;
    let precision_matrix = build_precision_matrix(
        cfg.precision_matrix.as_deref(),
        &cand_m,
        &ref_m,
        all_bit_identical && passed,
    )?;

    let mut doc = json!({
        "schema_version": SCHEMA_VERSION,
        "eligibility": eligibility,
        "comparison_kind": comparison_kind,
        "self_consistency_only": cfg.allow_self_reference,
        "independent_reference_verified": !cfg.allow_self_reference,
        "release_mode": cfg.release_matrix,
        "passed": passed,
        "failures": all_failures,
        "backend": cand_m.backend,
        "model_id": cand_m.model_id,
        "mode": if multi_regime { "matrix".to_string() } else { regimes[0].name.clone() },
        "estimator": {
            "name": ESTIMATOR_NAME,
            "fallback_policy": FALLBACK_POLICY,
            "top_k": cfg.top_k,
            "budgets": {
                "max_mean_kl": cfg.max_mean_kl,
                "max_p99_kl": cfg.max_p99_kl,
                "max_peak_kl": cfg.max_peak_kl,
                "max_tail_kl": cfg.max_tail_kl,
                "min_top1_rate": cfg.min_top1_rate,
                "min_scored_positions": required_min_scored,
            }
        },
        "fallback_policy": FALLBACK_POLICY,
        "candidate": trace_provenance_json(&cand_m, false, cfg.allow_self_reference),
        "reference": trace_provenance_json(&ref_m, true, cfg.allow_self_reference),
        "precision_matrix": precision_matrix,
        "inputs": {
            "corpus": resolved_in.corpus,
            "corpus_sha256": resolved_in.corpus_sha256,
            "prompt_tokens": ids.len(),
            "token_ids_sha256": token_ids_sha256,
            "token_ids": ids,
            "attention_mask_policy": "causal_dense_unpadded",
            "positions": { "start": 0, "end_exclusive": ids.len() },
            "seed": resolved_in.seed,
        },
        "prompt_tokens": ids.len(),
        "eval_start": single_eval_start,
        "tokens_compared": if multi_regime { total_n } else { first_n },
        "top_k": cfg.top_k,
        "missing_support_count": total_miss_c,
        "missing_support_rows": total_miss_r,
        "ref_support_entries": total_ref_e,
        "mean_kl": worst_mean,
        "peak_kl": worst_peak,
        "p95_kl": worst_p95,
        "p99_kl": worst_p99,
        "tail_kl_mean": worst_tail_mean,
        "tail_kl_peak": worst_tail_peak,
        "top1_matches": total_top1,
        "top1_match_rate": worst_top1,
        "dispatch": cand_m.dispatch.as_ref().map(DispatchTrace::to_json),
        "regimes": regime_entries,
    });
    if !multi_regime {
        doc["logits_capture_off_mismatches"] =
            regime_entries[0]["logits_capture_off_mismatches"].clone();
    }

    let pretty = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    if let Some(out) = &cfg.out {
        if let Some(p) = Path::new(out).parent()
            && !p.as_os_str().is_empty()
        {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        std::fs::write(out, format!("{pretty}\n")).map_err(|e| e.to_string())?;
    }
    if !passed {
        return Err(format!("kl-eval failed: {}", all_failures.join("; ")));
    }
    Ok(pretty)
}

fn build_precision_matrix(
    explicit_path: Option<&str>,
    cand: &TeacherForceTrace,
    refr: &TeacherForceTrace,
    exact_lossless: bool,
) -> Result<Value, String> {
    if let Some(path) = explicit_path {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read --precision-matrix `{path}`: {e}"))?;
        let val: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid JSON in --precision-matrix `{path}`: {e}"))?;
        if !val.as_array().is_some_and(|a| !a.is_empty()) {
            return Err(format!(
                "--precision-matrix `{path}` must be a non-empty JSON array of audit rows"
            ));
        }
        return Ok(val);
    }
    let cand_wf = cand
        .weight_format
        .as_deref()
        .or_else(|| cand.dispatch.as_ref().map(|d| d.weight_format.as_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let ref_wf = refr
        .weight_format
        .as_deref()
        .or_else(|| refr.dispatch.as_ref().map(|d| d.weight_format.as_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or(cand_wf);
    let verdict = if exact_lossless && cand_wf.eq_ignore_ascii_case(ref_wf) {
        "LOSSLESS"
    } else {
        "PRECISION_MATCHED"
    };
    Ok(json!([{
        "op": "model_weights",
        "regime": "*",
        "reference_precision": ref_wf,
        "candidate_precision": cand_wf,
        "verdict": verdict,
    }]))
}

#[cfg(test)]
#[path = "kl_eval_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "kl_eval_tests_rc.rs"]
mod rc_tests;
