//! Regime specification parsing, capability-derived release matrix, and dispatch trace types.

use crate::kl_eval::KlArgs;
use rk_abi::CoreMetadata;
use serde_json::{Value, json};

pub(crate) const DEFAULT_PREFILL_CHUNK_SIZE: usize = 64;
pub(crate) const DEFAULT_VERIFY_CHUNK_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegimeKind {
    Decode,
    Prefill,
    BatchedDecode,
    Verify,
    Mtp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RegimeSpec {
    pub(crate) name: String,
    pub(crate) kind: RegimeKind,
    pub(crate) chunk_size: Option<usize>,
    pub(crate) slots: usize,
    pub(crate) eval_start_override: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DispatchTrace {
    pub(crate) canonical_mode: String,
    pub(crate) canonical_step_kind: String,
    pub(crate) step_modes_observed: Vec<String>,
    pub(crate) step_count: usize,
    pub(crate) warmup_steps: usize,
    pub(crate) warmup_tokens: usize,
    pub(crate) scored_positions: usize,
    pub(crate) slots: usize,
    pub(crate) min_row_count: usize,
    pub(crate) max_row_count: usize,
    pub(crate) row_counts_observed: Vec<usize>,
    pub(crate) verify_width: Option<usize>,
    pub(crate) full_commits: usize,
    pub(crate) rollback_commits: usize,
    pub(crate) mtp_steps: usize,
    pub(crate) mtp_total_emitted: usize,
    pub(crate) mtp_mean_accepted: Option<f64>,
    pub(crate) mtp_rollbacks: usize,
    pub(crate) logits_capture_on_steps: usize,
    pub(crate) logits_capture_off_steps: usize,
    pub(crate) logits_capture_off_mismatches: usize,
    pub(crate) cross_slot_mismatches: usize,
    pub(crate) paired_greedy_mismatches: usize,
    pub(crate) paired_greedy_tokens: usize,
    pub(crate) step_flags: Vec<String>,
    pub(crate) create_flags: Vec<String>,
    pub(crate) weight_format: String,
    pub(crate) dispatch_signature: String,
}

impl DispatchTrace {
    pub(crate) fn to_json(&self) -> Value {
        let mut obj = json!({
            "canonical_mode": self.canonical_mode,
            "canonical_step_kind": self.canonical_step_kind,
            "step_modes_observed": self.step_modes_observed,
            "step_count": self.step_count,
            "warmup_steps": self.warmup_steps,
            "warmup_tokens": self.warmup_tokens,
            "scored_positions": self.scored_positions,
            "slots": self.slots,
            "min_row_count": self.min_row_count,
            "max_row_count": self.max_row_count,
            "row_counts_observed": self.row_counts_observed,
            "full_commits": self.full_commits,
            "rollback_commits": self.rollback_commits,
            "mtp_steps": self.mtp_steps,
            "mtp_total_emitted": self.mtp_total_emitted,
            "mtp_rollbacks": self.mtp_rollbacks,
            "logits_capture_on_steps": self.logits_capture_on_steps,
            "logits_capture_off_steps": self.logits_capture_off_steps,
            "logits_capture_off_mismatches": self.logits_capture_off_mismatches,
            "cross_slot_mismatches": self.cross_slot_mismatches,
            "paired_greedy_mismatches": self.paired_greedy_mismatches,
            "paired_greedy_tokens": self.paired_greedy_tokens,
            "step_flags": self.step_flags,
            "create_flags": self.create_flags,
            "weight_format": self.weight_format,
            "dispatch_signature": self.dispatch_signature,
            "trace_digest": if self.dispatch_signature.is_empty() {
                String::new()
            } else {
                format!("sha256:{}", self.dispatch_signature)
            },
        });
        if let Some(m) = obj.as_object_mut() {
            if let Some(vw) = self.verify_width {
                m.insert("verify_width".into(), json!(vw));
            }
            if let Some(ma) = self.mtp_mean_accepted {
                m.insert("mtp_mean_accepted".into(), json!(ma));
            }
        }
        obj
    }

    pub(crate) fn from_json(v: &Value) -> Option<Self> {
        let m = v.as_object()?;
        let s = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let u = |k: &str| m.get(k).and_then(Value::as_u64).unwrap_or(0) as usize;
        let sv = |k: &str| {
            m.get(k)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        let uv = |k: &str| {
            m.get(k)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default()
        };
        Some(Self {
            canonical_mode: s("canonical_mode"),
            canonical_step_kind: s("canonical_step_kind"),
            step_modes_observed: sv("step_modes_observed"),
            step_count: u("step_count"),
            warmup_steps: u("warmup_steps"),
            warmup_tokens: u("warmup_tokens"),
            scored_positions: u("scored_positions"),
            slots: u("slots"),
            min_row_count: u("min_row_count"),
            max_row_count: u("max_row_count"),
            row_counts_observed: uv("row_counts_observed"),
            verify_width: m
                .get("verify_width")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            full_commits: u("full_commits"),
            rollback_commits: u("rollback_commits"),
            mtp_steps: u("mtp_steps"),
            mtp_total_emitted: u("mtp_total_emitted"),
            mtp_mean_accepted: m.get("mtp_mean_accepted").and_then(Value::as_f64),
            mtp_rollbacks: u("mtp_rollbacks"),
            logits_capture_on_steps: u("logits_capture_on_steps"),
            logits_capture_off_steps: u("logits_capture_off_steps"),
            logits_capture_off_mismatches: u("logits_capture_off_mismatches"),
            cross_slot_mismatches: u("cross_slot_mismatches"),
            paired_greedy_mismatches: u("paired_greedy_mismatches"),
            paired_greedy_tokens: u("paired_greedy_tokens"),
            step_flags: sv("step_flags"),
            create_flags: sv("create_flags"),
            weight_format: s("weight_format"),
            dispatch_signature: s("dispatch_signature"),
        })
    }
}

impl RegimeSpec {
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (base, eval_start_override) = match trimmed.split_once('@') {
            Some((b, es)) => {
                let v = es
                    .parse::<usize>()
                    .map_err(|_| format!("invalid @eval_start `{es}` in regime `{trimmed}`"))?;
                (b.trim(), Some(v))
            }
            None => (trimmed, None),
        };
        let (kind_str, param) = match base.split_once(':') {
            Some((k, p)) => (
                k.trim().to_ascii_lowercase(),
                Some(p.trim().parse::<usize>().map_err(|_| {
                    format!("invalid numeric parameter `{p}` in regime `{trimmed}`")
                })?),
            ),
            None => (base.to_ascii_lowercase(), None),
        };

        if kind_str == "decode16" {
            return Err(
                "mode `decode16` is removed (it previously aliased `verify16` replay); use `decode`, `batched_decode`, `prefill`, `verify`, or `mtp`"
                    .into(),
            );
        }

        let (kind, chunk_size, slots, default_name) = match kind_str.as_str() {
            "decode" => {
                if param.is_some_and(|v| v != 1) {
                    return Err(format!(
                        "regime `{trimmed}`: `decode` is single-slot M=1; use `batched_decode:<c>` or `prefill:<m>`"
                    ));
                }
                (RegimeKind::Decode, Some(1), 1, "decode".to_string())
            }
            "prefill" => {
                let m = param.unwrap_or(DEFAULT_PREFILL_CHUNK_SIZE);
                if m == 0 {
                    return Err(format!("regime `{trimmed}`: prefill chunk must be >= 1"));
                }
                let label = match param {
                    Some(v) => format!("prefill_m{v}"),
                    None => "prefill".to_string(),
                };
                (RegimeKind::Prefill, Some(m), 1, label)
            }
            "batched_decode" => {
                let c = param.unwrap_or(2);
                if c < 2 {
                    return Err(format!(
                        "regime `{trimmed}`: `batched_decode` requires slots >= 2 (got {c})"
                    ));
                }
                let label = match param {
                    Some(v) => format!("batched_decode_c{v}"),
                    None => "batched_decode".to_string(),
                };
                (RegimeKind::BatchedDecode, Some(1), c, label)
            }
            "verify" | "verify16" => {
                if let Some(w) = param
                    && w < 2
                {
                    return Err(format!(
                        "regime `{trimmed}`: `verify` requires width >= 2 (got {w})"
                    ));
                }
                let label = match param {
                    Some(w) => format!("verify_w{w}"),
                    None => "verify".to_string(),
                };
                (RegimeKind::Verify, param, 1, label)
            }
            "mtp" => {
                let c = param.unwrap_or(1);
                if c == 0 {
                    return Err(format!("regime `{trimmed}`: `mtp` requires slots >= 1"));
                }
                let label = match param {
                    Some(v) => format!("mtp_c{v}"),
                    None => "mtp".to_string(),
                };
                (RegimeKind::Mtp, None, c, label)
            }
            other => {
                return Err(format!(
                    "unsupported mode/regime `{other}` (expected decode, prefill[:M], batched_decode[:C], verify[:W], or mtp[:C])"
                ));
            }
        };

        let name = match eval_start_override {
            Some(es) => format!("{default_name}_at{es}"),
            None => default_name,
        };
        Ok(Self {
            name,
            kind,
            chunk_size,
            slots,
            eval_start_override,
        })
    }

    pub(crate) fn from_single_mode(cfg: &KlArgs) -> Result<Self, String> {
        let mut spec = Self::parse(&cfg.mode)?;
        if let Some(cs) = cfg.chunk_size {
            match spec.kind {
                RegimeKind::Prefill => {
                    spec.chunk_size = Some(cs as usize);
                    spec.name = format!("prefill_m{cs}");
                }
                RegimeKind::Verify => {
                    if cs < 2 {
                        return Err("--chunk-size for `verify` must be >= 2".into());
                    }
                    spec.chunk_size = Some(cs as usize);
                    spec.name = format!("verify_w{cs}");
                }
                _ => {}
            }
        }
        if let Some(bs) = cfg.batch_size {
            match spec.kind {
                RegimeKind::BatchedDecode => {
                    if bs < 2 {
                        return Err("--batch-size for `batched_decode` must be >= 2".into());
                    }
                    spec.slots = bs;
                    spec.name = format!("batched_decode_c{bs}");
                }
                RegimeKind::Mtp => {
                    spec.slots = bs;
                    spec.name = format!("mtp_c{bs}");
                }
                _ => {}
            }
        }
        Ok(spec)
    }

    pub(crate) fn canonical_mode_name(&self) -> &'static str {
        match self.kind {
            RegimeKind::Decode => "decode",
            RegimeKind::Prefill => "prefill",
            RegimeKind::BatchedDecode => "batched_decode",
            RegimeKind::Verify => "verify",
            RegimeKind::Mtp => "mtp",
        }
    }

    pub(crate) fn http_mode_str(&self) -> Result<&'static str, String> {
        match self.kind {
            RegimeKind::Decode => Ok("decode"),
            RegimeKind::Prefill => Ok("prefill"),
            RegimeKind::Verify => Ok("verify"),
            RegimeKind::BatchedDecode | RegimeKind::Mtp => Err(format!(
                "regime `{}` is only supported in-process (`--core`), not over `/v1/internal/teacher_force` HTTP",
                self.name
            )),
        }
    }
}

/// Derive the mandatory release-candidate multi-regime matrix from core capabilities.
pub(crate) fn default_release_regimes(meta: &CoreMetadata) -> Vec<RegimeSpec> {
    let mut out = vec![
        RegimeSpec {
            name: "decode".into(),
            kind: RegimeKind::Decode,
            chunk_size: Some(1),
            slots: 1,
            eval_start_override: None,
        },
        RegimeSpec {
            name: "prefill_m7".into(),
            kind: RegimeKind::Prefill,
            chunk_size: Some(7),
            slots: 1,
            eval_start_override: None,
        },
        RegimeSpec {
            name: "prefill_m8".into(),
            kind: RegimeKind::Prefill,
            chunk_size: Some(8),
            slots: 1,
            eval_start_override: None,
        },
        RegimeSpec {
            name: "prefill_m9".into(),
            kind: RegimeKind::Prefill,
            chunk_size: Some(9),
            slots: 1,
            eval_start_override: None,
        },
        RegimeSpec {
            name: "prefill".into(),
            kind: RegimeKind::Prefill,
            chunk_size: Some(256),
            slots: 1,
            eval_start_override: None,
        },
    ];
    let max_slots = (meta.model.max_batch_slots as usize).max(2);
    let batch_counts: Vec<usize> = [2usize, 4, 8]
        .into_iter()
        .filter(|&c| c <= max_slots)
        .collect();
    let max_batched = batch_counts.last().copied().unwrap_or(2);
    for c in batch_counts {
        let name = if c == max_batched {
            "batched_decode".to_string()
        } else {
            format!("batched_decode_c{c}")
        };
        out.push(RegimeSpec {
            name,
            kind: RegimeKind::BatchedDecode,
            chunk_size: Some(1),
            slots: c,
            eval_start_override: None,
        });
    }
    if meta.features.recurrent_replay && meta.model.max_draft_width >= 1 {
        let w = (meta.model.max_draft_width as usize)
            .saturating_add(1)
            .clamp(2, DEFAULT_VERIFY_CHUNK_SIZE);
        out.push(RegimeSpec {
            name: "verify".into(),
            kind: RegimeKind::Verify,
            chunk_size: Some(w),
            slots: 1,
            eval_start_override: None,
        });
    }
    if meta.features.in_model_mtp {
        out.push(RegimeSpec {
            name: "mtp".into(),
            kind: RegimeKind::Mtp,
            chunk_size: None,
            slots: 1,
            eval_start_override: None,
        });
    }
    out
}
