//! Teacher-force dispatch metadata and backend instance provenance for `rk-server`.

use rk_abi::{
    CoreMetadata, SF_FMT_AWQ, SF_FMT_BF16, SF_FMT_CUSTOM, SF_FMT_EXL3, SF_FMT_FP8_BLOCK128,
    SF_FMT_FP16, SF_FMT_GGML, SF_FMT_MIXED, SF_FMT_MXFP8, SF_FMT_NVFP4, SF_FMT_UNKNOWN,
};
use rk_scheduler::TeacherForceMode;
use rk_telemetry::{Sha256, TokenHashDigest};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_BACKEND_INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_backend_instance_id() -> String {
    let seq = NEXT_BACKEND_INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seed = format!("sf-backend:{pid}:{seq}:{nanos}");
    TokenHashDigest(Sha256::digest(seed.as_bytes())).hex64()[..32].to_string()
}

/// Decode `SfModelDesc.weight_format` into a stable human-readable precision label.
#[must_use]
pub fn weight_format_name(code: u32) -> &'static str {
    match code {
        SF_FMT_UNKNOWN => "unknown",
        SF_FMT_BF16 => "bf16",
        SF_FMT_FP16 => "fp16",
        SF_FMT_FP8_BLOCK128 => "fp8_block128",
        SF_FMT_MXFP8 => "mxfp8",
        SF_FMT_NVFP4 => "nvfp4",
        SF_FMT_EXL3 => "exl3",
        SF_FMT_AWQ => "awq",
        SF_FMT_GGML => "ggml",
        SF_FMT_MIXED => "mixed",
        SF_FMT_CUSTOM => "custom",
        _ => "other",
    }
}

/// Observed dispatch metadata for one `/v1/internal/teacher_force` execution.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TeacherForceDispatch {
    pub canonical_mode: String,
    pub canonical_step_kind: String,
    pub step_modes_observed: Vec<String>,
    pub step_count: usize,
    pub slots: u32,
    pub eval_start: u32,
    pub scored_positions: usize,
    pub min_row_count: usize,
    pub max_row_count: usize,
    #[serde(default)]
    pub row_counts_observed: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_width: Option<u32>,
    pub deterministic: bool,
    pub logits_capture_enabled: bool,
    pub step_flags: Vec<String>,
    pub weight_format: String,
    pub dispatch_signature: String,
    pub trace_digest: String,
}

pub(crate) fn build_teacher_force_dispatch(
    canonical_mode: &str,
    mode: TeacherForceMode,
    eval_start: u32,
    scored_positions: usize,
    chunk_size: Option<u32>,
    prefill_chunk_cold: usize,
    meta: &CoreMetadata,
) -> TeacherForceDispatch {
    let deterministic = meta.supports_deterministic();
    let mut step_flags = Vec::new();
    if deterministic {
        step_flags.push("SF_STEP_FLAG_DETERMINISTIC".to_string());
    }
    step_flags.push("SF_STEP_FLAG_RETURN_TOPK".to_string());

    let cold_chunk = prefill_chunk_cold.max(1);
    let mut rows_seen = BTreeSet::new();
    let (canonical_step_kind, step_modes_observed, step_count, verify_width) = match mode {
        TeacherForceMode::Decode => {
            let mut modes = Vec::new();
            if eval_start == 0 && scored_positions > 0 {
                modes.push("SF_STEP_PREFILL".to_string());
            }
            if scored_positions > usize::from(eval_start == 0) {
                modes.push("SF_STEP_DECODE".to_string());
            }
            if scored_positions > 0 {
                rows_seen.insert(1);
            }
            ("SF_STEP_DECODE", modes, scored_positions, None)
        }
        TeacherForceMode::Prefill => {
            step_flags.push("SF_STEP_FLAG_ALL_ROW_LOGITS".to_string());
            let chunk = chunk_size
                .map_or(64usize, |c| (c as usize).max(1))
                .min(cold_chunk);
            let mut offset = 0usize;
            let mut steps = 0usize;
            while offset < scored_positions {
                let take = (scored_positions - offset).min(chunk);
                rows_seen.insert(take);
                offset += take;
                steps += 1;
            }
            (
                "SF_STEP_PREFILL",
                vec!["SF_STEP_PREFILL".to_string()],
                steps,
                None,
            )
        }
        TeacherForceMode::Verify16 => {
            let max_verify = (meta.model.max_draft_width as usize).saturating_add(1);
            let width = chunk_size
                .map_or(16usize, |c| (c as usize).max(2))
                .min(max_verify)
                .max(2);
            let mut modes = Vec::new();
            let mut offset = 0usize;
            let mut steps = 0usize;
            if eval_start == 0 && scored_positions > 0 {
                modes.push("SF_STEP_PREFILL".to_string());
                rows_seen.insert(1);
                offset = 1;
                steps = 1;
            }
            while offset < scored_positions {
                let take = (scored_positions - offset).min(width);
                let m = if take == 1 {
                    "SF_STEP_DECODE"
                } else {
                    "SF_STEP_VERIFY_REPLAY"
                };
                if !modes.iter().any(|x| x == m) {
                    modes.push(m.to_string());
                }
                rows_seen.insert(take);
                offset += take;
                steps += 1;
            }
            ("SF_STEP_VERIFY_REPLAY", modes, steps, Some(width as u32))
        }
    };

    let row_counts_observed: Vec<usize> = rows_seen.into_iter().collect();
    let min_row_count = row_counts_observed.first().copied().unwrap_or(0);
    let max_row_count = row_counts_observed.last().copied().unwrap_or(0);
    let vw_opt: Option<usize> = verify_width.map(|w| w as usize);
    let sig_input = format!(
        "{canonical_step_kind}|slots=1|rows={row_counts_observed:?}|vw={vw_opt:?}|es={eval_start}|mtp=false|flags={step_flags:?}"
    );
    let dispatch_signature =
        TokenHashDigest(Sha256::digest(sig_input.as_bytes())).hex64()[..24].to_string();
    let trace_digest = format!("sha256:{dispatch_signature}");

    TeacherForceDispatch {
        canonical_mode: canonical_mode.to_string(),
        canonical_step_kind: canonical_step_kind.to_string(),
        step_modes_observed,
        step_count,
        slots: 1,
        eval_start,
        scored_positions,
        min_row_count,
        max_row_count,
        row_counts_observed,
        verify_width,
        deterministic,
        logits_capture_enabled: true,
        step_flags,
        weight_format: weight_format_name(meta.model.weight_format).to_string(),
        dispatch_signature,
        trace_digest,
    }
}
