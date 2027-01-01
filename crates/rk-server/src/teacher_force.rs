//! Teacher-force dispatch metadata and backend instance provenance for `rk-server`.

use rk_abi::{
    CoreMetadata, SF_FMT_AWQ, SF_FMT_BF16, SF_FMT_CUSTOM, SF_FMT_EXL3, SF_FMT_FP8_BLOCK128,
    SF_FMT_FP16, SF_FMT_GGML, SF_FMT_MIXED, SF_FMT_MXFP8, SF_FMT_NVFP4, SF_FMT_UNKNOWN,
};
use rk_scheduler::TeacherForceMode;
use rk_telemetry::{Sha256, TokenHashDigest};
use serde::{Deserialize, Serialize};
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
    pub slots: u32,
    pub eval_start: u32,
    pub scored_positions: usize,
    pub min_row_count: usize,
    pub max_row_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_width: Option<u32>,
    pub deterministic: bool,
    pub logits_capture_enabled: bool,
    pub step_flags: Vec<String>,
    pub weight_format: String,
}

pub(crate) fn build_teacher_force_dispatch(
    canonical_mode: &str,
    mode: TeacherForceMode,
    eval_start: u32,
    scored_positions: usize,
    chunk_size: Option<u32>,
    meta: &CoreMetadata,
) -> TeacherForceDispatch {
    let deterministic = meta.supports_deterministic();
    let mut step_flags = Vec::new();
    if deterministic {
        step_flags.push("SF_STEP_FLAG_DETERMINISTIC".to_string());
    }
    step_flags.push("SF_STEP_FLAG_RETURN_TOPK".to_string());

    let (canonical_step_kind, step_modes_observed, min_row_count, max_row_count, verify_width) =
        match mode {
            TeacherForceMode::Decode => {
                let mut modes = Vec::new();
                if eval_start == 0 {
                    modes.push("SF_STEP_PREFILL".to_string());
                }
                if scored_positions > usize::from(eval_start == 0) {
                    modes.push("SF_STEP_DECODE".to_string());
                }
                ("SF_STEP_DECODE", modes, 1, 1, None)
            }
            TeacherForceMode::Prefill => {
                step_flags.push("SF_STEP_FLAG_ALL_ROW_LOGITS".to_string());
                let chunk = chunk_size.map_or(64usize, |c| (c as usize).max(1));
                let full_chunks = scored_positions / chunk;
                let rem = scored_positions % chunk;
                let max_rc = if full_chunks > 0 { chunk } else { rem.max(1) };
                let min_rc = if rem > 0 { rem } else { max_rc };
                (
                    "SF_STEP_PREFILL",
                    vec!["SF_STEP_PREFILL".to_string()],
                    min_rc,
                    max_rc,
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
                if eval_start == 0 && scored_positions > 0 {
                    modes.push("SF_STEP_PREFILL".to_string());
                    offset = 1;
                }
                let mut min_rc = usize::MAX;
                let mut max_rc = 0usize;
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
                    min_rc = min_rc.min(take);
                    max_rc = max_rc.max(take);
                    offset += take;
                }
                if min_rc == usize::MAX {
                    min_rc = 1;
                    max_rc = 1;
                }
                (
                    "SF_STEP_VERIFY_REPLAY",
                    modes,
                    min_rc,
                    max_rc,
                    Some(width as u32),
                )
            }
        };

    TeacherForceDispatch {
        canonical_mode: canonical_mode.to_string(),
        canonical_step_kind: canonical_step_kind.to_string(),
        step_modes_observed,
        slots: 1,
        eval_start,
        scored_positions,
        min_row_count,
        max_row_count,
        verify_width,
        deterministic,
        logits_capture_enabled: true,
        step_flags,
        weight_format: weight_format_name(meta.model.weight_format).to_string(),
    }
}
