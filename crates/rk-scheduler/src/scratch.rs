//! Pre-allocated flat scratch buffers and explicit scheduling/sampling policy limits
//! for zero-allocation steady-state decode/verify steps.

use crate::api::FinishReason;
use crate::policy::WaitingCandidate;
use rk_abi::{SfPhaseSample, SfSlotSamplingParamsV1};
use rk_telemetry::MAX_PHASES_PER_STEP;

/// Semantic speculation limits derived from the target `SfModelDesc` and any attached drafter.
///
/// Kept strictly separate from `StepScratchBuffers::draft_stride` (storage stride floored to `1`):
/// a width of `0` here disables that route and guarantees the scheduler falls back to plain decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculationLimits {
    /// Target core's declared `SfModelDesc::max_draft_width`.
    pub target_max_draft_width: u32,
    /// Effective draft width for `SF_STEP_VERIFY_REPLAY` (`min(target, drafter)` when an
    /// external drafter is attached, or `target` for CopyIndex alone; `0` when replay is
    /// unsupported or either side declares `0`).
    pub verify_max_draft_width: u32,
    /// Effective draft width for native in-model MTP (`target_max_draft_width` when
    /// `SF_CORE_CAP_IN_MODEL_MTP` is active, else `0`). Independent of any external drafter.
    pub mtp_max_draft_width: u32,
}

impl SpeculationLimits {
    /// Compute route-specific semantic limits without clamping `0` up to `1`.
    #[must_use]
    pub const fn new(
        target_max_draft_width: u32,
        drafter_max_draft_width: Option<u32>,
        core_supports_in_model_mtp: bool,
        core_supports_replay: bool,
    ) -> Self {
        let verify_max_draft_width = if !core_supports_replay {
            0
        } else if let Some(dw) = drafter_max_draft_width {
            if target_max_draft_width < dw {
                target_max_draft_width
            } else {
                dw
            }
        } else {
            target_max_draft_width
        };
        let mtp_max_draft_width = if core_supports_in_model_mtp {
            target_max_draft_width
        } else {
            0
        };
        Self {
            target_max_draft_width,
            verify_max_draft_width,
            mtp_max_draft_width,
        }
    }

    /// Largest enabled speculative width across verify-replay and native MTP (`0` if neither runs).
    #[must_use]
    pub const fn max_enabled_width(self) -> u32 {
        if self.verify_max_draft_width > self.mtp_max_draft_width {
            self.verify_max_draft_width
        } else {
            self.mtp_max_draft_width
        }
    }
}

/// Effective sampling policy derived once at scheduler initialization from `EngineConfig` and
/// `SfModelDesc::vocab_size`, separate from scratch buffer storage capacities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplingPolicy {
    pub top_k: u32,
}

/// Pre-allocated per-engine scratch buffers sized once at startup.
///
/// Every vector keeps its initial capacity across all steady-state `tick()` calls so
/// `SF_STEP_DECODE` and `SF_STEP_VERIFY_REPLAY` perform zero heap allocations.
pub struct StepScratchBuffers {
    pub max_batch_slots: usize,
    pub max_step_tokens: usize,
    /// Flat 2D storage stride (`max_enabled_width.max(1)`) for draft staging grids.
    /// Never use this as semantic permission to speculate; consult `SpeculationLimits`.
    pub draft_stride: usize,
    pub max_top_k: usize,

    // Core `step` inputs
    pub slot_ids: Vec<u32>,
    pub pos_offsets: Vec<u32>,
    pub row_counts: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub vision_counts: Vec<u32>,
    pub slot_sampling: Vec<SfSlotSamplingParamsV1>,

    // Core `step` outputs
    pub out_tokens: Vec<u32>,
    pub out_accepted_counts: Vec<u32>,
    pub out_top_ids: Vec<u32>,
    pub out_top_logits: Vec<f32>,
    pub out_row_lse: Vec<f32>,
    pub phases: Vec<SfPhaseSample>,
    pub probs_scratch: Vec<f64>,

    // External drafter & verify-replay scratch
    pub draft_slot_ids: Vec<u32>,
    pub draft_pos_offsets: Vec<u32>,
    pub draft_anchors: Vec<u32>,
    pub draft_desired_widths: Vec<u32>,
    pub draft_graft_caps: Vec<u32>,
    pub draft_max_rem: Vec<u32>,
    pub draft_target_widths: Vec<u32>,
    pub draft_out_tokens: Vec<u32>,
    pub draft_out_widths: Vec<u32>,
    pub draft_out_confidences: Vec<f32>,
    /// Fixed-stride (`slot_idx * draft_stride`) staging buffer for zero-alloc `graft_tail`.
    pub verify_draft_grid: Vec<u32>,
    /// Fixed-stride (`slot_idx * draft_stride`) cumulative survival probabilities for water-filling.
    pub verify_step_surv: Vec<f32>,
    pub verify_avail_widths: Vec<u32>,
    pub verify_draft_widths: Vec<u32>,
    pub verify_calibrated_widths: Vec<u32>,
    pub commit_slot_ids: Vec<u32>,
    pub commit_accepted_counts: Vec<u32>,

    // Partitioned active slot index lists (cleared, never resized in steady state)
    pub prefill_nonfinal_idx: Vec<usize>,
    pub prefill_final_greedy_idx: Vec<usize>,
    pub prefill_final_sampled_idx: Vec<usize>,
    pub prefill_finish_reasons: Vec<Option<FinishReason>>,
    pub decode_sampled_idx: Vec<usize>,
    pub decode_verify_idx: Vec<usize>,
    pub decode_mtp_idx: Vec<usize>,
    pub decode_plain_idx: Vec<usize>,
    pub admission_candidates: Vec<WaitingCandidate>,
}

impl StepScratchBuffers {
    /// Allocate all scratch buffers once at engine initialization.
    #[must_use]
    pub fn new(
        max_batch_slots: usize,
        max_step_tokens: usize,
        max_enabled_draft_width: usize,
        max_top_k: usize,
    ) -> Self {
        let slots = max_batch_slots.max(1);
        let draft_stride = max_enabled_draft_width.max(1);
        let top_k = max_top_k.max(1);
        let verify_tokens = slots.saturating_mul(draft_stride + 1);
        let step_toks = max_step_tokens.max(verify_tokens).max(slots);
        let topk_rows = verify_tokens.max(slots).max(1);

        Self {
            max_batch_slots: slots,
            max_step_tokens: step_toks,
            draft_stride,
            max_top_k: top_k,
            slot_ids: Vec::with_capacity(slots),
            pos_offsets: Vec::with_capacity(slots),
            row_counts: Vec::with_capacity(slots),
            token_ids: Vec::with_capacity(step_toks),
            vision_counts: Vec::with_capacity(slots),
            slot_sampling: Vec::with_capacity(slots),
            out_tokens: vec![0u32; verify_tokens.max(slots * (draft_stride + 1))],
            out_accepted_counts: vec![0u32; slots],
            out_top_ids: vec![0u32; topk_rows.saturating_mul(top_k)],
            out_top_logits: vec![0.0f32; topk_rows.saturating_mul(top_k)],
            out_row_lse: vec![0.0f32; topk_rows],
            phases: vec![SfPhaseSample::default(); MAX_PHASES_PER_STEP],
            probs_scratch: vec![0.0f64; top_k],
            draft_slot_ids: Vec::with_capacity(slots),
            draft_pos_offsets: Vec::with_capacity(slots),
            draft_anchors: Vec::with_capacity(slots),
            draft_desired_widths: Vec::with_capacity(slots),
            draft_graft_caps: vec![0u32; slots],
            draft_max_rem: Vec::with_capacity(slots),
            draft_target_widths: vec![0u32; slots],
            draft_out_tokens: vec![0u32; slots.saturating_mul(draft_stride)],
            draft_out_widths: vec![0u32; slots],
            draft_out_confidences: vec![0.0f32; slots.saturating_mul(draft_stride)],
            verify_draft_grid: vec![0u32; slots.saturating_mul(draft_stride)],
            verify_step_surv: vec![0.0f32; slots.saturating_mul(draft_stride)],
            verify_avail_widths: vec![0u32; slots],
            verify_draft_widths: vec![0u32; slots],
            verify_calibrated_widths: vec![0u32; slots],
            commit_slot_ids: Vec::with_capacity(slots),
            commit_accepted_counts: Vec::with_capacity(slots),
            prefill_nonfinal_idx: Vec::with_capacity(slots),
            prefill_final_greedy_idx: Vec::with_capacity(slots),
            prefill_final_sampled_idx: Vec::with_capacity(slots),
            prefill_finish_reasons: vec![None; slots],
            decode_sampled_idx: Vec::with_capacity(slots),
            decode_verify_idx: Vec::with_capacity(slots),
            decode_mtp_idx: Vec::with_capacity(slots),
            decode_plain_idx: Vec::with_capacity(slots),
            admission_candidates: Vec::with_capacity(slots.saturating_mul(4).max(16)),
        }
    }

    #[inline]
    pub fn clear_step_inputs(&mut self) {
        self.slot_ids.clear();
        self.pos_offsets.clear();
        self.row_counts.clear();
        self.token_ids.clear();
        self.vision_counts.clear();
        self.slot_sampling.clear();
    }

    #[inline]
    pub fn clear_decode_buckets(&mut self) {
        self.decode_sampled_idx.clear();
        self.decode_verify_idx.clear();
        self.decode_mtp_idx.clear();
        self.decode_plain_idx.clear();
    }

    #[inline]
    pub fn clear_prefill_buckets(&mut self) {
        self.prefill_nonfinal_idx.clear();
        self.prefill_final_greedy_idx.clear();
        self.prefill_final_sampled_idx.clear();
    }
}
