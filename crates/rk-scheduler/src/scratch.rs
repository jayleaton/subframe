//! Pre-allocated flat scratch buffers for zero-allocation steady-state decode/verify steps.

use rk_abi::LmfPhaseSample;
use rk_telemetry::MAX_PHASES_PER_STEP;

/// Pre-allocated per-engine scratch buffers sized once at startup.
///
/// Every vector keeps its initial capacity across all steady-state `tick()` calls so
/// `LMF_STEP_DECODE` and `LMF_STEP_VERIFY_REPLAY` perform zero heap allocations.
pub struct StepScratchBuffers {
    pub max_batch_slots: usize,
    pub max_step_tokens: usize,
    pub max_draft_width: usize,
    pub max_top_k: usize,

    // Core `step` inputs
    pub slot_ids: Vec<u32>,
    pub pos_offsets: Vec<u32>,
    pub row_counts: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub vision_counts: Vec<u32>,

    // Core `step` outputs
    pub out_tokens: Vec<u32>,
    pub out_accepted_counts: Vec<u32>,
    pub out_top_ids: Vec<u32>,
    pub out_top_logits: Vec<f32>,
    pub out_row_lse: Vec<f32>,
    pub phases: Vec<LmfPhaseSample>,
    pub probs_scratch: Vec<f64>,

    // External drafter & verify-replay scratch
    pub draft_slot_ids: Vec<u32>,
    pub draft_pos_offsets: Vec<u32>,
    pub draft_anchors: Vec<u32>,
    pub draft_desired_widths: Vec<u32>,
    pub draft_max_rem: Vec<u32>,
    pub draft_target_widths: Vec<u32>,
    pub draft_out_tokens: Vec<u32>,
    pub draft_out_widths: Vec<u32>,
    pub draft_out_confidences: Vec<f32>,
    /// Fixed-stride (`slot_idx * max_draft_width`) staging buffer for zero-alloc `graft_tail`.
    pub verify_draft_grid: Vec<u32>,
    /// Fixed-stride (`slot_idx * max_draft_width`) cumulative survival probabilities for water-filling.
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
    pub decode_sampled_idx: Vec<usize>,
    pub decode_verify_idx: Vec<usize>,
    pub decode_mtp_idx: Vec<usize>,
    pub decode_plain_idx: Vec<usize>,
}

impl StepScratchBuffers {
    /// Allocate all scratch buffers once at engine initialization.
    #[must_use]
    pub fn new(
        max_batch_slots: usize,
        max_step_tokens: usize,
        max_draft_width: usize,
        max_top_k: usize,
    ) -> Self {
        let slots = max_batch_slots.max(1);
        let draft_w = max_draft_width.max(1);
        let top_k = max_top_k.max(1);
        let verify_tokens = slots.saturating_mul(draft_w + 1);
        let step_toks = max_step_tokens.max(verify_tokens).max(slots);
        let topk_rows = slots.max(1);

        Self {
            max_batch_slots: slots,
            max_step_tokens: step_toks,
            max_draft_width: draft_w,
            max_top_k: top_k,
            slot_ids: Vec::with_capacity(slots),
            pos_offsets: Vec::with_capacity(slots),
            row_counts: Vec::with_capacity(slots),
            token_ids: Vec::with_capacity(step_toks),
            vision_counts: Vec::with_capacity(slots),
            out_tokens: vec![0u32; verify_tokens.max(slots * (draft_w + 1))],
            out_accepted_counts: vec![0u32; slots],
            out_top_ids: vec![0u32; topk_rows.saturating_mul(top_k)],
            out_top_logits: vec![0.0f32; topk_rows.saturating_mul(top_k)],
            out_row_lse: vec![0.0f32; topk_rows],
            phases: vec![LmfPhaseSample::default(); MAX_PHASES_PER_STEP],
            probs_scratch: vec![0.0f64; top_k],
            draft_slot_ids: Vec::with_capacity(slots),
            draft_pos_offsets: Vec::with_capacity(slots),
            draft_anchors: Vec::with_capacity(slots),
            draft_desired_widths: Vec::with_capacity(slots),
            draft_max_rem: Vec::with_capacity(slots),
            draft_target_widths: vec![0u32; slots],
            draft_out_tokens: vec![0u32; slots.saturating_mul(draft_w)],
            draft_out_widths: vec![0u32; slots],
            draft_out_confidences: vec![0.0f32; slots.saturating_mul(draft_w)],
            verify_draft_grid: vec![0u32; slots.saturating_mul(draft_w)],
            verify_step_surv: vec![0.0f32; slots.saturating_mul(draft_w)],
            verify_avail_widths: vec![0u32; slots],
            verify_draft_widths: vec![0u32; slots],
            verify_calibrated_widths: vec![0u32; slots],
            commit_slot_ids: Vec::with_capacity(slots),
            commit_accepted_counts: Vec::with_capacity(slots),
            prefill_nonfinal_idx: Vec::with_capacity(slots),
            prefill_final_greedy_idx: Vec::with_capacity(slots),
            prefill_final_sampled_idx: Vec::with_capacity(slots),
            decode_sampled_idx: Vec::with_capacity(slots),
            decode_verify_idx: Vec::with_capacity(slots),
            decode_mtp_idx: Vec::with_capacity(slots),
            decode_plain_idx: Vec::with_capacity(slots),
        }
    }

    #[inline]
    pub fn clear_step_inputs(&mut self) {
        self.slot_ids.clear();
        self.pos_offsets.clear();
        self.row_counts.clear();
        self.token_ids.clear();
        self.vision_counts.clear();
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
