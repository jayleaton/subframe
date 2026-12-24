//! Zero-allocation `CoreHandle::step` and `CoreHandle::step_raw` dispatch.

use crate::config::{StepInputView, StepOutputView};
use crate::consts::{
    RK_ABI_VERSION, RK_STEP_FLAG_PREFILL_NO_LOGITS, RK_STEP_FLAG_RETURN_TOPK, RK_STEP_FLAG_USE_MTP,
};
use crate::error::AbiError;
use crate::handle::CoreHandle;
use crate::types::{RkStepInput, RkStepOutput, RkStepTelemetry};
use core::mem::size_of;
use core::ptr;

impl CoreHandle {
    /// Execute one batch step from caller-owned slices with zero heap allocations.
    #[inline]
    pub fn step(
        &mut self,
        input: &StepInputView<'_>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut RkStepTelemetry>,
    ) -> Result<(), AbiError> {
        let n = input.slot_ids.len();
        if input.pos_offsets.len() != n || input.row_counts.len() != n {
            return Err(AbiError::InvalidArgument(
                "slot_ids, pos_offsets, and row_counts must have equal length",
            ));
        }
        let num_slots = u32::try_from(n)
            .map_err(|_| AbiError::InvalidArgument("num_slots exceeds u32::MAX"))?;
        let total_tokens = u32::try_from(input.token_ids.len())
            .map_err(|_| AbiError::InvalidArgument("total_tokens exceeds u32::MAX"))?;

        let (v_counts_ptr, v_spans_ptr) = match (input.vision_span_counts, input.vision_spans) {
            (None, None) => (ptr::null(), ptr::null()),
            (Some(counts), Some(spans)) => {
                if counts.len() != n
                    || spans.len() < counts.iter().map(|&c| c as usize).sum::<usize>()
                {
                    return Err(AbiError::InvalidArgument(
                        "invalid vision span slice lengths",
                    ));
                }
                (counts.as_ptr(), spans.as_ptr())
            }
            _ => {
                return Err(AbiError::InvalidArgument(
                    "vision_span_counts and vision_spans must both be Some or None",
                ));
            }
        };

        if (input.flags & RK_STEP_FLAG_USE_MTP) != 0
            && output
                .out_accepted_counts
                .as_deref()
                .is_none_or(|a| a.len() < n)
        {
            return Err(AbiError::InvalidArgument(
                "USE_MTP requires out_accepted_counts sized >= num_slots",
            ));
        }

        let (out_tokens_ptr, out_tokens_cap) = match output.out_tokens.as_deref_mut() {
            Some(buf) => {
                let cap = u32::try_from(buf.len())
                    .map_err(|_| AbiError::InvalidArgument("out_tokens_cap exceeds u32::MAX"))?;
                (buf.as_mut_ptr(), cap)
            }
            None => {
                if (input.flags & RK_STEP_FLAG_PREFILL_NO_LOGITS) == 0 && n > 0 {
                    return Err(AbiError::InvalidArgument(
                        "out_tokens required unless PREFILL_NO_LOGITS is set",
                    ));
                }
                (ptr::null_mut(), 0)
            }
        };

        let (top_ids_ptr, top_logits_ptr, row_lse_ptr, topk_rows_cap) =
            if (input.flags & RK_STEP_FLAG_RETURN_TOPK) != 0 {
                let (Some(ids), Some(logits), Some(lse)) = (
                    output.out_top_ids.as_deref_mut(),
                    output.out_top_logits.as_deref_mut(),
                    output.out_row_lse.as_deref_mut(),
                ) else {
                    return Err(AbiError::InvalidArgument(
                        "RETURN_TOPK requires out_top_ids, out_top_logits, and out_row_lse",
                    ));
                };
                let rows = output.out_topk_rows_cap as usize;
                let k = input.top_k as usize;
                if k == 0
                    || rows == 0
                    || ids.len() < rows.saturating_mul(k)
                    || logits.len() < rows.saturating_mul(k)
                    || lse.len() < rows
                {
                    return Err(AbiError::InvalidArgument(
                        "RETURN_TOPK output buffers smaller than out_topk_rows_cap * top_k",
                    ));
                }
                (
                    ids.as_mut_ptr(),
                    logits.as_mut_ptr(),
                    lse.as_mut_ptr(),
                    output.out_topk_rows_cap,
                )
            } else {
                (ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0)
            };

        let raw_in = RkStepInput {
            struct_size: size_of::<RkStepInput>() as u32,
            abi_version: RK_ABI_VERSION,
            mode: input.mode,
            flags: input.flags,
            num_slots,
            total_tokens,
            top_k: input.top_k,
            _pad0: 0,
            slot_ids: input.slot_ids.as_ptr(),
            pos_offsets: input.pos_offsets.as_ptr(),
            row_counts: input.row_counts.as_ptr(),
            token_ids: input.token_ids.as_ptr(),
            vision_span_counts: v_counts_ptr,
            vision_spans: v_spans_ptr,
        };
        let mut raw_out = RkStepOutput {
            struct_size: size_of::<RkStepOutput>() as u32,
            abi_version: RK_ABI_VERSION,
            out_tokens_cap,
            out_topk_rows_cap: topk_rows_cap,
            out_tokens: out_tokens_ptr,
            out_accepted_counts: output
                .out_accepted_counts
                .as_deref_mut()
                .map_or(ptr::null_mut(), <[u32]>::as_mut_ptr),
            out_top_ids: top_ids_ptr,
            out_top_logits: top_logits_ptr,
            out_row_lse: row_lse_ptr,
        };

        // SAFETY: All pointers come from validated Rust slices kept live across the call.
        unsafe { self.step_raw(&raw_in, &mut raw_out, telemetry) }
    }

    /// Direct low-level `step` dispatch for callers managing raw `RkStepInput`/`RkStepOutput`.
    ///
    /// # Safety
    /// All non-null pointers in `input`, `output`, and `telemetry` must point to valid
    /// memory matching the lengths and capacities advertised in those structs.
    #[inline]
    pub unsafe fn step_raw(
        &mut self,
        input: &RkStepInput,
        output: &mut RkStepOutput,
        telemetry: Option<&mut RkStepTelemetry>,
    ) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .step
            .ok_or(AbiError::MissingRequiredFn("step"))?;
        let tel_ptr = telemetry.map_or(ptr::null_mut(), ptr::from_mut);
        // SAFETY: Caller upholds raw ABI pointer invariants.
        let status = unsafe { f(self.inner.raw.as_ptr(), input, output, tel_ptr) };
        self.inner.check(status)
    }
}
