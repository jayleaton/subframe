//! Zero-allocation `CoreHandle::step` and `CoreHandle::step_raw` dispatch.

use crate::config::{StepInputView, StepOutputView, StepTelemetryView, validate_descriptor_header};
use crate::consts::{
    SF_ABI_VERSION, SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP,
    SF_WARMUP_FLAG_DETERMINISTIC, SfVisionSpan,
};
use crate::error::AbiError;
use crate::ext_handles::DrafterHandle;
use crate::handle::CoreHandle;
use crate::types::{SfStepInput, SfStepOutput, SfStepTelemetry};
use crate::vtable::{SfCoreLimitsV1, SfSlotSamplingParamsV1, SfWarmupParamsV1};
use core::mem::size_of;
use core::ptr;
use std::rc::Rc;

const STACK_VISION_SPANS: usize = 64;

impl CoreHandle {
    /// Returns `true` when the loaded core exposes the `subframe.sampling_step.v1` extension.
    #[inline]
    #[must_use]
    pub fn supports_sampled_step(&self) -> bool {
        self.inner.library.has_sampling_step_ext()
    }

    /// Returns `true` when the loaded core exposes the `subframe.warmup.v1` extension.
    #[inline]
    #[must_use]
    pub fn supports_warmup(&self) -> bool {
        self.inner.library.has_warmup_ext()
    }

    /// Run opt-in post-load warmup (`subframe.warmup.v1`) on the calling engine thread.
    ///
    /// Returns `Ok(false)` when the loaded core does not expose `subframe.warmup.v1`,
    /// `Ok(true)` when `core_warmup` succeeded, or `Err(...)` on invalid arguments or
    /// non-OK core status.
    pub fn warmup(
        &mut self,
        drafter: Option<&mut DrafterHandle>,
        params: &SfWarmupParamsV1,
    ) -> Result<bool, AbiError> {
        validate_descriptor_header(
            "SfWarmupParamsV1",
            params.struct_size,
            size_of::<SfWarmupParamsV1>(),
            params.abi_version,
        )?;
        if (params.flags & !SF_WARMUP_FLAG_DETERMINISTIC) != 0 {
            return Err(AbiError::InvalidConfig {
                field: "warmup.flags",
                reason: format!("unknown SfWarmupParamsV1.flags bits: {:#x}", params.flags),
            });
        }
        let drafter_ptr = match drafter {
            Some(d) => {
                if !Rc::ptr_eq(&self.inner, &d.core) {
                    return Err(AbiError::InvalidArgument(
                        "drafter handle belongs to a different CoreHandle",
                    ));
                }
                d.raw.as_ptr()
            }
            None => ptr::null_mut(),
        };
        let Some(warmup_fn) = self.inner.library.warmup_fn() else {
            return Ok(false);
        };
        // SAFETY: `self.inner.raw` and optional `drafter_ptr` belong to this core and are live;
        // `params` is a valid initialized `SfWarmupParamsV1`.
        let status = unsafe { warmup_fn(self.inner.raw.as_ptr(), drafter_ptr, params) };
        self.inner.check(status)?;
        Ok(true)
    }

    /// Query opt-in hard per-step core limits (`subframe.core_limits.v1`).
    ///
    /// Returns `Ok(None)` when the loaded core does not expose `subframe.core_limits.v1`.
    pub fn query_limits(&self) -> Result<Option<SfCoreLimitsV1>, AbiError> {
        let Some(query_fn) = self.inner.library.core_limits_fn() else {
            return Ok(None);
        };
        let mut limits = SfCoreLimitsV1::default();
        // SAFETY: `self.inner.raw` is live and `limits` is initialized with header size/version.
        let status = unsafe { query_fn(self.inner.raw.as_ptr(), &mut limits) };
        self.inner.check(status)?;
        validate_descriptor_header(
            "SfCoreLimitsV1",
            limits.struct_size,
            size_of::<SfCoreLimitsV1>(),
            limits.abi_version,
        )?;
        if limits.flags != 0 {
            return Err(AbiError::InvalidDescriptor {
                descriptor: "SfCoreLimitsV1",
                reason: format!("reserved flags must be 0, got {:#x}", limits.flags),
            });
        }
        Ok(Some(limits))
    }

    /// Execute one batch step from caller-owned slices with zero heap allocations.
    #[inline]
    pub fn step(
        &mut self,
        input: &StepInputView<'_>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        self.step_dispatch(input, None, output, telemetry)
    }

    /// Execute one batch step with per-slot stochastic sampling parameters via the opt-in
    /// `subframe.sampling_step.v1` extension (zero heap allocations).
    #[inline]
    pub fn step_sampled(
        &mut self,
        input: &StepInputView<'_>,
        slot_sampling: &[SfSlotSamplingParamsV1],
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        if slot_sampling.len() != input.slot_ids.len() {
            return Err(AbiError::InvalidArgument(
                "slot_sampling length must equal num_slots",
            ));
        }
        self.step_dispatch(input, Some(slot_sampling), output, telemetry)
    }

    #[inline]
    fn step_dispatch(
        &mut self,
        input: &StepInputView<'_>,
        slot_sampling: Option<&[SfSlotSamplingParamsV1]>,
        output: &mut StepOutputView<'_>,
        mut telemetry: Option<&mut StepTelemetryView<'_>>,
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

        let mut row_sum = 0u64;
        for &rc in input.row_counts {
            row_sum = row_sum
                .checked_add(u64::from(rc))
                .ok_or(AbiError::InvalidArgument("sum of row_counts overflows u64"))?;
        }
        if row_sum != input.token_ids.len() as u64 {
            return Err(AbiError::InvalidArgument(
                "sum of row_counts must equal token_ids.len()",
            ));
        }

        let mut stack_spans = [ptr::null_mut::<SfVisionSpan>(); STACK_VISION_SPANS];
        let mut heap_spans: Vec<*mut SfVisionSpan> = Vec::new();
        let (v_counts_ptr, v_spans_ptr) = match (input.vision_span_counts, input.vision_spans) {
            (None, None) => (ptr::null(), ptr::null()),
            (Some(counts), Some(spans)) => {
                if counts.len() != n {
                    return Err(AbiError::InvalidArgument(
                        "vision_span_counts length must equal num_slots",
                    ));
                }
                let mut sum_spans = 0u64;
                for &c in counts {
                    sum_spans =
                        sum_spans
                            .checked_add(u64::from(c))
                            .ok_or(AbiError::InvalidArgument(
                                "sum of vision_span_counts overflows u64",
                            ))?;
                }
                let total_spans = usize::try_from(sum_spans).map_err(|_| {
                    AbiError::InvalidArgument("sum of vision_span_counts exceeds usize")
                })?;
                if spans.len() < total_spans {
                    return Err(AbiError::InvalidArgument(
                        "vision_spans shorter than sum of vision_span_counts",
                    ));
                }
                for span in &spans[..total_spans] {
                    if !Rc::ptr_eq(&span.core, &self.inner) {
                        return Err(AbiError::InvalidArgument(
                            "vision span belongs to a different core",
                        ));
                    }
                }
                let raw_ptr = if total_spans <= stack_spans.len() {
                    for (dst, span) in stack_spans.iter_mut().zip(spans.iter()).take(total_spans) {
                        *dst = span.as_raw();
                    }
                    stack_spans.as_ptr()
                } else {
                    heap_spans.reserve_exact(total_spans);
                    for span in &spans[..total_spans] {
                        heap_spans.push(span.as_raw());
                    }
                    heap_spans.as_ptr()
                };
                (counts.as_ptr(), raw_ptr)
            }
            _ => {
                return Err(AbiError::InvalidArgument(
                    "vision_span_counts and vision_spans must both be Some or None",
                ));
            }
        };

        if let Some(acc) = output.out_accepted_counts.as_deref()
            && acc.len() < n
        {
            return Err(AbiError::InvalidArgument(
                "out_accepted_counts must be sized >= num_slots",
            ));
        }
        let use_mtp = (input.flags & SF_STEP_FLAG_USE_MTP) != 0;
        if use_mtp && output.out_accepted_counts.is_none() {
            return Err(AbiError::InvalidArgument(
                "USE_MTP requires out_accepted_counts sized >= num_slots",
            ));
        }
        let accepted_ptr = if use_mtp {
            output
                .out_accepted_counts
                .as_deref_mut()
                .map_or(ptr::null_mut(), <[u32]>::as_mut_ptr)
        } else {
            ptr::null_mut()
        };

        let (out_tokens_ptr, out_tokens_cap) = match output.out_tokens.as_deref_mut() {
            Some(buf) => {
                let cap = u32::try_from(buf.len())
                    .map_err(|_| AbiError::InvalidArgument("out_tokens_cap exceeds u32::MAX"))?;
                (buf.as_mut_ptr(), cap)
            }
            None => {
                if (input.flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) == 0 && n > 0 {
                    return Err(AbiError::InvalidArgument(
                        "out_tokens required unless PREFILL_NO_LOGITS is set",
                    ));
                }
                (ptr::null_mut(), 0)
            }
        };

        let (top_ids_ptr, top_logits_ptr, row_lse_ptr, topk_rows_cap) =
            if (input.flags & SF_STEP_FLAG_RETURN_TOPK) != 0 {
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

        let mut raw_tel = SfStepTelemetry::default();
        let mut phases_cap = 0u32;
        let has_tel = if let Some(tel_view) = telemetry.as_deref_mut() {
            if let Some(buf) = tel_view.phases.as_deref_mut() {
                phases_cap = u32::try_from(buf.len())
                    .map_err(|_| AbiError::InvalidArgument("phases_cap exceeds u32::MAX"))?;
                raw_tel.phases_cap = phases_cap;
                raw_tel.phases = buf.as_mut_ptr();
            }
            true
        } else {
            false
        };

        let raw_in = SfStepInput {
            struct_size: size_of::<SfStepInput>() as u32,
            abi_version: SF_ABI_VERSION,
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
        let mut raw_out = SfStepOutput {
            struct_size: size_of::<SfStepOutput>() as u32,
            abi_version: SF_ABI_VERSION,
            out_tokens_cap,
            out_topk_rows_cap: topk_rows_cap,
            out_tokens: out_tokens_ptr,
            out_accepted_counts: accepted_ptr,
            out_top_ids: top_ids_ptr,
            out_top_logits: top_logits_ptr,
            out_row_lse: row_lse_ptr,
        };

        // SAFETY: All pointers come from validated Rust slices kept live across the call.
        let res = match slot_sampling {
            Some(sampling) => unsafe {
                self.step_sampled_raw(
                    &raw_in,
                    sampling.as_ptr(),
                    &mut raw_out,
                    has_tel.then_some(&mut raw_tel),
                )
            },
            None => unsafe {
                self.step_raw(&raw_in, &mut raw_out, has_tel.then_some(&mut raw_tel))
            },
        };
        if res.is_ok()
            && let Some(tel_view) = telemetry
        {
            tel_view.graphs_replayed = raw_tel.graphs_replayed;
            tel_view.total_launches = raw_tel.total_launches;
            tel_view.kv_pages_used = raw_tel.kv_pages_used;
            tel_view.core_host_ns = raw_tel.core_host_ns;
            tel_view.gpu_step_ns = raw_tel.gpu_step_ns;
            tel_view.phases_written = raw_tel.phases_written.min(phases_cap);
        }
        res
    }

    /// Direct low-level `step` dispatch for callers managing raw `SfStepInput`/`SfStepOutput`.
    ///
    /// # Safety
    /// All non-null pointers in `input`, `output`, and `telemetry` must point to valid
    /// memory matching the lengths and capacities advertised in those structs.
    #[inline]
    pub unsafe fn step_raw(
        &mut self,
        input: &SfStepInput,
        output: &mut SfStepOutput,
        telemetry: Option<&mut SfStepTelemetry>,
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

    /// Direct low-level `step_sampled` dispatch via `subframe.sampling_step.v1`.
    ///
    /// # Safety
    /// All non-null pointers in `input`, `slot_sampling`, `output`, and `telemetry` must point
    /// to valid memory matching the lengths and capacities advertised in those structs.
    #[inline]
    pub unsafe fn step_sampled_raw(
        &mut self,
        input: &SfStepInput,
        slot_sampling: *const SfSlotSamplingParamsV1,
        output: &mut SfStepOutput,
        telemetry: Option<&mut SfStepTelemetry>,
    ) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .sampling_step_fn()
            .ok_or(AbiError::Unsupported("subframe.sampling_step.v1"))?;
        let tel_ptr = telemetry.map_or(ptr::null_mut(), ptr::from_mut);
        // SAFETY: Caller upholds raw ABI pointer invariants.
        let status = unsafe {
            f(
                self.inner.raw.as_ptr(),
                input,
                slot_sampling,
                output,
                tel_ptr,
            )
        };
        self.inner.check(status)
    }
}
