//! Safe `!Send + !Sync` RAII handles for optional external drafters and vision spans.

use crate::consts::{SF_ABI_VERSION, SfDrafter, SfVisionSpan};
use crate::error::AbiError;
use crate::handle::CoreInner;
use crate::types::{SfDraftProposeInput, SfDraftProposeOutput, SfDrafterDesc};
use crate::vtable::SfSlotSamplingParamsV1;
use core::mem::size_of;
use core::ptr::{self, NonNull};
use std::rc::Rc;

/// Engine-thread-exclusive (`!Send`, `!Sync`) RAII handle to an external drafter.
pub struct DrafterHandle {
    pub(crate) raw: NonNull<SfDrafter>,
    pub(crate) core: Rc<CoreInner>,
    pub(crate) desc: SfDrafterDesc,
}

impl DrafterHandle {
    /// Static descriptor populated by `draft_load`.
    #[must_use]
    pub const fn desc(&self) -> &SfDrafterDesc {
        &self.desc
    }

    #[inline]
    pub fn reset_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .core
            .library
            .vtable()
            .draft_reset_slot
            .ok_or(AbiError::Unsupported("draft_reset_slot"))?;
        // SAFETY: Both core and drafter pointers are live.
        let status = unsafe { f(self.core.raw.as_ptr(), self.raw.as_ptr(), slot_id) };
        self.core.check(status)
    }

    #[inline]
    pub fn clone_slot(
        &mut self,
        src_slot_id: u32,
        dst_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        let f = self
            .core
            .library
            .vtable()
            .draft_clone_slot
            .ok_or(AbiError::Unsupported("draft_clone_slot"))?;
        // SAFETY: Both core and drafter pointers are live.
        let status = unsafe {
            f(
                self.core.raw.as_ptr(),
                self.raw.as_ptr(),
                src_slot_id,
                dst_slot_id,
                prefix_tokens,
            )
        };
        self.core.check(status)
    }

    #[inline]
    pub fn absorb(&mut self, slot_ids: &[u32], accepted_counts: &[u32]) -> Result<(), AbiError> {
        if slot_ids.len() != accepted_counts.len() {
            return Err(AbiError::InvalidArgument(
                "slot_ids and accepted_counts length mismatch",
            ));
        }
        let num_slots = u32::try_from(slot_ids.len())
            .map_err(|_| AbiError::InvalidArgument("num_slots exceeds u32::MAX"))?;
        let f = self
            .core
            .library
            .vtable()
            .draft_absorb
            .ok_or(AbiError::Unsupported("draft_absorb"))?;
        // SAFETY: Both slices have length `num_slots` and stay valid for the call.
        let status = unsafe {
            f(
                self.core.raw.as_ptr(),
                self.raw.as_ptr(),
                slot_ids.as_ptr(),
                accepted_counts.as_ptr(),
                num_slots,
            )
        };
        self.core.check(status)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn propose(
        &mut self,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        anchor_tokens: &[u32],
        target_widths: &[u32],
        flags: u32,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        let n = slot_ids.len();
        if pos_offsets.len() != n
            || anchor_tokens.len() != n
            || target_widths.len() != n
            || out_widths.len() < n
        {
            return Err(AbiError::InvalidArgument(
                "drafter propose slice lengths must match num_slots",
            ));
        }
        if let Some(conf) = out_confidences.as_deref()
            && conf.len() < out_draft_tokens.len()
        {
            return Err(AbiError::InvalidArgument(
                "out_confidences shorter than out_draft_tokens",
            ));
        }
        let num_slots = u32::try_from(n)
            .map_err(|_| AbiError::InvalidArgument("num_slots exceeds u32::MAX"))?;
        let out_tokens_cap = u32::try_from(out_draft_tokens.len())
            .map_err(|_| AbiError::InvalidArgument("out_tokens_cap exceeds u32::MAX"))?;

        let raw_in = SfDraftProposeInput {
            struct_size: size_of::<SfDraftProposeInput>() as u32,
            abi_version: SF_ABI_VERSION,
            num_slots,
            flags,
            slot_ids: slot_ids.as_ptr(),
            pos_offsets: pos_offsets.as_ptr(),
            anchor_tokens: anchor_tokens.as_ptr(),
            target_widths: target_widths.as_ptr(),
        };
        let mut raw_out = SfDraftProposeOutput {
            struct_size: size_of::<SfDraftProposeOutput>() as u32,
            abi_version: SF_ABI_VERSION,
            out_tokens_cap,
            _pad0: 0,
            out_draft_tokens: out_draft_tokens.as_mut_ptr(),
            out_widths: out_widths.as_mut_ptr(),
            out_confidences: out_confidences.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr),
        };
        let f = self
            .core
            .library
            .vtable()
            .draft_propose
            .ok_or(AbiError::Unsupported("draft_propose"))?;
        // SAFETY: All slices stay valid for the duration of `draft_propose`.
        let status = unsafe {
            f(
                self.core.raw.as_ptr(),
                self.raw.as_ptr(),
                &raw_in,
                &mut raw_out,
            )
        };
        self.core.check(status)
    }

    #[inline]
    pub fn spill_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .core
            .library
            .vtable()
            .draft_spill
            .ok_or(AbiError::Unsupported("draft_spill"))?;
        // SAFETY: Both core and drafter pointers are live.
        let status = unsafe { f(self.core.raw.as_ptr(), self.raw.as_ptr(), slot_id) };
        self.core.check(status)
    }

    #[inline]
    pub fn restore_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .core
            .library
            .vtable()
            .draft_restore
            .ok_or(AbiError::Unsupported("draft_restore"))?;
        // SAFETY: Both core and drafter pointers are live.
        let status = unsafe { f(self.core.raw.as_ptr(), self.raw.as_ptr(), slot_id) };
        self.core.check(status)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn propose_sampled(
        &mut self,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        anchor_tokens: &[u32],
        target_widths: &[u32],
        slot_sampling: &[SfSlotSamplingParamsV1],
        flags: u32,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        let Some(f) = self.core.library.draft_propose_sampled_fn() else {
            return self.propose(
                slot_ids,
                pos_offsets,
                anchor_tokens,
                target_widths,
                flags,
                out_draft_tokens,
                out_widths,
                out_confidences,
            );
        };
        let n = slot_ids.len();
        if pos_offsets.len() != n
            || anchor_tokens.len() != n
            || target_widths.len() != n
            || slot_sampling.len() != n
            || out_widths.len() < n
        {
            return Err(AbiError::InvalidArgument(
                "drafter propose_sampled slice lengths must match num_slots",
            ));
        }
        if let Some(conf) = out_confidences.as_deref()
            && conf.len() < out_draft_tokens.len()
        {
            return Err(AbiError::InvalidArgument(
                "out_confidences shorter than out_draft_tokens",
            ));
        }
        let num_slots = u32::try_from(n)
            .map_err(|_| AbiError::InvalidArgument("num_slots exceeds u32::MAX"))?;
        let out_tokens_cap = u32::try_from(out_draft_tokens.len())
            .map_err(|_| AbiError::InvalidArgument("out_tokens_cap exceeds u32::MAX"))?;
        let raw_in = SfDraftProposeInput {
            struct_size: size_of::<SfDraftProposeInput>() as u32,
            abi_version: SF_ABI_VERSION,
            num_slots,
            flags,
            slot_ids: slot_ids.as_ptr(),
            pos_offsets: pos_offsets.as_ptr(),
            anchor_tokens: anchor_tokens.as_ptr(),
            target_widths: target_widths.as_ptr(),
        };
        let mut raw_out = SfDraftProposeOutput {
            struct_size: size_of::<SfDraftProposeOutput>() as u32,
            abi_version: SF_ABI_VERSION,
            out_tokens_cap,
            _pad0: 0,
            out_draft_tokens: out_draft_tokens.as_mut_ptr(),
            out_widths: out_widths.as_mut_ptr(),
            out_confidences: out_confidences.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr),
        };
        // SAFETY: All slices stay valid for the duration of `draft_propose_sampled`.
        let status = unsafe {
            f(
                self.core.raw.as_ptr(),
                self.raw.as_ptr(),
                &raw_in,
                slot_sampling.as_ptr(),
                &mut raw_out,
            )
        };
        self.core.check(status)
    }
}

impl Drop for DrafterHandle {
    fn drop(&mut self) {
        if let Some(destroy) = self.core.library.vtable().draft_destroy {
            // SAFETY: `self.core` stays alive until after this `Drop::drop` finishes.
            unsafe { destroy(self.core.raw.as_ptr(), self.raw.as_ptr()) };
        }
    }
}

/// Engine-thread-exclusive (`!Send`, `!Sync`) RAII handle to a pre-encoded vision span.
pub struct VisionSpanHandle {
    pub(crate) raw: NonNull<SfVisionSpan>,
    pub(crate) core: Rc<CoreInner>,
}

impl VisionSpanHandle {
    /// Raw opaque span pointer for passing inside `StepInputView.vision_spans`.
    #[must_use]
    pub const fn as_raw(&self) -> *mut SfVisionSpan {
        self.raw.as_ptr()
    }
}

impl Drop for VisionSpanHandle {
    fn drop(&mut self) {
        if let Some(free_fn) = self.core.library.vtable().vision_span_free {
            // SAFETY: `self.core` stays alive until after this `Drop::drop` finishes.
            unsafe { free_fn(self.core.raw.as_ptr(), self.raw.as_ptr()) };
        }
    }
}
