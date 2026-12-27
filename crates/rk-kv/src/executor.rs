//! Monomorphized slot/drafter execution seam for [`crate::PrefixCache`].
//!
//! Allows `PrefixCache` to drive either a direct single-rank `(CoreHandle, Option<DrafterHandle>)`
//! or a distributed multi-rank coordinator in lockstep without dynamic dispatch.

use rk_abi::{AbiError, CoreHandle, DrafterHandle, SfDrafterDesc};

/// Core slot and optional drafter lifecycle operations driven by [`crate::PrefixCache`].
pub trait KvSlotExecutor {
    fn slot_alloc(&mut self) -> Result<u32, AbiError>;
    fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError>;
    fn slot_clone_cow(&mut self, src_slot_id: u32, prefix_tokens: u32) -> Result<u32, AbiError>;
    fn slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError>;
    fn slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError>;
    fn drafter_desc(&self) -> Option<&SfDrafterDesc>;
    fn draft_clone_slot(
        &mut self,
        src_slot_id: u32,
        dst_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<(), AbiError>;
    fn draft_reset_slot(&mut self, slot_id: u32) -> Result<(), AbiError>;
}

/// Direct single-rank adapter pairing `&mut CoreHandle` and optional `&mut DrafterHandle`.
pub(crate) struct DirectSlotExecutor<'a> {
    pub(crate) core: &'a mut CoreHandle,
    pub(crate) drafter: Option<&'a mut DrafterHandle>,
}

impl KvSlotExecutor for DirectSlotExecutor<'_> {
    #[inline]
    fn slot_alloc(&mut self) -> Result<u32, AbiError> {
        self.core.slot_alloc()
    }

    #[inline]
    fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.core.slot_free(slot_id)
    }

    #[inline]
    fn slot_clone_cow(&mut self, src_slot_id: u32, prefix_tokens: u32) -> Result<u32, AbiError> {
        self.core.slot_clone_cow(src_slot_id, prefix_tokens)
    }

    #[inline]
    fn slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.core.slot_spill(slot_id)
    }

    #[inline]
    fn slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.core.slot_restore(slot_id)
    }

    #[inline]
    fn drafter_desc(&self) -> Option<&SfDrafterDesc> {
        self.drafter.as_deref().map(DrafterHandle::desc)
    }

    #[inline]
    fn draft_clone_slot(
        &mut self,
        src_slot_id: u32,
        dst_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        if let Some(d) = self.drafter.as_deref_mut() {
            d.clone_slot(src_slot_id, dst_slot_id, prefix_tokens)
        } else {
            Ok(())
        }
    }

    #[inline]
    fn draft_reset_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(d) = self.drafter.as_deref_mut() {
            d.reset_slot(slot_id)
        } else {
            Ok(())
        }
    }
}
