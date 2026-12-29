//! Monomorphized slot/drafter execution seam for [`crate::PrefixCache`].
//!
//! Allows `PrefixCache` to drive either a direct single-rank `(CoreHandle, Option<DrafterHandle>)`
//! or a distributed multi-rank coordinator in lockstep without dynamic dispatch.

use crate::{KvBlockId, PrefixCache, PrefixMatch, VisionHashSpan};
use rk_abi::{AbiError, CoreHandle, DrafterHandle, SfDrafterDesc};
use rk_telemetry::MetricsRegistry;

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
    fn draft_spill_slot(&mut self, slot_id: u32) -> Result<(), AbiError>;
    fn draft_restore_slot(&mut self, slot_id: u32) -> Result<(), AbiError>;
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

    #[inline]
    fn draft_spill_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(d) = self.drafter.as_deref_mut() {
            d.spill_slot(slot_id)
        } else {
            Ok(())
        }
    }

    #[inline]
    fn draft_restore_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(d) = self.drafter.as_deref_mut() {
            d.restore_slot(slot_id)
        } else {
            Ok(())
        }
    }
}

impl PrefixCache {
    /// Allocate a fresh core slot, evicting LRU cached prefix slots before surfacing `NoFreeSlots`.
    pub fn alloc_slot_with_eviction(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<u32, AbiError> {
        let mut exec = DirectSlotExecutor { core, drafter };
        self.alloc_slot_with_eviction_exec(&mut exec, metrics)
    }

    /// Match `(tokens, vision_spans)` against cached prefixes and clone the best matching slot.
    pub fn clone_prefix_slot(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
        tokens: &[u32],
        vision_spans: &[VisionHashSpan],
        allow_exact_match: bool,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<Option<PrefixMatch>, AbiError> {
        let mut exec = DirectSlotExecutor { core, drafter };
        self.clone_prefix_slot_exec(&mut exec, tokens, vision_spans, allow_exact_match, metrics)
    }

    /// Snapshot `(cache_slot, first_greedy_token)` immediately after a prompt finishes prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn cache_post_prefill(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
        src_slot_id: u32,
        tokens: &[u32],
        vision_spans: &[VisionHashSpan],
        first_greedy_token: u32,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<Option<KvBlockId>, AbiError> {
        let mut exec = DirectSlotExecutor { core, drafter };
        self.cache_post_prefill_exec(
            &mut exec,
            src_slot_id,
            tokens,
            vision_spans,
            first_greedy_token,
            metrics,
        )
    }

    /// Evict the least-recently-used cached prefix entry (excluding `exclude_slot`), freeing its slot.
    pub fn evict_lru(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
        exclude_slot: Option<u32>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<bool, AbiError> {
        let mut exec = DirectSlotExecutor { core, drafter };
        self.evict_lru_exec(&mut exec, exclude_slot, metrics)
    }

    /// Spill the least-recently-used `Device`-tier cached entry to `Nvme` or `HostRam`.
    pub fn spill_lru(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
        exclude_slot: Option<u32>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<bool, AbiError> {
        let mut exec = DirectSlotExecutor { core, drafter };
        self.spill_lru_exec(&mut exec, exclude_slot, metrics)
    }

    /// Free every cached prefix slot cleanly on engine shutdown or cache flush.
    pub fn clear(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
    ) -> Result<(), AbiError> {
        let mut exec = DirectSlotExecutor { core, drafter };
        self.clear_exec(&mut exec)
    }
}
