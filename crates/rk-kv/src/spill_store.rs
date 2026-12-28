//! Pluggable KV spill / prefix store port (`KvSpillStore`) and shipped core-delegating adapter.
//!
//! Model cores keep their internal KV/state layout 100% opaque behind `slot_id`. This port lets
//! embeddings customize where and how prefix slots are spilled, restored, and accounted for
//! (e.g. NVMe ring buffer, RDMA remote prefix pool, or custom tiering policy) without modifying
//! `rk-kv` or `rk-scheduler`.

use crate::executor::KvSlotExecutor;
use crate::{KvBlockId, KvTier, PrefixCacheConfig, TierUsage};
use rk_abi::AbiError;

/// Read-only metadata describing a cached prefix entry undergoing spill, restore, or eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSpillRecord<'a> {
    pub slot_id: u32,
    pub content_id: KvBlockId,
    pub seq_len: usize,
    pub estimated_bytes: u64,
    pub tier: KvTier,
    pub page_blocks: &'a [KvBlockId],
}

/// Core-level slot spill/restore hooks exposed to [`KvSpillStore`] adapters.
///
/// Implemented automatically for every [`KvSlotExecutor`], covering both single-rank
/// `CoreHandle` and multi-rank lockstep `CoreCluster`.
pub trait KvSlotSpillOps {
    fn core_slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError>;
    fn core_slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError>;
}

impl<E: KvSlotExecutor> KvSlotSpillOps for E {
    #[inline]
    fn core_slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.slot_spill(slot_id)
    }

    #[inline]
    fn core_slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.slot_restore(slot_id)
    }
}

/// Port for KV prefix cache spill/restore storage backends.
///
/// The default [`CoreKvSpillStore`] adapter delegates spill/restore directly to the model core's
/// C11 ABI `slot_spill` / `slot_restore` hooks and selects `Nvme` before `HostRam` according to
/// `PrefixCacheConfig::budget`. Custom adapters can wrap core hooks with external indexing/RDMA
/// storage, enforce custom tiering rules, or provide out-of-core spill storage.
pub trait KvSpillStore: Send + Sync {
    /// Whether this store can accept spills for `config`.
    fn can_spill(&self, config: &PrefixCacheConfig) -> bool {
        config.supports_slot_spill
    }

    /// Choose the destination tier (`Nvme` or `HostRam`) for a spill candidate, or `None` to
    /// decline spilling and fall back to LRU eviction.
    fn select_spill_tier(
        &self,
        config: &PrefixCacheConfig,
        usage: TierUsage,
        estimated_bytes: u64,
    ) -> Option<KvTier> {
        if config.budget.nvme_bytes > 0
            && usage.nvme_bytes_used.saturating_add(estimated_bytes) <= config.budget.nvme_bytes
        {
            Some(KvTier::Nvme)
        } else if config.budget.host_ram_bytes > 0
            && usage.host_ram_bytes_used.saturating_add(estimated_bytes)
                <= config.budget.host_ram_bytes
        {
            Some(KvTier::HostRam)
        } else {
            None
        }
    }

    /// Spill a `Device`-tier cached prefix entry to `target_tier`.
    fn spill(
        &self,
        record: &KvSpillRecord<'_>,
        target_tier: KvTier,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError>;

    /// Restore a previously spilled prefix entry back to `KvTier::Device`.
    fn restore(
        &self,
        record: &KvSpillRecord<'_>,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError>;

    /// Notification invoked when a non-`Device` (spilled) prefix entry is evicted, quarantined,
    /// or cleared so external stores can reclaim remote/disk artifacts.
    fn on_evict(&self, _record: &KvSpillRecord<'_>) {}
}

/// Default [`KvSpillStore`] adapter delegating spill/restore directly to the model core's C11 ABI
/// `slot_spill` and `slot_restore` hooks.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoreKvSpillStore;

impl KvSpillStore for CoreKvSpillStore {
    #[inline]
    fn spill(
        &self,
        record: &KvSpillRecord<'_>,
        _target_tier: KvTier,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        core_ops.core_slot_spill(record.slot_id)
    }

    #[inline]
    fn restore(
        &self,
        record: &KvSpillRecord<'_>,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        core_ops.core_slot_restore(record.slot_id)
    }
}
