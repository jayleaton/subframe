//! Eviction, quarantine, spill, clear, and tier-accounting helpers for [`crate::PrefixCache`].

use crate::executor::KvSlotExecutor;
use crate::prefix_cache::{CachedPrefixEntry, PrefixCache};
use crate::{KvTier, PrefixMatch};
use rk_abi::{AbiError, SF_DRAFTER_FLAG_SUPPORTS_SPILL, StatusCode};
use rk_telemetry::MetricsRegistry;

impl PrefixCache {
    /// Generic executor form of [`Self::evict_lru`] (supports multi-rank lockstep).
    pub fn evict_lru_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        exclude_slot: Option<u32>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<bool, AbiError> {
        let Some((victim_idx, _)) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| Some(e.cache_slot) != exclude_slot)
            .min_by_key(|(_, e)| e.last_used_tick)
        else {
            return Ok(false);
        };

        self.evict_entry_exec(exec, victim_idx, metrics)?;
        Ok(true)
    }

    pub(crate) fn evict_entry_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        victim_idx: usize,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<(), AbiError> {
        let victim_slot = self.entries[victim_idx].cache_slot;
        exec.slot_free(victim_slot)?;
        let victim = self.entries.remove(victim_idx);
        if victim.tier != KvTier::Device {
            self.spill_store.on_evict(&victim.spill_record());
        }
        let _ = exec.draft_reset_slot(victim.cache_slot);
        self.remove_entry_accounting(&victim, metrics);
        Ok(())
    }

    pub(crate) fn quarantine_on_recoverable_err<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        entry_idx: usize,
        err: AbiError,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<Option<PrefixMatch>, AbiError> {
        if matches!(
            err.status_code(),
            Some(StatusCode::Backend | StatusCode::Internal)
        ) {
            return Err(err);
        }
        let victim = self.entries.remove(entry_idx);
        if victim.tier != KvTier::Device {
            self.spill_store.on_evict(&victim.spill_record());
        }
        self.remove_entry_accounting(&victim, metrics);
        if let Err(free_err) = exec.slot_free(victim.cache_slot)
            && matches!(
                free_err.status_code(),
                Some(StatusCode::Backend | StatusCode::Internal)
            )
        {
            return Err(free_err);
        }
        let _ = exec.draft_reset_slot(victim.cache_slot);
        if let Some(m) = metrics {
            m.record_prefix_miss();
        }
        Ok(None)
    }

    pub(crate) fn remove_entry_accounting(
        &mut self,
        victim: &CachedPrefixEntry,
        metrics: Option<&MetricsRegistry>,
    ) {
        self.adjust_tier_bytes(victim.tier, victim.estimated_bytes, false);
        if victim.tier != KvTier::Device {
            self.usage.spilled_entries = self.usage.spilled_entries.saturating_sub(1);
        }
        self.usage.cached_entries = self.usage.cached_entries.saturating_sub(1);
        self.usage.cached_tokens = self
            .usage
            .cached_tokens
            .saturating_sub(victim.key.tokens.len());
        self.usage.cached_blocks = self
            .usage
            .cached_blocks
            .saturating_sub(victim.key.page_blocks.len());
        if let Some(m) = metrics {
            m.record_prefix_eviction();
        }
    }

    /// Generic executor form of [`Self::spill_lru`] (supports multi-rank lockstep).
    pub fn spill_lru_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        exclude_slot: Option<u32>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<bool, AbiError> {
        if !self.spill_store.can_spill(&self.config) {
            return Ok(false);
        }
        let Some((victim_idx, _)) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tier == KvTier::Device && Some(e.cache_slot) != exclude_slot)
            .min_by_key(|(_, e)| e.last_used_tick)
        else {
            return Ok(false);
        };

        let victim_bytes = self.entries[victim_idx].estimated_bytes;
        let Some(target_tier) =
            self.spill_store
                .select_spill_tier(&self.config, self.usage, victim_bytes)
        else {
            return Ok(false);
        };
        if target_tier == KvTier::Device {
            return Ok(false);
        }

        let victim_slot = self.entries[victim_idx].cache_slot;
        let drafter_synced = self.entries[victim_idx].drafter_synced;
        let record = self.entries[victim_idx].spill_record();
        self.spill_store.spill(&record, target_tier, exec)?;
        if let Some(desc) = exec.drafter_desc() {
            if drafter_synced && (desc.drafter_flags & SF_DRAFTER_FLAG_SUPPORTS_SPILL) != 0 {
                if let Err(err) = exec.draft_spill_slot(victim_slot) {
                    let mut rollback_record = self.entries[victim_idx].spill_record();
                    rollback_record.tier = target_tier;
                    if self.spill_store.restore(&rollback_record, exec).is_err() {
                        self.move_entry_tier(victim_idx, target_tier);
                        let _ = exec.draft_reset_slot(victim_slot);
                        self.entries[victim_idx].drafter_synced = false;
                    }
                    return Err(err);
                }
            } else {
                let _ = exec.draft_reset_slot(victim_slot);
                self.entries[victim_idx].drafter_synced = false;
            }
        }
        self.move_entry_tier(victim_idx, target_tier);
        if let Some(m) = metrics {
            m.record_prefix_spill();
        }
        Ok(true)
    }

    /// Generic executor form of [`Self::clear`] (supports multi-rank lockstep).
    pub fn clear_exec<E: KvSlotExecutor>(&mut self, exec: &mut E) -> Result<(), AbiError> {
        while let Some(entry) = self.entries.pop() {
            if entry.tier != KvTier::Device {
                self.spill_store.on_evict(&entry.spill_record());
            }
            exec.slot_free(entry.cache_slot)?;
            let _ = exec.draft_reset_slot(entry.cache_slot);
        }
        self.usage = crate::TierUsage::default();
        Ok(())
    }

    pub(crate) fn move_entry_tier(&mut self, idx: usize, new_tier: KvTier) {
        let old_tier = self.entries[idx].tier;
        if old_tier == new_tier {
            return;
        }
        let bytes = self.entries[idx].estimated_bytes;
        self.adjust_tier_bytes(old_tier, bytes, false);
        self.adjust_tier_bytes(new_tier, bytes, true);
        if old_tier == KvTier::Device && new_tier != KvTier::Device {
            self.usage.spilled_entries += 1;
        } else if old_tier != KvTier::Device && new_tier == KvTier::Device {
            self.usage.spilled_entries = self.usage.spilled_entries.saturating_sub(1);
        }
        self.entries[idx].tier = new_tier;
    }

    pub(crate) fn adjust_tier_bytes(&mut self, tier: KvTier, bytes: u64, add: bool) {
        let target = match tier {
            KvTier::Device => &mut self.usage.device_bytes_used,
            KvTier::HostRam => &mut self.usage.host_ram_bytes_used,
            KvTier::Nvme => &mut self.usage.nvme_bytes_used,
        };
        *target = if add {
            target.saturating_add(bytes)
        } else {
            target.saturating_sub(bytes)
        };
    }
}
