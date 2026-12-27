//! Content-addressed prefix cache with hybrid-SSM slot cloning, vision disambiguation,
//! tiered accounting, spill/restore, and LRU eviction before `SF_ERR_NO_FREE_SLOTS`.

use crate::executor::{DirectSlotExecutor, KvSlotExecutor};
pub use crate::prefix_key::{
    CachedPrefixInfo, PrefixCacheConfig, PrefixKey, PrefixMatch, common_prefix_len_with_vision,
};
use crate::{KvBlockId, KvTier, TierUsage, VisionHashSpan};
use rk_abi::{
    AbiError, CoreHandle, DrafterHandle, SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB,
    SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT, StatusCode,
};
use rk_telemetry::MetricsRegistry;

struct CachedPrefixEntry {
    key: PrefixKey,
    cache_slot: u32,
    first_greedy_token: u32,
    tier: KvTier,
    estimated_bytes: u64,
    hit_count: u64,
    last_used_tick: u64,
}

/// Content-addressed logical prefix cache managing core CoW/hybrid-SSM slots and LRU eviction.
pub struct PrefixCache {
    config: PrefixCacheConfig,
    entries: Vec<CachedPrefixEntry>,
    tick: u64,
    usage: TierUsage,
}

impl PrefixCache {
    #[must_use]
    pub fn new(config: PrefixCacheConfig) -> Self {
        Self {
            config,
            entries: Vec::new(),
            tick: 0,
            usage: TierUsage::default(),
        }
    }

    #[must_use]
    pub const fn config(&self) -> &PrefixCacheConfig {
        &self.config
    }

    #[must_use]
    pub const fn usage(&self) -> TierUsage {
        self.usage
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Snapshot metadata of all cached prefix entries.
    #[must_use]
    pub fn entries(&self) -> Vec<CachedPrefixInfo> {
        self.entries
            .iter()
            .map(|e| CachedPrefixInfo {
                cache_slot: e.cache_slot,
                seq_len: e.key.tokens.len(),
                first_greedy_token: e.first_greedy_token,
                content_id: e.key.content_id,
                tier: e.tier,
                estimated_bytes: e.estimated_bytes,
                hit_count: e.hit_count,
                last_used_tick: e.last_used_tick,
            })
            .collect()
    }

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

    /// Generic executor form of [`Self::alloc_slot_with_eviction`] (supports multi-rank lockstep).
    pub fn alloc_slot_with_eviction_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<u32, AbiError> {
        loop {
            match exec.slot_alloc() {
                Ok(slot_id) => return Ok(slot_id),
                Err(AbiError::Status {
                    code: StatusCode::NoFreeSlots,
                    ..
                }) => {
                    if !self.evict_lru_exec(exec, None, metrics)? {
                        return Err(AbiError::Status {
                            code: StatusCode::NoFreeSlots,
                            message: "no free slots after evicting all cached prefixes".to_string(),
                        });
                    }
                }
                Err(err) => return Err(err),
            }
        }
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

    /// Generic executor form of [`Self::clone_prefix_slot`] (supports multi-rank lockstep).
    pub fn clone_prefix_slot_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        tokens: &[u32],
        vision_spans: &[VisionHashSpan],
        allow_exact_match: bool,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<Option<PrefixMatch>, AbiError> {
        if !self.config.supports_slot_cow || tokens.len() < self.config.min_prefix_tokens {
            if let Some(m) = metrics {
                m.record_prefix_miss();
            }
            return Ok(None);
        }
        if let Some(desc) = exec.drafter_desc() {
            let flags = desc.drafter_flags;
            let supports_clone = (flags & SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT) != 0;
            let requires_absorb = (flags & SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB) != 0;
            if !supports_clone && requires_absorb {
                if let Some(m) = metrics {
                    m.record_prefix_miss();
                }
                return Ok(None);
            }
        }

        let mut canon_vision = vision_spans.to_vec();
        canon_vision.sort_unstable();
        let max_non_exact = tokens.len().saturating_sub(1);
        if !allow_exact_match && max_non_exact < self.config.min_prefix_tokens {
            if let Some(m) = metrics {
                m.record_prefix_miss();
            }
            return Ok(None);
        }

        let page = self.config.kv_page_tokens.max(1) as usize;
        let mut best: Option<(usize, usize, u64, bool)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let entry_len = entry.key.tokens.len();
            let full_common = common_prefix_len_with_vision(
                &entry.key.tokens,
                &entry.key.vision_spans,
                tokens,
                &canon_vision,
            );
            let is_exact = allow_exact_match
                && entry_len == tokens.len()
                && full_common == entry_len
                && entry.key.vision_spans == canon_vision;

            let matchable = if is_exact {
                entry_len
            } else {
                let raw_common = full_common.min(max_non_exact);
                if self.config.hybrid_ssm {
                    if raw_common == entry_len && entry_len >= self.config.min_prefix_tokens {
                        entry_len
                    } else {
                        0
                    }
                } else if raw_common == entry_len {
                    raw_common
                } else {
                    (raw_common / page) * page
                }
            };

            if matchable < self.config.min_prefix_tokens {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, best_len, best_tick, best_exact)) => {
                    matchable > best_len
                        || (matchable == best_len && is_exact && !best_exact)
                        || (matchable == best_len
                            && is_exact == best_exact
                            && entry.last_used_tick > best_tick)
                }
            };
            if replace {
                best = Some((idx, matchable, entry.last_used_tick, is_exact));
            }
        }

        let Some((mut entry_idx, matched_tokens, _, exact_prompt_match)) = best else {
            if let Some(m) = metrics {
                m.record_prefix_miss();
            }
            return Ok(None);
        };
        debug_assert!(
            exact_prompt_match || matched_tokens < tokens.len(),
            "non-exact prefix match must leave at least 1 unprefilled token"
        );

        let src_slot = self.entries[entry_idx].cache_slot;
        if self.entries[entry_idx].tier != KvTier::Device {
            exec.slot_restore(src_slot)?;
            self.move_entry_tier(entry_idx, KvTier::Device);
            if let Some(m) = metrics {
                m.record_prefix_restore();
            }
        }

        let dst_slot_id = loop {
            match exec.slot_clone_cow(src_slot, matched_tokens as u32) {
                Ok(dst) => break dst,
                Err(AbiError::Status {
                    code: StatusCode::NoFreeSlots,
                    ..
                }) => {
                    if !self.evict_lru_exec(exec, Some(src_slot), metrics)? {
                        return Err(AbiError::Status {
                            code: StatusCode::NoFreeSlots,
                            message: "no free slots to clone matched prefix".to_string(),
                        });
                    }
                    entry_idx = self
                        .entries
                        .iter()
                        .position(|e| e.cache_slot == src_slot)
                        .expect("excluded source slot must remain cached");
                }
                Err(AbiError::Status {
                    code: StatusCode::StateNotReplayable,
                    ..
                }) => {
                    if let Some(m) = metrics {
                        m.record_prefix_miss();
                    }
                    return Ok(None);
                }
                Err(err) => return Err(err),
            }
        };

        if let Some(desc) = exec.drafter_desc() {
            if (desc.drafter_flags & SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT) != 0 {
                if let Err(err) =
                    exec.draft_clone_slot(src_slot, dst_slot_id, matched_tokens as u32)
                {
                    let _ = exec.slot_free(dst_slot_id);
                    return Err(err);
                }
            } else {
                let _ = exec.draft_reset_slot(dst_slot_id);
            }
        }

        self.tick += 1;
        let entry = &mut self.entries[entry_idx];
        entry.last_used_tick = self.tick;
        entry.hit_count += 1;
        let first_greedy_token = if exact_prompt_match {
            Some(entry.first_greedy_token)
        } else {
            None
        };
        let cache_block_id = entry.key.content_id;

        if let Some(m) = metrics {
            m.record_prefix_hit(matched_tokens as u64);
        }

        Ok(Some(PrefixMatch {
            dst_slot_id,
            matched_tokens,
            exact_prompt_match,
            first_greedy_token,
            cache_block_id,
        }))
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

    /// Generic executor form of [`Self::cache_post_prefill`] (supports multi-rank lockstep).
    #[allow(clippy::too_many_arguments)]
    pub fn cache_post_prefill_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        src_slot_id: u32,
        tokens: &[u32],
        vision_spans: &[VisionHashSpan],
        first_greedy_token: u32,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<Option<KvBlockId>, AbiError> {
        if !self.config.supports_slot_cow
            || self.config.max_cached_slots == 0
            || tokens.len() < self.config.min_prefix_tokens
        {
            return Ok(None);
        }

        let key = PrefixKey::new(tokens, vision_spans, self.config.kv_page_tokens);
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.key.tokens == key.tokens && e.key.vision_spans == key.vision_spans)
        {
            self.tick += 1;
            existing.last_used_tick = self.tick;
            existing.first_greedy_token = first_greedy_token;
            return Ok(Some(existing.key.content_id));
        }

        let estimated_bytes = (tokens.len() as u64).saturating_mul(self.config.bytes_per_token);

        while self.entries.len() >= self.config.max_cached_slots {
            if !self.evict_lru_exec(exec, None, metrics)? {
                break;
            }
        }
        while self.config.budget.device_bytes > 0
            && self.usage.device_bytes_used.saturating_add(estimated_bytes)
                > self.config.budget.device_bytes
        {
            let freed = self.spill_lru_exec(exec, None, metrics)?;
            if !freed && !self.evict_lru_exec(exec, None, metrics)? {
                break;
            }
        }

        let cache_slot = loop {
            match exec.slot_clone_cow(src_slot_id, tokens.len() as u32) {
                Ok(slot) => break slot,
                Err(AbiError::Status {
                    code: StatusCode::NoFreeSlots,
                    ..
                }) => {
                    if !self.evict_lru_exec(exec, None, metrics)? {
                        return Ok(None);
                    }
                }
                Err(AbiError::Status {
                    code: StatusCode::StateNotReplayable,
                    ..
                }) => return Ok(None),
                Err(err) => return Err(err),
            }
        };

        if let Some(desc) = exec.drafter_desc()
            && (desc.drafter_flags & SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT) != 0
            && exec
                .draft_clone_slot(src_slot_id, cache_slot, tokens.len() as u32)
                .is_err()
        {
            let _ = exec.slot_free(cache_slot);
            return Ok(None);
        }

        self.tick += 1;
        let content_id = key.content_id;
        let blocks = key.page_blocks.len();
        let seq_len = key.tokens.len();
        self.entries.push(CachedPrefixEntry {
            key,
            cache_slot,
            first_greedy_token,
            tier: KvTier::Device,
            estimated_bytes,
            hit_count: 0,
            last_used_tick: self.tick,
        });
        self.usage.device_bytes_used = self.usage.device_bytes_used.saturating_add(estimated_bytes);
        self.usage.cached_entries += 1;
        self.usage.cached_tokens += seq_len;
        self.usage.cached_blocks += blocks;
        Ok(Some(content_id))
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

        let victim_slot = self.entries[victim_idx].cache_slot;
        exec.slot_free(victim_slot)?;
        let victim = self.entries.remove(victim_idx);
        let _ = exec.draft_reset_slot(victim.cache_slot);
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
        Ok(true)
    }

    /// Spill the least-recently-used `Device`-tier cached entry to `Nvme` or `HostRam`.
    pub fn spill_lru(
        &mut self,
        core: &mut CoreHandle,
        exclude_slot: Option<u32>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<bool, AbiError> {
        let mut exec = DirectSlotExecutor {
            core,
            drafter: None,
        };
        self.spill_lru_exec(&mut exec, exclude_slot, metrics)
    }

    /// Generic executor form of [`Self::spill_lru`] (supports multi-rank lockstep).
    pub fn spill_lru_exec<E: KvSlotExecutor>(
        &mut self,
        exec: &mut E,
        exclude_slot: Option<u32>,
        metrics: Option<&MetricsRegistry>,
    ) -> Result<bool, AbiError> {
        if !self.config.supports_slot_spill {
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
        let target_tier = if self.config.budget.nvme_bytes > 0
            && self.usage.nvme_bytes_used.saturating_add(victim_bytes)
                <= self.config.budget.nvme_bytes
        {
            KvTier::Nvme
        } else if self.config.budget.host_ram_bytes > 0
            && self.usage.host_ram_bytes_used.saturating_add(victim_bytes)
                <= self.config.budget.host_ram_bytes
        {
            KvTier::HostRam
        } else {
            return Ok(false);
        };

        let slot = self.entries[victim_idx].cache_slot;
        exec.slot_spill(slot)?;
        self.move_entry_tier(victim_idx, target_tier);
        if let Some(m) = metrics {
            m.record_prefix_spill();
        }
        Ok(true)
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

    /// Generic executor form of [`Self::clear`] (supports multi-rank lockstep).
    pub fn clear_exec<E: KvSlotExecutor>(&mut self, exec: &mut E) -> Result<(), AbiError> {
        while let Some(entry) = self.entries.pop() {
            exec.slot_free(entry.cache_slot)?;
            let _ = exec.draft_reset_slot(entry.cache_slot);
        }
        self.usage = TierUsage::default();
        Ok(())
    }

    fn move_entry_tier(&mut self, idx: usize, new_tier: KvTier) {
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

    fn adjust_tier_bytes(&mut self, tier: KvTier, bytes: u64, add: bool) {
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
