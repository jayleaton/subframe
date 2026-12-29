//! Tests proving the `KvSpillStore` port can replace tier selection, spill/restore storage,
//! and eviction notifications without modifying `PrefixCache`.

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, SF_STEP_PREFILL, StepInputView,
    StepOutputView, WeightLoadConfig,
};
use rk_kv::{
    KvBlockId, KvBudget, KvSlotSpillOps, KvSpillRecord, KvSpillStore, KvTier, PrefixCache,
    PrefixCacheConfig, TierUsage,
};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

fn prefill_tokens(core: &mut CoreHandle, slot: u32, tokens: &[u32]) -> u32 {
    let mut first = [0u32; 1];
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: 0,
            top_k: 0,
            slot_ids: &[slot],
            pos_offsets: &[0],
            row_counts: &[tokens.len() as u32],
            token_ids: tokens,
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut first),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("prefill");
    first[0]
}

fn mock_core(max_slots: u32) -> CoreHandle {
    // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock lib");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: max_slots,
            max_seq_len: 128,
            ..Default::default()
        },
    )
    .expect("create core");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load weights");
    core
}

#[derive(Default)]
struct RecordingSpillStore {
    spilled: Mutex<HashSet<(u32, KvBlockId)>>,
    restored_slots: Mutex<Vec<u32>>,
    evicted_slots: Mutex<Vec<u32>>,
    prefer_host_ram: bool,
    force_out_of_core: bool,
}

impl KvSpillStore for RecordingSpillStore {
    fn can_spill(&self, config: &PrefixCacheConfig) -> bool {
        self.force_out_of_core || config.supports_slot_spill
    }

    fn select_spill_tier(
        &self,
        config: &PrefixCacheConfig,
        usage: TierUsage,
        estimated_bytes: u64,
    ) -> Option<KvTier> {
        if self.prefer_host_ram {
            if config.budget.host_ram_bytes > 0
                && usage.host_ram_bytes_used.saturating_add(estimated_bytes)
                    <= config.budget.host_ram_bytes
            {
                return Some(KvTier::HostRam);
            }
            if config.budget.nvme_bytes > 0
                && usage.nvme_bytes_used.saturating_add(estimated_bytes) <= config.budget.nvme_bytes
            {
                return Some(KvTier::Nvme);
            }
            return None;
        }
        if config.budget.nvme_bytes > 0
            && usage.nvme_bytes_used.saturating_add(estimated_bytes) <= config.budget.nvme_bytes
        {
            Some(KvTier::Nvme)
        } else {
            None
        }
    }

    fn spill(
        &self,
        record: &KvSpillRecord<'_>,
        _target_tier: KvTier,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        assert!(!record.page_blocks.is_empty());
        if !self.force_out_of_core {
            core_ops.core_slot_spill(record.slot_id)?;
        }
        self.spilled
            .lock()
            .unwrap()
            .insert((record.slot_id, record.content_id));
        Ok(())
    }

    fn restore(
        &self,
        record: &KvSpillRecord<'_>,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        if !self.force_out_of_core {
            core_ops.core_slot_restore(record.slot_id)?;
        }
        self.spilled
            .lock()
            .unwrap()
            .remove(&(record.slot_id, record.content_id));
        self.restored_slots.lock().unwrap().push(record.slot_id);
        Ok(())
    }

    fn on_evict(&self, record: &KvSpillRecord<'_>) {
        self.spilled
            .lock()
            .unwrap()
            .remove(&(record.slot_id, record.content_id));
        self.evicted_slots.lock().unwrap().push(record.slot_id);
    }
}

#[test]
fn custom_kv_spill_store_controls_tier_spill_restore_and_evict_hooks() {
    let mut core = mock_core(8);
    let store = Arc::new(RecordingSpillStore {
        prefer_host_ram: true,
        ..Default::default()
    });
    let cfg = PrefixCacheConfig {
        budget: KvBudget {
            device_bytes: 16 * 64,
            host_ram_bytes: 64 * 64,
            nvme_bytes: 64 * 64,
        },
        kv_page_tokens: 4,
        max_cached_slots: 4,
        bytes_per_token: 64,
        hybrid_ssm: false,
        supports_slot_cow: true,
        supports_slot_spill: true,
        min_prefix_tokens: 2,
    };
    let mut cache = PrefixCache::with_spill_store(cfg, Arc::clone(&store) as Arc<dyn KvSpillStore>);

    let s1 = core.slot_alloc().expect("s1");
    let p1 = vec![10, 11, 12, 13, 14, 15, 16, 17]; // 8 * 64 = 512 bytes
    let g1 = prefill_tokens(&mut core, s1, &p1);
    assert!(
        cache
            .cache_post_prefill(&mut core, None, s1, &p1, &[], g1, None)
            .expect("cache p1")
            .is_some()
    );
    core.slot_free(s1).expect("free s1");

    // Second prompt exceeds device_bytes (512 + 768 > 1024), forcing spill of p1 into HostRam.
    let s2 = core.slot_alloc().expect("s2");
    let p2 = vec![20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]; // 12 * 64 = 768 bytes
    let g2 = prefill_tokens(&mut core, s2, &p2);
    assert!(
        cache
            .cache_post_prefill(&mut core, None, s2, &p2, &[], g2, None)
            .expect("cache p2")
            .is_some()
    );
    core.slot_free(s2).expect("free s2");

    assert_eq!(cache.usage().spilled_entries, 1);
    assert_eq!(cache.usage().host_ram_bytes_used, 512);
    assert_eq!(cache.usage().nvme_bytes_used, 0);
    assert_eq!(store.spilled.lock().unwrap().len(), 1);

    // Clone p1 triggers restore through the custom KvSpillStore.
    let hit = cache
        .clone_prefix_slot(&mut core, None, &p1, &[], true, None)
        .expect("clone p1")
        .expect("exact hit");
    assert!(hit.exact_prompt_match);
    assert_eq!(hit.first_greedy_token, Some(g1));
    assert_eq!(store.restored_slots.lock().unwrap().len(), 1);
    assert_eq!(cache.usage().spilled_entries, 0);
    core.slot_free(hit.dst_slot_id).expect("free clone");

    // Spill p2 explicitly, then clear cache and verify on_evict fires for the spilled entry.
    assert!(
        cache
            .spill_lru(&mut core, None, None, None)
            .expect("spill lru")
    );
    assert_eq!(cache.usage().spilled_entries, 1);
    cache.clear(&mut core, None).expect("clear");
    assert_eq!(store.evicted_slots.lock().unwrap().len(), 1);
    assert!(store.spilled.lock().unwrap().is_empty());
}

#[test]
fn out_of_core_kv_spill_store_works_without_core_slot_spill_capability() {
    let mut core = mock_core(8);
    let store = Arc::new(RecordingSpillStore {
        prefer_host_ram: false,
        force_out_of_core: true,
        ..Default::default()
    });
    let cfg = PrefixCacheConfig {
        budget: KvBudget {
            device_bytes: 8 * 64,
            host_ram_bytes: 0,
            nvme_bytes: 64 * 64,
        },
        kv_page_tokens: 4,
        max_cached_slots: 4,
        bytes_per_token: 64,
        hybrid_ssm: false,
        supports_slot_cow: true,
        supports_slot_spill: false,
        min_prefix_tokens: 2,
    };
    let mut cache = PrefixCache::with_spill_store(cfg, Arc::clone(&store) as Arc<dyn KvSpillStore>);

    let s1 = core.slot_alloc().expect("s1");
    let p1 = vec![1, 2, 3, 4, 5, 6];
    let g1 = prefill_tokens(&mut core, s1, &p1);
    assert!(
        cache
            .cache_post_prefill(&mut core, None, s1, &p1, &[], g1, None)
            .expect("cache p1")
            .is_some()
    );
    core.slot_free(s1).expect("free s1");

    assert!(cache.spill_lru(&mut core, None, None, None).expect("spill"));
    assert_eq!(cache.usage().nvme_bytes_used, 6 * 64);
    assert_eq!(store.spilled.lock().unwrap().len(), 1);

    let hit = cache
        .clone_prefix_slot(&mut core, None, &p1, &[], true, None)
        .expect("clone p1")
        .expect("hit");
    assert_eq!(hit.first_greedy_token, Some(g1));
    assert_eq!(store.restored_slots.lock().unwrap().len(), 1);
    core.slot_free(hit.dst_slot_id).expect("free clone");
    cache.clear(&mut core, None).expect("clear");
}

#[derive(Default)]
struct BogusDeviceTierSpillStore {
    spill_calls: std::sync::atomic::AtomicUsize,
}

impl KvSpillStore for BogusDeviceTierSpillStore {
    fn can_spill(&self, _config: &PrefixCacheConfig) -> bool {
        true
    }

    fn select_spill_tier(
        &self,
        _config: &PrefixCacheConfig,
        _usage: TierUsage,
        _estimated_bytes: u64,
    ) -> Option<KvTier> {
        // Invalid spill target: returning Device must never cause a spill call or infinite loop.
        Some(KvTier::Device)
    }

    fn spill(
        &self,
        _record: &KvSpillRecord<'_>,
        _target_tier: KvTier,
        _core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        self.spill_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn restore(
        &self,
        _record: &KvSpillRecord<'_>,
        _core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        Ok(())
    }
}

#[test]
fn spill_store_returning_device_tier_is_rejected_and_falls_back_to_eviction() {
    let mut core = mock_core(8);
    let store = Arc::new(BogusDeviceTierSpillStore::default());
    let cfg = PrefixCacheConfig {
        budget: KvBudget {
            device_bytes: 12 * 64,
            host_ram_bytes: 64 * 64,
            nvme_bytes: 0,
        },
        kv_page_tokens: 4,
        max_cached_slots: 4,
        bytes_per_token: 64,
        hybrid_ssm: false,
        supports_slot_cow: true,
        supports_slot_spill: true,
        min_prefix_tokens: 2,
    };
    let mut cache = PrefixCache::with_spill_store(cfg, Arc::clone(&store) as Arc<dyn KvSpillStore>);

    let s1 = core.slot_alloc().expect("s1");
    let p1 = vec![10, 11, 12, 13, 14, 15, 16, 17]; // 8 * 64 = 512 bytes
    let g1 = prefill_tokens(&mut core, s1, &p1);
    assert!(
        cache
            .cache_post_prefill(&mut core, None, s1, &p1, &[], g1, None)
            .expect("cache p1")
            .is_some()
    );
    core.slot_free(s1).expect("free s1");

    // Direct spill_lru must reject KvTier::Device and not call spill_store.spill().
    assert!(
        !cache
            .spill_lru(&mut core, None, None, None)
            .expect("spill lru")
    );
    assert_eq!(
        store.spill_calls.load(std::sync::atomic::Ordering::Relaxed),
        0
    );

    // Caching a second prompt over device_bytes must evict p1 instead of spinning forever.
    let s2 = core.slot_alloc().expect("s2");
    let p2 = vec![20, 21, 22, 23, 24, 25, 26, 27]; // 8 * 64 = 512 bytes (512 + 512 > 768)
    let g2 = prefill_tokens(&mut core, s2, &p2);
    assert!(
        cache
            .cache_post_prefill(&mut core, None, s2, &p2, &[], g2, None)
            .expect("cache p2")
            .is_some()
    );
    core.slot_free(s2).expect("free s2");

    assert_eq!(
        store.spill_calls.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(cache.usage().spilled_entries, 0);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.usage().device_bytes_used, 512);
    cache.clear(&mut core, None).expect("clear");
}
