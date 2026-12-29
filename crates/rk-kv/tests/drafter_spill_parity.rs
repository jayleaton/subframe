//! Regression tests for external-drafter spill/restore parity in `PrefixCache`.

use rk_abi::{
    AbiError, SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_DRAFTER_FLAG_SUPPORTS_SPILL, SfDrafterDesc, StatusCode,
};
use rk_kv::{
    KvBudget, KvSlotExecutor, KvSlotSpillOps, KvSpillRecord, KvSpillStore, KvTier, PrefixCache,
    PrefixCacheConfig,
};
use rk_telemetry::MetricsRegistry;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

struct DrafterTrackingExecutor {
    next_slot: u32,
    live_slots: BTreeSet<u32>,
    spilled_slots: BTreeSet<u32>,
    drafter_desc: SfDrafterDesc,
    slot_spills: usize,
    slot_restores: usize,
    draft_spills: usize,
    draft_restores: usize,
    draft_clones: usize,
    draft_resets: usize,
    slot_restore_err: Option<StatusCode>,
    draft_spill_err: Option<StatusCode>,
    draft_restore_err: Option<StatusCode>,
}

impl DrafterTrackingExecutor {
    fn new(drafter_flags: u32) -> Self {
        Self {
            next_slot: 1,
            live_slots: BTreeSet::new(),
            spilled_slots: BTreeSet::new(),
            drafter_desc: SfDrafterDesc {
                drafter_flags,
                max_draft_width: 4,
                ..Default::default()
            },
            slot_spills: 0,
            slot_restores: 0,
            draft_spills: 0,
            draft_restores: 0,
            draft_clones: 0,
            draft_resets: 0,
            slot_restore_err: None,
            draft_spill_err: None,
            draft_restore_err: None,
        }
    }
}

impl KvSlotExecutor for DrafterTrackingExecutor {
    fn slot_alloc(&mut self) -> Result<u32, AbiError> {
        let id = self.next_slot;
        self.next_slot += 1;
        self.live_slots.insert(id);
        Ok(id)
    }

    fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.live_slots.remove(&slot_id);
        self.spilled_slots.remove(&slot_id);
        Ok(())
    }

    fn slot_clone_cow(&mut self, _src_slot_id: u32, _prefix_tokens: u32) -> Result<u32, AbiError> {
        self.slot_alloc()
    }

    fn slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.slot_spills += 1;
        self.spilled_slots.insert(slot_id);
        Ok(())
    }

    fn slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.slot_restores += 1;
        if let Some(code) = self.slot_restore_err {
            return Err(AbiError::Status {
                code,
                message: "injected slot_restore failure".to_string(),
            });
        }
        self.spilled_slots.remove(&slot_id);
        Ok(())
    }

    fn drafter_desc(&self) -> Option<&SfDrafterDesc> {
        Some(&self.drafter_desc)
    }

    fn draft_clone_slot(
        &mut self,
        _src_slot_id: u32,
        _dst_slot_id: u32,
        _prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        self.draft_clones += 1;
        Ok(())
    }

    fn draft_reset_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        self.draft_resets += 1;
        Ok(())
    }

    fn draft_spill_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        self.draft_spills += 1;
        if let Some(code) = self.draft_spill_err {
            return Err(AbiError::Status {
                code,
                message: "injected draft_spill failure".to_string(),
            });
        }
        Ok(())
    }

    fn draft_restore_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        self.draft_restores += 1;
        if let Some(code) = self.draft_restore_err {
            return Err(AbiError::Status {
                code,
                message: "injected draft_restore failure".to_string(),
            });
        }
        Ok(())
    }
}

#[derive(Default)]
struct RecordingSpillStore {
    restore_tiers: Mutex<Vec<KvTier>>,
    evict_tiers: Mutex<Vec<KvTier>>,
}

impl KvSpillStore for RecordingSpillStore {
    fn spill(
        &self,
        record: &KvSpillRecord<'_>,
        _target_tier: KvTier,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        core_ops.core_slot_spill(record.slot_id)
    }

    fn restore(
        &self,
        record: &KvSpillRecord<'_>,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        self.restore_tiers.lock().unwrap().push(record.tier);
        core_ops.core_slot_restore(record.slot_id)
    }

    fn on_evict(&self, record: &KvSpillRecord<'_>) {
        self.evict_tiers.lock().unwrap().push(record.tier);
    }
}

fn test_cache_config() -> PrefixCacheConfig {
    PrefixCacheConfig {
        budget: KvBudget {
            device_bytes: 1 << 20,
            host_ram_bytes: 1 << 20,
            nvme_bytes: 1 << 20,
        },
        kv_page_tokens: 4,
        max_cached_slots: 8,
        bytes_per_token: 1024,
        hybrid_ssm: false,
        supports_slot_cow: true,
        supports_slot_spill: true,
        min_prefix_tokens: 4,
    }
}

fn test_cache() -> PrefixCache {
    PrefixCache::new(test_cache_config())
}

#[test]
fn drafter_with_supports_spill_spills_and_restores_in_lockstep() {
    let mut cache = test_cache();
    let mut exec = DrafterTrackingExecutor::new(
        SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
            | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
            | SF_DRAFTER_FLAG_SUPPORTS_SPILL,
    );
    let metrics = MetricsRegistry::new();

    let src = exec.slot_alloc().unwrap();
    let prefix = [10u32, 11, 12, 13, 14, 15];
    cache
        .cache_post_prefill_exec(&mut exec, src, &prefix, &[], 99, Some(&metrics))
        .unwrap();
    assert_eq!(exec.draft_clones, 1);

    assert!(
        cache
            .spill_lru_exec(&mut exec, None, Some(&metrics))
            .unwrap()
    );
    assert_eq!(exec.slot_spills, 1);
    assert_eq!(exec.draft_spills, 1);
    assert_eq!(exec.draft_resets, 0);
    assert_eq!(cache.usage().spilled_entries, 1);

    let mut prompt = prefix.to_vec();
    prompt.push(16);
    let hit = cache
        .clone_prefix_slot_exec(&mut exec, &prompt, &[], false, Some(&metrics))
        .unwrap()
        .expect("restored prefix hit");
    assert_eq!(hit.matched_tokens, prefix.len());
    assert!(
        hit.drafter_state_synced,
        "drafter with SUPPORTS_SPILL must restore and clone in lockstep"
    );
    assert_eq!(exec.slot_restores, 1);
    assert_eq!(exec.draft_restores, 1);
    assert_eq!(exec.draft_clones, 2);
    assert_eq!(exec.draft_resets, 0);
}

#[test]
fn drafter_without_supports_spill_resets_and_skips_stale_clone() {
    let mut cache = test_cache();
    let mut exec = DrafterTrackingExecutor::new(
        SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    );
    let metrics = MetricsRegistry::new();

    let src = exec.slot_alloc().unwrap();
    let prefix = [20u32, 21, 22, 23, 24, 25];
    cache
        .cache_post_prefill_exec(&mut exec, src, &prefix, &[], 77, Some(&metrics))
        .unwrap();
    assert_eq!(exec.draft_clones, 1);

    assert!(
        cache
            .spill_lru_exec(&mut exec, None, Some(&metrics))
            .unwrap()
    );
    assert_eq!(exec.slot_spills, 1);
    assert_eq!(
        exec.draft_spills, 0,
        "must not call draft_spill without SUPPORTS_SPILL"
    );
    assert_eq!(
        exec.draft_resets, 1,
        "must reset drafter slot on spill fallback"
    );

    let mut prompt = prefix.to_vec();
    prompt.push(26);
    let hit = cache
        .clone_prefix_slot_exec(&mut exec, &prompt, &[], false, Some(&metrics))
        .unwrap()
        .expect("target KV prefix hit still succeeds");
    assert_eq!(hit.matched_tokens, prefix.len());
    assert!(
        !hit.drafter_state_synced,
        "drafter without SUPPORTS_SPILL must mark restored hit unsynced"
    );
    assert_eq!(exec.slot_restores, 1);
    assert_eq!(
        exec.draft_restores, 0,
        "must not call draft_restore without SUPPORTS_SPILL"
    );
    assert_eq!(
        exec.draft_clones, 1,
        "must not invoke stale draft_clone_slot on unsynced restored entry"
    );
    assert_eq!(
        exec.draft_resets, 2,
        "must reset dst drafter slot on unsynced hit"
    );
}

#[test]
fn draft_spill_failure_rolls_back_target_slot_spill() {
    let store = Arc::new(RecordingSpillStore::default());
    let mut cache = PrefixCache::with_spill_store(test_cache_config(), store.clone());
    let mut exec = DrafterTrackingExecutor::new(
        SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT | SF_DRAFTER_FLAG_SUPPORTS_SPILL,
    );
    let src = exec.slot_alloc().unwrap();
    cache
        .cache_post_prefill_exec(&mut exec, src, &[1, 2, 3, 4], &[], 5, None)
        .unwrap();

    exec.draft_spill_err = Some(StatusCode::Io);
    let err = cache
        .spill_lru_exec(&mut exec, None, None)
        .expect_err("draft_spill error must propagate");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Io,
            ..
        }
    ));
    assert_eq!(exec.slot_spills, 1);
    assert_eq!(exec.draft_spills, 1);
    assert_eq!(
        exec.slot_restores, 1,
        "target slot spill must be rolled back"
    );
    assert_eq!(
        *store.restore_tiers.lock().unwrap(),
        vec![KvTier::Nvme],
        "rollback restore must carry target_tier, not KvTier::Device"
    );
    assert_eq!(cache.usage().spilled_entries, 0);
    assert_eq!(cache.usage().cached_entries, 1);
}

#[test]
fn draft_spill_rollback_restore_failure_records_spilled_tier_and_clears_drafter_sync() {
    let store = Arc::new(RecordingSpillStore::default());
    let mut cache = PrefixCache::with_spill_store(test_cache_config(), store.clone());
    let mut exec = DrafterTrackingExecutor::new(
        SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT | SF_DRAFTER_FLAG_SUPPORTS_SPILL,
    );
    let src = exec.slot_alloc().unwrap();
    let prefix = [40u32, 41, 42, 43, 44, 45];
    cache
        .cache_post_prefill_exec(&mut exec, src, &prefix, &[], 11, None)
        .unwrap();
    assert_eq!(exec.draft_clones, 1);

    exec.draft_spill_err = Some(StatusCode::Io);
    exec.slot_restore_err = Some(StatusCode::Io);
    let err = cache
        .spill_lru_exec(&mut exec, None, None)
        .expect_err("draft_spill error must propagate");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Io,
            ..
        }
    ));
    assert_eq!(*store.restore_tiers.lock().unwrap(), vec![KvTier::Nvme]);
    assert_eq!(cache.usage().spilled_entries, 1);
    assert_eq!(cache.usage().device_bytes_used, 0);
    assert!(cache.usage().nvme_bytes_used > 0);
    assert_eq!(
        exec.draft_resets, 1,
        "failed rollback must reset drafter slot"
    );

    // Clear rollback failure: evicting must notify spill_store.on_evict with KvTier::Nvme.
    exec.slot_restore_err = None;
    exec.draft_spill_err = None;
    let src2 = exec.slot_alloc().unwrap();
    let prefix2 = [50u32, 51, 52, 53, 54, 55];
    cache
        .cache_post_prefill_exec(&mut exec, src2, &prefix2, &[], 12, None)
        .unwrap();
    exec.draft_spill_err = Some(StatusCode::Io);
    exec.slot_restore_err = Some(StatusCode::Io);
    let _ = cache.spill_lru_exec(&mut exec, None, None).unwrap_err();
    exec.slot_restore_err = None;
    exec.draft_spill_err = None;

    // 1. Hit on prefix1 restores from Nvme with drafter unsynced (no draft_restore, no stale clone).
    let clones_before = exec.draft_clones;
    let hit = cache
        .clone_prefix_slot_exec(&mut exec, &prefix, &[], false, None)
        .unwrap()
        .expect("spilled target slot must restore and hit");
    assert!(!hit.drafter_state_synced);
    assert_eq!(exec.draft_restores, 0);
    assert_eq!(exec.draft_clones, clones_before);

    // 2. Clearing cache calls spill_store.on_evict for the still-spilled prefix2 with KvTier::Nvme.
    cache.clear_exec(&mut exec).unwrap();
    assert_eq!(*store.evict_tiers.lock().unwrap(), vec![KvTier::Nvme]);
}

#[test]
fn recoverable_draft_restore_failure_quarantines_entry_and_falls_back_to_miss() {
    let mut cache = test_cache();
    let mut exec = DrafterTrackingExecutor::new(
        SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT | SF_DRAFTER_FLAG_SUPPORTS_SPILL,
    );
    let src = exec.slot_alloc().unwrap();
    let prefix = [30u32, 31, 32, 33, 34, 35];
    cache
        .cache_post_prefill_exec(&mut exec, src, &prefix, &[], 42, None)
        .unwrap();
    assert!(cache.spill_lru_exec(&mut exec, None, None).unwrap());

    exec.draft_restore_err = Some(StatusCode::Io);
    let hit = cache
        .clone_prefix_slot_exec(&mut exec, &prefix, &[], false, None)
        .expect("recoverable draft_restore failure must fall back to Ok(None)");
    assert!(hit.is_none());
    assert_eq!(exec.slot_restores, 1);
    assert_eq!(exec.draft_restores, 1);
    assert_eq!(cache.len(), 0, "corrupt entry must be quarantined");
    assert_eq!(cache.usage().spilled_entries, 0);
}

#[test]
fn non_recoverable_draft_restore_failure_clears_drafter_synced_on_retained_entry() {
    let mut cache = test_cache();
    let mut exec = DrafterTrackingExecutor::new(
        SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT | SF_DRAFTER_FLAG_SUPPORTS_SPILL,
    );
    let src = exec.slot_alloc().unwrap();
    let prefix = [60u32, 61, 62, 63, 64, 65];
    cache
        .cache_post_prefill_exec(&mut exec, src, &prefix, &[], 99, None)
        .unwrap();
    assert!(cache.spill_lru_exec(&mut exec, None, None).unwrap());

    exec.draft_restore_err = Some(StatusCode::Backend);
    let err = cache
        .clone_prefix_slot_exec(&mut exec, &prefix, &[], false, None)
        .expect_err("non-recoverable draft_restore error must propagate");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Backend,
            ..
        }
    ));
    assert_eq!(
        cache.len(),
        1,
        "non-recoverable error retains Device-tier entry"
    );
    assert_eq!(cache.usage().spilled_entries, 0);

    // Subsequent hit on the retained entry must treat drafter state as unsynced (no stale clone).
    exec.draft_restore_err = None;
    let clones_before = exec.draft_clones;
    let hit = cache
        .clone_prefix_slot_exec(&mut exec, &prefix, &[], false, None)
        .unwrap()
        .expect("subsequent hit on retained target KV entry succeeds");
    assert!(
        !hit.drafter_state_synced,
        "retained entry after failed draft_restore must not claim synced drafter state"
    );
    assert_eq!(
        exec.draft_clones, clones_before,
        "must not clone unrestored drafter slot"
    );
    assert_eq!(exec.draft_resets, 1, "must reset dst drafter slot");
}
