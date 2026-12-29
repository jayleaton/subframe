//! Regression tests for external-drafter spill/restore parity in `PrefixCache`.

use rk_abi::{
    AbiError, SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_DRAFTER_FLAG_SUPPORTS_SPILL, SfDrafterDesc, StatusCode,
};
use rk_kv::{KvBudget, KvSlotExecutor, PrefixCache, PrefixCacheConfig};
use rk_telemetry::MetricsRegistry;
use std::collections::BTreeSet;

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

fn test_cache() -> PrefixCache {
    PrefixCache::new(PrefixCacheConfig {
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
    })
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
    let mut cache = test_cache();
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
    assert_eq!(cache.usage().spilled_entries, 0);
    assert_eq!(cache.usage().cached_entries, 1);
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
