//! Regression tests for P1-S3: recoverable `slot_restore` / `slot_clone_cow` failures
//! quarantine only the corrupt cache entry and fall back cleanly to fresh prefill while
//! preserving sibling cache entries and failing closed on fatal backend errors.

use rk_abi::{AbiError, SfDrafterDesc, StatusCode};
use rk_kv::{KvBudget, KvSlotExecutor, PrefixCache, PrefixCacheConfig};
use rk_telemetry::MetricsRegistry;
use std::collections::BTreeSet;

struct FaultExecutor {
    next_slot: u32,
    live_slots: BTreeSet<u32>,
    freed_slots: Vec<u32>,
    restore_calls: usize,
    restore_err: Option<StatusCode>,
    clone_err: Option<StatusCode>,
    free_err: Option<StatusCode>,
}

impl FaultExecutor {
    fn new() -> Self {
        Self {
            next_slot: 1,
            live_slots: BTreeSet::new(),
            freed_slots: Vec::new(),
            restore_calls: 0,
            restore_err: None,
            clone_err: None,
            free_err: None,
        }
    }
}

impl KvSlotExecutor for FaultExecutor {
    fn slot_alloc(&mut self) -> Result<u32, AbiError> {
        let id = self.next_slot;
        self.next_slot += 1;
        self.live_slots.insert(id);
        Ok(id)
    }

    fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.freed_slots.push(slot_id);
        if let Some(code) = self.free_err {
            return Err(AbiError::Status {
                code,
                message: "injected slot_free failure".to_string(),
            });
        }
        self.live_slots.remove(&slot_id);
        Ok(())
    }

    fn slot_clone_cow(&mut self, _src_slot_id: u32, _prefix_tokens: u32) -> Result<u32, AbiError> {
        if let Some(code) = self.clone_err {
            return Err(AbiError::Status {
                code,
                message: "injected slot_clone_cow failure".to_string(),
            });
        }
        self.slot_alloc()
    }

    fn slot_spill(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }

    fn slot_restore(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        self.restore_calls += 1;
        if let Some(code) = self.restore_err {
            return Err(AbiError::Status {
                code,
                message: "injected slot_restore failure".to_string(),
            });
        }
        Ok(())
    }

    fn drafter_desc(&self) -> Option<&SfDrafterDesc> {
        None
    }

    fn draft_clone_slot(
        &mut self,
        _src_slot_id: u32,
        _dst_slot_id: u32,
        _prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        Ok(())
    }

    fn draft_reset_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }

    fn draft_spill_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }

    fn draft_restore_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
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
fn recoverable_restore_error_quarantines_entry_and_falls_back_to_miss() {
    let mut cache = test_cache();
    let mut exec = FaultExecutor::new();
    let metrics = MetricsRegistry::new();

    let src_a = exec.slot_alloc().unwrap();
    let src_b = exec.slot_alloc().unwrap();
    let prefix_a = [10u32, 11, 12, 13, 14, 15];
    let prefix_b = [20u32, 21, 22, 23, 24, 25];

    cache
        .cache_post_prefill_exec(&mut exec, src_a, &prefix_a, &[], 99, Some(&metrics))
        .unwrap();
    cache
        .cache_post_prefill_exec(&mut exec, src_b, &prefix_b, &[], 88, Some(&metrics))
        .unwrap();
    assert_eq!(cache.len(), 2);

    // Spill entry A (LRU) to HostRam/NVMe.
    assert!(
        cache
            .spill_lru_exec(&mut exec, None, Some(&metrics))
            .unwrap()
    );
    assert_eq!(cache.usage().spilled_entries, 1);

    // Corrupt restore of spilled entry A with recoverable Io error.
    exec.restore_err = Some(StatusCode::Io);
    let mut prompt_a = prefix_a.to_vec();
    prompt_a.push(16);
    let m1 = cache
        .clone_prefix_slot_exec(&mut exec, &prompt_a, &[], false, Some(&metrics))
        .expect("recoverable restore failure must fall back to Ok(None)");
    assert!(m1.is_none());
    assert_eq!(cache.len(), 1, "corrupt entry must be quarantined");
    assert_eq!(cache.usage().spilled_entries, 0);
    assert_eq!(cache.usage().cached_entries, 1);
    assert_eq!(exec.restore_calls, 1);
    assert!(
        !exec.freed_slots.is_empty(),
        "quarantined slot must be freed"
    );

    // Subsequent lookup misses immediately without calling restore again.
    let m2 = cache
        .clone_prefix_slot_exec(&mut exec, &prompt_a, &[], false, Some(&metrics))
        .expect("subsequent lookup after quarantine");
    assert!(m2.is_none());
    assert_eq!(exec.restore_calls, 1);

    // Unrelated sibling entry B remains healthy and restorable.
    exec.restore_err = None;
    let mut prompt_b = prefix_b.to_vec();
    prompt_b.push(26);
    let m_b = cache
        .clone_prefix_slot_exec(&mut exec, &prompt_b, &[], false, Some(&metrics))
        .expect("sibling lookup must succeed")
        .expect("sibling entry must still hit");
    assert_eq!(m_b.matched_tokens, prefix_b.len());
}

#[test]
fn recoverable_clone_cow_error_quarantines_entry_while_fatal_backend_fails_closed() {
    let mut cache = test_cache();
    let mut exec = FaultExecutor::new();

    let src_a = exec.slot_alloc().unwrap();
    let prefix_a = [30u32, 31, 32, 33, 34, 35];
    cache
        .cache_post_prefill_exec(&mut exec, src_a, &prefix_a, &[], 77, None)
        .unwrap();

    // Recoverable InvalidSlot on clone_cow quarantines and returns Ok(None).
    exec.clone_err = Some(StatusCode::InvalidSlot);
    let mut prompt_a = prefix_a.to_vec();
    prompt_a.push(36);
    let res = cache
        .clone_prefix_slot_exec(&mut exec, &prompt_a, &[], false, None)
        .expect("InvalidSlot on clone_cow must quarantine cleanly");
    assert!(res.is_none());
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.usage().total_bytes_used(), 0);

    // Fatal Backend error on restore MUST fail closed (Err), not swallow.
    exec.clone_err = None;
    let src_b = exec.slot_alloc().unwrap();
    let prefix_b = [40u32, 41, 42, 43, 44, 45];
    cache
        .cache_post_prefill_exec(&mut exec, src_b, &prefix_b, &[], 66, None)
        .unwrap();
    assert!(cache.spill_lru_exec(&mut exec, None, None).unwrap());
    exec.restore_err = Some(StatusCode::Backend);
    let mut prompt_b = prefix_b.to_vec();
    prompt_b.push(46);
    let err = cache
        .clone_prefix_slot_exec(&mut exec, &prompt_b, &[], false, None)
        .expect_err("fatal Backend error must fail closed");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Backend,
            ..
        }
    ));

    // Fatal Backend error on slot_free during quarantine also fails closed.
    exec.restore_err = Some(StatusCode::Io);
    exec.free_err = Some(StatusCode::Backend);
    let err2 = cache
        .clone_prefix_slot_exec(&mut exec, &prompt_b, &[], false, None)
        .expect_err("fatal Backend error during quarantine slot_free must fail closed");
    assert!(matches!(
        err2,
        AbiError::Status {
            code: StatusCode::Backend,
            ..
        }
    ));
}
