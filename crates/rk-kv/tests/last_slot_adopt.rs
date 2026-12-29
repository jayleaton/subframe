//! Regression tests for last-slot prefix-cache adoption and partial-prefix eviction fallback.

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_STEP_DECODE, SF_STEP_PREFILL, SfDrafterDesc, StatusCode, StepInputView, StepOutputView,
    WeightLoadConfig,
};
use rk_kv::{KvBudget, KvSlotExecutor, KvTier, PrefixCache, PrefixCacheConfig, TierUsage};
use rk_telemetry::MetricsRegistry;
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

fn create_mock_core(max_slots: u32) -> CoreHandle {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("static mock");
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: max_slots,
            max_seq_len: 512,
            ..Default::default()
        },
    )
    .expect("core_create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    core
}

fn prefill_tokens(core: &mut CoreHandle, slot: u32, pos0: u32, tokens: &[u32]) -> u32 {
    let mut first = [0u32; 1];
    core.step(
        &StepInputView {
            mode: SF_STEP_PREFILL,
            flags: 0,
            top_k: 0,
            slot_ids: &[slot],
            pos_offsets: &[pos0],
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

fn decode_n(
    core: &mut CoreHandle,
    slot: u32,
    start_pos: u32,
    first_tok: u32,
    total_tokens: usize,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(total_tokens);
    out.push(first_tok);
    let mut anchor = first_tok;
    let mut buf = [0u32; 1];
    for step in 0..total_tokens.saturating_sub(1) {
        core.step(
            &StepInputView {
                mode: SF_STEP_DECODE,
                flags: 0,
                top_k: 0,
                slot_ids: &[slot],
                pos_offsets: &[start_pos + step as u32],
                row_counts: &[1],
                token_ids: &[anchor],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut buf),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("decode");
        out.push(buf[0]);
        anchor = buf[0];
    }
    out
}

#[test]
fn adopt_last_slot_exact_and_prefix_extension_zero_starvation_and_clean_accounting() {
    let mut core = create_mock_core(4);
    let mut drafter = core.load_drafter("mock/drafter", 7, 0).expect("drafter");
    let desc = core.describe().expect("describe");
    let budget = KvBudget {
        device_bytes: 16 << 20,
        host_ram_bytes: 0,
        nvme_bytes: 0,
    };
    let mut cfg = PrefixCacheConfig::from_model_desc(&desc, budget);
    cfg.max_cached_slots = 4;
    cfg.min_prefix_tokens = 16;

    // 1. Exact-match burst of N=4 concurrent requests on 4-slot core with 1 cached prefix slot.
    let mut cache = PrefixCache::new(cfg);
    let metrics = MetricsRegistry::new();
    let prefix: Vec<u32> = (100..116).collect();

    let s_prime = core.slot_alloc().expect("prime alloc");
    let first_prime = prefill_tokens(&mut core, s_prime, 0, &prefix);
    drafter
        .absorb(&[s_prime], &[prefix.len() as u32])
        .expect("prime absorb");
    let block_id = cache
        .cache_post_prefill(
            &mut core,
            Some(&mut drafter),
            s_prime,
            &prefix,
            &[],
            first_prime,
            Some(&metrics),
        )
        .expect("cache prime")
        .expect("block id");
    let baseline_exact = decode_n(&mut core, s_prime, prefix.len() as u32, first_prime, 10);
    core.slot_free(s_prime).expect("free prime");

    assert_eq!(cache.len(), 1);
    let cached_slot = cache.entries()[0].cache_slot;

    let mut hits = Vec::new();
    for i in 0..4 {
        let hit = cache
            .clone_prefix_slot(
                &mut core,
                Some(&mut drafter),
                &prefix,
                &[],
                true,
                Some(&metrics),
            )
            .expect("burst exact hit must not return NoFreeSlots")
            .expect("expected prefix hit");
        assert!(hit.exact_prompt_match);
        assert_eq!(hit.matched_tokens, prefix.len());
        assert_eq!(hit.first_greedy_token, Some(first_prime));
        assert_eq!(hit.cache_block_id, block_id);
        if i < 3 {
            assert_ne!(hit.dst_slot_id, cached_slot);
            assert_eq!(cache.len(), 1);
        } else {
            assert_eq!(
                hit.dst_slot_id, cached_slot,
                "Nth matching request must adopt src_slot directly"
            );
            assert_eq!(cache.len(), 0);
        }
        hits.push(hit);
    }

    assert_eq!(cache.usage(), TierUsage::default());
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 4);
    assert_eq!(
        metrics
            .prefix_cache_cached_tokens_total
            .load(Ordering::Relaxed),
        (4 * prefix.len()) as u64
    );
    assert_eq!(
        metrics.prefix_cache_evictions_total.load(Ordering::Relaxed),
        1
    );
    assert_eq!(metrics.prefix_cache_misses_total.load(Ordering::Relaxed), 0);
    assert_eq!(core.slot_stats().expect("stats").active_slots, 4);
    assert_eq!(core.slot_stats().expect("stats").free_slots, 0);

    // Every slot including the adopted slot decodes identically and supports drafter propose.
    for hit in &hits {
        let mut draft_toks = [0u32; 4];
        let mut draft_widths = [0u32; 1];
        drafter
            .propose(
                &[hit.dst_slot_id],
                &[prefix.len() as u32],
                &[first_prime],
                &[4],
                0,
                &mut draft_toks,
                &mut draft_widths,
                None,
            )
            .expect("drafter propose on cloned/adopted slot");
        assert_eq!(draft_widths[0], 4);
        let decoded = decode_n(
            &mut core,
            hit.dst_slot_id,
            prefix.len() as u32,
            first_prime,
            10,
        );
        assert_eq!(decoded, baseline_exact);
    }
    for hit in hits {
        core.slot_free(hit.dst_slot_id).expect("free hit slot");
        drafter.reset_slot(hit.dst_slot_id).expect("reset drafter");
    }
    assert_eq!(core.slot_stats().expect("stats").active_slots, 0);

    // 2. Prefix-extension burst (entry_len == matched_tokens < prompt.len()).
    let s_prime2 = core.slot_alloc().expect("prime2 alloc");
    let first_prime2 = prefill_tokens(&mut core, s_prime2, 0, &prefix);
    drafter
        .absorb(&[s_prime2], &[prefix.len() as u32])
        .expect("prime2 absorb");
    cache
        .cache_post_prefill(
            &mut core,
            Some(&mut drafter),
            s_prime2,
            &prefix,
            &[],
            first_prime2,
            Some(&metrics),
        )
        .expect("cache prime2");
    core.slot_free(s_prime2).expect("free prime2");
    let cached_slot2 = cache.entries()[0].cache_slot;

    let mut ext_prompts = Vec::new();
    let mut ext_baselines = Vec::new();
    for i in 0u32..4 {
        let mut p = prefix.clone();
        p.extend_from_slice(&[500 + i, 600 + i, 700 + i]);
        let sf = core.slot_alloc().expect("fresh baseline");
        let ft = prefill_tokens(&mut core, sf, 0, &p);
        ext_baselines.push(decode_n(&mut core, sf, p.len() as u32, ft, 8));
        core.slot_free(sf).expect("free baseline");
        ext_prompts.push(p);
    }

    let mut ext_slots = Vec::new();
    for (i, p) in ext_prompts.iter().enumerate() {
        let hit = cache
            .clone_prefix_slot(&mut core, Some(&mut drafter), p, &[], true, Some(&metrics))
            .expect("burst ext hit")
            .expect("expected ext hit");
        assert!(!hit.exact_prompt_match);
        assert_eq!(hit.matched_tokens, prefix.len());
        assert_eq!(hit.first_greedy_token, None);
        if i == 3 {
            assert_eq!(hit.dst_slot_id, cached_slot2);
            assert_eq!(cache.len(), 0);
        }
        ext_slots.push(hit.dst_slot_id);
    }
    assert_eq!(cache.usage(), TierUsage::default());
    assert_eq!(core.slot_stats().expect("stats").active_slots, 4);

    for (i, &slot) in ext_slots.iter().enumerate() {
        let ft = prefill_tokens(
            &mut core,
            slot,
            prefix.len() as u32,
            &ext_prompts[i][prefix.len()..],
        );
        let decoded = decode_n(&mut core, slot, ext_prompts[i].len() as u32, ft, 8);
        assert_eq!(decoded, ext_baselines[i]);
    }
    for slot in ext_slots {
        core.slot_free(slot).expect("free ext slot");
    }
    assert_eq!(core.slot_stats().expect("stats").active_slots, 0);
}

struct SpySlotExecutor {
    max_slots: usize,
    live: BTreeSet<u32>,
    drafter: Option<SfDrafterDesc>,
    draft_clones: Vec<(u32, u32, u32)>,
    draft_resets: Vec<u32>,
    freed: Vec<u32>,
    fail_free: bool,
}

impl SpySlotExecutor {
    fn new(max_slots: usize, drafter_flags: Option<u32>) -> Self {
        Self {
            max_slots,
            live: BTreeSet::new(),
            drafter: drafter_flags.map(|flags| SfDrafterDesc {
                struct_size: 24,
                abi_version: 0x0001_0000,
                max_draft_width: 4,
                step1_width: 2,
                est_draft_us: 10,
                drafter_flags: flags,
            }),
            draft_clones: Vec::new(),
            draft_resets: Vec::new(),
            freed: Vec::new(),
            fail_free: false,
        }
    }
}

impl KvSlotExecutor for SpySlotExecutor {
    fn slot_alloc(&mut self) -> Result<u32, AbiError> {
        for id in 0..self.max_slots as u32 {
            if self.live.insert(id) {
                return Ok(id);
            }
        }
        Err(AbiError::Status {
            code: StatusCode::NoFreeSlots,
            message: "full".to_string(),
        })
    }

    fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if self.fail_free {
            return Err(AbiError::Status {
                code: StatusCode::Internal,
                message: "injected slot_free error".to_string(),
            });
        }
        assert!(
            self.live.remove(&slot_id),
            "double-free or invalid slot_free({slot_id})"
        );
        self.freed.push(slot_id);
        Ok(())
    }

    fn slot_clone_cow(&mut self, src_slot_id: u32, _prefix_tokens: u32) -> Result<u32, AbiError> {
        assert!(self.live.contains(&src_slot_id), "src slot must be live");
        self.slot_alloc()
    }

    fn slot_spill(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }

    fn slot_restore(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }

    fn drafter_desc(&self) -> Option<&SfDrafterDesc> {
        self.drafter.as_ref()
    }

    fn draft_clone_slot(
        &mut self,
        src_slot_id: u32,
        dst_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        assert_ne!(
            src_slot_id, dst_slot_id,
            "adopted slot must never trigger self-aliasing draft_clone_slot"
        );
        self.draft_clones
            .push((src_slot_id, dst_slot_id, prefix_tokens));
        Ok(())
    }

    fn draft_reset_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        self.draft_resets.push(slot_id);
        Ok(())
    }

    fn draft_spill_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }

    fn draft_restore_slot(&mut self, _slot_id: u32) -> Result<(), AbiError> {
        Ok(())
    }
}

fn test_cache_cfg(hybrid_ssm: bool, max_cached: usize) -> PrefixCacheConfig {
    PrefixCacheConfig {
        budget: KvBudget {
            device_bytes: 1 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
        kv_page_tokens: 16,
        max_cached_slots: max_cached,
        bytes_per_token: 1024,
        hybrid_ssm,
        supports_slot_cow: true,
        supports_slot_spill: true,
        min_prefix_tokens: 16,
    }
}

#[test]
fn adopt_last_slot_drafter_ownership_clone_capable_and_reset_only() {
    let prompt: Vec<u32> = (10..26).collect();
    for (flags, expected_clones, expect_reset_all) in [
        (SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT, 3usize, false),
        (0, 0, true),
    ] {
        let mut exec = SpySlotExecutor::new(4, Some(flags));
        let mut cache = PrefixCache::new(test_cache_cfg(true, 4));
        let seed = exec.slot_alloc().unwrap();
        cache
            .cache_post_prefill_exec(&mut exec, seed, &prompt, &[], 42, None)
            .unwrap();
        exec.slot_free(seed).unwrap();
        exec.draft_clones.clear();
        exec.draft_resets.clear();
        exec.freed.clear();
        let cached_id = cache.entries()[0].cache_slot;

        let active: Vec<u32> = (0..4)
            .map(|_| {
                cache
                    .clone_prefix_slot_exec(&mut exec, &prompt, &[], true, None)
                    .unwrap()
                    .unwrap()
                    .dst_slot_id
            })
            .collect();
        assert_eq!(active[3], cached_id);
        assert_eq!(exec.draft_clones.len(), expected_clones);
        if expect_reset_all {
            assert_eq!(exec.draft_resets, active);
        } else {
            assert!(exec.draft_resets.is_empty());
        }
        assert!(exec.freed.is_empty());
        for s in active {
            exec.slot_free(s).unwrap();
        }
        assert!(exec.live.is_empty());
    }
}

#[test]
fn adopt_restores_spilled_entry_evicts_other_lru_first_and_zeros_tier_usage() {
    let mut exec = SpySlotExecutor::new(4, None);
    let mut cfg = test_cache_cfg(false, 4);
    cfg.budget = KvBudget {
        device_bytes: 16 * 1024,
        host_ram_bytes: 0,
        nvme_bytes: 64 * 1024,
    };
    let mut cache = PrefixCache::new(cfg);
    let metrics = MetricsRegistry::new();

    let p_old: Vec<u32> = (100..116).collect(); // 16 KiB
    let p_hot: Vec<u32> = (200..216).collect(); // 16 KiB

    let s0 = exec.slot_alloc().unwrap();
    cache
        .cache_post_prefill_exec(&mut exec, s0, &p_hot, &[], 11, Some(&metrics))
        .unwrap();
    exec.slot_free(s0).unwrap();

    // Caching p_old exceeds 16 KiB device budget -> spills p_hot (older) to Nvme.
    let s1 = exec.slot_alloc().unwrap();
    cache
        .cache_post_prefill_exec(&mut exec, s1, &p_old, &[], 22, Some(&metrics))
        .unwrap();
    exec.slot_free(s1).unwrap();
    assert_eq!(cache.usage().spilled_entries, 1);
    assert!(cache.entries().iter().any(|e| e.tier == KvTier::Nvme));

    // Occupy 2 active slots -> 2 active + 2 cached = 4/4 physical slots.
    let a0 = exec.slot_alloc().unwrap();
    let a1 = exec.slot_alloc().unwrap();

    // Req #3 matches spilled p_hot -> restores p_hot, evicts p_old (LRU), clones p_hot.
    let hit3 = cache
        .clone_prefix_slot_exec(&mut exec, &p_hot, &[], true, Some(&metrics))
        .unwrap()
        .expect("hit3");
    assert_eq!(cache.len(), 1);
    assert_eq!(
        metrics.prefix_cache_restores_total.load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.prefix_cache_evictions_total.load(Ordering::Relaxed),
        1
    );
    let hot_slot = cache.entries()[0].cache_slot;

    // Req #4 matches p_hot -> 3 active + 1 cached = 4/4 -> adopts hot_slot directly!
    let hit4 = cache
        .clone_prefix_slot_exec(&mut exec, &p_hot, &[], true, Some(&metrics))
        .unwrap()
        .expect("hit4");
    assert_eq!(hit4.dst_slot_id, hot_slot);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.usage(), TierUsage::default());
    assert_eq!(
        metrics.prefix_cache_evictions_total.load(Ordering::Relaxed),
        2
    );
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 2);

    for s in [a0, a1, hit3.dst_slot_id, hit4.dst_slot_id] {
        exec.slot_free(s).unwrap();
    }
    assert!(exec.live.is_empty());
}

#[test]
fn partial_prefix_last_slot_evicts_cleanly_for_fresh_alloc_and_preserves_entry_on_free_err() {
    let mut exec = SpySlotExecutor::new(4, Some(SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT));
    let mut cache = PrefixCache::new(test_cache_cfg(false, 4));
    let metrics = MetricsRegistry::new();

    let p32: Vec<u32> = (100..132).collect();
    let seed = exec.slot_alloc().unwrap();
    cache
        .cache_post_prefill_exec(&mut exec, seed, &p32, &[], 99, Some(&metrics))
        .unwrap();
    exec.slot_free(seed).unwrap();
    let cached_slot = cache.entries()[0].cache_slot;

    // Occupy 3 active slots so only `cached_slot` remains in the 4-slot pool.
    let a0 = exec.slot_alloc().unwrap();
    let a1 = exec.slot_alloc().unwrap();
    let a2 = exec.slot_alloc().unwrap();

    // Incoming 20-token prompt shares only the first 16 tokens (partial match: 16 < 32).
    let mut partial = p32[..16].to_vec();
    partial.extend_from_slice(&[900, 901, 902, 903]);

    // First verify that if slot_free fails, the entry is preserved (no orphaned slot).
    exec.fail_free = true;
    let err = cache
        .clone_prefix_slot_exec(&mut exec, &partial, &[], true, Some(&metrics))
        .expect_err("slot_free error must propagate");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Internal,
            ..
        }
    ));
    assert_eq!(cache.len(), 1);
    assert!(exec.live.contains(&cached_slot));
    exec.fail_free = false;

    // Now allow slot_free: partial match evicts cached_slot and returns Ok(None).
    let res = cache
        .clone_prefix_slot_exec(&mut exec, &partial, &[], true, Some(&metrics))
        .expect("partial-prefix fallback must not return NoFreeSlots");
    assert!(res.is_none());
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.usage(), TierUsage::default());
    assert!(exec.freed.contains(&cached_slot));
    assert!(exec.draft_resets.contains(&cached_slot));
    assert_eq!(
        metrics.prefix_cache_evictions_total.load(Ordering::Relaxed),
        1
    );
    assert_eq!(metrics.prefix_cache_misses_total.load(Ordering::Relaxed), 1);

    // Caller immediately allocates the freed slot with zero starvation.
    let a3 = cache
        .alloc_slot_with_eviction_exec(&mut exec, Some(&metrics))
        .expect("fresh alloc must succeed immediately after partial-prefix eviction");
    assert_eq!(a3, cached_slot);
    assert_eq!(exec.live.len(), 4);

    for s in [a0, a1, a2, a3] {
        exec.slot_free(s).unwrap();
    }
    assert!(exec.live.is_empty());
}
