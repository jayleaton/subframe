//! Regression tests for `rk-kv` review findings B6 (drafter clone capability) and S5 (spill/evict).

use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB,
    LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT, LMF_ERR_INTERNAL, LMF_OK, LMF_STEP_PREFILL, LmfCore,
    LmfCoreVtableV1, LmfDraftLoadParams, LmfDrafter, LmfDrafterDesc, LmfStatus, StepInputView,
    StepOutputView, WeightLoadConfig,
};
use rk_kv::{KvBudget, KvTier, PrefixCache, PrefixCacheConfig};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

static DRAFTER_FLAGS_OVERRIDE: AtomicU32 = AtomicU32::new(0);
static DRAFTER_RESET_CALLS: AtomicUsize = AtomicUsize::new(0);
static FAIL_SLOT_FREE: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn spy_draft_load(
    core: *mut LmfCore,
    params: *const LmfDraftLoadParams,
    out_drafter: *mut *mut LmfDrafter,
    out_desc: *mut LmfDrafterDesc,
) -> LmfStatus {
    let base = rk_mock_core::vtable().draft_load.expect("base draft_load");
    let st = unsafe { base(core, params, out_drafter, out_desc) };
    if st == LMF_OK && !out_desc.is_null() {
        unsafe {
            (*out_desc).drafter_flags = DRAFTER_FLAGS_OVERRIDE.load(Ordering::Acquire);
        }
    }
    st
}

unsafe extern "C" fn spy_draft_reset_slot(
    core: *mut LmfCore,
    drafter: *mut LmfDrafter,
    slot_id: u32,
) -> LmfStatus {
    DRAFTER_RESET_CALLS.fetch_add(1, Ordering::AcqRel);
    let base = rk_mock_core::vtable()
        .draft_reset_slot
        .expect("base draft_reset_slot");
    unsafe { base(core, drafter, slot_id) }
}

unsafe extern "C" fn spy_slot_free(core: *mut LmfCore, slot_id: u32) -> LmfStatus {
    if FAIL_SLOT_FREE.load(Ordering::Acquire) {
        return LMF_ERR_INTERNAL;
    }
    let base = rk_mock_core::vtable().slot_free.expect("base slot_free");
    unsafe { base(core, slot_id) }
}

fn spy_vtable() -> &'static LmfCoreVtableV1 {
    static VTABLE: std::sync::OnceLock<LmfCoreVtableV1> = std::sync::OnceLock::new();
    VTABLE.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.draft_load = Some(spy_draft_load);
        vt.draft_reset_slot = Some(spy_draft_reset_slot);
        vt.slot_free = Some(spy_slot_free);
        vt
    })
}

fn make_core(lib: Arc<CoreLibrary>, max_slots: u32) -> CoreHandle {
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

fn prefill(core: &mut CoreHandle, slot: u32, tokens: &[u32]) -> u32 {
    let mut out = [0u32; 1];
    core.step(
        &StepInputView {
            mode: LMF_STEP_PREFILL,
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
            out_tokens: Some(&mut out),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("prefill");
    out[0]
}

#[test]
fn b6_drafter_without_clone_slot_refuses_hit_when_absorb_required_or_resets_slot() {
    FAIL_SLOT_FREE.store(false, Ordering::Release);
    let lib = CoreLibrary::from_static_vtable(spy_vtable()).expect("spy lib");

    // Case 1: lacks SUPPORTS_CLONE_SLOT and REQUIRES_PREFILL_ABSORB -> refuse prefix hit.
    DRAFTER_FLAGS_OVERRIDE.store(LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, Ordering::Release);
    DRAFTER_RESET_CALLS.store(0, Ordering::Release);
    let mut core = make_core(Arc::clone(&lib), 8);
    let mut drafter = core.load_drafter("mock/drafter", 4, 0).expect("drafter");
    assert_eq!(
        drafter.desc().drafter_flags & LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
        0
    );
    let desc = core.describe().expect("desc");
    let mut cache = PrefixCache::new(PrefixCacheConfig::from_model_desc(
        &desc,
        KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    ));
    let prompt: Vec<u32> = (10..26).collect();
    let s = core.slot_alloc().expect("alloc");
    let tok = prefill(&mut core, s, &prompt);
    cache
        .cache_post_prefill(&mut core, Some(&mut drafter), s, &prompt, &[], tok, None)
        .expect("cache");
    core.slot_free(s).expect("free");

    let hit = cache
        .clone_prefix_slot(&mut core, Some(&mut drafter), &prompt, &[], true, None)
        .expect("clone check");
    assert!(
        hit.is_none(),
        "prefix hit must be refused when drafter requires prefill absorb without clone_slot"
    );
    cache.clear(&mut core, Some(&mut drafter)).expect("clear");
    drop(drafter);
    drop(core);

    // Case 2: lacks SUPPORTS_CLONE_SLOT and does NOT require absorb -> hit succeeds and resets drafter slot.
    DRAFTER_FLAGS_OVERRIDE.store(0, Ordering::Release);
    DRAFTER_RESET_CALLS.store(0, Ordering::Release);
    let mut core2 = make_core(Arc::clone(&lib), 8);
    let mut drafter2 = core2.load_drafter("mock/drafter", 4, 0).expect("drafter2");
    let desc2 = core2.describe().expect("desc2");
    let mut cache2 = PrefixCache::new(PrefixCacheConfig::from_model_desc(
        &desc2,
        KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    ));
    let s2 = core2.slot_alloc().expect("alloc");
    let tok2 = prefill(&mut core2, s2, &prompt);
    cache2
        .cache_post_prefill(
            &mut core2,
            Some(&mut drafter2),
            s2,
            &prompt,
            &[],
            tok2,
            None,
        )
        .expect("cache2");
    core2.slot_free(s2).expect("free");

    let resets_before = DRAFTER_RESET_CALLS.load(Ordering::Acquire);
    let hit2 = cache2
        .clone_prefix_slot(&mut core2, Some(&mut drafter2), &prompt, &[], true, None)
        .expect("clone check")
        .expect("expected prefix hit when absorb not required");
    assert!(
        DRAFTER_RESET_CALLS.load(Ordering::Acquire) > resets_before,
        "drafter_reset_slot must be called on destination slot when SUPPORTS_CLONE_SLOT is absent"
    );
    core2.slot_free(hit2.dst_slot_id).expect("free dst");
    cache2
        .clear(&mut core2, Some(&mut drafter2))
        .expect("clear");
}

#[test]
fn s5_spill_checks_victim_size_and_evict_preserves_entry_on_slot_free_error() {
    FAIL_SLOT_FREE.store(false, Ordering::Release);
    let lib = CoreLibrary::from_static_vtable(spy_vtable()).expect("spy lib");
    let mut core = make_core(Arc::clone(&lib), 8);
    let desc = core.describe().expect("desc");

    // 1. LRU victim is 16 KiB > nvme_bytes (8 KiB) -> must NOT spill over budget, must evict.
    let mut cfg = PrefixCacheConfig::from_model_desc(
        &desc,
        KvBudget {
            device_bytes: 20 * 1024,
            host_ram_bytes: 0,
            nvme_bytes: 8 * 1024,
        },
    );
    cfg.bytes_per_token = 1024;
    cfg.max_cached_slots = 4;
    let mut cache = PrefixCache::new(cfg);

    let big_lru: Vec<u32> = (100..116).collect(); // 16 KiB
    let s0 = core.slot_alloc().expect("s0");
    let t0 = prefill(&mut core, s0, &big_lru);
    cache
        .cache_post_prefill(&mut core, None, s0, &big_lru, &[], t0, None)
        .expect("cache big_lru");
    core.slot_free(s0).expect("free s0");

    let small_incoming: Vec<u32> = (200..208).collect(); // 8 KiB -> triggers pressure (16+8 > 20)
    let s1 = core.slot_alloc().expect("s1");
    let t1 = prefill(&mut core, s1, &small_incoming);
    cache
        .cache_post_prefill(&mut core, None, s1, &small_incoming, &[], t1, None)
        .expect("cache small_incoming");
    core.slot_free(s1).expect("free s1");

    let u = cache.usage();
    assert_eq!(
        u.nvme_bytes_used, 0,
        "16 KiB victim must not exceed 8 KiB nvme budget"
    );
    assert_eq!(
        cache.len(),
        1,
        "oversized LRU victim must have been evicted"
    );

    // 2. Now LRU victim is 8 KiB (fits in 8 KiB nvme budget) while incoming is 16 KiB (> 8 KiB).
    // Victim MUST spill to Nvme even though incoming_bytes > nvme_bytes!
    let med_incoming: Vec<u32> = (300..316).collect(); // 16 KiB -> 8 + 16 > 20 KiB device budget
    let s2 = core.slot_alloc().expect("s2");
    let t2 = prefill(&mut core, s2, &med_incoming);
    cache
        .cache_post_prefill(&mut core, None, s2, &med_incoming, &[], t2, None)
        .expect("cache med_incoming");
    core.slot_free(s2).expect("free s2");

    let u2 = cache.usage();
    assert_eq!(u2.nvme_bytes_used, 8 * 1024);
    assert!(cache.entries().iter().any(|e| e.tier == KvTier::Nvme));

    // 3. evict_lru preserves entry when core.slot_free fails (no orphaned slot).
    let len_before = cache.len();
    FAIL_SLOT_FREE.store(true, Ordering::Release);
    let evict_res = cache.evict_lru(&mut core, None, None, None);
    FAIL_SLOT_FREE.store(false, Ordering::Release);
    assert!(
        evict_res.is_err(),
        "evict_lru must propagate slot_free error"
    );
    assert_eq!(
        cache.len(),
        len_before,
        "failed slot_free must not drop entry from cache"
    );

    cache.clear(&mut core, None).expect("clear");
    assert_eq!(core.slot_stats().expect("stats").active_slots, 0);
}
