//! Integration tests for `rk-kv` against `rk-mock-core` (both static vtable and `dlopen` cdylib):
//! prefix hit/miss, vision-hash disambiguation, hybrid-SSM `(cache_slot, first_greedy_token)`
//! clone parity, tiered `KvBudget` spill/restore, and LRU eviction before `LMF_ERR_NO_FREE_SLOTS`.

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, LMF_DTYPE_U8, LMF_STEP_DECODE,
    LMF_STEP_PREFILL, StatusCode, StepInputView, StepOutputView, WeightLoadConfig,
};
use rk_kv::{KvBudget, KvTier, PrefixCache, PrefixCacheConfig, VisionHashSpan};
use rk_telemetry::MetricsRegistry;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn locate_mock_cdylib() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("target/<profile>/deps");
    let target_dir = deps_dir.parent().expect("target/<profile>");
    let lib_name = if cfg!(target_os = "macos") {
        "librk_mock_core.dylib"
    } else if cfg!(target_os = "windows") {
        "rk_mock_core.dll"
    } else {
        "librk_mock_core.so"
    };
    let in_deps = deps_dir.join(lib_name);
    if in_deps.exists() {
        return in_deps;
    }
    target_dir.join(lib_name)
}

fn create_mock_core(lib: Arc<CoreLibrary>, max_slots: u32) -> CoreHandle {
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: max_slots,
            max_seq_len: 1024,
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
            mode: LMF_STEP_PREFILL,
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
                mode: LMF_STEP_DECODE,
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

fn run_prefix_cache_suite(lib: Arc<CoreLibrary>) {
    // 1. Hybrid-SSM `(cache_slot, first_greedy_token)` exact & prefix-extension parity + drafter clone.
    let mut core = create_mock_core(Arc::clone(&lib), 16);
    let mut drafter = core.load_drafter("mock/drafter", 7, 0).expect("drafter");
    let desc = core.describe().expect("describe");
    let budget = KvBudget {
        device_bytes: 16 << 20,
        host_ram_bytes: 0,
        nvme_bytes: 0,
    };
    let mut cache = PrefixCache::new(PrefixCacheConfig::from_model_desc(&desc, budget));
    let metrics = MetricsRegistry::new();

    let prompt_a: Vec<u32> = (100..132).collect();
    // Cold miss
    assert!(
        cache
            .clone_prefix_slot(
                &mut core,
                Some(&mut drafter),
                &prompt_a,
                &[],
                true,
                Some(&metrics)
            )
            .expect("miss")
            .is_none()
    );
    assert_eq!(metrics.prefix_cache_misses_total.load(Ordering::Relaxed), 1);

    // Cold prefill + absorb + post-prefill cache snapshot
    let slot_cold = cache
        .alloc_slot_with_eviction(&mut core, Some(&mut drafter), Some(&metrics))
        .expect("alloc");
    let first_cold = prefill_tokens(&mut core, slot_cold, 0, &prompt_a);
    drafter
        .absorb(&[slot_cold], &[prompt_a.len() as u32])
        .expect("absorb");
    let block_id = cache
        .cache_post_prefill(
            &mut core,
            Some(&mut drafter),
            slot_cold,
            &prompt_a,
            &[],
            first_cold,
            Some(&metrics),
        )
        .expect("cache_post_prefill")
        .expect("cached block id");
    let cold_stream = decode_n(&mut core, slot_cold, prompt_a.len() as u32, first_cold, 24);
    core.slot_free(slot_cold).expect("free");

    // Exact match hit skips prefill and matches cold decode bit-for-bit
    let hit = cache
        .clone_prefix_slot(
            &mut core,
            Some(&mut drafter),
            &prompt_a,
            &[],
            true,
            Some(&metrics),
        )
        .expect("exact hit")
        .expect("expected prefix hit");
    assert!(hit.exact_prompt_match);
    assert_eq!(hit.matched_tokens, prompt_a.len());
    assert_eq!(hit.first_greedy_token, Some(first_cold));
    assert_eq!(hit.cache_block_id, block_id);
    let exact_stream = decode_n(
        &mut core,
        hit.dst_slot_id,
        prompt_a.len() as u32,
        hit.first_greedy_token.expect("first token"),
        24,
    );
    assert_eq!(
        exact_stream, cold_stream,
        "hybrid-SSM cached exact clone must match fresh uncached decode bit-for-bit"
    );
    core.slot_free(hit.dst_slot_id).expect("free exact");

    // Prefix extension `prompt_a + ext` clones at `prompt_a.len()` and only prefills `ext`
    let mut prompt_ext = prompt_a.clone();
    prompt_ext.extend_from_slice(&[901, 902, 903, 904, 905, 906]);
    let slot_fresh_ext = core.slot_alloc().expect("fresh ext");
    let first_fresh_ext = prefill_tokens(&mut core, slot_fresh_ext, 0, &prompt_ext);
    let fresh_ext_stream = decode_n(
        &mut core,
        slot_fresh_ext,
        prompt_ext.len() as u32,
        first_fresh_ext,
        24,
    );
    core.slot_free(slot_fresh_ext).expect("free fresh ext");

    let ext_hit = cache
        .clone_prefix_slot(
            &mut core,
            Some(&mut drafter),
            &prompt_ext,
            &[],
            true,
            Some(&metrics),
        )
        .expect("ext hit")
        .expect("expected prefix extension hit");
    assert!(!ext_hit.exact_prompt_match);
    assert_eq!(ext_hit.matched_tokens, prompt_a.len());
    assert_eq!(ext_hit.first_greedy_token, None);
    let first_cached_ext = prefill_tokens(
        &mut core,
        ext_hit.dst_slot_id,
        ext_hit.matched_tokens as u32,
        &prompt_ext[ext_hit.matched_tokens..],
    );
    let cached_ext_stream = decode_n(
        &mut core,
        ext_hit.dst_slot_id,
        prompt_ext.len() as u32,
        first_cached_ext,
        24,
    );
    assert_eq!(
        cached_ext_stream, fresh_ext_stream,
        "hybrid-SSM prefix extension clone must match fresh prefill+decode bit-for-bit"
    );
    core.slot_free(ext_hit.dst_slot_id).expect("free ext");

    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 2);
    assert_eq!(
        metrics
            .prefix_cache_cached_tokens_total
            .load(Ordering::Relaxed),
        (prompt_a.len() * 2) as u64
    );

    // 2. Vision-hash & insert_token_pos disambiguation
    let vis_a = VisionHashSpan::from_raw(LMF_DTYPE_U8, 16, 16, 3, 20, &[1u8; 64]);
    let vis_b = VisionHashSpan::from_raw(LMF_DTYPE_U8, 16, 16, 3, 20, &[2u8; 64]);
    let vis_a_moved = VisionHashSpan::from_raw(LMF_DTYPE_U8, 16, 16, 3, 24, &[1u8; 64]);

    let mm_prompt: Vec<u32> = (200..236).collect();
    let s_mm = core.slot_alloc().expect("alloc mm");
    let first_mm = prefill_tokens(&mut core, s_mm, 0, &mm_prompt);
    cache
        .cache_post_prefill(
            &mut core,
            Some(&mut drafter),
            s_mm,
            &mm_prompt,
            &[vis_a],
            first_mm,
            Some(&metrics),
        )
        .expect("cache mm");
    core.slot_free(s_mm).expect("free mm");

    // Same tokens + identical vision hash + identical pos -> HIT
    let mm_hit = cache
        .clone_prefix_slot(
            &mut core,
            Some(&mut drafter),
            &mm_prompt,
            &[vis_a],
            true,
            Some(&metrics),
        )
        .expect("mm hit")
        .expect("expected mm hit");
    assert_eq!(mm_hit.matched_tokens, mm_prompt.len());
    core.slot_free(mm_hit.dst_slot_id).expect("free mm hit");

    // Same tokens + different vision hash at pos 20 -> MUST MISS (no stale image reuse)
    let mm_diff_hash = cache
        .clone_prefix_slot(
            &mut core,
            Some(&mut drafter),
            &mm_prompt,
            &[vis_b],
            true,
            Some(&metrics),
        )
        .expect("mm diff hash");
    assert!(
        mm_diff_hash.is_none(),
        "different vision content hash must not reuse cached prefix"
    );

    // Same tokens + same image moved to pos 24 -> MUST MISS
    let mm_diff_pos = cache
        .clone_prefix_slot(
            &mut core,
            Some(&mut drafter),
            &mm_prompt,
            &[vis_a_moved],
            true,
            Some(&metrics),
        )
        .expect("mm diff pos");
    assert!(
        mm_diff_pos.is_none(),
        "different insert_token_pos must not reuse cached prefix"
    );

    // Same tokens with NO vision spans -> MUST MISS
    let mm_text_only = cache
        .clone_prefix_slot(
            &mut core,
            Some(&mut drafter),
            &mm_prompt,
            &[],
            true,
            Some(&metrics),
        )
        .expect("mm text only");
    assert!(
        mm_text_only.is_none(),
        "text-only prompt must not reuse multimodal cached prefix"
    );

    cache.clear(&mut core, Some(&mut drafter)).expect("clear");
    drop(drafter);
    drop(core);

    // 3. LRU eviction under slot pressure before `LMF_ERR_NO_FREE_SLOTS`
    let mut small_core = create_mock_core(Arc::clone(&lib), 4);
    let small_desc = small_core.describe().expect("describe small");
    let mut lru_cfg = PrefixCacheConfig::from_model_desc(&small_desc, budget);
    lru_cfg.max_cached_slots = 4;
    let mut lru_cache = PrefixCache::new(lru_cfg);
    let lru_metrics = MetricsRegistry::new();

    let p0: Vec<u32> = (10..20).collect();
    let p1: Vec<u32> = (30..40).collect();
    let p2: Vec<u32> = (50..60).collect();

    for p in [&p0, &p1, &p2] {
        let s = lru_cache
            .alloc_slot_with_eviction(&mut small_core, None, Some(&lru_metrics))
            .expect("alloc temp");
        let first = prefill_tokens(&mut small_core, s, 0, p);
        lru_cache
            .cache_post_prefill(&mut small_core, None, s, p, &[], first, Some(&lru_metrics))
            .expect("cache p");
        small_core.slot_free(s).expect("free temp");
    }
    assert_eq!(lru_cache.len(), 3);

    // Touch `p0` so `p1` becomes the LRU entry!
    let touch = lru_cache
        .clone_prefix_slot(&mut small_core, None, &p0, &[], true, Some(&lru_metrics))
        .expect("touch p0")
        .expect("hit p0");
    small_core.slot_free(touch.dst_slot_id).expect("free touch");

    // Pool has 4 slots total, 3 used by cache -> allocate 2 active slots:
    // First takes the 1 free slot; second MUST evict `p1` (LRU) instead of failing with NoFreeSlots!
    let a0 = lru_cache
        .alloc_slot_with_eviction(&mut small_core, None, Some(&lru_metrics))
        .expect("alloc a0");
    let a1 = lru_cache
        .alloc_slot_with_eviction(&mut small_core, None, Some(&lru_metrics))
        .expect("alloc a1 via LRU eviction");
    assert_eq!(lru_cache.len(), 2);
    assert_eq!(
        lru_metrics
            .prefix_cache_evictions_total
            .load(Ordering::Relaxed),
        1
    );

    // Allocate 2 more active slots -> evicts `p2` and `p0`; 5th alloc must surface NoFreeSlots!
    let a2 = lru_cache
        .alloc_slot_with_eviction(&mut small_core, None, Some(&lru_metrics))
        .expect("alloc a2");
    let a3 = lru_cache
        .alloc_slot_with_eviction(&mut small_core, None, Some(&lru_metrics))
        .expect("alloc a3");
    assert_eq!(lru_cache.len(), 0);
    let err = lru_cache
        .alloc_slot_with_eviction(&mut small_core, None, Some(&lru_metrics))
        .expect_err("all 4 slots active must surface NoFreeSlots");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::NoFreeSlots,
            ..
        }
    ));
    for s in [a0, a1, a2, a3] {
        small_core.slot_free(s).expect("free active");
    }

    // 4. Tiered `KvBudget` spill & restore
    let spill_budget = KvBudget {
        device_bytes: 16 * 1024,
        host_ram_bytes: 0,
        nvme_bytes: 64 * 1024,
    };
    let mut spill_cfg = PrefixCacheConfig::from_model_desc(&small_desc, spill_budget);
    spill_cfg.bytes_per_token = 1024;
    spill_cfg.max_cached_slots = 3;
    let mut spill_cache = PrefixCache::new(spill_cfg);
    let spill_metrics = MetricsRegistry::new();

    let s1 = small_core.slot_alloc().expect("s1");
    let tok1 = prefill_tokens(&mut small_core, s1, 0, &p0);
    spill_cache
        .cache_post_prefill(
            &mut small_core,
            None,
            s1,
            &p0,
            &[],
            tok1,
            Some(&spill_metrics),
        )
        .expect("cache p0");
    small_core.slot_free(s1).expect("free s1");

    // Second 10-token prompt exceeds 16 KiB device budget -> spills `p0` to Nvme!
    let s2 = small_core.slot_alloc().expect("s2");
    let tok2 = prefill_tokens(&mut small_core, s2, 0, &p1);
    spill_cache
        .cache_post_prefill(
            &mut small_core,
            None,
            s2,
            &p1,
            &[],
            tok2,
            Some(&spill_metrics),
        )
        .expect("cache p1 triggers spill");
    small_core.slot_free(s2).expect("free s2");

    let usage = spill_cache.usage();
    assert_eq!(usage.spilled_entries, 1);
    assert_eq!(usage.nvme_bytes_used, 10 * 1024);
    assert_eq!(usage.device_bytes_used, 10 * 1024);
    assert_eq!(
        spill_metrics
            .prefix_cache_spills_total
            .load(Ordering::Relaxed),
        1
    );
    assert!(spill_cache.entries().iter().any(|e| e.tier == KvTier::Nvme));

    // Matching spilled `p0` automatically restores it to Device before cloning!
    let restored_hit = spill_cache
        .clone_prefix_slot(&mut small_core, None, &p0, &[], true, Some(&spill_metrics))
        .expect("restore+clone p0")
        .expect("hit p0");
    assert_eq!(restored_hit.first_greedy_token, Some(tok1));
    assert_eq!(
        spill_metrics
            .prefix_cache_restores_total
            .load(Ordering::Relaxed),
        1
    );
    small_core
        .slot_free(restored_hit.dst_slot_id)
        .expect("free restored");
    spill_cache.clear(&mut small_core, None).expect("clear");
    assert_eq!(small_core.slot_stats().expect("stats").active_slots, 0);
}

#[test]
fn prefix_cache_suite_static_and_dynamic() {
    let static_lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("static");
    run_prefix_cache_suite(static_lib);

    let cdylib = locate_mock_cdylib();
    // SAFETY: Loading freshly compiled `rk-mock-core` cdylib from Cargo's target directory.
    let dyn_lib = unsafe { CoreLibrary::load_dynamic(&cdylib) }.expect("dlopen");
    run_prefix_cache_suite(dyn_lib);
}
