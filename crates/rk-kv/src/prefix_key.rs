//! Content-addressed prefix keys, configuration, and multimodal prefix-match helpers.

use crate::{KvBlockId, KvBudget, KvTier, SF_CORE_CAP_SLOT_CLONE, VisionHashSpan};
use rk_abi::{SF_CORE_CAP_SLOT_SPILL, SF_STATE_RECURRENT_SSM, SfModelDesc};
use rk_telemetry::Sha256;

const DEFAULT_KV_PAGE_TOKENS: u32 = 16;
const DEFAULT_BYTES_PER_TOKEN: u64 = 1024;

/// Configuration governing prefix-cache alignment, hybrid-SSM semantics, and eviction budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheConfig {
    pub budget: KvBudget,
    pub kv_page_tokens: u32,
    pub max_cached_slots: usize,
    pub bytes_per_token: u64,
    pub hybrid_ssm: bool,
    pub supports_slot_cow: bool,
    pub supports_slot_spill: bool,
    pub min_prefix_tokens: usize,
}

impl PrefixCacheConfig {
    /// Derive cache configuration directly from `SfModelDesc` and a configured `KvBudget`.
    #[must_use]
    pub fn from_model_desc(desc: &SfModelDesc, budget: KvBudget) -> Self {
        let page = if desc.kv_page_tokens == 0 {
            DEFAULT_KV_PAGE_TOKENS
        } else {
            desc.kv_page_tokens
        };
        let total_pool = desc.kv_pool_bytes.saturating_add(desc.recurrent_pool_bytes);
        let capacity_tokens = u64::from(desc.max_batch_slots.max(1))
            .saturating_mul(u64::from(desc.max_seq_len.max(1)));
        let bytes_per_token = if total_pool > 0 && capacity_tokens > 0 {
            (total_pool / capacity_tokens).max(64)
        } else {
            DEFAULT_BYTES_PER_TOKEN
        };
        let max_cached_slots = ((desc.max_batch_slots as usize) / 2).max(1);
        Self {
            budget,
            kv_page_tokens: page,
            max_cached_slots,
            bytes_per_token,
            hybrid_ssm: (desc.state_flags & SF_STATE_RECURRENT_SSM) != 0,
            supports_slot_cow: (desc.core_cap_flags & SF_CORE_CAP_SLOT_CLONE) != 0,
            supports_slot_spill: (desc.core_cap_flags & SF_CORE_CAP_SLOT_SPILL) != 0,
            min_prefix_tokens: 1,
        }
    }
}

/// Content-addressed key for a cached prompt prefix `(token_ids, vision_content_hashes, insert_token_pos)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixKey {
    pub tokens: Vec<u32>,
    pub vision_spans: Vec<VisionHashSpan>,
    pub content_id: KvBlockId,
    pub page_blocks: Vec<KvBlockId>,
}

impl PrefixKey {
    /// Construct a canonicalized key and chained page-aligned content-addressed block IDs.
    #[must_use]
    pub fn new(tokens: &[u32], vision_spans: &[VisionHashSpan], kv_page_tokens: u32) -> Self {
        let mut canon_vision = vision_spans.to_vec();
        canon_vision.sort_unstable();

        let page = (kv_page_tokens.max(1)) as usize;
        let num_pages = tokens.len().div_ceil(page);
        let mut page_blocks = Vec::with_capacity(num_pages);
        let mut prev_block = 0u64;
        let mut vis_cursor = 0usize;

        for page_idx in 0..num_pages {
            let start = page_idx * page;
            let end = (start + page).min(tokens.len());
            let mut h = Sha256::new();
            h.update(b"rk-kv-page-v1:");
            h.update(&prev_block.to_le_bytes());
            h.update(&(start as u32).to_le_bytes());
            h.update(&(end as u32).to_le_bytes());
            for &tok in &tokens[start..end] {
                h.update(&tok.to_le_bytes());
            }
            while vis_cursor < canon_vision.len()
                && (canon_vision[vis_cursor].insert_token_pos as usize) < end
            {
                let span = canon_vision[vis_cursor];
                h.update(&span.insert_token_pos.to_le_bytes());
                h.update(&span.content_hash.to_le_bytes());
                vis_cursor += 1;
            }
            let d = h.finalize_clone();
            let block_id = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
            page_blocks.push(KvBlockId(block_id));
            prev_block = block_id;
        }

        // Fold any trailing vision spans positioned at or beyond tokens.len() into the root content ID.
        let mut full = Sha256::new();
        full.update(b"rk-kv-key-v1:");
        full.update(&prev_block.to_le_bytes());
        full.update(&(tokens.len() as u64).to_le_bytes());
        for span in &canon_vision[vis_cursor..] {
            full.update(&span.insert_token_pos.to_le_bytes());
            full.update(&span.content_hash.to_le_bytes());
        }
        let d = full.finalize_clone();
        let content_id = KvBlockId(u64::from_le_bytes([
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
        ]));

        Self {
            tokens: tokens.to_vec(),
            vision_spans: canon_vision,
            content_id,
            page_blocks,
        }
    }
}

/// Compute the longest matching token prefix where both token IDs AND all vision spans
/// (`insert_token_pos`, `content_hash`) before that cut match identically.
#[must_use]
pub fn common_prefix_len_with_vision(
    a_tokens: &[u32],
    a_vision_sorted: &[VisionHashSpan],
    b_tokens: &[u32],
    b_vision_sorted: &[VisionHashSpan],
) -> usize {
    let mut common = a_tokens
        .iter()
        .zip(b_tokens.iter())
        .take_while(|(x, y)| x == y)
        .count();

    let mut ia = 0usize;
    let mut ib = 0usize;
    while common > 0 {
        let sa = a_vision_sorted
            .get(ia)
            .filter(|s| (s.insert_token_pos as usize) < common);
        let sb = b_vision_sorted
            .get(ib)
            .filter(|s| (s.insert_token_pos as usize) < common);
        match (sa, sb) {
            (None, None) => break,
            (Some(a), Some(b)) if a == b => {
                ia += 1;
                ib += 1;
            }
            (Some(a), Some(b)) => {
                common = common.min(a.insert_token_pos.min(b.insert_token_pos) as usize);
                break;
            }
            (Some(a), None) => {
                common = common.min(a.insert_token_pos as usize);
                break;
            }
            (None, Some(b)) => {
                common = common.min(b.insert_token_pos as usize);
                break;
            }
        }
    }
    common
}

/// Result returned when `PrefixCache::clone_prefix_slot` hits a cached prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixMatch {
    pub dst_slot_id: u32,
    pub matched_tokens: usize,
    pub exact_prompt_match: bool,
    pub first_greedy_token: Option<u32>,
    pub cache_block_id: KvBlockId,
    /// `true` when either no external drafter is attached or `dst_slot_id`'s drafter state
    /// is synced to `matched_tokens`; `false` when the drafter lacked clone or spill parity
    /// and its slot was reset instead.
    pub drafter_state_synced: bool,
}

/// Read-only inspection summary of one cached prefix entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedPrefixInfo {
    pub cache_slot: u32,
    pub seq_len: usize,
    pub first_greedy_token: u32,
    pub content_id: KvBlockId,
    pub tier: KvTier,
    pub estimated_bytes: u64,
    pub hit_count: u64,
    pub last_used_tick: u64,
}
