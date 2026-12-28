//! Tiered KV-cache placement, content-addressed prefix keys, and hybrid-SSM prefix caching.

pub mod executor;
pub mod prefix_cache;
mod prefix_cache_tier;
pub mod prefix_key;
pub mod spill_store;

pub use executor::KvSlotExecutor;
pub use prefix_cache::PrefixCache;
pub use prefix_key::{
    CachedPrefixInfo, PrefixCacheConfig, PrefixKey, PrefixMatch, common_prefix_len_with_vision,
};
pub use spill_store::{CoreKvSpillStore, KvSlotSpillOps, KvSpillRecord, KvSpillStore};

use rk_telemetry::Sha256;

/// Alias for `rk_abi::SF_CORE_CAP_SLOT_COW` (prefix slot cloning capability bit).
pub const SF_CORE_CAP_SLOT_CLONE: u64 = rk_abi::SF_CORE_CAP_SLOT_COW;

/// Storage tier for a KV cache block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvTier {
    Device,
    HostRam,
    Nvme,
}

/// Content-addressed identifier for a prefix-cache KV block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvBlockId(pub u64);

/// Memory budget across KV storage tiers (in bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBudget {
    pub device_bytes: u64,
    pub host_ram_bytes: u64,
    pub nvme_bytes: u64,
}

impl KvBudget {
    /// Total KV capacity across all configured tiers.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.device_bytes
            .saturating_add(self.host_ram_bytes)
            .saturating_add(self.nvme_bytes)
    }
}

/// Live accounting of cached bytes, blocks, and entries across KV tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TierUsage {
    pub device_bytes_used: u64,
    pub host_ram_bytes_used: u64,
    pub nvme_bytes_used: u64,
    pub cached_entries: usize,
    pub spilled_entries: usize,
    pub cached_tokens: usize,
    pub cached_blocks: usize,
}

impl TierUsage {
    /// Total bytes accounted across all tiers.
    #[must_use]
    pub const fn total_bytes_used(&self) -> u64 {
        self.device_bytes_used
            .saturating_add(self.host_ram_bytes_used)
            .saturating_add(self.nvme_bytes_used)
    }
}

/// Content hash and insertion token offset for one multimodal vision span in a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VisionHashSpan {
    pub insert_token_pos: u32,
    pub content_hash: u64,
}

impl VisionHashSpan {
    #[must_use]
    pub const fn new(insert_token_pos: u32, content_hash: u64) -> Self {
        Self {
            insert_token_pos,
            content_hash,
        }
    }

    /// Construct a vision span descriptor by hashing raw pixel/patch bytes and metadata.
    #[must_use]
    pub fn from_raw(
        dtype: u32,
        width: u32,
        height: u32,
        channels: u32,
        insert_token_pos: u32,
        data: &[u8],
    ) -> Self {
        Self {
            insert_token_pos,
            content_hash: hash_vision_bytes(dtype, width, height, channels, data),
        }
    }
}

/// Compute a deterministic 64-bit SHA-256 content hash for a vision input payload.
#[must_use]
pub fn hash_vision_bytes(dtype: u32, width: u32, height: u32, channels: u32, data: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(b"rk-vision-v1:");
    h.update(&dtype.to_le_bytes());
    h.update(&width.to_le_bytes());
    h.update(&height.to_le_bytes());
    h.update(&channels.to_le_bytes());
    h.update(&(data.len() as u64).to_le_bytes());
    h.update(data);
    let digest = h.finalize_clone();
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_budget_sums_all_tiers() {
        let budget = KvBudget {
            device_bytes: 8 << 30,
            host_ram_bytes: 16 << 30,
            nvme_bytes: 128 << 30,
        };
        assert_eq!(budget.total_bytes(), 152 << 30);
    }

    #[test]
    fn vision_hash_distinguishes_payload_and_dimensions() {
        let h1 = hash_vision_bytes(0, 16, 16, 3, &[1u8; 64]);
        let h2 = hash_vision_bytes(0, 16, 16, 3, &[2u8; 64]);
        let h3 = hash_vision_bytes(0, 32, 16, 3, &[1u8; 64]);
        assert_ne!(h1, h2);
        assert_ne!(h1, h3);
        assert_eq!(h1, hash_vision_bytes(0, 16, 16, 3, &[1u8; 64]));
    }
}
