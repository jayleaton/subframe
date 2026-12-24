//! Tiered KV-cache placement and prefix-cache accounting types.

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
}
