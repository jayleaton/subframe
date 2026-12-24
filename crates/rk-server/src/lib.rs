//! OpenAI-compatible HTTP/SSE server shell configuration and standard endpoint contract.

use rk_abi::RkCoreCaps;
use rk_scheduler::SchedulerConfig;
use rk_telemetry::{LoadSnapshot, MetricsRegistry};

/// Canonical HTTP endpoints exposed by every `recipe-kit` server.
pub const ENDPOINTS: &[&str] = &[
    "/health",
    "/metrics",
    "/v1/load",
    "/v1/models",
    "/v1/completions",
    "/v1/chat/completions",
];

/// Configuration required to boot an `rk-server` instance.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub model_name: String,
    pub scheduler: SchedulerConfig,
}

/// Top-level shell handle wiring ABI capabilities and telemetry.
#[derive(Debug)]
pub struct ServerShell {
    pub config: ServerConfig,
    pub caps: RkCoreCaps,
    pub metrics: MetricsRegistry,
}

impl ServerShell {
    /// Construct a shell after validating the model core's ABI version.
    ///
    /// # Errors
    /// Returns an error string when `caps.abi_version` does not match this shell's ABI.
    pub fn new(config: ServerConfig, caps: RkCoreCaps) -> Result<Self, String> {
        if !caps.is_compatible() {
            return Err(format!("incompatible rk-abi version {}", caps.abi_version));
        }
        Ok(Self {
            config,
            caps,
            metrics: MetricsRegistry::new(),
        })
    }

    /// Return a zero-load initial snapshot prior to accepting HTTP traffic.
    #[must_use]
    pub fn initial_load(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rk_abi::{RK_ABI_VERSION, RkBackend};
    use rk_kv::KvBudget;

    fn sample_config() -> ServerConfig {
        ServerConfig {
            bind_addr: "127.0.0.1:8080".to_string(),
            model_name: "example-model".to_string(),
            scheduler: SchedulerConfig {
                max_batch_size: 16,
                max_context_tokens: 49_152,
                kv_budget: KvBudget {
                    device_bytes: 4 << 30,
                    host_ram_bytes: 8 << 30,
                    nvme_bytes: 0,
                },
            },
        }
    }

    #[test]
    fn rejects_incompatible_abi_version() {
        let bad_caps = RkCoreCaps {
            abi_version: RK_ABI_VERSION + 1,
            backend: RkBackend::Cpu,
            max_context_tokens: 4096,
            max_batch_size: 4,
            supports_prefix_cache: 0,
            supports_speculative: 0,
            supports_deterministic_seed: 1,
            _reserved: 0,
        };
        assert!(ServerShell::new(sample_config(), bad_caps).is_err());
    }
}
