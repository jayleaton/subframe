//! OpenAI-compatible HTTP/SSE server shell configuration and standard endpoint contract.

use rk_abi::CoreMetadata;
use rk_scheduler::SchedulerConfig;
use rk_telemetry::{LoadSnapshot, MetricsRegistry};

/// Canonical HTTP endpoints exposed by every `recipe-kit` server.
pub const ENDPOINTS: &[&str] = &[
    "/health",
    "/metrics",
    "/v1/load",
    "/v1/models",
    "/v1/capabilities",
    "/tokenize",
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

/// Top-level shell handle wiring immutable ABI metadata and telemetry.
#[derive(Debug)]
pub struct ServerShell {
    pub config: ServerConfig,
    pub metadata: CoreMetadata,
    pub metrics: MetricsRegistry,
}

impl ServerShell {
    /// Construct a shell after validating the model core's ABI major version.
    ///
    /// # Errors
    /// Returns an error string when `metadata.model.abi_version` is incompatible with this shell.
    pub fn new(config: ServerConfig, metadata: CoreMetadata) -> Result<Self, String> {
        if !metadata.is_compatible() {
            let major = metadata.model.abi_version >> 16;
            let minor = metadata.model.abi_version & 0xffff;
            return Err(format!("incompatible rk-abi version {major}.{minor}"));
        }
        Ok(Self {
            config,
            metadata,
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
    use rk_abi::{RkDeviceCaps, RkIsaCaps, RkModelDesc};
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
        let model = RkModelDesc {
            abi_version: 2u32 << 16,
            ..Default::default()
        };
        let bad_meta = CoreMetadata {
            isa: RkIsaCaps::default(),
            device: RkDeviceCaps::default(),
            model,
            capabilities_json: "{}".to_string(),
        };
        assert!(ServerShell::new(sample_config(), bad_meta).is_err());
    }
}
