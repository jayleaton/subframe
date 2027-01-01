//! OpenAI-compatible HTTP/SSE server shell (`tokio` + `axum`) and inference backend seam.

pub mod backend;
pub mod channel_framing;
pub mod codec;
mod collect;
pub mod dp_proxy;
mod handlers;
mod reload;
pub mod routes;
mod sse;
mod sse_emit;
mod stop;
mod stream;
mod teacher_force;
pub mod tools;
mod tools_scan;
mod tools_stream;
mod tools_xml;
pub mod types;
mod validate;
mod vision;
mod vision_image;

pub use backend::{
    BackendError, BackendErrorKind, InferenceBackend, InferenceRequest, InferenceStream,
    MockCoreBackend, ReloadRequest, SchedulerBackend, TeacherForceDispatch, TeacherForceRequest,
    TeacherForceResponse, TeacherForceRow, TokenEvent, weight_format_name,
};
pub use codec::{
    DefaultOutputCodec, OutputCodec, OutputCodecStream, OutputParseConfig, OutputStreamDelta,
    ParsedOutput,
};
pub use routes::{AppState, build_router, serve};
pub use tools::{
    Sha256, StreamToolDelta, StreamingToolParser, TokenHashDigest, TokenHasher, ToolCallFunction,
    ToolCallOutput, extract_tool_calls, sha256_bytes,
};
pub use types::ApiError;

use rk_abi::{CoreMetadata, TopologyConfig};
use rk_scheduler::{MAX_TEACHER_FORCE_ENTRIES, SchedulerConfig};
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use rk_tokenizer::ThinkTags;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Canonical HTTP endpoints exposed by every `subframe` server.
pub const ENDPOINTS: &[&str] = &[
    "/health",
    "/metrics",
    "/v1/load",
    "/v1/models",
    "/v1/capabilities",
    "/tokenize",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/internal/teacher_force",
    "/v1/internal/reload",
];

/// Configuration required to boot an `rk-server` instance.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub model_name: String,
    pub scheduler: SchedulerConfig,
    pub topology: TopologyConfig,
    pub allow_reload: bool,
    /// Optional explicit toggle for `/v1/internal/teacher_force`.
    /// When `None` (default), teacher-force is allowed ONLY on loopback bind addresses.
    pub allow_teacher_force: Option<bool>,
    /// Maximum `(eval_rows * top_k)` entries permitted per `/v1/internal/teacher_force` call.
    pub max_teacher_force_entries: usize,
    /// Canonical directory roots permitted for `/v1/internal/reload` `core_path` / `model_dir`.
    pub reload_allowed_dirs: Vec<PathBuf>,
    /// Optional path to the dynamic core library loaded at startup (for same-path reload checks).
    pub initial_core_path: Option<PathBuf>,
    /// Optional reasoning/think tag markers (opt-in; disabled by default).
    pub think_tags: Option<ThinkTags>,
}

impl ServerConfig {
    /// Create a server configuration with hot-reload and reasoning splitting disabled by default.
    #[must_use]
    pub fn new(bind_addr: String, model_name: String, scheduler: SchedulerConfig) -> Self {
        Self {
            bind_addr,
            model_name,
            scheduler,
            topology: TopologyConfig::default(),
            allow_reload: false,
            allow_teacher_force: None,
            max_teacher_force_entries: MAX_TEACHER_FORCE_ENTRIES,
            reload_allowed_dirs: Vec::new(),
            initial_core_path: None,
            think_tags: None,
        }
    }

    /// Return `true` when `/v1/internal/teacher_force` is authorized for this server config.
    #[must_use]
    pub fn teacher_force_allowed(&self) -> bool {
        match self.allow_teacher_force {
            Some(explicit) => explicit,
            None => is_loopback_bind(&self.bind_addr),
        }
    }
}

/// Return `true` when `bind_addr` refers strictly to a loopback interface (`127.0.0.1`, `::1`, `localhost`).
#[must_use]
pub fn is_loopback_bind(bind_addr: &str) -> bool {
    let trimmed = bind_addr.trim();
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }
    let host = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        trimmed.rsplit_once(':').map_or(trimmed, |(h, _)| h)
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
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
    use rk_abi::{SfDeviceCaps, SfIsaCaps, SfModelDesc};
    use rk_kv::KvBudget;

    fn sample_config() -> ServerConfig {
        ServerConfig::new(
            "127.0.0.1:8080".to_string(),
            "example-model".to_string(),
            SchedulerConfig {
                max_batch_size: 16,
                max_context_tokens: 49_152,
                kv_budget: KvBudget {
                    device_bytes: 4 << 30,
                    host_ram_bytes: 8 << 30,
                    nvme_bytes: 0,
                },
            },
        )
    }

    #[test]
    fn rejects_incompatible_abi_version() {
        let model = SfModelDesc {
            abi_version: 2u32 << 16,
            ..Default::default()
        };
        let bad_meta = CoreMetadata {
            isa: SfIsaCaps::default(),
            device: SfDeviceCaps::default(),
            model,
            capabilities_json: "{}".to_string(),
            features: Default::default(),
        };
        assert!(ServerShell::new(sample_config(), bad_meta).is_err());
    }
}
