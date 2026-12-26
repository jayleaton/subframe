//! LmFrame Rust umbrella crate.
//!
//! Exposes a zero-overhead library mode (`lmframe::Server::builder(core)`) alongside
//! ergonomic re-exports of the LmFrame C11 ABI (`abi`), scheduler (`scheduler`),
//! HTTP/SSE shell (`server`), KV prefix cache (`kv`), tokenizer (`tokenizer`),
//! safetensors loader (`weights`), and telemetry (`telemetry`).

pub mod server;

pub use axum;
pub use rk_abi as abi;
pub use rk_kv as kv;
pub use rk_scheduler as scheduler;
pub use rk_server as http;
pub use rk_telemetry as telemetry;
pub use rk_tokenizer as tokenizer;
pub use rk_weights as weights;

pub use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, LMF_ABI_VERSION,
    LMF_ABI_VERSION_MAJOR, LMF_ABI_VERSION_MINOR, LmfCoreVtableV1, StatusCode, WeightLoadConfig,
};
pub use rk_kv::KvBudget;
pub use rk_scheduler::{DrafterLoadConfig, EngineConfig, SchedulerConfig, SpecMode};
pub use rk_server::{AppState, ENDPOINTS, InferenceBackend, SchedulerBackend, ServerConfig};
pub use rk_telemetry::MetricsRegistry;
pub use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig};

pub use server::{CoreSource, RunningServer, Server, ServerBuilder, ServerError};
