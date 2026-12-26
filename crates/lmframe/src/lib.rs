//! LmFrame Rust umbrella crate.
//!
//! ## Stability Tiers
//! - **Tier 1 (Stable v1.x public embedding API)**: [`Server`], [`ServerBuilder`], [`CoreSource`],
//!   [`RunningServer`], [`ServerError`], and the C11 v1.0 ABI bindings ([`CoreLibrary`],
//!   [`CoreHandle`], [`CoreCreateConfig`], [`TopologyConfig`], [`WeightLoadConfig`],
//!   [`CoreLaunchConfig`], [`CoreMetadata`], [`ValidatedCoreFeatures`], [`LmfCoreVtableV1`],
//!   [`LmfCoreQueryExtensionV1Fn`], [`LmfExtensionHeader`]).
//! - **Tier 2 (Shell plumbing re-exports)**: [`scheduler`], [`http`], [`kv`], [`tokenizer`],
//!   [`weights`], [`telemetry`], and [`axum`] are re-exported for custom routers and harnesses;
//!   internal shell types may evolve between minor releases.
//!
//! ## Canonical Naming Conventions
//! - Product / framework: `LmFrame` (Rust umbrella crate `lmframe`, CLI binary `lmf`)
//! - C11 ABI symbols & types: `lmf_*`, `Lmf*`, `LMF_*` (`include/lmframe_core.h`)
//! - Internal workspace crates: `rk-*`; Python verification harness: `recipe_testkit`
//! - Prometheus metric series prefix: `rk:`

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
    AbiError, CoreCreateConfig, CoreHandle, CoreLaunchConfig, CoreLibrary, CoreMetadata,
    LMF_ABI_VERSION, LMF_ABI_VERSION_MAJOR, LMF_ABI_VERSION_MINOR, LmfCoreQueryExtensionV1Fn,
    LmfCoreVtableV1, LmfExtensionHeader, StatusCode, TopologyConfig, ValidatedCoreFeatures,
    WeightLoadConfig,
};
pub use rk_kv::KvBudget;
pub use rk_scheduler::{DrafterLoadConfig, EngineConfig, SchedulerConfig, SpecMode};
pub use rk_server::{AppState, ENDPOINTS, InferenceBackend, SchedulerBackend, ServerConfig};
pub use rk_telemetry::MetricsRegistry;
pub use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig};

pub use server::{CoreSource, RunningServer, Server, ServerBuilder, ServerError};
