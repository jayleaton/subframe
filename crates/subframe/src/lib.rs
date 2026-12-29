//! SubFrame Rust umbrella crate.
//!
//! ## Stability Tiers
//! - **Tier 1 (Stable v1.x public embedding API)**: [`Server`], [`ServerBuilder`], [`CoreSource`],
//!   [`RunningServer`], [`ServerError`], [`ports`] (first-class Ports & Adapters traits and default
//!   adapters), and the C11 v1.0 ABI bindings ([`CoreLibrary`], [`CoreHandle`],
//!   [`CoreCreateConfig`], [`TopologyConfig`], [`WeightLoadConfig`], [`CoreLaunchConfig`],
//!   [`CoreMetadata`], [`ValidatedCoreFeatures`], [`SfCoreVtableV1`],
//!   [`SfCoreQueryExtensionV1Fn`], [`SfExtensionHeader`]).
//! - **Tier 2 (Shell plumbing re-exports)**: [`scheduler`], [`http`], [`kv`], [`tokenizer`],
//!   [`weights`], [`telemetry`], and [`axum`] are re-exported for custom routers and harnesses;
//!   internal shell types may evolve between minor releases.
//!
//! ## Canonical Naming Conventions
//! - Product / framework: `SubFrame` (Rust umbrella crate `subframe`, CLI binary `subframe`)
//! - C11 ABI symbols & types: `sf_*`, `Sf*`, `SF_*` (`include/subframe_core.h`)
//! - Internal workspace crates: `rk-*`; Python verification harness: `recipe_testkit`
//! - Prometheus metric series prefix: `rk:`

pub mod builder;
pub mod ports;
pub mod server;
pub mod worker;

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
    SF_ABI_VERSION, SF_ABI_VERSION_MAJOR, SF_ABI_VERSION_MINOR, SF_EXT_SAMPLED_DRAFT_V1,
    SF_EXT_SAMPLING_STEP_V1, SfCoreQueryExtensionV1Fn, SfCoreVtableV1,
    SfDraftProposeSampledExtV1, SfDraftProposeSampledFn, SfExtensionHeader, SfSamplingStepExtV1,
    SfSamplingStepFn, SfSlotSamplingParamsV1, StatusCode, TopologyConfig, ValidatedCoreFeatures,
    WeightLoadConfig,
};
pub use rk_kv::{CoreKvSpillStore, KvBudget, KvSlotSpillOps, KvSpillRecord, KvSpillStore, KvTier};
pub use rk_scheduler::{
    AdmissionContext, CoordinatorRendezvous, DEFAULT_BURST_COALESCE_MS, DecodeRoute,
    DecodeRouteContext, DefaultSchedulerPolicy, DraftWidthContext, DrafterLoadConfig, EngineConfig,
    FollowerConfig, SchedulerConfig, SchedulerPolicy, SpecMode, WaitingCandidate, run_follower,
};
pub use rk_server::{
    AppState, DefaultOutputCodec, ENDPOINTS, InferenceBackend, OutputCodec, OutputCodecStream,
    OutputParseConfig, OutputStreamDelta, ParsedOutput, SchedulerBackend, ServerConfig,
    ToolCallFunction, ToolCallOutput,
};
pub use rk_telemetry::MetricsRegistry;
pub use rk_tokenizer::{
    ChatFormatOptions, ChatMessage, JinjaPromptFormatter, MockTokenizer, PromptFormatter,
    ThinkTags, Tokenizer, TokenizerConfig, TokenizerError,
};

pub use server::{CoreSource, RunningServer, Server, ServerBuilder, ServerError};
pub use worker::{Worker, WorkerBuilder};
