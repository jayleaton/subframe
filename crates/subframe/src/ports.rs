//! First-class **Ports & Adapters** surface for the SubFrame Rust serving shell.
//!
//! SubFrame organizes every major runtime subsystem behind an explicit port with a zero-config
//! shipped default adapter so model recipes and embedded services can swap any layer without
//! forking the shell:
//!
//! | Port | Trait / ABI Surface | Shipped Default Adapter | `ServerBuilder` Hook |
//! | --- | --- | --- | --- |
//! | **1. Model Core & KV** | C11 `SfCoreVtableV1` (`include/subframe_core.h`) + `CoreSource` + `InferenceBackend` | `CoreLibrary` + `SchedulerBackend` (100% opaque KV/SSM layout behind `slot_id`) | `Server::builder(core)` / `Server::from_state(...)` |
//! | **2. KV Spill / Prefix Store** | [`KvSpillStore`] (`KvSlotSpillOps`, `KvSpillRecord`) | [`CoreKvSpillStore`] | `.kv_spill_store(...)` |
//! | **3. Tokenizer & Prompt Formatter** | [`Tokenizer`], [`PromptFormatter`] | [`HfTokenizer`] / [`MockTokenizer`], [`JinjaPromptFormatter`] | `.tokenizer(...)`, `.prompt_formatter(...)` |
//! | **4. Output / Tool & Reasoning Codec** | [`OutputCodec`], [`OutputCodecStream`] | [`DefaultOutputCodec`] | `.output_codec(...)` |
//! | **5. Scheduler / Speculation Policy** | [`SchedulerPolicy`] | [`DefaultSchedulerPolicy`] | `.scheduler_policy(...)` |

pub use crate::builder::CoreSource;

pub use rk_abi::{
    CoreHandle, CoreLibrary, SfCoreQueryExtensionV1Fn, SfCoreVtableV1, SfExtensionHeader,
};
pub use rk_kv::{
    CoreKvSpillStore, KvBlockId, KvBudget, KvSlotSpillOps, KvSpillRecord, KvSpillStore, KvTier,
    TierUsage,
};
pub use rk_scheduler::{
    AdmissionContext, DecodeRoute, DecodeRouteContext, DefaultSchedulerPolicy, DraftWidthContext,
    SchedulerPolicy, SpecMode, WaitingCandidate,
};
pub use rk_server::{
    DefaultOutputCodec, InferenceBackend, OutputCodec, OutputCodecStream, OutputParseConfig,
    OutputStreamDelta, ParsedOutput, SchedulerBackend, ToolCallFunction, ToolCallOutput,
};
pub use rk_tokenizer::{
    ByteTokenizer, ChatFormatOptions, ChatMessage, HfTokenizer, JinjaPromptFormatter,
    MockTokenizer, PromptFormatter, ThinkTags, Tokenizer, TokenizerConfig, TokenizerError,
};
