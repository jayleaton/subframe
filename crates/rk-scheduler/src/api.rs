//! Public request, sampling, configuration, streaming, and teacher-force types.

use crate::policy::SchedulerPolicy;
use core::fmt;
use rk_abi::{AbiError, CoreCreateConfig, CoreLibrary, WeightLoadConfig};
use rk_kv::{KvBudget, KvSpillStore, PrefixCacheConfig};
use rk_telemetry::TokenHashDigest;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvError, TryRecvError};
use std::time::Duration;

/// Default prefill chunk size when no decode requests are active (cold prefill).
pub const DEFAULT_PREFILL_CHUNK_COLD: usize = 8192;
/// Default prefill chunk size when decode requests are concurrently active (mixed batch).
pub const DEFAULT_PREFILL_CHUNK_MIXED: usize = 1536;
/// Default top-K width requested for deterministic stochastic sampling (`temperature > 0`).
pub const DEFAULT_SAMPLING_TOP_K: u32 = 64;
/// Default idle-wakeup burst admission coalesce cap in milliseconds (`0` disables).
pub const DEFAULT_BURST_COALESCE_MS: u64 = 4;
/// Maximum aggregate `(rows * top_k)` entries permitted for a single `teacher_force` call.
pub const MAX_TEACHER_FORCE_ENTRIES: usize = 262_144;

/// Monotonic identifier assigned to an admitted inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Deterministic sampling configuration for a single request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: false,
        }
    }
}

/// Terminal reason a sequence exited the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

/// Static scheduler limits configured at server boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_batch_size: usize,
    pub max_context_tokens: usize,
    pub kv_budget: KvBudget,
}

/// Speculative decoding execution policy configured via explicit CLI/profile flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecMode {
    /// Prefer external drafter if loaded, else native in-model MTP, else CopyIndex verify-replay.
    #[default]
    Auto,
    /// Disable all speculative decoding and run plain `SF_STEP_DECODE`.
    Off,
    /// Force native in-model MTP (`SF_STEP_DECODE | SF_STEP_FLAG_USE_MTP`) when supported.
    Mtp,
    /// Force draft-verify (`SF_STEP_VERIFY_REPLAY`) via external drafter or CopyIndex.
    Draft,
}

impl SpecMode {
    /// Parse a CLI/profile speculation mode string (`auto`, `off`, `mtp`, `draft`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "none" => Ok(Self::Off),
            "mtp" => Ok(Self::Mtp),
            "draft" => Ok(Self::Draft),
            other => Err(format!(
                "invalid spec mode `{other}` (expected auto, off, mtp, or draft)"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::Draft => "draft",
        }
    }
}

/// Optional zero-allocation wake callback invoked after an event is enqueued on `RequestStream`.
#[derive(Clone)]
pub struct EventNotifier(Arc<dyn Fn() + Send + Sync>);

impl EventNotifier {
    pub fn new(f: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }

    #[inline]
    pub fn notify(&self) {
        (self.0)();
    }
}

impl fmt::Debug for EventNotifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EventNotifier(..)")
    }
}

/// Extended engine-thread scheduler configuration wrapping `SchedulerConfig`.
#[derive(Clone)]
pub struct EngineConfig {
    pub scheduler: SchedulerConfig,
    pub prefill_chunk_cold: usize,
    pub prefill_chunk_mixed: usize,
    pub enable_speculation: bool,
    pub spec_mode: SpecMode,
    pub enable_prefix_cache: bool,
    pub enable_copy_draft: bool,
    pub enable_warmup: bool,
    pub sampling_top_k: u32,
    pub eos_token_ids: Vec<u32>,
    pub capture_phase: bool,
    pub phase_ring_capacity: usize,
    pub token_channel_capacity: usize,
    pub max_pending_requests: usize,
    pub copy_history_len: usize,
    pub burst_coalesce_window: Duration,
    pub max_teacher_force_entries: usize,
    pub prefix_cache_override: Option<PrefixCacheConfig>,
    pub kv_spill_store: Option<Arc<dyn KvSpillStore>>,
    pub scheduler_policy: Option<Arc<dyn SchedulerPolicy>>,
}

impl fmt::Debug for EngineConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineConfig")
            .field("scheduler", &self.scheduler)
            .field("prefill_chunk_cold", &self.prefill_chunk_cold)
            .field("prefill_chunk_mixed", &self.prefill_chunk_mixed)
            .field("enable_speculation", &self.enable_speculation)
            .field("spec_mode", &self.spec_mode)
            .field("enable_prefix_cache", &self.enable_prefix_cache)
            .field("enable_copy_draft", &self.enable_copy_draft)
            .field("enable_warmup", &self.enable_warmup)
            .field("sampling_top_k", &self.sampling_top_k)
            .field("eos_token_ids", &self.eos_token_ids)
            .field("capture_phase", &self.capture_phase)
            .field("phase_ring_capacity", &self.phase_ring_capacity)
            .field("token_channel_capacity", &self.token_channel_capacity)
            .field("max_pending_requests", &self.max_pending_requests)
            .field("copy_history_len", &self.copy_history_len)
            .field("burst_coalesce_window", &self.burst_coalesce_window)
            .field("max_teacher_force_entries", &self.max_teacher_force_entries)
            .field("prefix_cache_override", &self.prefix_cache_override)
            .field(
                "kv_spill_store",
                &self.kv_spill_store.as_ref().map(|_| "<custom>"),
            )
            .field(
                "scheduler_policy",
                &self.scheduler_policy.as_ref().map(|_| "<custom>"),
            )
            .finish()
    }
}

impl EngineConfig {
    /// Construct default engine configuration from a `SchedulerConfig`.
    #[must_use]
    pub fn from_scheduler(scheduler: SchedulerConfig) -> Self {
        let max_pending_requests = scheduler.max_batch_size.saturating_mul(8).max(256);
        Self {
            scheduler,
            prefill_chunk_cold: DEFAULT_PREFILL_CHUNK_COLD,
            prefill_chunk_mixed: DEFAULT_PREFILL_CHUNK_MIXED,
            enable_speculation: true,
            spec_mode: SpecMode::Auto,
            enable_prefix_cache: true,
            enable_copy_draft: true,
            enable_warmup: true,
            sampling_top_k: DEFAULT_SAMPLING_TOP_K,
            eos_token_ids: Vec::new(),
            capture_phase: false,
            phase_ring_capacity: 64,
            token_channel_capacity: 1024,
            max_pending_requests,
            copy_history_len: 4096,
            burst_coalesce_window: Duration::from_millis(DEFAULT_BURST_COALESCE_MS),
            max_teacher_force_entries: MAX_TEACHER_FORCE_ENTRIES,
            prefix_cache_override: None,
            kv_spill_store: None,
            scheduler_policy: None,
        }
    }
}

/// Optional multimodal vision payload attached to a `SubmitRequest`.
#[derive(Debug, Clone)]
pub struct VisionPayload {
    pub dtype: u32,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub insert_token_pos: u32,
    pub data: Vec<u8>,
}

/// Inference request submitted to the dedicated engine thread.
#[derive(Debug, Clone)]
pub struct SubmitRequest {
    pub prompt_tokens: Vec<u32>,
    pub vision_inputs: Vec<VisionPayload>,
    pub sampling: SamplingParams,
    pub min_p: f32,
    pub top_k: Option<u32>,
    pub stop_token_ids: Vec<u32>,
    pub allow_speculation: bool,
    pub expected_generation: Option<u64>,
    pub on_event: Option<EventNotifier>,
}

impl SubmitRequest {
    /// Build a text-only inference request with default extended options.
    #[must_use]
    pub fn new(prompt_tokens: Vec<u32>, sampling: SamplingParams) -> Self {
        Self {
            prompt_tokens,
            vision_inputs: Vec::new(),
            sampling,
            min_p: 0.0,
            top_k: None,
            stop_token_ids: Vec::new(),
            allow_speculation: true,
            expected_generation: None,
            on_event: None,
        }
    }
}

/// Streamed token or terminal lifecycle event emitted by the engine thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenEvent {
    Token {
        token_id: u32,
        pos: u32,
    },
    Finished {
        reason: FinishReason,
        prompt_tokens: u32,
        cached_tokens: u32,
        generated_tokens: u32,
        token_sha256: [u8; 32],
        spec_drafted: u64,
        spec_accepted: u64,
        spec_delivered: u64,
        mtp_capacity_tokens: u64,
        mtp_bonus_emitted: u64,
        mtp_bonus_delivered: u64,
    },
    Error(String),
}

/// Terminal summary collected from a `RequestStream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedGeneration {
    pub request_id: RequestId,
    pub tokens: Vec<u32>,
    pub reason: FinishReason,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    pub digest: TokenHashDigest,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_delivered: u64,
    pub mtp_capacity_tokens: u64,
    pub mtp_bonus_emitted: u64,
    pub mtp_bonus_delivered: u64,
}

/// Caller-owned handle to a submitted request's token stream and atomic cancellation flag.
///
/// Dropping `RequestStream` automatically flips the atomic cancel flag so the engine thread
/// stops scheduling the request at the very next chunk or step boundary.
pub struct RequestStream {
    request_id: RequestId,
    cancel_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    rx: Receiver<(TokenEvent, bool)>,
}

impl RequestStream {
    pub(crate) fn new(
        request_id: RequestId,
        cancel_flag: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
        rx: Receiver<(TokenEvent, bool)>,
    ) -> Self {
        Self {
            request_id,
            cancel_flag,
            stop_flag,
            rx,
        }
    }

    #[must_use]
    pub const fn request_id(&self) -> RequestId {
        self.request_id
    }

    #[must_use]
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    /// Request cooperative chunk/step-boundary cancellation (client disconnect).
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }

    /// Request cooperative chunk/step-boundary stop (e.g., text stop sequence matched).
    /// Finishes the slot with `FinishReason::Stop` without counting a client disconnect.
    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Release);
    }

    pub fn recv(&self) -> Result<TokenEvent, RecvError> {
        self.rx.recv().map(|(ev, _)| ev)
    }

    pub fn try_recv(&self) -> Result<TokenEvent, TryRecvError> {
        self.rx.try_recv().map(|(ev, _)| ev)
    }

    /// Non-blocking receive returning `(event, is_step_end)` so streaming shells can coalesce
    /// tokens accepted in one speculative step without merging across separate engine steps.
    pub fn try_recv_with_step_end(&self) -> Result<(TokenEvent, bool), TryRecvError> {
        self.rx.try_recv()
    }

    /// Drain all tokens until `TokenEvent::Finished` or `TokenEvent::Error`.
    pub fn collect(self) -> Result<CompletedGeneration, EngineError> {
        let mut tokens = Vec::new();
        while let Ok((event, _)) = self.rx.recv() {
            match event {
                TokenEvent::Token { token_id, .. } => tokens.push(token_id),
                TokenEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    generated_tokens,
                    token_sha256,
                    spec_drafted,
                    spec_accepted,
                    spec_delivered,
                    mtp_capacity_tokens,
                    mtp_bonus_emitted,
                    mtp_bonus_delivered,
                } => {
                    return Ok(CompletedGeneration {
                        request_id: self.request_id,
                        tokens,
                        reason,
                        prompt_tokens,
                        cached_tokens,
                        generated_tokens,
                        digest: TokenHashDigest(token_sha256),
                        spec_drafted,
                        spec_accepted,
                        spec_delivered,
                        mtp_capacity_tokens,
                        mtp_bonus_emitted,
                        mtp_bonus_delivered,
                    });
                }
                TokenEvent::Error(msg) => return Err(EngineError::Execution(msg)),
            }
        }
        Err(EngineError::EngineStopped)
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        if !self.stop_flag.load(Ordering::Acquire) {
            self.cancel_flag.store(true, Ordering::Release);
        }
    }
}

/// Execution mode for `/v1/internal/teacher_force` (`decode`, `prefill`, or `verify16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeacherForceMode {
    Decode,
    Prefill,
    Verify16,
}

/// Teacher-forced top-K logit request for `subframe kl-eval` / `/v1/internal/teacher_force`.
#[derive(Debug, Clone)]
pub struct TeacherForceRequest {
    pub token_ids: Vec<u32>,
    pub mode: TeacherForceMode,
    pub top_k: u32,
    pub chunk_size: Option<u32>,
    pub eval_start: Option<u32>,
}

impl TeacherForceRequest {
    #[must_use]
    pub fn new(token_ids: Vec<u32>, mode: TeacherForceMode, top_k: u32) -> Self {
        Self {
            token_ids,
            mode,
            top_k,
            chunk_size: None,
            eval_start: None,
        }
    }
}

/// Teacher-forced top-K logits + exact full-vocab `row_lse` returned by the engine thread.
#[derive(Debug, Clone)]
pub struct TeacherForceResponse {
    pub rows: usize,
    pub top_k: u32,
    pub top_ids: Vec<u32>,
    pub top_logits: Vec<f32>,
    pub row_lse: Vec<f32>,
}

/// Configuration for loading an optional external drafter on the engine thread.
#[derive(Debug, Clone)]
pub struct DrafterLoadConfig {
    pub drafter_dir: String,
    pub max_draft_width: u32,
    pub flags: u32,
}

/// Optional hot-reload payload for `EngineHandle::reload` (`--allow-reload` admin path).
#[derive(Clone, Default)]
pub struct ReloadConfig {
    pub library: Option<Arc<CoreLibrary>>,
    pub core_path: Option<String>,
    pub create_cfg: Option<CoreCreateConfig>,
    pub weight_cfg: Option<WeightLoadConfig>,
    pub model_dir: Option<String>,
    pub drafter_cfg: Option<Option<DrafterLoadConfig>>,
}

/// Errors surfaced by `Scheduler` and `EngineHandle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    Abi(AbiError),
    InvalidRequest(String),
    Overloaded(String),
    Unavailable(String),
    Execution(String),
    EngineStopped,
    ThreadSpawn(String),
}

impl From<AbiError> for EngineError {
    fn from(value: AbiError) -> Self {
        Self::Abi(value)
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Abi(err) => write!(f, "{err}"),
            Self::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
            Self::Overloaded(msg) => write!(f, "engine overloaded: {msg}"),
            Self::Unavailable(msg) => write!(f, "engine unavailable: {msg}"),
            Self::Execution(msg) => write!(f, "engine execution error: {msg}"),
            Self::EngineStopped => write!(f, "engine thread stopped"),
            Self::ThreadSpawn(msg) => write!(f, "failed to spawn engine thread: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}

pub(crate) type StreamItem = (TokenEvent, bool);

pub(crate) fn bounded_token_channel(
    capacity: usize,
) -> (mpsc::SyncSender<StreamItem>, Receiver<StreamItem>) {
    mpsc::sync_channel(capacity.max(8))
}
