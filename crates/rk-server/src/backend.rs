//! Pluggable `InferenceBackend` seam and `SchedulerBackend` wired directly onto `rk-scheduler::EngineHandle`.

pub(crate) use crate::stream::CoalescedEvent;
pub use crate::stream::{InferenceStream, TokenEvent};

pub use crate::teacher_force::{TeacherForceDispatch, weight_format_name};
use crate::teacher_force::{build_teacher_force_dispatch, next_backend_instance_id};
use rk_abi::{CoreCreateConfig, CoreLibrary, CoreMetadata, WeightLoadConfig};
use rk_scheduler::{
    CoordinatorRendezvous, DEFAULT_PREFILL_CHUNK_COLD, DrafterLoadConfig, EngineConfig,
    EngineError, EngineHandle, EngineHealth, EventNotifier, ReloadConfig, SamplingParams,
    SubmitRequest, TeacherForceMode, TeacherForceRequest as SchedTeacherForceRequest,
    VisionPayload,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;
use tokio::sync::{Notify, oneshot};

/// Classification of backend failures for accurate HTTP status mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendErrorKind {
    InvalidRequest,
    Forbidden,
    Overloaded,
    Unavailable,
    NotImplemented,
    Internal,
}

/// Backend execution error.
#[derive(Debug, Clone)]
pub struct BackendError {
    pub message: String,
    pub invalid_request: bool,
    pub kind: BackendErrorKind,
}

impl BackendError {
    #[must_use]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: true,
            kind: BackendErrorKind::InvalidRequest,
        }
    }

    #[must_use]
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: false,
            kind: BackendErrorKind::Forbidden,
        }
    }

    #[must_use]
    pub fn overloaded(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: false,
            kind: BackendErrorKind::Overloaded,
        }
    }

    #[must_use]
    pub fn unavailable(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: false,
            kind: BackendErrorKind::Unavailable,
        }
    }

    #[must_use]
    pub fn not_implemented(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: false,
            kind: BackendErrorKind::NotImplemented,
        }
    }

    #[must_use]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: false,
            kind: BackendErrorKind::Internal,
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BackendError {}

fn map_engine_error(err: EngineError) -> BackendError {
    match err {
        EngineError::InvalidRequest(msg) => BackendError::invalid(msg),
        EngineError::Overloaded(msg) => BackendError::overloaded(msg),
        EngineError::Unavailable(msg) => BackendError::unavailable(msg),
        EngineError::EngineStopped => BackendError::unavailable("engine thread stopped"),
        other => BackendError::internal(other.to_string()),
    }
}

/// Request submitted from `rk-server` HTTP handlers to the inference backend.
#[derive(Debug)]
pub struct InferenceRequest {
    pub prompt_tokens: Vec<u32>,
    pub vision_inputs: Vec<VisionPayload>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
    pub eos_token_ids: Vec<u32>,
    pub expected_generation: Option<u64>,
}

/// Request payload for `POST /v1/internal/teacher_force`.
#[derive(Debug, Clone, Deserialize)]
pub struct TeacherForceRequest {
    pub token_ids: Vec<u32>,
    #[serde(default = "default_tf_mode")]
    pub mode: String,
    #[serde(default = "default_tf_topk")]
    pub top_k: u32,
    #[serde(default)]
    pub chunk_size: Option<u32>,
    #[serde(default)]
    pub eval_start: Option<u32>,
}

fn default_tf_mode() -> String {
    "decode".to_string()
}

const fn default_tf_topk() -> u32 {
    64
}

/// One logit row emitted by teacher forcing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherForceRow {
    pub top_ids: Vec<u32>,
    pub top_logits: Vec<f32>,
    pub row_lse: f32,
}

/// Response payload for `POST /v1/internal/teacher_force`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherForceResponse {
    pub mode: String,
    pub top_k: u32,
    pub backend: String,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<TeacherForceDispatch>,
    pub rows: Vec<TeacherForceRow>,
}

/// Request payload for `POST /v1/internal/reload`.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ReloadRequest {
    #[serde(default)]
    pub model_dir: Option<String>,
    #[serde(default)]
    pub core_path: Option<String>,
}

/// Pluggable backend seam isolating HTTP/SSE serving from the engine/scheduler thread.
pub trait InferenceBackend: Send + Sync {
    fn metadata(&self) -> Arc<CoreMetadata>;
    fn load_snapshot(&self) -> LoadSnapshot;
    fn health(&self) -> EngineHealth {
        EngineHealth::Ready
    }
    fn generation(&self) -> u64 {
        0
    }
    fn instance_id(&self) -> Option<&str> {
        None
    }
    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError>;
    fn submit_async(
        &self,
        req: InferenceRequest,
    ) -> oneshot::Receiver<Result<InferenceStream, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(self.submit(req));
        rx
    }
    fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>>;
    fn reload(
        &self,
        req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>>;
}

/// Production inference backend driving `rk-scheduler::EngineHandle` directly (continuous batching,
/// `rk-kv` prefix caching, speculative decoding, deterministic sampling, and zero-alloc decode).
pub struct SchedulerBackend {
    engine: Arc<EngineHandle>,
    instance_id: String,
    prefill_chunk_cold: usize,
}

/// Convenience alias highlighting that `SchedulerBackend` drives `rk-mock-core` identically.
pub type MockCoreBackend = SchedulerBackend;

impl SchedulerBackend {
    /// Spawn `rk-scheduler::EngineHandle` and wrap it as an `InferenceBackend`.
    pub fn start(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        drafter_cfg: Option<DrafterLoadConfig>,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
    ) -> Result<Self, BackendError> {
        let prefill_chunk_cold = engine_cfg.prefill_chunk_cold.max(1);
        let engine = EngineHandle::spawn(
            library,
            create_cfg,
            weight_cfg,
            drafter_cfg,
            engine_cfg,
            metrics,
        )
        .map_err(map_engine_error)?;
        Ok(Self {
            engine: Arc::new(engine),
            instance_id: next_backend_instance_id(),
            prefill_chunk_cold,
        })
    }

    /// Spawn a multi-rank Rank 0 coordinator `EngineHandle` bound to `rendezvous`.
    pub fn start_distributed(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        drafter_cfg: Option<DrafterLoadConfig>,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        rendezvous: CoordinatorRendezvous,
    ) -> Result<Self, BackendError> {
        let prefill_chunk_cold = engine_cfg.prefill_chunk_cold.max(1);
        let engine = EngineHandle::spawn_distributed(
            library,
            create_cfg,
            weight_cfg,
            drafter_cfg,
            engine_cfg,
            metrics,
            rendezvous,
        )
        .map_err(map_engine_error)?;
        Ok(Self {
            engine: Arc::new(engine),
            instance_id: next_backend_instance_id(),
            prefill_chunk_cold,
        })
    }

    /// Wrap an already-running `rk-scheduler::EngineHandle`.
    #[must_use]
    pub fn from_handle(engine: EngineHandle) -> Self {
        Self {
            engine: Arc::new(engine),
            instance_id: next_backend_instance_id(),
            prefill_chunk_cold: DEFAULT_PREFILL_CHUNK_COLD,
        }
    }

    /// Access the underlying `rk-scheduler::EngineHandle`.
    #[must_use]
    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }
}

fn build_submit_request(req: InferenceRequest) -> (SubmitRequest, Arc<Notify>) {
    let notify = Arc::new(Notify::new());
    let wake = Arc::clone(&notify);
    let mut submit_req = SubmitRequest::new(
        req.prompt_tokens,
        SamplingParams {
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            seed: req.seed,
            ignore_eos: req.ignore_eos,
        },
    );
    submit_req.vision_inputs = req.vision_inputs;
    submit_req.min_p = req.min_p;
    submit_req.top_k = req.top_k;
    submit_req.expected_generation = req.expected_generation;
    if !req.ignore_eos {
        for id in req.eos_token_ids {
            if !submit_req.stop_token_ids.contains(&id) {
                submit_req.stop_token_ids.push(id);
            }
        }
    }
    submit_req.on_event = Some(EventNotifier::new(move || wake.notify_one()));
    (submit_req, notify)
}

impl InferenceBackend for SchedulerBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        self.engine.metadata()
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        self.engine.load_snapshot()
    }

    fn health(&self) -> EngineHealth {
        self.engine.health()
    }

    fn generation(&self) -> u64 {
        self.engine.generation()
    }

    fn instance_id(&self) -> Option<&str> {
        Some(&self.instance_id)
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        let (submit_req, notify) = build_submit_request(req);
        let req_stream = self.engine.submit(submit_req).map_err(map_engine_error)?;
        Ok(InferenceStream::from_scheduler(req_stream, notify))
    }

    fn submit_async(
        &self,
        req: InferenceRequest,
    ) -> oneshot::Receiver<Result<InferenceStream, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let (submit_req, notify) = build_submit_request(req);
        self.engine.submit_with_callback(submit_req, move |res| {
            let mapped = res
                .map(|stream| InferenceStream::from_scheduler(stream, notify))
                .map_err(map_engine_error);
            let _ = tx.send(mapped);
        });
        rx
    }

    fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let (mode, canonical_mode) = match req.mode.as_str() {
            "decode" => (TeacherForceMode::Decode, "decode"),
            "prefill" => (TeacherForceMode::Prefill, "prefill"),
            "verify" | "verify16" => (TeacherForceMode::Verify16, "verify"),
            "decode16" => {
                let _ = tx.send(Err(BackendError::invalid(
                    "teacher_force mode `decode16` is removed (it previously aliased `verify16` replay); use `decode`, `prefill`, or `verify`/`verify16`",
                )));
                return rx;
            }
            other => {
                let _ = tx.send(Err(BackendError::invalid(format!(
                    "unsupported teacher_force mode `{other}` (expected decode, prefill, verify, or verify16)"
                ))));
                return rx;
            }
        };

        let engine = Arc::clone(&self.engine);
        let instance_id = self.instance_id.clone();
        let prefill_chunk_cold = self.prefill_chunk_cold;
        let eval_start = req.eval_start.unwrap_or(0);
        let chunk_size = req.chunk_size;
        tokio::task::spawn_blocking(move || {
            let meta = engine.metadata();
            let res = engine
                .teacher_force(SchedTeacherForceRequest {
                    token_ids: req.token_ids,
                    mode,
                    top_k: req.top_k,
                    chunk_size,
                    eval_start: req.eval_start,
                })
                .map_err(map_engine_error)
                .map(|tf| {
                    let k = tf.top_k as usize;
                    let mut rows = Vec::with_capacity(tf.rows);
                    for r in 0..tf.rows {
                        rows.push(TeacherForceRow {
                            top_ids: tf.top_ids[r * k..(r + 1) * k].to_vec(),
                            top_logits: tf.top_logits[r * k..(r + 1) * k].to_vec(),
                            row_lse: tf.row_lse[r],
                        });
                    }
                    let dispatch = build_teacher_force_dispatch(
                        canonical_mode,
                        mode,
                        eval_start,
                        tf.rows,
                        chunk_size,
                        prefill_chunk_cold,
                        &meta,
                    );
                    let backend_identity = format!(
                        "{}:{}:{}",
                        meta.backend_name(),
                        meta.model_id(),
                        instance_id
                    );
                    TeacherForceResponse {
                        mode: canonical_mode.to_string(),
                        top_k: tf.top_k,
                        backend: meta.backend_name().to_string(),
                        model_id: meta.model_id().to_string(),
                        vocab_size: Some(meta.model.vocab_size),
                        server_instance_id: Some(instance_id),
                        build_sha256: None,
                        backend_identity: Some(backend_identity),
                        dispatch: Some(dispatch),
                        rows,
                    }
                });
            let _ = tx.send(res);
        });
        rx
    }

    fn reload(
        &self,
        req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let engine = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            let library = match req.core_path.as_deref() {
                Some(path) => {
                    // SAFETY: Admin explicitly enabled `--allow-reload` for core library swap.
                    match unsafe { CoreLibrary::load_dynamic(path) } {
                        Ok(lib) => Some(lib),
                        Err(err) => {
                            let _ = tx.send(Err(BackendError::internal(err.to_string())));
                            return;
                        }
                    }
                }
                None => None,
            };
            let res = engine
                .reload(ReloadConfig {
                    library,
                    core_path: req.core_path,
                    create_cfg: None,
                    weight_cfg: None,
                    model_dir: req.model_dir,
                    drafter_cfg: None,
                })
                .map_err(map_engine_error);
            let _ = tx.send(res);
        });
        rx
    }
}
