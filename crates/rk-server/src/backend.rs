//! Pluggable `InferenceBackend` seam and `SchedulerBackend` wired directly onto `rk-scheduler::EngineHandle`.

use rk_abi::{CoreCreateConfig, CoreLibrary, CoreMetadata, WeightLoadConfig};
use rk_scheduler::{
    CoordinatorRendezvous, DrafterLoadConfig, EngineConfig, EngineError, EngineHandle,
    EngineHealth, EventNotifier, FinishReason, ReloadConfig, RequestStream, SamplingParams,
    SubmitRequest, TeacherForceMode, TeacherForceRequest as SchedTeacherForceRequest,
    TokenEvent as SchedTokenEvent,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHashDigest};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::TryRecvError;
use tokio::sync::{Notify, mpsc as tokio_mpsc, oneshot};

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
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
    pub eos_token_ids: Vec<u32>,
    pub expected_generation: Option<u64>,
}

/// Incremental token events streamed back to HTTP/SSE handlers.
#[derive(Debug, Clone)]
pub enum TokenEvent {
    Token(u32),
    Done {
        finish_reason: FinishReason,
        token_sha: String,
        token_sha256: String,
        completion_tokens: usize,
        cached_tokens: usize,
    },
    Error(String),
}

enum StreamInner {
    Scheduler {
        stream: RequestStream,
        notify: Arc<Notify>,
    },
    Channel {
        rx: tokio_mpsc::UnboundedReceiver<TokenEvent>,
        cancel_flag: Arc<AtomicBool>,
    },
}

/// Async token stream handle returned by `InferenceBackend::submit`.
///
/// Dropping `InferenceStream` flips the underlying cancel flag immediately so `rk-scheduler`
/// stops scheduling the request at the next chunk/step boundary.
pub struct InferenceStream {
    inner: StreamInner,
}

impl InferenceStream {
    #[must_use]
    pub fn from_scheduler(stream: RequestStream, notify: Arc<Notify>) -> Self {
        Self {
            inner: StreamInner::Scheduler { stream, notify },
        }
    }

    #[must_use]
    pub fn from_channel(
        rx: tokio_mpsc::UnboundedReceiver<TokenEvent>,
        cancel_flag: Arc<AtomicBool>,
    ) -> Self {
        Self {
            inner: StreamInner::Channel { rx, cancel_flag },
        }
    }

    /// Shared atomic cancel flag observed by the backend at chunk/step boundaries.
    #[must_use]
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        match &self.inner {
            StreamInner::Scheduler { stream, .. } => stream.cancel_flag(),
            StreamInner::Channel { cancel_flag, .. } => Arc::clone(cancel_flag),
        }
    }

    /// Trigger cooperative chunk/step-boundary cancellation (client disconnect).
    pub fn cancel(&self) {
        match &self.inner {
            StreamInner::Scheduler { stream, .. } => stream.cancel(),
            StreamInner::Channel { cancel_flag, .. } => {
                cancel_flag.store(true, Ordering::Release);
            }
        }
    }

    /// Trigger cooperative chunk/step-boundary stop (e.g., text stop sequence matched)
    /// without recording a client disconnect in scheduler metrics.
    pub fn stop(&self) {
        match &self.inner {
            StreamInner::Scheduler { stream, .. } => stream.stop(),
            StreamInner::Channel { cancel_flag, .. } => {
                cancel_flag.store(true, Ordering::Release);
            }
        }
    }

    /// Await the next streamed token or terminal lifecycle event.
    pub async fn recv(&mut self) -> Option<TokenEvent> {
        match &mut self.inner {
            StreamInner::Scheduler { stream, notify } => loop {
                let notified = notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                match stream.try_recv() {
                    Ok(ev) => return Some(convert_scheduler_event(ev)),
                    Err(TryRecvError::Empty) => notified.await,
                    Err(TryRecvError::Disconnected) => return None,
                }
            },
            StreamInner::Channel { rx, .. } => rx.recv().await,
        }
    }
}

fn convert_scheduler_event(ev: SchedTokenEvent) -> TokenEvent {
    match ev {
        SchedTokenEvent::Token { token_id, .. } => TokenEvent::Token(token_id),
        SchedTokenEvent::Finished {
            reason,
            cached_tokens,
            generated_tokens,
            token_sha256,
            ..
        } => {
            let digest = TokenHashDigest(token_sha256);
            TokenEvent::Done {
                finish_reason: reason,
                token_sha: digest.hex12(),
                token_sha256: digest.hex64(),
                completion_tokens: generated_tokens as usize,
                cached_tokens: cached_tokens as usize,
            }
        }
        SchedTokenEvent::Error(msg) => TokenEvent::Error(msg),
    }
}

/// Request payload for `POST /v1/internal/teacher_force`.
#[derive(Debug, Clone, Deserialize)]
pub struct TeacherForceRequest {
    pub token_ids: Vec<u32>,
    #[serde(default = "default_tf_mode")]
    pub mode: String,
    #[serde(default = "default_tf_topk")]
    pub top_k: u32,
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
        })
    }

    /// Wrap an already-running `rk-scheduler::EngineHandle`.
    #[must_use]
    pub fn from_handle(engine: EngineHandle) -> Self {
        Self {
            engine: Arc::new(engine),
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
    submit_req.min_p = req.min_p;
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
        let mode = match req.mode.as_str() {
            "decode" | "decode16" => TeacherForceMode::Decode,
            "prefill" => TeacherForceMode::Prefill,
            other => {
                let _ = tx.send(Err(BackendError::invalid(format!(
                    "unsupported teacher_force mode `{other}` (expected decode, decode16, or prefill)"
                ))));
                return rx;
            }
        };

        let engine = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            let meta = engine.metadata();
            let res = engine
                .teacher_force(SchedTeacherForceRequest {
                    token_ids: req.token_ids,
                    mode,
                    top_k: req.top_k,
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
                    TeacherForceResponse {
                        mode: req.mode,
                        top_k: tf.top_k,
                        backend: meta.backend_name().to_string(),
                        model_id: meta.model_id().to_string(),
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
