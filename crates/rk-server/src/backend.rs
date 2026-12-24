//! Pluggable `InferenceBackend` seam and dedicated-thread `CoreThreadBackend` handle.

use crate::engine::{EngineCmd, EngineLoop, SharedCounters};
use crate::types::ServerMetrics;
use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, WeightLoadConfig};
use rk_scheduler::FinishReason;
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, mpsc as std_mpsc};
use std::thread;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

/// Backend execution error.
#[derive(Debug, Clone)]
pub struct BackendError {
    pub message: String,
    pub invalid_request: bool,
}

impl BackendError {
    #[must_use]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: true,
        }
    }

    #[must_use]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            invalid_request: false,
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BackendError {}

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
    pub eos_token_id: u32,
    pub cancelled: Arc<AtomicBool>,
}

/// Incremental token events streamed back to HTTP/SSE handlers.
#[derive(Debug, Clone)]
pub enum TokenEvent {
    PromptStats {
        cached_tokens: usize,
    },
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

/// Stream handle returned by `InferenceBackend::submit`.
pub struct InferenceStream {
    pub rx: tokio_mpsc::UnboundedReceiver<TokenEvent>,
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
    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError>;
    fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>>;
    fn reload(
        &self,
        req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>>;
}

/// Alias highlighting that `CoreThreadBackend` works out-of-the-box with `rk-mock-core`.
pub type MockCoreBackend = CoreThreadBackend;

/// Dedicated non-async OS engine thread owning a `!Send + !Sync` `CoreHandle`.
pub struct CoreThreadBackend {
    cmd_tx: std_mpsc::Sender<EngineCmd>,
    metadata: Arc<RwLock<Arc<CoreMetadata>>>,
    counters: Arc<SharedCounters>,
    handle: Option<thread::JoinHandle<()>>,
}

impl CoreThreadBackend {
    /// Spawn the engine thread, initialize `CoreHandle`, load weights, and snapshot metadata.
    pub fn start(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        metrics: Arc<MetricsRegistry>,
        server_metrics: Arc<ServerMetrics>,
    ) -> Result<Self, BackendError> {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<EngineCmd>();
        let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<CoreMetadata, BackendError>>(1);
        let counters = Arc::new(SharedCounters {
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
        });
        let counters_bg = Arc::clone(&counters);
        let meta_holder: Arc<RwLock<Arc<CoreMetadata>>> =
            Arc::new(RwLock::new(Arc::new(CoreMetadata {
                isa: Default::default(),
                device: Default::default(),
                model: Default::default(),
                capabilities_json: "{}".to_string(),
            })));
        let meta_bg = Arc::clone(&meta_holder);

        let handle = thread::Builder::new()
            .name("rk-engine".to_string())
            .spawn(move || {
                let mut core = match CoreHandle::create(Arc::clone(&library), &create_cfg) {
                    Ok(c) => c,
                    Err(err) => {
                        let _ = init_tx.send(Err(BackendError::internal(err.to_string())));
                        return;
                    }
                };
                if let Err(err) = core.load_weights(&weight_cfg) {
                    let _ = init_tx.send(Err(BackendError::internal(err.to_string())));
                    return;
                }
                let meta = match core.snapshot_metadata() {
                    Ok(m) => m,
                    Err(err) => {
                        let _ = init_tx.send(Err(BackendError::internal(err.to_string())));
                        return;
                    }
                };
                if let Ok(mut guard) = meta_bg.write() {
                    *guard = Arc::new(meta.clone());
                }
                let _ = init_tx.send(Ok(meta.clone()));

                let mut engine = EngineLoop::new(
                    core,
                    library,
                    create_cfg,
                    weight_cfg,
                    meta,
                    counters_bg,
                    meta_bg,
                    metrics,
                    server_metrics,
                );
                engine.run(cmd_rx);
            })
            .map_err(|err| BackendError::internal(format!("failed to spawn rk-engine: {err}")))?;

        let initial_meta = init_rx
            .recv()
            .map_err(|_| BackendError::internal("rk-engine exited during startup"))??;
        if let Ok(mut guard) = meta_holder.write() {
            *guard = Arc::new(initial_meta);
        }

        Ok(Self {
            cmd_tx,
            metadata: meta_holder,
            counters,
            handle: Some(handle),
        })
    }
}

impl Drop for CoreThreadBackend {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(EngineCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl InferenceBackend for CoreThreadBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        self.metadata
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot {
            running: self.counters.running.load(Ordering::Relaxed),
            waiting: self.counters.waiting.load(Ordering::Relaxed),
            chat_completions_active: 0,
            completions_active: 0,
        }
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        self.counters.waiting.fetch_add(1, Ordering::Relaxed);
        self.cmd_tx
            .send(EngineCmd::Infer { req, tx })
            .map_err(|_| {
                self.counters.waiting.fetch_sub(1, Ordering::Relaxed);
                BackendError::internal("engine thread is unavailable")
            })?;
        Ok(InferenceStream { rx })
    }

    fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        if self
            .cmd_tx
            .send(EngineCmd::TeacherForce { req, reply: tx })
            .is_err()
        {
            let (err_tx, err_rx) = oneshot::channel();
            let _ = err_tx.send(Err(BackendError::internal("engine thread unavailable")));
            return err_rx;
        }
        rx
    }

    fn reload(
        &self,
        req: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        if self
            .cmd_tx
            .send(EngineCmd::Reload { req, reply: tx })
            .is_err()
        {
            let (err_tx, err_rx) = oneshot::channel();
            let _ = err_tx.send(Err(BackendError::internal("engine thread unavailable")));
            return err_rx;
        }
        rx
    }
}
