//! High-level ergonomic `Server::builder(core)` API for embedding LmFrame in Rust.

use axum::Router;
use rk_abi::{
    CoreCreateConfig, CoreLaunchConfig, CoreLibrary, CoreMetadata, LmfCoreQueryExtensionV1Fn,
    LmfCoreVtableV1, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    DEFAULT_PREFILL_CHUNK_COLD, DEFAULT_PREFILL_CHUNK_MIXED, DrafterLoadConfig, EngineConfig,
    SchedulerConfig, SpecMode,
};
use rk_server::{AppState, InferenceBackend, SchedulerBackend, ServerConfig, build_router, serve};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig, load_from_dir};
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8080";
const DEFAULT_MAX_BATCH_SIZE: usize = 16;
const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

/// Error returned while constructing or running an embedded `lmframe::Server`.
#[derive(Debug)]
pub struct ServerError {
    message: String,
}

impl ServerError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ServerError {}

/// Source of a model core passed to [`Server::builder`].
pub enum CoreSource {
    /// An already-loaded `CoreLibrary` (static or dynamically opened via `dlopen`).
    Library(Arc<CoreLibrary>),
    /// A statically linked C11/Rust v1 vtable reference (e.g. `my_core::vtable()`).
    StaticVtable(&'static LmfCoreVtableV1),
}

impl CoreSource {
    /// Dynamically open a compiled LmFrame core shared library (`lib*.so` / `lib*.dylib`).
    ///
    /// # Safety
    /// Loading a native shared library executes its platform initializers and trusts the
    /// exported `lmf_core_export_v1` vtable to conform to `include/lmframe_core.h` v1.
    pub unsafe fn dynamic(path: impl AsRef<Path>) -> Result<Self, ServerError> {
        // SAFETY: Caller upholds shared-library loading invariants.
        let lib = unsafe { CoreLibrary::load_dynamic(path.as_ref()) }.map_err(|err| {
            ServerError::new(format!(
                "failed to load core library `{}`: {err}",
                path.as_ref().display()
            ))
        })?;
        Ok(Self::Library(lib))
    }

    /// Construct a static core source with an optional v1.x extension query callback
    /// (`lmf_core_query_extension_v1` equivalent).
    pub fn static_vtable_with_extensions(
        vtable: &'static LmfCoreVtableV1,
        query_extension: Option<LmfCoreQueryExtensionV1Fn>,
    ) -> Result<Self, ServerError> {
        let lib = CoreLibrary::from_static_vtable_with_extensions(vtable, query_extension)
            .map_err(|err| ServerError::new(format!("invalid static core vtable: {err}")))?;
        Ok(Self::Library(lib))
    }

    fn resolve(self) -> Result<Arc<CoreLibrary>, ServerError> {
        match self {
            Self::Library(lib) => Ok(lib),
            Self::StaticVtable(vt) => CoreLibrary::from_static_vtable(vt)
                .map_err(|err| ServerError::new(format!("invalid static core vtable: {err}"))),
        }
    }
}

impl From<Arc<CoreLibrary>> for CoreSource {
    fn from(lib: Arc<CoreLibrary>) -> Self {
        Self::Library(lib)
    }
}

impl From<&'static LmfCoreVtableV1> for CoreSource {
    fn from(vtable: &'static LmfCoreVtableV1) -> Self {
        Self::StaticVtable(vtable)
    }
}

/// Builder for configuring and booting an embedded OpenAI-compatible LmFrame server.
pub struct ServerBuilder {
    core: CoreSource,
    model_dir: String,
    aux_dir: Option<String>,
    spill_dir: Option<String>,
    model_name: Option<String>,
    bind_addr: String,
    device_index: u32,
    max_batch_size: usize,
    max_context_tokens: usize,
    spec_mode: SpecMode,
    drafter: Option<DrafterLoadConfig>,
    kv_budget: Option<KvBudget>,
    prefill_chunk_cold: usize,
    prefill_chunk_mixed: usize,
    core_options_json: Option<String>,
    topology: Option<TopologyConfig>,
    allow_reload: bool,
    tokenizer: Option<(Arc<dyn Tokenizer>, TokenizerConfig)>,
    metrics: Option<Arc<MetricsRegistry>>,
}

impl ServerBuilder {
    #[must_use]
    pub fn new(core: impl Into<CoreSource>) -> Self {
        Self {
            core: core.into(),
            model_dir: "mock/weights".to_string(),
            aux_dir: None,
            spill_dir: None,
            model_name: None,
            bind_addr: DEFAULT_BIND_ADDR.to_string(),
            device_index: 0,
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            spec_mode: SpecMode::Auto,
            drafter: None,
            kv_budget: None,
            prefill_chunk_cold: DEFAULT_PREFILL_CHUNK_COLD,
            prefill_chunk_mixed: DEFAULT_PREFILL_CHUNK_MIXED,
            core_options_json: None,
            topology: None,
            allow_reload: false,
            tokenizer: None,
            metrics: None,
        }
    }

    #[must_use]
    pub fn model_dir(mut self, dir: impl Into<String>) -> Self {
        self.model_dir = dir.into();
        self
    }

    #[must_use]
    pub fn aux_dir(mut self, dir: impl Into<String>) -> Self {
        self.aux_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn spill_dir(mut self, dir: impl Into<String>) -> Self {
        self.spill_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = Some(name.into());
        self
    }

    #[must_use]
    pub fn bind_addr(mut self, addr: impl Into<String>) -> Self {
        self.bind_addr = addr.into();
        self
    }

    #[must_use]
    pub fn device(mut self, device_index: u32) -> Self {
        self.device_index = device_index;
        self
    }

    #[must_use]
    pub fn max_batch_size(mut self, max_batch_size: usize) -> Self {
        self.max_batch_size = max_batch_size;
        self
    }

    #[must_use]
    pub fn max_context_tokens(mut self, max_context_tokens: usize) -> Self {
        self.max_context_tokens = max_context_tokens;
        self
    }

    #[must_use]
    pub fn spec_mode(mut self, spec_mode: SpecMode) -> Self {
        self.spec_mode = spec_mode;
        self
    }

    #[must_use]
    pub fn drafter(mut self, drafter: DrafterLoadConfig) -> Self {
        self.drafter = Some(drafter);
        self
    }

    #[must_use]
    pub fn kv_budget(mut self, kv_budget: KvBudget) -> Self {
        self.kv_budget = Some(kv_budget);
        self
    }

    #[must_use]
    pub fn prefill_chunks(mut self, cold: usize, mixed: usize) -> Self {
        self.prefill_chunk_cold = cold;
        self.prefill_chunk_mixed = mixed;
        self
    }

    #[must_use]
    pub fn core_options_json(mut self, json: impl Into<String>) -> Self {
        self.core_options_json = Some(json.into());
        self
    }

    #[must_use]
    pub fn topology(mut self, topology: TopologyConfig) -> Self {
        self.topology = Some(topology);
        self
    }

    #[must_use]
    pub fn allow_reload(mut self, allow_reload: bool) -> Self {
        self.allow_reload = allow_reload;
        self
    }

    #[must_use]
    pub fn tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>, config: TokenizerConfig) -> Self {
        self.tokenizer = Some((tokenizer, config));
        self
    }

    #[must_use]
    pub fn metrics(mut self, metrics: Arc<MetricsRegistry>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Initialize the model core, spawn the dedicated scheduler engine thread, and construct [`Server`].
    pub fn build(self) -> Result<Server, ServerError> {
        if self.max_batch_size == 0 {
            return Err(ServerError::new("max_batch_size must be >= 1"));
        }
        if self.max_context_tokens == 0 {
            return Err(ServerError::new("max_context_tokens must be >= 1"));
        }
        if self.prefill_chunk_cold == 0 || self.prefill_chunk_mixed == 0 {
            return Err(ServerError::new("prefill chunk sizes must be >= 1"));
        }

        let launch = CoreLaunchConfig {
            create: CoreCreateConfig {
                device_index: self.device_index,
                max_batch_slots: self.max_batch_size.min(u32::MAX as usize) as u32,
                max_seq_len: self.max_context_tokens.min(u32::MAX as usize) as u32,
                topology: self.topology,
                core_options_json: self.core_options_json,
                ..Default::default()
            },
            weights: WeightLoadConfig {
                model_dir: self.model_dir,
                aux_dir: self.aux_dir,
                spill_dir: self.spill_dir,
                flags: 0,
            },
        };
        launch
            .validate()
            .map_err(|err| ServerError::new(format!("invalid core launch config: {err}")))?;

        let lib = self.core.resolve()?;
        let (_, dev_caps) = lib
            .probe_caps(self.device_index)
            .map_err(|err| ServerError::new(format!("probe_caps failed: {err}")))?;
        let kv_budget = self.kv_budget.unwrap_or(KvBudget {
            device_bytes: dev_caps.vram_bytes,
            host_ram_bytes: dev_caps.uma_carveout_bytes,
            nvme_bytes: 0,
        });

        let (tokenizer, tokenizer_config) = match self.tokenizer {
            Some(pair) => pair,
            None => load_default_tokenizer(&launch.weights.model_dir)?,
        };
        let metrics = self
            .metrics
            .unwrap_or_else(|| Arc::new(MetricsRegistry::new()));

        let CoreLaunchConfig {
            create: create_cfg,
            weights: weight_cfg,
        } = launch;
        let drafter_cfg = if matches!(self.spec_mode, SpecMode::Off | SpecMode::Mtp) {
            None
        } else {
            self.drafter
        };

        let sched_cfg = SchedulerConfig {
            max_batch_size: self.max_batch_size,
            max_context_tokens: self.max_context_tokens,
            kv_budget,
        };
        let mut engine_cfg = EngineConfig::from_scheduler(sched_cfg);
        engine_cfg.spec_mode = self.spec_mode;
        engine_cfg.enable_speculation = self.spec_mode != SpecMode::Off;
        engine_cfg.prefill_chunk_cold = self.prefill_chunk_cold;
        engine_cfg.prefill_chunk_mixed = self.prefill_chunk_mixed;
        engine_cfg.eos_token_ids = tokenizer.eos_token_ids();

        let backend = Arc::new(
            SchedulerBackend::start(
                lib,
                create_cfg,
                weight_cfg,
                drafter_cfg,
                engine_cfg,
                Arc::clone(&metrics),
            )
            .map_err(|err| ServerError::new(format!("failed to start scheduler backend: {err}")))?,
        );
        let meta = backend.metadata();
        let model_name = self
            .model_name
            .unwrap_or_else(|| meta.model_id().to_string());

        let effective_ctx = if meta.model.max_seq_len > 0 {
            self.max_context_tokens.min(meta.model.max_seq_len as usize)
        } else {
            self.max_context_tokens
        };
        let mut server_cfg = ServerConfig::new(
            self.bind_addr.clone(),
            model_name,
            SchedulerConfig {
                max_batch_size: self.max_batch_size,
                max_context_tokens: effective_ctx,
                kv_budget,
            },
        );
        server_cfg.allow_reload = self.allow_reload;

        let state = AppState::new(server_cfg, backend, tokenizer, tokenizer_config, metrics);
        Ok(Server {
            bind_addr: self.bind_addr,
            state,
        })
    }
}

/// Configured embedded LmFrame HTTP/SSE server ready to bind or mount as an Axum [`Router`].
pub struct Server {
    bind_addr: String,
    state: AppState,
}

impl Server {
    /// Start configuring an embedded LmFrame server over a static vtable or loaded [`CoreLibrary`].
    #[must_use]
    pub fn builder(core: impl Into<CoreSource>) -> ServerBuilder {
        ServerBuilder::new(core)
    }

    #[must_use]
    pub fn state(&self) -> &AppState {
        &self.state
    }

    #[must_use]
    pub fn metadata(&self) -> Arc<CoreMetadata> {
        self.state.backend.metadata()
    }

    #[must_use]
    pub fn bind_addr(&self) -> &str {
        &self.bind_addr
    }

    /// Build the Axum [`Router`] exposing all canonical OpenAI-compatible LmFrame endpoints.
    pub fn router(&self) -> Router {
        build_router(self.state.clone())
    }

    /// Bind `self.bind_addr()` and serve HTTP/SSE traffic until `shutdown` resolves.
    pub async fn serve<F>(self, shutdown: F) -> Result<(), ServerError>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let listener = TcpListener::bind(&self.bind_addr)
            .await
            .map_err(|err| ServerError::new(format!("failed to bind {}: {err}", self.bind_addr)))?;
        self.serve_on(listener, shutdown).await
    }

    /// Serve HTTP/SSE traffic on an already-bound [`TcpListener`] until `shutdown` resolves.
    pub async fn serve_on<F>(self, listener: TcpListener, shutdown: F) -> Result<(), ServerError>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        serve(listener, self.state, shutdown)
            .await
            .map_err(|err| ServerError::new(format!("server exited with error: {err}")))
    }

    /// Spawn the server on an already-bound [`TcpListener`] and return a handle with graceful shutdown.
    pub fn spawn_on(self, listener: TcpListener) -> Result<RunningServer, ServerError> {
        let local_addr = listener
            .local_addr()
            .map_err(|err| ServerError::new(format!("failed to query listener address: {err}")))?;
        let metadata = self.metadata();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            self.serve_on(listener, async move {
                let _ = shutdown_rx.await;
            })
            .await
        });
        Ok(RunningServer {
            local_addr,
            metadata,
            shutdown_tx: Some(shutdown_tx),
            handle,
        })
    }
}

/// Handle to a background [`Server`] spawned via [`Server::spawn_on`].
pub struct RunningServer {
    local_addr: SocketAddr,
    metadata: Arc<CoreMetadata>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: JoinHandle<Result<(), ServerError>>,
}

impl RunningServer {
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    pub fn metadata(&self) -> &Arc<CoreMetadata> {
        &self.metadata
    }

    /// Gracefully shut down the HTTP server and await task completion.
    pub async fn shutdown(mut self) -> Result<(), ServerError> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.handle
            .await
            .map_err(|err| ServerError::new(format!("server task join error: {err}")))?
    }
}

fn load_default_tokenizer(
    model_dir: &str,
) -> Result<(Arc<dyn Tokenizer>, TokenizerConfig), ServerError> {
    let dir = Path::new(model_dir);
    if dir.join("tokenizer.json").is_file() {
        let (tok, cfg) = load_from_dir(dir)
            .map_err(|err| ServerError::new(format!("failed to load tokenizer: {err}")))?;
        Ok((Arc::from(tok), cfg))
    } else {
        Ok((Arc::new(MockTokenizer), TokenizerConfig::default()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_rejects_zero_batch_and_context_limits() {
        let err = Server::builder(rk_mock_core::vtable())
            .max_batch_size(0)
            .build()
            .err()
            .expect("zero batch size should fail");
        assert!(err.to_string().contains("max_batch_size"));

        let err = Server::builder(rk_mock_core::vtable())
            .max_context_tokens(0)
            .build()
            .err()
            .expect("zero context should fail");
        assert!(err.to_string().contains("max_context_tokens"));

        let err = Server::builder(rk_mock_core::vtable())
            .topology(TopologyConfig {
                tp_size: 2,
                world_size: 2,
                comm_transport: rk_abi::LMF_COMM_NONE,
                ..Default::default()
            })
            .build()
            .err()
            .expect("invalid multi-rank topology should fail");
        assert!(err.to_string().contains("topology.comm_transport"));
    }

    #[test]
    fn builder_initializes_from_static_vtable_and_library() {
        let server = Server::builder(rk_mock_core::vtable())
            .model_name("embedded-example")
            .max_batch_size(4)
            .max_context_tokens(1024)
            .spec_mode(SpecMode::Off)
            .build()
            .expect("build from static vtable");
        assert_eq!(server.state().config.model_name, "embedded-example");
        assert_eq!(server.metadata().backend_name(), "cpu_mock");

        let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("static lib");
        let server2 = Server::builder(lib)
            .max_batch_size(2)
            .build()
            .expect("build from Arc<CoreLibrary>");
        assert_eq!(server2.metadata().backend_name(), "cpu_mock");
    }
}
