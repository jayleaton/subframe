//! `CoreSource` and ergonomic `ServerBuilder` configuring all SubFrame Ports & Adapters.

use crate::server::{Server, ServerError};
use rk_abi::{
    CoreCreateConfig, CoreLaunchConfig, CoreLibrary, SfCoreQueryExtensionV1Fn, SfCoreVtableV1,
    TopologyConfig, WeightLoadConfig,
};
use rk_kv::{KvBudget, KvSpillStore};
use rk_scheduler::{
    CoordinatorRendezvous, DEFAULT_PREFILL_CHUNK_COLD, DEFAULT_PREFILL_CHUNK_MIXED,
    DrafterLoadConfig, EngineConfig, SchedulerConfig, SchedulerPolicy, SpecMode,
};
use rk_server::{
    AppState, DefaultOutputCodec, InferenceBackend, OutputCodec, SchedulerBackend, ServerConfig,
};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{
    JinjaPromptFormatter, MockTokenizer, PromptFormatter, ThinkTags, Tokenizer, TokenizerConfig,
    load_from_dir, load_from_path_with_model_dir,
};
use std::path::Path;
use std::sync::Arc;

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8080";
const DEFAULT_MAX_BATCH_SIZE: usize = 16;
const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

/// Source of a model core passed to [`Server::builder`] (the **Model Core & KV Port**).
///
/// Raw FFI vtable pointers cannot be passed safely; callers must construct a [`CoreSource`] via
/// `unsafe` ([`CoreSource::from_static_vtable`], [`CoreSource::from_static_vtable_with_extensions`],
/// [`CoreSource::dynamic`]) or supply an already-constructed `Arc<CoreLibrary>`:
///
/// ```compile_fail
/// fn reject_safe_raw_vtable(vt: &'static subframe::SfCoreVtableV1) {
///     let _ = subframe::Server::builder(vt);
/// }
/// ```
pub enum CoreSource {
    /// An already-loaded `CoreLibrary` (static or dynamically opened via `dlopen`).
    Library(Arc<CoreLibrary>),
}

impl CoreSource {
    /// Dynamically open a compiled SubFrame core shared library (`lib*.so` / `lib*.dylib`).
    ///
    /// # Safety
    /// Loading a native shared library executes its platform initializers and trusts the
    /// exported `sf_core_export_v1` vtable to conform to `include/subframe_core.h` v1.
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

    /// Construct a static core source from a statically linked v1 vtable reference.
    ///
    /// # Safety
    /// Every function pointer in `vtable` must uphold the C11 `include/subframe_core.h` v1 ABI.
    pub unsafe fn from_static_vtable(vtable: &'static SfCoreVtableV1) -> Result<Self, ServerError> {
        // SAFETY: Caller upholds the static vtable ABI contract.
        unsafe { Self::from_static_vtable_with_extensions(vtable, None) }
    }

    /// Construct a static core source with an optional v1.x extension query callback
    /// (`sf_core_query_extension_v1` equivalent).
    ///
    /// # Safety
    /// Every function pointer in `vtable`, plus `query_extension` when present, must uphold
    /// the C11 `include/subframe_core.h` v1 ABI contract.
    pub unsafe fn from_static_vtable_with_extensions(
        vtable: &'static SfCoreVtableV1,
        query_extension: Option<SfCoreQueryExtensionV1Fn>,
    ) -> Result<Self, ServerError> {
        // SAFETY: Caller upholds the static vtable and extension query ABI contract.
        let lib = unsafe { CoreLibrary::from_static_with_extensions(vtable, query_extension) }
            .map_err(|err| ServerError::new(format!("invalid static core vtable: {err}")))?;
        Ok(Self::Library(lib))
    }

    pub(crate) fn resolve(self) -> Result<Arc<CoreLibrary>, ServerError> {
        match self {
            Self::Library(lib) => Ok(lib),
        }
    }
}

impl From<Arc<CoreLibrary>> for CoreSource {
    fn from(lib: Arc<CoreLibrary>) -> Self {
        Self::Library(lib)
    }
}

/// Builder for configuring and booting an embedded OpenAI-compatible SubFrame server.
///
/// Ships with zero-configuration default adapters for every shell port (`CoreKvSpillStore`,
/// `HfTokenizer`/`MockTokenizer`, `JinjaPromptFormatter`, `DefaultOutputCodec`,
/// `DefaultSchedulerPolicy`), each independently replaceable via builder methods.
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
    kv_spill_store: Option<Arc<dyn KvSpillStore>>,
    scheduler_policy: Option<Arc<dyn SchedulerPolicy>>,
    prefill_chunk_cold: usize,
    prefill_chunk_mixed: usize,
    core_options_json: Option<String>,
    topology: Option<TopologyConfig>,
    rendezvous: Option<CoordinatorRendezvous>,
    allow_reload: bool,
    tokenizer: Option<(Arc<dyn Tokenizer>, TokenizerConfig)>,
    tokenizer_path: Option<String>,
    prompt_formatter: Option<Arc<dyn PromptFormatter>>,
    output_codec: Option<Arc<dyn OutputCodec>>,
    think_tags_override: Option<Option<ThinkTags>>,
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
            kv_spill_store: None,
            scheduler_policy: None,
            prefill_chunk_cold: DEFAULT_PREFILL_CHUNK_COLD,
            prefill_chunk_mixed: DEFAULT_PREFILL_CHUNK_MIXED,
            core_options_json: None,
            topology: None,
            rendezvous: None,
            allow_reload: false,
            tokenizer: None,
            tokenizer_path: None,
            prompt_formatter: None,
            output_codec: None,
            think_tags_override: None,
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

    /// Swap the **KV Spill / Prefix Store Port** with a custom [`KvSpillStore`] adapter
    /// (default: [`crate::ports::CoreKvSpillStore`]).
    #[must_use]
    pub fn kv_spill_store(mut self, store: Arc<dyn KvSpillStore>) -> Self {
        self.kv_spill_store = Some(store);
        self
    }

    /// Swap the **Scheduler / Speculation Policy Port** with a custom [`SchedulerPolicy`] adapter
    /// (default: [`crate::ports::DefaultSchedulerPolicy`]).
    #[must_use]
    pub fn scheduler_policy(mut self, policy: Arc<dyn SchedulerPolicy>) -> Self {
        self.scheduler_policy = Some(policy);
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

    /// Attach a bound Rank 0 [`CoordinatorRendezvous`] for multi-rank TP/PP/EP execution.
    #[must_use]
    pub fn rendezvous(mut self, rendezvous: CoordinatorRendezvous) -> Self {
        self.topology = Some(rendezvous.topology().clone());
        self.rendezvous = Some(rendezvous);
        self
    }

    #[must_use]
    pub fn allow_reload(mut self, allow_reload: bool) -> Self {
        self.allow_reload = allow_reload;
        self
    }

    /// Swap the **Tokenizer Port** with a custom [`Tokenizer`] adapter and configuration.
    #[must_use]
    pub fn tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>, config: TokenizerConfig) -> Self {
        self.tokenizer = Some((tokenizer, config));
        self
    }

    #[must_use]
    pub fn tokenizer_path(mut self, path: impl Into<String>) -> Self {
        self.tokenizer_path = Some(path.into());
        self
    }

    /// Swap the **Prompt Formatter Port** with a custom [`PromptFormatter`] adapter
    /// (default: [`JinjaPromptFormatter`]).
    #[must_use]
    pub fn prompt_formatter(mut self, formatter: Arc<dyn PromptFormatter>) -> Self {
        self.prompt_formatter = Some(formatter);
        self
    }

    /// Swap the **Output / Tool & Reasoning Codec Port** with a custom [`OutputCodec`] adapter
    /// (default: [`DefaultOutputCodec`]).
    #[must_use]
    pub fn output_codec(mut self, codec: Arc<dyn OutputCodec>) -> Self {
        self.output_codec = Some(codec);
        self
    }

    #[must_use]
    pub fn think_tags(mut self, tags: Option<ThinkTags>) -> Self {
        self.think_tags_override = Some(tags);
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

        let active_topology = self
            .rendezvous
            .as_ref()
            .map(|r| r.topology().clone())
            .or_else(|| self.topology.clone())
            .unwrap_or_default();
        let launch = CoreLaunchConfig {
            create: CoreCreateConfig {
                device_index: self.device_index,
                max_batch_slots: self.max_batch_size.min(u32::MAX as usize) as u32,
                max_seq_len: self.max_context_tokens.min(u32::MAX as usize) as u32,
                topology: if active_topology.is_distributed() {
                    Some(active_topology.clone())
                } else {
                    self.topology
                },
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

        let (tokenizer, mut tokenizer_config) = match (self.tokenizer, self.tokenizer_path) {
            (Some(pair), _) => pair,
            (None, Some(tok_path)) => {
                let model_path = Path::new(&launch.weights.model_dir);
                let model_dir_opt = model_path.is_dir().then_some(model_path);
                let (tok, cfg) =
                    load_from_path_with_model_dir(&tok_path, model_dir_opt).map_err(|err| {
                        ServerError::new(format!(
                            "failed to load tokenizer from `{tok_path}`: {err}"
                        ))
                    })?;
                (Arc::from(tok), cfg)
            }
            (None, None) => load_default_tokenizer(&launch.weights.model_dir)?,
        };
        let prompt_formatter: Arc<dyn PromptFormatter> = self
            .prompt_formatter
            .unwrap_or_else(|| Arc::new(JinjaPromptFormatter));
        let output_codec: Arc<dyn OutputCodec> = self
            .output_codec
            .unwrap_or_else(|| Arc::new(DefaultOutputCodec));
        prompt_formatter
            .validate(&tokenizer_config)
            .map_err(|err| ServerError::new(format!("invalid chat template at startup: {err}")))?;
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
        engine_cfg.kv_spill_store = self.kv_spill_store;
        engine_cfg.scheduler_policy = self.scheduler_policy;

        let backend = Arc::new(
            match self.rendezvous {
                Some(rdv) => SchedulerBackend::start_distributed(
                    lib,
                    create_cfg,
                    weight_cfg,
                    drafter_cfg,
                    engine_cfg,
                    Arc::clone(&metrics),
                    rdv,
                ),
                None => SchedulerBackend::start(
                    lib,
                    create_cfg,
                    weight_cfg,
                    drafter_cfg,
                    engine_cfg,
                    Arc::clone(&metrics),
                ),
            }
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
        server_cfg.topology = active_topology;
        server_cfg.allow_reload = self.allow_reload;
        match self.think_tags_override {
            Some(Some(tags)) => server_cfg.think_tags = Some(tags),
            Some(None) => {
                tokenizer_config.think_tags = None;
                server_cfg.think_tags = None;
            }
            None => {}
        }

        let state = AppState::new(server_cfg, backend, tokenizer, tokenizer_config, metrics)
            .with_prompt_formatter(prompt_formatter)
            .with_output_codec(output_codec);
        Ok(Server::from_state(self.bind_addr, state))
    }
}

fn is_mock_model_dir(model_dir: &str) -> bool {
    let trimmed = model_dir.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("mock")
        || trimmed.eq_ignore_ascii_case("mock/weights")
}

fn load_default_tokenizer(
    model_dir: &str,
) -> Result<(Arc<dyn Tokenizer>, TokenizerConfig), ServerError> {
    let dir = Path::new(model_dir);
    if dir.join("tokenizer.json").is_file()
        || dir
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .is_file()
    {
        let (tok, cfg) = load_from_dir(dir)
            .map_err(|err| ServerError::new(format!("failed to load tokenizer: {err}")))?;
        return Ok((Arc::from(tok), cfg));
    }
    if is_mock_model_dir(model_dir) {
        return Ok((Arc::new(MockTokenizer), TokenizerConfig::default()));
    }
    Err(ServerError::new(format!(
        "no tokenizer.json (or tokenizer-compat/tokenizer.json) found in `{model_dir}`\n  \
         fix: place HuggingFace `tokenizer.json` in `{model_dir}` or pass `--tokenizer <path>`"
    )))
}
