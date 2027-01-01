//! Axum HTTP router and lightweight control/metadata endpoints.

use crate::ServerConfig;
use crate::backend::{InferenceBackend, ReloadRequest, TeacherForceRequest};
use crate::codec::{DefaultOutputCodec, OutputCodec};
use crate::handlers::{chat_completions_handler, completions_handler};
use crate::reload::execute_serialized_reload;
use crate::types::{
    ApiError, HttpActiveLoad, LoadResponse, TokenizeRequest, TokenizeResponse, normalize_messages,
    parse_chat_template_kwargs,
};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rk_abi::{
    decode_core_cap_flags, decode_dev_runtime_flags, decode_isa_feature_flags, decode_state_flags,
};
use rk_scheduler::EngineHealth;
use rk_telemetry::{MetricsRegistry, Sha256, TokenHashDigest};
use rk_tokenizer::{
    ChatFormatOptions, JinjaPromptFormatter, PromptFormatter, ThinkTags, Tokenizer, TokenizerConfig,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::Mutex as AsyncMutex;

static NEXT_APP_INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);
static CURRENT_EXE_SHA256: OnceLock<Option<String>> = OnceLock::new();

fn current_exe_sha256_cached() -> Option<String> {
    CURRENT_EXE_SHA256
        .get_or_init(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| sha256_file_hex(&p))
        })
        .clone()
}

fn next_app_instance_id() -> String {
    let seq = NEXT_APP_INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seed = format!("sf-server:{pid}:{seq}:{nanos}");
    TokenHashDigest(Sha256::digest(seed.as_bytes())).hex64()[..32].to_string()
}

fn sha256_file_hex(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(TokenHashDigest(hasher.finalize_clone()).hex64())
}

/// Atomic bundle pairing the active model generation with its matching tokenizer, template config,
/// and active core binary SHA-256 digest.
#[derive(Clone)]
pub struct RuntimeSnapshot {
    pub generation: u64,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub tokenizer_config: Arc<TokenizerConfig>,
    pub build_sha256: Option<String>,
}

/// Shared state mounted on the Axum router.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServerConfig>,
    pub backend: Arc<dyn InferenceBackend>,
    prompt_formatter: Arc<dyn PromptFormatter>,
    output_codec: Arc<dyn OutputCodec>,
    runtime: Arc<RwLock<Arc<RuntimeSnapshot>>>,
    loaded_core_paths: Arc<RwLock<HashSet<PathBuf>>>,
    reload_lock: Arc<AsyncMutex<()>>,
    pub metrics: Arc<MetricsRegistry>,
    next_req_id: Arc<AtomicU64>,
    server_instance_id: String,
}

impl AppState {
    #[must_use]
    pub fn new(
        config: ServerConfig,
        backend: Arc<dyn InferenceBackend>,
        tokenizer: Arc<dyn Tokenizer>,
        mut tokenizer_config: TokenizerConfig,
        metrics: Arc<MetricsRegistry>,
    ) -> Self {
        if !tokenizer_config.has_chat_template()
            && !tokenizer_config.is_explicit_config()
            && let Some(mock_tpl) = tokenizer.mock_chat_template()
        {
            tokenizer_config.chat_template = Some(mock_tpl.to_string());
        }
        let mut loaded_cores = HashSet::new();
        if let Some(p) = config.initial_core_path.as_ref() {
            loaded_cores.insert(std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
        }
        let build_sha256 = config
            .initial_core_path
            .as_deref()
            .and_then(sha256_file_hex)
            .or_else(current_exe_sha256_cached);
        let server_instance_id = backend
            .instance_id()
            .map(str::to_string)
            .unwrap_or_else(next_app_instance_id);
        let generation = backend.generation();
        let snapshot = Arc::new(RuntimeSnapshot {
            generation,
            tokenizer,
            tokenizer_config: Arc::new(tokenizer_config),
            build_sha256,
        });
        Self {
            config: Arc::new(config),
            backend,
            prompt_formatter: Arc::new(JinjaPromptFormatter),
            output_codec: Arc::new(DefaultOutputCodec),
            runtime: Arc::new(RwLock::new(snapshot)),
            loaded_core_paths: Arc::new(RwLock::new(loaded_cores)),
            reload_lock: Arc::new(AsyncMutex::new(())),
            metrics,
            next_req_id: Arc::new(AtomicU64::new(1)),
            server_instance_id,
        }
    }

    /// Replace the active [`PromptFormatter`] adapter on this router state.
    #[must_use]
    pub fn with_prompt_formatter(mut self, formatter: Arc<dyn PromptFormatter>) -> Self {
        self.prompt_formatter = formatter;
        self
    }

    /// Replace the active [`OutputCodec`] adapter on this router state.
    #[must_use]
    pub fn with_output_codec(mut self, codec: Arc<dyn OutputCodec>) -> Self {
        self.output_codec = codec;
        self
    }

    #[must_use]
    pub fn prompt_formatter(&self) -> Arc<dyn PromptFormatter> {
        Arc::clone(&self.prompt_formatter)
    }

    #[must_use]
    pub fn output_codec(&self) -> Arc<dyn OutputCodec> {
        Arc::clone(&self.output_codec)
    }

    /// Capture one atomic `(generation, tokenizer, tokenizer_config)` snapshot for a request.
    #[must_use]
    pub fn snapshot(&self) -> Arc<RuntimeSnapshot> {
        Arc::clone(&self.runtime.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Return the configured opt-in reasoning markers (server config overrides tokenizer config).
    #[must_use]
    pub fn effective_think_tags(&self) -> Option<ThinkTags> {
        self.effective_think_tags_for(&self.snapshot().tokenizer_config)
    }

    #[must_use]
    pub(crate) fn effective_think_tags_for(&self, cfg: &TokenizerConfig) -> Option<ThinkTags> {
        self.config
            .think_tags
            .clone()
            .or_else(|| cfg.think_tags.clone())
    }

    #[must_use]
    pub fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.snapshot().tokenizer)
    }

    #[must_use]
    pub fn tokenizer_config(&self) -> Arc<TokenizerConfig> {
        Arc::clone(&self.snapshot().tokenizer_config)
    }

    /// Atomically replace the active tokenizer and chat-template configuration (e.g. after reload).
    pub fn replace_tokenizer(&self, tokenizer: Arc<dyn Tokenizer>, config: TokenizerConfig) {
        let mut guard = self.runtime.write().unwrap_or_else(PoisonError::into_inner);
        let generation = guard.generation;
        let build_sha256 = guard.build_sha256.clone();
        *guard = Arc::new(RuntimeSnapshot {
            generation,
            tokenizer,
            tokenizer_config: Arc::new(config),
            build_sha256,
        });
    }

    pub(crate) fn reload_lock(&self) -> Arc<AsyncMutex<()>> {
        Arc::clone(&self.reload_lock)
    }

    pub(crate) fn loaded_core_paths(&self) -> HashSet<PathBuf> {
        self.loaded_core_paths
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn publish_reload_snapshot(
        &self,
        generation: u64,
        replacement_tokenizer: Option<(Arc<dyn Tokenizer>, TokenizerConfig)>,
        next_core_canonical: Option<PathBuf>,
    ) {
        let mut guard = self.runtime.write().unwrap_or_else(PoisonError::into_inner);
        let (tokenizer, tokenizer_config) = match replacement_tokenizer {
            Some((tok, mut cfg)) => {
                if !cfg.has_chat_template()
                    && !cfg.is_explicit_config()
                    && let Some(mock_tpl) = tok.mock_chat_template()
                {
                    cfg.chat_template = Some(mock_tpl.to_string());
                }
                (tok, Arc::new(cfg))
            }
            None => (
                Arc::clone(&guard.tokenizer),
                Arc::clone(&guard.tokenizer_config),
            ),
        };
        let build_sha256 = next_core_canonical
            .as_deref()
            .and_then(sha256_file_hex)
            .or_else(|| guard.build_sha256.clone());
        *guard = Arc::new(RuntimeSnapshot {
            generation,
            tokenizer,
            tokenizer_config,
            build_sha256,
        });
        drop(guard);
        if let Some(canonical) = next_core_canonical {
            self.loaded_core_paths
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(canonical);
        }
    }

    pub(crate) fn next_id(&self, prefix: &str) -> String {
        let id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{id}")
    }
}

/// Build the complete `axum::Router` for `rk-server`.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/load", get(load_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/capabilities", get(capabilities_handler))
        .route("/tokenize", post(tokenize_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/internal/teacher_force", post(teacher_force_handler))
        .route("/v1/internal/reload", post(reload_handler))
        .with_state(state)
}

/// Serve `AppState` on an already-bound `TcpListener` until `shutdown` resolves.
pub async fn serve(
    listener: TcpListener,
    state: AppState,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown)
        .await
}

pub(crate) fn require_json_content_type(headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(raw) = headers.get(header::CONTENT_TYPE) else {
        return Err(ApiError::unsupported_media_type(
            "Content-Type must be application/json",
        ));
    };
    let val = raw
        .to_str()
        .map_err(|_| ApiError::unsupported_media_type("invalid Content-Type header"))?;
    let media_type = val.split(';').next().unwrap_or("").trim();
    if media_type.eq_ignore_ascii_case("application/json") {
        Ok(())
    } else {
        Err(ApiError::unsupported_media_type(format!(
            "unsupported Content-Type `{media_type}`; expected application/json"
        )))
    }
}

pub(crate) fn parse_json_body<T: serde::de::DeserializeOwned>(
    bytes: &Bytes,
) -> Result<T, ApiError> {
    serde_json::from_slice(bytes)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}"), None))
}

fn topology_json(topo: &rk_abi::TopologyConfig) -> Value {
    json!({
        "tp_size": topo.tp_size,
        "pp_size": topo.pp_size,
        "ep_size": topo.ep_size,
        "world_size": topo.world_size,
        "comm_transport": topo.comm_transport_name(),
    })
}

async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let meta = state.backend.metadata();
    let health = state.backend.health();
    match health {
        EngineHealth::Ready => (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "ready": true,
                "model": state.config.model_name,
                "backend": meta.backend_name(),
                "topology": topology_json(&state.config.topology),
            })),
        ),
        other => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": other.status_str(),
                "ready": false,
                "reason": other.reason().unwrap_or("engine unavailable"),
                "model": state.config.model_name,
                "backend": meta.backend_name(),
                "topology": topology_json(&state.config.topology),
            })),
        ),
    }
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    let body = state.metrics.render_prometheus();
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
    )
}

async fn load_handler(State(state): State<AppState>) -> impl IntoResponse {
    let snap = state.backend.load_snapshot();
    let http_snap = state.metrics.load_snapshot();
    let chat_active = http_snap.chat_completions_active;
    let cmpl_active = http_snap.completions_active;
    Json(LoadResponse {
        running: snap.running,
        waiting: snap.waiting,
        chat_completions_active: chat_active,
        completions_active: cmpl_active,
        http_active: HttpActiveLoad {
            chat_completions: chat_active,
            completions: cmpl_active,
        },
    })
}

async fn models_handler(State(state): State<AppState>) -> impl IntoResponse {
    let thinking_enabled = state
        .output_codec
        .supports_thinking(state.effective_think_tags().as_ref());
    let vision_enabled = state.backend.metadata().features.vision_encode;
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.config.model_name,
            "object": "model",
            "created": 0,
            "owned_by": "subframe",
            "topology": topology_json(&state.config.topology),
            "capabilities": {
                "thinking_switch": thinking_enabled,
                "thinking_applicable": thinking_enabled,
                "vision": vision_enabled
            }
        }]
    }))
}

async fn capabilities_handler(State(state): State<AppState>) -> impl IntoResponse {
    let meta = state.backend.metadata();
    let snap = state.snapshot();
    let core_caps: Value =
        serde_json::from_str(&meta.capabilities_json).unwrap_or_else(|_| json!({}));
    let backend_identity = format!(
        "{}:{}:{}",
        meta.backend_name(),
        meta.model_id(),
        state.server_instance_id
    );
    Json(json!({
        "abi_version": format!("{}.{}", meta.model.abi_version >> 16, meta.model.abi_version & 0xffff),
        "backend": meta.backend_name(),
        "vision": meta.features.vision_encode,
        "model_id": meta.model_id(),
        "server_instance_id": state.server_instance_id,
        "endpoint_id": state.server_instance_id,
        "build_sha256": snap.build_sha256,
        "build_digest": snap.build_sha256,
        "backend_identity": backend_identity,
        "topology": topology_json(&state.config.topology),
        "core_capabilities_json": meta.capabilities_json,
        "core_capabilities": core_caps,
        "isa": {
            "backend_kind": meta.isa.backend_kind,
            "arch_id": meta.isa.arch_id,
            "arch_variant": meta.isa.arch_variant,
            "wave_size": meta.isa.wave_size,
            "feature_flags": meta.isa.feature_flags,
            "feature_flag_names": decode_isa_feature_flags(meta.isa.feature_flags),
        },
        "device": {
            "device_index": meta.device.device_index,
            "device_name": meta.device_name(),
            "sm_or_cu_count": meta.device.sm_or_cu_count,
            "os_major": meta.device.os_major,
            "os_minor": meta.device.os_minor,
            "vram_bytes": meta.device.vram_bytes,
            "uma_carveout_bytes": meta.device.uma_carveout_bytes,
            "l2_bytes": meta.device.l2_bytes,
            "mem_bw_gbps_x10": meta.device.mem_bw_gbps_x10,
            "runtime_flags": meta.device.runtime_flags,
            "runtime_flag_names": decode_dev_runtime_flags(meta.device.runtime_flags),
        },
        "model": {
            "execution_kind": meta.model.execution_kind,
            "weight_format": meta.model.weight_format,
            "physical_layers": meta.model.physical_layers,
            "execution_steps": meta.model.execution_steps,
            "vocab_size": meta.model.vocab_size,
            "max_seq_len": meta.model.max_seq_len,
            "kv_page_tokens": meta.model.kv_page_tokens,
            "max_batch_slots": meta.model.max_batch_slots,
            "max_draft_width": meta.model.max_draft_width,
            "state_flags": meta.model.state_flags,
            "state_flag_names": decode_state_flags(meta.model.state_flags),
            "core_cap_flags": meta.model.core_cap_flags,
            "core_cap_flag_names": decode_core_cap_flags(meta.model.core_cap_flags),
            "weights_bytes": meta.model.weights_bytes,
            "kv_pool_bytes": meta.model.kv_pool_bytes,
            "recurrent_pool_bytes": meta.model.recurrent_pool_bytes,
            "scratch_arena_bytes": meta.model.scratch_arena_bytes,
        }
    }))
}

async fn tokenize_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<TokenizeResponse>, ApiError> {
    require_json_content_type(&headers)?;
    let req: TokenizeRequest = parse_json_body(&body)?;
    let snap = state.snapshot();
    let tokenizer = &snap.tokenizer;
    let tokenizer_config = &snap.tokenizer_config;
    let text = if let Some(prompt) = req.prompt {
        prompt
    } else if let Some(text) = req.text {
        text
    } else if let Some(msgs) = req.messages {
        let chat_template_kwargs = parse_chat_template_kwargs(req.chat_template_kwargs.as_ref())?;
        let enable_thinking = chat_template_kwargs
            .as_ref()
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool);
        let tools = req.tools.filter(|t| !t.is_empty());
        let normalized = normalize_messages(&msgs)?;
        state
            .prompt_formatter
            .format_chat(
                &normalized,
                &ChatFormatOptions {
                    add_generation_prompt: true,
                    enable_thinking,
                    tools,
                    chat_template_kwargs,
                },
                tokenizer_config,
            )
            .map_err(|err| ApiError::bad_request(err.to_string(), Some("chat_template")))?
    } else {
        return Err(ApiError::bad_request(
            "expected one of `prompt`, `text`, or `messages`",
            Some("prompt"),
        ));
    };
    let tokens = tokenizer.encode(&text);
    let count = tokens.len();
    Ok(Json(TokenizeResponse { tokens, count }))
}

async fn teacher_force_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<crate::backend::TeacherForceResponse>, ApiError> {
    require_json_content_type(&headers)?;
    if !state.config.teacher_force_allowed() {
        return Err(ApiError::forbidden(
            "teacher_force endpoint is restricted to loopback binds; start server with --allow-teacher-force to enable on non-loopback addresses",
            "teacher_force_disabled",
        ));
    }
    let req: TeacherForceRequest = parse_json_body(&body)?;
    let eval_start = req.eval_start.unwrap_or(0) as usize;
    if eval_start >= req.token_ids.len() && !req.token_ids.is_empty() {
        return Err(ApiError::bad_request(
            format!(
                "teacher_force eval_start ({eval_start}) must be < token_ids.len() ({})",
                req.token_ids.len()
            ),
            Some("eval_start"),
        ));
    }
    let eval_rows = req.token_ids.len().saturating_sub(eval_start);
    let entries = eval_rows.saturating_mul(req.top_k as usize);
    let limit = state.config.max_teacher_force_entries.max(1);
    if entries > limit {
        return Err(ApiError::bad_request(
            format!("teacher_force eval_rows * top_k ({entries}) exceeds limit {limit}"),
            Some("top_k"),
        ));
    }
    let mut res = state
        .backend
        .teacher_force(req)
        .await
        .map_err(|_| ApiError::internal("teacher_force task cancelled"))?
        .map_err(ApiError::from_backend)?;
    let snap = state.snapshot();
    res.server_instance_id = Some(state.server_instance_id.clone());
    if res.build_sha256.is_none() {
        res.build_sha256 = snap.build_sha256.clone();
    }
    res.backend_identity = Some(format!(
        "{}:{}:{}",
        res.backend, res.model_id, state.server_instance_id
    ));
    Ok(Json(res))
}

async fn reload_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    require_json_content_type(&headers)?;
    let req: ReloadRequest = if body.is_empty() {
        ReloadRequest::default()
    } else {
        parse_json_body(&body)?
    };
    let outcome = execute_serialized_reload(state, req).await?;
    Ok(Json(json!({
        "status": "reloaded",
        "model_id": outcome.metadata.model_id(),
        "backend": outcome.metadata.backend_name(),
        "generation": outcome.generation,
    }))
    .into_response())
}
