//! Axum HTTP router and lightweight control/metadata endpoints.

use crate::ServerConfig;
use crate::backend::{InferenceBackend, ReloadRequest, TeacherForceRequest};
use crate::handlers::{chat_completions_handler, completions_handler};
use crate::types::{
    ApiError, HttpActiveLoad, LoadResponse, TokenizeRequest, TokenizeResponse, normalize_messages,
    parse_chat_template_kwargs,
};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rk_abi::{
    decode_core_cap_flags, decode_dev_runtime_flags, decode_isa_feature_flags, decode_state_flags,
};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{
    ChatFormatOptions, ThinkTags, Tokenizer, TokenizerConfig, load_from_dir, render_chat_prompt,
};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};
use tokio::net::TcpListener;

/// Shared state mounted on the Axum router.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServerConfig>,
    pub backend: Arc<dyn InferenceBackend>,
    tokenizer: Arc<RwLock<Arc<dyn Tokenizer>>>,
    tokenizer_config: Arc<RwLock<Arc<TokenizerConfig>>>,
    pub metrics: Arc<MetricsRegistry>,
    next_req_id: Arc<AtomicU64>,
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
        Self {
            config: Arc::new(config),
            backend,
            tokenizer: Arc::new(RwLock::new(tokenizer)),
            tokenizer_config: Arc::new(RwLock::new(Arc::new(tokenizer_config))),
            metrics,
            next_req_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Return the configured opt-in reasoning markers (server config overrides tokenizer config).
    #[must_use]
    pub fn effective_think_tags(&self) -> Option<ThinkTags> {
        self.config
            .think_tags
            .clone()
            .or_else(|| self.tokenizer_config().think_tags.clone())
    }

    #[must_use]
    pub fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(
            &self
                .tokenizer
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    #[must_use]
    pub fn tokenizer_config(&self) -> Arc<TokenizerConfig> {
        Arc::clone(
            &self
                .tokenizer_config
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    /// Atomically replace the active tokenizer and chat-template configuration (e.g. after reload).
    pub fn replace_tokenizer(&self, tokenizer: Arc<dyn Tokenizer>, config: TokenizerConfig) {
        *self
            .tokenizer
            .write()
            .unwrap_or_else(PoisonError::into_inner) = tokenizer;
        *self
            .tokenizer_config
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Arc::new(config);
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
    Json(json!({
        "status": "ok",
        "ready": true,
        "model": state.config.model_name,
        "backend": meta.backend_name(),
        "topology": topology_json(&state.config.topology),
    }))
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
    let thinking_enabled = state.effective_think_tags().is_some();
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.config.model_name,
            "object": "model",
            "created": 0,
            "owned_by": "recipe-kit",
            "topology": topology_json(&state.config.topology),
            "capabilities": {
                "thinking_switch": thinking_enabled,
                "thinking_applicable": thinking_enabled
            }
        }]
    }))
}

async fn capabilities_handler(State(state): State<AppState>) -> impl IntoResponse {
    let meta = state.backend.metadata();
    let core_caps: Value =
        serde_json::from_str(&meta.capabilities_json).unwrap_or_else(|_| json!({}));
    Json(json!({
        "abi_version": format!("{}.{}", meta.model.abi_version >> 16, meta.model.abi_version & 0xffff),
        "backend": meta.backend_name(),
        "model_id": meta.model_id(),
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
    body: Bytes,
) -> Result<Json<TokenizeResponse>, ApiError> {
    let req: TokenizeRequest = parse_json_body(&body)?;
    let tokenizer = state.tokenizer();
    let tokenizer_config = state.tokenizer_config();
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
        render_chat_prompt(
            &normalized,
            &ChatFormatOptions {
                add_generation_prompt: true,
                enable_thinking,
                tools,
                chat_template_kwargs,
            },
            &tokenizer_config,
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
    body: Bytes,
) -> Result<Json<crate::backend::TeacherForceResponse>, ApiError> {
    let req: TeacherForceRequest = parse_json_body(&body)?;
    let res = state
        .backend
        .teacher_force(req)
        .await
        .map_err(|_| ApiError::internal("teacher_force task cancelled"))?
        .map_err(|e| {
            if e.invalid_request {
                ApiError::bad_request(e.message, None)
            } else {
                ApiError::internal(e.message)
            }
        })?;
    Ok(Json(res))
}

async fn reload_handler(State(state): State<AppState>, body: Bytes) -> Result<Response, ApiError> {
    if !state.config.allow_reload {
        return Err(ApiError::forbidden(
            "reload endpoint is disabled; start server with --allow-reload",
            "reload_disabled",
        ));
    }
    let req: ReloadRequest = if body.is_empty() {
        ReloadRequest::default()
    } else {
        parse_json_body(&body)?
    };
    // Pre-load replacement tokenizer when the new model_dir carries a `tokenizer.json`
    // (or `tokenizer-compat/tokenizer.json`) so parse errors fail cleanly before tearing
    // down the live backend.
    let pending_tokenizer = if let Some(dir) = req.model_dir.as_deref() {
        let dir_path = Path::new(dir);
        if dir_path.join("tokenizer.json").is_file()
            || dir_path
                .join("tokenizer-compat")
                .join("tokenizer.json")
                .is_file()
        {
            let (tok, cfg) = load_from_dir(dir_path).map_err(|e| {
                ApiError::bad_request(format!("failed to load tokenizer: {e}"), Some("model_dir"))
            })?;
            if cfg.has_chat_template() {
                cfg.validate_chat_template().map_err(|e| {
                    ApiError::bad_request(format!("invalid chat template: {e}"), Some("model_dir"))
                })?;
            }
            Some((Arc::from(tok) as Arc<dyn Tokenizer>, cfg))
        } else {
            None
        }
    } else {
        None
    };
    let meta = state
        .backend
        .reload(req)
        .await
        .map_err(|_| ApiError::internal("reload task cancelled"))?
        .map_err(|e| ApiError::internal(e.message))?;
    if let Some((tok, cfg)) = pending_tokenizer {
        state.replace_tokenizer(tok, cfg);
    }
    Ok(Json(json!({
        "status": "reloaded",
        "model_id": meta.model_id(),
        "backend": meta.backend_name(),
    }))
    .into_response())
}
