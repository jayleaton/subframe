//! Serialized, cancel-safe `/v1/internal/reload` validation and atomic snapshot publishing.

use crate::ServerConfig;
use crate::backend::ReloadRequest;
use crate::routes::AppState;
use crate::types::ApiError;
use rk_abi::CoreMetadata;
use rk_tokenizer::{PromptFormatter, Tokenizer, TokenizerConfig, load_from_dir};
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokio::sync::oneshot;

pub(crate) struct ReloadOutcome {
    pub(crate) metadata: Arc<CoreMetadata>,
    pub(crate) generation: u64,
}

fn contains_parent_traversal(path: &Path) -> bool {
    path.components().any(|c| matches!(c, Component::ParentDir))
}

fn resolve_allowed_dirs(dirs: &[PathBuf]) -> Result<Vec<PathBuf>, ApiError> {
    let mut out = Vec::with_capacity(dirs.len());
    for dir in dirs {
        let canonical = std::fs::canonicalize(dir).map_err(|err| {
            ApiError::forbidden(
                format!(
                    "configured reload_allowed_dir `{}` cannot be resolved: {err}",
                    dir.display()
                ),
                "reload_path_not_allowed",
            )
        })?;
        if !canonical.is_dir() {
            return Err(ApiError::forbidden(
                format!(
                    "configured reload_allowed_dir `{}` is not a directory",
                    canonical.display()
                ),
                "reload_path_not_allowed",
            ));
        }
        out.push(canonical);
    }
    Ok(out)
}

fn is_under_allowed_dir(canonical: &Path, allowed: &[PathBuf]) -> bool {
    allowed.iter().any(|dir| canonical.starts_with(dir))
}

fn is_mock_model_dir(dir: &str) -> bool {
    dir == "mock" || dir.starts_with("mock/")
}

/// Validate reload policy:
/// - Refuse distributed multi-rank HTTP hot-reload with 501 Not Implemented.
/// - Fail closed when any configured `reload_allowed_dirs` entry is unresolvable or not a directory,
///   or when `reload_allowed_dirs` is empty for `core_path` or non-mock `model_dir` reloads.
/// - Reject path traversal (`..`), paths outside `reload_allowed_dirs`, and any previously loaded
///   dynamic `core_path` (where `RTLD_NODELETE` would silently reuse the prior image across A->A
///   or multi-hop A->B->A sequences).
pub(crate) fn validate_reload_request(
    config: &ServerConfig,
    loaded_core_paths: &HashSet<PathBuf>,
    req: &ReloadRequest,
) -> Result<Option<PathBuf>, ApiError> {
    if !config.allow_reload {
        return Err(ApiError::forbidden(
            "reload endpoint is disabled; start server with --allow-reload",
            "reload_disabled",
        ));
    }
    if config.topology.is_distributed() {
        return Err(ApiError::not_implemented(
            "HTTP hot-reload is not supported in distributed multi-rank mode; restart the cluster",
        ));
    }

    let allowed = resolve_allowed_dirs(&config.reload_allowed_dirs)?;

    let next_core_canonical = if let Some(core_raw) = req.core_path.as_deref() {
        let p = Path::new(core_raw);
        if core_raw.trim().is_empty() || contains_parent_traversal(p) {
            return Err(ApiError::bad_request(
                "core_path must be a non-empty path without `..` traversal",
                Some("core_path"),
            ));
        }
        if allowed.is_empty() {
            return Err(ApiError::forbidden(
                "core_path reload requires --reload-allowed-dir or an allowed startup core directory",
                "reload_path_not_allowed",
            ));
        }
        let canonical = std::fs::canonicalize(p).map_err(|err| {
            ApiError::bad_request(
                format!("core_path cannot be resolved: {err}"),
                Some("core_path"),
            )
        })?;
        if !canonical.is_file() {
            return Err(ApiError::bad_request(
                "core_path must reference a regular shared-library file",
                Some("core_path"),
            ));
        }
        if !is_under_allowed_dir(&canonical, &allowed) {
            return Err(ApiError::forbidden(
                format!(
                    "core_path `{}` is outside permitted reload directories",
                    canonical.display()
                ),
                "reload_path_not_allowed",
            ));
        }
        if loaded_core_paths.contains(canonical.as_path()) {
            return Err(ApiError::bad_request(
                "core_path resolves to a previously loaded library (RTLD_NODELETE prevents in-place reload of the same path); supply a distinct library path or restart the server",
                Some("core_path"),
            ));
        }
        Some(canonical)
    } else {
        None
    };

    if let Some(dir_raw) = req.model_dir.as_deref() {
        let p = Path::new(dir_raw);
        if dir_raw.trim().is_empty() || contains_parent_traversal(p) {
            return Err(ApiError::bad_request(
                "model_dir must be a non-empty path without `..` traversal",
                Some("model_dir"),
            ));
        }
        if !is_mock_model_dir(dir_raw) {
            if allowed.is_empty() {
                return Err(ApiError::forbidden(
                    "model_dir reload requires --reload-allowed-dir",
                    "reload_path_not_allowed",
                ));
            }
            let canonical = std::fs::canonicalize(p).map_err(|err| {
                ApiError::bad_request(
                    format!("model_dir cannot be resolved: {err}"),
                    Some("model_dir"),
                )
            })?;
            if !is_under_allowed_dir(&canonical, &allowed) {
                return Err(ApiError::forbidden(
                    format!(
                        "model_dir `{}` is outside permitted reload directories",
                        canonical.display()
                    ),
                    "reload_path_not_allowed",
                ));
            }
        }
    }

    Ok(next_core_canonical)
}

type LoadedTokenizer = (Arc<dyn Tokenizer>, TokenizerConfig);

fn preload_tokenizer_if_present(
    model_dir: Option<&str>,
    prompt_formatter: &dyn PromptFormatter,
) -> Result<Option<LoadedTokenizer>, ApiError> {
    let Some(dir) = model_dir else {
        return Ok(None);
    };
    let dir_path = Path::new(dir);
    if !dir_path.join("tokenizer.json").is_file()
        && !dir_path
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .is_file()
    {
        return Ok(None);
    }
    let (tok, cfg) = load_from_dir(dir_path).map_err(|e| {
        ApiError::bad_request(format!("failed to load tokenizer: {e}"), Some("model_dir"))
    })?;
    prompt_formatter.validate(&cfg).map_err(|e| {
        ApiError::bad_request(format!("invalid chat template: {e}"), Some("model_dir"))
    })?;
    Ok(Some((Arc::from(tok) as Arc<dyn Tokenizer>, cfg)))
}

/// Execute reload inside a detached serialized task so HTTP client cancellation can NEVER
/// abort tokenizer/generation publication after the backend has swapped weights/core.
pub(crate) async fn execute_serialized_reload(
    state: AppState,
    req: ReloadRequest,
) -> Result<ReloadOutcome, ApiError> {
    // Fast pre-check before spawning so obvious rejections fail immediately.
    let loaded_cores = state.loaded_core_paths();
    let _ = validate_reload_request(&state.config, &loaded_cores, &req)?;

    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let _guard = state.reload_lock().lock_owned().await;
        let outcome = run_locked_reload(&state, req).await;
        let _ = tx.send(outcome);
    });

    rx.await
        .map_err(|_| ApiError::internal("reload task terminated unexpectedly"))?
}

async fn run_locked_reload(
    state: &AppState,
    req: ReloadRequest,
) -> Result<ReloadOutcome, ApiError> {
    let loaded_cores = state.loaded_core_paths();
    let next_core_canonical = validate_reload_request(&state.config, &loaded_cores, &req)?;
    let prompt_formatter = state.prompt_formatter();
    let pending_tokenizer =
        preload_tokenizer_if_present(req.model_dir.as_deref(), prompt_formatter.as_ref())?;

    let metadata = state
        .backend
        .reload(req)
        .await
        .map_err(|_| ApiError::internal("reload task cancelled"))?
        .map_err(ApiError::from_backend)?;

    let generation = state.backend.generation();
    state.publish_reload_snapshot(generation, pending_tokenizer, next_core_canonical);

    Ok(ReloadOutcome {
        metadata,
        generation,
    })
}
