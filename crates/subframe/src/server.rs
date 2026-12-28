//! High-level embedded SubFrame HTTP/SSE [`Server`] and [`RunningServer`] handles.

pub use crate::builder::{CoreSource, ServerBuilder};

use axum::Router;
use rk_abi::CoreMetadata;
use rk_server::{AppState, build_router, serve};
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

/// Error returned while constructing or running an embedded `subframe::Server`.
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

/// Configured embedded SubFrame HTTP/SSE server ready to bind or mount as an Axum [`Router`].
pub struct Server {
    bind_addr: String,
    state: AppState,
}

impl Server {
    /// Start configuring an embedded SubFrame server over a static vtable or loaded [`rk_abi::CoreLibrary`].
    #[must_use]
    pub fn builder(core: impl Into<CoreSource>) -> ServerBuilder {
        ServerBuilder::new(core)
    }

    /// Wrap an already-assembled [`AppState`] (e.g. when injecting a custom [`rk_server::InferenceBackend`]).
    #[must_use]
    pub fn from_state(bind_addr: impl Into<String>, state: AppState) -> Self {
        Self {
            bind_addr: bind_addr.into(),
            state,
        }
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

    /// Build the Axum [`Router`] exposing all canonical OpenAI-compatible SubFrame endpoints.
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
