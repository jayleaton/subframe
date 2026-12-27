//! Engine liveness and readiness state shared lock-free between the engine thread and callers.

use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

const STATE_READY: u8 = 0;
const STATE_RELOADING: u8 = 1;
const STATE_UNAVAILABLE: u8 = 2;
const STATE_DEAD: u8 = 3;

/// Live readiness state of the dedicated engine thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineHealth {
    /// Engine thread is alive and accepting requests.
    Ready,
    /// Engine thread is draining or loading replacement weights/core.
    Reloading,
    /// Engine thread is alive but cannot safely serve (e.g. poisoned cluster, failed reload,
    /// or uncertain physical slot state).
    Unavailable(String),
    /// Engine thread has exited or panicked.
    Dead(String),
}

impl EngineHealth {
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    #[must_use]
    pub const fn status_str(&self) -> &'static str {
        match self {
            Self::Ready => "ok",
            Self::Reloading => "reloading",
            Self::Unavailable(_) => "unavailable",
            Self::Dead(_) => "dead",
        }
    }

    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Ready => None,
            Self::Reloading => Some("engine reload in progress"),
            Self::Unavailable(msg) | Self::Dead(msg) => Some(msg.as_str()),
        }
    }
}

/// Lock-free atomic readiness + monotonic model generation tracker.
pub(crate) struct EngineHealthTracker {
    state: AtomicU8,
    reason: RwLock<Option<String>>,
    generation: AtomicU64,
}

impl EngineHealthTracker {
    #[must_use]
    pub(crate) fn new_ready() -> Self {
        Self {
            state: AtomicU8::new(STATE_READY),
            reason: RwLock::new(None),
            generation: AtomicU64::new(0),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_ready(&self) -> bool {
        self.state.load(Ordering::Acquire) == STATE_READY
    }

    #[inline]
    #[must_use]
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn bump_generation(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> EngineHealth {
        let code = self.state.load(Ordering::Acquire);
        match code {
            STATE_READY => EngineHealth::Ready,
            STATE_RELOADING => EngineHealth::Reloading,
            STATE_UNAVAILABLE => EngineHealth::Unavailable(self.read_reason("engine unavailable")),
            _ => EngineHealth::Dead(self.read_reason("engine thread stopped")),
        }
    }

    pub(crate) fn set_ready(&self) {
        if let Ok(mut guard) = self.reason.write() {
            *guard = None;
        }
        self.state.store(STATE_READY, Ordering::Release);
    }

    pub(crate) fn set_reloading(&self) {
        if let Ok(mut guard) = self.reason.write() {
            *guard = Some("engine reload in progress".to_string());
        }
        self.state.store(STATE_RELOADING, Ordering::Release);
    }

    pub(crate) fn set_unavailable(&self, msg: String) {
        if let Ok(mut guard) = self.reason.write() {
            *guard = Some(msg);
        }
        self.state.store(STATE_UNAVAILABLE, Ordering::Release);
    }

    pub(crate) fn set_dead(&self, msg: String) {
        if let Ok(mut guard) = self.reason.write() {
            *guard = Some(msg);
        }
        self.state.store(STATE_DEAD, Ordering::Release);
    }

    fn read_reason(&self, fallback: &str) -> String {
        self.reason
            .read()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| fallback.to_string())
    }
}
