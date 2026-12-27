//! Incremental and step-coalesced async token stream handles bridging `rk-scheduler` to HTTP/SSE.

use rk_scheduler::{FinishReason, RequestStream, TokenEvent as SchedTokenEvent};
use rk_telemetry::TokenHashDigest;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::TryRecvError;
use tokio::sync::{Notify, mpsc as tokio_mpsc};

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

/// Coalesced step-level stream event yielded to SSE adapters.
pub(crate) enum CoalescedEvent {
    /// One or more tokens accepted in the current step (written into caller's `token_buf`).
    Tokens,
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
    pending: Option<TokenEvent>,
}

impl InferenceStream {
    #[must_use]
    pub fn from_scheduler(stream: RequestStream, notify: Arc<Notify>) -> Self {
        Self {
            inner: StreamInner::Scheduler { stream, notify },
            pending: None,
        }
    }

    #[must_use]
    pub fn from_channel(
        rx: tokio_mpsc::UnboundedReceiver<TokenEvent>,
        cancel_flag: Arc<AtomicBool>,
    ) -> Self {
        Self {
            inner: StreamInner::Channel { rx, cancel_flag },
            pending: None,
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

    fn try_recv_inner(&mut self) -> Option<(TokenEvent, bool)> {
        match &mut self.inner {
            StreamInner::Scheduler { stream, .. } => stream
                .try_recv_with_step_end()
                .ok()
                .map(|(ev, end)| (convert_scheduler_event(ev), end)),
            StreamInner::Channel { rx, .. } => rx.try_recv().ok().map(|ev| (ev, false)),
        }
    }

    async fn recv_inner(&mut self) -> Option<(TokenEvent, bool)> {
        match &mut self.inner {
            StreamInner::Scheduler { stream, notify } => loop {
                let notified = notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                match stream.try_recv_with_step_end() {
                    Ok((ev, end)) => return Some((convert_scheduler_event(ev), end)),
                    Err(TryRecvError::Empty) => notified.await,
                    Err(TryRecvError::Disconnected) => return None,
                }
            },
            StreamInner::Channel { rx, .. } => rx.recv().await.map(|ev| (ev, false)),
        }
    }

    /// Await the next streamed token or terminal lifecycle event.
    pub async fn recv(&mut self) -> Option<TokenEvent> {
        if let Some(ev) = self.pending.take() {
            return Some(ev);
        }
        self.recv_inner().await.map(|(ev, _)| ev)
    }

    /// Await the next event, coalescing all tokens accepted in the same speculative step
    /// (up to the scheduler's `step_end` marker) into `token_buf` so SSE emits one delta
    /// chunk per step without merging across separate engine steps.
    pub(crate) async fn recv_coalesced(
        &mut self,
        token_buf: &mut Vec<u32>,
    ) -> Option<CoalescedEvent> {
        const MAX_COALESCE_TOKENS: usize = 64;
        let (first, first_step_end) = match self.pending.take() {
            Some(ev) => (ev, true),
            None => self.recv_inner().await?,
        };
        match first {
            TokenEvent::Token(id) => {
                token_buf.clear();
                token_buf.push(id);
                if !first_step_end {
                    while token_buf.len() < MAX_COALESCE_TOKENS {
                        match self.try_recv_inner() {
                            Some((TokenEvent::Token(next_id), step_end)) => {
                                token_buf.push(next_id);
                                if step_end {
                                    break;
                                }
                            }
                            Some((other, _)) => {
                                self.pending = Some(other);
                                break;
                            }
                            None => break,
                        }
                    }
                }
                Some(CoalescedEvent::Tokens)
            }
            TokenEvent::Done {
                finish_reason,
                token_sha,
                token_sha256,
                completion_tokens,
                cached_tokens,
            } => Some(CoalescedEvent::Done {
                finish_reason,
                token_sha,
                token_sha256,
                completion_tokens,
                cached_tokens,
            }),
            TokenEvent::Error(msg) => Some(CoalescedEvent::Error(msg)),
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
