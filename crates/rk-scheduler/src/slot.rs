//! Active and waiting slot state owned by the dedicated engine-thread `Scheduler`.

use crate::api::{EventNotifier, RequestId, SubmitRequest, TokenEvent};
use crate::core_cluster::TrackedVisionSpan;
use crate::sampler::SplitMix64;
use rk_kv::VisionHashSpan;
use rk_telemetry::TokenHasher;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::time::Instant;

/// Result of attempting to flush buffered events on a [`NotifyingSender`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlushState {
    Drained,
    Backpressured,
    Disconnected,
}

/// RAII token-event sender paired with its wake notifier.
///
/// Never blocks the engine thread: uses `try_send` exclusively, holds at most one pending
/// event inline (`pending_first`, zero heap allocations) plus a bounded overflow queue for
/// multi-token speculative bursts until the consumer drains or disconnects. Dropping
/// `NotifyingSender` always drops the channel sender FIRST and then invokes
/// `EventNotifier::notify()`, guaranteeing that no async consumer sleeping on a stream
/// can ever hang if a slot is dropped on shutdown, error, or engine panic.
pub(crate) struct NotifyingSender {
    tx: Option<SyncSender<(TokenEvent, bool)>>,
    on_event: Option<EventNotifier>,
    pending_first: Option<(TokenEvent, bool)>,
    pending_overflow: VecDeque<(TokenEvent, bool)>,
}

impl NotifyingSender {
    #[inline]
    pub(crate) fn new(tx: SyncSender<(TokenEvent, bool)>, on_event: Option<EventNotifier>) -> Self {
        Self {
            tx: Some(tx),
            on_event,
            pending_first: None,
            pending_overflow: VecDeque::new(),
        }
    }

    #[inline]
    pub(crate) fn is_backpressured(&self) -> bool {
        self.pending_first.is_some()
    }

    #[inline]
    pub(crate) fn notify(&self) {
        if let Some(n) = &self.on_event {
            n.notify();
        }
    }

    /// Flush any backpressured events without blocking the engine thread.
    #[inline]
    pub(crate) fn try_flush(&mut self) -> FlushState {
        let Some(tx) = &self.tx else {
            self.pending_first = None;
            self.pending_overflow.clear();
            return FlushState::Disconnected;
        };
        let mut sent_any = false;
        while let Some(ev) = self.pending_first.take() {
            match tx.try_send(ev) {
                Ok(()) => {
                    sent_any = true;
                    self.pending_first = self.pending_overflow.pop_front();
                }
                Err(TrySendError::Full(ev)) => {
                    self.pending_first = Some(ev);
                    if sent_any {
                        self.notify();
                    }
                    return FlushState::Backpressured;
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.pending_overflow.clear();
                    return FlushState::Disconnected;
                }
            }
        }
        if sent_any {
            self.notify();
        }
        FlushState::Drained
    }

    /// Enqueue a token or terminal event without ever blocking the engine thread.
    ///
    /// Returns `false` only if the consumer has disconnected. When the bounded channel is full,
    /// stores the event in `pending_first` (zero allocation for single-event backpressure) or
    /// `pending_overflow` (for multi-token speculative bursts) and returns `true`.
    #[inline]
    pub(crate) fn try_enqueue(&mut self, ev: TokenEvent) -> bool {
        self.try_enqueue_step(ev, true, true)
    }

    /// Enqueue an event tagged with whether it concludes the current engine step (`step_end`),
    /// optionally deferring consumer wakeup until the step's last token is enqueued.
    #[inline]
    pub(crate) fn try_enqueue_step(
        &mut self,
        ev: TokenEvent,
        step_end: bool,
        notify_now: bool,
    ) -> bool {
        let item = (ev, step_end);
        let ok = if self.pending_first.is_some() {
            self.pending_overflow.push_back(item);
            true
        } else if let Some(tx) = &self.tx {
            match tx.try_send(item) {
                Ok(()) => true,
                Err(TrySendError::Full(item)) => {
                    self.pending_first = Some(item);
                    true
                }
                Err(TrySendError::Disconnected(_)) => false,
            }
        } else {
            false
        };
        if ok && notify_now {
            self.notify();
        }
        ok
    }

    /// Best-effort non-blocking send for cancellation or waiting-queue terminal events.
    pub(crate) fn try_send_best_effort(&self, ev: TokenEvent) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send((ev, true));
        }
        self.notify();
    }

    /// Best-effort send a terminal `Error` event and wake the consumer.
    pub(crate) fn try_send_error(&self, msg: String) {
        self.try_send_best_effort(TokenEvent::Error(msg));
    }
}

impl Drop for NotifyingSender {
    fn drop(&mut self) {
        self.pending_first = None;
        self.pending_overflow.clear();
        // Drop the sender BEFORE waking so the receiver observes Disconnected immediately.
        drop(self.tx.take());
        if let Some(n) = self.on_event.take() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                n.notify();
            }));
        }
    }
}

/// Completed request whose core slot has been freed while its terminal event drains non-blockingly.
pub(crate) struct DrainingStream {
    pub(crate) sender: NotifyingSender,
    pub(crate) cancel_flag: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotPhase {
    Prefill,
    Decode,
}

pub(crate) struct ActiveSlot {
    pub(crate) request_id: RequestId,
    pub(crate) core_slot_id: u32,
    pub(crate) phase: SlotPhase,
    pub(crate) prompt_tokens: Vec<u32>,
    pub(crate) vision_hashes: Vec<VisionHashSpan>,
    pub(crate) vision_spans: Vec<(u32, TrackedVisionSpan)>,
    pub(crate) prefill_cursor: usize,
    pub(crate) cached_tokens: u32,
    pub(crate) pos: u32,
    pub(crate) anchor_token: u32,
    pub(crate) generated_tokens: u32,
    pub(crate) max_tokens: u32,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) min_p: f32,
    pub(crate) top_k: Option<u32>,
    pub(crate) ignore_eos: bool,
    pub(crate) stop_token_ids: Vec<u32>,
    pub(crate) allow_speculation: bool,
    pub(crate) drafter_state_synced: bool,
    pub(crate) first_decode_step: bool,
    pub(crate) in_verify: bool,
    pub(crate) seed: u64,
    pub(crate) rng: SplitMix64,
    pub(crate) hasher: TokenHasher,
    pub(crate) spec_drafted: u64,
    pub(crate) spec_accepted: u64,
    pub(crate) spec_delivered: u64,
    pub(crate) mtp_capacity_tokens: u64,
    pub(crate) mtp_bonus_emitted: u64,
    pub(crate) mtp_bonus_delivered: u64,
    pub(crate) spec_accept_ema: f32,
    pub(crate) spec_acc_ema: f32,
    pub(crate) spec_trials_ema: f32,
    pub(crate) cancel_flag: Arc<AtomicBool>,
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) sender: NotifyingSender,
    pub(crate) submitted_at: Instant,
    pub(crate) recorded_ttft: bool,
}

pub(crate) struct WaitingRequest {
    pub(crate) request_id: RequestId,
    pub(crate) req: SubmitRequest,
    pub(crate) cancel_flag: Arc<AtomicBool>,
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) sender: NotifyingSender,
    pub(crate) submitted_at: Instant,
}

impl WaitingRequest {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn into_active_slot(
        self,
        core_slot_id: u32,
        vision_hashes: Vec<VisionHashSpan>,
        vision_spans: Vec<(u32, TrackedVisionSpan)>,
        matched_tokens: usize,
        allow_speculation: bool,
        drafter_state_synced: bool,
        seed: u64,
    ) -> ActiveSlot {
        ActiveSlot {
            request_id: self.request_id,
            core_slot_id,
            phase: SlotPhase::Prefill,
            prompt_tokens: self.req.prompt_tokens,
            vision_hashes,
            vision_spans,
            prefill_cursor: matched_tokens,
            cached_tokens: matched_tokens as u32,
            pos: matched_tokens as u32,
            anchor_token: 0,
            generated_tokens: 0,
            max_tokens: self.req.sampling.max_tokens,
            temperature: self.req.sampling.temperature,
            top_p: self.req.sampling.top_p,
            min_p: self.req.min_p,
            top_k: self.req.top_k,
            ignore_eos: self.req.sampling.ignore_eos,
            stop_token_ids: self.req.stop_token_ids,
            allow_speculation,
            drafter_state_synced,
            first_decode_step: true,
            in_verify: false,
            seed,
            rng: SplitMix64::new(seed),
            hasher: TokenHasher::new(),
            spec_drafted: 0,
            spec_accepted: 0,
            spec_delivered: 0,
            mtp_capacity_tokens: 0,
            mtp_bonus_emitted: 0,
            mtp_bonus_delivered: 0,
            spec_accept_ema: 0.65,
            spec_acc_ema: 2.60,
            spec_trials_ema: 4.0,
            cancel_flag: self.cancel_flag,
            stop_flag: self.stop_flag,
            sender: self.sender,
            submitted_at: self.submitted_at,
            recorded_ttft: false,
        }
    }
}
