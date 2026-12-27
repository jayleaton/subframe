//! Active and waiting slot state owned by the dedicated engine-thread `Scheduler`.

use crate::api::{EventNotifier, RequestId, SubmitRequest, TokenEvent};
use crate::core_cluster::TrackedVisionSpan;
use crate::sampler::SplitMix64;
use rk_kv::VisionHashSpan;
use rk_telemetry::TokenHasher;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::time::Instant;

/// RAII token-event sender paired with its wake notifier.
///
/// Dropping `NotifyingSender` always drops the channel sender FIRST and then invokes
/// `EventNotifier::notify()`, guaranteeing that no async consumer sleeping on a stream
/// can ever hang if a slot is dropped on shutdown, error, or engine panic.
pub(crate) struct NotifyingSender {
    tx: Option<SyncSender<TokenEvent>>,
    on_event: Option<EventNotifier>,
}

impl NotifyingSender {
    #[inline]
    pub(crate) fn new(tx: SyncSender<TokenEvent>, on_event: Option<EventNotifier>) -> Self {
        Self {
            tx: Some(tx),
            on_event,
        }
    }

    #[inline]
    pub(crate) fn notify(&self) {
        if let Some(n) = &self.on_event {
            n.notify();
        }
    }

    /// Send a token event, blocking only if the bounded stream is temporarily full.
    /// Returns `false` when the consumer has disconnected.
    #[inline]
    pub(crate) fn send_token(&self, ev: TokenEvent) -> bool {
        let Some(tx) = &self.tx else {
            return false;
        };
        match tx.try_send(ev) {
            Ok(()) => {
                self.notify();
                true
            }
            Err(TrySendError::Full(ev)) => {
                self.notify();
                if tx.send(ev).is_err() {
                    return false;
                }
                self.notify();
                true
            }
            Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// Send a terminal `Finished` event and wake the consumer.
    pub(crate) fn send_terminal(&self, ev: TokenEvent, block_if_full: bool) {
        if let Some(tx) = &self.tx {
            match tx.try_send(ev) {
                Ok(()) => {}
                Err(TrySendError::Full(ev)) if block_if_full => {
                    self.notify();
                    let _ = tx.send(ev);
                }
                Err(_) => {}
            }
        }
        self.notify();
    }

    /// Best-effort send a terminal `Error` event and wake the consumer.
    pub(crate) fn try_send_error(&self, msg: String) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(TokenEvent::Error(msg));
        }
        self.notify();
    }
}

impl Drop for NotifyingSender {
    fn drop(&mut self) {
        // Drop the sender BEFORE waking so the receiver observes Disconnected immediately.
        drop(self.tx.take());
        if let Some(n) = self.on_event.take() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                n.notify();
            }));
        }
    }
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
    pub(crate) ignore_eos: bool,
    pub(crate) stop_token_ids: Vec<u32>,
    pub(crate) allow_speculation: bool,
    pub(crate) first_decode_step: bool,
    pub(crate) in_verify: bool,
    pub(crate) rng: SplitMix64,
    pub(crate) hasher: TokenHasher,
    pub(crate) spec_drafted: u64,
    pub(crate) spec_accepted: u64,
    pub(crate) spec_delivered: u64,
    pub(crate) mtp_capacity_tokens: u64,
    pub(crate) mtp_bonus_emitted: u64,
    pub(crate) mtp_bonus_delivered: u64,
    pub(crate) spec_accept_ema: f32,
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
    pub(crate) fn into_active_slot(
        self,
        core_slot_id: u32,
        vision_hashes: Vec<VisionHashSpan>,
        vision_spans: Vec<(u32, TrackedVisionSpan)>,
        matched_tokens: usize,
        allow_speculation: bool,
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
            ignore_eos: self.req.sampling.ignore_eos,
            stop_token_ids: self.req.stop_token_ids,
            allow_speculation,
            first_decode_step: true,
            in_verify: false,
            rng: SplitMix64::new(seed),
            hasher: TokenHasher::new(),
            spec_drafted: 0,
            spec_accepted: 0,
            spec_delivered: 0,
            mtp_capacity_tokens: 0,
            mtp_bonus_emitted: 0,
            mtp_bonus_delivered: 0,
            spec_accept_ema: 0.65,
            cancel_flag: self.cancel_flag,
            stop_flag: self.stop_flag,
            sender: self.sender,
            submitted_at: self.submitted_at,
            recorded_ttft: false,
        }
    }
}
