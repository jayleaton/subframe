//! Active and waiting slot state owned by the dedicated engine-thread `Scheduler`.

use crate::api::{EventNotifier, RequestId, SubmitRequest, TokenEvent};
use crate::sampler::SplitMix64;
use rk_abi::VisionSpanHandle;
use rk_kv::VisionHashSpan;
use rk_telemetry::TokenHasher;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::SyncSender;
use std::time::Instant;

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
    pub(crate) vision_spans: Vec<(u32, VisionSpanHandle)>,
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
    pub(crate) tx: SyncSender<TokenEvent>,
    pub(crate) on_event: Option<EventNotifier>,
    pub(crate) submitted_at: Instant,
    pub(crate) recorded_ttft: bool,
}

pub(crate) struct WaitingRequest {
    pub(crate) request_id: RequestId,
    pub(crate) req: SubmitRequest,
    pub(crate) cancel_flag: Arc<AtomicBool>,
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) tx: SyncSender<TokenEvent>,
    pub(crate) submitted_at: Instant,
}
