//! Active and waiting slot state owned by the dedicated engine-thread `Scheduler`.

use crate::api::{EventNotifier, RequestId, SubmitRequest, TokenEvent};
use crate::core_cluster::TrackedVisionSpan;
use crate::sampler::SplitMix64;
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
            tx: self.tx,
            on_event: self.req.on_event,
            submitted_at: self.submitted_at,
            recorded_ttft: false,
        }
    }
}
