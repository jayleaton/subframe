//! Pluggable zero-allocation scheduler and speculation policy port (`SchedulerPolicy`).
//!
//! Custom adapters control admission ordering, prefill chunk budgets, per-slot decode routing,
//! and speculative draft widths without touching `rk-scheduler` internals or allocating on the
//! steady-state decode/verify hot path.

use crate::api::{RequestId, SpecMode};

/// Read-only view of a queued request inspected during admission scheduling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaitingCandidate {
    /// Zero-based index inside the scheduler's waiting queue.
    pub index: usize,
    pub request_id: RequestId,
    pub prompt_tokens: usize,
    pub max_tokens: u32,
    pub temperature: f32,
    pub has_vision: bool,
    /// Elapsed milliseconds since the request entered the waiting queue.
    pub wait_ms: u64,
}

/// Snapshot of live batch and context capacity during admission scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionContext {
    pub active_count: usize,
    pub max_batch_size: usize,
    pub active_context_tokens: usize,
    pub max_context_tokens: usize,
}

/// Execution route selected for an active decode slot on the current tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeRoute {
    /// Greedy single-token `SF_STEP_DECODE`.
    Plain,
    /// Stochastic `SF_STEP_DECODE` with `SF_STEP_FLAG_RETURN_TOPK` host sampling.
    Sampled,
    /// Native in-model MTP (`SF_STEP_DECODE | SF_STEP_FLAG_USE_MTP`).
    NativeMtp,
    /// Speculative draft + target verify (`SF_STEP_VERIFY_REPLAY`).
    VerifyReplay,
}

/// Zero-allocation per-slot context passed to [`SchedulerPolicy::select_decode_route`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeRouteContext {
    pub request_id: RequestId,
    pub active_batch_size: usize,
    pub remaining_tokens: u32,
    pub generated_tokens: u32,
    pub temperature: f32,
    pub allow_speculation: bool,
    pub enable_speculation: bool,
    pub spec_mode: SpecMode,
    pub has_ext_drafter: bool,
    pub enable_copy_draft: bool,
    pub verify_max_draft_width: u32,
    pub mtp_max_draft_width: u32,
    pub core_supports_sampled_step: bool,
    pub spec_accept_ema: f32,
}

/// Zero-allocation per-slot context passed to [`SchedulerPolicy::select_draft_width`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftWidthContext {
    pub request_id: RequestId,
    pub verify_batch_size: usize,
    pub remaining_tokens: u32,
    pub first_decode_step: bool,
    pub max_draft_width: u32,
    pub batched_cap: u32,
    pub drafter_emits_confidences: bool,
    pub spec_accept_ema: f32,
    /// Width recommended by SubFrame's built-in Option B (`PairState`) controller.
    pub default_width: u32,
}

/// Port for custom admission, prefill chunking, decode routing, and speculative width policies.
///
/// Every hot-path method (`select_decode_route`, `select_draft_width`, `on_verify_observation`)
/// receives stack-only `Copy` descriptors and `&self` so custom adapters can run with **zero
/// steady-state heap allocations** inside `Scheduler::tick()`.
///
/// The scheduler enforces hard safety invariants on every policy decision:
/// - Admission never exceeds `max_context_tokens` when `active_count > 0` or panics on an
///   out-of-bounds candidate index.
/// - Decode routing never dispatches stochastic slots (`temperature > 0.0`) to greedy-only routes
///   or speculative routes when the model core lacks the required capability.
/// - Draft widths are clamped to `min(max_draft_width, remaining_tokens.saturating_sub(1))`.
pub trait SchedulerPolicy: Send + Sync {
    /// Choose the next waiting candidate index to admit, or `None` to stop admitting this tick.
    ///
    /// Default: strict FIFO (`candidates[0]`) whenever context capacity permits.
    fn select_next_admission(
        &self,
        ctx: &AdmissionContext,
        candidates: &[WaitingCandidate],
    ) -> Option<usize> {
        let first = candidates.first()?;
        if ctx.active_count > 0
            && ctx
                .active_context_tokens
                .saturating_add(first.prompt_tokens)
                > ctx.max_context_tokens
        {
            return None;
        }
        Some(first.index)
    }

    /// Choose the prefill chunk token budget for the current tick.
    fn prefill_chunk_budget(
        &self,
        has_active_decode: bool,
        cold_default: usize,
        mixed_default: usize,
    ) -> usize {
        if has_active_decode {
            mixed_default.max(1)
        } else {
            cold_default.max(1)
        }
    }

    /// Choose the execution route for one active decode slot (hot path — keep zero-allocation).
    fn select_decode_route(&self, ctx: &DecodeRouteContext) -> DecodeRoute {
        let can_speculate = ctx.enable_speculation
            && ctx.spec_mode != SpecMode::Off
            && ctx.allow_speculation
            && ctx.remaining_tokens > 1;
        let can_mtp_route = can_speculate
            && ctx.mtp_max_draft_width > 0
            && match ctx.spec_mode {
                SpecMode::Mtp => true,
                SpecMode::Auto => !ctx.has_ext_drafter,
                SpecMode::Off | SpecMode::Draft => false,
            };

        let can_verify_route = can_speculate
            && ctx.verify_max_draft_width > 0
            && match ctx.spec_mode {
                SpecMode::Draft => ctx.has_ext_drafter || ctx.enable_copy_draft,
                SpecMode::Auto => ctx.has_ext_drafter || (!can_mtp_route && ctx.enable_copy_draft),
                SpecMode::Off | SpecMode::Mtp => false,
            };

        if ctx.temperature > 0.0 {
            if can_mtp_route && ctx.core_supports_sampled_step {
                DecodeRoute::NativeMtp
            } else if can_verify_route {
                DecodeRoute::VerifyReplay
            } else {
                DecodeRoute::Sampled
            }
        } else if can_speculate {
            match ctx.spec_mode {
                SpecMode::Off => DecodeRoute::Plain,
                SpecMode::Mtp => {
                    if ctx.mtp_max_draft_width > 0 {
                        DecodeRoute::NativeMtp
                    } else {
                        DecodeRoute::Plain
                    }
                }
                SpecMode::Draft => {
                    if (ctx.has_ext_drafter || ctx.enable_copy_draft)
                        && ctx.verify_max_draft_width > 0
                    {
                        DecodeRoute::VerifyReplay
                    } else {
                        DecodeRoute::Plain
                    }
                }
                SpecMode::Auto => {
                    if ctx.has_ext_drafter && ctx.verify_max_draft_width > 0 {
                        DecodeRoute::VerifyReplay
                    } else if !ctx.has_ext_drafter && ctx.mtp_max_draft_width > 0 {
                        DecodeRoute::NativeMtp
                    } else if !ctx.has_ext_drafter
                        && ctx.enable_copy_draft
                        && ctx.verify_max_draft_width > 0
                    {
                        DecodeRoute::VerifyReplay
                    } else {
                        DecodeRoute::Plain
                    }
                }
            }
        } else {
            DecodeRoute::Plain
        }
    }

    /// Choose the desired speculative draft width for one slot (hot path — keep zero-allocation).
    ///
    /// Default returns `ctx.default_width` from SubFrame's Option B `PairState` controller.
    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width
    }

    /// Choose the maximum `CopyIndex` graft width for one slot (hot path — keep zero-allocation).
    ///
    /// Default returns `desired` so custom policies implementing [`Self::select_draft_width`] are
    /// never bypassed by `CopyIndex` tail grafting (even when `ctx.default_width <= desired`).
    /// [`DefaultSchedulerPolicy`] overrides this to uncap `CopyIndex` past `step1_width` up to
    /// `min(ctx.max_draft_width, ctx.remaining_tokens.saturating_sub(1))` whenever `desired > 0`.
    fn select_graft_width(&self, _ctx: &DraftWidthContext, desired: u32) -> u32 {
        desired
    }

    /// Optional zero-allocation observation callback fired after each verified speculative slot.
    fn on_verify_observation(&self, _drafted: u32, _accepted: u32, _verify_batch_size: usize) {}
}

/// Default [`SchedulerPolicy`] adapter implementing FIFO admission, standard `SpecMode` decode
/// routing, Option B `PairState` draft widths, and cold/mixed prefill chunk budgets.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultSchedulerPolicy;

impl SchedulerPolicy for DefaultSchedulerPolicy {
    fn select_graft_width(&self, ctx: &DraftWidthContext, desired: u32) -> u32 {
        if desired == 0 {
            0
        } else {
            ctx.max_draft_width
                .min(ctx.remaining_tokens.saturating_sub(1))
        }
    }
}

/// Enforce core capability, slot speculation eligibility, and sampling invariants on any
/// policy-returned [`DecodeRoute`].
#[inline]
pub(crate) fn sanitize_decode_route(
    requested: DecodeRoute,
    ctx: &DecodeRouteContext,
) -> DecodeRoute {
    if ctx.temperature > 0.0 {
        return match requested {
            DecodeRoute::NativeMtp
                if ctx.allow_speculation
                    && ctx.mtp_max_draft_width > 0
                    && ctx.core_supports_sampled_step
                    && ctx.remaining_tokens > 1 =>
            {
                DecodeRoute::NativeMtp
            }
            DecodeRoute::VerifyReplay
                if ctx.allow_speculation
                    && ctx.verify_max_draft_width > 0
                    && ctx.remaining_tokens > 1
                    && (ctx.has_ext_drafter || ctx.enable_copy_draft) =>
            {
                DecodeRoute::VerifyReplay
            }
            _ => DecodeRoute::Sampled,
        };
    }

    match requested {
        DecodeRoute::NativeMtp
            if ctx.allow_speculation && ctx.mtp_max_draft_width > 0 && ctx.remaining_tokens > 1 =>
        {
            DecodeRoute::NativeMtp
        }
        DecodeRoute::VerifyReplay
            if ctx.allow_speculation
                && ctx.verify_max_draft_width > 0
                && ctx.remaining_tokens > 1
                && (ctx.has_ext_drafter || ctx.enable_copy_draft) =>
        {
            DecodeRoute::VerifyReplay
        }
        _ => DecodeRoute::Plain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_cap_ctx(temperature: f32, allow_speculation: bool) -> DecodeRouteContext {
        DecodeRouteContext {
            request_id: RequestId(1),
            active_batch_size: 1,
            remaining_tokens: 16,
            generated_tokens: 1,
            temperature,
            allow_speculation,
            enable_speculation: true,
            spec_mode: SpecMode::Auto,
            has_ext_drafter: true,
            enable_copy_draft: true,
            verify_max_draft_width: 8,
            mtp_max_draft_width: 4,
            core_supports_sampled_step: true,
            spec_accept_ema: 0.8,
        }
    }

    #[test]
    fn sanitize_decode_route_blocks_speculation_when_slot_disallows_it() {
        let greedy_disallowed = full_cap_ctx(0.0, false);
        assert_eq!(
            sanitize_decode_route(DecodeRoute::NativeMtp, &greedy_disallowed),
            DecodeRoute::Plain
        );
        assert_eq!(
            sanitize_decode_route(DecodeRoute::VerifyReplay, &greedy_disallowed),
            DecodeRoute::Plain
        );

        let sampled_disallowed = full_cap_ctx(0.8, false);
        assert_eq!(
            sanitize_decode_route(DecodeRoute::NativeMtp, &sampled_disallowed),
            DecodeRoute::Sampled
        );
        assert_eq!(
            sanitize_decode_route(DecodeRoute::VerifyReplay, &sampled_disallowed),
            DecodeRoute::Sampled
        );

        let greedy_allowed = full_cap_ctx(0.0, true);
        assert_eq!(
            sanitize_decode_route(DecodeRoute::NativeMtp, &greedy_allowed),
            DecodeRoute::NativeMtp
        );
        assert_eq!(
            sanitize_decode_route(DecodeRoute::VerifyReplay, &greedy_allowed),
            DecodeRoute::VerifyReplay
        );

        let sampled_allowed = full_cap_ctx(0.8, true);
        assert_eq!(
            sanitize_decode_route(DecodeRoute::NativeMtp, &sampled_allowed),
            DecodeRoute::NativeMtp
        );
        assert_eq!(
            sanitize_decode_route(DecodeRoute::VerifyReplay, &sampled_allowed),
            DecodeRoute::VerifyReplay
        );
    }
}
