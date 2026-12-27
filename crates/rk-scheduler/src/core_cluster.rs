//! Unified zero-overhead execution facade pairing `CoreHandle`, optional `DrafterHandle`,
//! and optional multi-rank `CoordinatorCluster`.
//!
//! When `coordinator` is `None` (single-rank), every operation forwards directly inline to
//! `CoreHandle` / `DrafterHandle` with zero heap allocations and zero abstraction tax.
//! When `coordinator` is `Some(...)`, every slot lifecycle, step, drafter, and vision call
//! executes in lockstep across all `world_size` ranks.

use crate::dist_coordinator::CoordinatorCluster;
use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, DrafterHandle, SfDrafterDesc, SfSlotStats, StepInputView,
    StepOutputView, StepTelemetryView, VisionSpanHandle,
};
use rk_kv::KvSlotExecutor;

/// Tracked vision span pairing a local RAII handle with its cluster-wide span ID.
pub(crate) struct TrackedVisionSpan {
    pub(crate) span_id: u64,
    pub(crate) handle: VisionSpanHandle,
}

/// Engine-thread core + optional drafter + optional multi-rank coordinator.
pub(crate) struct CoreCluster {
    pub(crate) core: CoreHandle,
    pub(crate) drafter: Option<DrafterHandle>,
    pub(crate) coordinator: Option<CoordinatorCluster>,
}

impl CoreCluster {
    #[must_use]
    pub(crate) fn new(
        core: CoreHandle,
        drafter: Option<DrafterHandle>,
        coordinator: Option<CoordinatorCluster>,
    ) -> Self {
        Self {
            core,
            drafter,
            coordinator,
        }
    }

    pub(crate) fn snapshot_metadata(&self) -> Result<CoreMetadata, AbiError> {
        self.core.snapshot_metadata()
    }

    #[inline]
    pub(crate) fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    #[inline]
    pub(crate) fn drafter_desc(&self) -> Option<&SfDrafterDesc> {
        self.drafter.as_ref().map(DrafterHandle::desc)
    }

    #[inline]
    pub(crate) fn slot_stats(&self) -> Result<SfSlotStats, AbiError> {
        self.core.slot_stats()
    }

    #[inline]
    pub(crate) fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_free(&mut self.core, slot_id)
        } else {
            self.core.slot_free(slot_id)
        }
    }

    #[inline]
    pub(crate) fn slot_rollback(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_rollback(&mut self.core, slot_id)
        } else {
            self.core.slot_rollback(slot_id)
        }
    }

    #[inline]
    pub(crate) fn slot_commit_batch(
        &mut self,
        slot_ids: &[u32],
        accepted_tokens: &[u32],
    ) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_commit_batch(&mut self.core, slot_ids, accepted_tokens)
        } else {
            self.core.slot_commit_batch(slot_ids, accepted_tokens)
        }
    }

    #[inline]
    pub(crate) fn step(
        &mut self,
        input: &StepInputView<'_>,
        vision_span_ids: Option<&[u64]>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.step(&mut self.core, input, vision_span_ids, output, telemetry)
        } else {
            self.core.step(input, output, telemetry)
        }
    }

    #[inline]
    pub(crate) fn draft_reset_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Ok(());
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_reset_slot(drafter, slot_id)
        } else {
            drafter.reset_slot(slot_id)
        }
    }

    #[inline]
    pub(crate) fn draft_absorb(
        &mut self,
        slot_ids: &[u32],
        accepted_counts: &[u32],
    ) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Ok(());
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_absorb(drafter, slot_ids, accepted_counts)
        } else {
            drafter.absorb(slot_ids, accepted_counts)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn draft_propose(
        &mut self,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        anchor_tokens: &[u32],
        target_widths: &[u32],
        flags: u32,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Err(AbiError::Unsupported("draft_propose without drafter"));
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_propose(
                drafter,
                slot_ids,
                pos_offsets,
                anchor_tokens,
                target_widths,
                flags,
                out_draft_tokens,
                out_widths,
                out_confidences,
            )
        } else {
            drafter.propose(
                slot_ids,
                pos_offsets,
                anchor_tokens,
                target_widths,
                flags,
                out_draft_tokens,
                out_widths,
                out_confidences,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vision_encode(
        &mut self,
        dtype: u32,
        width: u32,
        height: u32,
        channels: u32,
        insert_token_pos: u32,
        data: &[u8],
    ) -> Result<TrackedVisionSpan, AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            let (span_id, handle) = coord.vision_encode(
                &mut self.core,
                dtype,
                width,
                height,
                channels,
                insert_token_pos,
                data,
            )?;
            Ok(TrackedVisionSpan { span_id, handle })
        } else {
            let handle =
                self.core
                    .vision_encode(dtype, width, height, channels, insert_token_pos, data)?;
            Ok(TrackedVisionSpan { span_id: 0, handle })
        }
    }

    pub(crate) fn release_vision_spans(&mut self, spans: &mut Vec<(u32, TrackedVisionSpan)>) {
        if let Some(coord) = self.coordinator.as_mut() {
            for (_, span) in spans.drain(..) {
                if span.span_id != 0 {
                    coord.vision_span_free(span.span_id);
                }
                drop(span.handle);
            }
        } else {
            spans.clear();
        }
    }

    pub(crate) fn shutdown_cluster(&mut self) {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.shutdown();
        }
    }

    pub(crate) fn take_coordinator(&mut self) -> Option<CoordinatorCluster> {
        self.coordinator.take()
    }
}

impl KvSlotExecutor for CoreCluster {
    #[inline]
    fn slot_alloc(&mut self) -> Result<u32, AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_alloc(&mut self.core)
        } else {
            self.core.slot_alloc()
        }
    }

    #[inline]
    fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        CoreCluster::slot_free(self, slot_id)
    }

    #[inline]
    fn slot_clone_cow(&mut self, src_slot_id: u32, prefix_tokens: u32) -> Result<u32, AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_clone_cow(&mut self.core, src_slot_id, prefix_tokens)
        } else {
            self.core.slot_clone_cow(src_slot_id, prefix_tokens)
        }
    }

    #[inline]
    fn slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_spill(&mut self.core, slot_id)
        } else {
            self.core.slot_spill(slot_id)
        }
    }

    #[inline]
    fn slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_restore(&mut self.core, slot_id)
        } else {
            self.core.slot_restore(slot_id)
        }
    }

    #[inline]
    fn drafter_desc(&self) -> Option<&SfDrafterDesc> {
        CoreCluster::drafter_desc(self)
    }

    #[inline]
    fn draft_clone_slot(
        &mut self,
        src_slot_id: u32,
        dst_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Ok(());
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_clone_slot(drafter, src_slot_id, dst_slot_id, prefix_tokens)
        } else {
            drafter.clone_slot(src_slot_id, dst_slot_id, prefix_tokens)
        }
    }

    #[inline]
    fn draft_reset_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        CoreCluster::draft_reset_slot(self, slot_id)
    }
}
