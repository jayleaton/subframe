//! Unified zero-overhead execution facade pairing `CoreHandle`, optional `DrafterHandle`,
//! and optional multi-rank `CoordinatorCluster`.
//!
//! When `coordinator` is `None` (single-rank), every operation forwards directly inline to
//! `CoreHandle` / `DrafterHandle` with zero heap allocations and zero abstraction tax.
//! When `coordinator` is `Some(...)`, every slot lifecycle, step, drafter, and vision call
//! executes in lockstep across all `world_size` ranks.

use crate::dist_coordinator::CoordinatorCluster;
use rk_abi::{
    AbiError, CoreHandle, CoreMetadata, DrafterHandle, SfDrafterDesc, SfSlotSamplingParamsV1,
    SfSlotStats, StepInputView, StepOutputView, StepTelemetryView, VisionSpanHandle,
};
use rk_kv::KvSlotExecutor;

/// Tracked vision span pairing a local RAII handle with its cluster-wide span ID.
pub(crate) struct TrackedVisionSpan {
    pub(crate) span_id: u64,
    pub(crate) handle: VisionSpanHandle,
}

/// Engine-thread multi-rank coordinator + optional drafter + local core.
///
/// Field declaration order is load-bearing: Rust drops struct fields top-to-bottom, so
/// `coordinator` MUST drop first (broadcasting `OP_SHUTDOWN` to followers) before `drafter`
/// (`draft_destroy`) and `core` (`core_destroy`) tear down Rank 0's collectives.
pub(crate) struct CoreCluster {
    pub(crate) coordinator: Option<CoordinatorCluster>,
    pub(crate) drafter: Option<DrafterHandle>,
    pub(crate) core: CoreHandle,
}

impl CoreCluster {
    #[must_use]
    pub(crate) fn new(
        core: CoreHandle,
        drafter: Option<DrafterHandle>,
        coordinator: Option<CoordinatorCluster>,
    ) -> Self {
        Self {
            coordinator,
            drafter,
            core,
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
    pub(crate) fn slot_commit_and_absorb(
        &mut self,
        slot_ids: &[u32],
        accepted_tokens: &[u32],
    ) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.slot_commit_and_absorb(
                &mut self.core,
                self.drafter.as_mut(),
                slot_ids,
                accepted_tokens,
            )
        } else {
            self.core.slot_commit_batch(slot_ids, accepted_tokens)?;
            if let Some(drafter) = self.drafter.as_mut() {
                drafter.absorb(slot_ids, accepted_tokens)?;
            }
            Ok(())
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
    pub(crate) fn step_sampled(
        &mut self,
        input: &StepInputView<'_>,
        slot_sampling: &[SfSlotSamplingParamsV1],
        vision_span_ids: Option<&[u64]>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        if let Some(coord) = self.coordinator.as_mut() {
            coord.step_sampled(
                &mut self.core,
                input,
                slot_sampling,
                vision_span_ids,
                output,
                telemetry,
            )
        } else {
            self.core
                .step_sampled(input, slot_sampling, output, telemetry)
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
    #[inline]
    pub(crate) fn draft_propose_sampled(
        &mut self,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        anchor_tokens: &[u32],
        target_widths: &[u32],
        slot_sampling: &[SfSlotSamplingParamsV1],
        flags: u32,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Err(AbiError::Unsupported(
                "draft_propose_sampled without drafter",
            ));
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_propose_sampled(
                drafter,
                slot_ids,
                pos_offsets,
                anchor_tokens,
                target_widths,
                Some(slot_sampling),
                flags,
                out_draft_tokens,
                out_widths,
                out_confidences,
            )
        } else {
            drafter.propose_sampled(
                slot_ids,
                pos_offsets,
                anchor_tokens,
                target_widths,
                slot_sampling,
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

    #[inline]
    #[must_use]
    pub(crate) fn poisoned_reason(&self) -> Option<&str> {
        self.coordinator
            .as_ref()
            .and_then(CoordinatorCluster::poisoned_reason)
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

    #[inline]
    fn draft_spill_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Ok(());
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_spill_slot(drafter, slot_id)
        } else {
            drafter.spill_slot(slot_id)
        }
    }

    #[inline]
    fn draft_restore_slot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let Some(drafter) = self.drafter.as_mut() else {
            return Ok(());
        };
        if let Some(coord) = self.coordinator.as_mut() {
            coord.draft_restore_slot(drafter, slot_id)
        } else {
            drafter.restore_slot(slot_id)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist_follower::{FollowerConfig, run_follower};
    use crate::dist_rendezvous::CoordinatorRendezvous;
    use rk_abi::{
        CoreCreateConfig, CoreLibrary, SF_COMM_PCIE_P2P, SfCore, SfCoreVtableV1, TopologyConfig,
        WeightLoadConfig,
    };
    use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    static SHUTDOWN_RX: Mutex<Option<Receiver<()>>> = Mutex::new(None);
    static DESTROY_SAW_SHUTDOWN: Mutex<Option<bool>> = Mutex::new(None);

    unsafe extern "C" fn tracked_core_destroy(core: *mut SfCore) {
        let saw = SHUTDOWN_RX
            .lock()
            .unwrap()
            .take()
            .is_some_and(|rx| rx.recv_timeout(Duration::from_secs(2)).is_ok());
        *DESTROY_SAW_SHUTDOWN.lock().unwrap() = Some(saw);
        if let Some(destroy_fn) = rk_mock_core::vtable().core_destroy {
            // SAFETY: Delegates to mock core's original `core_destroy`.
            unsafe { destroy_fn(core) };
        }
    }

    #[test]
    fn core_cluster_drops_coordinator_before_core_and_recovers_slot_free_error() {
        let mock_lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap();
        let tracked_vtable: &'static SfCoreVtableV1 = Box::leak(Box::new(SfCoreVtableV1 {
            core_destroy: Some(tracked_core_destroy),
            ..*rk_mock_core::vtable()
        }));
        let tracked_lib = unsafe { CoreLibrary::from_static(tracked_vtable) }.unwrap();

        let topo =
            TopologyConfig::from_dims(2, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
                .unwrap();
        let rdv = CoordinatorRendezvous::bind(topo, Some("127.0.0.1:0"), Duration::from_secs(10))
            .unwrap();
        let addr = rdv.local_addr().to_string();
        let rdv_topo = rdv.topology().clone();
        let f_topo = rdv_topo.for_rank(1).unwrap();

        let (tx, rx): (SyncSender<()>, Receiver<()>) = sync_channel(1);
        *SHUTDOWN_RX.lock().unwrap() = Some(rx);
        *DESTROY_SAW_SHUTDOWN.lock().unwrap() = None;

        let follower = thread::spawn(move || {
            let res = run_follower(FollowerConfig::new(
                Arc::clone(&mock_lib),
                CoreCreateConfig {
                    device_index: 1,
                    max_batch_slots: 8,
                    max_seq_len: 128,
                    topology: Some(f_topo),
                    ..Default::default()
                },
                WeightLoadConfig {
                    model_dir: "mock/weights".to_string(),
                    ..Default::default()
                },
                addr,
            ));
            // Follower exits cleanly once OP_SHUTDOWN arrives from CoordinatorCluster::drop.
            let _ = tx.send(());
            res
        });

        let accepted = rdv.accept_all(false, 8, 128).unwrap();
        let mut core = CoreHandle::create(
            tracked_lib,
            &CoreCreateConfig {
                device_index: 0,
                max_batch_slots: 8,
                max_seq_len: 128,
                topology: Some(rdv_topo),
                ..Default::default()
            },
        )
        .unwrap();
        core.load_weights(&WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        })
        .unwrap();
        let coord = accepted.wait_all_ready().unwrap();
        let mut cluster = CoreCluster::new(core, None, Some(coord));

        // Verify Finding 1: invalid `slot_free` drains error ACKs without desyncing next call.
        assert!(cluster.slot_free(9999).is_err());
        let slot = cluster
            .slot_alloc()
            .expect("cluster stays healthy after slot_free error");
        cluster
            .slot_free(slot)
            .expect("subsequent valid slot_free succeeds");

        // Drop CoreCluster directly (without explicit shutdown): coordinator MUST broadcast
        // OP_SHUTDOWN and let the follower exit before Rank 0's core_destroy executes.
        drop(cluster);
        follower
            .join()
            .expect("follower join")
            .expect("follower ok");
        assert_eq!(
            *DESTROY_SAW_SHUTDOWN.lock().unwrap(),
            Some(true),
            "CoordinatorCluster::drop must broadcast OP_SHUTDOWN before CoreHandle::drop runs core_destroy"
        );
    }
}
