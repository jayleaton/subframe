//! Lockstep drafter and vision-encoder coordination extensions on `CoordinatorCluster`.

use crate::api::EngineError;
use crate::dist_coordinator::CoordinatorCluster;
use crate::dist_proto::{
    Decoder, FLAG_HAS_CONFIDENCES, FLAG_HAS_SLOT_SAMPLING, FLAG_REQUIRE_ACK, FLAG_RETURN_OUTPUT,
    OP_COMMIT_AND_ABSORB, OP_DRAFT_ABSORB, OP_DRAFT_CLONE_SLOT, OP_DRAFT_OUTPUT, OP_DRAFT_PROPOSE,
    OP_DRAFT_RESET_SLOT, OP_DRAFT_RESTORE, OP_DRAFT_SPILL, OP_RELOAD, OP_SHUTDOWN,
    OP_VISION_ENCODE, OP_VISION_SPAN_FREE, begin_frame, finish_frame, put_bytes_u32_len, put_f32,
    put_u8, put_u32, put_u32_slice, put_u64, read_frame_into, set_frame_flags, write_frame,
};
use rk_abi::{
    AbiError, CoreHandle, DrafterHandle, SF_OK, SfSlotSamplingParamsV1, VisionSpanHandle,
};

impl CoordinatorCluster {
    pub fn draft_reset_slot(
        &mut self,
        drafter: &mut DrafterHandle,
        slot_id: u32,
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_DRAFT_RESET_SLOT, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = drafter.reset_slot(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn draft_spill_slot(
        &mut self,
        drafter: &mut DrafterHandle,
        slot_id: u32,
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_DRAFT_SPILL, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = drafter.spill_slot(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn draft_restore_slot(
        &mut self,
        drafter: &mut DrafterHandle,
        slot_id: u32,
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_DRAFT_RESTORE, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = drafter.restore_slot(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn draft_clone_slot(
        &mut self,
        drafter: &mut DrafterHandle,
        src_slot_id: u32,
        dst_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_DRAFT_CLONE_SLOT, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, src_slot_id);
        put_u32(&mut self.tx_buf, dst_slot_id);
        put_u32(&mut self.tx_buf, prefix_tokens);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = drafter.clone_slot(src_slot_id, dst_slot_id, prefix_tokens);
        self.finish_ack_op(res, |_| None)
    }

    pub fn draft_absorb(
        &mut self,
        drafter: &mut DrafterHandle,
        slot_ids: &[u32],
        accepted_counts: &[u32],
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_DRAFT_ABSORB, 0);
        put_u32(&mut self.tx_buf, slot_ids.len() as u32);
        put_u32_slice(&mut self.tx_buf, slot_ids);
        put_u32_slice(&mut self.tx_buf, accepted_counts);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        if let Err(local_err) = drafter.absorb(slot_ids, accepted_counts) {
            let _ = self.poison(format!("local rank 0 draft_absorb failed: {local_err}"));
            return Err(local_err);
        }
        self.poll_followers_nonblocking(None)
    }

    /// Coalesced `slot_commit_batch` + `draft_absorb` in a single pipelined wire frame.
    pub fn slot_commit_and_absorb(
        &mut self,
        core: &mut CoreHandle,
        drafter: Option<&mut DrafterHandle>,
        slot_ids: &[u32],
        accepted_counts: &[u32],
    ) -> Result<(), AbiError> {
        let Some(drafter) = drafter else {
            return self.slot_commit_batch(core, slot_ids, accepted_counts);
        };
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_COMMIT_AND_ABSORB, 0);
        put_u32(&mut self.tx_buf, slot_ids.len() as u32);
        put_u32_slice(&mut self.tx_buf, slot_ids);
        put_u32_slice(&mut self.tx_buf, accepted_counts);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        if let Err(local_err) = core.slot_commit_batch(slot_ids, accepted_counts) {
            let _ = self.poison(format!(
                "local rank 0 slot_commit_batch failed: {local_err}"
            ));
            return Err(local_err);
        }
        if let Err(local_err) = drafter.absorb(slot_ids, accepted_counts) {
            let _ = self.poison(format!("local rank 0 draft_absorb failed: {local_err}"));
            return Err(local_err);
        }
        self.poll_followers_nonblocking(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_propose(
        &mut self,
        drafter: &mut DrafterHandle,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        anchor_tokens: &[u32],
        target_widths: &[u32],
        flags: u32,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        self.draft_propose_sampled(
            drafter,
            slot_ids,
            pos_offsets,
            anchor_tokens,
            target_widths,
            None,
            flags,
            out_draft_tokens,
            out_widths,
            out_confidences,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_propose_sampled(
        &mut self,
        drafter: &mut DrafterHandle,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        anchor_tokens: &[u32],
        target_widths: &[u32],
        slot_sampling: Option<&[SfSlotSamplingParamsV1]>,
        flags: u32,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        mut out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        let base_flags = if out_confidences.is_some() {
            FLAG_HAS_CONFIDENCES
        } else {
            0
        } | if slot_sampling.is_some() {
            FLAG_HAS_SLOT_SAMPLING
        } else {
            0
        };
        begin_frame(&mut self.tx_buf, OP_DRAFT_PROPOSE, base_flags);
        put_u32(&mut self.tx_buf, slot_ids.len() as u32);
        put_u32(&mut self.tx_buf, flags);
        put_u32(&mut self.tx_buf, out_draft_tokens.len() as u32);
        put_u32_slice(&mut self.tx_buf, slot_ids);
        put_u32_slice(&mut self.tx_buf, pos_offsets);
        put_u32_slice(&mut self.tx_buf, anchor_tokens);
        put_u32_slice(&mut self.tx_buf, target_widths);
        if let Some(params) = slot_sampling {
            for p in params {
                put_f32(&mut self.tx_buf, p.temperature);
                put_f32(&mut self.tx_buf, p.top_p);
                put_f32(&mut self.tx_buf, p.min_p);
                put_u32(&mut self.tx_buf, p.top_k);
                put_u64(&mut self.tx_buf, p.seed);
            }
        }
        finish_frame(&mut self.tx_buf);

        for i in 0..self.followers.len() {
            let f = if Some(i) == self.pp_output_idx {
                base_flags | FLAG_RETURN_OUTPUT
            } else {
                base_flags
            };
            set_frame_flags(&mut self.tx_buf, f);
            if let Err(err) = write_frame(&mut self.followers[i].stream, &self.tx_buf) {
                let rank = self.followers[i].global_rank;
                return Err(self.poison(format!(
                    "follower rank {rank} draft_propose write failed: {err}"
                )));
            }
        }

        let local_res = if let Some(params) = slot_sampling {
            drafter.propose_sampled(
                slot_ids,
                pos_offsets,
                anchor_tokens,
                target_widths,
                params,
                flags,
                out_draft_tokens,
                out_widths,
                out_confidences.as_deref_mut(),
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
                out_confidences.as_deref_mut(),
            )
        };
        if let Err(local_err) = local_res {
            if let Some(pp_idx) = self.pp_output_idx {
                let _ = read_frame_into(&mut self.followers[pp_idx].stream, &mut self.rx_buf);
            }
            let _ = self.poison(format!("local rank 0 draft_propose failed: {local_err}"));
            return Err(local_err);
        }

        if let Some(pp_idx) = self.pp_output_idx {
            self.recv_pp_draft_output(pp_idx, out_draft_tokens, out_widths, out_confidences)?;
            self.poll_followers_nonblocking(Some(pp_idx))?;
        } else {
            self.poll_followers_nonblocking(None)?;
        }
        Ok(())
    }

    fn recv_pp_draft_output(
        &mut self,
        pp_idx: usize,
        out_draft_tokens: &mut [u32],
        out_widths: &mut [u32],
        out_confidences: Option<&mut [f32]>,
    ) -> Result<(), AbiError> {
        let rank = self.followers[pp_idx].global_rank;
        let (op, _) = match read_frame_into(&mut self.followers[pp_idx].stream, &mut self.rx_buf) {
            Ok(h) => h,
            Err(err) => {
                return Err(self.poison(format!(
                    "terminal PP rank {rank} draft_propose read failed: {err}"
                )));
            }
        };
        if op != OP_DRAFT_OUTPUT {
            return Err(self.poison(format!(
                "terminal PP rank {rank} sent opcode 0x{op:02x} instead of DraftOutput"
            )));
        }
        let res = (|| -> Result<(), String> {
            let mut dec = Decoder::new(&self.rx_buf);
            let status = dec.read_i32().map_err(|e| e.to_string())?;
            if status != SF_OK {
                let msg = dec.read_string_u32().unwrap_or_default();
                return Err(format!(
                    "terminal PP rank {rank} draft_propose failed (status {status}): {msg}"
                ));
            }
            let n = dec.read_u32().map_err(|e| e.to_string())? as usize;
            let total = dec.read_u32().map_err(|e| e.to_string())? as usize;
            let has_conf = dec.read_u8().map_err(|e| e.to_string())? != 0;
            if out_widths.len() < n || out_draft_tokens.len() < total {
                return Err("draft output buffer too small for terminal PP output".to_string());
            }
            dec.read_u32_into(&mut out_widths[..n])
                .map_err(|e| e.to_string())?;
            dec.read_u32_into(&mut out_draft_tokens[..total])
                .map_err(|e| e.to_string())?;
            if has_conf && let Some(confs) = out_confidences {
                if confs.len() < total {
                    return Err("draft confidences buffer too small".to_string());
                }
                dec.read_f32_into(&mut confs[..total])
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        })();
        if let Err(msg) = res {
            return Err(self.poison(msg));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_encode(
        &mut self,
        core: &mut CoreHandle,
        dtype: u32,
        width: u32,
        height: u32,
        channels: u32,
        insert_token_pos: u32,
        data: &[u8],
    ) -> Result<(u64, VisionSpanHandle), AbiError> {
        self.check_healthy()?;
        let span_id = self.next_vision_span_id;
        self.next_vision_span_id = self.next_vision_span_id.wrapping_add(1).max(1);
        begin_frame(&mut self.tx_buf, OP_VISION_ENCODE, FLAG_REQUIRE_ACK);
        put_u64(&mut self.tx_buf, span_id);
        put_u32(&mut self.tx_buf, dtype);
        put_u32(&mut self.tx_buf, width);
        put_u32(&mut self.tx_buf, height);
        put_u32(&mut self.tx_buf, channels);
        put_u32(&mut self.tx_buf, insert_token_pos);
        put_bytes_u32_len(&mut self.tx_buf, data);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.vision_encode(dtype, width, height, channels, insert_token_pos, data);
        let handle = self.finish_ack_op(res, |_| None)?;
        Ok((span_id, handle))
    }

    pub fn vision_span_free(&mut self, span_id: u64) {
        if self.poisoned.is_some() {
            return;
        }
        begin_frame(&mut self.tx_buf, OP_VISION_SPAN_FREE, 0);
        put_u64(&mut self.tx_buf, span_id);
        finish_frame(&mut self.tx_buf);
        let _ = self.broadcast_tx();
    }

    /// Broadcast `Reload` to followers BEFORE Rank 0 drops/reloads its own core so multi-rank
    /// reload proceeds concurrently without collective deadlock.
    pub fn broadcast_reload_start(
        &mut self,
        model_dir: Option<&str>,
        core_path: Option<&str>,
    ) -> Result<(), EngineError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_RELOAD, FLAG_REQUIRE_ACK);
        match model_dir {
            Some(dir) => {
                put_u8(&mut self.tx_buf, 1);
                put_bytes_u32_len(&mut self.tx_buf, dir.as_bytes());
            }
            None => put_u8(&mut self.tx_buf, 0),
        }
        match core_path {
            Some(path) => {
                put_u8(&mut self.tx_buf, 1);
                put_bytes_u32_len(&mut self.tx_buf, path.as_bytes());
            }
            None => put_u8(&mut self.tx_buf, 0),
        }
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx().map_err(EngineError::from)
    }

    /// Wait for every follower to acknowledge `Reload` completion.
    pub fn wait_reload_ready(&mut self) -> Result<(), EngineError> {
        self.recv_all_acks(None).map_err(EngineError::from)
    }

    /// Broadcast `Shutdown` cleanly to all followers (best-effort; never panics).
    pub fn shutdown(&mut self) {
        begin_frame(&mut self.tx_buf, OP_SHUTDOWN, 0);
        finish_frame(&mut self.tx_buf);
        for peer in &mut self.followers {
            let _ = write_frame(&mut peer.stream, &self.tx_buf);
        }
        self.followers.clear();
    }
}
