//! Rank 0 lockstep coordinator: pipelined binary command broadcast, TP-only zero-RTT
//! error polling, PP terminal-stage output collection, and cluster lifecycle control.

use crate::dist_proto::{
    Decoder, FLAG_HAS_SLOT_SAMPLING, FLAG_REQUIRE_ACK, FLAG_RETURN_OUTPUT, OP_ACK, OP_ASYNC_ERROR,
    OP_SLOT_ALLOC, OP_SLOT_CLONE_COW, OP_SLOT_COMMIT_BATCH, OP_SLOT_FREE, OP_SLOT_RESET,
    OP_SLOT_RESTORE, OP_SLOT_ROLLBACK, OP_SLOT_SNAPSHOT, OP_SLOT_SPILL, OP_STEP, OP_STEP_OUTPUT,
    begin_frame, decode_status_payload, finish_frame, poll_unsolicited_frame, put_f32, put_u32,
    put_u32_slice, put_u64, put_u64_slice, read_frame_into, set_frame_flags, write_frame,
};
use crate::dist_rendezvous::{DEFAULT_CONTROL_IO_TIMEOUT, FollowerPeer, INITIAL_BUF_CAP};
use rk_abi::{
    AbiError, CoreHandle, SF_OK, SF_STEP_DECODE, SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_PREFILL,
    SF_STEP_VERIFY_REPLAY, SfSlotSamplingParamsV1, StatusCode, StepInputView, StepOutputView,
    StepTelemetryView, TopologyConfig,
};
use std::time::Duration;

/// Active Rank 0 control-plane coordinator connected to all `world_size - 1` followers.
pub struct CoordinatorCluster {
    pub(crate) topology: TopologyConfig,
    pub(crate) followers: Vec<FollowerPeer>,
    pub(crate) pp_output_idx: Option<usize>,
    pub(crate) tx_buf: Vec<u8>,
    pub(crate) rx_buf: Vec<u8>,
    pub(crate) next_vision_span_id: u64,
    pub(crate) poisoned: Option<String>,
    pub(crate) io_timeout: Duration,
}

impl CoordinatorCluster {
    pub(crate) fn from_ready(
        topology: TopologyConfig,
        followers: Vec<FollowerPeer>,
        pp_output_idx: Option<usize>,
        rx_buf: Vec<u8>,
    ) -> Self {
        Self {
            topology,
            followers,
            pp_output_idx,
            tx_buf: Vec::with_capacity(INITIAL_BUF_CAP),
            rx_buf,
            next_vision_span_id: 1,
            poisoned: None,
            io_timeout: DEFAULT_CONTROL_IO_TIMEOUT,
        }
    }

    #[must_use]
    pub const fn topology(&self) -> &TopologyConfig {
        &self.topology
    }

    #[inline]
    #[must_use]
    pub(crate) fn poisoned_reason(&self) -> Option<&str> {
        self.poisoned.as_deref()
    }

    #[inline]
    pub(crate) fn check_healthy(&self) -> Result<(), AbiError> {
        if let Some(reason) = &self.poisoned {
            return Err(AbiError::Status {
                code: StatusCode::Backend,
                message: reason.clone(),
            });
        }
        Ok(())
    }

    pub(crate) fn poison(&mut self, msg: String) -> AbiError {
        self.poisoned = Some(msg.clone());
        AbiError::Status {
            code: StatusCode::Backend,
            message: msg,
        }
    }

    pub(crate) fn broadcast_tx(&mut self) -> Result<(), AbiError> {
        for i in 0..self.followers.len() {
            if let Err(err) = write_frame(&mut self.followers[i].stream, &self.tx_buf) {
                let rank = self.followers[i].global_rank;
                return Err(self.poison(format!(
                    "distributed follower rank {rank} write failed: {err}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn recv_all_acks(&mut self, expected_value: Option<u32>) -> Result<(), AbiError> {
        for i in 0..self.followers.len() {
            let rank = self.followers[i].global_rank;
            let (op, _) = match read_frame_into(&mut self.followers[i].stream, &mut self.rx_buf) {
                Ok(h) => h,
                Err(err) => {
                    return Err(self.poison(format!(
                        "distributed follower rank {rank} disconnected/timed out: {err}"
                    )));
                }
            };
            match op {
                OP_ACK | OP_ASYNC_ERROR => {
                    let (status, val, msg) = match decode_status_payload(&self.rx_buf) {
                        Ok(t) => t,
                        Err(err) => {
                            return Err(self.poison(format!(
                                "follower rank {rank} malformed status frame: {err}"
                            )));
                        }
                    };
                    if op == OP_ASYNC_ERROR || status != SF_OK {
                        return Err(self.poison(format!(
                            "follower rank {rank} failed (status {status}): {msg}"
                        )));
                    }
                    if let Some(exp) = expected_value
                        && val != exp
                    {
                        return Err(self.poison(format!(
                            "follower rank {rank} slot_id divergence: rank 0 got {exp}, rank {rank} got {val}"
                        )));
                    }
                }
                other => {
                    return Err(self.poison(format!(
                        "follower rank {rank} sent unexpected opcode 0x{other:02x}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Zero-RTT non-blocking poll checking every follower (except `skip_idx`) for EOF or `AsyncError`.
    pub(crate) fn poll_followers_nonblocking(
        &mut self,
        skip_idx: Option<usize>,
    ) -> Result<(), AbiError> {
        let timeout = self.io_timeout;
        for i in 0..self.followers.len() {
            if Some(i) == skip_idx {
                continue;
            }
            let rank = self.followers[i].global_rank;
            match poll_unsolicited_frame(&mut self.followers[i].stream, &mut self.rx_buf, timeout) {
                Ok(None) => {}
                Ok(Some((OP_ASYNC_ERROR, _))) => {
                    let (status, _, msg) =
                        decode_status_payload(&self.rx_buf).unwrap_or((-12, 0, String::new()));
                    return Err(self.poison(format!(
                        "follower rank {rank} execution error (status {status}): {msg}"
                    )));
                }
                Ok(Some((op, _))) => {
                    return Err(self.poison(format!(
                        "follower rank {rank} sent unexpected unsolicited opcode 0x{op:02x}"
                    )));
                }
                Err(err) => {
                    return Err(self.poison(format!("follower rank {rank} lost connection: {err}")));
                }
            }
        }
        Ok(())
    }

    pub fn slot_alloc(&mut self, core: &mut CoreHandle) -> Result<u32, AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_ALLOC, FLAG_REQUIRE_ACK);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_alloc();
        self.finish_ack_op(res, |&slot_id| Some(slot_id))
    }

    pub(crate) fn finish_ack_op<T>(
        &mut self,
        local_res: Result<T, AbiError>,
        expected_val: impl FnOnce(&T) -> Option<u32>,
    ) -> Result<T, AbiError> {
        match local_res {
            Ok(val) => {
                self.recv_all_acks(expected_val(&val))?;
                Ok(val)
            }
            Err(local_err) => {
                let _ = self.drain_expected_error_acks(local_err.status_code());
                Err(local_err)
            }
        }
    }

    fn drain_expected_error_acks(&mut self, expected_code: Option<StatusCode>) -> Result<(), ()> {
        let exp_raw = expected_code.map(StatusCode::as_raw);
        for i in 0..self.followers.len() {
            let rank = self.followers[i].global_rank;
            match read_frame_into(&mut self.followers[i].stream, &mut self.rx_buf) {
                Ok((OP_ACK, _)) => {
                    if let Ok((status, _, msg)) = decode_status_payload(&self.rx_buf)
                        && Some(status) != exp_raw
                    {
                        self.poisoned = Some(format!(
                            "follower rank {rank} diverged on error ACK (status {status}): {msg}"
                        ));
                        return Err(());
                    }
                }
                _ => {
                    self.poisoned = Some(format!("follower rank {rank} lost sync after error"));
                    return Err(());
                }
            }
        }
        Ok(())
    }

    pub fn slot_free(&mut self, core: &mut CoreHandle, slot_id: u32) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_FREE, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_free(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn slot_reset(&mut self, core: &mut CoreHandle, slot_id: u32) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_RESET, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_reset(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn slot_clone_cow(
        &mut self,
        core: &mut CoreHandle,
        src_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<u32, AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_CLONE_COW, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, src_slot_id);
        put_u32(&mut self.tx_buf, prefix_tokens);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_clone_cow(src_slot_id, prefix_tokens);
        self.finish_ack_op(res, |&dst| Some(dst))
    }

    pub fn slot_snapshot(&mut self, core: &mut CoreHandle, slot_id: u32) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_SNAPSHOT, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_snapshot(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    /// Hot-path batched commit: pipelined broadcast before local commit, zero RTT wait.
    pub fn slot_commit_batch(
        &mut self,
        core: &mut CoreHandle,
        slot_ids: &[u32],
        accepted_tokens: &[u32],
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_COMMIT_BATCH, 0);
        put_u32(&mut self.tx_buf, slot_ids.len() as u32);
        put_u32_slice(&mut self.tx_buf, slot_ids);
        put_u32_slice(&mut self.tx_buf, accepted_tokens);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        if let Err(local_err) = core.slot_commit_batch(slot_ids, accepted_tokens) {
            let _ = self.poison(format!(
                "local rank 0 slot_commit_batch failed: {local_err}"
            ));
            return Err(local_err);
        }
        self.poll_followers_nonblocking(None)
    }

    pub fn slot_rollback(&mut self, core: &mut CoreHandle, slot_id: u32) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_ROLLBACK, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_rollback(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn slot_spill(&mut self, core: &mut CoreHandle, slot_id: u32) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_SPILL, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_spill(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    pub fn slot_restore(&mut self, core: &mut CoreHandle, slot_id: u32) -> Result<(), AbiError> {
        self.check_healthy()?;
        begin_frame(&mut self.tx_buf, OP_SLOT_RESTORE, FLAG_REQUIRE_ACK);
        put_u32(&mut self.tx_buf, slot_id);
        finish_frame(&mut self.tx_buf);
        self.broadcast_tx()?;
        let res = core.slot_restore(slot_id);
        self.finish_ack_op(res, |_| None)
    }

    /// Hot-path lockstep `step()`: broadcasts to all followers *before* executing Rank 0's local
    /// `core.step()`. For `pp_size == 1`, Rank 0 uses its own output directly with zero RTT wait;
    /// for `pp_size > 1`, Rank 0 overwrites `output` from the terminal PP stage (`pp_rank == pp_size - 1, tp_rank == 0`).
    pub fn step(
        &mut self,
        core: &mut CoreHandle,
        input: &StepInputView<'_>,
        vision_span_ids: Option<&[u64]>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        self.step_inner(core, input, None, vision_span_ids, output, telemetry)
    }

    pub fn step_sampled(
        &mut self,
        core: &mut CoreHandle,
        input: &StepInputView<'_>,
        slot_sampling: &[SfSlotSamplingParamsV1],
        vision_span_ids: Option<&[u64]>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        self.step_inner(
            core,
            input,
            Some(slot_sampling),
            vision_span_ids,
            output,
            telemetry,
        )
    }

    fn step_inner(
        &mut self,
        core: &mut CoreHandle,
        input: &StepInputView<'_>,
        slot_sampling: Option<&[SfSlotSamplingParamsV1]>,
        vision_span_ids: Option<&[u64]>,
        output: &mut StepOutputView<'_>,
        telemetry: Option<&mut StepTelemetryView<'_>>,
    ) -> Result<(), AbiError> {
        self.check_healthy()?;
        let out_tokens_cap = output.out_tokens.as_deref().map_or(0, <[u32]>::len) as u32;
        let v_ids = vision_span_ids.unwrap_or(&[]);

        begin_frame(&mut self.tx_buf, OP_STEP, 0);
        put_u32(&mut self.tx_buf, input.mode);
        put_u32(&mut self.tx_buf, input.flags);
        put_u32(&mut self.tx_buf, input.top_k);
        put_u32(&mut self.tx_buf, input.slot_ids.len() as u32);
        put_u32(&mut self.tx_buf, input.token_ids.len() as u32);
        put_u32(&mut self.tx_buf, out_tokens_cap);
        put_u32(&mut self.tx_buf, output.out_topk_rows_cap);
        put_u32(&mut self.tx_buf, v_ids.len() as u32);
        put_u32_slice(&mut self.tx_buf, input.slot_ids);
        put_u32_slice(&mut self.tx_buf, input.pos_offsets);
        put_u32_slice(&mut self.tx_buf, input.row_counts);
        put_u32_slice(&mut self.tx_buf, input.token_ids);
        if !v_ids.is_empty()
            && let Some(v_counts) = input.vision_span_counts
        {
            put_u32_slice(&mut self.tx_buf, v_counts);
            put_u64_slice(&mut self.tx_buf, v_ids);
        }
        let sampling_flag = if let Some(sampling) = slot_sampling {
            for s in sampling {
                put_f32(&mut self.tx_buf, s.temperature);
                put_f32(&mut self.tx_buf, s.top_p);
                put_f32(&mut self.tx_buf, s.min_p);
                put_u32(&mut self.tx_buf, s.top_k);
                put_u64(&mut self.tx_buf, s.seed);
            }
            FLAG_HAS_SLOT_SAMPLING
        } else {
            0
        };
        finish_frame(&mut self.tx_buf);

        // Pipelined dispatch BEFORE local `core.step()` so every rank executes concurrently.
        for i in 0..self.followers.len() {
            let flags = sampling_flag
                | if Some(i) == self.pp_output_idx {
                    FLAG_RETURN_OUTPUT
                } else {
                    0
                };
            set_frame_flags(&mut self.tx_buf, flags);
            if let Err(err) = write_frame(&mut self.followers[i].stream, &self.tx_buf) {
                let rank = self.followers[i].global_rank;
                return Err(self.poison(format!(
                    "distributed follower rank {rank} step dispatch failed: {err}"
                )));
            }
        }

        let local_res = match slot_sampling {
            Some(sampling) => core.step_sampled(input, sampling, output, telemetry),
            None => core.step(input, output, telemetry),
        };
        if let Err(local_err) = local_res {
            if let Some(pp_idx) = self.pp_output_idx {
                let _ = read_frame_into(&mut self.followers[pp_idx].stream, &mut self.rx_buf);
            }
            let _ = self.poison(format!("local rank 0 step failed: {local_err}"));
            return Err(local_err);
        }

        if let Some(pp_idx) = self.pp_output_idx {
            self.recv_pp_step_output(pp_idx, input, output)?;
            self.poll_followers_nonblocking(Some(pp_idx))?;
        } else {
            self.poll_followers_nonblocking(None)?;
        }
        Ok(())
    }

    fn recv_pp_step_output(
        &mut self,
        pp_idx: usize,
        input: &StepInputView<'_>,
        output: &mut StepOutputView<'_>,
    ) -> Result<(), AbiError> {
        let rank = self.followers[pp_idx].global_rank;
        let (op, _) = match read_frame_into(&mut self.followers[pp_idx].stream, &mut self.rx_buf) {
            Ok(h) => h,
            Err(err) => {
                return Err(self.poison(format!(
                    "terminal PP rank {rank} disconnected/timed out on step output: {err}"
                )));
            }
        };
        if op == OP_ASYNC_ERROR {
            let (status, _, msg) =
                decode_status_payload(&self.rx_buf).unwrap_or((-12, 0, String::new()));
            return Err(self.poison(format!(
                "terminal PP rank {rank} async error (status {status}): {msg}"
            )));
        }
        if op != OP_STEP_OUTPUT {
            return Err(self.poison(format!(
                "terminal PP rank {rank} sent opcode 0x{op:02x} instead of StepOutput"
            )));
        }

        let decode_res = (|| -> Result<(), String> {
            let mut dec = Decoder::new(&self.rx_buf);
            let status = dec.read_i32().map_err(|e| e.to_string())?;
            if status != SF_OK {
                let msg = dec.read_string_u32().unwrap_or_default();
                return Err(format!(
                    "terminal PP rank {rank} step failed (status {status}): {msg}"
                ));
            }
            let num_out_tokens = dec.read_u32().map_err(|e| e.to_string())? as usize;
            let num_accepted = dec.read_u32().map_err(|e| e.to_string())? as usize;
            let num_topk_rows = dec.read_u32().map_err(|e| e.to_string())? as usize;
            let top_k = dec.read_u32().map_err(|e| e.to_string())? as usize;

            if num_out_tokens > 0 {
                let dst = output
                    .out_tokens
                    .as_deref_mut()
                    .ok_or_else(|| "missing out_tokens buffer for PP output".to_string())?;
                if dst.len() < num_out_tokens {
                    return Err("out_tokens buffer smaller than terminal PP output".to_string());
                }
                dec.read_u32_into(&mut dst[..num_out_tokens])
                    .map_err(|e| e.to_string())?;
            }
            if num_accepted > 0 {
                let dst = output.out_accepted_counts.as_deref_mut().ok_or_else(|| {
                    "missing out_accepted_counts buffer for PP MTP output".to_string()
                })?;
                if dst.len() < num_accepted {
                    return Err("out_accepted_counts smaller than terminal PP output".to_string());
                }
                dec.read_u32_into(&mut dst[..num_accepted])
                    .map_err(|e| e.to_string())?;
            }
            if num_topk_rows > 0 && top_k > 0 {
                let total_k = num_topk_rows * top_k;
                let ids = output
                    .out_top_ids
                    .as_deref_mut()
                    .ok_or_else(|| "missing out_top_ids buffer for PP output".to_string())?;
                let logits = output
                    .out_top_logits
                    .as_deref_mut()
                    .ok_or_else(|| "missing out_top_logits buffer for PP output".to_string())?;
                let lse = output
                    .out_row_lse
                    .as_deref_mut()
                    .ok_or_else(|| "missing out_row_lse buffer for PP output".to_string())?;
                if ids.len() < total_k || logits.len() < total_k || lse.len() < num_topk_rows {
                    return Err("top-k output buffers smaller than terminal PP output".to_string());
                }
                dec.read_u32_into(&mut ids[..total_k])
                    .map_err(|e| e.to_string())?;
                dec.read_f32_into(&mut logits[..total_k])
                    .map_err(|e| e.to_string())?;
                dec.read_f32_into(&mut lse[..num_topk_rows])
                    .map_err(|e| e.to_string())?;
            }
            let expected_min = expected_min_pp_tokens(input);
            if num_out_tokens < expected_min {
                return Err(format!(
                    "terminal PP rank {rank} returned {num_out_tokens} tokens, expected >= {expected_min}"
                ));
            }
            Ok(())
        })();

        if let Err(msg) = decode_res {
            return Err(self.poison(msg));
        }
        Ok(())
    }
}

impl Drop for CoordinatorCluster {
    fn drop(&mut self) {
        if !self.followers.is_empty() {
            self.shutdown();
        }
    }
}

fn expected_min_pp_tokens(input: &StepInputView<'_>) -> usize {
    let n = input.slot_ids.len();
    if n == 0 {
        return 0;
    }
    match input.mode {
        SF_STEP_PREFILL => {
            if (input.flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0 {
                0
            } else {
                n
            }
        }
        SF_STEP_DECODE => n,
        SF_STEP_VERIFY_REPLAY => input.token_ids.len(),
        _ => 0,
    }
}
