//! Headless lockstep follower runner for ranks `1..world_size-1`.
//!
//! Connects to Rank 0's control-plane rendezvous, initializes its local `CoreHandle`
//! (and optional `DrafterHandle`) with its exact `SfTopologyConfig`, and executes
//! broadcasted slot, step, drafter, vision, and reload commands until clean shutdown.

use crate::api::{DrafterLoadConfig, EngineError};
use crate::dist_follower_ops::{
    FollowerScratch, handle_draft_propose_cmd, handle_step_cmd, proto_err, send_abi_err, send_ack,
    send_unit_result,
};
use crate::dist_proto::{
    Decoder, FLAG_REQUIRE_ACK, OP_ACK, OP_COMMIT_AND_ABSORB, OP_DRAFT_ABSORB, OP_DRAFT_CLONE_SLOT,
    OP_DRAFT_PROPOSE, OP_DRAFT_RESET_SLOT, OP_DRAFT_RESTORE, OP_DRAFT_SPILL, OP_HELLO, OP_RELOAD,
    OP_SHUTDOWN, OP_SLOT_ALLOC, OP_SLOT_CLONE_COW, OP_SLOT_COMMIT_BATCH, OP_SLOT_FREE,
    OP_SLOT_RESET, OP_SLOT_RESTORE, OP_SLOT_ROLLBACK, OP_SLOT_SNAPSHOT, OP_SLOT_SPILL, OP_STEP,
    OP_VISION_ENCODE, OP_VISION_SPAN_FREE, OP_WELCOME, PROTO_MAGIC, PROTO_VERSION, begin_frame,
    encode_ready_frame, encode_status_frame, finish_frame, put_bytes_u32_len, put_u32,
    read_frame_into, write_frame,
};
use crate::dist_rendezvous::{DEFAULT_RENDEZVOUS_TIMEOUT, WELCOME_FLAG_SKIP_WARMUP};
use crate::engine_reload::run_post_load_warmup;
use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, DrafterHandle, SF_ERR_INTERNAL, SF_OK,
    VisionSpanHandle, WeightLoadConfig,
};
use std::collections::HashMap;
use std::net::TcpStream;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// Configuration for running a headless multi-rank follower (`global_rank >= 1`).
#[derive(Clone)]
pub struct FollowerConfig {
    pub library: Arc<CoreLibrary>,
    pub create_cfg: CoreCreateConfig,
    pub weight_cfg: WeightLoadConfig,
    pub drafter_cfg: Option<DrafterLoadConfig>,
    pub rendezvous_addr: String,
    pub rendezvous_token: Option<String>,
    pub connect_timeout: Duration,
    pub enable_warmup: bool,
}

impl FollowerConfig {
    /// Construct a follower configuration with the default 60s rendezvous connect timeout.
    #[must_use]
    pub fn new(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        rendezvous_addr: String,
    ) -> Self {
        Self {
            library,
            create_cfg,
            weight_cfg,
            drafter_cfg: None,
            rendezvous_addr,
            rendezvous_token: None,
            connect_timeout: DEFAULT_RENDEZVOUS_TIMEOUT,
            enable_warmup: true,
        }
    }

    /// Attach a shared rendezvous authentication token sent in the `Hello` handshake.
    #[must_use]
    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.rendezvous_token = token.filter(|t| !t.is_empty());
        self
    }
}

/// Run a headless multi-rank follower synchronously on the calling thread until Rank 0 shuts down.
pub fn run_follower(mut cfg: FollowerConfig) -> Result<(), EngineError> {
    cfg.create_cfg.validate()?;
    cfg.weight_cfg.validate()?;
    let topo = cfg.create_cfg.topology.as_ref().ok_or_else(|| {
        EngineError::InvalidRequest("follower requires create_cfg.topology".to_string())
    })?;
    if !topo.is_distributed() || topo.global_rank == 0 {
        return Err(EngineError::InvalidRequest(format!(
            "follower requires world_size > 1 and global_rank >= 1 (got rank {}/{})",
            topo.global_rank, topo.world_size
        )));
    }
    let global_rank = topo.global_rank;

    let mut stream = connect_with_retry(&cfg.rendezvous_addr, cfg.connect_timeout)?;
    let _ = stream.set_nodelay(true);

    // 1. Send Hello with rank coordinates.
    let mut scratch = FollowerScratch::new(cfg.create_cfg.max_batch_slots.max(16) as usize, 16);
    begin_frame(&mut scratch.tx_buf, OP_HELLO, 0);
    scratch.tx_buf.extend_from_slice(&PROTO_MAGIC);
    put_u32(&mut scratch.tx_buf, PROTO_VERSION);
    put_u32(&mut scratch.tx_buf, topo.tp_size);
    put_u32(&mut scratch.tx_buf, topo.pp_size);
    put_u32(&mut scratch.tx_buf, topo.ep_size);
    put_u32(&mut scratch.tx_buf, topo.world_size);
    put_u32(&mut scratch.tx_buf, topo.global_rank);
    put_u32(&mut scratch.tx_buf, topo.tp_rank);
    put_u32(&mut scratch.tx_buf, topo.pp_rank);
    put_u32(&mut scratch.tx_buf, topo.ep_rank);
    put_bytes_u32_len(
        &mut scratch.tx_buf,
        cfg.rendezvous_token.as_deref().unwrap_or("").as_bytes(),
    );
    finish_frame(&mut scratch.tx_buf);
    write_frame(&mut stream, &scratch.tx_buf).map_err(|e| {
        EngineError::Execution(format!("follower failed to send Hello to coordinator: {e}"))
    })?;

    // 2. Receive Welcome (triggers concurrent core creation + warmup across all ranks).
    let (op, welcome_flags) = read_frame_into(&mut stream, &mut scratch.rx_buf)
        .map_err(|e| EngineError::Execution(format!("follower failed to read Welcome: {e}")))?;
    if op != OP_WELCOME {
        return Err(EngineError::Execution(format!(
            "expected Welcome (0x{OP_WELCOME:02x}), got 0x{op:02x}"
        )));
    }
    let effective_warmup = cfg.enable_warmup && (welcome_flags & WELCOME_FLAG_SKIP_WARMUP) == 0;
    let (welcome_status, welcome_has_drafter, welcome_slots, welcome_seq) = {
        let mut dec = Decoder::new(&scratch.rx_buf);
        let st = dec.read_i32().map_err(proto_err)?;
        let hd = dec.read_u8().map_err(proto_err)? != 0;
        let ms = dec.read_u32().map_err(proto_err)?;
        let ml = dec.read_u32().map_err(proto_err)?;
        (st, hd, ms, ml)
    };
    if welcome_status != SF_OK {
        return Err(EngineError::Execution(format!(
            "coordinator rejected follower Hello (status {welcome_status})"
        )));
    }
    if welcome_has_drafter && cfg.drafter_cfg.is_none() {
        let err = EngineError::InvalidRequest(
            "coordinator requires an external drafter but follower was started without drafter_cfg"
                .to_string(),
        );
        encode_ready_frame(
            &mut scratch.tx_buf,
            SF_ERR_INTERNAL,
            &err.to_string(),
            0,
            0,
            false,
        );
        let _ = write_frame(&mut stream, &scratch.tx_buf);
        return Err(err);
    }
    if cfg.create_cfg.max_batch_slots == 0 && welcome_slots > 0 {
        cfg.create_cfg.max_batch_slots = welcome_slots;
    }
    if cfg.create_cfg.max_seq_len == 0 && welcome_seq > 0 {
        cfg.create_cfg.max_seq_len = welcome_seq;
    }

    // 3. Create core + load weights + optional drafter + warmup, then report Ready to Rank 0.
    let init_res = init_local_core(
        Arc::clone(&cfg.library),
        &cfg.create_cfg,
        &cfg.weight_cfg,
        cfg.drafter_cfg.as_ref(),
        effective_warmup,
    );
    let (mut core, mut drafter) = match init_res {
        Ok((c, d)) => {
            let desc = match c.describe() {
                Ok(desc) => desc,
                Err(err) => {
                    let e = EngineError::from(err);
                    encode_ready_frame(
                        &mut scratch.tx_buf,
                        engine_err_raw(&e),
                        &e.to_string(),
                        0,
                        0,
                        false,
                    );
                    let _ = write_frame(&mut stream, &scratch.tx_buf);
                    return Err(e);
                }
            };
            encode_ready_frame(
                &mut scratch.tx_buf,
                SF_OK,
                "",
                desc.max_batch_slots,
                desc.max_seq_len,
                d.is_some(),
            );
            write_frame(&mut stream, &scratch.tx_buf)
                .map_err(|e| EngineError::Execution(format!("failed to send Ready: {e}")))?;
            (c, d)
        }
        Err(err) => {
            let code = engine_err_raw(&err);
            encode_ready_frame(&mut scratch.tx_buf, code, &err.to_string(), 0, 0, false);
            let _ = write_frame(&mut stream, &scratch.tx_buf);
            return Err(err);
        }
    };

    if let Ok(desc) = core.describe() {
        scratch = FollowerScratch::new(
            desc.max_batch_slots.max(16) as usize,
            desc.max_draft_width.max(1) as usize,
        );
    }

    // 4. Lockstep command loop.
    let mut vision_spans: HashMap<u64, VisionSpanHandle> = HashMap::new();
    loop {
        let (opcode, flags) = match read_frame_into(&mut stream, &mut scratch.rx_buf) {
            Ok(h) => h,
            Err(err) => {
                return Err(EngineError::Execution(format!(
                    "follower rank {global_rank} lost coordinator connection: {err}"
                )));
            }
        };

        match opcode {
            OP_SHUTDOWN => {
                vision_spans.clear();
                drop(drafter);
                drop(core);
                return Ok(());
            }
            OP_SLOT_ALLOC => match core.slot_alloc() {
                Ok(id) => send_ack(&mut stream, &mut scratch.tx_buf, SF_OK, id, "")?,
                Err(e) => send_abi_err(&mut stream, &mut scratch.tx_buf, flags, &e)?,
            },
            OP_SLOT_FREE => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                send_unit_result(
                    &mut stream,
                    &mut scratch.tx_buf,
                    flags,
                    core.slot_free(slot_id),
                )?;
            }
            OP_SLOT_RESET => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                send_unit_result(
                    &mut stream,
                    &mut scratch.tx_buf,
                    flags,
                    core.slot_reset(slot_id),
                )?;
            }
            OP_SLOT_CLONE_COW => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let src = dec.read_u32().map_err(proto_err)?;
                let prefix = dec.read_u32().map_err(proto_err)?;
                match core.slot_clone_cow(src, prefix) {
                    Ok(dst) => send_ack(&mut stream, &mut scratch.tx_buf, SF_OK, dst, "")?,
                    Err(e) => send_abi_err(&mut stream, &mut scratch.tx_buf, flags, &e)?,
                }
            }
            OP_SLOT_SNAPSHOT => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                send_unit_result(
                    &mut stream,
                    &mut scratch.tx_buf,
                    flags,
                    core.slot_snapshot(slot_id),
                )?;
            }
            OP_SLOT_COMMIT_BATCH => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let n = dec.read_u32().map_err(proto_err)? as usize;
                scratch.slot_ids.resize(n, 0);
                scratch.accepted_counts.resize(n, 0);
                dec.read_u32_into(&mut scratch.slot_ids)
                    .map_err(proto_err)?;
                dec.read_u32_into(&mut scratch.accepted_counts)
                    .map_err(proto_err)?;
                let res = core.slot_commit_batch(&scratch.slot_ids, &scratch.accepted_counts);
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_SLOT_ROLLBACK => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                send_unit_result(
                    &mut stream,
                    &mut scratch.tx_buf,
                    flags,
                    core.slot_rollback(slot_id),
                )?;
            }
            OP_SLOT_SPILL => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                send_unit_result(
                    &mut stream,
                    &mut scratch.tx_buf,
                    flags,
                    core.slot_spill(slot_id),
                )?;
            }
            OP_SLOT_RESTORE => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                send_unit_result(
                    &mut stream,
                    &mut scratch.tx_buf,
                    flags,
                    core.slot_restore(slot_id),
                )?;
            }
            OP_STEP => {
                handle_step_cmd(&mut stream, &mut core, &vision_spans, flags, &mut scratch)?;
            }
            OP_COMMIT_AND_ABSORB => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let n = dec.read_u32().map_err(proto_err)? as usize;
                scratch.slot_ids.resize(n, 0);
                scratch.accepted_counts.resize(n, 0);
                dec.read_u32_into(&mut scratch.slot_ids)
                    .map_err(proto_err)?;
                dec.read_u32_into(&mut scratch.accepted_counts)
                    .map_err(proto_err)?;
                let res = core
                    .slot_commit_batch(&scratch.slot_ids, &scratch.accepted_counts)
                    .and_then(|()| match drafter.as_mut() {
                        Some(d) => d.absorb(&scratch.slot_ids, &scratch.accepted_counts),
                        None => Ok(()),
                    });
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_DRAFT_RESET_SLOT => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                let res = match drafter.as_mut() {
                    Some(d) => d.reset_slot(slot_id),
                    None => Ok(()),
                };
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_DRAFT_CLONE_SLOT => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let src = dec.read_u32().map_err(proto_err)?;
                let dst = dec.read_u32().map_err(proto_err)?;
                let prefix = dec.read_u32().map_err(proto_err)?;
                let res = match drafter.as_mut() {
                    Some(d) => d.clone_slot(src, dst, prefix),
                    None => Ok(()),
                };
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_DRAFT_ABSORB => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let n = dec.read_u32().map_err(proto_err)? as usize;
                scratch.slot_ids.resize(n, 0);
                scratch.accepted_counts.resize(n, 0);
                dec.read_u32_into(&mut scratch.slot_ids)
                    .map_err(proto_err)?;
                dec.read_u32_into(&mut scratch.accepted_counts)
                    .map_err(proto_err)?;
                let res = match drafter.as_mut() {
                    Some(d) => d.absorb(&scratch.slot_ids, &scratch.accepted_counts),
                    None => Ok(()),
                };
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_DRAFT_PROPOSE => {
                handle_draft_propose_cmd(&mut stream, drafter.as_mut(), flags, &mut scratch)?;
            }
            OP_DRAFT_SPILL => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                let res = match drafter.as_mut() {
                    Some(d) => d.spill_slot(slot_id),
                    None => Ok(()),
                };
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_DRAFT_RESTORE => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let slot_id = dec.read_u32().map_err(proto_err)?;
                let res = match drafter.as_mut() {
                    Some(d) => d.restore_slot(slot_id),
                    None => Ok(()),
                };
                send_unit_result(&mut stream, &mut scratch.tx_buf, flags, res)?;
            }
            OP_VISION_ENCODE => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let span_id = dec.read_u64().map_err(proto_err)?;
                let dtype = dec.read_u32().map_err(proto_err)?;
                let width = dec.read_u32().map_err(proto_err)?;
                let height = dec.read_u32().map_err(proto_err)?;
                let channels = dec.read_u32().map_err(proto_err)?;
                let insert_pos = dec.read_u32().map_err(proto_err)?;
                let data_len = dec.read_u32().map_err(proto_err)? as usize;
                let data = dec.read_exact_bytes(data_len).map_err(proto_err)?;
                match core.vision_encode(dtype, width, height, channels, insert_pos, data) {
                    Ok(handle) => {
                        vision_spans.insert(span_id, handle);
                        send_ack(&mut stream, &mut scratch.tx_buf, SF_OK, 0, "")?;
                    }
                    Err(e) => send_abi_err(&mut stream, &mut scratch.tx_buf, flags, &e)?,
                }
            }
            OP_VISION_SPAN_FREE => {
                let mut dec = Decoder::new(&scratch.rx_buf);
                let span_id = dec.read_u64().map_err(proto_err)?;
                vision_spans.remove(&span_id);
                if (flags & FLAG_REQUIRE_ACK) != 0 {
                    send_ack(&mut stream, &mut scratch.tx_buf, SF_OK, 0, "")?;
                }
            }
            OP_RELOAD => {
                let (next_model_dir, next_core_path) = {
                    let mut dec = Decoder::new(&scratch.rx_buf);
                    let has_dir = dec.read_u8().map_err(proto_err)? != 0;
                    let dir = if has_dir {
                        Some(dec.read_string_u32().map_err(proto_err)?)
                    } else {
                        None
                    };
                    let has_core = dec.read_u8().map_err(proto_err)? != 0;
                    let cp = if has_core {
                        Some(dec.read_string_u32().map_err(proto_err)?)
                    } else {
                        None
                    };
                    (dir, cp)
                };

                vision_spans.clear();
                drop(drafter);
                drop(core);

                if let Some(dir) = next_model_dir {
                    cfg.weight_cfg.model_dir = dir;
                }
                if let Some(cp) = next_core_path {
                    // SAFETY: Coordinator authorized reload with `--allow-reload`.
                    cfg.library =
                        unsafe { CoreLibrary::load_dynamic(&cp) }.map_err(EngineError::from)?;
                }
                match init_local_core(
                    Arc::clone(&cfg.library),
                    &cfg.create_cfg,
                    &cfg.weight_cfg,
                    cfg.drafter_cfg.as_ref(),
                    effective_warmup,
                ) {
                    Ok((c, d)) => {
                        core = c;
                        drafter = d;
                        send_ack(&mut stream, &mut scratch.tx_buf, SF_OK, 0, "")?;
                    }
                    Err(err) => {
                        let code = engine_err_raw(&err);
                        encode_status_frame(&mut scratch.tx_buf, OP_ACK, code, 0, &err.to_string());
                        let _ = write_frame(&mut stream, &scratch.tx_buf);
                        return Err(err);
                    }
                }
            }
            other => {
                return Err(EngineError::Execution(format!(
                    "follower received unknown opcode 0x{other:02x}"
                )));
            }
        }
    }
}

fn init_local_core(
    library: Arc<CoreLibrary>,
    create_cfg: &CoreCreateConfig,
    weight_cfg: &WeightLoadConfig,
    drafter_cfg: Option<&DrafterLoadConfig>,
    enable_warmup: bool,
) -> Result<(CoreHandle, Option<DrafterHandle>), EngineError> {
    let mut core = CoreHandle::create(library, create_cfg)?;
    core.load_weights(weight_cfg)?;
    let mut drafter = match drafter_cfg {
        Some(dcfg) => {
            Some(core.load_drafter(&dcfg.drafter_dir, dcfg.max_draft_width, dcfg.flags)?)
        }
        None => None,
    };
    run_post_load_warmup(&mut core, drafter.as_mut(), create_cfg, enable_warmup)?;
    Ok((core, drafter))
}

fn connect_with_retry(addr: &str, timeout: Duration) -> Result<TcpStream, EngineError> {
    let deadline = Instant::now() + timeout;
    let mut backoff = Duration::from_millis(10);
    loop {
        match TcpStream::connect(addr) {
            Ok(stream) => return Ok(stream),
            Err(err) => {
                if Instant::now() >= deadline {
                    return Err(EngineError::Execution(format!(
                        "timed out connecting to coordinator rendezvous `{addr}`: {err}"
                    )));
                }
                thread::sleep(backoff);
                backoff = (backoff * 2).min(Duration::from_millis(200));
            }
        }
    }
}

fn engine_err_raw(err: &EngineError) -> i32 {
    match err {
        EngineError::Abi(e) => e.status_code().map_or(SF_ERR_INTERNAL, |c| c.as_raw()),
        _ => SF_ERR_INTERNAL,
    }
}
