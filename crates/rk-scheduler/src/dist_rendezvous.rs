//! Rank 0 control-plane TCP rendezvous listener and follower startup barrier.

use crate::api::EngineError;
use crate::dist_coordinator::CoordinatorCluster;
use crate::dist_proto::{
    Decoder, HELLO_READ_TIMEOUT, MAX_HELLO_BYTES, OP_HELLO, OP_READY, OP_SHUTDOWN, OP_WELCOME,
    PROTO_MAGIC, PROTO_VERSION, begin_frame, ct_eq, decode_ready_payload, finish_frame, put_i32,
    put_u8, put_u32, read_frame_into, read_frame_into_bounded, write_frame,
};
use rk_abi::{SF_OK, TopologyConfig};
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const INITIAL_BUF_CAP: usize = 256 * 1024;
/// `OP_WELCOME` header flag bit instructing followers to skip `subframe.warmup.v1` in lockstep.
pub(crate) const WELCOME_FLAG_SKIP_WARMUP: u8 = 1 << 0;

pub(crate) struct FollowerPeer {
    pub(crate) global_rank: u32,
    pub(crate) stream: TcpStream,
}

/// Bound TCP rendezvous listener on Rank 0 waiting for follower ranks `1..world_size-1`.
pub struct CoordinatorRendezvous {
    listener: TcpListener,
    local_addr: SocketAddr,
    topology: TopologyConfig,
    accept_timeout: Duration,
    auth_token: Option<String>,
}

impl CoordinatorRendezvous {
    /// Bind the Rank 0 control-plane rendezvous listener for a multi-rank topology.
    pub fn bind(
        mut topology: TopologyConfig,
        bind_addr_override: Option<&str>,
        accept_timeout: Duration,
    ) -> Result<Self, EngineError> {
        topology.validate()?;
        if !topology.is_distributed() {
            return Err(EngineError::InvalidRequest(
                "CoordinatorRendezvous requires world_size > 1".to_string(),
            ));
        }
        if !topology.is_coordinator() {
            return Err(EngineError::InvalidRequest(format!(
                "coordinator must run with global_rank 0, got {}",
                topology.global_rank
            )));
        }

        let bind_str = match bind_addr_override {
            Some(addr) => addr.to_string(),
            None => {
                let host = topology
                    .rendezvous_addr
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("127.0.0.1");
                format!("{host}:{}", topology.rendezvous_port)
            }
        };
        let listener = TcpListener::bind(&bind_str).map_err(|err| {
            EngineError::Execution(format!(
                "failed to bind control-plane rendezvous on `{bind_str}`: {err}"
            ))
        })?;
        let local_addr = listener.local_addr().map_err(|err| {
            EngineError::Execution(format!("failed to query rendezvous local_addr: {err}"))
        })?;

        if topology.rendezvous_addr.is_none() {
            topology.rendezvous_addr = Some(local_addr.ip().to_string());
        }
        if topology.rendezvous_port == 0 {
            topology.rendezvous_port = u32::from(local_addr.port());
        }

        Ok(Self {
            listener,
            local_addr,
            topology,
            accept_timeout,
            auth_token: None,
        })
    }

    /// Require followers to present `token` in their `Hello` handshake.
    #[must_use]
    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.auth_token = token.filter(|t| !t.is_empty());
        self
    }

    /// Actual bound socket address (useful when binding with port `0` for auto-spawn).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Resolved Rank 0 topology (with concrete `rendezvous_addr` and `rendezvous_port`).
    #[must_use]
    pub const fn topology(&self) -> &TopologyConfig {
        &self.topology
    }

    /// Accept all `world_size - 1` followers, validate their rank coordinates, and broadcast
    /// `Welcome` (with `WELCOME_FLAG_SKIP_WARMUP` set) so followers begin `core_create` +
    /// `core_load_weights` concurrently with Rank 0 without executing a collective
    /// `subframe.warmup.v1`.
    ///
    /// Callers that execute `core_warmup()` on Rank 0 in lockstep with followers (such as
    /// `EngineHandle::spawn_distributed`) opt in via [`Self::accept_all_with_warmup`].
    pub fn accept_all(
        self,
        has_drafter: bool,
        max_batch_slots: u32,
        max_seq_len: u32,
    ) -> Result<AcceptedFollowers, EngineError> {
        self.accept_all_with_warmup(has_drafter, max_batch_slots, max_seq_len, false)
    }

    /// Accept all `world_size - 1` followers with explicit lockstep `subframe.warmup.v1` control.
    pub fn accept_all_with_warmup(
        self,
        has_drafter: bool,
        max_batch_slots: u32,
        max_seq_len: u32,
        enable_warmup: bool,
    ) -> Result<AcceptedFollowers, EngineError> {
        let expected = (self.topology.world_size - 1) as usize;
        let mut slots: Vec<Option<TcpStream>> = (0..expected).map(|_| None).collect();
        let mut connected = 0usize;
        let mut rx_buf = Vec::with_capacity(256);

        self.listener.set_nonblocking(true).map_err(|err| {
            EngineError::Execution(format!("rendezvous set_nonblocking failed: {err}"))
        })?;
        let deadline = Instant::now() + self.accept_timeout;

        while connected < expected {
            if Instant::now() >= deadline {
                let missing: Vec<u32> = slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| s.is_none().then_some((i + 1) as u32))
                    .collect();
                return Err(EngineError::Execution(format!(
                    "timed out waiting for follower ranks {missing:?} on rendezvous {}",
                    self.local_addr
                )));
            }
            match self.listener.accept() {
                Ok((mut stream, peer_addr)) => {
                    if let Err(e) = stream.set_nonblocking(false) {
                        eprintln!(
                            "subframe rendezvous: rejecting {peer_addr} (set_nonblocking): {e}"
                        );
                        continue;
                    }
                    let _ = stream.set_nodelay(true);
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let hello_t = remaining
                        .min(HELLO_READ_TIMEOUT)
                        .max(Duration::from_millis(50));
                    let _ = stream.set_read_timeout(Some(hello_t));
                    let _ = stream.set_write_timeout(Some(hello_t));

                    let (op, _) = match read_frame_into_bounded(
                        &mut stream,
                        &mut rx_buf,
                        MAX_HELLO_BYTES,
                    ) {
                        Ok(hdr) => hdr,
                        Err(e) => {
                            eprintln!(
                                "subframe rendezvous: ignoring stray/malformed peer {peer_addr}: {e}"
                            );
                            continue;
                        }
                    };
                    if op != OP_HELLO {
                        eprintln!(
                            "subframe rendezvous: ignoring peer {peer_addr} sending opcode 0x{op:02x}"
                        );
                        continue;
                    }
                    let rank = match validate_hello(
                        &self.topology,
                        self.auth_token.as_deref(),
                        &rx_buf,
                        peer_addr,
                    ) {
                        Ok(rank) => rank,
                        Err(e) => {
                            eprintln!("subframe rendezvous: rejecting peer {peer_addr}: {e}");
                            continue;
                        }
                    };
                    let idx = (rank - 1) as usize;
                    if slots[idx].is_some() {
                        eprintln!(
                            "subframe rendezvous: ignoring duplicate rank {rank} from {peer_addr}"
                        );
                        continue;
                    }
                    slots[idx] = Some(stream);
                    connected += 1;
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    return Err(EngineError::Execution(format!(
                        "rendezvous accept error on {}: {err}",
                        self.local_addr
                    )));
                }
            }
        }

        let welcome_flags = if enable_warmup {
            0
        } else {
            WELCOME_FLAG_SKIP_WARMUP
        };
        let mut tx_buf = Vec::with_capacity(64);
        begin_frame(&mut tx_buf, OP_WELCOME, welcome_flags);
        put_i32(&mut tx_buf, SF_OK);
        put_u8(&mut tx_buf, u8::from(has_drafter));
        put_u32(&mut tx_buf, max_batch_slots);
        put_u32(&mut tx_buf, max_seq_len);
        finish_frame(&mut tx_buf);

        let mut followers = Vec::with_capacity(expected);
        for (idx, stream_opt) in slots.into_iter().enumerate() {
            let mut stream = stream_opt.expect("all follower slots filled");
            let global_rank = (idx + 1) as u32;
            write_frame(&mut stream, &tx_buf).map_err(|e| {
                EngineError::Execution(format!("failed to send Welcome to rank {global_rank}: {e}"))
            })?;
            followers.push(FollowerPeer {
                global_rank,
                stream,
            });
        }

        Ok(AcceptedFollowers {
            topology: self.topology,
            followers,
            ready_timeout: self.accept_timeout,
            expected_has_drafter: has_drafter,
            expected_max_batch_slots: max_batch_slots,
            expected_max_seq_len: max_seq_len,
        })
    }
}

/// Followers that have received `Welcome` and are loading their model cores in parallel with Rank 0.
pub struct AcceptedFollowers {
    topology: TopologyConfig,
    followers: Vec<FollowerPeer>,
    ready_timeout: Duration,
    expected_has_drafter: bool,
    expected_max_batch_slots: u32,
    expected_max_seq_len: u32,
}

impl AcceptedFollowers {
    /// Wait for every follower to send `Ready` after creating its core and loading weights,
    /// validating advertised capacities against the coordinator's `accept_all` limits.
    pub fn wait_all_ready(self) -> Result<CoordinatorCluster, EngineError> {
        let slots = self.expected_max_batch_slots;
        let seq = self.expected_max_seq_len;
        let drafter = self.expected_has_drafter;
        self.wait_all_ready_matching(slots, seq, drafter)
    }

    /// Wait for every follower to send `Ready`, validating each follower's effective
    /// `(max_batch_slots, max_seq_len, has_drafter)` against Rank 0's resolved core limits.
    ///
    /// Uses a single shared deadline across all followers and fails fast on the first
    /// startup error or capacity mismatch so sibling ranks are shut down immediately.
    pub fn wait_all_ready_matching(
        mut self,
        required_batch_slots: u32,
        required_seq_len: u32,
        require_drafter: bool,
    ) -> Result<CoordinatorCluster, EngineError> {
        let mut rx_buf = Vec::with_capacity(INITIAL_BUF_CAP);
        let deadline = Instant::now() + self.ready_timeout;
        let mut first_err: Option<String> = None;

        for peer in &mut self.followers {
            let remaining = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(50));
            let _ = peer.stream.set_read_timeout(Some(remaining));
            let _ = peer
                .stream
                .set_write_timeout(Some(DEFAULT_CONTROL_IO_TIMEOUT));
            match read_frame_into(&mut peer.stream, &mut rx_buf) {
                Ok((OP_READY, _)) => match decode_ready_payload(&rx_buf) {
                    Ok((SF_OK, _, f_slots, f_seq, f_drafter)) => {
                        if required_batch_slots > 0 && f_slots < required_batch_slots {
                            first_err = Some(format!(
                                "follower rank {} max_batch_slots ({f_slots}) < coordinator ({required_batch_slots})",
                                peer.global_rank
                            ));
                            break;
                        }
                        if required_seq_len > 0 && f_seq < required_seq_len {
                            first_err = Some(format!(
                                "follower rank {} max_seq_len ({f_seq}) < coordinator ({required_seq_len})",
                                peer.global_rank
                            ));
                            break;
                        }
                        if require_drafter && !f_drafter {
                            first_err = Some(format!(
                                "follower rank {} missing required external drafter",
                                peer.global_rank
                            ));
                            break;
                        }
                    }
                    Ok((status, msg, _, _, _)) => {
                        first_err = Some(format!(
                            "follower rank {} failed startup (status {status}): {msg}",
                            peer.global_rank
                        ));
                        break;
                    }
                    Err(e) => {
                        first_err = Some(format!(
                            "follower rank {} invalid Ready frame: {e}",
                            peer.global_rank
                        ));
                        break;
                    }
                },
                Ok((op, _)) => {
                    first_err = Some(format!(
                        "follower rank {} sent unexpected opcode 0x{op:02x} while awaiting Ready",
                        peer.global_rank
                    ));
                    break;
                }
                Err(e) => {
                    first_err = Some(format!(
                        "follower rank {} disconnected/timed out before Ready: {e}",
                        peer.global_rank
                    ));
                    break;
                }
            }
        }

        if let Some(msg) = first_err {
            send_shutdown_all(&mut self.followers);
            return Err(EngineError::Execution(msg));
        }

        for peer in &mut self.followers {
            let _ = peer
                .stream
                .set_read_timeout(Some(DEFAULT_CONTROL_IO_TIMEOUT));
        }

        let pp_output_idx = if self.topology.pp_size > 1 {
            let target_rank = self.topology.pp_output_global_rank();
            let idx = self
                .followers
                .iter()
                .position(|p| p.global_rank == target_rank)
                .ok_or_else(|| {
                    EngineError::Execution(format!(
                        "terminal PP output rank {target_rank} not present in followers"
                    ))
                })?;
            Some(idx)
        } else {
            None
        };

        Ok(CoordinatorCluster::from_ready(
            self.topology,
            self.followers,
            pp_output_idx,
            rx_buf,
        ))
    }

    /// Abort startup cleanly when Rank 0 fails local core creation/loading.
    pub fn abort_startup(mut self) {
        send_shutdown_all(&mut self.followers);
    }
}

fn send_shutdown_all(followers: &mut [FollowerPeer]) {
    let mut shut = Vec::with_capacity(16);
    begin_frame(&mut shut, OP_SHUTDOWN, 0);
    finish_frame(&mut shut);
    for peer in followers {
        let _ = write_frame(&mut peer.stream, &shut);
    }
}

fn validate_hello(
    expected: &TopologyConfig,
    expected_token: Option<&str>,
    payload: &[u8],
    peer_addr: SocketAddr,
) -> Result<u32, EngineError> {
    let mut dec = Decoder::new(payload);
    let magic = dec
        .read_exact_bytes(4)
        .map_err(|e| EngineError::Execution(format!("follower {peer_addr} Hello magic: {e}")))?;
    if magic != PROTO_MAGIC {
        return Err(EngineError::Execution(format!(
            "follower {peer_addr} bad protocol magic"
        )));
    }
    let version = dec
        .read_u32()
        .map_err(|e| EngineError::Execution(format!("follower {peer_addr} Hello version: {e}")))?;
    if version != PROTO_VERSION {
        return Err(EngineError::Execution(format!(
            "follower {peer_addr} protocol version {version} != {PROTO_VERSION}"
        )));
    }
    let tp_size = dec.read_u32().map_err(io_err)?;
    let pp_size = dec.read_u32().map_err(io_err)?;
    let ep_size = dec.read_u32().map_err(io_err)?;
    let world_size = dec.read_u32().map_err(io_err)?;
    let global_rank = dec.read_u32().map_err(io_err)?;
    let tp_rank = dec.read_u32().map_err(io_err)?;
    let pp_rank = dec.read_u32().map_err(io_err)?;
    let ep_rank = dec.read_u32().map_err(io_err)?;
    let token_len = dec.read_u32().map_err(io_err)? as usize;
    let token = dec.read_exact_bytes(token_len).map_err(io_err)?;

    if let Some(req_tok) = expected_token
        && !ct_eq(token, req_tok.as_bytes())
    {
        return Err(EngineError::Execution(format!(
            "follower {peer_addr} rendezvous authentication failed"
        )));
    }

    if tp_size != expected.tp_size
        || pp_size != expected.pp_size
        || ep_size != expected.ep_size
        || world_size != expected.world_size
    {
        return Err(EngineError::Execution(format!(
            "follower {peer_addr} topology mismatch: got (tp={tp_size}, pp={pp_size}, ep={ep_size}, world={world_size}), expected (tp={}, pp={}, ep={}, world={})",
            expected.tp_size, expected.pp_size, expected.ep_size, expected.world_size
        )));
    }
    if global_rank == 0 || global_rank >= world_size {
        return Err(EngineError::Execution(format!(
            "follower {peer_addr} invalid global_rank {global_rank} for world_size {world_size}"
        )));
    }
    let expected_rank = expected.for_rank(global_rank)?;
    if tp_rank != expected_rank.tp_rank
        || pp_rank != expected_rank.pp_rank
        || ep_rank != expected_rank.ep_rank
    {
        return Err(EngineError::Execution(format!(
            "follower rank {global_rank} coordinates ({tp_rank},{pp_rank},{ep_rank}) do not match canonical ({},{},{})",
            expected_rank.tp_rank, expected_rank.pp_rank, expected_rank.ep_rank
        )));
    }
    Ok(global_rank)
}

fn io_err(err: std::io::Error) -> EngineError {
    EngineError::Execution(format!("malformed Hello frame: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist_proto::{
        OP_READY, OP_SHUTDOWN, encode_status_frame, put_bytes_u32_len, put_u32,
    };
    use rk_abi::{SF_COMM_PCIE_P2P, SF_ERR_INTERNAL};
    use std::net::TcpStream;

    fn send_hello_and_read_welcome(addr: &str, topo: &TopologyConfig) -> TcpStream {
        let mut s = TcpStream::connect(addr).expect("connect");
        let mut tx = Vec::with_capacity(64);
        begin_frame(&mut tx, OP_HELLO, 0);
        tx.extend_from_slice(&PROTO_MAGIC);
        put_u32(&mut tx, PROTO_VERSION);
        put_u32(&mut tx, topo.tp_size);
        put_u32(&mut tx, topo.pp_size);
        put_u32(&mut tx, topo.ep_size);
        put_u32(&mut tx, topo.world_size);
        put_u32(&mut tx, topo.global_rank);
        put_u32(&mut tx, topo.tp_rank);
        put_u32(&mut tx, topo.pp_rank);
        put_u32(&mut tx, topo.ep_rank);
        put_bytes_u32_len(&mut tx, b"");
        finish_frame(&mut tx);
        write_frame(&mut s, &tx).expect("write hello");
        let mut rx = Vec::new();
        let (op, _) = read_frame_into(&mut s, &mut rx).expect("read welcome");
        assert_eq!(op, OP_WELCOME);
        s
    }

    #[test]
    fn wait_all_ready_fails_fast_on_first_error_without_waiting_for_stalled_peers() {
        let topo =
            TopologyConfig::from_dims(3, 1, 1, 0, SF_COMM_PCIE_P2P, Some("127.0.0.1".into()), 0)
                .unwrap();
        let rdv =
            CoordinatorRendezvous::bind(topo, Some("127.0.0.1:0"), Duration::from_secs(5)).unwrap();
        let addr = rdv.local_addr().to_string();
        let rdv_topo = rdv.topology().clone();

        let (a1, t1) = (addr.clone(), rdv_topo.for_rank(1).unwrap());
        let h1 = thread::spawn(move || {
            let mut s = send_hello_and_read_welcome(&a1, &t1);
            let mut tx = Vec::new();
            encode_status_frame(&mut tx, OP_READY, SF_ERR_INTERNAL, 0, "rank1 init boom");
            write_frame(&mut s, &tx).expect("write error ready");
        });

        let (a2, t2) = (addr, rdv_topo.for_rank(2).unwrap());
        let h2 = thread::spawn(move || {
            let mut s = send_hello_and_read_welcome(&a2, &t2);
            // Simulate a sibling rank blocked in collective init: never sends Ready,
            // only unblocks when coordinator sends OP_SHUTDOWN.
            let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
            let mut rx = Vec::new();
            let (op, _) = read_frame_into(&mut s, &mut rx).expect("rank2 receives shutdown");
            assert_eq!(op, OP_SHUTDOWN);
        });

        let accepted = rdv.accept_all(false, 8, 256).expect("accept all");
        let t0 = Instant::now();
        let err = accepted
            .wait_all_ready()
            .err()
            .expect("must fail when rank 1 reports startup error");
        let elapsed = t0.elapsed();
        assert!(
            err.to_string().contains("rank1 init boom"),
            "unexpected error: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "wait_all_ready stalled ({elapsed:?}) instead of failing fast on rank 1 error"
        );
        h1.join().expect("rank1 join");
        h2.join().expect("rank2 join");
    }
}
