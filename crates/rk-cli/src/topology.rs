//! Shared multi-rank TP/PP/EP CLI topology flags, validation, and single-node worker auto-spawner.

use crate::manifest::Manifest;
use crate::{next_arg, parse_u32};
use rk_abi::{SF_COMM_NONE, SF_COMM_PCIE_P2P, TopologyConfig, parse_comm_transport};
use rk_scheduler::SpecMode;
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_EXTERNAL_RENDEZVOUS: &str = "127.0.0.1:29500";
static TOKEN_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Common topology CLI flags shared by `subframe serve`, `subframe worker`, and `subframe bench-decode`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TopologyCliArgs {
    pub(crate) tp: Option<u32>,
    pub(crate) pp: Option<u32>,
    pub(crate) ep: Option<u32>,
    pub(crate) rank: Option<u32>,
    pub(crate) devices: Option<Vec<u32>>,
    pub(crate) comm_transport: Option<u32>,
    pub(crate) rendezvous: Option<String>,
    pub(crate) rendezvous_token: Option<String>,
    pub(crate) external_workers: bool,
}

/// Resolved topology and per-rank device assignment for coordinator or worker launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedTopology {
    pub(crate) topology: Option<TopologyConfig>,
    pub(crate) device_for_rank: u32,
    pub(crate) worker_devices: Vec<u32>,
    pub(crate) rendezvous_addr: Option<String>,
    pub(crate) rendezvous_token: Option<String>,
    pub(crate) external_workers: bool,
}

/// Attempt to parse one topology flag at `args[*i]`. Returns `Ok(true)` if consumed.
pub(crate) fn try_parse_topology_flag(
    args: &[String],
    i: &mut usize,
    dst: &mut TopologyCliArgs,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--tp" => {
            dst.tp = Some(parse_u32(next_arg(args, i, "--tp")?, "--tp")?);
            Ok(true)
        }
        "--pp" => {
            dst.pp = Some(parse_u32(next_arg(args, i, "--pp")?, "--pp")?);
            Ok(true)
        }
        "--ep" => {
            dst.ep = Some(parse_u32(next_arg(args, i, "--ep")?, "--ep")?);
            Ok(true)
        }
        "--rank" => {
            dst.rank = Some(parse_u32(next_arg(args, i, "--rank")?, "--rank")?);
            Ok(true)
        }
        "--devices" => {
            let raw = next_arg(args, i, "--devices")?;
            dst.devices = Some(parse_device_list(raw)?);
            Ok(true)
        }
        "--comm-transport" => {
            let raw = next_arg(args, i, "--comm-transport")?;
            dst.comm_transport = Some(parse_comm_transport(raw)?);
            Ok(true)
        }
        "--rendezvous" => {
            dst.rendezvous = Some(next_arg(args, i, "--rendezvous")?.to_string());
            Ok(true)
        }
        "--rendezvous-token" => {
            dst.rendezvous_token = Some(next_arg(args, i, "--rendezvous-token")?.to_string());
            Ok(true)
        }
        "--external-workers" => {
            dst.external_workers = true;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_device_list(raw: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("invalid empty entry in --devices `{raw}`"));
        }
        let dev = trimmed
            .parse::<u32>()
            .map_err(|_| format!("invalid device index `{trimmed}` in --devices `{raw}`"))?;
        out.push(dev);
    }
    if out.is_empty() {
        return Err("--devices must contain at least one device index".to_string());
    }
    Ok(out)
}

fn split_host_port(raw: &str) -> Result<(String, u16), String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((host, port_part)) = rest.split_once("]:") else {
            return Err(format!(
                "invalid --rendezvous `{raw}` (expected `host:port` or `[ipv6]:port`)"
            ));
        };
        let port = port_part
            .parse::<u16>()
            .map_err(|_| format!("invalid port `{port_part}` in --rendezvous `{raw}`"))?;
        return Ok((host.to_string(), port));
    }
    let Some((host, port_part)) = trimmed.rsplit_once(':') else {
        return Err(format!(
            "invalid --rendezvous `{raw}` (expected `host:port`)"
        ));
    };
    if host.is_empty() {
        return Err(format!("missing host in --rendezvous `{raw}`"));
    }
    let port = port_part
        .parse::<u16>()
        .map_err(|_| format!("invalid port `{port_part}` in --rendezvous `{raw}`"))?;
    Ok((host.to_string(), port))
}

/// Select the device index to probe for backend capabilities before full topology resolution.
///
/// Honors `--devices <d0,...>` then `[topology].devices` so `serve` / `bench-decode` / `kl-eval`
/// do not prematurely probe device `0` when Rank 0 is explicitly assigned to a different GPU.
#[must_use]
pub(crate) fn initial_probe_device(
    cli_devices: Option<&[u32]>,
    manifest_devices: Option<&[u32]>,
    fallback_device: u32,
) -> u32 {
    cli_devices
        .or(manifest_devices)
        .and_then(|devs| devs.first().copied())
        .unwrap_or(fallback_device)
}

/// Merge CLI topology flags over `subframe.toml` `[topology]` and validate rank/device layout.
pub(crate) fn resolve_topology(
    cli: &TopologyCliArgs,
    manifest: Option<&Manifest>,
    explicit_device: Option<u32>,
    default_device: u32,
    is_mock_backend: bool,
    is_worker: bool,
) -> Result<ResolvedTopology, String> {
    let m_topo = manifest.and_then(|m| m.topology.as_ref());
    let tp = cli.tp.or_else(|| m_topo.map(|t| t.tp_size)).unwrap_or(1);
    let pp = cli.pp.or_else(|| m_topo.map(|t| t.pp_size)).unwrap_or(1);
    let ep = cli.ep.or_else(|| m_topo.map(|t| t.ep_size)).unwrap_or(1);
    if tp == 0 || pp == 0 || ep == 0 {
        return Err("--tp, --pp, and --ep must all be >= 1".to_string());
    }
    let world_size = tp
        .checked_mul(pp)
        .and_then(|v| v.checked_mul(ep))
        .ok_or_else(|| "tp * pp * ep overflowed u32".to_string())?;

    let effective_devices = cli
        .devices
        .as_deref()
        .or_else(|| manifest.and_then(|m| m.topology_devices.as_deref()));

    if world_size == 1 {
        if is_worker {
            return Err(
                "`subframe worker` requires a multi-rank topology (`--tp`, `--pp`, or `--ep` > 1)"
                    .to_string(),
            );
        }
        if let Some(rank) = cli.rank
            && rank != 0
        {
            return Err(format!(
                "--rank must be 0 when world_size == 1 (got {rank})"
            ));
        }
        let dev = effective_devices
            .and_then(|d| d.first().copied())
            .or(explicit_device)
            .unwrap_or(default_device);
        return Ok(ResolvedTopology {
            topology: None,
            device_for_rank: dev,
            worker_devices: Vec::new(),
            rendezvous_addr: None,
            rendezvous_token: None,
            external_workers: false,
        });
    }

    let global_rank = if is_worker {
        let rank = cli
            .rank
            .or_else(|| m_topo.map(|t| t.global_rank))
            .ok_or_else(|| "`subframe worker` requires `--rank <1..world_size-1>`".to_string())?;
        if rank == 0 || rank >= world_size {
            return Err(format!(
                "`subframe worker` requires 1 <= --rank < {world_size} (got {rank})"
            ));
        }
        rank
    } else {
        let rank = cli.rank.unwrap_or(0);
        if rank != 0 {
            return Err(format!(
                "coordinator must run with `--rank 0` (got {rank}); launch followers with `subframe worker --rank {rank}`"
            ));
        }
        0
    };

    let comm_transport = match cli.comm_transport {
        Some(SF_COMM_NONE) => {
            return Err(
                "--comm-transport `none` is invalid when world_size > 1 (use pcie_p2p, nvlink, ipc, roce, roce_multi, or roce_relay)"
                    .to_string(),
            );
        }
        Some(t) => t,
        None => m_topo
            .map(|t| t.comm_transport)
            .filter(|&t| t != SF_COMM_NONE)
            .unwrap_or(SF_COMM_PCIE_P2P),
    };

    let manifest_rdv = m_topo.and_then(|t| {
        let host = t
            .rendezvous_addr
            .as_deref()
            .filter(|s| !s.trim().is_empty())?;
        (t.rendezvous_port > 0).then(|| format!("{host}:{}", t.rendezvous_port))
    });
    let rendezvous_raw = cli.rendezvous.clone().or(manifest_rdv);
    let rendezvous_addr = if is_worker {
        let raw = rendezvous_raw
            .ok_or_else(|| "`subframe worker` requires `--rendezvous <host:port>`".to_string())?;
        let (_, port) = split_host_port(&raw)?;
        if port == 0 {
            return Err("`subframe worker` requires a non-zero --rendezvous port".to_string());
        }
        raw
    } else if cli.external_workers {
        rendezvous_raw.unwrap_or_else(|| DEFAULT_EXTERNAL_RENDEZVOUS.to_string())
    } else {
        rendezvous_raw.unwrap_or_else(|| "127.0.0.1:0".to_string())
    };
    let (rdv_host, rdv_port) = split_host_port(&rendezvous_addr)?;
    let rdv_token = cli
        .rendezvous_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if !is_worker && !is_loopback_host(&rdv_host) && rdv_token.is_none() {
        return Err(format!(
            "refusing unauthenticated non-loopback --rendezvous `{rendezvous_addr}`\n  \
             fix: pass `--rendezvous-token <secret>` or bind to a loopback address (`127.0.0.1:<port>`)"
        ));
    }

    let mut topo = TopologyConfig::from_dims(
        tp,
        pp,
        ep,
        global_rank,
        comm_transport,
        Some(rdv_host),
        u32::from(rdv_port),
    )
    .map_err(|e| e.to_string())?;
    if let Some(mt) = m_topo {
        topo.kv_group_mode = mt.kv_group_mode;
        topo.kv_group_start = mt.kv_group_start;
        topo.kv_group_count = mt.kv_group_count;
    }
    topo.validate().map_err(|e| e.to_string())?;

    let worker_devices = if let Some(devs) = effective_devices {
        if devs.len() != world_size as usize {
            return Err(format!(
                "--devices / [topology].devices listed {} device(s), expected {} (world_size = tp {tp} * pp {pp} * ep {ep})",
                devs.len(),
                world_size
            ));
        }
        devs.to_vec()
    } else if is_mock_backend {
        vec![0u32; world_size as usize]
    } else {
        (0..world_size).collect()
    };

    let device_for_rank = if is_worker {
        if cli.devices.is_some() {
            worker_devices[global_rank as usize]
        } else if let Some(dev) = explicit_device {
            dev
        } else {
            worker_devices[global_rank as usize]
        }
    } else {
        worker_devices[0]
    };

    Ok(ResolvedTopology {
        topology: Some(topo),
        device_for_rank,
        worker_devices,
        rendezvous_addr: Some(rendezvous_addr),
        rendezvous_token: rdv_token,
        external_workers: cli.external_workers,
    })
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Generate a per-launch rendezvous token for auto-spawned local workers.
pub(crate) fn generate_ephemeral_rendezvous_token() -> String {
    let mut seed = Vec::with_capacity(64);
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let mut buf = [0u8; 32];
        if f.read_exact(&mut buf).is_ok() {
            seed.extend_from_slice(&buf);
        }
    }
    seed.extend_from_slice(&std::process::id().to_le_bytes());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&TOKEN_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let digest = rk_telemetry::TokenHashDigest(rk_telemetry::Sha256::digest(&seed));
    digest.hex64()
}

/// Parameters forwarded to each auto-spawned local `subframe worker` child process.
pub(crate) struct WorkerSpawnSpec<'a> {
    pub(crate) manifest_path: Option<&'a Path>,
    pub(crate) core: &'a str,
    pub(crate) model: &'a str,
    pub(crate) aux_dir: Option<&'a str>,
    pub(crate) spill_dir: Option<&'a str>,
    pub(crate) core_options_json: Option<&'a str>,
    pub(crate) deterministic: bool,
    pub(crate) drafter: Option<&'a str>,
    pub(crate) spec_mode: SpecMode,
    pub(crate) max_batch_size: usize,
    pub(crate) max_context_tokens: usize,
    pub(crate) topology: &'a TopologyConfig,
    pub(crate) worker_devices: &'a [u32],
    pub(crate) rendezvous_local_addr: SocketAddr,
}

/// Build the exact argv for an auto-spawned local `subframe worker` child process.
///
/// Explicitly isolates manifest discovery (`--manifest <path>` or `--no-manifest`) and always
/// passes `--drafter <path|none>` so workers never silently drift onto a CWD `./subframe.toml`.
#[cfg(test)]
pub(crate) fn build_worker_args(
    spec: &WorkerSpawnSpec<'_>,
    rank: u32,
    dev: u32,
    connect_addr: &str,
) -> Vec<String> {
    build_worker_args_with_token(spec, rank, dev, connect_addr, None)
}

pub(crate) fn build_worker_args_with_token(
    spec: &WorkerSpawnSpec<'_>,
    rank: u32,
    dev: u32,
    connect_addr: &str,
    rendezvous_token: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "worker".to_string(),
        "--core".to_string(),
        spec.core.to_string(),
        "--model".to_string(),
        spec.model.to_string(),
        "--tp".to_string(),
        spec.topology.tp_size.to_string(),
        "--pp".to_string(),
        spec.topology.pp_size.to_string(),
        "--ep".to_string(),
        spec.topology.ep_size.to_string(),
        "--rank".to_string(),
        rank.to_string(),
        "--device".to_string(),
        dev.to_string(),
        "--comm-transport".to_string(),
        spec.topology.comm_transport_name().to_string(),
        "--rendezvous".to_string(),
        connect_addr.to_string(),
        "--max-batch-size".to_string(),
        spec.max_batch_size.to_string(),
        "--max-context-tokens".to_string(),
        spec.max_context_tokens.to_string(),
        "--spec-mode".to_string(),
        spec.spec_mode.as_str().to_string(),
        "--drafter".to_string(),
        spec.drafter.unwrap_or("none").to_string(),
    ];
    if let Some(tok) = rendezvous_token.filter(|t| !t.is_empty()) {
        args.push("--rendezvous-token".to_string());
        args.push(tok.to_string());
    }
    if let Some(path) = spec.manifest_path {
        args.push("--manifest".to_string());
        args.push(path.to_string_lossy().into_owned());
    } else {
        args.push("--no-manifest".to_string());
    }
    if let Some(aux) = spec.aux_dir {
        args.push("--aux-dir".to_string());
        args.push(aux.to_string());
    }
    if let Some(spill) = spec.spill_dir {
        args.push("--spill-dir".to_string());
        args.push(spill.to_string());
    }
    if let Some(opts) = spec.core_options_json {
        args.push("--core-options-json".to_string());
        args.push(opts.to_string());
    }
    if spec.deterministic {
        args.push("--deterministic".to_string());
    }
    args
}

/// RAII process group for single-node auto-spawned `subframe worker` child ranks `1..world_size-1`.
pub(crate) struct WorkerProcessGroup {
    children: Vec<(u32, Child)>,
}

impl WorkerProcessGroup {
    pub(crate) fn spawn_local_with_token(
        spec: &WorkerSpawnSpec<'_>,
        rendezvous_token: Option<&str>,
    ) -> Result<Self, String> {
        let exe = std::env::current_exe()
            .map_err(|e| format!("failed to locate current `subframe` binary: {e}"))?;
        let connect_addr = local_connect_addr(spec.rendezvous_local_addr);
        let world_size = spec.topology.world_size;
        let mut group = Self {
            children: Vec::with_capacity((world_size - 1) as usize),
        };

        for rank in 1..world_size {
            let dev = spec.worker_devices.get(rank as usize).copied().unwrap_or(0);
            let mut cmd = Command::new(&exe);
            cmd.args(build_worker_args_with_token(
                spec,
                rank,
                dev,
                &connect_addr,
                rendezvous_token,
            ))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());

            let child = cmd.spawn().map_err(|e| {
                format!(
                    "failed to spawn local worker rank {rank} (`{}`): {e}",
                    exe.display()
                )
            })?;
            group.children.push((rank, child));
        }
        Ok(group)
    }

    /// Wait briefly for children to exit after coordinator `Shutdown`, then kill & reap any stragglers.
    pub(crate) fn shutdown(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.children.is_empty() && Instant::now() < deadline {
            let mut idx = 0;
            while idx < self.children.len() {
                match self.children[idx].1.try_wait() {
                    Ok(Some(_)) | Err(_) => {
                        self.children.remove(idx);
                    }
                    Ok(None) => idx += 1,
                }
            }
            if !self.children.is_empty() {
                thread::sleep(Duration::from_millis(10));
            }
        }
        self.kill_all();
    }

    fn kill_all(&mut self) {
        for (_, mut child) in self.children.drain(..) {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for WorkerProcessGroup {
    fn drop(&mut self) {
        self.kill_all();
    }
}

fn local_connect_addr(addr: SocketAddr) -> String {
    if addr.ip().is_unspecified() {
        if addr.is_ipv4() {
            format!("127.0.0.1:{}", addr.port())
        } else {
            format!("[::1]:{}", addr.port())
        }
    } else {
        addr.to_string()
    }
}
