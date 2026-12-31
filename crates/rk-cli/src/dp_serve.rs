//! Data-parallel (`subframe serve --dp <N>`) replica spawner and HTTP/SSE router driver.

use crate::load_core_library;
use crate::manifest::Manifest;
use crate::serve::config::{ResolvedServeConfig, ServeArgs};
use crate::serve::install_shutdown_signal;
use rk_abi::SF_BACKEND_CPU_MOCK;
use rk_server::dp_proxy::serve_dp_router;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct ReplicaProcessGroup {
    children: Vec<(usize, Child)>,
}

impl ReplicaProcessGroup {
    fn kill_all(&mut self) {
        if self.children.is_empty() {
            return;
        }
        #[cfg(unix)]
        {
            for (_, c) in &self.children {
                let pid = c.id();
                if pid > 0 && pid <= libc::pid_t::MAX as u32 {
                    // SAFETY: `pid` belongs to a live child process spawned by this group.
                    let _ = unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
                }
            }
            let deadline = Instant::now() + Duration::from_secs(3);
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
        }
        for (_, mut c) in self.children.drain(..) {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ReplicaProcessGroup {
    fn drop(&mut self) {
        self.kill_all();
    }
}

fn allocate_loopback_port() -> Result<u16, String> {
    let l = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to allocate ephemeral port for DP replica: {e}"))?;
    let port = l
        .local_addr()
        .map_err(|e| format!("failed to inspect ephemeral port: {e}"))?
        .port();
    drop(l);
    Ok(port)
}

fn partition_dp_devices(
    dp: usize,
    world_size: usize,
    explicit_devices: Option<&[u32]>,
    is_mock_backend: bool,
) -> Result<Vec<Vec<u32>>, String> {
    let needed = dp
        .checked_mul(world_size)
        .ok_or_else(|| "dp * world_size overflowed".to_string())?;
    let flat: Vec<u32> = if let Some(devs) = explicit_devices {
        if devs.len() != needed {
            return Err(format!(
                "--devices / [topology].devices listed {} device(s), expected {} (dp {dp} * world_size {world_size})",
                devs.len(),
                needed
            ));
        }
        devs.to_vec()
    } else if is_mock_backend {
        vec![0u32; needed]
    } else {
        (0..needed as u32).collect()
    };
    Ok(flat.chunks(world_size).map(|c| c.to_vec()).collect())
}

fn build_replica_args(
    args: &ServeArgs,
    resolved: &ResolvedServeConfig,
    manifest_opt: Option<&(PathBuf, Manifest)>,
    profile_path: Option<&str>,
    port: u16,
    devices: &[u32],
    dims: (u32, u32, u32),
) -> Vec<String> {
    let (tp, pp, ep) = dims;
    let mut out = vec![
        "serve".to_string(),
        "--dp".to_string(),
        "1".to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--core".to_string(),
        resolved.core.clone(),
        "--model".to_string(),
        resolved.model.clone(),
        "--max-batch-size".to_string(),
        resolved.max_batch_size.to_string(),
        "--max-context-tokens".to_string(),
        resolved.max_context_tokens.to_string(),
        "--prefill-chunk-cold".to_string(),
        resolved.prefill_chunk_cold.to_string(),
        "--prefill-chunk-mixed".to_string(),
        resolved.prefill_chunk_mixed.to_string(),
        "--burst-coalesce-ms".to_string(),
        resolved.burst_coalesce_ms.to_string(),
        "--spec-mode".to_string(),
        resolved.spec_mode.as_str().to_string(),
        "--drafter".to_string(),
        resolved
            .drafter_spec
            .as_deref()
            .unwrap_or("none")
            .to_string(),
        "--tp".to_string(),
        tp.to_string(),
        "--pp".to_string(),
        pp.to_string(),
        "--ep".to_string(),
        ep.to_string(),
    ];
    if tp.saturating_mul(pp).saturating_mul(ep) > 1 {
        out.push("--rendezvous".to_string());
        out.push("127.0.0.1:0".to_string());
    }
    let dev_csv = devices
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    out.push("--devices".to_string());
    out.push(dev_csv);
    if let Some((mp, _)) = manifest_opt {
        out.push("--manifest".to_string());
        out.push(mp.display().to_string());
    }
    if let Some(p) = profile_path {
        out.push("--profile".to_string());
        out.push(p.to_string());
    }
    if let Some(tok) = resolved.tokenizer.as_deref() {
        out.push("--tokenizer".to_string());
        out.push(tok.to_string());
    }
    if let Some(aux) = resolved.aux_dir.as_deref() {
        out.push("--aux-dir".to_string());
        out.push(aux.to_string());
    }
    if let Some(spill) = resolved.spill_dir.as_deref() {
        out.push("--spill-dir".to_string());
        out.push(spill.to_string());
    }
    if let Some(opts) = resolved.core_options_json.as_deref() {
        out.push("--core-options-json".to_string());
        out.push(opts.to_string());
    }
    if let Some(name) = resolved.model_name.as_deref() {
        out.push("--model-name".to_string());
        out.push(name.to_string());
    }
    if !resolved.enable_prefix_cache {
        out.push("--no-prefix-cache".to_string());
    }
    if resolved.deterministic {
        out.push("--deterministic".to_string());
    }
    if resolved.allow_teacher_force == Some(true) {
        out.push("--allow-teacher-force".to_string());
    }
    if let Some(cap) = resolved.max_pending_requests {
        out.push("--max-pending-requests".to_string());
        out.push(cap.to_string());
    }
    match &resolved.think_tags {
        Some(Some(tags)) => {
            out.push("--reasoning-open".to_string());
            out.push(tags.open.clone());
            out.push("--reasoning-close".to_string());
            out.push(tags.close.clone());
        }
        Some(None) => {
            out.push("--think-tags".to_string());
            out.push("none".to_string());
        }
        None => {}
    }
    if let Some(ct) = args.topology.comm_transport {
        out.push("--comm-transport".to_string());
        out.push(
            rk_abi::TopologyConfig::from_dims(1, 1, 1, 0, ct, None, 0).map_or_else(
                |_| "pcie_p2p".to_string(),
                |t| t.comm_transport_name().to_string(),
            ),
        );
    }
    out
}

fn probe_replica_health(addr: SocketAddr) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    let Ok(n) = s.read(&mut buf) else {
        return false;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}

pub(crate) fn cmd_serve_dp(
    args: &ServeArgs,
    resolved: &ResolvedServeConfig,
    manifest_opt: Option<&(PathBuf, Manifest)>,
    profile_path: Option<&str>,
) -> Result<String, String> {
    if resolved.allow_reload {
        return Err("--allow-reload cannot be combined with --dp > 1".to_string());
    }
    let manifest = manifest_opt.map(|(_, m)| m);
    let m_topo = manifest.and_then(|m| m.topology.as_ref());
    let tp = args
        .topology
        .tp
        .or_else(|| m_topo.map(|t| t.tp_size))
        .unwrap_or(1);
    let pp = args
        .topology
        .pp
        .or_else(|| m_topo.map(|t| t.pp_size))
        .unwrap_or(1);
    let ep = args
        .topology
        .ep
        .or_else(|| m_topo.map(|t| t.ep_size))
        .unwrap_or(1);
    if tp == 0 || pp == 0 || ep == 0 {
        return Err("--tp, --pp, and --ep must all be >= 1".to_string());
    }
    let world_size = (tp as usize) * (pp as usize) * (ep as usize);
    let explicit_devices = args
        .topology
        .devices
        .as_deref()
        .or_else(|| manifest.and_then(|m| m.topology_devices.as_deref()));

    let probe_dev = explicit_devices
        .and_then(|d| d.first().copied())
        .unwrap_or(resolved.device);
    let is_mock_backend = load_core_library(&resolved.core)
        .ok()
        .and_then(|lib| lib.probe_caps(probe_dev).ok())
        .map_or(resolved.core == "mock", |(isa, _)| {
            isa.backend_kind == SF_BACKEND_CPU_MOCK
        });

    let slices = partition_dp_devices(resolved.dp, world_size, explicit_devices, is_mock_backend)?;
    let exe = std::env::current_exe()
        .map_err(|e| format!("failed to locate current `subframe` binary: {e}"))?;

    let mut group = ReplicaProcessGroup {
        children: Vec::with_capacity(resolved.dp),
    };
    let mut replica_addrs = Vec::with_capacity(resolved.dp);
    for (idx, dev_slice) in slices.iter().enumerate() {
        let port = allocate_loopback_port()?;
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let argv = build_replica_args(
            args,
            resolved,
            manifest_opt,
            profile_path,
            port,
            dev_slice,
            (tp, pp, ep),
        );
        let child = Command::new(&exe)
            .args(&argv)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to spawn DP replica {idx}: {e}"))?;
        group.children.push((idx, child));
        replica_addrs.push(addr);
    }

    let deadline = Instant::now() + Duration::from_secs(120);
    let mut ready = vec![false; resolved.dp];
    while ready.iter().any(|r| !*r) {
        if Instant::now() > deadline {
            return Err("timed out waiting for DP replicas to report /health 200".to_string());
        }
        for (idx, child) in &mut group.children {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!(
                    "DP replica {idx} exited prematurely with status {status}"
                ));
            }
            if !ready[*idx] && probe_replica_health(replica_addrs[*idx]) {
                ready[*idx] = true;
            }
        }
        if ready.iter().any(|r| !*r) {
            thread::sleep(Duration::from_millis(50));
        }
    }

    let bind_addr = format!("{}:{}", resolved.host, resolved.port);
    let teacher_force_allowed = resolved
        .allow_teacher_force
        .unwrap_or_else(|| rk_server::is_loopback_bind(&bind_addr));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;
    let dp_count = resolved.dp;
    let res = rt.block_on(async move {
        let shutdown = install_shutdown_signal()?;
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| format!("failed to bind DP router on {bind_addr}: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query DP router local addr: {e}"))?;
        eprintln!(
            "subframe serve --dp {dp_count} listening on http://{local_addr} (replicas={replica_addrs:?})"
        );
        serve_dp_router(listener, replica_addrs, teacher_force_allowed, shutdown)
            .await
            .map_err(|e| e.to_string())
    });
    group.kill_all();
    res?;
    Ok(String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_dp_devices_slices_correctly_and_rejects_wrong_count() {
        let p = partition_dp_devices(2, 2, Some(&[0, 1, 2, 3]), false).unwrap();
        assert_eq!(p, vec![vec![0, 1], vec![2, 3]]);

        let def = partition_dp_devices(2, 1, None, false).unwrap();
        assert_eq!(def, vec![vec![0], vec![1]]);

        let mock = partition_dp_devices(2, 2, None, true).unwrap();
        assert_eq!(mock, vec![vec![0, 0], vec![0, 0]]);

        let err = partition_dp_devices(2, 2, Some(&[0, 1]), false).unwrap_err();
        assert!(err.contains("expected 4"), "{err}");
    }

    #[test]
    fn build_replica_args_passes_ephemeral_rendezvous_for_multi_rank_replicas() {
        let args = ServeArgs::default();
        let resolved = crate::serve::config::resolve_serve_config(&args, None, None).unwrap();

        let single = build_replica_args(&args, &resolved, None, None, 18080, &[0], (1, 1, 1));
        assert!(!single.iter().any(|a| a == "--rendezvous"), "{single:?}");

        let multi = build_replica_args(&args, &resolved, None, None, 18081, &[0, 1], (2, 1, 1));
        let pos = multi
            .iter()
            .position(|a| a == "--rendezvous")
            .expect("multi-rank DP replica must pass --rendezvous");
        assert_eq!(multi[pos + 1], "127.0.0.1:0");
    }
}
