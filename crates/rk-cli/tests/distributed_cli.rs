//! Real multi-process CLI integration tests for distributed TP/PP orchestration.
//!
//! Spawns actual `subframe serve`, `subframe worker`, and `subframe bench-decode` OS processes
//! and verifies single-node auto-spawn, multi-node `--external-workers`, `/health`, `/v1/models`,
//! and `/v1/capabilities` topology reporting, OpenAI HTTP/SSE parity, `/v1/internal/teacher_force`,
//! and fail-closed HTTP 500 error when a worker process crashes.

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_subframe")
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
}

struct ChildGuard(Child);

impl ChildGuard {
    fn kill_and_reap(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write http request: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read http response: {e}"))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let Some((head, rest)) = text.split_once("\r\n\r\n") else {
        return Err(format!("malformed HTTP response: {text:?}"));
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("missing HTTP status line: {head:?}"))?;
    let is_chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body_str = if is_chunked {
        decode_chunked(rest)?
    } else {
        rest.to_string()
    };
    Ok((status, body_str))
}

fn decode_chunked(mut s: &str) -> Result<String, String> {
    let mut out = String::new();
    while let Some((len_line, rest)) = s.split_once("\r\n") {
        let len_hex = len_line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(len_hex, 16)
            .map_err(|_| format!("invalid chunk length `{len_hex}`"))?;
        if len == 0 {
            break;
        }
        if rest.len() < len + 2 {
            return Err("truncated chunk body".to_string());
        }
        out.push_str(&rest[..len]);
        s = &rest[len + 2..];
    }
    Ok(out)
}

fn wait_for_health(port: u16, child: &mut ChildGuard) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.0.try_wait() {
            panic!("subframe serve exited early with status {status}");
        }
        if let Ok((200, body)) = http_request(port, "GET", "/health", None)
            && let Ok(val) = serde_json::from_str::<Value>(&body)
            && val["ready"] == true
        {
            return val;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out waiting for http://127.0.0.1:{port}/health");
}

fn spawn_serve(port: u16, extra_args: &[&str]) -> ChildGuard {
    let mut cmd = Command::new(bin());
    cmd.args([
        "serve",
        "--core",
        "mock",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--spec-mode",
        "off",
    ])
    .args(extra_args)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    ChildGuard(cmd.spawn().expect("spawn subframe serve"))
}

struct ServerOutputs {
    completion_text: String,
    chat_text: String,
    sse_deltas: String,
    teacher_force: Value,
}

fn query_server_outputs(port: u16) -> ServerOutputs {
    let comp_req = json!({
        "model": "mock/reference-core-v1",
        "prompt": "Hello SubFrame distributed world",
        "max_tokens": 12,
        "temperature": 0.0
    })
    .to_string();
    let (st, body) = http_request(port, "POST", "/v1/completions", Some(&comp_req)).unwrap();
    assert_eq!(st, 200, "/v1/completions failed: {body}");
    let comp: Value = serde_json::from_str(&body).unwrap();
    let completion_text = comp["choices"][0]["text"].as_str().unwrap().to_string();
    assert!(!completion_text.is_empty());

    let chat_req = json!({
        "model": "mock/reference-core-v1",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 12,
        "temperature": 0.0
    })
    .to_string();
    let (st, body) = http_request(port, "POST", "/v1/chat/completions", Some(&chat_req)).unwrap();
    assert_eq!(st, 200, "/v1/chat/completions failed: {body}");
    let chat: Value = serde_json::from_str(&body).unwrap();
    let chat_text = chat["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    let sse_req = json!({
        "model": "mock/reference-core-v1",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 12,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (st, sse_body) =
        http_request(port, "POST", "/v1/chat/completions", Some(&sse_req)).unwrap();
    assert_eq!(st, 200, "SSE /v1/chat/completions failed: {sse_body}");
    let mut sse_deltas = String::new();
    for line in sse_body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                break;
            }
            if let Ok(chunk) = serde_json::from_str::<Value>(data)
                && let Some(c) = chunk["choices"][0]["delta"]["content"].as_str()
            {
                sse_deltas.push_str(c);
            }
        }
    }
    assert_eq!(
        sse_deltas, chat_text,
        "SSE stream must match non-stream chat"
    );

    let tf_req = json!({
        "token_ids": [10, 20, 30, 40],
        "mode": "prefill",
        "top_k": 8
    })
    .to_string();
    let (st, tf_body) =
        http_request(port, "POST", "/v1/internal/teacher_force", Some(&tf_req)).unwrap();
    assert_eq!(st, 200, "/v1/internal/teacher_force failed: {tf_body}");
    let teacher_force: Value = serde_json::from_str(&tf_body).unwrap();

    ServerOutputs {
        completion_text,
        chat_text,
        sse_deltas,
        teacher_force,
    }
}

#[test]
fn cli_serve_auto_spawn_tp2_pp2_and_hybrid_tp2_pp2() {
    let base_port = free_port();
    let mut base_srv = spawn_serve(base_port, &[]);
    let base_health = wait_for_health(base_port, &mut base_srv);
    assert_eq!(base_health["topology"]["world_size"], 1);
    let baseline = query_server_outputs(base_port);
    drop(base_srv);

    for (tp, pp, extra) in [
        (2u32, 1u32, vec!["--tp", "2"]),
        (1, 2, vec!["--pp", "2"]),
        (2, 2, vec!["--tp", "2", "--pp", "2"]),
    ] {
        let port = free_port();
        let mut srv = spawn_serve(port, &extra);
        let health = wait_for_health(port, &mut srv);
        assert_eq!(health["topology"]["tp_size"], tp);
        assert_eq!(health["topology"]["pp_size"], pp);
        assert_eq!(health["topology"]["ep_size"], 1);
        assert_eq!(health["topology"]["world_size"], tp * pp);
        assert_eq!(health["topology"]["comm_transport"], "pcie_p2p");

        let (st, caps_body) = http_request(port, "GET", "/v1/capabilities", None).unwrap();
        assert_eq!(st, 200);
        let caps: Value = serde_json::from_str(&caps_body).unwrap();
        assert_eq!(caps["topology"]["world_size"], tp * pp);
        assert_eq!(caps["topology"]["tp_size"], tp);
        assert_eq!(caps["topology"]["pp_size"], pp);

        let (st, models_body) = http_request(port, "GET", "/v1/models", None).unwrap();
        assert_eq!(st, 200);
        let models: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models["data"][0]["topology"]["world_size"], tp * pp);

        let out = query_server_outputs(port);
        assert_eq!(
            out.completion_text, baseline.completion_text,
            "TP{tp}xPP{pp} completions"
        );
        assert_eq!(out.chat_text, baseline.chat_text, "TP{tp}xPP{pp} chat");
        assert_eq!(out.sse_deltas, baseline.sse_deltas, "TP{tp}xPP{pp} SSE");
        assert_eq!(
            out.teacher_force["rows"], baseline.teacher_force["rows"],
            "TP{tp}xPP{pp} teacher_force rows"
        );
        assert_eq!(
            out.teacher_force["dispatch"], baseline.teacher_force["dispatch"],
            "TP{tp}xPP{pp} teacher_force dispatch"
        );
        assert_eq!(
            out.teacher_force["build_sha256"],
            baseline.teacher_force["build_sha256"]
        );
        assert_ne!(
            out.teacher_force["server_instance_id"],
            baseline.teacher_force["server_instance_id"]
        );

        drop(srv);
    }
}

#[test]
fn cli_serve_external_workers_and_worker_crash_fail_closed() {
    let http_port = free_port();
    let rdv_port = free_port();
    let rdv_addr = format!("127.0.0.1:{rdv_port}");

    let mut srv = spawn_serve(
        http_port,
        &[
            "--tp",
            "2",
            "--rank",
            "0",
            "--rendezvous",
            &rdv_addr,
            "--comm-transport",
            "roce",
            "--external-workers",
        ],
    );

    let mut worker = ChildGuard(
        Command::new(bin())
            .args([
                "worker",
                "--core",
                "mock",
                "--tp",
                "2",
                "--rank",
                "1",
                "--rendezvous",
                &rdv_addr,
                "--comm-transport",
                "roce",
                "--spec-mode",
                "off",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn external worker"),
    );

    let health = wait_for_health(http_port, &mut srv);
    assert_eq!(health["topology"]["world_size"], 2);
    assert_eq!(health["topology"]["comm_transport"], "roce");
    let _ = query_server_outputs(http_port);

    // Kill the external worker mid-flight and confirm Rank 0 fails closed with HTTP 500 (no hang).
    worker.kill_and_reap();
    thread::sleep(Duration::from_millis(100));

    let comp_req = json!({
        "model": "mock/reference-core-v1",
        "prompt": "After worker crash",
        "max_tokens": 8,
        "temperature": 0.0
    })
    .to_string();
    let t0 = Instant::now();
    let (status, body) = http_request(http_port, "POST", "/v1/completions", Some(&comp_req))
        .expect("HTTP response after worker crash");
    assert_eq!(
        status, 500,
        "expected HTTP 500 fail-closed after worker crash, got {status}: {body}"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "fail-closed error took too long: {:?}",
        t0.elapsed()
    );

    // Truthful /health must immediately report HTTP 503 ready=false after follower fault.
    let (h_st, h_body) = http_request(http_port, "GET", "/health", None).expect("GET /health");
    assert_eq!(
        h_st, 503,
        "expected 503 /health after worker crash: {h_body}"
    );
    let h_doc: Value = serde_json::from_str(&h_body).unwrap();
    assert_eq!(h_doc["ready"], false);
    assert!(h_doc["reason"].as_str().is_some_and(|r| !r.is_empty()));
}

#[test]
fn cli_rendezvous_token_auth_and_capacity_mismatch() {
    let unauth = Command::new(bin())
        .args([
            "serve",
            "--core",
            "mock",
            "--tp",
            "2",
            "--external-workers",
            "--rendezvous",
            "0.0.0.0:29599",
        ])
        .output()
        .expect("run unauth serve");
    assert!(!unauth.status.success());
    assert!(String::from_utf8_lossy(&unauth.stderr).contains("--rendezvous-token"));

    let http_port = free_port();
    let rdv_addr = format!("127.0.0.1:{}", free_port());
    let mut srv = spawn_serve(
        http_port,
        &[
            "--tp",
            "2",
            "--rank",
            "0",
            "--rendezvous",
            &rdv_addr,
            "--rendezvous-token",
            "cli-secret-99",
            "--external-workers",
        ],
    );
    let spawn_w = |tok: &str| {
        ChildGuard(
            Command::new(bin())
                .args([
                    "worker",
                    "--core",
                    "mock",
                    "--tp",
                    "2",
                    "--rank",
                    "1",
                    "--rendezvous",
                    &rdv_addr,
                    "--rendezvous-token",
                    tok,
                    "--spec-mode",
                    "off",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn worker"),
        )
    };
    let mut bad_worker = spawn_w("wrong-secret");
    let _good_worker = spawn_w("cli-secret-99");
    let health = wait_for_health(http_port, &mut srv);
    assert_eq!(health["ready"], true);
    assert!(!bad_worker.0.wait().expect("wait bad worker").success());
}

#[test]
fn cli_bench_decode_tp2_pp2_and_hybrid_json() {
    for (tp, pp, extra) in [
        (2u32, 1u32, vec!["--tp", "2"]),
        (
            2,
            1,
            vec!["--tp", "2", "--rendezvous-token", "bench-secret-42"],
        ),
        (1, 2, vec!["--pp", "2"]),
        (2, 2, vec!["--tp", "2", "--pp", "2"]),
    ] {
        let output = Command::new(bin())
            .args([
                "bench-decode",
                "--core",
                "mock",
                "--steps",
                "16",
                "--warmup",
                "2",
                "--json",
            ])
            .args(&extra)
            .output()
            .expect("run subframe bench-decode");
        assert_eq!(
            output.status.code(),
            Some(0),
            "bench-decode TP{tp}xPP{pp} failed: stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let doc: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("invalid JSON from bench-decode: {e}\n{stdout}"));
        assert_eq!(doc["topology"]["tp_size"], tp);
        assert_eq!(doc["topology"]["pp_size"], pp);
        assert_eq!(doc["topology"]["world_size"], tp * pp);
        assert_eq!(doc["steps"], 16);
        assert!(doc["tokens_per_sec"].as_f64().unwrap() > 0.0);
    }
}

#[cfg(unix)]
fn wait_child_exit_with_stderr(
    child: &mut ChildGuard,
    label: &str,
    timeout: Duration,
) -> (std::process::ExitStatus, String) {
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child.0.try_wait().expect("try_wait child") {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {label} to exit after SIGTERM"
        );
        thread::sleep(Duration::from_millis(25));
    };
    let mut stderr_text = String::new();
    if let Some(mut err) = child.0.stderr.take() {
        let _ = err.read_to_string(&mut stderr_text);
    }
    (status, stderr_text)
}

#[cfg(unix)]
#[test]
fn cli_serve_external_workers_sigterm_graceful_shutdown() {
    let http_port = free_port();
    let rdv_port = free_port();
    let rdv_addr = format!("127.0.0.1:{rdv_port}");

    let mut srv = ChildGuard(
        Command::new(bin())
            .args([
                "serve",
                "--core",
                "mock",
                "--host",
                "127.0.0.1",
                "--port",
                &http_port.to_string(),
                "--spec-mode",
                "off",
                "--tp",
                "2",
                "--rank",
                "0",
                "--rendezvous",
                &rdv_addr,
                "--external-workers",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn coordinator serve"),
    );

    let mut worker = ChildGuard(
        Command::new(bin())
            .args([
                "worker",
                "--core",
                "mock",
                "--tp",
                "2",
                "--rank",
                "1",
                "--rendezvous",
                &rdv_addr,
                "--spec-mode",
                "off",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn external worker"),
    );

    let health = wait_for_health(http_port, &mut srv);
    assert_eq!(health["topology"]["world_size"], 2);
    let _ = query_server_outputs(http_port);

    let coord_pid = srv.0.id().to_string();
    let kill_status = Command::new("kill")
        .args(["-TERM", &coord_pid])
        .status()
        .expect("send SIGTERM to coordinator");
    assert!(kill_status.success(), "kill -TERM failed: {kill_status}");

    let (coord_status, coord_stderr) =
        wait_child_exit_with_stderr(&mut srv, "coordinator", Duration::from_secs(10));
    let (worker_status, worker_stderr) =
        wait_child_exit_with_stderr(&mut worker, "external worker", Duration::from_secs(10));

    assert_eq!(
        coord_status.code(),
        Some(0),
        "coordinator must exit cleanly (code 0) on SIGTERM, got {coord_status}; stderr:\n{coord_stderr}"
    );
    assert_eq!(
        worker_status.code(),
        Some(0),
        "external worker must exit cleanly (code 0) on coordinator SIGTERM, got {worker_status}; stderr:\n{worker_stderr}"
    );
    assert!(
        !worker_stderr.contains("lost coordinator connection"),
        "worker logged unexpected disconnect error on graceful SIGTERM:\n{worker_stderr}"
    );
    assert!(
        !worker_stderr.contains("engine execution error"),
        "worker logged unexpected engine error on graceful SIGTERM:\n{worker_stderr}"
    );
}
