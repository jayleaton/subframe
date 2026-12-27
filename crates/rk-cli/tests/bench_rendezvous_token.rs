//! Regression tests for `subframe bench-decode --rendezvous-token` authentication and help text
//! (Round 1 Blocking 3).

use serde_json::Value;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::Duration;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_subframe")
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .expect("local_addr")
        .port()
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn bench_decode_help_documents_rendezvous_token() {
    let out = Command::new(bin())
        .args(["bench-decode", "--help"])
        .output()
        .expect("run bench-decode --help");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("--rendezvous-token"),
        "bench-decode --help missing --rendezvous-token:\n{stdout}"
    );
}

#[test]
fn bench_decode_external_workers_enforces_rendezvous_token() {
    let rdv_port = free_port();
    let rdv_addr = format!("127.0.0.1:{rdv_port}");

    let bench = Command::new(bin())
        .args([
            "bench-decode",
            "--core",
            "mock",
            "--tp",
            "2",
            "--steps",
            "8",
            "--warmup",
            "2",
            "--rendezvous",
            &rdv_addr,
            "--rendezvous-token",
            "bench-tok-99",
            "--external-workers",
            "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bench-decode");

    thread::sleep(Duration::from_millis(120));

    let spawn_worker = |tok: &str| {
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

    let mut bad_worker = spawn_worker("wrong-tok");
    let _good_worker = spawn_worker("bench-tok-99");

    let out = bench.wait_with_output().expect("wait bench-decode");
    assert!(
        out.status.success(),
        "bench-decode failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).expect("valid bench-decode JSON");
    assert_eq!(doc["topology"]["tp_size"], 2);
    assert_eq!(doc["steps"], 8);
    assert!(
        !bad_worker.0.wait().expect("wait bad worker").success(),
        "wrong-token worker should have been rejected by bench-decode rendezvous"
    );
}
