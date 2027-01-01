//! Integration tests for `/v1/internal/teacher_force` dispatch metadata, provenance,
//! and removal of the misleading `decode16` alias for `verify16`.

use rk_abi::{CoreCreateConfig, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SchedulerConfig};
use rk_server::{AppState, SchedulerBackend, ServerConfig, serve};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

struct RunningServer {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }
}

async fn spawn_server() -> RunningServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let lib = rk_mock_core::load_static().unwrap();
    let sched_cfg = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 256,
        kv_budget: KvBudget {
            device_bytes: 1 << 30,
            host_ram_bytes: 1 << 30,
            nvme_bytes: 0,
        },
    };
    let backend = SchedulerBackend::start(
        lib,
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".into(),
            ..Default::default()
        },
        None,
        EngineConfig::from_scheduler(sched_cfg),
        Arc::clone(&metrics),
    )
    .unwrap();
    let cfg = ServerConfig::new(addr.to_string(), "mock-model".into(), sched_cfg);
    let state = AppState::new(
        cfg,
        Arc::new(backend),
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        metrics,
    );
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve(listener, state, async {
            let _ = rx.await;
        })
        .await;
    });
    RunningServer {
        addr,
        stop: Some(tx),
    }
}

async fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    };
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, rest.to_string())
}

#[tokio::test]
async fn teacher_force_splits_verify_from_removed_decode16_and_emits_dispatch_and_identity() {
    let srv_a = spawn_server().await;
    let srv_b = spawn_server().await;

    // 1. decode emits SF_STEP_DECODE dispatch metadata + verifiable identity.
    let decode_req =
        json!({"token_ids": [10, 20, 30, 40], "top_k": 8, "mode": "decode"}).to_string();
    let (st, body) = http_req(
        srv_a.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&decode_req),
    )
    .await;
    assert_eq!(st, 200, "body={body}");
    let dec: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(dec["mode"], "decode");
    assert_eq!(dec["dispatch"]["canonical_step_kind"], "SF_STEP_DECODE");
    assert_eq!(dec["dispatch"]["slots"], 1);
    assert_eq!(dec["dispatch"]["scored_positions"], 4);
    assert_eq!(dec["dispatch"]["logits_capture_enabled"], true);
    assert!(
        dec["server_instance_id"]
            .as_str()
            .is_some_and(|s| s.len() == 32)
    );
    assert!(dec["build_sha256"].as_str().is_some_and(|s| s.len() == 64));
    assert!(
        dec["backend_identity"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );

    // 2. Distinct server instance has distinct server_instance_id.
    let (st_b, body_b) = http_req(
        srv_b.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&decode_req),
    )
    .await;
    assert_eq!(st_b, 200);
    let dec_b: Value = serde_json::from_str(&body_b).unwrap();
    assert_ne!(dec["server_instance_id"], dec_b["server_instance_id"]);

    // 3. prefill emits SF_STEP_PREFILL + ALL_ROW_LOGITS flag.
    let prefill_req = json!({"token_ids": [10, 20, 30, 40, 50, 60, 70, 80], "top_k": 8, "mode": "prefill", "chunk_size": 8}).to_string();
    let (st, body) = http_req(
        srv_a.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&prefill_req),
    )
    .await;
    assert_eq!(st, 200, "body={body}");
    let pf: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(pf["dispatch"]["canonical_step_kind"], "SF_STEP_PREFILL");
    assert_eq!(pf["dispatch"]["max_row_count"], 8);
    assert!(
        pf["dispatch"]["step_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "SF_STEP_FLAG_ALL_ROW_LOGITS")
    );

    // 4. verify / verify16 emits SF_STEP_VERIFY_REPLAY.
    for m in ["verify", "verify16"] {
        let req =
            json!({"token_ids": [10, 20, 30, 40, 50], "top_k": 8, "mode": m, "chunk_size": 4})
                .to_string();
        let (st, body) =
            http_req(srv_a.addr, "POST", "/v1/internal/teacher_force", Some(&req)).await;
        assert_eq!(st, 200, "mode={m} body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["mode"], "verify");
        assert_eq!(
            v["dispatch"]["canonical_step_kind"],
            "SF_STEP_VERIFY_REPLAY"
        );
        assert_eq!(v["dispatch"]["verify_width"], 4);
    }

    // 5. decode16 alias is rejected (HTTP 400).
    let bad_req =
        json!({"token_ids": [10, 20, 30, 40], "top_k": 8, "mode": "decode16"}).to_string();
    let (st, body) = http_req(
        srv_a.addr,
        "POST",
        "/v1/internal/teacher_force",
        Some(&bad_req),
    )
    .await;
    assert_eq!(st, 400, "decode16 must fail closed: {body}");
    assert!(body.contains("decode16"));
}
