//! 24-prompt HTTP + SSE bit-exact parity tests comparing plain (`SpecMode::Off`),
//! external-drafter (`SpecMode::Auto` + mock drafter), and native MTP (`SpecMode::Mtp`)
//! end-to-end through `rk-server` -> `SchedulerBackend` -> `rk-scheduler` -> `rk-mock-core`.

use rk_abi::{CoreCreateConfig, CoreLibrary, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{DrafterLoadConfig, EngineConfig, SchedulerConfig, SpecMode};
use rk_server::{AppState, SchedulerBackend, ServerConfig, build_router};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

struct LiveServer {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

async fn boot_server(spec_mode: SpecMode, with_drafter: bool) -> LiveServer {
    let lib =
        unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.expect("mock core vtable");
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig {
        max_batch_size: 16,
        max_context_tokens: 4096,
        kv_budget: KvBudget {
            device_bytes: 512 << 20,
            host_ram_bytes: 1 << 28,
            nvme_bytes: 0,
        },
    };
    let mut engine_cfg = EngineConfig::from_scheduler(sched_cfg);
    engine_cfg.spec_mode = spec_mode;
    engine_cfg.enable_speculation = spec_mode != SpecMode::Off;
    engine_cfg.eos_token_ids = vec![MockTokenizer.eos_token_id()];

    let drafter_cfg = with_drafter.then(|| DrafterLoadConfig {
        drafter_dir: "mock/drafter".to_string(),
        max_draft_width: 0,
        flags: 0,
    });

    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig::default(),
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            drafter_cfg,
            engine_cfg,
            Arc::clone(&metrics),
        )
        .expect("start scheduler backend"),
    );
    let state = AppState::new(
        ServerConfig::new(
            "127.0.0.1:0".to_string(),
            "mock-reference-0.1b".to_string(),
            sched_cfg,
        ),
        backend,
        Arc::new(MockTokenizer),
        TokenizerConfig::default(),
        metrics,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state))
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    LiveServer {
        addr,
        shutdown: Some(tx),
    }
}

async fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    let body = body.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let req = match body.as_deref() {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body_part) = text.split_once("\r\n\r\n").expect("http separator");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status");
        let decoded = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            decode_chunked(body_part)
        } else {
            body_part.to_string()
        };
        (status, decoded)
    })
    .await
    .expect("http task")
}

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, rest)) = s.split_once("\r\n") {
        let len_str = len_hex.split(';').next().unwrap_or("").trim();
        let Ok(len) = usize::from_str_radix(len_str, 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        if rest.len() < len {
            out.push_str(rest);
            break;
        }
        out.push_str(&rest[..len]);
        s = rest[len..].strip_prefix("\r\n").unwrap_or(&rest[len..]);
    }
    out
}

fn sse_final_sha256(body: &str) -> String {
    let events: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(str::trim))
        .collect();
    assert_eq!(events.last().copied(), Some("[DONE]"));
    let final_ev: Value = serde_json::from_str(events[events.len() - 2]).expect("final sse json");
    final_ev["subframe"]["token_sha256"]
        .as_str()
        .expect("sse token_sha256")
        .to_string()
}

fn parse_metric(prom: &str, name: &str) -> u64 {
    for line in prom.lines() {
        if let Some(rest) = line.strip_prefix(name)
            && let Some(val) = rest.split_whitespace().next()
            && let Ok(n) = val.parse::<u64>()
        {
            return n;
        }
    }
    0
}

fn prompt_suite_24() -> Vec<String> {
    let shared_prefix = "System architecture specification for deterministic continuous batching, \
                         hybrid recurrent-state prefix caching, and lossless speculative decoding. ";
    (0..24)
        .map(|i| {
            format!(
                "{shared_prefix}Case #{i:02}: evaluate deterministic output stream with \
                 distinct context payload alpha-{i}-beta-{}-gamma.",
                i * 17 + 3
            )
        })
        .collect()
}

#[tokio::test]
async fn http_and_sse_24_prompt_plain_vs_speculative_sha256_parity() {
    let plain = boot_server(SpecMode::Off, false).await;
    let draft = boot_server(SpecMode::Auto, true).await;
    let mtp = boot_server(SpecMode::Mtp, false).await;

    let prompts = prompt_suite_24();
    assert_eq!(prompts.len(), 24);

    for (idx, prompt) in prompts.iter().enumerate() {
        let use_chat = idx % 2 == 1;
        let use_sse = idx % 3 == 0;
        let path = if use_chat {
            "/v1/chat/completions"
        } else {
            "/v1/completions"
        };
        let payload = if use_chat {
            json!({
                "model": "mock-reference-0.1b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": use_sse,
                "stream_options": {"include_usage": true}
            })
            .to_string()
        } else {
            json!({
                "model": "mock-reference-0.1b",
                "prompt": prompt,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": use_sse,
                "stream_options": {"include_usage": true}
            })
            .to_string()
        };

        let extract_sha = |status: u16, body: String| -> String {
            assert_eq!(status, 200, "idx={idx} path={path} body={body}");
            if use_sse {
                sse_final_sha256(&body)
            } else {
                let doc: Value = serde_json::from_str(&body).expect("json response");
                doc["subframe"]["token_sha256"]
                    .as_str()
                    .expect("token_sha256")
                    .to_string()
            }
        };

        let (sp, bp) = http_req(plain.addr, "POST", path, Some(&payload)).await;
        let (sd, bd) = http_req(draft.addr, "POST", path, Some(&payload)).await;
        let (sm, bm) = http_req(mtp.addr, "POST", path, Some(&payload)).await;

        let sha_plain = extract_sha(sp, bp);
        let sha_draft = extract_sha(sd, bd);
        let sha_mtp = extract_sha(sm, bm);

        assert_eq!(
            sha_plain, sha_draft,
            "plain vs external-drafter SHA-256 mismatch on prompt {idx} (chat={use_chat}, sse={use_sse})"
        );
        assert_eq!(
            sha_plain, sha_mtp,
            "plain vs native-MTP SHA-256 mismatch on prompt {idx} (chat={use_chat}, sse={use_sse})"
        );
    }

    // Verify Prometheus telemetry reflects plain=0 spec, draft>0 spec, mtp>0 spec, and no duplicate series.
    let (st, prom_plain) = http_req(plain.addr, "GET", "/metrics", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        parse_metric(&prom_plain, "rk:speculative_draft_tokens_total"),
        0
    );
    assert_eq!(
        prom_plain
            .lines()
            .filter(|l| l.starts_with("rk:requests_total "))
            .count(),
        1,
        "rk:requests_total must appear exactly once in /metrics"
    );

    let (st, prom_draft) = http_req(draft.addr, "GET", "/metrics", None).await;
    assert_eq!(st, 200);
    assert!(
        parse_metric(&prom_draft, "rk:speculative_draft_tokens_total") > 0,
        "expected external drafter to draft tokens"
    );
    assert!(
        parse_metric(&prom_draft, "rk:speculative_draft_accepted_total") > 0,
        "expected external drafter to accept tokens"
    );

    let (st, prom_mtp) = http_req(mtp.addr, "GET", "/metrics", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        parse_metric(&prom_mtp, "rk:speculative_draft_tokens_total"),
        0,
        "native MTP must not pollute measured VERIFY_REPLAY draft_tokens_total"
    );
    assert_eq!(
        parse_metric(&prom_mtp, "rk:speculative_draft_accepted_total"),
        0,
        "native MTP must not pollute measured VERIFY_REPLAY draft_accepted_total"
    );
    assert!(
        parse_metric(&prom_mtp, "rk:speculative_mtp_steps_total") > 0,
        "expected MTP mode to record mtp_steps_total"
    );
    assert!(
        parse_metric(&prom_mtp, "rk:speculative_mtp_capacity_tokens_total") > 0,
        "expected MTP mode to record mtp_capacity_tokens_total"
    );
    assert!(
        parse_metric(&prom_mtp, "rk:speculative_mtp_bonus_delivered_total") > 0,
        "expected MTP mode to record mtp_bonus_delivered_total"
    );
}
