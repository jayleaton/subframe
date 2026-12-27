//! Integration tests covering post-processor BOS injection (completions + chat without
//! double-BOS), `strftime_now` + `chat_template_kwargs` forwarding, `top_k` validation and
//! sampling, and multi-token speculative SSE step coalescing.

use rk_abi::{CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, WeightLoadConfig};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, FinishReason, SchedulerConfig, SpecMode};
use rk_server::{
    AppState, BackendError, InferenceBackend, InferenceRequest, InferenceStream, ReloadRequest,
    SchedulerBackend, ServerConfig, TeacherForceRequest, TeacherForceResponse, TokenEvent,
    build_router,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry, TokenHasher};
use rk_tokenizer::{ByteTokenizer, MockTokenizer, ThinkTags, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

struct BurstBackend {
    meta: Arc<CoreMetadata>,
    bursts: Vec<Vec<u32>>,
    inter_burst_ms: u64,
    captured_prompts: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl BurstBackend {
    fn new(bursts: Vec<Vec<u32>>, inter_burst_ms: u64) -> (Self, Arc<Mutex<Vec<Vec<u32>>>>) {
        let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap();
        let core = CoreHandle::create(
            lib,
            &CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 4096,
                ..Default::default()
            },
        )
        .unwrap();
        let meta = Arc::new(core.snapshot_metadata().unwrap());
        let captured_prompts = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                meta,
                bursts,
                inter_burst_ms,
                captured_prompts: Arc::clone(&captured_prompts),
            },
            captured_prompts,
        )
    }
}

impl InferenceBackend for BurstBackend {
    fn metadata(&self) -> Arc<CoreMetadata> {
        Arc::clone(&self.meta)
    }
    fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot::default()
    }

    fn submit(&self, req: InferenceRequest) -> Result<InferenceStream, BackendError> {
        self.captured_prompts
            .lock()
            .unwrap()
            .push(req.prompt_tokens);
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let bursts = self.bursts.clone();
        let delay_ms = self.inter_burst_ms;
        tokio::spawn(async move {
            let mut hasher = TokenHasher::new();
            let mut total = 0usize;
            for (idx, burst) in bursts.iter().enumerate() {
                if idx > 0 && delay_ms > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }
                if cancel_bg.load(Ordering::Acquire) {
                    break;
                }
                for &id in burst {
                    hasher.push_token(id);
                    total += 1;
                    let _ = tx.send(TokenEvent::Token(id));
                }
            }
            let d = hasher.digest();
            let _ = tx.send(TokenEvent::Done {
                finish_reason: FinishReason::Stop,
                token_sha: d.hex12(),
                token_sha256: d.hex64(),
                completion_tokens: total,
                cached_tokens: 0,
            });
        });
        Ok(InferenceStream::from_channel(rx, cancel))
    }

    fn teacher_force(
        &self,
        _: TeacherForceRequest,
    ) -> oneshot::Receiver<Result<TeacherForceResponse, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::not_implemented("mock")));
        rx
    }

    fn reload(
        &self,
        _: ReloadRequest,
    ) -> oneshot::Receiver<Result<Arc<CoreMetadata>, BackendError>> {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(Err(BackendError::not_implemented("mock")));
        rx
    }
}

struct TestServer {
    addr: SocketAddr,
    _task: tokio::task::JoinHandle<()>,
}

async fn boot(
    backend: Arc<dyn InferenceBackend>,
    tokenizer: Arc<dyn Tokenizer>,
    tok_cfg: TokenizerConfig,
    think_tags: Option<ThinkTags>,
) -> TestServer {
    let mut cfg = ServerConfig::new(
        "127.0.0.1:0".into(),
        "test-model".into(),
        SchedulerConfig {
            max_batch_size: 4,
            max_context_tokens: 4096,
            kv_budget: KvBudget {
                device_bytes: 0,
                host_ram_bytes: 0,
                nvme_bytes: 0,
            },
        },
    );
    cfg.think_tags = think_tags;
    let state = AppState::new(
        cfg,
        backend,
        tokenizer,
        tok_cfg,
        Arc::new(MetricsRegistry::new()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    TestServer { addr, _task: task }
}

async fn post_json(addr: SocketAddr, path: &str, body: Value) -> (u16, String) {
    let payload = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let raw = tokio::task::spawn_blocking(move || {
        let mut s = StdTcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    })
    .await
    .unwrap();
    let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let decoded = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut out = String::new();
        let mut cur = rest;
        while let Some((sz, tail)) = cur.split_once("\r\n") {
            let n = usize::from_str_radix(sz.trim(), 16).unwrap_or(0);
            if n == 0 {
                break;
            }
            out.push_str(&tail[..n]);
            cur = &tail[n + 2..];
        }
        out
    } else {
        rest.to_string()
    };
    (status, decoded)
}

fn parse_sse(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .filter(|d| !d.is_empty() && *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("valid sse json"))
        .collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rk_srv_fixes_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_post_processor_bos_tokenizer_dir(dir: &std::path::Path, chat_template: &str) {
    let cfg = json!({
        "bos_token": "<s>", "eos_token": "</s>", "chat_template": chat_template,
        "added_tokens_decoder": {"10": {"content": "<s>", "special": true}, "11": {"content": "</s>", "special": true}}
    });
    std::fs::write(dir.join("tokenizer_config.json"), cfg.to_string()).unwrap();
    let tok_json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":10,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":11,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true},"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{"<s>":{"id":"<s>","ids":[10],"tokens":["<s>"]}}},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true},"model":{"type":"BPE","vocab":{"h":0,"i":1,"u":2,"s":3,"e":4,"r":5,":":6," ":7,"a":8,"b":9},"merges":[]}}"#;
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
}

#[tokio::test]
async fn post_processor_bos_prepends_on_completions_and_chat_without_double_bos() {
    // 1. Template does NOT emit bos_token -> server prepends BOS (10) on both endpoints.
    let dir1 = temp_dir("bos_no_tpl");
    write_post_processor_bos_tokenizer_dir(
        &dir1,
        "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
    );
    let (tok1, cfg1) = rk_tokenizer::load_from_dir(&dir1).unwrap();
    let tok1: Arc<dyn Tokenizer> = Arc::from(tok1);
    let (backend1, cap1) = BurstBackend::new(vec![vec![0, 1]], 0);
    let srv1 = boot(Arc::new(backend1), tok1, cfg1, None).await;

    let (st_c, raw_c) = post_json(
        srv1.addr,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "hi", "max_tokens": 4}),
    )
    .await;
    assert_eq!(st_c, 200, "body={raw_c}");
    let (st_ch, raw_ch) = post_json(
        srv1.addr,
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
    )
    .await;
    assert_eq!(st_ch, 200, "body={raw_ch}");
    {
        let caps = cap1.lock().unwrap();
        assert_eq!(caps[0].first().copied(), Some(10));
        assert_ne!(caps[0].get(1).copied(), Some(10));
        assert_eq!(caps[1].first().copied(), Some(10));
        assert_ne!(caps[1].get(1).copied(), Some(10));
    }
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. Template ALREADY starts with {{ bos_token }} -> server does NOT double-prepend BOS.
    let dir2 = temp_dir("bos_in_tpl");
    write_post_processor_bos_tokenizer_dir(
        &dir2,
        "{{ bos_token }}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
    );
    let (tok2, cfg2) = rk_tokenizer::load_from_dir(&dir2).unwrap();
    let tok2: Arc<dyn Tokenizer> = Arc::from(tok2);
    let (backend2, cap2) = BurstBackend::new(vec![vec![0, 1]], 0);
    let srv2 = boot(Arc::new(backend2), tok2, cfg2, None).await;

    let (st_ch2, raw_ch2) = post_json(
        srv2.addr,
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
    )
    .await;
    assert_eq!(st_ch2, 200, "body={raw_ch2}");
    {
        let caps = cap2.lock().unwrap();
        assert_eq!(caps[0].first().copied(), Some(10));
        assert_ne!(
            caps[0].get(1).copied(),
            Some(10),
            "must not double-prepend BOS when template already emits bos_token"
        );
    }
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test]
async fn chat_completions_renders_strftime_now_and_forwards_chat_template_kwargs() {
    let tok_cfg = TokenizerConfig::from_json_str(
        &json!({
            "chat_template": "D={{ current_date | default(strftime_now('%Y-%m-%d')) }}|T={{ enable_thinking | default('unset') }}|{% for m in messages %}{{ m.content }}{% endfor %}"
        })
        .to_string(),
    )
    .unwrap();
    let (backend, cap) = BurstBackend::new(vec![ByteTokenizer.encode("ok")], 0);
    let srv = boot(Arc::new(backend), Arc::new(ByteTokenizer), tok_cfg, None).await;

    // 1. Default path exercises strftime_now('%Y-%m-%d').
    let (st1, raw1) = post_json(
        srv.addr,
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 4}),
    )
    .await;
    assert_eq!(st1, 200, "body={raw1}");
    // 2. Explicit chat_template_kwargs overrides current_date and enable_thinking.
    let (st2, raw2) = post_json(
        srv.addr,
        "/v1/chat/completions",
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 4,
            "chat_template_kwargs": {"current_date": "2026-04-01", "enable_thinking": false}
        }),
    )
    .await;
    assert_eq!(st2, 200, "body={raw2}");

    let caps = cap.lock().unwrap();
    let rendered1 = ByteTokenizer.decode(&caps[0]);
    assert!(rendered1.starts_with("D=20"), "got {rendered1:?}");
    assert!(rendered1.ends_with("|T=unset|ping"), "got {rendered1:?}");
    let rendered2 = ByteTokenizer.decode(&caps[1]);
    assert_eq!(rendered2, "D=2026-04-01|T=False|ping");
}

fn start_mock_scheduler_backend(spec_mode: SpecMode) -> Arc<dyn InferenceBackend> {
    let lib = unsafe { CoreLibrary::from_static(rk_mock_core::vtable()) }.unwrap();
    let sched = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 8 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut ecfg = EngineConfig::from_scheduler(sched);
    ecfg.enable_speculation = spec_mode != SpecMode::Off;
    ecfg.spec_mode = spec_mode;
    ecfg.enable_prefix_cache = false;
    Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 512,
                ..Default::default()
            },
            WeightLoadConfig {
                model_dir: "mock/weights".into(),
                ..Default::default()
            },
            None,
            ecfg,
            Arc::new(MetricsRegistry::new()),
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn top_k_validates_bounds_and_controls_scheduler_sampling() {
    let srv = boot(
        start_mock_scheduler_backend(SpecMode::Off),
        Arc::new(MockTokenizer),
        TokenizerConfig::mock_default(),
        None,
    )
    .await;

    // Invalid top_k values return HTTP 400 with param="top_k".
    for bad in [json!(-1), json!(1.5), json!("40"), json!(true)] {
        let (st, raw) = post_json(
            srv.addr,
            "/v1/completions",
            json!({"model": "test-model", "prompt": "hello world", "max_tokens": 8, "top_k": bad}),
        )
        .await;
        assert_eq!(st, 400, "bad={bad} body={raw}");
        let doc: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(doc["error"]["param"], "top_k");
    }

    // Valid top_k=0 (default) and top_k=1 (greedy under temperature>0) succeed.
    let (st_g, raw_g) = post_json(
        srv.addr,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "hello world", "max_tokens": 12, "temperature": 0.0, "ignore_eos": true}),
    )
    .await;
    assert_eq!(st_g, 200, "body={raw_g}");
    let (st_k1, raw_k1) = post_json(
        srv.addr,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "hello world", "max_tokens": 12, "temperature": 1.2, "top_k": 1, "seed": 7, "ignore_eos": true}),
    )
    .await;
    assert_eq!(st_k1, 200, "body={raw_k1}");
    let (st_k0, raw_k0) = post_json(
        srv.addr,
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0.7, "top_k": 0, "seed": 7}),
    )
    .await;
    assert_eq!(st_k0, 200, "body={raw_k0}");

    let g_doc: Value = serde_json::from_str(&raw_g).unwrap();
    let k1_doc: Value = serde_json::from_str(&raw_k1).unwrap();
    assert_eq!(
        k1_doc["subframe"]["token_sha256"], g_doc["subframe"]["token_sha256"],
        "top_k=1 under temperature>0 must match greedy decode"
    );
}

#[tokio::test]
async fn speculative_step_tokens_coalesce_into_one_sse_chunk_with_exact_parity() {
    // 1. Deterministic two-step burst backend: step 1 emits 4 bytes, step 2 emits 3 bytes.
    let (backend, _) = BurstBackend::new(
        vec![ByteTokenizer.encode("abcd"), ByteTokenizer.encode("efg")],
        25,
    );
    let srv = boot(
        Arc::new(backend),
        Arc::new(ByteTokenizer),
        TokenizerConfig::mock_default(),
        None,
    )
    .await;

    let (st_c, raw_c) = post_json(
        srv.addr,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "p", "max_tokens": 16, "stream": true}),
    )
    .await;
    assert_eq!(st_c, 200, "body={raw_c}");
    let chunks_c = parse_sse(&raw_c);
    let delta_texts: Vec<&str> = chunks_c
        .iter()
        .filter(|c| c["choices"][0]["finish_reason"].is_null())
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(
        delta_texts,
        vec!["abcd", "efg"],
        "each speculative burst must coalesce into one SSE delta chunk"
    );

    // 2. Chat SSE coalescing with <think>...</think> + stop sequence mid-burst.
    let (backend_chat, _) = BurstBackend::new(
        vec![
            ByteTokenizer.encode("<think>plan</think>ans"),
            ByteTokenizer.encode("werSTOPtail"),
        ],
        25,
    );
    let srv_chat = boot(
        Arc::new(backend_chat),
        Arc::new(ByteTokenizer),
        TokenizerConfig::mock_default(),
        Some(ThinkTags::angle_think()),
    )
    .await;
    let (st_s, raw_s) = post_json(
        srv_chat.addr,
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": [{"role": "user", "content": "q"}], "max_tokens": 32, "stop": "STOP", "stream": true}),
    )
    .await;
    assert_eq!(st_s, 200, "body={raw_s}");
    let (st_ns, raw_ns) = post_json(
        srv_chat.addr,
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": [{"role": "user", "content": "q"}], "max_tokens": 32, "stop": "STOP", "stream": false}),
    )
    .await;
    assert_eq!(st_ns, 200, "body={raw_ns}");
    let chunks_ch = parse_sse(&raw_s);
    let content_chunks: Vec<&str> = chunks_ch
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    let reasoning_chunks: Vec<&str> = chunks_ch
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    let ns_doc: Value = serde_json::from_str(&raw_ns).unwrap();
    assert_eq!(
        content_chunks.concat(),
        ns_doc["choices"][0]["message"]["content"].as_str().unwrap()
    );
    assert_eq!(
        reasoning_chunks.concat(),
        ns_doc["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .unwrap()
    );
    assert!(
        content_chunks.len() <= 2,
        "expected coalesced chat delta chunks, got {content_chunks:?}"
    );

    // 3. End-to-end SchedulerBackend with SpecMode::Mtp coalesces multi-token steps with exact parity.
    let srv_mtp = boot(
        start_mock_scheduler_backend(SpecMode::Mtp),
        Arc::new(MockTokenizer),
        TokenizerConfig::mock_default(),
        None,
    )
    .await;
    let (st_m1, raw_m1) = post_json(
        srv_mtp.addr,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "hello world", "max_tokens": 32, "ignore_eos": true, "stream": false}),
    )
    .await;
    assert_eq!(st_m1, 200, "body={raw_m1}");
    let (st_m2, raw_m2) = post_json(
        srv_mtp.addr,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "hello world", "max_tokens": 32, "ignore_eos": true, "stream": true}),
    )
    .await;
    assert_eq!(st_m2, 200, "body={raw_m2}");
    let ns_mtp: Value = serde_json::from_str(&raw_m1).unwrap();
    let sse_mtp = parse_sse(&raw_m2);
    let streamed_text: String = sse_mtp
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    let delta_chunk_count = sse_mtp
        .iter()
        .filter(|c| c["choices"][0]["finish_reason"].is_null())
        .count();
    assert_eq!(
        streamed_text,
        ns_mtp["choices"][0]["text"].as_str().unwrap()
    );
    assert_eq!(
        sse_mtp.last().unwrap()["subframe"]["token_sha256"],
        ns_mtp["subframe"]["token_sha256"]
    );
    assert!(
        delta_chunk_count < 32,
        "MTP multi-token steps must coalesce (< 32 chunks for 32 tokens), got {delta_chunk_count}"
    );
}
