//! E2E regression tests for sibling `chat_template.jinja` fallback, complete multi-ID EOS
//! resolution (`tokenizer_config.json` + `generation_config.json` + ChatML `<|im_end|>`),
//! zero EOS leakage in JSON/SSE `/v1/chat/completions`, and `ignore_eos: true` bypass.

use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_OK, SF_STEP_PREFILL, SfCore, SfCoreVtableV1, SfStatus,
    SfStepInput, SfStepOutput, SfStepTelemetry, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SchedulerConfig, SpecMode};
use rk_server::{AppState, SchedulerBackend, ServerConfig, build_router};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{Tokenizer, load_from_dir};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::net::TcpListener;
use tokio::sync::{Mutex as AsyncMutex, oneshot};

const TOK_NO: u32 = 2;
const TOK_EX: u32 = 3;
const TOK_IM_START: u32 = 10;
const TOK_IM_END: u32 = 11;
const TOK_ENDOFTEXT: u32 = 12;

static SCRIPTED_LOCK: AsyncMutex<()> = AsyncMutex::const_new(());
static SAW_IM_START_IN_PREFILL: AtomicBool = AtomicBool::new(false);
static STEP_SEQ_POS: AtomicUsize = AtomicUsize::new(0);
static EMIT_SECONDARY_EOS: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn scripted_step(
    core: *mut SfCore,
    step_in: *const SfStepInput,
    step_out: *mut SfStepOutput,
    telemetry: *mut SfStepTelemetry,
) -> SfStatus {
    let base = rk_mock_core::vtable().step.expect("base step");
    let st = unsafe { base(core, step_in, step_out, telemetry) };
    if st != SF_OK || step_in.is_null() || step_out.is_null() {
        return st;
    }
    let sin = unsafe { &*step_in };
    let sout = unsafe { &mut *step_out };
    if sin.mode == SF_STEP_PREFILL && !sin.token_ids.is_null() && sin.total_tokens > 0 {
        let toks = unsafe { std::slice::from_raw_parts(sin.token_ids, sin.total_tokens as usize) };
        if toks.contains(&TOK_IM_START) {
            SAW_IM_START_IN_PREFILL.store(true, Ordering::Release);
        }
        STEP_SEQ_POS.store(0, Ordering::Release);
    }
    if !sout.out_tokens.is_null() && sin.num_slots > 0 {
        let idx = STEP_SEQ_POS.fetch_add(1, Ordering::AcqRel);
        let eos = if EMIT_SECONDARY_EOS.load(Ordering::Acquire) {
            TOK_ENDOFTEXT
        } else {
            TOK_IM_END
        };
        let next_tok = match idx {
            0 => TOK_NO,
            1 => eos,
            _ => TOK_EX,
        };
        unsafe {
            *sout.out_tokens = next_tok;
        }
    }
    SF_OK
}

fn scripted_vtable() -> &'static SfCoreVtableV1 {
    static VT: std::sync::OnceLock<SfCoreVtableV1> = std::sync::OnceLock::new();
    VT.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.step = Some(scripted_step);
        vt
    })
}

struct TempModelDir(PathBuf);

impl TempModelDir {
    fn create(eos_token_json: &str, gen_cfg_json: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rk-server-eos-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(
            dir.join("tokenizer_config.json"),
            format!(
                r#"{{
                    "eos_token": {eos_token_json},
                    "chat_template": null,
                    "added_tokens_decoder": {{
                        "10": {{"content": "<|im_start|>", "special": true}},
                        "11": {{"content": "<|im_end|>", "special": true}},
                        "12": {{"content": "<|endoftext|>", "special": true}}
                    }}
                }}"#
            ),
        )
        .expect("write tokenizer_config.json");
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
        )
        .expect("write chat_template.jinja");
        std::fs::write(dir.join("generation_config.json"), gen_cfg_json)
            .expect("write generation_config.json");
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{
                "version": "1.0",
                "added_tokens": [
                    {"id": 10, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 11, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 12, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "N": 0, "o": 1, "No": 2, "!": 3,
                        "u": 4, "s": 5, "e": 6, "r": 7, "h": 8, "i": 9,
                        "<|im_start|>": 10, "<|im_end|>": 11, "<|endoftext|>": 12,
                        "a": 13, "t": 14, "n": 15, "Ċ": 16
                    },
                    "merges": [["N", "o"]]
                }
            }"#,
        )
        .expect("write tokenizer.json");
        Self(dir)
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct LiveTestServer {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for LiveTestServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

async fn boot_hf_server(model_dir: &TempModelDir) -> LiveTestServer {
    let (tok, tok_cfg) = load_from_dir(&model_dir.0).expect("load_from_dir");
    assert!(tok_cfg.validate_chat_template().is_ok());
    let tokenizer: Arc<dyn Tokenizer> = Arc::from(tok);

    let lib = unsafe { CoreLibrary::from_static(scripted_vtable()) }.expect("scripted lib");
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 16 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    };
    let mut engine_cfg = EngineConfig::from_scheduler(sched_cfg);
    engine_cfg.spec_mode = SpecMode::Off;
    engine_cfg.enable_speculation = false;
    engine_cfg.enable_prefix_cache = false;
    engine_cfg.eos_token_ids = tokenizer.eos_token_ids();

    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 1024,
                ..Default::default()
            },
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            None,
            engine_cfg,
            Arc::clone(&metrics),
        )
        .expect("start backend"),
    );

    let state = AppState::new(
        ServerConfig::new(
            "127.0.0.1:0".to_string(),
            "hf-test-model".to_string(),
            sched_cfg,
        ),
        backend,
        tokenizer,
        tok_cfg,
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
    LiveTestServer {
        addr,
        shutdown: Some(tx),
    }
}

async fn post_json(addr: SocketAddr, path: &str, payload: &str) -> (u16, String) {
    let path = path.to_string();
    let payload = payload.to_string();
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = text.split_once("\r\n\r\n").expect("sep");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status");
        let decoded = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            decode_chunked(body)
        } else {
            body.to_string()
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

fn collect_sse_content_and_finish(body: &str) -> (String, Option<String>) {
    let mut content = String::new();
    let mut finish = None;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let ev: Value = serde_json::from_str(data).expect("sse json");
        if let Some(s) = ev["choices"][0]["delta"]["content"].as_str() {
            content.push_str(s);
        }
        if let Some(f) = ev["choices"][0]["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    (content, finish)
}

#[tokio::test]
async fn chat_completions_stops_cleanly_on_eos_without_leaking_im_end_and_honors_ignore_eos() {
    let _guard = SCRIPTED_LOCK.lock().await;
    SAW_IM_START_IN_PREFILL.store(false, Ordering::Release);
    EMIT_SECONDARY_EOS.store(false, Ordering::Release);

    let dir = TempModelDir::create(r#""<|im_end|>""#, r#"{"eos_token_id": [12, 11]}"#);
    let srv = boot_hf_server(&dir).await;

    // 1. Non-streaming chat completion stops on `<|im_end|>` with clean `"No"` content.
    let req_json = json!({
        "model": "hf-test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (st, body) = post_json(srv.addr, "/v1/chat/completions", &req_json).await;
    assert_eq!(st, 200, "body={body}");
    assert!(
        SAW_IM_START_IN_PREFILL.load(Ordering::Acquire),
        "sibling chat_template.jinja must render ChatML <|im_start|> into prompt tokens"
    );
    let doc: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc["choices"][0]["finish_reason"], "stop");
    assert_eq!(doc["choices"][0]["message"]["content"], "No");
    assert_eq!(doc["usage"]["completion_tokens"], 2);

    // 2. Streaming chat completion also stops on `<|im_end|>` without leaking `<|im_end|>`.
    let req_sse = json!({
        "model": "hf-test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (st, body) = post_json(srv.addr, "/v1/chat/completions", &req_sse).await;
    assert_eq!(st, 200, "body={body}");
    let (stream_content, stream_finish) = collect_sse_content_and_finish(&body);
    assert_eq!(stream_content, "No");
    assert_eq!(stream_finish.as_deref(), Some("stop"));

    // 3. Secondary EOS from `generation_config.json` array (`12` = `<|endoftext|>`) also stops cleanly.
    EMIT_SECONDARY_EOS.store(true, Ordering::Release);
    let (st, body) = post_json(srv.addr, "/v1/chat/completions", &req_json).await;
    assert_eq!(st, 200, "body={body}");
    let doc2: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc2["choices"][0]["finish_reason"], "stop");
    assert_eq!(doc2["choices"][0]["message"]["content"], "No");

    // 4. `ignore_eos: true` bypasses EOS stop and generates full `max_tokens`.
    EMIT_SECONDARY_EOS.store(false, Ordering::Release);
    let req_ignore = json!({
        "model": "hf-test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5,
        "temperature": 0.0,
        "ignore_eos": true,
        "stream": false
    })
    .to_string();
    let (st, body) = post_json(srv.addr, "/v1/chat/completions", &req_ignore).await;
    assert_eq!(st, 200, "body={body}");
    let doc3: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc3["choices"][0]["finish_reason"], "length");
    assert_eq!(doc3["usage"]["completion_tokens"], 5);
    assert_eq!(doc3["choices"][0]["message"]["content"], "No<|im_end|>!!!");
}
