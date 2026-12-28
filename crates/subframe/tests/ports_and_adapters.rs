//! End-to-end integration test proving all five SubFrame Ports & Adapters can be swapped
//! simultaneously via `subframe::Server::builder(core)` against real HTTP/SSE requests.

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use subframe::abi::AbiError;
use subframe::ports::{
    AdmissionContext, ChatFormatOptions, ChatMessage, CoreSource, DecodeRoute, DecodeRouteContext,
    DraftWidthContext, KvBudget, KvSlotSpillOps, KvSpillRecord, KvSpillStore, KvTier, OutputCodec,
    OutputCodecStream, OutputParseConfig, OutputStreamDelta, PromptFormatter, SchedulerPolicy,
    ThinkTags, Tokenizer, TokenizerConfig, TokenizerError, WaitingCandidate,
};
use subframe::{Server, SpecMode};
use tokio::net::TcpListener;

struct PrintableByteTokenizer;

impl Tokenizer for PrintableByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let mut out = String::new();
        for &id in tokens {
            if let Ok(byte) = u8::try_from(id)
                && (byte.is_ascii_graphic() || byte == b' ')
            {
                out.push(byte as char);
            } else {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&format!("t{}", id % 97));
            }
        }
        out
    }

    fn vocab_size(&self) -> usize {
        32_768
    }

    fn eos_token_id(&self) -> u32 {
        32_767
    }
}

struct CustomFormatter;

impl PromptFormatter for CustomFormatter {
    fn validate(&self, _config: &TokenizerConfig) -> Result<(), TokenizerError> {
        Ok(())
    }

    fn format_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatFormatOptions,
        _config: &TokenizerConfig,
    ) -> Result<String, TokenizerError> {
        let mut s = String::from("<custom>");
        for m in messages {
            s.push_str(&format!("{}:{}|", m.role, m.content));
        }
        if options.add_generation_prompt {
            s.push_str("assistant:");
        }
        Ok(s)
    }
}

struct PrefixTagCodec;

struct PrefixTagStream {
    tagged: bool,
}

impl OutputCodecStream for PrefixTagStream {
    fn push(&mut self, piece: &str) -> OutputStreamDelta {
        let mut content = String::new();
        if !self.tagged && !piece.is_empty() {
            content.push_str("ADAPTER::");
            self.tagged = true;
        }
        content.push_str(piece);
        OutputStreamDelta {
            reasoning: String::new(),
            content,
            tool_calls: Vec::new(),
        }
    }

    fn finish(&mut self) -> OutputStreamDelta {
        OutputStreamDelta::default()
    }

    fn has_tool_calls(&self) -> bool {
        false
    }
}

impl OutputCodec for PrefixTagCodec {
    fn supports_thinking(&self, _think_tags: Option<&ThinkTags>) -> bool {
        true
    }

    fn new_stream(&self, _cfg: &OutputParseConfig<'_>) -> Box<dyn OutputCodecStream> {
        Box::new(PrefixTagStream { tagged: false })
    }
}

#[derive(Default)]
struct CountingSpillStore {
    spills: AtomicUsize,
    restores: AtomicUsize,
    evicts: AtomicUsize,
}

impl KvSpillStore for CountingSpillStore {
    fn spill(
        &self,
        record: &KvSpillRecord<'_>,
        _target_tier: KvTier,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        self.spills.fetch_add(1, Ordering::Relaxed);
        core_ops.core_slot_spill(record.slot_id)
    }

    fn restore(
        &self,
        record: &KvSpillRecord<'_>,
        core_ops: &mut dyn KvSlotSpillOps,
    ) -> Result<(), AbiError> {
        self.restores.fetch_add(1, Ordering::Relaxed);
        core_ops.core_slot_restore(record.slot_id)
    }

    fn on_evict(&self, _record: &KvSpillRecord<'_>) {
        self.evicts.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct CountingPolicy {
    admissions: AtomicUsize,
    decode_routes: AtomicUsize,
}

impl SchedulerPolicy for CountingPolicy {
    fn select_next_admission(
        &self,
        ctx: &AdmissionContext,
        candidates: &[WaitingCandidate],
    ) -> Option<usize> {
        self.admissions.fetch_add(1, Ordering::Relaxed);
        let first = candidates.first()?;
        if ctx.active_count > 0
            && ctx.active_context_tokens + first.prompt_tokens > ctx.max_context_tokens
        {
            return None;
        }
        Some(first.index)
    }

    fn select_decode_route(&self, ctx: &DecodeRouteContext) -> DecodeRoute {
        self.decode_routes.fetch_add(1, Ordering::Relaxed);
        if ctx.temperature > 0.0 {
            DecodeRoute::Sampled
        } else {
            DecodeRoute::Plain
        }
    }

    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width.min(2)
    }
}

async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String) {
    let method = method.to_string();
    let path = path.to_string();
    let payload = body.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).expect("connect");
        let req = match payload {
            Some(ref p) => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{p}",
                p.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).expect("write");
        let mut raw = String::new();
        stream.read_to_string(&mut raw).expect("read");
        let (head, body_part) = raw.split_once("\r\n\r\n").expect("http framing");
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .expect("status");
        let decoded = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            let mut rest = body_part;
            let mut out = String::new();
            while let Some((hex, tail)) = rest.split_once("\r\n") {
                let len = usize::from_str_radix(hex.trim(), 16).unwrap_or(0);
                if len == 0 {
                    break;
                }
                out.push_str(&tail[..len]);
                rest = tail[len..].strip_prefix("\r\n").unwrap_or(&tail[len..]);
            }
            out
        } else {
            body_part.to_string()
        };
        (status, decoded)
    })
    .await
    .expect("http task")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_five_ports_swap_cleanly_end_to_end_over_http() {
    // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
    let core = unsafe { CoreSource::from_static_vtable(rk_mock_core::vtable()) }.expect("mock");
    let spill_store = Arc::new(CountingSpillStore::default());
    let policy = Arc::new(CountingPolicy::default());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let running = Server::builder(core)
        .model_name("ports-e2e-model")
        .max_batch_size(8)
        .max_context_tokens(2048)
        .spec_mode(SpecMode::Auto)
        // Tight device_bytes budget forces prefix #1 to spill into host_ram when prefix #2 caches.
        .kv_budget(KvBudget {
            device_bytes: 64 * 1024,
            host_ram_bytes: 16 << 20,
            nvme_bytes: 0,
        })
        .tokenizer(
            Arc::new(PrintableByteTokenizer),
            TokenizerConfig::without_template(),
        )
        .prompt_formatter(Arc::new(CustomFormatter))
        .output_codec(Arc::new(PrefixTagCodec))
        .kv_spill_store(Arc::clone(&spill_store) as Arc<dyn KvSpillStore>)
        .scheduler_policy(Arc::clone(&policy) as Arc<dyn SchedulerPolicy>)
        .build()
        .expect("build server with custom adapters")
        .spawn_on(listener)
        .expect("spawn server");

    let addr = running.local_addr();

    // 1. `/v1/models` advertises custom OutputCodec thinking support.
    let (status, models) = http_request(addr, "GET", "/v1/models", None).await;
    assert_eq!(status, 200);
    let models_doc: Value = serde_json::from_str(&models).expect("models json");
    assert_eq!(
        models_doc["data"][0]["capabilities"]["thinking_switch"],
        true
    );

    // 2. `/tokenize` uses custom Tokenizer + PromptFormatter.
    let tok_body = json!({"messages": [{"role": "user", "content": "abc"}]}).to_string();
    let (status, tok_res) = http_request(addr, "POST", "/tokenize", Some(&tok_body)).await;
    assert_eq!(status, 200, "unexpected tok response: {tok_res}");
    let tok_doc: Value = serde_json::from_str(&tok_res).expect("tok json");
    assert_eq!(
        tok_doc["tokens"],
        json!(PrintableByteTokenizer.encode("<custom>user:abc|assistant:"))
    );

    // 3. Buffered chat #1 triggers custom PromptFormatter, SchedulerPolicy, and OutputCodec.
    let prompt_a = "alpha ".repeat(120);
    let req_a = json!({
        "model": "ports-e2e-model",
        "messages": [{"role": "user", "content": prompt_a}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, res_a) = http_request(addr, "POST", "/v1/chat/completions", Some(&req_a)).await;
    assert_eq!(status, 200, "unexpected chat A: {res_a}");
    let doc_a: Value = serde_json::from_str(&res_a).expect("chat A json");
    assert!(
        doc_a["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .starts_with("ADAPTER::"),
        "expected custom OutputCodec prefix in buffered response: {doc_a}"
    );

    // 4. Buffered chat #2 with a distinct long prompt triggers KvSpillStore::spill on prompt A.
    let prompt_b = "bravo ".repeat(120);
    let req_b = json!({
        "model": "ports-e2e-model",
        "messages": [{"role": "user", "content": prompt_b}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (status, res_b) = http_request(addr, "POST", "/v1/chat/completions", Some(&req_b)).await;
    assert_eq!(status, 200, "unexpected chat B: {res_b}");

    // 5. Streaming chat repeating prompt A triggers KvSpillStore::restore + custom OutputCodec SSE.
    let req_a_stream = json!({
        "model": "ports-e2e-model",
        "messages": [{"role": "user", "content": prompt_a}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (status, sse_body) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&req_a_stream)).await;
    assert_eq!(status, 200, "unexpected SSE: {sse_body}");
    assert!(
        sse_body.contains("ADAPTER::"),
        "SSE missing adapter tag: {sse_body}"
    );
    assert!(sse_body.contains("data: [DONE]"));

    assert!(policy.admissions.load(Ordering::Relaxed) >= 3);
    assert!(policy.decode_routes.load(Ordering::Relaxed) >= 3);
    assert!(
        spill_store.spills.load(Ordering::Relaxed) >= 1,
        "expected custom KvSpillStore::spill to run under tight device budget"
    );
    assert!(
        spill_store.restores.load(Ordering::Relaxed) >= 1,
        "expected custom KvSpillStore::restore to run on repeated spilled prompt"
    );

    running.shutdown().await.expect("clean shutdown");
}
