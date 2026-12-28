//! Runnable Ports & Adapters example swapping every shell port on `subframe::Server::builder`.
//!
//! Run with: `cargo run -p subframe --example custom_adapters`

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use subframe::abi::AbiError;
use subframe::ports::{
    AdmissionContext, ChatFormatOptions, ChatMessage, CoreSource, DecodeRoute, DecodeRouteContext,
    DraftWidthContext, KvSlotSpillOps, KvSpillRecord, KvSpillStore, KvTier, OutputCodec,
    OutputCodecStream, OutputParseConfig, OutputStreamDelta, PromptFormatter, SchedulerPolicy,
    ThinkTags, Tokenizer, TokenizerConfig, TokenizerError, WaitingCandidate,
};
use subframe::{Server, SpecMode};
use tokio::net::TcpListener;

/// Custom Tokenizer Port adapter (simple deterministic ASCII byte tokenizer).
struct AsciiByteTokenizer;

impl Tokenizer for AsciiByteTokenizer {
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
                out.push_str(&format!("tok{}", id % 100));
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

/// Custom Prompt Formatter Port adapter (non-Jinja structured prompt framing).
struct BracketPromptFormatter;

impl PromptFormatter for BracketPromptFormatter {
    fn format_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatFormatOptions,
        _config: &TokenizerConfig,
    ) -> Result<String, TokenizerError> {
        let mut out = String::new();
        for msg in messages {
            out.push_str(&format!("[{}]{}[/{}]\n", msg.role, msg.content, msg.role));
        }
        if options.add_generation_prompt {
            out.push_str("[assistant]");
        }
        Ok(out)
    }
}

/// Custom Output / Tool & Reasoning Codec Port adapter tagging visible output.
struct TaggedOutputCodec;

struct TaggedStream {
    prefix_emitted: bool,
}

impl OutputCodecStream for TaggedStream {
    fn push(&mut self, piece: &str) -> OutputStreamDelta {
        let mut content = String::new();
        if !self.prefix_emitted && !piece.is_empty() {
            content.push_str("[adapter] ");
            self.prefix_emitted = true;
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

impl OutputCodec for TaggedOutputCodec {
    fn supports_thinking(&self, _think_tags: Option<&ThinkTags>) -> bool {
        false
    }

    fn new_stream(&self, _cfg: &OutputParseConfig<'_>) -> Box<dyn OutputCodecStream> {
        Box::new(TaggedStream {
            prefix_emitted: false,
        })
    }
}

/// Custom KV Spill / Prefix Store Port adapter delegating to core hooks while counting events.
struct CountingSpillStore {
    spills: AtomicUsize,
    restores: AtomicUsize,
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
}

/// Custom zero-allocation Scheduler / Speculation Policy Port adapter (shortest-prompt-first).
struct ShortestFirstPolicy {
    route_calls: AtomicUsize,
}

impl SchedulerPolicy for ShortestFirstPolicy {
    fn select_next_admission(
        &self,
        ctx: &AdmissionContext,
        candidates: &[WaitingCandidate],
    ) -> Option<usize> {
        candidates
            .iter()
            .filter(|c| {
                ctx.active_count == 0
                    || ctx.active_context_tokens + c.prompt_tokens <= ctx.max_context_tokens
            })
            .min_by_key(|c| c.prompt_tokens)
            .map(|c| c.index)
    }

    fn select_decode_route(&self, ctx: &DecodeRouteContext) -> DecodeRoute {
        self.route_calls.fetch_add(1, Ordering::Relaxed);
        if ctx.temperature > 0.0 {
            DecodeRoute::Sampled
        } else {
            DecodeRoute::Plain
        }
    }

    fn select_draft_width(&self, ctx: &DraftWidthContext) -> u32 {
        ctx.default_width.min(4)
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Model Core & KV Port (opaque slot layout behind C11 SfCoreVtableV1)
    // SAFETY: `rk_mock_core::vtable()` conforms to `include/subframe_core.h` v1.
    let core = unsafe { CoreSource::from_static_vtable(rk_mock_core::vtable()) }?;

    let spill_store = Arc::new(CountingSpillStore {
        spills: AtomicUsize::new(0),
        restores: AtomicUsize::new(0),
    });
    let policy = Arc::new(ShortestFirstPolicy {
        route_calls: AtomicUsize::new(0),
    });

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let running = Server::builder(core)
        .model_name("custom-adapters-demo")
        .max_batch_size(4)
        .max_context_tokens(1024)
        .spec_mode(SpecMode::Auto)
        .tokenizer(Arc::new(AsciiByteTokenizer), TokenizerConfig::default())
        .prompt_formatter(Arc::new(BracketPromptFormatter))
        .output_codec(Arc::new(TaggedOutputCodec))
        .kv_spill_store(Arc::clone(&spill_store) as Arc<dyn KvSpillStore>)
        .scheduler_policy(Arc::clone(&policy) as Arc<dyn SchedulerPolicy>)
        .build()?
        .spawn_on(listener)?;

    let addr = running.local_addr();
    let payload = json!({
        "model": "custom-adapters-demo",
        "messages": [{"role": "user", "content": "hello ports"}],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();

    let response = tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr)?;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes())?;
        let mut raw = String::new();
        stream.read_to_string(&mut raw)?;
        Ok::<String, std::io::Error>(raw)
    })
    .await??;

    let (_, body) = response.split_once("\r\n\r\n").unwrap_or(("", &response));
    let doc: Value = serde_json::from_str(body)?;
    println!(
        "assistant content: {} (route_calls={}, spills={}, restores={})",
        doc["choices"][0]["message"]["content"],
        policy.route_calls.load(Ordering::Relaxed),
        spill_store.spills.load(Ordering::Relaxed),
        spill_store.restores.load(Ordering::Relaxed),
    );

    running.shutdown().await?;
    Ok(())
}
