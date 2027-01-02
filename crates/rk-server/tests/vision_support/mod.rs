#![allow(dead_code)]
//! Shared fixtures for HTTP vision-ingress integration tests.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rk_abi::{
    CoreCreateConfig, CoreLibrary, SF_CORE_CAP_VISION_ENCODE, SF_OK, SfCore, SfCoreVtableV1,
    SfModelDesc, SfStatus, SfVisionInput, SfVisionSpan, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{EngineConfig, SchedulerConfig};
use rk_server::{AppState, SchedulerBackend, ServerConfig, build_router};
use rk_telemetry::MetricsRegistry;
use rk_tokenizer::{MockTokenizer, Tokenizer, TokenizerConfig};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::net::TcpListener;
use tokio::sync::{Mutex as AsyncMutex, oneshot};

#[derive(Debug, Clone)]
pub struct CapturedVision {
    pub dtype: u32,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub insert_token_pos: u32,
    pub data: Vec<u8>,
}

pub static CAPTURED: Mutex<Vec<CapturedVision>> = Mutex::new(Vec::new());
pub static CAPTURE_TEST_LOCK: AsyncMutex<()> = AsyncMutex::const_new(());

unsafe extern "C" fn text_only_describe(
    core: *const SfCore,
    out_desc: *mut SfModelDesc,
) -> SfStatus {
    let base = rk_mock_core::vtable().core_describe.expect("base describe");
    let st = unsafe { base(core, out_desc) };
    if st == SF_OK && !out_desc.is_null() {
        let desc = unsafe { &mut *out_desc };
        desc.core_cap_flags &= !SF_CORE_CAP_VISION_ENCODE;
    }
    st
}

pub fn text_only_vtable() -> &'static SfCoreVtableV1 {
    static VT: OnceLock<SfCoreVtableV1> = OnceLock::new();
    VT.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.core_describe = Some(text_only_describe);
        vt.vision_encode = None;
        vt.vision_span_free = None;
        vt
    })
}

unsafe extern "C" fn capturing_vision_encode(
    core: *mut SfCore,
    input: *const SfVisionInput,
    out_span: *mut *mut SfVisionSpan,
) -> SfStatus {
    if !input.is_null() {
        let inp = unsafe { &*input };
        let data = if inp.data_bytes > 0 && !inp.data.is_null() {
            let len = usize::try_from(inp.data_bytes).unwrap_or(0);
            unsafe { std::slice::from_raw_parts(inp.data.cast::<u8>(), len) }.to_vec()
        } else {
            Vec::new()
        };
        CAPTURED.lock().unwrap().push(CapturedVision {
            dtype: inp.dtype,
            width: inp.width,
            height: inp.height,
            channels: inp.channels,
            insert_token_pos: inp.insert_token_pos,
            data,
        });
    }
    let base = rk_mock_core::vtable()
        .vision_encode
        .expect("base vision_encode");
    unsafe { base(core, input, out_span) }
}

pub fn capturing_vtable() -> &'static SfCoreVtableV1 {
    static VT: OnceLock<SfCoreVtableV1> = OnceLock::new();
    VT.get_or_init(|| {
        let mut vt = *rk_mock_core::vtable();
        vt.vision_encode = Some(capturing_vision_encode);
        vt
    })
}

pub struct TestServer {
    pub addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

pub async fn spawn_server(vtable: &'static SfCoreVtableV1) -> TestServer {
    let lib = unsafe { CoreLibrary::from_static(vtable) }.expect("core vtable");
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
    engine_cfg.eos_token_ids = vec![Tokenizer::eos_token_id(&MockTokenizer)];
    let backend = Arc::new(
        SchedulerBackend::start(
            lib,
            CoreCreateConfig::default(),
            WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            },
            None,
            engine_cfg,
            Arc::clone(&metrics),
        )
        .expect("start scheduler backend"),
    );
    let tokenizer = Arc::new(MockTokenizer);
    let cfg = ServerConfig::new(
        "127.0.0.1:0".to_string(),
        "mock-reference-0.1b".to_string(),
        sched_cfg,
    );
    let state = AppState::new(cfg, backend, tokenizer, TokenizerConfig::default(), metrics);
    let router = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    TestServer {
        addr,
        shutdown: Some(tx),
    }
}

pub async fn get_json(addr: SocketAddr, path: &str) -> (u16, Value) {
    let resp = reqwest::Client::new()
        .get(format!("http://{addr}{path}"))
        .send()
        .await
        .expect("GET request");
    let status = resp.status().as_u16();
    let text = resp.text().await.expect("GET body");
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

pub async fn post_json(addr: SocketAddr, path: &str, body: &Value) -> (u16, Value) {
    let resp = reqwest::Client::new()
        .post(format!("http://{addr}{path}"))
        .json(body)
        .send()
        .await
        .expect("POST request");
    let status = resp.status().as_u16();
    let text = resp.text().await.expect("POST body");
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

pub fn png_bytes(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&[0, 0, 0, 0]);
    let payload = color.repeat(4);
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&payload);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out
}

pub fn data_uri(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", STANDARD.encode(bytes))
}

pub fn image_request(url: String) -> Value {
    json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": url}}
        ]}],
        "max_tokens": 4,
        "temperature": 0.0
    })
}

pub async fn spawn_fixture_http(png: Vec<u8>) -> SocketAddr {
    let app = axum::Router::new()
        .route(
            "/img.png",
            axum::routing::get(
                |axum::extract::State(body): axum::extract::State<Arc<Vec<u8>>>| async move {
                    (
                        [(axum::http::header::CONTENT_TYPE, "image/png")],
                        body.as_ref().clone(),
                    )
                },
            ),
        )
        .route(
            "/text",
            axum::routing::get(|| async {
                (
                    [(axum::http::header::CONTENT_TYPE, "text/plain")],
                    "not an image",
                )
            }),
        )
        .route(
            "/missing",
            axum::routing::get(|| async { axum::http::StatusCode::NOT_FOUND }),
        )
        .with_state(Arc::new(png));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fixture");
    let addr = listener.local_addr().expect("fixture addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}
