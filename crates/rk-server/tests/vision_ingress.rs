//! HTTP multimodal `image_url` ingress tests: text-only fail-closed, vision ABI payload
//! delivery, and prefix-cache hit/miss parity.

mod vision_support;

use rk_abi::SF_DTYPE_U8;
use rk_tokenizer::{MockTokenizer, Tokenizer};
use serde_json::json;
use vision_support::{
    CAPTURE_TEST_LOCK, CAPTURED, capturing_vtable, data_uri, get_json, png_bytes, post_json,
    spawn_server, text_only_vtable,
};

#[tokio::test]
async fn text_only_core_fails_closed_and_preserves_prefix_cache() {
    let srv = spawn_server(text_only_vtable()).await;
    let (st, models) = get_json(srv.addr, "/v1/models").await;
    assert_eq!(st, 200);
    assert_eq!(models["data"][0]["capabilities"]["vision"], false);

    let shared = "shared repository digest token ".repeat(24);
    let cold_user = format!("{shared} turn1");
    let cold_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, cold) = post_json(srv.addr, "/v1/chat/completions", &cold_req).await;
    assert_eq!(st, 200, "cold={cold}");
    let reply1 = cold["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let prompt_tokens = cold["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 32);

    let warm_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": "Follow-up coding check."}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, warm) = post_json(srv.addr, "/v1/chat/completions", &warm_req).await;
    assert_eq!(st, 200, "warm={warm}");
    let cached_before = warm["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(cached_before > 0);

    let img_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": [
                {"type": "text", "text": &cold_user},
                {"type": "image_url", "image_url": {"url": data_uri(&png_bytes(4, 4, [1, 2, 3]))}}
            ]}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, err) = post_json(srv.addr, "/v1/chat/completions", &img_req).await;
    assert_eq!(st, 400, "expected 400 for text-only core, got {st}: {err}");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    let msg = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("image_url") && msg.contains("SF_CORE_CAP_VISION_ENCODE"),
        "msg={msg}"
    );

    let url_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://127.0.0.1:1/unreachable.png"}}
        ]}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let (st, err) = post_json(srv.addr, "/v1/chat/completions", &url_req).await;
    assert_eq!(st, 400, "url err={err}");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("SF_CORE_CAP_VISION_ENCODE")
    );

    let post_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": "Post-image follow-up check."}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, post) = post_json(srv.addr, "/v1/chat/completions", &post_req).await;
    assert_eq!(st, 200, "post={post}");
    let cached_after = post["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        cached_after >= cached_before,
        "prefix cache broken (before={cached_before}, after={cached_after})"
    );
    let (st, load) = get_json(srv.addr, "/v1/load").await;
    assert_eq!(st, 200);
    assert_eq!(load["running"], 0);
}

#[tokio::test]
async fn vision_core_accepts_image_url_and_preserves_prefix_cache_parity() {
    let _guard = CAPTURE_TEST_LOCK.lock().await;
    CAPTURED.lock().unwrap().clear();
    let srv = spawn_server(capturing_vtable()).await;
    let (st, models) = get_json(srv.addr, "/v1/models").await;
    assert_eq!(st, 200);
    assert_eq!(models["data"][0]["capabilities"]["vision"], true);

    let img_a = png_bytes(3, 2, [220, 30, 30]);
    let img_b = png_bytes(3, 2, [30, 80, 220]);
    let uri_a = data_uri(&img_a);
    let uri_b = data_uri(&img_b);

    let shared = "shared repository digest token ".repeat(24);
    let cold_user = format!("{shared} turn1");
    let base_msgs = json!([
        {"role": "system", "content": "Concise assistant."},
        {"role": "user", "content": &cold_user}
    ]);
    let turn1_req = json!({
        "model": "mock-reference-0.1b",
        "messages": base_msgs,
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, turn1) = post_json(srv.addr, "/v1/chat/completions", &turn1_req).await;
    assert_eq!(st, 200, "turn1={turn1}");
    let reply1 = turn1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let turn1_pt = turn1["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(turn1_pt > 32);

    let turn2_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": "Follow-up coding check."}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, turn2) = post_json(srv.addr, "/v1/chat/completions", &turn2_req).await;
    assert_eq!(st, 200, "turn2={turn2}");
    let cached_before = turn2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(cached_before > 0);

    let pre = "Attached image: inspect carefully.";
    let post = "Post-image rubric: state the dominant color.";
    let turn3_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": [
                {"type": "text", "text": pre},
                {"type": "image_url", "image_url": {"url": &uri_a, "detail": "auto"}},
                {"type": "text", "text": post}
            ]}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, turn3) = post_json(srv.addr, "/v1/chat/completions", &turn3_req).await;
    assert_eq!(st, 200, "turn3={turn3}");
    let turn3_pt = turn3["usage"]["prompt_tokens"].as_u64().unwrap();
    let turn3_cached = turn3["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        turn3_cached >= turn1_pt,
        "turn3 cached={turn3_cached} < turn1_pt={turn1_pt}"
    );
    let reply3 = turn3["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    let expected_prefix = format!(
        "<|im_start|>system\nConcise assistant.<|im_end|>\n<|im_start|>user\n{cold_user}<|im_end|>\n<|im_start|>assistant\n{reply1}<|im_end|>\n<|im_start|>user\n{pre} "
    );
    let expected_pos = MockTokenizer.encode(&expected_prefix).len();
    let captured = CAPTURED.lock().unwrap().clone();
    assert_eq!(captured.len(), 1, "captured={captured:?}");
    let cap = &captured[0];
    assert_eq!(cap.dtype, SF_DTYPE_U8);
    assert_eq!((cap.width, cap.height, cap.channels), (3, 2, 3));
    assert_eq!(cap.data, img_a);
    assert_eq!(cap.insert_token_pos as usize, expected_pos);
    assert!((cap.insert_token_pos as u64) < turn3_pt);

    let turn4_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": [
                {"type": "text", "text": pre},
                {"type": "image_url", "image_url": {"url": &uri_a, "detail": "auto"}},
                {"type": "text", "text": post}
            ]},
            {"role": "assistant", "content": &reply3},
            {"role": "user", "content": "Follow-up note: confirm in one short sentence."}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, turn4) = post_json(srv.addr, "/v1/chat/completions", &turn4_req).await;
    assert_eq!(st, 200, "turn4={turn4}");
    let turn4_cached = turn4["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        turn4_cached >= turn3_pt,
        "turn4 cached={turn4_cached} < turn3_pt={turn3_pt}"
    );
    assert_eq!(
        CAPTURED.lock().unwrap().len(),
        1,
        "turn4 must reuse cached image span"
    );

    let turn5_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": [
                {"type": "text", "text": pre},
                {"type": "image_url", "image_url": {"url": &uri_b, "detail": "auto"}},
                {"type": "text", "text": post}
            ]}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, turn5) = post_json(srv.addr, "/v1/chat/completions", &turn5_req).await;
    assert_eq!(st, 200, "turn5={turn5}");
    let turn5_pt = turn5["usage"]["prompt_tokens"].as_u64().unwrap();
    let turn5_cached = turn5["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        turn5_cached < expected_pos as u64,
        "different image reused stale image KV (cached={turn5_cached}, image_pos={expected_pos})"
    );
    assert!(turn5_cached < turn3_pt);
    assert!(turn5_pt > turn5_cached);
    let captured = CAPTURED.lock().unwrap().clone();
    assert_eq!(captured.len(), 2, "captured={captured:?}");
    assert_eq!(captured[1].data, img_b);
    assert_eq!(captured[1].insert_token_pos as usize, expected_pos);

    let turn6_req = json!({
        "model": "mock-reference-0.1b",
        "messages": [
            {"role": "system", "content": "Concise assistant."},
            {"role": "user", "content": &cold_user},
            {"role": "assistant", "content": &reply1},
            {"role": "user", "content": "Follow-up coding check."},
            {"role": "assistant", "content": "Confirmed."},
            {"role": "user", "content": "Post-image text turn: confirm in one short sentence."}
        ],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let (st, turn6) = post_json(srv.addr, "/v1/chat/completions", &turn6_req).await;
    assert_eq!(st, 200, "turn6={turn6}");
    let turn6_cached = turn6["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        turn6_cached >= cached_before,
        "image request broke text prefix cache (before={cached_before}, turn6={turn6_cached})"
    );
}
