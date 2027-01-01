//! HTTP multimodal `image_url` URL-fetch, safe-limit, multi-image, and SSE tests.

mod vision_support;

use serde_json::{Value, json};
use vision_support::{
    CAPTURE_TEST_LOCK, CAPTURED, capturing_vtable, data_uri, image_request, png_bytes, post_json,
    spawn_fixture_http, spawn_server,
};

#[tokio::test]
async fn vision_core_fetches_http_url_and_enforces_safe_limits() {
    let _guard = CAPTURE_TEST_LOCK.lock().await;
    CAPTURED.lock().unwrap().clear();
    let srv = spawn_server(capturing_vtable()).await;
    let img = png_bytes(5, 4, [10, 20, 30]);
    let fixture = spawn_fixture_http(img.clone()).await;

    let req = image_request(format!("http://{fixture}/img.png"));
    let (st, body) = post_json(srv.addr, "/v1/chat/completions", &req).await;
    assert_eq!(st, 200, "body={body}");
    let captured = CAPTURED.lock().unwrap().clone();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].data, img);
    assert_eq!(
        (captured[0].width, captured[0].height, captured[0].channels),
        (5, 4, 3)
    );

    CAPTURED.lock().unwrap().clear();
    let img2 = png_bytes(2, 3, [40, 50, 60]);
    let multi = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_uri(&img)}},
            {"type": "text", "text": "middle"},
            {"type": "image_url", "image_url": {"url": data_uri(&img2)}}
        ]}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let (st, body) = post_json(srv.addr, "/v1/chat/completions", &multi).await;
    assert_eq!(st, 200, "multi={body}");
    let captured = CAPTURED.lock().unwrap().clone();
    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0].data, img);
    assert_eq!(captured[1].data, img2);
    assert!(captured[0].insert_token_pos < captured[1].insert_token_pos);

    let cases = [
        (
            "http://127.0.0.1:1/unreachable.png".to_string(),
            "failed to fetch",
        ),
        (format!("http://{fixture}/text"), "Content-Type"),
        (format!("http://{fixture}/missing"), "HTTP 404"),
        (
            "file:///etc/passwd".to_string(),
            "data: URI or an http(s) URL",
        ),
        (
            "data:image/svg+xml;base64,AA==".to_string(),
            "unsupported image media type",
        ),
        ("data:image/png;base64,!!!".to_string(), "invalid base64"),
        (
            "data:image/png;base64,AA==".to_string(),
            "not a supported PNG",
        ),
    ];
    for (url, needle) in cases {
        let req = image_request(url.clone());
        let (st, err) = post_json(srv.addr, "/v1/chat/completions", &req).await;
        assert_eq!(st, 400, "url={url} err={err}");
        let msg = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains(needle),
            "url={url} expected {needle:?} in {msg:?}"
        );
    }

    let parts: Vec<Value> = (0..9)
        .map(|_| json!({"type": "image_url", "image_url": {"url": data_uri(&img)}}))
        .collect();
    let too_many = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": parts}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let (st, err) = post_json(srv.addr, "/v1/chat/completions", &too_many).await;
    assert_eq!(st, 400, "err={err}");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("at most")
    );

    let bad_detail = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_uri(&img), "detail": "huge"}}
        ]}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let (st, err) = post_json(srv.addr, "/v1/chat/completions", &bad_detail).await;
    assert_eq!(st, 400, "err={err}");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("detail")
    );
}

#[tokio::test]
async fn vision_core_streams_sse_with_image_url() {
    let _guard = CAPTURE_TEST_LOCK.lock().await;
    CAPTURED.lock().unwrap().clear();
    let srv = spawn_server(capturing_vtable()).await;
    let img = png_bytes(2, 2, [1, 2, 3]);
    let req = json!({
        "model": "mock-reference-0.1b",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_uri(&img)}}
        ]}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": true
    });
    let resp = reqwest::Client::new()
        .post(format!("http://{}/v1/chat/completions", srv.addr))
        .json(&req)
        .send()
        .await
        .expect("POST stream");
    assert_eq!(resp.status().as_u16(), 200);
    let text = resp.text().await.expect("SSE body");
    assert!(
        text.contains("data: ") && text.contains("[DONE]"),
        "sse={text}"
    );
    assert_eq!(CAPTURED.lock().unwrap().len(), 1);
}
