//! Regression tests for P1-S6: strict buffered & streaming tool-call parser parity,
//! raw text preservation on malformed/unclosed blocks, string-aware tag scanning, and
//! rejection of missing or non-object arguments.

use rk_server::{StreamingToolParser, extract_tool_calls};
use serde_json::Value;

#[test]
fn p1_s6_tool_parser_buffered_and_streaming_parity() {
    let cases: Vec<(&str, usize, &str)> = vec![
        (
            r#"before <tool_call>{bad json</tool_call> after"#,
            0,
            r#"before <tool_call>{bad json</tool_call> after"#,
        ),
        (
            r#"prefix <tool_call>{"name":"f","arguments":{"a":1}"#,
            0,
            r#"prefix <tool_call>{"name":"f","arguments":{"a":1}"#,
        ),
        (
            r#"<tool_call>{"name":"no_args"}</tool_call>"#,
            0,
            r#"<tool_call>{"name":"no_args"}</tool_call>"#,
        ),
        (
            r#"<tool_call>{"name":"bad_args","arguments":"nope"}</tool_call>"#,
            0,
            r#"<tool_call>{"name":"bad_args","arguments":"nope"}</tool_call>"#,
        ),
        (
            r#"<tool_call>{"name":"echo","arguments":{"text":"a </tool_call> b"}}</tool_call>"#,
            1,
            "",
        ),
        (
            r#"[TOOL_CALLS][{"name":"ping","arguments":{"k":1}}] done!"#,
            1,
            "done!",
        ),
        (
            "Use [ARGS] and </function> literally in docs.",
            0,
            "Use [ARGS] and </function> literally in docs.",
        ),
        (
            "<function=run><parameter=cmd>ls",
            0,
            "<function=run><parameter=cmd>ls",
        ),
    ];

    for (input, expected_calls, expected_text) in cases {
        let (buf_text, buf_calls) = extract_tool_calls(input, true);
        assert_eq!(
            buf_calls.len(),
            expected_calls,
            "buffered calls for: {input}"
        );
        assert_eq!(buf_text.trim(), expected_text, "buffered text for: {input}");
        if input.contains("a </tool_call> b") {
            let parsed_args: Value =
                serde_json::from_str(&buf_calls[0].function.arguments).unwrap();
            assert_eq!(parsed_args["text"], "a </tool_call> b");
        }

        for chunk_sz in [1usize, 3, 7, input.len().max(1)] {
            let mut parser = StreamingToolParser::new(true);
            let mut streamed_text = String::new();
            let mut streamed_calls = Vec::new();
            let bytes = input.as_bytes();
            let mut pos = 0;
            while pos < bytes.len() {
                let end = (pos + chunk_sz).min(bytes.len());
                let d = parser.push(&input[pos..end]);
                streamed_text.push_str(&d.content);
                streamed_calls.extend(d.tool_calls.into_iter().map(|(_, c)| c));
                pos = end;
            }
            let d_fin = parser.finish();
            streamed_text.push_str(&d_fin.content);
            streamed_calls.extend(d_fin.tool_calls.into_iter().map(|(_, c)| c));

            assert_eq!(
                streamed_calls.len(),
                buf_calls.len(),
                "chunk={chunk_sz} input={input}"
            );
            for (sc, bc) in streamed_calls.iter().zip(buf_calls.iter()) {
                assert_eq!(sc.function.name, bc.function.name);
                assert_eq!(sc.function.arguments, bc.function.arguments);
            }
            assert_eq!(
                streamed_text.trim(),
                buf_text.trim(),
                "chunk={chunk_sz} input={input}"
            );
        }
    }
}
