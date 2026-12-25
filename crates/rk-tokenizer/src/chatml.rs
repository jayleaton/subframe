//! ChatML prompt formatter supporting both standard JSON `<tool_call>` and
//! XML `<function=...><parameter=...>` tool-call template dialects.

use crate::chat_template::{ChatFormatOptions, ChatMessage, TokenizerConfig, ToolCallRef};
use serde_json::Value;

pub(crate) fn render_chatml_prompt(
    out: &mut String,
    messages: &[ChatMessage],
    options: &ChatFormatOptions,
    config: &TokenizerConfig,
) {
    let xml_fn = config.xml_function_tool_calls;
    let mut start_idx = 0usize;
    if let Some(tools_json) = &options.tools_json {
        out.push_str("<|im_start|>system\n");
        if let Some(first) = messages.first()
            && first.role == "system"
        {
            if !first.content.is_empty() {
                out.push_str(&first.content);
                out.push_str("\n\n");
            }
            start_idx = 1;
        }
        append_chatml_tools_block(out, tools_json, xml_fn, options.tool_choice_required);
        out.push_str("<|im_end|>\n");
    }

    let mut i = start_idx;
    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == "tool" {
            if xml_fn {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&msg.content);
                out.push_str("\n<|im_end|>\n");
                i += 1;
            } else {
                out.push_str("<|im_start|>user\n");
                let mut first_resp = true;
                while i < messages.len() && messages[i].role == "tool" {
                    if !first_resp {
                        out.push('\n');
                    }
                    out.push_str("<tool_response>\n");
                    out.push_str(&messages[i].content);
                    out.push_str("\n</tool_response>");
                    first_resp = false;
                    i += 1;
                }
                out.push_str("<|im_end|>\n");
            }
            continue;
        }

        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        if !msg.content.is_empty() {
            out.push_str(&msg.content);
        }
        if !msg.tool_calls.is_empty() {
            let mut need_nl = !msg.content.is_empty();
            for tc in &msg.tool_calls {
                if need_nl {
                    out.push('\n');
                }
                if xml_fn {
                    append_chatml_xml_tool_call(out, tc);
                } else {
                    append_chatml_json_tool_call(out, tc);
                }
                need_nl = true;
            }
        }
        out.push_str("<|im_end|>\n");
        i += 1;
    }

    if options.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if options.enable_thinking == Some(false) {
            out.push_str("<think>\n\n</think>\n");
        }
    }
}

fn append_chatml_tools_block(
    out: &mut String,
    tools_json: &str,
    xml_fn: bool,
    tool_choice_required: bool,
) {
    out.push_str(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(tools_json) {
        for item in &items {
            if let Ok(line) = serde_json::to_string(item) {
                out.push_str(&line);
                out.push('\n');
            }
        }
    } else {
        out.push_str(tools_json.trim());
        out.push('\n');
    }
    if xml_fn {
        out.push_str(
            "</tools>\n\n\
             If you choose to call a function, use exactly this format:\n\
             <tool_call>\n\
             <function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );
    } else {
        out.push_str(
            "</tools>\n\n\
             For each function call, return a json object with function name and arguments within \
             <tool_call></tool_call> XML tags:\n\
             <tool_call>\n\
             {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
             </tool_call>",
        );
    }
    if tool_choice_required {
        out.push_str("\n\nYou must call at least one of the provided functions.");
    }
}

fn append_chatml_json_tool_call(out: &mut String, tc: &ToolCallRef) {
    let args_val = serde_json::from_str::<Value>(&tc.function.arguments)
        .unwrap_or_else(|_| Value::String(tc.function.arguments.clone()));
    let payload = serde_json::json!({
        "name": tc.function.name,
        "arguments": args_val,
    });
    out.push_str("<tool_call>\n");
    if let Ok(serialized) = serde_json::to_string(&payload) {
        out.push_str(&serialized);
    }
    out.push_str("\n</tool_call>");
}

fn append_chatml_xml_tool_call(out: &mut String, tc: &ToolCallRef) {
    out.push_str("<tool_call>\n<function=");
    out.push_str(&tc.function.name);
    out.push_str(">\n");
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.function.arguments) {
        for (k, v) in map {
            out.push_str("<parameter=");
            out.push_str(&k);
            out.push_str(">\n");
            match v {
                Value::String(s) => out.push_str(&s),
                other => {
                    if let Ok(s) = serde_json::to_string(&other) {
                        out.push_str(&s);
                    }
                }
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::{ChatTemplateKind, ToolFunctionRef, render_chat_prompt};

    #[test]
    fn renders_chatml_json_tools_calls_and_responses_prefix_preserving() {
        let cfg = TokenizerConfig {
            template_kind: ChatTemplateKind::ChatMl,
            ..Default::default()
        };
        let tools_json = r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}},{"type":"function","function":{"name":"list_dir","parameters":{"type":"object"}}}]"#;
        let opts = ChatFormatOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            tools_json: Some(tools_json.to_string()),
            tool_choice_required: false,
        };

        let turn1 = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be concise.".to_string(),
                tool_call_id: None,
                tool_calls: vec![],
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Inspect repo.".to_string(),
                tool_call_id: None,
                tool_calls: vec![],
            },
        ];
        let p1 = render_chat_prompt(&turn1, &opts, &cfg);
        assert!(p1.starts_with("<|im_start|>system\nBe concise.\n\n# Tools\n"));
        assert!(p1.contains("<tools>\n{\"function\":"));
        assert!(p1.contains("</tools>\n\nFor each function call,"));
        assert!(p1.contains("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n"));
        assert_eq!(p1.matches("<|im_start|>system\n").count(), 1);

        let mut turn2 = turn1.clone();
        turn2.push(ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
            tool_call_id: None,
            tool_calls: vec![
                ToolCallRef {
                    id: "call_0".to_string(),
                    kind: "function".to_string(),
                    function: ToolFunctionRef {
                        name: "list_dir".to_string(),
                        arguments: r#"{"path":"."}"#.to_string(),
                    },
                },
                ToolCallRef {
                    id: "call_1".to_string(),
                    kind: "function".to_string(),
                    function: ToolFunctionRef {
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"README.md"}"#.to_string(),
                    },
                },
            ],
        });
        turn2.push(ChatMessage {
            role: "tool".to_string(),
            content: "OUT_0=A".to_string(),
            tool_call_id: Some("call_0".to_string()),
            tool_calls: vec![],
        });
        turn2.push(ChatMessage {
            role: "tool".to_string(),
            content: "OUT_1=B".to_string(),
            tool_call_id: Some("call_1".to_string()),
            tool_calls: vec![],
        });

        let p2 = render_chat_prompt(&turn2, &opts, &cfg);
        let p1_prefix = p1
            .strip_suffix("<|im_start|>assistant\n")
            .expect("gen prompt");
        assert!(
            p2.starts_with(p1_prefix),
            "turn2 must preserve turn1 prefix"
        );
        assert!(p2.contains("<|im_start|>assistant\n<tool_call>\n"));
        assert!(p2.contains(
            "<|im_start|>user\n<tool_response>\nOUT_0=A\n</tool_response>\n<tool_response>\nOUT_1=B\n</tool_response><|im_end|>\n"
        ));
    }

    #[test]
    fn renders_chatml_xml_function_tools_when_template_uses_function_tags() {
        let cfg = TokenizerConfig::from_json_str(
            r#"{
                "chat_template": "<|im_start|>system\n<tool_call><function=f><parameter=p>v</parameter></function></tool_call><|im_end|>"
            }"#,
        )
        .expect("parse xml config");
        assert_eq!(cfg.template_kind, ChatTemplateKind::ChatMl);
        assert!(cfg.xml_function_tool_calls);

        let tools_json = r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]"#;
        let opts = ChatFormatOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            tools_json: Some(tools_json.to_string()),
            tool_choice_required: true,
        };
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Read README.md".to_string(),
                tool_call_id: None,
                tool_calls: vec![],
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                tool_call_id: None,
                tool_calls: vec![ToolCallRef {
                    id: "call_0".to_string(),
                    kind: "function".to_string(),
                    function: ToolFunctionRef {
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"README.md"}"#.to_string(),
                    },
                }],
            },
            ChatMessage {
                role: "tool".to_string(),
                content: "CONFIG_TOKEN=READY-7331".to_string(),
                tool_call_id: Some("call_0".to_string()),
                tool_calls: vec![],
            },
        ];
        let rendered = render_chat_prompt(&msgs, &opts, &cfg);
        assert!(rendered.contains("<function={function-name}>"));
        assert!(rendered.contains("You must call at least one of the provided functions."));
        assert!(rendered.contains(
            "<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
        ));
        assert!(rendered.contains("<|im_start|>tool\nCONFIG_TOKEN=READY-7331\n<|im_end|>\n"));
    }
}
