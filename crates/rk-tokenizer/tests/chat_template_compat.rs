//! Regression tests for HuggingFace chat_template Jinja2 compatibility,
//! secondary/turn-end EOS resolution, reasoning tag auto-detection, and
//! `tokenizer-compat/` fallback loading.

use rk_tokenizer::{
    ChatFormatOptions, ChatMessage, DEFAULT_MOCK_CHAT_TEMPLATE, ThinkTags, TokenizerConfig,
    TokenizerError, load_from_dir, load_from_path_with_model_dir, render_chat_prompt,
};
use serde_json::{Map, Value, json};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
        tool_call_id: None,
        tool_calls: vec![],
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rk_tok_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn minimal_bpe_tokenizer_json(added: &[Value]) -> String {
    json!({
        "version": "1.0",
        "added_tokens": added,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4,
                "f": 5, "g": 6, "h": 7, "i": 8, "hi": 9
            },
            "merges": [["h", "i"]]
        }
    })
    .to_string()
}

fn added_tok(id: u32, content: &str) -> Value {
    json!({
        "id": id,
        "content": content,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
        "special": true,
    })
}

#[test]
fn fails_closed_when_template_is_missing_or_broken() {
    let missing = TokenizerConfig::default();
    let err = render_chat_prompt(
        &[msg("user", "hello")],
        &ChatFormatOptions {
            add_generation_prompt: true,
            ..Default::default()
        },
        &missing,
    )
    .unwrap_err();
    assert!(
        matches!(err, TokenizerError::ChatTemplate(_)),
        "got {err:?}"
    );

    let broken = TokenizerConfig::from_json_str(
        r#"{"chat_template": "{% for m in messages %}{{ m.content"}"#,
    )
    .expect("json parses");
    let err2 = render_chat_prompt(
        &[msg("user", "hello")],
        &ChatFormatOptions::default(),
        &broken,
    )
    .unwrap_err();
    assert!(
        matches!(err2, TokenizerError::ChatTemplate(_)),
        "got {err2:?}"
    );
}

#[test]
fn renders_inst_and_user_tag_and_chatml_templates() {
    let inst = TokenizerConfig::from_json_str(
        r#"{
            "bos_token": "<s>",
            "eos_token": "</s>",
            "chat_template": "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% elif m.role == 'assistant' %} {{ m.content }}{{ eos_token }}{% endif %}{% endfor %}"
        }"#,
    )
    .expect("parse inst");
    let rendered = render_chat_prompt(
        &[
            msg("user", "2+2?"),
            msg("assistant", "4"),
            msg("user", "3+3?"),
        ],
        &ChatFormatOptions {
            add_generation_prompt: true,
            ..Default::default()
        },
        &inst,
    )
    .expect("render [INST]");
    assert_eq!(rendered, "<s>[INST] 2+2? [/INST] 4</s>[INST] 3+3? [/INST]");

    let mut cfg = TokenizerConfig::mock_default();
    cfg.chat_template = Some(format!(
        "{}{}",
        DEFAULT_MOCK_CHAT_TEMPLATE,
        "{%- if reasoning_effort is defined %}[effort={{ reasoning_effort }}]{%- endif %}"
    ));
    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    kwargs.insert(
        "reasoning_effort".to_string(),
        Value::String("low".to_string()),
    );
    let tools = vec![json!({
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}}
    })];
    let out = render_chat_prompt(
        &[msg("system", "Be concise."), msg("user", "Inspect repo.")],
        &ChatFormatOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            tools: Some(tools),
            chat_template_kwargs: Some(kwargs),
        },
        &cfg,
    )
    .expect("render chatml");
    assert!(out.contains("\"name\":\"read_file\""));
    assert!(out.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n[effort=low]"));
}

#[test]
fn strips_hf_generation_tags_and_preserves_raw_blocks() {
    let tpl = r#"{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
<|assistant|>{%- generation -%}{{ m.content }}{%- endgeneration -%}<|end|>
{%- else -%}
<|{{ m.role }}|>{{ m.content }}<|end|>
{%- endif -%}
{%- endfor -%}
{% raw %}{% generation %}literal{% endgeneration %}{% endraw %}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"#;

    let cfg = TokenizerConfig::from_json_str(&json!({ "chat_template": tpl }).to_string())
        .expect("parse cfg");
    cfg.validate_chat_template()
        .expect("validates after stripping generation tags");

    let rendered = render_chat_prompt(
        &[msg("user", "hi"), msg("assistant", "yo"), msg("user", "ok")],
        &ChatFormatOptions {
            add_generation_prompt: true,
            ..Default::default()
        },
        &cfg,
    )
    .expect("render");
    assert!(
        rendered.contains("<|assistant|>yo<|end|>"),
        "got {rendered:?}"
    );
    assert!(
        rendered.contains("{% generation %}literal{% endgeneration %}"),
        "raw block corrupted: {rendered:?}"
    );
    assert!(rendered.ends_with("<|assistant|>"), "got {rendered:?}");
}

#[test]
fn supports_list_of_named_chat_templates_and_validates_all() {
    let cfg = TokenizerConfig::from_json_str(
        &json!({
            "chat_template": [
                {
                    "name": "default",
                    "template": "{% for m in messages %}[DEF:{{ m.role }}]{{ m.content }}{% endfor %}"
                },
                {
                    "name": "tool_use",
                    "template": "{% for m in messages %}[TOOL:{{ m.role }}]{{ m.content }}{% endfor %}{% if tools is defined %}[N={{ tools|length }}]{% endif %}"
                }
            ]
        })
        .to_string(),
    )
    .expect("parse named templates");
    assert!(cfg.has_chat_template());
    cfg.validate_chat_template()
        .expect("all named templates valid");

    let without_tools =
        render_chat_prompt(&[msg("user", "hello")], &ChatFormatOptions::default(), &cfg)
            .expect("render default");
    assert_eq!(without_tools, "[DEF:user]hello");

    let with_tools = render_chat_prompt(
        &[msg("user", "hello")],
        &ChatFormatOptions {
            tools: Some(vec![
                json!({"type": "function", "function": {"name": "ping"}}),
            ]),
            ..Default::default()
        },
        &cfg,
    )
    .expect("render tool_use");
    assert_eq!(with_tools, "[TOOL:user]hello[N=1]");

    // Validation must fail fast if any named template is malformed.
    let broken = TokenizerConfig::from_json_str(
        &json!({
            "chat_template": [
                {"name": "default", "template": "{{ messages|length }}"},
                {"name": "tool_use", "template": "{% if broken"}
            ]
        })
        .to_string(),
    )
    .expect("parse");
    assert!(broken.validate_chat_template().is_err());
}

#[test]
fn supports_python_tojson_and_dictsort_filter_kwargs() {
    let tpl = concat!(
        "A={{ obj | tojson(sort_keys=true) }}|",
        "B={{ obj | tojson(indent=2, sort_keys=true) }}|",
        "C={{ obj | tojson(2) }}|",
        "D={{ uni | tojson(ensure_ascii=true) }}|",
        "E={{ obj | tojson(separators=(', ', ': '), sort_keys=true) }}|",
        "F={% for k, v in pairs | dictsort(case_sensitive=true) %}{{ k }}={{ v }};{% endfor %}|",
        "G={% for k, v in pairs | dictsort(case_sensitive=false, by='value', reverse=true) %}{{ k }}={{ v }};{% endfor %}"
    );
    let cfg = TokenizerConfig::from_json_str(&json!({ "chat_template": tpl }).to_string())
        .expect("parse cfg");

    let mut kwargs = Map::new();
    kwargs.insert("obj".to_string(), json!({"b": 2, "a": 1}));
    kwargs.insert("uni".to_string(), json!({"s": "café"}));
    kwargs.insert("pairs".to_string(), json!({"b": 10, "A": 20, "a": 30}));

    let rendered = render_chat_prompt(
        &[],
        &ChatFormatOptions {
            chat_template_kwargs: Some(kwargs),
            ..Default::default()
        },
        &cfg,
    )
    .expect("render filters");

    assert!(
        rendered.contains(r#"A={"a":1,"b":2}|"#),
        "A mismatch: {rendered}"
    );
    assert!(
        rendered.contains("B={\n  \"a\": 1,\n  \"b\": 2\n}|"),
        "B mismatch: {rendered}"
    );
    assert!(rendered.contains("C={\n  \""), "C mismatch: {rendered}");
    assert!(
        rendered.contains(r#"D={"s":"caf\u00e9"}|"#),
        "D mismatch: {rendered}"
    );
    assert!(
        rendered.contains(r#"E={"a": 1, "b": 2}|"#),
        "E mismatch: {rendered}"
    );
    // ASCII case-sensitive sort puts 'A' (65) before 'a' (97) before 'b' (98).
    assert!(
        rendered.contains("F=A=20;a=30;b=10;|"),
        "F mismatch: {rendered}"
    );
    // Reverse by value puts 30, 20, 10.
    assert!(
        rendered.contains("G=a=30;A=20;b=10;"),
        "G mismatch: {rendered}"
    );
}

#[test]
fn collects_secondary_eos_from_config_text_config_and_turn_end_tokens_without_generation_config() {
    let dir = temp_dir("eos_no_gen_cfg");
    // No generation_config.json present!
    std::fs::write(
        dir.join("config.json"),
        json!({
            "eos_token_id": 11,
            "bos_token_id": 10,
            "text_config": {
                "eos_token_id": [11, 13],
                "bos_token_id": 10
            }
        })
        .to_string(),
    )
    .expect("write config.json");
    std::fs::write(
        dir.join("tokenizer_config.json"),
        json!({
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "add_bos_token": true,
            "chat_template": "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m.role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}",
            "added_tokens_decoder": {
                "10": {"content": "<bos>", "special": true},
                "11": {"content": "<eos>", "special": true},
                "12": {"content": "<end_of_turn>", "special": true}
            }
        })
        .to_string(),
    )
    .expect("write tokenizer_config.json");
    std::fs::write(
        dir.join("tokenizer.json"),
        minimal_bpe_tokenizer_json(&[
            added_tok(10, "<bos>"),
            added_tok(11, "<eos>"),
            added_tok(12, "<end_of_turn>"),
            added_tok(13, "<|im_end|>"),
        ]),
    )
    .expect("write tokenizer.json");

    let (tok, cfg) = load_from_dir(&dir).expect("load_from_dir");
    assert!(tok.add_bos_token());
    assert!(cfg.add_bos_token);
    assert_eq!(tok.bos_token_id(), Some(10));
    assert_eq!(tok.eos_token_id(), 11);
    let eos = tok.eos_token_ids();
    assert!(eos.contains(&11), "missing primary eos: {eos:?}");
    assert!(
        eos.contains(&12),
        "missing <end_of_turn> turn-end eos: {eos:?}"
    );
    assert!(
        eos.contains(&13),
        "missing text_config.eos_token_id: {eos:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn auto_detects_think_tags_and_loads_tokenizer_compat_fallback() {
    let dir = temp_dir("compat_and_think");
    let compat = dir.join("tokenizer-compat");
    std::fs::create_dir_all(&compat).expect("mkdir compat");

    // Root dir has config + chat_template (with <think>/<\/think>), no root tokenizer.json.
    std::fs::write(
        dir.join("tokenizer_config.json"),
        json!({
            "eos_token": "<|im_end|>",
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<think>\n{% endif %}",
            "added_tokens_decoder": {
                "10": {"content": "<|im_end|>", "special": true},
                "11": {"content": "<think>", "special": true},
                "12": {"content": "</think>", "special": true}
            }
        })
        .to_string(),
    )
    .expect("write root tokenizer_config.json");

    // tokenizer.json lives strictly in tokenizer-compat/.
    std::fs::write(
        compat.join("tokenizer.json"),
        minimal_bpe_tokenizer_json(&[
            added_tok(10, "<|im_end|>"),
            added_tok(11, "<think>"),
            added_tok(12, "</think>"),
        ]),
    )
    .expect("write compat tokenizer.json");

    let (tok, cfg) = load_from_dir(&dir).expect("load via tokenizer-compat fallback");
    assert_eq!(tok.eos_token_id(), 10);
    assert_eq!(cfg.think_tags, Some(ThinkTags::angle_think()));

    // Explicit path load (pointing directly at the compat file) merges root model siblings.
    let (_tok2, cfg2) = load_from_path_with_model_dir(compat.join("tokenizer.json"), Some(&dir))
        .expect("explicit file load");
    assert!(cfg2.has_chat_template());
    assert_eq!(cfg2.think_tags, Some(ThinkTags::angle_think()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn detects_add_bos_from_tokenizer_json_post_processor_and_respects_explicit_false() {
    let make_tok_json = |post_processor: serde_json::Value| {
        let mut doc: serde_json::Value = serde_json::from_str(&minimal_bpe_tokenizer_json(&[
            added_tok(10, "<s>"),
            added_tok(11, "</s>"),
        ]))
        .expect("valid base json");
        doc["post_processor"] = post_processor;
        doc.to_string()
    };

    let template_pp = json!({
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "<s>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [],
        "special_tokens": {
            "<s>": {"id": "<s>", "ids": [10], "tokens": ["<s>"]}
        }
    });
    let seq_pp = json!({
        "type": "Sequence",
        "processors": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            template_pp.clone()
        ]
    });

    // 1. Omitted add_bos_token in tokenizer_config.json -> detected from TemplateProcessing.
    let dir1 = temp_dir("pp_bos_template");
    std::fs::write(
        dir1.join("tokenizer_config.json"),
        json!({"bos_token": "<s>", "eos_token": "</s>"}).to_string(),
    )
    .unwrap();
    std::fs::write(dir1.join("tokenizer.json"), make_tok_json(template_pp)).unwrap();
    let (tok1, cfg1) = load_from_dir(&dir1).expect("load template pp");
    assert!(tok1.add_bos_token());
    assert!(cfg1.add_bos_token);
    assert_eq!(tok1.bos_token_id(), Some(10));
    assert_eq!(cfg1.bos_token_id, Some(10));
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. Nested Sequence post_processor with no bos_token in config -> detected + bos_id resolved.
    let dir2 = temp_dir("pp_bos_sequence");
    std::fs::write(
        dir2.join("tokenizer_config.json"),
        json!({"eos_token": "</s>"}).to_string(),
    )
    .unwrap();
    std::fs::write(dir2.join("tokenizer.json"), make_tok_json(seq_pp.clone())).unwrap();
    let (tok2, cfg2) = load_from_dir(&dir2).expect("load sequence pp");
    assert!(tok2.add_bos_token());
    assert!(cfg2.add_bos_token);
    assert_eq!(tok2.bos_token_id(), Some(10));
    let _ = std::fs::remove_dir_all(&dir2);

    // 3. Explicit `"add_bos_token": false` in tokenizer_config.json overrides post_processor.
    let dir3 = temp_dir("pp_bos_explicit_false");
    std::fs::write(
        dir3.join("tokenizer_config.json"),
        json!({"bos_token": "<s>", "eos_token": "</s>", "add_bos_token": false}).to_string(),
    )
    .unwrap();
    std::fs::write(dir3.join("tokenizer.json"), make_tok_json(seq_pp)).unwrap();
    let (tok3, cfg3) = load_from_dir(&dir3).expect("load explicit false");
    assert!(!tok3.add_bos_token());
    assert!(!cfg3.add_bos_token);
    let _ = std::fs::remove_dir_all(&dir3);

    // 4. Vocab has both `<s>` and `<bos>`, config omits bos_token/bos_token_id,
    // and TemplateProcessing prepends `<bos>` -> must resolve `<bos>`, not `<s>`.
    let dir4 = temp_dir("pp_bos_prefers_post_processor_over_s_fallback");
    std::fs::write(
        dir4.join("tokenizer_config.json"),
        json!({"eos_token": "</s>"}).to_string(),
    )
    .unwrap();
    let mut doc4: serde_json::Value = serde_json::from_str(&minimal_bpe_tokenizer_json(&[
        added_tok(10, "<s>"),
        added_tok(11, "</s>"),
        added_tok(12, "<bos>"),
    ]))
    .expect("valid base json");
    doc4["post_processor"] = json!({
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "<bos>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [],
        "special_tokens": {
            "<bos>": {"id": "<bos>", "ids": [12], "tokens": ["<bos>"]}
        }
    });
    std::fs::write(dir4.join("tokenizer.json"), doc4.to_string()).unwrap();
    let (tok4, cfg4) = load_from_dir(&dir4).expect("load bos vs <s>");
    assert!(tok4.add_bos_token());
    assert!(cfg4.add_bos_token);
    assert_eq!(tok4.bos_token_id(), Some(12));
    assert_eq!(cfg4.bos_token_id, Some(12));
    let _ = std::fs::remove_dir_all(&dir4);
}

#[test]
fn chat_template_supports_strftime_now_and_kwargs_override() {
    let cfg = TokenizerConfig::from_json_str(
        &json!({
            "chat_template": "Date: {{ current_date | default(strftime_now('%Y-%m-%d')) }} | {% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"
        })
        .to_string(),
    )
    .expect("parse cfg");
    cfg.validate_chat_template().expect("compile template");
    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "hello".to_string(),
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];

    // Default uses strftime_now('%Y-%m-%d').
    let rendered = render_chat_prompt(
        &msgs,
        &ChatFormatOptions {
            add_generation_prompt: true,
            ..Default::default()
        },
        &cfg,
    )
    .expect("render with strftime_now");
    assert!(rendered.starts_with("Date: 20"), "got {rendered:?}");
    assert!(rendered.ends_with(" | user:hello"), "got {rendered:?}");
    let date_part = &rendered["Date: ".len().."Date: ".len() + 10];
    assert_eq!(&date_part[4..5], "-");
    assert_eq!(&date_part[7..8], "-");

    // chat_template_kwargs can override current_date explicitly.
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("current_date".to_string(), json!("2026-04-01"));
    let overridden = render_chat_prompt(
        &msgs,
        &ChatFormatOptions {
            add_generation_prompt: true,
            chat_template_kwargs: Some(kwargs),
            ..Default::default()
        },
        &cfg,
    )
    .expect("render with kwargs");
    assert_eq!(overridden, "Date: 2026-04-01 | user:hello");
}
