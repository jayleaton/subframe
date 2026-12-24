//! Integration and regression tests for HuggingFace `tokenizer.json` loading and encoding.

use rk_tokenizer::{HfTokenizer, Tokenizer, TokenizerConfig, TokenizerError};

#[test]
fn loads_and_round_trips_byte_level_bpe_json() {
    let json = r#"{
        "added_tokens": [
            {"id": 10, "content": "<|im_start|>", "special": true},
            {"id": 11, "content": "<|im_end|>", "special": true}
        ],
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "i": 1, "hi": 2, "Ġ": 3, "t": 4, "o": 5, "Ġt": 6, "Ġto": 7, "!": 8, "k": 9
            },
            "merges": ["h i", ["Ġ", "t"], ["Ġt", "o"]]
        }
    }"#;
    let cfg = TokenizerConfig {
        eos_token: Some("<|im_end|>".to_string()),
        ..Default::default()
    };
    let tok = HfTokenizer::from_json_str(json, &cfg).expect("parse BPE");
    let ids = tok.encode("<|im_start|>hi to!<|im_end|>");
    assert_eq!(ids, vec![10, 2, 7, 8, 11]);
    assert_eq!(tok.decode(&ids), "<|im_start|>hi to!<|im_end|>");
    assert_eq!(tok.eos_token_id(), 11);
}

#[test]
fn loads_and_encodes_wordpiece_json() {
    let json = r###"{
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "vocab": {
                "[UNK]": 0,
                "play": 1,
                "##ing": 2,
                "rust": 3
            }
        }
    }"###;
    let tok =
        HfTokenizer::from_json_str(json, &TokenizerConfig::default()).expect("parse WordPiece");
    let ids = tok.encode("playing rust unknown");
    assert_eq!(ids, vec![1, 2, 3, 0]);
    assert_eq!(tok.decode(&[1, 2, 3]), "playing rust");
}

#[test]
fn ignores_empty_added_token_content_without_infinite_loop() {
    let json = r#"{
        "added_tokens": [
            {"id": 9, "content": "", "special": true},
            {"id": 10, "content": "<|eos|>", "special": true}
        ],
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {"h": 0, "i": 1, "hi": 2},
            "merges": ["h i"]
        }
    }"#;
    let tok = HfTokenizer::from_json_str(json, &TokenizerConfig::default()).expect("parse");
    let ids = tok.encode("hi<|eos|>");
    assert_eq!(ids, vec![2, 10]);
}

#[test]
fn rejects_huge_vocab_and_added_token_ids() {
    let huge_vocab = r#"{
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "huge": 4000001},
            "merges": []
        }
    }"#;
    let err = HfTokenizer::from_json_str(huge_vocab, &TokenizerConfig::default()).unwrap_err();
    assert!(matches!(err, TokenizerError::Parse(_)), "got {err:?}");

    let huge_added = r#"{
        "added_tokens": [
            {"id": 4000005, "content": "<|boom|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {"a": 0},
            "merges": []
        }
    }"#;
    let err2 = HfTokenizer::from_json_str(huge_added, &TokenizerConfig::default()).unwrap_err();
    assert!(matches!(err2, TokenizerError::Parse(_)), "got {err2:?}");
}

#[test]
fn loads_sibling_chat_template_jinja_and_generation_config_eos_ids() {
    let dir = std::env::temp_dir().join(format!(
        "rk-tok-jinja-eos-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");

    // HF v4.46+/v5 checkpoint layout: `"chat_template": null` + sibling `chat_template.jinja`
    // + `generation_config.json` array `eos_token_id` + `added_tokens_decoder`.
    let eot = "<|endoftext|>";
    std::fs::write(
        dir.join("tokenizer_config.json"),
        format!(
            r#"{{
            "eos_token": "{eot}",
            "bos_token": null,
            "chat_template": null,
            "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
            "added_tokens_decoder": {{
                "10": {{"content": "<|im_start|>", "special": true}},
                "11": {{"content": "<|im_end|>", "special": true}},
                "12": {{"content": "{eot}", "special": true}}
            }}
        }}"#
        ),
    )
    .expect("write tokenizer_config.json");
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}",
    )
    .expect("write chat_template.jinja");
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": [12, 11, 99]}"#,
    )
    .expect("write generation_config.json");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
            "added_tokens": [
                {"id": 10, "content": "<|im_start|>", "special": true},
                {"id": 11, "content": "<|im_end|>", "special": true},
                {"id": 12, "content": "<|endoftext|>", "special": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel"},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {"N": 0, "o": 1, "No": 2},
                "merges": ["N o"]
            }
        }"#,
    )
    .expect("write tokenizer.json");

    let cfg = TokenizerConfig::from_file(dir.join("tokenizer_config.json")).expect("cfg");
    assert_eq!(cfg.template_kind, rk_tokenizer::ChatTemplateKind::ChatMl);
    assert!(
        cfg.chat_template
            .as_deref()
            .is_some_and(|t| t.contains("<|im_start|>"))
    );
    assert!(cfg.eos_token_ids.contains(&12));
    assert!(cfg.eos_token_ids.contains(&11));
    assert!(cfg.eos_token_ids.contains(&99));

    let (tok, loaded_cfg) = rk_tokenizer::load_from_dir(&dir).expect("load_from_dir");
    assert_eq!(
        loaded_cfg.template_kind,
        rk_tokenizer::ChatTemplateKind::ChatMl
    );
    assert_eq!(tok.eos_token_id(), 12);
    let all_eos = tok.eos_token_ids();
    assert!(all_eos.contains(&12), "missing <|endoftext|>: {all_eos:?}");
    assert!(all_eos.contains(&11), "missing <|im_end|>: {all_eos:?}");
    assert!(
        all_eos.contains(&99),
        "missing generation_config EOS: {all_eos:?}"
    );
    assert_eq!(tok.token_id("<|im_end|>"), Some(11));

    // Also verify object `eos_token` + scalar `generation_config.json` `eos_token_id`.
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{
            "eos_token": {"content": "<|im_end|>"},
            "chat_template": "   "
        }"#,
    )
    .expect("rewrite tokenizer_config.json");
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": 12}"#,
    )
    .expect("rewrite generation_config.json");
    let (tok2, cfg2) = rk_tokenizer::load_from_dir(&dir).expect("load_from_dir 2");
    assert_eq!(cfg2.template_kind, rk_tokenizer::ChatTemplateKind::ChatMl);
    assert_eq!(tok2.eos_token_id(), 11);
    assert_eq!(tok2.eos_token_ids(), vec![11, 12]);

    let _ = std::fs::remove_dir_all(&dir);
}
