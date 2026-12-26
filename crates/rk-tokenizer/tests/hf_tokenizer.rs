//! Integration and parity regression tests for HuggingFace `tokenizer.json` loading and encoding.

use rk_tokenizer::{HfTokenizer, StreamingDetokenizer, Tokenizer, TokenizerConfig, TokenizerError};
use serde_json::{Map, Value, json};

fn hf_added_token(id: u32, content: &str, special: bool) -> Value {
    json!({
        "id": id,
        "content": content,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
        "special": special,
    })
}

fn byte_level_alphabet() -> Vec<String> {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }
    let mut out = Vec::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u16..256 {
        let ch = if is_direct[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(256 + extra).expect("valid scalar");
            extra += 1;
            c
        };
        out.push(ch.to_string());
    }
    out
}

/// Build a full HuggingFace `tokenizer.json` with NFC normalizer, GPT-style Split regex
/// (whitespace runs, `\p{N}{1,3}` digit grouping, code/word boundaries), ByteLevel pre-tokenizer
/// & decoder, and BPE merges matching `tokenizers==0.21`.
fn build_hf_parity_tokenizer_json() -> (String, Map<String, Value>) {
    let mut vocab = Map::new();
    for (idx, sym) in byte_level_alphabet().into_iter().enumerate() {
        vocab.insert(sym, json!(idx));
    }
    let mut next_id = vocab.len();
    let mut merges = Vec::new();
    let pairs = [
        ("Ġ", "Ġ"),
        ("ĠĠ", "Ġ"),
        ("ĠĠĠ", "Ġ"),
        ("Ċ", "Ċ"),
        ("ĊĊ", "Ċ"),
        ("ĉ", "ĉ"),
        ("Ġ", "d"),
        ("Ġd", "e"),
        ("Ġde", "f"),
        ("Ġ", "f"),
        ("s", "e"),
        ("se", "l"),
        ("sel", "f"),
        ("Ġ", "x"),
        ("r", "e"),
        ("re", "t"),
        ("ret", "u"),
        ("retu", "r"),
        ("retur", "n"),
        ("ĉ", "return"),
        ("Ġ", "*"),
        ("Ġ*", "*"),
        ("Ġ", "2"),
        ("c", "a"),
        ("ca", "f"),
        ("caf", "Ã"),
        ("cafÃ", "©"),
        ("1", "2"),
        ("12", "3"),
        ("4", "5"),
        ("45", "6"),
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "hello"),
    ];
    for (a, b) in pairs {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged, json!(next_id));
            next_id += 1;
            merges.push(json!([a, b]));
        }
    }

    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            hf_added_token(next_id as u32, "<|endoftext|>", true),
        ],
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges
        }
    });
    (doc.to_string(), vocab)
}

#[test]
fn parity_regression_code_indentation_whitespace_nfc_and_digit_grouping() {
    let (json_str, vocab) = build_hf_parity_tokenizer_json();
    let tok = HfTokenizer::from_json_str(&json_str, &TokenizerConfig::default())
        .expect("load parity HF tokenizer");
    let id = |sym: &str| -> u32 { vocab[sym].as_u64().expect(sym) as u32 };

    // 1. Indented Python code: exact HF Split + ByteLevel BPE tokens (`ĠĠĠ`, `ĉreturn`, `ĊĊĊ`).
    let code = "    def f(self, x):\n\t\treturn x ** 2\n\n\n";
    let code_ids = tok.encode(code);
    let expected_code = vec![
        id("ĠĠĠ"),
        id("Ġdef"),
        id("Ġf"),
        id("("),
        id("self"),
        id(","),
        id("Ġx"),
        id(")"),
        id(":"),
        id("Ċ"),
        id("ĉ"),
        id("ĉreturn"),
        id("Ġx"),
        id("Ġ**"),
        id("Ġ"),
        id("2"),
        id("ĊĊĊ"),
    ];
    assert_eq!(code_ids, expected_code);
    assert_eq!(tok.decode(&code_ids), code);

    // 2. Leading and trailing whitespace runs preserved identically to HF.
    let ws = "   hello   ";
    let ws_ids = tok.encode(ws);
    assert_eq!(ws_ids, vec![id("ĠĠ"), id("Ġhello"), id("ĠĠĠ")]);
    assert_eq!(tok.decode(&ws_ids), ws);

    let nl_ws = "  \n\n  ";
    let nl_ids = tok.encode(nl_ws);
    assert_eq!(nl_ids, vec![id("ĠĠ"), id("ĊĊ"), id("ĠĠ")]);
    assert_eq!(tok.decode(&nl_ids), nl_ws);

    // 3. NFC normalization: decomposed NFD `cafe\u{0301}` encodes identically to composed `caf\u{00e9}`.
    let nfd = "cafe\u{0301}";
    let nfc = "caf\u{00e9}";
    assert_eq!(tok.encode(nfd), vec![id("cafÃ©")]);
    assert_eq!(tok.encode(nfc), vec![id("cafÃ©")]);
    assert_eq!(tok.decode(&tok.encode(nfd)), nfc);

    // 4. Digit grouping `\p{N}{1,3}` splits 7 digits into 3 + 3 + 1.
    let digits = "1234567";
    assert_eq!(tok.encode(digits), vec![id("123"), id("456"), id("7")]);
    assert_eq!(tok.decode(&tok.encode(digits)), digits);

    // 5. Split multi-byte UTF-8 emoji streams cleanly through `StreamingDetokenizer` with zero U+FFFD.
    let emoji = "🚀";
    let emoji_ids = tok.encode(emoji);
    assert_eq!(emoji_ids.len(), 4);
    let mut detok = StreamingDetokenizer::new();
    let mut streamed = String::new();
    for tid in emoji_ids {
        streamed.push_str(&detok.push_token(&tok, tid));
    }
    streamed.push_str(&detok.finish());
    assert_eq!(streamed, emoji);
}

#[test]
fn loads_and_round_trips_byte_level_bpe_json() {
    let json = json!({
        "version": "1.0",
        "added_tokens": [
            hf_added_token(10, "<|im_start|>", true),
            hf_added_token(11, "<|im_end|>", true)
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "i": 1, "hi": 2, "Ġ": 3, "t": 4, "o": 5, "Ġt": 6, "Ġto": 7, "!": 8, "k": 9
            },
            "merges": [["h", "i"], ["Ġ", "t"], ["Ġt", "o"]]
        }
    })
    .to_string();
    let mut cfg = TokenizerConfig::default();
    cfg.eos_token = Some("<|im_end|>".to_string());
    let tok = HfTokenizer::from_json_str(&json, &cfg).expect("parse BPE");
    let ids = tok.encode("<|im_start|>hi to!<|im_end|>");
    assert_eq!(ids, vec![10, 2, 7, 8, 11]);
    assert_eq!(tok.decode(&ids), "<|im_start|>hi to!<|im_end|>");
    assert_eq!(tok.eos_token_id(), 11);
}

#[test]
fn loads_and_encodes_wordpiece_json() {
    let json = json!({
        "version": "1.0",
        "pre_tokenizer": {"type": "Whitespace"},
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[UNK]": 0,
                "play": 1,
                "##ing": 2,
                "rust": 3
            }
        }
    })
    .to_string();
    let tok =
        HfTokenizer::from_json_str(&json, &TokenizerConfig::default()).expect("parse WordPiece");
    let ids = tok.encode("playing rust unknown");
    assert_eq!(ids, vec![1, 2, 3, 0]);
    assert_eq!(tok.decode(&[1, 2, 3]), "playing rust");
}

#[test]
fn streaming_detokenizer_matches_decode_on_metaspace_sentencepiece_and_wordpiece() {
    // 1. SentencePiece-style Metaspace + ByteFallback + Fuse + Strip(start=1).
    let sp_json = json!({
        "version": "1.0",
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "always"
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]
        },
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": {
                "▁Hello": 0,
                "▁world": 1,
                "▁": 2,
                "<0xF0>": 3,
                "<0x9F>": 4,
                "<0x9A>": 5,
                "<0x80>": 6,
                "▁rust": 7,
                "!": 8
            },
            "merges": []
        }
    })
    .to_string();
    let sp_tok =
        HfTokenizer::from_json_str(&sp_json, &TokenizerConfig::default()).expect("parse SP");
    let sp_ids = vec![0, 1, 2, 3, 4, 5, 6, 7, 8];
    let sp_expected = sp_tok.decode(&sp_ids);
    assert_eq!(sp_expected, "Hello world 🚀 rust!");
    let mut sp_detok = StreamingDetokenizer::new();
    let mut sp_streamed = String::new();
    for &id in &sp_ids {
        sp_streamed.push_str(&sp_detok.push_token(&sp_tok, id));
    }
    sp_streamed.push_str(&sp_detok.finish());
    assert_eq!(sp_streamed, sp_expected);

    // Also verify EOF flush of an incomplete trailing ByteFallback UTF-8 sequence.
    let mut eof_detok = StreamingDetokenizer::new();
    let mut eof_out = String::new();
    for &id in &[0u32, 3] {
        eof_out.push_str(&eof_detok.push_token(&sp_tok, id));
    }
    eof_out.push_str(&eof_detok.finish());
    assert_eq!(eof_out, sp_tok.decode(&[0, 3]));

    // 2. Direct Metaspace decoder (`["▁Hello", "▁world"]` -> `"Hello world"`).
    let ms_json = json!({
        "version": "1.0",
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"},
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"},
        "model": {
            "type": "BPE",
            "vocab": {"▁Hello": 0, "▁world": 1, "▁again": 2},
            "merges": []
        }
    })
    .to_string();
    let ms_tok =
        HfTokenizer::from_json_str(&ms_json, &TokenizerConfig::default()).expect("parse metaspace");
    let ms_ids = vec![0, 1, 2];
    let ms_expected = ms_tok.decode(&ms_ids);
    assert_eq!(ms_expected, "Hello world again");
    let mut ms_detok = StreamingDetokenizer::new();
    let mut ms_streamed = String::new();
    for &id in &ms_ids {
        ms_streamed.push_str(&ms_detok.push_token(&ms_tok, id));
    }
    ms_streamed.push_str(&ms_detok.finish());
    assert_eq!(ms_streamed, ms_expected);

    // 3. WordPiece decoder (`prefix: "##"`, `cleanup: true`) with multi-subword + punctuation.
    let wp_json = json!({
        "version": "1.0",
        "pre_tokenizer": {"type": "Whitespace"},
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[UNK]": 0,
                "play": 1,
                "##ing": 2,
                "##s": 3,
                "rust": 4,
                ",": 5,
                "world": 6,
                "!": 7
            }
        }
    })
    .to_string();
    let wp_tok =
        HfTokenizer::from_json_str(&wp_json, &TokenizerConfig::default()).expect("parse WP");
    let wp_ids = vec![1, 2, 3, 4, 5, 6, 7];
    let wp_expected = wp_tok.decode(&wp_ids);
    assert_eq!(wp_expected, "playings rust, world!");
    let mut wp_detok = StreamingDetokenizer::new();
    let mut wp_streamed = String::new();
    for &id in &wp_ids {
        wp_streamed.push_str(&wp_detok.push_token(&wp_tok, id));
    }
    wp_streamed.push_str(&wp_detok.finish());
    assert_eq!(wp_streamed, wp_expected);
}

#[test]
fn rejects_huge_vocab_and_added_token_ids() {
    let huge_vocab = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "huge": 4000001},
            "merges": []
        }
    }"#;
    let err = HfTokenizer::from_json_str(huge_vocab, &TokenizerConfig::default()).unwrap_err();
    assert!(matches!(err, TokenizerError::Parse(_)), "got {err:?}");

    let huge_added = r#"{
        "version": "1.0",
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

    let eot = "<|endoftext|>";
    std::fs::write(
        dir.join("tokenizer_config.json"),
        format!(
            r#"{{
            "eos_token": "{eot}",
            "bos_token": null,
            "chat_template": null,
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
        json!({
            "version": "1.0",
            "added_tokens": [
                hf_added_token(10, "<|im_start|>", true),
                hf_added_token(11, "<|im_end|>", true),
                hf_added_token(12, eot, true)
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {
                    "N": 0, "o": 1, "No": 2, "a": 3, "b": 4,
                    "c": 5, "d": 6, "e": 7, "f": 8, "g": 9
                },
                "merges": [["N", "o"]]
            }
        })
        .to_string(),
    )
    .expect("write tokenizer.json");

    let cfg = TokenizerConfig::from_file(dir.join("tokenizer_config.json")).expect("cfg");
    assert!(
        cfg.chat_template
            .as_deref()
            .is_some_and(|t| t.contains("<|im_start|>"))
    );
    assert!(cfg.eos_token_ids.contains(&12));
    assert!(cfg.eos_token_ids.contains(&11));
    assert!(cfg.eos_token_ids.contains(&99));

    let (tok, loaded_cfg) = rk_tokenizer::load_from_dir(&dir).expect("load_from_dir");
    assert!(loaded_cfg.validate_chat_template().is_ok());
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
    assert!(cfg2.chat_template.is_some());
    assert_eq!(tok2.eos_token_id(), 11);
    assert_eq!(tok2.eos_token_ids(), vec![11, 12]);

    let _ = std::fs::remove_dir_all(&dir);
}
