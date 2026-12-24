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
