//! HuggingFace `tokenizer.json` runtime backed by the official Rust `tokenizers` crate.

use crate::chat_template::TURN_END_STOP_TOKENS;
use crate::{Tokenizer, TokenizerConfig, TokenizerError};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// Upper ceiling on supported tokenizer vocabulary token IDs to prevent OOM on malformed files.
const MAX_VOCAB_ID: u64 = 4_000_000;

/// Offline HuggingFace `tokenizer.json` runtime backed by `tokenizers::Tokenizer`.
#[derive(Debug, Clone)]
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    eos_id: u32,
    eos_ids: Vec<u32>,
    bos_id: Option<u32>,
    add_bos_token: bool,
    pure_byte_level_decoder: bool,
    byte_level_decoder: bool,
    metaspace_replacement: Option<char>,
    wordpiece_prefix: Option<String>,
    added_token_ids: HashSet<u32>,
    char_to_byte: HashMap<char, u8>,
}

impl HfTokenizer {
    /// Load from a `tokenizer.json` file on disk.
    pub fn from_file(
        path: impl AsRef<Path>,
        config: &TokenizerConfig,
    ) -> Result<Self, TokenizerError> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text, config)
    }

    /// Parse from a `tokenizer.json` JSON string using the official `tokenizers` crate.
    pub fn from_json_str(json: &str, config: &TokenizerConfig) -> Result<Self, TokenizerError> {
        let root: Value = serde_json::from_str(json)?;
        validate_vocab_id_bounds(&root)?;

        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|err| TokenizerError::Parse(err.to_string()))?;

        let mut added_token_ids = HashSet::new();
        for (id, _) in inner.get_added_tokens_decoder() {
            added_token_ids.insert(id);
        }

        let mut eos_ids = Vec::new();
        let push_eos = |ids: &mut Vec<u32>, id: u32| {
            if !ids.contains(&id) {
                ids.push(id);
            }
        };
        if let Some(id) = config
            .eos_token
            .as_deref()
            .and_then(|s| inner.token_to_id(s))
        {
            push_eos(&mut eos_ids, id);
        }
        for &id in &config.eos_token_ids {
            push_eos(&mut eos_ids, id);
        }
        for &tok in TURN_END_STOP_TOKENS {
            if config.any_chat_template_contains(tok)
                && let Some(id) = inner.token_to_id(tok)
            {
                push_eos(&mut eos_ids, id);
            }
        }
        if eos_ids.is_empty() {
            let fallback = inner
                .token_to_id("<|endoftext|>")
                .or_else(|| inner.token_to_id("<|im_end|>"))
                .or_else(|| inner.token_to_id("<|eot_id|>"))
                .or_else(|| inner.token_to_id("<end_of_turn>"))
                .or_else(|| inner.token_to_id("</s>"))
                .unwrap_or(0);
            eos_ids.push(fallback);
        }
        let eos_id = eos_ids[0];
        let explicit_bos_id = config
            .bos_token
            .as_deref()
            .and_then(|s| inner.token_to_id(s))
            .or(config.bos_token_id);
        let mut pp_bos_id = None;
        let add_bos_token = if config.add_bos_token {
            true
        } else if config.add_bos_token_explicit() == Some(false) {
            false
        } else if let Some(detected) =
            detect_post_processor_bos(root.get("post_processor"), &inner, config, explicit_bos_id)
        {
            pp_bos_id = detected;
            true
        } else {
            false
        };
        let bos_id = explicit_bos_id
            .or(pp_bos_id)
            .or_else(|| inner.token_to_id("<s>"));

        let pure_byte_level_decoder = root
            .get("decoder")
            .and_then(|d| d.get("type"))
            .and_then(Value::as_str)
            == Some("ByteLevel");
        let byte_level_decoder = pure_byte_level_decoder
            || has_type_recursive(root.get("decoder"), "ByteLevel")
            || (root.get("decoder").is_none()
                && has_type_recursive(root.get("pre_tokenizer"), "ByteLevel"));
        let metaspace_replacement = find_metaspace_replacement(root.get("decoder"));
        let wordpiece_prefix = find_wordpiece_prefix(root.get("decoder"));
        let char_to_byte = if byte_level_decoder {
            build_byte_level_char_to_byte()
        } else {
            HashMap::new()
        };

        Ok(Self {
            inner,
            eos_id,
            eos_ids,
            bos_id,
            add_bos_token,
            pure_byte_level_decoder,
            byte_level_decoder,
            metaspace_replacement,
            wordpiece_prefix,
            added_token_ids,
            char_to_byte,
        })
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner
            .encode(text, false)
            .map(|enc| enc.get_ids().to_vec())
            .unwrap_or_default()
    }

    fn encode_with_offsets(&self, text: &str) -> Option<Vec<(u32, usize, usize)>> {
        let encoding = self.inner.encode(text, false).ok()?;
        let ids = encoding.get_ids();
        let offsets = encoding.get_offsets();
        if ids.len() != offsets.len() {
            return None;
        }
        Some(
            ids.iter()
                .zip(offsets.iter())
                .map(|(&id, &(start, end))| (id, start, end))
                .collect(),
        )
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.inner.decode(tokens, false).unwrap_or_default()
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_id
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_ids.clone()
    }

    fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    fn decode_token_bytes(&self, token: u32) -> Vec<u8> {
        let Some(piece) = self.inner.id_to_token(token) else {
            return Vec::new();
        };
        if piece.is_empty() {
            return Vec::new();
        }
        if self.added_token_ids.contains(&token) {
            return piece.into_bytes();
        }
        if self.byte_level_decoder {
            let mut out = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            return out;
        }
        if let Some(byte) = parse_byte_fallback_token(&piece) {
            return vec![byte];
        }
        if let Some(rep) = self.metaspace_replacement {
            return piece.replace(rep, " ").into_bytes();
        }
        if let Some(prefix) = self.wordpiece_prefix.as_deref() {
            if let Some(stripped) = piece.strip_prefix(prefix) {
                return stripped.as_bytes().to_vec();
            }
            return piece.into_bytes();
        }
        self.inner
            .decode(&[token], false)
            .unwrap_or_default()
            .into_bytes()
    }

    fn prefers_stateful_streaming(&self) -> bool {
        !self.pure_byte_level_decoder
    }
}

fn detect_post_processor_bos(
    node: Option<&Value>,
    inner: &tokenizers::Tokenizer,
    config: &TokenizerConfig,
    bos_id: Option<u32>,
) -> Option<Option<u32>> {
    let val = node?;
    match val.get("type").and_then(Value::as_str) {
        Some("TemplateProcessing") => {
            let first = val.get("single").and_then(Value::as_array)?.first()?;
            let tok_str = first
                .get("SpecialToken")
                .and_then(|st| st.get("id"))
                .and_then(Value::as_str)?;
            let pp_id = val
                .get("special_tokens")
                .and_then(|m| m.get(tok_str))
                .and_then(|e| e.get("ids"))
                .and_then(Value::as_array)
                .and_then(|ids| ids.first())
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .or_else(|| inner.token_to_id(tok_str));
            let matches_bos = match (config.bos_token.as_deref(), bos_id) {
                (Some(cfg_bos), Some(cfg_id)) => tok_str == cfg_bos || pp_id == Some(cfg_id),
                (Some(cfg_bos), None) => tok_str == cfg_bos,
                (None, Some(cfg_id)) => pp_id == Some(cfg_id),
                (None, None) => pp_id.is_some(),
            };
            matches_bos.then_some(pp_id)
        }
        Some("Sequence") => {
            let procs = val.get("processors").and_then(Value::as_array)?;
            for proc in procs {
                if let Some(found) = detect_post_processor_bos(Some(proc), inner, config, bos_id) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

fn validate_vocab_id_bounds(root: &Value) -> Result<(), TokenizerError> {
    if let Some(vocab) = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
    {
        for val in vocab.values() {
            if let Some(id) = val.as_u64()
                && id > MAX_VOCAB_ID
            {
                return Err(TokenizerError::Parse(format!(
                    "vocab token id {id} exceeds ceiling {MAX_VOCAB_ID}"
                )));
            }
        }
    }
    if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_u64)
                && id > MAX_VOCAB_ID
            {
                return Err(TokenizerError::Parse(format!(
                    "added_tokens id {id} exceeds ceiling {MAX_VOCAB_ID}"
                )));
            }
        }
    }
    Ok(())
}

fn has_type_recursive(node: Option<&Value>, target: &str) -> bool {
    let Some(val) = node else {
        return false;
    };
    if val.get("type").and_then(Value::as_str) == Some(target) {
        return true;
    }
    if let Some(arr) = val
        .get("pretokenizers")
        .or_else(|| val.get("decoders"))
        .and_then(Value::as_array)
    {
        return arr
            .iter()
            .any(|child| has_type_recursive(Some(child), target));
    }
    false
}

fn find_metaspace_replacement(node: Option<&Value>) -> Option<char> {
    let val = node?;
    if val.get("type").and_then(Value::as_str) == Some("Metaspace") {
        let rep = val
            .get("replacement")
            .and_then(Value::as_str)
            .and_then(|s| s.chars().next())
            .unwrap_or('\u{2581}');
        return Some(rep);
    }
    if val.get("type").and_then(Value::as_str) == Some("Replace")
        && let Some(pat) = val
            .get("pattern")
            .and_then(|p| p.get("String"))
            .and_then(Value::as_str)
        && val.get("content").and_then(Value::as_str) == Some(" ")
        && pat.chars().count() == 1
    {
        return pat.chars().next();
    }
    if let Some(arr) = val.get("decoders").and_then(Value::as_array) {
        for child in arr {
            if let Some(rep) = find_metaspace_replacement(Some(child)) {
                return Some(rep);
            }
        }
    }
    None
}

fn find_wordpiece_prefix(node: Option<&Value>) -> Option<String> {
    let val = node?;
    if val.get("type").and_then(Value::as_str) == Some("WordPiece") {
        let prefix = val
            .get("prefix")
            .and_then(Value::as_str)
            .unwrap_or("##")
            .to_string();
        return Some(prefix);
    }
    if let Some(arr) = val.get("decoders").and_then(Value::as_array) {
        for child in arr {
            if let Some(prefix) = find_wordpiece_prefix(Some(child)) {
                return Some(prefix);
            }
        }
    }
    None
}

fn parse_byte_fallback_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Exact GPT-2 ByteLevel Unicode-to-byte inverse table so split multi-byte UTF-8
/// sequences stream losslessly through `StreamingDetokenizer`.
fn build_byte_level_char_to_byte() -> HashMap<char, u8> {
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
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u16..256 {
        let ch = if is_direct[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(256 + extra).expect("valid unicode scalar");
            extra += 1;
            c
        };
        char_to_byte.insert(ch, b as u8);
    }
    char_to_byte
}
