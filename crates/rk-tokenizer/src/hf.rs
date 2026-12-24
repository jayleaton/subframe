//! Offline HuggingFace `tokenizer.json` loader supporting BPE, WordPiece, ByteLevel,
//! Metaspace, and added special tokens with zero external C dependencies.

use crate::{Tokenizer, TokenizerConfig, TokenizerError};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    Bpe,
    WordPiece,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokKind {
    ByteLevel,
    Metaspace(char),
    Whitespace,
    None,
}

/// Offline HuggingFace `tokenizer.json` runtime supporting BPE, WordPiece, and ByteLevel.
#[derive(Debug, Clone)]
pub struct HfTokenizer {
    kind: ModelKind,
    pre_tok: PreTokKind,
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, u32)>,
    unk_id: Option<u32>,
    eos_id: u32,
    bos_id: Option<u32>,
    continuing_prefix: String,
    max_input_chars_per_word: usize,
    byte_to_char: [char; 256],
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

    /// Parse from a `tokenizer.json` JSON string.
    pub fn from_json_str(json: &str, config: &TokenizerConfig) -> Result<Self, TokenizerError> {
        let root: Value = serde_json::from_str(json)?;
        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::Unsupported("missing `model` object".to_string()))?;

        let model_type = model.get("type").and_then(Value::as_str).unwrap_or("BPE");
        let kind = match model_type {
            "BPE" => ModelKind::Bpe,
            "WordPiece" => ModelKind::WordPiece,
            other => {
                return Err(TokenizerError::Unsupported(format!(
                    "model.type `{other}` (supported: BPE, WordPiece)"
                )));
            }
        };

        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| TokenizerError::Unsupported("missing `model.vocab` map".to_string()))?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len() + 32);
        let mut max_id = 0usize;
        for (tok, val) in vocab_obj {
            if let Some(id) = val.as_u64() {
                let id_u32 = id as u32;
                vocab.insert(tok.clone(), id_u32);
                max_id = max_id.max(id_u32 as usize);
            }
        }

        let mut added_tokens = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for item in arr {
                let Some(content) = item.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let Some(id) = item.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let id_u32 = id as u32;
                vocab.insert(content.to_string(), id_u32);
                max_id = max_id.max(id_u32 as usize);
                added_tokens.push((content.to_string(), id_u32));
            }
        }
        // Longest-first matching for special/added tokens.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if let Some(slot) = id_to_token.get_mut(id as usize) {
                *slot = tok.clone();
            }
        }

        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(Value::as_array) {
            for (rank, entry) in merge_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = entry.as_array()
                    && pair.len() == 2
                    && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let pre_tok = detect_pre_tokenizer(root.get("pre_tokenizer"), root.get("decoder"), kind);
        let unk_token = model.get("unk_token").and_then(Value::as_str);
        let unk_id = unk_token.and_then(|u| vocab.get(u).copied());
        let continuing_prefix = model
            .get("continuing_subword_prefix")
            .and_then(Value::as_str)
            .unwrap_or("##")
            .to_string();
        let max_input_chars_per_word = model
            .get("max_input_chars_per_word")
            .and_then(Value::as_u64)
            .unwrap_or(100) as usize;

        let eos_id = config
            .eos_token
            .as_deref()
            .and_then(|s| vocab.get(s).copied())
            .or_else(|| vocab.get("<|endoftext|>").copied())
            .or_else(|| vocab.get("<|im_end|>").copied())
            .or_else(|| vocab.get("</s>").copied())
            .unwrap_or(0);
        let bos_id = config
            .bos_token
            .as_deref()
            .and_then(|s| vocab.get(s).copied())
            .or_else(|| vocab.get("<s>").copied());

        let (byte_to_char, char_to_byte) = build_byte_level_tables();

        Ok(Self {
            kind,
            pre_tok,
            vocab,
            id_to_token,
            merges,
            added_tokens,
            unk_id,
            eos_id,
            bos_id,
            continuing_prefix,
            max_input_chars_per_word,
            byte_to_char,
            char_to_byte,
        })
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            ModelKind::Bpe => self.encode_bpe_segment(text, out),
            ModelKind::WordPiece => self.encode_wordpiece_segment(text, out),
        }
    }

    fn encode_bpe_segment(&self, text: &str, out: &mut Vec<u32>) {
        let pieces = split_pre_tokens(text, self.pre_tok);
        for piece in pieces {
            let transformed = match self.pre_tok {
                PreTokKind::ByteLevel => piece
                    .as_bytes()
                    .iter()
                    .map(|&b| self.byte_to_char[b as usize])
                    .collect::<String>(),
                PreTokKind::Metaspace(ch) => piece.replace(' ', &ch.to_string()),
                PreTokKind::Whitespace | PreTokKind::None => piece,
            };
            let mut symbols: Vec<String> = transformed.chars().map(|c| c.to_string()).collect();
            if symbols.len() > 1 {
                loop {
                    let mut best_rank = usize::MAX;
                    let mut best_idx = None;
                    for i in 0..symbols.len() - 1 {
                        if let Some(&rank) = self
                            .merges
                            .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                            && rank < best_rank
                        {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                    let Some(idx) = best_idx else {
                        break;
                    };
                    let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                    symbols[idx] = merged;
                    symbols.remove(idx + 1);
                    if symbols.len() <= 1 {
                        break;
                    }
                }
            }
            for sym in symbols {
                if let Some(&id) = self.vocab.get(&sym) {
                    out.push(id);
                } else if let Some(unk) = self.unk_id {
                    out.push(unk);
                }
            }
        }
    }

    fn encode_wordpiece_segment(&self, text: &str, out: &mut Vec<u32>) {
        for word in text.split_whitespace() {
            if word.chars().count() > self.max_input_chars_per_word {
                if let Some(unk) = self.unk_id {
                    out.push(unk);
                }
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            let mut start = 0;
            let mut sub_ids = Vec::new();
            let mut bad = false;
            while start < chars.len() {
                let mut end = chars.len();
                let mut found = None;
                while start < end {
                    let piece: String = chars[start..end].iter().collect();
                    let candidate = if start > 0 {
                        format!("{}{piece}", self.continuing_prefix)
                    } else {
                        piece
                    };
                    if let Some(&id) = self.vocab.get(&candidate) {
                        found = Some((id, end));
                        break;
                    }
                    end -= 1;
                }
                if let Some((id, next_start)) = found {
                    sub_ids.push(id);
                    start = next_start;
                } else {
                    bad = true;
                    break;
                }
            }
            if bad {
                if let Some(unk) = self.unk_id {
                    out.push(unk);
                }
            } else {
                out.extend(sub_ids);
            }
        }
    }

    fn token_str(&self, id: u32) -> &str {
        self.id_to_token
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    fn is_added_token(&self, id: u32) -> bool {
        self.added_tokens.iter().any(|(_, tid)| *tid == id)
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.added_tokens.is_empty() {
            self.encode_segment(text, &mut out);
            return out;
        }
        let mut cursor = 0;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let mut next_match: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.added_tokens {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let better = match next_match {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && tok.len() > best_len)
                        }
                    };
                    if better {
                        next_match = Some((pos, tok.len(), *id));
                    }
                }
            }
            if let Some((pos, len, id)) = next_match {
                if pos > 0 {
                    self.encode_segment(&rest[..pos], &mut out);
                }
                out.push(id);
                cursor += pos + len;
            } else {
                self.encode_segment(rest, &mut out);
                break;
            }
        }
        out
    }

    fn decode(&self, tokens: &[u32]) -> String {
        match self.kind {
            ModelKind::WordPiece => {
                let mut out = String::new();
                for &id in tokens {
                    let piece = self.token_str(id);
                    if piece.is_empty() {
                        continue;
                    }
                    if let Some(stripped) = piece.strip_prefix(&self.continuing_prefix) {
                        out.push_str(stripped);
                    } else {
                        if !out.is_empty() {
                            out.push(' ');
                        }
                        out.push_str(piece);
                    }
                }
                out
            }
            ModelKind::Bpe => {
                let mut bytes = Vec::with_capacity(tokens.len() * 4);
                for &id in tokens {
                    bytes.extend_from_slice(&self.decode_token_bytes(id));
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }

    fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_id
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    fn decode_token_bytes(&self, token: u32) -> Vec<u8> {
        let piece = self.token_str(token);
        if piece.is_empty() {
            return Vec::new();
        }
        if self.is_added_token(token) {
            return piece.as_bytes().to_vec();
        }
        match self.pre_tok {
            PreTokKind::ByteLevel => {
                let mut out = Vec::with_capacity(piece.len());
                for ch in piece.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            }
            PreTokKind::Metaspace(ch) => piece.replace(ch, " ").into_bytes(),
            PreTokKind::Whitespace | PreTokKind::None => {
                if self.kind == ModelKind::WordPiece {
                    if let Some(stripped) = piece.strip_prefix(&self.continuing_prefix) {
                        stripped.as_bytes().to_vec()
                    } else {
                        let mut out = Vec::with_capacity(piece.len() + 1);
                        out.push(b' ');
                        out.extend_from_slice(piece.as_bytes());
                        out
                    }
                } else {
                    piece.as_bytes().to_vec()
                }
            }
        }
    }
}

fn detect_pre_tokenizer(
    pre: Option<&Value>,
    decoder: Option<&Value>,
    kind: ModelKind,
) -> PreTokKind {
    if has_type_recursive(pre, "ByteLevel") || has_type_recursive(decoder, "ByteLevel") {
        return PreTokKind::ByteLevel;
    }
    if let Some(rep) = find_metaspace_char(pre).or_else(|| find_metaspace_char(decoder)) {
        return PreTokKind::Metaspace(rep);
    }
    if has_type_recursive(pre, "Whitespace") || has_type_recursive(pre, "WhitespaceSplit") {
        return PreTokKind::Whitespace;
    }
    match kind {
        ModelKind::WordPiece => PreTokKind::Whitespace,
        ModelKind::Bpe => PreTokKind::None,
    }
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

fn find_metaspace_char(node: Option<&Value>) -> Option<char> {
    let val = node?;
    if val.get("type").and_then(Value::as_str) == Some("Metaspace") {
        return val
            .get("replacement")
            .and_then(Value::as_str)
            .and_then(|s| s.chars().next())
            .or(Some('\u{2581}'));
    }
    if let Some(arr) = val
        .get("pretokenizers")
        .or_else(|| val.get("decoders"))
        .and_then(Value::as_array)
    {
        for child in arr {
            if let Some(ch) = find_metaspace_char(Some(child)) {
                return Some(ch);
            }
        }
    }
    None
}

fn split_pre_tokens(text: &str, pre_tok: PreTokKind) -> Vec<String> {
    match pre_tok {
        PreTokKind::Whitespace => text.split_whitespace().map(str::to_string).collect(),
        PreTokKind::ByteLevel => {
            // Standard GPT-style whitespace-attaching word segmentation so leading space
            // stays glued to the following word (matching ByteLevel BPE merges).
            let mut out = Vec::new();
            let mut cur = String::new();
            for ch in text.chars() {
                if ch == ' ' {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                    cur.push(ch);
                } else if ch == '\n' || ch == '\r' || ch == '\t' {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                    out.push(ch.to_string());
                } else {
                    cur.push(ch);
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        }
        PreTokKind::Metaspace(_) | PreTokKind::None => vec![text.to_string()],
    }
}

/// Exact GPT-2 ByteLevel byte-to-Unicode bijection table.
fn build_byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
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
    let mut byte_to_char = ['\0'; 256];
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
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
