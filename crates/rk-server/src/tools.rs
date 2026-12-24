//! FIPS 180-4 SHA-256 token stream hasher and OpenAI tool-call extractor/sanitizer.

use serde::{Deserialize, Serialize};
use serde_json::Value;

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

#[derive(Debug, Clone)]
struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256State {
    fn default() -> Self {
        Self {
            h: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }
}

impl Sha256State {
    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64-byte block");
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, h];
        for (slot, add) in self.h.iter_mut().zip(delta) {
            *slot = slot.wrapping_add(add);
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Compute standard FIPS 180-4 SHA-256 digest of a byte slice.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state = Sha256State::default();
    state.update(data);
    state.finalize()
}

/// Streaming SHA-256 hasher over emitted `u32` token IDs (little-endian).
#[derive(Debug, Default, Clone)]
pub struct TokenHasher {
    state: Sha256State,
    count: usize,
}

impl TokenHasher {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one emitted token ID.
    pub fn update(&mut self, token_id: u32) {
        self.state.update(&token_id.to_le_bytes());
        self.count += 1;
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Finalize into `(token_sha_12, token_sha256_64)` lowercase hex strings.
    #[must_use]
    pub fn finalize(self) -> (String, String) {
        let digest = self.state.finalize();
        let mut full = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write;
            let _ = write!(&mut full, "{byte:02x}");
        }
        let short = full[..12].to_string();
        (short, full)
    }
}

/// Structured OpenAI tool call function descriptor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// Structured OpenAI tool call item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallOutput {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

const CONTROL_TAGS: &[&str] = &[
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "[CALL_ID]",
    "[ARGS]",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|tool_calls_section_begin|>",
    "<|python_tag|>",
];

/// Extract structured tool calls from `<tool_call>{...}</tool_call>` or `[TOOL_CALLS][...]`
/// markup and strip any leaked control tags from remaining text.
#[must_use]
pub fn extract_tool_calls(raw: &str, allow_tools: bool) -> (String, Vec<ToolCallOutput>) {
    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(raw.len());
    let mut rest = raw;

    while let Some(start) = rest.find("<tool_call>") {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            if allow_tools {
                parse_tool_payload(after[..end].trim(), &mut calls);
            }
            rest = &after[end + "</tool_call>".len()..];
        } else {
            if allow_tools {
                parse_tool_payload(after.trim(), &mut calls);
            }
            rest = "";
            break;
        }
    }
    cleaned.push_str(rest);

    if let Some(idx) = cleaned.find("[TOOL_CALLS]") {
        let before = cleaned[..idx].to_string();
        let after = cleaned[idx + "[TOOL_CALLS]".len()..].trim();
        let payload = after.strip_suffix("[/TOOL_CALLS]").unwrap_or(after).trim();
        if allow_tools {
            parse_tool_payload(payload, &mut calls);
        }
        cleaned = before;
    }

    for tag in CONTROL_TAGS {
        if cleaned.contains(tag) {
            cleaned = cleaned.replace(tag, "");
        }
    }

    (cleaned.trim().to_string(), calls)
}

fn parse_tool_payload(payload: &str, out: &mut Vec<ToolCallOutput>) {
    let Ok(val) = serde_json::from_str::<Value>(payload) else {
        return;
    };
    match val {
        Value::Object(_) => push_tool_obj(&val, out),
        Value::Array(items) => {
            for item in &items {
                push_tool_obj(item, out);
            }
        }
        _ => {}
    }
}

fn push_tool_obj(obj: &Value, out: &mut Vec<ToolCallOutput>) {
    let Some(name) = obj.get("name").and_then(Value::as_str) else {
        return;
    };
    if name.trim().is_empty() {
        return;
    }
    let args_val = obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let arguments = match args_val {
        Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
    };
    let idx = out.len();
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| format!("call_{idx}"), str::to_string);
    out.push(ToolCallOutput {
        id,
        kind: "function".to_string(),
        function: ToolCallFunction {
            name: name.to_string(),
            arguments,
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_digest(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(64);
        for b in sha256_bytes(bytes) {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            hex_digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn token_hasher_produces_deterministic_hex() {
        let mut h1 = TokenHasher::new();
        h1.update(10);
        h1.update(20);
        let (s1, f1) = h1.finalize();
        assert_eq!(s1.len(), 12);
        assert_eq!(f1.len(), 64);
        assert_eq!(&f1[..12], s1);

        let mut h2 = TokenHasher::new();
        h2.update(10);
        h2.update(20);
        assert_eq!(h2.finalize().1, f1);
    }

    #[test]
    fn extracts_xml_and_bracket_tool_calls_without_leaking_tags() {
        let raw = r#"<tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>"#;
        let (content, calls) = extract_tool_calls(raw, true);
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, r#"{"path":"README.md"}"#);

        let raw2 = r#"Checking [TOOL_CALLS][{"name":"list_dir","arguments":{"path":"."}}]"#;
        let (c2, calls2) = extract_tool_calls(raw2, true);
        assert_eq!(c2, "Checking");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].function.name, "list_dir");
    }
}
