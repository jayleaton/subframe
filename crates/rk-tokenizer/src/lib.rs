//! Tokenization interface used by the shell outside the GPU hot path.

/// Minimal tokenizer contract implemented by BPE/SentencePiece adapters and offline stubs.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, tokens: &[u32]) -> String;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
}

/// Byte-level reference tokenizer for offline shell tests without external vocab files.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter_map(|&id| u8::try_from(id).ok())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        257
    }

    fn eos_token_id(&self) -> u32 {
        256
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_round_trips_utf8() {
        let tok = ByteTokenizer;
        let ids = tok.encode("recipe-kit");
        assert_eq!(tok.decode(&ids), "recipe-kit");
        assert_eq!(tok.eos_token_id(), 256);
    }
}
