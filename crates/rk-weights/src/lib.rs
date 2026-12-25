//! Zero-copy `mmap` safetensors parser, multi-shard weight index, and `LmfDType` mapping.

pub mod index;
pub mod safetensors;

pub use index::{ModelConfig, TensorSummary, WeightStore, WeightSummary};
pub use safetensors::{SafetensorsShard, dtype_name, parse_safetensors_dtype};

use rk_abi::LmfDType;
use std::fmt;

/// Supported on-disk weight container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Safetensors,
    Gguf,
    Custom,
}

/// Metadata describing one named tensor inside a weight shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: LmfDType,
    pub shape: Vec<u64>,
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl TensorDesc {
    /// Total element count implied by `shape`.
    #[must_use]
    pub fn num_elements(&self) -> u64 {
        self.shape.iter().copied().product()
    }
}

/// Errors returned while validating or mapping weight manifests and shards.
#[derive(Debug)]
pub enum WeightError {
    Io(std::io::Error),
    Json(serde_json::Error),
    InvalidHeader(String),
    OutOfBounds(String),
    UnsupportedDtype(String),
    InvalidPath(String),
    MissingManifest(String),
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "weight I/O error: {err}"),
            Self::Json(err) => write!(f, "weight JSON parse error: {err}"),
            Self::InvalidHeader(msg) => write!(f, "invalid safetensors header: {msg}"),
            Self::OutOfBounds(msg) => write!(f, "tensor offset out of bounds: {msg}"),
            Self::UnsupportedDtype(dt) => write!(f, "unsupported tensor dtype `{dt}`"),
            Self::InvalidPath(msg) => write!(f, "invalid weight shard path: {msg}"),
            Self::MissingManifest(msg) => write!(f, "missing weight manifest: {msg}"),
        }
    }
}

impl std::error::Error for WeightError {}

impl From<std::io::Error> for WeightError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for WeightError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_desc_computes_element_count() {
        let desc = TensorDesc {
            name: "layers.0.attn.q_proj.weight".to_string(),
            dtype: LmfDType::Bf16,
            shape: vec![4096, 4096],
            byte_offset: 0,
            byte_len: 4096 * 4096 * 2,
        };
        assert_eq!(desc.num_elements(), 16_777_216);
    }
}
