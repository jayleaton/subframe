//! Format-agnostic weight tensor descriptors for safetensors, GGUF, and custom quantized stores.

use rk_abi::RkDType;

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
    pub dtype: RkDType,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_desc_computes_element_count() {
        let desc = TensorDesc {
            name: "layers.0.attn.q_proj.weight".to_string(),
            dtype: RkDType::Bf16,
            shape: vec![4096, 4096],
            byte_offset: 0,
            byte_len: 4096 * 4096 * 2,
        };
        assert_eq!(desc.num_elements(), 16_777_216);
    }
}
