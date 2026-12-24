//! Deterministic offline stand-in core for testing the shell without a GPU.

use rk_abi::{RK_ABI_VERSION, RkBackend, RkCoreCaps};

/// Offline deterministic stand-in implementing the `rk-abi` capability surface.
#[derive(Debug, Clone, Copy)]
pub struct MockCore {
    caps: RkCoreCaps,
}

impl Default for MockCore {
    fn default() -> Self {
        Self::new(49_152, 16)
    }
}

impl MockCore {
    /// Create a mock core with explicit context and batch limits.
    #[must_use]
    pub const fn new(max_context_tokens: u32, max_batch_size: u32) -> Self {
        Self {
            caps: RkCoreCaps {
                abi_version: RK_ABI_VERSION,
                backend: RkBackend::Cpu,
                max_context_tokens,
                max_batch_size,
                supports_prefix_cache: 1,
                supports_speculative: 1,
                supports_deterministic_seed: 1,
                _reserved: 0,
            },
        }
    }

    /// Return the static ABI capabilities advertised by this core.
    #[must_use]
    pub const fn caps(&self) -> RkCoreCaps {
        self.caps
    }

    /// Deterministically produce `count` token IDs from prompt tokens and optional seed.
    #[must_use]
    pub fn generate_tokens(&self, prompt: &[u32], seed: u64, count: usize) -> Vec<u32> {
        let mut state = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
        for &tok in prompt {
            state ^= u64::from(tok);
            state = state.wrapping_mul(0x0100_0000_01b3);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            out.push(((state >> 32) as u32) % 32_000);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_core_is_deterministic_and_seed_sensitive() {
        let core = MockCore::default();
        assert!(core.caps().is_compatible());
        let a = core.generate_tokens(&[1, 2, 3], 42, 8);
        let b = core.generate_tokens(&[1, 2, 3], 42, 8);
        let c = core.generate_tokens(&[1, 2, 3], 43, 8);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
