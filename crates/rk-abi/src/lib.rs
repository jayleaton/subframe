//! Backend-agnostic C-ABI types connecting the recipe-kit Rust shell to model cores.

/// Current C-ABI major version negotiated between shell and model core.
pub const RK_ABI_VERSION: u32 = 1;

/// Status codes returned across the C-ABI boundary.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RkStatus {
    Ok = 0,
    InvalidArg = 1,
    Unsupported = 2,
    OutOfMemory = 3,
    BackendError = 4,
    ContextExceeded = 5,
    Cancelled = 6,
}

/// Target compute backend advertised by a model core.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RkBackend {
    Cpu = 0,
    Cuda = 1,
    Hip = 2,
    Metal = 3,
}

impl RkBackend {
    /// Canonical lowercase backend identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Hip => "hip",
            Self::Metal => "metal",
        }
    }
}

/// Element storage data type across weight, activation, and KV descriptors.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RkDType {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Fp8E4M3 = 3,
    Fp4E2M1 = 4,
    Int8 = 5,
    Int4 = 6,
}

/// Static capability descriptor returned by a loaded model core.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RkCoreCaps {
    pub abi_version: u32,
    pub backend: RkBackend,
    pub max_context_tokens: u32,
    pub max_batch_size: u32,
    pub supports_prefix_cache: u8,
    pub supports_speculative: u8,
    pub supports_deterministic_seed: u8,
    pub _reserved: u8,
}

impl RkCoreCaps {
    /// Returns true if the core's ABI version matches this shell's ABI version.
    #[must_use]
    pub const fn is_compatible(&self) -> bool {
        self.abi_version == RK_ABI_VERSION
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn abi_types_have_stable_repr_c_layout() {
        assert_eq!(size_of::<RkStatus>(), 4);
        assert_eq!(size_of::<RkBackend>(), 4);
        assert_eq!(size_of::<RkDType>(), 4);
        assert_eq!(size_of::<RkCoreCaps>(), 20);
    }

    #[test]
    fn caps_compatibility_checks_version() {
        let caps = RkCoreCaps {
            abi_version: RK_ABI_VERSION,
            backend: RkBackend::Cuda,
            max_context_tokens: 131_072,
            max_batch_size: 64,
            supports_prefix_cache: 1,
            supports_speculative: 1,
            supports_deterministic_seed: 1,
            _reserved: 0,
        };
        assert!(caps.is_compatible());
        assert_eq!(caps.backend.as_str(), "cuda");
    }
}
