//! Error and status types for the safe `rk-abi` wrapper.

use crate::consts::{
    LMF_ERR_ABI_MISMATCH, LMF_ERR_BACKEND, LMF_ERR_BUFFER_TOO_SMALL, LMF_ERR_INTERNAL,
    LMF_ERR_INVALID_ARG, LMF_ERR_INVALID_SLOT, LMF_ERR_IO, LMF_ERR_NO_FREE_SLOTS,
    LMF_ERR_OUT_OF_MEMORY, LMF_ERR_STATE_NOT_REPLAYABLE, LMF_ERR_UNSUPPORTED, LMF_ERR_WEIGHTS,
    LMF_OK, LmfStatus,
};
use core::fmt;

/// Typed representation of C ABI `LmfStatus` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusCode {
    Ok,
    InvalidArg,
    AbiMismatch,
    OutOfMemory,
    NoFreeSlots,
    InvalidSlot,
    Unsupported,
    Io,
    Backend,
    Weights,
    StateNotReplayable,
    BufferTooSmall,
    Internal,
    Unknown(LmfStatus),
}

impl StatusCode {
    #[must_use]
    pub const fn from_raw(raw: LmfStatus) -> Self {
        match raw {
            LMF_OK => Self::Ok,
            LMF_ERR_INVALID_ARG => Self::InvalidArg,
            LMF_ERR_ABI_MISMATCH => Self::AbiMismatch,
            LMF_ERR_OUT_OF_MEMORY => Self::OutOfMemory,
            LMF_ERR_NO_FREE_SLOTS => Self::NoFreeSlots,
            LMF_ERR_INVALID_SLOT => Self::InvalidSlot,
            LMF_ERR_UNSUPPORTED => Self::Unsupported,
            LMF_ERR_IO => Self::Io,
            LMF_ERR_BACKEND => Self::Backend,
            LMF_ERR_WEIGHTS => Self::Weights,
            LMF_ERR_STATE_NOT_REPLAYABLE => Self::StateNotReplayable,
            LMF_ERR_BUFFER_TOO_SMALL => Self::BufferTooSmall,
            LMF_ERR_INTERNAL => Self::Internal,
            other => Self::Unknown(other),
        }
    }

    #[must_use]
    pub const fn as_raw(self) -> LmfStatus {
        match self {
            Self::Ok => LMF_OK,
            Self::InvalidArg => LMF_ERR_INVALID_ARG,
            Self::AbiMismatch => LMF_ERR_ABI_MISMATCH,
            Self::OutOfMemory => LMF_ERR_OUT_OF_MEMORY,
            Self::NoFreeSlots => LMF_ERR_NO_FREE_SLOTS,
            Self::InvalidSlot => LMF_ERR_INVALID_SLOT,
            Self::Unsupported => LMF_ERR_UNSUPPORTED,
            Self::Io => LMF_ERR_IO,
            Self::Backend => LMF_ERR_BACKEND,
            Self::Weights => LMF_ERR_WEIGHTS,
            Self::StateNotReplayable => LMF_ERR_STATE_NOT_REPLAYABLE,
            Self::BufferTooSmall => LMF_ERR_BUFFER_TOO_SMALL,
            Self::Internal => LMF_ERR_INTERNAL,
            Self::Unknown(code) => code,
        }
    }
}

impl fmt::Display for StatusCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => write!(f, "LMF_OK"),
            Self::InvalidArg => write!(f, "LMF_ERR_INVALID_ARG"),
            Self::AbiMismatch => write!(f, "LMF_ERR_ABI_MISMATCH"),
            Self::OutOfMemory => write!(f, "LMF_ERR_OUT_OF_MEMORY"),
            Self::NoFreeSlots => write!(f, "LMF_ERR_NO_FREE_SLOTS"),
            Self::InvalidSlot => write!(f, "LMF_ERR_INVALID_SLOT"),
            Self::Unsupported => write!(f, "LMF_ERR_UNSUPPORTED"),
            Self::Io => write!(f, "LMF_ERR_IO"),
            Self::Backend => write!(f, "LMF_ERR_BACKEND"),
            Self::Weights => write!(f, "LMF_ERR_WEIGHTS"),
            Self::StateNotReplayable => write!(f, "LMF_ERR_STATE_NOT_REPLAYABLE"),
            Self::BufferTooSmall => write!(f, "LMF_ERR_BUFFER_TOO_SMALL"),
            Self::Internal => write!(f, "LMF_ERR_INTERNAL"),
            Self::Unknown(code) => write!(f, "LMF_ERR_UNKNOWN({code})"),
        }
    }
}

/// Errors produced while loading a core library or invoking its C ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbiError {
    Status {
        code: StatusCode,
        message: String,
    },
    LibraryLoad(String),
    SymbolNotFound(String),
    NullVtable,
    VtableTooSmall {
        found: u32,
        expected: u32,
    },
    AbiVersionMismatch {
        found_major: u32,
        found_minor: u32,
        expected_major: u32,
    },
    MissingRequiredFn(&'static str),
    IncompleteOptionalGroup(&'static str),
    NullOutputPointer(&'static str),
    InteriorNul(&'static str),
    InvalidArgument(&'static str),
    Unsupported(&'static str),
    InvalidDescriptor {
        descriptor: &'static str,
        reason: String,
    },
    CapabilityMismatch {
        capability: &'static str,
        detail: &'static str,
    },
    InvalidConfig {
        field: &'static str,
        reason: String,
    },
}

impl fmt::Display for AbiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status { code, message } => {
                if message.is_empty() {
                    write!(f, "core ABI error: {code}")
                } else {
                    write!(f, "core ABI error: {code}: {message}")
                }
            }
            Self::LibraryLoad(err) => write!(f, "failed to load core library: {err}"),
            Self::SymbolNotFound(err) => {
                write!(f, "core library missing lmf_core_export_v1 symbol: {err}")
            }
            Self::NullVtable => write!(f, "lmf_core_export_v1 returned NULL"),
            Self::VtableTooSmall { found, expected } => {
                write!(f, "vtable struct_size {found} < expected {expected}")
            }
            Self::AbiVersionMismatch {
                found_major,
                found_minor,
                expected_major,
            } => write!(
                f,
                "incompatible core ABI version {found_major}.{found_minor} (expected major {expected_major})"
            ),
            Self::MissingRequiredFn(name) => write!(f, "core vtable missing required fn `{name}`"),
            Self::IncompleteOptionalGroup(group) => {
                write!(
                    f,
                    "core vtable partially populated optional `{group}` hooks"
                )
            }
            Self::NullOutputPointer(name) => {
                write!(f, "core returned NULL output pointer `{name}`")
            }
            Self::InteriorNul(field) => write!(f, "argument `{field}` contains an interior NUL"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Unsupported(feature) => write!(f, "core does not support `{feature}`"),
            Self::InvalidDescriptor { descriptor, reason } => {
                write!(f, "invalid core descriptor `{descriptor}`: {reason}")
            }
            Self::CapabilityMismatch { capability, detail } => {
                write!(f, "core capability mismatch for `{capability}`: {detail}")
            }
            Self::InvalidConfig { field, reason } => {
                write!(f, "invalid core configuration `{field}`: {reason}")
            }
        }
    }
}

impl std::error::Error for AbiError {}
