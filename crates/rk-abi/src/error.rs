//! Error and status types for the safe `rk-abi` wrapper.

use crate::consts::{
    SF_ERR_ABI_MISMATCH, SF_ERR_BACKEND, SF_ERR_BUFFER_TOO_SMALL, SF_ERR_INTERNAL,
    SF_ERR_INVALID_ARG, SF_ERR_INVALID_SLOT, SF_ERR_IO, SF_ERR_NO_FREE_SLOTS, SF_ERR_OUT_OF_MEMORY,
    SF_ERR_STATE_NOT_REPLAYABLE, SF_ERR_UNSUPPORTED, SF_ERR_WEIGHTS, SF_OK, SfStatus,
};
use core::fmt;

/// Typed representation of C ABI `SfStatus` values.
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
    Unknown(SfStatus),
}

impl StatusCode {
    #[must_use]
    pub const fn from_raw(raw: SfStatus) -> Self {
        match raw {
            SF_OK => Self::Ok,
            SF_ERR_INVALID_ARG => Self::InvalidArg,
            SF_ERR_ABI_MISMATCH => Self::AbiMismatch,
            SF_ERR_OUT_OF_MEMORY => Self::OutOfMemory,
            SF_ERR_NO_FREE_SLOTS => Self::NoFreeSlots,
            SF_ERR_INVALID_SLOT => Self::InvalidSlot,
            SF_ERR_UNSUPPORTED => Self::Unsupported,
            SF_ERR_IO => Self::Io,
            SF_ERR_BACKEND => Self::Backend,
            SF_ERR_WEIGHTS => Self::Weights,
            SF_ERR_STATE_NOT_REPLAYABLE => Self::StateNotReplayable,
            SF_ERR_BUFFER_TOO_SMALL => Self::BufferTooSmall,
            SF_ERR_INTERNAL => Self::Internal,
            other => Self::Unknown(other),
        }
    }

    #[must_use]
    pub const fn as_raw(self) -> SfStatus {
        match self {
            Self::Ok => SF_OK,
            Self::InvalidArg => SF_ERR_INVALID_ARG,
            Self::AbiMismatch => SF_ERR_ABI_MISMATCH,
            Self::OutOfMemory => SF_ERR_OUT_OF_MEMORY,
            Self::NoFreeSlots => SF_ERR_NO_FREE_SLOTS,
            Self::InvalidSlot => SF_ERR_INVALID_SLOT,
            Self::Unsupported => SF_ERR_UNSUPPORTED,
            Self::Io => SF_ERR_IO,
            Self::Backend => SF_ERR_BACKEND,
            Self::Weights => SF_ERR_WEIGHTS,
            Self::StateNotReplayable => SF_ERR_STATE_NOT_REPLAYABLE,
            Self::BufferTooSmall => SF_ERR_BUFFER_TOO_SMALL,
            Self::Internal => SF_ERR_INTERNAL,
            Self::Unknown(code) => code,
        }
    }
}

impl fmt::Display for StatusCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => write!(f, "SF_OK"),
            Self::InvalidArg => write!(f, "SF_ERR_INVALID_ARG"),
            Self::AbiMismatch => write!(f, "SF_ERR_ABI_MISMATCH"),
            Self::OutOfMemory => write!(f, "SF_ERR_OUT_OF_MEMORY"),
            Self::NoFreeSlots => write!(f, "SF_ERR_NO_FREE_SLOTS"),
            Self::InvalidSlot => write!(f, "SF_ERR_INVALID_SLOT"),
            Self::Unsupported => write!(f, "SF_ERR_UNSUPPORTED"),
            Self::Io => write!(f, "SF_ERR_IO"),
            Self::Backend => write!(f, "SF_ERR_BACKEND"),
            Self::Weights => write!(f, "SF_ERR_WEIGHTS"),
            Self::StateNotReplayable => write!(f, "SF_ERR_STATE_NOT_REPLAYABLE"),
            Self::BufferTooSmall => write!(f, "SF_ERR_BUFFER_TOO_SMALL"),
            Self::Internal => write!(f, "SF_ERR_INTERNAL"),
            Self::Unknown(code) => write!(f, "SF_ERR_UNKNOWN({code})"),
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

impl AbiError {
    /// Return the underlying C ABI `StatusCode` when this error originated from an `SfStatus`.
    #[must_use]
    pub const fn status_code(&self) -> Option<StatusCode> {
        match self {
            Self::Status { code, .. } => Some(*code),
            _ => None,
        }
    }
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
                write!(f, "core library missing sf_core_export_v1 symbol: {err}")
            }
            Self::NullVtable => write!(f, "sf_core_export_v1 returned NULL"),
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
