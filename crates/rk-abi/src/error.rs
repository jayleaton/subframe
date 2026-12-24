//! Error and status types for the safe `rk-abi` wrapper.

use crate::consts::{
    RK_ERR_ABI_MISMATCH, RK_ERR_BACKEND, RK_ERR_BUFFER_TOO_SMALL, RK_ERR_INTERNAL,
    RK_ERR_INVALID_ARG, RK_ERR_INVALID_SLOT, RK_ERR_IO, RK_ERR_NO_FREE_SLOTS, RK_ERR_OUT_OF_MEMORY,
    RK_ERR_STATE_NOT_REPLAYABLE, RK_ERR_UNSUPPORTED, RK_ERR_WEIGHTS, RK_OK, RkStatus,
};
use core::fmt;

/// Typed representation of C ABI `RkStatus` values.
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
    Unknown(RkStatus),
}

impl StatusCode {
    #[must_use]
    pub const fn from_raw(raw: RkStatus) -> Self {
        match raw {
            RK_OK => Self::Ok,
            RK_ERR_INVALID_ARG => Self::InvalidArg,
            RK_ERR_ABI_MISMATCH => Self::AbiMismatch,
            RK_ERR_OUT_OF_MEMORY => Self::OutOfMemory,
            RK_ERR_NO_FREE_SLOTS => Self::NoFreeSlots,
            RK_ERR_INVALID_SLOT => Self::InvalidSlot,
            RK_ERR_UNSUPPORTED => Self::Unsupported,
            RK_ERR_IO => Self::Io,
            RK_ERR_BACKEND => Self::Backend,
            RK_ERR_WEIGHTS => Self::Weights,
            RK_ERR_STATE_NOT_REPLAYABLE => Self::StateNotReplayable,
            RK_ERR_BUFFER_TOO_SMALL => Self::BufferTooSmall,
            RK_ERR_INTERNAL => Self::Internal,
            other => Self::Unknown(other),
        }
    }

    #[must_use]
    pub const fn as_raw(self) -> RkStatus {
        match self {
            Self::Ok => RK_OK,
            Self::InvalidArg => RK_ERR_INVALID_ARG,
            Self::AbiMismatch => RK_ERR_ABI_MISMATCH,
            Self::OutOfMemory => RK_ERR_OUT_OF_MEMORY,
            Self::NoFreeSlots => RK_ERR_NO_FREE_SLOTS,
            Self::InvalidSlot => RK_ERR_INVALID_SLOT,
            Self::Unsupported => RK_ERR_UNSUPPORTED,
            Self::Io => RK_ERR_IO,
            Self::Backend => RK_ERR_BACKEND,
            Self::Weights => RK_ERR_WEIGHTS,
            Self::StateNotReplayable => RK_ERR_STATE_NOT_REPLAYABLE,
            Self::BufferTooSmall => RK_ERR_BUFFER_TOO_SMALL,
            Self::Internal => RK_ERR_INTERNAL,
            Self::Unknown(code) => code,
        }
    }
}

impl fmt::Display for StatusCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => write!(f, "RK_OK"),
            Self::InvalidArg => write!(f, "RK_ERR_INVALID_ARG"),
            Self::AbiMismatch => write!(f, "RK_ERR_ABI_MISMATCH"),
            Self::OutOfMemory => write!(f, "RK_ERR_OUT_OF_MEMORY"),
            Self::NoFreeSlots => write!(f, "RK_ERR_NO_FREE_SLOTS"),
            Self::InvalidSlot => write!(f, "RK_ERR_INVALID_SLOT"),
            Self::Unsupported => write!(f, "RK_ERR_UNSUPPORTED"),
            Self::Io => write!(f, "RK_ERR_IO"),
            Self::Backend => write!(f, "RK_ERR_BACKEND"),
            Self::Weights => write!(f, "RK_ERR_WEIGHTS"),
            Self::StateNotReplayable => write!(f, "RK_ERR_STATE_NOT_REPLAYABLE"),
            Self::BufferTooSmall => write!(f, "RK_ERR_BUFFER_TOO_SMALL"),
            Self::Internal => write!(f, "RK_ERR_INTERNAL"),
            Self::Unknown(code) => write!(f, "RK_ERR_UNKNOWN({code})"),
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
                write!(f, "core library missing rk_core_export_v1 symbol: {err}")
            }
            Self::NullVtable => write!(f, "rk_core_export_v1 returned NULL"),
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
        }
    }
}

impl std::error::Error for AbiError {}
