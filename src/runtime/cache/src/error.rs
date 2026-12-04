//! Errors of the cache, mirroring the C++ exception hierarchy: capacity
//! exhaustion permits retention to reclaim (`ResourceExhausted`), an ordinary
//! allocation failure does not (`bad_alloc`), and the remaining kinds refuse
//! the operation.

use std::fmt;
use std::io;

use crate::disk::DiskFileId;

#[derive(Debug)]
pub enum Error {
    /// Actual capacity exhaustion (C++ `ResourceExhausted`): retention may
    /// reclaim eligible owners and retry.
    Exhausted,
    /// The disk budget is exhausted (C++ `DiskCapacityExhausted`, itself a
    /// `ResourceExhausted`).
    DiskExhausted,
    /// An allocation or injected failure (C++ `bad_alloc`): never triggers
    /// policy eviction.
    Alloc,
    InvalidArgument(&'static str),
    /// A broken contract (C++ `logic_error`).
    Logic(&'static str),
    /// Arithmetic overflow of sizes or identifiers.
    Overflow(&'static str),
    /// A stop token ended the operation.
    Cancelled(&'static str),
    /// The execution slot is leased (C++ `SlotBusy`).
    Busy,
    /// A device or host transfer failed.
    Transfer(&'static str),
    /// A runtime failure without its own kind (C++ `runtime_error`).
    Runtime(String),
    /// A dependency of a durable checkpoint is missing or corrupt.
    DiskDependency {
        private_file: bool,
        file: DiskFileId,
    },
    /// Persistent data failed validation.
    Corrupt(String),
    Io(io::Error),
}

impl Error {
    /// Capacity exhaustion that permits reclamation.
    pub fn is_exhausted(&self) -> bool {
        matches!(self, Self::Exhausted | Self::DiskExhausted)
    }

    /// Any allocation refusal (C++ `catch (const std::bad_alloc&)`), including
    /// exhaustion.
    pub fn is_alloc(&self) -> bool {
        matches!(self, Self::Exhausted | Self::DiskExhausted | Self::Alloc)
    }
}

impl Error {
    /// An equal error for another waiter: a failure kept to report more
    /// than once (C++ copies the `exception_ptr`).
    pub(crate) fn duplicate(&self) -> Self {
        match self {
            Self::Exhausted => Self::Exhausted,
            Self::DiskExhausted => Self::DiskExhausted,
            Self::Alloc => Self::Alloc,
            Self::InvalidArgument(message) => Self::InvalidArgument(message),
            Self::Logic(message) => Self::Logic(message),
            Self::Overflow(message) => Self::Overflow(message),
            Self::Cancelled(message) => Self::Cancelled(message),
            Self::Busy => Self::Busy,
            Self::Transfer(message) => Self::Transfer(message),
            Self::Runtime(message) => Self::Runtime(message.clone()),
            Self::DiskDependency { private_file, file } => {
                Self::DiskDependency { private_file: *private_file, file: *file }
            }
            Self::Corrupt(message) => Self::Corrupt(message.clone()),
            Self::Io(error) => Self::Io(match error.raw_os_error() {
                Some(code) => io::Error::from_raw_os_error(code),
                None => io::Error::new(error.kind(), error.to_string()),
            }),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted => f.write_str("cache resources exhausted"),
            Self::DiskExhausted => f.write_str("disk cache capacity exhausted"),
            Self::Alloc => f.write_str("cache allocation failed"),
            Self::InvalidArgument(message)
            | Self::Logic(message)
            | Self::Overflow(message)
            | Self::Cancelled(message)
            | Self::Transfer(message) => f.write_str(message),
            Self::Busy => f.write_str("slot busy"),
            Self::Runtime(message) | Self::Corrupt(message) => f.write_str(message),
            Self::DiskDependency { .. } => f.write_str("invalid disk checkpoint dependency"),
            Self::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// `a + b` for metadata and payload sizes.
pub(crate) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow("cache metadata size overflow"))
}

/// `rows * size` for payload sizes.
pub(crate) fn bytes(rows: u64, size: usize) -> Result<usize> {
    usize::try_from(rows)
        .ok()
        .and_then(|rows| rows.checked_mul(size))
        .ok_or(Error::Overflow("cache payload size overflow"))
}
