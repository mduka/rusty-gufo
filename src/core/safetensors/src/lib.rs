//! safetensors headers: Gufo 0.38.1's `src/core/safetensors`, whose
//! `dtype.rs`, `entry.rs`, `header.rs` and `layout.rs` are taken verbatim,
//! with the reasons of its C interface and the reading `gufo::safetensors`
//! (`src/core/safetensors.cpp`) does for the model loaders: [`parse_file`]
//! checks the length prefix and the header against the file, and
//! [`Error`]'s message is the C++ `safetensors::Error`'s. Only the header is
//! read; the tensor data stays in the caller's file or mapping.
//!
//! The reader accepts the format of safetensors 0.8 within Gufo's limits:
//! a header of at most 32 MiB with at least one tensor, at most 5
//! dimensions, each at most 2^31 - 1. A tensor without elements holds no
//! bytes and takes no part in the tiling.

#![forbid(unsafe_code)]

mod dtype;
mod entry;
mod header;
mod layout;

pub use dtype::Dtype;
pub use entry::{Entry, MAX_DIMENSION, MAX_RANK};
pub use header::{Failure, Header, METADATA, Rejection, parse};
pub use layout::{LENGTH_BYTES, MAX_HEADER_BYTES, header_length};

/// Why the reader rejects a file: it breaks the format, or one of Gufo's
/// limits, the strictest of the loaders the reader replaced (a header of at
/// most 32 MiB with at least one tensor, at most 5 dimensions, each at most
/// 2^31 - 1). The values are those of `GufoSafetensorsReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The file is shorter than the length prefix.
    File = 1,
    /// The header length is 0, above `MAX_HEADER_BYTES` (a Gufo limit) or
    /// past the file.
    Length = 2,
    /// The header is not JSON.
    Json = 3,
    /// The header is not a JSON object.
    NotObject = 4,
    /// `__metadata__` is neither null nor an object of strings.
    Metadata = 5,
    /// A tensor entry is not an object.
    Entry = 6,
    /// A type is missing, not a string or not a type the format names.
    Dtype = 7,
    /// `shape` or `data_offsets` is missing or not an array, the shape has
    /// more than `MAX_RANK` dimensions (a Gufo limit) or the offsets are not
    /// two.
    Layout = 8,
    /// A dimension is not an integer from 0 to `MAX_DIMENSION` (a Gufo
    /// limit: the format allows larger), the shape holds more bytes than the
    /// payload, or, without elements, its dimensions multiplied in order
    /// overflow 64 bits before the first 0.
    Dimension = 9,
    /// An offset is not an integer, or the offsets do not span exactly the
    /// tensor's bytes within the payload.
    Extent = 10,
    /// Two tensors share bytes, or a tensor without elements lies inside
    /// another's bytes.
    Overlap = 11,
    /// Payload bytes before a tensor belong to none.
    Gap = 12,
    /// Payload bytes after the last tensor belong to none.
    Trailing = 13,
    /// The header holds no tensor.
    Empty = 14,
}
/// A fault: why, and what is wrong in words, for the rejection's message.
pub type Problem = (Reason, &'static str);

/// A file the reader refuses (`safetensors::Error`): its message reads
/// "invalid safetensors header: ", the failing member and ": " if there is
/// one, and what is wrong, or "invalid safetensors file: " for a file
/// shorter than the length prefix; a reader failure says so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// Why, for a rejected file; `None` when the reader itself failed.
    pub reason: Option<Reason>,
    /// The tensor or metadata key that fails; empty when the file or the
    /// header as a whole does.
    pub name: String,
    pub message: String,
}

impl Error {
    fn rejected(rejection: Rejection) -> Self {
        let mut message = if rejection.reason == Reason::File {
            "invalid safetensors file: ".to_string()
        } else {
            "invalid safetensors header: ".to_string()
        };
        if !rejection.name.is_empty() {
            message.push_str(&rejection.name);
            message.push_str(": ");
        }
        message.push_str(&rejection.message);
        Self {
            reason: Some(rejection.reason),
            name: rejection.name,
            message,
        }
    }

    fn failed(message: &str) -> Self {
        Self {
            reason: None,
            name: String::new(),
            message: message.to_string(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// `safetensors::Parse`: the header of the whole file `file`, checked
/// against it. Its tensors' offsets are in the payload, which starts
/// [`LENGTH_BYTES`] plus the header length into the file.
pub fn parse_file(file: &[u8]) -> Result<(Header, u64), Error> {
    let size = file.len() as u64;
    let length = header_length(file, size).map_err(|(reason, message)| {
        Error::rejected(Rejection {
            reason,
            name: String::new(),
            message: message.to_string(),
        })
    })?;
    // `header_length` checked that the header lies within the file.
    let header = file
        .get(LENGTH_BYTES as usize..(LENGTH_BYTES + length) as usize)
        .ok_or_else(|| Error::failed("safetensors header reader failed"))?;
    match parse(header, size) {
        Ok(header) => Ok((header, LENGTH_BYTES + length)),
        Err(Failure::Rejected(rejection)) => Err(Error::rejected(rejection)),
        Err(Failure::NoMemory) => Err(Error::failed("out of memory")),
        Err(Failure::Internal) => Err(Error::failed("safetensors header reader failed")),
    }
}
