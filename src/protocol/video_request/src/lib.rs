//! `POST /v1/videos` bodies (JSON or RFC 7578 multipart) decoded into the
//! values the server builds its video job from: Gufo v0.40.0's
//! `src/protocol/video_request`, whose decoder (`body.rs`, `form.rs`,
//! `options.rs` and `decode` below) is taken verbatim with the checks, check
//! order and error messages of the handler it replaced, without the C ABI
//! (`include/gufo/video_request.h`, `gufo_video_decode`, `GufoVideoRequest`,
//! `GufoVideoHost`, `GufoVideoDecode`, the `c_abi` test and the
//! `tests/no_memory.rs` allocator test): the server implements [`Host`] in
//! Rust where Gufo passes C callbacks, and the accepted strings are byte
//! slices where Gufo lends byte ranges (`GufoVideoText`), as in
//! `gufo-image-request`. The checks that need the model's presets stay with
//! the server (`video_api.rs` of `gufo-serve`).

#![forbid(unsafe_code)]

mod body;
mod form;
mod options;

use std::borrow::Cow;

/// `GufoVideoText`: a byte range the decoder lends, here a slice.
pub type GufoVideoText<'a> = &'a [u8];

/// `GufoVideoKeyframe`, the values of the keyframe sources: the member is
/// absent, a file part (the bytes are the upload), a string starting
/// `data:` (the bytes are it), or any other value.
pub const KEYFRAME_NONE: u8 = 0;
pub const KEYFRAME_UPLOAD: u8 = 1;
pub const KEYFRAME_DATA_URL: u8 = 2;
pub const KEYFRAME_INVALID: u8 = 3;

/// Borrowed from the body; the keyframe sources are `KEYFRAME_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GufoVideoAccepted<'a> {
    /// Normalized.
    pub model: GufoVideoText<'a>,
    pub prompt: GufoVideoText<'a>,
    pub size: GufoVideoText<'a>,
    pub seconds: GufoVideoText<'a>,
    pub preset: GufoVideoText<'a>,
    pub output_format: GufoVideoText<'a>,
    /// `KEYFRAME_UPLOAD` and `KEYFRAME_DATA_URL` only.
    pub first_frame: GufoVideoText<'a>,
    pub last_frame: GufoVideoText<'a>,
    pub seed: u64,
    /// From [`Host::duration_frames`].
    pub duration_frames: i32,
    /// `gufo.frames`, or -1.
    pub frames: i32,
    /// `gufo.selected_frame`, or -1.
    pub selected_frame: i32,
    pub first_frame_source: u8,
    pub last_frame_source: u8,
}

/// As `GufoVideoDecode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// A status (400, or 415 for a body that is neither JSON nor a form),
    /// a code and a message.
    Rejected(i32, &'static str, Cow<'static, [u8]>),
    NoMemory,
    Stopped,
    MultipartInternal,
    Internal,
}

pub type Outcome<T> = Result<T, Failure>;

pub fn reject<T>(
    status: i32,
    code: &'static str,
    message: impl Into<Cow<'static, [u8]>>,
) -> Outcome<T> {
    Err(Failure::Rejected(status, code, message.into()))
}

/// A 400 with `code` and a constant message.
pub fn bad_request<T>(code: &'static str, message: &'static str) -> Outcome<T> {
    reject(400, code, message.as_bytes())
}

/// What the decoder asks of the server.
pub trait Host {
    /// True when `VideoJobService::normalize_model` maps `name` to
    /// "minimax-h3", false when it keeps it.
    fn normalize_model(&mut self, name: &[u8]) -> Outcome<bool>;
    /// The frame count, or the model's message for a 400.
    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<Result<i32, Vec<u8>>>;
    /// Takes the decoded request, borrowed from the body during the call.
    fn accept(&mut self, accepted: &GufoVideoAccepted<'_>) -> Outcome<()>;
}

/// Decodes `body`, read as a form when `content_type` names one; on
/// success `host` has accepted it.
pub fn decode(content_type: &[u8], body: &[u8], host: &mut impl Host) -> Outcome<()> {
    if let Some(fields) = form::read(content_type, body)? {
        return body::decode(form::Fields::Form(&fields), host);
    }
    match form::json(content_type, body)? {
        gufo_json::Value::Object(object) => body::decode(form::Fields::Json(&object), host),
        _ => bad_request("invalid_body", "request body must be a JSON object"),
    }
}

#[cfg(test)]
mod tests;
