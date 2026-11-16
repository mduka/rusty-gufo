//! The serving spelling of the continuation types the runner pool, the
//! component cache and the scheduler share (`src/cli/serve/continuation_types.hpp`).

use gufo_core::text::{ContinuationInputPrefix, prefix_input_identity};

/// Why a planned checkpoint was not retained (`SnapshotEventReason`); its
/// discriminant is the number `event=snapshot_skipped` logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotEventReason {
    ByteCapacity = 0,
    CaptureFailure = 1,
    ReservationMismatch = 2,
}

/// What a retained checkpoint is for: continuation boundaries take
/// precedence over optional history and retry copies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SnapshotPurpose {
    /// A frontier a conversation resumes from.
    #[default]
    Continuation,
    /// An intermediate prefill checkpoint for edits of earlier history.
    History,
    /// A complete prompt behind a stable boundary, for exact retries.
    Retry,
    /// A continuation boundary learned where two prompts diverged; it stays a
    /// branch point after the older prompt's checkpoints are gone.
    BranchPoint,
}

/// Explains a miss without exposing prompt or token contents.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContinuationLookup {
    /// Empty on a hit; otherwise `no_checkpoint`, `disabled`,
    /// `input_changed` or `prefix_changed`.
    pub miss_reason: &'static str,
    pub common_prefix_tokens: usize,
    pub checkpoint_tokens: usize,
}

/// A request's input identity: the complete one and, for prefixes ending
/// before later inputs (images), the identity each was computed with.
#[derive(Debug, Clone, Copy, Default)]
pub struct InputIdentity<'a> {
    pub complete: &'a [u8],
    pub prefixes: &'a [ContinuationInputPrefix],
}

impl<'a> InputIdentity<'a> {
    /// The identity of the first `token_count` tokens.
    pub fn at(&self, token_count: usize) -> &'a [u8] {
        prefix_input_identity(self.complete, self.prefixes, token_count)
    }
}
