//! What the engine's state ([`crate::llm_engine`]) reads and replaces of a
//! session for the component cache: the host frontier a checkpoint's
//! metadata carries ([`crate::continuation`]), the start and end of an
//! in-place restore and the reset of a reassigned slot (the `Session` side
//! of Gufo's `ContinuationAdapter`).

use super::*;
use crate::ngram::NgramHistory;

/// The logical frontier of a component checkpoint, beside its device state
/// (the fields of `continuation_adapter.cpp`'s `Metadata`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Frontier {
    pub target: u32,
    pub draft: u32,
    pub blocks: u32,
    pub draft_blocks: u32,
    /// First position whose trunk row the draft block may still read.
    pub hidden_base: u32,
    pub residual_valid: bool,
    pub ngram: NgramHistory,
    pub policy: LengthState,
    pub lookup: LookupState,
}

impl Session {
    pub(crate) fn native(&self) -> &state::Session {
        &self.native
    }

    pub(crate) fn native_mut(&mut self) -> &mut state::Session {
        &mut self.native
    }

    /// Whether a capture's preparation needs the model: chained recurrent
    /// rows to apply first, or a DFlash2 window whose header the capture
    /// writes. Without either it reads the state the last pass left.
    pub(crate) fn capture_needs_model(&self) -> bool {
        self.native.gdn_deferred() || self.d2.is_some()
    }

    /// The token history, also while a sync runs or after a failed step
    /// (the public accessor hides it then): a boundary capture and a guard
    /// read it.
    pub(crate) fn history(&self) -> &[i32] {
        &self.tokens
    }

    /// The frontier logits, also while a sync runs.
    pub(crate) fn frontier_logits(&self) -> &[f32] {
        &self.logits
    }

    /// The token history a restore rewrites in place.
    pub(crate) fn tokens_mut(&mut self) -> &mut [i32] {
        &mut self.tokens
    }

    /// The frontier logits a restore rewrites in place.
    pub(crate) fn logits_mut(&mut self) -> &mut [f32] {
        &mut self.logits
    }

    /// Trunk rows the draft block may still read (`KeptHiddenRows`).
    pub(crate) fn kept_rows(&self) -> u32 {
        self.kept_hidden_rows()
    }

    /// The image identity of the first `token_count` tokens.
    pub(crate) fn image_identity_of(&self, token_count: usize) -> &[u8] {
        self.image_identity(token_count)
    }

    /// The frontier of the session's native state at `native`, a live
    /// session or an in-pass checkpoint's, whose kept trunk rows are
    /// `hidden_rows`.
    pub(crate) fn frontier(&self, native: &state::Session, hidden_rows: u32) -> Frontier {
        let (draft, draft_blocks, residual_valid) =
            native.mtp.as_ref().map_or((0, 0, false), |m| (m.position, m.blocks, m.residual_valid));
        Frontier {
            target: native.position,
            draft,
            blocks: native.blocks,
            draft_blocks,
            hidden_base: native.position - hidden_rows,
            residual_valid,
            ngram: native.ngram,
            policy: self.draft_length.state(),
            lookup: self.lookup.save(),
        }
    }
}

impl Model {
    /// The stream every session's device state belongs to.
    pub(crate) fn stream(&self) -> &Stream {
        self.executor.stream()
    }

    /// Draft tokens a verification takes at most; also the trunk rows the
    /// draft block keeps.
    pub(crate) fn max_speculative(&self) -> u32 {
        self.executor.options().max_speculative
    }

    /// Rows a verification takes at most: drafts in a speculative session,
    /// grammar forced tokens in an autoregressive one (Gufo #1855).
    pub(crate) fn max_verify(&self) -> u32 {
        self.executor.options().max_verify
    }

    /// The executor storage of an in-pass checkpoint a paused sync reached.
    pub(crate) fn checkpoint_storage(&self, slot: usize) -> Result<&CheckpointStorage, String> {
        self.executor.checkpoint_storage(slot)
    }

    /// Sessions take the YaRN factor their positions need.
    pub(crate) fn dynamic_yarn(&self) -> bool {
        self.executor.dynamic_yarn()
    }

    /// Writes key rows `first..first + count` of `rows` (a cache of `native`
    /// from row 0) as the native rotation would have written them into
    /// `destination` (`CopyNativeKeys`).
    pub(crate) fn copy_native_keys(
        &self,
        native: &state::Session,
        rows: gufo_hip::DeviceSlice<'_, gufo_hip::F16>,
        first: u32,
        count: u32,
        pooled: bool,
        destination: gufo_hip::DeviceSliceMut<'_, gufo_hip::F16>,
    ) -> Result<(), String> {
        self.executor.copy_native_keys(
            native,
            rows,
            first,
            count,
            pooled,
            destination,
            self.executor.stream(),
        )
    }

    /// Starts an in-place restore of `target` tokens (`BeginRestore` after its
    /// guard): drains the session's queued work, has borrowing snapshots copy
    /// their rows out, and sizes the token history and logits the loads
    /// rewrite. The session refuses execution until
    /// [`finish_component_restore`](Self::finish_component_restore). The K/V
    /// rows are backed by the adapter's restore plan, the loads and the
    /// validation (Gufo #1308), not here: a restore that maps a checkpoint's
    /// pages needs no pages of its own for them.
    pub(crate) fn begin_component_restore(
        &mut self,
        s: &mut Session,
        target: u32,
    ) -> Result<(), String> {
        self.executor.stream().synchronize().map_err(|e| format!("restore drain: {e}"))?;
        s.native.preserve(0, 0)?;
        s.valid = false;
        // The loads overwrite the recurrent state and history.
        s.native.chain.discard();
        // Greedy anchors and the draft table follow the rewritten history.
        s.anchor_hint = None;
        // The restore rewrites the tokens in place, not through a snapshot.
        // The line view notices a rewritten history itself.
        s.lookup.clear();
        s.think_close = ThinkClose::default();
        s.tokens.resize(target as usize, 0);
        s.draft_vocab_stale = true;
        s.logits.resize(self.vocab_size() as usize, 0.0);
        // A restore without the drafter's window restores none.
        self.d2_begin_restore(s)
    }

    /// Applies a restored frontier whose loads completed (`Validate`). False
    /// when it does not fit this session or the attached request: the policy
    /// state, the prompt-lookup state, the kept trunk rows or the image
    /// identity (`image`, empty for a text prefix).
    pub(crate) fn finish_component_restore(
        &mut self,
        s: &mut Session,
        f: &Frontier,
        image: &[u8],
    ) -> Result<bool, String> {
        let mut policy = s.draft_length;
        if f.hidden_base > f.target
            || f.target - f.hidden_base > self.executor.options().max_speculative
            || (f.residual_valid && f.draft == 0)
            || !policy.restore(&f.policy)
            || !f.lookup.valid(f.target as usize)
        {
            return Ok(false);
        }
        let identity = s.image_identity(f.target as usize);
        if !image.is_empty() && identity != image {
            return Ok(false);
        }
        let stream = self.executor.stream();
        match &s.image_prompt {
            // Keep the attached request's future images as well as its
            // matching computed prefix, also for a checkpoint before the
            // first image.
            Some(prompt) if !image.is_empty() || identity.is_empty() => s
                .native
                .vision
                .restore_layout(&prompt.rope, stream)
                .map_err(|e| e.message().to_string())?,
            _ => {
                s.native
                    .vision
                    .configure(None, None, stream)
                    .map_err(|e| e.message().to_string())?;
                s.image_prompt = None;
            }
        }
        stream.synchronize().map_err(|e| format!("restore drain: {e}"))?;
        let native = &mut s.native;
        native.position = f.target;
        native.blocks = f.blocks;
        if let Some(mtp) = &mut native.mtp {
            mtp.position = f.draft;
            mtp.blocks = f.draft_blocks;
            mtp.residual_valid = f.residual_valid;
        }
        native.ngram = f.ngram;
        native.spec_base = f.target;
        native.spec_tokens = 0;
        // Cached keys hold the native rotation whatever factor wrote them, so
        // one history serves sessions at any factor; the next step moves the
        // session to the factor its positions need.
        self.executor.adopt_yarn_factor(native, 1.0);
        s.hidden_base = f.hidden_base;
        s.draft_length = policy;
        s.lookup.restore(f.lookup);
        s.think_close = ThinkClose::default();
        s.draft_token = 0;
        s.stats = SpeculativeStats::default();
        // The drafter restarts at the frontier, from its cached window when
        // the restore brought one (rebuilt before its next use).
        self.d2_finish_restore(s, f.target)?;
        s.valid = true;
        Ok(true)
    }

    /// Empties a slot the cache reassigns or invalidates (`ResetImpl`); a
    /// healthy speculative session keeps its verification scratch and
    /// graphs. Waits
    /// for the queued zero fills, so a failed fill is reported here.
    pub(crate) fn reset_component(
        &mut self,
        s: &mut Session,
        reuse_scratch: bool,
    ) -> Result<(), String> {
        if reuse_scratch {
            self.reset_reusing_scratch(s);
        } else {
            self.reset(s);
        }
        self.executor.stream().synchronize().map_err(|e| format!("reset drain: {e}"))?;
        if !s.valid {
            return Err("Flash-Next session reset failed".into());
        }
        Ok(())
    }
}
