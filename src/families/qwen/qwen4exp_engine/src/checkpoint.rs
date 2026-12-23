//! The checkpoints a prefill pass captures on its way (upstream
//! `PrefillCheckpoint`): the frontier a pass ending after its first `tokens`
//! rows would leave, taken inside the pass instead of splitting it there, up
//! to [`MAX_PASS_CHECKPOINTS`] per pass. The pass writes each checkpoint's
//! mutable state (each linear layer's convolution history and recurrent
//! state, the PLE history, the draft block's kept trunk rows and the
//! boundary logits) into its slot of executor storage; the append-only
//! caches below the boundary stay in the live session, which the rest of
//! the pass only appends to (the raw indexer ring holds top_k + max_batch
//! rows). A snapshot of both equals one of a pass ending at the boundary.
//! With a DFlash2 drafter each slot also holds the drafter's context window
//! at the boundary (`PrefillCheckpoint::dflash_window`), which the engine
//! writes after the pass.

use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut, F16, HipError, Stream};
pub use gufo_qwen4exp_kernels::MAX_PASS_CHECKPOINTS;

use crate::config::Config;
use crate::ngram::{NgramHistory, hash_ngram_rows};
use crate::state::Session;

/// Element offsets of the regions of [`CheckpointStorage`]: the payload
/// order of a snapshot's mutable sections, then the kept trunk rows and the
/// boundary logits.
pub(crate) struct Layout {
    /// Per layer, the convolution history's offset (the recurrent state
    /// follows it) for linear layers.
    linear: Vec<Option<usize>>,
    conv: usize,
    state: usize,
    ple: Option<usize>,
    ple_len: usize,
    hidden: usize,
    hidden_len: usize,
    /// The DFlash2 window: [`crate::executor::DFLASH_PREFILL_ROWS`] encoded
    /// rows of `hidden_size` F16 (as F32 pairs).
    window: usize,
    window_len: usize,
    logits: usize,
    vocab: usize,
    len: usize,
}

impl Layout {
    fn new(c: &Config, max_speculative: u32, has_mtp: bool, dflash2: bool) -> Self {
        let conv = ((c.ssm_conv_kernel - 1) * c.ssm_conv_channels()) as usize;
        let state = (c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim) as usize;
        let mut at = 0;
        let linear = (0..c.num_layers)
            .map(|il| {
                c.is_linear_layer(il).then(|| {
                    let offset = at;
                    at += conv + state;
                    offset
                })
            })
            .collect();
        let ple_len =
            if c.ple_layer.is_some() { (c.ple_conv_history() * c.hc_dim()) as usize } else { 0 };
        let ple = c.ple_layer.is_some().then_some(at);
        at += ple_len;
        let hidden = at;
        let hidden_len = if has_mtp { (max_speculative * c.hc_dim()) as usize } else { 0 };
        at += hidden_len;
        let window = at;
        let window_len = if dflash2 {
            crate::executor::DFLASH_PREFILL_ROWS as usize * c.hidden_size as usize / 2
        } else {
            0
        };
        at += window_len;
        let logits = at;
        let vocab = c.vocab_size as usize;
        Self {
            linear,
            conv,
            state,
            ple,
            ple_len,
            hidden,
            hidden_len,
            window,
            window_len,
            logits,
            vocab,
            len: logits + vocab,
        }
    }
}

/// One checkpoint slot of executor storage a checkpointed pass writes;
/// shared scratch, consumed before the next forward.
pub(crate) struct CheckpointStorage {
    buffer: DeviceBuffer<f32>,
    layout: Layout,
}

impl CheckpointStorage {
    /// Slot 0 lives as long as the executor (`persistent`); the others only
    /// while a pass with several checkpoints runs. `drafters`: an MTP block
    /// and a DFlash2 drafter are attached.
    pub fn new(
        stream: &Stream,
        c: &Config,
        max_speculative: u32,
        (has_mtp, dflash2): (bool, bool),
        persistent: bool,
    ) -> Result<Self, HipError> {
        let layout = Layout::new(c, max_speculative, has_mtp, dflash2);
        let buffer = if persistent {
            stream.alloc_persistent::<f32>(layout.len)?
        } else {
            stream.alloc::<f32>(layout.len)?
        };
        Ok(Self { buffer, layout })
    }

    /// Device bytes the storage occupies once allocated.
    pub fn bytes(c: &Config, max_speculative: u32, has_mtp: bool, dflash2: bool) -> usize {
        Layout::new(c, max_speculative, has_mtp, dflash2).len * 4
    }

    /// Bytes of a snapshot's mutable prefix: each linear layer's history and
    /// state, and the PLE history.
    pub fn mutable_bytes(c: &Config) -> usize {
        Layout::new(c, 0, false, false).hidden * 4
    }

    fn range(&self, at: usize, len: usize) -> std::ops::Range<usize> {
        at..at + len
    }

    /// Layer `layer`'s convolution history and recurrent state.
    pub fn linear_mut(
        &mut self,
        layer: usize,
    ) -> Option<(DeviceSliceMut<'_, f32>, DeviceSliceMut<'_, f32>)> {
        let at = self.layout.linear.get(layer).copied().flatten()?;
        let (conv, state) = (self.layout.conv, self.layout.state);
        let (history, rest) = self.buffer.slice_mut(at..at + conv + state).split_at(conv);
        Some((history, rest))
    }

    pub fn linear(&self, layer: usize) -> Option<(DeviceSlice<'_, f32>, DeviceSlice<'_, f32>)> {
        let at = self.layout.linear.get(layer).copied().flatten()?;
        let (conv, state) = (self.layout.conv, self.layout.state);
        Some((
            self.buffer.slice(self.range(at, conv)),
            self.buffer.slice(self.range(at + conv, state)),
        ))
    }

    pub fn ple_mut(&mut self) -> Option<DeviceSliceMut<'_, f32>> {
        let at = self.layout.ple?;
        Some(self.buffer.slice_mut(at..at + self.layout.ple_len))
    }

    pub fn ple(&self) -> Option<DeviceSlice<'_, f32>> {
        let at = self.layout.ple?;
        Some(self.buffer.slice(self.range(at, self.layout.ple_len)))
    }

    pub fn hidden_mut(&mut self) -> DeviceSliceMut<'_, f32> {
        let at = self.layout.hidden;
        self.buffer.slice_mut(at..at + self.layout.hidden_len)
    }

    pub fn hidden(&self) -> DeviceSlice<'_, f32> {
        self.buffer.slice(self.range(self.layout.hidden, self.layout.hidden_len))
    }

    /// The DFlash2 window (`dflash_window`), `None` without a drafter.
    pub fn window_mut(&mut self) -> Option<DeviceSliceMut<'_, F16>> {
        let at = self.layout.window;
        (self.layout.window_len != 0)
            .then(|| self.buffer.slice_mut(at..at + self.layout.window_len).cast::<F16>())
            .flatten()
    }

    pub fn window(&self) -> Option<DeviceSlice<'_, F16>> {
        (self.layout.window_len != 0)
            .then(|| {
                self.buffer
                    .slice(self.range(self.layout.window, self.layout.window_len))
                    .cast::<F16>()
            })
            .flatten()
    }

    pub fn logits_mut(&mut self) -> DeviceSliceMut<'_, f32> {
        let at = self.layout.logits;
        self.buffer.slice_mut(at..at + self.layout.vocab)
    }

    pub fn logits(&self) -> DeviceSlice<'_, f32> {
        self.buffer.slice(self.range(self.layout.logits, self.layout.vocab))
    }
}

/// Positions and host state of a session at `position` (a frontier a pass
/// ending there leaves), from the session before that pass
/// (`MakePrefillCheckpoint`, `PrefillCheckpointBytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Frontier {
    pub position: u32,
    /// Pooled indexer blocks.
    pub blocks: u32,
    /// The draft block's position and pooled blocks.
    pub mtp: Option<(u32, u32)>,
    /// Kept trunk rows below the frontier.
    pub hidden_rows: u32,
}

impl Frontier {
    /// The frontier at `position`, keeping the trunk rows a pass starting
    /// at `pass_start` (the session's position, or the previous checkpoint
    /// of the same pass) would keep.
    pub fn new(
        c: &Config,
        session: &Session,
        position: u32,
        pass_start: u32,
        max_speculative: u32,
    ) -> Self {
        // Every pass pools the blocks it completes (Gufo #2151).
        let pooled = |at: u32, current: u32| at.checked_div(c.compress_ratio).unwrap_or(current);
        let mtp = session
            .mtp
            .as_ref()
            .filter(|_| session.mtp_enabled)
            .map(|m| (position - 1, pooled(position - 1, m.blocks)));
        Self {
            position,
            blocks: pooled(position, session.blocks),
            mtp,
            hidden_rows: if mtp.is_some() {
                (position - pass_start).min(max_speculative)
            } else {
                0
            },
        }
    }
}

/// A pass's checkpoint after its first `tokens` rows, in storage slot
/// `slot`.
pub struct PrefillCheckpoint {
    pub(crate) tokens: u32,
    pub(crate) slot: usize,
    pub(crate) frontier: Frontier,
    /// The n-gram window past the boundary token.
    pub(crate) ngram: NgramHistory,
    /// The boundary token's logits, read after the pass.
    pub(crate) logits: Vec<f32>,
    /// DFlash2: the valid rows of the slot's drafter window, written after
    /// the pass (`dflash_rows`).
    pub(crate) dflash_rows: u32,
}

impl PrefillCheckpoint {
    /// The checkpoint after `prefix` rows of the prefill chunk `chunk`, the
    /// `slot`-th of its pass, whose previous checkpoint (if any) is at
    /// `previous` rows: any prefix of a text-only pass. A one-row prefix
    /// keeps the draft block's state from before the pass, which must hold
    /// no residual (a pass continuing a prompt replays the draft first).
    pub(crate) fn new(
        c: &Config,
        session: &Session,
        chunk: &[i32],
        prefix: u32,
        previous: u32,
        slot: usize,
        max_speculative: u32,
    ) -> Result<Self, String> {
        let n = chunk.len() as u32;
        if prefix == 0
            || prefix > n
            || slot >= MAX_PASS_CHECKPOINTS
            || previous >= prefix
            || !session.vision.layout().images.is_empty()
        {
            return Err("prefill checkpoint must be in a text pass".into());
        }
        if prefix == 1
            && session.mtp_enabled
            && session.mtp.as_ref().is_some_and(|m| m.residual_valid)
        {
            return Err("a one-row prefill checkpoint cannot keep the draft residual".into());
        }
        let mut ngram = session.ngram;
        if c.ple_layer.is_some() {
            let mut rows = vec![0u32; prefix as usize * c.ple_heads as usize];
            hash_ngram_rows(c, &mut ngram, &chunk[..prefix as usize], &mut rows);
        }
        Ok(Self {
            tokens: prefix,
            slot,
            frontier: Frontier::new(
                c,
                session,
                session.position + prefix,
                session.position + previous,
                max_speculative,
            ),
            ngram,
            logits: vec![0.0; c.vocab_size as usize],
            dflash_rows: 0,
        })
    }
}
