//! The drafter of Inkling 2 Mini (`drafter.hpp`, `dflash2.{hpp,cpp}`):
//! incoai's DFlash2 drafter (a GGUF made by
//! `tools/models/inkling2/convert_dflash2.py`).
//!
//! The target's hidden states at four layer visits (the inputs of visits 5,
//! 23 and 41 and the final normed output) are fused per committed token into
//! context K/V rows of five sliding-window layers ("injection"). A draft
//! block [anchor, mask x 7] at the next positions attends to that context
//! and to itself (non-causal), and a candidate selector chains the proposals
//! through the target head's best candidates per position. The drafter only
//! proposes: the engine's verification checks every proposal exactly, so its
//! arithmetic is not part of the model's numerical contract.
//!
//! [`Drafter`] holds [`dflash2::Dflash2`] (`dflash2.cpp`'s `Drafter::D2`).
//! Gufo removed the checkpoint's own DSpark drafter (#1573): opening a
//! DSpark GGUF is refused with a message naming DFlash2.

mod dflash2;

use std::path::Path;
use std::sync::Arc;

use gufo_core::gguf::Gguf;
use gufo_hip::{DeviceBuffer, DeviceSlice, F16, MappedFile, QuantSlice, Stream};

use crate::engine::{Error, Result};

/// Context layers a session's drafter state holds (`Drafter::kMaxLayers`).
pub const MAX_LAYERS: usize = crate::state_layout::MAX_DRAFT_LAYERS;
/// The drafter's context layers; each keeps a window, a ring
/// (`Drafter::kLayers`).
pub const LAYERS: usize = 5;
/// Context rows a window layer reads; the cache keeps them
/// (`Drafter::kWindow`).
pub const WINDOW: usize = 2048;
/// Proposals of one block (`Drafter::kMaxDraft`).
pub const MAX_DRAFT: usize = 7;
/// Floats of one token's feature row, `[4][2304]` (`kFeatureFloats`).
pub const FEATURE_FLOATS: usize = 4 * 2304;
/// Rows of one batched injection, all sessions together (`kMaxRows`).
pub const MAX_ROWS: usize = 16;
/// Sessions of one batched proposal (`kMaxSessions`).
pub const MAX_SESSIONS: usize = 8;

/// Target tensors the drafter reads (`Drafter::Target`), borrowed from the
/// engine's weights for each call.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    /// Q8_0 `[201024][2304]`.
    pub token_embd: QuantSlice<'a>,
    /// `[2304]`.
    pub token_embd_norm: DeviceSlice<'a, f32>,
    /// The Q8_0 LM head.
    pub output: QuantSlice<'a>,
    /// Text rows of the head.
    pub vocab: u32,
    pub eps: f32,
    /// Of the target's logits.
    pub softcap: f32,
}

/// Per-session drafter state (`Drafter::State`; buffers declared with the
/// session). Context rows of positions `[first, valid)` are injected (after
/// a restore the context starts again at the restored position, and drafts
/// attend to what there is). `f_pos` is the last injected position (a
/// restore checks it); `f`, the removed DSpark drafter's Markov vector, is
/// unused but keeps its place in the cache layout.
pub struct State {
    /// F16 `[cap][1024]` per layer.
    pub k: Vec<DeviceBuffer<F16>>,
    pub v: Vec<DeviceBuffer<F16>>,
    /// Rows per layer (rings).
    pub cap: Vec<usize>,
    /// Whether the layer keeps a window (a ring): every layer does.
    pub window: Vec<bool>,
    /// `[2304]`.
    pub f: DeviceBuffer<f32>,
    pub first: usize,
    pub valid: usize,
    /// None: nothing injected (`static_cast<size_t>(-1)`).
    pub f_pos: Option<usize>,
}

impl State {
    /// No context (`Engine::Reset`).
    pub fn clear(&mut self) {
        self.first = 0;
        self.valid = 0;
        self.f_pos = None;
    }
}

/// One session's rows of a batched injection (`Drafter::Rows`).
pub struct Rows<'a> {
    pub st: &'a mut State,
    /// `[n][4][2304]`.
    pub feats: DeviceSlice<'a, f32>,
    pub pos0: usize,
    pub n: usize,
}

/// After proposal i (1-based) with the probabilities so far: whether to
/// draft the next one (`Drafter::More`).
pub type More<'a> = &'a mut dyn FnMut(usize, &[f32]) -> bool;

/// Coupled proposals for a request that samples with temperature only (the
/// target sampler's linear draw): proposal i is drawn from the drafter's
/// distribution with `u[i - 1]`, the uniform the target's selection after
/// proposal i - 1 will use (`Drafter::Coupled`). None: greedy proposals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coupled {
    pub temperature: f32,
    pub min_p: f32,
    pub u: [f32; MAX_DRAFT],
}

impl Default for Coupled {
    fn default() -> Self {
        Self { temperature: 1.0, min_p: 0.0, u: [0.0; MAX_DRAFT] }
    }
}

/// One session's proposal of a batch (`Drafter::Request`).
pub struct Request<'a> {
    pub st: &'a mut State,
    pub anchor: i32,
    pub pos: usize,
    pub n: usize,
    /// At least `n` entries.
    pub out: &'a mut [i32],
    pub confidence: Option<&'a mut [f32]>,
    pub more: Option<More<'a>>,
    pub coupled: Option<&'a Coupled>,
    /// Out: drafts written.
    pub done: usize,
}

/// A loaded drafter (`Drafter`): its weights and scratch on the device.
pub struct Drafter {
    d2: Box<dflash2::Dflash2>,
}

impl Drafter {
    /// Loads the DFlash2 draft GGUF at `path` (`Drafter::Open`); a DSpark
    /// GGUF is refused.
    pub fn open(stream: &Stream, path: &Path, target: &Target<'_>) -> Result<Self> {
        let file = MappedFile::open(path)
            .map_err(|e| Error::Failed(format!("inkling2: drafter: {}: {e}", path.display())))?;
        let file = Arc::new(file);
        let gguf = Gguf::parse(file.bytes())
            .map_err(|e| Error::Failed(format!("inkling2: drafter: {}: {e}", path.display())))?;
        Ok(Self { d2: Box::new(dflash2::Dflash2::open(stream, &file, &gguf, target)?) })
    }

    pub fn weight_bytes(&self) -> usize {
        self.d2.weight_bytes()
    }

    /// Whether [`Self::propose`] can run at `pos` (context present).
    pub fn ready(&self, st: &State, pos: usize) -> bool {
        pos > 0 && st.valid == pos
    }

    /// Injects the features `[n][4][2304]` of positions `[pos0, pos0 + n)`
    /// (`Inject`). After a gap (`pos0 > valid`) the context restarts at
    /// `pos0`.
    pub fn inject(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        st: &mut State,
        feats: DeviceSlice<'_, f32>,
        pos0: usize,
        n: usize,
    ) -> Result<()> {
        self.d2.inject_rows(stream, target, &mut [Rows { st, feats, pos0, n }])
    }

    /// [`Self::inject`] for several sessions' rows ([`MAX_ROWS`] in all) at
    /// once: every context weight is read once for all of them
    /// (`InjectRows`).
    pub fn inject_rows(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        rows: &mut [Rows<'_>],
    ) -> Result<()> {
        self.d2.inject_rows(stream, target, rows)
    }

    /// The prefill injection's scratch for `rows` rows
    /// (`PrefillScratchFloats` + `SetPrefillScratch`): allocated once
    /// before the first [`Self::inject_prefill16`].
    pub fn ensure_prefill_scratch(&mut self, stream: &Stream, rows: usize) -> Result<()> {
        self.d2.ensure_prefill_scratch(stream, rows)
    }

    /// Prefill injection (`InjectPrefill16`): the features as F16
    /// (`[n][4][2304]`) through dense F16 GEMMs (every row the same whatever
    /// the chunking; decode steps' rows take the int8 GEMVs).
    pub fn inject_prefill16(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        st: &mut State,
        feats: DeviceSlice<'_, F16>,
        pos0: usize,
        n: usize,
    ) -> Result<()> {
        self.d2.inject_prefill16(stream, target, st, feats, pos0, n)
    }

    /// Up to `n` (<= [`MAX_DRAFT`]) proposals after `anchor` at `pos`, and
    /// optionally each one's draft probability (`Propose`: a batch of one).
    /// Returns how many were drafted.
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        st: &mut State,
        anchor: i32,
        pos: usize,
        n: usize,
        out: &mut [i32],
        confidence: Option<&mut [f32]>,
        more: Option<More<'_>>,
        coupled: Option<&Coupled>,
    ) -> Result<usize> {
        // (the closure's trait object lifetime shortens to the request's)
        let more = more.map(|more| more as More<'_>);
        let mut r = [Request { st, anchor, pos, n, out, confidence, more, coupled, done: 0 }];
        self.propose_batch(stream, target, &mut r)?;
        Ok(r[0].done)
    }

    /// Proposals of several sessions at once (up to [`MAX_SESSIONS`]): each
    /// request's drafts are those a lone [`Self::propose`] gives, and every
    /// weight row is read once for all of them (`ProposeBatch`).
    pub fn propose_batch(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        requests: &mut [Request<'_>],
    ) -> Result<()> {
        self.d2.propose_batch(stream, target, requests)
    }
}
