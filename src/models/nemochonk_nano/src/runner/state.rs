//! A session behind the host's runner (`NemoChonkSlot`, `NemoChonkState`
//! and the session side of `NemoChonkCacheAdapter`): its prompt step, the
//! token it selected ahead, and its parts as the cache reads and writes
//! them.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_core::sampling::{SamplerState, TokenLogprobs, collect_logprobs};
use gufo_core::text::{CancellationCheck, Error, Result, Token};
use gufo_ext_llm::{EngineState, FrontierRow, NO_HEAD, PassProgress, Tokenizer};
use gufo_hip::{DeviceSlice, DeviceSliceMut};
use gufo_mem::StateAccount;

use crate::config::Config;
use crate::engine::{Checkpoints, Engine, InputRows, Part, PassCall, Prefill, Progress, Session};
use crate::error;

use super::continuation::{MTP_ROWS, StateMeta, mtp_rows};
use super::images::StepImage;
use super::prompt::Text;

/// What the runner and its states share.
pub(crate) struct Shared {
    engine: Mutex<Engine>,
    pub text: Text,
    pub config: Config,
    pub mtp: bool,
    /// Values of a logits row that are of tokens: the rest is padding, never
    /// sampled.
    pub logit_width: usize,
}

impl Shared {
    pub fn new(engine: Engine, text: Text) -> Self {
        Self {
            config: engine.config().clone(),
            mtp: engine.has_mtp(),
            logit_width: text.vocab_size().min(Config::VOCAB as usize),
            text,
            engine: Mutex::new(engine),
        }
    }

    pub fn engine(&self) -> MutexGuard<'_, Engine> {
        self.engine.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// [`Self::engine`] unless another thread has it.
    pub fn try_engine(&self) -> Option<MutexGuard<'_, Engine>> {
        match self.engine.try_lock() {
            Ok(engine) => Some(engine),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }
}

pub(crate) fn engine_error(e: error::Error) -> Error {
    match e {
        error::Error::Cancelled => Error::runtime("generation cancelled"),
        error::Error::Invalid(why) => Error::invalid(why),
        error::Error::Failed(why) => Error::runtime(why),
    }
}

/// A token and what the request asked to know of its row.
#[derive(Debug, Clone)]
pub(crate) struct Selection {
    pub token: Token,
    pub logprobs: Option<TokenLogprobs>,
}

/// One prompt step: as many engine passes as memory asks for, or one with
/// checkpoints inside.
pub(crate) struct Step {
    pub tokens: Vec<i32>,
    /// Tokens the passes begun so far take.
    pub begun: usize,
    /// It ends the prompt: its last token's logits are wanted.
    pub logits: bool,
    /// Layer groups of each pass.
    pub groups: usize,
    pub checkpoints: Vec<usize>,
    /// The images it reaches.
    pub images: Vec<StepImage>,
}

/// The checkpoint inside the last pass the session reads as.
struct View {
    captured: Checkpoints,
    at: usize,
}

pub struct NemoChonkState {
    shared: Arc<Shared>,
    pub(crate) session: Session,
    /// The session holds the logits of its last token.
    pub(crate) has_logits: bool,
    /// A token selected but not run: the next step's first, its draw spent.
    pub(crate) pending: Option<Selection>,
    step: Option<Step>,
    view: Option<View>,
    /// A failure or an unfinished restore left the state unusable.
    invalid: bool,
    /// One logits row for the host's sampler.
    row: Vec<f32>,
    cancelled: Option<CancellationCheck>,
}

impl NemoChonkState {
    pub(crate) fn new(shared: Arc<Shared>, session: Session) -> Self {
        Self {
            shared,
            session,
            has_logits: false,
            pending: None,
            step: None,
            view: None,
            invalid: false,
            row: Vec::new(),
            cancelled: None,
        }
    }

    /// Runs `step` to its first pause, checkpoint or end.
    pub(crate) fn begin_step(&mut self, step: Step) -> Result<PassProgress> {
        self.pending = None;
        self.has_logits = false;
        self.run_step(step)
    }

    /// Goes on after a pause or a checkpoint.
    pub(crate) fn resume_step(&mut self) -> Result<PassProgress> {
        if let Some(view) = &mut self.view
            && view.at + 1 < view.captured.positions().len()
        {
            view.at += 1;
            return Ok(PassProgress::Boundary(view.at));
        }
        self.close_view();
        match self.step.take() {
            Some(step) => self.run_step(step),
            None => Err(Error::logic("NemoChonk has no paused prompt step")),
        }
    }

    fn run_step(&mut self, mut step: Step) -> Result<PassProgress> {
        let images = std::mem::take(&mut step.images);
        let rows: Vec<InputRows<'_>> = images.iter().flat_map(StepImage::input).collect();
        let call = PassCall {
            cancelled: self.cancelled.as_deref().map(|check| check as &dyn Fn() -> bool),
            rows: &rows,
        };
        let mut engine = self.shared.engine();
        loop {
            let progress = if self.session.paused() {
                engine.resume_prefill(&mut self.session, call)
            } else if step.begun == step.tokens.len() {
                self.has_logits = step.logits;
                return Ok(PassProgress::Done);
            } else {
                let rest = &step.tokens[step.begun..];
                // Checkpoints need the whole step in one pass.
                let whole = !step.checkpoints.is_empty();
                let rows = if whole { rest.len() } else { engine.pass_rows(rest.len()) };
                step.begun += rows;
                let plan = Prefill {
                    tokens: &rest[..rows],
                    logits: step.logits && rows == rest.len(),
                    groups: step.groups,
                    checkpoints: &step.checkpoints,
                };
                engine.begin_prefill(&mut self.session, plan, call)
            };
            match progress.map_err(engine_error)? {
                Progress::Paused => {
                    self.step = Some(Step { images, ..step });
                    return Ok(PassProgress::Paused);
                }
                Progress::Done(None) => {}
                Progress::Done(Some(captured)) => {
                    self.view = Some(View { captured, at: 0 });
                    self.step = Some(Step { images, ..step });
                    return Ok(PassProgress::Boundary(0));
                }
            }
        }
    }

    /// Ends the session's reading as a checkpoint: its storage goes back to
    /// the engine.
    fn close_view(&mut self) {
        if let Some(view) = self.view.take() {
            self.shared.engine().return_checkpoints(view.captured);
        }
    }

    /// Drops a prompt step wherever it stands. Another session's may begin.
    fn drop_step(&mut self) {
        self.step = None;
        self.close_view();
        if self.session.paused() {
            self.shared.engine().release_pass(&mut self.session);
        }
    }

    /// The session's next token (`SelectNext`): the one selected ahead,
    /// which stays so, or `sampler`'s of the session's logits.
    pub(crate) fn select(&mut self, sampler: &mut SamplerState) -> Result<Selection> {
        if let Some(pending) = &self.pending {
            return Ok(pending.clone());
        }
        if !self.has_logits {
            return Err(Error::runtime("NemoChonk token selection has no logits"));
        }
        let logprobs = sampler.config().logprobs;
        if sampler.config().temperature == 0.0
            && logprobs.is_none()
            && let Some(token) = self.argmax(sampler)?
        {
            return Ok(Selection { token, logprobs: None });
        }
        let row = self.logits()?;
        let token = sampler.sample(row)?;
        Ok(Selection { token, logprobs: collect_logprobs(row, token, logprobs)? })
    }

    /// The device's argmax, when it is a token the sampler (a grammar,
    /// penalties, a forced budget end) accepts.
    fn argmax(&self, sampler: &SamplerState) -> Result<Option<Token>> {
        let (token, value) = self.shared.engine().argmax(&self.session).map_err(engine_error)?;
        let token = Token::try_from(token).ok();
        match token.filter(|&t| (t as usize) < self.shared.logit_width && value.is_finite()) {
            Some(token) => Ok(sampler.can_select_argmax(token, false)?.then_some(token)),
            None => Ok(None),
        }
    }

    /// The session's logits on the host, without the padding.
    fn logits(&mut self) -> Result<&[f32]> {
        let mut engine = self.shared.engine();
        // A screened row holds only what can be the maximum.
        engine.full_logits(&mut self.session).map_err(engine_error)?;
        engine.read_logits(&self.session, &mut self.row).map_err(engine_error)?;
        Ok(&self.row[..self.shared.logit_width])
    }
}

impl Drop for NemoChonkState {
    fn drop(&mut self) {
        self.drop_step();
    }
}

impl EngineState for NemoChonkState {
    fn position(&self) -> u32 {
        let at = |view: &View| view.captured.positions()[view.at];
        self.view.as_ref().map_or(self.session.position(), at) as u32
    }

    fn rows(&self, counter: u32) -> u32 {
        self.rows_at(counter, self.position())
    }

    fn rows_at(&self, counter: u32, position: u32) -> u32 {
        if counter == MTP_ROWS { mtp_rows(position) } else { position }
    }

    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        if !self.has_logits {
            return Err(Error::runtime("NemoChonk token selection has no logits"));
        }
        Ok(FrontierRow { logits: self.logits()?, head: &NO_HEAD })
    }

    fn has_paused_pass(&self) -> bool {
        self.session.paused()
    }

    fn invalidate(&mut self) {
        self.drop_step();
        self.pending = None;
        self.has_logits = false;
        self.invalid = true;
    }

    fn needs_reset(&self) -> bool {
        self.invalid
    }

    fn reset(&mut self) -> Result<()> {
        self.invalidate();
        self.shared.engine().reset(&mut self.session).map_err(engine_error)?;
        self.invalid = false;
        Ok(())
    }

    /// Logits the session does not hold are [`read_host`](Self::read_host)'s,
    /// unless a restore is writing them.
    fn device(&self, part: u32, block: u32) -> Option<DeviceSlice<'_, u8>> {
        let (part, block) = (Part::of(part)?, block as usize);
        match &self.view {
            Some(view) => self.session.part_at(&view.captured, view.at, part, block),
            None if part == Part::Logits && !self.has_logits && !self.invalid => None,
            None => self.session.part(part, block),
        }
    }

    fn device_mut(&mut self, part: u32, block: u32) -> Option<DeviceSliceMut<'_, u8>> {
        self.session.part_mut(Part::of(part)?, block as usize)
    }

    fn read_host(&self, part: u32, _block: u32, offset: usize, out: &mut [u8]) -> bool {
        let absent =
            Part::of(part) == Some(Part::Logits) && self.view.is_none() && !self.has_logits;
        let within = offset + out.len() <= Part::Logits.bytes();
        if absent && within {
            out.fill(0);
        }
        absent && within
    }

    /// The cache keeps whole logits where a greedy verification left
    /// screened ones.
    fn prepare_capture(&mut self) -> Result<bool> {
        let screened = self.view.is_none() && self.has_logits && self.session.screened();
        if screened {
            self.shared.engine().full_logits(&mut self.session).map_err(engine_error)?;
        }
        Ok(screened)
    }

    fn metadata(&self) -> Result<Vec<u8>> {
        let logits = self.view.is_some() || self.has_logits;
        let Shared { config, mtp, .. } = &*self.shared;
        Ok(StateMeta::new(config, *mtp, self.position(), logits).to_bytes())
    }

    fn begin_restore(&mut self, position: u32, counters: &[u32]) -> Result<()> {
        let consistent = |(counter, &rows): (u32, &u32)| rows == self.rows_at(counter, position);
        if !(0..).zip(counters).all(consistent) {
            return Err(Error::invalid("inconsistent NemoChonk component frontiers"));
        }
        self.drop_step();
        self.has_logits = false;
        self.invalid = true;
        let mut engine = self.shared.engine();
        engine.begin_restore(&mut self.session, position as usize).map_err(engine_error)
    }

    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool {
        let Some(meta) = StateMeta::from_bytes(metadata) else {
            return false;
        };
        let has_logits = meta.logits_valid == 1;
        let Shared { config, mtp, .. } = &*self.shared;
        if meta != StateMeta::new(config, *mtp, position, has_logits) {
            return false;
        }
        self.session.finish_restore(position as usize);
        self.has_logits = has_logits;
        self.invalid = false;
        true
    }

    /// A selection of the previous request's sampler is not this one's
    /// (`PreparePrefixReuse`).
    fn begin_request(&mut self, _prefix: &[Token]) {
        self.pending = None;
    }

    fn has_frontier(&self) -> bool {
        self.has_logits
    }

    fn allocated_bytes(&self) -> Option<usize> {
        Some(self.session.allocated_bytes())
    }

    fn state_account(&self) -> Option<Arc<StateAccount>> {
        self.session.account().cloned()
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.cancelled = check;
    }
}
