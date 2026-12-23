//! The model behind the host's runner (`nemochonk_runner.cpp`,
//! `nemochonk_cache_adapter.cpp`): an [`Engine`](gufo_ext_llm::Engine) of
//! `gufo-engine-runner`, whose rounds select every token as the C++
//! runner's steps do.

mod continuation;
mod images;
mod prompt;
mod speculative;
mod state;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf_identity;
use gufo_core::text::{DeviceStatus, Error, Result, Token};
use gufo_engine_runner::EngineRunner;
use gufo_ext_llm::{
    Concurrency, DecodeLane, Engine, EngineInfo, EngineResources, EngineState, InPassCheckpoints,
    Inventory, PassInput, PassProgress, PromptFormat, Round, RoundLane, Speculation, Tokenizer,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, Stream};

use crate::engine::{
    self, LOOKUP_DEPTH, MAX_BATCH, MAX_PASS_CHECKPOINTS, MAX_VERIFY_ROWS, PASS_ROWS, Session,
};
use crate::gguf_files::GgufFiles;
use crate::text::gguf_meta::TokenizerData;
use crate::text::tokenizer;
use crate::vision::{ImageRows, Projector};

use continuation::{Artifact, STATE_ABI, identity, inventory};
use images::StepImage;
use prompt::Text;
use speculative::{DRAFTING_SESSIONS, Opened, Verdict};
use state::{Selection, Shared, Step, engine_error};

pub use crate::probe::probe_nemochonk as supports;
pub use images::{ImageContext, Vision};
pub use state::NemoChonkState;

/// The model ID clients name.
pub const MODEL_ID: &str = "nemochonk-nano-95b-a7b-q4";
/// Prompt tokens of a pass while another request could join or decodes: an
/// arrival waits for at most one such pass. Prefill runs as fast in these
/// passes as in the largest ones.
const SHARED_PASS_TOKENS: usize = 2048;
/// Layer groups a pass may be split into (40 trunk blocks).
const MAX_LAYER_GROUPS: usize = 8;

/// What `gufo serve` and the other commands load the model with.
#[derive(Debug, Clone, Default)]
pub struct RunnerOptions {
    /// The trunk's GGUF; of a split one, any shard.
    pub model_path: PathBuf,
    /// Positions of each session; zero takes the model's.
    pub max_context: u32,
    /// A disk cache keeps checkpoints: their identity names the files'
    /// contents.
    pub persistence: bool,
    /// The MTP head's GGUF, which drafts (`--mtp-model`).
    pub mtp_model_path: Option<PathBuf>,
    /// The vision projector's GGUF, for images (`--mmproj`).
    pub vision_model_path: Option<PathBuf>,
    /// Most drafts of a verification, 1 to 7. The MTP head drafts at most
    /// three; more come from earlier occurrences of the context's end.
    pub max_draft_tokens: u32,
}

/// The engine behind the host's runner.
pub struct NemoChonkEngine {
    shared: Arc<Shared>,
    info: EngineInfo,
    inventory: Inventory,
    identity: Vec<u8>,
    max_drafts: usize,
    device_probe: DeviceProbe,
}

pub type NemoChonkRunner = EngineRunner<NemoChonkEngine>;

/// Loads the model under the host's runner (`CreateNemoChonkTextRunner`).
pub fn load(options: &RunnerOptions) -> Result<NemoChonkRunner> {
    let why = |e: String| Error::runtime(format!("nemochonk: {e}"));
    let trunk = GgufFiles::open(&options.model_path)
        .map_err(|e| why(format!("cannot open {}: {e}", options.model_path.display())))?;
    let mtp = options.mtp_model_path.as_deref().map(GgufFiles::open).transpose();
    let mtp = mtp.map_err(|e| why(format!("MTP model: {e}")))?;
    let projector = options.vision_model_path.as_deref().map(Projector::open).transpose();
    let projector = projector.map_err(|e| why(format!("mmproj: {e}")))?;
    let shards = trunk.parse().map_err(why)?;
    // The metadata of a set are its first shard's.
    let first = shards.first().ok_or_else(|| why("empty GGUF shard set".into()))?;
    let metadata =
        TokenizerData::from_gguf(first).map_err(|e| why(format!("tokenizer metadata: {e}")))?;
    let tokenizer =
        tokenizer::Tokenizer::new(&metadata).map_err(|e| why(format!("tokenizer: {e}")))?;
    let max_context = (options.max_context != 0).then_some(options.max_context as usize);
    let engine = engine::Engine::load(&trunk, mtp.as_ref(), max_context).map_err(engine_error)?;

    let model = artifact(&trunk, options.persistence)?;
    let head = mtp.as_ref().map(|files| artifact(files, options.persistence)).transpose()?;
    let max_context = engine.max_context();
    let identity = identity(&model, head.as_ref(), &metadata, engine.config(), max_context);
    let vision = projector.map(|file| Vision::new(&file, &tokenizer)).transpose()?;
    let shared = Shared::new(engine, Text { tokenizer, vision });
    Ok(EngineRunner::new(NemoChonkEngine {
        info: info(&shared, max_context as u32),
        inventory: inventory(&shared.config, max_context as u32, shared.mtp),
        identity: identity.into_bytes(),
        max_drafts: (options.max_draft_tokens as usize).clamp(1, LOOKUP_DEPTH),
        device_probe: DeviceProbe::new().map_err(|e| why(format!("device probe: {e}")))?,
        shared: Arc::new(shared),
    }))
}

/// A GGUF's name in the cache's identity: by its contents if `persistent`.
fn artifact(files: &GgufFiles, persistent: bool) -> Result<Artifact> {
    static LOADS: AtomicU64 = AtomicU64::new(0);
    if persistent {
        let hex = gguf_identity::identity_hex(files.paths());
        return hex.map(Artifact::Fingerprint).map_err(|e| {
            Error::runtime(format!("nemochonk: disk cache fingerprinting failed: {e}"))
        });
    }
    let path = files.paths().first().map(|path| path.display().to_string()).unwrap_or_default();
    let load = LOADS.fetch_add(1, Ordering::Relaxed);
    Ok(Artifact::Process(format!("{path}:{}:{load}", std::process::id())))
}

fn info(shared: &Shared, max_context: u32) -> EngineInfo {
    EngineInfo {
        model_id: MODEL_ID.into(),
        state_abi: STATE_ABI.into(),
        max_context,
        logit_width: shared.logit_width,
        step_tokens: SHARED_PASS_TOKENS,
        pass_tokens: PASS_ROWS,
        chunk_rows: PASS_ROWS,
        max_layer_groups: MAX_LAYER_GROUPS,
        max_batch: MAX_BATCH,
        incremental_text_is_exact: true,
        in_pass_checkpoints: InPassCheckpoints::Views { max: MAX_PASS_CHECKPOINTS },
        pending_tokens: true,
        decode_in_rounds: true,
        prefill_alignment: 1,
        preview_first_token: true,
        transfers_per_session: true,
        ..EngineInfo::default()
    }
}

impl NemoChonkEngine {
    fn session_tokens(tokens: &[Token]) -> Vec<i32> {
        tokens.iter().map(|&token| token as i32).collect()
    }

    /// One token of each session in one pass: they fail or succeed together
    /// (`Advance`, `AdvanceBatch`).
    fn advance(&self, states: &mut [&mut NemoChonkState], tokens: &[Token]) -> Result<()> {
        for state in states.iter_mut() {
            state.pending = None;
            state.has_logits = false;
        }
        let decoded = {
            let mut engine = self.shared.engine();
            let mut sessions: Vec<&mut Session> =
                states.iter_mut().map(|state| &mut state.session).collect();
            engine
                .decode(&mut sessions, &Self::session_tokens(tokens))
                .and_then(|()| engine.synchronize())
        };
        for state in states {
            match &decoded {
                Ok(()) => state.has_logits = true,
                Err(_) => state.invalidate(),
            }
        }
        decoded.map_err(engine_error)
    }

    /// The selection as a round that emits it.
    fn round(selection: Selection) -> Round {
        Round {
            tokens: vec![selection.token],
            logprobs: selection.logprobs.into_iter().collect(),
            ..Round::default()
        }
    }

    /// Selects a round's first token and says how many more the round may
    /// select: within its budget, every row and the token after them inside
    /// the context (`Anchor`, `Budget`).
    fn open(&self, lane: &mut RoundLane<'_, NemoChonkState>) -> Result<(Selection, usize)> {
        let first = lane.state.select(lane.sampler)?;
        let room =
            (self.info.max_context as usize).saturating_sub(lane.state.session.position() + 1);
        let budget = room.min((lane.budget as usize).saturating_sub(1));
        if self.shared.mtp && !self.stops(lane, &first) {
            lane.sampler.accept(first.token)?;
        }
        Ok((first, budget))
    }

    /// Runs the lanes' first tokens with drafts after them; a lane that
    /// failed needs a reset.
    fn verify(&self, lanes: &mut [Opened<'_, '_>]) -> Vec<Result<Verdict>> {
        for lane in &mut *lanes {
            lane.round.state.pending = None;
        }
        let Shared { text, logit_width, .. } = &*self.shared;
        let mut engine = self.shared.engine();
        let verdicts = speculative::verify(&mut engine, text, *logit_width, self.max_drafts, lanes);
        drop(engine);
        let verdicts = verdicts.unwrap_or_else(|error| vec![Err(error); lanes.len()]);
        for (lane, verdict) in lanes.iter_mut().zip(&verdicts) {
            if verdict.is_err() {
                lane.round.state.invalidate();
            }
        }
        verdicts
    }

    /// Adds what a verification kept to its lane's round. The token after it
    /// opens the session's next round, or ends this one's request
    /// (`Finish`).
    fn close(&self, lane: Opened<'_, '_>, verdict: Verdict, round: &mut Result<Round>) {
        let Ok(round) = round else {
            return;
        };
        round.verified = u32::from(verdict.drafted > 0);
        round.drafted = verdict.drafted as u32;
        round.accepted = verdict.accepted.len() as u32;
        let mut logprobs = verdict.logprobs.into_iter();
        round.logprobs.extend(logprobs.by_ref().take(verdict.accepted.len()));
        round.tokens.extend(verdict.accepted);
        let next = Selection { token: verdict.next, logprobs: logprobs.next() };
        if self.stops(lane.round, &next) {
            round.tokens.push(next.token);
            round.logprobs.extend(next.logprobs);
        } else {
            lane.round.state.pending = Some(next);
        }
    }

    fn stops(&self, lane: &RoundLane<'_, NemoChonkState>, selection: &Selection) -> bool {
        lane.stop_at_eos && self.shared.text.is_stop(selection.token)
    }
}

impl Engine for NemoChonkEngine {
    type State = NemoChonkState;
    type Images = Vision;

    // `IsValid` is `!restoring && !failed` and never asks the session.
    const GUARD_READS_AFTER_FAILURE: bool = true;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn resources(&self) -> EngineResources {
        let engine = self.shared.engine();
        let vision = self.shared.text.vision.as_ref();
        EngineResources {
            resident_bytes: engine.weight_bytes()
                + engine.mtp_bytes()
                + vision.map_or(0, Vision::resident_bytes),
            state_bytes: engine.session_bytes(),
            // An image's, while it is encoded: the trunk's is the engine's.
            scratch_bytes: Some(vision.map_or(0, Vision::scratch_bytes)),
            demand_mapped_bytes: Some(engine.demand_mapped_bytes()),
            // The snapshots of the sessions that draft, made at their first
            // verification.
            deferred_scratch_bytes: match self.shared.mtp {
                true => engine.deferred_bytes(DRAFTING_SESSIONS),
                false => 0,
            },
        }
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.shared.text
    }

    fn prompt_format(&self) -> &dyn PromptFormat<ImageContext> {
        &self.shared.text
    }

    fn images(&self) -> Option<&Vision> {
        self.shared.text.vision.as_ref()
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.identity.clone()
    }

    fn new_state(&self) -> Result<NemoChonkState> {
        let session = self.shared.engine().new_session().map_err(engine_error)?;
        Ok(NemoChonkState::new(Arc::clone(&self.shared), session))
    }

    /// Logits only for the prompt's last token (`RunPrefill`).
    fn begin_pass(
        &self,
        state: &mut NemoChonkState,
        input: PassInput<'_, ImageRows>,
        layer_groups: usize,
    ) -> Result<PassProgress> {
        let offset = state.session.position();
        let end = offset + input.tokens.len();
        if input.prompt.get(offset..end) != Some(input.tokens) {
            return Err(Error::logic("NemoChonk pass tokens are not the prompt's"));
        }
        // The prompt up to this pass is the session's context (draft
        // lookups).
        if state.session.history().len() != offset {
            state.session.set_history(&Self::session_tokens(&input.prompt[..offset]));
        }
        state.begin_step(Step {
            tokens: Self::session_tokens(input.tokens),
            begun: 0,
            logits: end == input.prompt.len(),
            groups: layer_groups,
            checkpoints: input.boundaries.iter().map(|&at| at as usize).collect(),
            images: input.images.iter().map(StepImage::new).collect(),
        })
    }

    fn resume_pass(&self, state: &mut NemoChonkState) -> Result<PassProgress> {
        state.resume_step()
    }

    /// A capture needs the whole step in one pass
    /// (`PrefillCheckpointBytes`).
    fn boundary_bytes(
        &self,
        _state: &NemoChonkState,
        offset: u32,
        end: u32,
        boundary: u32,
    ) -> Option<usize> {
        let engine = self.shared.engine();
        let (offset, boundary) = (offset as usize, boundary as usize);
        let rows = (end as usize).saturating_sub(offset);
        let captures = engine.can_capture_in_pass(offset, rows, boundary);
        (captures && engine.can_run_pass(rows)).then(|| engine.checkpoint_bytes())
    }

    fn decode(&self, lanes: &mut [DecodeLane<'_, NemoChonkState>]) -> Vec<Result<()>> {
        let tokens: Vec<Token> = lanes.iter().map(|lane| lane.token).collect();
        let mut states: Vec<_> = lanes.iter_mut().map(|lane| &mut *lane.state).collect();
        vec![self.advance(&mut states, &tokens); tokens.len()]
    }

    fn speculation(&self) -> Option<&dyn Speculation<NemoChonkState>> {
        Some(self)
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(self.shared.engine().stream())
    }

    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        self.shared.try_engine().map(|engine| f(engine.stream()))
    }

    /// The wide prefill scratch gives its pages back until the next long
    /// prompt.
    fn idle(&self) {
        let mut engine = self.shared.engine();
        if engine.synchronize().is_ok() {
            engine.release_wide_scratch();
        }
    }

    fn poll_device(&self) -> DeviceStatus {
        match self.device_probe.poll() {
            DeviceProbeStatus::Usable => DeviceStatus::Usable,
            DeviceProbeStatus::Pending => DeviceStatus::Pending,
            DeviceProbeStatus::Lost => DeviceStatus::Lost,
        }
    }
}

/// A round runs each session's next token, and with an MTP head drafts after
/// it, in one pass (`DecodeStep`, `DecodeBatch`).
impl Speculation<NemoChonkState> for NemoChonkEngine {
    /// With drafts, the budget that leaves room for all of them and for the
    /// token selected after them, which the next round emits.
    fn max_tokens(&self) -> u32 {
        if self.shared.mtp { MAX_VERIFY_ROWS as u32 + 1 } else { 1 }
    }

    fn round_rows(&self) -> usize {
        if self.shared.mtp { MAX_VERIFY_ROWS } else { 1 }
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, NemoChonkState>]) -> Vec<Result<Round>> {
        let alone = lanes.len() == 1;
        let mut rounds = Vec::with_capacity(lanes.len());
        let (mut single, mut drafting) = (Vec::new(), Vec::new());
        for (i, round) in lanes.iter_mut().enumerate() {
            let opened = self.open(round);
            if let Ok((first, budget)) = &opened
                && !self.stops(round, first)
            {
                let lane = Opened { first: first.token, budget: *budget, round };
                // Alone, a last token needs no verification.
                let drafts = self.shared.mtp && *budget > usize::from(alone);
                if drafts { &mut drafting } else { &mut single }.push((i, lane));
            }
            rounds.push(opened.map(|(first, _)| Self::round(first)));
        }
        if !single.is_empty() {
            let (at, lanes): (Vec<_>, Vec<_>) = single.into_iter().unzip();
            let tokens: Vec<Token> = lanes.iter().map(|lane| lane.first).collect();
            let mut states: Vec<_> = lanes.into_iter().map(|lane| &mut *lane.round.state).collect();
            if let Err(error) = self.advance(&mut states, &tokens) {
                at.into_iter().for_each(|i| rounds[i] = Err(error.clone()));
            }
        }
        if !drafting.is_empty() {
            let (at, mut lanes): (Vec<_>, Vec<_>) = drafting.into_iter().unzip();
            for (verdict, (i, lane)) in
                self.verify(&mut lanes).into_iter().zip(at.into_iter().zip(lanes))
            {
                match verdict {
                    Ok(verdict) => self.close(lane, verdict, &mut rounds[i]),
                    Err(error) => rounds[i] = Err(error),
                }
            }
        }
        rounds
    }

    /// The selection stays the session's next token, so that a round after
    /// it emits it, unless it stops the request.
    fn preview(&self, lane: &mut RoundLane<'_, NemoChonkState>) -> Result<Option<Round>> {
        let selection = lane.state.select(lane.sampler)?;
        if !self.stops(lane, &selection) {
            lane.state.pending = Some(selection.clone());
        }
        Ok(Some(Self::round(selection)))
    }
}
