//! Sessions (`runtime/session.cpp`): a checkpoint of evaluated tokens, the
//! logits after it, and the graph whose caches hold it. `sync` extends a
//! matching checkpoint (batched from four new tokens, else token by token)
//! or prefills from scratch.

use std::sync::Arc;

use gufo_deepseek_v4_flash_kernels::{Backend, Result as GpuResult, SnapshotReader};
use gufo_mem::StateAccount;

use crate::dspark_policy::RequestState;
use crate::engine::Engine;

mod dspark;

use crate::graph::{
    BatchItem, Graph, PassProgress, PromptPass, eval_sessions_batch, prefill_capacity,
    resume_prefill_min_tokens,
};
pub use dspark::{DsparkItem, DsparkStats};

/// A failed session call: the C++ message, and whether a cancellation
/// interrupted it (`DS4_SESSION_SYNC_INTERRUPTED`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionError {
    pub message: &'static str,
    pub interrupted: bool,
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}

impl std::error::Error for SessionError {}

fn error(message: &'static str) -> SessionError {
    SessionError {
        message,
        interrupted: false,
    }
}

fn interrupted(message: &'static str) -> SessionError {
    SessionError {
        message,
        interrupted: true,
    }
}

/// One session of an engine (`ds4_session`).
pub struct Session {
    pub graph: Graph,
    checkpoint: Vec<i32>,
    logits: Vec<f32>,
    prefill_capacity: u32,
    context_size: u32,
    checkpoint_valid: bool,
    cancel: Option<Box<dyn Fn() -> bool + Send>>,
    /// A support model drafts for this session (`use_dspark`).
    use_dspark: bool,
    dspark_state: RequestState,
    /// Every verified row's logits of a sampled cycle.
    spec_rows: Vec<f32>,
    /// A `sync` stopped between two layer groups of its pass.
    paused: Option<PausedSync>,
    /// Device bytes allocated whole at creation, including the shared batch
    /// workspace when this session created it.
    fixed_bytes: u64,
    created_workspace: bool,
}

/// A `sync` stopped between two layer groups (#1080): the pass, and the
/// token that keeps its workspace parked in the engine while it lives.
struct PausedSync {
    pass: PromptPass,
    /// Extending a checkpoint, which keeps its own failure message.
    resumed: bool,
    owner: Arc<()>,
}

/// Where [`Session::begin_sync`] or [`Session::resume_sync`] left a sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncProgress {
    /// Stopped between two layer groups; the session takes no call but
    /// `resume_sync` and `invalidate` until it ends.
    Paused,
    Done,
}

/// `ds4_sample_argmax`: the first maximum among the finite logits, or -1.
pub fn argmax(logits: &[f32]) -> i32 {
    let mut best = -1;
    let mut maximum = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > maximum {
            maximum = v;
            best = i as i32;
        }
    }
    best
}

impl Engine {
    /// `ds4_session_create`: a session of `context_size` positions; a
    /// speculative one drafts with the support model.
    pub fn create_session(&mut self, context_size: u32, speculative: bool) -> GpuResult<Session> {
        if speculative && self.dspark.is_none() {
            return Err(gufo_deepseek_v4_flash_kernels::Error {
                op: "speculative session",
            });
        }
        // Workspaces are chosen and pruned with every one in its place.
        if self.settle_parked() {
            return Err(gufo_deepseek_v4_flash_kernels::Error {
                op: "session during a stopped prompt pass",
            });
        }
        let prefill_capacity = prefill_capacity(context_size);
        let policy = self.state_policy();
        // Measures this session's whole allocations: its fixed state, plus
        // the shared batch workspace when it is the first session to need it.
        let (graph, fixed_bytes) = Backend::tally_allocations(|| -> GpuResult<(Graph, bool)> {
            let (mut graph, created_workspace) = Graph::create(
                &self.backend,
                &self.weights,
                &mut self.workspaces,
                context_size,
                prefill_capacity,
                self.dspark.as_ref().map(|d| d.block_size),
                policy,
            )?;
            if let (true, Some(dspark)) = (speculative, &self.dspark) {
                // Prefill captures target features and seeds the support KV.
                graph.dspark_attach(&self.backend, &self.weights, dspark)?;
            }
            Ok((graph, created_workspace))
        });
        let (graph, created_workspace) = graph?;
        Ok(Session {
            graph,
            checkpoint: Vec::new(),
            logits: vec![0.0; self.vocab.len()],
            prefill_capacity,
            context_size,
            checkpoint_valid: false,
            cancel: None,
            use_dspark: speculative,
            dspark_state: RequestState::default(),
            spec_rows: Vec::new(),
            paused: None,
            fixed_bytes,
            created_workspace,
        })
    }
}

impl Session {
    /// The callback a long call polls to stop early
    /// (`ds4_session_set_cancel`).
    pub fn set_cancellation(&mut self, cancel: Option<Box<dyn Fn() -> bool + Send>>) {
        self.cancel = cancel;
    }

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|c| c())
    }

    pub fn position(&self) -> usize {
        self.checkpoint.len()
    }

    pub fn context_size(&self) -> u32 {
        self.context_size
    }

    pub fn prefill_capacity(&self) -> u32 {
        self.prefill_capacity
    }

    pub fn checkpoint(&self) -> &[i32] {
        &self.checkpoint
    }

    /// `ds4_session_invalidate`.
    pub fn invalidate(&mut self) {
        self.checkpoint_valid = false;
        // The engine takes the parked workspace back once the owner is gone.
        self.paused = None;
        self.reset_dspark_request_state(false);
    }

    /// A `sync` of this session is stopped between two layer groups.
    pub fn paused(&self) -> bool {
        self.paused.is_some()
    }

    /// `ds4_session_coherent`: the session holds a frontier, possibly an
    /// empty one.
    pub fn coherent(&self) -> bool {
        self.checkpoint_valid || self.checkpoint.is_empty()
    }

    /// The logits after the frontier, valid or not
    /// (`ds4_session_frontier_logits`).
    pub fn frontier_logits(&self) -> &[f32] {
        &self.logits
    }

    pub(crate) fn frontier_logits_mut(&mut self) -> &mut [f32] {
        &mut self.logits
    }

    /// The frontier's tokens during a component restore
    /// (`ds4_session_tokens`).
    pub(crate) fn tokens_mut(&mut self) -> &mut [i32] {
        &mut self.checkpoint
    }

    /// Positions the support model's window covers
    /// (`ds4_session_draft_tokens`).
    pub fn draft_tokens(&self) -> u32 {
        self.graph.dspark_context_len()
    }

    /// Prefill and decode capture target features for the support model
    /// (`ds4_session_draft_capture`).
    pub fn draft_capture(&self) -> bool {
        self.graph.dspark_capturing()
    }

    /// `ds4_session_begin_restore`: sizes the compressed caches for a
    /// frontier at `position` while the old state stays readable. On
    /// failure the session is unchanged; on success it has no frontier
    /// until [`Self::finish_component_restore`].
    pub fn begin_component_restore(
        &mut self,
        engine: &Engine,
        position: u32,
    ) -> Result<(), SessionError> {
        if self.graph.reserve_rows(&engine.backend, position).is_err() {
            return Err(error("DeepSeek restore could not reserve its rows"));
        }
        self.paused = None;
        self.checkpoint_valid = false;
        self.checkpoint.clear();
        self.checkpoint.resize(position as usize, 0);
        Ok(())
    }

    /// `ds4_session_finish_restore`: the restored rows' counts and DSpark
    /// coverage, and the request state of the checkpoint.
    pub fn finish_component_restore(
        &mut self,
        engine: &Engine,
        position: u32,
        draft_tokens: u32,
        draft_capture: bool,
        state: RequestState,
    ) -> Result<(), SessionError> {
        if self.checkpoint.len() != position as usize {
            return Err(error("DeepSeek restore lost its frontier"));
        }
        if self
            .graph
            .commit_rows(&engine.backend, position, draft_tokens, draft_capture)
            .is_err()
        {
            return Err(error("DeepSeek restore could not commit its rows"));
        }
        self.dspark_state = state;
        self.dspark_state.pending_anchor = -1;
        self.checkpoint_valid = true;
        Ok(())
    }

    /// `ds4_session_clear`: forgets the frontier without device work; the
    /// next prefill resets the graph.
    pub fn clear(&mut self) {
        self.invalidate();
        self.checkpoint.clear();
    }

    /// `session_dspark_reset_request_state`: a new request's controller
    /// state; sessions without a support model, and requests forced plain
    /// when `preserve_force_plain`, stay plain.
    fn reset_dspark_request_state(&mut self, preserve_force_plain: bool) {
        let force_plain =
            !self.use_dspark || (preserve_force_plain && self.dspark_state.force_plain_request);
        self.dspark_state = RequestState {
            force_plain_request: force_plain,
            plain_only: force_plain,
            ..RequestState::default()
        };
        self.graph.dspark_set_capture_enabled(!force_plain);
    }

    /// `ds4_session_begin_request`: resets the request statistics and
    /// draft policy, keeping a restored prefix.
    pub fn begin_request(&mut self) {
        let incomplete_support =
            self.use_dspark && (self.graph.dspark_context_len() as usize) < self.checkpoint.len();
        self.reset_dspark_request_state(false);
        if incomplete_support {
            self.prepare_batch_execution();
        }
    }

    /// `ds4_session_prepare_batch_execution`: drops the DSpark-only state
    /// before exact multi-session execution.
    pub fn prepare_batch_execution(&mut self) {
        if self.graph.dspark_block_size() == 0 {
            return;
        }
        self.dspark_state.force_plain_request = true;
        self.dspark_state.plain_only = true;
        self.graph.dspark_set_capture_enabled(false);
    }

    /// `ds4_session_dspark_enabled`.
    pub fn dspark_enabled(&self) -> bool {
        self.use_dspark
    }

    /// The DSpark controller state of the current request.
    pub fn dspark_state(&self) -> &RequestState {
        &self.dspark_state
    }

    /// The account charging this session's demand-mapped rows
    /// (`ds4_session_state_account`); `None` without demand-mapped state or
    /// when the session claims none.
    pub fn state_account(&self) -> Option<&Arc<StateAccount>> {
        self.graph.state_account.as_ref()
    }

    /// `ds4_session_fixed_bytes`: device bytes the session allocated whole
    /// at creation, including the shared batch workspace when it created it
    /// ([`Session::created_workspace`]).
    pub fn fixed_bytes(&self) -> u64 {
        self.fixed_bytes
    }

    /// `ds4_session_created_workspace`.
    pub fn created_workspace(&self) -> bool {
        self.created_workspace
    }

    /// `ds4_session_payload_bytes`: the snapshot size, 0 without a valid
    /// checkpoint.
    pub fn payload_bytes(&self) -> u64 {
        if !self.checkpoint_valid {
            return 0;
        }
        self.graph.snapshot_bytes(self.checkpoint.len())
    }

    /// `ds4_session_save_snapshot`: the payload of the checkpoint (version
    /// 4, byte-identical to C++).
    pub fn save_snapshot(&self, engine: &Engine) -> Result<Vec<u8>, SessionError> {
        self.save_snapshot_with(&engine.backend.snapshot_reader())
    }

    /// `save_snapshot` through `reader`, on a capture thread while other
    /// sessions run; this session is frozen meanwhile.
    pub fn save_snapshot_with(&self, reader: &SnapshotReader) -> Result<Vec<u8>, SessionError> {
        if !self.checkpoint_valid {
            return Err(error("session has no valid checkpoint"));
        }
        self.graph
            .save_payload(
                reader,
                &self.checkpoint,
                &self.logits,
                self.prefill_capacity,
                self.context_size,
                &self.dspark_state,
            )
            .map_err(error)
    }

    /// `ds4_session_load_snapshot`: restores a payload into this session's
    /// caches; the checkpoint is invalid when it fails.
    pub fn restore_snapshot(
        &mut self,
        engine: &Engine,
        payload: &[u8],
    ) -> Result<(), SessionError> {
        if payload.is_empty() {
            return Err(error("DeepSeek session snapshot payload is empty"));
        }
        self.checkpoint_valid = false;
        let restored = self
            .graph
            .load_payload(&engine.backend, payload, self.context_size)
            .map_err(error)?;
        let n = restored.logits.len().min(self.logits.len());
        self.logits[..n].copy_from_slice(&restored.logits[..n]);
        self.checkpoint = restored.checkpoint;
        self.dspark_state = restored.state;
        self.checkpoint_valid = true;
        Ok(())
    }

    /// The logits after the checkpoint (`ds4_session_copy_logits`).
    pub fn logits(&self) -> Option<&[f32]> {
        self.checkpoint_valid.then_some(&self.logits[..])
    }

    /// `ds4_session_argmax`.
    pub fn argmax(&self) -> i32 {
        if !self.checkpoint_valid {
            return -1;
        }
        argmax(&self.logits)
    }

    /// `session_commit_and_extend`: one decode step at the checkpoint's
    /// end, extending the support ring with the features it captured.
    fn commit(&mut self, engine: &mut Engine, token: i32) -> GpuResult<()> {
        let position = self.checkpoint.len() as u32;
        self.graph
            .eval_token(&engine.target(), token, position, Some(&mut self.logits))?;
        self.checkpoint.push(token);
        if self.graph.dspark_block_size() != 0 && self.graph.dspark_capture_ready() {
            self.dspark_inject(engine, position, 1)?;
        }
        Ok(())
    }

    /// The captured features of `rows` positions from `pos0` into the
    /// support ring, through the workspace the engine lends this session.
    fn dspark_inject(&mut self, engine: &mut Engine, pos0: u32, rows: u32) -> GpuResult<()> {
        let (target, ws) = engine.lend(&self.graph.workspace)?;
        self.graph.dspark_inject(&target, ws, pos0, rows)
    }

    /// `ds4_session_sync`: makes the checkpoint `prompt`.
    pub fn sync(&mut self, engine: &mut Engine, prompt: &[i32]) -> Result<(), SessionError> {
        match self.begin_sync(engine, prompt, 1)? {
            SyncProgress::Done => Ok(()),
            SyncProgress::Paused => Err(error("ROCm prefill stopped an unsplit pass")),
        }
    }

    /// `sync`, with each layer-major prompt pass split into `groups` layer
    /// groups (`ds4_session_set_prefill_yield`): between two it returns
    /// [`SyncProgress::Paused`], its workspace parked in the engine so that
    /// other sessions' batches use the engine's small decode workspace, and
    /// [`Self::resume_sync`] continues. Every layer keeps the arithmetic of
    /// an unsplit pass. One group runs `sync`.
    pub fn begin_sync(
        &mut self,
        engine: &mut Engine,
        prompt: &[i32],
        groups: usize,
    ) -> Result<SyncProgress, SessionError> {
        if self.paused.is_some() {
            return Err(error("session has a paused prefill pass"));
        }
        if prompt.is_empty() || prompt.len() >= self.context_size as usize {
            return Err(error("prompt exceeds context"));
        }
        let vocabulary = engine.vocab.len() as i32;
        if prompt.iter().any(|&t| t < 0 || t >= vocabulary) {
            return Err(error("prompt contains an invalid token ID"));
        }
        if self.cancelled() {
            return Err(interrupted("prefill cancelled"));
        }
        if self.checkpoint_valid
            && prompt.len() >= self.checkpoint.len()
            && prompt.starts_with(&self.checkpoint)
        {
            let start = self.checkpoint.len();
            let suffix = prompt.len() - start;
            if suffix > 0 {
                // A pending capture is materialized before the suffix reuses
                // its storage.
                let _ = self.seed_pending(engine, start as u32);
            }
            if suffix > 0 && suffix as u32 >= resume_prefill_min_tokens() {
                let pass = engine.lend(&self.graph.workspace).and_then(|(_, ws)| {
                    self.graph
                        .begin_range_pass(ws, prompt, start as u32, suffix as u32, groups)
                });
                return match pass {
                    Ok(pass) => self.run_sync(engine, pass, true),
                    Err(_) => {
                        self.checkpoint_valid = false;
                        Err(error(
                            "ROCm resumed prefill failed while extending checkpoint",
                        ))
                    }
                };
            }
            for &token in &prompt[start..] {
                if self.cancelled() {
                    return Err(interrupted("prefill cancelled"));
                }
                if self.commit(engine, token).is_err() {
                    self.checkpoint_valid = false;
                    return Err(error("ROCm decode failed while extending checkpoint"));
                }
            }
            return Ok(SyncProgress::Done);
        }
        self.checkpoint_valid = false;
        self.reset_dspark_request_state(true);
        if self.graph.reset(&engine.backend).is_err() {
            return Err(error("ROCm prefill state reset failed"));
        }
        let pass = engine
            .lend(&self.graph.workspace)
            .and_then(|(target, ws)| self.graph.begin_prompt_pass(&target, ws, prompt, groups));
        match pass {
            Ok(pass) => self.run_sync(engine, pass, false),
            Err(_) => Err(error("ROCm prefill failed")),
        }
    }

    /// Continues the sync stopped between two layer groups.
    pub fn resume_sync(&mut self, engine: &mut Engine) -> Result<SyncProgress, SessionError> {
        let Some(PausedSync {
            pass,
            resumed,
            owner,
        }) = self.paused.take()
        else {
            return Err(error("session has no paused prefill pass"));
        };
        if !engine.unpark_workspace(&owner) {
            self.checkpoint_valid = false;
            return Err(error("ROCm prefill lost its parked workspace"));
        }
        self.run_sync(engine, pass, resumed)
    }

    /// Runs `pass` to its next stop, which parks it, or to its end, which
    /// makes its prompt the checkpoint.
    fn run_sync(
        &mut self,
        engine: &mut Engine,
        mut pass: PromptPass,
        resumed: bool,
    ) -> Result<SyncProgress, SessionError> {
        let failed = |session: &mut Self| {
            session.checkpoint_valid = false;
            Err(error(if resumed {
                "ROCm resumed prefill failed while extending checkpoint"
            } else {
                "ROCm prefill failed"
            }))
        };
        let progress = engine.lend(&self.graph.workspace).and_then(|(target, ws)| {
            self.graph
                .run_prompt_pass(&target, ws, &mut pass, Some(&mut self.logits))
        });
        match progress {
            Ok(PassProgress::Done) => {
                self.checkpoint = pass.prompt().to_vec();
                self.checkpoint_valid = true;
                Ok(SyncProgress::Done)
            }
            Ok(PassProgress::Stopped) => {
                // Mid-pass, the caches hold no checkpoint.
                self.checkpoint_valid = false;
                let owner = Arc::new(());
                if engine
                    .park_workspace(&self.graph.workspace, Arc::downgrade(&owner))
                    .is_err()
                {
                    return failed(self);
                }
                self.paused = Some(PausedSync {
                    pass,
                    resumed,
                    owner,
                });
                Ok(SyncProgress::Paused)
            }
            Err(_) => failed(self),
        }
    }

    /// `ds4_session_eval`: one token after the checkpoint.
    pub fn eval(&mut self, engine: &mut Engine, token: i32) -> Result<(), SessionError> {
        if !self.checkpoint_valid
            || self.checkpoint.len() >= self.context_size as usize
            || token < 0
            || token >= engine.vocab.len() as i32
        {
            return Err(error(
                "decode needs a valid checkpoint, token, and context position",
            ));
        }
        if self.cancelled() {
            return Err(interrupted("decode cancelled"));
        }
        if self.commit(engine, token).is_err() {
            self.checkpoint_valid = false;
            return Err(error("ROCm decode failed"));
        }
        self.checkpoint_valid = true;
        Ok(())
    }

    /// `ds4_sessions_eval_batch`: one token after the checkpoint of each of
    /// two to eight sessions, run as one batch. The borrows make the
    /// sessions distinct (the duplicate check of C++), and the engine is the
    /// one engine of the process.
    pub fn eval_batch(
        engine: &mut Engine,
        items: &mut [(&mut Session, i32)],
    ) -> Result<(), SessionError> {
        if !(2..=8).contains(&items.len()) {
            return Err(error("batch decode requires two to eight sessions"));
        }
        let vocabulary = engine.vocab.len() as i32;
        for (session, token) in items.iter() {
            if !session.checkpoint_valid {
                return Err(error("batch decode contains an invalid session"));
            }
            if session.cancelled() {
                return Err(interrupted("batch decode cancelled"));
            }
            if *token < 0 || *token >= vocabulary {
                return Err(error("batch decode contains an invalid token"));
            }
            if session.checkpoint.len() >= session.context_size as usize {
                return Err(error("batch decode exceeds a session context"));
            }
        }
        let mut batch: Vec<BatchItem<'_>> = items
            .iter_mut()
            .map(|(session, token)| BatchItem {
                position: session.checkpoint.len() as u32,
                token: *token,
                graph: &mut session.graph,
                logits: &mut session.logits,
            })
            .collect();
        let (target, workspaces) = engine.lend_all();
        let result = eval_sessions_batch(&target, workspaces, &mut batch);
        drop(batch);
        for (session, token) in items.iter_mut() {
            match result {
                Ok(()) => {
                    session.checkpoint.push(*token);
                    // The batch does not capture support features; the
                    // request stays on exact target batching.
                    session.dspark_state.plain_only = true;
                    session.dspark_state.force_plain_request = true;
                    session.graph.dspark_set_capture_enabled(false);
                }
                Err(_) => session.checkpoint_valid = false,
            }
        }
        result.map_err(|_| error("ROCm batch decode failed"))
    }
}

#[cfg(test)]
mod tests {
    use super::argmax;

    const EXTREME: [f32; 3] = [-3e35, -2e35, -1e35];
    const MIXED: [f32; 5] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -3e35, -3e35];

    #[test]
    fn argmax_covers_the_finite_float_range() {
        assert_eq!(argmax(&EXTREME), 2);
    }

    #[test]
    fn argmax_skips_nonfinite_values_and_keeps_the_first_tie() {
        assert_eq!(argmax(&MIXED), 3);
    }

    /// A C++ null pointer and a zero length are both the empty slice.
    #[test]
    fn argmax_without_a_finite_logit_fails() {
        assert_eq!(argmax(&MIXED[..3]), -1);
        assert_eq!(argmax(&[]), -1);
        assert_eq!(argmax(&EXTREME[..0]), -1);
    }
}
