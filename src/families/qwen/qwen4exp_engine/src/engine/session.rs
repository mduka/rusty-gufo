//! Sessions: creating them, feeding prompts, syncing the MTP draft and
//! evaluating.

use super::*;

impl Session {
    pub fn logits(&self) -> &[f32] {
        if self.valid { &self.logits } else { &[] }
    }

    pub fn tokens(&self) -> &[i32] {
        if self.valid { &self.tokens } else { &[] }
    }

    pub fn position(&self) -> u32 {
        self.native.position()
    }

    pub fn context_size(&self) -> u32 {
        self.native.max_context()
    }

    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Names the storage the session's borrowed snapshots point into, once
    /// one exists.
    pub fn snapshot_owner(&self) -> Option<u64> {
        self.native.snapshots.get().map(|registry| registry.id())
    }

    pub fn allocated_bytes(&self) -> usize {
        self.native.allocated_bytes()
    }

    /// The account every K/V region of the session charges
    /// (`StateAccount`, Gufo #715).
    pub fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.native
            .attention
            .iter()
            .flatten()
            .find_map(|layer| layer.k_cache.state_region()?.account().cloned())
    }

    pub fn statistics(&self) -> SpeculativeStats {
        self.stats
    }

    /// The PLE n-gram rows this session gathered since creation, prefetches
    /// included (`NgramRowTotals`).
    pub fn ngram_row_totals(&self) -> crate::ngram::NgramTotals {
        self.native.ngram_counters.load()
    }

    /// A new request reusing cached context starts its own acceptance
    /// history.
    pub fn reset_draft_policy(&mut self) {
        self.draft_length.reset();
        // A fully reused prompt can start decoding without a sync. It still
        // starts a new request: no copy cursor, and no wider first step.
        self.lookup.begin_request();
        self.line_view.lookup.begin_request();
        self.think_close = ThinkClose::default();
        self.begin_d2_request();
    }

    /// A request's own copy width and trust, DFlash2 sampled calibrations, sampled
    /// long-run rate and value-end ratios (`ResetSampledDraftPolicy`):
    /// sampled widths learn within the request only, so a seeded request
    /// replays the same widths, and so the same text, whatever ran before
    /// it.
    pub(super) fn begin_d2_request(&mut self) {
        self.copy_width = policy::CopyWidth::default();
        self.copy_trust = 1.0;
        self.d2_sampled = D2Estimates::new(self.d2_costs, true);
        self.d2_free_sampled = ChainRatio::default();
        // Whether the drafter guesses where a value ends depends on the
        // request.
        self.d2_free = ChainRatio::default();
    }

    /// Cancellation is checked at forward, layer and snapshot-copy
    /// boundaries.
    pub fn set_cancellation_check(&mut self, check: Option<Arc<dyn Fn() -> bool + Send + Sync>>) {
        self.native.set_cancellation_check(check);
    }

    pub(super) fn mtp_enabled(&self) -> bool {
        self.native.mtp_enabled()
    }

    /// The image identity of the first `token_count` tokens (`ImageIdentity`).
    pub(super) fn image_identity(&self, token_count: usize) -> &[u8] {
        self.image_prompt.as_ref().map_or(&[], |prompt| prompt.identity_for_prefix(token_count))
    }

    /// Trunk rows the draft block may still read: `hidden_base..len`.
    pub(super) fn kept_hidden_rows(&self) -> u32 {
        if self.mtp_enabled() { self.tokens.len() as u32 - self.hidden_base } else { 0 }
    }
}

impl Model {
    pub fn create_session(&self, mode: SessionMode, max_context: u32) -> Result<Session, String> {
        if max_context == 0 || max_context > self.options.max_context {
            return Err("session context is outside the model limits".into());
        }
        let native = self.executor.create_session(mode, max_context)?;
        let d2 = match &self.dflash {
            Some(dflash) if mode == SessionMode::Speculative => {
                Some(dflash.new_state(self.executor.stream())?)
            }
            _ => None,
        };
        let d2_costs = Costs::new(self.traits.dflash2_policy());
        Ok(Session {
            native,
            tokens: Vec::new(),
            logits: vec![0.0; self.vocab_size() as usize],
            draft_token: 0,
            draft_confidence: 1.0,
            verify_logits: Vec::new(),
            hidden_base: 0,
            draft_length: LengthController::new(
                self.traits.mtp_costs(),
                self.options.max_draft_tokens,
                self.options.decode_concurrency,
            ),
            stats: SpeculativeStats::default(),
            image_prompt: None,
            anchor_hint: None,
            valid: true,
            draft_vocab: DraftVocab::new(
                DRAFT_VOCAB_EXTRA_ROWS - self.specials().map_or(0, |s| s.len() as u32),
            ),
            draft_vocab_stale: false,
            lookup: PromptLookup::default(),
            line_view: LineView::default(),
            think_close: ThinkClose::default(),
            copy_trust: 1.0,
            copy_width: policy::CopyWidth::default(),
            d2,
            d2_costs,
            d2_greedy: D2Estimates::new(d2_costs, false),
            d2_sampled: D2Estimates::new(d2_costs, true),
            d2_adapted: SelectionFeedback::new(D2Estimates::new(d2_costs, false)),
            d2_free: ChainRatio::default(),
            d2_free_sampled: ChainRatio::default(),
        })
    }

    /// The special tokens above the draft prefix the small head or the
    /// DFlash2 drafter's tables hold (`draft_specials_`).
    fn specials(&self) -> Option<&Vec<i32>> {
        self.draft_specials.as_ref().or(self.d2_specials.as_ref())
    }

    /// Prefix and special tokens: always in the small head
    /// (`InDraftSubset`).
    pub(super) fn in_draft_subset(&self, token: i32) -> bool {
        token >= 0
            && ((token as u32) < self.draft_prefix
                || self.specials().is_some_and(|s| s.binary_search(&token).is_ok()))
    }

    /// Brings the session's draft table up to its committed tokens
    /// (`SyncDraftVocab`).
    pub(super) fn sync_draft_vocab(&mut self, s: &mut Session) -> Result<(), String> {
        let Some(specials) = &self.draft_specials else {
            return Ok(());
        };
        if !s.mtp_enabled() {
            return Ok(());
        }
        let first = specials.len() as u32;
        let stale = s.draft_vocab_stale || s.draft_vocab.scanned() > s.tokens.len();
        if stale {
            s.draft_vocab.reset();
            s.draft_vocab_stale = false;
        }
        let tabled = s.draft_vocab.rare().len() as u32;
        let mut added = Vec::new();
        s.draft_vocab.catch_up_with(
            &s.tokens,
            |t| self.in_draft_subset(t),
            &self.draft_extension,
            Some(&mut added),
        );
        if !added.is_empty() || stale {
            self.executor.write_draft_rows(&mut s.native, first + tabled, &added, stale)?;
        }
        let groups = s.draft_vocab.extended();
        if groups == self.executor.draft_table_extension(&s.native) {
            return Ok(());
        }
        // Tokens the table took before a group's trigger may be that group's
        // rows. Their slots are emptied: a sampled proposal must not see a
        // token twice.
        let covered: Vec<u32> = (first..)
            .zip(s.draft_vocab.rare())
            .filter(|&(_, &id)| self.draft_extension.group(id) & groups != 0)
            .map(|(slot, _)| slot)
            .collect();
        self.executor.extend_draft_table(&mut s.native, groups, &covered)
    }

    /// Drops every token; the next sync starts at position 0.
    pub fn reset(&mut self, s: &mut Session) {
        self.reset_session(s, false);
    }

    /// [`reset`](Self::reset) of a healthy session the continuation cache
    /// reassigns: a speculative session (MTP or DFlash2) keeps its
    /// verification scratch and graphs (`ResetImpl(true)`).
    pub fn reset_reusing_scratch(&mut self, s: &mut Session) {
        self.reset_session(s, true);
    }

    fn reset_session(&mut self, s: &mut Session, reuse_scratch: bool) {
        s.valid = false;
        s.anchor_hint = None;
        let reset = s.native.reset(self.executor.stream(), reuse_scratch);
        s.tokens.clear();
        s.draft_vocab_stale = true;
        s.lookup.clear();
        s.line_view.clear();
        s.think_close = ThinkClose::default();
        s.hidden_base = 0;
        s.draft_length.reset();
        if let Some(st) = s.d2.as_mut() {
            st.restart(0);
        }
        self.executor.mtp_rewind(&mut s.native, 0);
        s.valid = reset.is_ok();
    }

    /// The draft block trails the trunk: MTP position i consumes token i+1
    /// and the trunk's hidden row of position i, so positions up to the
    /// current one replay once their successor is known (`DraftReplay`).
    pub(super) fn draft_replay(
        &self,
        s: &Session,
        next_token: i32,
    ) -> Result<Option<(Vec<i32>, i32)>, String> {
        let size = s.tokens.len() as u32;
        let mp = self.executor.mtp_position(&s.native);
        if mp >= size {
            return Ok(None);
        }
        if mp < s.hidden_base {
            return Err("draft block fell behind the kept hidden rows".into());
        }
        let mut replay = s.tokens[mp as usize + 1..].to_vec();
        replay.push(next_token);
        Ok(Some((replay, (mp - s.hidden_base) as i32)))
    }

    /// `DraftCatchUp`: replays the draft block up to `next_token`, proposing
    /// the next draft (a greedy token into `draft_token`, or candidates),
    /// through the small head with `draft_subset`.
    pub(super) fn draft_catch_up(
        &mut self,
        s: &mut Session,
        next_token: i32,
        propose: bool,
        candidates: Option<&mut MtpCandidates>,
        draft_subset: bool,
    ) -> Result<(), String> {
        let Some((replay, hidden_row)) = self.draft_replay(s, next_token)? else {
            return Ok(());
        };
        let mut token = s.draft_token;
        let mut confidence = s.draft_confidence;
        let greedy = propose && candidates.is_none();
        // A headless step needs only the persistent K/V.
        let output = MtpOutput {
            token: greedy.then_some(&mut token),
            confidence: Some(&mut confidence),
            candidates,
            kv_only: !propose,
            draft_subset,
        };
        self.executor.mtp_forward(&mut s.native, &replay, hidden_row, output)?;
        s.draft_token = token;
        s.draft_confidence = confidence;
        Ok(())
    }

    /// Appends `tokens` (one decode token, without boundaries) as a feed of
    /// one layer group (`Feed`).
    pub(super) fn feed(&mut self, s: &mut Session, tokens: &[i32]) -> Result<(), String> {
        let mut feed = Feed::new(tokens, false, Vec::new(), &[], 1, Captures::None);
        if !self.run_feed(s, &mut feed)? {
            return Err("an unsplit pass stopped between layer groups".into());
        }
        Ok(())
    }

    /// Runs `feed` to its end (`Ok(true)`) or to a stop of a prefill pass
    /// between layer groups (`Ok(false)`), which `feed` then holds.
    ///
    /// The tokens go in passes of at most the pass chunk, or one pass when
    /// the rest fits the current pass width (wide while the executor holds
    /// the wide scratch, which a prompt longer than one narrow pass asks
    /// for); a prefill pass that another one follows ends on a selection
    /// block (sparse attention groups the queries from each pass start).
    /// The feed's ascending boundaries (token counts) are captured inside
    /// the passes that cover them, at most [`MAX_PASS_CHECKPOINTS`] per
    /// pass, which then ends at the last of them. Without device room for the checkpoint storage a pass ends at
    /// its first boundary and the live session is captured there; the
    /// split-pass rows equal the in-pass rows. Each prefill pass names the
    /// one after it, the last one the start of `after`, so its n-gram rows
    /// are read on the way.
    fn run_feed(&mut self, s: &mut Session, feed: &mut Feed) -> Result<bool, String> {
        // A prompt longer than one narrow pass takes wide passes when the
        // host can spare their scratch (the runner already asked when its
        // step allows it).
        let unfed = feed.tokens.len().saturating_sub(feed.off);
        if feed.prefill && unfed > self.executor.narrow_batch() as usize {
            let _ = self.executor.acquire_wide_passes(unfed);
        }
        let max_speculative = self.executor.options().max_speculative;
        let ratio = self.config().compress_ratio.max(1) as usize;
        // The caller has consumed the boundaries the feed paused at.
        feed.reached.clear();
        if std::mem::take(&mut feed.release_pending) {
            self.executor.release_pass_checkpoints();
        }
        loop {
            if let Some(mut pass) = feed.pass.take() {
                if !self.executor.run_layered(&mut s.native, &mut pass.layered)? {
                    feed.pass = Some(pass);
                    return Ok(false);
                }
                let FeedPass { n, mut checkpoints, first, last, live, layered } = pass;
                self.executor.finish_layered(
                    &mut s.native,
                    layered,
                    Some(&mut s.logits),
                    &mut checkpoints,
                )?;
                self.d2_after_pass(s, feed.prefill, n, &mut checkpoints)?;
                self.after_pass(s, feed, n, checkpoints, first..last, live)?;
                if !feed.reached.is_empty() {
                    return Ok(false);
                }
                continue;
            }
            if feed.off >= feed.tokens.len() {
                return Ok(true);
            }
            let remaining = feed.tokens.len() - feed.off;
            let pass_rows = self.pass_through();
            let capacity = if remaining <= pass_rows { pass_rows } else { self.pass_chunk() };
            let mut n = capacity.min(remaining);
            let frontier = s.tokens.len();
            // A following pass starts on a selection block
            // (`WmmaCausalAttention`).
            let over = (frontier + n) % ratio;
            if feed.prefill && feed.off + n < feed.tokens.len() && over != 0 && n > over {
                n -= over;
            }
            // This pass captures boundaries [first, last) in place.
            let first = feed.next_boundary;
            let mut last = first;
            // The pass ends at its only boundary and the live session is
            // captured there, without an in-pass checkpoint.
            let mut live = false;
            let boundaries = &feed.boundaries;
            while last < boundaries.len() && boundaries[last] <= frontier + n {
                last += 1;
            }
            // A pass holds a bounded number of checkpoints; the next one
            // starts where the last of them ends.
            if last - first > MAX_PASS_CHECKPOINTS {
                last = first + MAX_PASS_CHECKPOINTS;
                n = boundaries[last - 1] - frontier;
            }
            // Past the fused WMMA kernel's extent (only with YaRN) attention
            // falls back to the per-token kernel, which an in-pass
            // checkpoint cannot use: the pass ends at the first boundary
            // instead, keeping split-pass arithmetic on both sides.
            if last > first
                && boundaries[first] < frontier + n
                && frontier + n > wmma_context_limit(self.config()) as usize
            {
                n = boundaries[first] - frontier;
                last = first + 1;
            }
            if last > first && !self.executor.reserve_checkpoint()? {
                n = boundaries[first] - frontier;
                last = first + 1;
                live = true;
            }
            let off = feed.off;
            if self.executor.dynamic_yarn() {
                let level = self.executor.yarn_level_for(frontier + n);
                self.executor.set_yarn_factor(&mut s.native, level)?;
            }
            if s.mtp_enabled() && !s.tokens.is_empty() {
                self.draft_catch_up(s, feed.tokens[off], false, None, false)?;
            }
            let mut checkpoints: Vec<PrefillCheckpoint> = Vec::new();
            for i in first..if live { first } else { last } {
                let prefix = (feed.boundaries[i] - frontier) as u32;
                let previous = checkpoints.last().map_or(0, |c| c.tokens);
                let checkpoint = PrefillCheckpoint::new(
                    self.config(),
                    &s.native,
                    &feed.tokens[off..off + n],
                    prefix,
                    previous,
                    i - first,
                    max_speculative,
                )?;
                if !self.executor.checkpoint_slot(i - first)? {
                    // No device room for another checkpoint in this pass:
                    // it ends at the previous one, which the next pass
                    // follows.
                    if checkpoints.is_empty() {
                        return Err("no device headroom for the prefill checkpoint".into());
                    }
                    n = previous as usize;
                    last = i;
                    break;
                }
                checkpoints.push(checkpoint);
            }
            let chunk = &feed.tokens[off..off + n];
            let mode = if feed.prefill { ForwardMode::Prefill } else { ForwardMode::Decode };
            // The chunk this loop, or the following sync, takes next.
            let rest =
                if off + n < feed.tokens.len() { &feed.tokens[off + n..] } else { &feed.after };
            let next_len = if rest.len() <= pass_rows { pass_rows } else { self.pass_chunk() };
            let next = if feed.prefill { &rest[..next_len.min(rest.len())] } else { &[] };
            if feed.prefill && s.d2.is_some() {
                self.executor.clear_dflash_features();
            }
            if feed.prefill && feed.groups > 1 {
                let layered = self.executor.begin_layered(
                    &mut s.native,
                    chunk,
                    1,
                    &checkpoints,
                    next,
                    feed.groups,
                )?;
                feed.pass = Some(FeedPass { n, checkpoints, first, last, live, layered });
                continue;
            }
            self.executor.forward_checkpoint(
                &mut s.native,
                chunk,
                1,
                Some(&mut s.logits),
                mode,
                &mut checkpoints,
                next,
            )?;
            self.d2_after_pass(s, feed.prefill, n, &mut checkpoints)?;
            self.after_pass(s, feed, n, checkpoints, first..last, live)?;
            if !feed.reached.is_empty() {
                return Ok(false);
            }
        }
    }

    /// The session's bookkeeping after a pass over the feed's next `n`
    /// tokens, and the captures of its boundaries `captured`: from the
    /// pass's `checkpoints`, or of the live session.
    fn after_pass(
        &mut self,
        s: &mut Session,
        feed: &mut Feed,
        n: usize,
        checkpoints: Vec<PrefillCheckpoint>,
        captured: std::ops::Range<usize>,
        live: bool,
    ) -> Result<(), String> {
        let max_speculative = self.executor.options().max_speculative as usize;
        // Past a checkpoint the session keeps only the rows after it.
        let kept = match checkpoints.last() {
            Some(c) if (c.tokens as usize) < n => n - c.tokens as usize,
            _ => n,
        };
        s.hidden_base = (s.tokens.len() + n - kept.min(max_speculative)) as u32;
        s.tokens.extend_from_slice(&feed.tokens[feed.off..feed.off + n]);
        feed.off += n;
        feed.next_boundary = captured.end;
        if let Captures::Pause = feed.captures {
            // The caller reads the checkpoints before the feed resumes,
            // which then returns the pass's extra slots.
            feed.release_pending = checkpoints.len() > 1;
            let mut checkpoints = checkpoints.into_iter();
            for i in captured {
                feed.reached.push(ReachedBoundary {
                    index: i,
                    boundary: feed.boundaries[i],
                    checkpoint: if live { None } else { checkpoints.next() },
                });
            }
            return Ok(());
        }
        // A capture of the live session reads its recurrent state as it is
        // (a decode-mode feed chains it).
        if live && !captured.is_empty() && !matches!(feed.captures, Captures::None) {
            self.executor.materialize_gdn(&mut s.native)?;
        }
        let result = (|| {
            for i in captured.clone() {
                let view = if live {
                    None
                } else {
                    let checkpoint = &checkpoints[i - captured.start];
                    Some((checkpoint, self.executor.checkpoint_storage(checkpoint.slot)?))
                };
                let boundary = feed.boundaries[i];
                match &mut feed.captures {
                    Captures::None | Captures::Pause => {}
                    Captures::Collect(snapshots) => {
                        let started = std::time::Instant::now();
                        let snapshot = match view {
                            Some((checkpoint, storage)) => {
                                self.snapshots.capture_checkpoint(s, checkpoint, storage)?
                            }
                            None => self.snapshots.capture_frontier(s)?,
                        };
                        snapshots.push((snapshot, started.elapsed().as_secs_f64() * 1e3));
                    }
                    Captures::Consume(consume) => consume(InPassCheckpoint {
                        index: i,
                        boundary,
                        snapshots: &self.snapshots,
                        session: s,
                        view,
                    })?,
                }
            }
            Ok(())
        })();
        if checkpoints.len() > 1 {
            self.executor.release_pass_checkpoints();
        }
        result
    }

    /// Makes the session's state equal to `prompt`, keeping the longest
    /// common prefix; recurrent state cannot rewind, so a divergence
    /// restarts the session (`Sync`).
    pub fn sync(&mut self, s: &mut Session, prompt: &[i32]) -> Result<(), String> {
        self.sync_before(s, prompt, &[])
    }

    /// [`sync`](Self::sync) that may name `next`, the tokens the following
    /// sync appends, so their n-gram rows are read during this one; it never
    /// changes the result.
    pub fn sync_before(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        next: &[i32],
    ) -> Result<(), String> {
        match self.begin_sync(s, prompt, next, &[], 1)? {
            SyncProgress::Done(_) => Ok(()),
            SyncProgress::Paused(_) => Err("an unsplit pass stopped between layer groups".into()),
        }
    }

    /// [`sync`](Self::sync) through a text boundary in the same pass
    /// (`SyncThrough`): returns the boundary's checkpoint, which restores
    /// like a snapshot of a session synced to `prompt[..boundary]`, and the
    /// milliseconds its copy took. The boundary must extend the frontier.
    pub fn sync_through(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        boundary: usize,
    ) -> Result<(SessionSnapshot, f64), String> {
        let (mut snapshots, capture_ms) = self.sync_through_all(s, prompt, &[boundary])?;
        let snapshot = snapshots.pop().ok_or("the prefill did not cross its checkpoint")?;
        Ok((snapshot, capture_ms))
    }

    /// [`sync_through`](Self::sync_through) for ascending `boundaries`
    /// anywhere beyond the frontier: each is captured inside the pass that
    /// covers it (at most [`MAX_PASS_CHECKPOINTS`] per pass) without
    /// splitting it. Returns one snapshot per boundary and the milliseconds
    /// all copies took.
    pub fn sync_through_all(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        boundaries: &[usize],
    ) -> Result<(Vec<SessionSnapshot>, f64), String> {
        if boundaries.is_empty() {
            return Err("checkpoints must ascend beyond the frontier in the prompt".into());
        }
        match self.begin_sync(s, prompt, &[], boundaries, 1)? {
            SyncProgress::Done(captured) => {
                let capture_ms = captured.iter().map(|(_, ms)| ms).sum();
                Ok((captured.into_iter().map(|(s, _)| s).collect(), capture_ms))
            }
            SyncProgress::Paused(_) => Err("an unsplit pass stopped between layer groups".into()),
        }
    }

    /// [`sync_before`](Self::sync_before) that hands each of `boundaries`
    /// (as for [`sync_through_all`](Self::sync_through_all)) to `consume`
    /// right after the pass that captured it (`SyncThroughComponents`).
    pub fn sync_through_with(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        next: &[i32],
        boundaries: &[usize],
        consume: InPassConsumer,
    ) -> Result<(), String> {
        if boundaries.is_empty() {
            return Err(
                "component checkpoints must ascend beyond the frontier in the prompt".into()
            );
        }
        match self.begin_sync_with(s, prompt, next, boundaries, 1, consume)? {
            SyncProgress::Done(_) => Ok(()),
            SyncProgress::Paused(_) => Err("an unsplit pass stopped between layer groups".into()),
        }
    }

    /// [`sync_before`](Self::sync_before), or with `boundaries`
    /// [`sync_through_all`](Self::sync_through_all), whose prefill passes
    /// stop between `groups` layer groups (`SetPrefillYield`): at a stop the
    /// session holds no other call until [`resume_sync`](Self::resume_sync)
    /// takes the returned [`PausedSync`] back, while other sessions may run.
    /// Every layer keeps the arithmetic of the unsplit pass.
    pub fn begin_sync(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        next: &[i32],
        boundaries: &[usize],
        groups: usize,
    ) -> Result<SyncProgress, String> {
        let captures = if boundaries.is_empty() {
            Captures::None
        } else {
            Captures::Collect(Vec::with_capacity(boundaries.len()))
        };
        self.start_sync(s, prompt, next, boundaries, groups, captures)
    }

    /// [`begin_sync`](Self::begin_sync) that pauses after each pass that
    /// reached boundaries: the returned [`PausedSync`] lists them
    /// ([`PausedSync::reached`]) with the session's tokens and kept rows
    /// already past the pass, and the checkpoints stay in their executor
    /// slots until [`resume_sync`](Self::resume_sync) continues the sync
    /// (or the next forward with checkpoints overwrites them). Layer-group
    /// stops and boundary pauses may follow each other.
    pub fn begin_sync_paused(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        next: &[i32],
        boundaries: &[usize],
        groups: usize,
    ) -> Result<SyncProgress, String> {
        self.start_sync(s, prompt, next, boundaries, groups, Captures::Pause)
    }

    /// [`begin_sync`](Self::begin_sync) that hands each boundary to
    /// `consume` instead of collecting its snapshot.
    pub fn begin_sync_with(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        next: &[i32],
        boundaries: &[usize],
        groups: usize,
        consume: InPassConsumer,
    ) -> Result<SyncProgress, String> {
        self.start_sync(s, prompt, next, boundaries, groups, Captures::Consume(consume))
    }

    fn start_sync(
        &mut self,
        s: &mut Session,
        prompt: &[i32],
        next: &[i32],
        boundaries: &[usize],
        groups: usize,
        captures: Captures,
    ) -> Result<SyncProgress, String> {
        if boundaries.iter().enumerate().any(|(i, &boundary)| {
            boundary <= s.tokens.len()
                || boundary > prompt.len()
                || (i != 0 && boundary <= boundaries[i - 1])
        }) {
            return Err("checkpoints must ascend beyond the frontier in the prompt".into());
        }
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if prompt.len() > s.context_size() as usize {
            return Err("prompt exceeds the session context".into());
        }
        s.lookup.begin_request();
        s.line_view.lookup.begin_request();
        s.think_close = ThinkClose::default();
        s.begin_d2_request();
        if !s.valid {
            self.reset(s);
        }
        let common = s.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if boundaries.is_empty() && common == prompt.len() && common == s.tokens.len() {
            return Ok(SyncProgress::Done(Vec::new()));
        }
        let common = if common != s.tokens.len() {
            self.reset(s);
            0
        } else {
            common
        };
        s.valid = false;
        let feed = Feed::new(&prompt[common..], true, boundaries.to_vec(), next, groups, captures);
        self.continue_sync(s, feed)
    }

    /// Continues a sync that stopped between two layer groups.
    pub fn resume_sync(
        &mut self,
        s: &mut Session,
        paused: PausedSync,
    ) -> Result<SyncProgress, String> {
        self.continue_sync(s, *paused.feed)
    }

    fn continue_sync(&mut self, s: &mut Session, mut feed: Feed) -> Result<SyncProgress, String> {
        if !self.run_feed(s, &mut feed)? {
            return Ok(SyncProgress::Paused(PausedSync { feed: Box::new(feed) }));
        }
        s.valid = true;
        Ok(SyncProgress::Done(match feed.captures {
            Captures::Collect(snapshots) => snapshots,
            _ => Vec::new(),
        }))
    }

    /// [`Snapshotter::checkpoint_bytes`].
    pub fn prefill_checkpoint_bytes(&self, s: &Session, position: u32) -> u64 {
        self.snapshots.checkpoint_bytes(s, position)
    }

    /// Appends one token (`Evaluate`).
    pub fn evaluate(&mut self, s: &mut Session, token: i32) -> Result<(), String> {
        self.release_wide_passes();
        if !s.valid {
            return Err("session needs a successful Sync after a failed operation".into());
        }
        if s.tokens.len() >= s.context_size() as usize {
            return Err("session context is full".into());
        }
        s.valid = false;
        self.feed(s, &[token])?;
        s.valid = true;
        Ok(())
    }
}

/// Where [`Model::begin_sync`] stands.
pub enum SyncProgress {
    /// A prefill pass waits between two layer groups.
    Paused(PausedSync),
    /// The session holds the prompt; with collected boundaries, each
    /// boundary's checkpoint and the milliseconds its copy took.
    Done(Vec<(SessionSnapshot, f64)>),
}

/// A sync whose prefill pass waits between two layer groups, or that
/// paused at the boundaries a pass reached ([`Model::begin_sync_paused`]);
/// dropping it leaves the session to be synced again.
pub struct PausedSync {
    feed: Box<Feed>,
}

impl PausedSync {
    /// The stopped pass (for checks).
    pub fn pass(&self) -> Option<&LayeredPass> {
        self.feed.pass.as_ref().map(|pass| &pass.layered)
    }

    /// The boundaries the last pass reached, ascending; empty at a stop
    /// between layer groups.
    pub fn reached(&self) -> &[ReachedBoundary] {
        &self.feed.reached
    }
}

/// A boundary a paused sync reached.
pub struct ReachedBoundary {
    /// The boundary's index among the sync's boundaries.
    pub index: usize,
    /// Its token count.
    pub boundary: usize,
    /// The pass's in-pass checkpoint of it (frontier, n-gram window, logits,
    /// kept rows, storage slot of `Executor::checkpoint_storage`); `None`
    /// when the live session is at the boundary.
    pub(crate) checkpoint: Option<PrefillCheckpoint>,
}

impl ReachedBoundary {
    /// Whether the live session is at the boundary.
    pub fn is_live(&self) -> bool {
        self.checkpoint.is_none()
    }

    pub fn checkpoint(&self) -> Option<&PrefillCheckpoint> {
        self.checkpoint.as_ref()
    }
}

/// A checkpoint a sync reached: inside a prefill pass, or, without device
/// room for the checkpoint storage, the live session at the end of one
/// (`PrefillCapture`'s view). Valid until the next forward.
pub struct InPassCheckpoint<'a> {
    /// The boundary's index among the sync's boundaries.
    pub index: usize,
    /// Its token count.
    pub boundary: usize,
    pub(crate) snapshots: &'a Snapshotter,
    pub(crate) session: &'a Session,
    pub(crate) view: Option<(&'a PrefillCheckpoint, &'a CheckpointStorage)>,
}

impl InPassCheckpoint<'_> {
    /// Whether the live session is at the boundary.
    pub fn is_live(&self) -> bool {
        self.view.is_none()
    }

    /// A borrowed snapshot of the session at the boundary, as
    /// [`Model::sync_through`] returns it.
    pub fn snapshot(&self) -> Result<SessionSnapshot, String> {
        match self.view {
            Some((checkpoint, storage)) => {
                self.snapshots.capture_checkpoint(self.session, checkpoint, storage)
            }
            None => self.snapshots.capture_frontier(self.session),
        }
    }
}

/// Receives each boundary of [`Model::sync_through_with`] and
/// [`Model::begin_sync_with`] right after the pass that reached it.
pub type InPassConsumer = Box<dyn FnMut(InPassCheckpoint<'_>) -> Result<(), String> + Send>;

/// What a feed does at its boundaries.
enum Captures {
    None,
    /// Keeps a snapshot of each (`SyncThrough`).
    Collect(Vec<(SessionSnapshot, f64)>),
    /// Hands each to a consumer (`SyncThroughComponents`).
    Consume(InPassConsumer),
    /// Pauses the feed after each pass that reached some, for the caller.
    Pause,
}

/// The tokens a feed appends, how far it got and the pass in flight.
struct Feed {
    tokens: Vec<i32>,
    off: usize,
    prefill: bool,
    /// Token counts to capture, ascending.
    boundaries: Vec<usize>,
    /// The first boundary no pass has captured yet.
    next_boundary: usize,
    after: Vec<i32>,
    /// Layer groups of each prefill pass (one: unsplit).
    groups: usize,
    captures: Captures,
    pass: Option<FeedPass>,
    /// The boundaries the feed paused at ([`Captures::Pause`]).
    reached: Vec<ReachedBoundary>,
    /// The paused pass took checkpoint slots above 0.
    release_pending: bool,
}

impl Feed {
    fn new(
        tokens: &[i32],
        prefill: bool,
        boundaries: Vec<usize>,
        after: &[i32],
        groups: usize,
        captures: Captures,
    ) -> Self {
        Self {
            tokens: tokens.to_vec(),
            off: 0,
            prefill,
            boundaries,
            next_boundary: 0,
            after: after.to_vec(),
            groups,
            captures,
            pass: None,
            reached: Vec::new(),
            release_pending: false,
        }
    }
}

/// A prefill pass of a feed split into layer groups, with the boundaries
/// `first..last` it captures.
struct FeedPass {
    n: usize,
    checkpoints: Vec<PrefillCheckpoint>,
    first: usize,
    last: usize,
    live: bool,
    layered: LayeredPass,
}
