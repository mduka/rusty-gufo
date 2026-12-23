//! A session's DFlash2 drafter (`Session::D2*` of `engine.cpp`): the
//! context rows each pass commits, the window an in-pass checkpoint keeps,
//! proposals with their widths, and the cached window a restore brings.

use super::*;
use crate::dflash2::{Request, WINDOW, WINDOW_HEADER_BYTES, WindowHeader};
use crate::dflash2_policy::{
    self as d2policy, BatchSession, BlockGrammar, CHAIN_PRIOR, Calibration, Rate,
};

/// The request's grammar for [`d2policy::fit_block`] (`SamplerGrammar`).
struct SamplerGrammar(SamplerState);

impl BlockGrammar for SamplerGrammar {
    fn allows(&mut self, token: i32) -> bool {
        token >= 0 && self.0.allows_token(token as TokenId).unwrap_or(false)
    }

    fn accept(&mut self, token: i32) {
        // `fit_block` accepts only tokens the grammar allows.
        let _ = self.0.accept(token as TokenId);
    }
}

/// `fit_block` for a request with a grammar (tool calls, JSON); `sampler`
/// has not yet accepted the anchor (`ConstrainDflash2Drafts`).
fn constrain_drafts(rq: &mut Request, sampler: &SamplerState) {
    if !rq.constrained || rq.n == 0 {
        return;
    }
    let mut grammar = SamplerGrammar(sampler.clone());
    grammar.accept(rq.anchor);
    d2policy::fit_block(rq, &mut grammar);
}

/// One target's DFlash2 width estimates (`D2Estimates`): the acceptance
/// calibration, P(every draft survives | its calibrated estimate) observed
/// on cycles that verify grammar tokens after the drafts (Gufo #1780), and
/// the long-run rate.
#[derive(Debug, Clone)]
pub(super) struct D2Estimates {
    cal: Calibration,
    chain_cal: Calibration,
    pub(super) rate: Rate,
}

impl D2Estimates {
    pub(super) fn new(costs: Costs, sampled: bool) -> Self {
        Self {
            cal: costs.calibration(sampled),
            chain_cal: Calibration::with_prior(&CHAIN_PRIOR),
            rate: Rate::new(costs),
        }
    }
}

impl Session {
    /// Makes the estimates a cycle's widths read the most recent of their
    /// session, fresh ones for a selection it has none of, as every read of
    /// Gufo's `SelectionFeedback::For` does; [`Session::d2_estimates_read`]
    /// then reads them.
    fn touch_d2_estimates(&mut self, sampled: bool) {
        self.d2_estimates_mut(sampled);
    }

    /// The estimates a cycle's widths read: the request's own when sampled,
    /// else the greedy ones of the session's target, stock or under its
    /// adapter selection (`D2Calibration`, `D2ChainCalibration`, `D2Rate`),
    /// once [`Session::touch_d2_estimates`] made them the most recent.
    fn d2_estimates_read(&self, sampled: bool) -> &D2Estimates {
        if sampled {
            return &self.d2_sampled;
        }
        match &self.native.lora {
            Some(plan) => self.d2_adapted.peek(plan.identity()),
            None => &self.d2_greedy,
        }
    }

    /// The estimates a cycle's observations move; a selection's become the
    /// most recent.
    pub(super) fn d2_estimates_mut(&mut self, sampled: bool) -> &mut D2Estimates {
        if sampled {
            return &mut self.d2_sampled;
        }
        match &self.native.lora {
            Some(plan) => self.d2_adapted.get(plan.identity()),
            None => &mut self.d2_greedy,
        }
    }

    /// The drafter's state of a DFlash2 session.
    pub(crate) fn d2_state(&self) -> Option<&dflash2::State> {
        self.d2.as_ref()
    }

    pub(crate) fn d2_state_mut(&mut self) -> Option<&mut dflash2::State> {
        self.d2.as_mut()
    }
}

impl Model {
    /// Writes the drafter context of the last pass's rows `[offset, offset
    /// + keep)` (a prompt pass: `prompt`), committed at positions from
    /// `pos0` (`D2Commit`).
    pub(super) fn d2_commit(
        &mut self,
        s: &mut Session,
        prompt: bool,
        pos0: usize,
        keep: u32,
        offset: u32,
    ) -> Result<(), String> {
        let (Some(st), Some(dflash)) = (s.d2.as_mut(), self.dflash.as_mut()) else {
            return Ok(());
        };
        if keep == 0 {
            return Ok(());
        }
        let stream = self.executor.stream();
        dflash.rebuild(stream, st)?;
        // the captured range holding the last kept row, from its start
        let end = offset + keep;
        let features = self.executor.last_dflash_features(prompt);
        let found = features.and_then(|f| Some((f, f.range_of(end - 1)?)));
        let Some((features, range)) = found else {
            // no features: the context restarts after these rows
            st.restart(pos0 + keep as usize);
            return Ok(());
        };
        // only the last window of rows is ever read
        let lo = offset.max(range.first).max(end.saturating_sub(WINDOW as u32));
        let rows = self.executor.dflash_feature_rows(&features).ok_or("DFlash2 features")?;
        let values = dflash.feature_values();
        let at = (range.row + lo - range.first) as usize * values;
        let n = (end - lo) as usize;
        dflash.inject(stream, st, rows.range(at..at + n * values), pos0 + (lo - offset) as usize, n)
    }

    /// Fills an in-pass checkpoint's drafter window after its pass, before
    /// [`d2_commit`](Self::d2_commit) (`D2CheckpointWindow`): the ring's
    /// rows before the pass, then the pass's, encoded.
    fn d2_checkpoint_window(
        &mut self,
        s: &mut Session,
        checkpoint: &mut PrefillCheckpoint,
        pos0: usize,
    ) -> Result<(), String> {
        let (Some(st), Some(dflash)) = (s.d2.as_mut(), self.dflash.as_mut()) else {
            return Ok(());
        };
        let (stream, out, features) = self.executor.dflash_window_parts(checkpoint.slot)?;
        let Some(mut out) = out else {
            return Ok(());
        };
        dflash.rebuild(stream, st)?;
        // pass rows before the boundary
        let t = checkpoint.tokens as usize;
        let boundary = pos0 + t;
        let lo = boundary.saturating_sub(WINDOW);
        // the pass's captured rows ending at the boundary
        let range = features
            .as_ref()
            .and_then(|(f, _)| if t >= 1 { f.range_of(t as u32 - 1) } else { None });
        // first position from the pass's rows
        let pass_lo = range.map_or(boundary, |r| lo.max(pos0 + r.first as usize));
        // older rows from the ring (the context before this pass)
        let mut ring_lo = pass_lo;
        if pass_lo == pos0 && st.valid == pos0 {
            ring_lo = lo.max(st.first).max(pos0.saturating_sub(WINDOW));
        }
        let ring = st.context_bytes().ok_or("DFlash2 context ring")?;
        let row_bytes = dflash.window_row_bytes();
        let mut at = 0;
        let mut p = ring_lo;
        while p < pass_lo {
            let r = p % dflash2::RING_ROWS;
            let n = (pass_lo - p).min(dflash2::RING_ROWS - r);
            let target = out.reborrow().cast::<u8>().ok_or("DFlash2 checkpoint window")?;
            stream
                .copy(
                    ring.range(r * row_bytes..(r + n) * row_bytes),
                    target.range(at * row_bytes..(at + n) * row_bytes),
                )
                .map_err(|e| format!("DFlash2 checkpoint window: {e}"))?;
            at += n;
            p += n;
        }
        if let (Some(range), Some((_, rows))) = (range, features)
            && pass_lo < boundary
        {
            let n = boundary - pass_lo;
            let row = range.row as usize + (pass_lo - pos0 - range.first as usize);
            let values = dflash.feature_values();
            let e = dflash.width();
            dflash.encode(
                stream,
                rows.range(row * values..(row + n) * values),
                n,
                out.reborrow().range(at * e..(at + n) * e),
            )?;
            at += n;
        }
        checkpoint.dflash_rows = at as u32;
        Ok(())
    }

    /// The drafter's part of a feed pass over `n` rows from the session's
    /// frontier (`Feed`): each in-pass checkpoint's window, which the
    /// checkpoints' consumers read beside this stream, then the pass's
    /// context rows.
    pub(super) fn d2_after_pass(
        &mut self,
        s: &mut Session,
        prompt: bool,
        n: usize,
        checkpoints: &mut [PrefillCheckpoint],
    ) -> Result<(), String> {
        if s.d2.is_none() {
            return Ok(());
        }
        let pos0 = s.tokens.len();
        for checkpoint in checkpoints.iter_mut() {
            self.d2_checkpoint_window(s, checkpoint, pos0)?;
        }
        if !checkpoints.is_empty() {
            self.executor
                .stream()
                .synchronize()
                .map_err(|e| format!("DFlash2 checkpoint window failed: {e}"))?;
        }
        self.d2_commit(s, prompt, pos0, n as u32, 0)
    }

    /// Brings the drafter's draft vocabulary table up to the committed
    /// tokens (`SyncDraftVocab`'s rule); whether a proposal after `anchor`
    /// may draft from the draft vocabulary (`D2DraftSubset`).
    fn d2_draft_subset(&self, s: &mut Session, anchor: i32) -> Result<bool, String> {
        let (Some(dflash), Some(st)) = (self.dflash.as_ref(), s.d2.as_mut()) else {
            return Ok(false);
        };
        if !dflash.has_subset() {
            return Ok(false);
        }
        if s.draft_vocab_stale
            || s.draft_vocab.scanned() == 0
            || s.draft_vocab.scanned() > s.tokens.len()
        {
            s.draft_vocab.reset();
            s.draft_vocab_stale = false;
            st.set_table(0, self.d2_specials.as_deref().unwrap_or_default())?;
        }
        let mut added = Vec::new();
        s.draft_vocab.catch_up(&s.tokens, |t| self.in_draft_subset(t), Some(&mut added));
        st.set_table(st.table_count(), &added)?;
        Ok(s.draft_vocab.fits(anchor, |t| self.in_draft_subset(t)))
    }

    /// The proposal request of `pending` after `anchor` (`D2Request`).
    fn d2_request(
        &self,
        s: &mut Session,
        pending: &PendingDecode,
        sampler: &SamplerState,
        anchor: i32,
    ) -> Result<Request, String> {
        let mut rq = Request {
            anchor,
            subset: self.d2_draft_subset(s, anchor)?,
            constrained: sampler.has_constraint() || sampler.forced_token().is_some(),
            pos: pending.base as usize,
            n: pending.width - 1,
            sampled: pending.sampled,
            ..Request::default()
        };
        if pending.sampled {
            let config = sampler.config();
            rq.temperature = config.temperature;
            rq.top_p = if config.top_p > 0.0 && config.top_p < 1.0 { config.top_p } else { 1.0 };
            rq.min_p = if config.min_p > 0.0 { config.min_p } else { 0.0 };
            // the proposal stream's own uniforms (`prepare_decode`'s
            // draft_rng)
            let mut rng = pending.draft_rng;
            for u in &mut rq.u {
                *u = sampling::uniform(&mut rng) as f32;
            }
            for u in &mut rq.redraw {
                *u = sampling::uniform(&mut rng) as f32;
            }
        }
        Ok(rq)
    }

    /// Appends `width` of the request's drafts to the chain, then copies
    /// may continue it (`D2Append`).
    fn d2_append(
        &self,
        s: &Session,
        pending: &mut PendingDecode,
        rq: &Request,
        width: usize,
        stop_at_eos: bool,
    ) -> Result<(), String> {
        pending.d2_proposed = true;
        pending.d2_drafts = 0;
        for j in 0..width.min(rq.n) {
            let token = rq.tokens[j];
            pending.chain.push(token);
            pending.d2_top[pending.d2_drafts] = rq.top[j];
            pending.d2_drafts += 1;
            if pending.sampled {
                let mut proposal = Proposal {
                    ids: [0; MTP_CANDIDATES],
                    probabilities: [0.0; MTP_CANDIDATES],
                    size: dflash2::TOP_K,
                    token: token as TokenId,
                    probability: rq.confidence[j],
                };
                for c in 0..dflash2::TOP_K {
                    proposal.ids[c] = rq.ids[j][c] as TokenId;
                    proposal.probabilities[c] = rq.mass[j][c] as f32 / (1u32 << 24) as f32;
                }
                pending.proposals.push(proposal);
                let sampler = pending.draft_sampler.as_mut().ok_or("missing draft sampler")?;
                sampler.accept(token as TokenId).map_err(|e| e.to_string())?;
            }
            if stop_at_eos && self.is_stop_token(token) {
                break;
            }
        }
        pending.width = pending.chain.len();
        // copies may continue a fully drafted chain
        let last = pending.chain.last().copied().unwrap_or_default();
        if pending.chain.len() < pending.lookup_cap && !(stop_at_eos && self.is_stop_token(last)) {
            self.append_lookup(s, pending, stop_at_eos, 1, false, false);
        }
        // without drafts the anchor decodes as an ordinary step
        pending.speculative = pending.chain.len() > 1;
        Ok(())
    }

    /// The drafter's context before a proposal at `base`: a restored window
    /// is rebuilt, and a restored or reused context without drafter rows
    /// restarts here.
    pub(super) fn d2_prepare(&mut self, s: &mut Session, base: usize) -> Result<(), String> {
        let (Some(st), Some(dflash)) = (s.d2.as_mut(), self.dflash.as_mut()) else {
            return Ok(());
        };
        dflash.rebuild(self.executor.stream(), st)?;
        if !st.ready(base) {
            st.first = base;
            st.valid = base;
        }
        Ok(())
    }

    /// One session's proposal (`PrepareDecode`'s DFlash2 path): the full
    /// block, then the width the policy chooses.
    pub(super) fn d2_propose(
        &mut self,
        s: &mut Session,
        pending: &mut PendingDecode,
        sampler: &SamplerState,
        anchor: i32,
        stop_at_eos: bool,
    ) -> Result<(), String> {
        let mut rq = self.d2_request(s, pending, sampler, anchor)?;
        {
            let (Some(st), Some(dflash)) = (s.d2.as_mut(), self.dflash.as_mut()) else {
                return Err("DFlash2 proposal without the drafter".into());
            };
            // The verification that follows starts with the first layer.
            let executor = &self.executor;
            dflash.propose(
                executor.stream(),
                std::slice::from_mut(&mut rq),
                &mut [st],
                Some(&|| executor.prefetch_step()),
            )?;
        }
        constrain_drafts(&mut rq, sampler);
        s.touch_d2_estimates(pending.sampled);
        let estimates = s.d2_estimates_read(pending.sampled);
        let width = d2policy::choose_session_width(
            &rq.top[..rq.n],
            &estimates.cal,
            &s.d2_costs,
            &estimates.rate,
            pending.base,
            !pending.sampled,
        );
        self.d2_append(s, pending, &rq, width, stop_at_eos)
    }

    /// One drafter pass for every DFlash2 session of a batched step that
    /// proposes, widths chosen jointly (`D2ProposeBatch`).
    pub(super) fn d2_propose_batch(
        &mut self,
        requests: &mut [DecodeRequest<'_>],
        pending: &mut [PendingDecode],
    ) -> Result<(), String> {
        if self.dflash.is_none() {
            return Ok(());
        }
        let mut rq = Vec::new();
        let mut who = Vec::new();
        let (mut fixed_rows, mut fixed_sessions) = (0, 0);
        for (i, r) in requests.iter_mut().enumerate() {
            let p = &mut pending[i];
            if p.chain.is_empty() {
                continue;
            }
            if !p.d2 || p.chain.len() != 1 || p.width < 2 || r.session.native.cancelled() {
                if p.d2 {
                    // nothing to propose: the chain stays as it is
                    p.width = p.chain.len();
                    p.speculative = p.chain.len() > 1;
                }
                fixed_rows += p.chain.len();
                fixed_sessions += 1;
                continue;
            }
            who.push(i);
            let anchor = p.chain[0];
            rq.push(self.d2_request(r.session, p, r.sampler, anchor)?);
        }
        let n = rq.len();
        if n == 0 {
            return Ok(());
        }
        // Every session proposes its whole block: the joint widths use them
        // (capping eight sessions at four drafts each cost 0.8%, at two
        // 3.5%). The sessions share one drafter pass. A sampled session's
        // drafts decide its text, and a seeded request replays in any batch:
        // the pass then rounds every row as when its session drafts alone,
        // and the draft-vocabulary and whole-head requests take a pass each,
        // so that its candidates do not depend on its neighbours (Gufo
        // #1775).
        let any_sampled = rq.iter().any(|r| r.sampled);
        let leads = |r: &Request| !any_sampled || r.subset;
        let order: Vec<usize> =
            (0..n).filter(|&g| leads(&rq[g])).chain((0..n).filter(|&g| !leads(&rq[g]))).collect();
        let first = order.iter().filter(|&&g| leads(&rq[g])).count();
        let mut rq: Vec<Request> = order.iter().map(|&g| rq[g]).collect();
        let who: Vec<usize> = order.iter().map(|&g| who[g]).collect();
        {
            let dflash = self.dflash.as_mut().ok_or("DFlash2 proposal without the drafter")?;
            let stream = self.executor.stream();
            let mut slots: Vec<Option<&mut dflash2::State>> =
                requests.iter_mut().map(|r| r.session.d2.as_mut()).collect();
            let mut states = who
                .iter()
                .map(|&i| slots[i].take().ok_or("DFlash2 session without state"))
                .collect::<Result<Vec<_>, _>>()?;
            if first != 0 {
                dflash.propose(stream, &mut rq[..first], &mut states[..first], None)?;
            }
            if first != n {
                dflash.propose(stream, &mut rq[first..], &mut states[first..], None)?;
            }
        }
        for (g, &i) in who.iter().enumerate() {
            constrain_drafts(&mut rq[g], requests[i].sampler);
        }
        // A sampled session's width depends on its own drafts alone, as when
        // it decodes alone: a seeded request then replays the same text in
        // any batch. Its rows are fixed rows of the greedy sessions' joint
        // widths.
        let mut widths = vec![0; n];
        let mut greedy = Vec::new();
        for (g, &i) in who.iter().enumerate() {
            let p = &pending[i];
            if !p.sampled {
                greedy.push(g);
                continue;
            }
            // The rule it takes alone, with its own calibration and rate.
            let own = &*requests[i].session;
            widths[g] = d2policy::choose_session_width(
                &rq[g].top[..rq[g].n],
                &own.d2_sampled.cal,
                &own.d2_costs,
                &own.d2_sampled.rate,
                p.base,
                false,
            );
            fixed_rows += 1 + widths[g];
            fixed_sessions += 1;
        }
        if !greedy.is_empty() {
            // Greedy sessions with the same adapter, history and drafts
            // (identical requests arriving together) are planned as one, at
            // the calibration of the first: copies on slots with different
            // histories would otherwise take different widths and stop
            // sharing their work (Gufo #2229).
            let groups = {
                let session_of = |j: usize| &*requests[who[greedy[j]]].session;
                d2policy::group_copies(greedy.len(), |a, b| {
                    let (x, y) = (session_of(a), session_of(b));
                    d2policy::same_drafts(&rq[greedy[a]], &rq[greedy[b]])
                        && x.lora_identity() == y.lora_identity()
                        && x.tokens == y.tokens
                })
            };
            let context = greedy.iter().map(|&g| pending[who[g]].base).max().unwrap_or(0);
            for &j in &groups.leader {
                requests[who[greedy[j]]].session.touch_d2_estimates(false);
            }
            let sessions: Vec<BatchSession<'_>> = groups
                .leader
                .iter()
                .zip(&groups.copies)
                .map(|(&j, &copies)| {
                    let g = greedy[j];
                    BatchSession {
                        p: &rq[g].top[..rq[g].n],
                        cal: &requests[who[g]].session.d2_estimates_read(false).cal,
                        copies,
                    }
                })
                .collect();
            let costs = requests[who[greedy[0]]].session.d2_costs;
            let joint = d2policy::choose_batch_widths(
                &sessions,
                &costs,
                context,
                costs.draft(n),
                true,
                fixed_rows,
                fixed_sessions,
            );
            for (&g, &slot) in greedy.iter().zip(&groups.slot) {
                widths[g] = joint[slot];
            }
        }
        for (g, &i) in who.iter().enumerate() {
            let r = &requests[i];
            let p = &mut pending[i];
            self.d2_append(r.session, p, &rq[g], widths[g], r.stop_at_eos)?;
            if p.lookup == 0 && r.sampler.has_constraint() {
                self.append_grammar_draft(r.session, p, r.sampler, r.stop_at_eos, 1)?;
            }
        }
        Ok(())
    }

    /// The grammar tokens (0 ..= `available`) worth verifying after a
    /// cycle's DFlash2 drafts (`D2GrammarRows`, Gufo #1780). They survive
    /// only with every draft before them, and each adds a verification row:
    /// they are verified as the width policy would a draft of that
    /// survival, learned from the cycles that verified grammar tokens. A
    /// last draft of the drafter's own choice (ending a string or picking a
    /// value) succeeds by request: code strings rarely end where guessed,
    /// enum values usually do. Its estimate follows recent outcomes.
    pub(super) fn d2_grammar_rows(
        s: &Session,
        pending: &mut PendingDecode,
        sampler: &SamplerState,
        available: usize,
    ) -> Result<usize, String> {
        {
            let mut walk = sampler.clone();
            for &token in &pending.chain[..pending.d2_drafts] {
                walk.accept(token as TokenId).map_err(|e| e.to_string())?;
            }
            let forced = walk.draft_grammar_tokens(1).map_err(|e| e.to_string())?;
            pending.d2_free_last =
                forced.first().is_none_or(|&f| f as i32 != pending.chain[pending.d2_drafts]);
        }
        // This cycle's proposal read made the estimates the most recent.
        let estimates = s.d2_estimates_read(pending.sampled);
        let (mut estimate, mut expect) = (1.0f64, 1.0f64);
        for &top in &pending.d2_top[..pending.d2_drafts] {
            estimate *= estimates.cal.estimate(top);
            expect += estimate;
        }
        pending.d2_chain = estimate as f32;
        let mut survive = estimates.chain_cal.estimate(pending.d2_chain);
        if pending.d2_free_last {
            survive *= if pending.sampled { &s.d2_free_sampled } else { &s.d2_free }.ratio();
        }
        let costs = &s.d2_costs;
        let rows = pending.chain.len();
        let context = pending.base;
        let verify = costs.verify(rows, context, 1);
        let mut best = 0;
        if costs.long_run_rate() {
            let rate = estimates.rate.rate();
            let mut best_gain = 0.0;
            for k in 1..=available {
                let gain =
                    k as f64 * survive - rate * (costs.verify(rows + k, context, 1) - verify);
                if gain > best_gain {
                    best_gain = gain;
                    best = k;
                }
            }
        } else {
            let draft = costs.draft(1);
            let mut best_rate = expect / (draft + verify);
            for k in 1..=available {
                let rate =
                    (expect + k as f64 * survive) / (draft + costs.verify(rows + k, context, 1));
                if rate > best_rate {
                    best_rate = rate;
                    best = k;
                }
            }
        }
        Ok(best)
    }

    /// Calibrates on a cycle's observed drafts (those kept and the first
    /// rejected), on whether its drafts all survived when grammar tokens
    /// followed them, and moves the long-run rate by the cycle's emitted
    /// drafts over their price (`FinishDecode`): grammar tokens after the
    /// drafts do not count as the drafter's.
    pub(super) fn d2_observe(s: &mut Session, pending: &PendingDecode, keep: u32, stop: bool) {
        if !pending.d2 {
            return;
        }
        let sampled = pending.sampled;
        let grammar = pending.grammar_draft != 0 && pending.d2_drafts != 0;
        let survived = keep as usize > pending.d2_drafts;
        if grammar && pending.d2_free_last {
            let free = if sampled { &mut s.d2_free_sampled } else { &mut s.d2_free };
            free.observe(f64::from(pending.d2_chain), survived);
        }
        let estimates = s.d2_estimates_mut(sampled);
        let seen = pending.d2_drafts.min((keep - 1 + u32::from(!stop)) as usize);
        for j in 0..seen {
            estimates.cal.observe(pending.d2_top[j], j + 1 < keep as usize);
        }
        if grammar && !pending.d2_free_last {
            estimates.chain_cal.observe(pending.d2_chain, survived);
        }
        let drafts = pending.d2_drafts as u32;
        estimates.rate.observe(keep.min(1 + drafts), drafts, pending.base);
    }

    /// The cached window of a capture (`CapturePrivatePiece`): at an
    /// in-pass checkpoint (`checkpoint`: its window's rows) ending at
    /// `position`, else the live context's when it ends at `position`.
    /// Its header goes in front of the restore buffer's rows; the live
    /// rows the last pass committed are complete when this returns (Gufo
    /// #1607's `AwaitStored`).
    pub(crate) fn d2_prepare_capture(
        &self,
        s: &mut Session,
        position: u32,
        checkpoint: Option<u32>,
    ) -> Result<Option<WindowHeader>, String> {
        let Some(st) = s.d2.as_mut() else {
            return Ok(None);
        };
        let header = match checkpoint {
            Some(rows) => WindowHeader { rows, end: u64::from(position) },
            None => {
                let (mut header, _) = st.live_window();
                // a window that does not end at this frontier restores
                // nothing
                if header.end != u64::from(position) {
                    header.rows = 0;
                }
                header
            }
        };
        let stream = self.executor.stream();
        stream
            .upload_blocking(&header.encode(), st.restore_bytes_mut().range(0..WINDOW_HEADER_BYTES))
            .map_err(|e| format!("DFlash2 window header: {e}"))?;
        if checkpoint.is_none() && header.rows != 0 {
            // The last pass's drafter rows are still queued on the
            // execution stream; the capture reads them from its own. It
            // waits for the rows' fence, not the stream (Gufo #1607).
            st.await_stored()?;
        }
        Ok(Some(header))
    }

    /// Clears a restore's window header before the loads (`BeginSharedRestore`).
    pub(crate) fn d2_begin_restore(&self, s: &mut Session) -> Result<(), String> {
        let Some(st) = s.d2.as_mut() else {
            return Ok(());
        };
        self.executor
            .stream()
            .fill_bytes(st.restore_bytes_mut().range(0..WINDOW_HEADER_BYTES), 0)
            .map_err(|e| format!("DFlash2 window header: {e}"))
    }

    /// The drafter restarts at a restored frontier `target`, from its
    /// cached window when the restore brought one, rebuilt before its next
    /// use (`Validate`).
    pub(crate) fn d2_finish_restore(&self, s: &mut Session, target: u32) -> Result<(), String> {
        let Some(st) = s.d2.as_mut() else {
            return Ok(());
        };
        let mut bytes = [0u8; WINDOW_HEADER_BYTES];
        self.executor
            .stream()
            .download_bytes(st.restore_bytes().range(0..WINDOW_HEADER_BYTES), &mut bytes)
            .map_err(|e| format!("DFlash2 window header: {e}"))?;
        st.restart(target as usize);
        if let Some(header) = WindowHeader::decode(&bytes)
            && header.end == u64::from(target)
            && header.rows as usize <= WINDOW
        {
            st.pending = header.rows as usize;
            st.pending_end = target as usize;
        }
        Ok(())
    }
}
