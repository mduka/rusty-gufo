//! One session's decode step: preparing it, the prompt-lookup rows, and
//! finishing it.

use super::*;

impl PendingDecode {
    /// Appends the current draft, drawing a sampled proposal first
    /// (`AppendDraft`).
    pub(super) fn append_draft(&mut self) -> Result<(), String> {
        if self.sampled {
            let sampler = self.draft_sampler.as_mut().ok_or("missing draft sampler")?;
            let proposal = policy::sample_proposal(&self.candidates, sampler, &mut self.draft_rng)?;
            self.draft = proposal.token as i32;
            sampler.accept(proposal.token).map_err(|e| e.to_string())?;
            self.proposals.push(proposal);
        }
        self.chain.push(self.draft);
        Ok(())
    }

    /// Whether the chain ends after its latest neural proposal
    /// (`GateStops`).
    pub(super) fn gate_stops(&self) -> bool {
        if !self.gated {
            return false;
        }
        if self.sampled {
            self.proposals.last().is_some_and(|p| p.probability < policy::SAMPLED_GATE_PROBABILITY)
        } else {
            self.draft_confidence < self.gate
        }
    }
}

/// Whether the grammar admits every chain token and then refuses `draft`
/// (the MTP loops' check before a greedy draft, Gufo #1780): such a draft is
/// a certain rejection, which grammar tokens replace.
pub(super) fn grammar_refuses_draft(
    sampler: &SamplerState,
    chain: &[i32],
    draft: i32,
) -> Result<bool, String> {
    let mut tentative = sampler.clone();
    for &token in chain {
        if token < 0 || !tentative.allows_token(token as TokenId).map_err(|e| e.to_string())? {
            return Ok(false);
        }
        tentative.accept(token as TokenId).map_err(|e| e.to_string())?;
    }
    Ok(draft < 0 || !tentative.allows_token(draft as TokenId).map_err(|e| e.to_string())?)
}

impl Model {
    /// Samples the anchor and prepares the draft chain (`PrepareDecode`).
    /// `defer_head` leaves catch-up and proposals to a batched caller;
    /// `batch_drafts` overrides the session's length policy.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_decode(
        &mut self,
        s: &mut Session,
        max_tokens: usize,
        sampler: &mut SamplerState,
        stop_at_eos: bool,
        pending: &mut PendingDecode,
        result: &mut DecodeResult,
        defer_head: bool,
        batch_drafts: Option<u32>,
        occupancy: u32,
    ) -> Result<(), String> {
        if max_tokens == 0 || s.tokens.is_empty() {
            return Err("decode needs an output, a positive budget and a synced prompt".into());
        }
        *result = DecodeResult::default();
        let max_speculative = self.executor.options().max_speculative as usize;
        let room = s.context_size() as usize - s.tokens.len();
        let cap = max_tokens.min(room).min(max_speculative);
        if self.executor.dynamic_yarn() {
            let level = self.executor.yarn_level_for(s.tokens.len() + cap + 1);
            self.executor.set_yarn_factor(&mut s.native, level)?;
        }
        pending.policy_concurrency = policy::policy_concurrency(
            sampler.config().uses_random_sampling(),
            sampler.config().seed >= 0,
            batch_drafts.is_some(),
            occupancy,
        );
        pending.planned_greedy = batch_drafts.is_some() && !sampler.config().uses_random_sampling();
        // Every chain ends after its first proposal below the gate (greedy:
        // the head's confidence, read back with each draft token in every
        // path; sampled: host-side q). An unplanned cycle drafts to its
        // budget; a jointly planned greedy batch keeps the planned width as
        // its cap. The controller still backs off to AR.
        let mut drafts = 0;
        let d2 = s.d2.is_some() && cap > 1;
        if d2 {
            // propose the full block; the policy picks the width after
            drafts = (cap - 1).min(self.options.max_draft_tokens as usize);
        }
        if s.mtp_enabled() && cap > 1 {
            drafts = match batch_drafts {
                Some(drafts) => (drafts as usize).min(cap - 1),
                None => s.draft_length.choose(
                    (cap - 1) as u32,
                    s.tokens.len() as u32,
                    pending.policy_concurrency,
                    false,
                ) as usize,
            };
            if batch_drafts.is_none() && drafts != 0 {
                drafts = (cap - 1).min(self.options.max_draft_tokens as usize);
            }
        }
        let width = if (s.mtp_enabled() || d2) && cap > 1 { 1 + drafts } else { cap };
        if width == 0 {
            result.stop = true;
            return Ok(());
        }
        // Greedy verification left the device argmax of these logits.
        let epoch = s.native.mutation_epoch();
        let hint = s
            .anchor_hint
            .take()
            .filter(|&(_, at, tokens)| at == epoch && tokens == s.tokens.len())
            .map(|(token, ..)| token);
        let anchor = sampler.sample_with_argmax(&s.logits, hint).map_err(|e| e.to_string())? as i32;
        let anchor_logprobs =
            sampling::collect_logprobs(&s.logits, anchor as TokenId, sampler.config().logprobs)
                .map_err(|e| e.to_string())?;
        if stop_at_eos && self.is_stop_token(anchor) {
            result.terminal_logprobs = anchor_logprobs;
            result.stop_token = Some(anchor);
            result.stop = true;
            return Ok(());
        }
        result.logprobs.extend(anchor_logprobs);
        if (!s.mtp_enabled() && !d2) || width < 2 {
            if s.mtp_enabled() && !defer_head {
                self.draft_catch_up(s, anchor, false, None, false)?;
            }
            pending.chain = vec![anchor];
            pending.base = s.tokens.len() as u32;
            // A jointly planned batch (`batch_drafts`) keeps one-row steps
            // where it chose no drafts. A request without a plan, alone or
            // beside a sampled peer, may still verify forced tokens, within
            // `max_speculative` with MTP.
            if batch_drafts.is_none() {
                let max_verify = self.executor.options().max_verify as usize;
                self.append_forced_span(
                    s,
                    pending,
                    sampler,
                    stop_at_eos,
                    max_tokens.min(room).min(max_verify),
                )?;
            }
            return Ok(());
        }
        let base = s.tokens.len() as u32;
        let sampled = sampler.config().uses_random_sampling();
        // Greedy rows stay on the device, penalties included; a grammar
        // takes each legal argmax and downloads the rows only at the first
        // forbidden one.
        let gpu_greedy = sampler.config().temperature == 0.0;
        // Whether the cycle may draft through the small head; the table then
        // decides per cycle (`DraftVocab::fits`). Penalties and constraints
        // never matter: drafts ignore both, and verification applies them
        // over the full target vocabulary. Sampled requests may at any
        // session count: verification corrects their proposals against the
        // full target distribution, and the choice reads only the request's
        // own tokens, so seeded output does not depend on overlapping
        // requests. Greedy requests use the small head on one session, when
        // they decode alone (`occupancy` 1: no peer shares the step), or in
        // a planned batch, so changed proposal chains cannot delay unplanned
        // peers.
        let allow_subset = draft_subset_allowed(
            sampler.config().uses_random_sampling(),
            self.options.decode_concurrency,
            occupancy,
            batch_drafts.is_some(),
        );
        // A cycle-local proposal stream keeps pending RNG state out of
        // snapshots; target verification keeps its own draws.
        pending.draft_rng =
            if sampled { sampling::next_random(sampler.mutable_rng_state()) } else { 0 };
        // The draft proposes without the grammar; target verification keeps
        // it.
        let mut draft_sampler = sampler.without_constraint();
        draft_sampler.accept(anchor as TokenId).map_err(|e| e.to_string())?;
        pending.draft_sampler = Some(draft_sampler);
        pending.chain = vec![anchor];
        pending.width = width;
        pending.gated = true;
        pending.alone = policy::decoding_alone(sampled, batch_drafts.is_some(), occupancy);
        pending.gate = policy::greedy_gate(sampled, batch_drafts.is_some(), occupancy);
        pending.base = base;
        pending.grammar_cap = cap;
        pending.speculative = true;
        pending.sampled = sampled;
        pending.gpu_greedy = gpu_greedy;
        // Sampled rows also stay on the device when their target top-k can
        // travel as compact candidate sets.
        pending.gpu_verification = gpu_greedy || mtp::can_compact_mtp_verification(sampler);
        let rows = max_speculative * self.vocab_size() as usize;
        if !pending.gpu_verification && s.verify_logits.len() < rows {
            s.verify_logits = vec![0.0; rows];
        }
        // Both execution paths use the same request-local copy rule:
        // scheduling a peer must not change a sampled request's proposals or
        // RNG sequence. A request's first speculative step copies nothing.
        pending.lookup_cap = if s.lookup.step(base as usize) { cap } else { 0 };
        // The numbered prompt lines' lookup bounds its matches by the same
        // request start.
        let _ = s.line_view.lookup.step(base as usize);
        // A session decoding alone may verify a copy wider than its draft
        // chains (Gufo #1459's wide copy verification): the shared
        // projections read their weights once for every row. The width grows
        // only while whole copies are accepted, so a copy that diverges costs
        // at most the last width. Sampled requests qualify when nothing
        // replays them (no seed) and their rows verify compactly on the
        // device.
        let max_copy_rows = self.executor.max_copy_rows() as usize;
        pending.wide = !defer_head
            && pending.lookup_cap != 0
            && (gpu_greedy
                || (sampled
                    && sampler.config().seed < 0
                    && mtp::can_compact_wide_verification(sampler, max_copy_rows)));
        if pending.wide {
            let width = s.copy_width.rows(max_speculative as u32) as usize;
            let rows = max_tokens.min(room).min(max_copy_rows).min(width);
            pending.lookup_cap = pending.lookup_cap.max(rows);
        }
        if pending.lookup_cap != 0 {
            let request_start = s.lookup.save().request_start;
            let request_start =
                (request_start != lookup::NO_STATE).then_some(request_start as usize);
            if sampled {
                // Sampled requests index their starting prompt. Once the
                // request closed its reasoning, that span is immutable as
                // well and often holds code, JSON or text the answer repeats:
                // it is indexed up to its `</think>`, the live answer still
                // left out (Gufo #1814).
                let end = s.think_close.source_end(&s.tokens, request_start, self.think_end);
                if request_start.is_some_and(|start| end > start) {
                    s.lookup.extend(&s.tokens[..end], false);
                } else {
                    s.lookup.extend(&s.tokens, true);
                }
            } else {
                s.lookup.extend(&s.tokens, false);
                // Answers are copied from the prompt: its numbered lines
                // join the view.
                s.line_view.extend(
                    &s.tokens,
                    request_start,
                    |range| self.tokenizer.decode(range),
                    |text| self.tokenizer.encode_text_bytes(text),
                );
            }
        }
        // Copies can supply the whole chain without the neural head. A
        // sampled copy may only after an accepted copy established its source
        // and a full sampled match still holds: new or short matches keep the
        // neural proposal, since shared syntax alone predicts poorly at
        // temperature. DFlash2's drafts are cheap and good: once the
        // request's copies mostly fail (`copy_trust`), a new 12..23-token
        // match no longer displaces them (thinking-heavy copy prompts +5.5%;
        // resumed copies keep their rule).
        if self.append_lookup(s, pending, stop_at_eos, 3, sampled, d2 && s.copy_trust < 0.5) {
            if !defer_head && !d2 {
                self.draft_catch_up(s, anchor, false, None, false)?;
            }
            return Ok(());
        }
        // Only a chain of copies alone is wide.
        pending.lookup_cap = pending.lookup_cap.min(cap);
        if d2 {
            pending.d2 = true;
            pending.gated = false;
            self.d2_prepare(s, base as usize)?;
            if defer_head {
                return Ok(());
            }
            self.d2_propose(s, pending, sampler, anchor, stop_at_eos)?;
            if pending.lookup == 0 && sampler.has_constraint() {
                self.append_grammar_draft(s, pending, sampler, stop_at_eos, 1)?;
            }
            return Ok(());
        }
        if allow_subset {
            self.sync_draft_vocab(s)?;
        }
        pending.draft_subset = allow_subset
            && self.draft_specials.is_some()
            && s.draft_vocab.fits_with(anchor, |t| self.in_draft_subset(t), &self.draft_extension);
        // Wider verification slowed short resumed replies, so cycles within
        // two blocks of the remaining budget keep the established costs, as
        // do full target rows (a forced token or a wide top-k): the small-head
        // curve does not price their transfers. The confidence gate already
        // sets the chain length, so the curve only prices the controller's
        // AR backoff (`FinishDecode`).
        pending.sampled_subset_cost = sampled
            && pending.gpu_verification
            && pending.draft_subset
            && max_tokens.min(room) > 2 * max_speculative;
        if !defer_head {
            let candidates = sampled.then_some(&mut pending.candidates);
            self.draft_catch_up(s, anchor, true, candidates, pending.draft_subset)?;
        }
        pending.draft = s.draft_token;
        pending.draft_confidence = s.draft_confidence;
        if !defer_head {
            while pending.chain.len() < pending.width {
                // A greedy draft the grammar refuses is a certain rejection:
                // the grammar's forced tokens replace it, or the chain ends.
                if !sampled
                    && sampler.has_constraint()
                    && grammar_refuses_draft(sampler, &pending.chain, pending.draft)?
                {
                    if !self.append_grammar_draft(s, pending, sampler, stop_at_eos, 1)? {
                        pending.width = pending.chain.len();
                        pending.speculative = pending.chain.len() > 1;
                    }
                    break;
                }
                pending.append_draft()?;
                // Drafting stops at a drafted end of generation.
                if stop_at_eos && pending.chain.last().is_some_and(|&t| self.is_stop_token(t)) {
                    pending.width = pending.chain.len();
                    break;
                }
                if self.append_lookup(s, pending, stop_at_eos, 1, false, false) {
                    break;
                }
                if pending.gate_stops() {
                    // A weak final proposal of a request decoding alone is
                    // not worth its verification row (Gufo #1695).
                    if pending.alone
                        && pending.chain.len() > 2
                        && pending.draft_confidence < self.traits.mtp_alone_drop_probability()
                    {
                        pending.chain.pop();
                    }
                    if sampler.has_constraint() {
                        self.append_grammar_draft(s, pending, sampler, stop_at_eos, 1)?;
                    }
                    pending.width = pending.chain.len();
                    break;
                }
                if pending.chain.len() < pending.width {
                    let draft = pending.draft;
                    let mut token = pending.draft;
                    let mut confidence = pending.draft_confidence;
                    let output = if sampled {
                        MtpOutput {
                            token: None,
                            confidence: Some(&mut confidence),
                            candidates: Some(&mut pending.candidates),
                            kv_only: false,
                            draft_subset: pending.draft_subset,
                        }
                    } else {
                        MtpOutput {
                            token: Some(&mut token),
                            confidence: Some(&mut confidence),
                            candidates: None,
                            kv_only: false,
                            draft_subset: pending.draft_subset,
                        }
                    };
                    self.executor.mtp_forward(&mut s.native, &[draft], -1, output)?;
                    if !sampled {
                        pending.draft = token;
                    }
                    pending.draft_confidence = confidence;
                }
            }
        }
        Ok(())
    }

    /// Appends prompt-lookup copies within the prepared budget, stopping at
    /// an end of generation when enabled (`AppendLookup`); true when it
    /// appended any. A sampled copy is a point-mass proposal: accepted with
    /// the target's p(token), and a rejection resamples from the target
    /// without it. `long_match`: a new source needs the sampled match
    /// length.
    pub(super) fn append_lookup(
        &self,
        s: &Session,
        pending: &mut PendingDecode,
        stop_at_eos: bool,
        minimum: usize,
        require_resume: bool,
        long_match: bool,
    ) -> bool {
        let cap = pending.lookup_cap;
        let Some(&last) = pending.chain.last() else {
            return false;
        };
        if pending.chain.len() >= cap || (stop_at_eos && self.is_stop_token(last)) {
            return false;
        }
        let min_match = if pending.sampled || long_match {
            lookup::SAMPLED_MIN_MATCH
        } else {
            lookup::MIN_MATCH
        };
        let found = s.lookup.find(&s.tokens, &pending.chain, min_match, require_resume);
        // A greedy copy of numbered prompt lines finds them without their
        // numbers; the longer match wins (Gufo #2140).
        if !pending.sampled {
            let viewed = s.line_view.find(&s.tokens, &pending.chain, min_match, require_resume);
            if viewed.length > found.length {
                let room = cap - pending.chain.len();
                let stop = |t| stop_at_eos && self.is_stop_token(t);
                let Some(count) =
                    s.line_view.copy(viewed.start, room, minimum, stop, &mut pending.chain)
                else {
                    return false;
                };
                pending.lookup = count as u32;
                pending.lookup_start = viewed.start;
                pending.lookup_view = true;
                pending.width = pending.chain.len();
                return true;
            }
        }
        if found.length == 0 {
            return false;
        }
        // A source that ends where the context does repeats it with period
        // context - found.start: past the committed history, the copy
        // continues from the chain and its own proposals. Within a repeated
        // token or short cycle (padding, separators) the newest, longest
        // match is one period back; capped at the history, it copied one
        // period a cycle and never reached the copy-first or wide-copy
        // widths. A sampled request indexes only its prompt, and its copies
        // stay within that source.
        let history = s.tokens.len();
        let indexed = s.lookup.indexed_tokens();
        let room = cap - pending.chain.len();
        let available = if pending.sampled || indexed < history {
            room.min(indexed - found.start)
        } else {
            room
        };
        if available < minimum {
            return false;
        }
        // Greedy copies of this answer's previous line take the prompt
        // list's next entry where that line had its own
        // (`PromptLookup::splice`, Gufo #1655).
        let mut spliced = Vec::new();
        let splice = !pending.sampled
            && s.lookup.splice(
                &s.tokens,
                found.start,
                room,
                |t| self.is_line_break_token(t),
                |t| self.is_blank_token(t),
                &mut spliced,
            )
            && spliced.len() >= minimum;
        let copy = if splice { spliced.len() } else { available };
        let mut count = 0;
        while count < copy {
            let at = found.start + count;
            let token = if splice {
                spliced[count]
            } else if at < history {
                s.tokens[at]
            } else {
                pending.chain[at - history]
            };
            pending.chain.push(token);
            count += 1;
            if pending.sampled {
                let mut proposal = Proposal {
                    ids: [0; MTP_CANDIDATES],
                    probabilities: [0.0; MTP_CANDIDATES],
                    size: 1,
                    token: token as TokenId,
                    probability: 1.0,
                };
                proposal.ids[0] = token as TokenId;
                proposal.probabilities[0] = 1.0;
                pending.proposals.push(proposal);
            }
            if stop_at_eos && self.is_stop_token(token) {
                break;
            }
        }
        pending.lookup = count as u32;
        pending.lookup_start = found.start;
        pending.lookup_view = false;
        pending.width = pending.chain.len();
        count != 0
    }

    /// A greedy step without drafts (an autoregressive session, or MTP
    /// backing off) still verifies the grammar's forced tokens after the
    /// anchor in the same pass, at most `cap` rows in all
    /// (`AppendForcedSpan`, Gufo #1855). Greedy verification takes the
    /// target's own choice at every row, so the kept tokens are those
    /// one-token steps would select; a sampled request keeps its one-token
    /// steps and their draws.
    fn append_forced_span(
        &self,
        s: &mut Session,
        pending: &mut PendingDecode,
        sampler: &SamplerState,
        stop_at_eos: bool,
        mut cap: usize,
    ) -> Result<(), String> {
        // `prepare_decode` set the level for one row past a one-row pass
        // (cap 1): the forced rows stop where one-token decode would take
        // another level.
        if !s.mtp_enabled() && s.d2.is_none() {
            cap = self.executor.yarn_level_rows(pending.base as usize + 2, cap);
        }
        if cap < 2 || !sampler.has_constraint() || sampler.config().uses_random_sampling() {
            return Ok(());
        }
        pending.grammar_cap = cap;
        if !self.append_grammar_draft(s, pending, sampler, stop_at_eos, 1)? {
            return Ok(());
        }
        // Rows are checked on the host with the sampler's own selection.
        pending.gpu_greedy = false;
        pending.gpu_verification = false;
        pending.backoff = s.mtp_enabled();
        let rows = pending.chain.len() * self.vocab_size() as usize;
        if s.verify_logits.len() < rows {
            s.verify_logits.resize(rows, 0.0);
        }
        Ok(())
    }

    /// Appends the lossless tokens the grammar implies after the chain
    /// within `grammar_cap` (`AppendGrammarDraft`, Gufo #1780); true when it
    /// appended any. After DFlash2 drafts their number follows the width
    /// policy ([`Model::d2_grammar_rows`]). A sampled grammar token is a
    /// point-mass proposal, as a copy is.
    pub(super) fn append_grammar_draft(
        &self,
        s: &Session,
        pending: &mut PendingDecode,
        sampler: &SamplerState,
        stop_at_eos: bool,
        minimum: usize,
    ) -> Result<bool, String> {
        let Some(&last) = pending.chain.last() else {
            return Ok(false);
        };
        if !sampler.has_constraint() || pending.chain.len() >= pending.grammar_cap {
            return Ok(false);
        }
        if stop_at_eos && self.is_stop_token(last) {
            return Ok(false);
        }
        let room = pending.grammar_cap - pending.chain.len();
        if room < minimum {
            return Ok(false);
        }
        let mut tentative = sampler.clone();
        for &token in &pending.chain {
            if token < 0 || !tentative.allows_token(token as TokenId).map_err(|e| e.to_string())? {
                return Ok(false);
            }
            tentative.accept(token as TokenId).map_err(|e| e.to_string())?;
        }
        let mut drafted = tentative.draft_grammar_tokens(room).map_err(|e| e.to_string())?;
        if pending.d2 && pending.d2_drafts != 0 && !drafted.is_empty() {
            let rows = Self::d2_grammar_rows(s, pending, sampler, drafted.len())?;
            drafted.truncate(rows);
        }
        if drafted.len() < minimum {
            return Ok(false);
        }
        let mut count = 0;
        for token in drafted {
            if token >= self.vocab_size() {
                break;
            }
            pending.chain.push(token as i32);
            if pending.sampled {
                let mut proposal = Proposal {
                    ids: [0; MTP_CANDIDATES],
                    probabilities: [0.0; MTP_CANDIDATES],
                    size: 1,
                    token,
                    probability: 1.0,
                };
                proposal.ids[0] = token;
                proposal.probabilities[0] = 1.0;
                pending.proposals.push(proposal);
                let draft_sampler =
                    pending.draft_sampler.as_mut().ok_or("missing draft sampler")?;
                draft_sampler.accept(token).map_err(|e| e.to_string())?;
            }
            count += 1;
            if stop_at_eos && self.is_stop_token(token as i32) {
                break;
            }
        }
        if count == 0 {
            return Ok(false);
        }
        pending.grammar_draft += count;
        pending.width = pending.chain.len();
        pending.speculative = pending.chain.len() > 1;
        Ok(true)
    }

    /// Verifies the chain against the target rows, rolls back to the kept
    /// prefix and commits it (`FinishDecode`). `batch_predictions`: this
    /// chain's rows of a batch's greedy predictions
    /// ([`Executor::batch_greedy_predictions`]). Between
    /// [`Executor::begin_deferred_rows`] and the flush, the kept frontier's
    /// logits come down with the flush as the returned row.
    pub(super) fn finish_decode(
        &mut self,
        s: &mut Session,
        sampler: &mut SamplerState,
        stop_at_eos: bool,
        pending: &PendingDecode,
        result: &mut DecodeResult,
        batch_predictions: Option<&[ArgmaxCandidate]>,
    ) -> Result<Option<DeferredRow>, String> {
        let chain = &pending.chain;
        let anchor = chain[0];
        let k = chain.len() as u32;
        let vocab = self.vocab_size() as usize;
        let stops = self.tokenizer.stop_tokens();
        let is_stop = |token: i32| {
            stop_at_eos && u32::try_from(token).is_ok_and(|token| stops.contains(token))
        };
        if !pending.speculative {
            s.draft_length.observe_ar_token();
            // A DFlash2 cycle that verified none of its drafts (Gufo #1836).
            if pending.d2_proposed {
                s.d2_estimates_mut(pending.sampled).rate.observe(1, 0, pending.base);
            }
            self.d2_commit(s, false, pending.base as usize, 1, pending.batch_offset)?;
            s.hidden_base = pending.base;
            s.tokens.push(anchor);
            sampler.accept(anchor as TokenId).map_err(|e| e.to_string())?;
            result.tokens.push(anchor);
            return Ok(None);
        }
        sampler.accept(anchor as TokenId).map_err(|e| e.to_string())?;
        // Every row's argmax: the kept row's is the next anchor. Under
        // penalties the selection takes at most seven rows (C++ verifies only
        // the drafts' rows); without the kept row there is no anchor hint. A
        // wide copy's rows take several selections then.
        let max_speculative = self.executor.options().max_speculative;
        let wide = k > self.executor.options().max_verify;
        let greedy_rows = if sampler.config().penalties_enabled() && !wide {
            (k as usize).min(crate::state::PENALTY_ROWS)
        } else {
            k as usize
        };
        let mut greedy = vec![ArgmaxCandidate::default(); k as usize];
        match batch_predictions {
            Some(rows) if pending.gpu_greedy => {
                greedy[..greedy_rows].copy_from_slice(&rows[..greedy_rows]);
            }
            _ if pending.gpu_greedy => {
                self.executor.greedy_mtp_predictions(
                    &mut greedy[..greedy_rows],
                    sampler,
                    &chain[1..],
                )?;
            }
            _ => {}
        }
        let mut keep = 1u32;
        let mut correction = None;
        let mut stop_token = None;
        let mut cpu_rows = false;
        // Downloads rows `first..k` once, for exact selection on the host;
        // an autoregressive session's forced span and a wide copy may take
        // more rows than `max_speculative`.
        let max_rows = max_speculative.max(k) as usize * vocab;
        let download_remaining =
            |executor: &Executor, s: &mut Session, first: usize| -> Result<(), String> {
                if s.verify_logits.len() < max_rows {
                    s.verify_logits = vec![0.0; max_rows];
                }
                executor.read_verification_rows(
                    first,
                    &mut s.verify_logits[first * vocab..k as usize * vocab],
                )
            };
        let mut candidates = Vec::new();
        if pending.gpu_verification && !pending.gpu_greedy {
            // Accepting the anchor may activate a tool grammar or a
            // reasoning budget, or exceed the bounded penalty workspace:
            // those keep the complete rows.
            if mtp::can_compact_mtp_verification(sampler)
                && (!wide || mtp::can_compact_wide_verification(sampler, k as usize))
            {
                candidates =
                    self.executor.sampled_mtp_candidates(k as usize - 1, sampler, &chain[1..])?;
            } else {
                download_remaining(&self.executor, s, 0)?;
                cpu_rows = true;
            }
        }
        if pending.sampled {
            // Target rows are evaluated with the draft prefix accepted on a
            // copy.
            let mut walk = sampler.clone();
            let executor = &self.executor;
            let verify_logits = &mut s.verify_logits;
            let target = |i: usize| -> Result<SamplingDistribution, String> {
                if i > 0 {
                    walk.accept(chain[i] as TokenId).map_err(|e| e.to_string())?;
                }
                if pending.gpu_verification && !cpu_rows {
                    if let Some(compact) = walk
                        .try_distribution_from_candidates(&candidates[i], MTP_CANDIDATES)
                        .map_err(|e| e.to_string())?
                    {
                        return Ok(compact);
                    }
                    // The candidates cannot decide this row under the
                    // grammar: only its full row comes down.
                    if verify_logits.len() < max_rows {
                        *verify_logits = vec![0.0; max_rows];
                    }
                    let row = &mut verify_logits[i * vocab..(i + 1) * vocab];
                    executor.read_verification_rows(i, row)?;
                    return walk.distribution(row).map_err(|e| e.to_string());
                }
                walk.distribution(&verify_logits[i * vocab..(i + 1) * vocab])
                    .map_err(|e| e.to_string())
            };
            let verified =
                policy::verify_block(vocab, &pending.proposals[..k as usize - 1], sampler, target)?;
            for &token in &chain[1..=verified.accepted] {
                if is_stop(token) {
                    stop_token = Some(token);
                    result.stop = true;
                    break;
                }
                sampler.accept(token as TokenId).map_err(|e| e.to_string())?;
                keep += 1;
            }
            if !result.stop
                && let Some(token) = verified.residual
            {
                let token = token as i32;
                if is_stop(token) {
                    stop_token = Some(token);
                    result.stop = true;
                } else {
                    correction = Some(token);
                }
            }
        }
        while !pending.sampled && keep < k {
            let row = (keep - 1) as usize;
            if pending.gpu_greedy && !cpu_rows {
                let prediction = greedy[row];
                if !prediction.value.is_finite() {
                    return Err("logit distribution contains no finite values".into());
                }
                if !sampler
                    .can_select_argmax(prediction.index as TokenId, true)
                    .map_err(|e| e.to_string())?
                {
                    // Most native tool tokens obey the grammar already. At
                    // the first forbidden argmax the remaining rows download
                    // once for exact masked selection.
                    download_remaining(&self.executor, s, row)?;
                    cpu_rows = true;
                    continue;
                }
                if is_stop(prediction.index) {
                    stop_token = Some(prediction.index);
                    result.stop = true;
                    break;
                }
                if prediction.index != chain[keep as usize] {
                    break;
                }
                sampler.accept(prediction.index as TokenId).map_err(|e| e.to_string())?;
                keep += 1;
                continue;
            }
            let logits = &s.verify_logits[row * vocab..(row + 1) * vocab];
            let decision = policy::verify_draft(logits, chain[keep as usize], sampler, is_stop)?;
            if decision != DraftDecision::Accept {
                result.stop = decision == DraftDecision::Stop;
                if result.stop && sampler.config().logprobs.is_some() {
                    let mut copy = sampler.clone();
                    stop_token = Some(copy.sample(logits).map_err(|e| e.to_string())? as i32);
                }
                break;
            }
            keep += 1;
        }
        if let count @ Some(_) = sampler.config().logprobs {
            let rows = (keep - 1) as usize + usize::from(stop_token.is_some());
            let mut raw = vec![0.0f32; rows * vocab];
            if rows > 0 {
                self.executor.read_verification_rows(0, &mut raw)?;
            }
            for i in 1..keep as usize {
                let row = &raw[(i - 1) * vocab..i * vocab];
                result.logprobs.extend(
                    sampling::collect_logprobs(row, chain[i] as TokenId, count)
                        .map_err(|e| e.to_string())?,
                );
            }
            if let Some(token) = stop_token {
                let at = (keep - 1) as usize * vocab;
                result.terminal_logprobs =
                    sampling::collect_logprobs(&raw[at..at + vocab], token as TokenId, count)
                        .map_err(|e| e.to_string())?;
            }
        }
        self.d2_commit(s, false, pending.base as usize, keep, pending.batch_offset)?;
        let logits =
            if pending.gpu_verification && !cpu_rows { Some(&mut s.logits[..]) } else { None };
        result.stop_token = stop_token;
        let deferred = self.executor.rollback_deferred(&mut s.native, keep, logits)?;
        Self::d2_observe(s, pending, keep, result.stop);
        if !pending.gpu_verification || cpu_rows {
            let at = (keep - 1) as usize * vocab;
            s.logits.copy_from_slice(&s.verify_logits[at..at + vocab]);
        }
        // A drafterless session's base follows its last row, as one-token
        // steps leave it.
        s.hidden_base =
            if s.mtp_enabled() || s.d2.is_some() { pending.base } else { pending.base + keep - 1 };
        s.tokens.extend_from_slice(&chain[..keep as usize]);
        result.tokens = chain[..keep as usize].to_vec();
        s.stats.cycles += 1;
        s.stats.drafted += u64::from(k - 1);
        s.stats.accepted += u64::from(keep - 1);
        s.stats.small_head_cycles += u64::from(pending.draft_subset);
        // Copied proposals trail the MTP drafts. After a fully accepted MTP
        // part the length controller also counts the accepted copies as
        // accepted drafts: a copy that ended drafting early would otherwise
        // make a perfect chain look short. A rejected copy says nothing about
        // the MTP head, so it is not a failure.
        let mtp_drafts = k - 1 - pending.lookup - pending.grammar_draft;
        let mtp_accepted = (keep - 1).min(mtp_drafts);
        s.stats.lookup += u64::from(pending.lookup);
        if pending.lookup != 0 {
            s.stats.lookup_accepted += u64::from(keep - 1 - mtp_accepted);
        }
        if pending.lookup != 0 {
            let lookup = if pending.lookup_view { &mut s.line_view.lookup } else { &mut s.lookup };
            lookup.observe(
                pending.lookup_start,
                pending.lookup as usize,
                (keep - 1 - mtp_accepted) as usize,
            );
            if mtp_accepted == mtp_drafts {
                // the copy was reached
                s.copy_trust = 0.7 * s.copy_trust
                    + 0.3 * (keep - 1 - mtp_accepted) as f32 / pending.lookup as f32;
            }
            if pending.wide && mtp_drafts == 0 {
                let most = self.executor.max_copy_rows().max(max_speculative);
                s.copy_width.observe(k, keep, max_speculative, most);
            }
        }
        if pending.backoff {
            for _ in 0..keep {
                s.draft_length.observe_ar_token();
            }
        }
        let mtp_all = mtp_accepted == mtp_drafts;
        let observed = if mtp_all { keep - 1 } else { mtp_accepted };
        // A target stop ends the request without failing the remaining
        // proposals. Grammar tokens alone say nothing about the MTP head.
        let drafted = if result.stop || mtp_all { observed } else { mtp_drafts };
        if pending.grammar_draft == 0 || mtp_drafts != 0 {
            s.draft_length.observe(
                observed as usize,
                drafted as usize,
                pending.base,
                pending.policy_concurrency,
                pending.sampled_subset_cost,
                pending.planned_greedy,
            );
        }
        // The next call knows the next anchor: catch-up waits until then.
        if s.mtp_enabled() {
            self.executor.mtp_rewind(&mut s.native, pending.base);
            if keep > max_speculative {
                // Snapshots and batched cycles keep at most
                // `max_speculative` trunk rows: the draft block catches up to
                // the last kept row now (K/V only, as for prompt rows), and
                // only that row stays.
                let replay = &chain[1..keep as usize];
                let output = MtpOutput { kv_only: true, ..MtpOutput::default() };
                self.executor.mtp_forward(&mut s.native, replay, 0, output)?;
                self.executor.keep_hidden_row(&mut s.native, keep - 1)?;
                s.hidden_base = pending.base + keep - 1;
            }
        }
        let kept = greedy[keep as usize - 1];
        s.anchor_hint = (pending.gpu_greedy
            && !cpu_rows
            && correction.is_none()
            && (keep as usize) <= greedy_rows
            && kept.value.is_finite())
        .then(|| (kept.index as u32, s.native.mutation_epoch(), s.tokens.len()));
        if let Some(token) = correction {
            // The residual draw becomes the next anchor; resampling p would
            // bias it.
            sampler.defer_sample(token as TokenId).map_err(|e| e.to_string())?;
        }
        Ok(deferred)
    }

    /// Decodes up to `max_tokens` tokens: greedy decoding verifies
    /// deterministic drafts, sampled decoding draws compact proposals with
    /// rejection and residual correction; a one-token budget or a model
    /// without MTP decodes one token (`DecodeStep`). A greedy step prices
    /// its drafts as one of `occupancy` decoding requests, as
    /// [`Model::decode_batch`] does for an unplanned cohort of that width;
    /// a request decoding alone passes 1.
    pub fn decode_step(
        &mut self,
        s: &mut Session,
        max_tokens: usize,
        sampler: &mut SamplerState,
        stop_at_eos: bool,
        occupancy: u32,
    ) -> Result<DecodeResult, String> {
        // Decoding means the wide passes are over: their scratch goes back
        // to the host before this step, as later passes run beside a decoder
        // (`ReleaseWidePasses`).
        self.release_wide_passes();
        if !s.valid {
            return Err("session needs a successful Sync after a failed operation".into());
        }
        s.valid = false;
        let mut pending = PendingDecode::default();
        let mut result = DecodeResult::default();
        self.prepare_decode(
            s,
            max_tokens,
            sampler,
            stop_at_eos,
            &mut pending,
            &mut result,
            false,
            None,
            occupancy,
        )?;
        if pending.chain.is_empty() {
            s.valid = true;
            return Ok(result);
        }
        if pending.lookup != 0 || pending.grammar_draft != 0 {
            self.batch_policy(s).skip_cycle();
        }
        let rows = pending.chain.len() as u32;
        if rows > self.executor.options().max_verify {
            // A wide copy (`prepare_decode`), whose rows verify on the
            // device.
            self.executor.forward_wide(&mut s.native, &pending.chain)?;
            self.executor.select_batch_logits(0, rows, None)?;
        } else {
            let (mode, logits) = if !pending.speculative {
                (ForwardMode::Decode, Some(&mut s.logits[..]))
            } else if pending.gpu_verification {
                (ForwardMode::Verify, None)
            } else {
                (ForwardMode::Verify, Some(&mut s.verify_logits[..]))
            };
            self.executor.forward(&mut s.native, &pending.chain, rows, logits, mode)?;
        }
        // Outside a batch nothing defers: the frontier is in `s.logits`.
        let _ = self.finish_decode(s, sampler, stop_at_eos, &pending, &mut result, None)?;
        s.valid = true;
        Ok(result)
    }
}
