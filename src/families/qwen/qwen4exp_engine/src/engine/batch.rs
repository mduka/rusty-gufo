//! Decoding and evaluating several sessions in one batch.

use super::*;

impl Model {
    /// Decodes independent sessions together: shared projections, private
    /// state, proposal distributions and RNG streams. A failed batch step
    /// retries every session it did not touch on its own; a session whose
    /// state was partly changed becomes invalid until its next sync
    /// (`DecodeBatch`).
    pub fn decode_batch(
        &mut self,
        requests: &mut [DecodeRequest<'_>],
    ) -> Vec<Result<DecodeResult, String>> {
        // Decoding means the wide passes are over (`ReleaseWidePasses`).
        if !requests.is_empty() {
            self.release_wide_passes();
        }
        if requests.is_empty() || requests.len() > BATCH_SESSIONS {
            return requests
                .iter()
                .map(|_| Err("batch must contain 1..8 sessions".into()))
                .collect();
        }
        let mut outcomes: Vec<Outcome> = (0..requests.len()).map(|_| Outcome::default()).collect();
        let mut epochs = Vec::with_capacity(requests.len());
        let mut draws = Vec::with_capacity(requests.len());
        let mut lookups = Vec::with_capacity(requests.len());
        let mut active = vec![false; requests.len()];
        // One pass shares the target projections: equivalent adapter
        // selections only.
        let mut first = None;
        for i in 0..requests.len() {
            let same_target =
                first.is_none_or(|f: usize| requests[f].session.same_target(requests[i].session));
            let r = &mut requests[i];
            epochs.push(r.session.native.mutation_epoch());
            draws.push(r.sampler.save_draw_state());
            lookups.push(r.session.lookup.save());
            let valid =
                r.session.valid && r.max_tokens > 0 && !r.session.tokens.is_empty() && same_target;
            if !valid {
                outcomes[i].error = "invalid or non-independent batch request".into();
            } else if r.session.native.check_cancelled() {
                outcomes[i].error = "generation cancelled".into();
            } else {
                active[i] = true;
                first.get_or_insert(i);
            }
        }
        let batch = if active.iter().any(|&a| a) {
            self.decode_batch_active(requests, &active, &mut outcomes)
        } else {
            Ok(())
        };
        let shared = batch.as_ref().err().cloned().unwrap_or_default();
        let mut alone = 0;
        let mut results = Vec::with_capacity(requests.len());
        for (i, r) in requests.iter_mut().enumerate() {
            let outcome = &mut outcomes[i];
            if !outcome.completed && outcome.error.is_empty() {
                if r.session.native.cancelled() {
                    outcome.error = "generation cancelled".into();
                } else if r.session.native.mutation_epoch() == epochs[i] {
                    // A preparation or allocation failure did not touch this
                    // session: decode it alone from the same frontier.
                    r.session.valid = true;
                    r.sampler.restore_draw_state(draws[i]);
                    r.session.lookup.restore(lookups[i]);
                    r.session.think_close = ThinkClose::default();
                    alone += 1;
                    match self.decode_step(r.session, r.max_tokens, r.sampler, r.stop_at_eos, 1) {
                        Ok(result) => {
                            outcome.completed = true;
                            outcome.result = result;
                        }
                        Err(e) => outcome.error = e,
                    }
                } else if shared.is_empty() {
                    outcome.error = "batch execution failed".into();
                } else {
                    outcome.error = shared.clone();
                }
            }
            if outcome.completed {
                r.session.valid = true;
                results.push(Ok(std::mem::take(&mut outcome.result)));
            } else {
                if outcome.error.is_empty() {
                    outcome.error = "batch request failed".into();
                }
                if r.session.native.mutation_epoch() != epochs[i] {
                    r.session.valid = false;
                }
                results.push(Err(std::mem::take(&mut outcome.error)));
            }
        }
        self.note_fallback(&batch, alone);
        results
    }

    /// Records a batch that failed and left `alone` sessions to their own
    /// steps.
    fn note_fallback(&self, batch: &Result<(), String>, alone: usize) {
        if let Err(reason) = batch
            && alone > 0
        {
            self.batch_fallbacks.record(if reason.is_empty() {
                "batch execution failed"
            } else {
                reason
            });
        }
    }

    /// Appends one token to each of several sessions (`EvaluateBatch`), with
    /// the failure handling of [`Model::decode_batch`].
    pub fn evaluate_batch(
        &mut self,
        requests: &mut [AdvanceRequest<'_>],
    ) -> Vec<Result<(), String>> {
        if !requests.is_empty() {
            self.release_wide_passes();
        }
        if requests.is_empty() || requests.len() > BATCH_SESSIONS {
            return requests
                .iter()
                .map(|_| Err("batch must contain 1..8 sessions".into()))
                .collect();
        }
        let vocab = self.vocab_size();
        let mut outcomes: Vec<Outcome> = (0..requests.len()).map(|_| Outcome::default()).collect();
        let mut epochs = Vec::with_capacity(requests.len());
        let mut active = vec![false; requests.len()];
        let mut first = None;
        for i in 0..requests.len() {
            let same_target =
                first.is_none_or(|f: usize| requests[f].session.same_target(requests[i].session));
            let r = &mut requests[i];
            epochs.push(r.session.native.mutation_epoch());
            let valid = r.session.valid
                && r.token >= 0
                && (r.token as u32) < vocab
                && r.session.position() < r.session.context_size()
                && same_target;
            if !valid {
                outcomes[i].error = "invalid or non-independent batch request".into();
            } else if r.session.native.check_cancelled() {
                outcomes[i].error = "generation cancelled".into();
            } else {
                active[i] = true;
                first.get_or_insert(i);
            }
        }
        let batch = if active.iter().any(|&a| a) {
            self.evaluate_batch_active(requests, &active, &mut outcomes)
        } else {
            Ok(())
        };
        let shared = batch.as_ref().err().cloned().unwrap_or_default();
        let mut alone = 0;
        let mut results = Vec::with_capacity(requests.len());
        for (i, r) in requests.iter_mut().enumerate() {
            let outcome = &mut outcomes[i];
            if !outcome.completed && outcome.error.is_empty() {
                if r.session.native.cancelled() {
                    outcome.error = "generation cancelled".into();
                } else if r.session.native.mutation_epoch() == epochs[i] {
                    r.session.valid = true;
                    alone += 1;
                    match self.evaluate(r.session, r.token) {
                        Ok(()) => outcome.completed = true,
                        Err(e) => outcome.error = e,
                    }
                } else if shared.is_empty() {
                    outcome.error = "batch execution failed".into();
                } else {
                    outcome.error = shared.clone();
                }
            }
            if outcome.completed {
                r.session.valid = true;
                results.push(Ok(()));
            } else {
                if outcome.error.is_empty() {
                    outcome.error = "batch request failed".into();
                }
                if r.session.native.mutation_epoch() != epochs[i] {
                    r.session.valid = false;
                }
                results.push(Err(std::mem::take(&mut outcome.error)));
            }
        }
        self.note_fallback(&batch, alone);
        results
    }

    /// The draft block of each MTP session catches up to its next token in
    /// one batch (`DraftCatchUpBatch`); `propose[i]` says a proposal follows
    /// for session i, whose residual is kept (none given: K/V only).
    pub(super) fn draft_catch_up_batch(
        &mut self,
        sessions: &mut [(&mut Session, i32)],
        propose: &[bool],
    ) -> Result<(), String> {
        if !propose.is_empty() && propose.len() != sessions.len() {
            return Err("draft catch-up head count differs from requests".into());
        }
        let mut replays = Vec::with_capacity(sessions.len());
        for (s, token) in sessions.iter() {
            replays.push(if s.mtp_enabled() { self.draft_replay(s, *token)? } else { None });
        }
        let mut items: Vec<MtpBatchItem<'_>> = sessions
            .iter_mut()
            .zip(&replays)
            .enumerate()
            .filter_map(|(i, ((s, _), replay))| {
                replay.as_ref().map(|(tokens, hidden_row)| MtpBatchItem {
                    session: &mut s.native,
                    tokens,
                    hidden_row: *hidden_row,
                    kv_only: propose.get(i).is_none_or(|&p| !p),
                })
            })
            .collect();
        if items.is_empty() {
            return Ok(());
        }
        self.executor.mtp_forward_batch(&mut items)
    }

    /// `DecodeBatchImpl` over the active requests.
    pub(super) fn decode_batch_active(
        &mut self,
        requests: &mut [DecodeRequest<'_>],
        active: &[bool],
        outcomes: &mut [Outcome],
    ) -> Result<(), String> {
        let ids: Vec<usize> = (0..requests.len()).filter(|&i| active[i]).collect();
        if let [only] = ids[..] {
            let r = &mut requests[only];
            match self.decode_step(r.session, r.max_tokens, r.sampler, r.stop_at_eos, 1) {
                Ok(result) => {
                    outcomes[only].completed = true;
                    outcomes[only].result = result;
                }
                Err(e) => outcomes[only].error = e,
            }
            return Ok(());
        }
        let max_speculative = self.executor.options().max_speculative as usize;
        let mut batch_context = 0;
        let batch_drafts = if ids.iter().all(|&i| requests[i].session.mtp_enabled())
            && ids.iter().all(|&i| !requests[i].sampler.config().uses_random_sampling())
        {
            let rows: Vec<BatchRow<'_>> = ids
                .iter()
                .map(|&i| {
                    let r = &requests[i];
                    let cap = r
                        .max_tokens
                        .min((r.session.context_size() - r.session.position()) as usize);
                    batch_context = batch_context.max(r.session.position());
                    BatchRow {
                        acceptance: &r.session.draft_length,
                        budget: cap.min(max_speculative) as u32 - u32::from(cap != 0),
                    }
                })
                .collect();
            Some(self.batch_policy(requests[ids[0]].session).choose(&rows, batch_context))
        } else {
            None
        };
        let cycle_start = std::time::Instant::now();
        let mut pending: Vec<PendingDecode> =
            (0..requests.len()).map(|_| PendingDecode::default()).collect();
        for &i in &ids {
            let r = &mut requests[i];
            let prepared = self.prepare_decode(
                r.session,
                r.max_tokens,
                r.sampler,
                r.stop_at_eos,
                &mut pending[i],
                &mut outcomes[i].result,
                true,
                batch_drafts,
                ids.len() as u32,
            );
            if let Err(e) = prepared {
                outcomes[i].error = e;
                pending[i] = PendingDecode::default();
            }
        }
        {
            let mut catch_up: Vec<(&mut Session, i32)> = requests
                .iter_mut()
                .zip(&pending)
                .filter(|(_, p)| !p.chain.is_empty())
                .map(|(r, p)| (&mut *r.session, p.chain[0]))
                .collect();
            // A proposal follows where the chain still has room for drafts.
            let propose: Vec<bool> = pending
                .iter()
                .filter(|p| !p.chain.is_empty())
                .map(|p| p.speculative && p.chain.len() < p.width)
                .collect();
            self.draft_catch_up_batch(&mut catch_up, &propose)?;
        }
        self.d2_propose_batch(requests, &mut pending)?;
        // Each round shares the predictor's projections across the ready
        // sessions.
        loop {
            let mut heads: Vec<MtpHeadItem<'_>> = requests
                .iter_mut()
                .zip(pending.iter_mut())
                .filter(|(r, p)| {
                    !r.session.native.cancelled() && p.speculative && p.chain.len() < p.width
                })
                .map(|(r, p)| {
                    let output = if p.sampled {
                        MtpOutput {
                            token: None,
                            confidence: None,
                            candidates: Some(&mut p.candidates),
                            kv_only: false,
                            draft_subset: p.draft_subset,
                        }
                    } else {
                        MtpOutput {
                            token: Some(&mut p.draft),
                            confidence: Some(&mut p.draft_confidence),
                            candidates: None,
                            kv_only: false,
                            draft_subset: p.draft_subset,
                        }
                    };
                    MtpHeadItem { session: &mut r.session.native, output }
                })
                .collect();
            if heads.is_empty() {
                break;
            }
            self.executor.mtp_heads(&mut heads)?;
            drop(heads);
            let mut drafts = [0i32; BATCH_SESSIONS];
            let mut body = [false; BATCH_SESSIONS];
            for (i, r) in requests.iter().enumerate() {
                let p = &mut pending[i];
                if r.session.native.cancelled() || !p.speculative || p.chain.len() >= p.width {
                    continue;
                }
                // A greedy draft the grammar refuses: its forced tokens
                // replace it, or the chain ends.
                if !p.sampled
                    && r.sampler.has_constraint()
                    && super::decode::grammar_refuses_draft(r.sampler, &p.chain, p.draft)?
                {
                    if !self.append_grammar_draft(r.session, p, r.sampler, r.stop_at_eos, 1)? {
                        p.width = p.chain.len();
                        p.speculative = p.chain.len() > 1;
                    }
                    continue;
                }
                p.append_draft()?;
                if r.stop_at_eos && p.chain.last().is_some_and(|&t| self.is_stop_token(t)) {
                    p.width = p.chain.len();
                    continue;
                }
                if self.append_lookup(r.session, p, r.stop_at_eos, 1, false, false) {
                    continue;
                }
                if p.gate_stops() {
                    if batch_drafts.is_some()
                        && !p.sampled
                        && p.draft_confidence < policy::BATCH_DROP_PROBABILITY
                    {
                        // Without proposals left the anchor decodes as an
                        // ordinary step; the catch-up already wrote its
                        // predictor row.
                        p.chain.pop();
                        p.speculative = p.chain.len() > 1;
                    }
                    if r.sampler.has_constraint() {
                        self.append_grammar_draft(r.session, p, r.sampler, r.stop_at_eos, 1)?;
                    }
                    p.width = p.chain.len();
                    continue;
                }
                if p.chain.len() < p.width {
                    drafts[i] = p.draft;
                    body[i] = true;
                }
            }
            let mut bodies: Vec<MtpBatchItem<'_>> = requests
                .iter_mut()
                .zip(drafts.iter())
                .enumerate()
                .filter(|(i, _)| body[*i])
                .map(|(_, (r, draft))| MtpBatchItem {
                    session: &mut r.session.native,
                    tokens: std::slice::from_ref(draft),
                    hidden_row: -1,
                    kv_only: false,
                })
                .collect();
            if !bodies.is_empty() {
                self.executor.mtp_forward_batch(&mut bodies)?;
            }
        }
        // In an all-greedy cohort full copies may widen verification beyond
        // the planned shape and delay peers producing new text: rows keep
        // their full width when every active row copies; in a mixed cohort
        // copies are bounded to half the verifier, or the planned width if
        // larger. Only copied suffixes are trimmed; sampled proposal and RNG
        // streams stay fixed.
        if let Some(drafts) = batch_drafts
            && pending.iter().any(|p| !p.chain.is_empty() && p.lookup == 0)
        {
            for p in pending.iter_mut().filter(|p| p.lookup != 0) {
                let cap = (1 + drafts as usize).max(p.lookup_cap.div_ceil(2));
                if p.chain.len() > cap {
                    p.lookup -= (p.chain.len() - cap) as u32;
                    p.chain.truncate(cap);
                    p.width = cap;
                }
            }
        }
        let included: Vec<bool> = requests
            .iter()
            .zip(&pending)
            .map(|(r, p)| !r.session.native.cancelled() && !p.chain.is_empty())
            .collect();
        {
            let mut items: Vec<BatchItem<'_>> = requests
                .iter_mut()
                .zip(&pending)
                .zip(&included)
                .filter(|(_, inc)| **inc)
                .map(|((r, p), _)| BatchItem {
                    session: &mut r.session.native,
                    tokens: &p.chain,
                    speculative: p.speculative,
                })
                .collect();
            if !items.is_empty() {
                self.executor.forward_batch(&mut items)?;
            }
        }
        // Greedy verification of every chain in one launch and one download,
        // in place of one `greedy_mtp_predictions` call (and
        // synchronisation) per session. Only chains on its unpenalized
        // route of at most seven drafts take it (Gufo #2018).
        let max_logit_rows = self.executor.options().max_logit_rows as usize;
        let batch_greedy = |p: &PendingDecode, sampler: &SamplerState| {
            p.speculative
                && p.gpu_greedy
                && p.chain.len() >= 2
                && p.chain.len() - 1 <= max_logit_rows.min(7)
                && !sampler.config().penalties_enabled()
        };
        let mut predictions = Vec::new();
        {
            let rows: usize = pending
                .iter()
                .zip(&included)
                .filter(|(_, inc)| **inc)
                .map(|(p, _)| p.chain.len())
                .sum();
            let any = requests.iter().zip(&pending).any(|(r, p)| batch_greedy(p, r.sampler));
            // A cohort cancelled since its forward has no rows to verify.
            if any && rows != 0 && rows <= crate::mtp::ARGMAX_PARTS {
                predictions = vec![ArgmaxCandidate::default(); rows];
                self.executor.batch_greedy_predictions(&mut predictions)?;
            }
        }
        // Frontier and one-row logits come down with one synchronisation
        // after the loop; `finish_decode` does not read them.
        self.executor.begin_deferred_rows();
        let mut deferred: Vec<Option<DeferredRow>> = vec![None; requests.len()];
        let mut offset = 0u32;
        for (i, r) in requests.iter_mut().enumerate() {
            let p = &mut pending[i];
            let row_offset = offset;
            p.batch_offset = row_offset;
            let p = &*p;
            if included[i] {
                offset += p.chain.len() as u32;
            }
            let outcome = &mut outcomes[i];
            if !active[i] || !outcome.error.is_empty() {
                continue;
            }
            if r.session.native.cancelled() {
                outcome.error = "generation cancelled".into();
                continue;
            }
            if p.chain.is_empty() {
                outcome.completed = true;
                continue;
            }
            let s = &mut *r.session;
            let rows = p.chain.len() as u32;
            let selected = if !p.speculative && rows == 1 {
                self.executor.select_batch_row(row_offset, &mut s.logits[..])
            } else {
                let logits = if !p.speculative {
                    Some(&mut s.logits[..])
                } else if p.gpu_verification {
                    None
                } else {
                    Some(&mut s.verify_logits[..])
                };
                self.executor.select_batch_logits(row_offset, rows, logits).map(|()| None)
            };
            let chain_predictions = (!predictions.is_empty() && batch_greedy(p, r.sampler))
                .then(|| &predictions[row_offset as usize..(row_offset + rows) as usize]);
            let finished = selected.and_then(|row| {
                deferred[i] = row;
                self.finish_decode(
                    s,
                    r.sampler,
                    r.stop_at_eos,
                    p,
                    &mut outcome.result,
                    chain_predictions,
                )
            });
            match finished {
                Ok(row) => {
                    deferred[i] = deferred[i].or(row);
                    outcome.completed = true;
                }
                Err(e) => outcome.error = e,
            }
        }
        let flushed = self.executor.flush_deferred_rows(|row, values| {
            if let Some(i) = deferred.iter().position(|&d| d == Some(row)) {
                requests[i].session.logits[..values.len()].copy_from_slice(values);
            }
        });
        if let Err(e) = flushed {
            for outcome in outcomes.iter_mut().filter(|o| o.completed) {
                outcome.completed = false;
                outcome.error = e.clone();
            }
        }
        let used_lookup = pending.iter().any(|p| p.lookup != 0);
        if used_lookup {
            self.batch_policy(requests[ids[0]].session).skip_cycle();
        }
        if let Some(drafts) = batch_drafts
            && !used_lookup
            && included.iter().filter(|&&inc| inc).count() == ids.len()
            && ids.iter().all(|&i| outcomes[i].completed)
        {
            let ms = cycle_start.elapsed().as_secs_f32() * 1000.0;
            self.batch_policy(requests[ids[0]].session).observe(
                ids.len(),
                batch_context,
                drafts,
                ms,
            );
        }
        Ok(())
    }

    /// `EvaluateBatchImpl` over the active requests.
    pub(super) fn evaluate_batch_active(
        &mut self,
        requests: &mut [AdvanceRequest<'_>],
        active: &[bool],
        outcomes: &mut [Outcome],
    ) -> Result<(), String> {
        let ids: Vec<usize> = (0..requests.len()).filter(|&i| active[i]).collect();
        if let [only] = ids[..] {
            let r = &mut requests[only];
            match self.evaluate(r.session, r.token) {
                Ok(()) => outcomes[only].completed = true,
                Err(e) => outcomes[only].error = e,
            }
            return Ok(());
        }
        {
            let mut catch_up: Vec<(&mut Session, i32)> = requests
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| active[*i])
                .map(|(_, r)| (&mut *r.session, r.token))
                .collect();
            self.draft_catch_up_batch(&mut catch_up, &[])?;
        }
        let tokens: Vec<i32> = requests.iter().map(|r| r.token).collect();
        {
            let mut items: Vec<BatchItem<'_>> = requests
                .iter_mut()
                .zip(&tokens)
                .enumerate()
                .filter(|(i, _)| active[*i])
                .map(|(_, (r, token))| BatchItem {
                    session: &mut r.session.native,
                    tokens: std::slice::from_ref(token),
                    speculative: false,
                })
                .collect();
            self.executor.forward_batch(&mut items)?;
        }
        for (row, &i) in ids.iter().enumerate() {
            let r = &mut requests[i];
            let outcome = &mut outcomes[i];
            if r.session.native.cancelled() {
                outcome.error = "generation cancelled".into();
                continue;
            }
            let s = &mut *r.session;
            let selected = self
                .executor
                .select_batch_logits(row as u32, 1, Some(&mut s.logits[..]))
                .and_then(|()| self.d2_commit(s, false, s.tokens.len(), 1, row as u32));
            match selected {
                Ok(()) => {
                    s.hidden_base = s.tokens.len() as u32;
                    s.tokens.push(r.token);
                    outcome.completed = true;
                }
                Err(e) => outcome.error = e,
            }
        }
        Ok(())
    }
}

/// Separate attention projections in the MTP block draft their sessions in
/// one batch, as `MtpForwardBatch` does: each session's tokens, RNG,
/// acceptance and logits equal those of its own steps priced at the cohort
/// width, and the batched catch-up runs. It refused them, so every batch
/// fell back to one session at a time with the same tokens. Flash-Next's
/// shared Q8_0 drafter, whose stacked rows stand in for a drafter file whose
/// Q/K/V are not all Q8_0 (`GUFO_FLASH_NEXT_MODEL`,
/// `GUFO_FLASH_NEXT_MTP_MODEL`):
/// cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib separate_mtp_projections
/// Qwen4-35B-A3B's own MTP block (Gufo #1614), whose Q5_K attention
/// projections upload as one Q8_0 stack since Gufo #1712 and draft through
/// the fused projection (`GUFO_QWEN4_MODEL`):
/// cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib own_mtp_block
#[cfg(all(test, feature = "gpu"))]
#[allow(clippy::unwrap_used)]
mod batched_drafts {
    use gufo_core::sampling::SamplingConfig;

    use super::*;
    use crate::device::Block;
    use crate::test_models::{FLASH_NEXT, QWEN4, TestModel};

    const WIDTH: usize = 3;

    mod separate_mtp_projections {
        use super::*;

        /// Splits the MTP block's stacked [q|gate ; k ; v] projection into
        /// three matrices sharing its rows.
        fn separate_mtp_projections(model: &mut Model) {
            let c = model.executor.config().clone();
            let (q_rows, kv_rows) = (2 * c.attention_q_dim(), c.attention_kv_dim());
            let device = Arc::get_mut(&mut model.executor.core.model)
                .expect("the executor alone holds the device model");
            let Some(Block::Attention(a)) = device.mtp.as_mut().map(|l| &mut l.block) else {
                panic!("no MTP attention block loaded");
            };
            let qkv = a.qkv.take().expect("the shared drafter stacks its projections");
            assert_eq!(qkv.rows, q_rows + 2 * kv_rows);
            a.q = qkv.first_rows(q_rows);
            a.k = qkv.last_rows(2 * kv_rows).and_then(|kv| kv.first_rows(kv_rows));
            a.v = qkv.last_rows(kv_rows);
            assert!(a.q.is_some() && a.k.is_some() && a.v.is_some());
        }

        #[test]
        fn sessions_draft_together_through_separate_mtp_projections() {
            let _serial =
                crate::MODEL_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut model = Model::load(
                &FLASH_NEXT.trunk_path(),
                ModelOptions {
                    mtp_model_path: Some(TestModel::path_of("GUFO_FLASH_NEXT_MTP_MODEL")),
                    max_draft_tokens: 7,
                    decode_concurrency: WIDTH as u32,
                    ..FLASH_NEXT.options()
                },
            )
            .unwrap();
            separate_mtp_projections(&mut model);
            sessions_draft_together(&mut model);
        }
    }

    mod own_mtp_block {
        use super::*;

        #[test]
        fn sessions_draft_together_through_the_model_files_mtp_block() {
            let _serial =
                crate::MODEL_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let path = QWEN4.trunk_path();
            let mut model = Model::load(
                &path,
                ModelOptions {
                    mtp_model_path: Some(path.clone()),
                    max_draft_tokens: 7,
                    decode_concurrency: WIDTH as u32,
                    ..QWEN4.options()
                },
            )
            .unwrap();
            let stacked = model
                .executor
                .core
                .model
                .mtp
                .as_ref()
                .is_some_and(|l| matches!(&l.block, Block::Attention(a) if a.qkv.is_some()));
            assert!(stacked, "the model file's MTP block stacks its attention projections");
            sessions_draft_together(&mut model);
        }
    }

    fn argmax(logits: &[f32]) -> i32 {
        let mut best = 0;
        for (i, &value) in logits.iter().enumerate() {
            if value > logits[best] {
                best = i;
            }
        }
        best as i32
    }

    fn exact(expected: &[f32], actual: &[f32], what: &str) {
        assert!(
            expected.len() == actual.len()
                && expected.iter().zip(actual).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{what}"
        );
    }

    /// The check on a loaded `model`'s MTP block.
    fn sessions_draft_together(model: &mut Model) {
        let (mut serial, mut batched) = (Vec::new(), Vec::new());
        let (mut serial_samplers, mut batch_samplers) = (Vec::new(), Vec::new());
        for i in 0..WIDTH {
            let prompt =
                model.tokenize(&format!("Batch request {i}: Continue red, blue, blue, red,"));
            let mut s = model.create_session(SessionMode::Speculative, 4096).unwrap();
            let mut b = model.create_session(SessionMode::Speculative, 4096).unwrap();
            model.sync(&mut s, &prompt).unwrap();
            let snapshot = model.save_snapshot(&mut s).unwrap();
            model.restore_snapshot(&mut b, &snapshot).unwrap();
            // The serving A/B's sampling (T = 0.8, seeded) beside a greedy
            // member.
            let config = SamplingConfig {
                temperature: if i == 0 { 0.0 } else { 0.8 },
                seed: 42 + i as i64,
                ..SamplingConfig::default()
            };
            let history: Vec<TokenId> = prompt.iter().map(|&t| t as TokenId).collect();
            serial_samplers.push(SamplerState::new(config.clone(), &history).unwrap());
            batch_samplers.push(SamplerState::new(config, &history).unwrap());
            serial.push(s);
            batched.push(b);
        }
        for cycle in 0..4usize {
            // Ragged budgets: the cohort's catch-up and verification rows
            // exceed one eight-row tile.
            let budgets: Vec<usize> = (0..WIDTH).map(|i| 2 + (i * 3 + cycle * 5) % 7).collect();
            let mut expected = Vec::new();
            for i in 0..WIDTH {
                let step = model.decode_step(
                    &mut serial[i],
                    budgets[i],
                    &mut serial_samplers[i],
                    false,
                    WIDTH as u32,
                );
                expected.push(step.unwrap());
            }
            let mut requests: Vec<DecodeRequest<'_>> = batched
                .iter_mut()
                .zip(batch_samplers.iter_mut())
                .zip(&budgets)
                .map(|((session, sampler), &max_tokens)| DecodeRequest {
                    session,
                    max_tokens,
                    sampler,
                    stop_at_eos: false,
                })
                .collect();
            let results = model.decode_batch(&mut requests);
            drop(requests);
            for (i, result) in results.into_iter().enumerate() {
                assert!(
                    expected[i] == result.unwrap()
                        && serial[i].statistics() == batched[i].statistics()
                        && serial_samplers[i].rng_state() == batch_samplers[i].rng_state()
                        && serial[i].tokens() == batched[i].tokens(),
                    "batched decode tokens, RNG or acceptance differ in cycle {cycle} row {i}"
                );
                exact(
                    serial[i].logits(),
                    batched[i].logits(),
                    &format!("batched MTP frontier differs in cycle {cycle} row {i}"),
                );
            }
        }
        assert!(batched.iter().any(|s| s.statistics().drafted > 0), "the cohort never drafted");
        assert_eq!(
            model.batch_fallback_log().snapshot(),
            gufo_core::text::BatchFallbacks::default(),
            "a batch fell back to one session at a time"
        );
        // The batched catch-up itself, as before an evaluated token: every
        // draft block reaches its session's tokens.
        let behind = batched
            .iter()
            .filter(|s| (model.executor.mtp_position(&s.native) as usize) < s.tokens.len())
            .count();
        assert!(behind > 1, "the catch-up would not batch");
        let anchors: Vec<i32> = batched.iter().map(|s| argmax(&s.logits)).collect();
        let mut catch_up: Vec<(&mut Session, i32)> = batched.iter_mut().zip(anchors).collect();
        model.draft_catch_up_batch(&mut catch_up, &[]).unwrap();
        drop(catch_up);
        for s in &batched {
            assert_eq!(model.executor.mtp_position(&s.native) as usize, s.tokens.len());
        }
    }
}
