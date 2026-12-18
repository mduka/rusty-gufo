//! Prefill steps and the hand-over to decoding.

use super::*;

impl<R: TextModelRunner> Worker<R> {
    /// One prefill work unit for `work`, which is in no queue meanwhile:
    /// between the layer groups of a split pass, the round decodes
    /// `decoding` and lets finished captures rejoin from `capturing`.
    pub(super) fn step_prefill(
        &mut self,
        work: &mut Work<R>,
        prefill: PrefillWork,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
    ) {
        self.prefill_segment = Instant::now();
        if self.complete_if_stopped(work) {
            return;
        }
        if let Err(failure) = self.try_step_prefill(work, prefill, decoding, capturing) {
            self.fail_unless_stopped(work, failure);
        }
    }

    pub(super) fn try_step_prefill(
        &mut self,
        work: &mut Work<R>,
        prefill: PrefillWork,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
    ) -> Result<()> {
        let decoder_runnable = prefill.beside_decoders;
        let peer_waiting = prefill.peer_waiting;
        work.shared.set_phase(TextRequestPhase::Prefilling);
        let mut max_tokens = prefill.max_tokens;
        let mut layer_groups = prefill.layer_groups;
        // While a GPU grant limits the share, realtime servers get the
        // device between steps. A runner whose profile splits passes keeps
        // the pass the policy chose for a lone prompt (its widest, or the
        // profile's while a session is free) and pauses between its layer
        // groups, which changes no output; one whose passes run unsplit
        // stops after each prompt unit, as for a waiting peer.
        if !decoder_runnable
            && !peer_waiting
            && self.incremental_prefill_supported
            && self.gpu_limited()
        {
            let options = self.policy.options();
            if options.profile.max_layer_groups > 1 {
                let request = PrefillingRequest {
                    remaining_tokens: work.prefill_remaining(),
                    position: work.runner()?.prefill_position(),
                    ..PrefillingRequest::default()
                };
                layer_groups = self.policy.layer_groups(self.publication_estimate.rate(), &request);
            } else {
                max_tokens = Some(
                    max_tokens
                        .map_or(options.unit_tokens, |tokens| tokens.min(options.unit_tokens)),
                );
            }
        }
        let budget = match max_tokens {
            Some(tokens) => tokens,
            None => work.runner()?.prompt_tokens(),
        };
        if (decoder_runnable || self.pool.capacity() > 1) && !self.incremental_prefill_supported {
            work.result.prefill_fallback_reason = "incremental_prefill_unavailable".into();
        }
        let start = Instant::now();
        let rounds_before = self.yield_rounds;
        let yield_ms_before = self.yield_ms;
        let depth = work.runner()?.prefill_position();
        let step = if layer_groups > 1 {
            // Split by the policy: decode rounds between the groups; split
            // only for the GPU share: just its pauses.
            let decode_rounds = prefill.layer_groups > 1;
            let mut between_groups = || {
                if decode_rounds {
                    self.run_yield_round(decoding, capturing);
                } else {
                    self.pause_between_groups();
                }
            };
            work.runner()?.prefill_layered(budget, layer_groups, &mut between_groups)?
        } else {
            work.runner()?.prefill(budget)?
        };
        let rounds = self.yield_rounds - rounds_before;
        work.result.prefill_yield_rounds += rounds;
        if rounds != 0 {
            work.result.max_prefill_layer_groups =
                work.result.max_prefill_layer_groups.max(layer_groups);
        }
        // Decode rounds between layer groups count as the decoders' time,
        // and pauses for the GPU share as nobody's.
        let step_ms = elapsed_ms(start) - (self.yield_ms - yield_ms_before);
        // Only a step that ran alone measures the cost a wait saves.
        if !decoder_runnable && !peer_waiting {
            self.publication_estimate.observe(step.consumed_tokens, step_ms);
        }
        // A pass costs the same beside decoders, whose rounds between its
        // groups are not counted in it.
        self.publication_estimate.observe_context(step.consumed_tokens, depth, step_ms);
        let result = &mut work.result;
        result.prefill_ms += step_ms;
        result.prefill_tokens += step.consumed_tokens;
        work.shared.live_prefill_tokens.store(result.prefill_tokens, Ordering::Relaxed);
        metrics::metrics().prompt_tokens.add(step.consumed_tokens as u64);
        if let Some(slot) = &work.slot_metrics {
            slot.prompt_tokens.add(step.consumed_tokens as u64);
        }
        self.prefilled_tokens += step.consumed_tokens;
        result.prefill_chunks += 1;
        result.max_prefill_chunk_tokens = result.max_prefill_chunk_tokens.max(step.consumed_tokens);
        work.record_session_time();
        self.log_prefill_progress(work, step.consumed_tokens, step_ms);
        work.publish_prompt_progress();
        let result = &mut work.result;
        if decoder_runnable {
            result.active_decode_prefill_chunks += 1;
            self.consecutive_active_prefill_chunks += 1;
            result.max_consecutive_active_prefill_chunks = result
                .max_consecutive_active_prefill_chunks
                .max(self.consecutive_active_prefill_chunks);
        } else {
            self.consecutive_active_prefill_chunks = 0;
        }
        if self.complete_if_stopped(work) {
            return Ok(());
        }
        work.shared.set_phase(if step.decode_ready {
            TextRequestPhase::DecodeReady
        } else {
            TextRequestPhase::Prefilling
        });
        Ok(())
    }

    /// Selects and publishes the next token, leaving it to advance; `None`
    /// when the request finished or waits for its prompt snapshot.
    pub(super) fn prepare_decode(&mut self, work: &mut Work<R>) -> Result<Option<Instant>> {
        loop {
            if self.complete_if_stopped(work) {
                return Ok(None);
            }
            if work.advance_pending {
                if !work.runner()?.prepare_prompt_snapshot() {
                    work.decode_waits_for_capture = true;
                    return Ok(None);
                }
                work.advance_pending = false;
                if self.skip_final_advance && work.result.tokens.len() >= work.token_limit {
                    self.complete_success(work, FinishReason::Length)?;
                    return Ok(None);
                }
                // Snapshot capture and other requests' work are outside this
                // step.
                return Ok(Some(Instant::now()));
            }
            // A multi-token step that then waited for its prompt snapshot
            // may have published a previewed token or stop already
            // (`prepare_first_snapshot`). Its capture holds the state until
            // collected: the selection below needs it back.
            if work.preview_stops && !self.prepare_first_snapshot(work)? {
                return Ok(None);
            }
            if work.capture_held() && !work.runner()?.prepare_prompt_snapshot() {
                work.decode_waits_for_capture = true;
                return Ok(None);
            }
            work.shared.set_phase(TextRequestPhase::Decoding);
            let decode_start = Instant::now();
            let selection = work.runner()?.select_next()?;
            if work.preview_token.is_some_and(|token| token != selection.token) {
                return Err(Error::runtime("first-token preview disagrees with decoding"));
            }
            if selection.stop {
                self.publish_terminal_logprobs(work, selection.logprobs.as_ref())?;
                work.result.decode_ms += elapsed_ms(decode_start);
                self.complete_success(work, FinishReason::Stop)?;
                return Ok(None);
            }
            if !self.publish_decoded_selection(work, &selection) {
                return Ok(None);
            }
            work.result.decode_ms += elapsed_ms(decode_start);
            if work.stop_filter.stopped() {
                self.complete_success(work, FinishReason::StopSequence)?;
                return Ok(None);
            }
            work.advance_pending = true;
        }
    }

    pub(super) fn publish_selection(
        &self,
        work: &mut Work<R>,
        selection: &TextDecodeSelection,
    ) -> bool {
        if selection.piece.len() > work.max_output_bytes - work.generated_output_bytes {
            self.complete_failure(
                work,
                Error::generation(
                    GenerationErrorCode::OutputLimit,
                    "text generation output byte limit exceeded",
                ),
            );
            return false;
        }
        let now = Instant::now();
        match work.previous_token {
            None => {
                work.result.ttft_ms = (now - work.request_start).as_secs_f64() * 1e3;
                metrics::metrics().first_token_seconds.observe(work.result.ttft_ms / 1e3);
            }
            Some(previous) => {
                let inter_token = now - previous;
                metrics::metrics().inter_token_seconds.observe(inter_token.as_secs_f64());
                work.inter_token_total += inter_token;
                work.result.max_inter_token_ms =
                    work.result.max_inter_token_ms.max(inter_token.as_secs_f64() * 1e3);
                work.inter_token_samples += 1;
            }
        }
        work.previous_token = Some(now);
        work.generated_output_bytes += selection.piece.len();
        let logprobs = match self.retain_logprobs(work, selection.logprobs.as_ref()) {
            Ok(logprobs) => logprobs,
            Err(failure) => {
                self.complete_failure(work, failure);
                return false;
            }
        };
        work.result.tokens.push(selection.token);
        if self.incremental_text_is_exact {
            let ends = &mut work.result.piece_ends;
            ends.push(ends.last().copied().unwrap_or(0) + selection.piece.len());
        }
        work.shared.live_generated_tokens.store(work.result.tokens.len(), Ordering::Relaxed);
        metrics::metrics().gen_tokens.add(1);
        if let Some(slot) = &work.slot_metrics {
            slot.generated_tokens.add(1);
        }
        let piece = if work.stop_filter.enabled() {
            work.stop_filter.push(&selection.piece)
        } else {
            selection.piece.clone()
        };
        // Without a stop filter every token is an event, also one without
        // text; a filter publishes only released bytes, and every token
        // with log probabilities.
        if (!piece.is_empty() || !work.stop_filter.enabled() || logprobs.is_some())
            && !work.shared.publish_piece(
                piece.clone(),
                logprobs.and_then(|index| work.result.logprobs.get(index)),
            )
        {
            self.complete_failure(
                work,
                Error::generation(
                    GenerationErrorCode::OutputBackpressure,
                    "text generation buffered output limit exceeded",
                ),
            );
            return false;
        }
        if self.incremental_text_is_exact {
            work.result.text.extend_from_slice(&piece);
        }
        if let Some(sequence) = work.stop_filter.matched_sequence() {
            work.result.stop_sequence = sequence.to_owned();
        }
        !self.complete_if_stopped(work)
    }

    /// Decodes and keeps `values` in the result; the index of the kept
    /// entries (`RetainLogprobs`). Bounded by the token budget, not the text
    /// byte limit: at `top_logprobs` 20 that limit would end a default
    /// request near 600 tokens.
    pub(super) fn retain_logprobs(
        &self,
        work: &mut Work<R>,
        values: Option<&TokenLogprobs>,
    ) -> Result<Option<usize>> {
        let Some(values) = values else {
            return Ok(None);
        };
        let runner = self.pool.runner();
        let mut failure = None;
        let decoded =
            work.logprob_decoder.decode_token(values, |token| match runner.decode(&[token]) {
                Ok(bytes) => bytes,
                Err(error) => {
                    failure.get_or_insert(error);
                    Vec::new()
                }
            });
        if let Some(failure) = failure {
            return Err(failure);
        }
        work.result.logprobs.push(decoded);
        Ok(Some(work.result.logprobs.len() - 1))
    }

    /// Publishes the log probabilities of the stop token that ends `work`
    /// as a piece without text (`PublishTerminalLogprobs`).
    pub(super) fn publish_terminal_logprobs(
        &self,
        work: &mut Work<R>,
        values: Option<&TokenLogprobs>,
    ) -> Result<()> {
        let Some(index) = self.retain_logprobs(work, values)? else {
            return Ok(());
        };
        if !work.shared.publish_piece(Vec::new(), work.result.logprobs.get(index)) {
            return Err(Error::generation(
                GenerationErrorCode::OutputBackpressure,
                "logprobs exceed buffered output limit",
            ));
        }
        Ok(())
    }

    pub(super) fn finish_advanced(&self, work: &mut Work<R>, decode_start: Instant) -> Result<()> {
        work.result.decode_ms += elapsed_ms(decode_start);
        work.record_session_time();
        self.log_decode_progress(work, false);
        if self.complete_if_stopped(work) {
            return Ok(());
        }
        if work.result.tokens.len() >= work.token_limit {
            self.complete_success(work, FinishReason::Length)?;
        }
        Ok(())
    }
}
