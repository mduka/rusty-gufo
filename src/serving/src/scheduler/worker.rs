//! The worker thread: its loop, progress logs, the queue and how requests
//! complete.

use super::*;

/// The scheduler thread.
pub(super) struct Worker<R: TextModelRunner> {
    pub(super) shared: Arc<SchedulerShared<R>>,
    pub(super) pool: Arc<TextRunnerPool<R>>,
    /// Picks every work unit (`sched::Policy`).
    pub(super) policy: Policy,
    pub(super) incremental_prefill_supported: bool,
    /// Completes a capped reply without executing its final token
    /// (`skip_final_advance`).
    pub(super) skip_final_advance: bool,
    pub(super) incremental_text_is_exact: bool,
    pub(super) multi_token_decode: bool,
    /// Greedy constrained requests decoding alone take multi-token steps
    /// without `multi_token_decode` (Gufo #1855).
    pub(super) constrained_multi_token_decode: bool,
    pub(super) batched_multi_token_decode: bool,
    pub(super) batched_multi_token_decode_max_width: usize,
    pub(super) log_progress: bool,
    pub(super) device_probe_interval: Duration,
    pub(super) idle_interval: Duration,
    pub(super) consecutive_active_prefill_chunks: usize,
    /// Prompt tokens prefilled since startup; prompts age by others' share.
    pub(super) prefilled_tokens: usize,
    /// The cost of recent prefill steps that ran alone.
    pub(super) publication_estimate: PublicationWaitEstimate,
    /// The queues as the policy sees them, reused by every decision.
    pub(super) prefilling_view: Vec<PrefillingRequest>,
    pub(super) decoding_view: Vec<DecodingRequest>,
    /// Decode rounds run between layer groups, or beside restore copies,
    /// since startup.
    pub(super) yield_rounds: usize,
    /// Time spent between layer groups (rounds and GPU-share pauses), which
    /// the prompt's pass excludes.
    pub(super) yield_ms: f64,
    /// Since when the current prefill step has used the GPU without a
    /// pause: its start, or the end of its last decode round.
    pub(super) prefill_segment: Instant,
    /// The arbiter's GPU grant; `None` without `--arbiter`.
    pub(super) gpu_share: Option<Arc<GpuShare>>,
    /// A restore longer than this copies beside running decoders
    /// ([`TextSchedulerPolicy::restore_beside_decoders_after`]).
    pub(super) restore_beside_decoders_after: Duration,
    pub(super) restore_beside_rounds: f64,
    /// The last decode unit's time and batch size.
    pub(super) last_decode_unit: (Duration, usize),
    /// The requests resident when the device was lost, kept with their
    /// states, snapshots and workers until process exit: resetting, freeing
    /// or joining on the dead context can block or crash first.
    pub(super) retained: RefCell<Vec<PoolRequest<R>>>,
    /// Each session's `/metrics` series (`slot_metrics`).
    pub(super) slot_metrics: Vec<SlotMetrics>,
    /// Adapted requests that may run now, in `prefilling` or `decoding`
    /// (`active_lora_residents`, Gufo #1536): while any is, decode work is
    /// grouped by selection. Captures and paused rows rejoin when their
    /// executor can take another turn.
    pub(super) active_lora_residents: Cell<usize>,
    /// The front rows of `decoding` that have not stepped in the current
    /// grouped round (`ordinary_remaining`); zero starts a new round.
    pub(super) ordinary_remaining: Cell<usize>,
}

/// Decoded tokens between two progress lines.
/// The longest single sleep of a pause for a GPU grant.
pub(super) const GPU_YIELD_SLICE: Duration = Duration::from_millis(5);

pub(super) const DECODE_PROGRESS_INTERVAL: usize = 50;

pub(super) fn tokens_per_second(tokens: usize, elapsed_ms: f64) -> f64 {
    if elapsed_ms > 0.0 { tokens as f64 * 1000.0 / elapsed_ms } else { 0.0 }
}

pub(super) fn check_preview_result<R: TextModelRunner>(
    work: &Work<R>,
    step: &TextDecodeStep,
) -> Result<()> {
    if let Some(preview) = work.preview_token
        && step.selections.first().is_none_or(|s| s.token != preview)
    {
        return Err(Error::runtime("first-token preview disagrees with decoding"));
    }
    Ok(())
}

/// A decoder as the policy sees it.
pub(super) fn decoding_request<R: TextModelRunner>(work: &Work<R>) -> DecodingRequest {
    DecodingRequest { due: work.decode_due, started: !work.result.tokens.is_empty() }
}

/// The next due decoder (rotating the others to the back), or the front.
pub(super) fn pop_decoder<R: TextModelRunner>(
    decoding: &mut VecDeque<Box<Work<R>>>,
    require_due: bool,
) -> Option<Box<Work<R>>> {
    for _ in 0..decoding.len() {
        let work = decoding.pop_front()?;
        if !require_due || work.decode_due {
            return Some(work);
        }
        decoding.push_back(work);
    }
    decoding.pop_front()
}

impl<R: TextModelRunner> Worker<R> {
    pub(super) fn stop_requested(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire)
    }

    /// `--log-progress`: one line per prefill chunk.
    pub(super) fn log_prefill_progress(&self, work: &Work<R>, chunk_tokens: usize, chunk_ms: f64) {
        if !self.log_progress || !logging::enabled(LogLevel::Info) {
            return;
        }
        let result = &work.result;
        let total = result.prompt_tokens - result.cached_prompt_tokens.min(result.prompt_tokens);
        let processed = result.prefill_tokens.min(total);
        let percentage = if total > 0 { processed as f64 * 100.0 / total as f64 } else { 100.0 };
        logging::info(
            "progress",
            &format!(
                "request={} phase=prefill tokens={processed}/{total} percentage={percentage:.1} \
                 chunk_tps={:.1} avg_tps={:.1}",
                work.shared.id,
                tokens_per_second(chunk_tokens, chunk_ms),
                tokens_per_second(result.prefill_tokens, result.prefill_ms)
            ),
        );
    }

    /// `--log-progress`: a line at every 50-token boundary and, when
    /// `last`, for the remainder.
    pub(super) fn log_decode_progress(&self, work: &mut Work<R>, last: bool) {
        if !self.log_progress || !logging::enabled(LogLevel::Info) {
            return;
        }
        let generated = work.result.tokens.len();
        let logged = work.last_decode_progress_tokens;
        if generated == 0
            || generated == logged
            || (!last && generated / DECODE_PROGRESS_INTERVAL == logged / DECODE_PROGRESS_INTERVAL)
        {
            return;
        }
        let result = &work.result;
        let percentage = if work.token_limit > 0 {
            generated as f64 * 100.0 / work.token_limit as f64
        } else {
            100.0
        };
        let mut line = format!(
            "request={} phase=decode tokens={generated}/{} percentage={percentage:.1} \
             chunk_tps={:.1} avg_tps={:.1}",
            work.shared.id,
            work.token_limit,
            tokens_per_second(generated - logged, result.decode_ms - work.last_decode_progress_ms),
            tokens_per_second(generated, result.decode_ms)
        );
        if result.draft_tokens > 0 {
            let _ = write!(
                line,
                " draft_accepted={} draft_proposed={} acceptance_percentage={:.1}",
                result.draft_accepted_tokens,
                result.draft_tokens,
                result.draft_accepted_tokens as f64 * 100.0 / result.draft_tokens as f64
            );
        }
        logging::info("progress", &line);
        work.last_decode_progress_tokens = generated;
        work.last_decode_progress_ms = result.decode_ms;
    }

    /// Requests still queued for admission.
    pub(super) fn queued_count(&self) -> usize {
        self.shared.queue().count
    }

    /// Admits the next queued request into a session.
    pub(super) fn pop_queued(&self) -> Option<Box<Work<R>>> {
        let mut queue = self.shared.queue();
        let mut client = queue.clients.pop_front()?;
        let mut work = client.requests.pop_front();
        if let Some(work) = work.as_mut() {
            // Admission reserves a session before potentially slow cache
            // preparation: publish the transfer before the deferred count
            // drops. Admit holds fewer than capacity requests here, so a
            // session is free.
            work.counted_processing = true;
            metrics::metrics().requests_processing.add(1);
            let count = queue.count - 1;
            queue.set_count(count);
            let mut sessions = lock(&self.shared.sessions);
            if let Some(free) = sessions.iter().position(Option::is_none) {
                sessions[free] = Some(work.shared.clone());
                work.session = Some(free);
                work.slot_metrics = self.slot_metrics.get(free).cloned();
            }
        }
        if !client.requests.is_empty() {
            queue.clients.push_back(client);
        }
        work
    }

    pub(super) fn remove_queued(&self, id: u64) -> Option<Box<Work<R>>> {
        let mut queue = self.shared.queue();
        for index in 0..queue.clients.len() {
            let client = &mut queue.clients[index];
            let Some(position) = client.requests.iter().position(|w| w.shared.id == id) else {
                continue;
            };
            let work = client.requests.remove(position);
            let emptied = client.requests.is_empty();
            let count = queue.count - 1;
            queue.set_count(count);
            if emptied {
                queue.clients.remove(index);
            }
            return work;
        }
        None
    }

    pub(super) fn queued_snapshot(&self) -> Vec<Arc<RequestShared>> {
        let queue = self.shared.queue();
        queue.clients.iter().flat_map(|c| c.requests.iter().map(|w| w.shared.clone())).collect()
    }

    pub(super) fn finalize_result(
        &self,
        work: &mut Work<R>,
        finish_reason: FinishReason,
    ) -> Result<()> {
        let result = &mut work.result;
        result.completion_tokens = result.tokens.len();
        result.finish_reason = finish_reason;
        if work.inter_token_samples > 0 {
            result.mean_inter_token_ms =
                work.inter_token_total.as_secs_f64() * 1e3 / work.inter_token_samples as f64;
        }
        if !self.incremental_text_is_exact {
            result.text = self.pool.runner().decode(&result.tokens)?;
        }
        Ok(())
    }

    /// Counts an adapted request that may run again (`EnterRunnable`).
    pub(super) fn enter_runnable(&self, work: &mut Work<R>) {
        if work.lora.active() {
            work.counted_active_lora = true;
            self.active_lora_residents.set(self.active_lora_residents.get() + 1);
        }
    }

    /// Stops counting a request that leaves the runnable queues, for a
    /// capture, a pause or its end (`LeaveRunnable`); the last one ends the
    /// grouped round.
    pub(super) fn leave_runnable(&self, work: &mut Work<R>) {
        if !std::mem::take(&mut work.counted_active_lora) {
            return;
        }
        let residents = self.active_lora_residents.get() - 1;
        self.active_lora_residents.set(residents);
        if residents == 0 {
            self.ordinary_remaining.set(0);
        }
    }

    pub(super) fn complete_cancelled(&self, work: &mut Work<R>) {
        self.leave_runnable(work);
        if let Some(request) = work.runner_request.as_mut().filter(|r| r.is_active()) {
            let retained = request.cancel();
            work.result.component_cache = retained.component_cache;
            work.result.cache_snapshot_bytes = retained.snapshot_bytes;
            work.result.cache_snapshot_ms = retained.snapshot_ms;
            work.result.cache_disk_queued_bytes = retained.disk_queued_bytes;
            work.result.cache_disk_enqueue_ms = retained.disk_enqueue_ms;
        }
        work.result.cancelled = true;
        match self.finalize_result(work, FinishReason::Cancelled) {
            Ok(()) => {
                self.log_decode_progress(work, true);
                work.record_session_time();
                metrics::record_request_metrics(&work.result);
                work.publish_terminal(None, true);
            }
            Err(error) => work.publish_terminal(Some(error), true),
        }
    }

    pub(super) fn device_lost(&self) -> bool {
        self.shared.device_lost.load(Ordering::Acquire)
    }

    /// A GPU reset leaves this process's context unusable for good, and every
    /// later work unit then fails with a raw driver message. After a model
    /// failure, on this thread between work units, a bounded probe tells the
    /// two apart.
    pub(super) fn classify_failure(&self, failure: Error) -> Error {
        if self.device_lost() {
            return device_lost_error();
        }
        if failure.generation_code().is_some() {
            return failure;
        }
        let deadline = Instant::now() + DEVICE_PROBE_TIMEOUT;
        loop {
            match self.pool.runner().poll_device() {
                DeviceStatus::Usable => return failure,
                DeviceStatus::Lost => break,
                // Possibly queued behind long kernels: counts as usable.
                DeviceStatus::Pending if Instant::now() >= deadline => {
                    logging::warn(
                        "scheduler",
                        &format!(
                            "event=device_probe_timeout timeout_s={}",
                            DEVICE_PROBE_TIMEOUT.as_secs()
                        ),
                    );
                    return failure;
                }
                DeviceStatus::Pending => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        self.mark_device_lost(failure.message());
        device_lost_error()
    }

    pub(super) fn mark_device_lost(&self, reason: &str) {
        self.shared.mark_device_lost(reason);
    }

    pub(super) fn advance_progress(&self) {
        self.shared.progress.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn complete_failure(&self, work: &mut Work<R>, failure: Error) {
        let failure = self.classify_failure(failure);
        self.complete_classified_failure(work, failure);
    }

    pub(super) fn complete_classified_failure(&self, work: &mut Work<R>, failure: Error) {
        self.leave_runnable(work);
        if work.is_terminal() {
            return;
        }
        if self.device_lost() {
            if let Some(request) = work.runner_request.take() {
                self.retained.borrow_mut().push(request);
            }
        } else if let Some(request) = work.runner_request.as_mut() {
            request.invalidate();
        }
        work.result.completion_tokens = work.result.tokens.len();
        self.log_decode_progress(work, true);
        work.record_session_time();
        work.publish_terminal(Some(failure), true);
    }

    pub(super) fn complete_deadline(&self, work: &mut Work<R>) {
        self.complete_failure(
            work,
            Error::generation(
                GenerationErrorCode::DeadlineExceeded,
                "text generation request deadline exceeded",
            ),
        );
    }

    pub(super) fn complete_if_stopped(&self, work: &mut Work<R>) -> bool {
        if work.is_terminal() {
            return true;
        }
        if self.device_lost() {
            self.complete_classified_failure(work, device_lost_error());
            return true;
        }
        if work.shared.deadline_exceeded() {
            self.complete_deadline(work);
            return true;
        }
        if work.shared.cancellation_requested() {
            self.complete_cancelled(work);
            return true;
        }
        false
    }

    /// Generation ended before a token showed what the runner's held-back
    /// text is ([`TextModelRunner::held_text`]): it is the reply's last
    /// text, after the last token's piece, through the stop-sequence filter
    /// and within the output byte limit (`PublishHeldText`, Gufo #1451).
    fn publish_held_text(
        &self,
        work: &mut Work<R>,
        finish_reason: &mut FinishReason,
    ) -> Result<()> {
        let held = match &work.runner_request {
            Some(request) => request.held_text()?,
            None => Vec::new(),
        };
        if held.is_empty() {
            return Ok(());
        }
        if held.len() > work.max_output_bytes - work.generated_output_bytes {
            return Err(Error::generation(
                GenerationErrorCode::OutputLimit,
                "text generation output byte limit exceeded",
            ));
        }
        work.generated_output_bytes += held.len();
        if self.incremental_text_is_exact
            && let Some(end) = work.result.piece_ends.last_mut()
        {
            *end += held.len();
        }
        let piece = if work.stop_filter.enabled() { work.stop_filter.push(&held) } else { held };
        if self.incremental_text_is_exact {
            work.result.text.extend_from_slice(&piece);
        }
        if !piece.is_empty() && !work.shared.publish_piece(piece, None) {
            return Err(Error::generation(
                GenerationErrorCode::OutputBackpressure,
                "text generation buffered output limit exceeded",
            ));
        }
        if let Some(sequence) = work.stop_filter.matched_sequence() {
            work.result.stop_sequence = sequence.to_owned();
            *finish_reason = FinishReason::StopSequence;
        }
        Ok(())
    }

    pub(super) fn complete_success(
        &self,
        work: &mut Work<R>,
        mut finish_reason: FinishReason,
    ) -> Result<()> {
        if matches!(finish_reason, FinishReason::Stop | FinishReason::Length) {
            self.publish_held_text(work, &mut finish_reason)?;
        }
        if work.stop_filter.enabled() {
            let tail = work.stop_filter.finish();
            work.result.text.extend_from_slice(&tail);
            if !tail.is_empty() && !work.shared.publish_piece(tail, None) {
                return Err(Error::generation(
                    GenerationErrorCode::OutputBackpressure,
                    "text generation buffered output limit exceeded",
                ));
            }
        }
        // A stop may land on a preview, an unadvanced token or inside an
        // accepted speculative block: retain only correctly labelled
        // executed state, as an interrupted request does.
        let commit = if finish_reason == FinishReason::StopSequence {
            work.runner()?.cancel()
        } else {
            work.runner()?.commit()?
        };
        let result = &mut work.result;
        // The pool read the n-gram rows before the commit returned the
        // leased state.
        let ngram = commit.ngram_rows;
        result.ngram_rows = usize::try_from(ngram.rows).unwrap_or(usize::MAX);
        result.ngram_dedup_rows = usize::try_from(ngram.dedup_rows).unwrap_or(usize::MAX);
        result.ngram_cache_hits = usize::try_from(ngram.cache_hits).unwrap_or(usize::MAX);
        result.ngram_disk_reads = usize::try_from(ngram.disk_reads).unwrap_or(usize::MAX);
        result.cache_snapshot_bytes = commit.snapshot_bytes;
        result.cache_snapshot_ms = commit.snapshot_ms;
        result.cache_disk_queued_bytes = commit.disk_queued_bytes;
        result.cache_disk_enqueue_ms = commit.disk_enqueue_ms;
        result.component_cache = commit.component_cache;
        self.finalize_result(work, finish_reason)?;
        let finished_at = Instant::now();
        self.log_decode_progress(work, true);
        // Recorded here rather than by the HTTP adapter, so a client that
        // leaves before reading the result still counts.
        work.record_session_time();
        metrics::record_request_metrics(&work.result);
        let m = metrics::metrics();
        let result = &work.result;
        m.e2e_request_seconds.observe((finished_at - work.request_start).as_secs_f64());
        m.request_prefill_seconds.observe(result.prefill_ms / 1e3);
        m.request_decode_seconds.observe(result.decode_ms / 1e3);
        m.request_prompt_tokens.observe(result.prompt_tokens as f64);
        m.request_generation_tokens.observe(result.completion_tokens as f64);
        // The text API supports exactly one completion per request.
        m.request_params_n.observe(1.0);
        if work.requested_max_tokens > 0 {
            m.request_params_max_tokens.observe(work.requested_max_tokens as f64);
        }
        if finish_reason == FinishReason::Length {
            m.requests_finished_length.add(1);
        } else {
            m.requests_finished_stop.add(1);
        }
        if work.inter_token_samples > 0 {
            m.time_per_output_token_seconds.observe(result.mean_inter_token_ms / 1e3);
        }
        self.leave_runnable(work);
        work.publish_terminal(None, false);
        Ok(())
    }

    /// `if (!CompleteIfStopped(request)) CompleteFailure(request, failure)`.
    pub(super) fn fail_unless_stopped(&self, work: &mut Work<R>, failure: Error) {
        if !self.complete_if_stopped(work) {
            self.complete_failure(work, failure);
        }
    }

    pub(super) fn process_queued_cancellations(&self) {
        for shared in self.queued_snapshot() {
            let deadline_exceeded = shared.deadline_exceeded();
            let cancelled = !deadline_exceeded && shared.cancellation_requested();
            if !(deadline_exceeded || cancelled) {
                continue;
            }
            let Some(mut work) = self.remove_queued(shared.id) else {
                continue;
            };
            if deadline_exceeded {
                self.complete_deadline(&mut work);
            } else {
                self.complete_cancelled(&mut work);
            }
        }
    }

    pub(super) fn cancel_remaining(
        &self,
        prefilling: &mut VecDeque<Box<Work<R>>>,
        decoding: &mut VecDeque<Box<Work<R>>>,
        waiting: &mut VecDeque<Box<Work<R>>>,
    ) {
        let remaining: Vec<Box<Work<R>>> = {
            let mut queue = self.shared.queue();
            queue.set_count(0);
            queue.clients.drain(..).flat_map(|client| client.requests).collect()
        };
        for mut work in remaining
            .into_iter()
            .chain(prefilling.drain(..))
            .chain(decoding.drain(..))
            .chain(waiting.drain(..))
        {
            if self.device_lost() {
                self.complete_classified_failure(&mut work, device_lost_error());
            } else {
                self.complete_cancelled(&mut work);
            }
        }
        if self.device_lost() {
            // The process exits; dropping these would touch the dead device.
            std::mem::forget(self.retained.take());
        }
    }

    pub(super) fn requeue_after_prefill(
        &self,
        mut work: Box<Work<R>>,
        prefilling: &mut VecDeque<Box<Work<R>>>,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
    ) {
        if work.is_terminal() {
            return;
        }
        if work.snapshot_pending() {
            self.leave_runnable(&mut work);
            capturing.push_back(work);
        } else if work.prefill_complete() {
            work.decode_due = true;
            decoding.push_back(work);
        } else {
            prefilling.push_back(work);
        }
    }

    /// Moves requests whose capture has finished back to their queue
    /// (`ResumeCaptured`). Without `prefilling` (between the layer groups of
    /// a pass), a prompt's capture stays in `capturing`.
    pub(super) fn resume_captured(
        &self,
        capturing: &mut VecDeque<Box<Work<R>>>,
        decoding: &mut VecDeque<Box<Work<R>>>,
        mut prefilling: Option<&mut VecDeque<Box<Work<R>>>>,
    ) {
        for _ in 0..capturing.len() {
            let Some(mut work) = capturing.pop_front() else {
                break;
            };
            if work.snapshot_pending() || (prefilling.is_none() && !work.prefill_complete()) {
                capturing.push_back(work);
                continue;
            }
            self.advance_progress();
            if self.complete_if_stopped(&mut work) {
                continue;
            }
            self.enter_runnable(&mut work);
            if work.prefill_complete() {
                // Its capture already waited through peer prefill. Resume it
                // before another bounded chunk, as for any due decoder.
                work.decode_due = true;
                decoding.push_back(work);
            } else if let Some(prefilling) = prefilling.as_deref_mut() {
                prefilling.push_back(work);
            }
        }
    }

    /// One decode work unit: a batch from the front of `decoding`, in turn
    /// (`RunDecodeUnit`). `GROUPED` runs while adapted requests are
    /// runnable: the batch is the first eligible row of the round's unserved
    /// prefix and the compatible eligible rows after it
    /// ([`take_compatible_decoders`]). `yield_remaining` is a yield round's
    /// unserved prefix, which the batch shortens; without it a grouped unit
    /// continues the ordinary round. A stock unit shortens `yield_remaining`
    /// by the requests that left its front, including requests that now
    /// have to wait for a capture. False, running nothing, when a grouped
    /// unit finds no eligible row, which the policy's decode work rules out.
    pub(super) fn run_decode_unit<const GROUPED: bool>(
        &mut self,
        decode: DecodeWork,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
        yield_remaining: Option<&mut usize>,
    ) -> bool {
        let mut batch: Batch<R>;
        let batch_size;
        if GROUPED {
            batch = Vec::new();
            let mut ordinary = self.ordinary_remaining.get();
            let round = match yield_remaining {
                Some(remaining) => remaining,
                None => &mut ordinary,
            };
            let pool = &self.pool;
            if take_compatible_decoders(
                decoding,
                round,
                decode.candidates,
                &mut batch,
                |work| !decode.due_only || work.decode_due,
                |a, b| a.lora.compatible(&b.lora),
                |count| pool.select_decode_plan(count).map_or(1, |plan| plan.physical_width),
            )
            .is_err()
            {
                return false;
            }
            self.ordinary_remaining.set(ordinary);
            for work in &mut batch {
                work.decode_due = false;
                work.decode_waits_for_capture = false;
            }
            batch_size = batch.len();
        } else {
            batch_size = match self.pool.select_decode_plan(decode.candidates) {
                Ok(plan) if plan.kind == TextExecutionPlanKind::Batched => {
                    decode.candidates.min(plan.physical_width)
                }
                _ => 1,
            };
            batch = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                if let Some(mut work) = pop_decoder(decoding, decode.due_only) {
                    work.decode_due = false;
                    work.decode_waits_for_capture = false;
                    batch.push(work);
                }
            }
            if let Some(remaining) = yield_remaining {
                *remaining -= (*remaining).min(batch_size);
            }
        }
        let started = Instant::now();
        self.step_decode_batch(&mut batch);
        let elapsed = started.elapsed();
        self.yield_gpu(started);
        let mut attempted = batch_size;
        for mut work in batch {
            if work.decode_waits_for_capture {
                attempted -= 1;
            }
            if work.is_terminal() {
                continue;
            }
            // Even if the capture became ready after the skipped step, put
            // the request through `resume_captured`, which restores its due
            // flag.
            if work.decode_waits_for_capture || work.snapshot_pending() {
                self.leave_runnable(&mut work);
                capturing.push_back(work);
            } else {
                decoding.push_back(work);
            }
        }
        if attempted != 0 {
            self.last_decode_unit = (elapsed, attempted);
        }
        true
    }

    /// One unit of a yield round over its unserved prefix `remaining`
    /// (`StepYieldUnit`); false ends the round. `GROUPED` first retires the
    /// prefix's stopped rows, and steps as the stock round once no adapted
    /// request is runnable.
    fn step_yield_unit<const GROUPED: bool>(
        &mut self,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
        remaining: &mut usize,
    ) -> bool {
        if GROUPED {
            let scan = *remaining;
            retire_stopped_decoders(decoding, remaining, scan, |work| {
                self.complete_if_stopped(work)
            });
            if *remaining == 0 {
                return false;
            }
            if self.active_lora_residents.get() == 0 {
                return self.step_yield_unit::<false>(decoding, capturing, remaining);
            }
        } else {
            *remaining = (*remaining).min(decoding.len());
        }
        self.decoding_view.clear();
        self.decoding_view
            .extend(decoding.iter().take(*remaining).map(|work| decoding_request(work)));
        let Some(unit) = self.policy.between_groups(&self.decoding_view) else {
            return false;
        };
        // `between_groups` takes any of the prefix's rows, so the unit finds
        // one; upstream's catch would end the round on its logic error.
        self.run_decode_unit::<GROUPED>(unit, decoding, capturing, Some(remaining))
    }

    /// Between two layer groups of a prompt pass (`RunYieldRound`): the
    /// prompt's request is in no queue, and this round only decodes. Every
    /// decoder steps once, in batches of at most the profile's width, as
    /// every due decoder does between ordinary prefill chunks; while adapted
    /// requests are runnable, in batches of one selection. Nothing is
    /// admitted or prefilled. A decoder whose capture has finished rejoins
    /// the round; a prompt's capture waits until the pass ends. Decode
    /// failures complete their own requests; nothing reaches the pass.
    pub(super) fn run_yield_round(
        &mut self,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
    ) {
        let start = Instant::now();
        // The GPU share's pause for the layer group that just ran.
        self.yield_gpu(self.prefill_segment);
        self.resume_captured(capturing, decoding, None);
        if !decoding.is_empty() {
            self.advance_progress();
            // The yield round interrupts the ordinary one, which restarts.
            self.ordinary_remaining.set(0);
            self.yield_rounds += 1;
            // Stepped requests move to the back. Blocked captures leave this
            // round and rejoin as due when the next round resumes captures.
            let mut remaining = decoding.len();
            let mut open = true;
            while open
                && remaining != 0
                && !decoding.is_empty()
                && self.active_lora_residents.get() != 0
            {
                open = self.step_yield_unit::<true>(decoding, capturing, &mut remaining);
            }
            // A grouped round that ended early decodes no further.
            while open && remaining != 0 && !decoding.is_empty() {
                open = self.step_yield_unit::<false>(decoding, capturing, &mut remaining);
            }
        }
        self.yield_ms += elapsed_ms(start);
        self.prefill_segment = Instant::now();
    }

    /// How long `decoders` take to step once, from the last decode unit: a
    /// restore beside them waits for the round in progress when it
    /// finishes.
    pub(super) fn decode_round_estimate(&self, decoders: usize) -> Duration {
        let (time, batch) = self.last_decode_unit;
        if batch == 0 {
            return Duration::ZERO;
        }
        time * decoders.div_ceil(batch) as u32
    }

    /// Runs `copies` on its own thread, inside a [`BesideDecodeScope`],
    /// while this thread steps decoders, until it returns; returns what it
    /// returned (`RunBesideDecoders`). Only an admission's restore copies
    /// and its wait for disk writes come here: they touch no executor stream
    /// ([`gufo_cache::streaming::RestoreCopyRunner`],
    /// [`ComponentTextCache::acquire_claiming`](crate::component_text_cache::ComponentTextCache::acquire_claiming)).
    /// The scope is also held around a wait for disk writes, which copies
    /// nothing: on that thread, which leases no stream, it only makes
    /// `copying_beside_decode` true. `between_rounds` runs after each round
    /// on this thread.
    pub(super) fn run_beside_decoders(
        &mut self,
        copies: &mut (dyn FnMut() -> gufo_cache::Result<()> + Send),
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
        between_rounds: &mut dyn FnMut(),
    ) -> gufo_cache::Result<()> {
        let done = (Mutex::new(false), Condvar::new());
        // No layer group ran before these rounds: the GPU share's pause in
        // each covers only the time since the last.
        self.prefill_segment = Instant::now();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let result = {
                    let _beside = BesideDecodeScope::new();
                    copies()
                };
                *lock(&done.0) = true;
                done.1.notify_one();
                result
            });
            while !*lock(&done.0) {
                let rounds = self.yield_rounds;
                self.run_yield_round(decoding, capturing);
                between_rounds();
                if self.yield_rounds != rounds {
                    continue;
                }
                // Nothing to decode: wait, but look again soon in case a
                // capture finished and its request can decode.
                let guard = lock(&done.0);
                if !*guard {
                    let _ = done
                        .1
                        .wait_timeout(guard, Duration::from_millis(1))
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
            worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    }

    /// Between two layer groups of a pass split only for the GPU share: its
    /// pause, without a decode round.
    pub(super) fn pause_between_groups(&mut self) {
        let start = Instant::now();
        self.yield_gpu(self.prefill_segment);
        self.yield_ms += elapsed_ms(start);
        self.prefill_segment = Instant::now();
    }

    /// Pauses for the arbiter's GPU grant after a step that began at
    /// `started`.
    pub(super) fn yield_gpu(&self, started: Instant) {
        if let Some(share) = &self.gpu_share {
            share.pause_after(started.elapsed(), GPU_YIELD_SLICE, &|| self.stop_requested());
        }
    }

    /// Whether a grant currently limits the GPU share.
    pub(super) fn gpu_limited(&self) -> bool {
        self.gpu_share.as_ref().is_some_and(|share| share.current() < 1.0)
    }

    /// Prepares batch execution for a multi-token runner before a batch can
    /// form (`PrepareDecodeBatch`); whether one is forming. The stock path
    /// prepares every resident once a batched plan covers them all.
    /// `GROUPED` prepares only rows with compatible peers that a batched
    /// plan covers, and a batch forms only around the prompt the policy
    /// prefills next when a due decoder of its selection waits: a future
    /// batch of prefills cannot use that decoder's current turn.
    fn prepare_decode_batch<const GROUPED: bool>(
        &self,
        prefilling: &mut VecDeque<Box<Work<R>>>,
        decoding: &mut VecDeque<Box<Work<R>>>,
    ) -> bool {
        let residents = prefilling.len() + decoding.len();
        if !self.multi_token_decode || residents < 2 || prefilling.is_empty() {
            return false;
        }
        let batched = |count: usize| {
            self.pool
                .select_decode_plan(count)
                .is_ok_and(|p| p.kind == TextExecutionPlanKind::Batched)
        };
        // A failure here surfaces on the request's next step.
        let prepare = |work: &mut Work<R>| {
            if let Ok(request) = work.runner() {
                let _ = request.prepare_batch_execution();
            }
        };
        if !GROUPED {
            if !batched(residents) {
                return false;
            }
            for work in prefilling.iter_mut().chain(decoding.iter_mut()) {
                prepare(work);
            }
            return true;
        }
        let next = self.policy.next_prefill(&self.prefilling_view);
        let prepared: Vec<bool> = prefilling
            .iter()
            .chain(decoding.iter())
            .map(|row| {
                let peers = prefilling
                    .iter()
                    .chain(decoding.iter())
                    .filter(|other| row.lora.compatible(&other.lora))
                    .count();
                peers >= 2 && batched(peers)
            })
            .collect();
        for (work, &prepared) in prefilling.iter_mut().chain(decoding.iter_mut()).zip(&prepared) {
            if prepared {
                prepare(work);
            }
        }
        let chosen = &prefilling[next];
        prepared[next]
            && decoding.iter().any(|ready| ready.decode_due && chosen.lora.compatible(&ready.lora))
    }

    /// One work unit from the ready queues, as the policy picks it
    /// (`StepReadyQueues`): a decode unit, or a prefill step after which
    /// the prompt rejoins its queue. `reserved` sessions are held by parked
    /// and paused requests. `GROUPED` forms batches by adapter selection.
    fn step_ready_queues<const GROUPED: bool>(
        &mut self,
        prefilling: &mut VecDeque<Box<Work<R>>>,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
        reserved: usize,
    ) {
        self.advance_progress();
        self.prefilling_view.clear();
        let prefilled_tokens = self.prefilled_tokens;
        self.prefilling_view.extend(prefilling.iter().map(|work| {
            PrefillingRequest {
                remaining_tokens: work.prefill_remaining(),
                position: work
                    .runner_request
                    .as_ref()
                    .map_or(0, |request| request.prefill_position()),
                waited_tokens: prefilled_tokens
                    .saturating_sub(work.prefill_mark)
                    .saturating_sub(work.result.prefill_tokens),
                arrival: work.shared.id,
            }
        }));
        let forming_batch = self.prepare_decode_batch::<GROUPED>(prefilling, decoding);
        self.decoding_view.clear();
        self.decoding_view.extend(decoding.iter().map(|work| decoding_request(work)));
        let queues = WorkQueues {
            prefilling: &self.prefilling_view,
            decoding: &self.decoding_view,
            capturing: !capturing.is_empty(),
            forming_batch,
            after_decode: self.consecutive_active_prefill_chunks == 0,
            // Parked followers and decoders paused for shared state reserve
            // sessions too.
            admission_open: prefilling.len() + decoding.len() + capturing.len() + reserved
                < self.pool.capacity(),
        };
        match self.policy.next(&queues, self.publication_estimate.rate()) {
            Some(sched::Work::Decode(decode)) => {
                // The policy decodes only when `decoding`, which its view
                // shows as it is now, holds a row the unit may take: any row,
                // or a due one for `due_only` (`sched::policy`'s
                // `decode_work_always_has_an_eligible_row`). A grouped unit
                // therefore always finds its anchor (`decode_round`'s
                // `an_eligible_row_is_always_taken`), and Gufo's logic error
                // for the case, which ends its process, cannot arise.
                self.run_decode_unit::<GROUPED>(decode, decoding, capturing, None);
            }
            Some(sched::Work::Prefill(prefill)) => {
                let Some(mut work) = prefilling.remove(prefill.request) else {
                    return;
                };
                self.step_prefill(&mut work, prefill, decoding, capturing);
                self.yield_gpu(self.prefill_segment);
                self.requeue_after_prefill(work, prefilling, decoding, capturing);
                if prefill.beside_decoders {
                    for work in decoding.iter_mut() {
                        work.decode_due = true;
                    }
                }
            }
            None => {}
        }
    }

    pub(super) fn run(mut self) {
        let mut prefilling: VecDeque<Box<Work<R>>> = VecDeque::new();
        let mut decoding: VecDeque<Box<Work<R>>> = VecDeque::new();
        let mut capturing: VecDeque<Box<Work<R>>> = VecDeque::new();
        // Cold requests parked behind a peer's prefill, and requests waiting
        // for shared session state (Gufo #715); they hold no session.
        let mut waiting: VecDeque<Box<Work<R>>> = VecDeque::new();
        // Decoding requests whose shared state cannot grow yet.
        let mut paused: VecDeque<Box<Work<R>>> = VecDeque::new();
        let shared_state = self.pool.shared_state();
        // A lost device ends the loop: the remaining requests fail without
        // touching it, and new submissions are refused.
        while !self.stop_requested() && !self.device_lost() {
            self.shared.loop_working.store(true, Ordering::Relaxed);
            self.process_queued_cancellations();

            self.resume_captured(&mut capturing, &mut decoding, Some(&mut prefilling));
            // Running requests keep their state before new ones take any.
            if shared_state {
                self.extend_decode_state(&mut decoding, &mut paused);
            }
            self.admit(&mut prefilling, &mut decoding, &mut capturing, &mut waiting, paused.len());
            if self.device_lost() {
                break;
            }
            // Adapted requests group decode work by selection; without any,
            // every path below is the stock one.
            if self.active_lora_residents.get() != 0 {
                prefilling.retain_mut(|work| !self.complete_if_stopped(work));
                let mut ordinary = self.ordinary_remaining.get();
                let scan = decoding.len();
                retire_stopped_decoders(&mut decoding, &mut ordinary, scan, |work| {
                    self.complete_if_stopped(work)
                });
                // A retired request may have ended the grouped round.
                self.ordinary_remaining.set(ordinary.min(self.ordinary_remaining.get()));
                if self.active_lora_residents.get() != 0 {
                    self.step_ready_queues::<true>(
                        &mut prefilling,
                        &mut decoding,
                        &mut capturing,
                        waiting.len() + paused.len(),
                    );
                    continue;
                }
            }
            if !paused.is_empty()
                && prefilling.is_empty()
                && decoding.is_empty()
                && capturing.is_empty()
            {
                self.preempt_for_state(&mut paused);
                self.advance_progress();
                continue;
            }
            if prefilling.is_empty() && decoding.is_empty() {
                let capacity = self.pool.capacity();
                let mut queue = self.shared.queue();
                let wake = |queue: &Queue<R>| {
                    self.stop_requested()
                        || queue.stopping
                        || (queue.count != 0
                            && capturing.len() + waiting.len() + paused.len() < capacity)
                };
                if capturing.is_empty() && waiting.is_empty() {
                    // Idle: the pool returns memory only running work holds,
                    // on going idle and about once a second while idle,
                    // since another process may need memory at any time.
                    // The device is probed every `device_probe_interval`.
                    let idle = |queue: MutexGuard<'_, Queue<R>>| {
                        drop(queue);
                        // Keeping that memory until the next request is
                        // still correct.
                        let _ = catch_unwind(AssertUnwindSafe(|| self.pool.idle()));
                        self.shared.queue()
                    };
                    let tick = self.device_probe_interval.min(self.idle_interval);
                    let mut next_probe = Instant::now() + self.device_probe_interval;
                    if !wake(&queue) {
                        queue = idle(queue);
                    }
                    // Only the idle wait has a timer: an arrival interrupts it
                    // at once, and active work never polls the device.
                    while !wake(&queue) {
                        self.shared.loop_working.store(false, Ordering::Relaxed);
                        let (guard, _) = self
                            .shared
                            .queue_condition
                            .wait_timeout(queue, tick)
                            .unwrap_or_else(|e| e.into_inner());
                        queue = guard;
                        self.advance_progress();
                        self.shared.loop_working.store(true, Ordering::Relaxed);
                        if wake(&queue) {
                            break;
                        }
                        if Instant::now() >= next_probe {
                            drop(queue);
                            if self.pool.runner().poll_device() == DeviceStatus::Lost {
                                self.mark_device_lost("idle device probe failed");
                            }
                            queue = self.shared.queue();
                            next_probe = Instant::now() + self.device_probe_interval;
                            if self.device_lost() {
                                break;
                            }
                        }
                        if !wake(&queue) {
                            queue = idle(queue);
                        }
                    }
                } else if !wake(&queue) {
                    let _ =
                        self.shared.queue_condition.wait_timeout(queue, Duration::from_millis(1));
                }
                continue;
            }

            self.step_ready_queues::<false>(
                &mut prefilling,
                &mut decoding,
                &mut capturing,
                waiting.len() + paused.len(),
            );
        }
        decoding.extend(capturing.drain(..));
        decoding.extend(paused.drain(..));
        self.cancel_remaining(&mut prefilling, &mut decoding, &mut waiting);
    }
}
