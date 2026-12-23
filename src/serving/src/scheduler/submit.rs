//! The scheduler's interface: start-up, state queries and submission.

use super::*;

impl<R: TextModelRunner> TextGenerationScheduler<R> {
    /// Refuses a runner without a complete scheduling profile and invalid
    /// limits.
    pub fn new(pool: Arc<TextRunnerPool<R>>, policy: TextSchedulerPolicy) -> Result<Self> {
        // Every runner declares a scheduling profile; the policy refuses one
        // that does not.
        let capabilities = pool.descriptor().capabilities;
        let work_policy = Policy::new(PolicyOptions {
            profile: pool.runner().scheduling_profile(),
            incremental_prefill: capabilities.incremental_prefill,
            unit_tokens: policy.prefill_unit_tokens,
        })?;
        if policy.max_pending_requests_per_client > policy.max_pending_requests
            || policy.max_output_bytes_per_request == 0
            || policy.max_buffered_output_bytes_per_request == 0
            || policy.max_buffered_output_bytes_total == 0
        {
            return Err(Error::invalid("invalid text scheduler limits"));
        }
        let shared = Arc::new(SchedulerShared {
            queue: Mutex::new(Queue { clients: VecDeque::new(), count: 0, stopping: false }),
            sessions: Arc::new(Mutex::new(vec![None; pool.capacity()])),
            queue_condition: Condvar::new(),
            stop: Arc::new(AtomicBool::new(false)),
            device_lost: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            progress: AtomicU64::new(0),
            loop_working: AtomicBool::new(false),
            state_waits: AtomicU64::new(0),
            state_pauses: AtomicU64::new(0),
            state_preemptions: AtomicU64::new(0),
        });
        let worker = Worker {
            shared: shared.clone(),
            pool: pool.clone(),
            policy: work_policy,
            incremental_prefill_supported: capabilities.incremental_prefill,
            // Leaving the final selected token unexecuted saves a decode
            // step only when no state outlives the request. A retained
            // frontier covers every generated token, as after EOS or a
            // multi-token step, so the next turn continues the same history
            // whether or not this one ran speculatively.
            skip_final_advance: !capabilities.final_token_advance_required
                && !capabilities.prefix_reuse,
            incremental_text_is_exact: capabilities.incremental_text_is_exact,
            multi_token_decode: capabilities.multi_token_decode,
            constrained_multi_token_decode: capabilities.constrained_multi_token_decode,
            batched_multi_token_decode: capabilities.batched_multi_token_decode,
            batched_multi_token_decode_max_width: capabilities.batched_multi_token_decode_max_width,
            log_progress: policy.log_progress,
            device_probe_interval: policy.device_probe_interval,
            idle_interval: policy.idle_interval,
            consecutive_active_prefill_chunks: 0,
            prefilled_tokens: 0,
            publication_estimate: PublicationWaitEstimate::default(),
            prefilling_view: Vec::new(),
            decoding_view: Vec::new(),
            yield_rounds: 0,
            yield_ms: 0.0,
            prefill_segment: Instant::now(),
            gpu_share: policy.gpu_share.clone(),
            restore_beside_decoders_after: policy.restore_beside_decoders_after,
            restore_beside_rounds: policy.restore_beside_rounds,
            last_decode_unit: (Duration::ZERO, 0),
            retained: RefCell::new(Vec::new()),
            slot_metrics: metrics::metrics().slots(pool.capacity()),
            active_lora_residents: Cell::new(0),
            ordinary_remaining: Cell::new(0),
        };
        let failure = shared.clone();
        let worker = std::thread::Builder::new()
            .name("gufo-scheduler".into())
            .spawn(move || {
                // The C++ worker terminates the process on an escaped
                // exception; here the requests fail and the server reports
                // the failure until a restart.
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| worker.run())) {
                    failure.fail_after_panic(payload.as_ref());
                }
            })
            .map_err(|e| Error::runtime(format!("cannot start the text scheduler: {e}")))?;
        let stall_monitor = if policy.stall_timeout.is_zero() {
            None
        } else {
            let shared = shared.clone();
            let timeout = policy.stall_timeout;
            Some(
                std::thread::Builder::new()
                    .name("gufo-stall-monitor".into())
                    .spawn(move || shared.monitor_stalls(timeout))
                    .map_err(|e| Error::runtime(format!("cannot start the stall monitor: {e}")))?,
            )
        };
        let output_budget_limit = policy.max_buffered_output_bytes_total;
        Ok(Self {
            shared,
            pool,
            policy,
            output_budget: Arc::new(OutputBudget {
                limit: output_budget_limit,
                buffered_bytes: AtomicUsize::new(0),
                max_buffered_bytes: AtomicUsize::new(0),
            }),
            next_request_id: AtomicU64::new(1),
            worker: Some(worker),
            stall_monitor,
        })
    }

    pub fn runner(&self) -> &Arc<R> {
        self.pool.runner()
    }

    /// The runner's session context.
    pub fn max_context(&self) -> u32 {
        self.pool.descriptor().max_context
    }

    /// Whether a failed generation showed that the device can no longer run
    /// work, for example after a GPU reset; permanent.
    pub fn device_lost(&self) -> bool {
        self.shared.device_lost.load(Ordering::Acquire)
    }

    /// The permanent failure that stops all work, if any: a lost device, or
    /// a panic on the scheduler thread.
    pub fn fatal_failure(&self) -> Option<GenerationErrorCode> {
        if self.device_lost() {
            Some(GenerationErrorCode::DeviceLost)
        } else if self.shared.failed.load(Ordering::Acquire) {
            Some(GenerationErrorCode::SchedulerFailed)
        } else {
            None
        }
    }

    /// One entry per session; admitted requests hold one until terminal,
    /// parked ones included.
    pub fn session_states(&self) -> Vec<SessionState> {
        let speculative = self.pool.descriptor().capabilities.multi_token_decode;
        lock(&self.shared.sessions)
            .iter()
            .map(|request| {
                let Some(request) = request else {
                    return SessionState { speculative, ..SessionState::default() };
                };
                // Identity, prompt size and limit are fixed before admission.
                let generated = request.live_generated_tokens.load(Ordering::Relaxed);
                SessionState {
                    processing: true,
                    speculative,
                    request_id: request.id,
                    prompt_tokens: request.prompt_tokens.load(Ordering::Relaxed),
                    cached_prompt_tokens: request.live_cached_prompt_tokens.load(Ordering::Relaxed),
                    processed_prompt_tokens: request.live_prefill_tokens.load(Ordering::Relaxed),
                    generated_tokens: generated,
                    remaining_tokens: {
                        let limit = request.token_limit.load(Ordering::Relaxed);
                        limit - generated.min(limit)
                    },
                    prefill_ms: f64::from_bits(request.live_prefill_ms.load(Ordering::Relaxed)),
                    decode_ms: f64::from_bits(request.live_decode_ms.load(Ordering::Relaxed)),
                    draft_rounds: request.live_draft_rounds.load(Ordering::Relaxed),
                    draft_tokens: request.live_draft_tokens.load(Ordering::Relaxed),
                    draft_accepted_tokens: request
                        .live_draft_accepted_tokens
                        .load(Ordering::Relaxed),
                }
            })
            .collect()
    }

    /// `None` unless sessions share their demand-mapped state (Gufo #715,
    /// `SharedStateSnapshot`).
    pub fn shared_state_snapshot(&self) -> Option<SharedState> {
        if !self.pool.shared_state() {
            return None;
        }
        let ledger = gufo_mem::StateLedger::process();
        Some(SharedState {
            max_prompt_tokens: self.pool.max_prompt_tokens(),
            shared_bytes: ledger.promise_cap(),
            charged_bytes: ledger.charged_bytes(),
            reclaimable_bytes: self.pool.reclaimable_state_bytes(),
            waits: self.shared.state_waits.load(Ordering::Relaxed),
            pauses: self.shared.state_pauses.load(Ordering::Relaxed),
            preemptions: self.shared.state_preemptions.load(Ordering::Relaxed),
        })
    }

    pub fn capacity(&self) -> usize {
        self.pool.capacity()
    }

    pub fn buffered_output_bytes(&self) -> usize {
        self.output_budget.buffered_bytes.load(Ordering::Relaxed)
    }

    pub fn max_buffered_output_bytes(&self) -> usize {
        self.output_budget.max_buffered_bytes.load(Ordering::Relaxed)
    }

    /// Queues a request or rejects it (queue limits, stopping) before any
    /// state is admitted, so streaming responses fail before their headers.
    pub fn submit(
        &self,
        prompt: Vec<Token>,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<CancellationCheck>,
        publish_token_pieces: bool,
        metadata: RequestMetadata<R::PromptContext>,
    ) -> Result<SchedulerRequest> {
        if prompt.is_empty() {
            return Err(Error::invalid("text scheduler prompt must not be empty"));
        }
        let context = self.pool.descriptor().max_context as usize;
        if prompt.len() >= context {
            // Generation needs one free position, so the longest accepted
            // prompt is one token shorter than the context.
            return Err(Error::prompt_too_long(
                prompt.len(),
                context.saturating_sub(1),
                format!(
                    "prompt has {} tokens but the context is {context}; increase --context or \
                     shorten the conversation",
                    prompt.len()
                ),
            ));
        }
        // Zero generates until EOS or the context is full.
        let available = context - prompt.len();
        let mut token_limit = if max_tokens > 0 { max_tokens.min(available) } else { available };
        // Shared session state (Gufo #715): a request ends where the shared
        // state ends, as at the context; one that cannot hold its prompt is
        // refused for good.
        if self.pool.shared_state() {
            let max_prompt = self.pool.max_prompt_tokens();
            if prompt.len() > max_prompt {
                return Err(Error::generation(
                    GenerationErrorCode::InsufficientMemoryPermanent,
                    format!(
                        "prompt has {} tokens but the shared session state holds at most \
                         {max_prompt}",
                        prompt.len()
                    ),
                ));
            }
            token_limit = token_limit.min(max_prompt + 1 - prompt.len());
        }
        sampling.validate()?;
        validate_stop_sequences(&metadata.stop_sequences, MAX_STOP_SEQUENCES)
            .map_err(Error::invalid)?;
        if !metadata.stop_sequences.is_empty()
            && !self.pool.descriptor().capabilities.incremental_text_is_exact
        {
            return Err(Error::invalid("stop sequences require exact incremental token decoding"));
        }
        let stop_filter =
            StopSequenceFilter::new(metadata.stop_sequences).map_err(Error::invalid)?;
        let client_id =
            if metadata.client_id.is_empty() { "anonymous".to_owned() } else { metadata.client_id };
        // A timeout past the clock's range is no deadline, as Gufo
        // saturates it at the clock's end (Gufo #1889).
        let deadline = metadata.deadline.or_else(|| {
            (!self.policy.request_timeout.is_zero())
                .then(|| metadata.request_start.checked_add(self.policy.request_timeout))
                .flatten()
        });
        let shared = Arc::new(RequestShared {
            id: self.next_request_id.fetch_add(1, Ordering::Relaxed),
            cancellation_requested: AtomicBool::new(false),
            phase: AtomicU8::new(TextRequestPhase::Queued as u8),
            external_cancellation: is_cancelled,
            deadline,
            stream_start_deadline: metadata.request_start + self.policy.stream_start_delay,
            publish_token_pieces,
            publish_prompt_progress: publish_token_pieces && metadata.return_progress,
            backpressure_logged: AtomicBool::new(false),
            max_buffered_output_bytes: self.policy.max_buffered_output_bytes_per_request,
            output_budget: self.output_budget.clone(),
            output: Mutex::new(Output {
                admitted: false,
                progress: None,
                pieces: VecDeque::new(),
                buffered_bytes: 0,
                max_buffered_bytes: 0,
                result: None,
                failure: None,
                terminal: false,
            }),
            output_condition: Condvar::new(),
            prompt_tokens: AtomicUsize::new(prompt.len()),
            token_limit: AtomicUsize::new(token_limit),
            live_cached_prompt_tokens: AtomicUsize::new(0),
            live_prefill_tokens: AtomicUsize::new(0),
            live_generated_tokens: AtomicUsize::new(0),
            live_draft_rounds: AtomicUsize::new(0),
            live_draft_tokens: AtomicUsize::new(0),
            live_draft_accepted_tokens: AtomicUsize::new(0),
            live_prefill_ms: AtomicU64::new(0),
            live_decode_ms: AtomicU64::new(0),
        });
        let capacity = self.pool.capacity();
        let result = GenerationResult {
            prompt_tokens: prompt.len(),
            client_id: client_id.clone(),
            token_metrics_recorded: true,
            requested_logical_concurrency: capacity,
            execution_plan: if capacity == 1 { "serial-c1" } else { "serial-fallback" }.into(),
            ..GenerationResult::default()
        };
        // A client replays the previous answer as text, and the next
        // prompt's tokenization of it need not match the sampled tokens
        // (#1154). Comparing that text needs exact per-token decoding. A
        // prompt context with image positions decides at admission whether
        // it can move them (Gufo #1539).
        let align_frontier = (metadata.cache_prompt
            && self.pool.descriptor().capabilities.incremental_text_is_exact)
            .then_some(metadata.chat_template);
        // The selection's cache inputs hash the model context's identities
        // once, here (Gufo #1536).
        let lora = RequestLora::new(metadata.lora, metadata.prompt_context.as_deref());
        let mut work = Box::new(Work {
            shared: shared.clone(),
            client_id,
            prompt,
            prompt_context: metadata.prompt_context,
            lora,
            counted_active_lora: false,
            cache_prompt: metadata.cache_prompt,
            cache_persist: metadata.cache_persist,
            cache_capture: metadata.cache_capture,
            cache_prefix_tokens: metadata.cache_prefix_tokens,
            shared_prefix_tokens: metadata.shared_prefix_tokens,
            align_frontier,
            stop_at_eos: metadata.stop_at_eos,
            requested_max_tokens: max_tokens,
            token_limit,
            sampling: sampling.clone(),
            request_start: metadata.request_start,
            max_output_bytes: self.policy.max_output_bytes_per_request,
            runner_request: None,
            result,
            previous_token: None,
            inter_token_total: Duration::ZERO,
            inter_token_samples: 0,
            prefill_mark: 0,
            decode_due: false,
            decode_waits_for_capture: false,
            preview_token: None,
            advance_pending: false,
            preview_stops: false,
            generated_output_bytes: 0,
            stop_filter,
            logprob_decoder: LogprobDecoder::default(),
            last_decode_progress_tokens: 0,
            last_decode_progress_ms: 0.0,
            prefix_leader: None,
            prefix_position: 0,
            prefix_considered: false,
            prefix_wait_start: None,
            publication_considered: false,
            publication: None,
            publication_exhausted: 0,
            disk_warm: None,
            disk_warm_start: None,
            state_ticket: None,
            memory_waiting: false,
            memory_wait_start: None,
            counted_processing: false,
            session: None,
            sessions: self.shared.sessions.clone(),
            slot_metrics: None,
            prefill_start: None,
        });
        let prompt_tokens = work.prompt.len();
        let client_id = work.client_id.clone();
        let policy = &self.policy;
        // Sampled before the queue lock: it reads /proc/meminfo.
        let host_shortfall = self.pool.admission_shortfall();
        // The admission decision is logged after the queue lock is released,
        // so its stderr write never serialises other submissions.
        let decision = {
            let mut queue = self.shared.queue();
            if queue.stopping {
                return Err(Error::generation(
                    GenerationErrorCode::SchedulerStopping,
                    "text generation scheduler is stopping",
                ));
            }
            if self.device_lost() {
                return Err(device_lost_error());
            }
            if self.shared.failed.load(Ordering::Acquire) {
                return Err(scheduler_failed_error());
            }
            let count = queue.count;
            let client = queue.clients.iter().position(|c| c.client_id == work.client_id);
            let client_queued = client.map_or(0, |index| queue.clients[index].requests.len());
            // Queued requests take free sessions first. A zero limit still
            // allows a free session and refuses work that would have to wait
            // (Gufo #1206); a limit near `usize::MAX` does not overflow
            // (Gufo #1682). Lock order: queue, then sessions, as in
            // `pop_queued`.
            let free_sessions =
                lock(&self.shared.sessions).iter().filter(|session| session.is_none()).count();
            if count >= free_sessions && count - free_sessions >= policy.max_pending_requests {
                Err(("queue_full", count, None))
            } else if client_queued >= free_sessions
                && client_queued - free_sessions >= policy.max_pending_requests_per_client
            {
                Err(("client_quota", count, Some(client_queued)))
            } else if host_shortfall.is_some() {
                // Other processes left the host short of its reserve. New
                // work would only deepen it; once running work finishes, the
                // idle scheduler gives RAM-cache memory back (Gufo #932).
                Err(("insufficient_memory", count, None))
            } else {
                let client = client.unwrap_or_else(|| {
                    queue.clients.push_back(PendingClient {
                        client_id: work.client_id.clone(),
                        requests: VecDeque::new(),
                    });
                    queue.clients.len() - 1
                });
                let client_queued = queue.clients[client].requests.len() + 1;
                work.result.queue_depth_at_submit = count + 1;
                work.result.client_queue_depth_at_submit = client_queued;
                queue.clients[client].requests.push_back(work);
                queue.set_count(count + 1);
                Ok((count + 1, client_queued))
            }
        };
        let (queued, client_queued) = match decision {
            Ok(depths) => depths,
            Err(("insufficient_memory", queued, _)) => {
                let shortfall = host_shortfall.unwrap_or_default();
                logging::debug(
                    "scheduler",
                    &format!(
                        "event=admission_refused reason=insufficient_memory queued={queued} \
                         required_bytes={shortfall} remaining_bytes=0 client_id={client_id}"
                    ),
                );
                return Err(Error::generation(
                    GenerationErrorCode::InsufficientMemory,
                    format!(
                        "the host is {shortfall} bytes short of its memory reserve; retry once \
                         other processes free memory"
                    ),
                )
                .with_memory(Some(shortfall), Some(0)));
            }
            Err((reason, queued, client_queued)) => {
                if logging::enabled(LogLevel::Debug) {
                    let (client_depth, limit) = match client_queued {
                        Some(depth) => (
                            format!(" client_queued={depth}"),
                            policy.max_pending_requests_per_client,
                        ),
                        None => (String::new(), policy.max_pending_requests),
                    };
                    logging::debug(
                        "scheduler",
                        &format!(
                            "event=admission_refused reason={reason} queued={queued}{client_depth} \
                             limit={limit} client_id={client_id}"
                        ),
                    );
                }
                return Err(if client_queued.is_some() {
                    Error::generation(
                        GenerationErrorCode::ClientQueueFull,
                        "text generation client pending queue is full",
                    )
                } else {
                    Error::generation(
                        GenerationErrorCode::QueueFull,
                        "text generation pending queue is full",
                    )
                });
            }
        };
        self.shared.queue_condition.notify_one();
        if logging::enabled(LogLevel::Debug) {
            logging::debug(
                "scheduler",
                &format!(
                    "event=admitted request={} client_id={client_id} queued={queued} \
                     client_queued={client_queued} prompt_tokens={prompt_tokens} max_tokens={}",
                    shared.id, token_limit
                ),
            );
        }
        Ok(SchedulerRequest { shared, waited: false })
    }

    /// `submit` with greedy sampling at `temperature` and default metadata.
    pub fn submit_simple(
        &self,
        prompt: Vec<Token>,
        max_tokens: usize,
        temperature: f32,
    ) -> Result<SchedulerRequest> {
        self.submit(
            prompt,
            max_tokens,
            &SamplingConfig::with_temperature(temperature),
            None,
            false,
            RequestMetadata::default(),
        )
    }
}

impl<R: TextModelRunner> Drop for TextGenerationScheduler<R> {
    fn drop(&mut self) {
        self.shared.queue().stopping = true;
        self.shared.stop.store(true, Ordering::Release);
        self.shared.queue_condition.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Some(monitor) = self.stall_monitor.take() {
            monitor.thread().unpark();
            let _ = monitor.join();
        }
    }
}
