//! Acquiring a state for a request: the longest retained prefix from RAM
//! or disk (`TextRunnerPool::Acquire`).

use super::*;

impl<R: TextModelRunner> TextRunnerPool<R> {
    /// The longest prefix of `prompt` retained in RAM that an acquire could
    /// reuse in `lora`'s selection, without leasing a state; an upper bound,
    /// since acquire may still prefer a shorter one.
    pub fn cached_prefix_tokens(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
    ) -> usize {
        self.cache.cached_prefix_tokens(prompt, context, lora, false)
    }

    /// The deepest checkpoint of `lora`'s selection still being written to
    /// disk that `prompt` extends; a first query (`checkpoint` `None`) wants
    /// a large saving over the prefix
    /// [`cached_prefix_tokens`](Self::cached_prefix_tokens) reuses now, a
    /// follow-up names its checkpoint.
    pub fn pending_publication(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        checkpoint: Option<u64>,
    ) -> Option<PendingPublication> {
        self.cache.pending_publication(prompt, context, lora, checkpoint.unwrap_or(0))
    }

    /// Starts reading the disk-only checkpoint `prompt` would restore into
    /// the page cache; see [`ComponentTextCache::warm_disk`].
    pub fn warm_disk(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        stable: usize,
        beside_after: std::time::Duration,
    ) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        self.cache.warm_disk(prompt, context, lora, stable, beside_after)
    }

    /// Whether a restore's copies may run beside decoders
    /// ([`acquire_restoring`](Self::acquire_restoring)): only where they copy
    /// on a copy engine. Otherwise they wait behind decode work, slower than
    /// stopping it to restore.
    pub fn restores_beside_decode(&self) -> bool {
        self.cache.restores_beside_decode()
    }

    /// Waits until no frontier capture after a commit runs; see
    /// [`ComponentTextCache::await_frontier_captures`].
    pub fn await_frontier_captures(&self) {
        self.cache.await_frontier_captures();
    }

    /// Wakes admissions waiting for disk writes that read their slot in
    /// place to check their cancellation again; see
    /// [`ComponentTextCache::wake_write_waits`].
    pub fn wake_write_waits(&self) {
        self.cache.wake_write_waits();
    }

    /// Acquires a state for `prompt` with default options.
    pub fn acquire(&self, prompt: Vec<Token>) -> Result<PoolRequest<R>> {
        self.acquire_with(prompt, AcquireOptions::default())
    }

    /// Leases a state, reusing the longest retained prefix of the prompt
    /// from RAM or disk; past `cache_prefix_tokens` only while a fallback at
    /// or before that boundary remains. Returns an inactive request when
    /// `is_cancelled` fires while waiting.
    pub fn acquire_with(
        &self,
        prompt: Vec<Token>,
        options: AcquireOptions<R::PromptContext>,
    ) -> Result<PoolRequest<R>> {
        self.acquire_restoring(prompt, options, None)
    }

    /// [`acquire_with`](Self::acquire_with) whose restore runs its copies
    /// through `run_copies` when given and
    /// [`restores_beside_decode`](Self::restores_beside_decode), told how
    /// long they would stop the calling thread ([`RestoreRunner`]). A wait
    /// for a disk write runs through it whenever given, and then calls
    /// `is_cancelled` on the thread that runs it, not only on the caller's.
    pub fn acquire_restoring(
        &self,
        prompt: Vec<Token>,
        options: AcquireOptions<R::PromptContext>,
        run_copies: Option<RestoreRunner<'_>>,
    ) -> Result<PoolRequest<R>> {
        let AcquireOptions {
            sampling,
            is_cancelled,
            context,
            reuse_prompt,
            cache_prefix_tokens,
            shared_prefix_tokens,
            stop_at_eos,
            persist,
            capture,
            mut state,
            waited_checkpoint,
            lora,
        } = options;
        sampling.validate()?;
        if prompt.is_empty() {
            return Err(Error::invalid("text runner prompt must not be empty"));
        }
        if prompt.len() > self.validated.descriptor.max_context as usize {
            return Err(Error::length("text runner prompt exceeds model context"));
        }
        if cache_prefix_tokens > prompt.len() {
            return Err(Error::invalid("cache prefix exceeds prompt length"));
        }
        let Some(_admission) = self.admission.lock(is_cancelled.as_ref()) else {
            return Ok(PoolRequest::empty());
        };
        let Some(lease) = self.cache.acquire_claiming(
            &prompt,
            is_cancelled.as_ref(),
            context.clone(),
            reuse_prompt,
            cache_prefix_tokens,
            stop_at_eos,
            persist,
            run_copies,
            state.as_mut().map(|ticket| StateClaim {
                tokens: ticket.tokens,
                reservation: &mut ticket.reservation,
                pinned_slot: &mut ticket.pinned_slot,
            }),
            waited_checkpoint,
            capture,
            &lora,
        )?
        else {
            return Ok(PoolRequest::empty());
        };
        // What the session did not claim returns to the budget.
        drop(state);
        let request = ComponentRequest::new(
            self.validated.runner.clone(),
            self.validated.descriptor.capabilities,
            lease,
            prompt,
            &sampling,
            context.clone(),
            lora.clone(),
            cache_prefix_tokens,
            shared_prefix_tokens,
            self.cache.capacity() > 1,
            is_cancelled,
        )?;
        let mut request = PoolRequest::active(request);
        // A prompt diverging from a retained one after a long common prefix,
        // such as a new conversation under one system prompt, publishes a
        // checkpoint at the divergence, which later prompts sharing it
        // restore exactly instead of the nearest grid point. A divergence in
        // the last few tokens (an edited final message) is covered by the
        // request's own stable checkpoint already. A read-only request
        // shares none.
        if reuse_prompt && capture {
            let common =
                self.cache.cached_prefix_tokens(request.prompt(), context.as_deref(), &lora, true);
            if common >= request.prefill_position() + SHARED_BRANCH_MIN_TOKENS
                && (common + SHARED_CHECKPOINT_SLACK < request.prompt_tokens()
                    || (self.shared_prefix_max_boundaries != 0
                        && common >= self.shared_prefix_min_tokens
                        && common < request.prompt_tokens()))
            {
                request.share_checkpoint(common);
            }
        }
        Ok(request)
    }

    /// When a prompt repeats an idle live frontier's text, uses that
    /// frontier's tokens for it, so a different split of a previous answer
    /// does not lose the frontier (#1154, `AlignToLiveFrontier`). Moves
    /// `cache_prefix_tokens` with the rewrite, and image positions through
    /// [`PromptContext::realigned`](gufo_core::text::PromptContext::realigned)
    /// (Gufo #1539); `chat_template` allows whitespace the template trimmed
    /// from the edges of a reply. Only frontiers that ran `selection`
    /// ([`RequestLora::selection`], empty for stock) count (Gufo #1536).
    pub fn align_to_live_frontier(
        &self,
        prompt: &mut Vec<Token>,
        context: &mut Option<Arc<R::PromptContext>>,
        selection: &[u8],
        cache_prefix_tokens: &mut usize,
        chat_template: bool,
    ) -> bool {
        self.cache.align_to_live_frontier(
            prompt,
            context,
            cache_prefix_tokens,
            self.validated.descriptor.max_context as usize,
            chat_template,
            selection,
        )
    }
}
