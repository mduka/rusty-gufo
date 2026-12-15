//! A leased request's public operations: checkpoint sharing, prefill,
//! decode, commit and cancellation (`TextRunnerPool::Request`).

use super::*;

impl<R: TextModelRunner> PoolRequest<R> {
    pub(super) fn empty() -> Self {
        Self { inner: None }
    }

    pub(super) fn active(request: ComponentRequest<R>) -> Self {
        Self { inner: Some(Box::new(request)) }
    }

    fn inner_mut(&mut self) -> Result<&mut ComponentRequest<R>> {
        self.inner.as_deref_mut().ok_or_else(empty_request)
    }

    pub fn is_active(&self) -> bool {
        self.inner.is_some()
    }

    pub fn cache_hit(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.cache_hit())
    }

    pub fn cache_lookup(&self) -> ContinuationLookup {
        self.inner.as_ref().map_or_else(ContinuationLookup::default, |i| i.cache_lookup())
    }

    pub fn cached_prompt_tokens(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.cached_prompt_tokens())
    }

    pub fn cache_restore_bytes(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.cache_restore_bytes())
    }

    pub fn cache_restore_ms(&self) -> f64 {
        self.inner.as_ref().map_or(0.0, |i| i.cache_restore_ms())
    }

    pub fn cache_disk_hit(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.cache_disk_hit())
    }

    /// The component cache's report of this request
    /// (`usage.gufo.component_cache`); `None` while a capture holds the
    /// lease.
    pub fn component_cache_metrics(&self) -> Option<ComponentCacheMetrics> {
        self.inner.as_ref()?.component_cache_metrics()
    }

    pub fn prompt_tokens(&self) -> usize {
        self.prompt().len()
    }

    /// The prompt this request prefills.
    pub fn prompt(&self) -> &[Token] {
        self.inner.as_ref().map_or(&[], |i| i.prompt())
    }

    /// The prompt's context (images, input identity), if any.
    pub fn prompt_context(&self) -> Option<&R::PromptContext> {
        self.inner.as_ref()?.prompt_context()
    }

    /// The session's shared-state account (Gufo #715), or `None`.
    pub fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.inner.as_ref()?.state_account()
    }

    /// Prompt tokens already in the model state, restored or prefilled.
    pub fn prefill_position(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.prefill_position())
    }

    /// The input identity of the prompt's first `token_count` tokens.
    pub fn input_identity(&self, token_count: usize) -> &[u8] {
        self.inner.as_ref().map_or(&[], |i| i.input_identity(token_count))
    }

    /// Lets another request reuse this prompt's first `common_tokens`: the
    /// position, at most that, where this request publishes a RAM
    /// checkpoint before prefilling past it, reusing a planned checkpoint
    /// within [`SHARED_CHECKPOINT_SLACK`] tokens. Zero when this request is
    /// past that position. Other requests depend on it, waiting now or
    /// arriving later, so it is retained with continuation priority rather
    /// than as an optional copy.
    pub fn share_checkpoint(&mut self, common_tokens: usize) -> usize {
        self.inner.as_mut().map_or(0, |i| i.share_checkpoint(common_tokens))
    }

    pub fn prefill_complete(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.prefill_complete())
    }

    /// Captures the prompt snapshot now if it is due, and waits for it.
    pub fn capture_prompt_snapshot(&mut self) {
        if let Some(inner) = self.inner.as_mut() {
            inner.capture_prompt_snapshot(true);
        }
    }

    /// Starts a due capture and polls it without blocking other requests;
    /// true once no capture is outstanding.
    pub fn prepare_prompt_snapshot(&mut self) -> bool {
        self.inner.as_mut().is_none_or(|i| i.prepare_prompt_snapshot())
    }

    /// A capture holds the request's state until
    /// [`prepare_prompt_snapshot`](Self::prepare_prompt_snapshot) collects
    /// it; selections need it back first.
    pub fn capture_held(&self) -> bool {
        self.inner.as_ref().is_some_and(|inner| inner.capture_held())
    }

    pub fn snapshot_pending(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.snapshot_pending())
    }

    pub fn preview_first_token(&mut self) -> Result<Option<TextDecodeSelection>> {
        match self.inner.as_mut() {
            Some(inner) => inner.preview_first_token(),
            None => Ok(None),
        }
    }

    pub fn prepare_batch_execution(&mut self) -> Result<()> {
        self.inner_mut()?.prepare_batch_execution()
    }

    pub fn prefill(&mut self, max_input_tokens: usize) -> Result<TextPrefillStep> {
        self.prefill_layered(max_input_tokens, 1, &mut || {})
    }

    /// [`prefill`](Self::prefill) for a runner whose scheduling profile
    /// allows layer groups: the pass may split into at most `layer_groups`
    /// layer groups, and
    /// `yield_round` runs between them (`Prefill(budget, layer_groups,
    /// yield)`). The runner has returned when it runs, so it may step other
    /// requests; it must not touch this one.
    pub fn prefill_layered(
        &mut self,
        max_input_tokens: usize,
        layer_groups: usize,
        yield_round: &mut dyn FnMut(),
    ) -> Result<TextPrefillStep> {
        self.inner_mut()?.prefill_layered(max_input_tokens, layer_groups, yield_round)
    }

    pub fn select_next(&mut self) -> Result<TextDecodeSelection> {
        self.inner_mut()?.select_next()
    }

    pub fn advance(&mut self) -> Result<()> {
        self.inner_mut()?.advance()
    }

    pub fn decode_step(&mut self, max_tokens: usize) -> Result<TextDecodeStep> {
        self.inner_mut()?.decode_step(max_tokens)
    }

    /// The sampler has a constraint and draws no random numbers
    /// ([`TextRunnerCapabilities::constrained_multi_token_decode`]); false
    /// without a request.
    pub fn greedy_constrained(&self) -> bool {
        self.inner.as_ref().is_some_and(|inner| inner.greedy_constrained())
    }

    /// The text the runner's pieces hold back
    /// ([`TextModelRunner::held_text`]), counting a selected token not
    /// advanced yet; empty without a request.
    pub fn held_text(&self) -> Result<Vec<u8>> {
        self.inner.as_ref().map_or_else(|| Ok(Vec::new()), |inner| inner.held_text())
    }

    /// Publishes a reusable continuation boundary: the immutable prompt
    /// frontier and the final live state.
    pub fn commit(&mut self) -> Result<CommitMetrics> {
        self.inner.take().ok_or_else(empty_request)?.commit()
    }

    /// Releases a cancelled request, keeping only completed model work and an
    /// already captured prompt snapshot. Neither advances nor samples.
    pub fn cancel(&mut self) -> CommitMetrics {
        self.inner.take().map_or_else(CommitMetrics::default, |i| i.cancel())
    }

    /// Discards the request's state.
    pub fn invalidate(&mut self) {
        if let Some(mut inner) = self.inner.take() {
            inner.invalidate();
        }
    }
}
