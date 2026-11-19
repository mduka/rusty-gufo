//! The conformance check of runners that split prompt passes by layers
//! (`tests/support/layered_prefill_conformance.{hpp,cpp}`). Every runner
//! with a [scheduling profile](gufo_core::text::TextSchedulingProfile) must
//! pass it on real weights, for each loaded mode the profile covers. Runners
//! that keep a cancelled prompt's completed steps
//! (`partial_prefill_retention`) also pass [`check_prefill_cancellation`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gufo_core::sampling::{SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    Error, Result, TextDecodeSelection, TextExecutionPlanKind, TextModelRunner, Token,
};

use crate::pool::{AcquireOptions, PoolRequest, TextRunnerPool, TextRunnerRamCacheOptions};

/// One check of [`check_layered_prefill`].
#[derive(Debug, Clone)]
pub struct LayeredPrefillCase {
    /// Prefilled in passes of the profile's width, split by layers.
    pub prompt: Vec<Token>,
    /// The other request, decoding between the prompt's layer groups.
    pub decoder_prompt: Vec<Token>,
    /// Further requests decoding beside the first. With any, every decode
    /// step batches all unfinished decoders, alone and between the groups,
    /// as the scheduler does for a profile whose rounds are wider than one
    /// request; their lone reference is the same batches without the
    /// prompt.
    pub more_decoder_prompts: Vec<Vec<Token>>,
    pub prompt_output_tokens: usize,
    pub decoder_output_tokens: usize,
    /// Top log probabilities compared at every output position.
    pub top_logprobs: u32,
    /// Layer groups per pass; zero takes the profile's maximum.
    pub layer_groups: usize,
    /// Plans the cache's prompt checkpoints, as serving does, so passes may
    /// stop or capture there. Nothing is reused across runs.
    pub cache_prompt: bool,
}

impl Default for LayeredPrefillCase {
    fn default() -> Self {
        Self {
            prompt: Vec::new(),
            decoder_prompt: Vec::new(),
            more_decoder_prompts: Vec::new(),
            prompt_output_tokens: 4,
            decoder_output_tokens: 16,
            top_logprobs: 8,
            layer_groups: 0,
            cache_prompt: false,
        }
    }
}

#[derive(Default)]
struct Output {
    selections: Vec<TextDecodeSelection>,
    stopped: bool,
}

impl Output {
    fn unfinished(&self, limit: usize) -> bool {
        !self.stopped && self.selections.len() < limit
    }
}

fn acquire<R: TextModelRunner>(
    pool: &TextRunnerPool<R>,
    prompt: &[Token],
    sampling: &SamplingConfig,
    cache_prompt: bool,
) -> Result<PoolRequest<R>> {
    // Every run has a fresh pool and persists nothing, so it computes its
    // whole prompt.
    pool.acquire_with(
        prompt.to_vec(),
        AcquireOptions {
            sampling: sampling.clone(),
            reuse_prompt: cache_prompt,
            stop_at_eos: false,
            persist: false,
            ..AcquireOptions::default()
        },
    )
}

/// One decode step, until `limit` tokens or a stop.
fn step<R: TextModelRunner>(
    request: &mut PoolRequest<R>,
    output: &mut Output,
    limit: usize,
) -> Result<()> {
    if !output.unfinished(limit) {
        return Ok(());
    }
    let step = request.decode_step(limit - output.selections.len())?;
    output.selections.extend(step.selections);
    output.stopped = step.stop;
    Ok(())
}

/// The requests at `indices`, in order.
fn select<'a, R: TextModelRunner>(
    requests: &'a mut [PoolRequest<R>],
    indices: &[usize],
) -> Vec<&'a mut PoolRequest<R>> {
    requests
        .iter_mut()
        .enumerate()
        .filter(|(index, _)| indices.contains(index))
        .map(|(_, request)| request)
        .collect()
}

/// One step of every unfinished decoder, batched as the scheduler batches a
/// round.
fn step_all<R: TextModelRunner>(
    pool: &TextRunnerPool<R>,
    requests: &mut [PoolRequest<R>],
    outputs: &mut [Output],
    limit: usize,
) -> Result<()> {
    let active: Vec<usize> = (0..requests.len())
        .filter(|&index| outputs[index].unfinished(limit))
        .collect();
    if active.is_empty() {
        return Ok(());
    }
    let plan = pool.select_decode_plan(active.len())?;
    let capabilities = pool.descriptor().capabilities;
    if active.len() == 1
        || plan.kind != TextExecutionPlanKind::Batched
        || (capabilities.multi_token_decode && !capabilities.batched_multi_token_decode)
    {
        for &index in &active {
            step(&mut requests[index], &mut outputs[index], limit)?;
        }
        return Ok(());
    }
    if capabilities.batched_multi_token_decode {
        let budgets: Vec<usize> = active
            .iter()
            .map(|&index| limit - outputs[index].selections.len())
            .collect();
        let steps = pool.decode_batch(&mut select(requests, &active), &budgets, &plan)?;
        for (&index, step) in active.iter().zip(steps) {
            let step = step?;
            outputs[index].selections.extend(step.selections);
            outputs[index].stopped = step.stop;
        }
        return Ok(());
    }
    // Single-token decoders: select every lane, then advance them together.
    let mut advancing = Vec::new();
    for &index in &active {
        let selection = requests[index].select_next()?;
        if selection.stop {
            outputs[index].stopped = true;
            continue;
        }
        outputs[index].selections.push(selection);
        advancing.push(index);
    }
    match advancing.as_slice() {
        [] => {}
        [index] => requests[*index].advance()?,
        _ => {
            let plan = pool.select_decode_plan(advancing.len())?;
            for result in pool.advance_batch(&mut select(requests, &advancing), &plan)? {
                result?;
            }
        }
    }
    Ok(())
}

fn describe(logprobs: Option<&TokenLogprobs>) -> String {
    let Some(logprobs) = logprobs else {
        return "none".into();
    };
    let mut text = format!(
        "{}:{:?}",
        logprobs.selected.token, logprobs.selected.logprob
    );
    for entry in &logprobs.top {
        text += &format!(" {}:{:?}", entry.token, entry.logprob);
    }
    text
}

fn compare(name: &str, expected: &Output, actual: &Output, failures: &mut Vec<String>) {
    if expected.stopped != actual.stopped || expected.selections.len() != actual.selections.len() {
        failures.push(format!(
            "{name}: produced {} tokens, expected {}",
            actual.selections.len(),
            expected.selections.len()
        ));
    }
    for (index, (want, got)) in expected
        .selections
        .iter()
        .zip(&actual.selections)
        .enumerate()
    {
        // `{:?}` prints every bit of a log probability.
        let (want_logprobs, got_logprobs) = (
            describe(want.logprobs.as_ref()),
            describe(got.logprobs.as_ref()),
        );
        if want.token != got.token || want_logprobs != got_logprobs {
            failures.push(format!(
                "{name} token {index}: got {} [{got_logprobs}], expected {} [{want_logprobs}]",
                got.token, want.token
            ));
            return;
        }
    }
}

/// Runs `runner` through three fresh pools, greedily: the prompt alone, the
/// decoders alone, then the decoders decoding one step in each yield of the
/// prompt's layer-split passes. Returns every difference in tokens or log
/// probabilities against the lone runs; empty means bit-identical.
pub fn check_layered_prefill<R: TextModelRunner>(
    runner: &Arc<R>,
    test: &LayeredPrefillCase,
) -> Vec<String> {
    let Some(profile) = runner
        .scheduling_profile()
        .filter(|profile| profile.max_layer_groups >= 2)
    else {
        return vec!["the runner's scheduling profile does not split passes".into()];
    };
    if test.prompt.len() <= profile.pass_tokens {
        return vec!["the prompt must span more than one pass".into()];
    }
    match run(runner, test, profile.pass_tokens, profile.max_layer_groups) {
        Ok(failures) => failures,
        Err(error) => vec![format!("run failed: {}", error.message())],
    }
}

fn run<R: TextModelRunner>(
    runner: &Arc<R>,
    test: &LayeredPrefillCase,
    width: usize,
    max_layer_groups: usize,
) -> Result<Vec<String>> {
    let groups = if test.layer_groups == 0 {
        max_layer_groups
    } else {
        test.layer_groups
    };
    let sampling = SamplingConfig {
        temperature: 0.0,
        logprobs: Some(test.top_logprobs),
        ..SamplingConfig::default()
    };
    let prefill_all = |request: &mut PoolRequest<R>| -> Result<()> {
        while !request.prefill_complete() {
            request.prefill(width)?;
        }
        Ok(())
    };
    let finish = |request: &mut PoolRequest<R>, output: &mut Output, limit: usize| -> Result<()> {
        while output.unfinished(limit) {
            step(request, output, limit)?;
        }
        Ok(())
    };

    let mut prompt_alone = Output::default();
    {
        let pool = TextRunnerPool::new(runner.clone(), 1, None)?;
        let mut request = acquire(&pool, &test.prompt, &sampling, test.cache_prompt)?;
        prefill_all(&mut request)?;
        finish(&mut request, &mut prompt_alone, test.prompt_output_tokens)?;
    }
    let decoder_prompts: Vec<&[Token]> = std::iter::once(test.decoder_prompt.as_slice())
        .chain(test.more_decoder_prompts.iter().map(Vec::as_slice))
        .collect();
    let limit = test.decoder_output_tokens;
    let start_decoders = |pool: &TextRunnerPool<R>| -> Result<Vec<PoolRequest<R>>> {
        let mut decoders = Vec::new();
        for prompt in &decoder_prompts {
            let mut request = acquire(pool, prompt, &sampling, test.cache_prompt)?;
            prefill_all(&mut request)?;
            decoders.push(request);
        }
        Ok(decoders)
    };
    let unfinished = |outputs: &[Output]| outputs.iter().any(|o| o.unfinished(limit));
    let selections = |outputs: &[Output]| outputs.iter().map(|o| o.selections.len()).sum::<usize>();

    let mut decoders_alone: Vec<Output> =
        decoder_prompts.iter().map(|_| Output::default()).collect();
    {
        let pool = TextRunnerPool::new(runner.clone(), decoder_prompts.len(), None)?;
        let mut decoders = start_decoders(&pool)?;
        while unfinished(&decoders_alone) {
            step_all(&pool, &mut decoders, &mut decoders_alone, limit)?;
        }
    }

    let mut prompt_split = Output::default();
    let mut decoders_split: Vec<Output> =
        decoder_prompts.iter().map(|_| Output::default()).collect();
    let mut yields = 0;
    let yielded_tokens;
    {
        let pool = TextRunnerPool::new(runner.clone(), decoder_prompts.len() + 1, None)?;
        let mut decoders = start_decoders(&pool)?;
        step_all(&pool, &mut decoders, &mut decoders_split, limit)?;
        let before = selections(&decoders_split);
        let mut request = acquire(&pool, &test.prompt, &sampling, test.cache_prompt)?;
        let mut failure: Option<Error> = None;
        while !request.prefill_complete() {
            request.prefill_layered(width, groups, &mut || {
                yields += 1;
                if failure.is_none()
                    && let Err(error) = step_all(&pool, &mut decoders, &mut decoders_split, limit)
                {
                    failure = Some(error);
                }
            })?;
            if let Some(error) = failure.take() {
                return Err(error);
            }
        }
        yielded_tokens = selections(&decoders_split) - before;
        finish(&mut request, &mut prompt_split, test.prompt_output_tokens)?;
        while unfinished(&decoders_split) {
            step_all(&pool, &mut decoders, &mut decoders_split, limit)?;
        }
    }
    let mut failures = Vec::new();
    if yields == 0 {
        failures.push("the runner never yielded between layer groups".into());
    } else if yielded_tokens == 0 {
        failures.push("the decoder produced no token inside a yield".into());
    }
    compare("prompt", &prompt_alone, &prompt_split, &mut failures);
    for (index, (alone, split)) in decoders_alone.iter().zip(&decoders_split).enumerate() {
        compare(&format!("decoder {index}"), alone, split, &mut failures);
    }
    Ok(failures)
}

/// One check of [`check_prefill_cancellation`].
#[derive(Debug, Clone)]
pub struct PrefillCancellationCase {
    /// Longer than two passes of the profile's width.
    pub prompt: Vec<Token>,
    pub output_tokens: usize,
    /// Top log probabilities compared at every output position.
    pub top_logprobs: u32,
    /// Layer groups of the cancelled pass; zero takes the profile's maximum.
    pub layer_groups: usize,
}

impl Default for PrefillCancellationCase {
    fn default() -> Self {
        Self {
            prompt: Vec::new(),
            output_tokens: 8,
            top_logprobs: 8,
            layer_groups: 0,
        }
    }
}

/// A request that a client cancels by setting its flag.
fn acquire_cancellable<R: TextModelRunner>(
    pool: &TextRunnerPool<R>,
    prompt: &[Token],
    sampling: &SamplingConfig,
    cancelled: Option<&Arc<AtomicBool>>,
) -> Result<PoolRequest<R>> {
    let is_cancelled = cancelled.map(|flag| {
        let flag = flag.clone();
        Arc::new(move || flag.load(Ordering::SeqCst)) as gufo_core::text::CancellationCheck
    });
    pool.acquire_with(
        prompt.to_vec(),
        AcquireOptions {
            sampling: sampling.clone(),
            is_cancelled,
            reuse_prompt: true,
            stop_at_eos: false,
            persist: false,
            ..AcquireOptions::default()
        },
    )
}

/// Runs `runner` greedily through fresh pools of one state without the RAM
/// cache, so no planned checkpoint splits a pass and only the live frontier
/// a cancellation keeps can serve a later request: the prompt alone; then a
/// request whose first pass completes and whose client cancels inside the
/// second pass, between two of its layer groups, followed by the same
/// prompt again; then the cancelled request followed by exactly the prompt
/// it kept. A runner that rolls back (`prefill_rollback`) keeps
/// the first pass and the cancelled step ends at once; one that finishes
/// its steps keeps both passes and the request ends before the third. The
/// resent prompt continues the kept frontier, and its tokens and log
/// probabilities are those of the uncancelled run bit for bit; the kept
/// prompt answers as it does alone, whether the runner decodes from the
/// kept frontier or, without a next token there, recomputes its tail.
/// Returns every difference; empty means the runner passed.
pub fn check_prefill_cancellation<R: TextModelRunner>(
    runner: &Arc<R>,
    test: &PrefillCancellationCase,
) -> Vec<String> {
    let Some(profile) = runner
        .scheduling_profile()
        .filter(|profile| profile.max_layer_groups >= 2)
    else {
        return vec!["the runner's scheduling profile does not split passes".into()];
    };
    if test.prompt.len() <= 2 * profile.pass_tokens {
        return vec!["the prompt must span more than two passes".into()];
    }
    let capabilities = runner.descriptor().capabilities;
    if !capabilities.partial_prefill_retention {
        return vec!["the runner does not retain partial prefills".into()];
    }
    let groups = if test.layer_groups == 0 {
        profile.max_layer_groups
    } else {
        test.layer_groups
    };
    let width = profile.pass_tokens;
    let kept = if capabilities.prefill_rollback {
        width
    } else {
        2 * width
    };
    match run_cancellation(runner, test, width, groups, kept) {
        Ok(failures) => failures,
        Err(error) => vec![format!("run failed: {}", error.message())],
    }
}

fn run_cancellation<R: TextModelRunner>(
    runner: &Arc<R>,
    test: &PrefillCancellationCase,
    width: usize,
    groups: usize,
    kept: usize,
) -> Result<Vec<String>> {
    let sampling = SamplingConfig {
        temperature: 0.0,
        logprobs: Some(test.top_logprobs),
        ..SamplingConfig::default()
    };
    let limit = test.output_tokens;
    let complete = |request: &mut PoolRequest<R>| -> Result<Output> {
        while !request.prefill_complete() {
            request.prefill(width)?;
        }
        let mut output = Output::default();
        while output.unfinished(limit) {
            step(request, &mut output, limit)?;
        }
        Ok(output)
    };
    let pool = || {
        TextRunnerPool::with_ram_cache(
            runner.clone(),
            1,
            None,
            TextRunnerRamCacheOptions {
                enabled: false,
                ..TextRunnerRamCacheOptions::default()
            },
        )
    };
    let alone = |prompt: &[Token]| -> Result<Output> {
        let pool = pool()?;
        let mut request = acquire_cancellable(&pool, prompt, &sampling, None)?;
        let output = complete(&mut request)?;
        request.invalidate();
        Ok(output)
    };
    let mut failures = Vec::new();
    // The cancelled request: one complete pass, then the client cancels in
    // the next pass's first yield.
    let cancel = |pool: &TextRunnerPool<R>, failures: &mut Vec<String>| -> Result<()> {
        let flag = Arc::new(AtomicBool::new(false));
        let mut request = acquire_cancellable(pool, &test.prompt, &sampling, Some(&flag))?;
        let first = request.prefill(width)?;
        if first.consumed_tokens != width || first.decode_ready {
            failures.push(format!(
                "the first pass consumed {} tokens, expected {width}",
                first.consumed_tokens
            ));
        }
        let mut yields = 0;
        let mut outcome = Ok(());
        while outcome.is_ok() && !request.prefill_complete() {
            outcome = request
                .prefill_layered(width, groups, &mut || {
                    yields += 1;
                    flag.store(true, Ordering::SeqCst);
                })
                .map(|_| ());
        }
        match outcome {
            Err(error) if error.message() == "generation cancelled" => {}
            Err(error) => {
                failures.push(format!("the cancelled prefill failed: {}", error.message()))
            }
            Ok(()) => failures.push("the cancelled prefill ran to the prompt's end".into()),
        }
        if yields == 0 {
            failures.push("the cancelled pass never yielded between layer groups".into());
        }
        if request.prefill_position() != kept {
            failures.push(format!(
                "the cancelled request stands at {}, expected {kept}",
                request.prefill_position()
            ));
        }
        request.cancel();
        Ok(())
    };
    let expected = alone(&test.prompt)?;
    {
        let pool = pool()?;
        cancel(&pool, &mut failures)?;
        let mut resent = acquire_cancellable(&pool, &test.prompt, &sampling, None)?;
        if resent.cached_prompt_tokens() != kept {
            failures.push(format!(
                "the resent prompt reused {} tokens, expected {kept}",
                resent.cached_prompt_tokens()
            ));
        }
        let output = complete(&mut resent)?;
        resent.invalidate();
        compare("resent prompt", &expected, &output, &mut failures);
    }
    let prefix = &test.prompt[..kept];
    let expected = alone(prefix)?;
    {
        let pool = pool()?;
        cancel(&pool, &mut failures)?;
        let mut resent = acquire_cancellable(&pool, prefix, &sampling, None)?;
        let output = complete(&mut resent)?;
        resent.invalidate();
        compare("kept prompt", &expected, &output, &mut failures);
    }
    Ok(failures)
}
