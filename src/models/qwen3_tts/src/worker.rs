//! The GPU worker of continuous batching (Gufo #1808, `SynthesisHipRuntime`'s
//! `GenerateBatchedGpu` and `RunBatches`): one thread owns the synthesizer
//! and advances up to [`MAX_BATCH_SLOTS`] requests by one frame per step,
//! the talker and the code predictor batched across them
//! ([`crate::talker`]), each slot with its own caches, sampling, random
//! engine and speech-decoder history, so that every request gets the codes
//! and audio it gets alone. A lone request takes the single-request kernels.
//!
//! Callers queue their request (at most [`MAXIMUM_QUEUED_JOBS`] wait for a
//! slot) and wait on it. The worker hands them streamed chunks and the
//! outcome, and wakes each waiting caller once per step (an admission or a
//! frame), where the caller runs its cancellation check: the check runs
//! only on the caller's thread, since it may read what the caller's audio
//! sink writes. Gufo's callers poll every 10 ms instead. A request
//! cancelled while it waits for a slot ends at the next step.
//!
//! Extra slots allocate when admitted and are freed when the worker idles,
//! so the memory at rest equals a single request's.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use gufo_ext_tts::{AudioSink, SamplingOptions, SynthesisRequest, SynthesisResult};

use crate::decoder::SpeechDecoder;
use crate::sampling::Mt19937;
use crate::synthesis::{
    CANCELLED, INVALID_FRAMES, NativePrompt, PromptTokens, Synthesizer, next_stream_chunk_frames,
};
use crate::talker::{MAX_BATCH_SLOTS, TalkerGenerationOutput, TalkerPrefillOutput};

/// Requests waiting for a slot beyond the running ones
/// (`kMaximumQueuedJobs`, the service gate's bound).
pub(crate) const MAXIMUM_QUEUED_JOBS: usize = 16;

const QUEUE_FULL: &str = "audio request queue is full";
const CANCELLED_WHILE_QUEUED: &str = "audio request cancelled while queued";
const STREAM_CANCELLED: &str = "Qwen3-TTS audio stream cancelled";
const WORKER_FAILED: &str = "Qwen3-TTS batch worker failed";

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One request between its caller and the worker (`BatchJob`).
struct Job {
    request: SynthesisRequest,
    tokens: PromptTokens,
    streaming: bool,
    state: Mutex<JobState>,
    changed: Condvar,
    /// The caller's audio sink refused a chunk.
    stream_aborted: AtomicBool,
    /// The caller's cancellation check fired.
    cancel_requested: AtomicBool,
}

#[derive(Default)]
struct JobState {
    chunks: VecDeque<Vec<f32>>,
    done: bool,
    outcome: Option<Result<SynthesisResult, String>>,
    /// Worker steps since the job was queued; each wakes the caller.
    steps: u64,
}

impl Job {
    fn cancelled(&self) -> bool {
        self.stream_aborted.load(Ordering::Acquire) || self.cancel_requested.load(Ordering::Acquire)
    }

    /// Why a cancelled job ends.
    fn cancel_message(&self) -> &'static str {
        if self.stream_aborted.load(Ordering::Acquire) { STREAM_CANCELLED } else { CANCELLED }
    }

    fn done(&self) -> bool {
        lock(&self.state).done
    }

    fn push_chunk(&self, samples: Vec<f32>) {
        lock(&self.state).chunks.push_back(samples);
        self.changed.notify_one();
    }

    /// The first outcome counts.
    fn finish(&self, outcome: Result<SynthesisResult, String>) {
        {
            let mut state = lock(&self.state);
            if state.done {
                return;
            }
            state.done = true;
            state.outcome = Some(outcome);
        }
        self.changed.notify_one();
    }

    fn fail(&self, message: impl Into<String>) {
        self.finish(Err(message.into()));
    }

    /// The worker took a step: the caller checks its cancellation.
    fn step(&self) {
        lock(&self.state).steps += 1;
        self.changed.notify_one();
    }
}

struct Queue {
    pending: VecDeque<Arc<Job>>,
    stopping: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// The worker thread and its queue.
pub(crate) struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Starts the worker that owns `synthesizer`.
    pub(crate) fn start(synthesizer: Synthesizer) -> Result<Self, String> {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { pending: VecDeque::new(), stopping: false }),
            ready: Condvar::new(),
        });
        let worker_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("qwen3-tts-batch".into())
            .spawn(move || serve(&worker_shared, synthesizer))
            .map_err(|error| format!("cannot start the Qwen3-TTS batch worker: {error}"))?;
        Ok(Self { shared, thread: Some(thread) })
    }

    /// `GenerateBatchedGpu`: queues the tokenized request and waits for its
    /// chunks and outcome, handing chunks to `on_audio` and checking
    /// `is_cancelled` at every step of the worker, on this thread.
    pub(crate) fn synthesize(
        &self,
        request: &SynthesisRequest,
        tokens: PromptTokens,
        mut on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String> {
        let job = Arc::new(Job {
            request: request.clone(),
            tokens,
            streaming: on_audio.is_some(),
            state: Mutex::new(JobState::default()),
            changed: Condvar::new(),
            stream_aborted: AtomicBool::new(false),
            cancel_requested: AtomicBool::new(false),
        });
        {
            // The service gate's bound and refusal, which a concurrent model
            // bypasses.
            let mut queue = lock(&self.shared.queue);
            if queue.pending.len() >= MAXIMUM_QUEUED_JOBS {
                return Err(QUEUE_FULL.into());
            }
            queue.pending.push_back(job.clone());
        }
        self.shared.ready.notify_one();
        let _waiting = Waiting { worker: self, job: &job };

        let mut sample_count = 0usize;
        let mut stream_error = None;
        let mut seen_steps = 0;
        let outcome = loop {
            let (chunks, outcome) = {
                let state = lock(&job.state);
                let mut state = job
                    .changed
                    .wait_while(state, |state| {
                        state.chunks.is_empty() && !state.done && state.steps == seen_steps
                    })
                    .unwrap_or_else(PoisonError::into_inner);
                seen_steps = state.steps;
                let outcome = if state.done { state.outcome.take() } else { None };
                (std::mem::take(&mut state.chunks), outcome)
            };
            if let Some(sink) = on_audio.as_deref_mut() {
                for samples in &chunks {
                    if job.stream_aborted.load(Ordering::Acquire) {
                        break;
                    }
                    if !sink(samples) {
                        stream_error = Some(STREAM_CANCELLED);
                        job.stream_aborted.store(true, Ordering::Release);
                        break;
                    }
                    sample_count += samples.len();
                }
            }
            if let Some(outcome) = outcome {
                break outcome;
            }
            if is_cancelled() {
                self.withdraw(&job);
            }
        };
        if let Some(error) = stream_error {
            return Err(error.into());
        }
        let mut result = outcome?;
        if job.streaming {
            result.sample_count = sample_count;
        }
        Ok(result)
    }
}

impl Worker {
    /// Asks the worker to end `job` at its next step; a job still waiting
    /// for a slot ends here instead of waiting for one to free up.
    fn withdraw(&self, job: &Arc<Job>) {
        job.cancel_requested.store(true, Ordering::Release);
        let dequeued = {
            let mut queue = lock(&self.shared.queue);
            let position = queue.pending.iter().position(|queued| Arc::ptr_eq(queued, job));
            position.and_then(|position| queue.pending.remove(position)).is_some()
        };
        if dequeued {
            job.fail(CANCELLED_WHILE_QUEUED);
        }
    }
}

/// A caller waiting for its job: should it leave before the job ends (its
/// audio sink panicked), the job is withdrawn rather than run for nobody.
struct Waiting<'a> {
    worker: &'a Worker,
    job: &'a Arc<Job>,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if !self.job.done() {
            self.worker.withdraw(self.job);
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        lock(&self.shared.queue).stopping = true;
        self.shared.ready.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Runs the batches. A panic inside them fails every request the worker
/// holds instead of leaving its callers waiting, and the worker starts
/// again with every slot free.
fn serve(shared: &Shared, mut synthesizer: Synthesizer) {
    let mut owned = Vec::new();
    loop {
        let run = catch_unwind(AssertUnwindSafe(|| {
            run_batches(shared, &mut synthesizer, &mut owned);
        }));
        let Err(panic) = run else {
            return;
        };
        let message = panic
            .downcast_ref::<&str>()
            .map(|text| (*text).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| WORKER_FAILED.into());
        let (talker, decoder) = synthesizer.talker_and_decoder();
        for slot in 0..MAX_BATCH_SLOTS {
            decoder.release_slot(slot);
        }
        talker.release_extra_slots();
        decoder.release_extra_slots();
        for job in owned.drain(..) {
            job.fail(message.clone());
        }
    }
}

/// A request in a slot (`ActiveSlot`).
struct ActiveSlot {
    index: usize,
    job: Arc<Job>,
    prompt: NativePrompt,
    current: TalkerPrefillOutput,
    generated: TalkerGenerationOutput,
    /// One engine for the talker and the predictor, as alone.
    random: Mt19937,
    generated_first_codes: Vec<u8>,
    /// The reference codes, then the generated ones, for the decoder.
    stream_codes: Vec<u32>,
    step: usize,
    trailing_rows: usize,
    reference_frames: usize,
    decoded_frames: usize,
    emitted_frames: usize,
}

/// Which slots hold a request, and which of those stream.
struct SlotTable {
    count: usize,
    in_use: [bool; MAX_BATCH_SLOTS],
    streaming: [bool; MAX_BATCH_SLOTS],
}

impl SlotTable {
    fn free(&self) -> Option<usize> {
        (0..self.count).find(|&slot| !self.in_use[slot])
    }

    fn release(&mut self, slot: usize) {
        self.in_use[slot] = false;
        self.streaming[slot] = false;
    }
}

/// The model dimensions the loop needs.
#[derive(Clone, Copy)]
struct Dimensions {
    vocab: usize,
    hidden: usize,
    groups: usize,
    eos: u32,
}

/// Wakes every caller the worker holds or that waits for a slot.
fn notify_waiting(shared: &Shared, owned: &[Arc<Job>]) {
    for job in owned {
        job.step();
    }
    for job in &lock(&shared.queue).pending {
        job.step();
    }
}

/// `RunBatches`: admits queued requests into free slots, then advances
/// every slot by one frame, until the worker stops with nothing to do.
fn run_batches(shared: &Shared, synthesizer: &mut Synthesizer, owned: &mut Vec<Arc<Job>>) {
    let count = MAX_BATCH_SLOTS.min((synthesizer.maximum_context_tokens() / 2).max(1));
    let talker = &synthesizer.talker_and_decoder().0.config().talker;
    let dimensions = Dimensions {
        vocab: talker.vocab_size as usize,
        hidden: talker.hidden_size as usize,
        groups: talker.num_code_groups as usize,
        eos: talker.codec_eos_token_id,
    };
    let mut table =
        SlotTable { count, in_use: [false; MAX_BATCH_SLOTS], streaming: [false; MAX_BATCH_SLOTS] };
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(count);
    loop {
        if active.is_empty() {
            let idle = {
                let queue = lock(&shared.queue);
                queue.pending.is_empty() && !queue.stopping
            };
            if idle {
                let (talker, decoder) = synthesizer.talker_and_decoder();
                talker.release_extra_slots();
                decoder.release_extra_slots();
            }
        }
        let admitted: Vec<Arc<Job>> = {
            let mut queue = lock(&shared.queue);
            if active.is_empty() {
                queue = shared
                    .ready
                    .wait_while(queue, |queue| !queue.stopping && queue.pending.is_empty())
                    .unwrap_or_else(PoisonError::into_inner);
                if queue.stopping && queue.pending.is_empty() {
                    return;
                }
            }
            let admitted = (count - active.len()).min(queue.pending.len());
            queue.pending.drain(..admitted).collect()
        };
        owned.retain(|job| !job.done());
        owned.extend(admitted.iter().cloned());
        for job in admitted {
            if let Some(slot) = admit(synthesizer, job, &mut table, dimensions) {
                active.push(slot);
            }
            notify_waiting(shared, owned);
        }
        if active.is_empty() {
            continue;
        }
        step(synthesizer, &mut active, &mut table, dimensions);
        notify_waiting(shared, owned);
    }
}

/// Builds a request's prompt and prefills it into a free slot, or ends it.
fn admit(
    synthesizer: &mut Synthesizer,
    job: Arc<Job>,
    table: &mut SlotTable,
    dimensions: Dimensions,
) -> Option<ActiveSlot> {
    if job.cancelled() {
        job.fail(CANCELLED);
        return None;
    }
    let request = &job.request;
    if request.max_new_tokens == 0 {
        job.fail("Qwen3-TTS generation prompt is invalid");
        return None;
    }
    if !request.sampling.is_valid() {
        job.fail("Qwen3-TTS sampling options are invalid");
        return None;
    }
    let prompt = synthesizer.build_prompt(request, &job.tokens).and_then(|prompt| {
        synthesizer.fits_context(&prompt.talker, request.max_new_tokens).map(|()| prompt)
    });
    let prompt = match prompt {
        Ok(prompt) => prompt,
        Err(error) => {
            job.fail(error);
            return None;
        }
    };
    if job.cancelled() {
        job.fail(CANCELLED);
        return None;
    }
    let Some(index) = table.free() else {
        job.fail(WORKER_FAILED);
        return None;
    };
    let current = synthesizer.talker_and_decoder().0.prefill_slot(
        index,
        &prompt.talker.embeddings,
        prompt.talker.tokens,
    );
    let current = match current {
        Ok(current) => current,
        Err(error) => {
            job.fail(error);
            return None;
        }
    };
    table.in_use[index] = true;
    table.streaming[index] = job.streaming;
    let reference_frames =
        if prompt.prepend_reference_audio { prompt.reference_codes.frames } else { 0 };
    let stream_codes =
        if reference_frames != 0 { prompt.reference_codes.codes.clone() } else { Vec::new() };
    Some(ActiveSlot {
        index,
        random: Mt19937::new(request.sampling.seed),
        generated_first_codes: vec![0; dimensions.vocab],
        generated: TalkerGenerationOutput {
            codes: Vec::with_capacity(request.max_new_tokens * dimensions.groups),
            frames: 0,
            code_groups: dimensions.groups,
        },
        trailing_rows: prompt.talker.trailing_text.len() / dimensions.hidden,
        reference_frames,
        stream_codes,
        step: 0,
        decoded_frames: 0,
        emitted_frames: 0,
        current,
        prompt,
        job,
    })
}

/// Ends a slot's request with `outcome` and frees the slot.
fn end(
    decoder: &mut SpeechDecoder,
    table: &mut SlotTable,
    slot: &ActiveSlot,
    outcome: Result<SynthesisResult, String>,
) {
    decoder.release_slot(slot.index);
    table.release(slot.index);
    slot.job.finish(outcome);
}

/// One frame of every active slot: each slot's first code (or its end),
/// the batched code predictor, streamed chunks and finished slots, then the
/// batched talker step of the slots that continue.
fn step(
    synthesizer: &mut Synthesizer,
    active: &mut Vec<ActiveSlot>,
    table: &mut SlotTable,
    dimensions: Dimensions,
) {
    // 1. Cancellations, and each slot's next first code.
    let mut first_codes = Vec::with_capacity(active.len());
    let mut surviving = Vec::with_capacity(active.len());
    for mut slot in active.drain(..) {
        let (talker, decoder) = synthesizer.talker_and_decoder();
        if slot.job.cancelled() {
            let message = slot.job.cancel_message();
            end(decoder, table, &slot, Err(message.into()));
            continue;
        }
        let sampling = slot.job.request.sampling;
        let code = talker.select_main_token(
            &slot.current.logits,
            &slot.generated_first_codes,
            slot.step,
            &sampling,
            &mut slot.random,
        );
        match code {
            Err(error) => end(decoder, table, &slot, Err(error)),
            Ok(code) if code == dimensions.eos => {
                finalize(synthesizer, &mut slot, table.streaming[0]);
                table.release(slot.index);
            }
            Ok(code) => {
                slot.generated_first_codes[code as usize] = 1;
                first_codes.push(code);
                surviving.push(slot);
            }
        }
    }
    *active = surviving;
    if active.is_empty() {
        return;
    }

    // 2. The code predictor across every slot.
    let indices: Vec<usize> = active.iter().map(|slot| slot.index).collect();
    let samplings: Vec<SamplingOptions> =
        active.iter().map(|slot| slot.job.request.sampling).collect();
    let predicted = {
        let mut hiddens = Vec::with_capacity(active.len());
        let mut randoms = Vec::with_capacity(active.len());
        for slot in active.iter_mut() {
            hiddens.push(&slot.current.last_hidden[..]);
            randoms.push(&mut slot.random);
        }
        synthesizer.talker_and_decoder().0.predict_code_frames_batch(
            &indices,
            &hiddens,
            &first_codes,
            &samplings,
            &mut randoms,
        )
    };
    let frames = match predicted {
        Ok(frames) => frames,
        Err(error) => {
            let decoder = synthesizer.talker_and_decoder().1;
            for slot in active.drain(..) {
                end(decoder, table, &slot, Err(error.clone()));
            }
            return;
        }
    };

    // 3. The frames, streamed chunks, and the slots that end here.
    let mut continuing = Vec::with_capacity(active.len());
    let mut continuing_frames = Vec::with_capacity(active.len());
    for (mut slot, frame) in active.drain(..).zip(frames) {
        slot.generated.codes.extend_from_slice(&frame);
        slot.generated.frames += 1;
        if slot.job.streaming {
            let decoder = synthesizer.talker_and_decoder().1;
            if let Err(error) = emit_stream_chunk(decoder, &mut slot, false) {
                end(decoder, table, &slot, Err(error));
                continue;
            }
        }
        if slot.step + 1 == slot.job.request.max_new_tokens {
            finalize(synthesizer, &mut slot, table.streaming[0]);
            table.release(slot.index);
            continue;
        }
        if slot.job.cancelled() {
            let message = slot.job.cancel_message();
            end(synthesizer.talker_and_decoder().1, table, &slot, Err(message.into()));
            continue;
        }
        continuing.push(slot);
        continuing_frames.push(frame);
    }
    *active = continuing;
    if active.is_empty() {
        return;
    }

    // 4. One talker step across the slots that continue.
    let indices: Vec<usize> = active.iter().map(|slot| slot.index).collect();
    let frames: Vec<&[u32]> = continuing_frames.iter().map(Vec::as_slice).collect();
    let hidden = dimensions.hidden;
    let texts: Vec<&[f32]> = active
        .iter()
        .map(|slot| {
            let prompt = &slot.prompt.talker;
            if slot.step < slot.trailing_rows {
                &prompt.trailing_text[slot.step * hidden..(slot.step + 1) * hidden]
            } else {
                &prompt.tts_pad[..]
            }
        })
        .collect();
    let decoded =
        synthesizer.talker_and_decoder().0.decode_code_frames_batch(&indices, &frames, &texts);
    match decoded {
        Ok(outputs) => {
            for (slot, output) in active.iter_mut().zip(outputs) {
                slot.current = output;
                slot.step += 1;
            }
        }
        Err(error) => {
            let decoder = synthesizer.talker_and_decoder().1;
            for slot in active.drain(..) {
                end(decoder, table, &slot, Err(error.clone()));
            }
        }
    }
}

/// `EmitStreamChunk`: decodes a slot's pending frames into its stream once
/// they reach the chunk schedule (all of them when `flush`).
fn emit_stream_chunk(
    decoder: &mut SpeechDecoder,
    slot: &mut ActiveSlot,
    flush: bool,
) -> Result<(), String> {
    let pending = slot.generated.frames - slot.emitted_frames;
    if pending == 0 || (!flush && pending < next_stream_chunk_frames(slot.emitted_frames)) {
        return Ok(());
    }
    if slot.job.cancelled() {
        return Err(slot.job.cancel_message().into());
    }
    slot.stream_codes.truncate(slot.reference_frames * 16);
    slot.stream_codes.extend_from_slice(&slot.generated.codes);
    let frames = slot.reference_frames + slot.generated.frames;
    let first_reference = slot.decoded_frames == 0 && slot.reference_frames != 0;
    let audio = if first_reference {
        decoder.decode_after_reference_slot(
            slot.index,
            &slot.stream_codes,
            frames,
            slot.reference_frames,
        )?
    } else {
        decoder.decode_incremental_slot(
            slot.index,
            &slot.stream_codes,
            frames,
            slot.decoded_frames,
        )?
    };
    slot.decoded_frames = frames;
    slot.emitted_frames = slot.generated.frames;
    slot.job.push_chunk(audio.samples);
    Ok(())
}

/// `FinalizeSlot`: ends a slot's request with its last chunk, or with its
/// whole audio; the caller frees the slot.
fn finalize(synthesizer: &mut Synthesizer, slot: &mut ActiveSlot, slot0_streaming: bool) {
    let outcome = finalize_outcome(synthesizer, slot, slot0_streaming);
    slot.job.finish(outcome);
}

fn finalize_outcome(
    synthesizer: &mut Synthesizer,
    slot: &mut ActiveSlot,
    slot0_streaming: bool,
) -> Result<SynthesisResult, String> {
    let decoder = synthesizer.talker_and_decoder().1;
    if slot.job.cancelled() {
        decoder.release_slot(slot.index);
        return Err(slot.job.cancel_message().into());
    }
    let generated = &slot.generated;
    if generated.frames == 0
        || generated.code_groups != 16
        || generated.codes.len() != generated.frames * generated.code_groups
    {
        decoder.release_slot(slot.index);
        return Err(INVALID_FRAMES.into());
    }
    if slot.job.streaming {
        let emitted = emit_stream_chunk(decoder, slot, true);
        decoder.release_slot(slot.index);
        emitted?;
        return Ok(SynthesisResult {
            sample_rate: 24000,
            code_groups: slot.generated.code_groups as u32,
            samples: Vec::new(),
            codes: slot.generated.codes.iter().map(|&code| code as i32).collect(),
            sample_count: 0,
        });
    }
    // A buffered request decodes at once on this thread: with slot 0's
    // history unless a stream holds it, so buffered Base ICL bursts need no
    // histories of their own.
    let decode_slot = if slot0_streaming { slot.index } else { 0 };
    let decoded = synthesizer.decode_slot(&slot.prompt, &slot.generated, decode_slot);
    synthesizer.talker_and_decoder().1.release_slot(decode_slot);
    decoded
}
