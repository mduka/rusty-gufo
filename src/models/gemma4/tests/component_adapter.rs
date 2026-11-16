//! The component-cache adapter on real weights (the extension's
//! `tests/continuation_test.cpp`):
//!
//! GUFO_GEMMA4_MODEL=... GUFO_GEMMA4_MTP_MODEL=... cargo test --profile \
//!   gpu-test -p gufo-gemma4 --features gpu,models --test component_adapter -- --nocapture
//!
//! A checkpoint captured through the adapter restores into another slot,
//! into its own slot after the session wrapped its ring (private state in
//! two pieces, as disk restores send it), and at a boundary inside the
//! prompt, also over another frontier. Every restored slot recaptures to the
//! same bytes and continues with the tokens, log probabilities and logits of
//! the uninterrupted run. The guard hears of the ring slots a prompt past
//! the ring evicts; a capture taken while another slot prefills equals one
//! taken with the device idle; a frontier adopted at a lookahead stop keeps
//! that row's hidden state; a checkpoint holds 1,024 image records and a
//! session with more is not captured; a completion outlives its slot; an
//! invalidated slot is empty and valid. With GUFO_GEMMA4_MTP_MODEL, MTP
//! cycles after a restore draft, accept and emit exactly as before it.
//!
//! One model at a time: each test drops its model before the next loads.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::{
    Adapter, Checkpoint, CheckpointComponent, CheckpointPurpose, CheckpointRequest, ComponentId,
    ComponentKind, ExecutionHistory, InputIdentity, MutationGuard, Payload, PayloadRequest, Region,
    ResourceCategory, ResourceLedger, ResourceLimits, Rows, StopToken, first_chunk_row,
};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    ComponentCacheResources, TextModelRunner, TextPrefillPass, TextPrefillProgress,
    TextPrefillStep, TextRunnerState, Token,
};
use gufo_gemma4::continuation::CONTINUATION_IMAGES;
use gufo_gemma4::draft_policy::DraftPolicy;
use gufo_gemma4::engine::{ImageSpan, Model, ModelOptions};
use gufo_gemma4::executor::MAX_DRAFT_TOKENS;
use gufo_gemma4::runner::{Gemma4Runner, Gemma4State};
use gufo_gemma4::tokenizer::TokenId;
use gufo_hip::cache_backing::PinnedPages;

type Gemma4Adapter = dyn Adapter<Slot = Gemma4State>;

/// One model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 4096;
/// A small prefill chunk keeps the ring short (window + 256 slots), so the
/// prompts below wrap it.
const PREFILL_CHUNK: u32 = 240;
/// Prompt tokens before the inner checkpoint: no chunk multiple, so every
/// row component has a partial tail.
const INNER: usize = 777;
const DECODED: usize = 6;

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Records every guarded overwrite.
#[derive(Default)]
struct Recording {
    writes: Mutex<Vec<(ComponentId, Rows, Rows)>>,
}

impl MutationGuard<Gemma4State> for Recording {
    fn before_overwrite(
        &self,
        _: &Gemma4State,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> gufo_cache::Result<()> {
        self.writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((id, first, end));
        Ok(())
    }

    fn before_release(&self, _: &Gemma4State, _: ComponentId, _: Rows, _: Rows) {}
}

impl Recording {
    fn count(&self, id: ComponentId) -> usize {
        self.writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|w| w.0 == id)
            .count()
    }
}

struct Fixture {
    runner: Arc<Gemma4Runner>,
    resources: ComponentCacheResources<Gemma4State>,
    ledger: ResourceLedger,
}

/// The first `len` bytes of a payload: its rows or state, without the slack
/// of its backing.
fn bytes(payload: &Payload, len: usize) -> Vec<u8> {
    let pin = payload.pin_rows(&StopToken::none()).unwrap();
    pin.bytes().unwrap().prefix(len).unwrap().to_vec().unwrap()
}

impl Fixture {
    fn new(model: Arc<Model>) -> Self {
        let runner = Arc::new(Gemma4Runner::new(model, CONTEXT, None, 280, None).unwrap());
        let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
        let budget = 8usize << 30;
        let resources = runner.create_cache_resources(&ledger, budget).unwrap();
        if let Some(commit) = &resources.commit_backing {
            commit(budget).unwrap();
        }
        Self {
            runner,
            resources,
            ledger,
        }
    }

    fn adapter(&self) -> Arc<Gemma4Adapter> {
        self.resources.adapter.clone()
    }

    fn stream(&self) -> Box<dyn gufo_cache::Stream> {
        (self.resources.stream)().expect("a free transfer stream")
    }

    /// A slot whose guard records every overwrite.
    fn slot(&self) -> (Gemma4State, Arc<Recording>) {
        let guard = Arc::new(Recording::default());
        let state = self.adapter().create_slot(guard.clone()).unwrap();
        (state, guard)
    }

    /// A checkpoint of `state`'s frontier in a cold history, every payload
    /// copied.
    fn try_capture(
        &self,
        state: &Gemma4State,
        tokens: &[Token],
    ) -> gufo_cache::Result<Arc<Checkpoint>> {
        let adapter = self.adapter();
        let mut history = ExecutionHistory::cold(
            &self.ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )?;
        let request = CheckpointRequest {
            tokens,
            input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
            positions: adapter.positions(state),
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        history.capture(
            &request,
            &mut |r| {
                let buffer = (self.resources.allocate)(r)?;
                let region = buffer.region().prefix(r.bytes)?;
                let mut stream = self.stream();
                let mut done = if r.category == ResourceCategory::PrivateState {
                    adapter.capture_private(state, r.component, &region, stream.as_mut())?
                } else {
                    adapter.copy_rows_out(
                        state,
                        r.component,
                        r.first,
                        r.end,
                        &region,
                        stream.as_mut(),
                    )?
                };
                assert!(done.succeeded_after_wait());
                buffer.finish()
            },
            None,
        )
    }

    fn capture(&self, state: &Gemma4State, tokens: &[Token]) -> Arc<Checkpoint> {
        self.try_capture(state, tokens).unwrap()
    }

    /// Restores `checkpoint` into `state` as the serving cache does from RAM,
    /// then validates and reconciles it. With `pieces`, private state
    /// arrives in two pieces, the second half first.
    fn restore(&self, state: &mut Gemma4State, checkpoint: &Checkpoint, pieces: bool) {
        let adapter = self.adapter();
        let positions: Vec<_> = checkpoint.components().iter().map(|c| c.position).collect();
        adapter.begin_restore(state, &positions).unwrap();
        let none = StopToken::none();
        for c in checkpoint.components() {
            let d = c.descriptor;
            if let Some(private) = &c.private_state {
                let pin = private.pin_rows(&none).unwrap();
                let all = pin.bytes().unwrap().prefix(d.state_bytes).unwrap();
                let half = if pieces { d.state_bytes / 2 } else { 0 };
                if half != 0 {
                    let mut stream = self.stream();
                    let mut done = adapter
                        .load_private_piece(
                            state,
                            d.id,
                            half,
                            &all.sub(half, d.state_bytes - half).unwrap(),
                            stream.as_mut(),
                        )
                        .unwrap();
                    assert!(done.succeeded_after_wait());
                    let mut stream = self.stream();
                    let mut done = adapter
                        .load_private_piece(
                            state,
                            d.id,
                            0,
                            &all.sub(0, half).unwrap(),
                            stream.as_mut(),
                        )
                        .unwrap();
                    assert!(done.succeeded_after_wait());
                } else {
                    let mut stream = self.stream();
                    let mut done = adapter
                        .load_private(state, d.id, &all, stream.as_mut())
                        .unwrap();
                    assert!(done.succeeded_after_wait());
                }
            }
            let rows = |state: &mut Gemma4State, first: Rows, end: Rows, payload: &Payload| {
                let pin = payload.pin_rows(&none).unwrap();
                let source = pin
                    .bytes()
                    .unwrap()
                    .prefix((end - first) as usize * d.row_bytes)
                    .unwrap();
                let mut stream = self.stream();
                let mut done = adapter
                    .copy_rows_in(state, d.id, first, end, &source, stream.as_mut())
                    .unwrap();
                assert!(done.succeeded_after_wait());
            };
            for chunk in &c.chunks {
                rows(state, chunk.first(), chunk.end(), chunk.storage());
            }
            if let Some(tail) = &c.tail {
                let end = c.position.valid_rows;
                rows(state, end - end % d.rows_per_chunk, end, tail);
            }
        }
        assert!(
            adapter.validate(state, &positions).unwrap(),
            "restore did not validate"
        );
        self.runner
            .reconcile_state(state, checkpoint.boundary() as usize)
            .unwrap();
    }

    /// Captures `state` again and requires every chunk, tail and private
    /// state to equal `original`'s byte for byte.
    fn require_same(&self, state: &Gemma4State, original: &Checkpoint) {
        let tokens: Vec<Token> = state
            .session()
            .tokens()
            .iter()
            .map(|&t| t as Token)
            .collect();
        let again = self.capture(state, &tokens);
        let (a, b) = (original.components(), again.components());
        assert_eq!(a.len(), b.len(), "recaptured component count differs");
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(
                a.chunks.len() == b.chunks.len()
                    && a.tail.is_some() == b.tail.is_some()
                    && a.private_state.is_some() == b.private_state.is_some(),
                "recaptured component {i} layout differs"
            );
            let d = a.descriptor;
            for (x, y) in a.chunks.iter().zip(&b.chunks) {
                let len = (x.end() - x.first()) as usize * d.row_bytes;
                assert!(
                    x.first() == y.first()
                        && x.end() == y.end()
                        && bytes(x.storage(), len) == bytes(y.storage(), len),
                    "recaptured rows differ in component {i}"
                );
            }
            if let (Some(x), Some(y)) = (&a.tail, &b.tail) {
                let len = (a.position.valid_rows % d.rows_per_chunk) as usize * d.row_bytes;
                assert!(
                    bytes(x, len) == bytes(y, len),
                    "recaptured tail differs in {i}"
                );
            }
            if let (Some(x), Some(y)) = (&a.private_state, &b.private_state) {
                assert!(
                    bytes(x, d.state_bytes) == bytes(y, d.state_bytes),
                    "recaptured private state differs in {i}"
                );
            }
        }
    }

    /// Every row component's retained rows `[first_chunk_row(n), n)` as one
    /// range, as the serving cache joins adjacent chunks: a window range
    /// crosses the ring's wrap. A capture of each range equals the
    /// checkpoint's chunks and tail.
    fn require_same_joined(&self, state: &Gemma4State, original: &Checkpoint) {
        let adapter = self.adapter();
        for (i, c) in original.components().iter().enumerate() {
            let Some((first, rows)) = joined(c) else {
                continue;
            };
            let n = c.position.valid_rows;
            let region = Self::buffer(rows.len());
            let mut stream = self.stream();
            let mut done = adapter
                .copy_rows_out(state, c.descriptor.id, first, n, &region, stream.as_mut())
                .unwrap();
            assert!(done.succeeded_after_wait());
            assert!(
                region.to_vec().unwrap() == rows,
                "joined rows differ in component {i}"
            );
        }
    }

    /// Registered host pages for `len` bytes: one range, wider than a
    /// cache allocation may be.
    fn buffer(len: usize) -> Region {
        Region::new(PinnedPages::commit(len, true).unwrap())
    }

    /// [`Self::restore`] with every row component loaded as one joined
    /// range.
    fn restore_joined(&self, state: &mut Gemma4State, checkpoint: &Checkpoint) {
        let adapter = self.adapter();
        let positions: Vec<_> = checkpoint.components().iter().map(|c| c.position).collect();
        adapter.begin_restore(state, &positions).unwrap();
        for c in checkpoint.components() {
            let d = c.descriptor;
            let mut stream = self.stream();
            if let Some(private) = &c.private_state {
                let pin = private.pin_rows(&StopToken::none()).unwrap();
                let all = pin.bytes().unwrap().prefix(d.state_bytes).unwrap();
                let mut done = adapter
                    .load_private(state, d.id, &all, stream.as_mut())
                    .unwrap();
                assert!(done.succeeded_after_wait());
                continue;
            }
            let (first, rows) = joined(c).unwrap();
            let region = Self::buffer(rows.len());
            region.copy_from(&rows).unwrap();
            let mut done = adapter
                .copy_rows_in(
                    state,
                    d.id,
                    first,
                    c.position.valid_rows,
                    &region,
                    stream.as_mut(),
                )
                .unwrap();
            assert!(done.succeeded_after_wait());
        }
        assert!(
            adapter.validate(state, &positions).unwrap(),
            "joined restore did not validate"
        );
        self.runner
            .reconcile_state(state, checkpoint.boundary() as usize)
            .unwrap();
    }

    /// The hidden state (the drafter's input) of `state`'s frontier, through
    /// a capture: the second-last component.
    fn hidden(&self, state: &Gemma4State) -> Vec<f32> {
        let tokens: Vec<Token> = state
            .session()
            .tokens()
            .iter()
            .map(|&t| t as Token)
            .collect();
        let checkpoint = self.capture(state, &tokens);
        let components = checkpoint.components();
        let hidden = &components[components.len() - 2];
        bytes(
            hidden.private_state.as_ref().unwrap(),
            hidden.descriptor.state_bytes,
        )
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
    }
}

/// A row component's first retained row and its chunks' and tail's rows,
/// concatenated; `None` for private state.
fn joined(c: &CheckpointComponent) -> Option<(Rows, Vec<u8>)> {
    let d = c.descriptor;
    if !d.kind.has_rows() {
        return None;
    }
    let n = c.position.valid_rows;
    let first = first_chunk_row(&d, n);
    let mut rows = Vec::new();
    for chunk in &c.chunks {
        let len = (chunk.end() - chunk.first()) as usize * d.row_bytes;
        rows.extend(bytes(chunk.storage(), len));
    }
    if let Some(tail) = &c.tail {
        rows.extend(bytes(tail, (n % d.rows_per_chunk) as usize * d.row_bytes));
    }
    assert_eq!(rows.len(), (n - first) as usize * d.row_bytes);
    Some((first, rows))
}

fn greedy_config() -> SamplingConfig {
    SamplingConfig {
        temperature: 0.0,
        logprobs: Some(5),
        ..SamplingConfig::default()
    }
}

/// Tokens, their log probabilities and the logits each was chosen from.
type Output = Vec<(Token, Option<TokenLogprobs>, Vec<f32>)>;

fn prefill(runner: &Gemma4Runner, state: &mut Gemma4State, prompt: &[Token], offset: usize) {
    let mut position = offset;
    while position < prompt.len() {
        let step = runner.prefill(state, prompt, position, 4096).unwrap();
        position += step.consumed_tokens;
    }
}

/// [`DECODED`] greedy tokens selected and advanced one by one.
fn greedy(runner: &Gemma4Runner, state: &mut Gemma4State, history: &[Token]) -> Output {
    let mut sampler = SamplerState::new(greedy_config(), history).unwrap();
    let mut output = Vec::new();
    for _ in 0..DECODED {
        let logits = state.session_mut().unwrap().logits().unwrap().to_vec();
        let selection = runner.select_next(state, &mut sampler).unwrap();
        assert!(!selection.stop, "greedy decoding stopped");
        runner.advance(state, selection.token).unwrap();
        output.push((selection.token, selection.logprobs, logits));
    }
    output
}

/// Continues `prompt` from a state at `offset` as the pool does on a
/// retained prefix: reuse, prefill the rest, decode.
fn continue_from(
    runner: &Gemma4Runner,
    state: &mut Gemma4State,
    prompt: &[Token],
    offset: usize,
) -> Output {
    runner
        .prepare_prefix_reuse(state, &prompt[..offset])
        .unwrap();
    prefill(runner, state, prompt, offset);
    greedy(runner, state, prompt)
}

fn compare(name: &str, expected: &Output, actual: &Output) {
    assert_eq!(
        expected.iter().map(|o| o.0).collect::<Vec<_>>(),
        actual.iter().map(|o| o.0).collect::<Vec<_>>(),
        "{name}: tokens"
    );
    for (i, (e, a)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(e.1, a.1, "{name}: log probabilities of token {i}");
        assert!(
            e.2.iter()
                .map(|v| v.to_bits())
                .eq(a.2.iter().map(|v| v.to_bits())),
            "{name}: logits of token {i}"
        );
    }
}

/// Harbour notes of `tokens` tokens (`LongPrompt`).
fn long_prompt(runner: &Gemma4Runner, tokens: usize) -> Vec<Token> {
    let mut text = String::from("Notes from the harbour office.");
    let mut result = Vec::new();
    let mut line = 0usize;
    while result.len() < tokens {
        text += &format!(
            " Ship {} left berth {} at {}:{} carrying {} crates.",
            line * 37 % 1000,
            line % 17,
            line % 24,
            line * 7 % 60,
            line * 13 % 500
        );
        result = runner.tokenize(&text).unwrap();
        line += 1;
    }
    result.truncate(tokens);
    result
}

fn engine_tokens(tokens: &[Token]) -> Vec<TokenId> {
    tokens.iter().map(|&t| t as TokenId).collect()
}

fn options(path: &Path) -> (PathBuf, ModelOptions) {
    (
        path.to_path_buf(),
        ModelOptions {
            max_context: CONTEXT,
            prefill_chunk: PREFILL_CHUNK,
            ..ModelOptions::default()
        },
    )
}

#[test]
fn restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(path) = env_path("GUFO_GEMMA4_MODEL") else {
        eprintln!("SKIP: GUFO_GEMMA4_MODEL is not set");
        return;
    };
    let (path, options) = options(&path);
    let model = Model::load(&path, options).unwrap();
    let ring = model.session_ring_slots();
    let f = Fixture::new(model);
    let runner = f.runner.clone();
    let adapter = f.adapter();
    let descriptors = adapter.components().to_vec();
    let window = descriptors
        .iter()
        .find(|d| d.kind == ComponentKind::WindowRows)
        .copied()
        .expect("a window component");
    // The first K component that is no window: a global layer's keys.
    let global = descriptors[1..]
        .iter()
        .find(|d| d.kind == ComponentKind::AppendRows)
        .copied()
        .expect("a global component");
    let (mut a, guard_a) = f.slot();
    let (mut b, _guard_b) = f.slot();

    // A prompt past the ring: forwards evict window rows, and the guard
    // hears of those evictions besides the rows written.
    let prompt = long_prompt(&runner, ring + 700);
    let n = prompt.len();
    prefill(&runner, &mut a, &prompt, 0);
    assert!(
        guard_a.count(window.id) > guard_a.count(global.id),
        "ring evictions were not guarded"
    );
    let checkpoint = f.capture(&a, &prompt);
    for c in checkpoint.components() {
        if c.descriptor.kind == ComponentKind::WindowRows {
            assert_eq!(
                c.chunks.first().map(|chunk| chunk.first()),
                Some(first_chunk_row(&c.descriptor, n as Rows)),
                "window chunks start before the window"
            );
        }
    }
    runner.prepare_prefix_reuse(&mut a, &prompt).unwrap();
    let reference = greedy(&runner, &mut a, &prompt);

    f.restore(&mut b, &checkpoint, false);
    f.require_same(&b, &checkpoint);
    f.require_same_joined(&b, &checkpoint);
    assert_eq!(b.session().position() as usize, n, "restored position");
    runner.prepare_prefix_reuse(&mut b, &prompt).unwrap();
    compare(
        "into another slot",
        &reference,
        &greedy(&runner, &mut b, &prompt),
    );
    // Joined ranges load across the ring's wrap too.
    let window_first = first_chunk_row(&window, n as Rows);
    let slots = ring as Rows;
    assert!(
        window_first / slots != (n as Rows - 1) / slots,
        "the window range does not wrap the ring"
    );
    f.restore_joined(&mut b, &checkpoint);
    f.require_same(&b, &checkpoint);
    runner.prepare_prefix_reuse(&mut b, &prompt).unwrap();
    compare(
        "joined ranges",
        &reference,
        &greedy(&runner, &mut b, &prompt),
    );

    // The original slot moves a whole ring further, then restores.
    let mut further = prompt.clone();
    further.extend(reference.iter().map(|o| o.0));
    further.extend_from_slice(&long_prompt(&runner, ring + 64)[1..]);
    prefill(&runner, &mut a, &further, n + DECODED);
    f.restore(&mut a, &checkpoint, true);
    f.require_same(&a, &checkpoint);
    runner.prepare_prefix_reuse(&mut a, &prompt).unwrap();
    compare(
        "into the wrapped original slot",
        &reference,
        &greedy(&runner, &mut a, &prompt),
    );

    // A boundary inside the prompt, with partial tails: the restored state
    // prefills the rest as the uninterrupted one did, also when it lands on
    // a slot holding another frontier.
    let inner_prompt = long_prompt(&runner, 2 * INNER);
    assert!(adapter.invalidate(&mut b), "invalidate refused");
    prefill(&runner, &mut b, &inner_prompt[..INNER], 0);
    let inner = f.capture(&b, &inner_prompt[..INNER]);
    let inner_expected = continue_from(&runner, &mut b, &inner_prompt, INNER);
    f.restore(&mut a, &inner, false);
    f.require_same(&a, &inner);
    compare(
        "inner boundary over another frontier",
        &inner_expected,
        &continue_from(&runner, &mut a, &inner_prompt, INNER),
    );

    // A frontier adopted at a stop inside a prompt lookahead keeps that
    // row's hidden state (the MTP drafter's input), as one evaluated
    // directly does.
    {
        let text = engine_tokens(&long_prompt(&runner, 600));
        let (head, tail) = text.split_at(text.len() - 40);
        let none = |_: usize| Err("no images".to_string());
        let stops = [5usize, 23];
        b.session_mut()
            .unwrap()
            .sync_with(head, &[], &none, tail, &stops)
            .unwrap();
        assert_eq!(b.session().lookahead_tokens(), tail.len());
        for stop in stops {
            let prefix = &text[..head.len() + stop];
            b.session_mut().unwrap().sync(prefix).unwrap();
            assert_eq!(
                b.session().lookahead_tokens(),
                tail.len() - stop,
                "lookahead stop not adopted"
            );
            a.session_mut().unwrap().sync(prefix).unwrap();
            let (adopted, direct) = (f.hidden(&b), f.hidden(&a));
            let (mut dot, mut aa, mut dd) = (0f64, 0f64, 0f64);
            for (&x, &y) in adopted.iter().zip(&direct) {
                dot += f64::from(x) * f64::from(y);
                aa += f64::from(x) * f64::from(x);
                dd += f64::from(y) * f64::from(y);
            }
            let cosine = dot / (aa * dd).sqrt();
            println!("adopted hidden at stop {stop}: cosine {cosine}");
            assert!(cosine > 0.999, "adopted hidden state differs");
        }
    }

    // A capture taken while another slot prefills equals one taken with the
    // device idle.
    {
        f.restore(&mut a, &checkpoint, false);
        let other = long_prompt(&runner, ring + 700);
        assert!(adapter.invalidate(&mut b));
        let concurrent = std::thread::scope(|scope| {
            let prefilling = scope.spawn(|| prefill(&runner, &mut b, &other, 0));
            let concurrent = f.capture(&a, &prompt);
            prefilling.join().unwrap();
            concurrent
        });
        f.require_same(&a, &concurrent);
        f.require_same(&a, &checkpoint);
    }

    // A checkpoint holds every image record up to CONTINUATION_IMAGES, and a
    // restored session evaluates only an image past them, as the original
    // does. A session with more images is not captured. One-row images with
    // zero embeddings sit at odd positions, each followed by a text token.
    {
        let hidden = runner.model().config().hidden_size as usize;
        let stream = gufo_hip::Stream::new().unwrap();
        let mut zeros = stream.alloc_persistent::<f32>(hidden).unwrap();
        stream.fill_bytes(zeros.as_mut_slice(), 0).unwrap();
        let zeros = Arc::new(zeros.freeze(&stream).unwrap());
        let embed = |_: usize| Ok(Arc::clone(&zeros));
        let many_tokens = engine_tokens(&long_prompt(&runner, 2 * CONTINUATION_IMAGES + 4));
        let many: Vec<ImageSpan> = (0..=CONTINUATION_IMAGES)
            .map(|i| {
                let mut identity = [0u8; 32];
                identity[..8].copy_from_slice(&(i as u64).to_le_bytes());
                ImageSpan {
                    offset: 1 + 2 * i as u32,
                    rows: 1,
                    identity,
                }
            })
            .collect();
        let few_tokens = &many_tokens[..2 * CONTINUATION_IMAGES + 2];
        let few = &many[..CONTINUATION_IMAGES];
        a.session_mut()
            .unwrap()
            .sync_with(few_tokens, few, &embed, &[], &[])
            .unwrap();
        let few_cached: Vec<Token> = few_tokens.iter().map(|&t| t as Token).collect();
        let all = f.capture(&a, &few_cached);
        f.restore(&mut b, &all, false);
        assert!(b.session().images() == few, "restore lost image records");
        let many_logits = |state: &mut Gemma4State| {
            let session = state.session_mut().unwrap();
            session
                .sync_with(&many_tokens, &many, &embed, &[], &[])
                .unwrap();
            session.logits().unwrap().to_vec()
        };
        assert!(
            many_logits(&mut a) == many_logits(&mut b),
            "the restored session evaluated more than the new image"
        );
        let many_cached: Vec<Token> = many_tokens.iter().map(|&t| t as Token).collect();
        assert!(
            f.try_capture(&a, &many_cached).is_err(),
            "a session with more image records was captured"
        );
        println!(
            "images: {CONTINUATION_IMAGES} image records restore; one more refuses the capture"
        );
    }

    // A completion outlives its slot: a later wait returns the result of
    // its transfer.
    {
        let (mut doomed, _guard) = f.slot();
        prefill(&runner, &mut doomed, &prompt[..64], 0);
        let hidden = descriptors[descriptors.len() - 2];
        let buffer = (f.resources.allocate)(&PayloadRequest {
            component: hidden.id,
            category: ResourceCategory::PrivateState,
            first: 0,
            end: 0,
            bytes: hidden.state_bytes,
        })
        .unwrap();
        let region = buffer.region().prefix(hidden.state_bytes).unwrap();
        let mut stream = f.stream();
        let mut completion = adapter
            .capture_private(&doomed, hidden.id, &region, stream.as_mut())
            .unwrap();
        drop(doomed);
        assert!(
            completion.succeeded_after_wait(),
            "a capture waited after its slot was dropped failed"
        );
    }

    assert!(adapter.invalidate(&mut b), "invalidate refused");
    assert!(
        b.session().position() == 0 && adapter.is_valid(&b),
        "invalidated slot is not empty and valid"
    );
    println!(
        "continuation: {n}-token checkpoint, ring {ring}, {DECODED} greedy tokens, log \
         probabilities and logits match after every restore"
    );
}

/// Each cycle's emitted tokens, drafts and accepted drafts.
#[derive(Debug, PartialEq)]
struct Cycles {
    tokens: Vec<Vec<TokenId>>,
    drafted: Vec<u64>,
    accepted: Vec<u64>,
}

fn speculate(state: &mut Gemma4State, cycles: usize) -> Cycles {
    let mut result = Cycles {
        tokens: Vec::new(),
        drafted: Vec::new(),
        accepted: Vec::new(),
    };
    let mut sampler = SamplerState::new(SamplingConfig::default(), &[]).unwrap();
    let session = state.session_mut().unwrap();
    for _ in 0..cycles {
        let before = *session.statistics();
        let decoded = session.decode_step(16, &mut sampler, true).unwrap();
        result.tokens.push(decoded.tokens);
        result
            .drafted
            .push(session.statistics().drafted - before.drafted);
        result
            .accepted
            .push(session.statistics().accepted - before.accepted);
    }
    result
}

/// MTP steps through the runner, with log probabilities.
fn mtp_output(runner: &Gemma4Runner, state: &mut Gemma4State, history: &[Token]) -> Output {
    let mut sampler = SamplerState::new(greedy_config(), history).unwrap();
    let mut output = Output::new();
    while output.len() < 4 * DECODED {
        let step = runner.decode_step(state, 16, &mut sampler).unwrap();
        assert!(!step.stop, "MTP decoding stopped");
        output.extend(
            step.selections
                .into_iter()
                .map(|s| (s.token, s.logprobs, Vec::new())),
        );
    }
    output
}

#[test]
fn mtp_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let (Some(path), Some(draft)) = (
        env_path("GUFO_GEMMA4_MODEL"),
        env_path("GUFO_GEMMA4_MTP_MODEL"),
    ) else {
        eprintln!("SKIP: GUFO_GEMMA4_MODEL or GUFO_GEMMA4_MTP_MODEL is not set");
        return;
    };
    let (path, mut options) = options(&path);
    options.mtp_model_path = Some(draft);
    options.draft_tokens = MAX_DRAFT_TOKENS;
    // Fixed-length chains make every draft depend on the drafter's first
    // input, the restored hidden state.
    options.draft_policy = DraftPolicy::Fixed;
    let f = Fixture::new(Model::load(&path, options).unwrap());
    let runner = f.runner.clone();
    let (mut c, _guard_c) = f.slot();
    let (mut d, _guard_d) = f.slot();
    // Ordinary prose: prompt lookup has nothing to copy.
    let story = runner
        .tokenize(
            "<bos><|turn>user\nWrite a short story about a lighthouse keeper who finds a \
             message in a bottle.<turn|>\n<|turn>model\n",
        )
        .unwrap();
    prefill(&runner, &mut c, &story, 0);
    let checkpoint = f.capture(&c, &story);
    let expected = speculate(&mut c, 4);
    assert!(
        expected.drafted[0] > 0,
        "the first cycle drafted nothing from the restored state"
    );
    f.restore(&mut d, &checkpoint, true);
    f.require_same(&d, &checkpoint);
    d.session_mut().unwrap().begin_request();
    assert_eq!(
        speculate(&mut d, 4),
        expected,
        "restored MTP cycles diverge"
    );
    print!("mtp cycles (accepted/drafted):");
    for (accepted, drafted) in expected.accepted.iter().zip(&expected.drafted) {
        print!(" {accepted}/{drafted}");
    }
    println!(", identical after restore");

    // Through the runner, with log probabilities: a restored state emits
    // what the uninterrupted one does.
    assert!(f.adapter().invalidate(&mut c), "invalidate refused");
    prefill(&runner, &mut c, &story, 0);
    let uninterrupted = mtp_output(&runner, &mut c, &story);
    f.restore(&mut d, &checkpoint, true);
    runner.prepare_prefix_reuse(&mut d, &story).unwrap();
    compare(
        "MTP after a restore",
        &uninterrupted,
        &mtp_output(&runner, &mut d, &story),
    );
}

/// One prefill step of a cache slot, driven as the pool drives it: with
/// `lookahead` past its end and in-pass `boundaries`, at each of which
/// `consume` reads the state before the step goes on.
fn step(
    runner: &Gemma4Runner,
    state: &mut Gemma4State,
    prompt: &[Token],
    offset: usize,
    boundaries: &[usize],
    lookahead: &[Token],
    consume: &mut dyn FnMut(&Gemma4State, usize),
) -> TextPrefillStep {
    let pass = TextPrefillPass {
        prompt,
        offset,
        max_input_tokens: prompt.len() - offset,
        boundaries,
        layer_groups: 1,
        lookahead,
        prompt_end: prompt.len() + lookahead.len(),
        ..TextPrefillPass::default()
    };
    let mut progress = runner.begin_prefill(state, pass).unwrap();
    loop {
        progress = match progress {
            TextPrefillProgress::Boundary(index) => {
                consume(state, index);
                runner.resume_prefill(state).unwrap()
            }
            TextPrefillProgress::Done(step) => return step,
            _ => panic!("a Gemma 4 step ended in the wrong kind"),
        };
    }
}

/// In-pass checkpoints (`PrefillThrough` with its consumer) and the pool's
/// prompt lookahead (`prefill_lookahead`): the step syncs the session to the
/// boundary with the rest of the step as lookahead, the capture there holds
/// the bytes of that state and the positions admission predicted, and the
/// step's end adopts the looked-ahead rows, continuing as a session that
/// did the same directly. The checkpoint restores into other slots alike.
/// Cases: a boundary inside the first pass, one whose pass is full (the
/// rest of the step is evaluated when the step resumes), and one past the
/// ring's wrap after earlier steps. A plain step's lookahead is adopted by
/// the next step. A paused step refuses another and is ended by
/// invalidation.
#[test]
fn in_pass_checkpoints_and_lookahead() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(path) = env_path("GUFO_GEMMA4_MODEL") else {
        eprintln!("SKIP: GUFO_GEMMA4_MODEL is not set");
        return;
    };
    let (path, options) = options(&path);
    let f = Fixture::new(Model::load(&path, options).unwrap());
    let runner = f.runner.clone();
    let adapter = f.adapter();
    let prompt = long_prompt(&runner, 2100);
    let (mut a, _guard_a) = f.slot();
    let (mut b, _guard_b) = f.slot();
    let (mut c, _guard_c) = f.slot();
    let none = |_: usize| Err("no images".to_string());
    for (offset, boundary, end) in [(0, 680, 700), (0, 736, 756), (1500, 1950, 1980)] {
        for state in [&mut a, &mut b] {
            assert!(adapter.invalidate(state));
            if offset != 0 {
                prefill(&runner, state, &prompt[..offset], 0);
            }
        }
        let predicted = adapter.prefill_checkpoint_positions(&a, boundary as Rows);
        assert!(!predicted.is_empty(), "boundary {boundary} not admitted");
        assert!(
            runner
                .prefill_checkpoint_bytes(&a, &prompt[..end], offset, end - offset, boundary)
                .unwrap()
                .is_some(),
            "boundary {boundary} claims nothing"
        );
        // Past the engine's lookahead limit, a boundary ends the step.
        assert!(
            runner
                .prefill_checkpoint_bytes(
                    &a,
                    &prompt[..end + 70],
                    offset,
                    end + 70 - offset,
                    boundary
                )
                .unwrap()
                .is_none(),
            "boundary {boundary} admitted with 90 rows after it"
        );
        let mut frozen = None;
        let done = step(
            &runner,
            &mut a,
            &prompt[..end],
            offset,
            &[boundary],
            &[],
            &mut |state, index| {
                assert_eq!(index, 0);
                assert!(
                    adapter.positions(state) == predicted,
                    "in-pass positions differ from the admission prediction"
                );
                frozen = Some(f.capture(state, &prompt[..boundary]));
            },
        );
        assert!(done.decode_ready && done.consumed_tokens == end - offset);
        assert_eq!(a.session().position() as usize, end);
        let frozen = frozen.expect("the boundary was captured");
        // The same state, synced directly: identical bytes, then the same
        // continuation once it adopts the rest.
        let tokens = engine_tokens(&prompt[..end]);
        b.session_mut()
            .unwrap()
            .sync_with(&tokens[..boundary], &[], &none, &tokens[boundary..], &[])
            .unwrap();
        f.require_same(&b, &frozen);
        b.session_mut().unwrap().sync(&tokens).unwrap();
        runner.prepare_prefix_reuse(&mut a, &prompt[..end]).unwrap();
        runner.prepare_prefix_reuse(&mut b, &prompt[..end]).unwrap();
        let live = greedy(&runner, &mut a, &prompt[..end]);
        compare(
            &format!("in-pass step at {boundary}"),
            &greedy(&runner, &mut b, &prompt[..end]),
            &live,
        );
        // The checkpoint restores into a fresh slot and over another
        // frontier alike.
        assert!(adapter.invalidate(&mut c));
        f.restore(&mut c, &frozen, false);
        f.require_same(&c, &frozen);
        let restored = continue_from(&runner, &mut c, &prompt[..end], boundary);
        f.restore(&mut b, &frozen, true);
        compare(
            &format!("in-pass checkpoint at {boundary}"),
            &restored,
            &continue_from(&runner, &mut b, &prompt[..end], boundary),
        );
        let same_tokens = restored.iter().map(|o| o.0).eq(live.iter().map(|o| o.0));
        println!(
            "in-pass {boundary}: restored continuation {} the live one's tokens",
            if same_tokens { "keeps" } else { "differs from" }
        );
    }

    // A plain step evaluates the lookahead past its end; the next step
    // adopts it, as the engine does directly.
    let (end, ahead) = (900, 7);
    for state in [&mut a, &mut b] {
        assert!(adapter.invalidate(state));
    }
    let first = step(
        &runner,
        &mut a,
        &prompt[..end],
        0,
        &[],
        &prompt[end..end + ahead],
        &mut |_, _| unreachable!("no boundary"),
    );
    assert!(first.decode_ready && a.session().position() as usize == end);
    assert_eq!(
        a.session().lookahead_tokens(),
        ahead,
        "lookahead not evaluated"
    );
    let second = step(
        &runner,
        &mut a,
        &prompt[..end + ahead],
        end,
        &[],
        &[],
        &mut |_, _| unreachable!("no boundary"),
    );
    assert!(second.decode_ready && a.session().lookahead_tokens() == 0);
    let tokens = engine_tokens(&prompt[..end + ahead]);
    let session = b.session_mut().unwrap();
    session
        .sync_with(&tokens[..end], &[], &none, &tokens[end..], &[])
        .unwrap();
    session.sync(&tokens).unwrap();
    runner
        .prepare_prefix_reuse(&mut a, &prompt[..end + ahead])
        .unwrap();
    runner
        .prepare_prefix_reuse(&mut b, &prompt[..end + ahead])
        .unwrap();
    compare(
        "adopted lookahead",
        &greedy(&runner, &mut b, &prompt[..end + ahead]),
        &greedy(&runner, &mut a, &prompt[..end + ahead]),
    );

    // A step paused at its boundary takes no other step; invalidation ends
    // it.
    assert!(adapter.invalidate(&mut a));
    let pass = TextPrefillPass {
        prompt: &prompt[..700],
        offset: 0,
        max_input_tokens: 700,
        boundaries: &[680],
        layer_groups: 1,
        ..TextPrefillPass::default()
    };
    assert!(matches!(
        runner.begin_prefill(&mut a, pass).unwrap(),
        TextPrefillProgress::Boundary(0)
    ));
    assert!(
        runner.begin_prefill(&mut a, pass).is_err(),
        "a second step ran"
    );
    assert!(runner.prefill(&mut a, &prompt[..700], 680, 20).is_err());
    TextRunnerState::invalidate(&mut a);
    assert!(
        runner.resume_prefill(&mut a).is_err(),
        "an invalidated step resumed"
    );
    assert!(adapter.invalidate(&mut a) && a.session().position() == 0);
    println!("in-pass checkpoints and lookahead: PASS");
}
