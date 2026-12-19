//! The cache layer on the released GGUF without a server
//! (`tests/cache/cache_test.cpp`), through the host's runner and its
//! inventory adapter:
//!
//! - `chunk_invariance`: a prompt prefilled in any chunking, and a restored
//!   prefix plus its tail, give the logits and decode steps of one prefill,
//!   bit for bit.
//! - `capture_and_restore`: a checkpoint after 2 ubatches + 600 tokens (the
//!   window rings wrapped) captured through the adapter (rows in 256-row
//!   pieces, private state in 4 KiB pieces) and restored into a fresh slot
//!   and into a used one continues as the slot it came from. The host's
//!   prefill steps guard their rows, and captures run inside the guard.
//! - `layered_prefill`: a prefill split into 8 layer groups whose pauses
//!   decode another session, and one split into 6 whose pauses prefill 70
//!   tokens of another, give the unsplit logits on every session.
//! - `nested_paused_passes`: while one session's pass is paused, another
//!   session's layered pass begins and pauses too (its spill and checkpoint
//!   storage its own), the two advance alternately, and a third session
//!   decodes between them: both passes, their in-pass checkpoints and the
//!   decode steps equal unsplit ones.
//! - `in_pass_checkpoints`: checkpoints captured inside the runner's
//!   prefill steps (interior and step ends, after the rings wrapped; the
//!   steps split into 4 layer groups with another session decoding between
//!   them) restore to the logits, block and continuation of a prefill that
//!   stopped there.
//! - `adapted_interior_checkpoints` (`InteriorCheckpoint` of Gufo's
//!   `tests/models/inkling2/text_lora_test.cpp`, #1964, #2070): an interior
//!   checkpoint of a prefill under a generated expert-only adapter, and one
//!   under an ablation vector fused into the post-convolutions, restores to
//!   the logits and continuation of a prefill under it that stopped there.
//!
//! The prefill kernels add expert outputs with f32 atomics, so two identical
//! prefills can differ in the last bits: comparisons are exact when a
//! measured run-to-run noise is zero and within 8x of it otherwise (as the
//! C++ test).
//!
//! `cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models
//! --test cache_model`, with `GUFO_INKLING2_MODEL` naming the GGUF and
//! optionally `GUFO_INKLING2_IDS` a file of little-endian i32 token ids
//! (otherwise numbered text is tokenized). A missing model or device fails.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use gufo_cache::{
    Adapter, ComponentId, ComponentKind, ComponentPosition, MutationGuard, Region, ResourceLedger,
    ResourceLimits, Rows,
};
use gufo_core::gguf::Gguf;
use gufo_core::text::lora::{
    TextAdapterKind, TextLoraRegistration, TextLoraSelection, TextLoraTerm, text_lora_multiplier,
};
use gufo_core::text::{TextModelRunner, TextPrefillPass, TextPrefillProgress, Token};
use gufo_engine_runner::EngineSlot;
use gufo_hip::MappedFile;
use gufo_hip::cache_backing::{PinnedPages, TransferPool};
use gufo_inkling2::engine::{
    CheckpointConsumer, Engine, ForwardProgress, PassCall, PrefillCheckpoint, Session,
};
use gufo_inkling2::runner::{Inkling2Engine, Inkling2HostRunner, RunnerOptions};
use gufo_inkling2::state_layout::{KV_ROW_BYTES, StateLayout, UBATCH};
use gufo_lora::fixture::{
    ControlDirection, FactorFixture, TemporaryDirectory, text_lora_metadata, write_control_vector,
    write_text_lora,
};

/// A slot of the host's runner and the adapter that moves its components.
type Slot = EngineSlot<Inkling2Engine>;
type SlotAdapter = dyn Adapter<Slot = Slot>;

const U: usize = UBATCH as usize;
/// Two passes and a 600-token third: more than the ring rows (1,024 +
/// ubatch), so the window rings wrap.
const N: usize = 2 * U + 600;
const TAIL: usize = 48;
/// Over 1K keys, under one ubatch.
const CHUNK_PROMPT: usize = 1853;
const CONTEXT: u32 = (N + TAIL + 512) as u32;
/// Bytes per private piece and rows per row piece, as the C++ test copies.
const PIECE: usize = 4096;
const ROWS: Rows = 256;

fn model_path() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_MODEL").filter(|p| !p.is_empty()).map(PathBuf::from).expect(
        "GUFO_INKLING2_MODEL must name the Inkling 2 Mini GGUF: the gpu,models features run \
         the cache layer on it",
    )
}

/// The prompt ids: `GUFO_INKLING2_IDS`, or numbered text tokenized.
fn ids(runner: &Inkling2HostRunner) -> Vec<i32> {
    let need = N + TAIL + 400 + 70 * 8;
    if let Some(path) = std::env::var_os("GUFO_INKLING2_IDS").filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(&path).expect("GUFO_INKLING2_IDS");
        let ids: Vec<i32> =
            bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        assert!(ids.len() >= need, "need {need} ids");
        return ids;
    }
    let mut text = String::new();
    let mut ids = Vec::new();
    let mut line = 0u64;
    while ids.len() < need {
        for _ in 0..64 {
            line += 1;
            text.push_str(&format!(
                "Entry {line}: the keeper logged ship {} under a {} sky, bearing {} degrees.\n",
                line * 7919 % 10007,
                ["grey", "clear", "violet", "stormy"][(line % 4) as usize],
                line * 37 % 360
            ));
        }
        ids = runner.tokenize(&text).unwrap().into_iter().map(|t| t as i32).collect();
    }
    ids
}

/// What `CountingGuard` counts, and the adapter a capture inside it uses.
#[derive(Default)]
struct Counts {
    overwrites: usize,
    releases: usize,
    resets: usize,
    reentrant_captures: usize,
    capture_inside: bool,
}

#[derive(Default)]
struct CountingGuard {
    counts: Mutex<Counts>,
    adapter: Mutex<Option<Arc<SlotAdapter>>>,
    streams: Mutex<Option<TransferPool>>,
}

impl CountingGuard {
    fn counts(&self) -> MutexGuard<'_, Counts> {
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl MutationGuard<Slot> for CountingGuard {
    /// The cache preserves what a checkpoint borrows from inside this
    /// callback: with `capture_inside`, the rows still there are read.
    fn before_overwrite(
        &self,
        slot: &Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> gufo_cache::Result<()> {
        let inside = {
            let mut counts = self.counts();
            counts.overwrites += 1;
            counts.capture_inside
        };
        let adapter = self.adapter.lock().unwrap().clone();
        if let (true, Some(adapter)) = (inside && first < end, adapter) {
            let positions = adapter.positions(slot);
            let have = positions[id.0 as usize - 1].valid_rows;
            if first < have && id.0 > 3 {
                let stop = end.min(have);
                let region = pages((stop - first) as usize * KV_ROW_BYTES);
                let streams = self.streams.lock().unwrap();
                let mut stream = streams.as_ref().unwrap().try_acquire().unwrap();
                let mut done =
                    adapter.copy_rows_out(slot, id, first, stop, &region, &mut stream)?;
                if done.succeeded_after_wait() {
                    self.counts().reentrant_captures += 1;
                }
            }
        }
        Ok(())
    }

    fn before_release(&self, _: &Slot, _: ComponentId, _: Rows, _: Rows) {
        self.counts().releases += 1;
    }

    fn after_reset(&self) {
        self.counts().resets += 1;
    }
}

/// Every component's bytes at a frontier (`Checkpoint`): rows
/// `RestoreRange` covers, or private bytes.
#[derive(Clone)]
struct Checkpoint {
    positions: Vec<ComponentPosition>,
    data: Vec<Vec<u8>>,
}

fn pages(len: usize) -> Region {
    Region::new(PinnedPages::commit(len.max(1), true).unwrap()).sub(0, len).unwrap()
}

struct Fixture {
    runner: Inkling2HostRunner,
    adapter: Arc<SlotAdapter>,
    guard: Arc<CountingGuard>,
    streams: TransferPool,
    ids: Vec<i32>,
    /// The run-to-run difference of an identical prefill and continuation
    /// (`g_noise`), measured once.
    noise: Option<f64>,
}

fn fixture() -> MutexGuard<'static, Fixture> {
    static FIXTURE: OnceLock<Mutex<Fixture>> = OnceLock::new();
    FIXTURE
        .get_or_init(|| {
            let runner = gufo_inkling2::runner::new(&RunnerOptions {
                model_path: model_path(),
                max_context: CONTEXT,
                persistence: false,
                ..RunnerOptions::default()
            })
            .expect("runner");
            let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
            let adapter = runner.create_cache_resources(&ledger, 8 << 30).expect("adapter").adapter;
            let streams = TransferPool::new(2).unwrap();
            let guard = Arc::new(CountingGuard::default());
            *guard.adapter.lock().unwrap() = Some(adapter.clone());
            *guard.streams.lock().unwrap() = Some(streams.clone());
            let ids = ids(&runner);
            Mutex::new(Fixture { runner, adapter, guard, streams, ids, noise: None })
        })
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// The slot's engine session, for driving the engine directly; the host
/// guards every row of the slot first.
fn session(state: &mut Slot) -> &mut Session {
    state.engine_mut().unwrap().session_mut()
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return 1e30;
    }
    a.iter().zip(b).map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs()).fold(0.0, f64::max)
}

impl Fixture {
    fn slot(&self) -> Slot {
        self.adapter.create_slot(self.guard.clone()).unwrap()
    }

    /// The model's engine, which the host's runner shares with the test.
    fn model(&self) -> &Mutex<Engine> {
        self.runner.engine().runner().engine()
    }

    fn engine(&self) -> MutexGuard<'_, Engine> {
        self.model().lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn logits(&self, state: &mut Slot) -> Vec<f32> {
        let engine = self.engine();
        engine.logits(session(state)).unwrap().to_vec()
    }

    /// Prefills `tokens` on the engine (`Engine::Forward`).
    fn forward(&self, state: &mut Slot, tokens: &[i32]) {
        let session = session(state);
        self.engine().forward(session, tokens, None, None, &[], &[], None).unwrap();
    }

    /// Every row's logits of a prefill of `tokens` (`Run`).
    fn run(&self, state: &mut Slot, tokens: &[i32]) -> Vec<f32> {
        let mut all = Vec::new();
        let mut sink = |_: usize, _: usize, rows: &[f32]| all.extend_from_slice(rows);
        let session = session(state);
        self.engine().forward(session, tokens, Some(&mut sink), None, &[], &[], None).unwrap();
        all
    }

    /// Prefills `prompt[from..]` through the host's steps, which guard
    /// their rows.
    fn prefill(&self, state: &mut Slot, prompt: &[Token], from: usize) {
        let mut at = from;
        while at < prompt.len() {
            let step = self.runner.prefill(state, prompt, at, prompt.len() - at).unwrap();
            at += step.consumed_tokens;
        }
    }

    /// The logits and four one-token steps' logits (`finish`).
    fn finish(&self, state: &mut Slot, cont: &[i32]) -> Vec<f32> {
        let mut all = self.logits(state);
        for &t in cont {
            self.engine().step(session(state), t).unwrap();
            all.extend(self.logits(state));
        }
        all
    }

    fn capture(&self, state: &mut Slot) -> Checkpoint {
        let _scope = self.adapter.begin_capture(state).unwrap();
        self.capture_in_place(state)
    }

    /// `Capture`: rows in 256-row pieces, private state in 4 KiB pieces.
    fn capture_in_place(&self, state: &Slot) -> Checkpoint {
        let a = &self.adapter;
        let positions = a.positions(state);
        let mut data = Vec::new();
        for (i, d) in a.components().iter().enumerate() {
            let (lo, hi) = StateLayout::restore_range(d, positions[i].valid_rows);
            if d.kind == ComponentKind::PrivateState {
                let region = pages(d.state_bytes);
                let mut off = 0;
                while off < d.state_bytes {
                    let n = PIECE.min(d.state_bytes - off);
                    let mut stream = self.streams.try_acquire().unwrap();
                    let mut done = a
                        .capture_private_piece(
                            state,
                            d.id,
                            off,
                            &region.sub(off, n).unwrap(),
                            &mut stream,
                        )
                        .unwrap();
                    assert!(done.succeeded_after_wait(), "private capture {i}");
                    off += n;
                }
                data.push(region.to_vec().unwrap());
            } else {
                let region = pages((hi - lo) as usize * d.row_bytes);
                let mut r = lo;
                while r < hi {
                    let e = (r + ROWS).min(hi);
                    let part = region
                        .sub((r - lo) as usize * d.row_bytes, (e - r) as usize * d.row_bytes)
                        .unwrap();
                    let mut stream = self.streams.try_acquire().unwrap();
                    let mut done = a.copy_rows_out(state, d.id, r, e, &part, &mut stream).unwrap();
                    assert!(done.succeeded_after_wait(), "rows capture {i}");
                    r = e;
                }
                data.push(region.to_vec().unwrap());
            }
        }
        Checkpoint { positions, data }
    }

    /// `Restore`, then the runner's reconciliation.
    fn restore(&self, state: &mut Slot, cp: &Checkpoint) {
        let a = &self.adapter;
        a.begin_restore(state, &cp.positions).unwrap();
        for (i, d) in a.components().iter().enumerate() {
            let (lo, hi) = StateLayout::restore_range(d, cp.positions[i].valid_rows);
            let source = pages(cp.data[i].len());
            if !cp.data[i].is_empty() {
                source.copy_from(&cp.data[i]).unwrap();
            }
            if d.kind == ComponentKind::PrivateState {
                let mut off = 0;
                while off < d.state_bytes {
                    let n = PIECE.min(d.state_bytes - off);
                    let mut stream = self.streams.try_acquire().unwrap();
                    let mut done = a
                        .load_private_piece(
                            state,
                            d.id,
                            off,
                            &source.sub(off, n).unwrap(),
                            &mut stream,
                        )
                        .unwrap();
                    assert!(done.succeeded_after_wait(), "private load {i}");
                    off += n;
                }
            } else {
                let mut r = lo;
                while r < hi {
                    let e = (r + ROWS).min(hi);
                    let part = source
                        .sub((r - lo) as usize * d.row_bytes, (e - r) as usize * d.row_bytes)
                        .unwrap();
                    let mut stream = self.streams.try_acquire().unwrap();
                    let mut done = a.copy_rows_in(state, d.id, r, e, &part, &mut stream).unwrap();
                    assert!(done.succeeded_after_wait(), "rows load {i}");
                    r = e;
                }
            }
        }
        assert!(a.validate(state, &cp.positions).unwrap(), "Validate refused the restore");
        let position = cp.positions[0].valid_rows as usize;
        self.runner.reconcile_state(state, position).unwrap();
    }

    fn prompt_tokens(&self, len: usize) -> Vec<Token> {
        self.ids[..len].iter().map(|&t| t as Token).collect()
    }

    /// The measured noise floor, once: the same prompt and continuation in
    /// two slots, no cache involved.
    fn noise(&mut self) -> f64 {
        if let Some(noise) = self.noise {
            return noise;
        }
        let prompt = self.prompt_tokens(N);
        let more: Vec<i32> = self.ids[N..N + TAIL].to_vec();
        let mut runs = Vec::new();
        for _ in 0..2 {
            let mut s = self.slot();
            self.prefill(&mut s, &prompt, 0);
            let at_n = self.logits(&mut s);
            let cont = self.run(&mut s, &more);
            runs.push((at_n, cont));
        }
        let noise = max_diff(&runs[0].0, &runs[1].0).max(max_diff(&runs[0].1, &runs[1].1));
        eprintln!(
            "run-to-run noise (max |dlogit|, identical prefill + continuation): {noise:.3e}{}",
            if noise == 0.0 { " (deterministic: comparisons are bit-exact)" } else { " (8x)" }
        );
        self.noise = Some(noise);
        noise
    }
}

fn same(a: &[f32], b: &[f32], noise: f64) -> bool {
    let d = max_diff(a, b);
    if noise == 0.0 { d == 0.0 } else { d <= 8.0 * noise }
}

/// Part 0: a restored prefix plus a tail prefill equals one prefill of the
/// whole prompt, bit for bit; every chunk, however short, takes the same
/// per-token arithmetic.
#[test]
fn chunk_invariance() {
    let f = fixture();
    let p = CHUNK_PROMPT;
    let prompt: Vec<i32> = f.ids[..p].to_vec();
    let cont: Vec<i32> = f.ids[p..p + 4].to_vec();
    let mut reference = f.slot();
    f.forward(&mut reference, &prompt);
    let want = f.finish(&mut reference, &cont);
    let mut splits: Vec<Vec<usize>> = Vec::new();
    for k in [1, 2, 3, 7, 8, 9, 31, 44, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025]
    {
        if k < p {
            splits.push(vec![p - k, k]);
        }
    }
    for k in [2047, 2048, 2049, 3000] {
        if k < p {
            splits.push(vec![k, p - k]);
        }
    }
    splits.push(vec![p / 3, p / 3, p - 2 * (p / 3)]);
    splits.push((0..p).step_by(37).map(|at| 37.min(p - at)).collect());
    let mut bad = 0;
    for split in &splits {
        let mut s = f.slot();
        let mut at = 0;
        for &len in split {
            f.forward(&mut s, &prompt[at..at + len]);
            at += len;
        }
        let d = max_diff(&f.finish(&mut s, &cont), &want);
        eprintln!(
            "{} chunks {split:?}: max |dlogit| {d:.3e}",
            if d == 0.0 { "same" } else { "DIFF" }
        );
        bad += usize::from(d != 0.0);
    }
    // The server's case: a checkpoint of the prefix restored into a fresh
    // slot, then the tail.
    for k in [1, 44] {
        let mut s = f.slot();
        f.forward(&mut s, &prompt[..p - k]);
        let pre = f.capture(&mut s);
        let mut q = f.slot();
        f.restore(&mut q, &pre);
        f.forward(&mut q, &prompt[p - k..]);
        let d = max_diff(&f.finish(&mut q, &cont), &want);
        eprintln!(
            "{} restore {} + {k}: max |dlogit| {d:.3e}",
            if d == 0.0 { "same" } else { "DIFF" },
            p - k
        );
        bad += usize::from(d != 0.0);
    }
    assert_eq!(bad, 0, "chunkings or restores differ from one prefill");
}

/// Part 1: a checkpoint after the rings wrapped restores into a fresh slot
/// and into a used one; the guard is called before rows are overwritten, and
/// captures work inside it.
#[test]
fn capture_and_restore() {
    let mut f = fixture();
    let noise = f.noise();
    let prompt = f.prompt_tokens(N);
    let more: Vec<i32> = f.ids[N..N + TAIL].to_vec();
    let before = f.guard.counts().overwrites;
    let mut a = f.slot();
    f.guard.counts().capture_inside = true;
    f.prefill(&mut a, &prompt, 0);
    f.guard.counts().capture_inside = false;
    {
        let counts = f.guard.counts();
        eprintln!(
            "A prefilled {N} tokens; guard overwrites={}, in-callback captures={}",
            counts.overwrites - before,
            counts.reentrant_captures
        );
        assert!(counts.overwrites > before, "the guard was never called");
        assert!(counts.reentrant_captures > 0, "no capture ran inside a guard callback");
    }
    let logits_at_n = f.logits(&mut a);
    let cp = f.capture(&mut a);
    let bytes: usize = cp.data.iter().map(Vec::len).sum();
    eprintln!(
        "checkpoint at {N}: {} components, {:.1} MiB",
        cp.data.len(),
        bytes as f64 / 1048576.0
    );
    let reference = f.run(&mut a, &more);

    let mut b = f.slot();
    f.restore(&mut b, &cp);
    assert_eq!(b.engine().session().position(), N, "restored position");
    assert_eq!(f.logits(&mut b), logits_at_n, "restored logits differ from the captured ones");
    let got = f.run(&mut b, &more);
    assert!(
        same(&got, &reference, noise),
        "logits after a restore differ from the uninterrupted run"
    );

    // A restore into a slot that holds another sequence (the cache reuses
    // slots), then an invalidation back to an empty slot.
    let mut x = f.slot();
    let other: Vec<i32> = f.ids[100..800].to_vec();
    let _ = f.run(&mut x, &other);
    f.restore(&mut x, &cp);
    let again = f.run(&mut x, &more);
    assert!(same(&again, &reference, noise), "restore into a used slot differs");
    assert!(f.adapter.invalidate(&mut x), "Invalidate");
    assert_eq!(x.engine().session().position(), 0, "slot not empty after Invalidate");
    assert!(f.logits(&mut x).is_empty(), "slot keeps logits after Invalidate");
}

/// Runs `session`'s pass of `tokens` split into `groups` layer groups,
/// calling `between` at every pause (Gufo's yield); the number of pauses.
fn layered(
    engine: &Mutex<Engine>,
    session: &mut Session,
    tokens: &[i32],
    groups: usize,
    between: &mut dyn FnMut(&mut Engine),
) -> usize {
    let mut e = engine.lock().unwrap_or_else(PoisonError::into_inner);
    let mut progress =
        e.begin_forward(session, tokens, groups, &[], false, PassCall::default()).unwrap();
    let mut pauses = 0;
    while let ForwardProgress::Paused = progress {
        pauses += 1;
        assert!(session.paused(), "a paused pass left its session");
        between(&mut e);
        progress = e.resume_forward(session, PassCall::default()).unwrap();
    }
    assert!(!session.paused(), "an ended pass stays paused");
    pauses
}

/// Parts 2 and 3: layered prefills whose pauses decode, or prefill 70
/// tokens on, another session.
#[test]
fn layered_prefill() {
    let mut f = fixture();
    let noise = f.noise();
    let ids = f.ids.clone();
    let prompt: Vec<i32> = ids[..N].to_vec();
    let more: Vec<i32> = ids[N..N + TAIL].to_vec();
    let mut reference = f.slot();
    for chunk in prompt.chunks(U) {
        f.forward(&mut reference, chunk);
    }
    let logits_at_n = f.logits(&mut reference);
    let ref_more = f.run(&mut reference, &more);

    let mut c = f.slot();
    let mut d = f.slot();
    let dprompt: Vec<i32> = ids[N + TAIL + 100..N + TAIL + 164].to_vec();
    let _ = f.run(&mut d, &dprompt);
    let mut yielded: Vec<Vec<f32>> = Vec::new();
    let mut pauses = 0;
    {
        let d_session = session(&mut d);
        let c_session = session(&mut c);
        let mut between = |e: &mut Engine| {
            let token = ids[N + TAIL + 200 + yielded.len() + 1];
            e.decode(d_session, token).unwrap();
            yielded.push(e.logits(d_session).unwrap().to_vec());
        };
        for chunk in prompt.chunks(U) {
            pauses += layered(f.model(), c_session, chunk, 8, &mut between);
        }
    }
    assert!(yielded.len() >= 7, "expected at least 7 pauses, got {}", yielded.len());
    assert_eq!(pauses, yielded.len());
    assert!(same(&f.logits(&mut c), &logits_at_n, noise), "layered prefill logits differ");
    // Rows written across pauses are intact.
    let c_more = f.run(&mut c, &more);
    assert!(same(&c_more, &ref_more, noise), "tokens after a layered prefill differ");
    let mut d2 = f.slot();
    let _ = f.run(&mut d2, &dprompt);
    for (k, want) in yielded.iter().enumerate() {
        f.engine().decode(session(&mut d2), ids[N + TAIL + 200 + k + 1]).unwrap();
        assert!(same(&f.logits(&mut d2), want, noise), "decode during a pause differs at {k}");
    }
    eprintln!("PASS layered prefill: {} pauses", yielded.len());

    // Another forward inside the pauses replaces the dense work items and
    // the shared scratch; the paused pass must restore them.
    let yield_ids = |k: usize| (N + TAIL + 400 + k * 70) % (ids.len() - 70);
    let mut e = f.slot();
    let mut g = f.slot();
    let mut h = f.slot();
    let mut e_logits: Vec<Vec<f32>> = Vec::new();
    {
        let e_session = session(&mut e);
        let g_session = session(&mut g);
        let mut between = |eng: &mut Engine| {
            let off = yield_ids(e_logits.len());
            let mut all = Vec::new();
            let mut sink = |_: usize, _: usize, rows: &[f32]| all.extend_from_slice(rows);
            eng.forward(e_session, &ids[off..off + 70], Some(&mut sink), None, &[], &[], None)
                .unwrap();
            e_logits.push(all);
        };
        for chunk in prompt.chunks(U) {
            layered(f.model(), g_session, chunk, 6, &mut between);
        }
    }
    assert!(same(&f.logits(&mut g), &logits_at_n, noise), "prefill in pauses: logits differ");
    for (k, want) in e_logits.iter().enumerate() {
        let off = yield_ids(k);
        let got = f.run(&mut h, &ids[off..off + 70]);
        assert!(same(&got, want, noise), "prefill during a pause differs at {k}");
    }
    eprintln!("PASS layered prefill with {} paused 70-token prefills", e_logits.len());
}

/// The logits of the checkpoints `consumer` collected, by boundary index.
fn checkpoint_logits(
    store: &mut Vec<(usize, Vec<f32>)>,
) -> impl FnMut(usize, &PrefillCheckpoint<'_>) -> gufo_inkling2::engine::Result<()> + '_ {
    move |index, cp| {
        store.push((index, cp.logits.to_vec()));
        Ok(())
    }
}

/// Two sessions' layered passes paused at once: A's pass of the whole
/// prompt (three ubatches, 8 groups, an interior checkpoint in its first
/// ubatch) and, begun in A's first pause, B's pass of one ubatch (5 groups,
/// an interior checkpoint whose storage B keeps, so it is B's own while A's
/// holds the engine's). They advance alternately, with D decoding between,
/// and every result equals its unsplit counterpart.
#[test]
fn nested_paused_passes() {
    let mut f = fixture();
    let noise = f.noise();
    let ids = f.ids.clone();
    let a_prompt: Vec<i32> = ids[..N].to_vec();
    let b_prompt: Vec<i32> = ids[1000..1000 + 3100].to_vec();
    let (a_cp, b_cp) = (700usize, 1900usize);
    let cont: Vec<i32> = ids[N..N + 4].to_vec();
    let b_cont: Vec<i32> = ids[4100..4104].to_vec();
    // References: unsplit passes, and passes that stop at the checkpoints.
    let refs = |f: &Fixture, prompt: &[i32], cp: usize, cont: &[i32]| {
        let mut r = f.slot();
        f.forward(&mut r, &prompt[..cp]);
        let at_cp = f.logits(&mut r);
        let mut r = f.slot();
        f.forward(&mut r, prompt);
        (at_cp, f.finish(&mut r, cont))
    };
    let (a_ref_cp, a_ref) = refs(&f, &a_prompt, a_cp, &cont);
    let (b_ref_cp, b_ref) = refs(&f, &b_prompt, b_cp, &b_cont);
    let mut d = f.slot();
    let dprompt: Vec<i32> = ids[N + TAIL + 100..N + TAIL + 164].to_vec();
    let _ = f.run(&mut d, &dprompt);

    let mut a = f.slot();
    let mut b = f.slot();
    let mut a_cps = Vec::new();
    let mut b_cps = Vec::new();
    let mut decoded: Vec<Vec<f32>> = Vec::new();
    let mut both_paused = 0;
    {
        let a_session = session(&mut a);
        let b_session = session(&mut b);
        let d_session = session(&mut d);
        let mut e = f.engine();
        let mut a_consume = checkpoint_logits(&mut a_cps);
        let consumer: CheckpointConsumer<'_> = &mut a_consume;
        let call = PassCall { on_checkpoint: Some(consumer), ..PassCall::default() };
        let mut a_progress =
            e.begin_forward(a_session, &a_prompt, 8, &[a_cp], false, call).unwrap();
        let mut b_started = false;
        let mut b_consume = checkpoint_logits(&mut b_cps);
        let mut b_storage = None;
        while let ForwardProgress::Paused = a_progress {
            // B begins in A's first pause, then runs one group per pause.
            let b_call = PassCall { on_checkpoint: Some(&mut b_consume), ..PassCall::default() };
            let b_progress = if !b_started {
                b_started = true;
                Some(e.begin_forward(b_session, &b_prompt, 5, &[b_cp], true, b_call).unwrap())
            } else if b_session.paused() {
                Some(e.resume_forward(b_session, b_call).unwrap())
            } else {
                None
            };
            if let Some(ForwardProgress::Done(storage)) = b_progress {
                b_storage = storage;
            }
            if b_session.paused() {
                both_paused += 1;
            }
            let token = ids[N + TAIL + 200 + decoded.len() + 1];
            e.decode(d_session, token).unwrap();
            decoded.push(e.logits(d_session).unwrap().to_vec());
            let call = PassCall { on_checkpoint: Some(&mut a_consume), ..PassCall::default() };
            a_progress = e.resume_forward(a_session, call).unwrap();
        }
        while b_session.paused() {
            let b_call = PassCall { on_checkpoint: Some(&mut b_consume), ..PassCall::default() };
            if let ForwardProgress::Done(storage) = e.resume_forward(b_session, b_call).unwrap() {
                b_storage = storage;
            }
        }
        let storage = b_storage.expect("B kept no checkpoint storage");
        e.return_checkpoint_storage(storage);
    }
    assert!(both_paused > 0, "the two passes were never paused at once");
    eprintln!("{both_paused} pauses with both passes paused, {} decode steps", decoded.len());
    assert_eq!(a_cps.len(), 1, "A's checkpoint");
    assert_eq!(b_cps.len(), 1, "B's checkpoint");
    assert!(same(&a_cps[0].1, &a_ref_cp, noise), "A's in-pass checkpoint logits differ");
    assert!(same(&b_cps[0].1, &b_ref_cp, noise), "B's in-pass checkpoint logits differ");
    assert!(same(&f.finish(&mut a, &cont), &a_ref, noise), "A's pass differs from an unsplit one");
    assert!(
        same(&f.finish(&mut b, &b_cont), &b_ref, noise),
        "B's pass differs from an unsplit one"
    );
    let mut d2 = f.slot();
    let _ = f.run(&mut d2, &dprompt);
    for (k, want) in decoded.iter().enumerate() {
        f.engine().decode(session(&mut d2), ids[N + TAIL + 200 + k + 1]).unwrap();
        assert!(same(&f.logits(&mut d2), want, noise), "decode between the passes differs at {k}");
    }
    eprintln!("PASS nested paused passes");
}

/// Part 4: checkpoints inside the runner's prefill steps (interior
/// boundaries and step ends; the last after the rings wrapped) restore to
/// the state of a prefill that stopped there.
#[test]
fn in_pass_checkpoints() {
    let mut f = fixture();
    let noise = f.noise();
    let ring = f.engine().ring_rows() as usize;
    let prompt = f.prompt_tokens(N);
    // Interior boundaries per step; the steps end at U, 2U and N.
    let steps: [(usize, &[usize]); 3] =
        [(0, &[700, 1500]), (U, &[U + 552]), (2 * U, &[2 * U + 104])];
    assert!(2 * U + 104 > ring, "the test no longer wraps the {ring}-row ring");
    {
        let engine = f.engine();
        for b in [700, 1500, U, U + 552, 2 * U, 2 * U + 104] {
            assert!(engine.can_capture_in_pass(0, N, b), "CanCaptureInPass rejected {b}");
        }
        // A boundary whose first window chunk the ring evicted is refused.
        assert!(!engine.can_capture_in_pass(U + 1, U, U + 2), "accepted an evicted window");
    }
    let mut slot = f.slot();
    let mut other = f.slot();
    let oprompt: Vec<i32> = f.ids[N + TAIL + 100..N + TAIL + 164].to_vec();
    let _ = f.run(&mut other, &oprompt);
    let mut pauses = 0;
    let mut checkpoints: Vec<(usize, Checkpoint)> = Vec::new();
    for (offset, bounds) in steps {
        let end = (offset + U).min(N);
        let pass = TextPrefillPass {
            prompt: &prompt[..end],
            offset,
            max_input_tokens: end - offset,
            boundaries: bounds,
            layer_groups: 4,
            ..TextPrefillPass::default()
        };
        let mut progress = f.runner.begin_prefill(&mut slot, pass).unwrap();
        let mut seen = 0;
        loop {
            match progress {
                TextPrefillProgress::Boundary(index) => {
                    assert_eq!(index, seen, "boundaries out of order");
                    let positions = f.adapter.positions(&slot);
                    assert_eq!(
                        positions[0].valid_rows as usize, bounds[index],
                        "checkpoint position"
                    );
                    checkpoints.push((bounds[index], f.capture(&mut slot)));
                    seen += 1;
                    progress = f.runner.resume_prefill(&mut slot).unwrap();
                }
                TextPrefillProgress::Paused => {
                    assert_eq!(seen, 0, "the pass paused after a boundary");
                    // Another session decodes between the groups.
                    pauses += 1;
                    f.engine().decode(session(&mut other), f.ids[N + TAIL + 300 + pauses]).unwrap();
                    progress = f.runner.resume_prefill(&mut slot).unwrap();
                }
                TextPrefillProgress::Done(step) => {
                    assert_eq!(step.consumed_tokens, end - offset);
                    break;
                }
                _ => panic!("unexpected prefill progress"),
            }
        }
        assert_eq!(seen, bounds.len(), "checkpoints not delivered");
        checkpoints.push((end, f.capture(&mut slot)));
    }
    for (b, cp) in &checkpoints {
        let b = *b;
        let mut reference = f.slot();
        f.prefill(&mut reference, &prompt[..b], 0);
        let ref_logits = f.logits(&mut reference);
        let cont: Vec<i32> = f.ids[b..b + 24].to_vec();
        let ref_cont = f.run(&mut reference, &cont);
        let mut restored = f.slot();
        f.restore(&mut restored, cp);
        assert_eq!(restored.engine().session().position(), b, "restored in-pass position");
        assert_eq!(
            restored.engine().block(),
            reference.engine().block(),
            "restored in-pass block at {b}"
        );
        assert!(same(&f.logits(&mut restored), &ref_logits, noise), "in-pass logits differ at {b}");
        let got = f.run(&mut restored, &cont);
        assert!(same(&got, &ref_cont, noise), "in-pass continuation differs at {b}");
    }
    assert!(pauses >= 3 * 3, "expected 3 pauses per step, got {pauses}");
    eprintln!("PASS in-pass checkpoints: {} boundaries, {pauses} pauses", checkpoints.len());
}

/// The selections of `adapted_interior_checkpoints`: a generated adapter of
/// every block's routed down projection (rank 16 on block 0, which tiles in
/// prefill, rank 1 elsewhere), and an ablation vector of a seeded direction
/// per block alone, which fuses into the post-convolutions.
fn interior_selections(engine: &mut Engine, dir: &std::path::Path) -> [Arc<TextLoraSelection>; 2] {
    let file = MappedFile::open(model_path()).unwrap();
    let gguf = Gguf::parse(file.bytes()).unwrap();
    let arch = String::from_utf8_lossy(gguf.string("general.architecture").unwrap()).into_owned();
    let mut metadata = text_lora_metadata(&arch);
    metadata.add_f32("adapter.lora.alpha", 0.000_976_562_5);
    let mut factors = Vec::new();
    for block in 0..24u64 {
        let rank = if block == 0 { 16 } else { 1 };
        let name = format!("blk.{block}.ffn_down_exps.weight");
        factors.push(FactorFixture::new(&format!("{name}.lora_a"), &[1152, rank, 128]));
        factors.push(FactorFixture::new(&format!("{name}.lora_b"), &[rank, 2304, 128]));
    }
    let experts = dir.join("experts.gguf");
    write_text_lora(&experts, &metadata, &factors, 3104);
    let directions: Vec<_> = (0..24)
        .map(|block| {
            let values =
                (0..2304).map(|i| if (i * 7 + block * 13) % 97 == 0 { 0.5 } else { 0.0 }).collect();
            ControlDirection::new(&format!("direction.{block}"), values)
        })
        .collect();
    let vector = dir.join("steering.gguf");
    write_control_vector(&vector, &directions, "controlvector", Some(&arch), 24);
    let term = |registration: &TextLoraRegistration| TextLoraTerm {
        handle: Arc::clone(&registration.handle),
        scale: 1.0,
        multipliers: registration
            .ranks
            .iter()
            .map(|&rank| text_lora_multiplier(1.0, registration.alpha, rank).unwrap())
            .collect(),
    };
    let lora = engine.register_lora(experts.to_str().unwrap()).unwrap();
    let steering = engine
        .register_steering(vector.to_str().unwrap(), TextAdapterKind::SteeringAblation)
        .unwrap();
    [Arc::new(vec![term(&lora)]), Arc::new(vec![term(&steering)])]
}

/// Part 5: an in-pass checkpoint captures the routed tail's history from
/// the adapted pair rows, or the steered writes of a fused steering
/// selection; restoring it under the same selection equals a prefill
/// stopped there.
#[test]
fn adapted_interior_checkpoints() {
    const PROMPT: usize = 600;
    const BOUNDARY: usize = 300;
    let mut f = fixture();
    let noise = f.noise();
    let directory = TemporaryDirectory::new("gufo-inkling2-cache-lora");
    let selections = interior_selections(&mut f.engine(), directory.path());
    let prompt = f.prompt_tokens(PROMPT);
    let cont: Vec<i32> = f.ids[PROMPT..PROMPT + 24].to_vec();
    assert!(f.engine().can_capture_in_pass(0, PROMPT, BOUNDARY), "boundary not capturable");
    let stopped = |f: &Fixture, selection: Option<&Arc<TextLoraSelection>>| {
        let mut slot = f.slot();
        f.engine().install_lora(session(&mut slot), selection.cloned()).unwrap();
        f.prefill(&mut slot, &prompt[..BOUNDARY], 0);
        let mut logits = f.logits(&mut slot);
        logits.extend(f.run(&mut slot, &cont));
        logits
    };
    let stock = stopped(&f, None);
    for (selection, what) in selections.iter().zip(["expert adapter", "fused ablation"]) {
        let want = stopped(&f, Some(selection));
        assert!(!same(&want, &stock, noise), "the {what} changed nothing");
        let mut source = f.slot();
        f.engine().install_lora(session(&mut source), Some(Arc::clone(selection))).unwrap();
        let pass = TextPrefillPass {
            prompt: &prompt,
            offset: 0,
            max_input_tokens: PROMPT,
            boundaries: &[BOUNDARY],
            ..TextPrefillPass::default()
        };
        let mut progress = f.runner.begin_prefill(&mut source, pass).unwrap();
        let mut checkpoint = None;
        loop {
            match progress {
                TextPrefillProgress::Boundary(0) => {
                    checkpoint = Some(f.capture(&mut source));
                    progress = f.runner.resume_prefill(&mut source).unwrap();
                }
                TextPrefillProgress::Paused => {
                    progress = f.runner.resume_prefill(&mut source).unwrap();
                }
                TextPrefillProgress::Done(step) => {
                    assert_eq!(step.consumed_tokens, PROMPT);
                    break;
                }
                _ => panic!("unexpected prefill progress"),
            }
        }
        let checkpoint = checkpoint.expect("the interior checkpoint was not delivered");
        let mut restored = f.slot();
        f.engine().install_lora(session(&mut restored), Some(Arc::clone(selection))).unwrap();
        f.restore(&mut restored, &checkpoint);
        let mut got = f.logits(&mut restored);
        got.extend(f.run(&mut restored, &cont));
        assert!(same(&got, &want, noise), "{what}: the restored checkpoint differs from prefill");
    }
    eprintln!("PASS adapted interior checkpoints at {BOUNDARY} of {PROMPT}");
}
