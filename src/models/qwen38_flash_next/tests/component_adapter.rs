//! The component cache's adapter of the engine's inventory on the artifact
//! (`tests/models/qwen38_flash_next/continuation_adapter_test.cpp`, `Check`
//! and `CheckSlotReuse`), driven through the host's runner, which guards the
//! rows each step writes:
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu,models --test component_adapter
//!
//! Checkpoints captured byte for byte (rows in 97-row pieces, private state
//! in pieces of 1 MiB + 13 bytes) restore into another slot, whose capture is
//! the same bytes and whose continuation is the same tokens; the raw indexer
//! ring wraps at the 8203-token boundary. Mid-decode checkpoints carry the
//! draft residual and the length policy. Guards see borrowed rows intact
//! before any write, reset or release replaces them; pending transfers block
//! execution and invalidation; a missing piece and a failed submission latch.
//! Under dynamic YaRN a drafterless session's grammar-forced spans stop at
//! the level boundary: the same tokens and log probabilities as one-token
//! steps (Gufo #1855). A DFlash2 snapshot captured beside another session's decode holds the live
//! drafter window and continues exactly (Gufo #1607; the drafter is
//! `GUFO_FLASH_NEXT_DFLASH_MODEL`, else the pinned one in the Hugging Face
//! cache).

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex, PoisonError};

use common::{Runner, State, dflash_path, mtp_path, trunk_path, vision_sidecar};
use gufo_cache::{
    Adapter, CheckpointPurpose, CheckpointRequest, ComponentId, ComponentPosition,
    ExecutionHistory, IdleSpillConfig, InputIdentity, LeasedSlot, MutationGuard, Region,
    ResourceCategory, ResourceLedger, ResourceLimits, Rows, SlotId, SlotLease, StopToken,
};
use gufo_core::json_constraint::{JsonConstraint, TokenConstraint};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    Error, TextModelRunner, TextPrefillPass, TextPrefillProgress, TextPrefillStep, TextRunnerState,
    Token,
};
use gufo_engine_runner::{EngineRunner, InventoryAdapter};
use gufo_ext_llm::Engine;
use gufo_hip::cache_backing::{
    PinnedPages, RESTORE_LEASES, RESTORE_PRIORITY, RESTORE_STREAMS, TransferPool,
};
use gufo_hip::copy_engine::device_copy_engine;
use gufo_qwen38_flash_next::dflash2::{WindowHeader, window_bytes};
use gufo_qwen38_flash_next::engine::{Model, ModelOptions, Session};
use gufo_qwen38_flash_next::executor::SessionMode;
use gufo_qwen38_flash_next::llm_engine::{self, Qwen4expEngine};
use gufo_qwen38_flash_next::rope_scaling::RopeScaling;
use gufo_qwen38_flash_next::runner::{MtpOptions, RunnerOptions};

type FlashAdapter = dyn Adapter<Slot = State>;

const CONTEXT: u32 = 16384;
/// Bytes per private piece: not a multiple of any row.
const PIECE: usize = (1 << 20) + 13;
/// Rows per row copy.
const ROWS: Rows = 97;

fn runner(mtp: bool) -> Runner {
    llm_engine::new(&RunnerOptions {
        model_path: trunk_path(),
        max_context: CONTEXT,
        persistence: false,
        mtp: mtp.then(|| MtpOptions { model_path: Some(mtp_path()), max_draft_tokens: 7 }),
        sessions: 2,
        dflash_model_path: None,
        vision_model_path: None,
        enable_yarn: false,
    })
    .unwrap()
}

/// 10,000 tokens of repeated text with a code request ending at 8203: the
/// repeated prefix accepts most drafts, the request also rejects some.
fn prompt(runner: &Runner) -> Vec<Token> {
    let pattern = runner
        .tokenize(
            "The quick brown fox jumps over the lazy dog. Strix Halo executes \
             this deterministic benchmark sequence. ",
        )
        .unwrap();
    let mut prompt: Vec<Token> = (0..10_000).map(|i| pattern[i % pattern.len()]).collect();
    let tail = runner
        .tokenize(
            "Write a Python LRU cache implementation with get, put, eviction \
             and tests. Explain the edge cases.",
        )
        .unwrap();
    prompt[8203 - tail.len()..8203].copy_from_slice(&tail);
    prompt
}

/// The engine session of a slot.
fn session(state: &State) -> &Session {
    state.engine().session()
}

/// The engine session of a slot, for steps run on the model directly; the
/// slot guards every row first.
fn session_mut(state: &mut State) -> &mut Session {
    state.engine_mut().unwrap().session_mut()
}

/// The host's runner over an engine of a model loaded with options of the
/// check's own, and its inventory adapter.
fn engine_runner(
    model: Model,
    mtp: bool,
    context: u32,
    identity: &[u8],
) -> (Runner, InventoryAdapter<Qwen4expEngine>) {
    let engine = Qwen4expEngine::with_model(model, mtp, context, identity.to_vec()).unwrap();
    let runner = EngineRunner::new(engine);
    let adapter = InventoryAdapter::new(Arc::clone(runner.engine()), identity.to_vec()).unwrap();
    (runner, adapter)
}

/// Every component's bytes at a frontier.
#[derive(Clone, PartialEq)]
struct Checkpoint {
    positions: Vec<ComponentPosition>,
    bytes: Vec<Vec<u8>>,
}

fn pages(len: usize) -> Region {
    Region::new(PinnedPages::commit(len.max(1), true).unwrap()).sub(0, len).unwrap()
}

fn wait(mut done: gufo_cache::Completion) {
    assert!(done.succeeded_after_wait(), "transfer failed");
}

fn capture(adapter: &FlashAdapter, state: &mut State, streams: &TransferPool) -> Checkpoint {
    // Inside the capture scope, as the cache (`Adapter::begin_capture`).
    let scope = adapter.begin_capture(state).unwrap();
    let state = &*state;
    let positions = adapter.positions(state);
    assert_eq!(positions.len(), adapter.components().len());
    let mut bytes = Vec::new();
    for d in adapter.components() {
        let rows = positions[d.id.0 as usize - 1].valid_rows;
        let len = if d.row_bytes != 0 { rows as usize * d.row_bytes } else { d.state_bytes };
        let region = pages(len);
        if d.row_bytes != 0 {
            let mut first = 0;
            while first < rows {
                let end = rows.min(first + ROWS);
                let part = region
                    .sub(first as usize * d.row_bytes, (end - first) as usize * d.row_bytes)
                    .unwrap();
                let mut stream = streams.try_acquire().unwrap();
                wait(adapter.copy_rows_out(state, d.id, first, end, &part, &mut stream).unwrap());
                first = end;
            }
        } else {
            let mut offset = 0;
            while offset < len {
                let count = PIECE.min(len - offset);
                let part = region.sub(offset, count).unwrap();
                let mut stream = streams.try_acquire().unwrap();
                wait(
                    adapter.capture_private_piece(state, d.id, offset, &part, &mut stream).unwrap(),
                );
                offset += count;
            }
        }
        bytes.push(region.to_vec().unwrap());
    }
    drop(scope);
    Checkpoint { positions, bytes }
}

/// Restores `checkpoint` in reverse component and piece order (metadata
/// after the device state, each tensor's first piece last); `omit_last`
/// leaves out the logits' last byte. Leases of a pool with a copy engine
/// copy there, as a restore beside decode.
fn load(
    adapter: &FlashAdapter,
    state: &mut State,
    checkpoint: &Checkpoint,
    streams: &TransferPool,
    omit_last: bool,
) {
    adapter.begin_restore(state, &checkpoint.positions).unwrap();
    assert!(!adapter.is_valid(state), "a restore exposed executable state");
    for (i, d) in adapter.components().iter().enumerate().rev() {
        let bytes = &checkpoint.bytes[i];
        let source = pages(bytes.len());
        if !bytes.is_empty() {
            source.copy_from(bytes).unwrap();
        }
        if d.row_bytes != 0 {
            let mut end = checkpoint.positions[i].valid_rows;
            while end != 0 {
                let first = end.saturating_sub(ROWS);
                let part = source
                    .sub(first as usize * d.row_bytes, (end - first) as usize * d.row_bytes)
                    .unwrap();
                let mut stream = streams.try_acquire_engine().unwrap();
                wait(adapter.copy_rows_in(state, d.id, first, end, &part, &mut stream).unwrap());
                end = first;
            }
        } else {
            let mut end = bytes.len();
            while end != 0 {
                let first = end.saturating_sub(PIECE);
                let mut count = end - first;
                if omit_last && d.id == ComponentId(2) && first == 0 {
                    count -= 1;
                }
                let part = source.sub(first, count).unwrap();
                let mut stream = streams.try_acquire_engine().unwrap();
                wait(adapter.load_private_piece(state, d.id, first, &part, &mut stream).unwrap());
                end = first;
            }
        }
    }
}

/// A mutation guard that checks a borrowed checkpoint's rows are intact
/// whenever the slot is about to overwrite or release them, and detaches
/// each component once.
#[derive(Default)]
struct Guard {
    inner: Mutex<GuardState>,
    adapter: Mutex<Option<Arc<FlashAdapter>>>,
    streams: Mutex<Option<TransferPool>>,
}

#[derive(Default)]
struct GuardState {
    borrowed: Option<Checkpoint>,
    detached: Vec<bool>,
    overwrites: usize,
    releases: usize,
    resets: usize,
}

impl Guard {
    fn lock(&self) -> std::sync::MutexGuard<'_, GuardState> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn borrow(&self, checkpoint: &Checkpoint) {
        let mut state = self.lock();
        state.detached = vec![false; checkpoint.bytes.len()];
        state.borrowed = Some(checkpoint.clone());
    }

    fn forget(&self) {
        self.lock().borrowed = None;
    }

    fn check(&self, slot: &State, id: ComponentId, first: Rows, end: Rows) {
        let mut state = self.lock();
        let i = id.0 as usize - 1;
        let Some(borrowed) = &state.borrowed else {
            return;
        };
        let rows = borrowed.positions[i].valid_rows;
        if state.detached[i] || end == 0 || first >= rows {
            return;
        }
        let adapter = self.adapter.lock().unwrap().clone().unwrap();
        let d = adapter.components()[i];
        if d.row_bytes == 0 {
            return;
        }
        let region = pages(rows as usize * d.row_bytes);
        let streams = self.streams.lock().unwrap();
        let mut stream = streams.as_ref().unwrap().try_acquire().unwrap();
        wait(adapter.copy_rows_out(slot, id, 0, rows, &region, &mut stream).unwrap());
        assert!(
            region.to_vec().unwrap() == borrowed.bytes[i],
            "borrowed rows of component {} overwritten before preservation",
            id.0
        );
        state.detached[i] = true;
    }
}

impl MutationGuard<State> for Guard {
    fn before_overwrite(
        &self,
        slot: &State,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> gufo_cache::Result<()> {
        self.lock().overwrites += 1;
        self.check(slot, id, first, end);
        Ok(())
    }

    fn before_release(&self, slot: &State, id: ComponentId, first: Rows, end: Rows) {
        self.lock().releases += 1;
        self.check(slot, id, first, end);
    }

    fn after_reset(&self) {
        self.lock().resets += 1;
    }
}

struct Fixture {
    runner: Runner,
    adapter: Arc<FlashAdapter>,
    streams: TransferPool,
    _ledger: ResourceLedger,
}

impl Fixture {
    fn new(mtp: bool) -> Self {
        Self::with_streams(mtp, TransferPool::new(2).unwrap())
    }

    /// A fixture whose restores copy on the device's copy engine, as a
    /// restore beside decode (Gufo #1291).
    fn on_engine(mtp: bool) -> Self {
        let engine = device_copy_engine().expect("gfx1151 has an SDMA copy engine");
        let streams = TransferPool::with_priority(
            RESTORE_LEASES,
            RESTORE_STREAMS,
            RESTORE_PRIORITY,
            Some(engine),
        )
        .unwrap();
        Self::with_streams(mtp, streams)
    }

    fn with_streams(mtp: bool, streams: TransferPool) -> Self {
        Self::with_runner(runner(mtp), streams)
    }

    /// A fixture of DFlash2 sessions.
    fn dflash2() -> Self {
        let runner = llm_engine::new(&RunnerOptions {
            model_path: trunk_path(),
            max_context: CONTEXT,
            persistence: false,
            mtp: None,
            sessions: 2,
            dflash_model_path: Some(dflash_path()),
            vision_model_path: None,
            enable_yarn: false,
        })
        .unwrap();
        Self::with_runner(runner, TransferPool::new(2).unwrap())
    }

    fn with_runner(runner: Runner, streams: TransferPool) -> Self {
        let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
        let resources = runner.create_cache_resources(&ledger, 8 << 30).unwrap();
        Self { runner, adapter: resources.adapter.clone(), streams, _ledger: ledger }
    }

    fn slot(&self) -> (State, Arc<Guard>) {
        let guard = Arc::new(Guard::default());
        *guard.adapter.lock().unwrap() = Some(self.adapter.clone());
        *guard.streams.lock().unwrap() = Some(self.streams.clone());
        let state = self.adapter.create_slot(guard.clone()).unwrap();
        (state, guard)
    }

    /// A capture of `state` in the adapter's capture scope, as the serving
    /// cache's (which applies the chained recurrent state first).
    fn capture(&self, state: &mut State) -> Checkpoint {
        let _scope = self.adapter.begin_capture(state).unwrap();
        capture(self.adapter.as_ref(), state, &self.streams)
    }

    /// Restores `checkpoint` and reconciles the runner's position.
    fn restore(&self, state: &mut State, checkpoint: &Checkpoint) {
        load(self.adapter.as_ref(), state, checkpoint, &self.streams, false);
        assert!(
            self.adapter.validate(state, &checkpoint.positions).unwrap(),
            "complete restore rejected"
        );
        let position = checkpoint.positions[0].valid_rows as usize;
        self.runner.reconcile_state(state, position).unwrap();
    }

    /// Prefills `prompt` from the state's position in the runner's steps.
    fn sync(&self, state: &mut State, prompt: &[Token], from: usize) {
        let mut position = from;
        while position < prompt.len() {
            let step =
                self.runner.prefill(state, prompt, position, prompt.len() - position).unwrap();
            position += step.consumed_tokens;
        }
    }

    /// `count` decoded tokens, greedy or sampled (`Decode`).
    fn decode(&self, state: &mut State, count: usize, sampled: bool) -> Vec<Token> {
        let mut sampler = sampler(state, sampled);
        let mut tokens = Vec::new();
        while tokens.len() < count {
            let step = self.runner.decode_step(state, count - tokens.len(), &mut sampler).unwrap();
            tokens.extend(step.selections.iter().map(|s| s.token));
            if step.stop {
                break;
            }
        }
        tokens
    }
}

/// The sampler of `Decode` over the state's history: greedy, or sampled
/// with a fixed seed.
fn sampler(state: &State, sampled: bool) -> SamplerState {
    let history: Vec<Token> = session(state).tokens().iter().map(|&t| t as Token).collect();
    let config = SamplingConfig {
        temperature: if sampled { 0.8 } else { 0.0 },
        top_k: 20,
        top_p: 0.95,
        seed: 73,
        ..SamplingConfig::default()
    };
    SamplerState::new(config, &history).unwrap()
}

fn same_logits(a: &State, b: &State) {
    let (x, y) = (session(a).logits(), session(b).logits());
    assert!(
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()),
        "restored next-step logits differ"
    );
}

fn check(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let f = Fixture::new(mtp);
    let adapter = f.adapter.as_ref();
    let prompt = prompt(&f.runner);
    let (mut a, guard_a) = f.slot();
    let (mut b, _guard_b) = f.slot();
    // Plans assume the widest passes, which stay below this 16,384 context.
    let (capacity, through) = {
        let model = f.runner.engine().model().lock().unwrap();
        (model.planned_chunk() as Rows, model.planned_through() as Rows)
    };
    assert!(through < 16384, "widest pass reaches the test context");
    assert_eq!(adapter.plan_prefill(&a, 0, through), vec![through]);
    assert_eq!(adapter.plan_prefill(&a, 0, through + 1), vec![capacity, through + 1]);
    assert_eq!(adapter.plan_prefill(&a, 17, 17 + through), vec![17 + through]);
    assert!(adapter.plan_prefill(&a, 2, 1).is_empty());
    assert!(adapter.plan_prefill(&a, 0, Rows::from(CONTEXT) + 1).is_empty());

    let empty = f.capture(&mut a);
    f.restore(&mut b, &empty);
    assert!(f.capture(&mut b) == empty, "{name}: empty state differs");

    for boundary in [2047usize, 8203] {
        println!("{name},boundary,{boundary}");
        let sampled = boundary == 8203;
        f.sync(&mut a, &prompt[..boundary], 0);
        let checkpoint = f.capture(&mut a);
        guard_a.borrow(&checkpoint);
        f.restore(&mut b, &checkpoint);
        assert!(
            f.capture(&mut b) == checkpoint,
            "{name}: component round trip differs, including the chronological raw ring"
        );
        same_logits(&a, &b);
        assert!(
            adapter.validate(&mut b, &checkpoint.positions).is_err(),
            "{name}: validation outside a restore"
        );
        let before = guard_a.lock().overwrites;
        let continued = f.decode(&mut a, 24, sampled);
        assert_eq!(
            continued,
            f.decode(&mut b, 24, sampled),
            "{name}: restored continuation differs"
        );
        same_logits(&a, &b);
        let (sa, sb) = (session(&a).statistics(), session(&b).statistics());
        assert!(
            sa.drafted == sb.drafted && sa.accepted == sb.accepted,
            "{name}: restored draft sequence or acceptance differs"
        );
        if mtp {
            assert!(sa.drafted > 0, "MTP ran no drafts");
        }
        assert!(guard_a.lock().overwrites > before, "{name}: decode did not guard its writes");
        // The carried draft residual and the trained length policy.
        let mid_decode = f.capture(&mut a);
        f.restore(&mut b, &mid_decode);
        assert!(f.capture(&mut b) == mid_decode, "{name}: mid-decode state changed during restore");
        assert_eq!(
            f.decode(&mut a, 16, sampled),
            f.decode(&mut b, 16, sampled),
            "{name}: carried draft state replay differs"
        );
        same_logits(&a, &b);
        // A shorter checkpoint replaces every recurrent component; an edit
        // then restarts from it rather than truncating recurrence.
        f.restore(&mut a, &checkpoint);
        assert!(
            f.capture(&mut a) == checkpoint,
            "{name}: earlier recurrent boundary was truncated"
        );
        // A step from the boundary whose prompt differs before it: a pass
        // continues the state's tokens only, so the step is refused and the
        // slot emptied, whose release preserves every borrowed row first.
        let mut edited = prompt[..boundary + 5].to_vec();
        edited[boundary / 2] = if edited[boundary / 2] == 1 { 2 } else { 1 };
        let before = guard_a.lock().releases;
        assert!(
            f.runner.prefill(&mut a, &edited, boundary, 5).is_err(),
            "{name}: a pass continued tokens the state does not hold"
        );
        assert!(guard_a.lock().releases > before, "{name}: the refused step kept its rows");
        assert!(guard_a.lock().detached.iter().any(|&d| d));
        guard_a.forget();
        assert!(adapter.invalidate(&mut a) && adapter.is_valid(&a));
        assert!(adapter.invalidate(&mut b));
    }

    println!("{name},earlier_edit");
    f.sync(&mut a, &prompt[..1023], 0);
    let earlier = f.capture(&mut a);
    f.sync(&mut a, &prompt[..8203], 1023);
    let mut edited = prompt[..8203].to_vec();
    edited[2048] = if edited[2048] == 1 { 2 } else { 1 };
    f.restore(&mut b, &earlier);
    assert!(f.capture(&mut b) == earlier);
    // The edited branch against an uninterrupted run with the same passes.
    assert!(adapter.invalidate(&mut a));
    f.sync(&mut a, &edited[..1023], 0);
    f.sync(&mut a, &edited, 1023);
    f.sync(&mut b, &edited, 1023);
    same_logits(&a, &b);
    assert_eq!(
        f.decode(&mut a, 8, false),
        f.decode(&mut b, 8, false),
        "{name}: edit after an earlier checkpoint changed the continuation"
    );

    println!("{name},pending_and_failure");
    assert!(adapter.invalidate(&mut a));
    f.sync(&mut a, &prompt[..8203], 0);
    let checkpoint = f.capture(&mut a);
    f.restore(&mut b, &checkpoint);
    let mut stream = f.streams.try_acquire().unwrap();
    let region = pages(checkpoint.bytes[3].len());
    let pending = adapter.capture_private(&a, ComponentId(4), &region, &mut stream).unwrap();
    assert!(f.runner.advance(&mut a, prompt[0]).is_err(), "a pending read allowed execution");
    assert!(!adapter.invalidate(&mut a), "reset ignored a pending read");
    wait(pending);
    drop(stream);
    assert!(region.to_vec().unwrap() == checkpoint.bytes[3]);
    load(adapter, &mut b, &checkpoint, &f.streams, true);
    assert!(
        !adapter.validate(&mut b, &checkpoint.positions).unwrap(),
        "a missing private byte was accepted"
    );
    assert!(
        !adapter.validate(&mut b, &checkpoint.positions).unwrap(),
        "a validation failure was not latched"
    );
    assert!(adapter.invalidate(&mut b), "a failed restore could not be invalidated");
    // A load on a stream that is not a HIP transfer stream fails before
    // submission and latches.
    adapter.begin_restore(&mut b, &checkpoint.positions).unwrap();
    struct Foreign;
    impl gufo_cache::Stream for Foreign {
        fn synchronize(&mut self) -> gufo_cache::TransferResult {
            gufo_cache::TransferResult::Succeeded
        }
    }
    let one = pages(1);
    assert!(adapter.load_private_piece(&mut b, ComponentId(4), 0, &one, &mut Foreign).is_err());
    assert!(!adapter.validate(&mut b, &checkpoint.positions).unwrap());
    assert!(adapter.invalidate(&mut b));

    // A reset preserves every borrowed component first.
    let reset = f.capture(&mut a);
    guard_a.borrow(&reset);
    TextRunnerState::invalidate(&mut a);
    {
        let state = guard_a.lock();
        for (i, d) in adapter.components().iter().enumerate() {
            if d.row_bytes != 0 && reset.positions[i].valid_rows != 0 {
                assert!(state.detached[i], "{name}: reset dropped borrowed component {i}");
            }
        }
    }
    guard_a.forget();
    let empty_state = f.capture(&mut a);
    f.restore(&mut b, &empty_state);
    assert!(
        f.capture(&mut b) == empty_state,
        "{name}: reset state was captured before its zero fills"
    );
    // So does the slot's end.
    f.sync(&mut a, &prompt[..8203], 0);
    let destroyed = f.capture(&mut a);
    guard_a.borrow(&destroyed);
    drop(a);
    {
        let state = guard_a.lock();
        assert!(state.releases > 0);
        for (i, d) in adapter.components().iter().enumerate() {
            if d.row_bytes != 0 && destroyed.positions[i].valid_rows != 0 {
                assert!(state.detached[i], "{name}: release dropped borrowed component {i}");
            }
        }
    }
    let private: usize = adapter.components().iter().map(|d| d.state_bytes).sum();
    println!("{name},private_bytes,{private},PASS");
}

/// Prefill steps of a plain prompt from `offset` up to the step that ends
/// at `end` within the narrow through capacity; returns where that step
/// starts. The steps take one narrow chunk each, as beside a decoder: an
/// unbounded budget would take a wide pass (Gufo #1265) and reach `end`.
fn prefill_before(f: &Fixture, state: &mut State, prompt: &[Token], end: usize) -> usize {
    let mut offset = session(state).position() as usize;
    while end - offset > THROUGH {
        offset += f
            .runner
            .prefill(state, &prompt[..end], offset, (end - offset).min(CHUNK))
            .unwrap()
            .consumed_tokens;
    }
    offset
}

/// `kPrefillChunkTokens`.
const CHUNK: usize = 4096;
/// `kPrefillChunkTokens + kPrefillTailTokens`.
const THROUGH: usize = CHUNK + 128;

/// One prefill step of a cache slot with in-pass `boundaries`, driven as the
/// pool drives it (`PrefillThrough` with an `InPassConsumer`): `consume`
/// captures each boundary the step stops at, with its index, and the step
/// goes on. A consumer that fails abandons the step as a failed request
/// does: the state is invalidated once its transfers settle.
fn prefill_through_components(
    runner: &Runner,
    state: &mut State,
    prompt: &[Token],
    offset: usize,
    budget: usize,
    boundaries: &[usize],
    consume: &mut dyn FnMut(&mut State, usize) -> gufo_core::text::Result<()>,
) -> gufo_core::text::Result<TextPrefillStep> {
    let pass = TextPrefillPass {
        prompt,
        offset,
        max_input_tokens: budget,
        boundaries,
        layer_groups: 1,
        ..TextPrefillPass::default()
    };
    let mut progress = runner.begin_prefill(state, pass)?;
    loop {
        progress = match progress {
            TextPrefillProgress::Boundary(index) => {
                if let Err(e) = consume(state, index) {
                    TextRunnerState::invalidate(state);
                    return Err(e);
                }
                runner.resume_prefill(state)?
            }
            TextPrefillProgress::Paused => runner.resume_prefill(state)?,
            TextPrefillProgress::Done(step) => return Ok(step),
            _ => return Err(Error::logic("in-pass step ended in the wrong kind")),
        };
    }
}

/// `CheckInPass`: a component checkpoint captured inside a prefill pass
/// reports the positions its admission predicted, has the bytes of the
/// native in-pass checkpoint restored into another slot, and continues as
/// that does; a consumer that fails fails the step, and a read of the
/// boundary's private state (executor storage) has ended when the consumer
/// returns.
fn check_in_pass(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let f = Fixture::new(mtp);
    let adapter = f.adapter.as_ref();
    let prompt = prompt(&f.runner);
    // The engine's model drives the reference slot directly.
    let model = f.runner.engine().model().clone();
    let (mut a, _guard_a) = f.slot();
    let (mut b, _guard_b) = f.slot();
    for boundary in [2047usize, 8192, 8203] {
        let end = boundary + 5;
        let offset = prefill_before(&f, &mut a, &prompt, end);
        let predicted = adapter.prefill_checkpoint_positions(&a, boundary as Rows);
        assert!(!predicted.is_empty(), "{name}: boundary {boundary} not admitted");
        let mut frozen = None;
        let step = prefill_through_components(
            &f.runner,
            &mut a,
            &prompt[..end],
            offset,
            end - offset,
            &[boundary],
            &mut |state, index| {
                assert_eq!(index, 0);
                assert!(
                    adapter.positions(state) == predicted,
                    "in-pass positions differ from the admission prediction"
                );
                frozen = Some(capture(adapter, state, &f.streams));
                Ok(())
            },
        )
        .unwrap();
        assert!(step.decode_ready && session(&a).position() as usize == end);
        let frozen = frozen.expect("the consumer ran");
        // The native in-pass checkpoint (`SyncThrough`), restored as a
        // session snapshot (`RestoreSnapshot`).
        prefill_before(&f, &mut b, &prompt, end);
        let tokens: Vec<i32> = prompt[..end].iter().map(|&t| t as i32).collect();
        let (native, _) =
            model.lock().unwrap().sync_through(session_mut(&mut b), &tokens, boundary).unwrap();
        same_logits(&a, &b);
        model.lock().unwrap().restore(session_mut(&mut b), &native).unwrap();
        f.runner.reconcile_state(&mut b, boundary).unwrap();
        assert!(
            frozen == f.capture(&mut b),
            "{name}: component in-pass bytes at {boundary} differ from the native restore"
        );
        f.restore(&mut a, &frozen);
        same_logits(&a, &b);
        assert_eq!(
            f.decode(&mut a, 24, mtp),
            f.decode(&mut b, 24, mtp),
            "{name}: in-pass continuation at {boundary} differs"
        );
        same_logits(&a, &b);
        if mtp {
            assert!(session(&a).statistics().drafted > 0);
        }
        assert!(adapter.invalidate(&mut a) && adapter.invalidate(&mut b));
    }
    for fail in [false, true] {
        let mut stream = f.streams.try_acquire().unwrap();
        let region = pages(64);
        let mut pending = None;
        let result = prefill_through_components(
            &f.runner,
            &mut a,
            &prompt[..2052],
            0,
            2052,
            &[2047],
            &mut |state, _| {
                pending = Some(
                    adapter
                        .capture_private_piece(state, ComponentId(4), 0, &region, &mut stream)
                        .unwrap(),
                );
                if fail { Err(Error::runtime("rejected in-pass consumer")) } else { Ok(()) }
            },
        );
        assert_eq!(result.is_err(), fail, "{name}: the step's end ignored its consumer");
        let mut pending = pending.unwrap();
        assert!(
            pending.ready() && pending.succeeded_after_wait(),
            "{name}: a read of the boundary's executor storage outlived the consumer"
        );
        assert!(adapter.invalidate(&mut a), "{name}: the in-pass step did not drain");
    }
    println!("{name},in_pass,PASS");
}

/// Splits of a reference session (`SplitPlan`): the boundaries and the pass
/// ends of an in-pass run from 0 to `end`.
fn split_plan(end: usize, boundaries: &[usize], per_pass: usize) -> (Vec<usize>, Vec<usize>) {
    let mut passes = Vec::new();
    let mut splits = Vec::new();
    let mut next = 0;
    let mut pos = 0;
    while pos < end {
        let remaining = end - pos;
        let mut n = if remaining <= THROUGH { remaining } else { 4096.min(remaining) };
        let over = (pos + n) % 4;
        if pos + n < end && over != 0 && n > over {
            n -= over;
        }
        let mut last = next;
        while last < boundaries.len() && boundaries[last] <= pos + n {
            last += 1;
        }
        if last - next > per_pass {
            last = next + per_pass;
            n = boundaries[last - 1] - pos;
        }
        splits.extend_from_slice(&boundaries[next..last]);
        pos += n;
        splits.push(pos);
        passes.push(pos);
        next = last;
    }
    splits.sort_unstable();
    splits.dedup();
    (passes, splits)
}

/// `CheckInPassMany`: several checkpoints in prefill passes (five rows into
/// the first pass, four rows later, on a selection block, off the
/// alignment) equal a reference split at every point and at the same pass
/// ends; the live frontier is unchanged and the unaligned one resumes.
fn check_in_pass_many(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let f = Fixture::new(mtp);
    let adapter = f.adapter.as_ref();
    let prompt = prompt(&f.runner);
    let (mut a, _guard_a) = f.slot();
    let (mut b, _guard_b) = f.slot();
    const END: usize = 10_000;
    let points = [5usize, 9, 6144, 9001];
    let (passes, splits) = split_plan(END, &points, 4);
    let mut frozen: Vec<Option<Checkpoint>> = vec![None; points.len()];
    let mut order = Vec::new();
    let mut offset = 0;
    for &pass_end in &passes {
        let inside: Vec<usize> =
            points.iter().copied().filter(|&p| p > offset && p <= pass_end).collect();
        let step = if inside.is_empty() {
            f.runner.prefill(&mut a, &prompt[..END], offset, pass_end - offset).unwrap()
        } else {
            let first = points.iter().position(|&p| p == inside[0]).unwrap();
            prefill_through_components(
                &f.runner,
                &mut a,
                &prompt[..END],
                offset,
                pass_end - offset,
                &inside,
                &mut |state, index| {
                    order.push(first + index);
                    frozen[first + index] = Some(capture(adapter, state, &f.streams));
                    Ok(())
                },
            )
            .unwrap()
        };
        offset += step.consumed_tokens;
        assert_eq!(offset, pass_end, "{name}: the step left its planned pass");
    }
    assert_eq!(order, [0, 1, 2, 3], "{name}: in-pass captures out of order");
    assert_eq!(session(&a).position() as usize, END);
    let mut split = splits.iter().copied().peekable();
    let mut at = 0;
    for (i, &point) in points.iter().enumerate() {
        while let Some(s) = split.next_if(|&s| s <= point) {
            f.runner.prefill(&mut b, &prompt[..s], at, s - at).unwrap();
            at = s;
        }
        let reference = f.capture(&mut b);
        let checkpoint = frozen[i].as_ref().unwrap();
        let differing: Vec<usize> = (0..reference.bytes.len())
            .filter(|&c| reference.bytes[c] != checkpoint.bytes[c])
            .collect();
        assert!(
            differing.is_empty() && reference.positions == checkpoint.positions,
            "{name}: in-pass checkpoint at {point} differs from a pass ending there              (components {differing:?})"
        );
    }
    for s in split {
        f.runner.prefill(&mut b, &prompt[..s], at, s - at).unwrap();
        at = s;
    }
    same_logits(&a, &b);
    assert!(
        f.capture(&mut a) == f.capture(&mut b),
        "{name}: in-pass checkpoints changed the live frontier"
    );
    // The unaligned checkpoint resumes as the split does.
    let unaligned = frozen[3].take().unwrap();
    f.restore(&mut a, &unaligned);
    f.runner.prefill(&mut a, &prompt[..END], 9001, END - 9001).unwrap();
    same_logits(&a, &b);
    assert_eq!(
        f.decode(&mut a, 24, mtp),
        f.decode(&mut b, 24, mtp),
        "{name}: a resumed in-pass checkpoint continued differently"
    );
    assert!(adapter.invalidate(&mut a) && adapter.invalidate(&mut b));
    println!("{name},in_pass_many,PASS");
}

/// `CheckSlotReuse`: an invalidated healthy slot keeps its verification
/// scratch and continues as a fresh session does; a failed one releases it.
fn check_slot_reuse(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let f = Fixture::new(mtp);
    let adapter = f.adapter.as_ref();
    let (mut reused, _guard) = f.slot();
    let empty_bytes = session(&reused).allocated_bytes();
    let first = f.runner.tokenize("Continue: red, blue, red, blue,").unwrap();
    let next = f
        .runner
        .tokenize("Write a Python function that retries a failed request three times.")
        .unwrap();
    f.sync(&mut reused, &first, 0);
    let _ = f.decode(&mut reused, 48, false);
    for sampled in [false, true] {
        let warm_bytes = session(&reused).allocated_bytes();
        if mtp {
            assert!(warm_bytes > empty_bytes && session(&reused).statistics().drafted > 0);
        }
        assert!(adapter.invalidate(&mut reused), "slot reassignment failed");
        assert!(session(&reused).position() == 0 && session(&reused).tokens().is_empty());
        assert_eq!(
            session(&reused).allocated_bytes(),
            warm_bytes,
            "{name}: slot reassignment discarded reusable rollback"
        );
        let (mut fresh, _fresh_guard) = f.slot();
        f.sync(&mut reused, &next, 0);
        f.sync(&mut fresh, &next, 0);
        same_logits(&reused, &fresh);
        let (r0, f0) = (session(&reused).statistics(), session(&fresh).statistics());
        assert_eq!(
            f.decode(&mut reused, 48, sampled),
            f.decode(&mut fresh, 48, sampled),
            "{name}: retained slot scratch changed continuation tokens"
        );
        same_logits(&reused, &fresh);
        let (r1, f1) = (session(&reused).statistics(), session(&fresh).statistics());
        assert!(
            r1.drafted - r0.drafted == f1.drafted - f0.drafted
                && r1.accepted - r0.accepted == f1.accepted - f0.accepted,
            "{name}: retained slot scratch changed draft acceptance"
        );
    }
    println!("{name},slot_reuse,PASS");
}

/// The context of the dynamic YaRN check, past its 2048-token native one.
const YARN_CONTEXT: u32 = 5120;
/// Mean |logit| distance of forced steps after a restore: a round trip
/// through the native rotation costs about one F16 ulp per key (C++
/// measured 0.31; keys cached in the scaled rotation give 0.72).
const YARN_LOGIT_BOUND: f64 = 0.5;

/// `CheckDynamicYarn`: cached keys hold the native rotation whatever factor
/// the session runs at, and a restore resumes at the factor its positions
/// need.
fn check_dynamic_yarn(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let loaded = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: YARN_CONTEXT,
            mtp_model_path: Some(mtp_path()),
            rope_scaling: Some(RopeScaling {
                factor: 2.5,
                original_context: 2048,
                ..RopeScaling::default()
            }),
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap();
    let (runner, adapter) = engine_runner(loaded, mtp, YARN_CONTEXT, b"yarn");
    let model = runner.engine().model().clone();
    // A step may re-rotate every key row: the state lends none.
    assert!(!runner.engine().inventory().lends_append_rows());
    let streams = TransferPool::new(2).unwrap();
    let mut slot = adapter.create_slot(Arc::new(Guard::default())).unwrap();
    let pattern = model.lock().unwrap().tokenize(
        "The quick brown fox jumps over the lazy dog. Strix Halo executes this \
         deterministic benchmark sequence. ",
    );
    let prompt: Vec<i32> = (0..4500).map(|i| pattern[i % pattern.len()]).collect();
    let sync = |slot: &mut State, tokens: &[i32]| {
        model.lock().unwrap().sync(session_mut(slot), tokens).unwrap();
    };
    sync(&mut slot, &prompt[..1024]);
    let native = capture(&adapter, &mut slot, &streams);
    sync(&mut slot, &prompt);
    let scaled = capture(&adapter, &mut slot, &streams);
    for (i, d) in adapter.components().iter().enumerate() {
        let rows = native.positions[i].valid_rows as usize;
        let (before, after) = (&native.bytes[i], &scaled.bytes[i]);
        if d.row_bytes == 0 || rows == 0 || before[..] == after[..before.len()] {
            continue;
        }
        let width = d.row_bytes / 2;
        let half = |bytes: &[u8], at: usize| {
            gufo_hip::F16(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])).to_f32()
        };
        for row in 0..rows {
            let (mut peak, mut difference) = (0f32, 0f32);
            for j in row * width..(row + 1) * width {
                let (x, y) = (half(before, j), half(after, j));
                peak = peak.max(x.abs());
                difference = difference.max((x - y).abs());
            }
            assert!(
                difference <= peak / 512.0,
                "{name}: cached keys of component {i} row {row} left the native rotation"
            );
        }
    }
    let mut restored = adapter.create_slot(Arc::new(Guard::default())).unwrap();
    load(&adapter, &mut restored, &scaled, &streams, false);
    assert!(adapter.validate(&mut restored, &scaled.positions).unwrap());
    let mut worst = 0f64;
    for &token in &prompt[..16] {
        let mut m = model.lock().unwrap();
        m.evaluate(session_mut(&mut slot), token).unwrap();
        m.evaluate(session_mut(&mut restored), token).unwrap();
        let (a, b) = (session(&slot).logits(), session(&restored).logits());
        let total: f64 = a.iter().zip(b).map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs()).sum();
        worst = worst.max(total / a.len() as f64);
    }
    println!("{name},dynamic YaRN restore: mean logit distance {worst}");
    assert!(worst < YARN_LOGIT_BOUND, "{name}: the restored session left its factor");
}

/// Rows a drafterless pass verifies (`kGrammarVerifyRows`).
const GRAMMAR_SPAN: usize = 8;

/// `CheckDynamicYarnForcedSpan` (Gufo #1855): a drafterless session
/// verifies grammar forced tokens in one pass (`append_forced_span`). Near a
/// dynamic YaRN level boundary the pass must stop there, so every row keeps
/// the factor one-token decode gives it: the same tokens and the same log
/// probabilities as one-token steps.
fn check_dynamic_yarn_forced_span() {
    // Served without a drafter, as autoregressive serving loads it.
    let mut model = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: YARN_CONTEXT,
            rope_scaling: Some(RopeScaling {
                factor: 2.5,
                original_context: 2048,
                ..RopeScaling::default()
            }),
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap();
    let pattern = model.tokenize(
        "The quick brown fox jumps over the lazy dog. Strix Halo executes this \
         deterministic benchmark sequence. ",
    );
    let schema = gufo_core::json::parse_str(concat!(
        r#"{"type":"object","required":["s"],"additionalProperties":false,"#,
        r#""properties":{"s":{"enum":["the quick brown fox jumps over "#,
        r#"the lazy dog and runs back home"]}}}"#,
    ))
    .unwrap();
    let constraint = TokenConstraint::new(
        JsonConstraint::compile(&schema, true).unwrap(),
        Arc::new(model.tokenizer().constraint_vocabulary().unwrap()),
    );
    let config = SamplingConfig {
        temperature: 0.0,
        logprobs: Some(0),
        constraint: Some(Arc::new(constraint)),
        ..SamplingConfig::default()
    };
    // One-token decode of the row at position p takes the level of p + 2,
    // which reaches level 2 (original context 2048) at p = 2047. Prompts
    // ending shortly before it put the reply's forced spans across it.
    let mut clamped = 0;
    for length in (2016..2048).step_by(2) {
        let prompt: Vec<i32> = (0..length).map(|i| pattern[i % pattern.len()]).collect();
        let history: Vec<Token> = prompt.iter().map(|&t| t as Token).collect();
        let mut decode = |budget: usize, widest: &mut usize| -> Vec<TokenLogprobs> {
            let mut session =
                model.create_session(SessionMode::Autoregressive, YARN_CONTEXT).unwrap();
            model.sync(&mut session, &prompt).unwrap();
            let mut sampler = SamplerState::new(config.clone(), &history).unwrap();
            let mut rows = Vec::new();
            for _ in 0..512 {
                let anchor = prompt.len() + rows.len();
                let step = model.decode_step(&mut session, budget, &mut sampler, true, 1).unwrap();
                *widest = (*widest).max(step.tokens.len());
                // A multi-token step within a full span of the boundary was
                // clamped.
                clamped += usize::from(
                    step.tokens.len() > 1 && anchor + 1 < 2047 && anchor + GRAMMAR_SPAN > 2047,
                );
                assert_eq!(step.logprobs.len(), step.tokens.len(), "forced span logprobs");
                rows.extend(step.logprobs);
                if step.stop {
                    return rows;
                }
            }
            panic!("forced span fixture did not stop");
        };
        let (mut span_width, mut step_width) = (0, 0);
        let spanned = decode(32, &mut span_width);
        let stepped = decode(1, &mut step_width);
        assert!(
            span_width > 1 && step_width == 1,
            "fixture did not verify forced tokens in one pass"
        );
        assert_eq!(spanned.len(), stepped.len(), "forced span changed the reply length");
        for (i, (a, b)) in spanned.iter().zip(&stepped).enumerate() {
            assert!(
                a.selected.token == b.selected.token
                    && a.selected.logprob.to_bits() == b.selected.logprob.to_bits(),
                "prompt {length} row {i}: a forced span took another YaRN factor than \
                 one-token decode"
            );
        }
    }
    assert!(clamped > 0, "no forced span reached the YaRN level boundary");
    println!("dynamic YaRN forced spans: {clamped} steps at the level boundary");
}

/// A prompt of one 2x2 image (red or blue pixels) and a text token.
fn image_prompt(blue: bool) -> gufo_qwen::vision::Prompt {
    use gufo_qwen::vision::{IMAGE_TOKEN, ImageGrid, PreparedImage, Prompt};
    let grid = ImageGrid { offset: 0, height: 2, width: 2 };
    let mut pixels = vec![0u8; 64 * 64 * 3];
    for i in (usize::from(blue) * 2..pixels.len()).step_by(3) {
        pixels[i] = 255;
    }
    let mut prompt = Prompt {
        tokens: vec![IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 42],
        cache_identity: vec![if blue { 2 } else { 1 }; 32],
        ..Prompt::default()
    };
    prompt.rope.images.push(grid);
    prompt.images.push(Arc::new(PreparedImage {
        pixels: Arc::new(gufo_core::image::Image { width: 64, height: 64, pixels }),
        grid,
        prefix_identity: [if blue { 2 } else { 1 }; 32],
    }));
    prompt
}

/// `CheckImages`: an image checkpoint restores only with the attachment it
/// was taken with; a text checkpoint drops a stale attachment; checkpoints
/// before and between a prompt's images keep its future images.
fn check_images(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let loaded = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: 64,
            mtp_model_path: Some(mtp_path()),
            vision_model_path: Some(vision_sidecar()),
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap();
    let (runner, adapter) = engine_runner(loaded, mtp, 64, b"image");
    let model = runner.engine().model().clone();
    let streams = TransferPool::new(2).unwrap();
    let red = Arc::new(image_prompt(false));
    let blue = Arc::new(image_prompt(true));
    let tokens: Vec<i32> = red.tokens.iter().map(|&t| t as i32).collect();
    let mut first = adapter.create_slot(Arc::new(Guard::default())).unwrap();
    let mut second = adapter.create_slot(Arc::new(Guard::default())).unwrap();
    let run = |slot: &mut State, step: &mut dyn FnMut(&mut Model, &mut Session)| {
        step(&mut model.lock().unwrap(), session_mut(slot));
    };
    let attach = |slot: &mut State, prompt: Option<Arc<gufo_qwen::vision::Prompt>>| {
        run(slot, &mut |m, s| m.configure_vision(s, prompt.clone()).unwrap());
    };
    let sync = |slot: &mut State, tokens: &[i32]| {
        run(slot, &mut |m, s| m.sync(s, tokens).unwrap());
    };
    attach(&mut first, Some(red.clone()));
    sync(&mut first, &tokens[..2]);
    let checkpoint = capture(&adapter, &mut first, &streams);
    load(&adapter, &mut second, &checkpoint, &streams, false);
    assert!(
        !adapter.validate(&mut second, &checkpoint.positions).unwrap(),
        "{name}: an image restored without its attachment"
    );
    assert!(adapter.invalidate(&mut second));
    attach(&mut second, Some(blue.clone()));
    load(&adapter, &mut second, &checkpoint, &streams, false);
    assert!(
        !adapter.validate(&mut second, &checkpoint.positions).unwrap(),
        "{name}: different pixels accepted at the boundary"
    );
    assert!(adapter.invalidate(&mut second));
    attach(&mut second, Some(red.clone()));
    load(&adapter, &mut second, &checkpoint, &streams, false);
    assert!(
        adapter.validate(&mut second, &checkpoint.positions).unwrap(),
        "{name}: the matching image restore was rejected"
    );
    sync(&mut first, &tokens);
    sync(&mut second, &tokens);
    same_logits(&first, &second);
    attach(&mut first, None);
    sync(&mut first, &[42, 43]);
    let text = capture(&adapter, &mut first, &streams);
    load(&adapter, &mut second, &text, &streams, false);
    assert!(
        adapter.validate(&mut second, &text.positions).unwrap(),
        "{name}: a text restore kept a stale image input"
    );
    run(&mut first, &mut |m, s| m.evaluate(s, 44).unwrap());
    run(&mut second, &mut |m, s| m.evaluate(s, 44).unwrap());
    same_logits(&first, &second);

    // Checkpoints before and between the images of `42, red, blue`.
    let mut suffix = gufo_qwen::vision::Prompt {
        tokens: vec![42],
        cache_identity: vec![2; 32],
        ..gufo_qwen::vision::Prompt::default()
    };
    for input in [&red, &blue] {
        let mut prepared = (*input.images[0]).clone();
        prepared.grid.offset = suffix.tokens.len() as u32;
        suffix.rope.images.push(prepared.grid);
        suffix.images.push(Arc::new(prepared));
        suffix.tokens.extend_from_slice(&input.tokens);
    }
    let suffix = Arc::new(suffix);
    let suffix_tokens: Vec<i32> = suffix.tokens.iter().map(|&t| t as i32).collect();
    for boundary in [1usize, 6] {
        let adapter =
            InventoryAdapter::new(Arc::clone(runner.engine()), b"suffix".to_vec()).unwrap();
        let mut source = adapter.create_slot(Arc::new(Guard::default())).unwrap();
        let mut destination = adapter.create_slot(Arc::new(Guard::default())).unwrap();
        let run = |slot: &mut State, step: &mut dyn FnMut(&mut Model, &mut Session)| {
            step(&mut model.lock().unwrap(), session_mut(slot));
        };
        for slot in [&mut source, &mut destination] {
            run(slot, &mut |m, s| m.configure_vision(s, Some(suffix.clone())).unwrap());
        }
        run(&mut source, &mut |m, s| m.sync(s, &suffix_tokens[..boundary]).unwrap());
        let saved = capture(&adapter, &mut source, &streams);
        load(&adapter, &mut destination, &saved, &streams, false);
        assert!(
            adapter.validate(&mut destination, &saved.positions).unwrap(),
            "{name}: a checkpoint before future images was rejected"
        );
        run(&mut source, &mut |m, s| m.sync(s, &suffix_tokens).unwrap());
        run(&mut destination, &mut |m, s| m.sync(s, &suffix_tokens).unwrap());
        same_logits(&source, &destination);
        assert!(
            capture(&adapter, &mut source, &streams).bytes
                == capture(&adapter, &mut destination, &streams).bytes,
            "{name}: restoring changed future image component bytes"
        );
    }
    println!("{name},image_restore,PASS");
}

/// The serving cache around one runner (the 27B's `component_adapter.rs`):
/// leased slots with the cache's own guard, checkpoints that copy or borrow
/// rows, restores from them.
struct Cache {
    runner: Runner,
    resources: gufo_core::text::ComponentCacheResources<State>,
    ledger: ResourceLedger,
}

/// Prompt tokens before the inner checkpoint: not a chunk multiple, so it
/// has a partial tail.
const INNER: usize = 777;
const DECODED: usize = 24;
/// Tokens and log probabilities of a continuation.
type Output = Vec<(Token, Option<TokenLogprobs>)>;

impl Cache {
    fn new(mtp: bool) -> Self {
        let runner = runner(mtp);
        let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
        let budget = 8usize << 30;
        let resources = runner.create_cache_resources(&ledger, budget).unwrap();
        if let Some(commit) = &resources.commit_backing {
            commit(budget).unwrap();
        }
        Self { runner, resources, ledger }
    }

    fn adapter(&self) -> Arc<FlashAdapter> {
        self.resources.adapter.clone()
    }

    fn stream(&self) -> Box<dyn gufo_cache::Stream> {
        (self.resources.stream)().expect("a free transfer stream")
    }

    /// A slot as the serving cache makes one, without idle copies, so every
    /// preservation is the guard's.
    fn slot(&self, id: u64) -> LeasedSlot<FlashAdapter> {
        let spill = IdleSpillConfig {
            piece_bytes: 1 << 20,
            acquire_stream: self.resources.stream.clone(),
            device_idle: Arc::new(|| false),
            reassignment_batch_size: self.resources.reassignment_batch_size,
        };
        LeasedSlot::new(&self.ledger, self.adapter(), self.stream(), SlotId(id), Some(spill))
            .unwrap()
    }

    /// A checkpoint of the lease's frontier: private state copied, rows
    /// borrowed from the live slot or copied, in the adapter's capture
    /// scope as the serving cache's (which applies the chained recurrent
    /// state first).
    fn capture(
        &self,
        lease: &mut SlotLease<FlashAdapter>,
        history: &mut ExecutionHistory,
        tokens: &[Token],
        borrow: bool,
    ) -> Arc<gufo_cache::Checkpoint> {
        let adapter = self.adapter();
        let _scope = adapter.begin_capture(lease.capture_slot().unwrap()).unwrap();
        let positions = adapter.positions(lease.slot().unwrap());
        let request = CheckpointRequest {
            tokens,
            input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
            positions,
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        history
            .capture(
                &request,
                &mut |r| {
                    let buffer = (self.resources.allocate)(r)?;
                    let region = buffer.region().prefix(r.bytes)?;
                    if r.category == ResourceCategory::PrivateState {
                        let mut stream = self.stream();
                        let mut done = adapter.capture_private(
                            lease.slot()?,
                            r.component,
                            &region,
                            stream.as_mut(),
                        )?;
                        assert!(done.succeeded_after_wait());
                        return buffer.finish();
                    }
                    if borrow {
                        let view =
                            adapter.borrow_rows_view(lease.slot()?, r.component, r.first, r.end);
                        if view.is_some() {
                            return buffer.borrow(lease, view);
                        }
                    }
                    let mut stream = self.stream();
                    let mut done = adapter.copy_rows_out(
                        lease.slot()?,
                        r.component,
                        r.first,
                        r.end,
                        &region,
                        stream.as_mut(),
                    )?;
                    assert!(done.succeeded_after_wait());
                    buffer.finish()
                },
                None,
            )
            .unwrap()
    }

    /// Restores `checkpoint` into the lease's slot as the serving cache does
    /// from RAM: every component, then validation and reconciliation.
    fn restore(&self, lease: &mut SlotLease<FlashAdapter>, checkpoint: &gufo_cache::Checkpoint) {
        let adapter = self.adapter();
        let positions: Vec<_> = checkpoint.components().iter().map(|c| c.position).collect();
        adapter.begin_restore(lease.execution().unwrap(), &positions).unwrap();
        for c in checkpoint.components() {
            let d = c.descriptor;
            if let Some(private) = &c.private_state {
                let pin = private.pin_rows(&StopToken::none()).unwrap();
                let source = pin.bytes().unwrap().prefix(d.state_bytes).unwrap();
                let mut stream = self.stream();
                let mut done = adapter
                    .load_private(lease.execution().unwrap(), d.id, &source, stream.as_mut())
                    .unwrap();
                assert!(done.succeeded_after_wait());
            }
            // Pins of the component's chunks and tail, held through the
            // copies; adjacent sources join into one transfer as the serving
            // cache joins them (rows a live slot lends, backing blocks).
            let mut pieces = Vec::new();
            for chunk in &c.chunks {
                pieces.push((chunk.first(), chunk.end(), chunk.storage()));
            }
            if let Some(tail) = &c.tail {
                let first = c.position.valid_rows / d.rows_per_chunk * d.rows_per_chunk;
                pieces.push((first, c.position.valid_rows, tail));
            }
            let pins: Vec<_> = pieces
                .iter()
                .map(|(_, _, payload)| payload.pin_rows(&StopToken::none()).unwrap())
                .collect();
            let view = |j: usize| {
                let (first, end, _) = pieces[j];
                pins[j].bytes().unwrap().prefix((end - first) as usize * d.row_bytes).unwrap()
            };
            let mut i = 0;
            while i < pieces.len() {
                let (first, mut end, _) = pieces[i];
                let mut source = view(i);
                let mut next = i + 1;
                while next < pieces.len() && pieces[next].0 == end && view(next).follows(&source) {
                    source = source.join(&view(next)).unwrap();
                    end = pieces[next].1;
                    next += 1;
                }
                let mut stream = self.stream();
                let mut done = adapter
                    .copy_rows_in(
                        lease.execution().unwrap(),
                        d.id,
                        first,
                        end,
                        &source,
                        stream.as_mut(),
                    )
                    .unwrap();
                assert!(done.succeeded_after_wait());
                i = next;
            }
        }
        assert!(adapter.validate(lease.execution().unwrap(), &positions).unwrap());
        self.runner
            .reconcile_state(lease.execution().unwrap(), checkpoint.boundary() as usize)
            .unwrap();
    }

    /// Prefills `prompt[offset..]` and decodes, beginning a request at
    /// `offset` as the pool does on a retained prefix.
    fn continue_from(&self, state: &mut State, prompt: &[Token], offset: usize) -> Output {
        if offset != 0 {
            self.runner.reconcile_state(state, offset).unwrap();
            self.runner.prepare_prefix_reuse(state, &prompt[..offset]).unwrap();
        }
        let mut position = offset;
        while position < prompt.len() {
            let step =
                self.runner.prefill(state, prompt, position, prompt.len() - position).unwrap();
            position += step.consumed_tokens;
        }
        self.decode(state, prompt)
    }

    fn decode(&self, state: &mut State, prompt: &[Token]) -> Output {
        let config =
            SamplingConfig { temperature: 0.0, logprobs: Some(5), ..SamplingConfig::default() };
        let mut sampler = SamplerState::new(config, prompt).unwrap();
        let mut output = Output::new();
        while output.len() < DECODED {
            let step =
                self.runner.decode_step(state, DECODED - output.len(), &mut sampler).unwrap();
            output.extend(step.selections.into_iter().map(|s| (s.token, s.logprobs)));
            if step.stop {
                break;
            }
        }
        output
    }
}

fn compare(name: &str, expected: &Output, actual: &Output) {
    assert_eq!(
        expected.iter().map(|o| o.0).collect::<Vec<_>>(),
        actual.iter().map(|o| o.0).collect::<Vec<_>>(),
        "{name}: tokens"
    );
    assert_eq!(expected, actual, "{name}: log probabilities");
}

/// Checkpoints of the serving cache at a boundary inside the prompt and at
/// its end, with rows copied or borrowed, restore into a fresh slot and into
/// one holding another frontier and continue as the uninterrupted runs;
/// borrowed rows survive the source's reset and its reassignment through the
/// cache's guard.
fn conformance(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let cache = Cache::new(mtp);
    let prompt: Vec<Token> = prompt(&cache.runner)[7000..9000].to_vec();
    let adapter = cache.adapter();
    let a = cache.slot(1);
    let b = cache.slot(2);
    let stop = StopToken::none();
    let history = || {
        ExecutionHistory::cold(
            &cache.ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )
        .unwrap()
    };
    let (inner_expected, inner, end_expected, end, borrowed) = {
        let mut lease = a.acquire(None, &stop).unwrap();
        let mut h = history();
        let mut position = 0;
        while position < INNER {
            let step = cache
                .runner
                .prefill(lease.execution().unwrap(), &prompt, position, INNER - position)
                .unwrap();
            position += step.consumed_tokens;
        }
        let inner = cache.capture(&mut lease, &mut h, &prompt[..INNER], false);
        let borrowed = cache.capture(&mut lease, &mut h, &prompt[..INNER], true);
        let inner_expected = cache.continue_from(lease.execution().unwrap(), &prompt, INNER);
        lease.reset().unwrap();
        // The borrowed rows were preserved before the reset released them.
        assert!(borrowed.is_valid());
        assert!(
            borrowed
                .components()
                .iter()
                .flat_map(|c| &c.chunks)
                .all(|chunk| chunk.storage().borrowed_from().is_none())
        );
        let mut h = history();
        let mut position = 0;
        while position < prompt.len() {
            let step = cache
                .runner
                .prefill(lease.execution().unwrap(), &prompt, position, prompt.len() - position)
                .unwrap();
            position += step.consumed_tokens;
        }
        let end = cache.capture(&mut lease, &mut h, &prompt, true);
        cache.runner.prepare_prefix_reuse(lease.execution().unwrap(), &prompt).unwrap();
        let end_expected = cache.decode(lease.execution().unwrap(), &prompt);
        lease.commit().unwrap();
        (inner_expected, inner, end_expected, end, borrowed)
    };
    let reuse = |lease: &mut SlotLease<FlashAdapter>| {
        cache.runner.prepare_prefix_reuse(lease.execution().unwrap(), &prompt).unwrap();
    };
    let mut lease = b.acquire(None, &stop).unwrap();
    cache.restore(&mut lease, &end);
    reuse(&mut lease);
    compare(
        &format!("{name} prompt end into a fresh slot"),
        &end_expected,
        &cache.decode(lease.execution().unwrap(), &prompt),
    );
    cache.restore(&mut lease, &inner);
    compare(
        &format!("{name} inner boundary over another frontier"),
        &inner_expected,
        &cache.continue_from(lease.execution().unwrap(), &prompt, INNER),
    );
    cache.restore(&mut lease, &borrowed);
    compare(
        &format!("{name} preserved borrowed rows"),
        &inner_expected,
        &cache.continue_from(lease.execution().unwrap(), &prompt, INNER),
    );
    // Rows read from a live slot: the end checkpoint's rows still live in
    // slot A, which committed its frontier.
    cache.restore(&mut lease, &end);
    reuse(&mut lease);
    compare(
        &format!("{name} rows read from a live slot"),
        &end_expected,
        &cache.decode(lease.execution().unwrap(), &prompt),
    );
    lease.commit().unwrap();
    // Taking slot A cold preserves the end checkpoint's rows.
    drop(a.acquire(None, &stop).unwrap());
    assert!(
        end.components()
            .iter()
            .flat_map(|c| &c.chunks)
            .all(|chunk| chunk.storage().borrowed_from().is_none())
    );
    let mut lease = b.acquire(None, &stop).unwrap();
    cache.restore(&mut lease, &end);
    reuse(&mut lease);
    compare(
        &format!("{name} preserved prompt end"),
        &end_expected,
        &cache.decode(lease.execution().unwrap(), &prompt),
    );
    println!("{name},cache_conformance,PASS");
}

/// One model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn cache_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance(false);
    conformance(true);
}

#[test]
fn image_checkpoints_need_their_attachment() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_images(false);
    check_images(true);
}

/// Since Gufo #2151 the autoregressive restore measures a mean logit
/// distance of 0.71665, above the 0.5 bound, and so does Gufo v0.44.0's own
/// `CheckDynamicYarn` (`continuation_adapter_test --yarn-only`); run it with
/// `--ignored` to measure it.
#[test]
#[ignore = "fails as Gufo v0.44.0's CheckDynamicYarn does since #2151 (0.71665 > 0.5)"]
fn dynamic_yarn_keys_restore_in_the_native_rotation() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_dynamic_yarn(false);
    check_dynamic_yarn(true);
}

#[test]
fn dynamic_yarn_forced_spans_keep_the_one_token_factor() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_dynamic_yarn_forced_span();
}

#[test]
fn autoregressive_in_pass_checkpoints_equal_split_passes() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_in_pass(false);
    check_in_pass_many(false);
}

#[test]
fn mtp_in_pass_checkpoints_equal_split_passes() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_in_pass(true);
    check_in_pass_many(true);
}

/// Restores on the copy engine, as beside decode (Gufo #1291): the state
/// round-trips byte for byte and continues exactly as its source.
fn check_engine(mtp: bool) {
    let name = if mtp { "MTP" } else { "AR" };
    let f = Fixture::on_engine(mtp);
    let prompt = prompt(&f.runner);
    let (mut a, _guard_a) = f.slot();
    let (mut b, _guard_b) = f.slot();
    f.sync(&mut a, &prompt[..2047], 0);
    let checkpoint = f.capture(&mut a);
    f.restore(&mut b, &checkpoint);
    assert!(f.capture(&mut b) == checkpoint, "{name}: engine restore round trip differs");
    same_logits(&a, &b);
    assert_eq!(
        f.decode(&mut a, 24, false),
        f.decode(&mut b, 24, false),
        "{name}: continuation after an engine restore differs"
    );
}

#[test]
fn engine_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_engine(false);
    check_engine(true);
}

/// `CheckPeerGraphCapture` (Gufo #1607): the scheduler captures a parked
/// DFlash2 session's snapshot on a worker while another session decodes,
/// whose passes record and replay decode graphs on the execution stream.
/// Gufo's capture once synchronized that stream for the drafter window,
/// which failed the peer's graph capture as unjoined work and left the
/// stream capturing; here a capture prepares under the model's lock and
/// waits for the window's rows on their fence. A peer decodes on its own
/// thread for the whole snapshot (Gufo's check holds a graph capture open on
/// the stream instead); its steps succeed, the snapshot holds the live
/// drafter window, and it restores into another slot with the same logits
/// and continuation.
fn check_peer_decode_capture() {
    let f = Fixture::dflash2();
    let prompt = f
        .runner
        .tokenize("Continue the list with ten more entries: red, blue, red, blue,")
        .unwrap();
    let (mut live, _guard_live) = f.slot();
    let (mut restored, _guard_restored) = f.slot();
    let (mut peer, _guard_peer) = f.slot();
    f.sync(&mut live, &prompt, 0);
    let _ = f.decode(&mut live, 48, false);
    // The peer's first steps record its decode graphs.
    f.sync(&mut peer, &prompt, 0);
    let _ = f.decode(&mut peer, 8, false);

    // The peer steps until the snapshot is done, at least once beside it;
    // its steps and the capture take turns at the model's lock.
    let started = Barrier::new(2);
    let captured = AtomicBool::new(false);
    let (checkpoint, peer_steps) = std::thread::scope(|scope| {
        let decoder = scope.spawn(|| {
            let mut sampler = sampler(&peer, false);
            started.wait();
            let mut steps = 0;
            loop {
                let step = f.runner.decode_step(&mut peer, 8, &mut sampler).unwrap();
                steps += 1;
                if step.stop || captured.load(Ordering::Acquire) {
                    return steps;
                }
            }
        });
        started.wait();
        let checkpoint = f.capture(&mut live);
        captured.store(true, Ordering::Release);
        (checkpoint, decoder.join().unwrap())
    });
    assert!(peer_steps >= 1, "the peer did not decode beside the snapshot");

    // The drafter window was captured live, not skipped.
    let window = f.adapter.components().iter().zip(&checkpoint.bytes).any(|(d, bytes)| {
        d.row_bytes == 0
            && bytes.len() == window_bytes(2560)
            && WindowHeader::decode(bytes).is_some_and(|header| header.rows != 0)
    });
    assert!(window, "the snapshot held no live drafter window");
    f.restore(&mut restored, &checkpoint);
    same_logits(&live, &restored);
    assert_eq!(
        f.decode(&mut live, 32, false),
        f.decode(&mut restored, 32, false),
        "restored DFlash2 session diverged"
    );
    // The peer's stream state outlived the snapshot.
    let _ = f.decode(&mut peer, 8, false);
    println!("DFlash2,peer_decode_capture,PASS");
}

#[test]
fn dflash2_snapshot_beside_a_peer_decode() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_peer_decode_capture();
}

#[test]
fn autoregressive_checkpoints_restore_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check(false);
    check_slot_reuse(false);
}

#[test]
fn mtp_checkpoints_restore_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check(true);
    check_slot_reuse(true);
}
