//! Conformance checks of an LLM engine under the host's runner, on the
//! device (feature `testing`): what every engine must keep, checked through
//! the runner and the inventory adapter alone.
//!
//! - A checkpoint captured in odd pieces and restored in reverse order into
//!   a slot holding another, longer state reproduces the source: every
//!   inventoried component byte for byte (window rows from the first chunk
//!   their window reaches), the frontier's row and greedy decoding.
//!   Incomplete or inconsistent restores are refused.
//! - A prefill split into layer groups leaves the state an unsplit one
//!   leaves.
//! - Where the engine promises it, states decoding together emit what each
//!   emits alone.
//! - A greedy request under a JSON schema emits the same tokens in steps of
//!   many tokens, its drafts or the grammar's forced tokens verified in one
//!   pass, as in one-token steps ([`check_constrained_steps`]).
//! - An adapter selection that changes a populated slot's plan resets it,
//!   one that keeps the plan does not, and stock afterwards is stock again
//!   ([`check_text_lora`]).

// Test code: a failed step is a failed check.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gufo_cache::{
    Adapter, Completion, ComponentId, ComponentKind, ComponentPosition, MutationGuard, Region,
    Result as CacheResult, Rows, TransferResult, first_chunk_row,
};
use gufo_core::json_constraint::{JsonConstraint, TokenConstraint};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::lora::{TextLoraCapability, TextLoraSelection};
use gufo_core::text::{
    TextModelRunner, TextPrefillPass, TextPrefillProgress, TextRunnerDecode, TextRunnerState, Token,
};
use gufo_ext_llm::{Engine, EngineState, Storage};
use gufo_hip::cache_backing::{PinnedPages, TransferPool};

use crate::{EngineRunner, EngineSlot, InventoryAdapter};

// Odd sizes make every tensor boundary cross a piece boundary.
const PIECE: usize = (1 << 18) + 13;
const ROW_PIECE: Rows = 97;

/// What the checks cover.
pub struct Conformance<'a> {
    /// Prompt lengths of the round trips: partial and whole row chunks and
    /// prefills longer than one pass.
    pub round_trips: &'a [usize],
    /// Prompt lengths and layer groups of the split prefills.
    pub layer_groups: &'a [(usize, usize)],
    /// States decoding together, when the engine promises that a batch
    /// emits what its states emit alone; `None` skips the check.
    pub batch: Option<usize>,
    /// Greedy tokens each decode check compares.
    pub decode_tokens: usize,
}

/// Counts what the cache's guard is told.
#[derive(Default)]
pub struct Guard {
    pub overwrites: AtomicUsize,
    pub resets: AtomicUsize,
}

impl<E: Engine> MutationGuard<EngineSlot<E>> for Guard {
    fn before_overwrite(
        &self,
        _: &EngineSlot<E>,
        _: ComponentId,
        first: Rows,
        end: Rows,
    ) -> CacheResult<()> {
        if first < end {
            self.overwrites.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn before_release(&self, _: &EngineSlot<E>, _: ComponentId, _: Rows, _: Rows) {}

    fn after_reset(&self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
    }
}

/// A checkpoint on the host: every component's positions and bytes.
#[derive(PartialEq, Eq)]
pub struct Checkpoint {
    pub positions: Vec<ComponentPosition>,
    pub bytes: Vec<Vec<u8>>,
}

fn wait(done: Completion) {
    let mut done = done;
    assert_eq!(done.wait(), TransferResult::Succeeded, "transfer failed");
}

/// Host pages of `len` bytes, as cache payloads are.
fn pages(len: usize) -> Region {
    Region::new(PinnedPages::commit(len.max(1), true).unwrap()).prefix(len).unwrap()
}

/// Captures `slot` in odd pieces inside the adapter's capture scope, as
/// the cache does (`Adapter::begin_capture`).
pub fn capture<E: Engine>(
    adapter: &InventoryAdapter<E>,
    slot: &mut EngineSlot<E>,
    streams: &TransferPool,
) -> Checkpoint {
    let scope = adapter.begin_capture(slot).unwrap();
    let slot = &*slot;
    let positions = adapter.positions(slot);
    let mut bytes = Vec::new();
    for component in adapter.components() {
        let rows = positions[component.id.0 as usize - 1].valid_rows;
        // Window rows from the first chunk the window reaches.
        let begin = first_chunk_row(component, rows);
        let len = if component.row_bytes != 0 {
            (rows - begin) as usize * component.row_bytes
        } else {
            component.state_bytes
        };
        let region = pages(len);
        if component.row_bytes != 0 {
            let mut first = begin;
            while first < rows {
                let end = rows.min(first + ROW_PIECE);
                let at = (first - begin) as usize * component.row_bytes;
                let piece = region.sub(at, (end - first) as usize * component.row_bytes).unwrap();
                let mut stream = streams.try_acquire().unwrap();
                wait(
                    adapter
                        .copy_rows_out(slot, component.id, first, end, &piece, &mut stream)
                        .unwrap(),
                );
                first = end;
            }
        } else {
            let mut offset = 0;
            while offset < len {
                let count = PIECE.min(len - offset);
                let piece = region.sub(offset, count).unwrap();
                let mut stream = streams.try_acquire().unwrap();
                wait(
                    adapter
                        .capture_private_piece(slot, component.id, offset, &piece, &mut stream)
                        .unwrap(),
                );
                offset += count;
            }
        }
        bytes.push(region.to_vec().unwrap());
    }
    drop(scope);
    Checkpoint { positions, bytes }
}

/// Loads `checkpoint` in reverse order: the last component first, the first
/// piece of each last. `omit_last` drops the first private component's last
/// byte.
pub fn load<E: Engine>(
    adapter: &InventoryAdapter<E>,
    slot: &mut EngineSlot<E>,
    checkpoint: &Checkpoint,
    streams: &TransferPool,
    omit_last: bool,
) {
    adapter.begin_restore(slot, &checkpoint.positions).unwrap();
    assert!(!adapter.is_valid(slot), "begin_restore exposed executable state");
    let first_private = adapter.components().iter().position(|c| c.row_bytes == 0);
    for (i, component) in adapter.components().iter().enumerate().rev() {
        let bytes = &checkpoint.bytes[i];
        let source = pages(bytes.len());
        source.copy_from(bytes).unwrap();
        if component.row_bytes != 0 {
            let rows = checkpoint.positions[i].valid_rows;
            let begin = first_chunk_row(component, rows);
            let mut end = rows;
            while end > begin {
                let first = end.saturating_sub(ROW_PIECE).max(begin);
                let at = (first - begin) as usize * component.row_bytes;
                let piece = source.sub(at, (end - first) as usize * component.row_bytes).unwrap();
                let mut stream = streams.try_acquire().unwrap();
                wait(
                    adapter
                        .copy_rows_in(slot, component.id, first, end, &piece, &mut stream)
                        .unwrap(),
                );
                end = first;
            }
        } else {
            let mut end = bytes.len();
            while end != 0 {
                let first = end.saturating_sub(PIECE);
                let mut count = end - first;
                if omit_last && Some(i) == first_private && end == bytes.len() {
                    count -= 1;
                }
                let piece = source.sub(first, count).unwrap();
                let mut stream = streams.try_acquire().unwrap();
                wait(
                    adapter
                        .load_private_piece(slot, component.id, first, &piece, &mut stream)
                        .unwrap(),
                );
                end = first;
            }
        }
    }
}

/// A deterministic prompt of ordinary tokens.
pub fn prompt<E: Engine>(runner: &EngineRunner<E>, tokens: usize, seed: u32) -> Vec<Token> {
    let span = (runner.engine().tokenizer().vocab_size() as u32).saturating_sub(2000).max(1);
    let mut state = seed;
    (0..tokens)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            1000 + (state >> 8) % span
        })
        .collect()
}

/// The frontier's row as the engine reads it.
pub fn row<E: Engine>(runner: &EngineRunner<E>, slot: &mut EngineSlot<E>) -> Vec<f32> {
    let logits = slot.engine.frontier().unwrap().logits.to_vec();
    assert_eq!(logits.len(), runner.engine().info().logit_width, "frontier row of the wrong width");
    logits
}

pub fn greedy_sampler() -> SamplerState {
    SamplerState::new(SamplingConfig { temperature: 0.0, ..SamplingConfig::default() }, &[])
        .unwrap()
}

/// Greedy decoding from the slot's frontier, one token a step: selected
/// and advanced by the host, or one round of an engine that decodes in
/// rounds. A stop token ends it early.
pub fn continue_greedy<E: Engine>(
    runner: &EngineRunner<E>,
    slot: &mut EngineSlot<E>,
    count: usize,
) -> Vec<Token> {
    runner.reconcile_state(slot, 0).unwrap();
    let mut sampler = greedy_sampler();
    let mut tokens = Vec::with_capacity(count);
    while tokens.len() < count {
        let step = runner.decode_step(slot, 1, &mut sampler).unwrap();
        for selection in &step.selections {
            sampler.accept(selection.token).unwrap();
        }
        tokens.extend(step.selections.iter().map(|selection| selection.token));
        if step.stop {
            break;
        }
    }
    tokens
}

/// Prefills `prompt` from position zero, as serving does.
pub fn sync<E: Engine>(runner: &EngineRunner<E>, slot: &mut EngineSlot<E>, prompt: &[Token]) {
    let mut offset = 0;
    while offset < prompt.len() {
        offset += runner.prefill(slot, prompt, offset, prompt.len()).unwrap().consumed_tokens;
    }
}

/// Prefills `prompt` from position zero in steps split into `groups` layer
/// groups, as serving does beside decoding states; returns the pauses.
pub fn sync_in_groups<E: Engine>(
    runner: &EngineRunner<E>,
    slot: &mut EngineSlot<E>,
    prompt: &[Token],
    groups: usize,
) -> usize {
    let (mut offset, mut pauses) = (0, 0);
    while offset < prompt.len() {
        let pass = TextPrefillPass {
            prompt,
            offset,
            max_input_tokens: prompt.len(),
            layer_groups: groups,
            prompt_end: prompt.len(),
            ..TextPrefillPass::default()
        };
        let mut progress = runner.begin_prefill(slot, pass).unwrap();
        loop {
            match progress {
                TextPrefillProgress::Paused => {
                    pauses += 1;
                    progress = runner.resume_prefill(slot).unwrap();
                }
                TextPrefillProgress::Done(step) => {
                    offset += step.consumed_tokens;
                    break;
                }
                _ => panic!("a split prefill stopped elsewhere"),
            }
        }
    }
    pauses
}

fn slot<E: Engine>(adapter: &InventoryAdapter<E>, guard: &Arc<Guard>) -> EngineSlot<E> {
    adapter.create_slot(guard.clone()).unwrap()
}

/// Installs `selection` on a cache slot as the host does before a request
/// (`TextLoraCapability::Install`): a changed plan resets the populated
/// slot, whose prompt then runs under the selection, an unchanged one keeps
/// it, and stock afterwards gives stock's frontier row bit for bit.
pub fn check_text_lora<E: Engine>(
    runner: &EngineRunner<E>,
    identity: &[u8],
    selection: Arc<TextLoraSelection>,
    tokens: usize,
) {
    let lora: &dyn TextLoraCapability<EngineSlot<E>> =
        runner.text_lora().expect("the engine has text adapters");
    let adapter = InventoryAdapter::new(Arc::clone(runner.engine()), identity.to_vec()).unwrap();
    let guard = Arc::new(Guard::default());
    let mut s = slot(&adapter, &guard);
    let p = prompt(runner, tokens, 0x10AA);
    sync(runner, &mut s, &p);
    let stock = row(runner, &mut s);
    lora.install(&mut s, Some(Arc::clone(&selection))).unwrap();
    assert_eq!(s.engine.position(), 0, "a changed selection kept the populated slot");
    sync(runner, &mut s, &p);
    let adapted = row(runner, &mut s);
    assert_ne!(bits(&adapted), bits(&stock), "the selection left the frontier row unchanged");
    lora.install(&mut s, Some(selection)).unwrap();
    assert_eq!(s.engine.position() as usize, p.len(), "the same selection reset the slot");
    lora.install(&mut s, None).unwrap();
    assert_eq!(s.engine.position(), 0, "stock kept the adapted slot");
    sync(runner, &mut s, &p);
    assert_eq!(bits(&row(runner, &mut s)), bits(&stock), "stock changed after a selection");
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

pub fn check_round_trip<E: Engine>(
    runner: &EngineRunner<E>,
    adapter: &InventoryAdapter<E>,
    streams: &TransferPool,
    tokens: usize,
    decode_tokens: usize,
) {
    let (source_guard, target_guard) = (Arc::new(Guard::default()), Arc::new(Guard::default()));
    let mut source = slot(adapter, &source_guard);
    let mut target = slot(adapter, &target_guard);
    let prompt = prompt(runner, tokens, 0x9e37_79b9);
    sync(runner, &mut source, &prompt);
    assert!(
        source_guard.overwrites.load(Ordering::Relaxed) > 0
            || adapter.components().iter().all(|c| c.row_bytes == 0),
        "prefill bypassed the write guard"
    );
    // A longer unrelated frontier must be fully replaced by a shorter
    // restore.
    sync(runner, &mut target, &self::prompt(runner, tokens + 200, 0x2545_f491));

    let checkpoint = capture(adapter, &mut source, streams);
    load(adapter, &mut target, &checkpoint, streams, false);
    assert!(
        runner.decode_step(&mut target, 1, &mut greedy_sampler()).is_err(),
        "a restoring slot executed"
    );
    assert!(
        adapter.validate(&mut target, &checkpoint.positions).unwrap(),
        "complete restore failed validation"
    );
    assert!(
        adapter.validate(&mut target, &checkpoint.positions).is_err(),
        "validation outside a restore was accepted"
    );
    assert!(
        capture(adapter, &mut target, streams) == checkpoint,
        "restored state differs from the source"
    );
    assert!(row(runner, &mut target) == row(runner, &mut source), "restored frontier row differs");
    assert_eq!(
        continue_greedy(runner, &mut target, decode_tokens),
        continue_greedy(runner, &mut source, decode_tokens),
        "restored decode diverged from an uninterrupted run"
    );
    assert!(
        capture(adapter, &mut target, streams) == capture(adapter, &mut source, streams),
        "state diverged after decoding from a restore"
    );

    let later = capture(adapter, &mut source, streams);
    assert!(adapter.invalidate(&mut target), "invalidate failed");
    assert_eq!(target_guard.resets.load(Ordering::Relaxed), 1, "invalidate skipped after_reset");
    assert_eq!(adapter.positions(&target)[0].valid_rows, 0, "invalidate left a frontier");
    load(adapter, &mut target, &later, streams, false);
    assert!(adapter.validate(&mut target, &later.positions).unwrap(), "later restore failed");
    assert!(capture(adapter, &mut target, streams) == later, "later restore differs");
    println!("round trip at {tokens} tokens: identical components, row and decode");
}

/// An engine that lends its append rows: a restore that takes every append
/// component from rows another state lends (borrowed inside a capture, one
/// of them outside it) equals the copied checkpoint and decodes alike.
pub fn check_lending<E: Engine>(
    runner: &EngineRunner<E>,
    adapter: &InventoryAdapter<E>,
    streams: &TransferPool,
    tokens: usize,
    decode_tokens: usize,
) {
    let guard = Arc::new(Guard::default());
    let (mut source, mut target) = (slot(adapter, &guard), slot(adapter, &guard));
    let prompt = prompt(runner, tokens, 0x7f4a_7c15);
    sync(runner, &mut source, &prompt);
    let checkpoint = capture(adapter, &mut source, streams);
    let rows = |i: usize| checkpoint.positions[i].valid_rows;
    // Append rows the state holds on the device: an empty component has
    // nothing to lend, and rows the state keeps on the host (tokens),
    // reads through it or stripes across planes are copied.
    let on_device = |i: usize| match adapter.inventory().components()[i].storage {
        Storage::State { part, layer } => source.engine().device(part, layer).is_some(),
        _ => false,
    };
    let appends: Vec<usize> = adapter
        .components()
        .iter()
        .enumerate()
        .filter(|&(i, c)| c.kind == ComponentKind::AppendRows && rows(i) != 0 && on_device(i))
        .map(|(i, _)| i)
        .collect();
    assert!(!appends.is_empty(), "an engine that lends rows has no append rows");
    let mut lent = Vec::with_capacity(appends.len());
    {
        let _scope = adapter.begin_capture(&mut source).unwrap();
        for &i in &appends[1..] {
            let id = adapter.components()[i].id;
            lent.push(adapter.borrow_rows_view(&source, id, 0, rows(i)).expect("rows not lent"));
        }
    }
    // Outside a capture the borrow settles the engine's stream itself.
    let id = adapter.components()[appends[0]].id;
    lent.insert(
        0,
        adapter.borrow_rows_view(&source, id, 0, rows(appends[0])).expect("rows not lent"),
    );

    adapter.begin_restore(&mut target, &checkpoint.positions).unwrap();
    for (i, component) in adapter.components().iter().enumerate() {
        let mut stream = streams.try_acquire().unwrap();
        let completion = if let Some(k) = appends.iter().position(|&a| a == i) {
            adapter.copy_rows_in(&mut target, component.id, 0, rows(i), &lent[k], &mut stream)
        } else {
            let bytes = &checkpoint.bytes[i];
            let source = pages(bytes.len());
            source.copy_from(bytes).unwrap();
            if component.row_bytes != 0 {
                let begin = first_chunk_row(component, rows(i));
                adapter.copy_rows_in(
                    &mut target,
                    component.id,
                    begin,
                    rows(i),
                    &source,
                    &mut stream,
                )
            } else {
                adapter.load_private(&mut target, component.id, &source, &mut stream)
            }
        };
        wait(completion.unwrap());
    }
    assert!(
        adapter.validate(&mut target, &checkpoint.positions).unwrap(),
        "a restore from lent rows failed validation"
    );
    drop(lent);
    assert!(
        capture(adapter, &mut target, streams) == checkpoint,
        "a restore from lent rows differs"
    );
    assert_eq!(
        continue_greedy(runner, &mut target, decode_tokens),
        continue_greedy(runner, &mut source, decode_tokens),
        "decode after a restore from lent rows diverged"
    );
    println!(
        "lending at {tokens} tokens: {} append components restored from lent rows",
        appends.len()
    );
}

pub fn check_refusals<E: Engine>(
    runner: &EngineRunner<E>,
    adapter: &InventoryAdapter<E>,
    streams: &TransferPool,
) {
    let guard = Arc::new(Guard::default());
    let mut slot = slot(adapter, &guard);
    let prompt = prompt(runner, 300, 0x9e37_79b9);
    sync(runner, &mut slot, &prompt);
    let checkpoint = capture(adapter, &mut slot, streams);

    let mut inconsistent = checkpoint.positions.clone();
    if let Some(last) = inconsistent.last_mut() {
        last.valid_rows += 1;
    }
    assert!(adapter.begin_restore(&mut slot, &inconsistent).is_err());
    assert_eq!(adapter.positions(&slot), checkpoint.positions, "refused restore changed the slot");

    // A missing byte latches failure until the slot is invalidated.
    load(adapter, &mut slot, &checkpoint, streams, true);
    assert!(
        runner.decode_step(&mut slot, 1, &mut greedy_sampler()).is_err(),
        "a restoring slot executed"
    );
    assert!(
        !adapter.validate(&mut slot, &checkpoint.positions).unwrap(),
        "incomplete restore passed validation"
    );
    assert!(!adapter.is_valid(&slot), "failed restore left an executable slot");
    assert!(
        !adapter.validate(&mut slot, &checkpoint.positions).unwrap(),
        "a false validation must stay false"
    );
    assert!(runner.prefill(&mut slot, &prompt, 0, prompt.len()).is_err(), "a failed slot executed");
    assert!(adapter.invalidate(&mut slot), "failed restore cannot be invalidated");
    assert!(adapter.is_valid(&slot), "invalidate must leave a usable empty slot");

    // A cold prefill after failure reproduces the original state.
    sync(runner, &mut slot, &prompt);
    assert!(
        capture(adapter, &mut slot, streams) == checkpoint,
        "cold prefill after failure differs"
    );
    println!("refusals: inconsistent and incomplete restores");
}

/// A prefill split into layer groups equals an unsplit one: components,
/// frontier row and greedy decoding.
pub fn check_layer_groups<E: Engine>(
    runner: &EngineRunner<E>,
    adapter: &InventoryAdapter<E>,
    streams: &TransferPool,
    tokens: usize,
    groups: usize,
    decode_tokens: usize,
) {
    let guard = Arc::new(Guard::default());
    let (mut whole, mut split) = (slot(adapter, &guard), slot(adapter, &guard));
    let prompt = prompt(runner, tokens, 0x51ed_270b);
    sync(runner, &mut whole, &prompt);
    let pauses = sync_in_groups(runner, &mut split, &prompt, groups);
    assert!(pauses > 0 || groups == 1, "a prefill in {groups} layer groups never paused");
    assert!(
        capture(adapter, &mut split, streams) == capture(adapter, &mut whole, streams),
        "split prefill differs"
    );
    assert!(
        row(runner, &mut split) == row(runner, &mut whole),
        "split prefill's frontier row differs"
    );
    assert_eq!(
        continue_greedy(runner, &mut split, decode_tokens),
        continue_greedy(runner, &mut whole, decode_tokens),
        "decode after a split prefill diverged"
    );
    println!("layer groups: {tokens} tokens in {groups} groups ({pauses} pauses) equal one pass");
}

/// `width` states decoding together emit what each emits alone. The states
/// ignore stop tokens (`ignore_eos`), so every step emits one.
pub fn check_batch<E: Engine>(
    runner: &EngineRunner<E>,
    adapter: &InventoryAdapter<E>,
    width: usize,
    decode_tokens: usize,
) {
    let guard = Arc::new(Guard::default());
    let prompts: Vec<Vec<Token>> =
        (0..width).map(|i| prompt(runner, 40 + 17 * i, 0x1234_5678 + i as u32)).collect();
    let alone: Vec<Vec<Token>> = prompts
        .iter()
        .map(|p| {
            let mut s = slot(adapter, &guard);
            s.set_stop_at_eos(false).unwrap();
            sync(runner, &mut s, p);
            continue_greedy(runner, &mut s, decode_tokens)
        })
        .collect();
    let mut slots: Vec<EngineSlot<E>> = prompts
        .iter()
        .map(|p| {
            let mut s = slot(adapter, &guard);
            s.set_stop_at_eos(false).unwrap();
            sync(runner, &mut s, p);
            runner.reconcile_state(&mut s, 0).unwrap();
            s
        })
        .collect();
    let mut samplers: Vec<SamplerState> = (0..width).map(|_| greedy_sampler()).collect();
    let mut together: Vec<Vec<Token>> = vec![Vec::new(); width];
    for _ in 0..decode_tokens {
        let mut decodes: Vec<TextRunnerDecode<'_, EngineSlot<E>, SamplerState>> = slots
            .iter_mut()
            .zip(samplers.iter_mut())
            .map(|(state, sampler)| TextRunnerDecode { state, max_tokens: 1, sampler })
            .collect();
        let steps = runner.decode_batch(&mut decodes).unwrap();
        for (tokens, step) in together.iter_mut().zip(steps) {
            let step = step.unwrap();
            assert_eq!(step.selections.len(), 1, "a batched step emitted other than one token");
            tokens.push(step.selections[0].token);
        }
    }
    assert_eq!(together, alone, "states decoding together diverged from decoding alone");
    let positions: Vec<u32> = slots.iter().map(|s| s.engine().position()).collect();
    println!("batch of {width}: equal to decoding alone, at positions {positions:?}");
}

/// A greedy request under a JSON schema whose string the grammar forces and
/// whose integer the model picks emits the same tokens in steps of up to
/// `budget` tokens as in one-token steps, at most `max_tokens` of them
/// (Gufo #1780, #1855). A runner whose rounds emit several tokens, or that
/// verifies the grammar's forced tokens without a drafter, takes at least
/// one wider step; an engine decoding in one-token rounds (the 27B without
/// DFlash2) claims multi-token decoding but takes none.
pub fn check_constrained_steps<E: Engine>(
    runner: &EngineRunner<E>,
    adapter: &InventoryAdapter<E>,
    budget: usize,
    max_tokens: usize,
) {
    let schema = gufo_core::json::parse_str(concat!(
        r#"{"type":"object","required":["s","n"],"additionalProperties":false,"#,
        r#""properties":{"s":{"enum":["the quick brown fox jumps over the lazy "#,
        r#"dog and runs back home"]},"n":{"type":"integer"}}}"#,
    ))
    .unwrap();
    let constraint = Arc::new(TokenConstraint::new(
        JsonConstraint::compile(&schema, true).unwrap(),
        Arc::new(runner.build_constraint_vocabulary().unwrap()),
    ));
    let config = SamplingConfig {
        temperature: 0.0,
        constraint: Some(constraint),
        ..SamplingConfig::default()
    };
    let guard = Arc::new(Guard::default());
    let prompt = prompt(runner, 64, 0x0c0f_fee5);
    let decode = |budget: usize| {
        let mut s = slot(adapter, &guard);
        sync(runner, &mut s, &prompt);
        runner.reconcile_state(&mut s, 0).unwrap();
        let mut sampler = SamplerState::new(config.clone(), &prompt).unwrap();
        let (mut tokens, mut widest) = (Vec::new(), 0);
        while tokens.len() < max_tokens {
            let step =
                runner.decode_step(&mut s, budget.min(max_tokens - tokens.len()), &mut sampler);
            let step = step.unwrap();
            for selection in &step.selections {
                sampler.accept(selection.token).unwrap();
            }
            widest = widest.max(step.selections.len());
            tokens.extend(step.selections.iter().map(|selection| selection.token));
            if step.stop {
                break;
            }
        }
        (tokens, widest)
    };
    let (stepped, _) = decode(1);
    let (spanned, widest) = decode(budget);
    assert_eq!(spanned, stepped, "a constrained greedy request diverged in wider steps");
    let drafts = runner.engine().speculation().is_some_and(|rounds| rounds.max_tokens() > 1);
    if drafts || runner.descriptor().capabilities.constrained_multi_token_decode {
        assert!(widest > 1, "no step verified several tokens of the constrained request");
    }
    println!(
        "constrained steps of {budget}: {} tokens equal one-token steps, widest step {widest}",
        spanned.len()
    );
}

/// Runs every check `conformance` names.
pub fn conformance<E: Engine>(
    runner: &EngineRunner<E>,
    identity: &[u8],
    conformance: &Conformance<'_>,
) {
    let adapter = InventoryAdapter::new(Arc::clone(runner.engine()), identity.to_vec()).unwrap();
    assert!(adapter.capabilities().persistent_encoding, "adapter is not persistent");
    let streams = TransferPool::new(2).unwrap();
    check_refusals(runner, &adapter, &streams);
    for &tokens in conformance.round_trips {
        check_round_trip(runner, &adapter, &streams, tokens, conformance.decode_tokens);
        if runner.engine().inventory().lends_append_rows() {
            check_lending(runner, &adapter, &streams, tokens, conformance.decode_tokens);
        }
    }
    for &(tokens, groups) in conformance.layer_groups {
        check_layer_groups(runner, &adapter, &streams, tokens, groups, conformance.decode_tokens);
    }
    if let Some(width) = conformance.batch {
        check_batch(runner, &adapter, width, conformance.decode_tokens);
    }
}
