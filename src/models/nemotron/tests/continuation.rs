//! The C++ extension's `continuation_test.cpp`: the component-cache adapter
//! on the released files. A checkpoint captured in odd pieces and restored
//! in reverse order into a slot holding another, longer state reproduces the
//! source session byte for byte (attention rows, Mamba states, drafter
//! rings) and its logits and greedy decoding; incomplete or inconsistent
//! restores are refused. Runs without the drafter, then with NVIDIA's
//! drafter beside the trunk (or `GUFO_NEMOTRON_BOLT_DRAFTER`), which adds its
//! rings.
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... cargo test --profile gpu-test -p gufo-nemotron \
//!   --features gpu,models --test continuation -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gufo_cache::{
    Adapter, ComponentId, ComponentPosition, MutationGuard, Region, Result as CacheResult, Rows,
    TransferResult,
};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::{TextModelRunner, Token};
use gufo_hip::cache_backing::{PinnedPages, TransferPool};
use gufo_nemotron::continuation::NemotronAdapter;
use gufo_nemotron::engine::{Model, ModelOptions, SessionSnapshot};
use gufo_nemotron::runner::{NemotronRunner, NemotronState};

const CONTEXT: u32 = 8192;
// Odd sizes make every tensor boundary cross a piece boundary.
const PIECE: usize = (1 << 18) + 13;
const ROW_PIECE: Rows = 97;

#[derive(Default)]
struct Guard {
    overwrites: AtomicUsize,
    resets: AtomicUsize,
}

impl MutationGuard<NemotronState> for Guard {
    fn before_overwrite(
        &self,
        _: &NemotronState,
        _: ComponentId,
        first: Rows,
        end: Rows,
    ) -> CacheResult<()> {
        if first < end {
            self.overwrites.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn before_release(&self, _: &NemotronState, _: ComponentId, _: Rows, _: Rows) {}

    fn after_reset(&self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
    }
}

struct Checkpoint {
    positions: Vec<ComponentPosition>,
    bytes: Vec<Vec<u8>>,
}

fn wait(done: gufo_cache::Completion) {
    let mut done = done;
    assert_eq!(done.wait(), TransferResult::Succeeded, "transfer failed");
}

/// Host pages holding `bytes`, as cache payloads are.
fn pages(len: usize) -> Region {
    Region::new(PinnedPages::commit(len.max(1), true).unwrap())
        .prefix(len)
        .unwrap()
}

fn capture(adapter: &NemotronAdapter, slot: &NemotronState, streams: &TransferPool) -> Checkpoint {
    let positions = adapter.positions(slot);
    let mut bytes = Vec::new();
    for component in adapter.components() {
        let rows = positions[component.id.0 as usize - 1].valid_rows;
        let len = if component.row_bytes != 0 {
            rows as usize * component.row_bytes
        } else {
            component.state_bytes
        };
        let region = pages(len);
        if component.row_bytes != 0 {
            let mut first = 0;
            while first < rows {
                let end = rows.min(first + ROW_PIECE);
                let at = first as usize * component.row_bytes;
                let piece = region
                    .sub(at, (end - first) as usize * component.row_bytes)
                    .unwrap();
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
    Checkpoint { positions, bytes }
}

/// Reverse order: metadata arrives after the device regions, and the first
/// piece of each tensor arrives last. `omit_last` drops the metadata's last
/// byte.
fn load(
    runner: &NemotronRunner,
    adapter: &NemotronAdapter,
    slot: &mut NemotronState,
    checkpoint: &Checkpoint,
    streams: &TransferPool,
    omit_last: bool,
) {
    adapter.begin_restore(slot, &checkpoint.positions).unwrap();
    assert!(
        !adapter.is_valid(slot),
        "begin_restore exposed executable state"
    );
    assert!(
        runner.select_next(slot, &mut greedy_sampler()).is_err(),
        "a restoring slot executed"
    );
    for (i, component) in adapter.components().iter().enumerate().rev() {
        let bytes = &checkpoint.bytes[i];
        let source = pages(bytes.len());
        source.copy_from(bytes).unwrap();
        if component.row_bytes != 0 {
            let mut end = checkpoint.positions[i].valid_rows;
            while end != 0 {
                let first = end.saturating_sub(ROW_PIECE);
                let at = first as usize * component.row_bytes;
                let piece = source
                    .sub(at, (end - first) as usize * component.row_bytes)
                    .unwrap();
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
                if omit_last && component.id.0 == 2 && first == 0 {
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

fn prompt(tokens: usize, seed: u32) -> Vec<Token> {
    let mut state = seed;
    (0..tokens)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            1000 + (state >> 8) % 60000
        })
        .collect()
}

fn logits(slot: &NemotronState) -> Vec<f32> {
    let session = slot.session();
    let mut logits = vec![0.0; session.model().config().vocab_size as usize];
    session.read_logits(&mut logits).unwrap();
    logits
}

/// The session's state as host bytes: attention rows, Mamba states and the
/// drafter context.
fn snapshot(slot: &NemotronState) -> SessionSnapshot {
    slot.session().save().unwrap()
}

fn greedy_sampler() -> SamplerState {
    SamplerState::new(
        SamplingConfig {
            temperature: 0.0,
            ..SamplingConfig::default()
        },
        &[],
    )
    .unwrap()
}

/// Greedy decoding from the slot's frontier.
fn continue_greedy(runner: &NemotronRunner, slot: &mut NemotronState, count: usize) -> Vec<Token> {
    runner.reconcile_state(slot, 0).unwrap();
    let mut sampler = greedy_sampler();
    (0..count)
        .map(|_| {
            let token = runner.select_next(slot, &mut sampler).unwrap().token;
            runner.advance(slot, token).unwrap();
            token
        })
        .collect()
}

/// Prefills `prompt` from position zero, as serving does.
fn sync(runner: &NemotronRunner, slot: &mut NemotronState, prompt: &[Token]) {
    let mut offset = 0;
    while offset < prompt.len() {
        offset += runner
            .prefill(slot, prompt, offset, prompt.len())
            .unwrap()
            .consumed_tokens;
    }
}

fn slot(adapter: &NemotronAdapter, guard: &Arc<Guard>) -> NemotronState {
    adapter.create_slot(guard.clone()).unwrap()
}

// Prompt lengths exercise partial and whole row chunks and a prefill longer
// than one pass.
fn check_round_trip(
    runner: &NemotronRunner,
    adapter: &NemotronAdapter,
    streams: &TransferPool,
    tokens: usize,
) {
    let (source_guard, target_guard) = (Arc::new(Guard::default()), Arc::new(Guard::default()));
    let mut source = slot(adapter, &source_guard);
    let mut target = slot(adapter, &target_guard);
    let prompt = prompt(tokens, 0x9e37_79b9);
    sync(runner, &mut source, &prompt);
    assert!(
        source_guard.overwrites.load(Ordering::Relaxed) > 0,
        "prefill bypassed the write guard"
    );

    // A longer unrelated frontier must be fully replaced by a shorter
    // restore.
    sync(
        runner,
        &mut target,
        &self::prompt(tokens + 200, 0x2545_f491),
    );

    let checkpoint = capture(adapter, &source, streams);
    let expected = snapshot(&source);
    load(runner, adapter, &mut target, &checkpoint, streams, false);
    assert!(
        adapter
            .validate(&mut target, &checkpoint.positions)
            .unwrap(),
        "complete restore failed validation"
    );
    assert!(
        adapter
            .validate(&mut target, &checkpoint.positions)
            .is_err(),
        "validation outside a restore was accepted"
    );
    assert!(
        snapshot(&target) == expected,
        "restored state differs from the source session"
    );
    assert!(logits(&target) == logits(&source), "restored logits differ");
    assert_eq!(
        continue_greedy(runner, &mut target, 24),
        continue_greedy(runner, &mut source, 24),
        "restored decode diverged from an uninterrupted run"
    );
    assert!(
        snapshot(&target) == snapshot(&source),
        "state diverged after decoding from a restore"
    );

    let later = capture(adapter, &source, streams);
    assert!(adapter.invalidate(&mut target), "invalidate failed");
    assert_eq!(
        target_guard.resets.load(Ordering::Relaxed),
        1,
        "invalidate skipped after_reset"
    );
    assert_eq!(
        adapter.positions(&target)[0].valid_rows,
        0,
        "invalidate left a frontier"
    );
    load(runner, adapter, &mut target, &later, streams, false);
    assert!(
        adapter.validate(&mut target, &later.positions).unwrap(),
        "later restore failed"
    );
    assert!(
        snapshot(&target) == snapshot(&source),
        "later restore differs"
    );
    println!("round trip at {tokens} tokens: identical state, logits and decode");
}

fn check_refusals(runner: &NemotronRunner, adapter: &NemotronAdapter, streams: &TransferPool) {
    let guard = Arc::new(Guard::default());
    let mut slot = slot(adapter, &guard);
    let prompt = prompt(300, 0x9e37_79b9);
    sync(runner, &mut slot, &prompt);
    let checkpoint = capture(adapter, &slot, streams);

    // Adapter slots restore only through the adapter.
    let legacy = runner.snapshot(&slot).unwrap();
    assert!(
        runner.restore_or_fork(&mut slot, &legacy).is_err(),
        "a snapshot restore bypassed the adapter"
    );

    let mut inconsistent = checkpoint.positions.clone();
    if let Some(last) = inconsistent.last_mut() {
        last.valid_rows += 1;
    }
    assert!(adapter.begin_restore(&mut slot, &inconsistent).is_err());
    assert_eq!(
        adapter.positions(&slot),
        checkpoint.positions,
        "refused restore changed the slot"
    );

    // A missing byte latches failure until the slot is invalidated.
    load(runner, adapter, &mut slot, &checkpoint, streams, true);
    assert!(
        !adapter.validate(&mut slot, &checkpoint.positions).unwrap(),
        "incomplete restore passed validation"
    );
    assert!(
        !adapter.is_valid(&slot),
        "failed restore left an executable slot"
    );
    assert!(
        !adapter.validate(&mut slot, &checkpoint.positions).unwrap(),
        "a false validation must stay false"
    );
    assert!(
        runner.prefill(&mut slot, &prompt, 0, prompt.len()).is_err(),
        "a failed slot executed"
    );
    assert!(
        adapter.invalidate(&mut slot),
        "failed restore cannot be invalidated"
    );
    assert!(
        adapter.is_valid(&slot),
        "invalidate must leave a usable empty slot"
    );

    // A cold prefill after failure reproduces the original state.
    sync(runner, &mut slot, &prompt);
    assert_eq!(
        adapter.positions(&slot),
        checkpoint.positions,
        "cold prefill after failure lost its frontier"
    );
    println!("refusals: inconsistent, incomplete and snapshot restores");
}

fn check(model: &Arc<Model>) {
    let runner = NemotronRunner::new(Arc::clone(model), CONTEXT, 0, None).unwrap();
    let adapter = NemotronAdapter::new(Arc::clone(model), CONTEXT, vec![1, 2, 3]).unwrap();
    assert!(
        adapter.capabilities().persistent_encoding,
        "adapter is not persistent"
    );
    let streams = TransferPool::new(2).unwrap();
    check_refusals(&runner, &adapter, &streams);
    for tokens in [3, 100, 600, 1031, 2500] {
        check_round_trip(&runner, &adapter, &streams, tokens);
    }
}

/// `GUFO_NEMOTRON_BOLT_DRAFTER`, else `<trunk stem>-LiLiCorr.gguf` beside
/// the trunk.
fn drafter_path(trunk: &std::path::Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GUFO_NEMOTRON_BOLT_DRAFTER").filter(|p| !p.is_empty()) {
        return Some(path.into());
    }
    let stem = trunk.file_stem()?.to_string_lossy().into_owned();
    let path = trunk.with_file_name(format!("{stem}-LiLiCorr.gguf"));
    path.is_file().then_some(path)
}

#[test]
fn continuation() {
    let trunk = common::trunk_path();
    let mut model = Arc::new(
        Model::load(
            &trunk,
            ModelOptions {
                max_context: CONTEXT,
            },
        )
        .unwrap(),
    );
    check(&model);
    match drafter_path(&trunk) {
        Some(path) => {
            Arc::get_mut(&mut model)
                .expect("no slot holds the model")
                .load_drafter(&path)
                .unwrap();
            println!("drafter rings: checked");
            check(&model);
        }
        None => println!("drafter rings: absent"),
    }
    println!("continuation checks passed");
}
