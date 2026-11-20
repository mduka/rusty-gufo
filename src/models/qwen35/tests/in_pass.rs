//! In-pass prompt checkpoints (`PrefillThrough`, Gufo v0.35.0
//! `tests/models/qwen27b/in_pass_test.cpp`) on real weights, autoregressive
//! and with DFlash2:
//! cargo test --profile gpu-test -p gufo-qwen35 --features gpu --test in_pass
//!
//! Each capture equals, byte for byte and component by component, the state
//! after a prefill step that ends at its boundary; so do the completed
//! frontier, a restored capture continued in place, and the passes a step
//! cancelled at a pass's start or between its layers keeps. Greedy decoding
//! afterwards matches, and a cancelled step keeps the token its frontier
//! published. Needs the Qwen3.8 27B UD-Q4_K_XL (`GUFO_QWEN27B_MODEL`, else
//! the pinned file in the Hugging Face cache) and runs DFlash2 too with its
//! draft (`GUFO_QWEN27B_DFLASH`, else the pinned file).

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::{
    Adapter, ComponentPosition, MutationGuard, Region, ResourceLedger, ResourceLimits, Rows,
};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::{
    ComponentCacheResources, TextModelRunner, TextPrefillPass, TextPrefillProgress,
    TextPrefillStep, TextRunnerState, Token,
};
use gufo_hip::cache_backing::PinnedPages;
use gufo_qwen35::dflash::policy::DraftPolicy;
use gufo_qwen35::runner::{DFlashOptions, QwenRunner, QwenState, RunnerOptions};

type QwenAdapter = dyn Adapter<Slot = QwenState>;

/// One target model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 8192;
const BUDGET: usize = 4096;
/// A pass of five rows, the 2,048-row grid checkpoint and a stable boundary
/// 505 rows later, which leaves the five-row tail of the issue's prompt. The
/// claim refuses the first, more than one unit before the step's end; the
/// test captures it anyway for a short first pass, as a step resumed just
/// before a boundary runs one.
const BOUNDARIES: [usize; 3] = [5, 2048, 2553];
const END: usize = 2558;
const GROUPS: usize = 5;
const DECODED: usize = 24;

fn hub(relative: &str) -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap())
        .join(".cache/huggingface/hub")
        .join(relative)
}

fn target() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            hub("models--unsloth--Qwen3.8-27B-GGUF/snapshots/\
                 ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
        })
}

fn draft() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_DFLASH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            hub("models--z-lab--Qwen3.8-27B-DFlash2-GGUF/snapshots/\
                 2d9571f8ce46e151f61c6499c99dee6079e1d610/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")
        })
}

fn runner(model: &Path, draft: Option<&Path>) -> Arc<QwenRunner> {
    Arc::new(
        QwenRunner::load(&RunnerOptions {
            model_path: model.into(),
            max_context: CONTEXT,
            persistence: false,
            dflash: draft.map(|path| DFlashOptions {
                model_path: path.into(),
                max_draft_tokens: 7,
                min_draft_tokens: 1,
                policy: DraftPolicy::Adaptive,
            }),
            sessions: 2,
            vision_model_path: None,
        })
        .unwrap(),
    )
}

fn ledger(entries: usize) -> String {
    let mut text = String::from("Inventory ledger.\n");
    for i in 0..entries {
        text += &format!(
            "Entry {i} holds {} units of part {}.\n",
            i * 7919 % 1009,
            i * 31 % 97
        );
    }
    text + "Which part does entry 42 hold? Answer briefly."
}

/// A guard with nothing to preserve: the test borrows no rows.
struct NullGuard;

impl MutationGuard<QwenState> for NullGuard {
    fn before_overwrite(
        &self,
        _: &QwenState,
        _: gufo_cache::ComponentId,
        _: Rows,
        _: Rows,
    ) -> gufo_cache::Result<()> {
        Ok(())
    }

    fn before_release(&self, _: &QwenState, _: gufo_cache::ComponentId, _: Rows, _: Rows) {}
}

/// Every component of a state: its positions and bytes.
#[derive(Debug, Clone, PartialEq)]
struct Frozen {
    positions: Vec<ComponentPosition>,
    bytes: Vec<Vec<u8>>,
}

struct Cache {
    resources: ComponentCacheResources<QwenState>,
}

impl Cache {
    fn new(runner: &QwenRunner) -> Self {
        let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
        let resources = runner.create_cache_resources(&ledger, 0).unwrap();
        Self { resources }
    }

    fn adapter(&self) -> Arc<QwenAdapter> {
        self.resources.adapter.clone()
    }

    fn stream(&self) -> Box<dyn gufo_cache::Stream> {
        (self.resources.stream)().expect("a free transfer stream")
    }

    fn slot(&self) -> QwenState {
        self.adapter().create_slot(Arc::new(NullGuard)).unwrap()
    }

    /// Copies every component of `state` out: rows `0..valid_rows`, or the
    /// private state.
    fn capture(&self, state: &QwenState) -> Frozen {
        let adapter = self.adapter();
        let positions = adapter.positions(state);
        let bytes = adapter
            .components()
            .iter()
            .zip(&positions)
            .map(|(d, p)| {
                assert_eq!(d.id, p.id);
                let rows = d.kind.has_rows();
                let len = if rows {
                    p.valid_rows as usize * d.row_bytes
                } else {
                    d.state_bytes
                };
                let region = Region::new(PinnedPages::commit(len, true).unwrap());
                let mut stream = self.stream();
                let mut done = if rows {
                    adapter
                        .copy_rows_out(state, d.id, 0, p.valid_rows, &region, stream.as_mut())
                        .unwrap()
                } else {
                    adapter
                        .capture_private(state, d.id, &region, stream.as_mut())
                        .unwrap()
                };
                assert!(done.succeeded_after_wait(), "transfer failed");
                region.to_vec().unwrap()
            })
            .collect();
        Frozen { positions, bytes }
    }

    /// Loads `frozen` into `state` and validates it, as a restore does.
    fn load(&self, state: &mut QwenState, frozen: &Frozen) {
        let adapter = self.adapter();
        adapter.begin_restore(state, &frozen.positions).unwrap();
        for ((d, p), bytes) in adapter
            .components()
            .iter()
            .zip(&frozen.positions)
            .zip(&frozen.bytes)
        {
            let region = Region::new(PinnedPages::commit(bytes.len(), true).unwrap());
            region.copy_from(bytes).unwrap();
            let mut stream = self.stream();
            let mut done = if d.kind.has_rows() {
                adapter
                    .copy_rows_in(state, d.id, 0, p.valid_rows, &region, stream.as_mut())
                    .unwrap()
            } else {
                adapter
                    .load_private(state, d.id, &region, stream.as_mut())
                    .unwrap()
            };
            assert!(done.succeeded_after_wait(), "transfer failed");
        }
        assert!(
            adapter.validate(state, &frozen.positions).unwrap(),
            "restore rejected"
        );
    }
}

/// Requires `actual` to equal `expected`, naming the differing components.
fn same(actual: &Frozen, expected: &Frozen, what: &str) {
    let mut differing = String::new();
    if actual.positions != expected.positions {
        differing += " [positions]";
    }
    for (c, (x, y)) in actual.bytes.iter().zip(&expected.bytes).enumerate() {
        if x == y {
            continue;
        }
        let first = x.iter().zip(y).position(|(a, b)| a != b).unwrap_or(0);
        let count = x.iter().zip(y).filter(|(a, b)| a != b).count();
        differing += &format!(
            " [component {c} bytes {}/{} first {first} differing {count}]",
            x.len(),
            y.len()
        );
    }
    assert!(differing.is_empty(), "{what} differs:{differing}");
}

fn greedy(runner: &QwenRunner, state: &mut QwenState, count: usize) -> Vec<Token> {
    let config = SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    };
    let mut sampler = SamplerState::new(config, &[]).unwrap();
    let mut tokens = Vec::new();
    while tokens.len() < count {
        let step = runner
            .decode_step(state, count - tokens.len(), &mut sampler)
            .unwrap();
        tokens.extend(step.selections.iter().map(|s| s.token));
        if step.stop || step.selections.is_empty() {
            break;
        }
    }
    tokens
}

/// How a driven step ended.
#[derive(Debug)]
enum Outcome {
    Done(TextPrefillStep),
    Interrupted,
}

/// One in-pass step driven as the pool drives it: each layer-group stop
/// counts in `yields`, and `consume` reads the state at each boundary
/// before the step goes on.
fn drive(
    runner: &QwenRunner,
    state: &mut QwenState,
    prompt: &[Token],
    offset: usize,
    boundaries: &[usize],
    yields: &mut usize,
    consume: &mut dyn FnMut(&mut QwenState, usize),
) -> Outcome {
    let pass = TextPrefillPass {
        prompt,
        offset,
        max_input_tokens: BUDGET,
        boundaries,
        layer_groups: GROUPS,
        ..TextPrefillPass::default()
    };
    let mut progress = runner.begin_prefill(state, pass).unwrap();
    loop {
        progress = match progress {
            TextPrefillProgress::Paused => {
                *yields += 1;
                runner.resume_prefill(state).unwrap()
            }
            TextPrefillProgress::Boundary(index) => {
                consume(state, index);
                runner.resume_prefill(state).unwrap()
            }
            TextPrefillProgress::Done(step) => return Outcome::Done(step),
            TextPrefillProgress::Interrupted => return Outcome::Interrupted,
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cancel {
    LaterPassStart,
    LaterPassLayers,
    FirstPass,
}

fn check(name: &str, runner: &QwenRunner) {
    let capabilities = runner.descriptor().capabilities;
    assert!(
        capabilities.in_pass_checkpoint && capabilities.max_in_pass_checkpoints >= BOUNDARIES.len(),
        "Qwen27B must capture its prompt checkpoints in place"
    );
    let cache = Cache::new(runner);
    let adapter = cache.adapter();
    let mut a = cache.slot();
    let mut b = cache.slot();
    let mut prompt = runner.tokenize(&ledger(200)).unwrap();
    assert!(prompt.len() >= END, "in-pass prompt is too short");
    prompt.truncate(END);

    // The reference ends a step at each boundary, as a runner without
    // in-pass checkpoints does for a prompt snapshot target: a complete
    // frontier.
    let mut split = Vec::new();
    let mut at = 0;
    for boundary in BOUNDARIES {
        let step = runner
            .prefill(&mut b, &prompt[..boundary], at, BUDGET)
            .unwrap();
        assert!(
            step.consumed_tokens == boundary - at && step.decode_ready,
            "reference step did not end at its boundary"
        );
        split.push(cache.capture(&b));
        at = boundary;
    }
    assert!(
        runner
            .prefill(&mut b, &prompt, at, BUDGET)
            .unwrap()
            .decode_ready,
        "reference prompt incomplete"
    );
    let complete = cache.capture(&b);
    let expected = greedy(runner, &mut b, DECODED);

    // Claims: only inside the step, never at its ends, and only for a
    // boundary at most one 512-row prefill unit before the step's end. One
    // further from it ends the step, as without in-pass checkpoints.
    let claim = |prompt: &[Token], budget: usize, boundary: usize| {
        runner
            .prefill_checkpoint_bytes(&a, prompt, 0, budget, boundary)
            .unwrap()
    };
    for boundary in [BOUNDARIES[1], BOUNDARIES[2], END - 512] {
        assert_eq!(
            claim(&prompt, BUDGET, boundary),
            Some(0),
            "{boundary} refused"
        );
    }
    for boundary in [0, BOUNDARIES[0], END - 513, END, BUDGET] {
        assert_eq!(
            claim(&prompt, BUDGET, boundary),
            None,
            "claim of {boundary} outside the step's tail"
        );
    }
    assert_eq!(claim(&prompt, 2000, 2048), None, "claim beyond the budget");
    // A step of one unit or less runs unsplit and takes no boundary in
    // place.
    assert_eq!(
        claim(&prompt[..512], BUDGET, 500),
        None,
        "claim in one unit"
    );

    // In place, with the step split into layer groups across its passes. The
    // step also captures a boundary it would not claim, the five-row pass.
    let predicted: Vec<_> = BOUNDARIES
        .iter()
        .map(|&boundary| adapter.prefill_checkpoint_positions(&a, boundary as Rows))
        .collect();
    assert!(predicted.iter().all(|p| !p.is_empty()));
    let mut frozen = Vec::new();
    let mut yields = 0;
    let outcome = drive(
        runner,
        &mut a,
        &prompt,
        0,
        &BOUNDARIES,
        &mut yields,
        &mut |state, index| {
            assert_eq!(index, frozen.len(), "in-pass captures out of order");
            assert!(
                adapter.positions(state) == predicted[index],
                "in-pass positions differ from the admission prediction"
            );
            assert!(
                runner
                    .prefill(state, &prompt, BOUNDARIES[index], BUDGET)
                    .is_err(),
                "a pass ran while a consumer read its boundary"
            );
            assert!(
                !adapter.invalidate(state),
                "a consumer invalidated the frontier it reads"
            );
            frozen.push(cache.capture(state));
        },
    );
    let Outcome::Done(step) = outcome else {
        panic!("in-pass step interrupted");
    };
    assert!(
        step.consumed_tokens == END && step.decode_ready && frozen.len() == BOUNDARIES.len(),
        "in-pass step did not complete the prompt"
    );
    // Every group boundary lands on its own layer: one yield fewer than
    // groups.
    assert_eq!(yields, GROUPS - 1, "in-pass step yields");
    for (i, (frozen, split)) in frozen.iter().zip(&split).enumerate() {
        same(
            frozen,
            split,
            &format!("in-pass checkpoint at {}", BOUNDARIES[i]),
        );
    }
    same(&cache.capture(&a), &complete, "completed frontier");
    assert_eq!(
        greedy(runner, &mut a, DECODED),
        expected,
        "greedy decoding after in-pass checkpoints differs"
    );
    println!("{name},in_pass,PASS");

    // A restored capture continues in place like the steps it replaces.
    assert!(adapter.invalidate(&mut a), "reset before restore failed");
    cache.load(&mut a, &frozen[1]);
    runner.reconcile_state(&mut a, BOUNDARIES[1]).unwrap();
    runner
        .prepare_prefix_reuse(&mut a, &prompt[..BOUNDARIES[1]])
        .unwrap();
    let mut resumed = Vec::new();
    let outcome = drive(
        runner,
        &mut a,
        &prompt,
        BOUNDARIES[1],
        &BOUNDARIES[2..],
        &mut 0,
        &mut |state, _| resumed.push(cache.capture(state)),
    );
    assert!(
        matches!(outcome, Outcome::Done(step) if step.decode_ready) && resumed.len() == 1,
        "restored in-pass step did not complete the prompt"
    );
    same(&resumed[0], &split[2], "restored in-pass checkpoint");
    same(&cache.capture(&a), &complete, "restored frontier");
    assert_eq!(
        greedy(runner, &mut a, DECODED),
        expected,
        "greedy decoding after a restored checkpoint differs"
    );
    println!("{name},in_pass_restore,PASS");

    // Cancelling a later pass keeps the passes before it, as their separate
    // steps would: at its start, or between its layers while the step's
    // layer groups yield. Cancelling the first pass rolls the whole step
    // back.
    for cancel in [
        Cancel::LaterPassStart,
        Cancel::LaterPassLayers,
        Cancel::FirstPass,
    ] {
        assert!(
            adapter.invalidate(&mut a),
            "reset before cancellation failed"
        );
        runner.reconcile_state(&mut a, 0).unwrap();
        // The checks the cancelled pass passes first: none, or twelve, its
        // entry and first chunk and then at least one per layer, so that it
        // stops with eight or more layers queued and four of them complete.
        let pass_checks = if cancel == Cancel::LaterPassLayers {
            12
        } else {
            0
        };
        let armed = Arc::new(AtomicBool::new(cancel == Cancel::FirstPass));
        let checks = Arc::new(AtomicUsize::new(0));
        let (armed_check, counted) = (armed.clone(), checks.clone());
        a.set_cancellation_check(Some(Arc::new(move || {
            armed_check.load(Ordering::Relaxed)
                && counted.fetch_add(1, Ordering::Relaxed) >= pass_checks
        })));
        let mut consumed = 0;
        let outcome = drive(
            runner,
            &mut a,
            &prompt,
            0,
            &BOUNDARIES,
            &mut 0,
            &mut |_, index| {
                consumed += 1;
                if index == 1 {
                    armed.store(true, Ordering::Relaxed);
                }
            },
        );
        a.set_cancellation_check(None);
        if cancel == Cancel::FirstPass {
            assert!(
                matches!(outcome, Outcome::Interrupted)
                    && runner.checkpoint_position(&a).unwrap() == 0
                    && consumed == 0,
                "a cancelled first pass did not roll the step back"
            );
            continue;
        }
        assert!(
            checks.load(Ordering::Relaxed) > pass_checks,
            "{cancel:?}: the later pass was not cancelled"
        );
        assert!(
            matches!(outcome, Outcome::Done(step)
                if !step.decode_ready && step.consumed_tokens == BOUNDARIES[1])
                && runner.checkpoint_position(&a).unwrap() == BOUNDARIES[1]
                && consumed == 2,
            "{cancel:?}: a cancelled later pass did not keep the passes before it"
        );
        same(
            &cache.capture(&a),
            &split[1],
            "frontier kept by a cancelled step",
        );
    }
    println!("{name},in_pass_cancel,PASS");

    // A cancelled step keeps the token its frontier published, as a
    // cancelled prefill does: a prompt that continues with it still replays
    // it with decode arithmetic, a single-token step.
    assert!(adapter.invalidate(&mut a), "reset before resume failed");
    runner.reconcile_state(&mut a, 0).unwrap();
    let frontier = BOUNDARIES[0];
    assert!(
        runner
            .prefill(&mut a, &prompt[..frontier], 0, BUDGET)
            .unwrap()
            .decode_ready,
        "short prompt incomplete"
    );
    let mut sampler = SamplerState::new(SamplingConfig::default(), &[]).unwrap();
    let published = runner.select_next(&mut a, &mut sampler).unwrap().token;
    runner
        .prepare_prefix_reuse(&mut a, &prompt[..frontier])
        .unwrap();
    let mut continued = prompt[..100].to_vec();
    continued[frontier] = published;
    let mut diverging = continued.clone();
    diverging[frontier] = if prompt[frontier] != published {
        prompt[frontier]
    } else {
        prompt[frontier + 1]
    };
    assert_ne!(diverging[frontier], published, "no diverging token");
    a.set_cancellation_check(Some(Arc::new(|| true)));
    let dropped = drive(
        runner,
        &mut a,
        &diverging,
        frontier,
        &[frontier + 8],
        &mut 0,
        &mut |_, _| {},
    );
    a.set_cancellation_check(None);
    assert!(
        matches!(dropped, Outcome::Interrupted)
            && runner.checkpoint_position(&a).unwrap() == frontier,
        "a cancelled diverging step moved the frontier"
    );
    assert_eq!(
        runner
            .prefill(&mut a, &continued, frontier, BUDGET)
            .unwrap()
            .consumed_tokens,
        1,
        "a cancelled step lost the published token"
    );
    println!("{name},in_pass_resume,PASS");

    // A step stopped at a boundary takes no other step; invalidation ends
    // it.
    assert!(adapter.invalidate(&mut a) && adapter.invalidate(&mut b));
    runner.reconcile_state(&mut a, 0).unwrap();
    let pass = TextPrefillPass {
        prompt: &prompt,
        offset: 0,
        max_input_tokens: BUDGET,
        boundaries: &BOUNDARIES[2..],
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
    TextRunnerState::invalidate(&mut a);
    assert!(
        runner.resume_prefill(&mut a).is_err(),
        "an invalidated step resumed"
    );
    assert!(adapter.invalidate(&mut a), "final reset failed");
}

#[test]
fn in_pass_checkpoints_keep_the_split_steps_bytes() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    // One runner at a time keeps a single copy of the weights resident.
    check("AR", &runner(&target(), None));
    check("DFlash2", &runner(&target(), Some(&draft())));
}
