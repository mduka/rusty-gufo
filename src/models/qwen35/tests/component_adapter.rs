//! The component-cache adapter on real weights (Gufo v0.34.0
//! `src/models/qwen/continuation_adapter.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen35 --features gpu,models --test component_adapter
//!
//! Checkpoints captured at a prompt boundary inside the prompt and at its
//! end, with rows copied or borrowed from the live slot, restore into a
//! fresh slot and into a slot holding another frontier; the restored state
//! continues with the tokens and log probabilities of the uninterrupted run.
//! Borrowed rows survive the source slot's reset through its guard. Needs
//! the dense Qwen3.5 0.8B Q8_0 and the Qwen3.8 27B UD-Q4_K_XL with its
//! DFlash2 draft (`GUFO_QWEN27B_MODEL`, `GUFO_QWEN27B_DFLASH`, else the
//! pinned files in the Hugging Face cache).

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::{
    Adapter, Checkpoint, CheckpointPurpose, CheckpointRequest, ComponentKind, ExecutionHistory,
    IdleSpillConfig, InputIdentity, LeasedSlot, ResourceCategory, ResourceLedger, ResourceLimits,
    Rows, SlotId, SlotLease, StopToken,
};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{ComponentCacheResources, TextModelRunner, Token};
use gufo_qwen35::dflash::policy::DraftPolicy;
use gufo_qwen35::runner::{DFlashOptions, QwenRunner, QwenState, RunnerOptions};

type QwenAdapter = dyn Adapter<Slot = QwenState>;

/// One target model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 8192;
/// Prompt tokens before the inner checkpoint: not a chunk multiple, so the
/// checkpoint has a partial tail.
const INNER: usize = 777;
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

fn dense() -> PathBuf {
    hub("models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/\
         6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q8_0.gguf")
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
            sessions: 3,
            vision_model_path: None,
        })
        .unwrap(),
    )
}

/// Varied text, so DFlash2 drafts are rejected as well as accepted.
fn prompt(runner: &QwenRunner) -> Vec<Token> {
    let mut text = String::from("Inventory ledger.\n");
    for i in 0..90 {
        text += &format!(
            "Entry {i} holds {} units of part {}.\n",
            i * 7919 % 1009,
            i * 31 % 97
        );
    }
    text += "Which part does entry 42 hold? Answer briefly, then list the next three entries.";
    let tokens = runner.tokenize(&text).unwrap();
    assert!(
        tokens.len() > INNER + 256,
        "prompt of {} tokens",
        tokens.len()
    );
    tokens
}

struct Cache {
    resources: ComponentCacheResources<QwenState>,
    ledger: ResourceLedger,
}

fn cache(runner: &QwenRunner) -> Cache {
    let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
    let budget = 8usize << 30;
    let resources = runner.create_cache_resources(&ledger, budget).unwrap();
    if let Some(commit) = &resources.commit_backing {
        commit(budget).unwrap();
    }
    Cache { resources, ledger }
}

impl Cache {
    fn adapter(&self) -> Arc<QwenAdapter> {
        self.resources.adapter.clone()
    }

    fn stream(&self) -> Box<dyn gufo_cache::Stream> {
        (self.resources.stream)().expect("a free transfer stream")
    }

    /// A slot as the serving cache makes one: preservation leases a stream
    /// per piece (a transfer stream takes one completion); no idle copies,
    /// so every preservation is the guard's.
    fn slot(&self, id: u64) -> LeasedSlot<QwenAdapter> {
        let spill = IdleSpillConfig {
            piece_bytes: 1 << 20,
            acquire_stream: self.resources.stream.clone(),
            device_idle: Arc::new(|| false),
            reassignment_batch_size: self.resources.reassignment_batch_size,
        };
        LeasedSlot::new(
            &self.ledger,
            self.adapter(),
            self.stream(),
            SlotId(id),
            Some(spill),
        )
        .unwrap()
    }

    /// A checkpoint of the lease's frontier: private state copied, rows
    /// borrowed from the live slot or copied.
    fn capture(
        &self,
        lease: &mut SlotLease<QwenAdapter>,
        history: &mut ExecutionHistory,
        tokens: &[Token],
        borrow: bool,
    ) -> Arc<Checkpoint> {
        let adapter = self.adapter();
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

    /// Restores `checkpoint` into the lease's slot, as the serving cache
    /// does from RAM: every component, then validation and reconciliation.
    fn restore(
        &self,
        runner: &QwenRunner,
        lease: &mut SlotLease<QwenAdapter>,
        checkpoint: &Checkpoint,
    ) {
        let adapter = self.adapter();
        let positions: Vec<_> = checkpoint.components().iter().map(|c| c.position).collect();
        adapter
            .begin_restore(lease.execution().unwrap(), &positions)
            .unwrap();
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
            let mut rows = |first: Rows, end: Rows, payload: &gufo_cache::Payload| {
                let pin = payload.pin_rows(&StopToken::none()).unwrap();
                let bytes = (end - first) as usize * d.row_bytes;
                let source = pin.bytes().unwrap().prefix(bytes).unwrap();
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
            };
            for chunk in &c.chunks {
                rows(chunk.first(), chunk.end(), chunk.storage());
            }
            if let Some(tail) = &c.tail {
                let first = c.position.valid_rows / d.rows_per_chunk * d.rows_per_chunk;
                rows(first, c.position.valid_rows, tail);
            }
        }
        assert!(
            adapter
                .validate(lease.execution().unwrap(), &positions)
                .unwrap()
        );
        runner
            .reconcile_state(lease.execution().unwrap(), checkpoint.boundary() as usize)
            .unwrap();
    }
}

fn greedy() -> SamplingConfig {
    SamplingConfig {
        temperature: 0.0,
        logprobs: Some(5),
        ..SamplingConfig::default()
    }
}

/// Tokens and log probabilities of a continuation.
type Output = Vec<(Token, Option<TokenLogprobs>)>;

/// Prefills `prompt[offset..]` and decodes [`DECODED`] tokens, beginning a
/// request at `offset` as the pool does on a retained prefix.
fn continue_from(
    runner: &QwenRunner,
    state: &mut QwenState,
    prompt: &[Token],
    offset: usize,
) -> Output {
    if offset != 0 {
        // As a restored state is: reconciled at the boundary, then reused.
        runner.reconcile_state(state, offset).unwrap();
        runner
            .prepare_prefix_reuse(state, &prompt[..offset])
            .unwrap();
    }
    let mut position = offset;
    while position < prompt.len() {
        let step = runner.prefill(state, prompt, position, 4096).unwrap();
        position += step.consumed_tokens;
    }
    decode(runner, state, prompt)
}

fn decode(runner: &QwenRunner, state: &mut QwenState, prompt: &[Token]) -> Output {
    let mut sampler = SamplerState::new(greedy(), prompt).unwrap();
    let mut output = Vec::new();
    let speculative = runner.descriptor().capabilities.multi_token_decode;
    while output.len() < DECODED {
        if speculative {
            let step = runner
                .decode_step(state, DECODED - output.len(), &mut sampler)
                .unwrap();
            output.extend(step.selections.into_iter().map(|s| (s.token, s.logprobs)));
            if step.stop {
                break;
            }
        } else {
            let selection = runner.select_next(state, &mut sampler).unwrap();
            if selection.stop {
                break;
            }
            output.push((selection.token, selection.logprobs));
            runner.advance(state, selection.token).unwrap();
        }
    }
    output
}

fn compare(name: &str, expected: &Output, actual: &Output) {
    assert_eq!(
        expected.iter().map(|o| o.0).collect::<Vec<_>>(),
        actual.iter().map(|o| o.0).collect::<Vec<_>>(),
        "{name}: tokens"
    );
    assert_eq!(expected, actual, "{name}: log probabilities");
}

/// Every Qwen component reports the frontier; their inventory is C++'s.
fn check_inventory(runner: &QwenRunner, cache: &Cache, state: &QwenState, position: usize) {
    let adapter = cache.adapter();
    let positions = adapter.positions(state);
    assert_eq!(positions.len(), adapter.components().len());
    assert!(positions.iter().all(|p| p.valid_rows == position as Rows));
    let rows = adapter
        .components()
        .iter()
        .filter(|d| d.kind == ComponentKind::AppendRows)
        .count();
    let private = adapter.components().len() - rows;
    let speculative = runner.descriptor().capabilities.multi_token_decode;
    // Metadata, logits and frontier, a convolution and DeltaNet state per
    // recurrent layer; with DFlash2 its metadata, two rings per draft layer
    // and the pending features.
    assert!(rows > 0 && rows % 2 == 0);
    assert!(private >= 3 + (if speculative { 4 } else { 0 }));
}

fn conformance(name: &str, runner: &Arc<QwenRunner>) {
    let cache = cache(runner);
    let prompt = prompt(runner);
    let adapter = cache.adapter();
    let a = cache.slot(1);
    let b = cache.slot(2);
    let stop = StopToken::none();

    // The uninterrupted runs: the inner boundary, then the rest as a new
    // request on the live state; and the whole prompt, then decoding as a
    // new request.
    let (inner_expected, inner, end_expected, end, borrowed) = {
        let mut lease = a.acquire(None, &stop).unwrap();
        let mut history = ExecutionHistory::cold(
            &cache.ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )
        .unwrap();
        let mut position = 0;
        while position < INNER {
            let step = runner
                .prefill(
                    lease.execution().unwrap(),
                    &prompt,
                    position,
                    INNER - position,
                )
                .unwrap();
            position += step.consumed_tokens;
        }
        check_inventory(runner, &cache, lease.slot().unwrap(), INNER);
        let inner = cache.capture(&mut lease, &mut history, &prompt[..INNER], false);
        let borrowed = cache.capture(&mut lease, &mut history, &prompt[..INNER], true);
        let inner_expected = continue_from(runner, lease.execution().unwrap(), &prompt, INNER);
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
        let mut history = ExecutionHistory::cold(
            &cache.ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )
        .unwrap();
        let mut position = 0;
        while position < prompt.len() {
            let step = runner
                .prefill(lease.execution().unwrap(), &prompt, position, 4096)
                .unwrap();
            position += step.consumed_tokens;
        }
        let end = cache.capture(&mut lease, &mut history, &prompt, true);
        runner
            .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
            .unwrap();
        let end_expected = decode(runner, lease.execution().unwrap(), &prompt);
        lease.commit().unwrap();
        (inner_expected, inner, end_expected, end, borrowed)
    };

    // Restores into a fresh slot, then into one holding another frontier.
    let mut lease = b.acquire(None, &stop).unwrap();
    cache.restore(runner, &mut lease, &end);
    runner
        .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
        .unwrap();
    compare(
        &format!("{name} prompt end into a fresh slot"),
        &end_expected,
        &decode(runner, lease.execution().unwrap(), &prompt),
    );
    cache.restore(runner, &mut lease, &inner);
    compare(
        &format!("{name} inner boundary over another frontier"),
        &inner_expected,
        &continue_from(runner, lease.execution().unwrap(), &prompt, INNER),
    );
    cache.restore(runner, &mut lease, &borrowed);
    compare(
        &format!("{name} preserved borrowed rows"),
        &inner_expected,
        &continue_from(runner, lease.execution().unwrap(), &prompt, INNER),
    );
    // Restoring rows borrowed from a live slot: the end checkpoint's rows
    // still live in slot A, which committed its frontier.
    cache.restore(runner, &mut lease, &end);
    runner
        .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
        .unwrap();
    compare(
        &format!("{name} rows read from a live slot"),
        &end_expected,
        &decode(runner, lease.execution().unwrap(), &prompt),
    );
    lease.commit().unwrap();
    // Taking slot A cold preserves the end checkpoint's rows; it still
    // restores.
    drop(a.acquire(None, &stop).unwrap());
    assert!(
        end.components()
            .iter()
            .flat_map(|c| &c.chunks)
            .all(|chunk| chunk.storage().borrowed_from().is_none())
    );
    let mut lease = b.acquire(None, &stop).unwrap();
    cache.restore(runner, &mut lease, &end);
    runner
        .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
        .unwrap();
    compare(
        &format!("{name} preserved prompt end"),
        &end_expected,
        &decode(runner, lease.execution().unwrap(), &prompt),
    );
    println!("{name},PASS");
}

#[test]
fn dense_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("qwen3.5-0.8b", &runner(&dense(), None));
}

#[test]
fn target_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("qwen3.8-27b", &runner(&target(), None));
}

#[test]
fn dflash_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("qwen3.8-27b-dflash2", &runner(&target(), Some(&draft())));
}
