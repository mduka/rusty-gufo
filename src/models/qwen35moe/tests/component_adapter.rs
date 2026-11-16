//! The component-cache adapter on real weights (the extension's
//! `q35/model/continuation_adapter.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen35moe --features gpu --test component_adapter
//!
//! Checkpoints captured at a prompt boundary inside the prompt and at its
//! end, with rows copied or borrowed from the live slot, restore into a
//! fresh slot and into a slot holding another frontier; the restored state
//! continues with the tokens and log probabilities of the uninterrupted run.
//! Borrowed rows survive the source slot's reset through its guard. Covers
//! the target alone, with DFlash2 and with the embedded MTP head (whose
//! rows are copied, never borrowed). Needs `GUFO_QWEN35MOE_MODEL`
//! (UD-Q4_K_M) and `GUFO_QWEN35MOE_DFLASH_MODEL`.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError};

use gufo_cache::{
    Adapter, Checkpoint, CheckpointPurpose, CheckpointRequest, ComponentKind, ExecutionHistory,
    IdleSpillConfig, InputIdentity, LeasedSlot, ResourceCategory, ResourceLedger, ResourceLimits,
    Rows, SlotId, SlotLease, StopToken,
};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{ComponentCacheResources, TextModelRunner, Token};
use gufo_qwen35moe::dflash::draft::Draft;
use gufo_qwen35moe::dflash::policy::DraftPolicy;
use gufo_qwen35moe::mtp::MtpBackend;
use gufo_qwen35moe::runner::{
    DFlashOptions, MtpOptions, QwenRunner, QwenState, RunnerOptions, ServeDraft,
};

use common::{SERIAL, UD_Q4_K_M};

type QwenAdapter<D> = dyn Adapter<Slot = QwenState<D>>;

const CONTEXT: u32 = 8192;
/// Prompt tokens before the inner checkpoint: not a chunk multiple, so the
/// checkpoint has a partial tail.
const INNER: usize = 777;
const DECODED: usize = 24;

fn draft() -> PathBuf {
    std::env::var_os("GUFO_QWEN35MOE_DFLASH_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("GUFO_QWEN35MOE_DFLASH_MODEL"))
}

enum Speculation<'a> {
    None,
    DFlash(&'a Path),
    Mtp,
}

fn runner<D: ServeDraft>(model: &Path, speculation: Speculation<'_>) -> Arc<QwenRunner<D>> {
    let (dflash, mtp) = match speculation {
        Speculation::None => (None, None),
        Speculation::DFlash(path) => (
            Some(DFlashOptions {
                model_path: path.into(),
                max_draft_tokens: 7,
                min_draft_tokens: 1,
                policy: DraftPolicy::Adaptive,
            }),
            None,
        ),
        // The MTP block is embedded in the target's GGUF.
        Speculation::Mtp => (
            None,
            Some(MtpOptions {
                model_path: model.into(),
                max_draft_tokens: 3,
                min_draft_tokens: 1,
            }),
        ),
    };
    Arc::new(
        QwenRunner::<D>::load(&RunnerOptions {
            model_path: model.into(),
            max_context: CONTEXT,
            persistence: false,
            dflash,
            mtp,
            sessions: 3,
            vision_model_path: None,
        })
        .unwrap(),
    )
}

/// Varied text, so drafts are rejected as well as accepted.
fn prompt<D: ServeDraft>(runner: &QwenRunner<D>) -> Vec<Token> {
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

struct Cache<D: ServeDraft> {
    resources: ComponentCacheResources<QwenState<D>>,
    ledger: ResourceLedger,
}

fn cache<D: ServeDraft>(runner: &QwenRunner<D>) -> Cache<D> {
    let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
    let budget = 8usize << 30;
    let resources = runner.create_cache_resources(&ledger, budget).unwrap();
    if let Some(commit) = &resources.commit_backing {
        commit(budget).unwrap();
    }
    Cache { resources, ledger }
}

impl<D: ServeDraft> Cache<D> {
    fn adapter(&self) -> Arc<QwenAdapter<D>> {
        self.resources.adapter.clone()
    }

    fn stream(&self) -> Box<dyn gufo_cache::Stream> {
        (self.resources.stream)().expect("a free transfer stream")
    }

    /// A slot as the serving cache makes one: preservation leases a stream
    /// per piece (a transfer stream takes one completion); no idle copies,
    /// so every preservation is the guard's.
    fn slot(&self, id: u64) -> LeasedSlot<QwenAdapter<D>> {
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
        lease: &mut SlotLease<QwenAdapter<D>>,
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
        runner: &QwenRunner<D>,
        lease: &mut SlotLease<QwenAdapter<D>>,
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

/// Tokens and log probabilities of a continuation, and the tokens each
/// decode step selected: a draft restored differently proposes differently,
/// which greedy verification hides in the tokens but not in the widths.
#[derive(Debug, Default, PartialEq)]
struct Output {
    tokens: Vec<(Token, Option<TokenLogprobs>)>,
    widths: Vec<usize>,
}

/// Prefills `prompt[offset..]` and decodes [`DECODED`] tokens, beginning a
/// request at `offset` as the pool does on a retained prefix.
fn continue_from<D: ServeDraft>(
    runner: &QwenRunner<D>,
    state: &mut QwenState<D>,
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

fn decode<D: ServeDraft>(
    runner: &QwenRunner<D>,
    state: &mut QwenState<D>,
    prompt: &[Token],
) -> Output {
    let mut sampler = SamplerState::new(greedy(), prompt).unwrap();
    let mut output = Output::default();
    let speculative = runner.descriptor().capabilities.multi_token_decode;
    while output.tokens.len() < DECODED {
        if speculative {
            let step = runner
                .decode_step(state, DECODED - output.tokens.len(), &mut sampler)
                .unwrap();
            output.widths.push(step.selections.len());
            output
                .tokens
                .extend(step.selections.into_iter().map(|s| (s.token, s.logprobs)));
            if step.stop {
                break;
            }
        } else {
            let selection = runner.select_next(state, &mut sampler).unwrap();
            if selection.stop {
                break;
            }
            output.tokens.push((selection.token, selection.logprobs));
            output.widths.push(1);
            runner.advance(state, selection.token).unwrap();
        }
    }
    output
}

fn compare(name: &str, expected: &Output, actual: &Output) {
    assert_eq!(
        expected.tokens.iter().map(|o| o.0).collect::<Vec<_>>(),
        actual.tokens.iter().map(|o| o.0).collect::<Vec<_>>(),
        "{name}: tokens"
    );
    assert_eq!(expected.tokens, actual.tokens, "{name}: log probabilities");
    assert_eq!(expected.widths, actual.widths, "{name}: accepted widths");
}

/// Every target component reports the frontier, the MTP head's rows trail
/// it by one; the inventory is C++'s.
fn check_inventory<D: ServeDraft>(
    cache: &Cache<D>,
    state: &QwenState<D>,
    position: usize,
    speculation: &Speculation<'_>,
) {
    let adapter = cache.adapter();
    let positions = adapter.positions(state);
    let descriptors = adapter.components();
    assert_eq!(positions.len(), descriptors.len());
    let rows = descriptors
        .iter()
        .filter(|d| d.kind == ComponentKind::AppendRows)
        .count();
    let private = descriptors.len() - rows;
    // Metadata, logits and frontier, a convolution and DeltaNet state per
    // recurrent layer (30 of 40); with DFlash2 its metadata, two rings per
    // draft layer and the pending features; with MTP its metadata, the
    // target row and two row components after the target's.
    let target_rows = 2 * 10;
    let target_private = 3 + 2 * 30;
    match speculation {
        Speculation::None => {
            assert_eq!((rows, private), (target_rows, target_private));
        }
        Speculation::DFlash(_) => {
            assert_eq!(rows, target_rows);
            assert!(private > target_private + 4);
        }
        Speculation::Mtp => {
            assert_eq!((rows, private), (target_rows + 2, target_private + 2));
        }
    }
    let mtp_rows = match speculation {
        Speculation::Mtp => 2,
        _ => 0,
    };
    let (target, mtp) = positions.split_at(positions.len() - mtp_rows);
    assert!(target.iter().all(|p| p.valid_rows == position as Rows));
    assert!(mtp.iter().all(|p| p.valid_rows + 1 == position as Rows));
}

fn conformance<D: ServeDraft>(
    name: &str,
    runner: &Arc<QwenRunner<D>>,
    speculation: Speculation<'_>,
) {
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
        check_inventory(&cache, lease.slot().unwrap(), INNER, &speculation);
        let inner = cache.capture(&mut lease, &mut history, &prompt[..INNER], false);
        let borrowed = cache.capture(&mut lease, &mut history, &prompt[..INNER], true);
        let inner_expected = continue_from(&**runner, lease.execution().unwrap(), &prompt, INNER);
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
        let end_expected = decode(&**runner, lease.execution().unwrap(), &prompt);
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
        &decode(&**runner, lease.execution().unwrap(), &prompt),
    );
    cache.restore(runner, &mut lease, &inner);
    compare(
        &format!("{name} inner boundary over another frontier"),
        &inner_expected,
        &continue_from(&**runner, lease.execution().unwrap(), &prompt, INNER),
    );
    cache.restore(runner, &mut lease, &borrowed);
    compare(
        &format!("{name} preserved borrowed rows"),
        &inner_expected,
        &continue_from(&**runner, lease.execution().unwrap(), &prompt, INNER),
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
        &decode(&**runner, lease.execution().unwrap(), &prompt),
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
        &decode(&**runner, lease.execution().unwrap(), &prompt),
    );
    println!(
        "{name},PASS,inner widths {:?},end widths {:?}",
        inner_expected.widths, end_expected.widths
    );
}

#[test]
fn target_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = UD_Q4_K_M.model();
    conformance(
        "qwen3.6-35b-a3b",
        &runner::<Draft>(&model, Speculation::None),
        Speculation::None,
    );
}

#[test]
fn dflash_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = UD_Q4_K_M.model();
    let draft = draft();
    conformance(
        "qwen3.6-35b-a3b-dflash2",
        &runner::<Draft>(&model, Speculation::DFlash(&draft)),
        Speculation::DFlash(&draft),
    );
}

#[test]
fn mtp_restores_continue_exactly() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = UD_Q4_K_M.model();
    conformance(
        "qwen3.6-35b-a3b-mtp",
        &runner::<MtpBackend>(&model, Speculation::Mtp),
        Speculation::Mtp,
    );
}
