//! The component-cache adapter on real weights (the extension's
//! `q35/model/continuation_adapter.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen35moe --features gpu --test component_adapter
//!
//! Checkpoints captured at a prompt boundary inside the prompt and at its
//! end, with rows copied or borrowed from the live slot, restore into a
//! fresh slot and into a slot holding another frontier; the restored state
//! continues with the tokens and log probabilities of the uninterrupted run.
//! Borrowed rows survive the source slot's reset through its guard. A
//! prefill step the request's cancellation cuts short rolls back to the
//! state before it, byte for byte, and continues like a slot that never saw
//! the cancellation (the extension's `PrefillScope`, Gufo's
//! `CheckPrefillCancellation`). Covers
//! the target alone, with DFlash2 and with the embedded MTP head (whose
//! rows are copied, never borrowed). Needs `GUFO_QWEN35MOE_MODEL`
//! (UD-Q4_K_M) and `GUFO_QWEN35MOE_DFLASH_MODEL`.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, PoisonError};

use gufo_cache::{
    Adapter, Checkpoint, CheckpointPurpose, CheckpointRequest, ComponentKind, ExecutionHistory,
    IdleSpillConfig, InputIdentity, LeasedSlot, ResourceCategory, ResourceLedger, ResourceLimits,
    Rows, SlotId, SlotLease, StopToken,
};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    ComponentCacheResources, TextModelRunner, TextPrefillPass, TextPrefillProgress,
    TextRunnerState, Token,
};
use gufo_hip::cache_backing::{RESTORE_LEASES, RESTORE_PRIORITY, RESTORE_STREAMS, TransferPool};
use gufo_hip::copy_engine::device_copy_engine;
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
    /// Restore leases on the device's copy engine, as a restore beside
    /// decode takes them (Gufo #1291), while `on_engine` is set.
    engine: TransferPool,
    on_engine: std::cell::Cell<bool>,
}

fn cache<D: ServeDraft>(runner: &QwenRunner<D>) -> Cache<D> {
    let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
    let budget = 8usize << 30;
    let resources = runner.create_cache_resources(&ledger, budget).unwrap();
    if let Some(commit) = &resources.commit_backing {
        commit(budget).unwrap();
    }
    let engine = TransferPool::with_priority(
        RESTORE_LEASES,
        RESTORE_STREAMS,
        RESTORE_PRIORITY,
        Some(device_copy_engine().expect("gfx1151 has an SDMA copy engine")),
    )
    .unwrap();
    Cache {
        resources,
        ledger,
        engine,
        on_engine: std::cell::Cell::new(false),
    }
}

impl<D: ServeDraft> Cache<D> {
    fn adapter(&self) -> Arc<QwenAdapter<D>> {
        self.resources.adapter.clone()
    }

    fn stream(&self) -> Box<dyn gufo_cache::Stream> {
        (self.resources.stream)().expect("a free transfer stream")
    }

    /// A restore's stream: on the copy engine while `on_engine` is set.
    fn restore_stream(&self) -> Box<dyn gufo_cache::Stream> {
        if !self.on_engine.get() {
            return self.stream();
        }
        let stream = self
            .engine
            .try_acquire_engine()
            .expect("a free restore lease");
        assert!(stream.on_engine());
        Box::new(stream)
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
    /// borrowed from the live slot or copied. A borrowing capture runs in
    /// the adapter's capture scope, as the serving cache's.
    fn capture(
        &self,
        lease: &mut SlotLease<QwenAdapter<D>>,
        history: &mut ExecutionHistory,
        tokens: &[Token],
        borrow: bool,
    ) -> Arc<Checkpoint> {
        let adapter = self.adapter();
        let _scope = borrow.then(|| adapter.begin_capture(lease.slot().unwrap()).unwrap());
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

    /// [`Cache::restore`] on the copy engine, as a restore beside decode.
    fn restore_on_engine(
        &self,
        runner: &QwenRunner<D>,
        lease: &mut SlotLease<QwenAdapter<D>>,
        checkpoint: &Checkpoint,
    ) {
        self.on_engine.set(true);
        self.restore(runner, lease, checkpoint);
        self.on_engine.set(false);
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
                let mut stream = self.restore_stream();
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
                pins[j]
                    .bytes()
                    .unwrap()
                    .prefix((end - first) as usize * d.row_bytes)
                    .unwrap()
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
                let mut stream = self.restore_stream();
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
    // A restore beside decode copies on the copy engine (Gufo #1291): from
    // backing, and from the rows slot A still lends, the same
    // continuations.
    cache.restore_on_engine(runner, &mut lease, &inner);
    compare(
        &format!("{name} inner boundary on the copy engine"),
        &inner_expected,
        &continue_from(&**runner, lease.execution().unwrap(), &prompt, INNER),
    );
    cache.restore_on_engine(runner, &mut lease, &end);
    runner
        .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
        .unwrap();
    compare(
        &format!("{name} lent rows on the copy engine"),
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

/// Every payload's bytes, component by component: private state, chunks,
/// tail. Only for checkpoints whose payloads are host backing (copied).
fn payload_bytes(checkpoint: &Checkpoint) -> Vec<Vec<u8>> {
    let mut bytes = Vec::new();
    for c in checkpoint.components() {
        let d = c.descriptor;
        if let Some(private) = &c.private_state {
            let pin = private.pin_rows(&StopToken::none()).unwrap();
            bytes.push(
                pin.bytes()
                    .unwrap()
                    .prefix(d.state_bytes)
                    .unwrap()
                    .to_vec()
                    .unwrap(),
            );
        }
        let mut rows = |first: Rows, end: Rows, payload: &gufo_cache::Payload| {
            let pin = payload.pin_rows(&StopToken::none()).unwrap();
            let len = (end - first) as usize * d.row_bytes;
            bytes.push(pin.bytes().unwrap().prefix(len).unwrap().to_vec().unwrap());
        };
        for chunk in &c.chunks {
            rows(chunk.first(), chunk.end(), chunk.storage());
        }
        if let Some(tail) = &c.tail {
            let first = c.position.valid_rows / d.rows_per_chunk * d.rows_per_chunk;
            rows(first, c.position.valid_rows, tail);
        }
    }
    bytes
}

/// Runs the step `prompt[offset..]` with a check that reports cancellation
/// from its `stop`th poll on (the first is the step's entry, later ones lie
/// in its layer stack); the runner reports it interrupted.
fn interrupt<D: ServeDraft>(
    runner: &QwenRunner<D>,
    state: &mut QwenState<D>,
    prompt: &[Token],
    offset: usize,
    stop: usize,
) {
    let polls = Arc::new(AtomicUsize::new(0));
    let counter = polls.clone();
    state.set_cancellation_check(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst) + 1 >= stop
    })));
    let pass = TextPrefillPass {
        prompt,
        offset,
        max_input_tokens: prompt.len() - offset,
        boundaries: &[],
        layer_groups: 1,
        lookahead: &[],
        prompt_end: prompt.len(),
    };
    let progress = runner.begin_prefill(state, pass).unwrap();
    state.set_cancellation_check(None);
    assert!(
        matches!(progress, TextPrefillProgress::Interrupted),
        "stop {stop}: the step ignored its cancellation"
    );
    assert!(polls.load(Ordering::SeqCst) >= stop);
}

/// Gufo's `CheckPrefillCancellation` through the runner and the adapter,
/// on two slots: from position 0 and behind 37 tokens, a 129-token step
/// cancelled at its entry or inside its layer stack rolls back to the state
/// before it (every component copied out equals its copy from before the
/// step, byte for byte, and the checkpoint position is the step's start).
/// The step run again then leaves the bytes of the control slot, which
/// never saw a cancellation, and both continue alike. Then a token the
/// previous request selected stays pending although the cancelled step's
/// first token did not match it.
fn prefill_cancellation<D: ServeDraft>(name: &str, runner: &Arc<QwenRunner<D>>) {
    let cache = cache(runner);
    let adapter = cache.adapter();
    let source = cache.slot(1);
    let control = cache.slot(2);
    let stop = StopToken::none();
    let fixture = runner
        .tokenize("Prompt cancellation must preserve the completed recurrent state. ")
        .unwrap();
    let tokens: Vec<Token> = (0..256).map(|i| fixture[i % fixture.len()]).collect();
    let bytes = |lease: &mut SlotLease<QwenAdapter<D>>, tokens: &[Token]| {
        let mut history = ExecutionHistory::cold(
            &cache.ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )
        .unwrap();
        payload_bytes(&cache.capture(lease, &mut history, tokens, false))
    };
    let speculative = runner.descriptor().capabilities.multi_token_decode;
    for prefix in [0usize, 37] {
        for polls in [1, 4, 12] {
            let case = format!("{name} prefix {prefix}, stop {polls}");
            let mut a = source.acquire(None, &stop).unwrap();
            let mut b = control.acquire(None, &stop).unwrap();
            for lease in [&mut a, &mut b] {
                lease.reset().unwrap();
                if prefix > 0 {
                    runner
                        .prefill(lease.execution().unwrap(), &tokens[..prefix], 0, prefix)
                        .unwrap();
                }
            }
            let prompt = &tokens[..prefix + 129];
            let before = bytes(&mut a, &tokens[..prefix]);
            interrupt(runner, a.execution().unwrap(), prompt, prefix, polls);
            assert_eq!(
                runner.checkpoint_position(a.slot().unwrap()).unwrap(),
                prefix
            );
            assert!(
                bytes(&mut a, &tokens[..prefix]) == before,
                "{case}: the cancelled step changed its frontier"
            );
            for lease in [&mut a, &mut b] {
                let step = runner
                    .prefill(lease.execution().unwrap(), prompt, prefix, 129)
                    .unwrap();
                assert!(step.consumed_tokens == 129 && step.decode_ready);
            }
            assert!(
                bytes(&mut a, prompt) == bytes(&mut b, prompt),
                "{case}: the rollback changed the resumed state"
            );
            compare(
                &case,
                &decode(runner, b.execution().unwrap(), prompt),
                &decode(runner, a.execution().unwrap(), prompt),
            );
            a.commit().unwrap();
            b.commit().unwrap();
        }
    }

    // A pending token: the previous request selected it without feeding it.
    let prefix = 64;
    let mut a = source.acquire(None, &stop).unwrap();
    let mut b = control.acquire(None, &stop).unwrap();
    let mut pending = Vec::new();
    for lease in [&mut a, &mut b] {
        lease.reset().unwrap();
        let state = lease.execution().unwrap();
        runner.prefill(state, &tokens[..prefix], 0, prefix).unwrap();
        let mut sampler = SamplerState::new(greedy(), &tokens[..prefix]).unwrap();
        let token = if speculative {
            let step = runner.decode_step(state, 1, &mut sampler).unwrap();
            step.selections[0].token
        } else {
            runner.select_next(state, &mut sampler).unwrap().token
        };
        pending.push(token);
        runner
            .prepare_prefix_reuse(state, &tokens[..prefix])
            .unwrap();
    }
    assert_eq!(pending[0], pending[1]);
    let mut prompt = tokens[..prefix + 129].to_vec();
    prompt[prefix] = if fixture[0] == pending[0] {
        fixture[1]
    } else {
        fixture[0]
    };
    let before = bytes(&mut a, &tokens[..prefix]);
    interrupt(runner, a.execution().unwrap(), &prompt, prefix, 12);
    assert!(
        bytes(&mut a, &tokens[..prefix]) == before,
        "{name}: the cancelled step lost the pending token"
    );
    for lease in [&mut a, &mut b] {
        runner
            .prefill(lease.execution().unwrap(), &prompt, prefix, 129)
            .unwrap();
    }
    assert!(
        bytes(&mut a, &prompt) == bytes(&mut b, &prompt),
        "{name}: the rollback over a pending token changed the resumed state"
    );
    compare(
        &format!("{name} after a pending token"),
        &decode(runner, b.execution().unwrap(), &prompt),
        &decode(runner, a.execution().unwrap(), &prompt),
    );
    println!("{name},prefill_cancellation,PASS");
}

#[test]
fn target_prefill_cancellation_rolls_back() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = UD_Q4_K_M.model();
    prefill_cancellation(
        "qwen3.6-35b-a3b",
        &runner::<Draft>(&model, Speculation::None),
    );
}

#[test]
fn dflash_prefill_cancellation_rolls_back() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = UD_Q4_K_M.model();
    let draft = draft();
    prefill_cancellation(
        "qwen3.6-35b-a3b-dflash2",
        &runner::<Draft>(&model, Speculation::DFlash(&draft)),
    );
}

#[test]
fn mtp_prefill_cancellation_rolls_back() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let model = UD_Q4_K_M.model();
    prefill_cancellation(
        "qwen3.6-35b-a3b-mtp",
        &runner::<MtpBackend>(&model, Speculation::Mtp),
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
