//! The component-cache adapter through the cache's own paths on the released
//! files: checkpoints captured at a prompt boundary inside the prompt and at
//! its end restore into a fresh slot and into a slot holding another
//! frontier, and the restored state continues with the tokens and log
//! probabilities of the uninterrupted run. Runs autoregressive, then with
//! NVIDIA's LiLiCorr drafter beside the trunk (or
//! `GUFO_NEMOTRON_BOLT_DRAFTER`), whose rounds verify drafts.
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... cargo test --profile gpu-test -p gufo-nemotron \
//!   --features gpu,models --test component_adapter -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use gufo_cache::{
    Adapter, Checkpoint, CheckpointPurpose, CheckpointRequest, ExecutionHistory, IdleSpillConfig,
    InputIdentity, LeasedSlot, ResourceCategory, ResourceLedger, ResourceLimits, Rows, SlotId,
    SlotLease, StopToken,
};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{ComponentCacheResources, TextModelRunner, Token};
use gufo_hip::cache_backing::{RESTORE_LEASES, RESTORE_PRIORITY, RESTORE_STREAMS, TransferPool};
use gufo_hip::copy_engine::device_copy_engine;
use gufo_nemotron::engine::{Model, ModelOptions};
use gufo_nemotron::runner::{NemotronRunner, NemotronState};

type NemotronAdapter = dyn Adapter<Slot = NemotronState>;

const CONTEXT: u32 = 8192;
/// Prompt tokens before the inner checkpoint: not a chunk multiple, so the
/// checkpoint has a partial tail.
const INNER: usize = 777;
const DECODED: usize = 24;

/// Varied text over more than one 2,048-token pass, so drafts are rejected
/// as well as accepted.
fn prompt(runner: &NemotronRunner) -> Vec<Token> {
    let mut text = String::from("Inventory ledger.\n");
    for i in 0..200 {
        text += &format!(
            "Entry {i} holds {} units of part {}.\n",
            i * 7919 % 1009,
            i * 31 % 97
        );
    }
    text += "Which part does entry 42 hold? Answer briefly, then list the next three entries.";
    let tokens = runner.tokenize(&text).unwrap();
    assert!(
        tokens.len() > 2048 + 256,
        "prompt of {} tokens",
        tokens.len()
    );
    tokens
}

struct Cache {
    resources: ComponentCacheResources<NemotronState>,
    ledger: ResourceLedger,
    /// Restore leases on the device's copy engine, as a restore beside
    /// decode takes them (Gufo #1291), while `on_engine` is set.
    engine: TransferPool,
    on_engine: std::cell::Cell<bool>,
}

fn cache(runner: &NemotronRunner) -> Cache {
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

impl Cache {
    fn adapter(&self) -> Arc<NemotronAdapter> {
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

    /// [`Cache::restore`] on the copy engine, as a restore beside decode.
    fn restore_on_engine(
        &self,
        runner: &NemotronRunner,
        lease: &mut SlotLease<NemotronAdapter>,
        checkpoint: &Checkpoint,
    ) {
        self.on_engine.set(true);
        self.restore(runner, lease, checkpoint);
        self.on_engine.set(false);
    }

    fn slot(&self, id: u64) -> LeasedSlot<NemotronAdapter> {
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

    /// A checkpoint of the lease's frontier, every component copied: the
    /// adapter lends no rows.
    fn capture(
        &self,
        lease: &mut SlotLease<NemotronAdapter>,
        history: &mut ExecutionHistory,
        tokens: &[Token],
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
                    assert!(
                        adapter
                            .borrow_rows_view(lease.slot()?, r.component, r.first, r.end)
                            .is_none(),
                        "the adapter lent rows"
                    );
                    let mut stream = self.stream();
                    let mut done = if r.category == ResourceCategory::PrivateState {
                        adapter.capture_private(
                            lease.slot()?,
                            r.component,
                            &region,
                            stream.as_mut(),
                        )?
                    } else {
                        adapter.copy_rows_out(
                            lease.slot()?,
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
            .unwrap()
    }

    /// Restores `checkpoint` into the lease's slot, as the serving cache
    /// does from RAM: every component, then validation and reconciliation.
    fn restore(
        &self,
        runner: &NemotronRunner,
        lease: &mut SlotLease<NemotronAdapter>,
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
            let mut rows = |first: Rows, end: Rows, payload: &gufo_cache::Payload| {
                let pin = payload.pin_rows(&StopToken::none()).unwrap();
                let bytes = (end - first) as usize * d.row_bytes;
                let source = pin.bytes().unwrap().prefix(bytes).unwrap();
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
    runner: &NemotronRunner,
    state: &mut NemotronState,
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
        let step = runner.prefill(state, prompt, position, 2048).unwrap();
        position += step.consumed_tokens;
    }
    decode(runner, state, prompt)
}

fn decode(runner: &NemotronRunner, state: &mut NemotronState, prompt: &[Token]) -> Output {
    let mut sampler = SamplerState::new(greedy(), prompt).unwrap();
    let mut output = Vec::new();
    let drafting = runner.descriptor().capabilities.multi_token_decode;
    while output.len() < DECODED {
        if drafting {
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

fn conformance(name: &str, runner: &NemotronRunner) {
    let cache = cache(runner);
    let prompt = prompt(runner);
    let adapter = cache.adapter();
    let a = cache.slot(1);
    let b = cache.slot(2);
    let stop = StopToken::none();

    // The uninterrupted runs: the inner boundary, then the rest as a new
    // request on the live state; and the whole prompt, then decoding as a
    // new request.
    let (inner_expected, inner, end_expected, end) = {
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
        let positions = adapter.positions(lease.slot().unwrap());
        assert_eq!(positions.len(), adapter.components().len());
        assert!(positions.iter().all(|p| p.valid_rows == INNER as Rows));
        let inner = cache.capture(&mut lease, &mut history, &prompt[..INNER]);
        let inner_expected = continue_from(runner, lease.execution().unwrap(), &prompt, INNER);
        lease.reset().unwrap();
        let mut history = ExecutionHistory::cold(
            &cache.ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )
        .unwrap();
        let mut position = 0;
        while position < prompt.len() {
            let step = runner
                .prefill(lease.execution().unwrap(), &prompt, position, 2048)
                .unwrap();
            position += step.consumed_tokens;
        }
        let end = cache.capture(&mut lease, &mut history, &prompt);
        runner
            .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
            .unwrap();
        let end_expected = decode(runner, lease.execution().unwrap(), &prompt);
        lease.commit().unwrap();
        (inner_expected, inner, end_expected, end)
    };

    // Restores into a fresh slot, then into one holding another frontier,
    // then the prompt end again over the inner boundary's continuation.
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
    cache.restore(runner, &mut lease, &end);
    runner
        .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
        .unwrap();
    compare(
        &format!("{name} prompt end over a longer frontier"),
        &end_expected,
        &decode(runner, lease.execution().unwrap(), &prompt),
    );
    // A restore beside decode copies on the copy engine (Gufo #1291): the
    // same continuations.
    cache.restore_on_engine(runner, &mut lease, &inner);
    compare(
        &format!("{name} inner boundary on the copy engine"),
        &inner_expected,
        &continue_from(runner, lease.execution().unwrap(), &prompt, INNER),
    );
    cache.restore_on_engine(runner, &mut lease, &end);
    runner
        .prepare_prefix_reuse(lease.execution().unwrap(), &prompt)
        .unwrap();
    compare(
        &format!("{name} prompt end on the copy engine"),
        &end_expected,
        &decode(runner, lease.execution().unwrap(), &prompt),
    );
    lease.commit().unwrap();
    println!("{name},PASS");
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
fn restores_continue_exactly() {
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
    conformance(
        "nemotron-3.5-bolt",
        &NemotronRunner::new(Arc::clone(&model), CONTEXT, 0, None).unwrap(),
    );
    let path = drafter_path(&trunk).expect("NVIDIA's LiLiCorr drafter beside the trunk");
    Arc::get_mut(&mut model)
        .expect("no slot holds the model")
        .load_drafter(&path)
        .unwrap();
    conformance(
        "nemotron-3.5-bolt-lilicorr",
        &NemotronRunner::new(Arc::clone(&model), CONTEXT, 7, None).unwrap(),
    );
}
