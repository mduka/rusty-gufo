//! Request-scoped text adapters (Gufo #1536, #1978, #1958, #1962, #1964,
//! #1968, #2182): the registry of `--lora`, `--lora-scaled` and the steering files,
//! a request's selection and its cache identity, and the scheduler cases of
//! `tests/serving/text/text_generation_scheduler_test.cpp` that run on the
//! fake runner with its adapter capability (`AdapterRunner`).

mod fake_cache;
mod scheduler_fixture;

use std::any::Any;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gufo_core::sampling::SamplingConfig;
use gufo_core::text::lora::{
    LoraNumerics, TextAdapterKind, TextLoraFile, TextLoraHandle, TextLoraOptions, TextLoraScale,
    TextLoraTerm, plan_tags,
};
use gufo_core::text::{
    CancellationCheck, ContinuationInputPrefix, PromptContext, Result, TextSchedulingProfile, Token,
};
use gufo_serve::logging;
use gufo_serve::scheduler::{RequestMetadata, SchedulerRequest, TextSchedulerPolicy};
use gufo_serve::text_lora::{LoraSnapshot, RequestLora, ResolvedLora, TextLoraRegistry};
use sha2::{Digest, Sha256};

use scheduler_fixture::*;

fn lora_file(path: &str, scale: f32) -> TextLoraFile {
    TextLoraFile { path: path.into(), scale, kind: TextAdapterKind::Lora }
}

fn options(files: &[(&str, f32)]) -> TextLoraOptions {
    TextLoraOptions {
        files: files.iter().map(|&(path, scale)| lora_file(path, scale)).collect(),
        init_without_apply: false,
    }
}

fn scale(id: usize, scale: f32) -> TextLoraScale {
    TextLoraScale { id, scale }
}

/// The fake runner with its adapter capability.
fn adapter_config() -> Config {
    Config { text_lora: true, ..Config::default() }
}

fn adapter_runner() -> FakeRunner {
    FakeRunner::new(FakeControl::new(adapter_config()))
}

/// Registers `files` on the scheduler's runner.
fn register(scheduler: &Scheduler, files: &[(&str, f32)]) -> TextLoraRegistry {
    TextLoraRegistry::new(scheduler.runner().as_ref(), &options(files)).expect("registry")
}

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error.message().to_owned(),
    }
}

fn admit(registry: &TextLoraRegistry, scales: &[TextLoraScale]) -> LoraSnapshot {
    registry.admit(scales).expect("admit")
}

fn metadata(lora: LoraSnapshot) -> RequestMetadata<FakePromptContext> {
    RequestMetadata { lora, ..RequestMetadata::default() }
}

/// A greedy request running `lora`, optionally with a cancellation check.
fn submit_lora(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
    lora: LoraSnapshot,
    is_cancelled: Option<CancellationCheck>,
) -> SchedulerRequest {
    scheduler
        .submit(
            prompt.to_vec(),
            max_tokens,
            &SamplingConfig::with_temperature(0.0),
            is_cancelled,
            false,
            metadata(lora),
        )
        .expect("submit")
}

/// The cache input identity `RequestLora` hashes for `original` under
/// `tag`.
fn lora_identity(tag: &str, original: &[u8], identity: &[u8]) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(tag.as_bytes());
    hasher.update((original.len() as u64).to_le_bytes());
    hasher.update(original);
    hasher.update(identity);
    hasher.finalize().to_vec()
}

/// Files register in argument order under consecutive IDs with their
/// default scales; `--lora-init-without-apply` starts every default at zero.
#[test]
fn files_register_in_order_with_their_defaults() {
    let runner = adapter_runner();
    let registry =
        TextLoraRegistry::new(&runner, &options(&[("b", 0.5), ("a", 1.0)])).expect("registry");
    assert_eq!(registry.len(), 2);
    let list = registry.list();
    assert_eq!(
        list.iter().map(|entry| (entry.id, entry.path.as_str(), entry.scale)).collect::<Vec<_>>(),
        [(0, "b", 0.5), (1, "a", 1.0)],
        "entries list in argument order"
    );
    assert!(
        list.iter()
            .all(|entry| entry.prompt_prefix == "prefix" && entry.kind == TextAdapterKind::Lora)
            && list[1].task_name == "a",
        "an entry lists its registration"
    );
    let defaults = admit(&registry, &[]).expect("defaults");
    assert_eq!(defaults.scales, [scale(0, 0.5), scale(1, 1.0)]);
    let terms = defaults.terms.as_ref().expect("terms");
    // Scale times alpha 4 over ranks 2, 4 and 16.
    assert_eq!(terms[0].multipliers, [1.0, 0.5, 0.125]);
    assert_eq!(terms[1].multipliers, [2.0, 1.0, 0.25]);
    let mut identity = "b".repeat(64).into_bytes();
    identity.extend(0.5f32.to_bits().to_le_bytes());
    identity.extend("a".repeat(64).bytes());
    identity.extend(1.0f32.to_bits().to_le_bytes());
    assert_eq!(defaults.identity, identity, "fingerprints and scale bits name the selection");

    let mut unapplied = options(&[("a", 1.0), ("b", 2.0)]);
    unapplied.init_without_apply = true;
    let registry = TextLoraRegistry::new(&runner, &unapplied).expect("registry");
    assert!(registry.list().iter().all(|entry| entry.scale == 0.0), "zero initial defaults");
    let stock = admit(&registry, &[]).expect("snapshot");
    assert!(stock.terms.is_none() && stock.scales.is_empty() && stock.identity.is_empty());
    assert!(!RequestLora::new(Some(stock), None::<&FakePromptContext>).active());

    let empty = TextLoraRegistry::new(&runner, &TextLoraOptions::default()).expect("empty");
    assert!(empty.is_empty() && admit(&empty, &[]).is_none(), "no files: every request is stock");
    assert_eq!(
        message(empty.admit(&[scale(0, 1.0)])),
        "lora entry 0: list exceeds registered adapter count"
    );
}

/// A request's own list replaces the defaults: IDs order the selection and
/// zero scales drop out. `POST /lora-adapters` replaces every default, and
/// an invalid list changes nothing.
#[test]
fn admit_orders_the_selection_and_replace_sets_every_default() {
    let runner = adapter_runner();
    let registry =
        TextLoraRegistry::new(&runner, &options(&[("a", 1.0), ("b", 0.0)])).expect("registry");
    let selected = admit(&registry, &[scale(1, -0.5), scale(0, 2.0)]).expect("selection");
    assert_eq!(selected.scales, [scale(0, 2.0), scale(1, -0.5)]);
    let terms = selected.terms.as_ref().expect("terms");
    assert_eq!(terms[0].multipliers, [4.0, 2.0, 0.5], "ordered per-rank multipliers");
    assert_eq!(terms[1].multipliers, [-1.0, -0.5, -0.125]);
    assert!(
        admit(&registry, &[scale(0, -0.0)]).expect("snapshot").terms.is_none(),
        "a zero scale selects stock"
    );
    // Scale times alpha overflows float32, but every final multiplier fits.
    assert!(registry.admit(&[scale(0, 1e38)]).is_ok());

    let scales = |registry: &TextLoraRegistry| {
        registry.list().iter().map(|entry| entry.scale).collect::<Vec<_>>()
    };
    registry.replace(&[scale(1, 0.25)]).expect("replace");
    assert_eq!(scales(&registry), [0.0, 0.25], "omitted IDs get zero");
    assert_eq!(admit(&registry, &[]).expect("defaults").scales, [scale(1, 0.25)]);
    assert_eq!(
        message(registry.replace(&[scale(0, 1.0), scale(2, 1.0)])),
        "lora entry 1: unknown id"
    );
    assert_eq!(scales(&registry), [0.0, 0.25], "an invalid list changes nothing");
    registry.replace(&[]).expect("replace");
    assert_eq!(scales(&registry), [0.0, 0.0]);
    assert!(admit(&registry, &[]).expect("defaults").terms.is_none());
}

/// Every refusal names the entry of the request's list, also after the
/// selection was reordered by ID.
#[test]
fn invalid_lists_name_their_entry() {
    let runner = adapter_runner();
    let registry =
        TextLoraRegistry::new(&runner, &options(&[("a", 1.0), ("b", 0.0)])).expect("registry");
    for (list, expected) in [
        (vec![scale(2, 1.0)], "lora entry 0: unknown id"),
        (vec![scale(0, 1.0), scale(0, 0.0)], "lora entry 1: duplicate id"),
        (vec![scale(0, f32::NAN)], "lora entry 0: scale must be finite"),
        (vec![scale(1, 1.0), scale(0, f32::INFINITY)], "lora entry 1: scale must be finite"),
        (
            vec![scale(0, 1.0), scale(1, 1.0), scale(0, 1.0)],
            "lora entry 2: list exceeds registered adapter count",
        ),
        (
            vec![scale(1, 1.0), scale(0, 2e38)],
            "lora entry 1 (id 0): effective multiplier exceeds float32 range",
        ),
        (
            vec![scale(0, 1e-45)],
            "lora entry 0 (id 0): effective multiplier rounds to zero in float32",
        ),
    ] {
        assert_eq!(message(registry.admit(&list)), expected);
        assert_eq!(message(registry.replace(&list)), expected);
    }
    // A default whose multiplier overflows fails the registry.
    assert_eq!(
        message(TextLoraRegistry::new(&runner, &options(&[("a", 1.0), ("b", f32::MAX)]))),
        "lora entry 1 (id 1): effective multiplier exceeds float32 range"
    );
}

/// The registry accepts the largest rank the device kernels take and
/// refuses one above it (`TestLoraRankBound`, Gufo #1968); a file the
/// runner cannot read fails with the runner's error.
#[test]
fn ranks_are_bounded_at_512() {
    let runner = adapter_runner();
    assert!(TextLoraRegistry::new(&runner, &options(&[("max", 1.0)])).is_ok());
    assert_eq!(
        message(TextLoraRegistry::new(&runner, &options(&[("over", 1.0)]))),
        "over: invalid text LoRA registration"
    );
    assert_eq!(
        message(TextLoraRegistry::new(&runner, &options(&[("a", 1.0), ("missing", 1.0)]))),
        "unrecognized fake adapter"
    );
}

/// A runner without the capability refuses the first file by its kind.
#[test]
fn a_runner_without_adapters_refuses_files() {
    let plain = FakeRunner::new(FakeControl::new(Config::default()));
    assert_eq!(
        message(TextLoraRegistry::new(&plain, &options(&[("a", 1.0), ("b", 1.0)]))),
        "a: runner does not support text LoRA"
    );
    let steering = TextLoraOptions {
        files: vec![
            TextLoraFile { path: "s".into(), scale: 1.0, kind: TextAdapterKind::SteeringAddition },
            lora_file("a", 1.0),
        ],
        init_without_apply: false,
    };
    assert_eq!(
        message(TextLoraRegistry::new(&plain, &steering)),
        "s: runner does not support steering vectors"
    );
    assert!(TextLoraRegistry::new(&plain, &TextLoraOptions::default()).is_ok_and(|r| r.is_empty()));
}

/// Steering vectors register beside LoRA files in one ID sequence; their
/// terms carry the scale alone and get their own cache identity
/// (`TestSteeringSharesLoraSelection`, Gufo #1978).
#[test]
fn steering_shares_the_lora_selection() {
    let control = FakeControl::new(adapter_config());
    let scheduler = scheduler(&control, 2);
    let steering = |path: &str, scale, kind| TextLoraFile { path: path.into(), scale, kind };
    let files = TextLoraOptions {
        files: vec![lora_file("a", 1.0), steering("s", 2.0, TextAdapterKind::SteeringAblation)],
        init_without_apply: false,
    };
    let (registry, log) =
        logging::capture(|| TextLoraRegistry::new(scheduler.runner().as_ref(), &files));
    let registry = registry.expect("registry");
    assert!(
        log.contains("event=adapter_warning path=s detail=fake hint"),
        "a registration's findings are logged: {log}"
    );
    let list = registry.list();
    assert!(
        list.len() == 2
            && list[0].kind == TextAdapterKind::Lora
            && list[1].kind == TextAdapterKind::SteeringAblation
            && list[1].scale == 2.0,
        "steering entries list in argument order with their kind"
    );
    let steered = admit(&registry, &[scale(1, 0.5)]).expect("steered");
    let adapted = admit(&registry, &[scale(0, 0.5)]).expect("adapted");
    let terms = steered.terms.as_ref().expect("terms");
    assert!(
        terms.len() == 1 && terms[0].multipliers.is_empty() && terms[0].scale == 0.5,
        "a steering term carries its scale and no multipliers"
    );
    assert_ne!(steered.identity, adapted.identity, "steering and LoRA own distinct identities");
    let check = |selection: &Arc<ResolvedLora>, cache: &str, snapshot: &str| {
        let request = RequestLora::new(Some(selection.clone()), None::<&FakePromptContext>);
        assert_eq!(request.selection(), lora_identity(cache, &[], &selection.identity));
        assert_eq!(
            plan_tags(selection.terms.as_ref().expect("terms")).snapshot,
            snapshot,
            "only selections with pairs use the factor numerics"
        );
        request.selection().to_vec()
    };
    check(&steered, "gufo-text-lora-fp32-v1", "");
    let (cache, snapshot) = ("gufo-text-lora-f16-v1", "gufo-device-lora-f16-v1");
    check(&adapted, cache, snapshot);
    let mixed = |pair: f32, steer: f32| {
        check(
            &admit(&registry, &[scale(0, pair), scale(1, steer)]).expect("mixed"),
            cache,
            snapshot,
        )
    };
    let both = mixed(1.0, 1.0);
    assert!(
        both != mixed(0.5, 1.0) && both != mixed(1.0, 0.5),
        "the mixed cache identity tracks both coefficients"
    );
    assert!(
        admit(&registry, &[scale(1, 0.0)]).expect("snapshot").terms.is_none(),
        "a zero steering scale selects stock"
    );
    let result = wait(&mut submit_lora(&scheduler, &[1], 4, Some(steered), None));
    assert_eq!(result.completion_tokens, 4, "a steered request completes");
    assert_eq!(result.tokens[0], 150, "the steering term's delta reaches the state");
    // The fake accepts these paths; only the registry's own checks refuse
    // them.
    for path in ["wrong-kind", "with-ranks"] {
        let files = TextLoraOptions {
            files: vec![steering(path, 1.0, TextAdapterKind::SteeringAddition)],
            init_without_apply: false,
        };
        assert_eq!(
            message(TextLoraRegistry::new(scheduler.runner().as_ref(), &files)),
            format!("{path}: invalid steering vector registration"),
            "a steering registration of another kind or with ranks is rejected"
        );
    }
}

/// Each registered adapter logs one line naming what the server loaded; a
/// server without adapters logs none (`TestRegistrationLog`, Gufo #2182).
#[test]
fn registered_adapters_are_logged() {
    let runner = adapter_runner();
    // Registration lines, plus whether the registry refused the options.
    let logged = |options: &TextLoraOptions| {
        let (registry, log) = logging::capture_at(logging::LogLevel::Info, || {
            TextLoraRegistry::new(&runner, options)
        });
        let lines = log
            .lines()
            .filter(|line| line.contains("event=adapter_registered"))
            .map(|line| line[line.find("[lora] ").expect("component")..].to_owned())
            .collect::<Vec<_>>();
        (lines, registry.is_err())
    };
    assert_eq!(logged(&TextLoraOptions::default()), (vec![], false), "no adapters log none");
    let file = |path: &str, scale, kind| TextLoraFile { path: path.into(), scale, kind };
    let files = TextLoraOptions {
        files: vec![
            lora_file("a", 1.0),
            lora_file("b", 0.5),
            file("s", 2.0, TextAdapterKind::SteeringAblation),
            file("s", 1.0, TextAdapterKind::SteeringAddition),
        ],
        init_without_apply: false,
    };
    let (a, b, c) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
    assert_eq!(
        logged(&files).0,
        [
            format!(
                "[lora] event=adapter_registered id=0 path=a kind=lora fingerprint={a} \
                 ranks=2-16 alpha=4 scale=1 task=a"
            ),
            format!(
                "[lora] event=adapter_registered id=1 path=b kind=lora fingerprint={b} \
                 ranks=2-16 alpha=4 scale=0.5 task=b"
            ),
            format!(
                "[lora] event=adapter_registered id=2 path=s kind=steering steering=ablation \
                 fingerprint={c} ranks= alpha=0 scale=2 task="
            ),
            format!(
                "[lora] event=adapter_registered id=3 path=s kind=steering steering=addition \
                 fingerprint={c} ranks= alpha=0 scale=1 task="
            ),
        ],
        "each adapter logs its id, path, kind, fingerprint, ranks, alpha, initial scale and task"
    );
    assert_eq!(
        logged(&options(&[("a", 1.0), ("b", f32::INFINITY)])),
        (vec![], true),
        "a refused initial scale logs no adapter as registered"
    );
    let mut unapplied = options(&[("a", 1.0)]);
    unapplied.init_without_apply = true;
    let (lines, _) = logged(&unapplied);
    assert!(
        lines.len() == 1 && lines[0].contains(" scale=0 task=a"),
        "--lora-init-without-apply logs the initial scale of zero: {lines:?}"
    );
}

struct Handle(LoraNumerics);

impl TextLoraHandle for Handle {
    fn numerics(&self) -> LoraNumerics {
        self.0
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A request's cache inputs hash the model context's identities and the
/// selection under the tag of its widest numerics (Gufo #1958, #1962,
/// #1964); a stock request has none.
#[test]
fn a_selection_names_its_inputs_by_its_numerics() {
    let context = FakePromptContext {
        identity: vec![7, 7],
        prefixes: vec![ContinuationInputPrefix { token_count: 3, identity: vec![5] }],
        ..FakePromptContext::default()
    };
    for stock in [None, Some(Arc::new(ResolvedLora::default()))] {
        let request = RequestLora::new(stock, Some(&context));
        assert!(
            !request.active() && request.inputs().is_none() && request.selection().is_empty(),
            "stock has no inputs of its own"
        );
    }
    for (numerics, tag) in [
        (LoraNumerics::Factors, "gufo-text-lora-f16-v1"),
        (LoraNumerics::DenseTile, "gufo-text-lora-f16-v2"),
        (LoraNumerics::IndexedTile, "gufo-text-lora-f16-v3"),
    ] {
        let term = |numerics| TextLoraTerm {
            handle: Arc::new(Handle(numerics)),
            scale: 1.0,
            multipliers: vec![1.0],
        };
        let selection = Arc::new(ResolvedLora {
            scales: vec![scale(0, 1.0), scale(1, 1.0)],
            terms: Some(Arc::new(vec![term(LoraNumerics::Factors), term(numerics)])),
            identity: b"selection".to_vec(),
        });
        let request = RequestLora::new(Some(selection), Some(&context));
        let hash = |original: &[u8]| lora_identity(tag, original, b"selection");
        assert!(request.active());
        assert_eq!(request.selection(), hash(&[]), "{numerics:?}");
        let inputs = request.inputs().expect("inputs");
        assert_eq!(inputs.selection(), hash(&[]));
        assert_eq!(inputs.cache_identity(), hash(&[7, 7]));
        let prefixes = inputs.cache_prefixes();
        assert!(prefixes.len() == 1 && prefixes[0].token_count == 3);
        assert_eq!(prefixes[0].identity, hash(&[5]));
        let alone = RequestLora::new(
            Some(Arc::new(ResolvedLora {
                scales: vec![scale(0, 1.0)],
                terms: Some(Arc::new(vec![term(numerics)])),
                identity: b"selection".to_vec(),
            })),
            None::<&FakePromptContext>,
        );
        assert_eq!(
            alone.inputs().expect("inputs").cache_identity(),
            hash(&[]),
            "without a context the prompt's identity is the selection's"
        );
    }
}

/// Requests share a pass with the same snapshot or the same scales; stock
/// shares only with stock (`Compatible`).
#[test]
fn compatible_selections_have_the_same_scales() {
    let runner = adapter_runner();
    let registry =
        TextLoraRegistry::new(&runner, &options(&[("a", 1.0), ("b", 0.0)])).expect("registry");
    let request = |lora: LoraSnapshot| RequestLora::new(lora, None::<&FakePromptContext>);
    let a = request(admit(&registry, &[scale(0, 1.0)]));
    let same = request(admit(&registry, &[scale(0, 1.0), scale(1, 0.0)]));
    let b = request(admit(&registry, &[scale(1, 1.0)]));
    let defaults = request(admit(&registry, &[]));
    let stock = RequestLora::default();
    assert!(a.compatible(&same) && a.compatible(&defaults), "equal scales share a pass");
    assert!(!a.compatible(&b) && !b.compatible(&a), "other scales do not");
    assert!(stock.compatible(&RequestLora::default()) && !stock.compatible(&a));
    let unapplied = request(admit(&registry, &[scale(0, 0.0)]));
    assert!(
        !unapplied.active() && unapplied.compatible(&request(admit(&registry, &[scale(1, 0.0)])))
    );
}

/// After the arrival round settles, only ordinary decode remains: every
/// six-turn window steps all six live rows of two selections until one
/// finishes (`TestOrdinaryAdapterTurnsOnRunner`).
#[test]
fn ordinary_rounds_step_every_live_row() {
    let control = FakeControl::with_gate(
        Config { supports_batched_advance: true, max_batch_width: 2, ..adapter_config() },
        |gate| gate.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 6);
    let registry = register(&scheduler, &[("a", 1.0), ("b", 0.0)]);
    let mut requests = Vec::new();
    for label in 1..=6 {
        let lora = admit(&registry, &[scale((label as usize - 1) % 2, 1.0)]);
        requests.push(submit_lora(&scheduler, &[label], 40, lora, None));
        if label == 1 {
            control.wait_for_prefill(1);
        }
    }
    control.release_prefill();
    for request in &mut requests {
        assert_eq!(wait(request).completion_tokens, 40, "all six decoders complete");
    }
    let mut started = BTreeSet::new();
    let mut advances = [0usize; 7];
    let mut turns = Vec::new();
    for event in control.events().iter().filter(|e| e.kind == EventKind::Advance) {
        if started.len() == 6 {
            turns.push(event.label);
        }
        started.insert(event.label);
        advances[event.label as usize] += 1;
        if advances[event.label as usize] == 40 {
            break;
        }
    }
    assert!(turns.len() >= 18, "six survivors run for several ordinary rounds");
    for window in turns[6..].windows(6) {
        assert_eq!(
            window.iter().collect::<BTreeSet<_>>().len(),
            6,
            "each ordinary round steps six distinct live rows: {turns:?}"
        );
    }
    assert_eq!(control.mixed_batches.load(Ordering::Relaxed), 0, "mixed selections in a batch");
}

/// Rows of one selection decode together; rows of two never share a batch.
#[test]
fn mixed_selections_never_share_a_batch() {
    let control = FakeControl::with_gate(
        Config { supports_batched_advance: true, ..adapter_config() },
        |gate| gate.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 4);
    let registry = register(&scheduler, &[("a", 1.0), ("b", 0.0)]);
    let mut requests = Vec::new();
    for label in 1..=4 {
        let lora = admit(&registry, &[scale((label as usize - 1) % 2, 1.0)]);
        requests.push(submit_lora(&scheduler, &[label], 6, lora, None));
        if label == 1 {
            control.wait_for_prefill(1);
        }
    }
    control.release_prefill();
    for (index, request) in requests.iter_mut().enumerate() {
        let label = index as Token + 1;
        let delta = if label % 2 == 1 { 20 } else { 40 };
        assert_eq!(
            wait(request).tokens,
            (0..6).map(|i| label * 100 + delta + i).collect::<Vec<_>>(),
            "each request samples under its own selection"
        );
    }
    let batches = control.advance_batches();
    assert!(batches.iter().any(|batch| batch.len() == 2), "compatible rows decode together");
    assert!(
        batches.iter().all(|batch| batch.iter().all(|label| label % 2 == batch[0] % 2)),
        "a batch runs one selection: {batches:?}"
    );
    assert_eq!(control.mixed_batches.load(Ordering::Relaxed), 0);
}

/// A caller without an adapter snapshot runs stock on a session an adapted
/// request used before (`TestRequestWithoutSnapshotClearsSelection`).
#[test]
fn a_request_without_a_snapshot_clears_the_selection() {
    let control = FakeControl::new(adapter_config());
    let scheduler = scheduler(&control, 1);
    let registry = register(&scheduler, &[("a", 1.0)]);
    let adapted = wait(&mut submit_lora(&scheduler, &[1], 1, admit(&registry, &[]), None));
    assert_eq!(adapted.tokens, [120], "the adapted request samples 120");
    let stock = wait(&mut submit(&scheduler, &[2], 1));
    assert_eq!(stock.tokens, expected_tokens(2, 1), "a request without a snapshot runs stock");
    let installs = control.lora_installs.lock().expect("installs").clone();
    assert!(
        installs.contains(&20) && installs.last() == Some(&0),
        "stock is installed over the earlier selection: {installs:?}"
    );
}

/// A changed selection on a reused state is installed and invalidates the
/// continuation, so the prompt replays.
#[test]
fn a_changed_selection_replays_the_prompt() {
    let control = FakeControl::new(Config { snapshots: true, ..adapter_config() });
    let scheduler = scheduler(&control, 1);
    let registry = register(&scheduler, &[("a", 1.0)]);
    let first = wait(&mut submit_lora(&scheduler, &[1, 10, 11], 1, admit(&registry, &[]), None));
    assert_eq!(first.tokens, [120]);
    let half = admit(&registry, &[scale(0, 0.5)]);
    let second = wait(&mut submit_lora(&scheduler, &[1, 10, 11], 1, half, None));
    assert_eq!(second.tokens, [110], "the new selection reaches the reused state");
    assert!(
        second.cached_prompt_tokens == 0 && second.prefill_tokens == 3,
        "another selection's state is no prefix (cached {}, prefilled {})",
        second.cached_prompt_tokens,
        second.prefill_tokens
    );
    assert_eq!(control.lora_installs.lock().expect("installs").last(), Some(&10));
}

/// Idle registrations keep the stock path: the same batches, cancellation
/// polls and batch preparations as without them
/// (`TestStockSchedulerWithIdleRegistration`).
#[test]
fn idle_registrations_keep_the_stock_path() {
    let run = |registered: bool| {
        let control = FakeControl::with_gate(
            Config { multi_token_decode: true, supports_batched_advance: true, ..adapter_config() },
            |gate| gate.block_prefill_label = Some(1),
        );
        let scheduler = scheduler(&control, 3);
        let files: &[(&str, f32)] = if registered { &[("a", 0.0)] } else { &[] };
        let registry = register(&scheduler, files);
        let polls: Arc<[AtomicUsize; 3]> = Arc::default();
        let submit = |label: Token| {
            let polls = polls.clone();
            let check: CancellationCheck = Arc::new(move || {
                polls[label as usize - 1].fetch_add(1, Ordering::Relaxed);
                false
            });
            submit_lora(&scheduler, &[label], 8, admit(&registry, &[]), Some(check))
        };
        let mut first = submit(1);
        control.wait_for_prefill(1);
        let mut second = submit(2);
        let mut third = submit(3);
        control.release_prefill();
        for request in [&mut first, &mut second, &mut third] {
            assert_eq!(wait(request).completion_tokens, 8, "stock traffic completes");
        }
        let batches = control.advance_batches();
        let preparations = control.batch_preparations.load(Ordering::Relaxed);
        assert!(
            !batches.is_empty() && preparations != 0 && polls[0].load(Ordering::Relaxed) != 0,
            "stock workload exercises all observations"
        );
        // How often the first request polls while its prefill is held
        // depends on timing; the requests admitted behind it poll
        // deterministically.
        (batches, polls[1].load(Ordering::Relaxed), polls[2].load(Ordering::Relaxed), preparations)
    };
    assert_eq!(
        run(false),
        run(true),
        "idle registrations preserve batches, cancellation polls and batch preparation"
    );
}

/// An arrival parks behind a prefilling leader only when both run the same
/// selection: a stock arrival whose own inputs carry the adapted leader's
/// input bytes prefills without waiting
/// (`TestSharedPrefixWaitKeepsSelectionsApart`).
#[test]
fn shared_prefix_waits_keep_selections_apart() {
    let run = |same_selection: bool| {
        let base = shared_prefix_control(true).config.clone();
        let control = FakeControl::with_gate(
            Config { accepts_prompt_context: true, text_lora: true, ..base },
            |gate| gate.block_prefill_label = Some(1),
        );
        let scheduler = scheduler(&control, 4);
        let registry = register(&scheduler, &[("a", 1.0)]);
        let prompt = shared_prompt(1200, 7000, 100);
        let leader_lora = admit(&registry, &[]);
        let leader_inputs = RequestLora::new(leader_lora.clone(), None::<&FakePromptContext>);
        let mut leader = submit_lora(&scheduler, &prompt, 2, leader_lora, None);
        control.wait_for_prefill(1);
        let follower_metadata = if same_selection {
            metadata(admit(&registry, &[]))
        } else {
            RequestMetadata {
                prompt_context: Some(Arc::new(FakePromptContext {
                    identity: leader_inputs.inputs().expect("inputs").cache_identity().to_vec(),
                    ..FakePromptContext::default()
                })),
                ..RequestMetadata::default()
            }
        };
        let mut follower = scheduler
            .submit(
                prompt.clone(),
                2,
                &SamplingConfig::with_temperature(0.0),
                None,
                false,
                follower_metadata,
            )
            .expect("submit");
        control.release_prefill();
        assert_eq!(wait(&mut leader).prefill_tokens, 1300, "the leader prefills");
        wait(&mut follower)
    };
    let same = run(true);
    assert!(
        same.cached_prompt_tokens == 1299
            && same.prefill_tokens == 1
            && same.shared_prefix_wait_ms > 0.0,
        "a same-selection arrival restores the leader's checkpoint (cached {}, prefilled {})",
        same.cached_prompt_tokens,
        same.prefill_tokens
    );
    let stock = run(false);
    assert!(
        stock.cached_prompt_tokens == 0
            && stock.prefill_tokens == 1300
            && stock.shared_prefix_wait_ms == 0.0,
        "a stock arrival does not wait for an adapted leader (cached {}, prefilled {})",
        stock.cached_prompt_tokens,
        stock.prefill_tokens
    );
}

/// Compatible prompts prepare a batch without delaying the due decoder of
/// another selection (`TestIncompatibleFormationDoesNotDelayDecoder`).
#[test]
fn incompatible_formation_does_not_delay_a_decoder() {
    let control = FakeControl::with_gate(
        Config { multi_token_decode: true, supports_batched_advance: true, ..adapter_config() },
        |gate| gate.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 3);
    let registry = register(&scheduler, &[("a", 1.0), ("b", 0.0)]);
    let submit = |label: Token, id| {
        submit_lora(&scheduler, &[label], 5, admit(&registry, &[scale(id, 1.0)]), None)
    };
    let mut b = submit(1, 1);
    control.wait_for_prefill(1);
    let mut a1 = submit(2, 0);
    let mut a2 = submit(3, 0);
    control.release_prefill();
    for request in [&mut b, &mut a1, &mut a2] {
        assert_eq!(wait(request).completion_tokens, 5, "competing requests complete");
    }
    let events = control.events();
    assert!(
        control.batch_preparations.load(Ordering::Relaxed) != 0
            && event_index(&events, EventKind::Advance, 1, 0)
                < event_index(&events, EventKind::Prefill, 2, 0),
        "compatible prefills can prepare without delaying an incompatible due row"
    );
    assert_eq!(control.mixed_batches.load(Ordering::Relaxed), 0);
}

/// Singletons of two selections keep their serial speculative plan
/// (`TestIncompatibleSingletonsKeepSpeculation`).
#[test]
fn incompatible_singletons_keep_speculation() {
    let control = FakeControl::with_gate(
        Config {
            multi_token_decode: true,
            batched_multi_token_decode: true,
            supports_batched_advance: true,
            ..adapter_config()
        },
        |gate| gate.block_advance_label = Some(1),
    );
    let scheduler = scheduler(&control, 2);
    let registry = register(&scheduler, &[("a", 1.0), ("b", 0.0)]);
    let mut first = submit_lora(&scheduler, &[1], 12, admit(&registry, &[]), None);
    control.wait_for_advance(1);
    let mut second = submit_lora(&scheduler, &[2], 12, admit(&registry, &[scale(1, 1.0)]), None);
    control.release_advance();
    assert!(
        wait(&mut first).draft_rounds > 0
            && wait(&mut second).draft_rounds > 0
            && control.batch_preparations.load(Ordering::Relaxed) == 0,
        "incompatible singletons retain their serial speculative plan"
    );
    assert_eq!(control.mixed_batches.load(Ordering::Relaxed), 0);
}

/// The decoders of each selection advance once in every yield round of a
/// layered pass, a cancelled unserved row retires, and the prompt keeps its
/// own selection (`TestAdapterYieldRound`).
#[test]
fn yield_rounds_step_each_surviving_decoder_once() {
    let cancel_fourth = Arc::new(AtomicBool::new(false));
    let before_yield = {
        let cancel = cancel_fourth.clone();
        Arc::new(move || cancel.store(true, Ordering::Relaxed)) as Arc<dyn Fn() + Send + Sync>
    };
    let control = FakeControl::with_gate(
        Config {
            scheduling: Some(TextSchedulingProfile {
                pass_tokens: 8,
                max_layer_groups: 3,
                max_yield_decode_width: 2,
            }),
            supports_batched_advance: true,
            before_yield: Some(before_yield),
            ..adapter_config()
        },
        |gate| gate.block_advance_label = Some(1),
    );
    let scheduler = make_scheduler(&control, 6, 2, TextSchedulerPolicy::default());
    let registry = register(&scheduler, &[("a", 1.0), ("b", 0.0)]);
    let submit = |label: Token, b: bool, check: Option<CancellationCheck>| {
        let lora = admit(&registry, &[scale(usize::from(b), 1.0)]);
        submit_lora(&scheduler, &[label], 30, lora, check)
    };
    let mut first = submit(1, false, None);
    control.wait_for_advance(1);
    let mut second = submit(2, true, None);
    let mut third = submit(3, false, None);
    let cancelled = cancel_fourth.clone();
    let mut fourth = submit(4, true, Some(Arc::new(move || cancelled.load(Ordering::Relaxed))));
    let mut fifth = submit(5, false, None);
    let mut prompt =
        submit_lora(&scheduler, &[6, 10, 11, 12, 13, 14, 15], 2, admit(&registry, &[]), None);
    control.release_advance();
    assert_eq!(wait(&mut prompt).tokens[0], 620, "prefill selection survives yielded decode");
    for request in [&mut first, &mut second, &mut third, &mut fifth] {
        assert!(!wait(request).cancelled, "eligible decoder completes");
    }
    assert!(wait(&mut fourth).cancelled, "cancelled unserved row retires");
    let rounds = advances_per_yield(&control.events(), 6);
    assert_eq!(rounds.len(), 2, "two yield rounds");
    for mut turn in rounds {
        turn.sort_unstable();
        assert_eq!(turn, [1, 2, 3, 5], "each surviving decoder advances exactly once");
    }
    assert_eq!(control.mixed_batches.load(Ordering::Relaxed), 0);
}

/// Grouped batch formation tests the prompt the policy prefills next, not
/// the queue front: on a multi-token runner, a short prompt of the due
/// decoder's selection prefills before that decoder's first step, ahead of
/// an older long prompt of another one, and joins its first batch
/// (`TestGroupedBatchFormsAroundNextPrefill`).
#[test]
fn grouped_batches_form_around_the_next_prefill() {
    let control = FakeControl::with_gate(
        Config {
            multi_token_decode: true,
            supports_batched_advance: true,
            max_batch_width: 2,
            ..adapter_config()
        },
        |gate| gate.block_prefill_label = Some(1),
    );
    let scheduler = make_scheduler(&control, 3, 2, TextSchedulerPolicy::default());
    let registry = register(&scheduler, &[("a", 1.0), ("b", 0.0)]);
    let submit = |prompt: &[Token], b: bool| {
        submit_lora(&scheduler, prompt, 2, admit(&registry, &[scale(usize::from(b), 1.0)]), None)
    };
    let mut decoder = submit(&[1], false);
    control.wait_for_prefill(1);
    let mut other = submit(&[2, 10, 11, 12, 13, 14, 15], true);
    let mut joiner = submit(&[3], false);
    control.release_prefill();
    for request in [&mut decoder, &mut other, &mut joiner] {
        assert_eq!(wait(request).completion_tokens, 2, "every request completes");
    }
    let events = control.events();
    assert!(
        event_index(&events, EventKind::Prefill, 3, 0)
            < event_index(&events, EventKind::Advance, 1, 0),
        "the next prefill of the decoder's selection runs before its step"
    );
    let batches = control.advance_batches();
    let mut first =
        batches.first().cloned().expect("the two rows of one selection decode together");
    first.sort_unstable();
    assert_eq!(first, [1, 3], "the short prompt joins the decoder's first batch");
}

/// An adapter selection does not move prompt tokens: the replayed answer
/// continues the frontier sampled with the same selection, while stock and
/// another scale computed other states and keep the rendered tokens
/// (`TestAdapterSelectionKeepsFrontierAlignment`).
#[test]
fn a_selection_keeps_frontier_alignment_to_itself() {
    for replay_scale in [1.0, 0.5, 0.0] {
        let control = FakeControl::new(Config {
            snapshots: true,
            incremental_text_is_exact: true,
            ..adapter_config()
        });
        let scheduler = scheduler(&control, 1);
        let registry = register(&scheduler, &[("a", 1.0)]);
        let first = wait(&mut submit_lora(&scheduler, &[1, 10], 1, admit(&registry, &[]), None));
        // Scale 1 multiplies the fake adapter's 10 by alpha 4 over rank 2.
        assert_eq!(first.tokens, [120], "the adapted answer samples 120");
        let lora = admit(&registry, &[scale(0, replay_scale)]);
        // Pieces "12" and "0" replay the text of the sampled token 120.
        let replay = wait(&mut submit_lora(&scheduler, &[1, 10, 12, 0, 7], 1, lora, None));
        let aligned = replay_scale == 1.0;
        assert!(
            replay.prompt_tokens == if aligned { 4 } else { 5 }
                && (!aligned || replay.cached_prompt_tokens == 3),
            "scale {replay_scale} {} the frontier (prompt {}, cached {})",
            if aligned { "continues" } else { "keeps" },
            replay.prompt_tokens,
            replay.cached_prompt_tokens
        );
    }
}

/// An adapted conversation reserves its next turn against its own
/// selection's frontier: over half of the shared cap, the second turn
/// continues that live frontier in place, without reclaiming it and
/// restoring its snapshot (`TestAdaptedTurnContinuesItsLiveFrontier`).
#[test]
fn an_adapted_turn_continues_its_live_frontier() {
    let control = FakeControl::new(Config {
        max_context: 16384,
        shared_full_sessions: Some(1),
        snapshots: true,
        ..adapter_config()
    });
    let scheduler = scheduler(&control, 3);
    let registry = register(&scheduler, &[("a", 1.0)]);
    let mut prompt = vec![7; 10000];
    prompt[0] = 40;
    let first = wait(&mut submit_lora(&scheduler, &prompt, 1, admit(&registry, &[]), None));
    assert!(
        !first.cancelled && first.tokens.len() == 1,
        "adapted turn 1 completes at 10,001 tokens (>50% of 16-page cap)"
    );
    let frontier = prompt.len() + 1;
    prompt.push(first.tokens[0]);
    prompt.extend(500..700);
    let second = wait(&mut submit_lora(&scheduler, &prompt, 1, admit(&registry, &[]), None));
    assert!(
        !second.cancelled
            && second.tokens.len() == 1
            && second.cached_prompt_tokens == frontier
            && second.cache_restore_bytes == 0,
        "adapted turn 2 continues its live frontier (cached {}, restored {} bytes)",
        second.cached_prompt_tokens,
        second.cache_restore_bytes
    );
    drop(scheduler);
    control.accounts.lock().expect("accounts").clear();
    let ledger = gufo_mem::StateLedger::process();
    assert!(
        ledger.charged_bytes() == 0 && ledger.promise_cap() == 0,
        "ledger returns to zero after the adapted continuation test"
    );
}

/// The decoder advances inside each of `prompt`'s yields.
fn advances_per_yield(events: &[Event], prompt: Token) -> Vec<Vec<Token>> {
    let mut rounds = Vec::new();
    for (index, event) in events.iter().enumerate() {
        if event.kind != EventKind::Yield || event.label != prompt {
            continue;
        }
        rounds.push(
            events[index + 1..]
                .iter()
                .take_while(|e| e.kind != EventKind::Resume)
                .filter(|e| e.kind == EventKind::Advance)
                .map(|e| e.label)
                .collect::<Vec<_>>(),
        );
    }
    rounds
}
