//! Text adapters on Qwen4-35B-A3B (Gufo #1681, #1964, #1978, #2039, #2040,
//! #2213, #2229; the essentials of
//! `tests/families/qwen/qwen4exp/text_lora_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test text_lora
//!
//! Needs the trunk (`GUFO_QWEN4_MODEL`), the MTP sidecar
//! (`GUFO_QWEN4_MTP_MODEL`), the DFlash2 drafter and the C++ steering dumps
//! (`cpp-steering` in `GUFO_QWEN4_FIXTURES`: `record_steering_vectors`, then
//! `tests/reference/cpp_steering_dump.cpp`), and fails without them.
//! Two generated adapters cover every declared site: the dense ones at ranks
//! around the four-wide chunk, each routed expert stack at rank 5 in the
//! first layer and 1 or 2 after it, the output head included. The draft
//! heads keep their weights: the adapted target verifies their proposals.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;
#[path = "../../../runtime/lora/tests/support/dense_lora_oracle.rs"]
mod oracle;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use common::{dflash_path, mtp_path, trunk_path};
use gufo_core::gguf::Gguf;
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::TextModelRunner;
use gufo_core::text::lora::{
    TextAdapterKind, TextLoraRegistration, TextLoraSelection, TextLoraTerm, text_lora_multiplier,
};
use gufo_engine_runner::testing::check_text_lora;
use gufo_lora::device::{DeviceLoraAdapter, DeviceLoraPlan, LORA_SCRATCH_FLOATS, LowRankRegime};
use gufo_lora::fixture::{
    ControlDirection, FactorFixture, TemporaryDirectory, text_lora_metadata, write_control_vector,
    write_text_lora,
};
use gufo_lora::text_adapter::{TextLayout, TextSite};
use gufo_qwen4_35b_a3b::config::Config;
use gufo_qwen4_35b_a3b::engine::{AdvanceRequest, DecodeRequest, Model, ModelOptions, Session};
use gufo_qwen4_35b_a3b::executor::SessionMode;
use gufo_qwen4_35b_a3b::runner::RunnerOptions;
use gufo_qwen4_35b_a3b::weights::GgufFiles;
use gufo_qwen4exp::lora::{SLOTS, site_count};

/// One model load at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 2048;
/// The seeds of the ablation and addition vectors.
const ABLATION_SALT: u32 = 13;
const ADDITION_SALT: u32 = 31;
/// Teacher-forced tokens after each prefix.
const STEPS: usize = 8;
/// Greedy tokens of each speculative lane.
const DECODE: usize = 24;

const TEXTS: [(&str, usize); 2] = [
    (
        "The side path adds a low-rank update beside the projections of every layer of the \
         trunk. Each row of a batch must come out exactly as it does alone.",
        15,
    ),
    (
        "A baker weighs the water and flour separately. She folds the dough twice before \
         leaving it to rise, then divides each loaf into equal pieces.",
        11,
    ),
];

/// The trunk with its MTP sidecar, or with the DFlash2 drafter.
fn load(mtp: bool) -> Model {
    Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: CONTEXT,
            mtp_model_path: mtp.then(mtp_path),
            dflash_model_path: (!mtp).then(dflash_path),
            decode_concurrency: 3,
            ..gufo_qwen4_35b_a3b::model_options()
        },
    )
    .unwrap()
}

/// A dense adapter over `sites` (`WriteFixture`): ranks around the
/// four-wide chunk, 7 and 16 taking the F16 tile in prefill.
fn write_fixture(path: &Path, sites: &[TextSite], seed: u32) {
    let mut metadata = text_lora_metadata("qwen4exp");
    metadata.add_f32("adapter.lora.alpha", 0.0625);
    let ranks = [1u64, 3, 7, 16];
    let mut factors = Vec::new();
    let mut stacks = 0u64;
    for (i, site) in sites.iter().enumerate() {
        let (a, b) = (format!("{}.lora_a", site.name), format!("{}.lora_b", site.name));
        if site.experts > 1 {
            let rank = if stacks == 0 { 5 } else { 1 + (stacks + u64::from(seed)) % 2 };
            stacks += 1;
            factors.push(FactorFixture::new(&a, &[site.inputs, rank, site.experts]));
            factors.push(FactorFixture::new(&b, &[rank, site.outputs, site.experts]));
            continue;
        }
        let rank = ranks[(i + seed as usize) % ranks.len()];
        factors.push(FactorFixture::new(&a, &[site.inputs, rank]));
        factors.push(FactorFixture::new(&b, &[rank, site.outputs]));
    }
    write_text_lora(path, &metadata, &factors, seed);
}

/// Both fixtures, registered on `model`.
fn register(model: &mut Model, directory: &TemporaryDirectory) -> [TextLoraRegistration; 2] {
    let sites = model.lora_sites().to_vec();
    [1323, 17].map(|seed| {
        let path = directory.path().join(format!("fixture-{seed}.gguf"));
        write_fixture(&path, &sites, seed);
        let registration = model.register_lora(path.to_str().unwrap()).unwrap();
        assert_eq!(registration.kind, TextAdapterKind::Lora);
        assert_eq!(registration.ranks.len(), sites.len());
        registration
    })
}

fn term(registration: &TextLoraRegistration, scale: f32) -> TextLoraTerm {
    TextLoraTerm {
        handle: Arc::clone(&registration.handle),
        scale,
        multipliers: registration
            .ranks
            .iter()
            .map(|&rank| text_lora_multiplier(scale, registration.alpha, rank).unwrap())
            .collect(),
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn greedy() -> SamplerState {
    SamplerState::new(SamplingConfig::default(), &[]).unwrap()
}

/// The logits after `prefix` and after each of `forced` appended to it.
fn forced(model: &mut Model, s: &mut Session, prefix: &[i32], forced: &[i32]) -> Vec<Vec<u32>> {
    model.reset(s);
    model.sync(s, prefix).unwrap();
    let mut rows = vec![bits(s.logits())];
    for &token in forced {
        model.evaluate(s, token).unwrap();
        rows.push(bits(s.logits()));
    }
    rows
}

/// One teacher-forced lane of [`TEXTS`].
struct Lane {
    session: Session,
    prefix: Vec<i32>,
    forced: Vec<i32>,
}

fn lanes(model: &mut Model, mode: SessionMode) -> Vec<Lane> {
    TEXTS
        .iter()
        .map(|&(text, start)| {
            let tokens = model.tokenize(text);
            assert!(tokens.len() >= start + STEPS, "short teacher-forcing fixture");
            Lane {
                session: model.create_session(mode, CONTEXT).unwrap(),
                prefix: tokens[..start].to_vec(),
                forced: tokens[start..start + STEPS].to_vec(),
            }
        })
        .collect()
}

/// Batched evaluation gives each lane's own bits; a stock lane beside an
/// adapted one shares no pass (`CheckMixedSelections`).
fn check_evaluate_batches(model: &mut Model, selection: &Arc<TextLoraSelection>) {
    let mut lanes = lanes(model, SessionMode::Autoregressive);
    let mut alone = Vec::new();
    for lane in &mut lanes {
        model.install_lora(&mut lane.session, Some(Arc::clone(selection))).unwrap();
        alone.push(forced(model, &mut lane.session, &lane.prefix, &lane.forced));
    }
    for lane in &mut lanes {
        model.reset(&mut lane.session);
        model.sync(&mut lane.session, &lane.prefix).unwrap();
    }
    for step in 0..STEPS {
        let [a, b] = &mut lanes[..] else { unreachable!() };
        let mut requests = [
            AdvanceRequest { session: &mut a.session, token: a.forced[step] },
            AdvanceRequest { session: &mut b.session, token: b.forced[step] },
        ];
        for result in model.evaluate_batch(&mut requests) {
            result.unwrap();
        }
        for (lane, alone) in lanes.iter().zip(&alone) {
            assert!(
                bits(lane.session.logits()) == alone[step + 1],
                "batched step {step} differs from its lane alone"
            );
        }
    }
    model.install_lora(&mut lanes[1].session, None).unwrap();
    for lane in &mut lanes {
        model.reset(&mut lane.session);
        model.sync(&mut lane.session, &lane.prefix).unwrap();
    }
    let [a, b] = &mut lanes[..] else { unreachable!() };
    let mut requests = [
        AdvanceRequest { session: &mut a.session, token: a.forced[0] },
        AdvanceRequest { session: &mut b.session, token: b.forced[0] },
    ];
    let results = model.evaluate_batch(&mut requests);
    results[0].as_ref().unwrap();
    assert_eq!(
        results[1].as_ref().unwrap_err(),
        "invalid or non-independent batch request",
        "a stock lane joined an adapted pass"
    );
}

/// Greedy tokens of `lane` after its prefix, `DECODE` of them.
fn decode_alone(model: &mut Model, lane: &mut Lane) -> Vec<i32> {
    model.reset(&mut lane.session);
    model.sync(&mut lane.session, &lane.prefix).unwrap();
    let mut sampler = greedy();
    let mut tokens = Vec::new();
    while tokens.len() < DECODE {
        let step =
            model.decode_step(&mut lane.session, DECODE - tokens.len(), &mut sampler, false, 1);
        let step = step.unwrap();
        assert!(!step.tokens.is_empty(), "a decode step emitted nothing");
        tokens.extend(step.tokens);
    }
    tokens
}

/// Speculative lanes under `selection` decode alone repeatably, and
/// batched as alone: the adapted target verifies every draft. A stock lane
/// beside them is refused.
fn check_speculative(model: &mut Model, selection: &Arc<TextLoraSelection>) {
    let mut lanes = lanes(model, SessionMode::Speculative);
    let mut alone = Vec::new();
    for lane in &mut lanes {
        model.install_lora(&mut lane.session, Some(Arc::clone(selection))).unwrap();
        let tokens = decode_alone(model, lane);
        assert_eq!(decode_alone(model, lane), tokens, "adapted greedy decode not repeatable");
        alone.push(tokens);
    }
    for lane in &mut lanes {
        model.reset(&mut lane.session);
        model.sync(&mut lane.session, &lane.prefix).unwrap();
    }
    let mut samplers = [greedy(), greedy()];
    let mut batched = [Vec::new(), Vec::new()];
    while batched.iter().any(|tokens| tokens.len() < DECODE) {
        let [a, b] = &mut lanes[..] else { unreachable!() };
        let [sa, sb] = &mut samplers;
        let mut requests = [
            DecodeRequest {
                session: &mut a.session,
                max_tokens: DECODE.saturating_sub(batched[0].len()).max(1),
                sampler: sa,
                stop_at_eos: false,
            },
            DecodeRequest {
                session: &mut b.session,
                max_tokens: DECODE.saturating_sub(batched[1].len()).max(1),
                sampler: sb,
                stop_at_eos: false,
            },
        ];
        for (tokens, result) in batched.iter_mut().zip(model.decode_batch(&mut requests)) {
            tokens.extend(result.unwrap().tokens);
        }
    }
    for (batched, alone) in batched.iter().zip(&alone) {
        assert_eq!(&batched[..DECODE], &alone[..], "batched adapted decode differs from alone");
    }
    model.install_lora(&mut lanes[1].session, None).unwrap();
    for lane in &mut lanes {
        model.reset(&mut lane.session);
        model.sync(&mut lane.session, &lane.prefix).unwrap();
    }
    let [a, b] = &mut lanes[..] else { unreachable!() };
    let [sa, sb] = &mut samplers;
    let mut requests = [
        DecodeRequest { session: &mut a.session, max_tokens: 4, sampler: sa, stop_at_eos: false },
        DecodeRequest { session: &mut b.session, max_tokens: 4, sampler: sb, stop_at_eos: false },
    ];
    let results = model.decode_batch(&mut requests);
    results[0].as_ref().unwrap();
    assert_eq!(
        results[1].as_ref().unwrap_err(),
        "invalid or non-independent batch request",
        "a stock lane joined an adapted decode"
    );
}

/// A snapshot carries its selection's identity and restores only under an
/// equivalent selection (`kLoraSnapshotMagic`).
fn check_snapshots(
    model: &mut Model,
    selection: &Arc<TextLoraSelection>,
    other: &Arc<TextLoraSelection>,
) {
    let prompt = model.tokenize(TEXTS[0].0);
    let mut source = model.create_session(SessionMode::Autoregressive, CONTEXT).unwrap();
    model.install_lora(&mut source, Some(Arc::clone(selection))).unwrap();
    model.sync(&mut source, &prompt).unwrap();
    let payload = model.save_snapshot(&mut source).unwrap();
    assert_eq!(&payload[..8], b"QFNLORA1", "adapted snapshot magic");
    let mut target = model.create_session(SessionMode::Autoregressive, CONTEXT).unwrap();
    assert_eq!(
        model.restore_snapshot(&mut target, &payload).unwrap_err(),
        "session snapshot format is not supported",
        "a stock session took an adapted snapshot"
    );
    model.install_lora(&mut target, Some(Arc::clone(other))).unwrap();
    assert_eq!(
        model.restore_snapshot(&mut target, &payload).unwrap_err(),
        "snapshot requires its matching LoRA selection"
    );
    model.install_lora(&mut target, Some(Arc::clone(selection))).unwrap();
    model.restore_snapshot(&mut target, &payload).unwrap();
    assert!(bits(target.logits()) == bits(source.logits()), "restored logits differ");
    model.evaluate(&mut source, 13).unwrap();
    model.evaluate(&mut target, 13).unwrap();
    assert!(bits(target.logits()) == bits(source.logits()), "restored state differs");
}

/// An ablation vector of seeded directions on every trunk layer, registered
/// on `model` (`RegisterSteering`, Gufo #1978).
fn register_ablation(model: &mut Model, directory: &TemporaryDirectory) -> TextLoraRegistration {
    register_vector(model, directory, TextAdapterKind::SteeringAblation, ABLATION_SALT)
}

/// Writes `steering-<salt>.gguf` to `directory`: a control vector whose
/// directions on each of `layers` trunk layers of `hidden` values are
/// seeded by `salt`.
fn write_vector(directory: &Path, layers: u32, hidden: u32, salt: u32) -> PathBuf {
    let directions: Vec<_> = (0..layers)
        .map(|layer| {
            let values = (0..hidden)
                .map(|i| if (i * 7 + layer * salt).is_multiple_of(97) { 0.5 } else { 0.0 })
                .collect();
            ControlDirection::new(&format!("direction.{layer}"), values)
        })
        .collect();
    let path = directory.join(format!("steering-{salt}.gguf"));
    write_control_vector(&path, &directions, "controlvector", Some("qwen4exp"), layers);
    path
}

/// A control vector of `kind` whose directions on every trunk layer are
/// seeded by `salt`.
fn register_vector(
    model: &mut Model,
    directory: &TemporaryDirectory,
    kind: TextAdapterKind,
    salt: u32,
) -> TextLoraRegistration {
    let c = model.config().clone();
    let path = write_vector(directory.path(), c.num_layers, c.hidden_size, salt);
    let registration = model.register_steering(path.to_str().unwrap(), kind).unwrap();
    assert_eq!(registration.kind, kind);
    assert!(registration.ranks.is_empty());
    registration
}

/// Each dense site's selected pairs of `adapters` (their files and terms)
/// against the FP64 oracle (`CheckSiteOracle`): small-row and matrix
/// updates of F32 and F16 input rows, batched rows equal to rows alone. The
/// factors are read back from the files by name; only their storage types
/// come from the device.
fn check_site_oracle(model: &mut Model, adapters: &[(&Path, TextLoraTerm)]) {
    let sites: Vec<oracle::Site> = model
        .lora_sites()
        .iter()
        .filter(|site| site.layout == TextLayout::Dense)
        .map(|site| oracle::Site {
            name: site.name.clone(),
            layer: site.id / SLOTS,
            inputs: site.inputs as u32,
            outputs: site.outputs as u32,
            recurrent: false,
            down: false,
            id: site.id as usize,
        })
        .collect();
    let files: Vec<Vec<u8>> =
        adapters.iter().map(|(path, _)| std::fs::read(path).unwrap()).collect();
    let pairs: Vec<Vec<oracle::OraclePair>> =
        sites.iter().map(|site| oracle_pairs(site, adapters, &files)).collect();
    let selection = Arc::new(adapters.iter().map(|(_, term)| term.clone()).collect::<Vec<_>>());
    let mut plan = None;
    let count = site_count(model.config());
    DeviceLoraPlan::install(&mut plan, model.lora_model(), count, Some(selection)).unwrap();
    let stream = model.executor().stream();
    let mut scratch = stream.alloc::<f32>(LORA_SCRATCH_FLOATS).unwrap();
    oracle::check_sites(stream, plan.as_ref().unwrap(), &sites, &pairs, scratch.as_mut_slice());
}

/// The pairs of `adapters` (their files, read as `files`, and terms) at
/// `site` as the oracle reads them: the factors from the files by name, only
/// their storage types from the device.
fn oracle_pairs(
    site: &oracle::Site,
    adapters: &[(&Path, TextLoraTerm)],
    files: &[Vec<u8>],
) -> Vec<oracle::OraclePair> {
    adapters
        .iter()
        .zip(files)
        .map(|((_, term), bytes)| {
            let gguf = Gguf::parse(bytes).unwrap();
            let factor = |suffix: &str| {
                let tensor = gguf.tensor(&format!("{}.{suffix}", site.name)).unwrap();
                assert_eq!(tensor.bytes as u64, 4 * tensor.elements(), "F32 factor");
                let raw: Vec<f32> = bytes[tensor.offset..tensor.offset + tensor.bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect();
                (tensor.dims.clone(), oracle::original_f32(&raw))
            };
            let ((dims, a), (_, b)) = (factor("lora_a"), factor("lora_b"));
            let adapter = term.handle.as_any().downcast_ref::<DeviceLoraAdapter>().unwrap();
            let index = adapter
                .pairs()
                .iter()
                .position(|pair| pair.site as usize == site.id)
                .expect("registered pair");
            let pair = &adapter.pairs()[index];
            oracle::OraclePair {
                a,
                b,
                rank: dims[1] as usize,
                multiplier: f64::from(term.multipliers[index]),
                half_factors: pair.a.is_half() && pair.b.is_half(),
                round_a: pair.a.is_half(),
                round_b: pair.b.is_half(),
            }
        })
        .collect()
}

/// The logits after the first `n` tokens of a fixed prompt and after one
/// more token, in a new session under `selection`.
fn prompt_logits(
    model: &mut Model,
    selection: Option<&Arc<TextLoraSelection>>,
    n: usize,
) -> Vec<u32> {
    let prompt: Vec<i32> = (0..n as i32).map(|i| 100 + (i * 13) % 512).collect();
    let mut session = model.create_session(SessionMode::Autoregressive, CONTEXT).unwrap();
    model.install_lora(&mut session, selection.cloned()).unwrap();
    model.sync(&mut session, &prompt).unwrap();
    let mut logits = bits(session.logits());
    model.evaluate(&mut session, 42).unwrap();
    logits.extend(bits(session.logits()));
    logits
}

/// Rank-1 pairs with zero B at every mixer and shared-expert input site, at
/// unit scale (`CheckZeroB`): the adapted routes leave the prompt logits
/// of 40 and 1,025 rows and the next step's as stock's, bit for bit.
fn check_zero_b(model: &mut Model, directory: &TemporaryDirectory) -> Arc<TextLoraSelection> {
    let mut metadata = text_lora_metadata("qwen4exp");
    metadata.add_f32("adapter.lora.alpha", 1.0);
    let mut factors = Vec::new();
    for site in model
        .lora_sites()
        .iter()
        .filter(|site| site.layout == TextLayout::Dense && site.id % SLOTS >= 3)
    {
        factors.push(FactorFixture::new(&format!("{}.lora_a", site.name), &[site.inputs, 1]));
        factors.push(FactorFixture {
            values: vec![0.0],
            ..FactorFixture::new(&format!("{}.lora_b", site.name), &[1, site.outputs])
        });
    }
    let path = directory.path().join("fixture-zero.gguf");
    write_text_lora(&path, &metadata, &factors, 1);
    let zero = model.register_lora(path.to_str().unwrap()).unwrap();
    let zero = Arc::new(vec![term(&zero, 1.0)]);
    for n in [40, 1025] {
        let stock = prompt_logits(model, None, n);
        assert!(prompt_logits(model, Some(&zero), n) == stock, "zero B changed {n}-row logits");
    }
    zero
}

/// The output head alone (`CheckHead`, Gufo #2213): a head pair installed
/// at multiplier zero leaves the prompt and decode logits as stock's, bit
/// for bit (serving drops zero-scale terms); at scale 0.75 the decode row's
/// update holds to the FP64 oracle of the file's factors over the head's
/// actual input row; and the adapted snapshot restores only under the same
/// selection and scale.
fn check_head(model: &mut Model, directory: &TemporaryDirectory) {
    let head = model.lora_sites().last().unwrap().clone();
    assert_eq!(head.name, "output.weight", "the output head is not the last site");
    let site = oracle::Site {
        name: head.name.clone(),
        layer: head.id / SLOTS,
        inputs: head.inputs as u32,
        outputs: head.outputs as u32,
        recurrent: false,
        down: false,
        id: head.id as usize,
    };
    let path = directory.path().join("fixture-head.gguf");
    oracle::write_dense_fixture("qwen4exp", std::slice::from_ref(&site), &path, 4103, 37);
    let registration = model.register_lora(path.to_str().unwrap()).unwrap();
    let selection = Arc::new(vec![term(&registration, 0.75)]);
    let prompt = model.tokenize("Name three rivers that cross a border.");
    let mut stock = model.create_session(SessionMode::Autoregressive, CONTEXT).unwrap();
    let mut adapted = model.create_session(SessionMode::Autoregressive, CONTEXT).unwrap();
    let mut zero = term(&registration, 0.75);
    zero.scale = 0.0;
    zero.multipliers[0] = 0.0;
    model.install_lora(&mut adapted, Some(Arc::new(vec![zero]))).unwrap();
    model.sync(&mut stock, &prompt).unwrap();
    model.sync(&mut adapted, &prompt).unwrap();
    assert!(
        bits(stock.logits()) == bits(adapted.logits()),
        "zero-scale output.weight changed prefill logits"
    );
    model.evaluate(&mut stock, 42).unwrap();
    model.evaluate(&mut adapted, 42).unwrap();
    assert!(
        bits(stock.logits()) == bits(adapted.logits()),
        "zero-scale output.weight changed decode logits"
    );
    model.install_lora(&mut adapted, Some(Arc::clone(&selection))).unwrap();
    model.sync(&mut adapted, &prompt).unwrap();
    model.evaluate(&mut adapted, 42).unwrap();
    let x = model.executor().head_input().unwrap();
    let files = [std::fs::read(&path).unwrap()];
    let pairs = oracle_pairs(&site, &[(&path, selection[0].clone())], &files);
    let ratio = oracle::error_ratio(
        &site,
        &pairs,
        &x,
        stock.logits(),
        adapted.logits(),
        LowRankRegime::SmallRows,
        false,
    );
    assert!(ratio <= 1.0, "output.weight decode delta differs from FP64 (worst {ratio})");
    let payload = model.save_snapshot(&mut adapted).unwrap();
    assert!(
        model.restore_snapshot(&mut stock, &payload).is_err(),
        "stock restored head-adapted logits"
    );
    model.install_lora(&mut stock, Some(Arc::new(vec![term(&registration, 1.5)]))).unwrap();
    assert!(
        model.restore_snapshot(&mut stock, &payload).is_err(),
        "restored head-adapted logits at another scale"
    );
    model.install_lora(&mut stock, Some(Arc::clone(&selection))).unwrap();
    model.restore_snapshot(&mut stock, &payload).unwrap();
    assert!(bits(stock.logits()) == bits(adapted.logits()), "restored head-adapted logits differ");
    eprintln!(
        "output.weight decode FP64 worst={ratio} limit=1; snapshot isolated by selection and scale"
    );
}

/// Steering folded into the combines (Gufo #2070): an ablation vector alone
/// (captured decode steps) and beside the zero-B input updates of `zero`
/// (eager adapted passes with the same fused combines) give the same
/// logits at 40 and 1,025 rows and after the next step
/// (`CheckSteeredInputs`). A second term at the MoE writes (an addition at
/// coefficient 0, which steers nothing) takes Gufo's eager route instead,
/// which materializes every write, steers it on its own and combines it
/// without the deferred epilogues and residual updates: Gufo makes no
/// claim that its bits are the fused route's, so each route gives the
/// logits of the C++ engine's same route (`cpp_steering_dump.cpp` in
/// `tests/reference`, run on [`record_steering_vectors`]' vectors).
fn check_fused_steering(
    model: &mut Model,
    steering: &TextLoraRegistration,
    zero: &Arc<TextLoraSelection>,
    directory: &TemporaryDirectory,
) {
    let addition =
        register_vector(model, directory, TextAdapterKind::SteeringAddition, ADDITION_SALT);
    let dumps = steering_dumps();
    for salt in [ABLATION_SALT, ADDITION_SALT] {
        let name = format!("steering-{salt}.gguf");
        let dumped = dumps.join(&name);
        let dumped = std::fs::read(&dumped).unwrap_or_else(|e| panic!("{}: {e}", dumped.display()));
        let generated = std::fs::read(directory.path().join(&name)).unwrap();
        assert!(generated == dumped, "{name} is not the vector of the C++ dumps");
    }
    let alone = Arc::new(vec![term(steering, 1.0)]);
    let mut beside = zero.to_vec();
    beside.push(term(steering, 1.0));
    let beside = Arc::new(beside);
    let eager = Arc::new(vec![term(steering, 1.0), term(&addition, 0.0)]);
    for n in [40, 1025] {
        let fused = prompt_logits(model, Some(&alone), n);
        assert!(fused != prompt_logits(model, None, n), "steering changed no {n}-row logit");
        assert!(prompt_logits(model, Some(&beside), n) == fused, "zero B changed steered logits");
        assert!(
            fused == dumped_logits(&dumps, "fused", n),
            "fused steering differs from C++ ({n} rows)"
        );
        let eager = prompt_logits(model, Some(&eager), n);
        assert!(
            eager == dumped_logits(&dumps, "eager", n),
            "eager steering differs from C++ ({n} rows)"
        );
    }
}

/// The C++ steering dumps and the vectors they were made with:
/// `cpp-steering` in `GUFO_QWEN4_FIXTURES` (default `target/qwen4-35b-a3b`).
fn steering_dumps() -> PathBuf {
    std::env::var_os("GUFO_QWEN4_FIXTURES")
        .map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/qwen4-35b-a3b"),
            PathBuf::from,
        )
        .join("cpp-steering")
}

/// A route's dumped logits (`steer_<route>_<n>.bin`) as bits.
fn dumped_logits(dumps: &Path, route: &str, n: usize) -> Vec<u32> {
    let path = dumps.join(format!("steer_{route}_{n}.bin"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

/// Writes the vectors of the C++ steering dumps to [`steering_dumps`]
/// (headers only, no device); `cpp_steering_dump` reads them:
/// cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test text_lora -- --ignored record_steering_vectors
#[test]
#[ignore = "writes fixtures"]
fn record_steering_vectors() {
    let files = GgufFiles::open(&trunk_path()).unwrap();
    let shards = files.parse().unwrap();
    let c = Config::from_gguf(&shards[0], true).unwrap();
    let out = steering_dumps();
    std::fs::create_dir_all(&out).unwrap();
    for salt in [ABLATION_SALT, ADDITION_SALT] {
        eprintln!("{}", write_vector(&out, c.num_layers, c.hidden_size, salt).display());
    }
}

/// Steering alone and with the adapters changes the logits repeatably;
/// another coefficient changes them again, and batches give each lane's
/// own bits and tokens.
fn check_steering(
    model: &mut Model,
    lane: &mut Lane,
    stock: &[Vec<u32>],
    adapters: &[TextLoraTerm],
    steering: &TextLoraRegistration,
) {
    let alone = |scale| Arc::new(vec![term(steering, scale)]);
    model.install_lora(&mut lane.session, Some(alone(2.0))).unwrap();
    let steered = forced(model, &mut lane.session, &lane.prefix, &lane.forced);
    assert_ne!(steered[1..], stock[1..], "steering left the decode logits unchanged");
    let again = forced(model, &mut lane.session, &lane.prefix, &lane.forced);
    assert_eq!(again, steered, "steered logits not repeatable");
    model.install_lora(&mut lane.session, Some(alone(4.0))).unwrap();
    let stronger = forced(model, &mut lane.session, &lane.prefix, &lane.forced);
    assert_ne!(stronger[1..], steered[1..], "another coefficient left the logits unchanged");
    let mut both = adapters.to_vec();
    both.push(term(steering, 1.0));
    let both = Arc::new(both);
    check_evaluate_batches(model, &both);
    check_speculative(model, &both);
}

#[test]
fn adapters_on_qwen4_with_mtp() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut model = load(true);
    assert!(model.supports_text_lora());
    // Attention Q, K, V and output or GDN QKV-and-gate (one fused GGUF
    // tensor) and output, shared-expert gate, up and down, and the routed
    // down stack, in every trunk layer, then the separate output head.
    let c = model.config().clone();
    let declared: usize =
        (0..c.num_layers).map(|il| if c.is_linear_layer(il) { 6 } else { 8 }).sum();
    assert_eq!(model.lora_sites().len(), declared + 1, "declared sites");
    let directory = TemporaryDirectory::new("gufo-qwen4-text-lora");
    let [first, second] = register(&mut model, &directory);

    // Stock first, so the installs below are checked against it.
    let mut lanes = lanes(&mut model, SessionMode::Autoregressive);
    let lane = &mut lanes[0];
    let stock = forced(&mut model, &mut lane.session, &lane.prefix, &lane.forced);
    let selection = Arc::new(vec![term(&first, 1.0), term(&second, -0.5)]);
    assert!(model.install_lora(&mut lane.session, Some(Arc::clone(&selection))).unwrap());
    assert!(!lane.session.is_valid(), "a changed selection kept the populated context");
    let adapted = forced(&mut model, &mut lane.session, &lane.prefix, &lane.forced);
    assert_ne!(adapted[0], stock[0], "the adapters left the prefill logits unchanged");
    assert_ne!(adapted[1..], stock[1..], "the adapters left the decode logits unchanged");
    let again = forced(&mut model, &mut lane.session, &lane.prefix, &lane.forced);
    assert_eq!(again, adapted, "adapted logits not repeatable");
    // An equivalent selection keeps the plan.
    let equivalent = Arc::new(vec![term(&first, 1.0), term(&second, -0.5)]);
    assert!(!model.install_lora(&mut lane.session, Some(equivalent)).unwrap());

    // A prompt pass wide enough for the F16 projection routes.
    let wide: Vec<i32> = (0..600).map(|i| model.tokenize(TEXTS[i % 2].0)[i % 11]).collect();
    let before = model.lora_half_adds();
    model.reset(&mut lane.session);
    model.sync(&mut lane.session, &wide).unwrap();
    eprintln!("adapted F16 route updates in a 600-row pass: {}", model.lora_half_adds() - before);

    check_evaluate_batches(&mut model, &selection);
    check_speculative(&mut model, &selection);
    check_snapshots(&mut model, &selection, &Arc::new(vec![term(&first, 1.0)]));
    let steering = register_ablation(&mut model, &directory);
    check_steering(&mut model, &mut lanes[0], &stock, &selection, &steering);
    let zero = check_zero_b(&mut model, &directory);
    check_fused_steering(&mut model, &steering, &zero, &directory);
    let files = [1323, 17].map(|seed| directory.path().join(format!("fixture-{seed}.gguf")));
    check_site_oracle(
        &mut model,
        &[(&files[0], term(&first, 1.0)), (&files[1], term(&second, -0.5))],
    );
    check_head(&mut model, &directory);

    let lane = &mut lanes[0];
    model.install_lora(&mut lane.session, None).unwrap();
    let after = forced(&mut model, &mut lane.session, &lane.prefix, &lane.forced);
    assert_eq!(after, stock, "stock changed after adapters");
    drop(lanes);
    drop(model);

    // The host's runner: registration through the engine, and an install
    // that changes a populated cache slot's plan resets it.
    let runner = gufo_qwen4_35b_a3b::llm_engine::new(&RunnerOptions {
        model_path: trunk_path(),
        max_context: CONTEXT,
        persistence: false,
        mtp: None,
        dflash_model_path: None,
        sessions: 1,
        vision_model_path: None,
        enable_yarn: false,
    })
    .unwrap();
    let capability = runner.text_lora().expect("Qwen4 registers text adapters");
    let path = directory.path().join("fixture-1323.gguf");
    let registered = capability.register(path.to_str().unwrap()).unwrap();
    capability.finalize_registration(1).unwrap();
    check_text_lora(&runner, b"text-lora", Arc::new(vec![term(&registered, 1.0)]), 40);
}

/// Identical greedy requests decoding in one batch keep one width, whatever
/// their slots learned before (Gufo #2229): one slot's DFlash2 calibration
/// first learns from 64 tokens of its own (a reset keeps it), the other's
/// stays fresh, and each batched call drafts and accepts as many tokens on
/// both.
fn check_identical_batch(model: &mut Model) {
    let prefix = model.tokenize("The city inside the hollow tree was famous for");
    let mut fresh = model.create_session(SessionMode::Speculative, CONTEXT).unwrap();
    let mut used = model.create_session(SessionMode::Speculative, CONTEXT).unwrap();
    model.sync(&mut used, &prefix).unwrap();
    let mut sampler = greedy();
    let mut done = 0;
    while done < 64 {
        let step = model.decode_step(&mut used, 8, &mut sampler, false, 1).unwrap();
        assert!(!step.tokens.is_empty(), "a decode step emitted nothing");
        done += step.tokens.len();
    }
    assert!(used.statistics().drafted > 0, "the trained slot never drafted");
    model.reset(&mut used);
    model.sync(&mut used, &prefix).unwrap();
    model.sync(&mut fresh, &prefix).unwrap();
    let (mut sa, mut sb) = (greedy(), greedy());
    let mut done = 0;
    while done < 32 {
        let (before_a, before_b) = (fresh.statistics(), used.statistics());
        let mut requests = [
            DecodeRequest {
                session: &mut fresh,
                max_tokens: 32 - done,
                sampler: &mut sa,
                stop_at_eos: false,
            },
            DecodeRequest {
                session: &mut used,
                max_tokens: 32 - done,
                sampler: &mut sb,
                stop_at_eos: false,
            },
        ];
        let mut results = model.decode_batch(&mut requests).into_iter();
        let (ra, rb) = (results.next().unwrap().unwrap(), results.next().unwrap().unwrap());
        let (after_a, after_b) = (fresh.statistics(), used.statistics());
        assert!(!ra.tokens.is_empty(), "a batched decode emitted nothing");
        assert_eq!(ra.tokens, rb.tokens, "identical batched DFlash2 requests diverged");
        assert_eq!(
            (after_a.drafted - before_a.drafted, after_a.accepted - before_a.accepted),
            (after_b.drafted - before_b.drafted, after_b.accepted - before_b.accepted),
            "identical batched DFlash2 requests took different widths"
        );
        done += ra.tokens.len();
    }
    assert!(fresh.statistics().drafted > 0, "identical batched DFlash2 requests never drafted");
}

#[test]
fn adapters_on_qwen4_with_dflash2() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut model = load(false);
    let directory = TemporaryDirectory::new("gufo-qwen4-text-lora-dflash2");
    let [first, second] = register(&mut model, &directory);
    let selection = Arc::new(vec![term(&first, 0.5), term(&second, 1.0)]);
    // Without an MTP state a 1,025-row prompt prunes its last layer to a
    // window past row 0, whose routed down update reads the pairs' IDs
    // copied to the front of the adapters' own buffer.
    let adapted = prompt_logits(&mut model, Some(&selection), 1025);
    assert_eq!(
        prompt_logits(&mut model, Some(&selection), 1025),
        adapted,
        "adapted 1,025-row logits not repeatable"
    );
    assert_ne!(
        prompt_logits(&mut model, None, 1025),
        adapted,
        "adapters left 1,025 rows unchanged"
    );
    check_speculative(&mut model, &selection);
    let steering = register_ablation(&mut model, &directory);
    check_speculative(&mut model, &Arc::new(vec![term(&steering, 2.0)]));
    check_identical_batch(&mut model);
}
