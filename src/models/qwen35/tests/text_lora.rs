//! Text adapters on the 27B (Gufo #1536, #1978, #2036, #2037, #2070; the
//! essentials of `tests/models/qwen27b/text_lora_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen35 --features gpu --test text_lora
//!
//! Needs the Qwen3.8 27B GGUF (`GUFO_QWEN27B_MODEL`, else the pinned file in
//! the Hugging Face cache) and fails without it. Two generated adapters
//! cover every declared site (mixer inputs and output, FFN gate, up and
//! down) at ranks around the four-wide chunk; a generated ablation vector
//! steers every layer. The K/V takes demand-mapped state pages: run these
//! only with the user at the machine (a row backed too late faults the GPU).

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::text::TextModelRunner;
use gufo_core::text::lora::{
    TextAdapterKind, TextLoraRegistration, TextLoraSelection, TextLoraTerm, text_lora_multiplier,
};
use gufo_engine_runner::testing::check_text_lora;
use gufo_lora::fixture::{
    ControlDirection, FactorFixture, TemporaryDirectory, text_lora_metadata, write_control_vector,
    write_text_lora,
};
use gufo_lora::text_adapter::TextSite;
use gufo_qwen35::engine::VerifyRequest;
use gufo_qwen35::runner::RunnerOptions;
use gufo_qwen35::{Model, Session, lora};

fn model() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_MODEL").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap()).join(
            ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/\
                 ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-Q4_K_XL.gguf",
        )
    })
}

/// Teacher-forced decode steps after each prefix.
const STEPS: usize = 8;

/// A dense adapter over `sites` (`WriteDenseFixture`): ranks around the
/// four-wide chunk, 7 and 16 taking the F16 tile in prefill.
fn write_dense_fixture(path: &Path, sites: &[TextSite], seed: u32) {
    let mut metadata = text_lora_metadata("qwen35");
    metadata.add_f32("adapter.lora.alpha", 0.0625);
    let ranks = [1u64, 3, 7, 16];
    let mut factors = Vec::new();
    for (i, site) in sites.iter().enumerate() {
        let rank = ranks[(i + seed as usize) % ranks.len()];
        factors.push(FactorFixture::new(&format!("{}.lora_a", site.name), &[site.inputs, rank]));
        factors.push(FactorFixture::new(&format!("{}.lora_b", site.name), &[rank, site.outputs]));
    }
    write_text_lora(path, &metadata, &factors, seed);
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

/// One teacher-forced lane: its prefix, the proposals after it and each
/// step's logits from the scalar decode.
struct Lane {
    session: Session,
    start: u32,
    tokens: Vec<u32>,
    logits: Vec<Vec<u32>>,
}

impl Lane {
    fn prefix(&self) -> &[u32] {
        &self.tokens[..self.start as usize]
    }

    fn proposal(&self, step: usize) -> u32 {
        self.tokens[self.start as usize + step]
    }

    /// The prefix again, from an empty state.
    fn prime(&mut self, model: &mut Model) {
        model.reset(&mut self.session).unwrap();
        let prefix = self.prefix().to_vec();
        model.forward_prompt(&mut self.session, &prefix, 0, true).unwrap();
    }
}

fn lane(model: &mut Model, text: &str, start: u32, selection: &Arc<TextLoraSelection>) -> Lane {
    let tokens = model.weights().tokenizer.encode(text);
    assert!(tokens.len() >= start as usize + STEPS, "short teacher-forcing fixture");
    let mut lane =
        Lane { session: model.new_session().unwrap(), start, tokens, logits: Vec::new() };
    model.install_lora(&mut lane.session, Some(Arc::clone(selection))).unwrap();
    lane.prime(model);
    for step in 0..STEPS {
        let position = start + step as u32;
        let token = lane.proposal(step);
        model.forward_token(&mut lane.session, token, position, true).unwrap();
        lane.logits.push(bits(&model.logits(&lane.session).unwrap()));
    }
    lane
}

/// Batched decode and batched verification give each lane's scalar bits;
/// mixed stock and adapted lanes are refused (`CheckDecodeEquality`).
fn check_decode_equality(model: &mut Model, selection: &Arc<TextLoraSelection>) {
    let mut lanes = [
        lane(
            model,
            "The side path adds a low-rank update beside the projections of every layer \
             of the trunk. Each row of a batch must come out exactly as it does alone.",
            15,
            selection,
        ),
        lane(
            model,
            "A baker weighs the water and flour separately. She folds the dough twice \
             before leaving it to rise, then divides each loaf into equal pieces.",
            11,
            selection,
        ),
    ];
    for lane in &mut lanes {
        lane.prime(model);
    }
    for step in 0..STEPS {
        let [a, b] = &mut lanes;
        let (ta, tb) = (a.proposal(step), b.proposal(step));
        let (pa, pb) = (a.start + step as u32, b.start + step as u32);
        let mut items = [(&mut a.session, ta, pa), (&mut b.session, tb, pb)];
        model.forward_token_batch(&mut items).unwrap();
        for lane in &lanes {
            assert_eq!(
                bits(&model.logits(&lane.session).unwrap()),
                lane.logits[step],
                "batched decode step {step} differs from its lane's scalar decode"
            );
        }
    }
    for lane in &mut lanes {
        lane.prime(model);
        model.save_state(&mut lane.session, lane.start).unwrap();
    }
    let [a, b] = &mut lanes;
    let chains =
        [a.tokens[a.start as usize..][..3].to_vec(), b.tokens[b.start as usize..][..5].to_vec()];
    let mut requests = [
        VerifyRequest {
            session: &mut a.session,
            tokens: &chains[0],
            position: a.start,
            capture_logits: true,
        },
        VerifyRequest {
            session: &mut b.session,
            tokens: &chains[1],
            position: b.start,
            capture_logits: true,
        },
    ];
    let verified = model.verify_batch(&mut requests).unwrap();
    let vocab = model.config().vocab_size as usize;
    for (lane, verification) in lanes.iter().zip(&verified) {
        let verification = verification.as_ref().unwrap();
        for (row, logits) in verification.logits.chunks(vocab).enumerate() {
            assert_eq!(bits(logits), lane.logits[row], "verification row {row} differs");
        }
    }
    for lane in &mut lanes {
        model.finish_verification(&mut lane.session).unwrap();
    }
    // A stock lane beside an adapted one shares no pass.
    model.install_lora(&mut lanes[1].session, None).unwrap();
    for lane in &mut lanes {
        lane.prime(model);
    }
    let [a, b] = &mut lanes;
    let (ta, tb) = (a.proposal(0), b.proposal(0));
    let mut items = [(&mut a.session, ta, a.start), (&mut b.session, tb, b.start)];
    assert!(model.forward_token_batch(&mut items).is_err(), "mixed decode batch accepted");
    let mut requests = [
        VerifyRequest {
            session: &mut a.session,
            tokens: &chains[0],
            position: a.start,
            capture_logits: false,
        },
        VerifyRequest {
            session: &mut b.session,
            tokens: &chains[1],
            position: b.start,
            capture_logits: false,
        },
    ];
    assert!(model.verify_batch(&mut requests).is_err(), "mixed verification accepted");
}

/// The stock logits of `prompt` and its first decode step.
fn stock_run(model: &mut Model, session: &mut Session, prompt: &[u32]) -> (Vec<u32>, Vec<u32>) {
    model.reset(session).unwrap();
    let next = model.forward_prompt(session, prompt, 0, true).unwrap().unwrap();
    let prefill = bits(&model.logits(session).unwrap());
    model.forward_token(session, next, prompt.len() as u32, true).unwrap();
    (prefill, bits(&model.logits(session).unwrap()))
}

#[test]
fn adapters_and_steering_on_the_27b() {
    let path = model();
    let mut model = Model::load(&path, 1024).unwrap();
    let sites = model.weights().lora.sites("fixture").unwrap().to_vec();
    // Sixteen attention layers of seven sites, 48 recurrent ones of eight.
    assert_eq!(sites.len(), 16 * 7 + 48 * 8, "declared sites");
    let directory = TemporaryDirectory::new("gufo-qwen27-text-lora");
    let (a, b) = (directory.path().join("a.gguf"), directory.path().join("b.gguf"));
    write_dense_fixture(&a, &sites, 1323);
    write_dense_fixture(&b, &sites, 17);
    model.ensure_lora_scratch().unwrap();
    let register = |model: &Model, path: &Path| {
        lora::register_lora(
            &model.weights().lora,
            model.lora_model(),
            model.stream(),
            path.to_str().unwrap(),
        )
        .unwrap()
    };
    let (first, second) = (register(&model, &a), register(&model, &b));
    assert_eq!(first.kind, TextAdapterKind::Lora);
    assert_eq!(first.ranks.len(), sites.len());
    assert!(first.ranks.iter().all(|rank| [1, 3, 7, 16].contains(rank)));

    // Stock first, so the installs below are checked against it.
    let prompt = model.weights().tokenizer.encode("Write one sentence about lighthouses.");
    let mut session = model.new_session().unwrap();
    let stock = stock_run(&mut model, &mut session, &prompt);

    let adapted = Arc::new(vec![term(&first, 1.0), term(&second, -0.5)]);
    model.install_lora(&mut session, Some(Arc::clone(&adapted))).unwrap();
    let with_adapters = stock_run(&mut model, &mut session, &prompt);
    assert_ne!(with_adapters.0, stock.0, "the adapters left the prefill logits unchanged");
    assert_ne!(with_adapters.1, stock.1, "the adapters left the decode logits unchanged");
    check_decode_equality(&mut model, &adapted);

    // An ablation vector of seeded directions on every layer.
    let config = model.config().clone();
    let directions: Vec<_> = (0..config.num_layers)
        .map(|layer| {
            let values = (0..config.hidden_size)
                .map(|i| if (i * 7 + layer * 13) % 97 == 0 { 0.5 } else { 0.0 })
                .collect();
            ControlDirection::new(&format!("direction.{layer}"), values)
        })
        .collect();
    let vector = directory.path().join("steering.gguf");
    write_control_vector(&vector, &directions, "controlvector", Some("qwen35"), config.num_layers);
    let steering = lora::register_steering(
        &model.weights().lora,
        model.lora_model(),
        model.stream(),
        &config,
        vector.to_str().unwrap(),
        TextAdapterKind::SteeringAblation,
    )
    .unwrap();
    assert_eq!(steering.kind, TextAdapterKind::SteeringAblation);
    assert!(steering.ranks.is_empty());

    // Adapters with steering decode eagerly; the batch matches its lanes.
    let steered = Arc::new(vec![term(&first, 1.0), term(&second, -0.5), term(&steering, 1.0)]);
    check_decode_equality(&mut model, &steered);

    // Steering alone runs the captured step with its terms baked in: a run
    // reproduces itself, another coefficient captures anew (Gufo #2070),
    // and stock afterwards is stock again.
    let alone = |scale| Arc::new(vec![term(&steering, scale)]);
    model.install_lora(&mut session, Some(alone(2.0))).unwrap();
    let twice = stock_run(&mut model, &mut session, &prompt);
    assert_ne!(twice.1, stock.1, "steering left the decode logits unchanged");
    assert_eq!(stock_run(&mut model, &mut session, &prompt), twice, "steered run not repeatable");
    model.install_lora(&mut session, Some(alone(4.0))).unwrap();
    assert_ne!(stock_run(&mut model, &mut session, &prompt).1, twice.1, "stale steered graph");
    model.install_lora(&mut session, None).unwrap();
    assert_eq!(stock_run(&mut model, &mut session, &prompt), stock, "stock changed after adapters");
    drop(session);
    drop(model);

    // The host's runner: registration through the engine, and an install
    // that changes a populated cache slot's plan resets it. One model is
    // loaded at a time.
    let runner = gufo_qwen35::runner::load(&RunnerOptions {
        model_path: path,
        max_context: 1024,
        persistence: false,
        dflash: None,
        sessions: 1,
        vision_model_path: None,
    })
    .unwrap();
    let capability = runner.text_lora().expect("the 27B registers text adapters");
    let registered = capability.register(a.to_str().unwrap()).unwrap();
    capability.finalize_registration(1).unwrap();
    check_text_lora(&runner, b"text-lora", Arc::new(vec![term(&registered, 1.0)]), 40);
}
