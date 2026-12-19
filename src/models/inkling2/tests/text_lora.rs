//! Text adapters on Inkling 2 Mini (Gufo #1537, #1964, #1978, #2070; the
//! essentials of `tests/models/inkling2/text_lora_test.cpp` and the greedy
//! runs of `dflash2_lora_test.cpp`, on a generated adapter):
//! cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models --test text_lora
//!
//! Needs the released GGUF (`GUFO_INKLING2_MODEL`) and the DFlash2 drafter
//! (`GUFO_INKLING2_DFLASH_MODEL`); a missing file fails. Two
//! generated adapters cover all 49 sites (the first attention output and
//! routed down projection at rank 16, which tile in prefill, the others at
//! rank 1; the second at ranks 2 and 3), a third only the embedding; a
//! generated ablation vector steers every block. The checks of
//! `InteriorCheckpoint` are `cache_model`'s `adapted_interior_checkpoints`;
//! the per-site FP64 oracle and inactive slots are the launchers' kernel
//! tests (gufo-lora's `low_rank`, `route_lora` here). Upstream's poisoned-logit
//! seam (`tests/support/lora_nonfinite.hpp`) has no counterpart here: the
//! nonfinite lanes are checked by the kernel tests of `check_lora_logits`.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::gguf::Gguf;
use gufo_core::text::TextModelRunner;
use gufo_core::text::lora::{
    TextAdapterKind, TextLoraRegistration, TextLoraSelection, TextLoraTerm, text_lora_multiplier,
};
use gufo_engine_runner::testing::check_text_lora;
use gufo_hip::MappedFile;
use gufo_inkling2::engine::{Engine, Error, Session};
use gufo_inkling2::runner::RunnerOptions;
use gufo_inkling2::text::tokenizer::Tokenizer;
use gufo_lora::fixture::{
    ControlDirection, FactorFixture, TemporaryDirectory, text_lora_metadata, write_control_vector,
    write_text_lora,
};

/// Context of the test sessions.
const CONTEXT: u32 = 2048;
/// Teacher-forced and greedy steps after each prompt.
const STEPS: usize = 8;
const HIDDEN: u64 = 2304;
const VOCAB: u64 = 201_024;
/// The embedding's site (`kEmbeddingSite`).
const EMBED: u64 = 48;
const TEXT: &str = "The lighthouse keeper counted the ships that passed each night, \
     writing their names in a ledger that nobody else ever read. One winter";

fn model_path() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_MODEL").filter(|p| !p.is_empty()).map(PathBuf::from).expect(
        "GUFO_INKLING2_MODEL must name the Inkling 2 Mini GGUF: the gpu,models features run \
         the engine on it",
    )
}

fn draft_path() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_DFLASH_MODEL")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .expect(
            "GUFO_INKLING2_DFLASH_MODEL must name the DFlash2 draft GGUF: the adapted speculation \
         check runs it",
        )
}

/// The target's `general.architecture`, which a fixture adapter names.
fn architecture(path: &Path) -> String {
    let file = MappedFile::open(path).unwrap();
    let gguf = Gguf::parse(file.bytes()).unwrap();
    String::from_utf8_lossy(gguf.string("general.architecture").unwrap()).into_owned()
}

/// The tensor a site's factors update (`Name`).
fn name(site: u64) -> String {
    if site == EMBED {
        return "token_embd.weight".into();
    }
    let what = if site % 2 == 1 { "ffn_down_exps" } else { "attn_output" };
    format!("blk.{}.{what}.weight", site / 2)
}

/// A site's input width (`Width`).
fn width(site: u64) -> u64 {
    match site {
        EMBED => VOCAB,
        s if s % 2 == 1 => 1152,
        _ => 3072,
    }
}

/// An adapter over the sites (`Write`): every site, the embedding alone or
/// the expert sites alone; `mixed` takes ranks 2 and 3, else the first two
/// sites rank 16 and the others rank 1.
fn write_fixture(path: &Path, architecture: &str, mixed: bool, embedding_only: bool) {
    let mut metadata = text_lora_metadata(architecture);
    metadata.add_f32("adapter.lora.alpha", 0.000_976_562_5);
    let mut factors = Vec::new();
    for site in if embedding_only { EMBED..=EMBED } else { 0..=EMBED } {
        let rank = if mixed {
            2 + site % 2
        } else if site <= 1 {
            16
        } else {
            1
        };
        let (mut a, mut b) = (vec![width(site), rank], vec![rank, HIDDEN]);
        if site == EMBED {
            a.swap(0, 1);
        } else if site % 2 == 1 {
            a.push(128);
            b.push(128);
        }
        factors.push(FactorFixture::new(&format!("{}.lora_a", name(site)), &a));
        factors.push(FactorFixture::new(&format!("{}.lora_b", name(site)), &b));
    }
    write_text_lora(path, &metadata, &factors, if mixed { 3103 } else { 3101 });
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

/// The first index of the largest value (`RowsArgmax`'s tie rule).
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as i32
}

/// The session from position 0 through `prompt`, then the decode steps of
/// `forced`: the prefill's logits and each step's, as bits.
fn run(e: &mut Engine, s: &mut Session, prompt: &[i32], forced: &[i32]) -> (Vec<u32>, Vec<u32>) {
    e.reset(s).unwrap();
    e.forward(s, prompt, None, None, &[], &[], None).unwrap();
    let prefill = bits(e.logits(s).unwrap());
    let mut decode = Vec::new();
    for &token in forced {
        e.decode(s, token).unwrap();
        decode.extend(bits(e.logits(s).unwrap()));
    }
    (prefill, decode)
}

/// `n` greedy tokens of a session at its frontier.
fn greedy(e: &mut Engine, s: &mut Session, n: usize) -> Vec<i32> {
    let mut out = vec![argmax(e.logits(s).unwrap())];
    while out.len() < n {
        let next = e.step(s, *out.last().unwrap()).unwrap();
        out.push(next);
    }
    out
}

fn prefilled(
    e: &mut Engine,
    prompt: &[i32],
    selection: Option<&Arc<TextLoraSelection>>,
) -> Session {
    let mut s = e.new_session().unwrap();
    e.install_lora(&mut s, selection.cloned()).unwrap();
    e.forward(&mut s, prompt, None, None, &[], &[], None).unwrap();
    s
}

/// Under `selection`: a batched step gives each session the tokens of its
/// own steps, and a verification's rows the tokens of decode steps
/// (`Sessions`).
fn check_batch_and_verification(e: &mut Engine, selection: &Arc<TextLoraSelection>, base: &[i32]) {
    let prompts = [base.to_vec(), base[..base.len() - 5].to_vec()];
    let mut alone = Vec::new();
    for p in &prompts {
        let mut s = prefilled(e, p, Some(selection));
        alone.push(greedy(e, &mut s, STEPS));
    }
    let mut sessions: Vec<Session> =
        prompts.iter().map(|p| prefilled(e, p, Some(selection))).collect();
    let mut tokens: Vec<i32> = sessions.iter_mut().map(|s| argmax(e.logits(s).unwrap())).collect();
    let mut together = vec![vec![]; prompts.len()];
    for step in 0..STEPS {
        for (row, &t) in together.iter_mut().zip(&tokens) {
            row.push(t);
        }
        if step + 1 == STEPS {
            break;
        }
        let mut refs: Vec<&mut Session> = sessions.iter_mut().collect();
        let mut next = vec![0i32; refs.len()];
        let host = vec![false; refs.len()];
        let mut failures = [None, None];
        e.decode_batch_rows(&mut refs, &tokens, &host, &mut next, None, Some(&mut failures))
            .unwrap();
        assert!(failures.iter().all(Option::is_none), "a finite lane failed");
        tokens = next;
    }
    assert_eq!(together, alone, "adapted batched decode differs from single-session decode");

    let mut v = prefilled(e, base, Some(selection));
    let width = STEPS - 1;
    let mut rows = vec![0i32; width];
    e.verify(&mut v, &alone[0][..width], true, Some(&mut rows), None).unwrap();
    assert_eq!(rows, alone[0][1..=width], "adapted verification differs from decode");
}

/// A 520-token prompt prefilled in two calls split at 511 or 512 gives the
/// logits of one call under `selection` (`PrefillSplits`); the one call's
/// logits as bits.
fn check_splits(
    e: &mut Engine,
    s: &mut Session,
    selection: Option<&Arc<TextLoraSelection>>,
) -> Vec<u32> {
    let prompt: Vec<i32> = (0..520).map(|i| 100 + (i * 7919) % 150_000).collect();
    e.install_lora(s, selection.cloned()).unwrap();
    let mut run = |first: usize| {
        e.reset(s).unwrap();
        e.forward(s, &prompt[..first], None, None, &[], &[], None).unwrap();
        if first < prompt.len() {
            e.forward(s, &prompt[first..], None, None, &[], &[], None).unwrap();
        }
        bits(e.logits(s).unwrap())
    };
    let whole = run(prompt.len());
    for first in [511, 512] {
        assert!(run(first) == whole, "a prefill split at {first} changed the logits");
    }
    whole
}

/// Greedy DFlash2 speculation under `selection` gives plain decoding's
/// tokens under it and keeps some proposals (`dflash2_lora_test.cpp`,
/// greedy): the drafter stays stock and reads the adapted target's
/// features.
fn check_drafted(e: &mut Engine, selection: &Arc<TextLoraSelection>, prompt: &[i32]) {
    const TOKENS: usize = 32;
    let v = e.config().n_vocab_text as usize;
    let mut reference = prefilled(e, prompt, Some(selection));
    let want = greedy(e, &mut reference, TOKENS);
    drop(reference);
    let mut sp = prefilled(e, prompt, Some(selection));
    let mut got = vec![argmax(e.logits(&mut sp).unwrap())];
    let (mut drafted, mut accepted) = (0usize, 0usize);
    while got.len() < TOKENS {
        let mut d = [0i32; 8];
        let mut n = 0;
        if e.draft_ready(&sp) {
            n = 7.min(e.verify_rows(&sp) - 1);
            if n > 0 {
                let anchor = *got.last().unwrap();
                n = e.propose(&mut sp, anchor, n, &mut d, None, None, None).unwrap();
            }
        }
        let mut rows = vec![*got.last().unwrap()];
        rows.extend_from_slice(&d[..n]);
        e.verify(&mut sp, &rows, true, None, None).unwrap();
        let out = e.step_rows(n + 1).unwrap().to_vec();
        let mut j = 0;
        while j < n && argmax(&out[j * v..(j + 1) * v]) == d[j] {
            j += 1;
        }
        got.extend_from_slice(&d[..j]);
        got.push(argmax(&out[j * v..(j + 1) * v]));
        e.commit_verify(&mut sp, j + 1, &out).unwrap();
        drafted += n;
        accepted += j;
    }
    got.truncate(TOKENS);
    eprintln!("adapted DFlash2: {accepted} of {drafted} proposals accepted");
    assert_eq!(got, want, "adapted DFlash2 tokens differ from adapted decoding");
    assert!(accepted > 0, "no proposal accepted under the adapters");
}

#[test]
fn adapters_and_steering_on_inkling() {
    let path = model_path();
    let arch = architecture(&path);
    let mut e = Engine::create(MappedFile::open(&path).unwrap(), CONTEXT).unwrap();
    e.attach_drafter(&draft_path()).unwrap();
    let directory = TemporaryDirectory::new("gufo-inkling2-text-lora");
    let file = |name: &str| directory.path().join(name);

    // A factor for a tensor the model declares no site for.
    let mut metadata = text_lora_metadata(&arch);
    metadata.add_f32("adapter.lora.alpha", 1.0);
    let key = [
        FactorFixture::new("blk.0.attn_k.weight.lora_a", &[4, 1]),
        FactorFixture::new("blk.0.attn_k.weight.lora_b", &[1, 4]),
    ];
    write_text_lora(&file("attn-k.gguf"), &metadata, &key, 3101);
    let Err(refused) = e.register_lora(file("attn-k.gguf").to_str().unwrap()) else {
        panic!("an undeclared site registered");
    };
    assert!(
        refused.message().ends_with(
            "blk.0.attn_k.weight has no declared site (this model accepts factors only for \
             attn_output, ffn_down_exps and token_embd)"
        ),
        "{}",
        refused.message()
    );

    write_fixture(&file("fixture49.gguf"), &arch, false, false);
    write_fixture(&file("fixture-mixed.gguf"), &arch, true, false);
    write_fixture(&file("embedding.gguf"), &arch, false, true);
    let mut register = |name: &str| e.register_lora(file(name).to_str().unwrap()).unwrap();
    let (first, second, embed) =
        (register("fixture49.gguf"), register("fixture-mixed.gguf"), register("embedding.gguf"));
    assert_eq!(first.kind, TextAdapterKind::Lora);
    assert_eq!(first.ranks.len(), 49);
    assert_eq!(embed.ranks, [1]);

    let tok = Tokenizer::from_gguf_path(&path).unwrap();
    let prompt: Vec<i32> =
        tok.encode(TEXT.as_bytes(), false).into_iter().map(|t| t as i32).collect();
    let mut session = e.new_session().unwrap();
    e.forward(&mut session, &prompt, None, None, &[], &[], None).unwrap();
    let forced = greedy(&mut e, &mut session, STEPS);
    let stock = run(&mut e, &mut session, &prompt, &forced);

    // The adapters change the prefill's and the steps' logits.
    let adapted = Arc::new(vec![term(&first, 1.0), term(&second, -0.5), term(&embed, 2.0)]);
    assert!(e.install_lora(&mut session, Some(Arc::clone(&adapted))).unwrap());
    let with_adapters = run(&mut e, &mut session, &prompt, &forced);
    assert_ne!(with_adapters.0, stock.0, "the adapters left the prefill logits unchanged");
    assert_ne!(with_adapters.1, stock.1, "the adapters left the decode logits unchanged");
    assert_eq!(
        run(&mut e, &mut session, &prompt, &forced),
        with_adapters,
        "adapted run not repeatable"
    );
    check_batch_and_verification(&mut e, &adapted, &prompt);
    check_drafted(&mut e, &adapted, &prompt);
    let stock_whole = check_splits(&mut e, &mut session, None);
    let adapted_whole = check_splits(&mut e, &mut session, Some(&adapted));
    assert_ne!(adapted_whole, stock_whole, "the adapters left a 520-token prefill unchanged");

    // Sessions of different selections never share a step.
    {
        let mut stock_session = prefilled(&mut e, &prompt, None);
        let mut adapted_session = prefilled(&mut e, &prompt, Some(&adapted));
        let mut pair = [&mut stock_session, &mut adapted_session];
        let refused = e.decode_batch(&mut pair, &[forced[0], forced[0]], None).unwrap_err();
        assert_eq!(refused, Error::Invalid("inkling2: mixed selections in decode batch".into()));
    }

    // An ablation vector of seeded directions on every block.
    let directions: Vec<_> = (0..24)
        .map(|block| {
            let values = (0..HIDDEN as usize)
                .map(|i| if (i * 7 + block * 13) % 97 == 0 { 0.5 } else { 0.0 })
                .collect();
            ControlDirection::new(&format!("direction.{block}"), values)
        })
        .collect();
    let vector = file("steering.gguf");
    write_control_vector(&vector, &directions, "controlvector", Some(&arch), 24);
    let steering =
        e.register_steering(vector.to_str().unwrap(), TextAdapterKind::SteeringAblation).unwrap();
    assert!(steering.ranks.is_empty());

    // Adapters with steering run eagerly.
    let steered = Arc::new(vec![term(&first, 1.0), term(&steering, 1.0)]);
    check_batch_and_verification(&mut e, &steered, &prompt);

    // Steering alone runs the captured stock step with its terms fused: a
    // run reproduces itself, another coefficient captures anew, and the
    // fused decode and verification rows agree (Gufo #2070).
    let alone = |scale| Arc::new(vec![term(&steering, scale)]);
    e.install_lora(&mut session, Some(alone(2.0))).unwrap();
    let fused = run(&mut e, &mut session, &prompt, &forced);
    assert_ne!(fused.0, stock.0, "steering left the prefill logits unchanged");
    assert_ne!(fused.1, stock.1, "steering left the decode logits unchanged");
    assert_eq!(run(&mut e, &mut session, &prompt, &forced), fused, "steered run not repeatable");
    check_batch_and_verification(&mut e, &alone(2.0), &prompt);
    let fused_whole = check_splits(&mut e, &mut session, Some(&alone(2.0)));
    assert_ne!(fused_whole, stock_whole, "steering left a 520-token prefill unchanged");
    e.install_lora(&mut session, Some(alone(4.0))).unwrap();
    assert_ne!(run(&mut e, &mut session, &prompt, &forced).1, fused.1, "stale steered graph");
    e.install_lora(&mut session, None).unwrap();
    assert_eq!(run(&mut e, &mut session, &prompt, &forced), stock, "stock changed after adapters");
    drop(session);
    drop(e);

    // The host's runner: registration through the engine, and an install
    // that changes a populated cache slot's plan resets it. One model is
    // loaded at a time.
    let runner = gufo_inkling2::runner::new(&RunnerOptions {
        model_path: path,
        max_context: CONTEXT,
        ..RunnerOptions::default()
    })
    .unwrap();
    let capability = runner.text_lora().expect("Inkling registers text adapters");
    let registered = capability.register(file("fixture49.gguf").to_str().unwrap()).unwrap();
    capability.finalize_registration(1).unwrap();
    check_text_lora(&runner, b"text-lora", Arc::new(vec![term(&registered, 1.0)]), 40);
}
