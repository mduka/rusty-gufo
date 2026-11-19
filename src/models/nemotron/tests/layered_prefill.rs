//! Prompt passes split by layer groups while other sessions decode (the
//! extension's `max_layer_groups` profile and encoder yields): through the
//! serving pool every token and log probability of the prompt and of the
//! decoders stays as it is alone
//! (`gufo_serve::layered_prefill::check_layered_prefill`), autoregressive
//! and with NVIDIA's LiLiCorr drafter; and an image prompt, whose encoder
//! pauses between its blocks and after its last one, gives the outputs of
//! its unsplit prefill while another state decodes in every pause. A request
//! cancelled inside its second pass keeps both passes, as the extension's
//! runner (`partial_prefill_retention`, the step runs to its end), and the
//! resent prompt continues there with the uncancelled output
//! (`check_prefill_cancellation`).
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... cargo test --profile gpu-test -p gufo-nemotron \
//!   --features gpu,models --test layered_prefill -- --nocapture
//!
//! Needs the drafter (`GUFO_NEMOTRON_BOLT_DRAFTER`, else NVIDIA's file beside
//! the trunk) and the projector (`mmproj-<trunk>` beside it).

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::{Adapter, ComponentId, MutationGuard, Result as CacheResult, Rows};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ImageDetail, ImagePart, TextModelRunner, TextPrefillPass,
    TextPrefillProgress, Token,
};
use gufo_nemotron::continuation::NemotronAdapter;
use gufo_nemotron::engine::{Model, ModelOptions, yield_points};
use gufo_nemotron::runner::{NemotronRunner, NemotronState};
use gufo_nemotron::vision_encoder::{VisionEncoder, VisionEncoderOptions};
use gufo_serve::layered_prefill::{
    LayeredPrefillCase, PrefillCancellationCase, check_layered_prefill, check_prefill_cancellation,
};

const CONTEXT: u32 = 16384;

/// One trunk on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Varied text, so drafts are rejected as well as accepted.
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

fn tokens(runner: &NemotronRunner, text: &str) -> Vec<Token> {
    runner.tokenize(text).unwrap()
}

fn check(name: &str, runner: &Arc<NemotronRunner>, test: &LayeredPrefillCase) -> bool {
    let failures = check_layered_prefill(runner, test);
    for failure in &failures {
        eprintln!("{name}: {failure}");
    }
    println!(
        "{name},{}",
        if failures.is_empty() { "PASS" } else { "FAIL" }
    );
    failures.is_empty()
}

/// Three decoders batched in every round, then one decoder with eight and
/// three groups, without and with the cache's planned prompt checkpoints.
fn conformance(mode: &str, runner: &Arc<NemotronRunner>) -> bool {
    let mut test = LayeredPrefillCase {
        // Three passes: two full 2,048-row ones and a tail.
        prompt: tokens(runner, &ledger(330)),
        decoder_prompt: tokens(
            runner,
            "Write a C function that reverses a singly linked list in place, then explain its \
             complexity.",
        ),
        more_decoder_prompts: vec![
            tokens(runner, "List the first ten prime numbers."),
            tokens(runner, "Name three rivers in Europe and their lengths."),
        ],
        ..LayeredPrefillCase::default()
    };
    assert!(
        test.prompt.len() > 2 * 2048,
        "prompt of {} tokens",
        test.prompt.len()
    );
    let mut ok = check(&format!("{mode} three decoders"), runner, &test);
    test.more_decoder_prompts.clear();
    for (groups, cache_prompt) in [(8, false), (3, false), (8, true)] {
        test.layer_groups = groups;
        test.cache_prompt = cache_prompt;
        ok &= check(
            &format!("{mode} {groups} groups, cache {cache_prompt}"),
            runner,
            &test,
        );
    }
    ok
}

/// The pass boundaries of `SplitLayers`: a pass at any depth in the
/// profile's groups yields between blocks only, at most once per group.
fn check_yield_points(model: &Model) -> bool {
    let blocks = &model.config().blocks;
    let mut ok = true;
    for (groups, position, n) in [(2, 0, 2048), (4, 0, 2048), (8, 30000, 2048), (8, 0, 600)] {
        let points = yield_points(blocks, groups, position, n);
        let count = points.iter().filter(|&&y| y).count();
        ok &= count == groups - 1 && !points[blocks.len() - 1];
        println!("{groups} groups at {position}: {count} yields");
    }
    ok &= !yield_points(blocks, 1, 0, 2048).contains(&true);
    ok
}

/// Tokens and log probabilities of greedy decoding.
type Output = Vec<(Token, Option<TokenLogprobs>)>;

fn greedy(prompt: &[Token]) -> SamplerState {
    SamplerState::new(
        SamplingConfig {
            temperature: 0.0,
            logprobs: Some(8),
            ..SamplingConfig::default()
        },
        prompt,
    )
    .unwrap()
}

fn decode(
    runner: &NemotronRunner,
    state: &mut NemotronState,
    sampler: &mut SamplerState,
) -> Output {
    let selection = runner.select_next(state, sampler).unwrap();
    runner.advance(state, selection.token).unwrap();
    vec![(selection.token, selection.logprobs)]
}

/// An image prompt prefilled whole, then split into layer groups with its
/// encoder pausing, while another state decodes one token in every pause:
/// both give the outputs they give alone.
/// Lets every write through: these states serve no cache.
struct NoGuard;

impl MutationGuard<NemotronState> for NoGuard {
    fn before_overwrite(
        &self,
        _: &NemotronState,
        _: ComponentId,
        _: Rows,
        _: Rows,
    ) -> CacheResult<()> {
        Ok(())
    }

    fn before_release(&self, _: &NemotronState, _: ComponentId, _: Rows, _: Rows) {}
}

fn check_image(runner: &NemotronRunner) -> bool {
    // States as the component cache creates its slots.
    let adapter = NemotronAdapter::new(
        Arc::clone(runner.model()),
        CONTEXT,
        b"layered-prefill".to_vec(),
    )
    .unwrap();
    let create_state = || adapter.create_slot(Arc::new(NoGuard)).unwrap();
    let png = common::encode_png(&common::synthetic(1280, 960));
    let mut message = ChatMessage::new(ChatRole::User, "Describe the picture in one sentence.");
    message.images.push(ImagePart {
        offset: 0,
        bytes: Arc::new(png),
        detail: ImageDetail::Auto,
    });
    let request = ChatRequest {
        messages: vec![message],
        ..ChatRequest::default()
    };
    let prepared = runner.prepare_prompt(&request).unwrap().unwrap();
    let prompt = prepared.tokens.clone();
    let context = prepared.context.clone();
    let other_prompt = tokens(runner, "List the first ten prime numbers.");
    const OUTPUT: usize = 4;

    let prefill = |state: &mut NemotronState, groups: usize, between: &mut dyn FnMut()| {
        runner.set_prompt_context(state, context.as_ref()).unwrap();
        let mut offset = 0;
        let mut pauses = 0;
        while offset < prompt.len() {
            let pass = TextPrefillPass {
                prompt: &prompt,
                offset,
                max_input_tokens: 2048,
                layer_groups: groups,
                ..TextPrefillPass::default()
            };
            let mut progress = runner.begin_prefill(state, pass).unwrap();
            loop {
                match progress {
                    TextPrefillProgress::Paused => {
                        pauses += 1;
                        between();
                        progress = runner.resume_prefill(state).unwrap();
                    }
                    TextPrefillProgress::Done(step) => {
                        offset += step.consumed_tokens;
                        break;
                    }
                    _ => panic!("no in-pass checkpoint was asked"),
                }
            }
        }
        pauses
    };
    let prefilled_other = || {
        let mut state = create_state();
        let mut offset = 0;
        while offset < other_prompt.len() {
            offset += runner
                .prefill(&mut state, &other_prompt, offset, 2048)
                .unwrap()
                .consumed_tokens;
        }
        state
    };

    let mut whole = create_state();
    assert_eq!(
        prefill(&mut whole, 1, &mut || {}),
        0,
        "an unsplit pass paused"
    );
    let mut sampler = greedy(&prompt);
    let whole_output: Output = (0..OUTPUT)
        .flat_map(|_| decode(runner, &mut whole, &mut sampler))
        .collect();
    drop(whole);
    let mut alone = prefilled_other();
    let mut sampler = greedy(&other_prompt);
    let alone_output: Output = (0..64)
        .flat_map(|_| decode(runner, &mut alone, &mut sampler))
        .collect();
    drop(alone);

    let mut other = prefilled_other();
    let mut other_sampler = greedy(&other_prompt);
    let mut other_output = Output::new();
    let mut split = create_state();
    let pauses = prefill(&mut split, 8, &mut || {
        if other_output.len() < alone_output.len() {
            other_output.extend(decode(runner, &mut other, &mut other_sampler));
        }
    });
    let mut sampler = greedy(&prompt);
    let split_output: Output = (0..OUTPUT)
        .flat_map(|_| decode(runner, &mut split, &mut sampler))
        .collect();
    let decoded = other_output.len();
    println!(
        "image prompt of {} tokens: {pauses} pauses, {decoded} tokens decoded beside it",
        prompt.len()
    );
    let ok = pauses > 0
        && split_output == whole_output
        && other_output[..] == alone_output[..decoded.min(alone_output.len())];
    println!("image prompt,{}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn sibling(trunk: &std::path::Path, name: String) -> PathBuf {
    trunk.with_file_name(name)
}

fn drafter_path(trunk: &std::path::Path) -> PathBuf {
    let stem = trunk.file_stem().unwrap().to_string_lossy().into_owned();
    std::env::var_os("GUFO_NEMOTRON_BOLT_DRAFTER")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| sibling(trunk, format!("{stem}-LiLiCorr.gguf")))
}

#[test]
fn cancelled_prefill_keeps_completed_steps() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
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
    let mut ok = true;
    for (mode, draft_tokens) in [("autoregressive", 0), ("lilicorr", 7)] {
        if draft_tokens != 0 {
            Arc::get_mut(&mut model)
                .expect("no runner holds the model")
                .load_drafter(&drafter_path(&trunk))
                .unwrap();
        }
        let runner =
            Arc::new(NemotronRunner::new(Arc::clone(&model), CONTEXT, draft_tokens, None).unwrap());
        let test = PrefillCancellationCase {
            // Three passes: two full 2,048-row ones and a tail.
            prompt: tokens(&runner, &ledger(330)),
            layer_groups: 4,
            ..PrefillCancellationCase::default()
        };
        let failures = check_prefill_cancellation(&runner, &test);
        for failure in &failures {
            eprintln!("{mode}: {failure}");
        }
        println!(
            "{mode},prefill_cancellation,{}",
            if failures.is_empty() { "PASS" } else { "FAIL" }
        );
        ok &= failures.is_empty();
    }
    assert!(
        ok,
        "a cancelled prefill lost a completed step or changed an output"
    );
}

#[test]
fn layered_prefill() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let trunk = common::trunk_path();
    let file = trunk.file_name().unwrap().to_string_lossy().into_owned();
    let drafter = drafter_path(&trunk);
    let projector = sibling(&trunk, format!("mmproj-{file}"));
    let mut model = Arc::new(
        Model::load(
            &trunk,
            ModelOptions {
                max_context: CONTEXT,
            },
        )
        .unwrap(),
    );
    let mut ok = check_yield_points(&model);
    ok &= conformance(
        "autoregressive",
        &Arc::new(NemotronRunner::new(Arc::clone(&model), CONTEXT, 0, None).unwrap()),
    );
    Arc::get_mut(&mut model)
        .expect("no runner holds the model")
        .load_drafter(&drafter)
        .unwrap();
    ok &= conformance(
        "lilicorr",
        &Arc::new(NemotronRunner::new(Arc::clone(&model), CONTEXT, 7, None).unwrap()),
    );
    let encoder =
        VisionEncoder::load(&projector, model.config(), VisionEncoderOptions::default()).unwrap();
    encoder.prepare().unwrap();
    let runner =
        NemotronRunner::new(Arc::clone(&model), CONTEXT, 7, Some(Arc::new(encoder))).unwrap();
    ok &= check_image(&runner);
    assert!(ok, "layered prefill differs from unsplit passes");
}
