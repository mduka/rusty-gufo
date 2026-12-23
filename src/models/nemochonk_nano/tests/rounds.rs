//! Rounds that draft against the C++ runner: the requests that
//! `tests/reference/rounds_dump.cpp` decodes, alone and together, must emit
//! the lines it wrote: every step's tokens, drafts and kept drafts, log
//! probabilities, and the random state after the last. Greedy requests emit
//! the same tokens in one-token steps, and a grammar's too.
//!
//! `cargo test --profile gpu-test -p gufo-nemochonk-nano --features
//! gpu,models --test rounds`, with `GUFO_NEMOCHONK_NANO_MODEL`,
//! `GUFO_NEMOCHONK_NANO_MTP_MODEL` and `GUFO_NEMOCHONK_NANO_FIXTURES`, whose
//! `engine` directory holds `ids.txt` and `rounds.txt`. A missing model,
//! device or fixture fails: none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use gufo_cache::Adapter;
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprob};
use gufo_core::text::{TextDecodeStep, TextModelRunner, TextRunnerDecode, TextRunnerState, Token};
use gufo_engine_runner::testing::{Guard, check_constrained_steps, sync};
use gufo_engine_runner::{EngineSlot, InventoryAdapter};
use gufo_nemochonk_nano::runner::{NemoChonkEngine, NemoChonkRunner, RunnerOptions, load};

const CONTEXT: usize = 8192;
const TOKENS: usize = 96;

fn path(name: &str) -> PathBuf {
    let value = std::env::var_os(name).filter(|value| !value.is_empty());
    value.unwrap_or_else(|| panic!("{name} must be set for this test")).into()
}

fn fixture(name: &str) -> String {
    let path = path("GUFO_NEMOCHONK_NANO_FIXTURES").join("engine").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

type Request = (Vec<Token>, SamplingConfig);

struct Lane {
    slot: EngineSlot<NemoChonkEngine>,
    sampler: SamplerState,
    tokens: Vec<Token>,
    done: bool,
}

impl Lane {
    fn take(&mut self, at: usize, step: &TextDecodeStep, out: &mut String) {
        write!(out, "{at}: {}/{}", step.draft_accepted_tokens, step.draft_tokens).unwrap();
        for selection in &step.selections {
            write!(out, " {}", selection.token).unwrap();
            if let Some(logprobs) = &selection.logprobs {
                let entry = |e: &TokenLogprob| format!("{}:{:016x}", e.token, e.logprob.to_bits());
                let entries: Vec<String> =
                    std::iter::once(&logprobs.selected).chain(&logprobs.top).map(entry).collect();
                write!(out, " ({})", entries.join(" ")).unwrap();
            }
            self.sampler.accept(selection.token).unwrap();
            self.tokens.push(selection.token);
        }
        out.push_str(if step.stop { " stop\n" } else { "\n" });
        self.done = step.stop || self.tokens.len() >= TOKENS;
    }
}

struct Rounds {
    runner: NemoChonkRunner,
    adapter: InventoryAdapter<NemoChonkEngine>,
    guard: Arc<Guard>,
    reference: String,
    failures: Vec<String>,
}

impl Rounds {
    fn lane(&self, (prompt, config): &Request) -> Lane {
        let mut slot = self.adapter.create_slot(self.guard.clone()).unwrap();
        slot.set_stop_at_eos(false).unwrap();
        sync(&self.runner, &mut slot, prompt);
        self.runner.reconcile_state(&mut slot, prompt.len()).unwrap();
        let sampler = SamplerState::new(config.clone(), prompt).unwrap();
        Lane { slot, sampler, tokens: Vec::new(), done: false }
    }

    /// The requests decode together, each step in one call for those not
    /// done; a greedy one emits what it does in one-token steps.
    fn run(&mut self, name: &str, requests: &[Request]) {
        let mut out = format!("== {name}\n");
        let mut lanes: Vec<Lane> = requests.iter().map(|request| self.lane(request)).collect();
        let (mut drafted, mut accepted) = (0, 0);
        loop {
            let mut decodes = Vec::new();
            let mut at = Vec::new();
            for (i, lane) in lanes.iter_mut().enumerate().filter(|(_, lane)| !lane.done) {
                let max_tokens = TOKENS - lane.tokens.len();
                let sampler = &mut lane.sampler;
                decodes.push(TextRunnerDecode { state: &mut lane.slot, max_tokens, sampler });
                at.push(i);
            }
            let steps: Vec<TextDecodeStep> = match decodes.as_mut_slice() {
                [] => break,
                [only] => {
                    vec![
                        self.runner.decode_step(only.state, only.max_tokens, only.sampler).unwrap(),
                    ]
                }
                several => {
                    let steps = self.runner.decode_batch(several).unwrap();
                    steps.into_iter().map(Result::unwrap).collect()
                }
            };
            for (i, step) in at.into_iter().zip(steps) {
                drafted += step.draft_tokens;
                accepted += step.draft_accepted_tokens;
                lanes[i].take(i, &step, &mut out);
            }
        }
        for (i, lane) in lanes.iter().enumerate() {
            writeln!(out, "{i}: rng {:016x}", lane.sampler.rng_state()).unwrap();
        }
        let start = self.reference.find(&format!("== {name}\n")).expect("scenario");
        let expected = self.reference[start..].lines();
        let differs = out.lines().zip(expected).position(|(ours, theirs)| ours != theirs);
        if let Some(at) = differs {
            let theirs = self.reference[start..].lines().nth(at).unwrap();
            let ours = out.lines().nth(at).unwrap();
            self.failures.push(format!("{name}, line {at}:\n  {ours}\n  C++ {theirs}"));
        }
        println!("{name}: {accepted} of {drafted} drafts kept, first difference {differs:?}");
        for (i, (lane, request)) in lanes.iter().zip(requests).enumerate() {
            if request.1.temperature == 0.0
                && self.one_by_one(request, lane.tokens.len()) != lane.tokens
            {
                self.failures.push(format!("{name}, lane {i}: one-token steps differ"));
            }
        }
    }

    fn one_by_one(&self, request: &Request, count: usize) -> Vec<Token> {
        let mut lane = self.lane(request);
        while lane.tokens.len() < count {
            let step = self.runner.decode_step(&mut lane.slot, 1, &mut lane.sampler).unwrap();
            assert!(!step.stop && step.draft_tokens == 0, "a one-token step drafted or stopped");
            lane.take(0, &step, &mut String::new());
        }
        lane.tokens
    }
}

#[test]
fn rounds_match_cpp_and_one_token_steps() {
    let options = RunnerOptions {
        model_path: path("GUFO_NEMOCHONK_NANO_MODEL"),
        mtp_model_path: Some(path("GUFO_NEMOCHONK_NANO_MTP_MODEL")),
        max_context: CONTEXT as u32,
        max_draft_tokens: 7,
        ..RunnerOptions::default()
    };
    let ids: Vec<Token> = fixture("ids.txt").lines().map(|line| line.parse().unwrap()).collect();
    let text = |from: usize, count: usize| ids[from..from + count].to_vec();
    // Its end occurred before: lookups draft.
    let repeated = [text(30_000, 600), text(30_000, 300)].concat();

    let runner = load(&options).unwrap();
    let adapter = InventoryAdapter::new(Arc::clone(runner.engine()), b"rounds".to_vec()).unwrap();
    let mut rounds = Rounds {
        runner,
        adapter,
        guard: Arc::new(Guard::default()),
        reference: fixture("rounds.txt"),
        failures: Vec::new(),
    };

    // Seeded: a greedy request leaves its random state alone.
    let greedy = || SamplingConfig { seed: 0, ..SamplingConfig::default() };
    let sampled =
        |seed| SamplingConfig { temperature: 1.0, min_p: 0.005, seed, ..SamplingConfig::default() };
    let filtered = SamplingConfig {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.0,
        presence_penalty: 0.5,
        ..sampled(3)
    };
    let penalized = SamplingConfig { repeat_penalty: 1.1, frequency_penalty: 0.2, ..greedy() };
    let observed = || SamplingConfig { logprobs: Some(3), ..greedy() };
    let observed_sampled = SamplingConfig { logprobs: Some(1), ..sampled(4) };

    rounds.run("greedy", &[(text(0, 1200), greedy())]);
    rounds.run("greedy 2", &[(text(5000, 700), greedy())]);
    rounds.run("greedy repeated", &[(repeated.clone(), greedy())]);
    rounds.run("sampled", &[(text(0, 1200), sampled(1))]);
    rounds.run("sampled 2", &[(text(20_000, 2500), sampled(2))]);
    rounds.run("sampled repeated", &[(repeated.clone(), sampled(5))]);
    rounds.run("filtered", &[(text(5000, 700), filtered)]);
    rounds.run("penalized", &[(text(5000, 700), penalized)]);
    rounds.run("observed", &[(text(0, 1200), observed())]);
    rounds.run("observed sampled", &[(text(0, 1200), observed_sampled)]);
    rounds.run("context end", &[(text(8000, CONTEXT - 21), greedy())]);
    let pair = [(text(0, 1200), greedy()), (text(20_000, 2500), sampled(2))];
    rounds.run("pair", &pair);
    rounds.run("repeated pair", &[(repeated.clone(), sampled(5)), (repeated, greedy())]);
    let [first, second] = pair;
    rounds.run("three", &[first, second, (text(5000, 700), observed())]);
    assert!(rounds.failures.is_empty(), "{}", rounds.failures.join("\n"));

    check_constrained_steps(&rounds.runner, &rounds.adapter, 16, 48);
}
