//! Host-sampling behaviour of the Loom runner against the fake runtime
//! (upstream's `tests/runner_logits_test.cpp`): no GPU.

use std::sync::{Arc, Mutex};

use gufo_core::json;
use gufo_core::json_constraint::{JsonConstraint, TokenConstraint, ToolFormat, ToolSyntax};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ChatTool, InitialOutputState, OutputGrammar,
    TextExecutionPlanKind, TextModelRunner, TextRunnerDecode, TextRunnerState as _, ToolChoice,
};
use gufo_loom_embed::TextEmbed as _;

use crate::dialect::native_dialect_of;
use crate::fake::{self, EOS, FakeEmbed, FakeRuntime, Script, VOCABULARY, WIDTH};
use crate::model::{LoomOptions, SpeculativeBackend};
use crate::runner::LoomRunner;
use crate::state::{LoomState, RowPool};

#[derive(Debug, Default)]
struct Run {
    tokens: Vec<u32>,
    logprobs: Vec<Option<TokenLogprobs>>,
    text: String,
    stopped: bool,
    epochs_host: usize,
    epochs_device: usize,
    exported: usize,
}

const QWEN_CHAT: &str = r#"{"call_format":"qwen_xml","think_open":"<think>\n","think_end":"</think>","thinking":"toggle"}"#;
/// The default dialect of the upstream fixture.
const HERMES_CHAT: &str = r#"{"call_format":"hermes"}"#;

struct Fixture {
    _dir: tempfile::TempDir,
    runtime: FakeRuntime,
    runner: LoomRunner<FakeEmbed>,
    pool: RowPool,
}

impl Fixture {
    /// A package with or without `llm.logits`; `chat` is the "chat" object
    /// of its llm_config.json, `None` for a package without one.
    fn new(runtime: &FakeRuntime, logits: bool, rows: usize, chat: Option<&str>) -> Self {
        Self::open(runtime, logits, rows, chat, false)
    }

    /// [`Fixture::new`], with `--speculative off` when `speculative_off`.
    fn open(
        runtime: &FakeRuntime,
        logits: bool,
        rows: usize,
        chat: Option<&str>,
        speculative_off: bool,
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        // A package without "llm.logits" samples on the device.
        std::fs::write(
            dir.path().join("model.json"),
            format!(
                r#"{{"schema_version":1,"programs":{{}},"services":{{"chat":{{"kind":"text"}}}},"variants":{{"v":{{"services":{{"chat":{{"config":{{"llm.card":true{}}}}}}}}}}}}}"#,
                if logits { r#","llm.logits":false"# } else { "" }
            ),
        )
        .unwrap();
        if let Some(chat) = chat {
            std::fs::write(
                dir.path().join("llm_config.json"),
                format!(
                    r#"{{"sdk":{{"hrx_loom":"{}"}},"chat":{chat}}}"#,
                    gufo_loom_embed::HRX_LOOM
                ),
            )
            .unwrap();
        }
        runtime.state().epochs.clear();
        let runner = LoomRunner::open(
            runtime,
            &LoomOptions {
                model_path: dir.path().to_string_lossy().into_owned(),
                sessions: rows,
                speculative_off,
                ..LoomOptions::default()
            },
        )
        .unwrap();
        Self {
            _dir: dir,
            runtime: runtime.clone(),
            runner,
            pool: Arc::new(Mutex::new(vec![false; rows])),
        }
    }

    fn state(&self, row: u32) -> LoomState<FakeEmbed> {
        let decoder = self.runner.model().lock().embed.decoder_open().unwrap();
        let mut state = LoomState::new(row, self.pool.clone(), decoder);
        state.set_stop_at_eos(true).unwrap();
        state
    }

    fn bind(&self, grammar: Arc<JsonConstraint>) -> Arc<TokenConstraint> {
        let vocabulary = Arc::new(self.runner.build_constraint_vocabulary().unwrap());
        Arc::new(TokenConstraint::new(grammar, vocabulary))
    }

    /// Prepares and prefills `request` on `state`.
    fn start(&self, state: &mut LoomState<FakeEmbed>, request: &ChatRequest) {
        let prepared = self.runner.prepare_prompt(request).unwrap().unwrap();
        self.runner.set_prompt_context(state, prepared.context.as_ref()).unwrap();
        let mut offset = 0;
        loop {
            let step = self.runner.prefill(state, &prepared.tokens, offset, 64).unwrap();
            offset += step.consumed_tokens;
            if step.decode_ready {
                break;
            }
        }
    }

    /// One request on `row`: prefill the prompt, then decode up to
    /// `max_tokens` the way the pool does (accept after each selection).
    fn generate(
        &self,
        row: u32,
        config: SamplingConfig,
        max_tokens: usize,
        request: &ChatRequest,
    ) -> Run {
        let mut state = self.state(row);
        self.start(&mut state, request);
        let before = self.runtime.state().epochs.len();
        let mut sampler = SamplerState::new(config, &[]).unwrap();
        let mut run = Run::default();
        let mut n = 0;
        while n < max_tokens && !run.stopped {
            let step = {
                let mut decodes = [TextRunnerDecode {
                    state: &mut state,
                    max_tokens: max_tokens - n,
                    sampler: &mut sampler,
                }];
                self.runner.decode_batch(&mut decodes).unwrap().pop().unwrap().unwrap()
            };
            for selection in &step.selections {
                sampler.accept(selection.token).unwrap();
                run.tokens.push(selection.token);
                run.logprobs.push(selection.logprobs.clone());
                run.text.push_str(&String::from_utf8_lossy(&selection.piece));
                n += 1;
            }
            run.stopped = step.stop;
            if step.selections.is_empty() && !step.stop {
                break;
            }
        }
        for epoch in &self.runtime.state().epochs[before..] {
            if epoch.host_tokens {
                run.epochs_host += 1;
            } else {
                run.epochs_device += 1;
            }
            run.exported += epoch.exported.iter().filter(|&&e| e).count();
        }
        run
    }
}

fn default_request() -> ChatRequest {
    ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "Hi")])
}

/// A sharp peak at a printable token that moves with the last token and the
/// position, then a smoother falloff; EOS never wins.
fn peak(last: i32, position: i32, out: &mut [f32]) {
    let target = (last * 7 + position * 3 + 11) % 90 + 32;
    for (v, value) in out.iter_mut().enumerate().take(fake::BYTES as usize) {
        let d = v as f32 - target as f32;
        *value = -0.05 * d * d;
    }
    out[EOS as usize] = -50.0;
}

fn runtime(script: Script) -> FakeRuntime {
    let runtime = FakeRuntime::default();
    runtime.state().script = script;
    runtime
}

fn greedy() -> SamplingConfig {
    SamplingConfig::default()
}

#[test]
fn the_device_path_is_unchanged_without_a_host_need() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let run = f.generate(0, greedy(), 8, &default_request());
    assert_eq!(run.tokens.len(), 8);
    assert_eq!(run.epochs_host, 0, "no host tokens");
    assert_eq!(run.exported, 0, "no logits downloaded");
    assert!(f.runner.model().logits().enabled);
}

/// `--speculative` is refused, not ignored, for a package without a
/// drafter; one with a drafter loads, and no speculation needs none
/// (upstream's `TestSpeculativeNeedsDrafter`).
#[test]
fn speculation_needs_a_drafter() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("model.json"),
        r#"{"schema_version":1,"programs":{},"services":{"chat":{"kind":"text"}},"variants":{"v":{"services":{"chat":{"config":{"llm.card":true,"llm.logits":false}}}}}}"#,
    )
    .unwrap();
    let create = |speculative: SpeculativeBackend, depth: u32| {
        let runtime = runtime(Arc::new(peak));
        runtime.state().draft_depth = depth;
        LoomRunner::open(
            &runtime,
            &LoomOptions {
                model_path: dir.path().to_string_lossy().into_owned(),
                speculative,
                ..LoomOptions::default()
            },
        )
        .map(drop)
        .map_err(|error| error.message().to_owned())
    };
    assert_eq!(
        create(SpeculativeBackend::Mtp, 0),
        Err("loom: --speculative mtp needs a drafter, and this package has none; give one with \
             --mtp-model"
            .to_owned())
    );
    let error = create(SpeculativeBackend::DFlash, 0).unwrap_err();
    assert!(error.contains("--speculative dflash2") && error.contains("--dflash-model"), "{error}");
    assert_eq!(create(SpeculativeBackend::Mtp, 4), Ok(()));
    assert_eq!(create(SpeculativeBackend::Disabled, 0), Ok(()));
}

/// `--speculative off`: a package with a drafter decodes undrafted epochs,
/// and no step reports a draft (upstream's `TestSpeculativeOff`).
#[test]
fn speculative_off_leaves_the_drafter_idle() {
    let runtime = runtime(Arc::new(peak));
    runtime.state().draft_depth = 3;
    let drafted = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
    assert_eq!(drafted.runner.model().draft_depth(), 3, "the package's drafter by default");
    let off = Fixture::open(&runtime, false, 2, Some(HERMES_CHAT), true);
    assert_eq!(off.runner.model().draft_depth(), 0, "off: no drafted step");
    let mut state = off.state(0);
    off.start(&mut state, &default_request());
    let mut sampler = SamplerState::new(greedy(), &[]).unwrap();
    for _ in 0..4 {
        let step = {
            let mut decodes =
                [TextRunnerDecode { state: &mut state, max_tokens: 8, sampler: &mut sampler }];
            off.runner.decode_batch(&mut decodes).unwrap().pop().unwrap().unwrap()
        };
        assert!(
            step.selections.len() == 1 && step.draft_rounds == 0 && step.draft_tokens == 0,
            "off: one undrafted token per step"
        );
        for selection in &step.selections {
            sampler.accept(selection.token).unwrap();
        }
    }
}

#[test]
fn logprobs_come_from_the_host_path() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let config = SamplingConfig { logprobs: Some(3), ..greedy() };
    let run = f.generate(0, config, 6, &default_request());
    assert_eq!(run.tokens.len(), 6);
    assert!(run.epochs_host >= 5, "host tokens used");
    for (token, logprobs) in run.tokens.iter().zip(&run.logprobs) {
        let logprobs = logprobs.as_ref().expect("logprobs present");
        assert_eq!(logprobs.selected.token, *token);
        assert_eq!(logprobs.top.len(), 3);
        assert_eq!(logprobs.top[0].token, logprobs.selected.token, "greedy is top-1");
        assert!(logprobs.selected.logprob <= 0.0);
        assert!(logprobs.top[0].logprob >= logprobs.top[1].logprob);
        assert!(logprobs.top[1].logprob >= logprobs.top[2].logprob);
    }
    // The same tokens as the device path (temperature 0).
    let reference = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let device = reference.generate(0, greedy(), 6, &default_request());
    assert_eq!(device.tokens, run.tokens, "host greedy == device greedy");
}

#[test]
fn the_host_applies_penalties() {
    // Two tokens nearly tied: 'A' slightly ahead of 'B' every step.
    let runtime = runtime(Arc::new(|_, _, out: &mut [f32]| {
        out[..fake::BYTES as usize].fill(-20.0);
        out[usize::from(b'A')] = 5.0;
        out[usize::from(b'B')] = 4.9;
        out[EOS as usize] = -50.0;
    }));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let device = f.generate(0, greedy(), 6, &default_request());
    assert!(device.tokens.iter().all(|&t| t == u32::from(b'A')));
    let config = SamplingConfig { repeat_penalty: 2.0, repeat_last_n: 64, ..greedy() };
    let host = f.generate(0, config, 6, &default_request());
    assert_eq!(host.tokens.len(), 6);
    assert_eq!(host.tokens[0], u32::from(b'A'));
    assert_eq!(host.tokens[1], u32::from(b'B'), "the penalty moves the second token");
    assert!(host.epochs_host >= 5);
}

#[test]
fn min_p_drops_unlikely_tokens() {
    let runtime = runtime(Arc::new(|_, _, out: &mut [f32]| {
        out[..fake::BYTES as usize].fill(-2.0);
        out[usize::from(b'A')] = 6.0;
        out[EOS as usize] = -50.0;
    }));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let config = SamplingConfig { temperature: 1.5, min_p: 0.5, seed: 11, ..greedy() };
    let run = f.generate(0, config.clone(), 12, &default_request());
    assert!(run.tokens.iter().all(|&t| t == u32::from(b'A')));
    let loose = SamplingConfig { min_p: 0.0, logprobs: Some(1), ..config };
    let run = f.generate(0, loose, 40, &default_request());
    assert!(run.tokens.iter().any(|&t| t != u32::from(b'A')));
}

#[test]
fn seeded_host_sampling_is_deterministic() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let config = SamplingConfig { temperature: 2.0, seed: 5, logprobs: Some(1), ..greedy() };
    let a = f.generate(0, config.clone(), 16, &default_request());
    let b = f.generate(0, config.clone(), 16, &default_request());
    assert_eq!(a.tokens, b.tokens);
    let c = f.generate(0, SamplingConfig { seed: 6, ..config }, 16, &default_request());
    assert_ne!(a.tokens, c.tokens);
}

#[test]
fn json_schemas_are_enforced_from_the_logits() {
    // The model prefers garbage letters; the grammar must win.
    let runtime = runtime(Arc::new(|last, position, out: &mut [f32]| {
        peak(last, position, out);
        out[EOS as usize] = 0.0;
    }));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let schema = json::parse_str(
        r#"{"type":"object","properties":{"city":{"type":"string"},"n":{"type":"integer"}},"required":["city","n"],"additionalProperties":false}"#,
    )
    .unwrap();
    let grammar = JsonConstraint::compile(&schema, true).unwrap();
    let config = SamplingConfig { constraint: Some(f.bind(grammar.clone())), ..greedy() };
    let run = f.generate(0, config, 200, &default_request());
    assert!(run.stopped, "the grammar completes and EOS ends: {}", run.text);
    let parsed = json::parse_str(&run.text).expect("output parses as JSON");
    assert!(parsed.contains("city") && parsed.contains("n"));
    assert!(run.epochs_host > 0);
    // Without logits the same request is served unconstrained.
    let g = Fixture::new(&runtime, false, 2, Some(QWEN_CHAT));
    let config = SamplingConfig { constraint: Some(g.bind(grammar)), ..greedy() };
    let plain = g.generate(0, config, 12, &default_request());
    assert_eq!(plain.epochs_host, 0, "device only without logits");
}

fn weather_request(choice: ToolChoice) -> ChatRequest {
    let mut request = default_request();
    request.tools.push(ChatTool {
        name: "get_weather".into(),
        parameters_json: r#"{"type":"object"}"#.into(),
        ..ChatTool::default()
    });
    request.tool_choice = choice;
    request
}

/// A call of `get_weather(city)`, required or automatic, in `syntax`, or
/// in the JSON envelope without one.
fn weather_grammar(syntax: Option<&ToolSyntax>, required: bool) -> Arc<JsonConstraint> {
    let params = json::parse_str(
        r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}"#,
    )
    .unwrap();
    let grammar = match syntax {
        Some(syntax) => {
            let arguments = JsonConstraint::tool_parameters_syntax(&params, true, syntax).unwrap();
            JsonConstraint::with_tools_syntax(
                None,
                vec![("get_weather".into(), arguments)],
                required,
                false,
                syntax,
            )
        }
        None => {
            let arguments =
                JsonConstraint::tool_parameters(&params, true, ToolFormat::Json).unwrap().unwrap();
            JsonConstraint::with_tools(
                None,
                vec![("get_weather".into(), arguments)],
                required,
                false,
                ToolFormat::Json,
            )
        }
    };
    grammar.unwrap().unwrap()
}

#[test]
fn a_required_tool_call_is_forced_in_the_native_syntax() {
    for (chat, call) in
        [(HERMES_CHAT, "\"name\": \"get_weather\""), (QWEN_CHAT, "<function=get_weather>")]
    {
        let runtime = runtime(Arc::new(peak));
        let f = Fixture::new(&runtime, true, 2, Some(chat));
        let syntax = f
            .runner
            .tool_grammar_syntax(&ChatRequest::default())
            .expect("the package has a native call grammar");
        let config = SamplingConfig {
            constraint: Some(f.bind(weather_grammar(Some(&syntax), true))),
            ..greedy()
        };
        let run = f.generate(0, config, 120, &weather_request(ToolChoice::Required));
        assert!(
            run.text.trim_start().starts_with("<tool_call>"),
            "starts with the call marker: {}",
            run.text
        );
        assert!(run.text.contains(call), "{}", run.text);
        assert!(run.epochs_host > 0);
    }
}

#[test]
fn automatic_tools_sample_on_the_device_until_the_call_starts() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(HERMES_CHAT));
    let syntax = f.runner.tool_grammar_syntax(&ChatRequest::default()).unwrap();
    let config = SamplingConfig {
        constraint: Some(f.bind(weather_grammar(Some(&syntax), false))),
        ..greedy()
    };
    let request = weather_request(ToolChoice::Auto);
    let prompt = f.runner.prepare_prompt(&request).unwrap().unwrap();
    let base = prompt.tokens.len() as i32;
    // The model writes "ok ", then the call marker; after it the script
    // keeps writing garbage that only the grammar can turn into a call.
    let plan = b"ok <tool_call>";
    runtime.state().script = Arc::new(move |last, position, out: &mut [f32]| {
        let index = position - base;
        peak(last, position, out);
        if (0..plan.len() as i32).contains(&index) {
            out[..fake::BYTES as usize].fill(-20.0);
            out[usize::from(plan[index as usize])] = 5.0;
        }
    });
    let run = f.generate(0, config, 60, &request);
    assert!(run.text.starts_with("ok <tool_call>"), "{}", run.text);
    assert!(run.epochs_device >= 1, "device epochs before the call");
    assert!(run.epochs_host >= 1, "host epochs once the grammar restricts");
    // After the marker the grammar owns the output: a name and arguments.
    assert!(run.text.contains("\"name\""), "{}", run.text);
}

#[test]
fn a_package_without_a_dialect_keeps_tool_grammars_off() {
    let runtime = runtime(Arc::new(peak));
    // No llm_config.json.
    let f = Fixture::new(&runtime, true, 2, None);
    assert!(!f.runner.native_tool_grammar());
    assert!(f.runner.tool_grammar_syntax(&ChatRequest::default()).is_none());
    let config =
        SamplingConfig { constraint: Some(f.bind(weather_grammar(None, true))), ..greedy() };
    let request = weather_request(ToolChoice::Required);
    let run = f.generate(0, config, 10, &request);
    assert_eq!(run.epochs_host, 0, "unconstrained: the device serves it");
    // The same package still honours logprobs on a tools request.
    let config = SamplingConfig { logprobs: Some(2), ..greedy() };
    assert!(f.generate(0, config, 4, &request).epochs_host > 0);
    // A reasoning close that is not </think> turns every grammar off.
    let runtime = runtime_with_close(Arc::new(peak), "<|end|>");
    let g = Fixture::new(&runtime, true, 2, None);
    let config =
        SamplingConfig { constraint: Some(g.bind(JsonConstraint::object().unwrap())), ..greedy() };
    assert_eq!(g.generate(0, config, 6, &default_request()).epochs_host, 0);
}

fn runtime_with_close(script: Script, close: &str) -> FakeRuntime {
    let runtime = runtime(script);
    runtime.state().reasoning_close = close.into();
    runtime
}

#[test]
fn hosted_and_device_rows_share_one_batch() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 3, Some(QWEN_CHAT));
    let mut states = [f.state(0), f.state(1)];
    let mut samplers = Vec::new();
    for (row, state) in states.iter_mut().enumerate() {
        f.start(state, &default_request());
        let config = SamplingConfig { logprobs: (row == 0).then_some(2), ..greedy() };
        samplers.push(SamplerState::new(config, &[]).unwrap());
    }
    let mut tokens = [Vec::new(), Vec::new()];
    for _ in 0..5 {
        let [s0, s1] = &mut states;
        let (p0, p1) = samplers.split_at_mut(1);
        let steps = {
            let mut decodes = [
                TextRunnerDecode { state: s0, max_tokens: 1, sampler: &mut p0[0] },
                TextRunnerDecode { state: s1, max_tokens: 1, sampler: &mut p1[0] },
            ];
            f.runner.decode_batch(&mut decodes).unwrap()
        };
        for (i, step) in steps.into_iter().enumerate() {
            for selection in step.unwrap().selections {
                samplers[i].accept(selection.token).unwrap();
                tokens[i].push(selection.token);
                assert_eq!(selection.logprobs.is_some(), i == 0, "logprobs only when hosted");
            }
        }
    }
    assert_eq!(tokens[0].len(), 5);
    assert_eq!(tokens[0], tokens[1], "same prompt, same greedy tokens");
}

/// Each row reports the native epoch it ran in (Gufo #1904): its width is
/// the rows that epoch submitted, never the whole batch, and a row that ran
/// no epoch keeps the serial default (upstream's `TestExecutionPlan`).
#[test]
fn each_row_reports_the_epoch_it_ran_in() {
    // Prefills `hosted` logprobs rows then `device` plain rows on a fresh
    // fixture; `depth` gives the package a drafter.
    let run = |hosted: usize, device: usize, depth: u32, budgets: &[usize]| -> Vec<usize> {
        let runtime = runtime(Arc::new(peak));
        runtime.state().draft_depth = depth;
        let n = hosted + device;
        let f = Fixture::new(&runtime, true, n, Some(HERMES_CHAT));
        let mut states: Vec<_> = (0..n as u32).map(|row| f.state(row)).collect();
        let mut samplers = Vec::new();
        for (row, state) in states.iter_mut().enumerate() {
            f.start(state, &default_request());
            let config = SamplingConfig { logprobs: (row < hosted).then_some(2), ..greedy() };
            samplers.push(SamplerState::new(config, &[]).unwrap());
        }
        let before = runtime.state().epochs.len();
        let steps = {
            let mut decodes: Vec<_> = states
                .iter_mut()
                .zip(&mut samplers)
                .enumerate()
                .map(|(row, (state, sampler))| TextRunnerDecode {
                    state,
                    max_tokens: budgets.get(row).copied().unwrap_or(4),
                    sampler,
                })
                .collect();
            f.runner.decode_batch(&mut decodes).unwrap()
        };
        let widths: Vec<usize> = steps
            .into_iter()
            .map(|step| {
                let plan = step.unwrap().execution_plan;
                assert_eq!(
                    plan.kind == TextExecutionPlanKind::Batched,
                    plan.physical_width > 1,
                    "batched exactly when wider than one"
                );
                plan.physical_width
            })
            .collect();
        // Every width is the size of a recorded epoch holding that row.
        let epochs = runtime.state().epochs[before..].to_vec();
        for (row, &width) in widths.iter().enumerate() {
            let holding: Vec<_> = epochs
                .iter()
                .filter(|epoch| !epoch.prefill && epoch.rows.contains(&(row as u32)))
                .collect();
            assert!(holding.len() <= 1, "one epoch per row");
            match holding.first() {
                Some(epoch) => assert_eq!(width, epoch.rows.len(), "width = epoch rows"),
                None => assert_eq!(width, 1, "no epoch: serial default"),
            }
        }
        widths
    };
    assert_eq!(run(0, 2, 0, &[]), [2, 2], "two device rows: one width-2 epoch");
    assert_eq!(run(2, 0, 0, &[]), [2, 2], "two hosted rows: one width-2 epoch");
    assert_eq!(run(2, 2, 0, &[]), [2, 2, 2, 2], "mixed: two width-2 epochs, not one of 4");
    assert_eq!(run(1, 1, 0, &[]), [1, 1], "one of each: two serial epochs");
    assert_eq!(
        run(0, 3, 0, &[4, 0, 4]),
        [2, 1, 2],
        "an exhausted row neither runs nor widens the others"
    );
    assert_eq!(run(0, 3, 3, &[]), [3, 3, 3], "drafted: width is rows, not depth");
    assert_eq!(run(1, 2, 3, &[]), [1, 2, 2], "drafted device epoch beside a host");
}

#[test]
fn select_and_advance_match_the_batch() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let config = SamplingConfig { logprobs: Some(2), ..greedy() };
    let batch = f.generate(0, config.clone(), 6, &default_request());
    let mut state = f.state(0);
    f.start(&mut state, &default_request());
    let mut sampler = SamplerState::new(config, &[]).unwrap();
    let mut tokens = Vec::new();
    for _ in 0..6 {
        let selection = f.runner.select_next(&mut state, &mut sampler).unwrap();
        assert!(!selection.stop);
        assert!(selection.logprobs.is_some());
        sampler.accept(selection.token).unwrap();
        tokens.push(selection.token);
        f.runner.advance(&mut state, selection.token).unwrap();
    }
    assert_eq!(tokens, batch.tokens, "select/advance == batch");
}

#[test]
fn the_reasoning_close_comes_from_the_template() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let close = f.runner.model().lock().close_tokens.clone();
    assert_eq!(close, b"</think>".map(i32::from));
    // The fake's prompt never ends inside reasoning.
    assert_eq!(f.runner.initial_output_state(&default_request()), InitialOutputState::Auto);
    let markers = f.runner.reasoning_grammar_markers(&default_request()).unwrap();
    assert_eq!((markers.start, markers.end), ("<think>\n", "</think>"));
}

#[test]
fn the_vocabulary_marks_the_stop_token() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, true, 2, Some(QWEN_CHAT));
    let vocabulary = f.runner.build_constraint_vocabulary().unwrap();
    assert_eq!(vocabulary.len(), VOCABULARY);
    let _ = WIDTH;
}

/// Whether `grammar` accepts all of `text`.
fn accepts(grammar: &JsonConstraint, text: &str) -> bool {
    let mut state = grammar.start().unwrap();
    for &byte in text.as_bytes() {
        match grammar.advance(&state, byte) {
            Ok(next) if !next.is_empty() => state = next,
            _ => return false,
        }
    }
    grammar.complete(&state)
}

/// The grammar of a required `get_weather(city)` call, built as the server
/// constrains a request.
fn required_call(syntax: &ToolSyntax) -> Arc<JsonConstraint> {
    let params = json::parse_str(
        r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}"#,
    )
    .unwrap();
    let arguments = JsonConstraint::tool_parameters_syntax(&params, false, syntax).unwrap();
    JsonConstraint::with_tools_syntax(
        None,
        vec![("get_weather".into(), arguments)],
        true,
        false,
        syntax,
    )
    .unwrap()
    .unwrap()
}

/// The native call syntax of every package dialect, from its
/// llm_config.json (upstream's `TestDialects`).
#[test]
fn dialects_follow_the_package() {
    let cases: [(&str, &str, &str, &str); 9] = [
        (
            "qwen_xml",
            r#"{"call_format":"qwen_xml","think_open":"<think>\n","think_end":"</think>","thinking":"toggle"}"#,
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>",
        ),
        (
            "hermes",
            r#"{"call_format":"hermes","think_open":"<think>\n","think_end":"</think>","thinking":"toggle"}"#,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "<tool_call>",
        ),
        (
            "glm",
            r#"{"call_format":"glm","think_open":"<think>","think_end":"</think>","thinking":"toggle"}"#,
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "<tool_call>",
        ),
        (
            "gemma4",
            r#"{"call_format":"gemma4","think_open":"<|channel>thought\n","think_end":"<channel|>","thinking":"toggle"}"#,
            "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
            "<|tool_call>",
        ),
        (
            "harmony",
            r#"{"call_format":"harmony","think_open":"<|channel|>analysis<|message|>","think_end":"<|end|>","thinking":"always"}"#,
            "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>",
            "<|channel|>commentary",
        ),
        (
            "json",
            r#"{"call_format":"json","call_arguments_key":"parameters","think_open":"","think_end":"</think>","thinking":"never"}"#,
            "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
            "{\"name\": \"",
        ),
        (
            "pythonic",
            r#"{"call_format":"pythonic","calls_open":"<|tool_call_start|>[","call_separator":", ","calls_close":"]<|tool_call_end|>","think_open":"<think>","think_end":"</think>","thinking":"always"}"#,
            "<|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|>",
            "<|tool_call_start|>[",
        ),
        (
            "inkling2",
            r#"{"call_format":"inkling2","call_marker":"<|content_invoke_tool_json|>","think_open":"<|message_model|><|content_thinking|>","think_end":"<|end_message|>","thinking":"toggle"}"#,
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
            "<|message_model|>",
        ),
        (
            "atem",
            r#"{"call_format":"atem","think_open":"<|start|>assistant to=self<|message|>","think_end":"<|start|>assistant to=user<|message|>","thinking":"always"}"#,
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            " to=",
        ),
    ];
    for (format, chat, example, open) in cases {
        // Automatic tool use stays on the device only where a lazy grammar
        // cannot tell a call from other output by its start.
        assert_eq!(
            native_dialect_of(&json::parse_str(chat).unwrap()).auto_on_device,
            format == "harmony" || format == "atem" || format == "inkling2",
            "{format}: auto tool use on the device"
        );
        let runtime = runtime(Arc::new(peak));
        let f = Fixture::new(&runtime, true, 2, Some(chat));
        let syntax = f
            .runner
            .tool_grammar_syntax(&ChatRequest::default())
            .unwrap_or_else(|| panic!("{format}: a native grammar exists"));
        let grammar = required_call(&syntax);
        assert!(accepts(&grammar, example), "{format}: the template's call");
        assert!(!accepts(&grammar, "Plain text."), "{format}: refuses prose");
        assert_eq!(syntax.open, open, "{format}");
        // The host sampler writes a call in the dialect's spelling from a
        // model that would write something else. After its first bytes the
        // script follows the template's call, so the run ends exactly when
        // the grammar says the call is complete.
        let config = SamplingConfig { constraint: Some(f.bind(grammar.clone())), ..greedy() };
        let request = weather_request(ToolChoice::Required);
        let base = f.runner.prepare_prompt(&request).unwrap().unwrap().tokens.len() as i32;
        let example_bytes = example.as_bytes().to_vec();
        runtime.state().script = Arc::new(move |last, position, out: &mut [f32]| {
            peak(last, position, out);
            let index = position - base;
            if index >= 6 && ((index - 6) as usize) < example_bytes.len() {
                out[..fake::BYTES as usize].fill(-20.0);
                out[usize::from(example_bytes[(index - 6) as usize])] = 5.0;
            } else if index >= 6 {
                out[EOS as usize] = 50.0;
            }
        });
        let run = f.generate(0, config, 400, &request);
        assert!(run.text.contains(open), "{format}: writes the call: {}", run.text);
        assert!(accepts(&grammar, &run.text), "{format}: complete: {}", run.text);
        assert!(run.stopped, "{format}: ends at the stop token");
        // Reasoning markers of the grammar are the model's own.
        let markers = f.runner.reasoning_grammar_markers(&request).unwrap();
        let mut with_format = request.clone();
        with_format.response_format = Some(OutputGrammar(JsonConstraint::object().unwrap()));
        let formatted = f.runner.reasoning_grammar_markers(&with_format).unwrap();
        match format {
            "harmony" => {
                assert_eq!(markers.start, "<|channel|>analysis<|message|>");
                assert_eq!(markers.end, "<|end|><|start|>assistant");
                assert_eq!(formatted.end, "<|end|><|start|>assistant<|channel|>final<|message|>");
            }
            "gemma4" => {
                assert_eq!((markers.start, markers.end), ("<|channel>thought\n", "<channel|>"));
            }
            "pythonic" => assert_eq!((markers.start, markers.end), ("<think>", "</think>")),
            "atem" => {
                // The prompt ends in <|start|>assistant: the output carries
                // the rest of the reasoning header, and reasoning ends where
                // the next header starts.
                assert_eq!(markers.start, " to=self<|message|>");
                assert_eq!(markers.end, "<|start|>assistant");
                assert_eq!(formatted.end, "<|start|>assistant to=user<|message|>");
            }
            "json" => assert!(markers.start.is_empty(), "a package that never reasons"),
            _ => {}
        }
    }
    // A package without tool calls has no grammar; its tool requests run on
    // the device, a response format still gets its grammar.
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(
        &runtime,
        true,
        2,
        Some(
            r#"{"call_format":"none","think_open":"<think>","think_end":"</think>","thinking":"toggle"}"#,
        ),
    );
    assert!(f.runner.tool_grammar_syntax(&ChatRequest::default()).is_none());
    let config =
        SamplingConfig { constraint: Some(f.bind(JsonConstraint::object().unwrap())), ..greedy() };
    let tools = f.generate(0, config.clone(), 6, &weather_request(ToolChoice::Auto));
    assert_eq!(tools.epochs_host, 0, "tools requests run on the device");
    assert!(f.generate(0, config, 6, &default_request()).epochs_host > 0);
}

/// Calls as the packages' templates render them (the text the model sees
/// in its history), with every kind of argument: each dialect's grammar
/// accepts them (upstream's `TestDialectRendering`).
#[test]
fn dialect_grammars_accept_the_templates_own_rendering() {
    let cases = [
        (
            r#"{"call_format":"hermes"}"#,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3, \"metric\": true, \"tags\": [\"a\", \"b\"], \"opts\": {\"x\": 1}}}\n</tool_call>",
        ),
        (
            r#"{"call_format":"qwen_xml"}"#,
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\",\"b\"]\n</parameter>\n<parameter=opts>\n{\"x\":1}\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            r#"{"call_format":"glm"}"#,
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>metric</arg_key><arg_value>true</arg_value><arg_key>tags</arg_key><arg_value>[\"a\",\"b\"]</arg_value><arg_key>opts</arg_key><arg_value>{\"x\":1}</arg_value></tool_call>",
        ),
        (
            r#"{"call_format":"json","call_arguments_key":"parameters"}"#,
            "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 3, \"metric\": true, \"tags\": [\"a\", \"b\"], \"opts\": {\"x\": 1}}}",
        ),
        (
            r#"{"call_format":"gemma4"}"#,
            "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,metric:true,opts:{x:1},tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>]}<tool_call|>",
        ),
        (
            r#"{"call_format":"harmony"}"#,
            "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\",\"days\":3,\"metric\":true,\"tags\":[\"a\",\"b\"],\"opts\":{\"x\":1}}<|call|>",
        ),
        // Python keyword arguments as the template prints them: strings
        // quoted with ', True/False, containers as tojson.
        (
            r#"{"call_format":"pythonic"}"#,
            "<|tool_call_start|>[get_weather(city='Paris', days=3, metric=True, tags=[\"a\", \"b\"], opts={\"x\": 1})]<|tool_call_end|>",
        ),
        // The same call with JSON spellings of the scalars, and compactly.
        (
            r#"{"call_format":"pythonic"}"#,
            "<|tool_call_start|>[get_weather(city=\"Paris\",days=3,metric=true,tags=[\"a\",\"b\"],opts={\"x\":1})]<|tool_call_end|>",
        ),
        // Optional parameters left out, the others in the schema's order.
        (
            r#"{"call_format":"pythonic"}"#,
            "<|tool_call_start|>[get_weather(city='Paris', metric=False)]<|tool_call_end|>",
        ),
        (
            r#"{"call_format":"atem"}"#,
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n<atem:parameter name=\"metric\">true</atem:parameter>\n<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n<atem:parameter name=\"opts\">{\"x\": 1}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        ),
    ];
    let params = json::parse_str(
        r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}},"required":["city"],"additionalProperties":false}"#,
    )
    .unwrap();
    for (chat, rendered) in cases {
        let dialect = native_dialect_of(&json::parse_str(chat).unwrap());
        let syntax = dialect.tools.expect("a native grammar");
        let arguments = JsonConstraint::tool_parameters_syntax(&params, false, &syntax).unwrap();
        let grammar = JsonConstraint::with_tools_syntax(
            None,
            vec![("get_weather".into(), arguments)],
            true,
            false,
            &syntax,
        )
        .unwrap()
        .unwrap();
        assert!(accepts(&grammar, rendered), "{}: {rendered}", dialect.call_format);
    }
}

/// Several calls in one turn, in each dialect's own joining: Python's one
/// list, Glimmer's messages, and a call that has no parameters (upstream's
/// `TestDialectParallelAndEdges`).
#[test]
fn dialect_parallel_calls_and_edges() {
    let params = json::parse_str(
        r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"],"additionalProperties":false}"#,
    )
    .unwrap();
    let none = json::parse_str(r#"{"type":"object","properties":{},"additionalProperties":false}"#)
        .unwrap();
    let build = |syntax: &ToolSyntax, parallel: bool, required: bool| {
        let tools = vec![
            (
                "get_weather".into(),
                JsonConstraint::tool_parameters_syntax(&params, false, syntax).unwrap(),
            ),
            (
                "get_time".into(),
                JsonConstraint::tool_parameters_syntax(&none, false, syntax).unwrap(),
            ),
        ];
        JsonConstraint::with_tools_syntax(None, tools, required, parallel, syntax).unwrap().unwrap()
    };
    let py = native_dialect_of(&json::parse_str(r#"{"call_format":"pythonic"}"#).unwrap())
        .tools
        .unwrap();
    let atem =
        native_dialect_of(&json::parse_str(r#"{"call_format":"atem"}"#).unwrap()).tools.unwrap();
    let list = |calls: &str| format!("<|tool_call_start|>[{calls}]<|tool_call_end|>");
    let one = build(&py, false, true);
    let many = build(&py, true, true);
    assert!(accepts(&many, &list("get_weather(city='Paris'), get_time()")));
    assert!(accepts(
        &many,
        &list("get_time(), get_weather(city='A', days=2, unit='c'), get_time()")
    ));
    assert!(accepts(&many, &list("get_weather(city='Paris')")));
    assert!(accepts(&many, &list("get_time()")));
    assert!(accepts(&many, &list("get_weather(city=\"it's\")")));
    assert!(!accepts(&one, &list("get_weather(city='Paris'), get_time()")));
    assert!(accepts(&one, &list("get_weather(city='Paris')")));
    for rejected in [
        list("get_weather(days=2)"),
        list("get_weather(city='Paris', color='red')"),
        list("get_weather(city='Paris', city='Rome')"),
        list("get_weather(city='Paris', unit='k')"),
        list("get_weather(city='Paris', days='3')"),
        list("get_other()"),
        "<|tool_call_start|>[get_weather(city='Paris')".to_owned(),
        "get_weather(city='Paris')".to_owned(),
        format!("{}Done.", list("get_weather(city='Paris')")),
    ] {
        assert!(!accepts(&many, &rejected), "pythonic: {rejected}");
    }
    // Strict tools need every argument written.
    let strict_params = json::parse_str(
        r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false}"#,
    )
    .unwrap();
    let strict = JsonConstraint::with_tools_syntax(
        None,
        vec![(
            "get_weather".into(),
            JsonConstraint::tool_parameters_syntax(&strict_params, true, &py).unwrap(),
        )],
        true,
        false,
        &py,
    )
    .unwrap()
    .unwrap();
    assert!(accepts(&strict, &list("get_weather(city='Paris', days=3)")));
    assert!(!accepts(&strict, &list("get_weather(city='Paris')")));
    // A property named by a keyword argument must be an identifier; best
    // effort falls back to any keywords.
    let odd = json::parse_str(
        r#"{"type":"object","properties":{"a-b":{"type":"string"}},"additionalProperties":false}"#,
    )
    .unwrap();
    assert!(JsonConstraint::tool_parameters_syntax(&odd, true, &py).is_err());
    let open = JsonConstraint::with_tools_syntax(
        None,
        vec![("f".into(), JsonConstraint::tool_parameters_syntax(&odd, false, &py).unwrap())],
        true,
        false,
        &py,
    )
    .unwrap()
    .unwrap();
    assert!(accepts(&open, &list("f(x=1, y='z')")));
    assert!(accepts(&open, &list("f()")));
    assert!(!accepts(&open, &list("f(1)")));

    let head =
        " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n";
    let weather = format!(
        "{head}<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    );
    let time = " to=get_time<|message|><atem:function_calls>\n<atem:invoke name=\"get_time\">\n</atem:invoke>\n</atem:function_calls>";
    let next = "<|eom|><|start|>assistant";
    let one = build(&atem, false, true);
    let many = build(&atem, true, true);
    assert!(accepts(&many, &weather));
    assert!(accepts(&many, time));
    assert!(accepts(&many, &format!("{weather}{next}{time}")));
    assert!(accepts(&many, &format!("{time}{next}{weather}{next}{time}")));
    assert!(!accepts(&one, &format!("{weather}{next}{time}")));
    assert!(!accepts(&many, &format!("{weather}{time}")));
    assert!(!accepts(
        &many,
        " to=get_time<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls>"
    ));
    assert!(!accepts(&many, " to=user<|message|>Hello"));
    assert!(!accepts(&many, &format!("{head}</atem:invoke>\n</atem:function_calls>")));
    assert!(!accepts(
        &many,
        &format!(
            "{head}<atem:parameter name=\"color\">red</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        )
    ));
    assert!(!accepts(&many, &format!("{weather}<|eot|>")));
    // Glimmer's call header starts like its answer header, so automatic tool
    // use is not constrained (it stays on the device).
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(
        &runtime,
        true,
        2,
        Some(
            r#"{"call_format":"atem","think_open":"<|start|>assistant to=self<|message|>","think_end":"<|start|>assistant to=user<|message|>","thinking":"always"}"#,
        ),
    );
    let config = SamplingConfig { constraint: Some(f.bind(build(&atem, true, false))), ..greedy() };
    let mut request = weather_request(ToolChoice::Auto);
    assert_eq!(
        f.generate(0, config, 6, &request).epochs_host,
        0,
        "atem: automatic tool use runs on the device"
    );
    request.tool_choice = ToolChoice::Required;
    let config = SamplingConfig { constraint: Some(f.bind(build(&atem, true, true))), ..greedy() };
    assert!(
        f.generate(0, config, 6, &request).epochs_host > 0,
        "atem: a required call is constrained"
    );
}
