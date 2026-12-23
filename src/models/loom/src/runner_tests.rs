//! Host-sampling behaviour of the Loom runner against the fake runtime
//! (upstream's `tests/runner_logits_test.cpp`): no GPU.

use std::sync::{Arc, Mutex};

use gufo_core::json;
use gufo_core::json_constraint::{JsonConstraint, TokenConstraint, ToolFormat, ToolSyntax};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs};
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ChatTool, DeviceStatus, InitialOutputState, OutputGrammar,
    TextExecutionPlanKind, TextModelRunner, TextRunnerDecode, TextRunnerState as _, ToolChoice,
};
use gufo_loom_embed::TextEmbed as _;

use crate::dialect::native_dialect_of;
use crate::fake::{self, EOS, FakeCheckpoint, FakeEmbed, FakeRuntime, Script, VOCABULARY, WIDTH};
use crate::model::{LoomOptions, SpeculativeBackend};
use crate::runner::{CopyGate, LoomRunner};
use crate::state::{LoomState, RowPool};

#[derive(Debug, Default)]
struct Run {
    tokens: Vec<u32>,
    logprobs: Vec<Option<TokenLogprobs>>,
    text: String,
    /// Per selection, as the server streams them.
    pieces: Vec<String>,
    stopped: bool,
    lookup: usize,
    lookup_accepted: usize,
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
        Self::build(runtime, logits, rows, chat, speculative_off, "")
    }

    /// [`Fixture::new`] whose llm_config.json also holds the top-level
    /// members `config` (JSON members without braces).
    fn with_config(
        runtime: &FakeRuntime,
        logits: bool,
        rows: usize,
        chat: &str,
        config: &str,
    ) -> Self {
        Self::build(runtime, logits, rows, Some(chat), false, config)
    }

    fn build(
        runtime: &FakeRuntime,
        logits: bool,
        rows: usize,
        chat: Option<&str>,
        speculative_off: bool,
        config: &str,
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
                    r#"{{"sdk":{{"hrx_loom":"{}"}},"chat":{chat}{}{config}}}"#,
                    gufo_loom_embed::HRX_LOOM,
                    if config.is_empty() { "" } else { "," }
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
                run.pieces.push(String::from_utf8_lossy(&selection.piece).into_owned());
                n += 1;
            }
            run.stopped = step.stop;
            run.lookup += step.lookup_tokens;
            run.lookup_accepted += step.lookup_accepted_tokens;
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

/// A failed epoch ends the model, a refused one does not (upstream's
/// `TestFailedModelIsLost`).
#[test]
fn a_failed_model_is_lost() {
    for refused in [true, false] {
        let runtime = runtime(Arc::new(peak));
        let f = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
        assert_eq!(f.runner.poll_device(), DeviceStatus::Usable, "a loaded model is usable");
        let mut state = f.state(0);
        f.start(&mut state, &default_request());
        // Loom checks a plan before it submits anything; other errors come
        // from submitted work (release builds keep only the status code).
        runtime.state().decode_error = if refused {
            "model.c:1340: INVALID_ARGUMENT; invalid text epoch span 0".into()
        } else {
            "UNKNOWN".into()
        };
        let mut sampler = SamplerState::new(greedy(), &[]).unwrap();
        let step = {
            let mut decodes =
                [TextRunnerDecode { state: &mut state, max_tokens: 8, sampler: &mut sampler }];
            f.runner.decode_batch(&mut decodes).unwrap().pop().unwrap()
        };
        assert!(step.is_err(), "the epoch failed");
        assert_eq!(
            f.runner.poll_device(),
            if refused { DeviceStatus::Usable } else { DeviceStatus::Lost },
            "{}",
            if refused { "a refused plan keeps the model" } else { "the model is lost" }
        );
    }
}

/// The package's rendering as text, and the prompt's token count
/// (upstream's `TestRenderAndCount`).
#[test]
fn render_and_count() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
    let request = default_request();
    let prepared = f.runner.prepare_prompt(&request).unwrap().unwrap();
    let text = f.runner.render_prompt(&request).unwrap().unwrap();
    assert!(text.starts_with("PROMPT:"), "the chat program's rendering: {text}");
    assert_eq!(
        f.runner.count_prompt_tokens(&request).unwrap(),
        Some(prepared.tokens.len()),
        "counted as prepared"
    );
}

/// The prefix new conversations share: the leading system turns, up to
/// where the first user turn's content starts; none without system turns or
/// tools (upstream's `TestSharedPrefix`).
#[test]
fn the_shared_prefix_ends_after_the_system_turns() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, false, 2, None);
    let request = ChatRequest::new(vec![
        ChatMessage::new(ChatRole::System, "Q7shared9 rules"),
        ChatMessage::new(ChatRole::User, "Hi there"),
    ]);
    let prompt = f.runner.prepare_prompt(&request).unwrap().unwrap();
    let shared = prompt.shared_prefix_tokens;
    assert!(
        shared > 0 && shared < prompt.cache_prefix_tokens,
        "between the system turn and the assistant framing: {shared}"
    );
    let head = String::from_utf8(f.runner.decode(&prompt.tokens[..shared]).unwrap()).unwrap();
    assert!(
        head.contains("Q7shared9 rules") && !head.contains("Hi there"),
        "it holds the system turn, not the user's: {head}"
    );
    let plain = ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "Q7shared9 Hi")]);
    assert_eq!(
        f.runner.prepare_prompt(&plain).unwrap().unwrap().shared_prefix_tokens,
        0,
        "no system turns and no tools: nothing shared"
    );
}

const DOC: &str = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi \
                   omicron pi rho sigma tau upsilon phi chi psi omega";

fn copy_request() -> ChatRequest {
    ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "Q7copy9")])
}

/// Copy drafts: a response repeating its prompt verifies copied proposals
/// in place of the drafter's, and the text is the model's own (upstream's
/// `TestCopyDrafts`).
#[test]
fn copy_drafts_verify_repeated_context() {
    for depth in [3, 0] {
        let runtime = runtime(Arc::new(peak));
        runtime.state().draft_depth = depth;
        runtime.state().copy_text = DOC.into();
        let f = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
        let request = copy_request();
        let base = f.runner.prepare_prompt(&request).unwrap().unwrap().tokens.len() as i32;
        // The model writes the document again, then stops.
        runtime.state().script = scripted(base, DOC);
        let run = f.generate(0, greedy(), 400, &request);
        assert_eq!(run.text, DOC, "the model's own text");
        if depth == 0 {
            assert_eq!(run.lookup, 0, "no drafter: nothing is verified");
            continue;
        }
        assert!(
            run.lookup > 0 && 2 * run.lookup_accepted > run.lookup,
            "copies are proposed and mostly kept: {} of {}",
            run.lookup_accepted,
            run.lookup
        );
    }
    // One batch: two rows that could copy their prompt's document, and a
    // third (another prompt, nothing to copy). While rows share an epoch none
    // copies (CopyGate); each row's text is what it writes alone.
    let runtime = runtime(Arc::new(peak));
    runtime.state().draft_depth = 3;
    runtime.state().copy_text = DOC.into();
    let f = Fixture::new(&runtime, false, 3, Some(HERMES_CHAT));
    let base = f.runner.prepare_prompt(&copy_request()).unwrap().unwrap().tokens.len() as i32;
    runtime.state().script = scripted(base, DOC);
    let requests = [copy_request(), copy_request(), default_request()];
    let alone = f.generate(2, greedy(), 150, &requests[2]).text;
    let mut states: Vec<_> = (0..3).map(|row| f.state(row)).collect();
    let mut samplers: Vec<_> = (0..3).map(|_| SamplerState::new(greedy(), &[]).unwrap()).collect();
    for (state, request) in states.iter_mut().zip(&requests) {
        f.start(state, request);
    }
    let mut texts = [String::new(), String::new(), String::new()];
    let mut left = [150; 3];
    let mut done = [false; 3];
    let mut copied = 0;
    for _ in 0..200 {
        let which: Vec<usize> = (0..3).filter(|&r| !done[r]).collect();
        if which.is_empty() {
            break;
        }
        let steps = {
            let mut decodes: Vec<_> = states
                .iter_mut()
                .zip(samplers.iter_mut())
                .enumerate()
                .filter(|(r, _)| !done[*r])
                .map(|(r, (state, sampler))| TextRunnerDecode {
                    state,
                    max_tokens: left[r],
                    sampler,
                })
                .collect();
            f.runner.decode_batch(&mut decodes).unwrap()
        };
        for (step, &r) in steps.into_iter().zip(&which) {
            let step = step.unwrap();
            if which.len() > 1 {
                copied += step.lookup_tokens;
            }
            for selection in &step.selections {
                samplers[r].accept(selection.token).unwrap();
                texts[r].push_str(&String::from_utf8_lossy(&selection.piece));
                left[r] -= 1;
            }
            done[r] = step.stop || left[r] == 0 || (step.selections.is_empty() && !step.stop);
        }
    }
    assert_eq!([texts[0].as_str(), texts[1].as_str()], [DOC, DOC], "copying rows in a batch");
    assert_eq!(texts[2], alone, "the drafter's row beside them");
    assert_eq!(copied, 0, "no copies beside other rows");
}

/// The copy gate: copies that make epochs slower back off, copies that make
/// them faster keep going, with short drafting runs to keep measuring
/// (upstream's `TestCopyGate`).
#[test]
fn the_copy_gate_keeps_copies_only_where_they_pay() {
    // Feeds `epochs` eligible epochs at width 2: copying epochs run at
    // `copy_rate` tokens/ms, the others at `plain_rate`. Returns how many
    // copied.
    let run = |gate: &mut CopyGate, copy_rate: f64, plain_rate: f64, epochs: usize| {
        let mut copied = 0;
        for _ in 0..epochs {
            let copy = gate.allow(2);
            copied += usize::from(copy);
            gate.observe(2, copy, if copy { copy_rate } else { plain_rate }, 1.0);
        }
        copied
    };
    let mut gate = CopyGate::default();
    let copied = run(&mut gate, 12.0, 10.0, 640);
    // Copying runs of 56 epochs between drafting runs of 8.
    assert!(copied >= 640 * 56 / 64 - 24, "faster copies keep copying: {copied}");
    let mut gate = CopyGate::default();
    let copied = run(&mut gate, 7.0, 10.0, 640);
    assert!(copied < 640 / 4, "slower copies back off: {copied}");
    assert!(run(&mut gate, 7.0, 10.0, 640) < 640 / 16, "and stay off while they keep losing");
    // Width 1 learns apart from width 2.
    let mut gate = CopyGate::default();
    run(&mut gate, 7.0, 10.0, 640);
    let mut alone = 0;
    for _ in 0..64 {
        let copy = gate.allow(1);
        alone += usize::from(copy);
        gate.observe(1, copy, if copy { 12.0 } else { 10.0 }, 1.0);
    }
    assert!(alone >= 48, "another width copies on its own measure: {alone}");
}

/// Kernels the compiler rejects at the sessions' span count: one retry with
/// a multiple of 8, and a model that loads (upstream's
/// `TestSpanCapacityRetry`).
#[test]
fn a_span_count_loom_cannot_compile_is_widened_once() {
    let runtime = runtime(Arc::new(peak));
    runtime.state().reject_spans_below = 8;
    let f = Fixture::new(&runtime, false, 4, Some(HERMES_CHAT));
    assert_eq!(runtime.state().opened_spans, 8, "reopened with room for 8 spans");
    assert_eq!(f.runner.model().info().rows, 4, "still four sessions");
    let fits = self::runtime(Arc::new(peak));
    fits.state().reject_spans_below = 2;
    let _f = Fixture::new(&fits, false, 2, Some(HERMES_CHAT));
    assert_eq!(fits.state().opened_spans, 2, "a span count that compiles stays");
}

#[derive(Clone, Copy, Debug)]
enum Parse {
    Call,
    None,
    Rejected,
    Truncated,
}

/// Parsed calls of any size reach the server; withheld text no call took
/// stays content (upstream's `TestParsedCallsWhole`).
#[test]
fn parsed_calls_whole_and_unparsed_text_as_content() {
    let plan = "ok <tool_call> spelled in prose.";
    // Larger than the 64 KiB first read.
    let big = "a".repeat(200_000);
    for parse in [Parse::Call, Parse::None, Parse::Rejected, Parse::Truncated] {
        let runtime = runtime(Arc::new(peak));
        runtime.state().withhold_calls = true;
        match parse {
            Parse::Rejected => {
                runtime.state().tools_error = "INVALID_ARGUMENT; no function name".into();
            }
            Parse::Call => {
                runtime.state().tools_json = format!(
                    r#"[{{"id":"c0","type":"function","function":{{"name":"write","arguments":"{{\"text\":\"{big}\"}}"}}}}]"#
                );
            }
            Parse::None | Parse::Truncated => {}
        }
        let f = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
        let request = default_request();
        let base = f.runner.prepare_prompt(&request).unwrap().unwrap().tokens.len() as i32;
        runtime.state().script = scripted(base, plan);
        let max_tokens = if matches!(parse, Parse::Truncated) { 20 } else { 200 };
        let run = f.generate(0, greedy(), max_tokens, &request);
        match parse {
            Parse::Call => {
                assert!(run.stopped, "the response ends at EOS");
                assert!(run.text.starts_with("ok "), "the content first");
                assert!(run.text.contains(&big), "the whole call: {} bytes", run.text.len());
                assert!(!run.text.contains("spelled"), "the parsed text stays out");
            }
            Parse::None | Parse::Rejected => {
                assert_eq!(run.text, plan, "{parse:?}: the withheld text as content");
            }
            // An unfinished call at the token limit is dropped, as before.
            Parse::Truncated => assert_eq!(run.text, "ok ", "a cut call stays out"),
        }
    }
}

/// llm_config's `extra_eos_ids` end a response, on the device and on the
/// host (upstream's `TestExtraStops`).
#[test]
fn extra_stops_end_a_response() {
    for logits in [false, true] {
        let free_run = {
            let runtime = runtime(Arc::new(peak));
            let f = Fixture::new(&runtime, logits, 2, Some(HERMES_CHAT));
            f.generate(0, greedy(), 24, &default_request()).tokens
        };
        assert_eq!(free_run.len(), 24);
        // The first token that does not appear before position 6 stops there.
        let at = (6..free_run.len())
            .find(|&at| !free_run[..at].contains(&free_run[at]))
            .expect("a token new after position 6");
        let stop = free_run[at];
        let runtime = runtime(Arc::new(peak));
        let f = Fixture::with_config(
            &runtime,
            logits,
            2,
            HERMES_CHAT,
            &format!(r#""extra_eos_ids":[{stop}]"#),
        );
        assert!(f.runner.is_stop_token(stop), "an extra stop is a stop token");
        let run = f.generate(0, greedy(), 24, &default_request());
        assert!(run.stopped, "the response stops");
        assert_eq!(
            run.tokens,
            free_run[..at],
            "{}: the same tokens up to the stop",
            if logits { "logits" } else { "device" }
        );
    }
}

/// tool_choice none renders no tools; the package would render them
/// anyway (upstream's `TestToolChoiceNone`).
#[test]
fn tool_choice_none_keeps_the_tools_out_of_the_prompt() {
    let runtime = runtime(Arc::new(peak));
    let f = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
    let mut request = weather_request(ToolChoice::Auto);
    request.messages = vec![ChatMessage::new(ChatRole::User, "Q7shared9")];
    let with_tools = f.runner.render_prompt(&request).unwrap().unwrap();
    assert!(with_tools.contains("get_weather"), "auto renders the tools: {with_tools}");
    request.tool_choice = ToolChoice::None;
    let without = f.runner.render_prompt(&request).unwrap().unwrap();
    assert!(
        !without.contains("get_weather") && !without.contains("tool_choice"),
        "none renders none: {without}"
    );
}

/// Under pool pressure the least recently used checkpoint goes first: a
/// prefix every request restores outlives ones captured after it
/// (upstream's `TestCheckpointRelease`).
#[test]
fn checkpoints_are_released_least_recently_used_first() {
    let runtime = runtime(Arc::new(peak));
    {
        let f = Fixture::new(&runtime, false, 2, Some(HERMES_CHAT));
        let mut inner = f.runner.model().lock();
        let (shared, first, second) =
            (FakeCheckpoint(0x10), FakeCheckpoint(0x20), FakeCheckpoint(0x30));
        let shared_id = inner.keep(shared);
        let first_id = inner.keep(first);
        inner.keep(second);
        assert_eq!(
            inner.checkpoints.use_checkpoint(shared_id),
            Some(&shared),
            "a restore finds it"
        );
        assert!(inner.release_least_recent());
        assert!(inner.release_least_recent());
        assert_eq!(runtime.state().released, [first, second], "captured-only checkpoints go first");
        assert_eq!(inner.checkpoints.use_checkpoint(first_id), None, "a released one misses");
        assert_eq!(
            inner.checkpoints.use_checkpoint(shared_id),
            Some(&shared),
            "the restored one stays"
        );
        assert!(inner.release_least_recent());
        assert!(!inner.release_least_recent(), "none left");
    }
    assert_eq!(runtime.state().released.len(), 3, "nothing is released twice at close");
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

/// A script where the model writes `plan` from prompt position `base` on,
/// then its stop token.
fn scripted(base: i32, plan: &str) -> Script {
    let plan = plan.as_bytes().to_vec();
    Arc::new(move |last, position, out: &mut [f32]| {
        peak(last, position, out);
        let Ok(index) = usize::try_from(position - base) else {
            return;
        };
        out[..fake::BYTES as usize].fill(-20.0);
        out[plan.get(index).map_or(EOS as usize, |&byte| usize::from(byte))] = 5.0;
    })
}

/// The index of the piece that completes `needle` in the streamed text.
fn streamed_at(run: &Run, needle: &str) -> usize {
    let mut streamed = String::new();
    for (i, piece) in run.pieces.iter().enumerate() {
        streamed.push_str(piece);
        if streamed.contains(needle) {
            return i;
        }
    }
    run.pieces.len()
}

/// The streamed text before the last piece, which carries what the end of
/// the response released.
fn before_last_piece(run: &Run) -> &str {
    let last = run.pieces.last().expect("a response");
    &run.text[..run.text.len() - last.len()]
}

/// The server's parser reads Hermes and Qwen calls as they stream
/// (upstream's `TestRawCalls`; the end-of-response markup is
/// `chat::tests::tool_markup_spells_qwen_where_its_tags_can`).
#[test]
fn raw_calls_stream_to_the_parser() {
    let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let qwen = r#"{"call_format":"qwen_xml","call_marker":"<tool_call>","think_open":"<think>\n","think_end":"</think>"}"#;
    for tools in [true, false] {
        let runtime = runtime(Arc::new(peak));
        runtime.state().withhold_calls = true;
        let f = Fixture::new(&runtime, false, 2, Some(qwen));
        assert_eq!(f.runner.tool_format(), ToolFormat::Qwen, "Qwen XML packages parse Qwen");
        assert!(f.runner.tool_dialect().is_none(), "a built-in dialect");
        let request = if tools { weather_request(ToolChoice::Auto) } else { default_request() };
        let base = f.runner.prepare_prompt(&request).unwrap().unwrap().tokens.len() as i32;
        runtime.state().script = scripted(base, &format!("ok {call}"));
        let run = f.generate(0, greedy(), 200, &request);
        if !tools {
            // Without tools the package's reader keeps its say: the call is
            // withheld to the end, where it stays text when no call parsed.
            assert_eq!(before_last_piece(&run), "ok ", "no tools, no raw calls: {}", run.text);
            continue;
        }
        assert_eq!(run.text, format!("ok {call}"), "the call once, raw");
        // The call's arguments arrive while the model writes them, not at
        // EOS.
        assert!(
            streamed_at(&run, "Paris") + 10 < run.pieces.len(),
            "arguments stream before the call ends"
        );
    }
    // Hermes: two calls with text between them, after content that ends in
    // the marker's first byte. Each call streams raw exactly once.
    let runtime = runtime(Arc::new(peak));
    runtime.state().withhold_calls = true;
    let f = Fixture::new(
        &runtime,
        false,
        2,
        Some(
            r#"{"call_format":"hermes","call_marker":"<tool_call>","think_open":"<think>\n","think_end":"</think>"}"#,
        ),
    );
    assert_eq!(f.runner.tool_format(), ToolFormat::Json, "Hermes packages parse JSON");
    let request = weather_request(ToolChoice::Auto);
    let hermes = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>";
    let plan = format!("x <{hermes}\nthen {hermes}");
    let base = f.runner.prepare_prompt(&request).unwrap().unwrap().tokens.len() as i32;
    runtime.state().script = scripted(base, &plan);
    let run = f.generate(0, greedy(), 300, &request);
    assert_eq!(run.text, plan, "both calls raw, the content intact");
}

/// A package's response: an Inkling 2 call's header streams raw only once
/// its invoke marker shows it is a call, and not inside reasoning (the
/// runner's side of upstream's `TestScannedInkling2`).
#[test]
fn inkling2_calls_stream_from_their_header() {
    let call = r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#;
    let thought = "<|message_model|><|content_thinking|>maybe \
                   <|message_model|>f<|content_invoke_tool_json|> later<|end_message|>";
    for tools in [true, false] {
        let runtime = runtime(Arc::new(peak));
        runtime.state().withhold_calls = true;
        runtime.state().call_marker = "<|message_model|>".into();
        let f = Fixture::new(
            &runtime,
            false,
            2,
            Some(
                r#"{"call_format":"inkling2","call_marker":"<|content_invoke_tool_json|>","think_open":"<|message_model|><|content_thinking|>","think_end":"<|end_message|>","thinking":"toggle"}"#,
            ),
        );
        assert_eq!(
            f.runner.tool_dialect().map(|d| d.id().to_owned()).as_deref(),
            Some("loom-inkling2"),
            "Inkling 2 packages parse their own dialect"
        );
        let request = if tools { weather_request(ToolChoice::Auto) } else { default_request() };
        let base = f.runner.prepare_prompt(&request).unwrap().unwrap().tokens.len() as i32;
        runtime.state().script = scripted(base, &format!("ok {thought}{call}{call}"));
        let run = f.generate(0, greedy(), 400, &request);
        if !tools {
            assert_eq!(before_last_piece(&run), "ok ", "no tools, no raw calls: {}", run.text);
            continue;
        }
        assert_eq!(
            run.text,
            format!("ok {call}{call}"),
            "both calls raw from their header, the thought not"
        );
        assert!(
            streamed_at(&run, "Paris") + 10 < run.pieces.len(),
            "arguments stream before the calls end"
        );
    }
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
    assert_eq!(
        run(2, 2, 0, &[]),
        [4, 4, 4, 4],
        "mixed, undrafted: hosted and device rows in one width-4 epoch"
    );
    assert_eq!(run(1, 1, 0, &[]), [2, 2], "one of each: one width-2 epoch");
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
        // Formats the server parses raw: the package's reader withholds
        // their calls.
        runtime.state().withhold_calls =
            matches!(format, "qwen_xml" | "hermes" | "gemma4" | "inkling2");
        runtime.state().call_marker = open.into();
        let f = Fixture::new(&runtime, true, 2, Some(chat));
        let scanned = match format {
            "gemma4" => Some("loom-gemma4"),
            "inkling2" => Some("loom-inkling2"),
            _ => None,
        };
        assert_eq!(f.runner.tool_dialect().map(|d| d.id().to_owned()).as_deref(), scanned);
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
