//! `ScheduledBackend`, the facade half of the C++ `InferenceBackend`, over a
//! runner that echoes its prompt.

mod fake_cache;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gufo_cache::ResourceLedger;
use gufo_cache::testing::FakeAdapter;

use gufo_core::json_constraint::{
    ConstraintVocabulary, JsonConstraint, Piece, TokenConstraint, ToolFormat, ToolSyntax,
    ValueSyntax,
};
use gufo_core::sampling::{ReasoningBudget, SamplingConfig, SamplingOverrides, TextModelPreset};
use gufo_core::text::{
    CancellationCheck, ChatMessage, ChatRequest, ChatRole, ChatTool, ComponentCacheResources,
    DialectScan, ErrorKind, InitialOutputState, NoPromptContext, OutputGrammar, ReasoningMarkup,
    ReasoningOptions, ReasoningTags, Result, Sampler, TextDecodeSelection, TextExecutionPlan,
    TextModelRunner, TextPrefillStep, TextRunnerDescriptor, TextRunnerResourceClaim,
    TextRunnerState, TextSchedulingProfile, Token, ToolCall, ToolChoice, ToolDialect,
};
use gufo_serve::backend::{self, FinishReason, TextGenerationBackend, TokenPiece};
use gufo_serve::generation_parse::{
    GeneratedCall, dialect_generation_markup, parse_generated_text, parse_setup,
};
use gufo_serve::pool::TextRunnerPool;
use gufo_serve::sched::PREFILL_UNIT_TOKENS;
use gufo_serve::scheduled_backend::{self, ScheduledBackend};
use gufo_serve::scheduler::TextSchedulerPolicy;
use gufo_serve::tool_dialects::Dialect;

use fake_cache::{
    FakeCacheOptions, ObservedAdapter, ObservedSlot, Observer, SlotFields,
    make_fake_cache_resources,
};

/// Generates its prompt back, one byte per token, then stops. The prompt is
/// the messages' content with their server framing.
struct EchoRunner {
    tool_format: ToolFormat,
    /// The runner's own dialect ([`TextModelRunner::tool_dialect`]).
    dialect: Option<&'static dyn ToolDialect>,
    /// The call syntax grammars constrain, beside the published format.
    grammar_syntax: Option<ToolSyntax>,
    /// Output starts in reasoning, and `<think>`, `</think>` and `\n</think>`
    /// are control tokens 300, 301 and [10, 301].
    reasoning: bool,
    /// Output starts automatically and may open its reasoning itself, as
    /// Gemma 4's thought channel ([`ReasoningMarkup::model_opens`]), with the
    /// control tokens of `reasoning`.
    opens: bool,
    /// Output starts as content after reasoning the prompt closed
    /// ([`InitialOutputState::ContentAfterReasoning`]), with the control
    /// tokens of `reasoning`.
    after_reasoning: bool,
    /// Pieces normalize a native reasoning markup, as Loom's output reader
    /// does: the tokens `[` and `]` emit `<think>` and `</think>`, while
    /// decoding them gives the raw bytes; the pieces are exact incremental
    /// text.
    normalize: bool,
    /// The reasoning budget of the last sampler created.
    budget: Mutex<Option<Arc<ReasoningBudget>>>,
    /// The grammar of the last sampler created.
    constraint: Mutex<Option<Arc<TokenConstraint>>>,
    /// The parser's reasoning markup, instead of `<think>` and `</think>`.
    markup: Option<ReasoningMarkup>,
    /// The reasoning markers the model writes, when they differ from the
    /// parser's ([`TextModelRunner::reasoning_grammar_markers`]).
    grammar_markers: Option<ReasoningMarkup>,
    /// No request turns the model's reasoning off
    /// ([`TextModelRunner::reasoning_room_when_off`]).
    room_when_off: bool,
    /// Content may open further thoughts
    /// ([`TextModelRunner::reasoning_repeats`]).
    repeats: bool,
    /// The prompt spells `<think>` and `</think>` as the control tokens 300
    /// and 301, as a chat template renders a history turn's thoughts.
    prompt_controls: bool,
}

impl Default for EchoRunner {
    fn default() -> Self {
        Self {
            tool_format: ToolFormat::Json,
            dialect: None,
            grammar_syntax: None,
            reasoning: false,
            opens: false,
            after_reasoning: false,
            normalize: false,
            budget: Mutex::new(None),
            constraint: Mutex::new(None),
            markup: None,
            grammar_markers: None,
            room_when_off: false,
            repeats: false,
            prompt_controls: false,
        }
    }
}

/// The prompt being echoed and the bytes generated so far; the slot's rows
/// are the executed tokens.
#[derive(Default)]
struct EchoFields {
    prompt: Vec<Token>,
    generated: usize,
}

impl SlotFields for EchoFields {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

type EchoState = ObservedSlot<EchoFields>;

impl TextRunnerState for EchoState {
    fn invalidate(&mut self) {
        let _ = ObservedSlot::invalidate(self);
        self.fields.reset();
    }
}

struct Unobserved;

impl Observer for Unobserved {}

#[derive(Clone)]
struct NoSampler;

impl Sampler for NoSampler {
    fn accept(&mut self, _: Token) {}
}

impl TextModelRunner for EchoRunner {
    type State = EchoState;
    type Sampler = NoSampler;
    type PromptContext = NoPromptContext;

    /// One unsplit pass of the scheduler's prompt unit beside decoders.
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: PREFILL_UNIT_TOKENS,
            ..TextSchedulingProfile::default()
        }
    }

    fn descriptor(&self) -> TextRunnerDescriptor {
        let mut descriptor = TextRunnerDescriptor {
            model_id: "echo".into(),
            state_abi: "echo-v1".into(),
            max_context: 1024,
            ..TextRunnerDescriptor::default()
        };
        descriptor.capabilities.incremental_text_is_exact = self.normalize;
        descriptor
    }

    /// The component cache needs a RAM budget for its slots' metadata.
    fn resource_claim(&self) -> TextRunnerResourceClaim {
        TextRunnerResourceClaim {
            retained_snapshot_capacity_bytes: Some(1 << 25),
            ..TextRunnerResourceClaim::default()
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        vec![TextExecutionPlan::SERIAL]
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        if !self.prompt_controls {
            return Ok(text.bytes().map(Token::from).collect());
        }
        let mut tokens = Vec::new();
        let mut rest = text.as_bytes();
        while let [byte, tail @ ..] = rest {
            if let Some(after) = rest.strip_prefix(b"<think>") {
                tokens.push(300);
                rest = after;
            } else if let Some(after) = rest.strip_prefix(b"</think>") {
                tokens.push(301);
                rest = after;
            } else {
                tokens.push(Token::from(*byte));
                rest = tail;
            }
        }
        Ok(tokens)
    }

    fn tokenize_control(&self, text: &str) -> Result<Vec<Token>> {
        let control = self.reasoning || self.opens || self.after_reasoning;
        Ok(match text {
            "<think>" if control => vec![300],
            "</think>" if control => vec![301],
            "\n</think>" if control => vec![10, 301],
            _ => self.tokenize(text)?,
        })
    }

    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags { forced_end: "\n</think>", ..ReasoningTags::default() }
    }

    fn reasoning_markup(&self) -> ReasoningMarkup {
        self.markup
            .unwrap_or(ReasoningMarkup { model_opens: self.opens, ..ReasoningMarkup::default() })
    }

    fn reasoning_grammar_markers(&self, _: &ChatRequest) -> Option<ReasoningMarkup> {
        self.grammar_markers
    }

    fn reasoning_room_when_off(&self) -> bool {
        self.room_when_off
    }

    fn reasoning_repeats(&self) -> bool {
        self.repeats
    }

    fn initial_output_state(&self, _: &ChatRequest) -> InitialOutputState {
        if self.reasoning {
            InitialOutputState::Reasoning
        } else if self.opens {
            InitialOutputState::Auto
        } else if self.after_reasoning {
            InitialOutputState::ContentAfterReasoning
        } else {
            InitialOutputState::Content
        }
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        if request.messages.is_empty() {
            return Ok(None);
        }
        let text: String =
            request.messages.iter().map(|m| format!("{}{}", m.content, m.framing_suffix)).collect();
        self.tokenize(&text).map(Some)
    }

    fn tool_format(&self) -> ToolFormat {
        self.tool_format
    }

    fn tool_dialect(&self) -> Option<&'static dyn ToolDialect> {
        self.dialect
    }

    fn tool_grammar_syntax(&self, _: &ChatRequest) -> Option<ToolSyntax> {
        self.grammar_syntax.clone()
    }

    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        ConstraintVocabulary::new(256, |token| Ok(Piece { text: vec![token as u8], stop: false }))
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        Ok(tokens.iter().map(|&t| t as u8).collect())
    }

    fn create_cache_resources(
        &self,
        ledger: &ResourceLedger,
        _ram_bytes: usize,
    ) -> Result<ComponentCacheResources<EchoState>> {
        let adapter =
            ObservedAdapter::<EchoFields>::new(FakeAdapter::new(64), Arc::new(Unobserved));
        Ok(make_fake_cache_resources(
            ledger,
            Arc::new(adapter),
            FakeCacheOptions {
                private_blocks: 64,
                row_backing_bytes: 1024,
                total_row_bytes: 1 << 20,
                ..FakeCacheOptions::default()
            },
        )?)
    }

    /// A restored checkpoint is a prompt prefix.
    fn reconcile_state(&self, state: &mut EchoState, _position: usize) -> Result<()> {
        state.fields.prompt = state.target();
        state.fields.generated = 0;
        Ok(())
    }

    fn create_sampler(&self, config: &SamplingConfig, _: &[Token]) -> Result<NoSampler> {
        *self.budget.lock().expect("budget") = config.reasoning_budget.clone();
        *self.constraint.lock().expect("constraint") = config.constraint.clone();
        Ok(NoSampler)
    }

    fn prefill(
        &self,
        state: &mut EchoState,
        prompt: &[Token],
        offset: usize,
        _: usize,
    ) -> Result<TextPrefillStep> {
        state.append(&prompt[offset..])?;
        state.fields.prompt = prompt.to_vec();
        state.fields.generated = 0;
        Ok(TextPrefillStep { consumed_tokens: prompt.len() - offset, decode_ready: true })
    }

    fn select_next(&self, state: &mut EchoState, _: &mut NoSampler) -> Result<TextDecodeSelection> {
        let Some(&token) = state.fields.prompt.get(state.fields.generated) else {
            return Ok(TextDecodeSelection { stop: true, ..TextDecodeSelection::default() });
        };
        let piece = match token as u8 {
            b'[' if self.normalize => b"<think>".to_vec(),
            b']' if self.normalize => b"</think>".to_vec(),
            byte => vec![byte],
        };
        Ok(TextDecodeSelection { stop: false, token, piece, logprobs: None })
    }

    fn advance(&self, state: &mut EchoState, token: Token) -> Result<()> {
        state.append(&[token])?;
        state.fields.generated += 1;
        Ok(())
    }

    fn checkpoint_position(&self, state: &EchoState) -> Result<usize> {
        Ok(state.fields.prompt.len() + state.fields.generated)
    }
}

fn backend() -> ScheduledBackend<EchoRunner> {
    backend_over(EchoRunner::default())
}

fn backend_over(runner: EchoRunner) -> ScheduledBackend<EchoRunner> {
    let pool = Arc::new(TextRunnerPool::new(Arc::new(runner), 1, None).expect("pool"));
    ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend")
}

fn chat(text: &str) -> ChatRequest {
    ChatRequest {
        client_id: "client".into(),
        ..ChatRequest::new(vec![ChatMessage::new(ChatRole::User, text)])
    }
}

#[test]
fn settings_follow_the_cpp_setters() {
    let backend = backend();
    assert!(backend.ready());
    assert_eq!(backend.model_id(), "echo");
    backend.set_model_ids(Vec::new());
    assert_eq!(backend.model_id(), "echo");
    backend.set_model_ids(vec!["served".into()]);
    assert_eq!(backend.model_id(), "served");

    let sampling = SamplingConfig::with_temperature(0.5);
    backend.set_sampling_defaults(64, &sampling, SamplingOverrides::ALL).expect("valid");
    assert_eq!(backend.sampling_defaults().max_tokens, 64);
    assert_eq!(backend.sampling_defaults().sampling, sampling);
    assert_eq!(backend.sampling_defaults().resolve(Some(false)), sampling);
    // A model preset fills the fields the operator left unset.
    backend.set_sampling_preset(TextModelPreset::Qwen38);
    backend
        .set_sampling_defaults(
            64,
            &sampling,
            SamplingOverrides { temperature: true, ..SamplingOverrides::default() },
        )
        .expect("valid");
    let direct = backend.sampling_defaults().resolve(Some(false));
    assert_eq!((direct.temperature, direct.top_p, direct.top_k), (0.5, 0.8, 20));
    let thinking = backend.sampling_defaults().resolve(None);
    assert_eq!((thinking.temperature, thinking.top_p), (0.5, 0.95));
    backend.set_sampling_preset(TextModelPreset::Unspecified);
    let invalid = SamplingConfig { top_p: 2.0, ..SamplingConfig::default() };
    let error = backend
        .set_sampling_defaults(8, &invalid, SamplingOverrides::ALL)
        .expect_err("invalid sampling");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(backend.sampling_defaults().max_tokens, 64);

    let reasoning = ReasoningOptions { enabled: Some(false), ..ReasoningOptions::default() };
    backend.set_reasoning_defaults(reasoning);
    assert_eq!(backend.reasoning_defaults(), reasoning);
    assert_eq!(backend.count_tokens("four"), 4);
}

#[test]
fn completion_and_chat_run_through_the_scheduler() {
    let backend = backend();
    let mut pieces = Vec::new();
    let mut on_token = |piece: &TokenPiece<'_>| {
        pieces.extend_from_slice(piece);
        true
    };
    let result = backend
        .complete(
            "abc",
            16,
            &SamplingConfig::default(),
            None,
            Some(&mut on_token),
            "",
            &[],
            true,
            true,
            true,
        )
        .expect("complete");
    assert_eq!(result.text, b"abc");
    assert_eq!(pieces, b"abc");
    assert_eq!(result.prompt_tokens, 3);
    assert_eq!(result.completion_tokens, 3);
    assert_eq!(result.client_id, "anonymous");
    assert_eq!(result.finish_reason, FinishReason::Stop);

    let result =
        backend.chat(&chat("hello"), 2, &SamplingConfig::default(), None, None).expect("chat");
    assert_eq!(result.text, b"he");
    assert_eq!(result.client_id, "client");
    assert_eq!(result.finish_reason, FinishReason::Length);
}

#[test]
fn prompts_without_tokens_return_empty_results() {
    let backend = backend();
    let result = backend
        .chat(&ChatRequest::default(), 4, &SamplingConfig::default(), None, None)
        .expect("chat");
    assert_eq!(result.prompt_tokens, 0);
    assert!(result.text.is_empty());
    let result = backend
        .complete("", 4, &SamplingConfig::default(), None, None, "", &[], true, true, true)
        .expect("complete");
    assert_eq!(result.prompt_tokens, 0);

    // Without a prepared prompt, start_chat defers a chat that prepares
    // again when waited (`DeferredChat`).
    let mut deferred = backend
        .start_chat(&ChatRequest::default(), 4, &SamplingConfig::default(), None, false)
        .expect("start")
        .expect("deferred chat");
    let result = deferred.wait(None).expect("wait");
    assert_eq!(result.prompt_tokens, 0);
    assert!(result.text.is_empty());
}

#[test]
fn cancellation_before_submission_skips_generation() {
    let backend = backend();
    let cancelled = Arc::new(AtomicBool::new(true));
    let flag = cancelled.clone();
    let check: CancellationCheck = Arc::new(move || flag.load(Ordering::Acquire));
    let result = backend
        .complete(
            "abc",
            4,
            &SamplingConfig::default(),
            Some(&check),
            None,
            "c",
            &[],
            true,
            true,
            true,
        )
        .expect("complete");
    assert!(result.cancelled);
    assert_eq!(result.completion_tokens, 0);
    assert_eq!(result.prompt_tokens, 3);
    assert_eq!(result.client_id, "c");
}

#[test]
fn started_chats_are_scheduled_requests() {
    let backend: Arc<dyn TextGenerationBackend> = Arc::new(backend());
    let mut request =
        backend::start_chat(&backend, &chat("xyz"), 8, &SamplingConfig::default(), None, true)
            .expect("start");
    let mut pieces = Vec::new();
    let mut on_token = |piece: &TokenPiece<'_>| {
        pieces.push(piece.to_vec());
        true
    };
    let result = request.wait(Some(&mut on_token)).expect("wait");
    assert_eq!(result.text, b"xyz");
    assert_eq!(pieces, [b"x".to_vec(), b"y".to_vec(), b"z".to_vec()]);
    assert_eq!(result.client_id, "client");
}

/// Native tool constraints follow the model's template and add no prompt
/// text. Only runners without a native call syntax use the JSON envelope,
/// whose instruction is server framing beside the client's unchanged
/// content; a native runner never switches syntax for a schema (upstream
/// `ConstrainChatRequest`).
#[test]
fn tool_constraints_select_their_format_and_framing() {
    let schema = r#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}"#;
    for expected in [ToolFormat::Qwen, ToolFormat::Json] {
        let backend: Arc<dyn TextGenerationBackend> =
            Arc::new(backend_over(EchoRunner { tool_format: expected, ..EchoRunner::default() }));
        for role in [ChatRole::User, ChatRole::System, ChatRole::Developer] {
            for client in ["Be concise.  ", "Client <tool_call>example</tool_call>"] {
                let mut request = chat("");
                request.messages.clear();
                if role != ChatRole::User {
                    request.messages.push(ChatMessage::new(role, client));
                }
                request.messages.push(ChatMessage::new(
                    ChatRole::User,
                    if role == ChatRole::User { client } else { "Call record." },
                ));
                request.tool_choice = ToolChoice::Required;
                request.tools = vec![ChatTool {
                    name: "record".into(),
                    parameters_json: schema.into(),
                    ..ChatTool::default()
                }];
                let mut generation = backend::start_chat(
                    &backend,
                    &request,
                    4096,
                    &SamplingConfig::default(),
                    None,
                    false,
                )
                .expect("start");
                assert_eq!(generation.tool_format(), Some(expected));
                let prompt =
                    String::from_utf8(generation.wait(None).expect("wait").text).expect("utf8");
                let client_text: String =
                    request.messages.iter().map(|m| m.content.as_str()).collect();
                if expected == ToolFormat::Json {
                    let instruction = prompt
                        .strip_prefix(if role == ChatRole::User { "" } else { client })
                        .expect("the client content stays first and unchanged");
                    assert!(
                        instruction.contains("<tool_call>{\"name\"")
                            && instruction.ends_with(if role == ChatRole::User {
                                client
                            } else {
                                "Call record."
                            }),
                        "the JSON instruction is framing after the system content: {prompt:?}"
                    );
                } else {
                    assert_eq!(prompt, client_text, "native constraints add no prompt text");
                }
            }
        }
    }
}

/// Plain and JSON answers keep the model's output dialect: parsing needs it
/// without tool constraints, e.g. for Qwen's separator after `</think>`
///.
#[test]
fn plain_and_json_answers_report_the_native_dialect() {
    for format in [ToolFormat::Qwen, ToolFormat::DeepSeek] {
        let backend: Arc<dyn TextGenerationBackend> =
            Arc::new(backend_over(EchoRunner { tool_format: format, ..EchoRunner::default() }));
        for json in [false, true] {
            let mut request = chat("answer");
            if json {
                request.response_format = Some(OutputGrammar(
                    JsonConstraint::compile(
                        &gufo_core::json::parse_str(
                            r#"{"type":"object","properties":{},"additionalProperties":false}"#,
                        )
                        .expect("schema"),
                        false,
                    )
                    .expect("grammar"),
                ));
            }
            let generation = backend::start_chat(
                &backend,
                &request,
                4096,
                &SamplingConfig::default(),
                None,
                false,
            )
            .expect("start");
            assert_eq!(generation.tool_format(), Some(format), "json={json}");
        }
    }
}

/// Schemas native tags cannot enforce exactly, beside an ordinary neighbor,
/// under every tool choice: the request stays native as in llama.cpp, so the
/// prompt is the client's own and needs no extra prefill.
#[test]
fn native_runners_keep_native_calls_for_every_schema() {
    let backend: Arc<dyn TextGenerationBackend> = Arc::new(backend_over(EchoRunner {
        tool_format: ToolFormat::Qwen,
        ..EchoRunner::default()
    }));
    let schemas = [
        r#"{"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n"}},"required":["text"],"additionalProperties":false}"#,
        r#"{"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]}"#,
        r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"text":{"type":"string"}},"required":["text"]}"#,
        r#"{"type":"object","properties":{"date":{"type":"string","pattern":"^[0-9]{4}$"}}}"#,
        r#"{"type":"object","properties":{"v":{"oneOf":[{"type":"string"},{"type":"integer"}]}}}"#,
        r#"{"type":"object","properties":{"v":{"allOf":[{"type":"string"},{"minLength":1}]}}}"#,
        r#"{"type":"object","properties":{"v":{"not":{"type":"null"}}}}"#,
        r#"{"type":"object","properties":{"v":{"type":"string"}},"additionalProperties":true}"#,
        r#"{"type":"object","properties":{"o":{"type":"object","properties":{"x":{"type":"integer"}}}}}"#,
    ];
    for schema in schemas {
        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            for strict in [false, true] {
                let mut request = chat("");
                request.messages = vec![
                    ChatMessage::new(ChatRole::System, "Be concise."),
                    ChatMessage::new(ChatRole::User, "Call record."),
                ];
                request.reasoning.enabled = Some(false);
                request.tool_choice = choice;
                request.tools = vec![
                    ChatTool {
                        name: "bash".into(),
                        parameters_json: r#"{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}"#.into(),
                        ..ChatTool::default()
                    },
                    ChatTool {
                        name: "record".into(),
                        parameters_json: schema.into(),
                        definition_json: format!(
                            r#"{{"type":"function","function":{{"name":"record","strict":{strict},"parameters":{schema}}}}}"#
                        ),
                        ..ChatTool::default()
                    },
                ];
                let generation = backend::start_chat(
                    &backend,
                    &request,
                    4096,
                    &SamplingConfig::default(),
                    None,
                    false,
                );
                let Ok(mut generation) = generation else {
                    // An impossible strict schema is rejected before
                    // generation.
                    assert!(strict, "only strict schemas may be rejected: {schema}");
                    continue;
                };
                assert_eq!(
                    generation.tool_format(),
                    Some(ToolFormat::Qwen),
                    "a native runner keeps native calls: {schema}"
                );
                let prompt =
                    String::from_utf8(generation.wait(None).expect("wait").text).expect("utf8");
                assert_eq!(
                    prompt, "Be concise.Call record.",
                    "a native runner adds no tool instruction: {schema}"
                );
            }
        }
    }
}

/// A request whose output starts in reasoning samples under its budget:
/// the runner's tags as control tokens, the prompt after the last
/// `<think>`, and the vocabulary's partial UTF-8 tokens. Other requests sample without one.
#[test]
fn reasoning_budgets_reach_the_sampler() {
    let runner = Arc::new(EchoRunner { reasoning: true, ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    let mut request = chat("a<think>b");
    request.reasoning.budget_tokens = Some(7);
    backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
    let budget = runner.budget.lock().expect("budget").clone().expect("a budget");
    assert_eq!(budget.tokens, 7);
    assert_eq!(budget.forced, [10, 301]);
    assert_eq!(budget.ends, [301]);
    // The echo prompt spells <think> bytewise: no start token, no prompt
    // reasoning.
    assert!(budget.prompt.is_empty());
    assert_eq!(budget.partial_utf8.as_ref().map(|p| p.len()), Some(256));
    assert!(budget.partial_utf8.as_ref().is_some_and(|p| p[0xC3] && !p[b'a' as usize]));
    request.reasoning.budget_tokens = None;
    backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
    assert!(runner.budget.lock().expect("budget").is_none());
}

/// A prompt-opened budget counts the prompt's open block, and a block the
/// prompt already closed, such as a history turn that kept its thoughts,
/// consumes no budget (Gufo #1876, `TestReasoningDelimitersFollowTheRunner`).
#[test]
fn a_closed_prompt_block_consumes_no_budget() {
    let runner =
        Arc::new(EchoRunner { reasoning: true, prompt_controls: true, ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    let budget_of = |text: &str| {
        let mut request = chat(text);
        request.reasoning.budget_tokens = Some(4);
        backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
        runner.budget.lock().expect("budget").clone().expect("a budget")
    };
    assert_eq!(budget_of("a<think>b").prompt, [Token::from(b'b')]);
    assert!(budget_of("<think>b</think>a").prompt.is_empty());
    assert_eq!(budget_of("<think>b</think>a<think>c").prompt, [Token::from(b'c')]);
}

fn accepts(grammar: &JsonConstraint, text: &str) -> bool {
    let Ok(mut state) = grammar.start() else {
        return false;
    };
    for &byte in text.as_bytes() {
        match grammar.advance(&state, byte) {
            Ok(next) if !next.is_empty() => state = next,
            _ => return false,
        }
    }
    grammar.complete(&state)
}

/// A runner's grammar syntax spells the constrained calls while parsing
/// keeps the published format, and adds no JSON-call instruction (Gufo
/// #1303, upstream's `RawRunner`).
#[test]
fn a_grammar_syntax_spells_the_calls() {
    let runner =
        Arc::new(EchoRunner { grammar_syntax: Some(raw_syntax()), ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend: Arc<dyn TextGenerationBackend> =
        Arc::new(ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend"));
    let mut request = chat("go");
    request.tool_choice = ToolChoice::Required;
    request.tools = vec![ChatTool {
        name: "record".into(),
        parameters_json: r#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}"#.into(),
        ..ChatTool::default()
    }];
    let mut generation =
        backend::start_chat(&backend, &request, 4096, &SamplingConfig::default(), None, false)
            .expect("start");
    assert_eq!(generation.tool_format(), Some(ToolFormat::Json));
    let prompt = generation.wait(None).expect("wait").text;
    assert_eq!(prompt, b"go", "no JSON-call instruction");
    let constraint = runner.constraint.lock().expect("constraint").clone().expect("a grammar");
    let grammar = constraint.grammar();
    assert!(accepts(grammar, "<<invoke:record>>{text:«hi»}<</invoke>>"));
    assert!(!accepts(
        grammar,
        r#"<tool_call>{"name":"record","arguments":{"text":"hi"}}</tool_call>"#
    ));
}

/// A Qwen spelling without framing newlines (MiMo's) makes every byte of a
/// value data for the response parsers; Qwen's own spelling and other
/// dialects keep the framing (Gufo #2023, upstream's `RawRunner` checks).
#[test]
fn qwen_verbatim_values_follow_the_grammar_spelling() {
    let request = chat("go");
    let raw = EchoRunner { grammar_syntax: Some(raw_syntax()), ..EchoRunner::default() };
    assert!(
        !scheduled_backend::qwen_verbatim_values(&raw, &request),
        "a non-Qwen grammar spelling keeps Qwen framing"
    );
    let mut qwen = ToolFormat::Qwen.syntax().expect("Qwen syntax").clone();
    let raw = EchoRunner { grammar_syntax: Some(qwen.clone()), ..EchoRunner::default() };
    assert!(
        !scheduled_backend::qwen_verbatim_values(&raw, &request),
        "Qwen's own spelling frames values with newlines"
    );
    qwen.name_prefix = "<function=".into();
    qwen.name_suffix = ">".into();
    qwen.close = "</function></tool_call>".into();
    let tagged = qwen.tagged.as_mut().expect("tagged");
    tagged.raw_value_open = ">".into();
    tagged.typed_value_open = ">".into();
    tagged.value_close = "</parameter>".into();
    let raw = EchoRunner { grammar_syntax: Some(qwen), ..EchoRunner::default() };
    assert!(
        scheduled_backend::qwen_verbatim_values(&raw, &request),
        "a compact Qwen spelling writes values verbatim"
    );
}

/// The call syntax of upstream's `RawRunner`.
fn raw_syntax() -> ToolSyntax {
    ToolSyntax {
        open: "<<invoke:".into(),
        name_suffix: ">>".into(),
        close: "<</invoke>>".into(),
        name_delimiters: ">".into(),
        values: ValueSyntax {
            string_open: "«".into(),
            string_close: "»".into(),
            bare_keys: true,
            whitespace: false,
            sorted_keys: true,
            any_order_root: false,
            keyword_root: false,
        },
        ..ToolSyntax::default()
    }
}

/// A conversation whose assistant called `record` and got an error back.
fn after_a_call() -> ChatRequest {
    let mut request = chat("");
    request.messages = vec![ChatMessage::new(ChatRole::User, "go")];
    let mut assistant = ChatMessage::new(ChatRole::Assistant, "");
    assistant.tool_calls.push(ToolCall {
        id: "c1".into(),
        name: "record".into(),
        ..ToolCall::default()
    });
    request.messages.push(assistant);
    request.messages.push(ChatMessage::new(ChatRole::Tool, "error"));
    request
}

/// A request that allows no calls after earlier ones (Open WebUI ends tool
/// loops with tools [] and tool_choice "none") keeps its prompt and bans the
/// dialect's call marker; without calls in the history it stays
/// unconstrained (Gufo #1440, upstream's `ConstrainChatRequest` test).
#[test]
fn no_calls_after_earlier_ones() {
    const CALL: &str = "<<invoke:record>>{text:«hi»}<</invoke>>";
    let runner =
        Arc::new(EchoRunner { grammar_syntax: Some(raw_syntax()), ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    let mut request = chat("go");
    request.tool_choice = ToolChoice::None;
    request.tools = vec![ChatTool {
        name: "record".into(),
        parameters_json: r#"{"type":"object"}"#.into(),
        ..ChatTool::default()
    }];
    backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
    assert!(
        runner.constraint.lock().expect("constraint").is_none(),
        "tool_choice none without earlier calls leaves the output unconstrained"
    );
    for declared in [true, false] {
        let mut request = after_a_call();
        if declared {
            request.tool_choice = ToolChoice::None;
            request.tools = vec![ChatTool {
                name: "record".into(),
                parameters_json: r#"{"type":"object"}"#.into(),
                ..ChatTool::default()
            }];
        }
        let result =
            backend.chat(&request, 64, &SamplingConfig::default(), None, None).expect("chat");
        assert_eq!(result.text, b"goerror", "a history with calls keeps the prompt: {declared}");
        let constraint = runner.constraint.lock().expect("constraint").take().expect("a grammar");
        let grammar = constraint.grammar();
        assert!(accepts(grammar, "Plain answer.") && accepts(grammar, "A <<invoke is only text."));
        assert!(!accepts(grammar, CALL) && !accepts(grammar, &format!("See {CALL}")));
    }
    // Under the ban, a grammar close that extends the parser's is strict,
    // the thought is required and the parser's close ends the answer: a call
    // would otherwise pass as reasoning or follow the answer.
    let runner = Arc::new(EchoRunner {
        grammar_syntax: Some(raw_syntax()),
        opens: true,
        markup: Some(ReasoningMarkup { start: "[[raw>>", end: "<<raw]]", model_opens: true }),
        grammar_markers: Some(ReasoningMarkup {
            start: "[[raw>>",
            end: "<<raw]]<<text>>",
            model_opens: true,
        }),
        ..EchoRunner::default()
    });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    backend.chat(&after_a_call(), 4, &SamplingConfig::default(), None, None).expect("chat");
    let constraint = runner.constraint.lock().expect("constraint").take().expect("a grammar");
    let grammar = constraint.grammar();
    assert!(
        accepts(grammar, "[[raw>>Use <<invoke: again?<<raw]]<<text>>No.")
            && accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>"),
        "a banned answer is a thought, then a text block"
    );
    assert!(
        accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>No.<<raw]]")
            && !accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>No.<<raw]]record")
            && !accepts(grammar, &format!("[[raw>>Plan.<<raw]]<<text>>No.<<raw]]{CALL}")),
        "the parser's close ends the banned answer"
    );
    for text in [
        format!("[[raw>>Plan.<<raw]]record{CALL}"),
        format!("[[raw>>Plan.<<raw]]{CALL}"),
        format!("[[raw>>Plan.<<raw]]<<text>>Now {CALL}"),
        format!("record{CALL}"),
        "Plain answer.".to_owned(),
    ] {
        assert!(!accepts(grammar, &text), "a call block is banned around the thought: {text}");
    }
}

/// A model that opens its reasoning itself (Gemma 4's thought channel):
/// budgets wait for the start tag, constrained output may reason first, and
/// a request that turned reasoning off keeps both off.
#[test]
fn output_that_opens_its_reasoning() {
    let runner = Arc::new(EchoRunner { opens: true, ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    let mut request = chat("a<think>b");
    request.reasoning.budget_tokens = Some(7);
    backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
    let budget = runner.budget.lock().expect("budget").clone().expect("a budget");
    assert_eq!(budget.tokens, 7);
    assert_eq!(budget.opener, Some(300), "the budget starts at the start tag");
    assert!(budget.prompt.is_empty(), "an opener in the prompt is history");
    let blank = budget.blank.as_ref().expect("blank tokens");
    assert!(blank[b' ' as usize] && blank[b'\n' as usize] && !blank[b'a' as usize]);

    request.response_format = Some(OutputGrammar(
        JsonConstraint::compile(
            &gufo_core::json::parse_str(
                r#"{"type":"object","properties":{},"additionalProperties":false}"#,
            )
            .expect("schema"),
            false,
        )
        .expect("grammar"),
    ));
    for enabled in [None, Some(false)] {
        request.reasoning.enabled = enabled;
        backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
        let constraint = runner.constraint.lock().expect("constraint").clone().expect("a grammar");
        let grammar = constraint.grammar();
        assert!(accepts(grammar, "{}"), "answers directly: {enabled:?}");
        assert_eq!(
            accepts(grammar, "<think>plan</think>{}"),
            enabled.is_none(),
            "reasoning first: {enabled:?}"
        );
        assert_eq!(
            runner.budget.lock().expect("budget").is_some(),
            enabled.is_none(),
            "budget: {enabled:?}"
        );
    }
}

/// Reasoning tokens are counted in the text the response parsers read,
/// without the delimiters (Gufo #1008, #1302): in decoded tokens, or, for a
/// runner whose exact pieces normalize its native markup, in those pieces,
/// which its raw tokens never spell.
#[test]
fn reasoning_is_counted_in_emitted_text() {
    let count = |runner: EchoRunner, text: &str| {
        let backend = backend_over(runner);
        let request = chat(text);
        let sampling = SamplingConfig::default();
        let buffered =
            backend.chat(&request, 64, &sampling, None, None).expect("chat").reasoning_tokens;
        let streamed = backend
            .start_chat(&request, 64, &sampling, None, true)
            .expect("start")
            .expect("request")
            .wait(None)
            .expect("wait")
            .reasoning_tokens;
        assert_eq!(buffered, streamed, "{text:?}");
        buffered
    };
    let opens = || EchoRunner { opens: true, ..EchoRunner::default() };
    assert_eq!(count(opens(), "<think>xy</think>z"), 2, "decoded tokens");
    assert_eq!(count(opens(), "z<think>x</think>"), 0, "answered first");
    let normalized = || EchoRunner { opens: true, normalize: true, ..EchoRunner::default() };
    assert_eq!(count(normalized(), "[xy]z"), 2, "normalized pieces");
    assert_eq!(count(normalized(), "xy]z"), 0, "no block opened");
    let reasoning = EchoRunner { reasoning: true, ..EchoRunner::default() };
    assert_eq!(count(reasoning, "xyz</think>a"), 3, "the prompt opened it");
}

/// Output after reasoning the prompt closed is content: no reasoning budget,
/// no reasoning phase in a constrained answer and no reasoning tokens, even
/// when it spells the reasoning tags.
#[test]
fn content_after_prompt_closed_reasoning() {
    let runner = Arc::new(EchoRunner { after_reasoning: true, ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    let mut request = chat("\n<think>x</think>");
    request.reasoning.budget_tokens = Some(7);
    let result = backend.chat(&request, 64, &SamplingConfig::default(), None, None).expect("chat");
    assert!(runner.budget.lock().expect("budget").is_none(), "no budget");
    assert_eq!(result.reasoning_tokens, 0, "text output has no reasoning");
    request.response_format = Some(OutputGrammar(
        JsonConstraint::compile(
            &gufo_core::json::parse_str(
                r#"{"type":"object","properties":{},"additionalProperties":false}"#,
            )
            .expect("schema"),
            false,
        )
        .expect("grammar"),
    ));
    backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
    let constraint = runner.constraint.lock().expect("constraint").clone().expect("a grammar");
    let grammar = constraint.grammar();
    assert!(
        accepts(grammar, "{}") && !accepts(grammar, "<think>plan</think>{}"),
        "content output admits no reasoning phase"
    );
}

/// A model whose lowest effort still thinks (Inkling 2) keeps its automatic
/// output's reasoning phase and budget when the request turns reasoning off
/// (Gufo #1340, upstream's "kAuto keeps the model's own reasoning when the
/// request disables it").
#[test]
fn reasoning_that_cannot_be_turned_off() {
    let runner = Arc::new(EchoRunner { opens: true, room_when_off: true, ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend");
    let mut request = chat("a");
    request.reasoning.budget_tokens = Some(7);
    request.response_format = Some(OutputGrammar(
        JsonConstraint::compile(
            &gufo_core::json::parse_str(
                r#"{"type":"object","properties":{},"additionalProperties":false}"#,
            )
            .expect("schema"),
            false,
        )
        .expect("grammar"),
    ));
    for enabled in [None, Some(false)] {
        request.reasoning.enabled = enabled;
        backend.chat(&request, 4, &SamplingConfig::default(), None, None).expect("chat");
        let constraint = runner.constraint.lock().expect("constraint").clone().expect("a grammar");
        let grammar = constraint.grammar();
        assert!(accepts(grammar, "{}"), "answers directly: {enabled:?}");
        assert!(accepts(grammar, "<think>plan</think>{}"), "reasoning first: {enabled:?}");
        let budget = runner.budget.lock().expect("budget").clone();
        assert_eq!(budget.and_then(|b| b.opener), Some(300), "budget: {enabled:?}");
    }
}

/// The runner's repeating reasoning reaches the response parsers.
#[test]
fn generations_report_repeating_reasoning() {
    for repeats in [false, true] {
        let backend: Arc<dyn TextGenerationBackend> =
            Arc::new(backend_over(EchoRunner { repeats, ..EchoRunner::default() }));
        let generation =
            backend::start_chat(&backend, &chat("go"), 4, &SamplingConfig::default(), None, false)
                .expect("start");
        assert_eq!(generation.reasoning_repeats(), repeats);
    }
}

/// Inkling 2's grammars (its runner in Gufo 0.39.0): calls in the streamed
/// syntax, compact with sorted keys, after a thought written in the model's
/// own spelling; under a call ban the thought is required and the text
/// block it closes into ends at `<|end_message|>`.
#[test]
fn inkling2_grammars() {
    const HEADER: &str = "<|message_model|>";
    const THINKING: &str = "<|content_thinking|>";
    const END: &str = "<|end_message|>";
    const CLOSE: &str = "<|end_message|><|message_model|><|content_text|>";
    const INVOKE: &str = "<|content_invoke_tool_json|>";
    let streamed = ReasoningMarkup {
        start: "<|message_model|><|content_thinking|>",
        end: END,
        model_opens: true,
    };
    let runner = Arc::new(EchoRunner {
        tool_format: ToolFormat::Inkling2,
        opens: true,
        room_when_off: true,
        repeats: true,
        markup: Some(streamed),
        grammar_markers: Some(ReasoningMarkup { start: THINKING, end: CLOSE, model_opens: true }),
        ..EchoRunner::default()
    });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend: Arc<dyn TextGenerationBackend> =
        Arc::new(ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend"));
    let mut request = chat("go");
    request.reasoning.enabled = Some(false);
    request.tool_choice = ToolChoice::Required;
    request.tools = vec![ChatTool {
        name: "record".into(),
        parameters_json: r#"{"type":"object","properties":{"text":{"type":"string"},"n":{"type":"integer"}},"required":["text","n"],"additionalProperties":false}"#.into(),
        ..ChatTool::default()
    }];
    let mut generation =
        backend::start_chat(&backend, &request, 4096, &SamplingConfig::default(), None, false)
            .expect("start");
    assert_eq!(generation.tool_format(), Some(ToolFormat::Inkling2));
    assert!(generation.reasoning_repeats());
    assert_eq!(generation.wait(None).expect("wait").text, b"go", "no JSON-call instruction");
    let constraint = runner.constraint.lock().expect("constraint").take().expect("a grammar");
    let grammar = constraint.grammar();
    let call = |arguments: &str| format!(r#"{INVOKE}{{"name":"record","args":{arguments}}}{END}"#);
    const ARGUMENTS: &str = r#"{"n":2,"text":"hi"}"#;
    assert!(accepts(grammar, &call(ARGUMENTS)), "sorted keys");
    assert!(!accepts(grammar, &call(r#"{"text":"hi","n":2}"#)), "not in schema order");
    assert!(!accepts(grammar, &call(r#"{"n": 2,"text":"hi"}"#)), "compact JSON");
    assert!(!accepts(grammar, &call(r#"{"text":"hi"}"#)), "the schema applies");
    assert!(
        accepts(grammar, &format!("{THINKING}Plan.{END}{HEADER}record{}", call(ARGUMENTS))),
        "the call header ends the thought, even with reasoning off"
    );
    assert!(
        !accepts(grammar, &format!("{HEADER}{THINKING}Plan.{END}{}", call(ARGUMENTS))),
        "the prompt wrote the thought's header"
    );

    // A banned call after earlier ones.
    backend.chat(&after_a_call(), 4, &SamplingConfig::default(), None, None).expect("chat");
    let constraint = runner.constraint.lock().expect("constraint").take().expect("a grammar");
    let grammar = constraint.grammar();
    assert!(accepts(grammar, &format!("{THINKING}Plan.{CLOSE}No.{END}")));
    assert!(accepts(grammar, &format!("{THINKING}Use {INVOKE} again?{CLOSE}No.")));
    for text in [
        "No.".to_owned(),
        format!("{THINKING}Plan.{END}{HEADER}record{}", call("{}")),
        format!("{THINKING}Plan.{CLOSE}No.{END}{HEADER}record"),
        format!("{THINKING}Plan.{CLOSE}Now {INVOKE}"),
    ] {
        assert!(!accepts(grammar, &text), "banned: {text}");
    }
}

/// A runner's own dialect (Loom's scanned formats; Gufo's `ToolDialectId`
/// naming a registered dialect): requests are constrained in its syntax,
/// without the JSON-call instruction, and output is parsed with its
/// scanner.
#[test]
fn a_runners_own_dialect_constrains_and_parses() {
    struct Own;
    impl ToolDialect for Own {
        fn id(&self) -> &str {
            "own"
        }
        fn markers(&self) -> &'static [&'static str] {
            &["<|tool_call>"]
        }
        fn syntax(&self) -> &ToolSyntax {
            ToolFormat::Gemma4.syntax().expect("a native syntax")
        }
        fn scan(&self, text: &[u8], markers: &[&[u8]], partial: bool) -> DialectScan {
            Dialect::Gemma4.scan(text, markers, partial)
        }
    }
    static OWN: Own = Own;
    let runner = Arc::new(EchoRunner { dialect: Some(&OWN), ..EchoRunner::default() });
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), 1, None).expect("pool"));
    let backend: Arc<dyn TextGenerationBackend> =
        Arc::new(ScheduledBackend::new(pool, TextSchedulerPolicy::default()).expect("backend"));
    let mut request = chat("go");
    request.tool_choice = ToolChoice::Required;
    request.tools = vec![ChatTool {
        name: "record".into(),
        parameters_json: r#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}"#.into(),
        ..ChatTool::default()
    }];
    let mut generation =
        backend::start_chat(&backend, &request, 4096, &SamplingConfig::default(), None, false)
            .expect("start");
    assert_eq!(generation.tool_dialect().map(|dialect| dialect.id()), Some("own"));
    assert_eq!(generation.wait(None).expect("wait").text, b"go", "no JSON-call instruction");
    let constraint = runner.constraint.lock().expect("constraint").take().expect("a grammar");
    let call = r#"<|tool_call>call:record{text:<|"|>hi<|"|>}<tool_call|>"#;
    assert!(accepts(constraint.grammar(), call), "the dialect's syntax");
    assert!(
        !accepts(
            constraint.grammar(),
            r#"<tool_call>{"name":"record","arguments":{"text":"hi"}}</tool_call>"#
        ),
        "not the JSON envelope"
    );
    let setup = parse_setup(
        &request,
        InitialOutputState::Content,
        ReasoningMarkup::default(),
        false,
        dialect_generation_markup(&OWN),
    );
    let parsed = parse_generated_text(&setup, call.as_bytes(), true).expect("parse");
    assert_eq!(
        parsed.calls,
        [GeneratedCall { name: "record".into(), arguments: r#"{"text":"hi"}"#.into() }]
    );
}
