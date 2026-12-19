//! The serving backend over one runner's scheduler: the facade half of
//! `InferenceBackend` (`src/cli/serve/inference_backend.cpp`). It tokenizes
//! or prepares prompts on the calling HTTP thread, submits them to the
//! scheduler and hands the request back; model loading is the caller's.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use gufo_core::json;
use gufo_core::json_constraint::{
    ConstraintVocabulary, JsonConstraint, TokenConstraint, Tool, ToolFormat, ToolSyntax,
};
use gufo_core::sampling::{ReasoningBudget, SamplingConfig, SamplingOverrides, TextModelPreset};
use gufo_core::text::lora::TextLoraScale;
use gufo_core::text::{
    CancellationCheck, ChatMessage, ChatRequest, ChatRole, Error, GenerationErrorCode,
    InitialOutputState, ReasoningMarkup, ReasoningOptions, Result, TextModelRunner, Token,
    ToolChoice, ToolDialect,
};

use crate::backend::{
    GenerationRequest, GenerationResult, SamplingDefaults, SessionState, SharedState,
    StreamCallbacks, TextGenerationBackend, TokenCallback, refuse_lora,
};
use crate::logging;
use crate::pool::TextRunnerPool;
use crate::scheduler::{
    RequestMetadata, SchedulerRequest, TextGenerationScheduler, TextSchedulerPolicy,
};
use crate::text_lora::{LoraListing, LoraSnapshot, TextLoraRegistry};
use crate::tool_dialects::qwen::{
    PARAMETER_CLOSE as QWEN_PARAMETER_CLOSE, PARAMETER_OPEN as QWEN_PARAMETER_OPEN,
};

#[derive(Clone)]
struct Settings {
    model_id: String,
    extra_model_ids: Vec<String>,
    model_path: String,
    build_info: String,
    sampling_defaults: SamplingDefaults,
    reasoning_defaults: ReasoningOptions,
}

/// The backend over one runner's scheduler. Its state sits behind shared
/// handles, so a deferred chat holds what it needs (Gufo's `State`).
pub struct ScheduledBackend<R: TextModelRunner> {
    scheduler: Arc<TextGenerationScheduler<R>>,
    settings: Arc<RwLock<Settings>>,
    constraints: Arc<Mutex<ConstraintBindings>>,
    /// The text adapters of `--lora` and the steering options, when any
    /// is registered (`State::registry`, Gufo #1536).
    lora: Option<Arc<TextLoraRegistry>>,
}

/// The model vocabulary for grammar masks, built with the first structured
/// request, and the last grammars bound to it with their mask caches.
#[derive(Default)]
struct ConstraintBindings {
    vocabulary: Option<Arc<ConstraintVocabulary>>,
    bindings: Vec<Arc<TokenConstraint>>,
    /// Per token whether its text ends inside a UTF-8 character, for
    /// reasoning budgets.
    partial_utf8: Option<Arc<Vec<bool>>>,
    /// Per token whether its text is only whitespace, for budgets that wait
    /// for the output to open its reasoning.
    blank: Option<Arc<Vec<bool>>>,
}

/// A chat request prepared for constrained decoding.
struct Constrained {
    request: ChatRequest,
    sampling: SamplingConfig,
}

/// Builds the grammar-mask vocabulary before serving:
/// the first constrained request would otherwise build it inside its queue
/// time (about 30 ms for Flash-Next's 248,320 tokens). `None` when the runner
/// has no structured output; the first constrained request then reports why.
fn prepare_structured_output<R: TextModelRunner>(runner: &R) -> Option<Arc<ConstraintVocabulary>> {
    let resident = resident_kib();
    let started = Instant::now();
    let vocabulary = runner.build_constraint_vocabulary().ok()?;
    logging::info(
        "loader",
        &format!(
            "event=structured_output_prepared vocabulary_tokens={} prepare_ms={:.1} \
             rss_delta_kib={} {}",
            vocabulary.len(),
            started.elapsed().as_secs_f64() * 1e3,
            resident_kib() as i64 - resident as i64,
            logging::memory_status()
        ),
    );
    Some(Arc::new(vocabulary))
}

/// `VmRSS` of this process in KiB; 0 when unknown.
fn resident_kib() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix("VmRSS:")?.split_whitespace().next()?.parse().ok()
            })
        })
        .unwrap_or(0)
}

/// Whether `request`'s output may open the model's reasoning itself in an
/// automatic output state ([`ReasoningMarkup::model_opens`]): also when the
/// request turned reasoning off, unless the runner keeps both off then
/// ([`TextModelRunner::reasoning_room_when_off`], Gufo #1340).
fn model_opens_reasoning<R: TextModelRunner>(
    runner: &R,
    markup: &ReasoningMarkup,
    request: &ChatRequest,
) -> bool {
    markup.model_opens
        && (request.reasoning.enabled != Some(false) || runner.reasoning_room_when_off())
}

/// Grammars kept bound, with their masks, for repeated schemas.
const BOUND_CONSTRAINTS: usize = 4;

/// The native call syntax grammars constrain for `request`: the one the
/// runner names, else its own dialect's; `None` constrains the published
/// [`TextModelRunner::tool_format`].
fn native_syntax<R: TextModelRunner + ?Sized>(
    runner: &R,
    request: &ChatRequest,
) -> Option<ToolSyntax> {
    runner
        .tool_grammar_syntax(request)
        .or_else(|| runner.tool_dialect().map(|dialect| dialect.syntax().clone()))
}

/// Whether a tool definition declares `function.strict: true`.
fn strict_tool(definition_json: &str) -> Result<bool> {
    if definition_json.is_empty() {
        return Ok(false);
    }
    let definition = json::parse_str(definition_json)?;
    Ok(definition
        .find("function")
        .and_then(|function| function.find("strict"))
        .is_some_and(|strict| strict.as_bool(false)))
}

/// One generated token's text, for counting reasoning in decoded tokens.
type DecodeToken = Arc<dyn Fn(Token) -> Result<Vec<u8>> + Send + Sync>;

struct ScheduledGenerationRequest {
    request: SchedulerRequest,
    /// The output's initial state, which says where reasoning may start
    /// (`Content` for completions: no reasoning).
    initial: InitialOutputState,
    /// Decodes a token when the scheduler recorded no exact pieces.
    decode: DecodeToken,
    tool_format: Option<ToolFormat>,
    qwen_verbatim_values: bool,
    tool_dialect: Option<&'static dyn ToolDialect>,
    reasoning_markup: ReasoningMarkup,
    reasoning_repeats: bool,
}

/// A chat whose prompt preparation failed at its start: it prepares again
/// when waited, with the selection admitted at its start, and holds the
/// backend's state, so it may outlive the backend (`DeferredChat`).
struct DeferredChat<R: TextModelRunner> {
    backend: ScheduledBackend<R>,
    request: ChatRequest,
    lora: LoraSnapshot,
    max_tokens: usize,
    sampling: SamplingConfig,
    external_cancellation: Option<CancellationCheck>,
    waited: bool,
    cancelled: Arc<AtomicBool>,
}

impl<R: TextModelRunner> GenerationRequest for DeferredChat<R> {
    fn wait(&mut self, on_token: Option<TokenCallback<'_>>) -> Result<GenerationResult> {
        if std::mem::replace(&mut self.waited, true) {
            return Err(Error::logic("generation request was already consumed"));
        }
        let cancelled = self.cancelled.clone();
        let external = self.external_cancellation.clone();
        let check: CancellationCheck = Arc::new(move || {
            cancelled.load(Ordering::Acquire) || external.as_ref().is_some_and(|c| c())
        });
        self.backend.chat_admitted(
            &self.request,
            self.lora.clone(),
            Instant::now(),
            self.max_tokens,
            &self.sampling,
            Some(&check),
            on_token,
        )
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// Whether `runner`'s model writes Qwen tool values without framing
/// newlines for `request` (`QwenVerbatimValues`, Gufo #2023): its tool
/// grammar syntax spells them `<parameter=K>V</parameter>`, as MiMo's
/// template does, rather than Qwen's `<parameter=K>\nV\n</parameter>`.
pub fn qwen_verbatim_values<R: TextModelRunner + ?Sized>(
    runner: &R,
    request: &ChatRequest,
) -> bool {
    let Some(tagged) = runner.tool_grammar_syntax(request).and_then(|syntax| syntax.tagged) else {
        return false;
    };
    tagged.parameter_open == QWEN_PARAMETER_OPEN
        && tagged.value_close == QWEN_PARAMETER_CLOSE
        && !tagged.raw_value_open.ends_with('\n')
}

impl GenerationRequest for ScheduledGenerationRequest {
    fn wait(&mut self, on_token: Option<TokenCallback<'_>>) -> Result<GenerationResult> {
        self.wait_streaming(StreamCallbacks { on_token, ..StreamCallbacks::default() })
    }

    fn wait_streaming(&mut self, callbacks: StreamCallbacks<'_>) -> Result<GenerationResult> {
        let mut result = self.request.wait_streaming(callbacks)?;
        result.reasoning_tokens =
            count_reasoning(&result, self.initial, &self.reasoning_markup, &self.decode)?;
        Ok(result)
    }

    fn cancel(&self) {
        self.request.cancel();
    }

    fn tool_format(&self) -> Option<ToolFormat> {
        self.tool_format
    }

    fn qwen_verbatim_values(&self) -> bool {
        self.qwen_verbatim_values
    }

    fn tool_dialect(&self) -> Option<&'static dyn ToolDialect> {
        self.tool_dialect
    }

    fn reasoning_markup(&self) -> ReasoningMarkup {
        self.reasoning_markup
    }

    fn reasoning_repeats(&self) -> bool {
        self.reasoning_repeats
    }
}

/// The first occurrence of `needle` in `haystack` at or after `from`.
fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack
        .get(from..)?
        .windows(needle.len().max(1))
        .position(|window| window == needle)
        .map(|at| at + from)
}

/// Generated reasoning tokens, without the delimiters, counted in `text`,
/// whose generated tokens end at the byte offsets `ends`
/// (`CountReasoningTokens`): the response parsers match delimiters in text,
/// and tokens at their edges can merge with neighbouring output, so the
/// count matches in text and maps back to tokens. None when the output
/// starts as content or the markup has no close; reasoning the prompt opened
/// ends at the close, after a repeated open; an automatic output counts
/// only a block it opens itself, after blank text. An unclosed block counts
/// to the end.
pub fn count_reasoning_tokens(
    text: &[u8],
    ends: &[usize],
    initial: InitialOutputState,
    markup: &ReasoningMarkup,
) -> usize {
    let (open, close) = (markup.start.as_bytes(), markup.end.as_bytes());
    if matches!(initial, InitialOutputState::Content | InitialOutputState::ContentAfterReasoning)
        || close.is_empty()
        || (initial == InitialOutputState::Auto && open.is_empty())
    {
        return 0;
    }
    let mut begin = 0;
    if initial == InitialOutputState::Auto {
        let Some(leading) =
            text.iter().position(|byte| !matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
        else {
            return 0;
        };
        if !text[leading..].starts_with(open) {
            return 0;
        }
        begin = leading + open.len();
    } else if text.starts_with(open) {
        begin = open.len();
    }
    let end = find_bytes(text, close, begin).unwrap_or(text.len());
    if begin >= end {
        return 0;
    }
    // The tokens from the first that ends after `begin` to the one holding
    // the byte before `end`.
    let first = ends.partition_point(|&at| at <= begin);
    let last = first + ends[first..].partition_point(|&at| at < end);
    last - first + 1
}

/// [`count_reasoning_tokens`] over the text `decode` gives each of `tokens`.
pub fn count_reasoning_tokens_decoded(
    tokens: &[Token],
    initial: InitialOutputState,
    markup: &ReasoningMarkup,
    decode: &dyn Fn(Token) -> Result<Vec<u8>>,
) -> Result<usize> {
    if matches!(initial, InitialOutputState::Content | InitialOutputState::ContentAfterReasoning) {
        return Ok(0);
    }
    let mut text = Vec::new();
    let mut ends = Vec::with_capacity(tokens.len());
    for &token in tokens {
        text.extend_from_slice(&decode(token)?);
        ends.push(text.len());
    }
    Ok(count_reasoning_tokens(&text, &ends, initial, markup))
}

/// `result`'s reasoning tokens: in the text the runner emitted when the
/// scheduler recorded its exact pieces (a runner may publish markup its
/// raw tokens never spell, as Loom's output reader does), otherwise in the
/// decoded tokens.
fn count_reasoning(
    result: &GenerationResult,
    initial: InitialOutputState,
    markup: &ReasoningMarkup,
    decode: &DecodeToken,
) -> Result<usize> {
    if result.piece_ends.is_empty() {
        count_reasoning_tokens_decoded(&result.tokens, initial, markup, &**decode)
    } else {
        Ok(count_reasoning_tokens(&result.text, &result.piece_ends, initial, markup))
    }
}

impl<R: TextModelRunner> ScheduledBackend<R> {
    /// Decodes one token with the runner, for [`count_reasoning`].
    fn token_decoder(&self) -> DecodeToken {
        let scheduler = self.scheduler.clone();
        Arc::new(move |token| scheduler.runner().decode(&[token]))
    }

    /// `sampling` with the request's reasoning budget when its output starts
    /// in reasoning; unchanged otherwise.
    fn with_reasoning_budget(
        &self,
        request: &ChatRequest,
        sampling: &SamplingConfig,
        prompt: &[Token],
    ) -> Result<Option<SamplingConfig>> {
        let Some(tokens) = request.reasoning.budget_tokens else {
            return Ok(None);
        };
        let runner = self.scheduler.runner();
        let opens = match runner.initial_output_state(request) {
            InitialOutputState::Reasoning => false,
            InitialOutputState::Auto
                if model_opens_reasoning(&**runner, &runner.reasoning_markup(), request) =>
            {
                true
            }
            _ => return Ok(None),
        };
        let Some(budget) = self.reasoning_budget(tokens, prompt, opens)? else {
            return Ok(None);
        };
        Ok(Some(SamplingConfig { reasoning_budget: Some(budget), ..sampling.clone() }))
    }

    /// A budget of `tokens` for a prompt that opens reasoning, or with
    /// `opens` for output that opens it itself at the start tag
    /// (`BuildReasoningBudget`); `None` when the model's tags are not single
    /// tokens.
    fn reasoning_budget(
        &self,
        tokens: usize,
        prompt: &[Token],
        opens: bool,
    ) -> Result<Option<Arc<ReasoningBudget>>> {
        let runner = self.scheduler.runner();
        let tags = runner.reasoning_budget_tags();
        let start = runner.tokenize_control(tags.start)?;
        let forced = runner.tokenize_control(tags.forced_end)?;
        if start.len() != 1 || forced.is_empty() {
            return Ok(None);
        }
        let mut ends = Vec::with_capacity(tags.ends.len());
        for end in tags.ends {
            match runner.tokenize_control(end)?[..] {
                [token] => ends.push(token),
                _ => return Ok(None),
            }
        }
        if opens {
            // An automatic output opens its own block; an opener in the
            // prompt belongs to an earlier turn.
            return Ok(Some(Arc::new(ReasoningBudget {
                tokens,
                forced,
                ends,
                prompt: Vec::new(),
                partial_utf8: self.partial_utf8()?,
                opener: Some(start[0]),
                blank: self.blank_tokens()?,
            })));
        }
        // llama.cpp counts the generation prompt after the start tag, such as
        // the newline after Qwen's <think>. A block the prompt already closed,
        // such as a history turn that kept its thoughts, counts nothing.
        let opened = prompt
            .iter()
            .rposition(|&token| token == start[0])
            .map(|at| &prompt[at + 1..])
            .filter(|tail| !tail.iter().any(|token| ends.contains(token)))
            .unwrap_or(&[]);
        Ok(Some(Arc::new(ReasoningBudget {
            tokens,
            forced,
            ends,
            prompt: opened.to_vec(),
            partial_utf8: self.partial_utf8()?,
            opener: None,
            blank: None,
        })))
    }

    /// Which tokens end inside a UTF-8 character, from the grammar-mask
    /// vocabulary; `None` when the runner cannot enumerate it.
    fn partial_utf8(&self) -> Result<Option<Arc<Vec<bool>>>> {
        let mut constraints = self.constraints.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(partial) = &constraints.partial_utf8 {
            return Ok(Some(partial.clone()));
        }
        let Some(vocabulary) = self.vocabulary(&mut constraints) else {
            return Ok(None);
        };
        let partial = Arc::new(vocabulary.partial_utf8());
        constraints.partial_utf8 = Some(partial.clone());
        Ok(Some(partial))
    }

    /// Which tokens are only whitespace, from the grammar-mask vocabulary;
    /// `None` when the runner cannot enumerate it.
    fn blank_tokens(&self) -> Result<Option<Arc<Vec<bool>>>> {
        let mut constraints = self.constraints.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(blank) = &constraints.blank {
            return Ok(Some(blank.clone()));
        }
        let Some(vocabulary) = self.vocabulary(&mut constraints) else {
            return Ok(None);
        };
        let blank = Arc::new(vocabulary.blank());
        constraints.blank = Some(blank.clone());
        Ok(Some(blank))
    }

    /// The grammar-mask vocabulary, built on first use; `None` when the
    /// runner cannot enumerate it.
    fn vocabulary(
        &self,
        constraints: &mut ConstraintBindings,
    ) -> Option<Arc<ConstraintVocabulary>> {
        if let Some(vocabulary) = &constraints.vocabulary {
            return Some(vocabulary.clone());
        }
        let vocabulary = Arc::new(self.scheduler.runner().build_constraint_vocabulary().ok()?);
        constraints.vocabulary = Some(vocabulary.clone());
        Some(vocabulary)
    }

    /// Starts the scheduler over `pool`; the model ID is the runner's until
    /// [`Self::set_model_ids`].
    pub fn new(
        pool: Arc<TextRunnerPool<R>>,
        scheduler_policy: TextSchedulerPolicy,
    ) -> Result<Self> {
        let model_id = pool.runner().descriptor().model_id;
        let scheduler = Arc::new(TextGenerationScheduler::new(pool, scheduler_policy)?);
        let constraints = ConstraintBindings {
            vocabulary: prepare_structured_output(&**scheduler.runner()),
            bindings: Vec::new(),
            partial_utf8: None,
            blank: None,
        };
        Ok(Self {
            scheduler,
            settings: Arc::new(RwLock::new(Settings {
                model_id,
                extra_model_ids: Vec::new(),
                model_path: String::new(),
                build_info: String::new(),
                sampling_defaults: SamplingDefaults::default(),
                reasoning_defaults: ReasoningOptions::default(),
            })),
            constraints: Arc::new(Mutex::new(constraints)),
            lora: None,
        })
    }

    /// Another handle on this backend's state.
    fn handle(&self) -> Self {
        Self {
            scheduler: Arc::clone(&self.scheduler),
            settings: Arc::clone(&self.settings),
            constraints: Arc::clone(&self.constraints),
            lora: self.lora.clone(),
        }
    }

    /// A chat under `lora`, the selection admitted at `request_start`
    /// (`Chat`).
    #[allow(clippy::too_many_arguments)]
    fn chat_admitted(
        &self,
        request: &ChatRequest,
        lora: LoraSnapshot,
        request_start: Instant,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<&CancellationCheck>,
        on_token: Option<TokenCallback<'_>>,
    ) -> Result<GenerationResult> {
        let constrained = self.constrain(request, sampling)?;
        let (request, sampling) = match &constrained {
            Some(constrained) => (&constrained.request, &constrained.sampling),
            None => (request, sampling),
        };
        let Some(prompt) = self.scheduler.runner().prepare_prompt(request)? else {
            return Ok(GenerationResult::default());
        };
        if prompt.tokens.is_empty() {
            return Ok(GenerationResult::default());
        }
        let budgeted = self.with_reasoning_budget(request, sampling, &prompt.tokens)?;
        let sampling = budgeted.as_ref().unwrap_or(sampling);
        let initial = self.scheduler.runner().initial_output_state(request);
        let mut result = self.generate(
            prompt.tokens,
            request_start,
            max_tokens,
            sampling,
            is_cancelled,
            on_token,
            &request.client_id,
            prompt.context,
            request.cache_prompt,
            request.cache_persist,
            request.cache_capture,
            prompt.cache_prefix_tokens,
            prompt.shared_prefix_tokens,
            &request.stop_sequences,
            lora,
        )?;
        result.reasoning_tokens = count_reasoning(
            &result,
            initial,
            &self.scheduler.runner().reasoning_markup(),
            &self.token_decoder(),
        )?;
        Ok(result)
    }

    /// Serves the text adapters of `registry`, which the runner registered
    /// before its pool was created.
    pub fn with_text_lora(mut self, registry: Arc<TextLoraRegistry>) -> Self {
        self.lora = Some(registry);
        self
    }

    /// The selection of a request naming `entries`, the defaults without
    /// any (`State::Admit`).
    fn admit(&self, entries: &[TextLoraScale]) -> Result<LoraSnapshot> {
        match &self.lora {
            Some(registry) => registry.admit(entries),
            None => refuse_lora(entries).map(|()| None),
        }
    }

    /// `grammar` over the model vocabulary, reusing the binding (and its
    /// cached masks) of the same compiled grammar (`BindConstraint`).
    fn bind_constraint(&self, grammar: Arc<JsonConstraint>) -> Result<Arc<TokenConstraint>> {
        let mut constraints = self.constraints.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(binding) =
            constraints.bindings.iter().find(|binding| Arc::ptr_eq(binding.grammar(), &grammar))
        {
            return Ok(binding.clone());
        }
        let vocabulary = match &constraints.vocabulary {
            Some(vocabulary) => vocabulary.clone(),
            None => {
                let vocabulary = Arc::new(self.scheduler.runner().build_constraint_vocabulary()?);
                constraints.vocabulary = Some(vocabulary.clone());
                vocabulary
            }
        };
        let binding = Arc::new(TokenConstraint::new(grammar, vocabulary));
        if constraints.bindings.len() >= BOUND_CONSTRAINTS {
            constraints.bindings.remove(0);
        }
        constraints.bindings.push(binding.clone());
        Ok(binding)
    }

    /// A structured request with its instructions in the system message,
    /// `sampling` bound to its grammar and the tool format it admits; `None`
    /// when neither a response format, tool calls nor a call ban apply
    /// (`ConstrainChatRequest`). Every tool request is constrained: calls take
    /// the model's native syntax, or the JSON envelope when a schema cannot be
    /// spelled in native parameter tags.
    fn constrain(
        &self,
        request: &ChatRequest,
        sampling: &SamplingConfig,
    ) -> Result<Option<Constrained>> {
        let tools_apply = !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
        let response_format = request.response_format.as_ref().map(|f| f.0.clone());
        // A request that allows no calls (no tools, or tool_choice "none")
        // after earlier calls keeps the prompt but bans the call marker: a
        // model primed by the history still reaches for a tool, and must
        // answer in text instead (Gufo #1232; Open WebUI ends tool loops
        // with tools [] and tool_choice "none"). Without calls in the
        // history the marker stays ordinary text.
        let forbid_calls = response_format.is_none()
            && !tools_apply
            && request.messages.iter().any(|message| !message.tool_calls.is_empty());
        if response_format.is_none() && !tools_apply && !forbid_calls {
            return Ok(None);
        }
        let mut instruction =
            response_format.as_ref().map_or_else(String::new, |format| format.prompt().to_owned());
        let mut grammar = response_format.clone();
        // The reasoning phase uses the model's delimiters, as the response
        // parsers do (or the ones its model writes, when the runner
        // publishes others).
        let runner = self.scheduler.runner();
        let markup =
            runner.reasoning_grammar_markers(request).unwrap_or_else(|| runner.reasoning_markup());
        // Under the ban, a grammar close that extends the parser's is
        // strict, the thought is required and the parser's close ends the
        // answer: the model thinks, then answers in one text block. A call
        // block before, after or instead of the thought would otherwise reach
        // the client as content.
        let mut strict_close = 0;
        if forbid_calls {
            let parsed = runner.reasoning_markup().end;
            if !parsed.is_empty()
                && markup.end.len() > parsed.len()
                && markup.end.starts_with(parsed)
            {
                strict_close = parsed.len();
            }
            let end = if strict_close != 0 { parsed } else { "" };
            grammar = Some(match native_syntax(&**runner, request) {
                Some(syntax) => JsonConstraint::without_tools_syntax(&syntax, end)?,
                None => JsonConstraint::without_tools(runner.tool_format(), end)?,
            });
        }
        if tools_apply {
            let required = request.tool_choice == ToolChoice::Required;
            // A native model keeps its call syntax for every schema: what the tags cannot carry is best effort.
            // A runner whose model writes another syntax than the markup it
            // publishes names the one grammars constrain (Gufo #1303).
            let runner = self.scheduler.runner();
            let native = native_syntax(&**runner, request);
            let format = runner.tool_format();
            let mut parameters = Vec::with_capacity(request.tools.len());
            for tool in &request.tools {
                let enforce = strict_tool(&tool.definition_json)?;
                let schema = json::parse_str(&tool.parameters_json)?;
                parameters.push(match &native {
                    Some(syntax) => {
                        JsonConstraint::tool_parameters_syntax(&schema, enforce, syntax)?
                    }
                    None => JsonConstraint::tool_parameters(&schema, enforce, format)?
                        .ok_or_else(|| Error::logic("tool parameters always compile"))?,
                });
            }
            let tools: Vec<Tool> =
                request.tools.iter().map(|tool| tool.name.clone()).zip(parameters).collect();
            let parallel = response_format.is_none() && request.parallel_tool_calls;
            grammar = match &native {
                Some(syntax) => {
                    JsonConstraint::with_tools_syntax(grammar, tools, required, parallel, syntax)?
                }
                None => JsonConstraint::with_tools(grammar, tools, required, parallel, format)?,
            };
            if native.is_none() && format == ToolFormat::Json {
                instruction.push_str(
                    "\nIf a tool is needed, respond using the JSON tool-call form \
                     <tool_call>{\"name\":\"function_name\",\"arguments\":{...}}</tool_call>. \
                     Tool arguments must follow the chosen function's schema.",
                );
            }
            if response_format.is_some() {
                instruction.push_str(" The JSON response schema applies to the final answer.");
            }
        }
        if !request.response_format_description.is_empty() {
            instruction.insert_str(0, &format!("{}\n\n", request.response_format_description));
        }
        let mut constrained = request.clone();
        // Native constraints follow the model's own template: they change no
        // prompt token and keep continuation checkpoints valid. Instructions
        // are the server's framing, not client content.
        if !instruction.is_empty() {
            match constrained.messages.first_mut() {
                Some(first) if matches!(first.role, ChatRole::System | ChatRole::Developer) => {
                    first.framing_suffix.push_str("\n\n");
                    first.framing_suffix.push_str(&instruction);
                }
                _ => constrained.messages.insert(
                    0,
                    ChatMessage {
                        framing_suffix: instruction,
                        ..ChatMessage::new(ChatRole::System, "")
                    },
                ),
            }
        }
        let mut grammar =
            grammar.ok_or_else(|| Error::logic("structured request has no grammar"))?;
        // Output that may open its reasoning itself keeps that choice, unless
        // the call ban requires the thought.
        match runner.initial_output_state(request) {
            InitialOutputState::Reasoning => {
                grammar = JsonConstraint::with_reasoning_strict(
                    grammar,
                    markup.end,
                    "",
                    strict_close,
                    false,
                )?;
            }
            InitialOutputState::Auto if model_opens_reasoning(&**runner, &markup, request) => {
                grammar = JsonConstraint::with_reasoning_strict(
                    grammar,
                    markup.end,
                    markup.start,
                    strict_close,
                    strict_close != 0,
                )?;
            }
            _ => {}
        }
        let mut sampling = sampling.clone();
        sampling.constraint = Some(self.bind_constraint(grammar)?);
        Ok(Some(Constrained { request: constrained, sampling }))
    }

    pub fn scheduler(&self) -> &Arc<TextGenerationScheduler<R>> {
        &self.scheduler
    }

    fn settings(&self) -> Settings {
        self.settings.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn update(&self, change: impl FnOnce(&mut Settings)) {
        change(&mut self.settings.write().unwrap_or_else(|e| e.into_inner()));
    }

    /// Overrides the public model IDs; empty keeps the current one. The first
    /// name is primary, the rest are additional served names.
    pub fn set_model_ids(&self, mut model_ids: Vec<String>) {
        if model_ids.is_empty() {
            return;
        }
        let extra = model_ids.split_off(1);
        self.update(|settings| {
            settings.model_id = model_ids.remove(0);
            settings.extra_model_ids = extra;
        });
    }

    /// The served model file and build, as `/props` reports them.
    pub fn set_served_artifact(&self, model_path: &str, build_info: &str) {
        self.update(|settings| {
            settings.model_path = model_path.to_owned();
            settings.build_info = build_info.to_owned();
        });
    }

    /// The server defaults: `max_tokens`, and `sampling` for the fields in
    /// `supplied`; the others follow the model preset
    /// ([`Self::set_sampling_preset`]).
    pub fn set_sampling_defaults(
        &self,
        max_tokens: usize,
        sampling: &SamplingConfig,
        supplied: SamplingOverrides,
    ) -> Result<()> {
        sampling.validate()?;
        self.update(|settings| {
            let defaults = &mut settings.sampling_defaults;
            defaults.max_tokens = max_tokens;
            defaults.sampling = sampling.clone();
            defaults.supplied = supplied;
        });
        Ok(())
    }

    /// The model whose recommended sampling fills unsupplied fields.
    pub fn set_sampling_preset(&self, model: TextModelPreset) {
        self.update(|settings| settings.sampling_defaults.model = model);
    }

    pub fn set_reasoning_defaults(&self, reasoning: ReasoningOptions) {
        self.update(|settings| settings.reasoning_defaults = reasoning);
    }

    /// `GenerateScheduled`: an empty prompt or a request cancelled before
    /// submission returns without generating.
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        prompt: Vec<Token>,
        request_start: Instant,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<&CancellationCheck>,
        on_token: Option<TokenCallback<'_>>,
        client_id: &str,
        prompt_context: Option<Arc<R::PromptContext>>,
        cache_prompt: bool,
        cache_persist: bool,
        cache_capture: bool,
        cache_prefix_tokens: usize,
        shared_prefix_tokens: usize,
        stop_sequences: &[String],
        lora: LoraSnapshot,
    ) -> Result<GenerationResult> {
        let mut result = GenerationResult {
            prompt_tokens: prompt.len(),
            client_id: if client_id.is_empty() { "anonymous".into() } else { client_id.to_owned() },
            ..GenerationResult::default()
        };
        if prompt.is_empty() {
            return Ok(result);
        }
        if is_cancelled.is_some_and(|check| check()) {
            result.cancelled = true;
            return Ok(result);
        }
        let mut request = self.scheduler.submit(
            prompt,
            max_tokens,
            sampling,
            is_cancelled.cloned(),
            on_token.is_some(),
            RequestMetadata {
                client_id: client_id.to_owned(),
                deadline: None,
                request_start,
                prompt_context,
                cache_prompt,
                cache_persist,
                cache_capture,
                cache_prefix_tokens,
                shared_prefix_tokens,
                stop_sequences: stop_sequences.to_vec(),
                stop_at_eos: true,
                return_progress: false,
                chat_template: false,
                lora,
            },
        )?;
        request.wait(on_token)
    }
}

impl<R: TextModelRunner> TextGenerationBackend for ScheduledBackend<R> {
    fn model_id(&self) -> String {
        self.settings().model_id
    }

    fn model_ids(&self) -> Vec<String> {
        let settings = self.settings();
        let mut ids = vec![settings.model_id];
        ids.extend(settings.extra_model_ids);
        ids
    }

    fn ready(&self) -> bool {
        true
    }

    fn max_context(&self) -> u32 {
        self.scheduler.max_context()
    }

    fn session_states(&self) -> Vec<SessionState> {
        self.scheduler.session_states()
    }

    fn shared_state(&self) -> Option<SharedState> {
        self.scheduler.shared_state_snapshot()
    }

    fn sampling_defaults(&self) -> SamplingDefaults {
        self.settings().sampling_defaults
    }

    fn reasoning_defaults(&self) -> ReasoningOptions {
        self.settings().reasoning_defaults
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        self.scheduler.runner().initial_output_state(request)
    }

    fn supports_images(&self) -> bool {
        self.scheduler.runner().supports_images()
    }

    fn model_path(&self) -> String {
        self.settings().model_path
    }

    fn build_info(&self) -> String {
        self.settings().build_info
    }

    fn device_lost(&self) -> bool {
        self.scheduler.device_lost()
    }

    fn fatal_failure(&self) -> Option<GenerationErrorCode> {
        self.scheduler.fatal_failure()
    }

    fn lora_count(&self) -> usize {
        self.lora.as_ref().map_or(0, |registry| registry.len())
    }

    fn lora_adapters(&self) -> Vec<LoraListing> {
        self.lora.as_ref().map_or_else(Vec::new, |registry| registry.list())
    }

    fn replace_lora(&self, entries: &[TextLoraScale]) -> Result<()> {
        match &self.lora {
            Some(registry) => registry.replace(entries),
            None => refuse_lora(entries),
        }
    }

    fn complete(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<&CancellationCheck>,
        on_token: Option<TokenCallback<'_>>,
        client_id: &str,
        stop_sequences: &[String],
        cache_prompt: bool,
        cache_persist: bool,
        cache_capture: bool,
    ) -> Result<GenerationResult> {
        let request_start = Instant::now();
        let lora = self.admit(&[])?;
        let tokens = self.scheduler.runner().tokenize(prompt)?;
        self.generate(
            tokens,
            request_start,
            max_tokens,
            sampling,
            is_cancelled,
            on_token,
            client_id,
            None,
            cache_prompt,
            cache_persist,
            cache_capture,
            0,
            0,
            stop_sequences,
            lora,
        )
    }

    fn chat(
        &self,
        request: &ChatRequest,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<&CancellationCheck>,
        on_token: Option<TokenCallback<'_>>,
    ) -> Result<GenerationResult> {
        let request_start = Instant::now();
        let lora = self.admit(&request.lora)?;
        self.chat_admitted(
            request,
            lora,
            request_start,
            max_tokens,
            sampling,
            is_cancelled,
            on_token,
        )
    }

    fn start_chat(
        &self,
        request: &ChatRequest,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<CancellationCheck>,
        stream_output: bool,
    ) -> Result<Option<Box<dyn GenerationRequest>>> {
        let request_start = Instant::now();
        let lora = self.admit(&request.lora)?;
        let (original, original_sampling) = (request, sampling);
        let constrained = self.constrain(request, sampling)?;
        let (request, sampling) = match &constrained {
            Some(constrained) => (&constrained.request, &constrained.sampling),
            None => (request, sampling),
        };
        let prompt = self.scheduler.runner().prepare_prompt(request)?;
        let Some(prompt) = prompt.filter(|prompt| !prompt.tokens.is_empty()) else {
            // As the generic fallback, prepare again when waited, keeping
            // the selection admitted now.
            return Ok(Some(Box::new(DeferredChat {
                backend: self.handle(),
                request: original.clone(),
                lora,
                max_tokens,
                sampling: original_sampling.clone(),
                external_cancellation: is_cancelled,
                waited: false,
                cancelled: Arc::new(AtomicBool::new(false)),
            })));
        };
        let budgeted = self.with_reasoning_budget(request, sampling, &prompt.tokens)?;
        let sampling = budgeted.as_ref().unwrap_or(sampling);
        let client_id = if request.client_id.is_empty() {
            "anonymous".to_owned()
        } else {
            request.client_id.clone()
        };
        let scheduled = self.scheduler.submit(
            prompt.tokens,
            max_tokens,
            sampling,
            is_cancelled,
            stream_output,
            RequestMetadata {
                client_id,
                deadline: None,
                request_start,
                prompt_context: prompt.context,
                cache_prompt: request.cache_prompt,
                cache_persist: request.cache_persist,
                cache_capture: request.cache_capture,
                cache_prefix_tokens: prompt.cache_prefix_tokens,
                shared_prefix_tokens: prompt.shared_prefix_tokens,
                stop_sequences: request.stop_sequences.clone(),
                stop_at_eos: true,
                return_progress: request.return_progress,
                chat_template: true,
                lora,
            },
        )?;
        Ok(Some(Box::new(ScheduledGenerationRequest {
            request: scheduled,
            initial: self.scheduler.runner().initial_output_state(request),
            decode: self.token_decoder(),
            // Parsing needs the model's dialect even without tool
            // constraints, e.g. Qwen's separator after `</think>`.
            tool_format: Some(self.scheduler.runner().tool_format()),
            qwen_verbatim_values: qwen_verbatim_values(self.scheduler.runner().as_ref(), request),
            tool_dialect: self.scheduler.runner().tool_dialect(),
            reasoning_markup: self.scheduler.runner().reasoning_markup(),
            reasoning_repeats: self.scheduler.runner().reasoning_repeats(),
        })))
    }

    fn start_complete(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<CancellationCheck>,
        stream_output: bool,
        ignore_eos: bool,
        client_id: &str,
        stop_sequences: &[String],
        return_progress: bool,
        cache_prompt: bool,
        cache_persist: bool,
        cache_capture: bool,
        lora: &[TextLoraScale],
    ) -> Result<Option<Box<dyn GenerationRequest>>> {
        let request_start = Instant::now();
        let lora = self.admit(lora)?;
        let tokens = self.scheduler.runner().tokenize(prompt)?;
        let scheduled = self.scheduler.submit(
            tokens,
            max_tokens,
            sampling,
            is_cancelled,
            stream_output,
            RequestMetadata {
                client_id: if client_id.is_empty() {
                    "anonymous".to_owned()
                } else {
                    client_id.to_owned()
                },
                deadline: None,
                request_start,
                prompt_context: None,
                cache_prompt,
                cache_persist,
                cache_capture,
                cache_prefix_tokens: 0,
                shared_prefix_tokens: 0,
                stop_sequences: stop_sequences.to_vec(),
                stop_at_eos: !ignore_eos,
                return_progress,
                chat_template: false,
                lora,
            },
        )?;
        Ok(Some(Box::new(ScheduledGenerationRequest {
            request: scheduled,
            initial: InitialOutputState::Content,
            decode: self.token_decoder(),
            tool_format: None,
            qwen_verbatim_values: false,
            tool_dialect: None,
            reasoning_markup: self.scheduler.runner().reasoning_markup(),
            reasoning_repeats: self.scheduler.runner().reasoning_repeats(),
        })))
    }

    fn count_tokens(&self, text: &str) -> usize {
        // C++ lets a tokenizer failure escape; no route counts tokens.
        self.scheduler.runner().tokenize(text).map_or(0, |tokens| tokens.len())
    }

    fn count_chat_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        // The preparation of chat(): constrained tool or format requests add
        // prompt text before the template renders. Counting happens before
        // context admission, as in llama.cpp, so a client can size an
        // oversized prompt; generation still enforces the context. An
        // adapter selection chat() would refuse is refused here.
        self.admit(&request.lora)?;
        let constrained = self.constrain(request, &SamplingConfig::default())?;
        let request = constrained.as_ref().map_or(request, |c| &c.request);
        self.scheduler.runner().count_prompt_tokens(request)
    }

    fn render_chat_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        // The same validation and preparation as count_chat_tokens(), so
        // the text is what chat() would tokenize.
        self.admit(&request.lora)?;
        let constrained = self.constrain(request, &SamplingConfig::default())?;
        let request = constrained.as_ref().map_or(request, |c| &c.request);
        self.scheduler.runner().render_prompt(request)
    }

    fn tokenize(&self, text: &str) -> Result<Option<Vec<Token>>> {
        // As complete() tokenizes a prompt.
        self.scheduler.runner().tokenize(text).map(Some)
    }

    fn token_pieces(&self, tokens: &[Token]) -> Result<Option<Vec<Vec<u8>>>> {
        let runner = self.scheduler.runner();
        tokens.iter().map(|&token| runner.decode(&[token])).collect::<Result<Vec<_>>>().map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `TestReasoningTokenCount`: reasoning counted in decoded tokens and in
    /// emitted text, without its delimiters.
    #[test]
    fn reasoning_token_count() {
        use InitialOutputState as State;
        let markup = ReasoningMarkup { start: "<a>\n", end: "</a>", model_opens: true };
        let count = |pieces: &[&str], initial: State| {
            let tokens: Vec<Token> = (0..pieces.len() as Token).collect();
            count_reasoning_tokens_decoded(&tokens, initial, &markup, &|token| {
                Ok(pieces[token as usize].as_bytes().to_vec())
            })
            .expect("count")
        };
        assert_eq!(
            count(&["x", "y", "</a>", "z"], State::Reasoning),
            2,
            "output inside reasoning counts to the close"
        );
        assert_eq!(
            count(&["x", "y", "z"], State::Reasoning),
            3,
            "unclosed reasoning counts to the end"
        );
        assert_eq!(
            count(&["<a>", "\n", "x", "</a>"], State::Reasoning),
            1,
            "a repeated opener is not reasoning"
        );
        assert_eq!(
            count(&["<a>", "\n", "x", "y", "</a>", "z"], State::Auto),
            2,
            "a model-opened block counts without its delimiters"
        );
        assert_eq!(
            count(&["<a>", "\n\n", "x", "</a>"], State::Auto),
            2,
            "a delimiter token merged with its neighbour still opens the block"
        );
        assert_eq!(
            count(&["<a>\n", "x", "y</", "a>"], State::Auto),
            2,
            "a token holding text before the close counts"
        );
        assert_eq!(
            count(&["x", "<a>\n", "y", "</a>"], State::Auto),
            0,
            "an automatic phase counts only a leading block"
        );
        assert_eq!(
            count(&[" \n", "<a>\n", "y", "</a>"], State::Auto),
            1,
            "blank text may precede the opener"
        );
        assert_eq!(count(&["<a>"], State::Auto), 0, "a partial opener");
        assert_eq!(
            count(&["<a>\n", "x"], State::Auto),
            1,
            "an unclosed model-opened block counts to the end"
        );
        assert_eq!(
            count(&["<a>\n", "x", "</a>"], State::Content),
            0,
            "text output has no reasoning"
        );
        assert_eq!(
            count(&["\n", "<a>\n", "x", "</a>"], State::ContentAfterReasoning),
            0,
            "text after reasoning the prompt closed has no reasoning"
        );
        assert_eq!(count(&[], State::Reasoning), 0, "no output counts nothing");

        // Pieces may carry markup the raw tokens do not spell; framing
        // tokens may have empty pieces.
        let in_text = |pieces: &[&str], initial: State| {
            let mut text = Vec::new();
            let mut ends = Vec::new();
            for piece in pieces {
                text.extend_from_slice(piece.as_bytes());
                ends.push(text.len());
            }
            count_reasoning_tokens(&text, &ends, initial, &markup)
        };
        assert_eq!(
            in_text(&["<a>\nx", "y", "", "</a>z"], State::Auto),
            2,
            "emitted reasoning counts the tokens that carry it"
        );
        assert_eq!(
            in_text(&["", "", "z"], State::Auto),
            0,
            "emitted text with no reasoning counts nothing"
        );
        assert_eq!(
            in_text(&["x", "</a>", "z"], State::Reasoning),
            1,
            "emitted reasoning the prompt opened counts to the close"
        );
    }
}
