//! Generated text as reasoning, content and tool calls (Gufo 0.39.0's
//! `src/serving/text/generation_parse/cpp/generation_parse.cpp` and the
//! markup selection of `src/serving/api/openai_chat.cpp`): the server side
//! of gufo-generation-parse. The parser keeps the rules; this host supplies
//! the request's markers, the Qwen and dialect call scanners and the tool
//! grammars.

use std::borrow::Cow;
use std::sync::Arc;

use gufo_core::json;
use gufo_core::json_constraint::{JsonConstraint, ToolFormat};
use gufo_core::text::{
    ChatRequest, Error, GenerationErrorCode, InitialOutputState, ReasoningMarkup, Result,
    ToolChoice, ToolDialect,
};
use gufo_generation_parse::config::{DialectScan, Envelope, QwenScan, Unsatisfied};
use gufo_generation_parse::parse::{emit_final, parse};
use gufo_generation_parse::quote::QuoteTracker;
use gufo_generation_parse::stream::utf8::Decoder;
use gufo_generation_parse::{self as generation, Config, Event, Host, Initial, Markup, Mode};

use crate::logprobs::TextSourceSpan;
use crate::tool_dialects::{Dialect, qwen};

/// Every known tool marker: the JSON fallback, whose grammar leaves text
/// before `<tool_call>` free, where models still write their native syntax,
/// and backends that do not report the admitted format.
const TOOL_MARKERS: [&str; 7] = [
    qwen::CALL_OPEN,
    "<｜DSML｜tool_calls｜>",
    "<｜DSML｜tool_calls>",
    "<DSML｜tool_calls｜>",
    "<DSML｜tool_calls>",
    "<tool_calls｜>",
    "<tool_calls>",
];

/// Closers eligible for removal immediately after an accepted call.
/// Standalone closers and XML remain literal; the declared-tool envelope
/// rule is separate.
const QWEN_CLOSERS: [&str; 4] = [
    qwen::PARAMETER_CLOSE,
    qwen::FUNCTION_CLOSE,
    qwen::CALL_CLOSE,
    // The client's envelope, whose block rules already strip it whole.
    "</invoke>",
];

/// Every known closer, for backends that do not report the admitted format.
const TOOL_CLOSERS: [&str; 9] = [
    // Qwen family.
    qwen::PARAMETER_CLOSE,
    qwen::FUNCTION_CLOSE,
    qwen::CALL_CLOSE,
    // Envelope dialects the clients and harness prompts render; Qwen models
    // echo these back verbatim, so they are framing here too.
    "</invoke>",
    "</function_results>",
    "</tool_calls>",
    // Model-native dialects, which this fallback admits like any other
    // opener.
    "</｜DSML｜parameter>",
    "</｜DSML｜invoke>",
    "</｜DSML｜tool_calls>",
];

/// Client envelope syntax is removed only when it names a declared tool, or
/// immediately echoes a call the parser accepted. Other XML stays content.
const ENVELOPE_HEADS: [&str; 1] = ["<invoke name="];
const ENVELOPE_PARAMETERS: [&str; 1] = ["<parameter name="];
const ENVELOPE_CLOSERS: [&str; 2] = ["</invoke>", "</parameter>"];

/// The call markup of one admitted request's tool dialect
/// (`GenerationMarkup`).
#[derive(Debug, Clone, Copy)]
pub struct GenerationMarkup {
    /// Openers that start a call; nothing else does.
    pub markers: &'static [&'static str],
    /// Complete native call headers which end a constrained reasoning phase.
    pub reasoning_markers: &'static [&'static str],
    pub closers: &'static [&'static str],
    /// The registered dialect whose scanner reads calls the host does not
    /// parse itself.
    pub dialect: Option<Dialect>,
    /// The host parses calls opened by the Qwen marker.
    pub qwen_calls: bool,
    /// The model writes Qwen values without framing newlines, so every byte
    /// of a value is data (`scan_qwen_tool_call`'s `verbatim_values`, Gufo
    /// #2023).
    pub qwen_verbatim_values: bool,
    /// A native grammar frames arguments before a value completes, so
    /// partial calls stream.
    pub native: bool,
    /// Whitespace after an explicit end of reasoning that is framing.
    pub reasoning_separator: &'static str,
}

impl Default for GenerationMarkup {
    fn default() -> Self {
        Self {
            markers: &[],
            reasoning_markers: &[],
            closers: &[],
            dialect: None,
            qwen_calls: false,
            qwen_verbatim_values: false,
            native: false,
            reasoning_separator: "\r\n",
        }
    }
}

/// The markup of the dialect the request admitted (`SelectToolMarkup`).
/// Other dialects' markers and closers are ordinary prose under its
/// grammar, not additional calls.
pub fn select_generation_markup(format: Option<ToolFormat>) -> GenerationMarkup {
    match format {
        // The JSON fallback has no native counterpart in llama.cpp. Its
        // grammar leaves text before <tool_call> unconstrained, where models
        // still write their native call syntax; keep recognizing every
        // opener there. Stripping follows the dialect the request admitted,
        // the client's envelope excepted, which no dialect admits and every
        // one of them parses.
        None | Some(ToolFormat::Json) => GenerationMarkup {
            markers: &TOOL_MARKERS,
            closers: if format.is_some() { &QWEN_CLOSERS } else { &TOOL_CLOSERS },
            dialect: Some(Dialect::DeepSeek),
            qwen_calls: true,
            ..GenerationMarkup::default()
        },
        Some(ToolFormat::Qwen) => GenerationMarkup {
            markers: &[qwen::CALL_OPEN],
            // A native function header, rather than a bare marker mentioned
            // in prose, permits the implicit reasoning boundary used by
            // llama.cpp's native parsers.
            reasoning_markers: &[qwen::NATIVE_CALL_OPEN],
            closers: &QWEN_CLOSERS,
            dialect: None,
            qwen_calls: true,
            qwen_verbatim_values: false,
            native: true,
            // Qwen's llama.cpp PEG uses `reasoning << content`: `<<`
            // consumes space().
            reasoning_separator: " \t\r\n\x0c\x0b",
        },
        Some(ToolFormat::DeepSeek) => registered(Dialect::DeepSeek),
        Some(ToolFormat::Gemma4) => registered(Dialect::Gemma4),
        Some(ToolFormat::Inkling2) => registered(Dialect::Inkling2),
    }
}

/// The markup of a request admitted with a runner's own dialect
/// (`SelectToolMarkup` of a registered identity).
pub fn dialect_generation_markup(dialect: &'static dyn ToolDialect) -> GenerationMarkup {
    registered(Dialect::Runner(dialect))
}

fn registered(dialect: Dialect) -> GenerationMarkup {
    GenerationMarkup {
        markers: dialect.markers(),
        reasoning_markers: dialect.reasoning_markers(),
        closers: dialect.closers(),
        dialect: Some(dialect),
        native: true,
        ..GenerationMarkup::default()
    }
}

/// What one response is parsed with (`GenerationSetup`).
#[derive(Clone, Copy)]
pub struct GenerationSetup<'a> {
    pub initial: InitialOutputState,
    pub reasoning: ReasoningMarkup,
    /// Content may open further thoughts (`ReasoningMarkup::repeats`,
    /// [`TextModelRunner::reasoning_repeats`](gufo_core::text::TextModelRunner::reasoning_repeats)).
    pub reasoning_repeats: bool,
    pub markup: GenerationMarkup,
    pub chat: &'a ChatRequest,
    /// Final content reports its source spans.
    pub track_spans: bool,
    /// Fed pieces are only buffered: tool deltas come from the final parse.
    pub buffered: bool,
}

/// The request fields the generation parser reads (`ParseSetup`);
/// `reasoning_repeats` is the runner's
/// [`reasoning_repeats`](gufo_core::text::TextModelRunner::reasoning_repeats).
pub fn parse_setup<'a>(
    chat: &'a ChatRequest,
    initial: InitialOutputState,
    reasoning: ReasoningMarkup,
    reasoning_repeats: bool,
    markup: GenerationMarkup,
) -> GenerationSetup<'a> {
    GenerationSetup {
        initial,
        reasoning,
        reasoning_repeats,
        markup,
        chat,
        track_spans: false,
        buffered: false,
    }
}

fn bytes(values: &[&str]) -> Vec<Vec<u8>> {
    values.iter().map(|value| value.as_bytes().to_vec()).collect()
}

fn no_memory(_: generation::Error) -> Error {
    Error::runtime("std::bad_alloc")
}

impl GenerationSetup<'_> {
    fn config(&self) -> Result<Config> {
        let markup = &self.markup;
        let mode = if self.chat.response_format.is_some() {
            Mode::Structured
        } else if self.chat.constrained_tools {
            Mode::ToolOnly
        } else {
            Mode::Plain
        };
        let tools = self
            .chat
            .tools
            .iter()
            .map(|tool| generation::Tool::new(tool.name.clone(), tool.parameters_json.as_bytes()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(no_memory)?;
        Ok(Config {
            initial: match self.initial {
                InitialOutputState::Auto => Initial::Auto,
                InitialOutputState::Reasoning => Initial::Reasoning,
                InitialOutputState::Content => Initial::Content,
                InitialOutputState::ContentAfterReasoning => Initial::ContentAfterReasoning,
            },
            mode,
            choice: match self.chat.tool_choice {
                ToolChoice::Auto => generation::ToolChoice::Auto,
                ToolChoice::None => generation::ToolChoice::None,
                ToolChoice::Required => generation::ToolChoice::Required,
            },
            track_spans: self.track_spans,
            buffered: self.buffered,
            reasoning: generation::Reasoning {
                open: self.reasoning.start.as_bytes().to_vec(),
                close: self.reasoning.end.as_bytes().to_vec(),
                repeats: self.reasoning_repeats && !self.reasoning.start.is_empty(),
            },
            markup: Markup {
                markers: bytes(markup.markers),
                reasoning_markers: bytes(markup.reasoning_markers),
                closers: bytes(markup.closers),
                qwen_calls: markup.qwen_calls,
                native: markup.native,
                dialect: markup.dialect.is_some(),
                // Equal openers carry no type, so the schema settles each
                // value.
                untyped_values: markup
                    .dialect
                    .and_then(|dialect| dialect.syntax()?.tagged.as_ref())
                    .is_some_and(|tags| tags.raw_value_open == tags.typed_value_open),
                reasoning_separator: markup.reasoning_separator.as_bytes().to_vec(),
                qwen_open: qwen::CALL_OPEN.as_bytes().to_vec(),
                envelope: Envelope {
                    heads: bytes(&ENVELOPE_HEADS),
                    parameters: bytes(&ENVELOPE_PARAMETERS),
                    closers: bytes(&ENVELOPE_CLOSERS),
                },
            },
            tools,
        })
    }

    fn host(&self) -> ParseHost {
        ParseHost {
            dialect: self.markup.dialect,
            qwen_verbatim_values: self.markup.qwen_verbatim_values,
            schemas: self.chat.tools.iter().map(|tool| tool.parameters_json.clone()).collect(),
            grammars: vec![None; self.chat.tools.len()],
        }
    }
}

/// The parser's callbacks (`GenerationStream::Host`): the Qwen scanner, the
/// dialect's scanner and the tool grammars, each compiled once.
struct ParseHost {
    dialect: Option<Dialect>,
    qwen_verbatim_values: bool,
    schemas: Vec<String>,
    /// Each tool's non-strict grammar once compiled; `Some(None)` when its
    /// schema does not compile.
    grammars: Vec<Option<Option<Arc<JsonConstraint>>>>,
}

impl ParseHost {
    fn grammar(&mut self, tool: usize) -> Option<Arc<JsonConstraint>> {
        let compiled = self.grammars[tool].get_or_insert_with(|| {
            let schema = json::parse_str(&self.schemas[tool]).ok()?;
            JsonConstraint::compile(&schema, false).ok()
        });
        compiled.clone()
    }
}

impl Host for ParseHost {
    fn qwen_scan(&mut self, text: &[u8]) -> std::result::Result<QwenScan, generation::Error> {
        Ok(qwen::scan_qwen_tool_call(text, self.qwen_verbatim_values))
    }

    fn dialect_scan(
        &mut self,
        text: &[u8],
        markers: &[&[u8]],
        partial: bool,
    ) -> std::result::Result<DialectScan, generation::Error> {
        let dialect = self.dialect.ok_or(generation::Error::Internal)?;
        Ok(dialect.scan(text, markers, partial))
    }

    /// An unfinished quotation is ambiguous: the parser keeps such a call
    /// only when its complete arguments satisfy the tool's non-strict
    /// grammar.
    fn grammar_accepts(
        &mut self,
        tool: usize,
        arguments: &[u8],
    ) -> std::result::Result<bool, generation::Error> {
        if tool >= self.schemas.len() {
            return Err(generation::Error::Internal);
        }
        let Some(grammar) = self.grammar(tool) else {
            return Ok(false);
        };
        let Ok(mut state) = grammar.start() else {
            return Ok(false);
        };
        for &byte in arguments {
            match grammar.advance(&state, byte) {
                Ok(next) => state = next,
                Err(_) => return Ok(false),
            }
        }
        Ok(grammar.complete(&state))
    }
}

/// The parser's result as the server reports it: false when the event
/// callback stopped the parse (`Host::Check`).
fn check(result: std::result::Result<(), generation::Error>) -> Result<bool> {
    match result {
        Ok(()) => Ok(true),
        Err(generation::Error::Stopped) => Ok(false),
        Err(generation::Error::ToolChoiceUnsatisfied(why)) => Err(Error::generation(
            GenerationErrorCode::ToolChoiceUnsatisfied,
            match why {
                Unsatisfied::NotCompleted => "model did not complete a declared tool call",
                Unsatisfied::NotProduced => "model did not produce a declared tool call",
            },
        )),
        Err(generation::Error::UnsafeStream) => {
            Err(Error::runtime("streamed tool call did not complete safely"))
        }
        Err(generation::Error::NoMemory) => Err(Error::runtime("std::bad_alloc")),
        Err(generation::Error::Internal) => Err(Error::logic("generation parser failed")),
    }
}

/// Text the parser reported. Its output is decoded UTF-8, cut at character
/// boundaries.
pub fn text(bytes: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(bytes)
}

/// Content spans as the log probabilities locate them.
pub fn source_spans(spans: &[generation::Span]) -> Vec<TextSourceSpan> {
    spans.iter().map(|span| TextSourceSpan { begin: span.begin, size: span.size }).collect()
}

/// A streamed response (`GenerationStream`). `feed` and `finish` return
/// false when `on_event` asked to stop, and fail for an unmet
/// `tool_choice: required`, a streamed call the final parse did not accept,
/// and internal failures; the stream then takes no more input.
pub struct GenerationStream {
    stream: generation::Stream,
    host: ParseHost,
}

impl GenerationStream {
    pub fn new(setup: &GenerationSetup<'_>) -> Result<Self> {
        Ok(Self { stream: generation::Stream::new(setup.config()?), host: setup.host() })
    }

    pub fn feed(
        &mut self,
        bytes: &[u8],
        on_event: &mut dyn FnMut(Event<'_>) -> bool,
    ) -> Result<bool> {
        check(self.stream.feed(bytes, &mut self.host, &mut |event: Event<'_>| on_event(event)))
    }

    pub fn finish(
        &mut self,
        enforce_required: bool,
        interrupted: bool,
        on_event: &mut dyn FnMut(Event<'_>) -> bool,
    ) -> Result<bool> {
        check(self.stream.finish(
            enforce_required,
            interrupted,
            &mut self.host,
            &mut |event: Event<'_>| on_event(event),
        ))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GeneratedCall {
    pub name: String,
    /// The arguments object as JSON, numbers as the model spelled them.
    pub arguments: String,
}

#[derive(Debug, Clone, Default)]
pub struct GeneratedText {
    pub text: String,
    pub reasoning: String,
    pub calls: Vec<GeneratedCall>,
    pub hide_tool_markup: bool,
    pub spans: Vec<TextSourceSpan>,
}

/// Parses a whole response, which may hold malformed UTF-8
/// (`ParseGeneratedText`); fails as [`GenerationStream`] does.
pub fn parse_generated_text(
    setup: &GenerationSetup<'_>,
    response: &[u8],
    enforce_required: bool,
) -> Result<GeneratedText> {
    let config = setup.config()?;
    let mut host = setup.host();
    let mut decoded = Vec::new();
    check(Decoder::default().push(response, true, &mut decoded))?;
    let parsed = parse(
        &decoded,
        &config,
        enforce_required,
        false,
        config.track_spans,
        &mut QuoteTracker::default(),
        &mut host,
    );
    let parsed = match parsed {
        Ok(parsed) => parsed,
        Err(failure) => {
            check(Err(failure))?;
            return Err(Error::logic("generation parser stopped"));
        }
    };
    let mut generated = GeneratedText::default();
    let mut collect = |event: Event<'_>| {
        match event {
            Event::FinalReasoning { text: reasoning } => {
                generated.reasoning = text(reasoning).into_owned()
            }
            Event::FinalContent { text: content, spans } => {
                generated.text = text(content).into_owned();
                generated.spans = source_spans(spans);
            }
            Event::FinalCall { name, arguments, .. } => generated.calls.push(GeneratedCall {
                name: text(name).into_owned(),
                arguments: text(arguments).into_owned(),
            }),
            Event::FinalEnd { hide_tool_markup } => generated.hide_tool_markup = hide_tool_markup,
            _ => {}
        }
        true
    };
    if !check(emit_final(&parsed, &mut collect))? {
        return Err(Error::logic("generation parser stopped"));
    }
    Ok(generated)
}
