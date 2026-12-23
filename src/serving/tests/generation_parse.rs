//! The generation parser over Gufo 0.39.0's corpus
//! (`tests/serving/text/generation_parse_test.cpp`), with the real Qwen and
//! DeepSeek scanners and tool grammars.
//!
//! Each case's events at its recorded token boundaries, buffered, and from
//! the whole-response parse must equal
//! `fixtures/generation_parse/expected/<corpus>.json`, which Gufo's parser
//! wrote. Split one byte at a time and at two-piece splits, and under
//! deterministic mutations (truncation, quoting, malformed UTF-8, Python
//! literals), what a client assembles must not depend on the split except
//! in the documented ways counted in the expected file, and a stream's
//! final events must equal the whole-response parse.
//!
//! The `ledger` cases register an invented provider dialect through Gufo's
//! extension dialect registry, which rusty-gufo does not have; they are
//! skipped and counted. The `tagged` cases (Gufo #2185) run with Gufo's
//! test scanner as a runner dialect ([`Tagged`]). The ignored `exhaustive`
//! test splits and truncates long responses at every byte too, not only at
//! a stride, and does not check the split-dependence counts.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use gufo_core::json;
use gufo_core::json_constraint::{JsonConstraint, TaggedArguments, ToolFormat, ToolSyntax};
use gufo_core::text::{
    ChatRequest, ChatTool, DialectScan, Error, GenerationErrorCode, InitialOutputState,
    OutputGrammar, ReasoningMarkup, ScannedArgument, ScannedCall, ToolChoice, ToolDialect,
};
use gufo_generation_parse::Event as ParseEvent;
use gufo_json::{Limits, Number, Numbers, Object, Value};
use gufo_serve::generation_parse::{
    GenerationMarkup, GenerationSetup, GenerationStream, dialect_generation_markup,
    parse_generated_text, select_generation_markup,
};

/// The dialect of Gufo's extension registry that rusty-gufo cannot register.
const EXTENSION_DIALECT: &str = "ledger";

/// The request as the parser reads it.
#[derive(Clone)]
struct Setup {
    dialect: Option<String>,
    reasoning: ReasoningMarkup,
    reasoning_repeats: bool,
    initial: InitialOutputState,
    response_format: bool,
    constrained_tools: bool,
    choice: ToolChoice,
    tools: Vec<ChatTool>,
    track_spans: bool,
    buffered: bool,
}

#[derive(Clone)]
struct Case {
    name: String,
    setup: Setup,
    interrupted: bool,
    pieces: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Reasoning,
    Content,
    Tool,
    FinalReasoning,
    FinalContent,
    FinalCall,
    FinalEnd,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning",
            Self::Content => "content",
            Self::Tool => "tool",
            Self::FinalReasoning => "final_reasoning",
            Self::FinalContent => "final_content",
            Self::FinalCall => "final_call",
            Self::FinalEnd => "final_end",
        }
    }
}

/// One parser event, owning its text.
#[derive(Clone)]
struct Event {
    kind: Kind,
    text: Vec<u8>,
    name: Vec<u8>,
    arguments: Vec<u8>,
    spans: Vec<(usize, usize)>,
    index: usize,
    begin: bool,
    complete: bool,
    hide_tool_markup: bool,
}

impl Event {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            text: Vec::new(),
            name: Vec::new(),
            arguments: Vec::new(),
            spans: Vec::new(),
            index: 0,
            begin: false,
            complete: false,
            hide_tool_markup: false,
        }
    }

    fn recorded(event: ParseEvent<'_>) -> Self {
        let spans = |spans: &[gufo_generation_parse::Span]| {
            spans.iter().map(|span| (span.begin, span.size)).collect()
        };
        match event {
            ParseEvent::ReasoningDelta { text, spans: located } => {
                Self { text: text.to_vec(), spans: spans(located), ..Self::new(Kind::Reasoning) }
            }
            ParseEvent::ContentDelta { text, spans: located } => {
                Self { text: text.to_vec(), spans: spans(located), ..Self::new(Kind::Content) }
            }
            ParseEvent::ToolDelta { index, name, arguments, begin, complete } => Self {
                index,
                name: name.to_vec(),
                arguments: arguments.to_vec(),
                begin,
                complete,
                ..Self::new(Kind::Tool)
            },
            ParseEvent::FinalReasoning { text } => {
                Self { text: text.to_vec(), ..Self::new(Kind::FinalReasoning) }
            }
            ParseEvent::FinalContent { text, spans: located } => {
                Self { text: text.to_vec(), spans: spans(located), ..Self::new(Kind::FinalContent) }
            }
            ParseEvent::FinalCall { index, name, arguments } => Self {
                index,
                name: name.to_vec(),
                arguments: arguments.to_vec(),
                ..Self::new(Kind::FinalCall)
            },
            ParseEvent::FinalEnd { hide_tool_markup } => {
                Self { hide_tool_markup, ..Self::new(Kind::FinalEnd) }
            }
        }
    }
}

/// How a parse ended: completely, with tool_choice required unmet (no call
/// produced, or a constrained call not completed), or with a streamed call
/// the final parse did not accept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Outcome {
    #[default]
    Complete,
    NotProduced,
    NotCompleted,
    UnsafeStream,
}

impl Outcome {
    fn name(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::NotProduced => "tool call not produced",
            Self::NotCompleted => "tool call not completed",
            Self::UnsafeStream => "unsafe stream",
        }
    }

    fn of(error: &Error) -> Self {
        if error.generation_code() == Some(GenerationErrorCode::ToolChoiceUnsatisfied) {
            return if error.message().contains("complete") {
                Self::NotCompleted
            } else {
                Self::NotProduced
            };
        }
        assert_eq!(error.message(), "streamed tool call did not complete safely");
        Self::UnsafeStream
    }
}

#[derive(Clone, Default)]
struct Run {
    outcome: Outcome,
    events: Vec<Event>,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(hex: &str) -> Vec<u8> {
    let digit = |c: u8| if c <= b'9' { c - b'0' } else { c - b'a' + 10 };
    hex.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[high, low]| digit(high) * 16 + digit(low))
        .collect()
}

fn string(text: &str) -> Value {
    Value::String(text.to_owned())
}

fn number(value: usize) -> Value {
    Value::Number(Number::new(value as f64).expect("finite"))
}

fn object(members: Vec<(&str, Value)>) -> Value {
    let mut object = Object::new();
    for (key, value) in members {
        object.push(key.to_owned(), value).expect("member");
    }
    Value::Object(object)
}

fn dump(value: &Value) -> String {
    gufo_json::dump(value, Numbers::Canonical).expect("dump")
}

/// Text as a JSON string, or `{"hex": ...}` when it is not UTF-8, as pieces
/// are stored in the corpus.
fn text(bytes: &[u8]) -> Value {
    match std::str::from_utf8(bytes) {
        Ok(text) => string(text),
        Err(_) => object(vec![("hex", Value::String(hex(bytes)))]),
    }
}

/// One event as the expected files spell it: [kind, fields..., spans].
/// Reasoning and content: [kind, text]; tool deltas: ["tool", index, name,
/// arguments, "begin"?, "complete"?]; final calls: ["final_call", index,
/// name, arguments]; ["final_end", "hide" | "show"]. Source spans follow as
/// [[begin, size], ...] when there are any.
fn event_json(event: &Event) -> Value {
    let mut out = vec![string(event.kind.name())];
    match event.kind {
        Kind::Tool | Kind::FinalCall => {
            out.push(number(event.index));
            out.push(text(&event.name));
            out.push(text(&event.arguments));
            if event.begin {
                out.push(string("begin"));
            }
            if event.complete {
                out.push(string("complete"));
            }
        }
        Kind::FinalEnd => out.push(string(if event.hide_tool_markup { "hide" } else { "show" })),
        _ => out.push(text(&event.text)),
    }
    if !event.spans.is_empty() {
        out.push(Value::Array(
            event
                .spans
                .iter()
                .map(|&(begin, size)| Value::Array(vec![number(begin), number(size)]))
                .collect(),
        ));
    }
    Value::Array(out)
}

/// A run's events, then ["error", outcome] unless it completed.
fn run_json(run: &Run) -> Value {
    let mut out: Vec<Value> = run.events.iter().map(event_json).collect();
    if run.outcome != Outcome::Complete {
        out.push(Value::Array(vec![string("error"), string(run.outcome.name())]));
    }
    Value::Array(out)
}

fn markup(dialect: Option<&str>) -> GenerationMarkup {
    match dialect {
        None => select_generation_markup(None),
        Some("json") => select_generation_markup(Some(ToolFormat::Json)),
        Some("qwen") => select_generation_markup(Some(ToolFormat::Qwen)),
        Some("deepseek") => select_generation_markup(Some(ToolFormat::DeepSeek)),
        Some("inkling2-json") => select_generation_markup(Some(ToolFormat::Inkling2)),
        Some("tagged") => dialect_generation_markup(&Tagged),
        // A dialect nobody registered has no markup (`SelectToolMarkup`).
        Some(_) => GenerationMarkup::default(),
    }
}

const TAG_OPEN: &[u8] = b"<<tag:";
const TAG_CLOSE: &[u8] = b"<</tag>>";

/// Gufo #2185's tagged test dialect, whose values carry no type, as
/// MiniMax-M3.1's `<days>3</days>`: `<<tag:NAME>><KEY>VALUE</KEY>...<</tag>>`,
/// with nested values as elements (`<item>`). Its scanner guesses as such an
/// extension does: nested elements and a value that parses whole as JSON are
/// JSON, anything else a string. The declared schema then decides
/// (`RegisterTaggedToolDialect`, `ScanTaggedToolCalls`).
struct Tagged;

impl ToolDialect for Tagged {
    fn id(&self) -> &str {
        "tagged"
    }

    fn markers(&self) -> &'static [&'static str] {
        &["<<tag:"]
    }

    fn closers(&self) -> &'static [&'static str] {
        &["<</tag>>"]
    }

    /// Gufo's syntax closes each value with `</KEY>` (`value_close_prefix`
    /// and `value_close_suffix`, Gufo #2016) and spells nested values with
    /// `xml_item`; neither is carried over, and the parser reads only that
    /// both value openers are equal.
    fn syntax(&self) -> &ToolSyntax {
        static SYNTAX: LazyLock<ToolSyntax> = LazyLock::new(|| ToolSyntax {
            open: "<<tag:".into(),
            name_suffix: ">>".into(),
            close: "<</tag>>".into(),
            name_delimiters: ">".into(),
            tagged: Some(TaggedArguments {
                parameter_open: "<".into(),
                raw_value_open: ">".into(),
                typed_value_open: ">".into(),
                ..TaggedArguments::default()
            }),
            ..ToolSyntax::default()
        });
        &SYNTAX
    }

    fn scan(&self, text: &[u8], markers: &[&[u8]], partial: bool) -> DialectScan {
        assert_eq!(markers, [TAG_OPEN], "the scanner receives its own markers");
        let mut scan = DialectScan::default();
        let mut cursor = 0;
        while let Some(begin) = find_from(text, TAG_OPEN, cursor) {
            let Some(name_end) = find_from(text, b">>", begin + TAG_OPEN.len()) else {
                return scan;
            };
            let mut call = ScannedCall {
                name: text[begin + TAG_OPEN.len()..name_end].to_vec(),
                ..ScannedCall::default()
            };
            let mut at = name_end + 2;
            loop {
                let rest = &text[at..];
                if rest.starts_with(TAG_CLOSE) {
                    call.valid = true;
                    call.complete = true;
                    cursor = at + TAG_CLOSE.len();
                    scan.spans.push((begin, cursor));
                    scan.calls.push(call);
                    break;
                }
                let opens_key = !TAG_CLOSE.starts_with(rest) && rest.first() == Some(&b'<');
                let Some(key_end) = find(rest, b">").filter(|_| opens_key) else {
                    // A call later text could still complete is reported
                    // unfinished.
                    if partial && rest.first().is_none_or(|&byte| byte == b'<') {
                        scan.calls.push(call);
                    }
                    return scan;
                };
                let key = &rest[1..key_end];
                let closer = [b"</", key, b">"].concat();
                let Some(value_end) = find_from(rest, &closer, key_end + 1) else {
                    if partial {
                        // Hold back a closer that may be arriving, so the
                        // value only grows.
                        let value = &rest[key_end + 1..];
                        let value = &value[..find(value, b"<").unwrap_or(value.len())];
                        call.unfinished = Some(ScannedArgument {
                            name: key.to_vec(),
                            value: value.to_vec(),
                            is_string: true,
                        });
                        scan.calls.push(call);
                    }
                    return scan;
                };
                call.arguments.push(guess(key, &rest[key_end + 1..value_end]));
                at += value_end + closer.len();
            }
        }
        scan
    }
}

/// `text` as JSON, when it parses whole (`ParsesAsJson`).
fn tagged_json(text: &[u8]) -> Option<Value> {
    gufo_json::parse_value(text, Limits::NONE).ok()
}

/// Nested elements, `<KEY>VALUE</KEY>` separated by whitespace, read back as
/// JSON: `<item>` children are an array, others an object's members, and a
/// leaf is JSON when it parses as JSON. Repeated tags of one name do not
/// nest (`ReadTaggedElements`).
fn read_tagged_elements(text: &[u8]) -> Option<Value> {
    let skip = |mut at: usize| {
        while text.get(at).is_some_and(|byte| b" \t\r\n".contains(byte)) {
            at += 1;
        }
        at
    };
    let mut elements = Vec::new();
    let mut at = skip(0);
    while at < text.len() {
        let key_end = find_from(text, b">", at)?;
        if text[at] != b'<' || text[at + 1] == b'/' {
            return None;
        }
        let key = &text[at + 1..key_end];
        let closer = [b"</", key, b">"].concat();
        let end = find_from(text, &closer, key_end + 1)?;
        let inner = &text[key_end + 1..end];
        let value = read_tagged_elements(inner)
            .or_else(|| tagged_json(inner))
            .unwrap_or_else(|| Value::String(String::from_utf8_lossy(inner).into_owned()));
        elements.push((String::from_utf8_lossy(key).into_owned(), value));
        at = skip(end + closer.len());
    }
    if elements.is_empty() {
        return None;
    }
    if elements.iter().all(|(key, _)| key == "item") {
        return Some(Value::Array(elements.into_iter().map(|(_, value)| value).collect()));
    }
    let mut members = Object::new();
    for (key, value) in elements {
        members.push(key, value).expect("member");
    }
    Some(Value::Object(members))
}

/// The scanner's reading of one argument.
fn guess(name: &[u8], value: &[u8]) -> ScannedArgument {
    if let Some(nested) = read_tagged_elements(value) {
        return ScannedArgument {
            name: name.to_vec(),
            value: dump(&nested).into_bytes(),
            is_string: false,
        };
    }
    ScannedArgument {
        name: name.to_vec(),
        value: value.to_vec(),
        is_string: tagged_json(value).is_none(),
    }
}

/// Any response format: the parser only reads that there is one.
fn response_format() -> OutputGrammar {
    let schema =
        json::parse_str(r#"{"type":"object","properties":{},"additionalProperties":false}"#)
            .expect("schema");
    OutputGrammar(JsonConstraint::compile(&schema, true).expect("grammar"))
}

fn chat(setup: &Setup) -> ChatRequest {
    ChatRequest {
        response_format: setup.response_format.then(response_format),
        constrained_tools: setup.constrained_tools,
        tool_choice: setup.choice,
        tools: setup.tools.clone(),
        ..ChatRequest::default()
    }
}

fn production<'a>(setup: &Setup, chat: &'a ChatRequest) -> GenerationSetup<'a> {
    GenerationSetup {
        initial: setup.initial,
        reasoning: setup.reasoning,
        reasoning_repeats: setup.reasoning_repeats,
        markup: markup(setup.dialect.as_deref()),
        chat,
        track_spans: setup.track_spans,
        buffered: setup.buffered,
    }
}

/// Streams `pieces` as the Chat, Responses and Messages handlers do, then
/// finishes with `enforce_required = !interrupted`.
fn stream(setup: &Setup, pieces: &[&[u8]], interrupted: bool) -> Run {
    let chat = chat(setup);
    let production = production(setup, &chat);
    let mut events = Vec::new();
    let mut record = |event: ParseEvent<'_>| {
        events.push(Event::recorded(event));
        true
    };
    let streamed = (|| {
        let mut parser = GenerationStream::new(&production)?;
        for piece in pieces {
            assert!(parser.feed(piece, &mut record)?, "the parser streams every piece");
        }
        assert!(parser.finish(!interrupted, interrupted, &mut record)?, "the parser finishes");
        Ok::<_, Error>(())
    })();
    let outcome = streamed.err().map_or(Outcome::Complete, |error| Outcome::of(&error));
    Run { outcome, events }
}

/// Parses a whole response as the buffered Chat handler does, in the order
/// of a stream's final events.
fn parse(setup: &Setup, response: &[u8], enforce_required: bool) -> Run {
    let chat = chat(setup);
    let parsed = match parse_generated_text(&production(setup, &chat), response, enforce_required) {
        Ok(parsed) => parsed,
        Err(error) => return Run { outcome: Outcome::of(&error), events: Vec::new() },
    };
    let mut events = vec![
        Event { text: parsed.reasoning.into_bytes(), ..Event::new(Kind::FinalReasoning) },
        Event {
            text: parsed.text.into_bytes(),
            spans: parsed.spans.iter().map(|span| (span.begin, span.size)).collect(),
            ..Event::new(Kind::FinalContent)
        },
    ];
    for (index, call) in parsed.calls.into_iter().enumerate() {
        events.push(Event {
            index,
            name: call.name.into_bytes(),
            arguments: call.arguments.into_bytes(),
            ..Event::new(Kind::FinalCall)
        });
    }
    events.push(Event { hide_tool_markup: parsed.hide_tool_markup, ..Event::new(Kind::FinalEnd) });
    Run { outcome: Outcome::Complete, events }
}

/// What [`assembled`] leaves out, for the explanations below.
#[derive(Default)]
struct Leave {
    reasoning_whitespace: bool,
    tools: BTreeSet<usize>,
}

/// What a client assembles from a stream: the joined deltas and the final
/// events. Equal across splits of one response.
fn assembled(run: &Run, leave: &Leave) -> String {
    #[derive(Default)]
    struct Tool {
        name: Vec<u8>,
        arguments: Vec<u8>,
        complete: bool,
    }
    let mut reasoning = Vec::new();
    let mut content = Vec::new();
    let mut tools = BTreeMap::<usize, Tool>::new();
    let mut out = format!("{}\n", run.outcome.name());
    for event in &run.events {
        match event.kind {
            Kind::Reasoning => reasoning.extend_from_slice(&event.text),
            Kind::Content => content.extend_from_slice(&event.text),
            Kind::Tool => {
                let tool = tools.entry(event.index).or_default();
                if event.begin {
                    tool.name.clone_from(&event.name);
                }
                tool.arguments.extend_from_slice(&event.arguments);
                tool.complete = event.complete;
            }
            _ => {
                let copy = Event { spans: Vec::new(), ..event.clone() };
                out += &dump(&event_json(&copy));
                out.push('\n');
            }
        }
    }
    if leave.reasoning_whitespace {
        let kept =
            reasoning.iter().rposition(|byte| !b" \t\r\n".contains(byte)).map_or(0, |at| at + 1);
        reasoning.truncate(kept);
    }
    out += &format!("reasoning {}\n", dump(&text(&reasoning)));
    out += &format!("content {}\n", dump(&text(&content)));
    for (index, tool) in &tools {
        if !leave.tools.contains(index) {
            out += &format!(
                "tool #{index} {} {}{}\n",
                dump(&text(&tool.name)),
                dump(&text(&tool.arguments)),
                if tool.complete { " complete" } else { "" }
            );
        }
    }
    out
}

/// The final events of a stream, which must equal the whole-response parse.
fn finals(run: &Run) -> Run {
    Run {
        outcome: run.outcome,
        events: run
            .events
            .iter()
            .filter(|event| event.kind >= Kind::FinalReasoning)
            .cloned()
            .collect(),
    }
}

/// Responses longer than this are split and truncated at every `stride`-th
/// byte rather than at all of them, unless exhaustive.
const EXHAUSTIVE_BYTES: usize = 96;

#[derive(Default)]
struct Totals {
    exhaustive: bool,
    cases: usize,
    runs: usize,
    failures: Vec<String>,
}

impl Totals {
    fn stride(&self, size: usize) -> usize {
        if self.exhaustive || size <= EXHAUSTIVE_BYTES { 1 } else { size / 48 }
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn find_from(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    find(haystack.get(from..)?, needle).map(|at| at + from)
}

/// Why a stream assembles differently from the whole response, when that
/// is by design; nothing when it is unexplained.
fn explained(item: &Case, whole: &Run, run: &Run) -> Option<&'static str> {
    // Partial calls stream only from multi-piece input; one the final parse
    // rejects ends the stream with an error.
    if run.outcome == Outcome::UnsafeStream && whole.outcome != Outcome::UnsafeStream {
        return Some("a streamed call was retracted");
    }
    // A stream that ends in an error is not a response; only the error must
    // agree.
    if run.outcome != Outcome::Complete && run.outcome == whole.outcome {
        return Some("failed as the whole response did");
    }
    // An interrupted turn drops a call it had begun streaming: everything a
    // client assembled agrees once the calls missing from the final events
    // are left out.
    if item.interrupted && run.outcome == Outcome::Complete {
        let dropped = |stream: &Run| {
            let finals: BTreeSet<usize> = stream
                .events
                .iter()
                .filter(|event| event.kind == Kind::FinalCall)
                .map(|event| event.index)
                .collect();
            let begun: BTreeSet<usize> = stream
                .events
                .iter()
                .filter(|event| event.kind == Kind::Tool && event.begin)
                .map(|event| event.index)
                .collect();
            Leave { tools: begun.difference(&finals).copied().collect(), ..Leave::default() }
        };
        let leave = dropped(run);
        if !leave.tools.is_empty() && assembled(run, &leave) == assembled(whole, &dropped(whole)) {
            return Some("an interrupted turn dropped a begun call");
        }
    }
    // A marker inside a fence still open when it arrives switches the
    // stream to tool mode; the rest of the reasoning then streams from the
    // final, trimmed reasoning.
    let whitespace = Leave { reasoning_whitespace: true, ..Leave::default() };
    if assembled(run, &whitespace) == assembled(whole, &whitespace) {
        return Some("streamed reasoning lost trailing whitespace");
    }
    None
}

/// A stream's final events equal the parse of the same bytes, unless the
/// stream retracted a call it had streamed.
fn same_finals(label: &str, stream: &Run, parse: &Run, totals: &mut Totals) {
    totals.runs += 1;
    if stream.outcome == Outcome::UnsafeStream {
        return;
    }
    let finals = dump(&run_json(&finals(stream)));
    let parsed = dump(&run_json(parse));
    if finals != parsed {
        totals.failures.push(format!(
            "{label}: final events differ from the parse\n    stream {finals}\n    parse  {parsed}"
        ));
    }
}

type Counts = BTreeMap<&'static str, usize>;

/// Every split of one response: what a client assembles does not depend on
/// the split except in the explained ways, counted in `explained`, and
/// every stream's final events equal the parse.
fn splits(item: &Case, prefix: &str, response: &[u8], counts: &mut Counts, totals: &mut Totals) {
    let parse = parse(&item.setup, response, !item.interrupted);
    let whole = stream(&item.setup, &[response], item.interrupted);
    same_finals(&format!("{} [{prefix}whole]", item.name), &whole, &parse, totals);
    let reference = assembled(&whole, &Leave::default());
    let mut splits: Vec<(String, Vec<&[u8]>)> = Vec::new();
    if prefix.is_empty() {
        splits.push(("recorded".to_owned(), item.pieces.iter().map(Vec::as_slice).collect()));
    }
    splits.push(("bytes".to_owned(), response.chunks(1).collect()));
    let mut at = 1;
    while at < response.len() {
        splits.push((format!("split {at}"), vec![&response[..at], &response[at..]]));
        at += totals.stride(response.len());
    }
    for (name, pieces) in splits {
        let label = format!("{} [{prefix}{name}]", item.name);
        let run = stream(&item.setup, &pieces, item.interrupted);
        same_finals(&label, &run, &parse, totals);
        let assembled = assembled(&run, &Leave::default());
        if assembled == reference {
            continue;
        }
        if let Some(reason) = explained(item, &whole, &run) {
            *counts.entry(reason).or_default() += 1;
            continue;
        }
        totals.failures.push(format!(
            "{label}: split-dependent\n  whole:\n{reference}  this split:\n{assembled}"
        ));
    }
}

fn replaced(text: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = find(rest, from) {
        out.extend_from_slice(&rest[..at]);
        out.extend_from_slice(to);
        rest = &rest[at + from.len()..];
    }
    out.extend_from_slice(rest);
    out
}

/// Deterministic mutations of every case: truncation at every byte, the
/// response quoted inline and in a fence, malformed UTF-8 in the middle,
/// and Python literals for JSON ones.
fn mutations(item: &Case, response: &[u8], counts: &mut Counts, totals: &mut Totals) {
    let mut at = 0;
    while at < response.len() {
        let prefix = &response[..at];
        same_finals(
            &format!("{} [truncated {at}]", item.name),
            &stream(&item.setup, &[prefix], true),
            &parse(&item.setup, prefix, false),
            totals,
        );
        at += totals.stride(response.len());
    }
    let middle = response.len() / 2;
    let joined = |parts: &[&[u8]]| parts.concat();
    let variants = [
        ("fenced", joined(&[b"```\n", response, b"\n```\n"])),
        ("inline", joined(&[b"`", response, b"`"])),
        ("malformed", joined(&[&response[..middle], b"\xff", &response[middle..]])),
        ("split scalar", joined(&[&response[..middle], b"\xe2\x82", &response[middle..]])),
        (
            "python literals",
            replaced(
                &replaced(&replaced(response, b"true", b"True"), b"false", b"False"),
                b"null",
                b"None",
            ),
        ),
    ];
    for (name, mutated) in variants {
        if mutated != response {
            splits(item, &format!("{name} "), &mutated, counts, totals);
        }
    }
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    gufo_json::parse_value(&bytes, Limits::NONE)
        .unwrap_or_else(|e| panic!("{}: {e:?}", path.display()))
}

fn member<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or_else(|| panic!("member {key}"))
}

fn member_str<'a>(value: &'a Value, key: &str) -> &'a str {
    member(value, key).as_str().unwrap_or_else(|| panic!("string {key}"))
}

fn member_bool(value: &Value, key: &str) -> bool {
    member(value, key).as_bool().unwrap_or_else(|| panic!("bool {key}"))
}

fn items(value: &Value) -> &[Value] {
    value.as_array().expect("array")
}

fn initial(name: &str) -> InitialOutputState {
    match name {
        "auto" => InitialOutputState::Auto,
        "reasoning" => InitialOutputState::Reasoning,
        "content" => InitialOutputState::Content,
        "content_after_reasoning" => InitialOutputState::ContentAfterReasoning,
        other => panic!("unknown initial output state {other}"),
    }
}

fn choice(name: &str) -> ToolChoice {
    match name {
        "none" => ToolChoice::None,
        "required" => ToolChoice::Required,
        "auto" => ToolChoice::Auto,
        other => panic!("unknown tool choice {other}"),
    }
}

/// The corpus's reasoning delimiters, which the parser's setup holds as
/// static text.
fn delimiter(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

fn piece(value: &Value) -> Vec<u8> {
    match value.as_str() {
        Some(text) => text.as_bytes().to_vec(),
        None => unhex(member_str(value, "hex")),
    }
}

fn load(path: &Path) -> Vec<Case> {
    let corpus = read_json(path);
    let tool_sets = corpus.get("tool_sets");
    items(member(&corpus, "cases"))
        .iter()
        .map(|entry| {
            let reasoning = items(member(entry, "reasoning"));
            let mut tools = member(entry, "tools");
            if let Some(index) = tools.as_number() {
                tools = &items(tool_sets.expect("tool_sets"))[index.value() as usize];
            }
            let setup = Setup {
                dialect: entry.get("dialect").and_then(Value::as_str).map(str::to_owned),
                reasoning: ReasoningMarkup {
                    start: delimiter(reasoning[0].as_str().expect("open")),
                    end: delimiter(reasoning[1].as_str().expect("close")),
                    model_opens: false,
                },
                // The corpus records no repeating reasoning.
                reasoning_repeats: false,
                initial: initial(member_str(entry, "initial")),
                response_format: member_bool(entry, "response_format"),
                constrained_tools: member_bool(entry, "constrained_tools"),
                choice: choice(member_str(entry, "tool_choice")),
                tools: items(tools)
                    .iter()
                    .map(|tool| ChatTool {
                        name: member_str(tool, "name").to_owned(),
                        parameters_json: member_str(tool, "parameters_json").to_owned(),
                        ..ChatTool::default()
                    })
                    .collect(),
                track_spans: member_bool(entry, "track_spans"),
                buffered: member_bool(entry, "buffered"),
            };
            Case {
                name: member_str(entry, "name").to_owned(),
                setup,
                interrupted: member_bool(entry, "interrupted"),
                pieces: items(member(entry, "pieces")).iter().map(piece).collect(),
            }
        })
        .collect()
}

/// The expected results of one case. "stream": its events at the recorded
/// boundaries; "buffered": the same with the pieces only buffered, absent
/// for a buffered case; "parse": the whole-response parse;
/// "split_dependence": how many splits of it and its mutations assemble
/// differently from the whole response, by documented reason.
fn results(item: &Case, totals: &mut Totals) -> Vec<(&'static str, Value)> {
    totals.cases += 1;
    let response = item.pieces.concat();
    let pieces: Vec<&[u8]> = item.pieces.iter().map(Vec::as_slice).collect();
    let mut results = vec![
        ("name", string(&item.name)),
        ("stream", run_json(&stream(&item.setup, &pieces, item.interrupted))),
    ];
    if !item.setup.buffered {
        let buffered = Setup { buffered: true, ..item.setup.clone() };
        results.push(("buffered", run_json(&stream(&buffered, &pieces, item.interrupted))));
    }
    results.push(("parse", run_json(&parse(&item.setup, &response, !item.interrupted))));
    let mut counts = Counts::new();
    splits(item, "", &response, &mut counts, totals);
    mutations(item, &response, &mut counts, totals);
    results.push((
        "split_dependence",
        object(counts.into_iter().map(|(reason, count)| (reason, number(count))).collect()),
    ));
    results
}

fn check(name: &str, results: &[(&str, Value)], expected: Option<&Value>, totals: &mut Totals) {
    let Some(Value::Object(expected)) = expected else {
        totals.failures.push(format!("{name}: no expected results"));
        return;
    };
    for (key, value) in results {
        if totals.exhaustive && *key == "split_dependence" {
            continue;
        }
        let stored = expected.get(key);
        if stored.is_some_and(|stored| dump(stored) == dump(value)) {
            continue;
        }
        // The first differing event of a run, or the whole member.
        let (mut want, mut got, mut place) =
            (stored.map_or("(absent)".to_owned(), dump), dump(value), String::new());
        if let (Some(Value::Array(a)), Value::Array(b)) = (stored, value) {
            let i = a.iter().zip(b).take_while(|(a, b)| dump(a) == dump(b)).count();
            place = format!(" event {i}");
            want = a.get(i).map_or("(end)".to_owned(), dump);
            got = b.get(i).map_or("(end)".to_owned(), dump);
        }
        totals
            .failures
            .push(format!("{name} [{key}]{place}\n    expected {want}\n    actual   {got}"));
    }
    if expected.len() != results.len() {
        totals.failures.push(format!("{name}: expected results have other members"));
    }
}

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generation_parse")
}

/// Checks one corpus file against its expected results; returns how many
/// cases were skipped for needing Gufo's extension dialect registry.
fn check_corpus(file: &str, exhaustive: bool) -> usize {
    let path = corpus_dir().join(file);
    let cases = load(&path);
    assert!(!cases.is_empty(), "the corpus file has cases");
    let expected = read_json(&corpus_dir().join("expected").join(file));
    let by_name: BTreeMap<&str, &Value> = items(member(&expected, "cases"))
        .iter()
        .map(|entry| (member_str(entry, "name"), entry))
        .collect();
    assert_eq!(by_name.len(), cases.len(), "one expected entry per case in {file}");
    let mut totals = Totals { exhaustive, ..Totals::default() };
    let mut skipped = 0;
    for item in &cases {
        if item.setup.dialect.as_deref() == Some(EXTENSION_DIALECT) {
            skipped += 1;
            continue;
        }
        let results = results(item, &mut totals);
        check(&item.name, &results, by_name.get(item.name.as_str()).copied(), &mut totals);
    }
    eprintln!(
        "generation_parse {file}: {} cases, {} runs, {skipped} skipped, {} failures",
        totals.cases,
        totals.runs,
        totals.failures.len()
    );
    for failure in totals.failures.iter().take(20) {
        eprintln!("FAILURE {failure}");
    }
    assert!(totals.failures.is_empty(), "{} failures in {file}", totals.failures.len());
    skipped
}

#[test]
fn fake_backend() {
    assert_eq!(check_corpus("fake_backend.json", false), 12, "the ledger cases");
}

#[test]
fn mutations_corpus() {
    assert_eq!(check_corpus("mutations.json", false), 2, "the ledger cases");
}

#[test]
fn trace_flash_next_q4() {
    assert_eq!(check_corpus("trace-flash-next-q4.json", false), 0);
}

#[test]
fn trace_qwen27_q4() {
    assert_eq!(check_corpus("trace-qwen27-q4.json", false), 0);
}

/// Every byte of long responses too; about ten seconds in a debug build.
#[test]
#[ignore = "exhaustive splits; run explicitly"]
fn exhaustive() {
    for file in
        ["fake_backend.json", "mutations.json", "trace-flash-next-q4.json", "trace-qwen27-q4.json"]
    {
        check_corpus(file, true);
    }
}

/// Inkling 2's streamed text (`stream_dialect.hpp` and the runner's
/// `Piece()` in Gufo 0.39.0): a thought opens with the block header and
/// `<|content_thinking|>` and closes with `<|end_message|>`, an answer
/// block's framing is not streamed, and a call streams as
/// `<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`. The
/// model can think again after an answer (`ReasoningMarkup::repeats`).
mod inkling2 {
    use super::*;

    const THOUGHT: &str = "<|message_model|><|content_thinking|>";
    const END: &str = "<|end_message|>";
    const INVOKE: &str = "<|content_invoke_tool_json|>";

    fn setup(tools: bool, choice: ToolChoice, repeats: bool) -> Setup {
        Setup {
            dialect: Some("inkling2-json".into()),
            reasoning: ReasoningMarkup { start: THOUGHT, end: END, model_opens: true },
            reasoning_repeats: repeats,
            initial: InitialOutputState::Auto,
            response_format: false,
            constrained_tools: tools,
            choice,
            tools: if tools {
                vec![ChatTool {
                    name: "get_weather".into(),
                    parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}"#.into(),
                    ..ChatTool::default()
                }]
            } else {
                Vec::new()
            },
            track_spans: false,
            buffered: false,
        }
    }

    fn call(arguments: &str) -> String {
        format!(r#"{INVOKE}{{"name":"get_weather","args":{arguments}}}{END}"#)
    }

    /// The whole response parses to `reasoning`, `content` and `calls`, and
    /// every split, truncation and mutation of it streams consistently with
    /// that parse.
    fn check(name: &str, setup: Setup, response: &str, want: (&str, &str, &[&str])) {
        let case = Case {
            name: name.into(),
            setup,
            interrupted: false,
            pieces: vec![response.as_bytes().to_vec()],
        };
        let mut totals = Totals::default();
        results(&case, &mut totals);
        for failure in totals.failures.iter().take(10) {
            eprintln!("FAILURE {failure}");
        }
        assert!(totals.failures.is_empty(), "{name}: {} failures", totals.failures.len());
        assert!(totals.runs > response.len(), "{name}: every split ran");
        let (reasoning, content, calls) = want;
        let mut events = vec![
            Event { text: reasoning.into(), ..Event::new(Kind::FinalReasoning) },
            Event { text: content.into(), ..Event::new(Kind::FinalContent) },
        ];
        for (index, arguments) in calls.iter().enumerate() {
            events.push(Event {
                index,
                name: b"get_weather".to_vec(),
                arguments: arguments.as_bytes().to_vec(),
                ..Event::new(Kind::FinalCall)
            });
        }
        events.push(Event { hide_tool_markup: !calls.is_empty(), ..Event::new(Kind::FinalEnd) });
        let want = Run { outcome: Outcome::Complete, events };
        let parsed = parse(&case.setup, response.as_bytes(), true);
        assert_eq!(dump(&run_json(&parsed)), dump(&run_json(&want)), "{name}");
    }

    #[test]
    fn a_thought_then_a_call() {
        for (tools, choice) in [(true, ToolChoice::Auto), (true, ToolChoice::Required)] {
            check(
                "thought, call",
                setup(tools, choice, true),
                &format!("{THOUGHT}Need the weather.{END}{}", call(r#"{"city":"Paris","days":2}"#)),
                ("Need the weather.", "", &[r#"{"city":"Paris","days":2}"#]),
            );
        }
    }

    /// A text block's words before a call stay content; parallel calls are
    /// one block each, and the closer after a call is framing.
    #[test]
    fn text_and_calls() {
        check(
            "text, call",
            setup(true, ToolChoice::Auto, true),
            &format!("Checking.{}", call(r#"{"city":"Rome"}"#)),
            ("", "Checking.", &[r#"{"city":"Rome"}"#]),
        );
        check(
            "two calls",
            setup(true, ToolChoice::Auto, true),
            &format!("{}{}", call(r#"{"city":"Rome"}"#), call(r#"{"city":"Oslo"}"#)),
            ("", "", &[r#"{"city":"Rome"}"#, r#"{"city":"Oslo"}"#]),
        );
    }

    /// A later thought joins the reasoning and the answers around it join
    /// the content, with or without tools; without `repeats` it is content.
    #[test]
    fn a_later_thought_joins_the_reasoning() {
        let response = format!("{THOUGHT}Plan.{END}Answer.{THOUGHT}Again.{END}More.");
        check(
            "answer, thought, answer",
            setup(false, ToolChoice::Auto, true),
            &response,
            ("Plan.Again.", "Answer.More.", &[]),
        );
        check(
            "answer, thought, answer under the tool grammar",
            setup(true, ToolChoice::Auto, true),
            &response,
            ("Plan.Again.", "Answer.More.", &[]),
        );
        check(
            "answer, thought, call",
            setup(true, ToolChoice::Auto, true),
            &format!("Checking.{THOUGHT}Need the city.{END}{}", call(r#"{"city":"Bern"}"#)),
            ("Need the city.", "Checking.", &[r#"{"city":"Bern"}"#]),
        );
        check(
            "a later opener without repeats",
            setup(false, ToolChoice::Auto, false),
            &response,
            ("Plan.", &format!("Answer.{THOUGHT}Again.{END}More."), &[]),
        );
    }

    /// A native grammar frames the arguments, so a call streams before it
    /// completes: its name once the header is written, then its arguments.
    #[test]
    fn a_call_streams_before_it_completes() {
        let response = call(r#"{"city":"Paris","days":2}"#);
        let setup = setup(true, ToolChoice::Required, true);
        let chat = chat(&setup);
        let production = production(&setup, &chat);
        let mut parser = GenerationStream::new(&production).expect("parser");
        let mut begun = None;
        let mut arguments = Vec::new();
        for (at, byte) in response.as_bytes().iter().enumerate() {
            let mut on_event = |event: ParseEvent<'_>| {
                if let ParseEvent::ToolDelta { index, name, arguments: delta, begin, .. } = event {
                    assert_eq!(index, 0);
                    if begin {
                        assert_eq!(name, b"get_weather");
                        begun.get_or_insert(at);
                    }
                    arguments.extend_from_slice(delta);
                }
                true
            };
            assert!(parser.feed(std::slice::from_ref(byte), &mut on_event).expect("feed"));
        }
        let begun = begun.expect("the call streamed");
        assert!(
            begun < response.find(r#""city""#).expect("arguments"),
            "the call begins with its header, at byte {begun}"
        );
        assert_eq!(String::from_utf8_lossy(&arguments), r#"{"city":"Paris","days":2}"#);
    }
}
