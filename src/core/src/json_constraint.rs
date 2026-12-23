//! Constrained JSON output (`src/core/json_constraint.cpp`): JSON Schemas
//! compiled into a byte grammar, advanced byte by byte over pushdown
//! stacks, and the token masks a sampler applies before sampling.
//!
//! The grammar works on bytes, so token boundaries may split UTF-8
//! characters and JSON escapes. Compiled grammars and vocabulary tries are
//! immutable and shared; a [`State`] belongs to one request and is copied
//! along with its sampler during speculative verification.

mod compiler;
mod forced;
mod grammar_cache;
mod lexeme;
mod regex;
mod unicode_set;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::json::Value;
use crate::text::{Error, Result};

use compiler::{Compiler, SharedRegexCache};
use grammar_cache::GrammarCache;
use lexeme::{JsonSchemaLexeme, LexemeState, ReasoningEnd, dump};

pub use forced::WhitespaceStyle;

const TERMINAL: u32 = 1 << 31;
const LEXEME: u32 = 1 << 30;
/// A wide native argument set (`kArguments`): its members in any order,
/// each at most once, required ones before it completes.
const ARGUMENTS: u32 = 1 << 29;
const LEAF: u32 = TERMINAL | LEXEME;
const MAX_SCHEMA_BYTES: usize = 2 * 1024 * 1024;
const MAX_RULES: usize = 262_144;
const MAX_DEPTH: usize = 16;
const MAX_STATES: usize = 8192;
const MAX_STACK: usize = 16384;
const MAX_WORK: usize = 2_000_000;
/// Bounded grammar and mask caches keep this many entries.
const CACHE_ENTRIES: usize = 16;

/// The schema of an argument object without declared fields.
static EMPTY_SCHEMA: Value = Value::Object(Vec::new());

/// Why a schema does not compile. `Empty` and `Invalid` are the C++
/// `std::invalid_argument`s (`JsonSchemaEmpty` and the rest); compilation
/// catches `Empty` where an alternative can still match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaError {
    /// The schema admits no finite value (`JsonSchemaEmpty`).
    Empty(String),
    /// The schema is malformed or outside the supported subset.
    Invalid(String),
    /// A grammar state or work limit (`std::runtime_error`).
    Runtime(String),
}

impl SchemaError {
    /// `Invalid`: `JSON Schema: ` and the reason.
    fn invalid(reason: &str) -> Self {
        Self::Invalid(format!("JSON Schema: {reason}"))
    }

    fn empty(message: &str) -> Self {
        Self::Empty(message.to_owned())
    }

    fn runtime(message: &str) -> Self {
        Self::Runtime(message.to_owned())
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Empty(message) | Self::Invalid(message) | Self::Runtime(message) => message,
        }
    }
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for SchemaError {}

/// A failed call into gufo-json-schema (`detail::JsonSchemaCall::Check`):
/// its reasons come without the `JSON Schema: ` prefix.
impl From<gufo_json_schema::Failure> for SchemaError {
    fn from(failure: gufo_json_schema::Failure) -> Self {
        match failure {
            gufo_json_schema::Failure::Rejected(reason) => Self::invalid(&reason),
            gufo_json_schema::Failure::Empty(reason) => {
                Self::Empty(format!("JSON Schema: {reason}"))
            }
            gufo_json_schema::Failure::NoMemory => Self::runtime("std::bad_alloc"),
            gufo_json_schema::Failure::Stopped => Self::runtime("JSON Schema compiler failed"),
        }
    }
}

impl From<SchemaError> for Error {
    fn from(error: SchemaError) -> Self {
        match error {
            SchemaError::Empty(message) | SchemaError::Invalid(message) => Error::invalid(message),
            SchemaError::Runtime(message) => Error::runtime(message),
        }
    }
}

type Sequence = Vec<u32>;
type Rule = Vec<Sequence>;

/// A set of bytes (`std::bitset<256>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ByteClass([u64; 4]);

impl ByteClass {
    fn set(&mut self, byte: u8) {
        self.0[usize::from(byte >> 6)] |= 1 << (byte & 63);
    }

    fn test(&self, byte: u8) -> bool {
        self.0[usize::from(byte >> 6)] & (1 << (byte & 63)) != 0
    }

    fn none(&self) -> bool {
        self.0 == [0; 4]
    }

    fn insert_all(&mut self, other: &ByteClass) {
        for (word, other) in self.0.iter_mut().zip(other.0) {
            *word |= other;
        }
    }

    /// The class's byte when it holds exactly one.
    fn only(&self) -> Option<u8> {
        if self.0.iter().map(|word| word.count_ones()).sum::<u32>() != 1 {
            return None;
        }
        (0..=u8::MAX).find(|&byte| self.test(byte))
    }
}

/// One pushdown stack: the symbols still to match, innermost last, and the
/// partial primitive a lexeme on top has consumed.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Stack {
    symbols: Vec<u32>,
    lexeme: LexemeState,
    /// The members a wide native argument set on this stack has taken, one
    /// bit each. Sampler copies and speculative
    /// rollback copy it with the stack.
    used_parameters: Vec<u64>,
}

/// The members of a wide native argument set and the required ones, one bit
/// per member (`ArgumentSet`). Only outer native parameter lists use sets;
/// their values stay ordinary rules, so sets never nest within a stack.
#[derive(Debug, Clone, Default)]
pub(crate) struct ArgumentSet {
    pub(crate) members: Vec<u32>,
    pub(crate) required: Vec<u64>,
}

impl ArgumentSet {
    /// Whether the set may stay empty: every member starts with a nonempty
    /// native parameter tag.
    pub(crate) fn nullable(&self) -> bool {
        self.required.iter().all(|&word| word == 0)
    }

    pub(crate) fn is_required(&self, member: usize) -> bool {
        self.required[member / 64] & (1 << (member % 64)) != 0
    }
}

/// The grammar states a request's output can be in: sorted, distinct stacks.
/// Empty when the output left the grammar.
pub type State = Vec<Stack>;

/// A tool's name and the grammar of its arguments.
pub type Tool = (String, Arc<JsonConstraint>);

/// How tool calls are spelled (`JsonConstraint::ToolFormat`): the injected
/// JSON envelope, or the native tags a model's chat template teaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ToolFormat {
    /// `<tool_call>{"name":…,"arguments":…}</tool_call>`.
    Json,
    /// `<tool_call>\n<function=…>\n<parameter=…>\n…\n</parameter>\n…`.
    Qwen,
    /// DeepSeek's DSML `<｜DSML｜tool_calls>` block.
    DeepSeek,
    /// Gemma 4's `<|tool_call>call:NAME{ARGUMENTS}<tool_call|>`: arguments
    /// in its chat template's syntax, `<|"|>`-delimited raw strings, bare
    /// keys, sorted and compact; each parallel call has its own markers.
    Gemma4,
    /// Inkling 2's call as its runner streams it,
    /// `<|content_invoke_tool_json|>{"name":"NAME","args":{ARGUMENTS}}<|end_message|>`:
    /// compact JSON arguments with sorted keys; each parallel call has its
    /// own markers.
    Inkling2,
}

/// How JSON-shaped native arguments spell JSON values (`ValueSyntax`). The
/// default is JSON; schema semantics (types, bounds, finite values, required
/// and closed properties) are the same in every spelling. Numbers, `true`,
/// `false`, `null`, braces, brackets, `:` and `,` keep their JSON spelling.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueSyntax {
    /// Both empty: JSON strings with escapes. Both set: a string is raw
    /// UTF-8 text between these delimiters, without escapes, which therefore
    /// cannot contain `string_close`.
    pub string_open: String,
    pub string_close: String,
    /// Object keys are written unquoted, ending at `:`, when they are
    /// nonempty, hold none of `:{}[],`, have no surrounding whitespace and
    /// do not begin like a string. Other keys keep the quoted string form.
    pub bare_keys: bool,
    /// JSON's insignificant whitespace between tokens; without it, values
    /// are compact.
    pub whitespace: bool,
    /// Object members in sorted key order instead of schema order.
    pub sorted_keys: bool,
    /// The root object of a closed schema (a tool's parameters) with its
    /// members in any order, each at most once, instead of schema order:
    /// for models that write arguments in their own order (Gufo #2176).
    pub any_order_root: bool,
    /// The root object as keyword arguments, `k='v', n=3`, without braces.
    /// Root strings, booleans and null may also use Python's spelling;
    /// nested values stay JSON. Property names must be identifiers.
    pub keyword_root: bool,
}

impl Default for ValueSyntax {
    fn default() -> Self {
        Self {
            string_open: String::new(),
            string_close: String::new(),
            bare_keys: false,
            whitespace: true,
            sorted_keys: false,
            any_order_root: false,
            keyword_root: false,
        }
    }
}

/// Arguments as one tagged parameter per top-level property, in any order
/// (`TaggedArguments`):
/// `parameter_open KEY raw_value_open TEXT value_close parameter_separator`
/// or `parameter_open KEY typed_value_open JSON value_close
/// parameter_separator`. TEXT is raw and ends at the first `value_close`.
/// When both openers are equal the tag carries no type (as Qwen's): a
/// parameter admitting strings is raw text and the parser decides types
/// from the schema; undeclared parameters are then not admitted. Otherwise
/// (as DeepSeek's `string="true"` and `string="false"`) raw and JSON values
/// are both admitted where the schema allows them. A key ends at the first
/// byte of `raw_value_open`, which `typed_value_open` must share.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaggedArguments {
    pub parameter_open: String,
    pub raw_value_open: String,
    pub typed_value_open: String,
    pub value_close: String,
    pub parameter_separator: String,
}

impl TaggedArguments {
    /// The tag carries no type (both value openers are equal).
    pub(crate) fn untyped(&self) -> bool {
        self.raw_value_open == self.typed_value_open
    }

    fn check(&self) -> std::result::Result<(), SchemaError> {
        if self.parameter_open.is_empty()
            || self.raw_value_open.is_empty()
            || self.typed_value_open.is_empty()
            || self.value_close.is_empty()
            || self.raw_value_open.as_bytes()[0] != self.typed_value_open.as_bytes()[0]
        {
            return Err(SchemaError::invalid(
                "tagged arguments need nonempty tags whose value openers share their first byte",
            ));
        }
        Ok(())
    }
}

/// A native call written as `open name_prefix NAME name_suffix ARGUMENTS
/// close` (`ToolSyntax`). With `block_close`, calls share one block:
/// `open`, calls joined by `call_separator`, `block_close`. ARGUMENTS is
/// either `tagged` parameters or, without them, the tool's parameter object
/// spelled by `values`.
///
/// JSON-shaped arguments: each parallel call repeats `open`, ordinary text
/// may precede a call and, without a response format, follow it, and a
/// required call may only be preceded by llama.cpp's bounded SPACE_RULE.
/// Tagged arguments follow llama.cpp's native parsers: calls end the output
/// and a required call may be preceded by whitespace. With an empty
/// `block_close` each parallel call repeats `open` after optional
/// SPACE_RULE whitespace, which may also follow the last call. Otherwise
/// parallel calls share one block that `block_close` ends.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolSyntax {
    pub open: String,
    pub name_prefix: String,
    pub name_suffix: String,
    /// If either is set, the name is written again after `name_suffix`:
    /// `repeat_prefix NAME repeat_suffix`.
    pub repeat_prefix: String,
    pub repeat_suffix: String,
    pub close: String,
    /// Written before each call after the first.
    pub call_separator: String,
    pub block_close: String,
    /// Bytes that end a function name for the parser; a tool whose name
    /// holds one cannot be constrained.
    pub name_delimiters: String,
    pub values: ValueSyntax,
    pub tagged: Option<TaggedArguments>,
    /// A complete call header (`open` + `name_prefix`) written inside the
    /// reasoning phase ends it, as for the Qwen and DeepSeek grammars.
    pub reasoning_header: bool,
}

impl ToolFormat {
    /// The descriptor of a native format (`JsonConstraint::Syntax`); `None`
    /// for the JSON envelope. A provider variant can copy one and change its
    /// tag text. Qwen's and DeepSeek's follow llama.cpp
    /// `common/parsers/qwen3-coder.cpp` and `deepseek.cpp` at 6a2743f0;
    /// Gemma 4's is the extension's `ToolGrammarSyntax`, Inkling 2's the
    /// dialect Gufo 0.39.0's `src/models/inkling2/stream_dialect.hpp`
    /// registers (`MakeStreamToolDialect`).
    pub fn syntax(self) -> Option<&'static ToolSyntax> {
        static QWEN: OnceLock<ToolSyntax> = OnceLock::new();
        static DEEPSEEK: OnceLock<ToolSyntax> = OnceLock::new();
        static GEMMA4: OnceLock<ToolSyntax> = OnceLock::new();
        static INKLING2: OnceLock<ToolSyntax> = OnceLock::new();
        match self {
            Self::Json => None,
            Self::Qwen => Some(QWEN.get_or_init(|| ToolSyntax {
                open: "<tool_call>".into(),
                name_prefix: "\n<function=".into(),
                name_suffix: ">\n".into(),
                close: "</function>\n</tool_call>".into(),
                tagged: Some(TaggedArguments {
                    parameter_open: "<parameter=".into(),
                    raw_value_open: ">\n".into(),
                    typed_value_open: ">\n".into(),
                    value_close: "\n</parameter>\n".into(),
                    parameter_separator: String::new(),
                }),
                reasoning_header: true,
                ..ToolSyntax::default()
            })),
            Self::DeepSeek => Some(DEEPSEEK.get_or_init(|| ToolSyntax {
                open: "<｜DSML｜tool_calls>".into(),
                name_prefix: "\n<｜DSML｜invoke name=\"".into(),
                name_suffix: "\">\n".into(),
                close: "</｜DSML｜invoke>".into(),
                block_close: "\n</｜DSML｜tool_calls>".into(),
                tagged: Some(TaggedArguments {
                    parameter_open: "<｜DSML｜parameter name=\"".into(),
                    raw_value_open: "\" string=\"true\">".into(),
                    typed_value_open: "\" string=\"false\">".into(),
                    value_close: "</｜DSML｜parameter>".into(),
                    parameter_separator: "\n".into(),
                }),
                reasoning_header: true,
                ..ToolSyntax::default()
            })),
            Self::Gemma4 => Some(GEMMA4.get_or_init(|| ToolSyntax {
                open: "<|tool_call>".into(),
                name_prefix: "call:".into(),
                close: "<tool_call|>".into(),
                name_delimiters: "{".into(),
                values: ValueSyntax {
                    string_open: "<|\"|>".into(),
                    string_close: "<|\"|>".into(),
                    bare_keys: true,
                    whitespace: false,
                    sorted_keys: true,
                    any_order_root: false,
                    keyword_root: false,
                },
                ..ToolSyntax::default()
            })),
            // The runner streams the call without the block header and the
            // first of the two names the model writes, so the name is
            // written once.
            Self::Inkling2 => Some(INKLING2.get_or_init(|| ToolSyntax {
                open: "<|content_invoke_tool_json|>".into(),
                name_prefix: "{\"name\":\"".into(),
                name_suffix: "\",\"args\":".into(),
                close: "}<|end_message|>".into(),
                name_delimiters: "<\"\\".into(),
                values: ValueSyntax {
                    // The template and the model write compact JSON.
                    whitespace: false,
                    // The template declares tools and re-renders call
                    // arguments with sorted keys, and the model writes them
                    // so: in schema order it could not go back to a property
                    // declared before one it already wrote.
                    sorted_keys: true,
                    ..ValueSyntax::default()
                },
                reasoning_header: true,
                ..ToolSyntax::default()
            })),
        }
    }
}

/// The JSON argument grammar every tool route validates a schema with first
/// (`ToolSchemaValidation`).
struct ToolSchemaValidation {
    normalized: Value,
    grammar: Option<Arc<JsonConstraint>>,
    best_effort: bool,
    /// An untyped, open schema: any argument object, before route
    /// exceptions.
    open_untyped: bool,
}

/// `ValidateToolSchema`: the schema normalized as tool parameters and its
/// JSON grammar, best effort when strict compilation fails. With
/// `regex_cache`, its compilers share string pattern DFAs with the
/// caller's.
fn validate_tool_schema(
    schema: &Value,
    strict: bool,
    regex_cache: Option<&SharedRegexCache>,
) -> std::result::Result<ToolSchemaValidation, SchemaError> {
    let catchable =
        |error: &SchemaError| matches!(error, SchemaError::Empty(_) | SchemaError::Invalid(_));
    let properties = schema.find("properties");
    let additional = schema.find("additionalProperties");
    let untyped =
        !strict && properties.is_none_or(Value::is_empty) && additional.is_none_or(Value::is_bool);
    let mut normalized = schema.clone();
    // A root reference already supplies the object schema: an empty, closed
    // sibling object would intersect away its arguments.
    if !strict && !normalized.contains("$ref") {
        if !normalized.contains("type") {
            normalized.set("type", "object");
        }
        // Finite object values supply their own fields.
        if !normalized.contains("const") && !normalized.contains("enum") {
            if !normalized.contains("properties") {
                normalized.set("properties", Value::object());
            }
            if !normalized.contains("additionalProperties") {
                normalized.set("additionalProperties", false);
            }
        }
    }
    let mut best_effort = false;
    // As in llama.cpp, a required call uses the same argument grammar as an
    // optional one; tool_choice only decides whether a call must happen.
    // Validation only on native models; JSON models keep it.
    let validator = || {
        let compiler = Compiler::new(&normalized, strict, true)?;
        Ok(match regex_cache {
            Some(cache) => compiler.with_regex_cache(cache),
            None => compiler,
        })
    };
    let grammar = match validator().and_then(|compiler| compiler.compile(false, false)) {
        Ok(grammar) => Some(Arc::new(grammar)),
        Err(error) if strict || !catchable(&error) => return Err(error),
        Err(_) => {
            best_effort = true;
            // Unsupported non-strict keywords are guidance, but must not
            // discard supported nested requirements, bounds or finite
            // values.
            match validator().and_then(|compiler| compiler.compile(false, true)) {
                Ok(grammar) => Some(Arc::new(grammar)),
                Err(error) if !catchable(&error) => return Err(error),
                Err(_) => None,
            }
        }
    };
    let preserve_root = grammar.is_some()
        && ["const", "enum", "anyOf", "$ref"].iter().any(|key| schema.contains(key));
    let open = additional.is_some_and(|additional| additional.as_bool(false));
    // Both routes take the same untyped decision: a JSON-only neighbour must
    // not turn a best-effort tool into an empty-arguments grammar.
    let open_untyped = grammar.is_some()
        && untyped
        && !preserve_root
        && !compiler::closed_properties(schema, best_effort)
        && (best_effort || open);
    Ok(ToolSchemaValidation { normalized, grammar, best_effort, open_untyped })
}

/// A compiled byte grammar (`JsonConstraint`).
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    rules: Vec<Rule>,
    classes: Vec<ByteClass>,
    lexemes: Vec<Arc<JsonSchemaLexeme>>,
    argument_sets: Vec<ArgumentSet>,
    root: u32,
    prompt: String,
    stop_only_when_complete: bool,
    /// Calls the model may make or not: a natural stop (or an empty piece)
    /// stays admissible wherever the plain answer could end.
    automatic_tools: bool,
    /// A native call header that ends reasoning without `</think>`
    ///, and the rule its tool name continues with.
    reasoning_tool_prefix: String,
    reasoning_tool_root: u32,
    /// [`JsonConstraint::with_reasoning`]'s rules and lexemes are numbered
    /// from these on.
    reasoning_rules: u32,
    reasoning_lexemes: u32,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The address a cache keys a shared grammar by.
fn address(grammar: &Arc<JsonConstraint>) -> usize {
    Arc::as_ptr(grammar).addr()
}

/// The transitions of the automaton that finds `pattern` in arbitrary
/// bytes: for each matched prefix, the bytes leading to each longest
/// matched prefix.
fn prefix_transitions(pattern: &[u8], prefix: usize) -> Vec<ByteClass> {
    let mut transitions = vec![ByteClass::default(); pattern.len() + 1];
    for byte in 0..=255u8 {
        let mut candidate = pattern[..prefix].to_vec();
        candidate.push(byte);
        let mut matched = candidate.len().min(pattern.len());
        while matched != 0 && !candidate.ends_with(&pattern[..matched]) {
            matched -= 1;
        }
        transitions[matched].set(byte);
    }
    transitions
}

impl JsonConstraint {
    fn empty() -> Self {
        Self {
            rules: Vec::new(),
            classes: Vec::new(),
            lexemes: Vec::new(),
            argument_sets: Vec::new(),
            root: 0,
            prompt: String::new(),
            stop_only_when_complete: true,
            automatic_tools: false,
            reasoning_tool_prefix: String::new(),
            reasoning_tool_root: 0,
            reasoning_rules: u32::MAX,
            reasoning_lexemes: u32::MAX,
        }
    }

    /// Whether only a complete answer may stop, as for a closed JSON output
    /// (`stop_only_when_complete_`).
    pub(crate) fn stop_only_when_complete(&self) -> bool {
        self.stop_only_when_complete
    }

    /// Resolves a local JSON pointer as schema compilation does
    /// (`ResolveReference`).
    pub fn resolve_reference<'v>(
        root: &'v Value,
        reference: &Value,
    ) -> std::result::Result<&'v Value, SchemaError> {
        compiler::resolve_reference(root, reference)
    }

    /// The grammar of a tool's arguments in `format` (`ToolParameters`), or
    /// `None` without one (a strict JSON tool that fails to compile has
    /// returned its error). Native models always keep native parameter
    /// tags: unsupported schemas take best-effort arguments, without
    /// relaxing response-format schemas. Tool choice changes the call
    /// envelope, not this cached argument grammar. A native format is
    /// [`Self::tool_parameters_syntax`] for its [`ToolFormat::syntax`].
    pub fn tool_parameters(
        schema: &Value,
        strict: bool,
        format: ToolFormat,
    ) -> std::result::Result<Option<Arc<Self>>, SchemaError> {
        if let Some(syntax) = format.syntax() {
            return Self::tool_parameters_syntax(schema, strict, syntax).map(Some);
        }
        // Ordinary agent tools may explicitly allow extra nested properties:
        // their requirements and types stay, without relaxing strict output
        // schemas.
        type Key = (String, bool);
        static CACHE: GrammarCache<Key, Option<Arc<JsonConstraint>>> = GrammarCache::new();
        let key: Key = (dump(schema)?, strict);
        if key.0.len() > MAX_SCHEMA_BYTES {
            return Err(SchemaError::invalid("maximum schema size is 2 MiB"));
        }
        if let Some(found) = CACHE.lookup(&key) {
            return Ok(found);
        }
        let validation = validate_tool_schema(schema, strict, None)?;
        let mut grammar = validation.grammar;
        if validation.open_untyped || (grammar.is_none() && !strict) {
            grammar = Some(Self::object()?);
        }
        Ok(CACHE.insert(key, grammar))
    }

    /// The same tool argument contract in a provider-described syntax
    /// (`ToolParameters` with a `ToolSyntax`). Tagged arguments keep the
    /// native routes; JSON-shaped arguments compile the parameter object in
    /// `syntax.values`: a schema this cannot enforce is an error when
    /// strict; otherwise its supported parts are kept, and a schema with no
    /// usable object becomes any object in that syntax.
    pub fn tool_parameters_syntax(
        schema: &Value,
        strict: bool,
        syntax: &ToolSyntax,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        if let Some(tags) = &syntax.tagged {
            tags.check()?;
        }
        // Only the argument spelling decides this grammar.
        type Key = (String, bool, Option<TaggedArguments>, ValueSyntax);
        static CACHE: GrammarCache<Key, Arc<JsonConstraint>> = GrammarCache::new();
        let key: Key = (
            dump(schema)?,
            strict,
            syntax.tagged.clone(),
            if syntax.tagged.is_some() { ValueSyntax::default() } else { syntax.values.clone() },
        );
        if key.0.len() > MAX_SCHEMA_BYTES {
            return Err(SchemaError::invalid("maximum schema size is 2 MiB"));
        }
        if let Some(found) = CACHE.lookup(&key) {
            return Ok(found);
        }
        let grammar = Self::build_tool_parameters(schema, strict, syntax)?;
        Ok(CACHE.insert(key, grammar))
    }

    fn build_tool_parameters(
        schema: &Value,
        strict: bool,
        syntax: &ToolSyntax,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        let catchable =
            |error: &SchemaError| matches!(error, SchemaError::Empty(_) | SchemaError::Invalid(_));
        // One string pattern DFA for every route's compilers.
        let regex_cache = SharedRegexCache::default();
        let validation = validate_tool_schema(schema, strict, Some(&regex_cache))?;
        let normalized = &validation.normalized;
        let mut grammar = validation.grammar;
        let mut best_effort = validation.best_effort;
        let Some(tags) = &syntax.tagged else {
            if validation.open_untyped {
                return Self::open_tool_parameters_syntax(syntax);
            }
            if grammar.is_some() {
                // The JSON grammar validated the schema; spell the same
                // contract natively.
                match Compiler::new(normalized, strict, true)
                    .and_then(|compiler| {
                        compiler.with_regex_cache(&regex_cache).with_values(&syntax.values)
                    })
                    .and_then(|compiler| compiler.compile(false, best_effort))
                {
                    Ok(native) => grammar = Some(Arc::new(native)),
                    Err(error) if strict || !catchable(&error) => return Err(error),
                    Err(_) => grammar = None,
                }
            }
            // A native syntax has no second call form to fall back to: a
            // best-effort tool keeps its envelope with any argument object.
            return match grammar {
                Some(grammar) => Ok(grammar),
                None if !strict => Self::open_tool_parameters_syntax(syntax),
                None => Err(SchemaError::invalid(
                    "tool parameters cannot be written in this tool syntax",
                )),
            };
        };
        // Native tags keep the syntax each model's chat template teaches,
        // unlike an injected JSON envelope.
        let open_untyped =
            validation.open_untyped && !(tags.untyped() && compiler::has_property_schemas(schema));
        if open_untyped {
            grammar = Some(Self::open_tool_parameters_syntax(syntax)?);
        } else if grammar.is_some() {
            match Compiler::new(normalized, strict, true).and_then(|compiler| {
                compiler.with_regex_cache(&regex_cache).tool_parameters(tags, best_effort)
            }) {
                Ok(native) => grammar = native.map(Arc::new),
                Err(error) if strict || !catchable(&error) => return Err(error),
                Err(_) => {
                    grammar = None;
                    best_effort = true;
                }
            }
        }
        if grammar.is_none() && best_effort && open_untyped {
            grammar = Some(Self::open_tool_parameters_syntax(syntax)?);
        }
        // Never switch a native model to a JSON envelope: one tool's schema
        // would change every call's syntax and contradict the chat template
        // and history. Native tags enforce what they can carry, as in
        // llama.cpp.
        match grammar {
            Some(grammar) => Ok(grammar),
            None => match Compiler::new(normalized, strict, true).and_then(|compiler| {
                compiler.with_regex_cache(&regex_cache).loose_tool_parameters(tags)
            }) {
                Ok(grammar) => Ok(Arc::new(grammar)),
                Err(error) if !catchable(&error) => Err(error),
                Err(_) => Self::open_tool_parameters_syntax(syntax),
            },
        }
    }

    /// Native parameters of any name and value for a non-strict tool
    /// without declared argument types (`OpenToolParameters`); any object in
    /// JSON.
    pub fn open_tool_parameters(format: ToolFormat) -> std::result::Result<Arc<Self>, SchemaError> {
        match format.syntax() {
            Some(syntax) => Self::open_tool_parameters_syntax(syntax),
            None => Self::object(),
        }
    }

    /// [`Self::open_tool_parameters`] in a provider-described syntax: tagged
    /// parameters of any name, or any parameter object in its value syntax.
    pub fn open_tool_parameters_syntax(
        syntax: &ToolSyntax,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        if let Some(tags) = &syntax.tagged {
            tags.check()?;
        }
        type Key = (Option<TaggedArguments>, ValueSyntax);
        static CACHE: Mutex<BTreeMap<Key, Arc<JsonConstraint>>> = Mutex::new(BTreeMap::new());
        let key: Key = (
            syntax.tagged.clone(),
            if syntax.tagged.is_some() { ValueSyntax::default() } else { syntax.values.clone() },
        );
        if let Some(found) = lock(&CACHE).get(&key) {
            return Ok(found.clone());
        }
        let grammar = match &syntax.tagged {
            Some(tags) => Compiler::new(&EMPTY_SCHEMA, false, false)?.open_tool_parameters(tags)?,
            None => Compiler::new(&EMPTY_SCHEMA, false, true)?
                .with_values(&syntax.values)?
                .compile(true, false)?,
        };
        Ok(lock(&CACHE).entry(key).or_insert_with(|| Arc::new(grammar)).clone())
    }

    /// Compiles `schema` (`Compile`); `strict` requires every property.
    /// Sixteen schemas stay cached, reused ones first, so an identical
    /// schema returns the same grammar.
    pub fn compile(schema: &Value, strict: bool) -> std::result::Result<Arc<Self>, SchemaError> {
        Self::compile_cached(schema, strict, false)
    }

    /// [`JsonConstraint::compile`] for a response format, whose objects follow
    /// llama.cpp: an object admits extra keys after its declared properties
    /// when `additionalProperties` is `true` or a schema, or when it declares
    /// no properties; omitting `additionalProperties` beside `properties`
    /// still closes it. Tool parameters keep closed objects.
    pub fn compile_response(
        schema: &Value,
        strict: bool,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        Self::compile_cached(schema, strict, true)
    }

    fn compile_cached(
        schema: &Value,
        strict: bool,
        open: bool,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        // The limit holds for the schema itself, not for its cache key.
        let serialized = dump(schema)?;
        if serialized.len() > MAX_SCHEMA_BYTES {
            return Err(SchemaError::invalid("maximum schema size is 2 MiB"));
        }
        type Key = (String, bool, bool);
        let key: Key = (serialized, strict, open);
        // Bounded cache; compile outside the lock so unrelated requests
        // proceed.
        static CACHE: GrammarCache<Key, Arc<JsonConstraint>> = GrammarCache::new();
        if let Some(found) = CACHE.lookup(&key) {
            return Ok(found);
        }
        let mut compiler = Compiler::new(schema, strict, false)?;
        if open {
            compiler = compiler.with_open_response_objects();
        }
        let grammar = Arc::new(compiler.compile(false, false)?);
        Ok(CACHE.insert(key, grammar))
    }

    /// Any single JSON object, nested at most 16 levels (`Object`).
    pub fn object() -> std::result::Result<Arc<Self>, SchemaError> {
        static OBJECT: OnceLock<std::result::Result<Arc<JsonConstraint>, SchemaError>> =
            OnceLock::new();
        OBJECT
            .get_or_init(|| {
                Ok(Arc::new(Compiler::new(&Value::Null, false, false)?.compile(true, false)?))
            })
            .clone()
    }

    /// Unconstrained reasoning until `</think>`, then `answer`
    /// (`WithReasoning`). The phase lives in the grammar stack, so it
    /// follows sampler copies, draft rejection and request restarts.
    pub fn with_reasoning(answer: Arc<Self>) -> Arc<Self> {
        Self::reasoning_grammar(answer, "</think>", "", 0, false)
    }

    /// Unconstrained reasoning up to and including `end` (the model's
    /// reasoning close), then `answer` (`WithReasoning(answer, end,
    /// start)`). A nonempty `start` makes the reasoning optional: `answer`
    /// directly, or `start` followed by the reasoning, for output that may
    /// open its reasoning itself. A complete native call header also ends
    /// it in grammars whose call syntax declares `reasoning_header`.
    pub fn with_reasoning_markup(
        answer: Arc<Self>,
        end: &str,
        start: &str,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        Self::with_reasoning_strict(answer, end, start, 0, false)
    }

    /// [`JsonConstraint::with_reasoning_markup`] with its strict options
    /// (`WithReasoning(answer, end, start, strict, open_required)`): a
    /// non-zero `strict` is a length of `end`; once the phase has written
    /// that much of it, it must write the rest. `open_required` drops the
    /// direct answer, so the output must open its reasoning with `start`.
    /// The server uses both for a banned call after earlier ones on a runner
    /// whose grammar close extends the parser's: the thought, then a text
    /// block. A `strict` past the end or a required empty `start` is invalid.
    pub fn with_reasoning_strict(
        answer: Arc<Self>,
        end: &str,
        start: &str,
        strict: usize,
        open_required: bool,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        if end.is_empty() {
            return Err(SchemaError::invalid("reasoning end marker is empty"));
        }
        if strict >= end.len() {
            return Err(SchemaError::invalid("strict reasoning close must end inside it"));
        }
        if open_required && start.is_empty() {
            return Err(SchemaError::invalid("a required reasoning opener must not be empty"));
        }
        Ok(Self::reasoning_grammar(answer, end, start, strict, open_required))
    }

    fn reasoning_grammar(
        answer: Arc<Self>,
        end: &str,
        start: &str,
        strict: usize,
        open_required: bool,
    ) -> Arc<Self> {
        type Key = (usize, String, String, usize, bool);
        type Cache = BTreeMap<Key, (Arc<JsonConstraint>, Arc<JsonConstraint>)>;
        static CACHE: Mutex<Cache> = Mutex::new(BTreeMap::new());
        let key: Key = (address(&answer), end.to_owned(), start.to_owned(), strict, open_required);
        if let Some((_, found)) = lock(&CACHE).get(&key) {
            return found.clone();
        }
        let mut grammar = (*answer).clone();
        grammar.reasoning_rules = answer.rules.len() as u32;
        grammar.reasoning_lexemes = answer.lexemes.len() as u32;
        let close = end;
        if !answer.reasoning_tool_prefix.is_empty() {
            // A native call header may also end the reasoning: a lexeme
            // keeps quoted and fenced mentions of either boundary text.
            let lexeme = |grammar: &mut Self, end: ReasoningEnd| {
                let id = LEXEME | grammar.lexemes.len() as u32;
                grammar.lexemes.push(JsonSchemaLexeme::reasoning(
                    &answer.reasoning_tool_prefix,
                    end,
                    close,
                ));
                id
            };
            let explicit = lexeme(&mut grammar, ReasoningEnd::Explicit);
            let tool = lexeme(&mut grammar, ReasoningEnd::Tool);
            let mut roots: Rule =
                vec![vec![explicit, answer.root], vec![tool, answer.reasoning_tool_root]];
            if grammar.automatic_tools {
                roots.push(Vec::new());
                roots.push(vec![lexeme(&mut grammar, ReasoningEnd::Unfinished)]);
            }
            grammar.root = grammar.rules.len() as u32;
            grammar.rules.push(roots);
        } else {
            let end = end.as_bytes();
            let base = grammar.rules.len() as u32;
            grammar.rules.resize(grammar.rules.len() + end.len(), Vec::new());
            for prefix in 0..end.len() {
                // Optional calls must not turn a natural stop after the
                // reasoning into a mandatory call; the request's output cap
                // stays independent too.
                if grammar.automatic_tools {
                    grammar.rules[base as usize + prefix].push(Vec::new());
                }
                for (matched, transitions) in
                    prefix_transitions(end, prefix).into_iter().enumerate()
                {
                    // Past `strict` bytes of the close, only its next byte
                    // continues.
                    if transitions.none()
                        || (strict != 0 && prefix >= strict && matched != prefix + 1)
                    {
                        continue;
                    }
                    let terminal = TERMINAL | grammar.classes.len() as u32;
                    grammar.classes.push(transitions);
                    let next =
                        if matched == end.len() { answer.root } else { base + matched as u32 };
                    grammar.rules[base as usize + prefix].push(vec![terminal, next]);
                }
            }
            grammar.root = base;
        }
        if !start.is_empty() {
            // The output either opens its reasoning with `start` or (unless
            // the opener is required) answers directly.
            let mut opened: Sequence = start.bytes().map(|b| TERMINAL | u32::from(b)).collect();
            opened.push(grammar.root);
            grammar.root = grammar.rules.len() as u32;
            if open_required {
                grammar.rules.push(vec![opened]);
            } else {
                grammar.rules.push(vec![vec![answer.root], opened]);
            }
        }
        let mut cache = lock(&CACHE);
        if let Some((_, found)) = cache.get(&key) {
            return found.clone();
        }
        if cache.len() >= CACHE_ENTRIES {
            cache.pop_first();
        }
        let grammar = Arc::new(grammar);
        cache.insert(key, (answer, grammar.clone()));
        grammar
    }

    /// Adds calls of `tools` in `format` to `answer` (`WithTools`): the
    /// JSON envelope `<tool_call>{"name":…,"arguments":…}</tool_call>`, or
    /// the model's native tags. Without an answer, ordinary text stays
    /// unconstrained until a call marker; `required` demands a call,
    /// `parallel` allows several. No tools leave `answer` unchanged.
    pub fn with_tools(
        answer: Option<Arc<Self>>,
        tools: Vec<Tool>,
        required: bool,
        parallel: bool,
        format: ToolFormat,
    ) -> std::result::Result<Option<Arc<Self>>, SchemaError> {
        Self::cached_tools(answer, tools, required, parallel, format.syntax(), false, "")
    }

    /// Tool choice for a provider-described call syntax (`WithTools` with a
    /// `ToolSyntax`); argument grammars normally come from
    /// [`Self::tool_parameters_syntax`] with the same syntax. `close` may be
    /// empty only when JSON arguments follow a name suffix, which then end
    /// the call (`NAME[ARGS]{...}`).
    pub fn with_tools_syntax(
        answer: Option<Arc<Self>>,
        tools: Vec<Tool>,
        required: bool,
        parallel: bool,
        syntax: &ToolSyntax,
    ) -> std::result::Result<Option<Arc<Self>>, SchemaError> {
        let ends_itself = !syntax.name_suffix.is_empty()
            && syntax.tagged.is_none()
            && !syntax.values.keyword_root; // NAME[ARGS]{...}
        if syntax.open.is_empty() || (syntax.close.is_empty() && !ends_itself) {
            return Err(SchemaError::invalid("a tool syntax needs open and close literals"));
        }
        Self::cached_tools(answer, tools, required, parallel, Some(syntax), false, "")
    }

    /// Free text that never writes the call marker of `format`
    /// (`WithoutTools`): a request that allows no calls after earlier ones,
    /// where a model that still reaches for a tool must answer in text
    /// instead of returning raw call markup as content. A non-empty `end`
    /// ends the text: nothing may follow it.
    pub fn without_tools(
        format: ToolFormat,
        end: &str,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        Self::cached_tools(None, Vec::new(), false, false, format.syntax(), true, end)?
            .ok_or_else(|| SchemaError::runtime("a call ban always has a grammar"))
    }

    /// [`JsonConstraint::without_tools`] for a provider-described call
    /// syntax.
    pub fn without_tools_syntax(
        syntax: &ToolSyntax,
        end: &str,
    ) -> std::result::Result<Arc<Self>, SchemaError> {
        if syntax.open.is_empty() {
            return Err(SchemaError::invalid("a tool syntax needs an open literal"));
        }
        Self::cached_tools(None, Vec::new(), false, false, Some(syntax), true, end)?
            .ok_or_else(|| SchemaError::runtime("a call ban always has a grammar"))
    }

    fn cached_tools(
        answer: Option<Arc<Self>>,
        tools: Vec<Tool>,
        required: bool,
        parallel: bool,
        syntax: Option<&ToolSyntax>,
        forbid_calls: bool,
        forbid_end: &str,
    ) -> std::result::Result<Option<Arc<Self>>, SchemaError> {
        if tools.is_empty() && !forbid_calls {
            return Ok(answer);
        }
        type Key = (usize, Vec<(String, usize)>, bool, bool, Option<ToolSyntax>, bool, String);
        type Entry = (Option<Arc<JsonConstraint>>, Vec<Tool>, Arc<JsonConstraint>);
        static CACHE: Mutex<BTreeMap<Key, Entry>> = Mutex::new(BTreeMap::new());
        let key: Key = (
            answer.as_ref().map_or(0, address),
            tools.iter().map(|(name, grammar)| (name.clone(), address(grammar))).collect(),
            required,
            parallel,
            syntax.cloned(),
            forbid_calls,
            forbid_end.to_owned(),
        );
        if let Some((_, _, found)) = lock(&CACHE).get(&key) {
            return Ok(Some(found.clone()));
        }
        let grammar = Self::build_tools(
            answer.as_ref(),
            &tools,
            required,
            parallel,
            syntax,
            forbid_calls,
            forbid_end.as_bytes(),
        )?;
        let mut cache = lock(&CACHE);
        if let Some((_, _, found)) = cache.get(&key) {
            return Ok(Some(found.clone()));
        }
        if cache.len() >= CACHE_ENTRIES {
            cache.pop_first();
        }
        let grammar = Arc::new(grammar);
        cache.insert(key, (answer, tools, grammar.clone()));
        Ok(Some(grammar))
    }

    /// The tool-choice grammar (`BuildTools`). Without a syntax, calls use
    /// the JSON envelope a non-native model is instructed to write.
    /// `forbid_calls` builds the text of [`JsonConstraint::without_tools`]
    /// instead, ended by a complete `forbid_end` when it is not empty.
    fn build_tools(
        answer: Option<&Arc<Self>>,
        tools: &[Tool],
        required: bool,
        parallel: bool,
        syntax: Option<&ToolSyntax>,
        forbid_calls: bool,
        forbid_end: &[u8],
    ) -> std::result::Result<Self, SchemaError> {
        let plain_answer = answer.is_none();
        let mut grammar = match answer {
            Some(answer) => (**answer).clone(),
            None => (*Self::object()?).clone(),
        };
        grammar.stop_only_when_complete = !plain_answer && !parallel;
        grammar.automatic_tools = plain_answer && !required;
        let mut alternatives: Rule = Vec::new();
        if let Some(answer) = answer
            && !required
        {
            alternatives.push(vec![answer.root]);
        }
        let tagged = syntax.is_some_and(|syntax| syntax.tagged.is_some());
        // Calls in one shared block (DeepSeek's) or one block each (Qwen's).
        let block = syntax.is_some_and(|syntax| !syntax.block_close.is_empty());
        let separator = syntax.map_or("", |syntax| syntax.call_separator.as_str());
        let marker: &[u8] = syntax.map_or(b"<tool_call>", |syntax| syntax.open.as_bytes());
        let end = grammar
            .tool_literal(syntax.map_or(b"}</tool_call>", |syntax| syntax.close.as_bytes()))?;
        let calls = grammar.rules.len() as u32;
        grammar.rules.push(Vec::new());
        // In tool-only mode ordinary text remains unconstrained until a
        // canonical call marker. The small prefix automaton is carried by the
        // request grammar, across tokens, speculative rollback and sampler
        // copies.
        let prose = if plain_answer && !forbid_calls {
            grammar.tool_text(marker, Some(calls))?
        } else {
            u32::MAX
        };
        if forbid_calls {
            grammar.root = grammar.forbidden_marker_text(marker, forbid_end)?;
            return Ok(grammar);
        }
        // As in llama.cpp's DeepSeek V4 and Qwen3-Coder parsers, calls end
        // the output: parallel calls share one DeepSeek block, Qwen calls may
        // follow each other, and no text may follow them.
        let qwen = tagged && !block;
        let ends_output = tagged || block || !plain_answer;
        let mut after = if ends_output {
            grammar.rules.len() as u32
        } else if parallel {
            prose
        } else {
            grammar.tool_text(marker, None)?
        };
        let separated_marker = [separator.as_bytes(), marker].concat();
        if ends_output {
            grammar.rules.push(vec![Vec::new()]);
            if qwen {
                let space = grammar.space_rule()?;
                grammar.rules[after as usize] = vec![vec![space]];
                if parallel {
                    let begin = grammar.tool_literal(&separated_marker)?;
                    grammar.rules[after as usize].push(vec![space, begin, calls]);
                }
            } else if parallel && !block {
                let begin = grammar.tool_literal(&separated_marker)?;
                grammar.rules[after as usize].push(vec![begin, calls]);
            }
        }
        if let Some(syntax) = syntax.filter(|_| block) {
            let finish = grammar.tool_literal(syntax.block_close.as_bytes())?;
            grammar.check_capacity(1, 0, 0, 0)?;
            let tail = grammar.rules.len() as u32;
            grammar.rules.push(vec![vec![finish, after]]);
            if parallel {
                if separator.is_empty() {
                    grammar.rules[tail as usize].push(vec![calls]);
                } else {
                    let joined = grammar.tool_literal(separator.as_bytes())?;
                    grammar.rules[tail as usize].push(vec![joined, calls]);
                }
            }
            after = tail;
        }
        let mut imported: HashMap<usize, u32> = HashMap::new();
        if let Some(answer) = answer {
            imported.insert(address(answer), answer.root);
        }
        // Native headers may end the reasoning phase: its rule continues
        // with the tool name (`with_reasoning`).
        let reasoning_header = syntax.filter(|syntax| syntax.reasoning_header);
        if let Some(syntax) = reasoning_header {
            grammar.reasoning_tool_prefix = format!("{}{}", syntax.open, syntax.name_prefix);
            grammar.check_capacity(1, 0, 0, 0)?;
            grammar.reasoning_tool_root = grammar.rules.len() as u32;
            grammar.rules.push(Vec::new());
        }
        for (name, arguments) in tools {
            let (begin, header_tail) = match syntax {
                Some(syntax) => {
                    if name.contains(|c: char| syntax.name_delimiters.contains(c)) {
                        return Err(SchemaError::invalid(&format!(
                            "function name cannot be written in this tool syntax: {name}"
                        )));
                    }
                    let repeated =
                        if syntax.repeat_prefix.is_empty() && syntax.repeat_suffix.is_empty() {
                            String::new()
                        } else {
                            format!("{}{name}{}", syntax.repeat_prefix, syntax.repeat_suffix)
                        };
                    (
                        format!("{}{name}{}{repeated}", syntax.name_prefix, syntax.name_suffix),
                        format!("{name}{}{repeated}", syntax.name_suffix),
                    )
                }
                None => (
                    format!("{{\"name\":{},\"arguments\":", dump(&Value::from(name.as_str()))?),
                    name.clone(),
                ),
            };
            let begin = grammar.tool_literal(begin.as_bytes())?;
            if let Some(&root) = imported.get(&address(arguments)) {
                grammar.rules[calls as usize].push(vec![begin, root, end, after]);
                if reasoning_header.is_some() {
                    let named = grammar.tool_literal(header_tail.as_bytes())?;
                    let reasoning_root = grammar.reasoning_tool_root as usize;
                    grammar.rules[reasoning_root].push(vec![named, root, end, after]);
                }
                continue;
            }
            grammar.check_capacity(
                arguments.rules.len(),
                arguments.classes.len(),
                arguments.lexemes.len(),
                arguments.argument_sets.len(),
            )?;
            let rules = grammar.rules.len() as u32;
            let classes = grammar.classes.len() as u32;
            let lexemes = grammar.lexemes.len() as u32;
            let argument_sets = grammar.argument_sets.len() as u32;
            grammar.classes.extend_from_slice(&arguments.classes);
            grammar.lexemes.extend(arguments.lexemes.iter().cloned());
            for set in &arguments.argument_sets {
                let mut set = set.clone();
                for member in &mut set.members {
                    *member += rules;
                }
                grammar.argument_sets.push(set);
            }
            for rule in &arguments.rules {
                let mut rule = rule.clone();
                for symbol in rule.iter_mut().flatten() {
                    *symbol = if *symbol & TERMINAL != 0 {
                        TERMINAL | ((*symbol & !TERMINAL) + classes)
                    } else if *symbol & LEXEME != 0 {
                        LEXEME | ((*symbol & !LEXEME) + lexemes)
                    } else if *symbol & ARGUMENTS != 0 {
                        ARGUMENTS | ((*symbol & !ARGUMENTS) + argument_sets)
                    } else {
                        *symbol + rules
                    };
                }
                grammar.rules.push(rule);
            }
            let root = arguments.root + rules;
            imported.insert(address(arguments), root);
            grammar.rules[calls as usize].push(vec![begin, root, end, after]);
            if reasoning_header.is_some() {
                let named = grammar.tool_literal(header_tail.as_bytes())?;
                let reasoning_root = grammar.reasoning_tool_root as usize;
                grammar.rules[reasoning_root].push(vec![named, root, end, after]);
            }
        }
        if plain_answer && !required {
            alternatives.push(vec![prose]);
        } else if syntax.is_some() {
            // A provider call starts at its marker. Unbounded whitespace
            // would let a model refuse a required call with newlines until
            // its token limit.
            let space = grammar.space_rule()?;
            let begin = grammar.tool_literal(marker)?;
            alternatives.push(vec![space, begin, calls]);
        } else {
            let begin = grammar.tool_literal(marker)?;
            alternatives.push(vec![begin, calls]);
        }
        grammar.check_capacity(1, 0, 0, 0)?;
        grammar.root = grammar.rules.len() as u32;
        grammar.rules.push(alternatives);
        Ok(grammar)
    }

    fn check_capacity(
        &self,
        rules: usize,
        classes: usize,
        lexemes: usize,
        argument_sets: usize,
    ) -> std::result::Result<(), SchemaError> {
        let fits =
            |current: usize, extra: usize| current <= MAX_RULES && extra <= MAX_RULES - current;
        if !fits(self.rules.len(), rules)
            || !fits(self.classes.len(), classes)
            || !fits(self.lexemes.len(), lexemes)
            || !fits(self.argument_sets.len(), argument_sets)
        {
            return Err(SchemaError::invalid("combined tool grammar exceeds its resource budget"));
        }
        Ok(())
    }

    /// llama.cpp's SPACE_RULE (`common/json-schema-to-grammar.cpp`): empty,
    /// one space, or one or two newlines followed by up to 20 spaces or
    /// tabs.
    fn space_rule(&mut self) -> std::result::Result<u32, SchemaError> {
        self.check_capacity(23, 1, 0, 0)?;
        let space = self.rules.len() as u32;
        self.rules.push(vec![Vec::new()]);
        let single_space = self.tool_literal(b" ")?;
        let newline = self.tool_literal(b"\n")?;
        let double_newline = self.tool_literal(b"\n\n")?;
        let mut indentation = ByteClass::default();
        indentation.set(b' ');
        indentation.set(b'\t');
        let indent = TERMINAL | self.classes.len() as u32;
        self.classes.push(indentation);
        let mut padding = self.rules.len() as u32;
        self.rules.push(vec![Vec::new()]);
        for _ in 0..20 {
            let next = self.rules.len() as u32;
            self.rules.push(vec![Vec::new(), vec![indent, padding]]);
            padding = next;
        }
        let alternatives = &mut self.rules[space as usize];
        alternatives.push(vec![single_space]);
        alternatives.push(vec![newline, padding]);
        alternatives.push(vec![double_newline, padding]);
        Ok(space)
    }

    fn tool_literal(&mut self, text: &[u8]) -> std::result::Result<u32, SchemaError> {
        self.check_capacity(1, 0, 0, 0)?;
        let id = self.rules.len() as u32;
        self.rules.push(vec![text.iter().map(|&b| TERMINAL | u32::from(b)).collect()]);
        Ok(id)
    }

    /// Unconstrained text that continues at `target` after `marker`, or
    /// never contains it when `target` is `None`.
    /// Text whose automaton never completes `marker`; a complete `end`
    /// ends it (`BuildTools` with `forbid_calls`). The states are the proper
    /// prefixes of both literals, each byte moving to the longest suffix that
    /// is one.
    fn forbidden_marker_text(
        &mut self,
        marker: &[u8],
        end: &[u8],
    ) -> std::result::Result<u32, SchemaError> {
        let mut states: Vec<&[u8]> = vec![b""];
        for literal in [marker, end] {
            for length in 1..literal.len() {
                if !states.contains(&&literal[..length]) {
                    states.push(&literal[..length]);
                }
            }
        }
        self.check_capacity(states.len() + 1, states.len() * 256, 0, 0)?;
        let base = self.rules.len() as u32;
        self.rules.resize(self.rules.len() + states.len(), Vec::new());
        let ended = self.rules.len() as u32;
        self.rules.push(vec![Vec::new()]);
        let mut candidate = Vec::new();
        for (state, prefix) in states.iter().enumerate() {
            self.rules[base as usize + state].push(Vec::new());
            let mut transitions: BTreeMap<u32, ByteClass> = BTreeMap::new();
            for byte in 0..=255u8 {
                candidate.clear();
                candidate.extend_from_slice(prefix);
                candidate.push(byte);
                if candidate.ends_with(marker) {
                    continue;
                }
                if !end.is_empty() && candidate.ends_with(end) {
                    transitions.entry(ended).or_default().set(byte);
                    continue;
                }
                let mut next = 0;
                for (other, suffix) in states.iter().enumerate().skip(1) {
                    if suffix.len() > states[next].len() && candidate.ends_with(suffix) {
                        next = other;
                    }
                }
                transitions.entry(base + next as u32).or_default().set(byte);
            }
            for (target, bytes) in transitions {
                let terminal = TERMINAL | self.classes.len() as u32;
                self.classes.push(bytes);
                self.rules[base as usize + state].push(vec![terminal, target]);
            }
        }
        Ok(base)
    }

    fn tool_text(
        &mut self,
        marker: &[u8],
        target: Option<u32>,
    ) -> std::result::Result<u32, SchemaError> {
        self.check_capacity(marker.len(), marker.len() * 256, 0, 0)?;
        let base = self.rules.len() as u32;
        self.rules.resize(self.rules.len() + marker.len(), Vec::new());
        for prefix in 0..marker.len() {
            self.rules[base as usize + prefix].push(Vec::new());
            for (matched, transitions) in prefix_transitions(marker, prefix).into_iter().enumerate()
            {
                if transitions.none() || (matched == marker.len() && target.is_none()) {
                    continue;
                }
                let terminal = TERMINAL | self.classes.len() as u32;
                self.classes.push(transitions);
                let next = match target {
                    Some(target) if matched == marker.len() => target,
                    _ => base + matched as u32,
                };
                self.rules[base as usize + prefix].push(vec![terminal, next]);
            }
        }
        Ok(base)
    }

    /// Expands rule symbols until every stack is empty or has a terminal or
    /// lexeme on top (`Expand`).
    fn expand(&self, mut pending: State) -> Result<State> {
        let mut output = State::new();
        let mut work = 0usize;
        while let Some(mut stack) = pending.pop() {
            work += 1;
            if work > MAX_WORK || pending.len() + 1 + output.len() > MAX_STATES {
                return Err(Error::runtime("JSON grammar state limit exceeded"));
            }
            let Some(&rule) = stack.symbols.last().filter(|&&symbol| symbol & LEAF == 0) else {
                output.push(stack);
                continue;
            };
            stack.symbols.pop();
            if rule & ARGUMENTS != 0 {
                let arguments = &self.argument_sets[(rule & !ARGUMENTS) as usize];
                if stack.used_parameters.is_empty() {
                    stack.used_parameters = vec![0; arguments.required.len()];
                }
                if stack.symbols.len() + 2 > MAX_STACK {
                    return Err(Error::runtime("JSON grammar stack limit exceeded"));
                }
                let complete = arguments
                    .required
                    .iter()
                    .zip(&stack.used_parameters)
                    .all(|(&required, &used)| used & required == required);
                for (i, &member) in arguments.members.iter().enumerate() {
                    let bit = 1u64 << (i % 64);
                    if stack.used_parameters[i / 64] & bit != 0 {
                        continue;
                    }
                    if pending.len() + output.len() >= MAX_STATES {
                        return Err(Error::runtime("JSON grammar state limit exceeded"));
                    }
                    let mut next = stack.clone();
                    next.used_parameters[i / 64] |= bit;
                    next.symbols.push(rule);
                    next.symbols.push(member);
                    pending.push(next);
                }
                if complete {
                    stack.used_parameters.clear();
                    pending.push(stack);
                }
                continue;
            }
            let sequences = &self.rules[rule as usize];
            for (index, sequence) in sequences.iter().enumerate() {
                if stack.symbols.len() + sequence.len() > MAX_STACK {
                    return Err(Error::runtime("JSON grammar stack limit exceeded"));
                }
                if index + 1 == sequences.len() {
                    // The last alternative takes the stack itself.
                    stack.symbols.extend(sequence.iter().rev());
                    pending.push(stack);
                    break;
                }
                let mut symbols = Vec::with_capacity(stack.symbols.len() + sequence.len());
                symbols.extend_from_slice(&stack.symbols);
                symbols.extend(sequence.iter().rev());
                pending.push(Stack {
                    symbols,
                    lexeme: stack.lexeme.clone(),
                    used_parameters: stack.used_parameters.clone(),
                });
            }
        }
        output.sort_unstable();
        output.dedup();
        Ok(output)
    }

    /// The states before any output (`Start`).
    pub fn start(&self) -> Result<State> {
        self.expand(vec![Stack {
            symbols: vec![self.root],
            lexeme: LexemeState::default(),
            used_parameters: Vec::new(),
        }])
    }

    /// The states after `byte` (`Advance`); empty when no stack admits it.
    pub fn advance(&self, state: &State, byte: u8) -> Result<State> {
        let mut next = State::new();
        for stack in state {
            let Some(&symbol) = stack.symbols.last() else {
                continue;
            };
            if symbol & LEXEME != 0 {
                let lexeme = &self.lexemes[(symbol & !LEXEME) as usize];
                if !lexeme.allows_byte(byte) {
                    continue;
                }
                // Only a byte the lexeme takes copies the stack.
                let mut lexeme_state = stack.lexeme.clone();
                let result = lexeme.advance(&mut lexeme_state, byte);
                if !result.prefix && !result.complete {
                    continue;
                }
                let mut candidate = Stack {
                    symbols: stack.symbols.clone(),
                    lexeme: lexeme_state,
                    used_parameters: stack.used_parameters.clone(),
                };
                if result.complete {
                    if result.prefix {
                        next.push(candidate.clone());
                    }
                    candidate.symbols.pop();
                    candidate.lexeme.clear();
                }
                next.push(candidate);
            } else if self.classes[(symbol & !TERMINAL) as usize].test(byte) {
                let mut candidate = stack.clone();
                candidate.symbols.pop();
                next.push(candidate);
            }
        }
        self.expand(next)
    }

    /// Whether the output so far is a complete value (`Complete`).
    pub fn complete(&self, state: &State) -> bool {
        state.iter().any(|stack| stack.symbols.is_empty())
    }

    /// Whether `state` is still in the [`JsonConstraint::with_reasoning`]
    /// phase, or before its opener (`InReasoning`). Until the close or a call
    /// header completes, some stack still holds a reasoning rule or lexeme,
    /// even where another reads the close's last byte.
    pub fn in_reasoning(&self, state: &State) -> bool {
        state.iter().any(|stack| {
            stack.symbols.iter().any(|&symbol| {
                if symbol & LEXEME != 0 {
                    return symbol & !LEXEME >= self.reasoning_lexemes;
                }
                symbol & (TERMINAL | ARGUMENTS) == 0 && symbol >= self.reasoning_rules
            })
        })
    }

    /// The instruction that describes the constraint to the model.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    /// `state` as a mask cache key (`CanonicalMaskState`).
    fn canonical_mask_state(&self, state: &State, token_bytes: usize) -> State {
        let mut canonical = state.clone();
        for stack in &mut canonical {
            if let Some(&symbol) = stack.symbols.last()
                && symbol & LEXEME != 0
            {
                self.lexemes[(symbol & !LEXEME) as usize]
                    .canonical_mask_state(&mut stack.lexeme, token_bytes);
            }
        }
        canonical.sort_unstable();
        canonical.dedup();
        canonical
    }

    /// Whether a lexeme on top of a stack keeps text a trie walk may not
    /// intern.
    fn uncacheable(&self, state: &State) -> bool {
        state.iter().any(|stack| {
            stack.symbols.last().is_some_and(|&symbol| {
                symbol & LEXEME != 0
                    && !self.lexemes[(symbol & !LEXEME) as usize].cache_transitions()
            })
        })
    }
}

/// A token's text and whether it stops generation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Piece {
    pub text: Vec<u8>,
    pub stop: bool,
}

/// A trie node while the vocabulary is read.
#[derive(Debug, Clone, Default)]
struct Node {
    /// Child and byte.
    edges: Vec<(u32, u8)>,
    tokens: Vec<u32>,
}

/// The token trie in contiguous arrays: node `n` has the edges
/// `edges[first_edge[n]..first_edge[n + 1]]` in insertion order and the
/// tokens `tokens[first_token[n]..first_token[n + 1]]`.
#[derive(Debug, Default)]
struct Trie {
    first_edge: Vec<u32>,
    edges: Vec<(u32, u8)>,
    first_token: Vec<u32>,
    tokens: Vec<u32>,
}

impl Trie {
    fn new(nodes: Vec<Node>) -> Self {
        let mut trie = Self::default();
        for node in nodes {
            trie.first_edge.push(trie.edges.len() as u32);
            trie.edges.extend(node.edges);
            trie.first_token.push(trie.tokens.len() as u32);
            trie.tokens.extend(node.tokens);
        }
        trie.first_edge.push(trie.edges.len() as u32);
        trie.first_token.push(trie.tokens.len() as u32);
        trie
    }

    fn edges(&self, node: usize) -> &[(u32, u8)] {
        &self.edges[self.first_edge[node] as usize..self.first_edge[node + 1] as usize]
    }

    fn tokens(&self, node: usize) -> &[u32] {
        &self.tokens[self.first_token[node] as usize..self.first_token[node + 1] as usize]
    }
}

/// A vocabulary as a byte trie of its tokens (`ConstraintVocabulary`).
#[derive(Debug)]
pub struct ConstraintVocabulary {
    trie: Trie,
    pieces: Vec<Piece>,
    max_token_bytes: usize,
    /// Tokens that may hold a native reasoning boundary: stop and empty
    /// tokens and those containing '<' (`reasoning_boundary_tokens_`).
    reasoning_boundary_tokens: Vec<u32>,
}

/// A byte transition of an interned state that no stack admits.
const REJECTED: u32 = u32::MAX - 1;

/// Interned states of one mask computation; with the rejection, 8,192
/// transition targets.
const MAX_LIVE_STATES: usize = 8191;

/// A grammar state interned during a trie walk, with its byte transitions
/// (`u32::MAX` unknown, [`REJECTED`] dead).
struct CachedState {
    /// Shared with the intern map's key.
    state: Rc<State>,
    /// A lexeme on top keeps text the walk may not intern.
    uncacheable: bool,
    next: Box<[u32; 256]>,
}

impl CachedState {
    fn new(grammar: &JsonConstraint, state: Rc<State>) -> Self {
        Self { uncacheable: grammar.uncacheable(&state), state, next: Box::new([u32::MAX; 256]) }
    }
}

/// The states and transitions of one mask computation.
struct Walk {
    states: Vec<CachedState>,
    intern: BTreeMap<Rc<State>, u32>,
}

impl ConstraintVocabulary {
    /// Reads `size` tokens through `reader`.
    pub fn new(size: u32, mut reader: impl FnMut(u32) -> Result<Piece>) -> Result<Self> {
        if size == 0 || size > 1_048_576 {
            return Err(Error::invalid("constraint vocabulary size is unsupported"));
        }
        let mut nodes = vec![Node::default()];
        let mut pieces = Vec::with_capacity(size as usize);
        let mut max_token_bytes = 0;
        let mut total_bytes = 0usize;
        let mut reasoning_boundary_tokens = Vec::new();
        for token in 0..size {
            let piece = reader(token)?;
            if piece.stop || piece.text.is_empty() || piece.text.contains(&b'<') {
                reasoning_boundary_tokens.push(token);
            }
            total_bytes += piece.text.len();
            if total_bytes > 64 * 1024 * 1024 {
                return Err(Error::invalid("constraint vocabulary exceeds 64 MiB"));
            }
            if !piece.stop && !piece.text.is_empty() {
                if piece.text.len() > 4096 {
                    return Err(Error::invalid("constraint vocabulary token exceeds 4096 bytes"));
                }
                max_token_bytes = max_token_bytes.max(piece.text.len());
                let mut node = 0usize;
                for &byte in &piece.text {
                    let child = nodes.len();
                    let edges = &mut nodes[node].edges;
                    if let Some(&(existing, _)) = edges.iter().find(|&&(_, b)| b == byte) {
                        node = existing as usize;
                        continue;
                    }
                    edges.push((child as u32, byte));
                    if child >= 4_000_000 {
                        return Err(Error::invalid("constraint token trie exceeds its node limit"));
                    }
                    nodes.push(Node::default());
                    node = child;
                }
                nodes[node].tokens.push(token);
            }
            pieces.push(piece);
        }
        Ok(Self { trie: Trie::new(nodes), pieces, max_token_bytes, reasoning_boundary_tokens })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The text of `token`; empty outside the vocabulary (`PieceText`).
    pub fn piece_text(&self, token: u32) -> &[u8] {
        self.pieces.get(token as usize).map_or(&[], |piece| &piece.text)
    }

    /// Per token whether its text ends inside a UTF-8 character, as
    /// llama.cpp's `common_utf8_is_complete` reads it: the last lead byte
    /// within the final four bytes must have all its continuation bytes.
    pub fn partial_utf8(&self) -> Vec<bool> {
        self.pieces
            .iter()
            .map(|piece| {
                let text = &piece.text;
                let mut complete = text.is_empty();
                for i in 1..=text.len().min(4) {
                    let byte = text[text.len() - i];
                    if byte & 0xC0 != 0x80 {
                        let needed = match byte {
                            0xF0.. => 4,
                            0xE0.. => 3,
                            0xC0.. => 2,
                            _ => 1,
                        };
                        complete = i >= needed;
                        break;
                    }
                }
                !complete
            })
            .collect()
    }

    /// Per token whether its text is only whitespace (`blank_tokens_`): a
    /// reasoning budget that waits for the output to open its reasoning
    /// skips these.
    pub fn blank(&self) -> Vec<bool> {
        self.pieces
            .iter()
            .map(|piece| {
                !piece.text.is_empty()
                    && piece.text.iter().all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
            })
            .collect()
    }

    /// The tokens `grammar` admits from `state` (`Allowed`): whole tokens
    /// whose bytes it accepts, and stop tokens once the value is complete.
    pub fn allowed(&self, grammar: &JsonConstraint, state: &State) -> Result<Vec<bool>> {
        if state.iter().any(|stack| {
            stack.symbols.last().is_some_and(|&symbol| {
                symbol & LEXEME != 0
                    && grammar.lexemes[(symbol & !LEXEME) as usize].plain_reasoning(&stack.lexeme)
            })
        }) {
            // Neither native boundary can begin without '<', so most
            // vocabulary entries are valid without walking their bytes.
            // Boundary, empty and stop tokens still take the whole grammar,
            // including tokens holding both a boundary and constrained output.
            let mut mask = vec![true; self.pieces.len()];
            for &token in &self.reasoning_boundary_tokens {
                mask[token as usize] = self.allows(grammar, state, token)?;
            }
            return Ok(mask);
        }
        let mut mask = vec![false; self.pieces.len()];
        if grammar.complete(state) {
            for (allowed, piece) in mask.iter_mut().zip(&self.pieces) {
                *allowed = piece.stop || (grammar.automatic_tools && piece.text.is_empty());
            }
            if grammar.stop_only_when_complete {
                return Ok(mask);
            }
        }
        // Intern the grammar states reached while walking the token trie.
        // Long word tokens share both trie prefixes and string-body
        // transitions; expanding a pushdown state once per byte edge would
        // otherwise dominate decode time.
        let initial = Rc::new(state.clone());
        let mut walk = Walk {
            states: vec![CachedState::new(grammar, initial.clone())],
            intern: BTreeMap::from([(initial, 0)]),
        };
        let mut work = 0usize;
        self.walk(grammar, &mut walk, &mut mask, &mut work)?;
        if !mask.iter().any(|&allowed| allowed) {
            return Err(Error::runtime("JSON constraint has no valid token"));
        }
        Ok(mask)
    }

    /// Walks the trie depth first through interned states, in edge order.
    /// Each reachable node is visited once, whichever the order, so the
    /// mask and the work count do not depend on it.
    fn walk(
        &self,
        grammar: &JsonConstraint,
        walk: &mut Walk,
        mask: &mut [bool],
        work: &mut usize,
    ) -> Result<()> {
        // Node and interned state.
        let mut pending: Vec<(u32, u32)> = vec![(0, 0)];
        while let Some((node, current)) = pending.pop() {
            let node = node as usize;
            let cached = &walk.states[current as usize];
            // Numeric predicates keep their scalar text; walk those branches
            // with depth-bounded scratch rather than a 256-way transition
            // table per vocabulary prefix.
            if cached.uncacheable {
                self.direct(grammar, node, &cached.state, mask, work)?;
                continue;
            }
            *work += 1;
            if *work > MAX_WORK {
                return Err(Error::runtime("JSON token mask work limit exceeded"));
            }
            for &token in self.trie.tokens(node) {
                mask[token as usize] = true;
            }
            let children = pending.len();
            self.expand_edges(grammar, walk, node, current, &mut pending, mask, work)?;
            pending[children..].reverse();
        }
        Ok(())
    }

    /// Queues the children of `node` reached from interned state
    /// `current`.
    #[allow(clippy::too_many_arguments)]
    fn expand_edges(
        &self,
        grammar: &JsonConstraint,
        walk: &mut Walk,
        node: usize,
        current: u32,
        pending: &mut Vec<(u32, u32)>,
        mask: &mut [bool],
        work: &mut usize,
    ) -> Result<()> {
        for &(child, byte) in self.trie.edges(node) {
            let mut transition = walk.states[current as usize].next[usize::from(byte)];
            if transition == u32::MAX {
                let next = grammar.advance(&walk.states[current as usize].state, byte)?;
                transition = if next.is_empty() {
                    REJECTED
                } else {
                    match walk.intern.get(&next) {
                        Some(&id) => id,
                        // Cache capacity is an optimization limit, not a
                        // language limit.
                        None if walk.states.len() >= MAX_LIVE_STATES => {
                            self.direct(grammar, child as usize, &next, mask, work)?;
                            continue;
                        }
                        None => {
                            let id = walk.states.len() as u32;
                            let next = Rc::new(next);
                            walk.intern.insert(next.clone(), id);
                            walk.states.push(CachedState::new(grammar, next));
                            id
                        }
                    }
                };
                walk.states[current as usize].next[usize::from(byte)] = transition;
            }
            if transition != REJECTED {
                pending.push((child, transition));
            }
        }
        Ok(())
    }

    /// Walks the trie below `node` advancing `current` byte by byte.
    fn direct(
        &self,
        grammar: &JsonConstraint,
        node: usize,
        current: &State,
        mask: &mut [bool],
        work: &mut usize,
    ) -> Result<()> {
        *work += 1;
        if *work > MAX_WORK {
            return Err(Error::runtime("JSON token mask work limit exceeded"));
        }
        for &token in self.trie.tokens(node) {
            mask[token as usize] = true;
        }
        for &(child, byte) in self.trie.edges(node) {
            let next = grammar.advance(current, byte)?;
            if !next.is_empty() {
                self.direct(grammar, child as usize, &next, mask, work)?;
            }
        }
        Ok(())
    }

    /// The state after an admitted `token` (`Accept`); a stop token keeps a
    /// complete state.
    pub fn accept(&self, grammar: &JsonConstraint, state: &State, token: u32) -> Result<State> {
        let invalid = || Error::runtime("invalid token accepted by JSON constraint");
        let piece = self.pieces.get(token as usize).ok_or_else(invalid)?;
        if (piece.stop || (grammar.automatic_tools && piece.text.is_empty()))
            && grammar.complete(state)
        {
            return Ok(state.clone());
        }
        if piece.stop || piece.text.is_empty() {
            return Err(invalid());
        }
        let mut next = state.clone();
        for &byte in &piece.text {
            next = grammar.advance(&next, byte)?;
        }
        if next.is_empty() {
            return Err(invalid());
        }
        Ok(next)
    }

    /// Whether the mask of `state` admits `token` (`Allows`), without
    /// computing the mask: an argmax that obeys the grammar needs no
    /// download.
    pub fn allows(&self, grammar: &JsonConstraint, state: &State, token: u32) -> Result<bool> {
        let piece = self
            .pieces
            .get(token as usize)
            .ok_or_else(|| Error::invalid("token outside the constraint vocabulary"))?;
        if grammar.stop_only_when_complete && grammar.complete(state) {
            return Ok(piece.stop);
        }
        if piece.stop {
            return Ok(grammar.complete(state));
        }
        if piece.text.is_empty() {
            return Ok(grammar.automatic_tools && grammar.complete(state));
        }
        let mut next = state.clone();
        for &byte in &piece.text {
            next = grammar.advance(&next, byte)?;
            if next.is_empty() {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// A vocabulary mask packed 32 tokens per word: bit `t % 32` of word
/// `t / 32` admits token `t` (`TokenBitmask`). `restricts` is false when
/// every token is allowed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenBitmask {
    pub words: Vec<u32>,
    pub restricts: bool,
}

impl TokenBitmask {
    fn new(mask: &[bool]) -> Self {
        let mut bits = Self { words: vec![0; mask.len().div_ceil(32)], restricts: false };
        for (token, &allowed) in mask.iter().enumerate() {
            if allowed {
                bits.words[token / 32] |= 1 << (token % 32);
            } else {
                bits.restricts = true;
            }
        }
        bits
    }
}

/// Token masks a [`TokenConstraint`] keeps (`kMaskCacheEntries`). Each holds
/// a byte and a bit mask of the whole vocabulary (about 280 KiB for a
/// 248K-token model); long tool calls revisit at most a few dozen canonical
/// states.
const MASK_CACHE_ENTRIES: usize = 128;

/// A cached mask as bytes and as packed bits (`MaskEntry`).
#[derive(Debug, Clone)]
struct MaskEntry {
    bytes: Arc<Vec<bool>>,
    bits: Arc<TokenBitmask>,
}

/// The masks by canonical state, least recently used out first (`masks_`
/// and `lru_`): each entry carries the tick of its last use, `by_use` the
/// states by tick.
#[derive(Debug, Default)]
struct MaskCache {
    entries: BTreeMap<State, (MaskEntry, u64)>,
    by_use: BTreeMap<u64, State>,
    tick: u64,
}

impl MaskCache {
    /// The entry of `state`, now the most recently used.
    fn touch(&mut self, state: &State) -> Option<MaskEntry> {
        let (entry, used) = self.entries.get_mut(state)?;
        self.tick += 1;
        if let Some(key) = self.by_use.remove(used) {
            self.by_use.insert(self.tick, key);
        }
        *used = self.tick;
        Some(entry.clone())
    }

    /// Adds `state`'s entry as the most recently used. A full cache first
    /// drops its least recently used entry, unless that is `initial`, whose
    /// mask every request needs: the next one goes then.
    fn insert(&mut self, state: State, entry: MaskEntry, initial: &State) -> MaskEntry {
        if self.entries.len() >= MASK_CACHE_ENTRIES {
            let mut oldest = self.by_use.iter();
            let victim = match oldest.next() {
                Some((&tick, first)) if first == initial => {
                    oldest.next().map_or(tick, |(&next, _)| next)
                }
                first => first.map_or(0, |(&tick, _)| tick),
            };
            if let Some(key) = self.by_use.remove(&victim) {
                self.entries.remove(&key);
            }
        }
        self.tick += 1;
        self.by_use.insert(self.tick, state.clone());
        self.entries.insert(state, (entry.clone(), self.tick));
        entry
    }
}

/// A grammar bound to a vocabulary, with the 128 most recently used token
/// masks cached by canonical state (`TokenConstraint`).
#[derive(Debug)]
pub struct TokenConstraint {
    grammar: Arc<JsonConstraint>,
    vocabulary: Arc<ConstraintVocabulary>,
    masks: Mutex<MaskCache>,
    /// The canonical start state, whose mask every request needs.
    initial: State,
}

impl TokenConstraint {
    pub fn new(grammar: Arc<JsonConstraint>, vocabulary: Arc<ConstraintVocabulary>) -> Self {
        let initial = grammar
            .start()
            .map(|start| grammar.canonical_mask_state(&start, vocabulary.max_token_bytes))
            .unwrap_or_default();
        Self { grammar, vocabulary, masks: Mutex::new(MaskCache::default()), initial }
    }

    pub fn grammar(&self) -> &Arc<JsonConstraint> {
        &self.grammar
    }

    pub fn vocabulary(&self) -> &Arc<ConstraintVocabulary> {
        &self.vocabulary
    }

    /// The admitted tokens from `state` (`Allowed`); states that differ only
    /// in counts the mask cannot depend on share a cached mask.
    pub fn allowed(&self, state: &State) -> Result<Arc<Vec<bool>>> {
        Ok(self.lookup_or_build(state)?.bytes)
    }

    /// The packed mask of `state` if its mask is cached already, without
    /// building one (`LookupCachedBitmask`).
    pub fn lookup_cached_bitmask(&self, state: &State) -> Option<Arc<TokenBitmask>> {
        let canonical = self.grammar.canonical_mask_state(state, self.vocabulary.max_token_bytes);
        lock(&self.masks).touch(&canonical).map(|entry| entry.bits)
    }

    /// The cached masks of `state`, built on a miss (`LookupOrBuild`).
    fn lookup_or_build(&self, state: &State) -> Result<MaskEntry> {
        let canonical = self.grammar.canonical_mask_state(state, self.vocabulary.max_token_bytes);
        if let Some(found) = lock(&self.masks).touch(&canonical) {
            return Ok(found);
        }
        let bytes = self.vocabulary.allowed(&self.grammar, &canonical)?;
        let bits = Arc::new(TokenBitmask::new(&bytes));
        let entry = MaskEntry { bytes: Arc::new(bytes), bits };
        let mut masks = lock(&self.masks);
        if let Some(found) = masks.touch(&canonical) {
            return Ok(found);
        }
        Ok(masks.insert(canonical, entry, &self.initial))
    }
}
