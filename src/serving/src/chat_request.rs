//! Chat Completions, Responses and Messages bodies decoded by
//! gufo-chat-request (`chat_request.cpp`): the server's side of a decode,
//! the [`Host`] whose helpers the completions endpoints share and whose
//! events build the [`ChatRequest`], with the rejections the C++ server
//! answers.

use std::sync::Arc;

use gufo_chat_request::{Api, Defaults, Failure, Host, HostField, Op, Outcome, Refusal};
use gufo_core::json::{self, Numbers, Value};
use gufo_core::json_constraint::JsonConstraint;
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::lora::TextLoraScale;
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ChatTool, ImageDetail, ImagePart, MessagePart,
    ReasoningEffort, ReasoningOptions, ToolArgument, ToolCall, ToolChoice,
};

use crate::backend::{SamplingDefaults, TextGenerationBackend};
use crate::http::HttpResponse;
use crate::image_url::{ImageReadBudget, MAX_ENCODED_IMAGE_BYTES, read_image_url};
use crate::logprobs::{parse_logprobs, parse_responses_logprobs};
use crate::response_format::parse_response_format;
use crate::sampling_request::parse_sampling_config;
use crate::stop_sequences::{StopSequenceFormat, parse_stop_sequences};

/// The request bodies the decoder reads (`ChatApi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatApi {
    Chat,
    Responses,
    Messages,
}

/// The compatibility check Responses and Messages run on the body
/// (`ReadCompatibilityOptions`), with the thinking mode that resolves the
/// sampling defaults: the validated output limit and sampling, or the
/// rejection.
pub type CompatibilityCheck<'a> =
    dyn Fn(ChatApi, &Value, Option<bool>) -> Result<(usize, SamplingConfig), HttpResponse> + 'a;

/// Reads an image URL within the budget: the bytes, or the message a client
/// gets.
pub type ImageReader<'a> = dyn Fn(&str, &mut ImageReadBudget) -> Result<Vec<u8>, String> + 'a;

/// Compiles a strict tool's parameters, or says why not.
pub type SchemaCompiler<'a> = dyn Fn(&Value) -> Result<(), String> + 'a;

/// What decoding needs from the server (`ChatDecodeEnvironment`).
/// [`chat_environment`] fills it from a backend; tests replace the hooks.
pub struct ChatDecodeEnvironment<'a> {
    /// Chat: the name a request without "model" selects when one is optional.
    pub model_id: String,
    pub accepts_images: bool,
    /// The registered text adapters a request's `lora` may name
    /// (`lora_count`, Gufo #1536).
    pub lora_count: usize,
    /// Encoded bytes all images of the request may read.
    pub image_budget_bytes: usize,
    /// Chat merges these after parsing; Responses and Messages start from
    /// them.
    pub reasoning_defaults: ReasoningOptions,
    pub sampling_defaults: SamplingDefaults,
    pub serves_model: Box<dyn Fn(&str) -> bool + 'a>,
    pub read_image: Box<ImageReader<'a>>,
    pub compile_schema: Box<SchemaCompiler<'a>>,
    /// Responses and Messages only.
    pub compatibility: Option<Box<CompatibilityCheck<'a>>>,
}

/// A decoded body: the request and the fields the endpoint handlers read
/// (`DecodedChatRequest`).
#[derive(Debug, Clone, Default)]
pub struct DecodedChatRequest {
    pub chat: ChatRequest,
    /// Chat: the selected name; Responses and Messages: "model" when it is
    /// a string.
    pub model: Option<String>,
    /// Chat: the requested limit; Responses and Messages: the validated
    /// limit.
    pub max_tokens: Option<usize>,
    pub sampling: SamplingConfig,
    pub stream: bool,
    pub include_usage: bool,
}

/// The rejection body `Error` (openai_chat.cpp) and `Err` (http_server.cpp)
/// share (`ChatRejection`).
pub fn chat_rejection(status: u16, message: &str, code: &str) -> HttpResponse {
    let body = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", "invalid_request_error")
            .with("code", code),
    );
    let reason = if status == 404 { "Not Found" } else { "Bad Request" };
    HttpResponse::new(status, reason, body.dump().unwrap_or_default().into_bytes())
}

/// The image reader of every decode (`core::ReadImageUrl`).
fn read_image(url: &str, budget: &mut ImageReadBudget) -> Result<Vec<u8>, String> {
    read_image_url(url, budget).map_err(|error| error.message().to_owned())
}

/// The schema compiler of every decode: a strict tool's parameters.
fn compile_schema(schema: &Value) -> Result<(), String> {
    JsonConstraint::compile(schema, true).map(drop).map_err(|error| error.message().to_owned())
}

/// The backend's names, defaults, image reader and schema compiler, without
/// a compatibility check (`ChatEnvironment`).
pub fn chat_environment(backend: &Arc<dyn TextGenerationBackend>) -> ChatDecodeEnvironment<'_> {
    ChatDecodeEnvironment {
        model_id: backend.model_id(),
        accepts_images: backend.supports_images(),
        lora_count: backend.lora_count(),
        image_budget_bytes: MAX_ENCODED_IMAGE_BYTES,
        reasoning_defaults: backend.reasoning_defaults(),
        sampling_defaults: backend.sampling_defaults(),
        serves_model: Box::new(move |name| backend.serves_model(name)),
        read_image: Box::new(read_image),
        compile_schema: Box::new(compile_schema),
        compatibility: None,
    }
}

/// The hooks the fragments use: the image reader and schema compiler
/// (`FragmentEnvironment`).
fn fragment_environment() -> ChatDecodeEnvironment<'static> {
    ChatDecodeEnvironment {
        model_id: String::new(),
        accepts_images: true,
        lora_count: 0,
        image_budget_bytes: MAX_ENCODED_IMAGE_BYTES,
        reasoning_defaults: ReasoningOptions::default(),
        sampling_defaults: SamplingDefaults::default(),
        serves_model: Box::new(|_| false),
        read_image: Box::new(read_image),
        compile_schema: Box::new(compile_schema),
        compatibility: None,
    }
}

fn effort_value(effort: ReasoningEffort) -> u8 {
    match effort {
        ReasoningEffort::Minimal => gufo_chat_request::EFFORT_MINIMAL,
        ReasoningEffort::Low => gufo_chat_request::EFFORT_LOW,
        ReasoningEffort::Medium => gufo_chat_request::EFFORT_MEDIUM,
        ReasoningEffort::High => gufo_chat_request::EFFORT_HIGH,
        ReasoningEffort::XHigh => gufo_chat_request::EFFORT_XHIGH,
        ReasoningEffort::Max => gufo_chat_request::EFFORT_MAX,
    }
}

/// `EffortFrom`; the decoder only emits the six values.
fn effort_from(value: i64) -> Outcome<ReasoningEffort> {
    Ok(match u8::try_from(value).map_err(|_| Failure::Internal)? {
        gufo_chat_request::EFFORT_MINIMAL => ReasoningEffort::Minimal,
        gufo_chat_request::EFFORT_LOW => ReasoningEffort::Low,
        gufo_chat_request::EFFORT_MEDIUM => ReasoningEffort::Medium,
        gufo_chat_request::EFFORT_HIGH => ReasoningEffort::High,
        gufo_chat_request::EFFORT_XHIGH => ReasoningEffort::XHigh,
        gufo_chat_request::EFFORT_MAX => ReasoningEffort::Max,
        _ => return Err(Failure::Internal),
    })
}

fn tool_choice_from(value: i64) -> Outcome<ToolChoice> {
    match i32::try_from(value).map_err(|_| Failure::Internal)? {
        gufo_chat_request::TOOL_CHOICE_AUTO => Ok(ToolChoice::Auto),
        gufo_chat_request::TOOL_CHOICE_NONE => Ok(ToolChoice::None),
        gufo_chat_request::TOOL_CHOICE_REQUIRED => Ok(ToolChoice::Required),
        _ => Err(Failure::Internal),
    }
}

fn role_from(value: i64) -> Outcome<ChatRole> {
    match i32::try_from(value).map_err(|_| Failure::Internal)? {
        gufo_chat_request::ROLE_SYSTEM => Ok(ChatRole::System),
        gufo_chat_request::ROLE_DEVELOPER => Ok(ChatRole::Developer),
        gufo_chat_request::ROLE_USER => Ok(ChatRole::User),
        gufo_chat_request::ROLE_ASSISTANT => Ok(ChatRole::Assistant),
        gufo_chat_request::ROLE_TOOL => Ok(ChatRole::Tool),
        _ => Err(Failure::Internal),
    }
}

fn reasoning_defaults(options: &ReasoningOptions) -> gufo_chat_request::Reasoning {
    gufo_chat_request::Reasoning {
        enabled: options.enabled,
        effort: options.effort.map(effort_value),
        preserve_thinking: options.preserve_thinking,
        budget_tokens: options.budget_tokens.map(|tokens| tokens as u64),
    }
}

fn tool_choice_default(choice: ToolChoice) -> gufo_chat_request::ToolChoice {
    match choice {
        ToolChoice::Auto => gufo_chat_request::ToolChoice::Auto,
        ToolChoice::None => gufo_chat_request::ToolChoice::None,
        ToolChoice::Required => gufo_chat_request::ToolChoice::Required,
    }
}

/// `Thinking`: the helper's thinking mode, -1 for unset.
fn thinking(argument: i32) -> Option<bool> {
    (argument != -1).then_some(argument != 0)
}

/// `UpToNul`: a C++ message ends at its first NUL.
fn up_to_nul(message: &str) -> &str {
    message.split('\0').next().unwrap_or_default()
}

/// One decode: the hooks, the request the helpers and the emitted steps
/// build, and why it stopped (`Decoder`).
struct Decoder<'e, 'b> {
    environment: &'e ChatDecodeEnvironment<'e>,
    budget: &'b mut ImageReadBudget,
    pending: DecodedChatRequest,
    images: Vec<Arc<Vec<u8>>>,
    rejection: Option<HttpResponse>,
    rejection_message: String,
    namespace_key: String,
}

impl<'e, 'b> Decoder<'e, 'b> {
    fn new(environment: &'e ChatDecodeEnvironment<'e>, budget: &'b mut ImageReadBudget) -> Self {
        Self {
            environment,
            budget,
            pending: DecodedChatRequest::default(),
            images: Vec::new(),
            rejection: None,
            rejection_message: String::new(),
            namespace_key: String::new(),
        }
    }

    fn reject(&mut self, response: HttpResponse) -> Outcome<()> {
        self.rejection = Some(response);
        Err(Failure::HostRejected)
    }

    fn message(&mut self) -> Outcome<&mut ChatMessage> {
        self.pending.chat.messages.last_mut().ok_or(Failure::Internal)
    }

    fn call(&mut self) -> Outcome<&mut ToolCall> {
        self.message()?.tool_calls.last_mut().ok_or(Failure::Internal)
    }

    fn tool(&mut self) -> Outcome<&mut ChatTool> {
        self.pending.chat.tools.last_mut().ok_or(Failure::Internal)
    }

    /// Runs the decoder (`Run`): `Ok` when it accepted the body; otherwise
    /// the rejection is kept.
    fn run(&mut self, api: Api, body: &[u8], defaults: &Defaults) -> Result<bool, Refusal> {
        match gufo_chat_request::decode_request(api, body, defaults, self) {
            Ok(()) => Ok(true),
            Err(Refusal::Rejected(rejection)) => {
                self.rejection_message = rejection.message;
                self.rejection = Some(chat_rejection(
                    rejection.status as u16,
                    &self.rejection_message,
                    rejection.code,
                ));
                Ok(false)
            }
            Err(Refusal::HostRejected) if self.rejection.is_some() => Ok(false),
            // The C++ decoders caught std::bad_alloc with the other
            // exceptions of json::parse and answered 400 with its message;
            // keep that answer.
            Err(Refusal::NoMemory) => {
                self.rejection_message = "std::bad_alloc".into();
                self.rejection = Some(chat_rejection(400, "std::bad_alloc", "parse_error"));
                Ok(false)
            }
            Err(other) => Err(other),
        }
    }
}

impl Host for Decoder<'_, '_> {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok((self.environment.serves_model)(name))
    }

    fn read_image(&mut self, url: &[u8]) -> Outcome<u32> {
        let url = String::from_utf8_lossy(url);
        // An image read that runs out of memory answers 400 with its
        // message too, as the C++ decoders did.
        let bytes = (self.environment.read_image)(&url, self.budget).map_err(Failure::Invalid)?;
        self.images.push(Arc::new(bytes));
        u32::try_from(self.images.len() - 1).map_err(|_| Failure::Internal)
    }

    fn compile_schema(&mut self, json: &[u8]) -> Outcome<()> {
        let schema = json::parse(json).map_err(|_| Failure::Internal)?;
        (self.environment.compile_schema)(&schema).map_err(Failure::Invalid)
    }

    fn field(&mut self, field: HostField, argument: i32, json: Option<&[u8]>) -> Outcome<()> {
        let found = match json.filter(|json| !json.is_empty()) {
            Some(json) => Some(json::parse(json).map_err(|_| Failure::Internal)?),
            None => None,
        };
        let found = found.as_ref();
        match field {
            HostField::ResponseFormat | HostField::TextFormat => {
                let text_format = field == HostField::TextFormat;
                match parse_response_format(found, text_format) {
                    Ok(format) => {
                        let chat = &mut self.pending.chat;
                        chat.response_format = format.map(gufo_core::text::OutputGrammar);
                        chat.response_format_json.clear();
                        chat.response_format_responses = false;
                        if chat.response_format.is_some() {
                            chat.response_format_json = json
                                .map(|json| String::from_utf8_lossy(json).into_owned())
                                .unwrap_or_default();
                            chat.response_format_responses = text_format;
                            let source = if text_format {
                                found
                            } else {
                                found.and_then(|format| format.find("json_schema"))
                            };
                            if let Some(source) = source {
                                chat.response_format_description =
                                    source.member_str("description", "");
                            }
                        }
                        Ok(())
                    }
                    Err(message) => {
                        self.reject(chat_rejection(400, &message, "invalid_response_format"))
                    }
                }
            }
            HostField::Stop => match parse_stop_sequences(found, StopSequenceFormat::OpenAi) {
                Ok(stops) => {
                    self.pending.chat.stop_sequences = stops;
                    Ok(())
                }
                Err(message) => self.reject(chat_rejection(400, &message, "invalid_stop")),
            },
            HostField::StopSequences => {
                match parse_stop_sequences(found, StopSequenceFormat::Anthropic) {
                    Ok(stops) => {
                        self.pending.chat.stop_sequences = stops;
                        Ok(())
                    }
                    Err(message) => {
                        self.reject(chat_rejection(400, up_to_nul(&message), "invalid_request"))
                    }
                }
            }
            HostField::Sampling => {
                let body = found.ok_or(Failure::Internal)?;
                let defaults = self.environment.sampling_defaults.resolve(thinking(argument));
                match parse_sampling_config(body, &defaults) {
                    Ok(sampling) => {
                        self.pending.sampling = sampling;
                        Ok(())
                    }
                    Err(error) => self.reject(chat_rejection(400, &error.message, &error.code)),
                }
            }
            HostField::Logprobs => {
                let body = found.ok_or(Failure::Internal)?;
                match parse_logprobs(body, true, &mut self.pending.sampling) {
                    Ok(()) => Ok(()),
                    Err(error) => self.reject(chat_rejection(400, &error.message, &error.code)),
                }
            }
            HostField::ResponsesOptions | HostField::MessagesOptions => {
                let compatibility =
                    self.environment.compatibility.as_ref().ok_or(Failure::Internal)?;
                let body = found.ok_or(Failure::Internal)?;
                let api = if field == HostField::ResponsesOptions {
                    ChatApi::Responses
                } else {
                    ChatApi::Messages
                };
                let (max_tokens, sampling) = match compatibility(api, body, thinking(argument)) {
                    Ok(options) => options,
                    Err(response) => return self.reject(response),
                };
                self.pending.max_tokens = Some(max_tokens);
                self.pending.sampling = sampling;
                if api == ChatApi::Responses
                    && let Err(error) = parse_responses_logprobs(body, &mut self.pending.sampling)
                {
                    return self.reject(chat_rejection(
                        400,
                        up_to_nul(&error.message),
                        &error.code,
                    ));
                }
                Ok(())
            }
        }
    }

    fn emit(&mut self, op: Op, index: u32, integer: i64, text: &[u8]) -> Outcome<()> {
        let text = || String::from_utf8_lossy(text).into_owned();
        let on = integer != 0;
        let optional_flag = (integer >= 0).then_some(on);
        let chat = &mut self.pending.chat;
        match op {
            Op::Model => self.pending.model = Some(text()),
            Op::MaxTokens => self.pending.max_tokens = Some(integer as usize),
            Op::Stream => self.pending.stream = on,
            Op::IncludeUsage => self.pending.include_usage = on,
            Op::CachePrompt => chat.cache_prompt = on,
            Op::CachePersist => chat.cache_persist = on,
            Op::CacheCapture => chat.cache_capture = on,
            Op::ReturnProgress => chat.return_progress = on,
            Op::AddVisionId => chat.add_vision_id = on,
            Op::ReasoningEnabled => chat.reasoning.enabled = optional_flag,
            Op::ReasoningEffort => {
                chat.reasoning.effort =
                    if integer < 0 { None } else { Some(effort_from(integer)?) };
            }
            Op::PreserveThinking => chat.reasoning.preserve_thinking = optional_flag,
            Op::BudgetTokens => {
                chat.reasoning.budget_tokens = (integer >= 0).then_some(integer as usize);
            }
            Op::ToolChoice => chat.tool_choice = tool_choice_from(integer)?,
            Op::ForcedToolName => chat.forced_tool_name = text(),
            Op::ParallelToolCalls => chat.parallel_tool_calls = on,
            Op::ConstrainedTools => chat.constrained_tools = on,
            Op::NamespaceKey => self.namespace_key = text(),
            Op::NamespaceValue => {
                chat.tool_namespaces.insert(self.namespace_key.clone(), text());
            }
            Op::Tool => chat.tools.push(ChatTool { name: text(), ..ChatTool::default() }),
            Op::ToolDescription => self.tool()?.description = text(),
            Op::ToolParameters => self.tool()?.parameters_json = text(),
            Op::ToolDefinition => self.tool()?.definition_json = text(),
            Op::SelectTool => {
                let tool = chat.tools.get(index as usize).cloned().ok_or(Failure::Internal)?;
                chat.tools = vec![tool];
            }
            Op::Message => chat
                .messages
                .push(ChatMessage { role: role_from(integer)?, ..ChatMessage::default() }),
            Op::Content => self.message()?.content = text(),
            Op::Name => self.message()?.name = text(),
            Op::Thought => self.message()?.thought = text(),
            Op::ToolCallId => self.message()?.tool_call_id = text(),
            Op::Image | Op::ImageLow => {
                let bytes = self.images.get(index as usize).cloned().ok_or(Failure::Internal)?;
                let detail = if op == Op::ImageLow { ImageDetail::Low } else { ImageDetail::Auto };
                self.message()?.images.push(ImagePart { offset: integer as usize, bytes, detail });
            }
            Op::Call => {
                self.message()?.tool_calls.push(ToolCall { id: text(), ..ToolCall::default() })
            }
            Op::CallName => self.call()?.name = text(),
            Op::Argument => self.call()?.arguments.push(ToolArgument {
                name: text(),
                value: String::new(),
                is_string: false,
            }),
            Op::ArgumentValue => {
                let argument = self.call()?.arguments.last_mut().ok_or(Failure::Internal)?;
                argument.value = text();
                argument.is_string = on;
            }
            Op::Part => self
                .message()?
                .parts
                .push(MessagePart { thought: index != 0, end: integer as usize }),
            // The scale travels as its float32 bits.
            Op::Lora => chat
                .lora
                .push(TextLoraScale { id: index as usize, scale: f32::from_bits(integer as u32) }),
        }
        Ok(())
    }
}

/// Why a decode ended without a client rejection: a decoder or caller bug,
/// which the endpoint answers as an internal error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeFailed;

impl std::fmt::Display for DecodeFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("chat decoder failed")
    }
}

impl std::error::Error for DecodeFailed {}

/// The outcome of a decode: the decoded body, a client rejection, or a
/// decoder failure.
pub enum Decoded<T> {
    Accepted(T),
    Rejected(HttpResponse),
}

fn api_of(api: ChatApi) -> Api {
    match api {
        ChatApi::Chat => Api::Chat,
        ChatApi::Responses => Api::Responses,
        ChatApi::Messages => Api::Messages,
    }
}

/// `DecodeChatRequest`: `body` as `api` reads it (ParseRequest,
/// ReadOpenAiResponseChat or ReadAnthropicChat). Running out of memory is a
/// 400 rejection whose message is std::bad_alloc's, as the C++ decoders
/// answered.
pub fn decode_chat_request(
    api: ChatApi,
    body: &[u8],
    environment: &ChatDecodeEnvironment<'_>,
) -> Result<Decoded<DecodedChatRequest>, DecodeFailed> {
    let mut budget = ImageReadBudget {
        accepts_images: environment.accepts_images,
        remaining_bytes: environment.image_budget_bytes,
        ..ImageReadBudget::default()
    };
    let mut decoder = Decoder::new(environment, &mut budget);
    let defaults = Defaults {
        model_id: environment.model_id.clone(),
        reasoning: reasoning_defaults(&environment.reasoning_defaults),
        tool_names: Vec::new(),
        tool_choice: gufo_chat_request::ToolChoice::Auto,
        lora_count: environment.lora_count,
    };
    if !decoder.run(api_of(api), body, &defaults).map_err(|_| DecodeFailed)? {
        return decoder.rejection.map(Decoded::Rejected).ok_or(DecodeFailed);
    }
    Ok(Decoded::Accepted(decoder.pending))
}

/// `DecodeFragment`: a fragment of the request `chat` holds.
fn decode_fragment(
    api: Api,
    body: &Value,
    chat: &mut ChatRequest,
) -> Result<Option<HttpResponse>, DecodeFailed> {
    let environment = fragment_environment();
    let mut budget = ImageReadBudget::default();
    let mut decoder = Decoder::new(&environment, &mut budget);
    decoder.pending.chat = chat.clone();
    let defaults = Defaults {
        model_id: String::new(),
        reasoning: reasoning_defaults(&chat.reasoning),
        tool_names: chat.tools.iter().map(|tool| tool.name.as_bytes().to_vec()).collect(),
        tool_choice: tool_choice_default(chat.tool_choice),
        lora_count: 0,
    };
    let text = body.dump_with(Numbers::AsParsed).map_err(|_| DecodeFailed)?;
    if !decoder.run(api, text.as_bytes(), &defaults).map_err(|_| DecodeFailed)? {
        return decoder.rejection.map(Some).ok_or(DecodeFailed);
    }
    *chat = decoder.pending.chat;
    Ok(None)
}

/// `DecodeLora`: a `lora` array of adapter IDs and scales (the body of
/// `POST /lora-adapters`, or a completion's `lora` member) checked against
/// `count` registered adapters: the entries, or the rejection.
pub fn decode_lora(
    body: &[u8],
    count: usize,
) -> Result<Result<Vec<TextLoraScale>, HttpResponse>, DecodeFailed> {
    let environment = fragment_environment();
    let mut budget = ImageReadBudget::default();
    let mut decoder = Decoder::new(&environment, &mut budget);
    let defaults = Defaults {
        reasoning: reasoning_defaults(&ReasoningOptions::default()),
        lora_count: count,
        ..Defaults::default()
    };
    if !decoder.run(Api::Lora, body, &defaults).map_err(|_| DecodeFailed)? {
        return decoder.rejection.map(Err).ok_or(DecodeFailed);
    }
    Ok(Ok(decoder.pending.chat.lora))
}

/// The `lora` member of a completion `body`, as [`decode_lora`] reads it;
/// no entries when it is absent or null.
pub fn decode_lora_member(
    body: &Value,
    count: usize,
) -> Result<Result<Vec<TextLoraScale>, HttpResponse>, DecodeFailed> {
    match body.find("lora") {
        None | Some(Value::Null) => Ok(Ok(Vec::new())),
        Some(value) => decode_lora(
            value.dump_with(Numbers::AsParsed).map_err(|_| DecodeFailed)?.as_bytes(),
            count,
        ),
    }
}

/// `DecodeResponseControls`: the Responses controls of `body` applied to
/// `chat`, which keeps its value on a rejection.
pub fn decode_response_controls(
    body: &Value,
    chat: &mut ChatRequest,
) -> Result<Option<HttpResponse>, DecodeFailed> {
    decode_fragment(Api::ResponseControls, body, chat)
}

/// `DecodeAnthropicToolControls`: the Messages tools of `body` applied to
/// `chat`.
pub fn decode_anthropic_tool_controls(
    body: &Value,
    chat: &mut ChatRequest,
) -> Result<Option<HttpResponse>, DecodeFailed> {
    decode_fragment(Api::AnthropicTools, body, chat)
}

/// `DecodeResponseItem`: one Responses item as a new message, or the
/// rejection's message.
pub fn decode_response_item(
    item: &Value,
    budget: &mut ImageReadBudget,
) -> Result<Result<ChatMessage, String>, DecodeFailed> {
    let environment = fragment_environment();
    let mut decoder = Decoder::new(&environment, budget);
    let defaults = Defaults {
        model_id: String::new(),
        reasoning: reasoning_defaults(&ReasoningOptions::default()),
        tool_names: Vec::new(),
        tool_choice: gufo_chat_request::ToolChoice::Auto,
        lora_count: 0,
    };
    let text = item.dump_with(Numbers::AsParsed).map_err(|_| DecodeFailed)?;
    if !decoder.run(Api::ResponseItem, text.as_bytes(), &defaults).map_err(|_| DecodeFailed)? {
        return Ok(Err(decoder.rejection_message));
    }
    let mut messages = decoder.pending.chat.messages;
    if messages.len() != 1 {
        return Err(DecodeFailed);
    }
    Ok(Ok(messages.remove(0)))
}

// ---- rusty-gufo's request options over the decoder ----

/// The decoder's message for a Responses `reasoning.effort` it does not
/// know, which llama.cpp's semantics also give "off".
const LLAMA_EFFORT: &str =
    "reasoning_effort must be none, minimal, low, medium, high, xhigh, or max";

/// The member `key` of an object, for rewriting.
fn member_mut<'v>(value: &'v mut Value, key: &str) -> Option<&'v mut Value> {
    match value {
        Value::Object(members) => {
            members.iter_mut().find(|(name, _)| name == key).map(|(_, value)| value)
        }
        _ => None,
    }
}

/// The text of a Responses `reasoning` input item as llama.cpp reads it: its
/// `reasoning_text` content parts, else its `summary_text` parts; `None` when
/// a present part list is malformed.
fn llama_reasoning_text(item: &Value) -> Option<String> {
    for (field, kind) in [("content", "reasoning_text"), ("summary", "summary_text")] {
        let Some(parts) = item.find(field).filter(|parts| !parts.is_null()) else {
            continue;
        };
        let Value::Array(parts) = parts else {
            return None;
        };
        let mut text = String::new();
        for part in parts {
            match part.find("text") {
                Some(Value::String(piece)) if part.member_str("type", kind) == kind => {
                    text.push_str(piece);
                }
                _ => return None,
            }
        }
        if !text.is_empty() {
            return Some(text);
        }
    }
    Some(String::new())
}

/// A `reasoning` input item whose thought is `text`, in the one shape the
/// decoder reads (a `summary` of one `summary_text` part).
fn summary_item(text: String) -> Value {
    Value::object().with("type", "reasoning").with(
        "summary",
        Value::from(vec![Value::object().with("type", "summary_text").with("text", text)]),
    )
}

/// Rewrites the Responses `input` items for the decoder: under llama.cpp
/// semantics an item without readable text is dropped and the others read
/// as llama.cpp reads them; under Gufo's, a target that writes `content`
/// also reads it back.
fn adapt_reasoning_items(body: &mut Value, llama: bool, content: bool) {
    let Some(Value::Array(items)) = member_mut(body, "input") else {
        return;
    };
    let mut kept = Vec::with_capacity(items.len());
    for item in std::mem::take(items) {
        if !(item.is_object() && item.member_str("type", "") == "reasoning") {
            kept.push(item);
            continue;
        }
        if llama {
            match llama_reasoning_text(&item) {
                // llama.cpp ignores an item without readable text.
                Some(text) if text.is_empty() => {}
                Some(text) => kept.push(summary_item(text)),
                // A malformed part list: the decoder refuses it.
                None => kept.push(item),
            }
            continue;
        }
        // Gufo's: `content` only when the target writes it; encrypted
        // reasoning stays refused.
        let has = |field| item.find(field).is_some_and(|value| !value.is_null());
        if content && has("content") && !has("encrypted_content") {
            match llama_reasoning_text(&item) {
                Some(text) => kept.push(summary_item(text)),
                None => kept.push(item),
            }
            continue;
        }
        kept.push(item);
    }
    *items = kept;
}

/// The Responses `reasoning` object under llama.cpp semantics: `effort`
/// "off" is refused as an unknown effort, `summary` must then be auto,
/// concise or detailed, and other members pass (they are dropped before the
/// decoder, which refuses them). An effort the decoder refuses is left for
/// it to report first, as before the summary.
fn adapt_llama_reasoning(body: &mut Value) -> Result<(), String> {
    let Some(reasoning) = member_mut(body, "reasoning").filter(|r| r.is_object()) else {
        return Ok(());
    };
    if let Value::Object(members) = reasoning {
        members.retain(|(key, _)| matches!(key.as_str(), "effort" | "summary"));
    }
    match reasoning.find("effort") {
        Some(Value::String(effort)) if effort == "off" => return Err(LLAMA_EFFORT.into()),
        Some(Value::String(effort))
            if !matches!(
                effort.as_str(),
                "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
            ) =>
        {
            return Ok(());
        }
        Some(effort) if !effort.is_null() && !effort.is_string() => return Ok(()),
        _ => {}
    }
    if let Some(summary) = reasoning.find("summary").filter(|s| !s.is_null())
        && !matches!(summary, Value::String(s) if matches!(s.as_str(), "auto" | "concise" | "detailed"))
    {
        return Err("'reasoning.summary' must be auto, concise, or detailed".into());
    }
    Ok(())
}

/// Messages `thinking` without `budget_tokens` under llama.cpp semantics:
/// llama.cpp's Anthropic conversion budgets 10000 tokens.
fn adapt_llama_thinking(body: &mut Value) {
    if let Some(thinking) = member_mut(body, "thinking").filter(|t| t.is_object())
        && thinking.find("budget_tokens").is_none()
        && let Value::Object(members) = thinking
    {
        members.push(("budget_tokens".into(), Value::from(10_000)));
    }
}

/// The body the decoder reads for rusty-gufo's request options (Gufo's
/// semantics and reasoning target pass `body` unchanged): llama.cpp's
/// thinking budget, `reasoning` members and input items, or a reasoning
/// target that writes `content`. A body that is not JSON goes to the decoder
/// as it is, which reports it.
#[allow(clippy::result_large_err)]
pub fn adapt_compatibility_body(
    api: ChatApi,
    body: &[u8],
    compat: crate::openai_chat::ApiCompat,
    target: crate::openai_chat::ResponsesReasoningTarget,
) -> Result<std::borrow::Cow<'_, [u8]>, HttpResponse> {
    use crate::openai_chat::{ApiCompat, ResponsesReasoningTarget};
    let llama = compat == ApiCompat::LlamaCpp;
    let content = target != ResponsesReasoningTarget::Summary;
    let adapts = match api {
        ChatApi::Chat => false,
        ChatApi::Responses => llama || content,
        ChatApi::Messages => llama,
    };
    if !adapts {
        return Ok(std::borrow::Cow::Borrowed(body));
    }
    let Ok(mut value) = json::parse(body) else {
        return Ok(std::borrow::Cow::Borrowed(body));
    };
    if !value.is_object() {
        return Ok(std::borrow::Cow::Borrowed(body));
    }
    match api {
        ChatApi::Chat => {}
        ChatApi::Responses => {
            if llama {
                adapt_llama_reasoning(&mut value)
                    .map_err(|message| chat_rejection(400, &message, "invalid_reasoning"))?;
            }
            adapt_reasoning_items(&mut value, llama, content);
        }
        ChatApi::Messages => adapt_llama_thinking(&mut value),
    }
    let text = value
        .dump_with(Numbers::AsParsed)
        .map_err(|_| chat_rejection(400, "std::bad_alloc", "parse_error"))?;
    Ok(std::borrow::Cow::Owned(text.into_bytes()))
}
