//! Chat Completions, Responses and Messages request bodies decoded into the
//! request the server builds: Gufo 0.39.0's `src/protocol/chat_request`,
//! whose decoders (`anthropic.rs`, `chat.rs`, `content.rs`, `draft.rs`,
//! `error.rs`, `fields.rs`, `message.rs`, `reasoning.rs`, `responses.rs`,
//! `tool_choice.rs`, `tools.rs`) are taken verbatim with the checks, check
//! order, error messages and image reads of the C++ decoders they replaced,
//! without the C ABI: the server implements [`Host`] in Rust (the helpers the
//! completions endpoints share and the request the events build), where Gufo
//! passes C callbacks. The ABI tests (`caller_errors_are_internal`,
//! `tests/no_memory.rs` with its failing global allocator) stay with the C
//! ABI.

#![forbid(unsafe_code)]

mod anthropic;
mod chat;
mod content;
mod draft;
mod error;
mod fields;
mod host;
mod message;
mod reasoning;
mod responses;
mod tool_choice;
mod tools;

use draft::{Draft, Tools};
pub use draft::{Reasoning, ToolChoice};
pub use error::{Failure, Outcome, Rejection};
pub use host::{
    EFFORT_HIGH, EFFORT_LOW, EFFORT_MAX, EFFORT_MEDIUM, EFFORT_MINIMAL, EFFORT_XHIGH, Host,
    HostField, Op, ROLE_ASSISTANT, ROLE_DEVELOPER, ROLE_SYSTEM, ROLE_TOOL, ROLE_USER,
    TOOL_CHOICE_AUTO, TOOL_CHOICE_NONE, TOOL_CHOICE_REQUIRED,
};

/// The decode's view of `GufoChatDefaults`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Defaults {
    pub model_id: String,
    pub reasoning: Reasoning,
    pub tool_names: Vec<Vec<u8>>,
    pub tool_choice: ToolChoice,
    pub lora_count: usize,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            reasoning: Reasoning::default(),
            tool_names: Vec::new(),
            tool_choice: ToolChoice::Auto,
            lora_count: 0,
        }
    }
}

/// Owned copies of the request's tool names.
fn copy_names(names: &[impl AsRef<[u8]>]) -> Result<Vec<Vec<u8>>, Failure> {
    let mut out = Vec::new();
    out.try_reserve_exact(names.len())?;
    for name in names {
        let name = name.as_ref();
        let mut owned = Vec::new();
        owned.try_reserve_exact(name.len())?;
        owned.extend_from_slice(name);
        out.push(owned);
    }
    Ok(out)
}

/// Which body a decode reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    Chat,
    Responses,
    Messages,
    ResponseControls,
    ResponseItem,
    AnthropicTools,
    Lora,
}

/// Decodes `body` as `api` reads it; the draft is complete only on success.
pub fn decode(
    api: Api,
    body: &[u8],
    defaults: &Defaults,
    host: &mut impl Host,
) -> Result<Draft, Failure> {
    let fragment = || -> Result<Draft, Failure> {
        Ok(Draft::new(
            defaults.reasoning,
            Tools::new(copy_names(&defaults.tool_names)?, defaults.tool_choice),
        ))
    };
    match api {
        Api::Chat => chat::decode(body, defaults, host),
        Api::Responses => responses::decode(body, defaults, host),
        Api::Messages => anthropic::decode(body, defaults, host),
        Api::ResponseControls => {
            let mut draft = fragment()?;
            responses::decode_controls(body, &mut draft, host).map(|()| draft)
        }
        Api::ResponseItem => {
            let mut draft = fragment()?;
            responses::decode_item(body, &mut draft, host).map(|()| draft)
        }
        Api::Lora => {
            let mut draft = fragment()?;
            draft.read_lora(&chat::parse_body(body)?, defaults.lora_count)?;
            Ok(draft)
        }
        Api::AnthropicTools => {
            let mut draft = fragment()?;
            anthropic::decode_tools(body, &mut draft, host).map(|()| draft)
        }
    }
}

/// How a decode ended when it did not accept the request (`GufoChatDecode`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// A client error, as `Error(status, ..., message, code)` spells it.
    Rejected(Rejection),
    /// A host helper rejected the request and kept its own response.
    HostRejected,
    NoMemory,
    /// A host callback stopped the decode; the host recorded why.
    Stopped,
    /// A caller or decoder bug.
    Internal,
}

/// `run`: decodes `body` as `api` reads it and emits the request to `host`,
/// or says why not.
pub fn decode_request(
    api: Api,
    body: &[u8],
    defaults: &Defaults,
    host: &mut impl Host,
) -> Result<(), Refusal> {
    match decode(api, body, defaults, host).and_then(|draft| draft.emit(host)) {
        Ok(()) => Ok(()),
        Err(Failure::Rejected(rejection)) => Err(Refusal::Rejected(rejection)),
        Err(Failure::HostRejected) => Err(Refusal::HostRejected),
        // Every caller names its rejection; an unnamed one is a bug.
        Err(Failure::Invalid(_)) | Err(Failure::Internal) => Err(Refusal::Internal),
        Err(Failure::NoMemory) => Err(Refusal::NoMemory),
        Err(Failure::Stopped) => Err(Refusal::Stopped),
    }
}

#[cfg(test)]
mod tests;
