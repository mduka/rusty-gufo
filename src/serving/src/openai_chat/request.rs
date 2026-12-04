//! Chat Completions requests (`ParseRequest`) and the Responses tool
//! controls, decoded by gufo-chat-request.

use super::*;
use crate::chat_request::{
    ChatApi, Decoded, chat_environment, decode_chat_request, decode_response_controls,
};

/// `ParseOpenAiResponseControls`, a shim over the decoder kept for its
/// callers' JSON interface: the Responses tool controls of `body` applied to
/// `chat`, which keeps its value on a rejection.
pub fn parse_openai_response_controls(
    body: &Value,
    chat: &mut ChatRequest,
) -> Result<Option<HttpResponse>> {
    decode_response_controls(body, chat)
        .map_err(|failure| Error::new(ErrorKind::Logic, failure.to_string()))
}

/// `ParseRequest`: Chat Completions bodies decode in gufo-chat-request
/// (`crate::chat_request`). Without `require_model`, a request without
/// `model` names the primary served model.
pub(super) fn parse_request(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    output: &mut ParsedChatRequest,
    require_model: bool,
) -> Result<Option<HttpResponse>> {
    let environment = chat_environment(backend);
    let decoded =
        match decode_chat_request(ChatApi::Chat, &request.body, &environment, require_model) {
            Ok(Decoded::Accepted(decoded)) => decoded,
            Ok(Decoded::Rejected(response)) => return Ok(Some(response)),
            Err(failure) => return Err(Error::new(ErrorKind::Logic, failure.to_string())),
        };
    output.chat = decoded.chat;
    output.chat.client_id = request.client_id.clone();
    output.model = decoded.model.unwrap_or_default();
    if let Some(max_tokens) = decoded.max_tokens {
        output.max_tokens = max_tokens;
    }
    output.sampling = decoded.sampling;
    output.stream = decoded.stream;
    output.include_usage = decoded.include_usage;
    Ok(None)
}
