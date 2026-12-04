//! The `/v1/messages` output (`AnthropicOutput`): Anthropic content blocks
//! from gufo-chat-response's encoder, buffered or as `message_start`,
//! `content_block_start`/`_delta`/`_stop` and `message_delta`/`_stop`.

use gufo_chat_response::AnthropicOutput as Encoder;

use super::*;

pub(super) struct AnthropicOutput {
    encoder: Encoder,
    /// Every write so far reached the client.
    connected: bool,
}

impl AnthropicOutput {
    pub(super) fn new(model: &str, streaming: bool) -> Self {
        Self {
            encoder: Encoder::new(random_id("msg_", 20), model.to_owned(), streaming),
            connected: true,
        }
    }

    fn sent(&mut self, connected: bool) -> bool {
        self.connected = connected;
        connected
    }
}

impl CompatibilityOutput for AnthropicOutput {
    fn begin(&mut self, write: &mut Write<'_>) -> bool {
        let sent = self.encoder.begin(write);
        self.sent(sent)
    }

    /// Messages has no progress event.
    fn progress(&mut self, _: &PromptProgress, _: &mut Write<'_>) -> bool {
        self.connected
    }

    fn append(
        &mut self,
        text: &str,
        reasoning: bool,
        _: Option<Value>,
        write: &mut Write<'_>,
    ) -> bool {
        let sent = self.encoder.append(text, reasoning, write);
        self.sent(sent)
    }

    /// Complete arguments become the block's input object, as the JSON
    /// parser reads them; malformed ones fail the response.
    fn tool(&mut self, call: &ToolDelta<'_>, write: &mut Write<'_>) -> Result<bool> {
        if self.encoder.tool(call, write) {
            return Ok(true);
        }
        match self.encoder.take_invalid_arguments() {
            Some(invalid) => Err(Error::runtime(invalid)),
            None => Ok(self.sent(false)),
        }
    }

    fn complete(&mut self, result: &GenerationResult, write: &mut Write<'_>) -> String {
        let (body, sent) = self.encoder.complete(
            finish_reason(result.finish_reason),
            &result.stop_sequence,
            &metrics(result),
            write,
        );
        self.sent(sent);
        body
    }

    fn fail(&mut self, message: &str, write: &mut Write<'_>) -> bool {
        let sent = self.encoder.fail(message, write);
        self.sent(sent)
    }
}
