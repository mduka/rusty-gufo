//! The `/v1/responses` output (`ResponsesOutput`): gufo-chat-response's
//! encoder with rusty-gufo's additions, the raw reasoning where
//! `--responses-reasoning-target` puts it, `completed_at` on a completed
//! response, and reasoning trimmed as Chat reports it.

use gufo_chat_response::format::{dump_json, named_sse_frame, num_i64, parse_json, set_member};
use gufo_chat_response::{ResponsesConfig, ResponsesOutput as Encoder};
use gufo_json::{Object, Value as Json};

use super::*;

/// The lifecycle events, whose `response` lists the output items.
const LIFECYCLE: [&str; 5] = [
    "response.created",
    "response.in_progress",
    "response.completed",
    "response.incomplete",
    "response.failed",
];

pub(super) struct ResponsesOutput {
    encoder: Encoder,
    target: ResponsesReasoningTarget,
    /// The open text item and whether it is reasoning, which decides when a
    /// new item ID is due and how reasoning is trimmed.
    item_open: bool,
    item_reasoning: bool,
    /// Reasoning whitespace not yet followed by text: the reasoning comes
    /// trimmed, as in the parsed chat reasoning.
    held: String,
}

impl ResponsesOutput {
    pub(super) fn new(
        model: &str,
        chat: &ChatRequest,
        top_logprobs: Option<u32>,
        streaming: bool,
        target: ResponsesReasoningTarget,
    ) -> Self {
        let tool_choice = if chat.tools.is_empty() || chat.tool_choice == ToolChoice::None {
            "none"
        } else if chat.tool_choice == ToolChoice::Required {
            "required"
        } else {
            "auto"
        };
        let config = ResponsesConfig {
            id: random_id("resp_", 20),
            created_at: now(),
            model: model.to_owned(),
            parallel_tool_calls: !chat.tools.is_empty() && chat.parallel_tool_calls,
            tool_choice: tool_choice.to_owned(),
            forced_tool_name: chat.forced_tool_name.clone(),
            tool_definitions_json: chat
                .tools
                .iter()
                .map(|tool| tool.definition_json.clone())
                .collect(),
            namespaces: chat.tool_namespaces.clone(),
            cache_persist: chat.cache_persist,
            top_logprobs,
        };
        Self {
            encoder: Encoder::new(config, streaming),
            target,
            item_open: false,
            item_reasoning: false,
            held: String::new(),
        }
    }
}

impl CompatibilityOutput for ResponsesOutput {
    fn begin(&mut self, write: &mut Write<'_>) -> bool {
        let target = self.target;
        self.encoder.begin(&mut |frame| reshaped(frame, target, None, write))
    }

    fn progress(&mut self, progress: &PromptProgress, write: &mut Write<'_>) -> bool {
        let target = self.target;
        let progress = prompt_progress_json(progress).dump().unwrap_or_default();
        self.encoder.progress(&progress, &mut |frame| reshaped(frame, target, None, write))
    }

    fn append(
        &mut self,
        text: &str,
        reasoning: bool,
        logprobs: Option<Value>,
        write: &mut Write<'_>,
    ) -> bool {
        let joined;
        let mut text = text;
        if reasoning {
            let continuing = self.item_open && self.item_reasoning;
            if !continuing {
                text = text.trim_start_matches(is_space);
            }
            let body = text.trim_end_matches(is_space).len();
            if body == 0 {
                if continuing {
                    self.held.push_str(text);
                }
                return true;
            }
            joined = std::mem::take(&mut self.held) + &text[..body];
            self.held.push_str(&text[body..]);
            text = &joined;
        }
        if text.is_empty() {
            return true;
        }
        let mut item_id = String::new();
        if !self.item_open || self.item_reasoning != reasoning {
            if !reasoning {
                self.held.clear();
            }
            item_id = random_id(if reasoning { "rs_" } else { "msg_" }, 20);
            self.item_open = true;
            self.item_reasoning = reasoning;
        }
        let (mut logprobs_json, mut stream_logprobs_json) = (String::new(), "[]".to_owned());
        if let Some(logprobs) = logprobs.filter(|logprobs| !reasoning && !logprobs.is_empty()) {
            logprobs_json = logprobs.dump().unwrap_or_default();
            stream_logprobs_json = responses_stream_logprobs(&logprobs).dump().unwrap_or_default();
        }
        let target = self.target;
        self.encoder.append(
            text,
            reasoning,
            &item_id,
            &logprobs_json,
            &stream_logprobs_json,
            &mut |frame| reshaped(frame, target, None, write),
        )
    }

    fn tool(&mut self, call: &ToolDelta<'_>, write: &mut Write<'_>) -> Result<bool> {
        let mut fc_id = String::new();
        if call.begin {
            // Reasoning that resumes after the call (a quoted example taken
            // for one) keeps its separator.
            self.item_open = false;
            fc_id = random_id("fc_", 20);
        }
        let target = self.target;
        Ok(self.encoder.tool(call, &fc_id, &mut |frame| reshaped(frame, target, None, write)))
    }

    fn complete(&mut self, result: &GenerationResult, write: &mut Write<'_>) -> String {
        let target = self.target;
        let completed_at = Some(now());
        let (body, _) = self.encoder.complete(
            finish_reason(result.finish_reason),
            &metrics(result),
            &mut |frame| reshaped(frame, target, completed_at, write),
        );
        match parse_json(&body) {
            Some(Json::Object(mut response)) => {
                let completed = response.get("status").and_then(Json::as_str) == Some("completed");
                reshape_response(&mut response, target, completed_at.filter(|_| completed));
                dump_json(&Json::Object(response))
            }
            _ => body,
        }
    }

    fn fail(&mut self, message: &str, write: &mut Write<'_>) -> bool {
        let target = self.target;
        self.encoder.fail(message, &mut |frame| reshaped(frame, target, None, write))
    }
}

fn now() -> i64 {
    i64::try_from(unix_time()).unwrap_or(i64::MAX)
}

/// Writes one SSE frame of the encoder with the reasoning where `target`
/// puts it and, on `response.completed`, `completed_at`.
fn reshaped(
    frame: &str,
    target: ResponsesReasoningTarget,
    completed_at: Option<i64>,
    write: &mut Write<'_>,
) -> bool {
    match reshape_frame(frame, target, completed_at) {
        Some(frame) => write(&frame),
        None => write(frame),
    }
}

/// The frame rewritten, or `None` when it stays as the encoder wrote it.
fn reshape_frame(
    frame: &str,
    target: ResponsesReasoningTarget,
    completed_at: Option<i64>,
) -> Option<String> {
    let (head, data) = frame.split_once("\ndata: ")?;
    let kind = head.strip_prefix("event: ")?;
    let moved = target != ResponsesReasoningTarget::Summary
        && (kind.starts_with("response.reasoning_summary_")
            || kind.starts_with("response.output_item.")
            || LIFECYCLE.contains(&kind));
    if !moved && kind != "response.completed" {
        return None;
    }
    let Some(Json::Object(mut event)) = parse_json(data.strip_suffix("\n\n")?) else {
        return None;
    };
    if let Some(Json::Object(response)) = event.get_mut("response") {
        let completed = completed_at.filter(|_| kind == "response.completed");
        reshape_response(response, target, completed);
    }
    if let Some(item) = event.get_mut("item") {
        reshape_item(item, target);
    }
    let mut kind = kind.to_owned();
    if target != ResponsesReasoningTarget::Summary {
        let renamed = match kind.as_str() {
            "response.reasoning_summary_part.added" => {
                Some("response.content_part.added".to_owned())
            }
            "response.reasoning_summary_part.done" => Some("response.content_part.done".to_owned()),
            "response.reasoning_summary_text.delta" => Some(target.text_event("delta")),
            "response.reasoning_summary_text.done" => Some(target.text_event("done")),
            _ => None,
        };
        if let Some(renamed) = renamed {
            event = event
                .into_members()
                .into_iter()
                .map(|(key, value)| match key.as_str() {
                    "type" => (key, Json::String(renamed.clone())),
                    "summary_index" => ("content_index".to_owned(), value),
                    "part" => (key, reasoning_part(value)),
                    _ => (key, value),
                })
                .collect::<Vec<_>>()
                .into_iter()
                .fold(Object::new(), |mut object, (key, value)| {
                    let _ = object.push(key, value);
                    object
                });
            kind = renamed;
        }
    }
    Some(named_sse_frame(&kind, &Json::Object(event)))
}

/// A reasoning part as `target` reports it: `reasoning_text` instead of
/// `summary_text`.
fn reasoning_part(part: Json) -> Json {
    let Json::Object(part) = part else {
        return part;
    };
    let mut reshaped = Object::new();
    for (key, value) in part.into_members() {
        let value = if key == "type" { Json::String("reasoning_text".to_owned()) } else { value };
        let _ = reshaped.push(key, value);
    }
    Json::Object(reshaped)
}

/// The response's reasoning items where `target` puts the reasoning, and its
/// completion time once completed.
fn reshape_response(
    response: &mut Object,
    target: ResponsesReasoningTarget,
    completed_at: Option<i64>,
) {
    if let Some(Json::Array(output)) = response.get_mut("output") {
        for item in output {
            reshape_item(item, target);
        }
    }
    if let Some(completed_at) = completed_at {
        set_member(response, "completed_at", num_i64(completed_at));
    }
}

/// A reasoning item with its text in `content` as one `reasoning_text`
/// part, beside an empty summary and empty `encrypted_content`, for the
/// targets other than `summary`.
fn reshape_item(item: &mut Json, target: ResponsesReasoningTarget) {
    if target == ResponsesReasoningTarget::Summary
        || item.get("type").and_then(Json::as_str) != Some("reasoning")
    {
        return;
    }
    let Json::Object(object) = item.take() else {
        return;
    };
    let mut members = object.into_members();
    let mut field =
        |name: &str| members.iter().position(|(key, _)| key == name).map(|at| members.remove(at).1);
    let id = field("id").unwrap_or(Json::Null);
    let status = field("status").unwrap_or(Json::Null);
    let content = match field("summary") {
        Some(Json::Array(parts)) => parts.into_iter().map(reasoning_part).collect(),
        _ => Vec::new(),
    };
    let mut reshaped = Object::new();
    for (key, value) in [
        ("id", id),
        ("type", Json::String("reasoning".to_owned())),
        ("summary", Json::Array(Vec::new())),
        ("content", Json::Array(content)),
        ("encrypted_content", Json::String(String::new())),
        ("status", status),
    ] {
        let _ = reshaped.push(key.to_owned(), value);
    }
    *item = Json::Object(reshaped);
}
