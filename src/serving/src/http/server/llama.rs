//! The llama.cpp routes (`/completion`, `/tokenize`, `/detokenize`,
//! `/props`, `/slots`, `/metrics`, `/lora-adapters`) and the model list.

use super::*;
use gufo_core::text::lora::TextAdapterKind;

use crate::chat_request::{decode_lora, decode_lora_member};

pub(super) fn llama_completion(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let body = try_response!(parse_body(request));
        let (max_tokens, sampling) = try_response!(read_compatibility_options(
            &body,
            backend,
            "n_predict",
            backend.reasoning_defaults().enabled,
            CompatibilityAllowances { stop_field: "stop", ..CompatibilityAllowances::default() },
        ));
        let prompt = match body.find("prompt") {
            Some(Value::String(prompt)) if !prompt.is_empty() => prompt,
            _ => {
                return Ok(invalid_compatibility_request("'prompt' must be a nonempty string"));
            }
        };
        let stop_sequences =
            match parse_stop_sequences(body.find("stop"), StopSequenceFormat::OpenAi) {
                Ok(sequences) => sequences,
                Err(message) => return Ok(invalid_compatibility_request(&message)),
            };
        let cache_prompt = try_response!(read_cache_prompt(&body));
        let cache_persist = try_response!(read_cache_persist(&body));
        let cache_capture = try_response!(read_cache_capture(&body));
        let lora = match decode_lora_member(&body, backend.lora_count())
            .map_err(|failure| Error::new(TextErrorKind::Logic, failure.to_string()))?
        {
            Ok(lora) => lora,
            Err(rejection) => return Ok(rejection),
        };
        // A selection takes the scheduled request, as Gufo's route does.
        let result = if lora.is_empty() {
            backend.complete(
                prompt,
                max_tokens,
                &sampling,
                request.is_cancelled.as_ref(),
                None,
                &request.client_id,
                &stop_sequences,
                cache_prompt,
                cache_persist,
                cache_capture,
            )?
        } else {
            crate::backend::start_complete(
                backend,
                prompt,
                max_tokens,
                &sampling,
                request.is_cancelled.clone(),
                false,
                false,
                &request.client_id,
                &stop_sequences,
                false,
                cache_prompt,
                cache_persist,
                cache_capture,
                &lora,
            )?
            .wait(None)?
        };
        let limited = result.finish_reason == FinishReason::Length;
        let matched = result.finish_reason == FinishReason::StopSequence;
        let response = Value::object()
            .with("content", text_of(&result))
            .with("stop", true)
            .with("stopped_eos", !limited && !result.cancelled && !matched)
            .with("stopped_length", limited)
            .with("stopped_word", matched)
            .with("stopped_limit", limited)
            .with("stopping_word", result.stop_sequence.as_str())
            .with("tokens_predicted", result.completion_tokens)
            .with("tokens_evaluated", result.prompt_tokens)
            .with("tokens_cached", result.cached_prompt_tokens)
            .with("timings", generation_timings(&result))
            .with("usage", usage_json(&result))
            .with("cache_persist", cache_persist);
        Ok(with_timing(ok(&response), &result))
    })())
}

/// `GET /lora-adapters`: the registered text adapters with their default
/// scales, a control vector with its steering mode (Gufo #1536, #1978).
pub(super) fn lora_adapters(
    _request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let list = backend
        .lora_adapters()
        .into_iter()
        .map(|entry| {
            let item = Value::object()
                .with("id", entry.id)
                .with("path", entry.path.as_str())
                .with("scale", f64::from(entry.scale))
                .with("task_name", entry.task_name.as_str())
                .with("prompt_prefix", entry.prompt_prefix.as_str());
            match entry.kind {
                TextAdapterKind::Lora => item,
                TextAdapterKind::SteeringAblation => item.with("steering", "ablation"),
                TextAdapterKind::SteeringAddition => item.with("steering", "addition"),
            }
        })
        .collect::<Vec<_>>();
    Ok(ok(&Value::from(list)))
}

/// `POST /lora-adapters`: new default scales for the registered text
/// adapters; those the body leaves out default to zero.
pub(super) fn replace_lora_adapters(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let lora = match decode_lora(&request.body, backend.lora_count()) {
        Ok(Ok(lora)) => lora,
        Ok(Err(rejection)) => return Ok(rejection),
        Err(failure) => return Err(Error::new(TextErrorKind::Logic, failure.to_string())),
    };
    if let Err(error) = backend.replace_lora(&lora) {
        if error.kind() == TextErrorKind::InvalidArgument {
            return Ok(invalid_compatibility_request(error.message()));
        }
        return Err(error);
    }
    Ok(ok(&Value::object().with("success", true)))
}

/// A token's bytes as llama-server's `with_pieces` spells them: a string
/// when they are valid UTF-8, else an array of byte values.
fn piece_json(piece: &[u8]) -> Value {
    match std::str::from_utf8(piece) {
        Ok(text) => Value::from(text),
        Err(_) => {
            Value::from(piece.iter().map(|&byte| Value::from(u32::from(byte))).collect::<Vec<_>>())
        }
    }
}

/// llama-server's `/tokenize`: raw text, control-token spellings parsed and
/// nothing prepended, as `/completion` tokenizes a prompt. The options that
/// would change that are refused rather than ignored; `with_pieces` adds each
/// token's text.
pub(super) fn llama_tokenize(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let body = try_response!(parse_body(request));
        let Some(Value::String(content)) = body.find("content") else {
            return Ok(invalid_compatibility_request("'content' must be a string"));
        };
        let mut with_pieces = false;
        for (field, supported) in
            [("add_special", Some(false)), ("parse_special", Some(true)), ("with_pieces", None)]
        {
            let Some(value) = body.find(field).filter(|value| !value.is_null()) else {
                continue;
            };
            let Value::Bool(value) = *value else {
                return Ok(invalid_compatibility_request(&format!("'{field}' must be a boolean")));
            };
            match supported {
                Some(supported) if value != supported => {
                    return Ok(invalid_compatibility_request(&format!(
                        "'{field}' is supported only as {supported}"
                    )));
                }
                Some(_) => {}
                None => with_pieces = value,
            }
        }
        let Some(tokens) = backend.tokenize(content)? else {
            return not_implemented(request, backend);
        };
        let tokens: Vec<Value> = if with_pieces {
            let Some(pieces) = backend.token_pieces(&tokens)? else {
                return not_implemented(request, backend);
            };
            tokens
                .iter()
                .zip(&pieces)
                .map(|(&token, piece)| {
                    Value::object().with("id", token).with("piece", piece_json(piece))
                })
                .collect()
        } else {
            tokens.into_iter().map(Value::from).collect()
        };
        Ok(ok(&Value::object().with("tokens", tokens)))
    })())
}

/// llama-server's `/detokenize`: the text of `tokens`, each token's bytes
/// with special tokens spelled out; bytes that are not UTF-8 become U+FFFD.
pub(super) fn llama_detokenize(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let body = try_response!(parse_body(request));
        let mut tokens = Vec::new();
        if let Some(values) = body.find("tokens") {
            let Value::Array(values) = values else {
                return Ok(invalid_compatibility_request("'tokens' must be an array of token IDs"));
            };
            for value in values {
                let id = value.as_double(-1.0);
                if !value.is_number() || id < 0.0 || id.floor() != id || id > f64::from(u32::MAX) {
                    return Ok(invalid_compatibility_request(
                        "'tokens' must be an array of token IDs",
                    ));
                }
                tokens.push(id as Token);
            }
        }
        let Some(pieces) = backend.token_pieces(&tokens)? else {
            return not_implemented(request, backend);
        };
        let content = String::from_utf8_lossy(&pieces.concat()).into_owned();
        Ok(ok(&Value::object().with("content", content)))
    })())
}

/// llama-server props for a single-model server: what it runs, so a client
/// can record which model, build and settings answered it. `?model=` is accepted and not required, as in llama-server
/// outside router mode. Fields the backend does not report are omitted rather
/// than sent as zero.
pub(super) fn llama_props(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let requested = request.query_param("model");
    let alias = backend.model_id();
    let mut response = Value::object()
        .with("model", if requested.is_empty() { alias.clone() } else { requested })
        .with("model_alias", alias)
        .with("template", "")
        .with("model_info", Value::object());
    let path = backend.model_path();
    if !path.is_empty() {
        response = response.with("model_path", path);
    }
    let build = backend.build_info();
    if !build.is_empty() {
        response = response.with("build_info", build);
    }
    let sessions = backend.session_states().len();
    if sessions > 0 {
        response = response.with("total_slots", sessions);
    }
    // Sessions sharing their state (Gufo #715) hold prompts up to this
    // length; a longer one is refused with 507 insufficient_memory_permanent.
    if let Some(shared) = backend.shared_state() {
        response = response.with("max_prompt_tokens", shared.max_prompt_tokens);
    }
    // What a request without sampling fields gets.
    let defaults = backend.sampling_defaults();
    let sampling = defaults.resolve(backend.reasoning_defaults().enabled);
    // -1 means no default limit, as in llama-server, which reports both keys.
    let n_predict = if defaults.max_tokens > 0 { defaults.max_tokens as i64 } else { -1 };
    let params = Value::object()
        .with("temperature", f64::from(sampling.temperature))
        .with("top_k", sampling.top_k)
        .with("top_p", f64::from(sampling.top_p))
        .with("min_p", f64::from(sampling.min_p))
        .with("seed", sampling.seed)
        .with("repeat_penalty", f64::from(sampling.repeat_penalty))
        .with("repeat_last_n", sampling.repeat_last_n)
        .with("frequency_penalty", f64::from(sampling.frequency_penalty))
        .with("presence_penalty", f64::from(sampling.presence_penalty))
        .with("max_tokens", n_predict)
        .with("n_predict", n_predict);
    let mut generation = Value::object();
    let context = backend.max_context();
    if context > 0 {
        generation = generation.with("n_ctx", context);
    }
    Ok(ok(&response.with("default_generation_settings", generation.with("params", params)).with(
        "modalities",
        Value::object()
            .with("vision", backend.supports_images())
            .with("video", false)
            .with("audio", false),
    )))
}

/// llama-server slots, one per execution session. `task_id`, `state` and an
/// always-empty `prompt` remain for older clients; prompt text is not exposed.
pub(super) fn llama_slots(
    _: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let mut sessions = backend.session_states();
    if sessions.is_empty() {
        sessions.push(SessionState::default());
    }
    let context = backend.max_context();
    let model = backend.model_id();
    let slots = sessions
        .iter()
        .enumerate()
        .map(|(index, session)| {
            let task = if session.processing { session.request_id as i64 } else { -1 };
            let next_token = Value::object()
                .with("has_next_token", session.processing)
                .with("has_new_line", false)
                .with(
                    "n_remain",
                    if session.processing { session.remaining_tokens as i64 } else { -1 },
                )
                .with("n_decoded", session.generated_tokens);
            Value::object()
                .with("id", index)
                .with("n_ctx", context)
                .with("speculative", session.speculative)
                .with("is_processing", session.processing)
                .with("id_task", task)
                .with("task_id", task)
                .with("state", i64::from(session.processing))
                .with("n_prompt_tokens", session.prompt_tokens)
                .with("n_prompt_tokens_cache", session.cached_prompt_tokens)
                .with("n_prompt_tokens_processed", session.processed_prompt_tokens)
                .with("prompt_ms", session.prefill_ms)
                .with("predicted_ms", session.decode_ms)
                .with("draft_rounds", session.draft_rounds)
                .with("draft_proposed", session.draft_tokens)
                .with("draft_accepted", session.draft_accepted_tokens)
                .with("prompt", "")
                .with("next_token", Value::from(vec![next_token]))
                .with("model", model.as_str())
        })
        .collect::<Vec<_>>();
    Ok(ok(&Value::from(slots)))
}

/// Context held by in-flight requests across all sessions.
pub(super) fn kv_cache_usage_ratio(backend: &dyn TextGenerationBackend) -> f64 {
    let sessions = backend.session_states();
    let capacity = sessions.len() * backend.max_context() as usize;
    if capacity == 0 {
        return 0.0;
    }
    let used: usize =
        sessions.iter().map(|session| session.prompt_tokens + session.generated_tokens).sum();
    used as f64 / capacity as f64
}

pub(super) fn llama_metrics(
    _: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let text = render_text_metrics(
        kv_cache_usage_ratio(backend.as_ref()),
        backend.shared_state(),
        backend.prompt_admission_budget(),
    );
    Ok(prometheus_text(text))
}

pub(super) fn model_entry(id: &str, owned_by: &str) -> Value {
    Value::object()
        .with("id", id)
        .with("object", "model")
        .with("created", unix_time())
        .with("owned_by", owned_by)
}

pub(super) fn list_models(
    backend: Option<&Arc<dyn TextGenerationBackend>>,
    services: &HttpServices,
) -> HttpResponse {
    let mut data = Value::array();
    // One entry per served name of the text model.
    for (backend, id) in backend
        .into_iter()
        .flat_map(|backend| backend.model_ids().into_iter().map(move |id| (backend, id)))
    {
        let mut entry = model_entry(&id, "gufo");
        if backend.max_context() > 0 {
            entry.set("context_length", backend.max_context());
        }
        // Image input follows the loaded vision encoder, not the model name.
        let mut modalities = vec![Value::from("text")];
        if backend.supports_images() {
            modalities.push(Value::from("image"));
        }
        entry
            .set("architecture", Value::object().with("input_modalities", Value::from(modalities)));
        data.push(entry);
    }
    if let Some(video) = services.video_jobs.as_ref().filter(|v| v.ready()) {
        data.push(
            model_entry("minimax-h3", "operator-supplied-minimax").with("capability", "video"),
        );
        // The preset-selecting names, then the configured
        // `--served-model-name` aliases of the root model (Gufo #957).
        let presets = [
            "minimax-h3-exact",
            "minimax-h3-fast",
            "minimax-h3-aggressive",
            "minimax-h3-dev",
            "minimax-h3-fullres",
        ];
        for id in presets.into_iter().chain(video.model_aliases().iter().map(String::as_str)) {
            data.push(
                model_entry(id, "operator-supplied-minimax")
                    .with("root", "minimax-h3")
                    .with("capability", "video"),
            );
        }
    }
    // One entry per served ID of each other modality: the primary, then its
    // `--served-model-name` aliases.
    let mut served = |primary: &str, aliases: &[String], owned_by: &str, capability: &str| {
        for id in std::iter::once(primary).chain(aliases.iter().map(String::as_str)) {
            data.push(model_entry(id, owned_by).with("capability", capability));
        }
    };
    if let Some(tts) = services.tts.as_ref() {
        served(&tts.model_id(), tts.model_aliases(), "operator-supplied-qwen", "audio_tts");
    }
    if let Some(asr) = services.asr.as_ref() {
        served(&asr.model_id(), asr.model_aliases(), "operator-supplied-qwen", "audio_asr");
    }
    if let Some(images) = &services.images {
        served(images.model_id(), images.model_aliases(), "operator-supplied-qwen", "image");
    }
    if let Some(embeddings) = services.embeddings.as_ref().filter(|e| e.ready()) {
        served(
            &embeddings.model_id(),
            embeddings.model_aliases(),
            "operator-supplied-gemma",
            "embedding",
        );
    }
    if let Some(rerank) = services.rerank.as_ref().filter(|r| r.ready()) {
        served(&rerank.model_id(), rerank.model_aliases(), "gufo", "rerank");
    }
    ok(&Value::object().with("object", "list").with("data", data))
}
