//! Typed transcription results in JSON (`src/serving/api/audio_asr_result.hpp`,
//! Gufo #1869, #2124): the times, speakers, alignment, provenance and usage a
//! model reports, for HTTP `verbose_json` and `diarized_json`, the streamed
//! `transcript.text.done` event and `gufo transcribe --format json`. Text
//! modes and live callbacks do not use it.

use gufo_core::json::{Value, format_number};
use gufo_ext_asr::{
    TranscriptionDeviceProof, TranscriptionResult, TranscriptionSegment,
    TranscriptionTimestampSource, TranscriptionWord,
};

/// A bound at most this far outside the audio is clamped to it: frame or
/// chunk rounding at either end, not a wrong time
/// (`kTranscriptionBoundSlackSeconds`).
pub const TRANSCRIPTION_BOUND_SLACK_SECONDS: f64 = 1.0;

/// One timed row, a segment or a word.
struct Row<'a> {
    start: f64,
    end: f64,
    text: &'a str,
    speaker: Option<&'a str>,
}

impl<'a> From<&'a TranscriptionSegment> for Row<'a> {
    fn from(row: &'a TranscriptionSegment) -> Self {
        Self { start: row.start, end: row.end, text: &row.text, speaker: row.speaker.as_deref() }
    }
}

impl<'a> From<&'a TranscriptionWord> for Row<'a> {
    fn from(row: &'a TranscriptionWord) -> Self {
        Self { start: row.start, end: row.end, text: &row.text, speaker: row.speaker.as_deref() }
    }
}

/// The rows a JSON result reports (`TranscriptionFields`, Gufo #2124). Rows
/// are selected only after the full result is validated, so filtering cannot
/// conceal broken timestamps or change the completion status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptionFields {
    pub segments: bool,
    pub words: bool,
}

impl Default for TranscriptionFields {
    fn default() -> Self {
        Self { segments: true, words: true }
    }
}

/// `std::to_chars` of a time, with its unit.
fn seconds(value: f64) -> String {
    format!("{} s", format_number(value))
}

/// The rows as JSON, or why one cannot be reported as given. Segments are
/// numbered by position, as OpenAI `verbose_json` segments are; words are
/// not.
fn serialize<'a>(
    rows: impl ExactSizeIterator<Item = Row<'a>>,
    source: Option<TranscriptionTimestampSource>,
    kind: &str,
    text_key: &str,
    numbered: bool,
    duration: f64,
) -> Result<Value, String> {
    if rows.len() != 0 && source.is_none() {
        return Err(format!("{kind}s have no timestamp source"));
    }
    let clamp = |bound: f64| {
        if (-TRANSCRIPTION_BOUND_SLACK_SECONDS..0.0).contains(&bound) {
            0.0
        } else if bound > duration && bound <= duration + TRANSCRIPTION_BOUND_SLACK_SECONDS {
            duration
        } else {
            bound
        }
    };
    let mut output = Value::array();
    for (index, row) in rows.enumerate() {
        let reject = |reason: String| Err(format!("{kind} {index} {reason}"));
        if !row.start.is_finite() || !row.end.is_finite() {
            return reject("has a non-finite bound".into());
        }
        let start = clamp(row.start);
        let end = clamp(row.end);
        if start < 0.0 {
            return reject(format!("starts at {}, before the audio", seconds(row.start)));
        }
        if end > duration {
            return reject(format!(
                "ends at {}, after the {} of audio",
                seconds(row.end),
                seconds(duration)
            ));
        }
        if end < start {
            return reject("ends before it starts".into());
        }
        if row.speaker == Some("") {
            return reject("has an empty speaker".into());
        }
        let mut item = Value::object();
        if numbered {
            item.set("id", index);
        }
        item.set("start", start);
        item.set("end", end);
        item.set(text_key, row.text);
        if let Some(speaker) = row.speaker {
            item.set("speaker", speaker);
        }
        output.push(item);
    }
    Ok(output)
}

fn device(proof: &TranscriptionDeviceProof) -> Value {
    Value::object()
        .with("backend", proof.backend.as_str())
        .with("device_type", proof.device_type.as_str())
        .with("device_name", proof.device_name.as_str())
        .with("execution_verified", proof.execution_verified)
        .with("cpu_fallback", proof.cpu_fallback)
}

/// `AppendTranscriptionTimestamps`: adds a result's typed fields to `body`,
/// with the rows `fields` selects. A row Gufo cannot report as given (a
/// non-finite, reversed or out-of-range bound, an empty speaker, or rows
/// without a timestamp source) drops every time, never the text: `segments`
/// is empty, `words` is absent, and `incomplete` and
/// `timestamp_failure_reason` say why. Fails, leaving the body unchanged,
/// only for a result without a sample rate.
pub fn append_transcription_timestamps(
    result: &TranscriptionResult,
    body: &mut Value,
    fields: TranscriptionFields,
) -> Result<(), String> {
    if result.sample_rate == 0 {
        return Err("transcription sample rate must be positive".into());
    }
    let duration = result.audio_samples as f64 / f64::from(result.sample_rate);
    let timed = serialize(
        result.segments.iter().map(Row::from),
        result.segment_timestamp_source,
        "segment",
        "text",
        true,
        duration,
    )
    .and_then(|segments| {
        let words = serialize(
            result.words.iter().map(Row::from),
            result.word_timestamp_source,
            "word",
            "word",
            false,
            duration,
        )?;
        Ok((segments, words))
    });
    body.set("duration", duration);
    if let Some(count) = result.generated_token_count {
        body.set("generated_tokens", count);
    }
    if result.report_raw_model_text && !result.decoded.is_empty() {
        body.set("raw_model_text", result.decoded.as_str());
    }
    let invalid = match timed {
        Err(invalid) => {
            if fields.segments {
                body.set("segments", Value::array());
            }
            Some(invalid)
        }
        Ok((segments, words)) => {
            if fields.segments {
                body.set("segments", segments);
                if let (false, Some(source)) =
                    (result.segments.is_empty(), result.segment_timestamp_source)
                {
                    body.set("segment_timestamp_source", source.name());
                }
            }
            if let (true, false, Some(source)) =
                (fields.words, result.words.is_empty(), result.word_timestamp_source)
            {
                body.set("words", words);
                body.set("word_timestamp_source", source.name());
            }
            None
        }
    };
    if invalid.is_some() || result.incomplete || result.unaligned_words != 0 {
        body.set("incomplete", true);
    }
    if result.unaligned_words != 0 {
        body.set("unaligned_words", result.unaligned_words);
    }
    if let Some(status) = &result.alignment_status {
        body.set("alignment_status", status.as_str());
    }
    let mut failure = invalid
        .as_ref()
        .map(|invalid| format!("timestamps dropped: {invalid}"))
        .unwrap_or_default();
    if let Some(reason) = &result.timestamp_failure_reason {
        if !failure.is_empty() {
            failure.push_str("; ");
        }
        failure.push_str(reason);
    }
    if invalid.is_some() || result.timestamp_failure_reason.is_some() {
        body.set("timestamp_failure_reason", failure);
    }
    if let Some(provenance) = &result.inference_provenance {
        body.set(
            "inference_provenance",
            Value::object()
                .with("source", provenance.source.as_str())
                .with("audio_encoder", device(&provenance.audio_encoder))
                .with("text_decoder", device(&provenance.text_decoder)),
        );
    }
    Ok(())
}
