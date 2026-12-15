//! Speech recognition models for the service tests: a transcription
//! function, admitted one request at a time unless declared concurrent, and
//! optionally live transcriptions. They answer to the names Qwen3-ASR
//! declares (`gufo_qwen3_asr::asr::info`, which needs HIP and so stays out of
//! these tests) unless they declare their own.

#![allow(dead_code)]

use gufo_ext_asr::{
    AsrInfo, AsrModel, LiveTranscriber, LiveTranscription, LiveTranscriptionOptions, TextSink,
    TranscriptionError, TranscriptionRequest, TranscriptionResult,
};

type Live = Box<
    dyn Fn(LiveTranscriptionOptions<'_>) -> Result<Box<dyn LiveTranscription>, String>
        + Send
        + Sync,
>;

struct Fake<F> {
    info: AsrInfo,
    transcribe: F,
    live: Option<Live>,
}

impl<F> AsrModel for Fake<F>
where
    F: Fn(
            &TranscriptionRequest,
            Option<TextSink<'_>>,
            &dyn Fn() -> bool,
        ) -> Result<TranscriptionResult, TranscriptionError>
        + Send
        + Sync,
{
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        (self.transcribe)(request, on_text, is_cancelled)
    }

    fn live(&self) -> Option<&dyn LiveTranscriber> {
        self.live.as_ref().map(|live| live as &dyn LiveTranscriber)
    }
}

/// The names Qwen3-ASR declares.
pub fn qwen() -> AsrInfo {
    AsrInfo {
        model_id: "qwen3-asr-1.7b".into(),
        aliases: vec!["qwen3-asr".into(), "qwen3-asr-1.7b".into()],
        concurrent: false,
    }
}

fn fake(
    info: AsrInfo,
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
    live: Option<Live>,
) -> Box<dyn AsrModel> {
    Box::new(Fake { info, transcribe, live })
}

/// A model with Qwen3-ASR's names, admitted one request at a time.
pub fn model(
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(qwen(), transcribe, None)
}

/// A model that admits its requests itself, as Qwen3-ASR and Nemotron ASR
/// do.
pub fn concurrent(
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(AsrInfo { concurrent: true, ..qwen() }, transcribe, None)
}

/// A model with live transcriptions from `live`.
pub fn with_live(
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
    live: impl Fn(LiveTranscriptionOptions<'_>) -> Result<Box<dyn LiveTranscription>, String>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(qwen(), transcribe, Some(Box::new(live)))
}

/// A model that declares `info`.
pub fn declared(
    info: AsrInfo,
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(info, transcribe, None)
}
