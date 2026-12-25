//! `gufo transcribe`: options, output and JSON report of the C++ command
//! (`src/cli/transcribe/transcribe.cpp`), plus the generated token IDs. The
//! report is written as Gufo's `json::Value::dump` writes it.
//! Qwen3-ASR and Nemotron 3.5 ASR (recognized by its directory, as Gufo
//! probes its extension) transcribe offline and live (`--live`).

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gufo_cli::transcribe::Request;
use gufo_core::json::Value;
use gufo_ext_asr::{
    AUDIO_SAMPLE_RATE, AsrModel, LiveDelay, LiveTranscriber, LiveTranscription,
    LiveTranscriptionOptions, TranscriptionRequest, TranscriptionResult, TranscriptionSegment,
    TranscriptionTimings,
};
use gufo_nemotron_asr::asr::NemotronAsr;
use gufo_nemotron_diarization::diarizer::NemotronDiarizer;
use gufo_qwen3_asr::asr::Qwen3Asr;
use gufo_serve::audio_asr_result::{TranscriptionFields, append_transcription_timestamps};
use gufo_serve::speakers::{LiveSpeakers, SpeakerModels, diarize};
use gufo_serve::transcription_audio::{decode_transcription_audio, resample_for_transcription};

use crate::exit::ExitCode;
use crate::host::{live_delay, path, text};

const MAXIMUM_AUDIO_BYTES: u64 = 256 << 20;

struct Options {
    model: PathBuf,
    /// `--mmproj`: no model here takes a projector sidecar.
    mmproj: PathBuf,
    audio: PathBuf,
    language: String,
    context: String,
    /// `None` takes the model's default budget (Gufo #1869).
    max_tokens: Option<usize>,
    capacity: usize,
    repeat: usize,
    warmup: usize,
    live: bool,
    format: String,
    /// `--diarization-model`; empty without one.
    diarization_model: PathBuf,
    /// `--live-delay`.
    live_delay: Option<LiveDelay>,
}

/// A count the parser read, as a `usize`.
fn size(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// The options of the command line gufo-cli parsed, after the checks of
/// Gufo's `RunTranscribe` before it reads the audio; the error is the
/// message after `Error: ` (exit status 2).
fn options_of(request: &Request) -> Result<Options, String> {
    // No built-in speech model declares provider options, so none reach
    // here.
    if request.model.is_empty() {
        return Err("--model <DIR> is required".into());
    }
    let mut audio = path(&request.audio);
    if audio.as_os_str().is_empty() && request.positionals.len() == 1 {
        audio = path(&request.positionals[0]);
    } else if !request.positionals.is_empty() {
        return Err("supply exactly one audio path".into());
    }
    let options = Options {
        model: path(&request.model),
        mmproj: path(&request.mmproj),
        audio,
        language: text(&request.language),
        context: text(&request.prompt),
        max_tokens: request.max_tokens.map(size),
        capacity: size(request.context),
        repeat: size(request.repeat),
        warmup: size(request.warmup),
        live: request.live,
        format: text(&request.format),
        diarization_model: path(&request.diarization_model),
        live_delay: live_delay(&request.live_delay)?,
    };
    if options.live_delay.is_some() && !options.live {
        return Err("--live-delay requires --live".into());
    }
    if options.audio.as_os_str().is_empty()
        || options.capacity < 32
        || options.max_tokens.is_some_and(|tokens| tokens == 0 || tokens >= options.capacity)
        || options.repeat == 0
        || options.repeat > 100
        || options.warmup > 100
        || (options.format != "text" && options.format != "json")
    {
        return Err("invalid audio, token capacity, or output format".into());
    }
    Ok(options)
}

fn read_audio(path: &PathBuf) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size == 0 || size > MAXIMUM_AUDIO_BYTES {
        return Err("audio file must be between 1 byte and 256 MiB".into());
    }
    std::fs::read(path).map_err(|e| format!("cannot read audio file {}: {e}", path.display()))
}

fn timings_json(timings: &TranscriptionTimings, load_ms: f64) -> Value {
    let mut phases = Value::object()
        .with("load_ms", load_ms)
        .with("decode_audio_ms", timings.decode_audio_ms)
        .with("feature_extraction_ms", timings.feature_extraction_ms)
        .with("audio_encoder_ms", timings.audio_encoder_ms)
        .with("text_decoder_ms", timings.text_decoder_ms)
        .with("total_ms", timings.total_ms);
    if timings.diarization_ms > 0.0 {
        phases.set("diarization_ms", timings.diarization_ms);
    }
    phases
}

/// Prints a report as one line, as `std::cout << report.dump()` does; a
/// number that is not finite fails as `dump` throws.
fn print_report(report: &Value) -> ExitCode {
    match report.dump() {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn since(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1e3
}

/// The loaded model: Nemotron ASR when its directory says so, as Gufo
/// probes its extension, else Qwen3-ASR.
fn load(options: &Options) -> Result<Box<dyn AsrModel>, String> {
    if gufo_nemotron_asr::probe::probe(&options.model) {
        return Ok(Box::new(NemotronAsr::load(&options.model)?));
    }
    Ok(Box::new(Qwen3Asr::load(&options.model, options.capacity)?))
}

/// The diarization model of `--diarization-model`, for a model that times
/// words; `None` without the option.
fn load_diarizer(
    options: &Options,
    runtime: &dyn AsrModel,
) -> Result<Option<SpeakerModels>, String> {
    if options.diarization_model.as_os_str().is_empty() {
        return Ok(None);
    }
    if !runtime.info().times_words {
        return Err("this model does not time words, which speaker labels need".into());
    }
    let diarizer = Box::new(NemotronDiarizer::load(&options.diarization_model)?);
    // The command knows nobody whom prints could name.
    Ok(Some(SpeakerModels { diarizer, prints: None }))
}

/// The recording at the diarization model's rate.
fn read_pcm16k(wav: &[u8], maximum_seconds: u64) -> Result<Vec<f32>, String> {
    let audio = decode_transcription_audio(wav, &mut || false, maximum_seconds)?;
    Ok(resample_for_transcription(&audio, AUDIO_SAMPLE_RATE)?.pcm16k)
}

/// A transcript with a line for each speaker's turn, `A: ...`, segment by
/// segment.
#[derive(Default)]
struct SpeakerLines {
    /// The speaker of the line begun.
    speaker: Option<Option<String>>,
}

impl SpeakerLines {
    /// The text `segment` adds.
    fn add(&mut self, segment: &TranscriptionSegment) -> String {
        if self.speaker.as_ref() == Some(&segment.speaker) {
            return format!(" {}", segment.text);
        }
        let end = if self.speaker.is_some() { "\n" } else { "" };
        let label = segment.speaker.as_deref().unwrap_or("?");
        self.speaker = Some(segment.speaker.clone());
        format!("{end}{label}: {}", segment.text)
    }
}

/// The mean of each frame's channels in float64 (`ResampleMono` at the
/// recording's own rate).
fn mono(samples: &[f32], channels: u32) -> Vec<f32> {
    samples
        .chunks_exact(channels as usize)
        .map(|frame| {
            let sum = frame.iter().fold(0.0, |sum, &s| sum + f64::from(s));
            (sum / f64::from(channels)) as f32
        })
        .collect()
}

/// Live transcription of a recording fed as a microphone would deliver it,
/// as fast as the model decodes (`RunLiveTranscription`). A piece's time is
/// the delay it adds after its audio arrives. The recording is decoded with
/// the transcription limits and containers, as offline transcription
/// decodes it (Gufo #1890), within the model's duration limit (Gufo #1869);
/// the stream takes the command's language, prompt, `--max-tokens` and
/// interrupt (Gufo #1812). With a diarization model the transcript comes in
/// segments with speakers (only in rusty-gufo).
fn run_live(
    live: &dyn LiveTranscriber,
    speaker_models: Option<&SpeakerModels>,
    options: LiveTranscriptionOptions<'_>,
    wav: &[u8],
    maximum_seconds: u64,
    format: &str,
    interrupted: &AtomicBool,
) -> ExitCode {
    let decoded = match decode_transcription_audio(wav, &mut || false, maximum_seconds) {
        Ok(decoded) => decoded,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let rate = decoded.sample_rate;
    let pcm = mono(&decoded.samples, decoded.channels);
    let options = LiveTranscriptionOptions {
        rate,
        is_cancelled: Some(Box::new(|| interrupted.load(Ordering::Relaxed))),
        ..options
    };
    let speakers = speaker_models.map(|models| LiveSpeakers::new(models, rate, None)).transpose();
    let (mut stream, mut speakers) = match live.create(options).and_then(|s| Ok((s, speakers?))) {
        Ok(streams) => streams,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let text = format == "text";
    let print = |piece: &str| {
        print!("{piece}");
        // The text is the output; a closed stdout ends nothing here.
        let _ = std::io::stdout().flush();
    };
    let cancelled = || interrupted.load(Ordering::Relaxed);
    // With speakers their segments are the output, not the text as it comes.
    let deltas = text && speakers.is_none();
    let mut on_text = |piece: &str| {
        if deltas {
            print(piece);
        }
        !cancelled()
    };
    let mut lines = SpeakerLines::default();
    let mut segments = Vec::new();
    let mut label = |stream: &dyn LiveTranscription, samples: &[f32], finished| {
        let Some(speakers) = speakers.as_mut() else {
            return Ok::<(), String>(());
        };
        speakers.push(samples, &cancelled)?;
        let (words, sentences) = stream.timed();
        let timed = (&words[..], &sentences[..]);
        for segment in speakers.segments(stream.text(), timed, finished, &cancelled)? {
            if text {
                print(&lines.add(&segment));
            }
            segments.push(segment);
        }
        Ok(())
    };
    let piece = (rate / 10).max(1) as usize;
    let mut slowest = 0.0f64;
    let mut finish = 0.0;
    let start = Instant::now();
    // `Ok(false)` when interrupted.
    let mut transcribe = || -> Result<bool, String> {
        for samples in pcm.chunks(piece) {
            let begin = Instant::now();
            let going = stream.push(samples, &mut on_text)?;
            if going {
                label(stream.as_ref(), samples, false)?;
            }
            slowest = slowest.max(since(begin));
            if !going {
                return Ok(false);
            }
        }
        let begin = Instant::now();
        let going = stream.finish(&mut on_text)?;
        if going {
            label(stream.as_ref(), &[], true)?;
        }
        finish = since(begin);
        Ok(going)
    };
    let done = transcribe();
    let total = since(start);
    if done != Ok(true) {
        eprintln!("Error transcribing audio: {}", done.err().unwrap_or_default());
        return if cancelled() { ExitCode::from(130) } else { ExitCode::FAILURE };
    }
    if text {
        // Nobody seemed to say the words: they stand without speakers.
        let unlabelled = !deltas && segments.is_empty();
        println!("{}", if unlabelled { stream.text() } else { "" });
        return ExitCode::SUCCESS;
    }
    let mut report = Value::object()
        .with("schema", "gufo.live-transcription.v1")
        .with("text", stream.text())
        .with("audio_seconds", if rate == 0 { 0.0 } else { pcm.len() as f64 / f64::from(rate) });
    if speaker_models.is_some() {
        report.set("segments", segments.iter().enumerate().map(segment_json).collect::<Vec<_>>());
    }
    report.set(
        "timings",
        Value::object()
            .with("slowest_piece_ms", slowest)
            .with("finish_ms", finish)
            .with("total_ms", total),
    );
    print_report(&report)
}

/// A live segment as `gufo.transcription.v1` reports them.
fn segment_json((id, segment): (usize, &TranscriptionSegment)) -> Value {
    Value::object()
        .with("id", id)
        .with("start", segment.start)
        .with("end", segment.end)
        .with("text", &segment.text)
        .with("speaker", segment.speaker.as_deref().unwrap_or_default())
}

/// The `gufo.transcription.v1` report of the last measured run `result`
/// (Gufo #1869): the backend and usage the model reports and its timed
/// results; the error is the serializer's.
fn json_report(
    runtime: &dyn AsrModel,
    result: &TranscriptionResult,
    runs: &[TranscriptionTimings],
    options: &Options,
    load_ms: f64,
) -> Result<Value, String> {
    let total_ms: f64 = runs.iter().map(|t| t.total_ms).sum();
    let mut report = Value::object()
        .with("schema", "gufo.transcription.v1")
        .with("backend", runtime.backend_name())
        .with("language", &result.language)
        .with("text", &result.text)
        .with("audio_samples", result.audio_samples)
        .with("sample_rate", result.sample_rate)
        .with("mel_frames", result.mel_frames)
        .with("audio_tokens", result.audio_tokens)
        .with("prompt_tokens", result.prompt_tokens)
        .with("generated_tokens", result.generated_tokens())
        .with("chunks", result.chunks)
        .with("timings", timings_json(&result.timings, load_ms))
        .with("runs", runs.iter().map(|t| timings_json(t, 0.0)).collect::<Vec<_>>())
        .with(
            "benchmark",
            Value::object()
                .with("warmup", options.warmup)
                .with("repeat", options.repeat)
                .with("mean_total_ms", total_ms / runs.len() as f64),
        );
    append_transcription_timestamps(result, &mut report, TranscriptionFields::default())?;
    Ok(report)
}

/// Runs `gufo transcribe` as gufo-cli parsed it (`RunTranscribe`).
pub fn run(request: &Request) -> ExitCode {
    let options = match options_of(request) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("Error: {message}");
            return ExitCode::from(2);
        }
    };
    let wav = match read_audio(&options.audio) {
        Ok(wav) => wav,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    if !options.mmproj.as_os_str().is_empty() {
        eprintln!("Error: this model does not take --mmproj");
        return ExitCode::from(2);
    }
    let begin = Instant::now();
    let runtime = match load(&options) {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("Error loading ASR model: {error}");
            return ExitCode::FAILURE;
        }
    };
    let speaker_models = match load_diarizer(&options, runtime.as_ref()) {
        Ok(models) => models,
        Err(error) => {
            eprintln!("Error loading diarization model: {error}");
            return ExitCode::FAILURE;
        }
    };
    let load_ms = since(begin);
    // As over HTTP, the model fits its own default to its capacity.
    let new_tokens = options.max_tokens.unwrap_or_else(|| runtime.default_new_tokens());
    // Ctrl+C cancels the runs between phases and layers and exits with 130,
    // as the C++ command's SIGINT handler does. The handler stays: signal-hook
    // cannot restore the default action, and only the report follows.
    let interrupted = Arc::new(AtomicBool::new(false));
    if let Err(error) =
        signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&interrupted))
    {
        eprintln!("Error transcribing audio: cannot handle SIGINT: {error}");
        return ExitCode::FAILURE;
    }
    if options.live {
        let Some(live) = runtime.live() else {
            eprintln!("Error: --live is not supported by this model");
            return ExitCode::from(2);
        };
        if options.live_delay.is_some() && !runtime.info().live_delays {
            eprintln!("Error: --live-delay is not supported by this model");
            return ExitCode::from(2);
        }
        let live_options = LiveTranscriptionOptions {
            language: (!options.language.is_empty()).then(|| options.language.clone()),
            context: options.context.clone(),
            max_new_tokens: new_tokens,
            delay: options.live_delay,
            ..LiveTranscriptionOptions::default()
        };
        return run_live(
            live,
            speaker_models.as_ref(),
            live_options,
            &wav,
            runtime.maximum_audio_seconds(),
            &options.format,
            &interrupted,
        );
    }

    let speakers = speaker_models
        .map(|models| Ok((models, read_pcm16k(&wav, runtime.maximum_audio_seconds())?)));
    let speakers = match speakers.transpose() {
        Ok(speakers) => speakers,
        Err::<_, String>(error) => {
            eprintln!("Error transcribing audio: {error}");
            return ExitCode::FAILURE;
        }
    };
    let request = TranscriptionRequest {
        wav,
        context: options.context.clone(),
        language: (!options.language.is_empty()).then(|| options.language.clone()),
        max_new_tokens: new_tokens,
        pcm16k: Vec::new(),
    };
    let cancelled = || interrupted.load(Ordering::Relaxed);
    let mut first_text = None;
    let mut last = None;
    let mut runs = Vec::with_capacity(options.repeat);
    for run in 0..options.warmup + options.repeat {
        let transcribed = runtime
            .transcribe(&request, None, &cancelled)
            .map_err(|error| error.to_string())
            .and_then(|mut result| {
                if let Some((models, pcm16k)) = &speakers {
                    diarize(models, pcm16k, None, &mut result, &cancelled)?;
                }
                Ok(result)
            });
        let transcribed = match transcribed {
            Ok(transcribed) => transcribed,
            Err(error) => {
                eprintln!("Error transcribing audio: {error}");
                return if cancelled() { ExitCode::from(130) } else { ExitCode::FAILURE };
            }
        };
        if run < options.warmup {
            continue;
        }
        let expected = first_text.get_or_insert_with(|| transcribed.text.clone());
        if *expected != transcribed.text {
            eprintln!(
                "Error transcribing audio: repeated ASR transcription changed its transcript"
            );
            return ExitCode::FAILURE;
        }
        runs.push(transcribed.timings);
        last = Some(transcribed);
    }
    // Reported like the C++ command: the last measured run.
    let Some(result) = last else {
        return ExitCode::FAILURE;
    };
    if options.format != "json" {
        let labelled = result.segments.iter().any(|segment| segment.speaker.is_some());
        let mut lines = SpeakerLines::default();
        let turns: String = result.segments.iter().map(|segment| lines.add(segment)).collect();
        println!("{}", if labelled { turns } else { result.text });
        return ExitCode::SUCCESS;
    }
    let report = match json_report(runtime.as_ref(), &result, &runs, &options, load_ms) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("Error serializing transcription: {error}");
            return ExitCode::FAILURE;
        }
    };
    print_report(&report)
}

#[cfg(test)]
mod tests {
    //! The report cases of Gufo #1869's `tests/cli/transcribe/transcribe_test.cpp`
    //! over a fake model: the schema and backend, the model's default
    //! budget, the timed fields and a dropped time.

    use gufo_ext_asr::{
        AsrInfo, TextSink, TranscriptionDeviceProof, TranscriptionError,
        TranscriptionInferenceProvenance, TranscriptionSegment, TranscriptionTimestampSource,
        TranscriptionWord,
    };

    use super::*;

    const RAW_MODEL_TEXT: &str = "<spk0>Héllo \"quoted\"\n<spk1>ASR transcript<end>";

    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        Legacy,
        Timed,
        InvalidTime,
    }

    struct FakeAsr {
        info: AsrInfo,
        mode: Mode,
    }

    impl AsrModel for FakeAsr {
        fn info(&self) -> &AsrInfo {
            &self.info
        }

        fn transcribe(
            &self,
            _: &TranscriptionRequest,
            _: Option<TextSink<'_>>,
            _: &dyn Fn() -> bool,
        ) -> Result<TranscriptionResult, TranscriptionError> {
            Ok(result(self.mode))
        }

        fn backend_name(&self) -> String {
            if self.mode == Mode::Legacy { "native-hip" } else { "test-native" }.into()
        }

        fn default_new_tokens(&self) -> usize {
            if self.mode == Mode::Legacy { 256 } else { 300 }
        }
    }

    fn result(mode: Mode) -> TranscriptionResult {
        let mut result = TranscriptionResult {
            text: "registered ASR transcript".into(),
            generated_ids: vec![11, 12, 13],
            // As Qwen3-ASR's decoder output: internal, so not reported by
            // default.
            decoded: "language English<asr_text>registered ASR transcript".into(),
            ..TranscriptionResult::default()
        };
        if mode == Mode::Legacy {
            return result;
        }
        result.decoded = RAW_MODEL_TEXT.into();
        result.report_raw_model_text = true;
        result.audio_samples = 32000;
        result.generated_ids.clear();
        result.generated_token_count = Some(37);
        let segment = |start, end, text: &str, speaker: &str| TranscriptionSegment {
            start,
            end,
            text: text.into(),
            speaker: Some(speaker.into()),
        };
        result.segments = vec![
            segment(0.0, 1.5, "registered", "speaker-0"),
            segment(0.5, 2.0, "ASR transcript", "speaker-1"),
        ];
        result.words = vec![TranscriptionWord {
            start: 0.1,
            end: 0.6,
            text: "registered".into(),
            speaker: Some("speaker-0".into()),
        }];
        result.segment_timestamp_source = Some(TranscriptionTimestampSource::Native);
        result.word_timestamp_source = Some(TranscriptionTimestampSource::ForcedAlignment);
        result.incomplete = true;
        result.unaligned_words = 2;
        result.alignment_status = Some("partial".into());
        result.timestamp_failure_reason = Some("mock unaligned words".into());
        result.inference_provenance = Some(TranscriptionInferenceProvenance {
            source: "mock-scheduled-ops-v1".into(),
            audio_encoder: TranscriptionDeviceProof {
                backend: "vulkan".into(),
                device_type: "gpu".into(),
                device_name: "mock GPU".into(),
                execution_verified: true,
                cpu_fallback: false,
            },
            text_decoder: TranscriptionDeviceProof::default(),
        });
        if mode == Mode::InvalidTime {
            result.segments[0].end = 4.0;
        }
        result
    }

    fn request(max_tokens: Option<u64>) -> Request {
        Request {
            model: b"test-model".to_vec(),
            mmproj: Vec::new(),
            audio: b"audio.wav".to_vec(),
            language: Vec::new(),
            prompt: Vec::new(),
            format: b"json".to_vec(),
            max_tokens,
            context: 1024,
            repeat: 1,
            warmup: 0,
            live: false,
            positionals: Vec::new(),
            provider_options: Vec::new(),
            diarization_model: Vec::new(),
            live_delay: Vec::new(),
        }
    }

    /// The report of one run on the fake model, and the budget it was given.
    fn json_run(mode: Mode, max_tokens: Option<u64>) -> (Value, usize) {
        let options = options_of(&request(max_tokens)).unwrap();
        let runtime = FakeAsr { info: AsrInfo::default(), mode };
        let tokens = options.max_tokens.unwrap_or_else(|| runtime.default_new_tokens());
        let result = runtime.transcribe(&TranscriptionRequest::default(), None, &|| false).unwrap();
        let report = json_report(&runtime, &result, &[result.timings], &options, 1.0).unwrap();
        let text = report.dump().unwrap();
        (gufo_core::json::parse_str(&text).unwrap(), tokens)
    }

    #[test]
    fn the_report_names_the_backend_and_keeps_text_only_results() {
        let (legacy, tokens) = json_run(Mode::Legacy, None);
        assert_eq!(tokens, 256);
        assert_eq!(legacy.member_str("schema", ""), "gufo.transcription.v1");
        assert_eq!(legacy.member_str("backend", ""), "native-hip");
        assert_eq!(legacy.member_size("generated_tokens", 0), 3);
        assert!(legacy.find("segments").is_some_and(Value::is_empty));
        assert!(!legacy.contains("words"));
        assert!(!legacy.contains("incomplete"));
        assert!(!legacy.contains("raw_model_text"));
    }

    #[test]
    fn the_report_carries_timed_results_and_the_default_budget() {
        let (timed, tokens) = json_run(Mode::Timed, None);
        assert_eq!(tokens, 300, "no --max-tokens must take the model's default");
        assert_eq!(timed.member_str("schema", ""), "gufo.transcription.v1");
        assert_eq!(timed.member_str("backend", ""), "test-native");
        assert_eq!(timed.member_size("generated_tokens", 0), 37);
        assert_eq!(timed.member_str("text", ""), "registered ASR transcript");
        assert_eq!(timed.member_str("raw_model_text", ""), RAW_MODEL_TEXT);
        let segments = timed.find("segments").unwrap().items();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[1].member_double("start", 0.0), 0.5);
        assert_eq!(segments[1].member_size("id", 0), 1);
        assert_eq!(timed.find("words").unwrap().items()[0].member_str("word", ""), "registered");
        assert_eq!(timed.member_str("word_timestamp_source", ""), "forced_alignment");
        assert!(timed.find("incomplete").unwrap().as_bool(false));
        assert_eq!(timed.member_size("unaligned_words", 0), 2);
        assert_eq!(timed.member_str("alignment_status", ""), "partial");
        assert_eq!(timed.member_str("timestamp_failure_reason", ""), "mock unaligned words");
        assert_eq!(
            timed.find("inference_provenance").unwrap().member_str("source", ""),
            "mock-scheduled-ops-v1"
        );
        let (_, tokens) = json_run(Mode::Timed, Some(7));
        assert_eq!(tokens, 7, "--max-tokens must override the model's default");
    }

    #[test]
    fn an_invalid_time_keeps_the_transcript() {
        let (dropped, _) = json_run(Mode::InvalidTime, None);
        assert_eq!(dropped.member_str("text", ""), "registered ASR transcript");
        assert!(dropped.find("segments").is_some_and(Value::is_empty));
        assert!(!dropped.contains("words"));
        assert!(dropped.find("incomplete").unwrap().as_bool(false));
        assert_eq!(
            dropped.member_str("timestamp_failure_reason", ""),
            "timestamps dropped: segment 0 ends at 4 s, after the 2 s of audio; mock unaligned words"
        );
    }

    #[test]
    fn max_tokens_is_checked_only_when_given() {
        assert_eq!(options_of(&request(None)).unwrap().max_tokens, None);
        assert_eq!(options_of(&request(Some(7))).unwrap().max_tokens, Some(7));
        assert!(options_of(&request(Some(0))).is_err());
        assert!(options_of(&request(Some(1024))).is_err());
    }

    #[test]
    fn a_diarization_model_labels_models_that_time_words() {
        let mut request = request(None);
        request.diarization_model = b"diarization".to_vec();
        // Refused before anything loads: this model times no words.
        let untimed = FakeAsr { info: AsrInfo::default(), mode: Mode::Timed };
        assert_eq!(
            load_diarizer(&options_of(&request).unwrap(), &untimed).err().unwrap(),
            "this model does not time words, which speaker labels need"
        );
        request.diarization_model.clear();
        assert!(load_diarizer(&options_of(&request).unwrap(), &untimed).unwrap().is_none());
    }

    #[test]
    fn a_live_delay_needs_a_live_transcription() {
        let mut request = request(None);
        assert_eq!(options_of(&request).unwrap().live_delay, None);
        request.live_delay = b"high".to_vec();
        assert_eq!(options_of(&request).err().unwrap(), "--live-delay requires --live");
        request.live = true;
        assert_eq!(options_of(&request).unwrap().live_delay, Some(LiveDelay::High));
        request.live_delay = b"1.12".to_vec();
        assert_eq!(
            options_of(&request).err().unwrap(),
            "--live-delay must be minimal, low, medium, high or xhigh"
        );
    }

    #[test]
    fn a_line_holds_a_turn() {
        let segment = |speaker: Option<&str>, text: &str| TranscriptionSegment {
            speaker: speaker.map(str::to_owned),
            text: text.into(),
            ..TranscriptionSegment::default()
        };
        let segments = [
            segment(Some("A"), "Kommst du?"),
            segment(Some("B"), "Ja."),
            segment(Some("B"), "Gleich."),
            segment(None, "Hm."),
            segment(Some("A"), "Gut."),
        ];
        let mut lines = SpeakerLines::default();
        let text: String = segments.iter().map(|segment| lines.add(segment)).collect();
        assert_eq!(text, "A: Kommst du?\nB: Ja. Gleich.\n?: Hm.\nA: Gut.");
    }
}
