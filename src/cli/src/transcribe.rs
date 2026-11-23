//! `gufo transcribe`: options, output and JSON report of the C++ command
//! (`src/cli/transcribe/transcribe.cpp`), plus the generated token IDs. The
//! report is written as Gufo's `json::Value::dump` writes it.
//! Qwen3-ASR and Nemotron 3.5 ASR (recognized by its directory, as Gufo
//! probes its extension) transcribe offline; Nemotron also live
//! (`--live`).

use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gufo_core::json::Value;
use gufo_serve::asr_model::{
    AsrRunner, LiveTranscriber, TranscriptionRequest, TranscriptionTimings,
};

use crate::arg_parser::ArgParser;
use crate::serve::{asr_runtime, nemotron_asr};

const MAXIMUM_AUDIO_BYTES: u64 = 256 << 20;

struct Options {
    model: PathBuf,
    audio: PathBuf,
    language: String,
    context: String,
    max_tokens: usize,
    capacity: usize,
    repeat: usize,
    warmup: usize,
    live: bool,
    format: String,
    positionals: Vec<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            audio: PathBuf::new(),
            language: String::new(),
            context: String::new(),
            max_tokens: 256,
            capacity: 1024,
            repeat: 1,
            warmup: 0,
            live: false,
            format: "text".into(),
            positionals: Vec::new(),
        }
    }
}

/// The option table of the C++ command, without `--mmproj` (no model here
/// takes a projector sidecar).
fn parser(options: &mut Options) -> ArgParser<'_> {
    let Options {
        model,
        audio,
        language,
        context,
        max_tokens,
        capacity,
        repeat,
        warmup,
        live,
        format,
        positionals,
    } = options;
    let mut parser = ArgParser::new(
        "gufo transcribe [OPTIONS] [AUDIO]",
        "Transcribe a recording with native HIP speech recognition.",
    );
    parser
        .add_option(
            "-m",
            "--model",
            "PATH",
            "Speech recognition model directory (Qwen3-ASR-1.7B or Nemotron 3.5 ASR)",
            "Model",
            model,
        )
        .add_option(
            "-f",
            "--audio",
            "PATH",
            "Input audio: WAV, FLAC, MP3 or Ogg Vorbis",
            "Input",
            audio,
        )
        .add_option(
            "-l",
            "--language",
            "NAME",
            "Optional language name or ISO code; auto-detect by default",
            "Input",
            language,
        )
        .add_option(
            "",
            "--prompt",
            "TEXT",
            "Optional transcription context",
            "Input",
            context,
        )
        .add_option(
            "-n",
            "--max-tokens",
            "N",
            "Maximum generated tokens per audio chunk (default: 256)",
            "Generation",
            max_tokens,
        )
        .add_option(
            "-c",
            "--context",
            "N",
            "Prompt plus generation capacity (default: 1024)",
            "Generation",
            capacity,
        )
        .add_option(
            "",
            "--repeat",
            "N",
            "Measured transcriptions with one loaded runtime (default: 1)",
            "Benchmark",
            repeat,
        )
        .add_option(
            "",
            "--warmup",
            "N",
            "Discarded warmup transcriptions (default: 0)",
            "Benchmark",
            warmup,
        )
        .add_flag(
            "",
            "--live",
            "Live transcription, for models that support it: feed the audio in 100 ms \
             pieces and print text as it is decoded",
            "Input",
            live,
        )
        .add_option(
            "",
            "--format",
            "NAME",
            "Output format: text or json (default: text)",
            "Output",
            format,
        )
        .collect_positionals(positionals);
    parser
}

/// `PrintTranscribeHelp`.
pub fn print_help() {
    parser(&mut Options::default()).print_help();
}

/// The options, `None` after the help, or the exit code of a usage error.
fn options(args: &[String]) -> Result<Option<Options>, ExitCode> {
    let mut options = Options::default();
    let (parsed, help) = {
        let mut parser = parser(&mut options);
        (parser.parse(args), parser.is_help_requested())
    };
    if let Err(error) = parsed {
        eprintln!("Error: {error}");
        print_help();
        return Err(ExitCode::from(2));
    }
    if help {
        print_help();
        return Ok(None);
    }
    let usage = |message: &str| {
        eprintln!("Error: {message}");
        Err(ExitCode::from(2))
    };
    if options.model.as_os_str().is_empty() {
        return usage("--model <DIR> is required");
    }
    if options.audio.as_os_str().is_empty() && options.positionals.len() == 1 {
        options.audio = PathBuf::from(&options.positionals[0]);
    } else if !options.positionals.is_empty() {
        return usage("supply exactly one audio path");
    }
    if options.audio.as_os_str().is_empty()
        || options.max_tokens == 0
        || options.capacity < 32
        || options.max_tokens >= options.capacity
        || options.repeat == 0
        || options.repeat > 100
        || options.warmup > 100
        || (options.format != "text" && options.format != "json")
    {
        return usage("invalid audio, token capacity, or output format");
    }
    Ok(Some(options))
}

fn read_audio(path: &PathBuf) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size == 0 || size > MAXIMUM_AUDIO_BYTES {
        return Err("audio file must be between 1 byte and 256 MiB".into());
    }
    std::fs::read(path).map_err(|e| format!("cannot read audio file {}: {e}", path.display()))
}

fn timings_json(timings: &TranscriptionTimings, load_ms: f64) -> Value {
    Value::object()
        .with("load_ms", load_ms)
        .with("decode_audio_ms", timings.decode_audio_ms)
        .with("feature_extraction_ms", timings.feature_extraction_ms)
        .with("audio_encoder_ms", timings.audio_encoder_ms)
        .with("text_decoder_ms", timings.text_decoder_ms)
        .with("total_ms", timings.total_ms)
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

/// The loaded model: offline transcription, and live transcription when
/// the model has it.
struct Runtime {
    runner: AsrRunner,
    live: Option<Box<dyn LiveTranscriber>>,
}

fn load(options: &Options) -> Result<Runtime, String> {
    if nemotron_asr::probe(&options.model) {
        let model = nemotron_asr::load(&options.model)?;
        return Ok(Runtime {
            runner: nemotron_asr::runner(Arc::clone(&model)),
            live: Some(nemotron_asr::live_transcriber(model)),
        });
    }
    Ok(Runtime {
        runner: asr_runtime(&options.model, options.capacity)?,
        live: None,
    })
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
/// the delay it adds after its audio arrives.
fn run_live(
    live: &dyn LiveTranscriber,
    wav: &[u8],
    format: &str,
    interrupted: &AtomicBool,
) -> ExitCode {
    let decoded = match gufo_serve::tts_model::decode_wav(wav) {
        Ok(decoded) => decoded,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let rate = decoded.sample_rate;
    let pcm = mono(&decoded.samples, decoded.channels);
    let mut stream = match live.create(rate) {
        Ok(stream) => stream,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let text = format == "text";
    let mut on_text = |piece: &str| {
        if text {
            print!("{piece}");
            // The text is the output; a closed stdout ends nothing here.
            let _ = std::io::stdout().flush();
        }
        !interrupted.load(Ordering::Relaxed)
    };
    let piece = (rate / 10).max(1) as usize;
    let mut slowest = 0.0f64;
    let mut error = String::new();
    let mut outcome = |result: Result<bool, String>| match result {
        Ok(done) => done,
        Err(failure) => {
            error = failure;
            false
        }
    };
    let mut ok = true;
    let start = Instant::now();
    for samples in pcm.chunks(piece) {
        let begin = Instant::now();
        ok = outcome(stream.push(samples, &mut on_text));
        slowest = slowest.max(since(begin));
        if !ok {
            break;
        }
    }
    let begin = Instant::now();
    ok = ok && outcome(stream.finish(&mut on_text));
    let finish = since(begin);
    let total = since(start);
    if !ok {
        eprintln!("Error transcribing audio: {error}");
        return if interrupted.load(Ordering::Relaxed) {
            ExitCode::from(130)
        } else {
            ExitCode::FAILURE
        };
    }
    if text {
        println!();
        return ExitCode::SUCCESS;
    }
    let report = Value::object()
        .with("schema", "gufo.live-transcription.v1")
        .with("text", stream.text())
        .with(
            "audio_seconds",
            if rate == 0 {
                0.0
            } else {
                pcm.len() as f64 / f64::from(rate)
            },
        )
        .with(
            "timings",
            Value::object()
                .with("slowest_piece_ms", slowest)
                .with("finish_ms", finish)
                .with("total_ms", total),
        );
    print_report(&report)
}

pub fn run(args: &[String]) -> ExitCode {
    let options = match options(args) {
        Ok(Some(options)) => options,
        Ok(None) => return ExitCode::SUCCESS,
        Err(code) => return code,
    };
    let wav = match read_audio(&options.audio) {
        Ok(wav) => wav,
        Err(error) => {
            eprintln!("Error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let begin = Instant::now();
    let runtime = match load(&options) {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("Error loading ASR model: {error}");
            return ExitCode::FAILURE;
        }
    };
    let load_ms = since(begin);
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
        let Some(live) = runtime.live.as_deref() else {
            eprintln!("Error: --live is not supported by this model");
            return ExitCode::from(2);
        };
        return run_live(live, &wav, &options.format, &interrupted);
    }

    let request = TranscriptionRequest {
        wav,
        context: options.context.clone(),
        language: (!options.language.is_empty()).then(|| options.language.clone()),
        max_new_tokens: options.max_tokens,
        pcm16k: Vec::new(),
    };
    let cancelled = || interrupted.load(Ordering::Relaxed);
    let mut first_text = None;
    let mut last = None;
    let mut runs = Vec::with_capacity(options.repeat);
    for run in 0..options.warmup + options.repeat {
        let transcribed = match (runtime.runner)(&request, None, &cancelled) {
            Ok(transcribed) => transcribed,
            Err(error) => {
                eprintln!("Error transcribing audio: {error}");
                return if cancelled() {
                    ExitCode::from(130)
                } else {
                    ExitCode::FAILURE
                };
            }
        };
        if run < options.warmup {
            continue;
        }
        let expected = first_text.get_or_insert_with(|| transcribed.text.clone());
        if *expected != transcribed.text {
            eprintln!(
                "Error transcribing audio: repeated Qwen3-ASR transcription changed its transcript"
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
        println!("{}", result.text);
        return ExitCode::SUCCESS;
    }
    let total_ms: f64 = runs.iter().map(|t| t.total_ms).sum();
    let ids: Vec<Value> = result.generated_ids.iter().map(|&id| id.into()).collect();
    let report = Value::object()
        .with("schema", "gufo.qwen3-asr.transcription.v1")
        .with("backend", "native-hip")
        .with("language", &result.language)
        .with("text", &result.text)
        .with("audio_samples", result.audio_samples)
        .with("sample_rate", result.sample_rate)
        .with("mel_frames", result.mel_frames)
        .with("audio_tokens", result.audio_tokens)
        .with("prompt_tokens", result.prompt_tokens)
        .with("generated_tokens", result.generated_ids.len())
        .with("generated_ids", ids)
        .with("chunks", result.chunks)
        .with("timings", timings_json(&result.timings, load_ms))
        .with(
            "runs",
            runs.iter()
                .map(|t| timings_json(t, 0.0))
                .collect::<Vec<_>>(),
        )
        .with(
            "benchmark",
            Value::object()
                .with("warmup", options.warmup)
                .with("repeat", options.repeat)
                .with("mean_total_ms", total_ms / runs.len() as f64),
        );
    print_report(&report)
}
