//! `gufo video`: MiniMax H3 text- and keyframe-to-video after gufo-cli has
//! read the command line (Gufo v0.40.0's `src/cli/video/video.cpp` and the
//! `Video` conversion of `src/cli/main.cpp`): the preset and its overrides,
//! the checks and their messages in Gufo's order, the parameters report
//! before the generation and the telemetry report after it, Ctrl+C as
//! cancellation (exit 130), and `--profile`'s progress lines.
//!
//! Gufo resolves presets through the provider its registry holds; the
//! built-in model here is `gufo-minimax-h3`'s. Gufo's SIGINT watcher thread
//! (10 ms polling) is not carried: the generation polls the flag the signal
//! handler sets.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gufo_cli::video::Request;
use gufo_ext_video::{VideoModel as _, VideoRequest};
use gufo_minimax_h3::MinimaxH3;
use gufo_minimax_h3::presets::{
    generation_parameters_json, resolve_generation_preset, validate_generation_parameters,
};
use sha2::{Digest as _, Sha256};

use crate::host::{path, text};

/// The resolved command (`VideoCliOptions`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoCliOptions {
    pub request: VideoRequest,
    pub parameters_path: PathBuf,
    pub telemetry_path: PathBuf,
    pub profile: bool,
}

/// What the command line sets on top of the selected preset
/// (`VideoOverrides`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoOverrides {
    pub preset: String,
    pub selected_frames: Option<String>,
    pub kernel: String,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub output_width: Option<i32>,
    pub output_height: Option<i32>,
    pub frames: Option<i32>,
    pub steps: Option<i32>,
    pub blocks: Option<i32>,
    pub reuse: Option<i32>,
    pub no_audio: bool,
    pub no_mux: bool,
}

impl Default for VideoOverrides {
    fn default() -> Self {
        Self {
            preset: "exact".to_owned(),
            selected_frames: None,
            kernel: "row-parallel".to_owned(),
            width: None,
            height: None,
            output_width: None,
            output_height: None,
            frames: None,
            steps: None,
            blocks: None,
            reuse: None,
            no_audio: false,
            no_mux: false,
        }
    }
}

/// `gufo video` after its command line was read (`VideoArguments`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoArguments {
    pub options: VideoCliOptions,
    pub overrides: VideoOverrides,
}

/// `DefaultVideoArguments`: seed 42 and the pinned source manifest, which
/// is the embedded one (`source_manifest` `None`) where Gufo installs it.
pub fn default_video_arguments() -> VideoArguments {
    let mut arguments = VideoArguments::default();
    arguments.options.request.seed = 42;
    arguments
}

/// A path argument; empty is none (Gufo's empty `std::filesystem::path`).
fn optional_path(bytes: &[u8]) -> Option<PathBuf> {
    (!bytes.is_empty()).then(|| path(bytes))
}

/// `Video` of Gufo's `main.cpp`: the parsed command line as arguments.
pub fn arguments(request: &Request) -> VideoArguments {
    let mut arguments = default_video_arguments();
    let VideoArguments { options, overrides } = &mut arguments;
    let video = &mut options.request;
    video.model_root = optional_path(&request.model);
    video.output_path = optional_path(&request.output);
    video.first_frame_path = optional_path(&request.first_frame);
    video.last_frame_path = optional_path(&request.last_frame);
    video.seed = request.seed;
    video.frames_directory = optional_path(&request.frames_dir);
    video.latents_directory = optional_path(&request.latents_dir);
    if let Some(manifest) = &request.manifest {
        video.source_manifest = Some(path(manifest));
    }
    video.prompt = text(&request.prompt);
    options.parameters_path = path(&request.parameters);
    options.telemetry_path = path(&request.report);
    options.profile = request.profile;
    overrides.preset = text(&request.preset);
    overrides.selected_frames = request.selected_frames.as_deref().map(text);
    overrides.kernel = text(&request.kernel);
    overrides.width = request.width;
    overrides.height = request.height;
    overrides.output_width = request.output_width;
    overrides.output_height = request.output_height;
    overrides.frames = request.frames;
    overrides.steps = request.steps;
    overrides.blocks = request.blocks;
    overrides.reuse = request.reuse;
    overrides.no_audio = request.no_audio;
    overrides.no_mux = request.no_mux;
    arguments
}

/// `ParseInteger` (`std::from_chars`: an optional `-`, then digits).
fn parse_integer(text: &str) -> Option<i32> {
    if text.is_empty() || text.starts_with('+') {
        return None;
    }
    text.parse().ok()
}

/// `ParseSelectedFrames`: `first`, `middle`, `last` or frame indices,
/// comma-separated; sorted and deduplicated.
fn parse_selected_frames(text: &str, frames: i32) -> Result<Vec<i32>, String> {
    let mut result = text
        .split(',')
        .map(|item| match item {
            "first" => Ok(0),
            "middle" => Ok(frames / 2),
            "last" => Ok(frames - 1),
            _ => parse_integer(item)
                .ok_or_else(|| format!("invalid MiniMax H3 selected frame: {item}")),
        })
        .collect::<Result<Vec<i32>, String>>()?;
    result.sort_unstable();
    result.dedup();
    Ok(result)
}

/// `path` with `suffix` appended to its last component.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut text = OsString::from(path.as_os_str());
    text.push(suffix);
    PathBuf::from(text)
}

/// `ResolveVideoOptions`: applies the preset and the overrides and checks
/// the request, in Gufo's order and with its messages.
pub fn resolve_video_options(arguments: VideoArguments) -> Result<VideoCliOptions, String> {
    let VideoArguments { mut options, overrides } = arguments;
    let mut p =
        resolve_generation_preset(&overrides.preset).map_err(|error| error.message().to_owned())?;
    p.internal_width = overrides.width.unwrap_or(p.internal_width);
    p.internal_height = overrides.height.unwrap_or(p.internal_height);
    p.output_width = overrides.output_width.unwrap_or(p.output_width);
    p.output_height = overrides.output_height.unwrap_or(p.output_height);
    p.frames = overrides.frames.unwrap_or(p.frames);
    p.evaluations = overrides.steps.unwrap_or(p.evaluations);
    p.active_blocks = overrides.blocks.unwrap_or(p.active_blocks);
    p.reuse_interval = overrides.reuse.unwrap_or(p.reuse_interval);
    if overrides.kernel != "row-parallel" && overrides.kernel != "scalar" {
        return Err("--attention-kernel must be row-parallel or scalar".to_owned());
    }
    p.row_parallel_attention = overrides.kernel == "row-parallel";
    if overrides.no_audio {
        p.decode_audio = false;
    }
    if overrides.no_mux {
        p.mux = false;
    }
    if let Some(selected) = &overrides.selected_frames {
        p.selected_frames = parse_selected_frames(selected, p.frames)?;
    }
    options.request.parameters = p;
    let request = &options.request;
    if request.model_root.is_none() || request.prompt.is_empty() {
        return Err("MiniMax H3 video requires --model and a prompt".to_owned());
    }
    let parameters = &request.parameters;
    if !parameters.mux && request.frames_directory.is_none() {
        return Err("--no-mux requires --frames-dir".to_owned());
    }
    if !parameters.decode_audio && parameters.mux {
        return Err("--no-audio requires --no-mux".to_owned());
    }
    if parameters.mux && request.output_path.is_none() {
        return Err("the selected H3 preset requires --output".to_owned());
    }
    validate_generation_parameters(parameters).map_err(|error| error.message().to_owned())?;
    let report_base = if parameters.mux { &request.output_path } else { &request.frames_directory };
    let report_base = report_base.clone().unwrap_or_default();
    if options.parameters_path.as_os_str().is_empty() {
        options.parameters_path = with_suffix(&report_base, ".parameters.json");
    }
    if options.telemetry_path.as_os_str().is_empty() {
        options.telemetry_path = with_suffix(&report_base, ".telemetry.json");
    }
    Ok(options)
}

/// The message of an I/O error without Rust's `(os error N)` suffix.
fn describe_io(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.rfind(" (os error ") {
        Some(end) => text[..end].to_owned(),
        None => text,
    }
}

/// `WriteAtomic` of the reports: a staging sibling renamed over `path`.
fn write_atomic(path: &Path, contents: &str) -> Result<(), String> {
    static NONCE: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|error| {
            format!("cannot create H3 report directory: {}", describe_io(&error))
        })?;
    }
    let partial = with_suffix(
        path,
        &format!(".gufo-partial-{}-{}", std::process::id(), NONCE.fetch_add(1, Ordering::Relaxed)),
    );
    if std::fs::write(&partial, contents).is_err() {
        let _ = std::fs::remove_file(&partial);
        return Err("cannot write H3 report".to_owned());
    }
    std::fs::rename(&partial, path).map_err(|error| {
        let _ = std::fs::remove_file(&partial);
        format!("cannot publish H3 report: {}", describe_io(&error))
    })
}

/// Lowercase hex SHA-256 of the prompt (`PromptSha256`).
fn prompt_sha256(prompt: &str) -> String {
    Sha256::digest(prompt.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `RunVideo`: resolves and generates the video; returns the exit code and
/// whether the usage follows what it printed.
pub fn run(request: &Request) -> (i32, bool) {
    let options = match resolve_video_options(arguments(request)) {
        Ok(options) => options,
        Err(error) => {
            if error.is_empty() {
                return (0, true);
            }
            eprintln!("Error: {error}");
            return (2, true);
        }
    };
    let video = &options.request;
    let parameters_json =
        generation_parameters_json(&video.parameters, video.seed, &prompt_sha256(&video.prompt));
    if let Err(error) = write_atomic(&options.parameters_path, &parameters_json) {
        eprintln!("Error: {error}");
        return (1, false);
    }

    // Ctrl+C cancels the generation between its steps and exits with 130.
    // A handler that cannot be installed leaves Ctrl+C as it was, as Gufo's
    // guard does.
    let interrupted = Arc::new(AtomicBool::new(false));
    let handler =
        signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&interrupted)).ok();
    let model_root = video.model_root.clone().unwrap_or_default();
    let model = MinimaxH3::new(model_root);
    let cancelled = || interrupted.load(Ordering::Relaxed);
    let profile = options.profile;
    let mut progress = |phase: &str, completed: i32, total: i32| {
        if profile {
            eprintln!("h3: {phase} {completed}/{total}");
        }
    };
    let generated = model.generate(video, &cancelled, &mut progress);
    if let Some(handler) = handler {
        signal_hook::low_level::unregister(handler);
    }
    let telemetry = match generated {
        Ok(telemetry) => telemetry,
        Err(error) => {
            eprintln!("Error: {error}");
            return (if cancelled() { 130 } else { 1 }, false);
        }
    };
    let report = model.telemetry_json(&telemetry);
    if let Err(error) = write_atomic(&options.telemetry_path, &report) {
        eprintln!("Error: {error}");
        return (1, false);
    }
    if profile {
        eprint!("{report}");
    }
    (0, false)
}

/// Gufo's `tests/cli/video/video_test.cpp`: the arguments after the parser.
#[cfg(test)]
mod tests {
    use super::*;

    /// The arguments `gufo video --model /models/h3 [--output out.mp4] A
    /// fox` gives, after `edit`.
    fn resolve(
        edit: impl FnOnce(&mut VideoArguments),
        output: bool,
    ) -> Result<VideoCliOptions, String> {
        let mut arguments = default_video_arguments();
        arguments.options.request.model_root = Some(PathBuf::from("/models/h3"));
        arguments.options.request.prompt = "A fox".to_owned();
        if output {
            arguments.options.request.output_path = Some(PathBuf::from("out.mp4"));
        }
        edit(&mut arguments);
        resolve_video_options(arguments)
    }

    fn preset(name: &'static str) -> impl FnOnce(&mut VideoArguments) {
        move |arguments| arguments.overrides.preset = name.to_owned()
    }

    #[test]
    fn presets() {
        let options = resolve(preset("fast"), true).unwrap();
        let parameters = &options.request.parameters;
        assert_eq!(parameters.internal_width, 384);
        assert_eq!(parameters.output_width, 512);
        assert_eq!(parameters.evaluations, 19);
        assert_eq!(parameters.active_blocks, 45);
        assert_eq!(parameters.reuse_interval, 2);
        assert_eq!(options.request.seed, 42, "default seed");
        assert_eq!(options.parameters_path, Path::new("out.mp4.parameters.json"));
        assert_eq!(options.telemetry_path, Path::new("out.mp4.telemetry.json"));
        let report = MinimaxH3::new(PathBuf::new()).parameters_json(
            parameters,
            42,
            "df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169",
        );
        assert!(report.contains("gufo.minimax-h3-text-generation.v1"));
        assert!(report.contains("\"token_reduction\": false"));

        let aggressive = resolve(preset("aggressive"), true).unwrap().request.parameters;
        assert_eq!(
            (aggressive.internal_width, aggressive.active_blocks, aggressive.reuse_interval),
            (320, 40, 3)
        );
        let fullres = resolve(preset("exact-1344x768"), true).unwrap().request.parameters;
        assert_eq!(
            (fullres.internal_width, fullres.internal_height, fullres.frames, fullres.evaluations),
            (1344, 768, 124, 49)
        );
    }

    #[test]
    fn development_and_overrides() {
        let options = resolve(
            |arguments| {
                arguments.overrides.preset = "dev".to_owned();
                arguments.options.request.frames_directory = Some(PathBuf::from("frames"));
                arguments.options.request.seed = 123;
            },
            false,
        )
        .unwrap();
        let parameters = &options.request.parameters;
        assert!(!parameters.mux && !parameters.decode_audio);
        assert_eq!(parameters.selected_frames, [0, 11, 21]);
        assert_eq!(options.request.seed, 123);
        assert_eq!(options.parameters_path, Path::new("frames.parameters.json"));

        let options = resolve(
            |arguments| {
                arguments.overrides.preset = "dev".to_owned();
                arguments.options.request.frames_directory = Some(PathBuf::from("frames"));
                arguments.options.request.latents_directory = Some(PathBuf::from("latents"));
                arguments.overrides.width = Some(320);
                arguments.overrides.height = Some(320);
                arguments.overrides.steps = Some(7);
                arguments.overrides.blocks = Some(48);
                arguments.overrides.kernel = "scalar".to_owned();
            },
            false,
        )
        .unwrap();
        let parameters = &options.request.parameters;
        assert_eq!(parameters.internal_width, 320);
        assert_eq!(parameters.evaluations, 7);
        assert_eq!(parameters.active_blocks, 48);
        assert_eq!(options.request.latents_directory.as_deref(), Some(Path::new("latents")));
        assert!(!parameters.row_parallel_attention);
        let error = resolve(|arguments| arguments.overrides.kernel = "fast".to_owned(), true);
        assert_eq!(error.unwrap_err(), "--attention-kernel must be row-parallel or scalar");
    }

    #[test]
    fn selected_frames_and_failures() {
        let dev = |arguments: &mut VideoArguments| {
            arguments.overrides.preset = "dev".to_owned();
            arguments.options.request.frames_directory = Some(PathBuf::from("frames"));
        };
        let options = resolve(
            |arguments| {
                dev(arguments);
                arguments.overrides.selected_frames = Some("last,first,middle".to_owned());
            },
            false,
        )
        .unwrap();
        assert_eq!(options.request.parameters.selected_frames, [0, 11, 21]);

        let anchored = resolve(
            |arguments| {
                dev(arguments);
                arguments.options.request.first_frame_path = Some(PathBuf::from("input.png"));
            },
            false,
        )
        .unwrap();
        assert_eq!(anchored.request.first_frame_path.as_deref(), Some(Path::new("input.png")));
        assert_eq!(anchored.request.last_frame_path, None);

        let both = resolve(
            |arguments| {
                dev(arguments);
                arguments.options.request.first_frame_path = Some(PathBuf::from("a.png"));
                arguments.options.request.last_frame_path = Some(PathBuf::from("b.png"));
            },
            false,
        )
        .unwrap();
        assert_eq!(both.request.first_frame_path.as_deref(), Some(Path::new("a.png")));
        assert_eq!(both.request.last_frame_path.as_deref(), Some(Path::new("b.png")));

        assert_eq!(
            resolve(|arguments| arguments.overrides.no_audio = true, true).unwrap_err(),
            "--no-audio requires --no-mux"
        );
        let empty =
            resolve(|arguments| arguments.overrides.selected_frames = Some(String::new()), true);
        assert_eq!(empty.unwrap_err(), "invalid MiniMax H3 selected frame: ");
        let no_prompt = resolve(|arguments| arguments.options.request.prompt.clear(), true);
        assert_eq!(no_prompt.unwrap_err(), "MiniMax H3 video requires --model and a prompt");
    }

    /// The checks before validation, which need no geometry.
    #[test]
    fn checks_in_gufos_order() {
        let error = |edit: fn(&mut VideoArguments), output| resolve(edit, output).unwrap_err();
        assert_eq!(
            error(|arguments| arguments.overrides.preset = "turbo".to_owned(), true),
            "unknown MiniMax H3 preset; expected exact, exact-1344x768, fast, aggressive, or dev"
        );
        assert_eq!(
            error(|arguments| arguments.options.request.model_root = None, true),
            "MiniMax H3 video requires --model and a prompt"
        );
        assert_eq!(
            error(|arguments| arguments.overrides.no_mux = true, true),
            "--no-mux requires --frames-dir"
        );
        assert_eq!(error(|_| {}, false), "the selected H3 preset requires --output");
        assert_eq!(
            error(|arguments| arguments.overrides.steps = Some(1), true),
            "invalid MiniMax H3 generation parameters"
        );
        assert_eq!(
            error(|arguments| arguments.overrides.selected_frames = Some("1,+2".to_owned()), true),
            "invalid MiniMax H3 selected frame: +2"
        );
        assert_eq!(parse_selected_frames("middle,-1,5,5", 22).unwrap(), [-1, 5, 11]);
    }

    #[test]
    fn the_command_line_becomes_the_arguments() {
        let request = Request {
            model: b"/models/h3".to_vec(),
            preset: b"dev".to_vec(),
            seed: 7,
            kernel: b"scalar".to_vec(),
            frames_dir: b"frames".to_vec(),
            manifest: Some(b"manifest.json".to_vec()),
            steps: Some(5),
            selected_frames: Some(b"first".to_vec()),
            report: b"report.json".to_vec(),
            prompt: b"A fox".to_vec(),
            profile: true,
            ..Request::default()
        };
        let arguments = arguments(&request);
        let video = &arguments.options.request;
        assert_eq!(video.model_root.as_deref(), Some(Path::new("/models/h3")));
        assert_eq!(video.output_path, None);
        assert_eq!(video.source_manifest.as_deref(), Some(Path::new("manifest.json")));
        assert_eq!((video.seed, video.prompt.as_str()), (7, "A fox"));
        assert_eq!(arguments.options.telemetry_path, Path::new("report.json"));
        assert!(arguments.options.parameters_path.as_os_str().is_empty());
        assert!(arguments.options.profile);
        assert_eq!(arguments.overrides.preset, "dev");
        assert_eq!(arguments.overrides.kernel, "scalar");
        assert_eq!(arguments.overrides.steps, Some(5));
        assert_eq!(arguments.overrides.selected_frames.as_deref(), Some("first"));
        let defaults = default_video_arguments();
        assert_eq!(defaults.options.request.seed, 42);
        assert_eq!(defaults.options.request.source_manifest, None);
        assert_eq!(defaults.overrides.preset, "exact");
    }

    #[test]
    fn reports_are_published_atomically() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("nested/out.mp4.parameters.json");
        write_atomic(&target, "{}\n").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "{}\n");
        let entries = std::fs::read_dir(target.parent().unwrap()).unwrap().count();
        assert_eq!(entries, 1, "a staging file was left behind");
        assert_eq!(
            prompt_sha256("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
