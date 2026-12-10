//! MP4 output through the `ffmpeg` and `ffprobe` executables (Gufo
//! v0.40.0's `src/platform/os/process_posix.cpp`: `RunMediaMux`,
//! `RunCapture`, `PartialMediaPath`, `FfmpegProgram`, `FfprobeProgram`).
//!
//! Gufo has no muxer of its own and encodes nothing in process: it starts the
//! `ffmpeg` program with rawvideo RGB24 on its standard input and
//! interleaved F32 PCM on a second pipe (`pipe:N`), streams both
//! concurrently in bounded chunks with cancellable non-blocking writes, and
//! checks the result with `ffprobe`. This module does the same with
//! `std::process`; no FFmpeg library is loaded for it.
//!
//! The second pipe reaches the child at its own descriptor number: the read
//! end is created close-on-exec, and only the forked child clears that flag
//! before `exec` (`pre_exec`, this module's one `unsafe`), so concurrent
//! spawns elsewhere in the process never inherit it and the number cannot
//! collide with a descriptor of `std`'s own spawn machinery.

use std::ffi::{OsStr, OsString};
use std::io::{self, Read as _};
use std::os::fd::{AsFd, AsRawFd as _};
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

use rustix::event::{PollFd, PollFlags, Timespec};
use rustix::io::{Errno, FdFlags};
use rustix::process::{Pid, Signal};

/// Bytes of one video write (`kIoChunkBytes`).
const IO_CHUNK_BYTES: usize = 4 << 20;
/// Samples per channel of one interleaved audio chunk (`kAudioChunkSamples`).
pub const AUDIO_CHUNK_SAMPLES: usize = 4096;
/// The most `ffprobe` output [`run_capture`] keeps.
const CAPTURE_LIMIT: usize = 1 << 20;
/// How long a writer waits for a full pipe before it checks cancellation
/// again (Gufo's `poll` timeout). Only a writer blocked on `ffmpeg` waits.
const WRITE_POLL: Timespec = Timespec { tv_sec: 0, tv_nsec: 50_000_000 };

/// The executables (`FfmpegProgram`, `FfprobeProgram`): searched on `PATH`
/// unless they name a path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Programs {
    pub ffmpeg: OsString,
    pub ffprobe: OsString,
}

impl Programs {
    /// `GUFO_FFMPEG` and `GUFO_FFPROBE` when set and not empty, else `ffmpeg`
    /// and `ffprobe`.
    pub fn from_env() -> Self {
        let program = |variable: &str, default: &str| {
            std::env::var_os(variable)
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| OsString::from(default))
        };
        Self {
            ffmpeg: program("GUFO_FFMPEG", "ffmpeg"),
            ffprobe: program("GUFO_FFPROBE", "ffprobe"),
        }
    }
}

/// `PartialMediaPath`: a sibling of `destination` unique to this process
/// and call, `<name>.gufo-partial-<pid>-<n>.mp4`.
pub fn partial_path(destination: &Path) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let mut name = destination.file_name().map(OsStr::to_os_string).unwrap_or_default();
    name.push(format!(
        ".gufo-partial-{}-{}.mp4",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    destination.with_file_name(name)
}

/// What [`run_mux`] streamed (`MuxProcessTelemetry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuxTelemetry {
    pub video_bytes: u64,
    pub audio_bytes: u64,
    pub maximum_audio_staging_bytes: usize,
    /// The child's exit status; -1 before it exited or when a signal ended
    /// it.
    pub child_status: i32,
    pub cancelled: bool,
}

impl Default for MuxTelemetry {
    fn default() -> Self {
        Self {
            video_bytes: 0,
            audio_bytes: 0,
            maximum_audio_staging_bytes: 0,
            child_status: -1,
            cancelled: false,
        }
    }
}

/// The streams of one MP4: `rgb24` frame-major, row-major interleaved RGB24
/// frames of `input_width · input_height`, scaled to the output size with
/// Lanczos; `channel_major_pcm` holds `channels` runs of `samples` F32
/// samples.
#[derive(Debug, Clone, Copy)]
pub struct MuxInput<'a> {
    pub rgb24: &'a [u8],
    pub frame_count: i32,
    pub input_width: i32,
    pub input_height: i32,
    pub output_width: i32,
    pub output_height: i32,
    pub fps: i32,
    pub channel_major_pcm: &'a [f32],
    pub samples: i32,
    pub channels: i32,
    pub sample_rate: i32,
}

/// `strerror(errno)`: the message of an OS error without Rust's
/// `(os error N)` suffix, as Gufo prints it.
fn describe(error: &io::Error) -> String {
    let text = error.to_string();
    match text.rfind(" (os error ") {
        Some(end) => text[..end].to_owned(),
        None => text,
    }
}

fn describe_errno(errno: Errno) -> String {
    describe(&io::Error::from(errno))
}

/// Sends SIGTERM to `child`, as Gufo's `kill(child, SIGTERM)`; a child that
/// already exited is not an error.
fn terminate(child: &Child) {
    let _ = rustix::process::kill_process(Pid::from_child(child), Signal::TERM);
}

/// `RunCapture`: runs `program` (searched on `PATH`) with `arguments`,
/// sharing standard input and error, and returns up to 1 MiB of its
/// standard output. Fails when it cannot start or exits nonzero.
pub fn run_capture(program: &OsStr, arguments: &[&OsStr]) -> Result<String, String> {
    let shown = program.to_string_lossy();
    let mut child = Command::new(program)
        .args(arguments)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|error| format!("cannot start {shown}: {}", describe(&error)))?;
    let mut stdout = child.stdout.take().expect("piped standard output");
    let mut output = Vec::new();
    let mut buffer = [0_u8; 4096];
    loop {
        let amount = match stdout.read(&mut buffer) {
            Ok(amount) => amount,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => 0,
        };
        if amount == 0 {
            break;
        }
        if output.len() + amount > CAPTURE_LIMIT {
            drop(stdout);
            terminate(&child);
            let _ = child.wait();
            return Err("media inspection output exceeded 1 MiB".to_owned());
        }
        output.extend_from_slice(&buffer[..amount]);
    }
    drop(stdout);
    let status = child
        .wait()
        .map_err(|error| format!("cannot wait for media process: {}", describe(&error)))?;
    match status.code() {
        Some(0) => Ok(String::from_utf8_lossy(&output).into_owned()),
        code => Err(format!("{shown} exited with status {}", code.unwrap_or(-1))),
    }
}

/// `CancellableWrite`: one write of `data` to the non-blocking `fd`; while
/// the pipe is full it waits up to [`WRITE_POLL`] at a time and stops once
/// `stop` is set or the caller cancels.
fn cancellable_write(
    fd: impl AsFd,
    data: &[u8],
    is_cancelled: &(dyn Fn() -> bool + Sync),
    stop: &AtomicBool,
) -> Result<usize, Errno> {
    let fd = fd.as_fd();
    while !stop.load(Ordering::Acquire) && !is_cancelled() {
        match rustix::io::write(fd, data) {
            Ok(amount) => return Ok(amount),
            Err(Errno::INTR) => continue,
            Err(Errno::AGAIN) => {}
            Err(errno) => return Err(errno),
        }
        let mut readiness = [PollFd::new(&fd, PollFlags::OUT)];
        match rustix::event::poll(&mut readiness, Some(&WRITE_POLL)) {
            Ok(ready) if ready > 0 => {
                if readiness[0]
                    .revents()
                    .intersects(PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL)
                {
                    return Err(Errno::PIPE);
                }
            }
            Ok(_) | Err(Errno::INTR) => {}
            Err(errno) => return Err(errno),
        }
    }
    Err(Errno::CANCELED)
}

/// Writes `data` in chunks of at most `chunk` bytes until all is written or
/// a writer stops; returns the bytes written. A failure that is not a
/// cancellation or the other writer's stop is stored in `failure`.
fn stream(
    fd: impl AsFd,
    data: &[u8],
    chunk: usize,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    stop: &AtomicBool,
    failure: &AtomicI32,
) -> u64 {
    let fd = fd.as_fd();
    let mut cursor = data;
    let mut written = 0_u64;
    while !cursor.is_empty() && !stop.load(Ordering::Acquire) {
        let request = cursor.len().min(chunk);
        match cancellable_write(fd, &cursor[..request], is_cancelled, stop) {
            Ok(amount) if amount > 0 => {
                cursor = &cursor[amount..];
                written += amount as u64;
            }
            result => {
                if !is_cancelled() && !stop.load(Ordering::Acquire) {
                    let errno = match result {
                        Err(errno) => errno.raw_os_error(),
                        Ok(_) => Errno::IO.raw_os_error(),
                    };
                    failure.store(errno, Ordering::Release);
                }
                stop.store(true, Ordering::Release);
                break;
            }
        }
    }
    written
}

/// The command line of the muxer, after the program name.
fn mux_arguments(input: &MuxInput<'_>, audio_fd: i32, destination: &Path) -> Vec<OsString> {
    let text = |value: String| OsString::from(value);
    let mut arguments: Vec<OsString> =
        ["-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size"]
            .iter()
            .map(OsString::from)
            .collect();
    arguments.push(text(format!("{}x{}", input.input_width, input.input_height)));
    arguments.push("-framerate".into());
    arguments.push(text(input.fps.to_string()));
    arguments.extend(["-i", "pipe:0", "-f", "f32le", "-ar"].map(OsString::from));
    arguments.push(text(input.sample_rate.to_string()));
    arguments.push("-ac".into());
    arguments.push(text(input.channels.to_string()));
    arguments.push("-i".into());
    arguments.push(text(format!("pipe:{audio_fd}")));
    arguments.extend(["-map", "0:v:0", "-map", "1:a:0", "-vf"].map(OsString::from));
    arguments.push(text(format!(
        "scale={}:{}:flags=lanczos,setsar=1",
        input.output_width, input.output_height
    )));
    arguments.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ]
        .map(OsString::from),
    );
    arguments.push(destination.as_os_str().to_os_string());
    arguments
}

/// `RunMediaMux`: encodes `input` into `destination` (H.264 `yuv420p`, CRF
/// 18, AAC 192 kb/s, `+faststart`) with `programs.ffmpeg`. Both streams are
/// written concurrently in bounded chunks: the video straight from
/// `input.rgb24`, the audio interleaved through one staging buffer of
/// [`AUDIO_CHUNK_SAMPLES`] frames. `is_cancelled` is polled between writes
/// and while a pipe is full; cancellation terminates the child. On every
/// failure `destination` is removed; `telemetry` holds what was streamed.
pub fn run_mux(
    programs: &Programs,
    destination: &Path,
    input: &MuxInput<'_>,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    telemetry: &mut MuxTelemetry,
) -> Result<(), String> {
    *telemetry = MuxTelemetry::default();
    let remove_destination = || {
        let _ = std::fs::remove_file(destination);
    };
    let frame_bytes = input.input_width.max(0) as u64 * input.input_height.max(0) as u64 * 3;
    let video_bytes = input.frame_count.max(0) as u64 * frame_bytes;
    let samples = input.samples.max(0) as usize;
    let channels = input.channels.max(0) as usize;
    let audio_elements = samples as u64 * channels as u64;
    if input.rgb24.len() as u64 != video_bytes
        || input.channel_major_pcm.len() as u64 != audio_elements
    {
        return Err("FFmpeg media streams do not match their geometry".to_owned());
    }

    let pipes = io::pipe().and_then(|video| io::pipe().map(|audio| (video, audio)));
    let ((video_reader, video_writer), (audio_reader, audio_writer)) =
        pipes.map_err(|error| format!("cannot create FFmpeg media pipes: {}", describe(&error)))?;
    let audio_reader = Arc::new(audio_reader);
    let audio_fd = audio_reader.as_raw_fd();
    let spawned = {
        let mut command = Command::new(&programs.ffmpeg);
        command
            .arg0("ffmpeg")
            .args(mux_arguments(input, audio_fd, destination))
            .stdin(Stdio::from(video_reader));
        let inherited = Arc::clone(&audio_reader);
        // SAFETY: the closure runs in the forked child before `exec` and only
        // makes one `fcntl(F_SETFD)` system call on a descriptor the parent
        // keeps open across the spawn (`inherited` holds it): no allocation,
        // no lock, async-signal-safe as `pre_exec` requires. It clears
        // close-on-exec in the child alone, so the audio pipe's read end
        // reaches `ffmpeg` as `pipe:<audio_fd>` and no other child.
        unsafe {
            command.pre_exec(move || {
                rustix::io::fcntl_setfd(&*inherited, FdFlags::empty()).map_err(io::Error::from)
            });
        }
        command.spawn()
    };
    drop(audio_reader);
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            remove_destination();
            return Err(format!("cannot start FFmpeg: {}", describe(&error)));
        }
    };
    if let Err(errno) = rustix::io::ioctl_fionbio(&video_writer, true)
        .and_then(|()| rustix::io::ioctl_fionbio(&audio_writer, true))
    {
        drop((video_writer, audio_writer));
        terminate(&child);
        let _ = child.wait();
        remove_destination();
        return Err(format!("cannot configure FFmpeg media pipe: {}", describe_errno(errno)));
    }

    let stop = AtomicBool::new(false);
    let video_error = AtomicI32::new(0);
    let audio_error = AtomicI32::new(0);
    let staging_samples = AUDIO_CHUNK_SAMPLES * channels;
    let maximum_audio_staging = staging_samples * size_of::<f32>();
    let (written_video, written_audio) = std::thread::scope(|scope| {
        let video = scope.spawn(|| {
            let writer = video_writer;
            if is_cancelled() {
                stop.store(true, Ordering::Release);
                return 0;
            }
            stream(&writer, input.rgb24, IO_CHUNK_BYTES, is_cancelled, &stop, &video_error)
        });
        let audio = scope.spawn(|| {
            let writer = audio_writer;
            // The interleaved chunk as the little-endian bytes `f32le` reads.
            let mut interleaved = vec![[0_u8; 4]; staging_samples];
            let mut written = 0_u64;
            let mut offset = 0;
            while offset < samples && !stop.load(Ordering::Acquire) {
                if is_cancelled() {
                    stop.store(true, Ordering::Release);
                    break;
                }
                let chunk = AUDIO_CHUNK_SAMPLES.min(samples - offset);
                for sample in 0..chunk {
                    for channel in 0..channels {
                        interleaved[sample * channels + channel] = input.channel_major_pcm
                            [channel * samples + offset + sample]
                            .to_le_bytes();
                    }
                }
                let bytes = interleaved[..chunk * channels].as_flattened();
                written += stream(&writer, bytes, bytes.len(), is_cancelled, &stop, &audio_error);
                offset += chunk;
            }
            written
        });
        (video.join().unwrap_or(0), audio.join().unwrap_or(0))
    });

    let cancelled = is_cancelled();
    if stop.load(Ordering::Acquire) || cancelled {
        terminate(&child);
    }
    let waited = child.wait();
    telemetry.video_bytes = written_video;
    telemetry.audio_bytes = written_audio;
    telemetry.maximum_audio_staging_bytes = maximum_audio_staging;
    telemetry.child_status = waited.as_ref().ok().and_then(|status| status.code()).unwrap_or(-1);
    telemetry.cancelled = cancelled;
    let status = match waited {
        Ok(status) => status,
        Err(error) => {
            remove_destination();
            return Err(format!("cannot wait for media process: {}", describe(&error)));
        }
    };
    if cancelled {
        remove_destination();
        return Err("MiniMax H3 media mux cancelled".to_owned());
    }
    let writer_error = match video_error.load(Ordering::Acquire) {
        0 => audio_error.load(Ordering::Acquire),
        errno => errno,
    };
    if writer_error != 0 {
        remove_destination();
        return Err(format!(
            "cannot stream generated media to FFmpeg: {}",
            describe(&io::Error::from_raw_os_error(writer_error))
        ));
    }
    if status.code() != Some(0) {
        remove_destination();
        return Err(format!("FFmpeg exited with status {}", status.code().unwrap_or(-1)));
    }
    if written_video != video_bytes || written_audio != audio_elements * 4 {
        remove_destination();
        return Err("FFmpeg media streams ended before all bytes were sent".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_paths_are_unique_siblings() {
        let first = partial_path(Path::new("/videos/out.mp4"));
        let second = partial_path(Path::new("/videos/out.mp4"));
        assert_ne!(first, second);
        assert_eq!(first.parent(), Some(Path::new("/videos")));
        let name = first.file_name().unwrap().to_string_lossy().into_owned();
        let prefix = format!("out.mp4.gufo-partial-{}-", std::process::id());
        assert!(name.starts_with(&prefix) && name.ends_with(".mp4"), "{name}");
        let relative = partial_path(Path::new("out.mp4"));
        assert_eq!(relative.parent(), Some(Path::new("")));
    }

    #[test]
    fn the_command_line_is_gufos() {
        let input = MuxInput {
            rgb24: &[],
            frame_count: 22,
            input_width: 32,
            input_height: 16,
            output_width: 64,
            output_height: 48,
            fps: 24,
            channel_major_pcm: &[],
            samples: 29_600,
            channels: 2,
            sample_rate: 32_000,
        };
        let arguments = mux_arguments(&input, 7, Path::new("out.mp4"));
        let arguments: Vec<_> = arguments.iter().map(|value| value.to_str().unwrap()).collect();
        assert_eq!(
            arguments.join(" "),
            "-y -loglevel error -f rawvideo -pixel_format rgb24 -video_size 32x16 -framerate 24 \
             -i pipe:0 -f f32le -ar 32000 -ac 2 -i pipe:7 -map 0:v:0 -map 1:a:0 -vf \
             scale=64:48:flags=lanczos,setsar=1 -c:v libx264 -preset fast -crf 18 -pix_fmt \
             yuv420p -c:a aac -b:a 192k -movflags +faststart out.mp4"
        );
    }

    #[test]
    fn captures_stdout_and_reports_failures() {
        let echo = run_capture(OsStr::new("echo"), &[OsStr::new("codec_name=h264")]).unwrap();
        assert_eq!(echo, "codec_name=h264\n");
        let failed = run_capture(OsStr::new("false"), &[]).unwrap_err();
        assert_eq!(failed, "false exited with status 1");
        let missing = run_capture(OsStr::new("/nonexistent/gufo-ffprobe"), &[]).unwrap_err();
        assert_eq!(missing, "cannot start /nonexistent/gufo-ffprobe: No such file or directory");
    }

    #[test]
    fn os_errors_read_as_strerror() {
        assert_eq!(describe(&io::Error::from_raw_os_error(32)), "Broken pipe");
        assert_eq!(describe_errno(Errno::CANCELED), "Operation canceled");
    }
}
