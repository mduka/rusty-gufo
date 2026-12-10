//! The MP4 delivery: frame-major RGB24 and channel-major F32 PCM muxed by the
//! `ffmpeg` executable (`gufo_ffmpeg::mux`, in bounded chunks, cancellable)
//! into a partial file that is renamed once the delivery contract holds
//! (H.264 and AAC, size, 24 fps, channels and rate, durations, an A/V offset
//! of at most 0.075 s, checked with `ffprobe`).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/media.cpp` and
//! `media.hpp`; the child processes of `src/platform/os/process_posix.cpp`
//! (`RunMediaMux`, `RunCapture`) go to `gufo-ffmpeg`.

use std::ffi::OsStr;
use std::path::Path;

use gufo_ffmpeg::mux::{self, MuxInput, MuxTelemetry, Programs};

use crate::runtime::{CancelCheck, Error, Result};

/// `MediaMuxTelemetry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaMuxTelemetry {
    pub video_bytes: u64,
    pub audio_bytes: u64,
    pub maximum_audio_staging_bytes: usize,
    /// The muxer's exit status; -1 before it ran.
    pub child_status: i32,
    pub cancelled: bool,
}

impl Default for MediaMuxTelemetry {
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

/// The stream facts `ffprobe` reports (`MediaProbe`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaProbe {
    pub video_codec: String,
    pub width: i32,
    pub height: i32,
    pub video_frame_rate: f64,
    pub video_start_seconds: f64,
    pub video_duration_seconds: f64,
    pub audio_codec: String,
    pub audio_channels: i32,
    pub audio_sample_rate: i32,
    pub audio_start_seconds: f64,
    pub audio_duration_seconds: f64,
}

/// `MediaVideoOptions`: the frames' size, the delivered size (scaled with
/// Lanczos) and the frame rate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MediaVideoOptions {
    pub input_width: i32,
    pub input_height: i32,
    pub output_width: i32,
    pub output_height: i32,
    pub fps: i32,
}

impl MediaVideoOptions {
    /// Frames delivered at their own size (Gufo's overload with `width`,
    /// `height` and `fps`).
    pub fn unscaled(width: i32, height: i32, fps: i32) -> Self {
        Self {
            input_width: width,
            input_height: height,
            output_width: width,
            output_height: height,
            fps,
        }
    }
}

/// `WriteSynchronizedMp4`: `rgb24` is frame-major, row-major, interleaved
/// RGB24, `channel_major_pcm` channel-major f32; both streams are written
/// concurrently in bounded chunks, without a second complete buffer or a
/// temporary media file. The programs are `GUFO_FFMPEG` and `GUFO_FFPROBE`,
/// else `ffmpeg` and `ffprobe` on `PATH`.
#[allow(clippy::too_many_arguments)]
pub fn write_synchronized_mp4(
    path: &Path,
    rgb24: &[u8],
    frame_count: i32,
    video: &MediaVideoOptions,
    channel_major_pcm: &[f32],
    samples: i32,
    channels: i32,
    sample_rate: i32,
    cancel: CancelCheck<'_>,
    telemetry: &mut MediaMuxTelemetry,
) -> Result<()> {
    write_synchronized_mp4_with(
        &Programs::from_env(),
        path,
        rgb24,
        frame_count,
        video,
        channel_major_pcm,
        samples,
        channels,
        sample_rate,
        cancel,
        telemetry,
    )
}

/// [`write_synchronized_mp4`] with the `ffmpeg` and `ffprobe` programs
/// given, where Gufo reads them from the environment on each call.
#[allow(clippy::too_many_arguments)]
pub fn write_synchronized_mp4_with(
    programs: &Programs,
    path: &Path,
    rgb24: &[u8],
    frame_count: i32,
    video: &MediaVideoOptions,
    channel_major_pcm: &[f32],
    samples: i32,
    channels: i32,
    sample_rate: i32,
    cancel: CancelCheck<'_>,
    telemetry: &mut MediaMuxTelemetry,
) -> Result<()> {
    if path.as_os_str().is_empty()
        || frame_count <= 0
        || video.input_width <= 0
        || video.input_height <= 0
        || video.output_width <= 0
        || video.output_height <= 0
        || video.fps <= 0
        || samples <= 0
        || channels <= 0
        || sample_rate <= 0
    {
        return Err(Error::invalid("invalid MiniMax H3 media multiplexing arguments"));
    }
    let partial = mux::partial_path(path);
    let _ = std::fs::remove_file(&partial);
    let input = MuxInput {
        rgb24,
        frame_count,
        input_width: video.input_width,
        input_height: video.input_height,
        output_width: video.output_width,
        output_height: video.output_height,
        fps: video.fps,
        channel_major_pcm,
        samples,
        channels,
        sample_rate,
    };
    let is_cancelled = || cancel.is_cancelled();
    let mut mux_telemetry = MuxTelemetry::default();
    let muxed = mux::run_mux(programs, &partial, &input, &is_cancelled, &mut mux_telemetry);
    *telemetry = MediaMuxTelemetry {
        video_bytes: mux_telemetry.video_bytes,
        audio_bytes: mux_telemetry.audio_bytes,
        maximum_audio_staging_bytes: mux_telemetry.maximum_audio_staging_bytes,
        child_status: mux_telemetry.child_status,
        cancelled: mux_telemetry.cancelled,
    };
    if let Err(message) = muxed {
        let _ = std::fs::remove_file(&partial);
        return Err(Error::runtime(message));
    }

    let probe = match probe_media_file_with(programs, &partial) {
        Ok(probe) => probe,
        Err(error) => {
            let _ = std::fs::remove_file(&partial);
            return Err(error);
        }
    };
    let fps = f64::from(video.fps);
    let rate = f64::from(sample_rate);
    let expected_video_duration = f64::from(frame_count) / fps;
    let expected_audio_duration = f64::from(samples) / rate;
    if probe.video_codec != "h264"
        || probe.audio_codec != "aac"
        || probe.width != video.output_width
        || probe.height != video.output_height
        || (probe.video_frame_rate - fps).abs() > 1.0e-6
        || probe.audio_channels != channels
        || probe.audio_sample_rate != sample_rate
        || (probe.video_start_seconds - probe.audio_start_seconds).abs() > 1.0 / rate
        || (probe.video_duration_seconds - expected_video_duration).abs() > 1.0 / fps
        || (probe.audio_duration_seconds - expected_audio_duration).abs() > 2048.0 / rate
        || (probe.video_duration_seconds - probe.audio_duration_seconds).abs() > 0.075
    {
        let _ = std::fs::remove_file(&partial);
        return Err(Error::runtime("generated MiniMax H3 media violates the delivery contract"));
    }
    if let Err(error) = std::fs::rename(&partial, path) {
        let _ = std::fs::remove_file(&partial);
        return Err(Error::runtime(format!(
            "cannot publish generated media: {}",
            describe_io(&error)
        )));
    }
    Ok(())
}

/// The message of an I/O error without Rust's `(os error N)` suffix, as
/// `std::error_code::message()` reads.
fn describe_io(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.rfind(" (os error ") {
        Some(end) => text[..end].to_owned(),
        None => text,
    }
}

/// `ProbeMediaFile`.
pub fn probe_media_file(path: &Path) -> Result<MediaProbe> {
    probe_media_file_with(&Programs::from_env(), path)
}

/// [`probe_media_file`] with the `ffprobe` program given.
pub fn probe_media_file_with(programs: &Programs, path: &Path) -> Result<MediaProbe> {
    if path.as_os_str().is_empty() {
        return Err(Error::invalid("invalid MiniMax H3 media probe arguments"));
    }
    let capture = |stream: &str, entries: &str| {
        let arguments = [
            OsStr::new("-v"),
            OsStr::new("error"),
            OsStr::new("-select_streams"),
            OsStr::new(stream),
            OsStr::new("-show_entries"),
            OsStr::new(entries),
            OsStr::new("-of"),
            OsStr::new("default=noprint_wrappers=1"),
            path.as_os_str(),
        ];
        mux::run_capture(&programs.ffprobe, &arguments).map_err(Error::runtime)
    };
    let mut probe = MediaProbe::default();
    let video_output =
        capture("v:0", "stream=codec_name,width,height,r_frame_rate,start_time,duration")?;
    let video = parse_key_values(&video_output);
    let parsed_video = (|| {
        let codec = find_value(&video, "codec_name")?;
        probe.width = parse_integer(find_value(&video, "width")?)?;
        probe.height = parse_integer(find_value(&video, "height")?)?;
        probe.video_frame_rate = parse_rate(find_value(&video, "r_frame_rate")?)?;
        probe.video_start_seconds = parse_double(find_value(&video, "start_time")?)?;
        probe.video_duration_seconds = parse_double(find_value(&video, "duration")?)?;
        probe.video_codec = codec.to_owned();
        Some(())
    })();
    if parsed_video.is_none() {
        return Err(Error::runtime("FFprobe returned malformed MiniMax H3 video metadata"));
    }

    let audio_output =
        capture("a:0", "stream=codec_name,channels,sample_rate,start_time,duration")?;
    let audio = parse_key_values(&audio_output);
    let parsed_audio = (|| {
        let codec = find_value(&audio, "codec_name")?;
        probe.audio_channels = parse_integer(find_value(&audio, "channels")?)?;
        probe.audio_sample_rate = parse_integer(find_value(&audio, "sample_rate")?)?;
        probe.audio_start_seconds = parse_double(find_value(&audio, "start_time")?)?;
        probe.audio_duration_seconds = parse_double(find_value(&audio, "duration")?)?;
        probe.audio_codec = codec.to_owned();
        Some(())
    })();
    if parsed_audio.is_none() {
        return Err(Error::runtime("FFprobe returned malformed MiniMax H3 audio metadata"));
    }
    Ok(probe)
}

/// `Trim`: spaces, tabs, carriage returns and newlines.
fn trim(value: &str) -> &str {
    value.trim_matches([' ', '\t', '\r', '\n'])
}

/// `ParseKeyValues`: `key=value` lines, trimmed, in order.
fn parse_key_values(output: &str) -> Vec<(&str, &str)> {
    output
        .split('\n')
        .map(trim)
        .filter(|line| !line.is_empty())
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| (trim(key), trim(value)))
        .collect()
}

/// `FindValue`: the first entry of `key`.
fn find_value<'a>(entries: &[(&str, &'a str)], key: &str) -> Option<&'a str> {
    entries.iter().find(|(name, _)| *name == key).map(|(_, value)| *value)
}

/// `ParseInteger` (`std::from_chars`: an optional `-`, then digits).
fn parse_integer(text: &str) -> Option<i32> {
    if text.is_empty() || text.starts_with('+') {
        return None;
    }
    text.parse().ok()
}

/// `ParseDouble`: empty and `N/A` read as 0; otherwise a finite number in
/// `std::from_chars`'s general form.
fn parse_double(text: &str) -> Option<f64> {
    if text.is_empty() || text == "N/A" {
        return Some(0.0);
    }
    if text.starts_with('+') {
        return None;
    }
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

/// `ParseRate`: `numerator/denominator` or a plain number.
fn parse_rate(text: &str) -> Option<f64> {
    let Some((numerator, denominator)) = text.split_once('/') else {
        return parse_double(text);
    };
    let numerator = parse_double(numerator)?;
    let denominator = parse_double(denominator)?;
    if denominator == 0.0 {
        return None;
    }
    Some(numerator / denominator).filter(|rate| rate.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_values_are_trimmed_lines() {
        let entries = parse_key_values("codec_name=h264\r\n width = 64 \n\nnoise\nduration=N/A\n");
        assert_eq!(entries, [("codec_name", "h264"), ("width", "64"), ("duration", "N/A")]);
        assert_eq!(find_value(&entries, "width"), Some("64"));
        assert_eq!(find_value(&entries, "height"), None);
    }

    #[test]
    fn numbers_parse_as_from_chars() {
        assert_eq!(parse_integer("48"), Some(48));
        assert_eq!(parse_integer("-2"), Some(-2));
        assert_eq!(parse_integer("+2"), None);
        assert_eq!(parse_integer("4x"), None);
        assert_eq!(parse_double("N/A"), Some(0.0));
        assert_eq!(parse_double(""), Some(0.0));
        assert_eq!(parse_double("0.916667"), Some(0.916667));
        assert_eq!(parse_double("inf"), None);
        assert_eq!(parse_rate("24/1"), Some(24.0));
        assert_eq!(parse_rate("24000/1001"), Some(24000.0 / 1001.0));
        assert_eq!(parse_rate("24/0"), None);
        assert_eq!(parse_rate("25"), Some(25.0));
    }
}
