//! The playback buffers a streamed TTS reports to the arbiter.
//!
//! A client plays streamed audio as it arrives: every chunk fills its
//! buffer by the chunk's duration, playback drains it at one second per
//! second, and an empty buffer is a gap. The model follows one buffer per
//! stream, assuming playback starts with the stream's first chunk; it says
//! nothing about pressure, which the arbiter derives from it.
//!
//! A model that batches requests streams several at once, each to its own
//! client. The report is then the least buffer among the running streams,
//! so a stream that falls behind keeps text generation throttled while the
//! others are well ahead; a sum would overstate the buffer by about the
//! number of streams. A stream that begins while no other runs continues
//! the buffer the last stream left: a client that plays sentences back to
//! back still holds that audio.

use std::sync::Mutex;
use std::time::Instant;

/// One modelled buffer.
#[derive(Debug, Default, Clone, Copy)]
struct Buffer {
    /// Seconds buffered at `updated`.
    buffered: f64,
    updated: Option<Instant>,
}

impl Buffer {
    /// The buffer at `now`: what was buffered less the playback since.
    fn at(&self, now: Instant) -> f64 {
        self.updated.map_or(0.0, |updated| {
            (self.buffered - now.saturating_duration_since(updated).as_secs_f64()).max(0.0)
        })
    }

    fn add(&mut self, seconds: f64, now: Instant) {
        self.buffered = self.at(now) + seconds;
        self.updated = Some(now);
    }
}

#[derive(Debug, Default)]
struct State {
    /// The running streams by id.
    streams: Vec<(u64, Buffer)>,
    next_id: u64,
    /// What the last stream to end left.
    left: Buffer,
    /// Seconds of audio streamed so far.
    audio: f64,
}

/// What a streamed TTS reports: whether it synthesizes, the modelled
/// buffer (the least of the running streams') and the audio streamed so
/// far.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaybackSnapshot {
    pub active: bool,
    pub buffer_s: f64,
    pub audio_s: f64,
}

#[derive(Debug, Default)]
pub struct PlaybackBuffer {
    state: Mutex<State>,
}

/// A running streamed synthesis; dropping it ends the stream.
#[derive(Debug)]
pub struct PlaybackStream<'a> {
    buffer: &'a PlaybackBuffer,
    id: u64,
}

impl PlaybackBuffer {
    /// A streamed synthesis starts: with the buffer the last stream left
    /// when no other runs, otherwise empty.
    pub fn begin(&self) -> PlaybackStream<'_> {
        let mut state = self.lock();
        let id = state.next_id;
        state.next_id += 1;
        let start = if state.streams.is_empty() { state.left } else { Buffer::default() };
        state.streams.push((id, start));
        PlaybackStream { buffer: self, id }
    }

    pub fn snapshot(&self, now: Instant) -> PlaybackSnapshot {
        let state = self.lock();
        let buffer_s = state
            .streams
            .iter()
            .map(|(_, buffer)| buffer.at(now))
            .reduce(f64::min)
            .unwrap_or_else(|| state.left.at(now));
        PlaybackSnapshot { active: !state.streams.is_empty(), buffer_s, audio_s: state.audio }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl PlaybackStream<'_> {
    /// `seconds` of this stream's audio went to its client at `now`.
    pub fn add(&self, seconds: f64, now: Instant) {
        let mut state = self.buffer.lock();
        state.audio += seconds;
        if let Some((_, buffer)) = state.streams.iter_mut().find(|(id, _)| *id == self.id) {
            buffer.add(seconds, now);
        }
    }
}

impl Drop for PlaybackStream<'_> {
    /// The stream ends, successfully or not; its buffer is what it leaves.
    fn drop(&mut self) {
        let mut state = self.buffer.lock();
        if let Some(index) = state.streams.iter().position(|(id, _)| *id == self.id) {
            let (_, buffer) = state.streams.remove(index);
            state.left = buffer;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn the_buffer_fills_with_audio_and_drains_with_time() {
        let buffer = PlaybackBuffer::default();
        let start = Instant::now();
        assert_eq!(buffer.snapshot(start).buffer_s, 0.0);
        let stream = buffer.begin();
        stream.add(1.0, start);
        let half = start + Duration::from_millis(500);
        let snapshot = buffer.snapshot(half);
        assert!(snapshot.active);
        assert!((snapshot.buffer_s - 0.5).abs() < 1e-9);
        stream.add(2.0, half);
        assert!((buffer.snapshot(half).buffer_s - 2.5).abs() < 1e-9);
        // Playback ran dry: the buffer stays empty instead of going negative.
        assert_eq!(buffer.snapshot(half + Duration::from_secs(10)).buffer_s, 0.0);
        assert!((buffer.snapshot(half).audio_s - 3.0).abs() < 1e-9);
        drop(stream);
        assert!(!buffer.snapshot(half).active);
    }

    #[test]
    fn a_stream_after_another_continues_its_buffer() {
        let buffer = PlaybackBuffer::default();
        let start = Instant::now();
        let first = buffer.begin();
        first.add(3.0, start);
        drop(first);
        let later = start + Duration::from_secs(1);
        let idle = buffer.snapshot(later);
        assert!(!idle.active);
        assert!((idle.buffer_s - 2.0).abs() < 1e-9, "the client still plays the last stream");
        let next = buffer.begin();
        assert!((buffer.snapshot(later).buffer_s - 2.0).abs() < 1e-9);
        next.add(1.0, later);
        assert!((buffer.snapshot(later).buffer_s - 3.0).abs() < 1e-9);
        assert!((buffer.snapshot(later).audio_s - 4.0).abs() < 1e-9);
    }

    #[test]
    fn concurrent_streams_report_the_least_buffer() {
        let buffer = PlaybackBuffer::default();
        let start = Instant::now();
        let ahead = buffer.begin();
        ahead.add(10.0, start);
        // A stream beside a running one starts empty: its client has heard
        // nothing yet.
        let behind = buffer.begin();
        assert_eq!(buffer.snapshot(start).buffer_s, 0.0, "the lagging stream sets the buffer");
        behind.add(0.5, start);
        let later = start + Duration::from_millis(200);
        assert!((buffer.snapshot(later).buffer_s - 0.3).abs() < 1e-9);
        assert!((buffer.snapshot(later).audio_s - 10.5).abs() < 1e-9, "audio counts every stream");
        // Once the lagging stream ends, the other one's buffer counts.
        drop(behind);
        let snapshot = buffer.snapshot(later);
        assert!(snapshot.active);
        assert!((snapshot.buffer_s - 9.8).abs() < 1e-9);
        drop(ahead);
        assert!(!buffer.snapshot(later).active);
    }
}
