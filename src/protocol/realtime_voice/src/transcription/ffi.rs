//! The transcription session's interface to the server. Gufo 0.39.0 exposes
//! it as a C ABI (`include/gufo/realtime_voice.h`) whose host passes
//! callbacks and opaque handles; here it is safe Rust: the server implements
//! [`TranscriptionHost`] with its own live stream and detector types, and
//! [`Transcription`] keeps them in slots behind the handles the session
//! holds and frees.

use std::cell::RefCell;
use std::ptr::NonNull;

pub use super::NO_DELAY;
pub use super::segments::{Known, NO_SPEAKERS, Segment};
use super::{Call, Failure, Handle, Host, OnText, Session};

/// A detector event: speech started or stopped at stream `sample`, at
/// sample `offset` of the pushed samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GufoRealtimeVadEvent {
    pub start: bool,
    /// A stopped turn with too little voiced audio.
    pub noise: bool,
    pub sample: u64,
    pub offset: usize,
}

/// How a runner call fails (`GUFO_REALTIME_CALL_FAILED`, `_THREW`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunFailure {
    /// The protocol's failure path: the item's transcription fails.
    Failed(String),
    /// What Gufo's host reports from a C++ exception: an `error` event.
    Threw(String),
}

/// The socket, the ASR service and its live streams and detectors.
pub trait TranscriptionHost {
    /// A live transcription stream.
    type Live;
    /// A voice activity detector.
    type Vad;
    fn send_text(&self, text: &str) -> bool;
    fn cancelled(&self) -> bool;
    fn serves_model(&self, name: &str) -> bool;
    /// One info line, without the request id.
    fn log_info(&self, line: &str);
    /// Transcribes PCM16 at 24 kHz, `language` empty to detect it;
    /// cumulative text goes to `on_text`. Also returns the chunks and the
    /// 16 kHz samples transcribed.
    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> (Result<String, RunFailure>, usize, usize);
    /// Opens a live stream; `language` is the session's, possibly empty.
    fn live_open(&self, language: &str) -> Result<Self::Live, String>;
    /// Appends samples; the text they add goes to `on_text`.
    fn live_push(
        &self,
        live: &mut Self::Live,
        samples: &[f32],
        on_text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(), RunFailure>;
    /// Flushes the stream and returns its transcript.
    fn live_finish(
        &self,
        live: &mut Self::Live,
        on_text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<String, RunFailure>;
    fn vad_open(&self, threshold: f64, silence_duration_ms: i32) -> Result<Self::Vad, String>;
    /// Appends the detector's events and returns whether speech continues.
    fn vad_push(
        &self,
        vad: &mut Self::Vad,
        samples: &[f32],
        events: &mut Vec<GufoRealtimeVadEvent>,
    ) -> bool;
    /// The item's segments with speakers that the last call of
    /// [`Self::live_push`], [`Self::live_finish`] or [`Self::transcribe`]
    /// completed (only in rusty-gufo).
    fn segments(&self) -> Vec<Segment> {
        Vec::new()
    }
    /// Live transcriptions opened from here on take OpenAI's `delay`, one of
    /// `minimal`, `low`, `medium`, `high` and `xhigh` (only in rusty-gufo).
    fn set_delay(&self, _delay: &str) -> Result<(), String> {
        Err(NO_DELAY.into())
    }
    /// Forgets the speakers heard so far, from the next item on; returns the
    /// set of the speakers the session knows then (only in rusty-gufo).
    fn clear_speakers(&self, _known: Known<'_>) -> Result<Option<String>, String> {
        Err(NO_SPEAKERS.into())
    }
}

/// Objects behind handles: a handle is its slot's index plus one.
struct Slots<T>(RefCell<Vec<Option<T>>>);

impl<T> Slots<T> {
    fn open(&self, value: T) -> Handle {
        let mut slots = self.0.borrow_mut();
        let index = match slots.iter().position(Option::is_none) {
            Some(index) => index,
            None => {
                slots.push(None);
                slots.len() - 1
            }
        };
        slots[index] = Some(value);
        NonNull::new(std::ptr::without_provenance_mut(index + 1)).expect("nonzero")
    }

    /// Runs `call` on the object, out of its slot so callbacks may open or
    /// free others.
    fn with<R>(&self, handle: Handle, call: impl FnOnce(&mut T) -> R) -> R {
        let index = handle.as_ptr().addr() - 1;
        let mut value = self.0.borrow_mut()[index].take().expect("open handle");
        let result = call(&mut value);
        self.0.borrow_mut()[index] = Some(value);
        result
    }

    fn free(&self, handle: Handle) {
        let value = self.0.borrow_mut()[handle.as_ptr().addr() - 1].take();
        drop(value);
    }
}

/// The session's host over a [`TranscriptionHost`] (Gufo's `CHost`).
struct Adapter<H: TranscriptionHost> {
    host: H,
    lives: Slots<H::Live>,
    vads: Slots<H::Vad>,
}

fn call(result: Result<String, RunFailure>) -> Call {
    result.map_err(|failure| match failure {
        RunFailure::Failed(message) => Failure::Failed(message),
        RunFailure::Threw(message) => Failure::Threw(message),
    })
}

impl<H: TranscriptionHost> Host for Adapter<H> {
    fn send_text(&self, text: &str) -> bool {
        self.host.send_text(text)
    }

    fn cancelled(&self) -> bool {
        self.host.cancelled()
    }

    fn serves_model(&self, name: &str) -> bool {
        self.host.serves_model(name)
    }

    fn log_info(&self, line: &str) {
        self.host.log_info(line);
    }

    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: OnText,
    ) -> (Call, usize, usize) {
        let (result, chunks, samples) = self.host.transcribe(pcm16, language, prompt, on_text);
        (call(result), chunks, samples)
    }

    fn live_open(&self, language: &str) -> Result<Handle, String> {
        Ok(self.lives.open(self.host.live_open(language)?))
    }

    fn live_push(&self, live: Handle, samples: &[f32], on_text: OnText) -> Call {
        let result = self.lives.with(live, |live| self.host.live_push(live, samples, on_text));
        call(result.map(|()| String::new()))
    }

    fn live_finish(&self, live: Handle, on_text: OnText) -> Call {
        call(self.lives.with(live, |live| self.host.live_finish(live, on_text)))
    }

    fn live_free(&self, live: Handle) {
        self.lives.free(live);
    }

    fn vad_open(&self, threshold: f64, silence_duration_ms: i32) -> Result<Handle, String> {
        Ok(self.vads.open(self.host.vad_open(threshold, silence_duration_ms)?))
    }

    fn vad_push(
        &self,
        vad: Handle,
        samples: &[f32],
        events: &mut Vec<GufoRealtimeVadEvent>,
    ) -> bool {
        self.vads.with(vad, |vad| self.host.vad_push(vad, samples, events))
    }

    fn vad_free(&self, vad: Handle) {
        self.vads.free(vad);
    }

    fn segments(&self) -> Vec<Segment> {
        self.host.segments()
    }

    fn set_delay(&self, delay: &str) -> Result<(), String> {
        self.host.set_delay(delay)
    }

    fn clear_speakers(&self, known: Known<'_>) -> Result<Option<String>, String> {
        self.host.clear_speakers(known)
    }
}

/// One transcription session (`GufoRealtimeTranscription`). Single-threaded:
/// one receive loop drives it; dropping it frees the live stream and
/// detector it holds.
pub struct Transcription<H: TranscriptionHost> {
    inner: Session<Adapter<H>>,
}

impl<H: TranscriptionHost> Transcription<H> {
    pub fn new(id: String, model: String, supports_live: bool, host: H) -> Self {
        let host =
            Adapter { host, lives: Slots(RefCell::default()), vads: Slots(RefCell::default()) };
        Self { inner: Session::new(id, model, supports_live, host) }
    }

    /// Sends `session.created`; false when the socket closed.
    pub fn start(&mut self) -> bool {
        self.inner.start()
    }

    /// Handles one client text message; false when the socket closed.
    pub fn handle(&mut self, raw: &[u8]) -> bool {
        self.inner.handle(raw)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;

    /// Counts the open objects of a host.
    struct Counted(Rc<Cell<usize>>);

    impl Counted {
        fn new(open: &Rc<Cell<usize>>) -> Self {
            open.set(open.get() + 1);
            Self(open.clone())
        }
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }

    #[test]
    fn slots_reuse_freed_handles() {
        let open = Rc::new(Cell::new(0));
        let slots = Slots(RefCell::default());
        let (first, second) = (slots.open(Counted::new(&open)), slots.open(Counted::new(&open)));
        assert_eq!((first.as_ptr().addr(), second.as_ptr().addr()), (1, 2));
        slots.free(first);
        assert_eq!(open.get(), 1);
        assert_eq!(slots.open(Counted::new(&open)), first);
        assert!(slots.with(second, |counted| Rc::ptr_eq(&counted.0, &open)));
        assert_eq!(open.get(), 2);
    }

    /// A host whose live streams and detectors only count themselves; its
    /// detector always hears speech.
    struct Host(Rc<Cell<usize>>, RefCell<Vec<String>>);

    impl TranscriptionHost for Host {
        type Live = Counted;
        type Vad = Counted;

        fn send_text(&self, text: &str) -> bool {
            self.1.borrow_mut().push(text.to_string());
            true
        }

        fn cancelled(&self) -> bool {
            false
        }

        fn serves_model(&self, _: &str) -> bool {
            true
        }

        fn log_info(&self, _: &str) {}

        fn transcribe(
            &self,
            _: &[u8],
            _: &str,
            _: &str,
            _: &mut dyn FnMut(&[u8]) -> bool,
        ) -> (Result<String, RunFailure>, usize, usize) {
            (Ok(String::new()), 0, 0)
        }

        fn live_open(&self, _: &str) -> Result<Counted, String> {
            Ok(Counted::new(&self.0))
        }

        fn live_push(
            &self,
            _: &mut Counted,
            _: &[f32],
            on_text: &mut dyn FnMut(&[u8]) -> bool,
        ) -> Result<(), RunFailure> {
            if on_text(b"a") { Ok(()) } else { Err(RunFailure::Failed(String::new())) }
        }

        fn live_finish(
            &self,
            _: &mut Counted,
            _: &mut dyn FnMut(&[u8]) -> bool,
        ) -> Result<String, RunFailure> {
            Ok("a".to_string())
        }

        fn vad_open(&self, _: f64, _: i32) -> Result<Counted, String> {
            Ok(Counted::new(&self.0))
        }

        fn vad_push(&self, _: &mut Counted, _: &[f32], _: &mut Vec<GufoRealtimeVadEvent>) -> bool {
            true
        }
    }

    #[test]
    fn dropping_a_session_frees_its_stream_and_detector() {
        let open = Rc::new(Cell::new(0));
        let mut session = Transcription::new(
            "r".into(),
            "asr".into(),
            true,
            Host(open.clone(), RefCell::default()),
        );
        assert!(session.start());
        let update = r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad"}}}}}"#;
        assert!(session.handle(update.as_bytes()));
        assert_eq!(open.get(), 1);
        let append =
            format!(r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#, "A".repeat(6400));
        assert!(session.handle(append.as_bytes()));
        assert_eq!(open.get(), 2);
        let sent = session.inner.host.host.1.borrow().join("\n");
        assert!(sent.contains(r#""delta":"a""#), "{sent}");
        drop(session);
        assert_eq!(open.get(), 0);
    }
}
