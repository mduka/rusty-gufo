//! Gufo 0.39.0's `TestServeDecodeMatchesQwen3`
//! (`src/models/qwen3_asr/tests/audio_api_test.cpp`): serve decodes uploads
//! for every provider; Qwen3-ASR must see the samples its own decoder and
//! resampler made from the same file, bit for bit.

use std::path::Path;
use std::sync::{Arc, Mutex};

use gufo_ext_asr::{
    AsrInfo, AsrModel, TextSink, TranscriptionError, TranscriptionRequest, TranscriptionResult,
};
use gufo_qwen3_asr::audio::{decode_recording, resample_mono_16k};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::audio_asr_api::handle_audio_asr_api_request;
use gufo_serve::http::HttpRequest;

/// 44.1 kHz stereo PCM16 noise, so that the mono mix and the resampler run.
fn stereo_wav() -> Vec<u8> {
    let mut noise = Vec::new();
    let mut state: u32 = 12345;
    for _ in 0..2 * 4410 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        noise.push((state >> 24) as u8);
        noise.push((state >> 16) as u8);
    }
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + noise.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(44_100u32.to_le_bytes());
    wav.extend((44_100u32 * 4).to_le_bytes());
    wav.extend(4u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((noise.len() as u32).to_le_bytes());
    wav.extend(noise);
    wav
}

/// Records the samples serve hands the model.
struct Recorder {
    info: AsrInfo,
    seen: Arc<Mutex<Vec<f32>>>,
}

impl AsrModel for Recorder {
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        _: Option<TextSink<'_>>,
        _: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        self.seen.lock().expect("seen").clone_from(&request.pcm16k);
        Ok(TranscriptionResult::default())
    }
}

fn fixture(path: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn serve_decode_matches_qwen3() {
    let inputs = [
        ("stereo 44.1 kHz WAV", stereo_wav()),
        ("MP3", fixture("../../../tests/functional/fixtures/audio/clear-english-voice.mp3")),
        ("Ogg Vorbis", fixture("../../formats/audio_decode/tests/fixtures/vorbis-first.ogg")),
    ];
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = Recorder { info: AsrInfo::default(), seen: seen.clone() };
    let service = Arc::new(
        AsrService::new(Box::new(recorder), AsrServiceOptions::default()).expect("ASR service"),
    );
    for (name, file) in inputs {
        let qwen = decode_recording(&file).unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut body =
            b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\n"
                .to_vec();
        body.extend(&file);
        body.extend(b"\r\n--b--\r\n");
        let request = HttpRequest {
            method: "POST".into(),
            path: "/v1/audio/transcriptions".into(),
            body,
            headers: vec![("Content-Type".into(), "multipart/form-data; boundary=b".into())],
            ..HttpRequest::default()
        };
        let response = handle_audio_asr_api_request(&request, &service).expect("handler");
        assert_eq!(response.status, 200, "{name}: upload is transcribed");
        let expected = resample_mono_16k(&qwen).expect("resample");
        let seen = seen.lock().expect("seen");
        assert!(!seen.is_empty(), "{name}");
        assert!(
            seen.iter().map(|s| s.to_bits()).eq(expected.iter().map(|s| s.to_bits())),
            "{name}: serve and Qwen3-ASR decode the same samples"
        );
    }
}
