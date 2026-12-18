//! End-to-end synthesis for one checkpoint variant
//! (`hip/synthesis_runtime.cpp`): tokenize, build the variant's prompt,
//! generate codec frames and decode them, buffered or streamed. Base keeps
//! the reference audio's speaker embedding and codes for repeated requests.
//!
//! [`Synthesizer::generate`] runs one request alone; served requests go
//! through the GPU worker (`worker.rs`), which batches them frame by frame
//! and gives each the codes and audio of this path.

use std::path::Path;
use std::sync::Arc;

use gufo_ext_tts::{AudioBuffer, AudioSink, SynthesisRequest, SynthesisResult};

use crate::checkpoint::Checkpoint;
use crate::config::ModelVariant;
use crate::decoder::{SpeechDecoder, SpeechDecoderOutput};
use crate::encoders::{SpeakerEncoder, SpeakerEncoderOutput, SpeechEncoder, SpeechEncoderOutput};
use crate::prefix_cache::{mru_find, mru_insert};
use crate::talker::{Talker, TalkerGenerationOutput, TalkerPromptOutput, VoiceClonePromptInput};
use crate::tokenizer::Tokenizer;

pub(crate) const CANCELLED: &str = "Qwen3-TTS native generation cancelled";
pub(crate) const INVALID_FRAMES: &str = "Qwen3-TTS native talker produced invalid codec frames";

/// `NextStreamChunkFrames`: the progressive streaming chunk schedule
/// (2 -> 2 -> 4 -> 6 -> 10 -> 16 frames, Gufo #1782).
///
/// Emitting the first chunk at 2 frames (160 ms of 24 kHz audio) cuts the
/// first audio's latency against waiting for 4 frames, while ramping the
/// chunk size gradually keeps every chunk's talker and waveform-decoder time
/// inside the accumulated real-time playout buffer (no stall between the
/// first and the second chunk, as when jumping straight from 4 to 16 frames)
/// before settling at the decoder's 16-frame steady state.
pub(crate) fn next_stream_chunk_frames(emitted_frames: usize) -> usize {
    match emitted_frames {
        0..4 => 2,
        4..8 => 4,
        8..14 => 6,
        14..24 => 10,
        _ => 16,
    }
}

/// A request's text and instruction tokens.
pub(crate) struct PromptTokens {
    input: Vec<u32>,
    instruction: Vec<u32>,
}

/// `Tokenize`: the request's text, and its instruction when it has one.
pub(crate) fn tokenize(
    tokenizer: &Tokenizer,
    request: &SynthesisRequest,
) -> Result<PromptTokens, String> {
    let input = tokenizer.encode_assistant_prompt(&request.text)?;
    let instruction = if request.instruct.is_empty() {
        Vec::new()
    } else {
        tokenizer.encode_instruction_prompt(&request.instruct)?
    };
    Ok(PromptTokens { input, instruction })
}

/// A request's talker prompt, and for ICL the reference codes its audio
/// follows.
pub(crate) struct NativePrompt {
    pub(crate) talker: TalkerPromptOutput,
    pub(crate) reference_codes: SpeechEncoderOutput,
    pub(crate) prepend_reference_audio: bool,
}

/// The Base references whose encodings are kept (`kMaxCachedBaseVoices`).
const MAX_CACHED_BASE_VOICES: usize = 8;

/// The reference audio bytes kept (`kMaxCachedBaseVoiceBytes`): reference
/// audio is bounded only by the request size, so a few long clips cannot
/// pin unbounded host memory. One clip always stays.
const MAX_CACHED_BASE_VOICE_BYTES: usize = 64 << 20;

/// The encoded reference of a Base request.
struct BaseAudioFeatures {
    audio: AudioBuffer,
    speaker: SpeakerEncoderOutput,
    speech: Option<SpeechEncoderOutput>,
}

/// `SynthesisHipRuntime`.
pub struct Synthesizer {
    maximum_context_tokens: usize,
    variant: ModelVariant,
    tokenizer: Arc<Tokenizer>,
    talker: Talker,
    decoder: SpeechDecoder,
    speech_encoder: Option<SpeechEncoder>,
    speaker_encoder: Option<SpeakerEncoder>,
    /// The encoded references of recent Base requests, most recently used
    /// first (Gufo #1781).
    base_audio_cache: Vec<BaseAudioFeatures>,
}

impl Synthesizer {
    /// `SynthesisHipRuntime::Create`.
    pub fn new(
        model_root: &Path,
        maximum_context_tokens: usize,
        variant: ModelVariant,
    ) -> Result<Self, String> {
        if maximum_context_tokens == 0 {
            return Err("Qwen3-TTS native context capacity must be positive".into());
        }
        if variant == ModelVariant::Unsupported {
            return Err("unsupported Qwen3-TTS variant".into());
        }
        let tokenizer = Arc::new(Tokenizer::load(model_root)?);
        let checkpoint = Checkpoint::load(model_root)?;
        let talker = Talker::new(&checkpoint, maximum_context_tokens)?;
        let decoder = SpeechDecoder::new(&checkpoint)?;
        let (speech_encoder, speaker_encoder) = if variant == ModelVariant::Base {
            (Some(SpeechEncoder::new(&checkpoint)?), Some(SpeakerEncoder::new(&checkpoint)?))
        } else {
            (None, None)
        };
        Ok(Self {
            maximum_context_tokens,
            variant,
            tokenizer,
            talker,
            decoder,
            speech_encoder,
            speaker_encoder,
            base_audio_cache: Vec::new(),
        })
    }

    pub fn talker(&mut self) -> &mut Talker {
        &mut self.talker
    }

    pub fn decoder(&mut self) -> &mut SpeechDecoder {
        &mut self.decoder
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// The tokenizer, for callers that tokenize on their own threads.
    pub(crate) fn shared_tokenizer(&self) -> Arc<Tokenizer> {
        self.tokenizer.clone()
    }

    pub(crate) fn maximum_context_tokens(&self) -> usize {
        self.maximum_context_tokens
    }

    /// The talker and the speech decoder at once.
    pub(crate) fn talker_and_decoder(&mut self) -> (&mut Talker, &mut SpeechDecoder) {
        (&mut self.talker, &mut self.decoder)
    }

    /// `SynthesisHipRuntime::Generate`: buffered audio, or with `on_audio`
    /// the audio as it is decoded (the result then holds no samples).
    pub fn generate(
        &mut self,
        request: &SynthesisRequest,
        is_cancelled: &dyn Fn() -> bool,
        on_audio: Option<AudioSink<'_>>,
    ) -> Result<SynthesisResult, String> {
        if is_cancelled() {
            return Err(CANCELLED.into());
        }
        let tokens = tokenize(&self.tokenizer, request)?;
        let prompt = self.build_prompt(request, &tokens)?;
        self.fits_context(&prompt.talker, request.max_new_tokens)?;
        if let Some(on_audio) = on_audio {
            return self.generate_streaming(request, &prompt, is_cancelled, on_audio);
        }
        let generated = self.talker.generate(
            &prompt.talker,
            request.max_new_tokens,
            &request.sampling,
            is_cancelled,
            None,
        )?;
        if generated.frames == 0
            || generated.code_groups != 16
            || generated.codes.len() != generated.frames * generated.code_groups
        {
            return Err(INVALID_FRAMES.into());
        }
        if is_cancelled() {
            return Err(CANCELLED.into());
        }
        self.decode(&prompt, &generated)
    }

    /// The prompt builder of the checkpoint's variant: CustomVoice,
    /// VoiceDesign (which requires an instruction) or Base.
    pub(crate) fn build_prompt(
        &mut self,
        request: &SynthesisRequest,
        tokens: &PromptTokens,
    ) -> Result<NativePrompt, String> {
        Ok(match self.variant {
            ModelVariant::CustomVoice => NativePrompt {
                talker: self.talker.build_custom_voice_prompt(
                    &tokens.input,
                    &tokens.instruction,
                    &request.speaker,
                    &request.language,
                )?,
                reference_codes: SpeechEncoderOutput::default(),
                prepend_reference_audio: false,
            },
            ModelVariant::VoiceDesign => {
                if request.instruct.is_empty() {
                    return Err("Qwen3-TTS VoiceDesign requires a non-empty instruction".into());
                }
                NativePrompt {
                    talker: self.talker.build_voice_design_prompt(
                        &tokens.input,
                        &tokens.instruction,
                        &request.language,
                    )?,
                    reference_codes: SpeechEncoderOutput::default(),
                    prepend_reference_audio: false,
                }
            }
            ModelVariant::Base => self.build_base_prompt(request, tokens)?,
            ModelVariant::Unsupported => return Err("unsupported Qwen3-TTS variant".into()),
        })
    }

    /// `FitsContext`.
    pub(crate) fn fits_context(
        &self,
        prompt: &TalkerPromptOutput,
        maximum_new_tokens: usize,
    ) -> Result<(), String> {
        let available =
            self.maximum_context_tokens - prompt.tokens.min(self.maximum_context_tokens);
        if maximum_new_tokens <= available {
            return Ok(());
        }
        Err("Qwen3-TTS prompt plus generated tokens exceeds native context capacity".into())
    }

    /// `BuildBasePrompt`: the speaker embedding of the reference, and for
    /// ICL its transcript and codes.
    fn build_base_prompt(
        &mut self,
        request: &SynthesisRequest,
        tokens: &PromptTokens,
    ) -> Result<NativePrompt, String> {
        self.prepare_base_audio(&request.reference_audio)?;
        let mut reference_ids = Vec::new();
        let mut reference_codes = SpeechEncoderOutput::default();
        if !request.speaker_embedding_only {
            (reference_ids, reference_codes) = self.prepare_base_reference(request)?;
        }
        let features =
            self.base_audio_cache.first().ok_or("Qwen3-TTS Base encoders are not initialized")?;
        let speaker_embedding = features.speaker.embedding.clone();
        let talker = self.talker.build_voice_clone_prompt(&VoiceClonePromptInput {
            input_ids: &tokens.input,
            reference_ids: &reference_ids,
            reference_codes: &reference_codes.codes,
            speaker_embedding: &speaker_embedding,
            reference_frames: reference_codes.frames,
            language: &request.language,
            icl_mode: !request.speaker_embedding_only,
        })?;
        Ok(NativePrompt {
            talker,
            reference_codes,
            prepend_reference_audio: !request.speaker_embedding_only,
        })
    }

    /// `PrepareBaseAudio`: the speaker embedding of the reference, reused
    /// for the [`MAX_CACHED_BASE_VOICES`] most recent references; the
    /// reference's features come first.
    fn prepare_base_audio(&mut self, audio: &AudioBuffer) -> Result<(), String> {
        if audio.samples.is_empty() {
            return Err("Qwen3-TTS Base requires reference audio".into());
        }
        let (Some(speaker_encoder), Some(_)) =
            (self.speaker_encoder.as_mut(), self.speech_encoder.as_ref())
        else {
            return Err("Qwen3-TTS Base encoders are not initialized".into());
        };
        if mru_find(&mut self.base_audio_cache, |features| features.audio == *audio).is_some() {
            return Ok(());
        }
        let speaker = speaker_encoder.encode(audio, None)?;
        mru_insert(
            &mut self.base_audio_cache,
            BaseAudioFeatures { audio: audio.clone(), speaker, speech: None },
            MAX_CACHED_BASE_VOICES,
            MAX_CACHED_BASE_VOICE_BYTES,
            |features| features.audio.samples.len() * size_of::<f32>(),
        );
        Ok(())
    }

    /// `PrepareBaseReference`: the transcript's tokens and the reference
    /// codes, encoded once per reference.
    fn prepare_base_reference(
        &mut self,
        request: &SynthesisRequest,
    ) -> Result<(Vec<u32>, SpeechEncoderOutput), String> {
        if request.reference_text.is_empty() {
            return Err("Qwen3-TTS Base ICL requires reference text".into());
        }
        let reference_ids = self.tokenizer.encode_reference_prompt(&request.reference_text)?;
        let features = self
            .base_audio_cache
            .first_mut()
            .ok_or("Qwen3-TTS Base encoders are not initialized")?;
        if let Some(speech) = &features.speech {
            return Ok((reference_ids, speech.clone()));
        }
        let encoder =
            self.speech_encoder.as_mut().ok_or("Qwen3-TTS Base encoders are not initialized")?;
        let encoded = encoder.encode(&request.reference_audio, None)?;
        features.speech = Some(encoded.clone());
        Ok((reference_ids, encoded))
    }

    /// `GenerateStreaming`: decodes whenever the frames pending reach
    /// [`next_stream_chunk_frames`] and flushes the rest at the end.
    fn generate_streaming(
        &mut self,
        request: &SynthesisRequest,
        prompt: &NativePrompt,
        is_cancelled: &dyn Fn() -> bool,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<SynthesisResult, String> {
        let reference_frames =
            if prompt.prepend_reference_audio { prompt.reference_codes.frames } else { 0 };
        let mut codes: Vec<u32> =
            if reference_frames != 0 { prompt.reference_codes.codes.clone() } else { Vec::new() };
        let mut decoded_frames = 0usize;
        let mut emitted_frames = 0usize;
        let mut stream_error = String::new();
        let mut sample_count = 0usize;
        let decoder = &mut self.decoder;
        let mut emit = |generated: &TalkerGenerationOutput, flush: bool| -> bool {
            let pending = generated.frames - emitted_frames;
            if pending == 0 || (!flush && pending < next_stream_chunk_frames(emitted_frames)) {
                return true;
            }
            if is_cancelled() {
                stream_error = CANCELLED.into();
                return false;
            }
            codes.truncate(reference_frames * 16);
            codes.extend_from_slice(&generated.codes);
            let frames = reference_frames + generated.frames;
            let first_reference = decoded_frames == 0 && reference_frames != 0;
            let audio = if first_reference {
                decoder.decode_after_reference(&codes, frames, reference_frames)
            } else {
                decoder.decode_incremental(&codes, frames, decoded_frames)
            };
            let audio: SpeechDecoderOutput = match audio {
                Ok(audio) => audio,
                Err(error) => {
                    stream_error = error;
                    return false;
                }
            };
            decoded_frames = frames;
            emitted_frames = generated.frames;
            if !on_audio(&audio.samples) {
                stream_error = "Qwen3-TTS audio stream cancelled".into();
                return false;
            }
            sample_count += audio.samples.len();
            true
        };
        let generated = self.talker.generate(
            &prompt.talker,
            request.max_new_tokens,
            &request.sampling,
            is_cancelled,
            Some(&mut |progress: &TalkerGenerationOutput| emit(progress, false)),
        );
        let outcome = match generated {
            Ok(generated) if emit(&generated, true) && generated.frames != 0 => Ok(generated),
            Ok(_) => Err(String::new()),
            Err(error) => Err(error),
        };
        match outcome {
            Ok(generated) => Ok(SynthesisResult {
                sample_rate: 24000,
                code_groups: generated.code_groups as u32,
                samples: Vec::new(),
                codes: generated.codes.iter().map(|&code| code as i32).collect(),
                sample_count,
            }),
            Err(error) => Err(if stream_error.is_empty() { error } else { stream_error }),
        }
    }

    /// `Decode`: the generated frames, after the reference codes for ICL.
    fn decode(
        &mut self,
        prompt: &NativePrompt,
        generated: &TalkerGenerationOutput,
    ) -> Result<SynthesisResult, String> {
        self.decode_slot(prompt, generated, 0)
    }

    /// [`Synthesizer::decode`] with the decoder history of batch slot
    /// `slot` for ICL, which it leaves in use.
    pub(crate) fn decode_slot(
        &mut self,
        prompt: &NativePrompt,
        generated: &TalkerGenerationOutput,
        slot: usize,
    ) -> Result<SynthesisResult, String> {
        let audio = if prompt.prepend_reference_audio {
            let mut codes = prompt.reference_codes.codes.clone();
            codes.extend_from_slice(&generated.codes);
            self.decoder.decode_after_reference_slot(
                slot,
                &codes,
                generated.frames + prompt.reference_codes.frames,
                prompt.reference_codes.frames,
            )?
        } else {
            self.decoder.decode(&generated.codes, generated.frames, None)?
        };
        Ok(SynthesisResult {
            sample_rate: audio.sample_rate,
            code_groups: generated.code_groups as u32,
            sample_count: audio.samples.len(),
            samples: audio.samples,
            codes: generated.codes.iter().map(|&code| code as i32).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_chunks_ramp_up_to_16_frames() {
        // Frames emitted after each chunk while generation keeps going.
        let mut emitted = 0;
        let boundaries: Vec<usize> = (0..8)
            .map(|_| {
                emitted += next_stream_chunk_frames(emitted);
                emitted
            })
            .collect();
        assert_eq!(boundaries, [2, 4, 8, 14, 24, 40, 56, 72]);
    }
}
