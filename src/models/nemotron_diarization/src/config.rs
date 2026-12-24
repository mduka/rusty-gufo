//! The checkpoint configuration: `config.json` and `processor_config.json`
//! of a Nemotron 3 Diarization Hugging Face directory, checked against what
//! the kernels support.

use std::path::Path;

use gufo_nemotron_asr::config::{FeatureConfig, Fields, parse_features, parse_json, read_file};

/// Encoder rows an attention pass takes at most (`kMaxRows`).
pub const MAX_ROWS: usize = 1008;

/// The Transformer encoder of `config.json`'s `audio_config`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EncoderConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub mel_bins: usize,
    /// Mel frames stacked to one encoder frame, and the head's output frames
    /// per encoder frame.
    pub stacking: usize,
    pub rope_theta: f64,
}

/// How the speaker cache keeps its frames (`streaming_config`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CachePolicy {
    /// Encoder frames of the cache.
    pub length: usize,
    pub speakers: usize,
    /// Slots per speaker that hold the learned silence instead of a frame.
    pub silence_frames: usize,
    /// Probabilities below this count as this in the scores.
    pub score_threshold: f64,
    /// Added to the scores of the newest frames.
    pub latest_boost: f64,
    pub min_positive_rate: f64,
    pub strong_boost_rate: f64,
    pub weak_boost_rate: f64,
}

/// How audio is cut into passes, in encoder frames (80 ms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Windows {
    /// New frames of a pass.
    pub chunk: usize,
    /// Frames after the chunk that a pass attends to; the next pass opens
    /// with them.
    pub lookahead: usize,
    /// Recent frames kept in order, between the speaker cache and the chunk.
    pub fifo: usize,
    /// Frames that move from the FIFO to the speaker cache when it overflows.
    pub update: usize,
    /// The end of the audio is one pass, as a streaming session ends, not
    /// split into chunks like a whole recording.
    pub whole_tail: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub encoder: EncoderConfig,
    pub features: FeatureConfig,
    /// Width of the classification head.
    pub head_hidden: usize,
    pub cache: CachePolicy,
    /// Whole recordings.
    pub offline: Windows,
    /// Streaming modes by name, with their latency of chunk and look-ahead.
    pub streaming: Vec<(String, Windows)>,
}

impl Config {
    pub fn speakers(&self) -> usize {
        self.cache.speakers
    }

    /// Seconds per output frame: a mel frame (10 ms).
    pub fn frame_seconds(&self) -> f64 {
        self.features.hop as f64 / self.features.sample_rate as f64
    }

    /// The streaming mode `name`.
    pub fn streaming_mode(&self, name: &str) -> Option<Windows> {
        self.streaming.iter().find(|(mode, _)| mode == name).map(|&(_, windows)| windows)
    }

    /// Encoder rows of a pass at most.
    pub fn pass_rows(&self, windows: &Windows) -> usize {
        self.cache.length + windows.fifo + windows.chunk + windows.lookahead
    }
}

/// Parses `config.json` and `processor_config.json` texts.
pub fn parse_config(config_json: &str, processor_json: &str) -> Result<Config, String> {
    let root = parse_json(config_json, "config.json")?;
    let fields = Fields::new(&root, "config.json")?;
    if fields.string("model_type")? != "nemotron3_diarization" {
        return Err("config.json model_type is not nemotron3_diarization".into());
    }
    let audio = Fields::new(fields.get("audio_config")?, "config.json.audio_config")?;
    let rope = Fields::new(audio.get("rope_parameters")?, "config.json.rope_parameters")?;
    let encoder = EncoderConfig {
        hidden: audio.size("hidden_size")?,
        layers: audio.size("num_hidden_layers")?,
        heads: audio.size("num_attention_heads")?,
        intermediate: audio.size("intermediate_size")?,
        mel_bins: audio.size("num_mel_bins")?,
        stacking: audio.size("subsampling_factor")?,
        rope_theta: rope.number("rope_theta", 10_000.0)?,
    };
    if audio.natural("num_key_value_heads", encoder.heads)? != encoder.heads {
        return Err("grouped key/value heads are not supported".into());
    }
    if audio.string("hidden_act")? != "gelu" {
        return Err("the encoder activation is not gelu".into());
    }
    if rope.string("rope_type")? != "default" || rope.number("partial_rotary_factor", 1.0)? != 1.0 {
        return Err("only full default rotary positions are supported".into());
    }
    if fields.natural("chunk_left_context", 0)? != 0 {
        return Err("look-back frames are not supported".into());
    }

    let head = Fields::new(fields.get("head_config")?, "config.json.head_config")?;
    let policy = Fields::new(fields.get("streaming_config")?, "config.json.streaming_config")?;
    let cache = CachePolicy {
        length: policy.size("speaker_cache_length")?,
        speakers: policy.size("num_speakers")?,
        silence_frames: policy.natural("speaker_cache_silence_frames_per_speaker", 1)?,
        score_threshold: policy.number("prediction_score_threshold", 0.25)?,
        latest_boost: policy.number("latest_frames_score_boost", 0.05)?,
        min_positive_rate: policy.number("min_positive_scores_rate", 0.5)?,
        strong_boost_rate: policy.number("strong_boost_rate", 0.75)?,
        weak_boost_rate: policy.number("weak_boost_rate", 1.5)?,
    };
    if head.size("num_speakers")? != cache.speakers
        || head.size("subsampling_factor")? != encoder.stacking
        || head.size("audio_hidden_size")? != encoder.hidden
    {
        return Err("the head and the encoder disagree".into());
    }
    let offline = Windows {
        chunk: fields.size("chunk_length")?,
        lookahead: fields.natural("chunk_right_context", 0)?,
        fifo: fields.size("fifo_length")?,
        update: fields.size("speaker_cache_update_period")?,
        whole_tail: false,
    };

    let processor = parse_json(processor_json, "processor_config.json")?;
    let p = Fields::new(&processor, "processor_config.json")?;
    let extractor =
        Fields::new(p.get("feature_extractor")?, "processor_config.json.feature_extractor")?;
    let features = parse_features(&extractor, encoder.mel_bins)?;
    let modes = Fields::new(p.get("streaming_modes")?, "processor_config.json.streaming_modes")?;
    let mut streaming = Vec::new();
    for (name, _) in p.get("streaming_modes")?.members() {
        let sizes = modes.sizes(name)?;
        let (&[chunk, lookahead], true) = (sizes.as_slice(), sizes[0] > 0) else {
            return Err(format!("streaming mode \"{name}\" is not a chunk and its look-ahead"));
        };
        streaming.push((
            name.clone(),
            Windows {
                chunk,
                lookahead,
                fifo: policy.size("fifo_length")?,
                update: policy.size("speaker_cache_update_period")?,
                whole_tail: true,
            },
        ));
    }
    Ok(Config {
        encoder,
        features,
        head_hidden: head.size("hidden_size")?,
        cache,
        offline,
        streaming,
    })
}

/// Reads both files from a model directory.
pub fn load_config(root: &Path) -> Result<Config, String> {
    parse_config(
        &read_file(&root.join("config.json"))?,
        &read_file(&root.join("processor_config.json"))?,
    )
}

/// Whether the kernels support these shapes.
pub fn is_supported(config: &Config) -> Result<(), String> {
    let e = &config.encoder;
    let fail =
        |message: &str| Err(format!("unsupported Nemotron Diarization checkpoint: {message}"));
    if e.hidden != e.heads * 64 {
        return fail("attention heads must have 64 dimensions");
    }
    if !e.intermediate.is_multiple_of(32) || !(e.mel_bins * e.stacking).is_multiple_of(32) {
        return fail("the feed-forward and input sizes must be multiples of 32");
    }
    if !config.head_hidden.is_multiple_of(32) {
        return fail("the head's width must be a multiple of 32");
    }
    let cache = &config.cache;
    if cache.speakers > 16 {
        return fail("at most 16 speakers");
    }
    if cache.length / cache.speakers <= cache.silence_frames {
        return fail("the speaker cache has no room for speech");
    }
    let budget = cache.length / cache.speakers;
    let rates = [cache.min_positive_rate, cache.strong_boost_rate, cache.weak_boost_rate];
    if rates.iter().any(|rate| !(0.0..=cache.speakers as f64).contains(rate)) {
        return fail(&format!("a rate of the {budget} cache frames per speaker is out of range"));
    }
    for windows in std::iter::once(&config.offline).chain(config.streaming.iter().map(|(_, w)| w)) {
        if config.pass_rows(windows) > MAX_ROWS {
            return fail(&format!("a pass may take at most {MAX_ROWS} frames"));
        }
    }
    let features = &config.features;
    if features.sample_rate != 16_000 {
        return fail("the feature extractor must expect 16 kHz audio");
    }
    if !features.n_fft.is_power_of_two() || features.window > features.n_fft {
        return fail("n_fft must be a power of two that holds the window");
    }
    Ok(())
}
