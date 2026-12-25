//! The encoder and its classification head (transformers'
//! `Nemotron3DiarizationForAudioFrameClassification`), one recording or
//! stream at a time per [`Session`]: 16 kHz samples in, speaker
//! probabilities out.
//!
//! A pass runs the encoder over the speaker cache, the FIFO, a chunk and its
//! look-ahead; which frames later passes see is decided on the host
//! ([`SpeakerCache`]). The matrices are float16 tiles for the matrix cores
//! with float32 sums, the residual stream, norms and biases float32.

use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use gufo_core::cancellable_gate::CancellableGate;
use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut, DeviceTensor, F16, Launch, Stream};
use gufo_nemotron_asr::features::FeatureStream;
pub use gufo_nemotron_asr::model::Error;
use gufo_nemotron_asr::safetensors::SafetensorsFile;
use gufo_nemotron_asr::weights::{Loader, alloc, bytes_of};
use gufo_nemotron_asr_kernels as asr;
use gufo_nemotron_diarization_kernels as k;

use crate::cache::SpeakerCache;
use crate::config::{self, Config, Windows};

/// Columns of the classifier's product: the matrix cores need a multiple of
/// 16, so the speakers' rows are padded with zeros.
const LOGIT_COLUMNS: usize = 16;

type Result<T> = std::result::Result<T, Error>;

fn failed(message: impl Into<String>) -> Error {
    Error::Failed(message.into())
}

/// `i32` for the kernels' `int` extents.
fn int(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| failed("an extent exceeds the kernels' int range"))
}

fn supported(launch: Launch) -> Result<()> {
    match launch {
        Launch::Launched => Ok(()),
        Launch::Unsupported => Err(failed("unsupported kernel shape")),
    }
}

fn since(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1000.0
}

struct Norm {
    weight: DeviceTensor<f32>,
    bias: DeviceTensor<f32>,
}

/// A matrix `[outputs][inputs]` in tiles and its bias.
struct Linear {
    tiles: DeviceTensor<F16>,
    bias: DeviceTensor<f32>,
    inputs: usize,
    outputs: usize,
}

struct LayerWeights {
    attention_norm: Norm,
    /// `[3 * hidden][hidden]`, without a bias.
    qkv: DeviceTensor<F16>,
    out: Linear,
    mlp_norm: Norm,
    up: Linear,
    down: Linear,
}

struct Weights {
    /// `[hidden][stacking * mel_bins]`, without a bias.
    stack: DeviceTensor<F16>,
    input_norm: Norm,
    layers: Vec<LayerWeights>,
    output_norm: Norm,
    project: Linear,
    /// The upsampler's convolution over `[previous | own | next]` rows.
    upsample: Linear,
    dense: Linear,
    classify: Linear,
    /// `[rows][32 cosines | 32 sines]`.
    rope: DeviceTensor<f32>,
    /// The learned silence frame of the speaker cache.
    silence: Vec<f32>,
}

fn load_norm(load: &Loader<'_>, name: &str, width: usize) -> Result<Norm> {
    Ok(Norm {
        weight: load.upload(&format!("{name}.weight"), &[width])?,
        bias: load.upload(&format!("{name}.bias"), &[width])?,
    })
}

fn load_linear(load: &mut Loader<'_>, name: &str, outputs: usize, inputs: usize) -> Result<Linear> {
    Ok(Linear {
        tiles: load.upload_tiles(&format!("{name}.weight"), outputs, inputs)?,
        bias: load.upload(&format!("{name}.bias"), &[outputs])?,
        inputs,
        outputs,
    })
}

/// The rotary positions `0..rows`, computed in float32 as PyTorch does.
fn rope_table(rows: usize, head_dim: usize, theta: f64) -> Vec<f32> {
    let pairs = head_dim / 2;
    let inverse: Vec<f32> =
        (0..pairs).map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / head_dim as f32)).collect();
    let mut table = Vec::with_capacity(rows * head_dim);
    for row in 0..rows {
        table.extend(inverse.iter().map(|inverse| (row as f32 * inverse).cos()));
        table.extend(inverse.iter().map(|inverse| (row as f32 * inverse).sin()));
    }
    table
}

fn load_weights(config: &Config, root: &Path, rows: usize, stream: &Stream) -> Result<Weights> {
    let file = SafetensorsFile::open(&root.join("model.safetensors"))?;
    file.prefault()?;
    let mut load = Loader::new(&file, stream);
    let e = &config.encoder;
    let h = e.hidden;
    let tower = "model.audio_tower.";
    let mut layers = Vec::with_capacity(e.layers);
    for i in 0..e.layers {
        let p = format!("{tower}layers.{i}.");
        let mut joined = Vec::with_capacity(3 * h * h * 4);
        for name in ["q_proj", "k_proj", "v_proj"] {
            joined.extend_from_slice(
                load.get(&format!("{p}self_attn.{name}.weight"), &[h, h])?.data(),
            );
        }
        layers.push(LayerWeights {
            attention_norm: load_norm(&load, &format!("{p}layer_norm1"), h)?,
            qkv: load.upload_tiles_bytes(&joined, 3 * h, h)?,
            out: load_linear(&mut load, &format!("{p}self_attn.o_proj"), h, h)?,
            mlp_norm: load_norm(&load, &format!("{p}layer_norm2"), h)?,
            up: load_linear(&mut load, &format!("{p}mlp.fc1"), e.intermediate, h)?,
            down: load_linear(&mut load, &format!("{p}mlp.fc2"), h, e.intermediate)?,
        });
    }

    let head = config.head_hidden;
    let upsample = {
        // [outputs][channels][3] to [outputs][3][channels].
        let outputs = e.stacking * head;
        let source = load.values("model.upsampler.conv.weight", &[outputs, head, 3])?;
        let mut weight = vec![0.0f32; source.len()];
        for (to, from) in weight.chunks_exact_mut(3 * head).zip(source.chunks_exact(3 * head)) {
            for (channel, taps) in from.as_chunks::<3>().0.iter().enumerate() {
                for (tap, &value) in taps.iter().enumerate() {
                    to[tap * head + channel] = value;
                }
            }
        }
        Linear {
            tiles: load.upload_tiles_bytes(&bytes_of(&weight), outputs, 3 * head)?,
            bias: load.upload("model.upsampler.conv.bias", &[outputs])?,
            inputs: 3 * head,
            outputs,
        }
    };
    let classify = {
        let speakers = config.speakers();
        let mut weight = load.values("classifier.out_proj.weight", &[speakers, head])?;
        let mut bias = load.values("classifier.out_proj.bias", &[speakers])?;
        weight.resize(LOGIT_COLUMNS * head, 0.0);
        bias.resize(LOGIT_COLUMNS, 0.0);
        Linear {
            tiles: load.upload_tiles_bytes(&bytes_of(&weight), LOGIT_COLUMNS, head)?,
            bias: load.upload_values(&bias)?,
            inputs: head,
            outputs: LOGIT_COLUMNS,
        }
    };
    let weights = Weights {
        stack: load.upload_tiles(
            &format!("{tower}embedder.projection.weight"),
            h,
            e.stacking * e.mel_bins,
        )?,
        input_norm: load_norm(&load, &format!("{tower}input_layer_norm"), h)?,
        layers,
        output_norm: load_norm(&load, &format!("{tower}layer_norm"), h)?,
        project: load_linear(&mut load, "model.proj", head, h)?,
        upsample,
        dense: load_linear(&mut load, "classifier.dense", head, head)?,
        classify,
        rope: load.upload_values(&rope_table(rows, h / e.heads, e.rope_theta))?,
        silence: load.values("silence_embeds", &[h])?,
    };
    drop(load);
    file.release_pages();
    Ok(weights)
}

/// The loaded checkpoint. Sessions share it and its pass buffers; each has
/// its own speaker cache, in host memory.
pub struct Model {
    config: Config,
    weights: Weights,
    /// Encoder rows of a pass at most, over all windows.
    rows: usize,
    /// The buffers of the one pass that computes at a time; `None` during it
    /// and after a failed one.
    device: Mutex<Option<PassDevice>>,
    /// Passes compute in the order sessions ask.
    gate: CancellableGate,
}

impl Model {
    /// Loads a Hugging Face model directory.
    pub fn load(root: &Path) -> std::result::Result<Self, String> {
        Self::load_inner(root).map_err(|error| format!("Nemotron Diarization: {error}"))
    }

    fn load_inner(root: &Path) -> Result<Self> {
        let config = config::load_config(root)?;
        config::is_supported(&config)?;
        let rows = config
            .streaming
            .iter()
            .map(|(_, windows)| config.pass_rows(windows))
            .fold(config.pass_rows(&config.offline), usize::max);
        let stream = Stream::new()?;
        let weights = load_weights(&config, root, rows, &stream)?;
        let device = Mutex::new(Some(PassDevice::new(&config, rows)?));
        Ok(Self { config, weights, rows, device, gate: CancellableGate::default() })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    fn device(&self) -> MutexGuard<'_, Option<PassDevice>> {
        self.device.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `work` with the pass buffers when it is the caller's turn, and
    /// adds the time it took to `compute_ms`.
    fn on_device<T>(
        &self,
        cancelled: &dyn Fn() -> bool,
        compute_ms: &mut f64,
        work: impl FnOnce(&mut PassDevice) -> Result<T>,
    ) -> Result<T> {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let _lease = match self.gate.acquire(cancelled) {
            Ok(lease) => lease,
            Err(_) if cancelled() => return Err(Error::Cancelled),
            Err(error) => return Err(failed(error)),
        };
        let taken = self.device().take();
        let mut device = match taken {
            Some(device) => device,
            None => PassDevice::new(&self.config, self.rows)?,
        };
        let begin = Instant::now();
        let result = work(&mut device);
        *compute_ms += since(begin);
        // After a failure the stream may be broken: the buffers are dropped.
        if result.is_ok() {
            *self.device() = Some(device);
        }
        result
    }

    /// The speaker probabilities `[frames][speakers]` of a whole recording,
    /// one frame per complete 10 ms.
    pub fn diarize(&self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        let mut session = Session::new(self, self.config.offline)?;
        session.push(samples, cancelled)?;
        session.finish(cancelled)?;
        Ok(session.take_probabilities())
    }
}

/// The stream and buffers of a pass over up to `Model::rows` rows. Fields
/// drop in order: the buffers before their stream.
struct PassDevice {
    /// Stacked mel frames, and float16 activations of the encoder's width.
    input: DeviceBuffer<f32>,
    input_half: DeviceBuffer<F16>,
    x: DeviceBuffer<f32>,
    wide: DeviceBuffer<f32>,
    wide_half: DeviceBuffer<F16>,
    q: DeviceBuffer<F16>,
    k: DeviceBuffer<F16>,
    v: DeviceBuffer<F16>,
    logits: DeviceBuffer<f32>,
    stream: Stream,
}

/// `y[rows][outputs] = x Wᵀ + bias`, plus `y` when `accumulate`.
fn linear(
    stream: &Stream,
    x: DeviceSlice<'_, F16>,
    weights: &Linear,
    y: DeviceSliceMut<'_, f32>,
    rows: usize,
    accumulate: bool,
) -> Result<()> {
    supported(asr::wmma_linear(
        stream,
        x,
        weights.tiles.view(),
        y,
        rows,
        weights.inputs,
        weights.outputs,
        accumulate,
        1.0,
        Some(weights.bias.view()),
        false,
    )?)
}

/// `y = x Wᵀ + bias`, ReLU when `relu`, as float16.
fn linear_half(
    stream: &Stream,
    x: DeviceSlice<'_, F16>,
    weights: &Linear,
    y: DeviceSliceMut<'_, F16>,
    rows: usize,
    relu: bool,
) -> Result<()> {
    supported(asr::wmma_linear_half(
        stream,
        x,
        weights.tiles.view(),
        y,
        rows,
        weights.inputs,
        weights.outputs,
        Some(weights.bias.view()),
        relu,
    )?)
}

impl PassDevice {
    fn new(config: &Config, rows: usize) -> Result<Self> {
        let stream = Stream::new()?;
        let s = &stream;
        let e = &config.encoder;
        let h = e.hidden;
        let stacked = e.stacking * e.mel_bins;
        let frames = rows * e.stacking;
        let head = config.head_hidden;
        let padded = rows.next_multiple_of(16);
        Ok(Self {
            input: alloc(s, rows * stacked)?,
            input_half: alloc(s, rows * stacked.max(h).max(3 * head))?,
            x: alloc(s, rows * h)?,
            wide: alloc(s, rows * e.intermediate.max(3 * h))?,
            wide_half: alloc(s, (rows * e.intermediate.max(h)).max(frames * head))?,
            q: alloc(s, (padded * h).max(frames * head))?,
            k: alloc(s, padded * h)?,
            v: alloc(s, padded * h)?,
            logits: alloc(s, frames * LOGIT_COLUMNS)?,
            stream,
        })
    }

    /// The encoder's input rows of stacked mel frames.
    fn embed(&mut self, config: &Config, w: &Weights, stacked: &[f32]) -> Result<Vec<f32>> {
        let h = config.encoder.hidden;
        let width = config.encoder.stacking * config.encoder.mel_bins;
        let rows = stacked.len() / width;
        let s = &self.stream;
        s.upload(stacked, self.input.slice_mut(0..stacked.len()))?;
        asr::to_half(
            s,
            self.input.slice(0..stacked.len()),
            self.input_half.slice_mut(0..stacked.len()),
            stacked.len(),
        )?;
        supported(asr::wmma_linear(
            s,
            self.input_half.slice(0..stacked.len()),
            w.stack.view(),
            self.x.slice_mut(0..rows * h),
            rows,
            width,
            h,
            false,
            1.0,
            None,
            false,
        )?)?;
        let mut embeds = vec![0.0f32; rows * h];
        s.download(self.x.slice(0..rows * h), &mut embeds)?;
        Ok(embeds)
    }

    fn norm_half(&mut self, norm: &Norm, rows: usize, width: usize) -> Result<()> {
        asr::layer_norm_half(
            &self.stream,
            self.x.slice(0..rows * width),
            norm.weight.view(),
            norm.bias.view(),
            self.input_half.slice_mut(0..rows * width),
            int(rows)?,
            int(width)?,
            false,
        )?;
        Ok(())
    }

    /// The logits `[rows * stacking][LOGIT_COLUMNS]` of input rows given in
    /// parts, at positions from 0 on.
    fn run(&mut self, config: &Config, w: &Weights, parts: &[&[f32]]) -> Result<Vec<f32>> {
        let e = &config.encoder;
        let h = e.hidden;
        let mut at = 0;
        for part in parts.iter().filter(|part| !part.is_empty()) {
            self.stream.upload(part, self.wide.slice_mut(at..at + part.len()))?;
            at += part.len();
        }
        let t = at / h;
        asr::layer_norm(
            &self.stream,
            self.wide.slice(0..t * h),
            w.input_norm.weight.view(),
            w.input_norm.bias.view(),
            self.x.slice_mut(0..t * h),
            int(t)?,
            int(h)?,
        )?;
        let padded = t.next_multiple_of(16) * h;
        let up = e.intermediate;
        for layer in &w.layers {
            self.norm_half(&layer.attention_norm, t, h)?;
            let s = &self.stream;
            supported(asr::wmma_linear(
                s,
                self.input_half.slice(0..t * h),
                layer.qkv.view(),
                self.wide.slice_mut(0..t * 3 * h),
                t,
                h,
                3 * h,
                false,
                1.0,
                None,
                false,
            )?)?;
            k::split_heads(
                s,
                self.wide.slice(0..t * 3 * h),
                w.rope.slice(0..t * (h / e.heads)),
                self.q.slice_mut(0..padded),
                self.k.slice_mut(0..padded),
                self.v.slice_mut(0..padded),
                t,
                e.heads,
            )?;
            supported(k::attention(
                s,
                self.q.slice(0..padded),
                self.k.slice(0..padded),
                self.v.slice(0..padded),
                self.wide_half.slice_mut(0..t * h),
                t,
                e.heads,
            )?)?;
            linear(
                s,
                self.wide_half.slice(0..t * h),
                &layer.out,
                self.x.slice_mut(0..t * h),
                t,
                true,
            )?;

            self.norm_half(&layer.mlp_norm, t, h)?;
            let s = &self.stream;
            linear(
                s,
                self.input_half.slice(0..t * h),
                &layer.up,
                self.wide.slice_mut(0..t * up),
                t,
                false,
            )?;
            k::gelu_half(
                s,
                self.wide.slice(0..t * up),
                self.wide_half.slice_mut(0..t * up),
                t * up,
            )?;
            linear(
                s,
                self.wide_half.slice(0..t * up),
                &layer.down,
                self.x.slice_mut(0..t * h),
                t,
                true,
            )?;
        }

        // The head: projection, sub-pixel convolution to the mel frame rate,
        // two layers after a ReLU each.
        self.norm_half(&w.output_norm, t, h)?;
        let s = &self.stream;
        let head = config.head_hidden;
        let frames = t * e.stacking;
        linear_half(
            s,
            self.input_half.slice(0..t * h),
            &w.project,
            self.k.slice_mut(0..t * head),
            t,
            false,
        )?;
        k::neighbours(
            s,
            self.k.slice(0..t * head),
            self.input_half.slice_mut(0..t * 3 * head),
            t,
            head,
        )?;
        linear_half(
            s,
            self.input_half.slice(0..t * 3 * head),
            &w.upsample,
            self.wide_half.slice_mut(0..frames * head),
            t,
            true,
        )?;
        linear_half(
            s,
            self.wide_half.slice(0..frames * head),
            &w.dense,
            self.q.slice_mut(0..frames * head),
            frames,
            true,
        )?;
        linear(
            s,
            self.q.slice(0..frames * head),
            &w.classify,
            self.logits.slice_mut(0..frames * LOGIT_COLUMNS),
            frames,
            false,
        )?;
        let mut logits = vec![0.0f32; frames * LOGIT_COLUMNS];
        s.download(self.logits.slice(0..logits.len()), &mut logits)?;
        Ok(logits)
    }
}

/// The speakers a [`Session`] has heard: what tells them apart, in host
/// memory (about 1 MB). Sessions started from it know them and give them the
/// same places; it does not change with them.
#[derive(Debug, Clone)]
pub struct Speakers(SpeakerCache);

/// One recording or stream. Feeding the same samples in any split gives the
/// same probabilities. A copy goes on from the same audio by itself.
#[derive(Clone)]
pub struct Session<'m> {
    model: &'m Model,
    windows: Windows,
    features: FeatureStream,
    /// Mel frames not yet stacked to a whole encoder frame.
    mel: Vec<f32>,
    /// Encoder input rows not yet part of a chunk.
    embeds: Vec<f32>,
    cache: SpeakerCache,
    probabilities: Vec<f32>,
    passes: usize,
    compute_ms: f64,
    finished: bool,
}

impl<'m> Session<'m> {
    /// `windows` is one of the model's configuration.
    pub fn new(model: &'m Model, windows: Windows) -> Result<Self> {
        let config = &model.config;
        let cache = SpeakerCache::new(&config.cache, &windows, config.encoder.hidden);
        Self::with_speakers(model, windows, &Speakers(cache))
    }

    /// A new recording or stream in which `speakers` are known. They come
    /// from a session of this checkpoint, with these windows or with others
    /// that keep no more recent frames.
    pub fn with_speakers(
        model: &'m Model,
        windows: Windows,
        Speakers(cache): &Speakers,
    ) -> Result<Self> {
        let config = &model.config;
        let rows = config.pass_rows(&windows);
        if windows.chunk == 0 || rows > model.rows {
            return Err(failed("unsupported windows"));
        }
        if !cache.fits(&config.cache, config.encoder.hidden) {
            return Err(failed("the speakers were heard by another model"));
        }
        if cache.frames() + windows.chunk + windows.lookahead > rows {
            return Err(failed("the speakers were heard with longer windows"));
        }
        Ok(Self {
            model,
            windows,
            features: FeatureStream::new(&config.features, config.encoder.mel_bins)?,
            mel: Vec::new(),
            embeds: Vec::new(),
            cache: cache.clone().with_windows(&windows),
            probabilities: Vec::new(),
            passes: 0,
            compute_ms: 0.0,
            finished: false,
        })
    }

    /// The speakers in the audio of the passes so far, after
    /// [`Self::finish`] in all of it.
    pub fn speakers(&self) -> Speakers {
        Speakers(self.cache.clone())
    }

    /// The speaker probabilities so far, `[frames][speakers]`, a frame per
    /// 10 ms.
    pub fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }

    pub fn take_probabilities(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.probabilities)
    }

    /// Encoder passes so far.
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// Milliseconds the passes took, without waits for other sessions.
    pub fn compute_ms(&self) -> f64 {
        self.compute_ms
    }

    /// Appends samples and runs the passes whose look-ahead is complete.
    pub fn push(&mut self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<()> {
        if self.finished {
            return Err(failed("push after finish"));
        }
        // The features never hold a whole recording.
        for block in samples.chunks(30 * self.model.config.features.sample_rate) {
            self.features.push(block, &mut self.mel);
            self.run(false, cancelled)?;
        }
        Ok(())
    }

    /// Ends the audio: the frames of its complete 10 ms steps, the last
    /// stacked frame filled up with zeros.
    pub fn finish(&mut self, cancelled: &dyn Fn() -> bool) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let total = self.features.frames_for(self.features.samples());
        self.features.flush(total, &mut self.mel);
        let e = &self.model.config.encoder;
        let filled = self.mel.len().next_multiple_of(e.stacking * e.mel_bins);
        let padding = (filled - self.mel.len()) / e.mel_bins;
        self.mel.resize(filled, 0.0);
        self.run(true, cancelled)?;
        let frames = self.probabilities.len() - padding * self.model.config.speakers();
        self.probabilities.truncate(frames);
        Ok(())
    }

    fn run(&mut self, last: bool, cancelled: &dyn Fn() -> bool) -> Result<()> {
        let hidden = self.model.config.encoder.hidden;
        self.embed(cancelled)?;
        let Windows { chunk, lookahead, whole_tail, .. } = self.windows;
        loop {
            let rows = self.embeds.len() / hidden;
            let taken = if rows >= chunk + lookahead && rows > 0 {
                chunk
            } else if last && rows > 0 {
                if whole_tail { rows } else { rows.min(chunk) }
            } else {
                return Ok(());
            };
            self.pass(taken, rows.min(taken + lookahead), cancelled)?;
            self.embeds.drain(..taken * hidden);
        }
    }

    /// Projects the whole stacked mel frames pending.
    fn embed(&mut self, cancelled: &dyn Fn() -> bool) -> Result<()> {
        let model = self.model;
        let e = &model.config.encoder;
        let width = e.stacking * e.mel_bins;
        let whole = self.mel.len() / width * width;
        if whole == 0 {
            return Ok(());
        }
        let embeds = model.on_device(cancelled, &mut self.compute_ms, |device| {
            let mut embeds = Vec::with_capacity(whole / width * e.hidden);
            for block in self.mel[..whole].chunks(model.rows * width) {
                embeds.extend(device.embed(&model.config, &model.weights, block)?);
            }
            Ok(embeds)
        })?;
        self.embeds.extend(embeds);
        self.mel.drain(..whole);
        Ok(())
    }

    /// Runs the encoder over the cache and the first `rows` pending rows,
    /// the first `chunk` of which are new.
    fn pass(&mut self, chunk: usize, rows: usize, cancelled: &dyn Fn() -> bool) -> Result<()> {
        let model = self.model;
        let config = &model.config;
        let hidden = config.encoder.hidden;
        let factor = config.encoder.stacking;
        let speakers = config.speakers();
        let [cache, fifo] = self.cache.rows();
        let parts = [cache, fifo, &self.embeds[..rows * hidden]];
        let logits = model.on_device(cancelled, &mut self.compute_ms, |device| {
            device.run(config, &model.weights, &parts)
        })?;
        self.passes += 1;
        let before = self.cache.frames();
        let probabilities: Vec<f32> = logits
            .as_chunks::<LOGIT_COLUMNS>()
            .0
            .iter()
            .take((before + chunk) * factor)
            .flat_map(|row| row[..speakers].iter().map(|&logit| 1.0 / (1.0 + (-logit).exp())))
            .collect();
        if probabilities.iter().any(|p| !p.is_finite()) {
            return Err(failed("the model produced probabilities that are not finite"));
        }
        // The cache scores encoder frames: the mean of their output frames.
        let pooled: Vec<f32> = probabilities
            .chunks_exact(factor * speakers)
            .flat_map(|frame| {
                (0..speakers).map(move |speaker| {
                    let sum: f32 = frame.iter().skip(speaker).step_by(speakers).sum();
                    sum / factor as f32
                })
            })
            .collect();
        self.cache.update(&self.embeds[..chunk * hidden], &pooled, &model.weights.silence);
        self.probabilities.extend_from_slice(&probabilities[before * factor * speakers..]);
        Ok(())
    }
}
