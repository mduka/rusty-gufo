//! The network: 16 kHz samples in, a print of [`EMBEDDING`] values out.
//!
//! An activation is always `[frames][COLUMNS]` in memory, whether a stage
//! reads it as an image `[frames][bins][channels]` or as one row per frame.
//! Batch norms are folded into the matrices beside them. The matrices are
//! float16 tiles for the matrix cores with float32 sums; the residual
//! streams, norms and biases are float32, everything between them float16.

use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use gufo_core::cancellable_gate::CancellableGate;
use gufo_hip::{DeviceBuffer, DeviceTensor, F16, Launch, Stream};
pub use gufo_nemotron_asr::model::Error;
use gufo_nemotron_asr::weights::{Uploader, alloc, bytes_of};
use gufo_nemotron_asr_kernels as asr;
use gufo_nemotron_diarization_kernels as diarization;
use gufo_redimnet2_kernels as k;

use crate::checkpoint::Checkpoint;
use crate::config::{
    self, COLUMNS, EMBEDDING, FRAME_STEP, HEADS, LAST_BINS, POOL_WIDTH, POOLED_CHANNELS, STAGES,
    STEM, Stage, TAPS,
};
use crate::features::{BINS, Features, HOP, SAMPLE_RATE};

/// Dimensions of an attention head's operands; narrower heads are padded.
const HEAD_DIM: usize = 64;
/// Values per frame of the attention's output and of its queries, keys and
/// values.
const HEADS_WIDTH: usize = HEADS * HEAD_DIM;
/// Frames of a pass at most: the attention takes no more.
const MAX_FRAMES: usize = 1008;
/// A recording is heard in parts of at most ten seconds.
const LONGEST: usize = 10 * SAMPLE_RATE;
const _: () = assert!(LONGEST / HOP <= MAX_FRAMES);
/// A shorter one is repeated up to two seconds, which tells voices apart
/// better than the clip alone.
const SHORTEST: usize = 2 * SAMPLE_RATE;
/// Values per frame at the pooling.
const POOLED: usize = LAST_BINS * POOLED_CHANNELS;
/// Outputs the stages read: the stem's and every stage's.
const SOURCES: usize = STAGES.len() + 1;
/// The widest image of a stage, before its bins merge.
const WIDEST: usize = {
    let (mut bins, mut widest, mut stage) = (BINS, COLUMNS, 0);
    while stage < STAGES.len() {
        bins /= STAGES[stage].bin_step;
        let width = bins * STAGES[stage].channels;
        widest = if width > widest { width } else { widest };
        stage += 1;
    }
    widest
};

type Result<T> = std::result::Result<T, Error>;

fn failed(message: impl Into<String>) -> Error {
    Error::Failed(message.into())
}

fn supported(launch: Launch) -> Result<()> {
    match launch {
        Launch::Launched => Ok(()),
        Launch::Unsupported => Err(failed("unsupported kernel shape")),
    }
}

/// The matrix cores take columns in blocks of 32.
fn padded(width: usize) -> usize {
    width.next_multiple_of(32)
}

/// A matrix `[outputs][inputs]` with its bias, on the host.
struct Dense {
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

impl Dense {
    /// The matrix with every output and input moved to where `outputs` and
    /// `inputs` put it, among zeros.
    fn placed(
        &self,
        (outputs, output): (usize, impl Fn(usize) -> usize),
        (inputs, input): (usize, impl Fn(usize) -> usize),
    ) -> Self {
        let mut weight = vec![0.0; outputs * inputs];
        let mut bias = vec![0.0; outputs];
        for (o, row) in self.weight.chunks_exact(self.inputs).enumerate() {
            let to = output(o);
            bias[to] = self.bias[o];
            for (i, &value) in row.iter().enumerate() {
                weight[to * inputs + input(i)] = value;
            }
        }
        Self { weight, bias, inputs, outputs }
    }

    /// The matrix with a norm of its outputs: `scale * y + shift`.
    fn then(mut self, norm: &Affine) -> Self {
        for (row, scale) in self.weight.chunks_exact_mut(self.inputs).zip(&norm.scale) {
            row.iter_mut().for_each(|value| *value *= scale);
        }
        for ((bias, scale), shift) in self.bias.iter_mut().zip(&norm.scale).zip(&norm.shift) {
            *bias = *bias * scale + shift;
        }
        self
    }

    /// The matrix with a norm of its inputs: `scale * x + shift`.
    fn after(mut self, norm: &Affine) -> Self {
        for (row, bias) in self.weight.chunks_exact_mut(self.inputs).zip(&mut self.bias) {
            for ((value, scale), shift) in row.iter_mut().zip(&norm.scale).zip(&norm.shift) {
                *bias += *value * shift;
                *value *= scale;
            }
        }
        self
    }
}

/// A batch norm with its running statistics: `scale * x + shift`.
struct Affine {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

/// Reads tensors by the names inside the network.
struct Source {
    file: Checkpoint,
}

impl Source {
    fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.file.values(&format!("_orig_mod.encoder.model.{name}"), shape)?)
    }

    /// `name.weight [outputs][inputs]` with `ones` more dimensions of size 1,
    /// and `name.bias`.
    fn dense(&self, name: &str, outputs: usize, inputs: usize, ones: usize) -> Result<Dense> {
        let shape: Vec<usize> =
            [outputs, inputs].into_iter().chain(std::iter::repeat_n(1, ones)).collect();
        Ok(Dense {
            weight: self.values(&format!("{name}.weight"), &shape)?,
            bias: self.values(&format!("{name}.bias"), &[outputs])?,
            inputs,
            outputs,
        })
    }

    fn batch_norm(&self, name: &str, width: usize, epsilon: f32) -> Result<Affine> {
        let part = |part: &str| self.values(&format!("{name}.{part}"), &[width]);
        let (weight, bias) = (part("weight")?, part("bias")?);
        let (mean, variance) = (part("running_mean")?, part("running_var")?);
        let scale: Vec<f32> =
            weight.iter().zip(&variance).map(|(w, v)| w / (v + epsilon).sqrt()).collect();
        let shift = bias.iter().zip(&mean).zip(&scale).map(|((b, m), s)| b - m * s).collect();
        Ok(Affine { scale, shift })
    }

    /// The softmax over the `sources` a stage sums, for each column.
    fn shares(&self, name: &str, sources: usize) -> Result<Vec<f32>> {
        let mut shares = self.values(name, &[1, sources, COLUMNS, 1])?;
        for column in 0..COLUMNS {
            let of = |source: usize| source * COLUMNS + column;
            let best = (0..sources).map(|s| shares[of(s)]).fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = (0..sources).map(|s| (shares[of(s)] - best).exp()).sum();
            for source in 0..sources {
                shares[of(source)] = (shares[of(source)] - best).exp() / total;
            }
        }
        Ok(shares)
    }
}

/// A matrix in tiles and its bias.
struct Linear {
    tiles: DeviceTensor<F16>,
    bias: DeviceTensor<f32>,
    inputs: usize,
    outputs: usize,
}

fn upload(load: &mut Uploader<'_>, dense: &Dense) -> Result<Linear> {
    let Dense { inputs, outputs, .. } = *dense;
    Ok(Linear {
        tiles: load.upload_tiles_bytes(&bytes_of(&dense.weight), outputs, inputs)?,
        bias: load.upload_values(&dense.bias)?,
        inputs,
        outputs,
    })
}

struct Norm {
    weight: DeviceTensor<f32>,
    bias: DeviceTensor<f32>,
}

fn load_norm(load: &Uploader<'_>, source: &Source, name: &str, width: usize) -> Result<Norm> {
    Ok(Norm {
        weight: load.upload_values(&source.values(&format!("{name}.weight"), &[width])?)?,
        bias: load.upload_values(&source.values(&format!("{name}.bias"), &[width])?)?,
    })
}

/// A residual block: two depthwise convolutions, each with a matrix behind
/// it, and a norm between the two.
struct Block {
    first: DeviceTensor<f32>,
    first_mix: Linear,
    scale: DeviceTensor<f32>,
    shift: DeviceTensor<f32>,
    second: DeviceTensor<f32>,
    second_mix: Linear,
}

/// A convolution over time of every column, and the matrix behind it.
struct Temporal {
    taps: usize,
    weight: DeviceTensor<f32>,
    bias: DeviceTensor<f32>,
    mix: Linear,
}

struct StageWeights {
    shape: Stage,
    /// Frames this stage's input merges into one.
    frame_step: usize,
    /// Bins and channels of its input, and the bins of its image.
    input_bins: usize,
    input_channels: usize,
    bins: usize,
    groups: usize,
    shares: DeviceTensor<f32>,
    patch: DeviceTensor<f32>,
    patch_bias: DeviceTensor<f32>,
    blocks: Vec<Block>,
    /// To the channels that make [`COLUMNS`] with the image's bins, where the
    /// blocks have others.
    shrink: Option<Linear>,
    reduce: Linear,
    reduce_norm: Norm,
    temporal: Vec<Temporal>,
    qkv: Linear,
    attention: Linear,
    attention_norm: Norm,
    up: Linear,
    down: Linear,
    down_norm: Norm,
    expand: Linear,
}

struct Weights {
    stem: DeviceTensor<f32>,
    stem_bias: DeviceTensor<f32>,
    stem_norm: Norm,
    stages: Vec<StageWeights>,
    shares: DeviceTensor<f32>,
    head: Linear,
    pool_in: Linear,
    /// The same outputs from the recording's means and deviations.
    pool_context: Linear,
    pool_out: Linear,
    /// Rows a source holds for how many frames, as powers of two.
    shifts: DeviceTensor<u32>,
    /// The attention's positions: none.
    rope: DeviceTensor<f32>,
    /// From the pooled moments to the print, on the host.
    print: Dense,
}

fn load_block(
    load: &mut Uploader<'_>,
    source: &Source,
    name: &str,
    channels: usize,
) -> Result<Block> {
    let name = format!("{name}.conv_block");
    let depthwise = |part: &str| source.values(&format!("{name}.{part}"), &[channels, 1, 3, 3]);
    let between = source.batch_norm(&format!("{name}.bn1"), channels, 1e-5)?;
    let last = source.batch_norm(&format!("{name}.bn2"), channels, 1e-5)?;
    let first_mix = source.dense(&format!("{name}.conv1pw"), channels, channels, 2)?;
    let second_mix = source.dense(&format!("{name}.conv2pw"), channels, channels, 2)?.then(&last);
    Ok(Block {
        first: load.upload_values(&depthwise("conv1.weight")?)?,
        first_mix: upload(load, &first_mix)?,
        scale: load.upload_values(&between.scale)?,
        shift: load.upload_values(&between.shift)?,
        second: load.upload_values(&depthwise("conv2.weight")?)?,
        second_mix: upload(load, &second_mix)?,
    })
}

fn load_temporal(
    load: &mut Uploader<'_>,
    source: &Source,
    name: &str,
    width: usize,
    taps: usize,
) -> Result<Temporal> {
    let norm = source.batch_norm(&format!("{name}.norm"), width, 1e-5)?;
    let convolution = Dense {
        weight: source.values(&format!("{name}.dwconvs.0.weight"), &[width, 1, taps])?,
        bias: source.values(&format!("{name}.dwconvs.0.bias"), &[width])?,
        inputs: taps,
        outputs: width,
    };
    let convolution = convolution.then(&norm).placed((padded(width), |o| o), (taps, |i| i));
    let mix = source.dense(&format!("{name}.pwconv1"), width, width, 1)?;
    Ok(Temporal {
        taps,
        weight: load.upload_values(&convolution.weight)?,
        bias: load.upload_values(&convolution.bias)?,
        mix: upload(load, &square(&mix))?,
    })
}

/// A matrix padded with zeros to what the matrix cores take.
fn square(dense: &Dense) -> Dense {
    dense.placed((padded(dense.outputs), |o| o), (padded(dense.inputs), |i| i))
}

/// Queries, keys and values as one matrix, `[q heads | k heads | v heads]` of
/// [`HEAD_DIM`] each, and the matrix behind the heads. The kernel divides the
/// scores by sqrt([`HEAD_DIM`]); the queries make up for narrower heads.
fn load_attention(
    load: &mut Uploader<'_>,
    source: &Source,
    name: &str,
    width: usize,
) -> Result<(Linear, Linear)> {
    let dim = width / HEADS;
    let place = |i: usize| i / dim * HEAD_DIM + i % dim;
    let stride = padded(width);
    let mut qkv = Dense {
        weight: Vec::with_capacity(3 * HEADS_WIDTH * stride),
        bias: Vec::with_capacity(3 * HEADS_WIDTH),
        inputs: stride,
        outputs: 3 * HEADS_WIDTH,
    };
    let rescale = Affine {
        scale: vec![(HEAD_DIM as f32 / dim as f32).sqrt(); HEADS_WIDTH],
        shift: vec![0.0; HEADS_WIDTH],
    };
    for part in ["q_proj", "k_proj", "v_proj"] {
        let dense = source.dense(&format!("{name}.{part}"), width, width, 0)?;
        let mut placed = dense.placed((HEADS_WIDTH, place), (stride, |i| i));
        if part == "q_proj" {
            placed = placed.then(&rescale);
        }
        qkv.weight.extend(placed.weight);
        qkv.bias.extend(placed.bias);
    }
    let out = source.dense(&format!("{name}.out_proj"), width, width, 0)?;
    let out = out.placed((stride, |o| o), (HEADS_WIDTH, place));
    Ok((upload(load, &qkv)?, upload(load, &out)?))
}

fn greatest_common_divisor(a: usize, b: usize) -> usize {
    if b == 0 { a } else { greatest_common_divisor(b, a % b) }
}

fn load_stages(load: &mut Uploader<'_>, source: &Source) -> Result<Vec<StageWeights>> {
    let (mut bins, mut frame_step) = (BINS, 1);
    let mut stages = Vec::with_capacity(STAGES.len());
    for (index, shape) in STAGES.into_iter().enumerate() {
        let Stage { channels, width, .. } = shape;
        let input_bins = bins;
        let input_channels = COLUMNS / bins;
        bins /= shape.bin_step;
        frame_step *= shape.frame_step;
        let groups = greatest_common_divisor(input_channels, channels);
        // The layers' numbers go on from the sum and the patches.
        let stage = format!("backbone.stage{index}");
        let blocks = (0..shape.blocks)
            .map(|block| load_block(load, source, &format!("{stage}.{}", 3 + block), channels))
            .collect::<Result<_>>()?;
        let mut next = 3 + shape.blocks;
        let shrink = if channels * bins == COLUMNS {
            None
        } else {
            let name = format!("{stage}.{next}");
            next += 1;
            let norm = source.batch_norm(&format!("{name}.1"), COLUMNS / bins, 1e-6)?;
            let dense = source.dense(&format!("{name}.0"), COLUMNS / bins, channels, 2)?;
            Some(upload(load, &dense.then(&norm))?)
        };
        let time = format!("{stage}.{}", next + 1);
        let layer = format!("{time}.tcm.{}", TAPS.len());
        let temporal = TAPS
            .into_iter()
            .enumerate()
            .map(|(i, taps)| load_temporal(load, source, &format!("{time}.tcm.{i}"), width, taps))
            .collect::<Result<_>>()?;
        let (qkv, attention) = load_attention(load, source, &format!("{layer}.attention"), width)?;
        let stride = padded(width);
        let reduce = source.dense(&format!("{time}.red_dim_conv.0"), width, COLUMNS, 1)?;
        let up = format!("{layer}.feed_forward.intermediate_dense");
        let down = format!("{layer}.feed_forward.output_dense");
        let expand = source.dense(&format!("{time}.exp_dim_conv"), COLUMNS, width, 1)?;
        let shares = source.shares(&format!("{stage}.0.w"), index + 1)?;
        let patch = source.values(
            &format!("{stage}.2.weight"),
            &[channels, input_channels / groups, shape.bin_step, frame_step],
        )?;
        let patch_bias = source.values(&format!("{stage}.2.bias"), &[channels])?;
        stages.push(StageWeights {
            shape,
            frame_step,
            input_bins,
            input_channels,
            bins,
            groups,
            shares: load.upload_values(&shares)?,
            patch: load.upload_values(&patch)?,
            patch_bias: load.upload_values(&patch_bias)?,
            blocks,
            shrink,
            reduce: upload(load, &square(&reduce))?,
            reduce_norm: load_norm(load, source, &format!("{time}.red_dim_conv.1"), width)?,
            temporal,
            qkv,
            attention,
            attention_norm: load_norm(load, source, &format!("{layer}.layer_norm"), width)?,
            up: upload(load, &square(&source.dense(&up, width, width, 0)?))?,
            down: upload(load, &square(&source.dense(&down, width, width, 0)?))?,
            down_norm: load_norm(load, source, &format!("{layer}.final_layer_norm"), width)?,
            expand: upload(load, &expand.placed((COLUMNS, |o| o), (stride, |i| i)))?,
        });
    }
    Ok(stages)
}

fn load_weights(root: &Path, stream: &Stream) -> Result<Weights> {
    let source = Source { file: Checkpoint::open(&root.join(config::WEIGHTS))? };
    let load = &mut Uploader::new(stream);
    let stages = load_stages(load, &source)?;
    let mut shifts = vec![0u32];
    shifts.extend(stages.iter().map(|stage| stage.frame_step.trailing_zeros()));

    // The network pools `[channel][bin]`, the device holds `[bin][channel]`.
    let ours = |theirs: usize| theirs % LAST_BINS * POOLED_CHANNELS + theirs / LAST_BINS;
    let pool = source.dense("pool.linear1", POOL_WIDTH, 3 * POOLED, 1)?;
    // Its inputs: the frame, then the means and deviations of all frames.
    let part = |begin: usize, len: usize, bias: Vec<f32>| {
        let rows = pool.weight.as_chunks::<{ 3 * POOLED }>().0.iter();
        let weight = rows.flat_map(|row| &row[begin..begin + len]).copied().collect();
        Dense { weight, bias, inputs: len, outputs: POOL_WIDTH }
    };
    let moment = |i: usize| i / POOLED * POOLED + ours(i % POOLED);
    let pool_in = part(0, POOLED, vec![0.0; POOL_WIDTH]);
    let pool_context = part(POOLED, 2 * POOLED, pool.bias.clone());
    let pool_out = source.dense("pool.linear2", POOLED, POOL_WIDTH, 1)?;
    let norm = source.batch_norm("bn", 2 * POOLED, 1e-5)?;
    let print = source.dense("linear", EMBEDDING, 2 * POOLED, 0)?.after(&norm);

    let channels = COLUMNS / LAST_BINS;
    let mut rope = vec![0.0f32; MAX_FRAMES * HEAD_DIM];
    for row in rope.as_chunks_mut::<HEAD_DIM>().0 {
        row[..HEAD_DIM / 2].fill(1.0);
    }
    let mut shift_buffer = alloc::<u32>(stream, shifts.len())?;
    stream.upload(&shifts, shift_buffer.slice_mut(0..shifts.len()))?;
    let weights = Weights {
        stem: load.upload_values(&source.values("backbone.stem.0.weight", &[STEM, 1, 3, 3])?)?,
        stem_bias: load.upload_values(&source.values("backbone.stem.0.bias", &[STEM])?)?,
        stem_norm: load_norm(load, &source, "backbone.stem.1", STEM)?,
        stages,
        shares: load.upload_values(&source.shares("backbone.fin_wght1d.w", SOURCES)?)?,
        head: upload(load, &source.dense("backbone.head", POOLED_CHANNELS, channels, 2)?)?,
        pool_in: upload(load, &pool_in.placed((POOL_WIDTH, |o| o), (POOLED, ours)))?,
        pool_context: upload(
            load,
            &pool_context.placed((POOL_WIDTH, |o| o), (2 * POOLED, moment)),
        )?,
        pool_out: upload(load, &pool_out.placed((POOLED, ours), (POOL_WIDTH, |i| i)))?,
        shifts: shift_buffer.freeze(stream)?,
        rope: load.upload_values(&rope)?,
        print: print.placed((EMBEDDING, |o| o), (2 * POOLED, moment)),
    };
    source.file.release_pages();
    Ok(weights)
}

/// The stream and buffers of a pass over up to `frames` frames. Fields drop
/// in order: the buffers before their stream.
struct PassDevice {
    frames: usize,
    /// The outputs the stages read, `[SOURCES][frames][COLUMNS]`.
    sources: DeviceBuffer<F16>,
    /// The residual stream of the images and of the stages.
    x: DeviceBuffer<f32>,
    /// Operands of the products.
    a: DeviceBuffer<F16>,
    b: DeviceBuffer<F16>,
    /// The residual stream over time, and what its products write.
    y: DeviceBuffer<f32>,
    z: DeviceBuffer<f32>,
    q: DeviceBuffer<F16>,
    k: DeviceBuffer<F16>,
    v: DeviceBuffer<F16>,
    moments: DeviceBuffer<f32>,
    stream: Stream,
}

/// `$y[rows][outputs] = $x Wᵀ + bias` in float32, plus `$y` with `add`, then
/// ReLU with `relu`.
fn product(
    stream: &Stream,
    x: &DeviceBuffer<F16>,
    weights: &Linear,
    y: &mut DeviceBuffer<f32>,
    rows: usize,
    add: bool,
    relu: bool,
) -> Result<()> {
    supported(asr::wmma_linear(
        stream,
        x.slice(0..rows * weights.inputs),
        weights.tiles.view(),
        y.slice_mut(0..rows * weights.outputs),
        rows,
        weights.inputs,
        weights.outputs,
        add,
        1.0,
        Some(weights.bias.view()),
        relu,
    )?)
}

/// `to = from` as float16 over `len` elements.
fn halve(
    stream: &Stream,
    from: &DeviceBuffer<f32>,
    to: &mut DeviceBuffer<F16>,
    len: usize,
) -> Result<()> {
    Ok(asr::to_half(stream, from.slice(0..len), to.slice_mut(0..len), len)?)
}

fn normalize(
    stream: &Stream,
    x: &mut DeviceBuffer<f32>,
    norm: &Norm,
    rows: usize,
    width: usize,
) -> Result<()> {
    let stride = padded(width);
    let row = x.slice_mut(0..rows * stride);
    Ok(k::layer_norm(stream, row, norm.weight.view(), norm.bias.view(), rows, width, stride)?)
}

impl PassDevice {
    fn new(frames: usize) -> Result<Self> {
        let stream = Stream::new()?;
        let s = &stream;
        let widest = STAGES.iter().map(|stage| padded(stage.width)).max().unwrap_or_default();
        let heads = frames.next_multiple_of(16) * HEADS_WIDTH;
        Ok(Self {
            frames,
            sources: alloc(s, SOURCES * frames * COLUMNS)?,
            x: alloc(s, frames * WIDEST)?,
            a: alloc(s, frames * WIDEST)?,
            b: alloc(s, frames * WIDEST)?,
            y: alloc(s, frames * widest)?,
            z: alloc(s, frames * POOLED.max(3 * HEADS_WIDTH))?,
            q: alloc(s, heads)?,
            k: alloc(s, heads)?,
            v: alloc(s, heads)?,
            moments: alloc(s, 2 * POOLED)?,
            stream,
        })
    }

    /// `b [frames][COLUMNS]` = the sum of the first `count` sources.
    fn aggregate(
        &mut self,
        w: &Weights,
        shares: &DeviceTensor<f32>,
        count: usize,
        t: usize,
    ) -> Result<()> {
        k::aggregate(
            &self.stream,
            self.sources.slice(0..count * t * COLUMNS),
            shares.view(),
            w.shifts.slice(0..count),
            self.b.slice_mut(0..t * COLUMNS),
            count,
            t,
            COLUMNS,
        )?;
        Ok(())
    }

    /// `x` becomes the source `index` of passes over `t` frames.
    fn keep(&mut self, index: usize, rows: usize, t: usize) -> Result<()> {
        let begin = index * t * COLUMNS;
        let len = rows * COLUMNS;
        asr::to_half(
            &self.stream,
            self.x.slice(0..len),
            self.sources.slice_mut(begin..begin + len),
            len,
        )?;
        Ok(())
    }

    /// The residual blocks over the image in `x`.
    fn blocks(&mut self, stage: &StageWeights, rows: usize) -> Result<()> {
        let s = &self.stream;
        let (bins, channels) = (stage.bins, stage.shape.channels);
        let cells = rows * bins;
        let len = cells * channels;
        for block in &stage.blocks {
            k::depthwise(
                s,
                self.x.slice(0..len),
                block.first.view(),
                self.a.slice_mut(0..len),
                rows,
                bins,
                channels,
            )?;
            let mix = &block.first_mix;
            supported(asr::wmma_linear_half(
                s,
                self.a.slice(0..len),
                mix.tiles.view(),
                self.b.slice_mut(0..len),
                cells,
                mix.inputs,
                mix.outputs,
                Some(mix.bias.view()),
                true,
            )?)?;
            k::depthwise_scaled(
                s,
                self.b.slice(0..len),
                block.scale.view(),
                block.shift.view(),
                block.second.view(),
                self.a.slice_mut(0..len),
                rows,
                bins,
                channels,
            )?;
            product(s, &self.a, &block.second_mix, &mut self.x, cells, true, true)?;
        }
        if let Some(shrink) = &stage.shrink {
            halve(s, &self.x, &mut self.a, len)?;
            product(s, &self.a, shrink, &mut self.x, cells, false, false)?;
        }
        Ok(())
    }

    /// The network over time, added to the rows in `x`.
    fn over_time(&mut self, w: &Weights, stage: &StageWeights, rows: usize) -> Result<()> {
        let s = &self.stream;
        let width = stage.shape.width;
        let stride = padded(width);
        let len = rows * stride;
        halve(s, &self.x, &mut self.a, rows * COLUMNS)?;
        product(s, &self.a, &stage.reduce, &mut self.y, rows, false, false)?;
        normalize(s, &mut self.y, &stage.reduce_norm, rows, width)?;
        for layer in &stage.temporal {
            k::temporal_gelu(
                s,
                self.y.slice(0..len),
                layer.weight.view(),
                layer.bias.view(),
                self.a.slice_mut(0..len),
                rows,
                stride,
                layer.taps,
            )?;
            product(s, &self.a, &layer.mix, &mut self.y, rows, true, false)?;
        }

        halve(s, &self.y, &mut self.a, len)?;
        product(s, &self.a, &stage.qkv, &mut self.z, rows, false, false)?;
        let heads = rows.next_multiple_of(16) * HEADS_WIDTH;
        diarization::split_heads(
            s,
            self.z.slice(0..rows * 3 * HEADS_WIDTH),
            w.rope.slice(0..rows * HEAD_DIM),
            self.q.slice_mut(0..heads),
            self.k.slice_mut(0..heads),
            self.v.slice_mut(0..heads),
            rows,
            HEADS,
        )?;
        supported(diarization::attention(
            s,
            self.q.slice(0..heads),
            self.k.slice(0..heads),
            self.v.slice(0..heads),
            self.a.slice_mut(0..rows * HEADS_WIDTH),
            rows,
            HEADS,
        )?)?;
        product(s, &self.a, &stage.attention, &mut self.y, rows, true, false)?;
        normalize(s, &mut self.y, &stage.attention_norm, rows, width)?;

        halve(s, &self.y, &mut self.a, len)?;
        product(s, &self.a, &stage.up, &mut self.z, rows, false, false)?;
        k::gelu_tanh_half(s, self.z.slice(0..len), self.a.slice_mut(0..len), len)?;
        product(s, &self.a, &stage.down, &mut self.y, rows, true, false)?;
        normalize(s, &mut self.y, &stage.down_norm, rows, width)?;

        halve(s, &self.y, &mut self.a, len)?;
        product(s, &self.a, &stage.expand, &mut self.x, rows, true, false)
    }

    /// The pooled moments of mel frames `[t][BINS]`, `t` a multiple of
    /// [`FRAME_STEP`].
    fn run(&mut self, w: &Weights, mel: &[f32]) -> Result<Vec<f32>> {
        let t = mel.len() / BINS;
        self.stream.upload(mel, self.z.slice_mut(0..mel.len()))?;
        k::stem(
            &self.stream,
            self.z.slice(0..mel.len()),
            w.stem.view(),
            w.stem_bias.view(),
            self.x.slice_mut(0..t * COLUMNS),
            t,
            BINS,
            STEM,
        )?;
        normalize(&self.stream, &mut self.x, &w.stem_norm, t * BINS, STEM)?;
        self.keep(0, t, t)?;
        for (index, stage) in w.stages.iter().enumerate() {
            self.aggregate(w, &stage.shares, index + 1, t)?;
            let rows = t / stage.frame_step;
            let channels = stage.shape.channels;
            k::patch(
                &self.stream,
                self.b.slice(0..t * COLUMNS),
                stage.patch.view(),
                stage.patch_bias.view(),
                self.x.slice_mut(0..rows * stage.bins * channels),
                t,
                stage.input_bins,
                stage.input_channels,
                channels,
                stage.shape.bin_step,
                stage.frame_step,
                stage.groups,
            )?;
            self.blocks(stage, rows)?;
            self.over_time(w, stage, rows)?;
            self.keep(index + 1, rows, t)?;
        }

        self.aggregate(w, &w.shares, SOURCES, t)?;
        let s = &self.stream;
        product(s, &self.b, &w.head, &mut self.x, t * LAST_BINS, false, false)?;
        let len = t * POOLED;
        k::moments(s, self.x.slice(0..len), self.a.slice_mut(0..2 * POOLED), t, POOLED)?;
        product(s, &self.a, &w.pool_context, &mut self.y, 1, false, false)?;
        halve(s, &self.x, &mut self.a, len)?;
        let pool = &w.pool_in;
        supported(asr::wmma_linear(
            s,
            self.a.slice(0..len),
            pool.tiles.view(),
            self.z.slice_mut(0..t * POOL_WIDTH),
            t,
            pool.inputs,
            pool.outputs,
            false,
            1.0,
            Some(self.y.slice(0..POOL_WIDTH)),
            false,
        )?)?;
        let width = t * POOL_WIDTH;
        k::tanh_half(s, self.z.slice(0..width), self.a.slice_mut(0..width), width)?;
        product(s, &self.a, &w.pool_out, &mut self.z, t, false, false)?;
        k::attentive_pool(
            s,
            self.x.slice(0..len),
            self.z.slice(0..len),
            self.moments.slice_mut(0..2 * POOLED),
            t,
            POOLED,
        )?;
        let mut moments = vec![0.0f32; 2 * POOLED];
        s.download(self.moments.slice(0..moments.len()), &mut moments)?;
        Ok(moments)
    }
}

/// The loaded network.
pub struct Model {
    features: Features,
    weights: Weights,
    /// The buffers of the one pass that computes at a time, as long as the
    /// longest part so far; `None` before the first pass, during one and
    /// after a failed one.
    device: Mutex<Option<PassDevice>>,
    /// Passes compute in the order callers ask.
    gate: CancellableGate,
}

/// `values` scaled to length 1.
fn unit(mut values: Vec<f32>) -> Vec<f32> {
    let length = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if length > 0.0 {
        values.iter_mut().for_each(|value| *value /= length);
    }
    values
}

impl Model {
    /// Loads the Hugging Face directory of ReDimNet2+.
    pub fn load(root: &Path) -> std::result::Result<Self, String> {
        Self::load_inner(root).map_err(|error| format!("ReDimNet2: {error}"))
    }

    fn load_inner(root: &Path) -> Result<Self> {
        config::check_directory(root)?;
        let weights = load_weights(root, &Stream::new()?)?;
        Ok(Self {
            features: Features::default(),
            weights,
            device: Mutex::new(None),
            gate: CancellableGate::default(),
        })
    }

    fn device(&self) -> MutexGuard<'_, Option<PassDevice>> {
        self.device.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The print of the voice in 16 kHz samples, of length 1. The cosine of
    /// two prints is the sum of their products. A clip under two seconds is
    /// repeated up to there; a recording over ten seconds is heard in parts
    /// of equal length, whose prints are averaged.
    pub fn print(&self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        if samples.is_empty() {
            return Err(failed("no audio"));
        }
        if samples.len() < SHORTEST {
            let repeated: Vec<f32> = samples.iter().copied().cycle().take(SHORTEST).collect();
            return self.part(&repeated, cancelled).map(unit);
        }
        let parts = samples.len().div_ceil(LONGEST);
        let mut sum = vec![0.0f32; EMBEDDING];
        for part in 0..parts {
            let at = |part: usize| samples.len() * part / parts;
            let print = unit(self.part(&samples[at(part)..at(part + 1)], cancelled)?);
            sum.iter_mut().zip(print).for_each(|(sum, value)| *sum += value);
        }
        Ok(unit(sum))
    }

    /// The network's output for two to ten seconds, as the reference gives
    /// it.
    pub fn part(&self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        let mut mel = self.features.compute(samples);
        let frames = mel.len() / BINS / FRAME_STEP * FRAME_STEP;
        if frames == 0 || frames > MAX_FRAMES {
            return Err(failed("a part is between 0.05 and 10 seconds long"));
        }
        mel.truncate(frames * BINS);
        let _lease = match self.gate.acquire(cancelled) {
            Ok(lease) => lease,
            Err(_) if cancelled() => return Err(Error::Cancelled),
            Err(error) => return Err(failed(error)),
        };
        // After a failure the stream may be broken: the buffers are dropped.
        let taken = self.device().take().filter(|device| device.frames >= frames);
        let mut device = match taken {
            Some(device) => device,
            None => PassDevice::new(frames)?,
        };
        let moments = device.run(&self.weights, &mel)?;
        *self.device() = Some(device);

        let print = &self.weights.print;
        let rows = print.weight.chunks_exact(print.inputs).zip(&print.bias);
        let print: Vec<f32> = rows
            .map(|(row, bias)| row.iter().zip(&moments).map(|(w, x)| w * x).sum::<f32>() + bias)
            .collect();
        if print.iter().any(|value| !value.is_finite()) {
            return Err(failed("the model produced values that are not finite"));
        }
        Ok(print)
    }
}
