//! The network: 16 kHz samples in, a print of [`EMBEDDING`] values out.
//!
//! An activation is `[frames][columns]`. Batch norms are folded into the
//! matrices before them. The matrices are float16 tiles for the matrix cores
//! with float32 sums; what a product writes is float32, what it reads float16.
//!
//! NeMo pads a recording's frames and masks the padding in every layer, which
//! gives the values of a pass over the recording's own frames, as here.

use std::path::Path;

use gufo_hip::{DeviceBuffer, DeviceTensor, F16, Stream};
pub use gufo_nemotron_asr::model::Error;
use gufo_nemotron_asr::weights::{Uploader, alloc};
use gufo_nemotron_asr_kernels as asr;
use gufo_redimnet2::checkpoint::Checkpoint;
use gufo_redimnet2::dense::{
    HostLinear, Linear, Result, Source, failed, halve, padded, product, supported, upload,
};
use gufo_redimnet2::passes::{Passes, print_of_parts};
use gufo_titanet_kernels as k;

use crate::features::{BINS, Features, HOP, SAMPLE_RATE};

/// The weights inside the model directory, NeMo's archive.
pub const WEIGHTS: &str = "speakerverification_en_titanet_large.nemo";
const STATE_DICT: &str = "model_weights.ckpt";
/// Values of a print.
pub const EMBEDDING: usize = 192;
/// A recording is heard in parts of at most ten seconds.
const LONGEST: usize = 10 * SAMPLE_RATE;
/// A shorter one is repeated up to half a second, so that every filter varies.
const SHORTEST: usize = SAMPLE_RATE / 2;
/// Values per frame between the blocks and at the pooling.
const WIDTH: usize = 1024;
const POOLED: usize = 3 * WIDTH;
/// Width of the pooling's attention.
const POOL_WIDTH: usize = 128;
/// What a block's gate narrows its values to: one in this many.
const SQUEEZE: usize = 8;

/// A block of `layers` convolutions over time of every column, each with a
/// matrix behind it, then a gate per column and, with `residual`, a matrix
/// around it all.
struct Shape {
    inputs: usize,
    outputs: usize,
    taps: usize,
    layers: usize,
    residual: bool,
}

const BLOCKS: [Shape; 5] = [
    Shape { inputs: BINS, outputs: WIDTH, taps: 3, layers: 1, residual: false },
    Shape { inputs: WIDTH, outputs: WIDTH, taps: 7, layers: 3, residual: true },
    Shape { inputs: WIDTH, outputs: WIDTH, taps: 11, layers: 3, residual: true },
    Shape { inputs: WIDTH, outputs: WIDTH, taps: 15, layers: 3, residual: true },
    Shape { inputs: WIDTH, outputs: POOLED, taps: 1, layers: 1, residual: false },
];

struct Layer {
    convolution: DeviceTensor<f32>,
    mix: Linear,
}

struct Block {
    taps: usize,
    layers: Vec<Layer>,
    squeeze: Linear,
    excite: Linear,
    residual: Option<Linear>,
}

struct Weights {
    blocks: Vec<Block>,
    pool_in: Linear,
    /// The same outputs from the recording's means and deviations.
    pool_context: Linear,
    pool_scale: DeviceTensor<f32>,
    pool_shift: DeviceTensor<f32>,
    pool_out: Linear,
    /// From the pooled moments to the print, on the host.
    print: HostLinear,
}

fn load_block(
    load: &mut Uploader<'_>,
    source: &Source,
    index: usize,
    shape: &Shape,
) -> Result<Block> {
    let &Shape { outputs, taps, layers, .. } = shape;
    let name = format!("encoder.encoder.{index}");
    // A pointwise convolution and the batch norm behind it.
    let mix = |convolution: &str, norm: &str, inputs: usize| {
        let norm = source.batch_norm(&format!("{name}.{norm}"), outputs, 1e-3)?;
        let mix = source.matrix(&format!("{name}.{convolution}.conv"), outputs, inputs, 1)?;
        Ok::<_, Error>(mix.then(&norm).square())
    };
    // The numbers count two activations between layers too.
    let part = |layer: usize, part: usize| format!("mconv.{}", 5 * layer + part);
    let gate = format!("{name}.{}.fc", part(layers - 1, 3));
    let layers = (0..layers).map(|layer| {
        let inputs = if layer == 0 { shape.inputs } else { outputs };
        let weight = format!("{name}.{}.conv.weight", part(layer, 0));
        let mut convolution = source.values(&weight, &[inputs, 1, taps])?;
        convolution.resize(padded(inputs) * taps, 0.0);
        Ok(Layer {
            convolution: load.upload_values(&convolution)?,
            mix: upload(load, &mix(&part(layer, 1), &part(layer, 2), inputs)?)?,
        })
    });
    let layers = layers.collect::<Result<_>>()?;
    let narrow = outputs / SQUEEZE;
    let squeeze = source.matrix(&format!("{gate}.0"), narrow, outputs, 0)?;
    let excite = source.matrix(&format!("{gate}.2"), outputs, narrow, 0)?;
    let residual = if shape.residual {
        Some(upload(load, &mix("res.0.0", "res.0.1", shape.inputs)?)?)
    } else {
        None
    };
    Ok(Block {
        taps,
        layers,
        squeeze: upload(load, &squeeze)?,
        excite: upload(load, &excite)?,
        residual,
    })
}

fn load_weights(root: &Path, stream: &Stream) -> Result<Weights> {
    let source = Source::new(Checkpoint::open_packed(&root.join(WEIGHTS), STATE_DICT)?, "");
    let load = &mut Uploader::new(stream);
    let blocks = BLOCKS.iter().enumerate();
    let blocks = blocks.map(|(index, shape)| load_block(load, &source, index, shape));
    let blocks = blocks.collect::<Result<_>>()?;

    let pooling = "decoder._pooling.attention_layer";
    let pool = source.dense(&format!("{pooling}.0.conv_layer"), POOL_WIDTH, 3 * POOLED, 1)?;
    // Its inputs: the frame, then the means and deviations of all frames.
    let (pool_in, pool_context) = pool.split(POOLED);
    let norm = source.batch_norm(&format!("{pooling}.0.bn"), POOL_WIDTH, 1e-5)?;
    let pool_out = source.dense(&format!("{pooling}.2"), POOLED, POOL_WIDTH, 1)?;
    let last = source.batch_norm("decoder.emb_layers.0.0", 2 * POOLED, 1e-5)?;
    let print = source.dense("decoder.emb_layers.0.1", EMBEDDING, 2 * POOLED, 1)?;
    let weights = Weights {
        blocks,
        pool_in: upload(load, &pool_in)?,
        pool_context: upload(load, &pool_context)?,
        pool_scale: load.upload_values(&norm.scale)?,
        pool_shift: load.upload_values(&norm.shift)?,
        pool_out: upload(load, &pool_out)?,
        print: HostLinear::new(&print.after(&last)),
    };
    source.release_pages();
    Ok(weights)
}

/// The stream and buffers of a pass over up to `frames` frames. Fields drop
/// in order: the buffers before their stream.
struct PassDevice {
    frames: usize,
    /// What the blocks read and write, `[frames][columns]`.
    x: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    /// Operands of the products: a layer's and a block's input.
    a: DeviceBuffer<F16>,
    input: DeviceBuffer<F16>,
    /// The recording's moments, and what the products make of them.
    moments: DeviceBuffer<F16>,
    scores: DeviceBuffer<f32>,
    pooled: DeviceBuffer<f32>,
    stream: Stream,
}

impl PassDevice {
    fn new(frames: usize) -> Result<Self> {
        let stream = Stream::new()?;
        let s = &stream;
        Ok(Self {
            frames,
            x: alloc(s, frames * POOLED)?,
            y: alloc(s, frames * POOLED)?,
            a: alloc(s, frames * POOLED)?,
            input: alloc(s, frames * WIDTH)?,
            moments: alloc(s, 2 * POOLED)?,
            scores: alloc(s, POOLED)?,
            pooled: alloc(s, 2 * POOLED)?,
            stream,
        })
    }

    /// `x [t][outputs]` = the block of `x [t][inputs]`.
    fn block(&mut self, block: &Block, t: usize) -> Result<()> {
        let s = &self.stream;
        if let Some(residual) = &block.residual {
            halve(s, &self.x, &mut self.input, t * residual.inputs)?;
        }
        for (index, Layer { convolution, mix }) in block.layers.iter().enumerate() {
            let from = if index == 0 { &self.x } else { &self.y };
            let len = t * mix.inputs;
            supported(k::temporal(
                s,
                from.slice(0..len),
                convolution.view(),
                self.a.slice_mut(0..len),
                t,
                mix.inputs,
                block.taps,
            )?)?;
            let relu = index + 1 < block.layers.len();
            product(s, &self.a, mix, &mut self.y, t, false, relu)?;
        }

        let Block { squeeze, excite, .. } = block;
        let columns = excite.outputs;
        let row = self.y.slice(0..t * columns);
        k::means(s, row, self.moments.slice_mut(0..columns), t, columns)?;
        product(s, &self.moments, squeeze, &mut self.scores, 1, false, true)?;
        halve(s, &self.scores, &mut self.moments, excite.inputs)?;
        product(s, &self.moments, excite, &mut self.scores, 1, false, false)?;
        let relu = block.residual.is_none();
        let scores = self.scores.slice(0..columns);
        k::gate(s, self.y.slice_mut(0..t * columns), scores, t, columns, relu)?;
        if let Some(residual) = &block.residual {
            product(s, &self.input, residual, &mut self.y, t, true, true)?;
        }
        std::mem::swap(&mut self.x, &mut self.y);
        Ok(())
    }

    /// The pooled moments of mel frames `[t][BINS]`.
    fn run(&mut self, w: &Weights, mel: &[f32]) -> Result<Vec<f32>> {
        let t = mel.len() / BINS;
        let stride = padded(BINS);
        let mut rows = vec![0.0f32; t * stride];
        for (row, frame) in rows.chunks_exact_mut(stride).zip(mel.as_chunks::<BINS>().0) {
            row[..BINS].copy_from_slice(frame);
        }
        self.stream.upload(&rows, self.x.slice_mut(0..rows.len()))?;
        for block in &w.blocks {
            self.block(block, t)?;
        }

        let s = &self.stream;
        let len = t * POOLED;
        k::moments(s, self.x.slice(0..len), self.moments.slice_mut(0..2 * POOLED), t, POOLED)?;
        product(s, &self.moments, &w.pool_context, &mut self.scores, 1, false, false)?;
        halve(s, &self.x, &mut self.a, len)?;
        let (pool, width) = (&w.pool_in, t * POOL_WIDTH);
        supported(asr::wmma_linear(
            s,
            self.a.slice(0..len),
            pool.tiles.view(),
            self.y.slice_mut(0..width),
            t,
            pool.inputs,
            pool.outputs,
            false,
            1.0,
            Some(self.scores.slice(0..POOL_WIDTH)),
            true,
        )?)?;
        k::scaled_tanh(
            s,
            self.y.slice(0..width),
            w.pool_scale.view(),
            w.pool_shift.view(),
            self.a.slice_mut(0..width),
            t,
            POOL_WIDTH,
        )?;
        product(s, &self.a, &w.pool_out, &mut self.y, t, false, false)?;
        k::attentive_moments(
            s,
            self.x.slice(0..len),
            self.y.slice(0..len),
            self.pooled.slice_mut(0..2 * POOLED),
            t,
            POOLED,
        )?;
        let mut pooled = vec![0.0f32; 2 * POOLED];
        s.download(self.pooled.slice(0..pooled.len()), &mut pooled)?;
        Ok(pooled)
    }
}

/// The loaded network.
pub struct Model {
    features: Features,
    weights: Weights,
    passes: Passes<PassDevice>,
}

impl Model {
    /// Loads the Hugging Face directory of TitaNet Large.
    pub fn load(root: &Path) -> std::result::Result<Self, String> {
        Self::load_inner(root).map_err(|error| format!("TitaNet: {error}"))
    }

    fn load_inner(root: &Path) -> Result<Self> {
        let weights = load_weights(root, &Stream::new()?)?;
        Ok(Self { features: Features::new()?, weights, passes: Passes::default() })
    }

    /// The print of the voice in 16 kHz samples, of length 1. The cosine of
    /// two prints is the sum of their products. A clip under half a second is
    /// repeated up to there; a recording over ten seconds is heard in parts
    /// of equal length, whose prints are averaged.
    pub fn print(&self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        print_of_parts(samples, SHORTEST, LONGEST, |part| self.part(part, cancelled))
    }

    /// The network's output for half a second to ten, as the reference gives
    /// it.
    pub fn part(&self, samples: &[f32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        if !(SHORTEST..=LONGEST).contains(&samples.len()) {
            return Err(failed("a part is between 0.5 and 10 seconds long"));
        }
        let frames = samples.len() / HOP;
        let mel = self.features.compute(samples);
        let moments = self.passes.run(
            cancelled,
            |device| device.frames >= frames,
            || PassDevice::new(frames),
            |device| device.run(&self.weights, &mel),
        )?;
        self.weights.print.apply(&moments)
    }
}
