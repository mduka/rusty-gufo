//! The matrices of a PyTorch network with their batch norms, and their
//! products on the matrix cores: float16 tiles and operands, float32 sums.
//! TitaNet's port uses them too.

use gufo_hip::{DeviceBuffer, DeviceTensor, F16, Launch, Stream};
use gufo_nemotron_asr::model::Error;
use gufo_nemotron_asr::weights::{Uploader, bytes_of};
use gufo_nemotron_asr_kernels as asr;

use crate::checkpoint::Checkpoint;

pub type Result<T> = std::result::Result<T, Error>;

pub fn failed(message: impl Into<String>) -> Error {
    Error::Failed(message.into())
}

pub fn supported(launch: Launch) -> Result<()> {
    match launch {
        Launch::Launched => Ok(()),
        Launch::Unsupported => Err(failed("unsupported kernel shape")),
    }
}

/// The matrix cores take columns in blocks of 32.
pub fn padded(width: usize) -> usize {
    width.next_multiple_of(32)
}

/// A matrix `[outputs][inputs]` with its bias, on the host.
pub struct Dense {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub inputs: usize,
    pub outputs: usize,
}

impl Dense {
    /// The matrix with every output and input moved to where `outputs` and
    /// `inputs` put it, among zeros.
    pub fn placed(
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

    /// The matrix of the first `inputs` inputs, without the bias, and that of
    /// the others, with it: the outputs are the sum of both.
    pub fn split(&self, inputs: usize) -> (Self, Self) {
        let part = |begin: usize, len: usize, bias: Vec<f32>| {
            let rows = self.weight.chunks_exact(self.inputs);
            let weight = rows.flat_map(|row| &row[begin..begin + len]).copied().collect();
            Self { weight, bias, inputs: len, outputs: self.outputs }
        };
        let first = part(0, inputs, vec![0.0; self.outputs]);
        (first, part(inputs, self.inputs - inputs, self.bias.clone()))
    }

    /// The matrix padded with zeros to what the matrix cores take.
    pub fn square(&self) -> Self {
        self.placed((padded(self.outputs), |o| o), (padded(self.inputs), |i| i))
    }

    /// The matrix with a norm of its outputs: `scale * y + shift`.
    pub fn then(mut self, norm: &Affine) -> Self {
        for (row, scale) in self.weight.chunks_exact_mut(self.inputs).zip(&norm.scale) {
            row.iter_mut().for_each(|value| *value *= scale);
        }
        for ((bias, scale), shift) in self.bias.iter_mut().zip(&norm.scale).zip(&norm.shift) {
            *bias = *bias * scale + shift;
        }
        self
    }

    /// The matrix with a norm of its inputs: `scale * x + shift`.
    pub fn after(mut self, norm: &Affine) -> Self {
        for (row, bias) in self.weight.chunks_exact_mut(self.inputs).zip(&mut self.bias) {
            for ((value, scale), shift) in row.iter_mut().zip(&norm.scale).zip(&norm.shift) {
                *bias += *value * shift;
                *value *= scale;
            }
        }
        self
    }
}

/// A matrix whose products with single rows the host computes.
pub struct HostLinear {
    /// `[inputs][outputs]`, for sums of all outputs side by side.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl HostLinear {
    pub fn new(dense: &Dense) -> Self {
        let Dense { inputs, outputs, .. } = *dense;
        let weight = (0..inputs * outputs)
            .map(|i| dense.weight[i % outputs * inputs + i / outputs])
            .collect();
        Self { weight, bias: dense.bias.clone() }
    }

    /// The outputs for one row of inputs.
    pub fn apply(&self, inputs: &[f32]) -> Result<Vec<f32>> {
        let mut outputs = vec![0.0f32; self.bias.len()];
        for (weights, input) in self.weight.chunks_exact(outputs.len()).zip(inputs) {
            outputs.iter_mut().zip(weights).for_each(|(sum, weight)| *sum += weight * input);
        }
        outputs.iter_mut().zip(&self.bias).for_each(|(sum, bias)| *sum += bias);
        if outputs.iter().any(|value| !value.is_finite()) {
            return Err(failed("the model produced values that are not finite"));
        }
        Ok(outputs)
    }
}

/// A batch norm with its running statistics: `scale * x + shift`.
pub struct Affine {
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

/// Reads tensors by the names inside the network.
pub struct Source {
    file: Checkpoint,
    prefix: &'static str,
}

impl Source {
    /// The tensors of `file` whose names begin with `prefix`.
    pub fn new(file: Checkpoint, prefix: &'static str) -> Self {
        Self { file, prefix }
    }

    /// Drops the file's pages from memory once its values are read.
    pub fn release_pages(&self) {
        self.file.release_pages();
    }

    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.file.values(&format!("{}{name}", self.prefix), shape)?)
    }

    /// `name.weight [outputs][inputs]` with `ones` more dimensions of size 1,
    /// and no bias.
    pub fn matrix(&self, name: &str, outputs: usize, inputs: usize, ones: usize) -> Result<Dense> {
        let shape: Vec<usize> =
            [outputs, inputs].into_iter().chain(std::iter::repeat_n(1, ones)).collect();
        let weight = self.values(&format!("{name}.weight"), &shape)?;
        Ok(Dense { weight, bias: vec![0.0; outputs], inputs, outputs })
    }

    /// [`Source::matrix`] with `name.bias`.
    pub fn dense(&self, name: &str, outputs: usize, inputs: usize, ones: usize) -> Result<Dense> {
        let bias = self.values(&format!("{name}.bias"), &[outputs])?;
        Ok(Dense { bias, ..self.matrix(name, outputs, inputs, ones)? })
    }

    pub fn batch_norm(&self, name: &str, width: usize, epsilon: f32) -> Result<Affine> {
        let part = |part: &str| self.values(&format!("{name}.{part}"), &[width]);
        let (weight, bias) = (part("weight")?, part("bias")?);
        let (mean, variance) = (part("running_mean")?, part("running_var")?);
        let scale: Vec<f32> =
            weight.iter().zip(&variance).map(|(w, v)| w / (v + epsilon).sqrt()).collect();
        let shift = bias.iter().zip(&mean).zip(&scale).map(|((b, m), s)| b - m * s).collect();
        Ok(Affine { scale, shift })
    }
}

/// A matrix in tiles and its bias.
pub struct Linear {
    pub tiles: DeviceTensor<F16>,
    pub bias: DeviceTensor<f32>,
    pub inputs: usize,
    pub outputs: usize,
}

pub fn upload(load: &mut Uploader<'_>, dense: &Dense) -> Result<Linear> {
    let Dense { inputs, outputs, .. } = *dense;
    Ok(Linear {
        tiles: load.upload_tiles_bytes(&bytes_of(&dense.weight), outputs, inputs)?,
        bias: load.upload_values(&dense.bias)?,
        inputs,
        outputs,
    })
}

/// `$y[rows][outputs] = $x Wᵀ + bias` in float32, plus `$y` with `add`, then
/// ReLU with `relu`.
pub fn product(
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
pub fn halve(
    stream: &Stream,
    from: &DeviceBuffer<f32>,
    to: &mut DeviceBuffer<F16>,
    len: usize,
) -> Result<()> {
    Ok(asr::to_half(stream, from.slice(0..len), to.slice_mut(0..len), len)?)
}
