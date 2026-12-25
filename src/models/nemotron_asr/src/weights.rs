//! Uploading float32 weights to the device, as they are, as float16 or as
//! float16 tiles of the matrix-core products: values ([`Uploader`]) or the
//! tensors of a safetensors file ([`Loader`], `device.hpp`). The diarization
//! model and the speaker prints load through them too.

use gufo_hip::{DeviceBuffer, DeviceCopy, DeviceTensor, F16, Stream};
use gufo_nemotron_asr_kernels as k;

use crate::model::Error;
use crate::safetensors::{DType, SafetensorsFile, Tensor};

type Result<T> = std::result::Result<T, Error>;

fn failed(message: impl Into<String>) -> Error {
    Error::Failed(message.into())
}

/// A plain `hipMalloc` buffer of at least one element, as C++
/// `DeviceBuffer` reserves (pool memory is slower for hot buffers).
pub fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    Ok(stream.alloc_persistent(len.max(1))?)
}

/// Uploads values to the device.
pub struct Uploader<'a> {
    stream: &'a Stream,
    staging: Option<DeviceBuffer<f32>>,
    half_staging: Option<DeviceBuffer<F16>>,
}

impl<'a> Uploader<'a> {
    pub fn new(stream: &'a Stream) -> Self {
        Self { stream, staging: None, half_staging: None }
    }

    pub fn upload_values(&self, values: &[f32]) -> Result<DeviceTensor<f32>> {
        let mut buffer = alloc::<f32>(self.stream, values.len())?;
        self.stream.upload(values, buffer.slice_mut(0..values.len()))?;
        Ok(buffer.freeze(self.stream)?)
    }

    /// The float32 staging buffer holding `values` on the device.
    fn stage<'b>(
        stream: &Stream,
        staging: &'b mut Option<DeviceBuffer<f32>>,
        values: &[u8],
        count: usize,
    ) -> Result<&'b DeviceBuffer<f32>> {
        if staging.as_ref().is_none_or(|b| b.len() < count) {
            *staging = Some(alloc(stream, count)?);
        }
        let staging = staging.as_mut().ok_or_else(|| failed("staging buffer"))?;
        stream.upload_bytes(values, staging.slice_mut(0..count))?;
        Ok(staging)
    }

    /// Uploads float32 values as float16 (`UploadHalf`).
    pub fn upload_half_bytes(&mut self, bytes: &[u8], count: usize) -> Result<DeviceTensor<F16>> {
        let stream = self.stream;
        let staging = Self::stage(stream, &mut self.staging, bytes, count)?;
        let mut buffer = alloc::<F16>(stream, count)?;
        k::to_half(stream, staging.slice(0..count), buffer.slice_mut(0..count), count)?;
        stream.synchronize()?;
        Ok(buffer.freeze(stream)?)
    }

    /// Uploads a float32 matrix `[rows][in]` as float16 tiles of the
    /// matrix-core products (`UploadTiles`).
    pub fn upload_tiles_bytes(
        &mut self,
        bytes: &[u8],
        rows: usize,
        input: usize,
    ) -> Result<DeviceTensor<F16>> {
        let stream = self.stream;
        let count = rows * input;
        if self.half_staging.as_ref().is_none_or(|b| b.len() < count) {
            self.half_staging = Some(alloc(stream, count)?);
        }
        let staging = Self::stage(stream, &mut self.staging, bytes, count)?.slice(0..count);
        let half = self.half_staging.as_mut().ok_or_else(|| failed("staging buffer"))?;
        k::to_half(stream, staging, half.slice_mut(0..count), count)?;
        let mut buffer = alloc::<F16>(stream, count)?;
        k::half_to_tiles(stream, half.slice(0..count), rows, input, buffer.slice_mut(0..count))?;
        stream.synchronize()?;
        Ok(buffer.freeze(stream)?)
    }
}

/// Uploads a file's tensors to the device (`Loader`).
pub struct Loader<'a> {
    file: &'a SafetensorsFile,
    uploader: Uploader<'a>,
}

impl<'a> Loader<'a> {
    pub fn new(file: &'a SafetensorsFile, stream: &'a Stream) -> Self {
        Self { file, uploader: Uploader::new(stream) }
    }

    /// The float32 tensor `name` with this shape.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<&'a Tensor> {
        self.file.expect(name, DType::F32, shape).map_err(|error| {
            if error.is_empty() { failed(format!("model lacks {name}")) } else { failed(error) }
        })
    }

    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.get(name, shape)?.f32_values()?)
    }

    pub fn upload(&self, name: &str, shape: &[usize]) -> Result<DeviceTensor<f32>> {
        let tensor = self.get(name, shape)?;
        let count = tensor.elements();
        let stream = self.uploader.stream;
        let mut buffer = alloc::<f32>(stream, count)?;
        stream.upload_bytes(tensor.data(), buffer.slice_mut(0..count))?;
        Ok(buffer.freeze(stream)?)
    }

    pub fn upload_values(&self, values: &[f32]) -> Result<DeviceTensor<f32>> {
        self.uploader.upload_values(values)
    }

    pub fn upload_half_bytes(&mut self, bytes: &[u8], count: usize) -> Result<DeviceTensor<F16>> {
        self.uploader.upload_half_bytes(bytes, count)
    }

    pub fn upload_tiles_bytes(
        &mut self,
        bytes: &[u8],
        rows: usize,
        input: usize,
    ) -> Result<DeviceTensor<F16>> {
        self.uploader.upload_tiles_bytes(bytes, rows, input)
    }

    pub fn upload_half(&mut self, name: &str, shape: &[usize]) -> Result<DeviceTensor<F16>> {
        let tensor = self.get(name, shape)?;
        self.upload_half_bytes(tensor.data(), tensor.elements())
    }

    pub fn upload_tiles(
        &mut self,
        name: &str,
        rows: usize,
        input: usize,
    ) -> Result<DeviceTensor<F16>> {
        let tensor = self.get(name, &[rows, input])?;
        self.upload_tiles_bytes(tensor.data(), rows, input)
    }

    /// `upload_tiles` for a convolution weight `[rows][in][1]`.
    pub fn upload_tiles_1x1(
        &mut self,
        name: &str,
        rows: usize,
        input: usize,
    ) -> Result<DeviceTensor<F16>> {
        let tensor = self.get(name, &[rows, input, 1])?;
        self.upload_tiles_bytes(tensor.data(), rows, input)
    }
}

/// The native bytes of float32 values.
pub fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
