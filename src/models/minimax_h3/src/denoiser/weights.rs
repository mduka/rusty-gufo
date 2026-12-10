//! The denoiser's own tensor reads: the contract check of a tensor
//! (`RequireTensor`), its upload through a 16 MiB staging buffer
//! (`LoadTensor`) and the host read of `rope.inv_freq` (`ReadTensorHost`).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip` (its
//! anonymous namespace).
//!
//! Owner: WP4 (denoiser).

use std::borrow::Cow;
use std::fs::File;
use std::os::unix::fs::FileExt;

use gufo_hip::{DeviceBuffer, DeviceCopy, PinnedBuffer, Stream};

use crate::runtime::{
    CancelCheck, DType, Error, ModelInventory, Result, TensorDescriptor, hip_error,
};

/// The staging buffer of tensor uploads (`kWeightStagingBytes`).
pub(super) const WEIGHT_STAGING_BYTES: usize = 16 << 20;

/// A tensor the denoiser requires: its name, dtype and shape.
pub(super) struct TensorSpec<'n> {
    name: Cow<'n, str>,
    dtype: DType,
    shape: Vec<u64>,
}

impl<'n> TensorSpec<'n> {
    pub(super) fn new(name: &'n str, dtype: DType, shape: &[usize]) -> Self {
        Self { name: Cow::Borrowed(name), dtype, shape: shape.iter().map(|&d| d as u64).collect() }
    }

    pub(super) fn owned(name: String, dtype: DType, shape: &[usize]) -> Self {
        Self { name: Cow::Owned(name), dtype, shape: shape.iter().map(|&d| d as u64).collect() }
    }
}

/// `RequireTensor`: the descriptor of a tensor with the given dtype and shape.
fn require_tensor<'i>(
    inventory: &'i ModelInventory,
    spec: &TensorSpec<'_>,
) -> Result<&'i TensorDescriptor> {
    let name = spec.name.as_ref();
    let descriptor = inventory
        .find_tensor(name)
        .ok_or_else(|| Error::runtime(format!("MiniMax H3 denoiser tensor is missing: {name}")))?;
    if descriptor.dtype != spec.dtype || descriptor.shape != spec.shape {
        return Err(Error::runtime(format!("MiniMax H3 denoiser tensor contract differs: {name}")));
    }
    Ok(descriptor)
}

/// Every tensor of `specs`, checked in order as Gufo checks a group: each
/// one is looked up, and the error of the last failing one is reported.
pub(super) fn require_tensors<'i, const N: usize>(
    inventory: &'i ModelInventory,
    specs: [TensorSpec<'_>; N],
) -> Result<[&'i TensorDescriptor; N]> {
    let results = specs.map(|spec| require_tensor(inventory, &spec));
    if let Some(Err(error)) = results.iter().rev().find(|result| result.is_err()) {
        return Err(error.clone());
    }
    Ok(results.map(|result| result.unwrap_or_else(|_| unreachable!("checked above"))))
}

/// `LoadTensor`: the tensor's payload in a new device buffer of `T`, read
/// through `staging` in chunks of its size, each copied and synchronized
/// before the next read; cancellation is polled before every chunk.
pub(super) fn load_tensor<T: DeviceCopy>(
    inventory: &ModelInventory,
    descriptor: &TensorDescriptor,
    stream: &Stream,
    staging: &mut PinnedBuffer<u8>,
    cancel: CancelCheck<'_>,
) -> Result<DeviceBuffer<T>> {
    let element = size_of::<T>();
    let bytes = usize::try_from(descriptor.payload_bytes)
        .ok()
        .filter(|bytes| bytes % element == 0)
        .ok_or_else(|| Error::runtime("hipMalloc MiniMax H3 denoiser: invalid tensor size"))?;
    let mut output = stream
        .alloc_persistent::<T>(bytes / element)
        .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))?;
    let path = inventory.model_root().join(&descriptor.shard);
    let file = File::open(&path).map_err(|error| {
        Error::runtime(format!("cannot open MiniMax H3 shard {}: {error}", path.display()))
    })?;
    let copy_error = |error| hip_error("copy MiniMax H3 tensor", error);
    let mut copied = 0usize;
    while copied < bytes {
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 tensor load cancelled"));
        }
        let chunk = staging.len().min(bytes - copied);
        let host = staging.host_mut().map_err(copy_error)?;
        read_exact_at(&file, &mut host[..chunk], descriptor.file_offset + copied as u64)
            .ok_or_else(|| {
                Error::runtime(format!("short read loading MiniMax H3 tensor {}", descriptor.name))
            })?;
        let target = output
            .slice_mut(copied / element..(copied + chunk) / element)
            .cast::<u8>()
            .ok_or_else(|| Error::runtime("copy MiniMax H3 tensor: unaligned target"))?;
        stream.upload_async_front(staging, chunk, target).map_err(copy_error)?;
        stream.synchronize().map_err(copy_error)?;
        copied += chunk;
    }
    Ok(output)
}

/// `ReadTensorHost`: the payload of a small tensor into `output`.
pub(super) fn read_tensor_host(
    inventory: &ModelInventory,
    descriptor: &TensorDescriptor,
    output: &mut [u8],
) -> Result<()> {
    if output.len() as u64 != descriptor.payload_bytes {
        return Err(Error::runtime("invalid MiniMax H3 host tensor read size"));
    }
    let path = inventory.model_root().join(&descriptor.shard);
    let file = File::open(&path).map_err(|error| {
        Error::runtime(format!("cannot open MiniMax H3 shard {}: {error}", path.display()))
    })?;
    read_exact_at(&file, output, descriptor.file_offset).ok_or_else(|| {
        Error::runtime(format!("short host read loading MiniMax H3 tensor {}", descriptor.name))
    })
}

/// Reads `output.len()` bytes at `offset`; `None` on an error or the end of
/// the file (Gufo's `ReadFileAt` returning 0).
fn read_exact_at(file: &File, output: &mut [u8], offset: u64) -> Option<()> {
    let mut done = 0usize;
    while done < output.len() {
        match file.read_at(&mut output[done..], offset + done as u64) {
            Ok(0) => return None,
            Ok(read) => done += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    Some(())
}
