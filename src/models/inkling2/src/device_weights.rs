//! The weights on the device (`DeviceWeights` in `engine.cpp`): every tensor
//! of the GGUF in its file encoding, read from the file without faulting the
//! mapping ([`Placement::DirectCopy`], the C++ `hip::WeightUpload`), and the
//! widened F32 copies of BF16 small tensors. A bound [`TensorRef`] finds its
//! device bytes again by its range in the file (`Ptr`), so the message-query
//! rows are views into their packed tensor.
//!
//! The C++ gives every tensor an allocation of its own; here they share
//! the loader's arenas at 256-byte alignment. The device conversions the
//! engine makes afterwards (BF16 copies of the router and controllers, the
//! k-interleaved controller copies, bias tables, padded sink projections)
//! are the engine's.

use std::sync::Arc;

use gufo_core::gguf::Gguf;
use gufo_hip::{DeviceTensor, MappedFile, Placement, Stream, WeightLoader};

use crate::weights::{Inkling2Weights, Source, TensorRef};

/// The device copies of a model's tensors.
pub struct DeviceWeights {
    /// The file range (offset, bytes) of each uploaded file tensor, by
    /// offset.
    ranges: Vec<(usize, usize)>,
    /// The device copy of each range.
    file: Vec<DeviceTensor<u8>>,
    /// [`Inkling2Weights::widened`], in order.
    widened: Vec<DeviceTensor<u8>>,
    bytes: usize,
}

fn error(what: &str, e: impl std::fmt::Display) -> String {
    format!("inkling2: {what}: {e}")
}

/// The range of `ranges` (sorted by offset) that holds `size` bytes at
/// `offset`, and their start in it (`Ptr`'s search).
fn locate(ranges: &[(usize, usize)], offset: usize, size: usize) -> Option<(usize, usize)> {
    let i = ranges.partition_point(|&(start, _)| start <= offset).checked_sub(1)?;
    let (start, bytes) = ranges[i];
    (offset + size <= start + bytes).then_some((i, offset - start))
}

impl DeviceWeights {
    /// Uploads every tensor of `gguf` (parsed from `file`) and the widened
    /// copies of `weights` on `stream` (`Upload`); complete on return.
    pub fn upload(
        stream: &Stream,
        file: &Arc<MappedFile>,
        gguf: &Gguf<'_>,
        weights: &Inkling2Weights,
    ) -> Result<Self, String> {
        let mut bytes = 0usize;
        // F32 copies of BF16 small tensors (not in the file).
        let mut widened = Vec::with_capacity(weights.widened.len());
        for values in &weights.widened {
            let mut buffer = stream
                .alloc_persistent::<u8>(values.len())
                .map_err(|e| error("widened weights", e))?;
            stream.upload(values, buffer.as_mut_slice()).map_err(|e| error("weight upload", e))?;
            widened.push(buffer.freeze(stream).map_err(|e| error("weight upload", e))?);
            bytes += values.len();
        }
        let mut loader = WeightLoader::new(stream, Placement::DirectCopy);
        let mut pending = Vec::with_capacity(gguf.tensors().len());
        for t in gguf.tensors().iter().filter(|t| t.bytes != 0) {
            let handle = loader
                .add::<u8>(file, t.offset, t.bytes)
                .map_err(|e| error(&format!("weight upload of {}", t.name), e))?;
            pending.push((t.offset, t.bytes, handle));
            bytes += t.bytes;
        }
        // Waits for every queued copy, also after a failed one.
        let loaded = loader.finish().map_err(|e| error("weight upload", e))?;
        pending.sort_by_key(|&(offset, _, _)| offset);
        let ranges = pending.iter().map(|&(offset, size, _)| (offset, size)).collect();
        let file = pending.into_iter().map(|(_, _, handle)| loaded.get(handle)).collect();
        Ok(Self { ranges, file, widened, bytes })
    }

    /// Bytes uploaded (`weight_bytes`).
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The device bytes of a bound tensor (`Ptr`): the uploaded tensor whose
    /// file range holds it, or its widened copy.
    pub fn get(&self, t: &TensorRef) -> Result<DeviceTensor<u8>, String> {
        let missing = || "inkling2: tensor not uploaded".to_string();
        let (whole, start) = match t.source.ok_or_else(missing)? {
            Source::Widened(i) => (self.widened.get(i).ok_or_else(missing)?, t.offset),
            Source::File => {
                let (i, start) =
                    locate(&self.ranges, t.offset, t.size_bytes).ok_or_else(missing)?;
                (&self.file[i], start)
            }
        };
        whole.tail(start).and_then(|rest| rest.head(t.size_bytes)).ok_or_else(missing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensors_are_found_by_their_file_range() {
        let ranges = [(100, 50), (160, 64), (256, 9216)];
        assert_eq!(locate(&ranges, 100, 50), Some((0, 0)));
        assert_eq!(locate(&ranges, 160, 64), Some((1, 0)));
        // A message-query row inside its packed tensor.
        assert_eq!(locate(&ranges, 256 + 3 * 2304, 2304), Some((2, 3 * 2304)));
        // Before the first, past an end, between two, past the last.
        assert_eq!(locate(&ranges, 99, 1), None);
        assert_eq!(locate(&ranges, 120, 40), None);
        assert_eq!(locate(&ranges, 150, 4), None);
        assert_eq!(locate(&ranges, 256 + 9216, 1), None);
        assert_eq!(locate(&[], 0, 0), None);
    }
}
