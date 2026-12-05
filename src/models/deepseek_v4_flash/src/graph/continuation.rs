//! The session tensors the component-cache adapter moves (Gufo v0.34.0
//! `ds4_rocm_graph_continuation_tensor`, `_raw_ring`, `_draft_ring`,
//! `_rows_at`, `_reserve_rows`, `_commit_rows`). A view
//! is valid until the session next executes or restores: compressed caches
//! grow by reallocation.

use gufo_deepseek_v4_flash_kernels::{Backend, DeviceTensor, Error, Input, Output, Result};
use gufo_hip::{DeviceSlice, DeviceSliceMut};

use super::alloc::LayerCache;
use super::*;

/// A tensor of one layer, or of one DSpark stage, that a component reads
/// (`ds4_continuation_tensor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuationTensor {
    Raw,
    AttentionRows,
    AttentionValues,
    AttentionScores,
    IndexerRows,
    IndexerValues,
    IndexerScores,
    DraftWindow,
}

/// A ring of `capacity` rows whose last `live` rows end at the frontier
/// (`ds4_continuation_ring`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationRing {
    pub capacity: u32,
    pub live: u32,
}

/// One byte range of a component tensor: the tensor, its layer or stage,
/// the offset and the length.
pub type TensorRange = (ContinuationTensor, u32, u64, u64);

fn missing() -> Error {
    Error { op: "continuation tensor" }
}

impl Graph {
    fn continuation_tensor(&self, tensor: ContinuationTensor, index: u32) -> Result<&DeviceTensor> {
        use ContinuationTensor::*;
        if tensor == DraftWindow {
            return self
                .dspark
                .as_ref()
                .and_then(|ds| ds.kv_cache.get(index as usize))
                .ok_or_else(missing);
        }
        let cache = self.layers.get(index as usize).ok_or_else(missing)?;
        let selected = match tensor {
            Raw => Some(&cache.raw),
            AttentionRows => cache.attn_comp.as_ref(),
            AttentionValues => cache.attn_state_kv.as_ref(),
            AttentionScores => cache.attn_state_score.as_ref(),
            IndexerRows => cache.index_comp.as_ref(),
            IndexerValues => cache.index_state_kv.as_ref(),
            IndexerScores => cache.index_state_score.as_ref(),
            DraftWindow => None,
        };
        selected.ok_or_else(missing)
    }

    /// `bytes` of `tensor` from `offset`, for a transfer on another stream.
    pub fn continuation_bytes(
        &self,
        tensor: ContinuationTensor,
        index: u32,
        offset: u64,
        bytes: u64,
    ) -> Result<DeviceSlice<'_, u8>> {
        let view = self.continuation_tensor(tensor, index)?.input();
        let len = view.len() as u64;
        if offset > len || bytes > len - offset {
            return Err(missing());
        }
        Ok(view.range(offset as usize..(offset + bytes) as usize))
    }

    /// The bytes `tensor` holds now: a compressed cache's rows from row zero
    /// to its current capacity.
    pub fn continuation_len(&self, tensor: ContinuationTensor, index: u32) -> Result<u64> {
        Ok(self.continuation_tensor(tensor, index)?.input().len() as u64)
    }

    /// Writable views of `ranges`, in their order: tensors of one layer, or
    /// one DSpark stage's ring; ranges of one tensor must not overlap.
    pub fn continuation_bytes_mut(
        &mut self,
        ranges: &[TensorRange],
    ) -> Result<Vec<DeviceSliceMut<'_, u8>>> {
        use ContinuationTensor::*;
        let Some(&(first, index, _, _)) = ranges.first() else {
            return Ok(Vec::new());
        };
        if ranges.iter().any(|r| r.1 != index || (r.0 == DraftWindow) != (first == DraftWindow)) {
            return Err(missing());
        }
        let mut tensors: Vec<(ContinuationTensor, Option<&mut DeviceTensor>)> =
            if first == DraftWindow {
                let ring = self.dspark.as_mut().and_then(|ds| ds.kv_cache.get_mut(index as usize));
                vec![(DraftWindow, ring)]
            } else {
                let LayerCache {
                    raw,
                    attn_comp,
                    attn_state_kv,
                    attn_state_score,
                    index_comp,
                    index_state_kv,
                    index_state_score,
                    ..
                } = self.layers.get_mut(index as usize).ok_or_else(missing)?;
                vec![
                    (Raw, Some(raw)),
                    (AttentionRows, attn_comp.as_mut()),
                    (AttentionValues, attn_state_kv.as_mut()),
                    (AttentionScores, attn_state_score.as_mut()),
                    (IndexerRows, index_comp.as_mut()),
                    (IndexerValues, index_state_kv.as_mut()),
                    (IndexerScores, index_state_score.as_mut()),
                ]
            };
        let mut out: Vec<Option<DeviceSliceMut<'_, u8>>> = ranges.iter().map(|_| None).collect();
        for (kind, tensor) in tensors.iter_mut() {
            let mut wanted: Vec<(u64, u64, usize)> = ranges
                .iter()
                .enumerate()
                .filter(|(_, r)| r.0 == *kind)
                .map(|(i, r)| (r.2, r.3, i))
                .collect();
            if wanted.is_empty() {
                continue;
            }
            let tensor = tensor.take().ok_or_else(missing)?;
            wanted.sort_unstable();
            // Carve the ranges off the tensor's view in offset order.
            let mut rest = tensor.output();
            let mut consumed = 0u64;
            for (offset, bytes, slot) in wanted {
                if offset < consumed || offset + bytes > consumed + rest.len() as u64 {
                    return Err(missing());
                }
                let (_, tail) = rest.split_at((offset - consumed) as usize);
                let (piece, tail) = tail.split_at(bytes as usize);
                out[slot] = Some(piece);
                rest = tail;
                consumed = offset + bytes;
            }
        }
        out.into_iter().map(|v| v.ok_or_else(missing)).collect()
    }

    /// The raw window at `position` (`ds4_rocm_graph_raw_ring`).
    pub fn raw_ring(&self, position: u32) -> ContinuationRing {
        ContinuationRing { capacity: self.raw_cap, live: self.raw_live_rows(position) }
    }

    /// The DSpark window at `position` (`ds4_rocm_graph_draft_ring`).
    pub fn draft_ring(&self, position: u32) -> ContinuationRing {
        ContinuationRing {
            capacity: self.dspark.as_ref().map_or(0, |ds| ds.cache_cap),
            live: position.min(N_SWA),
        }
    }

    /// The compressed row counts match `position`
    /// (`ds4_rocm_graph_rows_at`).
    pub fn rows_at(&self, position: u32) -> bool {
        (0..N_LAYER).zip(&self.layers).all(|(il, cache)| {
            let r = ratio(il);
            r == 0
                || (cache.n_comp == position / r && (r != 4 || cache.n_index_comp == position / r))
        })
    }

    /// Room for the compressed rows of a frontier at `position`, with the
    /// headroom of a snapshot restore so the next chunk does not grow
    /// (`ds4_rocm_graph_reserve_rows`).
    pub fn reserve_rows(&mut self, b: &Backend, position: u32) -> Result<()> {
        b.synchronize()?;
        for il in 0..N_LAYER {
            let r = ratio(il);
            if r == 0 {
                continue;
            }
            let cap = self.layers[il as usize].comp_cap;
            let required = u64::from(position / r) + u64::from(N_SWA.div_ceil(r)) + 2;
            if position / r > cap {
                return Err(Error { op: "continuation rows" });
            }
            self.reserve_compressed_rows(b, il, required.min(u64::from(cap)) as u32)?;
        }
        Ok(())
    }

    /// The row counts, mirrors and DSpark coverage of a restored frontier at
    /// `position` (`ds4_rocm_graph_commit_rows`).
    pub fn commit_rows(
        &mut self,
        b: &Backend,
        position: u32,
        draft_tokens: u32,
        draft_capture: bool,
    ) -> Result<()> {
        for (il, cache) in (0..N_LAYER).zip(self.layers.iter_mut()) {
            let r = ratio(il);
            cache.n_comp = position.checked_div(r).unwrap_or(0);
            cache.n_index_comp = if r == 4 { position / r } else { 0 };
            if r == 4 {
                cache.rebuild_comp_mirror(b, cache.n_comp)?;
            }
        }
        b.synchronize()?;
        if let Some(ds) = &mut self.dspark {
            ds.capture_enabled = draft_capture;
            ds.context_len = draft_tokens;
            ds.capture_mask = 0;
            ds.capture_batch_mask = 0;
            ds.capture_batch_start = 0;
            ds.capture_batch_tokens = 0;
        } else if draft_capture || draft_tokens != 0 {
            return Err(Error { op: "continuation rows" });
        }
        Ok(())
    }
}
