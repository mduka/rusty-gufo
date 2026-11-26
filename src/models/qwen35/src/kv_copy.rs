//! Pitched K/V copies that stay inside each operand's 2 MiB pages (Gufo's
//! `CopyKvRows`, gufo-org/gufo#1368).
//!
//! The K/V cache is a demand-mapped state region whose pages are separate
//! allocations behind one address range. HIP refuses a 2D copy whose rows
//! reach from one such page into the next (`hipErrorInvalidValue`,
//! gufo-org/gufo#1310), so a pitched copy takes the whole rows that fit
//! before the next page boundary of both the source and the destination in
//! one 2D copy, and splits a row that straddles a boundary into pieces that
//! end at the earlier of the two page edges ([`page_pieces`], gufo-mem's,
//! with its tests). The same rule holds for every operand, mapped or not: it
//! only adds copies where an ordinary allocation crosses a 2 MiB boundary.

use gufo_hip::{DeviceSlice, DeviceSliceMut, HipError, Stream};
use gufo_mem::{PagePiece, page_pieces};

/// Bytes a pitched operand spans: `rows` rows of `width`, `pitch` apart.
/// `None` for rows that overlap (a pitch below the width) or a span past
/// the address space.
fn span(pitch: usize, width: usize, rows: usize) -> Option<usize> {
    match rows {
        0 => Some(0),
        1 => Some(width),
        _ if pitch < width => None,
        _ => (rows - 1).checked_mul(pitch)?.checked_add(width),
    }
}

fn check_span(len: usize, pitch: usize, width: usize, rows: usize) -> Result<(), String> {
    match span(pitch, width, rows) {
        Some(bytes) if bytes <= len => Ok(()),
        _ => Err("pitched K/V copy outside its operands".into()),
    }
}

fn hip(error: HipError) -> String {
    error.to_string()
}

/// Exclusive views of a destination taken in ascending, disjoint order.
struct Ascending<'a> {
    rest: Option<DeviceSliceMut<'a, u8>>,
    at: usize,
}

impl<'a> Ascending<'a> {
    fn new(to: DeviceSliceMut<'a, u8>) -> Self {
        Self {
            rest: Some(to),
            at: 0,
        }
    }

    /// Bytes `[start, start + len)` of the destination, at or after the end
    /// of the previous view.
    fn next(&mut self, start: usize, len: usize) -> Result<DeviceSliceMut<'a, u8>, String> {
        let refused = || "pitched K/V copy pieces out of order".to_string();
        let skip = start.checked_sub(self.at).ok_or_else(refused)?;
        let rest = self.rest.take().ok_or_else(refused)?;
        if skip.checked_add(len).is_none_or(|end| end > rest.len()) {
            return Err(refused());
        }
        let (_, tail) = rest.split_at(skip);
        let (piece, tail) = tail.split_at(len);
        self.rest = Some(tail);
        self.at = start + len;
        Ok(piece)
    }
}

/// Copies `rows` rows of `width` bytes from `from` (rows `from_pitch` bytes
/// apart) into `to` (rows `to_pitch` apart) on `s`, each copy inside one
/// page of either side ([`page_pieces`]). With `across`, `from` may belong to
/// another stream and the copies have finished when this returns
/// ([`Stream::copy_across`]); otherwise they run in `s`'s order.
pub(crate) fn copy_rows(
    s: &Stream,
    from: DeviceSlice<'_, u8>,
    from_pitch: usize,
    to: DeviceSliceMut<'_, u8>,
    to_pitch: usize,
    (width, rows): (usize, usize),
    across: bool,
) -> Result<(), String> {
    check_span(from.len(), from_pitch, width, rows)?;
    check_span(to.len(), to_pitch, width, rows)?;
    let pieces = page_pieces(
        to.address(),
        to_pitch,
        from.address(),
        from_pitch,
        width,
        rows,
    );
    let source = |row: usize, offset: usize, len: usize| {
        let start = row * from_pitch + offset;
        from.range(start..start + len)
    };
    let block = |count: usize, pitch: usize| (count - 1) * pitch + width;
    let mut to = Ascending::new(to);
    // Plain copies across streams queue together and wait once.
    let mut queued = Vec::new();
    for piece in pieces {
        let (row, offset, bytes) = match piece {
            PagePiece::Rows { row, count } if count > 1 => {
                let target = to.next(row * to_pitch, block(count, to_pitch))?;
                let from_rows = source(row, 0, block(count, from_pitch));
                if across {
                    if !queued.is_empty() {
                        s.copy_across_all(&mut queued).map_err(hip)?;
                        queued.clear();
                    }
                    s.copy_2d_across(from_rows, from_pitch, target, to_pitch, width, count)
                        .map_err(hip)?;
                } else {
                    s.copy_2d(from_rows, from_pitch, target, to_pitch, width, count)
                        .map_err(hip)?;
                }
                continue;
            }
            PagePiece::Rows { row, .. } => (row, 0, width),
            PagePiece::Part { row, offset, bytes } => (row, offset, bytes),
        };
        let target = to.next(row * to_pitch + offset, bytes)?;
        let part = source(row, offset, bytes);
        if across {
            queued.push((part, target));
        } else {
            s.copy(part, target).map_err(hip)?;
        }
    }
    if !queued.is_empty() {
        s.copy_across_all(&mut queued).map_err(hip)?;
    }
    Ok(())
}

/// [`copy_rows`] from pageable host memory: every copy has finished when
/// this returns ([`Stream::upload`]).
pub(crate) fn upload_rows(
    s: &Stream,
    host: &[u8],
    host_pitch: usize,
    mut to: DeviceSliceMut<'_, u8>,
    to_pitch: usize,
    (width, rows): (usize, usize),
) -> Result<(), String> {
    check_span(host.len(), host_pitch, width, rows)?;
    check_span(to.len(), to_pitch, width, rows)?;
    let pieces = page_pieces(
        to.address(),
        to_pitch,
        host.as_ptr() as usize,
        host_pitch,
        width,
        rows,
    );
    for piece in pieces {
        match piece {
            PagePiece::Rows { row, count } if count > 1 => {
                let (from, at) = (row * host_pitch, row * to_pitch);
                let (from_len, to_len) = (
                    (count - 1) * host_pitch + width,
                    (count - 1) * to_pitch + width,
                );
                s.upload_2d(
                    &host[from..from + from_len],
                    host_pitch,
                    to.reborrow().range(at..at + to_len),
                    to_pitch,
                    width,
                    count,
                )
                .map_err(hip)?;
            }
            PagePiece::Rows { row, .. } => {
                let (from, at) = (row * host_pitch, row * to_pitch);
                s.upload(
                    &host[from..from + width],
                    to.reborrow().range(at..at + width),
                )
                .map_err(hip)?;
            }
            PagePiece::Part { row, offset, bytes } => {
                let (from, at) = (row * host_pitch + offset, row * to_pitch + offset);
                s.upload(
                    &host[from..from + bytes],
                    to.reborrow().range(at..at + bytes),
                )
                .map_err(hip)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_refuse_overlapping_rows() {
        assert_eq!(span(0, 64, 3), None);
        assert_eq!(span(0, 64, 1), Some(64));
        assert_eq!(span(100, 64, 3), Some(264));
        assert_eq!(span(100, 64, 0), Some(0));
    }
}

/// Device checks of the copies over a demand-mapped region (Gufo #1368's
/// fixture and FP16 K/V planes whose rows straddle pages):
/// cargo test --profile gpu-test -p gufo-qwen35 --features gpu --lib kv_copy
///
/// Maps state pages: run only with the user at the machine.
#[cfg(all(test, feature = "gpu"))]
mod gpu_tests {
    #![allow(clippy::unwrap_used)]

    use gufo_hip::vmm::{self, SessionState};
    use gufo_hip::{DeviceBuffer, Stream};
    use gufo_mem::{PAGE_BYTES, RegionShape, StateDeclaration};

    use super::*;

    /// A buffer over a state region of `bytes`, every row backed, filled
    /// with a pattern; demand-mapped where the device allows it.
    fn mapped(home: &Stream, bytes: usize) -> (DeviceBuffer<u8>, Vec<u8>) {
        vmm::enable_demand_mapping();
        let mut declaration = StateDeclaration::new(0);
        let id = declaration
            .context(RegionShape::new(4096, bytes / 4096), 1)
            .unwrap();
        let mut state = SessionState::create(home, &declaration, true).unwrap();
        let mut buffer = state.take::<u8>(id).unwrap();
        let region = buffer.state_region().unwrap().clone();
        assert_eq!(region.demand_mapped(), vmm::demand_mapped());
        region.ensure(bytes / 4096).unwrap();
        drop(region);
        let pattern: Vec<u8> = (0..bytes as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        home.upload(&pattern, buffer.as_mut_slice()).unwrap();
        (buffer, pattern)
    }

    fn bytes(home: &Stream, buffer: &DeviceBuffer<u8>) -> Vec<u8> {
        let mut back = vec![0; buffer.len()];
        home.download(buffer.as_slice(), &mut back).unwrap();
        back
    }

    /// Gufo #1368: five rows between disjoint parts of the mapped buffer at
    /// unequal pitches, the source cleared, then back; row bytes return and
    /// the padding between them stays zero.
    #[test]
    fn mapped_rows_round_trip_across_page_edges() {
        let home = Stream::new().unwrap();
        let (mut buffer, pattern) = mapped(&home, 4 * PAGE_BYTES);
        let float = 4;
        let page = PAGE_BYTES / float;
        let (width, rows, sp) = (5 * float, 5, 7 * float);
        let source = (3 * page - 2) * float;
        let dp = (page / 2 + 3) * float;
        let destination = (page - dp / float - 2) * float;
        let source_end = source + (rows - 1) * sp + width;
        let destination_end = destination + (rows - 1) * dp + width;
        assert!(destination_end <= source);
        {
            let (low, high) = buffer.as_mut_slice().split_at(source);
            copy_rows(
                &home,
                high.as_const().range(0..source_end - source),
                sp,
                low.range(destination..destination_end),
                dp,
                (width, rows),
                false,
            )
            .unwrap();
        }
        home.synchronize().unwrap();
        home.fill_bytes(buffer.slice_mut(source..source_end), 0)
            .unwrap();
        {
            let (low, high) = buffer.as_mut_slice().split_at(source);
            copy_rows(
                &home,
                low.as_const().range(destination..destination_end),
                dp,
                high.range(0..source_end - source),
                sp,
                (width, rows),
                false,
            )
            .unwrap();
        }
        let back = bytes(&home, &buffer);
        for row in 0..rows {
            let at = source + row * sp;
            assert_eq!(back[at..at + width], pattern[at..at + width], "row {row}");
            if row + 1 < rows {
                assert!(
                    back[at + width..at + sp].iter().all(|&b| b == 0),
                    "padding {row}"
                );
            }
        }
    }

    /// FP16 K/V planes of a context whose layers start off page boundaries,
    /// to a snapshot on another stream and back on the region's own.
    #[test]
    fn fp16_planes_round_trip_through_a_snapshot() {
        let home = Stream::new().unwrap();
        let (row_bytes, context, valid, layers) = (2048usize, 1000usize, 777usize, 16usize);
        let pitch = context * row_bytes;
        let (mut cache, pattern) = mapped(&home, (layers * pitch).next_multiple_of(4096));
        let width = valid * row_bytes;
        let transfer = Stream::new().unwrap();
        let mut snapshot = transfer.alloc_persistent::<u8>(layers * width).unwrap();
        home.synchronize().unwrap();
        copy_rows(
            &transfer,
            cache.as_slice(),
            pitch,
            snapshot.as_mut_slice(),
            width,
            (width, layers),
            true,
        )
        .unwrap();
        let mut copied = vec![0; snapshot.len()];
        transfer.download(snapshot.as_slice(), &mut copied).unwrap();
        for layer in 0..layers {
            assert_eq!(
                copied[layer * width..(layer + 1) * width],
                pattern[layer * pitch..layer * pitch + width],
                "layer {layer}"
            );
        }
        let snapshot = snapshot.freeze(&transfer).unwrap();
        home.fill_bytes(cache.as_mut_slice(), 0).unwrap();
        copy_rows(
            &home,
            snapshot.view(),
            width,
            cache.as_mut_slice(),
            pitch,
            (width, layers),
            false,
        )
        .unwrap();
        home.synchronize().unwrap();
        let back = bytes(&home, &cache);
        for layer in 0..layers {
            let at = layer * pitch;
            assert_eq!(
                back[at..at + width],
                pattern[at..at + width],
                "layer {layer}"
            );
            assert!(back[at + width..at + pitch].iter().all(|&b| b == 0));
        }
        // The same rows from pageable host memory.
        home.fill_bytes(cache.as_mut_slice(), 0).unwrap();
        upload_rows(
            &home,
            &copied,
            width,
            cache.as_mut_slice(),
            pitch,
            (width, layers),
        )
        .unwrap();
        assert_eq!(bytes(&home, &cache), back);
    }
}
