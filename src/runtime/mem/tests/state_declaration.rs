//! Port of `tests/mem/state_declaration_test.cpp`: the bytes a runner claims
//! follow from the declared buffers, counted as sizes or as the 2 MiB pages a
//! demand-mapped region reserves.

use gufo_mem::{
    PAGE_BYTES, RegionShape, ShapeError, StateAccount, StateBytes, StateDeclaration, StateKind,
};

const MIB: usize = 1 << 20;

fn shape(row_bytes: usize, rows: usize, segments: usize, segment_stride: usize) -> RegionShape {
    RegionShape { row_bytes, rows, segments, segment_stride }
}

#[test]
fn kinds_and_ids() {
    let mut state = StateDeclaration::new(64);
    assert_eq!(state.margin_tokens(), 64);
    assert!(!state.has_context());
    let fixed = state.fixed(100);
    let whole = state.whole(RegionShape::new(256, 10)).unwrap();
    assert!(!state.has_context());
    let context = state.context(RegionShape::new(1024, 4096), 4).unwrap();
    assert!(state.has_context());
    assert_eq!((fixed.index(), whole.index(), context.index()), (0, 1, 2));
    assert_eq!(state.buffers().len(), 3);
    assert_eq!(state.buffer(fixed).unwrap().kind, StateKind::Fixed);
    assert_eq!(state.buffer(whole).unwrap().kind, StateKind::Whole);
    assert_eq!(state.buffer(context).unwrap().kind, StateKind::Context);
    assert_eq!(state.buffer(context).unwrap().tokens_per_row, 4);
    assert_eq!(state.buffer(whole).unwrap().tokens_per_row, 1);
    // A fixed buffer is one row of its bytes, at least one.
    assert_eq!(state.buffer(fixed).unwrap().shape.row_bytes, 100);
    assert_eq!(state.buffer(fixed).unwrap().shape.rows, 1);
    let empty = state.fixed(0);
    assert_eq!(state.buffer_bytes(empty, StateBytes::Size), Some(1));
    // Zero tokens per row reads as one, as StateAccount does.
    let one = state.context(RegionShape::new(8, 8), 0).unwrap();
    assert_eq!(state.buffer(one).unwrap().tokens_per_row, 1);
    // An id of a longer declaration names no buffer here.
    let other = StateDeclaration::new(0);
    assert!(other.buffer(one).is_none());
    assert_eq!(other.buffer_bytes(one, StateBytes::Pages), None);
}

#[test]
fn sizes_and_pages() {
    let mut state = StateDeclaration::new(0);
    // 1 MiB + 256 bytes: one page counted as a size, two as pages.
    let odd = RegionShape::new(256, 4097);
    let a = state.context(odd, 1).unwrap();
    assert_eq!(state.buffer_bytes(a, StateBytes::Size), Some(4097 * 256));
    assert_eq!(state.buffer_bytes(a, StateBytes::Pages), Some(PAGE_BYTES));
    // Segments back to back: their pages are the union, not one per segment.
    let planes = shape(4096, 384, 8, 0);
    let b = state.context(planes, 1).unwrap();
    assert_eq!(state.buffer_bytes(b, StateBytes::Size), Some(8 * 384 * 4096));
    assert_eq!(state.buffer_bytes(b, StateBytes::Pages), Some(planes.page_bytes(planes.rows)));
    assert_eq!(state.buffer_bytes(b, StateBytes::Pages), Some(6 * PAGE_BYTES));
    // Strided segments span every stride but the last's.
    let strided = shape(512, 1024, 3, 4 * MIB);
    assert_eq!(strided.span_bytes(), 2 * 4 * MIB + MIB / 2);
    let c = state.whole(strided).unwrap();
    assert_eq!(state.buffer_bytes(c, StateBytes::Pages), Some(3 * PAGE_BYTES));
    let d = state.fixed(3 * MIB + 1);
    assert_eq!(state.buffer_bytes(d, StateBytes::Pages), Some(3 * MIB + 1));

    let size = 4097 * 256 + 8 * 384 * 4096 + strided.span_bytes() + 3 * MIB + 1;
    assert_eq!(state.bytes(StateBytes::Size), size);
    let pages = PAGE_BYTES + 6 * PAGE_BYTES + 3 * PAGE_BYTES + 3 * MIB + 1;
    assert_eq!(state.bytes(StateBytes::Pages), pages);
    // Only the buffers that grow with the context are demand-mapped.
    assert_eq!(state.context_bytes(StateBytes::Size), 4097 * 256 + 8 * 384 * 4096);
    assert_eq!(state.context_bytes(StateBytes::Pages), 7 * PAGE_BYTES);
}

/// A full claim on an account of the declared context buffers charges
/// exactly `context_bytes(Pages)`: the claim and the ledger see one number.
#[test]
fn account_agrees_with_pages() {
    let mut state = StateDeclaration::new(16);
    state.context(RegionShape::new(1024, 5000), 1).unwrap();
    state.context(RegionShape::new(2048, 5000 / 4 + 2), 4).unwrap();
    state.whole(RegionShape::new(256, 1251)).unwrap();
    state.fixed(4096);
    let account = StateAccount::new(state.margin_tokens());
    for buffer in state.buffers() {
        if buffer.kind == StateKind::Context {
            account.add_region(buffer.shape, buffer.tokens_per_row, None);
        }
    }
    assert_eq!(account.full_bytes(), state.context_bytes(StateBytes::Pages));
}

#[test]
fn invalid_shapes() {
    let mut state = StateDeclaration::new(0);
    assert_eq!(state.context(RegionShape::new(0, 1), 1), Err(ShapeError::NoRows));
    assert_eq!(state.context(RegionShape::new(1, 0), 1), Err(ShapeError::NoRows));
    assert_eq!(state.whole(shape(1, 1, 0, 0)), Err(ShapeError::NoRows));
    assert_eq!(state.context(shape(64, 64, 2, 64), 1), Err(ShapeError::SegmentsOverlap));
    // With two bytes per row, these spans wrap to zero and to the stride.
    let first_overflow = usize::MAX / 2 + 1;
    for rows in [first_overflow, first_overflow + 1] {
        let wrapping = shape(2, rows, 2, 2);
        assert_eq!(state.context(wrapping, 1), Err(ShapeError::SegmentsOverlap));
        assert_eq!(state.whole(wrapping), Err(ShapeError::SegmentsOverlap));
    }
    // Back-to-back segments whose span passes the address space.
    assert_eq!(state.context(shape(2, first_overflow, 1, 0), 1), Err(ShapeError::TooLarge));
    assert_eq!(
        state.whole(shape(MIB, MIB, usize::MAX / (MIB * MIB) + 1, 0)),
        Err(ShapeError::TooLarge)
    );
    assert!(state.buffers().is_empty());

    // A span must leave a page of the address space above it, as a
    // session's region does.
    let last_span = usize::MAX - PAGE_BYTES;
    assert_eq!(
        state.context(RegionShape::new(last_span + 1, 1), 1),
        Err(ShapeError::NoPageHeadroom)
    );
    assert_eq!(state.whole(shape(16, 1, 2, last_span - 15)), Err(ShapeError::NoPageHeadroom));
    let largest = state.context(RegionShape::new(last_span, 1), 1).unwrap();
    assert_eq!(state.buffer_bytes(largest, StateBytes::Size), Some(last_span));
    assert_eq!(state.buffer_bytes(largest, StateBytes::Pages), Some(last_span + 1));

    let adjacent = state.whole(shape(3, 2, 2, 6)).unwrap();
    assert_eq!(state.buffer_bytes(adjacent, StateBytes::Size), Some(12));
}
