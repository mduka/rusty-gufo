//! Device checks of demand-mapped state regions (Gufo's
//! `tests/mem/region_test.cpp` at #1429, and
//! `tests/mem/session_state_test.cpp`): the whole-buffer fallback cleared
//! before its first write, segment growth, the ledger and the device's free
//! memory, capped accounts trimmed and grown back behind the remap barrier,
//! map-ahead, recycled pages, a failed barrier, a session's declared
//! buffers, graphs replayed over rows mapped after their capture, and pages
//! shared with checkpoints (the park, restores by mapping, rewinds that copy
//! through scratch aliases behind the barrier, the cache's view), read and
//! written by kernels.
//! cargo test --profile gpu-test -p gufo-hip --features gpu --test state_region
//!
//! Map pages only with the user at the machine: a missed mapping faults the
//! GPU. The barrier's kernel-read probes are `tests/remap_probes.rs`.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gufo_hip::vmm::{self, SessionState, StateRegion};
use gufo_hip::{DeviceBuffer, Event, Graph, Stream, remap_probe};
use gufo_mem::{
    PAGE_BYTES, ParkedPage, RegionError, RegionShape, RemapBarrier, SharedPage, StateAccount,
    StateBytes, StateDeclaration, StateLedger, round_up_to_page,
};

/// One test at a time: the pool, the ledger and the device are shared.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The process's pool with demand mapping on, or `None` where the device
/// has no virtual memory management (then only the fallback is checked).
fn pool() -> Option<Arc<vmm::StatePool>> {
    vmm::enable_demand_mapping();
    vmm::state_pool()
}

fn shape(row_bytes: usize, rows: usize, segments: usize) -> RegionShape {
    RegionShape { segments, ..RegionShape::new(row_bytes, rows) }
}

/// `FillRows`' pattern: word `i` of segment `segment` holds
/// `salt ^ (segment * 1000003 + i)`.
fn pattern(segment: usize, words: usize, salt: u32) -> Vec<u8> {
    (0..words)
        .flat_map(|i| {
            (salt ^ (segment as u32).wrapping_mul(1_000_003).wrapping_add(i as u32)).to_le_bytes()
        })
        .collect()
}

/// Writes the pattern into the first `rows` rows of every segment.
fn fill_rows(region: &StateRegion, rows: usize, salt: u32) {
    let backend = vmm::state_backend().unwrap();
    let range = region.range().unwrap();
    let shape = region.shape();
    let stride = shape.stride();
    for segment in 0..shape.segments {
        let bytes = pattern(segment, rows * shape.row_bytes / 4, salt);
        backend.upload(range, segment * stride, &bytes).unwrap();
    }
}

/// Whether the first `rows` rows of every segment hold the pattern.
fn rows_match(region: &StateRegion, rows: usize, salt: u32) -> bool {
    let backend = vmm::state_backend().unwrap();
    let range = region.range().unwrap();
    let shape = region.shape();
    let stride = shape.stride();
    (0..shape.segments).all(|segment| {
        let expected = pattern(segment, rows * shape.row_bytes / 4, salt);
        let mut back = vec![0; expected.len()];
        backend.download(range, segment * stride, &mut back).unwrap();
        back == expected
    })
}

/// Bytes of `buffer` that are not zero.
fn non_zero(home: &Stream, buffer: &DeviceBuffer<u8>) -> usize {
    let mut back = vec![0xa5; buffer.len()];
    home.download(buffer.as_slice(), &mut back).unwrap();
    back.iter().filter(|&&byte| byte != 0).count()
}

/// A consumer on another stream can write as soon as the fallback region
/// exists: its clear finished before it was published (Gufo #1311).
#[test]
fn whole_region_is_cleared_before_its_first_write() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let bytes = 4096;
    let mut declaration = StateDeclaration::new(0);
    let id = declaration.context(RegionShape::new(bytes, 1), 1).unwrap();
    let mut state = SessionState::create_in(None, &home, &declaration, true).unwrap();
    let mut whole = state.take::<u8>(id).unwrap();
    {
        let region = whole.state_region().unwrap();
        assert!(!region.demand_mapped());
        assert_eq!(region.backed_rows(), 1);
    }
    let mut back = vec![0xa5; bytes];
    home.download_bytes(whole.as_slice(), &mut back).unwrap();
    assert!(back.iter().all(|&byte| byte == 0));
    let (side, start, done) =
        (Stream::new().unwrap(), Event::new().unwrap(), Event::new().unwrap());
    {
        let fork = home.fork(&side, &start, &done).unwrap();
        fork.hand_over(whole.allocation()).unwrap();
        side.upload_bytes(&vec![0x5a; bytes], whole.as_mut_slice()).unwrap();
        fork.join().unwrap();
    }
    home.download_bytes(whole.as_slice(), &mut back).unwrap();
    assert!(back.iter().all(|&byte| byte == 0x5a));
}

/// Layer-major growth: every segment backs its first rows, odd strides share
/// boundary pages, and the address never moves.
#[test]
fn segments_grow_in_place() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(_pool) = pool() else {
        eprintln!("no demand mapping on this device: the whole-buffer path only");
        let region = vmm::create_state_region(&home, shape(3 * 1024, 5000, 7), None, 1).unwrap();
        assert!(!region.demand_mapped());
        assert_eq!(region.backed_rows(), 5000);
        return;
    };
    let (row_bytes, rows, segments) = (3 * 1024, 5000, 7);
    let region =
        vmm::create_state_region(&home, shape(row_bytes, rows, segments), None, 1).unwrap();
    assert!(region.demand_mapped());
    assert_eq!(region.bytes(), segments * rows * row_bytes);
    let base = region.address();
    for backed in [1, 700, 2049, rows] {
        region.ensure(backed).unwrap();
        assert!(region.backed_rows() >= backed);
        assert_eq!(region.address(), base);
        fill_rows(&region, backed, 7);
        assert!(rows_match(&region, backed, 7), "{backed} rows");
    }
    // Rows past the shape clamp instead of failing.
    region.ensure(rows * 4).unwrap();
    assert!(region.mapped_bytes() <= round_up_to_page(region.bytes()));
}

/// The ledger promises the whole region at creation and moves bytes from
/// outstanding to mapped as rows are backed; release returns everything.
/// The device's free memory as callers read it leaves the outstanding
/// promise out.
#[test]
fn ledger_and_free_memory_follow_the_region() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    if pool().is_none() {
        return;
    }
    let ledger = StateLedger::process();
    let before = ledger.totals();
    {
        let region =
            vmm::create_state_region(&home, RegionShape::new(4096, 4096), None, 1).unwrap(); // 16 MiB
        assert!(region.demand_mapped());
        assert_eq!(ledger.totals().reserved_bytes, before.reserved_bytes + (16 << 20));
        region.ensure(512).unwrap(); // one page
        let mapped = ledger.totals();
        assert_eq!(mapped.mapped_bytes, before.mapped_bytes + PAGE_BYTES);
        let (free_less, _) = gufo_hip::device_memory().unwrap();
        let (free_raw, _) = gufo_hip::device_memory_raw().unwrap();
        assert!(free_less + mapped.outstanding_bytes >= free_raw.saturating_sub(64 << 20));
    }
    let after = ledger.totals();
    assert_eq!(after.reserved_bytes, before.reserved_bytes);
    assert_eq!(after.mapped_bytes, before.mapped_bytes);
}

/// A session's account charges its regions' pages under a promise cap:
/// writes past it fail and map nothing more, map-ahead stops at the need,
/// trimming unmaps the pages rows no longer use and keeps the rows that
/// remain, and growing again maps zeroed pages there behind the barrier.
#[test]
fn capped_accounts_map_only_their_need() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(pool) = pool() else {
        return;
    };
    let ledger = StateLedger::process();
    let charged_before = ledger.charged_bytes();
    {
        let account = Arc::new(StateAccount::new(0));
        // Two segments of 8 MiB, rows of 2 KiB: 1,024 rows per page.
        let region =
            vmm::create_state_region(&home, shape(2048, 4096, 2), Some(&account), 1).unwrap();
        assert!(region.demand_mapped());
        assert_eq!(account.full_bytes(), 8 * PAGE_BYTES);
        ledger.set_promise_cap(charged_before + 4 * PAGE_BYTES);
        assert!(account.claim(2048, None)); // two pages per segment
        assert_eq!(account.charged_bytes(), 4 * PAGE_BYTES);
        region.map_ahead(4096);
        pool.drain();
        assert_eq!(region.backed_rows(), 2048);
        assert_eq!(region.ensure(3000), Err(RegionError::Exhausted));
        assert_eq!(region.mapped_bytes(), 4 * PAGE_BYTES);
        fill_rows(&region, 2048, 11);
        // Trim to 1,024 rows: one page per segment returns, the rows stay.
        assert_eq!(account.trim_to(1024), 2 * PAGE_BYTES);
        assert_eq!(region.mapped_bytes(), 2 * PAGE_BYTES);
        assert_eq!(region.backed_rows(), 1024);
        assert_eq!(account.charged_bytes(), 2 * PAGE_BYTES);
        assert!(rows_match(&region, 1024, 11));
        // Growing again maps zeroed pages: the addresses lost their pages a
        // moment ago, so they reach the new ones only after the barrier
        // `ensure` ran.
        let settles = RemapBarrier::stats().settles;
        assert!(account.claim(2048, None));
        region.ensure(2048).unwrap();
        assert!(RemapBarrier::stats().settles > settles);
        assert!(!RemapBarrier::pending());
        let backend = vmm::state_backend().unwrap();
        let stride = region.shape().stride();
        for segment in 0..2 {
            let mut back = vec![0xa5; 1024 * 2048];
            backend
                .download(region.range().unwrap(), segment * stride + 1024 * 2048, &mut back)
                .unwrap();
            assert!(back.iter().all(|&byte| byte == 0));
        }
        // The rows before them are still the region's own.
        assert!(rows_match(&region, 1024, 11));
        ledger.set_promise_cap(0);
    }
    assert_eq!(ledger.charged_bytes(), charged_before);
}

/// The pool thread maps ahead; a writer then finds its rows backed.
#[test]
fn map_ahead_backs_rows_on_the_pool_thread() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(pool) = pool() else {
        return;
    };
    let region = vmm::create_state_region(&home, shape(2048, 1 << 16, 4), None, 1).unwrap();
    region.ensure(16).unwrap();
    region.map_ahead(40_000);
    pool.drain();
    assert!(region.backed_rows() >= 40_000);
    region.ensure(40_000).unwrap();
    fill_rows(&region, 40_000, 5);
    assert!(rows_match(&region, 40_000, 5));
}

/// Pages recycled from a released region come back zeroed, as new ones do.
#[test]
fn recycled_pages_come_back_zeroed() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    if pool().is_none() {
        return;
    }
    let backend = vmm::state_backend().unwrap();
    let rows = 8 * PAGE_BYTES / 4096;
    {
        let dirty = vmm::create_state_region(&home, RegionShape::new(4096, rows), None, 1).unwrap();
        dirty.ensure(rows).unwrap();
        backend.upload(dirty.range().unwrap(), 0, &vec![0xff; dirty.bytes()]).unwrap();
    }
    let clean = vmm::create_state_region(&home, RegionShape::new(4096, rows), None, 1).unwrap();
    clean.ensure(rows).unwrap();
    let mut back = vec![0xa5; clean.bytes()];
    backend.download(clean.range().unwrap(), 0, &mut back).unwrap();
    assert!(back.iter().all(|&byte| byte == 0));
}

/// A barrier whose translation flush fails fails the growth over dirty
/// addresses and the creation of a region where another gave its addresses
/// back, which leaves the ledger as it was; with the flush back both work,
/// the new rows read zero and the kept rows are the region's own (Gufo
/// #1429 `FailedBarrier`). Rust keeps the pages the failed growth mapped,
/// owing their barrier and clear to the next call, where Gufo gives them
/// back.
#[test]
fn a_failed_barrier_publishes_no_remapped_rows() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    if pool().is_none() {
        return;
    }
    let ledger = StateLedger::process();
    let reserved_before = ledger.totals().reserved_bytes;
    let row_bytes = 4096;
    let rows = 4 * PAGE_BYTES / row_bytes;
    let small = || vmm::create_state_region(&home, RegionShape::new(row_bytes, 16), None, 1);
    let region =
        vmm::create_state_region(&home, RegionShape::new(row_bytes, rows), None, 1).unwrap();
    region.ensure(rows).unwrap();
    fill_rows(&region, rows, 21);
    // A region gives back addresses that had a page, and the upper half of
    // this one its pages: both are dirty, with no barrier since.
    let gone = small().unwrap();
    gone.ensure(16).unwrap();
    drop(gone);
    region.trim_to(rows / 2);
    assert_eq!(region.mapped_bytes(), 2 * PAGE_BYTES);
    RemapBarrier::set_translation_flush(Some(|| false));
    let before = RemapBarrier::stats();
    let grown = region.ensure(rows);
    let reserved = ledger.totals().reserved_bytes;
    let created = small().map(drop);
    let (reserved_after, after) = (ledger.totals().reserved_bytes, RemapBarrier::stats());
    vmm::install_remap_drain();
    assert_eq!(grown, Err(RegionError::SettleFailed));
    assert_eq!(region.backed_rows(), rows / 2);
    assert_eq!(region.mapped_bytes(), 4 * PAGE_BYTES);
    assert_eq!(created, Err(RegionError::SettleFailed));
    assert_eq!(reserved_after, reserved);
    assert!(after.unflushed >= before.unflushed + 2);
    // With the flush back, both work; the new rows are zero, the kept ones
    // the region's own.
    region.ensure(rows).unwrap();
    let backend = vmm::state_backend().unwrap();
    let mut upper = vec![0xa5; rows / 2 * row_bytes];
    backend.download(region.range().unwrap(), rows / 2 * row_bytes, &mut upper).unwrap();
    assert!(upper.iter().all(|&byte| byte == 0));
    assert!(rows_match(&region, rows / 2, 21));
    drop(small().unwrap());
    drop(region);
    assert_eq!(ledger.totals().reserved_bytes, reserved_before);
}

/// Copies outside the mapped pages are refused, not sent to the device.
#[test]
fn copies_stay_inside_mapped_pages() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    if pool().is_none() {
        return;
    }
    let backend = vmm::state_backend().unwrap();
    let region =
        vmm::create_state_region(&home, RegionShape::new(4096, 4 * PAGE_BYTES / 4096), None, 1)
            .unwrap();
    region.ensure(1).unwrap();
    let range = region.range().unwrap();
    let mut page = vec![0; PAGE_BYTES];
    backend.download(range, 0, &mut page).unwrap();
    assert!(backend.download(range, 1, &mut page).is_err());
    assert!(backend.upload(range, PAGE_BYTES, &[1]).is_err());
    assert!(backend.download(range, usize::MAX, &mut [0]).is_err());
}

/// Every kind of a declared session state lands where the declaration says:
/// fixed buffers and whole regions read zero and are backed at once,
/// context regions map pages only as rows are claimed and backed, and the
/// state gives every reservation and mapping back with its buffers.
#[test]
fn session_state_buffers_land_where_declared() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let demand = pool().is_some();
    let ledger = StateLedger::process();
    let before = ledger.totals();
    let mut declaration = StateDeclaration::new(32);
    // K/V-like rows: two planes of 3 MiB.
    let kv = declaration.context(shape(1536, 2048, 2), 1).unwrap();
    // Compressed rows, four tokens each.
    let compressed = declaration.context(RegionShape::new(2048, 1026), 4).unwrap();
    let whole = declaration.whole(RegionShape::new(256, 4097)).unwrap();
    let fixed = declaration.fixed(12345);
    {
        let mut state = SessionState::create(&home, &declaration, true).unwrap();
        assert_eq!(state.allocated_bytes(), declaration.bytes(StateBytes::Size));
        let account = state.account().unwrap().clone();
        let mut kv = state.take::<u8>(kv).unwrap();
        let compressed = state.take::<u8>(compressed).unwrap();
        let whole = state.take::<u8>(whole).unwrap();
        let fixed_buffer = state.take::<u8>(fixed).unwrap();
        assert!(state.take::<u8>(fixed).is_err(), "a buffer is taken once");
        assert!(fixed_buffer.state_region().is_none());
        assert_eq!(fixed_buffer.len(), 12345);
        let kv_region = kv.state_region().unwrap().clone();
        assert_eq!(kv_region.demand_mapped(), demand);
        assert_eq!(kv_region.shape().segments, 2);
        assert_eq!(kv.as_slice().address(), kv_region.address());
        // Every buffer reads zero before its first write.
        assert_eq!(non_zero(&home, &fixed_buffer), 0);
        assert_eq!(non_zero(&home, &whole), 0);
        assert_eq!(whole.state_region().unwrap().backed_rows(), 4097);
        if demand {
            assert_eq!(account.full_bytes(), declaration.context_bytes(StateBytes::Pages));
            assert_eq!(kv_region.backed_rows(), 0);
            assert_eq!(compressed.state_region().unwrap().backed_rows(), 0);
            assert_eq!(account.mapped_bytes(), 0);
            // The ledger holds every region's pages as reserved.
            assert_eq!(
                ledger.totals().reserved_bytes - before.reserved_bytes,
                declaration.bytes(StateBytes::Pages)
                    - declaration.buffer_bytes(fixed, StateBytes::Pages).unwrap()
            );
            // A claim of 100 tokens backs 100 + 32 rows of K/V and 33
            // compressed rows: three pages.
            assert!(account.claim(100, None));
            kv_region.ensure(132).unwrap();
            compressed.state_region().unwrap().ensure(33).unwrap();
            assert_eq!(account.mapped_bytes(), 3 * PAGE_BYTES);
            home.fill_bytes(kv.slice_mut(0..132 * 1536), 0x5a).unwrap();
            home.synchronize().unwrap();
        }
    }
    let after = ledger.totals();
    assert_eq!(after.reserved_bytes, before.reserved_bytes);
    assert_eq!(after.mapped_bytes, before.mapped_bytes);
}

/// Without context buffers there is nothing to charge: no account. A buffer
/// is taken only as whole values of its type.
#[test]
fn session_state_without_context_has_no_account() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let mut declaration = StateDeclaration::new(0);
    let a = declaration.fixed(64);
    let b = declaration.whole(RegionShape::new(64, 64)).unwrap();
    let odd = declaration.fixed(3);
    let mut state = SessionState::create(&home, &declaration, true).unwrap();
    assert!(state.account().is_none());
    let (a, b) = (state.take::<u32>(a).unwrap(), state.take::<u32>(b).unwrap());
    assert_eq!((a.len(), b.len()), (16, 1024));
    assert_ne!(a.as_slice().address(), b.as_slice().address());
    assert!(state.take::<u32>(odd).is_err());
}

/// Sessions come and go between requests: their pages return to the pool
/// and the next session's rows read zero again.
#[test]
fn repeated_sessions_read_zero() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let _pool = pool();
    let mut declaration = StateDeclaration::new(0);
    let rows = declaration.context(RegionShape::new(4096, 1024), 1).unwrap();
    for round in 0..4 {
        let mut state = SessionState::create(&home, &declaration, true).unwrap();
        assert!(state.account().unwrap().claim(1024, None));
        let mut buffer = state.take::<u8>(rows).unwrap();
        buffer.state_region().unwrap().ensure(1024).unwrap();
        assert_eq!(non_zero(&home, &buffer), 0, "round {round}");
        home.fill_bytes(buffer.as_mut_slice(), 0x5a).unwrap();
        home.synchronize().unwrap();
    }
}

/// A graph captured before growth replays over rows mapped after it
/// (Gufo's `GraphAcrossGrowth`, with a copy node for the kernel).
#[test]
fn graphs_replay_over_rows_mapped_after_their_capture() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    if pool().is_none() {
        return;
    }
    let (rows, row_bytes) = (1usize << 15, 1024usize);
    let mut declaration = StateDeclaration::new(0);
    let id = declaration.context(RegionShape::new(row_bytes, rows), 1).unwrap();
    let mut state = SessionState::create(&home, &declaration, true).unwrap();
    let mut target = state.take::<u8>(id).unwrap();
    let region = target.state_region().unwrap().clone();
    region.ensure(64).unwrap();
    let expected = pattern(0, rows * row_bytes / 4, 3);
    let mut source = home.alloc::<u8>(expected.len()).unwrap();
    home.upload(&expected, source.as_mut_slice()).unwrap();
    let graph = Graph::capture(&home, |s| {
        // The pool thread maps while this thread captures.
        region.map_ahead(rows);
        s.graph_copy(source.as_slice(), target.as_mut_slice())
    })
    .unwrap();
    region.ensure(rows).unwrap();
    graph.launch(&home).unwrap();
    home.synchronize().unwrap();
    let mut back = vec![0; expected.len()];
    home.download(target.as_slice(), &mut back).unwrap();
    assert!(back == expected);
}

/// Copies from or to another stream (`copy_across`) span a region's
/// separately mapped pages: one plain copy, which HIP accepts, where a
/// one-row 2D copy was refused (`hipErrorInvalidValue`, Gufo #1310).
#[test]
fn copies_across_streams_span_mapped_pages() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let _pool = pool();
    let bytes = 4 * PAGE_BYTES;
    let mut declaration = StateDeclaration::new(0);
    let id = declaration.context(RegionShape::new(4096, bytes / 4096), 1).unwrap();
    let mut state = SessionState::create(&home, &declaration, true).unwrap();
    let mut rows = state.take::<u8>(id).unwrap();
    rows.state_region().unwrap().ensure(bytes / 4096).unwrap();
    let expected = pattern(0, bytes / 4, 9);
    home.upload(&expected, rows.as_mut_slice()).unwrap();
    // Off page boundaries on both sides.
    let span = 1000..bytes - 3000;
    let side = Stream::new().unwrap();
    let mut copy = side.alloc_persistent::<u8>(span.len()).unwrap();
    side.copy_across(rows.slice(span.clone()), copy.as_mut_slice()).unwrap();
    let mut back = vec![0; span.len()];
    side.download(copy.as_slice(), &mut back).unwrap();
    assert!(back == expected[span.clone()]);
    home.fill_bytes(rows.as_mut_slice(), 0).unwrap();
    home.copy_across(copy.as_slice(), rows.slice_mut(span.clone())).unwrap();
    let mut all = vec![0xa5; bytes];
    home.download(rows.as_slice(), &mut all).unwrap();
    assert!(all[span.clone()] == expected[span.clone()]);
    assert!(all[..span.start].iter().chain(&all[span.end..]).all(|&b| b == 0));
}

// Shared pages (Gufo #1308 at #1429's region test). Every check reads and
// writes through kernels: after a remap a runtime copy can disagree with
// what kernels see through the same address. Pages are filled with one
// value each, so a read tells which page an address reaches.

/// Words of one page.
const PAGE_WORDS: usize = PAGE_BYTES / 4;

/// The process's park, or `None` where the cache may not hold device pages
/// (then nothing is shared and these checks are skipped).
fn park() -> Option<Arc<vmm::StatePark>> {
    pool()?;
    vmm::state_park()
}

/// Fills `words` words of `region` from byte `offset` on with `value`, by
/// a kernel.
fn kernel_fill(region: &StateRegion, offset: usize, words: usize, value: u32) {
    remap_probe::kernel_fill(region.range().unwrap(), offset, words, value).unwrap();
}

/// Whether 64 words spread over `words` words of `range` from byte
/// `offset` on, read by a kernel, are all `value`.
fn range_is(range: &vmm::VirtualRange, offset: usize, words: usize, value: u32) -> bool {
    let stride = (words / 64).max(1);
    let count = words.min(64);
    remap_probe::kernel_sample(range, offset, stride, count)
        .unwrap()
        .iter()
        .all(|&word| word == value)
}

fn region_is(region: &StateRegion, offset: usize, words: usize, value: u32) -> bool {
    range_is(region.range().unwrap(), offset, words, value)
}

/// Whether the parked page holds `value`, read by a kernel through its park
/// address.
fn parked_is(park: &vmm::StatePark, parked: &ParkedPage<vmm::HipStateBackend>, value: u32) -> bool {
    let (range, offset) = park.range_of(parked.address()).unwrap();
    range_is(&range, offset, PAGE_WORDS, value)
}

/// Page `p` of `region` filled with `salt + p`.
fn fill_pages(region: &StateRegion, pages: std::ops::Range<usize>, salt: u32) {
    for p in pages {
        kernel_fill(region, p * PAGE_BYTES, PAGE_WORDS, salt + p as u32);
    }
}

fn pages_are(region: &StateRegion, pages: std::ops::Range<usize>, salt: u32) -> bool {
    pages.into_iter().all(|p| region_is(region, p * PAGE_BYTES, PAGE_WORDS, salt + p as u32))
}

/// A checkpoint keeps a session's pages instead of copying its rows: the
/// park maps them a second time, a second session restores them by mapping,
/// the writer copies a page only when it rewrites shared rows, and the
/// ledger counts every page once (`SharedPages`).
#[test]
fn checkpoints_share_session_pages() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(park) = park() else {
        eprintln!("pages cannot be shared here: sharing skipped");
        return;
    };
    let pool = pool().unwrap();
    let ledger = StateLedger::process();
    let before = ledger.totals();
    let used_before = pool.stats().pages_in_use;
    let (row_bytes, rows_per_page) = (1024, PAGE_BYTES / 1024);
    let pages = 6;
    let rows = pages * rows_per_page;
    let a = vmm::create_state_region(&home, RegionShape::new(row_bytes, rows), None, 1).unwrap();
    let b = vmm::create_state_region(&home, RegionShape::new(row_bytes, rows), None, 1).unwrap();
    assert!(Arc::ptr_eq(&pool.find_region(a.address()).unwrap(), &a));
    assert!(Arc::ptr_eq(&pool.find_region(b.address() + 5).unwrap(), &b));
    // The writer fills four pages and half of the fifth.
    let frontier = 4 * rows_per_page + rows_per_page / 2;
    a.ensure(frontier).unwrap();
    fill_pages(&a, 0..4, 0xa0);
    kernel_fill(&a, 4 * PAGE_BYTES, PAGE_WORDS / 2, 0xa4);
    let mapped = ledger.totals().mapped_bytes;
    // A checkpoint shares the rows written so far: no copy, no new page.
    let mut parked = Vec::new();
    for p in 0..5 {
        let end = ((p + 1) * PAGE_BYTES).min(frontier * row_bytes);
        let page = a.share(p, end).unwrap();
        let at = park.park(&page).unwrap();
        assert!(Arc::ptr_eq(&park.park(&page).unwrap(), &at));
        assert!(park.contains(at.address()));
        parked.push(at);
    }
    assert_eq!(a.shared_pages(), 5);
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    assert_eq!(pool.stats().pages_in_use, used_before + 5);
    for (p, at) in parked.iter().enumerate().take(4) {
        assert!(parked_is(&park, at, 0xa0 + p as u32), "parked page {p}");
    }
    // Appending past the shared rows writes in place.
    a.prepare_write(frontier, frontier + 16, frontier).unwrap();
    assert_eq!(a.shared_pages(), 5);
    // A second session restores the four whole pages by mapping them.
    let mut plan: Vec<Option<Arc<SharedPage<vmm::HipStateBackend>>>> = vec![None; pages];
    for p in 0..4 {
        plan[p] = Some(parked[p].page().clone());
    }
    let adopted = b.restore(&plan, frontier);
    b.settle_remaps().unwrap();
    assert_eq!(adopted, [true, true, true, true, false, false]);
    assert_eq!(b.backed_rows(), 4 * rows_per_page);
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    b.ensure(frontier).unwrap();
    assert_eq!(ledger.totals().mapped_bytes, mapped + PAGE_BYTES);
    assert!(pages_are(&b, 0..4, 0xa0));
    // b rewinds into page 2 and rewrites from there: a copy of page 2, a
    // cleared page 3, reachable, copied and cleared only after the barrier.
    let rewind = 2 * rows_per_page + 100;
    b.prepare_write(rewind, 4 * rows_per_page, rewind).unwrap();
    b.settle_remaps().unwrap();
    assert_eq!(b.shared_pages(), 2);
    assert_eq!(ledger.totals().mapped_bytes, mapped + 3 * PAGE_BYTES);
    assert!(pages_are(&b, 0..3, 0xa0));
    assert!(region_is(&b, 3 * PAGE_BYTES, PAGE_WORDS, 0));
    let tail = (4 * rows_per_page - rewind) * row_bytes / 4;
    kernel_fill(&b, rewind * row_bytes, tail, 0xbb);
    assert!(region_is(&b, 2 * PAGE_BYTES, 100 * row_bytes / 4, 0xa2));
    assert!(region_is(&b, rewind * row_bytes, tail, 0xbb));
    // Neither the writer nor the checkpoint saw that.
    assert!(pages_are(&a, 0..4, 0xa0));
    assert!(parked_is(&park, &parked[3], 0xa3));
    // The writer is given to another conversation: the checkpoint keeps the
    // pages, and the writer maps new ones as it writes.
    let _ = a.restore(&[], rows);
    a.settle_remaps().unwrap();
    assert_eq!((a.backed_rows(), a.shared_pages()), (0, 0));
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    assert_eq!(ledger.totals().lendable_bytes, before.lendable_bytes + 3 * PAGE_BYTES);
    a.ensure(frontier).unwrap();
    fill_pages(&a, 0..4, 0xc0);
    for (p, at) in parked.iter().enumerate().take(4) {
        assert!(parked_is(&park, at, 0xa0 + p as u32));
    }
    // a restores the checkpoint into its new pages behind the barrier.
    let adopted = a.restore(&plan, frontier);
    a.settle_remaps().unwrap();
    assert!(adopted[0] && adopted[3] && !adopted[4]);
    assert!(pages_are(&a, 0..4, 0xa0));
    // The checkpoint is evicted; the park addresses go at the next sweep.
    parked.clear();
    plan.clear();
    assert!(park.stats().stale >= 5);
    assert!(park.sweep() >= 5);
    assert!(pages_are(&a, 0..4, 0xa0));
    assert!(pages_are(&b, 0..2, 0xa0));
    // Pages 0 and 1 are still shared by the two sessions: rewriting page 0
    // in place copies it.
    let mapped_now = ledger.totals().mapped_bytes;
    b.prepare_write(0, rows_per_page, rows_per_page).unwrap();
    b.settle_remaps().unwrap();
    assert_eq!(ledger.totals().mapped_bytes, mapped_now + PAGE_BYTES);
    kernel_fill(&b, 0, PAGE_WORDS, 0xdd);
    assert!(pages_are(&a, 0..1, 0xa0));
    drop((a, b));
    gufo_hip::collect_deferred_frees();
    let after = ledger.totals();
    assert_eq!(after.mapped_bytes, before.mapped_bytes);
    assert_eq!(after.lendable_bytes, before.lendable_bytes);
}

/// A region of several segments shares pages when each segment starts on a
/// page, and copies one page per segment back to back on a rewind: every
/// copy reaches its own new page, which it does only after the barrier
/// (`SharedSegments`).
#[test]
fn segments_share_and_copy_pages() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(park) = park() else {
        return;
    };
    let (row_bytes, rows_per_page) = (1024, PAGE_BYTES / 1024);
    let (segments, segment_pages) = (3, 4);
    let rows = segment_pages * rows_per_page;
    let a = vmm::create_state_region(&home, shape(row_bytes, rows, segments), None, 1).unwrap();
    let b = vmm::create_state_region(&home, shape(row_bytes, rows, segments), None, 1).unwrap();
    let frontier = 2 * rows_per_page + rows_per_page / 2;
    a.ensure(frontier).unwrap();
    for s in 0..segments {
        fill_pages(&a, s * segment_pages..s * segment_pages + 3, 0x10 * (s as u32 + 1));
    }
    let mut parked = Vec::new();
    let mut plan: Vec<Option<Arc<SharedPage<vmm::HipStateBackend>>>> =
        vec![None; segments * segment_pages];
    let stride = rows * row_bytes;
    for s in 0..segments {
        for p in 0..3 {
            let page = s * segment_pages + p;
            let shared = a
                .share(page, s * stride + ((p + 1) * PAGE_BYTES).min(frontier * row_bytes))
                .unwrap();
            parked.push(park.park(&shared).unwrap());
            if p < 2 {
                plan[page] = Some(shared);
            }
        }
    }
    assert_eq!(a.shared_pages(), 9);
    let adopted = b.restore(&plan, frontier);
    b.settle_remaps().unwrap();
    for (page, &adopted) in adopted.iter().enumerate() {
        assert_eq!(adopted, page % segment_pages < 2, "page {page}");
    }
    b.ensure(frontier).unwrap();
    let rewind = rows_per_page + 100;
    b.prepare_write(rewind, frontier, rewind).unwrap();
    b.settle_remaps().unwrap();
    assert_eq!(b.shared_pages(), 3);
    for s in 0..segments {
        let salt = 0x10 * (s as u32 + 1);
        let start = s * segment_pages;
        // Each segment's copy reached its own page.
        assert!(pages_are(&b, start..start + 2, salt), "segment {s}");
        kernel_fill(&b, s * stride + rewind * row_bytes, (frontier - rewind) * row_bytes / 4, 0xbb);
        assert!(region_is(
            &b,
            (start + 1) * PAGE_BYTES,
            100 * row_bytes / 4,
            salt + start as u32 + 1
        ));
        assert!(pages_are(&a, start..start + 3, salt));
        assert!(parked_is(&park, &parked[s * 3 + 1], salt + start as u32 + 1));
    }
    let _ = a.restore(&[], frontier);
    a.settle_remaps().unwrap();
    assert_eq!((a.shared_pages(), a.backed_rows()), (0, 0));
    parked.clear();
    plan.clear();
    let _ = park.sweep();
}

/// Regions a and b over three pages filled `salt + p` in a; b maps a's
/// pages, as a restore does, and rewinds into page 1 with `rewound`, which
/// queues a copy of the page whose first 100 rows b keeps.
struct Pair {
    a: Arc<StateRegion>,
    b: Arc<StateRegion>,
    parked: Vec<Arc<ParkedPage<vmm::HipStateBackend>>>,
}

const PAIR_ROW_BYTES: usize = 1024;
const PAIR_ROWS_PER_PAGE: usize = PAGE_BYTES / PAIR_ROW_BYTES;
const PAIR_ROWS: usize = 3 * PAIR_ROWS_PER_PAGE;

fn restored(home: &Stream, park: &vmm::StatePark, salt: u32) -> Pair {
    let create =
        || vmm::create_state_region(home, RegionShape::new(PAIR_ROW_BYTES, PAIR_ROWS), None, 1);
    let (a, b) = (create().unwrap(), create().unwrap());
    a.ensure(PAIR_ROWS).unwrap();
    fill_pages(&a, 0..3, salt);
    let mut parked = Vec::new();
    let mut plan = Vec::new();
    for p in 0..3 {
        let at = park.park(&a.share(p, (p + 1) * PAGE_BYTES).unwrap()).unwrap();
        plan.push(Some(at.page().clone()));
        parked.push(at);
    }
    let _ = b.restore(&plan, PAIR_ROWS);
    b.settle_remaps().unwrap();
    assert_eq!(b.shared_pages(), 3);
    Pair { a, b, parked }
}

fn rewind(pair: &Pair) -> Result<(), RegionError> {
    let rewind = PAIR_ROWS_PER_PAGE + 100;
    pair.b.prepare_write(rewind, 2 * PAIR_ROWS_PER_PAGE, rewind)
}

fn rewound(home: &Stream, park: &vmm::StatePark, salt: u32) -> Pair {
    let pair = restored(home, park, salt);
    rewind(&pair).unwrap();
    pair
}

/// b's page 1 holds its first 100 rows, copied from a's.
fn kept_rows_match(pair: &Pair, salt: u32) -> bool {
    region_is(&pair.b, PAGE_BYTES, 100 * PAIR_ROW_BYTES / 4, salt + 1)
}

/// The copies one region queued survive a failed barrier in another
/// region's settle; the next barrier that succeeds runs them
/// (`SharedCopiesSurviveFailedBarrier`).
#[test]
fn shared_copies_survive_a_failed_barrier() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(park) = park() else {
        return;
    };
    let pair = rewound(&home, &park, 0xb0);
    RemapBarrier::set_translation_flush(Some(|| false));
    let failed = pair.a.settle_remaps();
    vmm::install_remap_drain();
    assert_eq!(failed, Err(RegionError::SettleFailed));
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xb0));
}

/// A copy dropped before its barrier leaves its alias mapped and its source
/// page held; the next settle unmaps it, after a barrier run directly too.
/// Aliases given back go without a barrier, and a done alias goes even when
/// the barrier fails (`DroppedCopyAfterDirectBarrier`).
#[test]
fn dropped_copies_free_their_aliases() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(park) = park() else {
        return;
    };
    let pool = pool().unwrap();
    {
        let pair = rewound(&home, &park, 0xe0);
        let stats = pool.stats();
        assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (1, 1, 0));
        pair.b.trim_to(PAIR_ROWS_PER_PAGE);
        let stats = pool.stats();
        assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (0, 1, 1));
        let users = Arc::strong_count(pair.parked[1].page());
        assert!(RemapBarrier::settle());
        pair.b.settle_remaps().unwrap();
        let stats = pool.stats();
        assert_eq!((stats.aliases, stats.held_sources), (0, 0));
        assert_eq!(Arc::strong_count(pair.parked[1].page()), users - 1);
    }
    let pair = rewound(&home, &park, 0xe8);
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xe8));
    let alias = pool.alias_for_copy(pair.parked[0].page().handle().unwrap()).unwrap();
    alias.give_back(Some(pair.parked[0].page().clone()));
    let settles = RemapBarrier::stats().settles;
    RemapBarrier::hold();
    pool.unmap_done_aliases();
    RemapBarrier::release();
    assert_eq!((pool.stats().aliases, pool.stats().held_sources), (0, 0));
    assert_eq!(RemapBarrier::stats().settles, settles);
    let failing = rewound(&home, &park, 0xf0);
    failing.b.trim_to(PAIR_ROWS_PER_PAGE);
    RemapBarrier::set_translation_flush(Some(|| false));
    let settled = failing.b.settle_remaps();
    vmm::install_remap_drain();
    assert_eq!(settled, Err(RegionError::SettleFailed));
    assert_eq!((pool.stats().aliases, pool.stats().held_sources), (0, 0));
    failing.b.settle_remaps().unwrap();
}

/// An alias handed out before its copy was queued stays mapped through
/// every settle; a rewind that finds every scratch alias held waits for one
/// that another thread gives back, and with all of them held for longer
/// fails after the pool's alias wait and takes none for good
/// (`UnqueuedAliasStaysMapped`, `FullScratch` as of gufo-org/gufo#1562).
#[test]
fn held_aliases_stay_mapped_and_a_full_scratch_fails() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(park) = park() else {
        return;
    };
    let pool = pool().unwrap();
    let pair = rewound(&home, &park, 0xf1);
    let alias = pool.alias_for_copy(pair.parked[0].page().handle().unwrap()).unwrap();
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xf1));
    assert!(RemapBarrier::settle());
    pair.a.settle_remaps().unwrap();
    assert_eq!(pool.stats().aliases, 1);
    alias.give_back(Some(pair.parked[0].page().clone()));
    pair.a.settle_remaps().unwrap();
    assert_eq!(pool.stats().aliases, 0);
    drop(pair);
    let pair = restored(&home, &park, 0xf3);
    let page = pair.parked[0].page().clone();
    let holding = AtomicBool::new(false);
    let given_back = AtomicBool::new(false);
    let mut held = std::thread::scope(|scope| {
        let holder = scope.spawn(|| {
            let mut held: Vec<_> = (0..vmm::StatePool::SCRATCH_PAGES)
                .map(|_| pool.alias_for_copy(page.handle().unwrap()).unwrap())
                .collect();
            holding.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            given_back.store(true, Ordering::SeqCst);
            drop(held.pop());
            held
        });
        while !holding.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        rewind(&pair).unwrap();
        assert!(given_back.load(Ordering::SeqCst));
        holder.join().unwrap()
    });
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xf3));
    // This thread holds them all now: nobody gives one back.
    let again = restored(&home, &park, 0xf4);
    held.push(pool.alias_for_copy(page.handle().unwrap()).unwrap());
    assert_eq!(pool.stats().aliases, vmm::StatePool::SCRATCH_PAGES);
    let start = Instant::now();
    assert_eq!(rewind(&again), Err(RegionError::SettleFailed));
    assert!(start.elapsed() >= vmm::StatePool::ALIAS_WAIT);
    assert_eq!(pool.stats().aliases, vmm::StatePool::SCRATCH_PAGES);
    held.clear();
    rewind(&again).unwrap();
    again.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&again, 0xf4));
    assert_eq!(pool.stats().aliases, 0);
}

/// The cache's view of the park, as the factory gives it: rows within one
/// page of a region are shared at their park address and read there by a
/// kernel; the sweep after the view went unmaps the address.
#[test]
fn the_cache_shares_rows_through_the_park() {
    let _serial = serial();
    let home = Stream::new().unwrap();
    let Some(park) = park() else {
        return;
    };
    let rows = gufo_mem::create_shared_rows().expect("the pool installs the factory");
    let rows_per_page = PAGE_BYTES / 1024;
    let a = vmm::create_state_region(&home, RegionShape::new(1024, 2 * rows_per_page), None, 1)
        .unwrap();
    a.ensure(2 * rows_per_page).unwrap();
    fill_pages(&a, 0..2, 0x70);
    let view = rows.share(a.address() + PAGE_BYTES + 4096, 8192).unwrap();
    assert!(rows.contains(view.address()));
    let (range, offset) = park.range_of(view.address()).unwrap();
    assert!(range_is(&range, offset, 2048, 0x71));
    assert!(rows.share(a.address() + PAGE_BYTES - 1024, 2048).is_none());
    drop(view);
    rows.sweep();
    assert_eq!(park.stats().stale, 0);
    assert_eq!(a.shared_pages(), 0);
}
