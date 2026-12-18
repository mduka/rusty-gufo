//! Port of `tests/mem/ledger_test.cpp`: the state ledger, session accounts
//! and the host policy, on the CPU.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_mem::{
    FitKind, PAGE_BYTES, RegionShape, StateAccount, StateLedger, StateReservation,
    background_floor_bytes, fit_sessions, heap_covers_host, less_outstanding,
    parse_buddyinfo_page_blocks, parse_meminfo_available, parse_meminfo_free, parse_vmstat_counter,
    round_up_to_page,
};

const GIB: u64 = 1 << 30;

/// Tests that use the process's ledger run one at a time, as upstream's
/// test runs them in one thread.
fn process_ledger() -> (MutexGuard<'static, ()>, &'static StateLedger) {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    (guard, StateLedger::process())
}

#[test]
fn totals() {
    let ledger = StateLedger::new();
    ledger.add_reserved(10 * PAGE_BYTES);
    ledger.add_mapped(3 * PAGE_BYTES);
    ledger.add_pooled(2 * PAGE_BYTES);
    let totals = ledger.totals();
    assert_eq!(totals.reserved_bytes, 10 * PAGE_BYTES);
    assert_eq!(totals.outstanding_bytes, 5 * PAGE_BYTES);
    assert_eq!(ledger.unmapped_bytes(), 7 * PAGE_BYTES);
    // Pages pooled beyond the promise (a region was released) never make the
    // outstanding figure negative.
    ledger.remove_reserved(10 * PAGE_BYTES);
    ledger.remove_mapped(3 * PAGE_BYTES);
    assert_eq!(ledger.totals().outstanding_bytes, 0);
    assert_eq!(ledger.unmapped_bytes(), 0);
}

#[test]
fn meminfo() {
    assert_eq!(parse_meminfo_available("MemTotal: 100 kB\n"), None);
    assert_eq!(parse_meminfo_available("MemAvailable: 1000 kB\n"), Some(1000 * 1024));
    assert_eq!(
        parse_meminfo_available("MemAvailable: 1000 kB\nCmaFree: 400 kB\n"),
        Some(600 * 1024)
    );
    assert_eq!(parse_meminfo_available("CmaFree: 4000 kB\nMemAvailable: 1000 kB\n"), Some(0));
    let both = "MemFree: 300 kB\nMemAvailable: 1000 kB\nCmaFree: 100 kB\n";
    assert_eq!(parse_meminfo_free(both), Some(200 * 1024));
    assert_eq!(parse_meminfo_available(both), Some(900 * 1024));
    assert_eq!(parse_meminfo_free("MemAvailable: 1000 kB\n"), None);
    // Counts past u64 bytes saturate instead of wrapping.
    let huge = format!("MemAvailable: {} kB\n", u64::MAX / 512);
    assert_eq!(parse_meminfo_available(&huge), Some(u64::MAX));
}

#[test]
fn buddyinfo() {
    let text = "Node 0, zone      DMA      0      0      0      0      0      0      \
                0      0      1      1      2 \n\
                Node 0, zone   Normal   5971   9432   4910   5002   2927   3645   \
                1580   1719   1871   3283  25372 \n";
    let (order9, order10) = (4096u64 << 9, 4096u64 << 10);
    assert_eq!(
        parse_buddyinfo_page_blocks(text),
        Some((1 + 3283) * order9 + (2 + 25372) * order10)
    );
    assert_eq!(parse_buddyinfo_page_blocks(""), None);
}

/// The whole reserve range is a setting, `u64::MAX` included: the floor
/// saturates instead of wrapping, and nothing fits above it
/// (`ledger_test.cpp` `main`, Gufo #1894). Nothing else in this binary reads
/// the process reserve.
#[test]
fn vmstat() {
    let text = "workingset_refault_anon 7\n\
                workingset_refault_file 1234\n\
                workingset_refault_file_x 9\n";
    assert_eq!(parse_vmstat_counter(text, "workingset_refault_file"), Some(1234));
    assert_eq!(parse_vmstat_counter(text, "workingset_refault_anon"), Some(7));
    assert_eq!(parse_vmstat_counter(text, "workingset_refault"), None);
    assert_eq!(
        parse_vmstat_counter("workingset_refault_file x\n", "workingset_refault_file"),
        None
    );
    assert_eq!(parse_vmstat_counter("", "workingset_refault_file"), None);
}

#[test]
fn full_reserve_range() {
    gufo_mem::set_host_reserve_bytes(Some(u64::MAX));
    assert!(gufo_mem::host_reserve_configured());
    assert_eq!(gufo_mem::host_free_floor_bytes(), u64::MAX);
    assert!(!gufo_mem::can_create_pages_without_reclaim(1));
    gufo_mem::set_host_reserve_bytes(None);
    assert!(!gufo_mem::host_reserve_configured());
}

#[test]
fn floor() {
    assert_eq!(background_floor_bytes(0), 4 * GIB);
    assert_eq!(background_floor_bytes(32 * GIB), 4 * GIB);
    assert_eq!(background_floor_bytes(96 * GIB), 6 * GIB);
    assert_eq!(background_floor_bytes(128 * GIB), 8 * GIB);
    assert_eq!(background_floor_bytes(512 * GIB), 8 * GIB);
}

#[test]
fn heap_cover() {
    // 128 GiB host, 125 GiB visible: GTT at 124 GiB lends, at 100 GiB not.
    let host = 125 * GIB;
    assert!(heap_covers_host(124 * GIB, host));
    assert!(heap_covers_host(118 * GIB, host));
    assert!(!heap_covers_host(100 * GIB, host));
    assert!(!heap_covers_host(64 * GIB, host));
    assert!(!heap_covers_host(124 * GIB, 0));
}

#[test]
fn rounding() {
    assert_eq!(round_up_to_page(0), 0);
    assert_eq!(round_up_to_page(1), PAGE_BYTES);
    assert_eq!(round_up_to_page(PAGE_BYTES), PAGE_BYTES);
    assert_eq!(round_up_to_page(PAGE_BYTES + 1), 2 * PAGE_BYTES);
    assert_eq!(round_up_to_page(usize::MAX), usize::MAX / PAGE_BYTES * PAGE_BYTES);
}

#[test]
fn outstanding() {
    let (_guard, ledger) = process_ledger();
    let base = ledger.outstanding_bytes() as u64;
    let page = PAGE_BYTES as u64;
    ledger.add_reserved(4 * PAGE_BYTES);
    assert_eq!(less_outstanding(base + 10 * page), 6 * page);
    assert_eq!(less_outstanding(1), 0);
    ledger.remove_reserved(4 * PAGE_BYTES);
}

/// Cache pages beyond the cache's own grant stand for promised state: they
/// are not outstanding a second time, so every other budget sees what it saw
/// before the cache borrowed. Within its grant they are ordinary usage.
#[test]
fn lending() {
    let ledger = StateLedger::new();
    ledger.add_reserved(10 * PAGE_BYTES);
    ledger.add_mapped(2 * PAGE_BYTES);
    assert_eq!(ledger.borrowable_bytes(), 0);
    ledger.enable_lending();
    assert_eq!(ledger.borrowable_bytes(), 8 * PAGE_BYTES);
    ledger.add_lender_grant(3 * PAGE_BYTES);
    ledger.add_lendable(2 * PAGE_BYTES);
    let totals = ledger.totals();
    assert_eq!(totals.borrowed_bytes, 0);
    assert_eq!(totals.outstanding_bytes, 8 * PAGE_BYTES);
    ledger.add_lendable(4 * PAGE_BYTES);
    let totals = ledger.totals();
    assert_eq!(totals.borrowed_bytes, 3 * PAGE_BYTES);
    assert_eq!(totals.outstanding_bytes, 5 * PAGE_BYTES);
    // A borrowed page lent to a region: one page leaves the cache and is
    // mapped, so the promise and the borrowing shrink together.
    ledger.remove_lendable(PAGE_BYTES);
    ledger.add_mapped(PAGE_BYTES);
    let totals = ledger.totals();
    assert_eq!(totals.borrowed_bytes, 2 * PAGE_BYTES);
    assert_eq!(totals.outstanding_bytes, 5 * PAGE_BYTES);
    // Borrowing never exceeds the promise.
    ledger.add_lendable(20 * PAGE_BYTES);
    let totals = ledger.totals();
    assert_eq!(totals.borrowed_bytes, 7 * PAGE_BYTES);
    assert_eq!(totals.outstanding_bytes, 0);
}

#[test]
fn fit() {
    let shared = |sessions, session, demand, capacity| {
        let fit = fit_sessions(sessions, session, demand, capacity);
        (fit.kind, fit.full_sessions, fit.cap_bytes)
    };
    // 4 sessions of 10 (8 demand-mapped) in 25: 2 fit at full context; the 4
    // share 2 * 10 - 4 * 2 = 12, at least one full session's 8, leaving the
    // 5-byte remainder untouched.
    assert_eq!(shared(4, 10, 8, 25), (FitKind::Shared, 2, 12));
    assert_eq!(fit_sessions(2, 10, 8, 25).kind, FitKind::Fits);
    // Nothing demand-mapped, or no session at full context: refused.
    assert_eq!(fit_sessions(4, 10, 0, 25).kind, FitKind::Refused);
    assert_eq!(fit_sessions(4, 10, 8, 9).kind, FitKind::Refused);
    // Fixed state of 9 sessions (18) leaves 7 of 25: less than one full
    // session's demand-mapped state (8).
    assert_eq!(fit_sessions(9, 10, 8, 25).kind, FitKind::Refused);
    // Sessions whose fixed state alone passes the capacity: refused without
    // overflowing.
    assert_eq!(fit_sessions(usize::MAX, 10, 8, 25).kind, FitKind::Refused);

    // Two sessions with nonzero fixed state and one full-context session
    // (Gufo #2057, #2114): held - fixed_all = 10 - 4 = 6 < 8, so share one
    // full context (8) once capacity holds both sessions' fixed state plus
    // demand_bytes (12), without consuming the remaining headroom above 12.
    assert_eq!(shared(2, 10, 8, 10), (FitKind::Refused, 1, 0));
    assert_eq!(fit_sessions(2, 10, 8, 11).kind, FitKind::Refused);
    assert_eq!(shared(2, 10, 8, 12), (FitKind::Shared, 1, 8));
    assert_eq!(shared(2, 10, 8, 19), (FitKind::Shared, 1, 8));
    assert_eq!(shared(2, 10, 8, 20), (FitKind::Fits, 2, 0));

    // Inkling 2 Mini at 1M context (Gufo #2057): 32 GiB demand and about
    // 2.66 GiB fixed per session in about 62.69 GiB free share one 32 GiB
    // demand-mapped pool instead of refusing at 69.32 GiB.
    const INKLING_DEMAND: usize = 32 << 30;
    assert_eq!(
        shared(2, 37_216_641_000, INKLING_DEMAND, 67_312_874_946),
        (FitKind::Shared, 1, INKLING_DEMAND)
    );

    // 100% demand-mapped (and demand_bytes > session_bytes clamping) keeps
    // the full_sessions * demand_bytes cap and leaves the remainder
    // untouched.
    assert_eq!(shared(2, 10, 10, 15), (FitKind::Shared, 1, 10));
    assert_eq!(shared(2, 10, 12, 15), (FitKind::Shared, 1, 10));

    // Single-session configurations never share.
    assert_eq!(fit_sessions(1, 10, 8, 9).kind, FitKind::Refused);
    assert_eq!(fit_sessions(1, 10, 8, 10).kind, FitKind::Fits);

    // With full_sessions >= 2 when held - fixed_all < demand_bytes.
    assert_eq!(shared(8, 10, 8, 25), (FitKind::Shared, 2, 8));
    assert_eq!(shared(3, 10, 4, 24), (FitKind::Shared, 2, 4));

    // When fixed_all > held (no underflow of held - fixed_all).
    assert_eq!(shared(2, 10, 4, 17), (FitKind::Shared, 1, 4));
    assert_eq!(shared(6, 10, 3, 49), (FitKind::Shared, 4, 3));

    // Neither sessions * fixed nor fixed_all + demand_bytes may wrap near
    // usize::MAX.
    const THIRD: usize = usize::MAX / 3;
    // fixed = THIRD + 1, fixed_all = 2 * THIRD + 2: capacity - fixed_all =
    // THIRD - 2 < demand.
    assert_eq!(fit_sessions(2, 2 * THIRD + 1, THIRD, usize::MAX).kind, FitKind::Refused);
    const HALF: usize = usize::MAX / 2;
    assert_eq!(shared(2, HALF + 1, HALF, usize::MAX), (FitKind::Shared, 1, HALF));
}

#[test]
fn cap_and_accounts() {
    let (_guard, ledger) = process_ledger();
    // Page union of segments: two 1 MiB segments share one page.
    let pair = RegionShape { segments: 2, ..RegionShape::new(1 << 10, 1024) };
    assert_eq!(pair.page_bytes(1024), PAGE_BYTES);
    assert_eq!(pair.page_bytes(0), 0);
    // One row in each of two 4 MiB segments: the first page of each.
    let wide = RegionShape { segments: 2, ..RegionShape::new(1 << 12, 1024) };
    assert_eq!(wide.page_bytes(1), 2 * PAGE_BYTES);
    assert_eq!(wide.page_bytes(1024), 4 * PAGE_BYTES);

    // Without a cap every charge succeeds, as before accounts existed.
    let kv = RegionShape::new(1 << 10, 64 * 1024); // 64 MiB
    {
        let account = StateAccount::new(1024);
        let trims = Arc::new(Mutex::new(Vec::new()));
        let recorded = trims.clone();
        account.add_region(kv, 1, Some(Arc::new(move |rows| recorded.lock().unwrap().push(rows))));
        assert_eq!(account.full_bytes(), 32 * PAGE_BYTES);
        assert_eq!(account.bytes_for(0), 0);
        // 1 token + 1024 margin rows of 1 KiB: one page.
        assert_eq!(account.bytes_for(1), PAGE_BYTES);
        assert!(account.claim(64 * 1024, None));
        assert_eq!(account.charged_bytes(), 32 * PAGE_BYTES);
        assert_eq!(ledger.charged_bytes(), 32 * PAGE_BYTES);
        assert!(account.set_need(0));
        assert_eq!(ledger.charged_bytes(), 0);
        // Mapped pages stay charged past the need until trimmed.
        assert!(account.on_map(3 * PAGE_BYTES));
        assert_eq!(account.charged_bytes(), 3 * PAGE_BYTES);
        assert_eq!(account.tail_bytes(), 3 * PAGE_BYTES);
        assert!(account.claim(1, None));
        assert_eq!(account.tail_bytes(), 2 * PAGE_BYTES);
        // trim_to asks each region for its rows: 1 token + margin.
        account.trim_to(1);
        assert_eq!(*trims.lock().unwrap(), [1025]);
        account.on_unmap(2 * PAGE_BYTES); // what the region would report
        assert_eq!(account.charged_bytes(), PAGE_BYTES);
    }
    assert_eq!(ledger.charged_bytes(), 0);

    // With a cap, sessions together never charge more than it.
    ledger.set_promise_cap(40 * PAGE_BYTES);
    ledger.add_reserved(64 * PAGE_BYTES);
    assert_eq!(ledger.totals().reserved_bytes, 40 * PAGE_BYTES);
    assert_eq!(ledger.unmapped_bytes(), 40 * PAGE_BYTES);
    {
        let (a, b) = (StateAccount::new(0), StateAccount::new(0));
        a.add_region(kv, 1, None);
        b.add_region(kv, 1, None);
        assert!(a.claim(64 * 1024, None)); // 32 pages
        assert!(!b.claim(32 * 1024, None)); // 16 more pages: over the cap
        assert_eq!(b.need_tokens(), 0);
        assert!(b.claim(16 * 1024, None)); // 8 pages fit
        assert_eq!(ledger.chargeable_bytes(), 0);
        assert!(!b.on_map(9 * PAGE_BYTES)); // past its need and the cap
        assert!(b.on_map(8 * PAGE_BYTES)); // within its need: no new charge
        // A reservation taken ahead of the session: the claim draws on it.
        assert!(a.set_need(32 * 1024));
        assert_eq!(ledger.chargeable_bytes(), 16 * PAGE_BYTES);
        let mut reservation = StateReservation::new(16 * PAGE_BYTES);
        assert!(reservation.ok());
        assert_eq!(ledger.chargeable_bytes(), 0);
        assert!(!StateReservation::new(PAGE_BYTES).ok());
        assert!(a.claim(64 * 1024, Some(&mut reservation)));
        assert_eq!(reservation.bytes(), 0);
        // A failed claim returns what it took.
        assert!(a.set_need(48 * 1024)); // releases 8 pages
        assert!(b.claim(24 * 1024, None)); // takes 4 of them
        let mut some = StateReservation::new(2 * PAGE_BYTES);
        assert!(!a.claim(64 * 1024, Some(&mut some))); // needs 8: 2 + 2 left
        assert_eq!(some.bytes(), 2 * PAGE_BYTES);
        assert_eq!(a.need_tokens(), 48 * 1024);
    }
    assert_eq!(ledger.charged_bytes(), 0);
    ledger.remove_reserved(64 * PAGE_BYTES);
    ledger.set_promise_cap(0);
}

/// A reservation gives back what no claim took when it drops, and a moved-in
/// reservation releases the one it replaces.
#[test]
fn reservation_releases_on_drop() {
    let (_guard, ledger) = process_ledger();
    let mut first = StateReservation::new(3 * PAGE_BYTES);
    assert!(first.ok());
    assert_eq!(first.take(PAGE_BYTES), PAGE_BYTES);
    assert_eq!(ledger.charged_bytes(), 3 * PAGE_BYTES);
    first = StateReservation::new(PAGE_BYTES);
    // The first one's two remaining pages went back; the taken page stays
    // with whoever took it.
    assert_eq!(ledger.charged_bytes(), 2 * PAGE_BYTES);
    drop(first);
    assert_eq!(ledger.charged_bytes(), PAGE_BYTES);
    ledger.uncharge(PAGE_BYTES);
    assert!(StateReservation::new(0).ok());
    assert!(!StateReservation::default().ok());
}
