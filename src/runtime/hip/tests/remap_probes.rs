//! The remap barrier's kernel-read probes (Gufo v0.36.0's
//! `docs/internal/state-memory-shared-pages/{idle2,sdma,rules}.hip`): which
//! page an address reaches after `hipMemUnmap` and `hipMemMap` of another
//! page, at once, after idle time and behind `gufo_mem::RemapBarrier`, with
//! the copy engine, beside other threads' kernels and beside another
//! process's. Regions trim and grow back, and the RAM cache gives state
//! pages back and commits new ones, at the same addresses behind the
//! barrier: these show whether it holds on a host. Run with the user at the
//! machine:
//!
//! cargo test --profile gpu-test -p gufo-hip --features gpu,cache --test remap_probes -- --test-threads=1 --nocapture

#![cfg(all(feature = "gpu", feature = "cache"))]
#![allow(clippy::unwrap_used)]

use std::process::{Command, Stdio};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use gufo_hip::remap_probe::{Beside, Wait, released_page_writes, remap_batches, run_kernels_for};

/// Set in the child process of [`barrier_beside_another_process`]: how long
/// it runs kernels.
const CHILD_LOAD_MS: &str = "GUFO_REMAP_PROBE_CHILD_MS";

/// One probe at a time: the barrier and the device are shared.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The hazard on this host, for the record (upstream, Linux 7.3.3: 44 of
/// 300 batches new at once, 300 of 300 after 100 us idle).
#[test]
fn remapped_addresses_at_once_and_after_idle_time() {
    let _serial = serial();
    let mut waits = vec![Wait::AtOnce];
    waits.extend([20, 60, 100, 150, 200, 400].map(|us| Wait::Idle(Duration::from_micros(us))));
    for wait in waits {
        let counts = remap_batches(300, wait, Beside::Nothing, 0).unwrap();
        eprintln!("{wait:?}: {counts:?}");
        assert_eq!(counts.batches, 300);
    }
}

/// The barrier makes every remapped address reach its new page: quiet,
/// under translation pressure, and with another thread's kernels that it
/// holds back. Only then the scratch pattern that releases the old page
/// before its address is used again.
#[test]
fn barrier_makes_every_remapped_address_new() {
    let _serial = serial();
    let quiet = remap_batches(3000, Wait::Barrier, Beside::Nothing, 0).unwrap();
    eprintln!("barrier, quiet: {quiet:?}");
    assert_eq!(quiet.all_new, quiet.batches, "{quiet:?}");
    let pressure = remap_batches(300, Wait::Barrier, Beside::Nothing, 3000).unwrap();
    eprintln!("barrier, 3,000 pages touched after the remap: {pressure:?}");
    assert_eq!(pressure.all_new, pressure.batches, "{pressure:?}");
    let bracketed = remap_batches(300, Wait::Barrier, Beside::BracketedKernels, 0).unwrap();
    eprintln!("barrier, bracketed kernels beside: {bracketed:?}");
    assert_eq!(bracketed.all_new, bracketed.batches, "{bracketed:?}");
    let (new, old) = released_page_writes(50, Wait::Barrier).unwrap();
    eprintln!("barrier, old page released first: {new} new, {old} old");
    assert_eq!((new, old), (50, 0));
    let flush = remap_batches(300, Wait::Flush, Beside::Nothing, 0).unwrap();
    eprintln!("translation flush alone, quiet: {flush:?}");
    assert_eq!(flush.all_new, flush.batches, "{flush:?}");
}

/// Kernels the barrier cannot see: it either finds the device busy at the
/// end of its idle time (and counts the barrier as unquiet) or the remap
/// reached anyway. Every submitter in the process must bracket its work.
#[test]
fn barrier_beside_kernels_it_cannot_see() {
    let _serial = serial();
    let counts = remap_batches(100, Wait::Barrier, Beside::Kernels, 0).unwrap();
    eprintln!("barrier, unbracketed kernels beside: {counts:?}");
    assert!(
        counts.all_new == counts.batches || counts.unquiet_barriers > 0,
        "{counts:?}"
    );
}

/// The copy engine reaches a remapped address's new page only after the
/// barrier (upstream: 0 of 20 at once, 400 of 400 after 200 us idle).
#[cfg(feature = "cache")]
#[test]
fn engine_copies_after_the_barrier() {
    use gufo_hip::remap_probe::engine_copies;

    let _serial = serial();
    let Some(at_once) = engine_copies(20, Wait::AtOnce, Beside::Nothing).unwrap() else {
        eprintln!("no copy engine that reaches mapped state pages: nothing to check");
        return;
    };
    eprintln!("engine, at once: {at_once:?}");
    let barrier = engine_copies(400, Wait::Barrier, Beside::Nothing)
        .unwrap()
        .unwrap();
    eprintln!("engine, barrier: {barrier:?}");
    assert_eq!(barrier.new, barrier.copies, "{barrier:?}");
    let bracketed = engine_copies(30, Wait::Barrier, Beside::BracketedKernels)
        .unwrap()
        .unwrap();
    eprintln!("engine, barrier, bracketed kernels beside: {bracketed:?}");
    assert_eq!(bracketed.new, bracketed.copies, "{bracketed:?}");
    // Whether the translation flush alone, without the idle time, also
    // reaches the engine's translations.
    let flush = engine_copies(400, Wait::Flush, Beside::Nothing)
        .unwrap()
        .unwrap();
    eprintln!("engine, translation flush alone: {flush:?}");
    assert_eq!(flush.new, flush.copies, "{flush:?}");
}

/// Another process's kernels, which no barrier of this process sees (the
/// user runs speech and llama.cpp servers beside gufo): remapping is safe
/// on this host only if the barrier's idle time still reaches the new pages.
#[test]
fn barrier_beside_another_process() {
    let _serial = serial();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "kernel_load_of_a_child_process",
            "--test-threads=1",
        ])
        .env(CHILD_LOAD_MS, "120000")
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    // The child's runtime starts and its kernels run.
    std::thread::sleep(Duration::from_secs(3));
    // The idle time alone settles 20 of 100 here (upstream's idle2.hip on
    // this host); the barrier's translation flush has to do it.
    let counts = remap_batches(100, Wait::Barrier, Beside::Nothing, 0);
    let flush = remap_batches(100, Wait::Flush, Beside::Nothing, 0);
    let engine = gufo_hip::remap_probe::engine_copies(100, Wait::Barrier, Beside::Nothing);
    let engine_flush = gufo_hip::remap_probe::engine_copies(100, Wait::Flush, Beside::Nothing);
    let _ = child.kill();
    let _ = child.wait();
    let counts = counts.unwrap();
    let flush = flush.unwrap();
    eprintln!("barrier, another process's kernels beside: {counts:?}");
    eprintln!("translation flush alone, another process's kernels beside: {flush:?}");
    assert_eq!(counts.all_new, counts.batches, "{counts:?}");
    assert_eq!(flush.all_new, flush.batches, "{flush:?}");
    // The copy engine alike, where it reaches mapped state pages.
    if let (Some(engine), Some(engine_flush)) = (engine.unwrap(), engine_flush.unwrap()) {
        eprintln!("engine, barrier, another process's kernels beside: {engine:?}");
        eprintln!(
            "engine, translation flush alone, another process's kernels beside: {engine_flush:?}"
        );
        assert_eq!(engine.new, engine.copies, "{engine:?}");
        assert_eq!(engine_flush.new, engine_flush.copies, "{engine_flush:?}");
    }
}

/// What a settle costs, and with Gufo's idle time (a measurement, not
/// a check: run it alone on an idle machine, under `machine-lock perf`):
/// cargo test --profile gpu-test -p gufo-hip --features gpu,cache --test
/// remap_probes settle_cost -- --ignored --nocapture
#[test]
#[ignore = "a measurement"]
fn settle_cost() {
    let _serial = serial();
    let cost = gufo_hip::remap_probe::settle_cost(2000);
    for (name, mut times) in [
        ("barrier (drains + flush)", cost.barrier),
        ("with Gufo's idle time", cost.with_idle),
    ] {
        times.sort();
        let at = |q: f64| times[((times.len() - 1) as f64 * q) as usize].as_secs_f64() * 1e6;
        let mean = times.iter().map(Duration::as_secs_f64).sum::<f64>() / times.len() as f64 * 1e6;
        eprintln!(
            "settle cost, {name}: n={} mean={mean:.1}us p10={:.1}us p50={:.1}us p90={:.1}us p99={:.1}us max={:.1}us",
            times.len(),
            at(0.1),
            at(0.5),
            at(0.9),
            at(0.99),
            at(1.0)
        );
    }
}

/// The load of [`barrier_beside_another_process`]; nothing without its
/// environment variable.
#[test]
fn kernel_load_of_a_child_process() {
    let Some(ms) = std::env::var(CHILD_LOAD_MS)
        .ok()
        .and_then(|ms| ms.parse().ok())
    else {
        return;
    };
    run_kernels_for(Duration::from_millis(ms)).unwrap();
}
