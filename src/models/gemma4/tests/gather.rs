//! The host's gather queue with the extension's `CopyRuns` kernel, on a
//! stream of its own under a lock, as the model's stream under its executor
//! lock (no model needed): a copy launches at once while nothing is queued,
//! and joins the batch while the stream is busy, a gather copies or the
//! lock is held; a wait launches the batch, also when its own copy launched
//! before.
//!
//! cargo test --profile gpu-test -p gufo-gemma4 --features gpu --test gather

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::{Completion, Region};
use gufo_engine_runner::gather::{GatherHome, GatherQueue};
use gufo_gemma4_kernels as k;
use gufo_hip::cache_backing::PinnedPages;
use gufo_hip::{DeviceBuffer, Stream};

struct Home(Mutex<Stream>);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl GatherHome for Home {
    fn with_stream(&self, f: &mut dyn FnMut(&Stream)) {
        f(&lock(&self.0));
    }

    fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool {
        self.0.try_lock().map(|stream| f(&stream)).is_ok()
    }
}

fn setup() -> (Arc<Home>, Arc<GatherQueue>) {
    let home = Arc::new(Home(Mutex::new(Stream::new().unwrap())));
    let queue = Arc::new(GatherQueue::new(home.clone(), k::copy_runs).unwrap());
    (home, queue)
}

/// Registered pages of `n` bytes holding a pattern of `seed`.
fn source(n: usize, seed: u8) -> (Region, Vec<u8>) {
    let pattern: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(29) ^ seed).collect();
    let pages = PinnedPages::commit(n, true).unwrap();
    assert!(pages.is_registered());
    let region = Region::new(pages).prefix(n).unwrap();
    region.copy_from(&pattern).unwrap();
    (region, pattern)
}

/// `n` device bytes of the home stream, with the stream idle afterwards.
fn target(home: &Home, n: usize) -> DeviceBuffer<u8> {
    let stream = lock(&home.0);
    let buffer = stream.alloc::<u8>(n).unwrap();
    stream.synchronize().unwrap();
    buffer
}

fn upload(queue: &Arc<GatherQueue>, source: &Region, target: &mut DeviceBuffer<u8>) -> Completion {
    queue
        .queue(1, |runs| runs.upload(vec![(source.clone(), target.as_mut_slice())]))
        .expect("a gatherable copy")
}

fn read(home: &Home, target: &DeviceBuffer<u8>) -> Vec<u8> {
    let mut bytes = vec![0; target.len()];
    lock(&home.0).download(target.as_slice(), &mut bytes).unwrap();
    bytes
}

#[test]
fn copies_launch_at_once_while_nothing_is_queued() {
    let (home, queue) = setup();
    let n = 1 << 20;
    let (source, pattern) = source(n, 1);
    let mut target = target(&home, n);
    let mut done = upload(&queue, &source, &mut target);
    assert_eq!(queue.queued(), 0, "an idle stream launches at once");
    assert!(done.succeeded_after_wait());
    assert!(read(&home, &target) == pattern);
}

#[test]
fn copies_join_the_batch_while_the_stream_is_busy_or_held() {
    let (home, queue) = setup();
    let n = 1 << 20;
    let (first, first_pattern) = source(n, 2);
    let (second, second_pattern) = source(n, 3);
    let mut a = target(&home, n);
    let mut b = target(&home, n);
    let mut busy = target(&home, 256 << 20);
    {
        let stream = lock(&home.0);
        for _ in 0..16 {
            stream.fill_bytes(busy.as_mut_slice(), 1).unwrap();
        }
    }
    let mut done_a = upload(&queue, &first, &mut a);
    let mut done_b = upload(&queue, &second, &mut b);
    assert_eq!(queue.queued(), 2, "a busy stream gathers the copies");
    assert!(!done_a.ready(), "not ready before the batch launches");
    assert!(done_a.succeeded_after_wait());
    assert_eq!(queue.queued(), 0, "the wait launched the batch");
    assert!(done_b.succeeded_after_wait());
    assert!(read(&home, &a) == first_pattern);
    assert!(read(&home, &b) == second_pattern);

    // A held lock (a forward in flight) also defers the launch. The
    // completion outlives the guard, so a failing check never waits for the
    // lock this thread holds.
    let mut done;
    let held = lock(&home.0);
    done = upload(&queue, &first, &mut b);
    assert_eq!(queue.queued(), 1, "a held lock gathers the copies");
    drop(held);
    assert!(done.succeeded_after_wait());
    assert!(read(&home, &b) == first_pattern);
}

#[test]
fn copies_join_the_batch_while_a_gather_copies() {
    let (home, queue) = setup();
    let big = 512 << 20;
    let n = 1 << 20;
    let (large, large_pattern) = source(big, 4);
    let (small, small_pattern) = source(n, 5);
    let mut a = target(&home, big);
    let mut b = target(&home, n);
    let mut done_a = upload(&queue, &large, &mut a);
    assert_eq!(queue.queued(), 0, "an idle stream launches at once");
    let mut done_b = upload(&queue, &small, &mut b);
    assert_eq!(queue.queued(), 1, "a gather in flight gathers the next copy");
    // Waiting for the launched copy launches the batch first.
    assert!(done_a.succeeded_after_wait());
    assert_eq!(queue.queued(), 0, "the wait launched the batch");
    assert!(done_b.succeeded_after_wait());
    assert!(read(&home, &a) == large_pattern);
    assert!(read(&home, &b) == small_pattern);
}
