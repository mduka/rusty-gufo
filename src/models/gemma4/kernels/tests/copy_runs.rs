//! The component cache's gather (`copy_runs`, the extension's `CopyRuns`)
//! between device memory and registered host pages, and the runs gufo-hip
//! refuses: cargo test --profile gpu-test -p gufo-gemma4-kernels --features gpu --test copy_runs

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_cache::{Completion, Region};
use gufo_gemma4_kernels as k;
use gufo_hip::Stream;
use gufo_hip::cache_backing::{CopyRuns, PinnedPages};

/// Launches the batch on `stream`.
fn launch(stream: &Stream, runs: &mut CopyRuns) -> Completion {
    let prepared = runs.prepare(stream).unwrap().expect("a nonempty batch");
    let launched = k::copy_runs(stream, Some(&prepared)).map(|_| ());
    prepared.finish(launched).unwrap()
}

#[test]
fn gathers_copy_every_run_and_refuse_what_the_kernel_cannot_touch() {
    let stream = Stream::new().unwrap();
    // Runs longer than one 64 KiB slab, and a short one.
    let n = 3 * 65536 + 4096;
    let split = 65536 + 16;
    let pattern: Vec<u8> = (0..n).map(|i| (i * 7 % 251) as u8).collect();
    let mut device = stream.alloc::<u8>(n).unwrap();
    stream.upload(&pattern, device.as_mut_slice()).unwrap();
    let pages = PinnedPages::commit(n, true).unwrap();
    assert!(pages.is_registered(), "pages are not registered");
    let host = Region::new(pages).prefix(n).unwrap();
    let mut runs = CopyRuns::new(&stream, 4).unwrap();

    // Device to host, in two runs of one launch.
    assert!(runs.download(vec![
        (device.slice(0..split), host.sub(0, split).unwrap()),
        (device.slice(split..n), host.sub(split, n - split).unwrap()),
    ]));
    assert_eq!(runs.len(), 2);
    // The pages are reserved for the copy until it settles.
    assert!(host.to_vec().is_err(), "host read while a gather may write");
    let mut done = launch(&stream, &mut runs);
    assert!(done.succeeded_after_wait());
    assert_eq!(host.to_vec().unwrap(), pattern, "downloaded bytes");

    // Host to device, the halves swapped.
    let mut back = stream.alloc::<u8>(n).unwrap();
    let half = n / 2;
    {
        let whole = back.as_mut_slice();
        let (low, high) = whole.split_at(half);
        assert!(runs.upload(vec![
            (host.sub(0, half).unwrap(), high),
            (host.sub(half, n - half).unwrap(), low),
        ]));
    }
    // The memory stays allocated until the gather ran.
    drop(device);
    let mut done = launch(&stream, &mut runs);
    assert!(done.succeeded_after_wait());
    let mut read = vec![0u8; n];
    stream.download(back.as_slice(), &mut read).unwrap();
    assert_eq!(&read[..n - half], &pattern[half..], "uploaded second half");
    assert_eq!(&read[n - half..], &pattern[..half], "uploaded first half");

    // Refused, changing nothing: misaligned ends or lengths, pageable
    // pages, memory of another stream, a batch without room, and a second
    // writer of the same pages.
    let source = stream.alloc::<u8>(4096).unwrap();
    let refusals = [
        (source.slice(16..32), host.sub(0, 16).unwrap()),
        (source.slice(0..16), host.sub(8, 16).unwrap()),
        (source.slice(0..24), host.sub(0, 24).unwrap()),
    ];
    for (i, (from, to)) in refusals.into_iter().enumerate() {
        let accepted = i == 0;
        assert_eq!(
            runs.download(vec![(from, to)]),
            accepted,
            "refusal case {i}"
        );
        if accepted {
            launch(&stream, &mut runs).wait();
        }
    }
    let pageable = Region::new(PinnedPages::commit(4096, false).unwrap());
    assert!(!runs.download(vec![(source.slice(0..4096), pageable)]));
    let other = Stream::new().unwrap();
    let foreign = other.alloc::<u8>(4096).unwrap();
    assert!(!runs.download(vec![(foreign.slice(0..4096), host.sub(0, 4096).unwrap())]));
    let too_many: Vec<_> = (0..5)
        .map(|i| (source.slice(0..16), host.sub(16 * i, 16).unwrap()))
        .collect();
    assert!(!runs.download(too_many));
    assert!(!runs.download(vec![
        (source.slice(0..16), host.sub(0, 16).unwrap()),
        (source.slice(16..32), host.sub(0, 16).unwrap()),
    ]));
    assert!(runs.is_empty(), "a refused batch kept runs");
    assert!(runs.prepare(&stream).unwrap().is_none());
    assert!(runs.prepare(&other).is_err(), "prepared on another stream");
}
