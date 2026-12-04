//! Shared helpers of the streaming and tiered tests.

#![allow(dead_code)]

use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use gufo_cache::disk::DiskFileId;
use gufo_cache::streaming::StagingAllocator;
use gufo_cache::testing::{FakeSlot, FakeStream};
use gufo_cache::{ComponentId, HostMemory, MutationGuard, Rows, SlotGuard, Stream, StreamLease};

/// A guard for slots no checkpoint borrows from.
pub struct NoGuard;

impl MutationGuard<FakeSlot> for NoGuard {
    fn before_overwrite(
        &self,
        _: &FakeSlot,
        _: ComponentId,
        _: Rows,
        _: Rows,
    ) -> gufo_cache::Result<()> {
        Ok(())
    }

    fn before_release(&self, _: &FakeSlot, _: ComponentId, _: Rows, _: Rows) {}
}

pub fn guard() -> SlotGuard<FakeSlot> {
    Arc::new(NoGuard)
}

pub fn directory() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("gufo-streaming-test-")
        .tempdir()
        .expect("temporary directory")
}

/// Host staging (the tests' stand-in for pinned staging).
pub fn allocate() -> StagingAllocator {
    Arc::new(|bytes| Ok(HostMemory::region(bytes)))
}

/// Delayed fake streams, one per lease.
pub fn lease() -> StreamLease {
    Arc::new(|| Some(Box::new(FakeStream::delayed()) as Box<dyn Stream>))
}

/// A one-shot event several threads can wait for.
#[derive(Clone, Default)]
pub struct Gate(Arc<(Mutex<bool>, Condvar)>);

impl Gate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(&self) {
        *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.0.1.notify_all();
    }

    pub fn is_open(&self) -> bool {
        *self.0.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn wait(&self) {
        let mut open = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        while !*open {
            open = self.0.1.wait(open).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Runs `f` on a thread and returns its result if it finishes within
/// `timeout`; `None` otherwise (the thread is left running).
pub fn within<T: Send + 'static>(
    timeout: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(f());
    });
    receiver.recv_timeout(timeout).ok()
}

/// A disk file ID of two little-endian bytes.
pub fn id(n: u32) -> DiskFileId {
    let mut id = [0; 16];
    id[0] = n as u8;
    id[1] = (n >> 8) as u8;
    id
}

/// Flips the first byte of a file.
pub fn corrupt(path: &std::path::Path, byte: u8) {
    use std::io::{Seek, SeekFrom, Write};
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open file to corrupt");
    file.seek(SeekFrom::Start(0)).expect("seek");
    file.write_all(&[byte]).expect("corrupt");
}
