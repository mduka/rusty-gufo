//! Memory that payloads, borrowed rows and staging live in.
//!
//! C++ passes `std::span<std::byte>` for host and device memory alike and a
//! `shared_ptr<const void>` to keep storage alive. Here a [`Region`] names a
//! range of a [`Memory`] and holds it alive. The cache reads and writes host
//! memory only through [`Memory::read`] and [`Memory::write`]; device memory
//! refuses both, and implementations refuse host access while a device
//! transfer into or out of the range is pending. Adapters and the HIP backing
//! downcast a region's memory to their concrete type.

use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::{Error, Result};

pub trait Memory: Any + Send + Sync {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Host memory the cache may read and write (pinned or pageable).
    fn is_host(&self) -> bool;

    /// Page-locked host memory the device addresses directly.
    fn is_pinned(&self) -> bool {
        false
    }

    /// Runs `f` on host bytes `[offset, offset + len)`. Refuses device memory
    /// and a range a transfer is using.
    fn read(&self, offset: usize, len: usize, f: &mut dyn FnMut(&[u8])) -> Result<()>;

    /// Runs `f` on host bytes `[offset, offset + len)` for writing; as
    /// [`Memory::read`], and exclusive against other host accesses.
    fn write(&self, offset: usize, len: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<()>;
}

/// A range of memory that keeps its storage alive.
#[derive(Clone)]
pub struct Region {
    memory: Arc<dyn Memory>,
    offset: usize,
    len: usize,
}

impl std::fmt::Debug for Region {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Region")
            .field("memory", &Arc::as_ptr(&self.memory).cast::<()>())
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

impl Region {
    /// The whole memory.
    pub fn new(memory: Arc<dyn Memory>) -> Self {
        let len = memory.len();
        Self {
            memory,
            offset: 0,
            len,
        }
    }

    /// `[offset, offset + len)` of `memory`.
    pub fn of(memory: Arc<dyn Memory>, offset: usize, len: usize) -> Result<Self> {
        if offset.checked_add(len).is_none_or(|end| end > memory.len()) {
            return Err(Error::InvalidArgument("region exceeds its memory"));
        }
        Ok(Self {
            memory,
            offset,
            len,
        })
    }

    /// `[offset, offset + len)` relative to this region.
    pub fn sub(&self, offset: usize, len: usize) -> Result<Self> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::InvalidArgument("subregion exceeds its region"));
        }
        Ok(Self {
            memory: self.memory.clone(),
            offset: self.offset + offset,
            len,
        })
    }

    /// The first `len` bytes.
    pub fn prefix(&self, len: usize) -> Result<Self> {
        self.sub(0, len)
    }

    pub fn memory(&self) -> &Arc<dyn Memory> {
        &self.memory
    }

    /// Offset within the memory.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_host(&self) -> bool {
        self.memory.is_host()
    }

    /// Both regions name the same memory (C++ `SameOwner`).
    pub fn same_memory(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &other.memory)
    }

    /// This region starts where `previous` ends, in the same memory, so one
    /// transfer can cover both.
    pub fn follows(&self, previous: &Self) -> bool {
        self.same_memory(previous) && previous.offset + previous.len == self.offset
    }

    /// `self` extended by the adjacent `next`.
    pub fn join(&self, next: &Self) -> Result<Self> {
        if !next.follows(self) {
            return Err(Error::InvalidArgument("regions are not adjacent"));
        }
        Ok(Self {
            memory: self.memory.clone(),
            offset: self.offset,
            len: self.len + next.len,
        })
    }

    /// The memory as its concrete type.
    pub fn downcast<T: Memory>(&self) -> Option<&T> {
        let any: &dyn Any = self.memory.as_ref();
        any.downcast_ref::<T>()
    }

    pub fn read(&self, f: &mut dyn FnMut(&[u8])) -> Result<()> {
        self.memory.read(self.offset, self.len, f)
    }

    pub fn write(&self, f: &mut dyn FnMut(&mut [u8])) -> Result<()> {
        self.memory.write(self.offset, self.len, f)
    }

    /// Copies the region into `destination` (whose length must match).
    pub fn copy_to(&self, destination: &mut [u8]) -> Result<()> {
        if destination.len() != self.len {
            return Err(Error::InvalidArgument("copy length mismatch"));
        }
        self.read(&mut |bytes| destination.copy_from_slice(bytes))
    }

    /// Copies `source` (whose length must match) into the region.
    pub fn copy_from(&self, source: &[u8]) -> Result<()> {
        if source.len() != self.len {
            return Err(Error::InvalidArgument("copy length mismatch"));
        }
        self.write(&mut |bytes| bytes.copy_from_slice(source))
    }

    /// The region's bytes as a vector.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.len];
        self.copy_to(&mut bytes)?;
        Ok(bytes)
    }
}

/// Pageable host memory behind a mutex: the host-only storage of tests and
/// of the fallback when no device backing exists.
pub struct HostMemory {
    bytes: Mutex<Box<[u8]>>,
    len: usize,
}

impl HostMemory {
    pub fn zeroed(len: usize) -> Arc<Self> {
        Arc::new(Self {
            bytes: Mutex::new(vec![0; len].into_boxed_slice()),
            len,
        })
    }

    pub fn from_vec(bytes: Vec<u8>) -> Arc<Self> {
        let len = bytes.len();
        Arc::new(Self {
            bytes: Mutex::new(bytes.into_boxed_slice()),
            len,
        })
    }

    /// A region over all of new zeroed memory.
    pub fn region(len: usize) -> Region {
        Region::new(Self::zeroed(len))
    }
}

fn range(len: usize, offset: usize, count: usize) -> Result<std::ops::Range<usize>> {
    match offset.checked_add(count) {
        Some(end) if end <= len => Ok(offset..end),
        _ => Err(Error::InvalidArgument("host access exceeds its memory")),
    }
}

impl Memory for HostMemory {
    fn len(&self) -> usize {
        self.len
    }

    fn is_host(&self) -> bool {
        true
    }

    fn read(&self, offset: usize, len: usize, f: &mut dyn FnMut(&[u8])) -> Result<()> {
        let range = range(self.len, offset, len)?;
        let bytes = self.bytes.lock().unwrap_or_else(PoisonError::into_inner);
        f(&bytes[range]);
        Ok(())
    }

    fn write(&self, offset: usize, len: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<()> {
        let range = range(self.len, offset, len)?;
        let mut bytes = self.bytes.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut bytes[range]);
        Ok(())
    }
}

/// Memory the cache only accounts for: no bytes, refuses host access. Tests
/// that exercise ownership without physical payloads use it (the C++ tests'
/// `std::make_shared<int>(0)` owners).
pub struct OpaqueMemory {
    len: usize,
}

impl OpaqueMemory {
    pub fn region(len: usize) -> Region {
        Region::new(Arc::new(Self { len }))
    }
}

impl Memory for OpaqueMemory {
    fn len(&self) -> usize {
        self.len
    }

    fn is_host(&self) -> bool {
        false
    }

    fn read(&self, _: usize, _: usize, _: &mut dyn FnMut(&[u8])) -> Result<()> {
        Err(Error::Logic("opaque memory has no host bytes"))
    }

    fn write(&self, _: usize, _: usize, _: &mut dyn FnMut(&mut [u8])) -> Result<()> {
        Err(Error::Logic("opaque memory has no host bytes"))
    }
}
