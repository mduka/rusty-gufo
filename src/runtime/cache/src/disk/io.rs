//! Directory-relative file operations of the disk store (Gufo's
//! `src/core/platform/fs.hpp`, POSIX), with fault and observation hooks for
//! the tests behind the `testing` feature.

use std::ffi::CStr;
use std::fs::File;
use std::io::{self, Read, Write};
use std::num::NonZeroU64;
#[cfg(feature = "testing")]
use std::os::fd::AsRawFd;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
#[cfg(feature = "testing")]
use std::sync::Arc;

use rustix::fs::{Advice, AtFlags, FileType, FlockOperation, Mode, OFlags, RenameFlags};
use rustix::io::Errno;

/// Filesystem types whose `syncfs` flushes what `fsync` would
/// ([`Io::sync_filesystem`]).
const EXT4: u32 = 0x0000_EF53;
const XFS: u32 = 0x5846_5342;
const BTRFS: u32 = 0x9123_683E;
const F2FS: u32 = 0xF2F5_2010;
const TMPFS: u32 = 0x0102_1994;

/// What a file's status says about its identity (C++ `FileInfo`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FileInfo {
    pub(crate) device: u64,
    pub(crate) inode: u64,
    pub(crate) size: u64,
    pub(crate) modified_ns: i64,
    pub(crate) changed_ns: i64,
    pub(crate) regular: bool,
    pub(crate) links: u64,
    pub(crate) user_id: u32,
    pub(crate) permissions: u32,
}

impl FileInfo {
    fn from_stat(st: &rustix::fs::Stat) -> Self {
        Self {
            device: st.st_dev,
            inode: st.st_ino,
            size: st.st_size as u64,
            modified_ns: st.st_mtime * 1_000_000_000 + st.st_mtime_nsec as i64,
            changed_ns: st.st_ctime * 1_000_000_000 + st.st_ctime_nsec as i64,
            regular: FileType::from_raw_mode(st.st_mode) == FileType::RegularFile,
            links: st.st_nlink,
            user_id: st.st_uid,
            permissions: st.st_mode & 0o7777,
        }
    }

    /// A regular file with one link: the only kind the store adopts.
    pub(crate) fn managed(&self) -> bool {
        self.regular && self.links == 1
    }
}

/// Which namespace a read serves, for the tests' read accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadKind {
    Manifest,
    Payload,
}

/// I/O faults and observations a test injects into one store (the C++ tests
/// wrap `read`, `write`, `fsync` and `unlinkat` at link time).
#[cfg(feature = "testing")]
#[derive(Debug)]
pub struct IoFaults {
    /// Fails the call after this many more `fsync` calls (negative: never).
    pub fail_sync: std::sync::atomic::AtomicI64,
    /// The next `fsync` reports `EINTR` once.
    pub interrupt_sync: std::sync::atomic::AtomicBool,
    /// Fails the call after this many more `syncfs` calls with
    /// `syncfs_errno`. With faults the store never calls the host's
    /// `syncfs`, which a sandbox may refuse: the tests check ordering and
    /// error handling, not that data reached the disk.
    pub fail_syncfs: std::sync::atomic::AtomicI64,
    pub syncfs_errno: std::sync::atomic::AtomicI32,
    /// The next `syncfs` reports `EINTR` once.
    pub interrupt_syncfs: std::sync::atomic::AtomicBool,
    /// The filesystem type `fstatfs` reports, so `syncfs` runs wherever the
    /// test does (ext4 by default).
    pub filesystem_type: std::sync::atomic::AtomicU32,
    /// A thread other than the one that made these faults wrote a file.
    pub helper_wrote: std::sync::atomic::AtomicBool,
    owner: std::thread::ThreadId,
    /// Fails the call after this many more `write` calls with `ENOSPC`.
    pub fail_write: std::sync::atomic::AtomicI64,
    /// Writes at most two bytes per call.
    pub short_writes: std::sync::atomic::AtomicBool,
    /// The next unlink fails with `EIO` without effect.
    pub fail_unlink: std::sync::atomic::AtomicBool,
    /// The next successful unlink still reports `EIO`.
    pub unlink_effect_error: std::sync::atomic::AtomicBool,
    /// The next read reports `EINTR` once.
    pub interrupt_next_read: std::sync::atomic::AtomicBool,
    /// Reads at most one byte per call.
    pub shorten_reads: std::sync::atomic::AtomicBool,
    /// Records `sync:<path>` and `unlink:<path>` events.
    pub record: std::sync::atomic::AtomicBool,
    pub events: std::sync::Mutex<Vec<String>>,
    pub manifest_bytes: std::sync::atomic::AtomicU64,
    pub payload_bytes: std::sync::atomic::AtomicU64,
    /// Every manifest encoding of a publication fails as out of memory
    /// (the C++ test wraps `gufo_cache_manifest_encode`).
    pub fail_manifest_encode: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "testing")]
impl Default for IoFaults {
    fn default() -> Self {
        use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64};
        Self {
            fail_sync: AtomicI64::new(-1),
            interrupt_sync: AtomicBool::new(false),
            fail_syncfs: AtomicI64::new(-1),
            syncfs_errno: std::sync::atomic::AtomicI32::new(Errno::IO.raw_os_error()),
            interrupt_syncfs: AtomicBool::new(false),
            filesystem_type: std::sync::atomic::AtomicU32::new(EXT4),
            helper_wrote: AtomicBool::new(false),
            owner: std::thread::current().id(),
            fail_write: AtomicI64::new(-1),
            short_writes: AtomicBool::new(false),
            fail_unlink: AtomicBool::new(false),
            unlink_effect_error: AtomicBool::new(false),
            interrupt_next_read: AtomicBool::new(false),
            shorten_reads: AtomicBool::new(false),
            record: AtomicBool::new(false),
            events: std::sync::Mutex::new(Vec::new()),
            manifest_bytes: AtomicU64::new(0),
            payload_bytes: AtomicU64::new(0),
            fail_manifest_encode: AtomicBool::new(false),
        }
    }
}

#[cfg(feature = "testing")]
impl IoFaults {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn countdown(counter: &std::sync::atomic::AtomicI64) -> bool {
        use std::sync::atomic::Ordering;
        counter.load(Ordering::SeqCst) >= 0 && counter.fetch_sub(1, Ordering::SeqCst) == 0
    }

    fn event(&self, event: String) {
        if self.record.load(std::sync::atomic::Ordering::SeqCst) {
            self.events.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(event);
        }
    }

    /// Recorded events, emptying the record.
    pub fn take_events(&self) -> Vec<String> {
        std::mem::take(&mut *self.events.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }
}

#[cfg(feature = "testing")]
fn fd_path(fd: BorrowedFd<'_>) -> String {
    std::fs::read_link(format!("/proc/self/fd/{}", fd.as_raw_fd()))
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The store's I/O entry points.
#[derive(Debug, Clone, Default)]
pub(crate) struct Io {
    #[cfg(feature = "testing")]
    pub(crate) faults: Option<Arc<IoFaults>>,
}

fn errno(error: Errno) -> io::Error {
    error.into()
}

impl Io {
    /// Whether a test made manifest encoding fail.
    pub(crate) fn manifest_encode_fails(&self) -> bool {
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults {
            return faults.fail_manifest_encode.load(std::sync::atomic::Ordering::SeqCst);
        }
        false
    }

    /// `fsync`, retried on `EINTR`.
    pub(crate) fn sync(&self, fd: BorrowedFd<'_>) -> io::Result<()> {
        loop {
            #[cfg(feature = "testing")]
            if let Some(faults) = &self.faults {
                use std::sync::atomic::Ordering;
                if IoFaults::countdown(&faults.fail_sync) {
                    return Err(errno(Errno::IO));
                }
                if faults.interrupt_sync.swap(false, Ordering::SeqCst) {
                    continue;
                }
                faults.event(format!("sync:{}", fd_path(fd)));
            }
            match rustix::fs::fsync(fd) {
                Err(Errno::INTR) => continue,
                result => return result.map_err(errno),
            }
        }
    }

    /// Flushes the filesystem holding `dir` in one barrier (`syncfs`,
    /// Gufo's `SyncFilesystem`), retried on `EINTR`. `Unsupported` on all
    /// but ext2/3/4, XFS, Btrfs, F2FS and tmpfs, whose `syncfs` commits like
    /// `fsync` and reports writeback errors: FUSE, network and stacked
    /// filesystems may return without flushing. Callers then sync each
    /// file.
    pub(crate) fn sync_filesystem(&self, dir: BorrowedFd<'_>) -> io::Result<()> {
        #[allow(unused_mut)]
        let mut kind = rustix::fs::fstatfs(dir).map_err(errno)?.f_type as u32;
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults {
            kind = faults.filesystem_type.load(std::sync::atomic::Ordering::SeqCst);
        }
        if !matches!(kind, EXT4 | XFS | BTRFS | F2FS | TMPFS) {
            return Err(io::ErrorKind::Unsupported.into());
        }
        loop {
            #[cfg(feature = "testing")]
            if let Some(faults) = &self.faults {
                use std::sync::atomic::Ordering;
                if IoFaults::countdown(&faults.fail_syncfs) {
                    return Err(io::Error::from_raw_os_error(
                        faults.syncfs_errno.load(Ordering::SeqCst),
                    ));
                }
                if faults.interrupt_syncfs.swap(false, Ordering::SeqCst) {
                    continue;
                }
                faults.event(format!("syncfs:{}", fd_path(dir)));
                return Ok(());
            }
            match rustix::fs::syncfs(dir) {
                Err(Errno::INTR) => continue,
                result => return result.map_err(errno),
            }
        }
    }

    /// One `write` call: the bytes written; `Interrupted` errors are the
    /// caller's to retry.
    pub(crate) fn write(&self, file: &File, bytes: &[u8]) -> io::Result<usize> {
        #[allow(unused_mut)]
        let mut bytes = bytes;
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults {
            use std::sync::atomic::Ordering;
            if std::thread::current().id() != faults.owner {
                faults.helper_wrote.store(true, Ordering::SeqCst);
            }
            if IoFaults::countdown(&faults.fail_write) {
                return Err(errno(Errno::NOSPC));
            }
            if faults.short_writes.load(Ordering::SeqCst) {
                bytes = &bytes[..bytes.len().min(2)];
            }
        }
        let mut writer: &File = file;
        writer.write(bytes)
    }

    /// One `read` call; `Interrupted` errors are the caller's to retry.
    pub(crate) fn read(&self, file: &File, buffer: &mut [u8], kind: ReadKind) -> io::Result<usize> {
        #[allow(unused_mut)]
        let mut buffer = buffer;
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults {
            use std::sync::atomic::Ordering;
            if faults.interrupt_next_read.swap(false, Ordering::SeqCst) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            if faults.shorten_reads.load(Ordering::SeqCst) && buffer.len() > 1 {
                buffer = &mut buffer[..1];
            }
        }
        let mut reader: &File = file;
        let n = reader.read(buffer)?;
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults {
            use std::sync::atomic::Ordering;
            match kind {
                ReadKind::Manifest => faults.manifest_bytes.fetch_add(n as u64, Ordering::SeqCst),
                ReadKind::Payload => faults.payload_bytes.fetch_add(n as u64, Ordering::SeqCst),
            };
        }
        #[cfg(not(feature = "testing"))]
        let _ = kind;
        Ok(n)
    }

    pub(crate) fn unlink(&self, dir: &OwnedFd, name: &str) -> io::Result<()> {
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults {
            use std::sync::atomic::Ordering;
            if faults.fail_unlink.swap(false, Ordering::SeqCst) {
                return Err(errno(Errno::IO));
            }
            faults.event(format!("unlink:{}/{name}", fd_path(dir.as_fd())));
        }
        rustix::fs::unlinkat(dir, name, AtFlags::empty()).map_err(errno)?;
        #[cfg(feature = "testing")]
        if let Some(faults) = &self.faults
            && faults.unlink_effect_error.swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            return Err(errno(Errno::IO));
        }
        Ok(())
    }
}

const DIRECTORY: OFlags =
    OFlags::RDONLY.union(OFlags::DIRECTORY).union(OFlags::CLOEXEC).union(OFlags::NOFOLLOW);

/// How a file opens relative to its directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileMode {
    /// `O_NONBLOCK` keeps a FIFO carrying a cache file's name from blocking.
    Read,
    CreateNew,
    OpenOrCreate,
}

pub(crate) fn open_at(dir: &OwnedFd, name: &str, mode: FileMode) -> io::Result<File> {
    let flags = match mode {
        FileMode::Read => OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC | OFlags::NOFOLLOW,
        FileMode::CreateNew => {
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC | OFlags::NOFOLLOW
        }
        FileMode::OpenOrCreate => {
            OFlags::RDWR | OFlags::CREATE | OFlags::NONBLOCK | OFlags::CLOEXEC | OFlags::NOFOLLOW
        }
    };
    let mode = if mode == FileMode::Read { Mode::empty() } else { Mode::from_raw_mode(0o600) };
    rustix::fs::openat(dir, name, flags, mode).map(File::from).map_err(errno)
}

pub(crate) fn stat(file: &File) -> io::Result<FileInfo> {
    rustix::fs::fstat(file).map(|st| FileInfo::from_stat(&st)).map_err(errno)
}

/// Status of `name` without following a symbolic link.
pub(crate) fn stat_at(dir: &OwnedFd, name: &str) -> io::Result<FileInfo> {
    rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW)
        .map(|st| FileInfo::from_stat(&st))
        .map_err(errno)
}

/// Every entry of a directory but `.` and `..`, with its status.
pub(crate) fn list(dir: &OwnedFd) -> io::Result<Vec<(Vec<u8>, FileInfo)>> {
    let mut result = Vec::new();
    for entry in rustix::fs::Dir::read_from(dir).map_err(errno)? {
        let entry = entry.map_err(errno)?;
        let name: &CStr = entry.file_name();
        let bytes = name.to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        let st = rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW).map_err(errno)?;
        result.push((bytes.to_vec(), FileInfo::from_stat(&st)));
    }
    Ok(result)
}

/// `renameat2(RENAME_NOREPLACE)`.
pub(crate) fn rename_no_replace(from: &OwnedFd, to: &OwnedFd, name: &str) -> io::Result<()> {
    rustix::fs::renameat_with(from, name, to, name, RenameFlags::NOREPLACE).map_err(errno)
}

pub(crate) fn try_lock_exclusive(file: &File) -> io::Result<()> {
    rustix::fs::flock(file, FlockOperation::NonBlockingLockExclusive).map_err(errno)
}

/// Best-effort page-cache hint; `len` zero covers the whole file.
pub(crate) fn advise(file: &File, offset: u64, len: u64, need: bool) {
    let advice = if need { Advice::WillNeed } else { Advice::DontNeed };
    let _ = rustix::fs::fadvise(file, offset, NonZeroU64::new(len), advice);
}

/// Creates `name` (0700) if missing and opens it without following a link.
pub(crate) fn directory_at(parent: &OwnedFd, name: &str) -> io::Result<OwnedFd> {
    match rustix::fs::mkdirat(parent, name, Mode::from_raw_mode(0o700)) {
        Ok(()) | Err(Errno::EXIST) => {}
        Err(error) => return Err(errno(error)),
    }
    rustix::fs::openat(parent, name, DIRECTORY, Mode::empty()).map_err(errno)
}

/// The configured root without trailing `/` or `.` components, which would
/// make the kernel follow a final symbolic link. `..` stays: an earlier
/// component may be a link, and the kernel's resolution is authoritative.
pub(crate) fn root_path(path: &Path) -> PathBuf {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let mut bytes = path.as_os_str().as_bytes().to_vec();
    loop {
        // "x/" becomes "x", "x/." becomes "x/".
        if bytes.len() > 1 && (bytes.ends_with(b"/") || bytes.ends_with(b"/.")) {
            bytes.pop();
        } else {
            break;
        }
    }
    if bytes.is_empty() {
        bytes.push(b'.');
    }
    PathBuf::from(std::ffi::OsString::from_vec(bytes))
}

pub(crate) fn open_root(path: &Path) -> io::Result<OwnedFd> {
    let root = root_path(path);
    std::fs::create_dir_all(&root)?;
    rustix::fs::open(&root, DIRECTORY, Mode::empty()).map_err(errno)
}

/// Syncs every ancestor of `dir` up to the filesystem root.
pub(crate) fn sync_ancestors(io: &Io, dir: &OwnedFd) -> io::Result<()> {
    let mut ancestor = rustix::fs::openat(
        dir,
        "..",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(errno)?;
    loop {
        io.sync(ancestor.as_fd())?;
        let parent = rustix::fs::openat(
            &ancestor,
            "..",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(errno)?;
        let a = rustix::fs::fstat(&ancestor).map_err(errno)?;
        let b = rustix::fs::fstat(&parent).map_err(errno)?;
        if a.st_dev == b.st_dev && a.st_ino == b.st_ino {
            return Ok(());
        }
        ancestor = parent;
    }
}
