//! What kind of device holds a file (`src/platform/os/storage_medium.{hpp,cpp}`
//! and `storage_medium_linux.cpp`, Gufo #1901): the n-gram table stays
//! resident when its model file sits on slow storage.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Device-mapper stacks are a few levels deep; the bound stops a cyclic fake
/// or corrupt tree (`kMaxSlaveDepth`).
const MAX_SLAVE_DEPTH: usize = 8;
/// Direct reads are aligned to this, which covers every logical block size
/// Linux uses (`kProbePage`).
const PROBE_PAGE: usize = 4096;

/// What kind of device holds a file's data (`StorageMedium`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageMedium {
    /// The OS does not say: no block device (ZFS, btrfs, network and FUSE
    /// file systems) or no queue information.
    #[default]
    Unknown,
    /// Every backing device reports itself as non-rotational (SSD, NVMe).
    SolidState,
    /// At least one backing device is a spinning disk.
    Rotational,
}

impl StorageMedium {
    /// "unknown", "solid_state" or "rotational" (`StorageMediumName`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::SolidState => "solid_state",
            Self::Rotational => "rotational",
        }
    }
}

/// The devices behind a file and what they are (`FileStorage`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileStorage {
    pub medium: StorageMedium,
    /// The backing block devices joined by '+' ("nvme0n1", "sda+sdb"), or
    /// what holds the file when no block device does ("zfs", "0:52").
    pub device: String,
}

#[derive(Default)]
struct Disks {
    names: Vec<String>,
    rotational: bool,
    unknown: bool,
}

/// The disks under sysfs block directory `dir`, a disk, partition or
/// stacked volume (`CollectDisks`).
fn collect_disks(dir: &Path, depth: usize, out: &mut Disks) {
    if depth > MAX_SLAVE_DEPTH {
        out.unknown = true;
        return;
    }
    if let Ok(entries) = std::fs::read_dir(dir.join("slaves")) {
        let mut found: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        if !found.is_empty() {
            found.sort();
            for slave in found {
                match std::fs::canonicalize(&slave) {
                    Ok(resolved) => collect_disks(&resolved, depth + 1, out),
                    Err(_) => out.unknown = true,
                }
            }
            return;
        }
    }
    // A partition's queue is its disk's, one directory up.
    if dir.join("partition").exists() {
        if let Some(parent) = dir.parent() {
            collect_disks(parent, depth + 1, out);
        }
        return;
    }
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if !out.names.contains(&name) {
        out.names.push(name);
    }
    let value = std::fs::read_to_string(dir.join("queue").join("rotational"))
        .ok()
        .and_then(|text| text.split_whitespace().next()?.parse::<i32>().ok());
    match value {
        Some(value @ (0 | 1)) => out.rotational = out.rotational || value == 1,
        _ => out.unknown = true,
    }
}

/// Classifies the block devices at sysfs directories `dirs`, named `id`
/// when none resolves (`DescribeDirs`).
fn describe_dirs(dirs: &[PathBuf], id: String) -> FileStorage {
    let mut disks = Disks::default();
    for dir in dirs {
        collect_disks(dir, 0, &mut disks);
    }
    if disks.names.is_empty() {
        return FileStorage { medium: StorageMedium::Unknown, device: id };
    }
    // A spinning disk anywhere in the stack slows the reads it serves, even
    // when another disk is unknown.
    let medium = if disks.rotational {
        StorageMedium::Rotational
    } else if disks.unknown {
        StorageMedium::Unknown
    } else {
        StorageMedium::SolidState
    };
    FileStorage { medium, device: disks.names.join("+") }
}

/// The storage of block device `major`:`minor` under a sysfs root such as
/// "/sys" (`DescribeBlockDevice`): a partition resolves to its disk, a
/// device-mapper, MD or LVM volume to its slaves, recursively. Unknown when
/// the device has no /sys/dev/block entry or a disk lacks queue/rotational.
pub fn describe_block_device(sys_root: &Path, major: u32, minor: u32) -> FileStorage {
    let id = format!("{major}:{minor}");
    match std::fs::canonicalize(sys_root.join("dev").join("block").join(&id)) {
        Ok(dir) => describe_dirs(&[dir], id),
        Err(_) => FileStorage { medium: StorageMedium::Unknown, device: id },
    }
}

/// [`describe_block_device`] over every device of the btrfs file system that
/// has `major`:`minor` among its devices (`sys_root`/fs/btrfs/*/devices), or
/// of that device alone when no btrfs file system lists it
/// (`DescribeFileSystemDevices`).
pub fn describe_file_system_devices(sys_root: &Path, major: u32, minor: u32) -> FileStorage {
    let id = format!("{major}:{minor}");
    let Ok(dir) = std::fs::canonicalize(sys_root.join("dev").join("block").join(&id)) else {
        return FileStorage { medium: StorageMedium::Unknown, device: id };
    };
    if let Ok(file_systems) = std::fs::read_dir(sys_root.join("fs").join("btrfs")) {
        for file_system in file_systems.flatten() {
            let Ok(devices) = std::fs::read_dir(file_system.path().join("devices")) else {
                continue;
            };
            let mut members: Vec<PathBuf> =
                devices.flatten().filter_map(|m| std::fs::canonicalize(m.path()).ok()).collect();
            if members.contains(&dir) {
                members.sort();
                return describe_dirs(&members, id);
            }
        }
    }
    describe_dirs(&[dir], id)
}

/// One line of /proc/self/mountinfo (`MountEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountEntry {
    pub mount_point: String,
    pub fs_type: String,
    /// The mount source: a device path ("/dev/mapper/root"), a dataset
    /// ("tank/models") or a share.
    pub source: String,
}

/// A mountinfo field with its octal escapes (\040) decoded.
fn unescape(field: &str) -> String {
    let bytes = field.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let octal = |b: u8, max: u8| (b'0'..=max).contains(&b);
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && octal(bytes[i + 1], b'3')
            && octal(bytes[i + 2], b'7')
            && octal(bytes[i + 3], b'7')
        {
            out.push(
                (bytes[i + 1] - b'0') * 64 + (bytes[i + 2] - b'0') * 8 + (bytes[i + 3] - b'0'),
            );
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The mount of `mountinfo` (/proc/self/mountinfo text) holding a file
/// (`FindMount`): the last line whose device field equals `device` ("0:38",
/// the file's st_dev), exact for bind mounts and overmounts; failing that,
/// the mount whose mount point is the longest prefix of absolute `path`, the
/// last such line on a tie.
pub fn find_mount(mountinfo: &str, path: &str, device: &str) -> Option<MountEntry> {
    let holds = |mount: &str| {
        if mount == "/" {
            return path.starts_with('/');
        }
        path.strip_prefix(mount).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    let (mut best, mut exact): (Option<MountEntry>, Option<MountEntry>) = (None, None);
    for line in mountinfo.split('\n') {
        let fields: Vec<&str> = line.split(' ').filter(|f| !f.is_empty()).collect();
        // id parent major:minor root mount-point options [optional...] - type
        // source super-options
        let Some(dash) = fields.iter().position(|&f| f == "-") else {
            continue;
        };
        if fields.len() < 5 || dash < 6 || fields.len() - dash < 3 {
            continue;
        }
        let entry = MountEntry {
            mount_point: unescape(fields[4]),
            fs_type: unescape(fields[dash + 1]),
            source: unescape(fields[dash + 2]),
        };
        if !device.is_empty() && fields[2] == device {
            exact = Some(entry);
            continue;
        }
        if !holds(&entry.mount_point) {
            continue;
        }
        if best.as_ref().is_none_or(|b| entry.mount_point.len() >= b.mount_point.len()) {
            best = Some(entry);
        }
    }
    exact.or(best)
}

/// The file system type of a file with no block device of its own: its name
/// for the common ones, else its magic number, else `device`
/// (`FileSystemName`).
fn file_system_name(file: &File, device: &str) -> String {
    let Ok(info) = rustix::fs::fstatfs(file) else {
        return device.to_string();
    };
    match info.f_type as u32 {
        0x2fc1_2fc1 => "zfs".into(),
        0x9123_683e => "btrfs".into(),
        0x6969 => "nfs".into(),
        0xff53_4d42 | 0xfe53_4d42 => "smb".into(),
        0x6573_5546 => "fuse".into(),
        0x0102_1994 => "tmpfs".into(),
        0x794c_7630 => "overlayfs".into(),
        other => format!("fs:0x{other:x}"),
    }
}

/// Classifies the storage holding `file` (`DescribeFileStorage`): its block
/// device through /sys, any rotational disk making it rotational and all
/// non-rotational solid state. A file system without a block device of its
/// own (btrfs) is resolved through the mount holding the file and, for
/// btrfs, every device of the file system; ZFS pools, network and FUSE file
/// systems stay unknown.
pub fn describe_file_storage(file: &File) -> FileStorage {
    let Ok(meta) = file.metadata() else {
        return FileStorage::default();
    };
    let dev = meta.dev();
    let (major, minor) = (rustix::fs::major(dev), rustix::fs::minor(dev));
    let sys = Path::new("/sys");
    if major != 0 {
        return describe_block_device(sys, major, minor);
    }
    // btrfs, ZFS and network file systems give their files an anonymous
    // device with no queue (btrfs one per subvolume); the mount holding the
    // file names the device behind it, if any.
    let anonymous = format!("{major}:{minor}");
    let fd = std::os::fd::AsRawFd::as_raw_fd(file);
    let path = std::fs::read_link(format!("/proc/self/fd/{fd}"))
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
    let Some(mount) = find_mount(&mountinfo, &path, &anonymous) else {
        return FileStorage {
            medium: StorageMedium::Unknown,
            device: file_system_name(file, &anonymous),
        };
    };
    match std::fs::metadata(&mount.source) {
        Ok(source) if mount.source.starts_with('/') && source.file_type().is_block_device() => {
            let rdev = source.rdev();
            describe_file_system_devices(sys, rustix::fs::major(rdev), rustix::fs::minor(rdev))
        }
        // A pool dataset ("tank/models"), a share or a FUSE source.
        _ => FileStorage {
            medium: StorageMedium::Unknown,
            device: format!("{}:{}", file_system_name(file, &anonymous), mount.source),
        },
    }
}

/// Measured random-read latency of a file range (`ReadLatency`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadLatency {
    /// Median of the timed reads.
    pub median: Duration,
    /// Timed reads, after one untimed read that wakes an idle device.
    pub reads: usize,
}

/// Times up to `reads` page-sized direct reads at pseudo-random pages of
/// `[offset, offset + length)` of `file`, bypassing the page cache
/// (`O_DIRECT`), and stops early once `budget` has passed with at least one
/// timed read (`ProbeRandomReadLatency`). None when the file system refuses
/// unbuffered reads (tmpfs) or a read fails: a cached figure would be
/// meaningless. The reads run back to back; nothing sleeps or polls.
pub fn probe_random_read_latency(
    file: &File,
    offset: u64,
    length: u64,
    reads: usize,
    budget: Duration,
) -> Option<ReadLatency> {
    let page = PROBE_PAGE as u64;
    let first = offset.div_ceil(page);
    let end = offset.checked_add(length)? / page;
    if reads == 0 || end <= first {
        return None;
    }
    let fd = std::os::fd::AsRawFd::as_raw_fd(file);
    let direct = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(format!("/proc/self/fd/{fd}"))
        .ok()?;
    // A page-aligned window of a buffer twice its size.
    let mut buffer = vec![0u8; 2 * PROBE_PAGE];
    let skip = buffer.as_ptr().align_offset(PROBE_PAGE);
    let window = buffer.get_mut(skip..skip + PROBE_PAGE)?;
    // A fixed sequence keeps the probe repeatable for the same file.
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ offset ^ length;
    let mut next_page = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (first + z % (end - first)) * page
    };
    let mut read_page = |at: u64| loop {
        match direct.read_at(window, at) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            result => return result.is_ok_and(|n| n == PROBE_PAGE),
        }
    };
    // The first read pays an idle device's wake-up, which a stream of row
    // reads does not.
    if !read_page(next_page()) {
        return None;
    }
    let mut samples = Vec::with_capacity(reads);
    let deadline = Instant::now() + budget;
    while samples.len() < reads {
        let at = next_page();
        let start = Instant::now();
        if !read_page(at) {
            return None;
        }
        let stop = Instant::now();
        samples.push(Duration::from_micros((stop - start).as_micros() as u64));
        if stop >= deadline {
            break;
        }
    }
    let mid = samples.len() / 2;
    let (_, &mut median, _) = samples.select_nth_unstable(mid);
    Some(ReadLatency { median, reads: samples.len() })
}

/// `tests/platform/os/platform_storage_medium_test.cpp`.
#[cfg(test)]
mod tests {
    use super::*;

    /// A fake /sys with the layout Linux uses (`FakeSys`): /sys/dev/block/M:m
    /// links to the device directory, partitions nest in their disk,
    /// stacked volumes list their members under slaves/.
    struct FakeSys {
        root: PathBuf,
    }

    impl FakeSys {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir()
                .join(format!("gufo-storage-medium-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("dev/block")).unwrap();
            Self { root }
        }

        fn write(path: &Path, text: &str) {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn link(&self, id: &str, dir: &Path) {
            std::os::unix::fs::symlink(dir, self.root.join("dev/block").join(id)).unwrap();
        }

        /// A disk under devices/, with queue/rotational unless `rotational`
        /// is negative.
        fn disk(&self, name: &str, id: &str, rotational: i32) -> PathBuf {
            let dir = self.root.join("devices/pci0000:00").join(name);
            std::fs::create_dir_all(&dir).unwrap();
            if rotational >= 0 {
                Self::write(&dir.join("queue/rotational"), &rotational.to_string());
            }
            self.link(id, &dir);
            dir
        }

        fn partition(&self, disk: &Path, name: &str, id: &str) -> PathBuf {
            let dir = disk.join(name);
            Self::write(&dir.join("partition"), "1");
            self.link(id, &dir);
            dir
        }

        /// A virtual volume (dm-N, mdN) over `members`; its own queue says
        /// rotational=0, as device-mapper reports, so only the members
        /// decide.
        fn volume(&self, name: &str, id: &str, members: &[&Path]) -> PathBuf {
            let dir = self.root.join("devices/virtual/block").join(name);
            Self::write(&dir.join("queue/rotational"), "0");
            std::fs::create_dir_all(dir.join("slaves")).unwrap();
            for member in members {
                let link = dir.join("slaves").join(member.file_name().unwrap());
                std::os::unix::fs::symlink(member, link).unwrap();
            }
            self.link(id, &dir);
            dir
        }

        /// A btrfs file system over `members`, as /sys/fs/btrfs/<uuid>/devices.
        fn btrfs(&self, uuid: &str, members: &[&Path]) {
            let dir = self.root.join("fs/btrfs").join(uuid).join("devices");
            std::fs::create_dir_all(&dir).unwrap();
            for member in members {
                std::os::unix::fs::symlink(member, dir.join(member.file_name().unwrap())).unwrap();
            }
        }
    }

    impl Drop for FakeSys {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn sysfs_layouts_resolve_to_their_disks() {
        let sys = FakeSys::new("layouts");
        let root = sys.root.clone();
        let sda = sys.disk("sda", "8:0", 1);
        let sda1 = sys.partition(&sda, "sda1", "8:1");
        let sda2 = sys.partition(&sda, "sda2", "8:2");
        let sdb = sys.disk("sdb", "8:16", 1);
        let nvme = sys.disk("nvme0n1", "259:0", 0);
        let nvme_p1 = sys.partition(&nvme, "nvme0n1p1", "259:1");
        sys.disk("vda", "252:0", -1);
        let check = |s: FileStorage, medium: StorageMedium, device: &str| {
            assert_eq!((s.medium, s.device.as_str()), (medium, device));
        };
        use StorageMedium::{Rotational, SolidState, Unknown};
        // A plain disk and a partition on it; NVMe, whole and partitioned.
        check(describe_block_device(&root, 8, 0), Rotational, "sda");
        check(describe_block_device(&root, 8, 1), Rotational, "sda");
        check(describe_block_device(&root, 259, 0), SolidState, "nvme0n1");
        check(describe_block_device(&root, 259, 1), SolidState, "nvme0n1");
        // Device-mapper over rotational partitions reports its disk once,
        // and the volume's own rotational=0 does not hide it.
        sys.volume("dm-0", "253:0", &[&sda1, &sda2]);
        check(describe_block_device(&root, 253, 0), Rotational, "sda");
        // LVM over an MD mirror of two spinning disks: two levels of slaves.
        let md0 = sys.volume("md0", "9:0", &[&sdb, &sda2]);
        sys.volume("dm-1", "253:1", &[&md0]);
        check(describe_block_device(&root, 253, 1), Rotational, "sda+sdb");
        // dm-crypt over NVMe stays solid state; a mix with one spinning disk
        // is rotational.
        let dm2 = sys.volume("dm-2", "253:2", &[&nvme_p1]);
        check(describe_block_device(&root, 253, 2), SolidState, "nvme0n1");
        sys.volume("dm-3", "253:3", &[&nvme_p1, &sdb]);
        check(describe_block_device(&root, 253, 3), Rotational, "nvme0n1+sdb");
        // btrfs over dm-crypt over NVMe; a two-device btrfs mounted by its
        // flash member still reads the disk; a device no btrfs lists is
        // described alone.
        sys.btrfs("de905c56", &[&dm2]);
        check(describe_file_system_devices(&root, 253, 2), SolidState, "nvme0n1");
        sys.btrfs("ec57ffa4", &[&nvme_p1, &sdb]);
        check(describe_file_system_devices(&root, 259, 1), Rotational, "nvme0n1+sdb");
        check(describe_file_system_devices(&root, 8, 1), Rotational, "sda");
        check(describe_file_system_devices(&root, 7, 7), Unknown, "7:7");
        // No queue/rotational: unknown, named. An anonymous device has no
        // /sys/dev/block entry; a missing tree is unknown, never an error.
        check(describe_block_device(&root, 252, 0), Unknown, "vda");
        check(describe_block_device(&root, 0, 52), Unknown, "0:52");
        assert_eq!(describe_block_device(&root.join("missing"), 8, 0).medium, Unknown);
        assert_eq!(
            [Rotational, SolidState, Unknown].map(StorageMedium::name),
            ["rotational", "solid_state", "unknown"]
        );
    }

    #[test]
    fn mounts_are_found_by_device_then_by_path() {
        let mountinfo = "45 1 0:38 /root / rw,noatime shared:1 - btrfs /dev/mapper/cryptroot \
                         rw,compress=zstd:3,ssd\n\
                         47 45 0:29 / /run rw,nosuid,nodev shared:2 - tmpfs tmpfs rw\n\
                         60 45 0:50 / /tank rw - zfs tank rw,xattr\n\
                         61 60 0:51 / /tank/models rw - zfs tank/models rw,xattr\n\
                         62 45 0:52 / /media/my\\040disk rw shared:9 master:3 - ext4 /dev/sdb1 rw\n\
                         63 45 0:53 / /models rw - nfs4 nas:/export rw\n\
                         broken line\n\
                         64 45 0:54 / /run/stacked rw - tmpfs first rw\n\
                         65 45 0:55 / /run/stacked rw - tmpfs second rw\n";
        let find = |path: &str, device: &str| find_mount(mountinfo, path, device);
        let m = find("/var/lib/gufo/models/x.gguf", "").unwrap();
        assert_eq!((m.mount_point.as_str(), m.fs_type.as_str()), ("/", "btrfs"));
        assert_eq!(m.source, "/dev/mapper/cryptroot");
        let m = find("/tank/models/q4/model.gguf", "").unwrap();
        assert_eq!((m.fs_type.as_str(), m.source.as_str()), ("zfs", "tank/models"));
        // A sibling sharing a prefix is not inside the mount.
        assert_eq!(find("/tank/models2/model.gguf", "").unwrap().source, "tank");
        let m = find("/media/my disk/model.gguf", "").unwrap();
        assert_eq!((m.fs_type.as_str(), m.source.as_str()), ("ext4", "/dev/sdb1"));
        assert_eq!(find("/models/a", "").unwrap().source, "nas:/export");
        assert_eq!(find("/run/stacked/a", "").unwrap().source, "second");
        assert!(find("relative/path", "").is_none());
        // The file's device names its mount exactly, even when the path
        // would pick another one or no path is known; an unlisted device
        // falls back to the path.
        assert_eq!(find("/tank/models/q4/model.gguf", "0:52").unwrap().source, "/dev/sdb1");
        assert_eq!(find("", "0:38").unwrap().source, "/dev/mapper/cryptroot");
        assert_eq!(find("/tank/models/a", "0:99").unwrap().source, "tank/models");
        // The longest mount point wins over a shorter one listed after it.
        let nested = "70 1 0:60 / /data/deep rw - ext4 /dev/sdc1 rw\n\
                      71 1 0:61 / /data rw - ext4 /dev/sdd1 rw\n";
        assert_eq!(find_mount(nested, "/data/deep/x", "").unwrap().source, "/dev/sdc1");
        assert!(find_mount("", "/a", "").is_none());
    }

    #[test]
    fn the_probe_reads_whole_pages_within_its_count() {
        let path =
            std::env::temp_dir().join(format!("gufo-storage-probe-{}.bin", std::process::id()));
        std::fs::write(&path, vec![b'x'; 1 << 20]).unwrap();
        let file = File::open(&path).unwrap();
        let budget = Duration::from_millis(50);
        // Ranges without a whole page and a zero read count are refused.
        assert!(probe_random_read_latency(&file, 10, 100, 8, budget).is_none());
        assert!(probe_random_read_latency(&file, 0, 1 << 20, 0, budget).is_none());
        // tmpfs refuses direct reads: then there is no figure.
        let probe =
            probe_random_read_latency(&file, 100, (1 << 20) - 100, 8, Duration::from_millis(200));
        if let Some(probe) = probe {
            assert!((1..=8).contains(&probe.reads));
        }
        // Reads past the end of the file fail, and give no figure.
        assert!(probe_random_read_latency(&file, 1 << 30, 1 << 20, 4, budget).is_none());
        let _ = std::fs::remove_file(&path);
    }
}
