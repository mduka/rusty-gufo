//! The host memory the snapshot budgets derive from (Gufo
//! `src/ext/host_budget.{hpp,cpp}`): `/proc/meminfo`, the process's cgroup
//! v2 limits, the state promised to sessions and, under a cgroup limit, the
//! amdgpu GTT pool and whether the kernel charges GTT to the cgroup (Gufo
//! #2066). Unified-memory device allocations draw from the same RAM, so
//! HIP's device capacity is not used.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// The value of a `/proc/meminfo` field in KiB, as the kernel prints it.
fn meminfo_kib(meminfo: &str, name: &str) -> Option<u64> {
    meminfo
        .lines()
        .find_map(|l| l.strip_prefix(name))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
}

/// KiB in bytes, saturating at the byte range.
fn kib_to_bytes(kib: u64) -> u64 {
    kib.saturating_mul(1024)
}

/// `Active(file)` plus `Inactive(file)` from `/proc/meminfo` text, in KiB:
/// page cache, which `MemAvailable` counts wherever it sits.
fn meminfo_file_kib(meminfo: &str) -> u64 {
    meminfo_kib(meminfo, "Active(file):")
        .unwrap_or(0)
        .saturating_add(meminfo_kib(meminfo, "Inactive(file):").unwrap_or(0))
}

/// The page cache that can sit in CMA pages: what the CMA area holds beyond
/// its free pages, at most all page cache. In any unit.
fn cma_page_cache(cma_area: u64, cma_free: u64, file: u64) -> u64 {
    file.min(cma_area.saturating_sub(cma_free))
}

/// `MemAvailable` from `/proc/meminfo` text minus `CmaFree` and the page
/// cache CMA pages may hold ([`HostMemorySample::cma_page_cache_bytes`] of
/// [`meminfo_sample`]), in bytes. Free CMA pages count as available but only
/// hold movable pages, not GPU allocations; the kernel's KHO scratch area can
/// make that several GiB. `None` without `MemAvailable`.
pub fn meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    let available = meminfo_kib(meminfo, "MemAvailable:")?;
    let cma_free = meminfo_kib(meminfo, "CmaFree:").unwrap_or(0);
    let cma_total = meminfo_kib(meminfo, "CmaTotal:").unwrap_or(0);
    let cma_cache = cma_page_cache(cma_total.max(cma_free), cma_free, meminfo_file_kib(meminfo));
    // The fields can exceed the byte range while their difference fits.
    Some(kib_to_bytes(available.saturating_sub(cma_free.saturating_add(cma_cache))))
}

/// The host memory figures the snapshot budgets derive from, in bytes
/// (`ext::HostMemorySample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemorySample {
    /// `MemAvailable`, or `MemFree` without it.
    pub available: u64,
    /// `CmaFree`: free CMA pages, KHO scratch included. `MemAvailable`
    /// counts them, but they hold only movable pages (page cache, anonymous
    /// memory), never pinned or GPU memory.
    pub cma_free: u64,
    /// The CMA area, free pages and used: `CmaTotal` or `cma_free`,
    /// whichever is larger, and from [`sample_host_memory`] at least the
    /// most free CMA pages this process has seen. KHO scratch is CMA that
    /// `CmaTotal` does not count, so until it drains this is less than its
    /// size (Gufo #2096).
    pub cma_area: u64,
    /// `Active(file)` plus `Inactive(file)`: page cache, which
    /// `MemAvailable` counts wherever it sits.
    pub file: u64,
    /// Room left under the process's cgroup v2 limits; `u64::MAX` without
    /// one.
    pub cgroup_available: u64,
    /// State promised to sessions but not yet committed.
    pub outstanding: u64,
    /// `MemTotal`; zero when unknown.
    pub total: u64,
    /// Whether `/proc/meminfo` is a container's view of its cgroup (LXCFS):
    /// LXCFS serves it ([`proc_meminfo_is_lxcfs`]) and `MemTotal` equals a
    /// `memory.max` on the process's cgroup path. Its `MemAvailable` then
    /// counts nothing outside the cgroup.
    pub meminfo_is_cgroup_view: bool,
    /// The limit, charged and reclaimable figures behind `cgroup_available`
    /// ([`CgroupMemory`]); the limit is `u64::MAX` without one.
    pub cgroup_limit: u64,
    pub cgroup_charged: u64,
    pub cgroup_reclaimable: u64,
    /// amdgpu GTT limit and use over all processes, sampled only under a
    /// cgroup limit; zero total when not sampled or unreadable.
    pub gtt_total: u64,
    pub gtt_used: u64,
    /// Whether this kernel charges the process's GTT to its memory cgroup
    /// ([`gtt_charged_to_cgroup`]); `None` until measured.
    pub gtt_charged: Option<bool>,
    /// amdgpu VRAM (the BIOS carve-out on an APU) of the same device,
    /// sampled with the GTT figures. Session state is GTT only while VRAM is
    /// the smaller pool.
    pub vram_total: u64,
}

impl Default for HostMemorySample {
    fn default() -> Self {
        Self {
            available: 0,
            cma_free: 0,
            cma_area: 0,
            file: 0,
            cgroup_available: u64::MAX,
            outstanding: 0,
            total: 0,
            meminfo_is_cgroup_view: false,
            cgroup_limit: u64::MAX,
            cgroup_charged: 0,
            cgroup_reclaimable: 0,
            gtt_total: 0,
            gtt_used: 0,
            gtt_charged: None,
            vram_total: 0,
        }
    }
}

/// Each bound the snapshot ceiling (or, without the reserve,
/// [`HostMemorySample::pinnable_bytes`]) takes the smallest of; `u64::MAX`
/// when a bound does not apply (`HostCeilingTerms`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostCeilingTerms {
    /// Available less the larger of CMA pages and the reserve, less
    /// outstanding state. CMA pages are the free ones and the page cache in
    /// the others ([`HostMemorySample::cma_page_cache_bytes`]). Not applied under a cgroup limit that GTT is not
    /// charged to when `/proc/meminfo` is the cgroup's view and the GTT term
    /// counts the state.
    pub host: u64,
    /// `cgroup_available` less the reserve; less outstanding state too
    /// unless the kernel is known not to charge GTT to the cgroup.
    pub cgroup: u64,
    /// GTT limit less GTT used (all processes), less the reserve, and less
    /// outstanding state unless VRAM is the larger pool (a carve-out holds
    /// the state). Only under a cgroup limit: the container cannot see the
    /// host's memory, but GTT figures are global. Not applied where
    /// `/proc/meminfo` is the host's and the device heap (the larger of GTT
    /// and VRAM) does not cover host memory ([`gufo_mem::heap_covers_host`]):
    /// the caches are then pinned or managed host memory, which GTT does not
    /// count.
    pub gtt: u64,
}

impl Default for HostCeilingTerms {
    fn default() -> Self {
        Self { host: u64::MAX, cgroup: u64::MAX, gtt: u64::MAX }
    }
}

impl HostCeilingTerms {
    fn smallest(&self) -> u64 {
        self.host.min(self.cgroup).min(self.gtt)
    }
}

impl HostMemorySample {
    /// The page cache that may sit in CMA pages: the CMA area less its free
    /// pages, at most `file` (`CmaPageCacheBytes`). `MemAvailable` counts
    /// it, but reclaiming it frees CMA pages, which pinned and GPU memory
    /// cannot use. A host under memory pressure fills free KHO scratch with
    /// page cache, so subtracting only free CMA pages showed it as
    /// available (Gufo #2096).
    pub fn cma_page_cache_bytes(&self) -> u64 {
        cma_page_cache(self.cma_area, self.cma_free, self.file)
    }

    /// The available memory that lives in CMA pages: free CMA pages and the
    /// page cache in the others.
    fn cma_counted(&self) -> u64 {
        self.cma_free.saturating_add(self.cma_page_cache_bytes())
    }

    /// The terms of this sample with `reserve` kept back from each
    /// (`SnapshotCeilingTerms`).
    pub fn ceiling_terms(&self, reserve: u64) -> HostCeilingTerms {
        let mut terms = HostCeilingTerms::default();
        let limited = self.cgroup_available != u64::MAX;
        // Session state is GTT, unless a carve-out larger than GTT holds it.
        // Where the kernel does not charge GTT to the cgroup, state promised
        // to sessions takes nothing of the cgroup's room and is budgeted
        // against GTT and the host instead (Gufo #2030). Until that is
        // measured, it comes off the cgroup room as well.
        let state_outside_cgroup = limited && self.gtt_charged == Some(false);
        // With a large carve-out, session state lives in VRAM rather than GTT.
        let state_in_gtt = self.gtt_total != 0 && self.vram_total < self.gtt_total;
        if !(state_outside_cgroup && state_in_gtt && self.meminfo_is_cgroup_view) {
            terms.host = self
                .available
                .saturating_sub(self.cma_counted().max(reserve))
                .saturating_sub(self.outstanding);
        }
        if limited {
            terms.cgroup = self.cgroup_available.saturating_sub(reserve);
            if !state_outside_cgroup {
                terms.cgroup = terms.cgroup.saturating_sub(self.outstanding);
            }
            // Where /proc/meminfo is the cgroup's own view (LXCFS), the
            // container cannot see memory the host gave others, GTT
            // included, but the GTT figures are global: they keep the
            // budget within what the host still has (Gufo #2030). Where the
            // device heap covers host memory, the caches are device pages,
            // which are GTT. Elsewhere they are pinned or managed host
            // memory, which the GTT figures do not count, and the host term
            // sees the host, so free GTT does not bound them (Gufo #2159).
            let caches_outside_gtt = !self.meminfo_is_cgroup_view
                && self.total != 0
                && !gufo_mem::heap_covers_host(self.gtt_total.max(self.vram_total), self.total);
            if self.gtt_total != 0 && !caches_outside_gtt {
                terms.gtt = self
                    .gtt_total
                    .saturating_sub(self.gtt_used)
                    .saturating_sub(reserve)
                    .saturating_sub(if state_in_gtt { self.outstanding } else { 0 });
            }
        }
        terms
    }

    /// RAM that pinned and GPU memory may still take (`PinnableBytes`):
    /// [`Self::ceiling_terms`] without a reserve. Without a cgroup limit,
    /// available less CMA pages (free, and holding page cache) less
    /// outstanding state. Under one, also
    /// within the cgroup limit and GTT headroom; outstanding state comes off
    /// the cgroup room only while GTT may be charged to it.
    pub fn pinnable_bytes(&self) -> u64 {
        self.ceiling_terms(0).smallest()
    }

    /// The automatic snapshot budget: half of [`Self::pinnable_bytes`], or
    /// [`Self::snapshot_ceiling_bytes`] when `--cache-ram-reserve-bytes` set
    /// the reserve (`SnapshotBudgetBytes`).
    pub fn snapshot_budget_bytes(&self) -> u64 {
        if gufo_mem::host_reserve_configured() {
            return self.snapshot_ceiling_bytes();
        }
        self.pinnable_bytes() / 2
    }

    /// The most an explicit cache limit may pin: the smallest of
    /// [`Self::ceiling_terms`] with the host reserve
    /// ([`gufo_mem::host_reserve_bytes`]) (`SnapshotCeilingBytes`). Without
    /// a cgroup limit, available less the larger of CMA pages (free, and
    /// holding page cache) and the reserve, less outstanding state. The reserve and free CMA pages
    /// overlap: the OS and other processes keep their headroom in pages pins
    /// cannot use, so it is not subtracted twice (#1198). Pins still never
    /// count CMA pages. Under a cgroup limit, session state is budgeted
    /// where it is charged: against the cgroup only when the kernel charges
    /// GTT there, and always against GTT headroom (Gufo #2030).
    pub fn snapshot_ceiling_bytes(&self) -> u64 {
        self.ceiling_terms(gufo_mem::host_reserve_bytes()).smallest()
    }

    /// How far the host's available memory is below its reserve
    /// (`HostReserveShortfallBytes`): max(`CmaFree`,
    /// [`gufo_mem::host_reserve_bytes`]) minus `MemAvailable`, or 0. Memory
    /// actually in use, not state promised to sessions: a page the RAM
    /// cache borrowed from that promise and gives back raises the promise
    /// as much as `MemAvailable`, so only real memory measures what a
    /// release achieves. Gufo's own growth stops well above it, so a
    /// shortfall means memory another process took (Gufo #932). The cgroup
    /// limit is not used: state pages are not charged to it.
    pub fn reserve_shortfall_bytes(&self) -> u64 {
        self.cma_free.max(gufo_mem::host_reserve_bytes()).saturating_sub(self.available)
    }

    /// The terms as space-separated key=value pairs, with the sample figures
    /// they derive from and without the ceiling, which is their minimum
    /// (`DescribeHostCeilingTerms`).
    pub fn describe_ceiling_terms(&self) -> String {
        let reserve = gufo_mem::host_reserve_bytes();
        let terms = self.ceiling_terms(reserve);
        let mut text =
            format!("host_available_bytes={} cma_free_bytes={}", self.available, self.cma_free);
        if self.cma_area != 0 {
            text += &format!(
                " cma_area_bytes={} cma_page_cache_bytes={}",
                self.cma_area,
                self.cma_page_cache_bytes()
            );
        }
        if self.cgroup_available != u64::MAX {
            text += &format!(
                " cgroup_available_bytes={} cgroup_limit_bytes={} cgroup_charged_bytes={} \
                 cgroup_reclaimable_bytes={} meminfo_total_bytes={} meminfo_cgroup_view={}",
                self.cgroup_available,
                self.cgroup_limit,
                self.cgroup_charged,
                self.cgroup_reclaimable,
                self.total,
                if self.meminfo_is_cgroup_view { "yes" } else { "no" }
            );
            if self.gtt_total != 0 {
                text += &format!(
                    " gtt_total_bytes={} gtt_used_bytes={} vram_total_bytes={}",
                    self.gtt_total, self.gtt_used, self.vram_total
                );
            }
            text += match self.gtt_charged {
                None => " gtt_charged=unknown",
                Some(true) => " gtt_charged=yes",
                Some(false) => " gtt_charged=no",
            };
        }
        text +=
            &format!(" outstanding_state_bytes={} host_reserve_bytes={reserve}", self.outstanding);
        for (name, value) in [
            ("host_term_bytes", terms.host),
            ("cgroup_term_bytes", terms.cgroup),
            ("gtt_term_bytes", terms.gtt),
        ] {
            if value != u64::MAX {
                text += &format!(" {name}={value}");
            }
        }
        text
    }

    /// The sample and the ceiling it implies, as space-separated key=value
    /// pairs for refusal logs (`DescribeHostMemory`).
    pub fn describe(&self) -> String {
        format!(
            "{} host_ceiling_bytes={}",
            self.describe_ceiling_terms(),
            self.snapshot_ceiling_bytes()
        )
    }
}

/// `MemAvailable`, `MemTotal`, `CmaFree`, `CmaTotal` and the file pages
/// from `/proc/meminfo` text (`MeminfoSample`); `None` without
/// `MemAvailable`. The other fields keep their defaults.
pub fn meminfo_sample(meminfo: &str) -> Option<HostMemorySample> {
    let cma_free = meminfo_kib(meminfo, "CmaFree:").unwrap_or(0);
    let cma_total = meminfo_kib(meminfo, "CmaTotal:").unwrap_or(0);
    Some(HostMemorySample {
        available: kib_to_bytes(meminfo_kib(meminfo, "MemAvailable:")?),
        cma_free: kib_to_bytes(cma_free),
        cma_area: kib_to_bytes(cma_total.max(cma_free)),
        file: kib_to_bytes(meminfo_file_kib(meminfo)),
        total: kib_to_bytes(meminfo_kib(meminfo, "MemTotal:").unwrap_or(0)),
        ..HostMemorySample::default()
    })
}

/// The most free CMA pages this process has seen, in bytes, after
/// observing `cma_free`: at least the size of a CMA area that `CmaTotal`
/// does not count, as KHO scratch.
fn observe_cma_free(cma_free: u64) -> u64 {
    static LARGEST: AtomicU64 = AtomicU64::new(0);
    LARGEST.fetch_max(cma_free, Ordering::Relaxed).max(cma_free)
}

/// Whether `/proc/self/mountinfo` text mounts LXCFS over `/proc/meminfo`
/// (`ProcMeminfoIsLxcfs`). A host whose `memory.max` equals `MemTotal`
/// (systemd's `MemoryMax=100%`) has the kernel's own meminfo and is not a
/// cgroup view.
pub fn proc_meminfo_is_lxcfs(mountinfo: &str) -> bool {
    mountinfo.lines().any(|line| {
        // "<id> <parent> <dev> <root> <mount point> <options> [tags] - <type>
        // <source> <super options>"
        let Some((mount, kind)) = line.split_once(" - ") else {
            return false;
        };
        let mut mount = mount.split_whitespace();
        if mount.nth(4) != Some("/proc/meminfo") {
            return false;
        }
        let mut kind = kind.split_whitespace();
        let (Some(kind), Some(source)) = (kind.next(), kind.next()) else {
            return false;
        };
        kind == "fuse.lxcfs" || (kind.starts_with("fuse") && source == "lxcfs")
    })
}

/// `/proc/meminfo` alone, without the cgroup walk of [`sample_host_memory`]:
/// enough for [`HostMemorySample::reserve_shortfall_bytes`], which ignores
/// cgroup limits, on paths that sample per request.
pub fn sample_host_meminfo() -> HostMemorySample {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    meminfo_sample(&meminfo).unwrap_or_else(|| HostMemorySample {
        available: meminfo_kib(&meminfo, "MemFree:").map_or(0, kib_to_bytes),
        ..HostMemorySample::default()
    })
}

/// This host's sample now (`SampleHostMemory`): `/proc/meminfo`, the
/// cgroup v2 limits of `/proc/self/cgroup`, and the state promised to
/// sessions but not committed yet; under a cgroup limit also amdgpu GTT and
/// whether GTT is charged to the cgroup.
pub fn sample_host_memory() -> HostMemorySample {
    let mut sample = sample_host_meminfo();
    // KHO scratch is CMA that `CmaTotal` leaves out; the most of it seen
    // free bounds its size from below (Gufo #2096).
    sample.cma_area = sample.cma_area.max(observe_cma_free(sample.cma_free));
    let membership = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let cgroup = read_cgroup_memory(Path::new("/sys/fs/cgroup"), &membership);
    sample.cgroup_available = cgroup.available;
    sample.cgroup_limit = cgroup.limit;
    sample.cgroup_charged = cgroup.charged;
    sample.cgroup_reclaimable = cgroup.reclaimable;
    sample.outstanding = gufo_mem::StateLedger::process().outstanding_bytes() as u64;
    // Without a cgroup limit nothing below reads GTT: the host figures
    // decide.
    if cgroup.limits.is_empty() {
        return sample;
    }
    // LXCFS reports the container's memory.max as MemTotal, to the KiB. A
    // limit can also equal the host's MemTotal (MemoryMax=100%), so the
    // mount must be LXCFS's too.
    if sample.total != 0 && cgroup.limits.iter().any(|&limit| sample.total / 1024 == limit / 1024) {
        let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
        sample.meminfo_is_cgroup_view = proc_meminfo_is_lxcfs(&mountinfo);
    }
    if let Some(gtt) = read_gtt_figures() {
        sample.gtt_total = gtt.total;
        sample.gtt_used = gtt.used;
        sample.vram_total = gtt.vram_total;
        sample.gtt_charged = observe_gtt_charge(gtt.used, cgroup.other);
    }
    sample
}

/// The process's cgroup v2 memory figures, in bytes (`CgroupMemory`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CgroupMemory {
    /// Room under the tightest limit: [`cgroup_available_bytes`] without a
    /// host bound; `u64::MAX` without a limit.
    pub available: u64,
    /// `memory.max` of the level that leaves the least room.
    pub limit: u64,
    /// `memory.current` of that level.
    pub charged: u64,
    /// Inactive file pages of that level, less dirty and writeback pages,
    /// counted as free.
    pub reclaimable: u64,
    /// The process's own cgroup `memory.current` less its anonymous and
    /// file pages, read only under a limit: what GPU memory would raise if
    /// the kernel charged it here. Pinned host memory stays out of it: Gufo
    /// pins anonymous pages, and `hipHostMalloc` memory is shared memory,
    /// which `memory.stat` counts as file pages. `None` when unreadable or
    /// unlimited.
    pub other: Option<u64>,
    /// Every `memory.max` on the path, the process's own cgroup first.
    pub limits: Vec<u64>,
}

impl Default for CgroupMemory {
    fn default() -> Self {
        Self {
            available: u64::MAX,
            limit: u64::MAX,
            charged: 0,
            reclaimable: 0,
            other: None,
            limits: Vec::new(),
        }
    }
}

/// The `memory.stat` keys the budget reads.
#[derive(Default)]
struct CgroupStat {
    inactive_file: Option<u64>,
    file: Option<u64>,
    anon: Option<u64>,
    unreclaimable: u64,
}

/// `memory.stat` of the cgroup at `path`; `None` when the file is missing
/// or malformed.
fn read_cgroup_stat(path: &Path) -> Option<CgroupStat> {
    let text = std::fs::read_to_string(path.join("memory.stat")).ok()?;
    let mut words = text.split_whitespace();
    let mut stat = CgroupStat::default();
    while let Some(key) = words.next() {
        let value = words.next()?.parse::<u64>().ok()?;
        match key {
            "inactive_file" => stat.inactive_file = Some(value),
            "file" => stat.file = Some(value),
            "anon" => stat.anon = Some(value),
            "file_dirty" | "file_writeback" => {
                stat.unreclaimable = stat.unreclaimable.saturating_add(value);
            }
            _ => {}
        }
    }
    Some(stat)
}

/// [`CgroupMemory`] for the process's cgroup named in `membership` (the
/// `/proc/self/cgroup` text) under `root`, walking every limited ancestor
/// (`ReadCgroupMemory`). A child cgroup may say "max" beneath a limited
/// ancestor. `memory.current` includes page cache the kernel reclaims under
/// pressure: inactive file pages count as free, the active ones may still be
/// in use, and dirty and writeback pages cannot be dropped until written, so
/// both stay charged. A malformed `memory.stat` is ignored.
pub fn read_cgroup_memory(root: &Path, membership: &str) -> CgroupMemory {
    let mut memory = CgroupMemory::default();
    // A rooted remainder or a parent step would leave `root` (Gufo #1489):
    // such a line supplies no limit.
    let Some(relative) = membership
        .lines()
        .filter_map(|l| l.strip_prefix("0::/"))
        .find(|r| !Path::new(r).has_root() && !r.split('/').any(|part| part == ".."))
    else {
        return memory;
    };
    let mut path = root.join(relative);
    // The process's own level, when its `memory.current` reads.
    let mut own: Option<(PathBuf, u64)> = None;
    let mut first = true;
    loop {
        let read =
            |name: &str| std::fs::read_to_string(path.join(name)).ok()?.trim().parse::<u64>().ok();
        let used = read("memory.current");
        if first && let Some(used) = used {
            own = Some((path.clone(), used));
        }
        first = false;
        if let (Some(limit), Some(used)) = (read("memory.max"), used) {
            memory.limits.push(limit);
            let reclaimable = read_cgroup_stat(&path)
                .and_then(|stat| Some(stat.inactive_file?.saturating_sub(stat.unreclaimable)))
                .map_or(0, |reclaimable| reclaimable.min(used));
            let room = limit.saturating_sub(used - reclaimable);
            if room < memory.available {
                memory.available = room;
                memory.limit = limit;
                memory.charged = used;
                memory.reclaimable = reclaimable;
            }
        }
        if path == root || !path.pop() {
            break;
        }
    }
    // Only a limited path needs to know where GPU memory is charged.
    if !memory.limits.is_empty()
        && let Some((path, used)) = own
        && let Some(CgroupStat { file: Some(file), anon: Some(anon), .. }) = read_cgroup_stat(&path)
    {
        let paged = used.min(used.min(file) + used.min(anon));
        memory.other = Some(used - paged);
    }
    memory
}

/// `host_available` bounded by every cgroup v2 memory limit from the
/// process's cgroup (named in `membership`, the `/proc/self/cgroup` text) up
/// to `root` (upstream `CgroupAvailableBytes`): see [`read_cgroup_memory`].
pub fn cgroup_available_bytes(root: &Path, membership: &str, host_available: u64) -> u64 {
    host_available.min(read_cgroup_memory(root, membership).available)
}

/// The GTT of one amdgpu DRM client, from `/proc/<pid>/fdinfo` text
/// (`DrmClientGtt`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrmClientGtt {
    /// `drm-pdev` and `drm-client-id`: descriptors duplicated from one DRM
    /// file share them and are counted once. Empty when the file names no
    /// client.
    pub client: String,
    /// `drm-total-gtt`, in bytes.
    pub bytes: u64,
}

/// The GTT the amdgpu DRM file of `/proc/<pid>/fdinfo` text holds
/// (`DrmFdinfoGtt`); `None` for other files and drivers.
pub fn drm_fdinfo_gtt(fdinfo: &str) -> Option<DrmClientGtt> {
    let mut amdgpu = false;
    let mut gtt = None;
    let (mut pdev, mut client_id) = ("", "");
    for line in fdinfo.lines() {
        let mut fields = line.split_whitespace();
        let (Some(key), Some(value)) = (fields.next(), fields.next()) else {
            continue;
        };
        match key {
            "drm-driver:" => amdgpu = value == "amdgpu",
            "drm-pdev:" => pdev = value,
            "drm-client-id:" => client_id = value,
            "drm-total-gtt:" => {
                let Ok(amount) = value.parse::<u64>() else {
                    continue;
                };
                let shift = match fields.next() {
                    Some("KiB") => 10,
                    Some("MiB") => 20,
                    _ => 0,
                };
                gtt = Some(if amount > u64::MAX >> shift { u64::MAX } else { amount << shift });
            }
            _ => {}
        }
    }
    if !amdgpu {
        return None;
    }
    let client = if client_id.is_empty() { String::new() } else { format!("{pdev}/{client_id}") };
    Some(DrmClientGtt { client, bytes: gtt? })
}

/// The process's GTT and its cgroup's other memory at one moment
/// (`GttChargeReading`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GttChargeReading {
    /// GTT held by this process's DRM clients ([`drm_fdinfo_gtt`]), each
    /// counted once.
    pub process_gtt: u64,
    /// [`CgroupMemory::other`].
    pub cgroup_other: u64,
}

/// Process GTT growth from which [`gtt_charged_to_cgroup`] decides.
pub const GTT_CHARGE_PROBE_BYTES: u64 = 2 << 30;

/// Whether the kernel charges this process's GTT to its memory cgroup,
/// judged from the growth between two readings (`GttChargedToCgroup`):
/// charged when the cgroup's other memory grew by at least half the
/// process's GTT growth. Kernels without memcg accounting for GPU memory
/// leave `memory.current` flat while GTT grows (kernel 7.3.7: 10 GiB
/// `hipMalloc` under a 6 GiB `memory.max`). `None` until the process's GTT
/// grew by [`GTT_CHARGE_PROBE_BYTES`].
pub fn gtt_charged_to_cgroup(baseline: &GttChargeReading, now: &GttChargeReading) -> Option<bool> {
    let grown = now.process_gtt.checked_sub(baseline.process_gtt)?;
    if grown < GTT_CHARGE_PROBE_BYTES {
        return None;
    }
    let charged = now.cgroup_other.saturating_sub(baseline.cgroup_other);
    Some(charged >= grown / 2)
}

/// One device's GTT pool and VRAM.
struct GttFigures {
    total: u64,
    used: u64,
    vram_total: u64,
}

fn read_number(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The DRM device with the largest GTT pool: the integrated GPU on the APUs
/// Gufo targets, also beside a discrete card. Found once; the figures are
/// read on every call.
fn read_gtt_figures() -> Option<GttFigures> {
    static DEVICE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let device = DEVICE.get_or_init(|| {
        let mut cards: Vec<PathBuf> = std::fs::read_dir("/sys/class/drm")
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with("card") && !name.contains('-')
            })
            .map(|entry| entry.path().join("device"))
            .collect();
        cards.sort();
        let mut largest = None;
        let mut largest_total = 0;
        for card in cards {
            let total = read_number(&card.join("mem_info_gtt_total")).unwrap_or(0);
            if total > largest_total {
                largest_total = total;
                largest = Some(card);
            }
        }
        largest
    });
    let device = device.as_ref()?;
    let total = read_number(&device.join("mem_info_gtt_total"))?;
    let used = read_number(&device.join("mem_info_gtt_used"))?;
    if total == 0 {
        return None;
    }
    let vram_total = read_number(&device.join("mem_info_vram_total")).unwrap_or(0);
    Some(GttFigures { total, used, vram_total })
}

/// GTT held by this process's amdgpu DRM clients, KFD allocations included.
/// Duplicated descriptors share a client and count once, as the DRM usage
/// stats contract asks.
fn read_process_gtt_bytes() -> u64 {
    let mut total = 0u64;
    let mut clients: Vec<String> = Vec::new();
    for entry in std::fs::read_dir("/proc/self/fdinfo").into_iter().flatten().flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let Some(gtt) = drm_fdinfo_gtt(&text) else {
            continue;
        };
        if !gtt.client.is_empty() {
            if clients.contains(&gtt.client) {
                continue;
            }
            clients.push(gtt.client);
        }
        total = total.saturating_add(gtt.bytes);
    }
    total
}

/// Whether this kernel charges the process's GTT to its memory cgroup, from
/// the growth since the first reading (`GttChargeProbe`). Readings are taken
/// only when GTT use moved since the last one, so a settled server reads no
/// fdinfo, and the answer is kept once known.
#[derive(Default)]
struct GttChargeProbe {
    last_gtt_used: Option<u64>,
    baseline: Option<GttChargeReading>,
    decided: Option<bool>,
}

impl GttChargeProbe {
    /// GTT use that moves less than this since the last reading reads
    /// nothing.
    const STEP_BYTES: u64 = 256 << 20;

    fn observe(&mut self, gtt_used: u64, other: Option<u64>) -> Option<bool> {
        let Some(other) = other.filter(|_| self.decided.is_none()) else {
            return self.decided;
        };
        if self.last_gtt_used.is_some_and(|last| last.abs_diff(gtt_used) < Self::STEP_BYTES) {
            return self.decided;
        }
        self.last_gtt_used = Some(gtt_used);
        let now = GttChargeReading { process_gtt: read_process_gtt_bytes(), cgroup_other: other };
        // A lower point is the better baseline: GTT freed since says
        // nothing.
        match &self.baseline {
            Some(baseline) if now.process_gtt >= baseline.process_gtt => {
                self.decided = gtt_charged_to_cgroup(baseline, &now);
            }
            _ => self.baseline = Some(now),
        }
        self.decided
    }
}

/// The process's [`GttChargeProbe`].
fn observe_gtt_charge(gtt_used: u64, other: Option<u64>) -> Option<bool> {
    static PROBE: Mutex<GttChargeProbe> =
        Mutex::new(GttChargeProbe { last_gtt_used: None, baseline: None, decided: None });
    PROBE.lock().unwrap_or_else(PoisonError::into_inner).observe(gtt_used, other)
}

/// Host memory for snapshots: half of what pins may still take on the host
/// and in every enclosing cgroup (`HostSnapshotBudgetBytes`). Retained
/// snapshots and disk staging draw on it; nothing is reserved.
pub fn host_snapshot_budget_bytes() -> usize {
    usize::try_from(sample_host_memory().snapshot_budget_bytes()).unwrap_or(usize::MAX)
}

/// Default RAM an explicit retained-snapshot limit leaves to the OS and
/// other processes; `--cache-ram-reserve-bytes` replaces it
/// ([`gufo_mem::host_reserve_bytes`]).
pub const HOST_SNAPSHOT_HEADROOM_BYTES: u64 = 4 << 30;

/// The sample the last [`host_snapshot_ceiling_bytes`] measured.
static LAST_CEILING_SAMPLE: Mutex<Option<HostMemorySample>> = Mutex::new(None);

/// The most an explicit `--cache-ram-bytes` may claim on this host
/// (`HostSnapshotCeilingBytes`): [`HostMemorySample::snapshot_ceiling_bytes`]
/// of a fresh sample, which [`last_snapshot_ceiling_sample`] keeps.
pub fn host_snapshot_ceiling_bytes() -> usize {
    let sample = sample_host_memory();
    *LAST_CEILING_SAMPLE.lock().unwrap_or_else(PoisonError::into_inner) = Some(sample);
    usize::try_from(sample.snapshot_ceiling_bytes()).unwrap_or(usize::MAX)
}

/// The sample the last [`host_snapshot_ceiling_bytes`] call in this process
/// measured, so a log can itemize the ceiling a runner claimed
/// (`LastSnapshotCeilingSample`); `None` before the first call.
pub fn last_snapshot_ceiling_sample() -> Option<HostMemorySample> {
    *LAST_CEILING_SAMPLE.lock().unwrap_or_else(PoisonError::into_inner)
}
