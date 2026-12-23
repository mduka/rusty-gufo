//! The snapshot budget's view of host RAM: `MemAvailable` without the free
//! CMA pages (`TestMeminfoAvailableExcludesFreeCma`, `TestMeminfoByteRange`),
//! a ceiling whose host reserve overlaps the free CMA pages
//! (`TestSnapshotCeilingOverlapsCmaWithReserve`), CMA pages holding page cache
//! that count as unavailable (`TestPinnableExcludesCmaPageCache`), cgroup
//! limits that count
//! reclaimable page cache as free (`TestCgroupAvailableCountsReclaimableCache`),
//! session state budgeted where a memory cgroup charges it
//! (`TestSnapshotCeilingBudgetsStateWhereCharged`) and the GTT charge probe's
//! readers (`TestGttChargeDetection`):
//! cargo test -p gufo-core --test host_memory

#![allow(clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;

use gufo_core::text::{
    GttChargeReading, HOST_SNAPSHOT_HEADROOM_BYTES, HostMemorySample, cgroup_available_bytes,
    drm_fdinfo_gtt, gtt_charged_to_cgroup, meminfo_available_bytes, meminfo_sample,
    proc_meminfo_is_lxcfs, read_cgroup_memory, sample_host_memory,
};

#[test]
fn free_cma_pages_are_not_available() {
    const KIB: u64 = 1024;
    // Ubuntu 26.04's KHO scratch reports free CMA pages with CmaTotal 0.
    let meminfo = "MemTotal:       131072000 kB\n\
                   MemAvailable:   100000000 kB\n\
                   CmaTotal:               0 kB\n\
                   CmaFree:         13034628 kB\n";
    assert_eq!(meminfo_available_bytes(meminfo), Some((100_000_000 - 13_034_628) * KIB));
    assert_eq!(
        meminfo_available_bytes("MemAvailable:   8000000 kB\n"),
        Some(8_000_000 * KIB),
        "MemAvailable is used unchanged without a CmaFree line"
    );
    assert_eq!(
        meminfo_available_bytes("CmaFree:  9000 kB\nMemAvailable:  4000 kB\n"),
        Some(0),
        "free CMA beyond MemAvailable saturates at zero"
    );
    assert_eq!(
        meminfo_available_bytes("MemTotal:  4000 kB\nCmaFree:  10 kB\n"),
        None,
        "missing MemAvailable keeps the caller's fallback"
    );
}

/// KiB counts whose bytes leave the u64 range saturate, and the difference
/// is taken in KiB first (`TestMeminfoByteRange`).
#[test]
fn meminfo_byte_counts_saturate() {
    const FIRST_OVERFLOW: u64 = 1 << 54;
    let meminfo = |available: u64, cma_free: u64| {
        format!("MemAvailable: {available} kB\nCmaFree: {cma_free} kB\n")
    };

    let boundary = meminfo(FIRST_OVERFLOW, FIRST_OVERFLOW - 1);
    let sample = meminfo_sample(&boundary).unwrap();
    assert!(
        sample.available == u64::MAX && sample.cma_free == u64::MAX - 1023,
        "only the unrepresentable byte count saturates"
    );
    assert_eq!(
        meminfo_available_bytes(&boundary),
        Some(1024),
        "preserve a KiB of usable memory across the byte limit"
    );

    let above = meminfo(FIRST_OVERFLOW + 1, FIRST_OVERFLOW);
    let large = meminfo_sample(&above).unwrap();
    assert!(
        large.available == u64::MAX && large.cma_free == u64::MAX,
        "both oversized sample fields saturate"
    );
    assert_eq!(
        meminfo_available_bytes(&above),
        Some(1024),
        "subtract free CMA before converting the difference to bytes"
    );
    assert_eq!(
        meminfo_available_bytes(&meminfo(FIRST_OVERFLOW, 0)),
        Some(u64::MAX),
        "an unrepresentable difference saturates"
    );
    assert_eq!(
        meminfo_available_bytes(&meminfo(FIRST_OVERFLOW - 1, FIRST_OVERFLOW)),
        Some(0),
        "free CMA above available memory leaves zero usable bytes"
    );
}

/// The host reserve and free CMA pages overlap (#1198): the OS keeps its
/// reserve in pages pins cannot take, so the ceiling subtracts the larger of
/// the two, never their sum, and still never counts CMA pages as pinnable
/// (`TestSnapshotCeilingOverlapsCmaWithReserve`).
#[test]
fn snapshot_ceiling_overlaps_cma_with_reserve() {
    const GIB: u64 = 1 << 30;
    const RESERVE: u64 = HOST_SNAPSHOT_HEADROOM_BYTES;
    // A cold boot on Ubuntu 26.04: 8.74 GiB of KHO scratch reported as CmaFree.
    let parsed = meminfo_sample(
        "MemTotal:       131072000 kB\n\
         MemAvailable:    9437184 kB\n\
         CmaTotal:               0 kB\n\
         CmaFree:         9164288 kB\n",
    )
    .unwrap();
    assert!(
        parsed.available == 9_437_184 * 1024 && parsed.cma_free == 9_164_288 * 1024,
        "MemAvailable and CmaFree parse in bytes"
    );
    assert!(
        parsed.cgroup_available == u64::MAX && parsed.outstanding == 0,
        "parsed meminfo has no cgroup limit or outstanding state"
    );
    assert!(
        meminfo_sample("MemTotal: 4000 kB\nCmaFree: 10 kB\n").is_none(),
        "missing MemAvailable keeps the caller's fallback"
    );
    assert_eq!(
        meminfo_sample("MemAvailable: 8 kB\n").unwrap().cma_free,
        0,
        "no CmaFree line means no free CMA pages"
    );

    // 40 GiB available, 8 GiB of it free CMA: pins may take 32 GiB, the OS
    // keeps the 8 GiB of CMA pages, which covers its 4 GiB reserve.
    let kho =
        HostMemorySample { available: 40 * GIB, cma_free: 8 * GIB, ..HostMemorySample::default() };
    assert_eq!(
        kho.snapshot_ceiling_bytes(),
        32 * GIB,
        "free CMA pages larger than the reserve are subtracted once"
    );
    assert!(
        kho.pinnable_bytes() == 32 * GIB && kho.snapshot_budget_bytes() == 16 * GIB,
        "the automatic budget stays half of the non-CMA pages"
    );
    // Less free CMA than the reserve: the reserve decides.
    let small =
        HostMemorySample { available: 40 * GIB, cma_free: GIB, ..HostMemorySample::default() };
    assert_eq!(
        small.snapshot_ceiling_bytes(),
        40 * GIB - RESERVE,
        "a reserve larger than free CMA is subtracted once"
    );
    // Without CMA the ceiling is available minus the reserve.
    let none = HostMemorySample { available: 40 * GIB, ..HostMemorySample::default() };
    assert_eq!(
        none.snapshot_ceiling_bytes(),
        36 * GIB,
        "no CMA leaves available minus the reserve"
    );
    // CmaFree beyond MemAvailable leaves nothing for pins.
    let over =
        HostMemorySample { available: 4 * GIB, cma_free: 9 * GIB, ..HostMemorySample::default() };
    assert!(
        over.snapshot_ceiling_bytes() == 0 && over.pinnable_bytes() == 0,
        "free CMA beyond MemAvailable saturates at zero"
    );

    // A cgroup limit gives no CMA credit: its own reserve applies in full.
    let mut limited = kho;
    limited.cgroup_available = 20 * GIB;
    assert_eq!(
        limited.snapshot_ceiling_bytes(),
        20 * GIB - RESERVE,
        "a cgroup limit keeps the full reserve below it"
    );
    assert_eq!(limited.pinnable_bytes(), 20 * GIB, "a cgroup limit bounds pinnable memory");
    limited.cgroup_available = 2 * GIB;
    assert_eq!(limited.snapshot_ceiling_bytes(), 0, "a cgroup below the reserve leaves no ceiling");

    // Outstanding state comes off after the reserve.
    let mut promised = kho;
    promised.outstanding = 10 * GIB;
    assert!(
        promised.snapshot_ceiling_bytes() == 22 * GIB && promised.pinnable_bytes() == 22 * GIB,
        "outstanding state is promised away"
    );
    promised.outstanding = 50 * GIB;
    assert!(
        promised.snapshot_ceiling_bytes() == 0 && promised.pinnable_bytes() == 0,
        "outstanding state beyond available saturates at zero"
    );

    // The shortfall below the reserve (Gufo #932): memory in use, not
    // promises.
    assert!(
        none.reserve_shortfall_bytes() == 0 && kho.reserve_shortfall_bytes() == 0,
        "a host above its reserve has no shortfall"
    );
    let mut pressed = HostMemorySample { available: 3 * GIB, ..HostMemorySample::default() };
    assert_eq!(
        pressed.reserve_shortfall_bytes(),
        RESERVE - 3 * GIB,
        "a host below its reserve is short by the difference"
    );
    pressed.cma_free = 2 * GIB;
    assert_eq!(
        pressed.reserve_shortfall_bytes(),
        RESERVE - 3 * GIB,
        "free CMA within the reserve does not deepen it"
    );
    let mut kho_full =
        HostMemorySample { available: 9 * GIB, cma_free: 8 * GIB, ..HostMemorySample::default() };
    assert_eq!(
        kho_full.reserve_shortfall_bytes(),
        0,
        "a full cache on a KHO host leaves its reserve in CMA pages"
    );
    kho_full.available = 7 * GIB;
    assert_eq!(
        kho_full.reserve_shortfall_bytes(),
        GIB,
        "free CMA larger than the reserve is the reserve"
    );
    let owed = HostMemorySample {
        available: 10 * GIB,
        outstanding: 30 * GIB,
        ..HostMemorySample::default()
    };
    assert_eq!(
        owed.reserve_shortfall_bytes(),
        0,
        "state promised to sessions is not memory in use"
    );
    let mut contained = kho;
    contained.cgroup_available = 0;
    assert_eq!(
        contained.reserve_shortfall_bytes(),
        0,
        "a cgroup limit does not make a shortfall: state pages ignore it"
    );

    // The refusal log names each figure and the ceiling.
    let text = kho.describe();
    assert!(
        text.contains(&format!("host_available_bytes={}", 40 * GIB))
            && text.contains(&format!("cma_free_bytes={}", 8 * GIB))
            && text.contains(&format!("host_reserve_bytes={RESERVE}"))
            && text.contains(&format!("host_ceiling_bytes={}", 32 * GIB))
            && !text.contains("cgroup_available_bytes"),
        "the description names available, CMA, reserve and ceiling: {text}"
    );
    assert!(
        limited.describe().contains(&format!("cgroup_available_bytes={}", 2 * GIB)),
        "a cgroup limit is described when present"
    );
}

/// CMA pages that hold page cache are no more pinnable than free ones (Gufo
/// #2096, #2102). The DeepSeek V4.1 Flash report: 8.7 GiB of KHO scratch,
/// `CmaTotal` 0, held 8.2 GiB of page cache at the load, which
/// `MemAvailable` counted, so the streamed expert cache grew into the
/// memory images still needed.
#[test]
fn pinnable_excludes_cma_page_cache() {
    const GIB: u64 = 1 << 30;
    const KIB: u64 = 1024;

    let parsed = meminfo_sample(
        "MemTotal:       131144000 kB\n\
         MemAvailable:   111664788 kB\n\
         Active(file):     2000000 kB\n\
         Inactive(file):   9000000 kB\n\
         CmaTotal:               0 kB\n\
         CmaFree:           515472 kB\n",
    )
    .unwrap();
    assert!(
        parsed.file == 11_000_000 * KIB
            && parsed.cma_free == 515_472 * KIB
            && parsed.cma_area == 515_472 * KIB,
        "file pages parse; KHO scratch's area is at least its free pages"
    );
    assert_eq!(
        parsed.cma_page_cache_bytes(),
        0,
        "text alone cannot tell how much page cache KHO scratch holds"
    );

    // Once this process has seen the scratch drain (`sample_host_memory`),
    // its used pages count as CMA pages too, as far as page cache reaches.
    let mut learned = HostMemorySample { cma_area: 35 * GIB / 4, ..parsed };
    let cma_cache = learned.cma_area - learned.cma_free;
    assert_eq!(learned.cma_page_cache_bytes(), cma_cache, "used CMA pages may all hold page cache");
    assert_eq!(
        learned.pinnable_bytes(),
        learned.available - learned.cma_area,
        "neither free nor cached CMA pages are pinnable"
    );
    assert_eq!(
        learned.snapshot_ceiling_bytes(),
        learned.available - learned.cma_area,
        "CMA pages beyond the reserve keep the reserve"
    );
    learned.file = GIB;
    assert!(
        learned.cma_page_cache_bytes() == GIB
            && learned.pinnable_bytes() == learned.available - learned.cma_free - GIB,
        "CMA pages hold no more page cache than the host has"
    );

    // The failure: the scratch drained to 8.83 GiB free, the GPU took the
    // rest.
    let drained = HostMemorySample {
        available: 8 * GIB,
        cma_free: 8 * GIB,
        cma_area: 9 * GIB,
        file: 4 * GIB,
        ..HostMemorySample::default()
    };
    assert_eq!(
        drained.pinnable_bytes(),
        0,
        "a host whose available memory is all CMA pages has none to pin"
    );

    // Without CMA, or with all of it free, nothing changes.
    let none =
        HostMemorySample { available: 40 * GIB, file: 20 * GIB, ..HostMemorySample::default() };
    assert!(
        none.cma_page_cache_bytes() == 0 && none.pinnable_bytes() == 40 * GIB,
        "no CMA area leaves page cache available"
    );
    let free_area = HostMemorySample {
        available: 40 * GIB,
        cma_free: 8 * GIB,
        cma_area: 8 * GIB,
        file: 20 * GIB,
        ..HostMemorySample::default()
    };
    assert_eq!(free_area.pinnable_bytes(), 32 * GIB, "an all-free CMA area is subtracted once");

    // A registered CMA area is known from CmaTotal without draining.
    assert_eq!(
        meminfo_available_bytes(
            "MemAvailable:   10485760 kB\n\
             Inactive(file):  8388608 kB\n\
             CmaTotal:        4194304 kB\n\
             CmaFree:         1048576 kB\n"
        ),
        Some(6 * GIB),
        "CmaTotal bounds the page cache in CMA pages"
    );
    assert_eq!(
        meminfo_available_bytes(
            "MemAvailable:   10485760 kB\n\
             Active(file):    1048576 kB\n\
             CmaTotal:        4194304 kB\n\
             CmaFree:         1048576 kB\n"
        ),
        Some(8 * GIB),
        "page cache bounds it when there is less"
    );

    // The refusal log names the area and its page cache when known.
    let text = learned.describe();
    assert!(
        text.contains(&format!("cma_area_bytes={}", learned.cma_area))
            && text.contains(&format!("cma_page_cache_bytes={GIB}")),
        "the description names the CMA area: {text}"
    );
    assert!(!none.describe().contains("cma_area_bytes"), "an unknown area is not described");

    let live = sample_host_memory();
    assert!(live.cma_area >= live.cma_free, "a live sample's CMA area covers its free pages");
}

/// A fake cgroup v2 tree under the test's temporary directory.
struct Tree(PathBuf);

impl Tree {
    fn write(&self, dir: &str, name: &str, text: &str) {
        fs::create_dir_all(self.0.join(dir)).unwrap();
        fs::write(self.0.join(dir).join(name), format!("{text}\n")).unwrap();
    }

    fn level(&self, dir: &str, max: &str, current: u64, inactive_file: Option<u64>) {
        self.write(dir, "memory.max", max);
        self.write(dir, "memory.current", &current.to_string());
        let _ = fs::remove_file(self.0.join(dir).join("memory.stat"));
        if let Some(inactive) = inactive_file {
            self.write(
                dir,
                "memory.stat",
                &format!("anon 1\ninactive_file {inactive}\nactive_file 5"),
            );
        }
    }

    fn available(&self, host: u64) -> u64 {
        cgroup_available_bytes(&self.0, "0::/pod/ctr\n", host)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cgroup_limits_count_reclaimable_page_cache() {
    const GIB: u64 = 1 << 30;
    let tree = Tree(std::env::temp_dir().join(format!("gufo_cgroup_test_{}", std::process::id())));
    let _ = fs::remove_dir_all(&tree.0);
    let host = 500 * GIB;
    let limit = (80 * GIB).to_string();
    let stat = |text: &str| tree.write("pod/ctr", "memory.stat", text);

    tree.level("pod/ctr", &limit, 79 * GIB, Some(32 * GIB));
    assert_eq!(tree.available(host), 33 * GIB, "inactive file pages count as available");
    assert_eq!(tree.available(10 * GIB), 10 * GIB, "host MemAvailable still bounds the result");

    tree.level("pod/ctr", &limit, 79 * GIB, None);
    assert_eq!(tree.available(host), GIB, "missing memory.stat keeps memory.current as used");
    tree.level("pod/ctr", &limit, 79 * GIB, Some(32 * GIB));
    stat("anon 1\nactive_file 5\n");
    assert_eq!(tree.available(host), GIB, "memory.stat without inactive_file");
    stat(&format!("inactive_file {}\nfile_dirty lots\n", 32 * GIB));
    assert_eq!(tree.available(host), GIB, "a malformed memory.stat value is ignored");
    stat("inactive_file notanumber\n");
    assert_eq!(tree.available(host), GIB, "a malformed inactive_file value is ignored");
    stat(&format!("inactive_file {}\nfile_dirty {}\nfile_writeback {}\n", 32 * GIB, 3 * GIB, GIB));
    assert_eq!(tree.available(host), 29 * GIB, "dirty and writeback pages stay charged");
    stat(&format!("inactive_file {}\nfile_dirty {}\n", 2 * GIB, 5 * GIB));
    assert_eq!(tree.available(host), GIB, "dirty pages beyond inactive_file reclaim nothing");

    tree.level("pod/ctr", &limit, 10 * GIB, Some(32 * GIB));
    assert_eq!(tree.available(host), 80 * GIB, "inactive file larger than current saturates");

    tree.level("pod/ctr", &limit, 79 * GIB, Some(32 * GIB));
    tree.level("pod", &(40 * GIB).to_string(), 30 * GIB, Some(5 * GIB));
    assert_eq!(tree.available(host), 15 * GIB, "a tighter parent limit wins");
    {
        let member = "0::/pod/ctr\n";
        let memory = read_cgroup_memory(&tree.0, member);
        assert!(
            memory.available == 15 * GIB
                && memory.limit == 40 * GIB
                && memory.charged == 30 * GIB
                && memory.reclaimable == 5 * GIB,
            "the binding level's figures are reported: {memory:?}"
        );
        assert_eq!(
            memory.limits,
            [80 * GIB, 40 * GIB],
            "every limit on the path is listed, own cgroup first"
        );
        assert_eq!(memory.other, None, "without a file line no other memory is known");
        stat(&format!("anon {}\nfile {}\ninactive_file {}\n", 4 * GIB, 20 * GIB, 32 * GIB));
        assert_eq!(
            read_cgroup_memory(&tree.0, member).other,
            Some(55 * GIB),
            "own memory.current less anonymous and file pages is other"
        );
        tree.level("pod/ctr", "max", 9 * GIB, None);
        stat(&format!("anon {}\nfile {}\n", 3 * GIB, GIB));
        let unlimited_own = read_cgroup_memory(&tree.0, member);
        assert!(
            unlimited_own.other == Some(5 * GIB) && unlimited_own.limits == [40 * GIB],
            "an unlimited own cgroup still reports its other memory"
        );
        fs::remove_dir_all(tree.0.join("pod")).unwrap();
        tree.level("pod/ctr", "max", 9 * GIB, None);
        stat(&format!("anon {}\nfile {}\n", 3 * GIB, GIB));
        tree.write("pod", "memory.max", "max");
        tree.write("pod", "memory.current", &(9 * GIB).to_string());
        assert_eq!(
            read_cgroup_memory(&tree.0, member).other,
            None,
            "without a limit on the path, memory.stat is not read"
        );
        tree.level("pod", &(40 * GIB).to_string(), 30 * GIB, Some(5 * GIB));
    }

    tree.level("pod/ctr", "max", 79 * GIB, Some(32 * GIB));
    assert_eq!(tree.available(host), 15 * GIB, "an unlimited level defers to its ancestors");
    fs::remove_dir_all(tree.0.join("pod")).unwrap();
    tree.level("", "max", 79 * GIB, Some(32 * GIB));
    tree.level("pod/ctr", "max", 79 * GIB, Some(32 * GIB));
    assert_eq!(tree.available(host), host, "unlimited cgroups leave host availability unchanged");
    tree.level("", &(16 * GIB).to_string(), 4 * GIB, Some(0));
    assert_eq!(
        cgroup_available_bytes(&tree.0, "0::/\n", host),
        12 * GIB,
        "root membership reads the root's limit"
    );
    assert_eq!(
        cgroup_available_bytes(&tree.0, "0:://\n", host),
        host,
        "a rooted remainder supplies no cgroup limit"
    );
    tree.level("elsewhere", &(8 * GIB).to_string(), GIB, Some(0));
    let outside = format!("0::/{}\n", tree.0.join("elsewhere").display());
    assert_eq!(
        cgroup_available_bytes(&tree.0, &outside, host),
        host,
        "an absolute remainder is not followed out of the root"
    );
}

/// Under a memory cgroup, session state (GTT) is budgeted where the kernel
/// charges it (Gufo #2030, #2066). Readings follow the report: Strix Halo
/// with 188 GiB of RAM and a 172 GiB GTT limit, gufo in an LXC container
/// with `memory.max` = 72 GiB whose `/proc/meminfo` is LXCFS's view of the
/// cgroup.
#[test]
fn snapshot_ceiling_budgets_state_where_charged() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const RESERVE: u64 = HOST_SNAPSHOT_HEADROOM_BYTES;

    // No cgroup limit: GTT figures and the charge answer change nothing.
    let host = HostMemorySample {
        available: 100 * GIB,
        outstanding: 40 * GIB,
        ..HostMemorySample::default()
    };
    let host_ceiling = host.snapshot_ceiling_bytes();
    assert_eq!(
        host_ceiling,
        100 * GIB - RESERVE - 40 * GIB,
        "without a cgroup the ceiling is available less reserve and state"
    );
    let host_gtt = HostMemorySample {
        gtt_total: 172 * GIB,
        gtt_used: 171 * GIB,
        gtt_charged: Some(false),
        meminfo_is_cgroup_view: true,
        ..host
    };
    assert!(
        host_gtt.snapshot_ceiling_bytes() == host_ceiling
            && host_gtt.pinnable_bytes() == host.pinnable_bytes(),
        "without a cgroup limit GTT and the charge answer are ignored"
    );
    let host_terms = host_gtt.ceiling_terms(RESERVE);
    assert!(
        host_terms.cgroup == u64::MAX && host_terms.gtt == u64::MAX,
        "without a cgroup only the host term applies"
    );

    // memory.max = 72 GiB, at admission: 44,854 MiB promised to sessions,
    // the container's cgroup room 63,916 MiB. Until the charge is known the
    // ceiling comes out at the reported 14.6 GiB, trimming a 32 GiB
    // request.
    let lxc = HostMemorySample {
        available: 72817 * MIB,
        outstanding: 44854 * MIB,
        total: 72 * GIB,
        meminfo_is_cgroup_view: true,
        cgroup_limit: 72 * GIB,
        cgroup_available: 63916 * MIB,
        gtt_total: 172 * GIB,
        gtt_used: 60 * GIB,
        ..HostMemorySample::default()
    };
    assert_eq!(
        lxc.snapshot_ceiling_bytes(),
        14966 * MIB,
        "until the charge is measured, state comes off the cgroup room"
    );
    let charged = HostMemorySample { gtt_charged: Some(true), ..lxc };
    assert_eq!(
        charged.snapshot_ceiling_bytes(),
        14966 * MIB,
        "a kernel that charges GTT keeps the subtraction"
    );

    let uncharged = HostMemorySample { gtt_charged: Some(false), ..lxc };
    let terms = uncharged.ceiling_terms(RESERVE);
    assert_eq!(
        terms.host,
        u64::MAX,
        "the container's MemAvailable is the cgroup's, not the host's"
    );
    assert_eq!(
        terms.cgroup,
        63916 * MIB - RESERVE,
        "state not charged to the cgroup leaves its room to the cache"
    );
    assert_eq!(
        terms.gtt,
        172 * GIB - 60 * GIB - RESERVE - 44854 * MIB,
        "state is budgeted against GTT headroom instead"
    );
    assert!(
        uncharged.snapshot_ceiling_bytes() == 63916 * MIB - RESERVE
            && uncharged.snapshot_ceiling_bytes() >= 32 * GIB,
        "the 72 GiB container grants the 32 GiB request"
    );
    assert_eq!(
        uncharged.pinnable_bytes(),
        63916 * MIB,
        "pinnable memory follows the same terms without the reserve"
    );

    // A systemd scope: /proc/meminfo is the host's, so MemAvailable still
    // bounds state there.
    let scope =
        HostMemorySample { meminfo_is_cgroup_view: false, available: 50 * GIB, ..uncharged };
    assert_eq!(
        scope.snapshot_ceiling_bytes(),
        50 * GIB - RESERVE - 44854 * MIB,
        "host MemAvailable less state still bounds a scope"
    );

    // Overcommit: a 172 GiB container sees far more than the host has; the
    // host's other GPU servers hold GTT the container cannot see otherwise.
    let mut roomy = HostMemorySample {
        available: 140 * GIB,
        total: 172 * GIB,
        meminfo_is_cgroup_view: true,
        cgroup_limit: 172 * GIB,
        cgroup_available: 140 * GIB,
        gtt_total: 172 * GIB,
        gtt_used: 160 * GIB,
        gtt_charged: Some(false),
        ..HostMemorySample::default()
    };
    assert_eq!(
        roomy.snapshot_ceiling_bytes(),
        8 * GIB,
        "GTT headroom clamps an overcommitted container"
    );
    roomy.gtt_charged = Some(true);
    assert_eq!(
        roomy.snapshot_ceiling_bytes(),
        8 * GIB,
        "GTT headroom clamps whether or not GTT is charged"
    );
    roomy.gtt_charged = None;
    roomy.outstanding = 6 * GIB;
    assert!(
        roomy.snapshot_ceiling_bytes() == 2 * GIB && roomy.pinnable_bytes() == 6 * GIB,
        "outstanding state comes off GTT headroom"
    );
    roomy.gtt_total = 0;
    assert_eq!(
        roomy.snapshot_ceiling_bytes(),
        140 * GIB - RESERVE - 6 * GIB,
        "without GTT figures the cgroup and host terms decide"
    );

    // A Kubernetes pod (Gufo #2159): memory.max = 93 GiB, /proc/meminfo the
    // host's, 20 GiB of GTT with 15.6 GiB used by session state. A heap that
    // small leaves the caches in pinned and managed host memory, which the
    // GTT figures do not count, so free GTT does not bound them.
    let mut pod = HostMemorySample {
        available: 102 * GIB,
        total: 128 * GIB,
        cgroup_limit: 93 * GIB,
        cgroup_available: 92 * GIB,
        gtt_total: 20 * GIB,
        gtt_used: 15613 * MIB,
        gtt_charged: Some(false),
        ..HostMemorySample::default()
    };
    assert_eq!(
        pod.ceiling_terms(RESERVE).gtt,
        u64::MAX,
        "with the host's /proc/meminfo free GTT does not bound host memory"
    );
    assert!(
        pod.snapshot_ceiling_bytes() == 92 * GIB - RESERVE && pod.pinnable_bytes() == 92 * GIB,
        "the pod's caches get its cgroup room"
    );
    pod.gtt_charged = None;
    pod.outstanding = 4 * GIB;
    assert_eq!(
        pod.snapshot_ceiling_bytes(),
        92 * GIB - RESERVE - 4 * GIB,
        "until the charge is measured, state comes off the cgroup room"
    );
    // GTT that covers host memory (within the background floor) makes the
    // caches device pages, which GTT counts: free GTT bounds them again.
    let mut covered = HostMemorySample { gtt_total: 120 * GIB, gtt_used: 110 * GIB, ..pod };
    assert!(
        covered.ceiling_terms(RESERVE).gtt == 10 * GIB - RESERVE - 4 * GIB
            && covered.snapshot_ceiling_bytes() == 10 * GIB - RESERVE - 4 * GIB,
        "where the heap covers host memory free GTT bounds the caches"
    );
    covered.total = 0;
    assert_eq!(
        covered.ceiling_terms(RESERVE).gtt,
        10 * GIB - RESERVE - 4 * GIB,
        "without MemTotal the GTT term stays"
    );

    // A 96 GiB carve-out holds session state in VRAM: GTT headroom bounds
    // the ceiling but takes no state, and the host term stays.
    let carve = HostMemorySample {
        vram_total: 96 * GIB,
        gtt_total: 64 * GIB,
        gtt_used: 2 * GIB,
        ..uncharged
    };
    let carve_terms = carve.ceiling_terms(RESERVE);
    assert_eq!(
        carve_terms.gtt,
        62 * GIB - RESERVE,
        "state in a carve-out does not come off GTT headroom"
    );
    assert_eq!(
        carve_terms.host,
        72817 * MIB - RESERVE - 44854 * MIB,
        "with state outside GTT the host term still applies"
    );

    // The ceiling reproduces from the description: every term is named.
    let text = uncharged.describe();
    for field in [
        format!("cgroup_limit_bytes={}", 72 * GIB),
        format!("cgroup_available_bytes={}", 63916 * MIB),
        format!("gtt_total_bytes={}", 172 * GIB),
        format!("gtt_used_bytes={}", 60 * GIB),
        "gtt_charged=no".to_owned(),
        "meminfo_cgroup_view=yes".to_owned(),
        format!("outstanding_state_bytes={}", 44854 * MIB),
        format!("cgroup_term_bytes={}", terms.cgroup),
        format!("gtt_term_bytes={}", terms.gtt),
        format!("host_ceiling_bytes={}", 63916 * MIB - RESERVE),
    ] {
        assert!(text.contains(&field), "the description names {field}: {text}");
    }
    assert!(!text.contains("host_term_bytes"), "a term that does not apply is not described");
    assert!(
        lxc.describe().contains("gtt_charged=unknown"),
        "an unmeasured charge is described as unknown"
    );
}

/// The charge is judged from the process's own GTT against its cgroup's
/// memory other than anonymous and file pages, so pinned host memory
/// (pinned anonymous pages, or `hipHostMalloc` shared memory) stays out of
/// it (`TestGttChargeDetection`).
#[test]
fn gtt_charge_detection() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let reading = |process_gtt, cgroup_other| GttChargeReading { process_gtt, cgroup_other };
    let base = reading(0, 5 * MIB);
    assert_eq!(
        gtt_charged_to_cgroup(&base, &reading(GIB, 5 * MIB)),
        None,
        "small GTT growth decides nothing"
    );
    // Kernel 7.3.7, 10 GiB hipMalloc under memory.max = 6 GiB.
    assert_eq!(
        gtt_charged_to_cgroup(&base, &reading(10 * GIB, 50 * MIB)),
        Some(false),
        "a flat cgroup beside growing GTT is not charged"
    );
    assert_eq!(
        gtt_charged_to_cgroup(&base, &reading(10 * GIB, 10 * GIB)),
        Some(true),
        "a cgroup growing with GTT is charged"
    );
    assert_eq!(
        gtt_charged_to_cgroup(&base, &reading(4 * GIB, 2 * GIB + 5 * MIB)),
        Some(true),
        "half the growth counts as charged"
    );
    assert_eq!(
        gtt_charged_to_cgroup(&reading(8 * GIB, 0), &reading(GIB, 0)),
        None,
        "freed GTT decides nothing"
    );

    let amdgpu = drm_fdinfo_gtt(
        "pos:\t0\nflags:\t02100002\n\
         drm-driver:\tamdgpu\n\
         drm-pdev:\t0000:c5:00.0\n\
         drm-client-id:\t2957\n\
         drm-total-gtt:\t4202496 KiB\n\
         drm-total-vram:\t512 KiB\n",
    )
    .unwrap();
    assert_eq!(amdgpu.bytes, 4_202_496 << 10, "amdgpu fdinfo reports its GTT in KiB");
    assert_eq!(
        amdgpu.client, "0000:c5:00.0/2957",
        "a descriptor names its DRM client, so duplicates count once"
    );
    let unnamed = drm_fdinfo_gtt("drm-driver:\tamdgpu\ndrm-total-gtt:\t3 MiB\n").unwrap();
    assert!(
        unnamed.bytes == 3 * MIB && unnamed.client.is_empty(),
        "MiB units scale; a file without a client id has no key"
    );
    assert_eq!(
        drm_fdinfo_gtt("drm-driver:\tamdgpu\ndrm-total-gtt:\t4097\n").unwrap().bytes,
        4097,
        "a figure without a unit is in bytes"
    );
    assert_eq!(
        drm_fdinfo_gtt("drm-driver:\ti915\ndrm-total-gtt:\t3 MiB\n"),
        None,
        "other drivers are not counted"
    );
    assert_eq!(drm_fdinfo_gtt("pos:\t0\nflags:\t02\n"), None, "files that are not DRM have no GTT");

    let proc = "50 45 0:47 / /proc rw,nosuid,nodev,noexec,relatime shared:17 - proc proc rw\n";
    assert!(
        !proc_meminfo_is_lxcfs(proc),
        "a host's /proc/meminfo is the kernel's, whatever its memory.max"
    );
    assert!(
        proc_meminfo_is_lxcfs(&format!(
            "{proc}123 50 0:52 /proc/meminfo /proc/meminfo rw,nosuid,nodev,relatime master:1 - \
             fuse.lxcfs lxcfs rw,user_id=0,group_id=0,allow_other\n"
        )),
        "LXCFS mounted over /proc/meminfo is the cgroup's view"
    );
    assert!(
        proc_meminfo_is_lxcfs("88 50 0:40 /proc/meminfo /proc/meminfo rw - fuse lxcfs rw\n"),
        "a plain fuse mount from lxcfs counts too"
    );
    assert!(
        !proc_meminfo_is_lxcfs("88 50 0:40 /proc/cpuinfo /proc/cpuinfo rw - fuse.lxcfs lxcfs rw\n"),
        "only the meminfo mount matters"
    );
}
