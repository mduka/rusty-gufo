//! The snapshot budget's view of host RAM: `MemAvailable` without the free
//! CMA pages (`TestMeminfoAvailableExcludesFreeCma`, `TestMeminfoByteRange`),
//! a ceiling whose host reserve overlaps the free CMA pages
//! (`TestSnapshotCeilingOverlapsCmaWithReserve`) and cgroup limits that count
//! reclaimable page cache as free (`TestCgroupAvailableCountsReclaimableCache`):
//! cargo test -p gufo-core --test host_memory

#![allow(clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;

use gufo_core::text::{
    HOST_SNAPSHOT_HEADROOM_BYTES, HostMemorySample, cgroup_available_bytes,
    meminfo_available_bytes, meminfo_sample,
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
