//! `--cache-ram-reserve-bytes` replaces the 4 GiB reserve, and the automatic
//! budget becomes everything above it instead of half
//! (`TestConfiguredHostReserve`). The reserve is process-wide, so this test
//! has a binary of its own: cargo test -p gufo-core --test host_reserve

use gufo_core::text::HostMemorySample;

#[test]
fn configured_host_reserve() {
    const GIB: u64 = 1 << 30;
    let host = HostMemorySample { available: 100 * GIB, ..HostMemorySample::default() };
    let default_floor = gufo_mem::host_free_floor_bytes();
    assert!(
        !gufo_mem::host_reserve_configured() && gufo_mem::host_reserve_bytes() == 4 * GIB,
        "the reserve defaults to 4 GiB"
    );
    assert_eq!(
        host.snapshot_budget_bytes(),
        50 * GIB,
        "without a reserve the automatic budget is half"
    );

    gufo_mem::set_host_reserve_bytes(Some(16 * GIB));
    assert!(
        gufo_mem::host_reserve_configured() && gufo_mem::host_reserve_bytes() == 16 * GIB,
        "the configured reserve applies"
    );
    assert!(
        host.snapshot_ceiling_bytes() == 84 * GIB && host.snapshot_budget_bytes() == 84 * GIB,
        "a configured reserve leaves the rest to the cache"
    );
    assert_eq!(
        HostMemorySample { available: 10 * GIB, ..HostMemorySample::default() }
            .reserve_shortfall_bytes(),
        6 * GIB,
        "pressure is measured against the configured reserve"
    );
    assert_eq!(
        gufo_mem::host_free_floor_bytes(),
        default_floor + 12 * GIB,
        "a larger reserve raises the growth floor"
    );

    gufo_mem::set_host_reserve_bytes(Some(GIB));
    assert_eq!(
        host.snapshot_budget_bytes(),
        99 * GIB,
        "a small reserve gives the cache nearly all available RAM"
    );
    assert_eq!(
        gufo_mem::host_free_floor_bytes(),
        default_floor,
        "a smaller reserve keeps the free-page floor"
    );

    gufo_mem::set_host_reserve_bytes(None);
    assert!(
        !gufo_mem::host_reserve_configured() && host.snapshot_budget_bytes() == 50 * GIB,
        "clearing the reserve restores the default"
    );
}
