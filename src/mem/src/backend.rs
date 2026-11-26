//! The device primitives demand-mapped state needs: Gufo's HIP calls in
//! `src/core/hip/state_page_pool.cpp` and `state_region.cpp`, behind a trait
//! so the policy ([`crate::PagePool`], [`crate::Region`]) stays safe and
//! runs on the host with a fake. gufo-hip implements it.

/// Physical pages, reserved device address ranges and the mappings between
/// them, plus the whole allocations regions fall back to.
///
/// A range owns the pages mapped into it: [`StateBackend::map`] takes a page
/// and [`StateBackend::unmap`] gives it back, so a page is never released
/// while mapped. An address that lost its mapping is dirty until the device
/// has been idle ([`crate::RemapBarrier`]); a backend whose
/// [`StateBackend::remapping`] is false refuses to map a dirty address again
/// and never frees an address range, so no address ever reaches a second
/// page.
pub trait StateBackend: Send + Sync + 'static {
    /// One physical page of [`crate::PAGE_BYTES`]; dropping it releases it to
    /// the driver.
    type Page: Send;
    /// A reserved range of device addresses in whole pages. Dropping it
    /// unmaps what is still mapped and gives the addresses back, or keeps
    /// them reserved when remapping is off.
    type Range: Send + Sync;
    /// A region's whole allocation where state is not demand-mapped.
    type Whole: Send + Sync;
    /// What a whole allocation belongs to (gufo-hip: the model's stream).
    type Home: ?Sized;

    /// Whether an address that lost its mapping may be mapped again after
    /// the remap barrier: trimming, page replacement and address reuse.
    /// False until the kernel-read probes of the barrier pass on the host.
    fn remapping(&self) -> bool;

    /// A new page, or `None` when the driver has no memory left.
    fn create_page(&self) -> Option<Self::Page>;

    /// The driver's id of `page`, the same for every handle of one page: how
    /// the pool finds the lender a page returns to
    /// ([`crate::PagePool::set_home`]). `None` (the default) for a backend
    /// whose pages are never lent.
    fn page_key(&self, page: &Self::Page) -> Option<usize> {
        let _ = page;
        None
    }

    /// Reserves `pages` pages of addresses, aligned to a page.
    fn reserve(&self, pages: usize) -> Option<Self::Range>;

    /// The device address of the range's first byte.
    fn address(&self, range: &Self::Range) -> usize;

    /// Maps `page` at page `index` of `range`; on failure the page comes
    /// back. Refused for a mapped index, and for a dirty one unless
    /// remapping is on.
    fn map(&self, range: &Self::Range, index: usize, page: Self::Page) -> Result<(), Self::Page>;

    /// Lets the device read and write pages `[first, first + count)`, all
    /// mapped (`hipMemSetAccess`, one call per run).
    fn set_access(&self, range: &Self::Range, first: usize, count: usize) -> bool;

    /// Unmaps pages `[first, first + count)`, all mapped, in one call and
    /// returns their pages; nothing when any of them is not mapped. Waits
    /// for the device's work in flight: call it only where nothing reads or
    /// writes these pages.
    fn unmap(&self, range: &Self::Range, first: usize, count: usize) -> Vec<Self::Page>;

    /// Zeroes `pages` of `range`, all mapped and accessible, and waits for
    /// it, on a stream of the backend's own.
    fn clear(&self, range: &Self::Range, pages: &[usize]) -> bool;

    /// `bytes` of zeroed memory of `home`, the clear finished before it
    /// returns, so any stream may write it at once (Gufo #1311).
    fn allocate_whole(&self, home: &Self::Home, bytes: usize) -> Option<Self::Whole>;

    /// The device address of a whole allocation's first byte.
    fn whole_address(&self, whole: &Self::Whole) -> usize;

    /// Releases a region whose last handle the page pool's thread (a
    /// map-ahead job) or an account's trim held when everything else let it
    /// go. Dropping it unmaps its pages, which waits for the device's work:
    /// a backend whose unmaps must not run beside other work (gufo-hip:
    /// beside a graph capture) defers it. The default drops it here.
    fn release_region(&self, region: crate::Region<Self>)
    where
        Self: Sized,
    {
        drop(region);
    }
}

/// The device side of a lendable range ([`crate::LendingRange`]): reserved
/// addresses whose pages the device and the CPU map at the same address, so
/// RAM-cache payloads in them serve host copies, kernels and transfers
/// through one pointer (Gufo's `state_lendable_range.cpp` and
/// `platform/pages_posix.cpp`). The view itself refuses everything that
/// would let the host touch a page the device may write for a session: a
/// lent page has no host access until it is taken back, and a page with a
/// host access in use is not lent.
pub trait LendBackend: StateBackend {
    /// A reserved range of addresses, the CPU's view of its pages included.
    /// Dropping it keeps the addresses reserved while remapping is off.
    type View: Send + Sync;

    /// Reserves `pages` pages of device addresses that the CPU may map too:
    /// `None` when the runtime did not reserve the same range for the CPU,
    /// where a fixed CPU mapping could replace something else.
    fn reserve_view(&self, pages: usize) -> Option<Self::View>;

    /// The address of the view's first byte, for the device and the CPU.
    fn view_address(&self, view: &Self::View) -> usize;

    /// Maps `page` at page `index` for the device and for the CPU, and
    /// faults the CPU side in. On failure the index is unusable for good
    /// unless the error says otherwise ([`ViewMapError`]).
    fn map_view(
        &self,
        view: &Self::View,
        index: usize,
        page: Self::Page,
    ) -> Result<(), ViewMapError<Self::Page>>;

    /// A second handle of the page mapped at `index`, for a region; the
    /// index is lent until [`LendBackend::take_back_view`]. `None` when the
    /// index has no page, is lent already, or a host access uses it.
    fn lend_view(&self, view: &Self::View, index: usize) -> Option<Self::Page>;

    /// Takes back the page lent from `index`, which no region maps any
    /// more; `Err` returns a page that is not the one lent there.
    fn take_back_view(
        &self,
        view: &Self::View,
        index: usize,
        page: Self::Page,
    ) -> Result<(), Self::Page>;

    /// Unmaps every page of the view, the CPU side first, and hands the
    /// pages not lent to `done`; lent pages stay with the regions that map
    /// them. Unmapping waits for the device, so a backend may do it later,
    /// on another thread, once no graph capture runs; a view a host access
    /// still uses keeps its pages mapped for good (`done` gets none). Once,
    /// when the range ends.
    fn release_view(&self, view: &Self::View, done: ReleasedPages<Self::Page>);
}

/// Receives the pages a released view gave back ([`LendBackend::release_view`]).
pub type ReleasedPages<P> = Box<dyn FnOnce(Vec<P>) + Send>;

/// Why [`LendBackend::map_view`] did not map a page.
#[derive(Debug)]
pub enum ViewMapError<P> {
    /// Nothing was mapped: the page comes back, and the index may be
    /// mapped later.
    Refused(P),
    /// The index cannot take a page (it had one, or the page is mapped
    /// elsewhere): the page comes back, and the index stays unused.
    Unusable(P),
    /// The page was mapped for the device but not for the CPU: the view
    /// keeps it at the index for good (unmapping beside running work is not
    /// worth a retry), and the index stays unused.
    Retained,
}
