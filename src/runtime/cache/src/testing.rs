//! Deterministic fakes for the cache's tests and its users' tests
//! (`tests/cache/fake_adapter.{hpp,cpp}`), behind the `testing` feature.
//!
//! [`FakeAdapter`] models a target and a draft append component, a recurrent
//! private state (a token hash chain) and optionally a window component kept
//! in a ring. Continued execution detects mismatched checkpoint bytes;
//! validation checks metadata and load completeness, not row contents.
//! [`FakeStream`] is a FIFO whose delayed variant advances only through
//! `advance`, waits, `synchronize` or completion drop; no wall clock.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::adapter::{Adapter, RestoreSource, RestoredRows, SlotGuard};
use crate::completion::{Completion, CompletionSignal, Stream, TransferResult};
use crate::cost::CostEstimate;
use crate::error::{Error, Result};
use crate::identity::Identity;
use crate::memory::{HostMemory, Region};
use crate::types::{
    Capabilities, ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Rows, Token,
    first_chunk_row, window_first_row,
};

pub const TARGET: ComponentId = ComponentId(1);
pub const DRAFT: ComponentId = ComponentId(2);
pub const RECURRENT: ComponentId = ComponentId(3);
pub const WINDOW: ComponentId = ComponentId(4);

const TOKEN: usize = std::mem::size_of::<Token>();
const PRIVATE_BYTES: usize = 32;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

type Job = Box<dyn FnOnce() -> TransferResult + Send>;

struct FakeTransfer {
    run: Mutex<Option<Job>>,
    result: Mutex<Option<TransferResult>>,
    stream: Weak<Mutex<FakeStreamState>>,
}

impl FakeTransfer {
    fn result(&self) -> Option<TransferResult> {
        *lock(&self.result)
    }
}

#[derive(Default)]
struct FakeStreamState {
    jobs: VecDeque<Arc<FakeTransfer>>,
    running: bool,
}

/// Runs the oldest job. A job cannot wait for itself or later work on its
/// stream; that programming error panics instead of deadlocking.
fn advance(state: &Mutex<FakeStreamState>) -> TransferResult {
    let job = {
        let mut state = lock(state);
        assert!(!state.running, "a fake stream job waited on its own stream");
        let Some(job) = state.jobs.pop_front() else {
            return TransferResult::Succeeded;
        };
        state.running = true;
        job
    };
    let run = lock(&job.run).take();
    let result = match run {
        Some(run) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .unwrap_or(TransferResult::Failed),
        None => TransferResult::Failed,
    };
    lock(state).running = false;
    *lock(&job.result) = Some(result);
    result
}

fn wait_for(job: &FakeTransfer) -> TransferResult {
    if let Some(result) = job.result() {
        return result;
    }
    let stream = job.stream.upgrade().expect("a fake transfer outlived its stream without running");
    loop {
        if let Some(result) = job.result() {
            return result;
        }
        let _ = advance(&stream);
    }
}

struct Signal {
    job: Arc<FakeTransfer>,
}

impl CompletionSignal for Signal {
    fn ready(&self) -> bool {
        self.job.result().is_some()
    }

    fn wait(&mut self) -> TransferResult {
        wait_for(&self.job)
    }
}

/// A deterministic FIFO stream; submission runs on the host.
pub struct FakeStream {
    state: Arc<Mutex<FakeStreamState>>,
    delayed: bool,
    fail_submission: bool,
}

impl FakeStream {
    pub fn new() -> Self {
        Self::with_delay(false)
    }

    /// A delayed stream runs jobs only when advanced or waited for.
    pub fn delayed() -> Self {
        Self::with_delay(true)
    }

    fn with_delay(delayed: bool) -> Self {
        Self { state: Arc::default(), delayed, fail_submission: false }
    }

    /// Another handle to the same FIFO (C++ tests pass one stream object
    /// to a slot and keep using it).
    pub fn share(&self) -> Self {
        Self { state: self.state.clone(), delayed: self.delayed, fail_submission: false }
    }

    pub fn boxed() -> Box<dyn Stream> {
        Box::new(Self::new())
    }

    pub fn advance(&self) -> TransferResult {
        advance(&self.state)
    }

    pub fn pending(&self) -> usize {
        lock(&self.state).jobs.len()
    }

    pub fn fail_next_submission(&mut self) {
        self.fail_submission = true;
    }

    pub fn submit(
        &mut self,
        run: impl FnOnce() -> TransferResult + Send + 'static,
    ) -> Result<Completion> {
        self.submit_tracked(Box::new(run), None)
    }

    fn submit_tracked(
        &mut self,
        run: Job,
        transfers: Option<&mut Vec<Arc<FakeTransfer>>>,
    ) -> Result<Completion> {
        if lock(&self.state).running {
            return Err(Error::Logic("submission must run on the host, outside stream jobs"));
        }
        if std::mem::take(&mut self.fail_submission) {
            return Err(Error::Alloc);
        }
        let job = Arc::new(FakeTransfer {
            run: Mutex::new(Some(run)),
            result: Mutex::new(None),
            stream: Arc::downgrade(&self.state),
        });
        if let Some(transfers) = transfers {
            transfers.retain(|old| old.result().is_none());
            transfers.push(job.clone());
        }
        lock(&self.state).jobs.push_back(job.clone());
        if !self.delayed {
            let _ = self.synchronize();
        }
        Ok(Completion::new(Box::new(Signal { job })))
    }
}

impl Default for FakeStream {
    fn default() -> Self {
        Self::new()
    }
}

impl Stream for FakeStream {
    fn synchronize(&mut self) -> TransferResult {
        assert!(!lock(&self.state).running, "a fake stream job synchronized its own stream");
        let mut result = TransferResult::Succeeded;
        while !lock(&self.state).jobs.is_empty() {
            if advance(&self.state) == TransferResult::Failed {
                result = TransferResult::Failed;
            }
        }
        result
    }
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        // A handle dropped by one of its own jobs (a shared handle the job
        // captured) cannot drain the FIFO it is running on.
        if !lock(&self.state).running {
            let _ = self.synchronize();
        }
    }
}

const SEED: u64 = 0xcbf2_9ce4_8422_2325;
const MULTIPLIER: u64 = 0x0000_0100_0000_01b3;
const EMPTY_RING_SLOT: Rows = Rows::MAX;

fn row_hash(tokens: &[Token]) -> u64 {
    tokens.iter().fold(SEED, |hash, &token| (hash ^ u64::from(token)).wrapping_mul(MULTIPLIER))
}

/// Execution depends on both restored private state and preceding row bytes.
fn advance_hash(mut hash: u64, rows: &[Token], first: usize) -> u64 {
    let mut context = row_hash(&rows[..first]);
    for &token in &rows[first..] {
        hash = (hash ^ context ^ u64::from(token)).wrapping_mul(MULTIPLIER);
        context = (context ^ u64::from(token)).wrapping_mul(MULTIPLIER);
    }
    hash
}

fn token_bytes(tokens: &[Token]) -> Vec<u8> {
    tokens.iter().flat_map(|token| token.to_le_bytes()).collect()
}

fn read_tokens(bytes: &[u8]) -> Vec<Token> {
    bytes.as_chunks::<TOKEN>().0.iter().map(|chunk| Token::from_le_bytes(*chunk)).collect()
}

/// A wide row holds its token, then filler that depends on the token and
/// the byte offset, so a misplaced or truncated row fails to decode.
fn filler(token: Token, offset: usize) -> u8 {
    ((token >> (8 * (offset % TOKEN))) as usize ^ offset) as u8
}

/// Rows of `row_bytes` each: the token, then its filler.
fn encode_rows(tokens: &[Token], row_bytes: usize) -> Vec<u8> {
    if row_bytes == TOKEN {
        return token_bytes(tokens);
    }
    let mut bytes = Vec::with_capacity(tokens.len() * row_bytes);
    for &token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
        bytes.extend((TOKEN..row_bytes).map(|k| filler(token, k)));
    }
    bytes
}

/// The tokens of rows of `row_bytes` each; `None` when a row's filler does
/// not match its token.
fn decode_rows(bytes: &[u8], row_bytes: usize) -> Option<Vec<Token>> {
    if row_bytes == TOKEN {
        return Some(read_tokens(bytes));
    }
    bytes
        .chunks_exact(row_bytes)
        .map(|row| {
            let token = Token::from_le_bytes(row[..TOKEN].try_into().ok()?);
            (TOKEN..row_bytes).all(|k| row[k] == filler(token, k)).then_some(token)
        })
        .collect()
}

fn recurrent_bytes(recurrent: &[u64; 4]) -> [u8; PRIVATE_BYTES] {
    let mut bytes = [0; PRIVATE_BYTES];
    for (i, value) in recurrent.iter().enumerate() {
        bytes[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn recurrent_from(bytes: &[u8; PRIVATE_BYTES]) -> [u64; 4] {
    std::array::from_fn(|i| {
        let mut word = [0; 8];
        word.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        u64::from_le_bytes(word)
    })
}

struct FakeSlotData {
    target: Vec<Token>,
    draft: Vec<Token>,
    /// Target/draft boundaries and their private recurrent hash chains.
    recurrent: [u64; 4],
    expected: Vec<ComponentPosition>,
    target_loaded: Vec<bool>,
    draft_loaded: Vec<bool>,
    /// Window rows mirror the target tokens; `occupant` names the row each
    /// ring slot holds.
    ring: Vec<Token>,
    occupant: Vec<Rows>,
    window_rows: Rows,
    window_loaded: Vec<bool>,
    transfers: Vec<Arc<FakeTransfer>>,
    pending_reads: usize,
    pending_loads: usize,
    valid: bool,
    execution_complete: bool,
    restoring: bool,
    private_loaded: bool,
    private_pieces: [bool; PRIVATE_BYTES],
    failed: bool,
}

impl FakeSlotData {
    fn resident(&self, first: Rows, end: Rows) -> bool {
        (first..end).all(|row| self.occupant[(row % self.ring.len() as Rows) as usize] == row)
    }

    fn busy(&self) -> bool {
        self.pending_reads != 0 || self.pending_loads != 0
    }

    fn rows(&self, id: ComponentId) -> Result<&Vec<Token>> {
        match id {
            TARGET => Ok(&self.target),
            DRAFT => Ok(&self.draft),
            _ => Err(Error::InvalidArgument("not an append component")),
        }
    }
}

/// The fake's execution slot.
pub struct FakeSlot {
    guard: SlotGuard<FakeSlot>,
    data: Arc<Mutex<FakeSlotData>>,
    /// The session's shared-state account (Gufo #715), when the adapter
    /// gives its slots one ([`FakeAdapter::set_slot_accounts`]).
    account: Option<Arc<gufo_mem::StateAccount>>,
}

/// A handle to a slot's state that another thread can read through.
#[derive(Clone)]
pub struct FakeSlotReader {
    data: Arc<Mutex<FakeSlotData>>,
}

impl FakeSlot {
    fn data(&self) -> MutexGuard<'_, FakeSlotData> {
        lock(&self.data)
    }

    /// The slot's shared-state account, if the adapter gave it one.
    pub fn account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.account.clone()
    }

    pub fn reader(&self) -> FakeSlotReader {
        FakeSlotReader { data: self.data.clone() }
    }

    /// The adapter's invalidation, without counting it: false while a
    /// transfer is pending, else an empty valid slot (the serving fakes'
    /// `TextRunnerState::invalidate`).
    pub fn invalidate(&mut self) -> bool {
        if self.data().busy() {
            return false;
        }
        self.release_rows();
        {
            let mut data = self.data();
            data.target.clear();
            data.draft.clear();
            data.target_loaded.clear();
            data.draft_loaded.clear();
            data.occupant.fill(EMPTY_RING_SLOT);
            data.window_rows = 0;
            data.window_loaded.clear();
            data.expected.clear();
            data.recurrent = [0, 0, SEED, SEED];
            data.transfers.clear();
            data.restoring = false;
            data.failed = false;
            data.private_loaded = false;
            data.private_pieces = [false; PRIVATE_BYTES];
            data.valid = true;
        }
        self.guard.after_reset();
        true
    }

    /// Ranges of the rows the slot holds, for release.
    fn release_rows(&self) {
        let (target, draft, window) = {
            let data = self.data();
            (data.target.len() as Rows, data.draft.len() as Rows, data.window_rows)
        };
        if target != 0 {
            self.guard.before_release(self, TARGET, 0, target);
        }
        if draft != 0 {
            self.guard.before_release(self, DRAFT, 0, draft);
        }
        if window != 0 {
            self.guard.before_release(self, WINDOW, 0, window);
        }
    }

    pub fn target(&self) -> Vec<Token> {
        self.data().target.clone()
    }

    pub fn draft(&self) -> Vec<Token> {
        self.data().draft.clone()
    }
}

impl FakeSlot {
    pub fn is_valid(&self) -> bool {
        self.data().valid
    }

    pub fn execution_complete(&self) -> bool {
        self.data().execution_complete
    }
}

impl Drop for FakeSlot {
    fn drop(&mut self) {
        let transfers = std::mem::take(&mut self.data().transfers);
        for transfer in &transfers {
            let _ = wait_for(transfer);
        }
        self.release_rows();
    }
}

fn check_range(first: Rows, end: Rows, bytes: usize) -> Result<()> {
    check_rows(first, end, bytes, TOKEN)
}

fn check_rows(first: Rows, end: Rows, bytes: usize, row_bytes: usize) -> Result<()> {
    if first > end || ((end - first) as usize).checked_mul(row_bytes) != Some(bytes) {
        return Err(Error::InvalidArgument("invalid row range or buffer size"));
    }
    Ok(())
}

fn position(positions: &[ComponentPosition], id: ComponentId) -> Result<Rows> {
    let mut matching = positions.iter().filter(|p| p.id == id);
    match (matching.next(), matching.next()) {
        (Some(p), None) => Ok(p.valid_rows),
        _ => Err(Error::InvalidArgument("missing or duplicate component position")),
    }
}

fn contiguous(loaded: &[bool]) -> Rows {
    loaded.iter().take_while(|&&loaded| loaded).count() as Rows
}

fn require_capture(data: &FakeSlotData) -> Result<()> {
    if !data.valid || data.restoring || data.failed {
        return Err(Error::Logic("cannot capture an invalid slot"));
    }
    Ok(())
}

fn require_load(data: &FakeSlotData) -> Result<()> {
    if !data.restoring || data.failed {
        return Err(Error::Logic("load requires an unfailed begin_restore"));
    }
    Ok(())
}

fn as_fake(stream: &mut dyn Stream) -> Result<&mut FakeStream> {
    stream
        .downcast_mut::<FakeStream>()
        .ok_or(Error::InvalidArgument("fake adapter requires a fake stream"))
}

pub struct FakeAdapter {
    components: Vec<ComponentDescriptor>,
    ring_rows: Rows,
    private_state: bool,
    fail_allocation: AtomicBool,
    fail_transfer: AtomicBool,
    invalidations: AtomicUsize,
    /// Calls of [`Adapter::materialize_frontier`]
    /// ([`FakeAdapter::frontier_materializations`]).
    frontier_materializations: AtomicUsize,
    prefill_pass_rows: AtomicU64,
    /// Optional captures stay this many rows before the prompt's end (0:
    /// any; [`FakeAdapter::set_capture_margin`]).
    capture_margin: AtomicU64,
    /// [`Capabilities::grid_on_pass_ends`]
    /// ([`FakeAdapter::set_grid_on_pass_ends`]).
    grid_on_pass_ends: AtomicBool,
    slot_accounts: Mutex<Option<SlotAccounts>>,
    /// Takes restore sources in place ([`FakeAdapter::set_shared_restore`]),
    /// and the rows it took and loaded so far.
    shared_restore: AtomicBool,
    taken_rows: AtomicU64,
    loaded_rows: AtomicU64,
    /// Runs before the next [`Adapter::copy_rows_in`]
    /// ([`FakeAdapter::before_copy_in`]).
    before_copy_in: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Wide rows (`row_bytes` above a token, [`FakeAdapter::wide`]) and the
    /// rows each component holds at most.
    row_bytes: usize,
    max_rows: Rows,
    /// Prefill and restore costs the cache may plan with; none by default
    /// ([`FakeAdapter::set_cost`]).
    cost: Mutex<Option<CostEstimate>>,
}

/// Gives each new slot its shared-state account
/// ([`FakeAdapter::set_slot_accounts`]).
pub type SlotAccounts = Arc<dyn Fn() -> Option<Arc<gufo_mem::StateAccount>> + Send + Sync>;

impl FakeAdapter {
    /// Wider chunks need less capture metadata for the same row bytes.
    pub fn new(rows_per_chunk: Rows) -> Self {
        Self {
            components: vec![
                ComponentDescriptor::append(TARGET.0, 1, TOKEN, rows_per_chunk),
                ComponentDescriptor::append(DRAFT.0, 1, TOKEN, rows_per_chunk),
                ComponentDescriptor::private(RECURRENT.0, 1, PRIVATE_BYTES),
            ],
            ring_rows: 0,
            private_state: true,
            fail_allocation: AtomicBool::new(false),
            fail_transfer: AtomicBool::new(false),
            invalidations: AtomicUsize::new(0),
            frontier_materializations: AtomicUsize::new(0),
            prefill_pass_rows: AtomicU64::new(2048),
            capture_margin: AtomicU64::new(0),
            grid_on_pass_ends: AtomicBool::new(false),
            slot_accounts: Mutex::new(None),
            shared_restore: AtomicBool::new(false),
            taken_rows: AtomicU64::new(0),
            loaded_rows: AtomicU64::new(0),
            before_copy_in: Mutex::new(None),
            row_bytes: TOKEN,
            max_rows: 0,
            cost: Mutex::new(None),
        }
    }

    /// Wide rows: target and draft rows take `row_bytes` each (the token,
    /// then filler derived from it), so payload outweighs token metadata as
    /// on a real model. They hold at most `max_rows` rows, and appending
    /// guards only the rows it writes, as a device cache does, so a borrowed
    /// or observed view survives decode until a restore or reset.
    pub fn wide(rows_per_chunk: Rows, row_bytes: usize, max_rows: Rows) -> Result<Self> {
        if row_bytes < TOKEN || max_rows == 0 {
            return Err(Error::InvalidArgument("fake wide rows need a token and a capacity"));
        }
        let mut adapter = Self::new(rows_per_chunk);
        for component in &mut adapter.components {
            if component.kind == ComponentKind::AppendRows {
                component.row_bytes = row_bytes;
            }
        }
        adapter.row_bytes = row_bytes;
        adapter.max_rows = max_rows;
        Ok(adapter)
    }

    fn is_wide(&self) -> bool {
        self.row_bytes > TOKEN
    }

    /// The rows each append component holds at most.
    fn max_rows(&self) -> Rows {
        if self.is_wide() { self.max_rows } else { Rows::MAX }
    }

    /// The bytes of one row of `id`: window rows hold one token.
    fn row_bytes_of(&self, id: ComponentId) -> usize {
        if self.ring_rows != 0 && id == WINDOW { TOKEN } else { self.row_bytes }
    }

    /// Sets the prefill and restore costs [`Adapter::cost`] reports.
    pub fn set_cost(&self, cost: Option<CostEstimate>) {
        *lock(&self.cost) = cost;
    }

    /// Reports [`Capabilities::shared_restore`] and takes the rows of every
    /// restore source in place, as an adapter that maps shared pages does
    /// (Gufo #1308's test `SharingAdapter`).
    pub fn set_shared_restore(&self, shared: bool) {
        self.shared_restore.store(shared, Ordering::Relaxed);
    }

    /// Runs `hook` once, before the next [`Adapter::copy_rows_in`], as the
    /// C++ tests' adapters that act inside a restore's copies do.
    pub fn before_copy_in(&self, hook: Box<dyn FnOnce() + Send>) {
        *self.before_copy_in.lock().unwrap_or_else(PoisonError::into_inner) = Some(hook);
    }

    /// [`Adapter::copy_rows_in`] without counting the load.
    fn load_rows(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        let checked = (|| -> Result<()> {
            let data = slot.data();
            require_load(&data)?;
            check_rows(first, end, source.len(), self.row_bytes_of(id))?;
            if self.ring_rows != 0 && id == WINDOW {
                // Only rows a continuation reads, from the first retained
                // chunk.
                let window = self.window().ok_or(Error::Logic("no window"))?;
                if first < first_chunk_row(window, data.window_rows) || end > data.window_rows {
                    return Err(Error::InvalidArgument("restore range outside the window"));
                }
            } else if end as usize > data.rows(id)?.len() {
                return Err(Error::InvalidArgument("restore range exceeds prepared capacity"));
            }
            Ok(())
        })();
        if let Err(error) = checked {
            if !matches!(error, Error::Logic(_)) {
                slot.data().failed = true;
            }
            return Err(error);
        }
        let source = source.clone();
        let ring_rows = self.ring_rows;
        let row_bytes = self.row_bytes_of(id);
        self.submit(&slot.data, stream, true, move |data| {
            let tokens = decode_rows(&source.to_vec()?, row_bytes)
                .ok_or(Error::Runtime("fake wide row does not decode".into()))?;
            if ring_rows != 0 && id == WINDOW {
                for (row, token) in (first..end).zip(tokens) {
                    let at = (row % ring_rows) as usize;
                    data.ring[at] = token;
                    data.occupant[at] = row;
                    data.window_loaded[row as usize] = true;
                }
            } else {
                let (rows, loaded) = if id == TARGET {
                    (&mut data.target, &mut data.target_loaded)
                } else {
                    (&mut data.draft, &mut data.draft_loaded)
                };
                rows[first as usize..end as usize].copy_from_slice(&tokens);
                loaded[first as usize..end as usize].fill(true);
            }
            Ok(())
        })
    }

    /// Rows restores took in place.
    pub fn taken_rows(&self) -> u64 {
        self.taken_rows.load(Ordering::Relaxed)
    }

    /// Rows restores loaded through [`Adapter::copy_rows_in`].
    pub fn loaded_rows(&self) -> u64 {
        self.loaded_rows.load(Ordering::Relaxed)
    }

    /// Slots created from now on take an account from `accounts`, as a
    /// runner whose sessions share their demand-mapped state (Gufo #715).
    pub fn set_slot_accounts(&self, accounts: SlotAccounts) {
        *lock(&self.slot_accounts) = Some(accounts);
    }

    /// Adds a window component ([`WINDOW`]) that mirrors the target tokens in
    /// a ring of `ring_rows` slots, like sliding-window attention: a
    /// continuation reads the last `window_rows`, and appending past the ring
    /// evicts the oldest rows. Without private state the recurrent component
    /// is dropped and the hash chains are rebuilt from the restored rows.
    pub fn windowed(window_rows: Rows, ring_rows: Rows, private_state: bool) -> Result<Self> {
        if window_rows == 0 || !ring_rows.is_multiple_of(4) || ring_rows < window_rows + 3 {
            return Err(Error::InvalidArgument("fake window ring cannot hold a window"));
        }
        let mut adapter = Self::new(4);
        adapter.components.push(ComponentDescriptor::window(WINDOW.0, 1, TOKEN, 4, window_rows));
        adapter.ring_rows = ring_rows;
        adapter.private_state = private_state;
        if !private_state {
            adapter.components.retain(|c| c.id != RECURRENT);
        }
        Ok(adapter)
    }

    fn window(&self) -> Option<&ComponentDescriptor> {
        self.components.iter().find(|c| c.id == WINDOW)
    }

    pub fn set_prefill_pass_rows(&self, rows: Rows) -> Result<()> {
        if rows == 0 {
            return Err(Error::InvalidArgument("empty prefill pass"));
        }
        self.prefill_pass_rows.store(rows, Ordering::Relaxed);
        Ok(())
    }

    pub fn set_grid_on_pass_ends(&self, on: bool) {
        self.grid_on_pass_ends.store(on, Ordering::Relaxed);
    }

    /// Optional captures stay `margin` rows before the prompt's end (0:
    /// any).
    pub fn set_capture_margin(&self, margin: Rows) {
        self.capture_margin.store(margin, Ordering::Relaxed);
    }

    pub fn set_execution_complete(&self, slot: &FakeSlot, complete: bool) {
        slot.data().execution_complete = complete;
    }

    pub fn fail_next_allocation(&self) {
        self.fail_allocation.store(true, Ordering::Relaxed);
    }

    pub fn fail_next_transfer(&self) {
        self.fail_transfer.store(true, Ordering::Relaxed);
    }

    pub fn invalidations(&self) -> usize {
        self.invalidations.load(Ordering::Relaxed)
    }

    /// The commits that completed a frontier's deferred work for the
    /// capture beside the next admission ([`Adapter::materialize_frontier`]).
    pub fn frontier_materializations(&self) -> usize {
        self.frontier_materializations.load(Ordering::Relaxed)
    }

    fn submit(
        &self,
        slot: &Arc<Mutex<FakeSlotData>>,
        stream: &mut dyn Stream,
        load: bool,
        operation: impl FnOnce(&mut FakeSlotData) -> Result<()> + Send + 'static,
    ) -> Result<Completion> {
        let fifo = as_fake(stream);
        let fifo = match fifo {
            Ok(fifo) => fifo,
            Err(error) => {
                if load {
                    lock(slot).failed = true;
                }
                return Err(error);
            }
        };
        let fail = self.fail_transfer.load(Ordering::Relaxed);
        let data = slot.clone();
        {
            let mut guard = lock(slot);
            if load {
                guard.pending_loads += 1;
            } else {
                guard.pending_reads += 1;
            }
        }
        let job: Job = Box::new(move || {
            let mut state = lock(&data);
            let result = if fail {
                TransferResult::Failed
            } else {
                match operation(&mut state) {
                    Ok(()) => TransferResult::Succeeded,
                    Err(_) => TransferResult::Failed,
                }
            };
            if load {
                state.pending_loads -= 1;
                state.failed |= result == TransferResult::Failed;
            } else {
                state.pending_reads -= 1;
            }
            result
        });
        // Submission tracks the transfer; the slot lock is not held while a
        // non-delayed stream runs the job.
        let mut transfers = std::mem::take(&mut lock(slot).transfers);
        let submitted = fifo.submit_tracked(job, Some(&mut transfers));
        {
            let mut guard = lock(slot);
            let mut current = std::mem::take(&mut guard.transfers);
            transfers.append(&mut current);
            guard.transfers = transfers;
        }
        match submitted {
            Ok(completion) => {
                // Only consume injection after a successful submission.
                self.fail_transfer.store(false, Ordering::Relaxed);
                Ok(completion)
            }
            Err(error) => {
                let mut guard = lock(slot);
                if load {
                    guard.pending_loads -= 1;
                    guard.failed = true;
                } else {
                    guard.pending_reads -= 1;
                }
                Err(error)
            }
        }
    }

    fn read_rows(
        &self,
        slot: &Arc<Mutex<FakeSlotData>>,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        let row_bytes = self.row_bytes_of(id);
        check_rows(first, end, destination.len(), row_bytes)?;
        let destination = destination.clone();
        {
            let data = lock(slot);
            require_capture(&data)?;
            if self.ring_rows != 0 && id == WINDOW {
                if end > data.window_rows || !data.resident(first, end) {
                    return Err(Error::InvalidArgument("cannot capture evicted window rows"));
                }
            } else if end as usize > data.rows(id)?.len() {
                return Err(Error::InvalidArgument("cannot capture unavailable rows"));
            }
        }
        let ring_rows = self.ring_rows;
        self.submit(slot, stream, false, move |data| {
            let tokens: Vec<Token> = if ring_rows != 0 && id == WINDOW {
                (first..end).map(|row| data.ring[(row % ring_rows) as usize]).collect()
            } else {
                data.rows(id)?[first as usize..end as usize].to_vec()
            };
            destination.copy_from(&encode_rows(&tokens, row_bytes))
        })
    }

    /// Reads rows of a slot another thread executes, as a restore on its
    /// own stream would (the C++ tests keep a `Slot&` across threads).
    pub fn copy_rows_out_shared(
        &self,
        reader: &FakeSlotReader,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        self.read_rows(&reader.data, id, first, end, destination, stream)
    }

    /// Advances the slot's generation without preserving borrowers: an
    /// adapter that omits its guard (debug builds then panic on a read).
    pub fn reset_without_guard(&self, slot: &FakeSlot) {
        slot.guard.after_reset();
    }

    /// Execution: target and draft advance independently.
    pub fn append(&self, slot: &mut FakeSlot, target: &[Token], draft: &[Token]) -> Result<()> {
        let (new_target, new_draft, target_hash, draft_hash, first, old_target, old_draft) = {
            let data = slot.data();
            if !data.valid || data.failed || data.restoring || data.busy() {
                return Err(Error::Logic(
                    "cannot execute an invalid slot or mutate pending transfers",
                ));
            }
            let mut new_target = data.target.clone();
            let mut new_draft = data.draft.clone();
            new_target.extend_from_slice(target);
            new_draft.extend_from_slice(draft);
            let target_hash = advance_hash(data.recurrent[2], &new_target, data.target.len());
            let draft_hash = advance_hash(data.recurrent[3], &new_draft, data.draft.len());
            (
                new_target,
                new_draft,
                target_hash,
                draft_hash,
                data.window_rows,
                data.target.len() as Rows,
                data.draft.len() as Rows,
            )
        };
        if self.is_wide() {
            // Fixed rows: only the appended ones are written.
            if new_target.len().max(new_draft.len()) as Rows > self.max_rows() {
                return Err(Error::Logic("append exceeds the fake row capacity"));
            }
            slot.guard.before_overwrite(slot, TARGET, old_target, new_target.len() as Rows)?;
            slot.guard.before_overwrite(slot, DRAFT, old_draft, new_draft.len() as Rows)?;
        } else {
            slot.guard.before_overwrite(slot, TARGET, 0, new_target.len() as Rows)?;
            slot.guard.before_overwrite(slot, DRAFT, 0, new_draft.len() as Rows)?;
        }
        let end = new_target.len() as Rows;
        if self.ring_rows != 0 {
            // Each new row evicts the one a ring length earlier.
            let evict = |row: Rows| row.saturating_sub(self.ring_rows);
            if evict(first) < evict(end) {
                slot.guard.before_overwrite(slot, WINDOW, evict(first), evict(end))?;
            }
            if first < end {
                slot.guard.before_overwrite(slot, WINDOW, first, end)?;
            }
        }
        let mut data = slot.data();
        if data.busy() {
            return Err(Error::Logic("guard returned with preservation transfers pending"));
        }
        if self.ring_rows != 0 {
            for row in first..end {
                let at = (row % self.ring_rows) as usize;
                data.ring[at] = new_target[row as usize];
                data.occupant[at] = row;
            }
            data.window_rows = end;
        }
        data.recurrent = [new_target.len() as u64, new_draft.len() as u64, target_hash, draft_hash];
        data.target = new_target;
        data.draft = new_draft;
        Ok(())
    }

    pub fn recurrent_hash(&self, slot: &FakeSlot) -> u64 {
        let data = slot.data();
        data.recurrent[2].wrapping_mul(MULTIPLIER).wrapping_add(data.recurrent[3])
    }

    /// Calls the slot's guard alone, without mutating the fixture.
    pub fn guard_rows(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Result<()> {
        slot.guard.before_overwrite(slot, id, first, end)
    }

    /// Window rows a continuation reads, from the ring; fails if any of them
    /// were evicted or never loaded.
    pub fn window_tokens(&self, slot: &FakeSlot) -> Result<Vec<Token>> {
        let window = self.window().ok_or(Error::Logic("fake adapter has no window component"))?;
        let data = slot.data();
        let first = window_first_row(window, data.window_rows);
        if !data.resident(first, data.window_rows) {
            return Err(Error::Logic("window rows evicted or not loaded"));
        }
        Ok((first..data.window_rows)
            .map(|row| data.ring[(row % self.ring_rows) as usize])
            .collect())
    }

    fn window_loaded_end(data: &FakeSlotData, window: &ComponentDescriptor) -> Rows {
        let mut row = first_chunk_row(window, data.window_rows);
        while row < data.window_rows && data.window_loaded[row as usize] {
            row += 1;
        }
        row
    }
}

impl Adapter for FakeAdapter {
    type Slot = FakeSlot;

    fn is_valid(&self, slot: &FakeSlot) -> bool {
        slot.is_valid()
    }

    fn execution_complete(&self, slot: &FakeSlot) -> bool {
        slot.execution_complete()
    }

    fn cost(&self) -> Option<CostEstimate> {
        *lock(&self.cost)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            continuation: true,
            persistent_encoding: true,
            shared_restore: self.shared_restore.load(Ordering::Relaxed),
            grid_on_pass_ends: self.grid_on_pass_ends.load(Ordering::Relaxed),
        }
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.components
    }

    fn compatibility_identity(&self) -> Identity {
        if self.row_bytes != TOKEN {
            return vec![
                b'f',
                b'a',
                b'k',
                b'e',
                2,
                b'r',
                self.row_bytes as u8,
                (self.row_bytes >> 8) as u8,
            ];
        }
        match self.window() {
            None => b"fake\x02".to_vec(),
            Some(window) => vec![
                b'f',
                b'a',
                b'k',
                b'e',
                2,
                b'w',
                window.window_rows as u8,
                self.ring_rows as u8,
                u8::from(self.private_state),
            ],
        }
    }

    fn create_slot(&self, guard: SlotGuard<FakeSlot>) -> Result<FakeSlot> {
        if self.fail_allocation.swap(false, Ordering::Relaxed) {
            return Err(Error::Alloc);
        }
        let ring = self.ring_rows as usize;
        let account = lock(&self.slot_accounts).clone().and_then(|accounts| accounts());
        Ok(FakeSlot {
            guard,
            account,
            data: Arc::new(Mutex::new(FakeSlotData {
                target: Vec::new(),
                draft: Vec::new(),
                recurrent: [0, 0, SEED, SEED],
                expected: Vec::new(),
                target_loaded: Vec::new(),
                draft_loaded: Vec::new(),
                ring: vec![0; ring],
                occupant: vec![EMPTY_RING_SLOT; ring],
                window_rows: 0,
                window_loaded: Vec::new(),
                transfers: Vec::new(),
                pending_reads: 0,
                pending_loads: 0,
                valid: true,
                execution_complete: true,
                restoring: false,
                private_loaded: false,
                private_pieces: [false; PRIVATE_BYTES],
                failed: false,
            })),
        })
    }

    fn positions(&self, slot: &FakeSlot) -> Vec<ComponentPosition> {
        let data = slot.data();
        let mut positions = vec![
            ComponentPosition {
                id: TARGET,
                valid_rows: if data.restoring {
                    contiguous(&data.target_loaded)
                } else {
                    data.target.len() as Rows
                },
            },
            ComponentPosition {
                id: DRAFT,
                valid_rows: if data.restoring {
                    contiguous(&data.draft_loaded)
                } else {
                    data.draft.len() as Rows
                },
            },
        ];
        if self.private_state {
            positions.push(ComponentPosition { id: RECURRENT, valid_rows: data.recurrent[0] });
        }
        if let Some(window) = self.window() {
            positions.push(ComponentPosition {
                id: WINDOW,
                valid_rows: if data.restoring {
                    Self::window_loaded_end(&data, window)
                } else {
                    data.window_rows
                },
            });
        }
        positions
    }

    fn plan_prefill(&self, slot: &FakeSlot, mut first: Rows, end: Rows) -> Vec<Rows> {
        assert!(slot.is_valid() && first <= end, "invalid prefill plan");
        let pass = self.prefill_pass_rows.load(Ordering::Relaxed);
        let mut result = Vec::new();
        while first < end {
            first += pass.min(end - first);
            result.push(first);
        }
        result
    }

    fn optional_capture_boundary(&self, _slot: &FakeSlot, position: Rows, prompt: Rows) -> Rows {
        match self.capture_margin.load(Ordering::Relaxed) {
            0 => position,
            margin if prompt < margin => 0,
            margin => position.min(prompt - margin),
        }
    }

    fn prefill_checkpoint_positions(
        &self,
        slot: &FakeSlot,
        boundary: Rows,
    ) -> Vec<ComponentPosition> {
        let data = slot.data();
        let target = data.target.len() as Rows;
        // No positions for a boundary the fake cannot take in place, as the
        // trait's default: callers treat that as unsupported, not an error.
        if !data.valid || data.busy() || boundary <= target {
            return Vec::new();
        }
        // The serving fixture advances target and draft by the same tail.
        let mut positions = vec![
            ComponentPosition { id: TARGET, valid_rows: boundary },
            ComponentPosition {
                id: DRAFT,
                valid_rows: data.draft.len() as Rows + boundary - target,
            },
        ];
        if self.private_state {
            positions.push(ComponentPosition { id: RECURRENT, valid_rows: boundary });
        }
        if self.ring_rows != 0 {
            positions.push(ComponentPosition { id: WINDOW, valid_rows: boundary });
        }
        positions
    }

    fn begin_restore(&self, slot: &mut FakeSlot, positions: &[ComponentPosition]) -> Result<()> {
        let (old_target, old_draft, old_window) = {
            let data = slot.data();
            if data.busy() || data.failed || data.restoring {
                return Err(Error::Logic(
                    "reset failed restores and settle transfers before begin_restore",
                ));
            }
            (data.target.len() as Rows, data.draft.len() as Rows, data.window_rows)
        };
        if positions.len() != self.components.len() {
            return Err(Error::InvalidArgument("restore requires every component position"));
        }
        let target_end = position(positions, TARGET)?;
        let draft_end = position(positions, DRAFT)?;
        if (self.private_state && position(positions, RECURRENT)? != target_end)
            || (self.ring_rows != 0 && position(positions, WINDOW)? != target_end)
        {
            return Err(Error::InvalidArgument("private boundary differs from target boundary"));
        }
        check_range(0, target_end, target_end as usize * TOKEN)?;
        check_range(0, draft_end, draft_end as usize * TOKEN)?;
        if target_end.max(draft_end) > self.max_rows() {
            return Err(Error::InvalidArgument("restore exceeds the fake row capacity"));
        }
        if self.fail_allocation.swap(false, Ordering::Relaxed) {
            return Err(Error::Alloc);
        }
        // All preservation runs while the old rows remain readable.
        slot.guard.before_overwrite(slot, TARGET, 0, old_target.max(target_end))?;
        slot.guard.before_overwrite(slot, DRAFT, 0, old_draft.max(draft_end))?;
        if self.ring_rows != 0 {
            slot.guard.before_overwrite(slot, WINDOW, 0, old_window.max(target_end))?;
        }
        let mut data = slot.data();
        if data.busy() {
            return Err(Error::Logic("guard returned with preservation transfers pending"));
        }
        data.target = vec![0; target_end as usize];
        data.draft = vec![0; draft_end as usize];
        data.target_loaded = vec![false; target_end as usize];
        data.draft_loaded = vec![false; draft_end as usize];
        data.expected = vec![
            ComponentPosition { id: TARGET, valid_rows: target_end },
            ComponentPosition { id: DRAFT, valid_rows: draft_end },
        ];
        if self.private_state {
            data.expected.push(ComponentPosition { id: RECURRENT, valid_rows: target_end });
        }
        if self.ring_rows != 0 {
            data.expected.push(ComponentPosition { id: WINDOW, valid_rows: target_end });
            data.occupant.fill(EMPTY_RING_SLOT);
            data.window_rows = target_end;
            data.window_loaded = vec![false; target_end as usize];
        }
        data.recurrent = [0, 0, SEED, SEED];
        data.private_loaded = false;
        data.private_pieces = [false; PRIVATE_BYTES];
        data.restoring = true;
        data.valid = false;
        Ok(())
    }

    fn capture_private(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        if id != RECURRENT || destination.len() != PRIVATE_BYTES {
            return Err(Error::InvalidArgument("invalid private component or buffer size"));
        }
        self.capture_private_piece(slot, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        if id != RECURRENT || offset > PRIVATE_BYTES || destination.len() > PRIVATE_BYTES - offset {
            return Err(Error::InvalidArgument("invalid private capture piece"));
        }
        require_capture(&slot.data())?;
        let destination = destination.clone();
        self.submit(&slot.data, stream, false, move |data| {
            let bytes = recurrent_bytes(&data.recurrent);
            destination.copy_from(&bytes[offset..offset + destination.len()])
        })
    }

    fn copy_rows_out(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        self.read_rows(&slot.data, id, first, end, destination, stream)
    }

    fn borrow_rows_view(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        let data = slot.data();
        require_capture(&data).ok()?;
        // The view is an immutable copy of the rows: in the fixture, guarded
        // rows never change while a view of them is pinned.
        let tokens: Vec<Token> = if self.ring_rows != 0 && id == WINDOW {
            assert!(
                first < end && end <= data.window_rows && data.resident(first, end),
                "invalid borrowed fake window range"
            );
            // A range that wraps the ring is not one span.
            let at = first % self.ring_rows;
            if at + (end - first) > self.ring_rows {
                return None;
            }
            data.ring[at as usize..(at + end - first) as usize].to_vec()
        } else {
            let rows = data.rows(id).ok()?;
            assert!(first < end && end as usize <= rows.len(), "invalid borrowed fake range");
            rows[first as usize..end as usize].to_vec()
        };
        Some(Region::new(HostMemory::from_vec(encode_rows(&tokens, self.row_bytes_of(id)))))
    }

    /// With [`FakeAdapter::set_shared_restore`], "maps" every source: its
    /// rows are in place when this returns, as Gufo's test
    /// `SharingAdapter::BeginSharedRestore` copies them.
    fn begin_shared_restore(
        &self,
        slot: &mut FakeSlot,
        positions: &[ComponentPosition],
        sources: &[RestoreSource],
    ) -> Result<Vec<RestoredRows>> {
        self.begin_restore(slot, positions)?;
        if !self.shared_restore.load(Ordering::Relaxed) {
            return Ok(Vec::new());
        }
        let mut taken: Vec<RestoredRows> = Vec::new();
        let mut stream = FakeStream::new();
        for source in sources {
            let mut load = self.load_rows(
                slot,
                source.component,
                source.first,
                source.end,
                &source.bytes,
                &mut stream,
            )?;
            if load.wait() != TransferResult::Succeeded {
                return Err(Error::Runtime("fake shared restore failed".into()));
            }
            match taken.last_mut() {
                Some(last) if last.component == source.component && last.end == source.first => {
                    last.end = source.end;
                }
                _ => taken.push(RestoredRows {
                    component: source.component,
                    first: source.first,
                    end: source.end,
                }),
            }
            self.taken_rows.fetch_add(source.end - source.first, Ordering::Relaxed);
        }
        Ok(taken)
    }

    fn copy_rows_in(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        let hook = self.before_copy_in.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(hook) = hook {
            hook();
        }
        self.loaded_rows.fetch_add(end - first, Ordering::Relaxed);
        self.load_rows(slot, id, first, end, source, stream)
    }

    fn load_private(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        require_load(&slot.data())?;
        if id != RECURRENT || source.len() != PRIVATE_BYTES {
            slot.data().failed = true;
            return Err(Error::InvalidArgument("invalid private component or buffer size"));
        }
        self.load_private_piece(slot, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        require_load(&slot.data())?;
        if id != RECURRENT || offset > PRIVATE_BYTES || source.len() > PRIVATE_BYTES - offset {
            slot.data().failed = true;
            return Err(Error::InvalidArgument("invalid private load piece"));
        }
        let source = source.clone();
        self.submit(&slot.data, stream, true, move |data| {
            let bytes = source.to_vec()?;
            let mut state = recurrent_bytes(&data.recurrent);
            state[offset..offset + bytes.len()].copy_from_slice(&bytes);
            data.recurrent = recurrent_from(&state);
            data.private_pieces[offset..offset + bytes.len()].fill(true);
            data.private_loaded = data.private_pieces.iter().all(|&loaded| loaded);
            Ok(())
        })
    }

    fn validate(&self, slot: &mut FakeSlot, positions: &[ComponentPosition]) -> Result<bool> {
        let restoring = slot.data().restoring;
        if !restoring {
            return Err(Error::Logic("validation requires an active restore"));
        }
        if !self.private_state {
            let mut data = slot.data();
            data.recurrent = [
                data.target.len() as u64,
                data.draft.len() as u64,
                advance_hash(SEED, &data.target, 0),
                advance_hash(SEED, &data.draft, 0),
            ];
        }
        let actual = self.positions(slot);
        let mut data = slot.data();
        let complete = !data.busy()
            && !data.failed
            && (data.private_loaded || !self.private_state)
            && positions.len() == self.components.len()
            && contiguous(&data.target_loaded) == data.target.len() as Rows
            && contiguous(&data.draft_loaded) == data.draft.len() as Rows
            && data.expected.iter().all(|expected| {
                positions.iter().filter(|p| *p == expected).count() == 1
                    && actual.iter().filter(|p| *p == expected).count() == 1
            })
            && data.recurrent[1] == data.draft.len() as u64;
        data.valid = complete;
        data.failed |= !complete;
        if complete {
            data.restoring = false;
        }
        Ok(complete)
    }

    fn materialize_frontier(&self, _slot: &mut FakeSlot) -> Result<()> {
        self.frontier_materializations.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn invalidate(&self, slot: &mut FakeSlot) -> bool {
        self.invalidations.fetch_add(1, Ordering::Relaxed);
        slot.invalidate()
    }
}

/// Committed payload storage without physical bytes: a free pool block of
/// `request.bytes`, assigned and converted, owned by opaque memory.
pub fn opaque_payload(
    ledger: &crate::ledger::ResourceLedger,
    request: &crate::checkpoint::PayloadRequest,
) -> Result<crate::checkpoint::Payload> {
    let pool =
        ledger.reserve(crate::ledger::ResourceCategory::BackingFree, request.bytes)?.convert()?;
    let charge = pool.reserve_backing(request.category)?.convert()?;
    crate::checkpoint::Payload::committed(
        charge,
        crate::memory::OpaqueMemory::region(request.bytes),
    )
}

/// Committed host payload storage of `request.bytes` zeroed bytes.
pub fn host_payload(
    ledger: &crate::ledger::ResourceLedger,
    request: &crate::checkpoint::PayloadRequest,
) -> Result<(crate::checkpoint::Payload, Region)> {
    let pool =
        ledger.reserve(crate::ledger::ResourceCategory::BackingFree, request.bytes)?.convert()?;
    let charge = pool.reserve_backing(request.category)?.convert()?;
    let region = HostMemory::region(request.bytes);
    Ok((crate::checkpoint::Payload::committed(charge, region.clone())?, region))
}
