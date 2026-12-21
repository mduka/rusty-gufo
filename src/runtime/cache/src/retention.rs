//! Capture planning and RAM retention (`src/cache/retention.{hpp,cpp}`).
//!
//! The policy owns the [`PrefixIndex`] its records live in; callers reach
//! the index through [`RetentionPolicy::index`] and
//! [`RetentionPolicy::index_mut`], and serialize every operation.
//!
//! Record-capacity removal keeps the ported rank-then-LRU order. When no
//! record is rank-eligible, an optional retry/history copy takes the least
//! recently used conversation that it and its retained descendants have not
//! used within one record-table turnover (Gufo #1104). Byte pressure
//! removes, in order: unused generated copies; retry copies; cheap
//! checkpoints, whose private state exceeds eight times the rows they
//! restore, once a sixteenth of the RAM budget was admitted after their
//! conversation's last use (a newer one keeps its recency); conversations
//! not reused within one RAM-budget turnover, least recently used first;
//! then reused
//! ones. A conversation's recency includes its retained descendants. An
//! unreused conversation gives up covered near-duplicates, then its leaf,
//! then its shallowest history boundary, which other prompts may share. A
//! reused conversation gives up covered records, then leaves. In both, a
//! fork that two continuations extended directly outlives those leaves.

use std::cell::Cell;
use std::sync::Arc;

use crate::adapter::Adapter;
use crate::checkpoint::{Checkpoint, CheckpointComponent, CheckpointId, CheckpointPurpose};
use crate::error::{Error, Result};
use crate::identity::Identity;
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::prefix_index::{ComponentAvailability, IndexEntryId, PrefixIndex};
use crate::stop::StopToken;
use crate::types::{ComponentKind, Rows, Token, first_chunk_row};

/// Retention roles, distinct from execution provenance
/// (prompt/grid/generated).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RetentionPurpose {
    Retry,
    History,
    #[default]
    Continuation,
    BranchPoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureCandidate {
    pub boundary: Rows,
    pub purpose: CheckpointPurpose,
    pub required: bool,
    pub splits_pass: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct CapturePlanRequest<'a> {
    pub prompt: Rows,
    pub reused: Rows,
    pub stable: Rows,
    pub common: Rows,
    pub grid: bool,
    pub learn: bool,
    pub already_retained: &'a [Rows],
    /// Keeps the shallowest eligible grid points, including retained ones.
    pub grid_limit: usize,
    /// Boundaries other prompts are expected to share, such as the end of a
    /// leading system message, planned like learned points. Unlike `common`,
    /// one may lie close to the prompt's end: a short question still
    /// diverges there.
    pub branch_points: &'a [Rows],
}

impl Default for CapturePlanRequest<'_> {
    fn default() -> Self {
        Self {
            prompt: 0,
            reused: 0,
            stable: 0,
            common: 0,
            grid: true,
            learn: true,
            already_retained: &[],
            grid_limit: 4,
            branch_points: &[],
        }
    }
}

/// One optional grid point per twelve private states the RAM budget holds,
/// up to four. Speculative edit boundaries then cannot crowd out the
/// conversations a small budget is meant to keep.
pub fn grid_limit(ram_bytes: usize, private_bytes: usize) -> usize {
    (ram_bytes / 12).checked_div(private_bytes).map_or(4, |grids| grids.min(4))
}

/// Plans the captures of one prefill, querying the adapter once. Required
/// stable/prompt/reused boundaries stay exact. Optional grids reuse a
/// preceding pass end within 128 tokens; other optional captures inside a
/// pass go where the adapter places them
/// ([`Adapter::optional_capture_boundary`]). Learned points and branch
/// points coalesce with a planned capture within the existing 64-token
/// slack.
pub fn plan_captures<A: Adapter + ?Sized>(
    adapter: &A,
    slot: &A::Slot,
    r: &CapturePlanRequest<'_>,
) -> Result<Vec<CaptureCandidate>> {
    if r.reused > r.prompt
        || r.stable > r.prompt
        || r.common > r.prompt
        || r.branch_points.iter().any(|&position| position > r.prompt)
    {
        return Err(Error::InvalidArgument("capture boundary outside prompt"));
    }
    let passes = adapter.plan_prefill(slot, r.reused, r.prompt);
    let mut previous = r.reused;
    for &end in &passes {
        if end <= previous || end > r.prompt {
            return Err(Error::InvalidArgument("invalid adapter prefill plan"));
        }
        previous = end;
    }
    if previous != r.prompt {
        return Err(Error::InvalidArgument("incomplete adapter prefill plan"));
    }
    let mut result: Vec<CaptureCandidate> = Vec::new();
    let add = |boundary: Rows,
               purpose: CheckpointPurpose,
               required: bool,
               result: &mut Vec<CaptureCandidate>| {
        if boundary == 0 || boundary < r.reused || r.already_retained.contains(&boundary) {
            return;
        }
        if let Some(found) = result.iter_mut().find(|c| c.boundary == boundary) {
            found.required |= required;
            if purpose == CheckpointPurpose::Learned && !found.required {
                found.purpose = purpose;
            }
            return;
        }
        result.push(CaptureCandidate {
            boundary,
            purpose,
            required,
            splits_pass: boundary > r.reused && passes.binary_search(&boundary).is_err(),
        });
    };
    add(r.reused, CheckpointPurpose::Prompt, true, &mut result);
    add(r.stable, CheckpointPurpose::Prompt, true, &mut result);
    add(r.prompt, CheckpointPurpose::Prompt, true, &mut result);
    if r.grid && r.prompt != 0 {
        let on_passes = adapter.capabilities().grid_on_pass_ends;
        // Where an on-pass grid capture may end: each pass end, and halfway
        // through a long pass, where one extra epoch keeps re-prefill after
        // an edit short.
        let mut stops = Vec::new();
        if on_passes {
            let mut start = r.reused;
            for &end in &passes {
                let half = (start + (end - start) / 2) / 2048 * 2048;
                if half > start && half - start >= 4096 && end - half >= 4096 {
                    stops.push(half);
                }
                stops.push(end);
                start = end;
            }
        }
        let ends = if on_passes { &stops } else { &passes };
        let grid = (r.prompt - 1) / 2048;
        let count = grid.min(4);
        let mut planned = 0;
        let mut snapped = 0;
        for i in 1..=count {
            if planned >= r.grid_limit {
                break;
            }
            let mut position = (grid / count * i + grid % count * i / count) * 2048;
            let pass = ends.partition_point(|&p| p <= position);
            let previous = pass.checked_sub(1).map(|pass| ends[pass]);
            if let Some(previous) = previous.filter(|&previous| {
                (on_passes || position - previous <= 128)
                    && previous > r.reused
                    && previous - r.reused >= 2048
            }) {
                position = previous;
            } else if on_passes {
                continue;
            } else if passes.binary_search(&position).is_err() {
                position = adapter.optional_capture_boundary(slot, position, r.prompt);
            }
            // Grid points that snap to one stop plan it once.
            if on_passes && position == snapped {
                continue;
            }
            snapped = position;
            if position > r.reused && position - r.reused >= 2048 && r.prompt - position > 128 {
                add(position, CheckpointPurpose::Grid, false, &mut result);
                planned += 1;
            }
        }
    }
    let learned = |mut position: Rows, result: &mut Vec<CaptureCandidate>| {
        if passes.binary_search(&position).is_err() {
            position = adapter.optional_capture_boundary(slot, position, r.prompt);
        }
        if position < r.reused || position - r.reused < 512 {
            return;
        }
        let planned = result
            .iter()
            .filter(|c| c.boundary > r.reused && c.boundary <= position)
            .map(|c| c.boundary)
            .max()
            .unwrap_or(0);
        if planned != 0 && position - planned <= 64 {
            position = planned;
        }
        add(position, CheckpointPurpose::Learned, false, result);
    };
    for &position in r.branch_points {
        if position < r.prompt {
            learned(position, &mut result);
        }
    }
    if r.learn && r.common >= r.reused && r.prompt - r.common > 64 {
        learned(r.common, &mut result);
    }
    result.sort_by_key(|c| c.boundary);
    Ok(result)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RetentionAction {
    #[default]
    Admitted,
    Refused,
    Removed,
    Touched,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RetentionReason {
    #[default]
    Captured,
    ByteCapacity,
    RecordCapacity,
    ExactReplacement,
    EditedTail,
    CaptureFailure,
    Cancelled,
    Invalid,
    Explicit,
    Shutdown,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetentionEvent {
    pub sequence: u64,
    pub action: RetentionAction,
    pub reason: RetentionReason,
    pub checkpoint: CheckpointId,
    pub boundary: Rows,
    pub purpose: RetentionPurpose,
    pub rank: u32,
    pub last_used: u64,
    pub unique_bytes_freed: usize,
    pub retained_records: usize,
    /// Actual ledger totals, including shared storage, reservations, free
    /// backing, other owners and metadata. A removal with external pins can
    /// free zero.
    pub ledger_bytes: usize,
    pub retained_payload_bytes: usize,
}

/// Receives retention events; must not reenter the policy.
pub trait RetentionEventSink: Send + Sync {
    fn emit(&self, event: &RetentionEvent);
}

pub struct RetentionRequest<'a> {
    pub tokens: &'a [Token],
    pub compatibility: Identity,
    pub input: Identity,
    pub purpose: RetentionPurpose,
    pub stable: Rows,
    pub source: CheckpointId,
    /// Protects incomplete byte admission. Full-record publication can
    /// advance a redundant source (or replace the sole record).
    pub preserve_source: bool,
    pub stop: StopToken,
    /// Preflight with `ExecutionHistory::new_payload_bytes`, or a
    /// conservative lower bound on newly owned payload capacity. An
    /// impossible payload refuses without evicting.
    pub new_payload_bytes: usize,
    /// Edit boundaries captured by this turn, kept until it commits.
    pub protected_checkpoints: &'a [CheckpointId],
    /// The turn restored or continued a cached prefix.
    pub reused: bool,
    /// Frontier actually reused by this turn, before its new prefill.
    pub reused_tokens: Rows,
    /// Captures of one serving turn share this nonzero sequence.
    pub turn: u64,
    /// A request that opted out of disk also stays off disk on demotion.
    pub persistable: bool,
    /// A speculative generated copy may replace only another unused
    /// frontier.
    pub optional_frontier: bool,
    /// A disk-only capture (over budget, or refused RAM after eviction): the
    /// RAM records its tokens extend that have a disk copy are superseded by
    /// it, so byte pressure reclaims those before any other conversation's
    /// (see `RetentionPolicy::victim`; Gufo #1479).
    pub supersedes_prefixes: bool,
}

impl<'a> RetentionRequest<'a> {
    /// A continuation request preserving its source.
    pub fn new(tokens: &'a [Token], compatibility: Identity, input: Identity) -> Self {
        Self {
            tokens,
            compatibility,
            input,
            purpose: RetentionPurpose::Continuation,
            stable: 0,
            source: CheckpointId::default(),
            preserve_source: true,
            stop: StopToken::none(),
            new_payload_bytes: 0,
            protected_checkpoints: &[],
            reused: false,
            reused_tokens: 0,
            turn: 0,
            persistable: true,
            optional_frontier: false,
            supersedes_prefixes: false,
        }
    }

    pub fn with_purpose(mut self, purpose: RetentionPurpose) -> Self {
        self.purpose = purpose;
        self
    }
}

fn prefix(a: &[Token], b: &[Token]) -> bool {
    a.len() <= b.len() && b[..a.len()] == *a
}

fn continuation(purpose: RetentionPurpose) -> bool {
    matches!(purpose, RetentionPurpose::Continuation | RetentionPurpose::BranchPoint)
}

/// Fraction of the RAM budget a cheap conversation keeps its recency for.
const CHEAP_GRACE: u64 = 16;

fn max_rank(purpose: RetentionPurpose) -> u32 {
    match purpose {
        RetentionPurpose::Retry => 0,
        RetentionPurpose::History => 1,
        _ => 3,
    }
}

/// Chunk index of a component's first retained row. Window components start
/// past row 0, so peers align chunks by row, never by vector position.
fn first_chunk(c: &CheckpointComponent) -> usize {
    if c.descriptor.kind.has_rows() {
        (first_chunk_row(&c.descriptor, c.position.valid_rows) / c.descriptor.rows_per_chunk)
            as usize
    } else {
        0
    }
}

/// Records extending another, by record slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Bits([u64; 2]);

impl Bits {
    fn get(&self, i: usize) -> bool {
        self.0[i / 64] >> (i % 64) & 1 != 0
    }

    fn set(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn reset(&mut self, i: usize) {
        self.0[i / 64] &= !(1 << (i % 64));
    }

    fn any(&self) -> bool {
        self.0 != [0, 0]
    }
}

#[derive(Default)]
struct Record {
    checkpoint: Option<Arc<Checkpoint>>,
    entry: IndexEntryId,
    purpose: RetentionPurpose,
    stable: Rows,
    last_used: u64,
    /// The admitted bytes at the last reuse of this record's conversation,
    /// valid when `reused` is set. Two plain words and a flag keep the
    /// record table's metadata charge unchanged.
    reused_bytes: u64,
    /// The admitted bytes after this record's admission or last use.
    used_bytes: u64,
    reused: bool,
    /// Two continuations once extended this record directly.
    forked: bool,
    /// A request that opted out of disk keeps this record off disk.
    persistable: bool,
    /// A generated copy was restored at least once.
    frontier_used: bool,
    /// Admitted by a turn that reused a cached prefix. Unlike `reused`, a
    /// restore of this record by another request (`touch`) does not set it
    /// (Gufo #1938).
    turn_reused: bool,
    /// The serving turn that captured it.
    turn: u64,
    /// Retained records extending this one, by slot.
    below: Bits,
}

impl Record {
    fn reused_at(&self) -> Option<u64> {
        self.reused.then_some(self.reused_bytes)
    }

    fn set_reused_at(&mut self, bytes: u64) {
        self.reused = true;
        self.reused_bytes = bytes;
    }
}

/// Called before pressure removes a RAM-only record, with the policy's
/// index to query (it may not change it); may pin one bounded demotion and
/// must not reenter the policy.
pub type Demotion = Box<dyn FnMut(Arc<Checkpoint>, &PrefixIndex) + Send>;

/// RAM retention of checkpoints, up to [`RetentionPolicy::RECORD_LIMIT`]
/// records. Lookup and reader pins handed out earlier stay valid after
/// removal.
pub struct RetentionPolicy {
    records: Vec<Record>,
    index: PrefixIndex,
    ledger: ResourceLedger,
    sink: Option<Arc<dyn RetentionEventSink>>,
    demote: Option<Demotion>,
    limit: usize,
    size: usize,
    clock: u64,
    sequence: u64,
    /// Unique payload bytes admitted so far; measures budget turnover.
    admitted_bytes: u64,
    /// Payload capacities are immutable: only record membership changes it.
    retained_payload_bytes: Cell<Option<usize>>,
    _metadata: ResourceCharge,
}

impl RetentionPolicy {
    pub const RECORD_LIMIT: usize = 128;

    pub fn new(
        ledger: &ResourceLedger,
        index: PrefixIndex,
        sink: Option<Arc<dyn RetentionEventSink>>,
        record_limit: usize,
    ) -> Result<Self> {
        if record_limit == 0 || record_limit > Self::RECORD_LIMIT {
            return Err(Error::InvalidArgument("invalid retention record limit"));
        }
        let metadata = ledger
            .reserve(
                ResourceCategory::Metadata,
                std::mem::size_of::<Self>() + Self::RECORD_LIMIT * std::mem::size_of::<Record>(),
            )?
            .convert()?;
        Ok(Self {
            records: (0..record_limit).map(|_| Record::default()).collect(),
            index,
            ledger: ledger.clone(),
            sink,
            demote: None,
            limit: record_limit,
            size: 0,
            clock: 0,
            sequence: 0,
            admitted_bytes: 0,
            retained_payload_bytes: Cell::new(None),
            _metadata: metadata,
        })
    }

    pub fn index(&self) -> &PrefixIndex {
        &self.index
    }

    pub fn index_mut(&mut self) -> &mut PrefixIndex {
        &mut self.index
    }

    pub fn size(&self) -> usize {
        self.size
    }

    fn checkpoint(&self, i: usize) -> &Checkpoint {
        self.records[i].checkpoint.as_deref().expect("an occupied retention record")
    }

    fn find(&self, id: CheckpointId) -> usize {
        (0..self.limit)
            .find(|&i| self.records[i].checkpoint.as_ref().is_some_and(|c| c.id() == id))
            .unwrap_or(self.limit)
    }

    fn branch(&self, candidate: usize) -> bool {
        let e = &self.records[candidate];
        if e.forked {
            // A shared fallback can precede the actual divergence by
            // hundreds of tokens; its immediate next token then agrees on
            // both branches. The recorded prefix relation protects it while
            // both branches live.
            let mut deepest = self.limit;
            for i in 0..self.limit {
                if !e.below.get(i)
                    || self.records[i].checkpoint.is_none()
                    || !continuation(self.records[i].purpose)
                {
                    continue;
                }
                if deepest == self.limit || self.records[deepest].below.get(i) {
                    deepest = i;
                } else if !self.records[i].below.get(deepest) {
                    return true;
                }
            }
        }
        if !continuation(e.purpose) {
            return false;
        }
        let boundary = self.checkpoint(candidate).boundary() as usize;
        let mut learned = e.purpose == RetentionPurpose::BranchPoint;
        let mut next: Option<Token> = None;
        for (i, peer) in self.records.iter().enumerate() {
            // Relations come from the immutable compatibility/input/prefix
            // relation; erasure removes their bits.
            let Some(peer_checkpoint) = &peer.checkpoint else {
                continue;
            };
            if !e.below.get(i) || !continuation(peer.purpose) {
                continue;
            }
            if peer.purpose == RetentionPurpose::BranchPoint {
                learned = false;
            }
            let token = peer_checkpoint.tokens()[boundary];
            if next.is_some_and(|next| next != token) {
                return true;
            }
            next = Some(token);
        }
        learned
    }

    fn covers(e: &Checkpoint, r: &RetentionRequest<'_>) -> bool {
        e.compatibility()[..] == r.compatibility[..]
            && e.input()[..] == r.input[..]
            && (e.boundary() as usize) < r.tokens.len()
            && prefix(e.tokens(), r.tokens)
    }

    fn priority(&self, candidate: usize, incoming: Option<&RetentionRequest<'_>>) -> u32 {
        let e = &self.records[candidate];
        let checkpoint = self.checkpoint(candidate);
        if self.branch(candidate) {
            return 3;
        }
        // Before its first restore a generated copy is speculative extra
        // state: prompt captures reclaim it before an exact retry
        // checkpoint.
        if checkpoint.purpose() == CheckpointPurpose::Generated && !e.frontier_used && !e.forked {
            return 0;
        }
        if let Some(incoming) = incoming
            && continuation(incoming.purpose)
            && Self::covers(checkpoint, incoming)
        {
            return match e.purpose {
                RetentionPurpose::Retry => 0,
                RetentionPurpose::History => 1,
                _ => 2,
            };
        }
        // An exact prompt that was actually restored is no longer a
        // disposable retry copy: unrelated cold retries must not evict it
        // because its earlier stable prefix is also retained. Advancing the
        // same history above still replaces it; the protection ages by
        // bytes. A warm turn marks its new copy reused too, but only a
        // restore (`touch`) sets `frontier_used`: an unrestored copy still
        // yields to its stable boundary, which the conversation's next turn
        // resumes from (Gufo #1938).
        if e.purpose == RetentionPurpose::Retry
            && e.frontier_used
            && e.reused_at()
                .is_some_and(|at| self.admitted_bytes - at < self.ledger.limits().ram_bytes as u64)
        {
            return 3;
        }
        for (i, peer) in self.records.iter().enumerate() {
            let Some(peer_checkpoint) = &peer.checkpoint else {
                continue;
            };
            if i == candidate || !continuation(peer.purpose) {
                continue;
            }
            if continuation(e.purpose) {
                if e.below.get(i) {
                    return 2;
                }
                continue;
            }
            if peer_checkpoint.compatibility() != checkpoint.compatibility()
                || peer_checkpoint.input() != checkpoint.input()
            {
                continue;
            }
            if e.purpose == RetentionPurpose::Retry
                && peer_checkpoint.boundary() <= e.stable
                && prefix(peer_checkpoint.tokens(), checkpoint.tokens())
            {
                return 0;
            }
            if e.purpose == RetentionPurpose::History
                && prefix(checkpoint.tokens(), peer_checkpoint.tokens())
            {
                return 1;
            }
        }
        3
    }

    fn related(&self, root: usize, peer: usize) -> bool {
        let a = self.checkpoint(root);
        let b = self.checkpoint(peer);
        // The boundaries first: of a pair's two directions, at most one
        // compares identities.
        root != peer
            && a.boundary() < b.boundary()
            && a.compatibility() == b.compatibility()
            && a.input() == b.input()
            && prefix(a.tokens(), b.tokens())
    }

    fn relate(&mut self, added: usize) {
        let mut parent = self.limit;
        for j in 0..self.limit {
            if j == added || self.records[j].checkpoint.is_none() {
                continue;
            }
            if self.related(added, j) {
                self.records[added].below.set(j);
            } else if self.related(j, added) {
                self.records[j].below.set(added);
                if parent == self.limit
                    || self.checkpoint(j).boundary() > self.checkpoint(parent).boundary()
                {
                    parent = j;
                }
            }
        }
        // The deepest retained prefix forks when another record extends it
        // apart from this one; no deeper record can be prefix to both.
        if parent != self.limit {
            for j in 0..self.limit {
                if j != added
                    && self.records[parent].below.get(j)
                    && !self.records[added].below.get(j)
                    && !self.records[j].below.get(added)
                {
                    self.records[parent].forked = true;
                }
            }
        }
    }

    /// Reused within one turnover of the RAM budget.
    fn fresh(&self, record: &Record, turnover: u64) -> bool {
        record.reused_at().is_some_and(|at| self.admitted_bytes - at < turnover)
    }

    /// Used or admitted within the grace window a cheap conversation keeps
    /// its recency for.
    fn young(&self, record: &Record, turnover: u64) -> bool {
        self.admitted_bytes - record.used_bytes < turnover / CHEAP_GRACE
    }

    /// Whether a record's fixed state costs more than eight times the rows
    /// it restores: a short checkpoint, cheap to prefill again.
    fn small(&self, record: &Record) -> bool {
        let Some(checkpoint) = &record.checkpoint else {
            return false;
        };
        let (mut rows, mut state) = (0usize, 0usize);
        for c in checkpoint.components() {
            match c.descriptor.kind {
                ComponentKind::PrivateState => state += c.descriptor.state_bytes,
                // A window is a fixed cost per checkpoint, like private state.
                ComponentKind::WindowRows => {
                    state += (c.position.valid_rows
                        - first_chunk_row(&c.descriptor, c.position.valid_rows))
                        as usize
                        * c.descriptor.row_bytes;
                }
                ComponentKind::AppendRows => {
                    rows += c.position.valid_rows as usize * c.descriptor.row_bytes
                }
            }
        }
        rows * 8 < state
    }

    /// A conversation's recency: its own last use or that of its newest
    /// retained descendant.
    fn recency_of(&self, record: &Record) -> u64 {
        (0..self.limit)
            .filter(|&j| record.below.get(j))
            .map(|j| self.records[j].last_used)
            .fold(record.last_used, u64::max)
    }

    /// Whether a cheap, unreused checkpoint is still within its grace
    /// window: it or a retained descendant was used or admitted lately.
    fn graced(&self, record: &Record, turnover: u64) -> bool {
        self.young(record, turnover)
            || (0..self.limit)
                .any(|j| record.below.get(j) && self.young(&self.records[j], turnover))
    }

    fn pressure_order(&self, i: usize, r: &RetentionRequest<'_>, priority: u32) -> [u64; 6] {
        let e = &self.records[i];
        let checkpoint = self.checkpoint(i);
        if priority == 0 {
            let used =
                u64::from(checkpoint.purpose() != CheckpointPurpose::Generated || e.frontier_used);
            return [0, used, e.last_used, 0, 0, 0];
        }
        // A short prompt is cheap to prefill again. Once reused it competes
        // by recency with unreused conversations instead. A shared
        // system/tools prefix of the incoming prompt is not cheap either:
        // removing it to admit the new conversation leaves the next one with
        // no checkpoint at the prefix they share (tool-agent peers).
        let turnover = self.ledger.limits().ram_bytes as u64;
        // Compares tokens: callers test it last.
        let shared_prefix =
            |x: &Record| x.checkpoint.as_deref().is_some_and(|c| Self::covers(c, r));
        // A new short conversation keeps its recency for a sixteenth of the
        // budget: otherwise the next unrelated request evicts it ahead of
        // stale ones, and its follow-up misses. Older ones still give way
        // before deep idle ones.
        let cheap = self.small(e) && !shared_prefix(e);
        if cheap && !self.fresh(e, turnover) && !self.graced(e, turnover) {
            return [1, 0, e.last_used, 0, 0, 0];
        }
        let mut rooted = false;
        let mut reused = self.fresh(e, turnover);
        let mut ever_reused = e.turn_reused;
        let recency = self.recency_of(e);
        let covered = e.below.any();
        for j in 0..self.limit {
            if e.below.get(j) {
                reused |= self.fresh(&self.records[j], turnover);
                ever_reused |= self.records[j].turn_reused;
            }
            rooted |= self.records[j].below.get(i);
        }
        let fork = e.forked || self.branch(i);
        // Shared boundaries outlive the leaves that extend them: forks, and
        // the shallowest history boundary, which other prompts may reach.
        let shared = fork
            || (covered
                && !rooted
                && matches!(e.purpose, RetentionPurpose::History | RetentionPurpose::BranchPoint));
        let depth = u64::MAX - checkpoint.boundary();
        let durable = u64::from(!self.index.is_durable(e.entry));
        if reused && !cheap {
            // Count turns, not captures: the prompt, stable and generated
            // checkpoints of one request must not age its predecessor
            // several times. The two newest covered turns outlive older
            // covered history under pressure.
            let mut turns = [0u64; 3];
            let mut count = 0;
            for j in 0..self.limit {
                if count == 3 {
                    break;
                }
                let peer = &self.records[j];
                if !e.below.get(j)
                    || !continuation(peer.purpose)
                    || peer.turn <= e.turn
                    || turns[..count].contains(&peer.turn)
                {
                    continue;
                }
                turns[count] = peer.turn;
                count += 1;
            }
            return [
                3,
                durable,
                if fork {
                    3
                } else if covered {
                    u64::from(count < 3)
                } else {
                    2
                },
                recency,
                depth,
                0,
            ];
        }
        // The grace protects a short checkpoint against other short
        // checkpoints and deep conversations no turn continued from cache,
        // never against a deep one a turn did: its next turn would prefill
        // the whole history again (Gufo #1938). A restore alone (`touch`),
        // such as of a shared system prompt that another conversation starts
        // from, does not count. Such a conversation keeps at least the
        // recency of the newest graced short checkpoint, and outlives it on
        // equal recency. Its own recency still orders it against other
        // lifted ones, so they leave least recently used first, not deepest
        // first.
        let mut order = 2 * recency;
        if !cheap && ever_reused {
            for (j, peer) in self.records.iter().enumerate() {
                if j != i
                    && peer.checkpoint.is_some()
                    && self.small(peer)
                    && !self.fresh(peer, turnover)
                    && self.graced(peer, turnover)
                    && !shared_prefix(peer)
                {
                    order = order.max(2 * self.recency_of(peer) + 1);
                }
            }
        }
        [
            2,
            durable,
            order,
            recency,
            if shared {
                2
            } else if covered {
                0
            } else {
                1
            },
            depth,
        ]
    }

    fn unique_bytes(&self, i: usize) -> usize {
        let components = self.checkpoint(i).components();
        let mut total = 0;
        for (k, c) in components.iter().enumerate() {
            if let Some(private) = &c.private_state {
                total += private.bytes();
            }
            if let Some(tail) = &c.tail {
                total += tail.bytes();
            }
            // Admission age uses the longest shared-run estimate, from the
            // first row both retain.
            let first = first_chunk(c);
            let (mut shared_begin, mut shared_end) = (0, 0);
            for j in 0..self.limit {
                let Some(other) = &self.records[j].checkpoint else {
                    continue;
                };
                if j == i {
                    continue;
                }
                let peers = other.components();
                let Some(peer) = peers.get(k).filter(|p| p.descriptor.id == c.descriptor.id) else {
                    continue;
                };
                let peer_first = first_chunk(peer);
                let start = first.max(peer_first);
                let (own, theirs) = (start - first, start - peer_first);
                let mut n = 0;
                while own + n < c.chunks.len()
                    && theirs + n < peer.chunks.len()
                    && c.chunks[own + n].same_chunk(&peer.chunks[theirs + n])
                {
                    n += 1;
                }
                if n > shared_end - shared_begin {
                    shared_begin = own;
                    shared_end = own + n;
                }
            }
            for (n, chunk) in c.chunks.iter().enumerate() {
                if n < shared_begin || n >= shared_end {
                    total += chunk.storage().bytes();
                }
            }
        }
        total
    }

    fn unique_payload_bytes(&self, i: usize) -> usize {
        struct Peer<'a> {
            component: &'a CheckpointComponent,
            first: usize,
            end: usize,
        }
        let mut total = 0;
        for (k, c) in self.checkpoint(i).components().iter().enumerate() {
            if let Some(private) = &c.private_state {
                total += private.bytes();
            }
            if let Some(tail) = &c.tail {
                total += tail.bytes();
            }
            if c.chunks.is_empty() {
                continue;
            }
            let mut peers: Vec<Peer<'_>> = Vec::new();
            for j in 0..self.limit {
                let Some(other) = &self.records[j].checkpoint else {
                    continue;
                };
                if j == i {
                    continue;
                }
                // One adapter lists components in the same order everywhere.
                let others = other.components();
                let peer = others
                    .get(k)
                    .filter(|p| p.descriptor.id == c.descriptor.id)
                    .or_else(|| others.iter().find(|p| p.descriptor.id == c.descriptor.id));
                if let Some(peer) = peer.filter(|p| !p.chunks.is_empty()) {
                    let first = first_chunk(peer);
                    peers.push(Peer { component: peer, first, end: first + peer.chunks.len() });
                }
            }
            // Deepest peers first; the peer that held the previous chunk is
            // tried before the rest, since shared rows come in runs.
            peers.sort_by_key(|peer| std::cmp::Reverse(peer.end));
            let holds =
                |peer: &Peer<'_>, chunk: &crate::checkpoint::CheckpointChunk, row: usize| {
                    row >= peer.first
                        && row < peer.end
                        && chunk.same_chunk(&peer.component.chunks[row - peer.first])
                };
            let first = first_chunk(c);
            let mut previous = peers.len();
            for (n, chunk) in c.chunks.iter().enumerate() {
                let row = first + n;
                let mut shared = previous < peers.len() && holds(&peers[previous], chunk, row);
                let mut j = 0;
                while !shared && j < peers.len() && peers[j].end > row {
                    if holds(&peers[j], chunk, row) {
                        shared = true;
                        previous = j;
                    }
                    j += 1;
                }
                if !shared {
                    total += chunk.storage().bytes();
                }
            }
        }
        total
    }

    /// A disk job pins every payload of the checkpoint it writes, including
    /// the private state; removal would free nothing until the write ends.
    fn persisting(&self, i: usize) -> bool {
        self.checkpoint(i)
            .components()
            .iter()
            .find_map(|c| c.private_state.as_ref())
            .is_some_and(|private| private.persistence_pinned())
    }

    fn protected(&self, r: &RetentionRequest<'_>, i: usize) -> bool {
        r.protected_checkpoints.contains(&self.checkpoint(i).id())
    }

    fn victim(&self, r: &RetentionRequest<'_>, record_pressure: bool) -> usize {
        let limit = self.limit;
        let source = self.find(r.source);
        // Records and the request do not change during selection: memoize
        // ranks.
        let priorities: Vec<Cell<Option<u32>>> = (0..limit).map(|_| Cell::new(None)).collect();
        let priority = |i: usize| {
            if let Some(value) = priorities[i].get() {
                return value;
            }
            let value = self.priority(i, Some(r));
            priorities[i].set(Some(value));
            value
        };
        let record_order = |i: usize| {
            let level = priority(i);
            let generated =
                level == 0 && self.checkpoint(i).purpose() == CheckpointPurpose::Generated;
            [u64::from(level), u64::from(!generated), self.records[i].last_used]
        };
        // An unchanged retry's full-prompt copy may replace the checkpoint
        // it was restored from when only the assistant framing separates
        // them.
        const RETRY_FRAMING: Rows = 64;
        let tokens = r.tokens.len() as Rows;
        let resumed_tail = r.reused
            && r.reused_tokens != 0
            && r.reused_tokens <= tokens
            && tokens - r.reused_tokens <= RETRY_FRAMING;
        let reused_source = !record_pressure
            && r.purpose == RetentionPurpose::Retry
            && r.reused
            && !resumed_tail
            && source != limit
            && self.checkpoint(source).boundary() <= r.reused_tokens
            && prefix(self.checkpoint(source).tokens(), r.tokens);
        let replaces_source = !record_pressure
            && r.purpose == RetentionPurpose::Retry
            && source != limit
            && !self.branch(source)
            && !self.persisting(source)
            && !self.protected(r, source)
            && Self::covers(self.checkpoint(source), r)
            && tokens - self.checkpoint(source).boundary() <= RETRY_FRAMING;
        let eligible = |i: usize| {
            // Byte admission for an edit boundary must not starve behind
            // last copies of older families. A short resumed tail may also
            // replace other conversations' covered history to keep its
            // complete retry state.
            // Retry admission still protects last copies, forks and current
            // edit boundaries. Cold retries and record pressure keep their
            // existing limits.
            let maximum = if !record_pressure && r.purpose == RetentionPurpose::History {
                3
            } else if !record_pressure && r.purpose == RetentionPurpose::Retry && resumed_tail {
                2
            } else {
                max_rank(r.purpose)
            };
            if self.records[i].checkpoint.is_none() || self.persisting(i) || self.protected(r, i) {
                return false;
            }
            let level = priority(i);
            if r.optional_frontier
                && (self.checkpoint(i).purpose() != CheckpointPurpose::Generated
                    || self.records[i].frontier_used
                    || self.records[i].forked
                    || self.branch(i))
            {
                return false;
            }
            let checkpoint = self.checkpoint(i);
            // A short resumed tail's copy saves at most the retry framing,
            // which the stable boundary it resumed from already restores. Its
            // own conversation's history below that boundary is what an edit
            // of the last turn resumes from, so the copy never displaces it;
            // only last-resort rank-0 copies.
            if resumed_tail
                && r.purpose == RetentionPurpose::Retry
                && level > 0
                && checkpoint.compatibility()[..] == r.compatibility[..]
                && checkpoint.input()[..] == r.input[..]
                && checkpoint.boundary() <= r.reused_tokens
                && prefix(checkpoint.tokens(), r.tokens)
            {
                return false;
            }
            if level <= maximum {
                return true;
            }
            !record_pressure
                && r.purpose == RetentionPurpose::Retry
                && r.reused
                && r.reused_tokens != 0
                && r.reused_tokens <= tokens
                && level <= 2
                && checkpoint.boundary() <= r.reused_tokens
                && checkpoint.compatibility()[..] == r.compatibility[..]
                && checkpoint.input()[..] == r.input[..]
                && if reused_source {
                    i == source || self.records[i].below.get(source)
                } else {
                    prefix(checkpoint.tokens(), r.tokens)
                }
        };
        // Full-record publication first replaces an incompatible edited tail
        // of the leased source's family.
        if record_pressure && source != limit && prefix(self.checkpoint(source).tokens(), r.tokens)
        {
            let mut tail = limit;
            for i in 0..limit {
                if i == source || !eligible(i) {
                    continue;
                }
                let e = self.checkpoint(i);
                if e.compatibility()[..] == r.compatibility[..]
                    && e.input()[..] == r.input[..]
                    && e.boundary() > self.checkpoint(source).boundary()
                    && !prefix(e.tokens(), r.tokens)
                    && prefix(self.checkpoint(source).tokens(), e.tokens())
                    && (tail == limit || self.records[i].last_used < self.records[tail].last_used)
                {
                    tail = i;
                }
            }
            if tail != limit {
                return tail;
            }
        }
        // Record capacity is not byte capacity: a model with small
        // checkpoints can fill every record long before byte pressure. An
        // optional copy may then displace a conversation that it and its
        // retained descendants have not used within one turnover of the
        // record table, after every rank-eligible record (#1104).
        let stale = |i: usize| {
            if !record_pressure
                || continuation(r.purpose)
                || eligible(i)
                || self.records[i].checkpoint.is_none()
                || self.persisting(i)
                || self.protected(r, i)
            {
                return false;
            }
            let mut recency = self.records[i].last_used;
            for j in 0..limit {
                if self.records[i].below.get(j) {
                    recency = recency.max(self.records[j].last_used);
                }
            }
            self.clock - recency >= limit as u64
        };
        let mut target = limit;
        let mut order = [0u64; 6];
        // Byte pressure may select a last copy while covered records remain.
        // The redundant source still advances only when every candidate is a
        // last copy.
        let mut lowest = 3;
        for i in 0..limit {
            if (!eligible(i) && !stale(i)) || i == source {
                continue;
            }
            if !record_pressure {
                lowest = lowest.min(priority(i));
                let candidate = self.pressure_order(i, r, priority(i));
                if target == limit || candidate < order {
                    target = i;
                    order = candidate;
                }
            } else if target == limit || record_order(i) < record_order(target) {
                target = i;
            }
        }
        // A disk-only capture supersedes the RAM records its tokens extend
        // that already have a disk copy: the next turn restores the deeper
        // disk checkpoint, and any other prompt that reaches one of them
        // still restores it from disk. Take the shallowest of those, which
        // saves the least prefill, before another conversation's last copy,
        // but after disposable rank-0 copies. A record with no disk copy
        // keeps the plain order: it may be a shared system/tools root that
        // the next conversation needs, or another conversation's leaf that
        // this one extends, and evicting it would demote it, pinning its
        // backing until the write ends. Forks and branch points serve other
        // continuations and are not taken; the caller protects the source
        // and this turn's edit boundaries.
        if r.supersedes_prefixes && !record_pressure && (target == limit || priority(target) != 0) {
            let mut superseded = limit;
            for i in 0..limit {
                if i == source
                    || !eligible(i)
                    || self.records[i].forked
                    || self.branch(i)
                    || self.records[i].purpose == RetentionPurpose::BranchPoint
                {
                    continue;
                }
                let checkpoint = self.checkpoint(i);
                if checkpoint.compatibility()[..] != r.compatibility[..]
                    || checkpoint.input()[..] != r.input[..]
                    || checkpoint.boundary() >= tokens
                    || !prefix(checkpoint.tokens(), r.tokens)
                    || !self.index.has_durable_copy(checkpoint)
                {
                    continue;
                }
                if superseded == limit
                    || checkpoint.boundary() < self.checkpoint(superseded).boundary()
                    || (checkpoint.boundary() == self.checkpoint(superseded).boundary()
                        && self.records[i].last_used < self.records[superseded].last_used)
                {
                    superseded = i;
                }
            }
            if superseded != limit {
                return superseded;
            }
        }
        if target == limit && replaces_source {
            return source;
        }
        // `preserve_source` protects byte admission while capture is
        // incomplete. At full-record publication, advance a redundant source
        // before another family's last copy regardless of that flag.
        if (record_pressure || !r.preserve_source)
            && source != limit
            && eligible(source)
            && continuation(r.purpose)
            && priority(source) < 3
            && Self::covers(self.checkpoint(source), r)
            && (target == limit || (if record_pressure { priority(target) } else { lowest }) == 3)
        {
            return source;
        }
        if target == limit
            && source != limit
            && eligible(source)
            && ((!record_pressure && !r.preserve_source)
                || (record_pressure && limit == 1 && continuation(r.purpose)))
        {
            return source;
        }
        target
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        action: RetentionAction,
        reason: RetentionReason,
        checkpoint: CheckpointId,
        boundary: Rows,
        purpose: RetentionPurpose,
        rank: u32,
        last_used: u64,
        freed: usize,
    ) {
        self.sequence += 1;
        let event = RetentionEvent {
            sequence: self.sequence,
            action,
            reason,
            checkpoint,
            boundary,
            purpose,
            rank,
            last_used,
            unique_bytes_freed: freed,
            retained_records: self.size,
            ledger_bytes: self.ledger.snapshot().total_bytes,
            retained_payload_bytes: self.retained_payload_bytes(),
        };
        if let Some(sink) = &self.sink {
            sink.emit(&event);
        }
    }

    fn erase(&mut self, i: usize, reason: RetentionReason, rank: u32) {
        let unique = if self.retained_payload_bytes.get().is_some() {
            self.unique_payload_bytes(i)
        } else {
            0
        };
        let before = self.ledger.snapshot().total_bytes;
        if self.demote.is_some()
            && matches!(reason, RetentionReason::ByteCapacity | RetentionReason::RecordCapacity)
            && self.records[i].persistable
            && let Some(checkpoint) = self.records[i].checkpoint.clone()
            && !self.is_unused_frontier(checkpoint.id())
            && !self.index.is_durable(self.records[i].entry)
            && let Some(demote) = self.demote.as_mut()
        {
            // Demotion is optional; pressure still releases the record.
            demote(checkpoint, &self.index);
        }
        let record = std::mem::take(&mut self.records[i]);
        let (id, boundary) = record
            .checkpoint
            .as_ref()
            .map_or((CheckpointId::default(), 0), |c| (c.id(), c.boundary()));
        self.index.drop_resident(record.entry);
        drop(record.checkpoint);
        for peer in &mut self.records {
            peer.below.reset(i);
        }
        self.size -= 1;
        if let Some(total) = self.retained_payload_bytes.get() {
            self.retained_payload_bytes.set(Some(total - unique));
        }
        let after = self.ledger.snapshot().total_bytes;
        self.emit(
            RetentionAction::Removed,
            reason,
            id,
            boundary,
            record.purpose,
            rank,
            record.last_used,
            before.saturating_sub(after),
        );
    }

    /// Reclaims one eligible record for a caller that captures outside its
    /// index lock; the caller retries the same frozen frontier before
    /// publication.
    pub fn reclaim(&mut self, r: &RetentionRequest<'_>) -> bool {
        if r.new_payload_bytes > self.ledger.limits().ram_bytes {
            return false;
        }
        let victim = self.victim(r, false);
        if victim == self.limit {
            return false;
        }
        let rank = self.priority(victim, Some(r));
        self.erase(victim, RetentionReason::ByteCapacity, rank);
        true
    }

    fn refuse(
        &mut self,
        r: &RetentionRequest<'_>,
        purpose: RetentionPurpose,
        reason: RetentionReason,
    ) -> bool {
        self.emit(
            RetentionAction::Refused,
            reason,
            CheckpointId::default(),
            r.tokens.len() as Rows,
            purpose,
            max_rank(purpose),
            0,
            0,
        );
        false
    }

    /// Reclaims after a capacity failure of the capture at the same
    /// boundary; false when nothing is eligible.
    fn reclaim_for(&mut self, r: &RetentionRequest<'_>, exact: usize) -> Option<()> {
        let limit = self.limit;
        let target = match self.records.get(exact).and_then(|e| e.checkpoint.as_ref()) {
            Some(checkpoint)
                if (checkpoint.id() != r.source || !r.preserve_source)
                    && !r.protected_checkpoints.contains(&checkpoint.id()) =>
            {
                exact
            }
            _ => self.victim(r, false),
        };
        if target == limit {
            return None;
        }
        let rank = self.priority(target, Some(r));
        let reason = if target == exact {
            RetentionReason::ExactReplacement
        } else {
            RetentionReason::ByteCapacity
        };
        self.erase(target, reason, rank);
        Some(())
    }

    /// Captures and retains a checkpoint. `capture` reserves through the
    /// ledger BEFORE allocating or copying and completes every transfer
    /// before returning. [`Error::Exhausted`] permits rank-eligible eviction
    /// and a retry at the SAME execution boundary; other errors refuse.
    pub fn admit(
        &mut self,
        r: &RetentionRequest<'_>,
        capture: &mut dyn FnMut() -> Result<Arc<Checkpoint>>,
    ) -> bool {
        let limit = self.limit;
        let mut purpose = r.purpose;
        if r.stop.stop_requested() {
            return self.refuse(r, purpose, RetentionReason::Cancelled);
        }
        if r.tokens.is_empty() || r.stable > r.tokens.len() as Rows {
            return self.refuse(r, purpose, RetentionReason::Invalid);
        }
        let limits = self.ledger.limits();
        if r.new_payload_bytes > limits.total_bytes || r.new_payload_bytes > limits.ram_bytes {
            return self.refuse(r, purpose, RetentionReason::ByteCapacity);
        }
        // Nothing changes the records between the record guards and the
        // first full-table eviction below unless a reclaim intervenes, so
        // one selection serves them all: on a full table it is the O(n²)
        // part of an admission.
        let mut record_victim = None;
        // The optional-role record guard precedes the exact-match search.
        if self.size == limit && !continuation(r.purpose) {
            let victim = self.victim(r, true);
            if victim == limit {
                return self.refuse(r, purpose, RetentionReason::RecordCapacity);
            }
            record_victim = Some(victim);
        }
        // Exact replacement keeps explicit and inferred branch status even
        // if capture later needs space.
        let mut exact = limit;
        for i in 0..limit {
            let Some(e) = &self.records[i].checkpoint else {
                continue;
            };
            if e.compatibility()[..] == r.compatibility[..]
                && e.input()[..] == r.input[..]
                && e.tokens() == r.tokens
            {
                exact = i;
                if self.records[i].purpose == RetentionPurpose::BranchPoint || self.branch(i) {
                    purpose = RetentionPurpose::BranchPoint;
                }
                break;
            }
        }
        if exact == limit && self.size == limit {
            let victim = record_victim.unwrap_or_else(|| self.victim(r, true));
            if victim == limit {
                return self.refuse(r, purpose, RetentionReason::RecordCapacity);
            }
            record_victim = Some(victim);
        }
        // An exact replacement keeps its conversation's reuse.
        let mut reused_at = None;
        let mut frontier_used = false;
        let mut turn_reused = false;
        if exact != limit {
            reused_at = self.records[exact].reused_at();
            frontier_used = self.records[exact].frontier_used;
            turn_reused = self.records[exact].turn_reused;
        }
        loop {
            if r.stop.stop_requested() {
                return self.refuse(r, purpose, RetentionReason::Cancelled);
            }
            let checkpoint = match capture() {
                Ok(checkpoint) => checkpoint,
                Err(error) if error.is_exhausted() => {
                    record_victim = None;
                    if self.reclaim_for(r, exact).is_none() {
                        return self.refuse(r, purpose, RetentionReason::ByteCapacity);
                    }
                    continue;
                }
                Err(_) => return self.refuse(r, purpose, RetentionReason::CaptureFailure),
            };
            if !self.index.is_resident_coherent(&checkpoint)
                || checkpoint.compatibility()[..] != r.compatibility[..]
                || checkpoint.input()[..] != r.input[..]
                || checkpoint.tokens() != r.tokens
            {
                drop(checkpoint);
                return self.refuse(r, purpose, RetentionReason::Invalid);
            }
            if r.stop.stop_requested() {
                drop(checkpoint);
                return self.refuse(r, purpose, RetentionReason::Cancelled);
            }
            let available = checkpoint
                .components()
                .iter()
                .map(|c| ComponentAvailability {
                    id: c.descriptor.id,
                    resident: true,
                    durable: false,
                })
                .collect();
            let entry = match self.index.insert_checkpoint(checkpoint.clone(), available, r.stable)
            {
                Ok(entry) => entry,
                Err(error) if error.is_exhausted() => {
                    drop(checkpoint);
                    record_victim = None;
                    if self.reclaim_for(r, exact).is_none() {
                        return self.refuse(r, purpose, RetentionReason::ByteCapacity);
                    }
                    continue;
                }
                Err(_) => {
                    drop(checkpoint);
                    return self.refuse(r, purpose, RetentionReason::CaptureFailure);
                }
            };
            if exact != limit && self.records[exact].checkpoint.is_some() {
                reused_at = self.records[exact].reused_at();
                frontier_used = self.records[exact].frontier_used;
                turn_reused = self.records[exact].turn_reused;
                let rank = self.priority(exact, Some(r));
                self.erase(exact, RetentionReason::ExactReplacement, rank);
            } else if self.size == limit {
                let victim = record_victim.take().unwrap_or_else(|| self.victim(r, true));
                if victim == limit {
                    self.index.erase(entry);
                    drop(checkpoint);
                    return self.refuse(r, purpose, RetentionReason::RecordCapacity);
                }
                let source = self.find(r.source);
                let edited = source != limit
                    && !prefix(self.checkpoint(victim).tokens(), r.tokens)
                    && prefix(self.checkpoint(source).tokens(), self.checkpoint(victim).tokens());
                let rank = self.priority(victim, Some(r));
                let reason = if edited {
                    RetentionReason::EditedTail
                } else {
                    RetentionReason::RecordCapacity
                };
                self.erase(victim, reason, rank);
            }
            let target = (0..limit)
                .find(|&i| self.records[i].checkpoint.is_none())
                .expect("a free retention record after eviction");
            self.clock += 1;
            self.records[target] = Record {
                checkpoint: Some(checkpoint),
                entry,
                purpose,
                stable: r.stable,
                last_used: self.clock,
                persistable: r.persistable,
                // A checkpoint at the frontier this turn restored was used
                // by that restore, also when it came from disk, which no RAM
                // touch records (Gufo #1938).
                frontier_used: frontier_used
                    || (r.reused && r.reused_tokens as usize == r.tokens.len()),
                turn_reused: turn_reused || r.reused,
                turn: if r.turn != 0 { r.turn } else { self.clock },
                ..Record::default()
            };
            self.size += 1;
            // Keep each event's exact total without recounting every
            // retained checkpoint after each eviction or insertion.
            if let Some(total) = self.retained_payload_bytes.get() {
                self.retained_payload_bytes.set(Some(total + self.unique_payload_bytes(target)));
            }
            self.admitted_bytes += self.unique_bytes(target) as u64;
            self.records[target].used_bytes = self.admitted_bytes;
            self.relate(target);
            if let Some(at) = if r.reused { Some(self.admitted_bytes) } else { reused_at } {
                self.records[target].set_reused_at(at);
            }
            let (id, boundary, last_used) = {
                let e = &self.records[target];
                let checkpoint = self.checkpoint(target);
                (checkpoint.id(), checkpoint.boundary(), e.last_used)
            };
            let rank = self.priority(target, None);
            self.emit(
                RetentionAction::Admitted,
                RetentionReason::Captured,
                id,
                boundary,
                purpose,
                rank,
                last_used,
                0,
            );
            return true;
        }
    }

    /// Unique payload capacity of the retained checkpoints, each shared
    /// chunk counted once.
    pub fn retained_payload_bytes(&self) -> usize {
        if let Some(total) = self.retained_payload_bytes.get() {
            return total;
        }
        let mut total = 0;
        for i in 0..self.limit {
            let Some(checkpoint) = &self.records[i].checkpoint else {
                continue;
            };
            for c in checkpoint.components() {
                if let Some(private) = &c.private_state {
                    total += private.bytes();
                }
                if let Some(tail) = &c.tail {
                    total += tail.bytes();
                }
                if c.chunks.is_empty() {
                    continue;
                }
                // Count a component across all retained checkpoints once.
                // Sharing need not be a prefix: a reader can keep a later
                // chunk alive while earlier chunks are recreated.
                let counted = (0..i).any(|earlier| {
                    self.records[earlier].checkpoint.as_ref().is_some_and(|peer| {
                        peer.components()
                            .iter()
                            .any(|p| p.descriptor.id == c.descriptor.id && !p.chunks.is_empty())
                    })
                });
                if counted {
                    continue;
                }
                let mut peers: Vec<&CheckpointComponent> = Vec::new();
                let (mut first, mut rows) = (usize::MAX, 0);
                for j in i..self.limit {
                    let Some(other) = &self.records[j].checkpoint else {
                        continue;
                    };
                    if let Some(peer) =
                        other.components().iter().find(|p| p.descriptor.id == c.descriptor.id)
                    {
                        peers.push(peer);
                        first = first.min(first_chunk(peer));
                        rows = rows.max(first_chunk(peer) + peer.chunks.len());
                    }
                }
                for n in first..rows {
                    let mut seen: Vec<&crate::checkpoint::CheckpointChunk> = Vec::new();
                    for peer in &peers {
                        let peer_first = first_chunk(peer);
                        if n < peer_first || peer.chunks.len() <= n - peer_first {
                            continue;
                        }
                        let chunk = &peer.chunks[n - peer_first];
                        if !seen.iter().any(|previous| chunk.same_chunk(previous)) {
                            seen.push(chunk);
                            total += chunk.storage().bytes();
                        }
                    }
                }
            }
        }
        self.retained_payload_bytes.set(Some(total));
        total
    }

    /// Installs the demotion called before pressure removes a RAM-only
    /// record (under the caller's serialization).
    pub fn set_demotion(&mut self, demote: Option<Demotion>) {
        self.demote = demote;
    }

    /// Whether `id` is a retained generated copy never restored, neither
    /// forked nor a branch point.
    pub fn is_unused_frontier(&self, id: CheckpointId) -> bool {
        let i = self.find(id);
        i != self.limit
            && self.checkpoint(i).purpose() == CheckpointPurpose::Generated
            && !self.records[i].frontier_used
            && !self.records[i].forked
            && !self.branch(i)
    }

    /// Records a successful use.
    pub fn touch(&mut self, id: CheckpointId) -> Result<()> {
        let i = self.find(id);
        if i == self.limit {
            return Err(Error::InvalidArgument("unknown retained checkpoint"));
        }
        self.clock += 1;
        let clock = self.clock;
        let admitted = self.admitted_bytes;
        let e = &mut self.records[i];
        e.last_used = clock;
        e.frontier_used = true;
        e.set_reused_at(admitted);
        e.used_bytes = admitted;
        let purpose = e.purpose;
        let boundary = self.checkpoint(i).boundary();
        let rank = self.priority(i, None);
        self.emit(
            RetentionAction::Touched,
            RetentionReason::Explicit,
            id,
            boundary,
            purpose,
            rank,
            clock,
            0,
        );
        Ok(())
    }

    pub fn remove(&mut self, id: CheckpointId) -> Result<()> {
        let i = self.find(id);
        if i == self.limit {
            return Err(Error::InvalidArgument("unknown retained checkpoint"));
        }
        let rank = self.priority(i, None);
        self.erase(i, RetentionReason::Explicit, rank);
        Ok(())
    }

    pub fn rank(&self, id: CheckpointId) -> Result<u32> {
        let i = self.find(id);
        if i == self.limit {
            return Err(Error::InvalidArgument("unknown retained checkpoint"));
        }
        Ok(self.priority(i, None))
    }

    /// The retained checkpoint of `id`.
    pub fn checkpoint_of(&self, id: CheckpointId) -> Option<&Arc<Checkpoint>> {
        let i = self.find(id);
        self.records.get(i).and_then(|r| r.checkpoint.as_ref())
    }
}

impl Drop for RetentionPolicy {
    fn drop(&mut self) {
        for i in 0..self.limit {
            if self.records[i].checkpoint.is_some() {
                let rank = self.priority(i, None);
                self.erase(i, RetentionReason::Shutdown, rank);
            }
        }
    }
}
