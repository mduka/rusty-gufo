# KV cache internals

Where the component cache lives in the code, the invariants it keeps and how
to verify a change to it. What the cache does for users is in
[KV cache](../KV-CACHE.md).

The cache is Gufo 0.34.0's component cache (`src/cache`, the serve
orchestration in `src/cli/serve/component_text_cache.cpp` and the request
logic of `text_model_runner.cpp`), the only continuation contract since Gufo
#1014 and #1026. Every text model serves through it.

## Code map

| Part | Where |
| --- | --- |
| Components, adapter trait, slot guard | `gufo-cache`: `types.rs`, `adapter.rs` (`Adapter`, `MutationGuard`) |
| Leased slots, borrowed rows, idle spill | `gufo-cache`: `slot.rs` (`LeasedSlot`, `SlotLease`, `BorrowedRows`) |
| Checkpoints, chunks, execution lineage | `gufo-cache`: `checkpoint.rs` (`Checkpoint`, `ExecutionHistory`) |
| Prefix index over live, RAM and disk boundaries | `gufo-cache`: `prefix_index.rs`, over the ledger-charged token trie of `token_trie.rs` |
| Capture planning, RAM retention | `gufo-cache`: `retention.rs` (`plan_captures`, `grid_limit`, `RetentionPolicy`) |
| Resource ledger, committed backing | `gufo-cache`: `ledger.rs`, `backing.rs`, `resources.rs` |
| Disk format, store, catalog | `gufo-cache`: `disk/` (manifests v2/v3, `DiskStore`, `DiskCatalog`); the manifest codec and CRC-64 are `gufo-cache-manifest`'s |
| Disk staging, restores, persistence queue | `gufo-cache`: `streaming.rs` (`StreamedStore`, `PersistenceQueue`, `PrefetchCursor`) |
| Cancellation and wakeups | `gufo-cache`: `stop.rs` (`StopSource`, `StopToken`, `StopWake`), `signal.rs` (`Signal`) |
| Pinned pages, transfer streams, copies | `gufo-hip`: `src/runtime/hip/src/cache_backing.rs` (feature `cache`; `PinnedPages`, `TransferPool`, `TransferStream`, `Settled`, `DeviceRows`, `CopyRuns`), Gufo's snapshot copy kernel in `src/runtime/hip/shim/snapshot_copy.hip` |
| Serving cache: slots, leases, captures, persistence, logs | `ComponentTextCache`, `src/serving/src/component_text_cache.rs` |
| The device in the compatibility identity | `gufo-cache`: `device_arch.rs`; `src/serving/src/device_identity.rs`, which the binary tells the device's `gcnArchName` (`record_device_arch` in `src/cli/src/serve.rs`) |
| Text matching of a re-tokenized answer against a frontier | `frontier_text_end`, `src/serving/src/frontier_text.rs` |
| Text adapter selections' partitions | `SelectionPartitions`, `src/serving/src/selection_partitions.rs`; `PrefixIndex::unregister` in `gufo-cache` |
| Request logic: alignment, stops, planned and in-pass captures, commit and cancel | `PoolRequest`, `src/serving/src/pool/` (`component.rs`, `acquire.rs`, `batch.rs`) |
| Shared types (purposes, lookup, input identity) | `src/serving/src/continuation_types.rs` |
| Waiting for a peer's prefix | `wait_for_shared_prefix`, `src/serving/src/scheduler/admission.rs` |
| Waiting for a disk write | `wait_for_publication`, `src/serving/src/scheduler/admission.rs`; `PublicationWaitEstimate`, `src/serving/src/publication_wait.rs` |
| Runner contract | `TextModelRunner`, `src/core/src/text/runner.rs` |
| Host budget | `host_snapshot_budget_bytes`, `host_snapshot_ceiling_bytes`, `src/core/src/text/runner.rs` |
| Model adapters | `src/models/<model>/src/continuation.rs`; for engines (Nemotron 3.5 Bolt, Gemma 4, Inkling 2 Mini, DeepSeek V4 Flash, Qwen3.8 27B, dense Qwen3.5, Qwen3.6 35B-A3B, Qwen3.8 Flash-Next, NemoChonk Nano) the inventory in their `llm_engine.rs`, `continuation.rs` or `runner/continuation.rs` and `InventoryAdapter`, `src/ext/engine_runner/src/adapter.rs` (gathered copies: `src/ext/engine_runner/src/gather.rs`) |
| Flags | `src/cli/src/serve_cli.rs` |

`gufo-cache` forbids `unsafe` and makes no device calls: physical memory,
streams and copies come from a provider, which `gufo-hip` implements. Its
`testing` feature holds a fake adapter and fake streams for host tests.

## Runner contract

A runner's state is its adapter's slot (`Adapter::Slot = TextModelRunner::State`):

- `create_cache_resources(&ledger, ram_bytes)` returns the adapter and its
  backing (Gufo `CreateComponentCacheResources`); the adapter's `create_slot`
  creates every state, so there is no separate state factory and no
  `BindComponentState`.
- `reconcile_state(state, position)` brings a restored state into a
  consistent logical state (`ReconcileComponentState`); `has_decode_frontier`
  and `can_continue` (#1069) say whether it selects a token without more
  prefill and whether it continues a given prompt.
- `capabilities.prefix_reuse` alone says whether a runner retains
  continuations. `prefill_alignment` (#877) and `max_in_pass_checkpoints`
  (#963) shape the request's stops; `in_pass_checkpoint`,
  `partial_prefill_retention` and `prefill_rollback` enable the step forms
  below.
- `begin_prefill` takes a `TextPrefillPass`: the step's prompt, its budget,
  its in-pass `boundaries`, the requested `layer_groups`, the `lookahead`
  tokens up to the next frontier and the whole prompt's end. It returns
  `TextPrefillProgress`: `Paused` between layer groups, `Boundary(index)`
  while the state reads as an in-pass boundary (the pool captures it through
  its lease and drains the transfers, then calls `resume_prefill`; Gufo's
  `InPassConsumer` callback), `Done` or, after a rolled-back cancellation,
  `Interrupted`.
- `prefill_checkpoint_bytes` claims an in-pass boundary before the step, so
  admission reserves its bytes first.

The guard (`MutationGuard`) receives the slot by reference: a runner calls it
before a step writes rows that a checkpoint may borrow, and restores, resets
and drops guard every row. Gufo calls the guard from inside each write; the
Rust runners know a step's lowest written row before it starts and guard
once.

## Model adapters

Each adapter ports its C++ adapter's component order, sizes, byte layouts
and compatibility identity, so a disk directory moves between rusty-gufo and
the C++ build of the same model.

| Model | Adapter | Components |
| --- | --- | --- |
| Qwen3.8 27B, dense Qwen3.5 | `qwen35`, Gufo `src/models/qwen/continuation_*` | metadata, logits, attention K/V append rows (256 per chunk, FP16), convolution and DeltaNet state, frontier; DFlash2 metadata, ring K/V and pending features. Rows are lent. |
| Qwen3.6 35B-A3B | `qwen35moe`, the extension's `q35/model/continuation_*` | as the 27B; MTP metadata, last target row and the head's FP32 K/V as append rows one row behind the target (a count of their own), striped across the head-major plane of each KV head (`Storage::Planes`, one strided copy per head as Gufo's), never lent; the target's rows are lent |
| Qwen3.8 Flash-Next | the `qwen4exp` engine's inventory (`gufo-qwen4exp`'s `llm_engine`), Gufo `src/families/qwen/qwen4exp_engine/continuation_*` | tokens, logits, 160-byte metadata, convolution and recurrent state, K, V and pooled indexer append rows (pooled and draft rows of counts of their own), the raw indexer tail (at most three rows of the incomplete block, since every pass pools the blocks it completes, Gufo #2151), PLE history; with MTP the draft block's rows, residual and kept trunk rows. Rows are lent, except under dynamic YaRN, whose re-rotation rewrites every key row; restores copy every row, where Gufo maps the pages a checkpoint fills (`shared_restore`, Gufo #1308). |
| DeepSeek V4 Flash | `deepseek_v4_flash`, Gufo #1003 | tokens, logits, 192-byte metadata, per layer the sliding window and compressor frontiers, compressed attention and ratio-4 indexer rows as append rows (one per `ratio` tokens), DSpark windows. Rows are copied at capture; a checkpoint inherits its parent's chunks. |
| Gemma 4 | `gemma4`, the extension's `continuation_*` | tokens and global layers' K/V as append rows (256 per chunk), sliding layers' K/V as window rows (64 per chunk), logits, the frontier hidden state, image records. Rows are copied by a gather kernel (`copy_runs`). |
| Nemotron 3.5 Bolt | `nemotron`, the extension's `continuation_*` | logits, 16-byte metadata, Mamba convolution and SSM state, attention K/V append rows; with LiLiCorr the drafter's rings and anchor rows. Rows are copied. |

Transfers of an idle slot are settled copies on the cache's transfer streams,
without the model lock, as Gufo copies on independent streams. Flash-Next
converts keys back to the native rotation (#905) on the model's stream under
its lock and reads them on the host. It lends an in-pass checkpoint's state
in executor storage and the valid kept trunk rows to settled copies on the
cache's streams, holding its lock only to queue them
(`Engine::with_engine_pieces`); the state's next runner call or invalidation
waits for those copies before the engine reuses the storage, as Gufo's
boundary scope does. Its transfer pool
(Gufo #1195) shares `sessions + 1` FIFO streams between `18 * sessions + 1`
leases (`plan_component_transfers`, `TransferPool::with_lanes`): a lease's
completion waits for its own event, never for another lease's later copy on
the same stream, and a transfer ordered against an execution stream runs on
that stream, so the shared streams never wait for another stream nor make
one wait for them. Restores and disk writes take stream classes of their own
when the provider has them (Gufo #1251, `StreamClasses`): restores lease
from 16 leases on two native streams at the greatest priority, so their
copies never queue behind other sessions' captures and persistence, and
disk writes from 8 leases on one stream, so they never queue in front of a
restore; a busy class falls back to the shared pool. Every capture
runs in its adapter's capture scope (`Adapter::begin_capture`): the serving
cache holds the slot and runs nothing on it until the scope ends. The host's
runner waits once per capture for the state's capture fences (`gufo-hip`
`StreamFence`, `Settled::after`), which it records after each runner call on
the streams the engine names (`Engine::with_streams`: the model's and, for
Qwen, the draft's), as the Qwen runners' adapters did: a capture waits
neither for the model lock nor for another session's queued work, as Gufo
synchronizes only the session's own stream. Work `prepare_capture` queues
(Flash-Next's chained recurrent state) is fenced anew; without holding
fences (after a restore) a capture synchronizes the model stream under the
lock. DeepSeek V4 Flash's calls end settled (`calls_end_settled`), so its
copies wait for nothing. The copies then run as settled memory on transfer
streams (`download_settled`) without the lock. Waiting for the lock instead
let a capture sit behind every other session's prefill pass or decode round
(the scheduler holds it through a pass and takes it again at once): up to
6 s at four concurrent Qwen 27B DFlash2 requests, while its request could
not decode, and four concurrent Qwen 27B or DeepSeek requests decoded as
two cohorts in turn. The slot's guard refuses
execution while a copy is pending. Ordering each copy before the model's
later work instead (an event join per copy) chained a capture's copies one
after another through the model's stream.

Lent rows (Gufo's `BorrowRowsView`) are `gufo-hip` `DeviceRows`: a range of
the slot's KV allocation, lent with a `Settled` proof (a host
synchronization of the rows' stream after their writers; inside a capture
the scope's, otherwise one per borrow), so no event is created or awaited
per chunk. Lent ranges of one allocation join (`Memory::extent`), so a
restore copies a component's chunks that another slot lends with one
device-to-device copy, as Gufo joins borrowed rows of one owner. Qwen
restores run on the model's stream itself (`TransferStream::bind`, Gufo's
`BindTo`), and like Gufo's `BeginRestore` the Qwen restore does not zero the
recurrent state first: the loads cover every byte of it, and a refused
restore invalidates the slot, which zeroes it. A restore beside decode (a
lease on the copy engine, Gufo #1291) copies settled memory on the engine
instead (`upload_settled`), with no model lock: Nemotron and the Qwen
engines (Qwen 27B, dense Qwen3.5, Qwen3.6 35B-A3B) synchronize the model's
stream once (Qwen's `begin_restore` synchronizes the draft's), Flash-Next
drains in `begin_restore` and DeepSeek's calls end synchronized;
Flash-Next's lent rows copy on the engine too. Gemma 4 captures gather as
the extension does: on the adapter's copy stream, which waits GPU side for
the slot's capture fence (`CopyRuns::download_fenced`), with no model lock;
copies the gather cannot take wait for the fence on the host. Gemma 4 restores stay on the
model's stream: its gathers there would queue behind decode graphs.

Shared pages (Gufo #1308): where state is demand-mapped and the cache may
hold device pages, `gufo-hip` gives the resources the process's park
(`event=row_storage mode=shared_pages`). For an adapter that sets
`Capabilities::shared_restore`, a capture keeps completed append rows of a
lent view in their session page instead of a copy (`resources.share`:
`gufo-mem`'s `ParkedRows` parks the page, the payload is `DeviceRows` at the
park address, charged with `ResourceLedger::reserve_shared` and counted
against the RAM budget beside the pool's committed blocks, `can_fit`'s held
bytes). A RAM restore names every unborrowed chunk of append rows
(`RestoreSource`) to `Adapter::begin_shared_restore`, which maps the pages
those chunks fill (`gufo-mem` `RestorePlan`, `Region::restore`) and returns
the rows it took; the cache loads the rest. The disk writer copies parked
rows to staging on the copy engine (`resources.copy_device_only`), else
through its stream; prefill starts and idle periods sweep the park's
released addresses (`resources.settle`), and host-pressure relief gives the
state pool's free pages back before pinned segments.

Copies between device memory and registered pages or state pages use
Gufo's snapshot copy (`CopySnapshotToHost`/`ToDevice`): its kernel,
verbatim, reads or writes the pages through their device alias (a state
page's is its own address, which the CPU and the GPU share) when the device
address, the pages and the alias are 16-byte aligned and at least 4 KiB
move; pageable pages, shorter or unaligned ranges, rows another slot lends
and observed rows keep `hipMemcpyAsync`. A region never spans two
registrations or state ranges, so the alias is contiguous over a copy (Gufo
splits at registration boundaries, #1117).
Gemma 4 copies plainly (`TransferStream::plain_copies`), as its extension
does.

## Window rows

A sliding attention window is a window-rows component
(`ComponentKind::WindowRows` with `window_rows`, Gufo #1010) instead of
private state. A checkpoint at row n keeps only the chunks from the one
containing row n − `window_rows` to n and shares them with neighbouring
checkpoints. Restore loads just those chunks, and the disk manifest records
the window size (format version 3, written only when a window component is
present; version 2 manifests remain readable). Retention counts the window
as a fixed cost per checkpoint, like private state, and frees a chunk once no
checkpoint's window reaches it. Gemma 4's sessions keep the window in a ring;
a range that wraps it copies in two pieces.

## Adapter selections

A request with a text adapter selection (`RequestLora`, Gufo #1536) caches
under its own compatibility digest: the first half of the model's, then half
a hash of the model's digest and the selection
(`SelectionPartitions::digest_for`). Its compatibility identity is the
model's followed by that digest, so either one names the other and recovery
needs no selection. Its live frontiers, checkpoints and disk records keep
their own index tree and catalog trie, apart from stock and from other
selections, while RAM, disk and sessions stay shared. Its prompt is keyed by
the selection's cache inputs (`RequestLora::inputs`, the model context's
identities hashed with the selection), which the lease uses for every
lookup, capture and frontier, and the lease installs the selection, or
stock, on the state after each `set_prompt_context`. Recovery indexes a
selection's disk checkpoints at startup, as it does the model's
(`State::join`). A selection's tree is registered while it holds records or
a session or lease holds the selection (`Entry::adapted`,
`ComponentLease::adapted`); an empty one that nothing holds is forgotten
when another registers (`PrefixIndex::unregister`). A queued write holds
nothing: its publication registers its selection again if needed, and when
that does not fit it stays untracked, as after a failed `track`, until a
restart recovers it. A queued write counts as a request's own (its pending
publication, its own write while it waits for a slot, a capture's spacing
prior, `within_disk_step`) only if its manifest digest equals the request's,
checked before its inputs or tokens. A cold acquire values another
selection's queued write on its slot like another conversation's write that
shares no prefix with the prompt, against that write's own tree. A request
waits only for a prefix-sharing leader of its own selection, and a read-only
request restores only its own selection's checkpoints. Stock charges nothing
for selections: its sessions and leases each hold one `None`, and the
cache's `selections` registry exists only once a selection registers.

Frontier alignment (`align_to_live_frontier`) counts only frontiers that ran
the prompt's selection, live, retained or on disk: another selection's
frontier neither rewrites the prompt nor keeps its tokens. An adapted prompt
with image positions is never rewritten: its selection's input identity
covers the whole prompt, so only a context independent of the tokenization
can follow a rewrite.

## Invariants

These constraints are why several design choices are not preferences. Change
them deliberately or not at all.

**A checkpoint must contain the state at its exact token boundary.** Most
runners stop prefill at that boundary before capturing it. A runner with
`in_pass_checkpoint` captures planned checkpoints and prompt targets inside
the pass that covers them, at most `max_in_pass_checkpoints` per step, and
each capture must equal the state a pass ending at its boundary leaves.
Flash-Next captures up to four per pass anywhere past its first two rows: its
recurrent kernels write each boundary's state into executor storage,
convolution and PLE keep their history, the append-only caches below the
boundary stay in the session, which the rest of the pass only appends to, and
a one-row head computes the boundary logits. Gemma 4 captures one boundary
per step: the session syncs to it with the rest of the step as lookahead,
then adopts the looked-ahead rows. The cache reserves each capture's bytes
before the step.

**A checkpoint never splits an indivisible input.** A model whose prompt
context declares spans through `PromptContext::prefill_stop`, such as image
rows that must share one forward, never has a prefill step, planned
checkpoint, stable checkpoint or shared-prefix boundary end inside one, and
never restores a checkpoint inside one. Such a position moves to the span's
first row, and a step that starts at a span takes it whole even beyond its
token budget (Gufo #1011).

**A checkpoint may hold less than a cold request would.** Each prefill step's
prompt ends at its own frontier, and `TextPrefillPass::prompt_end` gives the
whole prompt's end. A model that runs some work only near that end can skip
it in steps ending at earlier cache boundaries, so their checkpoints lack
those rows. Its `can_continue` then refuses prompts that would need them, and
the cache serves those from a shallower boundary. By default every state
continues every prompt.

**Prefill continues only from aligned positions.** With
`prefill_alignment` above one (Flash-Next: its compression ratio),
intermediate pass ends and published prompt checkpoints round down to it,
and a prefill frontier off the alignment is never kept live; the complete
prompt is the exception, which only an unchanged retry restores (#877).

**The reused frontier must be frozen before prefill.** Prefill mutates the
leased state in place, so a frontier another request might branch from has to
be captured first. A frontier within 64 tokens before the turn's stable
boundary is the exception: capturing both would double each tool-loop turn's
synchronous cost, and an edit inside that gap falls back to an earlier
boundary.

**Borrowed rows are preserved before they change.** A checkpoint may borrow
completed rows from a live slot. Before a step overwrites them (a rewind, a
reset that rewrites them, a restore of another checkpoint) the slot's guard
copies them into backing once for every checkpoint that shares them;
destroying a slot preserves its remaining rows first. Idle slots spill
borrowed rows to backing in the background. Restore keeps rows that the slot
already holds for the same execution lineage and copies only the different
suffix; equal token histories alone do not prove identical rows, since
prefill shapes can change rounding.

**Admission is advisory, never fatal.** A refused reservation or a failed
capture is a skipped optimisation. The request must still complete.

**Publishing a snapshot weighs the live frontier.** Its admission counts what
a capture of the slot's current frontier would add (`Lease::Impl::Retain`),
so `ComponentLease::publish_snapshot` fails when that frontier cannot be
measured: invalidated, or rewound below the last capture. A request
cancelled inside a decode step invalidates its state before it commits, so
the complete prompt's snapshot it took at the first token is not kept, and
the cancel reports nothing, as Gufo's `Cancel` does (#573). Weighing the
snapshot's own bytes instead would keep a checkpoint at the prompt's end that
Gufo does not keep.

**Eviction cannot skip a victim.** If removing an entry fails, the eviction
loop stops rather than trying the next candidate, in both tiers.

**Waits do not poll.** On gfx1151 a thread that wakes every millisecond or two
keeps a CCD out of deep sleep and lowers the GPU clock, so cache threads sleep
until a producer notifies them, and a timeout is only a real deadline (the
writer's 500 ms yield, a capture's 20 s staging wait). A stop request runs the
`StopWake`s that waits register on their `StopToken` while they block; a
`Signal` carries preservation transitions, the model's idleness for the disk
writer, releases of the disk store's I/O lock and the ledger's releases of
backing. A new wait needs its producers' notifications and a test that fails
without them. Two retries still poll: idle spill backs off from 1 to 32 ms
while the device is busy or no stream is free, and foreground preservation
retries a transfer stream every 1 ms (`slot.rs`).

## Backing

`CommittedBackingPool` divides the RAM budget's backing into 64 KiB blocks
and the blocks into segments of at least 128 MiB that fit two of the largest
payloads; a payload never spans two segments, so a joined transfer never
crosses a registration (Gufo #1117). `gufo-hip` commits a segment as
anonymous base pages registered with HIP, or pageable pages when HIP refuses.
Before readiness the server commits free warm backing
(`--cache-ram-warm-bytes`, the model's `ram_cache_warm_bytes`: 2 GiB
for dense Qwen and DeepSeek V4 Flash, else 512 MiB; Gufo commits 2 GiB); further segments
are committed ahead of a prefill on a helper thread up to a free target
(2 GiB for prefills of at least 512 tokens, as Gufo's `PreparePrefill`, else
the model's `ram_cache_short_grow_ahead_bytes`: 1 GiB for dense Qwen and
DeepSeek V4 Flash as Gufo, 512 MiB for the others) or by a capture that finds no free run.
Segments whose checkpoints left stay committed while the server works, as
Gufo keeps them; after 30 s without prefill, capture or restore the free ones
beyond the warm backing are released. Releasing while serving unregistered pages beside
running captures (stalling them 8-20 ms) and committed them again before the
next prefill. A segment is admitted only while
the host keeps its reserve available (4 GiB, or `--cache-ram-reserve-bytes`)
and, on hosts that charge registered pages to
the device heap, while the heap keeps its dispatch reserve (Gufo #903). The
io_uring long-term pin is not ported.

## Generated frontiers and retention

A request that generated tokens retains its exact executed frontier (prompt
and generated tokens) as a generated checkpoint when the RAM or disk tier is
on (Gufo #1183). When no other slot is busy, commit hands the capture to a
per-slot `cache-frontier` thread that leases the slot again at its live
frontier; admission waits for it (`frontier_ready`) under the same lock that
selects a slot, and teardown joins it before draining disk jobs. With another
lease busy the capture runs on the commit path instead. A generated capture
needs room for one more capture after it (`can_capture` of twice its
payloads); otherwise it reclaims or gives up
(`event=frontier_capture_refused reason=headroom`), leaving the live frontier
valid. Generated checkpoints restore at unaligned ends, bypass the disk step
and are written by the disk queue during idle work.

Before its first restore a generated copy has retention priority 0: prompt
captures reclaim it first, and an optional frontier only replaces another
unused frontier; queued writes of unused frontiers are discarded before a
reclaim. Pressure prefers victims with a complete disk copy, keeps the two
newest covered turns of a reused conversation, and queues one RAM-only
victim at a time for disk from its retained payload (demotion, never
waiting). A restored retry keeps priority 3 for one RAM turnover.

A disk-only capture's metadata and staging, and the disk fallback of a RAM
capture refused after eviction, reclaim with the lease's `disk_retain`: a
`RetentionRequest` with `supersedes_prefixes` (Gufo #1479). Under byte
pressure, before the usual order, it takes the shallowest record the
capture's tokens extend that `PrefixIndex::has_durable_copy` finds a disk
copy of: same compatibility, tokens, input identity and purpose, with a live,
unquarantined durable description; ties go to the oldest use. Sources, forks,
branch points and branch records stay. `Shared::reclaim_for` first discards
unused generated writes and then returns `Reclaim::PendingFull` without
evicting while every pending-write slot (`2 * PERSISTENCE_DEPTH`, 16) is
taken: the write would be skipped anyway, so the capture is refused with
`site=pending_full`. This check is defensive. The persistence queue holds at
most 9 of the 16 slots, so all are taken only while about 7 or more captures
race between taking a slot and completing, and no test reaches it. A write
the queue or an allocation refuses later still evicts first. Staging waits
for queued writes (`await_staging`) only with the RAM cache off, sleeping
until the ledger gives backing back (`ResourceLedger::wait_for_backing_release`)
or its 20 s deadline passes.

The demotion hook receives the prefix index. A victim whose tokens already
have a disk checkpoint of the same input identity and purpose is not demoted,
for example the RAM copy a disk restore captures again: writing it again
would pin its backing until the write ends, so the eviction would free
nothing for the capture that caused it. A disk copy of another purpose does
not count: disk eviction takes superseded generated copies first and keeps
learned ones as forks.

## In-place write waits

A disk-only write reads its rows from the session, so it fails if the slot
is taken for another prompt first (Gufo #1480): an agent's next turn that
re-renders the reply and so diverges from the live frontier, or another
conversation that needs the only free slot. Before such a cold acquire
changes the slot, `Shared::awaited_writes` picks the pending writes that read
it in place and are worth it (`Shared::worthy_writes`, one candidate per
checkpoint). A write's saving is the prefill it saves minus restoring the
whole write from disk: for a write that is a prefix of the new prompt, the
prefill counts from the deepest restorable boundary; for any other write,
past what is published or shared with the new prompt. Savings use the
adapter's `CostEstimate`; without one, or when no saving is above zero, the
acquire does not wait. A write whose `publication_wait` ran out (`cap` or
`cost_bound`, `AcquireOptions::waited_checkpoint`) is not waited for again;
that wait parks gains above 4096 tokens, this one covers smaller gains and
slot conflicts.

Each write's own limit is its saving, capped at `WRITE_WAIT_CAP` (5 s) for a
prefix of the prompt and at `OTHER_WRITE_WAIT_CAP` (1.5 s, or a test's
`WriteWaitTesting`) for another conversation's write (Gufo #1482). The wait's
limit is the longest of these, so a prefix write keeps its 5 s cap beside
another conversation's write. When the deepest saving is another
conversation's, `Shared::keep_now_or_next` keeps only the other
conversations' writes the writer runs now or takes next: the request does
not use them, and a backlog behind them would cost it seconds. In Gufo, as of
November 2026, Flash-Next replays of branch switches published a 2.1 GB
side-branch write about 0.9 s into such a wait, which kept that branch's
34 s of prefill; the write behind it took 2 s more and saved 0.375 s. The
writer runs writes one at a time, the oldest of those ready first, so the
cache asks the queue how many it runs before one
(`PersistenceQueue::writes_ahead`, Gufo #1549): unknown while the write is
not queued, or while it waits for slot preservation, directly or through an
earlier write it depends on.

Each time an awaited write settles, the wait checks the rest again against
what is published now, with the same now-or-next rule. Each remaining write
is awaited at most its saving longer, and never past its own cap measured
from the wait's start, so once the prefix writes have settled, the wait goes
on for other conversations' writes at most until 1.5 s after it started, and
a backlog behind them is dropped. The wait stops once no remaining write
saves more than its restore, and never runs past its limit. A reply frontier
still being written when the wait ends fails like any write whose rows the
slot retires; the client re-renders the reply, so no later prompt extends
it. Once the acquire has taken the slot, `Shared::discard_retired_writes`
discards the queued writes that read its retired rows in place
(`persistence_incomplete reason=retired`, logged on the discarding thread):
they would fail anyway, but only after their admission had evicted disk
checkpoints. A write already writing fails as before. A state reclaim that
takes a session's frontier discards that session's queued in-place writes the
same way.

`Shared::await_writes` marks only the slot busy (`write_waiting`), so another
session can take a different slot meanwhile. It sleeps on `write_settled`, a
condition variable that each finished persistence job notifies, until a
write settles (when it rechecks and may move its deadline earlier), the
deadline passes, or `wake_write_waits` bumps `write_wakes`, and checks the
request's cancellation before each sleep, outside the state lock. Each sleep
runs to the current deadline, so a deadline the recheck moves takes effect at
once. Gufo polls every 10 ms; the scheduler instead wakes
the wait after a decode round beside it once the request is cancelled
([implemented differently](PARITY.md#implemented-differently)). The writer
does not yield to the waiting slot (`State::writer_idle`), but it still
yields to other busy sessions for up to `PERSISTENCE_YIELD_LIMIT` (500 ms) from
when it takes the job, so a write that starts during the wait, and each
write queued ahead of it, can still hold it that long; under concurrent
decode a wait with a shorter limit may then time out, an inline one
included, during which those sessions cannot step. Idle preservation of other
slots pauses until the wait ends. While decoders or captures run, the wait
runs beside them on the scheduler's worker thread (`run_beside_decoders`),
with or without a copy engine, since it touches no stream; it runs inline,
stopping them, only when its limit is shorter than 10 ms or one decode
round, whichever is longer, and with nothing running. Other admissions wait
for it either way, because the pool admits one request at a time.

Once the wait ends, the acquire selects again and restores what the writes
published. It waits only once per acquire: if it then picks another slot with
in-place writes, those are discarded or fail. A cancelled wait leaves the
frontier as it was. A wait that runs out with none of its writes published
lets them fail (`disk_write_awaited outcome=timeout`). After a timeout the
next 1, 3, 7, then 15 acquires of that slot that would wait skip it
(`outcome=backoff`, `WRITE_WAIT_BACKOFF_STEPS`), until a wait finds one of its
writes published, so a
write that never finishes in time costs at most 5 s per 16 turns. The count
is per slot, not per conversation, because it bounds how long admission
stalls on that slot: a timeout for one conversation's write also skips the
next wait for another's on the same slot, and a published wait for either
resets it. A lineage would not key it reliably, since a turn whose write
never published and that prefills cold starts a new lineage.

## Disk tier

Publication writes payloads into `v2/tmp` and syncs them in batches of 128
while the next batch is written; each file is renamed into place only after
its batch's sync (Gufo #1205). On ext2/3/4, XFS, Btrfs, F2FS and tmpfs a
batch syncs with one `syncfs` of the filesystem on a helper thread
(`Io::sync_filesystem`, Gufo #1549); elsewhere, and in the rest of a
publication after a failed `syncfs` (which may have consumed another file's
writeback error), each payload is fsynced on up to 32 helper threads. A
failed `syncfs` settles its batch with those fsyncs and fails the
publication only if one of them fails; any error but `EIO` or `ENOSPC`
disables `syncfs` for the store. A streamed payload larger than half the
staging span, with halves of 64 KiB or more, moves through two lanes: a
helper thread checksums and writes one while the source fills the other,
and the staging access is held across both. The queue's writer stages two
pieces for that. A streamed publication also takes the published checksum
of an inherited chunk left at 0, with or without new sources. A
publication that fails before its manifest rename is attempted removes the
payloads and temporary manifest it created, so a later write of the same
shared chunk, as the persistence queue hands to a dependent, does not find
the file taken; once the manifest may be durable, every byte stays an
orphan as before. Opening the store lists each managed directory once:
that listing counts the managed bytes, observes each distinct dependency
file (no stat per dependency) and names the orphans (Gufo #1934). Recovery
rejects owners with a missing, foreign-type or wrong-size dependency before
the geometry, alias and duplicate-ID checks, which only complete owners
take part in; an allocation failure aborts recovery (Gufo #1196). The startup RAM sizing counts the initialized vectors
of recovered manifests once inside the budget (`owned_manifest_bytes`,
`event=ram_admission`, Gufo #1194). Disk eviction is lineage-aware: superseded
generated history first, then conversations not reused within one disk
budget of admitted bytes, by descendant recency and the admission of a
prefix no other branch shares (Gufo #1284); use history persists in
48-byte checksummed records under `v2/uses` (Gufo #1183; the wall-clock
stamp `DiskCatalog::retire_unused_for` reads for `--cache-disk-max-age`
grew them from 40 bytes, Gufo #2061). Tracking a
publication lends it the reuse of its nearest tracked prefix
(`DiskCatalog::lend_reuse`, Gufo #1605) when the prefix shares its input or
lineage and no other conversation's checkpoint (generated frontiers aside)
leaves the publication's path at or below that prefix; the record keeps
the loan marked until a `touch` reads it, and admission's protection of an
unread ancestor still applies to it. Each catalog
record caches the payload bytes it alone references, which move with a
file's sole ownership as references join and leave its reverse-index
bucket, so ranking reads the tie-break score instead of recomputing it for
every record (Gufo #1576); `records_for_testing` asserts it against the full
recomputation. The catalog counts
the RAM its checkpoints' metadata holds (`DiskCatalog::metadata_bytes`: the
store's manifests, pins and descriptions, its records and dependency maps,
and its token tries) against the disk metadata allowance (Gufo #1471). The
store's claim rows below are charged to the ledger but not counted against
the allowance. Tracking a publication over it first retires up to `METADATA_EVICTIONS` (16)
other entries in eviction order until the publication fits with an eighth of
the allowance to spare, ranking once per pass; a busy store or a failed
retirement ends the pass, never the tracking. The cache calls `fit_metadata`
after recovery, before indexing the recovered entries.

Orphan reclamation collects the live manifest, chunk and private file ids in
one pass over the manifests (`StoreShared::live_ids`), then sweeps each
directory with a lookup per file: manifests first, durably, then chunks,
private files, use history (keyed by the manifest's file id) and
temporaries, which no manifest references. A sweep removes each orphan with
the status its directory listing observed instead of a second stat, since
no path rewrites a file in place, and the files it keeps set the managed
byte count again (Gufo #1576, #1934). The first sweep after opening only
removes the orphans the startup listing named; it lists the cache again
when a publication or retirement ran first, recovery rejected a manifest
for its references, or the listing found more than 65,536 orphans
(Gufo #1934). Asking every manifest per file was
O(files x references): in Gufo a 700k-file cache over 1.8k manifests held
the store lock for over 15 minutes (Gufo #1472). The sets are an
open-addressing `IdSet` hashed with `disk_file_hash`, one probe per
reference and one slot per distinct id, where a vector of every reference
held a copy per manifest that inherits it (Gufo #1551). Ordered maps of
payloads key ids by `DiskFileIdKey`, their two big-endian words, which order
as the bytes do, and the catalog's reverse index and the store's claim index
are hash maps. A failed reclamation is
reported by every `wait_for_reclamation` until the next `reclaim_orphans`,
which clears it, or reports it instead of scheduling another run when no
wait has (Gufo #1549). `DiskCatalog::flush_uses` waits for the reclamation
first and returns how many dirty records it could not write
(`event=disk_use_history_flush_skipped` at teardown), and eviction and
quarantine retirement wait once for it when the store is busy before giving
up. The cache logs a failed reclamation once (`disk_reclamation_failed`).
Admission for a write (`evict_one` with the incoming manifest) skips a
record published within the last catalog tick, never read, not superseded,
of the same compatibility and a prefix of the incoming tokens: a checkpoint
is not evicted for the write that extends it.

The store keeps a claim index under its index lock (Gufo #1593): one row
per payload file the indexed entries reference, with the geometry (bytes
and checksum included) and compatibility digest every owner shares and the
number of owners, charged to the ledger at `CLAIM_BYTES` per row. A
publication looks its references up there to learn which payloads it reuses
and what the store attests for them, validates its candidate against the
rows instead of every indexed manifest, and joins the index once its
payloads are durable, before its manifest names them; a failure after that
gives back exactly the rows it took. A retirement takes its references out
of the index with its entry and unlinks, in id order, the files whose last
owner it was, since a descendant's claims hold the chunks it inherits;
before, it marked them in a pass over every indexed manifest. A reference
without a row requires orphan recovery before the next publication or
retirement. Recovery rebuilds the rows from the entries that survive
validation. `check_claims_for_testing` compares the rows with a walk of the
entries.

A capture may inherit chunk files from a shallower capture of its branch
whose write the queue has taken but not finished (Gufo #1549). The writer's
sources hand out `PersistenceDependency` states: pending until the queue
publishes that write, written after, lost once the source is dropped
unwritten. A job with dependencies runs only once each is written and fails
unwritten once one is lost; `try_submit` refuses a lost dependency or one no
queued job holds, and the job's rows retired since capture. When a job is
coalesced, displaced, discarded or fails, each shared source a later job
requires moves to the earliest such job (or to the incoming one), with its
pins and metadata, so the inheriting write writes those rows itself; the
choice of jobs to coalesce credits only what they free. The cache keeps the
chunks such a capture inherits on disk with `ChunkCoverage`: pins on the
published writers, or the queued ancestor's coverage, which the ancestor's
publication replaces with a pin on itself; superseded writes whose sources
moved stay in `State::handed_over` until the write that took them pins
itself there. `discard_unused_frontier_writes` keeps a generated write a
capture inherits from, or one holding moved-in sources (`keep_heirs`), and
a capture whose dependency is lost is skipped (`reason=ancestor_failed`).
The writer runs the oldest job whose sources are preserved and dependencies
written. Gufo's writer polls preservation every 1 ms, backing off to 16 ms,
while every ready job waits for it; here it sleeps until a slot announces a
preservation transition or the queue changes
([implemented differently](PARITY.md#implemented-differently)).

Disk checkpoint tokens live only in tries (Gufo #1476). The serving store
opens with `DiskTokenStorage::Separate`: its entries', descriptions' and
snapshots' manifests hold no tokens (`token_count()` reports them), a
publication's tokens are held beside its manifest under their own charge
until `DiskStore::release_tokens`, and recovery hands each decoded manifest's
tokens to a `DiskCatalogTokens` sink, which places them in the catalog's
tries before the catalog exists (`DiskCatalog::with_recovered_tokens` takes
them over by store epoch, refusing another checkpoint's, count's or digest's).
The catalog keeps one `TokenTrie` per compatibility digest (`token_trie.rs`,
shared with the prefix index, which keeps one tree for the loaded model and
one for each registered adapter selection); a record keeps the node its
tokens end at, and
ranking numbers the tries depth first, so prefix, branch and next-token tests
compare intervals instead of token lists. `DiskCatalog::is_prefix_of` checks
a durable ancestor against a capture, `visit_tokens` rebuilds one path into a
charged buffer for indexing after recovery, and the index's `visit_generated`
rebuilds durable-only frontiers from its own tree into one buffer charged for
the deepest, skipping them when the ledger refuses it; it hands each frontier
over with the input identity at its boundary, which frontier alignment
compares with a realigned image prompt's (Gufo #1610). The completion of a
publication releases the store's copy on every exit, after tracking and
indexing it; a resident checkpoint attaches its durable copy before that
release, since `attach_durable` compares the store's tokens.

## Verifying changes

The cache and serving tests use fake adapters and runners and need no GPU or
model:

```sh
cargo test --profile gpu-test -p gufo-cache
cargo test --profile gpu-test -p gufo-serve --test component_text_cache \
  --test component_text_cache_logs --test pool --test scheduler
cargo test --profile gpu-test -p gufo-hip --features gpu,cache-testing --test cache_backing
```

- `gufo-cache`'s tests port Gufo's `tests/cache/*`: ledger, checkpoints and
  lineage, slots, idle spill, adapters, lifecycle, prefix index, retention,
  tiered lookup, disk format and publication (crash and I/O faults),
  streaming and backing.
- `component_text_cache` ports `tests/cli/component_text_cache_test.cpp`:
  live, RAM, disk and mixed restores, captures, persistence, retention under
  byte and record pressure, window rows, in-pass checkpoints, prefill
  lookahead and prompt end, indivisible inputs, the RAM cache off, the
  re-tokenized live frontier (#1158) and a cancel inside a decode step,
  which keeps no prompt snapshot (#573). Its cases that read the log lines of
  the cache's worker threads (the persistence queue's refusals and the
  in-place write waits of #1480) are in `component_text_cache_logs`, one at a
  time, since they capture the process-wide log sink.
- `pool` and `scheduler` drive the runner pool and the scheduler with fake
  runners on the fake adapter: prompt and stable boundaries, batching,
  cancellation, shared prefixes and their waits, layer-split passes.
- `cache_backing` (GPU) checks pinned pages, transfer-stream exhaustion and
  quarantine, byte-exact copies and copies split at registration boundaries.

Each model's `component_adapter` test (Gemma 4, Nemotron, Qwen 27B, Qwen3.6,
Flash-Next) or `conformance` test (DeepSeek) capture and
restore on real weights and compare tokens, log probabilities and component
bytes with a directly prefilled session or with the C++ adapter's dump; each
model's `CHECKS.md` lists them. The Qwen 27B and Qwen3.6 ones also port
`CheckPrefillCancellation`: a step cancelled at its entry, inside its layer
stack or while paused rolls back to the bytes it started from. Runners with
a scheduling profile that retain partial prefills pass
`gufo_serve::layered_prefill::check_prefill_cancellation` (a request
cancelled inside its second pass keeps the first, or both when the runner
finishes its steps, and the resent prompt continues there bit for bit);
the Qwen 27B and Nemotron `layered_prefill` tests run it.

Against a live server:

- `tests/functional/` covers rotation through independent conversations, a long
  history interrupted by tiny side requests, edits/rewind, advancing boundaries,
  cancellation and disk restart. Uncached controls check the answers; CPU tests
  exercise byte and record pressure without loading models.
- `tests/functional/continuation.py` covers cancellation, reasoning replay,
  images and restart persistence. After a restart, greedy and exact restores
  must reproduce their output; sampled restores may re-prefill less than one
  disk step.
- `tests/functional/cache_disk_spacing.py`, part of the `cache` suite, checks
  disk checkpoint spacing for a growing conversation, the restore after
  restart, and that a learned branch boundary is still written; publications
  logged `spacing_exempt=1` (generated, learned, demoted) do not count.
- `tests/functional/cache_frontier.py` (standalone) interleaves two thinking
  and tool conversations on one session: each return must reuse its earlier
  executed frontier, and uncached controls give the same answers.
- `tests/functional/cache_concurrency.py` (`cache-concurrency`) sends
  identical prompts, shared-system fan-out with short and long tasks, short or
  no shared prefixes, a retained conversation beside a newcomer and a
  cancelled leader at once, checking waits, prefill work and uncached answers.
- A directory written by the C++ server of the same model restores in
  rusty-gufo and the other way round: checked both ways on the 27B; a C++
  Nemotron checkpoint restores in Rust, and the other adapters' component
  bytes and identities match their C++ adapters'.
