# KV Cache

## What "KV cache" means here

Two different things share the name. Keeping them apart avoids most of the
confusion.

**Within one request.** The standard transformer mechanism. Prefill computes
key and value tensors for every prompt token once; decode then appends one K/V
pair per generated token and attends over the stored set. Without it, each new
token would re-run attention across the whole sequence. This is intrinsic to
inference and is not configurable.

**Across requests.** Keeping that state alive after a response finishes, so
the next turn of the same conversation does not recompute the prefix it shares
with the previous one. This is what the rest of this document is about: the
component cache, and its optional on-disk tier behind `--cache-disk`.

The second is where the important subtlety lives. What rusty-gufo retains is
**not** only K/V tensors. Each model's adapter describes its state as
components: append rows that are final once written, which checkpoints share;
window rows of a sliding attention window, which neighbouring checkpoints
share; and private state such as recurrent state or logits, which each
checkpoint copies. The cache moves those bytes without interpreting them.

That choice buys one retention, admission, eviction and persistence mechanism
that is correct for every model, including hybrid-recurrent ones. It costs the
ability to trim a checkpoint: private state exists only at its exact boundary,
so a checkpoint is reused only when its tokens are an exact prefix of the new
prompt.

Every text model serves through the component cache, Gufo 0.34.0's
(`src/cache`, ported as the `gufo-cache` crate) with Gufo's retention,
admission and disk policies. Its backing and disk options are described under
[component-cache budgets](#component-cache-budgets). What a checkpoint holds
depends on the model:

| Model | Shared rows | Private per checkpoint |
| --- | --- | --- |
| Qwen3.8 27B and dense Qwen3.5 | Attention K/V rows | Convolution and DeltaNet state, logits, the sampled frontier and pending output tokens; with DFlash2 the draft's ring K/V, pending target features and controller state |
| Qwen3.6 35B-A3B | Attention K/V rows; with MTP the head's K/V rows | As the 27B; with DFlash2 the draft's rings, with MTP the head's metadata and last target row |
| Qwen3.8 Flash-Next | Prompt tokens, attention K, V and pooled indexer rows; with MTP the draft block's rows | Convolution and recurrent state, the indexer's raw tail, PLE history, logits, metadata; with MTP the residual and kept trunk rows |
| DeepSeek V4 Flash | Compressed attention and indexer rows, one per `ratio` tokens | Each layer's sliding window and compressor frontiers, logits, metadata, the DSpark windows |
| Gemma 4 | Global layers' K/V rows; sliding layers' K/V rows as window rows | Logits, the frontier hidden state for the MTP drafter, image records |
| Nemotron 3.5 Bolt | Attention K/V rows | Mamba convolution and SSM state, logits; with the drafter its rings and anchor rows |

Qwen, Flash-Next and DeepSeek checkpoints keep a fixed private cost whatever
their depth; on Nemotron the Mamba state dominates. Flash-Next and the Qwen
models lend completed rows from the live session to a checkpoint until a write
would overwrite them; DeepSeek, Gemma 4 and Nemotron copy their rows at
capture. Component order, sizes, byte layouts and compatibility identities are
those of the C++ adapters, so a disk directory written by Gufo 0.34.0 (or the
model's C++ extension) restores in rusty-gufo and the other way round.

## Why it exists

Prefill cost scales with prompt length. Decode cost scales with tokens
generated. Agent conversations have a large prompt and a small output, and
turn *N*'s prompt is nearly all of turn *N−1*'s prompt. Without cross-request
reuse, every turn pays for the whole conversation again and total cost grows
quadratically with conversation length.

Figures marked **(measured)** were taken with the C++ engine, whose cache
this implementation ports. They show the scale and have not been repeated
since.

What reuse is worth, same conversation, second turn against a cold start
**(measured)**:

| Model | Prompt | Cold | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 101,545 | 280.4 s | 2.4 s |
| Qwen3.8-Flash-Next | 203,047 | 184.4 s | 0.7 s |

A recorded 28-turn `pi` coding session reused 95.9% of its prompt tokens. The
same session replayed with reuse broken reprocessed 9.3x the tokens and took
2.5x the wall time, at only 15k tokens **(measured)**.

## The shape of the system

```mermaid
flowchart LR
  REQ[Request] --> LOOK{Deepest checkpoint<br/>in RAM or on disk}
  LOOK -->|live, RAM, or equal depth| USE[Reuse a live frontier<br/>or restore a checkpoint]
  LOOK -->|disk deeper| DISK{Disk restore}
  DISK -->|restored| SUF
  DISK -->|rejected| USE
  LOOK -->|none| COLD[No reuse]
  USE --> SUF[Prefill only the new suffix]
  COLD --> ALL[Prefill the whole prompt]
```

The in-memory tier is always on. The disk tier is opt-in and adds restart
safety. One prefix index holds live frontiers, RAM checkpoints and the disk
tier's manifests, read at startup without their payloads. A lookup takes the
deepest usable boundary across them, a live or RAM one on equal lengths. A
deeper disk checkpoint that fails its checksum or restore gives way to the next
candidate, such as a retained RAM checkpoint beneath it.

## Finding reuse

A request arrives with a token sequence. `TextRunnerPool::acquire_with` asks
the cache for the longest retained prefix of it, in two different forms.

```mermaid
flowchart TD
  A[New prompt] --> B{Is a live frontier<br/>a prefix of it?}
  B -->|yes| C[Reuse that session in place<br/>no restore, no copy]
  B -->|no| D{Is a retained checkpoint<br/>a prefix of it?}
  D -->|yes| E[Restore the checkpoint<br/>into a free session]
  D -->|no| F[Miss<br/>report reason and common prefix]
  C --> G[Prefill the suffix only]
  E --> G
  F --> H[Prefill everything]
```

A **live frontier** is where a session's state actually ended up after its last
request, including the tokens it generated. It is preferred even when a
checkpoint matches the same length, because the state is already sitting there:
no restore and no device copy. This is why continuing the previous turn of a
conversation is nearly free, and why reuse can cover generated tokens and not
just prompt tokens. A request that continues no live frontier takes an idle
session without one first, then one with a shallow frontier before a deep one,
then the least recently used, so it does not replace the frontier of a
conversation that has just replied. A frontier more than 4,096 tokens past
every checkpoint of its prompt goes last: it is the only copy of that work.

Indexing the frontier is optional. When its index record cannot be allocated,
for example because the cache's metadata has filled its byte budget, the
cache reclaims retained records and retries until the record fits or nothing
is left to reclaim. If it still does not fit, the reply completes anyway: the
session stays unindexed, the server logs `event=live_frontier_refused`, and
the next turn restores from a retained checkpoint, if any, or prefills.

A request cancelled during its prompt leaves a live frontier where its last
completed prefill pass ended on Qwen3.8 27B, the dense Qwen3.5, Qwen3.6
35B-A3B, Qwen3.8 Flash-Next and Nemotron 3.5 Bolt (Gufo's
`partial_prefill_retention`), so the prompt sent again continues there. The
Qwen models return a pass the cancellation cut short to its start
(`prefill_rollback`); Flash-Next and Nemotron finish it. A Qwen frontier there
has no next token yet, so a prompt that ends exactly at it is served from an
earlier boundary instead.

A request cancelled inside a decode step keeps nothing of its session
(Gufo #573): the interrupted step leaves the state unusable, so the cancel
discards it, and with it the checkpoint of the complete prompt that the
request captured at its first token. The checkpoints its prefill published
stay: the prompt sent again restores the deepest one retained, such as its
stable boundary, and prefills the rest. A request cancelled between steps
keeps its frontier and its complete prompt.

A **checkpoint** is an immutable retained boundary. Reusing one means
restoring it into a session: its private state and the rows the session does
not hold already are copied in, while rows of a shared execution history stay
where they are.

Both require an **exact prefix match**. The cache still computes the longest
common prefix on a miss and reports it, which is why a miss can say "we agreed
on 7,094 of your 7,103 tokens" and still re-prefill everything: it had no
checkpoint at that position to resume from.

Chat prompts mark a stable boundary before the assistant framing. A
checkpoint past that boundary, including an exact retry of the complete
prompt, is reused only while a checkpoint at or before the boundary is
retained too, so a client that rewrites the assistant turn can still branch.
When a prompt ends with a text-only user turn that follows a tool result or
another user message, the boundary moves before that turn: agent clients send
per-turn runtime context there and replace it with the next request. A user
turn after an assistant reply is ordinary chat and keeps the boundary before
the assistant framing.

A re-tokenized conversation can split a previous answer differently from the
tokens the model sampled. At admission, after earlier requests committed their
frontiers, a prompt whose text repeats an idle live frontier or a retained
generated checkpoint that way is rewritten to the frontier's tokens, so the
frontier is still continued (Gufo #1158, #1183). A prompt with images is
rewritten only when its model moves the images with the rewritten tokens
(Qwen3.8 27B and the dense Qwen3.5 models, Flash-Next, Qwen4 35B-A3B,
Inkling 2 and NemoChonk Nano; Gufo #1610, #2176) and the frontier ran the
same images; other models keep its rendered tokens. An unchanged retry of
such a prompt is rewritten to the same tokens when a checkpoint retains them,
so an identical request samples identical output. A prompt whose own tokens
already begin a frontier is never rewritten.

### Worked example

A conversation with a 5,000-token system prompt, thinking off, client replaying
the assistant turn verbatim, each reply 100 tokens long:

| Turn | Prompt | Reused | Prefilled | Why |
| --- | ---: | ---: | ---: | --- |
| 1 | 5,020 | 0 | 5,020 | nothing retained yet |
| 2 | 5,320 | 5,120 | 200 | live frontier of turn 1, with its reply |
| 3 | 5,620 | 5,420 | 200 | live frontier of turn 2 |

Now change one thing: edit the *last user message* of turn 3 near its end and
resend. The first 5,599 tokens are identical. The longest usable retained
checkpoint wins, which here is the turn-2 frontier at 5,420 that turn 3 froze
before its prefill. If that has been evicted, the intermediate checkpoint at
4,096 that turn 1's cold prefill kept can be restored and only the suffix is
prefilled. If earlier checkpoints have been evicted or refused by the byte
budget, and all remaining checkpoints fall after the edit, reuse is
impossible:

| Turn | Prompt | Reused | Prefilled | Common prefix |
| --- | ---: | ---: | ---: | ---: |
| 3', intermediate checkpoint retained | 5,620 | 4,096 | 1,524 | 5,599 |
| 3', no usable earlier checkpoint | 5,620 | 0 | 5,620 | 5,599 |

That gap between "common prefix" and "reused" is the signature of the
exact-prefix limitation. See Gufo #331.

## Concurrent requests sharing a prefix

Checkpoints help a request only once they exist. When several requests that
share a prefix arrive together, such as subagents started from one system
prompt or a retry sent before the first attempt returns, none of them finds a
checkpoint, and each would prefill the shared tokens again. Prefill runs one
request at a time, so the copies cost the sum of all prefills, and all
requests finish together at the end.

Instead, a cold request that shares a long prefix with a request already
prefilling it waits for that one:

```mermaid
sequenceDiagram
  participant L as Leader (resident)
  participant S as Scheduler
  participant F as Follower (arrives later)
  F->>S: arrives, shares N tokens with L
  S->>L: publish a checkpoint at N
  Note over F: parked, keeps its slot but no state
  L->>L: prefill to N, capture
  S->>F: admit
  F->>F: restore N, prefill its own tail
```

1. On admission, the scheduler compares the new prompt with every resident
   request still prefilling and takes the longest exact token prefix with
   matching input identity.
2. It waits only when the shared prefix is at least 512 tokens longer than
   what the request could already restore and the resident request has not
   yet prefilled past that point. A conversation continuing from its own
   retained turn therefore never waits for a newcomer that shares only its
   system prompt.
3. The resident request stops its prefill at the shared position and
   publishes a RAM checkpoint there (`PoolRequest::share_checkpoint`), as for
   intermediate checkpoints. A checkpoint it already plans within 64 tokens
   is used instead. Identical prompts share up to the leader's last prompt
   token or its stable boundary. A shared position that is one of the
   leader's prompt targets is retained as a learned branch point rather than
   a continuation, so the disk step does not skip it (Gufo #2238).
4. The waiting request holds no execution state, but keeps the admission slot
   it reserved, so newer arrivals stay queued and `/slots` shows it
   processing. Once the checkpoint is retained, or the leader passes the
   position, finishes or is cancelled, it resumes ahead of newer requests and
   acquires its cache as usual.

Because requests are waiting for it, that checkpoint is retained with the
priority of a conversation's stable boundary: on a full cache it replaces
other checkpoints, lowest priority first, rather than being refused as an
optional copy. Waiting is still advisory, like admission: if the checkpoint
does not fit at all or the leader is cancelled, the request prefills by
itself. A request waits at most once, and at most `--sessions - 1` requests
wait at a time. Requests with `cache_prompt: false` never wait. With
`--sessions 1` nothing waits, because a second request is never admitted
while the first prefills.

Measured on Flash-Next with `--sessions 4` and a 3.8k-token shared system
prompt, four concurrent requests took 13.4 s with each prefilling 3.9k tokens.
Prefilling the shared prefix once and restoring it took 4.6 s, each request
then prefilling 115 tokens **(measured)**. With a 242-token shared prefix the
gain was about 1 s of 9 s, which is why short prefixes do not wait.

## What gets retained

The unit of retention is a **checkpoint**, not a conversation. A single request
can retain up to four intermediate checkpoints in addition to its branching
fallback and complete prompt. Prefill stops at those positions and captures the
model state before advancing; Flash-Next and Gemma 4 capture them inside the
prefill pass that covers them instead of ending the pass there. Positions lie
on a 2,048-token grid spread across the prompt; the final grid point is within
2,048 tokens of its end, and a grid point within 128 tokens after the end of a
planned prefill pass moves to that end. Warm continuations skip grid positions
less than 2,048 tokens beyond the reused frontier, and every request skips
grid positions within 128 tokens of its end: such a point would split the
final prefill pass for a checkpoint next to the complete prompt. A small RAM
budget plans one grid point per twelve private states it holds, so optional
edit boundaries do not crowd out the conversations it is meant to keep.
Capture runs asynchronously while that session is frozen, so other requests
can continue; a single execution slot skips the extra worker. A request whose
first token is already published decodes as soon as its capture finishes,
before the next bounded prefill chunk of a peer. Admission remains subject to
the byte budget, and intermediate copies preserve the original branching
fallback. These intermediate checkpoints live in RAM; the disk tier retains
prompt and learned shared-prefix boundaries, plus one grid checkpoint per
request: the deepest one at least the disk step plus the larger of the disk
step and an eighth of the prompt below its prompt checkpoint. Another question about the same long
document diverges inside the first question, so after a restart it restores
that grid checkpoint from disk instead of prefilling the document again. Grid
checkpoints never set the disk spacing of a later prompt checkpoint.

A model that prefills from aligned positions only continues a prompt from
those: Flash-Next prefills from multiples of its compression ratio, so
intermediate pass ends and published prompt checkpoints round down to them,
except the complete prompt, which only an unchanged retry restores (Gufo
#877). A model whose prompt context declares indivisible inputs, such as
image rows, never ends a prefill step or places a checkpoint inside one.

### Learned divergence points

Grid checkpoints sit at fixed positions, not where conversations actually
diverge. Agents start many conversations with the same system prompt and tool
definitions, then a different task:

```text
Conversation 1:  [ shared 4,500 tokens ][ task A, 10,000 tokens ]
grid checkpoints:       ^2,048    ^6,144    ^10,240    ^14,336
```

Only the 2,048 checkpoint lies inside the shared part, so a second
conversation would restore 2,048 tokens and prefill the other 2,452 shared
tokens again. The longer the tasks, the further the grid spreads.

The point that matters, token 4,500, is unknown until a second prompt shows
where the two differ. When a request arrives, the cache compares it with the
tokens of every retained checkpoint and live frontier of the same input
identity. If the longest common prefix adds at least 192 tokens to what the
request can already restore, the request stops its prefill there and retains
an extra checkpoint; a short system prompt shared by many short requests is
worth one copy. A request waits for a peer's shared checkpoint only when it
adds at least 512 tokens. Other conversations depend on it, so it is retained like a
stable boundary, not as an optional copy, and the retention order below keeps
it while it is shared. From the third conversation on, every new one restores
the whole shared prefix and prefills only its own task. A divergence within
the request's last 64 tokens, such as an edited final message, is covered by
its own stable checkpoint and takes no extra copy. The same position from the
same prefix family is captured once; records whose images differ from the
prompt are not used to find it. Learned divergence points are ordinary
checkpoints: with `--cache-disk` they reach disk like any other and survive
restarts.

A chat template can name the most common such point before a second prompt
shows it. The Qwen templates report where the leading system turns end, tool
definitions included. The first conversation offers that position to the
capture plan as a branch point, beside the learned and grid candidates, so the
same 512-token rule, the RAM budget, read-only requests (`cache_capture:
false`) and a disabled cache decide whether it is kept. The second
conversation then already restores the whole system message. Unlike a learned
point, it may lie within the prompt's last 64 tokens: a short question that
follows it differs in every new conversation. Without disk, this needs no
configuration.

Execution and retention have separate limits. `--sessions N` allocates N
mutable execution states and controls active request concurrency. A separate
pool holds **128 immutable checkpoint records**, regardless of session count.
These records allocate no extra execution states: with `--sessions 1`,
several inactive conversations can still be remembered.

This is a checkpoint limit, not a guaranteed conversation count. One history
can occupy several records, and the byte budget may bind before all 128 are
used. The server identifies related checkpoints by exact token prefixes and
matching input identities, not a client-supplied conversation ID.

When the byte budget is short, RAM retention removes, in order:

1. Retry copies of a complete prompt, unless a request restored that exact
   prompt, from RAM or disk, within the last turnover of the RAM budget.
2. Cheap checkpoints, whose private state exceeds eight times the rows they
   restore, once a sixteenth of the RAM budget was admitted after their
   conversation's last use. Until then a cheap checkpoint competes by
   recency with other cheap checkpoints and with deep conversations that no
   turn has continued from the cache, so the next unrelated request evicts a
   stale conversation instead of the newest one, and that conversation's
   follow-up still reuses it. A deep conversation that a turn continued from
   the cache always outlives it, since its next turn would otherwise prefill
   its whole history again; several such conversations still leave least
   recently used first. A restore alone, such as of a shared system prompt
   another conversation starts from, does not count.
3. Conversations not reused within one turnover of the RAM budget, least
   recently used first. Such a conversation gives up covered near-duplicates,
   then its leaf, then its shallowest history boundary, which other prompts
   may share.
4. Reused conversations, which give up covered records, then leaves.

A conversation's recency includes its retained descendants. In both of the
last two steps, a fork that two continuations extended directly outlives those
leaves. When every record is taken, removal follows the checkpoints'
priorities, least recently used first; an optional retry or history copy that
finds no eligible record takes the least recently used conversation that it
and its descendants have not used within one turnover of the record table
(Gufo #1104), and is skipped otherwise.

An unchanged retry restores the complete prompt while its stable fallback is
retained, or else the stable boundary, prefilling only the assistant opening,
such as `<|im_start|>assistant\n<think>\n`, again. If the prompt ends with a
text-only user turn after a tool result or another user turn, Qwen templates
place the stable boundary before that turn, so the retry prefills it too.
The server logs `event=retention action=1` (refused) or
`event=capture_refused` (with its `reason`), each with that prompt's length
in `tokens`.

The original resume point stays protected during intermediate and retry
admission. Earlier checkpoints remain best-effort: under pressure, edits and
rewind may need more prefill. Rotation beyond the actual memory or record
capacity can still lose reuse; this is not unlimited retention.

The actual selected limits are reported at startup:

```text
schema=component-cache-v1 event=configured sessions=1 snapshot_entries=128 capacity_bytes=8589934592 staging_capacity_bytes=1048576 automatic_bytes=8589934592 max_bytes=13958643712 disk_capacity_bytes=0 slot_pinned_bytes=0 ram_cache=on disk_backing_bytes=0
```

When the sessions leave no RAM for the cache above the host reserve (4 GiB, or
`--cache-ram-reserve-bytes`), the server refuses to load with that reason and
the remedies: fewer `--sessions`, a smaller `--context`, a smaller
`--cache-ram-reserve-bytes`, or `--cache-ram-bytes off`. `off` loads
even when the host is already below its reserve before the sessions allocate.
The refusal also logs `event=ram_cache_refused` with the host sample it
judged: `host_available_bytes`, `cma_free_bytes`, the cgroup and GTT figures
under a container limit (see below), `outstanding_state_bytes`,
`host_reserve_bytes`, each term and `host_ceiling_bytes`.
When an explicit value is only partly available, the server loads with what
the host allows and logs `event=ram_cache_trimmed` with the requested and the
granted bytes; the same remedies restore the full budget.

## Limits

Independent limits can each bind first. RAM-retained checkpoints and their
captures in progress share the RAM budget.

| Limit | Default | Set by |
| --- | --- | --- |
| Retained checkpoint bytes, RAM | smaller of 32 GiB and half the available host RAM (with `--cache-ram-reserve-bytes`, the available RAM above that reserve); an explicit value up to `MemAvailable` minus the larger of the CMA pages (`CmaFree` and the page cache in the CMA area) and the 4 GiB host reserve (within a container, its limit minus the reserve); 27B also checks HIP free memory | `--cache-ram-bytes`, `--cache-ram-reserve-bytes` |
| RAM checkpoint records | 128, independent of `--sessions` | internal safety limit |
| Disk bytes | 8 GiB | `--cache-disk-bytes` |
| Disk checkpoint age since last store or restore | no limit | `--cache-disk-max-age` |

`--cache-ram-bytes off` turns the RAM cache off. The server then keeps no
checkpoint in RAM and computes no budget. Each session still reuses its own
live state, `--cache-disk` still works, and the per-response
`usage.gufo.component_cache` block stays present with zero captures. Off drops
every RAM checkpoint, so there is no restore from RAM, no shared-prefix or
branch checkpoint in RAM, and no retained history. With `--cache-disk`, each
disk capture still copies through a bounded 512 MiB backing, which the startup
line reports as `disk_backing_bytes`; without it no cache backing is
committed. The startup line reports `ram_cache=off capacity_bytes=0`.
Disk-only serving also needs metadata for its retained disk index and
in-flight publications; it is accounted without an aggregate RAM admission
limit or a disk metadata allowance (`disk_metadata_allowance_bytes=0`), and
persistence pins stay within the 512 MiB backing. Each disk
capture is queued as soon as it is staged, before its request publishes it,
so the backing returns as each write ends. A prompt capture that finds the
backing full waits up to 20 s for queued writes to release it
(`event=staging_waited`); exact-frontier captures stay optional and do not
wait. A capture that still finds no room logs `event=staging_exhausted` with
its staged bytes, the bytes other captures hold (RAM checkpoints included
when the RAM cache is on), how long it waited and the tokens of the disk
ancestor it inherits chunks from. A capture inherits chunk files from a
shallower checkpoint of its conversation that is still being written, not
only from a published one: its write then waits for that write and fails
with it (Gufo #1549).

`--cache-ram-bytes 0` selects automatic sizing. Zero does not disable reuse.
A positive value replaces the automatic budget and may exceed it: it trades the
free half of host RAM for retention, but always leaves 4 GiB to the OS and other
processes; larger values are clamped to that ceiling. For an 8 GiB cap, use
`--cache-ram-bytes 8589934592`. The startup line reports the selected
`capacity_bytes`, the `automatic_bytes` budget and the `max_bytes` an explicit
value may claim; the internal 8 MiB disk staging buffer comes out of that
ceiling, and `max_bytes` excludes it. With a DFlash2 draft, Qwen3.8-27B
captures prompt features into one pinned host buffer per model, which grows to
the longest prompt and serves every session; it is not charged to
`capacity_bytes`, and the startup line reports `slot_pinned_bytes=0`
([implemented differently](development/PARITY.md#implemented-differently)).

To let the cache use all free RAM except what you keep for the system, set
`--cache-ram-reserve-bytes`:

```sh
gufo serve llm --model "$MODEL" --cache-ram-reserve-bytes 8589934592   # leave 8 GiB
```

With a reserve set, the automatic budget is the RAM available at load minus
the reserve, without the 32 GiB cap, and the reserve replaces the 4 GiB
wherever this page names it: the ceiling of an explicit value, the load
refusal and `event=host_pressure_release`. When other processes later push
available RAM below the reserve, the cache gives memory back until it
recovers.

Both are sampled after weights and execution states are allocated, then fixed
for the server run. The models use half the available host RAM, respecting
container/cgroup limits. Available RAM is `MemAvailable` minus the memory it
counts in CMA pages: `CmaFree` and the page cache the rest of the CMA area may
hold (at most `Active(file)` plus `Inactive(file)`). CMA pages, such as the
kernel's KHO scratch area on Ubuntu 26.04, only hold movable pages, not GPU
allocations, and reclaiming their page cache frees only CMA pages. The area is
`CmaTotal`, but KHO scratch is outside it, so the process takes the most
`CmaFree` it has seen as the area's size: page cache that fills the scratch
before the server sees it free still counts as available (Gufo #2096, #2102).
Other inactive page cache, such as recently read model files, counts as
available because the kernel reclaims it before failing an allocation. Dirty and writeback pages do not. 27B also clamps the budget and
the ceiling to HIP's free device memory. CPU and GPU allocations compete for
the same physical RAM on Strix Halo, so HIP's free-memory estimate alone is
not enough.
For example, 44 GiB available at load gives a 22 GiB automatic RAM cache and
allows an explicit limit of up to 40 GiB, even when HIP reports more free
memory.

Under a cgroup v2 memory limit, the ceiling budgets each kind of memory
against what it is charged to, as Gufo #2066 does, and is the smallest of
three terms:

| Term | Value | Applies |
| --- | --- | --- |
| `host_term_bytes` | `MemAvailable` less the larger of CMA pages (`CmaFree` and the page cache in the rest of the CMA area, logged as `cma_area_bytes` and `cma_page_cache_bytes`) and the reserve, less outstanding state | Always, except when `/proc/meminfo` is the cgroup's own view (LXCFS is mounted over it and `MemTotal` equals a `memory.max` on the path), GTT is not charged to the cgroup and the GTT term counts the state |
| `cgroup_term_bytes` | Room under the tightest `memory.max` (`memory.current` less reclaimable inactive file pages) less the reserve; less outstanding state too unless GTT is known not to be charged | Under a limit |
| `gtt_term_bytes` | `mem_info_gtt_total` less `mem_info_gtt_used` (all processes), less the reserve, and less outstanding state unless VRAM is the larger pool (a carve-out holds the state) | Under a limit, when amdgpu reports GTT, unless `/proc/meminfo` is the host's and the device heap (the larger of GTT and VRAM) falls short of `MemTotal` by more than the background floor (`gufo_mem::heap_covers_host`) |

Session state is GTT, unless a VRAM carve-out larger than GTT holds it.
Kernels without memcg accounting for GPU memory do not charge it to the
cgroup: on kernel 7.3.7 a 10 GiB `hipMalloc` succeeds under `memory.max` =
6 GiB with `memory.current` unchanged. Pinned host memory, where the RAM cache
lives, is charged. The server measures the charge instead of assuming it: the
sample taken when a text model starts loading is the baseline, and once the
process's own GTT (`drm-total-gtt` in its amdgpu fdinfo, each DRM client
counted once) has grown by 2 GiB, GTT counts as charged if the cgroup's
`memory.current` less anonymous and file pages grew by at least half as much.
The answer is kept for the process (`gtt_charged=yes|no`, `unknown` until
then). While it is unknown or yes, outstanding state comes off the cgroup room
too. The GTT term also guards the other direction: an LXCFS container whose
limit exceeds what the host has left still sees the GTT that other processes
hold. Where the heap covers host memory, the expert cache and lent state pages
are device pages (`hipMemCreate`), which GTT counts, so free GTT bounds them.
On a smaller heap they are managed memory and the RAM cache is pinned host
memory (`hipHostRegister`, `hipHostMalloc`), which GTT does not count: on
Strix Halo with ROCm 10.1, 4 GiB of each adds 4,096 MiB to
`mem_info_gtt_used` for `hipMemCreate` and `hipMalloc`, 187 MiB for touched
`hipMallocManaged` memory and nothing for pinned memory (Gufo #2165's
measurement). There, where `/proc/meminfo` is the host's (a systemd scope or a
Kubernetes pod), the host term already sees the host, and the GTT term does
not apply: a 20 GiB GTT with 16 GiB used leaves a 150 GiB pod's caches its
cgroup room, not 2.5 GB.
Without a cgroup limit nothing of this is read, and the ceiling is the host
term.

`event=ram_admission` itemizes the sample behind the runner's
`host_ceiling_bytes`: `host_available_bytes`, `cma_free_bytes`, under a limit
`cgroup_available_bytes`, `cgroup_limit_bytes`, `cgroup_charged_bytes`,
`cgroup_reclaimable_bytes`, `meminfo_total_bytes`, `meminfo_cgroup_view`,
`gtt_total_bytes`, `gtt_used_bytes`, `vram_total_bytes` and `gtt_charged`, then
`outstanding_state_bytes`, `host_reserve_bytes` and every term that applies.
The ceiling is the smallest term. When the runner's claim differs from the
logged sample's ceiling, `sample_ceiling_bytes` gives the sample's own: a
runner may clamp it further (Qwen 27B by HIP's free memory), and another
component may sample again between the claim and the log. In an LXC
container, `host_available_bytes` is LXCFS's figure and can exceed
`cgroup_available_bytes` by gigabytes: LXCFS counts the container's page cache
as available, while the cgroup term counts only clean inactive file pages.
Memory that another process claims after startup is not subtracted. When
other GPU servers share the machine, such as an image or speech server, set an
explicit `--cache-ram-bytes` that leaves room for their peak use; starting
them first only accounts for what they hold at that moment.
The RAM budget includes the cache's own metadata, including the disk tier's:
the in-RAM manifests, catalog records, dependency maps, token tries and the
store's per-file claim rows of every disk checkpoint, recovered ones
included. The **disk metadata
allowance** bounds that disk share at `max(budget / 32, 16 MiB)`, so a 1 GiB
budget allows 32 MiB and a 16 GiB budget 512 MiB; the startup line reports it
as `disk_metadata_allowance_bytes` (Gufo #1471).
Disk checkpoint tokens live only in **token tries**, compressed prefix trees
that store a shared prefix once: the catalog keeps one per compatibility
digest, and the prefix index keeps one for the loaded model. The serving
store's manifests hold no tokens: recovery hands each manifest's tokens to the
catalog's trie as it decodes it, and a new publication's store copy is
released once it is tracked and indexed. A conversation's tokens therefore
grow linearly with its checkpoints, and the allowance counts the trie bytes.
The catalog keeps its own trie rather than ranking on the index's, because it
tracks digests the index has not loaded, tracks publications before they are
indexed and keeps records the index drops; the loaded digest's tokens are
held twice, both linear and charged. What still grows with each checkpoint is
its chunk references: manifest chunks and the dependency map. Manifests on
disk keep their full token lists (Gufo #1476).
When a publication would take the tracked metadata over the allowance, other
disk checkpoints retire first, in the disk eviction order below, until the
publication fits with an eighth of the allowance to spare, at most 16 per
publication; the new checkpoint is never a candidate. Startup retires
recovered checkpoints over the allowance to the same mark before indexing
them. The allowance leaves the rest of the roughly 10% metadata room for
RAM-tier metadata, index nodes and in-flight persistence, which it does not
count: up to 16 captures held for the persistence queue (twice its depth),
each holding its tokens in its capture and in its write job, or 32 MiB at
262144 tokens. One ranking compares every pair of records under the serving
lock, each pair without comparing tokens, from a depth-first numbering of the
tries, so a pass ranks once and retires along that order; the spare eighth
lets several later publications fit without ranking. Disk checkpoints
restored within one `--cache-disk-bytes` turnover rank above every unrestored
one, so a new or RAM-served conversation's disk checkpoints retire first; the
allowance binds only on chunk-reference growth, so this matters only for
many or very long conversations. With the RAM cache off there is no
allowance.
The RAM budget excludes weights, execution states and Qwen's separate CPU
image-preprocessing cache (up to 128 MiB of retained encoded/RGB vectors plus
bounded metadata); this is not a limit on total server memory.

Where sessions map their state as rows are written (Qwen3.8 27B and the
dense Qwen3.5, Flash-Next, DeepSeek V4 Flash), the context they have not
written yet stays promised to them: host budgets leave it out
(`outstanding_state_bytes`). The RAM cache may still hold payloads in that
memory, on the same GPU pages sessions use, as in Gufo 0.36.0: both budgets
grow by the promised state (`borrowable_bytes`), and when a session needs a
page while free memory is at its floor, the cache evicts checkpoints and
lends it whole free pages, which map into the session without new memory
and come back when the session ends. The cache's own share
(`own_grant_bytes`, the grant without borrowing) may also grow on pinned
host pages; the rest only on those GPU pages. This needs a GPU heap that
covers host memory and pages the CPU can map (`backing=state_pages`);
elsewhere, with the RAM cache off, and for every other model the cache
keeps pinned host pages (`backing=host_pages`). Under host memory pressure
only pinned segments go back to the system: the GPU pages stay with the
cache ([implemented differently](development/PARITY.md#implemented-differently)).

The 32 GiB automatic cap limits default growth on a lightly loaded machine.
The 128-record safety limit bounds metadata and lookup work without requiring
more execution sessions. Neither guarantees a conversation count: roughly,
divide the byte budget by the retained bytes per conversation. Rows a
conversation's checkpoints share count once, so a deep conversation costs its
rows plus one private state per checkpoint.

Increasing context or sessions reduces the memory left after loading, and
with it both budgets, exactly when checkpoints grow. On Flash-Next with
`--sessions 2` at 262144 context, 14.8 GB remained after loading: a 7.76 GB
automatic budget against 5.70 GB checkpoints at 200k tokens, so only one deep
conversation stays retained **(measured)**. A newer conversation's stable
boundary then replaces the older one's checkpoint; only optional intermediate
and retry copies are refused. This is a hardware ratio, not a cache policy:
weights, execution states and the OS leave no more memory. To keep more deep
conversations:

- Raise `--cache-ram-bytes` towards the reported `max_bytes`: about 10.5 GB
  here, enough for a 200k-token checkpoint plus a 50k one instead of only the
  first.
- Run fewer `--sessions`: each Flash-Next session at 262144 context holds about
  6.3 GB of state that the cache can use instead.
- Add `--cache-disk` so checkpoints that leave RAM can still be restored from
  disk. Checkpoints of any size stream through the internal buffer.

See Gufo #343.

A checkpoint that cannot fit in the RAM budget is kept on disk only, or not
at all without `--cache-disk`. A capture whose new payload (`bytes`, the rows
and state no RAM checkpoint already holds) is larger than the whole RAM
budget is never held in RAM: it is captured for disk only, its completed rows
read in place from the session. Its metadata and its staged private state and
tails both reclaim RAM checkpoints on a full ledger and retry. This disk-only
capture, and the disk fallback of one that found no RAM room after eviction,
take RAM checkpoints in this order (Gufo #1479):

1. Unused generated copies, as any pressure does.
2. RAM checkpoints whose tokens the capture extends and that already have a
   disk copy at the same tokens, input identity and purpose, shallowest
   first. The next turn restores the deeper disk checkpoint, and another
   prompt that reaches one of them restores it from disk.
3. All other checkpoints, in the usual pressure order. That order keeps a
   shared system/tools prefix with no disk copy longer than stale leaves.

They never take the checkpoint the turn restored from, this turn's edit
boundaries, branch points or forks, or a checkpoint a disk write still pins.
With the RAM cache on, staging does not wait for queued writes: a write
cannot start while the capturing request keeps the model busy until its
500 ms yield runs out. In Gufo, as of November 2026, the CPU agent-loop test
measured a 544 ms stall from such a wait and no gain in reuse.

When the disk capture finds no room on disk either,
`capture_refused reason=over_budget` names the `site`. A deeper checkpoint
that shares chunks with an earlier one can have a new payload that fits the
budget and a total that no longer does. It tries RAM, finds no room after
eviction and logs `reason=byte_capacity`, with the disk fallback's outcome in
`site` (Gufo #1478). Either way the budget bounds the deepest conversation
RAM keeps, not just how many: size an explicit `--cache-ram-bytes` to at
least the bytes per token times the longest conversation, plus the private
state and about 10% headroom. Flash-Next with MTP holds about 27.5 KiB per
token ([load and run](models/qwen3.8-flash-next/README.md#load-and-run)), so
262,144 tokens need about 7 GiB before that headroom. When an explicit budget
cannot hold the whole context (`--context`, or the model's native context),
the server warns once at startup with `event=ram_budget_below_context` and
the `covered_tokens` it can hold. `covered_tokens` is an upper bound: it
ignores metadata the ledger already charges and assumes a single
conversation.

Checkpoint size scales with retained tokens and differs sharply between
models: roughly 0.5 GB at 5k tokens on Flash-Next, and 3.7 GB at 24k tokens on
Qwen3.8-27B **(measured)**. See Gufo #259.

RAM eviction follows the order above. Disk eviction remains global
least-recently-used, without conversation or rebuild-cost awareness.

### Component-cache budgets

Every model uses the cache options with these meanings:

| Option | Meaning |
| --- | --- |
| `--cache-ram-bytes` | The automatic and explicit sizing above, as a cap. Up to about 89% of it is backing for checkpoint state, rows, partial tails and idle-session spill, committed in pinned 64 KiB pages as needed; the rest is reserved for cache metadata, which grows with use. There is no separate spill budget. |
| `--cache-ram-reserve-bytes` | Host RAM the cache leaves to the OS and other processes, 4 GiB by default. When given, the automatic budget is everything above it, without the 32 GiB cap, and the cache gives memory back when other processes push available RAM below it. The free-page floor of cache growth is the background floor plus the larger of 4 GiB and the reserve. As Gufo's. |
| `--cache-ram-warm-bytes` | Free backing committed before readiness and kept through idle periods, within the RAM budget: the first captures, and those after a pause, find it ready. By default the model's: 2 GiB for dense Qwen (the 27B) and DeepSeek V4 Flash, where it saves a freshly started server 1 to 2% in time to first token for 1.5 GiB more pinned memory while idle, and 512 MiB for the other models; 0 commits nothing before the first prefill and returns all free backing when idle. Gufo commits a fixed 2 GiB for every model. |
| `--cache-disk-bytes` | Counts referenced, temporary, orphaned and use-history files. A lower budget at startup removes temporaries and orphans, then applies the runtime's lineage-aware eviction order with the persisted use history. |
| `--cache-disk-max-age` | Retires a disk checkpoint whose last store or restore is older than the limit, through the same retirement as eviction, which removes its manifest and token list with it. Runs at startup, before the metadata and budget trims, and on each idle scheduler tick. Each catalog record carries a wall-clock stamp; the use-history file keeps it across restarts, and a record without one dates from its manifest's modification time. Pinned checkpoints wait for a later tick. RAM checkpoints are unaffected, so a RAM copy evicted later can be written to disk again as a new store. As Gufo's (#2061). |
| `--cache-disk-staging-bytes` | Ignored, with an `event=option_ignored` warning. Disk transfers use an internal 8 MiB pinned buffer; checkpoints of any size stream through it. Writes take turns in two 1 MiB pieces of it, one read while the other is checksummed and written (the piece size did not change write speed in Gufo, #562); restores read and check eight pieces in parallel while copying others out. |
| `--cache-disk DIR` | Owned by one server. A second one fails at startup, before committing its RAM budget, with an ownership error naming the directory. |

Each Flash-Next checkpoint holds about 132 MB of private state, so below a
budget of about 19 GB that state caps the checkpoint count under 128; only
larger explicit budgets can reach the record limit.

The backing is committed in segments of at least 128 MiB, large enough for two
of the model's largest payloads; a payload stays within one segment. Before
readiness the server commits free backing of `--cache-ram-warm-bytes`
(the model's default: 2 GiB for dense Qwen and DeepSeek V4 Flash, else
512 MiB; Gufo commits 2 GiB). Before a prefill, a helper thread
commits segments until the free committed backing reaches 2 GiB (prefills of
at least 512 tokens) or the model's short target, 1 GiB for dense Qwen and
DeepSeek V4 Flash and 512 MiB for the others, as Gufo grows ahead of a
prefill (Gufo: 2 GiB or 1 GiB); a capture
that still finds no free space commits a segment itself and pays for it on its
own thread. A segment whose checkpoints all left the cache stays committed
while the server works; after 30 s without prefill, capture or restore, free
segments beyond the warm backing go back
([implemented differently](development/PARITY.md#implemented-differently)).
A step is skipped while the host would keep less than its reserve available
(4 GiB, or `--cache-ram-reserve-bytes`), or
while registering the segment's pages would take the device heap below its
4 GiB dispatch reserve (`schema=component-cache-v1 event=backing_limited`);
the cache then works within what it has committed, evicting as at a full
budget, and tries again a second later. Pages that HIP refuses to pin are used
pageable.

## The disk tier

`--cache-disk DIR` adds a second tier that survives restarts. A checkpoint
written before a restart restored a 24,866-token prompt in 1.8 s against about
50 s for a cold prefill **(measured)**.

The directory holds Gufo's component format: a `LOCK` file held for the
server's lifetime and, under `v2/`, a manifest per checkpoint (its
compatibility identity, input identity, tokens and components) with chunk
files of shared rows and files of private state, all checksummed and
published atomically. A checkpoint shares the chunk files of the checkpoints it
extends. Startup reads the manifests, not the payloads; a restore checks each
file's checksum before the model sees it, and a corrupt checkpoint gives way
to the next candidate. The compatibility identity names the GPU architecture
on any device but gfx1151 (`device_arch=<arch>`, `unknown` when the device
query failed), so a checkpoint written on another GPU never restores here;
gfx1151 keeps the bare identity, so checkpoints written before the line
existed still restore. Startup logs the architecture as
`event=device_identity`. Writes and restores stream each checkpoint through the
8 MiB staging buffer: writes move one 1 MiB piece at a time, restores read and
check eight pieces in parallel while copying others out, and a piece is read
again only after its copy finished. Files of the earlier rusty-gufo format
(`*.kvc` in the directory itself) are neither read nor removed; delete them by
hand.

A Flash-Next checkpoint is thousands of files: 157K tokens are 4.45 GB in
18,672 files, mostly 256 KiB. With four helper threads hinting the files ahead
of a restore that read, checked and copied them in order, that restore took
1.3–1.4 s with the files on disk and 0.85 s from the page cache, against
8.7–9.9 s when one thread hinted each file in turn **(measured, NVMe under
dm-crypt)**. As in Gufo 0.36, sixteen helpers now hint the files ahead of eight
readers. A disk restore runs on the scheduler thread and stops every running
request while it reads, so a request admitted while others run, whose
checkpoint is only on disk, first waits once while a worker reads the
checkpoint's files into the page cache (`event=disk_warm`,
`event=disk_warm_wait`); the read is skipped when it would take free pages the
host keeps (`skipped=floor`).

Where the model's restores have the GPU's SDMA copy engine (HSA async copy,
outside every stream and compute queue), a request admitted while others
decode restores beside them when the restore would take longer than 10 ms and
than their decode round (Gufo #1291): a worker thread runs the restore's
reads, checks and copies while the scheduler keeps stepping the decoders;
only the adapter's `begin_restore`, `validate` and `invalidate` run on the
scheduler thread. Inside that scope, restore leases copy on the engine; on
the priority restore streams each copy would wait behind a whole decode graph
(in Gufo a 2.2 GB disk restore took 2.6 s beside decode instead of 0.25 s).
A shorter restore runs inline, as without the engine: beside, it would wait
for the round in progress. A disk restore beside decoders also waits, on its
worker, for the backing its capture needs, so the capture does not wait for
it with every decoder. Since the restored history shares no RAM chunks,
the capture after a disk restore needs backing for the whole checkpoint: the
restore, and the warm-up before it, ask the backing to commit it ahead.

A checkpoint larger than the RAM budget still reaches the disk tier: the rows
the session lends go to the disk writer directly, and only private state and
partial tails pass through RAM backing.

**A request waits for a checkpoint still being written** when its prompt
extends it, the checkpoint saves more than 4096 tokens over what a lookup
reuses now, and recent prefill steps say how long prefilling them would take.
It waits at most that long, and at most 120 s, and resumes as soon as the
write finished or the prefix is available otherwise; `event=publication_wait`
logs `stage=start` and `stage=end` with the `release` reason (`not_pending`,
`available`, `cost_bound` or `cap`), or `stage=skip release=no_estimate`
before any prefill was measured. Agent loops whose next turn arrives while the
previous checkpoint is written to disk restore it instead of prefilling the
conversation again.

**A turn also waits for a smaller write that reads its session in place**
(Gufo #1480). A disk-only capture of a checkpoint larger than the RAM budget
reads its rows from the session, so its write fails if the session is taken
for another prompt first: an agent's next turn that re-renders the reply, or
another conversation that needs the only free session. Before that happens,
the request waits for each such pending write that saves more prefill than
restoring it from disk costs, by the model's cost estimate; models without a
cost estimate do not wait. A write of its own conversation is worth at most
5 s, another conversation's at most 1.5 s, and when another conversation's
write saves the most, only the writes the writer runs now or next are
awaited, not a backlog behind them (Gufo #1482). Each time a write settles,
the request checks again what the rest still save and stops once none is
worth it. It then restores what the writes published, and drops the queued
writes of the session it takes before their disk admission evicts anything
(`event=persistence_incomplete reason=retired`). In Gufo, as of November
2026, Flash-Next replays of branch switches published a 2.1 GB side-branch
write about 0.9 s into such a wait, which kept that branch's 34 s of
prefill. Running requests keep decoding beside the wait; a cancelled
request stops waiting after their next decode round or the next finished
write ([implemented differently](development/PARITY.md#implemented-differently)).
`event=disk_write_awaited` logs each wait
with its `outcome`; after a timeout, the next 1, 3, 7, then 15 waits for that
session are skipped (`outcome=backoff`), so a write that never finishes in
time costs at most 5 s per 16 turns. In Gufo, as of November 2026, the CPU
agent-loop test waited 43 to 78 ms per turn for its 3.7 to 6.3 MB writes.

A finished request retains its exact executed frontier, generated tokens
included, as a generated checkpoint when the budgets allow it; the disk tier
writes it during idle work, so it survives RAM eviction and restarts. The
capture runs after the request completed while the device is idle, and the
next admission waits for it. Before its first restore a generated copy uses
free capacity or replaces an older unused frontier and leaves room for one
more capture; prompt captures reclaim it first. Each generated copy is a turn
end that an edit or a branch restores, so a queued one coalesces into newer
ones only when the disk queue has no room for the next write, keeping the two
most recent; that write may belong to another conversation. A larger turn end
coalesces as many older ones as it needs to fit. A writer that falls behind
delays turn ends instead of dropping them.

**Prompt checkpoints on disk are spaced at least 2048 tokens apart.** A conversation
advances a few hundred tokens per turn, so writing every turn serialises, fsyncs
and retains a nearly identical checkpoint. A checkpoint less than 2048 tokens
past the longest stored entry that is still a prefix of it is not written and
is logged as `event=persistence_refused reason=min_step`; the RAM tier still
retains it. When RAM does not retain it either, the device state is not copied
at all, so a skipped checkpoint costs no capture time on the request path.
Learned shared-prefix boundaries, generated frontiers and RAM checkpoints
demoted to disk under pressure are exempt (logged `spacing_exempt=1`). On a Qwen3.8-27B functional run this cut disk writes
from 31 to 5 and written bytes from 6.97 GiB to 1.37 GiB **(measured)**.

The trade-off is what a disk-only restore resumes from when no generated
frontier was written (a full queue or budget, a refused capture). After a
restart, or once RAM evicted the conversation, a request then restores the
nearest stored entry and re-prefills up to 2048 tokens plus its own turn,
instead of resuming exactly at the previous frontier. Greedy output is unchanged. Sampled output can
differ from the pre-restart response, because the re-prefilled gap follows
different chunk shapes, as with any partial hit. Plain continuation from RAM is
unaffected.

Disk eviction is lineage-aware (Gufo #1183): superseded history leaves first
(a generated frontier with three newer generated frontiers of its lineage),
then conversations not reused within one disk budget of newly admitted bytes,
by the access recency of their newest descendant and the admission of any
prefix no other branch shares, so a prefix published after its leaf ranks
with the leaf instead of outliving it (a restored prefix lends no recency);
within one recency covered entries go before leaves and forks, and ties free
the most unique bytes. A checkpoint published after its nearest stored prefix
was restored continues that conversation, so it takes the prefix's restore as
its own reuse, which expires with it (Gufo #1605): otherwise a disk-only
conversation's newest checkpoint, unread until the next turn, would leave
before the covered restore point, and that turn would fall back to it. A
prefix that another conversation's checkpoints extend lends nothing
(generated frontiers off the path are dropped turns, not other
conversations), or every request restoring a shared system prompt would rank
with resumed conversations. The lent reuse is not a read: admission still
keeps an unread ancestor of the incoming write. Each eviction for a new write logs
`event=disk_entry_evicted reason=admission`, each one for the disk metadata
allowance `reason=metadata`, each one for `--cache-disk-max-age`
`reason=max_age`. Use history, with the wall-clock time of the last store or
restore, lives in checksummed 48-byte files under `v2/uses` (16- and 40-byte
files of earlier versions still read), counts against the budget and survives
a clean restart.

Do not share a directory with another model server: the cache removes files
it does not reference, including another server's checkpoints and writes in
progress.

## What invalidates reuse

Anything that changes the token prefix. In practice:

- **Tool definitions** — adding, removing or reordering changes the prompt head
  and invalidates everything after it.
- **System prompt** — including anything volatile inside it, such as a
  timestamp or a working directory.
- **Response schema** — `response_format` is rendered into the prompt.
- **Images** — changing, removing or moving an earlier image invalidates
  checkpoints after it. Appending a new one does not.
- **Reasoning the client cannot replay** — thinking is on by default for Qwen
  and `reasoning_content` is not part of the OpenAI schema, so an ordinary
  client omits it when sending the conversation back. The server retains each turn's
  boundary before the assistant opening, so the next turn can reuse the prior
  history and process the rewritten assistant plus new input. That boundary
  must be saved on warm hits too; retaining only the old resume point caused
  cache reuse to stop advancing for the rest of the session. See Gufo #335.

- **Text adapter selection** — each selection of LoRA adapters and steering
  vectors with their scales ([text adapters](SERVER.md#text-adapters))
  caches its prompts apart from stock and from other selections: another
  selection never matches, aligns to or restores its live frontiers,
  checkpoints or disk records. A replayed answer aligns only to a frontier
  sampled with the same selection, and `cache_capture: false` restores only
  from its own selection's checkpoints (Gufo #1536).

These do **not** invalidate reuse **(measured)**: changing `temperature`,
`top_p`, `seed`, `max_tokens`, penalties or `stop` between turns; streaming
versus not, which reuse identically and interoperate within one conversation.

`cache_prompt: false` on `/v1/chat/completions`, `/v1/responses`,
`/v1/completions` or `/completion` bypasses lookup for a single request. The
result can still populate the cache. `null` keeps the default, `true`.

`cache_persist: false` on the same endpoints keeps one request's checkpoints
in RAM only: nothing it captures is written or staged for the disk tier, so
they are lost on eviction or restart. It still reads disk checkpoints, and it
does not stop a later request without the flag from persisting the same
prefix. `null` keeps the default, `true`. Responses echo the applied value as
a top-level `cache_persist`; see [the server guide](SERVER.md).

`cache_capture: false` on the same endpoints makes a request read-only with
respect to the cache: it still restores matching RAM or disk checkpoints when
`cache_prompt` is `true`, but captures no prompt, grid, shared-prefix or
frontier checkpoints in RAM or on disk, does not split prefill passes for
intermediate checkpoints, and releases its session state on completion or
cancellation without indexing a live frontier. Continuing another session's
idle live frontier in place would discard it on release, so the request takes
another slot and recomputes whatever no RAM or disk checkpoint covers. With
shared session state it first reclaims, while that frontier stays pinned, only
state no disk write reads: it never waits for or drops a write to fit beside
it, though a race with another admission can leave that reclaim short after it
freed idle frontiers. It still takes a slot, so it can evict the coldest idle
frontier like any other request; when that is the frontier it matched, or that
state cannot make room, it continues that frontier in place instead of
recomputing it. It can still wait behind a capturing peer's shared-prefix
checkpoint, which that peer captures, and restoring a checkpoint refreshes its
recency. On a model that is not split-invariant, its reply can differ in bits
from the same request with capture, since it does not end prefill passes at
checkpoint targets (as `cache_prompt` can already). `null` keeps the default,
`true`.

## Observing it

Cache lines start with `schema=component-cache-v1`:

| Log line | Meaning |
| --- | --- |
| `event=configured` | RAM, staging and disk budgets at startup and the `disk_metadata_allowance_bytes` (0: none), with the automatic budget and the most an explicit `--cache-ram-bytes` may claim; `owned_manifest_bytes` of recovered disk manifests; `ram_cache=on` or `ram_cache=off`, and `disk_backing_bytes` for the backing an off cache keeps for disk captures; `borrowable_bytes` of promised session state the cache may hold, and `own_grant_bytes`, its own share |
| `event=ram_admission` | the startup RAM sizing: requested and granted bytes, the host ceiling and the sample and terms behind it (see [Limits](#limits)), recovered `owned_manifest_bytes` (counted once inside the budget), slot pins, staging, the ledger, `borrowable_bytes` and the `additional_bytes` still to allocate |
| `event=state_lending` | at shutdown, with state pages: `sheds`, the checkpoints evicted so sessions could borrow their pages back; a shed skips the checkpoints an in-flight RAM restore found, since the restore pins their pages |
| `event=ram_cache_refused` | warning before a load refusal for RAM: the sessions leave the cache nothing above the host reserve. Reports `sessions`, `budget_bytes` when the slots could not allocate under the budget, and the host sample before they allocated: `host_available_bytes` (`MemAvailable`), `cma_free_bytes`, the cgroup and GTT figures under a container limit, `outstanding_state_bytes`, `host_reserve_bytes`, each term that applies and `host_ceiling_bytes` (see [Limits](#limits)) |
| `event=host_pressure_release` | warning: the idle scheduler found `MemAvailable` below the host reserve (the larger of `CmaFree` and 4 GiB or `--cache-ram-reserve-bytes`; another process took memory) and the RAM cache gave memory back. Reports `shortfall_bytes`, `wanted_bytes` (shortfall + 2 GiB), `released_bytes`, `evicted` checkpoints, `ms` and the host sample. Logged on each release, and once when nothing more can go |
| `event=ram_cache_trimmed` | an explicit `--cache-ram-bytes` exceeds what the host keeps above its reserve (4 GiB or `--cache-ram-reserve-bytes`) after the sessions allocated; reports `requested_bytes` and the granted `capacity_bytes` |
| `event=option_ignored option=--cache-disk-staging-bytes` | the staging option is ignored; disk transfers use the internal buffer |
| `event=backing_prepared`, `event=backing_grown`, `event=backing_released reason=idle` or `reason=host_pressure` | committed backing: the pool was created (with its `capacity_bytes` and `backing=state_pages` or `host_pages`), grew ahead of a prefill or for a capture (`acquire_ms`), or gave free segments of pinned host pages back when idle or, with whole free state pages (`state_pages`), under host memory pressure; each reports `committed_bytes` |
| `event=backing_limited reason=own_share` | with state pages: a segment of pinned host pages would take the cache past its own share (`own_grant_bytes`); it grows on state pages only |
| `event=backing_limited reason=host_reserve` or `reason=device_heap_reserve` | the backing stopped growing below its budget, because the host would keep less than its reserve available (4 GiB, or `--cache-ram-reserve-bytes`) or the device heap less than its dispatch reserve |
| `event=acquire` | a request's reuse (`live`, `ram`, `disk` or `none`), the restored tokens and bytes, the `remapped_bytes` of them a restore took by mapping the pages a checkpoint keeps instead of copying, and `restore_ms` |
| `event=restore_failed` | restoring the candidate at `tokens` failed with `reason`; the request tries a shallower candidate or prefills from the start |
| `event=restore_source_evicted` | another capture evicted the checkpoint at `tokens` while it was being restored; the restore is kept |
| `event=row_storage` | at startup: `mode=shared_pages` where checkpoints of a model that supports it keep the session pages their rows live in instead of copies (demand-mapped session state and a GPU heap that covers host memory), else `mode=backing` |
| `event=remap_barrier` | at shutdown, once a remap barrier ran: `settles`, those that gave up waiting for a quiet device (`unquiet`), those whose translation flush failed (`unflushed`), and `total_us` |
| `event=cost_estimate` | Qwen 27B and dense Qwen3.5, Flash-Next and DeepSeek V4 Flash: the fixed calibration's estimated `prefill_ms` for the prompt rows after `from` and `restore_ms` for the restored bytes, beside the measured times; it changes no retention or capture policy (Gufo #1183), and the same calibration bounds the wait for an in-place disk write (Gufo #1480) |
| `event=captured`, `event=capture_failed` | a checkpoint was captured (`capture_ms`) or failed |
| `event=capture_refused` | a checkpoint capture found no room. `reason` says where it was meant to go: `byte_capacity` (its new payload fit the RAM budget, but RAM had no room after eviction), `over_budget` (its new payload is larger than the RAM budget, so disk only) or `ram_off` (`--cache-ram-bytes off`, disk only). Then `tokens`, `bytes` (the capture's payload), `budget_bytes` (the RAM budget), `site`, `requested_bytes` (what that site asked for) and `ledger_ram_bytes` (RAM the cache had charged); where the backing is committed as captures need it, also `backing_committed_bytes` (backing committed so far), `backing_surrendered_bytes` (the part of it given back to the host under memory pressure, `event=host_pressure_release`, which holds no payload until it is committed again), `backing_capacity_bytes` (the payload capacity the backing can grow to: about 90% of the budget, the rest is kept for index and metadata) and `backing_limited` (the reserve that stops it growing now: `host_reserve`, `own_share`, `device_heap_reserve`, or `none`). `byte_capacity` with `ledger_ram_bytes` far below `budget_bytes` and a `backing_limited` reserve means the host, not the budget, ran out: the budget is measured once at startup, while the backing grows only while the host keeps its reserve (`event=backing_limited`). With `backing_limited=none` and `backing_committed_bytes` at `backing_capacity_bytes`, the cache is full. `site` is where it stopped: `ram` (no disk fallback: no disk cache, or a grid kept in RAM only), `disk_step` (the disk fallback already holds a checkpoint within its step, so only RAM was refused), `not_persisted` (no disk cache, with `over_budget` or `ram_off` only; the request is not persisted; the runner cannot lend rows to a disk write; or a grid is not the request's disk grid), `metadata` (the disk capture's metadata admission), `pending_full` (the metadata or staging admission found no room while every pending-write slot was taken, so it evicted nothing; defensive, see [KV cache internals](development/KV-CACHE-INTERNALS.md#generated-frontiers-and-retention)), `staging` (staging private states and tails, after eviction and, with the RAM cache off, after waiting) or `other` (any other resource refusal) |
| `event=snapshot_skipped` | a request did not keep a checkpoint at `tokens`: `reason=0` byte capacity, `1` capture failure (including a refused capture), `2` a payload that does not match its reservation; `bytes` is the capture's payload |
| `event=retention` | a record admitted, refused, removed or touched, with numeric `action`, `reason` and `purpose`, its `tokens` and the bytes freed |
| `event=disk_restore` | a disk restore's bytes and pieces with its stream, filesystem, checksum and staging times; `filesystem_ms` and `checksum_ms` add up the parallel readers' time, so they can exceed the restore's wall time, and `stream_wait_ms` is the restoring thread's wait for copies |
| `event=disk_warm` | a request admitted while another prompt prefilled, or while others ran, found its checkpoint only on disk; a worker read its `bytes` into the page cache in `ms`. `skipped=floor` when free pages would drop below the host floor; `skipped=beside` when nothing else waited and the restore copies beside the running requests instead |
| `event=disk_warm_wait` | the request waited `wait_ms` for that read (`read=1`) or for the scheduler to go idle (`read=0`) before restoring |
| `event=published` | a checkpoint finished disk publication; `checkpoint_id` identifies the capture, `tokens` its boundary, `purpose` its kind (0 prompt, 1 generated, 2 grid, 3 learned) and `spacing_exempt=1` one the disk step did not apply to |
| `event=frontier_capture_refused` | the optional generated-frontier capture after a request did not run: `reason=headroom` when it would leave no room for the next capture, otherwise the `reason` and `site` of its `capture_refused`, or the error as `reason`; the live frontier stays usable |
| `event=persistence_refused reason=min_step` | debug level: a captured checkpoint is too close to an existing publication, as the disk step intends; includes `checkpoint_id` and `tokens` |
| `event=persistence_skipped` | a checkpoint was not queued for writing to disk. `source`: `capture` (a disk capture), `checkpoint` (a RAM checkpoint written through) or `demotion` (a RAM checkpoint demoted under pressure, which is then dropped). `reason`: `disk_step` (captures only: another checkpoint landed within its disk step first), `pending_full` (every pending-write slot is taken), `ancestor_failed` (captures only: the queued write it inherits chunks from failed or was dropped) or `queue_refused` (the persistence queue declined it: stopped, a duplicate of a queued write, a dependency no queued write holds, rows retired since capture, or no room); with `tokens` |
| `event=disk_write_awaited` | a cold acquire waited for disk writes that read its session in place: the deepest-saving write's `tokens`, whether it is a prefix of the prompt (`own`), `writes` (in-place component writes, one per append-row component of each checkpoint), `checkpoints` (the checkpoints awaited), `limit_ms`, `waited_ms` and `outcome`: `published` (at least one awaited checkpoint is on disk), `failed` (none is; also a write that published and was evicted at once), `timeout` (none published within the limit), `cancelled`, `backoff` (skipped after a timeout) or `error` (the wait could not run; a warning with `error`) |
| `event=persistence_incomplete` | a queued disk write did not complete: it was superseded, its sources were retired, the write failed, or the queue stopped at shutdown. Reports `checkpoint_id`, `tokens` (0 when the cache no longer tracks the job) and `reason`: `superseded` (a newer queued write covers it, or it was discarded before it started), `retired` (a cold acquire or a state reclaim discarded it before it started because it read the session's retired rows in place), `dependency_lost` (a write whose files it shares did not publish them), `stopped` (at shutdown) or `failed` with the `error`. Gufo names only `retired` |
| `event=persistence_refused reason=allocation` | the disk write's job metadata could not be allocated, for example because metadata filled the byte budget; the reply completes without that checkpoint |
| `event=live_frontier_refused reason=allocation` | the live frontier's index record could not be allocated even after reclaiming; the reply completes and the next turn restores from a retained checkpoint, if any, or prefills |
| `event=in_pass_unsupported` | the adapter could not take a checkpoint at `tokens` inside a prefill pass (`cached_tokens` is the reused prefix); the pass ends there and the checkpoint is captured after it |
| `event=staging_waited` | `--cache-ram-bytes off`: a disk capture waited `waited_ms` for queued writes to release the capture backing |
| `event=staging_exhausted` | a disk capture found no room in the capture backing after eviction and, with the RAM cache off, after waiting. Reports `tokens`, `staged_bytes`, `held_bytes` (backing captures hold, RAM checkpoints included when the RAM cache is on), `backing_bytes` (the pool staging allocates from: the RAM budget with the RAM cache on, else the disk-only capture backing), `waited_ms`, whether it was an exact `frontier`, `ram` (1 with the RAM cache on) and `ancestor_tokens` (the disk ancestor it inherits chunks from, 0 for none) |
| `event=ram_budget_below_context` | warning at startup: an explicit `--cache-ram-bytes` cannot hold a checkpoint of the whole context, so deeper checkpoints are captured for disk only (see [Component-cache budgets](#component-cache-budgets)). Reports `budget_bytes`, `covered_tokens` (the deepest checkpoint the budget holds), `context_tokens`, `bytes_per_token` (append rows) and `needed_bytes` for the whole context, private states and windows included. `covered_tokens` is an upper bound: it ignores metadata the ledger already charges and assumes one conversation |
| `event=disk_evicted reason=budget` | startup applied the lineage-aware eviction order with the persisted use history to fit a lowered `--cache-disk-bytes` |
| `event=disk_evicted reason=metadata` | startup retired `entries` recovered disk checkpoints to fit the disk metadata allowance; reports `metadata_bytes` and `allowance_bytes` |
| `event=disk_evicted reason=max_age` | startup or an idle tick retired `entries` disk checkpoints older than `--cache-disk-max-age`; reports `max_age_s` |
| `event=disk_over_metadata_allowance` | warning: recovered disk metadata still exceeds the allowance after startup eviction, for example because entries are pinned |
| `event=disk_entry_evicted reason=admission` | a disk write needed room and retired one entry: its `tokens`, `checkpoint_id`, `purpose`, `payload_bytes`, and whether it was `superseded` history or `reused` within one disk turnover |
| `event=disk_entry_evicted reason=metadata` | a disk checkpoint was retired so a publication or recovered entries fit the disk metadata allowance; same fields as `reason=admission` |
| `event=disk_entry_evicted reason=max_age` | a disk checkpoint was retired because its last store or restore is older than `--cache-disk-max-age`; same fields as `reason=admission` |
| `event=disk_over_budget` | the directory still exceeds `--cache-disk-bytes` after startup reclamation and eviction; publication is refused until it fits |
| `event=disk_reclamation_failed` | warning, once: startup orphan reclamation failed with `reason`; publications and eviction go on |
| `event=disk_metadata_retirement_skipped` | warning: disk metadata still exceeds the allowance after a publication was tracked and the retirements it allows ran, for example because entries are pinned; reports `metadata_bytes` and `allowance_bytes` |
| `event=disk_use_history_flush_skipped` | warning at shutdown: `entries` disk checkpoints' use history could not be written; eviction then ranks them by their older history |

Per-request outcomes appear in the completion log as `cache` (`memory`,
`disk` or `miss`), `cached_tokens`, `cache_restore_ms`,
`shared_prefix_wait_ms` and, on a miss, `cache_miss_reason`,
`common_prefix_tokens` and `nearest_checkpoint_tokens`. The Chat Completions
`usage.gufo` object reports `cache_hit`, `cache_disk_hit`,
`cache_miss_reason`, `cache_common_prefix_tokens` and
`cache_checkpoint_tokens` (the last three on a miss), `cache_restore_bytes`,
`cache_restore_ms` (bytes and milliseconds restored on a hit),
`cache_snapshot_bytes`, `cache_snapshot_ms` (the checkpoints this request
retained and the time to capture them, also reported when a stop or cancel
path retains the prefix), `cache_disk_queued_bytes`, `cache_disk_enqueue_ms`
(checkpoint bytes handed to disk publication and their enqueue time) and
`shared_prefix_wait_ms` (time spent waiting for a concurrent request, part of
`queue_ms`). `cache_shared_bytes` is deprecated and always 0. The
llama.cpp-compatible `timings` object has `prompt_n` (newly processed) and
`cache_n` (reused). Miss reasons are `no_checkpoint` (no stored prompt shares
a token with the request), `no_compatible_boundary` (one does, but no
restorable boundary covers it; `cache_common_prefix_tokens` is then the
longest agreement and `cache_checkpoint_tokens` the deepest compatible
boundary), and `disabled`.

`usage.gufo.component_cache` reports the request's reuse, the deepest live,
RAM and disk boundaries it found, the selected and prefilled tokens, the
restored bytes and the `remapped_bytes` of them that took no copy, its
captures with their bytes and `captured_checkpoint_ids` (with
`shared_payload_bytes`, the captured bytes that share their session's pages,
part of `borrowed_capacity_bytes`), idle-session spill, and the cache's
ledger by category. Match the request-local checkpoint IDs to
`checkpoint_id` in publication and refusal lines: an earlier request's
asynchronous write may finish after the current response. IDs belong to one
server lifetime; correlate each restart separately.

Reading them:

- `cache_n` growing turn over turn while `prompt_n` stays flat is healthy
  reuse.
- Concurrent requests with a shared prefix: one has `shared_prefix_wait_ms`
  zero and prefills the prefix; the others wait, then report the prefix in
  `cache_n` and only their own tail in `prompt_n`.
- `cache_n` **pinned** at the same value while `prompt_n` grows every turn is a
  checkpoint that stopped advancing. See Gufo #335.
- A large `cache_common_prefix_tokens` on a miss means a long prefix agreed and
  could not be resumed from: a mid-history edit, or an evicted checkpoint.

Internals (code map, invariants, verification) are in
[KV cache internals](development/KV-CACHE-INTERNALS.md).

## Known gaps

Tracked in Gufo under #336, with the reports #331, #335, #259, #267, #275,
#300 and #318.
