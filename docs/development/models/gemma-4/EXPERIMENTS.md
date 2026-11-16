# Gemma 4 experiments

What has been tried on this engine for Gemma 4. The extension's own
development notes are in its
[repository](https://github.com/franzmoca/gemma4-gufo-extension/tree/a31ce42/docs/models).

## How the port differs from the extension

- **One stream per model.** Every session's work runs on the model's stream
  under its lock; gufo-hip lets a kernel use only buffers of the stream it
  runs on. The experts run on a second stream beside the dense MLP, forked
  and joined as in the extension, so the arithmetic is unchanged.
- **Routing in three launches.** The extension routes a decode row in one
  kernel that also builds the expert groups. gufo-hip's launch contract
  cannot yet express an index buffer derived from another index output of the
  same launch, so routing, the expert counts and the groups run as three
  launches. A proposed fix: an index derivation in gufo-hip and a
  `derived_from` on an output of the same launch in the kernel contract.
- **Copies.** The component cache's captures and restores run the
  extension's `CopyRuns` gather: a slot's copies launch together at the
  first wait for one of them (or when 1,024 runs are queued), through the
  `copy_runs` launcher, whose runs gufo-hip checks
  (`cache_backing::CopyRuns`). The extension also launches a batch early
  when the previous one has finished; here the cache waits after at most 16
  transfers, so a batch carries at most 16 of them. A run gufo-hip cannot
  gather (pageable pages, unaligned) takes a gufo-hip copy instead. The
  draft head's row order and table rows are gathered with a row-gather
  kernel.
- **Cache copies wait for the whole stream.** The extension gathers on a
  copy stream of its own and its executor records a fence per session, so
  a capture waits only for its own session's queued writes. Here the gather
  runs on the model's stream, because gufo-hip lets a kernel use only
  buffers of the stream it runs on, and forwards hold the model's lock until
  their logits are read, so a capture waits for another session's prefill
  step in flight. Fences would need both a gather on a side stream ordered
  by a per-session event (trusted base) and a model lock released between
  forwards.
- **In-pass checkpoints** are resumable: the step returns at its boundary
  (`TextPrefillProgress::Boundary`) with the session synced there and the
  rest of the step as lookahead, the pool captures the slot, and
  `resume_prefill` adopts the looked-ahead rows. The extension does the same
  inside `PrefillThrough` around its consumer callback.
- **Cache guards.** The extension's executor calls the slot's guard before
  each forward and key move; here the runner calls it before each engine
  call that writes rows, for the rows that call may write (prefill from the
  step's offset, a decode cycle's 16 verification rows) and the ring slots
  they evict. The adapter lends no rows, so the guard preserves nothing
  either way; it still ends a cancelled lease.
- **Logit candidates.** The adapter clears the candidate workspace before
  every launch (about 0.5 MB for 16 rows); the extension clears it once.
- **Sliding caches** always hold the full ring, also for a context shorter
  than the ring.
- **Vision upload** stages the weights through two pinned 16 MiB buffers; the
  encoder runs under a lock, so it can be shared between requests.

## Measured

Single runs on 26B-A4B UD-Q4_K_M against the extension's probe, not clean A/B
measurements:

| Change | Before | After |
| --- | --- | --- |
| Experts on a second stream | decode 53.1 against 54.7 tokens/s | 57.0 against 57.6 tokens/s |
| `CopyRuns` gather for the component cache (a 5,968-token conversation, `tests/serving.rs` logs; Rust only) | captures of 5–17 MB 2.3–3.1 ms, RAM restores of 291 MB 6.6–8.0 ms | 0.8–1.3 ms, 4.1–4.4 ms |

Captures of about 240 MB take 30–36 ms either way. The gather moves 291 MB
in about 4 ms when restoring, so most of that time lies outside the copy;
the likely remainder is the pinned pages the cache commits on demand for
each such capture (not measured apart).

## Not tried yet

- The first prompt of a process is about 20 ms slower than the extension's
  (per-width index tables, synchronous uploads, the first hipBLAS call are
  suspects).
- Graph capture of the decode and verification forwards.
- Loading the vision sidecar and its first encode take about 60 ms more than
  in the extension; the first encode alone about 40 ms (293 against 257 ms for
  768×768, 303 against 264 ms for 1056×576 on the released sidecar).
