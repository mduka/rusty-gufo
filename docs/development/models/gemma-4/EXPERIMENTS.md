# Gemma 4 experiments

What has been tried on this engine for Gemma 4. The extension's own
development notes are in its
[repository](https://github.com/franzmoca/gemma4-gufo-extension/tree/a31ce42/docs/models).

## How the port differs from the extension

- **One stream per model.** Every session's work runs on the model's stream
  under its lock; gufo-hip lets a kernel use only buffers of the stream it
  runs on. The experts run on a second stream beside the dense MLP, forked
  and joined as in the extension, so the arithmetic is unchanged.
- **Prefill routing tables in launches of their own.** Decode rows route in
  one launch that also builds the expert groups, as in the extension
  (`moe_route_grouped`: the group table is an output derived from the IDs
  output of the same launch). A prefill's expert counts come from the IDs
  in a launch of their own (`expert_counts`), where the extension's TopK
  accumulates them beside the IDs after a memset of the counts: one launch
  each way.
- **Copies.** The component cache's captures and restores run the
  extension's `CopyRuns` gather through the `copy_runs` launcher, whose runs
  gufo-hip checks (`cache_backing::CopyRuns`), batched as in the extension:
  a copy launches its slot's batch at once when no gather of the slot is
  copying and nothing is queued before it, otherwise the batch launches at
  the first wait for any of the slot's copies or when 1,024 runs are
  queued. The kernel reads the descriptors in place from two pinned
  regions per slot; a region is rewritten only after the gather that read
  it. A run gufo-hip cannot gather (pageable pages, unaligned) takes a
  gufo-hip copy instead. The draft head's row order and table rows are
  gathered with a row-gather kernel.
- **Cache copies wait for the whole stream.** The extension gathers on a
  copy stream of its own and its executor records a fence per session, so
  a capture waits only for its own session's queued writes, and a batch
  launches early when that session's writes are done. Here the gather runs
  on the model's stream, because gufo-hip lets a kernel use only buffers of
  the stream it runs on, and forwards hold the model's lock until their
  logits are read, so a capture waits for another session's prefill step
  in flight, and a batch launches early only when the model's lock is free
  and its stream idle. Fences would need both a gather on a side stream
  ordered by a per-session event (trusted base) and a model lock released
  between forwards.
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

A rocprofv3 trace of one `cache-growth` functional run per side (17
restores of about 255 MB) put the remaining restore gap, about 1.2 ms per
restore, entirely in GPU idle time between gathers: 13 gathers per restore
here against the extension's 47 (span 6.02 against 4.82 ms, kernel time
2.46 against 2.52 ms). Each batch launched only at a wait, after its
descriptors were uploaded with a copy of their own (launch to kernel about
80 µs against 27 µs). The descriptors now stay in pinned memory that the
kernel reads in place, and batches launch early as in the extension: 40
gathers per restore, span 5.32 ms in the same trace; in the series 3
functional A/B (two clean slices) the restore gap fell from +30 % to +22 %.

Timing marks in a diagnostic build put the rest in the 1 MB logits piece:
restoring it took 0.4 to 1.3 ms, nearly all of it writing the bytes back one
value at a time (read, patch, write per `f32`), where the extension copies
them with one `memcpy`. The logits now go straight from the cache's pages
into the session's logits (and back on capture) in one pass of whole
values. Series 3, three clean slices: restore -3.8 % (cache-growth) and
+1.3 % (cache-concurrency, interval -2.3 to +4.6 %), capture -25 % and
-10 %, outputs identical. First-token time of restoring requests stays
+0.4 % (cache-growth): the request's tokenization and the prefill of its
new tokens, not the restore.

That tokenization took 2.85 ms per cache-growth request against the
extension's 1.85 ms (timing marks in diagnostic builds of both servers): the
24 special tokens were searched for byte by byte, where `string_view::find`
jumps with memchr, valid UTF-8 was decoded and encoded again, and every short
line was merged anew, also the many that repeat within one message. Special
tokens are now found with memchr, valid UTF-8 skips the re-encode, a short
line repeated within one text reuses its first tokens, and the merge buffers
stay from line to line; the tokens are unchanged (a differential test against
the earlier path, the extension's IDs for four long texts, 1,500 random texts
on the real vocabulary). Series 3, two clean slices: request queue time less
restore 0.37 against the extension's 1.87 ms (cache-growth), first-token
time of restoring requests -1.2 % (cache-growth) and +0.2 % (4
cache-concurrency restores, which wait for the other session's prefill),
outputs identical.

The first request after `gufo serve llm` loaded the model was 270-300 ms
(2.7K tokens) and 220 ms (190 tokens) slower than later ones, against 30 and
50 ms in the extension. It paid every lazy load: the code object of each
kernel source at its first launch, and rocBLAS's library and code object at
the first prefill router GEMM, all beside the cache backing's growth ahead of
that prefill, whose population held the process's mapping lock (a module
that loads in 4 ms took 116 ms). The load now loads the kernels' code objects
on a helper thread while the GGUF is parsed (17 sources, 72 ms) and runs the
router GEMM once after the upload; the backing populates in 64 KiB pieces as
Gufo's does. Two clean rounds each, first / later request: 2.7K tokens
777 / 774 ms (extension 796 / 768, before 1071 / 775), 190 tokens 101 /
102 ms (145 / 93, 314 / 92); load 5.06 s against 5.07 s before and 5.12 s
for the extension.

Decode rows routed in three launches (router logits, top-k selection, the
group table) where the extension's decode runs one (`RouteGroupedKernel`),
60 launches more per token: decode 57.34 against 57.74 tokens/s (`gufo
bench` tg64, ABBA twice). They now route in one launch through the
extension's kernel (`moe_route_grouped`), whose group table the contract
derives from the IDs output of the same launch; the outputs are those of
the three launches bit for bit. Same bench, one clean run: tg64 57.64
against 57.63 tokens/s, pp512 and pp2048 within 0.3 %.

## Not tried yet

- Graph capture of the decode and verification forwards.
- Loading the vision sidecar and its first encode take about 60 ms more than
  in the extension; the first encode alone about 40 ms (293 against 257 ms for
  768×768, 303 against 264 ms for 1056×576 on the released sidecar).
