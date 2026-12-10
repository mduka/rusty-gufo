# Qwen3-Reranker-0.6B experiments

What has been tried on this engine for Qwen3-Reranker-0.6B, so that later
optimization rounds do not try it again. Above all it keeps what did not help
or made things worse, with the measurement and the reason; what the code
already does gets a line. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/qwen3-reranker-0.6b/EXPERIMENTS.md)
keep the same for its C++ engine, whose kernels, launch shapes and batching
this engine keeps: read both before an optimization round. Ideas not tried yet
come last. The core and what spans models are in
[optimizations](../../OPTIMIZATIONS.md).

Nothing has been tried on this engine yet.

## Not tried yet

- The index tables of a micro-batch are allocated from the stream-ordered
  pool for each forward, because each carries its batch's exact bound; Gufo
  grows its buffers once. Persistent index buffers with a per-launch bound
  would save the allocations and the waits of their uploads.
- The host uploads of a forward wait one by one; Gufo enqueues them and waits
  once.
