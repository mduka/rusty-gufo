# DeepSeek V4 Flash experiments

What has been tried on this engine for DeepSeek V4 Flash, so that later
optimization rounds do not try it again. Above all it keeps what did not help
or made things worse, with the measurement and the reason; what the code
already does gets a line. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/deepseek-v4-flash/EXPERIMENTS.md)
keep the same for its C++ engine, whose kernels this engine runs: read both
before an optimization round. Ideas not tried yet come last. The core and what
spans models are in [optimizations](../../OPTIMIZATIONS.md).

The engine carries Gufo v0.34.0's decode work (#897, #1062, #1106:
producer-written Q8 rows, fused query/KV and compressor launches, two-launch
decode attention, padded F16 rows, seeded indexer top-k, the folded HC norm),
each bit-identical in upstream's harnesses and checked here against the
recorded fixtures; Gufo's experiments have the measurements.

## Taken

**Kernel code objects at load** (2026-11-17). The load loads the code
objects of the seven kernel sources on a helper thread during the upload,
instead of at their first launches in the first request; it starts them once
the artifact passed its checks, so that a rejected file leaves the device
untouched. IQ2XXS, two clean rounds, first / later request: 290 tokens
1740 / 1148 ms (before 1821 / 1150, Gufo 1699 / 1146), 3.3K tokens
7621 / 7400 ms (7659 / 7369, 7412 / 7358); loads 21 to 28 s on every side,
bound by the disk. Both engines build the Q8 to F16 weight cache (129
copies, 6.05 GiB) in the first prompt; here it takes 0.39 to 0.59 s instead
of Gufo's 0.30 s, as it runs beside the cache backing's growth ahead of that
prompt, which Gufo commits in the load: that is the remaining gap.

## Tried, not taken

**The F16 weight cache built at load** (2026-11-17, same rounds). The
first request then takes 1493 ms at 290 tokens and 7319 ms at 3.3K tokens,
ahead of Gufo, but the load takes about 0.3 s longer, and the automatic RAM
cache budget, measured after the load, shrinks by 3.2 GB (7.5 against
10.8 GB) and the runner's device claim by the copies' 6 GiB.
