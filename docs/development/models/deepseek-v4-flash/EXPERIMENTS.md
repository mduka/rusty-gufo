# DeepSeek V4 Flash experiments

What has been tried on this engine for DeepSeek V4 Flash, so that later
optimization rounds do not try it again. Above all it keeps what did not help
or made things worse, with the measurement and the reason; what the code
already does gets a line. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.28.1/docs/models/deepseek-v4-flash/EXPERIMENTS.md)
keep the same for its C++ engine, whose kernels this engine runs: read both
before an optimization round. Ideas not tried yet come last. The core and what
spans models are in [optimizations](../../OPTIMIZATIONS.md).

Nothing has been tried on this engine yet. The engine carries Gufo
v0.34.0's decode work (#897, #1062, #1106: producer-written Q8 rows, fused
query/KV and compressor launches, two-launch decode attention, padded F16
rows, seeded indexer top-k, the folded HC norm), each bit-identical in
upstream's harnesses and checked here against the recorded fixtures; Gufo's
[experiments at v0.34.0](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/models/deepseek-v4-flash/EXPERIMENTS.md)
have the measurements.
