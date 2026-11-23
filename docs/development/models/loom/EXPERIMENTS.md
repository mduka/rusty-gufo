# Loom package experiments

Gufo's own records of its Loom provider (throughput against loom-serve,
per-package conformance, the Windows port) are in Gufo v0.36.0's
`docs/internal/models/loom` (`BENCHMARKS.md`, `QUALITY.md`,
`EXPERIMENTS.md`); they measured the C++ server, whose Loom calls rusty-gufo
makes in the same order.

| Experiment | Decision / evidence |
| --- | --- |
| A built-in model crate instead of an extension | Retained: `gufo-loom` registers its runner in `serve`, `prompt`, `chat` and `bench` and its model source in `gufo model`; the extension manifest, ABI records and `serving.hip` metadata are not ported. |
| The runtime behind a safe trait | Retained: `gufo-loom-embed` holds every `unsafe` call; `TextEmbed` lets the runner tests use a fake runtime in safe Rust, as Gufo's tests link `fake_embed.cpp`. |
| `GUFO_LOOM_LIBRARY` | Retained: an explicit library path, tried alone, for development against a runtime outside the install layout (Gufo looks only in `<prefix>/lib/gufo`, its build tree and the search path). |
| Constraint vocabulary under one lock | Retained: building the grammar vocabulary took the model lock per token (248,070 tokens for Qwen3.5); it now holds it once for the walk at load. |
