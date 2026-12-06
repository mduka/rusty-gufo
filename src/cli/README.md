# CLI (`src/cli`)

The `gufo` binary (package `gufo`), its command lines (`dispatch`, package
`gufo-cli`), its HTTP server (`serve`, package `gufo-serve`), `gufo model`
(`model`, package `gufo-model`) and the CLI's own HIP kernels (`kernels`,
package `gufo-cli-kernels`).

## Philosophy

1. **One Binary**: All user-facing capabilities (`serve`, `arbiter`, `prompt`, `chat`, `bench`, `eval`, `transcribe`, `diagnose`, `probe`, `model`) live under the single `gufo` executable.
2. **Subcommands Over Flag Soup**: Model-specific or modality-specific options belong under explicit subcommands (e.g. `gufo serve ... llm ...`, `gufo serve ... tts ...`), keeping global options clean and self-documenting.
3. **Declarative Parsing**: gufo-cli (`dispatch/`) parses every command line with clap into typed requests, Gufo 0.40.0's modules verbatim but for the lines marked `rusty-gufo:`; the binary is its host (`src/host.rs`) and turns each request into the command's options. Never parse raw arguments manually.
4. **CLI Layer vs Engine Core**: The CLI handles argument parsing, terminal output and the server lifecycle. Model computation and kernel dispatch belong in `src/models/` and `src/core/`.

## Organization

```
src/cli/
├── src/main.rs           # Hands the arguments to gufo-cli's dispatcher
├── src/host.rs           # gufo-cli's host: each parsed request to its command; refuses what is not ported
├── src/c_float.rs        # `std::stof` and `std::from_chars` for the parser's floats
├── src/exit.rs           # Exit statuses as gufo-cli hands them back
├── src/arbiter.rs        # `gufo arbiter` (GPU sharing between servers)
├── src/bench.rs, bench/  # `gufo bench` (model throughput)
├── src/diagnose/         # `gufo diagnose` & `gufo probe` (hardware inventory & toolchain probe)
├── src/gpu_queues.rs     # The device-wide hardware compute-queue budget
├── src/model.rs          # `gufo model` and `--model <ID>`: the model crates' manifests
├── src/prompt.rs, prompt/ # `gufo prompt` & `gufo chat` (text generation CLI & REPL)
├── src/serve.rs          # `gufo serve` startup per modality (`llm`, `tts`, `asr`, `image`)
├── src/serve_cli.rs      # `gufo serve`: the parsed options checked and resolved
├── src/sampling_options.rs # The parsed sampling options and the model presets
├── src/transcribe.rs     # `gufo transcribe` (Qwen3-ASR)
├── dispatch/             # gufo-cli: Gufo's clap command lines; `src/rusty_gufo.rs` holds rusty-gufo's own
├── serve/                # gufo-serve: HTTP server, APIs, scheduler, caches
├── model/                # gufo-model: catalog, store and downloads of model weights (host-only)
└── kernels/              # gufo-cli-kernels: the CLI's own HIP kernels
```

## Adding a Command or Flag

- **Adding a Flag**:
  - An option of Gufo's comes with a sync of gufo-cli's modules; one only rusty-gufo has goes into `dispatch/src/rusty_gufo.rs`, registered from its command's module at a line marked `rusty-gufo:`, with its value in the request.
  - Read it into the command's options in the binary, where Gufo's host would.
  - **Group Organization**: Place the flag in a logical group (e.g. `Model`, `Sampling`, `Speculative`, `Diagnostics`). If no existing group fits, create a new meaningful group.
  - **Descriptions**: Keep descriptions concise yet explanatory (include defaults and expected value formats).
  - **Partial Implementation Notation**: If a flag is not yet supported for all models, annotate the description with `(TODO: <model>)`.
- **Adding a Command**:
  1. Give it a parser and a request in `dispatch/src/rusty_gufo.rs`, routed and listed in the help at lines marked `rusty-gufo:`, and a method of the `Host` trait.
  2. Create its module under `src/` with a `run(request) -> ExitCode`, called from `src/host.rs`.
  3. Write unit tests beside the code and process-level tests in `tests/`.
