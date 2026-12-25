# Nemotron 3.5 ASR experiments

The extension's comparison with audio.cpp (loading, uploads, concurrent
uploads, streamed text) is in its
[benchmarks](https://github.com/gufo-extensions/nemotron_asr/blob/c256b69/docs/models/nemotron-3.5-asr/BENCHMARKS.md);
its kernels' design notes are in the comments of `src/models/nemotron_asr/hip`.

## The FFT loops of the feature extractor

The first port of `features.cpp` kept its indexed loops: the window
multiplication sample by sample with a range check, and the radix-2
butterflies over `fft[block + k]` and `fft[block + k + size / 2]`. In a
release build its features took 12 % longer than C++ on the 308.7 s
recording (98.9 against 87.8 ms) and 4.5 % on the 10 s clip; the encoder
and decoder were at C++'s speed or faster.

Rewritten over slices (a frame inside the signal multiplies one slice by the
window; the butterflies walk `chunks_exact_mut` blocks split at the half,
with the twiddles stepped by the stride), the loops lose their bounds
checks and compute the same products and sums in the same order: the
frames stay bit-identical to C++'s. The features then took 66 ms alone and
10 to 12 % less than C++ at the same position in an alternating round.

The transform now takes four frames at once, one in each lane of an AVX2
register (December 25, 2026): the same operations per frame, so the frames
stay bit-identical. Lanes without a frame repeat the last one, so a stream
that brings frames one by one takes longer:

| Samples pushed at once | Before | After |
| --- | --- | --- |
| 160, one frame | 2.05 µs a frame | 2.9 µs |
| 320 | 2.05 µs | 1.5 µs |
| 1280, the shortest live delay | 2.04 µs | 0.78 µs |
| 160,000 | 2.04 µs | 0.87 µs |

## Asking for more blocks at once

December 25, 2026. A matrix product stages its inputs in blocks of 32 columns
and asked for the next block during the products of the current one. With at
most 16 rows, as in live transcription, a wave has little to compute and
waited for memory at every block. It now asks for four blocks at once; sums
and outputs are the same bits. Weights rotated through 64 MB:

| Rows, inputs -> outputs | 1 block (before) | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| 1, 1024 -> 4096 | 57 µs | 54 µs | **45 µs** | 55 µs |
| 14, 4096 -> 1024 | 69 µs | 49 µs | **41 µs** | 48 µs |
| 14, 1024 -> 3072 | 44 µs | 42 µs | **34 µs** | 40 µs |
| 100, 1024 -> 1024 | **18 µs** | 17 µs | 16 µs | 30 µs |
| 140, 1024 -> 4096 | **72 µs** | 92 µs | 84 µs | |
| 300, 1024 -> 1024 | **28 µs** | 30 µs | 38 µs | |

Waves with more than 16 rows keep one block: they have enough to compute, and
more blocks only cost registers.

## Not tried yet

- Live transcription and its lookahead-6 passes, once the server has a live
  transcription interface.
