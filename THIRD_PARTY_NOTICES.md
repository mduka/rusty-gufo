# Third-party notices

rusty-gufo's original source is licensed under `MIT OR Apache-2.0`; code adapted
from Gufo and the projects below keeps its MIT license. This does not relicense dependencies or
model weights. This inventory covers direct dependencies, adapted code and
acknowledged optimization references.
Transitive system/toolchain dependencies retain their upstream licenses.
`Cargo.lock` pins every Rust crate the binary compiles in; the ROCm
libraries come from the installed ROCm (10.1.0 is qualified).
`tools/requirements.txt` pins the Python tools, and
`tools/bench/build-reference.sh` pins the commits of the benchmark reference
runtimes. The container image of the [Containerfile](Containerfile) also ships
Ubuntu's FFmpeg and libopus libraries and `ffmpeg` program, and AMD's ROCm
runtime packages, under their own licenses (their `copyright` files are in the
image). Distributions must retain the notices of the versions they actually
ship.

## Runtime and compiled code

| Component Name | Relationship | License (SPDX) | Pinned Revision / Version | Upstream Source / Location |
| --- | --- | --- | --- | --- |
| ROCm / HIP | Linked runtime | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/clr](https://github.com/ROCm/clr) |
| hipBLAS | Linked | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/hipBLAS](https://github.com/ROCm/hipBLAS) |
| hipBLASLt | Linked | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/hipBLASLt](https://github.com/ROCm/hipBLASLt) |
| rocBLAS | Linked | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/rocBLAS](https://github.com/ROCm/rocBLAS) |
| hipCUB | Headers compiled into kernels | `BSD-3-Clause` | ROCm 10.1.0; installed ROCm | [ROCm/hipCUB](https://github.com/ROCm/hipCUB) |
| rocPRIM | Headers compiled into kernels | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) |
| rocWMMA | Headers compiled into kernels | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/rocWMMA](https://github.com/ROCm/rocWMMA) |
| Composable Kernel | Adapted short-attention arithmetic in MiniMax H3's `src/models/minimax_h3/attention.hip`, through Gufo; no library/header dependency; [license text](licenses/composable_kernel.txt) | `MIT` | ROCm 7.2.3's, as Gufo adapted it | [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel) |
| rustls, rustls-webpki, ring (Rust crates) | Compiled in; the HTTPS of `gufo-http-client` (evaluation, `image_url` and `gufo model` downloads) against the system's certificates, with rustls-pki-types, untrusted, subtle and zeroize | `Apache-2.0 OR ISC OR MIT` (rustls); `ISC` (rustls-webpki); `Apache-2.0 AND ISC` (ring) | 0.23.46, 0.103.16, 0.17.14; Cargo.lock | [rustls/rustls](https://github.com/rustls/rustls), [rustls/webpki](https://github.com/rustls/webpki), [ring](https://github.com/briansmith/ring) |
| hyper, hyper-util, http-body-util, http, tokio, tokio-macros, bytes, httpdate, tokio-rustls, rustls-native-certs, ipnet, tower-service (Rust crates) | Compiled in; `gufo-http-server`, the HTTP/1.1 server transport of `gufo serve`, and `gufo-http-client`, the HTTP/1.1 client of evaluation requests and of `image_url` and `gufo model` downloads over rustls and ring, with socket2, mio and Gufo's other pins | `MIT` (hyper, hyper-util, http-body-util, tokio, tokio-macros, bytes, tower-service); `MIT OR Apache-2.0` (http, httpdate, tokio-rustls, ipnet); `Apache-2.0 OR ISC OR MIT` (rustls-native-certs) | 1.6.0, 0.1.14, 0.1.3, 1.3.1, 1.45.1, 2.5.0, 1.10.1, 1.0.3, 0.26.6, 0.8.5, 2.12.3, 0.3.3; Cargo.lock | [hyperium/hyper](https://github.com/hyperium/hyper), [tokio-rs/tokio](https://github.com/tokio-rs/tokio), [rustls/tokio-rustls](https://github.com/rustls/tokio-rustls), [rustls/rustls-native-certs](https://github.com/rustls/rustls-native-certs) |
| png / zune-jpeg / image-webp | Compiled in; image decoding and PNG encoding | `MIT OR Apache-2.0` (png, image-webp); `MIT OR Apache-2.0 OR Zlib` (zune-jpeg) | png 0.18.1, zune-jpeg 0.5.15, image-webp 0.2.4; Cargo.lock | [image-png](https://github.com/image-rs/image-png), [zune-image](https://github.com/etemesi254/zune-image), [image-webp](https://github.com/image-rs/image-webp) |
| unicode-normalization / unicode-properties | Compiled in; tokenizer normalization | `MIT OR Apache-2.0` | 0.1.25 / 0.1.4; Cargo.lock | [unicode-rs](https://github.com/unicode-rs) |
| symphonia (Rust crates) | Compiled in, unmodified; audio decoding (WAV, FLAC, MP3, Ogg and WebM Vorbis, MP4/M4A and ADTS AAC, ALAC) of embedding audio and ASR uploads through `gufo-audio-decode`; [license text and source](licenses/symphonia.txt) | `MPL-2.0` | 0.6.1; Cargo.lock | [pdeljanov/Symphonia](https://github.com/pdeljanov/Symphonia) |
| libopus | Linked; Ogg, WebM and MP4 Opus audio decoding of embedding audio and ASR uploads through `gufo-audio-decode` (`src/formats/audio_decode/src/opus.rs`); [license text](licenses/libopus.txt) | `BSD-3-Clause` | installed libopus (1.6.1 checked, as Gufo pins it) | [xiph/opus](https://github.com/xiph/opus) |
| sha2 | Compiled in; artifact identities and `gufo model`'s SHA-256 file checks | `MIT OR Apache-2.0` | 0.10.9; Cargo.lock | [RustCrypto](https://github.com/RustCrypto/hashes) |
| clap, clap_builder, clap_lex, anstyle (Rust crates) | Compiled in; every `gufo` command line (help and usage errors), as Gufo 0.40.0 parses it | `MIT OR Apache-2.0` | 4.5.61, 4.5.61, 1.1.2, 1.0.14; Cargo.lock | [clap-rs/clap](https://github.com/clap-rs/clap) |
| Other Rust crates | Compiled in: serde, serde_json, jiff, httparse, libc, memchr, rustix, safe_arch, signal-hook, toml, jobserver | `MIT OR Apache-2.0` (rustix also `Apache-2.0 WITH LLVM-exception`, safe_arch also `Zlib`; jiff and memchr `Unlicense OR MIT`) | Cargo.lock | [crates.io](https://crates.io) |
| FFmpeg | Loaded on the first video embedding (libavformat, libavcodec, libavutil, libswscale); headers compiled into `gufo-ffmpeg`'s field shim; not linked. The `ffmpeg` and `ffprobe` programs run as child processes for MiniMax H3's MP4 output | `LGPL-2.1-or-later` (a build with GPL components: `GPL-2.0-or-later` or `GPL-3.0-or-later`) | installed FFmpeg, the major version of the build's headers (8.x qualified) | [FFmpeg](https://github.com/FFmpeg/FFmpeg) |
| Loom runtime (hrx-system) | `libloom_text_embed`, loaded with `dlopen` when the first Loom package opens; not linked and not built or shipped by Cargo | `Apache-2.0 WITH LLVM-exception` | hrx-system v0.3.0 (`e2c41a72`), as Gufo v0.40.0 pins it; the C API of ABI 2 | [ROCm/hrx-system](https://github.com/ROCm/hrx-system) |
| Loom extension for Gufo (loom-gufo-extension) | Ported to Rust (`src/models/loom`) through Gufo v0.36.0's `src/models/loom`; its C API header `loom_text_embed.h` copied verbatim into `src/models/loom/embed`, with its license in `src/models/loom/LICENSE` | `MIT` | 0.3.6, as in Gufo v0.36.0 (`4a7d8c6d`) | [loom-fun/loom-gufo-extension](https://github.com/loom-fun/loom-gufo-extension) |
| GNU C/C++/OpenMP runtimes | System runtime libraries; no source import | `LGPL-2.1-or-later AND (GPL-3.0-or-later WITH GCC-exception-3.1)` | glibc/GCC of the build host | [GNU](https://www.gnu.org/software/) |
| llama.cpp / ggml | Adapted quantization, attention and model-private HIP kernels | `MIT` | `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a`; attention `e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0` | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| mikealanni/gufo | Adapted Flash-Next GDN row reuse and SSM stride optimization | `MIT` | `f450218743bcaf77e3e1f8fab78f4cd4e4aafae3` | [gufo fork](https://github.com/mikealanni/gufo/tree/f450218743bcaf77e3e1f8fab78f4cd4e4aafae3) |
| Qwen chat templates | Reference Jinja and adapted renderer behavior | `Apache-2.0` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (27B), `de4b8e4d43b917e7706784d8bb445c9af86a3540` (Flash-Next) | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) |
| DS4 | Adapted loader, tokenizer, sessions and HIP kernels | `MIT` | `84cc882352757baf628a1776badf7cc54d584e28` | [antirez/ds4](https://github.com/antirez/ds4) |
| DS4 GB10/GX10 fork | Adapted paired MoE launch code, now HIP | `MIT` | `910501e` | [xangel82/DS4](https://github.com/xangel82/DS4-GB10-GX10-DSpark-CUDA) |
| h3.c | Adapted H3 geometry, scheduling and sampler, through Gufo's MiniMax H3 port (`src/models/minimax_h3`): the tokenizer (`h3_tokenizer.m`), sampling (`h3_host.c`, `h3_dit.c`), the prompt encoder's layer sequencing (`h3_text_encoder.c`) and the operation boundaries of the HIP kernels (`h3_shaders.metal`); implementation reference | `MIT` | `8974cc055ea9c02fcd14cc27dfda3e1027c05153` | [antirez/h3.c](https://github.com/antirez/h3.c) |
| ccv TensorOps ancestry | Attribution retained through h3.c | `BSD-3-Clause` | h3.c pin above | [liuliu/ccv](https://github.com/liuliu/ccv) |
| OmniVoice extension for Gufo | Ported to Rust (`src/models/omnivoice`); its HIP kernels compiled in | `MIT` | `4bf376c` | [gufo-extensions/omnivoice](https://github.com/gufo-extensions/omnivoice) |
| OmniVoice | Prompt preprocessing, reference and output audio processing, the unmasking schedule and position choice, generation with chunking, and the language table, through the OmniVoice extension | `Apache-2.0` | `08be0b4` | [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) |
| Hugging Face transformers | The OmniVoice audio tokenizer's encoder and decoder (HiggsAudioV2Tokenizer, DAC, HuBERT) and the generator's Qwen3 layers, through the OmniVoice extension; Nemotron 3.5 ASR's `Nemotron3_5AsrForRNNT` and `NemotronAsrStreamingEncoder` (cache-aware FastConformer encoder, language prompt projector, RNN-T prediction and joint networks, greedy decoding), its `NemotronAsrStreamingFeatureExtractor` and the tokenizer's Metaspace decoding, through the Nemotron ASR extension; Nemotron 3 Diarization's encoder, head and speaker cache (`src/models/nemotron_diarization`), written after `Nemotron3DiarizationForAudioFrameClassification` of `5.27.1` | `Apache-2.0` | `5.22.2` (`6d195c6262a0ac2ef44f7b9a308617562286ff45`) | [huggingface/transformers](https://github.com/huggingface/transformers) |
| pydub | Silence detection and removal reproduced in OmniVoice's audio processing | `MIT` | `0.25.1` | [jiaaro/pydub](https://github.com/jiaaro/pydub) |
| torchaudio | Sinc resampler reproduced in OmniVoice's audio processing | `BSD-2-Clause` | `2.11.1` | [pytorch/audio](https://github.com/pytorch/audio) |
| VoxCPM extension for Gufo | Ported to Rust (`src/models/voxcpm`); its HIP kernels compiled in | `MIT` | `0941cd1` | [gufo-extensions/voxcpm](https://github.com/gufo-extensions/voxcpm) |
| VoxCPM | VoxCPM2Model's MiniCPM4 stacks, local encoder, local DiT and CFM sampler, AudioVAE V2, the prompt construction, stop and retry rules, and the tokenizer's split of multi-character Chinese tokens, through the VoxCPM extension | `Apache-2.0` | `300e4260b509066151d623dc9c0aa922cf82232b` | [OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM) |
| DAC | The convolution blocks and Snake activation of VoxCPM's AudioVAE V2, which VoxCPM bases on DAC, through the VoxCPM extension | `MIT` | `c7cfc5d2647e26471dc394f95846a0830e7bec34` | [descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) |
| CosyVoice | Flow matching of VoxCPM's local DiT, which VoxCPM credits to CosyVoice, through the VoxCPM extension | `Apache-2.0` | `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc` | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) |
| Nemotron ASR extension for Gufo | Ported to Rust (`src/models/nemotron_asr`); its HIP kernels compiled in | `MIT` | `c256b69` | [gufo-extensions/nemotron_asr](https://github.com/gufo-extensions/nemotron_asr) |
| NVIDIA NeMo | Through transformers, the cache-aware FastConformer, its causal convolutions, the RNN-T decoder and the greedy decoding rules of Nemotron 3.5 ASR, through the Nemotron ASR extension; the network and front end of TitaNet Large, ported to Rust and HIP from NeMo 3.1.0 (`src/models/titanet`) | `Apache-2.0` | `079e48770098a4cffcf542a4bc974cafc84502a3` | [NVIDIA-NeMo/NeMo](https://github.com/NVIDIA-NeMo/NeMo) |
| ESPnet | Through NeMo, the relative-position multi-head attention of Nemotron 3.5 ASR's encoder, through the Nemotron ASR extension | `Apache-2.0` | As credited in NeMo's `multi_head_attention.py` | [espnet/espnet](https://github.com/espnet/espnet) |
| ReDimNet2 | The network and front end of ReDimNet2+, ported to Rust and HIP (`src/models/redimnet2`) | `MIT` | `v1.0.0` | [PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2) |
| WeSpeaker | Through ReDimNet2, the attentive statistics pooling of ReDimNet2+ | `Apache-2.0` | As credited in ReDimNet2's `poolings.py` | [wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker) |
| librosa | The Slaney mel filter bank of Nemotron 3.5 ASR's feature extractor, through the Nemotron ASR extension | `ISC` | `9caf46a4ecaeb8ea24bb541231065c9f761174ae` | [librosa/librosa](https://github.com/librosa/librosa) |
| Gemma 4 extension for Gufo (Francesco Moca) | Ported to Rust (`src/models/gemma4`); its HIP kernels compiled in, among them its copies of Gufo's GGML and binary16 kernels | `MIT` | `a31ce42` | [franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension) |
| Qwen3.6 35B-A3B extension for Gufo (Strycast) | Ported to Rust (`src/models/qwen35moe`); its HIP kernels compiled in, among them its copies of Gufo's Qwen kernels and, through Flash-Next's copies, llama.cpp's quantized matrix kernels (`src/models/qwen35moe/kernels/vendor`) | `MIT` | `4882b7a` (Strycast `8c946372`) | [slimsami/strycast-qwen35moe-gufo-extension](https://github.com/slimsami/strycast-qwen35moe-gufo-extension) |
| Nemotron extension for Gufo | Ported to Rust (`src/models/nemotron`); its HIP kernels compiled in, among them llama.cpp's quantized matrix kernels through Gufo's and DS4's copies (`src/models/nemotron/kernels/rocm/mmq/VENDOR.md`) | `MIT` | `62f85dc` | [gufo-extensions/nemotron](https://github.com/gufo-extensions/nemotron) |
| inkling2-gufo | Ported to Rust (`src/models/inkling2`) through Gufo v0.39.0's `src/models/inkling2`: engine, tokenizer, chat template, tool dialect, drafters and vision encoder; its HIP kernels compiled in, among them llama.cpp's `kvalues_fp4` and `kvalues_iq4nl` tables and `get_scale_min_k4`; [license](src/models/inkling2/LICENSE.inkling2), [notices](src/models/inkling2/THIRD_PARTY.md) | `MIT` | 0.1.2 (`8bb6cd5eaa76c3aa27c74ca005622735aa294a98`), as in Gufo v0.39.0 (`ca42c176`) | [headbouyJB/inkling2-gufo](https://github.com/headbouyJB/inkling2-gufo) |
| NVIDIA Nemotron-H Omni model code | The image processor's patch grid and spans, the C-RADIO encoder and projector, through the Nemotron extension | `Apache-2.0` | BF16 checkpoint `e09a4cedb1787db1760375ee5539f222cae0c672`; transformers 5.22.2 | [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16) |
| PyTorch | Antialiased bicubic image resize and bilinear resize of the position table in the Nemotron vision encoder, through the Nemotron extension | `BSD-3-Clause` | 2.15.0 | [pytorch/pytorch](https://github.com/pytorch/pytorch) |

The OmniVoice rows' license texts are `licenses/omnivoice-extension.txt`,
`licenses/OmniVoice.txt`, `licenses/transformers.txt`, `licenses/pydub.txt`
and `licenses/torchaudio.txt`.
The VoxCPM2 rows' license texts are `licenses/voxcpm-extension.txt`,
`licenses/VoxCPM.txt`, `licenses/DAC.txt` and `licenses/CosyVoice.txt`; the
parts the extension adapted from Gufo (its safetensors reader and hipBLASLt
plan cache) keep Gufo's MIT license (`LICENSE-MIT`).
The Nemotron 3.5 ASR rows' license texts are
`licenses/nemotron-asr-extension.txt`, `licenses/transformers.txt`,
`licenses/NeMo.txt` (NeMo and ESPnet) and `licenses/librosa.txt`; the
extension's safetensors reader, adapted from Gufo, keeps Gufo's MIT license
(`LICENSE-MIT`).
TitaNet Large's text is `licenses/NeMo.txt` too.
The ReDimNet2 and WeSpeaker rows' notices are in `licenses/redimnet2.txt`.
The symphonia row's license text is `licenses/symphonia.txt`, the libopus
row's `licenses/libopus.txt`. Gufo's
audio decoder (`src/formats/audio_decode`), which compiles symphonia in, and the
WAV reader and resampler it uses (`src/formats/wav_decode`, `src/formats/resample`)
keep Gufo's MIT license (`LICENSE-MIT`).
The Gemma 4 row's license text is `licenses/gemma4-extension.txt`; the parts
it copied from Gufo keep Gufo's MIT license (`LICENSE-MIT`).
The Qwen3.6 35B-A3B row's license text is `licenses/qwen35moe-extension.txt`;
its llama.cpp kernels are under `licenses/llama.cpp.txt`.
The Nemotron rows' license texts are `licenses/nemotron-extension.txt`,
`licenses/nemotron-omni.txt` and `licenses/pytorch.txt`; its quantized matrix
kernels are under `licenses/llama.cpp.txt` and
[src/models/deepseek_v4_flash/LICENSE.ds4](src/models/deepseek_v4_flash/LICENSE.ds4).
The h3.c and ccv rows' license texts are `licenses/h3.c.txt` and
`licenses/ccv.txt`, as Gufo v0.40.0 retains them; the rest of MiniMax H3's
code, adapted from Gufo, keeps Gufo's MIT license (`LICENSE-MIT`). The
port's import boundaries are recorded in its
[UPSTREAM](src/models/minimax_h3/UPSTREAM.md).

Upstream license texts are retained in `licenses/` and
[src/models/deepseek_v4_flash/LICENSE.ds4](src/models/deepseek_v4_flash/LICENSE.ds4).
Distribute these with `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE` and this inventory alongside the
binary. Preserve embedded copyright notices when modifying adapted code. Model-private changes and import boundaries are recorded in the
[DS4 provenance](src/models/deepseek_v4_flash/UPSTREAM.md),
[DS4 HIP import](src/models/deepseek_v4_flash/kernels/rocm/mmq/VENDOR.md)
and [qwen4exp HIP import](src/families/qwen/qwen4exp_mmq/VENDOR.md) (Qwen3.8-Flash-Next and
Qwen4 35B-A3B).

The mikealanni/gufo fork retains the same Copyright (c) 2026 gufo contributors
notice and MIT text as Gufo's root `LICENSE`.

rusty-gufo loads the installed FFmpeg libraries on demand for video embeddings, and
runs the installed `ffmpeg` and `ffprobe` programs as separate processes for
MiniMax H3's MP4 output; a
system FFmpeg build can carry GPL terms through its enabled components.
Redistributors bundling FFmpeg must also provide its applicable license texts
and corresponding source/build materials, not just rusty-gufo's licenses.

External model files are never part of the binary package.

## Optimization inspiration

The following projects informed Gufo's Strix Halo optimization work:

- [LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp) — [MIT license](https://github.com/LaurentZuijdwijk/llama.cpp/blob/11bfe8a633fa02bac251db6cf21bd5ddab282a64/LICENSE).
- [Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp) — [MIT license](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/ce15ecca66e5e5a9aefa1ebc82357cb901330c86/LICENSE).
- [gaetan-puleo/llama-cpp-strix-halo](https://github.com/gaetan-puleo/llama-cpp-strix-halo) — [MIT license](https://github.com/gaetan-puleo/llama-cpp-strix-halo/blob/860c828363988d3e4b3d5c2b701dcba3d7b9f26c/LICENSE).

License links pin the notices reviewed for these inspiration credits.
The two llama.cpp forks share the
ggml authors' notice in [licenses/llama.cpp.txt](licenses/llama.cpp.txt);
Nathan Wilson's notice is retained in
[licenses/strix-halo-llamacpp.txt](licenses/strix-halo-llamacpp.txt).

## Build and development only

| Component Name | Relationship | License (SPDX) | Pinned Revision / Version | Upstream Source / Location |
| --- | --- | --- | --- | --- |
| LLVM/Clang | HIP build toolchain | `Apache-2.0 WITH LLVM-exception` | ROCm 10.1.0 LLVM; installed ROCm | [ROCm/llvm-project](https://github.com/ROCm/llvm-project) |
| ROCprofiler SDK / ROCTx | Development profiling and benchmark markers only | `MIT` | ROCm 10.1.0; installed ROCm | [ROCm/rocprofiler-sdk](https://github.com/ROCm/rocprofiler-sdk) |
| PyTorch ROCm | Independent evaluation; not shipped | `BSD-3-Clause` | 2.14.1 (ROCm 7.2 wheel); tools/requirements.txt | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| Torchvision | Evaluation; not shipped | `BSD-3-Clause` | 0.29.1 (ROCm 7.2 wheel); tools/requirements.txt | [pytorch/vision](https://github.com/pytorch/vision) |
| Transformers / Accelerate / Safetensors / Hugging Face Hub | Evaluation, artifact inspection and model acquisition | `Apache-2.0` | tools/requirements.txt | [Hugging Face](https://github.com/huggingface) |
| NumPy / SciPy | Evaluation arrays and signal analysis | `BSD-3-Clause` | tools/requirements.txt | [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) |
| Requests | Evaluation HTTP client | `Apache-2.0` | tools/requirements.txt | [Requests](https://github.com/psf/requests) |
| OpenAI Python SDK | Local API compatibility checks; not shipped | `Apache-2.0` | 2.41.1; tools/requirements.txt | [openai-python](https://github.com/openai/openai-python) |
| SoX | Development audio utility | `GPL-2.0-or-later` | System package | [SoX](https://sourceforge.net/projects/sox/) |
| antirez/ds4 | Optional benchmark package; not shipped | `MIT` | `0aaea5a238fb41a35106a551e73c8409dfb751ac` | [Build script](tools/bench/build-reference.sh) |
| llama.cpp reference builds | Optional benchmark packages; not shipped | `MIT` | Release 1.1.1 `1579b025`; Flash-Next MTP `6fcaa16f` | [Build script](tools/bench/build-reference.sh) |

Python/PyTorch and reference scripts are not installed with the binary. Their
own transitive dependencies, including Triton and MIOpen, remain
development-only. Kernel microbenchmarks build separately
(`tools/bench/build.sh`); ROCprofiler comes with ROCm. Ordinary build tools
(Cargo, rustc, hipcc and the host compiler) retain their own licenses. The C++
reference programs under `tests/reference/` link libraries such as ICU,
libpng, libjpeg-turbo and libcurl of the build host; they are development
tools and not part of the binary.

## Test data

The test inputs in the repository are synthetic or written for the tests,
except for the data below. None of it is part of the binary.

| Data | Files | Source | License |
| --- | --- | --- | --- |
| English speech recording (10 s) and its transcript | `tests/functional/fixtures/audio/clear-english-voice.*` | Gufo's `tests/functional/fixtures/audio`, supplied and released for publication by Gufo's maintainer | `MIT` (Gufo) |
| 75 benchmark questions: 25 GPQA Diamond (one modified, marked in the file), 25 SuperGPQA, 25 AIME 2025 | `tests/fixtures/eval/antirez-ds4.json`; one GPQA question also in `src/models/deepseek_v4_flash/tests/fixtures/forward.json` | The DS4 capability subset, [antirez/ds4](https://github.com/antirez/ds4) `ds4_eval.c` at `84cc882352757baf628a1776badf7cc54d584e28`, from [GPQA](https://huggingface.co/datasets/Wanfq/gpqa) (Rein et al., 2023), [SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA) (M-A-P, 2025) and [AIME 2025](https://huggingface.co/datasets/test-time-compute/aime_2025) | `CC-BY-4.0` (GPQA), `ODC-By-1.0` (SuperGPQA), `MIT` as the AIME 2025 dataset declares (the problems are the Mathematical Association of America's) |
| 105 DeepSeek prompts and official 0731 continuations | `tests/models/deepseek_v4_flash/fixtures/official-0731.json` | [antirez/ds4](https://github.com/antirez/ds4) at `6289c516273979173abbc062209a81dd3706b804`; the fixture retains source hashes and its upstream notice | `MIT` |
| Transcript of Qwen's English ASR example | `src/models/qwen3_asr/tests/fixtures/qwen3-asr-en.json` | The `asr_en.wav` example of Qwen3-ASR; the recording itself stays out of the repository ([local fixtures](docs/development/TESTING.md#local-fixtures)) | Qwen's example |
| Opening of *Alice's Adventures in Wonderland* (Lewis Carroll, 1865) | `tests/models/qwen3_tts/quality/long-form.txt` and the Qwen3-TTS reference sentence | [Project Gutenberg eBook #11](https://www.gutenberg.org/ebooks/11) | Public domain |

## External Model Artifacts (Non-Distributed)

Model checkpoints are not part of the rusty-gufo source or binary
distribution. Operators obtain them directly from their publisher and remain
responsible for the terms governing their location and use.

### Qwen3.8 27B and Qwen3.5

- **Artifact**: Unsloth's GGUFs of Qwen's Qwen3.8 27B
  ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
  at `ce331efc48d5722b4b8041f72793e530eae18d9b` for the UD-Q4_K_XL and its
  BF16 vision sidecar, at `4ca720788d1e01f1bff70c033e0d0028fd02e502` for the
  UD-Q8_K_XL), z-lab's DFlash2 drafter
  ([z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF)
  at `2d9571f8ce46e151f61c6499c99dee6079e1d610`) and the dense Qwen3.5 0.8B
  to 9B (`unsloth/Qwen3.5-*-GGUF`, revisions in the model page).
- **License**: Apache-2.0, as the GGUF metadata and model cards declare.
  rusty-gufo neither ships nor automatically downloads these weights.

### Qwen3.8 Flash-Next

- **Artifact**: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
  at `d96201194f103c906994f283f504209dc8d2a10c`: the UD-Q4_K_XL shards, the
  shared Q8_0 MTP sidecar and the BF16 vision sidecar.
- **License**: Qwen's Qwen Community License 1.0, as the
  [model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) declares.
  rusty-gufo neither ships nor automatically downloads these weights.

### Qwen4 35B-A3B

- **Artifact**: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
  at `400b9113d44de8dfb8541a690aebbeaf8f597d3b`: the UD-Q4_K_XL shards, the
  Q8_0 MTP file and the BF16 vision sidecar.
- **License**: Apache-2.0, as Gufo's model catalog declares for it.
  rusty-gufo neither ships nor automatically downloads these weights.

### DeepSeek V4 Flash

- **Artifact**: antirez's [deepseek-v4-gguf](https://huggingface.co/antirez/deepseek-v4-gguf)
  Flash 0731 IQ2XXS GGUF at `1cd7b564460821938add0475a60b942c409295e0` and the
  DSpark support GGUF at `e7f04037032990db0346398d249baf9fb9df1ccc`.
- **License**: MIT, as the GGUF metadata and DeepSeek's model card declare.
  rusty-gufo neither ships nor automatically downloads these weights.

### Qwen3-ASR and Qwen3-TTS

- **Artifact**: Qwen's [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
  at `7278e1e70fe206f11671096ffdd38061171dd6e5` and the Qwen3-TTS 12Hz 1.7B
  CustomVoice, VoiceDesign and Base checkpoints (revisions in the model page),
  BF16 safetensors.
- **License**: Apache-2.0, as the model cards declare. rusty-gufo neither
  ships nor automatically downloads these weights.

### EmbeddingGemma 2

- **Artifact**: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) at revision `914f7f89142e33e77833254d9c9b90c3cef7303b`, with BF16 safetensors, a tokenizer, and a model configuration.  rusty-gufo reads the safetensors directly.
- **License**: Apache-2.0 as declared in the model card metadata.  rusty-gufo neither ships nor automatically downloads these weights.
- **Reference implementation**: Transformers and sentence-transformers, both Apache-2.0.  The Python reference dependencies are development-only.

### Gemma 4

- **Artifact**: Unsloth's GGUFs of Google's Gemma 4 26B-A4B, 31B and 31B QAT
  instruction-tuned models, with their `gemma4-assistant` MTP drafters and
  BF16 vision sidecars.
- **License**: Apache-2.0, Google's [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license),
  as the model cards declare. rusty-gufo neither ships nor automatically downloads
  these weights.

### Qwen3.6 35B-A3B

- **Artifact**: Unsloth's GGUFs of Qwen's Qwen3.6 35B-A3B (`unsloth/Qwen3.6-35B-A3B-GGUF`),
  with its MTP layer and BF16 vision sidecar, and the DFlash2 draft
  `aminya/Qwen3.6-35B-A3B-DFlash2-GGUF`, converted from `incoai/Qwen3.6-35B-A3B-DFlash2`.
- **License**: Apache-2.0, as the model cards declare. rusty-gufo neither ships nor
  automatically downloads these weights.

### Nemotron 3.5 Bolt

- **Artifact**: NVIDIA's `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` and
  vision projector
  ([nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF)
  at `e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246`) and the optional LiLiCorr
  drafter (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF` at
  `182d2987939e12f458298b5d5f6ef98912f4ad6c`).
- **License**: NVIDIA's model license as published with the files.
  rusty-gufo neither ships nor automatically downloads these weights.

### Inkling 2 Mini

- **Artifact**: Unsloth's `Inkling-2-Mini-UD-Q4_K_XL.gguf` and vision
  projector `mmproj-BF16.gguf`
  ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
  at `8078d149286eec7193795413b9e0643da6d11fa1`), and the DFlash2 drafter
  `Inkling-2-Mini-DFlash2-Q4_K_M.gguf`
  ([gufo-org/Inkling-2-Mini-DFlash2-GGUF](https://huggingface.co/gufo-org/Inkling-2-Mini-DFlash2-GGUF)
  at `96e03104870e60b3ac1220ed24150bba9c4eb5a6`).
- **License**: Apache-2.0, as the model cards declare. rusty-gufo neither
  ships nor automatically downloads these weights.
- **Reference implementation**: Gufo v0.40.0's C++ build; development-only.

### NemoChonk Nano 95B-A7B (Mistral 5)

- **Artifact**: Unsloth's two-shard `UD-Q4_K_XL` GGUF, the MTP layer
  `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` and the vision projector
  `mmproj-BF16.gguf`
  ([unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)
  at `25d0e9572ce7fec24a70273d1b1e745f5f052290`).
- **License**: the model's license as published with the files. rusty-gufo
  neither ships nor automatically downloads these weights.
- **Reference implementation**: Gufo v0.44.0's C++ build; development-only.

### OmniVoice

- **Artifact**: [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)
  at `c5fdb5ccb189668d56333f77ba2629f4cd7535f4`, the Hugging Face directory with float32 safetensors, a tokenizer, the
  configuration and the Higgs Audio v2 audio tokenizer (`audio_tokenizer/`).
- **License**: the weights under CC-BY-NC-4.0 and the audio tokenizer under
  the Boson Higgs Audio 2 Community License, as their model cards declare.
  rusty-gufo neither ships nor automatically downloads these weights.
- **Reference implementation**: k2-fsa/OmniVoice's Python package
  (Apache-2.0) with transformers (Apache-2.0); development-only.

### VoxCPM2

- **Artifact**: [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) at
  `7936080b41163874f38610f46f438e2c0757f9fd`, the Hugging Face directory with
  bfloat16 safetensors, the float32 AudioVAE checkpoint, a tokenizer and the
  configuration; or audio.cpp's GGUF conversions of it
  ([audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)
  at `73ce4162f6cce370dd533c6782b772135c1b2a8e`, `VoxCPM2-GGUF/`).
- **License**: Apache-2.0, as OpenBMB's model card declares; audio.cpp's
  repository publishes its conversions under its own terms. rusty-gufo
  neither ships nor automatically downloads these weights.
- **Reference implementation**: OpenBMB's VoxCPM Python package
  (Apache-2.0) at `300e4260b509066151d623dc9c0aa922cf82232b`;
  development-only.

### Nemotron 3.5 ASR Streaming 0.6B

- **Artifact**: [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
  at `ea30d66debe3740a08b573244286791d423d6b3e`, the Hugging Face directory
  with float32 safetensors, a tokenizer and the model and processor
  configuration.
- **License**: [OpenMDW-1.1](https://openmdw.ai/license/1-1/), as NVIDIA's
  model card declares. rusty-gufo neither ships nor automatically downloads
  these weights.
- **Reference implementation**: Hugging Face transformers 5.22.2
  (Apache-2.0); development-only.

### Nemotron 3 Diarization

- **Artifact**: [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  at `52a432672732425e4c19765b9fec9b5810e6f4ba`, the Hugging Face directory
  with float32 safetensors and the model and processor configuration.
- **License**: [OpenMDW-1.1](https://openmdw.ai/license/1-1/), as NVIDIA's
  model card declares. rusty-gufo neither ships nor automatically downloads
  these weights.
- **Reference implementation**: Hugging Face transformers 5.27.1
  (Apache-2.0); development-only. `src/models/nemotron_diarization` follows
  its `Nemotron3DiarizationForAudioFrameClassification`, the speaker cache
  included.

### ReDimNet2+

- **Artifact**: [lab260/redimnet2-plus](https://huggingface.co/lab260/redimnet2-plus)
  at `8c27e7129ed1f532062e82f507c172ef70a4cfe5`, a PyTorch checkpoint and its
  configuration.
- **License**: Apache-2.0, as LAB260's model card declares. rusty-gufo
  neither ships nor automatically downloads these weights.
- **Reference implementation**: the `redimnet2` package (MIT);
  development-only.

### TitaNet Large

- **Artifact**: [nvidia/speakerverification_en_titanet_large](https://huggingface.co/nvidia/speakerverification_en_titanet_large)
  at `0dc382f40121a5fbd34db10a2bb04d826c2be6a8`, a NeMo archive.
- **License**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), as
  NVIDIA's model card declares. rusty-gufo neither ships nor automatically
  downloads these weights.
- **Reference implementation**: NVIDIA NeMo 3.1.0 (Apache-2.0);
  development-only.

### MiniMax H3

- **Artifact**: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
  at `42ed227ee7df40d41602854ae760620d6eb651fe`: the FL2VA text encoder,
  Omni Transformer, VisualVAE, AudioVAE, tokenizer, scheduler configuration
  and metadata under `FL2VA/`, as BF16 and F32 safetensors. The checkpoint is
  access-controlled: every operator obtains access from MiniMax directly.
- **License**: the MiniMax H3 Community License Agreement dated August 2,
  2026, or a separate authorization of the operator where it requires one
  (the license file's SHA-256 at the pinned revision is
  `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`).
  Copyright © 2026 MiniMax. All Rights Reserved. rusty-gufo neither ships
  nor automatically downloads these weights, and having its source grants no
  right to them.
- **Serving**: the engine supplies the numerical execution only. Whoever
  exposes the model through an API is responsible for the publisher's user
  terms, acceptable use, safeguards, disclosures, reporting, attribution and
  territorial requirements.
- **Qwen3-VL-32B encoder component**: the prompt encoder through layer 50
  and the vision tower are Qwen3-VL weights
  ([QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), `Apache-2.0`),
  supplied as part of the pinned checkpoint and not distributed by
  rusty-gufo.
- **Reference implementation**: Gufo v0.40.0's C++ build; development-only.

### Qwen-Image-2.1

- **Artifact**: [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1),
  revision `b3179ad355be050328e483a9dfdd9e60cd62adfa`; separate BF16
  safetensors, tokenizer and model configuration.
- **License**: [Qwen Research License Agreement, September 20, 2026](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/b3179ad355be050328e483a9dfdd9e60cd62adfa/LICENSE).
  The granted use is non-commercial; commercial use requires a separate license.
  rusty-gufo neither ships nor automatically downloads these weights.
- **Reference implementation**: Diffusers and Transformers, Apache-2.0.
  Native inference follows the [pinned operator contract](src/models/qwen_image_21/UPSTREAM.md);
  Python reference dependencies are development-only.
- **Publisher notice**: “Qwen is licensed under the Qwen RESEARCH LICENSE
  AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd.
  All Rights Reserved.”
