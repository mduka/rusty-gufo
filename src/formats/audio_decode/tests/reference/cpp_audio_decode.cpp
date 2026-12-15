// Records Gufo v0.42.0's core::DecodeAudio and core::Resample for the
// bit-exact comparison with gufo-audio-decode (tests/cpp_parity.rs): for every
// input and every mode, the status, or the rate, channels, sample count and
// the SHA-256 of the little-endian float32 samples. An input `a+b` is the
// concatenation of the files a and b.
//
// Modes: `all` (kAll, up to 8 channels, 1 Hz to 192 kHz, four hours: the
// Nemotron ASR limits), `all_mono` (the same with downmix_mono), `all_16k`
// (all_mono resampled to 16 kHz, as Nemotron ASR uploads), `pcm_wav` (the
// default AudioLimits of serve and Qwen3-TTS) and `pcm_wav_32` (max_pcm_bits
// 32, 30 minutes: Qwen3-ASR).
//
// Build against the v0.42.0 release tree ($SRC, built as in
// docs/development/PARITY.md), compiling its decoder glue and linking its
// compiled Rust decoder. The program makes no HIP call:
//   B=$SRC/build/release
//   g++ -std=c++20 -O2 -I$SRC -I$SRC/include cpp_audio_decode.cpp \
//     $SRC/src/formats/audio_decode/cpp/audio.cpp -o cpp_audio_decode \
//     $B/src/platform/ffi/rust_bundle/cargo/relwithdebinfo/libgufo_rust.a \
//     -lopus -lcrypto -lpthread -ldl
//   cd ../fixtures
//   ../reference/cpp_audio_decode <inputs> > audio_decode_cpp.json
#include <openssl/sha.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/formats/audio_decode/cpp/audio.hpp"

namespace {
namespace core = gufo::core;

std::string Sha256(const std::vector<float>& values) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(values.data()),
         values.size() * sizeof(float), digest);
  std::string hex;
  char byte[3];
  for (const unsigned char value : digest) {
    std::snprintf(byte, sizeof(byte), "%02x", value);
    hex += byte;
  }
  return hex;
}

const char* Name(core::AudioStatus status) {
  switch (status) {
    case core::AudioStatus::kUnrecognized:
      return "unrecognized";
    case core::AudioStatus::kMalformedHeader:
      return "malformed_header";
    case core::AudioStatus::kUnsupportedCodec:
      return "unsupported_codec";
    case core::AudioStatus::kUnsupportedLayout:
      return "unsupported_layout";
    case core::AudioStatus::kOutOfBounds:
      return "out_of_bounds";
    case core::AudioStatus::kNoAudio:
      return "no_audio";
    case core::AudioStatus::kTooLong:
      return "too_long";
    case core::AudioStatus::kTruncated:
      return "truncated";
    case core::AudioStatus::kNonFinite:
      return "non_finite";
    case core::AudioStatus::kStopped:
      return "stopped";
  }
  return "unknown";
}

std::vector<std::byte> Read(const std::string& spec) {
  std::vector<std::byte> bytes;
  std::size_t begin = 0;
  while (begin <= spec.size()) {
    const std::size_t end = std::min(spec.find('+', begin), spec.size());
    std::ifstream file(spec.substr(begin, end - begin), std::ios::binary);
    if (!file) {
      throw std::runtime_error("cannot read " +
                               spec.substr(begin, end - begin));
    }
    const std::vector<char> chars{std::istreambuf_iterator<char>(file), {}};
    for (const char c : chars) {
      bytes.push_back(static_cast<std::byte>(c));
    }
    begin = end + 1;
  }
  return bytes;
}

std::string Record(const std::string& input, const std::string& mode,
                   std::span<const std::byte> bytes) {
  core::AudioLimits limits;
  if (mode.starts_with("all")) {
    limits.formats = core::AudioFormats::kAll;
    limits.max_seconds = 4 * 3600;
    limits.downmix_mono = mode != "all";
  } else if (mode == "pcm_wav_32") {
    limits.max_pcm_bits = 32;
    limits.max_seconds = 30 * 60;
  }
  std::ostringstream out;
  out << "{\"input\": \"" << input << "\", \"mode\": \"" << mode << "\", ";
  try {
    core::DecodedAudio audio = core::DecodeAudio(bytes, limits);
    if (mode == "all_16k" && audio.sample_rate != 16000) {
      audio.samples = core::Resample(audio.samples, audio.sample_rate, 16000);
      audio.sample_rate = 16000;
    }
    out << "\"status\": \"ok\", \"sample_rate\": " << audio.sample_rate
        << ", \"channels\": " << audio.channels
        << ", \"samples\": " << audio.samples.size() << ", \"sha256\": \""
        << Sha256(audio.samples) << "\"}";
  } catch (const core::AudioError& error) {
    out << "\"status\": \"" << Name(error.status()) << "\"}";
  }
  return out.str();
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << "{\n  \"source\": \"Gufo v0.42.0 core::DecodeAudio and "
                 "core::Resample, tests/reference/cpp_audio_decode.cpp\",\n"
                 "  \"cases\": [";
    const char* separator = "\n    ";
    for (int i = 1; i < argc; ++i) {
      const std::vector<std::byte> bytes = Read(argv[i]);
      for (const char* mode :
           {"all", "all_mono", "all_16k", "pcm_wav", "pcm_wav_32"}) {
        std::cout << separator << Record(argv[i], mode, bytes);
        separator = ",\n    ";
      }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
