// The live sessions' resampler of the C++ extension on fixed inputs: prints
// FNV-1a (64-bit) hashes of its float32 output, which tests/host.rs
// compares, and writes each clip at 24 kHz as PCM16 (truncated
// clamp(x) * 32767, as Gufo encodes PCM16), the realtime input of
// realtime_reference.py.
//
//   c++ -O2 -std=c++20 -I EXT resample_clips.cpp EXT/resampler.cpp \
//     -o resample_clips
//   resample_clips english.wav english24.pcm german.wav german24.pcm
//
// EXT is the extension's directory (gufo-extensions/nemotron_asr c256b69);
// Gufo 0.34.0 builds it with the same flags (-O2, no -march), so no
// contraction changes the sums.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "resampler.hpp"

namespace asr = gufo::models::nemotron_asr;

namespace {

std::uint64_t Fnv(const std::vector<float>& values) {
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  for (const float value : values) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    for (int i = 0; i < 4; ++i) {
      hash ^= (bits >> (8 * i)) & 0xff;
      hash *= 0x100000001b3ULL;
    }
  }
  return hash;
}

// tests/support's Splits.
struct Splits {
  std::uint32_t state;
  std::size_t Next(std::size_t limit) {
    state = state * 1664525U + 1013904223U;
    return 1 + (state >> 8) % limit;
  }
};

std::vector<float> Resample(std::uint32_t from, std::uint32_t to,
                            const std::vector<float>& in, std::size_t split) {
  asr::Resampler resampler(from, to);
  std::vector<float> out;
  Splits splits{7};
  for (std::size_t at = 0; at < in.size();) {
    const std::size_t n =
        std::min(in.size() - at, split == 0 ? in.size() : splits.Next(split));
    resampler.Push(std::span<const float>(in.data() + at, n), &out);
    at += n;
  }
  resampler.Finish(&out);
  return out;
}

// The data chunk of a 16-bit PCM WAV as value / 32768.
std::vector<float> ReadWav16(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  const std::vector<unsigned char> b((std::istreambuf_iterator<char>(file)),
                                     {});
  for (std::size_t at = 12; at + 8 <= b.size();) {
    const std::uint32_t size =
        b[at + 4] | b[at + 5] << 8 | b[at + 6] << 16 | b[at + 7] << 24;
    if (std::memcmp(&b[at], "data", 4) == 0) {
      std::vector<float> samples(size / 2);
      for (std::size_t i = 0; i < samples.size(); ++i)
        samples[i] = static_cast<std::int16_t>(b[at + 8 + 2 * i] |
                                               b[at + 9 + 2 * i] << 8) /
                     32768.0F;
      return samples;
    }
    at += 8 + size + (size & 1);
  }
  return {};
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<float> tone(24000);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] = 0.5F * static_cast<float>(std::sin(2.0 * std::numbers::pi *
                                                 1000.0 * i / 24000.0));
  const auto print = [](const char* what, const std::vector<float>& out) {
    std::printf("%s: %zu samples, %016llx\n", what, out.size(),
                static_cast<unsigned long long>(Fnv(out)));
  };
  print("tone 24 -> 16 kHz", Resample(24000, 16000, tone, 0));
  print("tone 44.1 -> 16 kHz, pieces of 1000",
        Resample(44100, 16000, tone, 1000));
  print("tone 8 -> 16 kHz, pieces of 5", Resample(8000, 16000, tone, 5));
  for (int a = 1; a + 1 < argc; a += 2) {
    const auto up = Resample(16000, 24000, ReadWav16(argv[a]), 0);
    print(argv[a], up);
    print("  back to 16 kHz, pieces of 4800", Resample(24000, 16000, up, 4800));
    std::ofstream out(argv[a + 1], std::ios::binary);
    for (const float sample : up) {
      const auto value =
          static_cast<std::int16_t>(std::clamp(sample, -1.0F, 1.0F) * 32767.0F);
      out.put(static_cast<char>(value & 0xff));
      out.put(static_cast<char>((value >> 8) & 0xff));
    }
  }
}
