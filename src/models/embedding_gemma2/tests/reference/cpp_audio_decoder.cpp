// Records the C++ audio decoder (embedding_gemma2::DecodeAudio) for the
// bit-exact comparison with the Rust decoder (tests/audio.rs): for every
// case of the official audio_decoder_golden.json fixture and every further
// file, the sample count and the SHA-256 of the little-endian float32
// samples, or the error message.
//
// Build against the Gufo v0.34.0 release tree ($SRC, built as in
// docs/development/PARITY.md), linking its compiled decoder:
//   B=$SRC/build/release E=$B/extensions/build/embedding_gemma2/build
//   g++ -std=c++20 -O2 -I$SRC -I$SRC/include cpp_audio_decoder.cpp \
//     -o cpp_audio_decoder $E/libgufo_embedding_gemma2.a $B/libgufo_core.a \
//     $B/src/core/rust/cargo/relwithdebinfo/libgufo_rust.a \
//     -lopus -lcrypto -lpthread -ldl
//   F=../fixtures
//   ./cpp_audio_decoder $F/audio_decoder_golden.json \
//     $F/id3-cbr-without-xing.mp3 > $F/audio_decoder_cpp.json
#include <openssl/sha.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/embedding_gemma2/audio_decoder.hpp"

namespace {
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

std::vector<std::uint8_t> Hex(const std::string& hex) {
  std::vector<std::uint8_t> bytes;
  const auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
    bytes.push_back(
        static_cast<std::uint8_t>(nibble(hex[i]) * 16 + nibble(hex[i + 1])));
  return bytes;
}

std::string Record(const std::string& name,
                   const std::vector<std::uint8_t>& bytes) {
  std::ostringstream out;
  out << "{\"name\": \"" << name << "\", ";
  try {
    const auto samples = gufo::models::embedding_gemma2::DecodeAudio(bytes);
    out << "\"samples\": " << samples.size() << ", \"sha256\": \""
        << Sha256(samples) << "\"}";
  } catch (const std::exception& error) {
    out << "\"error\": \"" << error.what() << "\"}";
  }
  return out.str();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: cpp_audio_decoder audio_decoder_golden.json "
                 "[FILE...]\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  std::ostringstream contents;
  contents << input.rdbuf();
  const auto fixture = gufo::json::parse(contents.str());
  std::cout << "{\n  \"source\": \"Gufo v0.34.0 embedding_gemma2::DecodeAudio, "
               "tests/reference/cpp_audio_decoder.cpp\",\n  \"cases\": [";
  const char* separator = "\n    ";
  for (const auto& probe : fixture.find("cases")->items()) {
    std::cout << separator
              << Record(probe.member_str("name"),
                        Hex(probe.member_str("encoded_hex")));
    separator = ",\n    ";
  }
  for (int i = 2; i < argc; ++i) {
    std::ifstream file(argv[i], std::ios::binary);
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file),
                                          {}};
    std::string name = argv[i];
    name = name.substr(name.find_last_of('/') + 1);
    std::cout << separator << Record(name, bytes);
  }
  std::cout << "\n  ]\n}\n";
  return 0;
}
