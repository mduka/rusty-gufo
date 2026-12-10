// Shared writer of the MiniMax H3 C++ reference dumps (the cpp_*_dump.cpp
// programs here; docs/development/TESTING.md, "Local fixtures"). A stage
// directory $GUFO_MINIMAX_H3_FIXTURES/<stage> (default target/minimax-h3)
// holds raw little-endian tensors named <name>.<ext> (ext u16 for bf16, else
// the dtype: f32, f64, u8, u32, i32, u64; a '/' in a name is a subdirectory,
// e.g. preset/dev/geometry.i32) and an index.json that lists, per
// tensor, its file, dtype, shape, byte count and SHA-256, plus the stage's
// scalar values (numbers, strings, flags) as JSON. The index is written last:
// a stage without index.json is incomplete. Rewriting a stage replaces its
// files and index; files of earlier runs that the new run does not write stay
// until removed.
#ifndef GUFO_MINIMAX_H3_TESTS_REFERENCE_H3_DUMP_HPP_
#define GUFO_MINIMAX_H3_TESTS_REFERENCE_H3_DUMP_HPP_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/sha256.hpp>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"

namespace h3dump {

namespace h3 = gufo::minimax_h3;

inline std::string JsonString(std::string_view text) {
  std::ostringstream out;
  out << '"';
  for (const char raw : text) {
    const auto c = static_cast<unsigned char>(raw);
    switch (c) {
      case '"':
        out << "\\\"";
        break;
      case '\\':
        out << "\\\\";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        if (c < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out << "\\u00" << kHex[c >> 4U] << kHex[c & 15U];
        } else {
          out << raw;
        }
    }
  }
  out << '"';
  return out.str();
}

// A double as JSON that round-trips exactly (17 significant digits).
inline std::string JsonNumber(double value) {
  std::ostringstream out;
  out.precision(17);
  out << value;
  return out.str();
}

[[noreturn]] inline void Fail(const std::string& what,
                              const std::string& error) {
  std::cerr << what << ": " << error << '\n';
  std::exit(1);
}

inline void Check(bool ok, const std::string& what, const std::string& error) {
  if (!ok) {
    Fail(what, error);
  }
}

inline std::filesystem::path FixtureRoot() {
  const char* root = std::getenv("GUFO_MINIMAX_H3_FIXTURES");
  return root != nullptr && *root != '\0'
             ? std::filesystem::path(root)
             : std::filesystem::path("target/minimax-h3");
}

// The pinned source manifest: $GUFO_H3_SOURCE_MANIFEST, else the upstream
// tree's copy that build.sh compiles in.
inline std::filesystem::path SourceManifest() {
  const char* manifest = std::getenv("GUFO_H3_SOURCE_MANIFEST");
  if (manifest != nullptr && *manifest != '\0') {
    return manifest;
  }
#if defined(H3_DUMP_SOURCE_MANIFEST)
  return H3_DUMP_SOURCE_MANIFEST;
#else
  Fail("source manifest", "set GUFO_H3_SOURCE_MANIFEST");
#endif
}

inline h3::ModelInventory Inspect(const std::filesystem::path& root) {
  std::string error;
  auto inventory = h3::ModelInventory::Inspect(root, SourceManifest(), &error);
  Check(inventory.has_value(), "inspect " + root.string(), error);
  return std::move(*inventory);
}

template<typename T>
std::vector<T> ReadRaw(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail("read", "cannot open " + path.string());
  }
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  if (bytes.size() % sizeof(T) != 0) {
    Fail("read", path.string() + " is not a whole number of elements");
  }
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

inline std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail("read", "cannot open " + path.string());
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

class Stage {
public:
  // `stage` may contain '/' (e.g. "block/0-528-row_parallel").
  Stage(std::string stage, int argc, char** argv)
      : name_(std::move(stage)), directory_(FixtureRoot() / name_) {
    std::filesystem::create_directories(directory_);
    // A run that fails before Finish leaves no index, so a stage is never
    // half old, half new.
    std::filesystem::remove(directory_ / "index.json");
    for (int index = 0; index < argc; ++index) {
      arguments_.emplace_back(argv[index]);
    }
  }
  ~Stage() { Finish(); }

  Stage(const Stage&) = delete;
  Stage& operator=(const Stage&) = delete;

  [[nodiscard]] const std::filesystem::path& directory() const noexcept {
    return directory_;
  }

  template<typename T>
  void Tensor(const std::string& name, std::string_view dtype,
              std::span<const T> values, std::vector<std::uint64_t> shape) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::uint64_t count = 1;
    for (const auto extent : shape) {
      count *= extent;
    }
    if (count != values.size()) {
      Fail("tensor " + name, "shape does not match " +
                                 std::to_string(values.size()) + " elements");
    }
    const std::string extension = dtype == "bf16" ? "u16" : std::string(dtype);
    const std::string file = name + "." + extension;
    const std::span<const std::uint8_t> bytes(
        reinterpret_cast<const std::uint8_t*>(values.data()),
        values.size_bytes());
    {
      // A name with '/' lands in a subdirectory of the stage.
      std::filesystem::create_directories((directory_ / file).parent_path());
      std::ofstream out(directory_ / file, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
      if (!out) {
        Fail("write", (directory_ / file).string());
      }
    }
    std::ostringstream entry;
    entry << "{\"file\": " << JsonString(file)
          << ", \"dtype\": " << JsonString(dtype) << ", \"shape\": [";
    for (std::size_t index = 0; index < shape.size(); ++index) {
      entry << (index == 0 ? "" : ", ") << shape[index];
    }
    entry << "], \"bytes\": " << bytes.size()
          << ", \"sha256\": " << JsonString(gufo::crypto::Sha256Hex(bytes))
          << "}";
    tensors_[name] = entry.str();
  }

  void Bf16(const std::string& name, std::span<const std::uint16_t> values,
            std::vector<std::uint64_t> shape) {
    Tensor(name, "bf16", values, std::move(shape));
  }
  void F32(const std::string& name, std::span<const float> values,
           std::vector<std::uint64_t> shape) {
    Tensor(name, "f32", values, std::move(shape));
  }
  void F64(const std::string& name, std::span<const double> values,
           std::vector<std::uint64_t> shape) {
    Tensor(name, "f64", values, std::move(shape));
  }
  void U8(const std::string& name, std::span<const std::uint8_t> values,
          std::vector<std::uint64_t> shape) {
    Tensor(name, "u8", values, std::move(shape));
  }
  void U32(const std::string& name, std::span<const std::uint32_t> values,
           std::vector<std::uint64_t> shape) {
    Tensor(name, "u32", values, std::move(shape));
  }
  void I32(const std::string& name, std::span<const std::int32_t> values,
           std::vector<std::uint64_t> shape) {
    Tensor(name, "i32", values, std::move(shape));
  }
  void U64(const std::string& name, std::span<const std::uint64_t> values,
           std::vector<std::uint64_t> shape) {
    Tensor(name, "u64", values, std::move(shape));
  }
  // UTF-8 text (prompts, JSON reports) as a u8 tensor.
  void Text(const std::string& name, std::string_view text) {
    U8(name,
       std::span<const std::uint8_t>(
           reinterpret_cast<const std::uint8_t*>(text.data()), text.size()),
       {text.size()});
  }

  // A JSON literal (already encoded) under `name` in index.json's "values".
  void Raw(const std::string& name, std::string json) {
    values_[name] = std::move(json);
  }
  void Value(const std::string& name, std::string_view text) {
    Raw(name, JsonString(text));
  }
  void Value(const std::string& name, const char* text) {
    Raw(name, JsonString(text));
  }
  void Value(const std::string& name, bool flag) {
    Raw(name, flag ? "true" : "false");
  }
  void Value(const std::string& name, double number) {
    Raw(name, JsonNumber(number));
  }
  template<typename T>
    requires std::is_integral_v<T>
  void Value(const std::string& name, T number) {
    Raw(name, std::to_string(number));
  }

  void Finish() {
    if (finished_) {
      return;
    }
    finished_ = true;
    std::ostringstream index;
    index << "{\n  \"schema\": \"gufo.minimax-h3-reference-dump.v1\",\n"
          << "  \"stage\": " << JsonString(name_) << ",\n"
          << "  \"source\": \"Gufo v0.40.0 C++\",\n  \"arguments\": [";
    for (std::size_t index_ = 0; index_ < arguments_.size(); ++index_) {
      index
          << (index_ == 0 ? "" : ", ")
          << JsonString(
                 index_ == 0
                     ? std::filesystem::path(arguments_[0]).filename().string()
                     : arguments_[index_]);
    }
    index << "],\n  \"tensors\": {";
    bool first = true;
    for (const auto& [name, entry] : tensors_) {
      index << (first ? "\n" : ",\n") << "    " << JsonString(name) << ": "
            << entry;
      first = false;
    }
    index << (first ? "" : "\n  ") << "},\n  \"values\": {";
    first = true;
    for (const auto& [name, value] : values_) {
      index << (first ? "\n" : ",\n") << "    " << JsonString(name) << ": "
            << value;
      first = false;
    }
    index << (first ? "" : "\n  ") << "}\n}\n";
    std::ofstream out(directory_ / "index.json", std::ios::trunc);
    out << index.str();
    if (!out) {
      Fail("write", (directory_ / "index.json").string());
    }
    std::cerr << "wrote " << directory_.string() << " (" << tensors_.size()
              << " tensors, " << values_.size() << " values)\n";
  }

private:
  std::string name_;
  std::filesystem::path directory_;
  std::vector<std::string> arguments_;
  std::map<std::string, std::string> tensors_;
  std::map<std::string, std::string> values_;
  bool finished_{false};
};

// The arguments after the positional ones: --key value pairs and bare flags.
class Options {
public:
  Options(int argc, char** argv, int first) {
    for (int index = first; index < argc; ++index) {
      const std::string_view argument = argv[index];
      if (!argument.starts_with("--")) {
        Fail("arguments", "unexpected " + std::string(argument));
      }
      const std::string key(argument.substr(2));
      if (index + 1 < argc &&
          !std::string_view(argv[index + 1]).starts_with("--")) {
        values_[key] = argv[++index];
      } else {
        values_[key] = "";
      }
    }
  }

  [[nodiscard]] bool Has(const std::string& key) const {
    return values_.contains(key);
  }
  [[nodiscard]] std::string Get(const std::string& key,
                                std::string fallback = {}) const {
    const auto found = values_.find(key);
    return found == values_.end() ? fallback : found->second;
  }
  [[nodiscard]] long long Int(const std::string& key,
                              long long fallback) const {
    const auto found = values_.find(key);
    return found == values_.end() ? fallback
                                  : std::stoll(found->second, nullptr, 0);
  }

private:
  std::map<std::string, std::string> values_;
};

inline std::vector<std::string> SplitList(std::string_view text) {
  std::vector<std::string> items;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t end = std::min(text.find(',', begin), text.size());
    if (end > begin) {
      items.emplace_back(text.substr(begin, end - begin));
    }
    begin = end + 1;
  }
  return items;
}

}  // namespace h3dump

#endif  // GUFO_MINIMAX_H3_TESTS_REFERENCE_H3_DUMP_HPP_
