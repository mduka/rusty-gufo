// Greedy fixture for the Rust port's tests/engine_model.rs
// (GUFO_INKLING2_GREEDY), recorded from the C++ engine:
//
//   inkling2_greedy --model GGUF (--text FILE [--n N] | --ids ids.bin)
//                   --gen G [--ctx C] --out greedy.txt
//
// Prefills the prompt in one Forward, takes the argmax of the session's host
// logits (first index of the maximum), then G - 1 Engine::Step calls, each
// fed the previous token (Step's device argmax). Writes
//   # comment
//   prompt <ids...>
//   greedy <ids...>
// Built with oracle.cpp by build.sh beside this file.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/text/tokenizer.hpp"

namespace {
bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  std::string model, text, ids_in, out_path;
  std::size_t n = 0, gen = 32;
  std::uint32_t ctx = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--model")
      model = next();
    else if (k == "--text")
      text = next();
    else if (k == "--ids")
      ids_in = next();
    else if (k == "--n")
      n = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--gen")
      gen = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--ctx")
      ctx =
          static_cast<std::uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
    else if (k == "--out")
      out_path = next();
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (model.empty() || out_path.empty() || (text.empty() && ids_in.empty()) ||
      gen == 0) {
    std::fprintf(
        stderr,
        "usage: inkling2_greedy --model GGUF (--text F [--n N] | --ids "
        "F) --gen G --out F\n");
    return 2;
  }
  std::string err;
  std::vector<std::int32_t> ids;
  if (!ids_in.empty()) {
    std::string raw;
    if (!ReadFile(ids_in, &raw)) {
      std::fprintf(stderr, "cannot read %s\n", ids_in.c_str());
      return 1;
    }
    ids.resize(raw.size() / 4);
    std::memcpy(ids.data(), raw.data(), ids.size() * 4);
  } else {
    auto tok = inkling2::text::Tokenizer::CreateFromGguf(model, &err);
    if (!tok) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
    std::string s;
    if (!ReadFile(text, &s)) {
      std::fprintf(stderr, "cannot read %s\n", text.c_str());
      return 1;
    }
    const auto all = tok->Encode(s, false);
    ids.assign(all.begin(), all.end());
  }
  if (n && n < ids.size())
    ids.resize(n);
  if (ids.empty()) {
    std::fprintf(stderr, "empty prompt\n");
    return 1;
  }
  gufo::core::GgufOpenOptions open;
  open.allow_unsized_tensors = true;
  std::shared_ptr<const gufo::core::GgufReader> reader =
      gufo::core::GgufReader::OpenFile(model, &err, open);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  const std::uint32_t c =
      ctx ? ctx : static_cast<std::uint32_t>(ids.size() + gen + 16);
  auto engine = gufo::models::inkling2::Engine::Create(reader, c, &err);
  if (!engine) {
    std::fprintf(stderr, "engine: %s\n", err.c_str());
    return 1;
  }
  auto session = engine->NewSession();
  engine->Forward(*session, ids);
  const auto& logits = session->logits();
  std::int32_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i)
    if (logits[i] > logits[static_cast<std::size_t>(best)])
      best = static_cast<std::int32_t>(i);
  std::vector<std::int32_t> out{best};
  while (out.size() < gen) {
    std::int32_t next = 0;
    engine->Step(*session, out.back(), &next);
    out.push_back(next);
  }
  std::ofstream f(out_path);
  f << "# inkling2 greedy v1: " << model << ", context " << c << "\nprompt";
  for (auto t : ids)
    f << ' ' << t;
  f << "\ngreedy";
  for (auto t : out)
    f << ' ' << t;
  f << '\n';
  std::fprintf(stderr, "wrote %zu prompt and %zu greedy tokens\n", ids.size(),
               out.size());
  return 0;
}
