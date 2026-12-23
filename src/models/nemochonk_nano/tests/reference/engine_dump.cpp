// What the NemoChonk engine computes, for tests/engine_model.rs, which runs
// the same calls: tokens, drafts, and hashes of logits and session states.
//
//   engine_dump MODEL MTP_MODEL IDS OUT_DIR
//
// IDS: token ids, one per line, at least 72000. Writes OUT_DIR/short.txt and
// OUT_DIR/long.txt, a line per value.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

namespace {

using namespace gufo::models::nemochonk;
using Ids = std::vector<std::int32_t>;
using Span = std::span<const std::int32_t>;
constexpr std::size_t kV = Config::kVocab;
constexpr std::size_t kContext = 80000;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

struct Dump {
  Engine& e;
  FILE* out;
  float* logits;  // device [16][kV]
  std::vector<std::uint8_t> host;

  // FNV-1a over little-endian 32-bit words.
  std::uint64_t Hash(const void* device, std::size_t bytes) {
    host.resize(bytes);
    Check(hipStreamSynchronize(e.stream()), "sync");
    if (bytes > 0)
      Check(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost),
            "read");
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < bytes; i += 4) {
      std::uint32_t w;
      std::memcpy(&w, host.data() + i, 4);
      h = (h ^ w) * 1099511628211ull;
    }
    return h;
  }
  void Line(const char* what, std::size_t i, std::uint64_t h) {
    std::fprintf(out, "%s %zu %016llx\n", what, i,
                 static_cast<unsigned long long>(h));
  }
  void Token(const char* what, std::size_t i, std::int32_t t) {
    std::fprintf(out, "%s %zu %d\n", what, i, t);
  }
  void Rows(const char* what, const float* rows, std::size_t n) {
    for (std::size_t r = 0; r < n; ++r)
      Line(what, r, Hash(rows + r * kV, kV * 4));
  }
  void Mqa(const char* what, const Session::Mqa& m, std::size_t rows) {
    Line(what, 0, Hash(m.k, rows * Config::kHeadDim * 2));
    Line(what, 1, Hash(m.v, rows * Config::kHeadDim * 2));
    Line(what, 2, Hash(m.idx, rows * Config::kIdxDim * 2));
  }
  void State(const Session& s) {
    std::fprintf(out, "position %zu %zu\n", s.position(), s.mtp_rows());
    const auto& blocks = e.config().blocks;
    for (std::size_t il = 0; il < blocks.size(); ++il) {
      const std::string name = "block" + std::to_string(il);
      if (blocks[il].mixer == Mixer::kMqa) {
        Mqa(name.c_str(), s.mqa[il], s.position());
      } else {
        Line(name.c_str(), 0, Hash(s.gdp[il].state, 24 * 64 * 128 * 4));
        Line(name.c_str(), 1, Hash(s.gdp[il].conv, 3 * 16896 * 4));
      }
    }
    Mqa("mtp", s.mtp, s.mtp_rows());
    Line("h_last", 0, Hash(s.h_last(), Config::kEmbd * 4));
  }
  void Scenario(const char* name) {
    std::fprintf(out, "== %s\n", name);
    std::fflush(out);
  }
  std::int32_t Best(const Session& s) {
    std::int32_t t = 0;
    e.ArgmaxHost(s.logits(), 1, &t);
    return t;
  }

  void Greedy(Session& s, int steps) {
    for (int i = 0; i < steps; ++i) {
      const std::int32_t t[1] = {Best(s)};
      Token("token", i, t[0]);
      e.Decode(s, t, nullptr);
      Line("logits", i, Hash(s.logits(), kV * 4));
    }
  }

  // Every row of one pass.
  void EveryRow(Span ids) {
    Scenario("every row");
    auto s = e.NewSession();
    float* rows = nullptr;
    Check(hipMalloc(&rows, ids.size() * kV * 4), "rows");
    e.PrefillRows(*s, ids, rows);
    Rows("logits", rows, ids.size());
    Check(hipFree(rows), "free");
    State(*s);
  }

  void Ar(Span prompt, int steps) {
    Scenario("greedy");
    auto s = e.NewSession();
    e.Prefill(*s, prompt, true);
    Line("prompt", 0, Hash(s->logits(), kV * 4));
    State(*s);
    Greedy(*s, steps);
    State(*s);
  }

  // Greedy speculation; the screen's margin alternates between none, the
  // argmax alone and a sampler's.
  void Spec(Span prompt, int steps) {
    Scenario("drafts");
    auto s = e.NewSession();
    e.Prefill(*s, prompt, true);
    std::int32_t t = Best(*s);
    for (int i = 0; i < steps; ++i) {
      Ids rows{t};
      for (int d = 0; d < Engine::kDraftDepth + i % 3; ++d) {
        const auto pick = e.MtpDraftGreedy(*s, rows.back(), d);
        rows.push_back(pick.token);
        std::uint32_t bits;
        std::memcpy(&bits, &pick.prob, 4);
        std::fprintf(out, "draft %d %d %08x\n", d, pick.token, bits);
        if (pick.prob < Engine::kDraftGate / static_cast<float>(1 + i % 2))
          break;
      }
      const std::optional<float> screens[] = {std::nullopt, 0.0F, -6.5F};
      e.Verify(*s, rows, logits, screens[i % 3]);
      Rows("verified", logits, rows.size());
      std::int32_t best[Engine::kMaxVerifyRows];
      e.ArgmaxHost(logits, static_cast<int>(rows.size()), best);
      int keep = 1;
      while (keep < static_cast<int>(rows.size()) &&
             best[keep - 1] == rows[keep])
        ++keep;
      Token("keep", i, keep);
      e.SetFrontierLogits(*s, logits + (keep - 1) * kV,
                          screens[i % 3].has_value());
      e.Accept(*s, keep);
      t = best[keep - 1];
      e.FullLogits(*s);
      Line("frontier", i, Hash(s->logits(), kV * 4));
    }
    State(*s);
  }

  // Branched verifications of each kind, each path accepted in turn.
  void Tree(Span prompt, int steps) {
    Scenario("tree");
    auto s = e.NewSession();
    e.Prefill(*s, prompt, true);
    std::int32_t t = Best(*s);
    for (int i = 0; i < steps; ++i) {
      std::int32_t ids0[8], ids1[8];
      float lg0[8], lg1[8];
      e.MtpDraftTop(*s, t, 0, 8, ids0, lg0);
      e.MtpDraftTop(*s, ids0[0], 1, 8, ids1, lg1);
      for (int j = 0; j < 8; ++j) {
        std::uint32_t a, b;
        std::memcpy(&a, &lg0[j], 4);
        std::memcpy(&b, &lg1[j], 4);
        std::fprintf(out, "top %d %d %08x %d %08x\n", j, ids0[j], a, ids1[j],
                     b);
      }
      const int mode = i % 3;
      const std::int32_t rows[4] = {t, ids0[0], ids1[0],
                                    mode == 1 ? ids0[1] : ids1[1]};
      e.Verify(*s, rows, logits, std::nullopt, mode);
      Rows("verified", logits, 4);
      std::int32_t best[4];
      e.ArgmaxHost(logits, 4, best);
      const int accept = i % 4 == 0 ? i % 3 : 3;
      e.AcceptTree(*s, accept);
      t = best[accept];
    }
    State(*s);
  }

  // Sessions of different lengths in one step, then in one verification.
  void Batch(Span ids, int steps) {
    Scenario("batch");
    constexpr std::size_t kLengths[] = {100, 2046, 2500};
    std::vector<std::unique_ptr<Session>> owned;
    std::vector<Session*> all;
    for (const std::size_t n : kLengths) {
      owned.push_back(e.NewSession());
      e.Prefill(*owned.back(), ids.subspan(n, n), true);
      all.push_back(owned.back().get());
    }
    for (int i = 0; i < steps; ++i) {
      Ids next;
      for (Session* s : all)
        next.push_back(Best(*s));
      e.DecodeBatch(all, next);
      for (std::size_t l = 0; l < all.size(); ++l) {
        Token("token", l, next[l]);
        Line("logits", l, Hash(all[l]->logits(), kV * 4));
      }
    }
    const Span parts[] = {ids.subspan(7, 1), ids.subspan(20, 3),
                          ids.subspan(40, 4)};
    e.VerifyBatch(all, parts, logits);
    Rows("verified", logits, 8);
    e.Accept(*all[2], 2);
    e.Accept(*all[0], 1);
    e.Accept(*all[1], 3);
    e.VerifyBatch(all, parts, logits, 0.0F);
    Rows("screened", logits, 8);
    e.Accept(*all[1], 1);
    e.Accept(*all[2], 4);
    e.Accept(*all[0], 1);
    for (Session* s : all)
      State(*s);
  }

  // A wide pass in layer groups that captures states inside it.
  void Capture(Span prompt) {
    Scenario("captures");
    auto s = e.NewSession();
    PrefillYield yield;
    yield.groups = 4;
    yield.yield = [] {};
    const std::size_t at[] = {1, 1000, 2049, 4999};
    const std::size_t gdp = 32;
    e.PrefillThrough(
        *s, prompt, true, at,
        [&](std::size_t i, const Engine::PrefillCheckpoint& c) {
          Line("captured logits", i, Hash(c.logits, kV * 4));
          Line("captured hidden", i, Hash(c.h_last, Config::kEmbd * 4));
          Line("captured state", i, Hash(c.gdp_state, gdp * 196608 * 4));
          Line("captured conv", i, Hash(c.gdp_conv, gdp * 50688 * 4));
        },
        &yield);
    Line("prompt", 0, Hash(s->logits(), kV * 4));
    State(*s);
  }

  // Rows in place of token embeddings.
  void Input(Span prompt) {
    Scenario("input rows");
    constexpr std::size_t kFirst = 10, kCount = 50;
    std::vector<float> rows(kCount * Config::kEmbd);
    for (std::size_t i = 0; i < rows.size(); ++i)
      rows[i] = (static_cast<float>(i * 7919 % 2003) - 1001.0F) / 65536.0F;
    float* device = nullptr;
    Check(hipMalloc(&device, rows.size() * 4), "input rows");
    Check(
        hipMemcpy(device, rows.data(), rows.size() * 4, hipMemcpyHostToDevice),
        "input rows");
    auto s = e.NewSession();
    const Session::InputRows spans[] = {{kFirst, kCount, device}};
    s->SetInputRows(spans);
    e.Prefill(*s, prompt.subspan(0, 40), false);
    e.Prefill(*s, prompt.subspan(40), true);
    s->SetInputRows({});
    Line("prompt", 0, Hash(s->logits(), kV * 4));
    State(*s);
    Check(hipFree(device), "free");
  }

  // Positions past which keys are selected without scoring them all.
  void Long(Span ids) {
    Scenario("long");
    auto s = e.NewSession();
    e.Prefill(*s, ids.subspan(0, 70000), true);
    Line("prompt", 0, Hash(s->logits(), kV * 4));
    e.Prefill(*s, ids.subspan(70000, 700), true);
    Line("prompt", 1, Hash(s->logits(), kV * 4));
    Greedy(*s, 6);
    e.Verify(*s, ids.subspan(70700, 8), logits);
    Rows("verified", logits, 8);
    e.Accept(*s, 5);
    const auto pick = e.MtpDraftGreedy(*s, ids[70705], 0);
    Token("draft", 0, pick.token);
    State(*s);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s MODEL MTP_MODEL IDS OUT_DIR\n", argv[0]);
    return 2;
  }
  Ids ids;
  std::ifstream in(argv[3]);
  for (std::int32_t id; in >> id;)
    ids.push_back(id);
  if (ids.size() < 72000) {
    std::fprintf(stderr, "%s: %zu ids\n", argv[3], ids.size());
    return 1;
  }
  std::string error;
  auto engine = Engine::Load(argv[1], kContext, &error, argv[2]);
  if (!engine) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  std::fprintf(stderr, "loaded\n");
  float* logits = nullptr;
  Check(hipMalloc(&logits, 16 * kV * 4), "logits");
  const Span all(ids);
  Dump dump{*engine, nullptr, logits, {}};
  const std::string dir = argv[4];
  dump.out = std::fopen((dir + "/short.txt").c_str(), "w");
  if (dump.out == nullptr)
    return 1;
  dump.EveryRow(all.subspan(0, 200));
  dump.Ar(all.subspan(0, 3000), 32);
  dump.Spec(all.subspan(500, 2030), 18);
  dump.Tree(all.subspan(900, 1200), 12);
  dump.Batch(all, 6);
  dump.Capture(all.subspan(0, 5000));
  dump.Input(all.subspan(0, 300));
  std::fclose(dump.out);
  std::fprintf(stderr, "short done\n");
  dump.out = std::fopen((dir + "/long.txt").c_str(), "w");
  if (dump.out == nullptr)
    return 1;
  dump.Long(all);
  std::fclose(dump.out);
  Check(hipFree(logits), "free");
  return 0;
}
