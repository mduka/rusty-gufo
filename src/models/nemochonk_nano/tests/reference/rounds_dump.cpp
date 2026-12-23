// What the NemoChonk runner emits when it drafts, for tests/rounds.rs, which
// decodes the same requests: the tokens, drafts and kept drafts of every
// step, the random state and the log probabilities.
//
//   rounds_dump MODEL MTP_MODEL IDS OUT
//
// IDS: token ids, one per line, at least 40000.
#include <bit>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_runner.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/ledger.hpp"

namespace {

using namespace gufo;
using Ids = std::vector<ext::TextRunnerToken>;
constexpr std::uint32_t kContext = 8192;
constexpr std::size_t kTokens = 96;

struct NoBorrowers final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

struct Request {
  Ids prompt;
  sampling::SamplingConfig config;
};

struct Lane {
  std::unique_ptr<cache::Slot> slot;
  std::unique_ptr<ext::TextRunnerState> state;
  sampling::SamplerState sampler;
  std::size_t emitted{0};
  bool done{false};
};

struct Dump {
  const ext::TextModelRunner& runner;
  cache::Adapter& adapter;
  NoBorrowers& guard;
  FILE* out;

  static void Logprobs(FILE* out, const sampling::TokenLogprobs& l) {
    std::fprintf(out, " (%u:%016" PRIx64, l.selected.token,
                 std::bit_cast<std::uint64_t>(l.selected.logprob));
    for (const auto& top : l.top)
      std::fprintf(out, " %u:%016" PRIx64, top.token,
                   std::bit_cast<std::uint64_t>(top.logprob));
    std::fprintf(out, ")");
  }

  void Step(std::size_t i, Lane& lane, const ext::TextDecodeStep& step) {
    if (step.failure)
      std::rethrow_exception(step.failure);
    std::fprintf(out, "%zu: %zu/%zu", i, step.draft_accepted_tokens,
                 step.draft_tokens);
    for (const auto& s : step.selections) {
      std::fprintf(out, " %u", static_cast<unsigned>(s.token));
      if (s.logprobs)
        Logprobs(out, *s.logprobs);
      lane.sampler.Accept(s.token);
    }
    std::fprintf(out, step.stop ? " stop\n" : "\n");
    lane.emitted += step.selections.size();
    lane.done = step.stop || lane.emitted >= kTokens;
  }

  /// The requests decode together, each step in one call for those not done.
  void Run(const char* name, const std::vector<Request>& requests) {
    std::fprintf(out, "== %s\n", name);
    std::vector<Lane> lanes;
    for (const auto& r : requests) {
      Lane lane{adapter.CreateSlot(guard), nullptr,
                sampling::SamplerState(r.config, r.prompt)};
      lane.state = runner.BindComponentState(adapter, *lane.slot);
      lane.state->SetStopAtEos(false);
      for (std::size_t at = 0; at < r.prompt.size();)
        at += runner.Prefill(*lane.state, r.prompt, at, r.prompt.size())
                  .consumed_tokens;
      lanes.push_back(std::move(lane));
    }
    while (true) {
      std::vector<ext::TextRunnerDecode> decodes;
      std::vector<std::size_t> at;
      for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto& lane = lanes[i];
        if (lane.done)
          continue;
        decodes.push_back({*lane.state, kTokens - lane.emitted, lane.sampler});
        at.push_back(i);
      }
      if (decodes.empty())
        break;
      if (decodes.size() == 1) {
        auto& d = decodes.front();
        Step(at[0], lanes[at[0]],
             runner.DecodeStep(d.state, d.max_tokens, d.sampler));
        continue;
      }
      const auto steps = runner.DecodeBatch(decodes);
      for (std::size_t i = 0; i < at.size(); ++i)
        Step(at[i], lanes[at[i]], steps[i]);
    }
    for (std::size_t i = 0; i < lanes.size(); ++i)
      std::fprintf(out, "%zu: rng %016" PRIx64 "\n", i,
                   lanes[i].sampler.rng_state());
    // A state goes before its slot.
    for (auto& lane : lanes)
      lane.state.reset();
  }
};

int Main(char** argv) {
  Ids ids;
  std::ifstream in(argv[3]);
  for (std::uint32_t id = 0; in >> id;)
    ids.push_back(static_cast<ext::TextRunnerToken>(id));
  if (ids.size() < 40000)
    throw std::runtime_error("too few ids");
  const auto text = [&](std::size_t from, std::size_t n) {
    return Ids(ids.begin() + static_cast<std::ptrdiff_t>(from),
               ids.begin() + static_cast<std::ptrdiff_t>(from + n));
  };
  // Its end occurred before: lookups draft.
  auto repeated = text(30000, 600);
  repeated.insert(repeated.end(), ids.begin() + 30000, ids.begin() + 30300);

  ext::TextRunnerOptions options;
  options.model_path = argv[1];
  options.max_context = kContext;
  options.speculative.backend = ext::TextSpeculativeBackend::kMtp;
  options.speculative.draft_model_path = argv[2];
  std::string error;
  const auto runner =
      models::nemochonk::CreateNemoChonkTextRunner(options, &error);
  if (!runner)
    throw std::runtime_error(error);
  constexpr std::size_t kUnlimited = std::size_t{1} << 62;
  cache::ResourceLedger ledger(
      cache::ResourceLimits{kUnlimited, kUnlimited, kUnlimited, kUnlimited});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  NoBorrowers guard;
  FILE* out = std::fopen(argv[4], "w");
  if (out == nullptr)
    throw std::runtime_error("cannot write the output");
  Dump dump{*runner, *resources->adapter, guard, out};

  // Seeded: a greedy request leaves its random state alone.
  sampling::SamplingConfig greedy;
  greedy.seed = 0;
  const auto sampled = [](std::int64_t seed) {
    sampling::SamplingConfig c;
    c.temperature = 1.0F;
    c.min_p = 0.005F;
    c.seed = seed;
    return c;
  };
  auto filtered = sampled(3);
  filtered.temperature = 0.8F;
  filtered.top_k = 40;
  filtered.top_p = 0.9F;
  filtered.min_p = 0.0F;
  filtered.presence_penalty = 0.5F;
  auto penalized = greedy;
  penalized.repeat_penalty = 1.1F;
  penalized.frequency_penalty = 0.2F;
  auto observed = greedy;
  observed.logprobs = 3;
  auto observed_sampled = sampled(4);
  observed_sampled.logprobs = 1;

  dump.Run("greedy", {{text(0, 1200), greedy}});
  dump.Run("greedy 2", {{text(5000, 700), greedy}});
  dump.Run("greedy repeated", {{repeated, greedy}});
  dump.Run("sampled", {{text(0, 1200), sampled(1)}});
  dump.Run("sampled 2", {{text(20000, 2500), sampled(2)}});
  dump.Run("sampled repeated", {{repeated, sampled(5)}});
  dump.Run("filtered", {{text(5000, 700), filtered}});
  dump.Run("penalized", {{text(5000, 700), penalized}});
  dump.Run("observed", {{text(0, 1200), observed}});
  dump.Run("observed sampled", {{text(0, 1200), observed_sampled}});
  dump.Run("context end", {{text(8000, kContext - 21), greedy}});
  dump.Run("pair", {{text(0, 1200), greedy}, {text(20000, 2500), sampled(2)}});
  dump.Run("repeated pair", {{repeated, sampled(5)}, {repeated, greedy}});
  dump.Run("three", {{text(0, 1200), greedy},
                     {text(20000, 2500), sampled(2)},
                     {text(5000, 700), observed}});
  std::fclose(out);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s MODEL MTP_MODEL IDS OUT\n", argv[0]);
    return 2;
  }
  try {
    return Main(argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
