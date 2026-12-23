// What Gufo's NemoChonk vision path makes of images, for tests/vision_model.rs,
// which does the same: the grid, the preprocessed pixels and the encoder's rows
// of synthetic images and of files, then the runner's prompts with images and
// the tokens it answers with.
//
//   vision_dump MODEL MTP_MODEL MMPROJ IMAGES OUT
//
// IMAGES: a directory of PNG, JPEG and WebP files, read in name order; the
// prompts use the first three. Hashes are FNV-1a over 32-bit words.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_runner.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/ledger.hpp"

namespace {

using namespace gufo;
namespace v = gufo::models::nemochonk::vision;
constexpr std::uint32_t kContext = 16384;
constexpr std::size_t kTokens = 48;

template<class T>
std::uint64_t Fnv(std::span<const T> values) {
  static_assert(sizeof(T) == sizeof(std::uint32_t));
  std::uint64_t h = 14695981039346656037ULL;
  for (const T value : values)
    h = (h ^ std::bit_cast<std::uint32_t>(value)) * 1099511628211ULL;
  return h;
}

/// A gradient with noise.
v::RgbImage Synthetic(int width, int height) {
  v::RgbImage image{width, height, {}};
  std::uint32_t s =
      0x9e3779b9U ^ static_cast<std::uint32_t>(width * 131 + height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c) {
        s = s * 1664525U + 1013904223U;
        const int smooth = ((x * (c + 1) + y * (3 - c)) >> 2) & 255;
        image.rgb.push_back(static_cast<std::uint8_t>(
            (smooth * 3 + static_cast<int>(s >> 24)) >> 2));
      }
  return image;
}

struct Encoder {
  std::unique_ptr<v::VisionEncoder> vision;
  hipStream_t stream{};
  FILE* out;

  void Encode(const std::string& name, const v::RgbImage& image) const {
    const v::ImageGrid grid = v::PlanGrid(image.width, image.height);
    const auto pixels =
        v::Preprocess(image.rgb, image.width, image.height, grid);
    std::vector<float> rows(grid.embeddings() * v::kOutputWidth);
    float* device = nullptr;
    if (hipMalloc(&device, rows.size() * sizeof(float)) != hipSuccess)
      throw std::runtime_error("cannot allocate the rows");
    vision->Encode(pixels, grid, device, stream);
    if (hipMemcpy(rows.data(), device, rows.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
      throw std::runtime_error("cannot read the rows");
    (void)hipFree(device);
    std::vector<std::uint32_t> bytes(image.rgb.begin(), image.rgb.end());
    std::fprintf(
        out,
        "%s: %dx%d %016" PRIx64 " grid %dx%d %016" PRIx64 " %016" PRIx64 "\n",
        name.c_str(), image.width, image.height,
        Fnv(std::span<const std::uint32_t>(bytes)), grid.cols, grid.rows,
        Fnv(std::span<const float>(pixels)), Fnv(std::span<const float>(rows)));
  }
};

struct NoBorrowers final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

struct Prompts {
  const ext::TextModelRunner& runner;
  cache::Adapter& adapter;
  NoBorrowers& guard;
  FILE* out;

  void Run(const char* name, const ext::ChatRequest& request) {
    const auto prompt = runner.PreparePrompt(request);
    const auto& ids = prompt->tokens;
    std::fprintf(
        out, "== %s\n%zu tokens %016" PRIx64 ", stable %zu, shared %zu\n", name,
        ids.size(), Fnv(std::span<const ext::TextRunnerToken>(ids)),
        prompt->cache_prefix_tokens, prompt->shared_prefix_tokens);
    for (const auto& prefix : prompt->context->cache_prefixes)
      std::fprintf(out, "image at %zu after %s\n", prefix.token_count,
                   prefix.identity.empty() ? "nothing" : "images");

    const auto slot = adapter.CreateSlot(guard);
    const auto state = runner.BindComponentState(adapter, *slot);
    runner.SetPromptContext(*state, prompt->context);
    for (std::size_t at = 0; at < ids.size();)
      at += runner.Prefill(*state, ids, at, ids.size()).consumed_tokens;
    sampling::SamplingConfig greedy;
    greedy.seed = 0;
    sampling::SamplerState sampler(greedy, ids);
    std::size_t drafted = 0, accepted = 0;
    for (std::size_t n = 0; n < kTokens;) {
      const auto step = runner.DecodeStep(*state, kTokens - n, sampler);
      if (step.failure)
        std::rethrow_exception(step.failure);
      drafted += step.draft_tokens;
      accepted += step.draft_accepted_tokens;
      for (const auto& s : step.selections) {
        std::fprintf(out, "%u ", static_cast<unsigned>(s.token));
        sampler.Accept(s.token);
      }
      n += step.selections.size();
      if (step.stop)
        break;
    }
    std::fprintf(out, "\n%zu of %zu drafts kept\n", accepted, drafted);
  }
};

using Bytes = std::shared_ptr<const std::vector<std::uint8_t>>;

ext::ChatMessage Message(ext::ChatRole role, std::string text,
                         std::vector<std::pair<std::size_t, Bytes>> images) {
  ext::ChatMessage message(role, std::move(text));
  for (auto& [offset, bytes] : images)
    message.images.push_back({offset, std::move(bytes)});
  return message;
}

int Main(char** argv) {
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(argv[4]))
    paths.push_back(entry.path());
  std::sort(paths.begin(), paths.end());
  std::vector<Bytes> files;
  for (const auto& path : paths) {
    std::ifstream in(path, std::ios::binary);
    files.push_back(std::make_shared<const std::vector<std::uint8_t>>(
        std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()));
  }
  if (files.size() < 3)
    throw std::runtime_error("too few images");
  FILE* out = std::fopen(argv[5], "w");
  if (out == nullptr)
    throw std::runtime_error("cannot write the output");

  std::string error;
  {
    Encoder encoder{v::VisionEncoder::Open(argv[3], &error), {}, out};
    if (!encoder.vision)
      throw std::runtime_error(error);
    if (hipStreamCreate(&encoder.stream) != hipSuccess)
      throw std::runtime_error("cannot create a stream");
    // One cell, odd counts of cells and patches past a multiple of 128, block
    // means, area weights, growing axes, and the largest and longest grids.
    constexpr std::pair<int, int> kSizes[] = {
        {1, 1},       {28, 28},     {30, 700},  {200, 333},  {448, 448},
        {640, 480},   {1021, 767},  {1540, 28}, {900, 1540}, {3080, 1540},
        {1540, 1540}, {4000, 3000}, {17, 5000},
    };
    for (const auto& [width, height] : kSizes)
      encoder.Encode("synthetic", Synthetic(width, height));
    for (std::size_t i = 0; i < files.size(); ++i)
      encoder.Encode(paths[i].filename().string(), v::DecodeImage(*files[i]));
    (void)hipStreamDestroy(encoder.stream);
  }

  ext::TextRunnerOptions options;
  options.model_path = argv[1];
  options.max_context = kContext;
  options.vision_model_path = argv[3];
  options.speculative.backend = ext::TextSpeculativeBackend::kMtp;
  options.speculative.draft_model_path = argv[2];
  const auto runner =
      models::nemochonk::CreateNemoChonkTextRunner(options, &error);
  if (!runner)
    throw std::runtime_error(error);
  constexpr std::size_t kUnlimited = std::size_t{1} << 62;
  cache::ResourceLedger ledger(
      cache::ResourceLimits{kUnlimited, kUnlimited, kUnlimited, kUnlimited});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  NoBorrowers guard;
  Prompts prompts{*runner, *resources->adapter, guard, out};

  using enum ext::ChatRole;
  prompts.Run(
      "one",
      ext::ChatRequest({
          Message(kUser, "Describe this image in detail.", {{0, files[0]}}),
      }));
  prompts.Run("two", ext::ChatRequest({
                         Message(kSystem, "You answer briefly.", {}),
                         Message(kUser, "First: , then: . What differs?",
                                 {{7, files[1]}, {15, files[0]}}),
                     }));
  prompts.Run("history", ext::ChatRequest({
                             Message(kUser, "What is this?", {{0, files[0]}}),
                             Message(kAssistant, "A photograph.", {}),
                             Message(kUser, "And this?", {{9, files[2]}}),
                         }));
  // The image's rows begin inside a pass and end in the next one.
  std::string text;
  for (int i = 0; i < 700; ++i)
    text += "line " + std::to_string(i) + "\n";
  const std::size_t offset = text.size();
  prompts.Run("long", ext::ChatRequest({
                          Message(kUser, text + "What does the image show?",
                                  {{offset, files[1]}}),
                      }));
  std::fclose(out);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "usage: %s MODEL MTP_MODEL MMPROJ IMAGES OUT\n",
                 argv[0]);
    return 2;
  }
  try {
    return Main(argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
