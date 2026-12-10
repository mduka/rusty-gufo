// The C++ MiniMax H3 prompt encoder's output for the Rust prompt tests
// (docs/development/TESTING.md, "Local fixtures"): the prompt file's UTF-8
// text through the pinned tokenizer, then EncodePromptLayer50 with
// `--layers N` Qwen3-VL layers (default 50, the production conditioning).
// Stage prompt/<NAME>-L<N> under $GUFO_MINIMAX_H3_FIXTURES (h3_dump.hpp):
// prompt (u8), ids (u32), layer50 (bf16 [tokens, 5120]), tags (u8, all 1 on
// this text-only path) and the telemetry values (layers, dispatches, peaks,
// per-layer load/GPU ms). A denoiser dump reads layer50 from this stage.
// `--no-prefetch` turns the layer prefetch thread off (the output must not
// change). GPU: streams two layers at a time (~1 GB each, ~50 GB read for 50
// layers), peak a few GiB.
//
// Build with ./build.sh UPSTREAM cpp_prompt_dump, then:
//   ./cpp_prompt_dump MODEL_ROOT NAME PROMPT_FILE [--layers N] [--no-prefetch]
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "h3_dump.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"

namespace h3 = gufo::minimax_h3;

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: " << argv[0]
              << " MODEL_ROOT NAME PROMPT_FILE [--layers N] [--no-prefetch]\n";
    return 2;
  }
  const std::filesystem::path root = argv[1];
  const std::string name = argv[2];
  const std::string prompt = h3dump::ReadText(argv[3]);
  const h3dump::Options options(argc, argv, 4);
  h3::PromptEncoderOptions encoder;
  encoder.layer_count = static_cast<std::size_t>(
      options.Int("layers", static_cast<long long>(h3::kPromptEncoderLayers)));
  encoder.prefetch_layers = !options.Has("no-prefetch");

  std::string error;
  h3::Tokenizer tokenizer;
  h3dump::Check(h3::Tokenizer::Load(root / "FL2VA/tokenizer/tokenizer.json",
                                    &tokenizer, &error),
                "tokenizer", error);
  std::vector<std::uint32_t> ids;
  h3dump::Check(tokenizer.EncodePrompt(prompt, &ids, &error), "encode", error);
  const h3::ModelInventory inventory = h3dump::Inspect(root);
  h3::PromptEmbedding embedding;
  h3::PromptEncoderTelemetry telemetry;
  h3dump::Check(h3::EncodePromptLayer50(inventory, ids, encoder, nullptr,
                                        &embedding, &telemetry, &error),
                "EncodePromptLayer50", error);

  h3dump::Stage stage(
      "prompt/" + name + "-L" + std::to_string(encoder.layer_count), argc,
      argv);
  stage.Text("prompt", prompt);
  stage.U32("ids", ids, {ids.size()});
  stage.Bf16("layer50", embedding.values, {embedding.tokens, embedding.width});
  const std::vector<std::uint8_t> tags =
      embedding.tags.empty() ? std::vector<std::uint8_t>(embedding.tokens, 1)
                             : embedding.tags;
  stage.U8("tags", tags, {tags.size()});
  stage.Value("tags_from_encoder", !embedding.tags.empty());
  stage.Value("layers", encoder.layer_count);
  stage.Value("prefetch", encoder.prefetch_layers);
  stage.Value("tokens", embedding.tokens);
  stage.Value("total_dispatches", telemetry.total_dispatches);
  stage.Value("embedding_weight_bytes", telemetry.embedding_weight_bytes);
  stage.Value("activation_bytes", telemetry.activation_bytes);
  stage.Value("peak_device_bytes", telemetry.peak_device_bytes);
  stage.Value("peak_registered_host_bytes",
              telemetry.peak_registered_host_bytes);
  stage.Value("live_registered_host_bytes_after",
              telemetry.live_registered_host_bytes_after);
  std::vector<double> timings;
  double load_ms = 0.0;
  double gpu_ms = 0.0;
  for (const auto& layer : telemetry.layers) {
    timings.insert(timings.end(), {layer.load_ms, layer.prefetch_wait_ms,
                                   layer.submit_ms, layer.gpu_ms});
    load_ms += layer.load_ms;
    gpu_ms += layer.gpu_ms;
  }
  stage.F64("layer_timings_ms", timings, {telemetry.layers.size(), 4});
  stage.Finish();
  std::cout << "h3 prompt " << name << ": tokens=" << embedding.tokens
            << " layers=" << encoder.layer_count << " load_ms=" << load_ms
            << " gpu_ms=" << gpu_ms << " peak_device_gib="
            << static_cast<double>(telemetry.peak_device_bytes) /
                   (1024.0 * 1024.0 * 1024.0)
            << '\n';
  return 0;
}
