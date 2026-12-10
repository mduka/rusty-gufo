// The C++ MiniMax H3 keyframe (FL2VA first/last frame) path for the Rust
// vision, VisualVAE encoder and multimodal prompt tests
// (docs/development/TESTING.md, "Local fixtures"), set up as
// GenerateTextVideo sets it up (generation.cpp): the keyframe files decoded,
// the canvas resolved from PRESET and the geometry anchor (the first
// keyframe, or a lone last one), each keyframe fitted to it (the anchor
// stretched, a follower cover-cropped) and patched for the vision tower.
// Stage keyframe/<NAME> under $GUFO_MINIMAX_H3_FIXTURES (h3_dump.hpp):
//   canvas (i32 [internal w, h, output w, h]), keyframes (u8 [first, last])
//   <first|last>/decoded, rgb (u8), vision_pixels (f32 [rows, 1536]),
//     vision_output (bf16 [rows / 4, 5120]) and vision_deepstack
//     (bf16 [3, rows / 4, 5120]) of EncodeVision,
//     encoder_pixels (f32 [3, h, w], the ImageNet-normalized input),
//     encoder_moments (f32 [48, h / 16, w / 16]) and encoder/<stage> (the
//     first tile's trace: conv_in, down.0..5, norm_out, pre_quant, moments),
//     latent (f32 [24, h / 16, w / 16], EncodeKeyframeLatent's normalized
//     anchor latent)
//   presentation/ ids, tags, image_rows, rope_positions
//   prompt, layer50 (bf16 [rows, 5120]) and tags (u8) of
//     EncodePromptMultimodal, which a denoiser dump with --keyframes reads.
// GPU: the vision tower (~2-3 GiB), the VisualVAE encoder and the streamed
// prompt encoder, one at a time; ~50 GB read for the prompt encoder.
//
// Build with ./build.sh UPSTREAM cpp_keyframe_dump, then e.g.:
//   ./cpp_keyframe_dump MODEL_ROOT dev-first-last dev PROMPT_FILE
//       --first KEYFRAME_512_PNG --last host/keyframe-1664x928.png
// (one command line)
// Options: --first FILE, --last FILE (at least one), --no-multimodal (skips
// the prompt encoder).
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "h3_dump.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"
#include "src/models/minimax_h3/vision_tower.hpp"

namespace h3 = gufo::minimax_h3;

namespace {

// conditioning.cpp's pixel contract (EncodeKeyframeLatent): uint8 / 255,
// then ImageNet mean and deviation, planar.
constexpr float kPixelMean[3] = {0.485F, 0.456F, 0.406F};
constexpr float kPixelStd[3] = {0.229F, 0.224F, 0.225F};

struct Keyframe {
  std::string which;
  gufo::core::Image image;
  h3::PreparedKeyframe prepared;
  h3::KeyframeVision vision;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " MODEL_ROOT NAME PRESET PROMPT_FILE [--first FILE] "
                 "[--last FILE] [--no-multimodal]\n";
    return 2;
  }
  const std::filesystem::path root = argv[1];
  const std::string name = argv[2];
  const std::string prompt = h3dump::ReadText(argv[4]);
  const h3dump::Options options(argc, argv, 5);
  const bool have_first = options.Has("first");
  const bool have_last = options.Has("last");
  h3dump::Check(have_first || have_last, "keyframes",
                "give --first, --last or both");

  std::string error;
  std::vector<Keyframe> keyframes;
  for (const char* which : {"first", "last"}) {
    if (!options.Has(which)) {
      continue;
    }
    keyframes.emplace_back();
    keyframes.back().which = which;
    h3dump::Check(
        h3::DecodeKeyframe(options.Get(which), &keyframes.back().image, &error),
        which, error);
  }
  const auto preset = h3::ResolveGenerationPreset(argv[3], &error);
  h3dump::Check(preset.has_value(), "preset", error);
  const auto& anchor = keyframes.front().image;
  auto parameters =
      h3::ResolveKeyframeParameters(*preset, static_cast<int>(anchor.width),
                                    static_cast<int>(anchor.height), &error);
  h3dump::Check(parameters.has_value() &&
                    h3::ValidateGenerationParameters(*parameters, &error),
                "keyframe parameters", error);
  const int width = parameters->internal_width;
  const int height = parameters->internal_height;
  for (std::size_t index = 0; index < keyframes.size(); ++index) {
    auto& keyframe = keyframes[index];
    h3dump::Check(h3::PrepareKeyframe(keyframe.image, width, height, index > 0,
                                      &keyframe.prepared, &error),
                  keyframe.which, error);
    h3dump::Check(
        h3::image_processor::BuildKeyframeVision(
            keyframe.prepared.rgb, width, height, &keyframe.vision, &error),
        keyframe.which, error);
  }

  h3dump::Stage stage("keyframe/" + name, argc, argv);
  stage.Text("prompt", prompt);
  stage.I32("canvas",
            std::vector<std::int32_t>{width, height, parameters->output_width,
                                      parameters->output_height},
            {4});
  stage.U8("keyframes",
           std::vector<std::uint8_t>{static_cast<std::uint8_t>(have_first),
                                     static_cast<std::uint8_t>(have_last)},
           {2});
  const auto w = static_cast<std::uint64_t>(width);
  const auto h = static_cast<std::uint64_t>(height);
  for (const auto& keyframe : keyframes) {
    const std::string p = keyframe.which + "/";
    stage.U8(p + "decoded", keyframe.image.pixels,
             {keyframe.image.height, keyframe.image.width, 3});
    stage.U8(p + "rgb", keyframe.prepared.rgb, {h, w, 3});
    stage.F32(p + "vision_pixels", keyframe.vision.pixel_values,
              {keyframe.vision.pixel_values.size() / 1536, 1536});
    stage.Raw(p + "vision_grid",
              "[" + std::to_string(keyframe.vision.grid_h) + ", " +
                  std::to_string(keyframe.vision.grid_w) + "]");
  }

  h3::Tokenizer tokenizer;
  h3dump::Check(h3::Tokenizer::Load(root / "FL2VA/tokenizer/tokenizer.json",
                                    &tokenizer, &error),
                "tokenizer", error);
  std::vector<std::pair<int, int>> grids;
  std::vector<h3::KeyframeVision> visions;
  for (const auto& keyframe : keyframes) {
    grids.emplace_back(keyframe.vision.grid_h, keyframe.vision.grid_w);
    visions.push_back(keyframe.vision);
  }
  h3::KeyframePresentation presentation;
  h3dump::Check(h3::BuildKeyframePresentation(tokenizer, prompt, grids,
                                              &presentation, &error),
                "presentation", error);
  stage.U32("presentation/ids", presentation.ids, {presentation.ids.size()});
  stage.U8("presentation/tags", presentation.tags, {presentation.tags.size()});
  stage.U32("presentation/image_rows", presentation.image_rows,
            {presentation.image_rows.size()});
  stage.I32("presentation/rope_positions", presentation.rope_positions,
            {presentation.rope_positions.size() / 3, 3});

  const h3::ModelInventory inventory = h3dump::Inspect(root);
  constexpr std::uint64_t kWidth = h3::kPromptEncoderHiddenSize;
  for (const auto& keyframe : keyframes) {
    std::vector<std::uint16_t> output;
    std::vector<std::uint16_t> deepstack;
    h3dump::Check(h3::EncodeVision(inventory, keyframe.vision, nullptr, &output,
                                   &deepstack, &error),
                  "EncodeVision", error);
    stage.Bf16(keyframe.which + "/vision_output", output,
               {output.size() / kWidth, kWidth});
    stage.Bf16(keyframe.which + "/vision_deepstack", deepstack,
               {3, deepstack.size() / (3 * kWidth), kWidth});
  }

  if (!options.Has("no-multimodal")) {
    h3::PromptEmbedding embedding;
    h3::PromptEncoderTelemetry telemetry;
    h3dump::Check(
        h3::EncodePromptMultimodal(inventory, tokenizer, prompt, visions,
                                   nullptr, &embedding, &telemetry, &error),
        "EncodePromptMultimodal", error);
    stage.Bf16("layer50", embedding.values,
               {embedding.tokens, embedding.width});
    const std::vector<std::uint8_t> tags =
        embedding.tags.empty() ? std::vector<std::uint8_t>(embedding.tokens, 1)
                               : embedding.tags;
    stage.U8("tags", tags, {tags.size()});
    stage.Value("prompt/peak_device_bytes", telemetry.peak_device_bytes);
    stage.Value("prompt/total_dispatches", telemetry.total_dispatches);
    std::cout << "h3 keyframe " << name
              << ": multimodal rows=" << embedding.tokens << '\n';
  }

  {
    h3::VideoVaeTelemetry telemetry;
    std::unique_ptr<h3::VideoVaeEncoder> encoder =
        h3::VideoVaeEncoder::Create(inventory, nullptr, &telemetry, &error);
    h3dump::Check(encoder != nullptr, "VideoVaeEncoder::Create", error);
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    for (const auto& keyframe : keyframes) {
      std::vector<float> pixels(3U * plane);
      for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3U; ++channel) {
          const float scaled =
              static_cast<float>(keyframe.prepared.rgb[index * 3U + channel]) /
              255.0F;
          pixels[channel * plane + index] =
              (scaled - kPixelMean[channel]) / kPixelStd[channel];
        }
      }
      std::vector<float> moments;
      h3::VideoVaeEncoderTrace trace;
      h3dump::Check(encoder->EncodeKeyframeMoments(
                        pixels.data(), height, width, nullptr, &moments, &trace,
                        nullptr, nullptr, &telemetry, &error),
                    "EncodeKeyframeMoments", error);
      const std::string p = keyframe.which + "/";
      stage.F32(p + "encoder_pixels", pixels, {3, h, w});
      stage.F32(p + "encoder_moments", moments,
                {h3::kH3VaeEncoderMomentChannels, h / 16, w / 16});
      stage.Raw(p + "encoder_tile", "[" + std::to_string(trace.tile_height) +
                                        ", " +
                                        std::to_string(trace.tile_width) + "]");
      for (const auto& traced : trace.stages) {
        stage.F32(p + "encoder/" + traced.name, traced.values,
                  {static_cast<std::uint64_t>(traced.channels),
                   static_cast<std::uint64_t>(traced.height),
                   static_cast<std::uint64_t>(traced.width)});
      }
    }
    stage.Value("encoder/weight_bytes", encoder->weight_bytes());
    stage.Value("encoder/peak_live_bytes", telemetry.peak_live_bytes);
  }
  for (auto& keyframe : keyframes) {
    h3::VideoVaeTelemetry telemetry;
    h3dump::Check(h3::EncodeKeyframeLatent(inventory, keyframe.prepared,
                                           nullptr, &telemetry, &error),
                  "EncodeKeyframeLatent", error);
    stage.F32(keyframe.which + "/latent", keyframe.prepared.latent,
              {h3::kH3VideoVaeLatentChannels, h / 16, w / 16});
  }
  stage.Finish();
  return 0;
}
