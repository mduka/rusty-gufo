// Host-side (CPU only) reference values of the C++ MiniMax H3 port for the
// Rust host tests (docs/development/TESTING.md, "Local fixtures"); no device,
// no weights: it reads the tokenizer, FL2VA/video_vae/config.json and, through
// ModelInventory::Inspect, the safetensors headers. One stage, host/, through
// h3_dump.hpp (raw little-endian tensors + index.json):
//   tokenizer/<i>/   prompt (u8 UTF-8), ids (u32), decoded (u8), encode error;
//                    a corpus with NFC/NFD, CJK, emoji, scripts and the
//                    4,096/4,097-token edge; added-token ids
//   presentation/<case>/  BuildKeyframePresentation ids, tags, image rows,
//                    rope positions (i32 [rows][3])
//   preset/<name>/   parameters, parameters.json text, geometry, schedules,
//                    time rows, Euler and reuse plans, text-only layouts for
//                    6/60/1,000 text rows (positions f64, segments u64
//                    [begin, end, kind], SHA-256), every step's modulation row
//                    map, the VisualVAE plan and frame recipes, initial noise
//                    for seeds 0, 42 and 2^63
//   keyframe_parameters/<preset>/<w>x<h>  ResolveKeyframeParameters
//   keyframe/<case>/ presentation, anchor times, keyframe layout, conditioned
//                    time rows and row maps (with tags), conditioned noise,
//                    MixKeyframeNoise and the patchified condition rows
//   rng/<seed>/      NormalRng NextU32 x 1,024, NextNormal x 1,025, Fill
//   misc             frame alignment, durations, canvases, patchify/pack
//                    round trips, encoder tile axes/plans and stitching,
//                    VisualVAE stitching, gate scores and gate-ranked
//                    selection, latent normalization, telemetry JSON,
//                    diagnostic PPM frames and the latent manifest
//   image/<case>/    decoded keyframes, PrepareKeyframe (stretch/cover) and
//                    BuildKeyframeVision rows for the repository PNG and
//                    synthetic images; keyframe-1664x928.png, a synthetic
//                    PNG (also written as a plain .png) for the keyframe runs
//
// Build with ./build.sh UPSTREAM cpp_host_dump, then:
//   ./cpp_host_dump MODEL_ROOT [--png KEYFRAME_PNG]
// MODEL_ROOT is the MiniMax-H3 snapshot (FL2VA/...); KEYFRAME_PNG defaults to
// UPSTREAM's tests/fixtures/minimax_h3/video-vae-encoder-keyframe-512.png
// (build.sh compiles UPSTREAM's path in).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "h3_dump.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace {

namespace h3 = gufo::minimax_h3;
using h3dump::Stage;
using Shape = std::vector<std::uint64_t>;

std::uint64_t U(auto value) {
  return static_cast<std::uint64_t>(value);
}

constexpr std::string_view kDevPrompt = "A red fox walking through snow";
constexpr std::uint64_t kSeeds[] = {0, 42, 1ULL << 63U};
constexpr const char* kPresets[] = {"exact", "exact-1344x768", "fast",
                                    "aggressive", "dev"};

std::string Sha256(std::string_view text) {
  return gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

std::vector<std::string> TokenizerCorpus() {
  std::vector<std::string> corpus = {
      "",
      std::string(kDevPrompt),
      "A cinematic aerial shot of a lighthouse on a rocky coast at dusk, waves "
      "crashing against the cliffs, seagulls circling, warm golden light "
      "fading into deep blue, the sound of wind and surf.",
      "  leading and trailing spaces  ",
      "tabs\tand\nnewlines\r\nand\n\n\nblank lines",
      "Numbers 1234567890 3.14159 1,000,000 2026-12-06 07:45",
      "don't I'm we're they've she'll he'd it's DON'T I'M",
      "caf\xC3\xA9 (NFC) vs cafe\xCC\x81 (NFD); \xE2\x84\xAB \xC3\x85 "
      "\xEF\xAC\x81 \xE2\x91\xA0",
      "\xE4\xB8\x80\xE5\x8F\xAA\xE7\xBA\xA2\xE7\x8B\x90\xE7\x8B\xB8\xE5\x9C"
      "\xA8\xE9\x9B\xAA\xE5\x9C\xB0\xE9\x87\x8C\xE8\xA1\x8C\xE8\xB5\xB0\xE3"
      "\x80\x82",
      "\xE9\x9B\xAA\xE3\x81\xAE\xE4\xB8\xAD\xE3\x82\x92\xE6\xAD\xA9\xE3\x81"
      "\x8F\xE8\xB5\xA4\xE3\x81\x84\xE3\x82\xAD\xE3\x83\x84\xE3\x83\x8D "
      "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4",
      "emoji \xF0\x9F\xA6\x8A\xF0\x9F\x8C\xA8\xEF\xB8\x8F "
      "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91"
      "\xA7 \xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD \xF0\x9F\x87\xA9\xF0\x9F\x87"
      "\xAA",
      "\xD8\xAB\xD8\xB9\xD9\x84\xD8\xA8 \xD8\xA3\xD8\xAD\xD9\x85\xD8\xB1 "
      "\xE0\xA4\xB2\xE0\xA5\x8B\xE0\xA4\xAE\xE0\xA4\xA1\xE0\xA4\xBC\xE0\xA5"
      "\x80 \xE0\xB8\xAA\xE0\xB8\xB8\xE0\xB8\x99\xE0\xB8\xB1\xE0\xB8\x82 "
      "\xD0\xBB\xD0\xB8\xD1\x81\xD0\xB0 \xCE\xB1\xCE\xBB\xCF\x8E\xCF\x80"
      "\xCE\xB7\xCE\xBE",
      "<|vision_start|><|image_pad|><|vision_end|> <|endoftext|> "
      "<|im_start|>user",
      "Mixed\xC2\xA0nbsp\xE2\x80\x8Bzero-width\xE2\x80\x83"
      "em-space",
      "Punctuation!!! ??? ... --- ''' \"\"\" ((( ))) [[[ ]]] {{{ }}}",
      "camelCase snake_case kebab-case SCREAMING_CASE "
      "https://example.com/a?b=c",
      "\xF0\x9D\x90\x80\xF0\x9D\x90\x81 \xE2\x84\x9D\xE2\x84\x95 "
      "\xEA\xA6\x84\xEA\xA6\xA4 \xE1\x8E\xA0\xE1\x8F\xB4",
  };
  std::string edge = "fox";
  for (int index = 1; index < 4096; ++index) {
    edge += " fox";
  }
  corpus.push_back(edge);
  corpus.push_back(edge + " fox");
  return corpus;
}

void DumpTokenizer(Stage& stage, const h3::Tokenizer& tokenizer) {
  const auto corpus = TokenizerCorpus();
  stage.Value("tokenizer/count", corpus.size());
  for (std::size_t index = 0; index < corpus.size(); ++index) {
    const std::string prefix = "tokenizer/" + std::to_string(index) + "/";
    stage.Text(prefix + "prompt", corpus[index]);
    std::vector<std::uint32_t> ids;
    std::string error;
    const bool ok = tokenizer.EncodePrompt(corpus[index], &ids, &error);
    stage.Value(prefix + "error", ok ? std::string() : error);
    if (!ok) {
      continue;
    }
    stage.U32(prefix + "ids", ids, {ids.size()});
    std::string decoded;
    error.clear();
    if (tokenizer.Decode(ids, &decoded, &error)) {
      stage.Text(prefix + "decoded", decoded);
    } else {
      stage.Value(prefix + "decode_error", error);
    }
  }
  for (const char* added :
       {"<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|endoftext|>",
        "<|im_start|>", "<|im_end|>"}) {
    std::uint32_t id = 0;
    stage.Raw(std::string("tokenizer/added/") + added,
              tokenizer.AddedTokenId(added, &id) ? std::to_string(id) : "null");
  }
  stage.Value("tokenizer/vocabulary_size", tokenizer.vocabulary_size());
}

void DumpPresentation(Stage& stage, const std::string& prefix,
                      const h3::KeyframePresentation& presentation) {
  stage.U32(prefix + "ids", presentation.ids, {presentation.ids.size()});
  stage.U8(prefix + "tags", presentation.tags, {presentation.tags.size()});
  stage.U32(prefix + "image_rows", presentation.image_rows,
            {presentation.image_rows.size()});
  stage.I32(prefix + "rope_positions", presentation.rope_positions,
            {presentation.rope_positions.size() / 3, 3});
}

void DumpPresentations(Stage& stage, const h3::Tokenizer& tokenizer) {
  const std::vector<std::pair<std::string, std::vector<std::pair<int, int>>>>
      cases = {{"one-16x16", {{16, 16}}},
               {"one-32x32", {{32, 32}}},
               {"two-32x32", {{32, 32}, {32, 32}}},
               {"two-24x42", {{24, 42}, {24, 42}}},
               {"one-48x86", {{48, 86}}}};
  for (const auto& [name, grids] : cases) {
    for (const auto& [prompt_name, prompt] :
         {std::pair<std::string, std::string_view>{"dev", kDevPrompt},
          {"empty", ""}}) {
      const std::string prefix =
          "presentation/" + name + "-" + prompt_name + "/";
      h3::KeyframePresentation presentation;
      std::string error;
      if (!h3::BuildKeyframePresentation(tokenizer, prompt, grids,
                                         &presentation, &error)) {
        stage.Value(prefix + "error", error);
        continue;
      }
      DumpPresentation(stage, prefix, presentation);
    }
  }
}

void DumpSchedule(Stage& stage, const std::string& prefix, int evaluations,
                  int reuse) {
  std::string error;
  const auto schedule = h3::BuildServingSchedule(evaluations, &error);
  h3dump::Check(schedule.has_value(), "schedule", error);
  stage.F32(prefix + "sigma_video", schedule->video, {schedule->video.size()});
  stage.F32(prefix + "sigma_audio", schedule->audio, {schedule->audio.size()});
  for (const bool conditioned : {false, true}) {
    const auto rows =
        conditioned ? h3::BuildConditionedTimeRowSchedule(*schedule, &error)
                    : h3::BuildTimeRowSchedule(*schedule, &error);
    h3dump::Check(rows.has_value(), "time rows", error);
    const std::string p =
        prefix + (conditioned ? "conditioned_" : "") + "time_";
    stage.U32(p + "video_rows", rows->video_rows, {rows->video_rows.size()});
    stage.U32(p + "audio_rows", rows->audio_rows, {rows->audio_rows.size()});
    stage.U32(p + "condition_rows", rows->condition_rows,
              {rows->condition_rows.size()});
    stage.Value(p + "rows", rows->time_rows);
  }
  const auto plan = h3::BuildEulerPlan(*schedule, reuse, &error);
  h3dump::Check(plan.has_value(), "euler plan", error);
  std::vector<std::int32_t> steps;
  std::vector<float> factors;
  for (const auto& step : *plan) {
    steps.insert(steps.end(), {step.evaluate ? 1 : 0, step.last_evaluated,
                               step.previous_evaluated});
    factors.insert(
        factors.end(),
        {step.video_sigma_from_timestep, step.audio_sigma_from_timestep,
         step.video_ratio, step.audio_ratio, step.video_extrapolation,
         step.audio_extrapolation});
  }
  stage.I32(prefix + "euler_steps", steps, {plan->size(), 3});
  stage.F32(prefix + "euler_factors", factors, {plan->size(), 6});
  const auto reuse_selection =
      h3::BuildReuseSelection(evaluations, reuse, &error);
  h3dump::Check(reuse_selection.has_value(), "reuse selection", error);
  stage.U8(prefix + "reuse_selection", *reuse_selection,
           {reuse_selection->size()});
}

void DumpLayout(Stage& stage, const std::string& prefix,
                const h3::PackedLayout& layout) {
  std::vector<double> positions;
  positions.reserve(layout.rows() * 3);
  for (const auto& position : layout.positions) {
    positions.insert(positions.end(),
                     {position.temporal, position.height, position.width});
  }
  std::vector<std::uint64_t> segments;
  for (const auto& segment : layout.segments) {
    segments.insert(segments.end(),
                    {U(segment.begin), U(segment.end), U(segment.kind)});
  }
  stage.F64(prefix + "positions", positions, {layout.rows(), 3});
  stage.U64(prefix + "segments", segments, {layout.segments.size(), 3});
  stage.Value(prefix + "text_rows", layout.text_rows);
  stage.Value(prefix + "audio_target_rows", layout.audio_target_rows);
  stage.Value(prefix + "video_target_rows", layout.video_target_rows);
  stage.Value(prefix + "video_condition_rows", layout.video_condition_rows);
  stage.Value(prefix + "sha256", h3::PackedLayoutSha256(layout));
}

void DumpRowMaps(Stage& stage, const std::string& prefix,
                 const h3::TimeRowSchedule& rows, int steps,
                 const h3::PackedLayout& layout,
                 std::span<const std::uint8_t> tags) {
  std::vector<std::uint32_t> maps;
  std::string hashes = "[";
  for (int step = 0; step < steps; ++step) {
    std::string error;
    const auto map =
        h3::BuildModulationRowMap(rows, step, layout, tags, &error);
    h3dump::Check(map.has_value(), "row map", error);
    maps.insert(maps.end(), map->begin(), map->end());
    hashes += (step == 0 ? "" : ", ") +
              h3dump::JsonString(h3::ModulationRowMapSha256(*map));
  }
  stage.U32(prefix + "row_maps", maps, {U(steps), layout.rows()});
  stage.Raw(prefix + "row_map_sha256", hashes + "]");
}

void DumpNoise(Stage& stage, const std::string& prefix,
               const h3::InitialNoise& noise) {
  stage.F32(prefix + "video", noise.video, {noise.video.size()});
  stage.F32(prefix + "audio", noise.audio, {noise.audio.size()});
  for (std::size_t index = 0; index < noise.conditions.size(); ++index) {
    stage.F32(prefix + "condition_" + std::to_string(index),
              noise.conditions[index], {noise.conditions[index].size()});
  }
}

std::size_t VideoElements(const h3::GenerationGeometry& geometry) {
  return h3::kH3VideoLatentChannels *
         static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
         static_cast<std::size_t>(geometry.latent_height) *
         static_cast<std::size_t>(geometry.latent_width);
}

void DumpVaePlan(Stage& stage, const std::string& prefix,
                 const h3::GenerationGeometry& geometry) {
  std::string error;
  const auto plan = h3::ResolveVideoVaePlan(geometry, &error);
  if (!plan.has_value()) {
    stage.Value(prefix + "error", error);
    return;
  }
  stage.Value(prefix + "output_frames", plan->output_frames);
  stage.Value(prefix + "chunks", plan->chunks);
  stage.Value(prefix + "tile_pixels", plan->tile_pixels);
  stage.Value(prefix + "tile_latent_height", plan->tile_latent_height);
  stage.Value(prefix + "tile_latent_width", plan->tile_latent_width);
  stage.Value(prefix + "patches", plan->patches);
  stage.Value(prefix + "sequence", plan->sequence);
  for (const auto& [axis_name, axis] :
       {std::pair<std::string, const h3::VideoVaeTileAxis*>{"y", &plan->y_axis},
        {"x", &plan->x_axis}}) {
    stage.Value(prefix + axis_name + "_length", axis->length);
    stage.I32(prefix + axis_name + "_starts", axis->starts,
              {axis->starts.size()});
    stage.I32(prefix + axis_name + "_overlaps", axis->overlaps,
              {axis->overlaps.size()});
  }
  std::vector<std::int32_t> sources;
  std::vector<float> weights;
  for (int frame = 0; frame < plan->output_frames; ++frame) {
    const auto recipe = h3::ResolveVideoVaeFrameRecipe(*plan, frame, &error);
    h3dump::Check(recipe.has_value(), "frame recipe", error);
    sources.push_back(recipe->source_count);
    for (const auto& source : recipe->sources) {
      sources.insert(sources.end(), {source.chunk, source.local_frame});
      weights.push_back(source.weight);
    }
  }
  stage.I32(prefix + "frame_sources", sources, {U(plan->output_frames), 5});
  stage.F32(prefix + "frame_weights", weights, {U(plan->output_frames), 2});
}

void DumpPresets(Stage& stage) {
  const std::string prompt_sha = Sha256(kDevPrompt);
  for (const char* name : kPresets) {
    std::string error;
    const auto parameters = h3::ResolveGenerationPreset(name, &error);
    h3dump::Check(parameters.has_value(), name, error);
    const std::string prefix = "preset/" + parameters->preset + "/";
    stage.Value("preset/alias/" + std::string(name), parameters->preset);
    stage.I32(prefix + "parameters",
              std::vector<std::int32_t>{
                  parameters->internal_width, parameters->internal_height,
                  parameters->output_width, parameters->output_height,
                  parameters->frames, parameters->evaluations,
                  parameters->active_blocks, parameters->reuse_interval,
                  parameters->row_parallel_attention ? 1 : 0,
                  parameters->decode_audio ? 1 : 0, parameters->mux ? 1 : 0},
              {11});
    stage.I32(prefix + "selected_frames", parameters->selected_frames,
              {parameters->selected_frames.size()});
    stage.Value(prefix + "valid",
                h3::ValidateGenerationParameters(*parameters, &error));
    stage.Text(prefix + "parameters_json",
               h3::GenerationParametersJson(*parameters, 42, prompt_sha));
    const auto geometry = h3::ResolveGenerationGeometry(
        parameters->internal_width, parameters->internal_height,
        parameters->frames, &error);
    h3dump::Check(geometry.has_value(), "geometry", error);
    stage.I32(prefix + "geometry",
              std::vector<std::int32_t>{
                  geometry->width, geometry->height, geometry->latent_width,
                  geometry->latent_height, geometry->temporal.frames,
                  geometry->temporal.video_latent_frames,
                  geometry->temporal.audio_latent_frames},
              {7});
    DumpSchedule(stage, prefix, parameters->evaluations,
                 parameters->reuse_interval);
    const auto schedule =
        h3::BuildServingSchedule(parameters->evaluations, &error);
    const auto time_rows = h3::BuildTimeRowSchedule(*schedule, &error);
    for (const std::size_t text_rows : {6, 60, 1000}) {
      const std::string layout_prefix =
          prefix + "layout_" + std::to_string(text_rows) + "/";
      const auto layout = h3::BuildTextOnlyLayout(text_rows, *geometry, &error);
      h3dump::Check(layout.has_value(), "layout", error);
      DumpLayout(stage, layout_prefix, *layout);
      DumpRowMaps(stage, layout_prefix, *time_rows, parameters->evaluations,
                  *layout, {});
    }
    DumpVaePlan(stage, prefix + "vae/", *geometry);
    for (const std::uint64_t seed : kSeeds) {
      const auto noise = h3::BuildInitialNoise(
          seed, VideoElements(*geometry), h3::kH3AudioLatentChannels,
          geometry->temporal.audio_latent_frames, &error);
      h3dump::Check(noise.has_value(), "noise", error);
      DumpNoise(stage, prefix + "noise_" + std::to_string(seed) + "/", *noise);
    }
  }
  for (const char* name : {"exact-512", "fullres", "fast-384", "aggressive-320",
                           "development-256", "nope", ""}) {
    std::string error;
    const auto parameters = h3::ResolveGenerationPreset(name, &error);
    stage.Value("preset/alias/" + std::string(name),
                parameters ? parameters->preset : "error: " + error);
  }
}

void DumpKeyframeParameters(Stage& stage) {
  const std::vector<std::pair<int, int>> sizes = {
      {512, 512},  {1664, 928}, {928, 1664},  {1024, 256}, {256, 1024},
      {1000, 999}, {300, 1300}, {1920, 1080}, {1, 1},      {4000, 1001}};
  for (const char* name : kPresets) {
    const auto preset = h3::ResolveGenerationPreset(name);
    for (const auto& [width, height] : sizes) {
      const std::string key = "keyframe_parameters/" + preset->preset + "/" +
                              std::to_string(width) + "x" +
                              std::to_string(height);
      std::string error;
      const auto resolved =
          h3::ResolveKeyframeParameters(*preset, width, height, &error);
      if (!resolved.has_value()) {
        stage.Value(key, "error: " + error);
        continue;
      }
      const bool valid = h3::ValidateGenerationParameters(*resolved, &error);
      stage.Raw(key, "[" + std::to_string(resolved->internal_width) + ", " +
                         std::to_string(resolved->internal_height) + ", " +
                         std::to_string(resolved->output_width) + ", " +
                         std::to_string(resolved->output_height) + ", " +
                         (valid ? "true" : "false") + "]");
    }
  }
}

struct KeyframeCase {
  std::string name;
  const char* preset;
  int anchor_width;
  int anchor_height;
  bool first;
  bool last;
};

void DumpKeyframeCases(Stage& stage, const h3::Tokenizer& tokenizer) {
  const std::vector<KeyframeCase> cases = {
      {"dev-first-512", "dev", 512, 512, true, false},
      {"dev-first-512-last", "dev", 512, 512, true, true},
      {"exact-first-1664x928-last", "exact", 1664, 928, true, true},
      {"exact-last-928x1664", "exact", 928, 1664, false, true},
      {"exact-1344x768-first-1664x928-last", "exact-1344x768", 1664, 928, true,
       true},
  };
  for (const auto& keyframe : cases) {
    const std::string prefix = "keyframe/" + keyframe.name + "/";
    std::string error;
    const auto preset = h3::ResolveGenerationPreset(keyframe.preset);
    const auto parameters = h3::ResolveKeyframeParameters(
        *preset, keyframe.anchor_width, keyframe.anchor_height, &error);
    h3dump::Check(parameters.has_value(), keyframe.name, error);
    const auto geometry = h3::ResolveGenerationGeometry(
        parameters->internal_width, parameters->internal_height,
        parameters->frames, &error);
    h3dump::Check(geometry.has_value(), keyframe.name, error);
    const int count = (keyframe.first ? 1 : 0) + (keyframe.last ? 1 : 0);
    const std::vector<std::pair<int, int>> grids(
        static_cast<std::size_t>(count),
        {parameters->internal_height / 16, parameters->internal_width / 16});
    h3::KeyframePresentation presentation;
    h3dump::Check(h3::BuildKeyframePresentation(tokenizer, kDevPrompt, grids,
                                                &presentation, &error),
                  keyframe.name, error);
    DumpPresentation(stage, prefix + "presentation/", presentation);
    const std::size_t text_rows = presentation.ids.size();
    const auto anchors = h3::KeyframeAnchorTimes(
        text_rows, geometry->temporal.video_latent_frames, keyframe.first,
        keyframe.last, &error);
    h3dump::Check(anchors.has_value(), keyframe.name, error);
    stage.F64(prefix + "anchor_temporal", *anchors, {anchors->size()});
    const auto layout =
        h3::BuildKeyframeLayout(text_rows, *geometry, *anchors, &error);
    h3dump::Check(layout.has_value(), keyframe.name, error);
    DumpLayout(stage, prefix + "layout/", *layout);
    const auto schedule =
        h3::BuildServingSchedule(parameters->evaluations, &error);
    const auto time_rows =
        h3::BuildConditionedTimeRowSchedule(*schedule, &error);
    h3dump::Check(time_rows.has_value(), keyframe.name, error);
    DumpRowMaps(stage, prefix + "layout/", *time_rows, parameters->evaluations,
                *layout, presentation.tags);
    const std::size_t latent_elements =
        h3::kH3VideoVaeLatentChannels *
        static_cast<std::size_t>(geometry->latent_height) *
        static_cast<std::size_t>(geometry->latent_width);
    const auto noise = h3::BuildInitialNoise(
        42,
        std::vector<std::size_t>(static_cast<std::size_t>(count),
                                 latent_elements),
        VideoElements(*geometry), h3::kH3AudioLatentChannels,
        geometry->temporal.audio_latent_frames, &error);
    h3dump::Check(noise.has_value(), keyframe.name, error);
    DumpNoise(stage, prefix + "noise_42/", *noise);
    std::vector<float> condition_rows;
    const std::size_t rows_per_keyframe =
        static_cast<std::size_t>(geometry->latent_height / 2) *
        static_cast<std::size_t>(geometry->latent_width / 2);
    for (int index = 0; index < count; ++index) {
      h3::PreparedKeyframe prepared;
      prepared.width = parameters->internal_width;
      prepared.height = parameters->internal_height;
      prepared.latent.resize(latent_elements);
      for (std::size_t element = 0; element < latent_elements; ++element) {
        prepared.latent[element] =
            std::sin(static_cast<float>(element) * 0.0137F +
                     static_cast<float>(index)) *
            1.25F;
      }
      std::vector<float> mixed;
      h3dump::Check(
          h3::MixKeyframeNoise(
              prepared, noise->conditions[static_cast<std::size_t>(index)],
              &mixed, &error),
          keyframe.name, error);
      const std::string mix = prefix + "mix_" + std::to_string(index) + "/";
      stage.F32(mix + "latent", prepared.latent, {latent_elements});
      stage.F32(mix + "mixed", mixed, {latent_elements});
      const std::size_t offset = condition_rows.size();
      condition_rows.resize(offset +
                            rows_per_keyframe * h3::kH3VideoPatchWidth);
      h3dump::Check(
          h3::PatchifyVideo(mixed, h3::kH3VideoLatentChannels, 1,
                            geometry->latent_height, geometry->latent_width,
                            std::span<float>(condition_rows).subspan(offset),
                            &error),
          keyframe.name, error);
    }
    stage.F32(prefix + "condition_rows", condition_rows,
              {condition_rows.size() / h3::kH3VideoPatchWidth,
               h3::kH3VideoPatchWidth});
  }
}

void DumpRng(Stage& stage) {
  for (const std::uint64_t seed : kSeeds) {
    const std::string prefix = "rng/" + std::to_string(seed) + "/";
    h3::NormalRng bits(seed);
    std::vector<std::uint32_t> words(1024);
    for (auto& word : words) {
      word = bits.NextU32();
    }
    stage.U32(prefix + "next_u32", words, {words.size()});
    h3::NormalRng normals(seed);
    std::vector<float> values(1025);
    for (auto& value : values) {
      value = normals.NextNormal();
    }
    stage.F32(prefix + "next_normal", values, {values.size()});
    h3::NormalRng filled(seed);
    std::vector<float> fill(4097);
    filled.Fill(fill);
    stage.F32(prefix + "fill", fill, {fill.size()});
  }
}

void DumpMisc(Stage& stage, const h3::ModelInventory* inventory) {
  std::string error;
  std::vector<std::int32_t> aligned;
  for (int frames = -1; frames <= 400; ++frames) {
    aligned.insert(aligned.end(), {frames, h3::AlignFrameCount(frames),
                                   h3::VideoLatentFrameCount(frames)});
  }
  stage.I32("misc/frame_alignment", aligned, {aligned.size() / 3, 3});
  for (const char* seconds :
       {"1", "5", "5.0", "6", "10", "14.375", "14.4", "15", "4.99", "0", "-5",
        "abc", "", "nan", "1e1", " 5", "5 "}) {
    std::string message;
    const auto frames = h3::ResolveDurationFrames(seconds, &message);
    stage.Value("misc/duration/" + std::string(seconds),
                frames ? std::to_string(*frames) : "error: " + message);
  }
  const std::vector<std::pair<double, double>> aspects = {
      {1, 1},       {16, 9},    {9, 16},   {4, 3},      {3, 4},
      {21, 9},      {4, 1},     {1, 4},    {4.01, 1},   {1664, 928},
      {1920, 1080}, {1, 3.999}, {2.39, 1}, {1000, 999}, {1, 0}};
  for (const auto& [width, height] : aspects) {
    for (const auto& [short_edge, budget] :
         {std::pair<int, std::int64_t>{h3::kH3CanvasShortEdge,
                                       h3::kH3CanvasPixelBudget},
          {512, 512LL * 512LL},
          {256, 256LL * 256LL}}) {
      std::string message;
      const auto canvas =
          h3::ResolveCanvasSize(width, height, short_edge, budget, &message);
      stage.Value("misc/canvas/" + h3dump::JsonNumber(width) + ":" +
                      h3dump::JsonNumber(height) + "@" +
                      std::to_string(short_edge),
                  canvas ? std::to_string(canvas->width) + "x" +
                               std::to_string(canvas->height)
                         : "error: " + message);
    }
  }
  for (const auto& [width, height, frames] :
       {std::tuple{256, 256, 22}, std::tuple{32, 32, 5},
        std::tuple{1344, 768, 345}, std::tuple{100, 100, 22},
        std::tuple{512, 512, 23}, std::tuple{1856, 576, 124}}) {
    const auto geometry =
        h3::ResolveGenerationGeometry(width, height, frames, &error);
    stage.Value(
        "misc/geometry/" + std::to_string(width) + "x" +
            std::to_string(height) + "x" + std::to_string(frames),
        geometry
            ? std::to_string(geometry->latent_width) + "," +
                  std::to_string(geometry->latent_height) + "," +
                  std::to_string(geometry->temporal.frames) + "," +
                  std::to_string(geometry->temporal.video_latent_frames) + "," +
                  std::to_string(geometry->temporal.audio_latent_frames)
            : "error: " + error);
  }
  // Patchify and audio pack round trips on the dev geometry.
  const auto geometry = h3::ResolveGenerationGeometry(256, 256, 22, &error);
  std::vector<float> latent(VideoElements(*geometry));
  for (std::size_t index = 0; index < latent.size(); ++index) {
    latent[index] = std::sin(static_cast<float>(index) * 0.01F);
  }
  std::vector<float> rows(latent.size());
  std::vector<float> back(latent.size());
  h3dump::Check(h3::PatchifyVideo(latent, h3::kH3VideoLatentChannels,
                                  geometry->temporal.video_latent_frames,
                                  geometry->latent_height,
                                  geometry->latent_width, rows, &error) &&
                    h3::UnpatchifyVideo(rows, h3::kH3VideoLatentChannels,
                                        geometry->temporal.video_latent_frames,
                                        geometry->latent_height,
                                        geometry->latent_width, back, &error),
                "patchify", error);
  stage.F32("misc/patchify/latent", latent, {latent.size()});
  stage.F32("misc/patchify/rows", rows,
            {rows.size() / h3::kH3VideoPatchWidth, h3::kH3VideoPatchWidth});
  stage.Value("misc/patchify/round_trip", back == latent);
  const int audio_time = geometry->temporal.audio_latent_frames;
  std::vector<float> audio(h3::kH3AudioLatentChannels * 2 *
                           static_cast<std::size_t>(audio_time));
  for (std::size_t index = 0; index < audio.size(); ++index) {
    audio[index] = std::cos(static_cast<float>(index) * 0.023F);
  }
  std::vector<float> audio_rows(audio.size());
  std::vector<float> audio_back(audio.size());
  h3dump::Check(h3::PackAudio(audio, h3::kH3AudioLatentChannels, audio_time,
                              audio_rows, &error) &&
                    h3::UnpackAudio(audio_rows, h3::kH3AudioLatentChannels,
                                    audio_time, audio_back, &error),
                "audio pack", error);
  stage.F32("misc/pack_audio/latent", audio, {audio.size()});
  stage.F32("misc/pack_audio/rows", audio_rows, {audio_rows.size()});
  stage.Value("misc/pack_audio/round_trip", audio_back == audio);
  for (int evaluations : {2, 3, 4, 19, 49, 1000, 1, 1001}) {
    for (int reuse : {1, 2, 3, 32, 33}) {
      const auto schedule = h3::BuildServingSchedule(evaluations, &error);
      const std::string key = "misc/euler/" + std::to_string(evaluations) +
                              "-" + std::to_string(reuse);
      if (!schedule.has_value()) {
        stage.Value(key, "error: " + error);
        continue;
      }
      const auto plan = h3::BuildEulerPlan(*schedule, reuse, &error);
      if (!plan.has_value()) {
        stage.Value(key, "error: " + error);
        continue;
      }
      if (evaluations <= 49 && reuse <= 3) {
        DumpSchedule(stage, key + "/", evaluations, reuse);
      } else {
        stage.Value(key, std::to_string(plan->size()) + " steps");
      }
    }
  }
  std::vector<float> ratios;
  for (const auto& [current, last, previous, have] :
       {std::tuple{0.5F, 0.6F, 0.7F, true}, std::tuple{0.5F, 0.6F, 0.7F, false},
        std::tuple{0.1F, 0.1F, 0.2F, true}, std::tuple{0.0F, 0.3F, 0.3F, true},
        std::tuple{0.9F, 0.95F, 1.0F, true}}) {
    ratios.insert(ratios.end(), {current, last, previous, have ? 1.0F : 0.0F,
                                 h3::VelocityExtrapolationRatio(
                                     current, last, previous, have)});
  }
  stage.F32("misc/extrapolation_ratio", ratios, {ratios.size() / 5, 5});

  // VisualVAE encoder tiles.
  std::vector<std::int32_t> axes;
  for (int extent = 32; extent <= 2048; extent += 32) {
    const auto axis = h3::ResolveVideoVaeEncoderTileAxis(extent, &error);
    h3dump::Check(axis.has_value(), "encoder axis", error);
    stage.I32("misc/encoder_axis/" + std::to_string(extent) + "/starts",
              axis->starts, {axis->starts.size()});
    stage.I32("misc/encoder_axis/" + std::to_string(extent) + "/overlaps",
              axis->overlaps, {axis->overlaps.size()});
    axes.insert(axes.end(), {extent, axis->extent, axis->length,
                             static_cast<std::int32_t>(axis->starts.size())});
  }
  stage.I32("misc/encoder_axis/summary", axes, {axes.size() / 4, 4});
  for (const auto& [height, width] :
       {std::pair{256, 256}, std::pair{512, 512}, std::pair{384, 672},
        std::pair{768, 1376}, std::pair{1376, 768}, std::pair{768, 1344}}) {
    const std::string prefix = "misc/encoder_plan/" + std::to_string(height) +
                               "x" + std::to_string(width) + "/";
    const auto plan = h3::ResolveVideoVaeEncoderTilePlan(height, width, &error);
    h3dump::Check(plan.has_value(), "encoder plan", error);
    stage.I32(prefix + "plan",
              std::vector<std::int32_t>{
                  plan->height, plan->width, plan->tile_pixels,
                  plan->tile_latent_height, plan->tile_latent_width,
                  plan->latent_height, plan->latent_width, plan->tiles,
                  plan->vertical.length, plan->horizontal.length},
              {10});
    std::vector<std::vector<float>> tiles(
        static_cast<std::size_t>(plan->tiles));
    const std::size_t tile_elements =
        static_cast<std::size_t>(h3::kH3VaeEncoderMomentChannels) *
        static_cast<std::size_t>(plan->tile_latent_height) *
        static_cast<std::size_t>(plan->tile_latent_width);
    for (std::size_t tile = 0; tile < tiles.size(); ++tile) {
      tiles[tile].resize(tile_elements);
      for (std::size_t index = 0; index < tile_elements; ++index) {
        tiles[tile][index] = std::sin(static_cast<float>(index) * 0.007F +
                                      static_cast<float>(tile) * 0.5F);
      }
    }
    std::vector<float> moments;
    h3dump::Check(
        h3::StitchVideoVaeEncoderTiles(*plan, tiles, &moments, &error),
        "encoder stitch", error);
    stage.F32(prefix + "stitched", moments,
              {U(h3::kH3VaeEncoderMomentChannels), U(plan->latent_height),
               U(plan->latent_width)});
  }
  // VisualVAE decoder stitching over the exact-1344x768 tile grid.
  {
    const auto big = h3::ResolveGenerationGeometry(1344, 768, 22, &error);
    const auto plan = h3::ResolveVideoVaePlan(*big, &error);
    h3dump::Check(plan.has_value(), "vae plan", error);
    const std::size_t frames = 3;
    const std::size_t tiles =
        plan->y_axis.starts.size() * plan->x_axis.starts.size();
    std::vector<std::vector<float>> tile_values(tiles);
    for (std::size_t tile = 0; tile < tiles; ++tile) {
      tile_values[tile].resize(frames * 3U *
                               static_cast<std::size_t>(plan->y_axis.length) *
                               static_cast<std::size_t>(plan->x_axis.length));
      for (std::size_t index = 0; index < tile_values[tile].size(); ++index) {
        tile_values[tile][index] = std::cos(
            static_cast<float>(index) * 0.0003F + static_cast<float>(tile));
      }
    }
    std::vector<float> stitched;
    const bool ok = h3::StitchVideoVaeTiles(plan->y_axis, plan->x_axis, frames,
                                            tile_values, &stitched, &error);
    stage.Value("misc/vae_stitch/ok", ok);
    stage.Value("misc/vae_stitch/error", ok ? std::string() : error);
    if (ok) {
      stage.F32("misc/vae_stitch/output", stitched, {stitched.size()});
    }
  }
  // Gate scores and gate-ranked block selection.
  {
    constexpr std::uint32_t kTimeRows = 3;
    std::vector<std::uint16_t> modulation(
        kTimeRows * 3 * h3::kDitModulationSlots * h3::kDitHiddenSize);
    for (std::size_t index = 0; index < modulation.size(); ++index) {
      modulation[index] =
          ToBf16(std::sin(static_cast<float>(index) * 0.00071F) * 0.3F);
    }
    const auto score = h3::DenoiserGateScore(modulation, kTimeRows, &error);
    h3dump::Check(score.has_value(), "gate score", error);
    stage.Bf16("misc/gate/modulation", modulation, {modulation.size()});
    stage.Value("misc/gate/score", *score);
    std::vector<double> scores(h3::kDitBlocks);
    for (std::size_t block = 0; block < scores.size(); ++block) {
      // Repeats force ties so the selection sort's tie order is recorded.
      scores[block] = static_cast<double>((block * 37U) % 11U) * 0.125 +
                      (block % 4U == 0 ? 0.0 : 1.0e-3 * double(block % 3U));
    }
    stage.F64("misc/gate/scores", scores, {scores.size()});
    for (int active = 2; active <= 51; ++active) {
      const auto selected =
          h3::SelectGateRankedDenoiserBlocks(scores, active, &error);
      const std::string key = "misc/gate/selected_" + std::to_string(active);
      if (!selected.has_value()) {
        stage.Value(key, "error: " + error);
        continue;
      }
      std::vector<std::uint64_t> blocks(selected->begin(), selected->end());
      stage.U64(key, blocks, {blocks.size()});
    }
  }
  // Latent normalization (FL2VA/video_vae/config.json).
  if (inventory != nullptr) {
    h3::KeyframeLatentNormalization mean{};
    h3::KeyframeLatentNormalization deviation{};
    h3dump::Check(
        h3::ReadKeyframeNormalization(*inventory, &mean, &deviation, &error),
        "normalization", error);
    stage.F32("misc/latent_mean", mean, {mean.size()});
    stage.F32("misc/latent_std", deviation, {deviation.size()});
    stage.Value("misc/inventory/tensors", inventory->tensors().size());
    stage.Value("misc/inventory/shards", inventory->shards().size());
  }
}

void DumpTelemetryJson(Stage& stage) {
  h3::GenerationTelemetry telemetry;
  telemetry.inventory_ms = 1.5;
  telemetry.tokenizer_ms = 2.25;
  telemetry.prompt_ms = 3000.125;
  telemetry.denoiser_ms = 45000.5;
  telemetry.video_vae_ms = 7000.75;
  telemetry.first_preview_ms = 56000.0;
  telemetry.audio_vae_ms = 800.5;
  telemetry.media_ms = 120.25;
  telemetry.total_ms = 60000.0;
  telemetry.prompt_tokens = 6;
  telemetry.internal_width = 256;
  telemetry.internal_height = 256;
  telemetry.output_width = 256;
  telemetry.output_height = 256;
  telemetry.inventory = {.json_bytes_read = 11,
                         .safetensors_header_bytes_read = 12,
                         .payload_bytes_read = 13,
                         .mapped_bytes = 14,
                         .device_bytes = 15};
  telemetry.prompt_encoder.layers = {{.layer = 0,
                                      .weight_bytes = 1000,
                                      .load_ms = 1.0,
                                      .prefetch_wait_ms = 0.5,
                                      .submit_ms = 0.25,
                                      .gpu_ms = 2.0,
                                      .dispatches = 17},
                                     {.layer = 1,
                                      .weight_bytes = 1001,
                                      .load_ms = 1.5,
                                      .prefetch_wait_ms = 0.0,
                                      .submit_ms = 0.125,
                                      .gpu_ms = 2.5,
                                      .dispatches = 17}};
  telemetry.prompt_encoder.embedding_weight_bytes = 21;
  telemetry.prompt_encoder.activation_bytes = 22;
  telemetry.prompt_encoder.peak_device_bytes = 23;
  telemetry.prompt_encoder.peak_registered_host_bytes = 24;
  telemetry.prompt_encoder.live_registered_host_bytes_after = 25;
  telemetry.prompt_encoder.total_dispatches = 34;
  telemetry.denoiser = {.setup_ms = 1.0,
                        .text_refiner_ms = 2.0,
                        .adaln_precompute_ms = 3.0,
                        .core_load_ms = 4.0,
                        .forward_ms = {5.0, 6.5, 7.25},
                        .sampler_ms = 8.0,
                        .core_weight_bytes = 31,
                        .persistent_bytes = 32,
                        .scratch_bytes = 33,
                        .peak_live_bytes = 34,
                        .cumulative_allocation_bytes = 35,
                        .core_gemm_plan_validations = 4,
                        .minor_page_faults = 36,
                        .major_page_faults = 37,
                        .swap_bytes = 0,
                        .dispatches = 38,
                        .scratch_address = 0x1000,
                        .row_parallel_attention = true,
                        .first_non_finite = ""};
  telemetry.video_vae = {.load_ms = 1.0,
                         .tile_ms = {2.0, 3.0},
                         .decode_ms = 5.0,
                         .weight_bytes = 41,
                         .persistent_bytes = 42,
                         .scratch_bytes = 43,
                         .peak_live_bytes = 44,
                         .cumulative_allocation_bytes = 45,
                         .minor_page_faults = 46,
                         .major_page_faults = 47,
                         .swap_bytes = 48,
                         .dispatches = 49,
                         .scratch_address = 0x2000,
                         .first_non_finite = "tile 1 \"x\""};
  telemetry.audio_vae = {.load_ms = 1.0,
                         .stage_ms = {0.5, 0.25},
                         .decode_ms = 2.0,
                         .weight_bytes = 51,
                         .persistent_bytes = 52,
                         .scratch_bytes = 53,
                         .peak_live_bytes = 54,
                         .cumulative_allocation_bytes = 55,
                         .minor_page_faults = 56,
                         .major_page_faults = 57,
                         .swap_bytes = 58,
                         .dispatches = 59,
                         .scratch_address = 0x3000,
                         .first_non_finite = ""};
  stage.Text("misc/telemetry_json", h3::GenerationTelemetryJson(telemetry));
  stage.Text("misc/telemetry_json_default",
             h3::GenerationTelemetryJson(h3::GenerationTelemetry{}));
  for (const char* name : kPresets) {
    auto parameters = h3::ResolveGenerationPreset(name);
    parameters->row_parallel_attention = false;
    stage.Text("misc/parameters_json_scalar/" + parameters->preset,
               h3::GenerationParametersJson(*parameters, 1ULL << 63U,
                                            "quote\"back\\slash"));
  }
}

void DumpDiagnostics(Stage& stage) {
  std::string error;
  h3::VideoFrames frames;
  frames.width = 5;
  frames.height = 3;
  frames.frame_indices = {0, 11, 21};
  frames.rgb.resize(3U * 5U * 3U * 3U);
  for (std::size_t index = 0; index < frames.rgb.size(); ++index) {
    // Covers clamping, NaN, exact halves and round-half-to-even.
    const float values[] = {
        -0.5F, 0.0F,  0.5F / 255.0F, 1.5F / 255.0F,   0.25F,        0.5F,
        1.0F,  1.25F, std::nanf(""), 127.5F / 255.0F, 2.5F / 255.0F};
    frames.rgb[index] = values[index % std::size(values)];
  }
  const auto frames_directory = stage.directory() / "diagnostic_frames";
  const auto latents_directory = stage.directory() / "diagnostic_latents";
  std::filesystem::remove_all(frames_directory);
  std::filesystem::remove_all(latents_directory);
  h3dump::Check(
      h3::WriteDiagnosticFrames(frames_directory, frames, nullptr, &error),
      "frames", error);
  stage.F32("misc/diagnostic/rgb", frames.rgb, {3, 3, 5, 3});
  std::vector<std::string> names;
  for (const auto& entry :
       std::filesystem::directory_iterator(frames_directory)) {
    names.push_back(entry.path().filename().string());
  }
  std::sort(names.begin(), names.end());
  for (const auto& name : names) {
    stage.Text("misc/diagnostic/frames/" + name,
               h3dump::ReadText(frames_directory / name));
  }
  const auto geometry = h3::ResolveGenerationGeometry(32, 32, 5, &error);
  std::vector<float> video(VideoElements(*geometry));
  std::vector<float> audio(
      h3::kH3AudioLatentChannels * h3::kH3AudioTracks *
      static_cast<std::size_t>(geometry->temporal.audio_latent_frames));
  for (std::size_t index = 0; index < video.size(); ++index) {
    video[index] = static_cast<float>(index) * 0.5F;
  }
  for (std::size_t index = 0; index < audio.size(); ++index) {
    audio[index] = -static_cast<float>(index) * 0.25F;
  }
  h3dump::Check(h3::WriteDiagnosticLatents(latents_directory, *geometry, video,
                                           audio, nullptr, &error),
                "latents", error);
  stage.Text("misc/diagnostic/latents_manifest",
             h3dump::ReadText(latents_directory / "manifest.json"));
  std::filesystem::remove_all(frames_directory);
  std::filesystem::remove_all(latents_directory);
}

gufo::core::Image Synthetic(int width, int height) {
  gufo::core::Image image;
  image.width = static_cast<std::uint32_t>(width);
  image.height = static_cast<std::uint32_t>(height);
  image.pixels.resize(static_cast<std::size_t>(width) * height * 3U);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t base = (static_cast<std::size_t>(y) * width + x) * 3U;
      image.pixels[base] = static_cast<std::uint8_t>((x * 255) / (width - 1));
      image.pixels[base + 1] =
          static_cast<std::uint8_t>((y * 255) / (height - 1));
      image.pixels[base + 2] =
          static_cast<std::uint8_t>(((x / 8 + y / 8) % 2) * 160 + (x ^ y) % 64);
    }
  }
  return image;
}

void DumpImages(Stage& stage, const std::filesystem::path& png) {
  std::string error;
  // The synthetic 1664x928 keyframe of the keyframe runs, as a PNG file.
  const auto synthetic = Synthetic(1664, 928);
  std::vector<std::uint8_t> rgba;
  rgba.reserve(synthetic.pixels.size() / 3U * 4U);
  for (std::size_t index = 0; index < synthetic.pixels.size(); index += 3) {
    rgba.insert(rgba.end(),
                {synthetic.pixels[index], synthetic.pixels[index + 1],
                 synthetic.pixels[index + 2], 255});
  }
  const auto encoded =
      gufo::core::EncodePngRgba(synthetic.width, synthetic.height, rgba);
  stage.U8("image/keyframe_1664x928_png", encoded, {encoded.size()});
  const auto png_copy = stage.directory() / "keyframe-1664x928.png";
  {
    std::ofstream out(png_copy, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(encoded.data()),
              static_cast<std::streamsize>(encoded.size()));
  }
  std::vector<std::pair<std::string, gufo::core::Image>> images;
  {
    gufo::core::Image decoded;
    h3dump::Check(h3::DecodeKeyframe(png, &decoded, &error), png.string(),
                  error);
    images.emplace_back("repo-512", std::move(decoded));
    gufo::core::Image reread;
    h3dump::Check(h3::DecodeKeyframe(png_copy, &reread, &error),
                  png_copy.string(), error);
    stage.Value("image/keyframe_1664x928_png_round_trip",
                reread.pixels == synthetic.pixels);
  }
  images.emplace_back("synthetic-1664x928", synthetic);
  for (const auto& [width, height] :
       {std::pair{928, 1664}, std::pair{300, 200}, std::pair{1000, 999},
        std::pair{33, 47}, std::pair{2048, 512}}) {
    images.emplace_back(
        "synthetic-" + std::to_string(width) + "x" + std::to_string(height),
        Synthetic(width, height));
  }
  const std::vector<std::pair<int, int>> canvases = {
      {512, 512}, {256, 256},  {384, 384},  {672, 384},
      {384, 672}, {1376, 768}, {768, 1376}, {1344, 768}};
  for (const auto& [name, image] : images) {
    const std::string prefix = "image/" + name + "/";
    stage.U8(prefix + "decoded", image.pixels, {image.height, image.width, 3});
    for (const auto& [width, height] : canvases) {
      for (const bool cover : {false, true}) {
        const std::string key = prefix + std::to_string(width) + "x" +
                                std::to_string(height) +
                                (cover ? "_cover" : "_stretch");
        std::vector<std::uint8_t> rgb;
        if (!h3::image_processor::PrepareKeyframe(
                image, width, height,
                cover ? h3::image_processor::KeyframeFit::kCoverCrop
                      : h3::image_processor::KeyframeFit::kStretch,
                &rgb, &error)) {
          stage.Value(key + "_error", error);
          continue;
        }
        stage.U8(key, rgb, {U(height), U(width), 3});
        h3::PreparedKeyframe prepared;
        h3dump::Check(
            h3::PrepareKeyframe(image, width, height, cover, &prepared, &error),
            key, error);
        stage.Value(key + "_conditioning_equal", prepared.rgb == rgb);
        const bool vision_canvas = (width == 512 && height == 512) ||
                                   (width == 256 && height == 256) ||
                                   (width == 672 && height == 384 && !cover);
        if (vision_canvas) {
          h3::KeyframeVision vision;
          h3dump::Check(h3::image_processor::BuildKeyframeVision(
                            rgb, width, height, &vision, &error),
                        key, error);
          stage.F32(key + "_vision", vision.pixel_values,
                    {U(vision.grid_h) * U(vision.grid_w), 1536});
          stage.Raw(key + "_vision_grid",
                    "[" + std::to_string(vision.grid_h) + ", " +
                        std::to_string(vision.grid_w) + "]");
        }
      }
    }
  }
  h3::KeyframeVision rejected;
  std::vector<std::uint8_t> small(3U * 96U * 96U, 7);
  stage.Value("image/vision_96x96", h3::image_processor::BuildKeyframeVision(
                                        small, 96, 96, &rejected, &error)
                                        ? std::string("ok")
                                        : "error: " + error);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " MODEL_ROOT [--png KEYFRAME_PNG]\n";
    return 2;
  }
  const std::filesystem::path root = argv[1];
  const h3dump::Options options(argc, argv, 2);
#if defined(H3_DUMP_KEYFRAME_PNG)
  const std::filesystem::path png = options.Get("png", H3_DUMP_KEYFRAME_PNG);
#else
  const std::filesystem::path png = options.Get("png");
#endif
  Stage stage("host", argc, argv);
  std::string error;
  h3::Tokenizer tokenizer;
  h3dump::Check(h3::Tokenizer::Load(root / "FL2VA/tokenizer/tokenizer.json",
                                    &tokenizer, &error),
                "tokenizer", error);
  const h3::ModelInventory inventory = h3dump::Inspect(root);
  DumpTokenizer(stage, tokenizer);
  DumpPresentations(stage, tokenizer);
  DumpPresets(stage);
  DumpKeyframeParameters(stage);
  DumpKeyframeCases(stage, tokenizer);
  DumpRng(stage);
  DumpMisc(stage, &inventory);
  DumpTelemetryJson(stage);
  DumpDiagnostics(stage);
  DumpImages(stage, png);
  stage.Finish();
  return 0;
}
