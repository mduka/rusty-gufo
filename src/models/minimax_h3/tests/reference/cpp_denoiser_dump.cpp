// The C++ MiniMax H3 denoiser for the Rust denoiser tests
// (docs/development/TESTING.md, "Local fixtures"), set up as
// GenerateTextVideo sets it up (generation.cpp): the conditioning
// (layer50.u16 and tags.u8) of a prompt or keyframe dump stage in
// CONDITIONING_DIR, PRESET's parameters with the overrides below, the seeded
// initial noise, then one DenoiserSession: Forward(0) on the initial noise and
// the full Denoise (Euler loop with reuse) to the final latents. With
// `--keyframes`, CONDITIONING_DIR is a cpp_keyframe_dump stage: its canvas,
// keyframe flags and anchor latents give the conditioned noise, the mixed and
// patchified anchor rows and the anchor times, as for --first-frame and
// --last-frame.
// Stage denoiser/<NAME> under $GUFO_MINIMAX_H3_FIXTURES (h3_dump.hpp):
// layer50, tags, parameters and geometry (i32), video_initial, audio_initial,
// condition_rows, anchor_temporal, refined_text (bf16 [text_rows, 5376]),
// block0_modulation (bf16), the layout SHA-256 and row counts,
// video_velocity_step0, audio_velocity_step0, video_final, audio_final (f32,
// the --latents-dir layout: video [24, T, H, W], audio [32, 2, T]) and the
// telemetry. `--no-denoise` stops after Forward(0). A cpp_vae_dump reads the
// final latents from this stage. GPU: the full DiT core, ~40 GiB.
//
// Build with ./build.sh UPSTREAM cpp_denoiser_dump, then e.g.:
//   ./cpp_denoiser_dump MODEL_ROOT dev dev PROMPT_STAGE_DIR
//   ./cpp_denoiser_dump MODEL_ROOT exact-3 exact PROMPT_STAGE_DIR --steps 3
//   ./cpp_denoiser_dump MODEL_ROOT dev-kf dev KEYFRAME_STAGE_DIR --keyframes
// Options: --seed S (42), --steps N, --blocks N, --reuse N, --scalar,
// --keyframes, --no-denoise.
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "h3_dump.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace h3 = gufo::minimax_h3;

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " MODEL_ROOT NAME PRESET CONDITIONING_DIR [--seed S] "
                 "[--steps N] [--blocks N] [--reuse N] [--scalar] "
                 "[--keyframes] [--no-denoise]\n";
    return 2;
  }
  const std::filesystem::path root = argv[1];
  const std::string name = argv[2];
  const std::filesystem::path conditioning_dir = argv[4];
  const h3dump::Options options(argc, argv, 5);
  const auto seed = static_cast<std::uint64_t>(
      std::stoull(options.Get("seed", "42"), nullptr, 0));
  const bool keyframes = options.Has("keyframes");

  std::string error;
  auto parameters = h3::ResolveGenerationPreset(argv[3], &error);
  h3dump::Check(parameters.has_value(), "preset", error);
  parameters->evaluations =
      static_cast<int>(options.Int("steps", parameters->evaluations));
  parameters->active_blocks =
      static_cast<int>(options.Int("blocks", parameters->active_blocks));
  parameters->reuse_interval =
      static_cast<int>(options.Int("reuse", parameters->reuse_interval));
  parameters->row_parallel_attention = !options.Has("scalar");
  std::vector<std::uint8_t> have = {0, 0};
  if (keyframes) {
    const auto canvas =
        h3dump::ReadRaw<std::int32_t>(conditioning_dir / "canvas.i32");
    have = h3dump::ReadRaw<std::uint8_t>(conditioning_dir / "keyframes.u8");
    h3dump::Check(canvas.size() == 4 && have.size() == 2, "keyframe stage",
                  "canvas.i32 or keyframes.u8 malformed");
    parameters->internal_width = canvas[0];
    parameters->internal_height = canvas[1];
    parameters->output_width = canvas[2];
    parameters->output_height = canvas[3];
  }
  parameters->mux = false;
  h3dump::Check(h3::ValidateGenerationParameters(*parameters, &error),
                "parameters", error);
  const auto layer50 =
      h3dump::ReadRaw<std::uint16_t>(conditioning_dir / "layer50.u16");
  const std::size_t text_rows = layer50.size() / h3::kH3TextConditionWidth;
  std::vector<std::uint8_t> tags =
      std::filesystem::exists(conditioning_dir / "tags.u8")
          ? h3dump::ReadRaw<std::uint8_t>(conditioning_dir / "tags.u8")
          : std::vector<std::uint8_t>(text_rows, 1);
  h3dump::Check(text_rows * h3::kH3TextConditionWidth == layer50.size() &&
                    tags.size() == text_rows,
                "conditioning", "layer50/tags do not match");

  const auto geometry = h3::ResolveGenerationGeometry(
      parameters->internal_width, parameters->internal_height,
      parameters->frames, &error);
  h3dump::Check(geometry.has_value(), "geometry", error);
  const std::size_t video_elements =
      h3::kH3VideoLatentChannels *
      static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
      static_cast<std::size_t>(geometry->latent_height) *
      static_cast<std::size_t>(geometry->latent_width);
  std::vector<float> condition_rows;
  std::vector<double> anchor_temporal;
  std::optional<h3::InitialNoise> noise;
  if (!keyframes) {
    noise =
        h3::BuildInitialNoise(seed, video_elements, h3::kH3AudioLatentChannels,
                              geometry->temporal.audio_latent_frames, &error);
    h3dump::Check(noise.has_value(), "noise", error);
  } else {
    const std::size_t latent_elements =
        h3::kH3VideoVaeLatentChannels *
        static_cast<std::size_t>(geometry->latent_height) *
        static_cast<std::size_t>(geometry->latent_width);
    std::vector<h3::PreparedKeyframe> prepared;
    for (const char* which : {"first", "last"}) {
      if (have[std::string_view(which) == "first" ? 0 : 1] == 0) {
        continue;
      }
      prepared.emplace_back();
      prepared.back().width = parameters->internal_width;
      prepared.back().height = parameters->internal_height;
      prepared.back().latent = h3dump::ReadRaw<float>(
          conditioning_dir / (std::string(which) + "/latent.f32"));
      h3dump::Check(prepared.back().latent.size() == latent_elements,
                    "keyframe latent", which);
    }
    noise = h3::BuildInitialNoise(
        seed, std::vector<std::size_t>(prepared.size(), latent_elements),
        video_elements, h3::kH3AudioLatentChannels,
        geometry->temporal.audio_latent_frames, &error);
    h3dump::Check(noise.has_value(), "noise", error);
    const std::size_t rows_per_keyframe =
        static_cast<std::size_t>(geometry->latent_height / 2) *
        static_cast<std::size_t>(geometry->latent_width / 2);
    for (std::size_t index = 0; index < prepared.size(); ++index) {
      std::vector<float> mixed;
      h3dump::Check(
          h3::MixKeyframeNoise(prepared[index], noise->conditions[index],
                               &mixed, &error),
          "mix", error);
      const std::size_t offset = condition_rows.size();
      condition_rows.resize(offset +
                            rows_per_keyframe * h3::kH3VideoPatchWidth);
      h3dump::Check(
          h3::PatchifyVideo(mixed, h3::kH3VideoLatentChannels, 1,
                            geometry->latent_height, geometry->latent_width,
                            std::span<float>(condition_rows).subspan(offset),
                            &error),
          "patchify", error);
    }
    auto anchors = h3::KeyframeAnchorTimes(
        text_rows, geometry->temporal.video_latent_frames, have[0] != 0,
        have[1] != 0, &error);
    h3dump::Check(anchors.has_value(), "anchors", error);
    anchor_temporal = std::move(*anchors);
  }

  h3dump::Stage stage("denoiser/" + name, argc, argv);
  stage.Bf16("layer50", layer50, {text_rows, h3::kH3TextConditionWidth});
  stage.U8("tags", tags, {tags.size()});
  stage.I32("parameters",
            std::vector<std::int32_t>{
                parameters->internal_width, parameters->internal_height,
                parameters->output_width, parameters->output_height,
                parameters->frames, parameters->evaluations,
                parameters->active_blocks, parameters->reuse_interval,
                parameters->row_parallel_attention ? 1 : 0},
            {9});
  stage.I32("geometry",
            std::vector<std::int32_t>{
                geometry->width, geometry->height, geometry->latent_width,
                geometry->latent_height, geometry->temporal.frames,
                geometry->temporal.video_latent_frames,
                geometry->temporal.audio_latent_frames},
            {7});
  stage.Value("seed", seed);
  stage.F32("video_initial", noise->video, {noise->video.size()});
  stage.F32("audio_initial", noise->audio, {noise->audio.size()});
  stage.F32(
      "condition_rows", condition_rows,
      {condition_rows.size() / h3::kH3VideoPatchWidth, h3::kH3VideoPatchWidth});
  stage.F64("anchor_temporal", anchor_temporal, {anchor_temporal.size()});

  const h3::ModelInventory inventory = h3dump::Inspect(root);
  h3::DenoiserTelemetry creation;
  auto session = h3::DenoiserSession::Create(
      inventory,
      {.geometry = *geometry,
       .evaluations = parameters->evaluations,
       .text_rows = text_rows,
       .active_blocks = parameters->active_blocks,
       .reuse_interval = parameters->reuse_interval,
       .row_parallel_attention = parameters->row_parallel_attention,
       .condition_video_rows = condition_rows.size() / h3::kH3VideoPatchWidth},
      {.layer50 = layer50,
       .tags = tags,
       .condition_rows = condition_rows,
       .anchor_temporal = anchor_temporal},
      nullptr, &creation, &error);
  h3dump::Check(session != nullptr, "DenoiserSession::Create", error);
  const auto& layout = session->layout();
  stage.Value("layout_sha256", h3::PackedLayoutSha256(layout));
  stage.Value("layout_rows", layout.rows());
  stage.Value("text_rows", layout.text_rows);
  stage.Value("audio_target_rows", layout.audio_target_rows);
  stage.Value("video_target_rows", layout.video_target_rows);
  stage.Value("video_condition_rows", layout.video_condition_rows);
  stage.F32("sigma_video", session->schedule().video,
            {session->schedule().video.size()});
  stage.F32("sigma_audio", session->schedule().audio,
            {session->schedule().audio.size()});
  stage.Bf16("refined_text", session->refined_text(),
             {session->refined_text().size() / h3::kDitHiddenSize,
              h3::kDitHiddenSize});
  stage.Bf16("block0_modulation", session->block0_modulation(),
             {session->block0_modulation().size()});
  stage.Value("creation/setup_ms", creation.setup_ms);
  stage.Value("creation/text_refiner_ms", creation.text_refiner_ms);
  stage.Value("creation/adaln_precompute_ms", creation.adaln_precompute_ms);
  stage.Value("creation/core_load_ms", creation.core_load_ms);
  stage.Value("creation/core_weight_bytes", creation.core_weight_bytes);
  stage.Value("creation/core_gemm_plan_validations",
              creation.core_gemm_plan_validations);
  stage.Value("creation/peak_live_bytes", creation.peak_live_bytes);

  h3::DenoiserVelocity velocity;
  h3::DenoiserTelemetry forward;
  h3dump::Check(session->Forward(0, noise->video, noise->audio, nullptr,
                                 &velocity, &forward, &error),
                "Forward(0)", error);
  stage.F32("video_velocity_step0", velocity.video, {velocity.video.size()});
  stage.F32("audio_velocity_step0", velocity.audio, {velocity.audio.size()});
  stage.Value("forward/first_non_finite", forward.first_non_finite);
  stage.Value("forward/ms",
              forward.forward_ms.empty() ? 0.0 : forward.forward_ms.front());
  if (!options.Has("no-denoise")) {
    h3::DenoiserTelemetry telemetry;
    h3dump::Check(session->Denoise(noise->video, noise->audio, nullptr,
                                   &telemetry, &error),
                  "Denoise", error);
    stage.F32(
        "video_final", noise->video,
        {h3::kH3VideoLatentChannels,
         static_cast<std::uint64_t>(geometry->temporal.video_latent_frames),
         static_cast<std::uint64_t>(geometry->latent_height),
         static_cast<std::uint64_t>(geometry->latent_width)});
    stage.F32(
        "audio_final", noise->audio,
        {h3::kH3AudioLatentChannels, h3::kH3AudioTracks,
         static_cast<std::uint64_t>(geometry->temporal.audio_latent_frames)});
    stage.F64("denoise/forward_ms", telemetry.forward_ms,
              {telemetry.forward_ms.size()});
    stage.Value("denoise/sampler_ms", telemetry.sampler_ms);
    stage.Value("denoise/dispatches", telemetry.dispatches);
    stage.Value("denoise/peak_live_bytes", telemetry.peak_live_bytes);
    stage.Value("denoise/swap_bytes", telemetry.swap_bytes);
    stage.Value("denoise/first_non_finite", telemetry.first_non_finite);
    double total = 0.0;
    for (const double ms : telemetry.forward_ms) {
      total += ms;
    }
    std::cout << "h3 denoiser " << name << ": rows=" << layout.rows()
              << " evaluations=" << parameters->evaluations
              << " fresh=" << telemetry.forward_ms.size()
              << " forward_total_ms=" << total << " peak_gib="
              << static_cast<double>(telemetry.peak_live_bytes) /
                     (1024.0 * 1024.0 * 1024.0)
              << '\n';
  }
  stage.Finish();
  return 0;
}
