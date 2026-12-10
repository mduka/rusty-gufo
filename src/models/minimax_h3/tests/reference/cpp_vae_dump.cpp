// The C++ MiniMax H3 VisualVAE and AudioVAE decoders for the Rust VAE tests
// (docs/development/TESTING.md, "Local fixtures"), from final latents:
// video_final.f32 and audio_final.f32 in LATENTS_DIR, either a
// cpp_denoiser_dump stage (its geometry.i32 sets the geometry) or a
// `gufo video --latents-dir` directory (the geometry comes from PRESET, or
// --width/--height/--frames for a keyframe-resolved canvas).
// Stage vae/<NAME> under $GUFO_MINIMAX_H3_FIXTURES (h3_dump.hpp):
//   video_full (f32 [frames, H, W, 3], Decode), video_selected (f32, the
//   frames of --selected or the preset's selected frames, DecodeSelected) with
//   their frame indices (i32), audio_pcm (f32 [2, samples], channel-major)
//   and the decoders' telemetry. --video full|selected|both|none (default
//   both) and --audio choose the decodes. GPU: the VisualVAE (~10 GiB F32)
//   or the AudioVAE (~1 GiB), one at a time.
//
// Build with ./build.sh UPSTREAM cpp_vae_dump, then e.g.:
//   ./cpp_vae_dump MODEL_ROOT dev dev DENOISER_STAGE_DIR --audio
//   ./cpp_vae_dump MODEL_ROOT exact-3 exact DENOISER_STAGE_DIR --audio
//       --video selected --selected 0,11,21   (one command line)
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "h3_dump.hpp"
#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/video_vae.hpp"

namespace h3 = gufo::minimax_h3;

namespace {

void DumpFrames(h3dump::Stage& stage, const std::string& name,
                const h3::VideoFrames& frames,
                const h3::VideoVaeTelemetry& telemetry) {
  stage.F32(
      name, frames.rgb,
      {frames.frame_indices.size(), static_cast<std::uint64_t>(frames.height),
       static_cast<std::uint64_t>(frames.width), 3});
  stage.I32(name + "_indices", frames.frame_indices,
            {frames.frame_indices.size()});
  stage.Value(name + "/load_ms", telemetry.load_ms);
  stage.Value(name + "/decode_ms", telemetry.decode_ms);
  stage.Value(name + "/tiles", telemetry.tile_ms.size());
  stage.Value(name + "/peak_live_bytes", telemetry.peak_live_bytes);
  stage.Value(name + "/dispatches", telemetry.dispatches);
  stage.Value(name + "/first_non_finite", telemetry.first_non_finite);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " MODEL_ROOT NAME PRESET LATENTS_DIR [--video "
                 "full|selected|both|none] [--selected LIST] [--audio] "
                 "[--width W --height H] [--frames N]\n";
    return 2;
  }
  const std::filesystem::path root = argv[1];
  const std::string name = argv[2];
  const std::filesystem::path latents = argv[4];
  const h3dump::Options options(argc, argv, 5);
  const std::string video_mode = options.Get("video", "both");
  h3dump::Check(video_mode == "full" || video_mode == "selected" ||
                    video_mode == "both" || video_mode == "none",
                "--video", video_mode);

  std::string error;
  const auto parameters = h3::ResolveGenerationPreset(argv[3], &error);
  h3dump::Check(parameters.has_value(), "preset", error);
  int width = parameters->internal_width;
  int height = parameters->internal_height;
  int frames = parameters->frames;
  if (std::filesystem::exists(latents / "geometry.i32")) {
    const auto geometry =
        h3dump::ReadRaw<std::int32_t>(latents / "geometry.i32");
    h3dump::Check(geometry.size() == 7, "geometry.i32", "expected 7 values");
    width = geometry[0];
    height = geometry[1];
    frames = geometry[4];
  }
  width = static_cast<int>(options.Int("width", width));
  height = static_cast<int>(options.Int("height", height));
  frames = static_cast<int>(options.Int("frames", frames));
  const auto geometry =
      h3::ResolveGenerationGeometry(width, height, frames, &error);
  h3dump::Check(geometry.has_value(), "geometry", error);
  std::vector<int> selected = parameters->selected_frames;
  if (options.Has("selected")) {
    selected.clear();
    for (const auto& item : h3dump::SplitList(options.Get("selected"))) {
      selected.push_back(std::stoi(item));
    }
  }
  if (selected.empty()) {
    selected = {0, frames / 2, frames - 1};
  }
  const auto video = h3dump::ReadRaw<float>(latents / "video_final.f32");
  const auto audio = h3dump::ReadRaw<float>(latents / "audio_final.f32");

  h3dump::Stage stage("vae/" + name, argc, argv);
  stage.I32("geometry",
            std::vector<std::int32_t>{
                geometry->width, geometry->height, geometry->latent_width,
                geometry->latent_height, geometry->temporal.frames,
                geometry->temporal.video_latent_frames,
                geometry->temporal.audio_latent_frames},
            {7});
  stage.Value("latents/video_sha256",
              gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
                  reinterpret_cast<const std::uint8_t*>(video.data()),
                  video.size() * sizeof(float))));
  stage.Value("latents/audio_sha256",
              gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
                  reinterpret_cast<const std::uint8_t*>(audio.data()),
                  audio.size() * sizeof(float))));
  const h3::ModelInventory inventory = h3dump::Inspect(root);
  if (video_mode != "none") {
    h3::VideoVaeTelemetry creation;
    auto decoder = h3::VideoVaeDecoder::Create(
        inventory, {.geometry = *geometry}, nullptr, &creation, &error);
    h3dump::Check(decoder != nullptr, "VideoVaeDecoder::Create", error);
    stage.Value("video/load_ms", creation.load_ms);
    stage.Value("video/weight_bytes", creation.weight_bytes);
    if (video_mode == "full" || video_mode == "both") {
      h3::VideoFrames output;
      h3::VideoVaeTelemetry telemetry;
      h3dump::Check(decoder->Decode(video, nullptr, nullptr, nullptr, &output,
                                    &telemetry, &error),
                    "Decode", error);
      DumpFrames(stage, "video_full", output, telemetry);
    }
    if (video_mode == "selected" || video_mode == "both") {
      h3::VideoFrames output;
      h3::VideoVaeTelemetry telemetry;
      h3dump::Check(
          decoder->DecodeSelected(video, selected, nullptr, nullptr, nullptr,
                                  &output, &telemetry, &error),
          "DecodeSelected", error);
      DumpFrames(stage, "video_selected", output, telemetry);
    }
  }
  if (options.Has("audio")) {
    h3::AudioVaeTelemetry telemetry;
    auto decoder = h3::AudioVaeDecoder::Create(
        inventory, geometry->temporal.audio_latent_frames, nullptr, &telemetry,
        &error);
    h3dump::Check(decoder != nullptr, "AudioVaeDecoder::Create", error);
    h3::AudioWaveform waveform;
    h3dump::Check(decoder->Decode(audio, nullptr, nullptr, nullptr, &waveform,
                                  &telemetry, &error),
                  "AudioVaeDecoder::Decode", error);
    stage.F32("audio_pcm", waveform.pcm,
              {static_cast<std::uint64_t>(waveform.channels),
               static_cast<std::uint64_t>(waveform.samples)});
    stage.Value("audio/sample_rate", waveform.sample_rate);
    stage.Value("audio/load_ms", telemetry.load_ms);
    stage.Value("audio/decode_ms", telemetry.decode_ms);
    stage.Value("audio/peak_live_bytes", telemetry.peak_live_bytes);
    stage.Value("audio/first_non_finite", telemetry.first_non_finite);
  }
  stage.Finish();
  std::cout << "h3 vae " << name << ": " << geometry->width << "x"
            << geometry->height << "x" << geometry->temporal.frames << '\n';
  return 0;
}
