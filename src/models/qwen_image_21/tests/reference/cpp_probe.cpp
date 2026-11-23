// The C++ side of the Qwen-Image-2.1 comparison with Diffusers
// (tools/models/qwen_image_21/reference.py; Gufo v0.36.0
// docs/internal/models/qwen-image-2.1/QUALITY.md, "Reproduce"): one
// generation of the C++ engine, writing into OUTPUT_DIR the prompt's token
// IDs (`tokens.txt`), every observer tensor as raw little-endian FP32
// (`<name>.f32`; a repeated name keeps its last occurrence) and the image
// (`image.png`), the directory reference.py reads as --native. With
// --trajectory only the noise, the sigmas, the latents, the image-to-image
// start latents, the guided denoiser outputs, the first step's denoiser
// output of both guidance passes and the decoded image are written. Gufo
// v0.36.0's tools/models/qwen_image_21/probe.cpp, unchanged apart from this
// comment.
//
// Build against a built Gufo v0.36.0 tree (its release preset, with the
// qwen_image_21 extension), or build Gufo's own copy there:
// cmake --build --preset gpu-test --target qwen_image_21_probe.
//   R=/opt/rocm/core-10.1 S=<sources> B=$S/build/release
//   X=$B/extensions/build/qwen_image_21/build
//   $R/llvm/bin/clang++ -std=c++20 -O2 -DENGINE_ENABLE_HIP=1 \
//     -D__HIP_PLATFORM_AMD__ -I$S -I$S/include -isystem $R/include \
//     --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 cpp_probe.cpp \
//     -o cpp_probe -Wl,--start-group $X/libgufo_qwen_image_21.a \
//     $X/libgufo_qwen_image_21_hip.a \
//     $B/src/families/qwen/text/libgufo_qwen_text.a $B/libgufo_core.a \
//     $B/libgufo_cache_hip.a $B/src/cache/libgufo_cache.a \
//     $B/src/ext/libgufo_ext_runtime.a $B/src/ext/libgufo_logging.a \
//     $B/src/sched/libgufo_sched.a $B/libgufo_hip_host.a \
//     $B/libgufo_mem_hip.a $B/src/mem/libgufo_mem.a $B/libgufo_json.a \
//     $B/src/core/platform/libgufo_platform.a \
//     $B/src/core/rust/cargo/relwithdebinfo/libgufo_rust.a -Wl,--end-group \
//     -L$R/lib -Wl,-rpath,$R/lib -lhipblaslt -lhipblas -lrocblas \
//     -lamdhip64 -licuuc -licui18n -lcrypto -lpng -lz -ljpeg -lwebp -lcurl \
//     -lgomp -lpthread -ldl -lm
//   ./cpp_probe MODEL_DIR OUTPUT_DIR [PROMPT] [SIZE] [STEPS] [IMAGE|-]
//       [--trajectory] [--seed N] [--width N] [--height N] [--image IMAGE]...
//       [--lora NAME=PATH]... [--lora-default NAME:SCALE]... [--negative TEXT]
//       [--guidance-scale X] [--init IMAGE --strength S]
//   python3 tools/models/qwen_image_21/reference.py --model MODEL_DIR \
//       --native OUTPUT_DIR --output OFFICIAL_DIR [--teacher-force] \
//       --prompt PROMPT --size SIZE --steps STEPS [--image IMAGE]... \
//       [--width N --height N] [--negative-prompt TEXT --guidance-scale X] \
//       [--init-image IMAGE --strength S]
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/qwen_image_21/model.hpp"

int main(int argc, char** argv) {
  using namespace gufo::models::qwen_image_21;
  if (argc < 3) {
    std::cerr << "usage: qwen_image_21_probe MODEL_DIR OUTPUT_DIR [PROMPT] "
                 "[SIZE] [STEPS] [IMAGE|-] [--trajectory] [--seed N] [--width "
                 "N] [--height N] [--image IMAGE ...] [--lora NAME=PATH]... "
                 "[--lora-default NAME:SCALE]... [--negative TEXT] "
                 "[--guidance-scale X] [--init IMAGE --strength S]\n";
    return 2;
  }
  try {
    const auto output = std::filesystem::path(argv[2]);
    std::filesystem::create_directories(output);
    Request request;
    request.prompt = argc > 3 ? argv[3] : "A red cube on a white table.";
    request.width = request.height = argc > 4 ? std::stoi(argv[4]) : 256;
    request.steps = argc > 5 ? std::stoi(argv[5]) : 2;
    request.seed = 42;
    if (argc > 6 && std::string_view(argv[6]) != "-")
      request.images.push_back(DecodeImage(gufo::core::ReadImageFile(argv[6])));
    bool trajectory = false;
    std::vector<std::pair<std::string, std::string>> loras;
    std::map<std::string, float, std::less<>> scales;
    const auto split = [](std::string_view value) {
      const auto equals = value.find('=');
      if (equals == 0 || equals == std::string_view::npos ||
          equals + 1 == value.size())
        throw std::invalid_argument("--lora expects NAME=PATH");
      return std::pair{std::string(value.substr(0, equals)),
                       std::string(value.substr(equals + 1))};
    };
    for (int i = 7; i < argc; ++i) {
      const std::string_view option(argv[i]);
      if (option == "--trajectory") {
        trajectory = true;
      } else if ((option == "--width" || option == "--height") &&
                 i + 1 < argc) {
        const int value = std::stoi(argv[++i]);
        (option == "--width" ? request.width : request.height) = value;
      } else if (option == "--image" && i + 1 < argc) {
        request.images.push_back(
            DecodeImage(gufo::core::ReadImageFile(argv[++i])));
      } else if (option == "--negative" && i + 1 < argc) {
        request.negative_prompt = argv[++i];
      } else if (option == "--guidance-scale" && i + 1 < argc) {
        request.guidance_scale = std::stof(argv[++i]);
      } else if (option == "--strength" && i + 1 < argc) {
        request.strength = std::stod(argv[++i]);
      } else if (option == "--init" && i + 1 < argc) {
        request.init_image = DecodeImage(gufo::core::ReadImageFile(argv[++i]));
      } else if (option == "--seed" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        const auto [end, error] = std::from_chars(
            value.data(), value.data() + value.size(), request.seed);
        if (error != std::errc{} || end != value.data() + value.size())
          throw std::invalid_argument("invalid probe seed");
      } else if (option == "--lora" && i + 1 < argc) {
        loras.push_back(split(argv[++i]));
      } else if (option == "--lora-default" && i + 1 < argc) {
        const std::string_view value(argv[++i]);
        const auto separator = value.rfind(':');
        const auto text = value.substr(
            separator == std::string_view::npos ? value.size() : separator + 1);
        float scale = 0;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), scale);
        if (separator == std::string_view::npos || separator == 0 ||
            text.empty() || error != std::errc{} ||
            end != text.data() + text.size())
          throw std::invalid_argument("--lora-default expects NAME:SCALE");
        const std::string name(value.substr(0, separator));
        if (!scales.emplace(name, scale).second)
          throw std::invalid_argument("duplicate --lora-default name: " + name);
      } else {
        throw std::invalid_argument("unknown probe option");
      }
    }
    Model model(argv[1]);
    for (const auto& [name, path] : loras) {
      const auto info = model.AddLora(name, path);
      std::cout << "lora " << name << " format=" << info.format
                << " targets=" << info.targets << " rank=" << info.min_rank
                << '-' << info.max_rank << '\n';
      const auto scale = scales.find(name);
      request.loras.push_back(
          {name, scale == scales.end() ? 1.0F : scale->second});
      if (scale != scales.end())
        scales.erase(scale);
    }
    if (!scales.empty())
      throw std::invalid_argument("--lora-default names no --lora: " +
                                  scales.begin()->first);
    std::ofstream ids(output / "tokens.txt");
    for (auto id : model.Tokenize(request.prompt))
      ids << id << '\n';
    Observer observer;
    observer.include = [trajectory](std::string_view name) {
      return !trajectory || name == "noise" || name == "sigmas" ||
             name == "vae.decoded" || name.starts_with("latent.") ||
             name == "init.latent" || name == "init.vae.encoded" ||
             name.ends_with(".guided") || name == "dit.0.output" ||
             name == "negative.dit.0.output";
    };
    observer.write = [&](std::string_view name, std::span<const float> values,
                         int rows, int cols) {
      const auto path = output / (std::string(name) + ".f32");
      std::ofstream stream(path, std::ios::binary);
      stream.write(reinterpret_cast<const char*>(values.data()),
                   values.size_bytes());
      std::cout << name << ' ' << rows << 'x' << cols << '\n' << std::flush;
    };
    const auto result = model.Generate(request, {}, observer);
    const auto png = EncodePng(result.image);
    std::ofstream image(output / "image.png", std::ios::binary);
    image.write(reinterpret_cast<const char*>(png.data()), png.size());
    std::cout << "total_ms=" << result.metrics.total_ms
              << " prompt_ms=" << result.metrics.prompt_ms
              << " denoise_ms=" << result.metrics.denoise_ms
              << " vae_ms=" << result.metrics.vae_ms
              << " lora_ms=" << result.metrics.lora_ms << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
