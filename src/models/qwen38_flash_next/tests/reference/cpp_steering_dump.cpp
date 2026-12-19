// Steered prompt logits of the C++ Flash-Next engine for the Rust
// `text_lora` test (Gufo #2070), each steering route on its own: the fused
// route of a selection with one term per site (the ablation vector, whose
// terms the combines fold in) and the eager route of a selection with two
// terms at the MoE writes (the same vector beside an addition vector at
// coefficient 0, applied to the materialized writes before unfused
// combines). The model loads with the MTP sidecar and three decode lanes,
// as the test loads it. For each route and N = 40 and 1,025, a new
// autoregressive session of 2,048 tokens under the selection syncs the
// first N tokens of 100 + 13 i mod 512 and evaluates token 42, and
// steer_<route>_<N>.bin holds its f32 logits after the prompt, then after
// that step. STEERING holds the control vectors `text_lora`'s
// record_steering_vectors writes: steering-13.gguf (the ablation) and
// steering-31.gguf (the addition).
//
// Build against the C++ baseline like cpp_forward_dump.cpp, compiling this
// file instead:
//   ./build.sh $UPSTREAM cpp_steering_dump
//   ./cpp_steering_dump MODEL MTP STEERING OUTDIR
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/ext/text.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp"
#include "src/models/qwen38_flash_next/traits.hpp"
#include "src/runtime/model/session_mode.hpp"

namespace ext = gufo::ext;
namespace fn = gufo::models::qwen4exp;
namespace target = gufo::models::qwen38_flash_next;

namespace {

void Check(bool ok, const std::string& what, const std::string& error) {
  if (!ok) {
    std::cerr << what << ": " << error << "\n";
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: " << argv[0] << " MODEL MTP STEERING OUTDIR\n";
    return 2;
  }
  const std::filesystem::path steering = argv[3];
  const std::filesystem::path out = argv[4];
  constexpr std::uint32_t kContext = 2048;
  fn::ModelOptions options;
  options.traits = &target::Traits();
  options.ops = &target::rocm::Ops();
  options.max_context = kContext;
  options.mtp_model_path = argv[2];
  options.decode_concurrency = 3;
  std::filesystem::create_directories(out);

  std::string error;
  auto model = fn::Model::Load(argv[1], options, &error);
  Check(model != nullptr, "load", error);
  const auto ablation =
      model->RegisterSteering((steering / "steering-13.gguf").string(),
                              ext::TextAdapterKind::kSteeringAblation);
  const auto addition =
      model->RegisterSteering((steering / "steering-31.gguf").string(),
                              ext::TextAdapterKind::kSteeringAddition);
  const auto selection = [](std::vector<ext::TextLoraTerm> terms) {
    return std::make_shared<const ext::TextLoraSelection>(std::move(terms));
  };
  const std::pair<const char*, std::shared_ptr<const ext::TextLoraSelection>>
      routes[] = {
          {"fused", selection({{ablation.handle, 1.0F, {}}})},
          {"eager", selection({{ablation.handle, 1.0F, {}},
                               {addition.handle, 0.0F, {}}})},
      };
  std::vector<std::int32_t> prompt(1025);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<std::int32_t>(100 + (i * 13) % 512);
  for (const auto& [route, terms] : routes) {
    for (const std::size_t n : {40, 1025}) {
      auto session = model->CreateSession(
          gufo::core::SessionMode::kAutoregressive, kContext, &error);
      Check(session != nullptr, "session", error);
      session->InstallLora(terms);
      Check(session->Sync(std::span(prompt).first(n), &error), "sync", error);
      std::vector<float> logits(session->Logits().begin(),
                                session->Logits().end());
      Check(session->Evaluate(42, &error), "evaluate", error);
      logits.insert(logits.end(), session->Logits().begin(),
                    session->Logits().end());
      const auto path = out / ("steer_" + std::string(route) + "_" +
                               std::to_string(n) + ".bin");
      std::ofstream file(path, std::ios::binary);
      file.write(reinterpret_cast<const char*>(logits.data()),
                 static_cast<std::streamsize>(logits.size() * sizeof(float)));
      Check(bool(file), "write", path.string());
      std::cout << path.string() << ": " << logits.size() << " logits\n";
    }
  }
  return 0;
}
