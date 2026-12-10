// Single DiT blocks of the C++ MiniMax H3 port for the Rust block tests
// (docs/development/TESTING.md, "Local fixtures"). For every block in BLOCKS,
// row count in ROWS and attention kernel in KERNELS (comma lists; kernels
// row_parallel and scalar), the inputs are upstream's synthetic production
// block profile (minimax_h3_dit_hip_test.hip, ProfileBlock: hidden
// sin(i * 0.00013) * 0.25, modulation cos(i * 0.00031) * 0.04 over six
// modulation rows, row map row % 6, RoPE angle row * (f + 1) * 0.000017, all
// rounded to BF16 on the host) and are saved, so the Rust test reads them
// instead of recomputing float sin/cos. Then DitBlockSession::Run (with the
// retained modulation/attention/MLP/output boundaries) and, on the same
// session, PrepareConstants + RunPrepared (the production path's output).
// Stage block/<block>-<rows>-<kernel> under $GUFO_MINIMAX_H3_FIXTURES
// (h3_dump.hpp): hidden, modulation, row_map (u32), rope_cos, rope_sin,
// modulation_attention, attention_output, modulation_mlp, block_output,
// prepared_output (bf16) and the attention backend, GEMM plan validations,
// weights/activations and timings. GPU: one block's weights (~0.75 GiB) and
// activations (a few GiB at 37,716 rows).
//
// Build with ./build.sh UPSTREAM cpp_block_dump, then e.g.:
//   ./cpp_block_dump MODEL_ROOT 0,49 528,1872,7136 row_parallel,scalar
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "h3_dump.hpp"
#include "src/models/minimax_h3/dit.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

constexpr std::size_t kModulationRows = 6;

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

void DumpBlock(const h3::ModelInventory& inventory, std::size_t block,
               std::size_t rows, bool row_parallel, int argc, char** argv) {
  std::vector<std::uint16_t> hidden(rows * h3::kDitHiddenSize);
  std::vector<std::uint16_t> modulation(
      kModulationRows * h3::kDitModulationSlots * h3::kDitHiddenSize);
  std::vector<std::uint32_t> row_map(rows);
  std::vector<std::uint16_t> rope_cos(rows * h3::kDitRopeHalf);
  std::vector<std::uint16_t> rope_sin(rows * h3::kDitRopeHalf);
  for (std::size_t index = 0; index < hidden.size(); ++index) {
    hidden[index] =
        ToBf16(std::sin(static_cast<float>(index) * 0.00013F) * 0.25F);
  }
  for (std::size_t index = 0; index < modulation.size(); ++index) {
    modulation[index] =
        ToBf16(std::cos(static_cast<float>(index) * 0.00031F) * 0.04F);
  }
  for (std::size_t row = 0; row < rows; ++row) {
    row_map[row] = static_cast<std::uint32_t>(row % kModulationRows);
    for (std::size_t frequency = 0; frequency < h3::kDitRopeHalf; ++frequency) {
      const float angle = static_cast<float>(row) *
                          static_cast<float>(frequency + 1U) * 0.000017F;
      rope_cos[row * h3::kDitRopeHalf + frequency] = ToBf16(std::cos(angle));
      rope_sin[row * h3::kDitRopeHalf + frequency] = ToBf16(std::sin(angle));
    }
  }
  std::string error;
  auto session =
      h3::DitBlockSession::Create(inventory,
                                  {.block_index = block,
                                   .rows = rows,
                                   .modulation_rows = kModulationRows,
                                   .row_parallel_attention = row_parallel},
                                  nullptr, &error);
  h3dump::Check(session != nullptr, "DitBlockSession::Create", error);
  h3::DitBlockRetained retained;
  h3::DitBlockTelemetry telemetry;
  h3dump::Check(session->Run({.hidden = hidden,
                              .modulation = modulation,
                              .row_map = row_map,
                              .rope_cos = rope_cos,
                              .rope_sin = rope_sin},
                             nullptr, &retained, &telemetry, &error),
                "Run", error);
  std::vector<std::uint16_t> prepared(hidden.size());
  h3::DitBlockTelemetry prepared_telemetry;
  h3dump::Check(session->PrepareConstants(modulation, rope_cos, rope_sin,
                                          nullptr, &error) &&
                    session->RunPrepared({hidden, row_map}, nullptr, prepared,
                                         &prepared_telemetry, &error),
                "RunPrepared", error);

  const std::string kernel = row_parallel ? "row_parallel" : "scalar";
  h3dump::Stage stage("block/" + std::to_string(block) + "-" +
                          std::to_string(rows) + "-" + kernel,
                      argc, argv);
  const std::size_t width = h3::kDitHiddenSize;
  stage.Bf16("hidden", hidden, {rows, width});
  stage.Bf16("modulation", modulation,
             {kModulationRows, h3::kDitModulationSlots, width});
  stage.U32("row_map", row_map, {rows});
  stage.Bf16("rope_cos", rope_cos, {rows, h3::kDitRopeHalf});
  stage.Bf16("rope_sin", rope_sin, {rows, h3::kDitRopeHalf});
  stage.Bf16("modulation_attention", retained.modulation_attention,
             {retained.modulation_attention.size() / width, width});
  stage.Bf16("attention_output", retained.attention_output,
             {retained.attention_output.size() / width, width});
  stage.Bf16("modulation_mlp", retained.modulation_mlp,
             {retained.modulation_mlp.size() / width, width});
  stage.Bf16("block_output", retained.block_output,
             {retained.block_output.size() / width, width});
  stage.Bf16("prepared_output", prepared, {rows, width});
  stage.Value("block", block);
  stage.Value("rows", rows);
  stage.Value("row_parallel_attention", row_parallel);
  stage.Value("attention_backend", telemetry.attention_backend);
  stage.Value("prepared_attention_backend",
              prepared_telemetry.attention_backend);
  stage.Value("first_non_finite", telemetry.first_non_finite);
  stage.Value("gemm_plan_validations", session->gemm_plan_validations());
  stage.Value("weight_bytes", telemetry.weight_bytes);
  stage.Value("activation_bytes", telemetry.activation_bytes);
  stage.Value("gemm_workspace_bytes", telemetry.gemm_workspace_bytes);
  stage.Value("dispatches", telemetry.dispatches);
  stage.Value("prepared_dispatches", prepared_telemetry.dispatches);
  stage.Value("load_ms", telemetry.load_ms);
  stage.Value("gpu_ms", telemetry.gpu_ms);
  stage.Value("prepared_gpu_ms", prepared_telemetry.gpu_ms);
  stage.Value("prepared_equals_run", prepared == retained.block_output);
  stage.Finish();
  std::cout << "h3 block " << block << " rows=" << rows << " " << kernel
            << " backend=" << telemetry.attention_backend
            << " load_ms=" << telemetry.load_ms
            << " gpu_ms=" << telemetry.gpu_ms
            << " prepared_gpu_ms=" << prepared_telemetry.gpu_ms
            << " activation_mib="
            << static_cast<double>(telemetry.activation_bytes) /
                   (1024.0 * 1024.0)
            << " prepared_equals_run="
            << (prepared == retained.block_output ? "yes" : "no") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: " << argv[0]
              << " MODEL_ROOT BLOCKS ROWS KERNELS   (comma lists; kernels "
                 "row_parallel, scalar)\n";
    return 2;
  }
  const h3::ModelInventory inventory = h3dump::Inspect(argv[1]);
  for (const auto& block : h3dump::SplitList(argv[2])) {
    for (const auto& rows : h3dump::SplitList(argv[3])) {
      for (const auto& kernel : h3dump::SplitList(argv[4])) {
        if (kernel != "row_parallel" && kernel != "scalar") {
          h3dump::Fail("kernel", "expected row_parallel or scalar: " + kernel);
        }
        DumpBlock(inventory, std::stoul(block), std::stoul(rows),
                  kernel == "row_parallel", argc, argv);
      }
    }
  }
  return 0;
}
