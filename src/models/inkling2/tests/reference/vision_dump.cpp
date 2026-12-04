// Vision fixture for the Rust port's tests/vision_model.rs
// (GUFO_INKLING2_VISION), recorded from the C++ encoder:
//
//   inkling2_vision_dump --mmproj GGUF (--image FILE | --synthetic WxH)
//                        [--low] --out FILE
//
// --image decodes the file as runner.cpp's PreparePrompt does
// (core::DecodeImage); --synthetic makes Gufo's tests/bench/vision_bench.cpp
// image of that size. --low applies ShrinkToFit(512), as for `detail: low`.
// The pixels are encoded by a VisionEncoder loaded as the runner loads it
// (fast mode), on a stream of their own, then written (little-endian):
//
//   "I2VD", u32 version (1)
//   u32 n, the source in n bytes ("image:FILE" or "synthetic:WxH")
//   u32 low, width, height         the pixels handed to Encode
//   u32 n_tokens, tok_w, tok_h, dim
//   u8 pixels[height][width][3]
//   f32 rows[n_tokens][dim]
//
// Built with greedy.cpp by build.sh beside this file. Prints the rows'
// FNV-1a hash, as vision_bench does.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gufo/ext/image.hpp>
#include <iterator>
#include <string>
#include <vector>

#include "src/models/inkling2/vision/vision_encoder.hpp"
#include "src/models/inkling2/vision/vision_image.hpp"

namespace {

namespace v = gufo::models::inkling2::vision;

// vision_bench.cpp's MakeImage.
std::vector<uint8_t> MakeImage(int w, int h) {
  std::vector<uint8_t> rgb(size_t(w) * h * 3);
  uint32_t s = 0x9e3779b9u ^ uint32_t(w * 131 + h);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int c = 0; c < 3; c++) {
        s = s * 1664525u + 1013904223u;
        const int smooth = ((x * (c + 1) + y * (3 - c)) >> 2) & 255;
        rgb[(size_t(y) * w + x) * 3 + c] =
            uint8_t((smooth * 3 + int(s >> 24)) >> 2);
      }
  return rgb;
}

uint64_t Fnv(const void* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

void U32(std::ofstream& f, uint32_t v) {
  const unsigned char b[4] = {
      static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
      static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
  f.write(reinterpret_cast<const char*>(b), 4);
}

}  // namespace

int main(int argc, char** argv) {
  std::string mmproj, image, synthetic, out_path;
  bool low = false;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--mmproj")
      mmproj = next();
    else if (k == "--image")
      image = next();
    else if (k == "--synthetic")
      synthetic = next();
    else if (k == "--low")
      low = true;
    else if (k == "--out")
      out_path = next();
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (mmproj.empty() || out_path.empty() ||
      image.empty() == synthetic.empty()) {
    std::fprintf(stderr,
                 "usage: inkling2_vision_dump --mmproj GGUF (--image FILE | "
                 "--synthetic WxH) [--low] --out FILE\n");
    return 2;
  }
  v::ImageU8 px;
  std::string source;
  if (!image.empty()) {
    std::ifstream f(image, std::ios::binary);
    if (!f) {
      std::fprintf(stderr, "cannot read %s\n", image.c_str());
      return 1;
    }
    const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                          std::istreambuf_iterator<char>());
    try {
      const gufo::core::Image decoded = gufo::core::DecodeImage(bytes);
      px.w = static_cast<int>(decoded.width);
      px.h = static_cast<int>(decoded.height);
      px.rgb = decoded.pixels;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "image decode failed: %s\n", e.what());
      return 1;
    }
    source = "image:" + image;
  } else {
    if (std::sscanf(synthetic.c_str(), "%dx%d", &px.w, &px.h) != 2 ||
        px.w <= 0 || px.h <= 0) {
      std::fprintf(stderr, "bad --synthetic %s\n", synthetic.c_str());
      return 2;
    }
    px.rgb = MakeImage(px.w, px.h);
    source = "synthetic:" + synthetic;
  }
  if (low)
    v::ShrinkToFit(&px, 512);

  v::VisionEncoder enc;
  std::string err;
  if (!enc.Load(mmproj, &err)) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  hipStream_t s = nullptr;
  if (hipStreamCreate(&s) != hipSuccess) {
    std::fprintf(stderr, "cannot create a stream\n");
    return 1;
  }
  v::VisionEncoder::Result r;
  if (!enc.Encode(px.rgb.data(), px.w, px.h, s, &r, &err)) {
    std::fprintf(stderr, "encode: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> rows(size_t(r.n_tokens) * r.dim);
  if (hipStreamSynchronize(s) != hipSuccess ||
      hipMemcpy(rows.data(), r.embd, rows.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    std::fprintf(stderr, "cannot read the rows\n");
    return 1;
  }
  (void)hipStreamDestroy(s);

  std::ofstream f(out_path, std::ios::binary);
  f.write("I2VD", 4);
  U32(f, 1);
  U32(f, static_cast<uint32_t>(source.size()));
  f.write(source.data(), static_cast<std::streamsize>(source.size()));
  U32(f, low ? 1 : 0);
  U32(f, static_cast<uint32_t>(px.w));
  U32(f, static_cast<uint32_t>(px.h));
  U32(f, static_cast<uint32_t>(r.n_tokens));
  U32(f, static_cast<uint32_t>(r.tok_w));
  U32(f, static_cast<uint32_t>(r.tok_h));
  U32(f, static_cast<uint32_t>(r.dim));
  f.write(reinterpret_cast<const char*>(px.rgb.data()),
          static_cast<std::streamsize>(px.rgb.size()));
  f.write(reinterpret_cast<const char*>(rows.data()),
          static_cast<std::streamsize>(rows.size() * sizeof(float)));
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
    return 1;
  }
  std::printf("%s%s: %dx%d, %d tokens (%dx%d), dim %d, hash %016llx\n",
              source.c_str(), low ? " (low)" : "", px.w, px.h, r.n_tokens,
              r.tok_w, r.tok_h, r.dim,
              static_cast<unsigned long long>(
                  Fnv(rows.data(), rows.size() * sizeof(float))));
  return 0;
}
