// Inkling 2 Mini vision encoder: kernels + host driver. MIT.
// Reference: llama.cpp tools/mtmd/models/inkling2v.cpp, mtmd-graph.cpp
// (build_vit, build_inp, resize_position_embeddings, build_rope_2d,
// build_patch_merge_permute) at e412c6f.
//
// rusty-gufo: Gufo v0.39.0's file up to its host part, the kernels verbatim.
// The host driver (VisionEncoder::Impl, from "---- host" on) and the includes
// it needed (mmproj_gguf.hpp, vision_encoder.hpp) are Rust
// (src/models/inkling2/src/vision); kernels/adapters_vision.hip includes this
// file once and launches the kernels of the driver's fast path with its
// grids. The kernels only Gufo's test-only exact mode launches (k_rope,
// k_attn, k_merge, k_q8_roundtrip, k_gemm_ref of other types) have no
// launcher.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "vision_image.hpp"

namespace gufo::models::inkling2::vision {
namespace {

constexpr int kT_F32 = 0, kT_F16 = 1, kT_Q8 = 8, kT_BF16 = 30;
constexpr int kEmbd = 1024, kHeads = 16, kHeadDim = 64, kFfn = 4096,
              kLayers = 23;
constexpr int kPosGrid = 32;  // learned position table is 32 x 32
constexpr int kPatchElems = kPatch * kPatch * 3;  // 1200

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));

enum Epi { kEpiStore = 0, kEpiGelu = 1, kEpiResScale = 2 };

__device__ __forceinline__ float gelu_erf(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// f32 -> f16 of a value first rounded to f32: the empty asm keeps the
// compiler from fusing the producing FMA into a single-rounding v_fma_mix.
__device__ __forceinline__ _Float16 to_h(float x) {
  asm("" : "+v"(x));
  return (_Float16)x;
}

// f16(a * b) rounded once, as the scaled f32 -> f16 conversion compiles
// (v_fma_mixlo_f16 a, b, -0).
__device__ __forceinline__ _Float16 mul_to_h(float a, float b) {
  uint32_t r;
  asm("v_fma_mixlo_f16 %0, %1, %2, neg(0)" : "=v"(r) : "v"(a), "v"(b));
  return __builtin_bit_cast(_Float16, uint16_t(r));
}

__device__ __forceinline__ float bf16_to_f(uint16_t u) {
  return __uint_as_float(uint32_t(u) << 16);
}

// One weight element (row = pointer to the start of the output row).
template<int WT>
__device__ __forceinline__ float load_w1(const uint8_t* row, int k) {
  if (WT == kT_F32)
    return reinterpret_cast<const float*>(row)[k];
  if (WT == kT_F16)
    return __half2float(reinterpret_cast<const __half*>(row)[k]);
  if (WT == kT_BF16)
    return bf16_to_f(reinterpret_cast<const uint16_t*>(row)[k]);
  const uint8_t* b = row + (k >> 5) * 34;
  return __half2float(*reinterpret_cast<const __half*>(b)) *
         float(reinterpret_cast<const int8_t*>(b + 2)[k & 31]);
}

__device__ __forceinline__ void epilogue(float v, int m, int n, int ldc,
                                         const float* bias, const float* ls,
                                         float* C, int epi) {
  if (bias)
    v += bias[n];
  if (epi == kEpiGelu)
    v = gelu_erf(v);
  float* c = C + size_t(m) * ldc + n;
  if (epi == kEpiResScale)
    *c += ls[n] * v;
  else
    *c = v;
}

// The value of lane ln of the other 16-lane half (ln ^ 16).
__device__ __forceinline__ float other_half(float v) {
  return __int_as_float(__builtin_amdgcn_permlanex16(
      0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return uint32_t(__builtin_amdgcn_permlanex16(0, int(v), 0x76543210,
                                               0xfedcba98, false, false));
}

__device__ __forceinline__ v16h
ld16h(const _Float16* p) {  // p must be 16-byte aligned
  typedef _Float16 v8h __attribute__((ext_vector_type(8)));
  const v8h a = *reinterpret_cast<const v8h*>(p),
            b = *reinterpret_cast<const v8h*>(p + 8);
  v16h r;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    r[i] = a[i];
    r[8 + i] = b[i];
  }
  return r;
}

// ---- WMMA GEMM: C[m][n] = epi( sum_k A[m][k] * W[n][k] + bias[n] ), A and W
// f16 rows (row strides multiples of 8 halves), FP32 accumulation by
// v_wmma_f32_16x16x16_f16 in ascending K16 order from zero. Block tile BM x BN
// staged through LDS in K32 steps (next step prefetched into registers);
// waves form a WM x WN grid, each owning (BM / WM) x (BN / WN) outputs. N must
// be a multiple of BN, K of 32; A rows past M read row M - 1 and are not
// stored. Fragments: A lane -> row ln, 16 consecutive k; B lane -> weight row
// ln; C: acc[i] = (row 2i + hi, col ln).
enum FastEpi { kFStore = 0, kFResScale = 1, kFGeluH = 2, kFQkv = 3 };

struct FastEpiArgs {
  const float* bias;  // [N] or null
  const float* ls;    // kFResScale
  float* C;           // kFStore / kFResScale (f32, row stride ldc)
  int ldc;
  _Float16* H;  // kFGeluH: f16 rows (stride ldc); kFQkv: Q rows (stride 1024)
  // kFQkv: Q (scaled by qscale), K and V^T (per column, keys contiguous,
  // stride ldvt), 2-D RoPE on Q and K from rope[pos][16] = (cos, sin).
  _Float16 *K16, *VT;
  int ldvt, gw;
  float qscale;
  const float2* rope;
};

// kFQkv epilogue for one 16-row tile of the wave: columns 0..1023 -> Q,
// 1024..2047 -> K (bias, 2-D RoPE, f16; Q also scaled by qscale), 2048.. ->
// V^T (bias, f16). The section is uniform per wave.
template<int TN>
__device__ __forceinline__ void qkv_epilogue(const v8f (&acc)[TN], int mrow,
                                             int ncol, int M, int lane,
                                             const FastEpiArgs& e) {
  const int ln = lane & 15, hi = lane >> 4;
  const int sec = ncol >> 10;  // 0 Q, 1 K, 2 V
#pragma unroll
  for (int tn = 0; tn < TN; tn++) {
    const int n = ncol + 16 * tn + ln, c = n & 1023;
    const float bn = e.bias[n];
    if (sec == 2) {
      // V^T: gather 8 consecutive rows per lane, one 16-byte store
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        v[i] = acc[tn][i] + bn;
      float r[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        r[j] = other_half(hi ? v[j] : v[4 + j]);
      typedef _Float16 v8h __attribute__((ext_vector_type(8)));
      v8h o;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        o[2 * j] = to_h(hi ? r[j] : v[j]);
        o[2 * j + 1] = to_h(hi ? v[4 + j] : r[j]);
      }
      if (mrow < M)  // rows up to ldvt (a multiple of 128) are masked
        *reinterpret_cast<v8h*>(e.VT + size_t(c) * e.ldvt + mrow + 8 * hi) = o;
      continue;
    }
    const int d = c & 63, half = d >> 5, i2 = (d & 31) >> 1;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int m = mrow + 2 * i + hi;
      const float x = acc[tn][i] + bn;
      const float px = __shfl_xor(x, 1);
      const int pw = m == 0 ? 0 : (m - 1) % e.gw + 1,
                ph = m == 0 ? 0 : (m - 1) / e.gw + 1;
      const float2 cs = e.rope[(half == 0 ? pw : ph) * 16 + i2];
      // k_rope's contraction: x0 cs - x1 sn = fma(x0, cs, -(x1 sn)),
      // x0 sn + x1 cs = fma(x1, cs, x0 sn)
      const float y = (d & 1) == 0 ? __builtin_fmaf(x, cs.x, -(px * cs.y))
                                   : __builtin_fmaf(x, cs.x, px * cs.y);
      if (m < M) {
        if (sec == 0)
          e.H[size_t(m) * kEmbd + c] = mul_to_h(y, e.qscale);
        else
          e.K16[size_t(m) * kEmbd + c] = to_h(y);
      }
    }
  }
}

template<int BM, int BN, int WM, int WN, int EPI>
__global__ void __launch_bounds__(WM * WN * 32)
    k_gemm_t(const _Float16* __restrict__ A, int lda,
             const _Float16* __restrict__ W, int ldw, int M, int K,
             FastEpiArgs ep) {
  constexpr int NT = WM * WN * 32, BK = 32, LDK = BK + 8, SEG = BK / 8;
  constexpr int TM = BM / WM / 16, TN = BN / WN / 16;
  constexpr int CA = BM * SEG / NT, CB = BN * SEG / NT;
  static_assert(CA * NT == BM * SEG && CB * NT == BN * SEG);
  __shared__ _Float16 sA[BM * LDK], sB[BN * LDK];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, ln = lane & 15;
  const int wm = wave / WN, wn = wave % WN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  // this thread's 16-byte chunks: rows tid / SEG + c * (NT / SEG), segment
  // tid % SEG
  const int lr = tid / SEG, lseg = (tid % SEG) * 8;
  const _Float16* ga = A + size_t(min(m0 + lr, M - 1)) * lda + lseg;
  const _Float16* gb = W + size_t(n0 + lr) * ldw + lseg;
  constexpr int RS = NT / SEG;  // rows per chunk step
  size_t astep[CA];
#pragma unroll
  for (int c = 0; c < CA; c++)
    astep[c] = size_t(min(m0 + lr + c * RS, M - 1) - min(m0 + lr, M - 1)) * lda;
  _Float16* sa = sA + lr * LDK + lseg;
  _Float16* sb = sB + lr * LDK + lseg;
  v4u ra[CA], rb[CB];
#pragma unroll
  for (int c = 0; c < CA; c++)
    ra[c] = *reinterpret_cast<const v4u*>(ga + astep[c]);
#pragma unroll
  for (int c = 0; c < CB; c++)
    rb[c] = *reinterpret_cast<const v4u*>(gb + size_t(c * RS) * ldw);
  v8f acc[TM][TN];
#pragma unroll
  for (int t = 0; t < TM; t++)
#pragma unroll
    for (int r = 0; r < TN; r++)
      acc[t][r] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  const _Float16* fa = sA + ((wm * TM) * 16 + ln) * LDK;
  const _Float16* fb = sB + ((wn * TN) * 16 + ln) * LDK;
  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int c = 0; c < CA; c++)
      *reinterpret_cast<v4u*>(sa + c * RS * LDK) = ra[c];
#pragma unroll
    for (int c = 0; c < CB; c++)
      *reinterpret_cast<v4u*>(sb + c * RS * LDK) = rb[c];
    __syncthreads();
    if (k0 + BK < K) {
#pragma unroll
      for (int c = 0; c < CA; c++)
        ra[c] = *reinterpret_cast<const v4u*>(ga + astep[c] + k0 + BK);
#pragma unroll
      for (int c = 0; c < CB; c++)
        rb[c] =
            *reinterpret_cast<const v4u*>(gb + size_t(c * RS) * ldw + k0 + BK);
    }
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      // A struct per fragment: clang 24 (ROCm 10.1) promotes a plain
      // two-fragment array to one <32 x half> vector and extracts each
      // fragment through i256, 16 extra VALU instructions per fragment.
      struct {
        v16h v;
      } b[TN];
#pragma unroll
      for (int r = 0; r < TN; r++)
        b[r].v = ld16h(fb + r * 16 * LDK + kk);
#pragma unroll
      for (int t = 0; t < TM; t++) {
        const v16h a = ld16h(fa + t * 16 * LDK + kk);
#pragma unroll
        for (int r = 0; r < TN; r++)
          acc[t][r] =
              __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[r].v, acc[t][r]);
      }
    }
    __syncthreads();
  }
  const int ncol = n0 + wn * TN * 16;
  if constexpr (EPI == kFQkv) {
#pragma unroll
    for (int t = 0; t < TM; t++)
      qkv_epilogue<TN>(acc[t], m0 + (wm * TM + t) * 16, ncol, M, lane, ep);
  } else {
    // per-column bias / layer scale, loaded once
    float bn[TN], sn[TN];
#pragma unroll
    for (int r = 0; r < TN; r++) {
      bn[r] = ep.bias ? ep.bias[ncol + 16 * r + ln] : 0.f;
      sn[r] = EPI == kFResScale ? ep.ls[ncol + 16 * r + ln] : 0.f;
    }
    const bool has_bias = ep.bias != nullptr;
    const int hi = lane >> 4;
#pragma unroll
    for (int t = 0; t < TM; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int m = m0 + (wm * TM + t) * 16 + 2 * i + hi;
        if (m >= M)
          continue;
#pragma unroll
        for (int r = 0; r < TN; r++) {
          const int n = ncol + 16 * r + ln;
          float v = acc[t][r][i];
          if (has_bias)
            v += bn[r];
          if constexpr (EPI == kFGeluH) {
            v = gelu_erf(v);
            ep.H[size_t(m) * ep.ldc + n] = to_h(v);
          } else if constexpr (EPI == kFResScale) {
            float* c = ep.C + size_t(m) * ep.ldc + n;
            *c += sn[r] * v;
          } else {
            ep.C[size_t(m) * ep.ldc + n] = v;
          }
        }
      }
  }
}

// ---- exact FP32 GEMM (64x64 tile, 16x16 threads, 4x4 each); any K, N, M
// ---------------------
template<int WT, int EPI>
__global__ void __launch_bounds__(256)
    k_gemm_ref(const float* __restrict__ A, int lda,
               const uint8_t* __restrict__ W, size_t rowbytes, int M, int N,
               int K, const float* __restrict__ bias,
               const float* __restrict__ ls, float* C, int ldc) {
  __shared__ float As[16][65], Ws[16][65];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += 16) {
    for (int q = 0; q < 4; q++) {
      const int idx = threadIdx.x + 256 * q, r = idx >> 4, kk = idx & 15,
                k = k0 + kk;
      As[kk][r] = (m0 + r < M && k < K) ? A[size_t(m0 + r) * lda + k] : 0.f;
      Ws[kk][r] = (n0 + r < N && k < K)
                      ? load_w1<WT>(W + size_t(n0 + r) * rowbytes, k)
                      : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        a[i] = As[kk][ty + 16 * i];
        b[i] = Ws[kk][tx + 16 * i];
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
          acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
      if (m < M && n < N)
        epilogue(acc[i][j], m, n, ldc, bias, ls, C, EPI);
    }
}

// ---- elementwise / small kernels
// ------------------------------------------------------------

// u8 image (w x h, RGB) -> patches [n_patch][1200] (c, y, x order = the
// patch_embd weight layout), with -1 padding (in 0..255 units, as mtmd does)
// and (v - mean*255) / (std*255) normalisation.
__global__ void k_patchify(const uint8_t* __restrict__ img, int w, int h,
                           int gw, int gh, const float* mean255,
                           const float* std255, float* __restrict__ P) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(gw) * gh * kPatchElems)
    return;
  const int p = int(idx / kPatchElems), e = int(idx % kPatchElems);
  const int c = e / (kPatch * kPatch), y = (e / kPatch) % kPatch,
            x = e % kPatch;
  const int X = (p % gw) * kPatch + x, Y = (p / gw) * kPatch + y;
  const float raw =
      (X < w && Y < h) ? float(img[(size_t(Y) * w + X) * 3 + c]) : -1.0f;
  P[idx] = (raw - mean255[c]) / std255[c];
}

// X[0] = class_embd + class_pos_embd; X[1 + p] = E[p] + bilinear(pos_table,
// 32x32 -> gh x gw, align_corners = false)[p]   (ggml_interpolate semantics,
// see ops.cpp upscale_f32).
__global__ void k_embed(const float* __restrict__ E,
                        const float* __restrict__ cls,
                        const float* __restrict__ cls_pos,
                        const float* __restrict__ pos, int gw, int gh,
                        float* __restrict__ X) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int n_pos = gw * gh + 1;
  if (idx >= size_t(n_pos) * kEmbd)
    return;
  const int r = int(idx / kEmbd), e = int(idx % kEmbd);
  if (r == 0) {
    X[idx] = cls[e] + cls_pos[e];
    return;
  }
  const int p = r - 1, px = p % gw, py = p / gw;
  const float sfx = float(gw) / kPosGrid, sfy = float(gh) / kPosGrid;
  const float fx = (float(px) + 0.5f) / sfx - 0.5f,
              fy = (float(py) + 0.5f) / sfy - 0.5f;
  int x0 = int(floorf(fx)), x1 = x0 + 1, y0 = int(floorf(fy)), y1 = y0 + 1;
  x0 = max(0, min(x0, kPosGrid - 1));
  x1 = max(0, min(x1, kPosGrid - 1));
  y0 = max(0, min(y0, kPosGrid - 1));
  y1 = max(0, min(y1, kPosGrid - 1));
  const float dx = fmaxf(0.f, fminf(fx - float(x0), 1.f)),
              dy = fmaxf(0.f, fminf(fy - float(y0), 1.f));
  const float a = pos[size_t(y0 * kPosGrid + x0) * kEmbd + e],
              b = pos[size_t(y0 * kPosGrid + x1) * kEmbd + e];
  const float c = pos[size_t(y1 * kPosGrid + x0) * kEmbd + e],
              d = pos[size_t(y1 * kPosGrid + x1) * kEmbd + e];
  X[idx] =
      E[size_t(p) * kEmbd + e] + (a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) +
                                  c * (1 - dx) * dy + d * dx * dy);
}

// LayerNorm over rows of 1024 (in-place safe: every element is read before any
// is written).
template<typename T>
__global__ void __launch_bounds__(256)
    k_layernorm(const float* x, const float* __restrict__ w,
                const float* __restrict__ b, T* y, int ldy, float eps) {
  __shared__ float red[8];
  const size_t row = size_t(blockIdx.x) * kEmbd;
  float v[4], s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    v[i] = x[row + threadIdx.x + 256 * i];
    s += v[i];
  }
  auto bsum = [&](float t) {
    for (int o = 16; o; o >>= 1)
      t += __shfl_xor(t, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
      red[threadIdx.x >> 5] = t;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < 8; i++)
      r += red[i];
    return r;
  };
  const float mean = bsum(s) / kEmbd;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float d = v[i] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(bsum(q) / kEmbd + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int e = threadIdx.x + 256 * i;
    float r = (v[i] - mean) * rstd * w[e] + b[e];
    asm("" : "+v"(r));  // round to f32 first (no v_fma_mix for f16 rows)
    y[size_t(blockIdx.x) * ldy + e] = T(r);
  }
}

// 2-D axial RoPE on Q and K [n_pos][1024]: per head, dims 0..31 rotate with
// pos_w (adjacent pairs (2i, 2i+1), theta^(-2i/32)), dims 32..63 with pos_h.
// CLS is (0, 0); patch p is (x + 1, y + 1).
__global__ void k_rope(float* __restrict__ Q, float* __restrict__ K, int gw,
                       int n_pos, float theta) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(n_pos) * kHeads * 32)
    return;
  const int pr = int(idx & 31), head = int((idx >> 5) % kHeads),
            t = int(idx / (32 * kHeads));
  const int half = pr >> 4, i = pr & 15;
  const int pw = t == 0 ? 0 : (t - 1) % gw + 1,
            ph = t == 0 ? 0 : (t - 1) / gw + 1;
  const float pos = float(half == 0 ? pw : ph);
  const float ang = pos * powf(theta, -float(2 * i) / 32.0f);
  float sn, cs;
  sincosf(ang, &sn, &cs);
  const size_t o = size_t(t) * kEmbd + head * kHeadDim + half * 32 + 2 * i;
  float x0 = Q[o], x1 = Q[o + 1];
  Q[o] = x0 * cs - x1 * sn;
  Q[o + 1] = x0 * sn + x1 * cs;
  x0 = K[o];
  x1 = K[o + 1];
  K[o] = x0 * cs - x1 * sn;
  K[o + 1] = x0 * sn + x1 * cs;
}

// Full (non-causal) attention, online softmax. Block = one head x 64 queries
// (thread = query); K/V tiles of 32 keys staged in LDS (broadcast reads).
__global__ void __launch_bounds__(64)
    k_attn(const float* __restrict__ Q, const float* __restrict__ K,
           const float* __restrict__ V, float* __restrict__ O, int n,
           float scale) {
  __shared__ float4 Ks[32][16], Vs[32][16];
  const int head = blockIdx.y, q = blockIdx.x * 64 + threadIdx.x;
  const bool live = q < n;
  float qv[kHeadDim], acc[kHeadDim];
  const float qs = scale * 1.4426950408889634f;
#pragma unroll
  for (int d = 0; d < kHeadDim; d++) {
    qv[d] = live ? Q[size_t(q) * kEmbd + head * kHeadDim + d] * qs : 0.f;
    acc[d] = 0.f;
  }
  float mrun = -INFINITY, lrun = 0.f;
  for (int k0 = 0; k0 < n; k0 += 32) {
    const int nk = min(32, n - k0);
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * 16; i += 64) {
      const int j = i >> 4, c = i & 15;
      float4 kk = make_float4(0, 0, 0, 0), vv = kk;
      if (j < nk) {
        const size_t o = size_t(k0 + j) * kEmbd + head * kHeadDim + c * 4;
        kk = *reinterpret_cast<const float4*>(K + o);
        vv = *reinterpret_cast<const float4*>(V + o);
      }
      Ks[j][c] = kk;
      Vs[j][c] = vv;
    }
    __syncthreads();
    float s[32], tmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      float a = 0.f;
#pragma unroll
      for (int c = 0; c < 16; c++) {
        const float4 kk = Ks[j][c];
        a += qv[4 * c] * kk.x + qv[4 * c + 1] * kk.y + qv[4 * c + 2] * kk.z +
             qv[4 * c + 3] * kk.w;
      }
      a = j < nk ? a : -INFINITY;
      s[j] = a;
      tmax = fmaxf(tmax, a);
    }
    const float mnew = fmaxf(mrun, tmax), corr = exp2f(mrun - mnew);
    lrun *= corr;
#pragma unroll
    for (int d = 0; d < kHeadDim; d++)
      acc[d] *= corr;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      const float p = exp2f(s[j] - mnew);
      lrun += p;
#pragma unroll
      for (int c = 0; c < 16; c++) {
        const float4 vv = Vs[j][c];
        acc[4 * c] += p * vv.x;
        acc[4 * c + 1] += p * vv.y;
        acc[4 * c + 2] += p * vv.z;
        acc[4 * c + 3] += p * vv.w;
      }
    }
    mrun = mnew;
  }
  if (live) {
    const float inv = 1.f / lrun;
#pragma unroll
    for (int d = 0; d < kHeadDim; d++)
      O[size_t(q) * kEmbd + head * kHeadDim + d] = acc[d] * inv;
  }
}

// cos/sin of the 2-D RoPE angles: rope[pos][i] = (cos, sin)(pos *
// theta^(-2i/32)), the same expressions as k_rope.
__global__ void k_rope_table(float2* __restrict__ rope, int n_pos_max,
                             float theta) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_pos_max * 16)
    return;
  const int i = idx & 15;
  const float pos = float(idx >> 4);
  const float ang = pos * powf(theta, -float(2 * i) / 32.0f);
  float sn, cs;
  sincosf(ang, &sn, &cs);
  rope[idx] = make_float2(cs, sn);
}

// One 64-key step of the transposed flash attention below for the wave's 16
// queries: Ks = 64 keys x 64 dims (row stride 72), Vt = 64 dims x 64 keys (row
// stride LDV), lim = keys left from this step (masked when < 64).
template<int LDV>
__device__ __forceinline__ void attn_step(const v16h (&qf)[4],
                                          const _Float16* Ks,
                                          const _Float16* Vt, float& m,
                                          float (&l)[8], v8f (&oacc)[4],
                                          int lim, int ln, int hi) {
  constexpr int LD = 72;
  // S^T = K Q^T: s[j][i] = S[query ln][key 16 j + 2 i + hi], K16 order
  v8f s[4];
#pragma unroll
  for (int j = 0; j < 4; j++)
    s[j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int kk = 0; kk < 4; kk++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const v16h kb = ld16h(&Ks[(j * 16 + ln) * LD + kk * 16]);
      s[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, qf[kk], s[j]);
    }
  if (lim < 64) {
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int i = 0; i < 8; i++)
        if (j * 16 + 2 * i + hi >= lim)
          s[j][i] = -INFINITY;
  }
  float mx = -INFINITY, mn = INFINITY;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      mx = fmaxf(mx, s[j][i]);
      mn = fminf(mn, s[j][i]);
    }
  const float mnew = fmaxf(m, fmaxf(mx, other_half(mx)));
  const float carg = m - mnew;
  const bool slow =
      __builtin_amdgcn_ballot_w32((mn - mnew < -126.f) |
                                  ((carg < -126.f) & (carg != -INFINITY))) != 0;
  float corr;
  auto step = [&](auto exp_fn) {
    corr = exp_fn(carg);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float ps = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float p = exp_fn(s[j][i] - mnew);
        ps += p;
        s[j][i] = p;
      }
      l[i] = l[i] * corr + ps;
    }
  };
  if (slow)
    step([](float x) { return exp2f(x); });
  else
    step([](float x) { return __builtin_amdgcn_exp2f(x); });
  m = mnew;
  // P^T as f16 pairs: ph[j][u] = keys 16 j + 2 (2u) + hi, 16 j + 2 (2u+1) + hi
  uint32_t ph[4][4];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const _Float16 lo = (_Float16)s[j][2 * u], h2 = (_Float16)s[j][2 * u + 1];
      ph[j][u] = uint32_t(__builtin_bit_cast(uint16_t, lo)) |
                 (uint32_t(__builtin_bit_cast(uint16_t, h2)) << 16);
    }
  // O *= corr; multiplying by exactly 1 changes nothing
  if (__builtin_amdgcn_ballot_w32(corr != 1.f) != 0) {
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int i = 0; i < 8; i++)
        oacc[t][i] *= corr;
  }
  // O^T += V^T P^T: the B fragment of query ln is keys kk*16 + 0..15, i.e. this
  // lane's keys 2i + hi interleaved with the other half's. Keys 4u..4u+3 =
  // (even.lo, odd.lo), (even.hi, odd.hi) from one v_perm_b32 each (own bytes
  // 4..7, other half's 0..3; the selector depends on hi).
  const uint32_t sel0 = hi ? 0x05040100u : 0x01000504u,
                 sel1 = hi ? 0x07060302u : 0x03020706u;
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    uint32_t w[8];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint32_t own = ph[kk][u], oth = other_half(own);
      w[2 * u] = __builtin_amdgcn_perm(own, oth, sel0);
      w[2 * u + 1] = __builtin_amdgcn_perm(own, oth, sel1);
    }
    const v16h pb = __builtin_bit_cast(v16h, w);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const v16h va = ld16h(&Vt[(t * 16 + ln) * LDV + kk * 16]);
      oacc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, pb, oacc[t]);
    }
  }
}

// WMMA flash attention, transposed. Q is pre-scaled by (1/8) * log2(e); K is
// [key][1024] and V^T [1024][keys] (row stride ldvt, a multiple of 128), all
// f16. Block = 8 waves of 16 queries; 128-key tiles are staged in LDS (K as
// [key][d], V^T as [d][key]; the next tile is prefetched into registers) and
// consumed in two 64-key softmax steps. Each step computes S^T = K Q^T and
// O^T += V^T P^T: v_wmma_f32_16x16x16_f16 is exactly symmetric in its
// operands (wmma(B, A, C^T) == wmma(A, B, C)^T, checked bitwise on gfx1151),
// so every value equals the row-major kernel's (S = Q K^T in K16 order, P =
// f16(exp2(S - m)), O += P V per 64 keys), while a lane owns one query: lane
// (ln, hi) holds query ln and keys / dims 2i + hi of each 16-block. The
// softmax state keeps that kernel's arithmetic: one running max per query,
// the sum as 16 per-(key mod 16) partials (l = l * corr + the lane's 4 keys of
// the step) reduced by the same pairwise tree at the end, O *= corr before
// P V. exp2f lowers to v_exp_f32 with an x + 64 / ldexp(-64) fix-up for
// arguments below -126; when no argument in the wave is a finite value below
// -126 it is skipped (same value; masked keys give exp2(-inf) = 0 either
// way). Keys past n are zero in LDS and masked to -inf. O rows are f16
// (stride ldo).
__global__ void __launch_bounds__(256)
    k_attn_h(const _Float16* __restrict__ Q, const _Float16* __restrict__ K,
             const _Float16* __restrict__ VT, int ldvt,
             _Float16* __restrict__ O, int ldo, int n) {
  constexpr int LD = 72, NT = 256, KT = 128, LDV = KT + 8;
  __shared__ _Float16 Ks[KT * LD], Vt[64 * LDV];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, ln = lane & 15,
            hi = lane >> 4;
  const int head = blockIdx.y, q0 = blockIdx.x * 128 + wave * 16;
  v16h qf[4];
  {
    const _Float16* qp =
        Q + size_t(min(q0 + ln, n - 1)) * kEmbd + head * kHeadDim;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
      qf[kk] = ld16h(qp + kk * 16);
  }
  v8f oacc[4];
#pragma unroll
  for (int t = 0; t < 4; t++)
    oacc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  float m = -INFINITY, l[8];
#pragma unroll
  for (int i = 0; i < 8; i++)
    l[i] = 0.f;
  const _Float16* kbase = K + head * kHeadDim;
  const _Float16* vbase = VT + size_t(head) * kHeadDim * ldvt;
  // thread chunk c = tid + i NT: K row c / 8, halves 8 (c % 8); V^T row
  // c / 16, keys 8 (c % 16)
  constexpr int CH = KT * 8 / NT, VS = KT / 8;
  v4u kr[CH], vr[CH];
  auto gload = [&](int k0) {
#pragma unroll
    for (int i = 0; i < CH; i++) {
      const int c = tid + i * NT;
      kr[i] = *reinterpret_cast<const v4u*>(
          kbase + size_t(min(k0 + (c >> 3), n - 1)) * kEmbd + (c & 7) * 8);
      vr[i] = *reinterpret_cast<const v4u*>(vbase + size_t(c / VS) * ldvt + k0 +
                                            (c % VS) * 8);
    }
  };
  gload(0);
  for (int k0 = 0; k0 < n; k0 += KT) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < CH; i++) {
      const int c = tid + i * NT;
      const int krow = c >> 3, kseg = (c & 7) * 8, vrow = c / VS,
                key = (c % VS) * 8;
      v4u kv = kr[i], vv = vr[i];
      if (k0 + KT > n) {  // keys past n are zero
        if (k0 + krow >= n)
          kv = (v4u){0, 0, 0, 0};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          if (k0 + key + 2 * e >= n)
            vv[e] &= 0xffff0000u;
          if (k0 + key + 2 * e + 1 >= n)
            vv[e] &= 0x0000ffffu;
        }
      }
      *reinterpret_cast<v4u*>(&Ks[krow * LD + kseg]) = kv;
      *reinterpret_cast<v4u*>(&Vt[vrow * LDV + key]) = vv;
    }
    __syncthreads();
    if (k0 + KT < n)
      gload(k0 + KT);
    attn_step<LDV>(qf, Ks, Vt, m, l, oacc, n - k0, ln, hi);
    if (k0 + 64 < n)
      attn_step<LDV>(qf, Ks + 64 * LD, Vt + 64, m, l, oacc, n - k0 - 64, ln,
                     hi);
  }
  // the row kernel's xor tree over the 16 partials (lanes 2i + hi):
  // ((l0 + l1) + (l2 + l3)) + ... in pairs
  float s1[8];
#pragma unroll
  for (int i = 0; i < 8; i++)
    s1[i] = l[i] + other_half(l[i]);
  const float s2[4] = {s1[0] + s1[1], s1[2] + s1[3], s1[4] + s1[5],
                       s1[6] + s1[7]};
  const float s3[2] = {s2[0] + s2[1], s2[2] + s2[3]};
  const float inv = 1.f / (s3[0] + s3[1]);
  const int q = q0 + ln;
  // O^T rows 2i + hi -> 8 consecutive dims per lane: the even half writes
  // dims 0..7 of each 16-block, the odd half 8..15
#pragma unroll
  for (int t = 0; t < 4; t++) {
    float x[8], r[4];
#pragma unroll
    for (int i = 0; i < 8; i++)
      x[i] = oacc[t][i] * inv;
#pragma unroll
    for (int u = 0; u < 4; u++)
      r[u] = other_half(hi ? x[u] : x[4 + u]);
    typedef _Float16 v8h __attribute__((ext_vector_type(8)));
    v8h o;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      o[2 * u] = to_h(hi ? r[u] : x[u]);
      o[2 * u + 1] = to_h(hi ? x[4 + u] : r[u]);
    }
    if (q < n)
      *reinterpret_cast<v8h*>(O + size_t(q) * ldo + head * kHeadDim + t * 16 +
                              8 * hi) = o;
  }
}

// X rows 1.. (patches, raster) -> M[token (i, j)][(dh, dw, e)] = patch (2i +
// dh, 2j + dw)
// (== ggml build_patch_merge_permute; tokens in raster order of the merged
// grid).
__global__ void k_merge(const float* __restrict__ X, int gw, int tw,
                        float* __restrict__ M, size_t total) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int tok = int(idx / (4 * kEmbd)), f = int(idx % (4 * kEmbd));
  const int dh = f / (2 * kEmbd), dw = (f / kEmbd) & 1, e = f % kEmbd;
  const int ti = tok / tw, tj = tok % tw;
  const int p = (2 * ti + dh) * gw + (2 * tj + dw);
  M[idx] = X[size_t(1 + p) * kEmbd + e];
}

// k_merge writing f16 rows (stride ldm) for the projector GEMM.
__global__ void k_merge_h(const float* __restrict__ X, int gw, int tw,
                          _Float16* __restrict__ M, int ldm, size_t total) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int tok = int(idx / (4 * kEmbd)), f = int(idx % (4 * kEmbd));
  const int dh = f / (2 * kEmbd), dw = (f / kEmbd) & 1, e = f % kEmbd;
  const int ti = tok / tw, tj = tok % tw;
  const int p = (2 * ti + dh) * gw + (2 * tj + dw);
  M[size_t(tok) * ldm + f] = (_Float16)X[size_t(1 + p) * kEmbd + e];
}

// Test aid: x -> Q8_0 -> x per 32-block (d = fp16(amax/127), q = round(x/d)),
// as ggml's quantize_row_q8_0.
__global__ void k_q8_roundtrip(const float* __restrict__ x,
                               float* __restrict__ y, size_t n_blocks) {
  const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_blocks)
    return;
  const float* p = x + b * 32;
  float amax = 0.f;
  for (int i = 0; i < 32; i++)
    amax = fmaxf(amax, fabsf(p[i]));
  const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
  const float dh = __half2float(__float2half(d));
  for (int i = 0; i < 32; i++)
    y[b * 32 + i] = roundf(p[i] * id) * dh;
}

}  // namespace
}  // namespace gufo::models::inkling2::vision
