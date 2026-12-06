// Wave 7 Onda 2B (Frente GPU / SPIR-V XeniOS + Kiwi360 BSD + TBDR / MemExport)
// native unit & source-contract test suite.
//
// Compile (Windows / WSL2):
//   g++ -std=c++20 -O1 -Wall -Wextra -Werror -Wno-attributes -mssse3
//       -I emulator-core/src/main/cpp/xenia/src
//       emulator-core/src/test/cpp/wave7_onda2b_gpu_spirv_test.cc
//       -o wave7_onda2b_gpu_spirv_test
//   ./wave7_onda2b_gpu_spirv_test [repo_root]

#include "xenia/gpu/gpu_spirv_wave7_helpers.h"

#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace xe::gpu::wave7_spirv;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                    \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n", __FILE__,      \
                   __LINE__, #cond);                                         \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                      \
  do {                                                                       \
    const auto _va = (a);                                                    \
    const auto _vb = (b);                                                    \
    if (!(_va == _vb)) {                                                     \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s, %s)\n", __FILE__,    \
                   __LINE__, #a, #b);                                        \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

uint32_t FloatToBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

float BitsToFloat(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Exact infinite-precision reference for float32 RTZ addition of two floats
// using Knuth's TwoSum in double (double(a) + double(b) == s + e exactly in
// real arithmetic for all finite float32 pairs).
float ReferenceAddRtzFloat32(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const double da = double(a);
  const double db = double(b);
  const double s = da + db;
  if (std::isnan(s)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return float(s);
  }
  const double v = s - da;
  const double e = (da - (s - v)) + (db - v);
  if (s > double(FLT_MAX) || (s == double(FLT_MAX) && e > 0.0)) {
    return FLT_MAX;
  }
  if (s < -double(FLT_MAX) || (s == -double(FLT_MAX) && e < 0.0)) {
    return -FLT_MAX;
  }
  float f = float(s);
  const double df = double(f);
  const bool rounded_away =
      (f > 0.0f && (s < df || (s == df && e < 0.0))) ||
      (f < 0.0f && (s > df || (s == df && e > 0.0)));
  if (rounded_away) {
    f = std::nextafter(f, 0.0f);
  }
  return f;
}

// -----------------------------------------------------------------------------
// 1. SPIR-V RTZ gate + XeniOS b31514fbff / XenDroid a624d3d43 float model
// -----------------------------------------------------------------------------
void TestRtzGatingAndCheaperAluAdd() {
  // HW RTZ is always enabled when available, even when SW RTZ emulation is off
  // and the instruction is not rounding-sensitive.
  EXPECT_TRUE(ShouldRoundTowardZero(true, true, false, false, true, false,
                                    false));
  EXPECT_TRUE(
      ShouldRoundTowardZeroInHardware(true, true, false, false, true));

  // SW RTZ requires BOTH rounding_sensitive AND sw_rtz_emulation.
  EXPECT_TRUE(ShouldRoundTowardZero(true, true, false, false, false, true,
                                    true));
  EXPECT_FALSE(ShouldRoundTowardZero(true, true, false, false, false, true,
                                     false));
  EXPECT_FALSE(ShouldRoundTowardZero(true, true, false, false, false, false,
                                     true));
  EXPECT_FALSE(
      ShouldRoundTowardZeroInHardware(true, true, false, false, false));

  // Pixel shader / relaxed math / float contraction / cvar-off disable RTZ.
  EXPECT_FALSE(
      ShouldRoundTowardZero(false, true, false, false, true, true, true));
  EXPECT_FALSE(
      ShouldRoundTowardZero(true, false, false, false, true, true, true));
  EXPECT_FALSE(
      ShouldRoundTowardZero(true, true, true, false, true, true, true));
  EXPECT_FALSE(
      ShouldRoundTowardZero(true, true, false, true, true, true, true));

  // StepTowardZero edge cases (a624d3d43 float-only invariant).
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(0.0f, true)),
            FloatToBits(0.0f));
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(-0.0f, true)),
            FloatToBits(-0.0f));
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(
                std::numeric_limits<float>::infinity(), true)),
            FloatToBits(FLT_MAX));
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(
                -std::numeric_limits<float>::infinity(), true)),
            FloatToBits(-FLT_MAX));
  EXPECT_TRUE(std::isinf(StepTowardZeroFloat32Model(
      std::numeric_limits<float>::infinity(), false)));
  EXPECT_TRUE(std::isnan(StepTowardZeroFloat32Model(
      std::numeric_limits<float>::quiet_NaN(), false)));
  // Every power-of-two normal steps down by exactly 1 ULP toward zero.
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(1.0f, true)),
            FloatToBits(std::nextafter(1.0f, 0.0f)));
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(-1.0f, true)),
            FloatToBits(std::nextafter(-1.0f, 0.0f)));
  EXPECT_EQ(FloatToBits(StepTowardZeroFloat32Model(1.5f, true)),
            FloatToBits(std::nextafter(1.5f, 0.0f)));

  // Directed AluAdd RTZ test vectors.
  const std::pair<float, float> kEdgePairs[] = {
      {1.0f, 0x1.0p-24f},        // tie-to-even rounds down (exact+half -> 1.0)
      {1.0f, 0x1.8p-24f},        // RN rounds up -> must step back to 1.0
      {1.0f + 0x1.0p-23f, 0x1.0p-24f},  // tie-to-even rounds UP -> must step
      {-1.0f, -0x1.8p-24f},      // negative RN away from zero -> step to -1.0
      {-1.0f - 0x1.0p-23f, -0x1.0p-24f},
      {1.0f, -0x1.0p-25f},       // cancellation rounding away from zero
      {-1.0f, 0x1.0p-25f},
      {1.0f, -0x1.8p-24f},
      {0.0f, 0.0f},
      {-0.0f, -0.0f},
      {1234.5f, 0.0001220703125f},
      {FLT_MAX, FLT_MAX * 0x1.0p-24f},    // finite overflow -> +FLT_MAX
      {-FLT_MAX, -FLT_MAX * 0x1.0p-24f},  // finite overflow -> -FLT_MAX
      {std::numeric_limits<float>::infinity(), 1.0f},
      {-std::numeric_limits<float>::infinity(), -1.0f},
  };
  for (const auto& [a, b] : kEdgePairs) {
    const float got = AluAddRtzCheaperModel(a, b);
    const float ref = ReferenceAddRtzFloat32(a, b);
    if (std::isnan(ref)) {
      EXPECT_TRUE(std::isnan(got));
    } else if (ref == 0.0f) {
      EXPECT_EQ(got, 0.0f);
    } else {
      EXPECT_EQ(FloatToBits(got), FloatToBits(ref));
    }
  }
  EXPECT_TRUE(std::isnan(
      AluAddRtzCheaperModel(std::numeric_limits<float>::quiet_NaN(), 1.0f)));
  EXPECT_TRUE(std::isnan(AluAddRtzCheaperModel(
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity())));

  // Deterministic pseudo-random sweep over 10,000 normal float32 pairs.
  uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
  auto next_normal_f32 = [&]() -> float {
    rng = rng * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    const uint32_t sign = uint32_t((rng >> 63) & 1u) << 31;
    // Keep exponent in [30, 220] so sum/diff remain well within normal range
    // (avoiding subnormal flush differences on host vs Xenos FTZ).
    const uint32_t exp = 30u + uint32_t((rng >> 32) % 190u);
    const uint32_t mant = uint32_t(rng & 0x7FFFFFu);
    return BitsToFloat(sign | (exp << 23) | mant);
  };
  for (int i = 0; i < 10000; ++i) {
    const float a = next_normal_f32();
    const float b = next_normal_f32();
    // Skip exact cancellation near subnormal range where host has subnormals.
    const double exact = double(a) + double(b);
    if (exact != 0.0 && std::fabs(exact) < 1e-30) {
      continue;
    }
    const float got = AluAddRtzCheaperModel(a, b);
    const float ref = ReferenceAddRtzFloat32(a, b);
    if (ref == 0.0f) {
      EXPECT_EQ(got, 0.0f);
    } else {
      EXPECT_EQ(FloatToBits(got), FloatToBits(ref));
    }
  }
}

// -----------------------------------------------------------------------------
// 2. SPIR-V Structured Forward Control Flow detector (Kiwi360 BSD)
// -----------------------------------------------------------------------------
void TestStructuredForwardControlFlowDetector() {
  // Empty / straight-line CFG.
  EXPECT_TRUE(IsForwardOnlyControlFlowGraph(nullptr, 0));

  // Forward conditional jump.
  {
    const ControlFlowNodeInfo nodes[] = {
        {0, ControlFlowEdgeKind::kOther, 0},
        {1, ControlFlowEdgeKind::kCondJmp, 3},
        {2, ControlFlowEdgeKind::kOther, 0},
        {3, ControlFlowEdgeKind::kOther, 0},
    };
    EXPECT_TRUE(IsForwardOnlyControlFlowGraph(nodes, 4));
  }

  // Properly nested loops + forward break out of inner loop + forward skip
  // inside loop.
  {
    const ControlFlowNodeInfo nodes[] = {
        {0, ControlFlowEdgeKind::kLoopStart, 9},   // skip -> 9
        {1, ControlFlowEdgeKind::kLoopStart, 6},   // skip -> 6
        {2, ControlFlowEdgeKind::kCondJmp, 4},     // inside inner loop
        {3, ControlFlowEdgeKind::kCondJmp, 7},     // break out of inner loop
        {4, ControlFlowEdgeKind::kOther, 0},
        {5, ControlFlowEdgeKind::kLoopEnd, 2},     // body -> 1+1 = 2, skip = 5+1 = 6
        {6, ControlFlowEdgeKind::kOther, 0},
        {7, ControlFlowEdgeKind::kOther, 0},
        {8, ControlFlowEdgeKind::kLoopEnd, 1},     // body -> 0+1 = 1, skip = 8+1 = 9
        {9, ControlFlowEdgeKind::kOther, 0},
    };
    EXPECT_TRUE(IsForwardOnlyControlFlowGraph(nodes, 10));
  }

  // Calls and returns are rejected.
  {
    const ControlFlowNodeInfo call_nodes[] = {
        {0, ControlFlowEdgeKind::kCondCall, 2},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(call_nodes, 1));
    const ControlFlowNodeInfo ret_nodes[] = {
        {0, ControlFlowEdgeKind::kReturn, 0},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(ret_nodes, 1));
  }

  // Backward jump and self-jump are rejected.
  {
    const ControlFlowNodeInfo back_nodes[] = {
        {0, ControlFlowEdgeKind::kOther, 0},
        {1, ControlFlowEdgeKind::kCondJmp, 0},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(back_nodes, 2));
    const ControlFlowNodeInfo self_nodes[] = {
        {2, ControlFlowEdgeKind::kCondJmp, 2},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(self_nodes, 1));
  }

  // Jump from outside into a loop body is rejected (irreducible entry).
  {
    const ControlFlowNodeInfo enter_loop[] = {
        {0, ControlFlowEdgeKind::kCondJmp, 2},
        {1, ControlFlowEdgeKind::kLoopStart, 4},
        {2, ControlFlowEdgeKind::kOther, 0},
        {3, ControlFlowEdgeKind::kLoopEnd, 2},
        {4, ControlFlowEdgeKind::kOther, 0},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(enter_loop, 5));
  }

  // Unclosed loop / unmatched loop end / malformed skip or body addresses.
  {
    const ControlFlowNodeInfo unclosed[] = {
        {0, ControlFlowEdgeKind::kLoopStart, 3},
        {1, ControlFlowEdgeKind::kOther, 0},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(unclosed, 2));

    const ControlFlowNodeInfo unmatched_end[] = {
        {0, ControlFlowEdgeKind::kLoopEnd, 1},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(unmatched_end, 1));

    const ControlFlowNodeInfo empty_loop[] = {
        {0, ControlFlowEdgeKind::kLoopStart, 1},
        {1, ControlFlowEdgeKind::kLoopEnd, 1},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(empty_loop, 2));

    const ControlFlowNodeInfo bad_skip[] = {
        {0, ControlFlowEdgeKind::kLoopStart, 5},  // != 2+1
        {1, ControlFlowEdgeKind::kOther, 0},
        {2, ControlFlowEdgeKind::kLoopEnd, 1},
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(bad_skip, 3));

    const ControlFlowNodeInfo bad_body[] = {
        {0, ControlFlowEdgeKind::kLoopStart, 3},
        {1, ControlFlowEdgeKind::kOther, 0},
        {2, ControlFlowEdgeKind::kLoopEnd, 2},  // != 0+1
    };
    EXPECT_FALSE(IsForwardOnlyControlFlowGraph(bad_body, 3));
  }
}

// -----------------------------------------------------------------------------
// 3. Host RT 7e3 clamp flag bits (Kiwi360 BSD)
// -----------------------------------------------------------------------------
void Test7e3ClampFlagMask() {
  constexpr uint32_t kFmt8888 = 0;
  constexpr uint32_t kFmt7e3 = 3;
  constexpr uint32_t kFmt7e3As16 = 12;
  constexpr uint32_t kFlagBit0 = 1u << 25;

  const uint32_t fmts[4] = {kFmt7e3, kFmt8888, kFmt7e3As16, kFmt8888};
  // Disabled under FSI or when cvar is off.
  EXPECT_EQ(Compute7e3ClampFlagMask(true, true, fmts, kFmt7e3, kFmt7e3As16,
                                    kFlagBit0),
            0u);
  EXPECT_EQ(Compute7e3ClampFlagMask(false, false, fmts, kFmt7e3, kFmt7e3As16,
                                    kFlagBit0),
            0u);
  // Active on host RT path when cvar is on: slots 0 and 2 match.
  EXPECT_EQ(Compute7e3ClampFlagMask(false, true, fmts, kFmt7e3, kFmt7e3As16,
                                    kFlagBit0),
            (kFlagBit0 << 0) | (kFlagBit0 << 2));

  const uint32_t all_7e3[4] = {kFmt7e3, kFmt7e3As16, kFmt7e3, kFmt7e3As16};
  EXPECT_EQ(Compute7e3ClampFlagMask(false, true, all_7e3, kFmt7e3, kFmt7e3As16,
                                    kFlagBit0),
            0xFu << 25);
}

// -----------------------------------------------------------------------------
// 5a. PS-only memexport await policy (has207/xenia-edge @ a7c39fa7d9)
// -----------------------------------------------------------------------------
void TestMemexportStageAwaited() {
  // Default: pixel=true, vertex=false (selects stages only; sync vs async
  // held-signal policy is governed separately by memexport_await_fences).
  EXPECT_TRUE(IsMemexportStageAwaited(false, true, true, false));
  EXPECT_FALSE(IsMemexportStageAwaited(true, false, true, false));
  EXPECT_TRUE(IsMemexportStageAwaited(true, true, true, false));
  EXPECT_FALSE(IsMemexportStageAwaited(false, false, true, false));

  // Explicit vertex await enabled, pixel disabled.
  EXPECT_TRUE(IsMemexportStageAwaited(true, false, false, true));
  EXPECT_FALSE(IsMemexportStageAwaited(false, true, false, true));

  // Both enabled / both disabled.
  EXPECT_TRUE(IsMemexportStageAwaited(true, false, true, true));
  EXPECT_TRUE(IsMemexportStageAwaited(false, true, true, true));
  EXPECT_FALSE(IsMemexportStageAwaited(true, true, false, false));
}

// -----------------------------------------------------------------------------
// 5b. Rasterizer-discard minimal pass (DXVK 815ca35f8 + 9fff8aee3)
// -----------------------------------------------------------------------------
void TestRasterizerDiscardMinimalPass() {
  EXPECT_TRUE(ShouldUseRasterizerDiscardMinimalPass(true, false, true));
  EXPECT_FALSE(ShouldUseRasterizerDiscardMinimalPass(false, false, true));
  EXPECT_FALSE(ShouldUseRasterizerDiscardMinimalPass(true, true, true));
  EXPECT_FALSE(ShouldUseRasterizerDiscardMinimalPass(true, false, false));

  uint32_t w = 0, h = 0;
  ComputeMinimalPassRenderArea(true, 1280, 720, w, h);
  EXPECT_EQ(w, 1u);
  EXPECT_EQ(h, 1u);

  ComputeMinimalPassRenderArea(false, 1280, 720, w, h);
  EXPECT_EQ(w, 1280u);
  EXPECT_EQ(h, 720u);
}

// -----------------------------------------------------------------------------
// 5c. Skip anisotropy without mipmaps (Vita3K 7ea876dca)
// -----------------------------------------------------------------------------
void TestSkipSamplerAnisotropy() {
  // Cvar off: never skip.
  EXPECT_FALSE(ShouldSkipSamplerAnisotropy(false, true, 0, 0));
  EXPECT_FALSE(ShouldSkipSamplerAnisotropy(false, false, 2, 2));

  // Cvar on: skip when base-map or maxLod <= minLod.
  EXPECT_TRUE(ShouldSkipSamplerAnisotropy(true, true, 0, 4));
  EXPECT_TRUE(ShouldSkipSamplerAnisotropy(true, false, 0, 0));
  EXPECT_TRUE(ShouldSkipSamplerAnisotropy(true, false, 3, 2));

  // Cvar on with real mip chain: preserve anisotropy!
  EXPECT_FALSE(ShouldSkipSamplerAnisotropy(true, false, 0, 1));
  EXPECT_FALSE(ShouldSkipSamplerAnisotropy(true, false, 1, 5));
}

// -----------------------------------------------------------------------------
// 5d. Skip draws without observable output (Vita3K 956454c5c)
// -----------------------------------------------------------------------------
void TestSkipUnobservableDraws() {
  constexpr uint32_t kKeep = 0;
  constexpr uint32_t kReplace = 2;

  // Stencil write detection.
  EXPECT_FALSE(DoesStencilStatePotentiallyWrite(
      false, true, 0xFF, kReplace, kReplace, kReplace, 0xFF, kReplace, kReplace,
      kReplace, kKeep));
  EXPECT_FALSE(DoesStencilStatePotentiallyWrite(
      true, true, 0xFF, kKeep, kKeep, kKeep, 0xFF, kKeep, kKeep, kKeep, kKeep));
  EXPECT_FALSE(DoesStencilStatePotentiallyWrite(
      true, true, 0x00, kReplace, kKeep, kKeep, 0x00, kKeep, kReplace, kKeep,
      kKeep));
  EXPECT_TRUE(DoesStencilStatePotentiallyWrite(
      true, false, 0x01, kKeep, kReplace, kKeep, 0x00, kKeep, kKeep, kKeep,
      kKeep));
  // Backface ops ignored when backface_enable == false.
  EXPECT_FALSE(DoesStencilStatePotentiallyWrite(
      true, false, 0xFF, kKeep, kKeep, kKeep, 0xFF, kReplace, kKeep, kKeep,
      kKeep));
  // Backface ops detected when backface_enable == true.
  EXPECT_TRUE(DoesStencilStatePotentiallyWrite(
      true, true, 0xFF, kKeep, kKeep, kKeep, 0x0F, kKeep, kKeep, kReplace,
      kKeep));

  // Unobservable draw skipping.
  // Safe skip: cvar on, no memexport, no query, no color, no depth write, no
  // stencil write (even if z_enable is true with z_write_enable == false).
  EXPECT_TRUE(
      CanSkipUnobservableDraw(true, false, false, 0, false, false, false));
  EXPECT_TRUE(
      CanSkipUnobservableDraw(true, false, false, 0, true, false, false));
  // Depth write ignored when z_enable == false.
  EXPECT_TRUE(
      CanSkipUnobservableDraw(true, false, false, 0, false, true, false));

  // Must NEVER skip if cvar off or any observable output/side-effect exists.
  EXPECT_FALSE(
      CanSkipUnobservableDraw(false, false, false, 0, false, false, false));
  EXPECT_FALSE(
      CanSkipUnobservableDraw(true, true, false, 0, false, false, false));
  EXPECT_FALSE(
      CanSkipUnobservableDraw(true, false, true, 0, false, false, false));
  EXPECT_FALSE(
      CanSkipUnobservableDraw(true, false, false, 0x1, false, false, false));
  EXPECT_FALSE(
      CanSkipUnobservableDraw(true, false, false, 0, true, true, false));
  EXPECT_FALSE(
      CanSkipUnobservableDraw(true, false, false, 0, false, false, true));
}

// -----------------------------------------------------------------------------
// 5e. Render-pass submission split threshold (PPSSPP 382f64ddd)
// -----------------------------------------------------------------------------
void TestRenderPassSubmissionSplit() {
  static_assert(kDefaultMaxRenderPassesPerSubmission == 1000);
  EXPECT_FALSE(
      ShouldSplitSubmissionForRenderPasses(999, 1000, true, false, true));
  EXPECT_TRUE(
      ShouldSplitSubmissionForRenderPasses(1000, 1000, true, false, true));
  EXPECT_TRUE(
      ShouldSplitSubmissionForRenderPasses(1500, 1000, true, false, true));
  // Threshold 0 disables splitting.
  EXPECT_FALSE(
      ShouldSplitSubmissionForRenderPasses(5000, 0, true, false, true));
  // Safety guards.
  EXPECT_FALSE(
      ShouldSplitSubmissionForRenderPasses(1000, 1000, false, false, true));
  EXPECT_FALSE(
      ShouldSplitSubmissionForRenderPasses(1000, 1000, true, true, true));
  EXPECT_FALSE(
      ShouldSplitSubmissionForRenderPasses(1000, 1000, true, false, false));
}

// -----------------------------------------------------------------------------
// 5f. Texture cache byte-budget eviction (DuckStation e432fa8ea)
// -----------------------------------------------------------------------------
void TestTextureCacheMemoryBudgetEviction() {
  constexpr uint64_t kMiB = UINT64_C(1) << 20;

  // Never evict an in-flight texture, regardless of budget or hard limit.
  EXPECT_FALSE(ShouldEvictTextureForMemoryBudget(
      1024 * kMiB, 128, 384, 768, /*tex_sub=*/11, /*completed=*/10,
      /*tex_time=*/0, /*now=*/100000, /*soft_life=*/30000));

  // budget_mb == 0: exact existing soft/hard/lifetime behavior.
  EXPECT_FALSE(ShouldEvictTextureForMemoryBudget(
      300 * kMiB, 0, 384, 768, 5, 10, 0, 100000, 30000));
  EXPECT_FALSE(ShouldEvictTextureForMemoryBudget(
      400 * kMiB, 0, 384, 768, 5, 10, 90000, 100000, 30000));
  EXPECT_TRUE(ShouldEvictTextureForMemoryBudget(
      400 * kMiB, 0, 384, 768, 5, 10, 70000, 100000, 30000));
  EXPECT_TRUE(ShouldEvictTextureForMemoryBudget(
      800 * kMiB, 0, 384, 768, 5, 10, 99999, 100000, 30000));

  // budget_mb > 0: byte-exact eviction immediately when total > budget_bytes.
  EXPECT_FALSE(ShouldEvictTextureForMemoryBudget(
      256 * kMiB, 256, 384, 768, 5, 10, 99999, 100000, 30000));
  EXPECT_TRUE(ShouldEvictTextureForMemoryBudget(
      256 * kMiB + 1, 256, 384, 768, 5, 10, 99999, 100000, 30000));
}

void TestPixelTextureIscaleSpecializationAndBindingsFallback() {
  // Load real Xenos FormatInfo metadata from texture_info_formats.inl so tests
  // prove exact alignment with FormatType::kResolvable vs FormatInfo::fixed.
  struct FormatMeta {
    const char* name;
    const char* type_name;
    bool fixed;
  };
#define FORMAT_INFO(texture_format, format_type, bw, bh, bpp, c0, c1, c2, c3, \
                    is_fixed)                                                 \
  { #texture_format, #format_type, is_fixed }
  static constexpr FormatMeta kFormats[] = {
#include "xenia/gpu/texture_info_formats.inl"
  };
#undef FORMAT_INFO

  auto find_format = [&](const char* name) -> const FormatMeta* {
    for (const auto& f : kFormats) {
      if (std::strcmp(f.name, name) == 0) {
        return &f;
      }
    }
    return nullptr;
  };

  constexpr uint8_t kSignsUnsigned = 0x00u;           // 00,00,00,00
  constexpr uint8_t kSignsSigned = 0x55u;             // 01,01,01,01
  constexpr uint8_t kSignsGamma = 0xFFu;              // 11,11,11,11
  constexpr uint8_t kSignsUnsignedBiasedX = 0x02u;    // lane 0 = kUnsignedBiased (2)
  constexpr uint8_t kSignsUnsignedBiasedY = 0x08u;    // lane 1 = kUnsignedBiased (2)
  constexpr uint8_t kSignsUnsignedBiasedZ = 0x20u;    // lane 2 = kUnsignedBiased (2)
  constexpr uint8_t kSignsUnsignedBiasedW = 0x80u;    // lane 3 = kUnsignedBiased (2)
  constexpr uint8_t kSignsUnsignedBiasedAll = 0xAAu;  // 10,10,10,10

  // Unsigned-biased sign lane detector across all 4 components.
  EXPECT_FALSE(HasAnyUnsignedBiasedTextureSign(kSignsUnsigned));
  EXPECT_FALSE(HasAnyUnsignedBiasedTextureSign(kSignsSigned));
  EXPECT_FALSE(HasAnyUnsignedBiasedTextureSign(kSignsGamma));
  EXPECT_FALSE(HasAnyUnsignedBiasedTextureSign(0xDFu));  // 11,01,11,11
  EXPECT_TRUE(HasAnyUnsignedBiasedTextureSign(kSignsUnsignedBiasedX));
  EXPECT_TRUE(HasAnyUnsignedBiasedTextureSign(kSignsUnsignedBiasedY));
  EXPECT_TRUE(HasAnyUnsignedBiasedTextureSign(kSignsUnsignedBiasedZ));
  EXPECT_TRUE(HasAnyUnsignedBiasedTextureSign(kSignsUnsignedBiasedW));
  EXPECT_TRUE(HasAnyUnsignedBiasedTextureSign(kSignsUnsignedBiasedAll));

  // Fixed-point kResolvable formats used by FM4/MUA2 (k_16_16), Crysis 3
  // (k_2_10_10_10, k_10_11_11, k_16_16_16_16), and RotTR (k_8_8) MUST mark
  // slot_used=true when num_format != 0 (previously broken by checking
  // FormatType::kUncompressed!).
  for (const char* fixed_resolvable_name :
       {"k_16_16", "k_2_10_10_10", "k_10_11_11", "k_16_16_16_16", "k_8_8"}) {
    const FormatMeta* fm = find_format(fixed_resolvable_name);
    EXPECT_TRUE(fm != nullptr);
    if (!fm) {
      continue;
    }
    EXPECT_TRUE(std::strcmp(fm->type_name, "kResolvable") == 0);
    EXPECT_TRUE(fm->fixed);
    // Integer fetch (num_format == 1) -> slot_used = true.
    EXPECT_TRUE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/1u,
        kSignsUnsigned, /*check_point_snap=*/false, false));
    EXPECT_TRUE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/1u,
        kSignsSigned, /*check_point_snap=*/false, false));
    // Normalized fetch (num_format == 0) without kUnsignedBiased -> false
    // (preserves specialization dead-code elimination on regular textures).
    EXPECT_FALSE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/0u,
        kSignsUnsigned, /*check_point_snap=*/false, false));
    EXPECT_FALSE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/0u,
        kSignsGamma, /*check_point_snap=*/false, false));
    // kUnsignedBiased with num_format == 0 -> STILL true for exact decode!
    EXPECT_TRUE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/0u,
        kSignsUnsignedBiasedX, /*check_point_snap=*/false, false));
    EXPECT_TRUE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/0u,
        kSignsUnsignedBiasedW, /*check_point_snap=*/false, false));
    // Disabled check_num_format -> false (unless point snap matches).
    EXPECT_FALSE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/false, fm->fixed, /*fetch_num_format=*/1u,
        kSignsUnsignedBiasedAll, /*check_point_snap=*/false, false));
  }

  // Non-fixed formats (k_16_16_FLOAT, k_DXT1) have fixed=false -> false even
  // when num_format == 1 or kUnsignedBiased (aligned with GetIntegerScaleBits).
  for (const char* non_fixed_name : {"k_16_16_FLOAT", "k_DXT1"}) {
    const FormatMeta* fm = find_format(non_fixed_name);
    EXPECT_TRUE(fm != nullptr);
    if (!fm) {
      continue;
    }
    EXPECT_FALSE(fm->fixed);
    EXPECT_FALSE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/1u,
        kSignsUnsigned, /*check_point_snap=*/false, false));
    EXPECT_FALSE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/true, fm->fixed, /*fetch_num_format=*/0u,
        kSignsUnsignedBiasedAll, /*check_point_snap=*/false, false));
    // Point-snap override still marks slot_used=true when point filter matches.
    EXPECT_TRUE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/false, fm->fixed, /*fetch_num_format=*/0u,
        kSignsUnsigned, /*check_point_snap=*/true,
        /*point_snap_filter_match=*/true));
    EXPECT_FALSE(ShouldMarkTextureIntegerScaleSlotUsed(
        /*check_num_format=*/false, fm->fixed, /*fetch_num_format=*/0u,
        kSignsUnsigned, /*check_point_snap=*/true,
        /*point_snap_filter_match=*/false));
  }

  // Conservative !bindings_ready fallback: never specialize exp_adjust_zero or
  // clear integer_scale_used before PS translation populates texture_bindings().
  {
    const PixelTextureSpecDefaults unready =
        ComputeInitialPixelTextureSpecDefaults(/*bindings_ready=*/false,
                                               /*do_exp=*/true,
                                               /*do_iscale=*/true);
    EXPECT_FALSE(unready.exp_adjust_zero);
    EXPECT_EQ(unready.integer_scale_used, UINT32_MAX);

    const PixelTextureSpecDefaults unready_off =
        ComputeInitialPixelTextureSpecDefaults(/*bindings_ready=*/false,
                                               /*do_exp=*/false,
                                               /*do_iscale=*/false);
    EXPECT_FALSE(unready_off.exp_adjust_zero);
    EXPECT_EQ(unready_off.integer_scale_used, UINT32_MAX);

    const PixelTextureSpecDefaults ready_on =
        ComputeInitialPixelTextureSpecDefaults(/*bindings_ready=*/true,
                                               /*do_exp=*/true,
                                               /*do_iscale=*/true);
    EXPECT_TRUE(ready_on.exp_adjust_zero);
    EXPECT_EQ(ready_on.integer_scale_used, 0u);

    const PixelTextureSpecDefaults ready_off =
        ComputeInitialPixelTextureSpecDefaults(/*bindings_ready=*/true,
                                               /*do_exp=*/false,
                                               /*do_iscale=*/false);
    EXPECT_FALSE(ready_off.exp_adjust_zero);
    EXPECT_EQ(ready_off.integer_scale_used, UINT32_MAX);
  }
}

// -----------------------------------------------------------------------------
// 6. Source-level policy, legal-boundary & safety contract checks
// -----------------------------------------------------------------------------
std::string ReadWholeFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "[FAIL] Unable to open file: %s\n",
                 path.string().c_str());
    ++g_failures;
    return {};
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void TestSourceContracts(const std::filesystem::path& repo_root) {
  const auto gpu =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia/gpu";

  // 1) All new CVars present with expected defaults (incl. Wave 7 Onda 2 promotions).
  const std::string gpu_flags_cc = ReadWholeFile(gpu / "gpu_flags.cc");
  EXPECT_TRUE(gpu_flags_cc.find("spirv_rtz_software_emulation, true,") !=
              std::string::npos);
  EXPECT_TRUE(gpu_flags_cc.find("vulkan_spirv_structured_forward_cf, false,") !=
              std::string::npos);
  EXPECT_TRUE(gpu_flags_cc.find("vulkan_clamp_7e3_render_targets, false,") !=
              std::string::npos);
  // Refuted in Wave 7 Onda 2 ABBA (#246): removed cleanly.
  EXPECT_TRUE(gpu_flags_cc.find("vulkan_cache_constant_descriptor_sets") ==
              std::string::npos);
  EXPECT_TRUE(
      gpu_flags_cc.find("vulkan_rasterizer_discard_minimal_pass, false,") !=
      std::string::npos);
  EXPECT_TRUE(gpu_flags_cc.find("vulkan_skip_aniso_without_mipmaps, false,") !=
              std::string::npos);
  EXPECT_TRUE(gpu_flags_cc.find("vulkan_skip_unobservable_draws, true,") !=
              std::string::npos);
  EXPECT_TRUE(
      gpu_flags_cc.find("vulkan_max_render_passes_per_submission, 1000,") !=
      std::string::npos);
  EXPECT_TRUE(gpu_flags_cc.find("vulkan_texture_cache_budget_mb, 0,") !=
              std::string::npos);

  const std::string cp_cc = ReadWholeFile(gpu / "command_processor.cc");
  EXPECT_TRUE(cp_cc.find("memexport_await_fences, false,") !=
              std::string::npos);
  EXPECT_TRUE(cp_cc.find("memexport_await_pixel_exports, true,") !=
              std::string::npos);
  EXPECT_TRUE(cp_cc.find("memexport_await_vertex_exports, false,") !=
              std::string::npos);

  // 2) XenDroid a624d3d43 pure-float StepTowardZero preserved (NO OpISub).
  const std::string alu_cc =
      ReadWholeFile(gpu / "spirv_shader_translator_alu.cc");
  const size_t step_pos = alu_cc.find("SpirvShaderTranslator::StepTowardZero(");
  EXPECT_TRUE(step_pos != std::string::npos);
  if (step_pos != std::string::npos) {
    const size_t rtz_pos =
        alu_cc.find("SpirvShaderTranslator::RoundTowardZero(", step_pos);
    EXPECT_TRUE(rtz_pos != std::string::npos);
    if (rtz_pos != std::string::npos) {
      const std::string step_body = alu_cc.substr(step_pos, rtz_pos - step_pos);
      EXPECT_TRUE(step_body.find("0x1.0p-24f") != std::string::npos);
      EXPECT_TRUE(step_body.find("GLSLstd450FClamp") != std::string::npos);
      EXPECT_TRUE(step_body.find("OpISub") == std::string::npos);
      EXPECT_TRUE(step_body.find("OpBitcast") == std::string::npos);
    }
  }
  EXPECT_TRUE(alu_cc.find("debug.xendroid.rtz_sw_emu") != std::string::npos);

  // 3) XeniOS 7a79b3f343 + 5b87a1b02 address_register + b0542d5658 position
  // exclusion all intact in shader_translator.cc.
  const std::string st_cc = ReadWholeFile(gpu / "shader_translator.cc");
  EXPECT_TRUE(st_cc.find("PredicatedRoundingSensitiveValues") !=
              std::string::npos);
  EXPECT_TRUE(st_cc.find("address_register") != std::string::npos);
  EXPECT_TRUE(st_cc.find("kPosition") != std::string::npos);

  // 4) 7e3 clamp flag bits fit inside uint32_t and gated by cvar.
  const std::string spv_h = ReadWholeFile(gpu / "spirv_shader_translator.h");
  EXPECT_TRUE(spv_h.find("kSysFlag_ClampColor0To7e3_Shift") !=
              std::string::npos);
  EXPECT_TRUE(spv_h.find("kSysFlag_ClampColor3To7e3") != std::string::npos);
  const std::string rb_cc =
      ReadWholeFile(gpu / "spirv_shader_translator_rb.cc");
  EXPECT_TRUE(rb_cc.find("cvars::vulkan_clamp_7e3_render_targets") !=
              std::string::npos);
  EXPECT_TRUE(rb_cc.find("GLSLstd450NClamp") != std::string::npos);

  // 5) Structured forward CF emitter gated by opt-in cvar, and exece inside a
  // loop closes & reopens the forward section and returns early so subsequent
  // exec/alloc instructions cannot execute after shader end.
  const std::string spv_cc = ReadWholeFile(gpu / "spirv_shader_translator.cc");
  EXPECT_TRUE(spv_cc.find("cvars::vulkan_spirv_structured_forward_cf") !=
              std::string::npos);
  EXPECT_TRUE(spv_cc.find("IsForwardOnlyControlFlowGraph") !=
              std::string::npos);
  const size_t exece_loop_pos =
      spv_cc.find("if (forward_cf_ && !forward_loops_.empty())");
  EXPECT_TRUE(exece_loop_pos != std::string::npos);
  if (exece_loop_pos != std::string::npos) {
    const size_t next_else =
        spv_cc.find("else if (main_forward_segments_)", exece_loop_pos);
    EXPECT_TRUE(next_else != std::string::npos);
    if (next_else != std::string::npos) {
      const std::string exece_body =
          spv_cc.substr(exece_loop_pos, next_else - exece_loop_pos);
      EXPECT_TRUE(exece_body.find("var_forward_ended_") != std::string::npos);
      EXPECT_TRUE(exece_body.find("var_forward_active_") != std::string::npos);
      EXPECT_TRUE(exece_body.find("CloseExecConditionals();") !=
                  std::string::npos);
      EXPECT_TRUE(exece_body.find("CloseForwardSection();") !=
                  std::string::npos);
      EXPECT_TRUE(exece_body.find("OpenForwardSection();") !=
                  std::string::npos);
      EXPECT_TRUE(exece_body.find("return;") != std::string::npos);
    }
  }

  // 6) Memexport VS coherence preserved when awaited == false, and sync wait
  // points keep cvars::memexport_await_fences gate so default async held-signal
  // path (31a696a9a + 409ca81a3) stays active.
  const std::string memexport_inc =
      ReadWholeFile(gpu / "command_processor_memexport.inc");
  EXPECT_TRUE(memexport_inc.find("bool awaited = true") != std::string::npos);
  EXPECT_TRUE(memexport_inc.find("memexport_awaited_submission_") !=
              std::string::npos);
  const std::string pm4_inc =
      ReadWholeFile(gpu / "pm4_command_processor_implement.h");
  {
    size_t pos = 0;
    int await_fence_gates = 0;
    while ((pos = pm4_inc.find("cvars::memexport_await_fences ||", pos)) !=
           std::string::npos) {
      ++await_fence_gates;
      pos += 10;
    }
    EXPECT_EQ(await_fence_gates, 3);
  }

  // 7) Vulkan command processor contracts: dedicated UNIFORM_BUFFER_DYNAMIC
  // pool allocator (no 8192-pool explosion), cache pool-reset hook, async
  // held-signal returning memexport_awaited_submission_, minimal-pass guard
  // against ShrinkRenderAreaToDrawn, zero refuted techniques or PolyForm
  // symbols.
  const std::string vk_cp_h =
      ReadWholeFile(gpu / "vulkan/vulkan_command_processor.h");
  EXPECT_TRUE(vk_cp_h.find("kDescriptorPoolSizeUniformBufferDynamic") !=
              std::string::npos);
  EXPECT_TRUE(
      vk_cp_h.find("transient_descriptor_allocator_uniform_buffer_dynamic_") !=
      std::string::npos);

  const std::string vk_cp_cc =
      ReadWholeFile(gpu / "vulkan/vulkan_command_processor.cc");
  EXPECT_TRUE(vk_cp_cc.find("constants_descriptor_set_cache_") ==
              std::string::npos);
  EXPECT_TRUE(vk_cp_cc.find("vulkan_cache_constant_descriptor_sets") ==
              std::string::npos);
  EXPECT_TRUE(
      vk_cp_cc.find(
          "transient_descriptor_allocator_uniform_buffer_dynamic_.Reset();") !=
      std::string::npos);
  EXPECT_TRUE(vk_cp_cc.find("return memexport_awaited_submission_;") !=
              std::string::npos);
  {
    const size_t take_pos = vk_cp_cc.find(
        "VulkanCommandProcessor::TakeMemexportSignalSubmission()");
    EXPECT_TRUE(take_pos != std::string::npos);
    if (take_pos != std::string::npos) {
      const size_t end_pos = vk_cp_cc.find(
          "VulkanCommandProcessor::EndSubmissionForHeldSignals(", take_pos);
      EXPECT_TRUE(end_pos != std::string::npos);
      if (end_pos != std::string::npos) {
        const std::string take_body =
            vk_cp_cc.substr(take_pos, end_pos - take_pos);
        EXPECT_TRUE(take_body.find("cvars::memexport_await_fences || "
                                   "memexport_readbacks_pending_") !=
                    std::string::npos);
        EXPECT_TRUE(take_body.find("return memexport_awaited_submission_;") !=
                    std::string::npos);
      }
    }
  }
  EXPECT_TRUE(
      vk_cp_cc.find("!current_render_pass_minimal_rasterizer_discard_ &&") !=
      std::string::npos);
  // Pixel shader iscale specialization uses fmt_info->fixed (NOT
  // FormatType::kUncompressed) and conservative !bindings_ready defaults.
  {
    const size_t spec_pos =
        vk_cp_cc.find("const bool do_iscale = cvars::spirv_texture_iscale_specialization;");
    EXPECT_TRUE(spec_pos != std::string::npos);
    if (spec_pos != std::string::npos) {
      const size_t spec_end =
          vk_cp_cc.find("pipeline_cache_->SetTextureIntegerScaleUsed(", spec_pos);
      EXPECT_TRUE(spec_end != std::string::npos);
      if (spec_end != std::string::npos) {
        const std::string spec_body =
            vk_cp_cc.substr(spec_pos, spec_end - spec_pos);
        EXPECT_TRUE(spec_body.find("FormatType::kUncompressed") ==
                    std::string::npos);
        EXPECT_TRUE(spec_body.find("fmt_info && fmt_info->fixed") !=
                    std::string::npos);
        EXPECT_TRUE(
            spec_body.find("ComputeInitialPixelTextureSpecDefaults(") !=
            std::string::npos);
        EXPECT_TRUE(
            spec_body.find("ShouldMarkTextureIntegerScaleSlotUsed(") !=
            std::string::npos);
        EXPECT_TRUE(spec_body.find("if (!bindings_ready)") !=
                    std::string::npos);
      }
    }
  }
  // Guest SPIR-V shaders must never use COMBINED_IMAGE_SAMPLER (refuted on
  // Turnip/Adreno), and no PolyForm Shield kiwi_* symbols may be introduced.
  EXPECT_TRUE(spv_cc.find("OpTypeSampledImage") == std::string::npos ||
              spv_cc.find("COMBINED_IMAGE_SAMPLER") == std::string::npos);
  EXPECT_TRUE(vk_cp_cc.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(spv_cc.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(alu_cc.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(rb_cc.find("kiwi_") == std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestRtzGatingAndCheaperAluAdd();
  TestStructuredForwardControlFlowDetector();
  Test7e3ClampFlagMask();
  TestMemexportStageAwaited();
  TestRasterizerDiscardMinimalPass();
  TestSkipSamplerAnisotropy();
  TestSkipUnobservableDraws();
  TestRenderPassSubmissionSplit();
  TestTextureCacheMemoryBudgetEviction();
  TestPixelTextureIscaleSpecializationAndBindingsFallback();

  std::filesystem::path repo_root =
      argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::current_path();
  TestSourceContracts(repo_root);

  if (g_failures != 0) {
    std::fprintf(stderr, "wave7_onda2b_gpu_spirv_test: %d FAILURE(S)\n",
                 g_failures);
    return 1;
  }
  std::printf("wave7_onda2b_gpu_spirv_test: ALL TESTS PASSED\n");
  return 0;
}
