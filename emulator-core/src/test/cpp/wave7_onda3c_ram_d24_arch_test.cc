// SPDX-License-Identifier: BSD-3-Clause
// Unit tests for Wave 7 Onda 3C:
// - Task 3C.1: Clean-Room OPAQUE_FD Guest RAM Zero-Copy PoC
// - Task 3C.2: Clean-Room Shader-Less D24S8 Precision Probe
// - Task 3C.3: Opt-In XENDROID_ARM64_MARCH=armv8.2-a & HWCAP_ATOMICS Guard
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "xenia/base/platform.h"
#include "xenia/base/platform_arm64.h"
#include "xenia/gpu/vulkan/d24s8_precision_probe.h"
#include "xenia/guest_ram_opaque_fd.h"

namespace {

#define W7_3C_CHECK(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "W7_3C check failed (%s:%d): %s\n", __FILE__,  \
                   __LINE__, #cond);                                      \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;

fs::path ResolveRepoRoot(int argc, char** argv) {
  auto is_repo_root = [](const fs::path& p) {
    std::error_code ec;
    return fs::exists(
        p / "emulator-core/src/main/cpp/xenia/src/xenia/memory.h", ec);
  };
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    fs::path arg_path(argv[1]);
    if (is_repo_root(arg_path)) {
      return arg_path;
    }
    std::error_code ec;
    if (fs::exists(arg_path / "xenia/src/xenia/memory.h", ec)) {
      fs::path candidate = arg_path.parent_path()
                               .parent_path()
                               .parent_path()
                               .parent_path();
      if (is_repo_root(candidate)) {
        return candidate;
      }
    }
  }
  fs::path cur = fs::current_path();
  for (int depth = 0; depth < 8; ++depth) {
    if (is_repo_root(cur)) {
      return cur;
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) {
      break;
    }
    cur = cur.parent_path();
  }
  std::fprintf(stderr, "W7_3C: could not locate XenDroid repository root\n");
  std::abort();
}

std::string ReadFileText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_3C_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string raw = ss.str();
  std::string normalized;
  normalized.reserve(raw.size());
  for (char c : raw) {
    if (c != '\r') {
      normalized.push_back(c);
    }
  }
  return normalized;
}

std::string ToLowerAscii(const std::string& input) {
  std::string out = input;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

void AssertCleanRoomHygiene(const fs::path& path) {
  const std::string text = ReadFileText(path);
  const std::string lower = ToLowerAscii(text);
  // Zero PolyForm Shield 1.0.0 / kiwi_ contamination allowed.
  W7_3C_CHECK(lower.find("kiwi_") == std::string::npos);
  W7_3C_CHECK(lower.find("polyform") == std::string::npos);
}

// ============================================================================
// Task 3C.1: Clean-Room OPAQUE_FD Guest RAM Zero-Copy PoC Tests
// ============================================================================

void TestOpaqueFdAllocationSizing() {
  constexpr size_t k512MiB = 0x20000000ull;

  // 4 KB host page granularity: covers 0xE0000000 starting at file offset
  // 0x1000 through 0x20001000 (Review Focus #5).
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 4096u) ==
              k512MiB + 4096u);

  // 16 KB Android 15/16 host page granularity: covers 0xE0000000 + 0x1000
  // offset with full 16 KB alignment slack.
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 16384u) ==
              k512MiB + 16384u);

  // 64 KB granularity (e.g. Win32 / 64K ARM64 kernels).
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 65536u) ==
              k512MiB + 65536u);

  // Degenerate small granularity still enforces at least 4 KiB slack.
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 0u) ==
              k512MiB + 4096u);
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 1024u) ==
              k512MiB + 4096u);
}

void TestOpaqueFdMemoryTypeKillSwitch() {
  // Kill-Switch #1: MUST require HOST_VISIBLE | HOST_COHERENT | HOST_CACHED.
  // Case 1: Only uncached DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT (type 0) ->
  // MUST REJECT (UINT32_MAX).
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0011u,
                  /*device_local=*/0b0001u,
                  /*host_visible=*/0b0001u,
                  /*host_coherent=*/0b0001u,
                  /*host_cached=*/0b0000u) == UINT32_MAX);

  // Case 2: Cached but NOT host-coherent (type 1) -> MUST REJECT!
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0011u,
                  /*device_local=*/0b0011u,
                  /*host_visible=*/0b0011u,
                  /*host_coherent=*/0b0001u,
                  /*host_cached=*/0b0010u) == UINT32_MAX);

  // Case 3: Type 0 is uncached WC, type 1 is HOST_VISIBLE|COHERENT|CACHED,
  // type 2 is DEVICE_LOCAL|HOST_VISIBLE|COHERENT|CACHED -> prefer DEVICE_LOCAL
  // (type 2).
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0111u,
                  /*device_local=*/0b0101u,
                  /*host_visible=*/0b0111u,
                  /*host_coherent=*/0b0111u,
                  /*host_cached=*/0b0110u) == 2u);

  // Case 4: Only non-device-local HOST_VISIBLE|COHERENT|CACHED (type 3) ->
  // accepted cleanly.
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b1111u,
                  /*device_local=*/0b0001u,
                  /*host_visible=*/0b1010u,
                  /*host_coherent=*/0b1010u,
                  /*host_cached=*/0b1000u) == 3u);

  // Case 5: Eligible type exists on device, but not in buffer's supported_bits
  // -> MUST REJECT.
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0001u,
                  /*device_local=*/0b0011u,
                  /*host_visible=*/0b0011u,
                  /*host_coherent=*/0b0011u,
                  /*host_cached=*/0b0010u) == UINT32_MAX);
}

void TestProcMapsVerification() {
  // Valid read-only shared VMA after mprotect(PROT_READ).
  W7_3C_CHECK(xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r--s 00000000 00:0e 12345 /dev/kgsl-3d0"));
  W7_3C_CHECK(xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r--s 00000000 00:00 0"));

  // Still writable (e.g. driver ignored mprotect on VM_PFNMAP) -> FAIL.
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 rw-s 00000000 00:0e 12345 /dev/kgsl-3d0"));
  W7_3C_CHECK(xe::VerifyProcMapsReadWriteShared(
      "7000000000-7000004000 rw-s 00000000 00:0e 12345 /dev/kgsl-3d0"));

  // Private mapping ('p'), executable ('x'), no-access ('---s'), malformed ->
  // FAIL.
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r--p 00000000 00:00 0"));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r-xs 00000000 00:00 0"));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 ---s 00000000 00:00 0"));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(""));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(nullptr));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition("not-a-maps-line"));

  // Full /proc/self/maps lookup helper.
  const std::string sample_maps =
      "6000000000-6000010000 rw-p 00000000 00:00 0\n"
      "7000000000-7000004000 r--s 00000000 00:0e 12345 /dmabuf:kgsl\n"
      "7000004000-7000008000 rw-s 00000000 00:0e 12345 /dmabuf:kgsl\n";
  std::string line_a;
  std::string line_b;
  W7_3C_CHECK(xe::FindProcMapsLineForAddress(sample_maps, 0x7000000000ull,
                                             line_a));
  W7_3C_CHECK(xe::VerifyProcMapsReadOnlyTransition(line_a.c_str()));
  W7_3C_CHECK(xe::FindProcMapsLineForAddress(sample_maps, 0x7000004000ull,
                                             line_b));
  W7_3C_CHECK(xe::VerifyProcMapsReadWriteShared(line_b.c_str()));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(line_b.c_str()));
}

void TestOpaqueFdSourceContracts(const fs::path& repo_root) {
  const fs::path xe_root = repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";
  const fs::path fd_h = xe_root / "guest_ram_opaque_fd.h";
  const fs::path fd_cc = xe_root / "guest_ram_opaque_fd.cc";
  const fs::path vsm_cc = xe_root / "gpu/vulkan/vulkan_shared_memory.cc";
  const fs::path mem_cc = xe_root / "memory.cc";

  // Legal hygiene: 100% clean-room, zero kiwi_/PolyForm tokens.
  AssertCleanRoomHygiene(fd_h);
  AssertCleanRoomHygiene(fd_cc);

  // Opt-in default MUST be false, with Android boot prop override.
  const std::string fd_cc_text = ReadFileText(fd_cc);
  W7_3C_CHECK(fd_cc_text.find("DEFINE_bool(\n    vulkan_guest_ram_opaque_fd, false") !=
                  std::string::npos ||
              fd_cc_text.find("DEFINE_bool(vulkan_guest_ram_opaque_fd, false") !=
                  std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("debug.xendroid.guest_ram_opaque_fd") !=
              std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("/proc/self/maps") != std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("mprotect(") != std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("dup(") != std::string::npos);

  // Source contract (Review Focus #5): vulkan_shared_memory.cc imports dup_fd
  // via VkImportMemoryFdInfoKHR and closes dup_fd on error paths.
  const std::string vsm_text = ReadFileText(vsm_cc);
  W7_3C_CHECK(vsm_text.find("TryInitializeOpaqueFdZeroCopy") !=
              std::string::npos);
  W7_3C_CHECK(vsm_text.find("VkImportMemoryFdInfoKHR") != std::string::npos);
  W7_3C_CHECK(vsm_text.find("VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT") !=
              std::string::npos);
  W7_3C_CHECK(vsm_text.find("dup(") != std::string::npos);
  W7_3C_CHECK(vsm_text.find("close(dup_fd)") != std::string::npos);

  // Memory routes only physical views (>= 0x100000000ull) to external physical
  // mapping.
  const std::string mem_text = ReadFileText(mem_cc);
  W7_3C_CHECK(mem_text.find("ComputeOpaqueFdPhysicalAllocationSize") !=
              std::string::npos);
  W7_3C_CHECK(mem_text.find("physical_mapping_") != std::string::npos);
}

// ============================================================================
// Task 3C.2: Clean-Room Shader-Less D24S8 Precision Probe Tests
// ============================================================================

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
float AddFloatNoContract(float a, float b) {
  return a + b;
}

void TestD24S8ProbeValuesAndReadback() {
  namespace vk = xe::gpu::vulkan;

  W7_3C_CHECK(vk::kD24S8ProbeValueCount == 8u);
  const uint32_t expected[8] = {
      0x000001u, 0x000002u, 0x000101u, 0x3FFFFFu,
      0x7FFFFFu, 0x800000u, 0xFFFFFDu, 0xFFFFFEu,
  };
  // Index 5 MUST lie in [0x800000, 0x8FFFFE] to catch 4-bit fractional
  // float32->UNORM24 hardware (e.g. Adreno 825) that rounds all 1,048,575
  // values in this band up by +1 ULP.
  W7_3C_CHECK(vk::kD24S8ProbeValues[5] >= 0x800000u &&
              vk::kD24S8ProbeValues[5] <= 0x8FFFFEu);
  for (size_t i = 0; i < 8u; ++i) {
    W7_3C_CHECK(vk::kD24S8ProbeValues[i] == expected[i]);
    if (i == 5u) {
      W7_3C_CHECK(vk::D24S8ProbeRoundTripErrorUlp(expected[i]) < 0.5);
    } else {
      W7_3C_CHECK(vk::IsD24S8ProbeValueUnambiguous(expected[i]));
    }
    const float f = vk::D24S8ProbeFloatForIndex(i);
    W7_3C_CHECK(f > 0.0f && f < 1.0f);
    // Mathematical bijection in IEEE-754 float32 for 24-bit UNORM.
    const uint32_t reconstructed =
        static_cast<uint32_t>(std::llround(static_cast<double>(f) * 16777215.0));
    W7_3C_CHECK(reconstructed == expected[i]);
  }
  W7_3C_CHECK(vk::D24S8ProbeFloatForIndex(8u) == 0.0f);

  // Exact match with clean zero upper 8 bits.
  size_t mismatch = 999u;
  W7_3C_CHECK(vk::EvaluateD24S8ProbeReadback(expected, 8u, &mismatch));

  // Simulated Adreno 825 4-bit fractional float32->D24_UNORM converter:
  //   u = floor(f * 2^24 - floor(16 * f) / 16 + 0.5)
  // Exact outside [0x800000, 0x8FFFFE], but returns d + 1 inside it (0x800000
  // -> 0x800001), which MUST fail the probe at index 5 so Adreno 825 falls back
  // cleanly to VK_FORMAT_D32_SFLOAT_S8_UINT.
  uint32_t adreno825_readback[8] = {};
  for (size_t i = 0; i < 8u; ++i) {
    const double f = static_cast<double>(vk::D24S8ProbeFloatForIndex(i));
    const double scaled = f * 16777216.0 - std::floor(16.0 * f) / 16.0 + 0.5;
    adreno825_readback[i] = static_cast<uint32_t>(std::floor(scaled));
  }
  W7_3C_CHECK(adreno825_readback[5] == 0x800001u);
  size_t adreno_mismatch = 999u;
  W7_3C_CHECK(
      !vk::EvaluateD24S8ProbeReadback(adreno825_readback, 8u, &adreno_mismatch));
  W7_3C_CHECK(adreno_mismatch == 5u);

  // Top 8 bits (undefined / stencil padding from DEPTH_BIT copy) carrying
  // arbitrary garbage MUST still pass.
  uint32_t with_upper_garbage[8] = {};
  for (size_t i = 0; i < 8u; ++i) {
    with_upper_garbage[i] =
        (static_cast<uint32_t>(0xAAu ^ (i * 0x13u)) << 24) | expected[i];
  }
  W7_3C_CHECK(vk::EvaluateD24S8ProbeReadback(with_upper_garbage, 8u, &mismatch));

  // Off-by-1 LSB at every single index MUST fail and report the exact index.
  for (size_t bad = 0; bad < 8u; ++bad) {
    uint32_t perturbed[8] = {};
    std::memcpy(perturbed, with_upper_garbage, sizeof(perturbed));
    perturbed[bad] ^= 1u;  // 1 LSB error (e.g. FP16/FP24 quantization)
    size_t reported = 999u;
    W7_3C_CHECK(!vk::EvaluateD24S8ProbeReadback(perturbed, 8u, &reported));
    W7_3C_CHECK(reported == bad);
  }

  // Null / short buffer MUST fail safely.
  W7_3C_CHECK(!vk::EvaluateD24S8ProbeReadback(nullptr, 8u, &mismatch));
  W7_3C_CHECK(!vk::EvaluateD24S8ProbeReadback(expected, 7u, &mismatch));

  // Exhaustive 2^24 (16,777,216) bit-exactness verification for D32_SFLOAT
  // transfer encoding using the power-of-2 two-term split:
  //   hi = float(d) * (1.0f / 16777216.0f)
  //   lo = float(d) * (1.0f / (16777216.0f * 16777215.0f))
  //   depth_norm = hi + lo   (immune to Mesa nir_opt_algebraic fdiv->fmul)
  // paired with GLSLstd450RoundEven(host_depth32 * float(0xFFFFFF)).
  // Verify BOTH non-FMA (hi + lo) AND FMA (std::fma) modes have gt==0 && lt==0.
  const int prev_round = std::fegetround();
  std::fesetround(FE_TONEAREST);
  constexpr float kMax24 = 16777215.0f;
  constexpr float kInvPow24 = 1.0f / 16777216.0f;
  constexpr float kInvSplitLo = 1.0f / (16777216.0f * 16777215.0f);
  constexpr float kNirFoldedRecip = 1.0f / 16777215.0f;
  uint32_t split_gt = 0;
  uint32_t split_lt = 0;
  uint32_t fma_lo_gt = 0;
  uint32_t fma_lo_lt = 0;
  uint32_t fma_hi_gt = 0;
  uint32_t fma_hi_lt = 0;
  uint32_t nir_fold_gt = 0;
  uint32_t nir_fold_lt = 0;
  for (uint32_t d = 0; d <= 0xFFFFFFu; ++d) {
    const float df = static_cast<float>(d);
    const float hi = df * kInvPow24;
    const float lo = df * kInvSplitLo;

    const float f_split = AddFloatNoContract(hi, lo);
    const uint32_t back_split =
        static_cast<uint32_t>(std::nearbyintf(f_split * kMax24));
    if (back_split > d) {
      ++split_gt;
    } else if (back_split < d) {
      ++split_lt;
    }

    const float f_fma_lo = std::fma(df, kInvSplitLo, hi);
    const uint32_t back_fma_lo =
        static_cast<uint32_t>(std::nearbyintf(f_fma_lo * kMax24));
    if (back_fma_lo > d) {
      ++fma_lo_gt;
    } else if (back_fma_lo < d) {
      ++fma_lo_lt;
    }

    const float f_fma_hi = std::fma(df, kInvPow24, lo);
    const uint32_t back_fma_hi =
        static_cast<uint32_t>(std::nearbyintf(f_fma_hi * kMax24));
    if (back_fma_hi > d) {
      ++fma_hi_gt;
    } else if (back_fma_hi < d) {
      ++fma_hi_lt;
    }

    // Contrast: Mesa nir_opt_algebraic fdiv(d, 0xFFFFFF) -> fmul(d, 1/0xFFFFFF)
    // rounds all 5,242,879 odd values in [0x600001, 0xFFFFFE] up to d + 1.
    const float f_nir = df * kNirFoldedRecip;
    const uint32_t back_nir =
        static_cast<uint32_t>(std::nearbyintf(f_nir * kMax24));
    if (back_nir > d) {
      ++nir_fold_gt;
    } else if (back_nir < d) {
      ++nir_fold_lt;
    }

    if (d == 0u) {
      W7_3C_CHECK(f_split == 0.0f && f_fma_lo == 0.0f && f_fma_hi == 0.0f);
    } else if (d == 0xFFFFFFu) {
      W7_3C_CHECK(f_split == 1.0f && f_fma_lo == 1.0f && f_fma_hi == 1.0f);
    }
  }
  // Contrast: legacy (d + (d >> 23)) / 2^24 fails on odd values in
  // [0x400000, 0x7FFFFF] (e.g. 0x400001 -> 0x400000).
  const float legacy_f =
      static_cast<float>(0x400001u + (0x400001u >> 23)) *
      (1.0f / static_cast<float>(1u << 24));
  const uint32_t legacy_back =
      static_cast<uint32_t>(std::nearbyintf(legacy_f * kMax24));
  std::fesetround(prev_round);
  W7_3C_CHECK(split_gt == 0u && split_lt == 0u);
  W7_3C_CHECK(fma_lo_gt == 0u && fma_lo_lt == 0u);
  W7_3C_CHECK(fma_hi_gt == 0u && fma_hi_lt == 0u);
  W7_3C_CHECK(nir_fold_gt == 5242879u && nir_fold_lt == 0u);
  W7_3C_CHECK(legacy_back == 0x400000u);
}

void TestD24S8ProbeSourceContracts(const fs::path& repo_root) {
  const fs::path xe_root =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";
  const fs::path probe_h = xe_root / "gpu/vulkan/d24s8_precision_probe.h";
  const fs::path probe_cc = xe_root / "gpu/vulkan/d24s8_precision_probe.cc";
  const fs::path rtc_cc = xe_root / "gpu/vulkan/vulkan_render_target_cache.cc";

  // Legal hygiene: 100% clean-room, zero kiwi_/PolyForm tokens.
  AssertCleanRoomHygiene(probe_h);
  AssertCleanRoomHygiene(probe_cc);

  // Shader-less Vulkan 1.0 core verification: uses vkCmdClearAttachments +
  // vkCmdCopyImageToBuffer (NO shader module / graphics pipeline!).
  const std::string probe_text = ReadFileText(probe_cc);
  W7_3C_CHECK(probe_text.find("vkCmdClearAttachments") != std::string::npos);
  W7_3C_CHECK(probe_text.find("vkCmdCopyImageToBuffer") != std::string::npos);
  W7_3C_CHECK(probe_text.find("VK_IMAGE_ASPECT_DEPTH_BIT") !=
              std::string::npos);
  W7_3C_CHECK(probe_text.find("vkCreateShaderModule") == std::string::npos);
  W7_3C_CHECK(probe_text.find("vkCreateGraphicsPipelines") ==
              std::string::npos);

  // RenderTargetCache CVar default=true (promoted after Wave 7 Onda 4 Gate G2
  // 8/8 exact PASS on Turnip Adreno 825) + Android boot prop + fallback.
  const std::string rtc_text = ReadFileText(rtc_cc);
  W7_3C_CHECK(rtc_text.find("DEFINE_bool(\n    vulkan_depth_unorm24_probe, true") !=
                  std::string::npos ||
              rtc_text.find("DEFINE_bool(vulkan_depth_unorm24_probe, true") !=
                  std::string::npos);
  W7_3C_CHECK(rtc_text.find("debug.xendroid.depth_unorm24_probe") !=
              std::string::npos);
  W7_3C_CHECK(rtc_text.find("RunD24S8PrecisionProbe") != std::string::npos);

  // D32_SFLOAT fallback transfer shader uses the NIR-fold-proof power-of-2
  // two-term split (16777216.0f & 16777215.0f) decorated with
  // DecorationNoContraction (and NO OpFDiv vulnerable to nir_opt_algebraic).
  const auto split_guard =
      rtc_text.find("if (!depth_unorm24_vulkan_format_supported()) {");
  W7_3C_CHECK(split_guard != std::string::npos);
  const auto split_else = rtc_text.find("} else {", split_guard);
  W7_3C_CHECK(split_else != std::string::npos && split_else < split_guard + 2400);
  const std::string split_branch =
      rtc_text.substr(split_guard, split_else - split_guard);
  W7_3C_CHECK(split_branch.find("16777216.0f") != std::string::npos);
  W7_3C_CHECK(split_branch.find("16777215.0f") != std::string::npos);
  W7_3C_CHECK(split_branch.find("spv::OpFMul") != std::string::npos);
  W7_3C_CHECK(split_branch.find("spv::OpFAdd") != std::string::npos);
  // Count DecorationNoContraction decorations (hi, lo, and guest_depth32).
  size_t nocontract_count = 0;
  size_t nc_pos = 0;
  while ((nc_pos = split_branch.find("spv::DecorationNoContraction", nc_pos)) !=
         std::string::npos) {
    ++nocontract_count;
    nc_pos += 1;
  }
  W7_3C_CHECK(nocontract_count >= 3u);
  // No OpFDiv instruction (avoid Mesa nir_opt_algebraic fdiv->fmul folding).
  W7_3C_CHECK(split_branch.find("spv::OpFDiv") == std::string::npos);

  // Bonus fix: host_depth_source_pixel_{x,y}_int must scale by
  // key.host_depth_source_msaa_samples, not key.source_msaa_samples.
  const auto hds_pos = rtc_text.find("spv::Id host_depth_source_pixel_x_int =");
  W7_3C_CHECK(hds_pos != std::string::npos);
  const auto hds_end = rtc_text.find("// Load the host depth source.", hds_pos);
  W7_3C_CHECK(hds_end != std::string::npos);
  const std::string hds_slice = rtc_text.substr(hds_pos, hds_end - hds_pos);
  W7_3C_CHECK(hds_slice.find("key.source_msaa_samples") == std::string::npos);
  W7_3C_CHECK(hds_slice.find("key.host_depth_source_msaa_samples >=") !=
              std::string::npos);
}

// ============================================================================
// Task 3C.3: Opt-In XENDROID_ARM64_MARCH=armv8.2-a & HWCAP_ATOMICS Guard Tests
// ============================================================================

void TestArm64HwcapAtomicsGuard() {
  static_assert(xe::kArm64HwcapAtomicsBit == (1ULL << 8),
                "Linux ARM64 HWCAP_ATOMICS must be bit 8");
  W7_3C_CHECK(!xe::HasArm64LseAtomics(0ULL));
  W7_3C_CHECK(xe::HasArm64LseAtomics(1ULL << 8));
  W7_3C_CHECK(!xe::HasArm64LseAtomics(1ULL << 15));  // HWCAP_LRCPC only
  W7_3C_CHECK(xe::HasArm64LseAtomics((1ULL << 8) | (1ULL << 15)));
  W7_3C_CHECK(!xe::HasArm64LseAtomics(~(1ULL << 8)));
  W7_3C_CHECK(xe::arm64::HasArm64LseAtomics(1ULL << 8));
  W7_3C_CHECK(!xe::arm64::HasArm64LseAtomics(0ULL));
}

void TestArm64BuildPolicyContracts(const fs::path& repo_root) {
  const fs::path cmake_path =
      repo_root / "emulator-core/src/main/cpp/CMakeLists.txt";
  const fs::path gradle_path = repo_root / "emulator-core/build.gradle";
  const fs::path plat_cc =
      repo_root /
      "emulator-core/src/main/cpp/xenia/src/xenia/base/platform_arm64.cc";

  const std::string cmake_text = ReadFileText(cmake_path);
  // Default MUST stay ARMv8.0-safe "armv8-a" with -moutline-atomics.
  W7_3C_CHECK(cmake_text.find("set(XENDROID_ARM64_MARCH \"armv8-a\"") !=
              std::string::npos);
  W7_3C_CHECK(cmake_text.find("-march=armv8-a") != std::string::npos);
  W7_3C_CHECK(cmake_text.find("-moutline-atomics") != std::string::npos);
  // Opt-in "armv8.2-a" with -mno-outline-atomics + XENDROID_REQUIRES_ARMV82_LSE=1
  // (using variable expansion "-march=${XENDROID_ARM64_MARCH}" so baseline
  // hotfix_032_test's hardcode guard stays green).
  W7_3C_CHECK(cmake_text.find("\"armv8.2-a\"") != std::string::npos);
  W7_3C_CHECK(cmake_text.find("-march=${XENDROID_ARM64_MARCH}") !=
              std::string::npos);
  W7_3C_CHECK(cmake_text.find("-mno-outline-atomics") != std::string::npos);
  W7_3C_CHECK(cmake_text.find("XENDROID_REQUIRES_ARMV82_LSE=1") !=
              std::string::npos);
  // hardware_ProcessorInfo MUST remain pinned to -march=armv8-a.
  W7_3C_CHECK(
      cmake_text.find(
          "target_compile_options(hardware_ProcessorInfo PRIVATE -march=armv8-a") !=
      std::string::npos);

  const std::string gradle_text = ReadFileText(gradle_path);
  W7_3C_CHECK(gradle_text.find("xendroidArm64March") != std::string::npos);
  W7_3C_CHECK(gradle_text.find("XENDROID_ARM64_MARCH") != std::string::npos);
  W7_3C_CHECK(gradle_text.find("-DXENDROID_ARM64_MARCH=") != std::string::npos);

  const std::string plat_text = ReadFileText(plat_cc);
  W7_3C_CHECK(plat_text.find("HWCAP_ATOMICS") != std::string::npos);
  W7_3C_CHECK(plat_text.find("HasArm64LseAtomics") != std::string::npos);
  W7_3C_CHECK(plat_text.find("XENDROID_REQUIRES_ARMV82_LSE") !=
              std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path repo_root = ResolveRepoRoot(argc, argv);
  TestOpaqueFdAllocationSizing();
  TestOpaqueFdMemoryTypeKillSwitch();
  TestProcMapsVerification();
  TestOpaqueFdSourceContracts(repo_root);
  TestD24S8ProbeValuesAndReadback();
  TestD24S8ProbeSourceContracts(repo_root);
  TestArm64HwcapAtomicsGuard();
  TestArm64BuildPolicyContracts(repo_root);
  std::printf("wave7_onda3c_ram_d24_arch_test: PASS\n");
  return 0;
}
