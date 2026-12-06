/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_D24S8_PRECISION_PROBE_H_
#define XENIA_GPU_VULKAN_D24S8_PRECISION_PROBE_H_

#include <cstddef>
#include <cstdint>

namespace xe {
namespace ui {
namespace vulkan {
class VulkanDevice;
}  // namespace vulkan
}  // namespace ui

namespace gpu {
namespace vulkan {

// Clean-room shader-less Vulkan 1.0 startup precision probe for
// VK_FORMAT_D24_UNORM_S8_UINT. Clears 8 critical 24-bit UNORM values across an
// 8x1 depth image via vkCmdClearAttachments, copies VK_IMAGE_ASPECT_DEPTH_BIT
// to a host-visible buffer via vkCmdCopyImageToBuffer, and checks exact 24-bit
// round-trip preservation in bits [23:0].

inline constexpr size_t kD24S8ProbeValueCount = 8;

// Computes |double(float(v) / 16777215.0f) * 16777215.0 - double(v)| in 24-bit
// UNORM ULPs. Per Khronos Vulkan Spec §3.9.1.4 (Float-to-UNORM), any integer u
// within +-0.6 ULP of the exact scaled float is conformant. A probe value is
// therefore unambiguous for bit-exact readback iff its round-trip error is
// strictly < 0.4 ULP, placing every neighbor v +- 1 strictly > 0.6 ULP away.
inline constexpr double D24S8ProbeRoundTripErrorUlp(uint32_t value) {
  const uint32_t v = value & 0x00FFFFFFu;
  const float f = static_cast<float>(v) / 16777215.0f;
  const double scaled = static_cast<double>(f) * 16777215.0;
  const double diff = scaled - static_cast<double>(v);
  return diff < 0.0 ? -diff : diff;
}

inline constexpr double D24S8ProbeMismatchUlpDelta(uint32_t expected_24bit,
                                                   uint32_t actual_24bit) {
  const uint32_t exp_v = expected_24bit & 0x00FFFFFFu;
  const uint32_t act_v = actual_24bit & 0x00FFFFFFu;
  const float f = static_cast<float>(exp_v) / 16777215.0f;
  const double exact_scaled = static_cast<double>(f) * 16777215.0;
  return static_cast<double>(act_v) - exact_scaled;
}

inline constexpr bool IsD24S8ProbeValueUnambiguous(uint32_t value) {
  return value <= 0x00FFFFFFu && D24S8ProbeRoundTripErrorUlp(value) < 0.4;
}

// Critical 24-bit UNORM probe values.
// Indices 0..4 and 6..7 are strictly unambiguous under Vulkan §3.9.1.4 (< 0.4
// ULP) and reject D16, FP20, and 23-bit UNORM implementations.
// Index 5 (0x800000) enforces Xenia's stricter bit-exact EDRAM aliasing
// contract (kD24FS8 <-> kD24S8 round-trip): its IEEE-754 float32 quotient
// float(0x800000) / float(0xFFFFFF) is strictly < 0.5 ULP from 0x800000
// (0.49999994 ULP), so bit-exact round-to-nearest hardware preserves 0x800000,
// whereas 4-bit fractional UNORM24 converters (e.g. Adreno 825) round all
// 1,048,575 values in [0x800000, 0x8FFFFE] up by +1 (returning 0x800001) and
// must fall back cleanly to VK_FORMAT_D32_SFLOAT_S8_UINT.
inline constexpr uint32_t kD24S8ProbeValues[kD24S8ProbeValueCount] = {
    0x000001u, 0x000002u, 0x000101u, 0x3FFFFFu,
    0x7FFFFFu, 0x800000u, 0xFFFFFDu, 0xFFFFFEu,
};

static_assert(!IsD24S8ProbeValueUnambiguous(0x800000u),
              "0x800000 is within Vulkan §3.9.1.4 +-0.6 ULP window, testing "
              "Xenia's stricter bit-exact [0x800000, 0x8FFFFE] contract");
static_assert(kD24S8ProbeValues[5] >= 0x800000u &&
                  kD24S8ProbeValues[5] <= 0x8FFFFEu &&
                  D24S8ProbeRoundTripErrorUlp(kD24S8ProbeValues[5]) < 0.5,
              "Index 5 must test bit-exact rounding in [0x800000, 0x8FFFFE]");
static_assert(IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[0]) &&
                  IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[1]) &&
                  IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[2]) &&
                  IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[3]) &&
                  IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[4]) &&
                  IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[6]) &&
                  IsD24S8ProbeValueUnambiguous(kD24S8ProbeValues[7]),
              "Non-[0x800000, 0x8FFFFE] D24S8 probe samples must be < 0.4 ULP");

inline constexpr float D24S8ProbeFloatForIndex(size_t i) {
  return i < kD24S8ProbeValueCount
             ? static_cast<float>(kD24S8ProbeValues[i]) / 16777215.0f
             : 0.0f;
}

// Verifies 8 readback 32-bit words copied from VK_IMAGE_ASPECT_DEPTH_BIT of a
// VK_FORMAT_D24_UNORM_S8_UINT image. Per Khronos Vulkan spec, bits [23:0] hold
// the 24-bit UNORM depth value and bits [31:24] are undefined (masked out).
inline bool EvaluateD24S8ProbeReadback(const uint32_t* words, size_t count,
                                       size_t* out_first_mismatch = nullptr) {
  if (!words || count < kD24S8ProbeValueCount) {
    if (out_first_mismatch) {
      *out_first_mismatch = 0;
    }
    return false;
  }
  for (size_t i = 0; i < kD24S8ProbeValueCount; ++i) {
    const uint32_t actual = words[i] & 0x00FFFFFFu;
    if (actual != kD24S8ProbeValues[i]) {
      if (out_first_mismatch) {
        *out_first_mismatch = i;
      }
      return false;
    }
  }
  return true;
}

enum class D24S8ProbeStatus : uint8_t {
  kPassed = 0,
  kPrecisionMismatch = 1,
  kApiError = 2,
  kUnsupportedTransferSrc = 3,
};

struct D24S8PrecisionProbeResult {
  D24S8ProbeStatus status = D24S8ProbeStatus::kApiError;
  size_t first_mismatch_index = 0;
  uint32_t expected_word = 0;
  uint32_t actual_word = 0;
  const char* error_stage = nullptr;

  bool passed() const { return status == D24S8ProbeStatus::kPassed; }
  bool is_precision_mismatch() const {
    return status == D24S8ProbeStatus::kPrecisionMismatch;
  }
  bool is_api_error() const { return status == D24S8ProbeStatus::kApiError; }
};

// Executes the one-shot shader-less Vulkan 1.0 precision probe on the graphics
// queue. Returns true iff all 8 24-bit UNORM values round-trip bit-exactly.
// Populates |out_result| to distinguish Vulkan API/OOM/timeout errors from
// actual 24-bit precision mismatches (P2-1b).
bool RunD24S8PrecisionProbe(const ui::vulkan::VulkanDevice* vulkan_device,
                            D24S8PrecisionProbeResult* out_result);

// Legacy convenience overload preserving call-site compatibility.
bool RunD24S8PrecisionProbe(const ui::vulkan::VulkanDevice* vulkan_device,
                            size_t* out_first_mismatch = nullptr,
                            uint32_t* out_actual_word = nullptr);

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_D24S8_PRECISION_PROBE_H_
