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

inline constexpr uint32_t kD24S8ProbeValues[kD24S8ProbeValueCount] = {
    0x000001u, 0x000002u, 0x000100u, 0x3FFFFFu,
    0x7FFFFFu, 0x800000u, 0xFFFFFDu, 0xFFFFFEu,
};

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

// Executes the one-shot shader-less Vulkan 1.0 precision probe on the graphics
// queue. Returns true iff all 8 24-bit UNORM values round-trip bit-exactly.
bool RunD24S8PrecisionProbe(const ui::vulkan::VulkanDevice* vulkan_device,
                            size_t* out_first_mismatch = nullptr,
                            uint32_t* out_actual_word = nullptr);

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_D24S8_PRECISION_PROBE_H_
