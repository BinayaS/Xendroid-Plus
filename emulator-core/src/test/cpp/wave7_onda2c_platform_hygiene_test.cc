// SPDX-License-Identifier: BSD-3-Clause
// Unit tests for Wave 7 Onda 2C (Platform Hygiene + Clean-Room Present Pre-Rotation).
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef XE_DISABLE_ANDROID_DLOPEN
#define XE_DISABLE_ANDROID_DLOPEN 1
#endif

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES 1
#endif

#include "xenia/game_quirks.h"
#include "xenia/ui/vulkan/shaders/present_prerotate_shaders.h"

namespace {

#define W7_2C_CHECK(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "W7_2C check failed (%s:%d): %s\n", __FILE__,      \
                   __LINE__, #cond);                                          \
      std::abort();                                                           \
    }                                                                         \
  } while (false)

#define W7_2C_CHECK_NEAR(a, b, eps)                                           \
  do {                                                                        \
    const float _a = (a);                                                     \
    const float _b = (b);                                                     \
    if (std::fabs(_a - _b) > (eps)) {                                         \
      std::fprintf(stderr,                                                    \
                   "W7_2C check_near failed (%s:%d): %s (%.6f) vs %s (%.6f)\n",\
                   __FILE__, __LINE__, #a, double(_a), #b, double(_b));       \
      std::abort();                                                           \
    }                                                                         \
  } while (false)

namespace fs = std::filesystem;
namespace vkui = xe::ui::vulkan;
namespace gq = xe::game_quirks;

std::string ReadFileText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_2C_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// ============================================================================
// 1. Clean-Room Present Pre-Rotation Tests
// ============================================================================

void TestPreTransformSelectionAndZeroFgGuard() {
  const VkSurfaceTransformFlagsKHR all_rotations =
      VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR |
      VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR |
      VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR |
      VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR |
      VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_90_BIT_KHR;

  VkSurfaceTransformFlagBitsKHR selected = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;

  // Disabled (default false): always IDENTITY even when surface is rotated 90.
  W7_2C_CHECK(vkui::SelectSwapchainPreTransform(
      false, false, false, all_rotations,
      VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR, selected));
  W7_2C_CHECK(selected == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);

  // Enabled, no ZeroFG, not suspended -> picks 90 / 180 / 270 / 0.
  for (VkSurfaceTransformFlagBitsKHR tf : {
           VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR,
       }) {
    W7_2C_CHECK(vkui::SelectSwapchainPreTransform(
        true, false, false, all_rotations, tf, selected));
    W7_2C_CHECK(selected == tf);
  }

  // ZeroFG requested or active -> MUST force IDENTITY to stay coherent with Device B.
  for (VkSurfaceTransformFlagBitsKHR tf : {
           VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR,
       }) {
    W7_2C_CHECK(vkui::SelectSwapchainPreTransform(
        true, true, false, all_rotations, tf, selected));
    W7_2C_CHECK(selected == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
  }

  // Suspended (non-bilinear final effect or UI drawers) -> MUST force IDENTITY.
  W7_2C_CHECK(vkui::SelectSwapchainPreTransform(
      true, false, true, all_rotations,
      VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR, selected));
  W7_2C_CHECK(selected == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);

  // Mirror transforms are not opted into -> stay IDENTITY when supported.
  W7_2C_CHECK(vkui::SelectSwapchainPreTransform(
      true, false, false, all_rotations,
      VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_90_BIT_KHR, selected));
  W7_2C_CHECK(selected == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);

  // Unsupported bitmask -> returns false cleanly.
  W7_2C_CHECK(!vkui::SelectSwapchainPreTransform(
      true, false, false, 0, VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR, selected));
}

void TestPreRotatedSwapchainExtent() {
  // Typical Android portrait panel (1080x2400) held in landscape:
  // Android WSI reports currentExtent in logical orientation (2400x1080).
  VkSurfaceCapabilitiesKHR android_caps = {};
  android_caps.minImageExtent = {1, 1};
  android_caps.maxImageExtent = {4096, 4096};
  android_caps.currentExtent = {2400, 1080};
  android_caps.supportedTransforms =
      VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR |
      VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR |
      VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR |
      VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
  const VkExtent2D max_fb = {8192, 8192};

  // 90 deg: swap to physical 1080x2400.
  VkSurfaceTransformFlagBitsKHR tf = VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR;
  VkExtent2D ext =
      vkui::ComputePreRotatedSwapchainExtent(2400, 1080, android_caps, max_fb, tf);
  W7_2C_CHECK(tf == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR);
  W7_2C_CHECK(ext.width == 1080 && ext.height == 2400);
  VkExtent2D logical = vkui::GetLogicalExtentForPreTransform(ext, tf);
  W7_2C_CHECK(logical.width == 2400 && logical.height == 1080);

  // 270 deg: swap to physical 1080x2400.
  tf = VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
  ext = vkui::ComputePreRotatedSwapchainExtent(2400, 1080, android_caps, max_fb, tf);
  W7_2C_CHECK(tf == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR);
  W7_2C_CHECK(ext.width == 1080 && ext.height == 2400);
  logical = vkui::GetLogicalExtentForPreTransform(ext, tf);
  W7_2C_CHECK(logical.width == 2400 && logical.height == 1080);

  // 180 deg: dimensions do NOT swap.
  tf = VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR;
  ext = vkui::ComputePreRotatedSwapchainExtent(2400, 1080, android_caps, max_fb, tf);
  W7_2C_CHECK(tf == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR);
  W7_2C_CHECK(ext.width == 2400 && ext.height == 1080);

  // Undefined currentExtent (0xFFFFFFFF): uses requested logical dims then swaps.
  VkSurfaceCapabilitiesKHR undef_caps = android_caps;
  undef_caps.currentExtent = {UINT32_MAX, UINT32_MAX};
  tf = VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR;
  ext = vkui::ComputePreRotatedSwapchainExtent(2400, 1080, undef_caps, max_fb, tf);
  W7_2C_CHECK(ext.width == 1080 && ext.height == 2400);

  // Strict WSI surface where swapped dims violate [minImageExtent, maxImageExtent]:
  // falls back to IDENTITY so the swapchain is never distorted.
  VkSurfaceCapabilitiesKHR strict_caps = android_caps;
  strict_caps.minImageExtent = {2400, 1080};
  strict_caps.maxImageExtent = {2400, 1080};
  tf = VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR;
  ext = vkui::ComputePreRotatedSwapchainExtent(2400, 1080, strict_caps, max_fb, tf);
  W7_2C_CHECK(tf == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
  W7_2C_CHECK(ext.width == 2400 && ext.height == 1080);
}

// Simulates the vertex shader + Vulkan clip-space scanout inverse rotation to
// prove that every logical corner (TL, TR, BL, BR) maps to exact guest UV
// ((0,0), (1,0), (0,1), (1,1)) for 0/90/180/270 degrees, including letterbox
// and negative overscan offsets.
void VerifyPreRotationCorners(int32_t logical_x, int32_t logical_y,
                              uint32_t logical_w, uint32_t logical_h,
                              uint32_t logical_screen_w,
                              uint32_t logical_screen_h,
                              VkSurfaceTransformFlagBitsKHR tf,
                              bool dither) {
  const VkExtent2D phys_ext = vkui::IsPreTransformQuarterTurn(tf)
                                  ? VkExtent2D{logical_screen_h, logical_screen_w}
                                  : VkExtent2D{logical_screen_w, logical_screen_h};
  const vkui::PresentPreRotatePushConstants pc =
      vkui::ComputePreTransformPushConstants(logical_x, logical_y, logical_w,
                                             logical_h, phys_ext, tf, dither);

  W7_2C_CHECK_NEAR(pc.uv_dv_dither[2], dither ? (1.0f / 255.0f) : 0.0f, 1e-7f);

  // Evaluate all 4 triangle-strip vertices (vi = 0..3).
  int matched_corners = 0;
  for (int vi = 0; vi < 4; ++vi) {
    const float sx = float(vi & 1);
    const float sy = float((vi >> 1) & 1);
    const float ndc_x = pc.rect_ndc[0] + sx * pc.rect_ndc[2];
    const float ndc_y = pc.rect_ndc[1] + sy * pc.rect_ndc[3];
    const float u = pc.uv_origin_du[0] + sx * pc.uv_origin_du[2] +
                    sy * pc.uv_dv_dither[0];
    const float v = pc.uv_origin_du[1] + sx * pc.uv_origin_du[3] +
                    sy * pc.uv_dv_dither[1];

    // Inverse of Vulkan clip-space pre-rotation (recover user-upright logical NDC):
    // Forward pre-rotation:
    //   90:  (x_p, y_p) = (-y_l, +x_l) => (x_l, y_l) = (+y_p, -x_p)
    //   180: (x_p, y_p) = (-x_l, -y_l) => (x_l, y_l) = (-x_p, -y_p)
    //   270: (x_p, y_p) = (+y_l, -x_l) => (x_l, y_l) = (-y_p, +x_p)
    float log_ndc_x = ndc_x;
    float log_ndc_y = ndc_y;
    if (tf == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR) {
      log_ndc_x = ndc_y;
      log_ndc_y = -ndc_x;
    } else if (tf == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR) {
      log_ndc_x = -ndc_x;
      log_ndc_y = -ndc_y;
    } else if (tf == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR) {
      log_ndc_x = -ndc_y;
      log_ndc_y = ndc_x;
    }

    const float recovered_log_x = (log_ndc_x + 1.0f) * 0.5f * float(logical_screen_w);
    const float recovered_log_y = (log_ndc_y + 1.0f) * 0.5f * float(logical_screen_h);

    const float expected_log_x = float(logical_x) + u * float(logical_w);
    const float expected_log_y = float(logical_y) + v * float(logical_h);
    W7_2C_CHECK_NEAR(recovered_log_x, expected_log_x, 1e-3f);
    W7_2C_CHECK_NEAR(recovered_log_y, expected_log_y, 1e-3f);

    const int corner_bit = (u > 0.5f ? 1 : 0) | (v > 0.5f ? 2 : 0);
    matched_corners |= (1 << corner_bit);
  }
  W7_2C_CHECK(matched_corners == 0xF);
}

void TestPreRotationGeometryAndLetterbox() {
  for (VkSurfaceTransformFlagBitsKHR tf : {
           VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR,
           VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR,
       }) {
    // Fullscreen 2400x1080.
    VerifyPreRotationCorners(0, 0, 2400, 1080, 2400, 1080, tf, false);
    // Pillarbox 16:9 (1920x1080 centered in 2400x1080).
    VerifyPreRotationCorners(240, 0, 1920, 1080, 2400, 1080, tf, true);
    // Asymmetric letterbox + pillarbox.
    VerifyPreRotationCorners(120, 80, 1600, 900, 2400, 1080, tf, false);
    // Negative overscan cutoff rectangle.
    VerifyPreRotationCorners(-60, -30, 2520, 1140, 2400, 1080, tf, true);
  }

  // Letterbox clear rects: left/right pillarbars on 2400x1080 rotated 90 deg
  // become top/bottom physical bars on 1080x2400.
  VkRect2D left_phys = {};
  VkRect2D right_phys = {};
  W7_2C_CHECK(vkui::ComputePreRotatedClearRect(
      0, 0, 240, 1080, {1080, 2400}, VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR,
      left_phys));
  W7_2C_CHECK(left_phys.offset.x == 0 && left_phys.offset.y == 0 &&
              left_phys.extent.width == 1080 && left_phys.extent.height == 240);

  W7_2C_CHECK(vkui::ComputePreRotatedClearRect(
      2160, 0, 240, 1080, {1080, 2400}, VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR,
      right_phys));
  W7_2C_CHECK(right_phys.offset.x == 0 && right_phys.offset.y == 2160 &&
              right_phys.extent.width == 1080 && right_phys.extent.height == 240);

  // Under 270 deg, logical left bar maps to bottom physical bar (y=2160..2400).
  VkRect2D left_270 = {};
  W7_2C_CHECK(vkui::ComputePreRotatedClearRect(
      0, 0, 240, 1080, {1080, 2400}, VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR,
      left_270));
  W7_2C_CHECK(left_270.offset.x == 0 && left_270.offset.y == 2160 &&
              left_270.extent.width == 1080 && left_270.extent.height == 240);

  // Under 180 deg, logical left bar maps to right bar (x=2160..2400).
  VkRect2D left_180 = {};
  W7_2C_CHECK(vkui::ComputePreRotatedClearRect(
      0, 0, 240, 1080, {2400, 1080}, VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR,
      left_180));
  W7_2C_CHECK(left_180.offset.x == 2160 && left_180.offset.y == 0 &&
              left_180.extent.width == 240 && left_180.extent.height == 1080);
}

void AuditSpirvModule(const uint32_t* words, size_t word_count,
                      uint32_t expected_exec_model,
                      bool require_separate_image_and_sampler) {
  W7_2C_CHECK(word_count >= 5);
  W7_2C_CHECK(words[0] == 0x07230203u);  // SPIR-V magic
  W7_2C_CHECK(words[1] == 0x00010000u);  // SPIR-V 1.0
  const uint32_t bound = words[3];
  W7_2C_CHECK(bound > 1);

  bool saw_entry_point = false;
  bool saw_origin_upper_left = false;
  bool saw_type_image = false;
  bool saw_type_sampler = false;
  bool saw_sampled_image_op = false;
  bool saw_explicit_lod = false;
  uint32_t sampled_image_type_id = 0;
  std::vector<uint32_t> ptr_to_sampled_image_ids;

  size_t pos = 5;
  while (pos < word_count) {
    const uint32_t wc = words[pos] >> 16;
    const uint32_t op = words[pos] & 0xFFFFu;
    W7_2C_CHECK(wc >= 1 && pos + wc <= word_count);

    // OpEntryPoint = 15
    if (op == 15u) {
      W7_2C_CHECK(wc >= 4);
      W7_2C_CHECK(words[pos + 1] == expected_exec_model);
      saw_entry_point = true;
    }
    // OpExecutionMode = 16, OriginUpperLeft = 7
    if (op == 16u && wc >= 3 && words[pos + 2] == 7u) {
      saw_origin_upper_left = true;
    }
    // OpTypeImage = 25
    if (op == 25u) {
      saw_type_image = true;
    }
    // OpTypeSampler = 26
    if (op == 26u) {
      saw_type_sampler = true;
    }
    // OpTypeSampledImage = 27
    if (op == 27u) {
      sampled_image_type_id = words[pos + 1];
    }
    // OpTypePointer = 32: [result_id, storage_class, pointee_type]
    if (op == 32u && wc >= 4) {
      if (sampled_image_type_id != 0 && words[pos + 3] == sampled_image_type_id) {
        ptr_to_sampled_image_ids.push_back(words[pos + 1]);
      }
    }
    // OpVariable = 59: MUST NOT declare a UniformConstant CombinedImageSampler!
    if (op == 59u && wc >= 4) {
      const uint32_t ptr_type = words[pos + 1];
      const uint32_t storage_class = words[pos + 3];
      for (uint32_t bad_ptr : ptr_to_sampled_image_ids) {
        W7_2C_CHECK(!(ptr_type == bad_ptr && storage_class == 0u));
      }
    }
    // OpSampledImage = 86
    if (op == 86u) {
      saw_sampled_image_op = true;
    }
    // OpImageSampleExplicitLod = 88
    if (op == 88u) {
      saw_explicit_lod = true;
    }

    pos += wc;
  }
  W7_2C_CHECK(pos == word_count);
  W7_2C_CHECK(saw_entry_point);
  if (require_separate_image_and_sampler) {
    W7_2C_CHECK(saw_origin_upper_left);
    W7_2C_CHECK(saw_type_image);
    W7_2C_CHECK(saw_type_sampler);
    W7_2C_CHECK(saw_sampled_image_op);
    W7_2C_CHECK(saw_explicit_lod);
    // No UniformConstant pointer to OpTypeSampledImage should exist at all.
    W7_2C_CHECK(ptr_to_sampled_image_ids.empty());
  }
}

void TestCleanRoomSpirvBytecode() {
  AuditSpirvModule(vkui::kPresentPreRotateVertSpirv,
                   sizeof(vkui::kPresentPreRotateVertSpirv) / sizeof(uint32_t),
                   0u /* ExecutionModelVertex */, false);
  AuditSpirvModule(vkui::kPresentPreRotateFragSpirv,
                   sizeof(vkui::kPresentPreRotateFragSpirv) / sizeof(uint32_t),
                   4u /* ExecutionModelFragment */, true);
}

// ============================================================================
// 2. Android 15 SELinux gpu_model / chip_id / Vulkan Properties Fallback Tests
// ============================================================================

void TestAdrenoDetectionAndFallbacks() {
  // String parsing (KGSL sysfs + Vulkan deviceName + freedreno short names).
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno618v1") == 618);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno650v2") == 650);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno (TM) 660") == 660);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno730v1") == 730);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno (TM) 735") == 735);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Turnip Adreno (TM) 735") == 735);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno740v1") == 740);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno (TM) 750") == 750);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno(TM) 825") == 825);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno (TM) 830") == 830);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Adreno X1-85") == 750);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("a650") == 650);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("a830") == 830);

  // Non-Adreno GPUs MUST NOT be misidentified as Adreno.
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Mali-G715-Immortalis MC11") == 0);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Immortalis-G720 MC12") == 0);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("Samsung Xclipse 940") == 0);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("NVIDIA GeForce RTX 4090") == 0);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber("") == 0);
  W7_2C_CHECK(gq::ParseAdrenoModelNumber(nullptr) == 0);

  // KGSL chip_id / Vulkan deviceID decoding across 6xx / 7xx / 8xx.
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x06010800u) == 618);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x06050002u) == 650);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x06060001u) == 660);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x07030001u) == 730);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x43030B00u) == 735);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x43050A00u) == 740);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x43050A01u) == 740);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x43050C01u) == 750);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x43051400u) == 750);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x43051401u) == 750);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x44030000u) == 825);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x44050000u) == 830);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x00000000u) == 0);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0xFFFFFFFFu) == 0);
  W7_2C_CHECK(gq::DecodeAdrenoChipIdToModel(0x10DE2684u) == 0);

  // Generation & >= 750 threshold checks (critical: 735 & 740 are < 750!).
  W7_2C_CHECK(gq::AdrenoGenerationFromModel(650) == 6);
  W7_2C_CHECK(!gq::IsAdreno750OrNewerModel(650));
  W7_2C_CHECK(gq::AdrenoGenerationFromModel(735) == 7);
  W7_2C_CHECK(!gq::IsAdreno750OrNewerModel(735));
  W7_2C_CHECK(!gq::IsAdreno750OrNewerModel(740));
  W7_2C_CHECK(gq::AdrenoGenerationFromModel(750) == 7);
  W7_2C_CHECK(gq::IsAdreno750OrNewerModel(750));
  W7_2C_CHECK(gq::AdrenoGenerationFromModel(825) == 8);
  W7_2C_CHECK(gq::IsAdreno750OrNewerModel(825));
  W7_2C_CHECK(gq::AdrenoGenerationFromModel(830) == 8);
  W7_2C_CHECK(gq::IsAdreno750OrNewerModel(830));
  W7_2C_CHECK(gq::AdrenoGenerationFromModel(0) == 0);
  W7_2C_CHECK(!gq::IsAdreno750OrNewerModel(0));

  // Fallback priority chain:
  // 1. Sysfs readable -> preserved primary.
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  "Adreno650v2", "Adreno830v1", 0x44050000u, 830,
                  gq::kQualcommVulkanVendorId, 0x44050000u,
                  "Adreno (TM) 830") == 650);
  // 2. Android 15 SELinux blocks sysfs -> falls back to KGSL_PROP_GPU_MODEL.
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, "Adreno735v1", 0x43051401u, 750,
                  gq::kQualcommVulkanVendorId, 0x44050000u,
                  "Adreno (TM) 830") == 735);
  // 3. Both sysfs & KGSL_PROP_GPU_MODEL unavailable -> falls back to chip_id.
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  "", "", 0x43030B00u, 0, gq::kQualcommVulkanVendorId,
                  0x43051401u, "Adreno (TM) 750") == 735);
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, nullptr, 0x43051401u, 0, 0, 0, nullptr) == 750);
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, nullptr, 0x44050000u, 0, 0, 0, nullptr) == 830);
  // 4. chip_id 0 -> falls back to gpu_id.
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, nullptr, 0, 825, 0, 0, nullptr) == 825);
  // 5. All kernel paths blocked -> falls back to Vulkan deviceName / deviceID.
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, nullptr, 0, 0, gq::kQualcommVulkanVendorId, 0,
                  "Adreno (TM) 830") == 830);
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, nullptr, 0, 0, gq::kQualcommVulkanVendorId,
                  0x43030B00u, "Qualcomm GPU") == 735);
  // Non-Qualcomm Vulkan vendorID with numeric deviceID must not match.
  W7_2C_CHECK(gq::ResolveAdrenoModelWithFallbacks(
                  nullptr, nullptr, 0, 0, 0x13B5u, 0x43051401u,
                  "Mali-G715") == 0);

  // Process-wide recorded Vulkan device properties cache.
  gq::ResetRecordedVulkanAdrenoModelForTest();
  W7_2C_CHECK(gq::GetRecordedVulkanAdrenoModel() == 0);
  gq::RecordAdrenoVulkanDeviceProperties(0x13B5u, 0x44050000u, "Mali-G715");
  W7_2C_CHECK(gq::GetRecordedVulkanAdrenoModel() == 0);
  gq::RecordAdrenoVulkanDeviceProperties(gq::kQualcommVulkanVendorId,
                                         0x44030000u, "Turnip Adreno (TM) 825");
  W7_2C_CHECK(gq::GetRecordedVulkanAdrenoModel() == 825);
  gq::ResetRecordedVulkanAdrenoModelForTest();
}

// ============================================================================
// 3. surface_detach ANR Timeout & Zero-UAF ANativeWindow Refcount Model Tests
// ============================================================================

struct FakeNativeWindow {
  std::atomic<int> refcount{1};
  std::atomic<bool> destroyed{false};
  std::atomic<bool> uaf_detected{false};

  void Acquire() {
    const int prev = refcount.fetch_add(1, std::memory_order_acq_rel);
    if (prev <= 0 || destroyed.load(std::memory_order_acquire)) {
      uaf_detected.store(true, std::memory_order_release);
    }
  }
  void Release() {
    const int prev = refcount.fetch_sub(1, std::memory_order_acq_rel);
    if (prev <= 0) {
      uaf_detected.store(true, std::memory_order_release);
      return;
    }
    if (prev == 1) {
      destroyed.store(true, std::memory_order_release);
    }
  }
  void UseInDetach() {
    if (refcount.load(std::memory_order_acquire) <= 0 ||
        destroyed.load(std::memory_order_acquire)) {
      uaf_detected.store(true, std::memory_order_release);
    }
  }
};

struct SurfaceDetachHarness {
  std::mutex mtx;
  std::condition_variable worker_cv;
  std::condition_variable done_cv;
  std::deque<std::pair<uint64_t, std::function<void()>>> queue;
  uint64_t next_ticket = 0;
  uint64_t completed_ticket = 0;
  bool stop = false;
  std::thread worker;

  SurfaceDetachHarness() {
    worker = std::thread([this]() {
      for (;;) {
        std::pair<uint64_t, std::function<void()>> item;
        {
          std::unique_lock<std::mutex> lk(mtx);
          worker_cv.wait(lk, [&]() { return stop || !queue.empty(); });
          if (stop && queue.empty()) return;
          item = std::move(queue.front());
          queue.pop_front();
        }
        item.second();
        {
          std::lock_guard<std::mutex> lk(mtx);
          completed_ticket = item.first;
        }
        done_cv.notify_all();
      }
    });
  }

  ~SurfaceDetachHarness() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    worker_cv.notify_all();
    worker.join();
  }

  // Mirrors xendroid_emu.cpp surface_detach(): acquires an extra ref retained
  // by the async closure so a timed-out UI thread never frees the window while
  // main_thr is still running DetachSurface().
  bool DetachWithTimeout(FakeNativeWindow*& active_window, int detach_work_ms,
                         int timeout_ms) {
    FakeNativeWindow* old = active_window;
    active_window = nullptr;

    std::shared_ptr<FakeNativeWindow> async_ref;
    if (old) {
      old->Acquire();
      async_ref.reset(old, [](FakeNativeWindow* w) {
        if (w) w->Release();
      });
    }

    uint64_t ticket = 0;
    {
      std::lock_guard<std::mutex> lk(mtx);
      ticket = ++next_ticket;
      queue.emplace_back(
          ticket, [old, detach_work_ms, retained = std::move(async_ref)]() mutable {
            if (detach_work_ms > 0) {
              std::this_thread::sleep_for(
                  std::chrono::milliseconds(detach_work_ms));
            }
            if (old) {
              old->UseInDetach();
            }
            retained.reset();
          });
    }
    worker_cv.notify_one();

    std::unique_lock<std::mutex> lk(mtx);
    const bool completed = done_cv.wait_for(
        lk, std::chrono::milliseconds(timeout_ms),
        [&]() { return completed_ticket >= ticket; });
    lk.unlock();

    if (old) {
      old->Release();
    }
    return completed;
  }

  void WaitIdle() {
    std::unique_lock<std::mutex> lk(mtx);
    done_cv.wait(lk, [&]() { return completed_ticket >= next_ticket; });
  }
};

void TestSurfaceDetachTimeoutAndZeroUaf() {
  SurfaceDetachHarness harness;

  // Case 1: Normal completion well within timeout.
  {
    FakeNativeWindow win;
    FakeNativeWindow* active = &win;
    const bool completed = harness.DetachWithTimeout(active, 5, 500);
    W7_2C_CHECK(completed);
    W7_2C_CHECK(active == nullptr);
    W7_2C_CHECK(win.refcount.load() == 0);
    W7_2C_CHECK(win.destroyed.load());
    W7_2C_CHECK(!win.uaf_detected.load());
  }

  // Case 2: Slow main_thr exceeds UI-thread timeout -> caller returns promptly
  // WITHOUT ANR, window stays alive (refcount == 1) during async detach, and
  // releases cleanly to 0 strictly after DetachSurface finishes.
  {
    FakeNativeWindow win;
    FakeNativeWindow* active = &win;
    const auto t0 = std::chrono::steady_clock::now();
    const bool completed = harness.DetachWithTimeout(active, 160, 40);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();

    W7_2C_CHECK(!completed);
    W7_2C_CHECK(elapsed_ms >= 30 && elapsed_ms < 140);
    W7_2C_CHECK(active == nullptr);
    // Crucial zero-UAF invariant: window is STILL ALIVE while async detach runs!
    W7_2C_CHECK(win.refcount.load() == 1);
    W7_2C_CHECK(!win.destroyed.load());
    W7_2C_CHECK(!win.uaf_detected.load());

    harness.WaitIdle();
    W7_2C_CHECK(win.refcount.load() == 0);
    W7_2C_CHECK(win.destroyed.load());
    W7_2C_CHECK(!win.uaf_detected.load());
  }

  // Case 3: Post-timeout surface_attach followed by surface_detach BEFORE
  // main_thr drains UpdateSurface(): CreateSurfaceImpl MUST observe window ==
  // nullptr and skip vkCreateAndroidSurfaceKHR (zero null-window VUID / crash),
  // and DetachSurface still releases the retained ANativeWindow cleanly.
  {
    FakeNativeWindow win;
    FakeNativeWindow* active_window = &win;
    std::mutex window_mtx;
    std::atomic<int> vk_create_surface_calls{0};
    std::atomic<bool> saw_null_create_surface{false};

    // Block main_thr temporarily with a slow barrier task.
    std::atomic<bool> release_stall{false};
    {
      std::lock_guard<std::mutex> lk(harness.mtx);
      const uint64_t stall_ticket = ++harness.next_ticket;
      harness.queue.emplace_back(stall_ticket, [&]() {
        while (!release_stall.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
      });
    }
    harness.worker_cv.notify_one();

    // Enqueue UpdateSurface (mirrors surface_attach timing out before drain).
    uint64_t attach_ticket = 0;
    {
      std::lock_guard<std::mutex> lk(harness.mtx);
      attach_ticket = ++harness.next_ticket;
      harness.queue.emplace_back(attach_ticket, [&]() {
        std::lock_guard<std::mutex> wlk(window_mtx);
        FakeNativeWindow* w = active_window;
        if (!w) {
          saw_null_create_surface.store(true, std::memory_order_release);
          return;  // Mirrors CreateSurfaceImpl returning nullptr when !window.
        }
        vk_create_surface_calls.fetch_add(1, std::memory_order_acq_rel);
        w->UseInDetach();
      });
    }
    harness.worker_cv.notify_one();
    {
      std::unique_lock<std::mutex> lk(harness.mtx);
      const bool attach_done = harness.done_cv.wait_for(
          lk, std::chrono::milliseconds(25),
          [&]() { return harness.completed_ticket >= attach_ticket; });
      W7_2C_CHECK(!attach_done);
    }

    // Now surface_detach runs on UI thread BEFORE UpdateSurface drains:
    // clears active_window = nullptr immediately and retains extra ref for
    // async DetachSurface.
    FakeNativeWindow* detached_old = nullptr;
    {
      std::lock_guard<std::mutex> wlk(window_mtx);
      detached_old = active_window;
      active_window = nullptr;
    }
    W7_2C_CHECK(detached_old == &win);
    win.Acquire();
    std::shared_ptr<FakeNativeWindow> async_ref(
        detached_old, [](FakeNativeWindow* w) {
          if (w) w->Release();
        });
    {
      std::lock_guard<std::mutex> lk(harness.mtx);
      const uint64_t detach_ticket = ++harness.next_ticket;
      harness.queue.emplace_back(
          detach_ticket, [detached_old, retained = std::move(async_ref)]() mutable {
            detached_old->UseInDetach();
            retained.reset();
          });
    }
    harness.worker_cv.notify_one();
    // Caller releases its original ref; window remains alive via retained ref.
    detached_old->Release();
    W7_2C_CHECK(win.refcount.load() == 1 && !win.destroyed.load());

    // Unblock main_thr and verify UpdateSurface safely skipped null creation,
    // followed by clean DetachSurface release.
    release_stall.store(true, std::memory_order_release);
    harness.WaitIdle();
    W7_2C_CHECK(saw_null_create_surface.load());
    W7_2C_CHECK(vk_create_surface_calls.load() == 0);
    W7_2C_CHECK(win.refcount.load() == 0 && win.destroyed.load());
    W7_2C_CHECK(!win.uaf_detected.load());
  }

  // Case 4: LifecyclePauseController PendingDesiredPaused() synchronization
  // prevents foreground freeze (Scenario A: Pause queued behind slow Resume)
  // and background unfreeze (Scenario B: Resume queued behind slow Pause).
  {
    struct FakePauseController {
      std::mutex mtx;
      std::condition_variable worker_cv;
      std::condition_variable done_cv;
      struct Cmd {
        bool pause;
        int work_ms;
        uint64_t seq;
      };
      std::deque<Cmd> queue;
      uint64_t enqueued_seq = 0;
      uint64_t completed_seq = 0;
      bool last_enqueued_paused = false;
      std::atomic<bool> emu_paused{false};
      std::vector<int> trace;
      bool stop = false;
      std::thread worker;

      FakePauseController() {
        worker = std::thread([this]() {
          for (;;) {
            Cmd cmd = {};
            {
              std::unique_lock<std::mutex> lk(mtx);
              worker_cv.wait(lk, [&]() { return stop || !queue.empty(); });
              if (stop && queue.empty()) return;
              cmd = queue.front();
              queue.pop_front();
            }
            if (cmd.work_ms > 0) {
              std::this_thread::sleep_for(std::chrono::milliseconds(cmd.work_ms));
            }
            emu_paused.store(cmd.pause, std::memory_order_release);
            {
              std::lock_guard<std::mutex> lk(mtx);
              trace.push_back(cmd.pause ? 1 : 0);
              completed_seq = cmd.seq;
            }
            done_cv.notify_all();
          }
        });
      }
      ~FakePauseController() {
        {
          std::lock_guard<std::mutex> lk(mtx);
          stop = true;
        }
        worker_cv.notify_all();
        worker.join();
      }
      std::optional<bool> PendingDesiredPaused() {
        std::lock_guard<std::mutex> lk(mtx);
        if (completed_seq < enqueued_seq) {
          return last_enqueued_paused;
        }
        return std::nullopt;
      }
      bool EffectiveIsPaused() {
        if (auto pending = PendingDesiredPaused(); pending.has_value()) {
          return *pending;
        }
        return emu_paused.load(std::memory_order_acquire);
      }
      bool Request(bool pause, int work_ms, int timeout_ms) {
        uint64_t ticket = 0;
        {
          std::lock_guard<std::mutex> lk(mtx);
          ticket = ++enqueued_seq;
          last_enqueued_paused = pause;
          queue.push_back(Cmd{pause, work_ms, ticket});
        }
        worker_cv.notify_one();
        std::unique_lock<std::mutex> lk(mtx);
        return done_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                [&]() { return completed_seq >= ticket; });
      }
      void WaitIdle() {
        std::unique_lock<std::mutex> lk(mtx);
        done_cv.wait(lk, [&]() { return completed_seq >= enqueued_seq; });
      }
    };

    // Scenario A: Pause queued behind slow Resume times out ->
    // EffectiveIsPaused() MUST report true so foreground resumeIfPaused()
    // enqueues Resume and does NOT freeze the game in foreground!
    {
      FakePauseController ctrl;
      ctrl.emu_paused.store(false);
      // Kick off slow Resume (120 ms) and return on 15 ms timeout.
      W7_2C_CHECK(!ctrl.Request(false, 120, 15));
      // Background pause queues Pause behind slow Resume and times out too.
      W7_2C_CHECK(!ctrl.Request(true, 10, 15));
      // emu_paused is still false, yet EffectiveIsPaused() MUST be true!
      W7_2C_CHECK(ctrl.EffectiveIsPaused());
      // Foreground resumeIfPaused() checks EffectiveIsPaused() -> enqueues Resume.
      if (ctrl.EffectiveIsPaused()) {
        ctrl.Request(false, 5, 500);
      }
      ctrl.WaitIdle();
      W7_2C_CHECK(!ctrl.emu_paused.load());
      W7_2C_CHECK(!ctrl.EffectiveIsPaused());
      W7_2C_CHECK(ctrl.trace.size() == 3 && ctrl.trace[0] == 0 &&
                  ctrl.trace[1] == 1 && ctrl.trace[2] == 0);
    }

    // Scenario B: Resume queued behind slow Pause times out ->
    // EffectiveIsPaused() MUST report false so background pauseForLifecycle()
    // (!isPaused()) enqueues Pause and does NOT leave game running in background!
    {
      FakePauseController ctrl;
      ctrl.emu_paused.store(true);
      W7_2C_CHECK(!ctrl.Request(true, 120, 15));
      W7_2C_CHECK(!ctrl.Request(false, 10, 15));
      W7_2C_CHECK(!ctrl.EffectiveIsPaused());
      if (!ctrl.EffectiveIsPaused()) {
        ctrl.Request(true, 5, 500);
      }
      ctrl.WaitIdle();
      W7_2C_CHECK(ctrl.emu_paused.load());
      W7_2C_CHECK(ctrl.EffectiveIsPaused());
      W7_2C_CHECK(ctrl.trace.size() == 3 && ctrl.trace[0] == 1 &&
                  ctrl.trace[1] == 0 && ctrl.trace[2] == 1);
    }
  }
}

// ============================================================================
// 4. Repository Source-Contract Checks (JNI, FpsOverlay, PreTransform Default)
// ============================================================================

void TestSourceContracts() {
  const fs::path root = fs::current_path();

  // CheckJNI fix: set_framerate_limit / get_framerate_limit registered on
  // xendroid/emulator/Emulator (emulator.cpp), NOT xendroid/compose/Emulator.
  const std::string emu_cpp =
      ReadFileText(root / "emulator-core/src/main/cpp/emulator.cpp");
  const std::string emu_xd_cpp =
      ReadFileText(root / "emulator-core/src/main/cpp/emulator_xendroid.cpp");
  W7_2C_CHECK(emu_cpp.find("\"set_framerate_limit\"") != std::string::npos);
  W7_2C_CHECK(emu_cpp.find("\"get_framerate_limit\"") != std::string::npos);
  W7_2C_CHECK(emu_xd_cpp.find("\"set_framerate_limit\"") == std::string::npos);
  W7_2C_CHECK(emu_xd_cpp.find("\"get_framerate_limit\"") == std::string::npos);

  // HUD KGSL SELinux flood fix: FpsOverlay uses SessionKgslMemoryReader latch.
  const std::string fps_kt =
      ReadFileText(root / "app/src/main/java/xendroid/compose/FpsOverlay.kt");
  W7_2C_CHECK(fps_kt.find("class KgslMemoryReader") != std::string::npos);
  W7_2C_CHECK(fps_kt.find("SessionKgslMemoryReader.readBytes()") !=
              std::string::npos);
  W7_2C_CHECK(fps_kt.find("KgslMemory.parse(File(KgslMemory.PATH).readText())") ==
              std::string::npos);
  W7_2C_CHECK(fs::exists(
      root / "app/src/test/java/xendroid/compose/KgslMemoryReaderTest.kt"));

  // Pre-rotation default MUST stay false & clean-room (zero COMBINED_IMAGE_SAMPLER
  // in present_prerotate, zero kiwi references).
  const std::string presenter_cc = ReadFileText(
      root / "emulator-core/src/main/cpp/xenia/src/xenia/ui/vulkan/vulkan_presenter.cc");
  W7_2C_CHECK(presenter_cc.find("vulkan_swapchain_pretransform, false") !=
              std::string::npos);
  W7_2C_CHECK(presenter_cc.find("present_prerotate_shaders.h") !=
              std::string::npos);
  W7_2C_CHECK(presenter_cc.find("CreatePresentPreRotatePipeline") !=
              std::string::npos);
  W7_2C_CHECK(presenter_cc.find("RecordAdrenoVulkanDeviceProperties") !=
              std::string::npos);
  W7_2C_CHECK(presenter_cc.find("kiwi_present_rotation") == std::string::npos);
  W7_2C_CHECK(presenter_cc.find("kiwi_rotate") == std::string::npos);

  // ANR timeout guard contracts in xendroid_emu.cpp and EmulatorHostActivity.kt.
  const std::string xd_emu_cpp =
      ReadFileText(root / "emulator-core/src/main/cpp/xendroid_emu.cpp");
  W7_2C_CHECK(xd_emu_cpp.find("kSurfaceDetachTimeoutMs") != std::string::npos);
  W7_2C_CHECK(xd_emu_cpp.find("pthread_cond_timedwait") != std::string::npos);
  W7_2C_CHECK(xd_emu_cpp.find("pthread_condattr_setclock(&cond_attr, CLOCK_MONOTONIC)") !=
              std::string::npos);
  W7_2C_CHECK(xd_emu_cpp.find("ANativeWindow_acquire") != std::string::npos);
  W7_2C_CHECK(xd_emu_cpp.find("LifecyclePauseController") != std::string::npos);
  W7_2C_CHECK(xd_emu_cpp.find("PendingDesiredPaused()") != std::string::npos);
  W7_2C_CHECK(xd_emu_cpp.find("CreateSurfaceImpl: ae::window is null") !=
              std::string::npos);

  const std::string host_kt = ReadFileText(
      root / "app/src/main/java/xendroid/compose/EmulatorHostActivity.kt");
  W7_2C_CHECK(host_kt.find("detachSurface slow/timed-out") != std::string::npos);
  W7_2C_CHECK(host_kt.find("guest lifecycle pause slow/timed-out") !=
              std::string::npos);
}

}  // namespace

int main() {
  TestPreTransformSelectionAndZeroFgGuard();
  TestPreRotatedSwapchainExtent();
  TestPreRotationGeometryAndLetterbox();
  TestCleanRoomSpirvBytecode();
  TestAdrenoDetectionAndFallbacks();
  TestSurfaceDetachTimeoutAndZeroUaf();
  TestSourceContracts();
  std::printf("wave7_onda2c_platform_hygiene_test: ALL PASS\n");
  return 0;
}
