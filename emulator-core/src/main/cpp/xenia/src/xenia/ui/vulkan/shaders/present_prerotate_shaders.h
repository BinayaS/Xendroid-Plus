// SPDX-License-Identifier: BSD-3-Clause
// Clean-room Vulkan swapchain present pre-rotation shaders and math helpers
// for XenDroid Plus, derived strictly from the public Khronos Vulkan WSI
// specification (VkSurfaceTransformFlagBitsKHR) and VulkanPresenter's
// existing single-pass swapchain architecture.
//
// Design invariants:
// - Single swapchain render pass (no extra intermediate render pass).
// - Separate VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE (binding 0) and immutable
//   VK_DESCRIPTOR_TYPE_SAMPLER (binding 1) — zero COMBINED_IMAGE_SAMPLER.
// - Disabled when ZeroFG is requested or active on Device B.
#ifndef XENIA_UI_VULKAN_SHADERS_PRESENT_PREROTATE_SHADERS_H_
#define XENIA_UI_VULKAN_SHADERS_PRESENT_PREROTATE_SHADERS_H_

#include <algorithm>
#include <cstdint>
#include <utility>

#include <vulkan/vulkan_core.h>

namespace xe {
namespace ui {
namespace vulkan {

// 48-byte push constant block shared by present_prerotate.{vert,frag}.
struct PresentPreRotatePushConstants {
  // Physical swapchain NDC rectangle: (x_ndc, y_ndc, width_ndc, height_ndc).
  float rect_ndc[4];
  // xy = UV at physical quad corner s=(0,0); zw = UV delta for +s.x.
  float uv_origin_du[4];
  // xy = UV delta for +s.y; z = dither scale (0.0 or 1.0/255.0); w = 0.0.
  float uv_dv_dither[4];
};
static_assert(sizeof(PresentPreRotatePushConstants) == 48,
              "PresentPreRotatePushConstants must match 3xvec4 SPIR-V layout");

struct PresentSignedRect {
  int32_t x;
  int32_t y;
  uint32_t width;
  uint32_t height;
};

struct PresentPreRotateUVBasis {
  float origin_u;
  float origin_v;
  float du_x;
  float du_y;
  float dv_x;
  float dv_y;
};

inline constexpr bool IsPreTransformQuarterTurn(
    VkSurfaceTransformFlagBitsKHR transform) {
  return transform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
         transform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
}

inline constexpr bool IsPreTransformRotation(
    VkSurfaceTransformFlagBitsKHR transform) {
  return transform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
         transform == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR ||
         transform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
}

inline constexpr bool IsSupportedPreRotationTransform(
    VkSurfaceTransformFlagBitsKHR transform) {
  return transform == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR ||
         IsPreTransformRotation(transform);
}

// Selects VkSwapchainCreateInfoKHR::preTransform cleanly.
// Forces IDENTITY (when supported) whenever pre-rotation is disabled,
// suspended (e.g. non-bilinear final effect or internal UI drawers), or
// ZeroFG is requested/active so Device B stays 100% orientation-coherent.
inline bool SelectSwapchainPreTransform(
    bool pretransform_enabled, bool zerofg_active_or_requested,
    bool pretransform_suspended, VkSurfaceTransformFlagsKHR supported_transforms,
    VkSurfaceTransformFlagBitsKHR current_transform,
    VkSurfaceTransformFlagBitsKHR& pre_transform_out) {
  if (pretransform_enabled && !zerofg_active_or_requested &&
      !pretransform_suspended &&
      IsSupportedPreRotationTransform(current_transform) &&
      (supported_transforms & current_transform) != 0) {
    pre_transform_out = current_transform;
    return true;
  }
  if (supported_transforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) {
    pre_transform_out = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    return true;
  }
  if (supported_transforms & VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR) {
    pre_transform_out = VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR;
    return true;
  }
  if (supported_transforms & current_transform) {
    pre_transform_out = current_transform;
    return true;
  }
  return false;
}

// Computes physical swapchain imageExtent for the selected preTransform.
// Per Vulkan WSI / Android pre-rotation rules, surface_capabilities.currentExtent
// is reported in current (logical) orientation; for 90/270-degree preTransform
// we swap width and height so the swapchain matches the native physical buffer.
// If a strict WSI surface cannot accommodate the swapped dimensions within
// [minImageExtent, min(maxImageExtent, max_framebuffer_extent)], falls back to
// IDENTITY when supported rather than creating a distorted swapchain.
inline VkExtent2D ComputePreRotatedSwapchainExtent(
    uint32_t requested_logical_width, uint32_t requested_logical_height,
    const VkSurfaceCapabilitiesKHR& surface_capabilities,
    VkExtent2D max_framebuffer_extent,
    VkSurfaceTransformFlagBitsKHR& pre_transform_io) {
  const uint32_t max_w = std::min(max_framebuffer_extent.width,
                                  surface_capabilities.maxImageExtent.width);
  const uint32_t max_h = std::min(max_framebuffer_extent.height,
                                  surface_capabilities.maxImageExtent.height);
  const auto clamp_extent = [&](uint32_t w, uint32_t h) -> VkExtent2D {
    VkExtent2D out = {};
    out.width = std::min(
        std::max(std::min(w, max_framebuffer_extent.width),
                 surface_capabilities.minImageExtent.width),
        surface_capabilities.maxImageExtent.width);
    out.height = std::min(
        std::max(std::min(h, max_framebuffer_extent.height),
                 surface_capabilities.minImageExtent.height),
        surface_capabilities.maxImageExtent.height);
    return out;
  };

  VkExtent2D logical_extent = {};
  if (surface_capabilities.currentExtent.width != UINT32_MAX &&
      surface_capabilities.currentExtent.height != UINT32_MAX &&
      surface_capabilities.currentExtent.width > 0 &&
      surface_capabilities.currentExtent.height > 0) {
    logical_extent = surface_capabilities.currentExtent;
  } else {
    logical_extent = {requested_logical_width, requested_logical_height};
  }

  if (IsPreTransformQuarterTurn(pre_transform_io)) {
    const uint32_t swapped_w = logical_extent.height;
    const uint32_t swapped_h = logical_extent.width;
    const bool swapped_fits =
        swapped_w >= surface_capabilities.minImageExtent.width &&
        swapped_w <= max_w &&
        swapped_h >= surface_capabilities.minImageExtent.height &&
        swapped_h <= max_h;
    if (swapped_fits) {
      return VkExtent2D{swapped_w, swapped_h};
    }
    // Strict WSI surface (e.g. minImageExtent == maxImageExtent == currentExtent):
    // fall back to IDENTITY if supported so aspect ratio stays undistorted.
    if (surface_capabilities.supportedTransforms &
        VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) {
      pre_transform_io = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
      return clamp_extent(logical_extent.width, logical_extent.height);
    }
    return clamp_extent(swapped_w, swapped_h);
  }

  return clamp_extent(requested_logical_width, requested_logical_height);
}

// Returns the logical (user-upright) extent corresponding to a physical
// swapchain extent and active preTransform.
inline VkExtent2D GetLogicalExtentForPreTransform(
    VkExtent2D physical_extent, VkSurfaceTransformFlagBitsKHR pre_transform) {
  if (IsPreTransformQuarterTurn(pre_transform)) {
    return VkExtent2D{physical_extent.height, physical_extent.width};
  }
  return physical_extent;
}

// Maps a rectangle in logical (upright, Y-down) screen coordinates
// [0..logical_width] x [0..logical_height] to physical swapchain coordinates
// pre-rotated by `pre_transform` (matching Vulkan clip-space Z rotation).
// Supports negative x/y (overscan crop).
inline PresentSignedRect TransformRectForPreTransform(
    int32_t logical_x, int32_t logical_y, uint32_t logical_w,
    uint32_t logical_h, uint32_t logical_screen_w, uint32_t logical_screen_h,
    VkSurfaceTransformFlagBitsKHR pre_transform) {
  const int64_t x = logical_x;
  const int64_t y = logical_y;
  const int64_t w = logical_w;
  const int64_t h = logical_h;
  const int64_t sw = logical_screen_w;
  const int64_t sh = logical_screen_h;
  switch (pre_transform) {
    case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
      // 90 deg CW in Y-down screen space: x_p = H_L - y_L, y_p = x_L.
      return PresentSignedRect{int32_t(sh - (y + h)), int32_t(x), logical_h,
                               logical_w};
    case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
      // 180 deg in Y-down screen space: x_p = W_L - x_L, y_p = H_L - y_L.
      return PresentSignedRect{int32_t(sw - (x + w)), int32_t(sh - (y + h)),
                               logical_w, logical_h};
    case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
      // 270 deg CW (90 deg CCW) in Y-down screen space: x_p = y_L, y_p = W_L - x_L.
      return PresentSignedRect{int32_t(y), int32_t(sw - (x + w)), logical_h,
                               logical_w};
    default:
      return PresentSignedRect{logical_x, logical_y, logical_w, logical_h};
  }
}

// Returns the UV mapping basis (uv = origin + s.x * du + s.y * dv) for a
// physical quad corner s in [0,1]^2 such that the logical top-left (UV 0,0)
// lands at the pre-rotated physical position of logical top-left.
inline constexpr PresentPreRotateUVBasis ComputePreTransformUVBasis(
    VkSurfaceTransformFlagBitsKHR pre_transform) {
  switch (pre_transform) {
    case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
      // Physical TL -> logical BL (0,1); TR -> TL (0,0); BL -> BR (1,1); BR -> TR (1,0).
      return PresentPreRotateUVBasis{0.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f};
    case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
      // Physical TL -> logical BR (1,1); TR -> BL (0,1); BL -> TR (1,0); BR -> TL (0,0).
      return PresentPreRotateUVBasis{1.0f, 1.0f, -1.0f, 0.0f, 0.0f, -1.0f};
    case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
      // Physical TL -> logical TR (1,0); TR -> BR (1,1); BL -> TL (0,0); BR -> BL (0,1).
      return PresentPreRotateUVBasis{1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f};
    default:
      return PresentPreRotateUVBasis{0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
  }
}

// Builds the 48-byte push constants for the single-pass pre-rotated draw.
inline PresentPreRotatePushConstants ComputePreTransformPushConstants(
    int32_t logical_x, int32_t logical_y, uint32_t logical_w,
    uint32_t logical_h, VkExtent2D physical_swapchain_extent,
    VkSurfaceTransformFlagBitsKHR pre_transform, bool enable_8bpc_dither) {
  const VkExtent2D logical_screen =
      GetLogicalExtentForPreTransform(physical_swapchain_extent, pre_transform);
  const PresentSignedRect phys = TransformRectForPreTransform(
      logical_x, logical_y, logical_w, logical_h, logical_screen.width,
      logical_screen.height, pre_transform);
  const PresentPreRotateUVBasis uv = ComputePreTransformUVBasis(pre_transform);

  const float x_to_ndc = 2.0f / float(physical_swapchain_extent.width);
  const float y_to_ndc = 2.0f / float(physical_swapchain_extent.height);

  PresentPreRotatePushConstants pc = {};
  pc.rect_ndc[0] = -1.0f + float(phys.x) * x_to_ndc;
  pc.rect_ndc[1] = -1.0f + float(phys.y) * y_to_ndc;
  pc.rect_ndc[2] = float(phys.width) * x_to_ndc;
  pc.rect_ndc[3] = float(phys.height) * y_to_ndc;

  pc.uv_origin_du[0] = uv.origin_u;
  pc.uv_origin_du[1] = uv.origin_v;
  pc.uv_origin_du[2] = uv.du_x;
  pc.uv_origin_du[3] = uv.du_y;

  pc.uv_dv_dither[0] = uv.dv_x;
  pc.uv_dv_dither[1] = uv.dv_y;
  pc.uv_dv_dither[2] = enable_8bpc_dither ? (1.0f / 255.0f) : 0.0f;
  pc.uv_dv_dither[3] = 0.0f;
  return pc;
}

// Clamps a pre-rotated letterbox clear rectangle safely to swapchain bounds.
inline bool ComputePreRotatedClearRect(
    uint32_t logical_x, uint32_t logical_y, uint32_t logical_w,
    uint32_t logical_h, VkExtent2D physical_swapchain_extent,
    VkSurfaceTransformFlagBitsKHR pre_transform, VkRect2D& rect_out) {
  const VkExtent2D logical_screen =
      GetLogicalExtentForPreTransform(physical_swapchain_extent, pre_transform);
  const PresentSignedRect phys = TransformRectForPreTransform(
      int32_t(logical_x), int32_t(logical_y), logical_w, logical_h,
      logical_screen.width, logical_screen.height, pre_transform);
  const int64_t x0 = std::clamp<int64_t>(phys.x, 0,
                                         physical_swapchain_extent.width);
  const int64_t y0 = std::clamp<int64_t>(phys.y, 0,
                                         physical_swapchain_extent.height);
  const int64_t x1 = std::clamp<int64_t>(int64_t(phys.x) + int64_t(phys.width),
                                         0, physical_swapchain_extent.width);
  const int64_t y1 = std::clamp<int64_t>(int64_t(phys.y) + int64_t(phys.height),
                                         0, physical_swapchain_extent.height);
  if (x1 <= x0 || y1 <= y0) {
    rect_out = {};
    return false;
  }
  rect_out.offset.x = int32_t(x0);
  rect_out.offset.y = int32_t(y0);
  rect_out.extent.width = uint32_t(x1 - x0);
  rect_out.extent.height = uint32_t(y1 - y0);
  return true;
}

// Clean-room SPIR-V 1.0 vertex shader (matches present_prerotate.vert).
inline constexpr uint32_t kPresentPreRotateVertSpirv[366] = {
    0x07230203u, 0x00010000u, 0x00000000u, 0x00000037u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0008000Fu, 0x00000000u,
    0x00000011u, 0x6E69616Du, 0x00000000u, 0x0000000Au, 0x0000000Du, 0x0000000Fu,
    0x00030003u, 0x00000002u, 0x000001C2u, 0x00090005u, 0x00000006u, 0x73657250u,
    0x50746E65u, 0x6F526572u, 0x65746174u, 0x736E6F43u, 0x746E6174u, 0x00000073u,
    0x00060006u, 0x00000006u, 0x00000000u, 0x74636572u, 0x63646E5Fu, 0x00000000u,
    0x00070006u, 0x00000006u, 0x00000001u, 0x6F5F7675u, 0x69676972u, 0x75645F6Eu,
    0x00000000u, 0x00070006u, 0x00000006u, 0x00000002u, 0x645F7675u, 0x69645F76u,
    0x72656874u, 0x00000000u, 0x00030005u, 0x00000008u, 0x00006370u, 0x00060005u,
    0x0000000Au, 0x565F6C67u, 0x65747265u, 0x646E4978u, 0x00007865u, 0x00060005u,
    0x0000000Bu, 0x505F6C67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u,
    0x0000000Bu, 0x00000000u, 0x505F6C67u, 0x7469736Fu, 0x006E6F69u, 0x00040005u,
    0x0000000Du, 0x6F5F6C67u, 0x00007475u, 0x00040005u, 0x0000000Fu, 0x5F74756Fu,
    0x00007675u, 0x00040005u, 0x00000011u, 0x6E69616Du, 0x00000000u, 0x00030047u,
    0x00000006u, 0x00000002u, 0x00050048u, 0x00000006u, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00050048u, 0x00000006u, 0x00000001u, 0x00000023u, 0x00000010u,
    0x00050048u, 0x00000006u, 0x00000002u, 0x00000023u, 0x00000020u, 0x00040047u,
    0x0000000Au, 0x0000000Bu, 0x0000002Au, 0x00030047u, 0x0000000Bu, 0x00000002u,
    0x00050048u, 0x0000000Bu, 0x00000000u, 0x0000000Bu, 0x00000000u, 0x00040047u,
    0x0000000Fu, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000001u, 0x00030016u,
    0x00000002u, 0x00000020u, 0x00040015u, 0x00000003u, 0x00000020u, 0x00000001u,
    0x00040017u, 0x00000004u, 0x00000002u, 0x00000002u, 0x00040017u, 0x00000005u,
    0x00000002u, 0x00000004u, 0x0005001Eu, 0x00000006u, 0x00000005u, 0x00000005u,
    0x00000005u, 0x00040020u, 0x00000007u, 0x00000009u, 0x00000006u, 0x0004003Bu,
    0x00000007u, 0x00000008u, 0x00000009u, 0x00040020u, 0x00000009u, 0x00000001u,
    0x00000003u, 0x0004003Bu, 0x00000009u, 0x0000000Au, 0x00000001u, 0x0003001Eu,
    0x0000000Bu, 0x00000005u, 0x00040020u, 0x0000000Cu, 0x00000003u, 0x0000000Bu,
    0x0004003Bu, 0x0000000Cu, 0x0000000Du, 0x00000003u, 0x00040020u, 0x0000000Eu,
    0x00000003u, 0x00000004u, 0x0004003Bu, 0x0000000Eu, 0x0000000Fu, 0x00000003u,
    0x00030021u, 0x00000010u, 0x00000001u, 0x0004002Bu, 0x00000003u, 0x00000013u,
    0x00000000u, 0x0004002Bu, 0x00000003u, 0x00000014u, 0x00000001u, 0x0004002Bu,
    0x00000003u, 0x00000015u, 0x00000002u, 0x0004002Bu, 0x00000002u, 0x00000016u,
    0x00000000u, 0x0004002Bu, 0x00000002u, 0x00000017u, 0x3F800000u, 0x00040020u,
    0x0000001Fu, 0x00000009u, 0x00000005u, 0x00040020u, 0x0000002Du, 0x00000003u,
    0x00000005u, 0x00050036u, 0x00000001u, 0x00000011u, 0x00000000u, 0x00000010u,
    0x000200F8u, 0x00000012u, 0x0004003Du, 0x00000003u, 0x00000018u, 0x0000000Au,
    0x000500C7u, 0x00000003u, 0x00000019u, 0x00000018u, 0x00000014u, 0x0004006Fu,
    0x00000002u, 0x0000001Au, 0x00000019u, 0x000500C3u, 0x00000003u, 0x0000001Bu,
    0x00000018u, 0x00000014u, 0x000500C7u, 0x00000003u, 0x0000001Cu, 0x0000001Bu,
    0x00000014u, 0x0004006Fu, 0x00000002u, 0x0000001Du, 0x0000001Cu, 0x00050050u,
    0x00000004u, 0x0000001Eu, 0x0000001Au, 0x0000001Du, 0x00050041u, 0x0000001Fu,
    0x00000020u, 0x00000008u, 0x00000013u, 0x0004003Du, 0x00000005u, 0x00000021u,
    0x00000020u, 0x00050041u, 0x0000001Fu, 0x00000022u, 0x00000008u, 0x00000014u,
    0x0004003Du, 0x00000005u, 0x00000023u, 0x00000022u, 0x00050041u, 0x0000001Fu,
    0x00000024u, 0x00000008u, 0x00000015u, 0x0004003Du, 0x00000005u, 0x00000025u,
    0x00000024u, 0x0007004Fu, 0x00000004u, 0x00000026u, 0x00000021u, 0x00000021u,
    0x00000000u, 0x00000001u, 0x0007004Fu, 0x00000004u, 0x00000027u, 0x00000021u,
    0x00000021u, 0x00000002u, 0x00000003u, 0x00050085u, 0x00000004u, 0x00000028u,
    0x0000001Eu, 0x00000027u, 0x00050081u, 0x00000004u, 0x00000029u, 0x00000026u,
    0x00000028u, 0x00050051u, 0x00000002u, 0x0000002Au, 0x00000029u, 0x00000000u,
    0x00050051u, 0x00000002u, 0x0000002Bu, 0x00000029u, 0x00000001u, 0x00070050u,
    0x00000005u, 0x0000002Cu, 0x0000002Au, 0x0000002Bu, 0x00000016u, 0x00000017u,
    0x00050041u, 0x0000002Du, 0x0000002Eu, 0x0000000Du, 0x00000013u, 0x0003003Eu,
    0x0000002Eu, 0x0000002Cu, 0x0007004Fu, 0x00000004u, 0x0000002Fu, 0x00000023u,
    0x00000023u, 0x00000000u, 0x00000001u, 0x0007004Fu, 0x00000004u, 0x00000030u,
    0x00000023u, 0x00000023u, 0x00000002u, 0x00000003u, 0x0007004Fu, 0x00000004u,
    0x00000031u, 0x00000025u, 0x00000025u, 0x00000000u, 0x00000001u, 0x0005008Eu,
    0x00000004u, 0x00000032u, 0x00000030u, 0x0000001Au, 0x0005008Eu, 0x00000004u,
    0x00000033u, 0x00000031u, 0x0000001Du, 0x00050081u, 0x00000004u, 0x00000034u,
    0x0000002Fu, 0x00000032u, 0x00050081u, 0x00000004u, 0x00000035u, 0x00000034u,
    0x00000033u, 0x0003003Eu, 0x0000000Fu, 0x00000035u, 0x000100FDu, 0x00010038u,
};

// Clean-room SPIR-V 1.0 fragment shader (matches present_prerotate.frag).
// Separate sampled image (binding 0) + sampler (binding 1); zero COMBINED_IMAGE_SAMPLER.
inline constexpr uint32_t kPresentPreRotateFragSpirv[419] = {
    0x07230203u, 0x00010000u, 0x00000000u, 0x0000003Fu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000Bu, 0x00000001u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu,
    0x00000000u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0008000Fu, 0x00000004u,
    0x00000018u, 0x6E69616Du, 0x00000000u, 0x00000012u, 0x00000014u, 0x00000016u,
    0x00030010u, 0x00000018u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001C2u,
    0x00050005u, 0x0000000Bu, 0x5F637273u, 0x67616D69u, 0x00000065u, 0x00050005u,
    0x0000000Du, 0x5F637273u, 0x706D6173u, 0x0072656Cu, 0x00090005u, 0x0000000Eu,
    0x73657250u, 0x50746E65u, 0x6F526572u, 0x65746174u, 0x736E6F43u, 0x746E6174u,
    0x00000073u, 0x00060006u, 0x0000000Eu, 0x00000000u, 0x74636572u, 0x63646E5Fu,
    0x00000000u, 0x00070006u, 0x0000000Eu, 0x00000001u, 0x6F5F7675u, 0x69676972u,
    0x75645F6Eu, 0x00000000u, 0x00070006u, 0x0000000Eu, 0x00000002u, 0x645F7675u,
    0x69645F76u, 0x72656874u, 0x00000000u, 0x00030005u, 0x00000010u, 0x00006370u,
    0x00040005u, 0x00000012u, 0x755F6E69u, 0x00000076u, 0x00060005u, 0x00000014u,
    0x465F6C67u, 0x43676172u, 0x64726F6Fu, 0x00000000u, 0x00050005u, 0x00000016u,
    0x5F74756Fu, 0x6F6C6F63u, 0x00000072u, 0x00040005u, 0x00000018u, 0x6E69616Du,
    0x00000000u, 0x00040047u, 0x0000000Bu, 0x00000021u, 0x00000000u, 0x00040047u,
    0x0000000Bu, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000000Du, 0x00000021u,
    0x00000001u, 0x00040047u, 0x0000000Du, 0x00000022u, 0x00000000u, 0x00030047u,
    0x0000000Eu, 0x00000002u, 0x00050048u, 0x0000000Eu, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00050048u, 0x0000000Eu, 0x00000001u, 0x00000023u, 0x00000010u,
    0x00050048u, 0x0000000Eu, 0x00000002u, 0x00000023u, 0x00000020u, 0x00040047u,
    0x00000012u, 0x0000001Eu, 0x00000000u, 0x00040047u, 0x00000014u, 0x0000000Bu,
    0x0000000Fu, 0x00040047u, 0x00000016u, 0x0000001Eu, 0x00000000u, 0x00020013u,
    0x00000002u, 0x00030016u, 0x00000003u, 0x00000020u, 0x00040017u, 0x00000004u,
    0x00000003u, 0x00000002u, 0x00040017u, 0x00000005u, 0x00000003u, 0x00000003u,
    0x00040017u, 0x00000006u, 0x00000003u, 0x00000004u, 0x00090019u, 0x00000007u,
    0x00000003u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
    0x00000000u, 0x0002001Au, 0x00000008u, 0x0003001Bu, 0x00000009u, 0x00000007u,
    0x00040020u, 0x0000000Au, 0x00000000u, 0x00000007u, 0x0004003Bu, 0x0000000Au,
    0x0000000Bu, 0x00000000u, 0x00040020u, 0x0000000Cu, 0x00000000u, 0x00000008u,
    0x0004003Bu, 0x0000000Cu, 0x0000000Du, 0x00000000u, 0x0005001Eu, 0x0000000Eu,
    0x00000006u, 0x00000006u, 0x00000006u, 0x00040020u, 0x0000000Fu, 0x00000009u,
    0x0000000Eu, 0x0004003Bu, 0x0000000Fu, 0x00000010u, 0x00000009u, 0x00040020u,
    0x00000011u, 0x00000001u, 0x00000004u, 0x0004003Bu, 0x00000011u, 0x00000012u,
    0x00000001u, 0x00040020u, 0x00000013u, 0x00000001u, 0x00000006u, 0x0004003Bu,
    0x00000013u, 0x00000014u, 0x00000001u, 0x00040020u, 0x00000015u, 0x00000003u,
    0x00000006u, 0x0004003Bu, 0x00000015u, 0x00000016u, 0x00000003u, 0x00030021u,
    0x00000017u, 0x00000002u, 0x00040015u, 0x0000001Au, 0x00000020u, 0x00000001u,
    0x0004002Bu, 0x0000001Au, 0x0000001Bu, 0x00000002u, 0x0004002Bu, 0x00000003u,
    0x0000001Cu, 0x00000000u, 0x0004002Bu, 0x00000003u, 0x0000001Du, 0x3F800000u,
    0x0004002Bu, 0x00000003u, 0x0000001Eu, 0x3F000000u, 0x0004002Bu, 0x00000003u,
    0x0000001Fu, 0x3D897143u, 0x0004002Bu, 0x00000003u, 0x00000020u, 0x3BBF4590u,
    0x0004002Bu, 0x00000003u, 0x00000021u, 0x4253EE82u, 0x0005002Cu, 0x00000004u,
    0x00000022u, 0x0000001Fu, 0x00000020u, 0x0006002Cu, 0x00000005u, 0x00000023u,
    0x0000001Cu, 0x0000001Cu, 0x0000001Cu, 0x0006002Cu, 0x00000005u, 0x00000024u,
    0x0000001Du, 0x0000001Du, 0x0000001Du, 0x00040020u, 0x0000002Bu, 0x00000009u,
    0x00000006u, 0x00050036u, 0x00000002u, 0x00000018u, 0x00000000u, 0x00000017u,
    0x000200F8u, 0x00000019u, 0x0004003Du, 0x00000007u, 0x00000025u, 0x0000000Bu,
    0x0004003Du, 0x00000008u, 0x00000026u, 0x0000000Du, 0x00050056u, 0x00000009u,
    0x00000027u, 0x00000025u, 0x00000026u, 0x0004003Du, 0x00000004u, 0x00000028u,
    0x00000012u, 0x00070058u, 0x00000006u, 0x00000029u, 0x00000027u, 0x00000028u,
    0x00000002u, 0x0000001Cu, 0x0008004Fu, 0x00000005u, 0x0000002Au, 0x00000029u,
    0x00000029u, 0x00000000u, 0x00000001u, 0x00000002u, 0x00050041u, 0x0000002Bu,
    0x0000002Cu, 0x00000010u, 0x0000001Bu, 0x0004003Du, 0x00000006u, 0x0000002Du,
    0x0000002Cu, 0x00050051u, 0x00000003u, 0x0000002Eu, 0x0000002Du, 0x00000002u,
    0x0004003Du, 0x00000006u, 0x0000002Fu, 0x00000014u, 0x0007004Fu, 0x00000004u,
    0x00000030u, 0x0000002Fu, 0x0000002Fu, 0x00000000u, 0x00000001u, 0x00050094u,
    0x00000003u, 0x00000031u, 0x00000030u, 0x00000022u, 0x0006000Cu, 0x00000003u,
    0x00000032u, 0x00000001u, 0x0000000Au, 0x00000031u, 0x00050085u, 0x00000003u,
    0x00000033u, 0x00000021u, 0x00000032u, 0x0006000Cu, 0x00000003u, 0x00000034u,
    0x00000001u, 0x0000000Au, 0x00000033u, 0x00050083u, 0x00000003u, 0x00000035u,
    0x00000034u, 0x0000001Eu, 0x00050085u, 0x00000003u, 0x00000036u, 0x00000035u,
    0x0000002Eu, 0x00060050u, 0x00000005u, 0x00000037u, 0x00000036u, 0x00000036u,
    0x00000036u, 0x00050081u, 0x00000005u, 0x00000038u, 0x0000002Au, 0x00000037u,
    0x0008000Cu, 0x00000005u, 0x00000039u, 0x00000001u, 0x0000002Bu, 0x00000038u,
    0x00000023u, 0x00000024u, 0x00050051u, 0x00000003u, 0x0000003Au, 0x00000039u,
    0x00000000u, 0x00050051u, 0x00000003u, 0x0000003Bu, 0x00000039u, 0x00000001u,
    0x00050051u, 0x00000003u, 0x0000003Cu, 0x00000039u, 0x00000002u, 0x00070050u,
    0x00000006u, 0x0000003Du, 0x0000003Au, 0x0000003Bu, 0x0000003Cu, 0x0000001Du,
    0x0003003Eu, 0x00000016u, 0x0000003Du, 0x000100FDu, 0x00010038u,
};

}  // namespace vulkan
}  // namespace ui
}  // namespace xe

#endif  // XENIA_UI_VULKAN_SHADERS_PRESENT_PREROTATE_SHADERS_H_
