/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_GPU_SPIRV_WAVE7_HELPERS_H_
#define XENIA_GPU_GPU_SPIRV_WAVE7_HELPERS_H_

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace xe {
namespace gpu {
namespace wave7_spirv {

// -----------------------------------------------------------------------------
// 1. SPIR-V RTZ software-emulation gate (Kiwi360 BSD) & XeniOS b31514fbff +
//    XenDroid a624d3d43 float-arithmetic StepTowardZero model.
// -----------------------------------------------------------------------------

inline bool ShouldRoundTowardZero(bool alu_round_toward_zero,
                                  bool is_vertex_shader, bool math_relaxed,
                                  bool allow_float_contraction,
                                  bool hw_rtz_float32, bool rounding_sensitive,
                                  bool sw_rtz_emulation) {
  return alu_round_toward_zero && is_vertex_shader && !math_relaxed &&
         !allow_float_contraction &&
         (hw_rtz_float32 || (rounding_sensitive && sw_rtz_emulation));
}

inline bool ShouldRoundTowardZeroInHardware(bool alu_round_toward_zero,
                                            bool is_vertex_shader,
                                            bool math_relaxed,
                                            bool allow_float_contraction,
                                            bool hw_rtz_float32) {
  return ShouldRoundTowardZero(alu_round_toward_zero, is_vertex_shader,
                               math_relaxed, allow_float_contraction,
                               hw_rtz_float32, /*rounding_sensitive=*/false,
                               /*sw_rtz_emulation=*/false) &&
         hw_rtz_float32;
}

// Pure-float StepTowardZero matching XenDroid a624d3d43 (no integer
// bitcast/sub-1 that Mesa/ir3 could fold float .sat into as integer sat):
// - When step == false: returns rounded unchanged (preserves exact values,
//   true +-INF, NaN, and +-0.0).
// - When step == true: multiplies by (1 - 2^-24) and clamps to [-FLT_MAX,
//   +FLT_MAX], stepping every finite normal 1 ULP toward zero and saturating
//   finite overflow (+-INF with step == true) to +-FLT_MAX while keeping +-0.0
//   finite (never stepping zero to NaN).
inline float StepTowardZeroFloat32Model(float rounded, bool step) {
  if (!step) {
    return rounded;
  }
  const float scaled = rounded * (1.0f - 0x1.0p-24f);
  return std::fmin(std::fmax(scaled, -FLT_MAX), FLT_MAX);
}

// Scalar reference model of XeniOS b31514fbff's cheaper AluAdd RTZ sequence
// paired with XenDroid a624d3d43's float-arithmetic StepTowardZero.
inline float AluAddRtzCheaperModel(float a, float b) {
  const float sum = a + b;
  const float error = ((sum - a) - b) + ((sum - b) - a);
  const float error_away = (sum < 0.0f) ? -error : error;
  const bool step = error_away > 0.0f;
  return StepTowardZeroFloat32Model(sum, step);
}

// -----------------------------------------------------------------------------
// 2. SPIR-V Structured Forward Control Flow detector (Kiwi360 BSD).
// -----------------------------------------------------------------------------

enum class ControlFlowEdgeKind : uint8_t {
  kOther = 0,
  kCondCall,
  kReturn,
  kLoopStart,
  kLoopEnd,
  kCondJmp,
};

struct ControlFlowNodeInfo {
  uint32_t address = 0;
  ControlFlowEdgeKind kind = ControlFlowEdgeKind::kOther;
  uint32_t target = 0;
};

// Returns true iff the shader CFG has only forward jumps and properly nested
// loop/endloop pairs (no calls, no returns, no backward/self jumps, no jump
// entering a loop body from outside).
inline bool IsForwardOnlyControlFlowGraph(const ControlFlowNodeInfo* nodes,
                                          size_t count) {
  std::vector<std::pair<uint32_t, uint32_t>> open_loops;
  std::vector<std::pair<uint32_t, uint32_t>> loops;
  std::vector<std::pair<uint32_t, uint32_t>> jumps;
  for (size_t i = 0; i < count; ++i) {
    const ControlFlowNodeInfo& node = nodes[i];
    switch (node.kind) {
      case ControlFlowEdgeKind::kCondCall:
      case ControlFlowEdgeKind::kReturn:
        return false;
      case ControlFlowEdgeKind::kLoopStart:
        if (node.target <= node.address + 1) {
          return false;
        }
        open_loops.emplace_back(node.address, node.target);
        break;
      case ControlFlowEdgeKind::kLoopEnd: {
        if (open_loops.empty()) {
          return false;
        }
        const auto [start, skip] = open_loops.back();
        open_loops.pop_back();
        // Body must begin immediately after loop and exit immediately after
        // endloop.
        if (node.target != start + 1 || skip != node.address + 1) {
          return false;
        }
        loops.emplace_back(start, node.address);
        break;
      }
      case ControlFlowEdgeKind::kCondJmp:
        if (node.target <= node.address) {
          return false;
        }
        jumps.emplace_back(node.address, node.target);
        break;
      case ControlFlowEdgeKind::kOther:
        break;
    }
  }
  if (!open_loops.empty()) {
    return false;
  }
  // No jump may enter a loop body from outside it. Leaving one is fine.
  for (const auto& [loop_start, loop_end] : loops) {
    for (const auto& [source, target] : jumps) {
      const bool target_inside = target > loop_start && target <= loop_end;
      const bool source_inside = source > loop_start && source <= loop_end;
      if (target_inside && !source_inside) {
        return false;
      }
    }
  }
  return true;
}

// -----------------------------------------------------------------------------
// 3. Host RT 7e3 clamp system-constant flags (Kiwi360 BSD).
// -----------------------------------------------------------------------------

inline uint32_t Compute7e3ClampFlagMask(bool edram_fsi, bool clamp_7e3_enabled,
                                        const uint32_t color_formats[4],
                                        uint32_t fmt_7e3,
                                        uint32_t fmt_7e3_as_16,
                                        uint32_t flag_bit0) {
  if (edram_fsi || !clamp_7e3_enabled) {
    return 0u;
  }
  uint32_t mask = 0u;
  for (uint32_t i = 0; i < 4; ++i) {
    if (color_formats[i] == fmt_7e3 || color_formats[i] == fmt_7e3_as_16) {
      mask |= flag_bit0 << i;
    }
  }
  return mask;
}

// -----------------------------------------------------------------------------
// 5a. PS-only memexport await policy (has207/xenia-edge @ a7c39fa7d9).
// -----------------------------------------------------------------------------

// Selects which memexport shader stages arm guest fence/interrupt/coherency
// tracking (has207/xenia-edge @ a7c39fa7d9). Independent of the synchronous
// wait vs asynchronous held-signal policy controlled by memexport_await_fences.
inline bool IsMemexportStageAwaited(bool used_vertex, bool used_pixel,
                                    bool await_pixel_exports,
                                    bool await_vertex_exports) {
  return (used_pixel && await_pixel_exports) ||
         (used_vertex && await_vertex_exports);
}

// -----------------------------------------------------------------------------
// 5b. Rasterizer-discard / memexport minimal pass (DXVK 815ca35f8 + 9fff8aee3).
// -----------------------------------------------------------------------------

inline bool ShouldUseRasterizerDiscardMinimalPass(bool cvar_enabled,
                                                  bool is_rasterization_done,
                                                  bool is_host_rt_path) {
  return cvar_enabled && !is_rasterization_done && is_host_rt_path;
}

inline void ComputeMinimalPassRenderArea(bool minimal_pass, uint32_t fb_width,
                                         uint32_t fb_height, uint32_t& out_w,
                                         uint32_t& out_h) {
  if (minimal_pass) {
    out_w = 1u;
    out_h = 1u;
  } else {
    out_w = fb_width;
    out_h = fb_height;
  }
}

// -----------------------------------------------------------------------------
// 5c. Skip anisotropy when sampler has no mipmaps (Vita3K 7ea876dca).
// -----------------------------------------------------------------------------

inline bool ShouldSkipSamplerAnisotropy(bool cvar_enabled, bool mip_base_map,
                                        uint32_t mip_min_level,
                                        uint32_t mip_max_level) {
  return cvar_enabled && (mip_base_map || mip_max_level <= mip_min_level);
}

// -----------------------------------------------------------------------------
// 5d. Skip draws without observable output (Vita3K 956454c5c).
// -----------------------------------------------------------------------------

inline bool DoesStencilStatePotentiallyWrite(
    bool stencil_enable, bool backface_enable, uint32_t front_write_mask,
    uint32_t front_fail, uint32_t front_zpass, uint32_t front_zfail,
    uint32_t back_write_mask, uint32_t back_fail, uint32_t back_zpass,
    uint32_t back_zfail, uint32_t stencil_op_keep) {
  if (!stencil_enable) {
    return false;
  }
  const bool front_writes =
      front_write_mask != 0 &&
      (front_fail != stencil_op_keep || front_zpass != stencil_op_keep ||
       front_zfail != stencil_op_keep);
  if (front_writes) {
    return true;
  }
  if (!backface_enable) {
    return false;
  }
  return back_write_mask != 0 &&
         (back_fail != stencil_op_keep || back_zpass != stencil_op_keep ||
          back_zfail != stencil_op_keep);
}

inline bool CanSkipUnobservableDraw(bool cvar_enabled, bool has_memexport,
                                    bool has_active_query,
                                    uint32_t normalized_color_mask,
                                    bool z_enable, bool z_write_enable,
                                    bool stencil_may_write) {
  if (!cvar_enabled || has_memexport || has_active_query) {
    return false;
  }
  if (normalized_color_mask != 0) {
    return false;
  }
  if (z_enable && z_write_enable) {
    return false;
  }
  if (stencil_may_write) {
    return false;
  }
  return true;
}

// -----------------------------------------------------------------------------
// 5e. Render-pass submission split threshold (PPSSPP 382f64ddd).
// -----------------------------------------------------------------------------

constexpr uint32_t kDefaultMaxRenderPassesPerSubmission = 1000;

inline bool ShouldSplitSubmissionForRenderPasses(
    uint32_t render_passes_since_submission,
    uint32_t max_render_passes_per_submission, bool submission_open,
    bool scratch_buffer_used, bool can_end_immediately) {
  return max_render_passes_per_submission > 0 &&
         render_passes_since_submission >= max_render_passes_per_submission &&
         submission_open && !scratch_buffer_used && can_end_immediately;
}

// -----------------------------------------------------------------------------
// 5f. Texture cache byte-budget eviction (DuckStation e432fa8ea).
// -----------------------------------------------------------------------------

inline bool ShouldEvictTextureForMemoryBudget(
    uint64_t total_usage_bytes, uint32_t budget_mb, uint64_t limit_soft_mb,
    uint64_t limit_hard_mb, uint64_t tex_last_usage_submission,
    uint64_t completed_submission_index, uint64_t tex_last_usage_time_ms,
    uint64_t current_time_ms, uint64_t soft_lifetime_ms) {
  if (tex_last_usage_submission > completed_submission_index) {
    return false;
  }
  const uint64_t budget_bytes = uint64_t(budget_mb) << 20;
  const bool budget_exceeded =
      budget_bytes > 0 && total_usage_bytes > budget_bytes;
  const uint64_t total_usage_mb =
      (total_usage_bytes + ((UINT64_C(1) << 20) - 1)) >> 20;
  const bool hard_exceeded = total_usage_mb > limit_hard_mb;
  if (budget_exceeded || hard_exceeded) {
    return true;
  }
  if (total_usage_mb <= limit_soft_mb) {
    return false;
  }
  return (tex_last_usage_time_ms + soft_lifetime_ms) <= current_time_ms;
}

// -----------------------------------------------------------------------------
// 6. MSAA float24 sample-rate shading & conservative DepthLess guards.
// -----------------------------------------------------------------------------

// Determines whether a Vulkan graphics pipeline must enable per-sample shading
// (sampleShadingEnable = VK_TRUE, minSampleShading = 1.0f). Required whenever
// an MSAA non-FSI pipeline converts raster depth to float24 in the fragment
// shader (either a guest PS in kFloat24* mode that does not write oDepth and
// is not drawing samples as pixels, or the float24_{truncate,round} substitute
// depth-only fragment shader).
inline bool ShouldEnableSampleRateShading(
    bool edram_fragment_shader_interlock, bool host_msaa_multisampled,
    bool sample_rate_shading_supported, bool has_fragment_shader_override,
    bool has_pixel_shader, bool ps_writes_float24, bool draw_samples_as_pixels,
    bool ps_writes_depth, bool is_float24_substitute_fs) {
  if (edram_fragment_shader_interlock || !host_msaa_multisampled ||
      !sample_rate_shading_supported || has_fragment_shader_override) {
    return false;
  }
  if (has_pixel_shader) {
    return ps_writes_float24 && !draw_samples_as_pixels && !ps_writes_depth;
  }
  return is_float24_substitute_fs;
}

// Conservative ExecutionModeDepthLess promises gl_FragDepth <= z_sample on
// every sample. For kFloat24Truncating without guest oDepth or shader polygon
// offset, that contract holds under MSAA iff sample-rate shading is guaranteed
// (or host pixels correspond 1:1 to guest samples, where is_sample_rate is
// false). Without sample-rate shading, pixel-center trunc(z_center) can exceed
// z_sample on one sample and cause coarse Early-Z to drop surviving samples.
inline bool ShouldEmitFloat24DepthLessMode(bool shader_writes_depth,
                                           bool applying_polygon_offset,
                                           bool is_float24_truncating,
                                           bool is_sample_rate,
                                           bool sample_rate_shading_supported) {
  if (shader_writes_depth || applying_polygon_offset ||
      !is_float24_truncating) {
    return false;
  }
  return !is_sample_rate || sample_rate_shading_supported;
}

// -----------------------------------------------------------------------------
// 7. Dynamic float-constant UBO bounds semantics (WWE 2K15 #174).
// -----------------------------------------------------------------------------

// Evaluates Xenos / D3D12 CBV dynamic float-constant indexing semantics:
// uint(storage_index + relative_offset) < float_count is in-bounds; negative
// indices (from maxa) and indices >= float_count (e.g. c[76+a0] with bone 0xFF)
// clamp the UBO access index to 0 and select vec4(0.0).
inline bool EvaluateDynamicFloatConstantIndex(int32_t storage_index,
                                              int32_t relative_offset,
                                              uint32_t float_count,
                                              uint32_t* out_safe_index) {
  const uint32_t idx =
      static_cast<uint32_t>(storage_index + relative_offset);
  const bool in_bounds = idx < float_count;
  if (out_safe_index) {
    *out_safe_index = in_bounds ? idx : 0u;
  }
  return in_bounds;
}

// -----------------------------------------------------------------------------
// 8. Pixel shader texture specialization (iscale & !bindings_ready fallback).
// -----------------------------------------------------------------------------

// Returns true iff any of the 4 packed 2-bit TextureSign lanes in
// swizzled_signs equals TextureSign::kUnsignedBiased (2).
inline bool HasAnyUnsignedBiasedTextureSign(uint8_t swizzled_signs) {
  const uint32_t xor_ub = uint32_t(swizzled_signs) ^ 0b10101010u;
  return ((xor_ub | (xor_ub >> 1)) & 0b01010101u) != 0b01010101u;
}

// Initial pixel shader specialization values before scanning
// pixel_shader->texture_bindings(). When !bindings_ready (first draw before PS
// translation finishes and populates texture_bindings()), falls back
// conservatively to exp_adjust_zero=false and integer_scale_used=UINT32_MAX so
// pipelines never specialize away runtime exp_adjust or integer scaling before
// bindings are known.
struct PixelTextureSpecDefaults {
  bool exp_adjust_zero = false;
  uint32_t integer_scale_used = UINT32_MAX;
};

inline PixelTextureSpecDefaults ComputeInitialPixelTextureSpecDefaults(
    bool bindings_ready, bool do_exp, bool do_iscale) {
  PixelTextureSpecDefaults out;
  if (!bindings_ready) {
    out.exp_adjust_zero = false;
    out.integer_scale_used = UINT32_MAX;
    return out;
  }
  out.exp_adjust_zero = do_exp;
  out.integer_scale_used = do_iscale ? 0u : UINT32_MAX;
  return out;
}

// Decides whether a texture fetch constant slot requires non-zero
// system_constants.texture_integer_scale_bits (kSpecIdTextureIntegerScaleUsed)
// under spirv_texture_iscale_specialization:
// - Fixed-point formats (FormatInfo::fixed, including FormatType::kResolvable
//   such as k_16_16, k_2_10_10_10, k_10_11_11, k_16_16_16_16, k_8_8, as well as
//   fixed kUncompressed / kCompressed formats) require the slot when
//   check_num_format is active and either fetch_num_format != 0 (integer fetch)
//   or any swizzled component uses TextureSign::kUnsignedBiased (exact
//   offset-binary decode even when num_format == 0).
// - Point-sampled fetches under draw resolution scaling require bit 26 when
//   check_point_snap is active.
inline bool ShouldMarkTextureIntegerScaleSlotUsed(
    bool check_num_format, bool format_fixed, uint32_t fetch_num_format,
    uint8_t swizzled_signs, bool check_point_snap,
    bool point_snap_filter_match) {
  if (check_num_format && format_fixed &&
      (fetch_num_format != 0u ||
       HasAnyUnsignedBiasedTextureSign(swizzled_signs))) {
    return true;
  }
  if (check_point_snap && point_snap_filter_match) {
    return true;
  }
  return false;
}

}  // namespace wave7_spirv
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_GPU_SPIRV_WAVE7_HELPERS_H_
