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
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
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
// 4. Constant descriptor set cache keyed by (VkBuffer, range)[5] (Kiwi360 BSD).
// -----------------------------------------------------------------------------

constexpr uint32_t kConstantBufferBindingCount = 5;
constexpr size_t kConstantDescriptorSetCacheMaxEntries = 8192;

using ConstantDescriptorSetKey =
    std::array<uint64_t, 2 * kConstantBufferBindingCount>;

struct ConstantDescriptorSetKeyHasher {
  size_t operator()(const ConstantDescriptorSetKey& key) const noexcept {
    // 64-bit FNV-1a + SplitMix64 finalizer over the 10 packed u64 words.
    uint64_t h = UINT64_C(0xCBF29CE484222325);
    for (uint64_t word : key) {
      h ^= word;
      h *= UINT64_C(0x100000001B3);
    }
    h ^= h >> 30;
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27;
    h *= UINT64_C(0x94D049BB133111EB);
    h ^= h >> 31;
    return size_t(h);
  }
};

template <typename HandleT,
          size_t kMaxEntries = kConstantDescriptorSetCacheMaxEntries>
class ConstantDescriptorSetCache {
 public:
  static_assert(kMaxEntries > 0, "Cache capacity must be positive");

  bool Find(const ConstantDescriptorSetKey& key, HandleT& handle_out) {
    auto it = entries_.find(key);
    if (it == entries_.end()) {
      return false;
    }
    handle_out = it->second;
    ++hits_;
    return true;
  }

  // If the cache has reached kMaxEntries, drains all currently cached handles
  // into `retire_fn(handle)` and clears the map BEFORE inserting a new entry,
  // so draws already recorded in the current frame keep referencing retired
  // sets until frame completion reclaims them.
  template <typename RetireFn>
  bool RetireIfFull(RetireFn&& retire_fn) {
    if (entries_.size() < kMaxEntries) {
      return false;
    }
    RetireAll(std::forward<RetireFn>(retire_fn));
    return true;
  }

  template <typename RetireFn>
  void RetireAll(RetireFn&& retire_fn) {
    for (const auto& entry : entries_) {
      retire_fn(entry.second);
    }
    entries_.clear();
  }

  void Insert(const ConstantDescriptorSetKey& key, HandleT handle) {
    entries_[key] = handle;
    ++inserts_;
  }

  // Called on ClearTransientDescriptorPools / ShutdownContext when the backing
  // descriptor pools themselves are reset/destroyed.
  void ClearOnPoolReset() { entries_.clear(); }

  size_t size() const { return entries_.size(); }
  bool empty() const { return entries_.empty(); }
  uint64_t hits() const { return hits_; }
  uint64_t inserts() const { return inserts_; }

 private:
  std::unordered_map<ConstantDescriptorSetKey, HandleT,
                     ConstantDescriptorSetKeyHasher>
      entries_;
  uint64_t hits_ = 0;
  uint64_t inserts_ = 0;
};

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

}  // namespace wave7_spirv
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_GPU_SPIRV_WAVE7_HELPERS_H_
