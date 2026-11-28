#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#define XENIA_GPU_DRAW_CUTS_PURE_LOGIC_ONLY
#include "xenia/gpu/vulkan/vulkan_command_processor.h"

namespace {

#define W7_3A_CHECK(cond)                                                    \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "WAVE7_ONDA3A check failed (%s:%d): %s\n",        \
                   __FILE__, __LINE__, #cond);                               \
      std::abort();                                                          \
    }                                                                        \
  } while (false)

namespace fs = std::filesystem;
namespace dc = xe::gpu::draw_cuts;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_3A_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

// -----------------------------------------------------------------------------
// Task 3A.1: replay_wait_ms dedup fix, Turnip push_descriptor blacklist,
// and clean retirement of small_readback_async_ring.
// -----------------------------------------------------------------------------
void TestReplayWaitMsDedupFix(const fs::path& xenia_src) {
  // Draw 1: depth-only draw on unready pipeline P -> replay_wait_ms = 0.
  W7_3A_CHECK(dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/false, /*pipeline_slot_changed=*/true,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/true,
      /*replay_expedite=*/false, /*replay_wait_ms=*/0,
      /*bound_replay_wait_ms=*/0, /*bound_handle_non_null=*/false,
      /*handle_changed=*/false));

  // Draw 2: SAME unready pipeline slot P, now color-writing (replay_wait_ms=16
  // > bound_replay_wait_ms=0) -> MUST re-emit deferred bind to prevent silent
  // draw drop at replay!
  W7_3A_CHECK(dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/false, /*pipeline_slot_changed=*/false,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/true,
      /*replay_expedite=*/false, /*replay_wait_ms=*/16,
      /*bound_replay_wait_ms=*/0, /*bound_handle_non_null=*/false,
      /*handle_changed=*/false));

  // Draw 3: SAME unready pipeline slot P, another color-writing draw with same
  // wait budget (16 <= 16) -> MUST NOT re-emit (avoids N*16ms stalls!).
  W7_3A_CHECK(!dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/false, /*pipeline_slot_changed=*/false,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/true,
      /*replay_expedite=*/false, /*replay_wait_ms=*/16,
      /*bound_replay_wait_ms=*/16, /*bound_handle_non_null=*/false,
      /*handle_changed=*/false));

  // Draw 4: SAME unready slot P, back to depth-only (0 <= 16) -> no re-emit.
  W7_3A_CHECK(!dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/false, /*pipeline_slot_changed=*/false,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/true,
      /*replay_expedite=*/false, /*replay_wait_ms=*/0,
      /*bound_replay_wait_ms=*/16, /*bound_handle_non_null=*/false,
      /*handle_changed=*/false));

  // Expedite always re-emits when deferred.
  W7_3A_CHECK(dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/false, /*pipeline_slot_changed=*/false,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/true,
      /*replay_expedite=*/true, /*replay_wait_ms=*/16,
      /*bound_replay_wait_ms=*/16, /*bound_handle_non_null=*/false,
      /*handle_changed=*/false));

  // Transitioning from shader objects always re-emits.
  W7_3A_CHECK(dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/true, /*pipeline_slot_changed=*/false,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/false,
      /*replay_expedite=*/false, /*replay_wait_ms=*/0,
      /*bound_replay_wait_ms=*/0, /*bound_handle_non_null=*/true,
      /*handle_changed=*/false));

  // Handle hot-swap (placeholder -> real handle) always re-emits.
  W7_3A_CHECK(dc::ShouldEmitDeferredPipelineBind(
      /*shader_objects_bound=*/false, /*pipeline_slot_changed=*/false,
      /*bind_on_replay=*/true, /*defer_bind_to_replay=*/false,
      /*replay_expedite=*/false, /*replay_wait_ms=*/0,
      /*bound_replay_wait_ms=*/0, /*bound_handle_non_null=*/true,
      /*handle_changed=*/true));

  // Source contracts: member + 3 resets + helper invocation.
  const std::string vcp_h = ReadSourceText(
      xenia_src / "gpu" / "vulkan" / "vulkan_command_processor.h");
  const std::string vcp_cc = ReadSourceText(
      xenia_src / "gpu" / "vulkan" / "vulkan_command_processor.cc");
  W7_3A_CHECK(vcp_h.find("current_guest_graphics_pipeline_replay_wait_ms_") !=
              std::string::npos);
  W7_3A_CHECK(vcp_cc.find("draw_cuts::ShouldEmitDeferredPipelineBind(") !=
              std::string::npos);
  size_t reset_count = 0;
  size_t pos = 0;
  const std::string reset_needle =
      "current_guest_graphics_pipeline_replay_wait_ms_ = 0;";
  while ((pos = vcp_cc.find(reset_needle, pos)) != std::string::npos) {
    ++reset_count;
    pos += reset_needle.size();
  }
  W7_3A_CHECK(reset_count >= 3u);
}

void TestTurnipPushDescriptorBlacklistAndSmallReadbackRetirement(
    const fs::path& xenia_src) {
  constexpr uint32_t kVendorQualcomm = 0x5143u;
  constexpr uint32_t kVendorArm = 0x13B5u;
  constexpr uint32_t kDriverQualcommProp = 8u;
  constexpr uint32_t kDriverArmProp = 9u;
  constexpr uint32_t kDriverMesaTurnip = 18u;
  constexpr uint32_t kDriverMesaPanvk = 20u;

  // Refuted fence: Mesa Turnip (18) MUST be rejected for VK_KHR_push_descriptor.
  auto turnip = dc::EvaluatePushDescriptorPolicy(
      true, true, true, kVendorQualcomm, kDriverMesaTurnip, 32, 5);
  W7_3A_CHECK(!turnip.enabled);

  // Qualcomm and Arm proprietary remain rejected.
  W7_3A_CHECK(!dc::EvaluatePushDescriptorPolicy(
                   true, true, true, kVendorQualcomm, kDriverQualcommProp, 32, 5)
                   .enabled);
  W7_3A_CHECK(!dc::EvaluatePushDescriptorPolicy(
                   true, true, true, kVendorArm, kDriverArmProp, 32, 5)
                   .enabled);

  // PanVK remains allowed when opted in.
  auto panvk = dc::EvaluatePushDescriptorPolicy(
      true, true, true, kVendorArm, kDriverMesaPanvk, 64, 5);
  W7_3A_CHECK(panvk.enabled);
  W7_3A_CHECK(panvk.clamped_max_push_descriptors ==
              dc::kMaxPushDescriptorsClamp);

  // Refuted fence: small_readback_async_ring cleanly retired from VCP sources.
  const std::string vcp_h = ReadSourceText(
      xenia_src / "gpu" / "vulkan" / "vulkan_command_processor.h");
  const std::string vcp_cc = ReadSourceText(
      xenia_src / "gpu" / "vulkan" / "vulkan_command_processor.cc");
  W7_3A_CHECK(vcp_cc.find("vulkan_small_readback_async_ring") ==
              std::string::npos);
  W7_3A_CHECK(vcp_cc.find("TryEnqueueSmallReadback") == std::string::npos);
  W7_3A_CHECK(vcp_cc.find("DrainCompletedSmallReadbacks") == std::string::npos);
  W7_3A_CHECK(vcp_cc.find("debug.xendroid.small_readback_ring") ==
              std::string::npos);
  W7_3A_CHECK(vcp_h.find("SmallReadbackRingState") == std::string::npos);
  W7_3A_CHECK(vcp_h.find("IsSmallReadbackRingEligible") == std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  fs::path cpp_dir;
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    cpp_dir = fs::path(argv[1]);
  } else {
    cpp_dir = fs::path(__FILE__).parent_path().parent_path().parent_path() /
              "main" / "cpp";
  }
  const fs::path xenia_src = cpp_dir / "xenia" / "src" / "xenia";

  TestReplayWaitMsDedupFix(xenia_src);
  TestTurnipPushDescriptorBlacklistAndSmallReadbackRetirement(xenia_src);

  std::printf("wave7_onda3a_vk_desc_rings_test: PASS\n");
  return 0;
}
