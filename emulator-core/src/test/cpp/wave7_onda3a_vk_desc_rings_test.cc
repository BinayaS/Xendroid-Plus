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
#include "xenia/gpu/vulkan/vulkan_driver_quirks.h"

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

// -----------------------------------------------------------------------------
// Task 3A.2: KGSL HOST_VISIBLE | HOST_COHERENT | HOST_CACHED upload rings,
// Review Focus #2 (strict rejection of non-coherent HOST_CACHED), line-148
// expanded memoryTypeBits fix, and BDA page support.
// -----------------------------------------------------------------------------
void TestHostCachedCoherentUploadRingPolicy(const fs::path& xenia_src) {
  namespace vkq = xe::gpu::vulkan;

  // 1. KGSL UMA (type 0: DL|HV|HCoh, type 1: DL|HV|HCoh|HCached) -> type 1.
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b11u,
                  /*device_local=*/0b11u,
                  /*host_visible=*/0b11u,
                  /*host_coherent=*/0b11u,
                  /*host_cached=*/0b10u) == 1u);

  // 2. Review Focus #2: Non-coherent HOST_CACHED MUST be rejected!
  //    type 0: DL|HV|HCoh (uncached), type 1: DL|HV|HCached (NO HCoh!).
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b11u,
                  /*device_local=*/0b11u,
                  /*host_visible=*/0b11u,
                  /*host_coherent=*/0b01u,
                  /*host_cached=*/0b10u) == UINT32_MAX);

  // 3. Separate system cached-coherent (type 0: DL, type 1: HV|HCoh,
  //    type 2: HV|HCoh|HCached) -> selects type 2.
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b111u,
                  /*device_local=*/0b001u,
                  /*host_visible=*/0b110u,
                  /*host_coherent=*/0b110u,
                  /*host_cached=*/0b100u) == 2u);

  // 4. Prefers DEVICE_LOCAL subset over system-only cached-coherent.
  //    type 0: HV|HCoh|HCached (system), type 1: DL|HV|HCoh|HCached (UMA).
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b11u,
                  /*device_local=*/0b10u,
                  /*host_visible=*/0b11u,
                  /*host_coherent=*/0b11u,
                  /*host_cached=*/0b11u) == 1u);

  // 5. Respects buffer's supported_types mask (type 1 unsupported -> falls
  //    back to type 0 system cached-coherent, or UINT32_MAX if none).
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b01u,
                  /*device_local=*/0b10u,
                  /*host_visible=*/0b11u,
                  /*host_coherent=*/0b11u,
                  /*host_cached=*/0b11u) == 0u);
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b01u,
                  /*device_local=*/0b10u,
                  /*host_visible=*/0b10u,
                  /*host_coherent=*/0b10u,
                  /*host_cached=*/0b10u) == UINT32_MAX);

  // 6. Mali proprietary masked non-coherent (host_cached masked with
  //    host_coherent -> coherent cached selected or UINT32_MAX safely).
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b111u,
                  /*device_local=*/0b111u,
                  /*host_visible=*/0b011u,
                  /*host_coherent=*/0b011u,
                  /*host_cached=*/0b000u) == UINT32_MAX);
  W7_3A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  /*supported_types=*/0b111u,
                  /*device_local=*/0b111u,
                  /*host_visible=*/0b101u,
                  /*host_coherent=*/0b101u,
                  /*host_cached=*/0b100u) == 2u);

  // Static source checks for Task 3A.2 wiring & defaults.
  const std::string vk_device_cc =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_device.cc");
  const std::string vk_util_h =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_util.h");
  const std::string vk_pool_h = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "vulkan_upload_buffer_pool.h");
  const std::string vk_pool_cc = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "vulkan_upload_buffer_pool.cc");

  W7_3A_CHECK(vk_device_cc.find("vulkan_upload_rings_host_cached, false") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_cc.find("debug.xendroid.upload_rings_host_cached") !=
              std::string::npos);
  W7_3A_CHECK(vk_util_h.find("SelectHostCachedCoherentUploadType(") !=
              std::string::npos);
  W7_3A_CHECK(vk_util_h.find("cvars::vulkan_upload_rings_host_cached") !=
              std::string::npos);
  // Expanded upload buffer retry MUST use memory_requirements_expanded.
  W7_3A_CHECK(
      vk_pool_cc.find("memory_requirements_expanded.memoryTypeBits") !=
      std::string::npos);
  // BDA support for descriptor-buffer uniform pools.
  W7_3A_CHECK(vk_pool_cc.find("VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT") !=
              std::string::npos);
  W7_3A_CHECK(vk_pool_cc.find("VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT") !=
              std::string::npos);
  W7_3A_CHECK(vk_pool_h.find("device_address_out") != std::string::npos);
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
  TestHostCachedCoherentUploadRingPolicy(xenia_src);

  std::printf("wave7_onda3a_vk_desc_rings_test: PASS\n");
  return 0;
}
