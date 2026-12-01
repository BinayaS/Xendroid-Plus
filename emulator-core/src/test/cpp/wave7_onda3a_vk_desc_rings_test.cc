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
#include "xenia/gpu/vulkan/vulkan_descriptor_buffer.h"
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

  // Static source checks: vulkan_upload_rings_host_cached cleanly retired in
  // Wave 7 Onda 4A (Refuted Fence #18; SelectHostCachedCoherentUploadType kept
  // in vulkan_driver_quirks.h for DescriptorBuffer allocation), while the
  // memory_requirements_expanded bugfix and BDA support remain intact.
  const std::string vk_device_cc =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_device.cc");
  const std::string vk_util_h =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_util.h");
  const std::string vk_pool_h = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "vulkan_upload_buffer_pool.h");
  const std::string vk_pool_cc = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "vulkan_upload_buffer_pool.cc");

  W7_3A_CHECK(vk_device_cc.find("vulkan_upload_rings_host_cached") ==
              std::string::npos);
  W7_3A_CHECK(vk_device_cc.find("debug.xendroid.upload_rings_host_cached") ==
              std::string::npos);
  W7_3A_CHECK(vk_util_h.find("vulkan_upload_rings_host_cached") ==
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

// -----------------------------------------------------------------------------
// Task 3A.3 / 4A.3: VulkanDevice negotiation for VK_EXT_descriptor_buffer
// (PanVK v9+ only after Refuted Fence #17 blocked Turnip) &
// VK_KHR_external_memory_fd + deviceUUID/driverUUID.
// -----------------------------------------------------------------------------
void TestDescriptorBufferPolicyAndDeviceNegotiation(const fs::path& xenia_src) {
  namespace vkq = xe::gpu::vulkan;

  // 1. IsPanvkV9OrNewer classification (Valhall v9+/5th-Gen vs Bifrost v6/v7).
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G615 (Panfrost)", "Mesa 25.1.0"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G710 MC10", "Mesa 25.0.0"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Immortalis-G720", "Mesa 25.1.0"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G310", "Mesa 25.1"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G510", "Mesa 25.1"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G610", "Mesa 25.1"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G715", "Mesa 25.1"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-G925", "Mesa 25.1"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-Unknown", "Mesa 25.1 (v10)"));
  W7_3A_CHECK(vkq::IsPanvkV9OrNewer("Mali-Unknown", "PanVK v9"));
  // Bifrost / pre-v9 MUST be rejected!
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-G52 (Panfrost)", "Mesa 25.1.0"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-G76", "Mesa 25.1.0"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-G78", "Mesa 25.1.0"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-G71", "Mesa 25.1.0"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-G57", "Mesa 25.1.0"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-G68", "Mesa 25.1.0"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-Unknown", "Mesa 25.1 (v7)"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-Unknown", "Mesa 25.1 (v6)"));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer(nullptr, nullptr));
  W7_3A_CHECK(!vkq::IsPanvkV9OrNewer("Mali-Unknown", "Mesa 25.1"));

  auto make_valid_input = []() {
    vkq::DescriptorBufferPolicyInput in;
    in.cvar_enabled = true;
    in.driver_id = vkq::kVkDriverIdMesaPanvk;
    in.is_panvk = true;
    in.is_panvk_v9_or_newer = true;
    in.ext_enabled = true;
    in.feature_descriptor_buffer = true;
    in.feature_buffer_device_address = true;
    in.pfns_loaded = true;
    in.max_descriptor_buffer_bindings = 4;
    in.max_resource_descriptor_buffer_bindings = 4;
    in.max_sampler_descriptor_buffer_bindings = 2;
    in.max_resource_descriptor_buffer_range = 16u * 1024u * 1024u;
    in.max_sampler_descriptor_buffer_range = 256u * 1024u;
    in.descriptor_buffer_offset_alignment = 64u;
    in.uniform_buffer_descriptor_size = 16u;
    in.storage_buffer_descriptor_size = 16u;
    in.sampled_image_descriptor_size = 64u;
    in.sampler_descriptor_size = 32u;
    in.edram_fragment_shader_interlock = false;
    in.use_shader_objects = false;
    in.has_shared_memory_bda = true;
    in.has_shared_memory_host_buffer = false;
    return in;
  };

  // 2. Refuted Fence #17: Mesa Turnip (18) MUST be rejected!
  {
    auto in = make_valid_input();
    in.driver_id = vkq::kVkDriverIdMesaTurnip;
    in.is_panvk = false;
    in.is_panvk_v9_or_newer = false;
    const auto res = vkq::EvaluateDescriptorBufferPolicy(in);
    W7_3A_CHECK(!res.enabled);
    W7_3A_CHECK(std::strcmp(res.reason, "driver_not_allowed") == 0);
  }

  // 3. PanVK v9+ (e.g. Mali-G615/G710/G720) -> enabled.
  W7_3A_CHECK(vkq::EvaluateDescriptorBufferPolicy(make_valid_input()).enabled);
  // PanVK wrapper with driverID==0 (malisx2/kbase) on v9+ -> enabled.
  {
    auto in = make_valid_input();
    in.driver_id = 0;
    in.is_panvk = true;
    in.is_panvk_v9_or_newer = true;
    W7_3A_CHECK(vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // 4. PanVK Bifrost (< v9) -> rejected.
  {
    auto in = make_valid_input();
    in.driver_id = vkq::kVkDriverIdMesaPanvk;
    in.is_panvk = true;
    in.is_panvk_v9_or_newer = false;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // 5. Proprietary Qualcomm (8), Arm Mali (9), Samsung Xclipse (21), RADV (3)
  //    -> rejected EVEN IF driver advertises VK_EXT_descriptor_buffer!
  for (uint32_t blocked_id :
       {vkq::kVkDriverIdQualcommProprietary, vkq::kVkDriverIdArmProprietary,
        vkq::kVkDriverIdSamsungProprietary, vkq::kVkDriverIdMesaRadv, 0u}) {
    auto in = make_valid_input();
    in.driver_id = blocked_id;
    in.is_panvk = false;
    in.is_panvk_v9_or_newer = false;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }

  // 6. CVar=false -> disabled.
  {
    auto in = make_valid_input();
    in.cvar_enabled = false;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Missing BDA -> disabled.
  {
    auto in = make_valid_input();
    in.feature_buffer_device_address = false;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Missing PFNs -> disabled.
  {
    auto in = make_valid_input();
    in.pfns_loaded = false;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Low maxSamplerDescriptorBufferRange (< 64 KiB) -> disabled.
  {
    auto in = make_valid_input();
    in.max_sampler_descriptor_buffer_range = 32u * 1024u;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Low maxResourceDescriptorBufferRange (< 4 MiB) -> disabled.
  {
    auto in = make_valid_input();
    in.max_resource_descriptor_buffer_range = 2u * 1024u * 1024u;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Non-power-of-two alignment -> disabled.
  {
    auto in = make_valid_input();
    in.descriptor_buffer_offset_alignment = 48u;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // FSI active -> disabled.
  {
    auto in = make_valid_input();
    in.edram_fragment_shader_interlock = true;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Shader objects active -> disabled.
  {
    auto in = make_valid_input();
    in.use_shader_objects = true;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Missing shared memory BDA -> disabled.
  {
    auto in = make_valid_input();
    in.has_shared_memory_bda = false;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }
  // Shared memory host_buffer active -> disabled.
  {
    auto in = make_valid_input();
    in.has_shared_memory_host_buffer = true;
    W7_3A_CHECK(!vkq::EvaluateDescriptorBufferPolicy(in).enabled);
  }

  // 7. Static source & Refuted Fence checks on VulkanDevice and .inc tables.
  const std::string vk_device_h =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_device.h");
  const std::string vk_device_cc =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_device.cc");
  const std::string dbuf_inc = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "functions" /
      "device_ext_descriptor_buffer.inc");
  const std::string ext_fd_inc = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "functions" /
      "device_khr_external_memory_fd.inc");

  // Refuted Fence #15: ZERO VK_EXT_descriptor_heap anywhere in vulkan_device!
  W7_3A_CHECK(vk_device_h.find("VK_EXT_descriptor_heap") == std::string::npos);
  W7_3A_CHECK(vk_device_cc.find("VK_EXT_descriptor_heap") == std::string::npos);

  // CVar default false + boot prop override + UUIDs + extensions + PFNs.
  W7_3A_CHECK(vk_device_cc.find("vulkan_use_descriptor_buffer, false") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_cc.find("debug.xendroid.descriptor_buffer") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_h.find("ext_EXT_descriptor_buffer") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_h.find("ext_KHR_external_memory_fd") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_h.find("deviceUUID[VK_UUID_SIZE]") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_h.find("driverUUID[VK_UUID_SIZE]") !=
              std::string::npos);
  W7_3A_CHECK(vk_device_h.find("isPanvkV9OrNewer") != std::string::npos);
  W7_3A_CHECK(vk_device_cc.find("VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES") !=
              std::string::npos);
  W7_3A_CHECK(dbuf_inc.find("vkGetDescriptorSetLayoutSizeEXT") !=
              std::string::npos);
  W7_3A_CHECK(dbuf_inc.find("vkGetDescriptorSetLayoutBindingOffsetEXT") !=
              std::string::npos);
  W7_3A_CHECK(dbuf_inc.find("vkGetDescriptorEXT") != std::string::npos);
  W7_3A_CHECK(dbuf_inc.find("vkCmdBindDescriptorBuffersEXT") !=
              std::string::npos);
  W7_3A_CHECK(dbuf_inc.find("vkCmdSetDescriptorBufferOffsetsEXT") !=
              std::string::npos);
  W7_3A_CHECK(ext_fd_inc.find("vkGetMemoryFdKHR") != std::string::npos);
  W7_3A_CHECK(ext_fd_inc.find("vkGetMemoryFdPropertiesKHR") !=
              std::string::npos);
}

// -----------------------------------------------------------------------------
// Task 3A.4: DescriptorBufferRing pure allocator + Review Focus #1 (pipeline
// flags across monolithic/GPL/memexport compute + disk cache .dbuf isolation)
// + DeferredCommandBuffer commands + Refuted Fence #6/#15 checks.
// -----------------------------------------------------------------------------
void TestDescriptorBufferRingAllocator() {
  namespace vkg = xe::gpu::vulkan;

  // 1. ComputeSamplerDescriptorBufferSize honors range & address-space/2 caps.
  W7_3A_CHECK(vkg::ComputeSamplerDescriptorBufferSize(
                  4ull * 1024ull * 1024ull, 16ull * 1024ull * 1024ull,
                  16ull * 1024ull * 1024ull, 64u) == 4ull * 1024ull * 1024ull);
  W7_3A_CHECK(vkg::ComputeSamplerDescriptorBufferSize(
                  4ull * 1024ull * 1024ull, 512ull * 1024ull,
                  16ull * 1024ull * 1024ull, 64u) == 512ull * 1024ull);
  W7_3A_CHECK(vkg::ComputeSamplerDescriptorBufferSize(
                  4ull * 1024ull * 1024ull, 16ull * 1024ull * 1024ull,
                  2ull * 1024ull * 1024ull, 64u) == 1ull * 1024ull * 1024ull);
  // Rounds down to offset alignment.
  W7_3A_CHECK(vkg::ComputeSamplerDescriptorBufferSize(
                  4096u, 1000u, 0u, 64u) == 960u);

  // 2. Alignment to 32, 64, 256 with reserved Set 0 prefix.
  for (uint64_t align : {uint64_t(32), uint64_t(64), uint64_t(256)}) {
    vkg::DescriptorBufferRing ring;
    const uint64_t reserved = align + 7u;  // rounds up to 2 * align
    const uint64_t cap = align * 10u;
    W7_3A_CHECK(ring.Initialize(cap, align, reserved));
    W7_3A_CHECK(ring.reserved_prefix() == align * 2u);
    W7_3A_CHECK(ring.ring_size() == align * 8u);

    uint64_t off1 = 0, off2 = 0, off3 = 0;
    W7_3A_CHECK(ring.Allocate(1u, 17u, off1));
    W7_3A_CHECK(off1 == align * 2u);
    W7_3A_CHECK((off1 % align) == 0u);
    W7_3A_CHECK(ring.Allocate(1u, align + 1u, off2));
    W7_3A_CHECK(off2 == align * 3u);
    W7_3A_CHECK((off2 % align) == 0u);
    W7_3A_CHECK(ring.Allocate(1u, 1u, off3));
    W7_3A_CHECK(off3 == align * 5u);
    W7_3A_CHECK((off3 % align) == 0u);
  }

  // 3. Submission watermark protection & wraparound without splitting a set.
  {
    vkg::DescriptorBufferRing ring;
    // Reserved prefix = 64 (Set 0), ring_size = 1024 ([64, 1088)).
    W7_3A_CHECK(ring.Initialize(1088u, 64u, 64u));
    W7_3A_CHECK(ring.OldestPendingSubmission() == 0u);

    uint64_t off = 0;
    // Sub 1: [64, 192) -> 128 bytes.
    W7_3A_CHECK(ring.Allocate(1u, 128u, off));
    W7_3A_CHECK(off == 64u);
    ring.SealSubmission(1u);
    W7_3A_CHECK(ring.OldestPendingSubmission() == 1u);

    // Sub 2: [192, 960) -> 768 bytes. Remaining before end = 128 bytes.
    W7_3A_CHECK(ring.Allocate(2u, 768u, off));
    W7_3A_CHECK(off == 192u);
    ring.SealSubmission(2u);

    // Sub 3 wants 192 bytes: cannot fit in remaining 128 bytes at tail, must
    // wrap to offset 64, BUT Sub 1 (at [64, 192)) is still in-flight!
    W7_3A_CHECK(!ring.CanAllocate(192u));
    W7_3A_CHECK(!ring.Allocate(3u, 192u, off));

    // Even 128 bytes fits at [960, 1088) without wrapping!
    W7_3A_CHECK(ring.CanAllocate(128u));
    W7_3A_CHECK(ring.Allocate(3u, 128u, off));
    W7_3A_CHECK(off == 960u);
    ring.SealSubmission(3u);

    // Now ring is 100% full (1024/1024 used). Any request fails!
    W7_3A_CHECK(!ring.Allocate(4u, 64u, off));

    // Reclaim(1): frees [64, 192) = 128 bytes. Sub 2 ([192, 960)) & Sub 3
    // ([960, 1088)) remain protected!
    ring.Reclaim(1u);
    W7_3A_CHECK(ring.OldestPendingSubmission() == 2u);
    W7_3A_CHECK(!ring.Allocate(4u, 192u, off));  // Would overwrite Sub 2!
    W7_3A_CHECK(ring.Allocate(4u, 128u, off));   // Wraps cleanly to 64!
    W7_3A_CHECK(off == 64u);
    ring.SealSubmission(4u);

    // Reclaim(3): frees Sub 2 + Sub 3 across wraparound boundary!
    ring.Reclaim(3u);
    W7_3A_CHECK(ring.OldestPendingSubmission() == 4u);
    // Next allocation starts at 192 (never overlaps Sub 4 at [64, 192))!
    W7_3A_CHECK(ring.Allocate(5u, 256u, off));
    W7_3A_CHECK(off == 192u);
    ring.SealSubmission(5u);

    // Reclaim(5): completely empty again.
    ring.Reclaim(5u);
    W7_3A_CHECK(ring.OldestPendingSubmission() == 0u);
    W7_3A_CHECK(ring.FreeBytes() == 1024u);
  }

  // 4. Wraparound padding when tail has < requested bytes, after head advanced.
  {
    vkg::DescriptorBufferRing ring;
    W7_3A_CHECK(ring.Initialize(512u, 64u, 0u));
    uint64_t off = 0;
    W7_3A_CHECK(ring.Allocate(1u, 384u, off));  // [0, 384)
    W7_3A_CHECK(off == 0u);
    ring.SealSubmission(1u);
    W7_3A_CHECK(ring.Allocate(2u, 64u, off));   // [384, 448), 64 bytes left
    W7_3A_CHECK(off == 384u);
    ring.SealSubmission(2u);
    ring.Reclaim(1u);  // [0, 384) free, [384, 448) still in-flight!
    // Request 192 bytes: cannot split across [448, 512), wraps to 0 -> [0, 192)!
    W7_3A_CHECK(ring.Allocate(3u, 192u, off));
    W7_3A_CHECK(off == 0u);
    // Request another 256 bytes: [192, 448) would overlap Sub 2 at [384, 448)!
    W7_3A_CHECK(!ring.Allocate(3u, 256u, off));
    // Request 192 bytes: [192, 384) fits strictly before Sub 2!
    W7_3A_CHECK(ring.Allocate(3u, 192u, off));
    W7_3A_CHECK(off == 192u);
  }
}

void TestDescriptorBufferSourceContractsAndReviewFocus1(
    const fs::path& xenia_src) {
  const std::string dbuf_h =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "vulkan_descriptor_buffer.h");
  const std::string dcb_h =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "deferred_command_buffer.h");
  const std::string dcb_cc =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "deferred_command_buffer.cc");
  const std::string vcp_h =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "vulkan_command_processor.h");
  const std::string vcp_cc =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "vulkan_command_processor.cc");
  const std::string pc_cc =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "vulkan_pipeline_cache.cc");

  // DeferredCommandBuffer commands + replay stat table update.
  W7_3A_CHECK(dcb_h.find("CmdVkBindDescriptorBuffersEXT") != std::string::npos);
  W7_3A_CHECK(dcb_h.find("CmdVkSetDescriptorBufferOffsetsEXT") !=
              std::string::npos);
  W7_3A_CHECK(dcb_h.find("kReplayStatCommandCount = 69") != std::string::npos);
  W7_3A_CHECK(dcb_cc.find("dfn.vkCmdBindDescriptorBuffersEXT") !=
              std::string::npos);
  W7_3A_CHECK(dcb_cc.find("dfn.vkCmdSetDescriptorBufferOffsetsEXT") !=
              std::string::npos);

  // Review Focus #1: VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT on monolithic
  // graphics, GPL libraries & link, AND memexport_only_compute!
  W7_3A_CHECK(pc_cc.find("VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT") !=
              std::string::npos);
  W7_3A_CHECK(vcp_cc.find("VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT") !=
              std::string::npos);
  // Review Focus #1: Persistent disk VkPipelineCache filename isolation (.dbuf).
  W7_3A_CHECK(pc_cc.find("\".dbuf\"") != std::string::npos);
  // Shader objects disabled when descriptor buffer is active.
  W7_3A_CHECK(pc_cc.find("command_processor_.use_descriptor_buffer()") !=
              std::string::npos);

  // VUID-08000: UNIFORM_BUFFER_DYNAMIC and push_descriptor forced OFF when
  // descriptor buffer is active.
  W7_3A_CHECK(vcp_h.find("bool use_descriptor_buffer() const") !=
              std::string::npos);
  W7_3A_CHECK(vcp_cc.find("VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT") !=
              std::string::npos);
  W7_3A_CHECK(vcp_cc.find("EvaluateDescriptorBufferPolicy(") !=
              std::string::npos);
  W7_3A_CHECK(vcp_cc.find("!use_descriptor_buffer_") != std::string::npos);

  // Refuted Fence #6: ZERO COMBINED_IMAGE_SAMPLER in descriptor buffer path.
  W7_3A_CHECK(dbuf_h.find("COMBINED_IMAGE_SAMPLER") == std::string::npos);
  W7_3A_CHECK(vcp_cc.find("pCombinedImageSampler") == std::string::npos);

  // Refuted Fence #15: ZERO VK_EXT_descriptor_heap across all 3A files.
  W7_3A_CHECK(dbuf_h.find("VK_EXT_descriptor_heap") == std::string::npos);
  W7_3A_CHECK(dcb_h.find("VK_EXT_descriptor_heap") == std::string::npos);
  W7_3A_CHECK(dcb_cc.find("VK_EXT_descriptor_heap") == std::string::npos);
  W7_3A_CHECK(vcp_h.find("VK_EXT_descriptor_heap") == std::string::npos);
  W7_3A_CHECK(vcp_cc.find("VK_EXT_descriptor_heap") == std::string::npos);
  W7_3A_CHECK(pc_cc.find("VK_EXT_descriptor_heap") == std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  fs::path cpp_dir;
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    const fs::path arg(argv[1]);
    if (fs::exists(arg / "xenia" / "src" / "xenia")) {
      cpp_dir = arg;
    } else if (fs::exists(arg / "emulator-core" / "src" / "main" / "cpp" /
                          "xenia" / "src" / "xenia")) {
      cpp_dir = arg / "emulator-core" / "src" / "main" / "cpp";
    } else {
      cpp_dir = arg;
    }
  } else {
    cpp_dir = fs::path(__FILE__).parent_path().parent_path().parent_path() /
              "main" / "cpp";
  }
  const fs::path xenia_src = cpp_dir / "xenia" / "src" / "xenia";

  TestReplayWaitMsDedupFix(xenia_src);
  TestTurnipPushDescriptorBlacklistAndSmallReadbackRetirement(xenia_src);
  TestHostCachedCoherentUploadRingPolicy(xenia_src);
  TestDescriptorBufferPolicyAndDeviceNegotiation(xenia_src);
  TestDescriptorBufferRingAllocator();
  TestDescriptorBufferSourceContractsAndReviewFocus1(xenia_src);

  std::printf("wave7_onda3a_vk_desc_rings_test: PASS\n");
  return 0;
}
