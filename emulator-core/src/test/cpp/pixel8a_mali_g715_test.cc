// Local Windows C++20 regression suite for Pixel 8a (Tensor G3 / Mali-G715 r54p3).
// Runs in < 1 second via g++ without building an Android APK.
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "xenia/base/android_cpu_topology.h"
#include "xenia/gpu/vulkan/thermal_vrs_controller.h"
#include "xenia/gpu/vulkan/vulkan_driver_quirks.h"

namespace fs = std::filesystem;

static std::string ReadText(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "Missing file: %s\n", p.string().c_str());
    std::exit(2);
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <xenia-src-dir>\n", argv[0]);
    return 2;
  }
  const fs::path xenia_src(argv[1]);

  // 1. Tensor G3 3-tier topology (4x A510, 4x A715, 1x Cortex-X3)
  const uint32_t tensor_g3[9] = {1704000, 1704000, 1704000, 1704000, 2367000,
                                 2367000, 2367000, 2367000, 2914000};
  auto topo = xe::ClassifyCpuMaxFreqs(tensor_g3, 9);
  assert(topo.is_heterogeneous);
  assert(topo.little_mask == 0x0Full);
  assert(topo.mid_mask == 0xF0ull);
  assert(topo.big_mask == 0x100ull);
  assert(topo.perf_mask == 0x1F0ull);
  assert(topo.compiler_mask == 0xFFull);
  assert((topo.compiler_mask & topo.big_mask) == 0ull);

  // 2. Mali-G715 r54p3 driver classification & quirks
  auto cls = xe::gpu::vulkan::ClassifyVulkanDriver(
      xe::gpu::vulkan::kVendorIdArm,
      xe::gpu::vulkan::kVkDriverIdArmProprietary, "Mali-G715",
      "v1.r54p3-00eac0.d6609729a0c2466c24fd0530143c8edf");
  assert(cls.is_arm_proprietary);
  assert(!cls.is_panvk);
  assert(cls.mali_driver_major == 54u);
  assert(cls.mali_driver_minor == 3u);
  auto quirks = xe::gpu::vulkan::ComputeMaliQuirks(
      cls.is_arm_proprietary, cls.is_panvk, cls.mali_driver_major,
      cls.mali_driver_minor, /*is_job_manager=*/false);
  assert(quirks.enforce_host_coherent_readback);
  assert(!quirks.allow_push_descriptor);
  assert(quirks.allow_dynamic_rendering);

  // 3. Thermal VRS controller escalates cleanly under moderate/severe thermals
  xe::gpu::vulkan::ThermalVrsController vrs;
  xe::ThermalSample mod{};
  mod.has_status = true;
  mod.status = xe::kThermalStatusModerate;
  vrs.Update(1000, mod, false);
  assert(vrs.current_rate() == 0u);  // dwell guard
  vrs.Update(2500, mod, false);
  assert(vrs.current_rate() == 1u);  // 2x1 VRS engaged

  // 4. Source contracts: prevent regressions of real Pixel 8a Mali-G715 bugs
  const std::string translator =
      ReadText(xenia_src / "xenia/gpu/spirv_shader_translator.cc");
  assert(translator.find("features_.clip_distance") != std::string::npos);
  assert(translator.find("features_.cull_distance") != std::string::npos);
  assert(translator.find("spv::CapabilityClipDistance") != std::string::npos);
  assert(translator.find("spv::CapabilityCullDistance") != std::string::npos);

  const std::string cache =
      ReadText(xenia_src / "xenia/gpu/guest_spirv_shader_cache.cc");
  assert(cache.find("translator_features.clip_distance") != std::string::npos);
  assert(cache.find("translator_features.cull_distance") != std::string::npos);

  const std::string vk_dev =
      ReadText(xenia_src / "xenia/ui/vulkan/vulkan_device.cc");
  assert(vk_dev.find("kVendorIdArm") != std::string::npos);
  assert(vk_dev.find("KHR_fragment_shading_rate") != std::string::npos);

  const std::string presenter =
      ReadText(xenia_src / "xenia/ui/vulkan/vulkan_presenter.cc");
  assert(presenter.find("vendorID == 0x13B5u") != std::string::npos);

  std::printf("pixel8a_mali_g715_test: ALL PASS\n");
  return 0;
}
