// SPDX-License-Identifier: BSD-3-Clause
// Unit tests for Wave 7 Onda 4A:
// - Task 4A.1: Opt-in FP16 RelaxedPrecision CAS & SGSR postprocess shaders
// - Task 4A.2: Unambiguous D24S8 precision probe table (Vulkan Spec §3.9.1.4)
// - Task 4A.3: Mali/PanVK SELinux-safe GPU busy telemetry, Turnip block on
//              VK_EXT_descriptor_buffer, and clean retirement of
//              vulkan_upload_rings_host_cached.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define XENIA_UI_VULKAN_PRESENTER_PURE_LOGIC_ONLY
#include "xenia/gpu/vulkan/d24s8_precision_probe.h"
#include "xenia/gpu/vulkan/vulkan_driver_quirks.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"

namespace {

#define W7_4A_CHECK(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "W7_4A check failed (%s:%d): %s\n", __FILE__,  \
                   __LINE__, #cond);                                      \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_4A_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ToLowerAscii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return s;
}

void AssertCleanRoomHygiene(const fs::path& path) {
  const std::string lower = ToLowerAscii(ReadSourceText(path));
  W7_4A_CHECK(lower.find("kiwi_") == std::string::npos);
  W7_4A_CHECK(lower.find("polyform") == std::string::npos);
}

// Verify every layout(offset = ...) member inside a layout(push_constant) block
// declares explicit `highp` to prevent 10-bit subpixel drift at 2772x1280
// (Review Focus RF-3).
void AssertPushConstantBlockAllHighp(const std::string& glsl_text) {
  const size_t pc_pos = glsl_text.find("layout(push_constant)");
  W7_4A_CHECK(pc_pos != std::string::npos);
  const size_t open_brace = glsl_text.find('{', pc_pos);
  W7_4A_CHECK(open_brace != std::string::npos);
  const size_t close_brace = glsl_text.find('}', open_brace);
  W7_4A_CHECK(close_brace != std::string::npos);

  const std::string block =
      glsl_text.substr(open_brace + 1, close_brace - open_brace - 1);
  std::istringstream lines(block);
  std::string line;
  size_t member_count = 0;
  while (std::getline(lines, line)) {
    if (line.find("layout(offset") != std::string::npos) {
      W7_4A_CHECK(line.find("highp ") != std::string::npos);
      ++member_count;
    }
  }
  W7_4A_CHECK(member_count >= 2u);
}

// ============================================================================
// Task 4A.1: Opt-In FP16 RelaxedPrecision Spatial Upscaling (CAS & SGSR)
// ============================================================================

void TestFp16PostprocessVariantSelection() {
  using xe::ui::vulkan::PostprocessEffectSlot;
  using xe::ui::vulkan::PostprocessShaderVariant;
  using xe::ui::vulkan::SelectPostprocessShaderVariant;

  // When fp16_enabled == false, EVERY effect must stay on kDefault.
  for (uint32_t i = 0; i < uint32_t(PostprocessEffectSlot::kCount); ++i) {
    W7_4A_CHECK(SelectPostprocessShaderVariant(PostprocessEffectSlot(i),
                                               false) ==
                PostprocessShaderVariant::kDefault);
  }

  // When fp16_enabled == true, ONLY CAS sharpen/resample and SGSR base (+dither)
  // switch to kFp16Relaxed.
  W7_4A_CHECK(SelectPostprocessShaderVariant(
                  PostprocessEffectSlot::kCasSharpen, true) ==
              PostprocessShaderVariant::kFp16Relaxed);
  W7_4A_CHECK(SelectPostprocessShaderVariant(
                  PostprocessEffectSlot::kCasSharpenDither, true) ==
              PostprocessShaderVariant::kFp16Relaxed);
  W7_4A_CHECK(SelectPostprocessShaderVariant(
                  PostprocessEffectSlot::kCasResample, true) ==
              PostprocessShaderVariant::kFp16Relaxed);
  W7_4A_CHECK(SelectPostprocessShaderVariant(
                  PostprocessEffectSlot::kCasResampleDither, true) ==
              PostprocessShaderVariant::kFp16Relaxed);
  W7_4A_CHECK(
      SelectPostprocessShaderVariant(PostprocessEffectSlot::kSgsr, true) ==
      PostprocessShaderVariant::kFp16Relaxed);
  W7_4A_CHECK(SelectPostprocessShaderVariant(
                  PostprocessEffectSlot::kSgsrDither, true) ==
              PostprocessShaderVariant::kFp16Relaxed);

  // Bilinear, FSR, SGSR Edge Direction, Lanczos, and CRT stay kDefault.
  for (PostprocessEffectSlot slot : {
           PostprocessEffectSlot::kBilinear,
           PostprocessEffectSlot::kBilinearDither,
           PostprocessEffectSlot::kFsrEasu,
           PostprocessEffectSlot::kFsrRcas,
           PostprocessEffectSlot::kFsrRcasDither,
           PostprocessEffectSlot::kLanczos,
           PostprocessEffectSlot::kLanczosDither,
           PostprocessEffectSlot::kCrt,
           PostprocessEffectSlot::kCrtDither,
           PostprocessEffectSlot::kSgsrEdgeDirection,
           PostprocessEffectSlot::kSgsrEdgeDirectionDither,
       }) {
    W7_4A_CHECK(SelectPostprocessShaderVariant(slot, true) ==
                PostprocessShaderVariant::kDefault);
  }
}

void TestFp16PostprocessShaderAndPresenterContracts(const fs::path& xenia_src) {
  const fs::path shaders_dir = xenia_src / "ui" / "shaders";

  const fs::path cas_common =
      shaders_dir / "guest_output_ffx_cas_fp16_common.glsli";
  const fs::path sgsr_common = shaders_dir / "guest_output_sgsr_fp16.glsli";
  AssertCleanRoomHygiene(cas_common);
  AssertCleanRoomHygiene(sgsr_common);

  const std::string cas_text = ReadSourceText(cas_common);
  const std::string sgsr_text = ReadSourceText(sgsr_common);

  // RF-3: Both shared bodies MUST declare mediump float + highp int, and
  // explicitly qualify every push_constant member as highp.
  for (const std::string& body : {cas_text, sgsr_text}) {
    W7_4A_CHECK(body.find("precision mediump float;") != std::string::npos);
    W7_4A_CHECK(body.find("precision highp int;") != std::string::npos);
    AssertPushConstantBlockAllHighp(body);
    // Dither helper MUST be included before `precision mediump float;`.
    const size_t dither_pos = body.find("#include \"dither_8bpc.xesli\"");
    const size_t mediump_pos = body.find("precision mediump float;");
    W7_4A_CHECK(dither_pos != std::string::npos && dither_pos < mediump_pos);
    // Disallow invalid GLSL expression-level precision constructors.
    W7_4A_CHECK(body.find("highp vec2(") == std::string::npos);
    W7_4A_CHECK(body.find("highp ivec2(") == std::string::npos);
  }

  // Exact push constant offsets matching Presenter::CasSharpenConstants /
  // CasResampleConstants and Presenter::SgsrConstants.
  W7_4A_CHECK(cas_text.find("layout(offset = 16) highp ivec2 output_offset;") !=
              std::string::npos);
  W7_4A_CHECK(
      cas_text.find("layout(offset = 24) highp vec2 input_output_size_ratio;") !=
      std::string::npos);
  W7_4A_CHECK(
      cas_text.find("layout(offset = 32) highp float sharpness_post_setup;") !=
      std::string::npos);
  W7_4A_CHECK(
      cas_text.find("layout(offset = 24) highp float sharpness_post_setup;") !=
      std::string::npos);

  W7_4A_CHECK(
      sgsr_text.find("layout(offset = 16) highp ivec2 output_offset;") !=
      std::string::npos);
  W7_4A_CHECK(
      sgsr_text.find("layout(offset = 24) highp vec2 output_size_inv;") !=
      std::string::npos);
  W7_4A_CHECK(
      sgsr_text.find("layout(offset = 32) highp vec4 viewport_info;") !=
      std::string::npos);
  W7_4A_CHECK(
      sgsr_text.find("layout(offset = 48) highp float edge_sharpness;") !=
      std::string::npos);
  // Base SGSR FP16 must NOT enable UseEdgeDirection (that is sgsr_edge).
  W7_4A_CHECK(sgsr_text.find("#define UseEdgeDirection") == std::string::npos);

  struct ShaderEntryExpectation {
    const char* filename;
    const char* expected_include;
    bool expect_resample;
    bool expect_dither;
  };
  const ShaderEntryExpectation entries[] = {
      {"guest_output_ffx_cas_sharpen_fp16.ps.glsl",
       "guest_output_ffx_cas_fp16_common.glsli", false, false},
      {"guest_output_ffx_cas_sharpen_fp16_dither.ps.glsl",
       "guest_output_ffx_cas_fp16_common.glsli", false, true},
      {"guest_output_ffx_cas_resample_fp16.ps.glsl",
       "guest_output_ffx_cas_fp16_common.glsli", true, false},
      {"guest_output_ffx_cas_resample_fp16_dither.ps.glsl",
       "guest_output_ffx_cas_fp16_common.glsli", true, true},
      {"guest_output_sgsr_fp16.ps.glsl", "guest_output_sgsr_fp16.glsli", false,
       false},
      {"guest_output_sgsr_fp16_dither.ps.glsl", "guest_output_sgsr_fp16.glsli",
       false, true},
  };
  for (const auto& entry : entries) {
    const fs::path p = shaders_dir / entry.filename;
    AssertCleanRoomHygiene(p);
    const std::string text = ReadSourceText(p);
    W7_4A_CHECK(text.find("#version 450") != std::string::npos);
    W7_4A_CHECK(text.find("GL_GOOGLE_include_directive") != std::string::npos);
    W7_4A_CHECK(text.find("GL_EXT_samplerless_texture_functions") !=
                std::string::npos);
    W7_4A_CHECK(text.find("GL_EXT_control_flow_attributes") !=
                std::string::npos);
    W7_4A_CHECK(text.find(std::string("#include \"") + entry.expected_include +
                          "\"") != std::string::npos);
    W7_4A_CHECK((text.find("XE_CAS_RESAMPLE") != std::string::npos) ==
                entry.expect_resample);
    W7_4A_CHECK((text.find("XE_GUEST_OUTPUT_DITHER") != std::string::npos) ==
                entry.expect_dither);
  }

  // Presenter CVar (promoted default=true after Wave 7 Onda 5 Gate O5-3 N=8
  // PASS), boot prop, SPIR-V header includes, and Refuted Fence #21.
  const std::string presenter_cc =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_presenter.cc");
  const std::string presenter_h =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_presenter.h");
  W7_4A_CHECK(presenter_cc.find("vulkan_postprocess_fp16, true") !=
              std::string::npos);
  W7_4A_CHECK(presenter_cc.find("debug.xendroid.postprocess_fp16") !=
              std::string::npos);
  W7_4A_CHECK(presenter_cc.find("UPDATE_from_bool(vulkan_postprocess_fp16") ==
              std::string::npos);
  W7_4A_CHECK(presenter_cc.find("SelectPostprocessShaderVariant(") !=
              std::string::npos);
  // Refuted Fence #21: ZERO VK_QCOM_rotated_copy_commands.
  W7_4A_CHECK(presenter_cc.find("VK_QCOM_rotated_copy_commands") ==
              std::string::npos);
  W7_4A_CHECK(presenter_h.find("VK_QCOM_rotated_copy_commands") ==
              std::string::npos);

  for (const char* header : {
           "guest_output_ffx_cas_sharpen_fp16_ps.h",
           "guest_output_ffx_cas_sharpen_fp16_dither_ps.h",
           "guest_output_ffx_cas_resample_fp16_ps.h",
           "guest_output_ffx_cas_resample_fp16_dither_ps.h",
           "guest_output_sgsr_fp16_ps.h",
           "guest_output_sgsr_fp16_dither_ps.h",
       }) {
    W7_4A_CHECK(presenter_cc.find(header) != std::string::npos);
  }
}

// ============================================================================
// Task 4A.2: Unambiguous D24S8 Precision Probe (Review Focus RF-2)
// ============================================================================

void TestD24S8ProbeUnambiguousMathAndRejection(const fs::path& xenia_src) {
  namespace vk = xe::gpu::vulkan;

  // 0x800000 is the classic half-ULP trap (+0.500000 ULP, within +-0.6 legal
  // window for BOTH 0x800000 and 0x800001 under Vulkan Spec §3.9.1.4).
  W7_4A_CHECK(!vk::IsD24S8ProbeValueUnambiguous(0x800000u));
  W7_4A_CHECK(vk::D24S8ProbeRoundTripErrorUlp(0x800000u) >= 0.49);
  W7_4A_CHECK(!vk::IsD24S8ProbeValueUnambiguous(0x01000000u));

  // Verify the 8-sample table: 7 strictly unambiguous samples (< 0.4 ULP)
  // plus 0x800000 at index 5 (< 0.5 ULP) to enforce Xenia's stricter bit-exact
  // EDRAM aliasing contract across [0x800000, 0x8FFFFE] and reject 4-bit
  // fractional UNORM24 converters (such as Adreno 825).
  const uint32_t expected[8] = {
      0x000001u, 0x000002u, 0x000101u, 0x3FFFFFu,
      0x7FFFFFu, 0x800000u, 0xFFFFFDu, 0xFFFFFEu,
  };
  double max_unambiguous_err = 0.0;
  for (size_t i = 0; i < vk::kD24S8ProbeValueCount; ++i) {
    W7_4A_CHECK(vk::kD24S8ProbeValues[i] == expected[i]);
    const double err =
        vk::D24S8ProbeRoundTripErrorUlp(vk::kD24S8ProbeValues[i]);
    if (i == 5u) {
      W7_4A_CHECK(!vk::IsD24S8ProbeValueUnambiguous(vk::kD24S8ProbeValues[i]));
      W7_4A_CHECK(err < 0.5);
    } else {
      W7_4A_CHECK(vk::IsD24S8ProbeValueUnambiguous(vk::kD24S8ProbeValues[i]));
      W7_4A_CHECK(err < 0.4);
      if (err > max_unambiguous_err) {
        max_unambiguous_err = err;
      }
      // Nearest neighbor v +- 1 must be > 0.6 ULP away (unique Vulkan result).
      W7_4A_CHECK((1.0 - err) > 0.6);
    }
  }
  W7_4A_CHECK(max_unambiguous_err <= 0.032);

  // Exact readback passes.
  size_t mismatch = 999u;
  W7_4A_CHECK(vk::EvaluateD24S8ProbeReadback(expected, 8u, &mismatch));

  // Simulated D16 truncation: round(v * 65535 / 16777215) * 16777215 / 65535.
  uint32_t d16_readback[8] = {};
  for (size_t i = 0; i < 8u; ++i) {
    const double q16 =
        std::llround(static_cast<double>(expected[i]) * 65535.0 / 16777215.0);
    d16_readback[i] = static_cast<uint32_t>(
        std::llround(q16 * 16777215.0 / 65535.0));
  }
  W7_4A_CHECK(!vk::EvaluateD24S8ProbeReadback(d16_readback, 8u, &mismatch));

  // Simulated FP20 / 20-bit truncation (bottom 4 bits cleared).
  uint32_t fp20_readback[8] = {};
  for (size_t i = 0; i < 8u; ++i) {
    fp20_readback[i] = expected[i] & ~0xFu;
  }
  W7_4A_CHECK(!vk::EvaluateD24S8ProbeReadback(fp20_readback, 8u, &mismatch));

  // Simulated 23-bit UNORM truncation (LSB dropped).
  uint32_t u23_readback[8] = {};
  for (size_t i = 0; i < 8u; ++i) {
    u23_readback[i] = (expected[i] >> 1) << 1;
  }
  W7_4A_CHECK(!vk::EvaluateD24S8ProbeReadback(u23_readback, 8u, &mismatch));

  // Diagnostics & promoted default contracts (Gate G2 8/8 exact PASS on Turnip
  // Adreno 825).
  const std::string probe_cc =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "d24s8_precision_probe.cc");
  const std::string rtc_cc = ReadSourceText(
      xenia_src / "gpu" / "vulkan" / "vulkan_render_target_cache.cc");
  W7_4A_CHECK(probe_cc.find("ulp_err") != std::string::npos);
  W7_4A_CHECK(rtc_cc.find("ulp_err") != std::string::npos);
  W7_4A_CHECK(rtc_cc.find("vulkan_depth_unorm24_probe, true") !=
              std::string::npos);
}

// ============================================================================
// Task 4A.3: Mali/PanVK SELinux Telemetry, Turnip DescriptorBuffer Block,
// and Clean Retirement of vulkan_upload_rings_host_cached
// ============================================================================

void TestMaliPanvkTelemetryDescriptorBufferAndUploadRingRetirement(
    const fs::path& xenia_src) {
  namespace vkq = xe::gpu::vulkan;

  // 1. SELinux-safe GPU busy sysfs candidates on Android untrusted_app.
  for (vkq::VulkanDriverFamily fam : {
           vkq::VulkanDriverFamily::kUnknown,
           vkq::VulkanDriverFamily::kQualcommKgsl,
           vkq::VulkanDriverFamily::kArmMali,
           vkq::VulkanDriverFamily::kMesaPanvk,
           vkq::VulkanDriverFamily::kSamsungXclipse,
       }) {
    const auto list =
        vkq::SelectGpuBusySysfsCandidates(fam, /*android_untrusted_app=*/true);
    W7_4A_CHECK(list.count >= 1u);
    W7_4A_CHECK(list.count <= vkq::GpuBusySysfsCandidateList::kMaxCandidates);
    W7_4A_CHECK(std::strcmp(list.paths[0], "/sys/kernel/gpu/gpu_busy") == 0);
    W7_4A_CHECK(!list.allow_directory_scan);
    for (size_t i = 0; i < list.count; ++i) {
      W7_4A_CHECK(list.paths[i] != nullptr);
      const std::string p(list.paths[i]);
      W7_4A_CHECK(p.find("/dev/mali0") == std::string::npos);
      W7_4A_CHECK(p.find("/sys/devices/platform") == std::string::npos);
      W7_4A_CHECK(p.find("/sys/class/devfreq") == std::string::npos);
    }
  }

  // Qualcomm KGSL list includes GKI + KGSL nodes.
  {
    const auto qcom = vkq::SelectGpuBusySysfsCandidates(
        vkq::VulkanDriverFamily::kQualcommKgsl, true);
    bool has_gpubusy = false;
    bool has_percentage = false;
    for (size_t i = 0; i < qcom.count; ++i) {
      if (std::strcmp(qcom.paths[i], "/sys/class/kgsl/kgsl-3d0/gpubusy") == 0) {
        has_gpubusy = true;
      }
      if (std::strcmp(qcom.paths[i],
                      "/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage") == 0) {
        has_percentage = true;
      }
    }
    W7_4A_CHECK(has_gpubusy);
    W7_4A_CHECK(has_percentage);
  }

  // Mali & PanVK include GKI + direct mali0 sysfs utilization (never /dev/mali0).
  for (vkq::VulkanDriverFamily fam :
       {vkq::VulkanDriverFamily::kArmMali,
        vkq::VulkanDriverFamily::kMesaPanvk}) {
    const auto mali = vkq::SelectGpuBusySysfsCandidates(fam, true);
    bool has_mali_util = false;
    for (size_t i = 0; i < mali.count; ++i) {
      if (std::strcmp(mali.paths[i],
                      "/sys/class/misc/mali0/device/utilization") == 0) {
        has_mali_util = true;
      }
    }
    W7_4A_CHECK(has_mali_util);
  }

  // Non-Android Linux allows directory scan fallback.
  {
    const auto desktop_mali = vkq::SelectGpuBusySysfsCandidates(
        vkq::VulkanDriverFamily::kArmMali, /*android_untrusted_app=*/false);
    W7_4A_CHECK(desktop_mali.allow_directory_scan);
    W7_4A_CHECK(std::strcmp(desktop_mali.paths[0],
                            "/sys/kernel/gpu/gpu_busy") == 0);
  }

  // Driver family telemetry classifier.
  W7_4A_CHECK(vkq::ClassifyGpuTelemetryFamily(vkq::kVendorIdQualcomm,
                                              vkq::kVkDriverIdMesaTurnip,
                                              false) ==
              vkq::VulkanDriverFamily::kQualcommKgsl);
  W7_4A_CHECK(vkq::ClassifyGpuTelemetryFamily(vkq::kVendorIdArm,
                                              vkq::kVkDriverIdMesaPanvk,
                                              true) ==
              vkq::VulkanDriverFamily::kMesaPanvk);
  W7_4A_CHECK(vkq::ClassifyGpuTelemetryFamily(vkq::kVendorIdArm,
                                              vkq::kVkDriverIdArmProprietary,
                                              false) ==
              vkq::VulkanDriverFamily::kArmMali);
  W7_4A_CHECK(vkq::ClassifyGpuTelemetryFamily(
                  vkq::kVendorIdSamsung, vkq::kVkDriverIdSamsungProprietary,
                  false) == vkq::VulkanDriverFamily::kSamsungXclipse);

  // 2. Expanded IsPanvkV9OrNewer coverage (Valhall/5th-Gen + CSF v10..v13 vs
  //    Bifrost v6/v7).
  for (const auto& pair : std::vector<std::pair<const char*, const char*>>{
           {"Mali-G620", "Mesa 25.1"},
           {"Mali-G625", "Mesa 25.1"},
           {"Immortalis-G720", "Mesa 25.2"},
           {"Mali-G725", "Mesa 25.2"},
           {"Immortalis-G925", "Mesa 25.2"},
           {"Mali-Unknown", "PanVK v10"},
           {"Mali-Unknown", "PanVK v11"},
           {"Mali-Unknown", "PanVK v12"},
           {"Mali-Unknown", "PanVK v13"},
           {"Mali-Unknown", "PanVK CSF"},
       }) {
    W7_4A_CHECK(vkq::IsPanvkV9OrNewer(pair.first, pair.second));
  }
  for (const auto& pair : std::vector<std::pair<const char*, const char*>>{
           {"Mali-G52", "Mesa 25.1"},
           {"Mali-G57", "Mesa 25.1"},
           {"Mali-G68", "Mesa 25.1"},
           {"Mali-G76", "Mesa 25.1"},
           {"Mali-G78", "Mesa 25.1"},
           {"Mali-Unknown", "PanVK v6"},
           {"Mali-Unknown", "PanVK v7"},
           {"Mali-G57 (Bifrost)", "PanVK CSF"},
       }) {
    W7_4A_CHECK(!vkq::IsPanvkV9OrNewer(pair.first, pair.second));
  }

  // 3. Refuted Fence #17: EvaluateDescriptorBufferPolicy MUST reject Mesa
  //    Turnip and allow ONLY PanVK v9+.
  vkq::DescriptorBufferPolicyInput base_in;
  base_in.cvar_enabled = true;
  base_in.ext_enabled = true;
  base_in.feature_descriptor_buffer = true;
  base_in.feature_buffer_device_address = true;
  base_in.pfns_loaded = true;
  base_in.max_descriptor_buffer_bindings = 4;
  base_in.max_resource_descriptor_buffer_bindings = 4;
  base_in.max_sampler_descriptor_buffer_bindings = 2;
  base_in.max_resource_descriptor_buffer_range = 16u * 1024u * 1024u;
  base_in.max_sampler_descriptor_buffer_range = 256u * 1024u;
  base_in.descriptor_buffer_offset_alignment = 64u;
  base_in.uniform_buffer_descriptor_size = 16u;
  base_in.storage_buffer_descriptor_size = 16u;
  base_in.sampled_image_descriptor_size = 64u;
  base_in.sampler_descriptor_size = 32u;
  base_in.has_shared_memory_bda = true;

  {
    auto turnip_in = base_in;
    turnip_in.driver_id = vkq::kVkDriverIdMesaTurnip;
    turnip_in.is_panvk = false;
    turnip_in.is_panvk_v9_or_newer = false;
    const auto res = vkq::EvaluateDescriptorBufferPolicy(turnip_in);
    W7_4A_CHECK(!res.enabled);
    W7_4A_CHECK(std::strcmp(res.reason, "driver_not_allowed") == 0);
  }
  {
    auto panvk_in = base_in;
    panvk_in.driver_id = vkq::kVkDriverIdMesaPanvk;
    panvk_in.is_panvk = true;
    panvk_in.is_panvk_v9_or_newer = true;
    const auto res = vkq::EvaluateDescriptorBufferPolicy(panvk_in);
    W7_4A_CHECK(res.enabled);
  }

  // 4. Static source contracts:
  //    - Clean retirement of vulkan_upload_rings_host_cached (Refuted Fence #18)
  //    - SelectHostCachedCoherentUploadType RETAINED for DescriptorBuffer in
  //      vulkan_command_processor.cc
  //    - ZERO opendir() in Android telemetry path of vulkan_device.cc
  //    - memory_requirements_expanded & BDA intact in vulkan_upload_buffer_pool
  const std::string vk_device_h =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_device.h");
  const std::string vk_device_cc =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_device.cc");
  const std::string vk_util_h =
      ReadSourceText(xenia_src / "ui" / "vulkan" / "vulkan_util.h");
  const std::string vk_pool_cc = ReadSourceText(
      xenia_src / "ui" / "vulkan" / "vulkan_upload_buffer_pool.cc");

  W7_4A_CHECK(vk_device_cc.find("vulkan_upload_rings_host_cached") ==
              std::string::npos);
  W7_4A_CHECK(vk_device_cc.find("debug.xendroid.upload_rings_host_cached") ==
              std::string::npos);
  W7_4A_CHECK(vk_util_h.find("vulkan_upload_rings_host_cached") ==
              std::string::npos);

  // SelectHostCachedCoherentUploadType MUST remain available (used by
  // DescriptorBuffer allocation in vulkan_command_processor.cc:16197).
  W7_4A_CHECK(vkq::SelectHostCachedCoherentUploadType(
                  0b11u, 0b11u, 0b11u, 0b11u, 0b10u) == 1u);

  // Android SELinux telemetry hardening in vulkan_device.{h,cc}.
  W7_4A_CHECK(vk_device_cc.find("opendir(") == std::string::npos);
  W7_4A_CHECK(vk_device_cc.find("/dev/mali0") == std::string::npos);
  W7_4A_CHECK(vk_device_cc.find("SelectGpuBusySysfsCandidates(") !=
              std::string::npos);
  W7_4A_CHECK(vk_device_cc.find("access(") != std::string::npos);
  W7_4A_CHECK(vk_device_h.find("gpu_busy_probe_exhausted_") !=
              std::string::npos);

  // Preserved upload buffer pool bugfix & BDA support.
  W7_4A_CHECK(
      vk_pool_cc.find("memory_requirements_expanded.memoryTypeBits") !=
      std::string::npos);
  W7_4A_CHECK(vk_pool_cc.find("VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT") !=
              std::string::npos);
}

// ============================================================================
// Hardening H1 (P2-1a/b + P2-2): D24S8 TRANSFER_SRC_BIT gate + api_error log
// distinction & Processor::EnableDynamicCode() transition invalidation
// ============================================================================
void TestHardeningH1D24S8AndDynamicCodeContracts(const fs::path& xenia_src) {
  // P2-1a/b: D24S8 precision probe checks VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
  // before probing and distinguishes api_error vs precision mismatch.
  const std::string probe_h =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "d24s8_precision_probe.h");
  const std::string probe_cc =
      ReadSourceText(xenia_src / "gpu" / "vulkan" / "d24s8_precision_probe.cc");
  const std::string rtc_cc = ReadSourceText(
      xenia_src / "gpu" / "vulkan" / "vulkan_render_target_cache.cc");

  W7_4A_CHECK(probe_h.find("D24S8ProbeStatus") != std::string::npos);
  W7_4A_CHECK(probe_h.find("D24S8PrecisionProbeResult") != std::string::npos);
  W7_4A_CHECK(probe_cc.find("D24S8ProbeStatus::kApiError") !=
              std::string::npos);
  W7_4A_CHECK(probe_cc.find("D24S8ProbeStatus::kPrecisionMismatch") !=
              std::string::npos);
  const size_t xfer_pos = rtc_cc.find("VK_FORMAT_FEATURE_TRANSFER_SRC_BIT");
  const size_t probe_call = rtc_cc.find("RunD24S8PrecisionProbe(");
  W7_4A_CHECK(xfer_pos != std::string::npos &&
              probe_call != std::string::npos && xfer_pos < probe_call);
  W7_4A_CHECK(rtc_cc.find("is_precision_mismatch()") != std::string::npos);

  // P2-2: Processor::EnableDynamicCode() invalidates compiled functions on the
  // dynamic_code_enabled_: false -> true transition regardless of
  // vscr_sat_observable_.
  const std::string proc_cc =
      ReadSourceText(xenia_src / "cpu" / "processor.cc");
  const size_t edc_pos = proc_cc.find("void Processor::EnableDynamicCode()");
  W7_4A_CHECK(edc_pos != std::string::npos);
  const size_t edc_open = proc_cc.find('{', edc_pos);
  int depth = 0;
  std::string edc_body;
  for (size_t i = edc_open; i < proc_cc.size(); ++i) {
    if (proc_cc[i] == '{') ++depth;
    else if (proc_cc[i] == '}') {
      if (--depth == 0) {
        edc_body = proc_cc.substr(edc_open, i - edc_open + 1);
        break;
      }
    }
  }
  W7_4A_CHECK(edc_body.find("dynamic_code_enabled_.exchange(true") !=
              std::string::npos);
  W7_4A_CHECK(edc_body.find("InvalidateCompiledFunctionsForVscr()") !=
              std::string::npos);

  // Runtime check of D24S8PrecisionProbeResult status distinctions (P2-1b).
  namespace vk = xe::gpu::vulkan;
  vk::D24S8PrecisionProbeResult api_err{};
  api_err.status = vk::D24S8ProbeStatus::kApiError;
  api_err.error_stage = "vkWaitForFences";
  W7_4A_CHECK(!api_err.passed() && api_err.is_api_error() &&
              !api_err.is_precision_mismatch());

  vk::D24S8PrecisionProbeResult mismatch_res{};
  mismatch_res.status = vk::D24S8ProbeStatus::kPrecisionMismatch;
  mismatch_res.first_mismatch_index = 2u;
  mismatch_res.expected_word = vk::kD24S8ProbeValues[2];
  mismatch_res.actual_word = 0x000100u;
  W7_4A_CHECK(!mismatch_res.passed() && !mismatch_res.is_api_error() &&
              mismatch_res.is_precision_mismatch());

  vk::D24S8PrecisionProbeResult ok_res{};
  ok_res.status = vk::D24S8ProbeStatus::kPassed;
  W7_4A_CHECK(ok_res.passed() && !ok_res.is_api_error() &&
              !ok_res.is_precision_mismatch());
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

  TestFp16PostprocessVariantSelection();
  TestFp16PostprocessShaderAndPresenterContracts(xenia_src);
  TestD24S8ProbeUnambiguousMathAndRejection(xenia_src);
  TestMaliPanvkTelemetryDescriptorBufferAndUploadRingRetirement(xenia_src);
  TestHardeningH1D24S8AndDynamicCodeContracts(xenia_src);

  std::printf("wave7_onda4a_gpu_mobile_test: PASS\n");
  return 0;
}
