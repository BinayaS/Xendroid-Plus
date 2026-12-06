/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_DRIVER_QUIRKS_H_
#define XENIA_GPU_VULKAN_VULKAN_DRIVER_QUIRKS_H_

#include <cstdint>
#include <cstring>
#include <string>

namespace xe {
namespace gpu {
namespace vulkan {

// Numerical VkDriverId / PCI vendor constants kept header-only so both the
// Vulkan backend and dependency-free C++20 host tests share one source of
// truth (#81).
inline constexpr uint32_t kVkDriverIdMesaRadv = 3;
inline constexpr uint32_t kVkDriverIdQualcommProprietary = 8;
inline constexpr uint32_t kVkDriverIdArmProprietary = 9;
inline constexpr uint32_t kVkDriverIdMesaTurnip = 18;
inline constexpr uint32_t kVkDriverIdMesaPanvk = 20;
inline constexpr uint32_t kVkDriverIdSamsungProprietary = 21;

inline constexpr uint32_t kVendorIdArm = 0x13B5;
inline constexpr uint32_t kVendorIdSamsung = 0x144D;
inline constexpr uint32_t kVendorIdQualcomm = 0x5143;

inline constexpr char AsciiToLower(char c) {
  return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
}

inline bool ContainsCaseInsensitive(const char* haystack, const char* needle) {
  if (!haystack || !needle || needle[0] == '\0') {
    return false;
  }
  const size_t needle_len = std::strlen(needle);
  for (const char* p = haystack; *p != '\0'; ++p) {
    size_t i = 0;
    while (i < needle_len && p[i] != '\0' &&
           AsciiToLower(p[i]) == AsciiToLower(needle[i])) {
      ++i;
    }
    if (i == needle_len) {
      return true;
    }
  }
  return false;
}

// Parses Arm Mali proprietary driver version strings ("r34p0-01eac0",
// "r40p0", "r54p1-00rel0") into (major, minor). Returns false and zeroes
// outputs if no r<M>p<N> token is present.
inline bool ParseArmMaliDriverVersion(const char* version_source,
                                      uint32_t& major_out,
                                      uint32_t& minor_out) {
  major_out = 0u;
  minor_out = 0u;
  if (!version_source) {
    return false;
  }
  for (const char* p = version_source; *p != '\0'; ++p) {
    if (*p != 'r' || p[1] < '0' || p[1] > '9') {
      continue;
    }
    const char* q = p + 1;
    uint32_t major = 0u;
    while (*q >= '0' && *q <= '9') {
      if (major < 100000u) {
        major = major * 10u + uint32_t(*q - '0');
      }
      ++q;
    }
    if (*q != 'p' || q[1] < '0' || q[1] > '9') {
      continue;
    }
    ++q;
    uint32_t minor = 0u;
    while (*q >= '0' && *q <= '9') {
      if (minor < 100000u) {
        minor = minor * 10u + uint32_t(*q - '0');
      }
      ++q;
    }
    major_out = major;
    minor_out = minor;
    return true;
  }
  return false;
}

struct DriverClassification {
  bool is_panvk = false;
  bool is_malisx2 = false;
  bool is_arm_proprietary = false;
  bool is_armsx2_turnip = false;
  bool is_qualcomm_proprietary = false;
  uint32_t mali_driver_major = 0u;
  uint32_t mali_driver_minor = 0u;
};

// Pure driver identity classification distinguishing Mesa PanVK / malisx2
// (even when a kbase wrapper reports driverID == 0), Arm Mali proprietary
// blobs, armsx2-turnip custom builds, and Qualcomm proprietary blobs.
inline DriverClassification ClassifyVulkanDriver(
    uint32_t vendor_id, uint32_t driver_id, const char* driver_name,
    const char* driver_info, const char* mali_driver_override = nullptr) {
  DriverClassification out;
  out.is_panvk = driver_id == kVkDriverIdMesaPanvk ||
                 ContainsCaseInsensitive(driver_name, "panvk") ||
                 ContainsCaseInsensitive(driver_info, "malisx2") ||
                 ContainsCaseInsensitive(driver_name, "malisx2");
  out.is_malisx2 =
      out.is_panvk && (ContainsCaseInsensitive(driver_info, "malisx2") ||
                       ContainsCaseInsensitive(driver_name, "malisx2") ||
                       ContainsCaseInsensitive(driver_info, "kbase"));
  out.is_arm_proprietary =
      !out.is_panvk && (driver_id == kVkDriverIdArmProprietary ||
                        (driver_id == 0u && vendor_id == kVendorIdArm));
  out.is_armsx2_turnip =
      driver_id == kVkDriverIdMesaTurnip &&
      (ContainsCaseInsensitive(driver_info, "armsx2") ||
       ContainsCaseInsensitive(driver_name, "armsx2"));
  out.is_qualcomm_proprietary =
      driver_id == kVkDriverIdQualcommProprietary ||
      (driver_id == 0u && vendor_id == kVendorIdQualcomm);

  if (mali_driver_override && mali_driver_override[0] != '\0') {
    ParseArmMaliDriverVersion(mali_driver_override, out.mali_driver_major,
                              out.mali_driver_minor);
    out.is_arm_proprietary = true;
    out.is_panvk = false;
    out.is_malisx2 = false;
  } else if (out.is_arm_proprietary) {
    ParseArmMaliDriverVersion(driver_info, out.mali_driver_major,
                              out.mali_driver_minor);
  }
  return out;
}

struct MaliDriverQuirks {
  bool cap_spirv_13 = false;
  bool rewrite_scalar_select = false;
  bool allow_dynamic_rendering = true;
  bool allow_extended_dynamic_state = true;
  bool normalize_mixed_load_ops = false;
  bool allow_push_descriptor = true;
  bool enforce_host_coherent_readback = false;
};

// Centralized Arm Mali proprietary errata matrix (r34p0 / r40p0 / r47p0 /
// r54p1) vs open-source Mesa PanVK / malisx2 (which disables all proprietary
// Mali shader/render-pass workarounds and permits VK_KHR_push_descriptor,
// while still enforcing HOST_COHERENT readback/UMA memory because PanVK runs
// on the same ARM64 Mali cache-maintenance path, #168).
inline MaliDriverQuirks ComputeMaliQuirks(bool is_arm_proprietary,
                                          bool is_panvk, uint32_t major,
                                          uint32_t minor,
                                          bool is_job_manager) {
  MaliDriverQuirks q;
  if (is_panvk) {
    q.enforce_host_coherent_readback = true;
    return q;
  }
  if (!is_arm_proprietary) {
    return q;
  }
  const uint32_t rp = major * 100u + minor;
  const bool unknown_version = (major == 0u);
  q.cap_spirv_13 = unknown_version || major < 47u;
  q.rewrite_scalar_select = unknown_version || major < 47u;
  q.allow_dynamic_rendering = !unknown_version && major >= 52u;
  q.allow_extended_dynamic_state =
      !unknown_version && rp >= 4401u && major != 44u &&
      !(is_job_manager && major >= 46u && major <= 50u);
  q.normalize_mixed_load_ops = unknown_version || rp < 3801u;
  q.allow_push_descriptor = false;
  q.enforce_host_coherent_readback = true;
  return q;
}

// PanVK's VK_EXT_external_memory_host guest RAM import hangs at frame 0
// (f:0000000) on Mali-G77/v7 (e.g. FristOneRR v3.7.0, #168). Disable
// external-memory host zero-copy on PanVK by default unless explicitly opted
// in via debug.xendroid.zero_copy_upload=1.
inline bool ShouldAllowExternalMemoryHostZeroCopy(
    bool is_panvk, bool explicit_override = false) {
  return !is_panvk || explicit_override;
}

// Strict '0'|'1' parser for Android debug.xendroid.* boolean properties.
inline bool ParseStrictBinaryBoolProp(const char* value, bool& parsed_out) {
  if (!value) {
    return false;
  }
  if (value[0] == '0' && value[1] == '\0') {
    parsed_out = false;
    return true;
  }
  if (value[0] == '1' && value[1] == '\0') {
    parsed_out = true;
    return true;
  }
  return false;
}

// Whitelist for opt-in armsx2-turnip TU_AUTOTUNE_ALGO diagnostic override.
inline bool IsValidTurnipAutotuneAlgo(const char* value) {
  if (!value || value[0] == '\0') {
    return false;
  }
  return std::strcmp(value, "gmem") == 0 ||
         std::strcmp(value, "sysmem") == 0 ||
         std::strcmp(value, "auto") == 0;
}

// Appends a comma-separated feature token to FD_DEV_FEATURES while preserving
// existing flags (such as enable_tp_ubwc_flag_hint=1) and avoiding duplicates.
inline std::string AppendFdDevFeature(const std::string& current,
                                      const char* feature) {
  if (!feature || feature[0] == '\0') {
    return current;
  }
  if (current.empty() || current == "none") {
    return std::string(feature);
  }
  if (current.find(feature) != std::string::npos) {
    return current;
  }
  return current + "," + feature;
}

// Samsung proprietary Xclipse driver detection. Open-source Mesa RADV running on
// Xclipse keeps Samsung's vendorID (0x144D) but reports VK_DRIVER_ID_MESA_RADV
// and supports standard BCn paths natively, so it must never be forced through
// the Samsung proprietary BCn->ASTC/EAC transcode (#81).
inline bool IsSamsungXclipseProprietary(uint32_t driver_id, uint32_t vendor_id,
                                        const char* device_name) {
  if (driver_id == kVkDriverIdSamsungProprietary) {
    return true;
  }
  if (driver_id != 0) {
    return false;
  }
  return vendor_id == kVendorIdSamsung ||
         (device_name != nullptr && std::strstr(device_name, "Xclipse") != nullptr);
}

// Non-Turnip mobile tiler drivers (proprietary Mali/Xclipse and PanVK) that
// benefit from keeping 4x MSAA render targets on 2x2 1x AFBC surfaces. Excludes
// Turnip and Mesa RADV (#81).
inline bool IsNonTurnipMobileTiler(uint32_t driver_id, uint32_t vendor_id) {
  if (driver_id == kVkDriverIdMesaTurnip || driver_id == kVkDriverIdMesaRadv) {
    return false;
  }
  return driver_id == kVkDriverIdArmProprietary ||
         driver_id == kVkDriverIdMesaPanvk || vendor_id == kVendorIdArm ||
         driver_id == kVkDriverIdSamsungProprietary ||
         (driver_id == 0 && vendor_id == kVendorIdSamsung);
}

// Selects a Vulkan memory type for CPU-written descriptor buffers when
// HOST_CACHED | HOST_COHERENT memory is preferred (active caller:
// VulkanCommandProcessor::InitializeDescriptorBuffers). Upload/UBO rings no
// longer use this path after Wave 7 Onda 3 ABBA refuted
// vulkan_upload_rings_host_cached (-5.14% FPS on Adreno 825 Turnip; Fence #18).
//
// SAFETY RULE: Strictly requires ALL THREE of
// HOST_VISIBLE | HOST_COHERENT | HOST_CACHED. Never selects non-coherent
// HOST_CACHED memory (which would cause stale GPU reads without explicit
// per-request flushes or Mali DC CIVAC corruption). Prefers the DEVICE_LOCAL
// subset first, then coherent cached system memory, or returns UINT32_MAX to
// trigger the standard fallback path.
inline uint32_t SelectHostCachedCoherentUploadType(uint32_t supported_types,
                                                   uint32_t device_local,
                                                   uint32_t host_visible,
                                                   uint32_t host_coherent,
                                                   uint32_t host_cached) {
  const uint32_t cached_coherent =
      supported_types & host_visible & host_coherent & host_cached;
  if (!cached_coherent) {
    return UINT32_MAX;
  }
  const uint32_t preferred = (cached_coherent & device_local)
                                 ? (cached_coherent & device_local)
                                 : cached_coherent;
  for (uint32_t index = 0; index < 32u; ++index) {
    if (preferred & (uint32_t(1u) << index)) {
      return index;
    }
  }
  return UINT32_MAX;
}

inline constexpr bool IsAsciiAlnum(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9');
}

inline bool ContainsTokenCaseInsensitive(const char* haystack,
                                         const char* token) {
  if (!haystack || !token || token[0] == '\0') {
    return false;
  }
  const size_t token_len = std::strlen(token);
  for (const char* p = haystack; *p != '\0'; ++p) {
    if (p != haystack && IsAsciiAlnum(p[-1])) {
      continue;
    }
    size_t i = 0;
    while (i < token_len && p[i] != '\0' &&
           AsciiToLower(p[i]) == AsciiToLower(token[i])) {
      ++i;
    }
    if (i == token_len && !IsAsciiAlnum(p[i])) {
      return true;
    }
  }
  return false;
}

inline bool ContainsArchVersionAtLeast(const char* text, uint32_t min_version) {
  if (!text) {
    return false;
  }
  for (const char* p = text; *p != '\0'; ++p) {
    if (p != text && IsAsciiAlnum(p[-1])) {
      continue;
    }
    if (AsciiToLower(*p) != 'v' || p[1] < '0' || p[1] > '9') {
      continue;
    }
    const char* q = p + 1;
    uint32_t version = 0u;
    while (*q >= '0' && *q <= '9') {
      if (version < 1000u) {
        version = version * 10u + uint32_t(*q - '0');
      }
      ++q;
    }
    if (!IsAsciiAlnum(*q) && version >= min_version && version <= 99u) {
      return true;
    }
  }
  return false;
}

enum class VulkanDriverFamily : uint8_t {
  kUnknown = 0,
  kQualcommKgsl = 1,
  kArmMali = 2,
  kMesaPanvk = 3,
  kSamsungXclipse = 4,
};

inline VulkanDriverFamily ClassifyGpuTelemetryFamily(uint32_t vendor_id,
                                                     uint32_t driver_id,
                                                     bool is_panvk) {
  if (is_panvk || driver_id == kVkDriverIdMesaPanvk) {
    return VulkanDriverFamily::kMesaPanvk;
  }
  if (driver_id == kVkDriverIdMesaTurnip ||
      driver_id == kVkDriverIdQualcommProprietary ||
      vendor_id == kVendorIdQualcomm) {
    return VulkanDriverFamily::kQualcommKgsl;
  }
  if (driver_id == kVkDriverIdArmProprietary || vendor_id == kVendorIdArm) {
    return VulkanDriverFamily::kArmMali;
  }
  if (driver_id == kVkDriverIdSamsungProprietary ||
      vendor_id == kVendorIdSamsung) {
    return VulkanDriverFamily::kSamsungXclipse;
  }
  return VulkanDriverFamily::kUnknown;
}

struct GpuBusySysfsCandidateList {
  static constexpr size_t kMaxCandidates = 4;
  const char* paths[kMaxCandidates] = {};
  size_t count = 0;
  bool allow_directory_scan = false;
};

// Returns SELinux-safe GPU busy sysfs candidates in priority order.
// Always prioritizes Android GKI's /sys/kernel/gpu/gpu_busy first. On Android
// untrusted_app (API 30+), forbids opendir() directory scans over
// /sys/devices/platform* or /sys/class/devfreq (which trigger avc: denied spam)
// and NEVER opens /dev/mali0 ioctls.
inline GpuBusySysfsCandidateList SelectGpuBusySysfsCandidates(
    VulkanDriverFamily family, bool android_untrusted_app) {
  GpuBusySysfsCandidateList list;
  list.allow_directory_scan = !android_untrusted_app;
  auto push = [&list](const char* path) {
    if (list.count < GpuBusySysfsCandidateList::kMaxCandidates) {
      list.paths[list.count++] = path;
    }
  };
  push("/sys/kernel/gpu/gpu_busy");
  switch (family) {
    case VulkanDriverFamily::kQualcommKgsl:
      push("/sys/class/kgsl/kgsl-3d0/gpubusy");
      push("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage");
      break;
    case VulkanDriverFamily::kArmMali:
    case VulkanDriverFamily::kMesaPanvk:
      push("/sys/class/misc/mali0/device/utilization");
      break;
    case VulkanDriverFamily::kSamsungXclipse:
    case VulkanDriverFamily::kUnknown:
      break;
  }
  return list;
}

// Identifies Mali Valhall v9+ / 5th-Gen GPUs running Mesa PanVK (CSF/v9+),
// explicitly rejecting Bifrost / pre-v9 GPUs (v6/v7: G31..G78) and failing
// closed on unknown hardware strings.
inline bool IsPanvkV9OrNewer(const char* device_name, const char* driver_info) {
  static constexpr const char* kPreV9Tokens[] = {
      "bifrost", "g31", "g51", "g52", "g57", "g68",
      "g71",     "g72", "g76", "g77", "g78", "v6",  "v7",
  };
  for (const char* tok : kPreV9Tokens) {
    if (ContainsTokenCaseInsensitive(device_name, tok) ||
        ContainsTokenCaseInsensitive(driver_info, tok)) {
      return false;
    }
  }
  static constexpr const char* kV9PlusTokens[] = {
      "immortalis", "csf",  "g310", "g510", "g610", "g615", "g620",
      "g625",       "g710", "g715", "g720", "g725", "g925",
  };
  for (const char* tok : kV9PlusTokens) {
    if (ContainsTokenCaseInsensitive(device_name, tok) ||
        ContainsTokenCaseInsensitive(driver_info, tok)) {
      return true;
    }
  }
  return ContainsArchVersionAtLeast(device_name, 9u) ||
         ContainsArchVersionAtLeast(driver_info, 9u);
}

// Restricts VK_EXT_descriptor_buffer to Mesa PanVK v9+ (Valhall/5th-Gen).
// Explicitly blocks Mesa Turnip (Refuted Fence #17: Wave 7 Onda 3 ABBA showed
// -1.04% FPS, +77.6% cp_exec, +575% replay from per-draw vkGetDescriptorEXT),
// proprietary Qualcomm/Arm/Samsung blobs, RADV, and Bifrost PanVK.
inline bool IsDriverEligibleForDescriptorBufferDeviceCreation(
    uint32_t driver_id, bool is_panvk, bool is_panvk_v9_or_newer) {
  if (driver_id == kVkDriverIdMesaTurnip) {
    return false;
  }
  return is_panvk && is_panvk_v9_or_newer;
}

inline constexpr uint32_t kDescriptorBufferMinBindings = 2u;
inline constexpr uint32_t kDescriptorBufferMinResourceBindings = 2u;
inline constexpr uint32_t kDescriptorBufferMinSamplerBindings = 1u;
inline constexpr uint64_t kDescriptorBufferMinResourceRange =
    4ull * 1024ull * 1024ull;
inline constexpr uint64_t kDescriptorBufferMinSamplerRange = 64ull * 1024ull;

struct DescriptorBufferPolicyInput {
  bool cvar_enabled = false;
  uint32_t driver_id = 0;
  bool is_panvk = false;
  bool is_panvk_v9_or_newer = false;
  bool ext_enabled = false;
  bool feature_descriptor_buffer = false;
  bool feature_buffer_device_address = false;
  bool pfns_loaded = false;
  uint32_t max_descriptor_buffer_bindings = 0;
  uint32_t max_resource_descriptor_buffer_bindings = 0;
  uint32_t max_sampler_descriptor_buffer_bindings = 0;
  uint64_t max_resource_descriptor_buffer_range = 0;
  uint64_t max_sampler_descriptor_buffer_range = 0;
  uint64_t descriptor_buffer_offset_alignment = 0;
  size_t uniform_buffer_descriptor_size = 0;
  size_t storage_buffer_descriptor_size = 0;
  size_t sampled_image_descriptor_size = 0;
  size_t sampler_descriptor_size = 0;
  bool edram_fragment_shader_interlock = false;
  bool use_shader_objects = false;
  bool has_shared_memory_bda = false;
  bool has_shared_memory_host_buffer = false;
};

struct DescriptorBufferPolicyResult {
  bool enabled = false;
  const char* reason = "disabled";
};

// Pure capability & allowlist gate for opt-in VK_EXT_descriptor_buffer.
// Allows ONLY Mesa PanVK v9+ (Valhall/5th-Gen); explicitly rejects Mesa Turnip
// (Refuted Fence #17), Qualcomm/Arm/Samsung proprietary blobs, RADV, and
// Bifrost PanVK.
inline DescriptorBufferPolicyResult EvaluateDescriptorBufferPolicy(
    const DescriptorBufferPolicyInput& in) {
  if (!in.cvar_enabled) {
    return {false, "cvar_disabled"};
  }
  if (!IsDriverEligibleForDescriptorBufferDeviceCreation(
          in.driver_id, in.is_panvk, in.is_panvk_v9_or_newer)) {
    return {false, "driver_not_allowed"};
  }
  if (!in.ext_enabled || !in.feature_descriptor_buffer) {
    return {false, "extension_or_feature_missing"};
  }
  if (!in.feature_buffer_device_address) {
    return {false, "bda_missing"};
  }
  if (!in.pfns_loaded) {
    return {false, "pfns_missing"};
  }
  if (in.descriptor_buffer_offset_alignment == 0u ||
      (in.descriptor_buffer_offset_alignment &
       (in.descriptor_buffer_offset_alignment - 1u)) != 0u) {
    return {false, "invalid_offset_alignment"};
  }
  if (!in.uniform_buffer_descriptor_size ||
      !in.storage_buffer_descriptor_size ||
      !in.sampled_image_descriptor_size || !in.sampler_descriptor_size) {
    return {false, "zero_descriptor_size"};
  }
  if (in.max_descriptor_buffer_bindings < kDescriptorBufferMinBindings ||
      in.max_resource_descriptor_buffer_bindings <
          kDescriptorBufferMinResourceBindings ||
      in.max_sampler_descriptor_buffer_bindings <
          kDescriptorBufferMinSamplerBindings ||
      in.max_resource_descriptor_buffer_range <
          kDescriptorBufferMinResourceRange ||
      in.max_sampler_descriptor_buffer_range <
          kDescriptorBufferMinSamplerRange) {
    return {false, "limits_too_small"};
  }
  if (in.edram_fragment_shader_interlock) {
    return {false, "fsi_active"};
  }
  if (in.use_shader_objects) {
    return {false, "shader_objects_active"};
  }
  if (!in.has_shared_memory_bda) {
    return {false, "shared_memory_bda_missing"};
  }
  if (in.has_shared_memory_host_buffer) {
    return {false, "shared_memory_host_buffer_active"};
  }
  return {true, "enabled"};
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_DRIVER_QUIRKS_H_
