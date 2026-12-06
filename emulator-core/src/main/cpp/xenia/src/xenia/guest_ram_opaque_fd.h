/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GUEST_RAM_OPAQUE_FD_H_
#define XENIA_GUEST_RAM_OPAQUE_FD_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace xe {

// Clean-room opt-in PoC for guest physical RAM backed by an exported Vulkan
// VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT allocation (Khronos
// VK_KHR_external_memory_fd + Linux mmap/mprotect).

// Matches Khronos VkExternalMemoryFeatureFlagBits values so pure-logic policy
// tests run on host without Vulkan headers.
inline constexpr uint32_t kOpaqueFdExtFeatureDedicatedOnlyBit = 0x00000001u;
inline constexpr uint32_t kOpaqueFdExtFeatureExportableBit = 0x00000002u;
inline constexpr uint32_t kOpaqueFdExtFeatureImportableBit = 0x00000004u;

enum class OpaqueFdRejectReason : uint8_t {
  kOk = 0,
  kInvalidSize,
  kLoaderUnavailable,
  kVulkanVersionTooOld,
  kNoExtension,
  kNotExportableOrImportable,
  kNoCoherentCachedType,
  kDeviceCreationFailed,
  kExportFailed,
  kDupFailed,
  kMmapFailed,
  kMprotectIgnored,
  kCrossAliasCoherencyFailed,
  kPostTeardownMmapFailed,
  kDriverBlocked,
};

inline constexpr const char* OpaqueFdRejectReasonToString(
    OpaqueFdRejectReason reason) {
  switch (reason) {
    case OpaqueFdRejectReason::kOk:
      return "ok";
    case OpaqueFdRejectReason::kInvalidSize:
      return "invalid_size";
    case OpaqueFdRejectReason::kLoaderUnavailable:
      return "loader_unavailable";
    case OpaqueFdRejectReason::kVulkanVersionTooOld:
      return "vulkan_version_too_old";
    case OpaqueFdRejectReason::kNoExtension:
      return "no_extension";
    case OpaqueFdRejectReason::kNotExportableOrImportable:
      return "not_exportable_or_importable";
    case OpaqueFdRejectReason::kNoCoherentCachedType:
      return "no_coherent_cached_type";
    case OpaqueFdRejectReason::kDeviceCreationFailed:
      return "device_creation_failed";
    case OpaqueFdRejectReason::kExportFailed:
      return "export_failed";
    case OpaqueFdRejectReason::kDupFailed:
      return "dup_failed";
    case OpaqueFdRejectReason::kMmapFailed:
      return "mmap_failed";
    case OpaqueFdRejectReason::kMprotectIgnored:
      return "mprotect_ignored";
    case OpaqueFdRejectReason::kCrossAliasCoherencyFailed:
      return "cross_alias_coherency_failed";
    case OpaqueFdRejectReason::kPostTeardownMmapFailed:
      return "post_teardown_mmap_failed";
    case OpaqueFdRejectReason::kDriverBlocked:
      return "driver_blocked";
  }
  return "unknown";
}

struct OpaqueFdExternalFeatureDecision {
  bool supported = false;
  bool dedicated_allocation = false;
  uint64_t alloc_size = 0;
  OpaqueFdRejectReason reject_reason = OpaqueFdRejectReason::kOk;
};

// Evaluates VkExternalBufferProperties::externalMemoryFeatures together with
// VkMemoryRequirements::size / exported allocation size and optional dedicated
// allocation hints (Adreno stock / Mali / PanVK multi-driver preflight).
inline constexpr OpaqueFdExternalFeatureDecision
EvaluateOpaqueFdExternalFeatures(uint32_t external_memory_features,
                                 uint64_t mem_req_size,
                                 uint64_t exported_size,
                                 bool prefers_dedicated = false,
                                 bool requires_dedicated = false) {
  OpaqueFdExternalFeatureDecision out{};
  constexpr uint32_t kRequired =
      kOpaqueFdExtFeatureExportableBit | kOpaqueFdExtFeatureImportableBit;
  if ((external_memory_features & kRequired) != kRequired) {
    out.supported = false;
    out.reject_reason = OpaqueFdRejectReason::kNotExportableOrImportable;
    return out;
  }
  out.supported = true;
  out.dedicated_allocation =
      ((external_memory_features & kOpaqueFdExtFeatureDedicatedOnlyBit) !=
       0u) ||
      prefers_dedicated || requires_dedicated;
  out.alloc_size =
      exported_size > mem_req_size ? exported_size : mem_req_size;
  out.reject_reason = OpaqueFdRejectReason::kOk;
  return out;
}

// Under DEDICATED_ONLY external memory (e.g. Qualcomm stock / Mali), the
// exported buffer was created with VK_SHARING_MODE_EXCLUSIVE, so the imported
// buffer MUST also use VK_SHARING_MODE_EXCLUSIVE to satisfy
// VUID-vkBindBufferMemory-memory-01035 even when a dedicated transfer queue
// family exists (P2-6).
inline constexpr bool ShouldUseOpaqueFdConcurrentSharing(
    bool has_dedicated_transfer_family, bool dedicated_only) noexcept {
  return has_dedicated_transfer_family && !dedicated_only;
}

struct OpaqueFdPreflightResult {
  OpaqueFdRejectReason reject_reason = OpaqueFdRejectReason::kOk;
  uint32_t driver_id = 0;
  std::string driver_name;
  std::string driver_info;
  std::string device_name;
  uint32_t external_memory_features = 0;
  bool dedicated_allocation = false;
  uint32_t selected_memory_type = UINT32_MAX;
  size_t exported_size = 0;

  bool ok() const { return reject_reason == OpaqueFdRejectReason::kOk; }
};

// Minimum slack required beyond the 512 MiB physical RAM window so the
// 0xE0000000 view (file offset 0x1000 on 4 KB kernels, or 0x0 with 0x1000
// host_address_offset on 16 KB kernels) stays strictly in-bounds without
// EINVAL/SIGBUS.
inline constexpr size_t kOpaqueFdMinSlackBytes = 0x1000u;

inline constexpr size_t ComputeOpaqueFdPhysicalAllocationSize(
    size_t physical_ram_bytes, size_t allocation_granularity) {
  const size_t slack =
      allocation_granularity > kOpaqueFdMinSlackBytes
          ? allocation_granularity
          : kOpaqueFdMinSlackBytes;
  if (physical_ram_bytes > std::numeric_limits<size_t>::max() - slack) {
    return std::numeric_limits<size_t>::max();
  }
  return physical_ram_bytes + slack;
}

// Kill-Switch #1: OPAQUE_FD guest physical RAM MUST be CPU-cached AND
// host-coherent (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED). Falling back to
// write-combined/uncached memory destroys guest CPU performance, and
// non-coherent cached memory breaks CPU/GPU coherence without explicit
// flush/invalidate on every access. Prefers DEVICE_LOCAL when available.
inline constexpr uint32_t SelectOpaqueFdMemoryType(uint32_t supported_bits,
                                                   uint32_t device_local,
                                                   uint32_t host_visible,
                                                   uint32_t host_coherent,
                                                   uint32_t host_cached) {
  const uint32_t eligible =
      supported_bits & host_visible & host_coherent & host_cached;
  if (!eligible) {
    return UINT32_MAX;
  }
  const uint32_t preferred = eligible & device_local;
  const uint32_t mask = preferred ? preferred : eligible;
  for (uint32_t bit = 0; bit < 32u; ++bit) {
    if ((mask & (uint32_t{1} << bit)) != 0u) {
      return bit;
    }
  }
  return UINT32_MAX;
}

// Strictly parses Android debug.xendroid.* binary boot properties ('0' | '1').
inline bool ParseOpaqueFdBootBoolProp(const char* value, bool& out_enabled) {
  if (!value || value[1] != '\0') {
    return false;
  }
  if (value[0] == '0') {
    out_enabled = false;
    return true;
  }
  if (value[0] == '1') {
    out_enabled = true;
    return true;
  }
  return false;
}

// Parses a single Linux /proc/self/maps line:
//   "<hex_start>-<hex_end> <r|-><w|-><x|-><s|p> ..."
inline bool ParseProcMapsLine(const char* maps_line, uintptr_t& start_out,
                              uintptr_t& end_out, char perms_out[5]) {
  if (!maps_line || maps_line[0] == '\0') {
    return false;
  }
  const char* p = maps_line;
  while (*p == ' ' || *p == '\t') {
    ++p;
  }
  auto parse_hex = [&p](uintptr_t& value_out) -> bool {
    uintptr_t val = 0;
    size_t digits = 0;
    while (*p != '\0') {
      uint32_t d = 0;
      if (*p >= '0' && *p <= '9') {
        d = static_cast<uint32_t>(*p - '0');
      } else if (*p >= 'a' && *p <= 'f') {
        d = static_cast<uint32_t>(*p - 'a' + 10);
      } else if (*p >= 'A' && *p <= 'F') {
        d = static_cast<uint32_t>(*p - 'A' + 10);
      } else {
        break;
      }
      val = (val << 4) | static_cast<uintptr_t>(d);
      ++digits;
      ++p;
    }
    if (digits == 0) {
      return false;
    }
    value_out = val;
    return true;
  };

  uintptr_t start = 0;
  uintptr_t end = 0;
  if (!parse_hex(start) || *p != '-') {
    return false;
  }
  ++p;
  if (!parse_hex(end) || end <= start) {
    return false;
  }
  if (*p != ' ' && *p != '\t') {
    return false;
  }
  while (*p == ' ' || *p == '\t') {
    ++p;
  }
  for (int i = 0; i < 4; ++i) {
    if (p[i] == '\0' || p[i] == ' ' || p[i] == '\t' || p[i] == '\n' ||
        p[i] == '\r') {
      return false;
    }
    perms_out[i] = p[i];
  }
  perms_out[4] = '\0';
  if (p[4] != '\0' && p[4] != ' ' && p[4] != '\t' && p[4] != '\n' &&
      p[4] != '\r') {
    return false;
  }
  start_out = start;
  end_out = end;
  return true;
}

// Kill-Switch #2 verifier: confirms that a /proc/self/maps VMA transitioned to
// exact read-only shared permissions ("r--s") after mprotect(PROT_READ).
inline bool VerifyProcMapsReadOnlyTransition(const char* maps_line) {
  uintptr_t start = 0;
  uintptr_t end = 0;
  char perms[5] = {};
  if (!ParseProcMapsLine(maps_line, start, end, perms)) {
    return false;
  }
  return perms[0] == 'r' && perms[1] == '-' && perms[2] == '-' &&
         perms[3] == 's';
}

// Companion verifier confirming a sibling alias (or restored VMA) holds
// read-write shared permissions ("rw-s").
inline bool VerifyProcMapsReadWriteShared(const char* maps_line) {
  uintptr_t start = 0;
  uintptr_t end = 0;
  char perms[5] = {};
  if (!ParseProcMapsLine(maps_line, start, end, perms)) {
    return false;
  }
  return perms[0] == 'r' && perms[1] == 'w' && perms[2] == '-' &&
         perms[3] == 's';
}

// Locates the /proc/self/maps line covering |address| within a full maps text
// buffer.
inline bool FindProcMapsLineForAddress(const std::string& maps_text,
                                       uintptr_t address,
                                       std::string& line_out) {
  size_t pos = 0;
  while (pos < maps_text.size()) {
    size_t nl = maps_text.find('\n', pos);
    const size_t len =
        (nl == std::string::npos) ? (maps_text.size() - pos) : (nl - pos);
    std::string line = maps_text.substr(pos, len);
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    uintptr_t start = 0;
    uintptr_t end = 0;
    char perms[5] = {};
    if (ParseProcMapsLine(line.c_str(), start, end, perms) &&
        address >= start && address < end) {
      line_out = std::move(line);
      return true;
    }
    if (nl == std::string::npos) {
      break;
    }
    pos = nl + 1;
  }
  return false;
}

// Evaluates whether the opt-in OPAQUE_FD PoC is enabled (cvar + Android boot
// property debug.xendroid.guest_ram_opaque_fd).
bool IsGuestRamOpaqueFdEnabled();

// Manages a single Vulkan-exported OPAQUE_FD backing the 512 MiB Xbox 360
// physical RAM window (+ alignment slack). Runs a 1-page preflight probe
// enforcing Kill-Switches #1 (HOST_CACHED|HOST_COHERENT), #2 (mprotect
// PROT_READ -> /proc/self/maps r--s), and #3 (dup(fd) under SELinux) before
// committing the full allocation.
class GuestRamOpaqueFd {
 public:
  static constexpr size_t kUuidSize = 16;

  GuestRamOpaqueFd() = default;
  ~GuestRamOpaqueFd();

  GuestRamOpaqueFd(const GuestRamOpaqueFd&) = delete;
  GuestRamOpaqueFd& operator=(const GuestRamOpaqueFd&) = delete;

  bool TryAllocateAndProbe(const std::string& vulkan_lib_path,
                           size_t alloc_size);
  void Shutdown();

  bool is_valid() const { return fd_ >= 0; }
  int fd() const { return fd_; }
  size_t alloc_size() const { return alloc_size_; }
  uint32_t external_memory_features() const {
    return last_preflight_result_.external_memory_features;
  }
  bool requires_dedicated_allocation() const {
    return last_preflight_result_.dedicated_allocation;
  }
  const OpaqueFdPreflightResult& preflight_result() const {
    return last_preflight_result_;
  }
  const std::array<uint8_t, kUuidSize>& device_uuid() const {
    return device_uuid_;
  }
  const std::array<uint8_t, kUuidSize>& driver_uuid() const {
    return driver_uuid_;
  }

 private:
  int fd_ = -1;
  size_t alloc_size_ = 0;
  std::array<uint8_t, kUuidSize> device_uuid_{};
  std::array<uint8_t, kUuidSize> driver_uuid_{};
  OpaqueFdPreflightResult last_preflight_result_{};
};

}  // namespace xe

#endif  // XENIA_GUEST_RAM_OPAQUE_FD_H_
