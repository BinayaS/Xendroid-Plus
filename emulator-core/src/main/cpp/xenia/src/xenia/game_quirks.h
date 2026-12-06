// SPDX-License-Identifier: WTFPL
#ifndef XENIA_GAME_QUIRKS_H_
#define XENIA_GAME_QUIRKS_H_

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__ANDROID__)
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace xe {
namespace game_quirks {

// Applies per-title cvar overrides at the game-config priority (above the
// global config, below the title's own config file). Returns count applied.
size_t Apply(uint32_t title_id);

inline constexpr uint32_t kQualcommVulkanVendorId = 0x5143u;

// Parses an Adreno GPU model number (e.g. 618, 650, 730, 735, 740, 750, 825,
// 830) from a KGSL model string or Vulkan deviceName. Returns 0 for non-Adreno
// or unrecognized strings (e.g. Mali, Immortalis, Xclipse, NVIDIA).
inline int ParseAdrenoModelNumber(const char* text) {
  if (!text || !text[0]) {
    return 0;
  }
  const auto to_lower = [](char c) -> char {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  };
  const auto is_digit = [](char c) -> bool {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
  };
  const auto parse_digits = [&](const char* p) -> int {
    int value = 0;
    int count = 0;
    while (*p && is_digit(*p) && count < 4) {
      value = value * 10 + (*p - '0');
      ++p;
      ++count;
    }
    return (value >= 100 && value <= 9999) ? value : 0;
  };

  // Look for "adreno" case-insensitively (handles "Adreno735v1",
  // "Adreno (TM) 735", "Turnip Adreno (TM) 830", "Adreno(TM) 825", etc.).
  static constexpr char kNeedle[] = "adreno";
  for (const char* p = text; *p; ++p) {
    size_t j = 0;
    while (j < 6 && p[j] && to_lower(p[j]) == kNeedle[j]) {
      ++j;
    }
    if (j == 6) {
      const char* q = p + 6;
      // Skip separators and optional "(TM)" trademark marker.
      for (;;) {
        while (*q && (*q == ' ' || *q == '\t' || *q == '-' || *q == '_' ||
                      *q == '(' || *q == ')')) {
          ++q;
        }
        if (q[0] && q[1] && to_lower(q[0]) == 't' && to_lower(q[1]) == 'm' &&
            !std::isalnum(static_cast<unsigned char>(q[2]))) {
          q += 2;
          continue;
        }
        break;
      }
      // Handle Adreno X1-85 / X1-45 (Gen 7, >= 750 feature tier).
      if (q[0] && q[1] && to_lower(q[0]) == 'x' && q[1] == '1') {
        return 750;
      }
      if (is_digit(*q)) {
        const int model = parse_digits(q);
        if (model > 0) {
          return model;
        }
      }
      // Also allow e.g. "Adreno GPU 750" where a short word sits before digits.
      for (const char* r = q; *r; ++r) {
        if (is_digit(*r)) {
          const int model = parse_digits(r);
          if (model > 0) {
            return model;
          }
          break;
        }
      }
    }
  }

  // Freedreno/Mesa short form: "a650", "a735", "a750", "a825", "a830".
  const char* p = text;
  while (*p == ' ' || *p == '\t') {
    ++p;
  }
  if (to_lower(p[0]) == 'a' && is_digit(p[1]) && is_digit(p[2]) &&
      is_digit(p[3]) && !is_digit(p[4])) {
    const int model = parse_digits(p + 1);
    if (model >= 200 && model <= 999) {
      return model;
    }
  }

  return 0;
}

// Parses a string read directly from Qualcomm KGSL (sysfs gpu_model or
// KGSL_PROP_GPU_MODEL ioctl). Preserves legacy numeric-substring behavior for
// KGSL strings while preferring explicit Adreno token parsing.
inline int ParseKgslGpuModelString(const char* text) {
  if (!text || !text[0]) {
    return 0;
  }
  const int explicit_model = ParseAdrenoModelNumber(text);
  if (explicit_model > 0) {
    return explicit_model;
  }
  const char* digits = std::strpbrk(text, "0123456789");
  if (!digits) {
    return 0;
  }
  const int parsed = std::atoi(digits);
  return (parsed >= 100 && parsed <= 9999) ? parsed : 0;
}

// Decodes Qualcomm KGSL chip_id / Vulkan deviceID to an Adreno model number.
// Handles legacy 0x06xxxxxx / 0x07xxxxxx and modern 0x43xxxxxx (Gen 7) /
// 0x44xxxxxx (Gen 8) encodings. Returns 0 for unknown or non-Qualcomm IDs.
inline int DecodeAdrenoChipIdToModel(uint32_t chip_id) {
  if (chip_id == 0 || chip_id == 0xFFFFFFFFu) {
    return 0;
  }
  const uint32_t core = (chip_id >> 24) & 0xFFu;
  const uint32_t major = (chip_id >> 16) & 0xFFu;
  const uint32_t minor = (chip_id >> 8) & 0xFFu;

  if (core == 0x06u || core == 0x07u) {
    if (major <= 9u && minor <= 9u) {
      return int(core * 100u + major * 10u + minor);
    }
    return int(core * 100u);
  }

  if (core == 0x43u) {
    // Qualcomm Gen 7 (Adreno 7xx) chip_id table:
    //   0x43030B00 -> Adreno 735 (Snapdragon 8s Gen 3, < 750)
    //   0x43050A00/01 -> Adreno 740 (Snapdragon 8 Gen 2, < 750)
    //   0x43050C01 -> Adreno X1-85 (Gen 7, >= 750 tier)
    //   0x43051400/01 -> Adreno 750 (Snapdragon 8 Gen 3, >= 750)
    const uint32_t sub = chip_id & 0x00FFFF00u;
    if (sub == 0x00030B00u) return 735;
    if (sub == 0x00050A00u) return 740;
    if (sub == 0x00050C00u) return 750;
    if (sub == 0x00051400u || sub > 0x00051400u) return 750;
    if (major == 0x03u) return 735;
    if (major == 0x02u) return 720;
    if (major == 0x01u) return 710;
    return 730;
  }

  if (core == 0x44u) {
    // Qualcomm Gen 8 (Adreno 8xx):
    //   0x4403xxxx -> Adreno 825 (Snapdragon 8s Gen 4)
    //   0x4405xxxx -> Adreno 830 (Snapdragon 8 Elite)
    if (major == 0x05u) return 830;
    if (major == 0x03u) return 825;
    return 800;
  }

  if (core == 0x45u) {
    return 900;
  }

  return 0;
}

inline int DecodeAdrenoGpuIdToModel(uint32_t gpu_id) {
  return (gpu_id >= 200u && gpu_id <= 999u) ? int(gpu_id) : 0;
}

inline constexpr int AdrenoGenerationFromModel(int model) {
  return model >= 100 ? (model / 100) : 0;
}

inline constexpr bool IsAdreno750OrNewerModel(int model) {
  return model >= 750;
}

inline int ParseAdrenoModelFromVulkanProperties(uint32_t vendor_id,
                                                uint32_t device_id,
                                                const char* device_name) {
  const int by_name = ParseAdrenoModelNumber(device_name);
  if (by_name > 0) {
    return by_name;
  }
  if (vendor_id == kQualcommVulkanVendorId) {
    const int by_chip_id = DecodeAdrenoChipIdToModel(device_id);
    if (by_chip_id > 0) {
      return by_chip_id;
    }
    return DecodeAdrenoGpuIdToModel(device_id);
  }
  return 0;
}

// Pure priority chain:
// 1. sysfs /sys/class/kgsl/kgsl-3d0/gpu_model (preserved primary)
// 2. /dev/kgsl-3d0 ioctl KGSL_PROP_GPU_MODEL
// 3. /dev/kgsl-3d0 ioctl KGSL_PROP_DEVICE_INFO (chip_id -> gpu_id)
// 4. VkPhysicalDeviceProperties (deviceName -> Qualcomm deviceID)
inline int ResolveAdrenoModelWithFallbacks(const char* sysfs_gpu_model,
                                           const char* ioctl_gpu_model,
                                           uint32_t ioctl_chip_id,
                                           uint32_t ioctl_gpu_id,
                                           uint32_t vk_vendor_id,
                                           uint32_t vk_device_id,
                                           const char* vk_device_name) {
  if (const int m = ParseKgslGpuModelString(sysfs_gpu_model); m > 0) {
    return m;
  }
  if (const int m = ParseKgslGpuModelString(ioctl_gpu_model); m > 0) {
    return m;
  }
  if (const int m = DecodeAdrenoChipIdToModel(ioctl_chip_id); m > 0) {
    return m;
  }
  if (const int m = DecodeAdrenoGpuIdToModel(ioctl_gpu_id); m > 0) {
    return m;
  }
  return ParseAdrenoModelFromVulkanProperties(vk_vendor_id, vk_device_id,
                                              vk_device_name);
}

inline std::atomic<int>& RecordedVulkanAdrenoModelStorage() {
  static std::atomic<int> model{0};
  return model;
}

inline void RecordAdrenoVulkanDeviceProperties(uint32_t vendor_id,
                                               uint32_t device_id,
                                               const char* device_name) {
  const int model =
      ParseAdrenoModelFromVulkanProperties(vendor_id, device_id, device_name);
  if (model > 0) {
    RecordedVulkanAdrenoModelStorage().store(model, std::memory_order_release);
  }
}

inline int GetRecordedVulkanAdrenoModel() {
  return RecordedVulkanAdrenoModelStorage().load(std::memory_order_acquire);
}

inline void ResetRecordedVulkanAdrenoModelForTest() {
  RecordedVulkanAdrenoModelStorage().store(0, std::memory_order_release);
}

#if defined(__ANDROID__)
// Probes Android KGSL once per process (sysfs primary -> /dev/kgsl-3d0 ioctl
// fallback for Android 15+ SELinux) and falls back to recorded Vulkan physical
// device properties if kernel queries are blocked.
inline int DetectAndroidAdrenoModel(const char** source_out = nullptr) {
  static std::atomic<int> cached_kernel_model{-1};
  static std::atomic<const char*> cached_kernel_source{"none"};

  int model = cached_kernel_model.load(std::memory_order_acquire);
  if (model < 0) {
    int probed = 0;
    const char* source = "none";

    // 1. Primary path: sysfs gpu_model (preserved when readable).
    char sysfs_buf[64] = {};
    if (FILE* f = std::fopen("/sys/class/kgsl/kgsl-3d0/gpu_model", "r")) {
      if (std::fgets(sysfs_buf, sizeof(sysfs_buf), f)) {
        probed = ParseKgslGpuModelString(sysfs_buf);
        if (probed > 0) {
          source = "sysfs";
        }
      }
      std::fclose(f);
    }

    // 2. Android 15 SELinux fallback: /dev/kgsl-3d0 IOCTL_KGSL_DEVICE_GETPROPERTY.
    if (probed == 0) {
      int fd = ::open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
      if (fd < 0) {
        fd = ::open("/dev/kgsl-3d0", O_RDONLY | O_CLOEXEC);
      }
      if (fd >= 0) {
        struct KgslDeviceGetProperty {
          unsigned int type;
          void* value;
          size_t sizebytes;
        };
        struct KgslGpuModelProp {
          char gpu_model[32];
        };
        struct KgslDevInfo {
          unsigned int device_id;
          unsigned int chip_id;
          unsigned int mmu_enabled;
          unsigned long gmem_gpubaseaddr;
          unsigned int gpu_id;
          size_t gmem_sizebytes;
        };
        constexpr unsigned int kKgslPropDeviceInfo = 0x1u;
        constexpr unsigned int kKgslPropGpuModel = 0x29u;
        const int kIoctlGetProp =
            static_cast<int>(_IOWR(0x09, 0x2, KgslDeviceGetProperty));

        KgslGpuModelProp model_prop = {};
        KgslDeviceGetProperty prop_model = {kKgslPropGpuModel, &model_prop,
                                            sizeof(model_prop)};
        if (::ioctl(fd, kIoctlGetProp, &prop_model) == 0) {
          model_prop.gpu_model[sizeof(model_prop.gpu_model) - 1] = '\0';
          probed = ParseKgslGpuModelString(model_prop.gpu_model);
          if (probed > 0) {
            source = "kgsl_ioctl_gpu_model";
          }
        }
        if (probed == 0) {
          KgslDevInfo devinfo = {};
          KgslDeviceGetProperty prop_info = {kKgslPropDeviceInfo, &devinfo,
                                             sizeof(devinfo)};
          if (::ioctl(fd, kIoctlGetProp, &prop_info) == 0) {
            probed = DecodeAdrenoChipIdToModel(devinfo.chip_id);
            if (probed > 0) {
              source = "kgsl_ioctl_chip_id";
            } else {
              probed = DecodeAdrenoGpuIdToModel(devinfo.gpu_id);
              if (probed > 0) {
                source = "kgsl_ioctl_gpu_id";
              }
            }
          }
        }
        ::close(fd);
      }
    }

    cached_kernel_source.store(source, std::memory_order_relaxed);
    cached_kernel_model.store(probed, std::memory_order_release);
    model = probed;
  }

  if (model > 0) {
    if (source_out) {
      *source_out = cached_kernel_source.load(std::memory_order_relaxed);
    }
    return model;
  }

  // 3. Post-Vulkan fallback: VkPhysicalDeviceProperties recorded at device init.
  const int vk_model = GetRecordedVulkanAdrenoModel();
  if (source_out) {
    *source_out = vk_model > 0 ? "vulkan_device_properties" : "none";
  }
  return vk_model;
}
#endif  // defined(__ANDROID__)

}  // namespace game_quirks
}  // namespace xe

#endif  // XENIA_GAME_QUIRKS_H_
