/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/guest_ram_opaque_fd.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/base/platform.h"

#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#if XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
#include "third_party/libadrenotools/include/adrenotools/driver.h"
extern std::string g_native_lib_dir;
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "third_party/Vulkan-Headers/include/vulkan/vulkan.h"
#endif

DEFINE_bool(
    vulkan_guest_ram_opaque_fd, false,
    "Opt-in PoC (Linux/Android): back Xbox 360 physical RAM with a Vulkan "
    "VK_KHR_external_memory_fd (OPAQUE_FD) HOST_VISIBLE|HOST_COHERENT|"
    "HOST_CACHED allocation so VulkanSharedMemory can zero-copy import it. "
    "Runs a 1-page preflight probe verifying HOST_CACHED|HOST_COHERENT, "
    "dup(fd) under SELinux, and mprotect(PROT_READ) VMA transition to r--s "
    "before allocating 512 MiB; falls back automatically on any failure. "
    "Boot property override: debug.xendroid.guest_ram_opaque_fd ('0'|'1').",
    "Vulkan");

namespace xe {

bool IsGuestRamOpaqueFdEnabled() {
  bool enabled = cvars::vulkan_guest_ram_opaque_fd;
#if defined(__ANDROID__)
  char prop[PROP_VALUE_MAX] = {};
  if (__system_property_get("debug.xendroid.guest_ram_opaque_fd", prop) > 0) {
    ParseOpaqueFdBootBoolProp(prop, enabled);
  }
#endif
  return enabled;
}

GuestRamOpaqueFd::~GuestRamOpaqueFd() { Shutdown(); }

void GuestRamOpaqueFd::Shutdown() {
#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
#else
  fd_ = -1;
#endif
  alloc_size_ = 0;
  device_uuid_.fill(0);
  driver_uuid_.fill(0);
  last_preflight_result_ = OpaqueFdPreflightResult{};
}

#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid

static_assert(kOpaqueFdExtFeatureDedicatedOnlyBit ==
                  VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT,
              "DEDICATED_ONLY bit mismatch");
static_assert(kOpaqueFdExtFeatureExportableBit ==
                  VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT,
              "EXPORTABLE bit mismatch");
static_assert(kOpaqueFdExtFeatureImportableBit ==
                  VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
              "IMPORTABLE bit mismatch");

namespace {

bool ReadProcSelfMaps(std::string& out_text) {
  std::ifstream maps("/proc/self/maps", std::ios::in);
  if (!maps.good()) {
    return false;
  }
  std::ostringstream ss;
  ss << maps.rdbuf();
  out_text = ss.str();
  return !out_text.empty();
}

void* OpenVulkanLoader(const std::string& vulkan_lib_path,
                       bool& used_custom_driver) {
  used_custom_driver = false;
#if XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
  const char* const default_loader = "libvulkan.so";
  if (!vulkan_lib_path.empty() && access(vulkan_lib_path.c_str(), R_OK) == 0 &&
      !g_native_lib_dir.empty()) {
    const std::string hook_dir = g_native_lib_dir + '/';
    const size_t slash_pos = vulkan_lib_path.find_last_of('/');
    const std::string custom_dir =
        slash_pos != std::string::npos ? vulkan_lib_path.substr(0, slash_pos + 1)
                                       : std::string();
    const std::string custom_name =
        slash_pos != std::string::npos ? vulkan_lib_path.substr(slash_pos + 1)
                                       : vulkan_lib_path;
    int driver_flags = ADRENOTOOLS_DRIVER_CUSTOM;
    if (access("/dev/kgsl-3d0", F_OK) == 0) {
      driver_flags |= ADRENOTOOLS_DRIVER_CONTEXT_PRIORITY;
    }
    void* handle = adrenotools_open_libvulkan(
        RTLD_NOW, driver_flags, nullptr, hook_dir.c_str(), custom_dir.c_str(),
        custom_name.c_str(), nullptr, nullptr);
    if (handle) {
      used_custom_driver = true;
      return handle;
    }
    XELOGW(
        "GuestRamOpaqueFd: adrenotools failed to open custom ICD '{}'; falling "
        "back to system {}",
        vulkan_lib_path, default_loader);
  }
  return dlopen(default_loader, RTLD_NOW | RTLD_LOCAL);
#else
  (void)vulkan_lib_path;
  return dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
}

struct TempVulkanContext {
  void* loader = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkDestroyInstance vkDestroyInstance = nullptr;
  PFN_vkDestroyDevice vkDestroyDevice = nullptr;

  ~TempVulkanContext() { Reset(); }

  void Reset() {
    if (device != VK_NULL_HANDLE && vkDestroyDevice) {
      vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE && vkDestroyInstance) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
    if (loader) {
      dlclose(loader);
      loader = nullptr;
    }
  }
};

struct ScopedPosixFd {
  int fd = -1;
  explicit ScopedPosixFd(int v = -1) : fd(v) {}
  ~ScopedPosixFd() { Reset(); }
  void Reset(int next = -1) {
    if (fd >= 0) {
      close(fd);
    }
    fd = next;
  }
  int Release() {
    int out = fd;
    fd = -1;
    return out;
  }
};

struct ScopedMmap {
  void* addr = MAP_FAILED;
  size_t length = 0;
  ScopedMmap() = default;
  ScopedMmap(void* a, size_t len) : addr(a), length(len) {}
  ~ScopedMmap() { Reset(); }
  void Reset() {
    if (addr != MAP_FAILED && addr != nullptr && length > 0) {
      munmap(addr, length);
    }
    addr = MAP_FAILED;
    length = 0;
  }
  bool valid() const { return addr != MAP_FAILED && addr != nullptr; }
};

bool HasExtension(const std::vector<VkExtensionProperties>& exts,
                  const char* name) {
  for (const auto& ext : exts) {
    if (std::strcmp(ext.extensionName, name) == 0) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool GuestRamOpaqueFd::TryAllocateAndProbe(const std::string& vulkan_lib_path,
                                           size_t alloc_size) {
  Shutdown();

  bool used_custom_driver = false;
  auto reject = [&](OpaqueFdRejectReason reason, const char* detail) -> bool {
    last_preflight_result_.reject_reason = reason;
    XELOGW(
        "[OPAQUE_FD] status=REJECT reason={} driver_id={} driver='{}' "
        "info='{}' device='{}' custom_icd={} ext_features=0x{:X} dedicated={} "
        "mem_type={} size=0x{:X} detail={}",
        OpaqueFdRejectReasonToString(reason), last_preflight_result_.driver_id,
        last_preflight_result_.driver_name, last_preflight_result_.driver_info,
        last_preflight_result_.device_name, used_custom_driver,
        last_preflight_result_.external_memory_features,
        last_preflight_result_.dedicated_allocation,
        last_preflight_result_.selected_memory_type,
        last_preflight_result_.exported_size, detail ? detail : "");
    return false;
  };

  const size_t page_bytes = xe::memory::page_size();
  if (page_bytes == 0 || alloc_size < page_bytes) {
    return reject(OpaqueFdRejectReason::kInvalidSize, "invalid_alloc_size");
  }
  alloc_size = ((alloc_size + page_bytes - 1u) / page_bytes) * page_bytes;

  TempVulkanContext ctx;
  ctx.loader = OpenVulkanLoader(vulkan_lib_path, used_custom_driver);
  if (!ctx.loader) {
    return reject(OpaqueFdRejectReason::kLoaderUnavailable, "dlopen_failed");
  }

  auto get_instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      dlsym(ctx.loader, "vkGetInstanceProcAddr"));
  if (!get_instance_proc) {
    return reject(OpaqueFdRejectReason::kLoaderUnavailable,
                  "vkGetInstanceProcAddr_missing");
  }

  auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
      get_instance_proc(VK_NULL_HANDLE, "vkCreateInstance"));
  auto vkEnumerateInstanceVersion =
      reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
          get_instance_proc(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
  if (!vkCreateInstance) {
    return reject(OpaqueFdRejectReason::kLoaderUnavailable,
                  "vkCreateInstance_missing");
  }

  uint32_t loader_version = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion) {
    vkEnumerateInstanceVersion(&loader_version);
  }
  if (loader_version < VK_API_VERSION_1_1) {
    return reject(OpaqueFdRejectReason::kVulkanVersionTooOld,
                  "loader_below_1_1");
  }

  VkApplicationInfo app_info = {};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "XenDroidGuestRamProbe";
  app_info.applicationVersion = 1;
  app_info.pEngineName = "Xenia";
  app_info.engineVersion = 1;
  app_info.apiVersion =
      loader_version >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2
                                           : VK_API_VERSION_1_1;

  VkInstanceCreateInfo inst_info = {};
  inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  inst_info.pApplicationInfo = &app_info;

  if (vkCreateInstance(&inst_info, nullptr, &ctx.instance) != VK_SUCCESS ||
      ctx.instance == VK_NULL_HANDLE) {
    return reject(OpaqueFdRejectReason::kLoaderUnavailable,
                  "vkCreateInstance_failed");
  }

  ctx.vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
      get_instance_proc(ctx.instance, "vkDestroyInstance"));
  auto vkEnumeratePhysicalDevices =
      reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
          get_instance_proc(ctx.instance, "vkEnumeratePhysicalDevices"));
  auto vkEnumerateDeviceExtensionProperties =
      reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
          get_instance_proc(ctx.instance,
                            "vkEnumerateDeviceExtensionProperties"));
  auto vkGetPhysicalDeviceProperties2 =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
          get_instance_proc(ctx.instance, "vkGetPhysicalDeviceProperties2"));
  auto vkGetPhysicalDeviceExternalBufferProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
          get_instance_proc(ctx.instance,
                            "vkGetPhysicalDeviceExternalBufferProperties"));
  auto vkGetPhysicalDeviceMemoryProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
          get_instance_proc(ctx.instance,
                            "vkGetPhysicalDeviceMemoryProperties"));
  auto vkGetPhysicalDeviceQueueFamilyProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
          get_instance_proc(ctx.instance,
                            "vkGetPhysicalDeviceQueueFamilyProperties"));
  auto vkCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(
      get_instance_proc(ctx.instance, "vkCreateDevice"));
  auto vkGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
      get_instance_proc(ctx.instance, "vkGetDeviceProcAddr"));

  if (!ctx.vkDestroyInstance || !vkEnumeratePhysicalDevices ||
      !vkEnumerateDeviceExtensionProperties ||
      !vkGetPhysicalDeviceProperties2 ||
      !vkGetPhysicalDeviceExternalBufferProperties ||
      !vkGetPhysicalDeviceMemoryProperties ||
      !vkGetPhysicalDeviceQueueFamilyProperties || !vkCreateDevice ||
      !vkGetDeviceProcAddr) {
    return reject(OpaqueFdRejectReason::kVulkanVersionTooOld,
                  "missing_vk11_instance_procs");
  }

  uint32_t pd_count = 0;
  if (vkEnumeratePhysicalDevices(ctx.instance, &pd_count, nullptr) !=
          VK_SUCCESS ||
      pd_count == 0) {
    return reject(OpaqueFdRejectReason::kLoaderUnavailable,
                  "no_physical_devices");
  }
  std::vector<VkPhysicalDevice> physical_devices(pd_count);
  if (vkEnumeratePhysicalDevices(ctx.instance, &pd_count,
                                 physical_devices.data()) != VK_SUCCESS ||
      pd_count == 0) {
    return reject(OpaqueFdRejectReason::kLoaderUnavailable,
                  "enumerate_physical_devices_failed");
  }

  VkPhysicalDevice physical_device = physical_devices[0];
  VkPhysicalDeviceIDProperties selected_id_props = {};
  VkPhysicalDeviceProperties2 selected_props2 = {};
  for (VkPhysicalDevice candidate : physical_devices) {
    VkPhysicalDeviceIDProperties id_props = {};
    id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 props2 = {};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &id_props;
    vkGetPhysicalDeviceProperties2(candidate, &props2);
    if (props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
        props2.properties.deviceType ==
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
      physical_device = candidate;
      selected_id_props = id_props;
      selected_props2 = props2;
      break;
    }
    if (candidate == physical_devices[0]) {
      selected_id_props = id_props;
      selected_props2 = props2;
    }
  }
  last_preflight_result_.device_name = selected_props2.properties.deviceName;

  if (selected_props2.properties.apiVersion < VK_API_VERSION_1_1) {
    return reject(OpaqueFdRejectReason::kVulkanVersionTooOld,
                  "device_api_below_1_1");
  }

  uint32_t ext_count = 0;
  if (vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &ext_count,
                                           nullptr) != VK_SUCCESS) {
    return reject(OpaqueFdRejectReason::kNoExtension,
                  "enumerate_device_exts_failed");
  }
  std::vector<VkExtensionProperties> dev_exts(ext_count);
  if (ext_count > 0 &&
      vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &ext_count,
                                           dev_exts.data()) != VK_SUCCESS) {
    return reject(OpaqueFdRejectReason::kNoExtension,
                  "enumerate_device_exts_read_failed");
  }

  // Query VkPhysicalDeviceDriverProperties when Vulkan 1.2+ or
  // VK_KHR_driver_properties is advertised (Adreno stock / Turnip / Mali /
  // PanVK diagnostics).
  if (selected_props2.properties.apiVersion >= VK_API_VERSION_1_2 ||
      HasExtension(dev_exts, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)) {
    VkPhysicalDeviceDriverProperties driver_props = {};
    driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 driver_props2 = {};
    driver_props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    driver_props2.pNext = &driver_props;
    vkGetPhysicalDeviceProperties2(physical_device, &driver_props2);
    last_preflight_result_.driver_id =
        static_cast<uint32_t>(driver_props.driverID);
    last_preflight_result_.driver_name = driver_props.driverName;
    last_preflight_result_.driver_info = driver_props.driverInfo;
  }

  if (!HasExtension(dev_exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)) {
    return reject(OpaqueFdRejectReason::kNoExtension,
                  "VK_KHR_external_memory_fd_missing");
  }

  constexpr VkBufferUsageFlags kSharedMemoryUsage =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;

  VkPhysicalDeviceExternalBufferInfo ext_buf_info = {};
  ext_buf_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
  ext_buf_info.usage = kSharedMemoryUsage;
  ext_buf_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkExternalBufferProperties ext_buf_props = {};
  ext_buf_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
  vkGetPhysicalDeviceExternalBufferProperties(physical_device, &ext_buf_info,
                                              &ext_buf_props);
  const VkExternalMemoryFeatureFlags ext_features =
      ext_buf_props.externalMemoryProperties.externalMemoryFeatures;
  last_preflight_result_.external_memory_features =
      static_cast<uint32_t>(ext_features);

  const OpaqueFdExternalFeatureDecision ext_decision =
      EvaluateOpaqueFdExternalFeatures(static_cast<uint32_t>(ext_features),
                                       alloc_size, alloc_size);
  if (!ext_decision.supported) {
    return reject(ext_decision.reject_reason,
                  "opaque_fd_not_exportable_and_importable");
  }
  last_preflight_result_.dedicated_allocation =
      ext_decision.dedicated_allocation;

  VkPhysicalDeviceMemoryProperties mem_props = {};
  vkGetPhysicalDeviceMemoryProperties(physical_device, &mem_props);
  uint32_t device_local_bits = 0;
  uint32_t host_visible_bits = 0;
  uint32_t host_coherent_bits = 0;
  uint32_t host_cached_bits = 0;
  for (uint32_t i = 0; i < mem_props.memoryTypeCount && i < 32u; ++i) {
    const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
    const uint32_t bit = uint32_t{1} << i;
    if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      device_local_bits |= bit;
    }
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      host_visible_bits |= bit;
    }
    if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
      host_coherent_bits |= bit;
    }
    if (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
      host_cached_bits |= bit;
    }
  }

  uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qf_count, nullptr);
  if (qf_count == 0) {
    return reject(OpaqueFdRejectReason::kDeviceCreationFailed,
                  "no_queue_families");
  }
  const float queue_priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info = {};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = 0;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &queue_priority;

  const char* enabled_exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
  VkDeviceCreateInfo dev_info = {};
  dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dev_info.queueCreateInfoCount = 1;
  dev_info.pQueueCreateInfos = &queue_info;
  dev_info.enabledExtensionCount = 1;
  dev_info.ppEnabledExtensionNames = enabled_exts;

  if (vkCreateDevice(physical_device, &dev_info, nullptr, &ctx.device) !=
          VK_SUCCESS ||
      ctx.device == VK_NULL_HANDLE) {
    return reject(OpaqueFdRejectReason::kDeviceCreationFailed,
                  "temp_vkCreateDevice_failed");
  }

  ctx.vkDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(
      vkGetDeviceProcAddr(ctx.device, "vkDestroyDevice"));
  auto vkCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(
      vkGetDeviceProcAddr(ctx.device, "vkCreateBuffer"));
  auto vkDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(
      vkGetDeviceProcAddr(ctx.device, "vkDestroyBuffer"));
  auto vkGetBufferMemoryRequirements =
      reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(
          vkGetDeviceProcAddr(ctx.device, "vkGetBufferMemoryRequirements"));
  auto vkGetBufferMemoryRequirements2 =
      reinterpret_cast<PFN_vkGetBufferMemoryRequirements2>(
          vkGetDeviceProcAddr(ctx.device, "vkGetBufferMemoryRequirements2"));
  auto vkAllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(
      vkGetDeviceProcAddr(ctx.device, "vkAllocateMemory"));
  auto vkFreeMemory = reinterpret_cast<PFN_vkFreeMemory>(
      vkGetDeviceProcAddr(ctx.device, "vkFreeMemory"));
  auto vkBindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>(
      vkGetDeviceProcAddr(ctx.device, "vkBindBufferMemory"));
  auto vkGetMemoryFdKHR = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
      vkGetDeviceProcAddr(ctx.device, "vkGetMemoryFdKHR"));

  if (!ctx.vkDestroyDevice || !vkCreateBuffer || !vkDestroyBuffer ||
      !vkGetBufferMemoryRequirements || !vkAllocateMemory || !vkFreeMemory ||
      !vkBindBufferMemory || !vkGetMemoryFdKHR) {
    return reject(OpaqueFdRejectReason::kDeviceCreationFailed,
                  "missing_device_procs");
  }

  // Helper to allocate and export an OPAQUE_FD buffer of |req_bytes|.
  auto export_opaque_fd_buffer =
      [&](size_t req_bytes, int& out_fd, size_t& out_alloc_bytes,
          bool& out_used_dedicated, OpaqueFdRejectReason& out_fail_reason,
          const char* tag) -> bool {
    out_fd = -1;
    out_alloc_bytes = 0;
    out_used_dedicated = false;
    out_fail_reason = OpaqueFdRejectReason::kExportFailed;

    VkExternalMemoryBufferCreateInfo ext_mem_buf = {};
    ext_mem_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_mem_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkBufferCreateInfo buf_info = {};
    buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_info.pNext = &ext_mem_buf;
    buf_info.size = static_cast<VkDeviceSize>(req_bytes);
    buf_info.usage = kSharedMemoryUsage;
    buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx.device, &buf_info, nullptr, &buf) != VK_SUCCESS) {
      XELOGW("GuestRamOpaqueFd [{}]: vkCreateBuffer({}) failed", tag,
             req_bytes);
      return false;
    }

    VkMemoryRequirements mem_req = {};
    bool prefers_dedicated = false;
    bool requires_dedicated = false;
    if (vkGetBufferMemoryRequirements2) {
      VkBufferMemoryRequirementsInfo2 req_info = {};
      req_info.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
      req_info.buffer = buf;
      VkMemoryDedicatedRequirements ded_req = {};
      ded_req.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
      VkMemoryRequirements2 mem_req2 = {};
      mem_req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
      mem_req2.pNext = &ded_req;
      vkGetBufferMemoryRequirements2(ctx.device, &req_info, &mem_req2);
      mem_req = mem_req2.memoryRequirements;
      prefers_dedicated = ded_req.prefersDedicatedAllocation == VK_TRUE;
      requires_dedicated = ded_req.requiresDedicatedAllocation == VK_TRUE;
    } else {
      vkGetBufferMemoryRequirements(ctx.device, buf, &mem_req);
    }

    // Kill-Switch #1: strictly require HOST_VISIBLE|HOST_COHERENT|HOST_CACHED.
    const uint32_t mem_type = SelectOpaqueFdMemoryType(
        mem_req.memoryTypeBits, device_local_bits, host_visible_bits,
        host_coherent_bits, host_cached_bits);
    if (mem_type == UINT32_MAX) {
      XELOGW(
          "GuestRamOpaqueFd [{}]: Kill-Switch #1 triggered — no "
          "HOST_VISIBLE|HOST_COHERENT|HOST_CACHED memory type "
          "(supported=0x{:X} hv=0x{:X} hcoh=0x{:X} hcached=0x{:X})",
          tag, mem_req.memoryTypeBits, host_visible_bits, host_coherent_bits,
          host_cached_bits);
      vkDestroyBuffer(ctx.device, buf, nullptr);
      out_fail_reason = OpaqueFdRejectReason::kNoCoherentCachedType;
      return false;
    }
    last_preflight_result_.selected_memory_type = mem_type;

    const OpaqueFdExternalFeatureDecision alloc_decision =
        EvaluateOpaqueFdExternalFeatures(static_cast<uint32_t>(ext_features),
                                         mem_req.size, req_bytes,
                                         prefers_dedicated, requires_dedicated);
    if (!alloc_decision.supported) {
      vkDestroyBuffer(ctx.device, buf, nullptr);
      out_fail_reason = alloc_decision.reject_reason;
      return false;
    }
    const VkDeviceSize final_alloc_size =
        static_cast<VkDeviceSize>(alloc_decision.alloc_size);

    VkExportMemoryAllocateInfo export_info = {};
    export_info.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkMemoryDedicatedAllocateInfo dedicated_info = {};
    if (alloc_decision.dedicated_allocation) {
      dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
      dedicated_info.buffer = buf;
      export_info.pNext = &dedicated_info;
      out_used_dedicated = true;
    }

    VkMemoryAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.pNext = &export_info;
    alloc_info.allocationSize = final_alloc_size;
    alloc_info.memoryTypeIndex = mem_type;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(ctx.device, &alloc_info, nullptr, &mem) !=
        VK_SUCCESS) {
      XELOGW("GuestRamOpaqueFd [{}]: vkAllocateMemory({}) failed", tag,
             uint64_t(final_alloc_size));
      vkDestroyBuffer(ctx.device, buf, nullptr);
      return false;
    }

    if (vkBindBufferMemory(ctx.device, buf, mem, 0) != VK_SUCCESS) {
      XELOGW("GuestRamOpaqueFd [{}]: vkBindBufferMemory failed", tag);
      vkFreeMemory(ctx.device, mem, nullptr);
      vkDestroyBuffer(ctx.device, buf, nullptr);
      return false;
    }

    VkMemoryGetFdInfoKHR get_fd_info = {};
    get_fd_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    get_fd_info.memory = mem;
    get_fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    int exported_fd = -1;
    const VkResult fd_res =
        vkGetMemoryFdKHR(ctx.device, &get_fd_info, &exported_fd);

    vkDestroyBuffer(ctx.device, buf, nullptr);
    vkFreeMemory(ctx.device, mem, nullptr);

    if (fd_res != VK_SUCCESS || exported_fd < 0) {
      XELOGW("GuestRamOpaqueFd [{}]: vkGetMemoryFdKHR failed (res={})", tag,
             int(fd_res));
      if (exported_fd >= 0) {
        close(exported_fd);
      }
      return false;
    }

    out_fd = exported_fd;
    out_alloc_bytes = static_cast<size_t>(final_alloc_size);
    return true;
  };

  // --------------------------------------------------------------------------
  // 1-Page Preflight Probe (BEFORE committing 512 MiB!)
  // --------------------------------------------------------------------------
  {
    int raw_probe_fd = -1;
    size_t probe_alloc_bytes = 0;
    bool probe_dedicated = false;
    OpaqueFdRejectReason probe_fail = OpaqueFdRejectReason::kExportFailed;
    if (!export_opaque_fd_buffer(page_bytes, raw_probe_fd, probe_alloc_bytes,
                                 probe_dedicated, probe_fail,
                                 "preflight-1page")) {
      return reject(probe_fail, "preflight_1page_export_failed");
    }
    ScopedPosixFd probe_fd(raw_probe_fd);

    // Kill-Switch #3: SELinux dup(fd) check (Android 15/16).
    ScopedPosixFd dup_probe_fd(dup(probe_fd.fd));
    if (dup_probe_fd.fd < 0) {
      XELOGW(
          "GuestRamOpaqueFd: Kill-Switch #3 triggered — dup(fd) failed: {} "
          "({})",
          std::strerror(errno), errno);
      return reject(OpaqueFdRejectReason::kDupFailed, "dup_fd_failed");
    }

    // Map two MAP_SHARED aliases and verify cross-alias CPU coherence.
    ScopedMmap alias_a(mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED, probe_fd.fd, 0),
                       page_bytes);
    ScopedMmap alias_b(mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED, dup_probe_fd.fd, 0),
                       page_bytes);
    if (!alias_a.valid() || !alias_b.valid()) {
      XELOGW(
          "GuestRamOpaqueFd: 1-page dual MAP_SHARED mmap failed: {} ({})",
          std::strerror(errno), errno);
      return reject(OpaqueFdRejectReason::kMmapFailed, "dual_mmap_failed");
    }

    constexpr uint32_t kSentinelA = 0x5A3CC3A5u;
    constexpr uint32_t kSentinelB = 0xA5C33C5Au;
    *reinterpret_cast<volatile uint32_t*>(alias_a.addr) = kSentinelA;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const uint32_t read_b =
        *reinterpret_cast<const volatile uint32_t*>(alias_b.addr);
    if (read_b != kSentinelA) {
      XELOGW(
          "GuestRamOpaqueFd: 1-page alias coherence check A->B failed "
          "(expected 0x{:08X}, got 0x{:08X})",
          kSentinelA, read_b);
      return reject(OpaqueFdRejectReason::kCrossAliasCoherencyFailed,
                    "pre_mprotect_A_to_B");
    }
    *reinterpret_cast<volatile uint32_t*>(alias_b.addr) = kSentinelB;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const uint32_t read_a =
        *reinterpret_cast<const volatile uint32_t*>(alias_a.addr);
    if (read_a != kSentinelB) {
      XELOGW(
          "GuestRamOpaqueFd: 1-page alias coherence check B->A failed "
          "(expected 0x{:08X}, got 0x{:08X})",
          kSentinelB, read_a);
      return reject(OpaqueFdRejectReason::kCrossAliasCoherencyFailed,
                    "pre_mprotect_B_to_A");
    }

    // Kill-Switch #2: mprotect(alias_a, PROT_READ) MUST succeed AND visibly
    // transition alias_a VMA to "r--s" in /proc/self/maps while alias_b stays
    // "rw-s", followed by clean restore to PROT_READ | PROT_WRITE ("rw-s").
    if (mprotect(alias_a.addr, page_bytes, PROT_READ) != 0) {
      XELOGW(
          "GuestRamOpaqueFd: Kill-Switch #2 triggered — mprotect(PROT_READ) "
          "failed: {} ({})",
          std::strerror(errno), errno);
      return reject(OpaqueFdRejectReason::kMprotectIgnored,
                    "mprotect_ro_failed");
    }

    std::string maps_after_ro;
    std::string line_a;
    std::string line_b;
    if (!ReadProcSelfMaps(maps_after_ro) ||
        !FindProcMapsLineForAddress(
            maps_after_ro, reinterpret_cast<uintptr_t>(alias_a.addr), line_a) ||
        !FindProcMapsLineForAddress(
            maps_after_ro, reinterpret_cast<uintptr_t>(alias_b.addr), line_b)) {
      XELOGW(
          "GuestRamOpaqueFd: Kill-Switch #2 triggered — unable to locate probe "
          "aliases in /proc/self/maps");
      return reject(OpaqueFdRejectReason::kMprotectIgnored,
                    "proc_maps_ro_lookup_failed");
    }
    if (!VerifyProcMapsReadOnlyTransition(line_a.c_str()) ||
        !VerifyProcMapsReadWriteShared(line_b.c_str())) {
      XELOGW(
          "GuestRamOpaqueFd: Kill-Switch #2 triggered — VMA permissions did "
          "not transition cleanly (alias_a='{}', alias_b='{}')",
          line_a, line_b);
      return reject(OpaqueFdRejectReason::kMprotectIgnored,
                    "vma_ro_transition_ignored");
    }

    if (mprotect(alias_a.addr, page_bytes, PROT_READ | PROT_WRITE) != 0) {
      XELOGW(
          "GuestRamOpaqueFd: Kill-Switch #2 triggered — "
          "mprotect(PROT_READ|PROT_WRITE) restore failed: {} ({})",
          std::strerror(errno), errno);
      return reject(OpaqueFdRejectReason::kMprotectIgnored,
                    "mprotect_rw_restore_failed");
    }

    std::string maps_after_rw;
    std::string line_a_restored;
    if (!ReadProcSelfMaps(maps_after_rw) ||
        !FindProcMapsLineForAddress(maps_after_rw,
                                    reinterpret_cast<uintptr_t>(alias_a.addr),
                                    line_a_restored) ||
        !VerifyProcMapsReadWriteShared(line_a_restored.c_str())) {
      XELOGW(
          "GuestRamOpaqueFd: Kill-Switch #2 triggered — VMA failed to restore "
          "rw-s (alias_a='{}')",
          line_a_restored);
      return reject(OpaqueFdRejectReason::kMprotectIgnored,
                    "vma_rw_restore_ignored");
    }

    // Verify bidirectional cross-alias CPU coherence AFTER mprotect(RW->RO->RW).
    constexpr uint32_t kSentinelRestoredA = 0x13579BDFu;
    constexpr uint32_t kSentinelRestoredB = 0x2468ACE0u;
    *reinterpret_cast<volatile uint32_t*>(alias_a.addr) = kSentinelRestoredA;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (*reinterpret_cast<const volatile uint32_t*>(alias_b.addr) !=
        kSentinelRestoredA) {
      XELOGW("GuestRamOpaqueFd: post-restore coherence check A->B failed");
      return reject(OpaqueFdRejectReason::kCrossAliasCoherencyFailed,
                    "post_mprotect_A_to_B");
    }
    *reinterpret_cast<volatile uint32_t*>(alias_b.addr) = kSentinelRestoredB;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (*reinterpret_cast<const volatile uint32_t*>(alias_a.addr) !=
        kSentinelRestoredB) {
      XELOGW("GuestRamOpaqueFd: post-restore coherence check B->A failed");
      return reject(OpaqueFdRejectReason::kCrossAliasCoherencyFailed,
                    "post_mprotect_B_to_A");
    }
  }

  // --------------------------------------------------------------------------
  // Full 512 MiB + alignment slack allocation & export
  // --------------------------------------------------------------------------
  int raw_full_fd = -1;
  size_t full_alloc_bytes = 0;
  bool full_dedicated = false;
  OpaqueFdRejectReason full_fail = OpaqueFdRejectReason::kExportFailed;
  if (!export_opaque_fd_buffer(alloc_size, raw_full_fd, full_alloc_bytes,
                               full_dedicated, full_fail, "full-512m")) {
    return reject(full_fail, "full_512m_export_failed");
  }
  ScopedPosixFd full_fd(raw_full_fd);
  last_preflight_result_.dedicated_allocation =
      last_preflight_result_.dedicated_allocation || full_dedicated;
  last_preflight_result_.exported_size = full_alloc_bytes;

  // Tear down the temporary Vulkan device/instance and verify the exported fd
  // remains independently mmap-able across the entire [0, alloc_size) range
  // (including the 0xE0000000 slack tail page).
  ctx.Reset();

  {
    ScopedMmap head_map(mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                             MAP_SHARED, full_fd.fd, 0),
                        page_bytes);
    const off_t tail_offset =
        static_cast<off_t>(full_alloc_bytes - page_bytes);
    ScopedMmap tail_map(mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                             MAP_SHARED, full_fd.fd, tail_offset),
                        page_bytes);
    if (!head_map.valid() || !tail_map.valid()) {
      XELOGW(
          "GuestRamOpaqueFd: exported fd did not survive temporary VkDevice "
          "teardown (size=0x{:X}): {} ({})",
          full_alloc_bytes, std::strerror(errno), errno);
      return reject(OpaqueFdRejectReason::kPostTeardownMmapFailed,
                    "post_teardown_head_tail_mmap_failed");
    }
  }

  fd_ = full_fd.Release();
  alloc_size_ = full_alloc_bytes;
  last_preflight_result_.reject_reason = OpaqueFdRejectReason::kOk;
  static_assert(kUuidSize == VK_UUID_SIZE, "UUID size mismatch");
  std::memcpy(device_uuid_.data(), selected_id_props.deviceUUID, kUuidSize);
  std::memcpy(driver_uuid_.data(), selected_id_props.driverUUID, kUuidSize);

  XELOGI(
      "[OPAQUE_FD] status=PASS reason=ok driver_id={} driver='{}' info='{}' "
      "device='{}' custom_icd={} ext_features=0x{:X} dedicated={} "
      "mem_type={} size=0x{:X} fd={}",
      last_preflight_result_.driver_id, last_preflight_result_.driver_name,
      last_preflight_result_.driver_info, last_preflight_result_.device_name,
      used_custom_driver, last_preflight_result_.external_memory_features,
      last_preflight_result_.dedicated_allocation,
      last_preflight_result_.selected_memory_type, alloc_size_, fd_);
  return true;
}

#else

bool GuestRamOpaqueFd::TryAllocateAndProbe(const std::string& vulkan_lib_path,
                                           size_t alloc_size) {
  (void)vulkan_lib_path;
  (void)alloc_size;
  XELOGI("GuestRamOpaqueFd: OPAQUE_FD PoC is only supported on Linux/Android");
  return false;
}

#endif

}  // namespace xe
