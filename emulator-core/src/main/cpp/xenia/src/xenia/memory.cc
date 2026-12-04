/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/memory.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <random>
#include <type_traits>

#if XE_PLATFORM_MAC
#include <sys/mman.h>
#endif

#include "third_party/fmt/include/fmt/format.h"
#include "third_party/lz4/lz4.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/threading.h"

#include "xenia/cpu/mmio_handler.h"

// TODO(benvanik): move xbox.h out
#include "xenia/xbox.h"

#if XE_PLATFORM_xendroid || XE_PLATFORM_ANDROID
DECLARE_string(vulkan_lib_path);
#endif

DEFINE_bool(protect_zero, true, "Protect the zero page from reads and writes.",
            "Memory");
DEFINE_bool(emit_inline_mmio_checks, false,
            "Emit inline MMIO range checks for all I32 loads/stores instead "
            "of relying on exception-based MMIO detection.",
            "CPU");
DEFINE_bool(emit_mmio_aware_stores_for_recorded_exception_addresses, true,
            "Uses info gathered via record_mmio_access_exceptions to emit "
            "special stores that are faster than trapping the exception",
            "CPU");
DEFINE_bool(record_mmio_access_exceptions, true,
            "For guest addresses records whether we caught any mmio accesses "
            "for them. This info can then be used on a subsequent run to "
            "instruct the recompiler to emit checks",
            "CPU");
DEFINE_bool(protect_on_release, false,
            "Protect released memory to prevent accesses.", "Memory");
DEFINE_bool(scribble_heap, false,
            "Scribble specific or random value into all allocated heap memory.",
            "Memory");
DEFINE_int32(scribble_heap_value, 0,
             "Value used to fill all allocated heap memory. 0 - Random value. "
             "Valid range: [1-255]",
             "Memory");
DEFINE_uint32(mmap_address_high,8,
              "1-124",
              "Memory");
DEFINE_bool(
    shm_coalesce_writewatch_pages, true,
    "Coalesce writewatch fault invalidations into 64 KB aligned blocks and "
    "merge contiguous mprotect runs across guest-writable pages.",
    "Memory");
namespace xe {
uint32_t get_page_count(uint32_t value, uint32_t page_size) {
  return xe::round_up(value, page_size) / page_size;
}

/**
 * Memory map:
 * 0x00000000 - 0x3FFFFFFF (1024mb) - virtual 4k pages
 * 0x40000000 - 0x7FFFFFFF (1024mb) - virtual 64k pages
 * 0x80000000 - 0x8BFFFFFF ( 192mb) - xex 64k pages
 * 0x8C000000 - 0x8FFFFFFF (  64mb) - xex 64k pages (encrypted)
 * 0x90000000 - 0x9FFFFFFF ( 256mb) - xex 4k pages
 * 0xA0000000 - 0xBFFFFFFF ( 512mb) - physical 64k pages
 * 0xC0000000 - 0xDFFFFFFF          - physical 16mb pages
 * 0xE0000000 - 0xFFFFFFFF          - physical 4k pages
 *
 * We use the host OS to create an entire addressable range for this. That way
 * we don't have to emulate a TLB. It'd be really cool to pass through page
 * sizes or use madvice to let the OS know what to expect.
 *
 * We create our own heap of committed memory that lives at
 * memory_HEAP_LOW to memory_HEAP_HIGH - all normal user allocations
 * come from there. Since the Xbox has no paging, we know that the size of
 * this heap will never need to be larger than ~512MB (realistically, smaller
 * than that). We place it far away from the XEX data and keep the memory
 * around it uncommitted so that we have some warning if things go astray.
 *
 * For XEX/GPU/etc data we allow placement allocations (base_address != 0) and
 * commit the requested memory as needed. This bypasses the standard heap, but
 * XEXs should never be overwriting anything so that's fine. We can also query
 * for previous commits and assert that we really isn't committing twice.
 *
 * GPU memory is mapped onto the lower 512mb of the virtual 4k range (0).
 * So 0xA0000000 = 0x00000000. A more sophisticated allocator could handle
 * this.
 */

static Memory* active_memory_ = nullptr;

// A file view can replace a POSIX reservation, so one holds the user mode
// window.
// TODO(has207): a Win32 view only replaces a placeholder, and a window of them
// has to be split one page at a time, so there the window is released again
// and another allocation can land in a page that hasn't faulted in yet.
#if XE_PLATFORM_WIN32
constexpr bool kHoldUserWindow = false;
// User mode views are mapped with this and committed with no access. A Win32
// view can't be protected above the access it was mapped with.
// TODO(has207): a page another view already committed is read-write in the new
// view until its commit, so a store can land there unchecked.
constexpr auto kUserViewMapAccess = xe::memory::PageAccess::kReadWrite;
#else
constexpr bool kHoldUserWindow = true;
// mmap makes a POSIX view accessible, so it starts with no access.
constexpr auto kUserViewMapAccess = xe::memory::PageAccess::kNoAccess;
#endif  // XE_PLATFORM_WIN32

void CrashDump() {
  static std::atomic<int> in_crash_dump(0);
  if (in_crash_dump.fetch_add(1)) {
    xe::FatalError(
        "Hard crash: the memory system crashed while dumping a crash dump.");
    return;
  }
  active_memory_->DumpMap();
  --in_crash_dump;
}

static inline bool ShouldSkipHostCommit(const BaseHeap& heap) {
  // Any mprotect over an imported range invalidates the GPU's page pin, and the
  // mapping is already RW from MapViews, so the commit is a no-op regardless.
  if (heap.skip_host_protect()) {
    return true;
  }
#if XE_PLATFORM_MAC
  // On macOS ARM64 the host page size is 16 KB, and mprotect-based "commit"
  // creates fragmentation in the 0..512 MB parent physical heap.
  if (heap.heap_type() == HeapType::kGuestPhysical && heap.heap_base() == 0x0 &&
      xe::memory::page_size() > 0x1000) {
    return true;
  }
#elif XE_PLATFORM_LINUX
  // When the host page size is larger than 4 KB (e.g. 64 KB on some ARM64
  // Linux kernels), mprotect on 4 KB guest page boundaries fails with EINVAL.
  // All heaps are backed by a shared file mapping (MapFileView) that is
  // already mapped RW, so the commit is a no-op — skip it.
  if (xe::memory::page_size() > 0x1000) {
    return true;
  }
#endif
  return false;
}

void RandomizeMemory(void* range_start, uint32_t size) {
  if (!cvars::scribble_heap) {
    return;
  }

  if (!cvars::scribble_heap_value) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, std::numeric_limits<uint8_t>::max());

    std::generate(static_cast<char*>(range_start),
                  static_cast<char*>(range_start) + size,
                  [&]() { return dis(gen); });
  } else {
    std::memset(range_start, cvars::scribble_heap_value, size);
  }
}

Memory::Memory() {
  system_page_size_ = uint32_t(xe::memory::page_size());
  system_allocation_granularity_ =
      uint32_t(xe::memory::allocation_granularity());
  assert_zero(active_memory_);
  active_memory_ = this;
}

Memory::~Memory() {
  assert_true(active_memory_ == this);
  active_memory_ = nullptr;

  // Uninstall the MMIO handler, as we won't be able to service more
  // requests.
  mmio_handler_.reset();

  for (auto invalidation_callback : physical_memory_invalidation_callbacks_) {
    delete invalidation_callback;
  }

  heaps_.v00000000.Dispose();
  heaps_.v40000000.Dispose();
  heaps_.v80000000.Dispose();
  heaps_.v90000000.Dispose();
  heaps_.vA0000000.Dispose();
  heaps_.vC0000000.Dispose();
  heaps_.vE0000000.Dispose();
  heaps_.physical.Dispose();

  // Unmap all views and close mapping.
  if (mapping_ != xe::memory::kFileMappingHandleInvalid) {
    FlushUserPageTable();
    if (kHoldUserWindow && user_virtual_membase()) {
      xe::memory::ReleaseFileViewPages(mapping_, user_virtual_membase(),
                                       0x100000000ull);
    }
    UnmapViews();
    xe::memory::CloseFileMappingHandle(mapping_, file_name_);
    mapping_base_ = nullptr;
    mapping_ = xe::memory::kFileMappingHandleInvalid;
  }

  if (guest_ram_opaque_fd_) {
    guest_ram_opaque_fd_->Shutdown();
    guest_ram_opaque_fd_.reset();
  }
  physical_mapping_ = xe::memory::kFileMappingHandleInvalid;

  virtual_membase_ = nullptr;
  physical_membase_ = nullptr;
}

bool Memory::Initialize() {
  file_name_ = fmt::format("xenia_memory_{}", Clock::QueryHostTickCount());

#if !XE_PLATFORM_WIN32 && !XE_PLATFORM_MAC
  if (IsGuestRamOpaqueFdEnabled()) {
    const size_t phys_alloc_size = ComputeOpaqueFdPhysicalAllocationSize(
        0x20000000ull, system_allocation_granularity_);
    std::string custom_icd_path;
#if XE_PLATFORM_xendroid || XE_PLATFORM_ANDROID
    custom_icd_path = cvars::vulkan_lib_path;
#endif
    auto opaque_fd = std::make_unique<GuestRamOpaqueFd>();
    if (opaque_fd->TryAllocateAndProbe(custom_icd_path, phys_alloc_size)) {
      physical_mapping_ =
          static_cast<xe::memory::FileMappingHandle>(opaque_fd->fd());
      guest_ram_opaque_fd_ = std::move(opaque_fd);
      XELOGI(
          "Memory: physical views (>= 0x100000000) backed by OPAQUE_FD "
          "(alloc_size=0x{:X})",
          guest_ram_opaque_fd_->alloc_size());
    } else {
      XELOGW(
          "Memory: OPAQUE_FD physical RAM probe unavailable; falling back to "
          "standard shared-memory backing");
    }
  }
#endif

  // Create main page file-backed mapping. This is all reserved but
  // uncommitted (so it shouldn't expand page file).
  // When OPAQUE_FD backs physical views (>= 0x100000000), only 4 GiB is
  // needed for virtual views; otherwise reserve 4 GiB + 512 MiB physical +
  // alignment slack for 4K offset mappings on platforms with larger pages.
  const size_t mapping_size = static_cast<size_t>(ComputePrimaryMappingSize(
      has_external_physical_fd(), system_allocation_granularity_));
  mapping_ = xe::memory::CreateFileMappingHandle(
      file_name_, mapping_size, xe::memory::PageAccess::kReadWrite, false);
  if (mapping_ == xe::memory::kFileMappingHandleInvalid) {
    if (guest_ram_opaque_fd_) {
      guest_ram_opaque_fd_->Shutdown();
      guest_ram_opaque_fd_.reset();
      physical_mapping_ = xe::memory::kFileMappingHandleInvalid;
    }
    XELOGE("Unable to reserve the 4gb guest address space.");
    assert_always();
    return false;
  }

#if XE_PLATFORM_MAC
  // On macOS, reserve a contiguous region chosen by the OS, then map views
  // into it at fixed offsets.
  if (MapViewsMac()) {
    XELOGE("Unable to find a continuous block in the 64bit address space.");
    assert_always();
    return false;
  }
  mapping_base_ = views_.all_views[0];
#else
  // Attempt to create our views. This may fail at the first address
  // we pick, so try a few times.
  auto try_map_views = [this]() -> uint8_t* {
#if !XE_PLATFORM_xendroid
    for (size_t n = 32; n < 64; n++) {
      auto candidate = reinterpret_cast<uint8_t*>(1ull << n);
      if (!MapViews(candidate)) {
        return candidate;
      }
    }
    return nullptr;
#else
    assert(cvars::mmap_address_high>=1&&cvars::mmap_address_high<=124);
    auto candidate = reinterpret_cast<uint8_t*>(
        uint64_t(cvars::mmap_address_high + 0) << 32);
    if (!MapViews(candidate)) {
      return candidate;
    }
    return nullptr;
#endif
  };

  mapping_base_ = try_map_views();
  if (!mapping_base_ && has_external_physical_fd()) {
    XELOGW(
        "Memory: MapViews failed with OPAQUE_FD physical backing; tearing "
        "down OPAQUE_FD and retrying with full standard mapping_");
    guest_ram_opaque_fd_->Shutdown();
    guest_ram_opaque_fd_.reset();
    physical_mapping_ = xe::memory::kFileMappingHandleInvalid;
    xe::memory::CloseFileMappingHandle(mapping_, file_name_);
    mapping_ = xe::memory::kFileMappingHandleInvalid;
    const size_t full_mapping_size = static_cast<size_t>(
        ComputePrimaryMappingSize(false, system_allocation_granularity_));
    mapping_ = xe::memory::CreateFileMappingHandle(
        file_name_, full_mapping_size, xe::memory::PageAccess::kReadWrite,
        false);
    if (mapping_ != xe::memory::kFileMappingHandleInvalid) {
      mapping_base_ = try_map_views();
    }
  }
  if (!mapping_base_) {
    XELOGE("Unable to find a continuous block in the 64bit address space.");
    assert_always();
    return false;
  }
#endif
  virtual_membase_ = mapping_base_;
  physical_membase_ = mapping_base_ + 0x100000000ull;

  // Prepare virtual heaps.
  heaps_.v00000000.Initialize(this, virtual_membase_, HeapType::kGuestVirtual,
                              0x00000000, 0x40000000, 4096);
  heaps_.v40000000.Initialize(this, virtual_membase_, HeapType::kGuestVirtual,
                              0x40000000, 0x40000000 - 0x01000000, 64 * 1024);
  heaps_.v80000000.Initialize(this, virtual_membase_, HeapType::kGuestXex,
                              0x80000000, 0x10000000, 64 * 1024);
  heaps_.v90000000.Initialize(this, virtual_membase_, HeapType::kGuestXex,
                              0x90000000, 0x10000000, 4096);

  // Prepare physical heaps.
  heaps_.physical.Initialize(this, physical_membase_, HeapType::kGuestPhysical,
                             0x00000000, 0x20000000, 4096);
  heaps_.vA0000000.Initialize(this, virtual_membase_, HeapType::kGuestPhysical,
                              0xA0000000, 0x20000000, 64 * 1024,
                              &heaps_.physical);
  heaps_.vC0000000.Initialize(this, virtual_membase_, HeapType::kGuestPhysical,
                              0xC0000000, 0x20000000, 16 * 1024 * 1024,
                              &heaps_.physical);
  heaps_.vE0000000.Initialize(this, virtual_membase_, HeapType::kGuestPhysical,
                              0xE0000000, 0x1FD00000, 4096, &heaps_.physical);

  // Protect the first and last 64kb of memory.
  heaps_.v00000000.AllocFixed(
      0x00000000, 0x10000, 0x10000,
      kMemoryAllocationReserve | kMemoryAllocationCommit,
      !cvars::protect_zero ? kMemoryProtectRead | kMemoryProtectWrite
                           : kMemoryProtectNoAccess);
  heaps_.physical.AllocFixed(0x1FFF0000, 0x10000, 0x10000,
                             kMemoryAllocationReserve, kMemoryProtectNoAccess);

  // GPU writeback.
  // 0xC... is physical, 0x7F... is virtual. We may need to overlay these.
  heaps_.vC0000000.AllocFixed(
      0xC0000000, 0x01000000, 32,
      kMemoryAllocationReserve | kMemoryAllocationCommit,
      kMemoryProtectRead | kMemoryProtectWrite);

  // TODO(Gliniak): Seems like GPU has access to whole physical memory range
  // without any restriction. This however needs some form of validation.
  // That's why we're commiting whole physical memory range and deal with
  // allocations issues on custom page protection level.
  // Commit the entire 512MB physical memory range
  xe::memory::AllocFixed(heaps_.physical.TranslateRelative(0x01000000),
                         0x1F000000, xe::memory::AllocationType::kCommit,
                         xe::memory::PageAccess::kReadWrite);

  // Add handlers for MMIO.
  mmio_handler_ = cpu::MMIOHandler::Install(
      virtual_membase_, physical_membase_, physical_membase_ + 0x1FFFFFFF,
      HostToGuestVirtualThunk, this, AccessViolationCallbackThunk, this,
      nullptr, nullptr);
  if (!mmio_handler_) {
    XELOGE("Unable to install MMIO handlers");
    assert_always();
    return false;
  }

  ReserveKernelPageTable();
  AddVirtualMappedRange(kKernelPageTableBase, ~(kKernelPageTableSize - 1),
                        kKernelPageTableSize, this, KernelPageTableReadThunk,
                        KernelPageTableWriteThunk);

  // ?
  uint32_t unk_phys_alloc;
  heaps_.vA0000000.Alloc(0x340000, 64 * 1024, kMemoryAllocationReserve,
                         kMemoryProtectNoAccess, true, &unk_phys_alloc);

  uint32_t unknown_xex_range;  // Probably hypervisor?
  heaps_.v80000000.Alloc(0x40000, 4 * 1024, kMemoryAllocationCommit,
                         kMemoryProtectRead | kMemoryProtectWrite, false,
                         &unknown_xex_range);

  // Value taken from 544307D5. Title explicitly access this address and this is
  // a value underneath it (It's constant between multiple runs)
  uint32_t value_to_write = xe::byte_swap(0x2a6e3f38);
  memcpy(TranslateVirtual(0x80000000 + 0x1C), &value_to_write,
         sizeof(uint32_t));

  return true;
}

void Memory::SetMMIOExceptionRecordingCallback(
    cpu::MmioAccessRecordCallback callback, void* context) {
  mmio_handler_->SetMMIOExceptionRecordingCallback(callback, context);
}

static const struct {
  uint64_t virtual_address_start;
  uint64_t virtual_address_end;
  uint64_t target_address;
} map_info[] = {
    // (1024mb) - virtual 4k pages
    {
        0x00000000,
        0x3FFFFFFF,
        0x0000000000000000ull,
    },
    // (1024mb) - virtual 64k pages (cont)
    {
        0x40000000,
        0x7EFFFFFF,
        0x0000000040000000ull,
    },
    //   (16mb) - GPU writeback + 15mb of XPS?
    {
        0x7F000000,
        0x7FFFFFFF,
        0x0000000100000000ull,
    },
    //  (256mb) - xex 64k pages
    {
        0x80000000,
        0x8FFFFFFF,
        0x0000000080000000ull,
    },
    //  (256mb) - xex 4k pages
    // Own backing: aliasing the 64k xex range lets a module in one heap
    // overwrite a module in the other.
    {
        0x90000000,
        0x9FFFFFFF,
        0x0000000090000000ull,
    },
    //  (512mb) - physical 64k pages
    {
        0xA0000000,
        0xBFFFFFFF,
        0x0000000100000000ull,
    },
    //          - physical 16mb pages
    {
        0xC0000000,
        0xDFFFFFFF,
        0x0000000100000000ull,
    },
    //          - physical 4k pages
    {
        0xE0000000,
        0xFFFFFFFF,
        0x0000000100001000ull,
    },
    //          - physical raw
    {
        0x100000000,
        0x11FFFFFFF,
        0x0000000100000000ull,
    },
};
#if XE_PLATFORM_MAC
int Memory::MapViewsMac() {
  assert_true(xe::countof(map_info) == xe::countof(views_.all_views));

  // macOS does not guarantee that a non-MAP_FIXED mmap will honor the requested
  // address. Reserve a contiguous address range first, then MAP_FIXED each view
  // within that reserved range to keep the guest layout identical to Windows.
  const size_t total_size =
      map_info[xe::countof(map_info) - 1].virtual_address_end -
      map_info[0].virtual_address_start + 1;

  void* reserved_base =
      mmap(nullptr, total_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (reserved_base == MAP_FAILED) {
    XELOGE("MapViewsMac: reserve failed: {}", std::strerror(errno));
    return 1;
  }

  uint8_t* mapping_base = reinterpret_cast<uint8_t*>(reserved_base);
  uint64_t granularity_mask = ~uint64_t(system_allocation_granularity_ - 1);

  for (size_t n = 0; n < xe::countof(map_info); n++) {
    size_t view_size =
        map_info[n].virtual_address_end - map_info[n].virtual_address_start + 1;
    size_t file_offset = map_info[n].target_address & granularity_mask;
    void* target_address = mapping_base + map_info[n].virtual_address_start;
    void* result = mmap(target_address, view_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, mapping_, file_offset);
    if (result == MAP_FAILED || result != target_address) {
      int err = errno;
      XELOGE(
          "MapViewsMac: map failed view {} addr 0x{:016X} size 0x{:X} "
          "offset 0x{:X} err {} ({})",
          n, reinterpret_cast<uintptr_t>(target_address), view_size,
          file_offset, err, std::strerror(err));
      munmap(reserved_base, total_size);
      for (auto& view : views_.all_views) {
        view = nullptr;
      }
      return 1;
    }
    views_.all_views[n] = reinterpret_cast<uint8_t*>(result);
  }

  return 0;
}
#endif  // XE_PLATFORM_MAC

xe::memory::FileMappingHandle Memory::ResolveMappingHandleAndOffset(
    uint64_t raw_file_offset, uint64_t* out_offset) const {
  constexpr uint64_t kPhysicalMappingBaseOffset = 0x100000000ull;
  if (has_external_physical_fd() &&
      raw_file_offset >= kPhysicalMappingBaseOffset) {
    *out_offset = raw_file_offset - kPhysicalMappingBaseOffset;
    return physical_mapping_;
  }
  *out_offset = raw_file_offset;
  return mapping_;
}

int Memory::MapViews(uint8_t* mapping_base) {
  assert_true(xe::countof(map_info) == xe::countof(views_.all_views));
  // 0xE0000000 4 KB offset is emulated via host_address_offset and on the CPU
  // side if system allocation granularity is bigger than 4 KB.
  uint64_t granularity_mask = ~uint64_t(system_allocation_granularity_ - 1);
  for (size_t n = 0; n < xe::countof(map_info); n++) {
    uint64_t file_offset = 0;
    const xe::memory::FileMappingHandle handle =
        ResolveMappingHandleAndOffset(map_info[n].target_address, &file_offset);
    views_.all_views[n] = reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
        handle, mapping_base + map_info[n].virtual_address_start,
        map_info[n].virtual_address_end - map_info[n].virtual_address_start + 1,
        xe::memory::PageAccess::kReadWrite, file_offset & granularity_mask));
    if (!views_.all_views[n]) {
      // Failed, so bail and try again.
      UnmapViews();
      return 1;
    }
  }
  for (size_t n = 0; n < xe::countof(map_info); n++) {
    if (has_external_physical_fd() &&
        map_info[n].target_address >= 0x100000000ull) {
      continue;
    }
    xe::memory::AdviseHugePages(
        views_.all_views[n],
        map_info[n].virtual_address_end - map_info[n].virtual_address_start + 1);
  }
  return 0;
}

void Memory::UnmapViews() {
  for (size_t n = 0; n < xe::countof(views_.all_views); n++) {
    if (views_.all_views[n]) {
      size_t length = map_info[n].virtual_address_end -
                      map_info[n].virtual_address_start + 1;
      uint64_t unused_offset = 0;
      const xe::memory::FileMappingHandle handle =
          ResolveMappingHandleAndOffset(map_info[n].target_address,
                                        &unused_offset);
      xe::memory::UnmapFileView(handle, views_.all_views[n], length);
      views_.all_views[n] = nullptr;
    }
  }
}

uint64_t Memory::UserViewFileOffset(uint32_t user_address) const {
  // The alias replaces the raw physical view, which user mode cannot reach.
  if (user_address - kUserAliasBase < kUserAliasSize) {
    return 0x100000000ull + (user_address - kUserAliasBase);
  }
  return KernelViewFileOffset(user_address);
}

uint64_t Memory::KernelViewFileOffset(uint32_t kernel_address) const {
  for (const auto& info : map_info) {
    if (kernel_address >= info.virtual_address_start &&
        kernel_address <= info.virtual_address_end) {
      return info.target_address +
             (kernel_address - info.virtual_address_start);
    }
  }
  return UINT64_MAX;
}

void Memory::ReserveKernelPageTable() {
  heaps_.v00000000.AllocFixed(kKernelPageTableBase, kKernelPageTableSize,
                              0x1000, kMemoryAllocationReserve,
                              kMemoryProtectNoAccess);
}

uint32_t Memory::KernelPageTableEntry(uint32_t entry_address) {
  const uint32_t address = ((entry_address - kKernelPageTableBase) >> 2) << 12;
  BaseHeap* heap = LookupHeap(address);
  if (!heap || !heap->IsPageCommitted(address)) {
    return 0;
  }
  const uint32_t frame =
      heap->heap_type() == HeapType::kGuestPhysical
          ? static_cast<PhysicalHeap*>(heap)->GetPhysicalAddress(address)
          : address + kKernelVirtualFrameBias;
  // Titles only take the frame so the low bits just mark the entry valid.
  return (frame & ~uint32_t(0xFFF)) | kKernelPageTableValid;
}

uint32_t Memory::KernelPageTableReadThunk(void* ppc_context, void* context,
                                          uint32_t address) {
  return reinterpret_cast<Memory*>(context)->KernelPageTableEntry(address);
}

void Memory::KernelPageTableWriteThunk(void* ppc_context, void* context,
                                       uint32_t address, uint32_t value) {
  // The entries describe xenia's heaps, which a write can't change.
}

bool Memory::ClaimUserWindow(uint8_t* user_membase) {
  // The page table drives every segment so the window starts empty and each
  // fault maps the 64 KB page it lands in. The reservation holds the window
  // until then, and each view replaces the part of it the view covers.
  if (kHoldUserWindow) {
    return xe::memory::ReserveFileViewPages(user_membase, 0x100000000ull);
  }
  // Reserving the whole window only proves nothing else holds any of it.
  void* window = xe::memory::AllocFixed(user_membase, 0x100000000ull,
                                        xe::memory::AllocationType::kReserve,
                                        xe::memory::PageAccess::kNoAccess);
  if (!window) {
    return false;
  }
  return xe::memory::DeallocFixed(window, 0,
                                  xe::memory::DeallocationType::kRelease);
}

void Memory::Reset() {
  heaps_.v00000000.Reset();
  ReserveKernelPageTable();
  heaps_.v40000000.Reset();
  heaps_.v80000000.Reset();
  heaps_.v90000000.Reset();
  heaps_.physical.Reset();
  physical_read_watch_armed_.ClearAll();
}
// clang does not like non-standard layout offsetof
#if XE_COMPILER_MSVC == 1 && XE_COMPILER_CLANG_CL == 0
XE_NOALIAS
const BaseHeap* Memory::LookupHeap(uint32_t address) const {
#define HEAP_INDEX(name) \
  offsetof(Memory, heaps_.name) - offsetof(Memory, heaps_)

  const char* heap_select = (const char*)&this->heaps_;

  unsigned selected_heap_offset = 0;
  unsigned high_nibble = address >> 28;

  if (high_nibble < 0x4) {
    selected_heap_offset = HEAP_INDEX(v00000000);
  } else if (address < 0x7F000000) {
    selected_heap_offset = HEAP_INDEX(v40000000);
  } else if (high_nibble < 0x8) {
    heap_select = nullptr;
    // return nullptr;
  } else if (high_nibble < 0x9) {
    selected_heap_offset = HEAP_INDEX(v80000000);
    // return &heaps_.v80000000;
  } else if (high_nibble < 0xA) {
    // return &heaps_.v90000000;
    selected_heap_offset = HEAP_INDEX(v90000000);
  } else if (high_nibble < 0xC) {
    // return &heaps_.vA0000000;
    selected_heap_offset = HEAP_INDEX(vA0000000);
  } else if (high_nibble < 0xE) {
    // return &heaps_.vC0000000;
    selected_heap_offset = HEAP_INDEX(vC0000000);
  } else if (address < 0xFFD00000) {
    // return &heaps_.vE0000000;
    selected_heap_offset = HEAP_INDEX(vE0000000);
  } else {
    //  return nullptr;
    heap_select = nullptr;
  }
  return reinterpret_cast<const BaseHeap*>(selected_heap_offset + heap_select);
}
#else
XE_NOALIAS
const BaseHeap* Memory::LookupHeap(uint32_t address) const {
  if (address < 0x40000000) {
    return &heaps_.v00000000;
  } else if (address < 0x7F000000) {
    return &heaps_.v40000000;
  } else if (address < 0x80000000) {
    return nullptr;
  } else if (address < 0x90000000) {
    return &heaps_.v80000000;
  } else if (address < 0xA0000000) {
    return &heaps_.v90000000;
  } else if (address < 0xC0000000) {
    return &heaps_.vA0000000;
  } else if (address < 0xE0000000) {
    return &heaps_.vC0000000;
  } else if (address < 0xFFD00000) {
    return &heaps_.vE0000000;
  } else {
    return nullptr;
  }
}
#endif
BaseHeap* Memory::LookupHeapByType(bool physical, uint32_t page_size) {
  if (physical) {
    if (page_size <= 4096) {
      return &heaps_.vE0000000;
    } else if (page_size <= 64 * 1024) {
      return &heaps_.vA0000000;
    } else {
      return &heaps_.vC0000000;
    }
  } else {
    if (page_size <= 4096) {
      return &heaps_.v00000000;
    } else {
      return &heaps_.v40000000;
    }
  }
}

VirtualHeap* Memory::GetPhysicalHeap() { return &heaps_.physical; }

void Memory::GetHeapsPageStatsSummary(const BaseHeap* const* provided_heaps,
                                      size_t heaps_count,
                                      uint32_t& unreserved_pages,
                                      uint32_t& reserved_pages,
                                      uint32_t& used_pages,
                                      uint32_t& reserved_bytes) {
  auto lock = global_critical_region_.Acquire();
  for (size_t i = 0; i < heaps_count; i++) {
    const BaseHeap* heap = provided_heaps[i];
    uint32_t heap_unreserved_pages = heap->unreserved_page_count();
    uint32_t heap_reserved_pages = heap->reserved_page_count();

    unreserved_pages += heap_unreserved_pages;
    reserved_pages += heap_reserved_pages;
    used_pages += ((heap->total_page_count() - heap_unreserved_pages) *
                   heap->page_size()) /
                  4096;
    reserved_bytes += heap_reserved_pages * heap->page_size();
  }
}

uint32_t Memory::HostToGuestVirtual(const void* host_address) const {
  size_t virtual_address = reinterpret_cast<size_t>(host_address) -
                           reinterpret_cast<size_t>(virtual_membase_);
  uint32_t vE0000000_host_offset = heaps_.vE0000000.host_address_offset();
  size_t vE0000000_host_base =
      size_t(heaps_.vE0000000.heap_base()) + vE0000000_host_offset;
  if (virtual_address >= vE0000000_host_base &&
      virtual_address <=
          (vE0000000_host_base + (heaps_.vE0000000.heap_size() - 1))) {
    virtual_address -= vE0000000_host_offset;
  }
  return uint32_t(virtual_address);
}

uint32_t Memory::HostToGuestVirtualThunk(const void* context,
                                         const void* host_address) {
  return reinterpret_cast<const Memory*>(context)->HostToGuestVirtual(
      host_address);
}

uint32_t Memory::GetPhysicalAddress(uint32_t address) const {
  const BaseHeap* heap = LookupHeap(address);
  if (!heap) {
    return UINT32_MAX;
  }

  // Assumption that we already received physical address, so just return it.
  if (heap->heap_type() != HeapType::kGuestPhysical && address < 0x1FFFFFFF) {
    return address;
  }

  return static_cast<const PhysicalHeap*>(heap)->GetPhysicalAddress(address);
}

void Memory::Zero(uint32_t address, uint32_t size) {
  std::memset(TranslateVirtual(address), 0, size);
}

void Memory::Fill(uint32_t address, uint32_t size, uint8_t value) {
  std::memset(TranslateVirtual(address), value, size);
}

void Memory::Copy(uint32_t dest, uint32_t src, uint32_t size) {
  uint8_t* pdest = TranslateVirtual(dest);
  const uint8_t* psrc = TranslateVirtual(src);
  std::memcpy(pdest, psrc, size);
}

uint32_t Memory::SearchAligned(uint32_t start, uint32_t end,
                               const uint32_t* values, size_t value_count) {
  assert_true(start <= end);
  auto p = TranslateVirtual<const uint32_t*>(start);
  auto pe = TranslateVirtual<const uint32_t*>(end);
  while (p != pe) {
    if (*p == values[0]) {
      const uint32_t* pc = p + 1;
      size_t matched = 1;
      for (size_t n = 1; n < value_count; n++, pc++) {
        if (*pc != values[n]) {
          break;
        }
        matched++;
      }
      if (matched == value_count) {
        return HostToGuestVirtual(p);
      }
    }
    p++;
  }
  return 0;
}

bool Memory::AddVirtualMappedRange(uint32_t virtual_address, uint32_t mask,
                                   uint32_t size, void* context,
                                   cpu::MMIOReadCallback read_callback,
                                   cpu::MMIOWriteCallback write_callback) {
  if (!xe::memory::AllocFixed(TranslateVirtual(virtual_address), size,
                              xe::memory::AllocationType::kCommit,
                              xe::memory::PageAccess::kNoAccess)) {
    XELOGE("Unable to map range; commit/protect failed");
    return false;
  }
  return mmio_handler_->RegisterRange(virtual_address, mask, size, context,
                                      read_callback, write_callback);
}

cpu::MMIORange* Memory::LookupVirtualMappedRange(uint32_t virtual_address) {
  return mmio_handler_->LookupRange(virtual_address);
}

bool Memory::AccessViolationCallback(
    global_unique_lock_type global_lock_locked_once, void* host_address,
    bool is_write, Exception* ex) {
  // Access via physical_membase_ is special, when need to bypass everything
  // (for instance, for a data provider to actually write the data) so only
  // triggering callbacks on virtual memory regions.
  const size_t host = reinterpret_cast<size_t>(host_address);
  const size_t user_membase = reinterpret_cast<size_t>(user_virtual_membase());
  // The user mode views are protected by their entries and write watches. No
  // MMIO range or no-access page applies to them.
  const bool user_mode = user_membase && host - user_membase < 0x100000000ull;
  if (!user_mode && (host < reinterpret_cast<size_t>(virtual_membase_) ||
                     host >= reinterpret_cast<size_t>(physical_membase_))) {
    return false;
  }
  if (user_mode) {
    const uint32_t window_offset = uint32_t(host - user_membase);
    // The guest's name for the address, without the 0xE0000000 skew.
    const uint32_t user_address = window_offset - UserWindowSkew(window_offset);
    // An access the entry's protection forbids is the guest's fault, as the
    // MMU raises it, whatever watches the page.
    const uint32_t piece = window_offset / kUserSmallPageSize;
    const auto entry_access = xe::memory::PageAccess(user_piece_access_[piece]);
    if (entry_access == xe::memory::PageAccess::kNoAccess ||
        (is_write && entry_access == xe::memory::PageAccess::kReadOnly)) {
      auto hook = user_fault_hook_.load(std::memory_order_relaxed);
      if (hook) {
        global_lock_locked_once.unlock();
        const UserFaultResult taken = hook(user_address, is_write, ex);
        global_lock_locked_once.lock();
        if (taken != UserFaultResult::kNotTaken) {
          // Diverted, or the handler returned and the access runs again.
          return true;
        }
      }
      // With no guest handler to raise it to, or host code faulting on the
      // guest's behalf, let the access through. The piece stays read-write
      // until the next flush.
      static bool reported = false;
      if (!reported) {
        reported = true;
        XELOGW(
            "Memory: user mode {} {:08X} breaks its entry's protection and no "
            "handler took it, so it is allowed",
            is_write ? "write to" : "read of", user_address);
      }
      user_piece_access_[piece] = uint8_t(xe::memory::PageAccess::kReadWrite);
      user_piece_table_key_[piece] = UINT64_MAX;
      xe::memory::Protect(
          user_virtual_membase() + size_t(piece) * kUserSmallPageSize,
          kUserSmallPageSize, UserPieceAccess(piece), nullptr);
      return true;
    }
    if (is_write) {
      // The entry's first write and a watch can hold the piece read-only at
      // once, so settle both before the access runs again.
      const bool changed = MarkUserPieceChanged(window_offset);
      if (TriggerUserWriteWatch(window_offset) || changed) {
        return true;
      }
    }
    // A write runs as soon as its page shows, so settle the entry's first write
    // and a watch now rather than in another fault.
    const auto mapped = [&] {
      if (is_write) {
        MarkUserPieceChanged(window_offset);
        TriggerUserWriteWatch(window_offset);
      }
      return true;
    };
    if (user_page_table_) {
      if (MapUserPage(window_offset, false)) {
        return mapped();
      }
      // With no entry or no table page, the guest can fill the entry in. Its
      // handler runs guest code, so drop the lock around it.
      // TODO(has207): this only drops one level of the recursive lock, so a
      // thread that already held it runs the handler still holding it.
      uint32_t unused_physical_address;
      const UserPageState state =
          TranslateUserPage(user_address, &unused_physical_address);
      auto hook = user_fault_hook_.load(std::memory_order_relaxed);
      if (hook && (state == UserPageState::kNoEntry ||
                   state == UserPageState::kNoTable)) {
        global_lock_locked_once.unlock();
        const UserFaultResult taken = hook(user_address, is_write, ex);
        global_lock_locked_once.lock();
        if (taken == UserFaultResult::kDiverted) {
          // The fault took the access over, so there is nothing to map now.
          return true;
        }
        if (taken == UserFaultResult::kTaken &&
            MapUserPage(window_offset, false)) {
          // Under the global lock, so a plain counter is fine.
          static uint32_t filled_count = 0;
          if (xe::is_pow2(++filled_count)) {
            XELOGI(
                "The guest filled the page table entry for {:08X} it was "
                "handed the fault for ({} pages so far)",
                user_address & ~(kUserPageSize - 1), filled_count);
          }
          return mapped();
        }
      }
    }
    // Nothing the table can map so show the kernel address space there.
    return MapUserPage(window_offset, true) && mapped();
  }
  uint32_t virtual_address = HostToGuestVirtual(host_address);
  BaseHeap* heap = LookupHeap(virtual_address);
  // POSIX views read zero where nothing is committed, so the user mode views,
  // never protected, have nothing to report here.
  if (user_mode || !heap || heap->heap_type() != HeapType::kGuestPhysical) {
    return false;
  }

  // Access violation callbacks from the guest are triggered when the global
  // critical region mutex is locked once.
  //
  // Will be rounded to physical page boundaries internally, so just pass 1 as
  // the length - guranteed not to cross page boundaries also.
  auto physical_heap = static_cast<PhysicalHeap*>(heap);
  return physical_heap->TriggerCallbacks(std::move(global_lock_locked_once),
                                         virtual_address, 1, is_write, false);
}

bool Memory::AccessViolationCallbackThunk(
    global_unique_lock_type global_lock_locked_once, void* context,
    void* host_address, bool is_write, Exception* ex) {
  return reinterpret_cast<Memory*>(context)->AccessViolationCallback(
      std::move(global_lock_locked_once), host_address, is_write, ex);
}

bool Memory::TriggerPhysicalMemoryCallbacks(
    global_unique_lock_type global_lock_locked_once, uint32_t virtual_address,
    uint32_t length, bool is_write, bool unwatch_exact_range, bool unprotect) {
  BaseHeap* heap = LookupHeap(virtual_address);
  if (heap->heap_type() == HeapType::kGuestPhysical) {
    auto physical_heap = static_cast<PhysicalHeap*>(heap);
    return physical_heap->TriggerCallbacks(std::move(global_lock_locked_once),
                                           virtual_address, length, is_write,
                                           unwatch_exact_range, unprotect);
  }
  return false;
}

void* Memory::RegisterPhysicalMemoryInvalidationCallback(
    PhysicalMemoryInvalidationCallback callback, void* callback_context) {
  auto entry = new std::pair<PhysicalMemoryInvalidationCallback, void*>(
      callback, callback_context);
  auto lock = global_critical_region_.Acquire();
  physical_memory_invalidation_callbacks_.push_back(entry);
  return entry;
}

void Memory::UnregisterPhysicalMemoryInvalidationCallback(
    void* callback_handle) {
  auto entry =
      reinterpret_cast<std::pair<PhysicalMemoryInvalidationCallback, void*>*>(
          callback_handle);
  {
    auto lock = global_critical_region_.Acquire();
    auto it = std::find(physical_memory_invalidation_callbacks_.begin(),
                        physical_memory_invalidation_callbacks_.end(), entry);
    assert_true(it != physical_memory_invalidation_callbacks_.end());
    if (it != physical_memory_invalidation_callbacks_.end()) {
      physical_memory_invalidation_callbacks_.erase(it);
    }
  }
  delete entry;
}

void* Memory::RegisterPhysicalMemoryReadCallback(
    PhysicalMemoryReadCallback callback, void* callback_context) {
  auto entry = new std::pair<PhysicalMemoryReadCallback, void*>(
      callback, callback_context);
  auto lock = global_critical_region_.Acquire();
  physical_memory_read_callbacks_.push_back(entry);
  return entry;
}

void Memory::UnregisterPhysicalMemoryReadCallback(void* callback_handle) {
  auto entry = reinterpret_cast<std::pair<PhysicalMemoryReadCallback, void*>*>(
      callback_handle);
  {
    auto lock = global_critical_region_.Acquire();
    auto it = std::find(physical_memory_read_callbacks_.begin(),
                        physical_memory_read_callbacks_.end(), entry);
    assert_true(it != physical_memory_read_callbacks_.end());
    if (it != physical_memory_read_callbacks_.end()) {
      physical_memory_read_callbacks_.erase(it);
    }
  }
  delete entry;
}

void Memory::EnablePhysicalMemoryAccessCallbacks(
    uint32_t physical_address, uint32_t length,
    bool enable_invalidation_notifications, bool enable_data_providers) {
  if (enable_data_providers) {
    // Publish armed bits BEFORE enabling OS read-watch protection so any
    // concurrent write fault that later clears notify_on_read is strictly
    // ordered after MarkArmed (zero TOCTOU window).
    physical_read_watch_armed_.MarkArmed(physical_address, length);
  }
  heaps_.vA0000000.EnableAccessCallbacks(physical_address, length,
                                         enable_invalidation_notifications,
                                         enable_data_providers);
  heaps_.vC0000000.EnableAccessCallbacks(physical_address, length,
                                         enable_invalidation_notifications,
                                         enable_data_providers);
  heaps_.vE0000000.EnableAccessCallbacks(physical_address, length,
                                         enable_invalidation_notifications,
                                         enable_data_providers);
  // TODO(has207): read watches don't reach the user mode views.
  if (enable_invalidation_notifications && user_virtual_membase()) {
    WatchUserWrites(physical_address, length);
  }
}

void Memory::DisarmPhysicalReadWatches(uint32_t physical_address,
                                       uint32_t length) {
  if (!length) {
    return;
  }
  heaps_.vA0000000.DisarmReadWatches(physical_address, length);
  heaps_.vC0000000.DisarmReadWatches(physical_address, length);
  heaps_.vE0000000.DisarmReadWatches(physical_address, length);
  ClearPhysicalReadWatchArmed(physical_address, length);
}

void Memory::SetPhysicalAliasSkipHostProtect(bool skip) {
  heaps_.physical.set_skip_host_protect(skip);
}

uint32_t Memory::SystemHeapAlloc(uint32_t size, uint32_t alignment,
                                 uint32_t system_heap_flags) {
  // TODO(benvanik): lightweight pool.
  bool is_physical = !!(system_heap_flags & kSystemHeapPhysical);
  auto heap = LookupHeapByType(is_physical, 4096);
  uint32_t address;
  if (!heap->AllocSystemHeap(
          size, alignment, kMemoryAllocationReserve | kMemoryAllocationCommit,
          kMemoryProtectRead | kMemoryProtectWrite, false, &address)) {
    return 0;
  }
  Zero(address, size);
  return address;
}

void Memory::SystemHeapFree(uint32_t address, uint32_t* out_region_size) {
  if (!address) {
    return;
  }
  // TODO(benvanik): lightweight pool.
  auto heap = LookupHeap(address);
  heap->Release(address, out_region_size);
}

void Memory::SetUserPageTable(uint32_t descriptor_address) {
  auto global_lock = global_critical_region_.Acquire();
  if (user_page_table_ == descriptor_address) {
    return;
  }
  // Whatever the old table mapped has to go.
  FlushUserPageTable();
  user_page_table_ = 0;
  if (!descriptor_address) {
    return;
  }
  auto heap = LookupHeap(descriptor_address);
  if (!heap ||
      heap->IsRangeUnallocated(descriptor_address, kUserTableKind + 16)) {
    XELOGE(
        "Memory: the user mode page table descriptor at {:08X} is not mapped",
        descriptor_address);
    return;
  }
  // Every segment is driven by the table. The kind only picks the page size.
  std::string kind_text;
  const uint8_t* kinds = TranslateVirtual(descriptor_address) + kUserTableKind;
  for (uint32_t segment = 0; segment < 16; segment++) {
    kind_text += fmt::format("{:02X}", kinds[segment]);
  }
  XELOGI("Memory: user mode page table at {:08X}, segment kinds {}",
         descriptor_address, kind_text);
  user_page_table_ = descriptor_address;
}

uint8_t Memory::UserSegmentKind(uint32_t user_address) {
  return TranslateVirtual(user_page_table_ +
                          kUserTableKind)[user_address >> 28];
}

Memory::UserPageState Memory::TranslateUserPage(uint32_t user_address,
                                                uint32_t* out_physical_address,
                                                uint32_t* out_protection,
                                                uint8_t** out_entry) {
  if (!user_page_table_) {
    return UserPageState::kUnusable;
  }
  const uint8_t kind = UserSegmentKind(user_address);
  uint32_t page_size;
  uint32_t physical_address;
  uint32_t protection;
  if (kind & kUserSegmentLarge) {
    // A 16 MB page sits in the descriptor itself, with no table page.
    page_size = kUserLargePageSize;
    uint8_t* entry_host = TranslateVirtual(user_page_table_ + kUserTableLarge +
                                           (user_address >> 24) * 4);
    if (out_entry) {
      *out_entry = entry_host;
    }
    const uint32_t entry = xe::load_and_swap<uint32_t>(entry_host);
    if (!entry) {
      return UserPageState::kNoEntry;
    }
    physical_address = entry & ~(kUserLargePageSize - 1);
    protection = entry & (kUserEntryProtection | kUserEntryChanged);
  } else {
    // A table page covers 8 MB of a 4 KB segment or 128 MB of a 64 KB one.
    const bool is_small = !(kind & kUserSegmentMedium);
    page_size = is_small ? kUserSmallPageSize : kUserPageSize;
    const uint32_t table = is_small
                               ? kUserTableSmall + (user_address >> 23) * 2
                               : kUserTableMedium + (user_address >> 27) * 2;
    const uint32_t frame =
        xe::load_and_swap<uint16_t>(TranslateVirtual(user_page_table_ + table));
    if (!frame) {
      // The guest has not given this stretch of the segment a table page.
      return UserPageState::kNoTable;
    }
    // A table page is named by a physical address in 8 KB units and holds 2048
    // entries.
    const uint32_t table_address = frame << 13;
    if (table_address >= 0x20000000) {
      return UserPageState::kUnusable;
    }
    uint8_t* entry_host = TranslatePhysical(table_address) +
                          ((user_address >> (is_small ? 12 : 16)) & 0x7FF) * 4;
    if (out_entry) {
      *out_entry = entry_host;
    }
    const uint32_t entry = xe::load_and_swap<uint32_t>(entry_host);
    if (!entry) {
      return UserPageState::kNoEntry;
    }
    physical_address = entry & ~(page_size - 1);
    protection = entry & (kUserEntryProtection | kUserEntryChanged);
  }
  // Outside the physical alias, an entry that names no frame shows the
  // kernel's virtual memory at its address, as IE's user heap needs: nothing
  // gives its entries a frame.
  if (!physical_address && user_address - kUserAliasBase >= kUserAliasSize) {
    BaseHeap* heap = LookupHeap(user_address);
    if (heap && heap->heap_type() != HeapType::kGuestPhysical) {
      physical_address =
          (user_address & ~(page_size - 1)) + kKernelVirtualFrameBias;
    }
  }
  physical_address += user_address & (page_size - 1);
  if (out_protection) {
    *out_protection = protection;
  }
  if (IsKernelVirtualFrame(physical_address)) {
    // A frame the self-map gave a kernel virtual page.
    const uint32_t kernel_address = physical_address - kKernelVirtualFrameBias;
    BaseHeap* heap = LookupHeap(kernel_address);
    if (!heap || heap->IsRangeUnallocated(kernel_address, 1)) {
      return UserPageState::kUnusable;
    }
    *out_physical_address = physical_address;
    return UserPageState::kMapped;
  }
  if (physical_address >= 0x20000000) {
    return UserPageState::kUnusable;
  }
  // An entry is only usable where xenia keeps the memory physically, checked
  // over as much as one view shows.
  const uint32_t window = std::min(page_size, kUserPageSize);
  if (GetPhysicalHeap()->IsRangeUnallocated(physical_address & ~(window - 1),
                                            window)) {
    return UserPageState::kUnusable;
  }
  *out_physical_address = physical_address;
  return UserPageState::kMapped;
}

bool Memory::UserPageBlockIsContiguous(uint32_t page,
                                       uint32_t physical_address) {
  uint32_t block_access = UINT32_MAX;
  for (uint32_t offset = 0; offset < kUserPageSize;
       offset += kUserSmallPageSize) {
    uint32_t entry_address;
    uint32_t protection = 0;
    const UserPageState state =
        TranslateUserPage(page + offset, &entry_address, &protection);
    if (state == UserPageState::kNoEntry || state == UserPageState::kNoTable) {
      // A missing entry has to fault on its own, which takes 4 KB views.
      // Without them one view still shows the entries that are there.
      if (system_page_size_ == kUserSmallPageSize) {
        return false;
      }
      continue;
    }
    if (state != UserPageState::kMapped ||
        entry_address != physical_address + offset) {
      return false;
    }
    // One view also protects all of it alike.
    const uint32_t access = uint32_t(UserEntryAccess(protection));
    if (block_access == UINT32_MAX) {
      block_access = access;
    } else if (access != block_access) {
      return false;
    }
  }
  return true;
}

bool Memory::MapUserPage(uint32_t window_offset, bool allow_fallback) {
  const uint32_t window_page = window_offset & ~(kUserPageSize - 1);
  const uint32_t index = window_page / kUserPageSize;
  const uint64_t bit = uint64_t(1) << (index % 64);
  if (user_page_mapped_[index / 64] & bit) {
    if (!user_page_split_.count(index)) {
      // Another thread faulted on the same page and mapped it first.
      return true;
    }
    // A piece the table had no entry for when the page was split.
    return MapUserPiece(window_offset / kUserSmallPageSize, allow_fallback);
  }
  // Read before translating and again after, so an entry edited meanwhile
  // drops the page at the next flush.
  const uint32_t first_piece = index * kUserSmallPagesPerView;
  uint64_t table_keys[kUserSmallPagesPerView];
  for (uint32_t i = 0; i < kUserSmallPagesPerView; ++i) {
    table_keys[i] = UserPieceTableKey(first_piece + i);
  }
  // Window offsets carry the 0xE0000000 skew. The page table doesn't.
  const uint32_t skew = UserWindowSkew(window_offset);
  const uint32_t user_address = window_offset - skew;
  const uint32_t page = window_page - skew;
  uint64_t file_offset;
  uint32_t physical_address;
  uint32_t protection = 0;
  UserPageState state =
      TranslateUserPage(user_address, &physical_address, &protection);
  if (state == UserPageState::kMapped) {
    // A view shows the whole 64 KB page starting here.
    const uint32_t block_address = physical_address - (user_address - page);
    if (block_address & (kUserPageSize - 1)) {
      // The 0xE0000000 skew puts the view across two of the table's pages.
      state = UserPageState::kUnaligned;
    } else if (!(UserSegmentKind(page) &
                 (kUserSegmentLarge | kUserSegmentMedium)) &&
               !UserPageBlockIsContiguous(page, block_address)) {
      // One view can't show 4 KB entries that aren't physically contiguous.
      state = UserPageState::kScattered;
    } else if (IsKernelVirtualFrame(block_address)) {
      file_offset =
          KernelViewFileOffset(block_address - kKernelVirtualFrameBias);
      if (file_offset == UINT64_MAX) {
        state = UserPageState::kUnusable;
      }
    } else {
      file_offset = 0x100000000ull + block_address;
    }
  }
  if (state == UserPageState::kUnaligned ||
      state == UserPageState::kScattered) {
    if (SplitUserPage(index)) {
      return MapUserPiece(window_offset / kUserSmallPageSize, allow_fallback);
    }
  } else if (allow_fallback && state != UserPageState::kMapped) {
    // Showing the kernel address space over the whole page would hide the
    // entries the table does have.
    for (uint32_t offset = 0; offset < kUserPageSize;
         offset += kUserSmallPageSize) {
      const uint32_t piece_offset = window_page + offset;
      uint32_t unused_physical_address;
      if (TranslateUserPage(piece_offset - UserWindowSkew(piece_offset),
                            &unused_physical_address) ==
          UserPageState::kMapped) {
        if (SplitUserPage(index)) {
          return MapUserPiece(window_offset / kUserSmallPageSize, true);
        }
        break;
      }
    }
  }
  if (state != UserPageState::kMapped) {
    if (!allow_fallback) {
      return false;
    }
    // The kernel address space at the window offset, skew included.
    file_offset = UserViewFileOffset(window_page);
    if (file_offset == UINT64_MAX) {
      return false;
    }
    static uint32_t unmapped_count = 0;
    if (xe::is_pow2(++unmapped_count)) {
      XELOGW(
          "The user mode page table {} {:08X}, so it shows the same memory as "
          "the kernel address space ({} pages so far)",
          state == UserPageState::kNoEntry     ? "was given no entry for"
          : state == UserPageState::kNoTable   ? "has no table page covering"
          : state == UserPageState::kScattered ? "scatters the 4 KB pages of"
          : state == UserPageState::kUnaligned
              ? "can't align a view with"
              : "names memory xenia can't map for",
          page, unmapped_count);
    }
  }
  // Committed with no access, then protected to what the entry and write
  // watches allow.
  uint64_t view_file_offset = 0;
  const xe::memory::FileMappingHandle view_handle =
      ResolveMappingHandleAndOffset(file_offset, &view_file_offset);
  auto view = reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
      view_handle, user_virtual_membase() + window_page, kUserPageSize,
      kUserViewMapAccess,
      view_file_offset & ~uint64_t(system_allocation_granularity_ - 1)));
  if (!view) {
    XELOGE("Memory: unable to show user mode page {:08X}", page);
    return false;
  }
  // The mapping is SEC_RESERVE, so an uncommitted page faults regardless.
  if (!xe::memory::AllocFixed(view, kUserPageSize,
                              xe::memory::AllocationType::kCommit,
                              xe::memory::PageAccess::kNoAccess)) {
    XELOGE("Memory: unable to commit user mode page {:08X}", page);
    xe::memory::UnmapFileView(view_handle, view, kUserPageSize);
    return false;
  }
  user_page_mapped_[index / 64] |= bit;
  std::fill_n(user_piece_access_.begin() + first_piece, kUserSmallPagesPerView,
              uint8_t(state == UserPageState::kMapped
                          ? UserEntryAccess(protection)
                          : xe::memory::PageAccess::kReadWrite));
  TrackUserPieces(first_piece, kUserSmallPagesPerView,
                  file_offset & ~uint64_t(system_allocation_granularity_ - 1));
  if (state == UserPageState::kMapped) {
    for (uint32_t i = 0; i < kUserSmallPagesPerView; ++i) {
      TrackUserPieceChange(first_piece + i, page + i * kUserSmallPageSize);
    }
  }
  for (uint32_t i = 0; i < kUserSmallPagesPerView; ++i) {
    user_piece_table_key_[first_piece + i] =
        UserPieceTableKey(first_piece + i) == table_keys[i] ? table_keys[i]
                                                            : UINT64_MAX;
  }
  ProtectUserPieces(first_piece, kUserSmallPagesPerView);
  return true;
}

bool Memory::SplitUserPage(uint32_t index) {
  // 4 KB views need 4 KB host pages.
  if (system_page_size_ != kUserSmallPageSize) {
    return false;
  }
  if (!xe::memory::ReserveFileViewPages(
          user_virtual_membase() + size_t(index) * kUserPageSize,
          kUserPageSize)) {
    static bool reported = false;
    if (!reported) {
      reported = true;
      XELOGE("Memory: unable to map a user mode page in 4 KB views");
    }
    return false;
  }
  user_page_mapped_[index / 64] |= uint64_t(1) << (index % 64);
  user_page_split_[index] = 0;
  // Under the global lock so a plain counter is fine.
  static uint32_t split_count = 0;
  if (xe::is_pow2(++split_count)) {
    XELOGI(
        "Memory: user mode page {:08X} shows its entries in 4 KB views ({} "
        "pages so far)",
        index * kUserPageSize, split_count);
  }
  for (uint32_t piece = index * kUserSmallPagesPerView;
       piece < (index + 1) * kUserSmallPagesPerView; ++piece) {
    MapUserPiece(piece, false);
  }
  return true;
}

bool Memory::MapUserPiece(uint32_t piece, bool allow_fallback) {
  uint16_t& pieces = user_page_split_[piece / kUserSmallPagesPerView];
  const auto bit =
      static_cast<uint16_t>(1u << (piece % kUserSmallPagesPerView));
  if (pieces & bit) {
    return true;
  }
  const uint32_t window_offset = piece * kUserSmallPageSize;
  const uint32_t user_address = window_offset - UserWindowSkew(window_offset);
  // Read before translating and again after, as in MapUserPage.
  const uint64_t table_key = UserPieceTableKey(piece);
  uint32_t physical_address;
  uint32_t protection = 0;
  const UserPageState state =
      TranslateUserPage(user_address, &physical_address, &protection);
  uint64_t file_offset = UINT64_MAX;
  if (state == UserPageState::kMapped) {
    file_offset =
        IsKernelVirtualFrame(physical_address)
            ? KernelViewFileOffset(physical_address - kKernelVirtualFrameBias)
            : 0x100000000ull + physical_address;
  }
  const bool from_entry = file_offset != UINT64_MAX;
  const auto access = from_entry ? UserEntryAccess(protection)
                                 : xe::memory::PageAccess::kReadWrite;
  if (!from_entry) {
    if (!allow_fallback) {
      return false;
    }
    // The kernel address space at the window offset, skew included, where
    // MapUserPage's view of the whole page would show it.
    const uint32_t window_page = window_offset & ~(kUserPageSize - 1);
    file_offset = UserViewFileOffset(window_page);
    if (file_offset == UINT64_MAX) {
      return false;
    }
    file_offset =
        (file_offset & ~uint64_t(system_allocation_granularity_ - 1)) +
        (window_offset - window_page);
    static uint32_t unmapped_count = 0;
    if (xe::is_pow2(++unmapped_count)) {
      XELOGW(
          "The user mode page table has no usable entry for {:08X}, so that 4 "
          "KB shows the same memory as the kernel address space ({} pieces so "
          "far)",
          user_address, unmapped_count);
    }
  }
  uint64_t piece_file_offset = 0;
  const xe::memory::FileMappingHandle piece_handle =
      ResolveMappingHandleAndOffset(file_offset, &piece_file_offset);
  auto view = reinterpret_cast<uint8_t*>(xe::memory::MapFileViewPages(
      piece_handle, user_virtual_membase() + window_offset, kUserSmallPageSize,
      kUserViewMapAccess, piece_file_offset));
  if (!view) {
    XELOGE("Memory: unable to show user mode address {:08X}", user_address);
    return false;
  }
  if (!xe::memory::AllocFixed(view, kUserSmallPageSize,
                              xe::memory::AllocationType::kCommit,
                              xe::memory::PageAccess::kNoAccess)) {
    XELOGE("Memory: unable to commit user mode address {:08X}", user_address);
    xe::memory::ReleaseFileViewPages(piece_handle, view, kUserSmallPageSize);
    return false;
  }
  pieces |= bit;
  user_piece_access_[piece] = uint8_t(access);
  TrackUserPieces(piece, 1, file_offset);
  if (from_entry) {
    TrackUserPieceChange(piece, user_address);
  }
  user_piece_table_key_[piece] =
      UserPieceTableKey(piece) == table_key ? table_key : UINT64_MAX;
  ProtectUserPieces(piece, 1);
  return true;
}

void Memory::TrackUserPieces(uint32_t first_piece, uint32_t count,
                             uint64_t file_offset) {
  // Physical memory sits 4 GB into the mapping.
  if (file_offset < 0x100000000ull ||
      file_offset - 0x100000000ull >= 0x20000000ull) {
    return;
  }
  const uint32_t first_page =
      uint32_t((file_offset - 0x100000000ull) / kUserSmallPageSize);
  for (uint32_t i = 0; i < count && first_page + i < kPhysicalSmallPageCount;
       ++i) {
    const uint32_t physical_page = first_page + i;
    user_piece_physical_[first_piece + i] = physical_page;
    user_block_pieces_[physical_page / kUserSmallPagesPerView].push_back(
        first_piece + i);
  }
}

xe::memory::PageAccess Memory::UserEntryAccess(uint32_t protection) const {
  // Protecting 4 KB needs 4 KB host pages.
  if (system_page_size_ != kUserSmallPageSize) {
    return xe::memory::PageAccess::kReadWrite;
  }
  // With the user key PP 00 allows nothing, 01 and 11 reads, 10 both.
  switch (protection & kUserEntryProtection) {
    case 0:
      return xe::memory::PageAccess::kNoAccess;
    case 2:
      return xe::memory::PageAccess::kReadWrite;
    default:
      return xe::memory::PageAccess::kReadOnly;
  }
}

xe::memory::PageAccess Memory::UserPieceAccess(uint32_t piece) const {
  const auto entry_access = xe::memory::PageAccess(user_piece_access_[piece]);
  if (entry_access == xe::memory::PageAccess::kNoAccess) {
    return entry_access;
  }
  const uint32_t physical_page = user_piece_physical_[piece];
  const bool watched =
      physical_page != kUserNoPage && (user_write_watched_[physical_page / 64] &
                                       (uint64_t(1) << (physical_page % 64)));
  const bool unchanged =
      (user_piece_unchanged_[piece / 64] & (uint64_t(1) << (piece % 64))) != 0;
  return watched || unchanged ? xe::memory::PageAccess::kReadOnly
                              : entry_access;
}

void Memory::ProtectUserPieces(uint32_t first_piece, uint32_t count) {
  // Protect each run of pieces alike with one call.
  // TODO(has207): on Linux every protected run is a separate VMA, which can
  // approach vm.max_map_count when many views are mapped.
  uint8_t* user_membase = user_virtual_membase();
  for (uint32_t i = 0; i < count;) {
    const auto access = UserPieceAccess(first_piece + i);
    uint32_t end = i + 1;
    while (end < count && UserPieceAccess(first_piece + end) == access) {
      ++end;
    }
    xe::memory::Protect(
        user_membase + size_t(first_piece + i) * kUserSmallPageSize,
        size_t(end - i) * kUserSmallPageSize, access, nullptr);
    i = end;
  }
}

void Memory::WatchUserWrites(uint32_t physical_address, uint32_t length) {
  if (!user_write_watches_ || !length || physical_address >= 0x20000000) {
    return;
  }
  length = std::min(length, 0x20000000 - physical_address);
  auto global_lock = global_critical_region_.Acquire();
  uint8_t* user_membase = user_virtual_membase();
  const uint32_t page_last =
      (physical_address + length - 1) / kUserSmallPageSize;
  for (uint32_t physical_page = physical_address / kUserSmallPageSize;
       physical_page <= page_last; ++physical_page) {
    uint64_t& word = user_write_watched_[physical_page / 64];
    const uint64_t bit = uint64_t(1) << (physical_page % 64);
    if (word & bit) {
      continue;
    }
    word |= bit;
    ForEachUserPieceShowing(physical_page, [&](uint32_t piece) {
      xe::memory::Protect(user_membase + size_t(piece) * kUserSmallPageSize,
                          kUserSmallPageSize, UserPieceAccess(piece), nullptr);
    });
  }
}

bool Memory::TriggerUserWriteWatch(uint32_t window_offset) {
  const uint32_t physical_page =
      user_piece_physical_[window_offset / kUserSmallPageSize];
  if (physical_page == kUserNoPage) {
    return false;
  }
  uint64_t& word = user_write_watched_[physical_page / 64];
  const uint64_t bit = uint64_t(1) << (physical_page % 64);
  if (!(word & bit)) {
    return false;
  }
  word &= ~bit;
  uint8_t* user_membase = user_virtual_membase();
  ForEachUserPieceShowing(physical_page, [&](uint32_t piece) {
    xe::memory::Protect(user_membase + size_t(piece) * kUserSmallPageSize,
                        kUserSmallPageSize, UserPieceAccess(piece), nullptr);
  });
  for (auto callback : physical_memory_invalidation_callbacks_) {
    callback->first(callback->second, physical_page * kUserSmallPageSize,
                    kUserSmallPageSize, true);
  }
  return true;
}

void Memory::SetUserEntryChanged(uint8_t* entry) {
  // The guest edits its entries without the lock, so only the bit is touched.
  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(entry))
      .fetch_or(xe::byte_swap(kUserEntryChanged), std::memory_order_relaxed);
}

void Memory::TrackUserPieceChange(uint32_t piece, uint32_t user_address) {
  uint32_t physical_address;
  uint32_t protection = 0;
  uint8_t* entry = nullptr;
  uint64_t& word = user_piece_unchanged_[piece / 64];
  const uint64_t bit = uint64_t(1) << (piece % 64);
  word &= ~bit;
  // Only an entry that lets user mode write (PP 10) waits for a write.
  if (TranslateUserPage(user_address, &physical_address, &protection, &entry) !=
          UserPageState::kMapped ||
      (protection & kUserEntryProtection) != 2 ||
      (protection & kUserEntryChanged)) {
    return;
  }
  if (system_page_size_ != kUserSmallPageSize) {
    // Without 4 KB protection the write can't be caught, so the entry counts
    // as changed as soon as user mode can reach it.
    SetUserEntryChanged(entry);
    return;
  }
  word |= bit;
}

bool Memory::MarkUserPieceChanged(uint32_t window_offset) {
  const uint32_t piece = window_offset / kUserSmallPageSize;
  if (!(user_piece_unchanged_[piece / 64] & (uint64_t(1) << (piece % 64)))) {
    return false;
  }
  const uint32_t user_address = window_offset - UserWindowSkew(window_offset);
  uint32_t physical_address;
  uint8_t* entry = nullptr;
  if (TranslateUserPage(user_address, &physical_address, nullptr, &entry) ==
      UserPageState::kMapped) {
    SetUserEntryChanged(entry);
    // Under the global lock, so a plain counter is fine.
    static uint32_t changed_count = 0;
    if (xe::is_pow2(++changed_count)) {
      XELOGI(
          "Memory: user mode wrote {:08X}, so its page table entry is marked "
          "changed ({} so far)",
          user_address, changed_count);
    }
  }
  // The other pieces of the view that the same entry maps can be written now
  // too.
  const uint32_t first_piece = piece & ~(kUserSmallPagesPerView - 1);
  uint32_t written = 0;
  for (uint32_t i = 0; i < kUserSmallPagesPerView; ++i) {
    const uint32_t other = first_piece + i;
    uint64_t& word = user_piece_unchanged_[other / 64];
    const uint64_t bit = uint64_t(1) << (other % 64);
    if (!(word & bit)) {
      continue;
    }
    if (other != piece) {
      const uint32_t other_offset = other * kUserSmallPageSize;
      uint8_t* other_entry = nullptr;
      TranslateUserPage(other_offset - UserWindowSkew(other_offset),
                        &physical_address, nullptr, &other_entry);
      if (other_entry != entry) {
        continue;
      }
    }
    word &= ~bit;
    written |= uint32_t(1) << i;
    // The bit was set here, so a guest clearing it is seen as a change.
    user_piece_table_key_[other] |= kUserEntryChanged;
  }
  // The pieces of a split page are separate views, and one protect can't span
  // two.
  const bool split =
      user_page_split_.count(first_piece / kUserSmallPagesPerView) != 0;
  uint8_t* user_membase = user_virtual_membase();
  for (uint32_t i = 0; i < kUserSmallPagesPerView;) {
    if (!(written & (uint32_t(1) << i))) {
      ++i;
      continue;
    }
    const auto access = UserPieceAccess(first_piece + i);
    uint32_t end = i + 1;
    while (!split && end < kUserSmallPagesPerView &&
           (written & (uint32_t(1) << end)) &&
           UserPieceAccess(first_piece + end) == access) {
      ++end;
    }
    xe::memory::Protect(
        user_membase + size_t(first_piece + i) * kUserSmallPageSize,
        size_t(end - i) * kUserSmallPageSize, access, nullptr);
    i = end;
  }
  return true;
}

void Memory::ReleaseUserPage(uint32_t index) {
  uint8_t* view = user_virtual_membase() + size_t(index) * kUserPageSize;
  if (user_page_split_.erase(index)) {
    xe::memory::ReleaseFileViewPages(mapping_, view, kUserPageSize);
  } else {
    xe::memory::UnmapFileView(mapping_, view, kUserPageSize);
  }
  user_page_mapped_[index / 64] &= ~(uint64_t(1) << (index % 64));
  for (uint32_t piece = index * kUserSmallPagesPerView;
       piece < (index + 1) * kUserSmallPagesPerView; ++piece) {
    user_piece_access_[piece] = uint8_t(xe::memory::PageAccess::kReadWrite);
    user_piece_unchanged_[piece / 64] &= ~(uint64_t(1) << (piece % 64));
    const uint32_t physical_page = user_piece_physical_[piece];
    if (physical_page == kUserNoPage) {
      continue;
    }
    auto& shown_by = user_block_pieces_[physical_page / kUserSmallPagesPerView];
    shown_by.erase(std::find(shown_by.begin(), shown_by.end(), piece));
    user_piece_physical_[piece] = kUserNoPage;
  }
}

void Memory::FlushUserPageTable() {
  auto global_lock = global_critical_region_.Acquire();
  for (size_t word = 0; word < user_page_mapped_.size(); word++) {
    uint64_t bits = user_page_mapped_[word];
    uint32_t page_in_word;
    while (xe::bit_scan_forward(bits, &page_in_word)) {
      bits &= bits - 1;
      ReleaseUserPage(uint32_t(word * 64 + page_in_word));
    }
  }
}

uint64_t Memory::UserPieceTableKey(uint32_t piece) {
  if (!user_page_table_) {
    return 0;
  }
  const uint32_t window_offset = piece * kUserSmallPageSize;
  const uint32_t user_address = window_offset - UserWindowSkew(window_offset);
  const uint8_t kind = UserSegmentKind(user_address);
  const uint64_t kind_bits = uint64_t(kind) << 56;
  if (kind & kUserSegmentLarge) {
    return kind_bits |
           xe::load_and_swap<uint32_t>(TranslateVirtual(
               user_page_table_ + kUserTableLarge + (user_address >> 24) * 4));
  }
  const bool is_small = !(kind & kUserSegmentMedium);
  const uint32_t table = is_small ? kUserTableSmall + (user_address >> 23) * 2
                                  : kUserTableMedium + (user_address >> 27) * 2;
  const uint32_t frame =
      xe::load_and_swap<uint16_t>(TranslateVirtual(user_page_table_ + table));
  const uint32_t table_address = frame << 13;
  if (!frame || table_address >= 0x20000000) {
    return kind_bits | (uint64_t(frame) << 32);
  }
  return kind_bits | (uint64_t(frame) << 32) |
         xe::load_and_swap<uint32_t>(
             TranslatePhysical(table_address) +
             ((user_address >> (is_small ? 12 : 16)) & 0x7FF) * 4);
}

void Memory::FlushChangedUserPages() {
  auto global_lock = global_critical_region_.Acquire();
  if (user_page_mapped_.empty()) {
    return;
  }
  // TODO(has207): keys only cover the table, so a page keeps what it showed
  // when xenia later allocates or frees the physical memory its entry names.
  uint32_t kept = 0;
  uint32_t dropped = 0;
  for (size_t word = 0; word < user_page_mapped_.size(); word++) {
    uint64_t bits = user_page_mapped_[word];
    uint32_t page_in_word;
    while (xe::bit_scan_forward(bits, &page_in_word)) {
      bits &= bits - 1;
      const uint32_t index = uint32_t(word * 64 + page_in_word);
      auto split = user_page_split_.find(index);
      const uint32_t shown = split != user_page_split_.end()
                                 ? split->second
                                 : (1u << kUserSmallPagesPerView) - 1;
      bool changed = false;
      for (uint32_t i = 0; i < kUserSmallPagesPerView && !changed; ++i) {
        if (!(shown & (1u << i))) {
          continue;
        }
        const uint32_t piece = index * kUserSmallPagesPerView + i;
        const uint64_t then = user_piece_table_key_[piece];
        const uint64_t now = UserPieceTableKey(piece);
        // Setting the changed bit, as the first write does, leaves the
        // translation alone. Clearing it has to make the next write fault.
        changed =
            now != then && (then & kUserEntryChanged || !(then & UINT32_MAX) ||
                            now != (then | kUserEntryChanged));
      }
      if (changed) {
        ReleaseUserPage(index);
        ++dropped;
      } else {
        ++kept;
      }
    }
  }
  // Under the global lock, so plain counters are fine.
  static uint32_t flush_count = 0;
  static uint64_t kept_total = 0;
  static uint64_t dropped_total = 0;
  kept_total += kept;
  dropped_total += dropped;
  if (xe::is_pow2(++flush_count)) {
    XELOGI(
        "Memory: {} user mode TB flushes kept {} mapped pages whose entries "
        "were unchanged and dropped {}",
        flush_count, kept_total, dropped_total);
  }
}

bool Memory::EnableUserModeViews() {
  auto global_lock = global_critical_region_.Acquire();
  if (user_virtual_membase()) {
    return true;
  }
  user_page_mapped_.assign(kUserPageCount / 64, 0);
  user_piece_physical_.assign(kUserPageCount * kUserSmallPagesPerView,
                              kUserNoPage);
  user_piece_access_.assign(kUserPageCount * kUserSmallPagesPerView,
                            uint8_t(xe::memory::PageAccess::kReadWrite));
  user_piece_table_key_.assign(kUserPageCount * kUserSmallPagesPerView,
                               UINT64_MAX);
  user_piece_unchanged_.assign(kUserPageCount * kUserSmallPagesPerView / 64, 0);
  user_block_pieces_.assign(kPhysicalSmallPageCount / kUserSmallPagesPerView,
                            {});
  // Protecting 4 KB needs 4 KB host pages.
  user_write_watches_ = system_page_size_ == kUserSmallPageSize;
  // Watches made before now aren't known per page. Every page starts watched
  // and its first write through user mode reports it once.
  user_write_watched_.assign(kPhysicalSmallPageCount / 64,
                             user_write_watches_ ? ~uint64_t(0) : 0);
  const uint64_t layout_end = reinterpret_cast<uint64_t>(physical_membase_) +
                              0x20000000ull + system_allocation_granularity_;
  // Low 32 bits clear like the kernel membase, which the JIT may rely on.
  for (uint64_t base = xe::round_up(layout_end, 1ull << 32);
       base < (1ull << 47); base += 1ull << 32) {
    if (ClaimUserWindow(reinterpret_cast<uint8_t*>(base))) {
      user_virtual_membase_.store(reinterpret_cast<uint8_t*>(base),
                                  std::memory_order_relaxed);
      break;
    }
  }
  if (!user_virtual_membase()) {
    XELOGE("Memory: unable to map the user mode address space");
    return false;
  }
  mmio_handler_->SetUserMembase(user_virtual_membase());
  XELOGI("Memory: user mode virtual membase {}",
         static_cast<void*>(user_virtual_membase()));
  return true;
}

void Memory::DumpMap() {
  XELOGE("==================================================================");
  XELOGE("Memory Dump");
  XELOGE("==================================================================");
  XELOGE("               System Page Size: {0} ({0:08X})", system_page_size_);
  XELOGE("  System Allocation Granularity: {0} ({0:08X})",
         system_allocation_granularity_);
  XELOGE("                Virtual Membase: {}",
         static_cast<void*>(virtual_membase_));
  XELOGE("               Physical Membase: {}",
         static_cast<void*>(physical_membase_));
  XELOGE("");
  XELOGE("------------------------------------------------------------------");
  XELOGE("Virtual Heaps");
  XELOGE("------------------------------------------------------------------");
  XELOGE("");
  heaps_.v00000000.DumpMap();
  heaps_.v40000000.DumpMap();
  heaps_.v80000000.DumpMap();
  heaps_.v90000000.DumpMap();
  XELOGE("");
  XELOGE("------------------------------------------------------------------");
  XELOGE("Physical Heaps");
  XELOGE("------------------------------------------------------------------");
  XELOGE("");
  heaps_.physical.DumpMap();
  heaps_.vA0000000.DumpMap();
  heaps_.vC0000000.DumpMap();
  heaps_.vE0000000.DumpMap();
  XELOGE("");
}

bool Memory::Save(ByteStream* stream) {
  XELOGD("Serializing memory...");
  if (!heaps_.v00000000.Save(stream) || !heaps_.v40000000.Save(stream) ||
      !heaps_.v80000000.Save(stream) || !heaps_.v90000000.Save(stream) ||
      !heaps_.physical.Save(stream) ||
      !heaps_.vA0000000.SavePageTable(stream) ||
      !heaps_.vC0000000.SavePageTable(stream) ||
      !heaps_.vE0000000.SavePageTable(stream)) {
    return false;
  }
  stream->Write<uint32_t>(user_page_table_);
  return true;
}

bool Memory::Restore(ByteStream* stream) {
  XELOGD("Restoring memory...");
  FlushUserPageTable();
  // The three guest aliases own the write watches; physical is their backing
  // VirtualHeap and has no watch flags of its own.
  heaps_.vA0000000.ResetWriteWatches();
  heaps_.vC0000000.ResetWriteWatches();
  heaps_.vE0000000.ResetWriteWatches();
  // Clear the lock-free physical read-watch bitmap after disarming every
  // physical view so resolve read-watch tracking re-arms cleanly instead of
  // seeing stale armed bits after restore (#163).
  physical_read_watch_armed_.ClearAll();

  if (!heaps_.v00000000.Restore(stream) || !heaps_.v40000000.Restore(stream) ||
      !heaps_.v80000000.Restore(stream) || !heaps_.v90000000.Restore(stream) ||
      !heaps_.physical.Restore(stream) ||
      !heaps_.vA0000000.RestorePageTable(stream) ||
      !heaps_.vC0000000.RestorePageTable(stream) ||
      !heaps_.vE0000000.RestorePageTable(stream)) {
    return false;
  }

  const uint32_t saved_user_page_table = stream->Read<uint32_t>();
  user_page_table_ = 0;
  if (saved_user_page_table) {
    SetUserPageTable(saved_user_page_table);
  }
  if (!user_write_watched_.empty()) {
    std::fill(user_write_watched_.begin(), user_write_watched_.end(),
              user_write_watches_ ? ~uint64_t(0) : 0);
  }

  return true;
}

uint32_t FromPageAccess(xe::memory::PageAccess protect) {
  switch (protect) {
    case memory::PageAccess::kNoAccess:
      return kMemoryProtectNoAccess;
    case memory::PageAccess::kReadOnly:
      return kMemoryProtectRead;
    case memory::PageAccess::kReadWrite:
      return kMemoryProtectRead | kMemoryProtectWrite;
    case memory::PageAccess::kExecuteReadOnly:
      // Guest memory cannot be executable - this should never happen :)
      assert_always();
      return kMemoryProtectRead;
    case memory::PageAccess::kExecuteReadWrite:
      // Guest memory cannot be executable - this should never happen :)
      assert_always();
      return kMemoryProtectRead | kMemoryProtectWrite;
  }

  return kMemoryProtectNoAccess;
}

BaseHeap::BaseHeap()
    : membase_(nullptr), heap_base_(0), heap_size_(0), page_size_(0) {}

BaseHeap::~BaseHeap() = default;

void BaseHeap::Initialize(Memory* memory, uint8_t* membase, HeapType heap_type,
                          uint32_t heap_base, uint32_t heap_size,
                          uint32_t page_size, uint32_t host_address_offset) {
  memory_ = memory;
  membase_ = membase;
  heap_type_ = heap_type;
  heap_base_ = heap_base;
  heap_size_ = heap_size;
  page_size_ = page_size;
  xenia_assert(xe::is_pow2(page_size_));
  page_size_shift_ = xe::log2_floor(page_size_);
  host_address_offset_ = host_address_offset;
  page_table_.resize(heap_size / page_size);
  unreserved_page_count_ = uint32_t(page_table_.size());

  // Initialize free block tracker with a single block covering the entire heap.
  free_blocks_.clear();
  free_blocks_[0] = uint32_t(page_table_.size());
}

void BaseHeap::Dispose() {
  // Walk table and release all regions.
  for (uint32_t page_number = 0; page_number < page_table_.size();
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    if (page_entry.state) {
      xe::memory::DeallocFixed(TranslateRelative(page_number * page_size_),
                               page_entry.region_page_count * page_size_,
                               xe::memory::DeallocationType::kRelease);
      page_number += page_entry.region_page_count;
    }
  }
  free_blocks_.clear();
}

void BaseHeap::DumpMap() {
  auto global_lock = global_critical_region_.Acquire();
  XELOGE("------------------------------------------------------------------");
  XELOGE("Heap: {:08X}-{:08X}", heap_base_, heap_base_ + (heap_size_ - 1));
  XELOGE("------------------------------------------------------------------");
  XELOGE("            Heap Base: {:08X}", heap_base_);
  XELOGE("            Heap Size: {0} ({0:08X})", heap_size_);
  XELOGE("            Page Size: {0} ({0:08X})", page_size_);
  XELOGE("           Page Count: {}", page_table_.size());
  XELOGE("  Host Address Offset: {0} ({0:08X})", host_address_offset_);
  bool is_empty_span = false;
  uint32_t empty_span_start = 0;
  for (uint32_t i = 0; i < uint32_t(page_table_.size()); ++i) {
    auto& page = page_table_[i];
    if (!page.state) {
      if (!is_empty_span) {
        is_empty_span = true;
        empty_span_start = i;
      }
      continue;
    }
    if (is_empty_span) {
      XELOGE("  {:08X}-{:08X} {:6d}p {:10d}b unreserved",
             heap_base_ + empty_span_start * page_size_,
             heap_base_ + i * page_size_, i - empty_span_start,
             (i - empty_span_start) * page_size_);
      is_empty_span = false;
    }
    const char* state_name = "   ";
    if (page.state & kMemoryAllocationCommit) {
      state_name = "COM";
    } else if (page.state & kMemoryAllocationReserve) {
      state_name = "RES";
    }
    char access_r = (page.current_protect & kMemoryProtectRead) ? 'R' : ' ';
    char access_w = IsWritableProtect(page.current_protect) ? 'W' : ' ';
    XELOGE("  {:08X}-{:08X} {:6d}p {:10d}b {} {}{}",
           heap_base_ + i * page_size_,
           heap_base_ + (i + page.region_page_count) * page_size_,
           page.region_page_count, page.region_page_count * page_size_,
           state_name, access_r, access_w);
    i += page.region_page_count - 1;
  }
  if (is_empty_span) {
    XELOGE("  {:08X}-{:08X} - {} unreserved pages)",
           heap_base_ + empty_span_start * page_size_,
           heap_base_ + (heap_size_ - 1),
           page_table_.size() - empty_span_start);
  }
}

namespace {
constexpr uint32_t kHeapLz4Magic = make_fourcc('H', 'P', 'L', '4');
constexpr uint32_t kHeapPageTableMagic = make_fourcc('H', 'P', 'T', '4');
constexpr uint32_t kMaxHeapLz4ChunkBytes = 4u * 1024u * 1024u;

void WriteLz4Blob(ByteStream* stream, const void* src, size_t raw_bytes,
                  std::vector<char>& scratch) {
  if (raw_bytes == 0) {
    stream->Write<uint32_t>(0);
    return;
  }
  const int raw_int = static_cast<int>(raw_bytes);
  const int max_comp = LZ4_compressBound(raw_int);
  if (scratch.size() < static_cast<size_t>(max_comp)) {
    scratch.resize(static_cast<size_t>(max_comp));
  }
  const int comp_size = LZ4_compress_default(
      reinterpret_cast<const char*>(src), scratch.data(), raw_int, max_comp);
  if (comp_size > 0 && static_cast<size_t>(comp_size) < raw_bytes) {
    stream->Write<uint32_t>(static_cast<uint32_t>(comp_size));
    stream->Write(scratch.data(), static_cast<size_t>(comp_size));
  } else {
    stream->Write<uint32_t>(0);  // raw fallback
    stream->Write(src, raw_bytes);
  }
}

bool ReadLz4Blob(ByteStream* stream, void* dst, size_t raw_bytes,
                 std::vector<char>& scratch) {
  const uint32_t comp_size = stream->Read<uint32_t>();
  if (stream->has_error()) {
    return false;
  }
  if (raw_bytes == 0) {
    return comp_size == 0;
  }
  if (comp_size == 0) {
    if (raw_bytes > stream->remaining()) {
      stream->set_error();
      return false;
    }
    stream->Read(dst, raw_bytes);
    return stream->ok();
  }
  if (comp_size > stream->remaining() || comp_size >= raw_bytes) {
    stream->set_error();
    return false;
  }
  if (scratch.size() < comp_size) {
    scratch.resize(comp_size);
  }
  stream->Read(scratch.data(), comp_size);
  if (stream->has_error()) {
    return false;
  }
  const int decoded = LZ4_decompress_safe(
      scratch.data(), reinterpret_cast<char*>(dst), static_cast<int>(comp_size),
      static_cast<int>(raw_bytes));
  return decoded == static_cast<int>(raw_bytes);
}
}  // namespace

void BaseHeap::ReapplyHostProtectForGuestRange(uint32_t start_page,
                                               uint32_t page_count) {
  if (skip_host_protect_ || !page_count) {
    return;
  }
  const uint32_t sys_page_size = uint32_t(xe::memory::page_size());
  const uint32_t total_pages = uint32_t(page_table_.size());
  uint64_t host_start_offset = 0;
  uint64_t host_end_offset = 0;
  if (!ComputeHostProtectSpan(start_page, page_count, total_pages,
                              page_size_shift_, host_address_offset_,
                              sys_page_size, host_start_offset,
                              host_end_offset)) {
    return;
  }

  auto host_page_access = [&](uint64_t host_off) -> memory::PageAccess {
    const uint32_t g_begin =
        host_off > host_address_offset_
            ? static_cast<uint32_t>((host_off - host_address_offset_) >>
                                    page_size_shift_)
            : 0u;
    const uint64_t host_page_last = host_off + uint64_t(sys_page_size) - 1u;
    const uint32_t g_end_raw =
        host_page_last >= host_address_offset_
            ? static_cast<uint32_t>(
                  ((host_page_last - host_address_offset_) >>
                   page_size_shift_) +
                  1u)
            : 0u;
    const uint32_t g_end = std::min(total_pages, g_end_raw);
    memory::PageAccess eff = memory::PageAccess::kNoAccess;
    for (uint32_t gp = g_begin; gp < g_end; ++gp) {
      if (!(page_table_[gp].state & kMemoryAllocationCommit)) {
        continue;
      }
      const uint32_t prot = page_table_[gp].current_protect;
      if (IsWritableProtect(prot) && (prot & kMemoryProtectRead)) {
        return memory::PageAccess::kReadWrite;
      }
      if (prot & kMemoryProtectRead) {
        eff = memory::PageAccess::kReadOnly;
      }
    }
    return eff;
  };

  uint64_t run_off = UINT64_MAX;
  memory::PageAccess run_acc = memory::PageAccess::kNoAccess;
  for (uint64_t off = host_start_offset; off < host_end_offset;
       off += sys_page_size) {
    const memory::PageAccess acc = host_page_access(off);
    if (run_off == UINT64_MAX) {
      run_off = off;
      run_acc = acc;
    } else if (acc != run_acc) {
      xe::memory::Protect(membase_ + heap_base_ + run_off,
                          static_cast<size_t>(off - run_off), run_acc, nullptr);
      run_off = off;
      run_acc = acc;
    }
  }
  if (run_off != UINT64_MAX) {
    xe::memory::Protect(membase_ + heap_base_ + run_off,
                        static_cast<size_t>(host_end_offset - run_off), run_acc,
                        nullptr);
  }
}

bool BaseHeap::SavePageTable(ByteStream* stream) {
  stream->Write<uint32_t>(kHeapPageTableMagic);
  const uint32_t page_count = uint32_t(page_table_.size());
  stream->Write<uint32_t>(page_count);
  std::vector<uint64_t> raw_qwords(page_count);
  for (uint32_t i = 0; i < page_count; ++i) {
    raw_qwords[i] = page_table_[i].qword;
  }
  std::vector<char> scratch;
  WriteLz4Blob(stream, raw_qwords.data(), page_count * sizeof(uint64_t),
               scratch);
  return true;
}

bool BaseHeap::RestorePageTable(ByteStream* stream,
                                bool reapply_host_protect) {
  if (stream->Read<uint32_t>() != kHeapPageTableMagic || stream->has_error()) {
    XELOGE("BaseHeap::RestorePageTable: bad magic");
    return false;
  }
  const uint32_t page_count = stream->Read<uint32_t>();
  if (stream->has_error() || page_count != page_table_.size()) {
    XELOGE("BaseHeap::RestorePageTable: page_count mismatch {} != {}",
           page_count, page_table_.size());
    return false;
  }
  std::vector<uint64_t> raw_qwords(page_count);
  std::vector<char> scratch;
  if (!ReadLz4Blob(stream, raw_qwords.data(), page_count * sizeof(uint64_t),
                   scratch)) {
    XELOGE("BaseHeap::RestorePageTable: LZ4 decode failed");
    return false;
  }

  std::vector<uint32_t> prev_effective_protect;
  const bool track_protect_diff = reapply_host_protect && !skip_host_protect_;
  if (track_protect_diff) {
    prev_effective_protect.resize(page_count);
    for (uint32_t i = 0; i < page_count; ++i) {
      const auto& pe = page_table_[i];
      prev_effective_protect[i] =
          (pe.state & kMemoryAllocationCommit)
              ? (0x80000000u | pe.current_protect)
              : 0u;
    }
  }

  uint32_t unreserved = 0;
  for (uint32_t i = 0; i < page_count; ++i) {
    page_table_[i].qword = raw_qwords[i];
    if (!page_table_[i].state) {
      ++unreserved;
    }
  }
  unreserved_page_count_ = unreserved;
  RebuildFreeBlocks();

  if (track_protect_diff) {
    const bool skip_commit = ShouldSkipHostCommit(*this);
    const bool protect_released = cvars::protect_on_release;
    uint32_t i = 0;
    while (i < page_count) {
      const bool was_committed = (prev_effective_protect[i] & 0x80000000u) != 0;
      const uint32_t old_prot = prev_effective_protect[i] & 0x7FFFFFFFu;
      const bool now_committed =
          (page_table_[i].state & kMemoryAllocationCommit) != 0;
      const uint32_t new_prot = page_table_[i].current_protect;
      const bool newly_committed = !was_committed && now_committed;
      const bool protect_changed =
          now_committed && (newly_committed || old_prot != new_prot);
      const bool released_protect =
          was_committed && !now_committed && protect_released;
      if (!protect_changed && !released_protect) {
        ++i;
        continue;
      }
      const uint32_t run_start = i;
      bool any_newly_committed = newly_committed;
      ++i;
      while (i < page_count) {
        const bool wc = (prev_effective_protect[i] & 0x80000000u) != 0;
        const uint32_t op = prev_effective_protect[i] & 0x7FFFFFFFu;
        const bool nc = (page_table_[i].state & kMemoryAllocationCommit) != 0;
        const uint32_t np = page_table_[i].current_protect;
        const bool new_c = !wc && nc;
        const bool p_chg = nc && (new_c || op != np);
        const bool r_prot = wc && !nc && protect_released;
        if (!p_chg && !r_prot) {
          break;
        }
        any_newly_committed = any_newly_committed || new_c;
        ++i;
      }
      const uint32_t run_pages = i - run_start;
      if (any_newly_committed && !skip_commit) {
        xe::memory::AllocFixed(TranslateRelative(size_t(run_start) * page_size_),
                               size_t(run_pages) * page_size_,
                               memory::AllocationType::kCommit,
                               memory::PageAccess::kReadWrite);
      }
      ReapplyHostProtectForGuestRange(run_start, run_pages);
    }
  }
  return true;
}

bool BaseHeap::Save(ByteStream* stream) {
  XELOGD("Heap {:08X}-{:08X} (LZ4)", heap_base_, heap_base_ + (heap_size_ - 1));

  stream->Write<uint32_t>(kHeapLz4Magic);
  if (!SavePageTable(stream)) {
    return false;
  }

  const uint32_t page_count = uint32_t(page_table_.size());
  const uint32_t max_run_pages =
      std::max<uint32_t>(1, kMaxHeapLz4ChunkBytes / page_size_);
  std::vector<char> comp_scratch;

  uint32_t i = 0;
  while (i < page_count) {
    if (!(page_table_[i].state & kMemoryAllocationCommit)) {
      ++i;
      continue;
    }
    const uint32_t run_start = i;
    bool needs_unprotect = false;
    while (i < page_count && (i - run_start) < max_run_pages &&
           (page_table_[i].state & kMemoryAllocationCommit)) {
      if (!(page_table_[i].current_protect & kMemoryProtectRead)) {
        needs_unprotect = true;
      }
      ++i;
    }
    const uint32_t run_pages = i - run_start;
    const size_t run_bytes = size_t(run_pages) * page_size_;
    void* addr = TranslateRelative(run_start * page_size_);

    if (needs_unprotect && !skip_host_protect_) {
      memory::Protect(addr, run_bytes, memory::PageAccess::kReadOnly, nullptr);
    }

    stream->Write<uint32_t>(run_start);
    stream->Write<uint32_t>(run_pages);
    WriteLz4Blob(stream, addr, run_bytes, comp_scratch);

    if (needs_unprotect && !skip_host_protect_) {
      ReapplyHostProtectForGuestRange(run_start, run_pages);
    }
  }

  // Sentinel end of committed runs.
  stream->Write<uint32_t>(0);
  stream->Write<uint32_t>(0);
  return true;
}

bool BaseHeap::Restore(ByteStream* stream) {
  XELOGD("Heap {:08X}-{:08X} (LZ4)", heap_base_, heap_base_ + (heap_size_ - 1));

  if (stream->Read<uint32_t>() != kHeapLz4Magic || stream->has_error()) {
    XELOGE("BaseHeap::Restore: invalid LZ4 heap magic");
    return false;
  }
  const uint32_t page_count = uint32_t(page_table_.size());
  std::vector<uint8_t> prev_was_rw;
  std::vector<uint8_t> prev_was_committed;
  if (!skip_host_protect_) {
    prev_was_rw.resize(page_count);
    prev_was_committed.resize(page_count);
    for (uint32_t p = 0; p < page_count; ++p) {
      const auto& pe = page_table_[p];
      const bool committed = (pe.state & kMemoryAllocationCommit) != 0;
      prev_was_committed[p] = committed ? 1 : 0;
      prev_was_rw[p] = (committed && IsWritableProtect(pe.current_protect) &&
                        (pe.current_protect & kMemoryProtectRead))
                           ? 1
                           : 0;
    }
  }
  if (!RestorePageTable(stream, /*reapply_host_protect=*/false)) {
    return false;
  }

  std::vector<char> decomp_scratch;
  const bool skip_commit = ShouldSkipHostCommit(*this);

  while (true) {
    const uint32_t run_start = stream->Read<uint32_t>();
    const uint32_t run_pages = stream->Read<uint32_t>();
    if (stream->has_error()) {
      XELOGE("BaseHeap::Restore: truncated stream in run header");
      return false;
    }
    if (run_pages == 0) {
      break;
    }
    if (run_start > page_count || run_pages > page_count - run_start) {
      XELOGE("BaseHeap::Restore: out-of-range run {}/{}", run_start, run_pages);
      return false;
    }
    const size_t run_bytes = size_t(run_pages) * page_size_;
    void* addr = TranslateRelative(run_start * page_size_);

    bool needs_rw_lift = false;
    bool needs_post_protect = false;
    if (!skip_host_protect_) {
      for (uint32_t p = run_start; p < run_start + run_pages; ++p) {
        if (!prev_was_rw[p]) {
          needs_rw_lift = true;
        }
        const uint32_t prot = page_table_[p].current_protect;
        if (!IsWritableProtect(prot) || !(prot & kMemoryProtectRead)) {
          needs_rw_lift = true;
          needs_post_protect = true;
        }
      }
    }

    if (!skip_commit) {
      xe::memory::AllocFixed(addr, run_bytes, memory::AllocationType::kCommit,
                             memory::PageAccess::kReadWrite);
    }
    if (needs_rw_lift && !skip_host_protect_) {
      xe::memory::Protect(addr, run_bytes, memory::PageAccess::kReadWrite,
                          nullptr);
    }

    if (!ReadLz4Blob(stream, addr, run_bytes, decomp_scratch)) {
      XELOGE("BaseHeap::Restore: LZ4 decompress failed at page {}", run_start);
      return false;
    }

    if ((needs_post_protect || !skip_commit) && !skip_host_protect_) {
      ReapplyHostProtectForGuestRange(run_start, run_pages);
    }
  }

  // Re-protect pages that were committed before restore and are no longer
  // committed in the snapshot when protect_on_release is enabled (preserving
  // skip_host_protect_ / OPAQUE_FD GPU page pins untouched).
  if (!skip_host_protect_ && cvars::protect_on_release) {
    uint32_t p = 0;
    while (p < page_count) {
      if (!prev_was_committed[p] ||
          (page_table_[p].state & kMemoryAllocationCommit)) {
        ++p;
        continue;
      }
      const uint32_t run_start = p;
      while (p < page_count && prev_was_committed[p] &&
             !(page_table_[p].state & kMemoryAllocationCommit)) {
        ++p;
      }
      ReapplyHostProtectForGuestRange(run_start, p - run_start);
    }
  }

  return stream->ok();
}

void BaseHeap::RebuildFreeBlocks() {
  free_blocks_.clear();
  uint32_t run_start = UINT32_MAX;
  for (uint32_t i = 0; i < uint32_t(page_table_.size()); ++i) {
    if (page_table_[i].state == 0) {
      if (run_start == UINT32_MAX) {
        run_start = i;
      }
    } else {
      if (run_start != UINT32_MAX) {
        free_blocks_[run_start] = i - run_start;
        run_start = UINT32_MAX;
      }
    }
  }
  if (run_start != UINT32_MAX) {
    free_blocks_[run_start] = uint32_t(page_table_.size()) - run_start;
  }
}

void BaseHeap::RemoveFreeBlock(uint32_t start_page, uint32_t page_count) {
  if (free_blocks_.empty()) {
    return;
  }

  // Find the free block that contains the allocated range.
  auto it = free_blocks_.upper_bound(start_page);
  if (it != free_blocks_.begin()) {
    --it;
  }

  // Verify the block actually contains our range.
  uint32_t block_start = it->first;
  uint32_t block_count = it->second;
  uint32_t block_end = block_start + block_count;
  assert_true(start_page >= block_start &&
              start_page + page_count <= block_end);

  free_blocks_.erase(it);

  // Insert remnant before the allocated range.
  if (block_start < start_page) {
    free_blocks_[block_start] = start_page - block_start;
  }

  // Insert remnant after the allocated range.
  uint32_t alloc_end = start_page + page_count;
  if (alloc_end < block_end) {
    free_blocks_[alloc_end] = block_end - alloc_end;
  }
}

void BaseHeap::InsertFreeBlock(uint32_t start_page, uint32_t page_count) {
  uint32_t new_start = start_page;
  uint32_t new_count = page_count;

  // Try to merge with block immediately after.
  auto it_after = free_blocks_.find(start_page + page_count);
  if (it_after != free_blocks_.end()) {
    new_count += it_after->second;
    free_blocks_.erase(it_after);
  }

  // Try to merge with block immediately before.
  auto it_at = free_blocks_.lower_bound(start_page);
  if (it_at != free_blocks_.begin()) {
    auto it_before = std::prev(it_at);
    if (it_before->first + it_before->second == start_page) {
      new_start = it_before->first;
      new_count += it_before->second;
      free_blocks_.erase(it_before);
    }
  }

  free_blocks_[new_start] = new_count;
}

void BaseHeap::Reset() {
  // TODO(DrChat): protect pages.
  std::memset(page_table_.data(), 0, sizeof(PageEntry) * page_table_.size());
  unreserved_page_count_ = uint32_t(page_table_.size());
  // TODO(Triang3l): Remove access callbacks from pages if this is a physical
  // memory heap.

  // Re-initialize free block tracker.
  free_blocks_.clear();
  free_blocks_[0] = uint32_t(page_table_.size());
}

bool BaseHeap::Alloc(uint32_t size, uint32_t alignment,
                     uint32_t allocation_type, uint32_t protect, bool top_down,
                     uint32_t* out_address) {
  *out_address = 0;
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  // Exclude the top 240MB of the v40000000 heap (64KB guest pages) from
  // general allocation to protect the thread stack region
  // (0x70000000-0x7F000000)
  uint32_t heap_virtual_guest_offset = 0;
  if (heap_type_ == HeapType::kGuestVirtual && page_size_ == 0x10000) {
    heap_virtual_guest_offset = 0x0F000000;
  }

  uint32_t low_address = heap_base_;
  uint32_t high_address =
      heap_base_ + (heap_size_ - 1) - heap_virtual_guest_offset;
  return AllocRange(low_address, high_address, size, alignment, allocation_type,
                    protect, top_down, out_address);
}

bool BaseHeap::AllocFixed(uint32_t base_address, uint32_t size,
                          uint32_t alignment, uint32_t allocation_type,
                          uint32_t protect) {
  alignment = xe::round_up(alignment, page_size_);
  size = xe::align(size, alignment);
  uint32_t page_count = get_page_count(size, page_size_);
  uint32_t start_page_number = (base_address - heap_base_) / page_size_;
  uint32_t end_page_number = start_page_number + page_count - 1;
  if (start_page_number >= page_table_.size() ||
      end_page_number > page_table_.size()) {
    XELOGE("BaseHeap::AllocFixed passed out of range address range");
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // - If we are reserving, the entire range must not be already reserved.
  // - If we are committing it's ok for pages within the range to already be
  //   committed.
  const bool is_pure_reserve = allocation_type == kMemoryAllocationReserve;
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    uint32_t state = page_table_[page_number].state;
    if ((allocation_type == kMemoryAllocationReserve) && state) {
      // Already reserved.
      XELOGE(
          "BaseHeap::AllocFixed attempting to reserve an already reserved "
          "range");
      return false;
    }
    if ((allocation_type == kMemoryAllocationCommit) &&
        !(state & kMemoryAllocationReserve)) {
      // Attempting a commit-only op on an unreserved page.
      // This may be OK.
      XELOGW("BaseHeap::AllocFixed attempting commit on unreserved page");
      allocation_type |= kMemoryAllocationReserve;
      break;
    }
  }

  // Allocate from host.
  if (allocation_type == kMemoryAllocationReserve) {
    // Reserve is not needed, as we are mapped already.
  } else {
    if (!ShouldSkipHostCommit(*this)) {
      auto alloc_type = (allocation_type & kMemoryAllocationCommit)
                            ? xe::memory::AllocationType::kCommit
                            : xe::memory::AllocationType::kReserve;
      void* result = xe::memory::AllocFixed(
          TranslateRelative(start_page_number * page_size_),
          page_count * page_size_, alloc_type, ToPageAccess(protect));
      if (!result) {
        XELOGE("BaseHeap::AllocFixed failed to alloc range from host");
        return false;
      }

      if (cvars::scribble_heap && IsWritableProtect(protect)) {
        RandomizeMemory(result, page_count * page_size_);
      }
    } else if (cvars::scribble_heap && IsWritableProtect(protect)) {
      RandomizeMemory(TranslateRelative(start_page_number * page_size_),
                      page_count * page_size_);
    }
  }

  // Set page state.
  bool had_free_pages = false;
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    if (allocation_type & kMemoryAllocationReserve) {
      // Region is based on reservation.
      page_entry.base_address = start_page_number;
      page_entry.region_page_count = page_count;
    }
    page_entry.allocation_protect = protect;
    page_entry.current_protect = protect;
    if (!(page_entry.state & kMemoryAllocationReserve)) {
      had_free_pages = true;
      unreserved_page_count_--;
    }
    page_entry.state = kMemoryAllocationReserve | allocation_type;
  }

  // Update free block tracker if any pages transitioned from free.
  if (had_free_pages) {
    if (is_pure_reserve) {
      // Pure reserve: validation confirmed all pages were free, so the range
      // is within a single coalesced free block.
      RemoveFreeBlock(start_page_number, page_count);
    } else {
      // Mixed state (commit upgraded to reserve+commit): pages may span
      // multiple free blocks, rebuild from page_table_.
      RebuildFreeBlocks();
    }
  }

  return true;
}
template <typename T>
static inline T QuickMod(T value, uint32_t modv) {
  if (xe::is_pow2(modv)) {
    return value & (modv - 1);
  } else {
    return value % modv;
  }
}

bool BaseHeap::AllocRange(uint32_t low_address, uint32_t high_address,
                          uint32_t size, uint32_t alignment,
                          uint32_t allocation_type, uint32_t protect,
                          bool top_down, uint32_t* out_address) {
  *out_address = 0;

  alignment = xe::round_up(alignment, page_size_);
  uint32_t page_count = get_page_count(size, page_size_);
  low_address = std::max(heap_base_, xe::align(low_address, alignment));
  high_address = std::min(heap_base_ + (heap_size_ - 1), high_address);

  uint32_t low_page_number = (low_address - heap_base_) >> page_size_shift_;
  // Round the ceiling to the page, the search aligns it to the stride below.
  uint32_t high_page_number =
      (high_address - heap_base_ + (page_size_ - 1)) >> page_size_shift_;
  low_page_number = std::min(uint32_t(page_table_.size()) - 1, low_page_number);
  high_page_number =
      std::min(uint32_t(page_table_.size()) - 1, high_page_number);

  if (page_count > (high_page_number - low_page_number)) {
    XELOGE("BaseHeap::Alloc page count too big for requested range");
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // Find a free page range using the free block tracker.
  // The base page must match the requested alignment.
  uint32_t start_page_number = UINT_MAX;
  uint32_t end_page_number = UINT_MAX;
  uint32_t page_scan_stride = alignment >> page_size_shift_;

  if (top_down) {
    // Search free blocks from high addresses downward.
    // Find the first block that could overlap our range.
    auto it = free_blocks_.upper_bound(high_page_number);
    while (it != free_blocks_.begin()) {
      --it;
      uint32_t block_start = it->first;
      uint32_t block_count = it->second;
      uint32_t block_end = block_start + block_count;

      // Block is entirely below our search range — stop.
      if (block_end <= low_page_number) {
        break;
      }

      // Skip blocks too small to possibly fit.
      if (block_count < page_count) {
        continue;
      }

      // Compute the highest aligned start within this block and range.
      // high_page_number is exclusive and rounded down to the stride, so
      // the top stride of pages is never returned.
      uint32_t high_aligned =
          high_page_number - QuickMod(high_page_number, page_scan_stride);
      uint32_t usable_end = std::min(block_end, high_aligned);
      if (usable_end < page_count) {
        continue;
      }
      uint32_t latest_start = usable_end - page_count;
      // Align down to stride.
      latest_start -= QuickMod(latest_start, page_scan_stride);
      uint32_t usable_start = std::max(block_start, low_page_number);
      if (latest_start >= usable_start &&
          latest_start + page_count <= block_end) {
        start_page_number = latest_start;
        end_page_number = latest_start + page_count - 1;
        break;
      }
    }
  } else {
    // Search free blocks from low addresses upward.
    auto it = free_blocks_.lower_bound(low_page_number);
    // Check if the previous block extends into our range.
    if (it != free_blocks_.begin()) {
      auto prev = std::prev(it);
      if (prev->first + prev->second > low_page_number) {
        it = prev;
      }
    }
    for (; it != free_blocks_.end(); ++it) {
      uint32_t block_start = it->first;
      uint32_t block_count = it->second;
      uint32_t block_end = block_start + block_count;

      // Block is entirely above our search range — stop.
      if (block_start > high_page_number) {
        break;
      }

      // Skip blocks too small to possibly fit.
      if (block_count < page_count) {
        continue;
      }

      // Compute the lowest aligned start within this block and range.
      // high_page_number is treated as exclusive — the page at
      // high_page_number itself is never returned.
      uint32_t earliest = std::max(block_start, low_page_number);
      uint32_t aligned_start = xe::round_up(earliest, page_scan_stride, false);
      if (aligned_start + page_count <= block_end &&
          aligned_start + page_count <= high_page_number) {
        start_page_number = aligned_start;
        end_page_number = aligned_start + page_count - 1;
        break;
      }
    }
  }

  if (start_page_number == UINT_MAX || end_page_number == UINT_MAX) {
    // Out of memory.
    XELOGE("BaseHeap::Alloc failed to find contiguous range");
    // assert_always("Heap exhausted!");
    return false;
  }

  // Update free block tracker.
  RemoveFreeBlock(start_page_number, page_count);

  // Allocate from host.
  if (allocation_type == kMemoryAllocationReserve) {
    // Reserve is not needed, as we are mapped already.
  } else {
    if (!ShouldSkipHostCommit(*this)) {
      auto alloc_type = (allocation_type & kMemoryAllocationCommit)
                            ? xe::memory::AllocationType::kCommit
                            : xe::memory::AllocationType::kReserve;
      void* result = xe::memory::AllocFixed(
          TranslateRelative(start_page_number << page_size_shift_),
          page_count << page_size_shift_, alloc_type, ToPageAccess(protect));
      if (!result) {
        XELOGE("BaseHeap::Alloc failed to alloc range from host");
        // Restore the free block since we failed.
        InsertFreeBlock(start_page_number, page_count);
        return false;
      }

      if (cvars::scribble_heap && IsWritableProtect(protect)) {
        RandomizeMemory(result, page_count << page_size_shift_);
      }
    } else if (cvars::scribble_heap && IsWritableProtect(protect)) {
      RandomizeMemory(TranslateRelative(start_page_number << page_size_shift_),
                      page_count << page_size_shift_);
    }
  }

  // Set page state.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.base_address = start_page_number;
    page_entry.region_page_count = page_count;
    page_entry.allocation_protect = protect;
    page_entry.current_protect = protect;
    page_entry.state = kMemoryAllocationReserve | allocation_type;
    unreserved_page_count_--;
  }

  *out_address = heap_base_ + (start_page_number << page_size_shift_);
  return true;
}

bool BaseHeap::AllocSystemHeap(uint32_t size, uint32_t alignment,
                               uint32_t allocation_type, uint32_t protect,
                               bool top_down, uint32_t* out_address) {
  *out_address = 0;
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  uint32_t low_address = heap_base_;
  if (heap_type_ == xe::HeapType::kGuestVirtual) {
    // Both virtual heaps are same size, so we can assume that we substract
    // constant value.
    low_address = heap_base_ + heap_size_ - 0x10000000;
  }
  uint32_t high_address = heap_base_ + (heap_size_ - 1);
  return AllocRange(low_address, high_address, size, alignment, allocation_type,
                    protect, top_down, out_address);
}

bool BaseHeap::Decommit(uint32_t address, uint32_t size) {
  uint32_t page_count = get_page_count(size, page_size_);
  uint32_t start_page_number = (address - heap_base_) / page_size_;
  uint32_t end_page_number = start_page_number + page_count - 1;
  start_page_number =
      std::min(uint32_t(page_table_.size()) - 1, start_page_number);
  end_page_number = std::min(uint32_t(page_table_.size()) - 1, end_page_number);

  auto global_lock = global_critical_region_.Acquire();

  // Release from host.
  // TODO(benvanik): find a way to actually decommit memory;
  //     mapped memory cannot be decommitted.
  /*BOOL result =
      VirtualFree(TranslateRelative(start_page_number * page_size_),
                  page_count * page_size_, MEM_DECOMMIT);
  if (!result) {
    PLOGW("BaseHeap::Decommit failed due to host VirtualFree failure");
    return false;
  }*/

  // Perform table change.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.state &= ~kMemoryAllocationCommit;
  }

  return true;
}

bool BaseHeap::Release(uint32_t base_address, uint32_t* out_region_size) {
  auto global_lock = global_critical_region_.Acquire();

  // Given address must be a region base address.
  uint32_t base_page_number = (base_address - heap_base_) / page_size_;
  auto base_page_entry = page_table_[base_page_number];
  if (base_page_entry.base_address != base_page_number) {
    XELOGE("BaseHeap::Release failed because address is not a region start");
    return false;
  }

  if (heap_base_ == 0x00000000 && base_page_number == 0) {
    XELOGE("BaseHeap::Release: Attempt to free 0!");
    return false;
  }

  if (out_region_size) {
    *out_region_size = (base_page_entry.region_page_count * page_size_);
  }

  // Release from host not needed as mapping reserves the range for us.
  // TODO(benvanik): protect with NOACCESS?
  /*BOOL result = VirtualFree(
      TranslateRelative(base_page_number * page_size_), 0, MEM_RELEASE);
  if (!result) {
    PLOGE("BaseHeap::Release failed due to host VirtualFree failure");
    return false;
  }*/
  // Instead, we just protect it, if we can.
  if (page_size_ == xe::memory::page_size() ||
      ((base_page_entry.region_page_count * page_size_) %
               xe::memory::page_size() ==
           0 &&
       ((base_page_number * page_size_) % xe::memory::page_size() == 0))) {
    // TODO(benvanik): figure out why games are using memory after releasing
    // it. It's possible this is some virtual/physical stuff where the GPU
    // still can access it.
    if (cvars::protect_on_release && !skip_host_protect_) {
      if (!xe::memory::Protect(TranslateRelative(base_page_number * page_size_),
                               base_page_entry.region_page_count * page_size_,
                               xe::memory::PageAccess::kNoAccess, nullptr)) {
        XELOGW("BaseHeap::Release failed due to host VirtualProtect failure");
      }
    }
  }

  // Perform table change.
  uint32_t end_page_number =
      base_page_number + base_page_entry.region_page_count - 1;
  for (uint32_t page_number = base_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    const uint32_t initialized = page_entry.initialized;
    page_entry.qword = 0;
    page_entry.initialized = initialized;
    unreserved_page_count_++;
  }

  // Insert freed block into tracker with coalescing.
  InsertFreeBlock(base_page_number, base_page_entry.region_page_count);

  return true;
}

std::vector<std::pair<uint32_t, uint32_t>> BaseHeap::TakeUninitializedRuns(
    uint32_t address, uint32_t size) {
  std::vector<std::pair<uint32_t, uint32_t>> runs;
  if (!size || address < heap_base_ || address - heap_base_ >= heap_size_) {
    return runs;
  }
  auto global_lock = global_critical_region_.Acquire();
  uint32_t page_number = (address - heap_base_) >> page_size_shift_;
  const uint32_t end_page_number =
      std::min(uint32_t(page_table_.size()),
               page_number + get_page_count(size, page_size_));
  for (; page_number < end_page_number; ++page_number) {
    auto& page_entry = page_table_[page_number];
    if (page_entry.initialized) {
      continue;
    }
    page_entry.initialized = 1;
    const uint32_t page_address =
        heap_base_ + (page_number << page_size_shift_);
    if (!runs.empty() &&
        runs.back().first + runs.back().second == page_address) {
      runs.back().second += page_size_;
    } else {
      runs.emplace_back(page_address, page_size_);
    }
  }
  return runs;
}

bool BaseHeap::Protect(uint32_t address, uint32_t size, uint32_t protect,
                       uint32_t* old_protect) {
  if (!size) {
    XELOGE("BaseHeap::Protect failed due to zero size");
    return false;
  }

  // From the VirtualProtect MSDN page:
  //
  // "The region of affected pages includes all pages containing one or more
  //  bytes in the range from the lpAddress parameter to (lpAddress+dwSize).
  //  This means that a 2-byte range straddling a page boundary causes the
  //  protection attributes of both pages to be changed."
  //
  // "The access protection value can be set only on committed pages. If the
  //  state of any page in the specified region is not committed, the function
  //  fails and returns without modifying the access protection of any pages in
  //  the specified region."

  uint32_t start_page_number = (address - heap_base_) >> page_size_shift_;
  if (start_page_number >= page_table_.size()) {
    XELOGE("BaseHeap::Protect failed due to out-of-bounds base address {:08X}",
           address);
    return false;
  }
  uint32_t end_page_number =
      uint32_t((uint64_t(address) + size - 1 - heap_base_) >> page_size_shift_);
  if (end_page_number >= page_table_.size()) {
    XELOGE(
        "BaseHeap::Protect failed due to out-of-bounds range ({:08X} bytes "
        "from {:08x})",
        size, address);
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // Ensure all pages are in the same reserved region and all are committed.
  uint32_t first_base_address = UINT_MAX;
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto page_entry = page_table_[page_number];
    if (first_base_address == UINT_MAX) {
      first_base_address = page_entry.base_address;
    } else if (first_base_address != page_entry.base_address) {
      XELOGE("BaseHeap::Protect failed due to request spanning regions");
      return false;
    }
    if (!(page_entry.state & kMemoryAllocationCommit)) {
      XELOGE("BaseHeap::Protect failed due to uncommitted page");
      return false;
    }
  }
  uint32_t xe_page_size = static_cast<uint32_t>(xe::memory::page_size());

  uint32_t page_size_mask = xe_page_size - 1;

  // Attempt host change (hopefully won't fail).
  // We can only do this if our size matches system page granularity.
  uint32_t page_count = end_page_number - start_page_number + 1;
  bool host_offset_aligned = (host_address_offset_ & page_size_mask) == 0;
  if (skip_host_protect_) {
    // Host is pinned writable - report the tracked protection.
    if (old_protect) {
      *old_protect = page_table_[start_page_number].current_protect;
    }
  } else if (page_size_ == xe_page_size ||
             (host_offset_aligned &&
              (((page_count << page_size_shift_) & page_size_mask) == 0) &&
              (((start_page_number << page_size_shift_) & page_size_mask) ==
               0))) {
    memory::PageAccess old_protect_access;
    if (!xe::memory::Protect(
            TranslateRelative(start_page_number << page_size_shift_),
            page_count << page_size_shift_, ToPageAccess(protect),
            old_protect ? &old_protect_access : nullptr)) {
      XELOGE("BaseHeap::Protect failed due to host VirtualProtect failure");
      return false;
    }

    if (old_protect) {
      *old_protect = FromPageAccess(old_protect_access);
    }
  } else {
    // If the host page size is larger than the guest page size, align
    // protection to host pages and use the most permissive access needed by
    // any guest page in each host page to avoid over-restricting smaller guest
    // pages within a host page.
    if (page_size_ < xe_page_size) {
      uint32_t start_offset =
          host_address_offset_ + (start_page_number << page_size_shift_);
      uint32_t end_offset = host_address_offset_ +
                            ((end_page_number + 1) << page_size_shift_) - 1;

      uint32_t aligned_start_offset = start_offset & ~page_size_mask;
      uint32_t aligned_end_offset = (end_offset | page_size_mask) + 1;

      for (uint32_t host_offset = aligned_start_offset;
           host_offset < aligned_end_offset; host_offset += xe_page_size) {
        uint32_t first_guest_page = 0;
        if (host_offset > host_address_offset_) {
          first_guest_page =
              (host_offset - host_address_offset_) >> page_size_shift_;
        }
        uint32_t host_page_end = host_offset + xe_page_size - 1;
        if (host_page_end < host_address_offset_) {
          continue;
        }
        uint32_t last_guest_page =
            (host_page_end - host_address_offset_) >> page_size_shift_;
        if (last_guest_page >= page_table_.size()) {
          last_guest_page = static_cast<uint32_t>(page_table_.size()) - 1;
        }

        xe::memory::PageAccess host_access = xe::memory::PageAccess::kNoAccess;
        for (uint32_t p = first_guest_page; p <= last_guest_page; ++p) {
          uint32_t page_prot = (p >= start_page_number && p <= end_page_number)
                                   ? protect
                                   : page_table_[p].current_protect;
          xe::memory::PageAccess page_access = ToPageAccess(page_prot);
          if (page_access == xe::memory::PageAccess::kReadWrite) {
            host_access = xe::memory::PageAccess::kReadWrite;
            break;
          }
          if (page_access == xe::memory::PageAccess::kReadOnly &&
              host_access == xe::memory::PageAccess::kNoAccess) {
            host_access = xe::memory::PageAccess::kReadOnly;
          }
        }

        xe::memory::Protect(
            reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(membase_) +
                                    heap_base_ + host_offset),
            xe_page_size, host_access, nullptr);
      }

      if (old_protect) {
        *old_protect = page_table_[start_page_number].current_protect;
      }
    } else {
      XELOGW(
          "BaseHeap::Protect: unaligned to host page size; skipping mprotect");
      if (old_protect) {
        *old_protect = page_table_[start_page_number].current_protect;
      }
#if !XE_PLATFORM_MAC
      return false;
#endif
    }
  }

  // Perform table change.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.current_protect = protect;
  }

  return true;
}

bool BaseHeap::QueryRegionInfoUpTo(uint32_t base_address, uint32_t max_size,
                                   HeapAllocationInfo* out_info) {
  uint32_t start_page_number = (base_address - heap_base_) >> page_size_shift_;
  if (start_page_number >= page_table_.size()) {
    XELOGE("BaseHeap::QueryRegionInfoUpTo base page out of range");
    return false;
  }
  const uint32_t max_pages = uint32_t(
      (uint64_t(max_size) + page_size_ - 1) >> page_size_shift_);
  auto global_lock = global_critical_region_.Acquire();
  auto start_page_entry = page_table_[start_page_number];
  out_info->base_address = base_address;
  out_info->allocation_base = 0;
  out_info->allocation_protect = 0;
  out_info->allocation_size = 0;
  out_info->region_size = 0;
  out_info->state = 0;
  out_info->protect = 0;
  uint32_t region_pages = 0;
  if (start_page_entry.state) {
    out_info->allocation_base =
        heap_base_ + (start_page_entry.base_address << page_size_shift_);
    out_info->allocation_protect = start_page_entry.allocation_protect;
    out_info->allocation_size = start_page_entry.region_page_count
                                << page_size_shift_;
    out_info->state = start_page_entry.state;
    out_info->protect = start_page_entry.current_protect;
    for (uint32_t page_number = start_page_number;
         page_number <
             start_page_entry.base_address +
                 start_page_entry.region_page_count &&
         region_pages < max_pages;
         ++page_number) {
      auto page_entry = page_table_[page_number];
      if (page_entry.base_address != start_page_entry.base_address ||
          page_entry.state != start_page_entry.state ||
          page_entry.current_protect != start_page_entry.current_protect) {
        break;
      }
      ++region_pages;
    }
  } else {
    for (uint32_t page_number = start_page_number;
         page_number < page_table_.size() && region_pages < max_pages;
         ++page_number) {
      if (page_table_[page_number].state) {
        break;
      }
      ++region_pages;
    }
  }
  out_info->region_size = region_pages * page_size_;
  return true;
}

bool BaseHeap::QueryRegionInfo(uint32_t base_address,
                               HeapAllocationInfo* out_info) {
  uint32_t start_page_number = (base_address - heap_base_) >> page_size_shift_;
  if (start_page_number > page_table_.size()) {
    XELOGE("BaseHeap::QueryRegionInfo base page out of range");
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  auto start_page_entry = page_table_[start_page_number];
  out_info->base_address = base_address;
  out_info->allocation_base = 0;
  out_info->allocation_protect = 0;
  out_info->region_size = 0;
  out_info->state = 0;
  out_info->protect = 0;
  if (start_page_entry.state) {
    // Committed/reserved region.
    out_info->allocation_base =
        heap_base_ + (start_page_entry.base_address << page_size_shift_);
    out_info->allocation_protect = start_page_entry.allocation_protect;
    out_info->allocation_size = start_page_entry.region_page_count
                                << page_size_shift_;
    out_info->state = start_page_entry.state;
    out_info->protect = start_page_entry.current_protect;

    // Scan forward and report the size of the region matching the initial
    // base address's attributes.
    for (uint32_t page_number = start_page_number;
         page_number <
         start_page_entry.base_address + start_page_entry.region_page_count;
         ++page_number) {
      auto page_entry = page_table_[page_number];
      if (page_entry.base_address != start_page_entry.base_address ||
          page_entry.state != start_page_entry.state ||
          page_entry.current_protect != start_page_entry.current_protect) {
        // Different region or different properties within the region; done.
        break;
      }
      out_info->region_size += page_size_;
    }
  } else {
    // Free region.
    for (uint32_t page_number = start_page_number;
         page_number < page_table_.size(); ++page_number) {
      auto page_entry = page_table_[page_number];
      if (page_entry.state) {
        // First non-free page; done with region.
        break;
      }
      out_info->region_size += page_size_;
    }
  }
  return true;
}

bool BaseHeap::QuerySize(uint32_t address, uint32_t* out_size) {
  uint32_t page_number = (address - heap_base_) >> page_size_shift_;
  if (page_number > page_table_.size()) {
    XELOGE("BaseHeap::QuerySize base page out of range");
    *out_size = 0;
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  auto page_entry = page_table_[page_number];
  *out_size = (page_entry.region_page_count << page_size_shift_);
  return true;
}

bool BaseHeap::QueryBaseAndSize(uint32_t* in_out_address, uint32_t* out_size) {
  uint32_t page_number = (*in_out_address - heap_base_) >> page_size_shift_;
  if (page_number > page_table_.size()) {
    XELOGE("BaseHeap::QuerySize base page out of range");
    *out_size = 0;
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  auto page_entry = page_table_[page_number];
  *in_out_address = (page_entry.base_address << page_size_shift_);
  *out_size = (page_entry.region_page_count << page_size_shift_);
  return true;
}

bool BaseHeap::QueryProtect(uint32_t address, uint32_t* out_protect) {
  uint32_t page_number = (address - heap_base_) >> page_size_shift_;
  if (page_number > page_table_.size()) {
    XELOGE("BaseHeap::QueryProtect base page out of range");
    *out_protect = 0;
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  auto page_entry = page_table_[page_number];
  *out_protect = page_entry.current_protect;
  return true;
}

bool BaseHeap::QueryProtectUnlocked(uint32_t address,
                                    uint32_t* out_protect) const {
  uint32_t page_number = (address - heap_base_) >> page_size_shift_;
  if (address < heap_base_ || page_number >= page_table_.size()) {
    *out_protect = 0;
    return false;
  }
  *out_protect = page_table_[page_number].current_protect;
  return true;
}

bool BaseHeap::IsPageCommitted(uint32_t address) {
  if (address < heap_base_ || address - heap_base_ >= heap_size_) {
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  return (page_table_[(address - heap_base_) >> page_size_shift_].state &
          kMemoryAllocationCommit) != 0;
}

bool BaseHeap::IsRangeUnallocated(uint32_t address, uint32_t size) {
  if (address < heap_base_ || (address - heap_base_) >= heap_size_ ||
      size > heap_size_ - (address - heap_base_)) {
    return false;
  }
  uint32_t first = (address - heap_base_) >> page_size_shift_;
  uint32_t last = (address + (size - 1) - heap_base_) >> page_size_shift_;
  auto global_lock = global_critical_region_.Acquire();
  for (uint32_t i = first; i <= last; ++i) {
    if (page_table_[i].state) {
      return false;
    }
  }
  return true;
}

xe::memory::PageAccess BaseHeap::QueryRangeAccess(uint32_t low_address,
                                                  uint32_t high_address) {
  if (low_address > high_address || low_address < heap_base_ ||
      (high_address - heap_base_) >= heap_size_) {
    return xe::memory::PageAccess::kNoAccess;
  }
  uint32_t low_page_number = (low_address - heap_base_) >> page_size_shift_;
  uint32_t high_page_number = (high_address - heap_base_) >> page_size_shift_;
  bool all_readable = true;
  bool all_writable = true;
  {
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = low_page_number; i <= high_page_number; ++i) {
      uint32_t page_protect = page_table_[i].current_protect;
      if (!(page_protect & kMemoryProtectRead)) {
        all_readable = false;
      }
      // Check if page is writable in any form (Write or WriteCombine)
      if (!(page_protect & kMemoryProtectWrite) &&
          !(page_protect & kMemoryProtectWriteCombine)) {
        all_writable = false;
      }
    }
  }
  if (all_readable && all_writable) {
    return xe::memory::PageAccess::kReadWrite;
  } else if (all_readable) {
    return xe::memory::PageAccess::kReadOnly;
  } else {
    return xe::memory::PageAccess::kNoAccess;
  }
}

VirtualHeap::VirtualHeap() = default;

VirtualHeap::~VirtualHeap() = default;

void VirtualHeap::Initialize(Memory* memory, uint8_t* membase,
                             HeapType heap_type, uint32_t heap_base,
                             uint32_t heap_size, uint32_t page_size) {
  BaseHeap::Initialize(memory, membase, heap_type, heap_base, heap_size,
                       page_size);
}

PhysicalHeap::PhysicalHeap() : parent_heap_(nullptr) {}

PhysicalHeap::~PhysicalHeap() = default;

void PhysicalHeap::Initialize(Memory* memory, uint8_t* membase,
                              HeapType heap_type, uint32_t heap_base,
                              uint32_t heap_size, uint32_t page_size,
                              VirtualHeap* parent_heap) {
  uint32_t host_address_offset;
  if (heap_base >= 0xE0000000 &&
      xe::memory::allocation_granularity() > 0x1000) {
    host_address_offset = 0x1000;
  } else {
    host_address_offset = 0;
  }

  BaseHeap::Initialize(memory, membase, heap_type, heap_base, heap_size,
                       page_size, host_address_offset);
  parent_heap_ = parent_heap;

  // The physical base offset (host_address_offset) must be a multiple of
  // page_size. Otherwise, aligned parent allocations become misaligned after
  // translation back to virtual addresses (parent_address + heap_base_ -
  // GetPhysicalAddress(heap_base_) loses alignment).
  xenia_assert(host_address_offset % page_size == 0);

  system_page_size_ = uint32_t(xe::memory::page_size());
  xenia_assert(xe::is_pow2(system_page_size_));
  system_page_shift_ = xe::log2_floor(system_page_size_);

  system_page_count_ =
      (size_t(heap_size_) + host_address_offset + (system_page_size_ - 1)) /
      system_page_size_;
  system_page_flags_.resize((system_page_count_ + 63) / 64);
}

bool PhysicalHeap::Alloc(uint32_t size, uint32_t alignment,
                         uint32_t allocation_type, uint32_t protect,
                         bool top_down, uint32_t* out_address) {
  *out_address = 0;

  // Default top-down. Since parent heap is bottom-up this prevents
  // collisions.
  top_down = true;

  // Adjust alignment size our page size differs from the parent.
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  auto global_lock = global_critical_region_.Acquire();

  // Allocate from parent heap (gets our physical address in 0-512mb).
  uint32_t parent_heap_start = GetPhysicalAddress(heap_base_);
  uint32_t parent_heap_end = GetPhysicalAddress(heap_base_ + (heap_size_ - 1));
  uint32_t parent_address;
  if (!parent_heap_->AllocRange(parent_heap_start, parent_heap_end, size,
                                alignment, allocation_type, protect, top_down,
                                &parent_address)) {
    XELOGE(
        "PhysicalHeap::Alloc unable to alloc physical memory in parent heap "
        "(requested {} bytes, parent free {}/{} pages)",
        size, parent_heap_->unreserved_page_count(),
        parent_heap_->total_page_count());
    return false;
  }

  // Given the address we've reserved in the parent heap, pin that here.
  // Shouldn't be possible for it to be allocated already.
  const uint32_t address = heap_base_ + parent_address - parent_heap_start;
  // The parent search already returned an alignment-aligned physical address.
  assert_true(GetPhysicalAddress(address) % alignment == 0);
  if (!BaseHeap::AllocFixed(address, size, alignment, allocation_type,
                            protect)) {
    XELOGE(
        "PhysicalHeap::Alloc unable to pin physical memory in physical heap");
    parent_heap_->Release(parent_address);
    return false;
  }
  // Pages the GPU marked valid while unowned carry no write watch.
  TriggerCallbacks(std::move(global_lock), address, xe::align(size, alignment),
                   true, true, true, true);
  *out_address = address;
  return true;
}

bool PhysicalHeap::AllocFixed(uint32_t base_address, uint32_t size,
                              uint32_t alignment, uint32_t allocation_type,
                              uint32_t protect) {
  // Adjust alignment size our page size differs from the parent.
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  auto global_lock = global_critical_region_.Acquire();

  // Allocate from parent heap (gets our physical address in 0-512mb).
  // NOTE: this can potentially overwrite heap contents if there are already
  // committed pages in the requested physical range.
  // TODO(benvanik): flag for ensure-not-committed?
  uint32_t parent_base_address = GetPhysicalAddress(base_address);
  if (!parent_heap_->AllocFixed(parent_base_address, size, alignment,
                                allocation_type, protect)) {
    XELOGE(
        "PhysicalHeap::AllocFixed unable to alloc physical memory in parent "
        "heap");
    return false;
  }

  // Given the address we've reserved in the parent heap, pin that here.
  // Shouldn't be possible for it to be allocated already.
  const uint32_t address =
      heap_base_ + parent_base_address - GetPhysicalAddress(heap_base_);
  if (GetPhysicalAddress(address) % alignment != 0) {
    XELOGE(
        "PhysicalHeap::AllocFixed physical address {:08X} misaligned "
        "(alignment {:08X})",
        GetPhysicalAddress(address), alignment);
    parent_heap_->Release(parent_base_address);
    return false;
  }
  if (!BaseHeap::AllocFixed(address, size, alignment, allocation_type,
                            protect)) {
    XELOGE(
        "PhysicalHeap::AllocFixed unable to pin physical memory in physical "
        "heap");
    parent_heap_->Release(parent_base_address);
    return false;
  }
  TriggerCallbacks(std::move(global_lock), address, xe::align(size, alignment),
                   true, true, true, true);

  return true;
}

bool PhysicalHeap::AllocRange(uint32_t low_address, uint32_t high_address,
                              uint32_t size, uint32_t alignment,
                              uint32_t allocation_type, uint32_t protect,
                              bool top_down, uint32_t* out_address) {
  *out_address = 0;

  // Adjust alignment size our page size differs from the parent.
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  auto global_lock = global_critical_region_.Acquire();

  // Allocate from parent heap (gets our physical address in 0-512mb).
  low_address = std::max(heap_base_, low_address);
  high_address = std::min(heap_base_ + (heap_size_ - 1), high_address);
  uint32_t parent_low_address = GetPhysicalAddress(low_address);
  uint32_t parent_high_address = GetPhysicalAddress(high_address);
  uint32_t parent_address;
  if (!parent_heap_->AllocRange(parent_low_address, parent_high_address, size,
                                alignment, allocation_type, protect, top_down,
                                &parent_address)) {
    XELOGE(
        "PhysicalHeap::AllocRange unable to alloc physical memory in parent "
        "heap (requested {} bytes, parent free {}/{} pages)",
        size, parent_heap_->unreserved_page_count(),
        parent_heap_->total_page_count());
    return false;
  }
  // Given the address we've reserved in the parent heap, pin that here.
  // Shouldn't be possible for it to be allocated already.
  const uint32_t address =
      heap_base_ + parent_address - GetPhysicalAddress(heap_base_);
  // The parent search already returned an alignment-aligned physical address.
  assert_true(GetPhysicalAddress(address) % alignment == 0);
  if (!BaseHeap::AllocFixed(address, size, alignment, allocation_type,
                            protect)) {
    XELOGE(
        "PhysicalHeap::AllocRange unable to pin physical memory in physical "
        "heap");
    parent_heap_->Release(parent_address);
    return false;
  }
  TriggerCallbacks(std::move(global_lock), address, xe::align(size, alignment),
                   true, true, true, true);
  *out_address = address;
  return true;
}

bool PhysicalHeap::AllocSystemHeap(uint32_t size, uint32_t alignment,
                                   uint32_t allocation_type, uint32_t protect,
                                   bool top_down, uint32_t* out_address) {
  return Alloc(size, alignment, allocation_type, protect, top_down,
               out_address);
}

bool PhysicalHeap::Decommit(uint32_t address, uint32_t size) {
  auto global_lock = global_critical_region_.Acquire();

  uint32_t parent_address = GetPhysicalAddress(address);
  // Disarm cross-alias read watches across vA/vC/vE BEFORE decommitting in
  // parent_heap_ so no alias view retains orphaned PROT_NONE pages.
  if (memory_ && size) {
    memory_->DisarmPhysicalReadWatches(parent_address, size);
  }
  if (!parent_heap_->Decommit(parent_address, size)) {
    XELOGE("PhysicalHeap::Decommit failed due to parent heap failure");
    return false;
  }

  // Not caring about the contents anymore.
  TriggerCallbacks(std::move(global_lock), address, size, true, true, true,
                   true);

  return BaseHeap::Decommit(address, size);
}

bool PhysicalHeap::Release(uint32_t base_address, uint32_t* out_region_size) {
  auto global_lock = global_critical_region_.Acquire();

  uint32_t region_size = 0;
  const bool has_region = QuerySize(base_address, &region_size);
  uint32_t parent_base_address = GetPhysicalAddress(base_address);
  // Disarm cross-alias read watches across vA/vC/vE BEFORE releasing in
  // parent_heap_ so no alias view retains orphaned PROT_NONE pages.
  if (memory_ && has_region && region_size) {
    memory_->DisarmPhysicalReadWatches(parent_base_address, region_size);
  }
  if (!parent_heap_->Release(parent_base_address, out_region_size)) {
    XELOGE("PhysicalHeap::Release failed due to parent heap failure");
    return false;
  }

  // Must invalidate here because the range being released may be reused in
  // another mapping of physical memory - but callback flags are set in each
  // heap separately (https://github.com/xenia-project/xenia/issues/1559 -
  // dynamic vertices in 4D5307F2 start screen and menu allocated in 0xA0000000
  // at addresses that overlap intro video textures in 0xE0000000, with the
  // state of the allocator as of February 24th, 2020). If memory is invalidated
  // in Alloc instead, Alloc won't be aware of callbacks enabled in other heaps,
  // thus callback handlers will keep considering this range valid forever.
  if (has_region) {
    TriggerCallbacks(std::move(global_lock), base_address, region_size, true,
                     true, true, true);
  }

  return BaseHeap::Release(base_address, out_region_size);
}

bool PhysicalHeap::Protect(uint32_t address, uint32_t size, uint32_t protect,
                           uint32_t* old_protect) {
  auto global_lock = global_critical_region_.Acquire();

  // Only invalidate if making writable again, for simplicity - not when simply
  // marking some range as immutable, for instance. The guest is announcing a
  // write rather than reacting to a fault, so invalidate even with no watch
  // armed: a range that was read-only when it was last uploaded never got one,
  // and would otherwise stay stale for as long as the guest keeps it read-only
  // outside of its own writes.
  if (IsWritableProtect(protect)) {
    TriggerCallbacks(std::move(global_lock), address, size, true, true, false,
                     true);
  }

  if (!parent_heap_->Protect(GetPhysicalAddress(address), size, protect,
                             old_protect)) {
    XELOGE("PhysicalHeap::Protect failed due to parent heap failure");
    return false;
  }

  return BaseHeap::Protect(address, size, protect);
}

bool PhysicalHeap::IsRangeUnallocated(uint32_t address, uint32_t size) {
  if (!BaseHeap::IsRangeUnallocated(address, size)) {
    return false;
  }
  return parent_heap_->IsRangeUnallocated(GetPhysicalAddress(address), size);
}

void PhysicalHeap::EnableAccessCallbacks(uint32_t physical_address,
                                         uint32_t length,
                                         bool enable_invalidation_notifications,
                                         bool enable_data_providers) {
  if (!enable_invalidation_notifications && !enable_data_providers) {
    return;
  }
  uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
  if (physical_address < physical_address_offset) {
    if (physical_address_offset - physical_address >= length) {
      return;
    }
    length -= physical_address_offset - physical_address;
    physical_address = physical_address_offset;
  }
  uint32_t heap_relative_address = physical_address - physical_address_offset;
  if (heap_relative_address >= heap_size_) {
    return;
  }
  length = std::min(length, heap_size_ - heap_relative_address);
  if (length == 0) {
    return;
  }

  uint32_t system_page_first =
      (heap_relative_address + host_address_offset()) >> system_page_shift_;
  swcache::PrefetchL1(&system_page_flags_[system_page_first >> 6]);
  uint32_t system_page_last =
      (heap_relative_address + length - 1 + host_address_offset()) >>
      system_page_shift_;
  system_page_last = std::min(system_page_last, system_page_count_ - 1);
  assert_true(system_page_first <= system_page_last);

  // Update callback flags for system pages and make their protection stricter
  // if needed.
  xe::memory::PageAccess protect_access =
      enable_data_providers ? xe::memory::PageAccess::kNoAccess
                            : xe::memory::PageAccess::kReadOnly;

  auto global_lock = global_critical_region_.Acquire();
  if (enable_invalidation_notifications) {
    if (enable_data_providers) {
      EnableAccessCallbacksInner<true, true>(system_page_first,
                                             system_page_last, protect_access);
    } else {
      EnableAccessCallbacksInner<true, false>(system_page_first,
                                              system_page_last, protect_access);
    }
  } else {
    EnableAccessCallbacksInner<false, true>(system_page_first, system_page_last,
                                            protect_access);
  }
}

namespace {
std::atomic<uint64_t> access_callback_protect_calls{0};
std::atomic<uint64_t> access_callback_protect_pages{0};
std::atomic<uint64_t> access_callback_triggers{0};
std::atomic<uint64_t> access_callback_unprotect_calls{0};
std::atomic<uint64_t> access_callback_unprotect_pages{0};
// A protection change made for the access callbacks, of `pages` system pages.
void CountAccessCallbackProtect(bool unprotect, uint32_t pages) {
  (unprotect ? access_callback_unprotect_calls : access_callback_protect_calls)
      .fetch_add(1, std::memory_order_relaxed);
  (unprotect ? access_callback_unprotect_pages : access_callback_protect_pages)
      .fetch_add(pages, std::memory_order_relaxed);
}
}  // namespace

AccessCallbackProtectStats TakeAccessCallbackProtectStats() {
  AccessCallbackProtectStats stats;
  stats.protect_calls =
      access_callback_protect_calls.exchange(0, std::memory_order_relaxed);
  stats.protect_pages =
      access_callback_protect_pages.exchange(0, std::memory_order_relaxed);
  stats.triggers =
      access_callback_triggers.exchange(0, std::memory_order_relaxed);
  stats.unprotect_calls =
      access_callback_unprotect_calls.exchange(0, std::memory_order_relaxed);
  stats.unprotect_pages =
      access_callback_unprotect_pages.exchange(0, std::memory_order_relaxed);
  return stats;
}

template <bool enable_invalidation_notifications, bool enable_data_providers>
XE_NOINLINE void PhysicalHeap::EnableAccessCallbacksInner(
    const uint32_t system_page_first, const uint32_t system_page_last,
    xe::memory::PageAccess protect_access) XE_RESTRICT {
  uint8_t* protect_base = membase_ + heap_base_;
  uint32_t protect_system_page_first = UINT32_MAX;
  const bool coalesce = cvars::shm_coalesce_writewatch_pages;

  SystemPageFlagsBlock* XE_RESTRICT sys_page_flags = system_page_flags_.data();

  // chrispy: a lot of time is spent in this loop, and i think some of the work
  // may be avoidable and repetitive profiling shows quite a bit of time spent
  // in this loop, but very little spent actually calling Protect
  uint32_t i = system_page_first;
  for (; i <= system_page_last; ++i) {
    // A whole block of 64 pages already watched for everything requested
    // needs nothing per page (the GPU re-enables the callbacks of the ranges
    // it uses after every resolve and upload; most are still watched): close
    // the pending protection run and skip it.
    if (!(i & 63) && system_page_last - i >= 63) {
      const SystemPageFlagsBlock& whole_block = sys_page_flags[i >> 6];
      if ((!enable_invalidation_notifications ||
           whole_block.notify_on_invalidation == UINT64_MAX) &&
          (!enable_data_providers ||
           whole_block.notify_on_read == UINT64_MAX)) {
        if (protect_system_page_first != UINT32_MAX) {
          xe::memory::Protect(
              protect_base + (protect_system_page_first << system_page_shift_),
              (i - protect_system_page_first) << system_page_shift_,
              protect_access);
          CountAccessCallbackProtect(false, i - protect_system_page_first);
          protect_system_page_first = UINT32_MAX;
        }
        i += 63;
        continue;
      }
    }
    // Check if need to enable callbacks for the page and raise its protection.
    //
    // If enabling invalidation notifications:
    // - Page writable and not watched for changes yet - protect and enable
    //   invalidation notifications.
    // - Page seen as writable by the guest, but only needs data providers -
    //   just set the bits to enable invalidation notifications (already has
    //   even stricter protection than needed).
    // - Page not writable as requested by the game - don't do anything (need
    //   real access violations here).
    // If enabling data providers:
    // - Page accessible (either read/write or read-only) and didn't need data
    //   providers initially - protect and enable data providers.
    // - Otherwise - do nothing.
    //
    // It's safe not to await data provider completion here before protecting as
    // this never makes protection lighter, so it can't interfere with page
    // faults that await data providers.
    //
    // Enabling data providers doesn't need to be deferred - providers will be
    // polled for the last time without releasing the lock.
    SystemPageFlagsBlock& page_flags_block = sys_page_flags[i >> 6];

#if XE_ARCH_AMD64 == 1
    // x86 modulus shift
    uint64_t page_flags_bit = uint64_t(1) << i;
#else
    uint64_t page_flags_bit = uint64_t(1) << (i & 63);
#endif

    uint32_t guest_page_number = SystemPagenumToGuestPagenum(i);
    if (guest_page_number >= page_table_.size()) {
      XELOGE(
          "Access callback page OOB: system_page={} guest_page={} "
          "offset=0x{:X}",
          i, guest_page_number, host_address_offset());
      assert_always();
    }
    xe::memory::PageAccess current_page_access = SystemPageGuestAccess(i);
    bool protect_system_page = false;
    // Don't do anything with inaccessible pages - don't protect, don't enable
    // callbacks - because real access violations are needed there. And don't
    // enable invalidation notifications for read-only pages for the same
    // reason. Keep the hot write-watch path strictly on SystemPageGuestAccess
    // (zero extra mprotect overhead).
    if constexpr (enable_invalidation_notifications) {
      if (current_page_access == xe::memory::PageAccess::kReadWrite &&
          (page_flags_block.notify_on_invalidation & page_flags_bit) == 0) {
        page_flags_block.notify_on_invalidation |= page_flags_bit;
        // A read-watched page is already protected no-access, stricter than
        // read-only, so don't loosen it here.
        if ((page_flags_block.notify_on_read & page_flags_bit) == 0) {
          protect_system_page = true;
        }
      }
    }
    if constexpr (enable_data_providers) {
      // Read watches protect the page no-access, so an accessible page not
      // yet read-watched needs protecting. On POSIX/Android, check
      // parent_heap_ via SystemPageReadWatchGuestAccess so cross-alias reads
      // (e.g. cached 0xA0000000 for memory allocated in 0xE0000000/0xC0000000)
      // also receive PROT_NONE and trigger read callbacks (#163).
      if ((page_flags_block.notify_on_read & page_flags_bit) == 0) {
        const xe::memory::PageAccess rw_access =
            current_page_access != xe::memory::PageAccess::kNoAccess
                ? current_page_access
                : SystemPageReadWatchGuestAccess(i);
        if (rw_access != xe::memory::PageAccess::kNoAccess) {
          protect_system_page = true;
          page_flags_block.notify_on_read |= page_flags_bit;
        }
      }
    }
    if constexpr (enable_invalidation_notifications && !enable_data_providers) {
      // Extend the current run across a page already read-only for a write
      // watch: one mprotect syscall instead of two, same final protection.
      if (coalesce && !protect_system_page &&
          protect_system_page_first != UINT32_MAX &&
          current_page_access == xe::memory::PageAccess::kReadWrite &&
          (page_flags_block.notify_on_invalidation & page_flags_bit) &&
          !(page_flags_block.notify_on_read & page_flags_bit)) {
        protect_system_page = true;
      }
    }
    if (protect_system_page) {
      if (protect_system_page_first == UINT32_MAX) {
        protect_system_page_first = i;
      }
    } else {
      if (protect_system_page_first != UINT32_MAX) {
        xe::memory::Protect(
            protect_base + (protect_system_page_first << system_page_shift_),
            (i - protect_system_page_first) << system_page_shift_,
            protect_access);
        CountAccessCallbackProtect(false, i - protect_system_page_first);
        protect_system_page_first = UINT32_MAX;
      }
    }
  }

  if (protect_system_page_first != UINT32_MAX) {
    xe::memory::Protect(
        protect_base + (protect_system_page_first << system_page_shift_),
        (system_page_last + 1 - protect_system_page_first)
            << system_page_shift_,
        protect_access);
    CountAccessCallbackProtect(false,
                               system_page_last + 1 - protect_system_page_first);
  }
}
bool PhysicalHeap::TriggerCallbacks(
    global_unique_lock_type global_lock_locked_once, uint32_t virtual_address,
    uint32_t length, bool is_write, bool unwatch_exact_range, bool unprotect,
    bool invalidate_unwatched) {
  if (virtual_address < heap_base_) {
    if (heap_base_ - virtual_address >= length) {
      return false;
    }
    length -= heap_base_ - virtual_address;
    virtual_address = heap_base_;
  }
  uint32_t heap_relative_address = virtual_address - heap_base_;
  if (heap_relative_address >= heap_size_) {
    return false;
  }
  length = std::min(length, heap_size_ - heap_relative_address);
  if (length == 0) {
    return false;
  }

  uint32_t system_page_first =
      (heap_relative_address + host_address_offset()) >> system_page_shift_;
  uint32_t system_page_last =
      (heap_relative_address + length - 1 + host_address_offset()) >>
      system_page_shift_;
  system_page_last = std::min(system_page_last, system_page_count_ - 1);
  assert_true(system_page_first <= system_page_last);
  uint32_t block_index_first = system_page_first >> 6;
  uint32_t block_index_last = system_page_last >> 6;

  // Read watches: the first read of a no-access-armed page notifies the read
  // callbacks, then the page is downgraded and unwatched so the access
  // proceeds. A write to such a page is handled by the write path below, which
  // also clears the read watch.
  if (!is_write) {
    bool any_read_watched = false;
    for (uint32_t i = block_index_first; i <= block_index_last; ++i) {
      uint64_t block = system_page_flags_[i].notify_on_read;
      if (i == block_index_first) {
        block &= ~((uint64_t(1) << (system_page_first & 63)) - 1);
      }
      if (i == block_index_last && (system_page_last & 63) != 63) {
        block &= (uint64_t(1) << ((system_page_last & 63) + 1)) - 1;
      }
      if (block) {
        any_read_watched = true;
        break;
      }
    }
    if (!any_read_watched) {
      // No read watch here. If the guest mapping is accessible this is a race
      // with another thread that cleared the watch, so retry. If it is
      // no-access it is a genuine access violation, so propagate. Checked via
      // the page table (and parent_heap_ on POSIX cross-alias views) to stay
      // signal safe.
      return SystemPageReadWatchGuestAccess(system_page_first) !=
             xe::memory::PageAccess::kNoAccess;
    }
    uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
    uint32_t physical_address_start =
        xe::sat_sub(system_page_first << system_page_shift_,
                    host_address_offset()) +
        physical_address_offset;
    uint32_t physical_length = std::min(
        xe::sat_sub(
            (system_page_last << system_page_shift_) + system_page_size_,
            host_address_offset()) +
            physical_address_offset - physical_address_start,
        heap_size_ - (physical_address_start - physical_address_offset));
    for (auto read_callback : memory_->physical_memory_read_callbacks_) {
      read_callback->first(read_callback->second, physical_address_start,
                           physical_length);
    }
    // Downgrade each read-watched page so the access proceeds. Keep it
    // read-only if it also has a write watch, otherwise restore the guest
    // protection. Then clear the read watch.
    if (unprotect) {
      uint8_t* protect_base = membase_ + heap_base_;
      for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
        uint64_t bit = uint64_t(1) << (i & 63);
        SystemPageFlagsBlock& flags = system_page_flags_[i >> 6];
        if (!(flags.notify_on_read & bit)) {
          continue;
        }
        xe::memory::PageAccess guest_access =
            SystemPageReadWatchGuestAccess(i);
        xe::memory::PageAccess target;
        if (guest_access == xe::memory::PageAccess::kNoAccess) {
          target = xe::memory::PageAccess::kNoAccess;
        } else if (flags.notify_on_invalidation & bit) {
          target = xe::memory::PageAccess::kReadOnly;
        } else {
          target = guest_access;
        }
        xe::memory::Protect(
            protect_base + (size_t(i) << system_page_shift_),
            system_page_size_, target);
        CountAccessCallbackProtect(true, 1);
      }
    }
    for (uint32_t i = block_index_first; i <= block_index_last; ++i) {
      uint64_t mask = 0;
      if (i == block_index_first) {
        mask |= (uint64_t(1) << (system_page_first & 63)) - 1;
      }
      if (i == block_index_last && (system_page_last & 63) != 63) {
        mask |= ~((uint64_t(1) << ((system_page_last & 63) + 1)) - 1);
      }
      system_page_flags_[i].notify_on_read &= mask;
    }
    memory_->ClearPhysicalReadWatchArmed(physical_address_start,
                                         physical_length);
    return true;
  }

  // Check if watching any page, whether need to call the callback at all.
  bool any_watched = false;
  for (uint32_t i = block_index_first; i <= block_index_last; ++i) {
    uint64_t block = system_page_flags_[i].notify_on_invalidation |
                     system_page_flags_[i].notify_on_read;
    if (i == block_index_first) {
      block &= ~((uint64_t(1) << (system_page_first & 63)) - 1);
    }
    if (i == block_index_last && (system_page_last & 63) != 63) {
      block &= (uint64_t(1) << ((system_page_last & 63) + 1)) - 1;
    }
    if (block) {
      any_watched = true;
      break;
    }
  }
  if (!any_watched && !invalidate_unwatched) {
    // No watches on this page — another thread already cleared them (race
    // condition between the fault firing and acquiring the lock). Return true
    // so the faulting instruction retries; the page is now unprotected and the
    // access will succeed. This is the signal-safe equivalent of the
    // QueryProtect check in the non-Linux path of
    // MMIOHandler::ExceptionCallback. If the guest doesn't permit the write
    // either, retrying it faults forever, so report it unhandled and let the
    // violation surface.
    return SystemPageReadWatchGuestAccess(system_page_first) ==
           xe::memory::PageAccess::kReadWrite;
  }

  // Trigger callbacks.
  access_callback_triggers.fetch_add(1, std::memory_order_relaxed);
  if (!unprotect) {
    // If not doing anything with protection, no point in unwatching excess
    // pages.
    unwatch_exact_range = true;
  }
  uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
  uint32_t physical_address_start =
      xe::sat_sub(system_page_first << system_page_shift_,
                  host_address_offset()) +
      physical_address_offset;
  uint32_t physical_length = std::min(
      xe::sat_sub((system_page_last << system_page_shift_) + system_page_size_,
                  host_address_offset()) +
          physical_address_offset - physical_address_start,
      heap_size_ - (physical_address_start - physical_address_offset));
  uint32_t unwatch_first = 0;
  uint32_t unwatch_last = UINT32_MAX;
  for (auto invalidation_callback :
       memory_->physical_memory_invalidation_callbacks_) {
    std::pair<uint32_t, uint32_t> callback_unwatch_range =
        invalidation_callback->first(invalidation_callback->second,
                                     physical_address_start, physical_length,
                                     unwatch_exact_range);
    if (!unwatch_exact_range) {
      unwatch_first = std::max(unwatch_first, callback_unwatch_range.first);
      unwatch_last = std::min(
          unwatch_last,
          xe::sat_add(
              callback_unwatch_range.first,
              std::max(callback_unwatch_range.second, uint32_t(1)) - 1));
    }
  }
  if (!unwatch_exact_range) {
    const uint32_t orig_system_page_first = system_page_first;
    const uint32_t orig_system_page_last = system_page_last;
    // Always unwatch at least the requested pages.
    unwatch_first = std::min(unwatch_first, physical_address_start);
    unwatch_last =
        std::max(unwatch_last, physical_address_start + physical_length - 1);
    // Don't unprotect too much if not caring much about the region (limit to
    // 4 MB - somewhat random, but max 1024 iterations of the page loop).
    constexpr uint32_t kMaxUnwatchExcess = 4 * 1024 * 1024;
    unwatch_first = std::max(unwatch_first,
                             physical_address_start & ~(kMaxUnwatchExcess - 1));
    unwatch_last =
        std::min(unwatch_last, (physical_address_start + physical_length - 1) |
                                   (kMaxUnwatchExcess - 1));
    // Convert to heap-relative addresses.
    unwatch_first = xe::sat_sub(unwatch_first, physical_address_offset);
    unwatch_last = xe::sat_sub(unwatch_last, physical_address_offset);
    // Clamp to the heap upper bound.
    unwatch_first = std::min(unwatch_first, heap_size_ - 1);
    unwatch_last = std::min(unwatch_last, heap_size_ - 1);
    // Convert to system pages and update the range.
    unwatch_first += host_address_offset();
    unwatch_last += host_address_offset();
    assert_true(unwatch_first <= unwatch_last);
    system_page_first = unwatch_first >> system_page_shift_;
    system_page_last = unwatch_last >> system_page_shift_;
    // Do not let coalesced write-unwatch expansion spill across read-watched
    // sibling pages outside the actual faulting range (#163).
    ClampSystemPageRangeAvoidingReadWatch(
        orig_system_page_first, orig_system_page_last, system_page_first,
        system_page_last,
        [this](uint32_t block) { return system_page_flags_[block].notify_on_read; });
    block_index_first = system_page_first >> 6;
    block_index_last = system_page_last >> 6;
  }

  // Unprotect ranges that need unprotection.
  if (unprotect) {
    uint8_t* protect_base = membase_ + heap_base_;
    const bool coalesce = cvars::shm_coalesce_writewatch_pages;
    bool batch_unprotected = false;
    // When coalescing is enabled on a writewatch fault and every page in the
    // invalidated block permits guest writes, unprotect the entire block in a
    // single mprotect syscall rather than splitting at unwatched gaps.
    if (coalesce && !invalidate_unwatched) {
      bool all_writable = true;
      for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
        const bool has_read_watch =
            (system_page_flags_[i >> 6].notify_on_read &
             (uint64_t(1) << (i & 63))) != 0;
        const xe::memory::PageAccess page_access =
            has_read_watch ? SystemPageReadWatchGuestAccess(i)
                           : SystemPageGuestAccess(i);
        if (page_access != xe::memory::PageAccess::kReadWrite) {
          all_writable = false;
          break;
        }
      }
      if (all_writable) {
        const uint32_t batch_pages = system_page_last + 1 - system_page_first;
        batch_unprotected = xe::memory::Protect(
            protect_base + (size_t(system_page_first) << system_page_shift_),
            size_t(batch_pages) << system_page_shift_,
            xe::memory::PageAccess::kReadWrite);
        if (batch_unprotected) {
          CountAccessCallbackProtect(true, batch_pages);
        }
      }
    }
    if (!batch_unprotected) {
      uint32_t unprotect_system_page_first = UINT32_MAX;
      for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
        // Check if need to allow writing to this page. Read-watched pages are
        // unprotected here too so a write to one doesn't re-fault.
        const uint64_t bit = uint64_t(1) << (i & 63);
        const SystemPageFlagsBlock& flags = system_page_flags_[i >> 6];
        const bool has_read_watch = (flags.notify_on_read & bit) != 0;
        bool unprotect_page =
            ((flags.notify_on_invalidation | flags.notify_on_read) & bit) != 0;
        // Bridge across unwatched guest-writable gaps to avoid splitting runs.
        if (!unprotect_page && coalesce &&
            unprotect_system_page_first != UINT32_MAX &&
            SystemPageGuestAccess(i) == xe::memory::PageAccess::kReadWrite) {
          unprotect_page = true;
        }
        if (unprotect_page) {
          const xe::memory::PageAccess page_access =
              has_read_watch ? SystemPageReadWatchGuestAccess(i)
                             : SystemPageGuestAccess(i);
          if (page_access != xe::memory::PageAccess::kReadWrite) {
            unprotect_page = false;
          }
        }
        if (unprotect_page) {
          if (unprotect_system_page_first == UINT32_MAX) {
            unprotect_system_page_first = i;
          }
        } else {
          if (unprotect_system_page_first != UINT32_MAX) {
            xe::memory::Protect(
                protect_base +
                    (size_t(unprotect_system_page_first) << system_page_shift_),
                size_t(i - unprotect_system_page_first) << system_page_shift_,
                xe::memory::PageAccess::kReadWrite);
            CountAccessCallbackProtect(true, i - unprotect_system_page_first);
            unprotect_system_page_first = UINT32_MAX;
          }
        }
      }
      if (unprotect_system_page_first != UINT32_MAX) {
        xe::memory::Protect(
            protect_base +
                (size_t(unprotect_system_page_first) << system_page_shift_),
            size_t(system_page_last + 1 - unprotect_system_page_first)
                << system_page_shift_,
            xe::memory::PageAccess::kReadWrite);
        CountAccessCallbackProtect(
            true, system_page_last + 1 - unprotect_system_page_first);
      }
    }
  }

  // Mark pages as not write-watched. Unprotected pages are readable and
  // writable now, so clear the read watch too and invalidate Memory's armed
  // read-watch bitmap whenever any notify_on_read bit was cleared so resolve
  // read-watch tracking re-arms on the next resolve instead of staying blind
  // (#163).
  bool any_read_watch_cleared = false;
  for (uint32_t i = block_index_first; i <= block_index_last; ++i) {
    uint64_t mask = 0;
    if (i == block_index_first) {
      mask |= (uint64_t(1) << (system_page_first & 63)) - 1;
    }
    if (i == block_index_last && (system_page_last & 63) != 63) {
      mask |= ~((uint64_t(1) << ((system_page_last & 63) + 1)) - 1);
    }
    system_page_flags_[i].notify_on_invalidation &= mask;
    if (system_page_flags_[i].notify_on_read & ~mask) {
      any_read_watch_cleared = true;
      system_page_flags_[i].notify_on_read &= mask;
    }
  }
  if (any_read_watch_cleared) {
    const uint32_t cleared_phys_start =
        xe::sat_sub(system_page_first << system_page_shift_,
                    host_address_offset()) +
        physical_address_offset;
    const uint32_t cleared_phys_length = std::min(
        xe::sat_sub((system_page_last << system_page_shift_) + system_page_size_,
                    host_address_offset()) +
            physical_address_offset - cleared_phys_start,
        heap_size_ - (cleared_phys_start - physical_address_offset));
    memory_->ClearPhysicalReadWatchArmed(cleared_phys_start,
                                         cleared_phys_length);
  }

  return true;
}

uint32_t PhysicalHeap::GetPhysicalAddress(uint32_t address) const {
  assert_true(address >= heap_base_);
  address -= heap_base_;
  assert_true(address < heap_size_);
  if (heap_base_ >= 0xE0000000) {
    address += 0x1000;
  }
  return address;
}

void PhysicalHeap::DisarmReadWatches(uint32_t physical_address,
                                     uint32_t length) {
  if (!length) {
    return;
  }
  uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
  if (physical_address < physical_address_offset) {
    if (physical_address_offset - physical_address >= length) {
      return;
    }
    length -= physical_address_offset - physical_address;
    physical_address = physical_address_offset;
  }
  uint32_t heap_relative_address = physical_address - physical_address_offset;
  if (heap_relative_address >= heap_size_) {
    return;
  }
  length = std::min(length, heap_size_ - heap_relative_address);
  if (length == 0) {
    return;
  }

  uint32_t system_page_first =
      (heap_relative_address + host_address_offset()) >> system_page_shift_;
  uint32_t system_page_last =
      (heap_relative_address + length - 1 + host_address_offset()) >>
      system_page_shift_;
  system_page_last = std::min(system_page_last, system_page_count_ - 1);
  assert_true(system_page_first <= system_page_last);

  auto global_lock = global_critical_region_.Acquire();
  uint8_t* protect_base = membase_ + heap_base_;
  uint32_t run_start = UINT32_MAX;
  xe::memory::PageAccess run_access = xe::memory::PageAccess::kNoAccess;
  for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
    SystemPageFlagsBlock& blk = system_page_flags_[i >> 6];
    const uint64_t bit = uint64_t(1) << (i & 63);
    if (blk.notify_on_read & bit) {
      blk.notify_on_read &= ~bit;
      if (!skip_host_protect_) {
        xe::memory::PageAccess access;
        if (blk.notify_on_invalidation & bit) {
          access = xe::memory::PageAccess::kReadOnly;
        } else {
#if XE_PLATFORM_WIN32
          access = SystemPageGuestAccess(i);
#else
          const xe::memory::PageAccess local_access = SystemPageGuestAccess(i);
          access = local_access != xe::memory::PageAccess::kNoAccess
                       ? local_access
                       : xe::memory::PageAccess::kReadWrite;
#endif
        }
        if (run_start == UINT32_MAX) {
          run_start = i;
          run_access = access;
        } else if (access != run_access) {
          xe::memory::Protect(
              protect_base + (size_t(run_start) << system_page_shift_),
              size_t(i - run_start) << system_page_shift_, run_access);
          CountAccessCallbackProtect(true, i - run_start);
          run_start = i;
          run_access = access;
        }
      }
    } else if (run_start != UINT32_MAX) {
      xe::memory::Protect(
          protect_base + (size_t(run_start) << system_page_shift_),
          size_t(i - run_start) << system_page_shift_, run_access);
      CountAccessCallbackProtect(true, i - run_start);
      run_start = UINT32_MAX;
    }
  }
  if (run_start != UINT32_MAX) {
    xe::memory::Protect(
        protect_base + (size_t(run_start) << system_page_shift_),
        size_t(system_page_last + 1 - run_start) << system_page_shift_,
        run_access);
    CountAccessCallbackProtect(true, system_page_last + 1 - run_start);
  }
}

void PhysicalHeap::ResetWriteWatches() {
  bool any_read_watch = false;
  if (skip_host_protect_) {
    for (auto& block : system_page_flags_) {
      if (block.notify_on_read != 0) {
        any_read_watch = true;
      }
      block.notify_on_invalidation = 0;
      block.notify_on_read = 0;
    }
    if (any_read_watch && memory_) {
      memory_->ClearPhysicalReadWatchArmed(GetPhysicalAddress(heap_base_),
                                           heap_size_);
    }
    return;
  }
  uint8_t* protect_base = membase_ + heap_base_;
  uint32_t run_start = UINT32_MAX;
  xe::memory::PageAccess run_access = xe::memory::PageAccess::kNoAccess;
  for (uint32_t i = 0; i < system_page_count_; ++i) {
    SystemPageFlagsBlock& blk = system_page_flags_[i >> 6];
    const uint64_t bit = uint64_t(1) << (i & 63);
    const bool watched =
        ((blk.notify_on_invalidation | blk.notify_on_read) & bit) != 0;
    if (watched) {
      const bool had_read_watch = (blk.notify_on_read & bit) != 0;
      if (had_read_watch) {
        any_read_watch = true;
      }
      blk.notify_on_invalidation &= ~bit;
      blk.notify_on_read &= ~bit;
      xe::memory::PageAccess access =
          had_read_watch ? SystemPageReadWatchGuestAccess(i)
                         : SystemPageGuestAccess(i);
#if !XE_PLATFORM_WIN32
      if (had_read_watch && access == xe::memory::PageAccess::kNoAccess) {
        access = xe::memory::PageAccess::kReadWrite;
      }
#endif
      if (run_start == UINT32_MAX) {
        run_start = i;
        run_access = access;
      } else if (access != run_access) {
        xe::memory::Protect(
            protect_base + (size_t(run_start) << system_page_shift_),
            size_t(i - run_start) << system_page_shift_, run_access);
        run_start = i;
        run_access = access;
      }
    } else if (run_start != UINT32_MAX) {
      xe::memory::Protect(
          protect_base + (size_t(run_start) << system_page_shift_),
          size_t(i - run_start) << system_page_shift_, run_access);
      run_start = UINT32_MAX;
    }
  }
  if (run_start != UINT32_MAX) {
    xe::memory::Protect(
        protect_base + (size_t(run_start) << system_page_shift_),
        size_t(system_page_count_ - run_start) << system_page_shift_,
        run_access);
  }
  if (any_read_watch && memory_) {
    memory_->ClearPhysicalReadWatchArmed(GetPhysicalAddress(heap_base_),
                                         heap_size_);
  }
}

}  // namespace xe
