/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_MEMORY_H_
#define XENIA_MEMORY_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe {

// Lock-free 16 KiB atomic bitmap tracking which 4 KiB guest physical pages
// currently have an active read-watch (notify_on_read) across the physical
// heaps. Set by Memory::EnablePhysicalMemoryAccessCallbacks(..., true) and
// cleared by PhysicalHeap::TriggerCallbacks whenever a CPU write (or read
// fault) clears notify_on_read, so resolve read-watch tracking can re-arm
// instead of staying permanently blind after a CPU write (#163).
class PhysicalReadWatchBitmap {
 public:
  static constexpr uint32_t kPhysicalMemoryMask = 0x1FFFFFFFu;
  static constexpr uint32_t kPhysicalMemorySize = 0x20000000u;
  static constexpr uint32_t kPageShift = 12u;
  static constexpr uint32_t kPageCount = kPhysicalMemorySize >> kPageShift;
  static constexpr uint32_t kWordCount = kPageCount / 64u;

  PhysicalReadWatchBitmap() { ClearAll(); }

  void ClearAll() {
    for (uint32_t i = 0; i < kWordCount; ++i) {
      armed_[i].store(0u, std::memory_order_release);
    }
  }

  void MarkArmed(uint32_t physical_address, uint32_t length) {
    uint32_t first_page = 0;
    uint32_t last_page = 0;
    if (!ComputePageRange(physical_address, length, first_page, last_page)) {
      return;
    }
    const uint32_t first_word = first_page >> 6;
    const uint32_t last_word = last_page >> 6;
    for (uint32_t w = first_word; w <= last_word; ++w) {
      const uint64_t mask = WordMask(w, first_page, last_page);
      armed_[w].fetch_or(mask, std::memory_order_seq_cst);
    }
  }

  void ClearArmed(uint32_t physical_address, uint32_t length) {
    uint32_t first_page = 0;
    uint32_t last_page = 0;
    if (!ComputePageRange(physical_address, length, first_page, last_page)) {
      return;
    }
    const uint32_t first_word = first_page >> 6;
    const uint32_t last_word = last_page >> 6;
    for (uint32_t w = first_word; w <= last_word; ++w) {
      const uint64_t mask = WordMask(w, first_page, last_page);
      armed_[w].fetch_and(~mask, std::memory_order_seq_cst);
    }
  }

  bool AreAllPagesArmed(uint32_t physical_address, uint32_t length) const {
    uint32_t first_page = 0;
    uint32_t last_page = 0;
    if (!ComputePageRange(physical_address, length, first_page, last_page)) {
      return true;
    }
    const uint32_t first_word = first_page >> 6;
    const uint32_t last_word = last_page >> 6;
    for (uint32_t w = first_word; w <= last_word; ++w) {
      const uint64_t mask = WordMask(w, first_page, last_page);
      if ((armed_[w].load(std::memory_order_acquire) & mask) != mask) {
        return false;
      }
    }
    return true;
  }

 private:
  static bool ComputePageRange(uint32_t physical_address, uint32_t length,
                               uint32_t& first_page, uint32_t& last_page) {
    if (!length) {
      return false;
    }
    const uint32_t phys = physical_address & kPhysicalMemoryMask;
    first_page = phys >> kPageShift;
    if (first_page >= kPageCount) {
      return false;
    }
    const uint64_t end_excl = std::min<uint64_t>(
        uint64_t(phys) + uint64_t(length), kPhysicalMemorySize);
    if (end_excl <= phys) {
      return false;
    }
    last_page = static_cast<uint32_t>((end_excl - 1u) >> kPageShift);
    return true;
  }

  static uint64_t WordMask(uint32_t word_index, uint32_t first_page,
                           uint32_t last_page) {
    const uint32_t word_base = word_index << 6;
    const uint32_t lo = first_page > word_base ? first_page - word_base : 0u;
    const uint32_t hi =
        last_page < word_base + 63u ? last_page - word_base : 63u;
    const uint32_t span = hi - lo + 1u;
    return span >= 64u ? ~UINT64_C(0) : (((UINT64_C(1) << span) - 1u) << lo);
  }

  std::array<std::atomic<uint64_t>, kWordCount> armed_;
};

// Shrinks an expanded write-unwatch system-page range [first, last] so it never
// crosses read-watched pages (notify_on_read != 0) outside the actual faulting
// range [orig_first, orig_last]. Prevents coalesced writes to adjacent pages
// from silently disarming read-watched resolve targets (#163).
template <typename ReadWatchWordFn>
inline void ClampSystemPageRangeAvoidingReadWatch(
    uint32_t orig_first, uint32_t orig_last, uint32_t& first, uint32_t& last,
    ReadWatchWordFn&& get_notify_on_read_word) {
  if (first < orig_first) {
    uint32_t p = orig_first - 1u;
    for (;;) {
      const uint32_t block = p >> 6;
      const uint32_t block_base = block << 6;
      const uint32_t lo = first > block_base ? first - block_base : 0u;
      const uint32_t hi = p - block_base;
      const uint32_t span = hi - lo + 1u;
      const uint64_t mask =
          span >= 64u ? ~UINT64_C(0) : (((UINT64_C(1) << span) - 1u) << lo);
      const uint64_t rw = get_notify_on_read_word(block) & mask;
      if (rw != 0u) {
        const uint32_t highest_bit = 63u - uint32_t(std::countl_zero(rw));
        first = block_base + highest_bit + 1u;
        break;
      }
      if (block_base <= first) {
        break;
      }
      p = block_base - 1u;
    }
  }
  if (last > orig_last) {
    uint32_t p = orig_last + 1u;
    while (p <= last) {
      const uint32_t block = p >> 6;
      const uint32_t block_base = block << 6;
      const uint32_t lo = p - block_base;
      const uint32_t hi = last < block_base + 63u ? last - block_base : 63u;
      const uint32_t span = hi - lo + 1u;
      const uint64_t mask =
          span >= 64u ? ~UINT64_C(0) : (((UINT64_C(1) << span) - 1u) << lo);
      const uint64_t rw = get_notify_on_read_word(block) & mask;
      if (rw != 0u) {
        const uint32_t lowest_bit = uint32_t(std::countr_zero(rw));
        last = block_base + lowest_bit - 1u;
        break;
      }
      if (block_base + 63u >= last) {
        break;
      }
      p = block_base + 64u;
    }
  }
}

// Computes the system-page-aligned host offset span [out_host_start,
// out_host_end) relative to (membase + heap_base) for guest pages
// [start_page, start_page + page_count). Uses 64-bit arithmetic and never
// subtracts host_address_offset from the aligned host offset (fixing a
// 32-bit underflow / off-by-offset bug on vE0000000 where
// host_address_offset == 0x1000).
inline bool ComputeHostProtectSpan(uint32_t start_page, uint32_t page_count,
                                   uint32_t total_pages,
                                   uint32_t page_size_shift,
                                   uint32_t host_address_offset,
                                   uint32_t sys_page_size,
                                   uint64_t& out_host_start,
                                   uint64_t& out_host_end) {
  if (!page_count || !sys_page_size || start_page >= total_pages) {
    return false;
  }
  const uint32_t end_page =
      std::min<uint32_t>(total_pages, start_page + page_count);
  if (end_page <= start_page) {
    return false;
  }
  const uint64_t sys_mask = uint64_t(sys_page_size) - 1u;
  const uint64_t first_guest_offset = uint64_t(start_page) << page_size_shift;
  const uint64_t last_guest_offset =
      (uint64_t(end_page) << page_size_shift) - 1u;
  out_host_start =
      (first_guest_offset + uint64_t(host_address_offset)) & ~sys_mask;
  out_host_end =
      ((last_guest_offset + uint64_t(host_address_offset)) & ~sys_mask) +
      uint64_t(sys_page_size);
  return out_host_end > out_host_start;
}

// Computes the required size of the primary memfd/pagefile mapping_.
// When an external physical OPAQUE_FD backs offsets >= 0x100000000, the
// primary mapping only needs the 4 GiB virtual window (0x100000000) instead
// of 4.5 GiB + granularity, avoiding an unused 512 MiB physical tail.
inline constexpr uint64_t ComputePrimaryMappingSize(
    bool has_external_physical_fd, uint64_t allocation_granularity) {
  const uint64_t gran =
      allocation_granularity > 0u ? allocation_granularity : uint64_t{0x1000u};
  const uint64_t raw_size =
      has_external_physical_fd ? uint64_t{0x100000000ull}
                               : (uint64_t{0x120000000ull} + gran);
  return ((raw_size + gran - 1u) / gran) * gran;
}

// Computes the inclusive guest physical byte span [out_phys_first,
// out_phys_last] covered by `system_page_number` in a physical alias heap
// (accounting for `host_address_offset` and `physical_address_offset`, e.g.
// 0x1000 on vE0000000 for both 4 KiB and 16 KiB host pages). Returns false
// when the system page does not overlap [0, heap_size).
inline bool ComputePhysicalSystemPageSpan(
    uint32_t system_page_number, uint32_t system_page_size,
    uint32_t system_page_shift, uint32_t host_address_offset,
    uint32_t heap_size, uint32_t physical_address_offset,
    uint32_t& out_phys_first, uint32_t& out_phys_last) {
  if (!system_page_size || !heap_size) {
    return false;
  }
  const uint32_t system_base = system_page_number << system_page_shift;
  const uint32_t system_last = system_base + (system_page_size - 1u);
  if (system_last < host_address_offset) {
    return false;
  }
  const uint32_t rel_first = system_base > host_address_offset
                                 ? (system_base - host_address_offset)
                                 : 0u;
  if (rel_first >= heap_size) {
    return false;
  }
  const uint32_t rel_last =
      std::min(system_last - host_address_offset, heap_size - 1u);
  out_phys_first = physical_address_offset + rel_first;
  out_phys_last = physical_address_offset + rel_last;
  return true;
}

}  // namespace xe

#if !defined(XENIA_MEMORY_READWATCH_PURE_LOGIC_ONLY)

#include "xenia/base/memory.h"
#include "xenia/base/mutex.h"
#include "xenia/cpu/mmio_handler.h"
#include "xenia/guest_pointers.h"
#include "xenia/guest_ram_opaque_fd.h"
namespace xe {
class ByteStream;
}  // namespace xe

namespace xe {

class Memory;

enum SystemHeapFlag : uint32_t {
  kSystemHeapVirtual = 1 << 0,
  kSystemHeapPhysical = 1 << 1,

  kSystemHeapDefault = kSystemHeapVirtual,
};

enum class HeapType : uint8_t {
  kGuestVirtual,
  kGuestXex,
  kGuestPhysical,
  kHostPhysical,
};

enum MemoryAllocationFlag : uint32_t {
  kMemoryAllocationReserve = 1 << 0,
  kMemoryAllocationCommit = 1 << 1,
};

enum MemoryProtectFlag : uint32_t {
  kMemoryProtectRead = 1 << 0,
  kMemoryProtectWrite = 1 << 1,
  kMemoryProtectNoCache = 1 << 2,
  kMemoryProtectWriteCombine = 1 << 3,

  kMemoryProtectNoAccess = 0,
};

// Write-combine memory is CPU-writable (for GPU uploads), so treat it
// as writable alongside the regular write flag.
inline bool IsWritableProtect(uint32_t protect) {
  return (protect & kMemoryProtectWrite) ||
         (protect & kMemoryProtectWriteCombine);
}

inline xe::memory::PageAccess ToPageAccess(uint32_t protect) {
  bool is_writable = IsWritableProtect(protect);

  if ((protect & kMemoryProtectRead) && !is_writable) {
    return xe::memory::PageAccess::kReadOnly;
  } else if ((protect & kMemoryProtectRead) && is_writable) {
    return xe::memory::PageAccess::kReadWrite;
  } else {
    return xe::memory::PageAccess::kNoAccess;
  }
}

// Equivalent to the Win32 MEMORY_BASIC_INFORMATION struct.
struct HeapAllocationInfo {
  // A pointer to the base address of the region of pages.
  uint32_t base_address;
  // A pointer to the base address of a range of pages allocated by the
  // VirtualAlloc function. The page pointed to by the BaseAddress member is
  // contained within this allocation range.
  uint32_t allocation_base;
  // The memory protection option when the region was initially allocated.
  uint32_t allocation_protect;
  // The size specified when the region was initially allocated, in bytes.
  uint32_t allocation_size;
  // The size of the region beginning at the base address in which all pages
  // have identical attributes, in bytes.
  uint32_t region_size;
  // The state of the pages in the region (commit/free/reserve).
  uint32_t state;
  // The access protection of the pages in the region.
  uint32_t protect;
};

// Describes a single page in the page table.
union PageEntry {
  uint64_t qword;
  struct {
    // Base address of the allocated region in 4k pages.
    uint32_t base_address : 20;
    // Total number of pages in the allocated region in 4k pages.
    uint32_t region_page_count : 20;
    // Protection bits specified during region allocation.
    // Composed of bits from MemoryProtectFlag.
    uint32_t allocation_protect : 4;
    // Current protection bits as of the last Protect.
    // Composed of bits from MemoryProtectFlag.
    uint32_t current_protect : 4;
    // Allocation state of the page as a MemoryAllocationFlag bit mask.
    uint32_t state : 2;
    // Set once a commit has initialized the page. Decommit and release keep it
    // because the page holds data from then on.
    uint32_t initialized : 1;
    uint32_t reserved : 13;
  };
};

// Heap abstraction for page-based allocation.
class BaseHeap {
 public:
  virtual ~BaseHeap();

  // Offset of the heap in relative to membase, without host_address_offset
  // adjustment.
  uint32_t heap_base() const { return heap_base_; }

  // Length of the heap range.
  uint32_t heap_size() const { return heap_size_; }

  // Size of each page within the heap range in bytes.
  uint32_t page_size() const { return page_size_; }

  // Amount of pages assigned to heap
  uint32_t total_page_count() const { return uint32_t(page_table_.size()); }

  // Sum of unreserved pages in heap
  uint32_t unreserved_page_count() const { return unreserved_page_count_; }

  // Sum of reserved pages in heap
  uint32_t reserved_page_count() const {
    return total_page_count() - unreserved_page_count();
  }

  // Type of specified heap
  HeapType heap_type() const { return heap_type_; }

  // Set only via Memory::SetPhysicalAliasSkipHostProtect.
  bool skip_host_protect() const { return skip_host_protect_; }
  void set_skip_host_protect(bool value) { skip_host_protect_ = value; }

  // Offset added to the virtual addresses to convert them to host addresses
  // (not including membase).
  uint32_t host_address_offset() const { return host_address_offset_; }

  template <typename T = uint8_t*>
  inline T TranslateRelative(size_t relative_address) const {
    return reinterpret_cast<T>(membase_ + heap_base_ + host_address_offset_ +
                               relative_address);
  }

  // Disposes and decommits all memory and clears the page table.
  virtual void Dispose();

  // Dumps information about all allocations within the heap to the log.
  void DumpMap();

  // Allocates pages with the given properties and allocation strategy.
  // This can reserve and commit the pages as well as set protection modes.
  // This will fail if not enough contiguous pages can be found.
  virtual bool Alloc(uint32_t size, uint32_t alignment,
                     uint32_t allocation_type, uint32_t protect, bool top_down,
                     uint32_t* out_address);

  // Allocates pages at the given address.
  // This can reserve and commit the pages as well as set protection modes.
  // This will fail if the pages are already allocated.
  virtual bool AllocFixed(uint32_t base_address, uint32_t size,
                          uint32_t alignment, uint32_t allocation_type,
                          uint32_t protect);

  // Allocates pages at an address within the given address range.
  // This can reserve and commit the pages as well as set protection modes.
  // This will fail if not enough contiguous pages can be found.
  virtual bool AllocRange(uint32_t low_address, uint32_t high_address,
                          uint32_t size, uint32_t alignment,
                          uint32_t allocation_type, uint32_t protect,
                          bool top_down, uint32_t* out_address);

  virtual bool AllocSystemHeap(uint32_t size, uint32_t alignment,
                               uint32_t allocation_type, uint32_t protect,
                               bool top_down, uint32_t* out_address);
  // Decommits pages in the given range.
  // Partial overlapping pages will also be decommitted.
  virtual bool Decommit(uint32_t address, uint32_t size);

  // Decommits and releases pages in the given range.
  // Partial overlapping pages will also be released.
  virtual bool Release(uint32_t address, uint32_t* out_region_size = nullptr);

  // The runs of the range whose pages no commit has initialized since the heap
  // was reset. Marks the whole range initialized.
  std::vector<std::pair<uint32_t, uint32_t>> TakeUninitializedRuns(
      uint32_t address, uint32_t size);

  // Modifies the protection mode of pages within the given range.
  virtual bool Protect(uint32_t address, uint32_t size, uint32_t protect,
                       uint32_t* old_protect = nullptr);

  // Queries information about the given region of pages.
  bool QueryRegionInfo(uint32_t base_address, HeapAllocationInfo* out_info);
  // The same, but the region size is only measured up to max_size bytes (the
  // pages it spans) - for checking whether a range fits in a region without
  // walking the rest of a large one.
  bool QueryRegionInfoUpTo(uint32_t base_address, uint32_t max_size,
                           HeapAllocationInfo* out_info);

  // Queries the size of the region containing the given address.
  bool QuerySize(uint32_t address, uint32_t* out_size);

  // Queries the base and size of a region containing the given address.
  bool QueryBaseAndSize(uint32_t* in_out_address, uint32_t* out_size);

  // Queries the current protection mode of the region containing the given
  // address.
  bool QueryProtect(uint32_t address, uint32_t* out_protect);
  // The same without the global lock, for diagnostics on hot paths: the
  // answer may be a moment stale.
  bool QueryProtectUnlocked(uint32_t address, uint32_t* out_protect) const;

  // Whether no page of the range is reserved or committed in this heap (false
  // for a range outside it).
  virtual bool IsRangeUnallocated(uint32_t address, uint32_t size);

  // Whether the page holding |address| is committed.
  bool IsPageCommitted(uint32_t address);

  // Queries the currently strictest readability and writability for the entire
  // range.
  xe::memory::PageAccess QueryRangeAccess(uint32_t low_address,
                                          uint32_t high_address);

  // Lock-free / async-signal-safe query returning the most permissive access
  // across committed pages in [low_address, high_address]. Caller must hold
  // global_critical_region_.
  xe::memory::PageAccess QueryRangeMaxAccessLocked(
      uint32_t low_address, uint32_t high_address) const {
    if (low_address > high_address || low_address < heap_base_ ||
        (high_address - heap_base_) >= heap_size_) {
      return xe::memory::PageAccess::kNoAccess;
    }
    const uint32_t low_page = (low_address - heap_base_) >> page_size_shift_;
    const uint32_t high_page = (high_address - heap_base_) >> page_size_shift_;
    if (low_page >= page_table_.size()) {
      return xe::memory::PageAccess::kNoAccess;
    }
    const uint32_t clamped_high =
        std::min(high_page, uint32_t(page_table_.size()) - 1u);
    xe::memory::PageAccess max_access = xe::memory::PageAccess::kNoAccess;
    for (uint32_t i = low_page; i <= clamped_high; ++i) {
      const PageEntry& entry = page_table_[i];
      if (!(entry.state & kMemoryAllocationCommit)) {
        continue;
      }
      const xe::memory::PageAccess page_access =
          ToPageAccess(entry.current_protect);
      if (page_access == xe::memory::PageAccess::kReadWrite) {
        return xe::memory::PageAccess::kReadWrite;
      }
      if (page_access == xe::memory::PageAccess::kReadOnly) {
        max_access = xe::memory::PageAccess::kReadOnly;
      }
    }
    return max_access;
  }

  bool Save(ByteStream* stream);
  bool Restore(ByteStream* stream);
  bool SavePageTable(ByteStream* stream);
  bool RestorePageTable(ByteStream* stream, bool reapply_host_protect = true);

  void Reset();

 protected:
  BaseHeap();

  void Initialize(Memory* memory, uint8_t* membase, HeapType heap_type,
                  uint32_t heap_base, uint32_t heap_size, uint32_t page_size,
                  uint32_t host_address_offset = 0);

  // Rebuilds free_blocks_ by scanning page_table_. Used after Restore.
  void RebuildFreeBlocks();
  void ReapplyHostProtectForGuestRange(uint32_t start_page,
                                       uint32_t page_count);

  // Removes (or splits) the free block covering the given page range.
  void RemoveFreeBlock(uint32_t start_page, uint32_t page_count);

  // Inserts a free block and coalesces with adjacent free blocks.
  void InsertFreeBlock(uint32_t start_page, uint32_t page_count);

  // Guest protection updates page_table_ but not the host mapping. Set on the
  // physical alias while a GPU import holds a page pin over it.
  bool skip_host_protect_ = false;

  Memory* memory_;
  uint8_t* membase_;
  HeapType heap_type_;
  uint32_t heap_base_;
  uint32_t heap_size_;
  uint32_t page_size_;
  uint32_t page_size_shift_;
  uint32_t host_address_offset_;
  uint32_t unreserved_page_count_;
  xe::global_critical_region global_critical_region_;
  std::vector<PageEntry> page_table_;

  // Auxiliary free block tracker: maps start_page -> count of contiguous free
  // pages. Kept in sync with page_table_ mutations. Not serialized.
  std::map<uint32_t, uint32_t> free_blocks_;
};

// Normal heap allowing allocations from guest virtual address ranges.
class VirtualHeap : public BaseHeap {
 public:
  VirtualHeap();
  ~VirtualHeap() override;

  // Initializes the heap properties and allocates the page table.
  void Initialize(Memory* memory, uint8_t* membase, HeapType heap_type,
                  uint32_t heap_base, uint32_t heap_size, uint32_t page_size);
};

// Diagnostics: the page protection changes made for the physical memory
// access callbacks since the previous call - by enabling them (the GPU side
// watching ranges it has uploaded or written) and by access violations
// removing them (invalidation and read callbacks).
struct AccessCallbackProtectStats {
  uint64_t protect_calls = 0;
  uint64_t protect_pages = 0;
  uint64_t triggers = 0;
  uint64_t unprotect_calls = 0;
  uint64_t unprotect_pages = 0;
};
AccessCallbackProtectStats TakeAccessCallbackProtectStats();

// A heap for ranges of memory that are mapped to physical ranges.
// Physical ranges are used by the audio and graphics subsystems representing
// hardware wired directly to memory in the console.
//
// The physical heap and the behavior of sharing pages with virtual pages is
// implemented by having a 'parent' heap that is used to perform allocation in
// the guest virtual address space 1:1 with the physical address space.
class PhysicalHeap : public BaseHeap {
 public:
  PhysicalHeap();
  ~PhysicalHeap() override;

  // Initializes the heap properties and allocates the page table.
  void Initialize(Memory* memory, uint8_t* membase, HeapType heap_type,
                  uint32_t heap_base, uint32_t heap_size, uint32_t page_size,
                  VirtualHeap* parent_heap);

  bool Alloc(uint32_t size, uint32_t alignment, uint32_t allocation_type,
             uint32_t protect, bool top_down, uint32_t* out_address) override;
  bool AllocFixed(uint32_t base_address, uint32_t size, uint32_t alignment,
                  uint32_t allocation_type, uint32_t protect) override;
  bool AllocRange(uint32_t low_address, uint32_t high_address, uint32_t size,
                  uint32_t alignment, uint32_t allocation_type,
                  uint32_t protect, bool top_down,
                  uint32_t* out_address) override;
  bool AllocSystemHeap(uint32_t size, uint32_t alignment,
                       uint32_t allocation_type, uint32_t protect,
                       bool top_down, uint32_t* out_address) override;
  bool Decommit(uint32_t address, uint32_t size) override;
  bool Release(uint32_t base_address,
               uint32_t* out_region_size = nullptr) override;
  bool Protect(uint32_t address, uint32_t size, uint32_t protect,
               uint32_t* old_protect = nullptr) override;

  // Also unallocated in the heap this one aliases.
  bool IsRangeUnallocated(uint32_t address, uint32_t size) override;

  void EnableAccessCallbacks(uint32_t physical_address, uint32_t length,
                             bool enable_invalidation_notifications,
                             bool enable_data_providers);
  template <bool enable_invalidation_notifications, bool enable_data_providers>
  XE_NOINLINE void EnableAccessCallbacksInner(
      const uint32_t system_page_first, const uint32_t system_page_last,
      xe::memory::PageAccess protect_access) XE_RESTRICT;

  // Returns true if any page in the range was watched. With
  // invalidate_unwatched the callbacks are raised even when no watch is armed,
  // for a caller that knows the range is about to change rather than one
  // reacting to a fault.
  bool TriggerCallbacks(global_unique_lock_type global_lock_locked_once,
                        uint32_t virtual_address, uint32_t length,
                        bool is_write, bool unwatch_exact_range,
                        bool unprotect = true,
                        bool invalidate_unwatched = false);

  uint32_t GetPhysicalAddress(uint32_t address) const;

  // The 0-512mb heap every physical allocation is recorded in.
  BaseHeap* parent_heap() const { return parent_heap_; }

  // Clears all write/read watch bits and restores host protection on this
  // physical view to match guest page_table_ permissions.
  void ResetWriteWatches();

  // Clears notify_on_read for [physical_address, physical_address + length) on
  // this physical view and restores host protection (kReadOnly if write-watched,
  // otherwise guest/base POSIX protection). Used on Decommit/Release so freed
  // physical ranges never leave orphaned PROT_NONE pages on alias views.
  void DisarmReadWatches(uint32_t physical_address, uint32_t length);

  uint32_t SystemPagenumToGuestPagenum(uint32_t num) const {
    uint32_t system_base = num << system_page_shift_;
    uint32_t offset = host_address_offset();
    if (system_base < offset) {
      return 0;
    }
    return (system_base - offset) >> page_size_shift_;
  }

  // The most permissive guest access of the guest pages a system page covers.
  // Protection has system page granularity and BaseHeap::Protect resolves a
  // system page the same way, so anything deciding on protection has to agree
  // with it - the host page can be larger than the guest page. Inline, called
  // per page in the arming loop.
  xe::memory::PageAccess SystemPageGuestAccess(
      uint32_t system_page_number) const {
    uint32_t offset = host_address_offset();
    uint32_t system_base = system_page_number << system_page_shift_;
    uint32_t system_last = system_base + (system_page_size_ - 1);
    if (system_last < offset) {
      return xe::memory::PageAccess::kNoAccess;
    }
    uint32_t guest_page_first =
        system_base > offset ? (system_base - offset) >> page_size_shift_ : 0;
    uint32_t guest_page_count = uint32_t(page_table_.size());
    if (guest_page_first >= guest_page_count) {
      return xe::memory::PageAccess::kNoAccess;
    }
    uint32_t guest_page_last = (system_last - offset) >> page_size_shift_;
    if (guest_page_last >= guest_page_count) {
      guest_page_last = guest_page_count - 1;
    }
    xe::memory::PageAccess access = xe::memory::PageAccess::kNoAccess;
    for (uint32_t i = guest_page_first; i <= guest_page_last; ++i) {
      xe::memory::PageAccess page_access =
          ToPageAccess(page_table_[i].current_protect);
      if (page_access == xe::memory::PageAccess::kReadWrite) {
        return xe::memory::PageAccess::kReadWrite;
      }
      if (page_access == xe::memory::PageAccess::kReadOnly) {
        access = xe::memory::PageAccess::kReadOnly;
      }
    }
    return access;
  }

  // Effective guest access for physical read-watch arming/downgrading on this
  // view. Uses this heap's own page_table_ first; on POSIX/Android where all
  // three physical alias views (vA0000000, vC0000000, vE0000000) are mapped
  // PROT_READ|PROT_WRITE over the same 512 MiB physical mapping while
  // allocations only populate one alias page_table_, falls back to
  // parent_heap_ (lock-free, caller holds global_critical_region_) so
  // cross-alias CPU reads still fault and downgrade cleanly (#163).
  xe::memory::PageAccess SystemPageReadWatchGuestAccess(
      uint32_t system_page_number) const {
    xe::memory::PageAccess access = SystemPageGuestAccess(system_page_number);
#if !XE_PLATFORM_WIN32
    if (access != xe::memory::PageAccess::kNoAccess || !parent_heap_) {
      return access;
    }
    uint32_t phys_first = 0;
    uint32_t phys_last = 0;
    if (!ComputePhysicalSystemPageSpan(
            system_page_number, system_page_size_, system_page_shift_,
            host_address_offset(), heap_size_, GetPhysicalAddress(heap_base_),
            phys_first, phys_last)) {
      return xe::memory::PageAccess::kNoAccess;
    }
    access = parent_heap_->QueryRangeMaxAccessLocked(phys_first, phys_last);
#endif
    return access;
  }

 protected:
  VirtualHeap* parent_heap_;

  uint32_t system_page_size_;
  uint32_t system_page_count_;
  uint32_t system_page_shift_;
  uint32_t padding1_;

  struct SystemPageFlagsBlock {
    // Whether writing to each page should result trigger invalidation
    // callbacks.
    uint64_t notify_on_invalidation = 0;
    // Whether the first access of each page triggers read callbacks. These
    // pages are protected no-access. The watch is one-shot, cleared on access.
    uint64_t notify_on_read = 0;
  };
  // Protected by global_critical_region. Flags for each 64 system pages,
  // interleaved as blocks, so bit scan can be used to quickly extract ranges.
  std::vector<SystemPageFlagsBlock> system_page_flags_;
};

// Models the entire guest memory system on the console.
// This exposes interfaces to both virtual and physical memory and a TLB and
// page table for allocation, mapping, and protection.
//
// The memory is backed by a memory mapped file and is placed at a stable
// fixed address in the host address space (like 0x100000000). This allows
// efficient guest<->host address translations as well as easy sharing of the
// memory across various subsystems.
//
// The guest memory address space is split into several ranges that have varying
// properties such as page sizes, caching strategies, protections, and
// overlap with other ranges. Each range is represented by a BaseHeap of either
// VirtualHeap or PhysicalHeap depending on type. Heaps model the page tables
// and can handle reservation and committing of requested pages.
class Memory {
 public:
  Memory();
  ~Memory();

  // Initializes the memory system.
  // This may fail if the host address space could not be reserved or the
  // mapping to the file system fails.
  bool Initialize();

  // Resets all memory to zero and resets all allocations.
  void Reset();

  // Full file name and path of the memory-mapped file backing all memory.
  const std::filesystem::path& file_name() const { return file_name_; }

  // Base address of virtual memory in the host address space.
  // This is often something like 0x100000000.
  inline uint8_t* virtual_membase() const { return virtual_membase_; }

  // Translates a guest virtual address to a host address that can be accessed
  // as a normal pointer.
  // Note that the contents at the specified host address are big-endian.
  template <typename T = uint8_t*>
  inline T TranslateVirtual(uint32_t guest_address) const {
#if XE_PLATFORM_WIN32 == 1
    uint8_t* host_address = virtual_membase_ + guest_address;
    if (guest_address >= 0xE0000000) {
      host_address += 0x1000;
    }
    return reinterpret_cast<T>(host_address);
#else
    uint8_t* host_address = virtual_membase_ + guest_address;
    const auto heap = LookupHeap(guest_address);
    if (heap) {
      host_address += heap->host_address_offset();
    }
    return reinterpret_cast<T>(host_address);

#endif
  }
  template <typename T>
  inline T* TranslateVirtual(TypedGuestPointer<T> guest_address) {
    return TranslateVirtual<T*>(guest_address.m_ptr);
  }
  template <typename T>
  inline xe::be<T>* TranslateVirtualBE(uint32_t guest_address)
      XE_RESTRICT const {
    static_assert(!std::is_pointer_v<T> &&
                  sizeof(T) > 1);  // maybe assert is_integral?
    return TranslateVirtual<xe::be<T>*>(guest_address);
  }

  // Base address of physical memory in the host address space.
  // This is often something like 0x200000000.
  inline uint8_t* physical_membase() const { return physical_membase_; }

  // The file mapping backing all guest memory views. Lets a consumer map its
  // own separate view of guest RAM, e.g. to hand to a GPU heap import, without
  // colliding with the write-watch protection on the managed views.
  inline xe::memory::FileMappingHandle mapping_handle() const {
    return mapping_;
  }

  // Optional clean-room OPAQUE_FD backing for the 512 MiB physical RAM views
  // (>= 0x100000000ull). When inactive, all views share |mapping_|.
  bool has_external_physical_fd() const {
    return guest_ram_opaque_fd_ && guest_ram_opaque_fd_->is_valid() &&
           physical_mapping_ != xe::memory::kFileMappingHandleInvalid;
  }
  int external_physical_fd() const {
    return has_external_physical_fd() ? guest_ram_opaque_fd_->fd() : -1;
  }
  size_t external_physical_alloc_size() const {
    return has_external_physical_fd() ? guest_ram_opaque_fd_->alloc_size() : 0;
  }
  uint32_t external_physical_memory_features() const {
    return has_external_physical_fd()
               ? guest_ram_opaque_fd_->external_memory_features()
               : 0u;
  }
  bool external_physical_requires_dedicated() const {
    return has_external_physical_fd() &&
           guest_ram_opaque_fd_->requires_dedicated_allocation();
  }
  const std::array<uint8_t, GuestRamOpaqueFd::kUuidSize>&
  external_physical_device_uuid() const {
    static const std::array<uint8_t, GuestRamOpaqueFd::kUuidSize> kEmpty{};
    return has_external_physical_fd() ? guest_ram_opaque_fd_->device_uuid()
                                      : kEmpty;
  }
  const std::array<uint8_t, GuestRamOpaqueFd::kUuidSize>&
  external_physical_driver_uuid() const {
    static const std::array<uint8_t, GuestRamOpaqueFd::kUuidSize> kEmpty{};
    return has_external_physical_fd() ? guest_ram_opaque_fd_->driver_uuid()
                                      : kEmpty;
  }

  // Translates a guest physical address to a host address that can be accessed
  // as a normal pointer.
  // Note that the contents at the specified host address are big-endian.
  template <typename T = uint8_t*>
  inline T TranslatePhysical(uint32_t guest_address) const {
    return reinterpret_cast<T>(physical_membase_ +
                               (guest_address & 0x1FFFFFFF));
  }

  // Translates a host address to a guest virtual address.
  // Note that the contents at the returned host address are big-endian.
  uint32_t HostToGuestVirtual(const void* host_address) const;

  // Returns the guest physical address for the guest virtual address, or
  // UINT32_MAX if it can't be obtained.
  uint32_t GetPhysicalAddress(uint32_t address) const;

  // Zeros out a range of memory at the given guest address.
  void Zero(uint32_t address, uint32_t size);

  // Fills a range of guest memory with the given byte value.
  void Fill(uint32_t address, uint32_t size, uint8_t value);

  // Copies a non-overlapping range of guest memory (like a memcpy).
  void Copy(uint32_t dest, uint32_t src, uint32_t size);

  // Searches the given range of guest memory for a run of dword values in
  // big-endian order.
  uint32_t SearchAligned(uint32_t start, uint32_t end, const uint32_t* values,
                         size_t value_count);

  // Defines a memory-mapped IO (MMIO) virtual address range that when accessed
  // will trigger the specified read and write callbacks for dword read/writes.
  bool AddVirtualMappedRange(uint32_t virtual_address, uint32_t mask,
                             uint32_t size, void* context,
                             cpu::MMIOReadCallback read_callback,
                             cpu::MMIOWriteCallback write_callback);

  // Gets the defined MMIO range for the given virtual address, if any.
  cpu::MMIORange* LookupVirtualMappedRange(uint32_t virtual_address);

  // Physical memory access callbacks, two types of them.
  //
  // This is simple per-system-page protection without reference counting or
  // stored ranges. Whenever a watched page is accessed, all callbacks for it
  // are triggered. Also the only way to remove callbacks is to trigger them
  // somehow. Since there are no references from pages to individual callbacks,
  // there's no way to disable only a specific callback for a page. Also
  // callbacks may be triggered spuriously, and handlers should properly ignore
  // pages they don't care about.
  //
  // Once callbacks are triggered for a page, the page is not watched anymore
  // until requested again later. It is, however, unwatched only in one guest
  // view of physical memory (because different views may have different
  // protection for the same memory) - but it's rare when the same memory is
  // used with different guest page sizes, and it's okay to fire a callback more
  // than once.
  //
  // Only accessing the guest virtual memory views of physical memory triggers
  // callbacks - data providers, for instance, must write to the host physical
  // heap directly, otherwise their threads may infinitely await themselves.
  //
  // - Invalidation notifications:
  //
  // Protecting from writing. One-shot callbacks for invalidation of various
  // kinds of physical memory caches (such as the GPU copy of the memory).
  //
  // May be triggered for a single page (in case of a write access violation or
  // when need to synchronize data given by data providers) or for multiple
  // pages (like when memory is released, or explicitly to trigger callbacks
  // when host-side code can't rely on regular access violations, like when
  // accessing a file).
  //
  // Since granularity of callbacks is one single page, an invalidation
  // notification handler must invalidate the all the data stored in the touched
  // pages.
  //
  // Because large ranges (like whole framebuffers) may be written to and
  // exceptions are expensive, it's better to unprotect multiple pages as a
  // result of a write access violation, so the shortest common range returned
  // by all the invalidation callbacks (clamped to a sane range and also not to
  // touch pages with provider callbacks) is unprotected.
  //
  // - Data providers:
  //
  // TODO(Triang3l): Implement data providers - more complicated because they
  // will need to be able to release the global lock.

  // Returns start and length of the smallest physical memory region surrounding
  // the watched region that can be safely unwatched, if it doesn't matter,
  // return (0, UINT32_MAX).
  typedef std::pair<uint32_t, uint32_t> (*PhysicalMemoryInvalidationCallback)(
      void* context_ptr, uint32_t physical_address_start, uint32_t length,
      bool exact_range);
  // Returns a handle for unregistering or for skipping one notification handler
  // while triggering data providers.
  void* RegisterPhysicalMemoryInvalidationCallback(
      PhysicalMemoryInvalidationCallback callback, void* callback_context);
  // Unregisters a physical memory invalidation callback previously added with
  // RegisterPhysicalMemoryInvalidationCallback.
  void UnregisterPhysicalMemoryInvalidationCallback(void* callback_handle);

  // Called on the first CPU access of a page armed as a read watch (via
  // EnablePhysicalMemoryAccessCallbacks with data providers). The page is
  // downgraded and unwatched right after, so it fires once per arm. Must be
  // lightweight and non-blocking. It runs in the fault handler under the global
  // critical region.
  typedef void (*PhysicalMemoryReadCallback)(void* context_ptr,
                                             uint32_t physical_address_start,
                                             uint32_t length);
  void* RegisterPhysicalMemoryReadCallback(PhysicalMemoryReadCallback callback,
                                           void* callback_context);
  void UnregisterPhysicalMemoryReadCallback(void* callback_handle);

  // Enables physical memory access callbacks for the specified memory range,
  // snapped to system page boundaries.
  void EnablePhysicalMemoryAccessCallbacks(
      uint32_t physical_address, uint32_t length,
      bool enable_invalidation_notifications, bool enable_data_providers);

  // Disarms physical read watches across all three physical alias views
  // (vA0000000, vC0000000, vE0000000) and clears physical_read_watch_armed_
  // before a physical range is decommitted or released.
  void DisarmPhysicalReadWatches(uint32_t physical_address, uint32_t length);

  // Lock-free query: returns true iff every 4 KiB physical page in
  // [physical_address, physical_address + length) still has its read-watch
  // armed (not cleared by a CPU write or read fault since last enabled).
  bool ArePhysicalPagesReadWatched(uint32_t physical_address,
                                   uint32_t length) const {
    return physical_read_watch_armed_.AreAllPagesArmed(physical_address,
                                                       length);
  }

  // Keeps physical_membase_ writable while a GPU import pins it - any mprotect
  // there fails the next submit. Guest protection still applies to the physical
  // windows, and the alias never triggers access callbacks.
  void SetPhysicalAliasSkipHostProtect(bool skip);

  // Forces triggering of watch callbacks for a virtual address range if pages
  // are watched there and unwatching them. Returns whether any page was
  // watched. Must be called with global critical region locking depth of 1.
  // TODO(Triang3l): Implement data providers - this is why locking depth of 1
  // will be required in the future.
  bool TriggerPhysicalMemoryCallbacks(
      global_unique_lock_type global_lock_locked_once, uint32_t virtual_address,
      uint32_t length, bool is_write, bool unwatch_exact_range,
      bool unprotect = true);

  // Allocates virtual memory from the 'system' heap.
  // System memory is kept separate from game memory but is still accessible
  // using normal guest virtual addresses. Kernel structures and other internal
  // 'system' allocations should come from this heap when possible.
  uint32_t SystemHeapAlloc(uint32_t size, uint32_t alignment = 0x20,
                           uint32_t system_heap_flags = kSystemHeapDefault);

  // Frees memory allocated with SystemHeapAlloc.
  void SystemHeapFree(uint32_t address, uint32_t* out_region_size = nullptr);

  // Records the page table KeCreateUserMode was given, before the views exist.
  void SetUserPageTable(uint32_t descriptor_address);

  // What the page table says about a user mode address.
  enum class UserPageState {
    // Translated; out_physical_address holds the result.
    kMapped,
    // No entry for the page. The guest can fill one in.
    kNoEntry,
    // No table page covering the address. The guest can add one.
    kNoTable,
    // An entry names memory xenia doesn't keep physically, or there is no
    // table at all. Adding an entry won't help.
    kUnusable,
    // 4 KB entries that aren't physically contiguous across the 64 KB a host
    // view shows.
    kScattered,
    // The 64 KB a host view shows doesn't start on a physical 64 KB boundary,
    // as in the skewed segments past 0xE0000000.
    kUnaligned,
  };

  // How a user mode fault was handled.
  enum class UserFaultResult {
    // Not delivered to the guest.
    kNotTaken,
    // The guest's handler returned, so retry the access.
    kTaken,
    // |ex| was diverted, so the fault's own host frames are gone. User mode
    // continues elsewhere, or a thunk runs the handler and resumes the access
    // itself.
    kDiverted,
  };

  // Delivers a user mode access the page table can't satisfy to the guest.
  // |ex| gives the faulting host pc, and the hook may divert it.
  using UserFaultHook = UserFaultResult (*)(uint32_t fault_address,
                                            bool is_write, Exception* ex);
  void set_user_fault_hook(UserFaultHook hook) { user_fault_hook_.store(hook); }

  // Claims the address space user mode code runs in, which starts empty.
  bool EnableUserModeViews();

  // Drops every page mapped through the page table, which flushing the entire
  // TB does.
  void FlushUserPageTable();
  // Drops the pages mapped through the page table whose entries changed since
  // they were mapped, which flushing the user mode TB does.
  void FlushChangedUserPages();

  // Base of the user mode address space, null until it is created.
  inline uint8_t* user_virtual_membase() const {
    return user_virtual_membase_.load(std::memory_order_relaxed);
  }

  // The kernel address with the same contents as a user mode address.
  uint32_t UserModeKernelAddress(uint32_t user_address) {
    uint32_t physical_address;
    if (TranslateUserPage(user_address, &physical_address) ==
        UserPageState::kMapped) {
      if (IsKernelVirtualFrame(physical_address)) {
        return physical_address - kKernelVirtualFrameBias;
      }
      // The 0xA0000000 window shows every physical address the table can name.
      return 0xA0000000 + physical_address;
    }
    if (user_address - kUserAliasBase < kUserAliasSize) {
      return user_address + 0x80000000;
    }
    return user_address;
  }

  // The inverse of UserModeKernelAddress for the alias, which is all it covers.
  static uint32_t KernelModeUserAddress(uint32_t kernel_address) {
    if (kernel_address - 0xA0000000 < kUserAliasSize) {
      return kernel_address - 0x80000000;
    }
    return kernel_address;
  }

  // Gets the heap for the address space containing the given address.
  XE_NOALIAS
  const BaseHeap* LookupHeap(uint32_t address) const;
  XE_NOALIAS
  inline BaseHeap* LookupHeap(uint32_t address) {
    return const_cast<BaseHeap*>(
        const_cast<const Memory*>(this)->LookupHeap(address));
  }

  // Gets the heap with the given properties.
  BaseHeap* LookupHeapByType(bool physical, uint32_t page_size);

  // Gets the physical base heap.
  VirtualHeap* GetPhysicalHeap();

  void GetHeapsPageStatsSummary(const BaseHeap* const* provided_heaps,
                                size_t heaps_count, uint32_t& unreserved_pages,
                                uint32_t& reserved_pages, uint32_t& used_pages,
                                uint32_t& reserved_bytes);

  // Dumps a map of all allocated memory to the log.
  void DumpMap();

  bool Save(ByteStream* stream);
  bool Restore(ByteStream* stream);

  void SetMMIOExceptionRecordingCallback(cpu::MmioAccessRecordCallback callback,
                                         void* context);

 private:
#if XE_PLATFORM_MAC
  int MapViewsMac();
#endif
  int MapViews(uint8_t* mapping_base);
  void UnmapViews();
  xe::memory::FileMappingHandle ResolveMappingHandleAndOffset(
      uint64_t raw_file_offset, uint64_t* out_offset) const;
  bool ClaimUserWindow(uint8_t* user_membase);

  // The file offset the user mode address space shows at an address.
  uint64_t UserViewFileOffset(uint32_t user_address) const;
  // The file offset the kernel address space shows at an address.
  uint64_t KernelViewFileOffset(uint32_t kernel_address) const;
  // The CPU adds 4 KB to addresses at 0xE0000000 and above when the host maps
  // at a coarser granularity so a window offset there is 4 KB above the
  // address the page table names.
  uint32_t UserWindowSkew(uint32_t window_offset) const {
    return (system_allocation_granularity_ > 0x1000 &&
            window_offset >= 0xE0000000 + 0x1000)
               ? 0x1000
               : 0;
  }
  // The kind byte the descriptor gives the segment of |user_address|.
  uint8_t UserSegmentKind(uint32_t user_address);
  // The physical address the page table translates a user mode address to,
  // the PP and changed bits of its entry, and the host address of the entry.
  UserPageState TranslateUserPage(uint32_t user_address,
                                  uint32_t* out_physical_address,
                                  uint32_t* out_protection = nullptr,
                                  uint8_t** out_entry = nullptr);
  // Whether one view of the 64 KB |page| starting at |physical_address| shows
  // what the 4 KB entries of a small segment name, with one protection.
  bool UserPageBlockIsContiguous(uint32_t page, uint32_t physical_address);
  // Maps the page a fault at |window_offset| falls in, under the lock.
  // Without |allow_fallback|, a page the table doesn't map stays unmapped.
  bool MapUserPage(uint32_t window_offset, bool allow_fallback);
  // Maps user mode page |index| as one 4 KB view per entry, for entries no
  // single view can show. Entries the table doesn't have stay unmapped and
  // fault. Under the lock.
  bool SplitUserPage(uint32_t index);
  // Maps one 4 KB piece of a split page. Under the lock.
  bool MapUserPiece(uint32_t piece, bool allow_fallback);
  // Unmaps user mode page |index| and forgets what its pieces showed. Under
  // the lock.
  void ReleaseUserPage(uint32_t index);
  // The descriptor and table words the translation of |piece| reads: kind,
  // table frame and entry. Under the lock.
  uint64_t UserPieceTableKey(uint32_t piece);
  // Records the physical memory |count| user mode pieces from |first_piece|
  // show. Under the lock.
  void TrackUserPieces(uint32_t first_piece, uint32_t count,
                       uint64_t file_offset);
  // The host access an entry's PP bits give user mode code.
  xe::memory::PageAccess UserEntryAccess(uint32_t protection) const;
  // The host access a user mode piece gets from its entry, including its
  // changed bit, and the write watch on the physical page it shows. Under the
  // lock.
  xe::memory::PageAccess UserPieceAccess(uint32_t piece) const;
  // Protects |count| pieces from |first_piece| to their UserPieceAccess,
  // read-write ones included. Under the lock.
  void ProtectUserPieces(uint32_t first_piece, uint32_t count);
  // Write protects the range's physical pages in every user mode page that
  // shows them. Takes the lock.
  void WatchUserWrites(uint32_t physical_address, uint32_t length);
  // Reports a write fault at |window_offset| on a watched page. Under the lock.
  // Returns whether the page was watched.
  bool TriggerUserWriteWatch(uint32_t window_offset);
  // Sets the changed bit of the guest's entry at |entry|.
  static void SetUserEntryChanged(uint8_t* entry);
  // Records whether |piece|, just mapped from the entry for |user_address|,
  // waits for a write to set the entry's changed bit. Under the lock.
  void TrackUserPieceChange(uint32_t piece, uint32_t user_address);
  // Sets the changed bit of the entry behind a write fault at |window_offset|
  // and lets the pieces it maps be written. Under the lock. Returns whether the
  // piece was waiting for that write.
  bool MarkUserPieceChanged(uint32_t window_offset);
  // Calls |fn(piece)| for each user mode piece showing a physical 4 KB page.
  // Under the lock.
  template <typename Fn>
  void ForEachUserPieceShowing(uint32_t physical_page, Fn fn) {
    for (uint32_t piece :
         user_block_pieces_[physical_page / kUserSmallPagesPerView]) {
      if (user_piece_physical_[piece] == physical_page) {
        fn(piece);
      }
    }
  }

  static constexpr uint32_t kUserAliasBase = 0x20000000;
  static constexpr uint32_t kUserAliasSize = 0x20000000;

  // The host allocation granularity, which is what one view shows.
  static constexpr uint32_t kUserPageSize = 0x10000;
  static constexpr uint32_t kUserPageCount = 0x100000000ull / kUserPageSize;
  static constexpr uint32_t kUserSmallPageSize = 0x1000;
  static constexpr uint32_t kUserSmallPagesPerView =
      kUserPageSize / kUserSmallPageSize;
  static constexpr uint32_t kPhysicalSmallPageCount =
      0x20000000 / kUserSmallPageSize;
  static constexpr uint32_t kUserLargePageSize = 0x1000000;

  // The console kernel's page table maps itself here with one entry per 4 KB
  // page of the address space. Titles read it to build user mode page tables.
  // xenia has no such table so each read builds the entry for its page. Like
  // every MMIO range it only handles 32-bit accesses.
  static constexpr uint32_t kKernelPageTableBase = 0x3FC00000;
  static constexpr uint32_t kKernelPageTableSize = 0x00400000;
  static constexpr uint32_t kKernelPageTableValid = 0x1;
  // xenia keeps virtual memory outside physical memory. The self-map gives a
  // virtual page a frame this far above its address, which TranslateUserPage
  // takes back to the page.
  static constexpr uint32_t kKernelVirtualFrameBias = 0x40000000;
  static bool IsKernelVirtualFrame(uint32_t physical_address) {
    return physical_address - kKernelVirtualFrameBias < 0xA0000000;
  }
  void ReserveKernelPageTable();
  uint32_t KernelPageTableEntry(uint32_t entry_address);
  static uint32_t KernelPageTableReadThunk(void* ppc_context, void* context,
                                           uint32_t address);
  static void KernelPageTableWriteThunk(void* ppc_context, void* context,
                                        uint32_t address, uint32_t value);
  // A PTE is the physical address with the protection in its low bits.
  static constexpr uint32_t kUserEntryProtection = 0x3;
  // The console sets C in the entry on the first user mode write through it.
  // XeFu clears it to find which pages the guest it emulates has written.
  static constexpr uint32_t kUserEntryChanged = 0x80;
  static constexpr uint32_t kUserTableSmall = 0x000;   // u16[512], by >> 23
  static constexpr uint32_t kUserTableLarge = 0x400;   // u32[256], by >> 24
  static constexpr uint32_t kUserTableMedium = 0x800;  // u16[32], by >> 27
  static constexpr uint32_t kUserTableKind = 0x840;    // u8[16], by >> 28
  // The segment kind bits that pick its page size. A kind with neither uses
  // 4 KB pages. What the other bits mean isn't known.
  static constexpr uint8_t kUserSegmentLarge = 0x1;   // 16 MB pages, inline
  static constexpr uint8_t kUserSegmentMedium = 0x2;  // 64 KB pages, a table

  static uint32_t HostToGuestVirtualThunk(const void* context,
                                          const void* host_address);

  bool AccessViolationCallback(global_unique_lock_type global_lock_locked_once,
                               void* host_address, bool is_write,
                               Exception* ex);
  static bool AccessViolationCallbackThunk(
      global_unique_lock_type global_lock_locked_once, void* context,
      void* host_address, bool is_write, Exception* ex);

  std::filesystem::path file_name_;
  uint32_t system_page_size_ = 0;
  uint32_t system_allocation_granularity_ = 0;
  uint8_t* virtual_membase_ = nullptr;
  uint8_t* physical_membase_ = nullptr;

  xe::memory::FileMappingHandle mapping_ =
      xe::memory::kFileMappingHandleInvalid;
  xe::memory::FileMappingHandle physical_mapping_ =
      xe::memory::kFileMappingHandleInvalid;
  std::unique_ptr<GuestRamOpaqueFd> guest_ram_opaque_fd_;
  uint8_t* mapping_base_ = nullptr;
  union {
    struct {
      uint8_t* v00000000;
      uint8_t* v40000000;
      uint8_t* v7F000000;
      uint8_t* v80000000;
      uint8_t* v90000000;
      uint8_t* vA0000000;
      uint8_t* vC0000000;
      uint8_t* vE0000000;
      uint8_t* physical;
    };
    uint8_t* all_views[9];
  } views_ = {{0}};
  std::atomic<uint8_t*> user_virtual_membase_{nullptr};
  // Changed under the global lock. UserModeKernelAddress reads it without.
  // TODO(has207): UserModeKernelAddress is also handed kernel addresses, which
  // the user mode table then translates as if they were user ones.
  uint32_t user_page_table_ = 0;
  // One bit per user mode page mapped from the table, under the global lock.
  std::vector<uint64_t> user_page_mapped_;
  // The split pages among them, with a bit per 4 KB piece that has a view.
  std::unordered_map<uint32_t, uint16_t> user_page_split_;
  // The user mode views are one more alias of physical memory and writes
  // through them have to reach the same watches. All under the global lock.
  static constexpr uint32_t kUserNoPage = UINT32_MAX;
  // The physical 4 KB page each 4 KB piece of the user mode space shows.
  std::vector<uint32_t> user_piece_physical_;
  // The PageAccess each piece's entry allows user mode, read-write where no
  // entry applies.
  std::vector<uint8_t> user_piece_access_;
  // The UserPieceTableKey of each piece when it was mapped, or UINT64_MAX to
  // drop it at the next flush.
  std::vector<uint64_t> user_piece_table_key_;
  // The user mode pieces showing a page in each physical 64 KB block.
  std::vector<std::vector<uint32_t>> user_block_pieces_;
  // A bit per physical 4 KB page whose next user mode write is reported.
  std::vector<uint64_t> user_write_watched_;
  // A bit per 4 KB piece whose entry allows writes with its changed bit clear,
  // kept read-only so its first write can set the bit.
  std::vector<uint64_t> user_piece_unchanged_;
  bool user_write_watches_ = false;
  std::atomic<UserFaultHook> user_fault_hook_{nullptr};

  std::unique_ptr<cpu::MMIOHandler> mmio_handler_;

  struct {
    VirtualHeap v00000000;
    VirtualHeap v40000000;
    VirtualHeap v80000000;
    VirtualHeap v90000000;

    VirtualHeap physical;
    PhysicalHeap vA0000000;
    PhysicalHeap vC0000000;
    PhysicalHeap vE0000000;
  } heaps_;

  friend class BaseHeap;

  void ClearPhysicalReadWatchArmed(uint32_t physical_address, uint32_t length) {
    physical_read_watch_armed_.ClearArmed(physical_address, length);
  }

  friend class PhysicalHeap;
  xe::global_critical_region global_critical_region_;
  std::vector<std::pair<PhysicalMemoryInvalidationCallback, void*>*>
      physical_memory_invalidation_callbacks_;
  std::vector<std::pair<PhysicalMemoryReadCallback, void*>*>
      physical_memory_read_callbacks_;
  PhysicalReadWatchBitmap physical_read_watch_armed_;
};

}  // namespace xe

#endif  // !defined(XENIA_MEMORY_READWATCH_PURE_LOGIC_ONLY)

#endif  // XENIA_MEMORY_H_
