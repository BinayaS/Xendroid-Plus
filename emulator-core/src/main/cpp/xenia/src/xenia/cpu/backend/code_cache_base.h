/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_BACKEND_CODE_CACHE_BASE_H_
#define XENIA_CPU_BACKEND_CODE_CACHE_BASE_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/assert.h"
#include "xenia/base/clock.h"
#include "xenia/base/literals.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/memory.h"
#include "xenia/base/mutex.h"
#include "xenia/base/platform.h"
#include "xenia/cpu/backend/code_cache.h"
#include "xenia/cpu/function.h"

#if XE_PLATFORM_MAC && XE_ARCH_ARM64
#include <pthread.h>
#endif

// XenDroid: declared so non-AMD64 (Android arm64) hosts can relocate the
// guest membase / code cache into a high virtual-address window away from the
// fixed 0x80000000/0xA0000000 ranges that collide with the Android process
// layout. Defined in xenia/memory.cc and consumed by execute_address_high().
DECLARE_uint32(mmap_address_high);

namespace xe {
namespace cpu {
namespace backend {

struct EmitFunctionInfo {
  struct _code_size {
    size_t prolog;
    size_t body;
    size_t epilog;
    size_t tail;
    size_t total;
  } code_size;
  size_t prolog_stack_alloc_offset;
  size_t stack_size;
#if XE_ARCH_ARM64
  // Offset from SP where x30 (LR) is saved.  ARM64 callees save LR
  // explicitly at varying offsets; the unwind info generator needs this
  // to tell the unwinder where to find the return address.
  // Currently only used by the POSIX DWARF .eh_frame generator; the
  // Windows .xdata format encodes LR saves differently.  Adds 8 bytes
  // to the struct on ARM64 Windows builds where it is unused, to avoid
  // #if clutter in the backend/emitter code that sets it.
  size_t lr_save_offset;
#endif
};

// CRTP base class for JIT code caches. Contains all platform-independent
// logic for memory management, the indirection table (fast + encoded paths),
// code placement, and function lookup. Derived classes provide architecture-
// specific hooks:
//
//   void FillCode(void* address, size_t size)
//     Fill unused code regions with trap instructions (0xCC / BRK).
//
//   void FlushCodeRange(void* write_address, void* execute_address, size_t size)
//     Flush I-cache after writing code (no-op on x86, required on ARM64;
//     receives both the RW write VA and RX execute VA for W^X dual-mappings).
//
//   UnwindReservation RequestUnwindReservation(uint8_t* entry_address)
//     Reserve space for platform-specific unwind info.
//
//   void PlaceCode(uint32_t guest_address, void* machine_code,
//                  const EmitFunctionInfo& func_info,
//                  void* code_execute_address,
//                  UnwindReservation unwind_reservation)
//     Register unwind info and perform platform-specific post-placement.
//
//   void OnCodePlaced(uint32_t guest_address, GuestFunction* function_info,
//                     void* code_execute_address, size_t code_size)
//     Optional hook called after code is placed outside the critical section
//     (used for VTune integration on x64). Default is no-op.
//
// Indirection dispatch operates in one of two modes, picked at Initialize:
//  * Fast: fixed-VA table at kIndirectionTableBase; slots hold truncated
//          32-bit absolute host addresses.  Emitter uses a 2-insn lookup.
//  * Encoded: OS-chosen table; slots hold rel32 (bit 31 clear, target in
//          the code cache) or a tagged index into an external 64-bit table
//          (bit 31 set).  Emitter compensates via indirection_table_base_bias_.
template <typename Derived>
class CodeCacheBase : public CodeCache {
 public:
  ~CodeCacheBase() override {
    if (indirection_table_base_) {
      xe::memory::DeallocFixed(indirection_table_base_, kIndirectionTableSize,
                               xe::memory::DeallocationType::kRelease);
    }
    if (mapping_ != xe::memory::kFileMappingHandleInvalid) {
      if (generated_code_write_base_ &&
          generated_code_write_base_ != generated_code_execute_base_) {
        xe::memory::UnmapFileView(mapping_, generated_code_write_base_,
                                  kGeneratedCodeSize);
      }
      if (generated_code_execute_base_) {
        xe::memory::UnmapFileView(mapping_, generated_code_execute_base_,
                                  kGeneratedCodeSize);
      }
      xe::memory::CloseFileMappingHandle(mapping_, file_name_);
      mapping_ = xe::memory::kFileMappingHandleInvalid;
    }
  }
  // XenDroid: high virtual-address window for the code cache / trampolines on
  // non-AMD64 hosts. On Android arm64 the fixed low ranges cannot be mapped,
  // so callers OR this into the *Low base constants. Returns 0 on x64 so the
  // desktop layout is unchanged. Consumed by the a64/x64 backends and the
  // Win32 unwind lookups (kGeneratedCodeExecuteBaseLow + execute_address_high()).
  static uintptr_t execute_address_high() {
#if XE_ARCH_AMD64
    return 0;
#else
    return uint64_t(cvars::mmap_address_high + 2) << 32;
#endif
  }
  const std::filesystem::path& file_name() const override { return file_name_; }
  uintptr_t execute_base_address() const override {
    return generated_code_execute_base_
               ? reinterpret_cast<uintptr_t>(generated_code_execute_base_)
               : (execute_address_high() | kGeneratedCodeExecuteBaseLow);
  }
  size_t total_size() const override { return kGeneratedCodeSize; }

  bool IsInExecuteRange(uintptr_t execute_address) const {
    if (!generated_code_execute_base_) {
      return false;
    }
    const uintptr_t base =
        reinterpret_cast<uintptr_t>(generated_code_execute_base_);
    if (execute_address < base || (execute_address & 3u) != 0) {
      return false;
    }
    const uintptr_t offset = execute_address - base;
    return offset + sizeof(uint32_t) <= kGeneratedCodeSize;
  }

  uint32_t* WriteSlotForExecuteAddress(uintptr_t execute_address) const {
    return xe::memory::TranslateCodeCacheWriteSlot(
        execute_address,
        reinterpret_cast<uintptr_t>(generated_code_execute_base_),
        reinterpret_cast<uintptr_t>(generated_code_write_base_),
        kGeneratedCodeSize,
        generated_code_commit_mark_.load(std::memory_order_acquire));
  }

  // Approximate next code-cache offset aligned to |alignment| (for predicting
  // entry_offset mod host_page during single-threaded emission before
  // PlaceGuestCode runs).
  size_t predicted_next_code_offset(size_t alignment) const {
    const size_t hint =
        generated_code_offset_hint_.load(std::memory_order_acquire);
    return alignment ? xe::round_up(hint, alignment, false) : hint;
  }

  // Tracks concurrently active code emitters so loop-header page-split nudges
  // can avoid speculative drift under parallel compilation.
  class ScopedCodeEmitter {
   public:
    explicit ScopedCodeEmitter(std::atomic<uint32_t>& counter)
        : counter_(counter) {
      counter_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ScopedCodeEmitter() {
      counter_.fetch_sub(1, std::memory_order_acq_rel);
    }
    ScopedCodeEmitter(const ScopedCodeEmitter&) = delete;
    ScopedCodeEmitter& operator=(const ScopedCodeEmitter&) = delete;

   private:
    std::atomic<uint32_t>& counter_;
  };

  ScopedCodeEmitter EnterCodeEmitter() {
    compilation_epoch_.fetch_add(1, std::memory_order_release);
    return ScopedCodeEmitter(active_emitters_);
  }
  uint32_t active_emitters() const override {
    return active_emitters_.load(std::memory_order_acquire);
  }
  uint64_t compilation_epoch() const override {
    return compilation_epoch_.load(std::memory_order_acquire);
  }

  bool has_indirection_table() { return indirection_table_base_ != nullptr; }

  // The guest addresses that have indirection slots.
  static constexpr uint32_t indirection_guest_base() {
    return uint32_t(kIndirectionTableBase);
  }
  static constexpr uint32_t indirection_guest_size() {
    return uint32_t(kIndirectionTableSize);
  }
  static constexpr bool HasIndirectionSlot(uint32_t guest_address) {
    return guest_address >= indirection_guest_base() &&
           guest_address - indirection_guest_base() + 4 <=
               indirection_guest_size();
  }

  // True when slots hold encoded rel32 + tagged-external values, false when
  // fixed allocation succeeded and slots hold raw 32-bit absolute addresses.
  bool encoded_indirection() const { return encoded_indirection_; }

  // Hint from the backend: if false, skip the fast-path attempt entirely
  // (trampolines couldn't land sub-4GB, so fast-mode slot encoding won't
  // fit them).  Must be set before Initialize.
  void set_allow_fast_indirection(bool v) { allow_fast_indirection_ = v; }

  // Accessors the emitter bakes as immediates for the encoded lookup.
  uintptr_t indirection_table_base_bias() const {
    return indirection_table_base_bias_;
  }
  uintptr_t external_indirection_table_base_address() const {
    return reinterpret_cast<uintptr_t>(external_indirection_targets_.get());
  }
  uintptr_t indirection_table_base_address() const {
    return indirection_table_actual_base_;
  }

  // Slot-encoding constants for the encoded path.
  static constexpr uint32_t kIndirectionExternalTag = 0x80000000u;
  static constexpr uint32_t kIndirectionExternalIndexMask = 0x7FFFFFFFu;
  static constexpr uint32_t kIndirectionExternalCapacity = 0x00010000u;

  // Virtual so that platform-specific derived classes (Win32/POSIX) can
  // override and chain up to add unwind registration.
  virtual bool Initialize() {
    file_name_ =
        fmt::format("xenia_code_cache_{}", Clock::QueryHostTickCount());
    mapping_ = xe::memory::CreateFileMappingHandle(
        file_name_, kGeneratedCodeSize,
        xe::memory::PageAccess::kExecuteReadWrite, false);
    if (mapping_ == xe::memory::kFileMappingHandleInvalid) {
      XELOGE("Unable to create code cache mmap");
      return false;
    }

    const bool wx_preferred = xe::memory::IsWritableExecutableMemoryPreferred();

    const uintptr_t kExecuteAddrHigh = execute_address_high();
    const uintptr_t kCodeExecuteBaseMapped =
        kExecuteAddrHigh | kGeneratedCodeExecuteBaseLow;
    const uintptr_t kCodeWriteBaseMapped =
        kExecuteAddrHigh | kGeneratedCodeWriteBaseLow;

    // Fast path: fixed-VA table + code cache, slots hold raw 32-bit targets.
    // Disabled on macOS x86_64 (Rosetta): shm+PROT_EXEC mapping appears to
    // succeed but the page isn't actually executable. The encoded path
    // uses an anonymous MAP_JIT mapping which works.
    bool try_fast_indirection = allow_fast_indirection_;
#if XE_PLATFORM_MAC && XE_ARCH_AMD64
    try_fast_indirection = false;
#endif
    if (kExecuteAddrHigh != 0) {
      try_fast_indirection = false;
    }
    if (try_fast_indirection) {
      indirection_table_base_ =
          reinterpret_cast<uint8_t*>(xe::memory::AllocFixed(
              reinterpret_cast<void*>(kIndirectionTableBase),
              kIndirectionTableSize, xe::memory::AllocationType::kReserve,
              xe::memory::PageAccess::kReadWrite));
      if (indirection_table_base_) {
        uint8_t* exec = reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
            mapping_, reinterpret_cast<void*>(kCodeExecuteBaseMapped),
            kGeneratedCodeSize,
            wx_preferred ? xe::memory::PageAccess::kExecuteReadWrite
                         : xe::memory::PageAccess::kExecuteReadOnly,
            0));
        uint8_t* write = exec;
        if (exec && !wx_preferred) {
          write = reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
              mapping_, reinterpret_cast<void*>(kCodeWriteBaseMapped),
              kGeneratedCodeSize, xe::memory::PageAccess::kReadWrite, 0));
          if (!write) {
            xe::memory::UnmapFileView(mapping_, exec, kGeneratedCodeSize);
            exec = nullptr;
          }
        }
        if (exec) {
          generated_code_execute_base_ = exec;
          generated_code_write_base_ = write;
          indirection_table_actual_base_ = kIndirectionTableBase;
          indirection_table_base_bias_ = 0;
          encoded_indirection_ = false;
          xe::memory::AdviseHugePages(generated_code_execute_base_,
                                      kGeneratedCodeSize);
          xe::memory::AdviseHugePages(indirection_table_base_,
                                      kIndirectionTableSize);
          generated_code_map_.reserve(kMaximumFunctionCount);
          return true;
        }
        xe::memory::DeallocFixed(indirection_table_base_, kIndirectionTableSize,
                                 xe::memory::DeallocationType::kRelease);
        indirection_table_base_ = nullptr;
      }
    }

    // Encoded path: OS-chosen allocation, slots hold rel32 + tagged external.
    encoded_indirection_ = true;
    indirection_table_base_ = reinterpret_cast<uint8_t*>(xe::memory::AllocFixed(
        nullptr, kIndirectionTableSize, xe::memory::AllocationType::kReserve,
        xe::memory::PageAccess::kReadWrite));
    if (!indirection_table_base_) {
      XELOGE("Unable to reserve indirection table at any address (size=0x{:X})",
             static_cast<uint64_t>(kIndirectionTableSize));
      return false;
    }
    indirection_table_actual_base_ =
        reinterpret_cast<uintptr_t>(indirection_table_base_);
    indirection_table_base_bias_ =
        indirection_table_actual_base_ -
        static_cast<uintptr_t>(kIndirectionTableBase);

    external_indirection_targets_ =
        std::make_unique<uint64_t[]>(kIndirectionExternalCapacity);
    if (!external_indirection_targets_) {
      XELOGE("Unable to allocate external indirection table (entries={})",
             static_cast<uint32_t>(kIndirectionExternalCapacity));
      return false;
    }
    external_indirection_target_count_.store(0, std::memory_order_relaxed);

    // Try the preferred fixed address first; fall back to OS-chosen on fail.
    if (wx_preferred) {
#if XE_PLATFORM_MAC
      // macOS allows RWX only on anonymous MAP_JIT regions; the W^X gate
      // happens via pthread_jit_write_protect_np in PlaceGuestCode/PlaceData.
      generated_code_execute_base_ = reinterpret_cast<uint8_t*>(
          xe::memory::AllocFixed(nullptr, kGeneratedCodeSize,
                                 xe::memory::AllocationType::kReserveCommit,
                                 xe::memory::PageAccess::kExecuteReadWrite));
      generated_code_write_base_ = generated_code_execute_base_;
#else
      generated_code_execute_base_ =
          reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
              mapping_, reinterpret_cast<void*>(kCodeExecuteBaseMapped),
              kGeneratedCodeSize, xe::memory::PageAccess::kExecuteReadWrite,
              0));
      if (!generated_code_execute_base_) {
        generated_code_execute_base_ =
            reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
                mapping_, nullptr, kGeneratedCodeSize,
                xe::memory::PageAccess::kExecuteReadWrite, 0));
      }
      generated_code_write_base_ = generated_code_execute_base_;
#endif
    } else {
      generated_code_execute_base_ =
          reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
              mapping_, reinterpret_cast<void*>(kCodeExecuteBaseMapped),
              kGeneratedCodeSize, xe::memory::PageAccess::kExecuteReadOnly, 0));
      if (!generated_code_execute_base_) {
        generated_code_execute_base_ =
            reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
                mapping_, nullptr, kGeneratedCodeSize,
                xe::memory::PageAccess::kExecuteReadOnly, 0));
      }
      generated_code_write_base_ =
          reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
              mapping_, reinterpret_cast<void*>(kCodeWriteBaseMapped),
              kGeneratedCodeSize, xe::memory::PageAccess::kReadWrite, 0));
      if (!generated_code_write_base_) {
        generated_code_write_base_ = reinterpret_cast<uint8_t*>(
            xe::memory::MapFileView(mapping_, nullptr, kGeneratedCodeSize,
                                    xe::memory::PageAccess::kReadWrite, 0));
      }
    }
    if (!generated_code_execute_base_ || !generated_code_write_base_) {
      XELOGE("Unable to allocate code cache generated code storage");
      return false;
    }

    xe::memory::AdviseHugePages(generated_code_execute_base_,
                                kGeneratedCodeSize);
    xe::memory::AdviseHugePages(indirection_table_base_,
                                kIndirectionTableSize);
    generated_code_map_.reserve(kMaximumFunctionCount);
    return true;
  }

  // Encode a host address as a 32-bit indirection entry:
  //  - bit 31 clear: rel32 offset from code cache base (target in cache).
  //  - bit 31 set:   tagged index into external 64-bit table (target out).
  // In fast mode this is never called; slots hold raw 32-bit addresses.
  uint32_t EncodeIndirectionTarget(uint64_t host_address) {
    const uintptr_t code_base = execute_base_address();
    const uintptr_t code_end = code_base + kGeneratedCodeSize;
    if (host_address >= code_base && host_address < code_end) {
      // Bit 31 of the offset is always clear because kGeneratedCodeSize
      // (0x0FFFFFFF) is less than 0x80000000 — that's what keeps the tag
      // bit free for the external-table case below.
      return static_cast<uint32_t>(host_address - code_base);
    }

    std::lock_guard<std::mutex> lock(external_indirection_mutex_);
    const uint32_t current_count =
        external_indirection_target_count_.load(std::memory_order_relaxed);

    // Table is small (dozens of entries in practice); linear scan is fine.
    for (uint32_t i = 0; i < current_count; i++) {
      if (external_indirection_targets_[i] == host_address) {
        return kIndirectionExternalTag | i;
      }
    }

    if (current_count >= kIndirectionExternalCapacity) {
      XELOGE(
          "Indirection external table overflow (count={} capacity={}); "
          "falling back to default target",
          current_count, static_cast<uint32_t>(kIndirectionExternalCapacity));
      return indirection_default_value_;
    }

    external_indirection_targets_[current_count] = host_address;
    external_indirection_target_count_.store(current_count + 1,
                                             std::memory_order_release);
    return kIndirectionExternalTag | current_count;
  }

  void set_indirection_default_64(uint64_t default_value) {
    if (encoded_indirection_) {
      indirection_default_value_ = EncodeIndirectionTarget(default_value);
    } else {
      assert_zero(default_value & 0xFFFFFFFF00000000ull);
      indirection_default_value_ = static_cast<uint32_t>(default_value);
    }
  }

  void AddIndirection(uint32_t guest_address, uint32_t host_address) {
    AddIndirection64(guest_address, static_cast<uint64_t>(host_address));
  }

  void AddIndirection64(uint32_t guest_address, uint64_t host_address) {
    if (!indirection_table_base_) {
      return;
    }
    if (guest_address < kIndirectionTableBase) {
      return;
    }
    const uint64_t guest_delta = guest_address - kIndirectionTableBase;
    const uint64_t slot_offset = (guest_delta / 4) * 4;
    if (slot_offset + 4 > kIndirectionTableSize) {
      return;
    }
    uint32_t* slot =
        reinterpret_cast<uint32_t*>(indirection_table_base_ + slot_offset);
    if (encoded_indirection_) {
      *slot = EncodeIndirectionTarget(host_address);
    } else {
      assert_zero(host_address & 0xFFFFFFFF00000000ull);
      *slot = static_cast<uint32_t>(host_address);
    }
  }

  // CRTP hook invoked from PlaceGuestCode after a new function is written.
  void UpdateIndirection(uint32_t guest_address, void* code_execute_address) {
    if (guest_address < kIndirectionTableBase) {
      return;
    }
    const uint64_t guest_delta = guest_address - kIndirectionTableBase;
    const uint64_t slot_offset = (guest_delta / 4) * 4;
    if (slot_offset + 4 > kIndirectionTableSize) {
      return;
    }
    uint32_t* slot =
        reinterpret_cast<uint32_t*>(indirection_table_base_ + slot_offset);
    const uint64_t host_address =
        reinterpret_cast<uint64_t>(code_execute_address);
    if (encoded_indirection_) {
      *slot = EncodeIndirectionTarget(host_address);
    } else {
      assert_zero(host_address & 0xFFFFFFFF00000000ull);
      *slot = static_cast<uint32_t>(host_address);
    }
  }

  void CommitExecutableRange(uint32_t guest_low, uint32_t guest_high) {
    if (!indirection_table_base_) {
      return;
    }
    if (guest_low < kIndirectionTableBase) {
      return;
    }

    const size_t start_offset =
        static_cast<size_t>(guest_low - kIndirectionTableBase);
    const size_t size = static_cast<size_t>(guest_high - guest_low);

    if (start_offset + size > kIndirectionTableSize) {
      XELOGE("CommitExecutableRange: range [0x{:08X}, 0x{:08X}) exceeds table",
             guest_low, guest_high);
      return;
    }

    xe::memory::AllocFixed(indirection_table_base_ + start_offset, size,
                           xe::memory::AllocationType::kCommit,
                           xe::memory::PageAccess::kReadWrite);

    uint32_t* p =
        reinterpret_cast<uint32_t*>(indirection_table_base_ + start_offset);
    const size_t entry_count = size / 4;
    for (size_t i = 0; i < entry_count; i++) {
      p[i] = indirection_default_value_;
    }

    std::lock_guard<std::mutex> lock(committed_indirection_mutex_);
    committed_indirection_ranges_.emplace_back(guest_low, guest_high);
  }

  // Resets a committed indirection slot back to indirection_default_value_
  // (resolve thunk) so invalidated guest functions recompile on next call.
  void ResetIndirection(uint32_t guest_address) {
    if (!indirection_table_base_ || !HasIndirectionSlot(guest_address)) {
      return;
    }
    bool committed = false;
    {
      std::lock_guard<std::mutex> lock(committed_indirection_mutex_);
      for (const auto& [low, high] : committed_indirection_ranges_) {
        if (guest_address >= low && guest_address + 4 <= high) {
          committed = true;
          break;
        }
      }
    }
    if (!committed) {
      return;
    }
    const uint64_t guest_delta = guest_address - kIndirectionTableBase;
    const uint64_t slot_offset = (guest_delta / 4) * 4;
    uint32_t* slot =
        reinterpret_cast<uint32_t*>(indirection_table_base_ + slot_offset);
    std::atomic_ref<uint32_t>(*slot).store(indirection_default_value_,
                                           std::memory_order_release);
  }

  void PlaceHostCode(uint32_t guest_address, void* machine_code,
                     const EmitFunctionInfo& func_info,
                     void*& code_execute_address_out,
                     void*& code_write_address_out) {
    PlaceGuestCode(guest_address, machine_code, func_info, nullptr,
                   code_execute_address_out, code_write_address_out);
  }

  void PlaceGuestCode(uint32_t guest_address, void* machine_code,
                      const EmitFunctionInfo& func_info,
                      GuestFunction* function_info,
                      void*& code_execute_address_out,
                      void*& code_write_address_out) {
    using namespace xe::literals;
    uint8_t* code_execute_address;
    {
      auto global_lock = global_critical_region_.Acquire();

      const size_t entry_alignment =
          self().PreferredEntryAlignment(func_info.code_size.total);
      const size_t pad_start_offset = generated_code_offset_;
      const size_t aligned_entry_offset =
          entry_alignment > 16
              ? xe::round_up(pad_start_offset, entry_alignment, false)
              : pad_start_offset;
      generated_code_offset_ = aligned_entry_offset;

      code_execute_address =
          generated_code_execute_base_ + generated_code_offset_;
      code_execute_address_out = code_execute_address;
      uint8_t* code_write_address =
          generated_code_write_base_ + generated_code_offset_;
      code_write_address_out = code_write_address;
      generated_code_offset_ += xe::round_up(func_info.code_size.total, 16);

      auto tail_write_address =
          generated_code_write_base_ + generated_code_offset_;

      auto unwind_reservation = self().RequestUnwindReservation(
          generated_code_write_base_ + generated_code_offset_);
      generated_code_offset_ +=
          xe::round_up(unwind_reservation.data_size, 16, false);

      auto end_write_address =
          generated_code_write_base_ + generated_code_offset_;

      size_t high_mark = generated_code_offset_;
      CheckCapacity(high_mark);
      generated_code_offset_hint_.store(high_mark, std::memory_order_release);

      generated_code_map_.emplace_back(
          (uint64_t(code_execute_address - generated_code_execute_base_)
           << 32) |
              generated_code_offset_,
          function_info);

      // Commit memory if needed.
      EnsureCommitted(high_mark);

#if XE_PLATFORM_MAC && XE_ARCH_ARM64
      // Toggle the per-thread MAP_JIT write gate around writes. Only needed
      // when execute and write bases alias (single MAP_JIT region); a
      // separate RW view needs no gating.
      const bool jit_write_toggle =
          generated_code_execute_base_ == generated_code_write_base_;
      if (jit_write_toggle) {
        pthread_jit_write_protect_np(0);
      }
#endif

      // Fill any pre-entry alignment gap with arch-specific trap instructions.
      if (aligned_entry_offset > pad_start_offset) {
        self().FillCode(generated_code_write_base_ + pad_start_offset,
                        aligned_entry_offset - pad_start_offset);
      }

      // Copy code.
      std::memcpy(code_write_address, machine_code, func_info.code_size.total);

      // Fill unused tail/unwind gap with arch-specific trap instructions.
      if (end_write_address > tail_write_address) {
        self().FillCode(
            tail_write_address,
            static_cast<size_t>(end_write_address - tail_write_address));
      }

      // Platform-specific unwind registration. Must stay inside the JIT
      // write window: on Mac it writes DWARF entries into the cache view.
      self().PlaceCode(guest_address, machine_code, func_info,
                       code_execute_address, unwind_reservation);

#if XE_PLATFORM_MAC && XE_ARCH_ARM64
      if (jit_write_toggle) {
        pthread_jit_write_protect_np(1);
      }
#endif

      // Flush I-cache in a single contiguous call covering only the bytes
      // actually written (pre-entry alignment padding, emitted machine code,
      // and trailing trap/unwind fill when present) — skipping unwritten
      // alignment slack past func_info.code_size.total when no unwind tail was
      // written.
      const size_t written_end_offset =
          (end_write_address > tail_write_address)
              ? generated_code_offset_
              : (aligned_entry_offset + func_info.code_size.total);
      const size_t flush_size = written_end_offset > pad_start_offset
                                    ? (written_end_offset - pad_start_offset)
                                    : 0;
      if (flush_size > 0) {
        auto flush_write_address =
            generated_code_write_base_ + pad_start_offset;
        auto flush_execute_address =
            generated_code_execute_base_ + pad_start_offset;
        if constexpr (requires {
                        self().FlushCodeRange(flush_write_address,
                                              flush_execute_address,
                                              flush_size);
                      }) {
          self().FlushCodeRange(flush_write_address, flush_execute_address,
                                flush_size);
        } else {
          self().FlushCodeRange(flush_write_address, flush_size);
        }
      }
      compilation_epoch_.fetch_add(1, std::memory_order_release);
    }

    // Post-placement hook (e.g. VTune notification).
    self().OnCodePlaced(guest_address, function_info, code_execute_address,
                        func_info.code_size.total);

    // Fix up indirection table.
    if (guest_address && indirection_table_base_) {
      UpdateIndirection(guest_address, code_execute_address);
    }
  }

  uint32_t PlaceData(const void* data, size_t length) {
    size_t high_mark;
    uint8_t* data_write_address = nullptr;
    uint8_t* data_execute_address = nullptr;
    {
      auto global_lock = global_critical_region_.Acquire();
      data_write_address = generated_code_write_base_ + generated_code_offset_;
      data_execute_address =
          generated_code_execute_base_ + generated_code_offset_;
      generated_code_offset_ += xe::round_up(length, 16);
      high_mark = generated_code_offset_;
      CheckCapacity(high_mark);
      generated_code_offset_hint_.store(high_mark, std::memory_order_release);
    }
    EnsureCommitted(high_mark);
#if XE_PLATFORM_MAC && XE_ARCH_ARM64
    const bool jit_write_toggle =
        generated_code_execute_base_ == generated_code_write_base_;
    if (jit_write_toggle) {
      pthread_jit_write_protect_np(0);
    }
#endif
    std::memcpy(data_write_address, data, length);
#if XE_PLATFORM_MAC && XE_ARCH_ARM64
    if (jit_write_toggle) {
      pthread_jit_write_protect_np(1);
    }
#endif
    return uint32_t(uintptr_t(data_execute_address));
  }

  GuestFunction* LookupFunction(uint64_t host_pc) override {
    if (generated_code_map_.empty()) {
      return nullptr;
    }
    const uint64_t code_base = execute_base_address();
    const uint64_t code_end = code_base + total_size();
    if (host_pc < code_base || host_pc >= code_end) {
      return nullptr;
    }
    uint32_t key = uint32_t(host_pc - code_base);
    void* fn_entry = std::bsearch(
        &key, generated_code_map_.data(), generated_code_map_.size(),
        sizeof(std::pair<uint32_t, Function*>),
        [](const void* key_ptr, const void* element_ptr) {
          auto key = *reinterpret_cast<const uint32_t*>(key_ptr);
          auto element =
              reinterpret_cast<const std::pair<uint64_t, GuestFunction*>*>(
                  element_ptr);
          if (key < (element->first >> 32)) {
            return -1;
          } else if (key > uint32_t(element->first)) {
            return 1;
          } else {
            return 0;
          }
        });
    if (fn_entry) {
      return reinterpret_cast<const std::pair<uint64_t, GuestFunction*>*>(
                 fn_entry)
          ->second;
    } else {
      return nullptr;
    }
  }

 protected:
  static constexpr size_t kIndirectionTableSize = 0x1FFFFFFF;
  static constexpr size_t kGeneratedCodeSize = 0x0FFFFFFF;

  // XenDroid: low (guest-space) base constants. The *Low names are the bases
  // OR'd with execute_address_high() by the backends / Win32 unwind lookups to
  // relocate the host mapping into a high VA window on non-AMD64 hosts.
  static constexpr uintptr_t kIndirectionTableBaseLow = 0x80000000;
  static constexpr uintptr_t kGeneratedCodeExecuteBaseLow = 0xA0000000;
  static const uintptr_t kGeneratedCodeWriteBaseLow =
      kGeneratedCodeExecuteBaseLow + kGeneratedCodeSize + 1;

  // Guest-space bases used for indirection-slot arithmetic and as the
  // preferred fixed-VA allocation targets in Initialize(). Values match the
  // *Low constants; the encoded indirection path falls back to an OS-chosen
  // address (with indirection_table_base_bias_) when these cannot be mapped,
  // which is the path taken on Android arm64.
  static constexpr uintptr_t kIndirectionTableBase = kIndirectionTableBaseLow;
  static constexpr uintptr_t kGeneratedCodeExecuteBase =
      kGeneratedCodeExecuteBaseLow;
  static const uintptr_t kGeneratedCodeWriteBase = kGeneratedCodeWriteBaseLow;

  static constexpr size_t kMaximumFunctionCount = 1000000;

  struct UnwindReservation {
    size_t data_size = 0;
    size_t table_slot = 0;
    uint8_t* entry_address = 0;
  };

  CodeCacheBase() = default;

  // Default no-op for the OnCodePlaced hook.
  void OnCodePlaced(uint32_t guest_address, GuestFunction* function_info,
                    void* code_execute_address, size_t code_size) {}
  // Default function entry alignment (16 B). Derived caches (e.g. A64CodeCache)
  // can override to 64 B for hot functions when a64_align_hot_code is active.
  size_t PreferredEntryAlignment(size_t /*code_size*/) const { return 16; }

  std::filesystem::path file_name_;
  xe::memory::FileMappingHandle mapping_ =
      xe::memory::kFileMappingHandleInvalid;
  xe::global_critical_region global_critical_region_;
  uint32_t indirection_default_value_ = 0xFEEDF00D;
  uint8_t* indirection_table_base_ = nullptr;
  uint8_t* generated_code_execute_base_ = nullptr;
  uint8_t* generated_code_write_base_ = nullptr;
  size_t generated_code_offset_ = 0;
  std::atomic<size_t> generated_code_offset_hint_ = {0};
  std::atomic<uint32_t> active_emitters_{0};
  std::atomic<uint64_t> compilation_epoch_{0};
  std::mutex committed_indirection_mutex_;
  std::vector<std::pair<uint32_t, uint32_t>> committed_indirection_ranges_;
  // Last 64 MiB step logged by CheckCapacity.
  size_t capacity_log_mark_ = 0;
  std::atomic<size_t> generated_code_commit_mark_ = {0};
  std::vector<std::pair<uint64_t, GuestFunction*>> generated_code_map_;

  bool encoded_indirection_ = true;
  bool allow_fast_indirection_ = true;
  uintptr_t indirection_table_actual_base_ = 0;
  uintptr_t indirection_table_base_bias_ = 0;
  std::unique_ptr<uint64_t[]> external_indirection_targets_;
  std::atomic<uint32_t> external_indirection_target_count_{0};
  std::mutex external_indirection_mutex_;

 private:
  Derived& self() { return static_cast<Derived&>(*this); }

  // The code region is a fixed-size view and the allocator above is an
  // unchecked bump; committing past its end MAP_FIXEDs over whatever the OS
  // placed there and corrupts the process silently, so overflow must be loud.
  // The high-water logging shows a translation storm before it crashes.
  void CheckCapacity(size_t high_mark) {
    if (high_mark > kGeneratedCodeSize) {
      xe::FatalError(fmt::format(
          "JIT code cache exhausted: {} of {} bytes used. This is a hard cap; "
          "translation cannot continue safely.",
          high_mark, kGeneratedCodeSize));
    }
    constexpr size_t kLogStep = 64 * 1024 * 1024;
    if (high_mark / kLogStep > capacity_log_mark_) {
      capacity_log_mark_ = high_mark / kLogStep;
      XELOGW("JIT code cache high-water mark: {} MiB of {} MiB",
             high_mark >> 20, kGeneratedCodeSize >> 20);
    }
  }

  void EnsureCommitted(size_t high_mark) {
    using namespace xe::literals;
    size_t old_commit_mark =
        generated_code_commit_mark_.load(std::memory_order_acquire);
    while (high_mark > old_commit_mark) {
      const size_t new_commit_mark =
          xe::memory::ComputeCodeCacheNextCommitMark(
              old_commit_mark, high_mark, static_cast<size_t>(16_MiB),
              kGeneratedCodeSize);
#if XE_PLATFORM_WIN32
      if (generated_code_execute_base_ == generated_code_write_base_) {
        xe::memory::AllocFixed(generated_code_execute_base_, new_commit_mark,
                               xe::memory::AllocationType::kCommit,
                               xe::memory::PageAccess::kExecuteReadWrite);
      } else {
        xe::memory::AllocFixed(generated_code_execute_base_, new_commit_mark,
                               xe::memory::AllocationType::kCommit,
                               xe::memory::PageAccess::kExecuteReadOnly);
        xe::memory::AllocFixed(generated_code_write_base_, new_commit_mark,
                               xe::memory::AllocationType::kCommit,
                               xe::memory::PageAccess::kReadWrite);
      }
#else
      // On POSIX/Android, MapFileView (MAP_SHARED) and AllocFixed (MAP_JIT)
      // already set the final PROT_READ|PROT_EXEC and PROT_READ|PROT_WRITE
      // permissions on the full mapping; calling mprotect([0, new_commit_mark))
      // every 16 MiB is redundant and causes VMA churn while guest threads
      // execute concurrently.
#endif
      if (generated_code_commit_mark_.compare_exchange_weak(
              old_commit_mark, new_commit_mark, std::memory_order_release,
              std::memory_order_acquire)) {
        break;
      }
    }
  }
};

}  // namespace backend
}  // namespace cpu
}  // namespace xe

#endif  // XENIA_CPU_BACKEND_CODE_CACHE_BASE_H_
