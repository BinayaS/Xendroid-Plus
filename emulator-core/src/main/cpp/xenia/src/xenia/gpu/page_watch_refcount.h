/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_PAGE_WATCH_REFCOUNT_H_
#define XENIA_GPU_PAGE_WATCH_REFCOUNT_H_

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>

namespace xe {
namespace gpu {

constexpr uint32_t kPageWatchPhysicalMemoryMask = 0x1FFFFFFFu;
constexpr uint32_t kPageWatchPhysicalMemorySize = 512u * 1024u * 1024u;
constexpr uint32_t kPageWatchPageShift = 12u;
constexpr uint32_t kPageWatchPageCount =
    kPageWatchPhysicalMemorySize >> kPageWatchPageShift;
constexpr uint32_t kPageWatchBitmapWordCount = kPageWatchPageCount / 64u;
constexpr uint32_t kPageWatchMaxUnwatchExcess = 4u * 1024u * 1024u;

enum class PageWatchOwner : uint32_t {
  kShader = 0,
  kPm4Ib = 1,
};

// Shared reference-counted physical page armed-watch tracker across GPU
// write-watch caches (ShaderLoadWatchCache and Pm4IndirectBufferCache).
//
// Storage:
// - 128 K atomic uint32_t entries (512 KiB): low 16 bits = kShader refcount,
//   high 16 bits = kPm4Ib refcount (both saturating at 0xFFFF).
// - Three 16 KiB wait-free atomic bitmaps: combined_armed_, shader_armed_,
//   and ib_armed_. combined_armed_ only clears bit p when BOTH owners reach 0.
//
// Threading model:
// - Guest CPU fault handlers call IsPageArmedForOwner(), IsPageArmedAny(), and
//   AnyOtherArmedInWindow() wait-free, lock-free, allocation-free.
// - GPU thread (per-owner sequential; cross-owner safe) calls AcquireRange(),
//   ReleaseRange(), and ReleaseAll().
class SharedPageWatchRefcount {
 public:
  SharedPageWatchRefcount()
      : page_refs_(
            std::make_unique<std::atomic<uint32_t>[]>(kPageWatchPageCount)),
        combined_armed_(std::make_unique<std::atomic<uint64_t>[]>(
            kPageWatchBitmapWordCount)),
        shader_armed_(std::make_unique<std::atomic<uint64_t>[]>(
            kPageWatchBitmapWordCount)),
        ib_armed_(std::make_unique<std::atomic<uint64_t>[]>(
            kPageWatchBitmapWordCount)) {
    for (uint32_t i = 0; i < kPageWatchPageCount; ++i) {
      page_refs_[i].store(0u, std::memory_order_relaxed);
    }
    for (uint32_t i = 0; i < kPageWatchBitmapWordCount; ++i) {
      combined_armed_[i].store(0u, std::memory_order_relaxed);
      shader_armed_[i].store(0u, std::memory_order_relaxed);
      ib_armed_[i].store(0u, std::memory_order_relaxed);
    }
  }

  SharedPageWatchRefcount(const SharedPageWatchRefcount&) = delete;
  SharedPageWatchRefcount& operator=(const SharedPageWatchRefcount&) = delete;

  void AcquireRange(PageWatchOwner owner, uint32_t first_page,
                    uint32_t page_count) {
    if (!page_count || first_page >= kPageWatchPageCount) {
      return;
    }
    const uint32_t count =
        std::min(page_count, kPageWatchPageCount - first_page);
    const uint32_t shift = OwnerShift(owner);
    auto* owner_bitmap = OwnerBitmap(owner);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t page = first_page + i;
      uint32_t cur = page_refs_[page].load(std::memory_order_acquire);
      uint32_t prev_owner = 0;
      for (;;) {
        prev_owner = (cur >> shift) & 0xFFFFu;
        if (prev_owner >= 0xFFFFu) {
          break;
        }
        const uint32_t next = cur + (UINT32_C(1) << shift);
        if (page_refs_[page].compare_exchange_weak(
                cur, next, std::memory_order_seq_cst,
                std::memory_order_acquire)) {
          break;
        }
      }
      if (prev_owner == 0u) {
        const uint32_t w = page >> 6;
        const uint64_t bit = UINT64_C(1) << (page & 63u);
        owner_bitmap[w].fetch_or(bit, std::memory_order_seq_cst);
        combined_armed_[w].fetch_or(bit, std::memory_order_seq_cst);
      }
    }
  }

  void ReleaseRange(PageWatchOwner owner, uint32_t first_page,
                    uint32_t page_count) {
    if (!page_count || first_page >= kPageWatchPageCount) {
      return;
    }
    const uint32_t count =
        std::min(page_count, kPageWatchPageCount - first_page);
    const uint32_t shift = OwnerShift(owner);
    auto* owner_bitmap = OwnerBitmap(owner);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t page = first_page + i;
      uint32_t cur = page_refs_[page].load(std::memory_order_acquire);
      uint32_t next = cur;
      uint32_t prev_owner = 0;
      for (;;) {
        prev_owner = (cur >> shift) & 0xFFFFu;
        if (prev_owner == 0u) {
          break;
        }
        next = cur - (UINT32_C(1) << shift);
        if (page_refs_[page].compare_exchange_weak(
                cur, next, std::memory_order_seq_cst,
                std::memory_order_acquire)) {
          break;
        }
      }
      if (prev_owner == 1u) {
        const uint32_t w = page >> 6;
        const uint64_t bit = UINT64_C(1) << (page & 63u);
        owner_bitmap[w].fetch_and(~bit, std::memory_order_seq_cst);
        if (next == 0u) {
          combined_armed_[w].fetch_and(~bit, std::memory_order_seq_cst);
          // Re-check against a concurrent Acquire by the peer owner.
          if (page_refs_[page].load(std::memory_order_seq_cst) != 0u) {
            combined_armed_[w].fetch_or(bit, std::memory_order_seq_cst);
          }
        }
      }
    }
  }

  void ReleaseAll(PageWatchOwner owner) {
    const uint32_t shift = OwnerShift(owner);
    const uint32_t keep_mask = ~(UINT32_C(0xFFFF) << shift);
    auto* owner_bitmap = OwnerBitmap(owner);
    for (uint32_t w = 0; w < kPageWatchBitmapWordCount; ++w) {
      const uint64_t bits = owner_bitmap[w].load(std::memory_order_acquire);
      if (!bits) {
        continue;
      }
      uint64_t clear_combined_mask = 0;
      uint64_t rem = bits;
      while (rem) {
        const uint32_t b = static_cast<uint32_t>(std::countr_zero(rem));
        rem &= rem - 1u;
        const uint32_t page = (w << 6) + b;
        uint32_t cur = page_refs_[page].load(std::memory_order_acquire);
        uint32_t next = 0;
        do {
          next = cur & keep_mask;
        } while (!page_refs_[page].compare_exchange_weak(
            cur, next, std::memory_order_seq_cst, std::memory_order_acquire));
        if (next == 0u) {
          clear_combined_mask |= (UINT64_C(1) << b);
        }
      }
      owner_bitmap[w].fetch_and(~bits, std::memory_order_seq_cst);
      if (clear_combined_mask) {
        combined_armed_[w].fetch_and(~clear_combined_mask,
                                     std::memory_order_seq_cst);
        uint64_t restore_mask = 0;
        uint64_t check = clear_combined_mask;
        while (check) {
          const uint32_t b = static_cast<uint32_t>(std::countr_zero(check));
          check &= check - 1u;
          const uint32_t page = (w << 6) + b;
          if (page_refs_[page].load(std::memory_order_seq_cst) != 0u) {
            restore_mask |= (UINT64_C(1) << b);
          }
        }
        if (restore_mask) {
          combined_armed_[w].fetch_or(restore_mask, std::memory_order_seq_cst);
        }
      }
    }
  }

  // Wait-free, lock-free, allocation-free fault-handler queries.
  bool IsPageArmedForOwner(PageWatchOwner owner, uint32_t page) const {
    if (page >= kPageWatchPageCount) {
      return false;
    }
    const auto* owner_bitmap = OwnerBitmap(owner);
    const uint64_t word = owner_bitmap[page >> 6].load(std::memory_order_acquire);
    return (word & (UINT64_C(1) << (page & 63u))) != 0u;
  }

  bool IsPageArmedAny(uint32_t page) const {
    if (page >= kPageWatchPageCount) {
      return false;
    }
    const uint64_t word =
        combined_armed_[page >> 6].load(std::memory_order_acquire);
    return (word & (UINT64_C(1) << (page & 63u))) != 0u;
  }

  bool AnyOtherArmedInWindow(uint32_t win_first_word, uint32_t win_last_word,
                             uint32_t excl_first_page,
                             uint32_t excl_last_page) const {
    if (win_first_word >= kPageWatchBitmapWordCount) {
      return false;
    }
    win_last_word = std::min(win_last_word, kPageWatchBitmapWordCount - 1u);
    if (win_first_word > win_last_word) {
      return false;
    }
    for (uint32_t w = win_first_word; w <= win_last_word; ++w) {
      uint64_t armed = combined_armed_[w].load(std::memory_order_acquire);
      if (!armed) {
        continue;
      }
      const uint32_t word_base_page = w << 6;
      const uint32_t word_end_page = word_base_page + 63u;
      if (excl_first_page <= word_end_page &&
          excl_last_page >= word_base_page) {
        const uint32_t lo_bit = excl_first_page > word_base_page
                                    ? excl_first_page - word_base_page
                                    : 0u;
        const uint32_t hi_bit = excl_last_page < word_end_page
                                    ? excl_last_page - word_base_page
                                    : 63u;
        const uint32_t span = hi_bit - lo_bit + 1u;
        const uint64_t excluded_mask =
            span >= 64u ? ~UINT64_C(0)
                        : (((UINT64_C(1) << span) - 1u) << lo_bit);
        armed &= ~excluded_mask;
      }
      if (armed != 0u) {
        return true;
      }
    }
    return false;
  }

  uint16_t RefCount(PageWatchOwner owner, uint32_t page) const {
    if (page >= kPageWatchPageCount) {
      return 0u;
    }
    const uint32_t word = page_refs_[page].load(std::memory_order_acquire);
    return static_cast<uint16_t>((word >> OwnerShift(owner)) & 0xFFFFu);
  }

 private:
  static constexpr uint32_t OwnerShift(PageWatchOwner owner) noexcept {
    return owner == PageWatchOwner::kShader ? 0u : 16u;
  }

  std::atomic<uint64_t>* OwnerBitmap(PageWatchOwner owner) noexcept {
    return owner == PageWatchOwner::kShader ? shader_armed_.get()
                                            : ib_armed_.get();
  }

  const std::atomic<uint64_t>* OwnerBitmap(
      PageWatchOwner owner) const noexcept {
    return owner == PageWatchOwner::kShader ? shader_armed_.get()
                                            : ib_armed_.get();
  }

  std::unique_ptr<std::atomic<uint32_t>[]> page_refs_;
  std::unique_ptr<std::atomic<uint64_t>[]> combined_armed_;
  std::unique_ptr<std::atomic<uint64_t>[]> shader_armed_;
  std::unique_ptr<std::atomic<uint64_t>[]> ib_armed_;
};

}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_PAGE_WATCH_REFCOUNT_H_
