/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_RECENT_RESOLVE_SIG_SET_H_
#define XENIA_GPU_RECENT_RESOLVE_SIG_SET_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace xe {
namespace gpu {
namespace draw_cuts {

constexpr uint64_t kUmaReadbackStaleFrameGap = 64u;

// 8-slot LRU cache of recent resolve signatures per (address, length) key.
// Distinguishes one-shot aspect/format transitions (FIFA 19 #163: depth->color
// or color A -> color B on a reused scratch buffer, which are absent from the
// set and force a synchronous re-seed) from steady-state per-frame recurring
// ping-pong (Forza Horizon #65: up to 8 structural signatures alternating every
// frame on the same scratch range, all kept warm in the 8 slots with 0
// re-seeds/frame).
struct RecentResolveSigSet {
  static constexpr size_t kMaxSlots = 8u;

  struct Slot {
    uint32_t sig = 0u;
    uint64_t last_frame = 0u;
    bool valid = false;
  };

  std::array<Slot, kMaxSlots> slots{};

  // Records `sig` at `current_frame` and returns whether the caller must force
  // a synchronous re-seed.
  // - If `sig` is already present in a valid slot: updates `last_frame` and
  //   returns true iff `current_frame - prev_last_frame >= stale_gap`.
  // - If `sig` is absent: inserts into the first free slot (or evicts the slot
  //   with the smallest `last_frame`), returning false if the set was empty
  //   (initial write is already seeded by `!prev_write` / `first_resolve`) and
  //   true for any subsequent unseen signature.
  bool RecordAndShouldReseed(uint32_t sig, uint64_t current_frame,
                             uint64_t stale_gap = kUmaReadbackStaleFrameGap) {
    bool any_valid = false;
    size_t free_idx = kMaxSlots;
    size_t lru_idx = 0u;
    for (size_t i = 0; i < kMaxSlots; ++i) {
      if (slots[i].valid) {
        any_valid = true;
        if (slots[i].sig == sig) {
          const bool stale =
              current_frame >= slots[i].last_frame &&
              (current_frame - slots[i].last_frame) >= stale_gap;
          slots[i].last_frame = current_frame;
          return stale;
        }
        if (!slots[lru_idx].valid ||
            slots[i].last_frame < slots[lru_idx].last_frame) {
          lru_idx = i;
        }
      } else if (free_idx == kMaxSlots) {
        free_idx = i;
      }
    }
    const size_t target_idx = (free_idx < kMaxSlots) ? free_idx : lru_idx;
    slots[target_idx] = Slot{sig, current_frame, true};
    return any_valid;
  }
};

}  // namespace draw_cuts
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_RECENT_RESOLVE_SIG_SET_H_
