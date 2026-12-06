/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_TILING_BAND_DRAW_SET_H_
#define XENIA_GPU_TILING_BAND_DRAW_SET_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe {
namespace gpu {

// Open-addressed draw-key set for predicated tiling band merging
// (`merge_tiling_bands`). Each slot records both the sequence `epoch` (for O(1)
// Clear() between band sequences) and `first_band` (the band that first saw the
// key), so intra-band replays of a key in Band 1/2 (`kSameBand`) still execute
// while only cross-band duplicates already drawn in an earlier band
// (`kEarlierBand`) are skipped.
struct TilingBandDrawSet {
  enum class InsertResult : uint8_t {
    kNew,
    kSameBand,
    kEarlierBand,
  };

  struct Slot {
    uint64_t key = 0;
    uint32_t epoch = 0;
    uint32_t first_band = 0;
  };
  static_assert(sizeof(Slot) == 16,
                "TilingBandDrawSet::Slot should stay 16 bytes (4 per cacheline)");

  std::vector<Slot> slots;
  uint32_t count = 0;
  uint32_t epoch = 0;

  void Clear() {
    count = 0;
    // Keys of older epochs read as empty; epoch 0 is the zero fill.
    if (++epoch == 0) {
      for (Slot& slot : slots) {
        slot.epoch = 0;
      }
      epoch = 1;
    }
  }

  InsertResult Insert(uint64_t key, uint32_t band) {
    if (!epoch) {
      epoch = 1;
    }
    if ((size_t(count) + 1) * 2 > slots.size()) {
      // Grow at half load, keeping the current epoch's keys and preserving
      // each slot's original first_band across rehash.
      std::vector<Slot> old_slots;
      old_slots.swap(slots);
      const size_t size = std::max(size_t(8192), old_slots.size() * 2);
      slots.assign(size, Slot{});
      count = 0;
      for (const Slot& old_slot : old_slots) {
        if (old_slot.epoch == epoch) {
          Insert(old_slot.key, old_slot.first_band);
        }
      }
    }
    const size_t mask = slots.size() - 1;
    // The top bits of a multiplicative hash (the address keys are dword
    // addresses, so the low bits of the product carry little).
    size_t index = size_t((key * UINT64_C(0x9E3779B97F4A7C15)) >> 40) & mask;
    for (;;) {
      if (slots[index].epoch != epoch) {
        slots[index].key = key;
        slots[index].epoch = epoch;
        slots[index].first_band = band;
        ++count;
        return InsertResult::kNew;
      }
      if (slots[index].key == key) {
        return slots[index].first_band == band ? InsertResult::kSameBand
                                               : InsertResult::kEarlierBand;
      }
      index = (index + 1) & mask;
    }
  }
};

}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_TILING_BAND_DRAW_SET_H_
