/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_DESCRIPTOR_BUFFER_H_
#define XENIA_GPU_VULKAN_VULKAN_DESCRIPTOR_BUFFER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>

namespace xe {
namespace gpu {
namespace vulkan {

inline constexpr uint64_t AlignUpPow2(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1u) & ~(alignment - 1u);
}

inline constexpr uint64_t AlignDownPow2(uint64_t value, uint64_t alignment) {
  return value & ~(alignment - 1u);
}

inline constexpr bool IsPow2NonZero(uint64_t value) {
  return value != 0u && (value & (value - 1u)) == 0u;
}

// Computes a safe Buffer 1 (RESOURCE | SAMPLER descriptor buffer) capacity:
// min(desired_size, max_sampler_range, sampler_address_space_size / 2)
// rounded down to descriptorBufferOffsetAlignment.
inline uint64_t ComputeSamplerDescriptorBufferSize(
    uint64_t desired_size, uint64_t max_sampler_range,
    uint64_t sampler_address_space_size, uint64_t offset_alignment) {
  if (!IsPow2NonZero(offset_alignment)) {
    return 0u;
  }
  uint64_t cap = std::min(desired_size, max_sampler_range);
  if (sampler_address_space_size > 0u) {
    cap = std::min(cap, sampler_address_space_size / 2u);
  }
  return AlignDownPow2(cap, offset_alignment);
}

// Submission-fenced linear ring allocator for VK_EXT_descriptor_buffer.
//
// Reserves [0, reserved_prefix_) for immutable descriptor sets (e.g., Set 0
// SharedMemory in Buffer 0) and manages [reserved_prefix_, capacity_) as a
// submission-fenced ring that aligns every allocation to
// descriptorBufferOffsetAlignment, never splits a set across wraparound, and
// never overwrites offsets belonging to submissions > completed_submission.
class DescriptorBufferRing {
 public:
  bool Initialize(uint64_t capacity, uint64_t alignment,
                  uint64_t reserved_prefix = 0u) {
    initialized_ = false;
    capacity_ = 0u;
    alignment_ = 0u;
    reserved_prefix_ = 0u;
    ring_size_ = 0u;
    Reset();
    if (!IsPow2NonZero(alignment)) {
      return false;
    }
    const uint64_t aligned_capacity = AlignDownPow2(capacity, alignment);
    const uint64_t aligned_prefix =
        reserved_prefix ? AlignUpPow2(reserved_prefix, alignment) : 0u;
    if (aligned_capacity <= aligned_prefix) {
      return false;
    }
    const uint64_t ring_size = aligned_capacity - aligned_prefix;
    if (ring_size < alignment) {
      return false;
    }
    capacity_ = aligned_capacity;
    alignment_ = alignment;
    reserved_prefix_ = aligned_prefix;
    ring_size_ = ring_size;
    initialized_ = true;
    return true;
  }

  void Reset() {
    head_abs_ = 0u;
    tail_abs_ = 0u;
    last_sealed_abs_ = 0u;
    open_submission_ = 0u;
    has_open_ = false;
    watermarks_.clear();
  }

  bool CanAllocate(uint64_t size) const {
    if (!initialized_ || size == 0u || size > ring_size_) {
      return false;
    }
    const uint64_t aligned_size = AlignUpPow2(size, alignment_);
    if (aligned_size == 0u || aligned_size > ring_size_) {
      return false;
    }
    const uint64_t rel_tail = tail_abs_ % ring_size_;
    const uint64_t pad =
        (rel_tail + aligned_size > ring_size_) ? (ring_size_ - rel_tail) : 0u;
    const uint64_t end_abs = tail_abs_ + pad + aligned_size;
    return (end_abs - head_abs_) <= ring_size_;
  }

  bool Allocate(uint64_t submission, uint64_t size, uint64_t& offset_out) {
    if (!initialized_ || size == 0u || size > ring_size_) {
      return false;
    }
    const uint64_t aligned_size = AlignUpPow2(size, alignment_);
    if (aligned_size == 0u || aligned_size > ring_size_) {
      return false;
    }
    const uint64_t rel_tail = tail_abs_ % ring_size_;
    const uint64_t pad =
        (rel_tail + aligned_size > ring_size_) ? (ring_size_ - rel_tail) : 0u;
    const uint64_t start_abs = tail_abs_ + pad;
    const uint64_t end_abs = start_abs + aligned_size;
    if ((end_abs - head_abs_) > ring_size_) {
      return false;
    }
    if (has_open_ && submission > open_submission_) {
      SealSubmission(open_submission_);
    }
    offset_out = reserved_prefix_ + (start_abs % ring_size_);
    tail_abs_ = end_abs;
    open_submission_ = submission;
    has_open_ = true;
    return true;
  }

  void SealSubmission(uint64_t submission) {
    if (!initialized_) {
      return;
    }
    if (tail_abs_ > last_sealed_abs_) {
      if (!watermarks_.empty() && watermarks_.back().first == submission) {
        watermarks_.back().second = tail_abs_;
      } else {
        watermarks_.emplace_back(submission, tail_abs_);
      }
      last_sealed_abs_ = tail_abs_;
    }
    if (has_open_ && open_submission_ <= submission) {
      has_open_ = false;
    }
  }

  void Reclaim(uint64_t completed_submission) {
    if (!initialized_) {
      return;
    }
    while (!watermarks_.empty() &&
           watermarks_.front().first <= completed_submission) {
      head_abs_ = std::max(head_abs_, watermarks_.front().second);
      watermarks_.pop_front();
    }
    if (head_abs_ == tail_abs_) {
      // Re-anchor monotonically at 0 when fully drained to prevent uint64
      // wrap concerns across multi-week sessions.
      head_abs_ = 0u;
      tail_abs_ = 0u;
      last_sealed_abs_ = 0u;
    }
  }

  uint64_t OldestPendingSubmission() const {
    if (!watermarks_.empty()) {
      return watermarks_.front().first;
    }
    return has_open_ ? open_submission_ : 0u;
  }

  uint64_t UsedBytes() const { return tail_abs_ - head_abs_; }
  uint64_t FreeBytes() const {
    return initialized_ ? (ring_size_ - (tail_abs_ - head_abs_)) : 0u;
  }
  uint64_t capacity() const { return capacity_; }
  uint64_t alignment() const { return alignment_; }
  uint64_t reserved_prefix() const { return reserved_prefix_; }
  uint64_t ring_size() const { return ring_size_; }
  bool initialized() const { return initialized_; }

 private:
  bool initialized_ = false;
  uint64_t capacity_ = 0u;
  uint64_t alignment_ = 0u;
  uint64_t reserved_prefix_ = 0u;
  uint64_t ring_size_ = 0u;
  uint64_t head_abs_ = 0u;
  uint64_t tail_abs_ = 0u;
  uint64_t last_sealed_abs_ = 0u;
  uint64_t open_submission_ = 0u;
  bool has_open_ = false;
  std::deque<std::pair<uint64_t, uint64_t>> watermarks_;
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_DESCRIPTOR_BUFFER_H_
