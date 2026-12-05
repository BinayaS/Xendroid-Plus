/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_XMA_CONTEXT_ATOMIC_H_
#define XENIA_APU_XMA_CONTEXT_ATOMIC_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xe {
namespace apu {

// Pure-logic constants matching XMA_CONTEXT_DATA (16 big-endian DWORDs in
// guest memory, host-endian bit positions after 32-bit byte swap).
inline constexpr size_t kXmaContextDwordCount = 16;

// DWORD 0 bit masks and shifts.
inline constexpr uint32_t kXmaDword0InputBuffer0PacketCountShift = 0;
inline constexpr uint32_t kXmaDword0InputBuffer0PacketCountMask = 0x00000FFFu;
inline constexpr uint32_t kXmaDword0LoopCountShift = 12;
inline constexpr uint32_t kXmaDword0LoopCountMask = 0x000FF000u;
inline constexpr uint32_t kXmaDword0InputBuffer0ValidShift = 20;
inline constexpr uint32_t kXmaDword0InputBuffer0ValidMask = 1u << 20;
inline constexpr uint32_t kXmaDword0InputBuffer1ValidShift = 21;
inline constexpr uint32_t kXmaDword0InputBuffer1ValidMask = 1u << 21;
inline constexpr uint32_t kXmaDword0OutputBufferBlockCountShift = 22;
inline constexpr uint32_t kXmaDword0OutputBufferBlockCountMask = 0x1Fu << 22;
inline constexpr uint32_t kXmaDword0OutputBufferWriteOffsetShift = 27;
inline constexpr uint32_t kXmaDword0OutputBufferWriteOffsetMask = 0x1Fu << 27;

// DWORD 1 bit masks and shifts.
inline constexpr uint32_t kXmaDword1InputBuffer1PacketCountShift = 0;
inline constexpr uint32_t kXmaDword1InputBuffer1PacketCountMask = 0x00000FFFu;
inline constexpr uint32_t kXmaDword1LoopSubframeEndShift = 12;
inline constexpr uint32_t kXmaDword1LoopSubframeEndMask = 0x3u << 12;
inline constexpr uint32_t kXmaDword1LoopSubframeSkipShift = 17;
inline constexpr uint32_t kXmaDword1LoopSubframeSkipMask = 0x7u << 17;
inline constexpr uint32_t kXmaDword1SubframeDecodeCountShift = 20;
inline constexpr uint32_t kXmaDword1SubframeDecodeCountMask = 0xFu << 20;
inline constexpr uint32_t kXmaDword1DecodeSubframeShift = 24;
inline constexpr uint32_t kXmaDword1DecodeSubframeMask = 0x7u << 24;
inline constexpr uint32_t kXmaDword1SampleRateShift = 27;
inline constexpr uint32_t kXmaDword1SampleRateMask = 0x3u << 27;
inline constexpr uint32_t kXmaDword1IsStereoShift = 29;
inline constexpr uint32_t kXmaDword1IsStereoMask = 1u << 29;
inline constexpr uint32_t kXmaDword1OutputBufferValidShift = 31;
inline constexpr uint32_t kXmaDword1OutputBufferValidMask = 1u << 31;

// DWORD 2 bit masks and shifts.
inline constexpr uint32_t kXmaDword2InputBufferReadOffsetShift = 0;
inline constexpr uint32_t kXmaDword2InputBufferReadOffsetMask = 0x03FFFFFFu;
inline constexpr uint32_t kXmaDword2ErrorStatusShift = 26;
inline constexpr uint32_t kXmaDword2ErrorStatusMask = 0x1Fu << 26;
inline constexpr uint32_t kXmaDword2ErrorSetShift = 31;
inline constexpr uint32_t kXmaDword2ErrorSetMask = 1u << 31;

// DWORD 3 bit masks and shifts.
inline constexpr uint32_t kXmaDword3LoopStartShift = 0;
inline constexpr uint32_t kXmaDword3LoopStartMask = 0x03FFFFFFu;
inline constexpr uint32_t kXmaDword3ParserErrorStatusShift = 26;
inline constexpr uint32_t kXmaDword3ParserErrorStatusMask = 0x1Fu << 26;
inline constexpr uint32_t kXmaDword3ParserErrorSetShift = 31;
inline constexpr uint32_t kXmaDword3ParserErrorSetMask = 1u << 31;

// DWORD 4 bit masks and shifts.
inline constexpr uint32_t kXmaDword4LoopEndShift = 0;
inline constexpr uint32_t kXmaDword4LoopEndMask = 0x03FFFFFFu;
inline constexpr uint32_t kXmaDword4PacketMetadataShift = 26;
inline constexpr uint32_t kXmaDword4PacketMetadataMask = 0x1Fu << 26;
inline constexpr uint32_t kXmaDword4CurrentBufferShift = 31;
inline constexpr uint32_t kXmaDword4CurrentBufferMask = 1u << 31;

// DWORD 5..8 full-word physical pointers.
inline constexpr size_t kXmaDwordInputBuffer0Ptr = 5;
inline constexpr size_t kXmaDwordInputBuffer1Ptr = 6;
inline constexpr size_t kXmaDwordOutputBufferPtr = 7;
inline constexpr size_t kXmaDwordWorkBufferPtr = 8;

// DWORD 9 bit masks and shifts (guest-owned output_buffer_read_offset).
inline constexpr uint32_t kXmaDword9OutputBufferReadOffsetShift = 0;
inline constexpr uint32_t kXmaDword9OutputBufferReadOffsetMask = 0x0000001Fu;
inline constexpr uint32_t kXmaDword9StopWhenDoneShift = 30;
inline constexpr uint32_t kXmaDword9StopWhenDoneMask = 1u << 30;
inline constexpr uint32_t kXmaDword9InterruptWhenDoneShift = 31;
inline constexpr uint32_t kXmaDword9InterruptWhenDoneMask = 1u << 31;

inline constexpr uint32_t kXmaAtomicBytesPerPacket = 2048;
inline constexpr uint32_t kXmaAtomicBitsPerPacket =
    kXmaAtomicBytesPerPacket * 8;
inline constexpr uint32_t kXmaAtomicBitsPerPacketHeader = 32;

inline constexpr uint32_t ByteSwapXmaU32(uint32_t v) noexcept {
  return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
         ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
}

// Atomically loads a single big-endian DWORD from guest XMA context memory
// with acquire ordering (or seq_cst when requested) and returns its host-order
// value.
inline uint32_t AtomicLoadXmaDword(
    const void* context_ptr, size_t dword_idx,
    std::memory_order order = std::memory_order_acquire) noexcept {
  const auto* slot =
      reinterpret_cast<const uint32_t*>(context_ptr) + dword_idx;
#if defined(_MSC_VER) && !defined(__clang__)
  const uint32_t raw_be = std::atomic_ref<const uint32_t>(*slot).load(order);
#else
  const int mem_order =
      (order == std::memory_order_seq_cst) ? __ATOMIC_SEQ_CST : __ATOMIC_ACQUIRE;
  const uint32_t raw_be = __atomic_load_n(slot, mem_order);
#endif
  return ByteSwapXmaU32(raw_be);
}

// Atomically stores a host-order value as a single big-endian DWORD into guest
// XMA context memory with release ordering.
inline void AtomicStoreXmaDword(void* context_ptr, size_t dword_idx,
                                uint32_t host_value) noexcept {
  auto* slot = reinterpret_cast<uint32_t*>(context_ptr) + dword_idx;
  const uint32_t raw_be = ByteSwapXmaU32(host_value);
#if defined(_MSC_VER) && !defined(__clang__)
  std::atomic_ref<uint32_t>(*slot).store(raw_be, std::memory_order_release);
#else
  __atomic_store_n(slot, raw_be, __ATOMIC_RELEASE);
#endif
}

// Atomically updates ONLY the bits selected by |mask| in |dword_idx| of guest
// XMA context memory (stored big-endian) via a per-DWORD CAS loop (default
// acq_rel, or seq_cst when participating in the DWORD 1 / DWORD 9 Dekker
// ring-full check). Never reads or writes neighboring DWORDs, preventing lost
// updates between concurrent guest XMASet* shims and
// XmaContextNew::StoreContextMerged().
inline uint32_t AtomicUpdateXmaDword(
    void* context_ptr, size_t dword_idx, uint32_t mask, uint32_t value,
    std::memory_order success_order = std::memory_order_acq_rel) noexcept {
  auto* slot = reinterpret_cast<uint32_t*>(context_ptr) + dword_idx;
  const uint32_t masked_value = value & mask;
#if defined(_MSC_VER) && !defined(__clang__)
  std::atomic_ref<uint32_t> ref(*slot);
  uint32_t expected_be = ref.load(std::memory_order_acquire);
  for (;;) {
    const uint32_t expected_host = ByteSwapXmaU32(expected_be);
    const uint32_t desired_host = (expected_host & ~mask) | masked_value;
    const uint32_t desired_be = ByteSwapXmaU32(desired_host);
    if (ref.compare_exchange_weak(expected_be, desired_be, success_order,
                                  std::memory_order_acquire)) {
      return desired_host;
    }
  }
#else
  const int cas_order = (success_order == std::memory_order_seq_cst)
                            ? __ATOMIC_SEQ_CST
                            : __ATOMIC_ACQ_REL;
  uint32_t expected_be = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
  for (;;) {
    const uint32_t expected_host = ByteSwapXmaU32(expected_be);
    const uint32_t desired_host = (expected_host & ~mask) | masked_value;
    const uint32_t desired_be = ByteSwapXmaU32(desired_host);
    if (__atomic_compare_exchange_n(slot, &expected_be, desired_be,
                                    /*weak=*/true, cas_order,
                                    __ATOMIC_ACQUIRE)) {
      return desired_host;
    }
  }
#endif
}

// Atomically snapshots all 16 big-endian DWORDs of an XMA_CONTEXT_DATA into
// host-order uint32_t words.
inline void AtomicLoadXmaContextDwords(const void* context_ptr,
                                       uint32_t out_dwords[16]) noexcept {
  for (size_t i = 0; i < kXmaContextDwordCount; ++i) {
    out_dwords[i] = AtomicLoadXmaDword(context_ptr, i);
  }
}

// Atomically writes all 16 host-order DWORDs as big-endian into guest memory
// (used by full initialization / Clear where caller holds exclusive context
// state).
inline void AtomicStoreXmaContextDwords(void* context_ptr,
                                        const uint32_t in_dwords[16]) noexcept {
  for (size_t i = 0; i < kXmaContextDwordCount; ++i) {
    AtomicStoreXmaDword(context_ptr, i, in_dwords[i]);
  }
}

// Pure-logic per-DWORD CAS merge for XmaContextNew::StoreContextMerged().
// Applies ONLY fields genuinely modified between |initial_dwords| and
// |data_dwords| across DWORDs 0..4, NEVER writes DWORD 9 (guest-owned
// output_buffer_read_offset), and guards output_buffer_valid clearing against
// a concurrent guest ring drain + revalidation via a Dekker seq_cst re-check
// of DWORD 9.
inline void StoreXmaContextMergedAtomic(const uint32_t data_dwords[16],
                                        const uint32_t initial_dwords[16],
                                        void* context_ptr) noexcept {
  // Every per-DWORD CAS below uses release/acq_rel (or seq_cst), publishing
  // decoded PCM written to guest output ring memory before any offset or
  // validity bit becomes visible to the guest.

  // DWORD 4: current_buffer (only if modified).
  if ((data_dwords[4] & kXmaDword4CurrentBufferMask) !=
      (initial_dwords[4] & kXmaDword4CurrentBufferMask)) {
    AtomicUpdateXmaDword(context_ptr, 4, kXmaDword4CurrentBufferMask,
                         data_dwords[4]);
  }

  // DWORD 3: parser_error_status, parser_error_set (only modified fields).
  {
    uint32_t mask = 0;
    if ((data_dwords[3] & kXmaDword3ParserErrorStatusMask) !=
        (initial_dwords[3] & kXmaDword3ParserErrorStatusMask)) {
      mask |= kXmaDword3ParserErrorStatusMask;
    }
    if ((data_dwords[3] & kXmaDword3ParserErrorSetMask) !=
        (initial_dwords[3] & kXmaDword3ParserErrorSetMask)) {
      mask |= kXmaDword3ParserErrorSetMask;
    }
    if (mask) {
      AtomicUpdateXmaDword(context_ptr, 3, mask, data_dwords[3]);
    }
  }

  // DWORD 2: input_buffer_read_offset, error_status, error_set (only modified).
  {
    uint32_t mask = 0;
    if ((data_dwords[2] & kXmaDword2InputBufferReadOffsetMask) !=
        (initial_dwords[2] & kXmaDword2InputBufferReadOffsetMask)) {
      mask |= kXmaDword2InputBufferReadOffsetMask;
    }
    if ((data_dwords[2] & kXmaDword2ErrorStatusMask) !=
        (initial_dwords[2] & kXmaDword2ErrorStatusMask)) {
      mask |= kXmaDword2ErrorStatusMask;
    }
    if ((data_dwords[2] & kXmaDword2ErrorSetMask) !=
        (initial_dwords[2] & kXmaDword2ErrorSetMask)) {
      mask |= kXmaDword2ErrorSetMask;
    }
    if (mask) {
      AtomicUpdateXmaDword(context_ptr, 2, mask, data_dwords[2]);
    }
  }

  // DWORD 0: loop_count, output_buffer_write_offset (only if modified), and
  // clearing input_buffer_0/1_valid ONLY on a 1->0 transition consumed by
  // Work() (never overwriting a concurrent 0->1 guest refill).
  {
    uint32_t mask = 0;
    uint32_t value = 0;
    if ((data_dwords[0] & kXmaDword0LoopCountMask) !=
        (initial_dwords[0] & kXmaDword0LoopCountMask)) {
      mask |= kXmaDword0LoopCountMask;
      value |= data_dwords[0] & kXmaDword0LoopCountMask;
    }
    if ((data_dwords[0] & kXmaDword0OutputBufferWriteOffsetMask) !=
        (initial_dwords[0] & kXmaDword0OutputBufferWriteOffsetMask)) {
      mask |= kXmaDword0OutputBufferWriteOffsetMask;
      value |= data_dwords[0] & kXmaDword0OutputBufferWriteOffsetMask;
    }
    if ((initial_dwords[0] & kXmaDword0InputBuffer0ValidMask) &&
        !(data_dwords[0] & kXmaDword0InputBuffer0ValidMask)) {
      mask |= kXmaDword0InputBuffer0ValidMask;
      // value bit stays 0 to clear.
    }
    if ((initial_dwords[0] & kXmaDword0InputBuffer1ValidMask) &&
        !(data_dwords[0] & kXmaDword0InputBuffer1ValidMask)) {
      mask |= kXmaDword0InputBuffer1ValidMask;
      // value bit stays 0 to clear.
    }
    if (mask) {
      AtomicUpdateXmaDword(context_ptr, 0, mask, value);
    }
  }

  // DWORD 1: decode_subframe (only if modified), plus conditional clear of
  // output_buffer_valid ONLY if guest has NOT advanced output_buffer_read_offset
  // in DWORD 9 while Work() was running.
  {
    uint32_t mask = 0;
    uint32_t value = 0;
    if ((data_dwords[1] & kXmaDword1DecodeSubframeMask) !=
        (initial_dwords[1] & kXmaDword1DecodeSubframeMask)) {
      mask |= kXmaDword1DecodeSubframeMask;
      value |= data_dwords[1] & kXmaDword1DecodeSubframeMask;
    }
    const bool wants_clear_output_valid =
        (initial_dwords[1] & kXmaDword1OutputBufferValidMask) != 0 &&
        (data_dwords[1] & kXmaDword1OutputBufferValidMask) == 0;
    const uint32_t initial_read_offset =
        initial_dwords[9] & kXmaDword9OutputBufferReadOffsetMask;
    bool cleared_output_valid = false;
    if (wants_clear_output_valid) {
      const uint32_t current_read_offset =
          AtomicLoadXmaDword(context_ptr, 9) &
          kXmaDword9OutputBufferReadOffsetMask;
      if (current_read_offset == initial_read_offset) {
        mask |= kXmaDword1OutputBufferValidMask;
        // value bit stays 0 to clear.
        cleared_output_valid = true;
      }
    }
    if (mask) {
      AtomicUpdateXmaDword(
          context_ptr, 1, mask, value,
          cleared_output_valid ? std::memory_order_seq_cst
                               : std::memory_order_acq_rel);
    }
    if (cleared_output_valid) {
      // Dekker seq_cst re-check: pairs with seq_cst DWORD 1 clear above and
      // guest DWORD 9 update. If the guest advanced output_buffer_read_offset
      // right after our initial DWORD 9 check (and possibly revalidated bit 31
      // before our DWORD 1 CAS cleared it), restore output_buffer_valid = 1 so
      // the ring can never stall with free space available.
      const uint32_t post_read_offset =
          AtomicLoadXmaDword(context_ptr, 9, std::memory_order_seq_cst) &
          kXmaDword9OutputBufferReadOffsetMask;
      if (post_read_offset != initial_read_offset) {
        AtomicUpdateXmaDword(context_ptr, 1, kXmaDword1OutputBufferValidMask,
                             kXmaDword1OutputBufferValidMask,
                             std::memory_order_seq_cst);
      }
    }
  }

  // DWORD 9 is owned by the guest (output_buffer_read_offset); Work() NEVER
  // writes it.
}

// Cooperative fiber hooks registered by GuestScheduler (in xenia-kernel) so
// xenia-apu remains completely free of a circular link dependency on
// xenia-kernel while still yielding cooperatively when called on a fiber.
struct XmaFiberHooks {
  // Returns true if the current host thread is executing a cooperative fiber.
  bool (*is_fiber)() = nullptr;
  // Cooperatively yields the current fiber. |park| true parks until woken by
  // wake_waiters() or a short scheduler backoff; |park| false does a fast yield.
  void (*yield_fiber)(bool park) = nullptr;
  // Wakes dispatch CPUs that may have a fiber parked waiting on XMA work/lock.
  void (*wake_waiters)() = nullptr;
};

inline std::atomic<const XmaFiberHooks*>& XmaFiberHooksSlot() noexcept {
  static std::atomic<const XmaFiberHooks*> slot{nullptr};
  return slot;
}

inline void SetXmaFiberHooks(const XmaFiberHooks* hooks) noexcept {
  XmaFiberHooksSlot().store(hooks, std::memory_order_release);
}

inline const XmaFiberHooks* GetXmaFiberHooks() noexcept {
  return XmaFiberHooksSlot().load(std::memory_order_acquire);
}

inline bool IsOnXmaCooperativeFiber() noexcept {
  const XmaFiberHooks* hooks = GetXmaFiberHooks();
  return hooks && hooks->is_fiber && hooks->is_fiber();
}

inline void YieldXmaCooperativeFiber(bool park) noexcept {
  const XmaFiberHooks* hooks = GetXmaFiberHooks();
  if (hooks && hooks->yield_fiber) {
    hooks->yield_fiber(park);
  }
}

inline void WakeXmaCooperativeWaiters() noexcept {
  const XmaFiberHooks* hooks = GetXmaFiberHooks();
  if (hooks && hooks->wake_waiters) {
    hooks->wake_waiters();
  }
}

// Pure-logic kick sequence handshake shared by XmaContext and host TSan /
// fiber-cooperative unit tests.
// Uses acq_rel on BeginKick() so all prior writes to guest XMA_CONTEXT_DATA
// happen-before ConsumeKick() observes the bumped sequence on ARM64.
class XmaKickHandshake {
 public:
  uint64_t BeginKick() noexcept {
    return kick_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
  }

  void ConsumeKick() noexcept {
    serviced_kick_seq_.store(kick_seq_.load(std::memory_order_acquire),
                             std::memory_order_relaxed);
  }

  void CompleteConsumedKick() noexcept {
    PublishDone(serviced_kick_seq_.load(std::memory_order_relaxed));
  }

  void CancelPendingKicks() noexcept {
    PublishDone(kick_seq_.load(std::memory_order_acquire));
  }

  uint64_t done_seq() const noexcept {
    return done_seq_.load(std::memory_order_acquire);
  }

  uint64_t kick_seq() const noexcept {
    return kick_seq_.load(std::memory_order_acquire);
  }

  uint64_t serviced_kick_seq() const noexcept {
    return serviced_kick_seq_.load(std::memory_order_relaxed);
  }

  uint32_t fiber_waiters() const noexcept {
    return fiber_waiters_.load(std::memory_order_acquire);
  }

  struct ScopedFiberWaiter {
    explicit ScopedFiberWaiter(XmaKickHandshake* hs) noexcept : hs_(hs) {
      if (hs_) {
        hs_->fiber_waiters_.fetch_add(1, std::memory_order_seq_cst);
      }
    }
    ~ScopedFiberWaiter() noexcept {
      if (hs_) {
        hs_->fiber_waiters_.fetch_sub(1, std::memory_order_release);
      }
    }
    ScopedFiberWaiter(const ScopedFiberWaiter&) = delete;
    ScopedFiberWaiter& operator=(const ScopedFiberWaiter&) = delete;

   private:
    XmaKickHandshake* hs_;
  };

  // Publishes |seq| monotonically as done and wakes any waiting cooperative
  // fibers.
  template <typename HostSignalFn>
  void PublishDone(uint64_t seq, HostSignalFn&& on_host_signal) noexcept {
    uint64_t seen = done_seq_.load(std::memory_order_relaxed);
    while (seen < seq &&
           !done_seq_.compare_exchange_weak(seen, seq,
                                            std::memory_order_seq_cst,
                                            std::memory_order_relaxed)) {
    }
    on_host_signal();
    // Dekker seq_cst check: pairs with ScopedFiberWaiter's seq_cst fetch_add
    // and WaitForKick's seq_cst load of done_seq_.
    if (fiber_waiters_.load(std::memory_order_seq_cst) > 0) {
      WakeXmaCooperativeWaiters();
    }
  }

  void PublishDone(uint64_t seq) noexcept {
    PublishDone(seq, []() {});
  }

  void NotifyFiberWaitersIfAny() noexcept {
    if (fiber_waiters_.load(std::memory_order_seq_cst) > 0) {
      WakeXmaCooperativeWaiters();
    }
  }

  // Waits until done_seq_ >= target. On a cooperative fiber, yields
  // cooperatively via XmaFiberHooks (never blocking the dispatch thread). Off
  // a fiber, calls |host_wait_2ms| in a loop. |on_slow_100ms| is invoked once
  // if the wait reaches 100 ms.
  template <typename HostWaitFn, typename SlowLogFn>
  void WaitForKick(uint64_t target, HostWaitFn&& host_wait_2ms,
                   SlowLogFn&& on_slow_100ms) {
    if (done_seq_.load(std::memory_order_acquire) >= target) {
      return;
    }
    if (IsOnXmaCooperativeFiber()) {
      ScopedFiberWaiter waiter_guard(this);
      const auto wait_start = std::chrono::steady_clock::now();
      bool logged_slow = false;
      uint32_t spins = 0;
      while (done_seq_.load(std::memory_order_seq_cst) < target) {
        // First yield fast so any co-resident ready fiber can run without park
        // overhead; park after 1 quick yield so an idle CPU sleeps until
        // PublishDone() calls WakeXmaCooperativeWaiters().
        YieldXmaCooperativeFiber(/*park=*/spins > 0);
        ++spins;
        if (!logged_slow && (spins & 15u) == 0u) {
          const auto elapsed_ms =
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - wait_start)
                  .count();
          if (elapsed_ms >= 100) {
            logged_slow = true;
            on_slow_100ms();
          }
        }
      }
      return;
    }

    uint32_t waited_ms = 0;
    while (done_seq_.load(std::memory_order_acquire) < target) {
      if (!host_wait_2ms()) {
        return;
      }
      waited_ms += 2;
      if (waited_ms == 100) {
        on_slow_100ms();
      }
    }
  }

 private:
  std::atomic<uint64_t> kick_seq_{0};
  std::atomic<uint64_t> done_seq_{0};
  std::atomic<uint64_t> serviced_kick_seq_{0};
  std::atomic<uint32_t> fiber_waiters_{0};
};

// Pure-logic XMA2/XMA1 packet first-frame offset (in bits, including the 32-bit
// packet header), matching xma::GetPacketFrameOffset().
inline uint32_t GetXmaPacketFirstFrameOffsetBits(const uint8_t* packet) noexcept {
  const uint32_t val = static_cast<uint16_t>(
      ((static_cast<uint32_t>(packet[0]) & 0x3u) << 13) |
      (static_cast<uint32_t>(packet[1]) << 5) |
      (static_cast<uint32_t>(packet[2]) >> 3));
  return val + kXmaAtomicBitsPerPacketHeader;
}

inline uint8_t GetXmaPacketSkipCountByte(const uint8_t* packet) noexcept {
  return packet[3];
}

struct XmaInputBufferView {
  const uint8_t* data = nullptr;
  uint32_t packet_count = 0;
  bool valid = false;
};

struct XmaNextFrameResult {
  uint32_t offset = kXmaAtomicBitsPerPacketHeader;
  uint32_t buffers_consumed = 0;
  // True when FindNextFrame stopped because the destination buffer was not
  // valid yet (and ends_on_packet_end was false), so the caller must resolve
  // GetPacketFrameOffset() once that buffer becomes valid.
  bool pending_buffer_start = false;
};

// Pure-logic implementation of XmaContextNew::FindNextFrame().
// Resolves the next frame start bit offset across up to two ring input buffers,
// following packet skip counts and handling split-frame tails without ever
// stranding a buffer-switch at raw offset 32 when the target buffer wasn't
// populated yet.
inline XmaNextFrameResult FindNextXmaFrameInBuffers(
    const XmaInputBufferView buffers[2], uint32_t current_buffer,
    uint32_t next_packet_index, uint32_t split_tail_bits = 0,
    bool ends_on_packet_end = false) noexcept {
  XmaNextFrameResult result{};
  uint32_t buffer_index = current_buffer & 1u;
  uint32_t packet_index = next_packet_index;
  uint32_t packet_count = buffers[buffer_index].packet_count;
  while (true) {
    if (packet_index >= packet_count) {
      if (++result.buffers_consumed == 2) {
        result.offset = kXmaAtomicBitsPerPacketHeader;
        result.pending_buffer_start = !ends_on_packet_end;
        return result;
      }
      buffer_index ^= 1u;
      packet_index -= packet_count;
      packet_count = buffers[buffer_index].packet_count;
      if (!buffers[buffer_index].valid || !buffers[buffer_index].data) {
        result.offset =
            packet_index * kXmaAtomicBitsPerPacket +
            kXmaAtomicBitsPerPacketHeader;
        result.pending_buffer_start = !ends_on_packet_end;
        return result;
      }
      continue;
    }

    // The next frame starts right after the header, whatever it says. EA's
    // XMA1 headers say no frame starts there.
    if (ends_on_packet_end) {
      result.offset =
          packet_index * kXmaAtomicBitsPerPacket +
          kXmaAtomicBitsPerPacketHeader;
      result.pending_buffer_start = false;
      return result;
    }

    const uint8_t* packet =
        buffers[buffer_index].data +
        static_cast<size_t>(packet_index) * kXmaAtomicBytesPerPacket;
    const uint32_t frame_offset = GetXmaPacketFirstFrameOffsetBits(packet);
    if (frame_offset < kXmaAtomicBitsPerPacket) {
      result.offset =
          packet_index * kXmaAtomicBitsPerPacket +
          (split_tail_bits ? (kXmaAtomicBitsPerPacketHeader + split_tail_bits)
                           : frame_offset);
      result.pending_buffer_start = false;
      return result;
    }
    split_tail_bits = 0;

    // No frame starts in this packet, only the tail of one split across the
    // packet boundary. Follow its skip count to the stream's next packet.
    const uint8_t skip = GetXmaPacketSkipCountByte(packet);
    packet_index = (skip == 0xFFu) ? packet_count : (packet_index + skip + 1u);
  }
}

// Clamps Consume() subframe block writes against available ring buffer blocks
// so consume-only or full-ring contexts never overwrite unread PCM.
inline constexpr int32_t ClampXmaConsumeSubframeBlocks(
    uint8_t current_frame_remaining_subframes, uint32_t subframe_decode_count,
    bool is_stereo, int32_t remaining_output_blocks) noexcept {
  if (current_frame_remaining_subframes == 0) {
    return 0;
  }
  const uint32_t effective_sdc =
      subframe_decode_count > 0 ? subframe_decode_count : 1u;
  const int32_t requested = static_cast<int32_t>(
      std::min<uint32_t>(current_frame_remaining_subframes,
                         effective_sdc << (is_stereo ? 1u : 0u)));
  const int32_t available =
      remaining_output_blocks > 0 ? remaining_output_blocks : 0;
  return requested < available ? requested : available;
}

}  // namespace apu
}  // namespace xe

#endif  // XENIA_APU_XMA_CONTEXT_ATOMIC_H_
