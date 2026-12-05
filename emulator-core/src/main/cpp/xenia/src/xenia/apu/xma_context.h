/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_XMA_CONTEXT_H_
#define XENIA_APU_XMA_CONTEXT_H_

#include <array>
#include <atomic>
#include <chrono>

#include "xenia/base/logging.h"
#include <mutex>
#include <queue>

#include "xenia/apu/xma_context_atomic.h"
#include "xenia/base/threading.h"
#include "xenia/memory.h"
#include "xenia/xbox.h"

// XMA audio format:
// From research, XMA appears to be based on WMA Pro with
// a few (very slight) modifications.
// XMA2 is fully backwards-compatible with XMA1.

// Helpful resources:
// https://github.com/koolkdev/libertyv/blob/master/libav_wrapper/xma2dec.c
// https://hcs64.com/mboard/forum.php?showthread=14818
// https://github.com/hrydgard/minidx9/blob/master/Include/xma2defs.h

// Forward declarations
struct AVCodec;
struct AVCodecParserContext;
struct AVCodecContext;
struct AVFrame;
struct AVPacket;

namespace xe {
namespace apu {

// This is stored in guest space in big-endian order.
// We load and swap the whole thing to splat here so that we can
// use bitfields.
// This could be important:
// https://www.fmod.org/questions/question/forum-15859
// Appears to be dumped in order (for the most part)

struct XMA_CONTEXT_DATA {
  // DWORD 0
  uint32_t input_buffer_0_packet_count : 12;  // XMASetInputBuffer0, number of
                                              // 2KB packets. Max 4095 packets.
                                              // These packets form a block.
  uint32_t loop_count : 8;                    // +12bit, XMASetLoopData NumLoops
  uint32_t input_buffer_0_valid : 1;          // +20bit, XMAIsInputBuffer0Valid
  uint32_t input_buffer_1_valid : 1;          // +21bit, XMAIsInputBuffer1Valid
  uint32_t output_buffer_block_count : 5;     // +22bit SizeWrite 256byte blocks
  uint32_t output_buffer_write_offset : 5;    // +27bit
                                              // XMAGetOutputBufferWriteOffset
                                              // AKA OffsetWrite

  // DWORD 1
  uint32_t input_buffer_1_packet_count : 12;  // XMASetInputBuffer1, number of
                                              // 2KB packets. Max 4095 packets.
                                              // These packets form a block.
  uint32_t loop_subframe_end : 2;             // +12bit, XMASetLoopData
  uint32_t unk_dword_1_a : 3;                 // +14bit
  uint32_t loop_subframe_skip : 3;            // +17bit, XMASetLoopData
  uint32_t subframe_decode_count : 4;         // +20bit
  uint32_t decode_subframe : 3;      // +24bit, subframe of the frame at
                                     // input_buffer_read_offset to decode from
  uint32_t sample_rate : 2;          // +27bit enum of sample rates
  uint32_t is_stereo : 1;            // +29bit
  uint32_t unk_dword_1_c : 1;        // +30bit
  uint32_t output_buffer_valid : 1;  // +31bit, XMAIsOutputBufferValid

  // DWORD 2
  uint32_t input_buffer_read_offset : 26;  // XMAGetInputBufferReadOffset
  uint32_t error_status : 5;               // ErrorStatus
  uint32_t error_set : 1;                  // ErrorSet

  // DWORD 3
  uint32_t loop_start : 26;          // XMASetLoopData LoopStartOffset
                                     // frame offset in bits
  uint32_t parser_error_status : 5;  // ParserErrorStatus
  uint32_t parser_error_set : 1;     // ParserErrorSet

  // DWORD 4
  uint32_t loop_end : 26;        // XMASetLoopData LoopEndOffset
                                 // frame offset in bits
  uint32_t packet_metadata : 5;  // XMAGetPacketMetadata
  uint32_t current_buffer : 1;   // ?

  // DWORD 5
  uint32_t input_buffer_0_ptr;  // physical address
  // DWORD 6
  uint32_t input_buffer_1_ptr;  // physical address
  // DWORD 7
  uint32_t output_buffer_ptr;  // physical address
  // DWORD 8
  uint32_t work_buffer_ptr;  // PtrOverlapAdd(?)

  // DWORD 9
  // +0bit, XMAGetOutputBufferReadOffset AKA WriteBufferOffsetRead
  uint32_t output_buffer_read_offset : 5;
  uint32_t : 25;
  uint32_t stop_when_done : 1;       // +30bit
  uint32_t interrupt_when_done : 1;  // +31bit

  // DWORD 10-15
  uint32_t unk_dwords_10_15[6];  // reserved?

  explicit XMA_CONTEXT_DATA(const void* ptr) {
    uint32_t words[kXmaContextDwordCount];
    AtomicLoadXmaContextDwords(ptr, words);
    std::memcpy(this, words, sizeof(words));
  }

  void Store(void* ptr) const {
    uint32_t words[kXmaContextDwordCount];
    std::memcpy(words, this, sizeof(words));
    AtomicStoreXmaContextDwords(ptr, words);
  }

  bool IsInputBufferValid(uint8_t buffer_index) const {
    return buffer_index == 0 ? input_buffer_0_valid : input_buffer_1_valid;
  }

  bool IsCurrentInputBufferValid() const {
    return IsInputBufferValid(current_buffer);
  }

  bool IsAnyInputBufferValid() const {
    return input_buffer_0_valid || input_buffer_1_valid;
  }

  const uint32_t GetInputBufferAddress(uint8_t buffer_index) const {
    return buffer_index == 0 ? input_buffer_0_ptr : input_buffer_1_ptr;
  }

  const uint32_t GetCurrentInputBufferAddress() const {
    return GetInputBufferAddress(current_buffer);
  }

  const uint32_t GetInputBufferPacketCount(uint8_t buffer_index) const {
    return buffer_index == 0 ? input_buffer_0_packet_count
                             : input_buffer_1_packet_count;
  }
  const uint32_t GetCurrentInputBufferPacketCount() const {
    return GetInputBufferPacketCount(current_buffer);
  }
  const bool IsStreamingContext() const {
    return (input_buffer_0_packet_count | input_buffer_1_packet_count) == 1;
  }
  const bool IsConsumeOnlyContext() const {
    return (input_buffer_0_packet_count | input_buffer_1_packet_count) == 0;
  }
};
static_assert_size(XMA_CONTEXT_DATA, 64);

#pragma pack(push, 1)
// XMA2WAVEFORMATEX
struct Xma2ExtraData {
  uint8_t raw[34];
};
static_assert_size(Xma2ExtraData, 34);
#pragma pack(pop)

class XmaContext {
 public:
  static constexpr uint32_t kBytesPerPacket = 2048;
  static constexpr uint32_t kBytesPerPacketHeader = 4;
  static constexpr uint32_t kBytesPerPacketData =
      kBytesPerPacket - kBytesPerPacketHeader;

  static constexpr uint32_t kBitsPerPacket = kBytesPerPacket * 8;
  static constexpr uint32_t kBitsPerHeader = 32;
  static constexpr uint32_t kBitsPerFrameHeader = 15;

  static constexpr uint32_t kBytesPerSample = 2;
  static constexpr uint32_t kSamplesPerFrame = 512;
  static constexpr uint32_t kSamplesPerSubframe = 128;
  static constexpr uint32_t kBytesPerFrameChannel =
      kSamplesPerFrame * kBytesPerSample;
  static constexpr uint32_t kBytesPerSubframeChannel =
      kSamplesPerSubframe * kBytesPerSample;

  static constexpr uint32_t kOutputBytesPerBlock = 256;
  static constexpr uint32_t kOutputMaxSizeBytes = 31 * kOutputBytesPerBlock;

  static constexpr uint32_t kLastFrameMarker = 0x7FFF;

  explicit XmaContext();
  virtual ~XmaContext();

  virtual int Setup(uint32_t id, Memory* memory, uint32_t guest_ptr) {
    return 0;
  };
  virtual bool Work() { return false; };

  virtual void Enable() {};
  virtual bool Block(bool poll) {
    std::unique_lock<xe_mutex> lock(lock_, std::try_to_lock);
    if (!lock.owns_lock()) {
      if (poll) {
        return false;
      }
      auto coop_lock = LockCooperative();
      (void)coop_lock;
    }
    return true;
  }
  virtual void Clear() {};
  virtual void Disable() {};
  virtual void Release() {};

  // Non-blocking check used after Context*Lock / BlockWhileContextInUse:
  // resolves any pending kicks only when no Work() is in flight and the
  // context is disabled, without blocking a cooperative fiber or wait==0.
  bool TryCancelPendingKicksIfDisabled() {
    std::unique_lock<xe_mutex> lock(lock_, std::try_to_lock);
    if (!lock.owns_lock()) {
      return false;
    }
    if (!is_enabled()) {
      CancelPendingKicks();
    }
    return true;
  }

  XmaKickHandshake::ScopedFiberWaiter EnterFiberWait() {
    return XmaKickHandshake::ScopedFiberWaiter(&kick_handshake_);
  }

  Memory* memory() const { return memory_; }

  uint32_t id() { return id_; }
  uint32_t guest_ptr() { return guest_ptr_; }
  bool is_allocated() { return is_allocated_.load(std::memory_order_acquire); }
  bool is_enabled() { return is_enabled_.load(std::memory_order_acquire); }

  void set_is_allocated(bool is_allocated) {
    is_allocated_.store(is_allocated, std::memory_order_release);
  }
  void set_is_enabled(bool is_enabled) {
    is_enabled_.store(is_enabled, std::memory_order_seq_cst);
    // Only set here: the worker clears the bit itself once it sees the context
    // disabled (re-checking, so an enable racing the clear is never lost).
    if (is_enabled && enabled_mask_word_) {
      enabled_mask_word_->fetch_or(enabled_mask_bit_, std::memory_order_seq_cst);
    }
  }
  // The XmaDecoder's mask of the contexts to visit - the enabled ones.
  void set_enabled_mask(std::atomic<uint64_t>* word, uint64_t bit) {
    enabled_mask_word_ = word;
    enabled_mask_bit_ = bit;
  }

  // Kick handshake. The event is only a doorbell: correctness lives in the
  // sequence numbers, so a lost or stale wake cannot release a waiter early
  // or strand one. A kick is resolved either by the worker servicing it or by
  // the guest cancelling it through Lock/Clear/Release.

  // Guest, before waking the worker. Bumping ahead of the arm with acq_rel
  // guarantees all prior XMA_CONTEXT_DATA writes happen-before Work()'s
  // ConsumeKick() acquire load on ARM64.
  uint64_t BeginKick() {
    const uint64_t seq = kick_handshake_.BeginKick();
    Enable();
    return seq;
  }

  // Worker, inside Work() where the arm is consumed. Must be after the arm is
  // cleared and under lock_, or the snapshot can miss a concurrent kick.
  void ConsumeKick() {
    set_is_enabled(false);
    kick_handshake_.ConsumeKick();
  }

  // Worker, after the decoded context data has been written back.
  void CompleteConsumedKick() {
    PublishDone(kick_handshake_.serviced_kick_seq());
  }

  // Guest, after Disable()+Block() proved no Work() is in flight. A kick the
  // guest itself disabled is resolved by cancellation; without this the
  // sequence wait would hang instead of merely drifting.
  void CancelPendingKicks() { PublishDone(kick_handshake_.kick_seq()); }

  // Guest, after BeginKick. On a cooperative fiber, yields to GuestScheduler
  // via XmaFiberHooks so the dispatch thread stays responsive; off a fiber,
  // waits on work_completion_event_ with a 2 ms backstop.
  void WaitForKick(uint64_t target) {
    kick_handshake_.WaitForKick(
        target,
        [this]() {
          if (!work_completion_event_) {
            return false;
          }
          xe::threading::Wait(work_completion_event_.get(), false,
                              std::chrono::milliseconds(2));
          return true;
        },
        [this, target]() {
          XELOGW("XmaContext {}: kick {} still unserviced after 100ms", id_,
                 target);
        });
  }

 protected:
  // Acquires lock_ cooperatively when called on a GuestScheduler fiber so
  // Clear()/Release()/Block() never stall co-resident fibers on the dispatch
  // thread.
  std::unique_lock<xe_mutex> LockCooperative() {
    std::unique_lock<xe_mutex> lock(lock_, std::try_to_lock);
    if (lock.owns_lock()) {
      return lock;
    }
    if (IsOnXmaCooperativeFiber()) {
      XmaKickHandshake::ScopedFiberWaiter waiter_guard(&kick_handshake_);
      uint32_t spins = 0;
      while (!lock.try_lock()) {
        YieldXmaCooperativeFiber(/*park=*/spins > 0);
        ++spins;
      }
      return lock;
    }
    lock.lock();
    return lock;
  }

  static void DumpRaw(AVFrame* frame, int id);
  // Convert sample format and swap bytes
  static void ConvertFrame(const uint8_t** samples, bool is_two_channel,
                           uint8_t* output_buffer);

  Memory* memory_ = nullptr;

  uint32_t id_ = 0;
  uint32_t guest_ptr_ = 0;
  xe_mutex lock_;
  std::atomic<bool> is_allocated_ = false;
  std::atomic<bool> is_enabled_ = false;
  std::atomic<uint64_t>* enabled_mask_word_ = nullptr;
  uint64_t enabled_mask_bit_ = 0;
  std::unique_ptr<xe::threading::Event> work_completion_event_;

  // Monotonic: a cancellation must never be regressed by a Work() that
  // finishes late carrying an older snapshot.
  void PublishDone(uint64_t seq) {
    kick_handshake_.PublishDone(seq, [this]() {
      if (work_completion_event_) {
        work_completion_event_->Set();
      }
    });
  }

  XmaKickHandshake kick_handshake_;

  // ffmpeg structures
  AVPacket* av_packet_ = nullptr;
  const AVCodec* av_codec_ = nullptr;
  AVCodecContext* av_context_ = nullptr;
  AVFrame* av_frame_ = nullptr;
};

}  // namespace apu
}  // namespace xe

#endif  // XENIA_APU_XMA_CONTEXT_H_
