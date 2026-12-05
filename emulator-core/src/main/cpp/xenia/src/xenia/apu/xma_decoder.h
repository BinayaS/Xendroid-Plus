/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_XMA_DECODER_H_
#define XENIA_APU_XMA_DECODER_H_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace xe {
namespace apu {

inline constexpr uint32_t kXmaContextCount = 320;
inline constexpr uint32_t kXmaMaxBitmapWords = (kXmaContextCount + 63) / 64;

// Bounds-checks bitmap_word_count read during XmaDecoder::Restore() before any
// multiplication or read, preventing uint32_t overflow (e.g. 0x04000000 * 64
// == 0) and heap buffer overflow from malformed XSAV payloads (P1-3b).
inline constexpr bool ValidateXmaRestoreBitmapWordCount(
    uint32_t bitmap_word_count, size_t stream_remaining_bytes) noexcept {
  if (bitmap_word_count > kXmaMaxBitmapWords) {
    return false;
  }
  const size_t required_bytes =
      static_cast<size_t>(bitmap_word_count) * sizeof(uint64_t);
  return required_bytes <= stream_remaining_bytes;
}

// Mutex + condition_variable coordinator for XmaDecoder::Pause() / Resume() /
// WorkerThreadMain() / Shutdown(). Eliminates both the early-startup race where
// Pause() ran before worker startup completed (leaving a stale fence token) and
// shutdown hangs (P1-3a).
class XmaPauseCoordinator {
 public:
  void OnWorkerSpawn(bool dedicated, std::atomic<bool>& paused_atomic) {
    std::lock_guard<std::mutex> lock(mutex_);
    shutdown_requested_ = false;
    pause_requested_ = false;
    worker_parked_ = false;
    worker_active_ = dedicated;
    paused_atomic.store(false, std::memory_order_release);
  }

  void OnWorkerExit() {
    std::lock_guard<std::mutex> lock(mutex_);
    worker_active_ = false;
    worker_parked_ = false;
    cv_.notify_all();
  }

  template <typename WakeFn>
  bool Pause(std::atomic<bool>& paused_atomic, WakeFn&& wake_worker) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (pause_requested_) {
      return false;
    }
    pause_requested_ = true;
    paused_atomic.store(true, std::memory_order_release);
    if (!worker_active_ || shutdown_requested_) {
      return true;
    }
    lock.unlock();
    wake_worker();
    lock.lock();
    cv_.wait(lock, [this]() {
      return !worker_active_ || worker_parked_ || !pause_requested_ ||
             shutdown_requested_;
    });
    return true;
  }

  bool Resume(std::atomic<bool>& paused_atomic) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pause_requested_) {
      return false;
    }
    pause_requested_ = false;
    paused_atomic.store(false, std::memory_order_release);
    cv_.notify_all();
    return true;
  }

  void BeginShutdown(std::atomic<bool>& paused_atomic) {
    std::lock_guard<std::mutex> lock(mutex_);
    shutdown_requested_ = true;
    pause_requested_ = false;
    paused_atomic.store(false, std::memory_order_release);
    cv_.notify_all();
  }

  void WorkerCheckpoint() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!pause_requested_ || shutdown_requested_) {
      return;
    }
    worker_parked_ = true;
    cv_.notify_all();
    cv_.wait(lock, [this]() {
      return !pause_requested_ || shutdown_requested_;
    });
    worker_parked_ = false;
    cv_.notify_all();
  }

  bool is_worker_parked() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return worker_parked_;
  }

  bool is_worker_active() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return worker_active_;
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool worker_active_ = false;
  bool worker_parked_ = false;
  bool pause_requested_ = false;
  bool shutdown_requested_ = false;
};

}  // namespace apu
}  // namespace xe

#ifndef XENIA_APU_XMA_DECODER_PURE_LOGIC_ONLY

#include <queue>

#include "xenia/apu/xma_context.h"
#include "xenia/apu/xma_register_file.h"
#include "xenia/base/bit_map.h"
#include "xenia/kernel/xthread.h"
#include "xenia/xbox.h"

namespace xe {
namespace apu {

struct XMA_CONTEXT_DATA;

class XmaDecoder {
 public:
  explicit XmaDecoder(cpu::Processor* processor);
  ~XmaDecoder();

  Memory* memory() const { return memory_; }
  cpu::Processor* processor() const { return processor_; }

  X_STATUS Setup(kernel::KernelState* kernel_state);
  void Shutdown();

  uint32_t context_array_ptr() const {
    return register_file_[XmaRegister::ContextArrayAddress];
  }

  uint32_t AllocateContext();
  void ReleaseContext(uint32_t guest_ptr);
  bool BlockOnContext(uint32_t guest_ptr, bool poll);
  bool TryCancelPendingKicksIfDisabled(uint32_t guest_ptr);
  XmaKickHandshake::ScopedFiberWaiter EnterFiberWaitOnContext(
      uint32_t guest_ptr);

  uint32_t ReadRegister(uint32_t addr);
  void WriteRegister(uint32_t addr, uint32_t value);

  bool is_paused() const { return paused_.load(std::memory_order_acquire); }
  bool HasAnyEnabledContext() const;
  void Pause();
  void Resume();
  bool Save(ByteStream* stream);
  bool Restore(ByteStream* stream);
  void RebindHostThreadHandle(kernel::KernelState* kernel_state);

  void SignalWork() {
    if (work_event_) {
      work_event_->Set();
    }
  }

 protected:
  int GetContextId(uint32_t guest_ptr);

 private:
  void WorkerThreadMain();

  static uint32_t MMIOReadRegisterThunk(void* ppc_context, XmaDecoder* as,
                                        uint32_t addr) {
    return as->ReadRegister(addr);
  }
  static void MMIOWriteRegisterThunk(void* ppc_context, XmaDecoder* as,
                                     uint32_t addr, uint32_t value) {
    as->WriteRegister(addr, value);
  }

 protected:
  Memory* memory_ = nullptr;
  cpu::Processor* processor_ = nullptr;

  std::atomic<bool> worker_running_ = {false};
  kernel::object_ref<kernel::XHostThread> worker_thread_;
  std::unique_ptr<xe::threading::Event> work_event_ = nullptr;

  std::atomic<bool> paused_ = false;
  XmaPauseCoordinator pause_coord_;

  XmaRegisterFile register_file_;
  std::atomic<uint32_t> next_context_index_{1};

  static const uint32_t kContextCount = kXmaContextCount;
  XmaContext* contexts_[kContextCount];
  BitMap context_bitmap_;
  // The enabled contexts, for the worker to visit
  // (xma_worker_enabled_contexts_only; see XmaContext::set_is_enabled).
  static constexpr uint32_t kEnabledContextMaskWords = kXmaMaxBitmapWords;
  std::atomic<uint64_t> enabled_context_mask_[kEnabledContextMaskWords] = {};

  uint32_t context_data_first_ptr_ = 0;
  uint32_t context_data_last_ptr_ = 0;
};

}  // namespace apu
}  // namespace xe

#endif  // !XENIA_APU_XMA_DECODER_PURE_LOGIC_ONLY

#endif  // XENIA_APU_XMA_DECODER_H_
