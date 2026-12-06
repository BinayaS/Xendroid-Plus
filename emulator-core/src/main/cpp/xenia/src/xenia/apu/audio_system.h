/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APU_AUDIO_SYSTEM_H_
#define XENIA_APU_AUDIO_SYSTEM_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace xe {
namespace apu {

// Atomic state machine coordinating AudioSystem::Pause()/Resume() with
// AudioSystem::WorkerThreadMain() when a guest audio callback stalls longer
// than the pause acknowledgement budget (e.g. Bullet Witch #153).
enum class AudioPauseState : uint8_t {
  kRunning = 0,
  kPausing = 1,
  kPaused = 2,
  kTimedOutPause = 3,
};

enum class AudioPauseTimeoutOutcome : uint8_t {
  // Transitioned kPausing -> kTimedOutPause. Worker did not signal
  // pause_fence_ and will not signal it if it reaches the checkpoint later.
  kTimedOut = 0,
  // Worker won kPausing -> kPaused right as WaitFor() expired and is
  // immediately calling pause_fence_.Signal(); Pause() must consume that
  // signal via pause_fence_.Wait() to keep the fence clean.
  kWorkerJustPaused = 1,
  // State already returned to kRunning concurrently before timeout settled.
  kResumedConcurrently = 2,
};

enum class AudioWorkerPauseAction : uint8_t {
  // Not paused (kRunning); keep pumping.
  kDoNotPause = 0,
  // Transitioned kPausing -> kPaused; worker MUST signal pause_fence_ and
  // park on resume_event_.
  kParkAndSignalFence = 1,
  // Transitioned kTimedOutPause -> kPaused (worker exited a slow/stuck
  // callback after Pause() already timed out); worker MUST NOT signal
  // pause_fence_ and MUST park on resume_event_.
  kParkOnly = 2,
};

enum class AudioResumeAction : uint8_t {
  // Already kRunning; Resume() is a no-op.
  kAlreadyRunning = 0,
  // Transitioned kPaused -> kRunning; worker is parked (or parking) on
  // resume_event_, so Resume() MUST signal resume_event_.
  kResumeAndWakeWorker = 1,
  // Transitioned kTimedOutPause (or kPausing) -> kRunning; worker never
  // parked on resume_event_, so Resume() MUST NOT signal resume_event_
  // (prevents leaving a stale auto-reset token for the next Pause()).
  kResumeWithoutWakeWorker = 2,
};

class AudioPauseStateMachine {
 public:
  static constexpr std::chrono::milliseconds kDefaultPauseTimeout{500};

  AudioPauseStateMachine() = default;

  AudioPauseState state() const {
    return state_.load(std::memory_order_acquire);
  }

  bool IsPaused() const { return state() != AudioPauseState::kRunning; }
  bool IsWorkerParked() const { return state() == AudioPauseState::kPaused; }
  // Serialization (Save/Restore) is only race-free when the worker loop is
  // either stopped (!worker_active) or strictly parked in kPaused.
  // kTimedOutPause means Pause() hit its 500 ms cap while a guest callback was
  // still running concurrently on the audio worker thread.
  bool CanSerializeSafely(bool worker_active) const {
    return !worker_active || state() == AudioPauseState::kPaused;
  }

  // Called by AudioSystem::Pause(). Transitions kRunning -> kPausing.
  // Returns false if already pausing/paused/timed-out.
  bool BeginPause() {
    AudioPauseState expected = AudioPauseState::kRunning;
    return state_.compare_exchange_strong(expected, AudioPauseState::kPausing,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire);
  }

  // Called by AudioSystem::Pause() when pause_fence_.WaitFor() times out (or
  // when no worker loop is active). Settles the race with a worker that may
  // have just transitioned kPausing -> kPaused.
  AudioPauseTimeoutOutcome OnPauseWaitTimeout() {
    AudioPauseState expected = AudioPauseState::kPausing;
    if (state_.compare_exchange_strong(expected,
                                       AudioPauseState::kTimedOutPause,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
      return AudioPauseTimeoutOutcome::kTimedOut;
    }
    if (expected == AudioPauseState::kPaused) {
      return AudioPauseTimeoutOutcome::kWorkerJustPaused;
    }
    return AudioPauseTimeoutOutcome::kResumedConcurrently;
  }

  // Called by AudioSystem::WorkerThreadMain() at its pause checkpoint.
  AudioWorkerPauseAction WorkerTryEnterPause() {
    AudioPauseState current = state_.load(std::memory_order_acquire);
    for (;;) {
      if (current == AudioPauseState::kPausing) {
        if (state_.compare_exchange_weak(current, AudioPauseState::kPaused,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
          return AudioWorkerPauseAction::kParkAndSignalFence;
        }
      } else if (current == AudioPauseState::kTimedOutPause) {
        if (state_.compare_exchange_weak(current, AudioPauseState::kPaused,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
          return AudioWorkerPauseAction::kParkOnly;
        }
      } else {
        return AudioWorkerPauseAction::kDoNotPause;
      }
    }
  }

  // Called by AudioSystem::Resume(). Transitions back to kRunning and reports
  // whether resume_event_ must be signaled.
  AudioResumeAction BeginResume() {
    AudioPauseState current = state_.load(std::memory_order_acquire);
    for (;;) {
      if (current == AudioPauseState::kRunning) {
        return AudioResumeAction::kAlreadyRunning;
      }
      if (current == AudioPauseState::kPaused) {
        if (state_.compare_exchange_weak(current, AudioPauseState::kRunning,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
          return AudioResumeAction::kResumeAndWakeWorker;
        }
      } else {
        if (state_.compare_exchange_weak(current, AudioPauseState::kRunning,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
          return AudioResumeAction::kResumeWithoutWakeWorker;
        }
      }
    }
  }

 private:
  std::atomic<AudioPauseState> state_{AudioPauseState::kRunning};
};

// Two-phase pause/resume ordering contract for Emulator::Pause()/Resume().
// XmaDecoder MUST remain active while GuestScheduler parks guest CPUs
// (PauseForCheckpoint), because a guest audio thread blocked in host
// XmaContext::WaitForKick() cannot reach a GuestScheduler safepoint until
// XmaDecoder services its kick (Forza Horizon 4D5309C9 hang fix).
enum class EmulatorPausePhase : uint8_t {
  kPauseClientWorker = 0,
  kPauseGraphics = 1,
  kParkGuestCpus = 2,
  kPauseXmaDecoder = 3,
  kHoldGuestTime = 4,
};

enum class EmulatorResumePhase : uint8_t {
  kReleaseGuestTime = 0,
  kResumeXmaDecoder = 1,
  kUnparkGuestCpus = 2,
  kResumeGraphics = 3,
  kResumeClientWorker = 4,
};

inline constexpr bool ValidateEmulatorPauseOrder(
    const EmulatorPausePhase* phases, size_t count) {
  if (!phases || count < 5) {
    return false;
  }
  size_t idx_client = count;
  size_t idx_gfx = count;
  size_t idx_park = count;
  size_t idx_xma = count;
  size_t idx_hold = count;
  for (size_t i = 0; i < count; ++i) {
    switch (phases[i]) {
      case EmulatorPausePhase::kPauseClientWorker:
        idx_client = i;
        break;
      case EmulatorPausePhase::kPauseGraphics:
        idx_gfx = i;
        break;
      case EmulatorPausePhase::kParkGuestCpus:
        idx_park = i;
        break;
      case EmulatorPausePhase::kPauseXmaDecoder:
        idx_xma = i;
        break;
      case EmulatorPausePhase::kHoldGuestTime:
        idx_hold = i;
        break;
    }
  }
  if (idx_client == count || idx_gfx == count || idx_park == count ||
      idx_xma == count || idx_hold == count) {
    return false;
  }
  return idx_client < idx_park && idx_park < idx_xma && idx_gfx < idx_hold &&
         idx_xma < idx_hold;
}

inline constexpr bool ValidateEmulatorResumeOrder(
    const EmulatorResumePhase* phases, size_t count) {
  if (!phases || count < 5) {
    return false;
  }
  size_t idx_unhold = count;
  size_t idx_xma = count;
  size_t idx_unpark = count;
  size_t idx_gfx = count;
  size_t idx_client = count;
  for (size_t i = 0; i < count; ++i) {
    switch (phases[i]) {
      case EmulatorResumePhase::kReleaseGuestTime:
        idx_unhold = i;
        break;
      case EmulatorResumePhase::kResumeXmaDecoder:
        idx_xma = i;
        break;
      case EmulatorResumePhase::kUnparkGuestCpus:
        idx_unpark = i;
        break;
      case EmulatorResumePhase::kResumeGraphics:
        idx_gfx = i;
        break;
      case EmulatorResumePhase::kResumeClientWorker:
        idx_client = i;
        break;
    }
  }
  if (idx_unhold == count || idx_xma == count || idx_unpark == count ||
      idx_gfx == count || idx_client == count) {
    return false;
  }
  return idx_unhold < idx_xma && idx_xma < idx_unpark &&
         idx_unpark < idx_client;
}

}  // namespace apu
}  // namespace xe

#if !defined(XENIA_APU_AUDIO_SYSTEM_PURE_PAUSE_STATE_ONLY)

#include <condition_variable>
#include <mutex>

#include "xenia/base/mutex.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/processor.h"
#include "xenia/kernel/xthread.h"
#include "xenia/memory.h"
#include "xenia/xbox.h"

namespace xe {
namespace apu {

constexpr fourcc_t kAudioSaveSignature = make_fourcc("XAUD");

class AudioDriver;
class XmaDecoder;

class AudioSystem {
 public:
  // TODO(gibbed): respect XAUDIO2_MAX_QUEUED_BUFFERS somehow (ie min(64,
  // XAUDIO2_MAX_QUEUED_BUFFERS))
  static constexpr size_t kMinimumQueuedFrames = 4;
  static constexpr size_t kMaximumQueuedFrames = 64;
  static constexpr uint32_t kAudioPumpInterval = 5333u;
  static constexpr uint32_t kAudioIntervalSlack = 400u;

  virtual ~AudioSystem();

  virtual std::string name() const = 0;

  Memory* memory() const { return memory_; }
  cpu::Processor* processor() const { return processor_; }
  XmaDecoder* xma_decoder() const { return xma_decoder_.get(); }

  virtual X_STATUS Setup(kernel::KernelState* kernel_state);
  virtual void Shutdown();
  // Stops the worker that runs the guest audio callbacks. Idempotent, and
  // Shutdown does it too.
  void StopWorker();

  X_STATUS RegisterClient(uint32_t callback, uint32_t callback_arg,
                          size_t* out_index);
  void UnregisterClient(size_t index);
  void SubmitFrame(size_t index, float* samples);

  // Get performance statistics for a client
  struct ClientPerformance {
    uint32_t frames_submitted;
    uint32_t frames_processed;
    uint32_t frames_dropped;
  };
  bool GetClientPerformance(size_t index, ClientPerformance* out_perf);

  // Creates an independent, non-registered driver instance.
  virtual AudioDriver* CreateDriver(xe::threading::Semaphore* semaphore,
                                    uint32_t frequency, uint32_t channels,
                                    bool need_format_conversion) = 0;

  bool Save(ByteStream* stream);
  bool Restore(ByteStream* stream);
  void RebindHostThreadHandle(kernel::KernelState* kernel_state);

  bool is_paused() const { return pause_state_.IsPaused(); }
  AudioPauseState pause_state() const { return pause_state_.state(); }
  bool WaitForWorkerParkedForCheckpoint(
      std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
  void Pause();
  void Resume();
  // Two-phase pause/resume for checkpointing: PauseClientWorker() parks the
  // audio client worker and drivers while keeping XmaDecoder active so guest
  // CPUs blocked in XmaContext::WaitForKick() can drain and park before
  // PauseXmaDecoder() stops the XMA worker.
  void PauseClientWorker();
  void PauseXmaDecoder();
  void ResumeXmaDecoder();
  void ResumeClientWorker();

 protected:
  explicit AudioSystem(cpu::Processor* processor);

  virtual void Initialize();

  void WorkerThreadMain();

  virtual X_STATUS CreateDriver(size_t index,
                                xe::threading::Semaphore* semaphore,
                                AudioDriver** out_driver) = 0;
  virtual void DestroyDriver(AudioDriver* driver) = 0;

  Memory* memory_ = nullptr;
  cpu::Processor* processor_ = nullptr;
  std::unique_ptr<XmaDecoder> xma_decoder_;
  uint32_t queued_frames_;

  std::atomic<bool> worker_running_ = {false};
  kernel::object_ref<kernel::XHostThread> worker_thread_;

  // Guards clients_. The global lock is never taken while holding it, so its
  // holders can't delay the pump.
  std::mutex clients_mutex_;
  static constexpr size_t kMaximumClientCount = 8;
  struct ClientSlot {
    AudioDriver* driver = nullptr;
    uint32_t callback = 0;
    uint32_t callback_arg = 0;
    uint32_t wrapped_callback_arg = 0;
    bool in_use = false;
    // Wall-clock deadline for this client's next pump.
    uint64_t next_pump_us = 0;
    std::atomic<uint32_t> frames_submitted{0};
    std::atomic<uint32_t> frames_processed{0};
    std::atomic<uint32_t> frames_dropped{0};
    // apu_aaudio_log_stats: blocks the guest submitted all zero, and those
    // after a block with sound - its own mix running dry, which no host queue
    // depth hides.
    std::atomic<uint32_t> frames_silent{0};
    std::atomic<uint32_t> silences_after_sound{0};
    bool last_frame_silent = true;
    // Held by worker during Execute; UnregisterClient waits on it.
    std::mutex callback_mutex;
  };
  ClientSlot clients_[kMaximumClientCount];

  int FindFreeClient();

  std::unique_ptr<xe::threading::Semaphore>
      client_semaphores_[kMaximumClientCount];
  // Wakes the worker to re-scan clients on register, shutdown, and pause.
  std::unique_ptr<xe::threading::Event> pending_work_event_;

  // Serializes Pause()/Resume() callers so driver/XMA pause & resume and
  // state transitions cannot interleave out of order.
  std::mutex pause_mutex_;
  // Coordinates Pause()/Resume() with WorkerThreadMain(), including bounded
  // 500 ms pause acknowledgement when a guest callback blocks.
  AudioPauseStateMachine pause_state_;
  threading::Fence pause_fence_;
  std::unique_ptr<threading::Event> resume_event_;
  // Notified whenever WorkerThreadMain() parks in kPaused or exits so
  // Save()/Restore() can safely wait out a kTimedOutPause drain without racing.
  std::mutex worker_park_mutex_;
  std::condition_variable worker_park_cv_;

 private:
  bool PauseClientWorkerLocked();
  void PauseXmaDecoderLocked();
  void ResumeXmaDecoderLocked();
  void ResumeClientWorkerLocked();
};

}  // namespace apu
}  // namespace xe

#endif  // !defined(XENIA_APU_AUDIO_SYSTEM_PURE_PAUSE_STATE_ONLY)

#endif  // XENIA_APU_AUDIO_SYSTEM_H_
