// SPDX-License-Identifier: BSD-3-Clause
// Unit + TSan concurrency tests for Wave 7 Onda 3E (#153 Bullet Witch):
// - xe::threading::Fence::WaitFor(std::chrono::milliseconds)
// - xe::apu::AudioPauseStateMachine & bounded AudioSystem::Pause()/Resume()
// - XObject::WaitMultiple non-fiber 30s deadlock tripwire contract

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define XENIA_BASE_THREADING_PURE_FENCE_ONLY 1
#define XENIA_APU_AUDIO_SYSTEM_PURE_PAUSE_STATE_ONLY 1

#include "xenia/apu/audio_system.h"
#include "xenia/base/threading.h"

namespace {

#define W7_3E_CHECK(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "W7_3E check failed (%s:%d): %s\n", __FILE__,  \
                   __LINE__, #cond);                                      \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;
using xe::apu::AudioPauseState;
using xe::apu::AudioPauseStateMachine;
using xe::apu::AudioPauseTimeoutOutcome;
using xe::apu::AudioResumeAction;
using xe::apu::AudioWorkerPauseAction;
using xe::threading::Fence;

std::string ReadFileText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_3E_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Simple auto-reset event for the multi-threaded AudioSystem pause/resume
// harness (mirrors xe::threading::Event::CreateAutoResetEvent).
class TestAutoResetEvent {
 public:
  void Set() {
    std::lock_guard<std::mutex> lk(mutex_);
    signaled_ = true;
    cv_.notify_one();
  }

  void Wait() {
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [this]() { return signaled_; });
    signaled_ = false;
  }

  bool WaitFor(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mutex_);
    if (!cv_.wait_for(lk, timeout, [this]() { return signaled_; })) {
      return false;
    }
    signaled_ = false;
    return true;
  }

  bool PeekSignaled() {
    std::lock_guard<std::mutex> lk(mutex_);
    return signaled_;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool signaled_ = false;
};

// ============================================================================
// 1. xe::threading::Fence::WaitFor Tests
// ============================================================================

void TestFenceWaitForSuccessAndImmediate() {
  Fence fence;

  // Unsignaled: zero and negative timeouts return false immediately.
  W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(0)));
  W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(-10)));
  W7_3E_CHECK(!fence.TryWait());

  // Pre-signaled: WaitFor(0ms) consumes the signal and returns true.
  fence.Signal();
  W7_3E_CHECK(fence.WaitFor(std::chrono::milliseconds(0)));
  W7_3E_CHECK(!fence.TryWait());

  // Delayed signal from another thread wakes WaitFor() cleanly.
  std::atomic<bool> signaled{false};
  std::thread signaler([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    signaled.store(true, std::memory_order_release);
    fence.Signal();
  });
  const bool ok = fence.WaitFor(std::chrono::milliseconds(500));
  signaler.join();
  W7_3E_CHECK(ok);
  W7_3E_CHECK(signaled.load(std::memory_order_acquire));
  W7_3E_CHECK(!fence.TryWait());

  // milliseconds::max() does not overflow steady_clock::now() + timeout.
  std::thread max_signaler([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    fence.Signal();
  });
  W7_3E_CHECK(fence.WaitFor(std::chrono::milliseconds::max()));
  max_signaler.join();
  W7_3E_CHECK(!fence.TryWait());
}

void TestFenceWaitForTimeoutAndLateSignal() {
  Fence fence;

  // Timeout restores waiter count to 0 cleanly.
  const auto t0 = std::chrono::steady_clock::now();
  const bool timed_out_result = fence.WaitFor(std::chrono::milliseconds(20));
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
  W7_3E_CHECK(!timed_out_result);
  W7_3E_CHECK(elapsed_ms >= 10);

  // Late Signal() after timeout sets the signal cleanly (not corrupted by a
  // leaked waiter count).
  fence.Signal();
  W7_3E_CHECK(fence.TryWait());
  W7_3E_CHECK(!fence.TryWait());

  // Second timeout followed by late Signal() consumed by WaitFor().
  W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(10)));
  fence.Signal();
  W7_3E_CHECK(fence.WaitFor(std::chrono::milliseconds(200)));
  W7_3E_CHECK(!fence.TryWait());

  // Third timeout followed by Wait() from another thread + Signal().
  W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(10)));
  std::atomic<bool> waiter_done{false};
  std::thread waiter([&]() {
    fence.Wait();
    waiter_done.store(true, std::memory_order_release);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  W7_3E_CHECK(!waiter_done.load(std::memory_order_acquire));
  fence.Signal();
  waiter.join();
  W7_3E_CHECK(waiter_done.load(std::memory_order_acquire));
  W7_3E_CHECK(!fence.TryWait());
}

void TestFenceConcurrentWaitAndWaitFor() {
  // Case A: One Wait() + one WaitFor() that times out before Signal().
  {
    Fence fence;
    std::atomic<bool> waiter_a_done{false};
    std::thread waiter_a([&]() {
      fence.Wait();
      waiter_a_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    // Waiter B enters and times out while A is still parked.
    W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(15)));
    W7_3E_CHECK(!waiter_a_done.load(std::memory_order_acquire));

    // Signaling now must wake A cleanly and reset the fence to 0.
    fence.Signal();
    waiter_a.join();
    W7_3E_CHECK(waiter_a_done.load(std::memory_order_acquire));
    W7_3E_CHECK(!fence.TryWait());
  }

  // Case B: One Wait() + one WaitFor() that both receive the same Signal().
  {
    Fence fence;
    std::atomic<bool> waiter_a_done{false};
    std::atomic<bool> waiter_b_result{false};
    std::thread waiter_a([&]() {
      fence.Wait();
      waiter_a_done.store(true, std::memory_order_release);
    });
    std::thread waiter_b([&]() {
      waiter_b_result.store(fence.WaitFor(std::chrono::milliseconds(500)),
                            std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    fence.Signal();
    waiter_a.join();
    waiter_b.join();
    W7_3E_CHECK(waiter_a_done.load(std::memory_order_acquire));
    W7_3E_CHECK(waiter_b_result.load(std::memory_order_acquire));
    W7_3E_CHECK(!fence.TryWait());
  }
}

void TestFenceMultiCycleStress() {
  Fence fence;
  for (int i = 0; i < 60; ++i) {
    const int mode = i % 4;
    if (mode == 0) {
      // Pre-signaled.
      fence.Signal();
      W7_3E_CHECK(fence.WaitFor(std::chrono::milliseconds(50)));
      W7_3E_CHECK(!fence.TryWait());
    } else if (mode == 1) {
      // Cross-thread signal during WaitFor.
      std::thread t([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        fence.Signal();
      });
      W7_3E_CHECK(fence.WaitFor(std::chrono::milliseconds(500)));
      t.join();
      W7_3E_CHECK(!fence.TryWait());
    } else if (mode == 2) {
      // Clean timeout with no signal.
      W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(2)));
      W7_3E_CHECK(!fence.TryWait());
    } else {
      // Timeout followed by late cross-thread signal, then drain.
      std::atomic<bool> start_late{false};
      std::thread t([&]() {
        while (!start_late.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        fence.Signal();
      });
      W7_3E_CHECK(!fence.WaitFor(std::chrono::milliseconds(2)));
      start_late.store(true, std::memory_order_release);
      t.join();
      W7_3E_CHECK(fence.WaitFor(std::chrono::milliseconds(200)));
      W7_3E_CHECK(!fence.TryWait());
    }
  }
}

// ============================================================================
// 2. AudioPauseStateMachine Pure Transition Tests
// ============================================================================

void TestAudioPauseStateMachinePureTransitions() {
  static_assert(AudioPauseStateMachine::kDefaultPauseTimeout.count() == 500);

  // A. Normal pause -> worker ack -> resume.
  {
    AudioPauseStateMachine sm;
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
    W7_3E_CHECK(!sm.IsPaused());
    W7_3E_CHECK(sm.BeginResume() == AudioResumeAction::kAlreadyRunning);
    W7_3E_CHECK(sm.WorkerTryEnterPause() == AudioWorkerPauseAction::kDoNotPause);

    W7_3E_CHECK(sm.BeginPause());
    W7_3E_CHECK(sm.state() == AudioPauseState::kPausing);
    W7_3E_CHECK(sm.IsPaused());
    W7_3E_CHECK(!sm.BeginPause());  // Idempotent while pausing.

    W7_3E_CHECK(sm.WorkerTryEnterPause() ==
                AudioWorkerPauseAction::kParkAndSignalFence);
    W7_3E_CHECK(sm.state() == AudioPauseState::kPaused);
    W7_3E_CHECK(sm.IsPaused());
    W7_3E_CHECK(!sm.BeginPause());  // Idempotent while paused.

    W7_3E_CHECK(sm.BeginResume() == AudioResumeAction::kResumeAndWakeWorker);
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
    W7_3E_CHECK(!sm.IsPaused());
    W7_3E_CHECK(sm.BeginResume() == AudioResumeAction::kAlreadyRunning);
  }

  // B. Timeout + fast Resume while worker is STILL stuck in callback.
  {
    AudioPauseStateMachine sm;
    W7_3E_CHECK(sm.BeginPause());
    W7_3E_CHECK(sm.OnPauseWaitTimeout() == AudioPauseTimeoutOutcome::kTimedOut);
    W7_3E_CHECK(sm.state() == AudioPauseState::kTimedOutPause);
    W7_3E_CHECK(sm.IsPaused());
    W7_3E_CHECK(!sm.BeginPause());  // Idempotent while timed-out paused.

    // Resume arrives before worker exits callback: MUST NOT signal resume_event.
    W7_3E_CHECK(sm.BeginResume() ==
                AudioResumeAction::kResumeWithoutWakeWorker);
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
    W7_3E_CHECK(!sm.IsPaused());

    // Worker finally exits callback after Resume: MUST NOT park.
    W7_3E_CHECK(sm.WorkerTryEnterPause() == AudioWorkerPauseAction::kDoNotPause);
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
  }

  // C. Timeout + late worker arrives BEFORE Resume.
  {
    AudioPauseStateMachine sm;
    W7_3E_CHECK(sm.BeginPause());
    W7_3E_CHECK(sm.OnPauseWaitTimeout() == AudioPauseTimeoutOutcome::kTimedOut);
    W7_3E_CHECK(sm.state() == AudioPauseState::kTimedOutPause);

    // Worker exits callback while still paused: parks WITHOUT signaling fence.
    W7_3E_CHECK(sm.WorkerTryEnterPause() == AudioWorkerPauseAction::kParkOnly);
    W7_3E_CHECK(sm.state() == AudioPauseState::kPaused);
    W7_3E_CHECK(sm.IsPaused());

    // Resume arrives after worker parked: MUST wake worker.
    W7_3E_CHECK(sm.BeginResume() == AudioResumeAction::kResumeAndWakeWorker);
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
  }

  // D. Timeout boundary race: worker wins kPausing -> kPaused just before
  // OnPauseWaitTimeout() runs.
  {
    AudioPauseStateMachine sm;
    W7_3E_CHECK(sm.BeginPause());
    W7_3E_CHECK(sm.WorkerTryEnterPause() ==
                AudioWorkerPauseAction::kParkAndSignalFence);
    W7_3E_CHECK(sm.OnPauseWaitTimeout() ==
                AudioPauseTimeoutOutcome::kWorkerJustPaused);
    W7_3E_CHECK(sm.state() == AudioPauseState::kPaused);
    W7_3E_CHECK(sm.BeginResume() == AudioResumeAction::kResumeAndWakeWorker);
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
  }

  // E. Defensive concurrent Resume during kPausing.
  {
    AudioPauseStateMachine sm;
    W7_3E_CHECK(sm.BeginPause());
    W7_3E_CHECK(sm.BeginResume() ==
                AudioResumeAction::kResumeWithoutWakeWorker);
    W7_3E_CHECK(sm.OnPauseWaitTimeout() ==
                AudioPauseTimeoutOutcome::kResumedConcurrently);
    W7_3E_CHECK(sm.state() == AudioPauseState::kRunning);
  }
}

// ============================================================================
// 3. Multi-Threaded AudioSystem Pause/Resume/Worker Harness (TSan-verified)
// ============================================================================

class FakeAudioSystemHarness {
 public:
  explicit FakeAudioSystemHarness(std::chrono::milliseconds pause_timeout)
      : pause_timeout_(pause_timeout) {}

  ~FakeAudioSystemHarness() { Stop(); }

  void Start() {
    worker_running_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() { WorkerLoop(); });
  }

  void Stop() {
    if (!worker_.joinable()) {
      return;
    }
    UnblockCallback();
    worker_running_.store(false, std::memory_order_release);
    pending_work_event_.Set();
    if (pause_state_.IsPaused()) {
      Resume();
    }
    worker_.join();
  }

  // Mirrors AudioSystem::Pause() verbatim using the production Fence +
  // AudioPauseStateMachine.
  bool Pause() {
    std::lock_guard<std::mutex> pause_lock(pause_mutex_);
    if (!pause_state_.BeginPause()) {
      return false;
    }
    const bool worker_active = worker_running_.load(std::memory_order_acquire);
    bool acked = false;
    if (worker_active) {
      pending_work_event_.Set();
      acked = pause_fence_.WaitFor(pause_timeout_);
    }
    bool timed_out = false;
    if (!acked) {
      const auto outcome = pause_state_.OnPauseWaitTimeout();
      if (outcome == AudioPauseTimeoutOutcome::kWorkerJustPaused) {
        pause_fence_.Wait();
      } else if (outcome == AudioPauseTimeoutOutcome::kTimedOut) {
        timed_out = true;
        timeout_warnings_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    driver_pause_calls_.fetch_add(1, std::memory_order_acq_rel);
    xma_pause_calls_.fetch_add(1, std::memory_order_acq_rel);
    return !timed_out;
  }

  // Mirrors AudioSystem::Resume() verbatim.
  void Resume() {
    std::lock_guard<std::mutex> pause_lock(pause_mutex_);
    const auto action = pause_state_.BeginResume();
    if (action == AudioResumeAction::kAlreadyRunning) {
      return;
    }
    driver_resume_calls_.fetch_add(1, std::memory_order_acq_rel);
    if (action == AudioResumeAction::kResumeAndWakeWorker) {
      resume_event_.Set();
    }
    xma_resume_calls_.fetch_add(1, std::memory_order_acq_rel);
  }

  void ArmBlockingCallback() {
    std::lock_guard<std::mutex> lk(cb_mutex_);
    block_next_callback_ = true;
    in_blocked_callback_ = false;
    callback_delay_ms_ = 0;
  }

  void SetCallbackDelayMs(int delay_ms) {
    std::lock_guard<std::mutex> lk(cb_mutex_);
    block_next_callback_ = false;
    callback_delay_ms_ = delay_ms;
  }

  void WaitUntilInsideBlockedCallback() {
    std::unique_lock<std::mutex> lk(cb_mutex_);
    cb_entered_cv_.wait(lk, [this]() { return in_blocked_callback_; });
  }

  void UnblockCallback() {
    {
      std::lock_guard<std::mutex> lk(cb_mutex_);
      block_next_callback_ = false;
    }
    cb_release_cv_.notify_all();
  }

  void WaitUntilWorkerState(AudioPauseState target) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pause_state_.state() != target) {
      W7_3E_CHECK(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  void WaitForPumpsAtLeast(uint64_t target) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pumps_.load(std::memory_order_acquire) < target) {
      W7_3E_CHECK(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  AudioPauseState state() const { return pause_state_.state(); }
  uint64_t pumps() const { return pumps_.load(std::memory_order_acquire); }
  int driver_pause_calls() const {
    return driver_pause_calls_.load(std::memory_order_acquire);
  }
  int driver_resume_calls() const {
    return driver_resume_calls_.load(std::memory_order_acquire);
  }
  int xma_pause_calls() const {
    return xma_pause_calls_.load(std::memory_order_acquire);
  }
  int xma_resume_calls() const {
    return xma_resume_calls_.load(std::memory_order_acquire);
  }
  int timeout_warnings() const {
    return timeout_warnings_.load(std::memory_order_acquire);
  }
  bool IsResumeEventSignaled() { return resume_event_.PeekSignaled(); }
  bool HasStalePauseFenceSignal() { return pause_fence_.TryWait(); }

 private:
  void WorkerLoop() {
    while (worker_running_.load(std::memory_order_acquire)) {
      const auto pause_action = pause_state_.WorkerTryEnterPause();
      if (pause_action != AudioWorkerPauseAction::kDoNotPause) {
        if (pause_action == AudioWorkerPauseAction::kParkAndSignalFence) {
          pause_fence_.Signal();
        }
        resume_event_.Wait();
        continue;
      }

      // Pace briefly like AudioSystem::WorkerThreadMain().
      if (pending_work_event_.WaitFor(std::chrono::milliseconds(1))) {
        continue;
      }

      if (pause_state_.IsPaused() ||
          !worker_running_.load(std::memory_order_acquire)) {
        continue;
      }

      // Simulated guest audio callback (processor_->Execute).
      int delay_ms = 0;
      {
        std::unique_lock<std::mutex> lk(cb_mutex_);
        if (block_next_callback_) {
          in_blocked_callback_ = true;
          cb_entered_cv_.notify_all();
          cb_release_cv_.wait(lk, [this]() { return !block_next_callback_; });
          in_blocked_callback_ = false;
        }
        delay_ms = callback_delay_ms_;
      }
      if (delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      }
      pumps_.fetch_add(1, std::memory_order_release);
    }
  }

  const std::chrono::milliseconds pause_timeout_;
  std::mutex pause_mutex_;
  AudioPauseStateMachine pause_state_;
  Fence pause_fence_;
  TestAutoResetEvent pending_work_event_;
  TestAutoResetEvent resume_event_;
  std::atomic<bool> worker_running_{false};
  std::thread worker_;

  std::mutex cb_mutex_;
  std::condition_variable cb_entered_cv_;
  std::condition_variable cb_release_cv_;
  bool block_next_callback_ = false;
  bool in_blocked_callback_ = false;
  int callback_delay_ms_ = 0;

  std::atomic<uint64_t> pumps_{0};
  std::atomic<int> driver_pause_calls_{0};
  std::atomic<int> driver_resume_calls_{0};
  std::atomic<int> xma_pause_calls_{0};
  std::atomic<int> xma_resume_calls_{0};
  std::atomic<int> timeout_warnings_{0};
};

void TestAudioPauseHarnessScenarios() {
  // 1. Normal pause/resume cycle.
  {
    FakeAudioSystemHarness h(std::chrono::milliseconds(200));
    h.Start();
    h.WaitForPumpsAtLeast(3);

    W7_3E_CHECK(h.Pause());
    W7_3E_CHECK(h.state() == AudioPauseState::kPaused);
    W7_3E_CHECK(h.driver_pause_calls() == 1);
    W7_3E_CHECK(h.xma_pause_calls() == 1);
    W7_3E_CHECK(h.timeout_warnings() == 0);

    const uint64_t pumps_paused = h.pumps();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    W7_3E_CHECK(h.pumps() == pumps_paused);  // Truly parked while paused.

    h.Resume();
    W7_3E_CHECK(h.state() == AudioPauseState::kRunning);
    W7_3E_CHECK(h.driver_resume_calls() == 1);
    W7_3E_CHECK(h.xma_resume_calls() == 1);
    h.WaitForPumpsAtLeast(pumps_paused + 3);
    h.Stop();
  }

  // 2. Bullet Witch #153: stuck callback -> Pause times out -> drivers & XMA
  // still pause -> fast Resume while STILL stuck -> callback later unblocks ->
  // next Pause still parks cleanly (no stale resume_event_ token!).
  {
    FakeAudioSystemHarness h(std::chrono::milliseconds(30));
    h.Start();
    h.WaitForPumpsAtLeast(2);

    h.ArmBlockingCallback();
    h.WaitUntilInsideBlockedCallback();

    // Pause MUST return in ~30ms (not deadlock), transition to kTimedOutPause,
    // and still pause drivers & XMA decoder!
    const auto t0 = std::chrono::steady_clock::now();
    W7_3E_CHECK(!h.Pause());
    const auto pause_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
    W7_3E_CHECK(pause_ms < 500);
    W7_3E_CHECK(h.state() == AudioPauseState::kTimedOutPause);
    W7_3E_CHECK(h.driver_pause_calls() == 1);
    W7_3E_CHECK(h.xma_pause_calls() == 1);
    W7_3E_CHECK(h.timeout_warnings() == 1);

    // Resume BEFORE callback unblocks: MUST NOT leave stale resume_event_ set.
    h.Resume();
    W7_3E_CHECK(h.state() == AudioPauseState::kRunning);
    W7_3E_CHECK(h.driver_resume_calls() == 1);
    W7_3E_CHECK(h.xma_resume_calls() == 1);
    W7_3E_CHECK(!h.IsResumeEventSignaled());

    // Now unblock callback: worker resumes pumping cleanly.
    const uint64_t pumps_before = h.pumps();
    h.UnblockCallback();
    h.WaitForPumpsAtLeast(pumps_before + 3);

    // Cycle 2 normal Pause: proves zero stale resume_event_ or pause_fence_!
    W7_3E_CHECK(h.Pause());
    W7_3E_CHECK(h.state() == AudioPauseState::kPaused);
    const uint64_t pumps_paused = h.pumps();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    W7_3E_CHECK(h.pumps() == pumps_paused);
    h.Resume();
    h.WaitForPumpsAtLeast(pumps_paused + 3);
    h.Stop();
  }

  // 3. Timeout + late worker unblocks DURING pause (before Resume):
  // worker MUST park cleanly without signaling pause_fence_, and Resume MUST
  // wake it without hanging.
  {
    FakeAudioSystemHarness h(std::chrono::milliseconds(30));
    h.Start();
    h.WaitForPumpsAtLeast(2);

    h.ArmBlockingCallback();
    h.WaitUntilInsideBlockedCallback();

    W7_3E_CHECK(!h.Pause());
    W7_3E_CHECK(h.state() == AudioPauseState::kTimedOutPause);
    W7_3E_CHECK(h.driver_pause_calls() == 1);
    W7_3E_CHECK(h.xma_pause_calls() == 1);

    // Unblock callback while STILL paused: worker must transition
    // kTimedOutPause -> kPaused and park on resume_event_ WITHOUT running any
    // second callback and WITHOUT leaving a stale signal on pause_fence_.
    h.UnblockCallback();
    h.WaitUntilWorkerState(AudioPauseState::kPaused);
    W7_3E_CHECK(!h.HasStalePauseFenceSignal());

    const uint64_t pumps_parked = h.pumps();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    W7_3E_CHECK(h.pumps() == pumps_parked);

    // Resume wakes the parked worker.
    h.Resume();
    W7_3E_CHECK(h.state() == AudioPauseState::kRunning);
    h.WaitForPumpsAtLeast(pumps_parked + 3);
    h.Stop();
  }

  // 4. Multi-cycle stress including boundary race (callback delay == timeout).
  {
    FakeAudioSystemHarness h(std::chrono::milliseconds(10));
    h.Start();
    h.WaitForPumpsAtLeast(2);

    for (int cycle = 0; cycle < 30; ++cycle) {
      const int kind = cycle % 3;
      if (kind == 0) {
        // Fast callback.
        h.SetCallbackDelayMs(0);
        W7_3E_CHECK(h.Pause());
        W7_3E_CHECK(h.state() == AudioPauseState::kPaused);
        h.Resume();
      } else if (kind == 1) {
        // Boundary race: callback duration roughly equals pause timeout.
        h.SetCallbackDelayMs(10);
        h.Pause();
        const auto s = h.state();
        W7_3E_CHECK(s == AudioPauseState::kPaused ||
                    s == AudioPauseState::kTimedOutPause);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        h.Resume();
      } else {
        // Stuck callback: alternate fast resume vs late-unblock-before-resume.
        h.ArmBlockingCallback();
        h.WaitUntilInsideBlockedCallback();
        W7_3E_CHECK(!h.Pause());
        W7_3E_CHECK(h.state() == AudioPauseState::kTimedOutPause);
        if ((cycle / 3) % 2 == 0) {
          h.Resume();
          h.UnblockCallback();
        } else {
          h.UnblockCallback();
          h.WaitUntilWorkerState(AudioPauseState::kPaused);
          h.Resume();
        }
      }
      W7_3E_CHECK(h.state() == AudioPauseState::kRunning);
    }

    W7_3E_CHECK(h.driver_pause_calls() == h.driver_resume_calls());
    W7_3E_CHECK(h.xma_pause_calls() == h.xma_resume_calls());
    W7_3E_CHECK(!h.HasStalePauseFenceSignal());
    h.Stop();
  }

  // 5. StopWorker during kPaused and during kTimedOutPause exits cleanly
  // without deadlocking.
  {
    FakeAudioSystemHarness h(std::chrono::milliseconds(50));
    h.Start();
    h.WaitForPumpsAtLeast(2);
    W7_3E_CHECK(h.Pause());
    W7_3E_CHECK(h.state() == AudioPauseState::kPaused);
    h.Stop();
    W7_3E_CHECK(h.state() == AudioPauseState::kRunning);
  }
  {
    FakeAudioSystemHarness h(std::chrono::milliseconds(20));
    h.Start();
    h.WaitForPumpsAtLeast(2);
    h.ArmBlockingCallback();
    h.WaitUntilInsideBlockedCallback();
    W7_3E_CHECK(!h.Pause());
    W7_3E_CHECK(h.state() == AudioPauseState::kTimedOutPause);
    h.Stop();
    W7_3E_CHECK(h.state() == AudioPauseState::kRunning);
  }
}

// ============================================================================
// 4. Source-Contract Verification (threading.h, audio_system.{h,cc}, xobject.cc)
// ============================================================================

fs::path ResolveXeniaRoot(int argc, char** argv) {
  std::vector<fs::path> candidates;
  if (argc > 1 && argv[1] && argv[1][0] != '\0') {
    fs::path arg(argv[1]);
    candidates.push_back(arg / "emulator-core/src/main/cpp/xenia/src/xenia");
    candidates.push_back(arg / "xenia/src/xenia");
    candidates.push_back(arg);
  }
  fs::path cur = fs::current_path();
  for (int i = 0; i < 6; ++i) {
    candidates.push_back(cur / "emulator-core/src/main/cpp/xenia/src/xenia");
    candidates.push_back(cur / "xenia/src/xenia");
    if (!cur.has_parent_path() || cur.parent_path() == cur) {
      break;
    }
    cur = cur.parent_path();
  }
  for (const auto& p : candidates) {
    if (fs::exists(p / "kernel/xobject.cc") &&
        fs::exists(p / "apu/audio_system.cc") &&
        fs::exists(p / "base/threading.h")) {
      return p;
    }
  }
  W7_3E_CHECK(false && "Could not locate xenia/src/xenia directory");
  return {};
}

void TestSourceContracts(const fs::path& xenia_root) {
  const std::string threading_h = ReadFileText(xenia_root / "base/threading.h");
  W7_3E_CHECK(threading_h.find("bool WaitFor(std::chrono::milliseconds timeout)") !=
              std::string::npos);
  W7_3E_CHECK(threading_h.find("cond_.wait_until(") != std::string::npos);

  const std::string audio_h = ReadFileText(xenia_root / "apu/audio_system.h");
  W7_3E_CHECK(audio_h.find("enum class AudioPauseState") != std::string::npos);
  W7_3E_CHECK(audio_h.find("kRunning") != std::string::npos);
  W7_3E_CHECK(audio_h.find("kPausing") != std::string::npos);
  W7_3E_CHECK(audio_h.find("kPaused") != std::string::npos);
  W7_3E_CHECK(audio_h.find("kTimedOutPause") != std::string::npos);
  W7_3E_CHECK(audio_h.find("kDefaultPauseTimeout{500}") != std::string::npos);
  W7_3E_CHECK(audio_h.find("AudioPauseStateMachine pause_state_;") !=
              std::string::npos);

  const std::string audio_cc = ReadFileText(xenia_root / "apu/audio_system.cc");
  const size_t pause_pos = audio_cc.find("void AudioSystem::Pause()");
  const size_t resume_pos = audio_cc.find("void AudioSystem::Resume()");
  W7_3E_CHECK(pause_pos != std::string::npos);
  W7_3E_CHECK(resume_pos != std::string::npos && resume_pos > pause_pos);
  const std::string pause_body =
      audio_cc.substr(pause_pos, resume_pos - pause_pos);
  const std::string resume_body = audio_cc.substr(resume_pos);

  // Pause() uses WaitFor(kPauseTimeout), logs XELOGW on timeout, and still
  // pauses drivers and xma_decoder_.
  W7_3E_CHECK(pause_body.find("pause_fence_.WaitFor(kPauseTimeout)") !=
              std::string::npos);
  W7_3E_CHECK(pause_body.find("OnPauseWaitTimeout()") != std::string::npos);
  W7_3E_CHECK(pause_body.find("kWorkerJustPaused") != std::string::npos);
  W7_3E_CHECK(pause_body.find("XELOGW(") != std::string::npos);
  W7_3E_CHECK(pause_body.find("clients_[i].driver->Pause()") !=
              std::string::npos);
  W7_3E_CHECK(pause_body.find("xma_decoder_->Pause()") != std::string::npos);

  // Resume() only signals resume_event_ when the worker parked (kPaused).
  W7_3E_CHECK(resume_body.find("pause_state_.BeginResume()") !=
              std::string::npos);
  W7_3E_CHECK(resume_body.find("AudioResumeAction::kResumeAndWakeWorker") !=
              std::string::npos);
  W7_3E_CHECK(resume_body.find("resume_event_->Set()") != std::string::npos);

  // WorkerThreadMain() uses WorkerTryEnterPause() and only signals pause_fence_
  // on kParkAndSignalFence (never on kParkOnly after timeout).
  W7_3E_CHECK(audio_cc.find("pause_state_.WorkerTryEnterPause()") !=
              std::string::npos);
  W7_3E_CHECK(audio_cc.find("AudioWorkerPauseAction::kParkAndSignalFence") !=
              std::string::npos);

  // XObject::WaitMultiple non-fiber 30s tripwire contract in xobject.cc.
  const std::string xobject_cc = ReadFileText(xenia_root / "kernel/xobject.cc");
  const size_t wm_pos = xobject_cc.find("X_STATUS XObject::WaitMultiple(");
  W7_3E_CHECK(wm_pos != std::string::npos);
  const size_t next_fn_pos =
      xobject_cc.find("uint8_t* XObject::CreateNative(", wm_pos);
  W7_3E_CHECK(next_fn_pos != std::string::npos && next_fn_pos > wm_pos);
  const std::string wm_body = xobject_cc.substr(wm_pos, next_fn_pos - wm_pos);

  // Isolate the non-fiber host wait section (after the cooperative wait return).
  const size_t host_wait_pos =
      wm_body.find("X_KTHREAD* kthread = WaitEnter(", wm_body.find("if (GuestScheduler::enabled()"));
  W7_3E_CHECK(host_wait_pos != std::string::npos);
  const std::string wm_host = wm_body.substr(host_wait_pos);

  W7_3E_CHECK(wm_host.find("timeout_ms == std::chrono::milliseconds::max()") !=
              std::string::npos);
  W7_3E_CHECK(wm_host.find("std::chrono::seconds(30)") != std::string::npos);
  W7_3E_CHECK(wm_host.find("XObject::WaitMultiple(WaitAny)") !=
              std::string::npos);
  W7_3E_CHECK(wm_host.find("XObject::WaitMultiple(WaitAll)") !=
              std::string::npos);
  W7_3E_CHECK(wm_host.find("XELOGW(") != std::string::npos);
  W7_3E_CHECK(wm_host.find("format_wait_multiple_handles()") !=
              std::string::npos);
  // Both WaitAny and WaitAll retain their finite-timeout fallback.
  W7_3E_CHECK(wm_host.find("xe::threading::WaitAny(wait_handles, count,") !=
              std::string::npos);
  W7_3E_CHECK(wm_host.find("xe::threading::WaitAll(wait_handles, count,") !=
              std::string::npos);
  // Existing XObject::Wait 30s tripwire stays intact.
  W7_3E_CHECK(xobject_cc.find("XObject::Wait: host thread has waited {}s") !=
              std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestFenceWaitForSuccessAndImmediate();
  TestFenceWaitForTimeoutAndLateSignal();
  TestFenceConcurrentWaitAndWaitFor();
  TestFenceMultiCycleStress();
  TestAudioPauseStateMachinePureTransitions();
  TestAudioPauseHarnessScenarios();
  TestSourceContracts(ResolveXeniaRoot(argc, argv));
  std::printf("wave7_onda3e_pause_guard_test: ALL PASS\n");
  return 0;
}
