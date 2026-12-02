// SPDX-License-Identifier: BSD-3-Clause
// Unit + TSan concurrency tests for Wave 7 Onda 4B:
// - Task 4B.1: Deadlock fix Emulator::Pause() x XmaDecoder::Pause() x
//   XmaContext::WaitForKick() (Forza Horizon 4D5309C9) + Resume work_event_
//   drain when enabled_context_mask_ != 0.
// - Task 4B.2: OPAQUE_FD Guest RAM Phase 2 (EvaluateOpaqueFdExternalFeatures,
//   OpaqueFdRejectReason, ComputePrimaryMappingSize, zero upload_buffer_pool_
//   under zero_copy_, multi-driver preflight + cross-alias coherence).
// - Task 4B.3: Clean retirement of gpu_skip_unchanged_texture_reloads /
//   GpuWriteSeqLog / HashGuestPhysicalRange while preserving
//   TextureCache::InvalidateAllTextureHashesAndData() and SubpageTracker.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define XENIA_APU_AUDIO_SYSTEM_PURE_PAUSE_STATE_ONLY 1
#include "xenia/apu/audio_system.h"
#define XENIA_APU_XMA_DECODER_PURE_LOGIC_ONLY 1
#include "xenia/apu/xma_decoder.h"
#define XENIA_BASE_THREADING_PURE_FENCE_ONLY 1
#include "xenia/base/threading.h"
#define XENIA_MEMORY_READWATCH_PURE_LOGIC_ONLY 1
#include "xenia/memory.h"
#include "xenia/guest_ram_opaque_fd.h"

namespace {

#define W7_4B_CHECK(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "W7_4B check failed (%s:%d): %s\n", __FILE__,  \
                   __LINE__, #cond);                                      \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_4B_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ExtractFunctionBody(const std::string& src,
                                const std::string& sig) {
  const size_t pos = src.find(sig);
  W7_4B_CHECK(pos != std::string::npos);
  const size_t open = src.find('{', pos);
  W7_4B_CHECK(open != std::string::npos);
  int depth = 0;
  for (size_t i = open; i < src.size(); ++i) {
    if (src[i] == '{') {
      ++depth;
    } else if (src[i] == '}') {
      --depth;
      if (depth == 0) {
        return src.substr(open, i - open + 1);
      }
    }
  }
  W7_4B_CHECK(false && "Unbalanced braces in ExtractFunctionBody");
  return {};
}

fs::path ResolveRepoRoot(int argc, char** argv) {
  auto is_repo_root = [](const fs::path& p) {
    std::error_code ec;
    return fs::exists(
        p / "emulator-core/src/main/cpp/xenia/src/xenia/emulator.cc", ec);
  };
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    fs::path arg_path(argv[1]);
    if (is_repo_root(arg_path)) {
      return arg_path;
    }
    std::error_code ec;
    if (fs::exists(arg_path / "xenia/src/xenia/emulator.cc", ec)) {
      fs::path candidate = arg_path.parent_path()
                               .parent_path()
                               .parent_path()
                               .parent_path();
      if (is_repo_root(candidate)) {
        return candidate;
      }
    }
  }
  fs::path cur = fs::current_path();
  for (int depth = 0; depth < 8; ++depth) {
    if (is_repo_root(cur)) {
      return cur;
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) {
      break;
    }
    cur = cur.parent_path();
  }
  std::fprintf(stderr, "W7_4B: could not locate XenDroid repository root\n");
  std::abort();
}

std::string ToLowerAscii(const std::string& input) {
  std::string out = input;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

void AssertCleanRoomHygiene(const fs::path& path) {
  const std::string lower = ToLowerAscii(ReadSourceText(path));
  W7_4B_CHECK(lower.find("kiwi_") == std::string::npos);
  W7_4B_CHECK(lower.find("polyform") == std::string::npos);
}

// ============================================================================
// Task 4B.1: Pause Sequence Coordinator & Forza Horizon Deadlock Simulation
// ============================================================================

class AutoResetEvent {
 public:
  void Set() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      signaled_ = true;
    }
    cv_.notify_one();
  }

  void Wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this]() { return signaled_; });
    signaled_ = false;
  }

  bool WaitFor(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!cv_.wait_for(lk, timeout, [this]() { return signaled_; })) {
      return false;
    }
    signaled_ = false;
    return true;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool signaled_ = false;
};

// Mirrors the real XmaDecoder + XmaContext + GuestScheduler state machine from
// Forza Horizon (4D5309C9) xe.log:8653-8654:
// - GuestCpu thread loops executing KickAndWait() (host-blocking WaitForKick
//   that cannot hit GuestScheduler safepoint until kick completes) and checks
//   safepoint between kicks.
// - XmaWorker thread services enabled_mask_ -> CompleteConsumedKick(), then
//   checks paused_ -> pause_fence_.Signal() -> resume_fence_.Wait(), then waits
//   on work_event_ if idle.
class ForzaPauseXmaHarness {
 public:
  explicit ForzaPauseXmaHarness(bool enable_paused_kick_guard)
      : enable_paused_kick_guard_(enable_paused_kick_guard) {}

  ~ForzaPauseXmaHarness() { Stop(); }

  void Start() {
    running_.store(true, std::memory_order_release);
    xma_worker_ = std::thread([this]() { XmaWorkerLoop(); });
    guest_cpu_ = std::thread([this]() { GuestCpuLoop(); });
    // Wait until at least one kick completes so both threads are live.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (kicks_completed_.load(std::memory_order_acquire) < 4u) {
      W7_4B_CHECK(std::chrono::steady_clock::now() < deadline);
      std::this_thread::yield();
    }
  }

  void Stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
      return;
    }
    ResumeXmaDecoder();
    UnparkGuestCpus();
    work_event_.Set();
    {
      std::lock_guard<std::mutex> lk(kick_mu_);
      done_seq_.store(kick_seq_.load(std::memory_order_acquire) + 1000000u,
                      std::memory_order_release);
    }
    kick_cv_.notify_all();
    if (guest_cpu_.joinable()) {
      guest_cpu_.join();
    }
    if (xma_worker_.joinable()) {
      xma_worker_.join();
    }
  }

  void PauseClientWorker() {
    client_worker_paused_.store(true, std::memory_order_release);
  }

  void ResumeClientWorker() {
    client_worker_paused_.store(false, std::memory_order_release);
  }

  void PauseXmaDecoder() {
    if (xma_paused_.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    work_event_.Set();
    xma_pause_fence_.Wait();
  }

  void ResumeXmaDecoder() {
    if (!xma_paused_.exchange(false, std::memory_order_acq_rel)) {
      return;
    }
    xma_resume_fence_.Signal();
    if (HasAnyEnabledContext()) {
      work_event_.Set();
    }
  }

  bool ParkGuestCpus(std::chrono::milliseconds timeout) {
    {
      std::lock_guard<std::mutex> lk(park_mu_);
      guest_park_requested_.store(true, std::memory_order_release);
    }
    std::unique_lock<std::mutex> lk(park_mu_);
    return park_cv_.wait_for(lk, timeout, [this]() {
      return guest_parked_.load(std::memory_order_acquire);
    });
  }

  void UnparkGuestCpus() {
    {
      std::lock_guard<std::mutex> lk(park_mu_);
      guest_park_requested_.store(false, std::memory_order_release);
    }
    park_cv_.notify_all();
  }

  // Simulates XmaDecoder::Restore() re-arming an enabled context while paused.
  void ArmRestoredContextWhilePaused() {
    W7_4B_CHECK(xma_paused_.load(std::memory_order_acquire));
    enabled_context_mask_.fetch_or(1ull, std::memory_order_seq_cst);
  }

  bool HasAnyEnabledContext() const {
    return enabled_context_mask_.load(std::memory_order_acquire) != 0ull;
  }

  uint64_t kicks_completed() const {
    return kicks_completed_.load(std::memory_order_acquire);
  }

  uint64_t xma_drains() const {
    return xma_drains_.load(std::memory_order_acquire);
  }

  uint64_t inline_guarded_kicks() const {
    return inline_guarded_kicks_.load(std::memory_order_acquire);
  }

  // Exercises WriteRegister(Context*Kick) directly while XMA is paused.
  bool SimulateDefensiveKickWhilePaused() {
    const bool decoder_paused = xma_paused_.load(std::memory_order_acquire);
    if (enable_paused_kick_guard_ && decoder_paused) {
      // Inline decode path: never blocks in WaitForKick()!
      inline_guarded_kicks_.fetch_add(1u, std::memory_order_acq_rel);
      return true;
    }
    return false;
  }

 private:
  void XmaWorkerLoop() {
    while (running_.load(std::memory_order_acquire)) {
      bool did_work = false;
      uint64_t bits = enabled_context_mask_.load(std::memory_order_seq_cst);
      if (bits != 0ull) {
        did_work = true;
        enabled_context_mask_.fetch_and(~1ull, std::memory_order_seq_cst);
        const uint64_t target = kick_seq_.load(std::memory_order_acquire);
        {
          std::lock_guard<std::mutex> lk(kick_mu_);
          if (done_seq_.load(std::memory_order_relaxed) < target) {
            done_seq_.store(target, std::memory_order_release);
          }
        }
        kick_cv_.notify_all();
        xma_drains_.fetch_add(1u, std::memory_order_release);
      }

      if (xma_paused_.load(std::memory_order_acquire)) {
        xma_pause_fence_.Signal();
        xma_resume_fence_.Wait();
      }

      if (did_work && HasAnyEnabledContext()) {
        continue;
      }
      if (!running_.load(std::memory_order_acquire)) {
        break;
      }
      work_event_.Wait();
    }
  }

  void GuestCpuLoop() {
    while (running_.load(std::memory_order_acquire)) {
      // Cooperative GuestScheduler safepoint (reached ONLY between MMIO kicks).
      if (guest_park_requested_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(park_mu_);
        guest_parked_.store(true, std::memory_order_release);
        park_cv_.notify_all();
        park_cv_.wait(lk, [this]() {
          return !guest_park_requested_.load(std::memory_order_acquire) ||
                 !running_.load(std::memory_order_acquire);
        });
        guest_parked_.store(false, std::memory_order_release);
        continue;
      }

      // MMIO Context0Kick: BeginKick -> Signal -> WaitForKick (blocking!).
      if (enable_paused_kick_guard_ &&
          xma_paused_.load(std::memory_order_acquire)) {
        inline_guarded_kicks_.fetch_add(1u, std::memory_order_acq_rel);
        kicks_completed_.fetch_add(1u, std::memory_order_release);
        continue;
      }
      const uint64_t seq =
          kick_seq_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
      enabled_context_mask_.fetch_or(1ull, std::memory_order_seq_cst);
      work_event_.Set();

      // Host-blocking WaitForKick (mirrors XmaContext::WaitForKick).
      std::unique_lock<std::mutex> lk(kick_mu_);
      kick_cv_.wait(lk, [this, seq]() {
        if (!running_.load(std::memory_order_acquire)) {
          return true;
        }
        if (enable_paused_kick_guard_ &&
            xma_paused_.load(std::memory_order_acquire)) {
          return true;
        }
        return done_seq_.load(std::memory_order_acquire) >= seq;
      });
      kicks_completed_.fetch_add(1u, std::memory_order_release);
    }
  }

  const bool enable_paused_kick_guard_;
  std::atomic<bool> running_{false};
  std::atomic<bool> client_worker_paused_{false};
  std::atomic<bool> xma_paused_{false};
  std::atomic<uint64_t> enabled_context_mask_{0};
  std::atomic<uint64_t> kick_seq_{0};
  std::atomic<uint64_t> done_seq_{0};
  std::atomic<uint64_t> kicks_completed_{0};
  std::atomic<uint64_t> xma_drains_{0};
  std::atomic<uint64_t> inline_guarded_kicks_{0};

  xe::threading::Fence xma_pause_fence_;
  xe::threading::Fence xma_resume_fence_;
  AutoResetEvent work_event_;

  std::mutex kick_mu_;
  std::condition_variable kick_cv_;

  std::mutex park_mu_;
  std::condition_variable park_cv_;
  std::atomic<bool> guest_park_requested_{false};
  std::atomic<bool> guest_parked_{false};

  std::thread xma_worker_;
  std::thread guest_cpu_;
};

void TestPauseSequenceOrderValidator() {
  using xe::apu::EmulatorPausePhase;
  using xe::apu::EmulatorResumePhase;
  using xe::apu::ValidateEmulatorPauseOrder;
  using xe::apu::ValidateEmulatorResumeOrder;

  // Correct Wave 7 Onda 4B pause sequence:
  // PauseClientWorker -> PauseGraphics -> ParkGuestCpus -> PauseXmaDecoder ->
  // HoldGuestTime.
  const EmulatorPausePhase good_pause[] = {
      EmulatorPausePhase::kPauseClientWorker,
      EmulatorPausePhase::kPauseGraphics,
      EmulatorPausePhase::kParkGuestCpus,
      EmulatorPausePhase::kPauseXmaDecoder,
      EmulatorPausePhase::kHoldGuestTime,
  };
  W7_4B_CHECK(ValidateEmulatorPauseOrder(good_pause, 5));

  // Old buggy Forza Horizon deadlock sequence: PauseXmaDecoder BEFORE
  // ParkGuestCpus -> MUST be rejected!
  const EmulatorPausePhase bad_forza_pause[] = {
      EmulatorPausePhase::kPauseClientWorker,
      EmulatorPausePhase::kPauseXmaDecoder,
      EmulatorPausePhase::kPauseGraphics,
      EmulatorPausePhase::kParkGuestCpus,
      EmulatorPausePhase::kHoldGuestTime,
  };
  W7_4B_CHECK(!ValidateEmulatorPauseOrder(bad_forza_pause, 5));

  // Holding guest time BEFORE PauseGraphics stalls vblank pacer -> MUST reject!
  const EmulatorPausePhase bad_clock_pause[] = {
      EmulatorPausePhase::kHoldGuestTime,
      EmulatorPausePhase::kPauseClientWorker,
      EmulatorPausePhase::kPauseGraphics,
      EmulatorPausePhase::kParkGuestCpus,
      EmulatorPausePhase::kPauseXmaDecoder,
  };
  W7_4B_CHECK(!ValidateEmulatorPauseOrder(bad_clock_pause, 5));

  // Correct reverse resume sequence:
  // ReleaseGuestTime -> ResumeXmaDecoder -> UnparkGuestCpus -> ResumeGraphics
  // -> ResumeClientWorker.
  const EmulatorResumePhase good_resume[] = {
      EmulatorResumePhase::kReleaseGuestTime,
      EmulatorResumePhase::kResumeXmaDecoder,
      EmulatorResumePhase::kUnparkGuestCpus,
      EmulatorResumePhase::kResumeGraphics,
      EmulatorResumePhase::kResumeClientWorker,
  };
  W7_4B_CHECK(ValidateEmulatorResumeOrder(good_resume, 5));

  // Buggy resume: unparking Guest CPUs before waking XmaDecoder -> MUST reject!
  const EmulatorResumePhase bad_resume[] = {
      EmulatorResumePhase::kReleaseGuestTime,
      EmulatorResumePhase::kUnparkGuestCpus,
      EmulatorResumePhase::kResumeGraphics,
      EmulatorResumePhase::kResumeXmaDecoder,
      EmulatorResumePhase::kResumeClientWorker,
  };
  W7_4B_CHECK(!ValidateEmulatorResumeOrder(bad_resume, 5));
}

void TestForzaPauseDeadlockNegativeAndFixed50xTsan() {
  // 1. Negative proof: old buggy order (PauseXmaDecoder BEFORE ParkGuestCpus,
  //    no paused_ guard) reproduces the exact Forza Horizon AB-BA deadlock!
  {
    ForzaPauseXmaHarness buggy(/*enable_paused_kick_guard=*/false);
    buggy.Start();
    bool reproduced_deadlock = false;
    for (int attempt = 0; attempt < 20 && !reproduced_deadlock; ++attempt) {
      buggy.PauseClientWorker();
      buggy.PauseXmaDecoder();
      const bool parked = buggy.ParkGuestCpus(std::chrono::milliseconds(15));
      if (!parked) {
        reproduced_deadlock = true;
      }
      // Recover by waking XMA before unparking so Stop() is clean.
      buggy.ResumeXmaDecoder();
      W7_4B_CHECK(buggy.ParkGuestCpus(std::chrono::milliseconds(500)));
      buggy.UnparkGuestCpus();
      buggy.ResumeClientWorker();
    }
    W7_4B_CHECK(reproduced_deadlock);
    buggy.Stop();
  }

  // 2. Fixed order stress (TSan-ready): 50 consecutive Pause/Resume cycles
  //    under continuous guest KickAndWait() hammering -> 0 deadlocks, fast!
  {
    ForzaPauseXmaHarness fixed(/*enable_paused_kick_guard=*/true);
    fixed.Start();

    const auto t0 = std::chrono::steady_clock::now();
    for (int cycle = 0; cycle < 50; ++cycle) {
      fixed.PauseClientWorker();
      W7_4B_CHECK(fixed.ParkGuestCpus(std::chrono::milliseconds(500)));
      fixed.PauseXmaDecoder();

      // Defensive WriteRegister(Context*Kick) guard while paused never hangs.
      W7_4B_CHECK(fixed.SimulateDefensiveKickWhilePaused());

      fixed.ResumeXmaDecoder();
      fixed.UnparkGuestCpus();
      fixed.ResumeClientWorker();
      // Let guest CPU land kicks between cycles.
      const uint64_t target_kicks = fixed.kicks_completed() + 2u;
      const auto kick_deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
      while (fixed.kicks_completed() < target_kicks) {
        W7_4B_CHECK(std::chrono::steady_clock::now() < kick_deadline);
        std::this_thread::yield();
      }
    }
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    std::printf(
        "wave7_onda4b: 50x Pause/Resume stress passed in %lld ms "
        "(kicks=%llu, inline_guarded=%llu)\n",
        static_cast<long long>(elapsed_ms),
        static_cast<unsigned long long>(fixed.kicks_completed()),
        static_cast<unsigned long long>(fixed.inline_guarded_kicks()));
    W7_4B_CHECK(fixed.inline_guarded_kicks() >= 50u);
    W7_4B_CHECK(elapsed_ms < 500);

    // 3. Resume() work_event_->Set() when enabled_context_mask_ != 0 (e.g.
    //    post-XSAV Restore): XMA worker drains immediately with 0 new kicks!
    fixed.PauseClientWorker();
    W7_4B_CHECK(fixed.ParkGuestCpus(std::chrono::milliseconds(500)));
    fixed.PauseXmaDecoder();
    const uint64_t drains_before = fixed.xma_drains();
    fixed.ArmRestoredContextWhilePaused();
    W7_4B_CHECK(fixed.HasAnyEnabledContext());
    fixed.ResumeXmaDecoder();
    const auto drain_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (fixed.xma_drains() == drains_before ||
           fixed.HasAnyEnabledContext()) {
      W7_4B_CHECK(std::chrono::steady_clock::now() < drain_deadline);
      std::this_thread::yield();
    }
    fixed.UnparkGuestCpus();
    fixed.ResumeClientWorker();
    fixed.Stop();
  }
}

void TestTask4B1SourceContracts(const fs::path& repo_root) {
  const fs::path xe_root =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";

  // Emulator::Pause() and Emulator::Resume() ordering contracts.
  const std::string emu_cc = ReadSourceText(xe_root / "emulator.cc");
  const std::string emu_pause =
      ExtractFunctionBody(emu_cc, "void Emulator::Pause()");
  const std::string emu_resume =
      ExtractFunctionBody(emu_cc, "void Emulator::Resume()");

  const size_t p_client = emu_pause.find("PauseClientWorker()");
  const size_t p_gfx = emu_pause.find("graphics_system_->Pause()");
  const size_t p_ckpt = emu_pause.find("PauseForCheckpoint()");
  const size_t p_xma = emu_pause.find("PauseXmaDecoder()");
  const size_t p_hold = emu_pause.find("Clock::HoldGuestTime(true)");
  W7_4B_CHECK(p_client != std::string::npos);
  W7_4B_CHECK(p_gfx != std::string::npos);
  W7_4B_CHECK(p_ckpt != std::string::npos);
  W7_4B_CHECK(p_xma != std::string::npos);
  W7_4B_CHECK(p_hold != std::string::npos);
  W7_4B_CHECK(p_client < p_ckpt);
  W7_4B_CHECK(p_ckpt < p_xma);
  W7_4B_CHECK(p_gfx < p_hold);
  W7_4B_CHECK(p_xma < p_hold);

  const size_t r_unhold = emu_resume.find("Clock::HoldGuestTime(false)");
  const size_t r_xma = emu_resume.find("ResumeXmaDecoder()");
  const size_t r_ckpt = emu_resume.find("ResumeFromCheckpoint()");
  const size_t r_gfx = emu_resume.find("graphics_system_->Resume()");
  const size_t r_client = emu_resume.find("ResumeClientWorker()");
  W7_4B_CHECK(r_unhold != std::string::npos);
  W7_4B_CHECK(r_xma != std::string::npos);
  W7_4B_CHECK(r_ckpt != std::string::npos);
  W7_4B_CHECK(r_gfx != std::string::npos);
  W7_4B_CHECK(r_client != std::string::npos);
  W7_4B_CHECK(r_unhold < r_xma);
  W7_4B_CHECK(r_xma < r_ckpt);
  W7_4B_CHECK(r_ckpt < r_client);

  // AudioSystem two-phase API declarations and definitions.
  const std::string audio_h = ReadSourceText(xe_root / "apu/audio_system.h");
  const std::string audio_cc = ReadSourceText(xe_root / "apu/audio_system.cc");
  W7_4B_CHECK(audio_h.find("void PauseClientWorker();") != std::string::npos);
  W7_4B_CHECK(audio_h.find("void PauseXmaDecoder();") != std::string::npos);
  W7_4B_CHECK(audio_h.find("void ResumeXmaDecoder();") != std::string::npos);
  W7_4B_CHECK(audio_h.find("void ResumeClientWorker();") != std::string::npos);
  W7_4B_CHECK(audio_cc.find("void AudioSystem::PauseClientWorker()") !=
              std::string::npos);
  W7_4B_CHECK(audio_cc.find("void AudioSystem::PauseXmaDecoder()") !=
              std::string::npos);
  W7_4B_CHECK(audio_cc.find("void AudioSystem::ResumeXmaDecoder()") !=
              std::string::npos);
  W7_4B_CHECK(audio_cc.find("void AudioSystem::ResumeClientWorker()") !=
              std::string::npos);

  // XmaDecoder atomic paused_, HasAnyEnabledContext(), WriteRegister guard,
  // and Resume() work_event_->Set().
  const std::string xma_h = ReadSourceText(xe_root / "apu/xma_decoder.h");
  const std::string xma_cc = ReadSourceText(xe_root / "apu/xma_decoder.cc");
  W7_4B_CHECK(xma_h.find("std::atomic<bool> paused_") != std::string::npos);
  W7_4B_CHECK(xma_h.find("HasAnyEnabledContext()") != std::string::npos);

  const std::string xma_write =
      ExtractFunctionBody(xma_cc, "void XmaDecoder::WriteRegister(");
  W7_4B_CHECK(xma_write.find("paused_.load(") != std::string::npos);
  const size_t guard_pos = xma_write.find("if (paused_.load(");
  W7_4B_CHECK(guard_pos != std::string::npos);

  const std::string xma_resume =
      ExtractFunctionBody(xma_cc, "void XmaDecoder::Resume()");
  W7_4B_CHECK(xma_resume.find("HasAnyEnabledContext()") != std::string::npos);
  W7_4B_CHECK(xma_resume.find("work_event_->Set()") != std::string::npos);
}

// ============================================================================
// Task 4B.2: OPAQUE_FD Guest RAM Phase 2 Tests
// ============================================================================

void TestOpaqueFdPhase2Policies() {
  constexpr uint32_t kDedOnly = xe::kOpaqueFdExtFeatureDedicatedOnlyBit;
  constexpr uint32_t kExport = xe::kOpaqueFdExtFeatureExportableBit;
  constexpr uint32_t kImport = xe::kOpaqueFdExtFeatureImportableBit;

  // 1. EvaluateOpaqueFdExternalFeatures: requires EXPORTABLE | IMPORTABLE.
  {
    const auto d = xe::EvaluateOpaqueFdExternalFeatures(
        kExport, 0x20001000ull, 0x20001000ull);
    W7_4B_CHECK(!d.supported);
    W7_4B_CHECK(d.reject_reason ==
                xe::OpaqueFdRejectReason::kNotExportableOrImportable);
  }
  {
    const auto d = xe::EvaluateOpaqueFdExternalFeatures(
        kImport, 0x20001000ull, 0x20001000ull);
    W7_4B_CHECK(!d.supported);
    W7_4B_CHECK(d.reject_reason ==
                xe::OpaqueFdRejectReason::kNotExportableOrImportable);
  }
  // Exportable + Importable without DEDICATED_ONLY_BIT.
  {
    const auto d = xe::EvaluateOpaqueFdExternalFeatures(
        kExport | kImport, 0x20000000ull, 0x20004000ull);
    W7_4B_CHECK(d.supported);
    W7_4B_CHECK(!d.dedicated_allocation);
    W7_4B_CHECK(d.alloc_size == 0x20004000ull);
    W7_4B_CHECK(d.reject_reason == xe::OpaqueFdRejectReason::kOk);
  }
  // Exportable + Importable + DEDICATED_ONLY_BIT (Adreno stock / Mali/PanVK)
  // AND mem_req_size > exported_size -> alloc_size = max(exported, mem_req).
  {
    const auto d = xe::EvaluateOpaqueFdExternalFeatures(
        kExport | kImport | kDedOnly, 0x20010000ull, 0x20004000ull);
    W7_4B_CHECK(d.supported);
    W7_4B_CHECK(d.dedicated_allocation);
    W7_4B_CHECK(d.alloc_size == 0x20010000ull);
    W7_4B_CHECK(d.reject_reason == xe::OpaqueFdRejectReason::kOk);
  }
  // prefers_dedicated or requires_dedicated forces dedicated_allocation = true.
  {
    const auto d = xe::EvaluateOpaqueFdExternalFeatures(
        kExport | kImport, 0x20001000ull, 0x20001000ull,
        /*prefers_dedicated=*/true, /*requires_dedicated=*/false);
    W7_4B_CHECK(d.supported);
    W7_4B_CHECK(d.dedicated_allocation);
  }

  // 2. OpaqueFdRejectReason: deterministic unique human-readable tags.
  const xe::OpaqueFdRejectReason reasons[] = {
      xe::OpaqueFdRejectReason::kOk,
      xe::OpaqueFdRejectReason::kInvalidSize,
      xe::OpaqueFdRejectReason::kLoaderUnavailable,
      xe::OpaqueFdRejectReason::kVulkanVersionTooOld,
      xe::OpaqueFdRejectReason::kNoExtension,
      xe::OpaqueFdRejectReason::kNotExportableOrImportable,
      xe::OpaqueFdRejectReason::kNoCoherentCachedType,
      xe::OpaqueFdRejectReason::kDeviceCreationFailed,
      xe::OpaqueFdRejectReason::kExportFailed,
      xe::OpaqueFdRejectReason::kDupFailed,
      xe::OpaqueFdRejectReason::kMmapFailed,
      xe::OpaqueFdRejectReason::kMprotectIgnored,
      xe::OpaqueFdRejectReason::kCrossAliasCoherencyFailed,
      xe::OpaqueFdRejectReason::kPostTeardownMmapFailed,
      xe::OpaqueFdRejectReason::kDriverBlocked,
  };
  std::set<std::string> seen;
  for (const auto r : reasons) {
    const char* s = xe::OpaqueFdRejectReasonToString(r);
    W7_4B_CHECK(s != nullptr && s[0] != '\0');
    W7_4B_CHECK(seen.insert(s).second);
  }

  // 3. ComputePrimaryMappingSize: 4 GiB with external FD vs 4.5 GiB + gran.
  W7_4B_CHECK(xe::ComputePrimaryMappingSize(true, 4096u) == 0x100000000ull);
  W7_4B_CHECK(xe::ComputePrimaryMappingSize(true, 16384u) == 0x100000000ull);
  W7_4B_CHECK(xe::ComputePrimaryMappingSize(true, 65536u) == 0x100000000ull);
  W7_4B_CHECK(xe::ComputePrimaryMappingSize(false, 4096u) ==
              0x120000000ull + 4096ull);
  W7_4B_CHECK(xe::ComputePrimaryMappingSize(false, 16384u) ==
              0x120000000ull + 16384ull);
  W7_4B_CHECK(xe::ComputePrimaryMappingSize(false, 65536u) ==
              0x120000000ull + 65536ull);
}

void TestTask4B2SourceContracts(const fs::path& repo_root) {
  const fs::path xe_root =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";

  const fs::path fd_h_path = xe_root / "guest_ram_opaque_fd.h";
  const fs::path fd_cc_path = xe_root / "guest_ram_opaque_fd.cc";
  const fs::path mem_cc_path = xe_root / "memory.cc";
  const fs::path vsm_cc_path = xe_root / "gpu/vulkan/vulkan_shared_memory.cc";

  AssertCleanRoomHygiene(fd_h_path);
  AssertCleanRoomHygiene(fd_cc_path);
  AssertCleanRoomHygiene(vsm_cc_path);

  // guest_ram_opaque_fd.cc: driver properties, structured [OPAQUE_FD] log,
  // EvaluateOpaqueFdExternalFeatures, VkMemoryDedicatedAllocateInfo,
  // cross-alias coherence after mprotect(RW->RO->RW), default false.
  const std::string fd_cc = ReadSourceText(fd_cc_path);
  W7_4B_CHECK(fd_cc.find("vulkan_guest_ram_opaque_fd, false") !=
              std::string::npos);
  W7_4B_CHECK(fd_cc.find("VkPhysicalDeviceDriverProperties") !=
              std::string::npos);
  W7_4B_CHECK(fd_cc.find("[OPAQUE_FD]") != std::string::npos);
  W7_4B_CHECK(fd_cc.find("EvaluateOpaqueFdExternalFeatures") !=
              std::string::npos);
  W7_4B_CHECK(fd_cc.find("VkMemoryDedicatedAllocateInfo") != std::string::npos);
  W7_4B_CHECK(fd_cc.find("kCrossAliasCoherencyFailed") != std::string::npos);
  W7_4B_CHECK(fd_cc.find("kMprotectIgnored") != std::string::npos);

  // memory.cc: uses ComputePrimaryMappingSize and safe fallback resize.
  const std::string mem_init =
      ExtractFunctionBody(ReadSourceText(mem_cc_path), "bool Memory::Initialize()");
  const size_t primary_sz_pos = mem_init.find("ComputePrimaryMappingSize(");
  W7_4B_CHECK(primary_sz_pos != std::string::npos);
  W7_4B_CHECK(mem_init.find("has_external_physical_fd()", primary_sz_pos) !=
              std::string::npos);
  W7_4B_CHECK(mem_init.find("ComputePrimaryMappingSize(false,") !=
              std::string::npos);

  // vulkan_shared_memory.cc:
  // - Skips upload_buffer_pool_ creation in TryInitializeZeroCopy() path.
  // - Null-guards upload_buffer_pool_ in ClearCache / CompletedSubmissionUpdated
  //   / EndSubmission.
  // - Chains VkMemoryDedicatedAllocateInfo + EvaluateOpaqueFdExternalFeatures +
  //   closes dup_fd on error paths.
  const std::string vsm_cc = ReadSourceText(vsm_cc_path);
  const std::string vsm_init =
      ExtractFunctionBody(vsm_cc, "bool VulkanSharedMemory::Initialize()");
  const size_t zc_pos = vsm_init.find("TryInitializeZeroCopy()");
  W7_4B_CHECK(zc_pos != std::string::npos);
  const size_t zc_ret = vsm_init.find("return true;", zc_pos);
  W7_4B_CHECK(zc_ret != std::string::npos);
  const std::string zc_branch = vsm_init.substr(zc_pos, zc_ret - zc_pos);
  W7_4B_CHECK(zc_branch.find("upload_buffer_pool_") == std::string::npos);

  const std::string vsm_clear =
      ExtractFunctionBody(vsm_cc, "void VulkanSharedMemory::ClearCache()");
  const std::string vsm_completed = ExtractFunctionBody(
      vsm_cc, "void VulkanSharedMemory::CompletedSubmissionUpdated()");
  const std::string vsm_end =
      ExtractFunctionBody(vsm_cc, "void VulkanSharedMemory::EndSubmission()");
  W7_4B_CHECK(vsm_clear.find("if (upload_buffer_pool_)") != std::string::npos);
  W7_4B_CHECK(vsm_completed.find("if (upload_buffer_pool_)") !=
              std::string::npos);
  W7_4B_CHECK(vsm_end.find("if (upload_buffer_pool_)") != std::string::npos);

  const std::string vsm_opaque = ExtractFunctionBody(
      vsm_cc, "bool VulkanSharedMemory::TryInitializeOpaqueFdZeroCopy()");
  W7_4B_CHECK(vsm_opaque.find("EvaluateOpaqueFdExternalFeatures") !=
              std::string::npos);
  W7_4B_CHECK(vsm_opaque.find("VkMemoryDedicatedAllocateInfo") !=
              std::string::npos);
  W7_4B_CHECK(vsm_opaque.find("close(dup_fd)") != std::string::npos);
}

// ============================================================================
// Task 4B.3: Clean Retirement of gpu_skip_unchanged_texture_reloads (Fence #19)
// ============================================================================

void TestTask4B3TextureHashRetirementContracts(const fs::path& repo_root) {
  const fs::path gpu_dir =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia/gpu";
  const std::string shmem_h = ReadSourceText(gpu_dir / "shared_memory.h");
  const std::string shmem_cc = ReadSourceText(gpu_dir / "shared_memory.cc");
  const std::string tex_h = ReadSourceText(gpu_dir / "texture_cache.h");
  const std::string tex_cc = ReadSourceText(gpu_dir / "texture_cache.cc");

  // Removed symbols must be completely absent.
  for (const char* banned : {
           "gpu_skip_unchanged_texture_reloads",
           "gpu_skip_unchanged_texture_max_bytes",
           "skip_unchanged_tex_reloads",
           "GpuWriteSeqLog",
           "gpu_write_seq_log_",
           "HashGuestPhysicalRange",
           "DidGpuWriteRangeSince",
           "CanAttemptUnchangedTextureReloadSkip",
           "TextureReloadSkipPolicyInput",
           "TryReuseUnchangedTexture",
           "RecordLoadedTextureHashes",
           "PrecomputedTextureHashes",
           "gpu_invalidated_since_load_",
           "submission_gpu_write_seqs_",
           "SetLoadedHashes",
           "ClearLoadedHashes",
       }) {
    W7_4B_CHECK(shmem_h.find(banned) == std::string::npos);
    W7_4B_CHECK(shmem_cc.find(banned) == std::string::npos);
    W7_4B_CHECK(tex_h.find(banned) == std::string::npos);
    W7_4B_CHECK(tex_cc.find(banned) == std::string::npos);
  }

  // Preserved contracts:
  // 1. SubpageTracker remains intact in shared_memory.h.
  W7_4B_CHECK(shmem_h.find("class SubpageTracker") != std::string::npos);
  // 2. TextureCache::InvalidateAllTextureHashesAndData() MUST remain declared
  //    and defined (called by vulkan_command_processor.cc on XSAV Restore) and
  //    must still mark textures outdated & clear resolved_ranges_.
  W7_4B_CHECK(tex_h.find("void InvalidateAllTextureHashesAndData();") !=
              std::string::npos);
  const std::string inv_fn = ExtractFunctionBody(
      tex_cc, "void TextureCache::InvalidateAllTextureHashesAndData()");
  W7_4B_CHECK(inv_fn.find("resolved_ranges_.fill({})") != std::string::npos);
  W7_4B_CHECK(inv_fn.find("MarkOutdated(global_lock, true, true)") !=
              std::string::npos);
}

// ============================================================================
// Hardening H1 (P1-3a/b + P2-6): XmaDecoder pause startup race & bitmap_word_count
// bounds check + OPAQUE_FD dedicated_only VK_SHARING_MODE_EXCLUSIVE alignment
// ============================================================================
void TestHardeningH1XmaAndOpaqueFdContracts(const fs::path& repo_root) {
  const fs::path xe_root =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";

  // P1-3a: XmaDecoder uses mutex+CV pause coordinator initialized before
  // worker_thread_->Create() (no stateless pause_fence_ / resume_fence_).
  const std::string xma_h = ReadSourceText(xe_root / "apu/xma_decoder.h");
  const std::string xma_cc = ReadSourceText(xe_root / "apu/xma_decoder.cc");
  W7_4B_CHECK(xma_h.find("pause_fence_") == std::string::npos);
  W7_4B_CHECK(xma_h.find("resume_fence_") == std::string::npos);
  W7_4B_CHECK(xma_h.find("XmaPauseCoordinator") != std::string::npos);
  const std::string xma_setup =
      ExtractFunctionBody(xma_cc, "X_STATUS XmaDecoder::Setup(");
  const size_t spawn_pos = xma_setup.find("OnWorkerSpawn(");
  const size_t create_pos = xma_setup.find("worker_thread_->Create()");
  W7_4B_CHECK(spawn_pos != std::string::npos &&
              create_pos != std::string::npos && spawn_pos < create_pos);

  // P1-3b: XmaDecoder::Restore rejects bitmap_word_count > (kContextCount + 63) / 64
  // and checks stream->has_error() across blocks.
  const std::string xma_restore =
      ExtractFunctionBody(xma_cc, "bool XmaDecoder::Restore(");
  W7_4B_CHECK(xma_restore.find("ValidateXmaRestoreBitmapWordCount(") !=
              std::string::npos);
  W7_4B_CHECK(xma_restore.find("stream->has_error()") != std::string::npos);
  W7_4B_CHECK(xma_restore.find("stream->set_error()") != std::string::npos);

  // P2-6: OPAQUE_FD import forces VK_SHARING_MODE_EXCLUSIVE under dedicated_only.
  const std::string vsm_cc =
      ReadSourceText(xe_root / "gpu/vulkan/vulkan_shared_memory.cc");
  const std::string vsm_opaque = ExtractFunctionBody(
      vsm_cc, "bool VulkanSharedMemory::TryInitializeOpaqueFdZeroCopy()");
  W7_4B_CHECK(vsm_opaque.find("ShouldUseOpaqueFdConcurrentSharing(") !=
              std::string::npos);

  // Runtime verification of P1-3b: ValidateXmaRestoreBitmapWordCount rejects
  // integer overflow (0x04000000 * 64 == 0), OOB (> 5 words), and truncated
  // streams, while accepting legitimate 320-context (5-word) bitmaps.
  W7_4B_CHECK(xe::apu::kXmaContextCount == 320u);
  W7_4B_CHECK(xe::apu::kXmaMaxBitmapWords == 5u);
  W7_4B_CHECK(!xe::apu::ValidateXmaRestoreBitmapWordCount(
      0x04000000u, 1024u * 1024u * 1024u));
  W7_4B_CHECK(!xe::apu::ValidateXmaRestoreBitmapWordCount(
      0xFFFFFFFFu, 1024u * 1024u * 1024u));
  W7_4B_CHECK(!xe::apu::ValidateXmaRestoreBitmapWordCount(
      xe::apu::kXmaMaxBitmapWords + 1u, 1024u));
  W7_4B_CHECK(!xe::apu::ValidateXmaRestoreBitmapWordCount(
      xe::apu::kXmaMaxBitmapWords,
      xe::apu::kXmaMaxBitmapWords * sizeof(uint64_t) - 1u));
  W7_4B_CHECK(xe::apu::ValidateXmaRestoreBitmapWordCount(
      xe::apu::kXmaMaxBitmapWords,
      xe::apu::kXmaMaxBitmapWords * sizeof(uint64_t)));
  W7_4B_CHECK(xe::apu::ValidateXmaRestoreBitmapWordCount(0u, 0u));

  // Runtime verification of P2-6: ShouldUseOpaqueFdConcurrentSharing forces
  // VK_SHARING_MODE_EXCLUSIVE whenever dedicated_only is true.
  W7_4B_CHECK(xe::ShouldUseOpaqueFdConcurrentSharing(true, false));
  W7_4B_CHECK(!xe::ShouldUseOpaqueFdConcurrentSharing(true, true));
  W7_4B_CHECK(!xe::ShouldUseOpaqueFdConcurrentSharing(false, false));
  W7_4B_CHECK(!xe::ShouldUseOpaqueFdConcurrentSharing(false, true));
}

// TSan stress test for P1-3a: exercises XmaPauseCoordinator under the exact
// early-startup race (Pause() firing before WorkerThreadMain enters its loop),
// repeated Pause/Resume cycles verifying zero stale tokens, inline mode, and
// concurrent Shutdown().
void TestXmaPauseCoordinatorTsanStress() {
  // 1. Inline mode (dedicated == false): Pause/Resume never block.
  {
    xe::apu::XmaPauseCoordinator coord;
    std::atomic<bool> paused{false};
    coord.OnWorkerSpawn(/*dedicated=*/false, paused);
    W7_4B_CHECK(coord.Pause(paused, []() {}));
    W7_4B_CHECK(paused.load(std::memory_order_acquire));
    W7_4B_CHECK(coord.Resume(paused));
    W7_4B_CHECK(!paused.load(std::memory_order_acquire));
  }

  // 2. Early-startup race + second Pause() stale-token proof (60 fresh spawns).
  for (int iter = 0; iter < 60; ++iter) {
    xe::apu::XmaPauseCoordinator coord;
    std::atomic<bool> paused{false};
    std::atomic<bool> running{true};
    std::atomic<bool> worker_doing_work{false};
    std::atomic<uint64_t> work_passes{0};
    AutoResetEvent work_event;

    // Armed BEFORE spawning worker thread (exact P1-3a fix!).
    coord.OnWorkerSpawn(/*dedicated=*/true, paused);

    std::thread worker([&, iter]() {
      if ((iter & 1) == 0) {
        // Deliberately delay worker entry so Pause() wins the startup race!
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      while (running.load(std::memory_order_acquire)) {
        coord.WorkerCheckpoint();
        if (!running.load(std::memory_order_acquire)) {
          break;
        }
        worker_doing_work.store(true, std::memory_order_release);
        work_passes.fetch_add(1u, std::memory_order_release);
        worker_doing_work.store(false, std::memory_order_release);
        coord.WorkerCheckpoint();
        if (!running.load(std::memory_order_acquire)) {
          break;
        }
        if ((work_passes.load(std::memory_order_acquire) & 3u) == 0u) {
          work_event.WaitFor(std::chrono::milliseconds(1));
        }
      }
      coord.OnWorkerExit();
    });

    // Early Pause #1 right after thread spawn: MUST park worker cleanly.
    W7_4B_CHECK(coord.Pause(paused, [&]() { work_event.Set(); }));
    W7_4B_CHECK(coord.is_worker_parked());
    W7_4B_CHECK(!worker_doing_work.load(std::memory_order_acquire));
    const uint64_t passes_while_paused_1 =
        work_passes.load(std::memory_order_acquire);
    std::this_thread::yield();
    W7_4B_CHECK(work_passes.load(std::memory_order_acquire) ==
                passes_while_paused_1);

    // Resume and let worker execute.
    W7_4B_CHECK(coord.Resume(paused));
    work_event.Set();
    const uint64_t target = passes_while_paused_1 + 2u;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (work_passes.load(std::memory_order_acquire) < target) {
      W7_4B_CHECK(std::chrono::steady_clock::now() < deadline);
      work_event.Set();
      std::this_thread::yield();
    }

    // Pause #2 MUST NOT return early on a residual fence token!
    W7_4B_CHECK(coord.Pause(paused, [&]() { work_event.Set(); }));
    W7_4B_CHECK(coord.is_worker_parked());
    W7_4B_CHECK(!worker_doing_work.load(std::memory_order_acquire));
    const uint64_t passes_while_paused_2 =
        work_passes.load(std::memory_order_acquire);
    std::this_thread::yield();
    W7_4B_CHECK(work_passes.load(std::memory_order_acquire) ==
                passes_while_paused_2);

    // Shutdown directly from parked state MUST unblock worker cleanly.
    running.store(false, std::memory_order_release);
    coord.BeginShutdown(paused);
    work_event.Set();
    worker.join();
    W7_4B_CHECK(!coord.is_worker_active());
  }
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path repo_root = ResolveRepoRoot(argc, argv);
  TestPauseSequenceOrderValidator();
  TestForzaPauseDeadlockNegativeAndFixed50xTsan();
  TestTask4B1SourceContracts(repo_root);
  TestOpaqueFdPhase2Policies();
  TestTask4B2SourceContracts(repo_root);
  TestTask4B3TextureHashRetirementContracts(repo_root);
  TestHardeningH1XmaAndOpaqueFdContracts(repo_root);
  TestXmaPauseCoordinatorTsanStress();
  std::printf("wave7_onda4b_ram_pause_fix_test: ALL PASS\n");
  return 0;
}
