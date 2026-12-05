// SPDX-License-Identifier: BSD-3-Clause
// Unit tests for Fix Set A (RCA #463 — GuestScheduler & XMA Fiber-Safe):
// - Bounded IRQL >= 2 preemption defer even when dispatch_cpus == 6
// - Bounded remote spinlock spin iterations before cooperative SpinYield()
// - KfLowerIrql >= 2 -> < 2 deferred preemption dispatch truth table
// - Real-time (prio >= 18) starvation protection against spinning & audio-burst
//   fibers while keeping strict priority order below threshold
// - Cooperative WaitForKick & ContextLock on fibers via XmaFiberHooks (zero
//   dispatch-thread blocking; co-resident fiber runs; XMADisableContext wait=0
//   never blocks)
// - Interruptible Delay(0) idle wait (InterruptibleIdleWaiter wakes immediately
//   on Notify() instead of waiting out the full timeout)
// - Source-contract & CMake dependency hygiene verification (zero circular
//   xenia-apu -> xenia-kernel link dependency).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#define XENIA_KERNEL_GUEST_SCHEDULER_PURE_LOGIC_ONLY 1
#include "xenia/apu/xma_context_atomic.h"
#include "xenia/kernel/guest_scheduler.h"

namespace {

#define SCHED_TEST_CHECK(cond)                                            \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr,                                                \
                   "guest_scheduler_fairness_xma_test FAILED (%s:%d): %s\n", \
                   __FILE__, __LINE__, #cond);                            \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;
using namespace xe::kernel;
using namespace xe::apu;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  SCHED_TEST_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ExtractFunctionBody(const std::string& text,
                                const std::string& signature_anchor) {
  const size_t pos = text.find(signature_anchor);
  SCHED_TEST_CHECK(pos != std::string::npos);
  const size_t open = text.find('{', pos);
  SCHED_TEST_CHECK(open != std::string::npos);
  int depth = 0;
  for (size_t i = open; i < text.size(); ++i) {
    if (text[i] == '{') {
      ++depth;
    } else if (text[i] == '}') {
      if (--depth == 0) {
        return text.substr(open, i - open + 1);
      }
    }
  }
  SCHED_TEST_CHECK(false);
  return {};
}

// 1. IRQL >= 2 defer must be bounded even on 6 dedicated dispatch CPUs.
void TestIrqlPreemptDeferBounded() {
  uint32_t defers = 0;
  for (uint32_t i = 1; i < kMaxIrqlPreemptDefers; ++i) {
    const auto d = EvaluateIrqlPreemptDefer(/*in_user_code=*/false,
                                            /*current_irql=*/2,
                                            /*shutting_down=*/false, defers);
    SCHED_TEST_CHECK(d == IrqlPreemptDecision::kDefer);
    SCHED_TEST_CHECK(defers == i);
  }
  const auto forced = EvaluateIrqlPreemptDefer(false, 2, false, defers);
  SCHED_TEST_CHECK(forced == IrqlPreemptDecision::kForcePreempt);
  SCHED_TEST_CHECK(defers == kMaxIrqlPreemptDefers);

  // Elevated IRQL 3 also hits bound.
  defers = 0;
  for (uint32_t i = 1; i < 8; ++i) {
    SCHED_TEST_CHECK(EvaluateIrqlPreemptDefer(false, 3, false, defers, 8) ==
                     IrqlPreemptDecision::kDefer);
  }
  SCHED_TEST_CHECK(EvaluateIrqlPreemptDefer(false, 3, false, defers, 8) ==
                   IrqlPreemptDecision::kForcePreempt);

  // IRQL < 2 (0 or 1), user code, or shutting_down always allow normal preempt
  // and clear accumulated defer count.
  defers = 500;
  SCHED_TEST_CHECK(EvaluateIrqlPreemptDefer(false, 0, false, defers) ==
                   IrqlPreemptDecision::kAllowNormal);
  SCHED_TEST_CHECK(defers == 0);

  defers = 500;
  SCHED_TEST_CHECK(EvaluateIrqlPreemptDefer(false, 1, false, defers) ==
                   IrqlPreemptDecision::kAllowNormal);
  SCHED_TEST_CHECK(defers == 0);

  defers = 500;
  SCHED_TEST_CHECK(EvaluateIrqlPreemptDefer(true, 2, false, defers) ==
                   IrqlPreemptDecision::kAllowNormal);
  SCHED_TEST_CHECK(defers == 0);

  defers = 500;
  SCHED_TEST_CHECK(EvaluateIrqlPreemptDefer(false, 2, true, defers) ==
                   IrqlPreemptDecision::kAllowNormal);
  SCHED_TEST_CHECK(defers == 0);
}

// 2. Remote spinlock spinning yields cooperatively after kMaxRemoteSpinLockIters.
void TestRemoteSpinLockYieldBound() {
  uint32_t iters = 0;
  // Same-CPU owner yields immediately.
  SCHED_TEST_CHECK(ShouldSpinLockYieldFiber(/*remote_owner=*/false, false,
                                            iters));
  SCHED_TEST_CHECK(iters == 0);

  // Remote owner spins for kMaxRemoteSpinLockIters - 1 iterations, then yields.
  for (uint32_t i = 1; i < kMaxRemoteSpinLockIters; ++i) {
    SCHED_TEST_CHECK(
        !ShouldSpinLockYieldFiber(/*remote_owner=*/true, false, iters));
    SCHED_TEST_CHECK(iters == i);
  }
  SCHED_TEST_CHECK(
      ShouldSpinLockYieldFiber(/*remote_owner=*/true, false, iters));
  SCHED_TEST_CHECK(iters == 0);

  // Shutdown forces immediate yield even on remote owner.
  iters = 3;
  SCHED_TEST_CHECK(
      ShouldSpinLockYieldFiber(/*remote_owner=*/true, /*shutting_down=*/true,
                               iters));
  SCHED_TEST_CHECK(iters == 0);
}

// 3. KfLowerIrql >= 2 -> < 2 with preempt_requested=1 dispatches immediately.
void TestKfLowerIrqlDeferredPreemptTruthTable() {
  SCHED_TEST_CHECK(ShouldDispatchDeferredPreemptOnLowerIrql(2, 0, 1));
  SCHED_TEST_CHECK(ShouldDispatchDeferredPreemptOnLowerIrql(2, 1, 1));
  SCHED_TEST_CHECK(ShouldDispatchDeferredPreemptOnLowerIrql(3, 0, 1));
  SCHED_TEST_CHECK(ShouldDispatchDeferredPreemptOnLowerIrql(15, 1, 1));

  // No dispatch when preempt_requested == 0.
  SCHED_TEST_CHECK(!ShouldDispatchDeferredPreemptOnLowerIrql(2, 0, 0));
  SCHED_TEST_CHECK(!ShouldDispatchDeferredPreemptOnLowerIrql(3, 1, 0));

  // No dispatch when staying >= 2 or already < 2.
  SCHED_TEST_CHECK(!ShouldDispatchDeferredPreemptOnLowerIrql(2, 2, 1));
  SCHED_TEST_CHECK(!ShouldDispatchDeferredPreemptOnLowerIrql(3, 2, 1));
  SCHED_TEST_CHECK(!ShouldDispatchDeferredPreemptOnLowerIrql(1, 0, 1));
  SCHED_TEST_CHECK(!ShouldDispatchDeferredPreemptOnLowerIrql(0, 0, 1));
}

// 4. Starvation protection for real-time fibers (prio >= 18).
void TestRealtimeStarvationProtection() {
  constexpr uint64_t kQuantumTicks = 1000;      // 1 ms at 1 tick/us
  constexpr uint64_t kWaitLimitTicks = 8000;    // 8 ms at 1 tick/us

  // Prio 24 (immune to OnQuantumEnd decay and kBackgroundReadyMask) with
  // spin_quanta_override = 0:
  // - Below quanta cap AND below 8 ms wait -> strict priority preserved.
  SCHED_TEST_CHECK(!ShouldPromoteStarvedReadyFiber(
      24, kRealtimeStarvationQuanta - 1, 4000, kQuantumTicks, 0,
      kWaitLimitTicks));
  // - Spinning without yield: reaches kRealtimeStarvationQuanta (8) with victim
  //   waiting >= 1 quantum -> promoted!
  SCHED_TEST_CHECK(ShouldPromoteStarvedReadyFiber(
      24, kRealtimeStarvationQuanta, kQuantumTicks, kQuantumTicks, 0,
      kWaitLimitTicks));
  // - Not promoted before victim sat out at least 1 quantum (unless >= 8 ms).
  SCHED_TEST_CHECK(!ShouldPromoteStarvedReadyFiber(
      24, kRealtimeStarvationQuanta, kQuantumTicks - 1, kQuantumTicks, 0,
      kWaitLimitTicks));
  // - Audio DAC burst (briefly blocks every 5.33 ms so unyielded_quanta == 0),
  //   victim waited >= 8 ms -> promoted!
  SCHED_TEST_CHECK(ShouldPromoteStarvedReadyFiber(
      24, 0, kWaitLimitTicks, kQuantumTicks, 0, kWaitLimitTicks));
  // - Boundary prio 18 behaves identically to prio 24.
  SCHED_TEST_CHECK(ShouldPromoteStarvedReadyFiber(
      18, kRealtimeStarvationQuanta, kQuantumTicks, kQuantumTicks, 0,
      kWaitLimitTicks));
  SCHED_TEST_CHECK(ShouldPromoteStarvedReadyFiber(
      18, 0, kWaitLimitTicks, kQuantumTicks, 0, kWaitLimitTicks));

  // Below real-time floor (prio 17 / prio 8) with default cvar=0: not promoted
  // by RT guard (uses normal decay + background mode).
  SCHED_TEST_CHECK(!ShouldPromoteStarvedReadyFiber(
      17, 100, 50000, kQuantumTicks, 0, kWaitLimitTicks));
  SCHED_TEST_CHECK(!ShouldPromoteStarvedReadyFiber(
      8, 100, 50000, kQuantumTicks, 0, kWaitLimitTicks));

  // Explicit guest_scheduler_spin_quanta > 0 override still works for all prios.
  SCHED_TEST_CHECK(ShouldPromoteStarvedReadyFiber(
      10, 4, kQuantumTicks, kQuantumTicks, 4, kWaitLimitTicks));
  SCHED_TEST_CHECK(!ShouldPromoteStarvedReadyFiber(
      10, 3, kQuantumTicks, kQuantumTicks, 4, kWaitLimitTicks));
}

// 5. Cooperative XmaKickHandshake::WaitForKick() on fibers via XmaFiberHooks.
namespace mock_fiber {

std::atomic<bool> g_on_fiber{false};
std::atomic<uint32_t> g_yield_calls{0};
std::atomic<uint32_t> g_park_calls{0};
std::atomic<uint32_t> g_coresident_fiber_runs{0};
std::atomic<uint32_t> g_wake_calls{0};
XmaKickHandshake* g_active_handshake = nullptr;
uint64_t g_pending_target = 0;

bool IsFiber() { return g_on_fiber.load(std::memory_order_acquire); }

void YieldFiber(bool park) {
  g_yield_calls.fetch_add(1, std::memory_order_relaxed);
  if (park) {
    g_park_calls.fetch_add(1, std::memory_order_relaxed);
  }
  // Simulate co-resident fiber on the same dispatch CPU making forward progress
  // each time the XMA caller yields!
  const uint32_t runs =
      g_coresident_fiber_runs.fetch_add(1, std::memory_order_acq_rel) + 1;
  // After co-resident fiber ran 3 slices, simulate the XMA decoder completing
  // the kick and calling PublishDone().
  if (runs == 3 && g_active_handshake) {
    g_active_handshake->ConsumeKick();
    g_active_handshake->CompleteConsumedKick();
  }
}

void WakeWaiters() { g_wake_calls.fetch_add(1, std::memory_order_relaxed); }

const XmaFiberHooks kMockHooks = {&IsFiber, &YieldFiber, &WakeWaiters};

}  // namespace mock_fiber

void TestCooperativeXmaWaitForKickOnFiber() {
  XmaKickHandshake hs;
  mock_fiber::g_on_fiber.store(true, std::memory_order_release);
  mock_fiber::g_yield_calls.store(0);
  mock_fiber::g_park_calls.store(0);
  mock_fiber::g_coresident_fiber_runs.store(0);
  mock_fiber::g_wake_calls.store(0);
  mock_fiber::g_active_handshake = &hs;

  SetXmaFiberHooks(&mock_fiber::kMockHooks);
  const uint64_t seq = hs.BeginKick();
  mock_fiber::g_pending_target = seq;

  uint32_t host_blocking_waits = 0;
  hs.WaitForKick(
      seq,
      [&]() {
        ++host_blocking_waits;
        return true;
      },
      []() {});

  // Fiber MUST yield cooperatively, allow co-resident fibers to run, receive
  // wake_waiters() on PublishDone(), and NEVER invoke host blocking Wait().
  SCHED_TEST_CHECK(host_blocking_waits == 0);
  SCHED_TEST_CHECK(mock_fiber::g_yield_calls.load() >= 3);
  SCHED_TEST_CHECK(mock_fiber::g_park_calls.load() >= 2);
  SCHED_TEST_CHECK(mock_fiber::g_coresident_fiber_runs.load() >= 3);
  SCHED_TEST_CHECK(mock_fiber::g_wake_calls.load() >= 1);
  SCHED_TEST_CHECK(hs.fiber_waiters() == 0);

  // Off a fiber (guest_scheduler=false), WaitForKick uses host_wait_2ms path.
  mock_fiber::g_on_fiber.store(false, std::memory_order_release);
  mock_fiber::g_yield_calls.store(0);
  const uint64_t seq2 = hs.BeginKick();
  hs.WaitForKick(
      seq2,
      [&]() {
        ++host_blocking_waits;
        if (host_blocking_waits == 2) {
          hs.ConsumeKick();
          hs.CompleteConsumedKick();
        }
        return true;
      },
      []() {});
  SCHED_TEST_CHECK(host_blocking_waits == 2);
  SCHED_TEST_CHECK(mock_fiber::g_yield_calls.load() == 0);

  SetXmaFiberHooks(nullptr);
  mock_fiber::g_active_handshake = nullptr;
}

// 6. Interruptible Delay(0) idle wait wakes immediately on signal instead of
// waiting out the full backoff duration.
void TestInterruptibleIdleWaiter() {
  InterruptibleIdleWaiter waiter;

  // (a) Pre-signaled Notify() returns true immediately without sleeping.
  waiter.Reset();
  waiter.Notify();
  {
    const auto t0 = std::chrono::steady_clock::now();
    const bool woken = waiter.WaitForMicros(50000);  // 50 ms
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    SCHED_TEST_CHECK(woken);
    SCHED_TEST_CHECK(elapsed_ms < 20);
  }

  // (b) Concurrent Notify() interrupts a long wait well before timeout.
  waiter.Reset();
  std::atomic<bool> waiter_entered{false};
  std::thread waker([&]() {
    while (!waiter_entered.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    waiter.Notify();
  });
  {
    const auto t0 = std::chrono::steady_clock::now();
    waiter_entered.store(true, std::memory_order_release);
    const bool woken = waiter.WaitForMicros(200000);  // 200 ms budget
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    SCHED_TEST_CHECK(woken);
    SCHED_TEST_CHECK(elapsed_ms < 100);
  }
  waker.join();

  // (c) No Notify() -> times out cleanly and returns false.
  waiter.Reset();
  SCHED_TEST_CHECK(!waiter.WaitForMicros(500));
  SCHED_TEST_CHECK(!waiter.WaitForMicros(0));
}

// 7. Source contracts + CMake dependency hygiene for Fix Set A.
void TestFixSetASourceContracts(const fs::path& cpp_dir) {
  const fs::path xenia = cpp_dir / "xenia/src/xenia";

  // xenia-apu CMakeLists.txt must NOT link xenia-kernel (no circular dep!).
  const std::string apu_cmake = ReadSourceText(xenia / "apu/CMakeLists.txt");
  SCHED_TEST_CHECK(apu_cmake.find("xenia-kernel") == std::string::npos);

  // guest_scheduler.cc: bounded IRQL defer without DispatchThreadsShared()
  // escape; XmaFiberHooks registered; DispatchDeferredPreempt & IdleWaitOnFiber
  // defined; RT starvation guard wired; spin_quanta default kept at 0.
  const std::string sched_cc =
      ReadSourceText(xenia / "kernel/guest_scheduler.cc");
  SCHED_TEST_CHECK(sched_cc.find("guest_scheduler_spin_quanta, 0,") !=
                   std::string::npos);
  const std::string preempt_body =
      ExtractFunctionBody(sched_cc, "static void PreemptCurrentFiber(");
  SCHED_TEST_CHECK(preempt_body.find("DispatchThreadsShared()") ==
                   std::string::npos);
  SCHED_TEST_CHECK(preempt_body.find("EvaluateIrqlPreemptDefer(") !=
                   std::string::npos);
  SCHED_TEST_CHECK(sched_cc.find("void GuestScheduler::DispatchDeferredPreempt(") !=
                   std::string::npos);
  SCHED_TEST_CHECK(sched_cc.find("bool GuestScheduler::IdleWaitOnFiber(") !=
                   std::string::npos);
  SCHED_TEST_CHECK(sched_cc.find("SetXmaFiberHooks(&kGuestSchedulerXmaFiberHooks)") !=
                   std::string::npos);
  SCHED_TEST_CHECK(sched_cc.find("SetXmaFiberHooks(nullptr)") !=
                   std::string::npos);
  const std::string dequeue_body =
      ExtractFunctionBody(sched_cc, "XThread* GuestScheduler::DequeueReady(");
  SCHED_TEST_CHECK(dequeue_body.find("ShouldPromoteStarvedReadyFiber(") !=
                   std::string::npos);
  SCHED_TEST_CHECK(dequeue_body.find("kRealtimePriorityFloor") !=
                   std::string::npos);

  // xboxkrnl_threading.cc: bounded remote spinlock yield + KfLowerIrql dispatch.
  const std::string thr_cc =
      ReadSourceText(xenia / "kernel/xboxkrnl/xboxkrnl_threading.cc");
  const std::string acq_body =
      ExtractFunctionBody(thr_cc, "uint32_t xeKeKfAcquireSpinLock(");
  SCHED_TEST_CHECK(acq_body.find("ShouldSpinLockYieldFiber(") !=
                   std::string::npos);
  const std::string lower_body =
      ExtractFunctionBody(thr_cc, "void xeKfLowerIrql(");
  SCHED_TEST_CHECK(
      lower_body.find("ShouldDispatchDeferredPreemptOnLowerIrql(") !=
      std::string::npos);
  SCHED_TEST_CHECK(lower_body.find("DispatchDeferredPreempt(") !=
                   std::string::npos);

  // a64_emitter.cc: inline kKfLowerIrql and kKfReleaseSpinLock check
  // preempt_requested and branch to slow before lowering IRQL / releasing lock.
  const std::string a64_cc =
      ReadSourceText(xenia / "cpu/backend/a64/a64_emitter.cc");
  const std::string inline_body =
      ExtractFunctionBody(a64_cc, "bool A64Emitter::TryEmitInlineHleSync(");
  const size_t lower_case =
      inline_body.find("case InlineHleSyncKind::kKfLowerIrql:");
  const size_t rel_case =
      inline_body.find("case InlineHleSyncKind::kKfReleaseSpinLock:");
  SCHED_TEST_CHECK(lower_case != std::string::npos);
  SCHED_TEST_CHECK(rel_case != std::string::npos);
  const std::string lower_block = inline_body.substr(lower_case, 700);
  const std::string rel_block = inline_body.substr(rel_case, 1100);
  SCHED_TEST_CHECK(lower_block.find("preempt_off") != std::string::npos);
  SCHED_TEST_CHECK(lower_block.find("cbnz_near(w16, slow)") !=
                   std::string::npos);
  SCHED_TEST_CHECK(rel_block.find("preempt_off") != std::string::npos);
  SCHED_TEST_CHECK(rel_block.find("cbnz_near(w16, slow)") !=
                   std::string::npos);

  // xthread.cc: Delay(0) on fiber calls IdleWaitOnFiber instead of NanoSleep.
  const std::string xthread_cc = ReadSourceText(xenia / "kernel/xthread.cc");
  const std::string delay_body =
      ExtractFunctionBody(xthread_cc, "X_STATUS XThread::Delay(");
  const size_t fiber_branch = delay_body.find("if (fiber_)");
  const size_t host_branch = delay_body.find("if (alertable)");
  SCHED_TEST_CHECK(fiber_branch != std::string::npos &&
                   host_branch != std::string::npos &&
                   fiber_branch < host_branch);
  const std::string fiber_delay =
      delay_body.substr(fiber_branch, host_branch - fiber_branch);
  SCHED_TEST_CHECK(fiber_delay.find("IdleWaitOnFiber(sleep_us)") !=
                   std::string::npos);
  SCHED_TEST_CHECK(fiber_delay.find("NanoSleep(") == std::string::npos);

  // xboxkrnl_audio_xma.cc: XMADisableContext(wait=0) never blocks; wait!=0
  // uses BlockWhileContextInUse with SpinYield.
  const std::string krnl_xma =
      ReadSourceText(xenia / "kernel/xboxkrnl/xboxkrnl_audio_xma.cc");
  const std::string disable_body =
      ExtractFunctionBody(krnl_xma, "dword_result_t XMADisableContext_entry(");
  SCHED_TEST_CHECK(disable_body.find("BlockWhileContextInUse(") !=
                   std::string::npos);
  SCHED_TEST_CHECK(disable_body.find("TryCancelPendingKicksIfDisabled(") !=
                   std::string::npos);
  const std::string block_body =
      ExtractFunctionBody(krnl_xma, "void BlockWhileContextInUse(");
  SCHED_TEST_CHECK(block_body.find("GuestScheduler::SpinYield(") !=
                   std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestIrqlPreemptDeferBounded();
  TestRemoteSpinLockYieldBound();
  TestKfLowerIrqlDeferredPreemptTruthTable();
  TestRealtimeStarvationProtection();
  TestCooperativeXmaWaitForKickOnFiber();
  TestInterruptibleIdleWaiter();
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    TestFixSetASourceContracts(fs::path(argv[1]));
  }
  std::puts("guest_scheduler_fairness_xma_test: PASS");
  return 0;
}
