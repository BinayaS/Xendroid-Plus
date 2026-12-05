/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_KERNEL_GUEST_SCHEDULER_H_
#define XENIA_KERNEL_GUEST_SCHEDULER_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <unordered_set>
#include <vector>

#if !defined(XENIA_KERNEL_GUEST_SCHEDULER_PURE_LOGIC_ONLY)
#include "xenia/base/threading.h"
#include "xenia/kernel/adpf_tid_registry.h"
#endif

namespace xe {
namespace kernel {

class KernelState;
class XObject;
class XThread;

// POSIX nice bounds for GuestScheduler background I/O worker threads.
inline constexpr int32_t kGuestIoThreadNiceMin = -20;
inline constexpr int32_t kGuestIoThreadNiceMax = 19;

// Resolves the effective nice value for GuestScheduler background I/O threads
// from |cvar_value| and an optional strict decimal |prop_override| string
// (e.g. Android debug.xendroid.guest_io_nice), clamped to [-20, 19]. Invalid
// or empty override strings fall back to the clamped cvar value.
inline int32_t ResolveGuestIoThreadNice(int32_t cvar_value,
                                        const char* prop_override) {
  auto clamp_nice = [](int64_t v) -> int32_t {
    if (v < kGuestIoThreadNiceMin) {
      return kGuestIoThreadNiceMin;
    }
    if (v > kGuestIoThreadNiceMax) {
      return kGuestIoThreadNiceMax;
    }
    return static_cast<int32_t>(v);
  };
  if (prop_override && prop_override[0] != '\0') {
    const char* p = prop_override;
    bool negative = false;
    if (*p == '-') {
      negative = true;
      ++p;
    } else if (*p == '+') {
      ++p;
    }
    if (*p >= '0' && *p <= '9') {
      int64_t parsed = 0;
      bool valid = true;
      while (*p != '\0') {
        if (*p < '0' || *p > '9') {
          valid = false;
          break;
        }
        if (parsed < 1000000) {
          parsed = parsed * 10 + (*p - '0');
        }
        ++p;
      }
      if (valid) {
        return clamp_nice(negative ? -parsed : parsed);
      }
    }
  }
  return clamp_nice(cvar_value);
}

// Pure watchdog progress/stall evaluation helpers shared by GuestScheduler
// and host unit tests. Suspends no-progress and per-CPU stall accumulation
// while the emulator is paused, guest time is held (e.g. synchronous pipeline
// compile), or initial frame-0 JIT precompilation is actively progressing,
// while preserving real deadlock detection once running normally.
struct WatchdogTickInput {
  bool is_paused = false;
  int32_t guest_time_hold_count = 0;
  bool dispatched_any = false;
  uint32_t frame_number = 0;
  uint32_t active_code_emitters = 0;
  uint64_t code_compile_epoch = 0;
};

struct WatchdogProgressState {
  uint32_t last_frame_number = 0;
  uint32_t no_progress_ticks = 0;
  bool no_progress_reported = false;
  uint64_t last_compile_epoch = 0;
};

struct WatchdogTickDecision {
  bool paused_or_held = false;
  bool suspended = false;
  bool should_report_no_progress = false;
};

inline WatchdogTickDecision EvaluateWatchdogProgress(
    WatchdogProgressState& state, const WatchdogTickInput& input,
    uint32_t no_progress_threshold) {
  WatchdogTickDecision decision{};
  decision.paused_or_held =
      input.is_paused || input.guest_time_hold_count > 0;
  const bool compile_progressed =
      input.code_compile_epoch != state.last_compile_epoch;
  state.last_compile_epoch = input.code_compile_epoch;
  const bool initial_precompiling =
      input.frame_number == 0 &&
      (!input.dispatched_any || input.active_code_emitters > 0 ||
       compile_progressed);
  decision.suspended = decision.paused_or_held || initial_precompiling;

  if (decision.suspended || input.frame_number != state.last_frame_number ||
      !input.dispatched_any) {
    state.last_frame_number = input.frame_number;
    state.no_progress_ticks = 0;
    state.no_progress_reported = false;
  } else if (++state.no_progress_ticks >= no_progress_threshold &&
             !state.no_progress_reported) {
    state.no_progress_reported = true;
    decision.should_report_no_progress = true;
  }
  return decision;
}

inline bool EvaluateWatchdogCpuStallTick(bool suspended, bool has_running,
                                         uint64_t switch_seq,
                                         uint64_t& stall_last_seq,
                                         uint32_t& stall_ticks,
                                         bool& stall_reported,
                                         uint32_t stall_threshold) {
  if (suspended || !has_running || switch_seq != stall_last_seq) {
    stall_last_seq = switch_seq;
    stall_ticks = 0;
    stall_reported = false;
    return false;
  }
  if (++stall_ticks < stall_threshold || stall_reported) {
    return false;
  }
  stall_reported = true;
  return true;
}

// Safepoints a guest at DISPATCH_LEVEL (IRQL >= 2) may decline before one is
// forced through. Bounded regardless of dispatch CPU count so a fiber stuck at
// elevated IRQL can never freeze switch_seq indefinitely.
inline constexpr uint32_t kMaxIrqlPreemptDefers = 4096;

enum class IrqlPreemptDecision : uint8_t {
  kAllowNormal = 0,
  kDefer,
  kForcePreempt,
};

inline IrqlPreemptDecision EvaluateIrqlPreemptDefer(
    bool in_user_code, uint8_t current_irql, bool shutting_down,
    uint32_t& preempt_defers_irql,
    uint32_t max_defers = kMaxIrqlPreemptDefers) noexcept {
  if (in_user_code || current_irql < 2 || shutting_down) {
    preempt_defers_irql = 0;
    return IrqlPreemptDecision::kAllowNormal;
  }
  if (++preempt_defers_irql < max_defers) {
    return IrqlPreemptDecision::kDefer;
  }
  return IrqlPreemptDecision::kForcePreempt;
}

// Remote spinlock iterations a fiber may spin before yielding cooperatively to
// break cross-CPU dependency inversions.
inline constexpr uint32_t kMaxRemoteSpinLockIters = 64;

inline bool ShouldSpinLockYieldFiber(
    bool remote_owner, bool shutting_down, uint32_t& remote_spin_iters,
    uint32_t max_remote_iters = kMaxRemoteSpinLockIters) noexcept {
  if (!remote_owner || shutting_down) {
    remote_spin_iters = 0;
    return true;
  }
  if (++remote_spin_iters >= max_remote_iters) {
    remote_spin_iters = 0;
    return true;
  }
  return false;
}

// Returns true when lowering IRQL from >= DISPATCH_LEVEL (2) to < 2 with a
// deferred preemption pending, so the fiber dispatches preemption immediately.
inline constexpr bool ShouldDispatchDeferredPreemptOnLowerIrql(
    uint8_t old_irql, uint8_t new_irql, uint8_t preempt_requested) noexcept {
  return old_irql >= 2 && new_irql < 2 && preempt_requested != 0;
}

// Anti-starvation thresholds for real-time guest priorities (>= 18), which do
// not decay in OnQuantumEnd() and remain enabled in kBackgroundReadyMask.
inline constexpr int kRealtimePriorityFloor = 18;
inline constexpr uint32_t kRealtimeStarvationQuanta = 8;
inline constexpr uint64_t kRealtimeStarvationWaitUs = 8000;

inline constexpr bool ShouldPromoteStarvedReadyFiber(
    int runner_prio, uint32_t runner_unyielded_quanta,
    uint64_t victim_waited_ticks, uint64_t quantum_ticks,
    uint32_t spin_quanta_override,
    uint64_t realtime_starvation_wait_ticks) noexcept {
  if (spin_quanta_override > 0 &&
      runner_unyielded_quanta >= spin_quanta_override &&
      victim_waited_ticks >= quantum_ticks) {
    return true;
  }
  if (runner_prio >= kRealtimePriorityFloor) {
    if (runner_unyielded_quanta >= kRealtimeStarvationQuanta &&
        victim_waited_ticks >= quantum_ticks) {
      return true;
    }
    if (realtime_starvation_wait_ticks > 0 &&
        victim_waited_ticks >= realtime_starvation_wait_ticks) {
      return true;
    }
  }
  return false;
}

// Microsecond-resolution interruptible wait primitive used by
// GuestScheduler::IdleWaitOnFiber() so Delay(0) backoff sleeps on a dispatch
// CPU wake immediately on MarkReady / WakeForSignal / WakeAll / Pause /
// Shutdown instead of stalling in an uninterruptible NanoSleep().
class InterruptibleIdleWaiter {
 public:
  void Notify() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      signaled_ = true;
    }
    cv_.notify_one();
  }

  void Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    signaled_ = false;
  }

  // Waits up to |timeout_us| microseconds or until Notify() is called.
  // Returns true if woken early by Notify(), false if timed out.
  bool WaitForMicros(uint32_t timeout_us) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (signaled_) {
      signaled_ = false;
      return true;
    }
    if (timeout_us == 0) {
      return false;
    }
    const bool woken =
        cv_.wait_for(lock, std::chrono::microseconds(timeout_us),
                     [this]() { return signaled_; });
    if (woken) {
      signaled_ = false;
    }
    return woken;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool signaled_ = false;
};

#if !defined(XENIA_KERNEL_GUEST_SCHEDULER_PURE_LOGIC_ONLY)

// Cooperative, in-kernel scheduler for guest threads.
//
// Each of the 360's 6 logical CPUs has its own dispatch host thread. Each
// guest thread runs as a host fiber pinned by its guest current_cpu to one
// dispatch thread. Fibers on different dispatch threads run truly in
// parallel, while fibers sharing one are cooperatively scheduled, switching
// at yield points (waits, delays,
// NtYieldExecution, exit) and at JIT safepoints, which test a per-context
// preempt flag raised by the watchdog on slice expiry, by a priority
// preemption or by a wake. A single lock guards every per-CPU queue and is
// never held across a fiber switch.
class GuestScheduler {
 public:
  explicit GuestScheduler(KernelState* kernel_state);
  ~GuestScheduler();

  // True if the cooperative scheduler is active (gated by the cvar).
  static bool enabled();

  // Starts the per-CPU dispatch threads the first time it is called (no-op
  // after).
  void EnsureStarted();
  void Shutdown();

  // Cooperatively parks all dispatch threads, the watchdog, and I/O workers
  // at checkpointable safepoints so XSAV can snapshot memory and fibers race-free.
  void Pause();
  void Resume();
  bool is_paused() const { return world_paused_.load(std::memory_order_acquire); }
  // Detaches and reclaims all cooperative fibers while paused for in-process restore.
  void PrepareForRestore();
  // Re-links a restored cooperative fiber into ready/suspended queues post-memory restore.
  void EnqueueRestoredThread(XThread* thread);

  // Adds |thread| to its CPU's ready queue by guest affinity and wakes that
  // CPU. Idempotent and safe to call from any host thread. A thread already
  // running, queued, blocked or suspended is left alone.
  void MarkReady(XThread* thread);

  // Returns |thread| to its CPU's ready queue once its guest suspend count has
  // dropped to zero. No-op for a thread suspended while running or queued,
  // which is not parked yet and just gets dispatched again.
  void ResumeThread(XThread* thread);

  // Re-links a ready thread into its correct priority level after a priority
  // change. No-op if not queued.
  void RequeueForPriority(XThread* thread);

  // Moves a ready thread to the CPU its guest affinity now names, which the
  // dispatch loop only does once the old CPU dequeues it.
  void MigrateForAffinity(XThread* thread);

  // Yields from a spin loop. On a fiber this hands the dispatch thread to the
  // next ready fiber, since a co-resident holder can only run if we yield.
  // Off the fiber path it yields (or briefly sleeps) the host thread.
  static void SpinYield(std::chrono::milliseconds host_sleep = {});

  // Dispatches a preemption that was deferred while running at IRQL >= 2 once
  // IRQL drops below DISPATCH_LEVEL (called from xeKfLowerIrql).
  static void DispatchDeferredPreempt(void* raw_context);

  // Interruptible microsecond backoff wait for Delay(0) on a fiber. Arms
  // cpu.parked=true under lock_ and waits on the CPU's idle waiter so
  // MarkReady / WakeForSignal / WakeAll wake this dispatch CPU immediately
  // instead of stalling in an uninterruptible NanoSleep(). Returns true if
  // woken early by new work or a signal.
  bool IdleWaitOnFiber(uint32_t sleep_us);

  // Pokes every dispatch thread with a blocked waiter so it re-polls now rather
  // than waiting out the backoff, flagging its running fiber to yield at the
  // next safepoint. Call after signaling a host primitive a cooperative wait
  // polls. Coarse, it does not track which object was signaled, and the
  // backoff remains a backstop so a missed wake only adds latency.
  void WakeAll();

  // Targeted WakeAll: pokes only the CPUs hosting a blocked waiter of
  // |object|. Untracked waits (9+ object sets) poll on the backoff cadence,
  // which remains the backstop throughout.
  void WakeForSignal(const XObject* object);

  // Whether an offloaded call may overlap the others. Set from the device, see
  // vfs::Device::supports_concurrent_io.
  enum class BlockingCallClass {
    kSerial,
    kConcurrent,
  };

  // Runs |fn|, a blocking host call such as a disc read, on an I/O worker
  // without waiting. kSerial calls share one worker, kConcurrent calls go to a
  // pool so one slow call cannot hold up the rest. Runs inline once shutdown
  // has begun.
  void PostHostCall(std::function<void()> fn, BlockingCallClass call_class);

  // True when the calling thread is a scheduler-managed fiber, so a blocking
  // host call would stall other fibers and should be offloaded instead.
  static bool CurrentThreadOffloadsBlockingCalls();

  // True inside a call posted by PostHostCall, so on a shared I/O worker
  // rather than a guest thread.
  static bool CurrentThreadIsBlockingCallWorker();

  // Dispatch thread index a guest CPU maps to, for co-residency checks.
  int DispatchCpuOf(uint8_t guest_cpu) const;
  // True when guest_scheduler_dispatch_cpus puts more than one guest CPU on a
  // dispatch thread, where threads the console runs in parallel take turns.
  static bool DispatchThreadsShared();

  // Counts a safepoint preemption forced through a deferring IRQL.
  void NoteForcedPreempt();

  // Counters for the guest_scheduler_stats report. Each returns at once while
  // it is off.
  // A fiber parked |ms| for the storage request timing model.
  void NoteDriveWait(uint64_t ms);
  enum class FileRequestEvent {
    kPended,
    kCancelled,
    // Completed inline only because a user APC routine issued it.
    kApcInline,
  };
  void NoteFileRequest(FileRequestEvent event);
  // A fiber parked |ticks| raw host ticks in KernelState::RunBlockingIo.
  void NoteBlockingIoPark(uint64_t ticks);
  // A DPC targeted at a processor ran |ticks| raw host ticks.
  void NoteTargetedDpc(uint64_t ticks);

  bool shutting_down() const { return shutting_down_.load(); }

  // Waits on a host Fence. On a fiber it polls and parks instead of blocking
  // the dispatch thread, so an unbounded wait such as a UI dialog does not
  // freeze the guest threads sharing it. The Fence must have one waiter.
  static void WaitOnFence(xe::threading::Fence& fence);

  // Opens a background-scheduling window on the background processors, as the
  // console does from its vblank DPC. Those CPUs prefer the low priority band
  // for its duration. Safe to call off a dispatch thread.
  void EnterBackgroundMode();

  // Yields the running guest fiber back to its CPU's idle fiber. Returns (on
  // the calling fiber) once the dispatcher switches back into it.
  void YieldToScheduler();

  // Cooperative yield: re-queue the current thread on its current CPU, then let
  // that CPU pick the next ready thread. |quantum_end| decays priority, for a
  // safepoint expiry or NtYieldExecution. |to_lower| lets the next dispatch
  // prefer another ready thread even if lower priority, matching real
  // NtYieldExecution, and preemption passes false to keep strict priority.
  // Returns true if another fiber ran on this CPU during the yield, so
  // NtYieldExecution can report NO_YIELD_PERFORMED like NT.
  bool YieldCurrentThread(bool quantum_end, bool to_lower = true);

  // NtYieldExecution. NT ends the quantum and switches only when another
  // thread is ready, returning NO_YIELD_PERFORMED at once otherwise, so with
  // nothing else to run on this CPU this returns false without the dispatcher
  // round trip of YieldCurrentThread(true). Titles spin on it from every CPU
  // (Crysis 3's workers), and each round trip takes lock_ four times.
  bool YieldExecution();

  // Parks the running guest fiber on its CPU's blocked list and yields. Returns
  // once the dispatcher re-readies it so the wait can re-poll. A single-object
  // wait on an epoch-bumping type is re-readied only when the epoch moves past
  // |wait_epoch|, |deadline_ms| (absolute host uptime, 0 = none) arrives, or a
  // user APC lands on an alertable waiter. Anything else re-polls every pass.
  // |interruptible| false keeps a terminate from ending the fiber at a park
  // whose waker holds a pointer into this stack.
  void BlockCurrentThread(uint64_t deadline_ms = 0, uint32_t wait_epoch = 0,
                          bool alertable = false, bool interruptible = true);

  // Marks the running guest fiber finished so its CPU can reclaim it, dropping
  // the final handle once control is back on the idle fiber. Call before the
  // final YieldToScheduler().
  void NotifyThreadExited(XThread* thread);

  // Detaches |thread| from every ready, blocked and suspended queue, and drops
  // any per-CPU pointer to it. Used by a crashed fiber detaching itself so a
  // dispatcher can't reach it again. Returns true if the thread may then be
  // freed, meaning nothing is standing on its fiber stack.
  bool ForgetThread(XThread* thread);

  // Handles a fiber-backed thread terminated from another host thread. Returns
  // true if the caller may reclaim it now, nothing will ever stand on its
  // stack again. Otherwise its dispatcher runs it to a safepoint or wait
  // resume point where it exits and is reclaimed.
  bool TerminateThread(XThread* thread);

  // Ends the calling fiber now if an external Terminate marked it, handing it
  // to the dispatcher for reclaim. Returns otherwise.
  void ExitIfTerminated();

  KernelState* kernel_state() const { return kernel_state_; }

  GuestCpuTidRegistry& cpu_tid_registry() { return cpu_tid_registry_; }
  const GuestCpuTidRegistry& cpu_tid_registry() const {
    return cpu_tid_registry_;
  }
  void TickAdpfHint(bool enabled, uint64_t frame_duration_ns) {
    adpf_session_.OnFrameTick(enabled, frame_duration_ns, cpu_tid_registry_);
  }

 private:
  // Xbox 360 logical CPU count, also the maximum number of dispatch threads.
  static constexpr int kMaxCpus = 6;
  // Re-poll cadence for waiters that resolve only by polling: ungated waits
  // and the APC check of alertable waiters. Quiet gated waiters do not tick
  // at this rate, they wake on signals, deadlines and the backstop.
  static constexpr uint64_t kPollBackoffMs = 1;
  // At least this often every epoch-gated waiter re-polls regardless of its
  // gate, so a missed epoch bump costs a latency blip, not a hang.
  static constexpr uint64_t kRepollBackstopMs = 64;
  // Backstop rescues per 5s window before the missed-wake tripwire warns.
  // Above the benign signal/park race rate, far below a real regression.
  static constexpr uint64_t kBackstopRescueWarnThreshold = 50;
  // Floor on the watchdog's wake period. Below this the wakeups cost more than
  // the preemption accuracy is worth on a mobile SoC.
  static constexpr uint64_t kMinWatchdogPeriodUs = 250;

  // Per-CPU dispatch state, each driven by its own host thread. Ready and
  // blocked fibers are intrusive FIFOs linked through
  // XThread::scheduler_links().ready_next (a thread is in at most one list).
  struct Cpu {
    // Ready fibers by priority level, ready_summary flagging the non-empty
    // levels so the highest ready priority is one bit scan away.
    XThread* ready_head[32] = {};
    XThread* ready_tail[32] = {};
    // Atomic only so YieldCurrentThread's fast path can test it without
    // taking lock_; every mutation still happens under the lock, so relaxed
    // ordering is enough. A stale zero there costs one skipped yield, which
    // the next call or the quantum watchdog picks up.
    std::atomic<uint32_t> ready_summary{0};
    // The fiber currently running on this CPU, for the preemption check.
    XThread* current_thread = nullptr;
    // Set under lock_ by a voluntary yield, so the next DequeueReady prefers
    // any other ready thread over the yielder, even a lower-priority one.
    XThread* yield_to_other = nullptr;
    XThread* blocked_head = nullptr;
    XThread* blocked_tail = nullptr;
    XThread* suspended_head = nullptr;
    XThread* suspended_tail = nullptr;
    XThread* exited_thread = nullptr;
    std::unique_ptr<xe::threading::Thread> host_thread;
    // Host thread id, for the report of where each thread runs.
    std::atomic<uint32_t> host_tid{0};
    std::unique_ptr<xe::threading::Fiber> idle_fiber;
    std::unique_ptr<xe::threading::Event> ready_event;
    InterruptibleIdleWaiter idle_waiter;
    std::atomic<bool> idle_waiting{false};
    // Hint read lock-free by WakeAll so it only wakes CPUs with a parked
    // waiter. A stale value costs a spurious wake or one backoff interval.
    std::atomic<bool> has_blocked{false};
    // Raw-tick end of the running fiber's slice, stamped by SwitchTo and
    // compared by the watchdog. Guarded by lock_.
    uint64_t quantum_deadline_tick = 0;
    // Makes RunLoop re-poll blocked waiters now instead of on the backoff
    // timer. Set by WakeAll, consumed lock-free by RunLoop.
    std::atomic<bool> repoll_now{false};
    // True while RunLoop sleeps in a ready_event wait. Wakers skip the
    // SetEvent syscall otherwise, a busy dispatch thread re-checks its queues
    // anyway. RunLoop re-checks them after setting this, so a wake that only
    // saw it false is never slept through.
    std::atomic<bool> parked{false};
    // Counts fiber dispatches on this CPU, so a yielder can tell whether
    // anything else ran before it resumed.
    std::atomic<uint64_t> switch_seq{0};
    // Raw-tick end of an open background-scheduling window, 0 if none. While
    // set, DequeueReady prefers the low priority band. Guarded by lock_.
    uint64_t background_until_tick = 0;
    // Earliest raw tick a new window may open, so the duty cycle stays put
    // however often the vblank hook fires. Guarded by lock_.
    uint64_t background_next_tick = 0;
    // Absolute host ms of the next forced full re-poll. Guarded by lock_.
    uint64_t next_force_repoll_ms = 0;
    // Absolute host ms of the next timed re-poll: the earliest gated
    // deadline, the poll cadence while ungated or alertable waiters are
    // parked, or the backstop. Written only by this CPU's dispatch thread,
    // which also reads it to size the idle sleep. 0 = due now.
    uint64_t next_timed_repoll_ms = 0;
    // Highest blocked-fiber priority, so WakeAll only preempts a runner a
    // waiter could outrank. Raised on block, recomputed by RereadyBlocked.
    // Guarded by lock_.
    int max_blocked_prio = -1;
  };

  // The dispatch thread a thread is pinned to by its guest current_cpu.
  int CpuOf(XThread* thread) const;

  // |yield_to_other| marks the thread as that CPU's yielder as it is linked.
  void EnqueueReady(XThread* thread, int cpu_index,
                    bool yield_to_other = false);
  XThread* DequeueReady(int cpu_index);
  // Highest-priority ready thread on |cpu| other than |except|, or null if
  // |except| is the only ready thread. Used to honor a voluntary yield.
  static XThread* HighestReadyExcept(const Cpu& cpu, XThread* except);
  void SwitchTo(XThread* next);
  // Lock-free test for the yield fast paths: nothing ready or due a re-poll on
  // this CPU, and no preemption or suspend owed by |self|. May be stale, see
  // YieldCurrentThread.
  bool NothingElseToRun(XThread* self) const;
  // |poked| distinguishes a wake-driven pass from a timed one, so the
  // missed-wake tripwire only counts rescues the backstop alone made.
  void RereadyBlocked(int cpu_index, bool poked = false);
  // Parks a thread whose suspend count is nonzero until Resume drops it.
  // Returns false if the count already reached zero, meaning run it instead.
  bool ParkSuspended(XThread* thread, int cpu_index);
  void RunLoop(int cpu_index);
  // Raises preempt_requested on any CPU whose running fiber outlived its
  // slice, since a dispatch thread cannot tick while it runs a fiber.
  void WatchdogLoop();
  struct BlockingCall;
  // False once shutdown has begun.
  bool EnqueueBlockingCall(BlockingCall* call, BlockingCallClass call_class);
  // Lazily starts the serial I/O worker on the first kSerial offload.
  void EnsureIoWorker();
  void IoWorkerLoop();
  // Queues a kConcurrent call, growing the pool when every worker is busy.
  bool EnqueuePoolCall(BlockingCall* call);
  // Caller holds io_pool_lock_.
  void StartPoolWorkerLocked();
  void IoPoolWorkerLoop(size_t index);
  // Runs one queued call, accumulates its counters and frees it.
  void RunBlockingCall(BlockingCall* call);
  // Unlinks |thread| from a singly-linked list (ready_next), fixing up tail.
  static void UnlinkLocked(XThread*& head, XThread*& tail, XThread* thread);
  // Appends to a singly-linked list (ready_next), fixing up tail.
  static void LinkTailLocked(XThread*& head, XThread*& tail, XThread* thread);
  // Prepends to a singly-linked list (ready_next), fixing up tail.
  static void LinkHeadLocked(XThread*& head, XThread*& tail, XThread* thread);
  // Links a thread into a CPU's ready list at its priority level, sets the
  // summary bit, and preempts the CPU's running fiber if outranked. Caller
  // holds lock_ and has set links.queued and links.cpu.
  void LinkReadyLocked(Cpu& cpu, XThread* thread, bool at_head);
  // Clears one priority bit of a CPU's ready summary. Callers hold lock_; the
  // atomic exists only for the lock-free test in YieldCurrentThread.
  static void ClearReadyLevel(Cpu& cpu, int level) {
    cpu.ready_summary.store(
        cpu.ready_summary.load(std::memory_order_relaxed) &
            ~(uint32_t(1) << level),
        std::memory_order_relaxed);
  }
  // Out-of-line so the yield fast path stays a single relaxed bool load.
  void ReportGlobalLockHazard();
  // Signals both ready_event and idle_waiter (if a Delay(0) fiber is parked
  // inside IdleWaitOnFiber) on |cpu_index|.
  void WakeCpu(int cpu_index);
  // Counts and reports one starvation promotion on |cpu_index|.
  void NoteStarvation(int cpu_index, XThread* runner, XThread* victim,
                      uint32_t spun, bool by_spin_quanta_cvar);
  // Microseconds |thread| has spent in a ready list, 0 if never stamped.
  uint64_t ready_wait_us(XThread* thread) const;

  KernelState* kernel_state_;

  // Preemption timeslice in raw host ticks, calibrated once in EnsureStarted.
  uint64_t quantum_ticks_ = 0;
  // Wait threshold (8 ms in raw host ticks) for promoting starved ready fibers
  // behind real-time (prio >= 18) fibers.
  uint64_t realtime_starvation_wait_ticks_ = 0;
  // Length of a background-scheduling window, in raw host ticks.
  uint64_t background_ticks_ = 0;
  // Minimum spacing between windows, in raw host ticks.
  uint64_t background_period_ticks_ = 0;
  std::unique_ptr<xe::threading::Thread> watchdog_thread_;
  std::unique_ptr<xe::threading::Event> watchdog_event_;
  // No-progress detection. The stall detector above only catches a CPU that
  // stops switching fibers; the other wedge mode has every CPU rotating
  // healthily while the guest presents no frames, because the fibers are all
  // waiting on something none of them will produce. Triggered off the present
  // counter, it dumps what every CPU is running or waiting on.
  static constexpr uint32_t kNoProgressReportTicks = 2000;  // ~2 s
  WatchdogProgressState watchdog_progress_{};
  void ReportNoProgress();
  WatchdogTickInput SampleWatchdogInput() const;
  bool IsPausedOrInitialPrecompiling() const;

  // Watchdog-only stall detection state, touched under lock_.
  static constexpr uint32_t kStallReportTicks = 2000;  // ~2 s at a 1 ms period
  uint64_t stall_last_seq_[kMaxCpus] = {};
  uint32_t stall_ticks_[kMaxCpus] = {};
  bool stall_reported_[kMaxCpus] = {};

  // Guards every CPU's ready and blocked lists. Never held across a fiber
  // switch.
  std::mutex lock_;
  Cpu cpus_[kMaxCpus];

  // A fiber yielding while it holds the recursive global lock lets a
  // co-resident fiber re-enter it, silently breaking mutual exclusion. Each
  // distinct yield stack is logged once, then the check goes cold.
  std::atomic<bool> global_lock_hazard_saturated_{false};
  std::mutex global_lock_hazard_mutex_;
  std::unordered_set<uint64_t> global_lock_hazard_stacks_;

  std::atomic<bool> started_{false};
  std::atomic<bool> shutting_down_{false};
  // Set once Shutdown has joined the dispatch threads and reclaimed every
  // leftover fiber. TerminateThread then frees threads directly.
  std::atomic<bool> stopped_{false};
  // Cooperative stop-the-world pause state for XSAV / Emulator::Pause.
  std::atomic<bool> world_paused_{false};
  std::atomic<bool> stop_world_requested_{false};
  std::atomic<bool> watchdog_paused_{false};
  std::atomic<bool> io_paused_{false};
  std::atomic<uint32_t> pause_parked_count_{0};
  std::atomic<bool> io_worker_busy_{false};
  std::atomic<bool> io_worker_parked_{false};
  bool watchdog_in_pause_{false};
  std::atomic<size_t> io_pool_parked_{0};
  std::mutex pause_mutex_;
  std::condition_variable pause_cv_;
  bool HasUncheckpointableOnCpuLocked(int cpu_index) const;
  // Until something has been dispatched, idle CPUs poll slowly instead of
  // sleeping so a title that never starts can be reported.
  std::atomic<bool> dispatched_any_{false};
  std::atomic<bool> never_dispatched_warned_{false};

  // Heap-owned, deleted by the worker after running.
  struct BlockingCall {
    std::function<void()> fn;
    // Raw host ticks when queued, for the I/O wait-time counter.
    uint64_t queued_ns = 0;
  };
  // Cheap counters for the costs this scheduler adds on a mobile SoC: how
  // often parked waiters force a dispatch CPU awake, and how long offloaded
  // blocking calls queue behind an I/O worker. Reported by
  // ReportStatsIfDue when guest_scheduler_stats is set.
  struct Stats {
    std::atomic<uint64_t> repolls{0};          // RereadyBlocked passes
    std::atomic<uint64_t> rereadied{0};        // waiters actually re-readied
    std::atomic<uint64_t> backstop_rescues{0};  // wakes the backstop covered
    std::atomic<uint64_t> idle_wakes{0};       // timed wakes of a parked CPU
    std::atomic<uint64_t> switches{0};         // fiber dispatches
    std::atomic<uint64_t> forced_preempts{0};  // IRQL defers escaped
    std::atomic<uint64_t> yield_downs{0};      // yields that ran a lower prio
    // Of those, the ones the starvation escape hatch forced.
    std::atomic<uint64_t> starvation_yields{0};
    std::atomic<uint64_t> background_windows{0};  // vblanks that opened one
    std::atomic<uint64_t> background_picks{0};    // dispatches the mask steered
    // Ready-list wait before dispatch, the direct measure of priority
    // inversion. Only accumulated while guest_scheduler_stats is set.
    std::atomic<uint64_t> ready_wait_ticks{0};
    std::atomic<uint64_t> ready_wait_count{0};
    std::atomic<uint64_t> ready_wait_max_ticks{0};
    std::atomic<uint64_t> io_calls{0};
    std::atomic<uint64_t> io_queue_ns{0};  // time queued before the worker ran
    std::atomic<uint64_t> io_run_ns{0};    // time inside the blocking call
    std::atomic<uint64_t> io_queue_max_ns{0};
    // Most pool workers inside a call at once. Queue wait cannot show this.
    // An idle worker takes a call immediately, so it stays low either way.
    std::atomic<uint64_t> io_peak_inflight{0};
    // Waits the storage request timing model added, in host ms.
    std::atomic<uint64_t> drive_waits{0};
    std::atomic<uint64_t> drive_wait_ms{0};
    std::atomic<uint64_t> drive_wait_max_ms{0};
    std::atomic<uint64_t> file_pended{0};
    std::atomic<uint64_t> file_cancelled{0};
    std::atomic<uint64_t> file_apc_inline{0};
    // How long a fiber stays parked in RunBlockingIo: the queue and the call
    // above, plus the wake back onto its dispatch thread.
    std::atomic<uint64_t> io_parks{0};
    std::atomic<uint64_t> io_park_ticks{0};
    std::atomic<uint64_t> io_park_max_ticks{0};
    // Without a bound on the IRQL defer, a long DPC holds its CPU this long.
    std::atomic<uint64_t> targeted_dpcs{0};
    std::atomic<uint64_t> targeted_dpc_max_ticks{0};
  };
  Stats stats_;
  uint64_t stats_last_report_ms_ = 0;
  // Missed-wake tripwire window, guarded by lock_.
  uint64_t backstop_rescue_window_ms_ = 0;
  uint64_t backstop_rescue_count_ = 0;
  uint32_t backstop_rescue_tid_ = 0;
  uint32_t backstop_rescue_handle_ = 0;
  // Calibrated in EnsureStarted, used to render the raw-tick I/O counters.
  double ticks_per_us_ = 0.0;
  void ReportStatsIfDue();

  std::once_flag io_once_;
  std::atomic<bool> io_started_{false};
  std::mutex io_lock_;
  std::queue<BlockingCall*> io_queue_;
  std::unique_ptr<xe::threading::Thread> io_thread_;
  std::unique_ptr<xe::threading::Event> io_event_;

  // Pool for the calls a device lets overlap, grown on demand. The workers
  // sit blocked in a host read, so the bound is not a host core count.
  static constexpr size_t kMaxIoPoolThreads = 4;
  std::mutex io_pool_lock_;
  std::condition_variable io_pool_cv_;
  std::queue<BlockingCall*> io_pool_queue_;
  std::vector<std::unique_ptr<xe::threading::Thread>> io_pool_threads_;
  // Pool workers currently inside a call, under io_pool_lock_.
  size_t io_pool_busy_ = 0;
  // Mirrors io_pool_threads_.size() so the stats report skips io_pool_lock_.
  std::atomic<size_t> io_pool_size_{0};

  // Host thread ids of the I/O workers, and the CPU time each thread had used
  // at the last report (dispatch threads, then the serial worker, then the
  // pool), for the report of where each thread runs.
  std::atomic<uint32_t> io_thread_tid_{0};
  std::atomic<uint32_t> io_pool_tids_[kMaxIoPoolThreads]{};
  uint64_t stats_thread_cpu_ticks_[kMaxCpus + 1 + kMaxIoPoolThreads] = {};
  void ReportThreadPlacement(uint64_t interval_ms);

  GuestCpuTidRegistry cpu_tid_registry_;
  CpuPerformanceHintSession adpf_session_;
};

#endif  // !defined(XENIA_KERNEL_GUEST_SCHEDULER_PURE_LOGIC_ONLY)

}  // namespace kernel
}  // namespace xe

#endif  // XENIA_KERNEL_GUEST_SCHEDULER_H_
