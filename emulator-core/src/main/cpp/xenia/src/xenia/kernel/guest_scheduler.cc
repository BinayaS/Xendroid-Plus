/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/guest_scheduler.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if XE_PLATFORM_LINUX
#include <sys/resource.h>
#include <unistd.h>
#include <cerrno>
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "xenia/apu/xma_context_atomic.h"
#include "xenia/base/android_cpu_topology.h"
#include "xenia/base/assert.h"
#include "xenia/base/clock.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/mutex.h"
#include "xenia/cpu/backend/backend.h"
#include "xenia/cpu/backend/code_cache.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/stack_walker.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_flags.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xobject.h"
#include "xenia/kernel/xthread.h"

DEFINE_uint32(
    guest_scheduler_spin_quanta, 0,
    "HACK, off by default. Run a starved lower-priority thread once the fiber "
    "ahead of it has burned this many whole timeslices without ever waiting "
    "or yielding. The console has no such rule and starves the same case, so "
    "this trades correct priority order for progress in a title that would "
    "otherwise wedge. Prefer finding the real cause.",
    "Kernel");

DEFINE_bool(
    guest_scheduler_stats, false,
    "Log guest scheduler counters once a second: blocked-waiter re-poll rate, "
    "fiber switches, yields, how long offloaded blocking calls queue and run, "
    "file request and storage timing waits, and the host core and load of "
    "each scheduler thread.",
    "Kernel");
DEFINE_uint32(
    guest_scheduler_io_pool_threads, 4,
    "Most I/O pool workers, 1-4, for the storage reads that may overlap. A "
    "diagnostic for comparing a single worker with the default.",
    "Kernel");
DEFINE_uint32(
    guest_scheduler_dispatch_cpus, 6,
    "Dispatch threads the cooperative scheduler runs guest threads on, 1-6: "
    "guest CPU n runs on thread n modulo this. Fewer serialize the guest "
    "threads of different CPUs - a diagnostic for races that need truly "
    "parallel threads.",
    "Kernel");
DEFINE_uint32(
    guest_yield_sleep_us, 0,
    "Experimental: once a guest thread has called NtYieldExecution with "
    "nothing else to run on its CPU 256 times in a row, each within 10 us of "
    "the last (a spin-wait), sleep its dispatch thread this many microseconds "
    "per further call instead of returning at once, giving the host core "
    "back. Delays the spinner's reaction to new work by up to as much. 0 - "
    "off. Read at run time (debug.xendroid.yield_sleep_us on Android).",
    "Kernel");
DEFINE_int32(
    guest_io_thread_nice, 0,
    "POSIX nice priority [-20, 19] applied to GuestScheduler background I/O "
    "worker threads. Default 0 (promoted after Wave 7 Onda 2 ABBA validation); "
    "set 10 to restore legacy low-priority background I/O. Overridable on "
    "Android via debug.xendroid.guest_io_nice (read once and cached).",
    "Kernel");

namespace xe {
namespace kernel {

// Logical CPU index of the host thread currently executing, or -1 on any
// non-dispatch thread. Set by each CPU's RunLoop.
static thread_local int t_current_cpu = -1;

// Set while a shared I/O worker is inside a queued call, so code reached from
// it can tell it is not on a guest thread.
static thread_local bool t_in_blocking_call = false;

namespace {

// Keeps background Guest I/O* threads at nice +10 and marks them
// PreferPowerEfficiency (Android API 35+) so they do not compete with audio
// or guest simulation threads for big cores.
class GuestIoPowerHintManager {
 public:
  static GuestIoPowerHintManager& Instance() {
    static GuestIoPowerHintManager mgr;
    return mgr;
  }

  void RegisterTid(int32_t tid) {
    registry_.RegisterTid(tid);
    session_.SyncThreads(true, registry_);
  }

  void UnregisterTid(int32_t tid) {
    registry_.UnregisterTid(tid);
    session_.SyncThreads(true, registry_);
  }

  void Shutdown() {
    session_.Shutdown();
    registry_.Clear();
  }

 private:
  GuestCpuTidRegistry registry_;
  BackgroundPowerHintSession session_;
};

struct ScopedGuestIoThread {
  explicit ScopedGuestIoThread(int32_t tid) : tid_(tid) {
    GuestIoPowerHintManager::Instance().RegisterTid(tid_);
  }
  ~ScopedGuestIoThread() {
    GuestIoPowerHintManager::Instance().UnregisterTid(tid_);
  }
  ScopedGuestIoThread(const ScopedGuestIoThread&) = delete;
  ScopedGuestIoThread& operator=(const ScopedGuestIoThread&) = delete;

 private:
  int32_t tid_;
};

const char* GetCachedGuestIoNiceOverrideProp() {
#if defined(__ANDROID__)
  static const std::string cached_prop = []() -> std::string {
    char prop_val[PROP_VALUE_MAX] = {};
    if (__system_property_get("debug.xendroid.guest_io_nice", prop_val) > 0) {
      return std::string(prop_val);
    }
    return {};
  }();
  return cached_prop.empty() ? nullptr : cached_prop.c_str();
#else
  return nullptr;
#endif
}

void ApplyBackgroundIoPriority(const char* what) {
#if XE_PLATFORM_LINUX
  static constexpr int kIoNice = 10;
  const int io_nice = ResolveGuestIoThreadNice(
      cvars::guest_io_thread_nice, GetCachedGuestIoNiceOverrideProp());
  errno = 0;
  const int res = (io_nice == kIoNice) ? setpriority(PRIO_PROCESS, 0, kIoNice)
                                       : setpriority(PRIO_PROCESS, 0, io_nice);
  if (res != 0) {
    static std::atomic<bool> failed_once{false};
    bool expected = false;
    if (failed_once.compare_exchange_strong(expected, true)) {
      XELOGW("{}: setpriority({}) failed: errno {} ({})", what, io_nice, errno,
             std::strerror(errno));
    }
    return;
  }
  static std::atomic<bool> logged_once{false};
  bool expected = false;
  if (logged_once.compare_exchange_strong(expected, true)) {
    XELOGI("{}: nice set to {}", what, getpriority(PRIO_PROCESS, 0));
  }
#else
  (void)what;
#endif
}

}  // namespace

// Raises |target| to |value| if larger. A racing stats reset drops one sample.
static void AccumulateMax(std::atomic<uint64_t>& target, uint64_t value) {
  uint64_t prev = target.load(std::memory_order_relaxed);
  while (value > prev && !target.compare_exchange_weak(
                             prev, value, std::memory_order_relaxed)) {
  }
}

// Off a dispatch thread there is no CPU to index, so the caller must bail.
static bool OnDispatchThread(const char* what) {
  if (t_current_cpu >= 0) {
    return true;
  }
  XELOGW("GuestScheduler: {} called off a dispatch thread, ignoring", what);
  return false;
}

// Clamps a thread's priority to the ready-queue index range [0, 31].
static int ClampPriority(int32_t priority) {
  return priority < 0 ? 0 : (priority > 31 ? 31 : priority);
}

// How long |thread| has sat in a ready list, in us, 0 if never stamped.
uint64_t GuestScheduler::ready_wait_us(XThread* thread) const {
  uint64_t since = thread->scheduler_links().ready_since_tick;
  if (!since || ticks_per_us_ <= 0.0) {
    return 0;
  }
  return uint64_t((Clock::host_tick_count_raw() - since) / ticks_per_us_);
}

// Counts one starvation promotion, naming the pair the first time per runner.
void GuestScheduler::NoteStarvation(int cpu_index, XThread* runner,
                                    XThread* victim, uint32_t spun,
                                    bool by_spin_quanta_cvar) {
  stats_.starvation_yields.fetch_add(1, std::memory_order_relaxed);
  stats_.yield_downs.fetch_add(1, std::memory_order_relaxed);
  auto& links = runner->scheduler_links();
  if (links.starved_out_logged) {
    return;
  }
  links.starved_out_logged = true;
  // A safepoint yield records the pc, so last_safepoint_pc names the loop the
  // runner is stuck in when log_safepoint_pc is on.
  auto* context = runner->thread_state()->context();
  if (by_spin_quanta_cvar) {
    XELOGW(
        "GuestScheduler: guest_scheduler_spin_quanta broke priority order on "
        "CPU {}: ran tid={:08X} '{}' prio={} after {} us ready, ahead of "
        "tid={:08X} '{}' prio={} which held the CPU {} slices without waiting "
        "or yielding at last_safepoint={:08X} lr={:08X}. The console would not "
        "have run it. Once per thread, see the stats counter for the rate.",
        cpu_index, victim->thread_id(), victim->thread_name(),
        victim->scheduler_links().queued_prio, ready_wait_us(victim),
        runner->thread_id(), runner->thread_name(), links.queued_prio, spun,
        uint32_t(context->last_safepoint_pc), uint32_t(context->lr));
  } else {
    XELOGI(
        "GuestScheduler: real-time starvation guard on CPU {}: promoted "
        "tid={:08X} '{}' prio={} after {} us ready ahead of prio={} tid={:08X} "
        "'{}' (unyielded_quanta={}, last_safepoint={:08X}, lr={:08X})",
        cpu_index, victim->thread_id(), victim->thread_name(),
        victim->scheduler_links().queued_prio, ready_wait_us(victim),
        links.queued_prio, runner->thread_id(), runner->thread_name(), spun,
        uint32_t(context->last_safepoint_pc), uint32_t(context->lr));
  }
}

// Priority levels selectable during a background-scheduling window, verbatim
// from the console. Admits 0-9 and locks out 10-17, and also clears 19, 22, 25
// and 28 for reasons nobody has characterised - kept as-is rather than
// tidied.
static constexpr uint32_t kBackgroundReadyMask = 0xEDB403FFu;
// Window length. The console arms its decrementer for 50000 ticks, which at
// the Xenon timebase of 49.875 MHz is almost exactly 1 ms.
static constexpr uint32_t kBackgroundWindowUs = 1002;
// Floor on the spacing between windows, just under a frame so a real vblank is
// never skipped. Our vblank hook runs free with the refresh cap off.
static constexpr uint32_t kBackgroundPeriodUs = 16000;

// Consumes the head-requeue request left by a preemption or a re-poll wake.
static bool TakeHeadRequeue(XThread::SchedulerLinks& links) {
  bool at_head = links.preempted || links.repoll_preempt;
  links.preempted = false;
  links.repoll_preempt = false;
  return at_head;
}

// Reporting threshold for the lock case.
static constexpr uint32_t kLockPreemptDeferReport = 65536;

// Cooperative XMA fiber hooks registered with xenia-apu so XmaContext never
// blocks a dispatch thread and xenia-apu needs no link dependency on
// xenia-kernel.
static std::mutex g_xma_wake_mutex;
static GuestScheduler* g_xma_wake_scheduler = nullptr;

static bool XmaIsOnCooperativeFiber() {
  return XThread::GetCurrentFiberThread() != nullptr;
}

static void XmaYieldCooperativeFiber(bool park) {
  GuestScheduler::SpinYield(park ? std::chrono::milliseconds(1)
                                 : std::chrono::milliseconds(0));
}

static void XmaWakeCooperativeWaiters() {
  std::lock_guard<std::mutex> lock(g_xma_wake_mutex);
  if (g_xma_wake_scheduler) {
    g_xma_wake_scheduler->WakeAll();
  }
}

static const xe::apu::XmaFiberHooks kGuestSchedulerXmaFiberHooks = {
    &XmaIsOnCooperativeFiber,
    &XmaYieldCooperativeFiber,
    &XmaWakeCooperativeWaiters,
};

// The IRQL a watchdog report shows for a running thread, read from its KPCR
// unless it runs user code, where r13 is not the KPCR.
static std::string WatchdogIrql(XThread* thread) {
  if (thread->user_mode() && thread->user_mode()->in_user_code) {
    return "user";
  }
  auto* context = thread->thread_state()->context();
  auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
  return std::to_string(uint32_t(kpcr->current_irql));
}

// JIT safepoint handler. The cold path cleared the flag, so the deferred
// cases re-set it to retry at the next safepoint.
static void PreemptCurrentFiber(void* /*raw_context*/) {
  XThread* self = XThread::GetCurrentFiberThread();
  if (!self) {
    return;
  }
  XThread::ScopedCheckpointYield yield_scope(
      self, XThread::CheckpointYieldKind::kPreemptOrSpinYield,
      XThread::CheckpointWaitReturnKind::kVoid);
  auto* context = self->thread_state()->context();
  auto& links = self->scheduler_links();
  // A co-resident fiber would re-enter the recursive lock on this host thread
  // and silently break mutual exclusion, which is why the switch waits. Report
  // a fiber stuck here instead - it means guest code is spinning under the
  // global lock, which the lock's own holder has to resolve.
  if (xe::global_critical_region::is_held_by_current_thread()) {
    context->preempt_requested = 1;
    if (++links.preempt_defers_lock == kLockPreemptDeferReport) {
      XELOGW(
          "GuestScheduler: fiber tid={:08X} '{}' has declined {} preemptions "
          "holding the global critical region; co-resident fibers cannot run",
          self->thread_id(), self->thread_name(), kLockPreemptDeferReport);
    }
    return;
  }
  links.preempt_defers_lock = 0;
  // At DISPATCH_LEVEL the console defers a switch, for the quantum or a readied
  // thread alike, until IRQL drops below DISPATCH_LEVEL. A DPC runs to
  // completion before anything else on its processor. Host teardown has no
  // console counterpart and doesn't wait.
  auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
  // User code runs at PASSIVE_LEVEL and its r13 is not the KPCR.
  const bool in_user_code =
      self->user_mode() && self->user_mode()->in_user_code;
  const bool shutting_down =
      self->kernel_state()->guest_scheduler()->shutting_down();
  const IrqlPreemptDecision irql_decision = EvaluateIrqlPreemptDefer(
      in_user_code, kpcr->current_irql, shutting_down,
      links.preempt_defers_irql);
  bool forced_at_irql = false;
  if (irql_decision == IrqlPreemptDecision::kDefer) {
    context->preempt_requested = 1;
    return;
  }
  if (irql_decision == IrqlPreemptDecision::kForcePreempt) {
    forced_at_irql = true;
    self->kernel_state()->guest_scheduler()->NoteForcedPreempt();
    if (!links.forced_preempt_logged) {
      links.forced_preempt_logged = true;
      XELOGW(
          "GuestScheduler: forcing preemption of tid={:08X} '{}' at IRQL {} "
          "after {} declined safepoints (first time for this thread)",
          self->thread_id(), self->thread_name(), uint32_t(kpcr->current_irql),
          links.preempt_defers_irql);
    }
  }
  links.preempt_defers_irql = 0;
  // Where the console would interrupt user code, saving its CR in the trap
  // frame, which code running meanwhile may change.
  if (in_user_code) {
    self->SaveInterruptedUserCr();
  }
  // Involuntary quantum end, so no yield to a lower-priority thread - except
  // on the forced path, where the point is to reach a holder the strict
  // priority order would keep queued behind this one.
  self->kernel_state()->guest_scheduler()->YieldCurrentThread(true,
                                                              forced_at_irql);
  if (in_user_code) {
    self->RestoreInterruptedUserCr();
  }
}

void GuestScheduler::DispatchDeferredPreempt(void* /*raw_context*/) {
  XThread* self = XThread::GetCurrentFiberThread();
  if (!self) {
    return;
  }
  auto* context = self->thread_state()->context();
  if (xe::global_critical_region::is_held_by_current_thread()) {
    context->preempt_requested = 1;
    return;
  }
  auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
  const bool in_user_code =
      self->user_mode() && self->user_mode()->in_user_code;
  if (!in_user_code && kpcr->current_irql >= 2) {
    context->preempt_requested = 1;
    return;
  }
  self->scheduler_links().preempt_defers_irql = 0;
  // Uncheckpointable because xeKfLowerIrql may be reached from C++ kernel
  // helpers (e.g. xeKeKfReleaseSpinLock) with live host stack frames.
  XThread::ScopedUncheckpointableYield unckpt(self);
  self->kernel_state()->guest_scheduler()->YieldCurrentThread(true, false);
}

// Spin-backoff hook. A collapsed guest spin-wait calls this instead of
// burning its dispatch CPU: the producer it waits on may be a fiber queued
// behind the caller on this same thread, which only a yield can let run. A
// plain voluntary yield, not a quantum end, so a preempted-at-head fiber
// keeps its slice semantics.
static bool SpinBackoffYieldFiber(void* /*raw_context*/) {
  XThread* self = XThread::GetCurrentFiberThread();
  if (!self) {
    // Guest code on a non-fiber thread (interpreter, early init).
    for (uint32_t n = 0; n < 8; ++n) {
#if XE_ARCH_ARM64
      __asm__ __volatile__("isb sy" ::: "memory");
#endif
    }
    return false;
  }
  XThread::ScopedCheckpointYield yield_scope(
      self, XThread::CheckpointYieldKind::kPreemptOrSpinYield,
      XThread::CheckpointWaitReturnKind::kVoid);
  return self->kernel_state()->guest_scheduler()->YieldCurrentThread(false);
}

// Raw host ticks per us for the watchdog's deadline math, 0 if unusable.
static double CalibrateTicksPerUs() {
  // Median of three short samples. A single busy-spin sample can be stretched
  // by a migration between big and little cores or a DVFS transition mid-loop,
  // and the accept range below is far too wide to catch a merely skewed one.
  double samples[3] = {};
  for (double& sample : samples) {
    uint64_t qpc_freq = Clock::host_tick_frequency_platform();
    uint64_t qpc0 = Clock::host_tick_count_platform();
    uint64_t tsc0 = Clock::host_tick_count_raw();
    uint64_t qpc_end = qpc0 + qpc_freq / 2000;  // ~0.5 ms
    while (Clock::host_tick_count_platform() < qpc_end) {
    }
    uint64_t qpc1 = Clock::host_tick_count_platform();
    uint64_t tsc1 = Clock::host_tick_count_raw();
    double secs = qpc1 > qpc0 ? double(qpc1 - qpc0) / double(qpc_freq) : 0.0;
    sample = secs > 0.0 ? double(tsc1 - tsc0) / (secs * 1e6) : 0.0;
  }
  if (samples[0] > samples[1]) {
    std::swap(samples[0], samples[1]);
  }
  if (samples[1] > samples[2]) {
    std::swap(samples[1], samples[2]);
  }
  if (samples[0] > samples[1]) {
    std::swap(samples[0], samples[1]);
  }
  double per_us = samples[1];
  // Spans an x86 TSC at 1-6 GHz and an ARM64 generic timer at 1-100 MHz.
  if (per_us < 0.5 || per_us > 100000.0) {
    return 0.0;
  }
  return per_us;
}

GuestScheduler::GuestScheduler(KernelState* kernel_state)
    : kernel_state_(kernel_state) {}

GuestScheduler::~GuestScheduler() { Shutdown(); }

bool GuestScheduler::enabled() { return cvars::guest_scheduler; }

bool GuestScheduler::DispatchThreadsShared() {
  return cvars::guest_scheduler_dispatch_cpus < uint32_t(kMaxCpus);
}

void GuestScheduler::NoteForcedPreempt() {
  stats_.forced_preempts.fetch_add(1, std::memory_order_relaxed);
}

void GuestScheduler::NoteDriveWait(uint64_t ms) {
  if (!cvars::guest_scheduler_stats) {
    return;
  }
  stats_.drive_waits.fetch_add(1, std::memory_order_relaxed);
  stats_.drive_wait_ms.fetch_add(ms, std::memory_order_relaxed);
  AccumulateMax(stats_.drive_wait_max_ms, ms);
}

void GuestScheduler::NoteFileRequest(FileRequestEvent event) {
  if (!cvars::guest_scheduler_stats) {
    return;
  }
  switch (event) {
    case FileRequestEvent::kPended:
      stats_.file_pended.fetch_add(1, std::memory_order_relaxed);
      break;
    case FileRequestEvent::kCancelled:
      stats_.file_cancelled.fetch_add(1, std::memory_order_relaxed);
      break;
    case FileRequestEvent::kApcInline:
      stats_.file_apc_inline.fetch_add(1, std::memory_order_relaxed);
      break;
  }
}

void GuestScheduler::NoteBlockingIoPark(uint64_t ticks) {
  if (!cvars::guest_scheduler_stats) {
    return;
  }
  stats_.io_parks.fetch_add(1, std::memory_order_relaxed);
  stats_.io_park_ticks.fetch_add(ticks, std::memory_order_relaxed);
  AccumulateMax(stats_.io_park_max_ticks, ticks);
}

void GuestScheduler::NoteTargetedDpc(uint64_t ticks) {
  if (!cvars::guest_scheduler_stats) {
    return;
  }
  stats_.targeted_dpcs.fetch_add(1, std::memory_order_relaxed);
  AccumulateMax(stats_.targeted_dpc_max_ticks, ticks);
}

int GuestScheduler::DispatchCpuOf(uint8_t guest_cpu) const {
  // Wrap rather than fold to 0: an out-of-range guest CPU is already unusual,
  // and folding every one of them onto CPU 0 stacks them on the dispatch
  // thread the main thread already uses.
  const int dispatch_cpus = int(std::min(
      std::max(cvars::guest_scheduler_dispatch_cpus, uint32_t(1)),
      uint32_t(kMaxCpus)));
  return guest_cpu % dispatch_cpus;
}

int GuestScheduler::CpuOf(XThread* thread) const {
  return DispatchCpuOf(thread->guest_object<X_KTHREAD>()->current_cpu);
}

void GuestScheduler::EnsureStarted() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true)) {
    return;
  }
  xe::cpu::backend::preempt_yield_handler = &PreemptCurrentFiber;
  xe::cpu::backend::spin_backoff_yield_handler = &SpinBackoffYieldFiber;
  {
    std::lock_guard<std::mutex> lock(g_xma_wake_mutex);
    g_xma_wake_scheduler = this;
  }
  xe::apu::SetXmaFiberHooks(&kGuestSchedulerXmaFiberHooks);
  // Not in the ctor, which runs before per-title cvar overrides are applied.
  double ticks_per_us = CalibrateTicksPerUs();
  ticks_per_us_ = ticks_per_us;
  quantum_ticks_ =
      static_cast<uint64_t>(ticks_per_us * cvars::guest_scheduler_quantum_us);
  realtime_starvation_wait_ticks_ =
      static_cast<uint64_t>(ticks_per_us * kRealtimeStarvationWaitUs);
  background_ticks_ = static_cast<uint64_t>(ticks_per_us * kBackgroundWindowUs);
  background_period_ticks_ =
      static_cast<uint64_t>(ticks_per_us * kBackgroundPeriodUs);
  if (quantum_ticks_) {
    XELOGI("GuestScheduler: preemption slice = {} us ({} ticks)",
           uint32_t(cvars::guest_scheduler_quantum_us), quantum_ticks_);
  } else {
    // Priority and wake preemption still work, they raise the flag directly.
    XELOGW(
        "GuestScheduler: no timeslice preemption ({}), a fiber that never "
        "yields or waits can hog its CPU",
        ticks_per_us > 0.0 ? "guest_scheduler_quantum_us is 0"
                           : "host tick counter did not calibrate");
  }

  for (int i = 0; i < kMaxCpus; ++i) {
    cpus_[i].ready_event = xe::threading::Event::CreateAutoResetEvent(false);
  }
  if (quantum_ticks_) {
    watchdog_event_ = xe::threading::Event::CreateAutoResetEvent(false);
    xe::threading::Thread::CreationParameters params;
    watchdog_thread_ =
        xe::threading::Thread::Create(params, [this]() { WatchdogLoop(); });
    watchdog_thread_->set_name("Guest Scheduler Watchdog");
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    xe::threading::Thread::CreationParameters params;
    cpus_[i].host_thread =
        xe::threading::Thread::Create(params, [this, i]() { RunLoop(i); });
    cpus_[i].host_thread->set_name(std::string("Guest CPU ") +
                                   std::to_string(i));
  }
}

void GuestScheduler::Shutdown() {
  adpf_session_.Shutdown();
  if (!started_.load() && !io_started_.load()) {
    cpu_tid_registry_.Clear();
    return;
  }
  if (stopped_.load()) {
    return;
  }
  shutting_down_.store(true);
  xe::apu::SetXmaFiberHooks(nullptr);
  {
    std::lock_guard<std::mutex> lock(g_xma_wake_mutex);
    if (g_xma_wake_scheduler == this) {
      g_xma_wake_scheduler = nullptr;
    }
  }
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    stop_world_requested_.store(false, std::memory_order_release);
    watchdog_paused_.store(false, std::memory_order_release);
    io_paused_.store(false, std::memory_order_release);
    world_paused_.store(false, std::memory_order_release);
  }
  pause_cv_.notify_all();
  for (int i = 0; i < kMaxCpus; ++i) {
    WakeCpu(i);
  }
  if (io_event_) {
    io_event_->Set();
  }
  {
    // shutting_down_ is not set under this lock, so notify through it. A bare
    // notify can land in the window before a worker parks.
    std::lock_guard<std::mutex> lock(io_pool_lock_);
    io_pool_cv_.notify_all();
  }
  if (watchdog_event_) {
    watchdog_event_->Set();
  }
  for (Cpu& cpu : cpus_) {
    if (!cpu.host_thread) {
      continue;
    }
    // Join before reset(), which only closes the handle. A spinning fiber
    // only leaves via the preempt flag, so keep raising it until the loop
    // drains.
    int waited_ms = 0;
    while (xe::threading::Wait(cpu.host_thread.get(), false,
                               std::chrono::milliseconds(50)) ==
           xe::threading::WaitResult::kTimeout) {
      {
        std::lock_guard<std::mutex> lock(lock_);
        for (int i = 0; i < kMaxCpus; ++i) {
          if (XThread* running = cpus_[i].current_thread) {
            running->thread_state()->context()->preempt_requested = 1;
          }
        }
      }
      for (int i = 0; i < kMaxCpus; ++i) {
        WakeCpu(i);
      }
      waited_ms += 50;
      if (waited_ms % 2000 == 0) {
        XELOGW(
            "GuestScheduler: shutdown has waited {} ms for a dispatch thread, "
            "its fiber is not reaching a safepoint",
            waited_ms);
      }
    }
    cpu.host_thread.reset();
  }
  if (watchdog_thread_) {
    xe::threading::Wait(watchdog_thread_.get(), false);
    watchdog_thread_.reset();
  }
  // Waits out a racing EnsureIoWorker and stops later ones starting a worker.
  std::call_once(io_once_, [] {});
  // Before the leftover fibers are reclaimed, so no worker still writes into a
  // parked fiber's stack.
  if (io_thread_) {
    xe::threading::Wait(io_thread_.get(), false);
    io_thread_.reset();
  }
  for (auto& thread : io_pool_threads_) {
    xe::threading::Wait(thread.get(), false);
  }
  io_pool_threads_.clear();
  GuestIoPowerHintManager::Instance().Shutdown();
  // Free calls no worker is left to run.
  auto drop_queued = [](std::mutex& queue_lock,
                        std::queue<BlockingCall*>& queue) {
    std::lock_guard<std::mutex> lock(queue_lock);
    for (; !queue.empty(); queue.pop()) {
      delete queue.front();
    }
  };
  drop_queued(io_lock_, io_queue_);
  drop_queued(io_pool_lock_, io_pool_queue_);
  // Everything still linked is unreachable now that the dispatch threads are
  // gone. Reclaim each thread so a relaunch does not leak it and its stack.
  std::vector<XThread*> leftovers;
  {
    std::lock_guard<std::mutex> lock(lock_);
    auto drain = [&leftovers](XThread*& head, XThread*& tail) {
      for (XThread* t = head; t;) {
        auto& links = t->scheduler_links();
        XThread* next = links.ready_next;
        links.queued = false;
        links.blocked = false;
        links.suspended = false;
        links.ready_next = nullptr;
        leftovers.push_back(t);
        t = next;
      }
      head = nullptr;
      tail = nullptr;
    };
    for (Cpu& cpu : cpus_) {
      for (int prio = 0; prio < 32; ++prio) {
        drain(cpu.ready_head[prio], cpu.ready_tail[prio]);
      }
      cpu.ready_summary.store(0, std::memory_order_relaxed);
      drain(cpu.blocked_head, cpu.blocked_tail);
      drain(cpu.suspended_head, cpu.suspended_tail);
      if (cpu.exited_thread) {
        leftovers.push_back(cpu.exited_thread);
        cpu.exited_thread = nullptr;
      }
      cpu.yield_to_other = nullptr;
      cpu.current_thread = nullptr;
      cpu.has_blocked.store(false, std::memory_order_relaxed);
    }
  }
  if (!leftovers.empty()) {
    XELOGI("GuestScheduler: reclaiming {} parked fibers on shutdown",
           leftovers.size());
  }
  for (XThread* t : leftovers) {
    // A parked waiter's registration would otherwise dangle on the object.
    XObject::AbandonCooperativeWait(t);
    t->ReclaimExited();
  }
  cpu_tid_registry_.Clear();
  stopped_.store(true);
}

void GuestScheduler::WakeCpu(int cpu_index) {
  Cpu& cpu = cpus_[cpu_index];
  if (cpu.idle_waiting.load(std::memory_order_acquire)) {
    cpu.idle_waiter.Notify();
  }
  if (cpu.ready_event) {
    cpu.ready_event->Set();
  }
}

void GuestScheduler::EnqueueReady(XThread* thread, int cpu_index,
                                  bool yield_to_other) {
  {
    std::lock_guard<std::mutex> lock(lock_);
    auto& links = thread->scheduler_links();
    // The single gate for every "make it runnable" request, so a state that
    // already owns its wake-up is a silent no-op. Blocked and suspended move
    // via RereadyBlocked and ResumeThread, all three lists sharing ready_next.
    if (links.blocked || links.suspended) {
      return;
    }
    // A running fiber's context is not saved until it yields, so only the
    // dispatch thread that owns it, links.cpu, may re-queue it.
    if (links.running && links.cpu != t_current_cpu) {
      return;
    }
    if (links.queued) {
      return;
    }
    links.queued = true;
    links.cpu = cpu_index;
    LinkReadyLocked(cpus_[cpu_index], thread, TakeHeadRequeue(links));
    if (yield_to_other) {
      cpus_[cpu_index].yield_to_other = thread;
    }
  }
  // Only a parked dispatch thread needs the wake.
  if (cpus_[cpu_index].parked.load()) {
    WakeCpu(cpu_index);
  }
}

void GuestScheduler::MarkReady(XThread* thread) {
  assert_not_null(thread);
  // Don't re-enqueue a terminated thread, or a stray Resume could revive a
  // zombie.
  if (thread->guest_object<X_KTHREAD>()->thread_state ==
      KTHREAD_STATE_TERMINATED) {
    return;
  }
  EnqueueReady(thread, CpuOf(thread));
}

void GuestScheduler::ResumeThread(XThread* thread) {
  assert_not_null(thread);
  {
    std::lock_guard<std::mutex> lock(lock_);
    auto& links = thread->scheduler_links();
    if (links.suspended) {
      Cpu& cpu = cpus_[links.cpu];
      UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
      links.suspended = false;
      links.ready_next = nullptr;
    }
  }
  // Only enqueues if it was never queued, e.g. created suspended.
  MarkReady(thread);
}

bool GuestScheduler::ParkSuspended(XThread* thread, int cpu_index) {
  std::lock_guard<std::mutex> lock(lock_);
  auto& links = thread->scheduler_links();
  // Re-read under the lock, a Resume racing the dispatcher's check would have
  // found us not yet parked and parking anyway would strand the thread.
  // Termination overrides suspension, run it so it can exit.
  if (thread->suspend_count() == 0 ||
      links.terminate_pending.load(std::memory_order_relaxed)) {
    return false;
  }
  // Clearing running last, so it is never both unowned and unlisted.
  links.suspended = true;
  links.cpu = cpu_index;
  links.ready_next = nullptr;
  links.quantum_deadline_tick = 0;
  Cpu& cpu = cpus_[cpu_index];
  LinkTailLocked(cpu.suspended_head, cpu.suspended_tail, thread);
  links.running = false;
  return true;
}

XThread* GuestScheduler::HighestReadyExcept(const Cpu& cpu, XThread* except) {
  uint32_t summary = cpu.ready_summary.load(std::memory_order_relaxed);
  while (summary) {
    int level = 31 - xe::lzcnt(summary);
    summary &= ~(uint32_t(1) << level);
    XThread* head = cpu.ready_head[level];
    if (head != except) {
      return head;
    }
    // Its successor outranks anything on a lower level.
    if (except->scheduler_links().ready_next) {
      return except->scheduler_links().ready_next;
    }
  }
  return nullptr;
}

XThread* GuestScheduler::DequeueReady(int cpu_index) {
  std::lock_guard<std::mutex> lock(lock_);
  Cpu& cpu = cpus_[cpu_index];
  if (cpu.ready_summary.load(std::memory_order_relaxed) == 0) {
    return nullptr;
  }
  if (stop_world_requested_.load(std::memory_order_acquire)) {
    for (int level = 31; level >= 0; --level) {
      for (XThread* t = cpu.ready_head[level]; t;
           t = t->scheduler_links().ready_next) {
        if (!t->IsCheckpointable()) {
          UnlinkLocked(cpu.ready_head[level], cpu.ready_tail[level], t);
          if (!cpu.ready_head[level]) {
            ClearReadyLevel(cpu, level);
          }
          if (cpu.yield_to_other == t) {
            cpu.yield_to_other = nullptr;
          }
          auto& links = t->scheduler_links();
          links.ready_next = nullptr;
          links.queued = false;
          links.running = true;
          return t;
        }
      }
    }
    return nullptr;
  }
  // Owned from here, not from SwitchTo, because in between it is in no list
  // and a concurrent MarkReady would queue it onto another CPU.
  auto own = [this](XThread* picked) {
    auto& links = picked->scheduler_links();
    links.ready_next = nullptr;
    links.queued = false;
    links.running = true;
    if (cvars::guest_scheduler_stats && links.ready_since_tick) {
      uint64_t waited = Clock::host_tick_count_raw() - links.ready_since_tick;
      stats_.ready_wait_ticks.fetch_add(waited, std::memory_order_relaxed);
      stats_.ready_wait_count.fetch_add(1, std::memory_order_relaxed);
      AccumulateMax(stats_.ready_wait_max_ticks, waited);
    }
    links.ready_since_tick = 0;
    return picked;
  };

  // Strict priority alone lets a high-priority yield-spinner deadlock on the
  // lower-priority co-resident it depends on, so a voluntary yield opts out.
  XThread* yielder = cpu.yield_to_other;
  cpu.yield_to_other = nullptr;

  // Prefer the low priority band while a window is open. Unlike the console we
  // still run the locked-out band rather than idle, so a wrong mask can only
  // slow a thread down, never strand it.
  uint32_t summary = cpu.ready_summary;
  if (cpu.background_until_tick) {
    if (Clock::host_tick_count_raw() >= cpu.background_until_tick) {
      cpu.background_until_tick = 0;
    } else if (uint32_t banded = summary & kBackgroundReadyMask) {
      // Only a changed top bit means the mask picked a different thread.
      if (xe::lzcnt(banded) != xe::lzcnt(summary)) {
        stats_.background_picks.fetch_add(1, std::memory_order_relaxed);
      }
      summary = banded;
    }
  }

  // Highest set bit = highest ready priority.
  int level = 31 - xe::lzcnt(summary);
  XThread* thread = cpu.ready_head[level];
  // Anti-starvation promotion:
  // 1) Explicit opt-in guest_scheduler_spin_quanta (any priority).
  // 2) Universal real-time (prio >= 18) protection: threads >= 18 do not decay
  //    in OnQuantumEnd() and stay enabled in kBackgroundReadyMask, so a heavy
  //    audio/DAC burst or spin on CPU 4 could starve lower-priority game fibers
  //    for tens of milliseconds without a bounded promotion rule.
  uint32_t lower = summary & ((uint32_t(1) << level) - 1);
  const uint32_t spin_quanta_cvar = cvars::guest_scheduler_spin_quanta;
  if (lower && (spin_quanta_cvar > 0 || level >= kRealtimePriorityFloor)) {
    // Oldest across every lower level, not just the highest one - promoting
    // the highest would leave anything under it starving past the bound. Only
    // each level's head is checked, so a thread sitting behind a peer that
    // keeps getting head-requeued can still be missed.
    int victim_level = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t rest = lower; rest;) {
      int l = 31 - xe::lzcnt(rest);
      rest &= ~(uint32_t(1) << l);
      uint64_t since = cpu.ready_head[l]->scheduler_links().ready_since_tick;
      if (since && since < oldest) {
        oldest = since;
        victim_level = l;
      }
    }
    if (victim_level >= 0) {
      const uint64_t now_ticks = Clock::host_tick_count_raw();
      const uint64_t waited = now_ticks > oldest ? (now_ticks - oldest) : 0;
      const uint32_t spun = thread->scheduler_links().unyielded_quanta;
      if (ShouldPromoteStarvedReadyFiber(level, spun, waited, quantum_ticks_,
                                         spin_quanta_cvar,
                                         realtime_starvation_wait_ticks_)) {
        XThread* victim = cpu.ready_head[victim_level];
        const bool by_cvar =
            spin_quanta_cvar > 0 && spun >= spin_quanta_cvar &&
            waited >= quantum_ticks_;
        NoteStarvation(cpu_index, thread, victim, spun, by_cvar);
        // Charge the promotion to the runner, so a fiber that keeps spinning
        // burns the full count again before the next one.
        thread->scheduler_links().unyielded_quanta = 0;
        cpu.ready_head[victim_level] = victim->scheduler_links().ready_next;
        if (!cpu.ready_head[victim_level]) {
          cpu.ready_tail[victim_level] = nullptr;
          ClearReadyLevel(cpu, victim_level);
        }
        // An unconsumed yield still owes a turn, unless the yielder is what we
        // just promoted.
        cpu.yield_to_other = yielder == victim ? nullptr : yielder;
        return own(victim);
      }
    }
  }
  if (yielder && thread == yielder) {
    if (XThread* other = HighestReadyExcept(cpu, yielder)) {
      // |other| may sit mid-list, so unlink it generally rather than as a head.
      int other_level = other->scheduler_links().queued_prio;
      if (other_level < yielder->scheduler_links().queued_prio) {
        stats_.yield_downs.fetch_add(1, std::memory_order_relaxed);
      }
      UnlinkLocked(cpu.ready_head[other_level], cpu.ready_tail[other_level],
                   other);
      if (!cpu.ready_head[other_level]) {
        ClearReadyLevel(cpu, other_level);
      }
      return own(other);
    }
  }

  cpu.ready_head[level] = thread->scheduler_links().ready_next;
  if (!cpu.ready_head[level]) {
    cpu.ready_tail[level] = nullptr;
    ClearReadyLevel(cpu, level);
  }
  return own(thread);
}

void GuestScheduler::LinkTailLocked(XThread*& head, XThread*& tail,
                                    XThread* thread) {
  if (tail) {
    tail->scheduler_links().ready_next = thread;
  } else {
    head = thread;
  }
  tail = thread;
}

void GuestScheduler::LinkHeadLocked(XThread*& head, XThread*& tail,
                                    XThread* thread) {
  thread->scheduler_links().ready_next = head;
  head = thread;
  if (!tail) {
    tail = thread;
  }
}

void GuestScheduler::LinkReadyLocked(Cpu& cpu, XThread* thread, bool at_head) {
  auto& links = thread->scheduler_links();
  int prio = ClampPriority(thread->priority());
  links.queued_prio = prio;
  links.ready_next = nullptr;
  // Always stamp ready-queue entry tick (~2 ns cntvct_el0 on ARM64) so
  // real-time (prio >= 18) starvation protection and stats have exact wait
  // durations.
  links.ready_since_tick = Clock::host_tick_count_raw();
  if (at_head) {
    LinkHeadLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
  } else {
    LinkTailLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
  }
  cpu.ready_summary.store(
      cpu.ready_summary.load(std::memory_order_relaxed) | (uint32_t(1) << prio),
      std::memory_order_relaxed);
  // Outranking the running fiber flags it, so its next JIT safepoint yields
  // and the dispatcher picks us.
  XThread* running = cpu.current_thread;
  if (running && running != thread &&
      prio > ClampPriority(running->priority())) {
    running->scheduler_links().preempted = true;
    running->thread_state()->context()->preempt_requested = 1;
  }
}

void GuestScheduler::UnlinkLocked(XThread*& head, XThread*& tail,
                                  XThread* thread) {
  XThread** link = &head;
  XThread* prev = nullptr;
  while (*link) {
    if (*link == thread) {
      *link = thread->scheduler_links().ready_next;
      if (tail == thread) {
        tail = prev;
      }
      return;
    }
    prev = *link;
    link = &(*link)->scheduler_links().ready_next;
  }
}

void GuestScheduler::RequeueForPriority(XThread* thread) {
  std::lock_guard<std::mutex> lock(lock_);
  auto& links = thread->scheduler_links();
  if (!links.queued || links.cpu < 0) {
    return;
  }
  Cpu& cpu = cpus_[links.cpu];
  int old = links.queued_prio;
  UnlinkLocked(cpu.ready_head[old], cpu.ready_tail[old], thread);
  if (!cpu.ready_head[old]) {
    ClearReadyLevel(cpu, old);
  }
  LinkReadyLocked(cpu, thread, false);
}

void GuestScheduler::MigrateForAffinity(XThread* thread) {
  int target = -1;
  {
    std::lock_guard<std::mutex> lock(lock_);
    auto& links = thread->scheduler_links();
    // A running fiber's context is not saved yet, so only its own dispatch
    // thread may move it. Parked ones re-home when they are made ready.
    if (!links.queued || links.running || links.cpu < 0) {
      return;
    }
    target = CpuOf(thread);
    if (target == links.cpu) {
      return;
    }
    Cpu& from = cpus_[links.cpu];
    int prio = links.queued_prio;
    UnlinkLocked(from.ready_head[prio], from.ready_tail[prio], thread);
    if (!from.ready_head[prio]) {
      from.ready_summary &= ~(uint32_t(1) << prio);
    }
    if (from.yield_to_other == thread) {
      from.yield_to_other = nullptr;
    }
    links.cpu = target;
    LinkReadyLocked(cpus_[target], thread, TakeHeadRequeue(links));
  }
  if (cpus_[target].parked.load()) {
    WakeCpu(target);
  }
}

bool GuestScheduler::ForgetThread(XThread* thread) {
  std::lock_guard<std::mutex> lock(lock_);
  auto& links = thread->scheduler_links();
  // A thread that ever ran has a live fiber stack and one a dispatch thread
  // owns is about to be switched to, so neither may be freed.
  const bool reclaimable = !links.has_run && !links.running;
  if (links.cpu >= 0) {
    Cpu& cpu = cpus_[links.cpu];
    if (links.queued) {
      int prio = links.queued_prio;
      UnlinkLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
      if (!cpu.ready_head[prio]) {
        ClearReadyLevel(cpu, prio);
      }
    } else if (links.blocked) {
      UnlinkLocked(cpu.blocked_head, cpu.blocked_tail, thread);
    } else if (links.suspended) {
      UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
    }
  }
  links.queued = false;
  links.blocked = false;
  links.suspended = false;
  links.ready_next = nullptr;
  // Drop every raw pointer a CPU may still hold to it. A fiber detaching itself
  // keeps current_thread, which SwitchTo clears on the way out.
  for (Cpu& cpu : cpus_) {
    if (cpu.yield_to_other == thread) {
      cpu.yield_to_other = nullptr;
    }
    if (cpu.exited_thread == thread) {
      cpu.exited_thread = nullptr;
    }
    if (cpu.current_thread == thread && !links.running) {
      cpu.current_thread = nullptr;
    }
  }
  return reclaimable;
}

bool GuestScheduler::TerminateThread(XThread* thread) {
  int wake_cpu = -1;
  {
    std::lock_guard<std::mutex> lock(lock_);
    auto& links = thread->scheduler_links();
    links.terminate_pending.store(true, std::memory_order_relaxed);
    if (stopped_.load() || !started_.load()) {
      // No dispatcher will ever run it again, detach it and let the caller
      // free the stack, parked frames and all.
      if (links.cpu >= 0) {
        Cpu& cpu = cpus_[links.cpu];
        if (links.queued) {
          int prio = links.queued_prio;
          UnlinkLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
          if (!cpu.ready_head[prio]) {
            ClearReadyLevel(cpu, prio);
          }
        } else if (links.blocked) {
          UnlinkLocked(cpu.blocked_head, cpu.blocked_tail, thread);
        } else if (links.suspended) {
          UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
        }
      }
      links.queued = false;
      links.blocked = false;
      links.suspended = false;
      links.ready_next = nullptr;
      assert_false(links.running);
      return !links.running;
    }
    if (links.running) {
      // Force it to a safepoint, where ExitIfTerminated ends it.
      thread->thread_state()->context()->preempt_requested = 1;
      return false;
    }
    if (links.blocked || links.suspended) {
      // Termination overrides a wait or suspend. Dispatch it so it exits on
      // its own stack and the idle loop reclaims it.
      Cpu& cpu = cpus_[links.cpu];
      if (links.blocked) {
        UnlinkLocked(cpu.blocked_head, cpu.blocked_tail, thread);
      } else {
        UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
      }
      links.blocked = false;
      links.suspended = false;
      links.ready_next = nullptr;
      links.queued = true;
      LinkReadyLocked(cpus_[links.cpu], thread, true);
      wake_cpu = links.cpu;
    } else if (!links.queued && !links.has_run) {
      // Created suspended and never queued, nothing is on its stack.
      return true;
    }
    // A queued thread diverts at its resume point, and one that already
    // exited or crashed is the dispatcher's to reclaim.
  }
  if (wake_cpu >= 0 && cpus_[wake_cpu].parked.load()) {
    WakeCpu(wake_cpu);
  }
  return false;
}

void GuestScheduler::SwitchTo(XThread* next) {
  assert_not_null(next);
  assert_not_null(next->dispatch_fiber());
  auto& links = next->scheduler_links();
  if (!links.has_run) {
    links.has_run = true;
    dispatched_any_.store(true);
    XELOGI("GuestScheduler: first run tid={:08X} '{}'", next->thread_id(),
           next->thread_name());
  }
  {
    std::lock_guard<std::mutex> lock(lock_);
    assert_true(links.running);
    cpus_[t_current_cpu].switch_seq.fetch_add(1, std::memory_order_relaxed);
    cpus_[t_current_cpu].current_thread = next;
    // Grant a fresh slice only if the previous one was consumed. A preempted
    // thread resumes with its remainder, so its quantum end still arrives.
    if (!links.quantum_deadline_tick) {
      links.quantum_deadline_tick =
          Clock::host_tick_count_raw() + quantum_ticks_;
    }
    cpus_[t_current_cpu].quantum_deadline_tick = links.quantum_deadline_tick;
  }
  stats_.switches.fetch_add(1, std::memory_order_relaxed);
  XThread::SetCurrentThread(next);
  next->guest_object<X_KTHREAD>()->thread_state = KTHREAD_STATE_RUNNING;
  // A flag raised while this fiber was off-CPU is stale, the dispatcher
  // already served it. A raise racing this clear is restored by the watchdog.
  next->thread_state()->context()->preempt_requested = 0;
  next->dispatch_fiber()->SwitchTo();
  // Back on the idle fiber.
  {
    std::lock_guard<std::mutex> lock(lock_);
    links.running = false;
    cpus_[t_current_cpu].current_thread = nullptr;
    // A bump that reached it while parking is moot but would head-queue it
    // when its wait ends.
    if (links.blocked) {
      links.preempted = false;
      links.repoll_preempt = false;
    }
  }
  XThread::SetCurrentThread(nullptr);
}

void GuestScheduler::ReportGlobalLockHazard() {
  static constexpr size_t kMaxReports = 32;
  static constexpr size_t kMaxFrames = 32;

  XThread* self = XThread::GetCurrentThread();
  uint32_t tid = self ? self->thread_id() : 0;
  const char* name = self ? self->thread_name().c_str() : "?";

  cpu::StackWalker* stack_walker =
      kernel_state_->processor() ? kernel_state_->processor()->stack_walker()
                                 : nullptr;
  if (!stack_walker) {
    if (!global_lock_hazard_saturated_.exchange(true)) {
      XELOGW(
          "GuestScheduler: fiber tid={:08X} '{}' yielded while holding the "
          "global critical region (no stack walker to name the shim).",
          tid, name);
    }
    return;
  }

  uint64_t frame_pcs[kMaxFrames] = {};
  uint64_t stack_hash = 0;
  size_t frame_count =
      stack_walker->CaptureStackTrace(frame_pcs, 0, kMaxFrames, &stack_hash);
  if (!frame_count) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(global_lock_hazard_mutex_);
    if (!global_lock_hazard_stacks_.insert(stack_hash).second) {
      return;  // Already reported.
    }
    if (global_lock_hazard_stacks_.size() >= kMaxReports) {
      global_lock_hazard_saturated_.store(true, std::memory_order_relaxed);
    }
  }

  cpu::StackFrame frames[kMaxFrames] = {};
  stack_walker->ResolveStack(frame_pcs, frames, frame_count);

  uint32_t guest_lr = self ? uint32_t(self->thread_state()->context()->lr) : 0;
  // The region is a scoped lock, so the acquiring shim is an ancestor frame.
  XELOGW(
      "GuestScheduler: fiber tid={:08X} '{}' yielded while holding the global "
      "critical region (guest lr={:08X}). A co-resident fiber can now re-enter "
      "the recursive lock. Yield path host stack:",
      tid, name, guest_lr);
  for (size_t i = 0; i < frame_count; ++i) {
    cpu::StackFrame& frame = frames[i];
    if (frame.type == cpu::StackFrame::Type::kHost) {
      XELOGW("  #{:02} host  {:016X} {}", i, frame.host_pc,
             frame.host_symbol.name[0] ? frame.host_symbol.name : "?");
    } else {
      XELOGW("  #{:02} guest {:016X} pc={:08X}", i, frame.host_pc,
             frame.guest_pc);
    }
  }
}

void GuestScheduler::YieldToScheduler() {
  if (!OnDispatchThread("YieldToScheduler")) {
    return;
  }
  if (!global_lock_hazard_saturated_.load(std::memory_order_relaxed) &&
      xe::global_critical_region::is_held_by_current_thread()) {
    ReportGlobalLockHazard();
  }
  cpus_[t_current_cpu].idle_fiber->SwitchTo();
}

void GuestScheduler::ExitIfTerminated() {
  XThread* self = XThread::GetCurrentFiberThread();
  if (!self || !self->scheduler_links().terminate_pending.load(
                   std::memory_order_relaxed)) {
    return;
  }
  // The wait registration may be newer than the one Terminate abandoned.
  XObject::AbandonCooperativeWait(self);
  // A park or dispatch since the terminate may have overwritten this.
  self->guest_object<X_KTHREAD>()->thread_state = KTHREAD_STATE_TERMINATED;
  NotifyThreadExited(self);
  YieldToScheduler();  // never returns
}

bool GuestScheduler::YieldCurrentThread(bool quantum_end, bool to_lower) {
  if (!OnDispatchThread("YieldCurrentThread")) {
    return false;
  }
  // An externally terminated thread stops here.
  ExitIfTerminated();
  XThread* self = XThread::GetCurrentThread();
  auto& links = self->scheduler_links();
  // Nothing to yield to: skip the dispatcher round trip, which would otherwise
  // enqueue and immediately resume this same fiber. Sleep(0) spin-waits drive
  // this hundreds of thousands of times a second.
  //
  // Costs at most a quantum of latency - every condition below is re-armed
  // elsewhere (ready_summary, repoll_now, preempt_requested, the watchdog).
  // The reads are lock-free and may be stale; a stale "idle" just means the
  // next call takes the slow path.
  if (!quantum_end && NothingElseToRun(self)) {
    return false;  // nothing else ran, which is exactly what we report
  }
  // Neither a preemption nor a re-poll wake is a quantum end, so both resume at
  // the head with the rest of the slice and no decay.
  bool keep_slice = links.preempted || links.repoll_preempt;
  // Only a slice actually run out leaves a spinning fiber. A wait or voluntary
  // yield means it can give up the CPU, and a bump that kept its slice did not
  // cost it one.
  if (to_lower) {
    links.unyielded_quanta = 0;
  } else if (!keep_slice) {
    ++links.unyielded_quanta;
  }
  if (quantum_end && !keep_slice) {
    self->OnQuantumEnd();
  }
  if (!keep_slice) {
    links.quantum_deadline_tick = 0;
  }
  int cpu_index = t_current_cpu;
  uint64_t seq_before =
      cpus_[cpu_index].switch_seq.load(std::memory_order_relaxed);
  // Re-queue on the current CPU, not the affinity CPU, because our context is
  // not saved until the yield below and another CPU must not grab it yet.
  EnqueueReady(self, t_current_cpu, to_lower);
  YieldToScheduler();
  // Terminated while queued.
  ExitIfTerminated();
  // One dispatch is our own resume, more means another fiber ran in between.
  // A migration to another CPU counts as scheduling activity outright. Not
  // t_current_cpu: the compiler reuses the thread pointer read before the
  // fiber switch, which is the previous host thread's after a migration
  // (RunLoop records the new CPU in links.cpu).
  return links.cpu != cpu_index ||
         cpus_[cpu_index].switch_seq.load(std::memory_order_relaxed) -
                 seq_before >
             1;
}

bool GuestScheduler::YieldExecution() {
  if (!OnDispatchThread("YieldExecution")) {
    return false;
  }
  ExitIfTerminated();
  // Blocked waiters due a timed re-poll wait for the slice end, at most a
  // quantum, as with YieldCurrentThread's fast path: the watchdog preempts a
  // spinner whether or not anything is ready. Testing the clock here instead
  // cost a third of the spinning CPUs' time in clock_gettime.
  XThread* self = XThread::GetCurrentThread();
  if (NothingElseToRun(self)) {
    const uint32_t sleep_us = cvars::guest_yield_sleep_us;
    if (sleep_us && ticks_per_us_ > 0.0) {
      // A spin-wait is a long run of empty yields close together; a thread
      // back from doing work between them starts a new run.
      auto& links = self->scheduler_links();
      const uint64_t now = Clock::host_tick_count_raw();
      links.empty_yield_streak =
          now - links.empty_yield_tick <= uint64_t(ticks_per_us_ * 10.0)
              ? links.empty_yield_streak + 1
              : 0;
      links.empty_yield_tick = now;
      if (links.empty_yield_streak >= 256) {
        xe::threading::NanoSleep(uint64_t(sleep_us) * 1000);
        // The sleep is not a gap in the spin.
        links.empty_yield_tick = Clock::host_tick_count_raw();
      }
    }
    return false;
  }
  return YieldCurrentThread(true);
}

bool GuestScheduler::NothingElseToRun(XThread* self) const {
  if (self->scheduler_links().preempted || self->suspend_count() != 0 ||
      self->thread_state()->context()->preempt_requested) {
    return false;
  }
  const Cpu& cpu = cpus_[t_current_cpu];
  return cpu.ready_summary.load(std::memory_order_relaxed) == 0 &&
         !cpu.repoll_now.load(std::memory_order_relaxed);
}

bool GuestScheduler::IdleWaitOnFiber(uint32_t sleep_us) {
  if (sleep_us == 0 || !OnDispatchThread("IdleWaitOnFiber")) {
    return false;
  }
  XThread* self = XThread::GetCurrentThread();
  if (!self) {
    return false;
  }
  const int cpu_index = t_current_cpu;
  Cpu& cpu = cpus_[cpu_index];
  if (!NothingElseToRun(self) ||
      stop_world_requested_.load(std::memory_order_acquire) ||
      shutting_down_.load(std::memory_order_acquire)) {
    YieldCurrentThread(false);
    return true;
  }
  // Arm parked=true and idle_waiting=true BEFORE re-checking the queues under
  // lock_ so any concurrent MarkReady / WakeForSignal / WakeAll that sees
  // parked==false is observed by our lock_ check, and any that arrives after
  // sees parked==true and immediately wakes idle_waiter.
  cpu.idle_waiter.Reset();
  cpu.idle_waiting.store(true, std::memory_order_seq_cst);
  cpu.parked.store(true, std::memory_order_seq_cst);
  bool can_wait = false;
  {
    std::lock_guard<std::mutex> lock(lock_);
    const bool has_ready =
        cpu.ready_summary.load(std::memory_order_relaxed) != 0;
    const bool repoll_due =
        cpu.repoll_now.load(std::memory_order_relaxed) ||
        (cpu.blocked_head != nullptr &&
         Clock::QueryHostUptimeMillis() >= cpu.next_timed_repoll_ms);
    if (repoll_due) {
      cpu.repoll_now.store(true, std::memory_order_relaxed);
    }
    can_wait = !has_ready && !repoll_due &&
               !self->scheduler_links().preempted &&
               self->suspend_count() == 0 &&
               !self->thread_state()->context()->preempt_requested &&
               !stop_world_requested_.load(std::memory_order_acquire) &&
               !shutting_down_.load(std::memory_order_acquire);
  }
  bool woken_early = false;
  if (can_wait) {
    woken_early = cpu.idle_waiter.WaitForMicros(sleep_us);
  }
  cpu.parked.store(false, std::memory_order_release);
  cpu.idle_waiting.store(false, std::memory_order_release);
  if (woken_early || !can_wait) {
    YieldCurrentThread(false);
    return true;
  }
  return false;
}

void GuestScheduler::SpinYield(std::chrono::milliseconds host_sleep) {
  XThread* self = XThread::GetCurrentFiberThread();
  if (self) {
    XThread::ScopedUncheckpointableYield unckpt(self);
    // The holder we spin on may be a fiber queued behind us on this same
    // dispatch thread, so yielding the host thread would never let it run.
    auto* scheduler = self->kernel_state()->guest_scheduler();
    if (host_sleep.count()) {
      // Parking rather than re-queueing, so a lone fiber idles instead of
      // spinning its dispatch thread at full speed.
      scheduler->BlockCurrentThread();
    } else {
      scheduler->YieldCurrentThread(false);
    }
    return;
  }
  if (host_sleep.count()) {
    xe::threading::Sleep(host_sleep);
  } else {
    xe::threading::MaybeYield();
  }
}

void GuestScheduler::EnsureIoWorker() {
  std::call_once(io_once_, [this]() {
    io_event_ = xe::threading::Event::CreateAutoResetEvent(false);
    xe::threading::Thread::CreationParameters params;
    io_thread_ =
        xe::threading::Thread::Create(params, [this]() { IoWorkerLoop(); });
    io_thread_->set_name("Guest I/O");
    io_started_.store(true);
  });
}

bool GuestScheduler::CurrentThreadOffloadsBlockingCalls() {
  if (!enabled() || !XThread::GetCurrentFiberThread()) {
    return false;
  }
  // The offloaded call can need the global critical region itself, and only
  // this fiber can release it, so holding it means running inline.
  return !xe::global_critical_region::is_held_by_current_thread();
}

void GuestScheduler::WaitOnFence(xe::threading::Fence& fence) {
  XThread* self = enabled() ? XThread::GetCurrentFiberThread() : nullptr;
  if (!self) {
    fence.Wait();
    return;
  }
  auto* scheduler = self->kernel_state()->guest_scheduler();
  XThread::ScopedUncheckpointableYield unckpt(self);
  self->set_cooperative_wait_shape(XThread::CooperativeWaitKind::kFence,
                                   nullptr, 0);
  while (!fence.TryWait()) {
    // The signaler touches the fence on this stack, terminate must not free
    // it.
    scheduler->BlockCurrentThread(0, 0, false, false);
  }
  self->clear_cooperative_wait_shape();
}

void GuestScheduler::PostHostCall(std::function<void()> fn,
                                  BlockingCallClass call_class) {
  auto* call = new BlockingCall;
  call->fn = std::move(fn);
  if (!EnqueueBlockingCall(call, call_class)) {
    call->fn();
    delete call;
  }
}

bool GuestScheduler::EnqueueBlockingCall(BlockingCall* call,
                                         BlockingCallClass call_class) {
  call->queued_ns = Clock::host_tick_count_raw();
  if (call_class == BlockingCallClass::kConcurrent) {
    return EnqueuePoolCall(call);
  }
  EnsureIoWorker();
  {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (shutting_down_.load()) {
      return false;
    }
    io_queue_.push(call);
  }
  io_event_->Set();
  return true;
}

bool GuestScheduler::CurrentThreadIsBlockingCallWorker() {
  return t_in_blocking_call;
}

void GuestScheduler::RunBlockingCall(BlockingCall* call) {
  uint64_t started = Clock::host_tick_count_raw();
  t_in_blocking_call = true;
  call->fn();
  t_in_blocking_call = false;
  uint64_t finished = Clock::host_tick_count_raw();
  // Raw ticks, converted only at report time.
  uint64_t queued_for = started - call->queued_ns;
  stats_.io_calls.fetch_add(1, std::memory_order_relaxed);
  stats_.io_queue_ns.fetch_add(queued_for, std::memory_order_relaxed);
  stats_.io_run_ns.fetch_add(finished - started, std::memory_order_relaxed);
  AccumulateMax(stats_.io_queue_max_ns, queued_for);
  delete call;
}

void GuestScheduler::IoWorkerLoop() {
  const uint32_t tid = xe::threading::current_thread_system_id();
  io_thread_tid_.store(tid, std::memory_order_relaxed);
  ApplyBackgroundIoPriority("Guest I/O");
  const ScopedGuestIoThread io_power_guard(static_cast<int32_t>(tid));
  while (!shutting_down_.load()) {
    BlockingCall* call = nullptr;
    {
      std::lock_guard<std::mutex> lock(io_lock_);
      if (!io_queue_.empty()) {
        call = io_queue_.front();
        io_queue_.pop();
        io_worker_busy_.store(true, std::memory_order_release);
      }
    }
    if (!call) {
      if (io_paused_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> pause_lock(pause_mutex_);
        if (io_paused_.load(std::memory_order_acquire) &&
            !shutting_down_.load()) {
          io_worker_parked_.store(true, std::memory_order_release);
          pause_cv_.notify_all();
          pause_cv_.wait(pause_lock, [this]() {
            return !io_paused_.load(std::memory_order_acquire) ||
                   shutting_down_.load();
          });
          io_worker_parked_.store(false, std::memory_order_release);
          continue;
        }
      }
      xe::threading::Wait(io_event_.get(), false);
      continue;
    }
    RunBlockingCall(call);
    io_worker_busy_.store(false, std::memory_order_release);
    pause_cv_.notify_all();
  }
}

void GuestScheduler::StartPoolWorkerLocked() {
  xe::threading::Thread::CreationParameters params;
  const size_t index = io_pool_threads_.size();
  auto thread = xe::threading::Thread::Create(
      params, [this, index]() { IoPoolWorkerLoop(index); });
  thread->set_name(std::string("Guest I/O ") + std::to_string(index));
  io_pool_threads_.push_back(std::move(thread));
  io_pool_size_.store(io_pool_threads_.size(), std::memory_order_relaxed);
  io_started_.store(true);
}

bool GuestScheduler::EnqueuePoolCall(BlockingCall* call) {
  {
    std::lock_guard<std::mutex> lock(io_pool_lock_);
    if (shutting_down_.load()) {
      return false;
    }
    io_pool_queue_.push(call);
    // Queued work counts as well as running work. In a burst every call can
    // arrive before a worker has picked any up, and a busy count alone would
    // see an idle pool and never grow it.
    const size_t max_threads = std::clamp<size_t>(
        cvars::guest_scheduler_io_pool_threads, 1, kMaxIoPoolThreads);
    if (io_pool_busy_ + io_pool_queue_.size() > io_pool_threads_.size() &&
        io_pool_threads_.size() < max_threads) {
      StartPoolWorkerLocked();
    }
  }
  io_pool_cv_.notify_one();
  return true;
}

void GuestScheduler::IoPoolWorkerLoop(size_t index) {
  const uint32_t tid = xe::threading::current_thread_system_id();
  io_pool_tids_[index].store(tid, std::memory_order_relaxed);
  ApplyBackgroundIoPriority("Guest I/O pool");
  const ScopedGuestIoThread io_power_guard(static_cast<int32_t>(tid));
  std::unique_lock<std::mutex> lock(io_pool_lock_);
  while (!shutting_down_.load()) {
    if (io_pool_queue_.empty()) {
      if (io_paused_.load(std::memory_order_acquire)) {
        io_pool_parked_.fetch_add(1, std::memory_order_acq_rel);
        {
          std::lock_guard<std::mutex> plock(pause_mutex_);
          pause_cv_.notify_all();
        }
        io_pool_cv_.wait(lock, [this]() {
          return !io_paused_.load(std::memory_order_acquire) ||
                 !io_pool_queue_.empty() || shutting_down_.load();
        });
        io_pool_parked_.fetch_sub(1, std::memory_order_acq_rel);
        continue;
      }
      io_pool_cv_.wait(lock);
      continue;
    }
    BlockingCall* call = io_pool_queue_.front();
    io_pool_queue_.pop();
    ++io_pool_busy_;
    AccumulateMax(stats_.io_peak_inflight, io_pool_busy_);
    lock.unlock();
    RunBlockingCall(call);
    lock.lock();
    --io_pool_busy_;
    if (io_pool_busy_ == 0 && io_pool_queue_.empty()) {
      std::lock_guard<std::mutex> plock(pause_mutex_);
      pause_cv_.notify_all();
    }
  }
}

void GuestScheduler::WakeAll() {
  if (!started_.load()) {
    return;
  }
  // Skip the lock when no CPU has a blocked waiter. A stale hint costs at
  // most one backoff interval.
  bool any_blocked = false;
  for (int i = 0; i < kMaxCpus; ++i) {
    if (cpus_[i].has_blocked.load(std::memory_order_seq_cst)) {
      any_blocked = true;
      break;
    }
  }
  if (!any_blocked) {
    return;
  }
  // Ask each CPU with a blocked waiter to re-poll, bumping its runner only when
  // a waiter outranks it - an equal-priority bump would head-requeue it past
  // ready threads on every signal. The waiter may not re-poll ready, so this is
  // repoll_preempt and not links.preempted.
  {
    std::lock_guard<std::mutex> lock(lock_);
    for (int i = 0; i < kMaxCpus; ++i) {
      Cpu& cpu = cpus_[i];
      if (!cpu.blocked_head) {
        continue;
      }
      cpu.repoll_now.store(true, std::memory_order_relaxed);
      XThread* running = cpu.current_thread;
      if (running &&
          cpu.max_blocked_prio > ClampPriority(running->priority())) {
        running->scheduler_links().repoll_preempt = true;
        running->thread_state()->context()->preempt_requested = 1;
      }
    }
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    if (cpus_[i].has_blocked.load(std::memory_order_relaxed) &&
        cpus_[i].parked.load()) {
      WakeCpu(i);
    }
  }
}

void GuestScheduler::WakeForSignal(const XObject* object) {
  if (!started_.load()) {
    return;
  }
  bool any_blocked = false;
  for (int i = 0; i < kMaxCpus; ++i) {
    if (cpus_[i].has_blocked.load(std::memory_order_seq_cst)) {
      any_blocked = true;
      break;
    }
  }
  if (!any_blocked) {
    return;
  }
  bool wake[kMaxCpus] = {};
  {
    std::lock_guard<std::mutex> lock(lock_);
    // Wake the CPUs hosting a waiter whose wait includes this object. The
    // walk is bounded by the blocked population, which the empty-yield fast
    // path keeps small.
    for (int i = 0; i < kMaxCpus; ++i) {
      Cpu& cpu = cpus_[i];
      if (!cpu.blocked_head) {
        continue;
      }
      bool any_watcher = false;
      int watcher_prio = 0;
      for (XThread* t = cpu.blocked_head; t;
           t = t->scheduler_links().ready_next) {
        auto& links = t->scheduler_links();
        bool watches = t->cooperative_wait_object() == object;
        if (!watches) {
          for (uint8_t j = 0; j < links.wait_gate_count; ++j) {
            if (links.wait_gate_objects[j] == object) {
              watches = true;
              break;
            }
          }
        }
        if (watches) {
          int prio = ClampPriority(t->priority());
          watcher_prio = any_watcher ? std::max(watcher_prio, prio) : prio;
          any_watcher = true;
        }
      }
      if (!any_watcher) {
        continue;
      }
      cpu.repoll_now.store(true, std::memory_order_relaxed);
      XThread* running = cpu.current_thread;
      // Speculative like WakeAll's, so a re-poll wake rather than a preemption.
      if (running && watcher_prio > ClampPriority(running->priority())) {
        running->scheduler_links().repoll_preempt = true;
        running->thread_state()->context()->preempt_requested = 1;
      }
      wake[i] = true;
    }
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    if (wake[i] && cpus_[i].parked.load()) {
      WakeCpu(i);
    }
  }
}

void GuestScheduler::NotifyThreadExited(XThread* thread) {
  if (!OnDispatchThread("NotifyThreadExited")) {
    return;
  }
  XELOGI("GuestScheduler: exited tid={:08X} '{}'", thread->thread_id(),
         thread->thread_name());
  // This CPU's dispatch loop reclaims it, since we can't drop the last handle
  // while running on its fiber.
  cpus_[t_current_cpu].exited_thread = thread;
}

void GuestScheduler::BlockCurrentThread(uint64_t deadline_ms,
                                        uint32_t wait_epoch, bool alertable,
                                        bool interruptible) {
  if (!OnDispatchThread("BlockCurrentThread")) {
    return;
  }
  if (interruptible) {
    ExitIfTerminated();
  }
  XThread* self = XThread::GetCurrentThread();
  int cpu_index = t_current_cpu;
  // Gate only types whose every satisfying transition calls
  // WakeCooperativeWaiters, anything else polls every pass.
  XObject* wait_object = self->cooperative_wait_object();
  bool gated = false;
  if (wait_object) {
    switch (wait_object->type()) {
      case XObject::Type::Event:
      case XObject::Type::Semaphore:
      case XObject::Type::Mutant:
        gated = true;
        break;
      default:
        break;
    }
  } else if (self->cooperative_wait_set_count()) {
    // Multi-wait: gated on the summed epoch of its whole set. Without this it
    // re-readied on every pass, which is most of the scheduler's churn in
    // titles that park worker pools on WaitForMultipleObjects.
    gated = true;
  } else if (deadline_ms && !alertable &&
             static_cast<XThread::CooperativeWaitKind>(
                 self->scheduler_links().wait_kind) ==
                 XThread::CooperativeWaitKind::kDelay) {
    // Pure timed sleep: only the clock can end it, so park until the deadline
    // instead of waking every kPollBackoffMs. Keyed to the delay wait kind -
    // a timed wait whose objects could not be tracked (a 9+ object
    // WaitMultiple) also arrives here objectless with a deadline, and gating
    // that would leave its signals unseen until the deadline or backstop.
    gated = true;
  }
  {
    std::lock_guard<std::mutex> lock(lock_);
    // Dekker store-before-load: publish has_blocked with seq_cst BEFORE reading
    // the wait epoch so a concurrent signaler doing epoch.fetch_add(seq_cst)
    // followed by has_blocked.load(seq_cst) cannot both see has_blocked==false
    // while we see the pre-signal epoch (eliminating 64ms backstop lost wakes).
    Cpu& cpu = cpus_[cpu_index];
    cpu.has_blocked.store(true, std::memory_order_seq_cst);
    // A signal between the caller's failed poll and this park bumped the epoch
    // but walked the blocked list before we joined it, so nothing would re-poll
    // us before the backstop. Compare under the walk's own lock and poke this
    // CPU on a mismatch; returning to re-poll instead livelocks when the epoch
    // churns faster than a park roundtrip.
    if (gated) {
      uint32_t epoch_now = 0;
      bool epoch_gated = false;
      if (wait_object) {
        epoch_now = wait_object->cooperative_signal_epoch();
        epoch_gated = true;
      } else if (self->cooperative_wait_set_count()) {
        epoch_now = self->cooperative_wait_set_epoch();
        epoch_gated = true;
      }
      if (epoch_gated && epoch_now != wait_epoch) {
        cpu.repoll_now.store(true, std::memory_order_relaxed);
      }
    }
    auto& links = self->scheduler_links();
    // Park self (running, in no list) on this CPU's blocked list.
    links.blocked = true;
    links.preempted = false;
    links.repoll_preempt = false;
    links.unyielded_quanta = 0;
    links.cpu = cpu_index;
    links.ready_next = nullptr;
    links.wait_gated = gated;
    links.wait_alertable = alertable;
    links.wait_epoch = wait_epoch;
    links.wait_deadline_ms = deadline_ms;
    // A wait consumes the slice.
    links.quantum_deadline_tick = 0;
    LinkTailLocked(cpu.blocked_head, cpu.blocked_tail, self);
    int prio = ClampPriority(self->priority());
    if (prio > cpu.max_blocked_prio) {
      cpu.max_blocked_prio = prio;
    }
    // Timed need of this waiter: the poll cadence for ungated and alertable
    // waits, a gated deadline, nothing for a quiet gated wait.
    uint64_t due = gated ? deadline_ms : 0;
    if (!gated || alertable) {
      uint64_t cadence = Clock::QueryHostUptimeMillis() + kPollBackoffMs;
      if (!due || cadence < due) {
        due = cadence;
      }
    }
    if (due && due < cpu.next_timed_repoll_ms) {
      cpu.next_timed_repoll_ms = due;
    }
  }
  self->guest_object<X_KTHREAD>()->thread_state = KTHREAD_STATE_WAITING;
  YieldToScheduler();
  // Terminated while parked, TerminateThread re-readied us to exit here.
  if (interruptible) {
    ExitIfTerminated();
  }
}

void GuestScheduler::RereadyBlocked(int cpu_index, bool poked) {
  uint32_t wake_mask = 0;
  stats_.repolls.fetch_add(1, std::memory_order_relaxed);
  // Missed-wake tripwire, logged after the lock is released.
  uint64_t rescued = 0;
  bool warn = false;
  uint64_t warn_count = 0;
  uint32_t warn_tid = 0;
  uint32_t warn_handle = 0;
  {
    std::lock_guard<std::mutex> lock(lock_);
    Cpu& cpu = cpus_[cpu_index];
    uint64_t now_ms = Clock::QueryHostUptimeMillis();
    bool force_all = now_ms >= cpu.next_force_repoll_ms;
    if (force_all) {
      cpu.next_force_repoll_ms = now_ms + kRepollBackstopMs;
    }
    // Earliest timed need among the waiters kept parked, the backstop bounds
    // it. Waiters re-readied below re-park through BlockCurrentThread, which
    // lowers it again before this CPU can sleep.
    uint64_t next_due = cpu.next_force_repoll_ms;
    XThread* kept_head = nullptr;
    XThread* kept_tail = nullptr;
    int kept_max_prio = -1;
    // Waiters only their deadline released, readied after the walk by earliest
    // deadline with the last to block first on a tie so two threads sleeping
    // in step on one CPU take turns.
    XThread* expired_head = nullptr;
    // Backstop re-polls, readied last so none can run ahead of an expiry.
    XThread* backstop_head = nullptr;
    XThread* backstop_tail = nullptr;
    auto ready_waiter = [&](XThread* t) {
      auto& links = t->scheduler_links();
      links.blocked = false;
      links.queued = true;
      stats_.rereadied.fetch_add(1, std::memory_order_relaxed);
      // Its current guest CPU, not the one it blocked on, since
      // KeSetAffinityThread may have moved it while blocked.
      int target = CpuOf(t);
      links.cpu = target;
      LinkReadyLocked(cpus_[target], t, TakeHeadRequeue(links));
      if (target != cpu_index) {
        wake_mask |= uint32_t(1) << target;
      }
    };
    XThread* t = cpu.blocked_head;
    while (t) {
      auto& links = t->scheduler_links();
      XThread* next = links.ready_next;
      if (links.wait_gated) {
        // Three gate kinds: a single object's epoch, a multi-wait's summed
        // epoch, or (neither) a pure timed sleep that only the deadline below
        // can resolve.
        XObject* obj = t->cooperative_wait_object();
        bool may_have_resolved = false;
        if (obj) {
          may_have_resolved =
              obj->cooperative_signal_epoch() != links.wait_epoch;
        } else if (links.wait_gate_count) {
          may_have_resolved =
              t->cooperative_wait_set_epoch() != links.wait_epoch;
        }
        if (!may_have_resolved &&
            !(links.wait_alertable && t->HasPendingUserApc())) {
          if (links.wait_deadline_ms && now_ms >= links.wait_deadline_ms) {
            XThread** link = &expired_head;
            while (*link && (*link)->scheduler_links().wait_deadline_ms <
                                links.wait_deadline_ms) {
              link = &(*link)->scheduler_links().ready_next;
            }
            links.ready_next = *link;
            *link = t;
            t = next;
            continue;
          }
          // A pure sleep has no epoch bump for the backstop to catch and the
          // checks above cover everything else that ends one.
          if (force_all && (obj || links.wait_gate_count)) {
            links.ready_next = nullptr;
            LinkTailLocked(backstop_head, backstop_tail, t);
            t = next;
            continue;
          }
          // Skip a gated waiter whose wait cannot have resolved yet.
          links.ready_next = nullptr;
          LinkTailLocked(kept_head, kept_tail, t);
          int prio = ClampPriority(t->priority());
          if (prio > kept_max_prio) {
            kept_max_prio = prio;
          }
          if (links.wait_deadline_ms && links.wait_deadline_ms < next_due) {
            next_due = links.wait_deadline_ms;
          }
          if (links.wait_alertable && now_ms + kPollBackoffMs < next_due) {
            // APCs inserted without a WakeAll are only found by polling.
            next_due = now_ms + kPollBackoffMs;
          }
          t = next;
          continue;
        }
        // Only the backstop reached this waiter, on a pass no wake poked, yet
        // its gate's epoch moved: the signal's own wake never re-readied it.
        if (force_all && !poked && may_have_resolved &&
            !(links.wait_deadline_ms && now_ms >= links.wait_deadline_ms)) {
          ++rescued;
          backstop_rescue_tid_ = t->thread_id();
          backstop_rescue_handle_ =
              links.wait_handle_count ? links.wait_handles[0] : 0;
        }
      }
      ready_waiter(t);
      t = next;
    }
    for (XThread* list : {expired_head, backstop_head}) {
      for (t = list; t;) {
        XThread* next = t->scheduler_links().ready_next;
        ready_waiter(t);
        t = next;
      }
    }
    cpu.blocked_head = kept_head;
    cpu.blocked_tail = kept_tail;
    cpu.max_blocked_prio = kept_max_prio;
    cpu.next_timed_repoll_ms = next_due;
    cpu.has_blocked.store(kept_head != nullptr, std::memory_order_relaxed);
    if (rescued) {
      stats_.backstop_rescues.fetch_add(rescued, std::memory_order_relaxed);
      backstop_rescue_count_ += rescued;
    }
    if (!backstop_rescue_window_ms_) {
      backstop_rescue_window_ms_ = now_ms;
    }
    if (now_ms - backstop_rescue_window_ms_ >= 5000) {
      if (backstop_rescue_count_ >= kBackstopRescueWarnThreshold) {
        warn = true;
        warn_count = backstop_rescue_count_;
        warn_tid = backstop_rescue_tid_;
        warn_handle = backstop_rescue_handle_;
      }
      backstop_rescue_window_ms_ = now_ms;
      backstop_rescue_count_ = 0;
    }
  }
  if (warn) {
    XELOGW(
        "GuestScheduler: {} gated waits were only re-readied by the {}ms "
        "backstop in the last 5s despite a signal having arrived - wakes are "
        "being lost (last: tid={:08X} handle={:08X})",
        warn_count, kRepollBackstopMs, warn_tid, warn_handle);
  }
  // Wake any other dispatch thread that received a ready fiber (this one runs).
  for (int i = 0; i < kMaxCpus; ++i) {
    if ((wake_mask & (uint32_t(1) << i)) && cpus_[i].parked.load()) {
      WakeCpu(i);
    }
  }
}

void GuestScheduler::RunLoop(int cpu_index) {
  t_current_cpu = cpu_index;
  if (cpu_index < 3) {
    xe::ApplyAndroidThreadClass(xe::AndroidThreadClass::kPerformanceCritical);
  }
  Cpu& cpu = cpus_[cpu_index];
  const int32_t host_tid =
      static_cast<int32_t>(xe::threading::current_thread_system_id());
  cpu.host_tid.store(static_cast<uint32_t>(host_tid),
                     std::memory_order_relaxed);
  struct CpuTidGuard {
    GuestCpuTidRegistry& registry;
    int32_t tid;
    CpuTidGuard(GuestCpuTidRegistry& reg, int32_t t) : registry(reg), tid(t) {
      registry.RegisterTid(tid);
    }
    ~CpuTidGuard() { registry.UnregisterTid(tid); }
  } tid_guard(cpu_tid_registry_, host_tid);
  // Adopt this host thread's stack as this CPU's idle fiber.
  cpu.idle_fiber = xe::threading::Fiber::CreateFromThread();
  XELOGI("GuestScheduler: CPU {} dispatch loop started", cpu_index);

  while (!shutting_down_.load()) {
    if (stop_world_requested_.load(std::memory_order_acquire)) {
      bool can_park_cpu = false;
      {
        std::lock_guard<std::mutex> lock(lock_);
        can_park_cpu = !HasUncheckpointableOnCpuLocked(cpu_index);
      }
      if (can_park_cpu) {
        std::unique_lock<std::mutex> pause_lock(pause_mutex_);
        if (stop_world_requested_.load(std::memory_order_acquire) &&
            !shutting_down_.load()) {
          pause_parked_count_.fetch_add(1, std::memory_order_acq_rel);
          pause_cv_.notify_all();
          pause_cv_.wait(pause_lock, [this]() {
            return !stop_world_requested_.load(std::memory_order_acquire) ||
                   shutting_down_.load(std::memory_order_acquire);
          });
          pause_parked_count_.fetch_sub(1, std::memory_order_acq_rel);
          pause_cv_.notify_all();
          continue;
        }
      }
    }
    if (cpu_index == 0) {
      ReportStatsIfDue();
    }
    // Re-poll blocked waiters on a timer even while other fibers run, or a
    // busy fiber that rarely waits would starve them. The timer runs at what
    // the parked waiters actually need, a wake skips it entirely.
    uint64_t now = Clock::QueryHostUptimeMillis();
    bool poked = cpu.repoll_now.exchange(false, std::memory_order_relaxed);
    if (poked || now >= cpu.next_timed_repoll_ms) {
      RereadyBlocked(cpu_index, poked);
    }

    XThread* next = DequeueReady(cpu_index);
    if (next) {
      // Honor an affinity change that landed while it was queued or running
      // here. Safe now, an off-CPU thread's context is saved.
      int home = CpuOf(next);
      auto& links = next->scheduler_links();
      if (home != cpu_index &&
          !links.terminate_pending.load(std::memory_order_relaxed)) {
        {
          std::lock_guard<std::mutex> lock(lock_);
          links.running = false;
          links.queued = true;
          links.cpu = home;
          LinkReadyLocked(cpus_[home], next, TakeHeadRequeue(links));
        }
        if (cpus_[home].parked.load()) {
          WakeCpu(home);
        }
        XELOGD("GuestScheduler: migrated tid={:08X} to CPU {}",
               next->thread_id(), home);
        continue;
      }
      // A suspend landing while the thread ran or was queued takes effect here.
      if (next->suspend_count() > 0 && ParkSuspended(next, cpu_index)) {
        continue;
      }
      cpu.exited_thread = nullptr;
      SwitchTo(next);
      if (cpu.exited_thread) {
        // On the idle fiber with the exited fiber parked on its final yield, so
        // reclaiming never frees a stack still in use.
        XThread* dead = cpu.exited_thread;
        cpu.exited_thread = nullptr;
        dead->ReclaimExited();
      }
      continue;
    }

    // Nothing ready, so sleep until the next re-poll if waiters are blocked (a
    // MarkReady wakes us sooner), otherwise idle until something is runnable.
    // Park before re-checking the queues, so a wake that saw parked still
    // false is caught here instead of slept through.
    cpu.parked.store(true);
    bool have_blocked;
    bool have_work;
    {
      std::lock_guard<std::mutex> lock(lock_);
      have_blocked = cpu.blocked_head != nullptr;
      have_work = cpu.ready_summary.load(std::memory_order_relaxed) != 0 ||
                  cpu.repoll_now.load(std::memory_order_relaxed);
    }
    if (have_work) {
      cpu.parked.store(false);
      continue;
    }
    if (!have_blocked) {
      if (dispatched_any_.load()) {
        xe::threading::Wait(cpu.ready_event.get(), false);
        cpu.parked.store(false);
        continue;
      }
      // Nothing has ever run, so poll instead of sleeping forever and say so.
      xe::threading::Wait(cpu.ready_event.get(), false,
                          std::chrono::seconds(1));
      cpu.parked.store(false);
      bool warned = false;
      if (!dispatched_any_.load() && !IsPausedOrInitialPrecompiling() &&
          never_dispatched_warned_.compare_exchange_strong(warned, true)) {
        XELOGW(
            "GuestScheduler: no guest fiber dispatched after 1s, every guest "
            "thread is unqueued (created suspended and never resumed?)");
      }
      continue;
    }
    now = Clock::QueryHostUptimeMillis();
    uint64_t due = cpu.next_timed_repoll_ms;
    uint64_t sleep_ms = due > now ? due - now : 0;
    xe::threading::Wait(cpu.ready_event.get(), false,
                        std::chrono::milliseconds(sleep_ms));
    cpu.parked.store(false);
    stats_.idle_wakes.fetch_add(1, std::memory_order_relaxed);
  }
  XELOGI("GuestScheduler: CPU {} dispatch loop exited (shutting_down={})",
         cpu_index, shutting_down_.load());
}

void GuestScheduler::EnterBackgroundMode() {
  if (!started_.load() || !background_ticks_) {
    return;
  }
  // The mask names guest CPUs (the console's 6 hardware threads, so higher
  // bits name none). With fewer dispatch CPUs than guest ones
  // (guest_scheduler_dispatch_cpus), the window opens on the dispatch CPU each
  // background guest CPU runs on.
  uint32_t guest_processors = kernel_state_->GetBackgroundProcessors();
  uint32_t processors = 0;
  for (uint32_t guest_cpu = 0; guest_cpu < uint32_t(kMaxCpus); ++guest_cpu) {
    if (guest_processors & (uint32_t(1) << guest_cpu)) {
      processors |= uint32_t(1) << DispatchCpuOf(uint8_t(guest_cpu));
    }
  }
  uint64_t now = Clock::host_tick_count_raw();
  bool opened = false;
  std::lock_guard<std::mutex> lock(lock_);
  for (int i = 0; i < kMaxCpus; ++i) {
    if (!(processors & (uint32_t(1) << i))) {
      continue;
    }
    Cpu& cpu = cpus_[i];
    if (now < cpu.background_next_tick) {
      continue;
    }
    cpu.background_until_tick = now + background_ticks_;
    cpu.background_next_tick = now + background_period_ticks_;
    opened = true;
    // Bump a runner the window locks out so the band change lands now rather
    // than at its next slice end. Not a slice it ran out, so no decay.
    XThread* running = cpu.current_thread;
    if (!running || !(cpu.ready_summary & kBackgroundReadyMask)) {
      continue;
    }
    uint32_t running_bit = uint32_t(1) << ClampPriority(running->priority());
    if (!(running_bit & kBackgroundReadyMask)) {
      running->scheduler_links().repoll_preempt = true;
      running->thread_state()->context()->preempt_requested = 1;
    }
  }
  if (opened) {
    stats_.background_windows.fetch_add(1, std::memory_order_relaxed);
  }
}

void GuestScheduler::ReportStatsIfDue() {
  if (!cvars::guest_scheduler_stats) {
    return;
  }
  uint64_t now_ms = Clock::QueryHostUptimeMillis();
  if (now_ms - stats_last_report_ms_ < 1000) {
    return;
  }
  const uint64_t interval_ms = now_ms - stats_last_report_ms_;
  stats_last_report_ms_ = now_ms;
  auto take = [](std::atomic<uint64_t>& v) {
    return v.exchange(0, std::memory_order_relaxed);
  };
  uint64_t repolls = take(stats_.repolls);
  uint64_t rereadied = take(stats_.rereadied);
  uint64_t backstop_rescues = take(stats_.backstop_rescues);
  uint64_t idle_wakes = take(stats_.idle_wakes);
  uint64_t switches = take(stats_.switches);
  uint64_t forced = take(stats_.forced_preempts);
  uint64_t yield_downs = take(stats_.yield_downs);
  uint64_t starved = take(stats_.starvation_yields);
  uint64_t bg_windows = take(stats_.background_windows);
  uint64_t bg_picks = take(stats_.background_picks);
  uint64_t rw_ticks = take(stats_.ready_wait_ticks);
  uint64_t rw_count = take(stats_.ready_wait_count);
  uint64_t rw_max = take(stats_.ready_wait_max_ticks);
  uint64_t io_calls = take(stats_.io_calls);
  uint64_t io_queue = take(stats_.io_queue_ns);
  uint64_t io_run = take(stats_.io_run_ns);
  uint64_t io_queue_max = take(stats_.io_queue_max_ns);
  uint64_t io_peak = take(stats_.io_peak_inflight);
  double ticks_per_us = ticks_per_us_ > 0.0 ? ticks_per_us_ : 1.0;
  auto to_us = [ticks_per_us](uint64_t ticks) {
    return uint64_t(double(ticks) / ticks_per_us);
  };
  XELOGI(
      "GuestScheduler: repolls {}/s (rereadied {}, backstop rescues {}), idle "
      "wakes {}, switches {}, forced preempts {}, yields down {} (starvation "
      "{}), background {} windows {} picks, ready wait avg {} us max {} us | "
      "io {} calls, queued avg {} us max {} us, ran avg {} us, pool {} "
      "threads peak {} in flight",
      repolls, rereadied, backstop_rescues, idle_wakes, switches, forced,
      yield_downs, starved, bg_windows, bg_picks,
      rw_count ? to_us(rw_ticks / rw_count) : 0, to_us(rw_max), io_calls,
      io_calls ? to_us(io_queue / io_calls) : 0, to_us(io_queue_max),
      io_calls ? to_us(io_run / io_calls) : 0,
      io_pool_size_.load(std::memory_order_relaxed), io_peak);
  uint64_t drive_waits = take(stats_.drive_waits);
  uint64_t drive_ms = take(stats_.drive_wait_ms);
  uint64_t drive_max_ms = take(stats_.drive_wait_max_ms);
  uint64_t pended = take(stats_.file_pended);
  uint64_t cancelled = take(stats_.file_cancelled);
  uint64_t apc_inline = take(stats_.file_apc_inline);
  uint64_t parks = take(stats_.io_parks);
  uint64_t park_ticks = take(stats_.io_park_ticks);
  uint64_t park_max = take(stats_.io_park_max_ticks);
  uint64_t dpcs = take(stats_.targeted_dpcs);
  uint64_t dpc_max = take(stats_.targeted_dpc_max_ticks);
  XELOGI(
      "GuestScheduler: storage timing waits {} (avg {} ms, max {} ms), file "
      "requests pended {} cancelled {} inline from a user APC {}, I/O parks "
      "{} (avg {} us, max {} us), targeted DPCs {} (max {} us)",
      drive_waits, drive_waits ? drive_ms / drive_waits : 0, drive_max_ms,
      pended, cancelled, apc_inline, parks,
      parks ? to_us(park_ticks / parks) : 0, to_us(park_max), dpcs,
      to_us(dpc_max));
  ReportThreadPlacement(interval_ms);
}

// The host core each scheduler thread last ran on, and its load since the
// previous report, from /proc. On a big.LITTLE SoC this shows whether the
// dispatch threads got the big cores.
void GuestScheduler::ReportThreadPlacement(uint64_t interval_ms) {
#if XE_PLATFORM_LINUX
  static const long clock_ticks = sysconf(_SC_CLK_TCK);
  std::string line;
  size_t slot = 0;
  auto add = [&](const std::string& label, uint32_t tid) {
    uint64_t& last_ticks = stats_thread_cpu_ticks_[slot++];
    if (!tid) {
      return;
    }
    char path[48];
    std::snprintf(path, sizeof(path), "/proc/self/task/%u/stat", tid);
    FILE* file = std::fopen(path, "r");
    if (!file) {
      return;
    }
    char buf[512];
    size_t length = std::fread(buf, 1, sizeof(buf) - 1, file);
    std::fclose(file);
    buf[length] = '\0';
    // The fields after the name, which is in parentheses and may hold spaces,
    // start at field 3: utime is field 14, stime 15, processor 39.
    char* fields = std::strrchr(buf, ')');
    if (!fields || !fields[1]) {
      return;
    }
    uint64_t ticks = 0;
    int core = -1;
    char* save = nullptr;
    int field = 3;
    for (char* token = strtok_r(fields + 2, " ", &save); token;
         token = strtok_r(nullptr, " ", &save), ++field) {
      if (field == 14 || field == 15) {
        ticks += std::strtoull(token, nullptr, 10);
      } else if (field == 39) {
        core = std::atoi(token);
        break;
      }
    }
    uint64_t load = 0;
    if (last_ticks && clock_ticks > 0 && interval_ms) {
      load = (ticks - last_ticks) * 100000 /
             (uint64_t(clock_ticks) * interval_ms);
    }
    last_ticks = ticks;
    line += fmt::format(" {}@{} {}%", label, core, load);
  };
  for (int i = 0; i < kMaxCpus; ++i) {
    add("cpu" + std::to_string(i),
        cpus_[i].host_tid.load(std::memory_order_relaxed));
  }
  add("io", io_thread_tid_.load(std::memory_order_relaxed));
  for (size_t i = 0; i < kMaxIoPoolThreads; ++i) {
    add("pool" + std::to_string(i),
        io_pool_tids_[i].load(std::memory_order_relaxed));
  }
  XELOGI("GuestScheduler: threads (core, load):{}", line);
#endif  // XE_PLATFORM_LINUX
}

// Names what a fiber is parked on, for the no-progress dump.
static const char* WaitObjectKind(XObject* object) {
  if (!object) {
    return "none";
  }
  switch (object->type()) {
    case XObject::Type::Event:
      return "event";
    case XObject::Type::Semaphore:
      return "semaphore";
    case XObject::Type::Mutant:
      return "mutant";
    case XObject::Type::Thread:
      return "thread";
    case XObject::Type::Timer:
      return "timer";
    default:
      return "other";
  }
}

namespace {
const char* CooperativeWaitKindName(uint8_t kind) {
  switch (static_cast<XThread::CooperativeWaitKind>(kind)) {
    case XThread::CooperativeWaitKind::kSingle:
      return "single";
    case XThread::CooperativeWaitKind::kMultiAny:
      return "multi-any";
    case XThread::CooperativeWaitKind::kMultiAll:
      return "multi-all";
    case XThread::CooperativeWaitKind::kDelay:
      return "delay";
    case XThread::CooperativeWaitKind::kFence:
      return "fence";
    default:
      return "none";
  }
}

// "multi-any[4] handles=F8000030,F8000034,..." - the handles cross-reference
// against the signal ring dumped alongside.
std::string FormatWaitShape(const XThread::SchedulerLinks& links) {
  std::string out = CooperativeWaitKindName(links.wait_kind);
  if (!links.wait_handle_count) {
    return out;
  }
  out += fmt::format("[{}] handles=", links.wait_handle_count);
  uint32_t shown = links.wait_handle_count < 8 ? links.wait_handle_count : 8;
  for (uint32_t i = 0; i < shown; ++i) {
    out += fmt::format("{}{:08X}", i ? "," : "", links.wait_handles[i]);
  }
  if (links.wait_handle_count > shown) {
    out += ",...";
  }
  return out;
}
}  // namespace

WatchdogTickInput GuestScheduler::SampleWatchdogInput() const {
  WatchdogTickInput input{};
  input.guest_time_hold_count = Clock::GuestTimeHoldCount();
  input.dispatched_any = dispatched_any_.load(std::memory_order_acquire);
  input.frame_number = xe::logging::GetFrameNumber();
  if (kernel_state_) {
    if (Emulator* emu = kernel_state_->emulator()) {
      input.is_paused = emu->is_paused();
      if (cpu::Processor* proc = emu->processor()) {
        if (cpu::backend::Backend* backend = proc->backend()) {
          if (cpu::backend::CodeCache* cache = backend->code_cache()) {
            input.active_code_emitters = cache->active_emitters();
            input.code_compile_epoch = cache->compilation_epoch();
          }
        }
      }
    }
  }
  return input;
}

bool GuestScheduler::IsPausedOrInitialPrecompiling() const {
  const WatchdogTickInput input = SampleWatchdogInput();
  return input.is_paused || input.guest_time_hold_count > 0 ||
         (input.frame_number == 0 && input.active_code_emitters > 0);
}

void GuestScheduler::ReportNoProgress() {
  XELOGW(
      "GuestScheduler: no guest frame presented in {} watchdog ticks while the "
      "dispatch threads keep switching. Every fiber below is waiting on "
      "something none of them is producing:",
      watchdog_progress_.no_progress_ticks);
  uint64_t now_ms = Clock::QueryHostUptimeMillis();
  std::lock_guard<std::mutex> lock(lock_);
  for (int i = 0; i < kMaxCpus; ++i) {
    Cpu& cpu = cpus_[i];
    if (XThread* running = cpu.current_thread) {
      auto* context = running->thread_state()->context();
      // In user code r13 is not the KPCR, and the membase is user mode's.
      const std::string irql = WatchdogIrql(running);
      XELOGW(
          "  CPU {} running tid={:08X} '{}' prio={} last_safepoint={:08X} "
          "lr={:08X} irql={} preempt_requested={} ready_summary={:#x}",
          i, running->thread_id(), running->thread_name(),
          ClampPriority(running->priority()),
          uint32_t(context->last_safepoint_pc), uint32_t(context->lr),
          irql,
          uint32_t(context->preempt_requested),
          cpu.ready_summary.load(std::memory_order_relaxed));
    } else {
      XELOGW("  CPU {} idle, ready_summary={:#x}", i,
             cpu.ready_summary.load(std::memory_order_relaxed));
    }
    // Parked fibers are the interesting half: the cycle is whatever they are
    // all waiting for.
    int listed = 0;
    for (XThread* t = cpu.blocked_head; t && listed < 8;
         t = t->scheduler_links().ready_next, ++listed) {
      auto& links = t->scheduler_links();
      XObject* obj = t->cooperative_wait_object();
      auto* context = t->thread_state()->context();
      int64_t due_in = links.wait_deadline_ms
                           ? int64_t(links.wait_deadline_ms) - int64_t(now_ms)
                           : -1;
      XELOGW(
          "    blocked tid={:08X} '{}' last_safepoint={:08X} lr={:08X} on {} "
          "obj={} wait={} gated={} alertable={} epoch={} deadline_in_ms={}",
          t->thread_id(), t->thread_name(),
          uint32_t(context->last_safepoint_pc), uint32_t(context->lr),
          WaitObjectKind(obj), static_cast<const void*>(obj),
          FormatWaitShape(links), links.wait_gated ? 1 : 0,
          links.wait_alertable ? 1 : 0, links.wait_epoch, due_in);
    }
    // Ready-but-not-running fibers matter too: a queue that never drains
    // means the CPU is rotating between the same few spinners.
    for (int prio = 31; prio >= 0; --prio) {
      for (XThread* t = cpu.ready_head[prio]; t;
           t = t->scheduler_links().ready_next) {
        auto* context = t->thread_state()->context();
        XELOGW(
            "    ready   tid={:08X} '{}' last_safepoint={:08X} lr={:08X} "
            "prio={}",
            t->thread_id(), t->thread_name(),
            uint32_t(context->last_safepoint_pc), uint32_t(context->lr), prio);
      }
    }
  }
  // The other half of the picture: what was actually signalled recently. A
  // handle the fibers above wait on that never appears here names the producer
  // that stopped; one that appears repeatedly while a waiter stays parked
  // points at the wake being lost instead of never sent.
  auto signals = XObject::RecentCooperativeSignals(64);
  if (signals.empty()) {
    XELOGW("  recent cooperative signals: none recorded");
    return;
  }
  XELOGW("  last {} cooperative signals (oldest first):", signals.size());
  for (const auto& rec : signals) {
    XELOGW("    #{} handle={:08X} type={} by_tid={:08X} lr={:08X} uptime_ms={}",
           rec.seq, rec.handle, uint32_t(rec.type), rec.signaler_thread,
           rec.signaler_lr, rec.uptime_ms);
  }
}

void GuestScheduler::WatchdogLoop() {
  // Microseconds, not milliseconds: an integer division to ms floors every
  // sub-millisecond quantum to the same 1 ms tick, so the setting would stop
  // meaning anything below 1000. The host still adds wakeup slack, so a short
  // quantum is a target rather than a guarantee.
  uint64_t period_us = cvars::guest_scheduler_quantum_us;
  if (period_us < kMinWatchdogPeriodUs) {
    period_us = kMinWatchdogPeriodUs;
  }
  while (!shutting_down_.load()) {
    if (period_us >= 1000) {
      // Event wait so Shutdown's Set is observed immediately.
      xe::threading::Wait(watchdog_event_.get(), false,
                          std::chrono::milliseconds(period_us / 1000));
    } else {
      // Wait only takes milliseconds, so a sub-millisecond period sleeps
      // instead. Shutdown latency is then bounded by the period itself.
      xe::threading::PreciseSleep(std::chrono::microseconds(period_us));
    }
    if (shutting_down_.load()) {
      break;
    }
    if (watchdog_paused_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> pause_lock(pause_mutex_);
      watchdog_in_pause_ = true;
      pause_cv_.notify_all();
      pause_cv_.wait(pause_lock, [this]() {
        return !watchdog_paused_.load(std::memory_order_acquire) ||
               shutting_down_.load(std::memory_order_acquire);
      });
      watchdog_in_pause_ = false;
      pause_cv_.notify_all();
      continue;
    }
    // No-progress detection, outside lock_ (ReportNoProgress takes it).
    // Suspended while paused, while guest time is held (e.g. synchronous
    // pipeline compile), or during active frame-0 JIT precompilation so pauses
    // and boot precompile bursts do not emit false-positive wedge dumps.
    const WatchdogTickInput tick_input = SampleWatchdogInput();
    const WatchdogTickDecision decision = EvaluateWatchdogProgress(
        watchdog_progress_, tick_input, kNoProgressReportTicks);
    if (decision.should_report_no_progress) {
      ReportNoProgress();
    }

    uint64_t now = Clock::host_tick_count_raw();
    std::lock_guard<std::mutex> lock(lock_);
    for (int i = 0; i < kMaxCpus; ++i) {
      XThread* running = cpus_[i].current_thread;
      if (!decision.paused_or_held && running &&
          now >= cpus_[i].quantum_deadline_tick) {
        running->thread_state()->context()->preempt_requested = 1;
      }
      // Stall detector: a dispatch count that has not moved for a whole
      // window separates the wedge modes - flag still set means the fiber
      // never reaches a safepoint or declines each one (see irql_defers and
      // lock_defers), flag cleared means it yields but makes no progress.
      uint64_t seq = cpus_[i].switch_seq.load(std::memory_order_relaxed);
      if (!EvaluateWatchdogCpuStallTick(decision.suspended, running != nullptr,
                                        seq, stall_last_seq_[i],
                                        stall_ticks_[i], stall_reported_[i],
                                        kStallReportTicks)) {
        continue;
      }
      auto* context = running->thread_state()->context();
      // In user code r13 is not the KPCR, and the membase is user mode's.
      const std::string irql = WatchdogIrql(running);
      XELOGW(
          "GuestScheduler: CPU {} has not switched fibers in {} watchdog "
          "ticks. Running tid={:08X} '{}' prio={} last_safepoint={:08X} "
          "lr={:08X} irql={} preempt_requested={} irql_defers={} "
          "lock_defers={} ready_summary={:#x}",
          i, stall_ticks_[i], running->thread_id(), running->thread_name(),
          ClampPriority(running->priority()),
          uint32_t(context->last_safepoint_pc), uint32_t(context->lr),
          irql,
          uint32_t(context->preempt_requested),
          running->scheduler_links().preempt_defers_irql,
          running->scheduler_links().preempt_defers_lock,
          cpus_[i].ready_summary.load(std::memory_order_relaxed));
    }
  }
}

bool GuestScheduler::HasUncheckpointableOnCpuLocked(int cpu_index) const {
  const Cpu& cpu = cpus_[cpu_index];
  if (cpu.current_thread && !cpu.current_thread->IsCheckpointable()) {
    return true;
  }
  for (int prio = 0; prio < 32; ++prio) {
    for (XThread* t = cpu.ready_head[prio]; t;
         t = t->scheduler_links().ready_next) {
      if (!t->IsCheckpointable()) {
        return true;
      }
    }
  }
  for (XThread* t = cpu.blocked_head; t; t = t->scheduler_links().ready_next) {
    if (!t->IsCheckpointable()) {
      return true;
    }
  }
  return false;
}

void GuestScheduler::Pause() {
  if (!started_.load() || shutting_down_.load() || stopped_.load()) {
    return;
  }
  if (world_paused_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  watchdog_paused_.store(true, std::memory_order_release);
  if (watchdog_event_) {
    watchdog_event_->Set();
  }
  stop_world_requested_.store(true, std::memory_order_release);

  auto poke_all_cpus = [this]() {
    {
      std::lock_guard<std::mutex> lock(lock_);
      for (int i = 0; i < kMaxCpus; ++i) {
        if (XThread* running = cpus_[i].current_thread) {
          running->thread_state()->context()->preempt_requested = 1;
        }
      }
    }
    for (int i = 0; i < kMaxCpus; ++i) {
      WakeCpu(i);
    }
  };

  auto io_all_idle = [this]() -> bool {
    {
      std::lock_guard<std::mutex> lock(io_lock_);
      if (io_worker_busy_.load(std::memory_order_acquire) || !io_queue_.empty()) {
        return false;
      }
    }
    {
      std::lock_guard<std::mutex> lock(io_pool_lock_);
      if (io_pool_busy_ != 0 || !io_pool_queue_.empty()) {
        return false;
      }
    }
    return true;
  };

  poke_all_cpus();
  uint32_t stall_iters = 0;
  while (!shutting_down_.load()) {
    if (pause_parked_count_.load(std::memory_order_acquire) ==
            uint32_t(kMaxCpus) &&
        io_all_idle()) {
      break;
    }
    {
      // Pool workers notify while holding io_pool_lock_. Inspect I/O only
      // outside pause_mutex_; the bounded wait also drives CPU preemption.
      std::unique_lock<std::mutex> pause_lock(pause_mutex_);
      pause_cv_.wait_for(pause_lock, std::chrono::milliseconds(2));
    }
    if (pause_parked_count_.load(std::memory_order_acquire) ==
            uint32_t(kMaxCpus) &&
        io_all_idle()) {
      break;
    }
    ++stall_iters;
    if ((stall_iters % 2) == 0 &&
        pause_parked_count_.load(std::memory_order_acquire) <
            uint32_t(kMaxCpus)) {
      // A running CPU may be spinning at IRQL >= 2 or under a guest lock held
      // by a ready fiber parked on another CPU. Briefly release the barrier so
      // the holder runs and drops the lock/IRQL.
      stop_world_requested_.store(false, std::memory_order_release);
      pause_cv_.notify_all();
      for (int i = 0; i < kMaxCpus; ++i) {
        WakeCpu(i);
      }
      xe::threading::Sleep(std::chrono::milliseconds(1));
      stop_world_requested_.store(true, std::memory_order_release);
    }
    poke_all_cpus();
    if (stall_iters == 2500) {
      XELOGW(
          "GuestScheduler::Pause: waiting >5s for all CPUs/I/O to park "
          "(parked={}/{})",
          pause_parked_count_.load(std::memory_order_relaxed), kMaxCpus);
    }
  }

  // Park the watchdog and I/O workers too while all guest CPUs are quiescent.
  if (watchdog_thread_) {
    std::unique_lock<std::mutex> pause_lock(pause_mutex_);
    pause_cv_.wait(pause_lock, [this]() {
      return watchdog_in_pause_ || shutting_down_.load();
    });
  }
  io_paused_.store(true, std::memory_order_release);
  if (io_event_) {
    io_event_->Set();
  }
  {
    std::lock_guard<std::mutex> lock(io_pool_lock_);
    io_pool_cv_.notify_all();
  }
  if (io_started_.load()) {
    std::unique_lock<std::mutex> pause_lock(pause_mutex_);
    pause_cv_.wait(pause_lock, [this]() {
      if (shutting_down_.load()) {
        return true;
      }
      const bool serial_ok =
          !io_thread_ || io_worker_parked_.load(std::memory_order_acquire);
      const size_t pool_total = io_pool_size_.load(std::memory_order_acquire);
      const size_t pool_parked =
          io_pool_parked_.load(std::memory_order_acquire);
      return serial_ok && pool_parked == pool_total;
    });
  }
}

void GuestScheduler::Resume() {
  if (!world_paused_.load(std::memory_order_acquire)) {
    return;
  }
  {
    std::lock_guard<std::mutex> pause_lock(pause_mutex_);
    io_paused_.store(false, std::memory_order_release);
    watchdog_paused_.store(false, std::memory_order_release);
    stop_world_requested_.store(false, std::memory_order_release);
  }
  if (io_event_) {
    io_event_->Set();
  }
  {
    std::lock_guard<std::mutex> lock(io_pool_lock_);
    io_pool_cv_.notify_all();
  }
  pause_cv_.notify_all();
  if (watchdog_event_) {
    watchdog_event_->Set();
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    WakeCpu(i);
  }
  if (started_.load() && !shutting_down_.load()) {
    std::unique_lock<std::mutex> pause_lock(pause_mutex_);
    pause_cv_.wait(pause_lock, [this]() {
      return pause_parked_count_.load(std::memory_order_acquire) == 0 ||
             shutting_down_.load();
    });
  }
  world_paused_.store(false, std::memory_order_release);
}

void GuestScheduler::PrepareForRestore() {
  std::vector<XThread*> detached;
  {
    std::lock_guard<std::mutex> lock(lock_);
    auto drain = [&detached](XThread*& head, XThread*& tail) {
      for (XThread* t = head; t;) {
        auto& links = t->scheduler_links();
        XThread* next = links.ready_next;
        links.queued = false;
        links.blocked = false;
        links.suspended = false;
        links.running = false;
        links.ready_next = nullptr;
        detached.push_back(t);
        t = next;
      }
      head = nullptr;
      tail = nullptr;
    };
    for (int i = 0; i < kMaxCpus; ++i) {
      Cpu& cpu = cpus_[i];
      for (int prio = 0; prio < 32; ++prio) {
        drain(cpu.ready_head[prio], cpu.ready_tail[prio]);
      }
      cpu.ready_summary.store(0, std::memory_order_relaxed);
      drain(cpu.blocked_head, cpu.blocked_tail);
      drain(cpu.suspended_head, cpu.suspended_tail);
      if (cpu.exited_thread) {
        detached.push_back(cpu.exited_thread);
        cpu.exited_thread = nullptr;
      }
      cpu.yield_to_other = nullptr;
      cpu.current_thread = nullptr;
      cpu.has_blocked.store(false, std::memory_order_relaxed);
      cpu.repoll_now.store(false, std::memory_order_relaxed);
      cpu.background_until_tick = 0;
      cpu.background_next_tick = 0;
      cpu.next_force_repoll_ms = 0;
      cpu.next_timed_repoll_ms = 0;
      cpu.max_blocked_prio = -1;
      stall_last_seq_[i] = cpu.switch_seq.load(std::memory_order_relaxed);
      stall_ticks_[i] = 0;
      stall_reported_[i] = false;
    }
    backstop_rescue_window_ms_ = 0;
    backstop_rescue_count_ = 0;
    watchdog_progress_.last_frame_number = xe::logging::GetFrameNumber();
    watchdog_progress_.no_progress_ticks = 0;
    watchdog_progress_.no_progress_reported = false;
  }
  for (XThread* t : detached) {
    XObject::AbandonCooperativeWait(t);
    t->ReclaimExited();
  }
}

void GuestScheduler::EnqueueRestoredThread(XThread* thread) {
  if (!thread || !thread->fiber()) {
    return;
  }
  if (thread->guest_object<X_KTHREAD>()->thread_state ==
      KTHREAD_STATE_TERMINATED) {
    return;
  }
  auto& links = thread->scheduler_links();
  const bool never_started_suspended =
      !links.has_run &&
      (thread->creation_params()->creation_flags & X_CREATE_SUSPENDED) != 0 &&
      thread->suspend_count() > 0;
  if (never_started_suspended) {
    links.queued = false;
    links.blocked = false;
    links.suspended = false;
    links.running = false;
    links.ready_next = nullptr;
    return;
  }

  std::lock_guard<std::mutex> lock(lock_);
  const int cpu_index = CpuOf(thread);
  Cpu& cpu = cpus_[cpu_index];
  links.cpu = cpu_index;
  links.ready_next = nullptr;
  links.running = false;
  links.blocked = false;
  links.quantum_deadline_tick = 0;
  if (links.suspended || thread->suspend_count() > 0) {
    links.queued = false;
    links.suspended = true;
    LinkTailLocked(cpu.suspended_head, cpu.suspended_tail, thread);
  } else {
    links.suspended = false;
    links.queued = true;
    LinkReadyLocked(cpu, thread, TakeHeadRequeue(links));
  }
}

}  // namespace kernel
}  // namespace xe
