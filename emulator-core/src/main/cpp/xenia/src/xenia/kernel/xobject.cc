/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xsocket.h"
#include "xenia/kernel/xobject.h"

#include <algorithm>
#include <array>
#include <optional>

#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/logging.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/kernel/guest_scheduler.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_private.h"
#include "xenia/kernel/xenumerator.h"
#include "xenia/kernel/xevent.h"
#include "xenia/kernel/xfile.h"
#include "xenia/kernel/xiocompletion.h"
#include "xenia/kernel/xmodule.h"
#include "xenia/kernel/xmutant.h"
#include "xenia/kernel/xnotifylistener.h"
#include "xenia/kernel/xsemaphore.h"
#include "xenia/kernel/xsymboliclink.h"
#include "xenia/kernel/xthread.h"
#include "xenia/kernel/xtimer.h"
#include "xenia/xbox.h"

namespace xe {
namespace kernel {

XObject::XObject(Type type)
    : kernel_state_(nullptr), pointer_ref_count_(1), type_(type) {
  handles_.reserve(10);
}

XObject::XObject(KernelState* kernel_state, Type type, bool host_object)
    : kernel_state_(kernel_state),
      type_(type),
      pointer_ref_count_(1),
      guest_object_ptr_(0),
      allocated_guest_object_(false),
      host_object_(host_object) {
  handles_.reserve(10);

  // TODO: Assert kernel_state != nullptr in this constructor.
  if (kernel_state) {
    kernel_state->object_table()->AddHandle(this, nullptr);
  }
}

XObject::~XObject() {
  assert_true(handles_.empty());
  assert_zero(pointer_ref_count_);

  if (allocated_guest_object_) {
    kernel_state_->object_table()->RemoveAllocatedBody(guest_object_ptr_, this);
    uint32_t header_addr = guest_object_ptr_ - sizeof(X_OBJECT_HEADER);
    auto header = memory()->TranslateVirtual<X_OBJECT_HEADER*>(header_addr);

    // Free the object creation info
    if (header->object_type_ptr) {
      memory()->SystemHeapFree(header->object_type_ptr);
    }

    memory()->SystemHeapFree(header_addr - kGuestObjectPrePad);
  }
}

Emulator* XObject::emulator() const { return kernel_state_->emulator_; }
KernelState* XObject::kernel_state() const { return kernel_state_; }
Memory* XObject::memory() const { return kernel_state_->memory(); }

XObject::Type XObject::type() const { return type_; }

void XObject::RetainHandle() {
  kernel_state_->object_table()->RetainHandle(handles_[0]);
}

bool XObject::ReleaseHandle() {
  // FIXME: Return true when handle is actually released.
  return kernel_state_->object_table()->ReleaseHandle(handles_[0]) ==
         X_STATUS_SUCCESS;
}

void XObject::Retain() { ++pointer_ref_count_; }
bool XObject::TryRetain() {
  int32_t count = pointer_ref_count_.load();
  while (count > 0) {
    if (pointer_ref_count_.compare_exchange_weak(count, count + 1)) {
      return true;
    }
  }
  return false;
}

void XObject::Release() {
  if (--pointer_ref_count_ == 0) {
    delete this;
  }
}

X_STATUS XObject::Delete() {
  if (kernel_state_ == nullptr) {
    // Fake return value for api-scanner
    return X_STATUS_SUCCESS;
  } else {
    if (!name_.empty()) {
      kernel_state_->object_table()->RemoveNameMapping(name_);
    }
    return kernel_state_->object_table()->RemoveHandle(handles_[0]);
  }
}

bool XObject::SaveObject(ByteStream* stream) {
  stream->Write<uint32_t>(allocated_guest_object_);
  stream->Write<uint32_t>(guest_object_ptr_);
  stream->Write<bool>(host_object_);
  stream->Write(name_);
  stream->Write<uint32_t>(priority_increment_.load(std::memory_order_relaxed));
  stream->Write<bool>(signal_ring_quiet_);

  stream->Write(uint32_t(handles_.size()));
  if (!handles_.empty()) {
    stream->Write(handles_.data(), handles_.size() * sizeof(X_HANDLE));
  }

  return true;
}

bool XObject::RestoreObject(ByteStream* stream) {
  allocated_guest_object_ = stream->Read<uint32_t>() > 0;
  guest_object_ptr_ = stream->Read<uint32_t>();
  host_object_ = stream->Read<bool>();
  name_ = stream->Read<std::string>();
  priority_increment_.store(stream->Read<uint32_t>(),
                            std::memory_order_relaxed);
  signal_ring_quiet_ = stream->Read<bool>();

  const uint32_t handle_count = stream->Read<uint32_t>();
  handles_.resize(handle_count);
  if (handle_count > 0) {
    stream->Read(handles_.data(), handles_.size() * sizeof(X_HANDLE));
  }

  // Restore our pointer to our handles in the object table.
  for (size_t i = 0; i < handles_.size(); i++) {
    kernel_state_->object_table()->RestoreHandle(handles_[i], this);
  }
  if (!name_.empty() && !handles_.empty()) {
    auto guest_handle = std::ranges::find_if(
        handles_, [](X_HANDLE h) { return !is_handle_host_object(h); });
    kernel_state_->object_table()->AddNameMapping(
        name_, guest_handle != handles_.end() ? *guest_handle : handles_[0]);
  }
  if (allocated_guest_object_) {
    kernel_state_->object_table()->AddAllocatedBody(guest_object_ptr_, this);
  }

  return true;
}

object_ref<XObject> XObject::Restore(KernelState* kernel_state, Type type,
                                     ByteStream* stream) {
  switch (type) {
    case Type::Enumerator:
      return XEnumerator::Restore(kernel_state, stream);
    case Type::Event:
      return XEvent::Restore(kernel_state, stream);
    case Type::File:
      return XFile::Restore(kernel_state, stream);
    case Type::IOCompletion:
      return XIOCompletion::Restore(kernel_state, stream);
    case Type::Module:
      return XModule::Restore(kernel_state, stream);
    case Type::Mutant:
      return XMutant::Restore(kernel_state, stream);
    case Type::NotifyListener:
      return XNotifyListener::Restore(kernel_state, stream);
    case Type::Semaphore:
      return XSemaphore::Restore(kernel_state, stream);
    case Type::Session:
      break;
    case Type::Socket:
      return XSocket::Restore(kernel_state, stream);
    case Type::SymbolicLink:
      return XSymbolicLink::Restore(kernel_state, stream);
    case Type::Thread:
      return XThread::Restore(kernel_state, stream);
    case Type::Timer:
      return XTimer::Restore(kernel_state, stream);
    case Type::Device:
    case Type::Undefined:
      break;
  }

  assert_always("No restore handler exists for this object!");
  return nullptr;
}

void XObject::SetAttributes(uint32_t obj_attributes_ptr) {
  if (!obj_attributes_ptr) {
    return;
  }

  auto name = util::TranslateAnsiStringAddress(
      memory(), xe::load_and_swap<uint32_t>(
                    memory()->TranslateVirtual(obj_attributes_ptr + 4)));
  if (!name.empty()) {
    name_ = std::string(name);
    // A host object's own handle must never reach the guest.
    auto guest_handle = std::ranges::find_if(
        handles_, [](X_HANDLE h) { return !is_handle_host_object(h); });
    kernel_state_->object_table()->AddNameMapping(
        name_, guest_handle != handles_.end() ? *guest_handle : handles_[0]);
  }
}

uint32_t XObject::TimeoutTicksToMs(int64_t timeout_ticks) {
  if (timeout_ticks > 0) {
    // NetDll_WSAWaitForMultipleEvents provides timeout in form of MS.
    return (uint32_t)timeout_ticks;
  } else if (timeout_ticks < 0) {
    // Relative time.
    return (uint32_t)(-timeout_ticks / 10000);  // Ticks -> MS
  } else {
    return 0;
  }
}

namespace {
// Mirror NT-observable KTHREAD wait fields so guest code that inline-reads
// them gets live values. Returns null for non-guest host callers.
X_KTHREAD* WaitEnter(uint32_t wait_reason, uint32_t processor_mode,
                     uint32_t alertable) {
  // Waits can come from non-guest host threads (e.g. waiting on a thread object
  // during teardown), where IsInThread() avoids GetCurrentThread() asserting.
  if (!XThread::IsInThread()) {
    return nullptr;
  }
  XThread* self = XThread::GetCurrentThread();
  auto* kthread = self->guest_object<X_KTHREAD>();
  auto* context = self->thread_state()->context();
  auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
  kthread->thread_state = KTHREAD_STATE_WAITING;
  kthread->wait_irql = kpcr->current_irql;
  kthread->wait_reason = static_cast<uint8_t>(wait_reason);
  kthread->processor_mode = static_cast<uint8_t>(processor_mode);
  kthread->alertable = alertable ? 1 : 0;
  return kthread;
}

void WaitExit(XThread* self, X_KTHREAD* kthread, X_STATUS result) {
  // Runs on every cooperative wait exit, so it is also where the diagnostic
  // wait shape is dropped. Unconditional: a thread that never waits again must
  // not keep reporting a stale handle set.
  if (self) {
    self->clear_cooperative_wait_shape();
  }
  if (!kthread) {
    return;
  }
  kthread->thread_state = KTHREAD_STATE_RUNNING;
  kthread->wait_result = result;
}

// For the host wait paths, which never yield, so the thread_local is live.
void WaitExit(X_KTHREAD* kthread, X_STATUS result) {
  WaitExit(XThread::IsInThread() ? XThread::GetCurrentThread() : nullptr,
           kthread, result);
}

// Drives the cooperative poll-yield loop for a fiber-backed waiter. Repeatedly
// runs |poll| (a zero-timeout acquire returning the terminal X_STATUS on
// success / abandon / failure, or std::nullopt while not yet signaled),
// yielding to the scheduler between attempts via BlockCurrentThread, until it
// resolves, an alertable user APC is pending, or |deadline_ms| (absolute host
// uptime, 0 = infinite) elapses. Polling the host primitive preserves its exact
// acquire semantics, only the blocking is made cooperative. |wait_object| is
// the single object waited on, null for a multi-wait. |self| is the waiting
// fiber, resolved by the caller before the first yield: a thread_local read
// after one resolves against the dispatch thread the fiber entered on, which
// by then may be running another fiber or none. |poll| is told whether the
// waiter has blocked, as only a thread taken out of a wait is boosted.
template <typename PollFn>
X_STATUS CooperativeWait(GuestScheduler* scheduler, XThread* self,
                         X_KTHREAD* kthread, XObject* wait_object,
                         bool alertable, uint64_t deadline_ms, PollFn&& poll,
                         bool interruptible = true) {
  bool parked = false;
  while (true) {
    // Alertable waits return on a queued user APC (the cooperative equivalent
    // of a host alertable-wait wake), then the caller runs xeProcessUserApcs.
    if (alertable && self && self->HasPendingUserApc()) {
      WaitExit(self, kthread, X_STATUS_USER_APC);
      return X_STATUS_USER_APC;
    }
    // Sampled before polling, so a signal landing after a failed poll changes
    // the epoch and the re-poll is not skipped.
    // Sampled before polling, so a signal landing after a failed poll changes
    // it and the re-poll is not skipped. A multi-wait has no single object, so
    // it uses the summed epoch of its set.
    uint32_t wait_epoch = 0;
    if (wait_object) {
      wait_epoch = wait_object->cooperative_signal_epoch();
    } else if (self) {
      wait_epoch = self->cooperative_wait_set_epoch();
    }
    std::optional<X_STATUS> resolved = poll(parked);
    if (resolved) {
      WaitExit(self, kthread, *resolved);
      return *resolved;
    }
    if (deadline_ms != 0 && Clock::QueryHostUptimeMillis() >= deadline_ms) {
      WaitExit(self, kthread, X_STATUS_TIMEOUT);
      return X_STATUS_TIMEOUT;
    }
    scheduler->BlockCurrentThread(deadline_ms, wait_epoch, alertable,
                                  interruptible);
    parked = true;
  }
}

// Signals like KeSetEvent, KeReleaseSemaphore or KeReleaseMutant, updating the
// guest signal_state and waking cooperative waiters.
static X_STATUS SignalObjectCooperatively(XObject* object) {
  switch (object->type()) {
    case XObject::Type::Event:
      static_cast<XEvent*>(object)->Set(0, false);
      return X_STATUS_SUCCESS;
    case XObject::Type::Semaphore: {
      int32_t previous = 0;
      if (!static_cast<XSemaphore*>(object)->ReleaseSemaphore(1, &previous)) {
        return X_STATUS_SEMAPHORE_LIMIT_EXCEEDED;
      }
      return X_STATUS_SUCCESS;
    }
    case XObject::Type::Mutant:
      return static_cast<XMutant*>(object)->ReleaseMutant(0, false, false);
    default:
      XELOGW("SignalAndWait: signal object type {} is not signalable",
             static_cast<uint32_t>(object->type()));
      return X_STATUS_INVALID_HANDLE;
  }
}
}  // namespace

// Stand-in for an object the caller already satisfies, one per wait-array slot
// since a host wait rejects the same handle listed twice.
static xe::threading::WaitHandle* AlwaysSignaledHandle(size_t slot) {
  static const auto pool = []() {
    std::array<std::unique_ptr<xe::threading::Event>, 64> events;
    for (auto& event : events) {
      event = xe::threading::Event::CreateManualResetEvent(true);
    }
    return events;
  }();
  assert_true(slot < pool.size());
  return pool[slot < pool.size() ? slot : 0].get();
}

void CooperativeWaiterFifo::Add(XThread* thread) {
  std::lock_guard<std::mutex> lock(lock_);
  for (auto* w : waiters_) {
    if (w == thread) {
      return;  // already queued
    }
  }
  waiters_.push_back(thread);
}

bool CooperativeWaiterFifo::Remove(XThread* thread) {
  std::lock_guard<std::mutex> lock(lock_);
  for (auto it = waiters_.begin(); it != waiters_.end(); ++it) {
    if (*it == thread) {
      waiters_.erase(it);
      break;
    }
  }
  return !waiters_.empty();
}

bool CooperativeWaiterFifo::MayAcquire(XThread* thread) {
  std::lock_guard<std::mutex> lock(lock_);
  return waiters_.empty() || waiters_.front() == thread;
}

bool CooperativeWaiterFifo::HasWaiters() {
  std::lock_guard<std::mutex> lock(lock_);
  return !waiters_.empty();
}

namespace {
// Signal ring. Small, lock-guarded and write-mostly: it is touched once per
// cooperative wake, which is rare next to the poll traffic it helps explain.
constexpr size_t kSignalRingSize = 256;
std::mutex g_signal_ring_lock;
XObject::SignalRecord g_signal_ring[kSignalRingSize];
uint64_t g_signal_ring_seq = 0;
}  // namespace

void XObject::RecordCooperativeSignal(XObject* object) {
  if (object->signal_ring_quiet_) {
    return;
  }
  SignalRecord rec = {};
  // A signal can trail the handle's removal.
  rec.handle = object->handles().empty() ? 0 : object->handle();
  rec.type = static_cast<uint8_t>(object->type());
  rec.uptime_ms = uint32_t(Clock::QueryGuestUptimeMillis());
  if (XThread::IsInThread()) {
    auto* thread = XThread::GetCurrentThread();
    rec.signaler_thread = thread->handle();
    if (auto* state = thread->thread_state()) {
      rec.signaler_lr = uint32_t(state->context()->lr);
    }
  } else {
    rec.signaler_thread = 0xFFFFFFFF;  // host-side signaller
  }
  std::lock_guard<std::mutex> lock(g_signal_ring_lock);
  rec.seq = ++g_signal_ring_seq;
  g_signal_ring[(rec.seq - 1) % kSignalRingSize] = rec;
}

std::vector<XObject::SignalRecord> XObject::RecentCooperativeSignals(
    size_t max) {
  std::vector<SignalRecord> out;
  std::lock_guard<std::mutex> lock(g_signal_ring_lock);
  uint64_t total = g_signal_ring_seq;
  size_t have = size_t(total < kSignalRingSize ? total : kSignalRingSize);
  size_t want = have < max ? have : max;
  out.reserve(want);
  for (size_t i = have - want; i < have; ++i) {
    out.push_back(g_signal_ring[(total - have + i) % kSignalRingSize]);
  }
  return out;
}

void XObject::WakeCooperativeWaiters() {
  cooperative_signal_epoch_.fetch_add(1);
  RecordCooperativeSignal(this);
  // Wake only the CPUs that can act on this signal instead of every CPU with
  // any blocked thread - broadcast wakes on every semaphore release were most
  // of some titles' kernel time (Eternal Sonata: 69% of CPU in futex wakes
  // and the resulting empty scheduling passes). Every watcher's CPU is woken,
  // not just the permit FIFO front's, which loses the wake whenever that
  // waiter leaves between the signal and its dispatch.
  kernel_state()->guest_scheduler()->WakeForSignal(this);
}

void XObject::EnterCooperativeWait(XThread* thread) {
  if (!thread) {
    return;
  }
  CooperativeWaitBegin(thread);
  thread->set_cooperative_wait_object(this);
}

void XObject::LeaveCooperativeWait(XThread* thread) {
  if (!thread) {
    return;
  }
  thread->set_cooperative_wait_object(nullptr);
  CooperativeWaitEnd(thread);
}

void XObject::AbandonCooperativeWait(XThread* thread) {
  if (!thread) {
    return;
  }
  if (XObject* object = thread->cooperative_wait_object()) {
    object->LeaveCooperativeWait(thread);
  }
  // A terminated fiber exits inside the wait, skipping WaitExit, so the gate
  // pointers into its abandoned wait frame are dropped here.
  thread->clear_cooperative_wait_shape();
}

xe::threading::WaitHandle* XObject::GetWaitHandleForCurrentThread(size_t slot) {
  if (IsReenteredByCurrentThread()) {
    return AlwaysSignaledHandle(slot);
  }
  return GetWaitHandle();
}

X_STATUS XObject::Wait(uint32_t wait_reason, uint32_t processor_mode,
                       uint32_t alertable, uint64_t* opt_timeout,
                       bool interruptible) {
  const uint64_t remaining_host_ms =
      opt_timeout
          ? Clock::ScaleGuestDurationMillis(TimeoutTicksToMs(*opt_timeout))
          : UINT64_MAX;
  return WaitWithRemainingMs(wait_reason, processor_mode, alertable,
                             remaining_host_ms, interruptible);
}

X_STATUS XObject::WaitWithRemainingMs(uint32_t wait_reason,
                                      uint32_t processor_mode,
                                      uint32_t alertable,
                                      uint64_t remaining_host_ms,
                                      bool interruptible) {
  auto wait_handle = GetWaitHandleForCurrentThread(0);
  if (!wait_handle) {
    // Object doesn't support waiting.
    return X_STATUS_SUCCESS;
  }

  if (GuestScheduler::enabled() && XThread::GetCurrentFiberThread()) {
    // Cooperative path: poll the host primitive (preserving its exact
    // semantics) and yield the fiber between polls instead of blocking the
    // dispatch host thread.
    auto* scheduler = kernel_state()->guest_scheduler();
    auto* self = XThread::GetCurrentThread();
    X_KTHREAD* kthread = WaitEnter(wait_reason, processor_mode, alertable);
    const bool has_timeout = remaining_host_ms != UINT64_MAX;
    uint64_t deadline_ms =
        has_timeout ? Clock::QueryHostUptimeMillis() + remaining_host_ms : 0;
    XThread::ScopedCheckpointYield yield_scope(
        self, XThread::CheckpointYieldKind::kSingleWait);
    if (self) {
      auto& d = self->checkpoint_yield();
      if (d.kind == XThread::CheckpointYieldKind::kSingleWait ||
          d.kind == XThread::CheckpointYieldKind::kRtlEnterCriticalSection ||
          d.kind == XThread::CheckpointYieldKind::kXamGetOverlappedResult) {
        d.object_handle = handles_.empty() ? 0 : handle();
        d.wait_reason = wait_reason;
        d.wait_mode = processor_mode;
        d.alertable = alertable != 0;
        d.has_timeout = has_timeout;
        d.deadline_ms = deadline_ms;
      }
    }
    const uint32_t entry_pulse_epoch = cooperative_pulse_epoch();
    EnterCooperativeWait(self);  // FIFO fairness for semaphores
    if (self) {
      const uint32_t wait_handle_id = handles_.empty() ? 0 : handle();
      self->set_cooperative_wait_shape(XThread::CooperativeWaitKind::kSingle,
                                       &wait_handle_id, 1);
    }
    X_STATUS status = CooperativeWait(
        scheduler, self, kthread, this, alertable != 0, deadline_ms,
        [&](bool parked) -> std::optional<X_STATUS> {
          // Released by a pulse that already reset the host primitive.
          if (cooperative_pulse_epoch() != entry_pulse_epoch) {
            if (self) {
              self->BoostOnWake(priority_increment());
            }
            WaitCallback();
            return AcquireStatus();
          }
          // Only the front-of-queue fiber may take a permit (no-op for events).
          if (!CooperativeMayAcquire(self)) {
            return std::nullopt;
          }
          auto poll = xe::threading::Wait(wait_handle, alertable ? true : false,
                                          std::chrono::milliseconds(0));
          switch (poll) {
            case xe::threading::WaitResult::kSuccess: {
              if (self && parked) {
                self->BoostOnWake(priority_increment());
              }
              WaitCallback();
              return AcquireStatus();
            }
            case xe::threading::WaitResult::kUserCallback:
              return X_STATUS_USER_APC;
            case xe::threading::WaitResult::kTimeout:
              return std::nullopt;  // not signaled yet
            default:
            case xe::threading::WaitResult::kAbandoned:
            case xe::threading::WaitResult::kFailed:
              return X_STATUS_ABANDONED_WAIT_0;
          }
        },
        interruptible);
    LeaveCooperativeWait(self);
    return status;
  }

  auto timeout_ms = (remaining_host_ms != UINT64_MAX)
                        ? std::chrono::milliseconds(remaining_host_ms)
                        : std::chrono::milliseconds::max();

  X_KTHREAD* kthread = WaitEnter(wait_reason, processor_mode, alertable);
  xe::threading::WaitResult result;
  if (timeout_ms == std::chrono::milliseconds::max()) {
    // Infinite host wait, e.g. guest code running on the kernel dispatch
    // thread. Tripwire in slices so a deadlock names itself in the log without
    // firing false positives when guest time is held (XSAV / pause / cooldown).
    HostWaitTripwireTracker tripwire(30);
    for (;;) {
      const auto slice = tripwire.BeginSlice(Clock::is_guest_time_held(),
                                             Clock::GuestTimeHoldEpoch());
      result = xe::threading::Wait(wait_handle, alertable ? true : false,
                                   std::chrono::seconds(30));
      if (result != xe::threading::WaitResult::kTimeout) {
        break;
      }
      if (tripwire.OnSliceTimeout(slice, Clock::is_guest_time_held(),
                                  Clock::GuestTimeHoldEpoch())) {
        XELOGW(
            "XObject::Wait: host thread has waited {}s on a {} (tid={:08X})",
            tripwire.waited_seconds(), static_cast<uint32_t>(type()),
            XThread::IsInThread() ? XThread::GetCurrentThread()->thread_id()
                                  : 0);
      }
    }
  } else {
    result =
        xe::threading::Wait(wait_handle, alertable ? true : false, timeout_ms);
  }

  switch (result) {
    case xe::threading::WaitResult::kSuccess:
    case xe::threading::WaitResult::kUserCallback: {
      if (XThread::IsInThread()) {
        XThread::GetCurrentThread()->BoostOnWake(priority_increment());
      }
      if (result == xe::threading::WaitResult::kSuccess) {
        WaitCallback();
        X_STATUS status = AcquireStatus();
        WaitExit(kthread, status);
        return status;
      }
      WaitExit(kthread, X_STATUS_USER_APC);
      return X_STATUS_USER_APC;
    }
    case xe::threading::WaitResult::kTimeout:
      xe::threading::MaybeYield();
      WaitExit(kthread, X_STATUS_TIMEOUT);
      return X_STATUS_TIMEOUT;
    default:
    case xe::threading::WaitResult::kAbandoned:
    case xe::threading::WaitResult::kFailed:
      WaitExit(kthread, X_STATUS_ABANDONED_WAIT_0);
      return X_STATUS_ABANDONED_WAIT_0;
  }
}

X_STATUS XObject::SignalAndWait(XObject* signal_object, XObject* wait_object,
                                uint32_t wait_reason, uint32_t processor_mode,
                                uint32_t alertable, uint64_t* opt_timeout) {
  if (GuestScheduler::enabled() && XThread::GetCurrentFiberThread()) {
    auto* scheduler = wait_object->kernel_state()->guest_scheduler();
    auto* self = XThread::GetCurrentThread();
    X_KTHREAD* kthread = WaitEnter(wait_reason, processor_mode, alertable);
    uint64_t deadline_ms = opt_timeout ? Clock::QueryHostUptimeMillis() +
                                             Clock::ScaleGuestDurationMillis(
                                                 TimeoutTicksToMs(*opt_timeout))
                                       : 0;
    // Queued before the signal so a wake cannot land before we are a waiter.
    const uint32_t entry_pulse_epoch = wait_object->cooperative_pulse_epoch();
    wait_object->EnterCooperativeWait(self);  // FIFO fairness for semaphores
    if (self) {
      const uint32_t wait_handle_id = wait_object->handle();
      self->set_cooperative_wait_shape(XThread::CooperativeWaitKind::kSingle,
                                       &wait_handle_id, 1);
    }
    X_STATUS signal_status = SignalObjectCooperatively(signal_object);
    if (XFAILED(signal_status)) {
      wait_object->LeaveCooperativeWait(self);
      WaitExit(self, kthread, signal_status);
      return signal_status;
    }
    XThread::ScopedCheckpointYield yield_scope(
        self, XThread::CheckpointYieldKind::kSingleWait);
    if (self) {
      auto& d = self->checkpoint_yield();
      d.object_handle =
          wait_object->handles().empty() ? 0 : wait_object->handle();
      d.wait_reason = wait_reason;
      d.wait_mode = processor_mode;
      d.alertable = alertable != 0;
      d.has_timeout = opt_timeout != nullptr;
      d.deadline_ms = deadline_ms;
    }
    X_STATUS status = CooperativeWait(
        scheduler, self, kthread, wait_object, alertable != 0, deadline_ms,
        [&](bool parked) -> std::optional<X_STATUS> {
          // Released by a pulse that already reset the host primitive.
          if (wait_object->cooperative_pulse_epoch() != entry_pulse_epoch) {
            if (self) {
              self->BoostOnWake(wait_object->priority_increment());
            }
            wait_object->WaitCallback();
            return wait_object->AcquireStatus();
          }
          // Only the front-of-queue fiber may take a permit (no-op for events).
          if (!wait_object->CooperativeMayAcquire(self)) {
            return std::nullopt;
          }
          auto poll = xe::threading::Wait(
              wait_object->GetWaitHandleForCurrentThread(0),
              alertable ? true : false, std::chrono::milliseconds(0));
          switch (poll) {
            case xe::threading::WaitResult::kSuccess: {
              if (self && parked) {
                self->BoostOnWake(wait_object->priority_increment());
              }
              wait_object->WaitCallback();
              return wait_object->AcquireStatus();
            }
            case xe::threading::WaitResult::kUserCallback:
              return X_STATUS_USER_APC;
            case xe::threading::WaitResult::kTimeout:
              return std::nullopt;
            default:
            case xe::threading::WaitResult::kAbandoned:
            case xe::threading::WaitResult::kFailed:
              return X_STATUS_ABANDONED_WAIT_0;
          }
        });
    wait_object->LeaveCooperativeWait(self);
    return status;
  }

  auto timeout_ms =
      opt_timeout ? std::chrono::milliseconds(Clock::ScaleGuestDurationMillis(
                        TimeoutTicksToMs(*opt_timeout)))
                  : std::chrono::milliseconds::max();

  X_KTHREAD* kthread = WaitEnter(wait_reason, processor_mode, alertable);
  auto result = xe::threading::SignalAndWait(
      signal_object->GetWaitHandle(),
      wait_object->GetWaitHandleForCurrentThread(0), alertable ? true : false,
      timeout_ms);

  switch (result) {
    case xe::threading::WaitResult::kSuccess:
    case xe::threading::WaitResult::kUserCallback: {
      if (XThread::IsInThread()) {
        XThread::GetCurrentThread()->BoostOnWake(
            wait_object->priority_increment());
      }
      if (result == xe::threading::WaitResult::kSuccess) {
        wait_object->WaitCallback();
        X_STATUS status = wait_object->AcquireStatus();
        WaitExit(kthread, status);
        return status;
      }
      WaitExit(kthread, X_STATUS_USER_APC);
      return X_STATUS_USER_APC;
    }
    case xe::threading::WaitResult::kTimeout:
      xe::threading::MaybeYield();
      WaitExit(kthread, X_STATUS_TIMEOUT);
      return X_STATUS_TIMEOUT;
    default:
    case xe::threading::WaitResult::kAbandoned:
    case xe::threading::WaitResult::kFailed:
      WaitExit(kthread, X_STATUS_ABANDONED_WAIT_0);
      return X_STATUS_ABANDONED_WAIT_0;
  }
}

X_STATUS XObject::WaitMultiple(uint32_t count, XObject** objects,
                               uint32_t wait_type, uint32_t wait_reason,
                               uint32_t processor_mode, uint32_t alertable,
                               uint64_t* opt_timeout) {
  const uint64_t remaining_host_ms =
      opt_timeout
          ? Clock::ScaleGuestDurationMillis(TimeoutTicksToMs(*opt_timeout))
          : UINT64_MAX;
  return WaitMultipleWithRemainingMs(count, objects, wait_type, wait_reason,
                                     processor_mode, alertable,
                                     remaining_host_ms);
}

X_STATUS XObject::WaitMultipleWithRemainingMs(
    uint32_t count, XObject** objects, uint32_t wait_type, uint32_t wait_reason,
    uint32_t processor_mode, uint32_t alertable, uint64_t remaining_host_ms) {
  static constexpr uint32_t kMaxWaitHandles = 64;
  xe::threading::WaitHandle* wait_handles[kMaxWaitHandles];
  // Both the handle array and the stand-in pool are sized for this.
  if (count > kMaxWaitHandles) {
    return X_STATUS_INVALID_PARAMETER;
  }

  // Resolved per caller, so a mutant this thread already owns cannot deadlock
  // a WaitAll on itself.
  auto resolve_handles = [&]() {
    for (size_t i = 0; i < count; ++i) {
      wait_handles[i] = objects[i]->GetWaitHandleForCurrentThread(i);
      assert_not_null(wait_handles[i]);
    }
  };
  resolve_handles();

  if (GuestScheduler::enabled() && count > 0 &&
      XThread::GetCurrentFiberThread()) {
    // Cooperative path: poll (WaitAny/WaitAll at zero timeout, preserving the
    // host primitives' atomic acquire) and yield between polls. WaitMultiple is
    // static, so reach the scheduler through an object.
    auto* scheduler = objects[0]->kernel_state()->guest_scheduler();
    X_KTHREAD* kthread = WaitEnter(wait_reason, processor_mode, alertable);
    const bool has_timeout = remaining_host_ms != UINT64_MAX;
    uint64_t deadline_ms =
        has_timeout ? Clock::QueryHostUptimeMillis() + remaining_host_ms : 0;
    uint32_t entry_pulse_epochs[kMaxWaitHandles];
    uint32_t handle_ids[kMaxWaitHandles];
    for (size_t i = 0; i < count; ++i) {
      entry_pulse_epochs[i] = objects[i]->cooperative_pulse_epoch();
      handle_ids[i] = objects[i]->handle();
    }
    // A multi-wait registers no single wait object, so this is the only
    // record of what it blocks on. It also gates re-polling: only
    // Event/Semaphore/Mutant bump the signal epoch, so a set holding any other
    // type must stay ungated or its transitions wait for the backstop.
    bool gateable_set = count <= 8;
    for (size_t i = 0; gateable_set && i < count; ++i) {
      switch (objects[i]->type()) {
        case XObject::Type::Event:
        case XObject::Type::Semaphore:
        case XObject::Type::Mutant:
          break;
        default:
          gateable_set = false;
          break;
      }
    }
    auto* self = XThread::GetCurrentThread();
    XThread::ScopedCheckpointYield yield_scope(
        self, XThread::CheckpointYieldKind::kMultiWait);
    if (self) {
      auto& d = self->checkpoint_yield();
      d.wait_count = count;
      d.wait_type = wait_type;
      d.wait_reason = wait_reason;
      d.wait_mode = processor_mode;
      d.alertable = alertable != 0;
      d.has_timeout = has_timeout;
      d.deadline_ms = deadline_ms;
      for (uint32_t i = 0; i < count; ++i) {
        d.wait_handles[i] = handle_ids[i];
      }
      self->set_cooperative_wait_shape(
          wait_type ? XThread::CooperativeWaitKind::kMultiAny
                    : XThread::CooperativeWaitKind::kMultiAll,
          handle_ids, count, gateable_set ? objects : nullptr);
    }
    return CooperativeWait(
        scheduler, self, kthread, nullptr, alertable != 0, deadline_ms,
        [&](bool parked) -> std::optional<X_STATUS> {
          resolve_handles();
          if (wait_type) {
            // WaitAny only: WaitAll needs every object signaled at once, which
            // a pulse this waiter already missed cannot give it.
            for (uint32_t i = 0; i < count; ++i) {
              if (objects[i]->cooperative_pulse_epoch() !=
                  entry_pulse_epochs[i]) {
                objects[i]->WaitCallback();
                if (self) {
                  self->BoostOnWake(objects[i]->priority_increment());
                }
                return objects[i]->AcquireStatus() == X_STATUS_SUCCESS
                           ? X_STATUS(i)
                           : X_STATUS(X_STATUS_ABANDONED_WAIT_0 + i);
              }
            }
            auto r = xe::threading::WaitAny(wait_handles, count,
                                            alertable ? true : false,
                                            std::chrono::milliseconds(0));
            switch (r.first) {
              case xe::threading::WaitResult::kSuccess: {
                objects[r.second]->WaitCallback();
                if (self && parked) {
                  self->BoostOnWake(objects[r.second]->priority_increment());
                }
                X_STATUS status = objects[r.second]->AcquireStatus();
                return status == X_STATUS_SUCCESS
                           ? X_STATUS(r.second)
                           : X_STATUS(X_STATUS_ABANDONED_WAIT_0 + r.second);
              }
              case xe::threading::WaitResult::kUserCallback:
                return X_STATUS_USER_APC;
              case xe::threading::WaitResult::kTimeout:
                return std::nullopt;
              case xe::threading::WaitResult::kAbandoned:
                return X_STATUS(X_STATUS_ABANDONED_WAIT_0 + r.second);
              default:
              case xe::threading::WaitResult::kFailed:
                return X_STATUS_UNSUCCESSFUL;
            }
          }
          auto r = xe::threading::WaitAll(wait_handles, count,
                                          alertable ? true : false,
                                          std::chrono::milliseconds(0));
          switch (r) {
            case xe::threading::WaitResult::kSuccess: {
              uint32_t boost_increment = 0;
              X_STATUS status = X_STATUS_SUCCESS;
              for (uint32_t i = 0; i < count; i++) {
                objects[i]->WaitCallback();
                if (objects[i]->AcquireStatus() != X_STATUS_SUCCESS) {
                  status = X_STATUS_ABANDONED_WAIT_0;
                }
                if (objects[i]->priority_increment() > boost_increment) {
                  boost_increment = objects[i]->priority_increment();
                }
              }
              if (self && parked) {
                self->BoostOnWake(boost_increment);
              }
              return status;
            }
            case xe::threading::WaitResult::kUserCallback:
              return X_STATUS_USER_APC;
            case xe::threading::WaitResult::kTimeout:
              return std::nullopt;
            default:
            case xe::threading::WaitResult::kAbandoned:
            case xe::threading::WaitResult::kFailed:
              return X_STATUS_ABANDONED_WAIT_0;
          }
        });
  }

  auto timeout_ms = (remaining_host_ms != UINT64_MAX)
                        ? std::chrono::milliseconds(remaining_host_ms)
                        : std::chrono::milliseconds::max();

  X_KTHREAD* kthread = WaitEnter(wait_reason, processor_mode, alertable);
  X_STATUS status;
  uint32_t boost_increment = 0;
  auto format_wait_multiple_handles = [&]() -> std::string {
    constexpr uint32_t kMaxLoggedHandles = 8;
    std::string out;
    const uint32_t logged = std::min(count, kMaxLoggedHandles);
    for (uint32_t i = 0; i < logged; ++i) {
      if (i > 0) {
        out += ", ";
      }
      const uint32_t h =
          objects[i]->handles().empty() ? 0u : objects[i]->handle();
      out += fmt::format("{:08X}(type={})", h,
                         static_cast<uint32_t>(objects[i]->type()));
    }
    if (count > kMaxLoggedHandles) {
      out += fmt::format(", ... (+{} more)", count - kMaxLoggedHandles);
    }
    return out;
  };
  if (wait_type) {
    std::pair<xe::threading::WaitResult, size_t> result;
    if (timeout_ms == std::chrono::milliseconds::max() && count > 0) {
      // Infinite host wait, e.g. guest code running on a host thread such as
      // Audio Worker. Tripwire in 30s slices so a deadlock names its blocked
      // handles in the log without altering wait semantics or firing false
      // positives while guest time is held (XSAV / pause / cooldown).
      HostWaitTripwireTracker tripwire(30);
      for (;;) {
        const auto slice = tripwire.BeginSlice(Clock::is_guest_time_held(),
                                               Clock::GuestTimeHoldEpoch());
        result = xe::threading::WaitAny(wait_handles, count,
                                        alertable ? true : false,
                                        std::chrono::seconds(30));
        if (result.first != xe::threading::WaitResult::kTimeout) {
          break;
        }
        if (tripwire.OnSliceTimeout(slice, Clock::is_guest_time_held(),
                                    Clock::GuestTimeHoldEpoch())) {
          XELOGW(
              "XObject::WaitMultiple(WaitAny): host thread has waited {}s on "
              "{} handle(s) [{}] (tid={:08X})",
              tripwire.waited_seconds(), count, format_wait_multiple_handles(),
              XThread::IsInThread() ? XThread::GetCurrentThread()->thread_id()
                                    : 0);
        }
      }
    } else {
      result = xe::threading::WaitAny(wait_handles, count,
                                      alertable ? true : false, timeout_ms);
    }
    switch (result.first) {
      case xe::threading::WaitResult::kSuccess:
        objects[result.second]->WaitCallback();
        boost_increment = objects[result.second]->priority_increment();
        status = objects[result.second]->AcquireStatus() == X_STATUS_SUCCESS
                     ? X_STATUS(result.second)
                     : X_STATUS(X_STATUS_ABANDONED_WAIT_0 + result.second);
        break;
      case xe::threading::WaitResult::kUserCallback:
        status = X_STATUS_USER_APC;
        break;
      case xe::threading::WaitResult::kTimeout:
        xe::threading::MaybeYield();
        status = X_STATUS_TIMEOUT;
        break;
      case xe::threading::WaitResult::kAbandoned:
        status = X_STATUS(X_STATUS_ABANDONED_WAIT_0 + result.second);
        break;
      default:
      case xe::threading::WaitResult::kFailed:
        status = X_STATUS_UNSUCCESSFUL;
        break;
    }
  } else {
    xe::threading::WaitResult result;
    if (timeout_ms == std::chrono::milliseconds::max() && count > 0) {
      // Infinite host wait: tripwire in 30s slices so a deadlock names its
      // blocked handles in the log without altering wait semantics or firing
      // false positives while guest time is held (XSAV / pause / cooldown).
      HostWaitTripwireTracker tripwire(30);
      for (;;) {
        const auto slice = tripwire.BeginSlice(Clock::is_guest_time_held(),
                                               Clock::GuestTimeHoldEpoch());
        result = xe::threading::WaitAll(wait_handles, count,
                                        alertable ? true : false,
                                        std::chrono::seconds(30));
        if (result != xe::threading::WaitResult::kTimeout) {
          break;
        }
        if (tripwire.OnSliceTimeout(slice, Clock::is_guest_time_held(),
                                    Clock::GuestTimeHoldEpoch())) {
          XELOGW(
              "XObject::WaitMultiple(WaitAll): host thread has waited {}s on "
              "{} handle(s) [{}] (tid={:08X})",
              tripwire.waited_seconds(), count, format_wait_multiple_handles(),
              XThread::IsInThread() ? XThread::GetCurrentThread()->thread_id()
                                    : 0);
        }
      }
    } else {
      result = xe::threading::WaitAll(wait_handles, count,
                                      alertable ? true : false, timeout_ms);
    }
    switch (result) {
      case xe::threading::WaitResult::kSuccess:
        status = X_STATUS_SUCCESS;
        for (uint32_t i = 0; i < count; i++) {
          objects[i]->WaitCallback();
          if (objects[i]->AcquireStatus() != X_STATUS_SUCCESS) {
            status = X_STATUS_ABANDONED_WAIT_0;
          }
          // Use the largest increment among the signaled objects.
          if (objects[i]->priority_increment() > boost_increment) {
            boost_increment = objects[i]->priority_increment();
          }
        }
        break;
      case xe::threading::WaitResult::kUserCallback:
        status = X_STATUS_USER_APC;
        break;
      case xe::threading::WaitResult::kTimeout:
        xe::threading::MaybeYield();
        status = X_STATUS_TIMEOUT;
        break;
      default:
      case xe::threading::WaitResult::kAbandoned:
      case xe::threading::WaitResult::kFailed:
        status = X_STATUS_ABANDONED_WAIT_0;
        break;
    }
  }

  // Apply priority boost if the thread actually blocked (not on
  // timeout/failure).
  if (status != X_STATUS_TIMEOUT && status != X_STATUS_UNSUCCESSFUL &&
      status != X_STATUS_ABANDONED_WAIT_0) {
    if (XThread::IsInThread()) {
      XThread::GetCurrentThread()->BoostOnWake(boost_increment);
    }
  }
  WaitExit(kthread, status);
  return status;
}

uint8_t* XObject::CreateNative(uint32_t size) {
  auto global_lock = xe::global_critical_region::AcquireDirect();

  static_assert((kGuestObjectPrePad + sizeof(X_OBJECT_HEADER)) % 32 == 0);

  uint32_t total_size = kGuestObjectPrePad + sizeof(X_OBJECT_HEADER) + size;

  auto mem = memory()->SystemHeapAlloc(total_size);
  if (!mem) {
    // Out of memory!
    return nullptr;
  }

  allocated_guest_object_ = true;
  memory()->Zero(mem, total_size);
  uint32_t header_addr = mem + kGuestObjectPrePad;
  SetNativePointer(header_addr + sizeof(X_OBJECT_HEADER), true);
  kernel_state_->object_table()->AddAllocatedBody(guest_object_ptr_, this);

  auto header = memory()->TranslateVirtual<X_OBJECT_HEADER*>(header_addr);

  auto object_type = memory()->SystemHeapAlloc(sizeof(X_OBJECT_TYPE));
  if (object_type) {
    // Set it up in the header.
    // Some kernel method is accessing this struct and dereferencing a member
    // @ offset 0x14
    header->object_type_ptr = object_type;
  }

  return memory()->TranslateVirtual(guest_object_ptr_);
}

void XObject::SetNativePointer(uint32_t native_ptr, bool uninitialized) {
  auto global_lock = xe::global_critical_region::AcquireDirect();

  // If hit: We've already setup the native ptr with CreateNative!
  assert_zero(guest_object_ptr_);

  auto header =
      kernel_state_->memory()->TranslateVirtual<X_DISPATCH_HEADER*>(native_ptr);

  // Memory uninitialized, so don't bother with the check.
  if (!uninitialized) {
    assert_true(!(header->wait_list.blink_ptr & 0x1));
  }

  // Stash pointer in struct.
  // FIXME: This assumes the object has a dispatch header (some don't!)
  StashHandle(header, handle());

  guest_object_ptr_ = native_ptr;
}

object_ref<XObject> XObject::GetNativeObject(KernelState* kernel_state,
                                             void* native_ptr,
                                             X_DISPATCHER_FLAGS as_type,
                                             bool already_locked) {
  assert_not_null(native_ptr);

  // Unfortunately the XDK seems to inline some KeInitialize calls, meaning
  // we never see it and just randomly start getting passed events/timers/etc.
  // Luckily it seems like all other calls (Set/Reset/Wait/etc) are used and
  // we don't have to worry about PPC code poking the struct. Because of that,
  // we init on first use, store our handle in the struct, and dereference it
  // each time.
  // We identify this by setting wait_list.flink_ptr to a magic value. When set,
  // wait_list.blink_ptr will hold a handle to our object.
  if (!already_locked) {
    global_critical_region::mutex().lock();
  }

  XObject* result = nullptr;

  auto header = reinterpret_cast<X_DISPATCH_HEADER*>(native_ptr);
  X_DISPATCHER_FLAGS type = as_type;

  if (as_type == X_DISPATCHER_FLAGS::DISPATCHER_UNDEFINED) {
    type = header->type;
  }

  if (header->wait_list.flink_ptr == kXObjSignature) {
    // Already initialized.
    // TODO: assert if the type of the object != as_type
    uint32_t handle = header->wait_list.blink_ptr;
    result = kernel_state->object_table()
                 ->LookupObject<XObject>(handle, true)
                 .release();
    // Handles are recycled across types, so a dead object's header can name a
    // handle that now belongs to something else.
    uint32_t guest_ptr = kernel_state->memory()->HostToGuestVirtual(native_ptr);
    if (result &&
        static_cast<const XObject*>(result)->guest_object() != guest_ptr) {
      result->Release();
      result = nullptr;
    }
    if (result) {
      // The only place the guest hands us a raw dispatch header, so the only
      // place a direct write to it can be picked up.
      result->SyncFromGuest();
    }
  } else if (auto object = kernel_state->object_table()->LookupAllocatedBody(
                 kernel_state->memory()->HostToGuestVirtual(native_ptr))) {
    result = object.release();
  } else {
    // First use, create new.
    // https://www.nirsoft.net/kernel_struct/vista/KOBJECTS.html
    // Host objects: an inlined KeInitializeEvent gets no handle on the console,
    // so a guest slot spent here shifts every later handle the title sees.
    switch (type) {
      case X_DISPATCHER_FLAGS::DISPATCHER_MANUAL_RESET_EVENT:
      case X_DISPATCHER_FLAGS::DISPATCHER_AUTO_RESET_EVENT: {
        auto ev = new XEvent(kernel_state, true);
        ev->InitializeNative(native_ptr, header);
        result = ev;
      } break;
      case X_DISPATCHER_FLAGS::DISPATCHER_MUTANT: {
        auto mutant = new XMutant(kernel_state, true);
        mutant->InitializeNative(native_ptr, header);
        result = mutant;
      } break;
      case X_DISPATCHER_FLAGS::DISPATCHER_SEMAPHORE: {
        auto sem = new XSemaphore(kernel_state, true);
        auto success = sem->InitializeNative(native_ptr, header);
        // Can't report failure to the guest at late initialization:
        assert_true(success);
        result = sem;
      } break;
      case 8:    // TimerNotificationObject
      case 9: {  // TimerSynchronizationObject
        auto timer = new XTimer(kernel_state, true);
        timer->InitializeNative(native_ptr, header);
        result = timer;
      } break;
      case 3:   // ProcessObject
      case 4:   // QueueObject
      case 6:   // ThreadObject
      case 7:   // GateObject
      case 18:  // ApcObject
      case 19:  // DpcObject
      case 20:  // DeviceQueueObject
      case 21:  // EventPairObject
      case 22:  // InterruptObject
      case 23:  // ProfileObject
      case 24:  // ThreadedDpcObject
      default:
        // Unimplemented object type - just log and return nullptr
        XELOGW("GetNativeObject: Unimplemented object type {}",
               static_cast<uint8_t>(type));
        result = nullptr;
    }
    // InitializeNative paths call SetNativePointer, which stashes the handle.
    // New object types (when implemented) must do the same.
  }

  if (!already_locked) {
    global_critical_region::mutex().unlock();
  }
  return object_ref<XObject>(result);
}

}  // namespace kernel
}  // namespace xe
