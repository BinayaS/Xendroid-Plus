/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xtimer.h"

#include <algorithm>
#include <mutex>
#include <vector>

#include "xenia/base/byte_stream.h"
#include "xenia/base/logging.h"
#include "xenia/base/mutex.h"
#include "xenia/kernel/guest_scheduler.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_threading.h"
#include "xenia/kernel/xthread.h"

namespace xe {
namespace kernel {

namespace {
// Leaked so they outlive static destruction.
std::mutex& LiveTimersLock() {
  static auto* lock = new std::mutex;
  return *lock;
}
std::vector<XTimer*>& LiveTimers() {
  static auto* timers = new std::vector<XTimer*>;
  return *timers;
}
}  // namespace

XTimer::XTimer(KernelState* kernel_state, bool host_object)
    : XObject(kernel_state, kObjectType, host_object) {
  std::lock_guard<std::mutex> lock(LiveTimersLock());
  LiveTimers().push_back(this);
}

XTimer::XTimer() : XObject(kObjectType) {
  std::lock_guard<std::mutex> lock(LiveTimersLock());
  LiveTimers().push_back(this);
}

XTimer::~XTimer() {
  {
    std::lock_guard<std::mutex> lock(LiveTimersLock());
    auto& timers = LiveTimers();
    timers.erase(std::remove(timers.begin(), timers.end(), this), timers.end());
  }
  if (timer_) {
    timer_->Cancel();
  }
  RemoveApc();
  if (kernel_state_ && apc_ptr_) {
    memory()->SystemHeapFree(apc_ptr_);
  }
}

void XTimer::Initialize(uint32_t timer_type) {
  assert_false(timer_);
  switch (timer_type) {
    case 0:  // NotificationTimer
      timer_ = xe::threading::Timer::CreateManualResetTimer();
      manual_reset_ = true;
      if (GuestScheduler::enabled()) {
        signal_ = xe::threading::Event::CreateManualResetEvent(false);
      }
      break;
    case 1:  // SynchronizationTimer
      timer_ = xe::threading::Timer::CreateSynchronizationTimer();
      if (GuestScheduler::enabled()) {
        signal_ = xe::threading::Event::CreateAutoResetEvent(false);
      }
      break;
    default:
      assert_always();
      break;
  }
  assert_not_null(timer_);
}

void XTimer::InitializeNative(void* native_ptr,
                              const X_DISPATCH_HEADER* header) {
  // Type 9 is TimerSynchronizationObject, 8 TimerNotificationObject.
  Initialize(header->type == 9 ? 1 : 0);
  SetNativePointer(memory()->HostToGuestVirtual(native_ptr), true);
}

void XTimer::CancelAll() {
  // Global lock first, as ~XTimer is entered holding it.
  auto global_lock = xe::global_critical_region::AcquireDirect();
  std::lock_guard<std::mutex> lock(LiveTimersLock());
  for (XTimer* timer : LiveTimers()) {
    if (timer->timer_) {
      timer->Cancel();
    }
  }
}

bool XTimer::ArmLocked(xe::chrono::WinSystemClock::time_point due_tp,
                       uint32_t period_ms, uint32_t routine,
                       uint32_t routine_arg, uint32_t dpc,
                       object_ref<XThread> apc_thread) {
  using xe::chrono::WinSystemClock;

  XThread* cb_thread = nullptr;
  uint32_t cb_apc = 0;
  if (routine) {
    if (!apc_ptr_) {
      apc_ptr_ = memory()->SystemHeapAlloc(XAPC::kSize);
      if (!apc_ptr_) {
        return false;
      }
    }
    apc_thread_ = apc_thread ? std::move(apc_thread)
                             : retain_object(XThread::GetCurrentThread());
    xboxkrnl::xeKeInitializeApc(memory()->TranslateVirtual<XAPC*>(apc_ptr_),
                                apc_thread_->guest_object(),
                                XAPC::kOwnedKernelRoutine, 0, routine, 1,
                                routine_arg);
    cb_thread = apc_thread_.get();
    cb_apc = apc_ptr_;
  }

  const uint64_t gen = armed_gen_.fetch_add(1, std::memory_order_relaxed) + 1;
  armed_gen_.store(gen, std::memory_order_release);
  const auto now_wsc = WinSystemClock::now();
  const auto now_steady = std::chrono::steady_clock::now();
  due_steady_ = now_steady + std::chrono::duration_cast<
                                 std::chrono::steady_clock::duration>(
                                 due_tp - now_wsc);
  period_ms_ = period_ms;
  routine_ = routine;
  routine_arg_ = routine_arg;
  dpc_ = dpc;

  std::function<void()> callback = nullptr;
  const uint32_t native = guest_object();
  if (routine || signal_ || dpc || native) {
    // Signal and unwait cooperative waiters, as the timer DPC does.
    xe::threading::Event* signal = signal_.get();
    const bool periodic = period_ms != 0;
    callback = [this, signal, cb_thread, cb_apc, routine, routine_arg, dpc,
                native, periodic, gen]() {
      if (!periodic) {
        uint64_t expected = gen;
        armed_gen_.compare_exchange_strong(expected, 0,
                                           std::memory_order_acq_rel);
      }
      if (signal) {
        signal->Set();
      }
      if (native) {
        // Signal the guest KTIMER. A one-shot expiry also leaves the timer
        // queue.
        auto header = memory()->TranslateVirtual<X_DISPATCH_HEADER*>(native);
        header->signal_state = 1;
        if (!periodic) {
          header->inserted = 0;
        }
      }
      if (dpc) {
        // The time it expired at is the DPC's system arguments.
        const uint64_t time = xe::Clock::QueryGuestSystemTime();
        kernel_state()->QueueDpc(dpc, uint32_t(time), uint32_t(time >> 32));
      }
      if (cb_thread) {
        // Queue APC to call back routine with (arg, low, high).
        // It'll be executed on the thread that requested the timer.
        uint64_t time = xe::Clock::QueryGuestSystemTime();
        uint32_t time_low = static_cast<uint32_t>(time);
        uint32_t time_high = static_cast<uint32_t>(time >> 32);
        XELOGD(
            "XTimer enqueuing timer callback to {:08X}({:08X}, {:08X}, "
            "{:08X})",
            routine, routine_arg, time_low, time_high);
        cb_thread->InsertOwnedApc(cb_apc, time_low, time_high);
      }
      if (signal) {
        WakeCooperativeWaiters();
      }
    };
  }

  if (!period_ms) {
    return timer_->SetOnceAt(due_tp, std::move(callback));
  }
  return timer_->SetRepeatingAt(due_tp, std::chrono::milliseconds(period_ms),
                                std::move(callback));
}

X_STATUS XTimer::SetTimer(int64_t due_time, uint32_t period_ms,
                          uint32_t routine, uint32_t routine_arg, bool resume,
                          uint32_t dpc) {
  using xe::chrono::WinSystemClock;
  using xe::chrono::XSystemClock;

  std::lock_guard<std::mutex> lock(timer_lock_);

  period_ms = Clock::ScaleGuestDurationMillis(period_ms);
  WinSystemClock::time_point due_tp;
  if (due_time < 0) {
    // Any timer implementation uses absolute times eventually, convert as early
    // as possible for increased accuracy
    auto after = xe::chrono::hundrednanoseconds(-due_time);
    due_tp = date::clock_cast<WinSystemClock>(XSystemClock::now() + after);
  } else {
    due_tp = date::clock_cast<WinSystemClock>(
        XSystemClock::from_file_time(due_time));
  }

  // Guests pass an absolute due time of 0 (the 1601 NT epoch) to mean "fire
  // immediately". Casting that to the host's steady_clock overflows int64 and
  // yields a far-future deadline the timer never reaches, so clamp a past-due
  // time here, where the comparison cannot overflow.
  auto now_wsc = WinSystemClock::now();
  if (due_tp < now_wsc) {
    due_tp = now_wsc;
  }

  // The previous expiry must not be able to queue the APC while it is reused.
  timer_->Cancel();
  armed_gen_.store(0, std::memory_order_release);
  RemoveApc();
  if (signal_) {
    // KeSetTimer clears the signal state.
    signal_->Reset();
  }

  if (routine && !apc_ptr_) {
    apc_ptr_ = memory()->SystemHeapAlloc(XAPC::kSize);
    if (!apc_ptr_) {
      return X_STATUS_NO_MEMORY;
    }
  }
  const bool result =
      ArmLocked(due_tp, period_ms, routine, routine_arg, dpc, nullptr);

  if (resume) {
    XThread::SetLastError(X_ERROR_NOT_SUPPORTED);
    return X_STATUS_TIMER_RESUME_IGNORED;
  }

  return result ? X_STATUS_SUCCESS : X_STATUS_UNSUCCESSFUL;
}

X_STATUS XTimer::Cancel() {
  std::lock_guard<std::mutex> lock(timer_lock_);
  bool result = timer_->Cancel();
  armed_gen_.store(0, std::memory_order_release);
  RemoveApc();
  return result ? X_STATUS_SUCCESS : X_STATUS_UNSUCCESSFUL;
}

bool XTimer::IsSignaled() {
  if (signal_) {
    return signal_->Query().state != 0;
  }
  // A zero wait on the host timer would consume a synchronization timer's
  // signal so only a notification timer can be read.
  return manual_reset_ && xe::threading::Wait(timer_.get(), false,
                                              std::chrono::milliseconds(0)) ==
                              xe::threading::WaitResult::kSuccess;
}

void XTimer::RemoveApc() {
  if (apc_thread_) {
    apc_thread_->RemoveOwnedApc(apc_ptr_);
    apc_thread_.reset();
  }
}

bool XTimer::Save(ByteStream* stream) {
  if (!SaveObject(stream)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(timer_lock_);
  stream->Write<bool>(manual_reset_);
  stream->Write<bool>(IsSignaled());
  stream->Write<uint32_t>(apc_ptr_);
  stream->Write<uint32_t>(apc_thread_ ? apc_thread_->handle() : 0);
  const bool armed = armed_gen_.load(std::memory_order_acquire) != 0;
  stream->Write<bool>(armed);
  int64_t remaining_ns = 0;
  if (armed) {
    const auto now = std::chrono::steady_clock::now();
    if (due_steady_ > now) {
      remaining_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         due_steady_ - now)
                         .count();
    } else if (period_ms_ > 0) {
      const auto period = std::chrono::milliseconds(period_ms_);
      const auto elapsed = now - due_steady_;
      const auto rem = period - (elapsed % period);
      remaining_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(rem).count();
    }
  }
  stream->Write<int64_t>(remaining_ns);
  stream->Write<uint32_t>(period_ms_);
  stream->Write<uint32_t>(routine_);
  stream->Write<uint32_t>(routine_arg_);
  stream->Write<uint32_t>(dpc_);
  return true;
}

object_ref<XTimer> XTimer::Restore(KernelState* kernel_state,
                                   ByteStream* stream) {
  auto timer = new XTimer();
  timer->kernel_state_ = kernel_state;
  if (!timer->RestoreObject(stream)) {
    delete timer;
    return nullptr;
  }

  const bool manual_reset = stream->Read<bool>();
  const bool is_signaled = stream->Read<bool>();
  timer->apc_ptr_ = stream->Read<uint32_t>();
  const uint32_t apc_thread_handle = stream->Read<uint32_t>();
  const bool armed = stream->Read<bool>();
  const int64_t remaining_ns = stream->Read<int64_t>();
  const uint32_t period_ms = stream->Read<uint32_t>();
  const uint32_t routine = stream->Read<uint32_t>();
  const uint32_t routine_arg = stream->Read<uint32_t>();
  const uint32_t dpc = stream->Read<uint32_t>();

  timer->Initialize(manual_reset ? 0 : 1);
  if (is_signaled && timer->signal_) {
    timer->signal_->Set();
  }
  timer->pending_restore_signaled_ = is_signaled;
  timer->pending_restore_apc_thread_handle_ = apc_thread_handle;
  timer->pending_restore_armed_ = armed;
  timer->pending_restore_remaining_ns_ = remaining_ns;
  timer->period_ms_ = period_ms;
  timer->routine_ = routine;
  timer->routine_arg_ = routine_arg;
  timer->dpc_ = dpc;
  return object_ref<XTimer>(timer);
}

bool XTimer::PostRestore() {
  if (!pending_restore_armed_ && !pending_restore_signaled_) {
    return true;
  }
  object_ref<XThread> apc_thread;
  if (pending_restore_apc_thread_handle_) {
    apc_thread = kernel_state()->object_table()->LookupObject<XThread>(
        pending_restore_apc_thread_handle_);
    apc_thread_ = apc_thread;
  }
  const bool armed = pending_restore_armed_;
  const bool signaled = pending_restore_signaled_;
  const int64_t remaining_ns = pending_restore_remaining_ns_;
  pending_restore_armed_ = false;
  pending_restore_signaled_ = false;
  pending_restore_remaining_ns_ = 0;
  pending_restore_apc_thread_handle_ = 0;

  if (armed) {
    if (routine_ && !apc_thread) {
      XELOGW("XTimer::PostRestore {:08X}: missing APC thread", handle());
      return true;
    }
    const auto due_tp =
        xe::chrono::WinSystemClock::now() +
        std::chrono::duration_cast<xe::chrono::WinSystemClock::duration>(
            std::chrono::nanoseconds(std::max<int64_t>(0, remaining_ns)));
    std::lock_guard<std::mutex> lock(timer_lock_);
    ArmLocked(due_tp, period_ms_, routine_, routine_arg_, dpc_,
              std::move(apc_thread));
  } else if (signaled && !signal_) {
    // Non-cooperative path fallback: fire immediately once so manual-reset host
    // timer becomes signaled.
    if (manual_reset_) {
      timer_->SetOnceAt(xe::chrono::WinSystemClock::now(), nullptr);
    }
  }
  return true;
}

}  // namespace kernel
}  // namespace xe
