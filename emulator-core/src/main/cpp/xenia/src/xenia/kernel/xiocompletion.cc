/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xiocompletion.h"

#include <algorithm>
#include <limits>

#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/kernel/guest_scheduler.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xthread.h"

namespace xe {
namespace kernel {

XIOCompletion::XIOCompletion(KernelState* kernel_state)
    : XObject(kernel_state, kObjectType) {
  notification_semaphore_ = threading::Semaphore::Create(0, kMaxNotifications);
  assert_not_null(notification_semaphore_);
}

XIOCompletion::XIOCompletion() : XObject(kObjectType) {}

XIOCompletion::~XIOCompletion() = default;

void XIOCompletion::QueueNotification(IONotification& notification) {
  {
    std::unique_lock<std::mutex> lock(notification_lock_);
    notifications_.push(notification);
    notification_semaphore_->Release(1, nullptr);
  }
  kernel_state()->guest_scheduler()->WakeAll();
}

bool XIOCompletion::WaitForNotification(uint64_t wait_ticks,
                                        IONotification* notify) {
  const uint64_t remaining_ms =
      (wait_ticks == static_cast<uint64_t>(std::numeric_limits<int64_t>::min()))
          ? UINT64_MAX
          : static_cast<uint64_t>(TimeoutTicksToMs(wait_ticks));
  return WaitForNotificationRemainingMs(remaining_ms, notify);
}

bool XIOCompletion::WaitForNotificationRemainingMs(uint64_t remaining_ms,
                                                   IONotification* notify) {
  auto ms = (remaining_ms == UINT64_MAX)
                ? std::chrono::milliseconds::max()
                : std::chrono::milliseconds(remaining_ms);

  if (GuestScheduler::enabled() && XThread::GetCurrentFiberThread()) {
    // Acquire at zero timeout and yield between polls, rather than blocking
    // the dispatch host thread.
    auto* scheduler = kernel_state()->guest_scheduler();
    XThread* self = XThread::GetCurrentThread();
    const bool has_timeout = remaining_ms != UINT64_MAX;
    uint64_t deadline_ms =
        has_timeout ? Clock::QueryHostUptimeMillis() + remaining_ms : 0;
    if (self) {
      auto& d = self->checkpoint_yield();
      if (d.kind == XThread::CheckpointYieldKind::kIoCompletionWait) {
        d.has_timeout = has_timeout;
        d.deadline_ms = deadline_ms;
      }
    }
    while (true) {
      auto poll = threading::Wait(notification_semaphore_.get(), false,
                                  std::chrono::milliseconds(0));
      if (poll == threading::WaitResult::kSuccess) {
        break;
      }
      if (has_timeout && Clock::QueryHostUptimeMillis() >= deadline_ms) {
        return false;
      }
      scheduler->BlockCurrentThread(deadline_ms);
    }
  } else {
    auto res = threading::Wait(notification_semaphore_.get(), false, ms);
    if (res != threading::WaitResult::kSuccess) {
      return false;
    }
  }

  std::unique_lock<std::mutex> lock(notification_lock_);
  assert_false(notifications_.empty());

  std::memcpy(notify, &notifications_.front(), sizeof(IONotification));
  notifications_.pop();

  return true;
}

bool XIOCompletion::Save(ByteStream* stream) {
  if (!SaveObject(stream)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(notification_lock_);
  std::queue<IONotification> copy = notifications_;
  stream->Write<uint32_t>(static_cast<uint32_t>(copy.size()));
  while (!copy.empty()) {
    const IONotification& n = copy.front();
    stream->Write(&n, sizeof(IONotification));
    copy.pop();
  }
  return true;
}

object_ref<XIOCompletion> XIOCompletion::Restore(KernelState* kernel_state,
                                                 ByteStream* stream) {
  auto port = new XIOCompletion();
  port->kernel_state_ = kernel_state;
  if (!port->RestoreObject(stream)) {
    delete port;
    return nullptr;
  }
  const uint32_t count = stream->Read<uint32_t>();
  const uint32_t initial = std::min(count, kMaxNotifications);
  port->notification_semaphore_ =
      threading::Semaphore::Create(initial, kMaxNotifications);
  assert_not_null(port->notification_semaphore_);
  for (uint32_t i = 0; i < count; ++i) {
    IONotification n = {};
    stream->Read(&n, sizeof(IONotification));
    port->notifications_.push(n);
  }
  return object_ref<XIOCompletion>(port);
}

}  // namespace kernel
}  // namespace xe
