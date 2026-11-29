/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <condition_variable>
#include <forward_list>
#include <mutex>

#include "third_party/disruptorplus/include/disruptorplus/blocking_wait_strategy.hpp"
#include "third_party/disruptorplus/include/disruptorplus/multi_threaded_claim_strategy.hpp"
#include "third_party/disruptorplus/include/disruptorplus/ring_buffer.hpp"
#include "third_party/disruptorplus/include/disruptorplus/sequence_barrier.hpp"
#include "third_party/disruptorplus/include/disruptorplus/spin_wait.hpp"
#include "third_party/disruptorplus/include/disruptorplus/spin_wait_strategy.hpp"
#include "xenia/base/assert.h"
#include "xenia/base/threading.h"
#include "xenia/base/threading_timer_queue.h"

namespace dp = disruptorplus;

namespace xe {
namespace threading {

using WaitItem = TimerQueueWaitItem;
/*
        chrispy: changed this to a blocking wait from a spin-wait, the spin was
   monopolizing a ton of cpu time (depending on the game 2-4% of total cpu time)
   on my 3990x no complaints since that change
*/

/*
        edit: actually had to change it back, when i was testing it only worked
   because i fixed disruptorplus' code to compile (it gives wrong args to
   condition_variable::wait_until) but now builds

*/

/*
    edit2: (30.12.2024) After uplifting version of MSVC compiler Xenia cannot be
   correctly initialized if you're using proton.
*/
#if XE_PLATFORM_xendroid
// Android: the spin wait yields without end between timers, and every wait
// re-read the CPU count from sysfs - ~13% of a core on a POCO F7. Block on a
// condition variable until the next due time or a newly queued timer instead
// (futex wakeups are well under the timers' millisecond granularity).
using WaitStrat = dp::blocking_wait_strategy;
#else
using WaitStrat = dp::spin_wait_strategy;
#endif

class TimerQueue {
 public:
  using clock = WaitItem::clock;
  static_assert(clock::is_steady);

 public:
  TimerQueue()
      : buffer_(kWaitCount),
        wait_strategy_(),
        claim_strategy_(kWaitCount, wait_strategy_),
        consumed_(wait_strategy_),
        shutdown_(false) {
    claim_strategy_.add_claim_barrier(consumed_);
    dispatch_thread_ = std::thread(&TimerQueue::TimerThreadMain, this);
  }

  ~TimerQueue() {
    shutdown_.store(true, std::memory_order_release);

    // Kick dispatch thread to check shutdown flag
    auto wait_item = std::make_shared<WaitItem>(nullptr, nullptr, this,
                                                clock::time_point::min(),
                                                clock::duration::zero());
    wait_item->Disarm();
    QueueTimer(std::move(wait_item));

    dispatch_thread_.join();
  }

  void TimerThreadMain() {
    dp::sequence_t next_sequence = 0;
    const auto comp = [](const std::shared_ptr<WaitItem>& left,
                         const std::shared_ptr<WaitItem>& right) {
      return left->due_ < right->due_;
    };

    xe::threading::set_name("xe::threading::TimerQueue");

    while (!shutdown_.load(std::memory_order_relaxed)) {
      {
        std::unique_lock<std::mutex> pause_lock(pause_mutex_);
        if (paused_.load(std::memory_order_acquire)) {
          in_pause_park_ = true;
          pause_cv_.notify_all();
          pause_cv_.wait(pause_lock, [this]() {
            return !paused_.load(std::memory_order_acquire) ||
                   shutdown_.load(std::memory_order_acquire);
          });
          in_pause_park_ = false;
        }
      }
      if (shutdown_.load(std::memory_order_relaxed)) {
        break;
      }
      {
        // Consume new wait items and add them to sorted wait queue
#if XE_PLATFORM_xendroid
        // A finite deadline for the blocking wait when idle - the loop just
        // comes back here.
        const clock::time_point idle_deadline =
            clock::now() + std::chrono::milliseconds(100);
#else
        const clock::time_point idle_deadline = clock::time_point::max();
#endif
        dp::sequence_t available = claim_strategy_.wait_until_published(
            next_sequence, next_sequence - 1,
            wait_queue_.empty() ? idle_deadline : wait_queue_.front()->due_);

        // Check for timeout
        if (available != next_sequence - 1) {
          std::forward_list<std::shared_ptr<WaitItem>> wait_items;
          do {
            wait_items.push_front(std::move(buffer_[next_sequence]));
          } while (next_sequence++ != available);

          consumed_.publish(available);

          wait_items.sort(comp);
          wait_queue_.merge(wait_items, comp);
        }
      }

      {
        // Check wait queue, invoke callbacks and reschedule
        std::forward_list<std::shared_ptr<WaitItem>> wait_items;
        while (!wait_queue_.empty() &&
               wait_queue_.front()->due_ <= clock::now()) {
          if (paused_.load(std::memory_order_acquire) ||
              shutdown_.load(std::memory_order_acquire)) {
            break;
          }
          auto wait_item = std::move(wait_queue_.front());
          wait_queue_.pop_front();

          // Ensure that it isn't disarmed
          auto state = WaitItem::State::kIdle;
          if (wait_item->state_.compare_exchange_strong(
                  state, WaitItem::State::kInCallback,
                  std::memory_order_acq_rel)) {
            // Possibility to dispatch to a thread pool here
            assert_not_null(wait_item->callback_);
            wait_item->callback_(wait_item->userdata_);

            if (wait_item->interval_ != clock::duration::zero() &&
                wait_item->state_.load(std::memory_order_acquire) !=
                    WaitItem::State::kInCallbackSelfDisarmed) {
              // Item is recurring and didn't self-disarm during callback:
              wait_item->due_ += wait_item->interval_;
              wait_item->state_.store(WaitItem::State::kIdle,
                                      std::memory_order_release);
              wait_items.push_front(std::move(wait_item));
            } else {
              wait_item->state_.store(WaitItem::State::kDisarmed,
                                      std::memory_order_release);
            }
          } else {
            // Specifically, kInCallback is illegal here
            assert_true(WaitItem::State::kDisarmed == state);
          }
        }
        wait_items.sort(comp);
        wait_queue_.merge(wait_items, comp);
      }
    }
  }

  std::weak_ptr<WaitItem> QueueTimer(std::shared_ptr<WaitItem> wait_item) {
    auto wait_item_weak = std::weak_ptr<WaitItem>(wait_item);

    // Mitigate callback flooding
    wait_item->due_ =
        std::max(clock::now() - wait_item->interval_, wait_item->due_);

    auto sequence = claim_strategy_.claim_one();
    buffer_[sequence] = std::move(wait_item);
    claim_strategy_.publish(sequence);

    return wait_item_weak;
  }

  void Pause() {
    std::unique_lock<std::mutex> lock(pause_mutex_);
    if (paused_.exchange(true, std::memory_order_acq_rel)) {
      pause_cv_.wait(lock, [this]() {
        return in_pause_park_ || shutdown_.load(std::memory_order_acquire);
      });
      return;
    }
    lock.unlock();
    auto wake_item = std::make_shared<WaitItem>(
        nullptr, nullptr, this, clock::time_point::min(),
        clock::duration::zero());
    wake_item->Disarm();
    QueueTimer(std::move(wake_item));
    lock.lock();
    pause_cv_.wait(lock, [this]() {
      return in_pause_park_ || shutdown_.load(std::memory_order_acquire);
    });
  }

  void Resume() {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    if (!paused_.exchange(false, std::memory_order_acq_rel)) {
      return;
    }
    pause_cv_.notify_all();
  }

  const std::thread& dispatch_thread() const { return dispatch_thread_; }

 private:
  // This ring buffer will be used to introduce timers queued by the public API
  static constexpr size_t kWaitCount = 512;
  dp::ring_buffer<std::shared_ptr<WaitItem>> buffer_;

  WaitStrat wait_strategy_;
  dp::multi_threaded_claim_strategy<WaitStrat> claim_strategy_;
  dp::sequence_barrier<WaitStrat> consumed_;

  // This is a _sorted_ (ascending due_) list of active timers managed by a
  // dedicated thread
  std::forward_list<std::shared_ptr<WaitItem>> wait_queue_;
  std::atomic_bool shutdown_;
  std::atomic_bool paused_{false};
  bool in_pause_park_{false};
  std::mutex pause_mutex_;
  std::condition_variable pause_cv_;
  std::thread dispatch_thread_;
};

static std::atomic_bool timer_queue_initialized_{false};

// Constructed on first use: the dispatch thread spin-waits while its queue is
// empty, so a process that never arms a timer must not start one.
static TimerQueue& timer_queue() {
  static TimerQueue timer_queue_;
  timer_queue_initialized_.store(true, std::memory_order_release);
  return timer_queue_;
}

void TimerQueueWaitItem::Disarm() {
  State state;

  // Special case for calling from a callback itself
  if (std::this_thread::get_id() == parent_queue_->dispatch_thread().get_id()) {
    state = State::kInCallback;
    if (state_.compare_exchange_strong(state, State::kInCallbackSelfDisarmed,
                                       std::memory_order_acq_rel)) {
      // If we are self disarming from the callback set this special state and
      // exit
      return;
    }
    // Normal case can handle the rest
  }

  dp::spin_wait spinner;
  state = State::kIdle;
  // Classes which hold WaitItems will often call Disarm() to cancel them during
  // destruction. This may lead to race conditions when the dispatch thread
  // executes a callback which accesses memory that is freed simultaneously due
  // to this. Therefore, we need to guarantee that no callbacks will be running
  // once Disarm() has returned.
  while (!state_.compare_exchange_weak(state, State::kDisarmed,
                                       std::memory_order_acq_rel)) {
    if (state == State::kDisarmed) {
      // Do not break for kInCallbackSelfDisarmed and keep spinning in order to
      // meet guarantees
      break;
    }
    state = State::kIdle;
    spinner.spin_once();
  }
}
std::weak_ptr<WaitItem> QueueTimerOnce(std::function<void(void*)> callback,
                                       void* userdata,
                                       WaitItem::clock::time_point due) {
  auto& queue = timer_queue();
  return queue.QueueTimer(
      std::make_shared<WaitItem>(std::move(callback), userdata, &queue, due,
                                 WaitItem::clock::duration::zero()));
}

std::weak_ptr<WaitItem> QueueTimerRecurring(
    std::function<void(void*)> callback, void* userdata,
    WaitItem::clock::time_point due, WaitItem::clock::duration interval) {
  auto& queue = timer_queue();
  return queue.QueueTimer(std::make_shared<WaitItem>(
      std::move(callback), userdata, &queue, due, interval));
}

void PauseTimerQueue() {
  if (timer_queue_initialized_.load(std::memory_order_acquire)) {
    timer_queue().Pause();
  }
}

void ResumeTimerQueue() {
  if (timer_queue_initialized_.load(std::memory_order_acquire)) {
    timer_queue().Resume();
  }
}

}  // namespace threading
}  // namespace xe
