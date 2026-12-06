/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2019 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/base/clock.h"

#include <mutex>

#include "xenia/base/assert.h"
#include "xenia/base/math.h"
#include "xenia/base/mutex.h"

#if defined(_WIN32)

#include "xenia/base/platform_win.h"

#endif

DEFINE_bool(clock_no_scaling, false,
            "Disable scaling code. Time management and locking is bypassed. "
            "Guest system time is directly pulled from host.",
            "CPU");
DEFINE_bool(clock_source_raw, false,
            "On x64, Use the RDTSC instruction as the time source. Requires "
            "invariant TSC. "
            "On a64, Use the CNTVCT_EL0 register as the time source",
            "CPU");

namespace xe {

// Time scalar applied to all time operations.
double guest_time_scalar_ = 1.0;
// Tick frequency of guest.
uint64_t guest_tick_frequency_ = Clock::host_tick_frequency_platform();
// Base FILETIME of the guest system from app start.
uint64_t guest_system_time_base_ = Clock::QueryHostSystemTime();
// Combined time and frequency ratio between host and guest.
// Split in numerator (first) and denominator (second).
// Computed by RecomputeGuestTickScalar.
std::pair<uint64_t, uint64_t> guest_tick_ratio_ = std::make_pair(1, 1);

// Native guest ticks.
uint64_t last_guest_tick_count_ = 0;
// Last sampled host tick count.
uint64_t last_host_tick_count_ = Clock::QueryHostTickCount();
// Refcounted hold state: guest time progression is frozen whenever count > 0.
GuestTimeHoldRefCounter guest_time_hold_counter_;
uint64_t held_host_tick_count_ = 0;
uint64_t held_host_system_time_ = 0;

using tick_mutex_type = std::mutex;

// Mutex to ensure last_host_tick_count_ and last_guest_tick_count_ are in sync
// std::mutex tick_mutex_;
static tick_mutex_type tick_mutex_;

static std::pair<uint64_t, uint64_t> ComputeGuestTickRatio(
    uint64_t guest_freq, double time_scalar) {
  auto frac = std::make_pair(guest_freq, Clock::QueryHostTickFrequency());
  if (time_scalar > 1.0) {
    frac.first *= static_cast<uint64_t>(time_scalar * 10.0);
    frac.second *= 10;
  } else {
    frac.first *= 10;
    frac.second *= static_cast<uint64_t>(10.0 / time_scalar);
  }
  reduce_fraction(frac);
  return frac;
}

void RecomputeGuestTickScalar() {
  std::lock_guard<tick_mutex_type> lock(tick_mutex_);
  guest_tick_ratio_ =
      ComputeGuestTickRatio(guest_tick_frequency_, guest_time_scalar_);
}

// Update the guest timer for all threads.
// Return a copy of the value so locking is reduced.
uint64_t UpdateGuestClock() {
  uint64_t host_tick_count = Clock::QueryHostTickCount();

  if (cvars::clock_no_scaling) {
    std::lock_guard<tick_mutex_type> lock(tick_mutex_);
    const uint64_t effective_ticks = guest_time_hold_counter_.is_held()
                                         ? held_host_tick_count_
                                         : host_tick_count;
    return ClockMulDiv64(effective_ticks, guest_tick_ratio_.first,
                         guest_tick_ratio_.second);
  }

  std::unique_lock<tick_mutex_type> lock(tick_mutex_, std::defer_lock);
  if (lock.try_lock()) {
    if (guest_time_hold_counter_.is_held()) {
      last_host_tick_count_ = host_tick_count;
      return last_guest_tick_count_;
    }
    // Translate host tick count to guest tick count.
    uint64_t host_tick_delta = host_tick_count > last_host_tick_count_
                                   ? host_tick_count - last_host_tick_count_
                                   : 0;
    last_host_tick_count_ = host_tick_count;
    uint64_t guest_tick_delta = ClockMulDiv64(
        host_tick_delta, guest_tick_ratio_.first, guest_tick_ratio_.second);
    last_guest_tick_count_ += guest_tick_delta;
    return last_guest_tick_count_;
  } else {
    // Wait until another thread has finished updating the clock.
    lock.lock();
    return last_guest_tick_count_;
  }
}

// Offset of the current guest system file time relative to the guest base time.
inline uint64_t QueryGuestSystemTimeOffset() {
  if (cvars::clock_no_scaling) {
    std::lock_guard<tick_mutex_type> lock(tick_mutex_);
    const uint64_t sys_time = guest_time_hold_counter_.is_held()
                                  ? held_host_system_time_
                                  : Clock::QueryHostSystemTime();
    return sys_time - guest_system_time_base_;
  }

  auto guest_tick_count = UpdateGuestClock();

  uint64_t numerator = 10000000;  // 100ns/10MHz resolution
  uint64_t denominator = guest_tick_frequency_;
  reduce_fraction(numerator, denominator);

  return ClockMulDiv64(guest_tick_count, numerator, denominator);
}
uint64_t Clock::QueryHostTickFrequency() {
#if XE_CLOCK_RAW_AVAILABLE
  if (cvars::clock_source_raw) {
    return host_tick_frequency_raw();
  }
#endif
  return host_tick_frequency_platform();
}
uint64_t Clock::QueryHostTickCount() {
#if XE_CLOCK_RAW_AVAILABLE
  if (cvars::clock_source_raw) {
    return host_tick_count_raw();
  }
#endif
  return host_tick_count_platform();
}

double Clock::guest_time_scalar() { return guest_time_scalar_; }

void Clock::set_guest_time_scalar(double scalar) {
  if (cvars::clock_no_scaling) {
    return;
  }

  guest_time_scalar_ = scalar;
  RecomputeGuestTickScalar();
}

std::pair<uint64_t, uint64_t> Clock::guest_tick_ratio() {
  std::lock_guard<tick_mutex_type> lock(tick_mutex_);
  return guest_tick_ratio_;
}

uint64_t Clock::guest_tick_frequency() { return guest_tick_frequency_; }

void Clock::set_guest_tick_frequency(uint64_t frequency) {
  guest_tick_frequency_ = frequency;
  RecomputeGuestTickScalar();
}

uint64_t Clock::QueryGuestTickCount() {
  auto guest_tick_count = UpdateGuestClock();
  return guest_tick_count;
}

uint64_t* Clock::GetGuestTickCountPointer() { return &last_guest_tick_count_; }
uint64_t Clock::QueryGuestSystemTime() {
  if (cvars::clock_no_scaling) {
    std::lock_guard<tick_mutex_type> lock(tick_mutex_);
    return guest_time_hold_counter_.is_held() ? held_host_system_time_
                                              : Clock::QueryHostSystemTime();
  }

  auto guest_system_time_offset = QueryGuestSystemTimeOffset();
  return guest_system_time_base_ + guest_system_time_offset;
}

uint64_t Clock::QueryGuestInterruptTime() {
  return Clock::QueryHostInterruptTime();
}

uint32_t Clock::QueryGuestUptimeMillis() {
  return static_cast<uint32_t>(
      std::min<uint64_t>(QueryGuestSystemTimeOffset() / 10000,
                         std::numeric_limits<uint32_t>::max()));
}

void Clock::SetGuestSystemTime(uint64_t system_time) {
  if (cvars::clock_no_scaling) {
    // Time is fixed to host time.
    return;
  }

  // Query the filetime offset to calculate a new base time.
  auto guest_system_time_offset = QueryGuestSystemTimeOffset();
  guest_system_time_base_ = system_time - guest_system_time_offset;
}

void Clock::HoldGuestTime(bool hold) {
  const uint64_t host_tick_count = Clock::QueryHostTickCount();
  const uint64_t host_system_time = Clock::QueryHostSystemTime();
  std::lock_guard<tick_mutex_type> lock(tick_mutex_);
  if (hold) {
    if (!guest_time_hold_counter_.Acquire()) {
      return;
    }
    if (!cvars::clock_no_scaling) {
      const uint64_t host_tick_delta =
          host_tick_count > last_host_tick_count_
              ? host_tick_count - last_host_tick_count_
              : 0;
      last_guest_tick_count_ += ClockMulDiv64(
          host_tick_delta, guest_tick_ratio_.first, guest_tick_ratio_.second);
    } else {
      held_host_tick_count_ = host_tick_count;
      held_host_system_time_ = host_system_time;
    }
    last_host_tick_count_ = host_tick_count;
  } else {
    if (!guest_time_hold_counter_.Release()) {
      return;
    }
    if (cvars::clock_no_scaling && host_system_time > held_host_system_time_) {
      guest_system_time_base_ += (host_system_time - held_host_system_time_);
    }
    last_host_tick_count_ = host_tick_count;
  }
}

int32_t Clock::GuestTimeHoldCount() { return guest_time_hold_counter_.count(); }

bool Clock::is_guest_time_held() { return guest_time_hold_counter_.is_held(); }

uint64_t Clock::GuestTimeHoldEpoch() {
  return guest_time_hold_counter_.hold_epoch();
}

Clock::SavedState Clock::SaveState() {
  const uint64_t host_tick = Clock::QueryHostTickCount();
  const uint64_t host_sys = Clock::QueryHostSystemTime();
  std::lock_guard<tick_mutex_type> lock(tick_mutex_);
  SavedState out;
  out.time_scalar = guest_time_scalar_;
  out.tick_frequency = guest_tick_frequency_;
  out.system_time_base = guest_system_time_base_;
  if (cvars::clock_no_scaling) {
    const uint64_t eff_tick =
        guest_time_hold_counter_.is_held() ? held_host_tick_count_ : host_tick;
    out.guest_tick_count = ClockMulDiv64(eff_tick, guest_tick_ratio_.first,
                                         guest_tick_ratio_.second);
    const uint64_t eff_sys =
        guest_time_hold_counter_.is_held() ? held_host_system_time_ : host_sys;
    uint64_t num = 10000000;
    uint64_t den = guest_tick_frequency_;
    reduce_fraction(num, den);
    const uint64_t sys_offset = ClockMulDiv64(out.guest_tick_count, num, den);
    out.system_time_base = eff_sys > sys_offset ? (eff_sys - sys_offset) : 0;
  } else {
    if (!guest_time_hold_counter_.is_held()) {
      const uint64_t host_tick_delta =
          host_tick > last_host_tick_count_ ? host_tick - last_host_tick_count_
                                            : 0;
      last_guest_tick_count_ += ClockMulDiv64(
          host_tick_delta, guest_tick_ratio_.first, guest_tick_ratio_.second);
      last_host_tick_count_ = host_tick;
    }
    out.guest_tick_count = last_guest_tick_count_;
  }
  return out;
}

void Clock::RestoreState(const SavedState& state) {
  const uint64_t host_tick = Clock::QueryHostTickCount();
  const uint64_t host_sys = Clock::QueryHostSystemTime();
  const double scalar = state.time_scalar > 0.0 ? state.time_scalar : 1.0;
  const uint64_t freq = state.tick_frequency ? state.tick_frequency : 50000000;
  const auto ratio = ComputeGuestTickRatio(freq, scalar);
  std::lock_guard<tick_mutex_type> lock(tick_mutex_);
  guest_time_scalar_ = scalar;
  guest_tick_frequency_ = freq;
  guest_tick_ratio_ = ratio;
  guest_system_time_base_ = state.system_time_base;
  last_guest_tick_count_ = state.guest_tick_count;
  last_host_tick_count_ = host_tick;
  held_host_tick_count_ = host_tick;
  held_host_system_time_ = host_sys;
}

uint32_t Clock::ScaleGuestDurationMillis(uint32_t guest_ms) {
  if (cvars::clock_no_scaling) {
    return guest_ms;
  }

  constexpr uint64_t max = std::numeric_limits<uint32_t>::max();

  if (guest_ms >= max) {
    return max;
  } else if (!guest_ms) {
    return 0;
  }
  uint64_t scaled_ms = static_cast<uint64_t>(
      (static_cast<uint64_t>(guest_ms) * guest_time_scalar_));
  return static_cast<uint32_t>(std::min(scaled_ms, max));
}

int64_t Clock::ScaleGuestDurationFileTime(int64_t guest_file_time) {
  if (cvars::clock_no_scaling) {
    return static_cast<uint64_t>(guest_file_time);
  }

  if (!guest_file_time) {
    return 0;
  } else if (guest_file_time > 0) {
    // Absolute time.
    uint64_t guest_time = Clock::QueryGuestSystemTime();
    int64_t relative_time = guest_file_time - static_cast<int64_t>(guest_time);
    int64_t scaled_time =
        static_cast<int64_t>(relative_time * guest_time_scalar_);
    return static_cast<int64_t>(guest_time) + scaled_time;
  } else {
    // Relative time.
    uint64_t scaled_file_time = static_cast<uint64_t>(
        (static_cast<uint64_t>(guest_file_time) * guest_time_scalar_));
    // TODO(benvanik): check for overflow?
    return scaled_file_time;
  }
}

void Clock::ScaleGuestDurationTimeval(int32_t* tv_sec, int32_t* tv_usec) {
  if (cvars::clock_no_scaling) {
    return;
  }

  uint64_t scaled_sec = static_cast<uint64_t>(static_cast<uint64_t>(*tv_sec) *
                                              guest_time_scalar_);
  uint64_t scaled_usec = static_cast<uint64_t>(static_cast<uint64_t>(*tv_usec) *
                                               guest_time_scalar_);
  if (scaled_usec > std::numeric_limits<uint32_t>::max()) {
    uint64_t overflow_sec = scaled_usec / 1000000;
    scaled_usec -= overflow_sec * 1000000;
    scaled_sec += overflow_sec;
  }
  *tv_sec = int32_t(scaled_sec);
  *tv_usec = int32_t(scaled_usec);
}

}  // namespace xe
