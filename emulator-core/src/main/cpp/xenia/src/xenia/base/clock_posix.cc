/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <sys/time.h>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

#include "xenia/base/assert.h"
#include "xenia/base/clock.h"
#include "xenia/base/platform.h"

namespace xe {
namespace {

#if XE_ARCH_ARM64 && !defined(__APPLE__)
inline uint64_t ReadArm64CntfrqEl0() {
  static const uint64_t cached_cntfrq = []() -> uint64_t {
    uint64_t freq = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    return freq;
  }();
  return cached_cntfrq;
}

inline uint64_t ReadArm64CntvctEl0() {
  uint64_t ticks = 0;
  __asm__ volatile("mrs %0, cntvct_el0" : "=r"(ticks));
  return ticks;
}
#endif

// Samples ticks and frequency from the same underlying clock source so a
// runtime toggle of cvars::clock_source_raw can never mix cntvct_el0 ticks
// with a 1e9 Hz frequency (or clock_gettime nanoseconds with cntfrq_el0).
inline void QueryMonotonicTicksAndFreq(uint64_t* out_ticks,
                                       uint64_t* out_freq) {
#if XE_ARCH_ARM64 && !defined(__APPLE__)
  if (cvars::clock_source_raw) {
    const uint64_t cntfrq = ReadArm64CntfrqEl0();
    if (cntfrq != 0) {
      *out_ticks = ReadArm64CntvctEl0();
      *out_freq = cntfrq;
      return;
    }
  }
#endif
#ifdef __APPLE__
  static const uint64_t apple_freq = []() -> uint64_t {
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return (uint64_t)((1000000000ull * (uint64_t)info.denom) /
                      (uint64_t)info.numer);
  }();
  *out_ticks = mach_absolute_time();
  *out_freq = apple_freq;
#else
  timespec tp;
  int error = clock_gettime(CLOCK_MONOTONIC_RAW, &tp);
  assert_zero(error);
  *out_ticks = static_cast<uint64_t>(tp.tv_sec) * 1000000000ull +
               static_cast<uint64_t>(tp.tv_nsec);
  *out_freq = 1000000000ull;
#endif
}

}  // namespace

uint64_t Clock::host_tick_frequency_platform() {
#if XE_ARCH_ARM64 && !defined(__APPLE__)
  if (cvars::clock_source_raw) {
    const uint64_t cntfrq = ReadArm64CntfrqEl0();
    if (cntfrq != 0) {
      return cntfrq;
    }
  }
#endif
  static const uint64_t cached_freq = []() -> uint64_t {
#ifdef __APPLE__
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return (uint64_t)((1000000000ull * (uint64_t)info.denom) /
                      (uint64_t)info.numer);
#else
    // Fallback path converts clock_gettime(CLOCK_MONOTONIC_RAW) to nanoseconds
    // (1e9 ticks/sec), regardless of the quantization granularity reported by
    // the kernel. Keep the frequency locked to 1e9 Hz to match the unit
    // returned by host_tick_count_platform().
    return 1000000000ull;
#endif
  }();
  return cached_freq;
}

uint64_t Clock::host_tick_count_platform() {
#if XE_ARCH_ARM64 && !defined(__APPLE__)
  if (cvars::clock_source_raw && ReadArm64CntfrqEl0() != 0) {
    return ReadArm64CntvctEl0();
  }
#endif
#ifdef __APPLE__
  return mach_absolute_time();
#else
  timespec tp;
  int error = clock_gettime(CLOCK_MONOTONIC_RAW, &tp);
  assert_zero(error);

  return static_cast<uint64_t>(tp.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(tp.tv_nsec);
#endif
}

uint64_t Clock::QueryHostSystemTime() {
  // https://docs.microsoft.com/en-us/windows/win32/sysinfo/converting-a-time-t-value-to-a-file-time
  constexpr uint64_t seconds_per_day = 3600 * 24;
  // Don't forget the 89 leap days.
  constexpr uint64_t seconds_1601_to_1970 =
      ((369 * 365 + 89) * seconds_per_day);

  timeval now;
  int error = gettimeofday(&now, nullptr);
  assert_zero(error);

  // NT systems use 100ns intervals.
  return static_cast<uint64_t>(
      (static_cast<int64_t>(now.tv_sec) + seconds_1601_to_1970) * 10000000ull +
      now.tv_usec * 10);
}

// Avoid 64-bit overflow: ticks * units overflows uint64 in ~31 min at 100 ns.
static uint64_t TicksTo(uint64_t ticks, uint64_t units, uint64_t freq) {
  if (!freq) {
    return 0;
  }
#if defined(__SIZEOF_INT128__)
  return static_cast<uint64_t>(
      (static_cast<unsigned __int128>(ticks) * units) / freq);
#else
  return (ticks / freq) * units + ((ticks % freq) * units) / freq;
#endif
}

uint64_t Clock::QueryHostUptimeMillis() {
  uint64_t ticks = 0;
  uint64_t freq = 0;
  QueryMonotonicTicksAndFreq(&ticks, &freq);
  return TicksTo(ticks, 1000, freq);
}

uint64_t Clock::QueryHostInterruptTime() {
  // 100 ns units, as KUSER_SHARED InterruptTime on Windows.
  uint64_t ticks = 0;
  uint64_t freq = 0;
  QueryMonotonicTicksAndFreq(&ticks, &freq);
  return TicksTo(ticks, 10000000ull, freq);
}
}  // namespace xe
