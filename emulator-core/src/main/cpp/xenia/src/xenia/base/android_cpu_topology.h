/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_BASE_ANDROID_CPU_TOPOLOGY_H_
#define XENIA_BASE_ANDROID_CPU_TOPOLOGY_H_

#include <cstdint>

#if defined(__ANDROID__)
#include <cstdio>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace xe {

enum class AndroidThreadClass : uint8_t {
  // Latency-critical main GPU command / emulation threads (Prime + Mid cores).
  kPerformanceCritical = 0,
  // Async Vulkan shader/pipeline compiler workers (Little cores, nice +5).
  kBackgroundCompiler = 1,
  // Background log writer and non-critical disk I/O (Little cores, nice +10).
  kBackgroundIo = 2,
};

struct AndroidCpuTopology {
  uint64_t little_mask = 0;
  uint64_t mid_mask = 0;
  uint64_t big_mask = 0;
  uint64_t perf_mask = 0;
  uint64_t compiler_mask = 0;
  uint32_t cpu_count = 0;
  bool is_heterogeneous = false;
};

// Pure classifier so host unit tests and Android runtime share identical logic.
inline AndroidCpuTopology ClassifyCpuMaxFreqs(const uint32_t* max_freqs_khz,
                                              uint32_t count) {
  AndroidCpuTopology topo;
  topo.cpu_count = count > 64u ? 64u : count;
  if (topo.cpu_count == 0u || !max_freqs_khz) {
    return topo;
  }

  uint32_t min_freq = UINT32_MAX;
  uint32_t max_freq = 0u;
  for (uint32_t i = 0; i < topo.cpu_count; ++i) {
    if (max_freqs_khz[i] == 0u) {
      continue;
    }
    if (max_freqs_khz[i] < min_freq) {
      min_freq = max_freqs_khz[i];
    }
    if (max_freqs_khz[i] > max_freq) {
      max_freq = max_freqs_khz[i];
    }
  }

  // Require at least a 10% frequency spread to treat the SoC as big.LITTLE.
  if (min_freq == UINT32_MAX || max_freq == 0u ||
      max_freq <= min_freq + (min_freq / 10u)) {
    return topo;
  }

  // Lowest-frequency cluster (within +5% of min_freq) is the efficiency cluster
  // (e.g. Tensor G3 cores 0..3 Cortex-A510); highest-frequency cluster (within
  // -5% of max_freq) is the prime cluster (e.g. Tensor G3 core 8 Cortex-X3);
  // anything in between is the mid cluster (e.g. Tensor G3 cores 4..7 A715).
  const uint32_t little_cutoff = min_freq + (min_freq / 20u);
  const uint32_t big_cutoff = max_freq - (max_freq / 20u);
  for (uint32_t i = 0; i < topo.cpu_count; ++i) {
    if (max_freqs_khz[i] == 0u) {
      continue;
    }
    const uint64_t bit = UINT64_C(1) << i;
    if (max_freqs_khz[i] <= little_cutoff) {
      topo.little_mask |= bit;
    } else if (max_freqs_khz[i] >= big_cutoff) {
      topo.big_mask |= bit;
      topo.perf_mask |= bit;
    } else {
      topo.mid_mask |= bit;
      topo.perf_mask |= bit;
    }
  }
  // Background shader compilers run at nice +5 on Little + Mid cores (keeping
  // the Prime Cortex-X3 core dedicated to guest CPU / GPU Commands while still
  // letting idle Mid cores eliminate 300-600 ms cold shader stalls).
  topo.compiler_mask =
      topo.mid_mask != 0u ? (topo.little_mask | topo.mid_mask) : topo.little_mask;
  topo.is_heterogeneous = (topo.little_mask != 0u && topo.perf_mask != 0u);
  return topo;
}

inline const AndroidCpuTopology& GetAndroidCpuTopology() {
  static const AndroidCpuTopology kTopology = []() {
    AndroidCpuTopology topo;
#if defined(__ANDROID__)
    long nproc = sysconf(_SC_NPROCESSORS_CONF);
    if (nproc <= 0) {
      nproc = sysconf(_SC_NPROCESSORS_ONLN);
    }
    if (nproc > 64) {
      nproc = 64;
    }
    if (nproc > 0) {
      uint32_t freqs[64] = {};
      for (long i = 0; i < nproc; ++i) {
        char path[96];
        std::snprintf(
            path, sizeof(path),
            "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", i);
        FILE* f = std::fopen(path, "r");
        if (f) {
          unsigned long khz = 0;
          if (std::fscanf(f, "%lu", &khz) == 1 && khz > 0) {
            freqs[i] = static_cast<uint32_t>(khz);
          }
          std::fclose(f);
        }
      }
      topo = ClassifyCpuMaxFreqs(freqs, static_cast<uint32_t>(nproc));
    }
#endif
    return topo;
  }();
  return kTopology;
}

inline void ApplyAndroidThreadClass(AndroidThreadClass cls) {
#if defined(__ANDROID__)
  const AndroidCpuTopology& topo = GetAndroidCpuTopology();
  uint64_t mask = 0;
  switch (cls) {
    case AndroidThreadClass::kPerformanceCritical:
      if (topo.is_heterogeneous) {
        mask = topo.perf_mask;
      }
      break;
    case AndroidThreadClass::kBackgroundCompiler:
      setpriority(PRIO_PROCESS, 0, 5);
      if (topo.is_heterogeneous) {
        mask = topo.compiler_mask;
      }
      break;
    case AndroidThreadClass::kBackgroundIo:
      setpriority(PRIO_PROCESS, 0, 10);
      if (topo.is_heterogeneous) {
        mask = topo.little_mask;
      }
      break;
  }
  if (mask != 0u) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    int added = 0;
    for (uint32_t i = 0; i < topo.cpu_count && i < 64u; ++i) {
      if (mask & (UINT64_C(1) << i)) {
        CPU_SET(static_cast<int>(i), &cpuset);
        ++added;
      }
    }
    if (added > 0) {
      sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
    }
  }
#else
  (void)cls;
#endif
}

}  // namespace xe

#endif  // XENIA_BASE_ANDROID_CPU_TOPOLOGY_H_
