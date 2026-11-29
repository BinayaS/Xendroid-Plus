#pragma once
// Pure C++20 logic for Phase 0 & 1 Live In-Process ABBA benchmarking
// (1-frame live property polling under debug.xendroid.live_bench=1,
// swap-synchronized block/arm markers, XSAV command parsing, and
// checkpoint-relative PadScript ticks).

#include <atomic>
#include <cstdint>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

namespace xendroid {

inline constexpr uint32_t kDefaultPropertyPollIntervalFrames = 30;
inline constexpr uint32_t kLiveBenchPropertyPollIntervalFrames = 1;

inline bool ParseLiveBenchFlag(std::string_view value) {
  return value == "1" || value == "true" || value == "TRUE";
}

inline uint32_t ComputeDebugPollInterval(bool live_bench) {
  return live_bench ? kLiveBenchPropertyPollIntervalFrames
                    : kDefaultPropertyPollIntervalFrames;
}

inline std::string_view StripPropertyNonce(std::string_view spec) {
  const size_t hash = spec.find('#');
  return hash == std::string_view::npos ? spec : spec.substr(0, hash);
}

struct LiveBenchMarkSpec {
  std::string arm;
  uint32_t block = 0;
  std::string phase;
  std::string nonce;
  bool pause_on_mark = false;
  bool valid = false;
};

// Parses:
// - Colon form: `"arm:block:phase"`, `"arm:block:phase:pause"`, with optional `#nonce`
// - KV form: `"arm=opt,block=1,phase=begin[,pause_on_mark=1]#nonce"`
inline LiveBenchMarkSpec ParseLiveBenchMarkSpec(std::string_view raw) {
  LiveBenchMarkSpec out;
  if (raw.empty()) {
    return out;
  }
  const size_t hash = raw.find('#');
  if (hash != std::string_view::npos) {
    out.nonce = std::string(raw.substr(hash + 1));
    raw = raw.substr(0, hash);
  }
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
    raw.remove_suffix(1);
  }
  if (raw.empty()) {
    return out;
  }

  // KV form if '=' is present.
  if (raw.find('=') != std::string_view::npos) {
    size_t pos = 0;
    bool has_block = false;
    while (pos < raw.size()) {
      size_t sep = raw.find_first_of(", \t", pos);
      if (sep == std::string_view::npos) {
        sep = raw.size();
      }
      std::string_view tok = raw.substr(pos, sep - pos);
      pos = sep + 1;
      if (tok.empty()) continue;
      const size_t eq = tok.find('=');
      if (eq == std::string_view::npos) continue;
      std::string_view k = tok.substr(0, eq);
      std::string_view v = tok.substr(eq + 1);
      if (k == "arm") {
        out.arm = std::string(v);
      } else if (k == "phase") {
        out.phase = std::string(v);
      } else if (k == "block" && !v.empty()) {
        auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), out.block);
        if (ec == std::errc{} && end == v.data() + v.size()) {
          has_block = true;
        }
      } else if (k == "pause_on_mark" || k == "pause") {
        out.pause_on_mark = ParseLiveBenchFlag(v);
      }
    }
    out.valid = !out.arm.empty() && !out.phase.empty() && has_block;
    return out;
  }

  // Colon form: arm:block:phase[:pause]
  const size_t c1 = raw.find(':');
  if (c1 == std::string_view::npos || c1 == 0) {
    return out;
  }
  const size_t c2 = raw.find(':', c1 + 1);
  if (c2 == std::string_view::npos || c2 == c1 + 1 || c2 + 1 >= raw.size()) {
    return out;
  }
  const std::string_view arm = raw.substr(0, c1);
  const std::string_view blk_sv = raw.substr(c1 + 1, c2 - (c1 + 1));
  std::string_view phase = raw.substr(c2 + 1);
  const size_t c3 = phase.find(':');
  if (c3 != std::string_view::npos) {
    const std::string_view flag = phase.substr(c3 + 1);
    phase = phase.substr(0, c3);
    if (phase.empty() || flag != "pause") {
      return out;
    }
    out.pause_on_mark = true;
  }
  auto [end, ec] = std::from_chars(blk_sv.data(), blk_sv.data() + blk_sv.size(),
                                   out.block);
  if (ec != std::errc{} || end != blk_sv.data() + blk_sv.size()) {
    return out;
  }
  out.arm = std::string(arm);
  out.phase = std::string(phase);
  out.valid = true;
  return out;
}

inline std::string FormatLiveBenchMarker(std::string_view phase,
                                         std::string_view arm,
                                         uint32_t block,
                                         uint64_t tick,
                                         uint32_t frame,
                                         uint32_t draws) {
  char buf[256] = {};
  std::snprintf(buf, sizeof(buf),
                "XDROID-BENCH-LIVE: phase=%.*s arm=%.*s block=%u "
                "tick=%llu frame=%u draws=%u",
                int(phase.size()), phase.data(), int(arm.size()), arm.data(),
                block, static_cast<unsigned long long>(tick), frame, draws);
  return std::string(buf);
}

// Tracks checkpoint-relative tick offset so PadScript replays from tick=0
// immediately after an XSAV restore even when the process swap counter keeps
// monotonically incrementing.
class CheckpointRelativeTickClock {
 public:
  void ResetOrigin(uint64_t raw_tick) { origin_ = raw_tick; }
  uint64_t origin() const { return origin_; }
  uint64_t RelativeTick(uint64_t raw_tick) const {
    return raw_tick >= origin_ ? (raw_tick - origin_) : 0;
  }

 private:
  uint64_t origin_ = 0;
};

enum class XsavCommandKind {
  kNone,
  kSaveMem,
  kRestoreMem,
  kSaveFile,
  kRestoreFile,
  kPause,
  kResume,
};

struct XsavCommandSpec {
  XsavCommandKind kind = XsavCommandKind::kNone;
  std::string path;
  std::string nonce;
  uint32_t entry_frame = 0;
  bool has_frame_target = false;
  bool relative_frame = false;
  bool valid = false;
};

// Parses:
//   save_mem[@<frame>][#nonce]
//   restore_mem[#nonce]
//   save_file:<relpath>[#nonce]
//   restore_file:<relpath>[#nonce]
//   pause[@<frame>|@+<delta>][#nonce]
//   resume[#nonce]
inline XsavCommandSpec ParseXsavCommandSpec(std::string_view raw) {
  XsavCommandSpec out;
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
    raw.remove_suffix(1);
  }
  if (raw.empty()) {
    return out;
  }
  const size_t hash = raw.find('#');
  if (hash != std::string_view::npos) {
    out.nonce = std::string(raw.substr(hash + 1));
    raw = raw.substr(0, hash);
  }
  if (raw == "save_mem" || raw.starts_with("save_mem@")) {
    if (raw != "save_mem") {
      const auto frame = raw.substr(9);
      if (frame.empty()) return out;
      auto [end, ec] = std::from_chars(frame.data(), frame.data() + frame.size(),
                                       out.entry_frame);
      if (ec != std::errc{} || end != frame.data() + frame.size()) return out;
      out.has_frame_target = true;
    }
    out.kind = XsavCommandKind::kSaveMem;
    out.valid = true;
    return out;
  }
  if (raw == "restore_mem") {
    out.kind = XsavCommandKind::kRestoreMem;
    out.valid = true;
    return out;
  }
  if (raw == "pause" || raw.starts_with("pause@")) {
    if (raw != "pause") {
      std::string_view target = raw.substr(6);
      if (target.empty()) return out;
      if (target.front() == '+') {
        out.relative_frame = true;
        target.remove_prefix(1);
        if (target.empty()) return out;
      }
      auto [end, ec] = std::from_chars(target.data(),
                                       target.data() + target.size(),
                                       out.entry_frame);
      if (ec != std::errc{} || end != target.data() + target.size()) return out;
      out.has_frame_target = true;
    }
    out.kind = XsavCommandKind::kPause;
    out.valid = true;
    return out;
  }
  if (raw == "resume") {
    out.kind = XsavCommandKind::kResume;
    out.valid = true;
    return out;
  }
  if (raw.starts_with("save_file:")) {
    std::string_view p = raw.substr(10);
    if (!p.empty()) {
      out.kind = XsavCommandKind::kSaveFile;
      out.path = std::string(p);
      out.valid = true;
    }
    return out;
  }
  if (raw.starts_with("restore_file:")) {
    std::string_view p = raw.substr(13);
    if (!p.empty()) {
      out.kind = XsavCommandKind::kRestoreFile;
      out.path = std::string(p);
      out.valid = true;
    }
    return out;
  }
  return out;
}

inline bool ShouldTriggerFramedPause(const XsavCommandSpec& spec,
                                     uint32_t abs_frame,
                                     uint64_t rel_tick) noexcept {
  if (!spec.valid || spec.kind != XsavCommandKind::kPause) {
    return false;
  }
  if (!spec.has_frame_target) {
    return true;
  }
  if (spec.relative_frame) {
    return rel_tick >= uint64_t(spec.entry_frame);
  }
  return abs_frame >= spec.entry_frame;
}

inline std::string FormatImmediatePauseCommand(std::string_view nonce) {
  if (nonce.empty()) {
    return "pause";
  }
  std::string out = "pause#";
  out.append(nonce.data(), nonce.size());
  return out;
}

inline std::string FormatMarkPauseNonce(std::string_view mark_nonce) {
  if (mark_nonce.empty()) {
    return "mark";
  }
  std::string out = "mark_";
  out.append(mark_nonce.data(), mark_nonce.size());
  return out;
}

// Pure-logic swap-boundary gate for deterministic pause@<frame> and
// pause@+<delta> commands (Melhoria B2). Holds framed pause commands until the
// exact target swap, then dispatches the ORIGINAL raw string ONCE so
// Emulator::XsavWorkerLoop's property dedup (polled == last_xsav_cmd_) stays
// exact while paused with zero re-execution.
class FramedPauseGate {
 public:
  struct Decision {
    bool dispatch = false;
    std::string command;
  };

  Decision Evaluate(std::string_view raw_cmd, uint32_t abs_frame,
                    uint64_t rel_tick) {
    if (raw_cmd.empty()) {
      last_dispatched_framed_.clear();
      return {true, {}};
    }
    const XsavCommandSpec spec = ParseXsavCommandSpec(raw_cmd);
    if (spec.valid && spec.kind == XsavCommandKind::kPause &&
        spec.has_frame_target) {
      if (raw_cmd == last_dispatched_framed_) {
        return {false, {}};
      }
      if (!ShouldTriggerFramedPause(spec, abs_frame, rel_tick)) {
        return {false, {}};
      }
      last_dispatched_framed_ = std::string(raw_cmd);
      return {true, last_dispatched_framed_};
    }
    last_dispatched_framed_.clear();
    return {true, std::string(raw_cmd)};
  }

  void Reset() { last_dispatched_framed_.clear(); }

 private:
  std::string last_dispatched_framed_;
};

// Pure-logic release condition for deterministic on-swap pause_on_mark freeze
// (Melhoria B2): releases immediately when bench_mark changes, when the command
// processor has pending CallInThread work (Pause/Shutdown), when the worker
// stops, or when the safety timeout elapses.
inline bool ShouldReleaseMarkPause(std::string_view latched_mark,
                                   std::string_view current_mark,
                                   bool has_pending_fns, bool worker_running,
                                   uint64_t elapsed_ms,
                                   uint64_t timeout_ms = 15000ull) noexcept {
  return !worker_running || has_pending_fns || current_mark != latched_mark ||
         elapsed_ms >= timeout_ms;
}

// Pure-logic failsafe yield gate for cooperative pause_on_mark handoff.
// Fast path when unarmed is a single atomic load (deadline_ns == 0 -> false)
// with zero clock reads. Auto-clears via CAS if the failsafe deadline elapses
// so GPU Commands can never park indefinitely.
class MarkPauseYieldGate {
 public:
  static constexpr uint64_t kDefaultTimeoutNs = 2'000'000'000ULL;

  void Request(uint64_t now_ns,
               uint64_t timeout_ns = kDefaultTimeoutNs) noexcept {
    const uint64_t effective_timeout = timeout_ns ? timeout_ns : 1ULL;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const uint64_t deadline = (max_u64 - now_ns) < effective_timeout
                                  ? max_u64
                                  : (now_ns + effective_timeout);
    deadline_ns_.store(deadline ? deadline : 1ULL, std::memory_order_release);
  }

  void Clear() noexcept {
    deadline_ns_.store(0ULL, std::memory_order_release);
  }

  bool IsArmedFast() const noexcept {
    return deadline_ns_.load(std::memory_order_acquire) != 0ULL;
  }

  uint64_t deadline_ns() const noexcept {
    return deadline_ns_.load(std::memory_order_acquire);
  }

  // Fast path: 1 atomic load when unarmed (returns false without invoking
  // now_ns_fn). When armed, compares now_ns against deadline and auto-clears
  // with CAS on expiration so a racing newer Request() is never clobbered.
  template <typename NowNsFn>
  bool ShouldYield(NowNsFn&& now_ns_fn) noexcept {
    uint64_t deadline = deadline_ns_.load(std::memory_order_acquire);
    if (deadline == 0ULL) {
      return false;
    }
    const uint64_t now_ns = static_cast<uint64_t>(now_ns_fn());
    if (now_ns < deadline) {
      return true;
    }
    deadline_ns_.compare_exchange_strong(deadline, 0ULL,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire);
    return false;
  }

  bool ShouldYieldAt(uint64_t now_ns) noexcept {
    return ShouldYield([now_ns]() noexcept { return now_ns; });
  }

 private:
  std::atomic<uint64_t> deadline_ns_{0ULL};
};

inline bool ResolveSafeXsavPath(const std::filesystem::path& storage_root,
                                std::string_view rel_path,
                                std::filesystem::path& out_path) {
  if (storage_root.empty() || rel_path.empty()) {
    return false;
  }
  std::filesystem::path rel(rel_path);
  if (rel.is_absolute()) {
    return false;
  }
  for (const auto& part : rel) {
    if (part == "..") {
      return false;
    }
  }
  const std::filesystem::path base =
      (storage_root / "xsav").lexically_normal();
  const std::filesystem::path candidate = (base / rel).lexically_normal();
  auto b_it = base.begin();
  auto c_it = candidate.begin();
  for (; b_it != base.end(); ++b_it, ++c_it) {
    if (c_it == candidate.end() || *b_it != *c_it) {
      return false;
    }
  }
  if (c_it == candidate.end()) {
    return false;
  }
  out_path = candidate;
  return true;
}

// XSAV v2 EDRAM snapshot scale policy.
//
// Technical rationale for rejecting draw_resolution_scale > 1x cleanly before
// mutating stream or emulator GPU state:
// 1. RenderTargetCache::PrepareFullEdram1280xRenderTargetForSnapshotRestoration
//    allocates a scaled (scale_native=0) k_32_FLOAT target while
//    ownership_ranges_ is private to RenderTargetCache.
// 2. Scaled edram_buffer_ (kEdramSizeBytes * sx * sy) interleaves 32bpp
//    (80*sx uint32/row) and 64bpp (40*sx uint64/row) tile strides; replicating
//    or downsampling raw untyped EDRAM bytes corrupts 64bpp tiles and depth
//    sub-tile precision across ownership transfers.
// 3. Resolved scaled targets live in VulkanTextureCache::scaled_resolve_buffer_
//    (512 MiB * sx * sy) outside guest physical RAM, so guest RAM snapshots
//    cannot faithfully reconstruct scaled resolve targets after restore.
struct XsavEdramScalePolicy {
  bool supported = false;
  const char* reject_reason = nullptr;
};

constexpr XsavEdramScalePolicy EvaluateXsavEdramScalePolicy(
    uint32_t draw_resolution_scale_x,
    uint32_t draw_resolution_scale_y) noexcept {
  if (draw_resolution_scale_x == 0u || draw_resolution_scale_y == 0u) {
    return {false, "invalid zero draw_resolution_scale"};
  }
  if (draw_resolution_scale_x != 1u || draw_resolution_scale_y != 1u) {
    return {false,
            "draw_resolution_scale > 1x is unsupported for XSAV v2 raw EDRAM "
            "snapshots (mixed 32bpp/64bpp scaled tile strides and out-of-RAM "
            "scaled_resolve_buffer_); use draw_resolution_scale=1x"};
  }
  return {true, nullptr};
}

// Pure-logic model of CommandProcessor::FrameStatsEndSwap() +
// VulkanCommandProcessor VkFrameSync 1-second reporting windows across pause /
// XSAV restore boundaries (Melhoria B1).
struct FrameStatsWindowSample {
  bool emitted = false;
  uint64_t frames = 0;
  uint64_t interval_samples = 0;
  double interval_avg_ms = 0.0;
  double interval_max_ms = 0.0;
  double swap_avg_ms = 0.0;
  double exec_avg_ms = 0.0;
  uint64_t long_intervals[3] = {};
};

struct GpuFrameWindowAccumulator {
  uint64_t frames = 0;
  uint64_t swap_ns = 0;
  uint64_t exec_ns = 0;
  uint64_t interval_ns = 0;
  uint64_t interval_samples = 0;
  uint64_t interval_max_ns = 0;
  uint64_t long_intervals[3] = {};
  uint64_t last_swap_ns = 0;
  uint64_t last_report_ns = 0;
  uint64_t reset_epoch = 0;

  void ResetAfterResume() {
    const uint64_t next_epoch = reset_epoch + 1;
    *this = GpuFrameWindowAccumulator{};
    reset_epoch = next_epoch;
  }

  bool RecordExecDuration(uint64_t begin_ns, uint64_t now_ns,
                          uint64_t begin_epoch) noexcept {
    if (!begin_ns || begin_epoch != reset_epoch) {
      return false;
    }
    if (now_ns >= begin_ns) {
      exec_ns += now_ns - begin_ns;
    }
    return true;
  }

  FrameStatsWindowSample OnSwapGuarded(uint64_t begin_ns, uint64_t now_ns,
                                       uint64_t begin_epoch) {
    if (!begin_ns || begin_epoch != reset_epoch) {
      return FrameStatsWindowSample{};
    }
    if (now_ns >= begin_ns) {
      swap_ns += now_ns - begin_ns;
    }
    return OnSwap(now_ns);
  }

  FrameStatsWindowSample OnSwap(uint64_t now_ns) {
    FrameStatsWindowSample out{};
    ++frames;
    if (last_swap_ns && now_ns >= last_swap_ns) {
      const uint64_t interval = now_ns - last_swap_ns;
      interval_ns += interval;
      ++interval_samples;
      if (interval > interval_max_ns) {
        interval_max_ns = interval;
      }
      long_intervals[0] += uint64_t(interval > 37000000ull);
      long_intervals[1] += uint64_t(interval > 50000000ull);
      long_intervals[2] += uint64_t(interval > 70000000ull);
    }
    last_swap_ns = now_ns;
    if (!last_report_ns) {
      last_report_ns = now_ns;
    } else if (now_ns >= last_report_ns &&
               now_ns - last_report_ns >= 1000000000ull && frames) {
      const double f = static_cast<double>(frames);
      const double iv_denom =
          static_cast<double>(interval_samples ? interval_samples : frames);
      out.emitted = true;
      out.frames = frames;
      out.interval_samples = interval_samples;
      out.interval_avg_ms = interval_ns / iv_denom / 1e6;
      out.interval_max_ms = interval_max_ns / 1e6;
      out.swap_avg_ms = swap_ns / f / 1e6;
      out.exec_avg_ms = exec_ns / f / 1e6;
      out.long_intervals[0] = long_intervals[0];
      out.long_intervals[1] = long_intervals[1];
      out.long_intervals[2] = long_intervals[2];
      const uint64_t keep_swap = last_swap_ns;
      const uint64_t keep_epoch = reset_epoch;
      *this = GpuFrameWindowAccumulator{};
      last_swap_ns = keep_swap;
      last_report_ns = now_ns;
      reset_epoch = keep_epoch;
    }
    return out;
  }
};

struct VkFrameSyncWindowTracker {
  uint64_t frames = 0;
  uint64_t last_report_ns = 0;

  void ResetAfterResume() { *this = VkFrameSyncWindowTracker{}; }

  bool OnSwap(uint64_t now_ns, uint64_t& out_frames) {
    ++frames;
    if (!last_report_ns) {
      last_report_ns = now_ns;
      return false;
    }
    if (now_ns >= last_report_ns && now_ns - last_report_ns >= 1000000000ull) {
      out_frames = frames;
      frames = 0;
      last_report_ns = now_ns;
      return true;
    }
    return false;
  }
};

}  // namespace xendroid
