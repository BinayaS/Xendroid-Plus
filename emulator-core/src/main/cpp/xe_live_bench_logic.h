#pragma once
// Pure C++20 logic for Phase 0 & 1 Live In-Process ABBA benchmarking
// (1-frame live property polling under debug.xendroid.live_bench=1,
// swap-synchronized block/arm markers, XSAV command parsing, and
// checkpoint-relative PadScript ticks).

#include <cstdint>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
  bool valid = false;
};

// Parses:
// - Colon form: `"arm:block:phase"` or `"arm:block:phase#nonce"`
// - KV form: `"arm=opt,block=1,phase=begin#nonce"` or `"phase=begin arm=opt block=1"`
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
      }
    }
    out.valid = !out.arm.empty() && !out.phase.empty() && has_block;
    return out;
  }

  // Colon form: arm:block:phase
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
  const std::string_view phase = raw.substr(c2 + 1);
  if (phase.find(':') != std::string_view::npos) {
    return out;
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
  bool valid = false;
};

// Parses:
//   save_mem[#nonce]
//   restore_mem[#nonce]
//   save_file:<relpath>[#nonce]
//   restore_file:<relpath>[#nonce]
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
      auto [end, ec] = std::from_chars(frame.data(), frame.data() + frame.size(),
                                       out.entry_frame);
      if (ec != std::errc{} || end != frame.data() + frame.size()) return out;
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
  if (raw == "pause") {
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
  uint64_t long_intervals[3] = {};
};

struct GpuFrameWindowAccumulator {
  uint64_t frames = 0;
  uint64_t interval_ns = 0;
  uint64_t interval_samples = 0;
  uint64_t interval_max_ns = 0;
  uint64_t long_intervals[3] = {};
  uint64_t last_swap_ns = 0;
  uint64_t last_report_ns = 0;

  void ResetAfterResume() { *this = GpuFrameWindowAccumulator{}; }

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
      const double iv_denom =
          static_cast<double>(interval_samples ? interval_samples : frames);
      out.emitted = true;
      out.frames = frames;
      out.interval_samples = interval_samples;
      out.interval_avg_ms = interval_ns / iv_denom / 1e6;
      out.interval_max_ms = interval_max_ns / 1e6;
      out.long_intervals[0] = long_intervals[0];
      out.long_intervals[1] = long_intervals[1];
      out.long_intervals[2] = long_intervals[2];
      const uint64_t keep_swap = last_swap_ns;
      *this = GpuFrameWindowAccumulator{};
      last_swap_ns = keep_swap;
      last_report_ns = now_ns;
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
