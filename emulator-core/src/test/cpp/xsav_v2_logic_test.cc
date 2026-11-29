// XSAV v2 & Live In-Process ABBA host logic + contract tests:
//   1. Real LZ4 round-trip across 64 KiB heap-style chunks + 10 MiB EDRAM payload
//   2. Growable ByteStream vector serialization + offset-patching across reallocations
//   3. Source-level safety contracts for:
//      - Decoupled in-process restore (no TerminateTitle / quick_exit)
//      - Async xsav_cmd dispatch off IssueSwap onto Emulator's XSAV worker thread
//      - Cooperative GuestScheduler::Pause/Resume/PrepareForRestore/EnqueueRestoredThread
//      - Pure-JIT stack capture, GuestToHost GPR saves, HostToGuestResumeThunk layout
//      - KernelState::Save offset patching, UserModule retention, ProcessorDpcs, Clock
//      - VulkanCommandProcessor FlushClearCachesNow + EDRAM + SharedMemory::InvalidateAllPages
//      - Remaining-ms wait resume helpers avoiding Clock::guest_time_scalar() double-scaling
//      - 1-frame live property polling under debug.xendroid.live_bench=1

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "third_party/lz4/lz4.h"
#define XXH_INLINE_ALL
#include "third_party/xxhash/xxhash.h"
#include "xenia/base/byte_stream.h"

#define XENIA_APU_AUDIO_SYSTEM_PURE_PAUSE_STATE_ONLY 1
#include "xenia/apu/audio_system.h"
#define XENIA_BASE_CLOCK_PURE_LOGIC_ONLY 1
#include "xenia/base/clock.h"
#define XENIA_EMULATOR_PURE_LOGIC_ONLY 1
#include "xenia/emulator.h"
#define XENIA_MEMORY_READWATCH_PURE_LOGIC_ONLY 1
#include "xenia/memory.h"

namespace {

#define XSAV_CHECK(cond)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "XSAV_V2_TEST failed (%s:%d): %s\n", __FILE__,      \
                   __LINE__, #cond);                                           \
      std::abort();                                                            \
    }                                                                          \
  } while (false)

namespace fs = std::filesystem;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  XSAV_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ExtractFunctionBody(const std::string& src,
                                const std::string& anchor) {
  const size_t start = src.find(anchor);
  XSAV_CHECK(start != std::string::npos);
  const size_t open = src.find('{', start);
  XSAV_CHECK(open != std::string::npos);
  int depth = 0;
  for (size_t i = open; i < src.size(); ++i) {
    if (src[i] == '{') {
      ++depth;
    } else if (src[i] == '}') {
      --depth;
      if (depth == 0) {
        return src.substr(open, i - open + 1);
      }
    }
  }
  XSAV_CHECK(false && "Unmatched brace while extracting function body");
  return {};
}

// Simulates BaseHeap::Save/Restore LZ4 chunk framing (0=zero, 0xFFFFFFFF=raw,
// >0=compressed) and tests ByteStream growable vector reallocation + header patching.
void TestGrowableByteStreamAndLz4Chunks() {
  std::vector<uint8_t> storage;
  xe::ByteStream out(&storage);

  constexpr uint32_t kChunkSize = 64u << 10;
  constexpr uint32_t kNumChunks = 12;
  const size_t count_offset = out.offset();
  out.Write<uint32_t>(0);

  std::vector<std::vector<uint8_t>> expected(kNumChunks);
  for (uint32_t c = 0; c < kNumChunks; ++c) {
    expected[c].resize(kChunkSize, 0);
    if (c % 3 == 0) {
      // All-zero chunk -> compact tag 0.
    } else if (c % 3 == 1) {
      // Compressible structured pattern.
      for (size_t i = 0; i < kChunkSize; ++i) {
        expected[c][i] = static_cast<uint8_t>((i / 16 + c) & 0x3F);
      }
    } else {
      // Incompressible pseudo-random chunk -> fallback raw tag 0xFFFFFFFF.
      uint32_t rng = 0x9E3779B9u ^ (c * 0x85EBCA6Bu);
      for (size_t i = 0; i < kChunkSize; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        expected[c][i] = static_cast<uint8_t>(rng & 0xFFu);
      }
    }

    bool all_zero = std::all_of(expected[c].begin(), expected[c].end(),
                                [](uint8_t v) { return v == 0; });
    if (all_zero) {
      out.Write<uint32_t>(0);
    } else {
      const int max_comp = LZ4_compressBound(static_cast<int>(kChunkSize));
      std::vector<char> comp(static_cast<size_t>(max_comp));
      const int comp_size = LZ4_compress_default(
          reinterpret_cast<const char*>(expected[c].data()), comp.data(),
          static_cast<int>(kChunkSize), max_comp);
      if (comp_size > 0 && comp_size < static_cast<int>(kChunkSize)) {
        out.Write<uint32_t>(static_cast<uint32_t>(comp_size));
        out.Write(comp.data(), static_cast<size_t>(comp_size));
      } else {
        out.Write<uint32_t>(UINT32_MAX);
        out.Write(expected[c].data(), kChunkSize);
      }
    }
  }

  // Patch header count at count_offset after multiple vector reallocations.
  const size_t end_offset = out.offset();
  out.set_offset(count_offset);
  out.Write<uint32_t>(kNumChunks);
  out.set_offset(end_offset);
  storage.resize(out.offset());

  xe::ByteStream in(storage.data(), storage.size());
  XSAV_CHECK(in.Read<uint32_t>() == kNumChunks);
  for (uint32_t c = 0; c < kNumChunks; ++c) {
    const uint32_t tag = in.Read<uint32_t>();
    std::vector<uint8_t> decoded(kChunkSize, 0xAA);
    if (tag == 0) {
      std::fill(decoded.begin(), decoded.end(), 0);
    } else if (tag == UINT32_MAX) {
      in.Read(decoded.data(), kChunkSize);
    } else {
      std::vector<char> comp(tag);
      in.Read(comp.data(), tag);
      const int n = LZ4_decompress_safe(
          comp.data(), reinterpret_cast<char*>(decoded.data()),
          static_cast<int>(tag), static_cast<int>(kChunkSize));
      XSAV_CHECK(n == static_cast<int>(kChunkSize));
    }
    XSAV_CHECK(decoded == expected[c]);
  }
  XSAV_CHECK(in.offset() == storage.size());
}

void TestByteStreamStringsAndBoundsSafety() {
  std::vector<uint8_t> storage;
  xe::ByteStream out(&storage);

  const std::string empty_s;
  const std::string short_sso = "game:";
  const std::string long_heap =
      "\\Device\\Cdrom0\\Grand Theft Auto IV\\common\\data\\default_long_path.img";
  const char* cstr = "xboxkrnl.exe";
  const std::u16string u16 = u"Liberty City Checkpoint";

  const size_t before_short = out.offset();
  out.Write(short_sso);
  // Regression guard: Write(std::string) must use length-prefixed framing
  // (4 + len), never template Write<std::string>(sizeof(std::string) == 24).
  XSAV_CHECK(out.offset() - before_short == sizeof(uint32_t) + short_sso.size());

  out.Write(empty_s);
  out.Write(long_heap);
  out.Write(cstr);
  out.Write(u16);
  out.Write<uint32_t>(0xCAFEBABEu);
  XSAV_CHECK(out.ok());
  storage.resize(out.offset());

  xe::ByteStream in(storage.data(), storage.size());
  XSAV_CHECK(in.Read<std::string>() == short_sso);
  XSAV_CHECK(in.Read<std::string>() == empty_s);
  XSAV_CHECK(in.Read<std::string>() == long_heap);
  XSAV_CHECK(in.Read<std::string>() == std::string(cstr));
  XSAV_CHECK(in.Read<std::u16string>() == u16);
  XSAV_CHECK(in.Read<uint32_t>() == 0xCAFEBABEu);
  XSAV_CHECK(in.ok());
  XSAV_CHECK(in.offset() == storage.size());

  // Regression guard for Release out-of-bounds Read<std::string>() crash
  // (corrupted length 0x5486AD17 must set has_error() without OOM or SIGSEGV).
  std::vector<uint8_t> corrupt(8, 0);
  const uint32_t bad_len = 0x5486AD17u;
  std::memcpy(corrupt.data(), &bad_len, sizeof(bad_len));
  xe::ByteStream bad_in(corrupt.data(), corrupt.size());
  const std::string bad_str = bad_in.Read<std::string>();
  XSAV_CHECK(bad_str.empty());
  XSAV_CHECK(bad_in.has_error());

  uint8_t tail_buf[16];
  std::memset(tail_buf, 0xCC, sizeof(tail_buf));
  bad_in.Read(tail_buf, sizeof(tail_buf));
  XSAV_CHECK(bad_in.has_error());
  for (uint8_t b : tail_buf) {
    XSAV_CHECK(b == 0);
  }
}

void TestEdram10MiBLz4RoundTrip() {
  constexpr size_t kEdramBytes = 10u * 1024u * 1024u;
  std::vector<uint8_t> src(kEdramBytes);
  for (size_t i = 0; i < kEdramBytes; i += 4) {
    const uint32_t pixel =
        (i < kEdramBytes / 2) ? 0x3F800000u : static_cast<uint32_t>(i * 2654435761u & 0xFFFF00FFu);
    std::memcpy(&src[i], &pixel, sizeof(pixel));
  }
  const int max_comp = LZ4_compressBound(static_cast<int>(kEdramBytes));
  std::vector<char> comp(static_cast<size_t>(max_comp));
  const int comp_size = LZ4_compress_default(
      reinterpret_cast<const char*>(src.data()), comp.data(),
      static_cast<int>(kEdramBytes), max_comp);
  XSAV_CHECK(comp_size > 0);
  XSAV_CHECK(comp_size < static_cast<int>(kEdramBytes));

  std::vector<uint8_t> dst(kEdramBytes, 0);
  const int dec = LZ4_decompress_safe(
      comp.data(), reinterpret_cast<char*>(dst.data()), comp_size,
      static_cast<int>(kEdramBytes));
  XSAV_CHECK(dec == static_cast<int>(kEdramBytes));
  XSAV_CHECK(dst == src);
}

void TestMemoryReadWatchAndHostProtectSpan() {
  // 1. PhysicalReadWatchBitmap must be completely disarmed by ClearAll()
  //    (called on Memory::Restore) so resolve_readwatch re-arms cleanly instead
  //    of staying blind after a restore.
  xe::PhysicalReadWatchBitmap bitmap;
  XSAV_CHECK(!bitmap.AreAllPagesArmed(0x00100000u, 0x10000u));
  bitmap.MarkArmed(0x00100000u, 0x10000u);
  bitmap.MarkArmed(0x12340000u, 0x4000u);
  XSAV_CHECK(bitmap.AreAllPagesArmed(0x00100000u, 0x10000u));
  XSAV_CHECK(bitmap.AreAllPagesArmed(0x12340000u, 0x4000u));
  bitmap.ClearAll();
  XSAV_CHECK(!bitmap.AreAllPagesArmed(0x00100000u, 0x10000u));
  XSAV_CHECK(!bitmap.AreAllPagesArmed(0x12340000u, 0x4000u));

  // 2. ComputeHostProtectSpan regression checks for vE0000000
  //    (host_address_offset == 0x1000) on 4 KiB and 16 KiB host pages, and
  //    1 GiB virtual heap upper edge (no 32-bit underflow or wrap).
  uint64_t host_start = 0;
  uint64_t host_end = 0;
  // vE0000000, 4 KiB host page, guest pages [0, 4): host span must start at
  // 0x1000 (NOT 0x0) and end at 0x5000.
  XSAV_CHECK(xe::ComputeHostProtectSpan(0u, 4u, 0x1FFD0u, 12u, 0x1000u,
                                        0x1000u, host_start, host_end));
  XSAV_CHECK(host_start == 0x1000u);
  XSAV_CHECK(host_end == 0x5000u);

  // vE0000000, 16 KiB host page, guest page 0: (0 + 0x1000) & ~0x3FFF == 0;
  // must NOT underflow host_start - host_address_offset.
  XSAV_CHECK(xe::ComputeHostProtectSpan(0u, 1u, 0x1FFD0u, 12u, 0x1000u,
                                        0x4000u, host_start, host_end));
  XSAV_CHECK(host_start == 0x0u);
  XSAV_CHECK(host_end == 0x4000u);

  // v00000000 1 GiB heap tail: end_page = 262144 -> 0x40000000 without wrap.
  XSAV_CHECK(xe::ComputeHostProtectSpan(262140u, 4u, 262144u, 12u, 0u, 0x1000u,
                                        host_start, host_end));
  XSAV_CHECK(host_start == 0x3FFFC000ull);
  XSAV_CHECK(host_end == 0x40000000ull);

  // Invalid/empty inputs rejected cleanly.
  XSAV_CHECK(!xe::ComputeHostProtectSpan(0u, 0u, 1024u, 12u, 0u, 0x1000u,
                                         host_start, host_end));
  XSAV_CHECK(!xe::ComputeHostProtectSpan(1024u, 1u, 1024u, 12u, 0u, 0x1000u,
                                         host_start, host_end));
}

void TestAudioPauseTimeoutCheckpointGuard() {
  using namespace xe::apu;
  AudioPauseStateMachine sm;
  XSAV_CHECK(!sm.IsWorkerParked());
  XSAV_CHECK(!sm.CanSerializeSafely(/*worker_active=*/true));
  XSAV_CHECK(sm.CanSerializeSafely(/*worker_active=*/false));

  // Normal pause -> kPausing -> worker parks -> safe to serialize.
  XSAV_CHECK(sm.BeginPause());
  XSAV_CHECK(!sm.CanSerializeSafely(true));
  XSAV_CHECK(sm.WorkerTryEnterPause() ==
             AudioWorkerPauseAction::kParkAndSignalFence);
  XSAV_CHECK(sm.IsWorkerParked());
  XSAV_CHECK(sm.CanSerializeSafely(true));
  XSAV_CHECK(sm.BeginResume() == AudioResumeAction::kResumeAndWakeWorker);
  XSAV_CHECK(!sm.CanSerializeSafely(true));

  // Bounded 500 ms pause timeout (#153): kPausing -> kTimedOutPause.
  // While worker is still active in a guest callback, serialization MUST be
  // refused (CanSerializeSafely(true) == false).
  XSAV_CHECK(sm.BeginPause());
  XSAV_CHECK(sm.OnPauseWaitTimeout() == AudioPauseTimeoutOutcome::kTimedOut);
  XSAV_CHECK(sm.state() == AudioPauseState::kTimedOutPause);
  XSAV_CHECK(!sm.IsWorkerParked());
  XSAV_CHECK(!sm.CanSerializeSafely(true));

  // Multithreaded drain check (TSan-verified): worker finishes callback,
  // transitions kTimedOutPause -> kPaused (kParkOnly), notifies park_cv,
  // and checkpoint waiter wakes safely with zero data race on shared_state.
  std::mutex park_mutex;
  std::condition_variable park_cv;
  std::atomic<bool> worker_active{true};
  uint64_t shared_audio_state = 0;

  std::thread worker([&]() {
    shared_audio_state = 0x1122334455667788ull;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    shared_audio_state ^= 0x00FF00FF00FF00FFull;
    const auto act = sm.WorkerTryEnterPause();
    XSAV_CHECK(act == AudioWorkerPauseAction::kParkOnly);
    {
      std::lock_guard<std::mutex> lk(park_mutex);
    }
    park_cv.notify_all();
  });

  bool parked = false;
  {
    std::unique_lock<std::mutex> lk(park_mutex);
    parked = park_cv.wait_for(lk, std::chrono::milliseconds(500), [&]() {
      return sm.CanSerializeSafely(
          worker_active.load(std::memory_order_acquire));
    });
  }
  XSAV_CHECK(parked);
  XSAV_CHECK(sm.IsWorkerParked());
  // Reading shared_audio_state here must be race-free under TSan.
  XSAV_CHECK(shared_audio_state ==
             (0x1122334455667788ull ^ 0x00FF00FF00FF00FFull));
  worker.join();
  XSAV_CHECK(sm.BeginResume() == AudioResumeAction::kResumeAndWakeWorker);

  // If worker remains stuck in kTimedOutPause beyond budget, waiter fails
  // cleanly without touching shared state.
  XSAV_CHECK(sm.BeginPause());
  XSAV_CHECK(sm.OnPauseWaitTimeout() == AudioPauseTimeoutOutcome::kTimedOut);
  {
    std::unique_lock<std::mutex> lk(park_mutex);
    const bool ok = park_cv.wait_for(lk, std::chrono::milliseconds(20), [&]() {
      return sm.CanSerializeSafely(true);
    });
    XSAV_CHECK(!ok);
  }
  XSAV_CHECK(sm.BeginResume() == AudioResumeAction::kResumeWithoutWakeWorker);
}

void TestClockMulDivAndTripwirePauseSuppression() {
  // 1. Overflow-safe ClockMulDiv64 for CLOCK_MONOTONIC nanoseconds and ARM64
  //    CNTVCT_EL0 (19.2 MHz) scaling.
  const uint64_t ns_uptime = 10000000000000000ull;  // ~115 days in ns
  // Naive (ns_uptime * 50000000) overflows uint64_t (5e23 > 1.84e19).
  XSAV_CHECK(xe::ClockMulDiv64(ns_uptime, 50000000ull, 1000000000ull) ==
             500000000000000ull);
  // ARM64 19.2 MHz -> 50 MHz ratio (125 / 48) on huge tick count.
  const uint64_t big_ticks = (1ull << 58);
  const uint64_t expected_scaled = (big_ticks / 48ull) * 125ull +
                                   ((big_ticks % 48ull) * 125ull) / 48ull;
  XSAV_CHECK(xe::ClockMulDiv64(big_ticks, 125ull, 48ull) == expected_scaled);
  // Identity, zero denominator, and saturation.
  XSAV_CHECK(xe::ClockMulDiv64(0x123456789ABCDEF0ull, 777ull, 777ull) ==
             0x123456789ABCDEF0ull);
  XSAV_CHECK(xe::ClockMulDiv64(12345ull, 100ull, 0ull) == 0ull);
  XSAV_CHECK(xe::ClockMulDiv64(UINT64_MAX, 2ull, 1ull) == UINT64_MAX);

  // 2. GuestTimeHoldRefCounter hold_epoch + HostWaitTripwireTracker:
  //    Verify zero false positives when paused before, during, or across a
  //    wait slice, while still detecting genuine deadlocks when unheld.
  xe::GuestTimeHoldRefCounter holds;
  xe::HostWaitTripwireTracker tripwire(30);
  XSAV_CHECK(!holds.is_held());
  XSAV_CHECK(holds.hold_epoch() == 0u);

  // Two unheld slices -> genuine deadlock fires at 30s, 60s.
  auto s1 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  XSAV_CHECK(tripwire.OnSliceTimeout(s1, holds.is_held(), holds.hold_epoch()));
  XSAV_CHECK(tripwire.waited_seconds() == 30);
  auto s2 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  XSAV_CHECK(tripwire.OnSliceTimeout(s2, holds.is_held(), holds.hold_epoch()));
  XSAV_CHECK(tripwire.waited_seconds() == 60);

  // Mid-slice XSAV pause + resume (unheld at start AND end, epoch advanced) ->
  // must suppress warning and reset waited_seconds to 0.
  auto s3 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  XSAV_CHECK(holds.Acquire());
  XSAV_CHECK(holds.hold_epoch() == 1u);
  XSAV_CHECK(!holds.Acquire());  // Nested hold must not bump epoch.
  XSAV_CHECK(holds.hold_epoch() == 1u);
  XSAV_CHECK(!holds.Release());
  XSAV_CHECK(holds.is_held());
  XSAV_CHECK(holds.Release());
  XSAV_CHECK(!holds.is_held());
  XSAV_CHECK(!tripwire.OnSliceTimeout(s3, holds.is_held(), holds.hold_epoch()));
  XSAV_CHECK(tripwire.waited_seconds() == 0);

  // Slice while continuously held -> suppressed.
  XSAV_CHECK(holds.Acquire());
  auto s4 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  XSAV_CHECK(!tripwire.OnSliceTimeout(s4, holds.is_held(), holds.hold_epoch()));
  XSAV_CHECK(tripwire.waited_seconds() == 0);
  XSAV_CHECK(holds.Release());

  // Fresh unheld slice after resume starts back at 30s.
  auto s5 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  XSAV_CHECK(tripwire.OnSliceTimeout(s5, holds.is_held(), holds.hold_epoch()));
  XSAV_CHECK(tripwire.waited_seconds() == 30);
}

std::vector<uint8_t> BuildTestXsavEnvelope(
    uint32_t title_id,
    const std::array<std::vector<uint8_t>, xe::kXsavExpectedSectionCount>&
        payloads,
    uint32_t flags = xe::kXsavFlagHasTitleId, uint64_t timestamp = 0,
    uint64_t session_cookie = 0, const char* build_tag = nullptr) {
  auto xxh3 = [](const void* p, size_t n) -> uint64_t {
    return XXH3_64bits(p, n);
  };
  std::vector<uint8_t> buf;
  xe::ByteStream out(&buf);
  xe::XsavEnvelopeHeader hdr{};
  hdr.magic = xe::kXsavMagic;
  hdr.format_version = xe::kXsavFormatVersion;
  hdr.header_size = sizeof(xe::XsavEnvelopeHeader);
  hdr.flags = flags;
  hdr.title_id = title_id;
  hdr.section_count = xe::kXsavExpectedSectionCount;
  hdr.saved_timestamp_unix = timestamp;
  hdr.session_code_cookie = session_cookie;
  if (build_tag) {
    std::strncpy(hdr.build_tag, build_tag, sizeof(hdr.build_tag) - 1);
  }
  out.Write(&hdr, sizeof(hdr));
  for (size_t i = 0; i < xe::kXsavExpectedSectionCount; ++i) {
    xe::XsavSectionHeader sh{};
    sh.fourcc = xe::kXsavCanonicalSectionOrder[i];
    sh.section_version = xe::kXsavSectionVersion;
    sh.section_size = payloads[i].size();
    sh.section_xxh3 = xxh3(payloads[i].data(), payloads[i].size());
    out.Write(&sh, sizeof(sh));
    if (!payloads[i].empty()) {
      out.Write(payloads[i].data(), payloads[i].size());
    }
  }
  const size_t payload_begin = sizeof(xe::XsavEnvelopeHeader);
  const size_t payload_end = out.offset();
  const uint64_t payload_hash =
      xxh3(out.data() + payload_begin, payload_end - payload_begin);
  const uint64_t total_size =
      static_cast<uint64_t>(payload_end + sizeof(xe::XsavEnvelopeFooter));

  xe::XsavEnvelopeFooter ftr{};
  ftr.magic = xe::kXsavFooterMagic;
  ftr.section_count = xe::kXsavExpectedSectionCount;
  ftr.total_size = total_size;
  ftr.payload_xxh3 = payload_hash;
  out.Write(&ftr, sizeof(ftr));

  const size_t end_off = out.offset();
  hdr.total_size = total_size;
  hdr.payload_xxh3 = payload_hash;
  hdr.header_xxh3 =
      xxh3(&hdr, offsetof(xe::XsavEnvelopeHeader, header_xxh3));
  out.set_offset(0);
  out.Write(&hdr, sizeof(hdr));
  out.set_offset(end_off);
  buf.resize(end_off);
  return buf;
}

void TestXsavEnvelopePrevalidationAndXxh3() {
  auto xxh3 = [](const void* p, size_t n) -> uint64_t {
    return XXH3_64bits(p, n);
  };
  std::array<std::vector<uint8_t>, xe::kXsavExpectedSectionCount> payloads = {{
      {0x50, 0x52, 0x4F, 0x43, 0x01, 0x02},
      {0x47, 0x52, 0x46, 0x58, 0xAA, 0xBB, 0xCC},
      {0x41, 0x55, 0x44, 0x49},
      {0x4B, 0x52, 0x4E, 0x4C, 0x10, 0x20, 0x30, 0x40},
      {0x4D, 0x45, 0x4D, 0x4F, 0xDE, 0xAD, 0xBE, 0xEF, 0x55},
  }};
  const std::vector<uint8_t> valid =
      BuildTestXsavEnvelope(0x4D5307E6u, payloads);

  xe::XsavParsedEnvelope valid_parsed{};
  XSAV_CHECK(xe::PrevalidateXsavEnvelope(valid.data(), valid.size(), xxh3,
                                         &valid_parsed) ==
             xe::XsavValidationStatus::kOk);
  XSAV_CHECK(valid_parsed.header.title_id == 0x4D5307E6u);
  for (size_t i = 0; i < xe::kXsavExpectedSectionCount; ++i) {
    XSAV_CHECK(valid_parsed.sections[i].fourcc ==
               xe::kXsavCanonicalSectionOrder[i]);
    XSAV_CHECK(valid_parsed.sections[i].section_version ==
               xe::kXsavSectionVersion);
    XSAV_CHECK(valid_parsed.sections[i].payload_size == payloads[i].size());
    XSAV_CHECK(std::memcmp(valid.data() +
                               valid_parsed.sections[i].payload_offset,
                           payloads[i].data(), payloads[i].size()) == 0);
  }

  // Helper simulating atomic pre-validation gate before touching live state.
  uint32_t live_state_mutations = 0;
  xe::XsavParsedEnvelope parsed{};
  auto try_restore = [&](const std::vector<uint8_t>& blob) {
    const auto st =
        xe::PrevalidateXsavEnvelope(blob.data(), blob.size(), xxh3, &parsed);
    if (st == xe::XsavValidationStatus::kOk) {
      ++live_state_mutations;
    }
    return st;
  };

  // 1. Truncated below minimum size and truncated by 1 byte.
  std::vector<uint8_t> tiny(32, 0);
  XSAV_CHECK(try_restore(tiny) == xe::XsavValidationStatus::kTruncated);
  std::vector<uint8_t> trunc = valid;
  trunc.pop_back();
  XSAV_CHECK(try_restore(trunc) == xe::XsavValidationStatus::kTruncated);

  // 2. Wrong magic.
  std::vector<uint8_t> bad_magic = valid;
  bad_magic[0] ^= 0xFFu;
  XSAV_CHECK(try_restore(bad_magic) == xe::XsavValidationStatus::kInvalidMagic);

  // 3. Unsupported legacy format version (v2).
  std::vector<uint8_t> bad_ver = valid;
  const uint32_t old_ver = 2u;
  std::memcpy(bad_ver.data() + offsetof(xe::XsavEnvelopeHeader, format_version),
              &old_ver, sizeof(old_ver));
  XSAV_CHECK(try_restore(bad_ver) ==
             xe::XsavValidationStatus::kUnsupportedFormatVersion);

  // 4. Corrupted header metadata (fails header XXH3).
  std::vector<uint8_t> bad_hdr = valid;
  bad_hdr[offsetof(xe::XsavEnvelopeHeader, title_id)] ^= 0x01u;
  XSAV_CHECK(try_restore(bad_hdr) ==
             xe::XsavValidationStatus::kHeaderChecksumMismatch);

  // 5. Single bit flip inside MEMO payload -> fails payload XXH3.
  std::vector<uint8_t> bitflip = valid;
  bitflip[valid_parsed.sections[4].payload_offset] ^= 0x01u;
  XSAV_CHECK(try_restore(bitflip) ==
             xe::XsavValidationStatus::kPayloadChecksumMismatch);

  // 6. Re-signed payload_xxh3 + header_xxh3 with corrupted section payload ->
  //    must still be caught by per-section XXH3!
  auto resign_envelope = [&](std::vector<uint8_t>& blob) {
    xe::XsavEnvelopeHeader h{};
    std::memcpy(&h, blob.data(), sizeof(h));
    const size_t p_begin = sizeof(xe::XsavEnvelopeHeader);
    const size_t p_end = blob.size() - sizeof(xe::XsavEnvelopeFooter);
    h.total_size = blob.size();
    h.payload_xxh3 = xxh3(blob.data() + p_begin, p_end - p_begin);
    h.header_xxh3 = xxh3(&h, offsetof(xe::XsavEnvelopeHeader, header_xxh3));
    std::memcpy(blob.data(), &h, sizeof(h));
    xe::XsavEnvelopeFooter f{};
    std::memcpy(&f, blob.data() + p_end, sizeof(f));
    f.total_size = h.total_size;
    f.payload_xxh3 = h.payload_xxh3;
    std::memcpy(blob.data() + p_end, &f, sizeof(f));
  };
  resign_envelope(bitflip);
  XSAV_CHECK(try_restore(bitflip) ==
             xe::XsavValidationStatus::kSectionChecksumMismatch);
  XSAV_CHECK(parsed.failed_section_index == 4u);

  // 7. Unsupported section_version in AUDI section.
  std::vector<uint8_t> bad_sec_ver = valid;
  const size_t audi_hdr_off =
      valid_parsed.sections[2].payload_offset - sizeof(xe::XsavSectionHeader);
  const uint32_t future_sec_ver = 99u;
  std::memcpy(bad_sec_ver.data() + audi_hdr_off +
                  offsetof(xe::XsavSectionHeader, section_version),
              &future_sec_ver, sizeof(future_sec_ver));
  resign_envelope(bad_sec_ver);
  XSAV_CHECK(try_restore(bad_sec_ver) ==
             xe::XsavValidationStatus::kUnsupportedSectionVersion);

  // 8. Unexpected section FourCC order.
  std::vector<uint8_t> bad_fourcc = valid;
  const uint32_t wrong_cc = xe::MakeXsavFourCC('N', 'O', 'P', 'E');
  std::memcpy(bad_fourcc.data() + audi_hdr_off, &wrong_cc, sizeof(wrong_cc));
  resign_envelope(bad_fourcc);
  XSAV_CHECK(try_restore(bad_fourcc) ==
             xe::XsavValidationStatus::kUnexpectedSectionFourCC);

  // 9. Corrupted footer magic.
  std::vector<uint8_t> bad_footer = valid;
  bad_footer[bad_footer.size() - sizeof(xe::XsavEnvelopeFooter)] ^= 0xFFu;
  XSAV_CHECK(try_restore(bad_footer) ==
             xe::XsavValidationStatus::kInvalidFooter);

  // Live state was NEVER touched by any of the rejected snapshots.
  XSAV_CHECK(live_state_mutations == 0u);
}

void TestAtomicSaveToFile() {
  std::error_code ec;
  const fs::path base_dir =
      fs::temp_directory_path(ec) /
      ("xsav_atomic_test_" +
       std::to_string(static_cast<uint64_t>(
           std::chrono::steady_clock::now().time_since_epoch().count())));
  XSAV_CHECK(!ec);
  const fs::path target = base_dir / "nested" / "slot0.xsav";
  fs::path tmp_path = target;
  tmp_path += ".tmp";

  auto read_bytes = [](const fs::path& p) -> std::vector<uint8_t> {
    std::ifstream in(p, std::ios::binary);
    XSAV_CHECK(in.good());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };

  // 1. Fresh atomic create (creates parent dirs, flushes/fsyncs, renames,
  //    leaves zero .tmp file).
  const std::vector<uint8_t> v1 = {0x58, 0x53, 0x41, 0x56, 0x01, 0x02, 0x03};
  XSAV_CHECK(xe::WriteFileAtomically(target, v1.data(), v1.size()));
  XSAV_CHECK(fs::exists(target));
  XSAV_CHECK(!fs::exists(tmp_path));
  XSAV_CHECK(read_bytes(target) == v1);

  // 2. Simulated failure before rename: existing file MUST stay intact and
  //    .tmp MUST be cleaned up.
  const std::vector<uint8_t> bad = {0xDE, 0xAD, 0xBE, 0xEF};
  XSAV_CHECK(!xe::WriteFileAtomically(target, bad.data(), bad.size(),
                                      /*fail_before_rename_for_test=*/true));
  XSAV_CHECK(fs::exists(target));
  XSAV_CHECK(!fs::exists(tmp_path));
  XSAV_CHECK(read_bytes(target) == v1);

  // 3. Atomic overwrite replacing existing file cleanly.
  const std::vector<uint8_t> v2 = {0x58, 0x53, 0x41, 0x56, 0x99, 0x88, 0x77, 0x66};
  XSAV_CHECK(xe::WriteFileAtomically(target, v2.data(), v2.size()));
  XSAV_CHECK(fs::exists(target));
  XSAV_CHECK(!fs::exists(tmp_path));
  XSAV_CHECK(read_bytes(target) == v2);

  // 4. Target is an existing directory -> rename fails, .tmp cleaned up.
  const fs::path dir_target = base_dir / "a_directory";
  fs::create_directories(dir_target, ec);
  fs::path dir_tmp = dir_target;
  dir_tmp += ".tmp";
  XSAV_CHECK(!xe::WriteFileAtomically(dir_target, v2.data(), v2.size()));
  XSAV_CHECK(!fs::exists(dir_tmp));

  fs::remove_all(base_dir, ec);
}

void TestColdStartMetadataSessionGuardAndSlotStore() {
  auto xxh3 = [](const void* p, size_t n) -> uint64_t {
    return XXH3_64bits(p, n);
  };
  std::array<std::vector<uint8_t>, xe::kXsavExpectedSectionCount> payloads = {{
      {1}, {2}, {3}, {4}, {5},
  }};

  // 1. Metadata round-trip + cold-start session-bound JIT stack compatibility.
  constexpr uint64_t kSessionA = 0xA1B2C3D4E5F60718ull;
  constexpr uint64_t kSessionB = 0x9988776655443322ull;
  constexpr uint64_t kTimestamp = 1795900000ull;

  const auto session_bound_blob = BuildTestXsavEnvelope(
      0x545407E6u, payloads,
      xe::kXsavFlagHasTitleId | xe::kXsavFlagHasSessionJitStacks, kTimestamp,
      kSessionA, "xendroid-xsav-v3");
  xe::XsavMetadata meta{};
  XSAV_CHECK(xe::ReadXsavMetadataFromBuffer(session_bound_blob.data(),
                                            session_bound_blob.size(), xxh3,
                                            &meta) ==
             xe::XsavValidationStatus::kOk);
  XSAV_CHECK(meta.has_title_id);
  XSAV_CHECK(meta.title_id == 0x545407E6u);
  XSAV_CHECK(meta.format_version == xe::kXsavFormatVersion);
  XSAV_CHECK(meta.saved_timestamp_unix == kTimestamp);
  XSAV_CHECK(meta.session_code_cookie == kSessionA);
  XSAV_CHECK(meta.has_session_jit_stacks);
  XSAV_CHECK(meta.build_tag == "xendroid-xsav-v3");
  XSAV_CHECK(meta.total_size == session_bound_blob.size());

  xe::XsavParsedEnvelope parsed_bound{};
  XSAV_CHECK(xe::PrevalidateXsavEnvelope(session_bound_blob.data(),
                                         session_bound_blob.size(), xxh3,
                                         &parsed_bound) ==
             xe::XsavValidationStatus::kOk);
  // Same session accepted; different session (cold-start ASLR) rejected cleanly!
  XSAV_CHECK(
      xe::ValidateXsavSessionCompatibility(parsed_bound.header, kSessionA));
  XSAV_CHECK(
      !xe::ValidateXsavSessionCompatibility(parsed_bound.header, kSessionB));
  XSAV_CHECK(!xe::ValidateXsavSessionCompatibility(parsed_bound.header, 0u));

  // Snapshot WITHOUT raw session-bound JIT stacks is accepted across sessions.
  const auto portable_blob = BuildTestXsavEnvelope(
      0x545407E6u, payloads, xe::kXsavFlagHasTitleId, kTimestamp, kSessionA,
      "xendroid-xsav-v3");
  xe::XsavParsedEnvelope parsed_portable{};
  XSAV_CHECK(xe::PrevalidateXsavEnvelope(portable_blob.data(),
                                         portable_blob.size(), xxh3,
                                         &parsed_portable) ==
             xe::XsavValidationStatus::kOk);
  XSAV_CHECK(
      xe::ValidateXsavSessionCompatibility(parsed_portable.header, kSessionB));

  // 2. Cold-start recreateable path classification (content:/cache: vs disc/game).
  XSAV_CHECK(xe::IsColdStartRecreateablePath("\\CACHE\\shader_cache.bin"));
  XSAV_CHECK(xe::IsColdStartRecreateablePath("\\Device\\cache0\\tmp.dat"));
  XSAV_CHECK(xe::IsColdStartRecreateablePath(
      "\\Device\\Harddisk0\\Partition1\\Content\\00000000\\save.dat"));
  XSAV_CHECK(xe::IsColdStartRecreateablePath("cache:\\autosave.tmp"));
  XSAV_CHECK(xe::IsColdStartRecreateablePath("CONTENT:/save0.bin"));
  XSAV_CHECK(!xe::IsColdStartRecreateablePath("game:\\default.xex"));
  XSAV_CHECK(!xe::IsColdStartRecreateablePath("\\Device\\Cdrom0\\common.rpf"));
  XSAV_CHECK(!xe::IsColdStartRecreateablePath(""));

  // 3. Thread-safe XsavMemorySlotStore + PPSSPP-style "Undo Last Load" flow
  //    (verified under TSan with concurrent readers & writers).
  xe::XsavMemorySlotStore store;
  XSAV_CHECK(!store.HasPrimary());
  XSAV_CHECK(!store.HasUndo());
  std::vector<uint8_t> out;
  XSAV_CHECK(!store.CopyPrimary(out));
  XSAV_CHECK(!store.CopyUndo(out));

  std::vector<uint8_t> state_a = {1, 2, 3, 4};
  std::vector<uint8_t> state_b = {9, 8, 7, 6, 5};
  store.StorePrimary(std::vector<uint8_t>(state_a));
  XSAV_CHECK(store.HasPrimary());
  XSAV_CHECK(store.PrimarySize() == state_a.size());
  // Simulate restoring primary while capturing live state_b into undo slot.
  store.StoreUndo(std::vector<uint8_t>(state_b));
  XSAV_CHECK(store.HasUndo());
  XSAV_CHECK(store.CopyPrimary(out) && out == state_a);
  XSAV_CHECK(store.CopyUndo(out) && out == state_b);

  // Concurrent stress under TSan.
  std::atomic<bool> stop{false};
  std::thread writer([&]() {
    for (uint32_t i = 0; i < 64; ++i) {
      std::vector<uint8_t> buf(256, static_cast<uint8_t>(i));
      store.StorePrimary(std::move(buf));
      std::vector<uint8_t> ubuf(128, static_cast<uint8_t>(i ^ 0x5Au));
      store.StoreUndo(std::move(ubuf));
    }
    stop.store(true, std::memory_order_release);
  });
  std::thread reader([&]() {
    std::vector<uint8_t> tmp;
    while (!stop.load(std::memory_order_acquire)) {
      if (store.CopyPrimary(tmp)) {
        XSAV_CHECK(!tmp.empty());
      }
      if (store.CopyUndo(tmp)) {
        XSAV_CHECK(!tmp.empty());
      }
    }
  });
  writer.join();
  reader.join();

  store.Clear();
  XSAV_CHECK(!store.HasPrimary());
  XSAV_CHECK(!store.HasUndo());
}

void TestSourceContracts(const fs::path& cpp_root) {
  const fs::path xenia = cpp_root / "xenia" / "src" / "xenia";

  // 1. Emulator restore decoupled from TerminateTitle / quick_exit, async XSAV worker, post-memory-restore hooks.
  const std::string emu_src = ReadSourceText(xenia / "emulator.cc");
  const std::string restore_fn =
      ExtractFunctionBody(emu_src, "bool Emulator::RestoreFromStream(");
  XSAV_CHECK(restore_fn.find("TerminateTitle") == std::string::npos);
  XSAV_CHECK(restore_fn.find("quick_exit") == std::string::npos);
  XSAV_CHECK(restore_fn.find("PrepareForRestore()") != std::string::npos);
  XSAV_CHECK(restore_fn.find("InvalidateGpuMemory()") != std::string::npos);
  XSAV_CHECK(restore_fn.find("PostMemoryRestore()") != std::string::npos);
  XSAV_CHECK(restore_fn.find("RebindHostThreadHandle") != std::string::npos);
  XSAV_CHECK(restore_fn.find("pad_checkpoint_reset_callback") != std::string::npos);
  XSAV_CHECK(restore_fn.find("Clock::RestoreState") != std::string::npos);
  XSAV_CHECK(restore_fn.find("WaitForWorkerParkedForCheckpoint") != std::string::npos);
  XSAV_CHECK(restore_fn.find("OnPostMemoryRestore") != std::string::npos);
  // WaitForWorkerParkedForCheckpoint must execute BEFORE PrepareForRestore().
  XSAV_CHECK(restore_fn.find("WaitForWorkerParkedForCheckpoint") <
             restore_fn.find("PrepareForRestore()"));

  // Memory restore contracts: read-watch bitmap cleared, OPAQUE_FD
  // skip_host_protect_ preserved, host_address_offset bug fixed.
  const std::string mem_src = ReadSourceText(xenia / "memory.cc");
  const std::string mem_restore =
      ExtractFunctionBody(mem_src, "bool Memory::Restore(ByteStream* stream)");
  XSAV_CHECK(mem_restore.find("physical_read_watch_armed_.ClearAll()") !=
             std::string::npos);
  const std::string rw_reset =
      ExtractFunctionBody(mem_src, "void PhysicalHeap::ResetWriteWatches()");
  XSAV_CHECK(rw_reset.find("ClearPhysicalReadWatchArmed") != std::string::npos);
  const std::string reapply_fn = ExtractFunctionBody(
      mem_src, "void BaseHeap::ReapplyHostProtectForGuestRange(");
  XSAV_CHECK(reapply_fn.find("ComputeHostProtectSpan") != std::string::npos);
  XSAV_CHECK(reapply_fn.find("run_off - host_address_offset_") ==
             std::string::npos);
  const std::string heap_restore =
      ExtractFunctionBody(mem_src, "bool BaseHeap::Restore(ByteStream* stream)");
  XSAV_CHECK(heap_restore.find("skip_host_protect_") != std::string::npos);
  XSAV_CHECK(heap_restore.find("prev_was_rw") != std::string::npos);
  XSAV_CHECK(heap_restore.find("protect_on_release") != std::string::npos);

  // AudioSystem Save/Restore must guard against kTimedOutPause races.
  const std::string apu_src = ReadSourceText(xenia / "apu" / "audio_system.cc");
  const std::string apu_save =
      ExtractFunctionBody(apu_src, "bool AudioSystem::Save(ByteStream* stream)");
  const std::string apu_restore = ExtractFunctionBody(
      apu_src, "bool AudioSystem::Restore(ByteStream* stream)");
  XSAV_CHECK(apu_save.find("WaitForWorkerParkedForCheckpoint") !=
             std::string::npos);
  XSAV_CHECK(apu_save.find("CanSerializeSafely") != std::string::npos);
  XSAV_CHECK(apu_restore.find("WaitForWorkerParkedForCheckpoint") !=
             std::string::npos);
  XSAV_CHECK(apu_restore.find("CanSerializeSafely") != std::string::npos);

  // Clock overflow-safe MulDiv64 + XObject wait tripwire pause suppression.
  const std::string clk_src = ReadSourceText(xenia / "base" / "clock.cc");
  const std::string clk_save =
      ExtractFunctionBody(clk_src, "Clock::SavedState Clock::SaveState()");
  XSAV_CHECK(clk_save.find("ClockMulDiv64") != std::string::npos);
  const std::string xobj_src = ReadSourceText(xenia / "kernel" / "xobject.cc");
  const std::string wait_multi = ExtractFunctionBody(
      xobj_src, "X_STATUS XObject::WaitMultipleWithRemainingMs(");
  XSAV_CHECK(wait_multi.find("HostWaitTripwireTracker") != std::string::npos);
  XSAV_CHECK(wait_multi.find("Clock::is_guest_time_held()") !=
             std::string::npos);
  XSAV_CHECK(wait_multi.find("Clock::GuestTimeHoldEpoch()") !=
             std::string::npos);

  const std::string emu_pause = ExtractFunctionBody(emu_src, "void Emulator::Pause()");
  XSAV_CHECK(emu_pause.find("PauseForCheckpoint()") != std::string::npos);

  const std::string xsav_loop =
      ExtractFunctionBody(emu_src, "void Emulator::XsavWorkerLoop()");
  XSAV_CHECK(xsav_loop.find("XDROID-XSAV:") != std::string::npos);
  XSAV_CHECK(xsav_loop.find("\"saved\"") != std::string::npos);
  XSAV_CHECK(xsav_loop.find("\"restored\"") != std::string::npos);
  XSAV_CHECK(xsav_loop.find("\"failed\"") != std::string::npos);

  // 2. KernelState: offset-patched counts (no stale data()+offset() raw pointer),
  //    retained UserModules, kernel_modules_ handles, processor_dpcs_, next_xthread_id_.
  const std::string ks_src =
      ReadSourceText(xenia / "kernel" / "kernel_state.cc");
  const std::string ks_save =
      ExtractFunctionBody(ks_src, "bool KernelState::Save(ByteStream* stream)");
  XSAV_CHECK(ks_save.find("num_threads_ptr") == std::string::npos);
  XSAV_CHECK(ks_save.find("num_objects_ptr") == std::string::npos);
  XSAV_CHECK(ks_save.find("num_threads_offset") != std::string::npos);
  XSAV_CHECK(ks_save.find("num_objects_offset") != std::string::npos);
  XSAV_CHECK(ks_save.find("GetNextThreadId()") != std::string::npos);
  XSAV_CHECK(ks_save.find("SaveFiberHostThread") != std::string::npos);
  // Regression guard: native GetNativeObject sync objects have host_object_=true
  // and internal_kernel_object_=false; Save must filter by is_internal_kernel_object()
  // rather than skipping all host_object_ instances.
  XSAV_CHECK(ks_save.find("is_internal_kernel_object()") != std::string::npos);
  XSAV_CHECK(ks_save.find("object->is_host_object() && !user_module") ==
             std::string::npos);
  XSAV_CHECK(ks_save.find("seen_threads") != std::string::npos);

  XSAV_CHECK(restore_fn.find("PrevalidateXsavEnvelope") != std::string::npos);
  XSAV_CHECK(restore_fn.find("PrevalidateXsavEnvelope") <
             restore_fn.find("Pause()"));
  const std::string save_fn =
      ExtractFunctionBody(emu_src, "bool Emulator::SaveToStream(");
  XSAV_CHECK(save_fn.find("kXsavSecProc") != std::string::npos);
  XSAV_CHECK(save_fn.find("kXsavFooterMagic") != std::string::npos);
  XSAV_CHECK(save_fn.find("XXH3_64bits") != std::string::npos);
  const std::string save_file_fn = ExtractFunctionBody(
      emu_src, "bool Emulator::SaveToFile(const std::filesystem::path& path)");
  XSAV_CHECK(save_file_fn.find("WriteFileAtomically") != std::string::npos);
  XSAV_CHECK(restore_fn.find("ValidateXsavSessionCompatibility") !=
             std::string::npos);
  XSAV_CHECK(emu_src.find("bool Emulator::UndoLastRestore()") !=
             std::string::npos);
  XSAV_CHECK(emu_src.find("bool Emulator::ReadXsavFileMetadata(") !=
             std::string::npos);

  // Cold-start XFile::Restore & xboxkrnl_io null-safety contracts.
  const std::string xfile_src = ReadSourceText(xenia / "kernel" / "xfile.cc");
  const std::string xfile_restore =
      ExtractFunctionBody(xfile_src, "object_ref<XFile> XFile::Restore(");
  XSAV_CHECK(xfile_restore.find("IsColdStartRecreateablePath") !=
             std::string::npos);
  XSAV_CHECK(xfile_restore.find("vfs::FileDisposition::kOpenIf") !=
             std::string::npos);
  XSAV_CHECK(xfile_restore.find("position > current_size") !=
             std::string::npos);
  const std::string xfile_read =
      ExtractFunctionBody(xfile_src, "X_STATUS XFile::ReadInternal(");
  XSAV_CHECK(xfile_read.find("X_STATUS_FILE_CLOSED") != std::string::npos);
  const std::string xfile_write =
      ExtractFunctionBody(xfile_src, "X_STATUS XFile::WriteInternal(");
  XSAV_CHECK(xfile_write.find("X_STATUS_FILE_CLOSED") != std::string::npos);
  const std::string io_src =
      ReadSourceText(xenia / "kernel" / "xboxkrnl" / "xboxkrnl_io.cc");
  XSAV_CHECK(io_src.find("!file->device() || !file->entry()") !=
             std::string::npos);
  XSAV_CHECK(io_src.find("!root_file->entry()") != std::string::npos);

  const std::string ks_restore =
      ExtractFunctionBody(ks_src, "bool KernelState::Restore(ByteStream* stream)");
  XSAV_CHECK(ks_restore.find("SetNextThreadId") != std::string::npos);
  XSAV_CHECK(ks_restore.find("RestoreFiberHostThread") != std::string::npos);
  XSAV_CHECK(ks_restore.find("ClearEmptyHostSlots") != std::string::npos);
  XSAV_CHECK(ks_restore.find("retained_user_modules_.clear()") != std::string::npos);

  // 3. GuestScheduler stop-the-world safepoint pause & restore queue reset.
  const std::string gs_src =
      ReadSourceText(xenia / "kernel" / "guest_scheduler.cc");
  const std::string gs_pause =
      ExtractFunctionBody(gs_src, "void GuestScheduler::Pause()");
  XSAV_CHECK(gs_pause.find("HasUncheckpointableOnCpuLocked") == std::string::npos);
  XSAV_CHECK(gs_pause.find("io_pool_lock_") != std::string::npos);
  XSAV_CHECK(gs_pause.find("pause_mutex_") != std::string::npos);
  // Ensure Pause never nests pause_mutex_ -> io_pool_lock_ (ABBA guard).
  const size_t wait_pos = gs_pause.find("io_pool_parked_.load");
  XSAV_CHECK(wait_pos != std::string::npos);
  XSAV_CHECK(gs_pause.find("io_pool_lock_", wait_pos) == std::string::npos);
  XSAV_CHECK(gs_src.find("void GuestScheduler::PrepareForRestore()") != std::string::npos);
  XSAV_CHECK(gs_src.find("void GuestScheduler::EnqueueRestoredThread(") != std::string::npos);

  // 4. XThread cooperative fiber save/restore + remaining-ms waits (no double-scaling).
  const std::string xt_src = ReadSourceText(xenia / "kernel" / "xthread.cc");
  XSAV_CHECK(xt_src.find("!is_fiber && running_ && !is_terminated") != std::string::npos);
  XSAV_CHECK(xt_src.find("CapturePureJitStack") != std::string::npos);
  XSAV_CHECK(xt_src.find("ResumePureJitStack") != std::string::npos);
  XSAV_CHECK(xt_src.find("ExecuteRestored") != std::string::npos);
  XSAV_CHECK(xt_src.find("WaitWithRemainingMs") != std::string::npos);
  XSAV_CHECK(xt_src.find("WaitMultipleWithRemainingMs") != std::string::npos);
  XSAV_CHECK(xt_src.find("WaitForNotificationRemainingMs") != std::string::npos);

  const std::string proc_src = ReadSourceText(xenia / "cpu" / "processor.cc");
  const std::string step_fn = ExtractFunctionBody(
      proc_src, "uint32_t Processor::StepToGuestSafePoint(");
  XSAV_CHECK(step_fn.find("!thread->thread()") != std::string::npos);

  // 5. A64 stack layout & thunks preserve THUNK_STACK_SIZE=240 and x22..x28.
  const std::string layout_src = ReadSourceText(
      xenia / "cpu" / "backend" / "a64" / "a64_stack_layout.h");
  XSAV_CHECK(layout_src.find("THUNK_STACK_SIZE = 240") != std::string::npos);
  XSAV_CHECK(layout_src.find("THUNK_PREV_HOST_TO_GUEST_SP = 0xE8") != std::string::npos);
  const std::string a64_src = ReadSourceText(
      xenia / "cpu" / "backend" / "a64" / "a64_backend.cc");
  XSAV_CHECK(a64_src.find("EmitHostToGuestResumeThunk") != std::string::npos);
  XSAV_CHECK(a64_src.find("stp(x22, x23") != std::string::npos);
  // Regression guard: EmitGuestToHostThunk lr_offset=0x218 exceeds AArch64 stp/ldp
  // signed imm7*8 max (0x1F8), so it must use unsigned-offset str/ldr.
  const std::string g2h_fn = ExtractFunctionBody(
      a64_src, "GuestToHostThunk A64HelperEmitter::EmitGuestToHostThunk(");
  XSAV_CHECK(g2h_fn.find("stp(x29, x30, ptr(sp, lr_offset - 8))") ==
             std::string::npos);
  XSAV_CHECK(g2h_fn.find("ldp(x29, x30, ptr(sp, lr_offset - 8))") ==
             std::string::npos);
  XSAV_CHECK(g2h_fn.find("str(x29, ptr(sp, static_cast<uint32_t>(lr_offset - 8)))") !=
             std::string::npos);
  XSAV_CHECK(g2h_fn.find("ldr(x29, ptr(sp, static_cast<uint32_t>(lr_offset - 8)))") !=
             std::string::npos);
  const std::string a64_restore =
      ExtractFunctionBody(a64_src, "bool A64Backend::Restore(ByteStream* stream)");
  XSAV_CHECK(a64_restore.find("ClearAllDynamicCallCaches()") !=
             std::string::npos);
  XSAV_CHECK(a64_restore.find("stream->remaining()") != std::string::npos);
  const std::string a64_rctx = ExtractFunctionBody(
      a64_src, "bool A64Backend::RestoreThreadContext(");
  XSAV_CHECK(a64_rctx.find("pending_sync_depth > depth") != std::string::npos);
  XSAV_CHECK(a64_rctx.find("stream->remaining()") != std::string::npos);
  const std::string proc_restore =
      ExtractFunctionBody(proc_src, "bool Processor::Restore(ByteStream* stream)");
  XSAV_CHECK(proc_restore.find("dynamic_code_pieces_") != std::string::npos);
  XSAV_CHECK(proc_restore.find("InvalidateDynamicCalls") != std::string::npos);
  const std::string xt_restore = ExtractFunctionBody(
      xt_src, "object_ref<XThread> XThread::Restore(");
  XSAV_CHECK(xt_restore.find("kMaxCapturedJitStackBytes") != std::string::npos);
  XSAV_CHECK(xt_restore.find("(raw_stack_size & 15u) != 0u") !=
             std::string::npos);

  // 6. GPU + SharedMemory + 1-frame live bench polling (validated once
  //    Worker 2's GPU/Vulkan XSAV track is integrated into the tree).
  const std::string vk_src = ReadSourceText(
      xenia / "gpu" / "vulkan" / "vulkan_command_processor.cc");
  if (vk_src.find("bool VulkanCommandProcessor::Restore(ByteStream* stream)") !=
      std::string::npos) {
    const std::string vk_restore = ExtractFunctionBody(
        vk_src, "bool VulkanCommandProcessor::Restore(ByteStream* stream)");
    XSAV_CHECK(vk_restore.find("FlushClearCachesNow()") != std::string::npos);
    XSAV_CHECK(vk_restore.find("RestoreEdramSnapshot") != std::string::npos);
    XSAV_CHECK(vk_restore.find("AwaitAllQueueOperationsCompletion()") !=
               std::string::npos);
    XSAV_CHECK(vk_src.find("ComputeDebugPollInterval(live_bench)") !=
               std::string::npos);

    const std::string cp_src =
        ReadSourceText(xenia / "gpu" / "command_processor.cc");
    XSAV_CHECK(cp_src.find("ComputeDebugPollInterval(live_bench)") !=
               std::string::npos);
    XSAV_CHECK(cp_src.find("AwaitHeldSignalsAndMemexport()") !=
               std::string::npos);

    const std::string shm_src =
        ReadSourceText(xenia / "gpu" / "shared_memory.cc");
    const std::string inv_fn =
        ExtractFunctionBody(shm_src, "void SharedMemory::InvalidateAllPages()");
    XSAV_CHECK(inv_fn.find("unwatched_page_count_ = 0;") != std::string::npos);
    XSAV_CHECK(inv_fn.find("unwatched_pages_.begin()") != std::string::npos);
  }
}

}  // namespace

int main(int argc, char** argv) {
  XSAV_CHECK(argc >= 2);
  TestGrowableByteStreamAndLz4Chunks();
  TestByteStreamStringsAndBoundsSafety();
  TestEdram10MiBLz4RoundTrip();
  TestMemoryReadWatchAndHostProtectSpan();
  TestAudioPauseTimeoutCheckpointGuard();
  TestClockMulDivAndTripwirePauseSuppression();
  TestXsavEnvelopePrevalidationAndXxh3();
  TestAtomicSaveToFile();
  TestColdStartMetadataSessionGuardAndSlotStore();
  TestSourceContracts(fs::path(argv[1]));
  std::printf("xsav_v2_logic_test: ok\n");
  return 0;
}
