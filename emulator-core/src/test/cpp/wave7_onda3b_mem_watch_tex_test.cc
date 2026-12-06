#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "xenia/gpu/page_watch_refcount.h"
#include "xenia/gpu/pm4_ib_cache.h"

#define XENIA_GPU_SHARED_MEMORY_PURE_LOGIC_ONLY
#include "xenia/gpu/shared_memory.h"

namespace {

#define W7_O3B_CHECK(cond)                                                  \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "WAVE7_ONDA3B check failed (%s:%d): %s\n",       \
                   __FILE__, __LINE__, #cond);                              \
      std::abort();                                                         \
    }                                                                       \
  } while (false)

namespace fs = std::filesystem;
namespace ib = xe::gpu::pm4_ib;
using xe::gpu::PageWatchOwner;
using xe::gpu::SharedPageWatchRefcount;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_O3B_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

fs::path ResolveCppRoot(int argc, char** argv) {
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    fs::path p(argv[1]);
    if (fs::exists(p / "xenia" / "src" / "xenia" / "gpu")) {
      return p;
    }
    if (fs::exists(p / "emulator-core" / "src" / "main" / "cpp" / "xenia")) {
      return p / "emulator-core" / "src" / "main" / "cpp";
    }
  }
  return fs::path();
}

void TestSharedPageWatchRefcountIsolationAndSaturation() {
  SharedPageWatchRefcount refs;

  // 1. Cross-cache isolation: Shader arms [10, 11], PM4 IB arms [10].
  //    ReleaseAll(kPm4Ib) MUST preserve kShader refs and combined_armed_!
  refs.AcquireRange(PageWatchOwner::kShader, 10u, 2u);
  refs.AcquireRange(PageWatchOwner::kPm4Ib, 10u, 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 10u) == 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 11u) == 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 10u) == 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 11u) == 0u);
  W7_O3B_CHECK(refs.IsPageArmedForOwner(PageWatchOwner::kShader, 10u));
  W7_O3B_CHECK(refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, 10u));
  W7_O3B_CHECK(refs.IsPageArmedAny(10u));

  refs.ReleaseAll(PageWatchOwner::kPm4Ib);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 10u) == 0u);
  W7_O3B_CHECK(!refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, 10u));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 10u) == 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 11u) == 1u);
  W7_O3B_CHECK(refs.IsPageArmedForOwner(PageWatchOwner::kShader, 10u));
  W7_O3B_CHECK(refs.IsPageArmedAny(10u));
  W7_O3B_CHECK(refs.IsPageArmedAny(11u));

  // 2. Multi-entry same-page aliasing + underflow saturation.
  refs.AcquireRange(PageWatchOwner::kPm4Ib, 20u, 1u);
  refs.AcquireRange(PageWatchOwner::kPm4Ib, 20u, 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 20u) == 2u);
  refs.ReleaseRange(PageWatchOwner::kPm4Ib, 20u, 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 20u) == 1u);
  W7_O3B_CHECK(refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, 20u));
  W7_O3B_CHECK(refs.IsPageArmedAny(20u));
  refs.ReleaseRange(PageWatchOwner::kPm4Ib, 20u, 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 20u) == 0u);
  W7_O3B_CHECK(!refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, 20u));
  W7_O3B_CHECK(!refs.IsPageArmedAny(20u));
  // Extra release must not underflow.
  refs.ReleaseRange(PageWatchOwner::kPm4Ib, 20u, 1u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 20u) == 0u);

  // 3. 16-bit saturation at 0xFFFF (must never wrap to 0).
  for (uint32_t i = 0; i < 0x10004u; ++i) {
    refs.AcquireRange(PageWatchOwner::kShader, 42u, 1u);
  }
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 42u) == 0xFFFFu);
  W7_O3B_CHECK(refs.IsPageArmedForOwner(PageWatchOwner::kShader, 42u));
  W7_O3B_CHECK(refs.IsPageArmedAny(42u));
  refs.ReleaseAll(PageWatchOwner::kShader);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 42u) == 0u);
  W7_O3B_CHECK(!refs.IsPageArmedAny(42u));
  W7_O3B_CHECK(!refs.IsPageArmedAny(10u));
  W7_O3B_CHECK(!refs.IsPageArmedAny(11u));

  // 4. AnyOtherArmedInWindow checks combined_armed_ across owners.
  refs.AcquireRange(PageWatchOwner::kShader, 65u, 1u);
  W7_O3B_CHECK(refs.AnyOtherArmedInWindow(0u, 15u, 64u, 64u));
  W7_O3B_CHECK(!refs.AnyOtherArmedInWindow(0u, 15u, 65u, 65u));
  refs.ReleaseAll(PageWatchOwner::kShader);
  W7_O3B_CHECK(!refs.AnyOtherArmedInWindow(0u, 15u, 64u, 64u));
}

void TestPm4IbCacheSharedPageWatchRefcount() {
  SharedPageWatchRefcount refs;
  ib::Pm4IndirectBufferCache cache(&refs);
  auto compiled = std::make_shared<ib::CompiledIndirectBuffer>();

  // Same 4 KiB page (page 0x100 = 0x00100000): two distinct IBs share it.
  constexpr uint32_t kPage = 0x100u;
  constexpr uint32_t kAddr1 = kPage << 12;
  constexpr uint32_t kAddr2 = (kPage << 12) + 0x100u;

  ib::IbWatchSnapshot s1{}, s2{};
  W7_O3B_CHECK(cache.BeginArmAndSnapshot(kAddr1, 4u, s1));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 1u);
  W7_O3B_CHECK(cache.CommitIfUnchanged(kAddr1, 4u, s1, compiled));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 1u);

  W7_O3B_CHECK(cache.BeginArmAndSnapshot(kAddr2, 4u, s2));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 2u);
  W7_O3B_CHECK(cache.CommitIfUnchanged(kAddr2, 4u, s2, compiled));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 2u);

  // Overwriting existing key must NOT leak refcount.
  ib::IbWatchSnapshot s_overwrite{};
  W7_O3B_CHECK(cache.BeginArmAndSnapshot(kAddr1, 4u, s_overwrite));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 3u);
  W7_O3B_CHECK(cache.CommitIfUnchanged(kAddr1, 4u, s_overwrite, compiled));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 2u);

  // Fill cache with kIbCacheMaxEntries - 2 more entries on distinct pages, then
  // evict IB2 (oldest in FIFO after IB1 was reinserted) and then IB1.
  for (uint32_t i = 0; i < ib::kIbCacheMaxEntries - 2u; ++i) {
    const uint32_t addr = 0x01000000u + (i << 12);
    ib::IbWatchSnapshot s{};
    W7_O3B_CHECK(cache.BeginArmAndSnapshot(addr, 4u, s));
    W7_O3B_CHECK(cache.CommitIfUnchanged(addr, 4u, s, compiled));
  }
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 2u);

  // One more entry evicts oldest entry on kPage -> refcount drops 2 -> 1!
  {
    const uint32_t addr = 0x02000000u;
    ib::IbWatchSnapshot s{};
    W7_O3B_CHECK(cache.BeginArmAndSnapshot(addr, 4u, s));
    W7_O3B_CHECK(cache.CommitIfUnchanged(addr, 4u, s, compiled));
  }
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 1u);
  W7_O3B_CHECK(refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, kPage));

  // Evict remaining entry on kPage -> refcount drops 1 -> 0!
  {
    const uint32_t addr = 0x02001000u;
    ib::IbWatchSnapshot s{};
    W7_O3B_CHECK(cache.BeginArmAndSnapshot(addr, 4u, s));
    W7_O3B_CHECK(cache.CommitIfUnchanged(addr, 4u, s, compiled));
  }
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kPage) == 0u);
  W7_O3B_CHECK(!refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, kPage));

  // Failed CommitIfUnchanged (TOCTOU epoch bump) MUST release refcount (0 leak).
  constexpr uint32_t kToctouPage = 0x300u;
  constexpr uint32_t kToctouAddr = kToctouPage << 12;
  ib::IbWatchSnapshot s_toctou{};
  W7_O3B_CHECK(cache.BeginArmAndSnapshot(kToctouAddr, 4u, s_toctou));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kToctouPage) == 1u);
  cache.OnMemoryInvalidated(kToctouAddr, 4096u);
  W7_O3B_CHECK(!cache.CommitIfUnchanged(kToctouAddr, 4u, s_toctou, compiled));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kToctouPage) == 0u);
  W7_O3B_CHECK(!refs.IsPageArmedForOwner(PageWatchOwner::kPm4Ib, kToctouPage));

  // Explicit AbortArm releases refcount cleanly.
  constexpr uint32_t kAbortPage = 0x305u;
  constexpr uint32_t kAbortAddr = kAbortPage << 12;
  ib::IbWatchSnapshot s_abort{};
  W7_O3B_CHECK(cache.BeginArmAndSnapshot(kAbortAddr, 4u, s_abort));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kAbortPage) == 1u);
  cache.AbortArm(s_abort);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kAbortPage) == 0u);

  // Lookup invalidation releases entry's refcount.
  constexpr uint32_t kInvPage = 0x310u;
  constexpr uint32_t kInvAddr = kInvPage << 12;
  ib::IbWatchSnapshot s_inv{};
  W7_O3B_CHECK(cache.BeginArmAndSnapshot(kInvAddr, 4u, s_inv));
  W7_O3B_CHECK(cache.CommitIfUnchanged(kInvAddr, 4u, s_inv, compiled));
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kInvPage) == 1u);
  cache.OnMemoryInvalidated(kInvAddr, 4096u);
  W7_O3B_CHECK(cache.Lookup(kInvAddr, 4u) == nullptr);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, kInvPage) == 0u);

  // Cross-owner unwatch clamp & InvalidateAll isolation:
  // Shader owns page 0x501, PM4 IB owns page 0x500 (same 4 MiB window).
  refs.AcquireRange(PageWatchOwner::kShader, 0x501u, 1u);
  ib::IbWatchSnapshot s_peer{};
  W7_O3B_CHECK(cache.BeginArmAndSnapshot(0x500u << 12, 4u, s_peer));
  W7_O3B_CHECK(cache.CommitIfUnchanged(0x500u << 12, 4u, s_peer, compiled));
  cache.InvalidateAll();
  // PM4 IB released all its refs, Shader's page 0x501 MUST remain armed!
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kPm4Ib, 0x500u) == 0u);
  W7_O3B_CHECK(refs.RefCount(PageWatchOwner::kShader, 0x501u) == 1u);
  W7_O3B_CHECK(refs.IsPageArmedAny(0x501u));
  // Fault on page 0x500 via PM4 IB callback MUST still clamp to protect Shader's 0x501!
  auto clamped =
      cache.OnMemoryInvalidatedForUnwatch(0x500u << 12, 4096u, false);
  W7_O3B_CHECK(clamped.first == (0x500u << 12) && clamped.second == 4096u);
  refs.ReleaseAll(PageWatchOwner::kShader);
  auto unclamped =
      cache.OnMemoryInvalidatedForUnwatch(0x500u << 12, 4096u, false);
  W7_O3B_CHECK(unclamped.first == 0u && unclamped.second == UINT32_MAX);
}

void TestSubpageTrackerMultiThreadStress() {
  using xe::gpu::SubpageTracker;

  SubpageTracker tracker;
  // 1 MiB buffer, 16 KiB host pages -> 64 host pages, 4 subpages per host page.
  W7_O3B_CHECK(tracker.Initialize(/*buffer_size_log2=*/20u,
                                  /*host_page_size_log2=*/14u));
  W7_O3B_CHECK(tracker.active());

  constexpr uint32_t kStressPages = 4u;
  constexpr uint32_t kOpsPerThread = 60000u;

  // Subpage 3 on each stress host page is marked CPU-valid BEFORE spawning
  // threads and is NEVER invalidated. Any non-atomic RMW lost update on
  // subpages 0/1/2 would clobber subpage 3's valid bit!
  for (uint32_t hp = 0; hp < kStressPages; ++hp) {
    tracker.MarkRangeValid((hp << 14) + 0x3000u, 0x1000u,
                           /*written_by_gpu=*/false);
    tracker.MarkRangeValid((hp << 14) + 0x0000u, 0x1000u,
                           /*written_by_gpu=*/false);
    tracker.SetSubpageUploadHash((hp << 2) + 0u, 0xABCD0000ull + hp);
  }

  std::atomic<bool> start_flag{false};
  std::atomic<uint32_t> writers_done{0};

  // Thread 1: CPU MarkRangeValid + SetSubpageUploadHash on subpage 0.
  std::thread t1([&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (uint32_t i = 0; i < kOpsPerThread; ++i) {
      const uint32_t hp = i & (kStressPages - 1u);
      tracker.MarkRangeValid((hp << 14) + 0x0000u, 0x1000u,
                             /*written_by_gpu=*/false);
      tracker.SetSubpageUploadHash((hp << 2) + 0u,
                                   0x100000000ull + uint64_t(i));
    }
    writers_done.fetch_add(1u, std::memory_order_release);
  });

  // Thread 2: GPU MarkRangeValid + InvalidateSubpage on subpage 1.
  std::thread t2([&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (uint32_t i = 0; i < kOpsPerThread; ++i) {
      const uint32_t hp = i & (kStressPages - 1u);
      tracker.MarkRangeValid((hp << 14) + 0x1000u, 0x1000u,
                             /*written_by_gpu=*/true);
      tracker.InvalidateSubpage((hp << 2) + 1u, (i & 1u) != 0u);
    }
    writers_done.fetch_add(1u, std::memory_order_release);
  });

  // Thread 3: CPU MarkRangeValid + InvalidateSubpage on subpage 2.
  std::thread t3([&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (uint32_t i = 0; i < kOpsPerThread; ++i) {
      const uint32_t hp = i & (kStressPages - 1u);
      tracker.MarkRangeValid((hp << 14) + 0x2000u, 0x1000u,
                             /*written_by_gpu=*/false);
      tracker.InvalidateSubpage((hp << 2) + 2u, (i & 1u) != 0u);
    }
    writers_done.fetch_add(1u, std::memory_order_release);
  });

  // Thread 4: Tight lockless reader verifying 0 lost bits, 0 torn reads, and
  // race-free upload_hash reads.
  std::atomic<uint64_t> reader_ops{0};
  std::thread t4([&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    uint64_t ops = 0;
    while (ops < kOpsPerThread ||
           writers_done.load(std::memory_order_acquire) < 3u) {
      const uint32_t hp = uint32_t(ops) & (kStressPages - 1u);
      const uint32_t base = hp << 14;
      // Subpage 3 MUST NEVER lose its valid bit under concurrent RMW!
      W7_O3B_CHECK(tracker.IsRangeValid(base + 0x3000u, 0x1000u));
      W7_O3B_CHECK(!tracker.IsRangeGpuWritten(base + 0x3000u, 0x1000u));
      // Subpage 0 is CPU-only -> MUST NEVER report GPU-written!
      W7_O3B_CHECK(tracker.IsRangeValid(base + 0x0000u, 0x1000u));
      W7_O3B_CHECK(!tracker.IsRangeGpuWritten(base + 0x0000u, 0x1000u));
      // Single-word packed state invariant: gpu_written is ALWAYS a subset of
      // valid (torn read where gpu_written=1 && valid=0 is impossible).
      const uint32_t st = tracker.page_state(hp);
      const uint8_t v = uint8_t(st & 0xFFu);
      const uint8_t gw = uint8_t((st >> 8) & 0xFFu);
      W7_O3B_CHECK((gw & uint8_t(~v)) == 0u);
      // Exercise concurrent IsRangeValid / IsRangeGpuWritten / upload_hash.
      (void)tracker.IsRangeValid(base + 0x1000u, 0x1000u);
      (void)tracker.IsRangeGpuWritten(base + 0x1000u, 0x1000u);
      (void)tracker.IsRangeValid(base + 0x2000u, 0x1000u);
      const uint64_t h = tracker.upload_hash((hp << 2) + 0u);
      W7_O3B_CHECK(h != 0u);
      ++ops;
    }
    reader_ops.store(ops, std::memory_order_relaxed);
  });

  start_flag.store(true, std::memory_order_release);
  t1.join();
  t2.join();
  t3.join();
  t4.join();
  W7_O3B_CHECK(reader_ops.load(std::memory_order_relaxed) >= kOpsPerThread);
  for (uint32_t hp = 0; hp < kStressPages; ++hp) {
    W7_O3B_CHECK(tracker.IsRangeValid((hp << 14) + 0x3000u, 0x1000u));
    W7_O3B_CHECK((tracker.valid_mask(hp) & 0x09u) == 0x09u);
  }

  // Dedicated torn-read test across InvalidateHostPages vs MarkRangeValid(GPU).
  std::atomic<bool> torn_stop{false};
  std::thread torn_writer([&]() {
    for (uint32_t i = 0; i < kOpsPerThread; ++i) {
      tracker.MarkRangeValid(8u << 14, 0x4000u, /*written_by_gpu=*/(i & 1u) != 0);
      tracker.InvalidateHostPages(8u, 8u, (i & 3u) == 0u);
    }
    torn_stop.store(true, std::memory_order_release);
  });
  while (!torn_stop.load(std::memory_order_acquire)) {
    const uint32_t st = tracker.page_state(8u);
    const uint8_t v = uint8_t(st & 0xFFu);
    const uint8_t gw = uint8_t((st >> 8) & 0xFFu);
    W7_O3B_CHECK((gw & uint8_t(~v)) == 0u);
    (void)tracker.IsRangeValid(8u << 14, 0x4000u);
    (void)tracker.IsRangeGpuWritten(8u << 14, 0x4000u);
  }
  torn_writer.join();
}

void TestAllTask3BSourceContracts(const fs::path& cpp_root) {
  const fs::path gpu_dir = cpp_root / "xenia" / "src" / "xenia" / "gpu";
  const std::string cp_h = ReadSourceText(gpu_dir / "command_processor.h");
  const std::string cp_cc = ReadSourceText(gpu_dir / "command_processor.cc");
  W7_O3B_CHECK(cp_h.find("shared_page_watch_refcount()") != std::string::npos);
  W7_O3B_CHECK(cp_h.find("SharedPageWatchRefcount shared_page_watch_refcount_;") !=
               std::string::npos);
  W7_O3B_CHECK(cp_cc.find("pm4_ib_cache_(&shared_page_watch_refcount_)") !=
               std::string::npos);

  const std::string shmem_h = ReadSourceText(gpu_dir / "shared_memory.h");
  const std::string shmem_cc = ReadSourceText(gpu_dir / "shared_memory.cc");
  W7_O3B_CHECK(
      shmem_h.find("std::unique_ptr<std::atomic<uint32_t>[]> page_state_;") !=
      std::string::npos);
  W7_O3B_CHECK(
      shmem_h.find("std::unique_ptr<std::atomic<uint64_t>[]> upload_hash_;") !=
      std::string::npos);
  W7_O3B_CHECK(shmem_h.find("std::atomic<bool> active_") != std::string::npos);
  W7_O3B_CHECK(shmem_h.find("__atomic_load_n(&valid_mask_") ==
               std::string::npos);
  W7_O3B_CHECK(shmem_h.find("__atomic_store_n(&valid_mask_") ==
               std::string::npos);
  // Wave 7 Onda 4B (Fence #19): gpu_skip_unchanged_texture_reloads &
  // GpuWriteSeqLog cleanly retired (-1.82% FPS in Onda 3 ABBA); XXH3 remains
  // only for dynamic writewatch unwatching / SubpageTracker in shared_memory.cc.
  W7_O3B_CHECK(shmem_h.find("class GpuWriteSeqLog") == std::string::npos);
  W7_O3B_CHECK(shmem_cc.find("gpu_write_seq_log_") == std::string::npos);
  W7_O3B_CHECK(shmem_cc.find("SharedMemory::HashGuestPhysicalRange(") ==
               std::string::npos);
  W7_O3B_CHECK(shmem_cc.find("XXH3_64bits(") != std::string::npos);

  const std::string tex_h = ReadSourceText(gpu_dir / "texture_cache.h");
  const std::string tex_cc = ReadSourceText(gpu_dir / "texture_cache.cc");
  W7_O3B_CHECK(tex_cc.find("gpu_skip_unchanged_texture_reloads") ==
               std::string::npos);
  W7_O3B_CHECK(tex_cc.find("gpu_skip_unchanged_texture_max_bytes") ==
               std::string::npos);
  W7_O3B_CHECK(tex_cc.find("debug.xendroid.skip_unchanged_tex_reloads") ==
               std::string::npos);
  W7_O3B_CHECK(tex_h.find("gpu_invalidated_since_load_") == std::string::npos);
  W7_O3B_CHECK(tex_h.find("submission_gpu_write_seqs_") == std::string::npos);
  W7_O3B_CHECK(tex_cc.find("TryReuseUnchangedTexture") == std::string::npos);
  W7_O3B_CHECK(tex_cc.find("RecordLoadedTextureHashes") == std::string::npos);
  // InvalidateAllTextureHashesAndData() remains for XSAV Restore.
  W7_O3B_CHECK(tex_h.find("void InvalidateAllTextureHashesAndData();") !=
               std::string::npos);
  W7_O3B_CHECK(tex_cc.find("void TextureCache::InvalidateAllTextureHashesAndData()") !=
               std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestSharedPageWatchRefcountIsolationAndSaturation();
  TestPm4IbCacheSharedPageWatchRefcount();
  TestSubpageTrackerMultiThreadStress();
  const fs::path cpp_root = ResolveCppRoot(argc, argv);
  if (!cpp_root.empty()) {
    TestAllTask3BSourceContracts(cpp_root);
  }
  std::printf("wave7_onda3b_mem_watch_tex_test: PASS\n");
  return 0;
}
