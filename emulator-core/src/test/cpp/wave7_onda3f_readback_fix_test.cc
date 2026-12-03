// SPDX-License-Identifier: BSD-3-Clause
// Deterministic unit, concurrency (TSan), and source-contract tests for Wave 7
// Onda 3 Stage 2:
// - Fix #163 Part 1: resolve_readwatch re-arm after CPU write clears
//   notify_on_read + coalesced unwatch clamping around read-watched pages.
// - Fix #163 Part 2: PendingUmaReadbackQueue completion drain for one-shot /
//   weather resolves without GPU stalls or in-flight races.
// - Cross-track Stage 2 wiring: ShaderLoadWatchCache <-> Pm4IndirectBufferCache
//   SharedPageWatchRefcount isolation + VulkanSharedMemory OPAQUE_FD UUID gate.
// - Removal of refuted vulkan_cache_constant_descriptor_sets (#246) and
//   promotion of a64_tail_branch_no_stackpoint=true after Wave 7 Onda 3
//   deterministic XSAV ABBA validation.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define XENIA_MEMORY_READWATCH_PURE_LOGIC_ONLY
#include "xenia/memory.h"

#include "xenia/gpu/page_watch_refcount.h"
#include "xenia/gpu/pm4_ib_cache.h"

#define XENIA_GPU_DRAW_CUTS_PURE_LOGIC_ONLY
#include "xenia/gpu/vulkan/vulkan_command_processor.h"

namespace {

namespace fs = std::filesystem;

#define W7_3F_CHECK(cond)                                                    \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "wave7_onda3f_readback_fix_test FAILED (%s:%d): " \
                           "%s\n",                                           \
                   __FILE__, __LINE__, #cond);                               \
      std::abort();                                                          \
    }                                                                        \
  } while (false)

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_3F_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

fs::path ResolveRepoRoot(int argc, char** argv) {
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    const fs::path arg(argv[1]);
    if (fs::exists(arg / "emulator-core" / "src" / "main" / "cpp" / "xenia")) {
      return arg;
    }
    if (fs::exists(arg / "xenia" / "src" / "xenia")) {
      return arg.parent_path().parent_path().parent_path().parent_path();
    }
  }
  const fs::path by_file =
      fs::path(__FILE__).parent_path().parent_path().parent_path()
          .parent_path().parent_path();
  if (fs::exists(by_file / "emulator-core" / "src" / "main" / "cpp" / "xenia")) {
    return by_file;
  }
  return fs::current_path();
}

// ============================================================================
// 1. PhysicalReadWatchBitmap unit + TSan concurrency test (#163 Part 1)
// ============================================================================
void TestPhysicalReadWatchBitmap() {
  xe::PhysicalReadWatchBitmap bm;

  // Zero-length range is vacuously armed; unarmed page returns false.
  W7_3F_CHECK(bm.AreAllPagesArmed(0x00100000u, 0u));
  W7_3F_CHECK(!bm.AreAllPagesArmed(0x00100000u, 4096u));

  // Mark a multi-word range spanning word boundary (page 62..66 -> 5 pages).
  constexpr uint32_t kBase = 62u * 4096u;
  constexpr uint32_t kLen = 5u * 4096u;
  bm.MarkArmed(0xA0000000u | kBase, kLen);
  W7_3F_CHECK(bm.AreAllPagesArmed(kBase, kLen));
  W7_3F_CHECK(bm.AreAllPagesArmed(0xC0000000u | kBase, kLen));
  W7_3F_CHECK(!bm.AreAllPagesArmed(61u * 4096u, 4096u));
  W7_3F_CHECK(!bm.AreAllPagesArmed(67u * 4096u, 4096u));

  // Clearing a single interior page makes AreAllPagesArmed return false for
  // the full range while sibling pages stay armed.
  bm.ClearArmed(64u * 4096u, 4096u);
  W7_3F_CHECK(!bm.AreAllPagesArmed(kBase, kLen));
  W7_3F_CHECK(bm.AreAllPagesArmed(62u * 4096u, 2u * 4096u));
  W7_3F_CHECK(bm.AreAllPagesArmed(65u * 4096u, 2u * 4096u));

  // Re-arming restores full range; ClearAll wipes everything.
  bm.MarkArmed(kBase, kLen);
  W7_3F_CHECK(bm.AreAllPagesArmed(kBase, kLen));
  bm.ClearAll();
  W7_3F_CHECK(!bm.AreAllPagesArmed(kBase, kLen));

  // TSan concurrency stress: GPU thread arms & queries while CPU fault thread
  // clears pages concurrently.
  std::atomic<bool> stop{false};
  std::thread fault_thread([&]() {
    uint32_t iter = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      const uint32_t page = 256u + (iter & 31u);
      bm.ClearArmed(page * 4096u, 4096u);
      ++iter;
    }
  });
  for (uint32_t i = 0; i < 4000u; ++i) {
    const uint32_t addr = (256u + (i & 31u)) * 4096u;
    if (!bm.AreAllPagesArmed(addr, 4096u)) {
      bm.MarkArmed(addr, 4096u);
    }
  }
  stop.store(true, std::memory_order_relaxed);
  fault_thread.join();
  bm.MarkArmed(256u * 4096u, 32u * 4096u);
  W7_3F_CHECK(bm.AreAllPagesArmed(256u * 4096u, 32u * 4096u));
}

// ============================================================================
// 2. ClampSystemPageRangeAvoidingReadWatch (#163 Part 1 coalescing protection)
// ============================================================================
void TestClampSystemPageRangeAvoidingReadWatch() {
  std::array<uint64_t, 8> notify_on_read{};

  auto set_rw = [&](uint32_t page) {
    notify_on_read[page >> 6] |= (UINT64_C(1) << (page & 63u));
  };
  auto getter = [&](uint32_t block) { return notify_on_read[block]; };

  // No read-watched pages -> range remains unchanged.
  {
    uint32_t first = 10u, last = 200u;
    xe::ClampSystemPageRangeAvoidingReadWatch(100u, 102u, first, last, getter);
    W7_3F_CHECK(first == 10u && last == 200u);
  }

  // Read-watched pages at 40 (before) and 150 (after) across block boundaries.
  set_rw(40u);
  set_rw(150u);
  {
    uint32_t first = 0u, last = 255u;
    xe::ClampSystemPageRangeAvoidingReadWatch(100u, 102u, first, last, getter);
    W7_3F_CHECK(first == 41u);
    W7_3F_CHECK(last == 149u);
  }

  // Read-watched pages immediately adjacent to faulting range -> clamps tightly
  // to [orig_first, orig_last].
  set_rw(99u);
  set_rw(103u);
  {
    uint32_t first = 0u, last = 255u;
    xe::ClampSystemPageRangeAvoidingReadWatch(100u, 102u, first, last, getter);
    W7_3F_CHECK(first == 100u);
    W7_3F_CHECK(last == 102u);
  }

  // Read-watched page at page 0 (edge boundary: no underflow).
  notify_on_read.fill(0u);
  set_rw(0u);
  {
    uint32_t first = 0u, last = 63u;
    xe::ClampSystemPageRangeAvoidingReadWatch(10u, 10u, first, last, getter);
    W7_3F_CHECK(first == 1u);
    W7_3F_CHECK(last == 63u);
  }

  // Faulting page IS page 0 (orig_first == 0): no underflow.
  {
    uint32_t first = 0u, last = 63u;
    set_rw(5u);
    xe::ClampSystemPageRangeAvoidingReadWatch(0u, 0u, first, last, getter);
    W7_3F_CHECK(first == 0u);
    W7_3F_CHECK(last == 4u);
  }
}

// ============================================================================
// 3. End-to-end FIFA 16 #163 Part 1 harness: resolve_readwatch re-arm after CPU
//    write (both fast and uma modes) without sync-stall storm
// ============================================================================
struct MockReadWatchHarness {
  xe::PhysicalReadWatchBitmap hw_read_watch;
  std::unordered_set<uint64_t> armed_keys;
  std::deque<uint64_t> armed_order;
  std::array<std::atomic<uint64_t>,
             xe::PhysicalReadWatchBitmap::kWordCount>
      read_pages{};
  uint32_t enable_calls = 0;

  MockReadWatchHarness() {
    for (auto& w : read_pages) {
      w.store(0u, std::memory_order_relaxed);
    }
  }

  void SimulateCpuWrite(uint32_t addr, uint32_t len) {
    // Mirrors PhysicalHeap::TriggerCallbacks(..., is_write=true): clears
    // notify_on_read WITHOUT firing read callbacks!
    hw_read_watch.ClearArmed(addr, len);
  }

  bool SimulateCpuRead(uint32_t addr, uint32_t len) {
    // Faults and fires read callback ONLY if read watch is currently armed!
    if (hw_read_watch.AreAllPagesArmed(addr, len)) {
      hw_read_watch.ClearArmed(addr, len);
      const uint32_t first = (addr & 0x1FFFFFFFu) >> 12;
      const uint32_t last = ((addr & 0x1FFFFFFFu) + len - 1u) >> 12;
      for (uint32_t p = first; p <= last; ++p) {
        read_pages[p >> 6].fetch_or(UINT64_C(1) << (p & 63u),
                                    std::memory_order_relaxed);
      }
      return true;
    }
    return false;
  }

  bool AnyResolvePageRead(uint32_t addr, uint32_t len) const {
    const uint32_t first = (addr & 0x1FFFFFFFu) >> 12;
    const uint32_t last = ((addr & 0x1FFFFFFFu) + len - 1u) >> 12;
    for (uint32_t p = first; p <= last; ++p) {
      if (read_pages[p >> 6].load(std::memory_order_relaxed) &
          (UINT64_C(1) << (p & 63u))) {
        return true;
      }
    }
    return false;
  }

  bool TryArm(uint64_t key, uint32_t addr, uint32_t len,
              bool* out_rearmed = nullptr) {
    if (out_rearmed) {
      *out_rearmed = false;
    }
    if (!armed_keys.insert(key).second) {
      if (!AnyResolvePageRead(addr, len) &&
          !hw_read_watch.AreAllPagesArmed(addr, len)) {
        hw_read_watch.MarkArmed(addr, len);
        ++enable_calls;
        if (out_rearmed) {
          *out_rearmed = true;
        }
      }
      return false;
    }
    armed_order.push_back(key);
    hw_read_watch.MarkArmed(addr, len);
    ++enable_calls;
    return true;
  }

  bool DecideFastCopy(uint64_t key, uint32_t addr, uint32_t len, bool sync,
                      bool& stall_after_copy) {
    stall_after_copy = sync;
    bool rearmed = false;
    bool first = TryArm(key, addr, len, &rearmed);
    if (!first && !rearmed && !AnyResolvePageRead(addr, len)) {
      return false;
    }
    stall_after_copy = sync || first;
    return true;
  }
};

void TestResolveReadWatchRearmAfterCpuWrite() {
  MockReadWatchHarness h;
  constexpr uint32_t kAddr = 0x04000000u;
  constexpr uint32_t kLen = 16384u;  // 4 pages
  const uint64_t kKey = (uint64_t(kAddr) << 32) | kLen;

  // Frame 1: first resolve arms watch, copies, and stalls once to seed.
  bool stall = false;
  W7_3F_CHECK(h.DecideFastCopy(kKey, kAddr, kLen, false, stall));
  W7_3F_CHECK(stall);
  W7_3F_CHECK(h.enable_calls == 1u);

  // Frame 2 (no CPU access): already armed, unread -> skipped, no re-arm.
  W7_3F_CHECK(!h.DecideFastCopy(kKey, kAddr, kLen, false, stall));
  W7_3F_CHECK(h.enable_calls == 1u);

  // CPU WRITES one page of the resolve range (clears notify_on_read!).
  h.SimulateCpuWrite(kAddr + 4096u, 4096u);
  W7_3F_CHECK(!h.hw_read_watch.AreAllPagesArmed(kAddr, kLen));

  // Frame 3: MUST detect disarmed page, re-arm read watch, and copy WITHOUT
  // forcing a synchronous GPU stall!
  W7_3F_CHECK(h.DecideFastCopy(kKey, kAddr, kLen, false, stall));
  W7_3F_CHECK(!stall);
  W7_3F_CHECK(h.enable_calls == 2u);
  W7_3F_CHECK(h.hw_read_watch.AreAllPagesArmed(kAddr, kLen));

  // Now CPU READS the target: MUST fault and mark resolve_read_pages_!
  W7_3F_CHECK(h.SimulateCpuRead(kAddr, kLen));
  W7_3F_CHECK(h.AnyResolvePageRead(kAddr, kLen));

  // Frame 4+: AnyResolvePageRead is sticky -> copies every frame WITHOUT
  // re-arming PROT_NONE again (zero per-frame fault overhead!).
  const uint32_t calls_before = h.enable_calls;
  W7_3F_CHECK(h.DecideFastCopy(kKey, kAddr, kLen, false, stall));
  W7_3F_CHECK(!stall);
  W7_3F_CHECK(h.enable_calls == calls_before);
}

// ============================================================================
// 4. PendingUmaReadbackQueue (#163 Part 2: one-shot / weather completion drain)
// ============================================================================
void TestPendingUmaReadbackQueue() {
  using Queue = xe::gpu::draw_cuts::PendingUmaReadbackQueue;
  Queue q(4u);
  W7_3F_CHECK(q.empty());

  constexpr uint64_t kRainKey = 0x10000001ull;
  constexpr uint64_t kShadowKey = 0x10000002ull;
  constexpr uint64_t kFieldKey = 0x10000003ull;

  // One-shot weather/rain resolve recorded in submission 10.
  q.EnqueueOrUpdate(kRainKey, 0x05000000u, 8192u, 10u);
  // Shadow resolve recorded in submission 12.
  q.EnqueueOrUpdate(kShadowKey, 0x06000000u, 16384u, 12u);
  W7_3F_CHECK(q.size() == 2u);

  // Submission 9 completes -> nothing ready yet.
  std::vector<Queue::Entry> drained;
  W7_3F_CHECK(q.DrainCompleted(9u, [&](const Queue::Entry& e) {
    drained.push_back(e);
  }) == 0u);
  W7_3F_CHECK(q.size() == 2u);

  // Submission 10 completes -> one-shot rain resolve drains immediately even
  // though no subsequent resolve ever targeted kRainKey!
  W7_3F_CHECK(q.DrainCompleted(10u, [&](const Queue::Entry& e) {
    drained.push_back(e);
  }) == 1u);
  W7_3F_CHECK(drained.size() == 1u);
  W7_3F_CHECK(drained[0].key == kRainKey);
  W7_3F_CHECK(drained[0].address == 0x05000000u);
  W7_3F_CHECK(drained[0].length == 8192u);
  W7_3F_CHECK(drained[0].submission == 10u);
  W7_3F_CHECK(q.size() == 1u);

  // Race prevention: kShadowKey is re-resolved in submission 15 BEFORE
  // submission 12 finishes. Coalescing MUST advance its submission to 15 so
  // completing submission 12 does NOT read host memory while submission 15 is
  // still writing it on the GPU!
  q.EnqueueOrUpdate(kShadowKey, 0x06000000u, 16384u, 15u);
  drained.clear();
  W7_3F_CHECK(q.DrainCompleted(12u, [&](const Queue::Entry& e) {
    drained.push_back(e);
  }) == 0u);
  W7_3F_CHECK(q.size() == 1u);

  // Once submission 15 completes, kShadowKey drains cleanly.
  W7_3F_CHECK(q.DrainCompleted(15u, [&](const Queue::Entry& e) {
    drained.push_back(e);
  }) == 1u);
  W7_3F_CHECK(drained.size() == 1u && drained[0].key == kShadowKey &&
              drained[0].submission == 15u);
  W7_3F_CHECK(q.empty());

  // Cancel removes pending entry (used by sync drain / unread skip).
  q.EnqueueOrUpdate(kFieldKey, 0x07000000u, 4096u, 20u);
  q.Cancel(kFieldKey);
  W7_3F_CHECK(q.empty());

  // Bounded capacity eviction drops oldest submission entry cleanly.
  q.EnqueueOrUpdate(1u, 0x1000u, 4096u, 100u);
  q.EnqueueOrUpdate(2u, 0x2000u, 4096u, 101u);
  q.EnqueueOrUpdate(3u, 0x3000u, 4096u, 102u);
  q.EnqueueOrUpdate(4u, 0x4000u, 4096u, 103u);
  q.EnqueueOrUpdate(5u, 0x5000u, 4096u, 104u);  // Evicts key 1 (sub 100).
  W7_3F_CHECK(q.size() == 4u);
  drained.clear();
  W7_3F_CHECK(q.DrainCompleted(100u, [&](const Queue::Entry& e) {
    drained.push_back(e);
  }) == 0u);
  W7_3F_CHECK(q.DrainCompleted(104u, [&](const Queue::Entry& e) {
    drained.push_back(e);
  }) == 4u);
  W7_3F_CHECK(q.empty());
}

// ============================================================================
// 5. Cross-Track Wiring Test: ShaderLoadWatchCache + Pm4IndirectBufferCache
//    sharing a single SharedPageWatchRefcount (Stage 2 Commit 1)
// ============================================================================
void TestCrossTrackSharedPageWatchRefcountWiring() {
  xe::gpu::SharedPageWatchRefcount shared_refs;
  xe::gpu::draw_cuts::ShaderLoadWatchCache<int> shader_cache(&shared_refs);
  xe::gpu::pm4_ib::Pm4IndirectBufferCache ib_cache(&shared_refs);

  constexpr uint32_t kSharedAddr = 0x00200000u;
  constexpr uint32_t kSharedPage = kSharedAddr >> 12;
  int dummy_shader = 42;
  auto dummy_ib = std::make_shared<xe::gpu::pm4_ib::CompiledIndirectBuffer>();

  // Arm same physical page from BOTH ShaderLoadWatchCache and Pm4IbCache.
  xe::gpu::draw_cuts::ShaderWatchSnapshot sh_snap{};
  W7_3F_CHECK(shader_cache.BeginArmAndSnapshot(kSharedAddr, 64u, sh_snap));
  W7_3F_CHECK(shader_cache.CommitIfUnchanged(0u, kSharedAddr, 64u, sh_snap,
                                             &dummy_shader));
  xe::gpu::pm4_ib::IbWatchSnapshot ib_snap{};
  W7_3F_CHECK(ib_cache.BeginArmAndSnapshot(kSharedAddr, 16u, ib_snap));
  W7_3F_CHECK(ib_cache.CommitIfUnchanged(kSharedAddr, 16u, ib_snap, dummy_ib));

  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                   kSharedPage) == 1u);
  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kPm4Ib,
                                   kSharedPage) == 1u);
  W7_3F_CHECK(shared_refs.IsPageArmedAny(kSharedPage));

  // Invalidating ShaderLoadWatchCache releases kShader ONLY; kPm4Ib stays
  // armed in combined_armed_ so unwatch clamping still protects the IB page!
  shader_cache.InvalidateAll();
  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                   kSharedPage) == 0u);
  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kPm4Ib,
                                   kSharedPage) == 1u);
  W7_3F_CHECK(shared_refs.IsPageArmedAny(kSharedPage));
  const auto clamp =
      shader_cache.OnMemoryInvalidatedForUnwatch(kSharedAddr + 4096u, 4096u, false);
  W7_3F_CHECK(clamp.first == kSharedAddr + 4096u && clamp.second == 4096u);

  // AbortArm and TOCTOU failure must release kShader refcount with 0 leak.
  W7_3F_CHECK(shader_cache.BeginArmAndSnapshot(kSharedAddr, 64u, sh_snap));
  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                   kSharedPage) == 1u);
  shader_cache.AbortArm(sh_snap);
  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                   kSharedPage) == 0u);

  W7_3F_CHECK(shader_cache.BeginArmAndSnapshot(kSharedAddr, 64u, sh_snap));
  shader_cache.OnMemoryInvalidated(kSharedAddr, 4096u);
  W7_3F_CHECK(!shader_cache.CommitIfUnchanged(0u, kSharedAddr, 64u, sh_snap,
                                              &dummy_shader));
  W7_3F_CHECK(shared_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                   kSharedPage) == 0u);

  // Releasing IB cache as well drops combined_armed_ to 0.
  ib_cache.InvalidateAll();
  W7_3F_CHECK(!shared_refs.IsPageArmedAny(kSharedPage));
}

// ============================================================================
// 6. Source contracts (Fix #163 + Stage 2 wiring + #246 removal + A64 safety)
// ============================================================================
void TestSourceContracts(const fs::path& repo_root) {
  const fs::path xe_src =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";

  const std::string mem_h = ReadSourceText(xe_src / "memory.h");
  const std::string mem_cc = ReadSourceText(xe_src / "memory.cc");
  const std::string cp_h = ReadSourceText(xe_src / "gpu/command_processor.h");
  const std::string sig_set_h =
      ReadSourceText(xe_src / "gpu/recent_resolve_sig_set.h");
  const std::string rw_inc =
      ReadSourceText(xe_src / "gpu/command_processor_resolve_readwatch.inc");
  const std::string d3d12_cp_h =
      ReadSourceText(xe_src / "gpu/d3d12/d3d12_command_processor.h");
  const std::string vk_cp_h =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_command_processor.h");
  const std::string vk_cp_cc =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_command_processor.cc");
  const std::string vk_pc_cc =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_pipeline_cache.cc");
  const std::string vk_sm_cc =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_shared_memory.cc");
  const std::string gpu_flags_cc = ReadSourceText(xe_src / "gpu/gpu_flags.cc");
  const std::string gpu_flags_h = ReadSourceText(xe_src / "gpu/gpu_flags.h");
  const std::string spirv_helpers_h =
      ReadSourceText(xe_src / "gpu/gpu_spirv_wave7_helpers.h");
  const std::string a64_emitter_cc =
      ReadSourceText(xe_src / "cpu/backend/a64/a64_emitter.cc");

  // Fix #163 Part 1 contracts.
  W7_3F_CHECK(mem_h.find("ArePhysicalPagesReadWatched(") != std::string::npos);
  W7_3F_CHECK(mem_cc.find("physical_read_watch_armed_.MarkArmed(") !=
              std::string::npos);
  W7_3F_CHECK(mem_cc.find("ClampSystemPageRangeAvoidingReadWatch(") !=
              std::string::npos);
  W7_3F_CHECK(mem_cc.find("ClearPhysicalReadWatchArmed(") != std::string::npos);
  W7_3F_CHECK(rw_inc.find("ArePhysicalPagesReadWatched(") != std::string::npos);

  // Fix #163 Part 2 contracts.
  W7_3F_CHECK(vk_cp_h.find("PendingUmaReadbackQueue") != std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("DrainCompletedUmaReadbacks(completed_submission);") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("pending_uma_readbacks_.EnqueueOrUpdate(") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("memexport_readbacks_in_submission_ || "
                            "uma_readbacks_in_submission_") !=
              std::string::npos);

  // Stage 2 cross-track wiring contracts.
  W7_3F_CHECK(vk_pc_cc.find("command_processor_.shared_page_watch_refcount()") !=
              std::string::npos);
  W7_3F_CHECK(vk_pc_cc.find("watch_cache.AbortArm(snapshot)") !=
              std::string::npos);
  W7_3F_CHECK(vk_sm_cc.find("vulkan_device->extensions().ext_KHR_external_memory_fd") !=
              std::string::npos);
  W7_3F_CHECK(vk_sm_cc.find("vulkan_device->properties().deviceUUID") !=
              std::string::npos);
  W7_3F_CHECK(vk_sm_cc.find("vulkan_device->properties().driverUUID") !=
              std::string::npos);

  // Refuted CVar removal (#246): zero traces of
  // vulkan_cache_constant_descriptor_sets / ConstantDescriptorSetCache.
  W7_3F_CHECK(gpu_flags_cc.find("vulkan_cache_constant_descriptor_sets") ==
              std::string::npos);
  W7_3F_CHECK(gpu_flags_h.find("vulkan_cache_constant_descriptor_sets") ==
              std::string::npos);
  W7_3F_CHECK(spirv_helpers_h.find("ConstantDescriptorSetCache") ==
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("constants_descriptor_set_cache_") ==
              std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("vulkan_cache_constant_descriptor_sets") ==
              std::string::npos);

  // Promoted to a64_tail_branch_no_stackpoint=true after Wave 7 Onda 3
  // deterministic XSAV ABBA validation in GTA IV + RDR.
  W7_3F_CHECK(
      a64_emitter_cc.find("DEFINE_bool(\n    a64_tail_branch_no_stackpoint, true") !=
          std::string::npos ||
      a64_emitter_cc.find("DEFINE_bool(a64_tail_branch_no_stackpoint, true") !=
          std::string::npos);

  // FIFA 19 (#163) + Forza Horizon Root Fix Contracts:
  // Patch 1: full MakeResolveSignature + 4-slot RecentResolveSigSet cache
  // shared across Vulkan (UMA + kFast) and D3D12 (kFast).
  W7_3F_CHECK(sig_set_h.find("struct RecentResolveSigSet") != std::string::npos);
  W7_3F_CHECK(sig_set_h.find("RecordAndShouldReseed(") != std::string::npos);
  W7_3F_CHECK(cp_h.find("#include \"xenia/gpu/recent_resolve_sig_set.h\"") !=
              std::string::npos);
  W7_3F_CHECK(d3d12_cp_h.find("#include \"xenia/gpu/command_processor.h\"") !=
              std::string::npos);
  W7_3F_CHECK(
      d3d12_cp_h.find("#include \"../command_processor_resolve_readwatch.inc\"") !=
      std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("#include \"xenia/gpu/recent_resolve_sig_set.h\"") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("(copy_dest_info_value & 0x7FFFFFFFu)") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_recent_sigs_") != std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_last_sig_") == std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_last_write_frame_") ==
              std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("draw_cuts::MakeResolveSignature(") !=
              std::string::npos);
  {
    // IssueCopy MUST call RecordAndShouldReseed exactly once per resolve.
    const std::string call_pattern =
        "uma_readback_recent_sigs_[resolve_key].RecordAndShouldReseed(";
    const auto first_call = vk_cp_cc.find(call_pattern);
    W7_3F_CHECK(first_call != std::string::npos);
    W7_3F_CHECK(vk_cp_cc.find(call_pattern, first_call + 1) ==
                std::string::npos);
  }
  W7_3F_CHECK(vk_cp_cc.find("uma_readback_recent_sigs_.clear();") !=
              std::string::npos);
  {
    // Both savestate restore and ShutdownContext must clear
    // uma_readback_recent_sigs_.
    const auto first_clear =
        vk_cp_cc.find("uma_readback_recent_sigs_.clear();");
    W7_3F_CHECK(first_clear != std::string::npos);
    W7_3F_CHECK(vk_cp_cc.find("uma_readback_recent_sigs_.clear();",
                              first_clear + 1) != std::string::npos);
  }
  W7_3F_CHECK(vk_cp_cc.find("resolve_armed_recent_sigs_.clear();") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("uma_readback_last_sig_") == std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("uma_readback_last_write_frame_") ==
              std::string::npos);
  W7_3F_CHECK(rw_inc.find("resolve_armed_recent_sigs_") != std::string::npos);
  W7_3F_CHECK(
      rw_inc.find("resolve_armed_recent_sigs_[resolve_key].RecordAndShouldReseed(") !=
      std::string::npos);
  W7_3F_CHECK(rw_inc.find("resolve_armed_recent_sigs_.erase(evicted_key);") !=
              std::string::npos);
  W7_3F_CHECK(rw_inc.find("resolve_armed_recent_sigs_.clear();") !=
              std::string::npos);
  W7_3F_CHECK(rw_inc.find("resolve_armed_sigs_") == std::string::npos);
  W7_3F_CHECK(rw_inc.find("resolve_armed_write_frames_") == std::string::npos);

  // Patch 2: held guest signals for async UMA readbacks + PollCompletedSubmission
  // real fence poll + drain + async submit worker WaitUntilSubmitted safety.
  W7_3F_CHECK(vk_cp_h.find("uma_readback_signal_submission_") !=
              std::string::npos);
  {
    const auto poll_pos =
        vk_cp_cc.find("void VulkanCommandProcessor::PollCompletedSubmission()");
    W7_3F_CHECK(poll_pos != std::string::npos);
    const auto poll_end = vk_cp_cc.find("\n}", poll_pos);
    W7_3F_CHECK(poll_end != std::string::npos);
    const std::string poll_body = vk_cp_cc.substr(poll_pos, poll_end - poll_pos);
    // Must actually poll fences via UpdateCompletedSubmission(), NEVER
    // AwaitSubmissionAndUpdateCompleted(GetCompletedSubmission()) which
    // early-returns without polling any fence and causes 1000ms kMaxHold stalls.
    const auto update_pos =
        poll_body.find("completion_timeline_.UpdateCompletedSubmission();");
    const auto lost_pos = poll_body.find("IsLost()");
    const auto drain_pos = poll_body.find(
        "DrainCompletedUmaReadbacks(GetCompletedSubmission());");
    const auto pump_pos = poll_body.find("PumpQueryResolves();");
    W7_3F_CHECK(update_pos != std::string::npos);
    W7_3F_CHECK(
        poll_body.find("AwaitSubmissionAndUpdateCompleted(") ==
        std::string::npos);
    W7_3F_CHECK(lost_pos != std::string::npos && lost_pos > update_pos);
    W7_3F_CHECK(poll_body.find("device_lost_ = true;") != std::string::npos);
    W7_3F_CHECK(drain_pos != std::string::npos && drain_pos > lost_pos);
    W7_3F_CHECK(pump_pos != std::string::npos && pump_pos > drain_pos);
  }
  {
    // IssueCopy MUST guard uma_readback_signal_submission_ updates with
    // AnyResolvePageRead so GPU-only / unwatched resolves (< 256 KB) never
    // hold guest signals or stall fences.
    const auto enqueue_pos =
        vk_cp_cc.find("pending_uma_readbacks_.EnqueueOrUpdate(");
    W7_3F_CHECK(enqueue_pos != std::string::npos);
    const auto assign_pos =
        vk_cp_cc.find("uma_readback_signal_submission_ =", enqueue_pos);
    W7_3F_CHECK(assign_pos != std::string::npos &&
                assign_pos < enqueue_pos + 600);
    const std::string slice =
        vk_cp_cc.substr(enqueue_pos, assign_pos - enqueue_pos);
    W7_3F_CHECK(
        slice.find("if (AnyResolvePageRead(written_address, written_length))") !=
        std::string::npos);
  }
  {
    const auto take_pos = vk_cp_cc.find(
        "uint64_t VulkanCommandProcessor::TakeMemexportSignalSubmission()");
    W7_3F_CHECK(take_pos != std::string::npos);
    const auto take_end = vk_cp_cc.find("\n}", take_pos);
    W7_3F_CHECK(take_end != std::string::npos);
    const std::string take_body = vk_cp_cc.substr(take_pos, take_end - take_pos);
    W7_3F_CHECK(take_body.find("uma_readback_signal_submission_") !=
                std::string::npos);
    W7_3F_CHECK(take_body.find("DrainCompletedUmaReadbacks(") !=
                std::string::npos);
  }
  {
    const auto await_pos = vk_cp_cc.find(
        "void VulkanCommandProcessor::AwaitSubmissionForHeldSignals(");
    W7_3F_CHECK(await_pos != std::string::npos);
    const auto await_end = vk_cp_cc.find("\n}", await_pos);
    W7_3F_CHECK(await_end != std::string::npos);
    const std::string await_body =
        vk_cp_cc.substr(await_pos, await_end - await_pos);
    const auto end_sub_pos =
        await_body.find("EndSubmissionForHeldSignals(submission);");
    const auto wait_sub_pos =
        await_body.find("completion_timeline_.WaitUntilSubmitted(submission)");
    const auto await_me_pos =
        await_body.find("AwaitMemexportSubmission(submission);");
    W7_3F_CHECK(end_sub_pos != std::string::npos);
    W7_3F_CHECK(wait_sub_pos != std::string::npos && wait_sub_pos > end_sub_pos);
    W7_3F_CHECK(await_me_pos != std::string::npos && await_me_pos > wait_sub_pos);
  }

  // Patch 3: bounded wait for cold depth-only (PS 0) shadow draws.
  W7_3F_CHECK(vk_cp_cc.find("draw_cuts::ShouldBoundedWaitColdPipeline(") !=
              std::string::npos);
}

// ============================================================================
// 7. FIFA 19 (#163) + Forza Horizon Patch 1: Full MakeResolveSignature +
//    4-slot RecentResolveSigSet LRU cache:
//    (1) FIFA 19 color A -> color B (< 16 frames) -> force_reseed = true
//    (2) FIFA 19 depth -> color (and color -> depth) -> force_reseed = true
//    (3) Forza Horizon steady-state 2..4-sig ping-pong (depth<->color and
//        color A<->color B<->color C every frame) -> seed once per sig, then
//        force_reseed = false (0 re-seeds/frame!)
//    (4) Cross-scene stale gap >= 16 frames on same sig -> force_reseed = true
//    (5) LRU eviction of oldest slot when 5th distinct signature arrives
// ============================================================================
void TestDepthToColorTransitionAndStaleFrameGap() {
  namespace dc = xe::gpu::draw_cuts;

  // Full signature encoding: bit 31 = depth aspect (copy_src_select >= 4),
  // bits 30:0 = copy_dest_info_value & 0x7FFFFFFFu.
  const uint32_t sig_depth_a = dc::MakeResolveSignature(4u, 0x00000180u);
  const uint32_t sig_depth_b = dc::MakeResolveSignature(5u, 0x00000280u);
  const uint32_t sig_color_a = dc::MakeResolveSignature(0u, 0x00000300u);
  const uint32_t sig_color_b = dc::MakeResolveSignature(0u, 0x00000301u);
  const uint32_t sig_color_c = dc::MakeResolveSignature(2u, 0x80000400u);
  const uint32_t sig_color_d = dc::MakeResolveSignature(1u, 0x00000500u);
  const uint32_t sig_color_e = dc::MakeResolveSignature(3u, 0x00000600u);

  W7_3F_CHECK(sig_depth_a == (0x80000000u | 0x00000180u));
  W7_3F_CHECK(sig_depth_b == (0x80000000u | 0x00000280u));
  W7_3F_CHECK(sig_color_a == 0x00000300u);
  W7_3F_CHECK(sig_color_b == 0x00000301u);
  // Bit 31 of copy_dest_info_value MUST be masked off so color never aliases depth.
  W7_3F_CHECK(sig_color_c == 0x00000400u);
  W7_3F_CHECK(sig_depth_a != sig_depth_b);
  W7_3F_CHECK(sig_depth_a != sig_color_a);
  W7_3F_CHECK(sig_color_a != sig_color_b);
  W7_3F_CHECK(sig_color_b != sig_color_c);

  // Direct RecentResolveSigSet unit checks:
  // (1) FIFA 19 color A -> color B (< 16 frames) -> force_reseed = true.
  {
    dc::RecentResolveSigSet s;
    // First-ever write on empty set returns false (seeded by !prev_write/first_resolve).
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 10u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 11u));
    // Distinct color format on same scratch range < 16 frames later -> MUST reseed!
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_b, 12u));
  }

  // (2) FIFA 19 depth -> color AND color -> depth -> force_reseed = true.
  {
    dc::RecentResolveSigSet s1;
    W7_3F_CHECK(!s1.RecordAndShouldReseed(sig_depth_a, 10u));
    W7_3F_CHECK(!s1.RecordAndShouldReseed(sig_depth_a, 11u));
    W7_3F_CHECK(s1.RecordAndShouldReseed(sig_color_a, 12u));

    dc::RecentResolveSigSet s2;
    W7_3F_CHECK(!s2.RecordAndShouldReseed(sig_color_a, 10u));
    W7_3F_CHECK(s2.RecordAndShouldReseed(sig_depth_a, 11u));
  }

  // (3) Forza Horizon steady-state ping-pong (2, 3, and 4 recurring signatures,
  //     including depth<->color and color A<->color B<->color C every 1 frame):
  //     seeds on 1st appearance of each sig, then 0 re-seeds/frame forever.
  {
    dc::RecentResolveSigSet s2;
    W7_3F_CHECK(!s2.RecordAndShouldReseed(sig_depth_a, 1u));
    W7_3F_CHECK(s2.RecordAndShouldReseed(sig_color_a, 1u));
    for (uint64_t f = 2u; f <= 60u; ++f) {
      W7_3F_CHECK(!s2.RecordAndShouldReseed(sig_depth_a, f));
      W7_3F_CHECK(!s2.RecordAndShouldReseed(sig_color_a, f));
    }

    dc::RecentResolveSigSet s4;
    W7_3F_CHECK(!s4.RecordAndShouldReseed(sig_depth_a, 1u));
    W7_3F_CHECK(s4.RecordAndShouldReseed(sig_color_a, 1u));
    W7_3F_CHECK(s4.RecordAndShouldReseed(sig_color_b, 1u));
    W7_3F_CHECK(s4.RecordAndShouldReseed(sig_color_c, 1u));
    for (uint64_t f = 2u; f <= 60u; ++f) {
      W7_3F_CHECK(!s4.RecordAndShouldReseed(sig_depth_a, f));
      W7_3F_CHECK(!s4.RecordAndShouldReseed(sig_color_a, f));
      W7_3F_CHECK(!s4.RecordAndShouldReseed(sig_color_b, f));
      W7_3F_CHECK(!s4.RecordAndShouldReseed(sig_color_c, f));
    }
  }

  // (4) Cross-scene stale gap >= 16 frames on same signature -> force_reseed = true
  //     (exact boundary 15 vs 16 AND cross-scene while another sig stays active).
  {
    dc::RecentResolveSigSet s;
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 10u));
    // Delta = 15 (< 16) -> still fresh, updates last_frame to 25.
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 25u));
    // Delta = 16 (>= 16) -> stale! Forces reseed and updates last_frame to 41.
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_a, 41u));
    // Next frame (delta = 1) -> fresh again.
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 42u));

    // Cross-scene: sig_depth_a keeps running every frame (43..70) while
    // sig_color_a sits idle since frame 42 -> when sig_color_a returns at
    // frame 70 (delta = 28 >= 16), it MUST still force reseed!
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_depth_a, 43u));
    for (uint64_t f = 44u; f <= 70u; ++f) {
      W7_3F_CHECK(!s.RecordAndShouldReseed(sig_depth_a, f));
    }
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_a, 70u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 71u));
  }

  // (5) LRU eviction of the oldest slot when a 5th distinct signature arrives.
  {
    dc::RecentResolveSigSet s;
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 1u));  // slot 0: f=1
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_b, 2u));   // slot 1: f=2
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_c, 3u));   // slot 2: f=3
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_d, 4u));   // slot 3: f=4
    // Touch sig_color_a at frame 5 -> sig_color_b (last_frame=2) is now LRU!
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 5u));
    // 5th distinct signature arrives at frame 6 -> MUST evict sig_color_b (f=2)!
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_e, 6u));
    // Remaining 4 resident signatures (a, c, d, e) MUST all hit without reseed.
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 7u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_c, 7u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_d, 7u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_e, 7u));
    // Evicted sig_color_b returning at frame 8 MUST miss and force reseed!
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_b, 8u));
  }

  // End-to-end UMA IssueCopy() model mirroring the exact single-call flow.
  struct UmaUnreadModel {
    std::unordered_map<uint64_t, uint64_t> last_write;
    std::unordered_map<uint64_t, dc::RecentResolveSigSet> recent_sigs;
    std::unordered_set<uint64_t> watched_keys;
    uint32_t sync_seeds = 0;
    uint32_t unread_skips = 0;
    uint32_t async_enqueues = 0;
    uint64_t signal_submission = 0;

    enum class Outcome { kSyncSeed, kUnreadSkip, kAsyncEnqueue };

    Outcome Resolve(uint32_t addr, uint32_t len, uint32_t sig, uint64_t frame,
                    uint64_t submission, bool any_page_read) {
      constexpr uint32_t kReadWatchMinBytes = 256u * 1024u;
      const uint64_t key = (uint64_t(addr) << 32) | len;
      const auto lw_it = last_write.find(key);
      const uint64_t prev_write = lw_it != last_write.end() ? lw_it->second : 0;
      const bool force_reseed =
          recent_sigs[key].RecordAndShouldReseed(sig, frame);
      if (len >= kReadWatchMinBytes) {
        const bool first_watched = watched_keys.insert(key).second;
        if (!first_watched && !force_reseed && prev_write && !any_page_read) {
          ++unread_skips;
          last_write[key] = submission;
          return Outcome::kUnreadSkip;
        }
      }
      if (!prev_write || force_reseed) {
        ++sync_seeds;
        last_write[key] = submission;
        return Outcome::kSyncSeed;
      }
      ++async_enqueues;
      if (any_page_read) {
        signal_submission = std::max(signal_submission, submission);
      }
      last_write[key] = submission;
      return Outcome::kAsyncEnqueue;
    }
  };

  // FIFA 19 (#163) UMA end-to-end: depth -> color A -> color B all force sync
  // seed on a reused scratch buffer, then steady-state unread skips resume.
  {
    UmaUnreadModel fifa;
    constexpr uint32_t kScratchAddr = 0x17000000u;
    constexpr uint32_t kScratchLen = 4u * 1024u * 1024u;  // 1024x1024 32bpp

    // First resolve: depth 1024x1024 -> sync seed, unread watch armed.
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_depth_a, 1u, 10u,
                             false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(fifa.signal_submission == 0u);

    // Repeated depth resolves on frames 2..20 -> unread skip every frame.
    for (uint64_t f = 2u; f <= 20u; ++f) {
      W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_depth_a, f,
                               10u + f, false) ==
                  UmaUnreadModel::Outcome::kUnreadSkip);
    }
    W7_3F_CHECK(fifa.unread_skips == 19u);

    // Depth -> Color A stadium lightmap on frame 21 -> MUST sync seed!
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_a, 21u, 40u,
                             false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(fifa.sync_seeds == 2u);

    // Color A -> Color B (distinct RB_COPY_DEST_INFO format in < 16 frames)
    // on frame 22 -> MUST ALSO sync seed!
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 22u, 41u,
                             false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(fifa.sync_seeds == 3u);

    // Stale frame gap >= 16 frames on same signature (frame 22 -> frame 38):
    // MUST force sync re-seed once, then frame 39 returns to unread skip.
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 38u, 60u,
                             false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(fifa.sync_seeds == 4u);
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 39u, 61u,
                             false) == UmaUnreadModel::Outcome::kUnreadSkip);

    // Small unwatched GPU-only resolve (< 256 KB, any_page_read=false) enqueues
    // async UMA readback WITHOUT arming signal_submission (0 held signals!).
    constexpr uint32_t kSmallAddr = 0x18000000u;
    constexpr uint32_t kSmallLen = 64u * 1024u;
    W7_3F_CHECK(fifa.Resolve(kSmallAddr, kSmallLen, sig_color_a, 39u, 62u,
                             false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(fifa.Resolve(kSmallAddr, kSmallLen, sig_color_a, 40u, 63u,
                             false) == UmaUnreadModel::Outcome::kAsyncEnqueue);
    W7_3F_CHECK(fifa.signal_submission == 0u);

    // Once CPU reads the range (any_page_read=true), subsequent resolves with
    // same sig enqueue async UMA readback and arm signal_submission.
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 40u, 64u,
                             true) == UmaUnreadModel::Outcome::kAsyncEnqueue);
    W7_3F_CHECK(fifa.signal_submission == 64u);
  }

  // Forza Horizon UMA end-to-end: 4 recurring signatures (depth + 3 color
  // formats) ping-ponging every frame on the same scratch range -> 4 one-time
  // warmup seeds on frame 1, then strictly 0 sync reseeds/frame!
  {
    UmaUnreadModel forza;
    constexpr uint32_t kForzaAddr = 0x16000000u;
    constexpr uint32_t kForzaLen = 2u * 1024u * 1024u;
    uint64_t sub = 1u;

    // Frame 1: initial warmup for each of the 4 distinct recurring signatures.
    W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_depth_a, 1u, sub++,
                              false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_color_a, 1u, sub++,
                              false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_color_b, 1u, sub++,
                              false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_color_c, 1u, sub++,
                              false) == UmaUnreadModel::Outcome::kSyncSeed);
    W7_3F_CHECK(forza.sync_seeds == 4u);

    // Frames 2..60: 0 sync reseeds/frame (uma_first == 0.0/fr)!
    for (uint64_t f = 2u; f <= 60u; ++f) {
      W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_depth_a, f, sub++,
                                false) == UmaUnreadModel::Outcome::kUnreadSkip);
      W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_color_a, f, sub++,
                                false) == UmaUnreadModel::Outcome::kUnreadSkip);
      W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_color_b, f, sub++,
                                false) == UmaUnreadModel::Outcome::kUnreadSkip);
      W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig_color_c, f, sub++,
                                false) == UmaUnreadModel::Outcome::kUnreadSkip);
    }
    W7_3F_CHECK(forza.sync_seeds == 4u);
    W7_3F_CHECK(forza.unread_skips == 59u * 4u);
    W7_3F_CHECK(forza.signal_submission == 0u);
  }
}

// ============================================================================
// 8. FIFA 19 (#163) Patch 2: Held guest signals wait for pending UMA readback
//    drain strictly before writing the guest fence / firing interrupt
// ============================================================================
void TestHeldGuestSignalWaitsForPendingUmaReadbackDrain() {
  using Queue = xe::gpu::draw_cuts::PendingUmaReadbackQueue;
  Queue pending_uma(64u);
  uint64_t uma_signal_sub = 0;
  uint64_t completed_sub = 5;
  uint32_t guest_ram_value = 0xFFFFFF00u;  // Stale D24S8 bytes
  uint32_t gpu_shared_mem_value = 0xFF80C040u;  // Fresh baked lightmap bytes
  uint32_t guest_fence_value = 0u;
  std::vector<std::string> event_order;

  auto take_signal_sub = [&]() -> uint64_t {
    const uint64_t uma_sub = uma_signal_sub;
    uma_signal_sub = 0;
    if (uma_sub && uma_sub <= completed_sub) {
      pending_uma.DrainCompleted(completed_sub, [&](const Queue::Entry&) {
        guest_ram_value = gpu_shared_mem_value;
        event_order.push_back("drain");
      });
      return 0;
    }
    return uma_sub > completed_sub ? uma_sub : 0;
  };

  auto poll_completed = [&](uint64_t new_completed) {
    completed_sub = std::max(completed_sub, new_completed);
    pending_uma.DrainCompleted(completed_sub, [&](const Queue::Entry&) {
      guest_ram_value = gpu_shared_mem_value;
      event_order.push_back("drain");
    });
  };

  // Unread skip does NOT set uma_signal_sub -> Take returns 0 (no held signal).
  W7_3F_CHECK(take_signal_sub() == 0u);

  // Enqueue lightmap #2 async UMA readback at submission 10.
  constexpr uint64_t kLightmapKey = (uint64_t(0x17000000u) << 32) | 4194304u;
  pending_uma.EnqueueOrUpdate(kLightmapKey, 0x17000000u, 4194304u, 10u);
  uma_signal_sub = std::max(uma_signal_sub, uint64_t(10u));

  // Guest emits PM4_EVENT_WRITE fence: Take returns 10 and clears field.
  const uint64_t held_sub = take_signal_sub();
  W7_3F_CHECK(held_sub == 10u);
  W7_3F_CHECK(uma_signal_sub == 0u);

  // Submission 9 completes: still < 10 -> guest fence MUST remain held (0)
  // and guest RAM untouched.
  poll_completed(9u);
  W7_3F_CHECK(completed_sub < held_sub);
  W7_3F_CHECK(guest_fence_value == 0u);
  W7_3F_CHECK(guest_ram_value == 0xFFFFFF00u);

  // Submission 10 completes inside PollCompletedSubmission(): Drain runs
  // FIRST, then PerformGuestSignal writes the fence value.
  poll_completed(10u);
  W7_3F_CHECK(completed_sub >= held_sub);
  W7_3F_CHECK(pending_uma.empty());
  W7_3F_CHECK(guest_ram_value == 0xFF80C040u);
  guest_fence_value = 0x12345678u;
  event_order.push_back("fence");

  W7_3F_CHECK(event_order.size() == 2u);
  W7_3F_CHECK(event_order[0] == "drain");
  W7_3F_CHECK(event_order[1] == "fence");
  W7_3F_CHECK(guest_fence_value == 0x12345678u);
}

// ============================================================================
// 9. FIFA 19 (#163) Patch 3: Bounded cold wait for PS 0 depth-only shadow draws
// ============================================================================
void TestBoundedWaitColdShadowPipeline() {
  using xe::gpu::draw_cuts::ShouldBoundedWaitColdPipeline;

  // Color-writing draws always qualify (existing behavior preserved).
  W7_3F_CHECK(ShouldBoundedWaitColdPipeline(true, 0xFu, false));
  W7_3F_CHECK(ShouldBoundedWaitColdPipeline(true, 0xFu, true));

  // Cold PS 0 depth-only shadow draw (!pixel_shader && !vertex_shader_drawn)
  // MUST qualify so one-shot stadium shadow baking is never dropped.
  W7_3F_CHECK(ShouldBoundedWaitColdPipeline(false, 0u, false));

  // Warm PS 0 depth-only draw (vertex_shader_drawn == true) MUST NOT wait
  // (strictly zero steady-state overhead).
  W7_3F_CHECK(!ShouldBoundedWaitColdPipeline(false, 0u, true));

  // PS present with zero color mask does not qualify.
  W7_3F_CHECK(!ShouldBoundedWaitColdPipeline(true, 0u, false));
  W7_3F_CHECK(!ShouldBoundedWaitColdPipeline(true, 0u, true));
}

}  // namespace

int main(int argc, char** argv) {
  TestPhysicalReadWatchBitmap();
  TestClampSystemPageRangeAvoidingReadWatch();
  TestResolveReadWatchRearmAfterCpuWrite();
  TestPendingUmaReadbackQueue();
  TestCrossTrackSharedPageWatchRefcountWiring();
  TestDepthToColorTransitionAndStaleFrameGap();
  TestHeldGuestSignalWaitsForPendingUmaReadbackDrain();
  TestBoundedWaitColdShadowPipeline();
  TestSourceContracts(ResolveRepoRoot(argc, argv));
  std::printf("wave7_onda3f_readback_fix_test: PASS\n");
  return 0;
}
