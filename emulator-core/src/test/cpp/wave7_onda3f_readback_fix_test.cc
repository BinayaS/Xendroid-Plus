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

  // FIFA 19 (#163) + Forza Horizon (#65) RC4 Root Fix Contracts:
  // Patch 1: structural MakeResolveSignature (mask 0x0100FF8Fu) + 8-slot
  // RecentResolveSigSet cache shared across Vulkan (UMA + kFast) and D3D12
  // (kFast), plus UMA 64 KB read-watch arming (256 KB unread skip) and
  // CPU-read synchronous copy (ShouldSyncUmaResolve).
  W7_3F_CHECK(sig_set_h.find("struct RecentResolveSigSet") != std::string::npos);
  W7_3F_CHECK(sig_set_h.find("kMaxSlots = 8u;") != std::string::npos);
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
  W7_3F_CHECK(vk_cp_h.find("kResolveSigDestInfoMask = 0x0100FF8Fu;") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("(copy_dest_info_value & kResolveSigDestInfoMask)") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("inline bool ShouldSyncUmaResolve(") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_recent_sigs_") != std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_last_sig_") == std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_last_write_frame_") ==
              std::string::npos);
  W7_3F_CHECK(vk_cp_cc.find("draw_cuts::MakeResolveSignature(") !=
              std::string::npos);
  {
    // IssueCopy MUST arm read-watch at min(uma_unread_min_bytes, 64 KB) while
    // keeping unread skipping and UMA force_reseed gating strictly at
    // uma_unread_min_bytes (min_kb * 1024), evaluate aspect-scoped
    // UmaReadWatchState via EvaluateUmaReadWatch, and sync CPU-read UMA
    // resolves via draw_cuts::ShouldSyncUmaResolve without inflating
    // rb_uma_first_use.
    const auto unread_decl =
        vk_cp_cc.find("const uint32_t uma_unread_min_bytes =");
    W7_3F_CHECK(unread_decl != std::string::npos);
    const auto slice = vk_cp_cc.substr(unread_decl, 3600);
    W7_3F_CHECK(slice.find("cvars::readback_resolve_uma_read_watch_min_kb") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("const uint32_t uma_arm_min_bytes =") !=
                std::string::npos);
    W7_3F_CHECK(
        slice.find("std::min(uma_unread_min_bytes, uint32_t(64u * 1024u))") !=
        std::string::npos);
    W7_3F_CHECK(
        slice.find("(mapped_sync_readback || written_length >= "
                   "uma_unread_min_bytes)") != std::string::npos);
    W7_3F_CHECK(slice.find("written_length >= uma_arm_min_bytes") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("draw_cuts::EvaluateUmaReadWatch(") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("cpu_read_observed = rw_decision.cpu_read_observed;") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("ClearResolvePagesRead(written_address, written_length);") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("if (written_length >= uma_unread_min_bytes &&") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("draw_cuts::ShouldSyncUmaResolve(") !=
                std::string::npos);
    W7_3F_CHECK(
        slice.find("if (!mapped_sync_readback && (!prev_write || force_reseed))") !=
        std::string::npos);
  }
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
    // aspect-scoped cpu_read_observed so GPU-only / unwatched resolves (< 256
    // KB) and opposite-aspect reuse never hold guest signals or stall fences.
    const auto enqueue_pos =
        vk_cp_cc.find("pending_uma_readbacks_.EnqueueOrUpdate(");
    W7_3F_CHECK(enqueue_pos != std::string::npos);
    const auto assign_pos =
        vk_cp_cc.find("uma_readback_signal_submission_ =", enqueue_pos);
    W7_3F_CHECK(assign_pos != std::string::npos &&
                assign_pos < enqueue_pos + 900);
    const std::string slice =
        vk_cp_cc.substr(enqueue_pos, assign_pos - enqueue_pos);
    W7_3F_CHECK(slice.find("if (cpu_read_observed)") != std::string::npos);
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
// 7. FIFA 19 (#163) + Forza Horizon (#65) RC4 Patch 1:
//    Structural MakeResolveSignature (mask 0x0100FF8Fu) + 8-slot
//    RecentResolveSigSet LRU cache + UMA 64 KB watch arming & CPU-read sync:
//    (1) copy_dest_slice [6:4] & copy_dest_exp_bias [21:16] & pads ignored
//    (2) Structural fields (aspect, endian, array, format, number, swap) kept
//    (3) FIFA 19 depth -> color & color A -> color B -> force_reseed = true
//    (4) Forza Horizon steady-state up to 8 recurring signatures + per-frame
//        cubemap slice & HDR exp_bias -> 0 re-seeds/frame (uma_first_steady=0)
//    (5) Cross-scene stale gap >= 16 frames on same sig -> force_reseed = true
//    (6) 8-slot LRU cache keeps 8 distinct sigs hot and evicts LRU on 9th
//    (7) FIFA 19 42 lightmaps (4 MB, 1 MB, 256 KB, 64 KB) sync on CPU read
//        without inflating first_use, while < 256 KB unread targets never skip
// ============================================================================
void TestShouldSyncUmaResolve() {
  using xe::gpu::draw_cuts::ShouldSyncUmaResolve;

  // UMA mode (mapped_sync_readback = false):
  // - First write (!prev_write) always syncs.
  W7_3F_CHECK(ShouldSyncUmaResolve(false, false, false, false, false, false));
  W7_3F_CHECK(ShouldSyncUmaResolve(false, false, false, false, true, false));
  // - force_reseed always syncs.
  W7_3F_CHECK(ShouldSyncUmaResolve(false, false, true, true, false, false));
  // - CPU-read destination syncs iff readback_resolve_sync == true.
  W7_3F_CHECK(ShouldSyncUmaResolve(false, false, true, false, true, true));
  W7_3F_CHECK(!ShouldSyncUmaResolve(false, false, true, false, false, true));
  // - Unread destination stays async (even when readback_resolve_sync == true).
  W7_3F_CHECK(!ShouldSyncUmaResolve(false, false, true, false, true, false));
  // - stall_after_copy from DecideResolveHostCopy does not affect UMA mode.
  W7_3F_CHECK(!ShouldSyncUmaResolve(false, true, true, false, true, false));

  // mapped_sync_readback = true (kAll / kFast fallback via host-mapped buffer):
  W7_3F_CHECK(ShouldSyncUmaResolve(true, true, true, false, false, false));
  W7_3F_CHECK(ShouldSyncUmaResolve(true, false, false, false, false, false));
  W7_3F_CHECK(ShouldSyncUmaResolve(true, false, true, true, false, false));
  // cpu_read_sync is UMA-only; mapped_sync_readback obeys stall_after_copy.
  W7_3F_CHECK(!ShouldSyncUmaResolve(true, false, true, false, true, true));
}

void TestDepthToColorTransitionAndStaleFrameGap() {
  namespace dc = xe::gpu::draw_cuts;

  // Structural RB_COPY_DEST_INFO mask = 0x0100FF8Fu:
  // endian [2:0] | array [3] | format [12:7] | number [15:13] | swap [24].
  W7_3F_CHECK(dc::kResolveSigDestInfoMask == 0x0100FF8Fu);
  static_assert(dc::RecentResolveSigSet::kMaxSlots == 8u,
                "RecentResolveSigSet must hold 8 slots");

  constexpr uint32_t kBaseColorDestInfo =
      (0x2u << 0) |   // copy_dest_endian [2:0]
      (0x0u << 3) |   // copy_dest_array [3]
      (0x06u << 7) |  // copy_dest_format [12:7]
      (0x0u << 13) |  // copy_dest_number [15:13]
      (0x0u << 24);   // copy_dest_swap [24]
  const uint32_t base_sig = dc::MakeResolveSignature(0u, kBaseColorDestInfo);

  // Varying copy_dest_slice [6:4] across all 6 cubemap faces (and 0..7) MUST
  // produce the exact same signature (0 Forza Horizon cubemap thrashing).
  for (uint32_t slice = 0u; slice < 8u; ++slice) {
    const uint32_t dest = kBaseColorDestInfo | (slice << 4);
    W7_3F_CHECK(dc::MakeResolveSignature(0u, dest) == base_sig);
  }

  // Varying copy_dest_exp_bias [21:16] across per-frame HDR exposure biases
  // MUST produce the exact same signature (0 Forza Horizon HDR thrashing).
  for (uint32_t exp_bias = 0u; exp_bias < 64u; ++exp_bias) {
    const uint32_t dest = kBaseColorDestInfo | (exp_bias << 16);
    W7_3F_CHECK(dc::MakeResolveSignature(0u, dest) == base_sig);
  }

  // Varying slice + exp_bias + pad bits [23:22] and [31:25] simultaneously
  // MUST still produce the exact same signature (bit 31 never aliases depth).
  W7_3F_CHECK(dc::MakeResolveSignature(
                  0u, kBaseColorDestInfo | (5u << 4) | (0x2Du << 16) |
                          (0x3u << 22) | (0x7Fu << 25)) == base_sig);

  // Varying ANY structural field MUST produce a distinct signature (FIFA 19):
  // - depth <-> color (copy_src_select >= 4 vs < 4)
  W7_3F_CHECK(dc::MakeResolveSignature(4u, kBaseColorDestInfo) != base_sig);
  W7_3F_CHECK(dc::MakeResolveSignature(4u, kBaseColorDestInfo) ==
              (0x80000000u | base_sig));
  // - copy_dest_endian [2:0]
  W7_3F_CHECK(dc::MakeResolveSignature(0u, kBaseColorDestInfo ^ 0x1u) !=
              base_sig);
  // - copy_dest_array [3]
  W7_3F_CHECK(dc::MakeResolveSignature(0u, kBaseColorDestInfo ^ (1u << 3)) !=
              base_sig);
  // - copy_dest_format [12:7]
  W7_3F_CHECK(dc::MakeResolveSignature(0u, kBaseColorDestInfo ^ (1u << 7)) !=
              base_sig);
  // - copy_dest_number [15:13]
  W7_3F_CHECK(dc::MakeResolveSignature(0u, kBaseColorDestInfo ^ (1u << 13)) !=
              base_sig);
  // - copy_dest_swap [24]
  W7_3F_CHECK(dc::MakeResolveSignature(0u, kBaseColorDestInfo ^ (1u << 24)) !=
              base_sig);

  // Distinct structural signatures for LRU & end-to-end tests.
  const uint32_t sig_depth_a = dc::MakeResolveSignature(4u, 0x00000180u);
  const uint32_t sig_depth_b = dc::MakeResolveSignature(5u, 0x00000280u);
  const uint32_t sig_color_a = dc::MakeResolveSignature(0u, 0x00000300u);
  const uint32_t sig_color_b = dc::MakeResolveSignature(0u, 0x00000301u);
  const uint32_t sig_color_c = dc::MakeResolveSignature(2u, 0x80000400u);
  const uint32_t sig_color_d = dc::MakeResolveSignature(1u, 0x00000500u);
  const uint32_t sig_color_e = dc::MakeResolveSignature(3u, 0x00000600u);
  const uint32_t sig_color_f = dc::MakeResolveSignature(0u, 0x00000700u);
  const uint32_t sig_color_g = dc::MakeResolveSignature(0u, 0x00000800u);
  const uint32_t sig_color_h = dc::MakeResolveSignature(0u, 0x00000900u);
  const uint32_t sig_color_i = dc::MakeResolveSignature(0u, 0x01000900u);

  W7_3F_CHECK(sig_depth_a == (0x80000000u | 0x00000180u));
  W7_3F_CHECK(sig_depth_b == (0x80000000u | 0x00000280u));
  W7_3F_CHECK(sig_color_a == 0x00000300u);
  W7_3F_CHECK(sig_color_b == 0x00000301u);
  // Bit 31 of copy_dest_info_value MUST be masked off so color never aliases depth.
  W7_3F_CHECK(sig_color_c == 0x00000400u);
  W7_3F_CHECK(sig_color_h != sig_color_i);  // copy_dest_swap [24] differs

  // Direct RecentResolveSigSet unit checks:
  // (1) FIFA 19 color A -> color B (< 16 frames) -> force_reseed = true.
  {
    dc::RecentResolveSigSet s;
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 10u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 11u));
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

  // (3) Forza Horizon steady-state: up to 8 recurring signatures stay warm
  //     every frame with 0 re-seeds/frame.
  {
    dc::RecentResolveSigSet s8;
    const std::array<uint32_t, 8> eight_sigs = {
        sig_depth_a, sig_depth_b, sig_color_a, sig_color_b,
        sig_color_c, sig_color_d, sig_color_e, sig_color_f};
    W7_3F_CHECK(!s8.RecordAndShouldReseed(eight_sigs[0], 1u));
    for (size_t i = 1; i < eight_sigs.size(); ++i) {
      W7_3F_CHECK(s8.RecordAndShouldReseed(eight_sigs[i], 1u));
    }
    for (uint64_t f = 2u; f <= 60u; ++f) {
      for (uint32_t sig : eight_sigs) {
        W7_3F_CHECK(!s8.RecordAndShouldReseed(sig, f));
      }
    }
  }

  // (4) Cross-scene stale gap >= 64 frames on same signature -> force_reseed = true.
  {
    W7_3F_CHECK(dc::kUmaReadbackStaleFrameGap == 64u);
    dc::RecentResolveSigSet s;
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 10u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 73u));   // delta=63
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_a, 137u));   // delta=64
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 138u));  // delta=1

    W7_3F_CHECK(s.RecordAndShouldReseed(sig_depth_a, 139u));
    for (uint64_t f = 140u; f <= 205u; ++f) {
      W7_3F_CHECK(!s.RecordAndShouldReseed(sig_depth_a, f));
    }
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_a, 205u));  // delta=67 >= 64
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 206u));
  }

  // (5) 8-slot LRU eviction: 8 distinct signatures stay hot, 9th evicts LRU!
  {
    dc::RecentResolveSigSet s;
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 1u));  // slot 0: f=1
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_b, 2u));   // slot 1: f=2
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_c, 3u));   // slot 2: f=3
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_d, 4u));   // slot 3: f=4
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_e, 5u));   // slot 4: f=5
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_f, 6u));   // slot 5: f=6
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_g, 7u));   // slot 6: f=7
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_h, 8u));   // slot 7: f=8
    // Touch sig_color_a at frame 9 -> sig_color_b (last_frame=2) is now LRU!
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 9u));
    // 9th distinct signature arrives at frame 10 -> MUST evict sig_color_b (f=2)!
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_i, 10u));
    // All 8 resident signatures (a, c, d, e, f, g, h, i) MUST hit without reseed.
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_a, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_c, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_d, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_e, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_f, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_g, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_h, 11u));
    W7_3F_CHECK(!s.RecordAndShouldReseed(sig_color_i, 11u));
    // Evicted sig_color_b returning at frame 12 MUST miss and force reseed!
    W7_3F_CHECK(s.RecordAndShouldReseed(sig_color_b, 12u));
  }

  // End-to-end UMA IssueCopy() model mirroring RC4 single-call flow.
  struct UmaUnreadModel {
    std::unordered_map<uint64_t, uint64_t> last_write;
    std::unordered_map<uint64_t, dc::RecentResolveSigSet> recent_sigs;
    std::unordered_set<uint64_t> watched_keys;
    uint32_t first_use_count = 0;
    uint32_t sync_copies = 0;
    uint32_t unread_skips = 0;
    uint32_t async_enqueues = 0;
    uint64_t signal_submission = 0;

    enum class Outcome { kSyncCopy, kUnreadSkip, kAsyncEnqueue };

    Outcome Resolve(uint32_t addr, uint32_t len, uint32_t sig, uint64_t frame,
                    uint64_t submission, bool any_page_read,
                    bool readback_resolve_sync = true,
                    uint32_t unread_min_bytes = 256u * 1024u) {
      const uint32_t arm_min_bytes =
          std::min(unread_min_bytes, uint32_t(64u * 1024u));
      const uint64_t key = (uint64_t(addr) << 32) | len;
      const auto lw_it = last_write.find(key);
      const uint64_t prev_write = lw_it != last_write.end() ? lw_it->second : 0;
      const bool force_reseed =
          (len >= unread_min_bytes)
              ? recent_sigs[key].RecordAndShouldReseed(sig, frame)
              : false;
      bool cpu_read_observed = false;
      if (len >= arm_min_bytes) {
        const bool first_watched = watched_keys.insert(key).second;
        cpu_read_observed = any_page_read;
        if (len >= unread_min_bytes && !first_watched && !force_reseed &&
            prev_write && !cpu_read_observed) {
          ++unread_skips;
          last_write[key] = submission;
          return Outcome::kUnreadSkip;
        }
      }
      if (dc::ShouldSyncUmaResolve(false, false, prev_write != 0, force_reseed,
                                   readback_resolve_sync, cpu_read_observed)) {
        if (!prev_write || force_reseed) {
          ++first_use_count;
        }
        ++sync_copies;
        last_write[key] = submission;
        return Outcome::kSyncCopy;
      }
      ++async_enqueues;
      if (cpu_read_observed) {
        signal_submission = std::max(signal_submission, submission);
      }
      last_write[key] = submission;
      return Outcome::kAsyncEnqueue;
    }
  };

  // FIFA 19 (#163) UMA end-to-end:
  // - Depth -> Color A -> Color B transitions force sync re-seed.
  // - All 4 lightmap tiers (4 MB, 1 MB, 256 KB stairs, 64 KB 128x128) arm read
  //   watch and execute synchronous copy once CPU-read with
  //   readback_resolve_sync=true, without inflating rb_uma_first_use.
  // - Unread < 256 KB targets (64 KB & 16 KB, NFS:MW auto-exposure) NEVER
  //   unread-skip and never hold guest signals.
  // - With readback_resolve_sync=false, CPU-read resolves fall back to async
  //   enqueue and still arm signal_submission.
  {
    UmaUnreadModel fifa;
    constexpr uint32_t kScratchAddr = 0x17000000u;
    constexpr uint32_t kScratchLen = 4u * 1024u * 1024u;  // 1024x1024 32bpp

    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_depth_a, 1u, 10u,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.first_use_count == 1u);
    W7_3F_CHECK(fifa.signal_submission == 0u);

    for (uint64_t f = 2u; f <= 20u; ++f) {
      W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_depth_a, f,
                               10u + f, false) ==
                  UmaUnreadModel::Outcome::kUnreadSkip);
    }
    W7_3F_CHECK(fifa.unread_skips == 19u);

    // Depth -> Color A -> Color B + stale gap >= 64 frames all sync-seed,
    // while periodic 33-frame reuse does NOT stale-reseed.
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_a, 21u, 40u,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.first_use_count == 2u);
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 22u, 41u,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.first_use_count == 3u);
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 55u, 59u,
                             false) == UmaUnreadModel::Outcome::kUnreadSkip);
    W7_3F_CHECK(fifa.first_use_count == 3u);
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 119u, 60u,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.first_use_count == 4u);
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 120u, 61u,
                             false) == UmaUnreadModel::Outcome::kUnreadSkip);

    // FIFA 19 consecutive lightmap bakes (#2..#10) on CPU-read scratch buffers
    // across 256 KB (escadarias 0x16625000) and 64 KB (128x128 DXT4_5):
    // bake #1 seeds (!prev_write) & arms read-watch; once CPU reads bake #1
    // (any_page_read=true), bakes #2..#10 ALL take kSyncCopy (never collapsed
    // in async queue!) while first_use_count stays unchanged!
    constexpr uint32_t kStairsAddr = 0x16625000u;
    constexpr uint32_t kStairsLen = 256u * 1024u;
    constexpr uint32_t kSmallLmAddr = 0x16700000u;
    constexpr uint32_t kSmallLmLen = 64u * 1024u;
    uint64_t sub = 70u;

    W7_3F_CHECK(fifa.Resolve(kStairsAddr, kStairsLen, sig_color_a, 40u, sub++,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.Resolve(kSmallLmAddr, kSmallLmLen, sig_color_a, 40u, sub++,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    const uint32_t first_use_before_bakes = fifa.first_use_count;
    for (int bake = 2; bake <= 10; ++bake) {
      W7_3F_CHECK(fifa.Resolve(kStairsAddr, kStairsLen, sig_color_a, 40u, sub++,
                               true) == UmaUnreadModel::Outcome::kSyncCopy);
      W7_3F_CHECK(fifa.Resolve(kSmallLmAddr, kSmallLmLen, sig_color_a, 40u,
                               sub++, true) ==
                  UmaUnreadModel::Outcome::kSyncCopy);
    }
    W7_3F_CHECK(fifa.first_use_count == first_use_before_bakes);
    W7_3F_CHECK(fifa.watched_keys.count(
                    (uint64_t(kSmallLmAddr) << 32) | kSmallLmLen) == 1u);

    // Unread 64 KB target (NFS:MW auto-exposure < 256 KB, any_page_read=false):
    // arms watch, NEVER unread-skipped, takes async enqueue with 0 held signals.
    constexpr uint32_t kNfs64Addr = 0x18000000u;
    constexpr uint32_t kNfs64Len = 64u * 1024u;
    W7_3F_CHECK(fifa.Resolve(kNfs64Addr, kNfs64Len, sig_color_a, 41u, sub++,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.Resolve(kNfs64Addr, kNfs64Len, sig_color_a, 42u, sub++,
                             false) == UmaUnreadModel::Outcome::kAsyncEnqueue);
    W7_3F_CHECK(fifa.signal_submission == 0u);

    // Tiny < 64 KB target (16 KB): read watch NOT armed, never unread-skipped.
    constexpr uint32_t kTinyAddr = 0x18100000u;
    constexpr uint32_t kTinyLen = 16u * 1024u;
    W7_3F_CHECK(fifa.Resolve(kTinyAddr, kTinyLen, sig_color_a, 41u, sub++,
                             false) == UmaUnreadModel::Outcome::kSyncCopy);
    W7_3F_CHECK(fifa.Resolve(kTinyAddr, kTinyLen, sig_color_a, 42u, sub++,
                             false) == UmaUnreadModel::Outcome::kAsyncEnqueue);
    W7_3F_CHECK(fifa.watched_keys.count((uint64_t(kTinyAddr) << 32) |
                                        kTinyLen) == 0u);

    // With readback_resolve_sync=false, CPU-read range falls back to async
    // enqueue and still arms signal_submission for held guest fences.
    const uint64_t async_sub = sub++;
    W7_3F_CHECK(fifa.Resolve(kScratchAddr, kScratchLen, sig_color_b, 43u,
                             async_sub, true,
                             /*readback_resolve_sync=*/false) ==
                UmaUnreadModel::Outcome::kAsyncEnqueue);
    W7_3F_CHECK(fifa.signal_submission == async_sub);
  }

  // Forza Horizon (#65) UMA end-to-end: 8 recurring structural signatures with
  // per-frame varying cubemap slice (0..5) and HDR exp_bias (0..63) -> 8
  // one-time warmup seeds on frame 1, then strictly 0 sync reseeds/frame
  // (uma_first_steady == 0.0/fr)!
  {
    UmaUnreadModel forza;
    constexpr uint32_t kForzaAddr = 0x16000000u;
    constexpr uint32_t kForzaLen = 2u * 1024u * 1024u;
    uint64_t sub = 1u;

    const std::array<std::pair<uint32_t, uint32_t>, 8> base_passes = {{
        {4u, 0x00000180u},
        {5u, 0x00000280u},
        {0u, 0x00000300u},
        {0u, 0x00000301u},
        {2u, 0x00000400u},
        {1u, 0x00000500u},
        {3u, 0x00000600u},
        {0u, 0x01000700u},
    }};

    // Frame 1: initial warmup for each of the 8 distinct structural signatures.
    for (const auto& pass : base_passes) {
      const uint32_t sig = dc::MakeResolveSignature(pass.first, pass.second);
      W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig, 1u, sub++, false) ==
                  UmaUnreadModel::Outcome::kSyncCopy);
    }
    W7_3F_CHECK(forza.first_use_count == 8u);

    // Frames 2..60: every frame mutates cubemap slice [6:4] and HDR exp_bias
    // [21:16] -> 0 sync reseeds/frame (uma_first_steady == 0.0/fr)!
    for (uint64_t f = 2u; f <= 60u; ++f) {
      for (size_t i = 0; i < base_passes.size(); ++i) {
        const uint32_t slice = uint32_t((f + i) % 6u);
        const uint32_t exp_bias = uint32_t((f * 3u + i) & 0x3Fu);
        const uint32_t dest_info =
            base_passes[i].second | (slice << 4) | (exp_bias << 16);
        const uint32_t sig =
            dc::MakeResolveSignature(base_passes[i].first, dest_info);
        W7_3F_CHECK(forza.Resolve(kForzaAddr, kForzaLen, sig, f, sub++,
                                  false) ==
                    UmaUnreadModel::Outcome::kUnreadSkip);
      }
    }
    W7_3F_CHECK(forza.first_use_count == 8u);
    W7_3F_CHECK(forza.sync_copies == 8u);
    W7_3F_CHECK(forza.unread_skips == 59u * 8u);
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

// ============================================================================
// 10. RC5 Part 1: In-pass & direct-host resolves ALWAYS initialize and
//     populate copy_dest_info_out & written_scaled_out (zero stack garbage)
// ============================================================================
void TestInPassAndDirectResolvePopulateCopyDestInfoOut(
    const fs::path& repo_root) {
  const fs::path xe_src =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";
  const std::string vk_cp_cc =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_command_processor.cc");
  const std::string vk_rt_h =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_render_target_cache.h");
  const std::string vk_rt_cc =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_render_target_cache.cc");

  // IssueCopy MUST zero-initialize copy_dest_info and is_scaled on stack.
  {
    const auto issue_copy =
        vk_cp_cc.find("bool VulkanCommandProcessor::IssueCopy()");
    W7_3F_CHECK(issue_copy != std::string::npos);
    const auto resolve_call =
        vk_cp_cc.find("render_target_cache_->Resolve(", issue_copy);
    W7_3F_CHECK(resolve_call != std::string::npos);
    const std::string slice =
        vk_cp_cc.substr(issue_copy, resolve_call - issue_copy);
    W7_3F_CHECK(slice.find("reg::RB_COPY_DEST_INFO copy_dest_info = {};") !=
                std::string::npos);
    W7_3F_CHECK(slice.find("bool is_scaled = false;") != std::string::npos);
  }

  // TryDirectHostResolveCopy accepts written_scaled_out and propagates
  // scaled_buffer_ready.
  W7_3F_CHECK(vk_rt_h.find("bool* written_scaled_out = nullptr);") !=
              std::string::npos);
  {
    const auto direct_pos = vk_rt_cc.find(
        "bool VulkanRenderTargetCache::TryDirectHostResolveCopy(");
    const auto resolve_pos =
        vk_rt_cc.find("bool VulkanRenderTargetCache::Resolve(");
    W7_3F_CHECK(direct_pos != std::string::npos &&
                resolve_pos != std::string::npos && resolve_pos > direct_pos);
    const std::string direct_body =
        vk_rt_cc.substr(direct_pos, resolve_pos - direct_pos);
    W7_3F_CHECK(direct_body.find("*written_scaled_out = scaled_buffer_ready;") !=
                std::string::npos);
  }

  // VulkanRenderTargetCache::Resolve MUST zero-init copy_dest_info_out at entry
  // AND populate both copy_dest_info_out and written_scaled_out right after
  // TryInPassResolveCopy / TryDirectHostResolveCopy before DumpRenderTargets,
  // as well as in the EDRAM-dump fallback path.
  {
    const auto resolve_pos =
        vk_rt_cc.find("bool VulkanRenderTargetCache::Resolve(");
    W7_3F_CHECK(resolve_pos != std::string::npos);
    const auto dump_pos = vk_rt_cc.find("DumpRenderTargets(", resolve_pos);
    W7_3F_CHECK(dump_pos != std::string::npos);
    const auto try_direct_pos =
        vk_rt_cc.find("TryDirectHostResolveCopy(", resolve_pos);
    W7_3F_CHECK(try_direct_pos != std::string::npos &&
                try_direct_pos < dump_pos);

    const std::string entry_slice =
        vk_rt_cc.substr(resolve_pos, try_direct_pos - resolve_pos);
    W7_3F_CHECK(entry_slice.find("*copy_dest_info_out = {};") !=
                std::string::npos);
    W7_3F_CHECK(entry_slice.find("*written_scaled_out = false;") !=
                std::string::npos);

    const std::string fast_path_slice =
        vk_rt_cc.substr(try_direct_pos, dump_pos - try_direct_pos);
    W7_3F_CHECK(fast_path_slice.find("&direct_host_scaled") !=
                std::string::npos);
    W7_3F_CHECK(fast_path_slice.find("*copy_dest_info_out = "
                                     "resolve_info.copy_dest_info;") !=
                std::string::npos);
    W7_3F_CHECK(fast_path_slice.find("*written_scaled_out = "
                                     "direct_host_scaled;") !=
                std::string::npos);

    const auto edram_fallback_dest = vk_rt_cc.find(
        "*copy_dest_info_out = resolve_info.copy_dest_info;", dump_pos);
    W7_3F_CHECK(edram_fallback_dest != std::string::npos);
  }
}

// ============================================================================
// 11. RC5 Part 2: Cross-Alias Physical Read-Watch Protection on POSIX/Android
//     (vA0000000 / vC0000000 / vE0000000 fallback to parent_heap_ on 4 KiB &
//     16 KiB host pages, clean downgrade on read fault, clean unprotect on
//     write fault, disarm before Decommit/Release)
// ============================================================================
void TestCrossAliasPhysicalReadWatchProtection(const fs::path& repo_root) {
  // 1. Direct verification of ComputePhysicalSystemPageSpan across vA/vC/vE
  //    for BOTH 4 KiB and 16 KiB host pages (Android ARM64).
  {
    uint32_t first = 0, last = 0;
    // vA0000000 / vC0000000 (phys_off=0, host_off=0, size=512 MiB) at 4 KiB.
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0x1D592u, 4096u, 12u, 0u, 0x20000000u, 0u, first, last));
    W7_3F_CHECK(first == 0x1D592000u && last == 0x1D592FFFu);
    // vA0000000 / vC0000000 at 16 KiB host pages.
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0x7564u, 16384u, 14u, 0u, 0x20000000u, 0u, first, last));
    W7_3F_CHECK(first == 0x1D590000u && last == 0x1D593FFFu);

    // vE0000000 (phys_off=0x1000, size=0x1FD00000) at 4 KiB (host_off=0).
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0u, 4096u, 12u, 0u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x00001000u && last == 0x00001FFFu);
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0x1D591u, 4096u, 12u, 0u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x1D592000u && last == 0x1D592FFFu);
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0x1FCFFu, 4096u, 12u, 0u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x1FD00000u && last == 0x1FD00FFFu);
    W7_3F_CHECK(!xe::ComputePhysicalSystemPageSpan(
        0x1FD00u, 4096u, 12u, 0u, 0x1FD00000u, 0x1000u, first, last));

    // vE0000000 at 16 KiB host pages (host_off=0x1000): page 0, page 1,
    // interior FIFA 19 lightmap page, and tail page 0x7F40.
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0u, 16384u, 14u, 0x1000u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x00001000u && last == 0x00003FFFu);
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        1u, 16384u, 14u, 0x1000u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x00004000u && last == 0x00007FFFu);
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0x7564u, 16384u, 14u, 0x1000u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x1D590000u && last == 0x1D593FFFu);
    W7_3F_CHECK(xe::ComputePhysicalSystemPageSpan(
        0x7F40u, 16384u, 14u, 0x1000u, 0x1FD00000u, 0x1000u, first, last));
    W7_3F_CHECK(first == 0x1FD00000u && last == 0x1FD00FFFu);
    W7_3F_CHECK(!xe::ComputePhysicalSystemPageSpan(
        0x7F41u, 16384u, 14u, 0x1000u, 0x1FD00000u, 0x1000u, first, last));
  }

  // 2. End-to-end 3-alias POSIX physical heap model (vA, vC, vE + parent_heap):
  //    proves cross-alias arming, read downgrade, concurrent read race,
  //    write unprotect, and Release/Decommit disarm without orphaned PROT_NONE.
  enum class Access : uint8_t { kNoAccess = 0, kReadOnly = 1, kReadWrite = 2 };
  struct AliasView {
    Access local_table = Access::kNoAccess;
    Access host_prot = Access::kReadWrite;  // POSIX MapViews PROT_READ|WRITE
    bool notify_on_invalidation = false;
    bool notify_on_read = false;

    Access ReadWatchAccess(Access parent_committed_access) const {
      return local_table != Access::kNoAccess ? local_table
                                              : parent_committed_access;
    }
    void EnableWriteWatch() {
      if (local_table == Access::kReadWrite && !notify_on_invalidation) {
        notify_on_invalidation = true;
        if (!notify_on_read) {
          host_prot = Access::kReadOnly;
        }
      }
    }
    void EnableReadWatch(Access parent_committed_access) {
      if (!notify_on_read) {
        const Access rw = ReadWatchAccess(parent_committed_access);
        if (rw != Access::kNoAccess) {
          notify_on_read = true;
          host_prot = Access::kNoAccess;
        }
      }
    }
    bool TriggerRead(Access parent_committed_access, uint32_t& read_callbacks) {
      if (!notify_on_read) {
        return ReadWatchAccess(parent_committed_access) != Access::kNoAccess;
      }
      ++read_callbacks;
      const Access guest = ReadWatchAccess(parent_committed_access);
      if (guest == Access::kNoAccess) {
        host_prot = Access::kNoAccess;
      } else if (notify_on_invalidation) {
        host_prot = Access::kReadOnly;
      } else {
        host_prot = guest;
      }
      notify_on_read = false;
      return true;
    }
    bool TriggerWrite(Access parent_committed_access,
                      uint32_t& inval_callbacks) {
      if (!notify_on_invalidation && !notify_on_read) {
        return ReadWatchAccess(parent_committed_access) == Access::kReadWrite;
      }
      ++inval_callbacks;
      const Access access = notify_on_read
                                ? ReadWatchAccess(parent_committed_access)
                                : local_table;
      if (access == Access::kReadWrite) {
        host_prot = Access::kReadWrite;
      }
      notify_on_invalidation = false;
      notify_on_read = false;
      return true;
    }
    void DisarmReadWatch() {
      if (!notify_on_read) {
        return;
      }
      notify_on_read = false;
      if (notify_on_invalidation) {
        host_prot = Access::kReadOnly;
      } else {
        host_prot = local_table != Access::kNoAccess ? local_table
                                                     : Access::kReadWrite;
      }
    }
  };

  // Allocate physical range in vE0000000 only (vA & vC page_table_ stay empty).
  Access parent_access = Access::kReadWrite;
  AliasView vA, vC, vE;
  vE.local_table = Access::kReadWrite;
  uint32_t read_cbs = 0;
  uint32_t inval_cbs = 0;

  // Hot write-watch path MUST touch ONLY owner vE (0 mprotect on vA / vC!).
  vA.EnableWriteWatch();
  vC.EnableWriteWatch();
  vE.EnableWriteWatch();
  W7_3F_CHECK(!vA.notify_on_invalidation && vA.host_prot == Access::kReadWrite);
  W7_3F_CHECK(!vC.notify_on_invalidation && vC.host_prot == Access::kReadWrite);
  W7_3F_CHECK(vE.notify_on_invalidation && vE.host_prot == Access::kReadOnly);

  // Read-watch arming MUST protect ALL THREE aliases to kNoAccess.
  vA.EnableReadWatch(parent_access);
  vC.EnableReadWatch(parent_access);
  vE.EnableReadWatch(parent_access);
  W7_3F_CHECK(vA.notify_on_read && vA.host_prot == Access::kNoAccess);
  W7_3F_CHECK(vC.notify_on_read && vC.host_prot == Access::kNoAccess);
  W7_3F_CHECK(vE.notify_on_read && vE.host_prot == Access::kNoAccess);

  // Cross-alias CPU read on vA0000000 (FIFA 19 cached read of vE buffer!):
  // MUST trigger read callback and downgrade cleanly to kReadWrite.
  W7_3F_CHECK(vA.TriggerRead(parent_access, read_cbs));
  W7_3F_CHECK(read_cbs == 1u);
  W7_3F_CHECK(!vA.notify_on_read && vA.host_prot == Access::kReadWrite);
  // Concurrent second thread racing on vA after watch cleared MUST retry (true).
  W7_3F_CHECK(vA.TriggerRead(parent_access, read_cbs));
  W7_3F_CHECK(read_cbs == 1u);

  // Cross-alias CPU write on vC0000000: MUST fire invalidation and unprotect to
  // kReadWrite cleanly (zero infinite SIGSEGV!).
  W7_3F_CHECK(vC.TriggerWrite(parent_access, inval_cbs));
  W7_3F_CHECK(inval_cbs == 1u);
  W7_3F_CHECK(!vC.notify_on_read && vC.host_prot == Access::kReadWrite);
  // Concurrent write race on vC MUST retry (true).
  W7_3F_CHECK(vC.TriggerWrite(parent_access, inval_cbs));
  W7_3F_CHECK(inval_cbs == 1u);

  // Re-arm all three, then Release/Decommit vE: DisarmPhysicalReadWatches runs
  // BEFORE clearing parent_access so vA/vC return to kReadWrite and vE returns
  // to kReadOnly (write-watch preserved until TriggerCallbacks) — ZERO orphaned
  // kNoAccess pages on any alias!
  vA.EnableReadWatch(parent_access);
  vC.EnableReadWatch(parent_access);
  vE.EnableReadWatch(parent_access);
  vA.DisarmReadWatch();
  vC.DisarmReadWatch();
  vE.DisarmReadWatch();
  parent_access = Access::kNoAccess;
  W7_3F_CHECK(!vA.notify_on_read && vA.host_prot == Access::kReadWrite);
  W7_3F_CHECK(!vC.notify_on_read && vC.host_prot == Access::kReadWrite);
  W7_3F_CHECK(!vE.notify_on_read && vE.host_prot == Access::kReadOnly);
  // Uncommitted address with no watch MUST report unhandled (false).
  W7_3F_CHECK(!vA.TriggerRead(parent_access, read_cbs));
  W7_3F_CHECK(!vA.TriggerWrite(parent_access, inval_cbs));

  // 3. Source contracts on memory.h and memory.cc.
  const fs::path xe_src =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";
  const std::string mem_h = ReadSourceText(xe_src / "memory.h");
  const std::string mem_cc = ReadSourceText(xe_src / "memory.cc");

  W7_3F_CHECK(mem_h.find("QueryRangeMaxAccessLocked(") != std::string::npos);
  W7_3F_CHECK(mem_h.find("SystemPageReadWatchGuestAccess(") !=
              std::string::npos);
  W7_3F_CHECK(mem_h.find("void DisarmReadWatches(") != std::string::npos);
  W7_3F_CHECK(mem_h.find("void DisarmPhysicalReadWatches(") !=
              std::string::npos);
  W7_3F_CHECK(mem_cc.find("void Memory::DisarmPhysicalReadWatches(") !=
              std::string::npos);
  W7_3F_CHECK(mem_cc.find("void PhysicalHeap::DisarmReadWatches(") !=
              std::string::npos);
  // Decommit and Release MUST disarm physical read watches BEFORE calling
  // parent_heap_->Decommit / parent_heap_->Release.
  {
    const auto dec_pos = mem_cc.find("bool PhysicalHeap::Decommit(");
    const auto rel_pos = mem_cc.find("bool PhysicalHeap::Release(");
    const auto prot_pos = mem_cc.find("bool PhysicalHeap::Protect(");
    W7_3F_CHECK(dec_pos != std::string::npos && rel_pos != std::string::npos &&
                prot_pos != std::string::npos);
    const std::string dec_body = mem_cc.substr(dec_pos, rel_pos - dec_pos);
    const auto dec_disarm = dec_body.find("DisarmPhysicalReadWatches(");
    const auto dec_parent = dec_body.find("parent_heap_->Decommit(");
    W7_3F_CHECK(dec_disarm != std::string::npos &&
                dec_parent != std::string::npos && dec_disarm < dec_parent);

    const std::string rel_body = mem_cc.substr(rel_pos, prot_pos - rel_pos);
    const auto rel_disarm = rel_body.find("DisarmPhysicalReadWatches(");
    const auto rel_parent = rel_body.find("parent_heap_->Release(");
    W7_3F_CHECK(rel_disarm != std::string::npos &&
                rel_parent != std::string::npos && rel_disarm < rel_parent);
  }
  // EnableAccessCallbacksInner, TriggerCallbacks, and ResetWriteWatches MUST
  // use SystemPageReadWatchGuestAccess on read-watch paths.
  W7_3F_CHECK(mem_cc.find("SystemPageReadWatchGuestAccess(i)") !=
              std::string::npos);
  W7_3F_CHECK(mem_cc.find("SystemPageReadWatchGuestAccess(system_page_first)") !=
              std::string::npos);
}

// ============================================================================
// 12. RC5 Part 3: Aspect-Scoped & Re-Armable CPU-Read Sync (UmaReadWatchState)
//     - FIFA 19 4 MB color baking stays 100% synced across 11x 20-frame cycles
//     - FIFA 19 depth gameplay reuse stays 0.0/fr cpu_read_sync (UNREAD_SKIP)
//     - Same-aspect loading->gameplay reuse demotes cleanly after 120 + 32 fr
//     - PendingUmaReadbackQueue preserves aspect across async drains
// ============================================================================
void TestAspectScopedCpuReadAndProbeDemotion(const fs::path& repo_root) {
  namespace dc = xe::gpu::draw_cuts;

  W7_3F_CHECK(dc::kUmaCpuReadProbeIntervalFrames == 120u);
  W7_3F_CHECK(dc::kUmaCpuReadProbeGraceFrames == 32u);

  // PendingUmaReadbackQueue preserves `aspect` and PeekAspect() across coalescing
  // and DrainCompleted().
  {
    dc::PendingUmaReadbackQueue q(8u);
    constexpr uint64_t kKey = 0x1D59200000400000ull;
    W7_3F_CHECK(q.PeekAspect(kKey, 0u) == 0u);
    q.EnqueueOrUpdate(kKey, 0x1D592000u, 4194304u, 10u, /*aspect=*/1u);
    W7_3F_CHECK(q.PeekAspect(kKey, 0u) == 1u);
    // Same submission update overwrites aspect to latest recorded resolve.
    q.EnqueueOrUpdate(kKey, 0x1D592000u, 4194304u, 10u, /*aspect=*/0u);
    W7_3F_CHECK(q.PeekAspect(kKey, 1u) == 0u);
    uint8_t drained_aspect = 0xFFu;
    W7_3F_CHECK(q.DrainCompleted(10u, [&](const dc::PendingUmaReadbackQueue::Entry& e) {
      drained_aspect = e.aspect;
    }) == 1u);
    W7_3F_CHECK(drained_aspect == 0u);
  }

  // Scenario A: FIFA 19 Stamford Bridge 11x 20-frame lightmap baking cycles
  // + Arena->Gameplay->Stamford Bridge->Gameplay transitions on 0x1D592000.
  {
    dc::UmaReadWatchState rw{};
    bool raw_page_read = false;
    bool watch_armed = true;
    uint32_t rearm_count = 0;

    auto cpu_reads_buffer = [&]() {
      if (watch_armed) {
        watch_armed = false;
        raw_page_read = true;
      }
    };

    auto step_resolve = [&](uint8_t aspect, uint64_t frame,
                            bool force_reseed) -> bool {
      const auto dec =
          dc::EvaluateUmaReadWatch(rw, aspect, raw_page_read, frame, true);
      if (dec.clear_and_rearm) {
        raw_page_read = false;
        watch_armed = true;
        ++rearm_count;
      }
      const bool copied = force_reseed || dec.cpu_read_observed;
      if (copied) {
        // Updated ONLY when bytes are actually copied (never on UNREAD_SKIP!).
        rw.last_copied_aspect = aspect;
      }
      return copied;
    };

    // Arena baking at fr=1931: color seeded, CPU reads color -> bit 0 credited.
    W7_3F_CHECK(step_resolve(0u, 1931u, /*force_reseed=*/true));
    cpu_reads_buffer();
    W7_3F_CHECK(step_resolve(0u, 1932u, false));
    W7_3F_CHECK((rw.cpu_read_aspects & 1u) != 0u);
    W7_3F_CHECK((rw.cpu_read_aspects & 2u) == 0u);

    // Arm a probe right before Arena finishes (fr=2052 = 1932 + 120) so we
    // also exercise the cross-aspect probe-pending transition!
    W7_3F_CHECK(step_resolve(0u, 2052u, false));
    W7_3F_CHECK(rw.probe_active);

    // Arena gameplay (fr=2059..3864): depth reuse every frame -> depth is
    // synced ONLY on initial force_reseed (2059), then 0 cpu_read_syncs!
    W7_3F_CHECK(step_resolve(1u, 2059u, /*force_reseed=*/true));
    W7_3F_CHECK(rw.last_copied_aspect == 1u);
    uint32_t arena_depth_copies = 0;
    for (uint64_t f = 2060u; f <= 3864u; ++f) {
      if (step_resolve(1u, f, false)) {
        ++arena_depth_copies;
      }
    }
    W7_3F_CHECK(arena_depth_copies == 0u);

    // Stamford Bridge 11x 20-frame cycles (fr=3865..4084):
    // Days 1..15 color (CPU reads after Day 15), Days 16..20 depth.
    // ALL 11/11 Day-15 color resolves MUST sync copy (4/4 Pitch + 7/7 Stands)!
    uint32_t day15_synced = 0;
    uint32_t baking_depth_cpu_syncs = 0;
    for (uint32_t cycle = 0u; cycle < 11u; ++cycle) {
      const uint64_t base_f = 3865u + uint64_t(cycle) * 20u;
      for (uint32_t day = 0u; day < 15u; ++day) {
        const bool synced =
            step_resolve(0u, base_f + day, /*force_reseed=*/(cycle == 0u && day == 0u));
        W7_3F_CHECK(synced);
        if (day == 14u) {
          ++day15_synced;
          cpu_reads_buffer();
        }
      }
      for (uint32_t day = 15u; day < 20u; ++day) {
        if (step_resolve(1u, base_f + day, false)) {
          ++baking_depth_cpu_syncs;
        }
      }
    }
    W7_3F_CHECK(day15_synced == 11u);
    W7_3F_CHECK(baking_depth_cpu_syncs == 0u);

    // Match gameplay (fr=6700..8220, 1,521 frames of GPU-only depth shadow
    // resolves on the exact same 4 MB buffer): STRICTLY 0 cpu_read_syncs!
    uint32_t gameplay_cpu_syncs = 0;
    for (uint64_t f = 6700u; f <= 8220u; ++f) {
      const auto dec =
          dc::EvaluateUmaReadWatch(rw, 1u, raw_page_read, f, true);
      if (dec.clear_and_rearm) {
        raw_page_read = false;
        watch_armed = true;
      }
      if (dec.cpu_read_observed) {
        ++gameplay_cpu_syncs;
      }
    }
    W7_3F_CHECK(gameplay_cpu_syncs == 0u);
    W7_3F_CHECK(rearm_count > 0u);
  }

  // Scenario B: Same-aspect loading -> gameplay reuse (color CPU-read during
  // loading, then GPU-only color every frame in gameplay): MUST demote cleanly
  // after 120 + 32 = 152 frames and immediately re-promote if CPU reads again!
  {
    dc::UmaReadWatchState rw{};
    rw.last_copied_aspect = 0u;
    bool raw_page_read = true;   // CPU read color on frame 100
    bool watch_armed = false;

    // Frame 100: first credit anchors probe_rearm_frame = 100.
    auto dec = dc::EvaluateUmaReadWatch(rw, 0u, raw_page_read, 100u, true);
    W7_3F_CHECK(dec.cpu_read_observed && !dec.clear_and_rearm);
    W7_3F_CHECK(rw.probe_rearm_frame == 100u && !rw.probe_active);

    // Frames 101..219: raw_page_read is still sticky true, MUST NOT reset
    // probe_rearm_frame!
    for (uint64_t f = 101u; f <= 219u; ++f) {
      dec = dc::EvaluateUmaReadWatch(rw, 0u, raw_page_read, f, true);
      W7_3F_CHECK(dec.cpu_read_observed && !dec.clear_and_rearm);
      W7_3F_CHECK(!rw.probe_active);
    }

    // Frame 220 (100 + 120): periodic probe arms (clear_and_rearm = true)!
    dec = dc::EvaluateUmaReadWatch(rw, 0u, raw_page_read, 220u, true);
    W7_3F_CHECK(dec.cpu_read_observed && dec.clear_and_rearm);
    W7_3F_CHECK(rw.probe_active && rw.probe_rearm_frame == 220u);
    raw_page_read = false;
    watch_armed = true;

    // Frames 221..251 (grace window 1..31 frames, no CPU reads): stays synced.
    for (uint64_t f = 221u; f <= 251u; ++f) {
      dec = dc::EvaluateUmaReadWatch(rw, 0u, raw_page_read, f, true);
      W7_3F_CHECK(dec.cpu_read_observed && !dec.clear_and_rearm);
      W7_3F_CHECK(rw.probe_active);
    }

    // Frame 252 (220 + 32): grace window expires -> demotes back to UNREAD_SKIP!
    dec = dc::EvaluateUmaReadWatch(rw, 0u, raw_page_read, 252u, true);
    W7_3F_CHECK(!dec.cpu_read_observed && !dec.clear_and_rearm);
    W7_3F_CHECK((rw.cpu_read_aspects & 1u) == 0u && !rw.probe_active);
    W7_3F_CHECK(watch_armed);

    // If CPU reads the buffer again later (e.g. next loading screen at fr=400),
    // watch is still armed -> immediately re-promotes back to cpu_read_observed!
    raw_page_read = true;
    watch_armed = false;
    dec = dc::EvaluateUmaReadWatch(rw, 0u, raw_page_read, 400u, true);
    W7_3F_CHECK(dec.cpu_read_observed && !dec.clear_and_rearm);
    W7_3F_CHECK((rw.cpu_read_aspects & 1u) != 0u);
  }

  // Source contracts for Part 3.
  const fs::path xe_src =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";
  const std::string rw_inc =
      ReadSourceText(xe_src / "gpu/command_processor_resolve_readwatch.inc");
  const std::string vk_cp_h =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_command_processor.h");
  const std::string vk_cp_cc =
      ReadSourceText(xe_src / "gpu/vulkan/vulkan_command_processor.cc");

  W7_3F_CHECK(rw_inc.find("void ClearResolvePagesRead(") != std::string::npos);
  W7_3F_CHECK(rw_inc.find("fetch_and(") != std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("struct UmaReadWatchState") != std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uma_readback_read_watch_state_") !=
              std::string::npos);
  W7_3F_CHECK(vk_cp_h.find("uint8_t aspect = 0;") != std::string::npos);
  // Both XSAV Restore and ShutdownContext MUST clear uma_readback_read_watch_state_.
  {
    const auto first_clear =
        vk_cp_cc.find("uma_readback_read_watch_state_.clear();");
    W7_3F_CHECK(first_clear != std::string::npos);
    W7_3F_CHECK(vk_cp_cc.find("uma_readback_read_watch_state_.clear();",
                              first_clear + 1) != std::string::npos);
  }
  W7_3F_CHECK(vk_cp_cc.find("uma_readback_read_watch_state_.erase(evicted_key);") !=
              std::string::npos);
  // DrainCompletedUmaReadbacks, sync copy, and prior-resolve copy MUST update
  // last_copied_aspect.
  {
    const std::string pat = "last_copied_aspect =";
    const auto p1 = vk_cp_cc.find(pat);
    W7_3F_CHECK(p1 != std::string::npos);
    const auto p2 = vk_cp_cc.find(pat, p1 + 1);
    W7_3F_CHECK(p2 != std::string::npos);
    const auto p3 = vk_cp_cc.find(pat, p2 + 1);
    W7_3F_CHECK(p3 != std::string::npos);
  }
}

// ============================================================================
// 13. RC5 Part 4: Forza Horizon < 256 KB force_reseed Gating & Stale Gap = 64u
//     - 36 round-robin 16 KB tiles updated every 23 frames -> 0 force_reseed
//     - Periodic 32-33 frame >= 256 KB target -> 0 stale_gap reseeds under 64u
//     - Genuine >= 64 frame cross-scene reuse on >= 256 KB -> force_reseed=true
//     - 64 KB target still arms read-watch (uma_arm_min_bytes) and syncs on CPU
//       read without unread-skipping or force_reseed
// ============================================================================
void TestForzaSmallTargetReseedGatingAndStaleGap64() {
  namespace dc = xe::gpu::draw_cuts;
  W7_3F_CHECK(dc::kUmaReadbackStaleFrameGap == 64u);

  constexpr uint32_t kUmaUnreadMinBytes = 256u * 1024u;
  constexpr uint32_t kUmaArmMinBytes =
      std::min(kUmaUnreadMinBytes, uint32_t(64u * 1024u));
  W7_3F_CHECK(kUmaArmMinBytes == 64u * 1024u);

  std::unordered_map<uint64_t, dc::RecentResolveSigSet> recent_sigs;
  std::unordered_map<uint64_t, uint64_t> last_write;
  uint32_t steady_small_reseeds = 0;
  uint32_t steady_large_reseeds = 0;
  uint32_t steady_large_unread_skips = 0;

  const uint32_t sig_color = dc::MakeResolveSignature(0u, 0x00000302u);
  const uint32_t sig_alt = dc::MakeResolveSignature(0u, 0x00000402u);

  auto eval_uma = [&](uint32_t addr, uint32_t len, uint32_t sig, uint64_t frame,
                      bool mapped_sync_readback, bool cpu_read_observed) {
    const uint64_t key = (uint64_t(addr) << 32) | len;
    const bool prev_write = last_write.count(key) != 0u;
    const bool force_reseed =
        (mapped_sync_readback || len >= kUmaUnreadMinBytes)
            ? recent_sigs[key].RecordAndShouldReseed(sig, frame)
            : false;
    last_write[key] = frame;
    const bool unread_skip = !mapped_sync_readback &&
                             len >= kUmaUnreadMinBytes && !force_reseed &&
                             prev_write && !cpu_read_observed;
    return std::pair<bool, bool>{force_reseed, unread_skip};
  };

  // Seed 36 round-robin 16 KB tiles + one 3,680 KB target (0x1C4E1000) on fr=1.
  for (uint32_t t = 0u; t < 36u; ++t) {
    const auto r =
        eval_uma(0x15EB3000u + t * 0x4000u, 16u * 1024u, sig_color, 1u, false, false);
    W7_3F_CHECK(!r.first && !r.second);
  }
  {
    const auto r = eval_uma(0x1C4E1000u, 3680u * 1024u, sig_color, 1u, false, false);
    W7_3F_CHECK(!r.first && !r.second);
  }

  // Steady gameplay (frames 2..500):
  // - Each of the 36 16 KB tiles updates every 23 frames (alternating sigs too)
  //   -> STRICTLY 0 force_reseed!
  // - 3,680 KB target updates every 32-33 frames -> STRICTLY 0 force_reseed and
  //   100% UNREAD_SKIP!
  uint64_t next_large_frame = 33u;
  uint32_t large_step = 0u;
  for (uint64_t f = 2u; f <= 500u; ++f) {
    for (uint32_t t = 0u; t < 36u; ++t) {
      if ((f - 1u) % 23u == (t % 23u)) {
        const uint32_t sig = ((f + t) & 1u) ? sig_color : sig_alt;
        const auto r = eval_uma(0x15EB3000u + t * 0x4000u, 16u * 1024u, sig, f,
                                false, false);
        if (r.first) {
          ++steady_small_reseeds;
        }
        W7_3F_CHECK(!r.second);  // < 256 KB NEVER unread-skipped
      }
    }
    if (f == next_large_frame) {
      const auto r =
          eval_uma(0x1C4E1000u, 3680u * 1024u, sig_color, f, false, false);
      if (r.first) {
        ++steady_large_reseeds;
      }
      if (r.second) {
        ++steady_large_unread_skips;
      }
      next_large_frame += (large_step++ & 1u) ? 32u : 33u;
    }
  }
  W7_3F_CHECK(steady_small_reseeds == 0u);
  W7_3F_CHECK(steady_large_reseeds == 0u);
  W7_3F_CHECK(steady_large_unread_skips >= 14u);

  // Genuine >= 64 frame cross-scene reuse on 3,680 KB target MUST still reseed!
  {
    const auto r =
        eval_uma(0x1C4E1000u, 3680u * 1024u, sig_color, 600u, false, false);
    W7_3F_CHECK(r.first && !r.second);
  }

  // mapped_sync_readback = true (kFast / kAll fallback) MUST still evaluate
  // RecordAndShouldReseed even for < 256 KB targets!
  {
    const auto r1 =
        eval_uma(0x16000000u, 16u * 1024u, sig_color, 10u, true, false);
    W7_3F_CHECK(!r1.first);
    const auto r2 =
        eval_uma(0x16000000u, 16u * 1024u, sig_alt, 11u, true, false);
    W7_3F_CHECK(r2.first);
  }

  // 64 KB lightmap target (>= uma_arm_min_bytes, < uma_unread_min_bytes):
  // never force_reseed and never unread_skip, yet qualifies for arming & sync
  // on CPU read!
  {
    constexpr uint32_t kLm64Len = 64u * 1024u;
    W7_3F_CHECK(kLm64Len >= kUmaArmMinBytes && kLm64Len < kUmaUnreadMinBytes);
    const auto r1 = eval_uma(0x16700000u, kLm64Len, sig_color, 10u, false, false);
    const auto r2 = eval_uma(0x16700000u, kLm64Len, sig_alt, 100u, false, true);
    W7_3F_CHECK(!r1.first && !r1.second);
    W7_3F_CHECK(!r2.first && !r2.second);
    W7_3F_CHECK(dc::ShouldSyncUmaResolve(false, false, true, false, true, true));
  }
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path repo_root = ResolveRepoRoot(argc, argv);
  TestPhysicalReadWatchBitmap();
  TestClampSystemPageRangeAvoidingReadWatch();
  TestResolveReadWatchRearmAfterCpuWrite();
  TestPendingUmaReadbackQueue();
  TestCrossTrackSharedPageWatchRefcountWiring();
  TestShouldSyncUmaResolve();
  TestDepthToColorTransitionAndStaleFrameGap();
  TestHeldGuestSignalWaitsForPendingUmaReadbackDrain();
  TestBoundedWaitColdShadowPipeline();
  TestInPassAndDirectResolvePopulateCopyDestInfoOut(repo_root);
  TestCrossAliasPhysicalReadWatchProtection(repo_root);
  TestAspectScopedCpuReadAndProbeDemotion(repo_root);
  TestForzaSmallTargetReseedGatingAndStaleGap64();
  TestSourceContracts(repo_root);
  std::printf("wave7_onda3f_readback_fix_test: PASS\n");
  return 0;
}
