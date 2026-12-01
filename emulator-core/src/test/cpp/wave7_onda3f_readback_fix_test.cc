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
  const std::string rw_inc =
      ReadSourceText(xe_src / "gpu/command_processor_resolve_readwatch.inc");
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
}

}  // namespace

int main(int argc, char** argv) {
  TestPhysicalReadWatchBitmap();
  TestClampSystemPageRangeAvoidingReadWatch();
  TestResolveReadWatchRearmAfterCpuWrite();
  TestPendingUmaReadbackQueue();
  TestCrossTrackSharedPageWatchRefcountWiring();
  TestSourceContracts(ResolveRepoRoot(argc, argv));
  std::printf("wave7_onda3f_readback_fix_test: PASS\n");
  return 0;
}
