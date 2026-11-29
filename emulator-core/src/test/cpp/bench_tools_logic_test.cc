// Host unit tests for xendroid-bench pure C++20 core logic:
// 1. HLE Census aggregation (including >1024 slot capacity) & CLOCK-OFF / STALLED
// 2. AudioSanityTracker RMS, silence duration, clipping, NaN safety
// 3. PadScript parser (S, SPEC:Nms, hold/release, wait, nested loop, path jail)
// 4. GPU TraceBench ABBA scheduling, bootstrap 95% CI, early stop, lock-free watchdog

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "xe_audio_sanity.h"
#include "xe_gpu_bench_logic.h"
#include "xe_hle_census_logic.h"
#include "xe_live_bench_logic.h"
#include "xe_pad_script_parser.h"

#define XENIA_GPU_SHARED_MEMORY_PURE_LOGIC_ONLY
#include "xenia/gpu/shared_memory.h"
#include "xenia/gpu/page_watch_refcount.h"
#include "xenia/gpu/pm4_ib_cache.h"
#define XENIA_GPU_DRAW_CUTS_PURE_LOGIC_ONLY
#include "xenia/gpu/vulkan/vulkan_command_processor.h"
#include "xenia/gpu/vulkan/vulkan_descriptor_buffer.h"

namespace {

void TestHleCensusLogic() {
  uint64_t cur[4] = {10, 500, 120, 0};
  uint64_t last[4] = {10, 100, 20, 0};
  xendroid::HleClockDelta healthy{10000, 10050, 9980, 10000};
  auto sum = xendroid::SummarizeHleCensusWindow(cur, last, 4, healthy, 2);
  assert(sum.total_calls == 500);
  assert(sum.active_exports == 2);
  assert(!sum.clock_off);
  assert(!sum.stalled);
  assert(sum.top_entries.size() == 2);
  assert(sum.top_entries[0].slot == 1 && sum.top_entries[0].delta_calls == 400);
  assert(sum.top_entries[1].slot == 2 && sum.top_entries[1].delta_calls == 100);

  // Stalled + CLOCK-OFF case: no new calls for 10s, guest tick frozen at 0 ms.
  xendroid::HleClockDelta frozen{10000, 10000, 0, 10000};
  auto bad = xendroid::SummarizeHleCensusWindow(cur, last, 4, frozen, 2);
  assert(bad.total_calls == 0);
  assert(bad.stalled);
  assert(bad.clock_off);

  // Large slot table (> 2876 exports across xboxkrnl + xam + xbdm).
  std::vector<uint64_t> large_cur(3200, 0);
  std::vector<uint64_t> large_last(3200, 0);
  large_cur[2950] = 77;
  large_cur[3100] = 99;
  auto big = xendroid::SummarizeHleCensusWindow(large_cur.data(),
                                                large_last.data(), 3200,
                                                healthy, 4);
  assert(big.total_calls == 176);
  assert(big.top_entries[0].slot == 3100);
}

void TestAudioSanityTracker() {
  xendroid::AudioSanityTracker tracker;
  std::vector<float> tone(480 * 2, 0.5f);  // 10 ms at 48 kHz
  tracker.Observe(tone.data(), 480, 48000);
  auto snap1 = tracker.SnapshotAndReset();
  assert(std::fabs(snap1.rms - 0.5f) < 1e-4f);
  assert(std::fabs(snap1.peak - 0.5f) < 1e-4f);
  assert(snap1.silence_ms == 0);
  assert(snap1.clipped_samples == 0);

  // Sustained silence + 1 NaN + 2 clipped samples test
  std::vector<float> silent(4800 * 2, 0.0f);  // 100 ms
  tracker.Observe(silent.data(), 4800, 48000);
  tracker.Observe(silent.data(), 4800, 48000);
  auto snap2 = tracker.SnapshotAndReset();
  assert(snap2.rms < 1e-5f);
  assert(snap2.silence_ms == 200);

  float edge[4] = {1.0f, -1.05f, NAN, 0.25f};
  tracker.Observe(edge, 2, 48000);
  auto snap3 = tracker.SnapshotAndReset();
  assert(snap3.clipped_samples == 2);
  assert(snap3.nan_samples == 1);
}

void TestPadScriptParser() {
  const char* script = R"(# Forza Horizon autonomous test
wait title 4D5309C9 180
START:4
idle 30
wait draws>=1500 90
loop 2
  S 5 1000 0.50 0.00 0.00 0.00 0.00 0.90
  A+DPAD_DOWN:150ms # inline comment
endloop
hold RT=1.0
release RT=1.0
release all
mark race ready checkpoint
end
)";
  std::vector<xendroid::PadScriptCommand> cmds;
  xendroid::PadScriptCommand err;
  assert(xendroid::ParsePadScriptText(script, cmds, err));
  assert(cmds.size() == 13);
  assert(cmds[0].op == xendroid::PadScriptOp::kWaitTitle);
  assert(cmds[0].n == 0x4D5309C9);
  assert(cmds[3].op == xendroid::PadScriptOp::kWaitDrawsAtLeast);
  assert(cmds[3].n == 1500);
  assert(cmds[5].op == xendroid::PadScriptOp::kSet);
  assert(cmds[5].input.buttons == 0x1000);
  assert(cmds[6].op == xendroid::PadScriptOp::kPress);
  assert(cmds[6].ms);
  assert(cmds[6].n == 150);
  assert(cmds[7].op == xendroid::PadScriptOp::kEndLoop);
  assert(cmds[7].n == 4);
  assert(cmds[11].op == xendroid::PadScriptOp::kMark);
  assert(cmds[11].text == "race ready checkpoint");

  // Invalid unclosed loop, zero hold, zero timeout, and NaN axes must fail.
  assert(!xendroid::ParsePadScriptText("loop 2\nA\n", cmds, err));
  assert(err.line == 1);
  assert(!xendroid::ParsePadScriptText("A:0ms\n", cmds, err));
  assert(!xendroid::ParsePadScriptText("wait title 4D5309C9 0\n", cmds, err));
  assert(!xendroid::ParsePadScriptText("hold LX=nan\n", cmds, err));

  // Path jail checks under storage_root.
  const std::filesystem::path root = "/sdcard/Android/data/xendroid/files";
  std::filesystem::path resolved;
  assert(xendroid::pad_detail::ResolvePadScriptPathUnderRoot(
      root, "scripts/menu.pad", resolved));
  assert(!xendroid::pad_detail::ResolvePadScriptPathUnderRoot(
      root, "../escape.pad", resolved));
  assert(!xendroid::pad_detail::ResolvePadScriptPathUnderRoot(
      root, "/etc/passwd", resolved));
  assert(!xendroid::pad_detail::ResolvePadScriptPathUnderRoot(
      root, "", resolved));

  // Live pulse nonce stripping & overlapping button refcounting.
  assert(xendroid::StripPadLiveNonce("A:150#3") == "A:150");
  assert(xendroid::StripPadLiveNonce("START:120") == "START:120");
  assert(xendroid::StripPadLiveNonce("B#0") == "B");

  xendroid::PadLiveButtonRefAccumulator refs;
  assert(refs.Add(0x0010) == 0x0010);
  assert(refs.Add(0x1010) == 0x1010);
  assert(refs.Remove(0x1010) == 0x0010);  // START stays held across overlap
  assert(refs.Remove(0x0010) == 0x0000);
  assert(refs.Remove(0x0010) == 0x0000);  // underflow guard
}

void TestGpuBenchLogic() {
  auto arms = xendroid::ParseBenchArmsSpec(
      "base:vulkan_direct_host_resolve=false,foo=0;opt:vulkan_direct_host_resolve=true,foo=1");
  assert(arms.size() == 2);
  assert(arms[0].name == "base");
  assert(arms[0].overrides.size() == 2);
  assert(arms[1].name == "opt");
  assert(arms[1].overrides[0].value == "true");

  auto sched = xendroid::BuildAbbaSchedule(2, 2);
  assert((sched == std::vector<size_t>{0, 1, 1, 0, 0, 1, 1, 0}));

  std::vector<double> deltas = {-2.5, -2.6, -2.4, -2.55, -2.45, -2.5};
  auto ci = xendroid::ComputeBootstrapCI(deltas);
  assert(ci.excludes_zero);
  assert(ci.median < -2.3);
  assert(xendroid::ShouldStopBenchEarly(ci, 4, 0.15));

  xendroid::BenchWatchdogConfig cfg;
  cfg.expect_ms = 20.0;
  cfg.slow_multiplier = 1.6;
  cfg.slow_streak_limit = 3;
  cfg.hang_ns = 4'000'000'000ULL;
  cfg.warmup_hang_ns = 60'000'000'000ULL;

  // Hang detection: warmup allows 10s, timed run aborts at 5s.
  assert(xendroid::EvaluateWatchdogHang(10'000'000'000LL, 1, true, cfg) ==
         xendroid::BenchWatchdogVerdict::kOk);
  assert(xendroid::EvaluateWatchdogHang(5'000'000'000LL, 1, false, cfg) ==
         xendroid::BenchWatchdogVerdict::kHangAbort);

  // Slow streak detection: 3 consecutive > 32 ms frames trigger kSlowAbort.
  uint32_t streak = 0;
  assert(xendroid::EvaluateWatchdogLoopWall(35.0, streak, cfg) ==
         xendroid::BenchWatchdogVerdict::kOk);
  assert(xendroid::EvaluateWatchdogLoopWall(36.0, streak, cfg) ==
         xendroid::BenchWatchdogVerdict::kOk);
  assert(xendroid::EvaluateWatchdogLoopWall(38.0, streak, cfg) ==
         xendroid::BenchWatchdogVerdict::kSlowAbort);
}

void TestPadRecordLogic() {
  // Deadzone, rounding step (25 milli), and full-range snap.
  const auto rest =
      xendroid::QuantizePadSample(0, 1200, -1200, 500, -500, 5, 6);
  assert(rest.buttons == 0);
  for (int i = 0; i < 6; ++i) {
    assert(rest.axes_milli[i] == 0);
  }
  const auto active = xendroid::QuantizePadSample(0x1001, 32700, -32700, 16384,
                                                  -16384, 254, 128);
  assert(active.buttons == 0x1001);
  assert(active.axes_milli[0] == 1000);
  assert(active.axes_milli[1] == -1000);
  assert(active.axes_milli[2] == 500);
  assert(active.axes_milli[3] == -500);
  assert(active.axes_milli[4] == 1000);
  assert(active.axes_milli[5] == 500);
  assert(active != rest);

  // Round-trip emitted lines through ParsePadScriptText.
  std::string script = "# Recorded by XenDroid pad_record\n";
  script += "wait title 4D5309C9 60\n";
  script += xendroid::FormatPadSetLine(0, rest) + "\n";
  script += xendroid::FormatPadSetLine(42, active) + "\n";
  script += xendroid::FormatPadSetLine(18, rest) + "\n";
  script += "release all\n";
  script += "end\n";

  std::vector<xendroid::PadScriptCommand> cmds;
  xendroid::PadScriptCommand err;
  assert(xendroid::ParsePadScriptText(script, cmds, err));
  assert(cmds.size() == 6);
  assert(cmds[0].op == xendroid::PadScriptOp::kWaitTitle);
  assert(cmds[0].n == 0x4D5309C9);
  assert(cmds[2].op == xendroid::PadScriptOp::kSet);
  assert(cmds[2].n == 42);
  assert(cmds[2].input.buttons == 0x1001);
  assert(std::fabs(cmds[2].values[0] - 1.0f) < 0.01f);
  assert(std::fabs(cmds[2].values[1] + 1.0f) < 0.01f);
  assert(std::fabs(cmds[2].values[4] - 1.0f) < 0.01f);
  assert(std::fabs(cmds[2].values[5] - 0.5f) < 0.01f);
  assert(cmds[4].op == xendroid::PadScriptOp::kReleaseAll);
  assert(cmds[5].op == xendroid::PadScriptOp::kEnd);
}

void TestLiveBenchAndXsavLogic() {
  // 1-frame live polling vs 30-frame default polling.
  assert(xendroid::ParseLiveBenchFlag("1"));
  assert(xendroid::ParseLiveBenchFlag("true"));
  assert(!xendroid::ParseLiveBenchFlag("0"));
  assert(!xendroid::ParseLiveBenchFlag(""));
  assert(xendroid::ComputeDebugPollInterval(false) == 30);
  assert(xendroid::ComputeDebugPollInterval(true) == 1);

  // Live ABBA marker parsing (colon and KV forms, with and without nonce).
  auto m1 = xendroid::ParseLiveBenchMarkSpec("opt:3:begin#ab12");
  assert(m1.valid && m1.arm == "opt" && m1.block == 3 && m1.phase == "begin" &&
         m1.nonce == "ab12");
  auto m2 = xendroid::ParseLiveBenchMarkSpec("arm=base,block=0,phase=end");
  assert(m2.valid && m2.arm == "base" && m2.block == 0 && m2.phase == "end");
  assert(!xendroid::ParseLiveBenchMarkSpec("broken_marker").valid);

  const std::string line =
      xendroid::FormatLiveBenchMarker("begin", "opt", 2, 105, 4600, 2910);
  assert(line ==
         "XDROID-BENCH-LIVE: phase=begin arm=opt block=2 tick=105 frame=4600 "
         "draws=2910");

  // Checkpoint-relative PadScript tick clock resets to 0 on XSAV restore.
  xendroid::CheckpointRelativeTickClock tick_clock;
  assert(tick_clock.RelativeTick(500) == 500);
  tick_clock.ResetOrigin(4595);
  assert(tick_clock.RelativeTick(4595) == 0);
  assert(tick_clock.RelativeTick(4600) == 5);
  assert(tick_clock.RelativeTick(4500) == 0);

  // XSAV command parsing and path traversal jail.
  auto c_sm = xendroid::ParseXsavCommandSpec("save_mem#n1");
  assert(c_sm.valid && c_sm.kind == xendroid::XsavCommandKind::kSaveMem &&
         c_sm.nonce == "n1");
  auto c_rm = xendroid::ParseXsavCommandSpec("restore_mem#n2");
  assert(c_rm.valid && c_rm.kind == xendroid::XsavCommandKind::kRestoreMem);
  auto c_sf = xendroid::ParseXsavCommandSpec("save_file:gta4/entry.xsav#7");
  assert(c_sf.valid && c_sf.kind == xendroid::XsavCommandKind::kSaveFile &&
         c_sf.path == "gta4/entry.xsav");
  auto c_rf = xendroid::ParseXsavCommandSpec("restore_file:gta4/entry.xsav");
  assert(c_rf.valid && c_rf.kind == xendroid::XsavCommandKind::kRestoreFile);
  auto c_ps = xendroid::ParseXsavCommandSpec("pause#p1");
  assert(c_ps.valid && c_ps.kind == xendroid::XsavCommandKind::kPause &&
         c_ps.nonce == "p1");
  auto c_rs = xendroid::ParseXsavCommandSpec("resume#r1");
  assert(c_rs.valid && c_rs.kind == xendroid::XsavCommandKind::kResume &&
         c_rs.nonce == "r1");
  assert(!xendroid::ParseXsavCommandSpec("save_file:").valid);
  assert(!xendroid::ParseXsavCommandSpec("bogus").valid);

  const std::filesystem::path root = "/sdcard/Android/data/xendroid/files";
  std::filesystem::path resolved;
  assert(xendroid::ResolveSafeXsavPath(root, "gta4/entry.xsav", resolved));
  assert(!xendroid::ResolveSafeXsavPath(root, "../secret.xsav", resolved));
  assert(!xendroid::ResolveSafeXsavPath(root, "/etc/passwd", resolved));
  assert(!xendroid::ResolveSafeXsavPath(root, "", resolved));
}

void TestWave7Onda3Xsav20xRestoreInvariants() {
  constexpr uint32_t kBufferSizeLog2 = 29;  // 512 MiB
  constexpr uint32_t kBufferSize = uint32_t(1) << kBufferSizeLog2;
  constexpr uint32_t kHostPageLog2 = 14;    // 16 KiB (4x 4 KiB subpages)
  constexpr int kRestoreCycles = 20;

  // 1. SubpageTracker + GpuWriteSeqLog + XXH3 reload skip invalidation over 20x
  // consecutive restores.
  xe::gpu::SubpageTracker subpage_tracker;
  assert(subpage_tracker.Initialize(kBufferSizeLog2, kHostPageLog2));
  xe::gpu::GpuWriteSeqLog write_seq_log;
  std::vector<std::pair<uint32_t, uint32_t>> dirty_ranges;
  std::vector<std::pair<uint32_t, uint32_t>> upload_ranges;
  std::vector<uint32_t> newly_full;

  for (int cycle = 0; cycle < kRestoreCycles; ++cycle) {
    const uint32_t addr = 0x00100000u + uint32_t(cycle) * 0x4000u;
    const uint32_t len = 0x4000u;
    const uint32_t sp_base = addr >> 12;
    const uint64_t pre_restore_seq = write_seq_log.seq();

    subpage_tracker.MarkRangeValid(addr, len, true);
    subpage_tracker.SetSubpageUploadHash(sp_base, 0xCAFEBABE00000000ULL + cycle);
    assert(subpage_tracker.IsRangeValid(addr, len));
    assert(subpage_tracker.IsRangeGpuWritten(addr, len));

    // Pre-restore: XXH3 reload skip is eligible when hashes are present and no
    // GPU invalidation happened since load.
    xe::gpu::TextureReloadSkipPolicyInput skip_in;
    skip_in.cvar_enabled = true;
    skip_in.ever_loaded = true;
    skip_in.base_outdated = true;
    skip_in.has_base_hash = true;
    skip_in.base_size = 65536;
    skip_in.max_bytes = 2 * 1024 * 1024;
    assert(xe::gpu::CanAttemptUnchangedTextureReloadSkip(skip_in));

    // Simulate SharedMemory::InvalidateAllPages() +
    // TextureCache::InvalidateAllTextureHashesAndData() on XSAV Restore.
    subpage_tracker.InvalidateAll();
    write_seq_log.RecordWrite(0, kBufferSize);

    assert(!subpage_tracker.IsRangeValid(addr, len));
    assert(!subpage_tracker.IsRangeGpuWritten(addr, len));
    // Monotonic RecordWrite(0, kBufferSize) must always flag any pre-restore
    // load_gpu_write_seq_ (including seq == 0 on cycle 0!).
    assert(write_seq_log.DidWriteRangeSince(addr, len, pre_restore_seq));
    assert(write_seq_log.DidWriteRangeSince(0x00001000u, 0x1000u, 0));

    // Upload hash bit must be cleared so FilterUnchangedDirtySubpages never
    // skips re-uploading post-restore guest RAM bytes even with matching hash.
    subpage_tracker.CollectDirtySubpageRanges(addr, len, dirty_ranges);
    assert(!dirty_ranges.empty());
    subpage_tracker.FilterUnchangedDirtySubpages(
        dirty_ranges,
        [cycle](uint32_t /*sp*/, uint64_t& out_hash) {
          out_hash = 0xCAFEBABE00000000ULL + cycle;
          return true;
        },
        upload_ranges, newly_full);
    assert(!upload_ranges.empty());
    assert(newly_full.empty());

    // After TextureCache::InvalidateAllTextureHashesAndData():
    skip_in.has_base_hash = false;
    skip_in.gpu_invalidated_since_load = true;
    assert(!xe::gpu::CanAttemptUnchangedTextureReloadSkip(skip_in));
  }

  // 2. SharedPageWatchRefcount + Pm4IndirectBufferCache + ShaderLoadWatchCache:
  // prove 0 leaked page watch refcounts across 20x restores.
  xe::gpu::SharedPageWatchRefcount shared_watch_refs;
  xe::gpu::pm4_ib::Pm4IndirectBufferCache pm4_ib_cache(&shared_watch_refs);
  xe::gpu::draw_cuts::ShaderLoadWatchCache<int> shader_watch_cache(
      &shared_watch_refs);
  int dummy_shader = 42;

  for (int cycle = 0; cycle < kRestoreCycles; ++cycle) {
    const uint32_t shared_addr = 0x01000000u + uint32_t(cycle) * 0x2000u;
    const uint32_t shader_only_addr = 0x02000000u + uint32_t(cycle) * 0x2000u;
    const uint32_t shared_page = shared_addr >> 12;
    const uint32_t shader_only_page = shader_only_addr >> 12;

    xe::gpu::pm4_ib::IbWatchSnapshot ib_snap;
    assert(pm4_ib_cache.BeginArmAndSnapshot(shared_addr, 64, ib_snap));
    auto compiled =
        std::make_shared<xe::gpu::pm4_ib::CompiledIndirectBuffer>();
    compiled->phys_address = shared_addr;
    compiled->dword_count = 64;
    assert(pm4_ib_cache.CommitIfUnchanged(shared_addr, 64, ib_snap, compiled));

    xe::gpu::draw_cuts::ShaderWatchSnapshot sh_snap1;
    assert(shader_watch_cache.BeginArmAndSnapshot(shared_addr, 64, sh_snap1));
    assert(shader_watch_cache.CommitIfUnchanged(0, shared_addr, 64, sh_snap1,
                                                &dummy_shader));
    xe::gpu::draw_cuts::ShaderWatchSnapshot sh_snap2;
    assert(
        shader_watch_cache.BeginArmAndSnapshot(shader_only_addr, 64, sh_snap2));
    assert(shader_watch_cache.CommitIfUnchanged(
        1, shader_only_addr, 64, sh_snap2, &dummy_shader));

    assert(shared_watch_refs.RefCount(xe::gpu::PageWatchOwner::kPm4Ib,
                                      shared_page) == 1);
    assert(shared_watch_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                      shared_page) == 1);
    assert(shared_watch_refs.IsPageArmedAny(shared_page));
    assert(shared_watch_refs.IsPageArmedAny(shader_only_page));

    // Simulate Restore: CommandProcessor::InvalidatePm4IbCache() +
    // pipeline_cache_->InvalidateShaderLoadWatchCache().
    pm4_ib_cache.InvalidateAll();
    shader_watch_cache.InvalidateAll();

    assert(shared_watch_refs.RefCount(xe::gpu::PageWatchOwner::kPm4Ib,
                                      shared_page) == 0);
    assert(shared_watch_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                      shared_page) == 0);
    assert(shared_watch_refs.RefCount(xe::gpu::PageWatchOwner::kShader,
                                      shader_only_page) == 0);
    assert(!shared_watch_refs.IsPageArmedAny(shared_page));
    assert(!shared_watch_refs.IsPageArmedAny(shader_only_page));
    assert(pm4_ib_cache.Lookup(shared_addr, 64) == nullptr);
    assert(shader_watch_cache.Lookup(0, shared_addr, 64) == nullptr);
  }

  // 3. DescriptorBufferRing (Buffer 0 with reserved Set 0 prefix + Buffer 1
  // sampler ring): prove 0 headroom leaks and Set 0 prefix preservation across
  // 20x FlushClearCachesNow() resets.
  xe::gpu::vulkan::DescriptorBufferRing res_ring;
  xe::gpu::vulkan::DescriptorBufferRing smp_ring;
  assert(res_ring.Initialize(65536, 256, 256));
  assert(smp_ring.Initialize(65536, 256, 0));
  const uint64_t expected_res_free = res_ring.FreeBytes();
  const uint64_t expected_smp_free = smp_ring.FreeBytes();

  for (int cycle = 0; cycle < kRestoreCycles; ++cycle) {
    const uint64_t sub = uint64_t(cycle * 3 + 1);
    uint64_t off0 = 0, off1 = 0, smp_off = 0;
    assert(res_ring.Allocate(sub, 512, off0));
    assert(off0 == 256);  // Immutable Set 0 at [0, 256) never overwritten.
    res_ring.SealSubmission(sub);
    assert(res_ring.Allocate(sub + 1, 1024, off1));
    assert(off1 >= 768);
    assert(smp_ring.Allocate(sub + 1, 2048, smp_off));
    assert(smp_off == 0);

    // Mid-frame Restore -> FlushClearCachesNow() -> ring.Reset().
    res_ring.Reset();
    smp_ring.Reset();
    assert(res_ring.initialized());
    assert(res_ring.reserved_prefix() == 256);
    assert(res_ring.UsedBytes() == 0);
    assert(res_ring.FreeBytes() == expected_res_free);
    assert(res_ring.OldestPendingSubmission() == 0);
    assert(smp_ring.initialized());
    assert(smp_ring.UsedBytes() == 0);
    assert(smp_ring.FreeBytes() == expected_smp_free);
    assert(smp_ring.OldestPendingSubmission() == 0);
  }

  // 4. PendingUmaReadbackQueue (#163): Save drains all completed entries,
  // Restore drops pending entries cleanly across 20x cycles.
  xe::gpu::draw_cuts::PendingUmaReadbackQueue uma_queue;
  for (int cycle = 0; cycle < kRestoreCycles; ++cycle) {
    const uint64_t sub = uint64_t(cycle * 2 + 1);
    const uint64_t key1 = (uint64_t(0x03000000u) << 32) | 0x8000u;
    const uint64_t key2 = (uint64_t(0x03100000u) << 32) | 0x4000u;
    uma_queue.EnqueueOrUpdate(key1, 0x03000000u, 0x8000u, sub);
    uma_queue.EnqueueOrUpdate(key2, 0x03100000u, 0x4000u, sub);
    assert(uma_queue.size() == 2);

    // Save: AwaitAllQueueOperationsCompletion() + DrainCompletedUmaReadbacks().
    size_t copied = 0;
    const size_t drained = uma_queue.DrainCompleted(
        sub, [&copied](const auto& /*e*/) { ++copied; });
    assert(drained == 2 && copied == 2);
    assert(uma_queue.empty());

    // Mid-frame pending entry discarded on Restore -> Clear().
    uma_queue.EnqueueOrUpdate(key1, 0x03000000u, 0x8000u, sub + 1);
    assert(uma_queue.size() == 1);
    uma_queue.Clear();
    assert(uma_queue.empty());
    assert(uma_queue.DrainCompleted(sub + 10, [](const auto&) {}) == 0);
  }
}

void TestXsavEdramScalePolicy() {
  const auto native = xendroid::EvaluateXsavEdramScalePolicy(1, 1);
  assert(native.supported);
  assert(native.reject_reason == nullptr);

  const auto scaled_2x = xendroid::EvaluateXsavEdramScalePolicy(2, 2);
  assert(!scaled_2x.supported);
  assert(scaled_2x.reject_reason != nullptr);

  const auto scaled_asym = xendroid::EvaluateXsavEdramScalePolicy(2, 1);
  assert(!scaled_asym.supported);
  assert(scaled_asym.reject_reason != nullptr);

  const auto scaled_y = xendroid::EvaluateXsavEdramScalePolicy(1, 3);
  assert(!scaled_y.supported);
  assert(scaled_y.reject_reason != nullptr);

  const auto invalid_zero = xendroid::EvaluateXsavEdramScalePolicy(0, 1);
  assert(!invalid_zero.supported);
  assert(invalid_zero.reject_reason != nullptr);
}

void TestFrameStatsResetAfterPauseAndRestore() {
  constexpr uint64_t kFrameNs = 33'333'333ull;  // 30 FPS
  constexpr uint64_t kPauseNs = 22'031'100'000ull;  // 22.031s thermal cool pause

  xendroid::GpuFrameWindowAccumulator gpu_acc;
  xendroid::VkFrameSyncWindowTracker vk_acc;
  uint64_t t = 1'000'000'000ull;

  // 1. Steady-state execution: 2 consecutive 1-second windows stay aligned and
  // preserve exact 33.33 ms avg/max without bias.
  int gpu_reports = 0;
  int vk_reports = 0;
  xendroid::FrameStatsWindowSample last_gpu{};
  uint64_t last_vk_frames = 0;
  for (int i = 0; i < 65; ++i) {
    const auto g = gpu_acc.OnSwap(t);
    uint64_t vf = 0;
    const bool v = vk_acc.OnSwap(t, vf);
    assert(g.emitted == v);
    if (g.emitted) {
      ++gpu_reports;
      ++vk_reports;
      last_gpu = g;
      last_vk_frames = vf;
      assert(g.frames == vf);
      assert(std::fabs(g.interval_avg_ms - 33.333333) < 0.01);
      assert(std::fabs(g.interval_max_ms - 33.333333) < 0.01);
      assert(g.long_intervals[0] == 0 && g.long_intervals[1] == 0 &&
             g.long_intervals[2] == 0);
    }
    t += kFrameNs;
  }
  assert(gpu_reports == 2 && vk_reports == 2);
  // Steady-state 2nd window has interval_samples == frames (identical to
  // pre-change normal execution).
  assert(last_gpu.interval_samples == last_gpu.frames);
  assert(last_vk_frames == last_gpu.frames);

  // 2. Run 10 frames mid-window, pause for 22.031 seconds, resume with reset.
  for (int i = 0; i < 10; ++i) {
    gpu_acc.OnSwap(t);
    uint64_t vf = 0;
    vk_acc.OnSwap(t, vf);
    t += kFrameNs;
  }
  t += kPauseNs;
  gpu_acc.ResetAfterResume();
  vk_acc.ResetAfterResume();

  // First post-resume swap re-anchors both windows simultaneously without
  // emitting a poisoned 22031.1ms report.
  const auto first_g = gpu_acc.OnSwap(t);
  uint64_t first_vf = 0;
  const bool first_v = vk_acc.OnSwap(t, first_vf);
  assert(!first_g.emitted && !first_v);
  t += kFrameNs;

  // Next ~30 frames complete the 1st post-resume window: aligned GpuFrame and
  // VkFrameSync, zero pause leakage, unbiased 33.33 ms avg & max.
  int post_gpu_reports = 0;
  int post_vk_reports = 0;
  for (int i = 0; i < 35; ++i) {
    const auto g = gpu_acc.OnSwap(t);
    uint64_t vf = 0;
    const bool v = vk_acc.OnSwap(t, vf);
    assert(g.emitted == v);
    if (g.emitted) {
      ++post_gpu_reports;
      ++post_vk_reports;
      assert(g.frames == vf);
      assert(g.interval_samples == g.frames - 1);
      assert(std::fabs(g.interval_avg_ms - 33.333333) < 0.01);
      assert(std::fabs(g.interval_max_ms - 33.333333) < 0.01);
      assert(g.long_intervals[0] == 0 && g.long_intervals[1] == 0 &&
             g.long_intervals[2] == 0);
    }
    t += kFrameNs;
  }
  assert(post_gpu_reports == 1 && post_vk_reports == 1);
}

void TestDeterministicCapturePauseOnMarkAndFramedPause() {
  // 1. LiveBenchMarkSpec pause_on_mark (colon 4th token and KV forms).
  auto m_colon =
      xendroid::ParseLiveBenchMarkSpec("opt:2:restore_begin:pause#n42");
  assert(m_colon.valid && m_colon.arm == "opt" && m_colon.block == 2 &&
         m_colon.phase == "restore_begin" && m_colon.pause_on_mark &&
         m_colon.nonce == "n42");
  auto m_kv = xendroid::ParseLiveBenchMarkSpec(
      "arm=base,block=0,phase=end,pause_on_mark=1#n99");
  assert(m_kv.valid && m_kv.arm == "base" && m_kv.block == 0 &&
         m_kv.phase == "end" && m_kv.pause_on_mark && m_kv.nonce == "n99");
  auto m_no = xendroid::ParseLiveBenchMarkSpec("opt:2:restore_begin#n42");
  assert(m_no.valid && !m_no.pause_on_mark);
  // Reject bogus 4th token.
  assert(!xendroid::ParseLiveBenchMarkSpec("opt:2:begin:bogus#n1").valid);

  // 2. XsavCommandSpec pause@<frame> and pause@+<delta>.
  auto p_abs = xendroid::ParseXsavCommandSpec("pause@4596#a1");
  assert(p_abs.valid && p_abs.kind == xendroid::XsavCommandKind::kPause &&
         p_abs.has_frame_target && !p_abs.relative_frame &&
         p_abs.entry_frame == 4596 && p_abs.nonce == "a1");
  assert(!xendroid::ShouldTriggerFramedPause(p_abs, 4595, 100));
  assert(xendroid::ShouldTriggerFramedPause(p_abs, 4596, 100));

  auto p_rel = xendroid::ParseXsavCommandSpec("pause@+300#r300");
  assert(p_rel.valid && p_rel.kind == xendroid::XsavCommandKind::kPause &&
         p_rel.has_frame_target && p_rel.relative_frame &&
         p_rel.entry_frame == 300 && p_rel.nonce == "r300");
  assert(!xendroid::ShouldTriggerFramedPause(p_rel, 9999, 299));
  assert(xendroid::ShouldTriggerFramedPause(p_rel, 1, 300));

  assert(!xendroid::ParseXsavCommandSpec("pause@").valid);
  assert(!xendroid::ParseXsavCommandSpec("pause@+").valid);
  assert(!xendroid::ParseXsavCommandSpec("pause@abc").valid);
  assert(xendroid::FormatImmediatePauseCommand("n1") == "pause#n1");
  assert(xendroid::FormatImmediatePauseCommand("") == "pause");
  assert(xendroid::FormatMarkPauseNonce("ab12") == "mark_ab12");
  assert(xendroid::FormatMarkPauseNonce("") == "mark");

  // 3. FramedPauseGate: holds until exact tick 300, dispatches original string
  // ONCE (so Emulator::XsavWorkerLoop dedup matches while paused), then clears
  // on non-framed command (resume / restore_mem).
  xendroid::FramedPauseGate gate;
  auto d1 = gate.Evaluate("pause@+300#e1", 4895, 299);
  assert(!d1.dispatch);
  auto d2 = gate.Evaluate("pause@+300#e1", 4896, 300);
  assert(d2.dispatch && d2.command == "pause@+300#e1");
  // Subsequent polls while property still holds "pause@+300#e1" must NOT
  // re-dispatch.
  auto d3 = gate.Evaluate("pause@+300#e1", 4897, 301);
  assert(!d3.dispatch);
  // New command passes through and resets gate.
  auto d4 = gate.Evaluate("resume#r2", 4897, 301);
  assert(d4.dispatch && d4.command == "resume#r2");
  // Next block's framed pause with new nonce arms cleanly.
  auto d5 = gate.Evaluate("pause@+300#e2", 4600, 1);
  assert(!d5.dispatch);
  auto d6 = gate.Evaluate("pause@+300#e2", 4899, 300);
  assert(d6.dispatch && d6.command == "pause@+300#e2");

  // 4. ShouldReleaseMarkPause: holds while latched and active, wakes on change,
  // pending Pause()/Shutdown() fn, worker stop, or timeout.
  assert(!xendroid::ShouldReleaseMarkPause("opt:0:restore_begin:pause#n1",
                                           "opt:0:restore_begin:pause#n1",
                                           false, true, 120));
  assert(xendroid::ShouldReleaseMarkPause("opt:0:restore_begin:pause#n1", "",
                                          false, true, 120));
  assert(xendroid::ShouldReleaseMarkPause("opt:0:restore_begin:pause#n1",
                                          "opt:0:restore_begin:pause#n1", true,
                                          true, 10));
  assert(xendroid::ShouldReleaseMarkPause("opt:0:restore_begin:pause#n1",
                                          "opt:0:restore_begin:pause#n1", false,
                                          false, 10));
  assert(xendroid::ShouldReleaseMarkPause("opt:0:restore_begin:pause#n1",
                                          "opt:0:restore_begin:pause#n1", false,
                                          true, 15000));
}

void TestFrameStatsResetEpochGuard() {
  constexpr uint64_t kFrameNs = 33'333'333ull;  // 30 FPS
  constexpr uint64_t kExecNs = 12'000'000ull;   // 12 ms exec
  constexpr uint64_t kSwapNs = 2'000'000ull;    // 2 ms swap
  constexpr uint64_t kPauseNs = 3'000'000'000ull;  // 3.0 s screencap pause

  xendroid::GpuFrameWindowAccumulator acc;
  assert(acc.reset_epoch == 0);
  uint64_t t = 1'000'000'000ull;

  // 1. Normal frame before pause: matching epoch records both swap & exec.
  {
    const uint64_t exec_begin = t;
    const uint64_t exec_epoch = acc.reset_epoch;
    const uint64_t swap_begin = t + (kExecNs - kSwapNs);
    const uint64_t swap_epoch = acc.reset_epoch;
    const uint64_t end_ns = t + kExecNs;
    const auto s = acc.OnSwapGuarded(swap_begin, end_ns, swap_epoch);
    assert(!s.emitted);
    assert(acc.RecordExecDuration(exec_begin, end_ns, exec_epoch));
    assert(acc.frames == 1);
    assert(acc.swap_ns == kSwapNs);
    assert(acc.exec_ns == kExecNs);
  }
  t += kFrameNs;

  // 2. Pause + ResetAfterResume() inside IssueSwap(): begin_ns captured BEFORE
  // reset MUST be discarded by frame_stats_reset_epoch so neither swap_ns nor
  // exec_ns accumulates the 3.0 s parked wall-clock time.
  {
    const uint64_t exec_begin = t;
    const uint64_t exec_epoch = acc.reset_epoch;
    const uint64_t swap_begin = t + (kExecNs - kSwapNs);
    const uint64_t swap_epoch = acc.reset_epoch;

    t += kPauseNs;
    acc.ResetAfterResume();
    assert(acc.reset_epoch == 1);
    assert(acc.frames == 0 && acc.swap_ns == 0 && acc.exec_ns == 0);

    const uint64_t after_pause_ns = t + kExecNs;
    const auto discarded_swap =
        acc.OnSwapGuarded(swap_begin, after_pause_ns, swap_epoch);
    assert(!discarded_swap.emitted);
    assert(!acc.RecordExecDuration(exec_begin, after_pause_ns, exec_epoch));
    assert(acc.frames == 0);
    assert(acc.swap_ns == 0);
    assert(acc.exec_ns == 0);
    assert(acc.last_swap_ns == 0 && acc.last_report_ns == 0);
  }
  t += kFrameNs;

  // 3. Post-resume normal frames with matching epoch=1 emit an unbiased first
  // GpuFrame bucket (no 50-65 ms spike!).
  int emitted_count = 0;
  for (int i = 0; i < 35; ++i) {
    const uint64_t exec_begin = t;
    const uint64_t exec_epoch = acc.reset_epoch;
    const uint64_t swap_begin = t + (kExecNs - kSwapNs);
    const uint64_t swap_epoch = acc.reset_epoch;
    const uint64_t end_ns = t + kExecNs;
    assert(acc.RecordExecDuration(exec_begin, end_ns, exec_epoch));
    const auto s = acc.OnSwapGuarded(swap_begin, end_ns, swap_epoch);
    if (s.emitted) {
      ++emitted_count;
      assert(acc.reset_epoch == 1);
      assert(std::fabs(s.interval_avg_ms - 33.333333) < 0.01);
      assert(std::fabs(s.interval_max_ms - 33.333333) < 0.01);
      assert(std::fabs(s.swap_avg_ms - 2.0) < 0.01);
      assert(std::fabs(s.exec_avg_ms - 12.0) < 0.01);
      assert(s.long_intervals[0] == 0 && s.long_intervals[1] == 0 &&
             s.long_intervals[2] == 0);
    }
    t += kFrameNs;
  }
  assert(emitted_count == 1);
}

void TestMarkPauseYieldGate() {
  xendroid::MarkPauseYieldGate gate;
  static_assert(xendroid::MarkPauseYieldGate::kDefaultTimeoutNs ==
                2'000'000'000ULL);

  // 1. Unarmed fast path: 1 atomic load, zero clock callback invocations.
  uint32_t clock_reads = 0;
  auto counting_clock = [&](uint64_t fake_now) {
    return [&clock_reads, fake_now]() noexcept {
      ++clock_reads;
      return fake_now;
    };
  };
  assert(!gate.IsArmedFast());
  assert(gate.deadline_ns() == 0ULL);
  assert(!gate.ShouldYield(counting_clock(1'000'000'000ULL)));
  assert(clock_reads == 0u);

  // 2. Request arms gate; stays active before deadline.
  gate.Request(1'000'000'000ULL, 2'000'000'000ULL);
  assert(gate.IsArmedFast());
  assert(gate.deadline_ns() == 3'000'000'000ULL);
  assert(gate.ShouldYield(counting_clock(1'000'000'000ULL)));
  assert(clock_reads == 1u);
  assert(gate.ShouldYieldAt(2'999'999'999ULL));
  assert(gate.IsArmedFast());

  // 3. Explicit Clear() immediately disarms back to fast path.
  gate.Clear();
  assert(!gate.IsArmedFast());
  assert(gate.deadline_ns() == 0ULL);
  assert(!gate.ShouldYield(counting_clock(1'500'000'000ULL)));
  assert(clock_reads == 1u);

  // 4. Failsafe timeout expiration auto-clears the gate.
  gate.Request(5'000'000'000ULL, 2'000'000'000ULL);
  assert(gate.ShouldYieldAt(6'999'999'999ULL));
  assert(!gate.ShouldYieldAt(7'000'000'000ULL));
  assert(!gate.IsArmedFast());
  assert(gate.deadline_ns() == 0ULL);
  // Subsequent checks take the 0-clock-read fast path again.
  assert(!gate.ShouldYield(counting_clock(7'500'000'000ULL)));
  assert(clock_reads == 1u);

  // 5. Boundary cases: zero timestamp + zero timeout, and UINT64_MAX saturation.
  gate.Request(0ULL, 0ULL);
  assert(gate.IsArmedFast());
  assert(gate.ShouldYieldAt(0ULL));
  assert(!gate.ShouldYieldAt(1ULL));
  assert(!gate.IsArmedFast());

  const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 10ULL;
  gate.Request(near_max, 2'000'000'000ULL);
  assert(gate.deadline_ns() == std::numeric_limits<uint64_t>::max());
  assert(gate.ShouldYieldAt(std::numeric_limits<uint64_t>::max() - 1ULL));
  assert(!gate.ShouldYieldAt(std::numeric_limits<uint64_t>::max()));
  assert(!gate.IsArmedFast());
}

}  // namespace

int main() {
  TestHleCensusLogic();
  TestAudioSanityTracker();
  TestPadScriptParser();
  TestPadRecordLogic();
  TestGpuBenchLogic();
  TestLiveBenchAndXsavLogic();
  TestWave7Onda3Xsav20xRestoreInvariants();
  TestXsavEdramScalePolicy();
  TestFrameStatsResetAfterPauseAndRestore();
  TestDeterministicCapturePauseOnMarkAndFramedPause();
  TestFrameStatsResetEpochGuard();
  TestMarkPauseYieldGate();
  std::printf("bench_tools_logic_test: ok\n");
  return 0;
}
