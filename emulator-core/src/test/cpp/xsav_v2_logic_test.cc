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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "third_party/lz4/lz4.h"
#include "xenia/base/byte_stream.h"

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

  XSAV_CHECK(restore_fn.find("kSecProc") != std::string::npos);
  XSAV_CHECK(restore_fn.find("kSecEnd") != std::string::npos);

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
  TestSourceContracts(fs::path(argv[1]));
  std::printf("xsav_v2_logic_test: ok\n");
  return 0;
}
