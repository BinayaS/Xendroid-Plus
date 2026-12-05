#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenia/gpu/vulkan/vulkan_driver_quirks.h"

namespace {

#define HOTFIX_CHECK(cond)                                                 \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "HOTFIX_032 check failed (%s:%d): %s\n",       \
                   __FILE__, __LINE__, #cond);                             \
      std::abort();                                                        \
    }                                                                      \
  } while (false)

using xe::gpu::vulkan::IsNonTurnipMobileTiler;
using xe::gpu::vulkan::IsSamsungXclipseProprietary;
using xe::gpu::vulkan::kVendorIdArm;
using xe::gpu::vulkan::kVendorIdSamsung;
using xe::gpu::vulkan::kVkDriverIdArmProprietary;
using xe::gpu::vulkan::kVkDriverIdMesaPanvk;
using xe::gpu::vulkan::kVkDriverIdMesaRadv;
using xe::gpu::vulkan::kVkDriverIdMesaTurnip;
using xe::gpu::vulkan::kVkDriverIdSamsungProprietary;

void TestSamsungXclipseDetection() {
  // Samsung proprietary driver on Xclipse 940 (#81).
  HOTFIX_CHECK(IsSamsungXclipseProprietary(kVkDriverIdSamsungProprietary,
                                           kVendorIdSamsung,
                                           "Samsung Xclipse 940"));

  // Open-source Mesa RADV on Xclipse 940 keeps Samsung's vendorID (0x144D)
  // and must never be forced through Samsung's proprietary transcode (#81).
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(
      kVkDriverIdMesaRadv, kVendorIdSamsung,
      "AMD Radeon Graphics (RADV MAGELLAN CARL)"));
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(kVkDriverIdMesaRadv,
                                            kVendorIdSamsung, "Xclipse RADV"));

  // Other non-Samsung known drivers with vendorID 0 or other vendorIDs.
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(kVkDriverIdMesaTurnip, 0x5143,
                                            "Turnip Adreno 740"));
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(kVkDriverIdArmProprietary,
                                            kVendorIdArm, "Mali-G77 MC9"));
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(kVkDriverIdMesaPanvk, kVendorIdArm,
                                            "Mali-G77 MC9"));

  // Unknown driverID (0) falls back to vendorID / deviceName heuristics.
  HOTFIX_CHECK(IsSamsungXclipseProprietary(0, kVendorIdSamsung, "Samsung GPU"));
  HOTFIX_CHECK(IsSamsungXclipseProprietary(0, 0x1002, "Samsung Xclipse 920"));
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(0, 0x5143, "Adreno (TM) 740"));
  HOTFIX_CHECK(!IsSamsungXclipseProprietary(0, 0x5143, nullptr));
}

void TestNonTurnipMobileTiler() {
  // Proprietary Samsung, Arm Mali, and PanVK enable mobile tiler AFBC opts.
  HOTFIX_CHECK(IsNonTurnipMobileTiler(kVkDriverIdSamsungProprietary,
                                      kVendorIdSamsung));
  HOTFIX_CHECK(IsNonTurnipMobileTiler(kVkDriverIdArmProprietary, kVendorIdArm));
  HOTFIX_CHECK(IsNonTurnipMobileTiler(kVkDriverIdMesaPanvk, kVendorIdArm));
  HOTFIX_CHECK(IsNonTurnipMobileTiler(0, kVendorIdArm));
  HOTFIX_CHECK(IsNonTurnipMobileTiler(0, kVendorIdSamsung));

  // Turnip and Mesa RADV are excluded even when vendorID matches Samsung.
  HOTFIX_CHECK(!IsNonTurnipMobileTiler(kVkDriverIdMesaTurnip, 0x5143));
  HOTFIX_CHECK(!IsNonTurnipMobileTiler(kVkDriverIdMesaRadv, kVendorIdSamsung));
  HOTFIX_CHECK(!IsNonTurnipMobileTiler(kVkDriverIdMesaRadv, 0x1002));
}

void TestArmv8BaselineInCmake(const std::filesystem::path& cpp_dir) {
  const auto cmake_path = cpp_dir / "CMakeLists.txt";
  std::ifstream in(cmake_path);
  HOTFIX_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();

  // #122: baseline must target ARMv8.0-A with runtime LSE outline atomics, not
  // ARMv8.2-A instructions that SIGILL on Snapdragon 680 / Cortex-A73/A53.
  HOTFIX_CHECK(content.find("add_compile_options(-march=armv8-a -moutline-atomics)") !=
               std::string::npos);
  HOTFIX_CHECK(content.find("-march=armv8.2") == std::string::npos);
}

std::string ReadNormalizedFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  HOTFIX_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string text = ss.str();
  text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
  return text;
}

void TestGameQuirksFixes(const std::filesystem::path& cpp_dir) {
  const auto quirks_path = cpp_dir / "xenia" / "src" / "xenia" / "game_quirks.cc";
  const std::string content = ReadNormalizedFile(quirks_path);

  // #147: Halo 3 foliage shading flicker fix via alu_round_toward_zero = false.
  HOTFIX_CHECK(content.find("{0x4D5307E6, \"alu_round_toward_zero\", false,") !=
               std::string::npos);
  // #78: Naruto: Rise of a Ninja freeze fix via park_memory_poll_loops = false.
  HOTFIX_CHECK(content.find("{0x555307E5, \"guest_scheduler\", false,") !=
               std::string::npos);
  HOTFIX_CHECK(content.find("{0x555307E5, \"park_memory_poll_loops\", false,") !=
               std::string::npos);
  // #149: Resonance of Fate white triangle artifacts fix (bool cvars).
  HOTFIX_CHECK(content.find("{0x53450839, \"alu_round_toward_zero\", false,") !=
               std::string::npos);
  HOTFIX_CHECK(
      content.find("{0x53450839, \"spirv_nonfinite_safe_fmul\", false,") !=
      std::string::npos);

  // #65: Forza Horizon (0x4D5309C9) re-enables merge_tiling_bands=true now
  // that TilingBandDrawSet::first_band and 64-bit SET_BIN_SELECT fix later-band
  // intra-band replays (validated on POCO F7 Gate V4), while preserving its
  // other quirks and Forza Horizon 2 (0x4D530AA4) quirks intact.
  HOTFIX_CHECK(content.find("{0x4D5309C9, \"merge_tiling_bands\", true,") !=
               std::string::npos);
  {
    const auto gpu_dir = cpp_dir / "xenia" / "src" / "xenia" / "gpu";
    const std::string tbd_h =
        ReadNormalizedFile(gpu_dir / "tiling_band_draw_set.h");
    const std::string cp_cc =
        ReadNormalizedFile(gpu_dir / "command_processor.cc");
    HOTFIX_CHECK(tbd_h.find("uint32_t first_band = 0;") != std::string::npos);
    HOTFIX_CHECK(tbd_h.find("slots[index].first_band == band") !=
                 std::string::npos);
    HOTFIX_CHECK(cp_cc.find("TilingBandDrawSet::InsertResult::kEarlierBand") !=
                 std::string::npos);
  }
  HOTFIX_CHECK(
      content.find("{0x4D5309C9, \"spirv_ps_relaxed_math\", int64_t(1),") !=
      std::string::npos);
  HOTFIX_CHECK(
      content.find("{0x4D5309C9, \"host_alpha_to_coverage\", true,") !=
      std::string::npos);
  HOTFIX_CHECK(
      content.find("{0x4D5309C9, \"spirv_vs_relaxed_math\", int64_t(1),") !=
      std::string::npos);
  HOTFIX_CHECK(content.find("{0x4D5309C9, \"a64_fpu_nan_fixup\", false,") !=
               std::string::npos);
  HOTFIX_CHECK(content.find("{0x4D530AA4, \"merge_tiling_bands\", true,") !=
               std::string::npos);
  HOTFIX_CHECK(
      content.find("{0x4D530AA4, \"spirv_ps_relaxed_math\", int64_t(1),") !=
      std::string::npos);
  HOTFIX_CHECK(
      content.find("{0x4D530AA4, \"host_alpha_to_coverage\", true,") !=
      std::string::npos);

  // #174: WWE 2K15 (0x545408B6) ranged allocation offset quirk below WWE 2K14.
  const auto wwe14_pos = content.find(
      "{0x545408B2, \"ignore_offset_for_ranged_allocations\", true,");
  const auto wwe15_pos = content.find(
      "{0x545408B6, \"ignore_offset_for_ranged_allocations\", true,");
  HOTFIX_CHECK(wwe14_pos != std::string::npos);
  HOTFIX_CHECK(wwe15_pos != std::string::npos);
  HOTFIX_CHECK(wwe15_pos > wwe14_pos);

  // Fable II (0x4D5307F1): preserves float24 depth quantization while removing
  // the palliative readback_resolve="fast" and clear_memory_page_state=true
  // workarounds now that MSAA float24 sample-rate shading and D24S8 probe/OpFDiv
  // root causes are fixed in the Vulkan backend.
  const auto fable2_depth_pos = content.find(
      "{0x4D5307F1, \"depth_float24_convert_in_pixel_shader\", true,");
  HOTFIX_CHECK(fable2_depth_pos != std::string::npos);
  HOTFIX_CHECK(content.find("{0x4D5307F1, \"readback_resolve\"") ==
               std::string::npos);
  HOTFIX_CHECK(content.find("{0x4D5307F1, \"clear_memory_page_state\"") ==
               std::string::npos);

  // DiRT 3 (0x434D083D): Turnip sysmem,flushall quirk fixes HDR rays/bloom on
  // Adreno under default uma.
  HOTFIX_CHECK(
      content.find("{0x434D083D, \"turnip_debug\", \"sysmem,flushall\",") !=
      std::string::npos);

  // Marvel: Ultimate Alliance 2 (0x4156082F): VSM shadow map quirks.
  HOTFIX_CHECK(
      content.find(
          "{0x4156082F, \"resolve_fixed16_bias_copies_integers\", true,") !=
      std::string::npos);
  HOTFIX_CHECK(
      content.find("{0x4156082F, \"texture_integer_num_format\", true,") !=
      std::string::npos);
}

// Mirrors xe::cpu::Function::MarkUndefinedExternLogged() lock-free semantics.
struct MockFunctionLogOnce {
  std::atomic<bool> undefined_extern_logged_{false};

  bool MarkUndefinedExternLogged() {
    return !undefined_extern_logged_.exchange(true, std::memory_order_relaxed);
  }
};

void TestLogOnceConcurrencyAndIdempotency() {
  // Single-threaded idempotency and per-Function isolation (#169).
  {
    MockFunctionLogOnce fn_a;
    MockFunctionLogOnce fn_b;
    HOTFIX_CHECK(fn_a.MarkUndefinedExternLogged());
    for (int i = 0; i < 1024; ++i) {
      HOTFIX_CHECK(!fn_a.MarkUndefinedExternLogged());
    }
    HOTFIX_CHECK(fn_b.MarkUndefinedExternLogged());
    HOTFIX_CHECK(!fn_b.MarkUndefinedExternLogged());
  }

  // Multi-threaded contention: strictly 1 winner per Function across threads.
  constexpr int kRounds = 64;
  constexpr int kThreads = 8;
  constexpr int kCallsPerThread = 64;
  for (int round = 0; round < kRounds; ++round) {
    MockFunctionLogOnce fn;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> winners{0};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (int i = 0; i < kCallsPerThread; ++i) {
          if (fn.MarkUndefinedExternLogged()) {
            winners.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& th : threads) {
      th.join();
    }
    HOTFIX_CHECK(winners.load(std::memory_order_relaxed) == 1);
    HOTFIX_CHECK(!fn.MarkUndefinedExternLogged());
  }

  // Process-wide log-once gate matching XFileSectorInformation stub guard.
  {
    std::atomic<bool> logged_sector_info_stub{false};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> winners{0};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (int i = 0; i < 256; ++i) {
          if (!logged_sector_info_stub.exchange(true,
                                                std::memory_order_relaxed)) {
            winners.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& th : threads) {
      th.join();
    }
    HOTFIX_CHECK(winners.load(std::memory_order_relaxed) == 1);
    HOTFIX_CHECK(logged_sector_info_stub.exchange(true,
                                                  std::memory_order_relaxed));
  }
}

void TestLogOnceSourceContracts(const std::filesystem::path& cpp_dir) {
  const auto xenia_src = cpp_dir / "xenia" / "src" / "xenia";

  // #169: xe::cpu::Function lock-free atomic log-once flag.
  {
    const std::string fn_h = ReadNormalizedFile(xenia_src / "cpu" / "function.h");
    HOTFIX_CHECK(fn_h.find("#include <atomic>") != std::string::npos);
    HOTFIX_CHECK(fn_h.find("bool MarkUndefinedExternLogged()") !=
                 std::string::npos);
    HOTFIX_CHECK(
        fn_h.find("!undefined_extern_logged_.exchange(true, "
                  "std::memory_order_relaxed)") != std::string::npos);
    const auto saverest_pos = fn_h.find("uint8_t saverest_index_ = 0;");
    const auto atomic_pos =
        fn_h.find("std::atomic<bool> undefined_extern_logged_{false};");
    HOTFIX_CHECK(saverest_pos != std::string::npos);
    HOTFIX_CHECK(atomic_pos != std::string::npos);
    HOTFIX_CHECK(atomic_pos > saverest_pos);
  }

  // #169: a64_emitter.cc UndefinedCallExtern logs once per Function.
  {
    const std::string a64 = ReadNormalizedFile(
        xenia_src / "cpu" / "backend" / "a64" / "a64_emitter.cc");
    const auto start = a64.find("static uint64_t UndefinedCallExtern(");
    HOTFIX_CHECK(start != std::string::npos);
    const auto end = a64.find("\n}", start);
    HOTFIX_CHECK(end != std::string::npos);
    const std::string body = a64.substr(start, end - start);
    const auto guard_pos = body.find("if (function->MarkUndefinedExternLogged())");
    const auto log_pos = body.find(
        "XELOGE(\"undefined extern call to {:08X} {} (further calls "
        "suppressed)\"");
    HOTFIX_CHECK(guard_pos != std::string::npos);
    HOTFIX_CHECK(log_pos != std::string::npos);
    HOTFIX_CHECK(log_pos > guard_pos);
  }

  // #169: x64_emitter.cc UndefinedCallExtern keeps FatalError branch intact
  // and guards the ignore_undefined_externs log branch with log-once.
  {
    const std::string x64 = ReadNormalizedFile(
        xenia_src / "cpu" / "backend" / "x64" / "x64_emitter.cc");
    const auto start = x64.find("uint64_t UndefinedCallExtern(");
    HOTFIX_CHECK(start != std::string::npos);
    const auto end = x64.find("\n}", start);
    HOTFIX_CHECK(end != std::string::npos);
    const std::string body = x64.substr(start, end - start);
    const auto fatal_if = body.find("if (!cvars::ignore_undefined_externs)");
    const auto fatal_call = body.find("xe::FatalError(");
    const auto guard_pos =
        body.find("else if (function->MarkUndefinedExternLogged())");
    const auto log_pos = body.find(
        "XELOGE(\"undefined extern call to {:08X} {} (further calls "
        "suppressed)\"");
    HOTFIX_CHECK(fatal_if != std::string::npos);
    HOTFIX_CHECK(fatal_call != std::string::npos);
    HOTFIX_CHECK(guard_pos != std::string::npos);
    HOTFIX_CHECK(log_pos != std::string::npos);
    HOTFIX_CHECK(fatal_call > fatal_if);
    HOTFIX_CHECK(guard_pos > fatal_call);
    HOTFIX_CHECK(log_pos > guard_pos);
  }

  // Forza / Fable II: XFileSectorInformation stub logs once.
  {
    const std::string io_info = ReadNormalizedFile(
        xenia_src / "kernel" / "xboxkrnl" / "xboxkrnl_io_info.cc");
    HOTFIX_CHECK(io_info.find("#include <atomic>") != std::string::npos);
    HOTFIX_CHECK(io_info.find("XELOGW(\"Stub XFileSectorInformation!\");") ==
                 std::string::npos);
    const auto fn_pos = io_info.find("NtQueryInformationFile_entry(");
    HOTFIX_CHECK(fn_pos != std::string::npos);
    const auto start = io_info.find("case XFileSectorInformation: {", fn_pos);
    HOTFIX_CHECK(start != std::string::npos);
    const auto end = io_info.find("break;", start);
    HOTFIX_CHECK(end != std::string::npos);
    const std::string body = io_info.substr(start, end - start);
    const auto flag_pos =
        body.find("static std::atomic<bool> logged_sector_info_stub{false};");
    const auto guard_pos = body.find(
        "if (!logged_sector_info_stub.exchange(true, "
        "std::memory_order_relaxed))");
    const auto log_pos = body.find(
        "XELOGW(\"Stub XFileSectorInformation! (further calls suppressed)\");");
    HOTFIX_CHECK(flag_pos != std::string::npos);
    HOTFIX_CHECK(guard_pos != std::string::npos);
    HOTFIX_CHECK(log_pos != std::string::npos);
    HOTFIX_CHECK(guard_pos > flag_pos);
    HOTFIX_CHECK(log_pos > guard_pos);
  }
}

}  // namespace

int main(int argc, char** argv) {
  TestSamsungXclipseDetection();
  TestNonTurnipMobileTiler();
  TestLogOnceConcurrencyAndIdempotency();
  if (argc >= 2) {
    TestArmv8BaselineInCmake(argv[1]);
    TestGameQuirksFixes(argv[1]);
    TestLogOnceSourceContracts(argv[1]);
  }
  std::puts("hotfix_032_test: PASS");
  return 0;
}
