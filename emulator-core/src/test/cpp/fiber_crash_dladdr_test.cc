// SPDX-License-Identifier: BSD-3-Clause
// Unit & source-contract tests for Fix #160: Android/Linux dladdr()
// symbolization in Emulator::ExceptionHandler fiber host-side crash logs.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#define XENIA_EMULATOR_PURE_LOGIC_ONLY 1
#include "xenia/emulator.h"

namespace {

#define FIBER_DLADDR_CHECK(cond)                                              \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "fiber_crash_dladdr_test failed (%s:%d): %s\n",    \
                   __FILE__, __LINE__, #cond);                                \
      std::abort();                                                           \
    }                                                                         \
  } while (false)

namespace fs = std::filesystem;

std::string ReadNormalized(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  FIBER_DLADDR_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string text = ss.str();
  text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
  return text;
}

void TestExtractModuleBasename() {
  FIBER_DLADDR_CHECK(std::string(xe::ExtractModuleBasename(nullptr)) == "");
  FIBER_DLADDR_CHECK(std::string(xe::ExtractModuleBasename("")) == "");
  FIBER_DLADDR_CHECK(
      std::string(xe::ExtractModuleBasename(
          "/data/app/~~abc123==/xendroid.compose-xyz/lib/arm64/libxendroid.so")) ==
      "libxendroid.so");
  FIBER_DLADDR_CHECK(
      std::string(xe::ExtractModuleBasename("/system/lib64/libc.so")) ==
      "libc.so");
  FIBER_DLADDR_CHECK(
      std::string(xe::ExtractModuleBasename("C:\\xenia\\xenia_edge.exe")) ==
      "xenia_edge.exe");
  FIBER_DLADDR_CHECK(
      std::string(xe::ExtractModuleBasename("libvulkan.so")) == "libvulkan.so");
  FIBER_DLADDR_CHECK(std::string(xe::ExtractModuleBasename("/trailing/")) == "");
}

void TestResolveAndFormatFiberCrashSymbolInfo() {
  // Android stripped library (dli_fbase + dli_fname, null dli_sname).
  {
    const auto info = xe::ResolveFiberCrashSymbolInfo(
        0x00000070BE063AA8ULL, 0x00000070BE000000ULL,
        "/data/app/~~hash==/xendroid.compose/lib/arm64/libxendroid.so", 0,
        nullptr);
    FIBER_DLADDR_CHECK(info.module_offset == 0x63AA8ULL);
    FIBER_DLADDR_CHECK(info.module_basename == "libxendroid.so");
    FIBER_DLADDR_CHECK(info.symbol_name.empty());
    FIBER_DLADDR_CHECK(info.symbol_offset == 0u);
    const std::string details = xe::FormatFiberCrashSymbolDetails(info);
    FIBER_DLADDR_CHECK(details == ", lib=libxendroid.so");
    // Privacy check: absolute /data/app prefix must never leak.
    FIBER_DLADDR_CHECK(details.find("/data/") == std::string::npos);
  }

  // Android/Linux unstripped library with non-null dli_sname and symbol offset.
  {
    const auto info = xe::ResolveFiberCrashSymbolInfo(
        0x00000070BE063AA8ULL, 0x00000070BE000000ULL,
        "/data/app/xendroid/lib/arm64/libxendroid.so", 0x00000070BE063A80ULL,
        "_ZN2xe3apu10XmaDecoder11WorkThreadEv");
    FIBER_DLADDR_CHECK(info.module_offset == 0x63AA8ULL);
    FIBER_DLADDR_CHECK(info.module_basename == "libxendroid.so");
    FIBER_DLADDR_CHECK(info.symbol_name ==
                       "_ZN2xe3apu10XmaDecoder11WorkThreadEv");
    FIBER_DLADDR_CHECK(info.symbol_offset == 0x28ULL);
    FIBER_DLADDR_CHECK(
        xe::FormatFiberCrashSymbolDetails(info) ==
        ", lib=libxendroid.so, sym=_ZN2xe3apu10XmaDecoder11WorkThreadEv+0x28");
  }

  // Exact symbol start (offset 0 omits "+0x0").
  {
    const auto info = xe::ResolveFiberCrashSymbolInfo(
        0x70001000ULL, 0x70000000ULL, "/vendor/lib64/libfoo.so", 0x70001000ULL,
        "foo_entry");
    FIBER_DLADDR_CHECK(info.module_offset == 0x1000ULL);
    FIBER_DLADDR_CHECK(info.symbol_offset == 0u);
    FIBER_DLADDR_CHECK(xe::FormatFiberCrashSymbolDetails(info) ==
                       ", lib=libfoo.so, sym=foo_entry");
  }

  // dladdr failure / Win32 fallback (module_base only, no path/symbol).
  {
    const auto win_info = xe::ResolveFiberCrashSymbolInfo(
        0x00007FF700123456ULL, 0x00007FF700000000ULL, nullptr, 0, nullptr);
    FIBER_DLADDR_CHECK(win_info.module_offset == 0x123456ULL);
    FIBER_DLADDR_CHECK(xe::FormatFiberCrashSymbolDetails(win_info).empty());

    const auto fail_info =
        xe::ResolveFiberCrashSymbolInfo(0x1234ULL, 0, nullptr, 0, nullptr);
    FIBER_DLADDR_CHECK(fail_info.module_offset == 0u);
    FIBER_DLADDR_CHECK(xe::FormatFiberCrashSymbolDetails(fail_info).empty());
  }

  // Guard against PC < module_base or PC < symbol_addr underflow.
  {
    const auto bad_info = xe::ResolveFiberCrashSymbolInfo(
        0x1000ULL, 0x2000ULL, "/lib/libx.so", 0x3000ULL, "sym");
    FIBER_DLADDR_CHECK(bad_info.module_offset == 0u);
    FIBER_DLADDR_CHECK(bad_info.symbol_offset == 0u);
    FIBER_DLADDR_CHECK(xe::FormatFiberCrashSymbolDetails(bad_info) ==
                       ", lib=libx.so, sym=sym");
  }
}

void TestEmulatorSourceContract(const fs::path& cpp_dir) {
  const fs::path emu_cc_path =
      cpp_dir / "xenia" / "src" / "xenia" / "emulator.cc";
  const std::string src = ReadNormalized(emu_cc_path);

  // <dlfcn.h> must be included under Linux/Android.
  const size_t dlfcn_pos = src.find("#include <dlfcn.h>");
  FIBER_DLADDR_CHECK(dlfcn_pos != std::string::npos);

  // Locate the fiber host-side crash handler block.
  const size_t fiber_pos = src.find("GetCurrentFiberThread()");
  FIBER_DLADDR_CHECK(fiber_pos != std::string::npos);
  const size_t halt_pos = src.find("HaltCrashedFiberThunk", fiber_pos);
  FIBER_DLADDR_CHECK(halt_pos != std::string::npos && halt_pos > fiber_pos);
  const std::string block = src.substr(fiber_pos, halt_pos - fiber_pos);

  // Must preserve Win32 path AND add Linux/Android dladdr path.
  FIBER_DLADDR_CHECK(block.find("#if XE_PLATFORM_WIN32 == 1") !=
                     std::string::npos);
  FIBER_DLADDR_CHECK(
      block.find("#elif XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID") !=
      std::string::npos);
  FIBER_DLADDR_CHECK(
      block.find("dladdr(reinterpret_cast<const void*>(ex->pc()), &info)") !=
      std::string::npos);
  FIBER_DLADDR_CHECK(block.find("info.dli_fbase") != std::string::npos);
  FIBER_DLADDR_CHECK(block.find("info.dli_fname") != std::string::npos);
  FIBER_DLADDR_CHECK(block.find("info.dli_sname") != std::string::npos);
  FIBER_DLADDR_CHECK(block.find("ResolveFiberCrashSymbolInfo(") !=
                     std::string::npos);
  FIBER_DLADDR_CHECK(block.find("FormatFiberCrashSymbolDetails(") !=
                     std::string::npos);

  // Existing log parser prefix "(module+0x{:X}, guest lr 0x{:08X}" must stay
  // intact so diagnostic log scanners never break.
  FIBER_DLADDR_CHECK(block.find("Host-side crash on fiber thread") !=
                     std::string::npos);
  FIBER_DLADDR_CHECK(block.find("(module+0x{:X}, guest lr 0x{:08X}{})") !=
                     std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestExtractModuleBasename();
  TestResolveAndFormatFiberCrashSymbolInfo();
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    TestEmulatorSourceContract(argv[1]);
  }
  std::puts("fiber_crash_dladdr_test: PASS");
  return 0;
}
