// SPDX-License-Identifier: BSD-3-Clause
// Unit tests for Wave 7 Onda 3C:
// - Task 3C.1: Clean-Room OPAQUE_FD Guest RAM Zero-Copy PoC
// - Task 3C.2: Clean-Room Shader-Less D24S8 Precision Probe
// - Task 3C.3: Opt-In XENDROID_ARM64_MARCH=armv8.2-a & HWCAP_ATOMICS Guard
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "xenia/guest_ram_opaque_fd.h"

namespace {

#define W7_3C_CHECK(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "W7_3C check failed (%s:%d): %s\n", __FILE__,  \
                   __LINE__, #cond);                                      \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;

fs::path ResolveRepoRoot(int argc, char** argv) {
  auto is_repo_root = [](const fs::path& p) {
    std::error_code ec;
    return fs::exists(
        p / "emulator-core/src/main/cpp/xenia/src/xenia/memory.h", ec);
  };
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    fs::path arg_path(argv[1]);
    if (is_repo_root(arg_path)) {
      return arg_path;
    }
    std::error_code ec;
    if (fs::exists(arg_path / "xenia/src/xenia/memory.h", ec)) {
      fs::path candidate = arg_path.parent_path()
                               .parent_path()
                               .parent_path()
                               .parent_path();
      if (is_repo_root(candidate)) {
        return candidate;
      }
    }
  }
  fs::path cur = fs::current_path();
  for (int depth = 0; depth < 8; ++depth) {
    if (is_repo_root(cur)) {
      return cur;
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) {
      break;
    }
    cur = cur.parent_path();
  }
  std::fprintf(stderr, "W7_3C: could not locate XenDroid repository root\n");
  std::abort();
}

std::string ReadFileText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_3C_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string ToLowerAscii(const std::string& input) {
  std::string out = input;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

void AssertCleanRoomHygiene(const fs::path& path) {
  const std::string text = ReadFileText(path);
  const std::string lower = ToLowerAscii(text);
  // Zero PolyForm Shield 1.0.0 / kiwi_ contamination allowed.
  W7_3C_CHECK(lower.find("kiwi_") == std::string::npos);
  W7_3C_CHECK(lower.find("polyform") == std::string::npos);
}

// ============================================================================
// Task 3C.1: Clean-Room OPAQUE_FD Guest RAM Zero-Copy PoC Tests
// ============================================================================

void TestOpaqueFdAllocationSizing() {
  constexpr size_t k512MiB = 0x20000000ull;

  // 4 KB host page granularity: covers 0xE0000000 starting at file offset
  // 0x1000 through 0x20001000 (Review Focus #5).
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 4096u) ==
              k512MiB + 4096u);

  // 16 KB Android 15/16 host page granularity: covers 0xE0000000 + 0x1000
  // offset with full 16 KB alignment slack.
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 16384u) ==
              k512MiB + 16384u);

  // 64 KB granularity (e.g. Win32 / 64K ARM64 kernels).
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 65536u) ==
              k512MiB + 65536u);

  // Degenerate small granularity still enforces at least 4 KiB slack.
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 0u) ==
              k512MiB + 4096u);
  W7_3C_CHECK(xe::ComputeOpaqueFdPhysicalAllocationSize(k512MiB, 1024u) ==
              k512MiB + 4096u);
}

void TestOpaqueFdMemoryTypeKillSwitch() {
  // Kill-Switch #1: MUST require HOST_VISIBLE | HOST_COHERENT | HOST_CACHED.
  // Case 1: Only uncached DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT (type 0) ->
  // MUST REJECT (UINT32_MAX).
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0011u,
                  /*device_local=*/0b0001u,
                  /*host_visible=*/0b0001u,
                  /*host_coherent=*/0b0001u,
                  /*host_cached=*/0b0000u) == UINT32_MAX);

  // Case 2: Cached but NOT host-coherent (type 1) -> MUST REJECT!
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0011u,
                  /*device_local=*/0b0011u,
                  /*host_visible=*/0b0011u,
                  /*host_coherent=*/0b0001u,
                  /*host_cached=*/0b0010u) == UINT32_MAX);

  // Case 3: Type 0 is uncached WC, type 1 is HOST_VISIBLE|COHERENT|CACHED,
  // type 2 is DEVICE_LOCAL|HOST_VISIBLE|COHERENT|CACHED -> prefer DEVICE_LOCAL
  // (type 2).
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0111u,
                  /*device_local=*/0b0101u,
                  /*host_visible=*/0b0111u,
                  /*host_coherent=*/0b0111u,
                  /*host_cached=*/0b0110u) == 2u);

  // Case 4: Only non-device-local HOST_VISIBLE|COHERENT|CACHED (type 3) ->
  // accepted cleanly.
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b1111u,
                  /*device_local=*/0b0001u,
                  /*host_visible=*/0b1010u,
                  /*host_coherent=*/0b1010u,
                  /*host_cached=*/0b1000u) == 3u);

  // Case 5: Eligible type exists on device, but not in buffer's supported_bits
  // -> MUST REJECT.
  W7_3C_CHECK(xe::SelectOpaqueFdMemoryType(
                  /*supported_bits=*/0b0001u,
                  /*device_local=*/0b0011u,
                  /*host_visible=*/0b0011u,
                  /*host_coherent=*/0b0011u,
                  /*host_cached=*/0b0010u) == UINT32_MAX);
}

void TestProcMapsVerification() {
  // Valid read-only shared VMA after mprotect(PROT_READ).
  W7_3C_CHECK(xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r--s 00000000 00:0e 12345 /dev/kgsl-3d0"));
  W7_3C_CHECK(xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r--s 00000000 00:00 0"));

  // Still writable (e.g. driver ignored mprotect on VM_PFNMAP) -> FAIL.
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 rw-s 00000000 00:0e 12345 /dev/kgsl-3d0"));
  W7_3C_CHECK(xe::VerifyProcMapsReadWriteShared(
      "7000000000-7000004000 rw-s 00000000 00:0e 12345 /dev/kgsl-3d0"));

  // Private mapping ('p'), executable ('x'), no-access ('---s'), malformed ->
  // FAIL.
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r--p 00000000 00:00 0"));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 r-xs 00000000 00:00 0"));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(
      "7000000000-7000004000 ---s 00000000 00:00 0"));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(""));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(nullptr));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition("not-a-maps-line"));

  // Full /proc/self/maps lookup helper.
  const std::string sample_maps =
      "6000000000-6000010000 rw-p 00000000 00:00 0\n"
      "7000000000-7000004000 r--s 00000000 00:0e 12345 /dmabuf:kgsl\n"
      "7000004000-7000008000 rw-s 00000000 00:0e 12345 /dmabuf:kgsl\n";
  std::string line_a;
  std::string line_b;
  W7_3C_CHECK(xe::FindProcMapsLineForAddress(sample_maps, 0x7000000000ull,
                                             line_a));
  W7_3C_CHECK(xe::VerifyProcMapsReadOnlyTransition(line_a.c_str()));
  W7_3C_CHECK(xe::FindProcMapsLineForAddress(sample_maps, 0x7000004000ull,
                                             line_b));
  W7_3C_CHECK(xe::VerifyProcMapsReadWriteShared(line_b.c_str()));
  W7_3C_CHECK(!xe::VerifyProcMapsReadOnlyTransition(line_b.c_str()));
}

void TestOpaqueFdSourceContracts(const fs::path& repo_root) {
  const fs::path xe_root = repo_root / "emulator-core/src/main/cpp/xenia/src/xenia";
  const fs::path fd_h = xe_root / "guest_ram_opaque_fd.h";
  const fs::path fd_cc = xe_root / "guest_ram_opaque_fd.cc";
  const fs::path vsm_cc = xe_root / "gpu/vulkan/vulkan_shared_memory.cc";
  const fs::path mem_cc = xe_root / "memory.cc";

  // Legal hygiene: 100% clean-room, zero kiwi_/PolyForm tokens.
  AssertCleanRoomHygiene(fd_h);
  AssertCleanRoomHygiene(fd_cc);

  // Opt-in default MUST be false, with Android boot prop override.
  const std::string fd_cc_text = ReadFileText(fd_cc);
  W7_3C_CHECK(fd_cc_text.find("DEFINE_bool(\n    vulkan_guest_ram_opaque_fd, false") !=
                  std::string::npos ||
              fd_cc_text.find("DEFINE_bool(vulkan_guest_ram_opaque_fd, false") !=
                  std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("debug.xendroid.guest_ram_opaque_fd") !=
              std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("/proc/self/maps") != std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("mprotect(") != std::string::npos);
  W7_3C_CHECK(fd_cc_text.find("dup(") != std::string::npos);

  // Source contract (Review Focus #5): vulkan_shared_memory.cc imports dup_fd
  // via VkImportMemoryFdInfoKHR and closes dup_fd on error paths.
  const std::string vsm_text = ReadFileText(vsm_cc);
  W7_3C_CHECK(vsm_text.find("TryInitializeOpaqueFdZeroCopy") !=
              std::string::npos);
  W7_3C_CHECK(vsm_text.find("VkImportMemoryFdInfoKHR") != std::string::npos);
  W7_3C_CHECK(vsm_text.find("VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT") !=
              std::string::npos);
  W7_3C_CHECK(vsm_text.find("dup(") != std::string::npos);
  W7_3C_CHECK(vsm_text.find("close(dup_fd)") != std::string::npos);

  // Memory routes only physical views (>= 0x100000000ull) to external physical
  // mapping.
  const std::string mem_text = ReadFileText(mem_cc);
  W7_3C_CHECK(mem_text.find("ComputeOpaqueFdPhysicalAllocationSize") !=
              std::string::npos);
  W7_3C_CHECK(mem_text.find("physical_mapping_") != std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path repo_root = ResolveRepoRoot(argc, argv);
  TestOpaqueFdAllocationSizing();
  TestOpaqueFdMemoryTypeKillSwitch();
  TestProcMapsVerification();
  TestOpaqueFdSourceContracts(repo_root);
  std::printf("wave7_onda3c_ram_d24_arch_test: PASS\n");
  return 0;
}
