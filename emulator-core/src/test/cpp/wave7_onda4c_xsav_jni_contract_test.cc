// Wave 7 Onda 4C + Hardening H2 — XSAV JNI bridge & Android clean-room
// platform contract test.
// Validates:
//   1. Standalone 128-byte XSAV v3 envelope metadata parsing via
//      xe::ReadXsavMetadataFromBuffer + XXH3_64bits.
//   2. Runtime path containment & FIFO/symlink safety in xe_xsav_jni_guard.h
//      (including real mkfifo() + symlink escape tests on POSIX/WSL2).
//   3. Exact hardened JNI contract (P0-2 wrapper, P1-4a/b, P1-5, P1-8, P2-5)
//      across Emulator.java, emulator.h, xendroid_emu.cpp,
//      emulator_xendroid.cpp, and EmulatorSession.kt.
//   4. Android 4C hardening invariants (P1-1 ProfileBootGuard, P1-6
//      CompanionHost handshake close, P1-7 ThermalWatch NaN cache, P2-8
//      @RequiresApi(30) & redaction).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#define XXH_INLINE_ALL
#include "third_party/xxhash/xxhash.h"

#define XENIA_EMULATOR_PURE_LOGIC_ONLY 1
#include "xenia/emulator.h"

#include "xe_xsav_jni_guard.h"

namespace {

#define W7_4C_CHECK(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "WAVE7_ONDA4C_TEST failed (%s:%d): %s\n",          \
                   __FILE__, __LINE__, #cond);                                \
      std::abort();                                                           \
    }                                                                         \
  } while (false)

namespace fs = std::filesystem;

static_assert(sizeof(xe::XsavEnvelopeHeader) == 128u,
              "XSAV header must remain 128 bytes");

uint64_t Xxh3Hash(const void* data, size_t size) {
  return XXH3_64bits(data, size);
}

std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> BuildHeaderBytes(
    uint32_t title_id, uint32_t flags, uint64_t timestamp_unix,
    uint64_t total_size, uint64_t session_cookie, const char* build_tag) {
  xe::XsavEnvelopeHeader hdr{};
  hdr.magic = xe::kXsavMagic;
  hdr.format_version = xe::kXsavFormatVersion;
  hdr.header_size = sizeof(xe::XsavEnvelopeHeader);
  hdr.flags = flags;
  hdr.title_id = title_id;
  hdr.section_count = xe::kXsavExpectedSectionCount;
  hdr.total_size = total_size;
  hdr.payload_xxh3 = 0x123456789ABCDEF0ull;
  hdr.saved_timestamp_unix = timestamp_unix;
  hdr.session_code_cookie = session_cookie;
  std::memset(hdr.build_tag, 0, sizeof(hdr.build_tag));
  if (build_tag) {
    const size_t n = std::min(std::strlen(build_tag), sizeof(hdr.build_tag) - 1);
    std::memcpy(hdr.build_tag, build_tag, n);
  }
  hdr.header_xxh3 =
      Xxh3Hash(&hdr, offsetof(xe::XsavEnvelopeHeader, header_xxh3));

  std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> out{};
  std::memcpy(out.data(), &hdr, sizeof(hdr));
  return out;
}

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadFileText(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  W7_4C_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ExtractFunctionBody(const std::string& src,
                                const std::string& anchor) {
  const size_t pos = src.find(anchor);
  W7_4C_CHECK(pos != std::string::npos);
  const size_t open = src.find('{', pos);
  W7_4C_CHECK(open != std::string::npos);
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
  W7_4C_CHECK(false && "Unmatched brace in ExtractFunctionBody");
  return {};
}

fs::path ResolveRepoRoot(int argc, char** argv) {
  std::vector<fs::path> starts;
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    starts.emplace_back(argv[1]);
  }
  starts.push_back(fs::current_path());
  const fs::path marker =
      fs::path("emulator-core") / "src" / "main" / "java" / "xendroid" /
      "compose" / "Emulator.java";
  for (const auto& start : starts) {
    fs::path cur = start;
    for (int depth = 0; depth < 8; ++depth) {
      std::error_code ec;
      if (fs::is_regular_file(cur / marker, ec)) {
        return cur;
      }
      if (!cur.has_parent_path() || cur.parent_path() == cur) {
        break;
      }
      cur = cur.parent_path();
    }
  }
  std::fprintf(stderr, "Could not locate repository root containing %s\n",
               marker.string().c_str());
  std::abort();
}

void TestXsavMetadata128ByteParsing() {
  // 1. Valid relocatable header with title_id.
  const auto valid_reloc = BuildHeaderBytes(
      0x4D5309C9u,
      xe::kXsavFlagHasTitleId | xe::kXsavFlagHasSessionJitStacks |
          xe::kXsavFlagRelocatableJitStacks,
      1796000123ull, 48ull * 1024ull * 1024ull, 0xCAFEBABE12345678ull,
      "xendroid-xsav-v3");
  xe::XsavMetadata meta{};
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(valid_reloc.data(),
                                             valid_reloc.size(), Xxh3Hash,
                                             &meta) ==
              xe::XsavValidationStatus::kOk);
  W7_4C_CHECK(meta.has_title_id);
  W7_4C_CHECK(meta.title_id == 0x4D5309C9u);
  W7_4C_CHECK(meta.format_version == xe::kXsavFormatVersion);
  W7_4C_CHECK(meta.saved_timestamp_unix == 1796000123ull);
  W7_4C_CHECK(meta.total_size == 48ull * 1024ull * 1024ull);
  W7_4C_CHECK(meta.has_session_jit_stacks);
  W7_4C_CHECK(meta.has_relocatable_jit_stacks);
  W7_4C_CHECK(meta.build_tag == "xendroid-xsav-v3");

  // 2. Valid header without title_id and without session JIT stacks.
  const auto no_title = BuildHeaderBytes(0u, xe::kXsavFlagNone, 1796000999ull,
                                         1024ull, 0ull, "xendroid-xsav-v3");
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(no_title.data(), no_title.size(),
                                             Xxh3Hash, &meta) ==
              xe::XsavValidationStatus::kOk);
  W7_4C_CHECK(!meta.has_title_id);
  W7_4C_CHECK(meta.title_id == 0u);
  W7_4C_CHECK(!meta.has_session_jit_stacks);
  W7_4C_CHECK(!meta.has_relocatable_jit_stacks);

  // 3. Session-bound (non-relocatable) JIT stacks flag combination.
  const auto session_only = BuildHeaderBytes(
      0x545407F2u, xe::kXsavFlagHasTitleId | xe::kXsavFlagHasSessionJitStacks,
      1796001111ull, 2048ull, 0x1122334455667788ull, "xendroid-xsav-v3");
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(session_only.data(),
                                             session_only.size(), Xxh3Hash,
                                             &meta) ==
              xe::XsavValidationStatus::kOk);
  W7_4C_CHECK(meta.has_session_jit_stacks);
  W7_4C_CHECK(!meta.has_relocatable_jit_stacks);

  // 4. Invalid magic rejected cleanly.
  auto bad_magic = valid_reloc;
  bad_magic[0] ^= 0xFFu;
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(bad_magic.data(), bad_magic.size(),
                                             Xxh3Hash, &meta) ==
              xe::XsavValidationStatus::kInvalidMagic);
  W7_4C_CHECK(meta.format_version == 0u && !meta.has_title_id);

  // 5. Unsupported format version rejected cleanly.
  {
    xe::XsavEnvelopeHeader hdr{};
    std::memcpy(&hdr, valid_reloc.data(), sizeof(hdr));
    hdr.format_version = 99u;
    hdr.header_xxh3 =
        Xxh3Hash(&hdr, offsetof(xe::XsavEnvelopeHeader, header_xxh3));
    std::array<uint8_t, sizeof(hdr)> bytes{};
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
    W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(bytes.data(), bytes.size(),
                                               Xxh3Hash, &meta) ==
                xe::XsavValidationStatus::kUnsupportedFormatVersion);
  }

  // 6. Invalid header size rejected cleanly.
  {
    xe::XsavEnvelopeHeader hdr{};
    std::memcpy(&hdr, valid_reloc.data(), sizeof(hdr));
    hdr.header_size = 64u;
    hdr.header_xxh3 =
        Xxh3Hash(&hdr, offsetof(xe::XsavEnvelopeHeader, header_xxh3));
    std::array<uint8_t, sizeof(hdr)> bytes{};
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
    W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(bytes.data(), bytes.size(),
                                               Xxh3Hash, &meta) ==
                xe::XsavValidationStatus::kInvalidHeader);
  }

  // 7. Checksum corruption rejected cleanly.
  auto corrupted = valid_reloc;
  corrupted[offsetof(xe::XsavEnvelopeHeader, title_id)] ^= 0x01u;
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(corrupted.data(), corrupted.size(),
                                             Xxh3Hash, &meta) ==
              xe::XsavValidationStatus::kHeaderChecksumMismatch);

  // 8. Truncated buffers and null arguments rejected cleanly.
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(valid_reloc.data(), 0u, Xxh3Hash,
                                             &meta) ==
              xe::XsavValidationStatus::kTruncated);
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(valid_reloc.data(), 127u, Xxh3Hash,
                                             &meta) ==
              xe::XsavValidationStatus::kTruncated);
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(nullptr, 128u, Xxh3Hash, &meta) ==
              xe::XsavValidationStatus::kTruncated);
  W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(valid_reloc.data(),
                                             valid_reloc.size(), Xxh3Hash,
                                             nullptr) ==
              xe::XsavValidationStatus::kInvalidHeader);

  // 9. Standalone 128-byte file prefix read via ReadXsavHeaderBytesSafe.
  const fs::path tmp =
      fs::temp_directory_path() / "wave7_onda4c_xsav_meta_128b_test.xsav";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    W7_4C_CHECK(out.good());
    out.write(reinterpret_cast<const char*>(valid_reloc.data()),
              static_cast<std::streamsize>(valid_reloc.size()));
    const char trailing[16] = "NOT_READ_BY_128";
    out.write(trailing, sizeof(trailing));
    W7_4C_CHECK(out.good());
  }
  {
    std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> prefix{};
    W7_4C_CHECK(xendroid::ReadXsavHeaderBytesSafe(tmp, prefix.data(),
                                                  prefix.size()));
    xe::XsavMetadata file_meta{};
    W7_4C_CHECK(xe::ReadXsavMetadataFromBuffer(prefix.data(), prefix.size(),
                                               Xxh3Hash, &file_meta) ==
                xe::XsavValidationStatus::kOk);
    W7_4C_CHECK(file_meta.title_id == 0x4D5309C9u);
    W7_4C_CHECK(file_meta.build_tag == "xendroid-xsav-v3");
  }
  std::error_code rm_ec;
  fs::remove(tmp, rm_ec);
}

void TestXsavPathGuardAndFifoSafety() {
  std::error_code ec;
  const fs::path sandbox =
      fs::temp_directory_path() / "wave7_h2_xsav_path_guard_sandbox";
  fs::remove_all(sandbox, ec);
  const fs::path root = sandbox / "storage_root";
  const fs::path savestates_dir = root / "savestates" / "4D5309C9";
  const fs::path xsav_dir = root / "xsav";
  const fs::path outside_dir = sandbox / "outside";
  W7_4C_CHECK(fs::create_directories(savestates_dir, ec));
  W7_4C_CHECK(fs::create_directories(xsav_dir, ec));
  W7_4C_CHECK(fs::create_directories(outside_dir, ec));

  const auto valid_hdr = BuildHeaderBytes(
      0x4D5309C9u,
      xe::kXsavFlagHasTitleId | xe::kXsavFlagHasSessionJitStacks |
          xe::kXsavFlagRelocatableJitStacks,
      1796000555ull, 1024ull, 0xABCDull, "xendroid-xsav-v3");

  const fs::path slot1 = savestates_dir / "slot_1.xsav";
  const fs::path quick_xsav = xsav_dir / "quick.xsav";
  const fs::path outside_xsav = outside_dir / "escape.xsav";
  for (const fs::path& f : {slot1, quick_xsav, outside_xsav}) {
    std::ofstream out(f, std::ios::binary | std::ios::trunc);
    W7_4C_CHECK(out.good());
    out.write(reinterpret_cast<const char*>(valid_hdr.data()),
              static_cast<std::streamsize>(valid_hdr.size()));
    W7_4C_CHECK(out.good());
  }

  fs::path resolved;
  // Valid read/write under savestates/ and xsav/.
  W7_4C_CHECK(xendroid::ValidateXsavJniPath(slot1.string(), root, true, true,
                                            &resolved));
  W7_4C_CHECK(xendroid::ValidateXsavJniPath(quick_xsav.string(), root, true,
                                            true, &resolved));
  // Non-existent new slot in a not-yet-created title subdir is allowed for write,
  // rejected for read.
  const fs::path new_slot = root / "savestates" / "545407F2" / "slot_2.xsav";
  W7_4C_CHECK(xendroid::ValidateXsavJniPath(new_slot.string(), root, true,
                                            false, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(new_slot.string(), root, true,
                                             true, &resolved));

  // Containment rejections: outside root, sibling subdir under root, traversal.
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(outside_xsav.string(), root, true,
                                             true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath((root / "other.xsav").string(),
                                             root, true, false, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(
      (root / "savestates" / ".." / "xsav" / "quick.xsav").string(), root, true,
      true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(
      (root / "savestates" / ".." / ".." / "outside" / "escape.xsav").string(),
      root, true, true, &resolved));

  // Extension, relative path, bare ".xsav", embedded NUL, and directory checks.
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(
      (savestates_dir / "slot_1.bin").string(), root, true, false, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(
      (savestates_dir / ".xsav").string(), root, true, false, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath("savestates/4D5309C9/slot_1.xsav",
                                             root, true, false, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath("", root, true, false, &resolved));
  std::string with_nul = slot1.string();
  with_nul.push_back('\0');
  with_nul.append(".xsav");
  W7_4C_CHECK(
      !xendroid::ValidateXsavJniPath(with_nul, root, true, false, &resolved));

  const fs::path dir_named_xsav = savestates_dir / "dir.xsav";
  W7_4C_CHECK(fs::create_directory(dir_named_xsav, ec));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(dir_named_xsav.string(), root,
                                             true, true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(dir_named_xsav.string(), root,
                                             true, false, &resolved));

  // Pre-boot fallback (empty storage_root, require_root=false): allows existing
  // regular .xsav file for metadata read, still rejects require_root=true.
  W7_4C_CHECK(xendroid::ValidateXsavJniPath(outside_xsav.string(), fs::path{},
                                            false, true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(outside_xsav.string(), fs::path{},
                                             true, true, &resolved));

#if !defined(_WIN32)
  // POSIX/Android FIFO non-blocking check: a FIFO named *.xsav MUST NEVER hang!
  const fs::path fifo_xsav = savestates_dir / "trap.xsav";
  W7_4C_CHECK(::mkfifo(fifo_xsav.c_str(), 0600) == 0);
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(fifo_xsav.string(), root, true,
                                             true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(fifo_xsav.string(), root, true,
                                             false, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(fifo_xsav.string(), fs::path{},
                                             false, true, &resolved));
  std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> fifo_buf{};
  W7_4C_CHECK(!xendroid::ReadXsavHeaderBytesSafe(fifo_xsav, fifo_buf.data(),
                                                 fifo_buf.size()));

  // POSIX symlink rejection: direct file symlink and ancestor symlink escape.
  const fs::path file_link = savestates_dir / "link.xsav";
  fs::create_symlink(slot1, file_link, ec);
  W7_4C_CHECK(!ec);
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(file_link.string(), root, true,
                                             true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(file_link.string(), root, true,
                                             false, &resolved));
  W7_4C_CHECK(!xendroid::ReadXsavHeaderBytesSafe(file_link, fifo_buf.data(),
                                                 fifo_buf.size()));

  const fs::path dir_link = root / "savestates" / "escape_dir";
  fs::create_directory_symlink(outside_dir, dir_link, ec);
  W7_4C_CHECK(!ec);
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(
      (dir_link / "escape.xsav").string(), root, true, true, &resolved));
  W7_4C_CHECK(!xendroid::ValidateXsavJniPath(
      (dir_link / "new_escape.xsav").string(), root, true, false, &resolved));
#endif

  fs::remove_all(sandbox, ec);
}

void TestXsavJniContracts(const fs::path& root) {
  const std::string emu_java = ReadFileText(
      root / "emulator-core/src/main/java/xendroid/compose/Emulator.java");
  const std::string emu_h =
      ReadFileText(root / "emulator-core/src/main/cpp/emulator.h");
  const std::string xendroid_emu =
      ReadFileText(root / "emulator-core/src/main/cpp/xendroid_emu.cpp");
  const std::string emu_jni =
      ReadFileText(root / "emulator-core/src/main/cpp/emulator_xendroid.cpp");
  const std::string emu_session = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/EmulatorSession.kt");

  // Emulator.java: status constants 0..8, XsavInfo, and 6 native methods.
  W7_4C_CHECK(emu_java.find("public static final int XSAV_OK = 0;") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public static final int XSAV_NOT_READY = 1;") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public static final int XSAV_INVALID_PATH = 2;") !=
              std::string::npos);
  W7_4C_CHECK(
      emu_java.find(
          "public static final int XSAV_UNSUPPORTED_RESOLUTION_SCALE = 3;") !=
      std::string::npos);
  W7_4C_CHECK(
      emu_java.find("public static final int XSAV_TITLE_MISMATCH = 4;") !=
      std::string::npos);
  W7_4C_CHECK(
      emu_java.find("public static final int XSAV_CORRUPT_OR_TRUNCATED = 5;") !=
      std::string::npos);
  W7_4C_CHECK(
      emu_java.find(
          "public static final int XSAV_UNRELOCATABLE_COLD_START = 6;") !=
      std::string::npos);
  W7_4C_CHECK(
      emu_java.find("public static final int XSAV_AUDIO_PAUSE_TIMEOUT = 7;") !=
      std::string::npos);
  W7_4C_CHECK(
      emu_java.find(
          "public static final int XSAV_IO_OR_INTERNAL_ERROR = 8;") !=
      std::string::npos);

  W7_4C_CHECK(emu_java.find("public static class XsavInfo") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public int formatVersion;") != std::string::npos);
  W7_4C_CHECK(emu_java.find("public String titleId;") != std::string::npos);
  W7_4C_CHECK(emu_java.find("public long savedTimestampUnix;") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public long totalSize;") != std::string::npos);
  W7_4C_CHECK(emu_java.find("public boolean relocatable;") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public String buildTag;") != std::string::npos);
  W7_4C_CHECK(emu_java.find("public native int xsav_can_save_state();") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public native int xsav_save_file(String ") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public native int xsav_restore_file(String ") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public native int xsav_undo_restore();") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public native boolean xsav_has_undo();") !=
              std::string::npos);
  W7_4C_CHECK(
      emu_java.find("public native XsavInfo xsav_read_metadata(String ") !=
      std::string::npos);

  // emulator.h (namespace ae).
  W7_4C_CHECK(emu_h.find("XSAV_OK = 0") != std::string::npos);
  W7_4C_CHECK(emu_h.find("XSAV_IO_OR_INTERNAL_ERROR = 8") != std::string::npos);
  W7_4C_CHECK(emu_h.find("struct XsavInfoResult") != std::string::npos);
  W7_4C_CHECK(emu_h.find("extern void shutdown();") != std::string::npos);
  W7_4C_CHECK(emu_h.find("extern int32_t xsav_can_save_state();") !=
              std::string::npos);
  W7_4C_CHECK(emu_h.find("extern int32_t xsav_save_file(const std::string&") !=
              std::string::npos);
  W7_4C_CHECK(
      emu_h.find("extern int32_t xsav_restore_file(const std::string&") !=
      std::string::npos);
  W7_4C_CHECK(emu_h.find("extern int32_t xsav_undo_restore();") !=
              std::string::npos);
  W7_4C_CHECK(emu_h.find("extern bool xsav_has_undo();") != std::string::npos);
  W7_4C_CHECK(
      emu_h.find("xsav_read_metadata(const std::string& path, XsavInfoResult*") !=
      std::string::npos);

  // xendroid_emu.cpp: P0-2 serialization with LifecyclePauseController &
  // ae::shutdown(), P1-4a/b status API + path/FIFO guard, P1-8 can_save_state.
  W7_4C_CHECK(xendroid_emu.find("xsav_op_mutex") != std::string::npos);
  const std::string lifecycle_worker =
      ExtractFunctionBody(xendroid_emu, "void WorkerLoop()");
  W7_4C_CHECK(lifecycle_worker.find("xsav_op_mutex") != std::string::npos);

  const std::string shutdown_body =
      ExtractFunctionBody(xendroid_emu, "void shutdown()");
  W7_4C_CHECK(shutdown_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(shutdown_body.find("shutting_down") != std::string::npos);
  W7_4C_CHECK(shutdown_body.find("->Shutdown()") != std::string::npos);

  const std::string can_save_body =
      ExtractFunctionBody(xendroid_emu, "int32_t xsav_can_save_state(");
  W7_4C_CHECK(can_save_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(can_save_body.find("CanSaveOrRestoreStateStatus()") !=
              std::string::npos);

  const std::string save_body =
      ExtractFunctionBody(xendroid_emu, "int32_t xsav_save_file(");
  W7_4C_CHECK(save_body.find("path.empty()") != std::string::npos);
  W7_4C_CHECK(save_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(save_body.find("ValidateXsavJniPath(") != std::string::npos);
  W7_4C_CHECK(save_body.find("SaveToFileWithStatus(") != std::string::npos);

  const std::string restore_body =
      ExtractFunctionBody(xendroid_emu, "int32_t xsav_restore_file(");
  W7_4C_CHECK(restore_body.find("path.empty()") != std::string::npos);
  W7_4C_CHECK(restore_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(restore_body.find("ValidateXsavJniPath(") != std::string::npos);
  W7_4C_CHECK(restore_body.find("RestoreFromFileWithUndo(") !=
              std::string::npos);
  // P1-4a: Must NEVER call SaveUndoSnapshot() separately before validation!
  W7_4C_CHECK(restore_body.find("SaveUndoSnapshot(") == std::string::npos);

  const std::string undo_body =
      ExtractFunctionBody(xendroid_emu, "int32_t xsav_undo_restore(");
  W7_4C_CHECK(undo_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(undo_body.find("UndoLastRestoreWithStatus(") !=
              std::string::npos);

  const std::string has_undo_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_has_undo(");
  W7_4C_CHECK(has_undo_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(has_undo_body.find("has_undo_save(") != std::string::npos);

  const std::string meta_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_read_metadata(");
  W7_4C_CHECK(meta_body.find("ValidateXsavJniPath(") != std::string::npos);
  W7_4C_CHECK(meta_body.find("ReadXsavHeaderBytesSafe(") != std::string::npos);
  W7_4C_CHECK(meta_body.find("sizeof(xe::XsavEnvelopeHeader)") !=
              std::string::npos);
  W7_4C_CHECK(meta_body.find("ReadXsavMetadataFromBuffer(") !=
              std::string::npos);
  W7_4C_CHECK(meta_body.find("XXH3_64bits(") != std::string::npos);
  // Pre-boot invariant: metadata read must NOT require g_windowed_app_ref or emu!
  W7_4C_CHECK(meta_body.find("g_windowed_app_ref") == std::string::npos);

  // emulator_xendroid.cpp: RegisterNatives exact entries, cached XsavInfo IDs,
  // and P1-5 NewStringUTF OOM ExceptionCheck hygiene.
  const std::string reg_body =
      ExtractFunctionBody(emu_jni, "int register_xendroid_Emulator(");
  W7_4C_CHECK(reg_body.find("{\"xsav_can_save_state\", \"()I\"") !=
              std::string::npos);
  W7_4C_CHECK(reg_body.find("{\"xsav_save_file\", \"(Ljava/lang/String;)I\"") !=
              std::string::npos);
  W7_4C_CHECK(
      reg_body.find("{\"xsav_restore_file\", \"(Ljava/lang/String;)I\"") !=
      std::string::npos);
  W7_4C_CHECK(reg_body.find("{\"xsav_undo_restore\", \"()I\"") !=
              std::string::npos);
  W7_4C_CHECK(reg_body.find("{\"xsav_has_undo\", \"()Z\"") !=
              std::string::npos);
  W7_4C_CHECK(
      reg_body.find("{\"xsav_read_metadata\", "
                    "\"(Ljava/lang/String;)Lxendroid/compose/"
                    "Emulator$XsavInfo;\"") != std::string::npos);
  W7_4C_CHECK(reg_body.find("cache_xsav_info_jni_ids(env)") !=
              std::string::npos);

  W7_4C_CHECK(emu_jni.find("g_class_XsavInfo") != std::string::npos);
  const std::string cache_body =
      ExtractFunctionBody(emu_jni, "static void cache_xsav_info_jni_ids(");
  W7_4C_CHECK(cache_body.find("NewGlobalRef(") != std::string::npos);
  W7_4C_CHECK(cache_body.find("g_class_XsavInfo") != std::string::npos);
  W7_4C_CHECK(cache_body.find("g_ctor_XsavInfo") != std::string::npos);
  W7_4C_CHECK(cache_body.find("g_fid_XsavInfo_formatVersion") !=
              std::string::npos);
  W7_4C_CHECK(cache_body.find("g_fid_XsavInfo_titleId") != std::string::npos);
  W7_4C_CHECK(cache_body.find("g_fid_XsavInfo_savedTimestampUnix") !=
              std::string::npos);
  W7_4C_CHECK(cache_body.find("g_fid_XsavInfo_totalSize") != std::string::npos);
  W7_4C_CHECK(cache_body.find("g_fid_XsavInfo_relocatable") !=
              std::string::npos);
  W7_4C_CHECK(cache_body.find("g_fid_XsavInfo_buildTag") != std::string::npos);

  const std::string j_meta_body =
      ExtractFunctionBody(emu_jni, "j_xsav_read_metadata(");
  // Cached IDs must be used instead of per-call FindClass/GetFieldID.
  W7_4C_CHECK(j_meta_body.find("g_class_XsavInfo") != std::string::npos);
  W7_4C_CHECK(j_meta_body.find("FindClass(") == std::string::npos);
  W7_4C_CHECK(j_meta_body.find("GetFieldID(") == std::string::npos);
  // P1-5: every NewStringUTF must immediately check !j_str || ExceptionCheck().
  W7_4C_CHECK(j_meta_body.find("if (!j_title || env->ExceptionCheck())") !=
              std::string::npos);
  W7_4C_CHECK(j_meta_body.find("if (!j_tag || env->ExceptionCheck())") !=
              std::string::npos);

  for (const char* anchor :
       {"j_xsav_save_file(", "j_xsav_restore_file(", "j_xsav_read_metadata("}) {
    const std::string body = ExtractFunctionBody(emu_jni, anchor);
    W7_4C_CHECK(body.find("GetStringUTFChars(") != std::string::npos);
    W7_4C_CHECK(body.find("ReleaseStringUTFChars(") != std::string::npos);
    W7_4C_CHECK(body.find("ExceptionCheck(") != std::string::npos);
  }

  // EmulatorSession.kt: P2-5 @Volatile booted + P1-8 XsavStatus + 6 wrappers.
  W7_4C_CHECK(emu_session.find("@Volatile") != std::string::npos);
  W7_4C_CHECK(emu_session.find("@Volatile\n    var booted") !=
                  std::string::npos ||
              emu_session.find("@Volatile var booted") != std::string::npos);
  W7_4C_CHECK(emu_session.find("enum class XsavStatus") != std::string::npos);
  W7_4C_CHECK(emu_session.find("fun canSaveState(): XsavStatus") !=
              std::string::npos);
  W7_4C_CHECK(emu_session.find("fun saveState(") != std::string::npos);
  W7_4C_CHECK(emu_session.find("fun restoreState(") != std::string::npos);
  W7_4C_CHECK(emu_session.find("fun undoRestore(): XsavStatus") !=
              std::string::npos);
  W7_4C_CHECK(emu_session.find("fun hasUndoState(): Boolean") !=
              std::string::npos);
  W7_4C_CHECK(emu_session.find("fun readSaveMetadata(") != std::string::npos);
  W7_4C_CHECK(emu_session.find("Dispatchers.IO") != std::string::npos);
}

void TestAndroidPlatformCleanRoomContracts(const fs::path& root) {
  // 4C.1 + P2-8: ExitInfoFormatter + SanitizedSessionExport + SessionLogs.
  const std::string exit_fmt = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/ExitInfoFormatter.kt");
  const std::string sanitized = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/SanitizedSessionExport.kt");
  const std::string session_logs = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/SessionLogs.kt");
  W7_4C_CHECK(exit_fmt.find("LogRedactor.redact") != std::string::npos);
  W7_4C_CHECK(exit_fmt.find("Tombstones.parse") != std::string::npos);
  W7_4C_CHECK(exit_fmt.find("redactHexAddresses(") != std::string::npos);
  W7_4C_CHECK(sanitized.find("exit-info(?:-live)?\\\\.txt") !=
              std::string::npos);
  W7_4C_CHECK(sanitized.find("exit-trace-\\\\d+(?:-summary)?\\\\.txt") !=
              std::string::npos);
  W7_4C_CHECK(sanitized.find("data/(?:user/\\\\d+|data|app)") !=
              std::string::npos);
  W7_4C_CHECK(session_logs.find("collectLiveExitInfoSummary(") !=
              std::string::npos);
  W7_4C_CHECK(session_logs.find("exit-info-live.txt") != std::string::npos);
  W7_4C_CHECK(session_logs.find("@RequiresApi(Build.VERSION_CODES.R)") !=
              std::string::npos);

  // 4C.2 + P1-1 + P2-8: ProfileBootGuard wired in EmulatorHostActivity.
  const std::string boot_guard = ReadFileText(
      root / "app/src/main/java/xendroid/compose/settings/ProfileBootGuard.kt");
  const std::string host_activity = ReadFileText(
      root / "app/src/main/java/xendroid/compose/EmulatorHostActivity.kt");
  W7_4C_CHECK(boot_guard.find("PENDING_BOOT") != std::string::npos);
  W7_4C_CHECK(boot_guard.find("rolledBackFingerprint") != std::string::npos);
  W7_4C_CHECK(boot_guard.find("guestFrameMs > 0.0") != std::string::npos);
  W7_4C_CHECK(boot_guard.find("val pid: Int = 0") != std::string::npos);
  W7_4C_CHECK(boot_guard.find("fun selectMatchingEmuExitReason(") !=
              std::string::npos);
  W7_4C_CHECK(host_activity.find("ProfileBootGuard") != std::string::npos);
  W7_4C_CHECK(host_activity.find("evaluateProfileBootGuardBeforeLaunch(") !=
              std::string::npos);
  W7_4C_CHECK(host_activity.find("@Volatile private var bootCancelled") !=
              std::string::npos);
  W7_4C_CHECK(host_activity.find("@RequiresApi(Build.VERSION_CODES.R)") !=
              std::string::npos);
  const std::string quit_body =
      ExtractFunctionBody(host_activity, "private fun chooseMenuQuit(");
  W7_4C_CHECK(quit_body.find("clearPending(") != std::string::npos);
  W7_4C_CHECK(quit_body.find("Dispatchers.IO") != std::string::npos);
  const std::string cancel_body =
      ExtractFunctionBody(host_activity, "private fun cancelBoot(");
  W7_4C_CHECK(cancel_body.find("Dispatchers.IO") != std::string::npos);
  W7_4C_CHECK(cancel_body.find("clearPending(") != std::string::npos);
  const std::string destroy_body =
      ExtractFunctionBody(host_activity, "override fun onDestroy(");
  W7_4C_CHECK(destroy_body.find("isFinishing && launchFailure == null") !=
              std::string::npos);
  W7_4C_CHECK(destroy_body.find("clearPending(") != std::string::npos);

  // 4C.3 + P1-6 + P1-7 + P2-8: Bluetooth watchdog + ThermalWatch hardening.
  const std::string companion_host = ReadFileText(
      root / "app/src/main/java/xendroid/compose/companion/CompanionHost.kt");
  const std::string companion_bt = ReadFileText(
      root / "app/src/main/java/xendroid/compose/companion/CompanionBluetooth.kt");
  const std::string thermal = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/ThermalWatch.kt");
  W7_4C_CHECK(companion_host.find("supportsNativeReadTimeout") !=
              std::string::npos);
  W7_4C_CHECK(companion_host.find("handshakeWatchdog") != std::string::npos);
  W7_4C_CHECK(companion_host.find("ConcurrentHashMap.newKeySet<StreamConn>()") !=
              std::string::npos);
  W7_4C_CHECK(companion_host.find("ScheduledThreadPoolExecutor") !=
              std::string::npos);
  W7_4C_CHECK(companion_host.find("removeOnCancelPolicy = true") !=
              std::string::npos);
  W7_4C_CHECK(companion_bt.find("supportsNativeReadTimeout: Boolean = false") !=
              std::string::npos);
  W7_4C_CHECK(thermal.find("if (h == null && s == null) return null") !=
              std::string::npos);
  W7_4C_CHECK(thermal.find("lastValidHeadroom") != std::string::npos);
  W7_4C_CHECK(thermal.find("headroomCacheMs") != std::string::npos);

  // Clean-room license fence: zero PolyForm Shield symbols in any 4C/H2 file.
  for (const std::string* src :
       {&exit_fmt, &sanitized, &session_logs, &boot_guard, &companion_host,
        &companion_bt, &thermal}) {
    W7_4C_CHECK(src->find("kiwi_") == std::string::npos);
    W7_4C_CHECK(src->find("kiwi360") == std::string::npos);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path root = ResolveRepoRoot(argc, argv);
  TestXsavMetadata128ByteParsing();
  TestXsavPathGuardAndFifoSafety();
  TestXsavJniContracts(root);
  TestAndroidPlatformCleanRoomContracts(root);
  std::printf("wave7_onda4c_xsav_jni_contract_test: ALL PASS\n");
  return 0;
}
