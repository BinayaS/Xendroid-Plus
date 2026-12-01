// Wave 7 Onda 4C — XSAV JNI bridge & Android clean-room platform contract test.
// Validates:
//   1. Standalone 128-byte XSAV v3 envelope metadata parsing via
//      xe::ReadXsavMetadataFromBuffer + XXH3_64bits (valid, no-title-id,
//      session-bound vs relocatable, bad magic, bad version, bad header size,
//      checksum corruption, truncated buffer, null out-param, and 128B file read).
//   2. Exact JNI contract across Emulator.java, emulator.h, xendroid_emu.cpp,
//      emulator_xendroid.cpp, and EmulatorSession.kt (mutex serialization,
//      null-emu safety, pre-boot 128-byte metadata read, ReleaseStringUTFChars,
//      ExceptionCheck, RegisterNatives signatures).
//   3. Android 4C clean-room integration invariants (ExitInfoFormatter /
//      SanitizedSessionExport, ProfileBootGuard, Bluetooth watchdog, ThermalWatch).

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

#define XXH_INLINE_ALL
#include "third_party/xxhash/xxhash.h"

#define XENIA_EMULATOR_PURE_LOGIC_ONLY 1
#include "xenia/emulator.h"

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

  // 9. Standalone 128-byte file prefix read (no full payload mapping required).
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
    std::ifstream in(tmp, std::ios::binary);
    W7_4C_CHECK(in.good());
    std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> prefix{};
    in.read(reinterpret_cast<char*>(prefix.data()),
            static_cast<std::streamsize>(prefix.size()));
    W7_4C_CHECK(in.gcount() == static_cast<std::streamsize>(prefix.size()));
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

  // Emulator.java: XsavInfo + 5 native methods.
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
  W7_4C_CHECK(emu_java.find("public native boolean xsav_save_file(String ") !=
              std::string::npos);
  W7_4C_CHECK(
      emu_java.find("public native boolean xsav_restore_file(String ") !=
      std::string::npos);
  W7_4C_CHECK(emu_java.find("public native boolean xsav_undo_restore();") !=
              std::string::npos);
  W7_4C_CHECK(emu_java.find("public native boolean xsav_has_undo();") !=
              std::string::npos);
  W7_4C_CHECK(
      emu_java.find("public native XsavInfo xsav_read_metadata(String ") !=
      std::string::npos);

  // emulator.h (namespace ae).
  W7_4C_CHECK(emu_h.find("struct XsavInfoResult") != std::string::npos);
  W7_4C_CHECK(emu_h.find("xsav_save_file(const std::string&") !=
              std::string::npos);
  W7_4C_CHECK(emu_h.find("xsav_restore_file(const std::string&") !=
              std::string::npos);
  W7_4C_CHECK(emu_h.find("xsav_undo_restore()") != std::string::npos);
  W7_4C_CHECK(emu_h.find("xsav_has_undo()") != std::string::npos);
  W7_4C_CHECK(
      emu_h.find("xsav_read_metadata(const std::string& path, XsavInfoResult*") !=
      std::string::npos);

  // xendroid_emu.cpp: mutex serialization, null checks, standalone 128B read.
  W7_4C_CHECK(xendroid_emu.find("xsav_op_mutex") != std::string::npos);
  const std::string save_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_save_file(");
  W7_4C_CHECK(save_body.find("path.empty()") != std::string::npos);
  W7_4C_CHECK(save_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(save_body.find("g_windowed_app_ref") != std::string::npos);
  W7_4C_CHECK(save_body.find("SaveToFile(") != std::string::npos);

  const std::string restore_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_restore_file(");
  W7_4C_CHECK(restore_body.find("path.empty()") != std::string::npos);
  W7_4C_CHECK(restore_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(restore_body.find("g_windowed_app_ref") != std::string::npos);
  W7_4C_CHECK(restore_body.find("SaveUndoSnapshot(") != std::string::npos);
  W7_4C_CHECK(restore_body.find("RestoreFromFile(") != std::string::npos);

  const std::string undo_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_undo_restore(");
  W7_4C_CHECK(undo_body.find("xsav_op_mutex") != std::string::npos);
  W7_4C_CHECK(undo_body.find("g_windowed_app_ref") != std::string::npos);
  W7_4C_CHECK(undo_body.find("UndoLastRestore(") != std::string::npos);

  const std::string has_undo_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_has_undo(");
  W7_4C_CHECK(has_undo_body.find("g_windowed_app_ref") != std::string::npos);
  W7_4C_CHECK(has_undo_body.find("has_undo_save(") != std::string::npos);

  const std::string meta_body =
      ExtractFunctionBody(xendroid_emu, "bool xsav_read_metadata(");
  W7_4C_CHECK(meta_body.find("sizeof(xe::XsavEnvelopeHeader)") !=
              std::string::npos);
  W7_4C_CHECK(meta_body.find("ReadXsavMetadataFromBuffer(") !=
              std::string::npos);
  W7_4C_CHECK(meta_body.find("XXH3_64bits(") != std::string::npos);
  // Pre-boot invariant: metadata read must NOT require g_windowed_app_ref or emu!
  W7_4C_CHECK(meta_body.find("g_windowed_app_ref") == std::string::npos);

  // emulator_xendroid.cpp: RegisterNatives exact entries + JNI hygiene.
  const std::string reg_body =
      ExtractFunctionBody(emu_jni, "int register_xendroid_Emulator(");
  W7_4C_CHECK(reg_body.find("{\"xsav_save_file\", \"(Ljava/lang/String;)Z\"") !=
              std::string::npos);
  W7_4C_CHECK(
      reg_body.find("{\"xsav_restore_file\", \"(Ljava/lang/String;)Z\"") !=
      std::string::npos);
  W7_4C_CHECK(reg_body.find("{\"xsav_undo_restore\", \"()Z\"") !=
              std::string::npos);
  W7_4C_CHECK(reg_body.find("{\"xsav_has_undo\", \"()Z\"") !=
              std::string::npos);
  W7_4C_CHECK(
      reg_body.find("{\"xsav_read_metadata\", "
                    "\"(Ljava/lang/String;)Lxendroid/compose/"
                    "Emulator$XsavInfo;\"") != std::string::npos);

  for (const char* anchor :
       {"j_xsav_save_file(", "j_xsav_restore_file(", "j_xsav_read_metadata("}) {
    const std::string body = ExtractFunctionBody(emu_jni, anchor);
    W7_4C_CHECK(body.find("GetStringUTFChars(") != std::string::npos);
    W7_4C_CHECK(body.find("ReleaseStringUTFChars(") != std::string::npos);
    W7_4C_CHECK(body.find("ExceptionCheck(") != std::string::npos);
  }

  // EmulatorSession.kt: 5 off-main-thread wrappers.
  W7_4C_CHECK(emu_session.find("fun saveStateToFile(") != std::string::npos);
  W7_4C_CHECK(emu_session.find("fun restoreStateFromFile(") !=
              std::string::npos);
  W7_4C_CHECK(emu_session.find("fun undoLastStateRestore(") !=
              std::string::npos);
  W7_4C_CHECK(emu_session.find("fun hasUndoState(") != std::string::npos);
  W7_4C_CHECK(emu_session.find("fun readSaveStateMetadata(") !=
              std::string::npos);
  W7_4C_CHECK(emu_session.find("Dispatchers.IO") != std::string::npos);
}

void TestAndroidPlatformCleanRoomContracts(const fs::path& root) {
  // 4C.1: ExitInfoFormatter + SanitizedSessionExport + SessionLogs.
  const std::string exit_fmt = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/ExitInfoFormatter.kt");
  const std::string sanitized = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/SanitizedSessionExport.kt");
  const std::string session_logs = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/SessionLogs.kt");
  W7_4C_CHECK(exit_fmt.find("LogRedactor.redact") != std::string::npos);
  W7_4C_CHECK(exit_fmt.find("Tombstones.parse") != std::string::npos);
  W7_4C_CHECK(sanitized.find("exit-info(?:-live)?\\\\.txt") !=
              std::string::npos);
  W7_4C_CHECK(sanitized.find("exit-trace-\\\\d+(?:-summary)?\\\\.txt") !=
              std::string::npos);
  W7_4C_CHECK(session_logs.find("collectLiveExitInfoSummary(") !=
              std::string::npos);
  W7_4C_CHECK(session_logs.find("exit-info-live.txt") != std::string::npos);

  // 4C.2: ProfileBootGuard wired in EmulatorHostActivity.
  const std::string boot_guard = ReadFileText(
      root / "app/src/main/java/xendroid/compose/settings/ProfileBootGuard.kt");
  const std::string host_activity = ReadFileText(
      root / "app/src/main/java/xendroid/compose/EmulatorHostActivity.kt");
  W7_4C_CHECK(boot_guard.find("PENDING_BOOT") != std::string::npos);
  W7_4C_CHECK(boot_guard.find("rolledBackFingerprint") != std::string::npos);
  W7_4C_CHECK(boot_guard.find("guestFrameMs > 0.0") != std::string::npos);
  W7_4C_CHECK(host_activity.find("ProfileBootGuard") != std::string::npos);
  W7_4C_CHECK(host_activity.find("evaluateProfileBootGuardBeforeLaunch(") !=
              std::string::npos);

  // 4C.3: Bluetooth RFCOMM watchdog + ThermalWatch hardening.
  const std::string companion_host = ReadFileText(
      root / "app/src/main/java/xendroid/compose/companion/CompanionHost.kt");
  const std::string companion_bt = ReadFileText(
      root / "app/src/main/java/xendroid/compose/companion/CompanionBluetooth.kt");
  const std::string thermal = ReadFileText(
      root / "app/src/main/java/xendroid/compose/core/ThermalWatch.kt");
  W7_4C_CHECK(companion_host.find("supportsNativeReadTimeout") !=
              std::string::npos);
  W7_4C_CHECK(companion_host.find("handshakeWatchdog") != std::string::npos);
  W7_4C_CHECK(companion_bt.find("supportsNativeReadTimeout: Boolean = false") !=
              std::string::npos);
  W7_4C_CHECK(thermal.find("if (h == null && s == null) return null") !=
              std::string::npos);

  // Clean-room license fence: zero PolyForm Shield symbols in any 4C file.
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
  TestXsavJniContracts(root);
  TestAndroidPlatformCleanRoomContracts(root);
  std::printf("wave7_onda4c_xsav_jni_contract_test: ALL PASS\n");
  return 0;
}
