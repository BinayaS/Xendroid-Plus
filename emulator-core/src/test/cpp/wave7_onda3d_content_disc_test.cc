// Wave 7 Onda 3D (ContentManager loose dirs & secondary root, opt-in
// auto_disc_swap, XEX2 ExecutionInfo fallback, and Storage SettingsSchema
// parity) pure-logic & source-contract test suite.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#define XENIA_KERNEL_XAM_CONTENT_MANAGER_PURE_LOGIC_ONLY
#include "xenia/kernel/xam/content_manager.h"

#define XENIA_EMULATOR_PURE_LOGIC_ONLY
#include "xenia/emulator.h"

namespace {

namespace fs = std::filesystem;
namespace xam = xe::kernel::xam;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n", __FILE__,   \
                   __LINE__, #cond);                                      \
      ++g_failures;                                                       \
    }                                                                     \
  } while (false)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                   \
  do {                                                                    \
    const auto _va = (a);                                                 \
    const auto _vb = (b);                                                 \
    if (!(_va == _vb)) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s, %s)\n", __FILE__, \
                   __LINE__, #a, #b);                                     \
      ++g_failures;                                                       \
    }                                                                     \
  } while (false)

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

// Resolves the repository root whether invoked with repo root,
// emulator-core/src/main/cpp, or no argument at all.
fs::path ResolveRepoRoot(int argc, char** argv) {
  auto is_repo_root = [](const fs::path& p) {
    std::error_code ec;
    return fs::exists(
        p / "emulator-core/src/main/cpp/xenia/src/xenia/kernel/xam/"
            "content_manager.cc",
        ec);
  };
  if (argc > 1 && argv[1] && argv[1][0] != '\0') {
    fs::path arg_path = fs::path(argv[1]);
    if (is_repo_root(arg_path)) {
      return arg_path;
    }
    // Check ancestors in case argv[1] is emulator-core/src/main/cpp.
    fs::path probe = arg_path;
    for (int i = 0; i < 6; ++i) {
      if (is_repo_root(probe)) {
        return probe;
      }
      if (!probe.has_parent_path() || probe.parent_path() == probe) {
        break;
      }
      probe = probe.parent_path();
    }
  }
  fs::path probe = fs::current_path();
  for (int i = 0; i < 8; ++i) {
    if (is_repo_root(probe)) {
      return probe;
    }
    if (!probe.has_parent_path() || probe.parent_path() == probe) {
      break;
    }
    probe = probe.parent_path();
  }
  return {};
}

// -----------------------------------------------------------------------------
// 3D.1: ContentManager content_loose_dirs & content_root_secondary tests
// -----------------------------------------------------------------------------
void TestParseLooseDirList() {
  const auto empty = xam::ParseLooseDirList("");
  EXPECT_TRUE(empty.empty());

  const auto only_seps = xam::ParseLooseDirList(";;;");
  EXPECT_TRUE(only_seps.empty());

  const auto single = xam::ParseLooseDirList("/storage/emulated/0/Games");
  EXPECT_EQ(single.size(), size_t(1));
  if (single.size() == 1) {
    EXPECT_EQ(single[0], std::string("/storage/emulated/0/Games"));
  }

  const auto multi = xam::ParseLooseDirList("/a;;/b/c;");
  EXPECT_EQ(multi.size(), size_t(2));
  if (multi.size() == 2) {
    EXPECT_EQ(multi[0], std::string("/a"));
    EXPECT_EQ(multi[1], std::string("/b/c"));
  }

  const auto with_spaces =
      xam::ParseLooseDirList(";/mnt/sd/Xbox 360/TU;;/data/My DLC/");
  EXPECT_EQ(with_spaces.size(), size_t(2));
  if (with_spaces.size() == 2) {
    EXPECT_EQ(with_spaces[0], std::string("/mnt/sd/Xbox 360/TU"));
    EXPECT_EQ(with_spaces[1], std::string("/data/My DLC/"));
  }
}

void TestIsLooseContentTypeAllowlist() {
  EXPECT_TRUE(xam::IsLooseContentType(xe::XContentType::kInstaller));
  EXPECT_TRUE(xam::IsLooseContentType(xe::XContentType::kMarketplaceContent));

  // Saves and all other writable/profile types MUST NEVER be loose read-only.
  EXPECT_FALSE(xam::IsLooseContentType(xe::XContentType::kSavedGame));
  EXPECT_FALSE(xam::IsLooseContentType(xe::XContentType::kPublisher));
  EXPECT_FALSE(xam::IsLooseContentType(xe::XContentType::kProfile));
  EXPECT_FALSE(xam::IsLooseContentType(xe::XContentType::kInstalledGame));
  EXPECT_FALSE(xam::IsLooseContentType(xe::XContentType::kArcadeTitle));
  EXPECT_FALSE(xam::IsLooseContentType(xe::XContentType::kInvalid));
}

void TestPrimarySecondaryAndLoosePrecedence() {
  std::error_code ec;
  const fs::path temp_root =
      fs::temp_directory_path(ec) / "xendroid_w7_o3d_content_test";
  EXPECT_FALSE(ec);
  fs::remove_all(temp_root, ec);

  const fs::path primary = temp_root / "primary";
  const fs::path secondary = temp_root / "secondary";
  const fs::path missing_sd = temp_root / "unmounted_sdcard_does_not_exist";
  const fs::path rel_both = fs::path("0000000000000000") / "4D5308AB" /
                            "00000002";
  const fs::path rel_sec_only = fs::path("0000000000000000") / "4D5308AB" /
                                "000B0000";
  const fs::path rel_neither = fs::path("0000000000000000") / "5454082B" /
                               "00000001";
  const fs::path rel_sec_file = fs::path("0000000000000000") / "454108E6" /
                                "00000002";

  fs::create_directories(primary / rel_both, ec);
  EXPECT_FALSE(ec);
  fs::create_directories(secondary / rel_both, ec);
  EXPECT_FALSE(ec);
  fs::create_directories(secondary / rel_sec_only, ec);
  EXPECT_FALSE(ec);
  fs::create_directories((secondary / rel_sec_file).parent_path(), ec);
  EXPECT_FALSE(ec);
  {
    std::ofstream f(secondary / rel_sec_file, std::ios::binary);
    f << "not a dir";
  }

  // Primary wins when both primary and secondary have the type folder.
  EXPECT_EQ(xam::SelectContentRoot(primary, secondary, rel_both), primary);

  // Secondary wins ONLY when primary lacks the folder and secondary has a dir.
  EXPECT_EQ(xam::SelectContentRoot(primary, secondary, rel_sec_only),
            secondary);

  // Primary wins when neither exists.
  EXPECT_EQ(xam::SelectContentRoot(primary, secondary, rel_neither), primary);

  // Secondary entry that is a regular file (not a directory) is ignored.
  EXPECT_EQ(xam::SelectContentRoot(primary, secondary, rel_sec_file), primary);

  // Empty secondary or missing/unmounted SD card falls back to primary cleanly.
  EXPECT_EQ(xam::SelectContentRoot(primary, fs::path{}, rel_sec_only), primary);
  EXPECT_EQ(xam::SelectContentRoot(primary, missing_sd, rel_sec_only), primary);

  // Loose package fallback precedence:
  // Installed package (primary or secondary) wins over loose package for the
  // same (title_id, type, file_name); loose is allowed ONLY when not installed
  // and only for kInstaller/kMarketplaceContent.
  EXPECT_FALSE(xam::ShouldFallbackToLoosePackage(
      /*installed_exists=*/true, xe::XContentType::kMarketplaceContent));
  EXPECT_FALSE(xam::ShouldFallbackToLoosePackage(
      /*installed_exists=*/true, xe::XContentType::kInstaller));
  EXPECT_TRUE(xam::ShouldFallbackToLoosePackage(
      /*installed_exists=*/false, xe::XContentType::kMarketplaceContent));
  EXPECT_TRUE(xam::ShouldFallbackToLoosePackage(
      /*installed_exists=*/false, xe::XContentType::kInstaller));
  EXPECT_FALSE(xam::ShouldFallbackToLoosePackage(
      /*installed_exists=*/false, xe::XContentType::kSavedGame));

  fs::remove_all(temp_root, ec);
}

void TestContentManagerSourceContracts(const fs::path& repo_root) {
  const fs::path cm_h =
      repo_root /
      "emulator-core/src/main/cpp/xenia/src/xenia/kernel/xam/content_manager.h";
  const fs::path cm_cc =
      repo_root /
      "emulator-core/src/main/cpp/xenia/src/xenia/kernel/xam/"
      "content_manager.cc";
  const std::string h_src = ReadSourceText(cm_h);
  const std::string cc_src = ReadSourceText(cm_cc);

  // XenDroid .xd- incomplete-install filter MUST stay preserved in ListContent.
  EXPECT_TRUE(cc_src.find("starts_with(\".xd-\")") != std::string::npos);

  // Both Storage CVars defined with empty defaults.
  EXPECT_TRUE(cc_src.find("DEFINE_string(\n    content_loose_dirs, \"\"") !=
                  std::string::npos ||
              cc_src.find("DEFINE_string(content_loose_dirs, \"\"") !=
                  std::string::npos);
  EXPECT_TRUE(cc_src.find("DEFINE_path(\n    content_root_secondary, \"\"") !=
                  std::string::npos ||
              cc_src.find("DEFINE_path(content_root_secondary, \"\"") !=
                  std::string::npos);

  // Loose packages read-only mounting and helper APIs present.
  EXPECT_TRUE(h_src.find("bool read_only = false") != std::string::npos);
  EXPECT_TRUE(h_src.find("SecondaryTypeFolders") != std::string::npos);
  EXPECT_TRUE(h_src.find("LoosePackages") != std::string::npos);
  EXPECT_TRUE(h_src.find("FindLoosePackage") != std::string::npos);
  EXPECT_TRUE(cc_src.find("IsLooseContentType") != std::string::npos);

  // Legal hygiene: zero PolyForm / kiwi_ tokens.
  EXPECT_TRUE(h_src.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(cc_src.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(h_src.find("PolyForm") == std::string::npos);
  EXPECT_TRUE(cc_src.find("PolyForm") == std::string::npos);
}

// -----------------------------------------------------------------------------
// 3D.2: XEX2 ExecutionInfo parser, sibling disc candidates, & Settings parity
// -----------------------------------------------------------------------------
void PutBe32(std::vector<uint8_t>& buf, size_t offset, uint32_t value) {
  buf[offset + 0] = static_cast<uint8_t>((value >> 24) & 0xFFu);
  buf[offset + 1] = static_cast<uint8_t>((value >> 16) & 0xFFu);
  buf[offset + 2] = static_cast<uint8_t>((value >> 8) & 0xFFu);
  buf[offset + 3] = static_cast<uint8_t>(value & 0xFFu);
}

std::vector<uint8_t> BuildSyntheticXex2(uint32_t title_id, uint8_t disc_number,
                                        uint8_t disc_count,
                                        uint32_t info_offset = 0x40u) {
  const size_t total = std::max<size_t>(0x60u, size_t(info_offset) + 24u);
  std::vector<uint8_t> buf(total, 0u);
  PutBe32(buf, 0x00, 0x58455832u);  // 'XEX2'
  PutBe32(buf, 0x14, 3u);           // header_count = 3
  // Entry 0: entry point (0x00010100)
  PutBe32(buf, 0x18, 0x00010100u);
  PutBe32(buf, 0x1C, 0x82000000u);
  // Entry 1: XEX_HEADER_EXECUTION_INFO (0x00040006)
  PutBe32(buf, 0x20, 0x00040006u);
  PutBe32(buf, 0x24, info_offset);
  // Entry 2: system flags (0x00030000)
  PutBe32(buf, 0x28, 0x00030000u);
  PutBe32(buf, 0x2C, 0x00008000u);

  // xex2_opt_execution_info at info_offset (24 bytes):
  //   0x00 media_id, 0x04 version, 0x08 base_version, 0x0C title_id,
  //   0x10 platform, 0x11 exec_table, 0x12 disc_number, 0x13 disc_count,
  //   0x14 savegame_id
  PutBe32(buf, info_offset + 0x00, 0x12345678u);
  PutBe32(buf, info_offset + 0x0C, title_id);
  buf[info_offset + 0x12] = disc_number;
  buf[info_offset + 0x13] = disc_count;
  return buf;
}

void TestParseXex2ExecutionInfo() {
  uint32_t title_id = 0;
  uint8_t disc_number = 0;

  // 1. Valid synthetic big-endian XEX2 header.
  auto good = BuildSyntheticXex2(0x4D5308ABu, 2u, 3u);
  EXPECT_TRUE(
      xe::ParseXex2ExecutionInfo(good.data(), good.size(), title_id, disc_number));
  EXPECT_EQ(title_id, 0x4D5308ABu);
  EXPECT_EQ(disc_number, uint8_t(2u));

  // 2. Exact boundary: info_offset + 24 == buffer size.
  auto exact = BuildSyntheticXex2(0x454108E6u, 1u, 2u, 0x48u);
  exact.resize(0x48u + 24u);
  title_id = 0;
  disc_number = 0;
  EXPECT_TRUE(xe::ParseXex2ExecutionInfo(exact.data(), exact.size(), title_id,
                                         disc_number));
  EXPECT_EQ(title_id, 0x454108E6u);
  EXPECT_EQ(disc_number, uint8_t(1u));

  // 3. Truncated inside ExecutionInfo (1 byte short -> MUST fail cleanly).
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(exact.data(), exact.size() - 1u,
                                          title_id, disc_number));

  // 4. Null pointer / empty / < 24 bytes.
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(nullptr, 64, title_id, disc_number));
  EXPECT_FALSE(
      xe::ParseXex2ExecutionInfo(good.data(), 0, title_id, disc_number));
  EXPECT_FALSE(
      xe::ParseXex2ExecutionInfo(good.data(), 23, title_id, disc_number));

  // 5. Bad magic ('XEX1' / zeros).
  auto bad_magic = good;
  PutBe32(bad_magic, 0x00, 0x58455831u);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(bad_magic.data(), bad_magic.size(),
                                          title_id, disc_number));

  // 6. header_count == 0 or >= 256 (including overflow trap 0xFFFFFFFF).
  auto bad_count = good;
  PutBe32(bad_count, 0x14, 0u);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(bad_count.data(), bad_count.size(),
                                          title_id, disc_number));
  PutBe32(bad_count, 0x14, 256u);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(bad_count.data(), bad_count.size(),
                                          title_id, disc_number));
  PutBe32(bad_count, 0x14, 0xFFFFFFFFu);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(bad_count.data(), bad_count.size(),
                                          title_id, disc_number));

  // 7. Truncated optional header directory (header_count=10 in 64-byte buf).
  auto trunc_dir = good;
  PutBe32(trunc_dir, 0x14, 10u);
  trunc_dir.resize(64u);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(trunc_dir.data(), trunc_dir.size(),
                                          title_id, disc_number));

  // 8. Missing ExecutionInfo key.
  auto missing_key = good;
  PutBe32(missing_key, 0x20, 0x00010201u);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(
      missing_key.data(), missing_key.size(), title_id, disc_number));

  // 9. Out-of-bounds / wrapping info_offset (0xFFFFFFFFu).
  auto oob_info = good;
  PutBe32(oob_info, 0x24, 0xFFFFFFFFu);
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(oob_info.data(), oob_info.size(),
                                          title_id, disc_number));
  PutBe32(oob_info, 0x24, static_cast<uint32_t>(oob_info.size()));
  EXPECT_FALSE(xe::ParseXex2ExecutionInfo(oob_info.data(), oob_info.size(),
                                          title_id, disc_number));
}

void TestCollectSiblingDiscCandidates() {
  const fs::path dir("/games/ForzaMotorsport4");
  const fs::path current = dir / "Forza_Disc1.iso";
  const std::vector<fs::path> entries = {
      dir / "readme.txt",
      dir / "Forza_Disc3.ZAR",
      dir / "Forza_Disc1.iso",
      dir / "Forza_DLC.stfs",
      dir / "Forza_Disc2.xiso",
      dir / "Forza_Disc2_alt.ISO",
      dir / "default.xex",
      dir / "backup.iso.bak",
      dir / "Forza_Disc0.zar",
  };

  const auto candidates = xe::CollectSiblingDiscCandidates(current, entries);
  EXPECT_EQ(candidates.size(), size_t(4));
  if (candidates.size() == 4) {
    // Sorted deterministically in ascending alphabetical order, excluding
    // current_disc and non-disc extensions.
    EXPECT_EQ(candidates[0], dir / "Forza_Disc0.zar");
    EXPECT_EQ(candidates[1], dir / "Forza_Disc2.xiso");
    EXPECT_EQ(candidates[2], dir / "Forza_Disc2_alt.ISO");
    EXPECT_EQ(candidates[3], dir / "Forza_Disc3.ZAR");
  }

  // Empty directory or only current disc yields empty list.
  EXPECT_TRUE(xe::CollectSiblingDiscCandidates(current, {}).empty());
  EXPECT_TRUE(xe::CollectSiblingDiscCandidates(current, {current}).empty());
}

void TestDiscSwapAndSettingsSourceContracts(const fs::path& repo_root) {
  const fs::path emu_h =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia/emulator.h";
  const fs::path emu_cc =
      repo_root / "emulator-core/src/main/cpp/xenia/src/xenia/emulator.cc";
  const fs::path xam_cc =
      repo_root /
      "emulator-core/src/main/cpp/xenia/src/xenia/kernel/xam/xam_content.cc";
  const fs::path schema_kt =
      repo_root /
      "app/src/main/java/xendroid/compose/settings/SettingsSchema.kt";
  const fs::path desc_kt =
      repo_root /
      "app/src/main/java/xendroid/compose/settings/SettingDescriptions.kt";
  const fs::path schema_test_kt =
      repo_root /
      "app/src/test/java/xendroid/compose/settings/SettingsSchemaTest.kt";

  const std::string emu_h_src = ReadSourceText(emu_h);
  const std::string emu_cc_src = ReadSourceText(emu_cc);
  const std::string xam_cc_src = ReadSourceText(xam_cc);
  const std::string schema_src = ReadSourceText(schema_kt);
  const std::string desc_src = ReadSourceText(desc_kt);
  const std::string schema_test_src = ReadSourceText(schema_test_kt);

  // auto_disc_swap CVar MUST default to false in category "Storage".
  EXPECT_TRUE(emu_cc_src.find("DEFINE_bool(\n    auto_disc_swap, false,") !=
                  std::string::npos ||
              emu_cc_src.find("DEFINE_bool(auto_disc_swap, false,") !=
                  std::string::npos);
  EXPECT_TRUE(emu_cc_src.find("cvars::auto_disc_swap") != std::string::npos);
  EXPECT_TRUE(emu_cc_src.find("NextSiblingDiscCandidate") != std::string::npos);
  EXPECT_TRUE(emu_cc_src.find("ui::HasHostDiscSwapProvider()") !=
              std::string::npos);

  // xam_content.cc keeps ISO/ZAR extraction AND adds XEX2 ExecutionInfo fallback.
  EXPECT_TRUE(xam_cc_src.find("vfs::ExtractIsoMetadata") != std::string::npos);
  EXPECT_TRUE(xam_cc_src.find("vfs::ExtractZarMetadata") != std::string::npos);
  EXPECT_TRUE(xam_cc_src.find("ReadDiscExecutionInfoFromDefaultXex") !=
              std::string::npos);
  EXPECT_TRUE(xam_cc_src.find("ParseXex2ExecutionInfo") != std::string::npos);
  EXPECT_TRUE(xam_cc_src.find("ERROR: Wrong Disc!") != std::string::npos);

  // Kotlin SettingsSchema, SettingDescriptions, and SettingsSchemaTest parity.
  EXPECT_TRUE(schema_src.find("t(\"Storage\", \"content_loose_dirs\"") !=
              std::string::npos);
  EXPECT_TRUE(schema_src.find("t(\"Storage\", \"content_root_secondary\"") !=
              std::string::npos);
  EXPECT_TRUE(schema_src.find("b(\"Storage\", \"auto_disc_swap\"") !=
              std::string::npos);
  EXPECT_TRUE(desc_src.find("\"content_loose_dirs\" to ") != std::string::npos);
  EXPECT_TRUE(desc_src.find("\"content_root_secondary\" to ") !=
              std::string::npos);
  EXPECT_TRUE(desc_src.find("\"auto_disc_swap\" to ") != std::string::npos);
  EXPECT_TRUE(schema_test_src.find("assertEquals(205, all.size)") !=
              std::string::npos);
  EXPECT_TRUE(
      schema_test_src.find("assertEquals(143, all.count { it is Setting.Bool })") !=
      std::string::npos);
  EXPECT_TRUE(
      schema_test_src.find("assertEquals(5, all.count { it is Setting.Text })") !=
      std::string::npos);

  // Legal hygiene: zero PolyForm / kiwi_ tokens.
  EXPECT_TRUE(emu_h_src.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(emu_cc_src.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(xam_cc_src.find("kiwi_") == std::string::npos);
  EXPECT_TRUE(emu_h_src.find("PolyForm") == std::string::npos);
  EXPECT_TRUE(emu_cc_src.find("PolyForm") == std::string::npos);
  EXPECT_TRUE(xam_cc_src.find("PolyForm") == std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestParseLooseDirList();
  TestIsLooseContentTypeAllowlist();
  TestPrimarySecondaryAndLoosePrecedence();
  TestParseXex2ExecutionInfo();
  TestCollectSiblingDiscCandidates();

  const fs::path repo_root = ResolveRepoRoot(argc, argv);
  EXPECT_FALSE(repo_root.empty());
  if (!repo_root.empty()) {
    TestContentManagerSourceContracts(repo_root);
    TestDiscSwapAndSettingsSourceContracts(repo_root);
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "wave7_onda3d_content_disc_test: %d FAILED\n",
                 g_failures);
    return 1;
  }
  std::printf("wave7_onda3d_content_disc_test: ALL PASS\n");
  return 0;
}
