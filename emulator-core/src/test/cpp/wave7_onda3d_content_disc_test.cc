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

}  // namespace

int main(int argc, char** argv) {
  TestParseLooseDirList();
  TestIsLooseContentTypeAllowlist();
  TestPrimarySecondaryAndLoosePrecedence();

  const fs::path repo_root = ResolveRepoRoot(argc, argv);
  EXPECT_FALSE(repo_root.empty());
  if (!repo_root.empty()) {
    TestContentManagerSourceContracts(repo_root);
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "wave7_onda3d_content_disc_test: %d FAILED\n",
                 g_failures);
    return 1;
  }
  std::printf("wave7_onda3d_content_disc_test: ALL PASS\n");
  return 0;
}
