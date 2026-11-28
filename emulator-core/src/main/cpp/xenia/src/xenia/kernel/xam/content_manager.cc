/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xam/content_manager.h"

#include <algorithm>
#include <atomic>
#include <functional>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/cvar.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/string.h"
#include "xenia/base/utf8.h"
#include "xenia/emulator.h"
#include "xenia/kernel/guest_scheduler.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xam/user_profile.h"
#include "xenia/kernel/xfile.h"
#include "xenia/kernel/xobject.h"
#include "xenia/vfs/devices/host_path_device.h"
#include "xenia/vfs/devices/xcontent_container_device.h"
#include "xenia/vfs/virtual_file_system.h"

DECLARE_int32(license_mask);

DEFINE_string(
    content_loose_dirs, "",
    "Folders, separated by ';', searched (with their subfolders, two levels) "
    "for title updates and downloadable content kept as package files, such "
    "as beside the game. They are used in place and never written; content "
    "installed under the content root with the same name comes first.",
    "Storage");

DEFINE_path(
    content_root_secondary, "",
    "A second content root, for content type folders (a title's updates, its "
    "downloadable content...) moved off the content root, such as to "
    "removable storage. A folder there is used while the content root has none "
    "of the same title and type, new content of that type included.",
    "Storage");

namespace xe {
namespace kernel {
namespace xam {

static const char* kGameContentHeaderDirName = "Headers";
static const char* kSpaFilename = "spa.bin";

static std::atomic<int> content_device_id_{0};

ContentPackage::ContentPackage(KernelState* kernel_state,
                               const std::string_view root_name,
                               const XCONTENT_AGGREGATE_DATA& data,
                               const std::filesystem::path& package_path,
                               const std::filesystem::path& mount_path,
                               bool read_only, const std::string_view root_path)
    : kernel_state_(kernel_state),
      root_name_(root_name),
      package_path_(package_path),
      license_(cvars::license_mask),
      read_only_(read_only) {
  device_path_ = fmt::format("\\Device\\Content\\{0}\\", ++content_device_id_);
  root_target_ = root_path.empty()
                     ? device_path_
                     : xe::utf8::join_guest_paths(device_path_, root_path);
  content_data_ = data;

  auto fs = kernel_state_->file_system();
  std::error_code ec;
  if (std::filesystem::is_directory(mount_path, ec) && !ec) {
    auto device = std::make_unique<vfs::HostPathDevice>(
        device_path_, mount_path, read_only, false, "STFS");
    mounted_ = device->Initialize();
    fs->RegisterDevice(std::move(device));
  } else {
    // A title can install content by copying the package file itself, so a
    // package is either an extracted directory or a container.
    read_only_ = true;
    auto device = vfs::XContentContainerDevice::CreateContentDevice(
        device_path_, mount_path);
    if (device && device->Initialize()) {
      license_ = device->license_mask();
      mounted_ = true;
      fs->RegisterDevice(std::move(device));
    } else {
      XELOGE("{}: Cannot mount content container {}", __func__,
             xe::path_to_utf8(mount_path));
    }
  }
}

void ContentPackage::LinkRoot() {
  linked_ = kernel_state_->file_system()->RegisterSymbolicLink(root_name_ + ":",
                                                               root_target_);
}

ContentPackage::~ContentPackage() {
  auto fs = kernel_state_->file_system();
  if (linked_) {
    fs->UnregisterSymbolicLink(root_name_ + ":");
  }
  fs->UnregisterDevice(device_path_);
}

void ContentPackage::LoadPackageLicenseMask(
    const std::filesystem::path header_path) {
  auto header = vfs::XContentContainerDevice::ReadContainerHeader(header_path);
  if (header && header->content_header.is_magic_valid()) {
    license_ = vfs::XContentContainerDevice::LicenseMaskFromHeader(*header);
    return;
  }

  std::error_code ec;
  if (!std::filesystem::exists(header_path, ec) || ec) {
    return;
  }

  auto file = xe::filesystem::OpenFile(header_path, "rb");
  if (!file) {
    return;
  }
  auto file_size = std::filesystem::file_size(header_path, ec);
  if (ec || file_size < sizeof(XCONTENT_AGGREGATE_DATA) + sizeof(license_)) {
    fclose(file);
    return;
  }

  fseek(file, sizeof(XCONTENT_AGGREGATE_DATA), SEEK_SET);
  size_t result = fread(&license_, 1, sizeof(license_), file);
  (void)result;
  fclose(file);
}

ContentManager::ContentManager(KernelState* kernel_state,
                               const std::filesystem::path& root_path)
    : kernel_state_(kernel_state), root_path_(root_path) {
  if (!cvars::content_root_secondary.empty()) {
    std::error_code ec;
    const auto resolved =
        std::filesystem::absolute(cvars::content_root_secondary, ec);
    if (!ec) {
      secondary_root_path_ = resolved;
    }
  }
}

ContentManager::~ContentManager() = default;

const std::vector<ContentManager::LoosePackage>&
ContentManager::LoosePackages() const {
  std::call_once(loose_packages_once_, [&]() {
    const std::vector<std::string> dir_strings =
        ParseLooseDirList(cvars::content_loose_dirs);
    using Type = xe::filesystem::FileInfo::Type;
    std::function<void(const std::filesystem::path&, int)> scan =
        [&](const std::filesystem::path& dir, int depth) {
          std::error_code ec;
          if (!std::filesystem::is_directory(dir, ec) || ec) {
            return;
          }
          for (const auto& info : xe::filesystem::ListFiles(dir)) {
            const std::string file_name = xe::path_to_utf8(info.name);
            if (file_name.starts_with(".xd-")) {
              continue;
            }
            const auto path = info.path / info.name;
            if (info.type == Type::kDirectory) {
              if (depth > 0) {
                scan(path, depth - 1);
              }
              continue;
            }
            // Anything else, disc images included, fails the header check.
            auto header =
                vfs::XContentContainerDevice::ReadContainerHeader(path);
            if (!header || !header->content_header.is_magic_valid()) {
              continue;
            }
            const XContentType type = header->content_metadata.content_type;
            if (!IsLooseContentType(type)) {
              continue;
            }
            if (!IsValidPackageFileName(file_name)) {
              continue;
            }
            const uint32_t title_id =
                header->content_metadata.execution_info.title_id;
            const bool duplicate = std::any_of(
                loose_packages_.begin(), loose_packages_.end(),
                [&](const LoosePackage& existing) {
                  return existing.title_id == title_id &&
                         existing.content_type == type &&
                         xe::utf8::equal_case(existing.file_name, file_name);
                });
            if (duplicate) {
              continue;
            }
            const auto data =
                vfs::XContentContainerDevice::ContentDataFromHeader(*header);
            XELOGI("Loose content: {:08X} type {:08X} {}", title_id,
                   uint32_t(type), xe::path_to_utf8(path));
            loose_packages_.push_back({title_id, type, file_name,
                                       std::u16string(data.display_name()),
                                       path});
          }
        };
    for (const auto& dir_str : dir_strings) {
      scan(xe::to_path(dir_str), 2);
    }
  });
  return loose_packages_;
}

const ContentManager::LoosePackage* ContentManager::FindLoosePackage(
    const XCONTENT_AGGREGATE_DATA& data) const {
  if (!IsLooseContentType(data.content_type)) {
    return nullptr;
  }
  uint32_t title_id = data.title_id;
  if (title_id == kCurrentlyRunningTitleId) {
    title_id = kernel_state_->title_id();
  }
  std::string file_name = data.file_name();
  if (!file_name.empty() &&
      (uint8_t(file_name[0]) & kSharedContentFileNameBit)) {
    file_name[0] = char(uint8_t(file_name[0]) & ~kSharedContentFileNameBit);
  }
  file_name = xe::string_util::trim(file_name);
  for (const auto& package : LoosePackages()) {
    if (package.title_id == title_id &&
        package.content_type == data.content_type &&
        xe::utf8::equal_case(package.file_name, file_name)) {
      return &package;
    }
  }
  return nullptr;
}

const std::filesystem::path& ContentManager::RootOf(
    const std::filesystem::path& relative) const {
  return SelectContentRoot(root_path_, secondary_root_path_, relative);
}

std::vector<std::filesystem::path> ContentManager::Roots() const {
  std::vector<std::filesystem::path> roots = {root_path_};
  if (!secondary_root_path_.empty()) {
    roots.push_back(secondary_root_path_);
  }
  return roots;
}

std::vector<std::pair<std::string, std::filesystem::path>>
ContentManager::SecondaryTypeFolders() const {
  std::vector<std::pair<std::string, std::filesystem::path>> result;
  std::error_code ec;
  if (secondary_root_path_.empty() ||
      !std::filesystem::is_directory(secondary_root_path_, ec) || ec) {
    return result;
  }
  auto add = [&](const std::filesystem::path& relative) {
    if (&RootOf(relative) == &secondary_root_path_) {
      std::string guest = xe::path_to_utf8(relative);
      std::replace(guest.begin(), guest.end(), '/', '\\');
      result.emplace_back(std::move(guest), secondary_root_path_ / relative);
    }
  };
  using Type = xe::filesystem::FileInfo::Type;
  for (const auto& xuid : xe::filesystem::ListFiles(secondary_root_path_)) {
    if (xuid.type != Type::kDirectory) {
      continue;
    }
    for (const auto& title :
         xe::filesystem::ListFiles(xuid.path / xuid.name)) {
      if (title.type != Type::kDirectory) {
        continue;
      }
      const auto title_relative = xuid.name / title.name;
      for (const auto& type :
           xe::filesystem::ListFiles(title.path / title.name)) {
        if (type.type != Type::kDirectory) {
          continue;
        }
        if (type.name == kGameContentHeaderDirName) {
          for (const auto& header :
               xe::filesystem::ListFiles(type.path / type.name)) {
            if (header.type == Type::kDirectory) {
              add(title_relative / type.name / header.name);
            }
          }
        } else {
          add(title_relative / type.name);
        }
      }
    }
  }
  return result;
}

std::filesystem::path ContentManager::ResolvePackageRoot(
    uint64_t xuid, uint32_t title_id, XContentType content_type) const {
  if (title_id == kCurrentlyRunningTitleId) {
    title_id = kernel_state_->title_id();
  }

  auto xuid_str = fmt::format("{:016X}", xuid);
  auto title_id_str = fmt::format("{:08X}", title_id);
  auto content_type_str =
      fmt::format("{:08X}", static_cast<uint32_t>(content_type));

  // Package root path:
  // content_root/xuid/title_id/content_type/
  const auto relative =
      std::filesystem::path(xuid_str) / title_id_str / content_type_str;
  return RootOf(relative) / relative;
}

// FATX is case-insensitive, so on a case-sensitive host filesystem (Linux)
// fall back to a package directory that differs only in case.
static std::filesystem::path ResolveNameInsensitive(
    const std::filesystem::path& parent, const std::string_view name) {
  std::error_code ec;
  for (const auto& child : std::filesystem::directory_iterator(parent, ec)) {
    if (xe::utf8::equal_case(xe::path_to_utf8(child.path().filename()), name)) {
      return child.path();
    }
  }
  return {};
}

// The error a package's file name fails with in FATX, if any.
static X_RESULT CheckFileName(const std::string_view name) {
  // FATX refuses "." and ".." and these characters in any component.
  constexpr std::string_view kInvalidCharacters = "\"*+,/:;<=>?|";
  size_t component_start = 0;
  for (size_t i = 0; i <= name.size(); ++i) {
    if (i < name.size() && name[i] != '\\') {
      if (uint8_t(name[i]) < 0x20 ||
          kInvalidCharacters.find(name[i]) != std::string_view::npos) {
        return X_ERROR_INVALID_NAME;
      }
      continue;
    }
    const std::string_view component =
        name.substr(component_start, i - component_start);
    if (component == "." || component == "..") {
      return X_ERROR_INVALID_NAME;
    }
    component_start = i + 1;
  }
  // A package is a file in FATX so a name with a separator in it names none.
  // Only the first byte may be non-ASCII so a name with any other doesn't
  // either.
  if (name.empty() || name.find('\\') != std::string_view::npos ||
      std::any_of(name.begin(), name.end(),
                  [](const char c) { return uint8_t(c) >= 0x80; })) {
    return X_ERROR_PATH_NOT_FOUND;
  }
  return X_ERROR_SUCCESS;
}

bool ContentManager::IsValidPackageFileName(std::string_view name) {
  return name.size() <= sizeof(XCONTENT_DATA::file_name_raw) &&
         name == xe::string_util::trim(std::string(name)) &&
         CheckFileName(name) == X_ERROR_SUCCESS;
}

X_RESULT ContentManager::ResolvePackagePath(const uint64_t xuid,
                                            const XCONTENT_AGGREGATE_DATA& data,
                                            std::filesystem::path& path,
                                            const uint32_t disc_number) const {
  std::string file_name = data.file_name();
  const bool shared =
      !file_name.empty() && (uint8_t(file_name[0]) & kSharedContentFileNameBit);
  if (shared) {
    file_name[0] = char(uint8_t(file_name[0]) & ~kSharedContentFileNameBit);
  }
  file_name = xe::string_util::trim(file_name);
  if (const X_RESULT result = CheckFileName(file_name)) {
    return result;
  }
  // The host has to keep the name as it is, which Windows doesn't for one
  // ending in a dot.
  const std::filesystem::path folder_name = xe::to_path(file_name);
  std::error_code ec;
  if (std::filesystem::absolute(root_path_ / folder_name, ec) !=
      std::filesystem::absolute(root_path_, ec) / folder_name) {
    return X_ERROR_INVALID_NAME;
  }

  // Content path:
  // content_root/title_id/content_type/data_file_name/
  auto get_package_path = [&, data, disc_number](const uint32_t title_id) {
    uint64_t used_xuid =
        (data.xuid != -1 && data.xuid != 0) ? data.xuid.get() : xuid;

    // All DLCs are stored in common directory, so we need to override xuid for
    // them and probably some other types.
    if (shared || data.content_type == XContentType::kMarketplaceContent) {
      used_xuid = 0;
    }

    auto package_root =
        ResolvePackageRoot(used_xuid, title_id, data.content_type);
    std::filesystem::path package_path = package_root / folder_name;

    std::error_code exists_ec;
    if (!std::filesystem::exists(package_path, exists_ec)) {
      auto existing = ResolveNameInsensitive(package_root, file_name);
      if (!existing.empty()) {
        package_path = existing;
      }
    }

    if (disc_number != -1) {
      std::error_code file_ec;
      if (!std::filesystem::is_regular_file(package_path, file_ec) ||
          file_ec) {
        package_path /= fmt::format("disc{:03}", disc_number);
      }
    }
    return package_path;
  };

  if (data.content_type == XContentType::kPublisher) {
    const std::unordered_set<uint32_t> title_ids =
        FindPublisherTitleIds(xuid, data.title_id);

    for (const auto& title_id : title_ids) {
      auto package_path = get_package_path(title_id);

      std::error_code pub_ec;
      if (!std::filesystem::exists(package_path, pub_ec) || pub_ec) {
        continue;
      }
      path = package_path;
      return X_ERROR_SUCCESS;
    }
  }

  // Default handling for current title
  path = get_package_path(data.title_id);
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::ResolveReadPath(const uint64_t xuid,
                                         const XCONTENT_AGGREGATE_DATA& data,
                                         std::filesystem::path& path,
                                         const uint32_t disc_number,
                                         bool* is_loose) const {
  if (is_loose) {
    *is_loose = false;
  }
  if (const X_RESULT result =
          ResolvePackagePath(xuid, data, path, disc_number)) {
    return result;
  }
  // Only reads reach a loose package: writes always resolve to the content
  // root, and installed content (primary or secondary) takes precedence.
  std::error_code ec;
  const bool installed_exists = std::filesystem::exists(path, ec) && !ec;
  if (ShouldFallbackToLoosePackage(installed_exists, data.content_type)) {
    if (const auto* package = FindLoosePackage(data)) {
      path = package->path;
      if (is_loose) {
        *is_loose = true;
      }
    }
  }
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::CheckPackageName(const uint64_t xuid,
                                          const XCONTENT_AGGREGATE_DATA& data) {
  std::filesystem::path path;
  return ResolvePackagePath(xuid, data, path);
}

static std::filesystem::path PackageHeaderPath(
    const std::filesystem::path& package_path) {
  // Header path:
  // content_root/xuid/title_id/Headers/content_type/package_name.header
  const auto content_type_path = package_path.parent_path();
  return content_type_path.parent_path() / kGameContentHeaderDirName /
         content_type_path.filename() /
         package_path.filename().concat(".header");
}

std::unordered_set<uint32_t> ContentManager::FindPublisherTitleIds(
    const uint64_t xuid, uint32_t base_title_id) const {
  if (base_title_id == kCurrentlyRunningTitleId) {
    base_title_id = kernel_state_->title_id();
  }
  std::unordered_set<uint32_t> title_ids = {};

  std::string publisher_id_regex =
      fmt::format("^{:04X}.*", static_cast<uint16_t>(base_title_id >> 16));
  // Get all publisher entries across primary and secondary roots.
  std::vector<xe::filesystem::FileInfo> publisher_entries;
  for (const auto& root : Roots()) {
    const auto xuid_dir = root / fmt::format("{:016X}", xuid);
    std::error_code dir_ec;
    if (!std::filesystem::is_directory(xuid_dir, dir_ec) || dir_ec) {
      continue;
    }
    auto entries = xe::filesystem::FilterByName(
        xe::filesystem::ListDirectories(xuid_dir),
        std::regex(publisher_id_regex));
    publisher_entries.insert(publisher_entries.end(), entries.begin(),
                             entries.end());
  }

  for (const auto& entry : publisher_entries) {
    std::filesystem::path path_to_publisher_dir =
        entry.path / entry.name /
        fmt::format("{:08X}", static_cast<uint32_t>(XContentType::kPublisher));

    std::error_code pub_ec;
    if (!std::filesystem::exists(path_to_publisher_dir, pub_ec) || pub_ec) {
      continue;
    }

    title_ids.insert(xe::string_util::from_string<uint32_t>(
        xe::path_to_utf8(entry.name), true));
  }

  // Always remove current title. It will be handled differently
  if (title_ids.count(base_title_id)) {
    title_ids.erase(base_title_id);
  }
  return title_ids;
}

std::vector<XCONTENT_AGGREGATE_DATA> ContentManager::ListContent(
    const uint32_t device_id, const uint64_t xuid, const uint32_t title_id,
    const XContentType content_type) const {
  std::vector<XCONTENT_AGGREGATE_DATA> result;

  std::unordered_set<uint32_t> title_ids = {title_id};

  if (content_type == XContentType::kPublisher) {
    title_ids = FindPublisherTitleIds(xuid, title_id);
  }

  for (const uint32_t& title_id : title_ids) {
    // Search path:
    // content_root/xuid/title_id/type_name/*
    auto package_root = ResolvePackageRoot(xuid, title_id, content_type);
    auto file_infos = xe::filesystem::ListFiles(package_root);

    for (const auto& file_info : file_infos) {
      // An install or a save unpack cut short (.xd-install-, .xd-replaced-,
      // .xd-unpack-, .xd-unpacked-) is no package.
      if (xe::path_to_utf8(file_info.name).starts_with(".xd-")) {
        continue;
      }
      XCONTENT_AGGREGATE_DATA content_data;
      if (XSUCCEEDED(ReadContentHeaderFile(file_info.path / file_info.name,
                                           xuid, title_id, content_type,
                                           content_data))) {
        result.emplace_back(std::move(content_data));
        continue;
      }

      std::u16string display_name = xe::path_to_utf16(file_info.name);
      if (file_info.type != xe::filesystem::FileInfo::Type::kDirectory) {
        // A title can install content by copying the package file itself, so
        // take the name a container carries instead of the extracted layout's
        // directory name.
        auto header = vfs::XContentContainerDevice::ReadContainerHeader(
            file_info.path / file_info.name);
        if (!header || !header->content_header.is_magic_valid()) {
          continue;
        }
        auto container_name =
            vfs::XContentContainerDevice::ContentDataFromHeader(*header)
                .display_name();
        if (!container_name.empty()) {
          display_name = container_name;
        }
      }

      content_data.device_id = device_id;
      content_data.content_type = content_type;
      content_data.set_display_name(display_name);
      content_data.set_file_name(xe::path_to_utf8(file_info.name));
      content_data.title_id = title_id;
      content_data.xuid = xuid;
      result.emplace_back(std::move(content_data));
    }

    // Loose packages, unless one installed under the same name came first.
    if (IsLooseContentType(content_type)) {
      const uint32_t resolved_title_id = title_id == kCurrentlyRunningTitleId
                                             ? kernel_state_->title_id()
                                             : title_id;
      for (const auto& package : LoosePackages()) {
        if (package.title_id != resolved_title_id ||
            package.content_type != content_type ||
            std::ranges::any_of(result, [&](const auto& listed) {
              return listed.title_id == title_id &&
                     xe::utf8::equal_case(listed.file_name(),
                                          package.file_name);
            })) {
          continue;
        }
        XCONTENT_AGGREGATE_DATA content_data;
        content_data.device_id = device_id;
        content_data.content_type = content_type;
        content_data.set_display_name(package.display_name);
        content_data.set_file_name(package.file_name);
        content_data.title_id = title_id;
        content_data.xuid = xuid;
        result.emplace_back(std::move(content_data));
      }
    }
  }
  return result;
}

std::vector<XCONTENT_AGGREGATE_DATA> ContentManager::ListContentODD(
    const uint32_t device_id, const uint64_t xuid, const uint32_t title_id,
    const XContentType content_type) const {
  std::vector<XCONTENT_AGGREGATE_DATA> result;

  auto xuid_str = fmt::format("{:016X}", xuid);
  auto title_id_str = fmt::format("{:08X}", title_id);
  auto content_type_str =
      fmt::format("{:08X}", static_cast<uint32_t>(content_type));

  const std::string game_content_path =
      fmt::format("{}\\content\\{}\\{}\\{}", kernel_state_->title_mount_path_,
                  xuid_str, title_id_str, content_type_str);

  auto entry = kernel_state_->file_system()->ResolvePath(game_content_path);

  if (!entry) {
    return {};
  }

  for (const auto& child : entry->children()) {
    XCONTENT_AGGREGATE_DATA content_data;

    content_data.device_id = device_id;
    content_data.content_type = content_type;
    content_data.set_display_name(xe::path_to_utf16(child->name()));
    content_data.set_file_name(xe::path_to_utf8(child->name()));
    content_data.title_id = title_id;
    content_data.xuid = xuid;
    result.emplace_back(std::move(content_data));
  }

  return result;
}

std::unique_ptr<ContentPackage> ContentManager::ResolvePackage(
    const std::string_view root_name, const uint64_t xuid,
    const XCONTENT_AGGREGATE_DATA& data, const uint32_t disc_number) {
  std::filesystem::path mount_path;
  bool is_loose = false;
  std::error_code ec;
  if (ResolveReadPath(xuid, data, mount_path, disc_number, &is_loose) ||
      !std::filesystem::exists(mount_path, ec) || ec) {
    return nullptr;
  }

  // Open content is matched by its package, which for an extracted multi-disc
  // directory is the package holding the discNNN directory mounted. A container
  // file (including loose packages) keeps discNNN inside its container VFS.
  std::error_code dir_ec;
  const bool is_dir = std::filesystem::is_directory(mount_path, dir_ec) &&
                      !dir_ec;
  const std::filesystem::path package_path =
      (disc_number != -1 && is_dir) ? mount_path.parent_path() : mount_path;
  const std::string container_root_path =
      (disc_number != -1 && !is_dir) ? fmt::format("disc{:03}", disc_number)
                                     : "";
  auto package = std::make_unique<ContentPackage>(
      kernel_state_, root_name, data, package_path, mount_path,
      /*read_only=*/is_loose, container_root_path);
  if (!package->is_mounted()) {
    return nullptr;
  }
  return package;
}

bool ContentManager::ContentExists(const uint64_t xuid,
                                   const XCONTENT_AGGREGATE_DATA& data) {
  std::filesystem::path path;
  std::error_code ec;
  return !ResolveReadPath(xuid, data, path) &&
         std::filesystem::exists(path, ec) && !ec;
}

X_RESULT ContentManager::WriteContentHeaderFile(const uint64_t xuid,
                                                XCONTENT_AGGREGATE_DATA data) {
  if (data.title_id == -1) {
    data.title_id = kernel_state_->title_id();
  }
  if (data.xuid == -1) {
    data.xuid = xuid;
  }

  std::filesystem::path package_path;
  if (ResolvePackagePath(xuid, data, package_path)) {
    return X_STATUS_NO_SUCH_FILE;
  }
  // The header names the package as it's stored.
  data.file_name_raw[0] =
      char(uint8_t(data.file_name_raw[0]) & ~kSharedContentFileNameBit);
  auto header_path = PackageHeaderPath(package_path);
  auto parent_path = header_path.parent_path();

  if (!std::filesystem::exists(parent_path)) {
    if (!std::filesystem::create_directories(parent_path)) {
      return X_STATUS_ACCESS_DENIED;
    }
  }

  xe::filesystem::CreateEmptyFile(header_path);

  if (std::filesystem::exists(header_path)) {
    auto file = xe::filesystem::OpenFile(header_path, "wb");
    fwrite(&data, 1, sizeof(XCONTENT_AGGREGATE_DATA), file);
    fclose(file);
    return X_STATUS_SUCCESS;
  }
  return X_STATUS_NO_SUCH_FILE;
}

X_RESULT ContentManager::ReadContentHeaderFile(
    const std::filesystem::path& package_path, const uint64_t xuid,
    const uint32_t title_id, XContentType content_type,
    XCONTENT_AGGREGATE_DATA& data) const {
  auto header_file_path = PackageHeaderPath(package_path);
  constexpr uint32_t header_size = sizeof(XCONTENT_AGGREGATE_DATA);

  if (std::filesystem::exists(header_file_path)) {
    auto file = xe::filesystem::OpenFile(header_file_path, "rb");
    if (!file) {
      return X_STATUS_NO_SUCH_FILE;
    }

    // Upstream canary rewrites the header file as the whole container header,
    // followed by the file name the save was created with.
    auto header = vfs::XContentContainerDevice::ReadContainerHeader(file);
    if (header && header->content_header.is_magic_valid()) {
      char saved_name[sizeof(XCONTENT_DATA::file_name_raw)] = {};
      fread(saved_name, 1, sizeof(saved_name), file);
      fclose(file);
      data = vfs::XContentContainerDevice::ContentDataFromHeader(*header);
      // Identify the package by its location, as listing without a header does.
      data.content_type = content_type;
      data.title_id = title_id;
      data.xuid = xuid;
      const std::string file_name = xe::path_to_utf8(package_path.filename());
      // Only a save has its name there, an extracted package has other data.
      data.set_file_name(
          content_type == XContentType::kSavedGame && saved_name[0]
              ? std::string_view(saved_name,
                                 strnlen(saved_name, sizeof(saved_name)))
              : std::string_view(file_name));
      return X_STATUS_SUCCESS;
    }
    fseek(file, 0, SEEK_SET);

    std::array<uint8_t, header_size> buffer;

    auto file_size = std::filesystem::file_size(header_file_path);
    if (file_size < header_size) {
      fclose(file);
      return X_STATUS_END_OF_FILE;
    }

    size_t result = fread(buffer.data(), 1, header_size, file);
    if (result != header_size) {
      fclose(file);
      return X_STATUS_END_OF_FILE;
    }

    fclose(file);
    std::memcpy(&data, buffer.data(), buffer.size());
    return X_STATUS_SUCCESS;
  }
  return X_STATUS_NO_SUCH_FILE;
}

X_RESULT ContentManager::CreatePackage(const uint64_t xuid,
                                       const XCONTENT_AGGREGATE_DATA& data) {
  auto global_lock = global_critical_region_.Acquire();

  std::filesystem::path package_path;
  if (const X_RESULT result = ResolvePackagePath(xuid, data, package_path)) {
    return result;
  }
  if (std::filesystem::exists(package_path)) {
    // Exists, must not!
    return X_ERROR_ALREADY_EXISTS;
  }

  if (!std::filesystem::create_directories(package_path)) {
    return X_ERROR_ACCESS_DENIED;
  }
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::CreateContent(const std::string_view root_name,
                                       const uint64_t xuid,
                                       const XCONTENT_AGGREGATE_DATA& data) {
  auto global_lock = global_critical_region_.Acquire();

  if (IsRootTaken(root_name)) {
    // Already content open with this root name.
    return X_ERROR_ALREADY_EXISTS;
  }

  if (const X_RESULT result = CreatePackage(xuid, data)) {
    return result;
  }

  auto package = ResolvePackage(root_name, xuid, data);
  if (!package) {
    return X_ERROR_ACCESS_DENIED;
  }
  package->LinkRoot();

  open_packages_.insert(
      {string_key_insensitive::create(root_name), package.release()});

  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::OpenContent(const std::string_view root_name,
                                     const uint64_t xuid,
                                     const XCONTENT_AGGREGATE_DATA& data,
                                     uint32_t& content_license,
                                     const uint32_t disc_number) {
  // A save stored as the package file itself (copied in by hand, say) mounts
  // read-only, so the title's writes to it would fail. It becomes the folder a
  // title's own saves are first, if it can (else it opens read-only). That is
  // file I/O: before the global lock, and off the guest's dispatch thread.
  if (data.content_type == XContentType::kSavedGame) {
    std::filesystem::path save_path;
    std::error_code ec;
    if (!ResolvePackagePath(xuid, data, save_path, disc_number) &&
        std::filesystem::is_regular_file(save_path, ec)) {
      // On a device of its own over the package, so not behind the title's
      // reads on the serial worker.
      kernel_state_->RunBlockingIo(
          [this, &save_path]() { UnpackPackageFile(save_path); },
          GuestScheduler::BlockingCallClass::kConcurrent);
    }
  }

  auto global_lock = global_critical_region_.Acquire();

  if (IsRootTaken(root_name)) {
    // Already content open with this root name.
    return X_ERROR_ALREADY_EXISTS;
  }

  std::filesystem::path mount_path;
  bool is_loose = false;
  if (const X_RESULT result =
          ResolveReadPath(xuid, data, mount_path, disc_number, &is_loose)) {
    return result;
  }
  std::error_code path_ec;
  const bool mount_is_dir =
      std::filesystem::is_directory(mount_path, path_ec) && !path_ec;
  const std::filesystem::path package_path =
      (disc_number != -1 && mount_is_dir) ? mount_path.parent_path()
                                          : mount_path;

  // The package can be on slow storage, so mount it on an I/O worker without
  // holding the global lock while keeping the root and package claimed.
  opening_.emplace(string_key_insensitive::create(root_name), package_path);
  global_lock.unlock();

  std::unique_ptr<ContentPackage> package;
  X_RESULT mount_result = X_ERROR_SUCCESS;
  kernel_state_->RunBlockingIo(
      [&]() {
        std::error_code ec;
        if (!std::filesystem::exists(mount_path, ec) || ec) {
          mount_result = X_ERROR_FILE_NOT_FOUND;
          return;
        }
        package = ResolvePackage(root_name, xuid, data, disc_number);
        if (!package) {
          mount_result = X_ERROR_FILE_NOT_FOUND;
          return;
        }
        // Loose container files carry their own license mask in their STFS
        // header; extracted packages keep it in their Headers/*.header file.
        if (!is_loose) {
          package->LoadPackageLicenseMask(PackageHeaderPath(package_path));
        }
      },
      GuestScheduler::BlockingCallClass::kConcurrent);

  global_lock.lock();
  opening_.erase(string_key_insensitive(root_name));
  if (mount_result) {
    return mount_result;
  }
  package->LinkRoot();

  content_license = package->GetPackageLicense();
  if (static_cast<uint32_t>(cvars::license_mask) > 0) {
    content_license |= cvars::license_mask;
  }

  // Check for SPA file in package. Check it only for DLCs
  if (data.content_type == XContentType::kMarketplaceContent) {
    std::string spa_path = fmt::format("{}:\\{}", root_name, kSpaFilename);
    auto spa_update = kernel_state_->file_system()->ResolvePath(spa_path);
    if (spa_update) {
      UpdateSpaData(spa_update);
    }
  }

  open_packages_.insert(
      {string_key_insensitive::create(root_name), package.release()});

  return X_ERROR_SUCCESS;
}

bool ContentManager::UnpackPackageFile(
    const std::filesystem::path& package_path) {
  std::lock_guard<std::mutex> unpack_lock(unpack_mutex_);
  const std::string name = xe::path_to_utf8(package_path.filename());
  const std::filesystem::path type_dir = package_path.parent_path();
  // Built aside and swapped in only when complete.
  const std::filesystem::path staging = type_dir / (".xd-unpack-" + name);
  const std::filesystem::path old_file = type_dir / (".xd-unpacked-" + name);
  std::error_code ec;
  // Another open of the same save may have unpacked it meanwhile.
  if (!std::filesystem::is_regular_file(package_path, ec) ||
      unpack_failed_.count(xe::path_to_utf8(package_path))) {
    return false;
  }
  // Room for the folder (and some slack), as an install wants.
  const uint64_t package_size = std::filesystem::file_size(package_path, ec);
  const std::filesystem::space_info space = std::filesystem::space(type_dir, ec);
  if (ec || space.available < package_size + package_size / 10) {
    XELOGE("Content: no room to unpack the package file {}", package_path);
    unpack_failed_.insert(xe::path_to_utf8(package_path));
    return false;
  }
  {
    auto device =
        vfs::XContentContainerDevice::CreateContentDevice("", package_path);
    if (!device || !device->Initialize()) {
      XELOGE("Content: cannot read the package file {}", package_path);
      unpack_failed_.insert(xe::path_to_utf8(package_path));
      return false;
    }
    std::filesystem::remove_all(staging, ec);
    ec.clear();
    std::filesystem::create_directories(staging, ec);
    std::atomic<uint64_t> progress{0};
    if (ec || vfs::VirtualFileSystem::ExtractContentFiles(
                  device.get(), staging, progress) != X_STATUS_SUCCESS) {
      XELOGE("Content: cannot unpack the package file {}", package_path);
      std::filesystem::remove_all(staging, ec);
      unpack_failed_.insert(xe::path_to_utf8(package_path));
      return false;
    }
    // The header an installed package has: the listing reads the name there.
    const std::filesystem::path header_base = type_dir.parent_path() /
                                              kGameContentHeaderDirName /
                                              type_dir.filename() / name;
    if (!std::filesystem::exists(
            header_base.parent_path() / (name + ".header"), ec)) {
      vfs::VirtualFileSystem::ExtractContentHeader(device.get(), header_base);
    }
  }
  // Outside the global critical region a title's thread may have replaced the
  // save meanwhile.
  if (!std::filesystem::is_regular_file(package_path, ec)) {
    std::filesystem::remove_all(staging, ec);
    return false;
  }
  std::filesystem::rename(package_path, old_file, ec);
  if (ec) {
    XELOGE("Content: cannot move the package file {} aside: {}", package_path,
           ec.message());
    std::filesystem::remove_all(staging, ec);
    unpack_failed_.insert(xe::path_to_utf8(package_path));
    return false;
  }
  std::filesystem::rename(staging, package_path, ec);
  if (ec) {
    XELOGE("Content: cannot put the unpacked {} in place: {}", package_path,
           ec.message());
    std::error_code back_ec;
    std::filesystem::rename(old_file, package_path, back_ec);
    if (back_ec) {
      // Neither is in place, and the save can't open: keep both for the user.
      XELOGE("Content: the package file stays at {}", old_file);
    } else {
      std::filesystem::remove_all(staging, back_ec);
    }
    unpack_failed_.insert(xe::path_to_utf8(package_path));
    return false;
  }
  std::filesystem::remove(old_file, ec);
  if (ec) {
    XELOGW("Content: cannot remove {}: {}", old_file, ec.message());
  }
  XELOGI("Content: unpacked the package file {} so the title can write to it",
         package_path);
  return true;
}

X_RESULT ContentManager::CloseContent(const std::string_view root_name) {
  auto global_lock = global_critical_region_.Acquire();

  // 415607D6 - Uses XamContentCreate with name "save", but XamContentClose with
  // "SAVE".
  auto it = open_packages_.find(string_key_insensitive(root_name));
  if (it == open_packages_.end()) {
    return X_ERROR_FILE_NOT_FOUND;
  }
  auto package = it->second;
  CloseOpenedFilesFromContent(*package);

  open_packages_.erase(it);
  delete package;

  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::GetContentThumbnail(
    const uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data,
    std::vector<uint8_t>* buffer) {
  auto global_lock = global_critical_region_.Acquire();

  std::filesystem::path package_path;
  bool is_loose = false;
  if (const X_RESULT result =
          ResolveReadPath(xuid, data, package_path, -1, &is_loose)) {
    return result;
  }
  std::error_code ec;
  const bool is_dir = std::filesystem::is_directory(package_path, ec) && !ec;
  if (is_dir) {
    auto thumb_path = package_path / vfs::kPackageThumbnailFileName;
    if (std::filesystem::exists(thumb_path, ec) && !ec) {
      auto file = xe::filesystem::OpenFile(thumb_path, "rb");
      if (!file) {
        return X_ERROR_FILE_NOT_FOUND;
      }
      size_t file_len = std::filesystem::file_size(thumb_path, ec);
      if (ec) {
        fclose(file);
        return X_ERROR_FILE_NOT_FOUND;
      }
      buffer->resize(file_len);
      size_t read =
          fread(const_cast<uint8_t*>(buffer->data()), 1, buffer->size(), file);
      (void)read;
      fclose(file);
      return X_ERROR_SUCCESS;
    }
  }

  // A deleted package leaves its header behind.
  if (!std::filesystem::exists(package_path, ec) || ec) {
    return X_ERROR_PATH_NOT_FOUND;
  }

  // Container files (including loose packages) carry the thumbnail in their
  // own header; extracted packages keep it in the Headers/*.header file.
  auto header = vfs::XContentContainerDevice::ReadContainerHeader(
      (!is_dir || is_loose) ? package_path : PackageHeaderPath(package_path));
  if (!header || !header->content_header.is_magic_valid()) {
    return X_ERROR_FILE_NOT_FOUND;
  }
  const auto& metadata = header->content_metadata;
  const uint32_t max_thumbnail_size =
      metadata.metadata_version >= 2 ? vfs::XContentMetadata::kThumbLengthV2
                                     : vfs::XContentMetadata::kThumbLengthV1;
  if (metadata.thumbnail_size == 0 ||
      metadata.thumbnail_size > max_thumbnail_size) {
    return X_ERROR_FILE_NOT_FOUND;
  }
  buffer->assign(metadata.thumbnail,
                 metadata.thumbnail + metadata.thumbnail_size);
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::SetContentThumbnail(
    const uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data,
    std::vector<uint8_t> buffer) {
  auto global_lock = global_critical_region_.Acquire();
  std::filesystem::path package_path;
  if (const X_RESULT result = ResolvePackagePath(xuid, data, package_path)) {
    return result;
  }
  std::error_code ec;
  if (!std::filesystem::exists(package_path, ec)) {
    return X_ERROR_PATH_NOT_FOUND;
  }
  if (!std::filesystem::is_directory(package_path, ec)) {
    // A package kept as one container file carries its thumbnail in its
    // header and is mounted read-only, so there is nowhere to write one.
    XELOGW("{}: {} is a container file, thumbnail not written", __func__,
           package_path);
    return X_ERROR_SUCCESS;
  }
  auto file = xe::filesystem::OpenFile(
      package_path / vfs::kPackageThumbnailFileName, "wb");
  if (!file) {
    return X_ERROR_ACCESS_DENIED;
  }
  fwrite(buffer.data(), 1, buffer.size(), file);
  fclose(file);
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::TruncateContent(const uint64_t xuid,
                                         const XCONTENT_AGGREGATE_DATA& data) {
  auto global_lock = global_critical_region_.Acquire();

  std::filesystem::path package_path;
  if (const X_RESULT result = ResolvePackagePath(xuid, data, package_path)) {
    return result;
  }
  if (IsContentOpen(package_path)) {
    return X_ERROR_SHARING_VIOLATION;
  }
  std::error_code ec;
  // A package stored as a container file becomes an empty directory.
  if (!std::filesystem::is_directory(package_path, ec)) {
    if (!std::filesystem::remove(package_path, ec) ||
        !std::filesystem::create_directory(package_path, ec)) {
      return X_ERROR_ACCESS_DENIED;
    }
    return X_ERROR_SUCCESS;
  }
  std::vector<std::filesystem::path> entries;
  for (const auto& entry :
       std::filesystem::directory_iterator(package_path, ec)) {
    if (entry.path().filename() != vfs::kPackageThumbnailFileName) {
      entries.push_back(entry.path());
    }
  }
  if (ec) {
    return X_ERROR_ACCESS_DENIED;
  }
  for (const auto& entry : entries) {
    if (std::filesystem::remove_all(entry, ec) == static_cast<uintmax_t>(-1)) {
      return X_ERROR_ACCESS_DENIED;
    }
  }
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::DeleteContent(const uint64_t xuid,
                                       const XCONTENT_AGGREGATE_DATA& data) {
  auto global_lock = global_critical_region_.Acquire();

  std::filesystem::path package_path;
  if (const X_RESULT result = ResolvePackagePath(xuid, data, package_path)) {
    return result;
  }
  if (IsContentOpen(package_path)) {
    return X_ERROR_SHARING_VIOLATION;
  }
  std::error_code ec;
  const auto removed = std::filesystem::remove_all(package_path, ec);
  if (ec) {
    return X_ERROR_ACCESS_DENIED;
  }
  if (removed > 0) {
    return X_ERROR_SUCCESS;
  } else {
    return X_ERROR_PATH_NOT_FOUND;
  }
}

std::filesystem::path ContentManager::ResolveGameUserContentPath(
    const uint64_t xuid) {
  auto xuid_str = fmt::format("{:016X}", xuid);
  auto title_id = fmt::format("{:08X}", kernel_state_->title_id());

  return root_path_ / xuid_str / kDashboardStringID / "00010000" / xuid_str /
         title_id;
}

bool ContentManager::IsRootTaken(const std::string_view root_name) const {
  auto global_lock = global_critical_region_.Acquire();
  const string_key_insensitive key(root_name);
  return open_packages_.count(key) || opening_.count(key);
}

bool ContentManager::IsContentOpen(
    const std::filesystem::path& package_path) const {
  // A name in another case, with the shared bit or for another user can reach
  // the same package so open ones are matched by their host files.
  auto same = [&](const std::filesystem::path& open_path) {
    std::error_code ec;
    return std::filesystem::equivalent(package_path, open_path, ec);
  };
  return std::ranges::any_of(open_packages_,
                             [&](const auto& content) {
                               return same(content.second->package_path());
                             }) ||
         std::ranges::any_of(opening_, [&](const auto& opening) {
           return same(opening.second);
         });
}

bool ContentManager::IsRootOpen(const std::string_view root_name) {
  auto global_lock = global_critical_region_.Acquire();
  return open_packages_.count(string_key_insensitive(root_name)) != 0;
}

void ContentManager::CloseOpenedFilesFromContent(
    const ContentPackage& package) {
  // TODO(Gliniak): Cleanup this code to care only about handles
  // related to provided content
  const std::vector<object_ref<XFile>> all_files_handles =
      kernel_state_->object_table()->GetObjectsByType<XFile>(
          XObject::Type::File);

  for (const object_ref<XFile>& file : all_files_handles) {
    std::string file_path = file->entry()->absolute_path();
    bool is_file_inside_content =
        utf8::starts_with(file_path, package.device_path());

    if (is_file_inside_content) {
      file->ReleaseHandle();
    }
  }
}

uint64_t ContentManager::GetContentTotalSpace() const {
  std::error_code ec;
  const auto drive_stats = std::filesystem::space(root_path_, ec);
  if (ec) {
    XELOGW("{}: {} (:08X)", __func__, ec.message(), ec.value());
    return 0;
  }

  return drive_stats.capacity;
}

uint64_t ContentManager::GetContentFreeSpace() const {
  std::error_code ec;
  const auto drive_stats = std::filesystem::space(root_path_, ec);
  if (ec) {
    XELOGW("{}: {} (:08X)", __func__, ec.message(), ec.value());
    return 0;
  }

  return drive_stats.free;
}

bool ContentManager::UpdateSpaData(vfs::Entry* spa_file_update) {
  vfs::File* file;
  if (spa_file_update->Open(vfs::FileAccess::kFileReadData, &file) !=
      X_STATUS_SUCCESS) {
    return false;
  }

  std::vector<uint8_t> data(spa_file_update->size());

  size_t read_bytes = 0;
  const X_STATUS read_result = file->ReadSync(
      std::span<uint8_t>(data.data(), spa_file_update->size()), 0, &read_bytes);
  // An open handle keeps the package's device alive after CloseContent.
  file->Destroy();
  if (read_result != X_STATUS_SUCCESS) {
    return false;
  }

  xam::SpaInfo new_spa_data(std::span<uint8_t>(data.data(), data.size()));
  kernel_state_->xam_state()->LoadSpaInfo(&new_spa_data);
  kernel_state_->emulator()->game_info_database()->Update(&new_spa_data);
  return true;
}

}  // namespace xam
}  // namespace kernel
}  // namespace xe
