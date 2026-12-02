// SPDX-License-Identifier: WTFPL
// Clean-room XSAV JNI path containment and non-blocking regular-file header
// reader shared between xendroid_emu.cpp and native host unit tests.

#ifndef XENDROID_XE_XSAV_JNI_GUARD_H_
#define XENDROID_XE_XSAV_JNI_GUARD_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace xendroid {

inline bool HasXsavExtension(const std::filesystem::path& path) {
  const std::string filename = path.filename().string();
  if (filename.empty() || filename == "." || filename == "..") {
    return false;
  }
  const std::string ext = path.extension().string();
  if (ext.size() != 5u || filename.size() <= ext.size()) {
    return false;
  }
  auto ascii_lower = [](unsigned char c) -> char {
    return static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
  };
  return ascii_lower(static_cast<unsigned char>(ext[0])) == '.' &&
         ascii_lower(static_cast<unsigned char>(ext[1])) == 'x' &&
         ascii_lower(static_cast<unsigned char>(ext[2])) == 's' &&
         ascii_lower(static_cast<unsigned char>(ext[3])) == 'a' &&
         ascii_lower(static_cast<unsigned char>(ext[4])) == 'v';
}

inline bool HasParentTraversal(const std::filesystem::path& path) {
  for (const auto& part : path) {
    if (part == "..") {
      return true;
    }
  }
  return false;
}

inline std::filesystem::path NormalizeDirectoryPath(std::filesystem::path p) {
  p = p.lexically_normal();
  while (!p.has_filename() && p != p.root_path() && p.has_parent_path()) {
    p = p.parent_path();
  }
  return p;
}

inline bool IsStrictlyUnderDirectory(const std::filesystem::path& candidate,
                                     const std::filesystem::path& base) {
  if (candidate.empty() || base.empty()) {
    return false;
  }
  const std::filesystem::path norm_base = NormalizeDirectoryPath(base);
  const std::filesystem::path norm_cand = NormalizeDirectoryPath(candidate);
  auto b_it = norm_base.begin();
  auto c_it = norm_cand.begin();
  for (; b_it != norm_base.end(); ++b_it, ++c_it) {
    if (c_it == norm_cand.end() || *b_it != *c_it) {
      return false;
    }
  }
  return c_it != norm_cand.end();
}

// Validates a JNI-supplied .xsav path before reading or writing:
// - non-empty, no embedded NUL, absolute, no ".." segments, ".xsav" extension
// - symlink_status / lstat check: never a symlink or FIFO; for_read requires an
//   existing regular file; for write, an existing target must be regular
// - when storage_root is non-empty (or require_root is true), the canonical
//   target must be strictly inside <storage_root>/savestates/ or
//   <storage_root>/xsav/ (catching ancestor symlink escapes too).
inline bool ValidateXsavJniPath(std::string_view raw_path,
                                const std::filesystem::path& storage_root,
                                bool require_root, bool for_read,
                                std::filesystem::path* out_path = nullptr) {
  if (raw_path.empty() || raw_path.find('\0') != std::string_view::npos) {
    return false;
  }
  const std::filesystem::path p(raw_path);
  if (!p.is_absolute() || HasParentTraversal(p) || !HasXsavExtension(p)) {
    return false;
  }

  std::error_code status_ec;
  const std::filesystem::file_status st =
      std::filesystem::symlink_status(p, status_ec);
  if (for_read) {
    if (status_ec || !std::filesystem::exists(st)) {
      return false;
    }
    if (std::filesystem::is_symlink(st) || std::filesystem::is_fifo(st) ||
        !std::filesystem::is_regular_file(st)) {
      return false;
    }
  } else {
    if (!status_ec && std::filesystem::exists(st)) {
      if (std::filesystem::is_symlink(st) || std::filesystem::is_fifo(st) ||
          !std::filesystem::is_regular_file(st)) {
        return false;
      }
    } else if (status_ec &&
               status_ec != std::errc::no_such_file_or_directory) {
      return false;
    }
  }

  std::error_code canon_ec;
  const std::filesystem::path cand_canon =
      std::filesystem::weakly_canonical(p, canon_ec);
  if (canon_ec || cand_canon.empty() || HasParentTraversal(cand_canon) ||
      !HasXsavExtension(cand_canon)) {
    return false;
  }

  if (require_root || !storage_root.empty()) {
    if (storage_root.empty()) {
      return false;
    }
    std::error_code root_ec;
    const std::filesystem::path root_canon =
        std::filesystem::weakly_canonical(storage_root, root_ec);
    if (root_ec || root_canon.empty()) {
      return false;
    }
    const std::filesystem::path allowed_savestates =
        NormalizeDirectoryPath(root_canon / "savestates");
    const std::filesystem::path allowed_xsav =
        NormalizeDirectoryPath(root_canon / "xsav");
    if (!IsStrictlyUnderDirectory(cand_canon, allowed_savestates) &&
        !IsStrictlyUnderDirectory(cand_canon, allowed_xsav)) {
      return false;
    }
  }

  if (out_path) {
    *out_path = cand_canon;
  }
  return true;
}

// Reads exactly |byte_count| leading bytes from a validated regular .xsav file.
// On POSIX/Android, uses open(O_RDONLY | O_NONBLOCK | O_NOFOLLOW) + fstat(S_ISREG)
// so a racing swap to a FIFO or symlink can never block the caller thread.
inline bool ReadXsavHeaderBytesSafe(const std::filesystem::path& safe_path,
                                    uint8_t* out_buf, size_t byte_count) {
  if (!out_buf || byte_count == 0u || safe_path.empty()) {
    return false;
  }
#if !defined(_WIN32)
  const int fd = ::open(safe_path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0) {
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    return false;
  }
  size_t total_read = 0u;
  while (total_read < byte_count) {
    const ssize_t n =
        ::read(fd, out_buf + total_read, byte_count - total_read);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fd);
      return false;
    }
    if (n == 0) {
      ::close(fd);
      return false;
    }
    total_read += static_cast<size_t>(n);
  }
  ::close(fd);
  return true;
#else
  std::error_code ec;
  const std::filesystem::file_status st =
      std::filesystem::symlink_status(safe_path, ec);
  if (ec || std::filesystem::is_symlink(st) || std::filesystem::is_fifo(st) ||
      !std::filesystem::is_regular_file(st)) {
    return false;
  }
  std::ifstream in(safe_path, std::ios::binary);
  if (!in.good()) {
    return false;
  }
  in.read(reinterpret_cast<char*>(out_buf),
          static_cast<std::streamsize>(byte_count));
  return in.gcount() == static_cast<std::streamsize>(byte_count);
#endif
}

}  // namespace xendroid

#endif  // XENDROID_XE_XSAV_JNI_GUARD_H_
