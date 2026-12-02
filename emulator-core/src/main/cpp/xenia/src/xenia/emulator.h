/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_EMULATOR_H_
#define XENIA_EMULATOR_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace xe {

// Parses big-endian XEX2 header bytes to extract title_id and disc_number from
// optional header XEX_HEADER_EXECUTION_INFO (0x00040006). Strictly
// bounds-checked against |size| with overflow-safe arithmetic.
inline bool ParseXex2ExecutionInfo(const uint8_t* data, size_t size,
                                   uint32_t& title_id_out,
                                   uint8_t& disc_number_out) {
  if (!data || size < 24u) {
    return false;
  }
  auto read_be32 = [data, size](size_t offset) -> uint32_t {
    if (offset > size || size - offset < 4u) {
      return 0u;
    }
    return (static_cast<uint32_t>(data[offset + 0]) << 24) |
           (static_cast<uint32_t>(data[offset + 1]) << 16) |
           (static_cast<uint32_t>(data[offset + 2]) << 8) |
           static_cast<uint32_t>(data[offset + 3]);
  };
  constexpr uint32_t kXex2Magic = 0x58455832u;         // 'XEX2'
  constexpr uint32_t kExecutionInfoKey = 0x00040006u;  // ExecutionInfo
  constexpr uint32_t kMaxOptHeaderCount = 256u;
  if (read_be32(0u) != kXex2Magic) {
    return false;
  }
  const uint32_t header_count = read_be32(20u);
  if (header_count == 0u || header_count >= kMaxOptHeaderCount) {
    return false;
  }
  const size_t opt_table_bytes = static_cast<size_t>(header_count) * 8u;
  if (opt_table_bytes > size - 24u) {
    return false;
  }
  for (uint32_t i = 0; i < header_count; ++i) {
    const size_t key_offset = 24u + static_cast<size_t>(i) * 8u;
    if (read_be32(key_offset) != kExecutionInfoKey) {
      continue;
    }
    // xex2_opt_execution_info (24 bytes):
    // media_id(4), version(4), base_version(4), title_id(4), platform(1),
    // executable_table(1), disc_number(1), disc_count(1), savegame_id(4).
    const size_t info_offset = static_cast<size_t>(read_be32(key_offset + 4u));
    if (info_offset > size || size - info_offset < 24u) {
      return false;
    }
    title_id_out = read_be32(info_offset + 12u);
    disc_number_out = data[info_offset + 18u];
    return true;
  }
  return false;
}

// Filters sibling directory entries to candidate disc images (.iso, .xiso,
// .zar), excluding |current_disc|, sorted deterministically in ascending
// alphabetical order.
inline std::vector<std::filesystem::path> CollectSiblingDiscCandidates(
    const std::filesystem::path& current_disc,
    const std::vector<std::filesystem::path>& dir_entries) {
  std::vector<std::filesystem::path> candidates;
  const std::filesystem::path current_norm = current_disc.lexically_normal();
  for (const auto& entry : dir_entries) {
    if (entry == current_disc || entry.lexically_normal() == current_norm) {
      continue;
    }
    std::string ext;
    const auto ext_native = entry.extension().native();
    ext.reserve(ext_native.size());
    bool ascii_only = true;
    using UnsignedPathChar =
        std::make_unsigned_t<std::filesystem::path::value_type>;
    for (const auto ch : ext_native) {
      if (static_cast<UnsignedPathChar>(ch) > 0x7Fu) {
        ascii_only = false;
        break;
      }
      char c = static_cast<char>(ch);
      if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c - 'A' + 'a');
      }
      ext.push_back(c);
    }
    if (ascii_only && (ext == ".iso" || ext == ".xiso" || ext == ".zar")) {
      candidates.push_back(entry);
    }
  }
  std::sort(candidates.begin(), candidates.end());
  return candidates;
}

// ============================================================================
// XSAV v2 resilient versioned envelope + XXH3 integrity pre-validation
// (pure-logic header so host/WSL2/TSan tests verify exact production framing).
// ============================================================================

constexpr uint32_t MakeXsavFourCC(char a, char b, char c, char d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a)) << 24) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 8) |
         static_cast<uint32_t>(static_cast<uint8_t>(d));
}

constexpr uint32_t kXsavMagic = MakeXsavFourCC('X', 'S', 'A', 'V');
constexpr uint32_t kXsavFooterMagic = MakeXsavFourCC('X', 'E', 'N', 'D');
constexpr uint32_t kXsavSecProc = MakeXsavFourCC('P', 'R', 'O', 'C');
constexpr uint32_t kXsavSecGrfx = MakeXsavFourCC('G', 'R', 'F', 'X');
constexpr uint32_t kXsavSecAudi = MakeXsavFourCC('A', 'U', 'D', 'I');
constexpr uint32_t kXsavSecKrnl = MakeXsavFourCC('K', 'R', 'N', 'L');
constexpr uint32_t kXsavSecMemo = MakeXsavFourCC('M', 'E', 'M', 'O');

constexpr uint32_t kXsavFormatVersion = 3u;
constexpr uint32_t kXsavSectionVersion = 1u;
constexpr uint32_t kXsavExpectedSectionCount = 5u;

enum XsavHeaderFlags : uint32_t {
  kXsavFlagNone = 0u,
  kXsavFlagHasTitleId = 1u << 0,
  kXsavFlagHasSessionJitStacks = 1u << 1,
  kXsavFlagRelocatableJitStacks = 1u << 2,
};

struct XsavEnvelopeHeader {
  uint32_t magic = kXsavMagic;
  uint32_t format_version = kXsavFormatVersion;
  uint32_t header_size = sizeof(XsavEnvelopeHeader);
  uint32_t flags = kXsavFlagNone;
  uint32_t title_id = 0;
  uint32_t section_count = kXsavExpectedSectionCount;
  uint64_t total_size = 0;
  uint64_t payload_xxh3 = 0;
  uint64_t saved_timestamp_unix = 0;
  uint64_t session_code_cookie = 0;
  double clock_time_scalar = 1.0;
  uint64_t clock_tick_frequency = 50000000;
  uint64_t clock_system_time_base = 0;
  uint64_t clock_guest_tick_count = 0;
  char build_tag[32] = {};
  uint64_t header_xxh3 = 0;
};
static_assert(std::is_trivially_copyable_v<XsavEnvelopeHeader>);
static_assert(sizeof(XsavEnvelopeHeader) == 128);
static_assert(offsetof(XsavEnvelopeHeader, header_xxh3) == 120);

struct XsavSectionHeader {
  uint32_t fourcc = 0;
  uint32_t section_version = kXsavSectionVersion;
  uint64_t section_size = 0;
  uint64_t section_xxh3 = 0;
};
static_assert(std::is_trivially_copyable_v<XsavSectionHeader>);
static_assert(sizeof(XsavSectionHeader) == 24);

struct XsavEnvelopeFooter {
  uint32_t magic = kXsavFooterMagic;
  uint32_t section_count = kXsavExpectedSectionCount;
  uint64_t total_size = 0;
  uint64_t payload_xxh3 = 0;
};
static_assert(std::is_trivially_copyable_v<XsavEnvelopeFooter>);
static_assert(sizeof(XsavEnvelopeFooter) == 24);

enum class XsavValidationStatus : uint8_t {
  kOk = 0,
  kTruncated = 1,
  kInvalidMagic = 2,
  kUnsupportedFormatVersion = 3,
  kInvalidHeader = 4,
  kHeaderChecksumMismatch = 5,
  kInvalidSectionCount = 6,
  kUnexpectedSectionFourCC = 7,
  kUnsupportedSectionVersion = 8,
  kTruncatedSection = 9,
  kSectionChecksumMismatch = 10,
  kTrailingBytesBeforeFooter = 11,
  kInvalidFooter = 12,
  kPayloadChecksumMismatch = 13,
};

inline const char* XsavValidationStatusName(XsavValidationStatus status) {
  switch (status) {
    case XsavValidationStatus::kOk:
      return "ok";
    case XsavValidationStatus::kTruncated:
      return "truncated";
    case XsavValidationStatus::kInvalidMagic:
      return "invalid_magic";
    case XsavValidationStatus::kUnsupportedFormatVersion:
      return "unsupported_format_version";
    case XsavValidationStatus::kInvalidHeader:
      return "invalid_header";
    case XsavValidationStatus::kHeaderChecksumMismatch:
      return "header_checksum_mismatch";
    case XsavValidationStatus::kInvalidSectionCount:
      return "invalid_section_count";
    case XsavValidationStatus::kUnexpectedSectionFourCC:
      return "unexpected_section_fourcc";
    case XsavValidationStatus::kUnsupportedSectionVersion:
      return "unsupported_section_version";
    case XsavValidationStatus::kTruncatedSection:
      return "truncated_section";
    case XsavValidationStatus::kSectionChecksumMismatch:
      return "section_checksum_mismatch";
    case XsavValidationStatus::kTrailingBytesBeforeFooter:
      return "trailing_bytes_before_footer";
    case XsavValidationStatus::kInvalidFooter:
      return "invalid_footer";
    case XsavValidationStatus::kPayloadChecksumMismatch:
      return "payload_checksum_mismatch";
  }
  return "unknown";
}

struct XsavSectionSpan {
  uint32_t fourcc = 0;
  uint32_t section_version = 0;
  size_t payload_offset = 0;
  size_t payload_size = 0;
  uint64_t section_xxh3 = 0;
};

struct XsavParsedEnvelope {
  XsavEnvelopeHeader header{};
  std::array<XsavSectionSpan, kXsavExpectedSectionCount> sections{};
  size_t failed_section_index = 0;
};

constexpr std::array<uint32_t, kXsavExpectedSectionCount>
    kXsavCanonicalSectionOrder = {
        kXsavSecProc, kXsavSecGrfx, kXsavSecAudi, kXsavSecKrnl, kXsavSecMemo,
};

// Pre-validates the entire XSAV envelope (header magic/version/checksum,
// section framing/versions/bounds/checksums, footer, and overall payload XXH3)
// BEFORE touching any live emulator state.
template <typename HashFn>
inline XsavValidationStatus PrevalidateXsavEnvelope(
    const uint8_t* data, size_t size, HashFn&& hash_fn,
    XsavParsedEnvelope* out = nullptr) {
  XsavParsedEnvelope local{};
  XsavParsedEnvelope& parsed = out ? *out : local;
  parsed = XsavParsedEnvelope{};

  constexpr size_t kMinEnvelopeSize =
      sizeof(XsavEnvelopeHeader) + sizeof(XsavEnvelopeFooter);
  if (!data || size < kMinEnvelopeSize) {
    return XsavValidationStatus::kTruncated;
  }

  std::memcpy(&parsed.header, data, sizeof(XsavEnvelopeHeader));
  const XsavEnvelopeHeader& hdr = parsed.header;
  if (hdr.magic != kXsavMagic) {
    return XsavValidationStatus::kInvalidMagic;
  }
  if (hdr.format_version != kXsavFormatVersion) {
    return XsavValidationStatus::kUnsupportedFormatVersion;
  }
  if (hdr.header_size != sizeof(XsavEnvelopeHeader)) {
    return XsavValidationStatus::kInvalidHeader;
  }
  const uint64_t expected_hdr_hash =
      hash_fn(data, offsetof(XsavEnvelopeHeader, header_xxh3));
  if (expected_hdr_hash != hdr.header_xxh3) {
    return XsavValidationStatus::kHeaderChecksumMismatch;
  }
  if (hdr.section_count != kXsavExpectedSectionCount) {
    return XsavValidationStatus::kInvalidSectionCount;
  }
  if (hdr.total_size < kMinEnvelopeSize || hdr.total_size > size) {
    return XsavValidationStatus::kTruncated;
  }

  const size_t total_size = static_cast<size_t>(hdr.total_size);
  const size_t payload_begin = sizeof(XsavEnvelopeHeader);
  const size_t payload_end = total_size - sizeof(XsavEnvelopeFooter);

  // Verify overall payload XXH3 first, then walk and verify each section.
  const uint64_t actual_payload_hash =
      hash_fn(data + payload_begin, payload_end - payload_begin);
  if (actual_payload_hash != hdr.payload_xxh3) {
    return XsavValidationStatus::kPayloadChecksumMismatch;
  }

  size_t cursor = payload_begin;
  for (size_t i = 0; i < kXsavExpectedSectionCount; ++i) {
    parsed.failed_section_index = i;
    if (cursor > payload_end ||
        payload_end - cursor < sizeof(XsavSectionHeader)) {
      return XsavValidationStatus::kTruncatedSection;
    }
    XsavSectionHeader sec{};
    std::memcpy(&sec, data + cursor, sizeof(XsavSectionHeader));
    cursor += sizeof(XsavSectionHeader);
    if (sec.fourcc != kXsavCanonicalSectionOrder[i]) {
      return XsavValidationStatus::kUnexpectedSectionFourCC;
    }
    if (sec.section_version != kXsavSectionVersion) {
      return XsavValidationStatus::kUnsupportedSectionVersion;
    }
    if (sec.section_size > payload_end - cursor) {
      return XsavValidationStatus::kTruncatedSection;
    }
    const size_t sec_size = static_cast<size_t>(sec.section_size);
    const uint64_t actual_sec_hash = hash_fn(data + cursor, sec_size);
    if (actual_sec_hash != sec.section_xxh3) {
      return XsavValidationStatus::kSectionChecksumMismatch;
    }
    parsed.sections[i] = XsavSectionSpan{
        sec.fourcc, sec.section_version, cursor, sec_size, sec.section_xxh3};
    cursor += sec_size;
  }

  if (cursor != payload_end) {
    return XsavValidationStatus::kTrailingBytesBeforeFooter;
  }

  XsavEnvelopeFooter ftr{};
  std::memcpy(&ftr, data + payload_end, sizeof(XsavEnvelopeFooter));
  if (ftr.magic != kXsavFooterMagic ||
      ftr.section_count != hdr.section_count ||
      ftr.total_size != hdr.total_size ||
      ftr.payload_xxh3 != hdr.payload_xxh3) {
    return XsavValidationStatus::kInvalidFooter;
  }
  return XsavValidationStatus::kOk;
}

// Atomically writes [data, data + size) to |path| via sibling "<path>.tmp":
// write -> fflush -> fsync/_commit -> fclose -> atomic rename.
// On any error (including simulated mid-save failure), deletes "<path>.tmp"
// and leaves any existing file at |path| completely untouched.
inline bool WriteFileAtomically(const std::filesystem::path& path,
                                const void* data, size_t size,
                                bool fail_before_rename_for_test = false) {
  if (path.empty() || (size > 0 && !data)) {
    return false;
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  std::filesystem::path tmp_path = path;
  tmp_path += ".tmp";

  auto cleanup_tmp = [&]() {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
  };

#if defined(_WIN32)
  FILE* file = _wfopen(tmp_path.c_str(), L"wb");
#else
  FILE* file = std::fopen(tmp_path.c_str(), "wb");
#endif
  if (!file) {
    return false;
  }

  bool ok = true;
  if (size > 0) {
    ok = (std::fwrite(data, 1, size, file) == size);
  }
  if (ok) {
    ok = (std::fflush(file) == 0);
  }
  if (ok) {
#if defined(_WIN32)
    ok = (_commit(_fileno(file)) == 0);
#else
    ok = (::fsync(fileno(file)) == 0);
#endif
  }
  if (std::fclose(file) != 0) {
    ok = false;
  }
  if (!ok || fail_before_rename_for_test) {
    cleanup_tmp();
    return false;
  }

#if defined(_WIN32)
  std::filesystem::rename(tmp_path, path, ec);
  if (ec) {
    cleanup_tmp();
    return false;
  }
#else
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    cleanup_tmp();
    return false;
  }
#endif
  return true;
}

// ============================================================================
// Cold-start RestoreFromFile metadata, session-cookie safety & save-slot store
// ============================================================================

struct XsavMetadata {
  bool has_title_id = false;
  uint32_t title_id = 0;
  uint32_t format_version = 0;
  uint64_t saved_timestamp_unix = 0;
  uint64_t session_code_cookie = 0;
  uint64_t total_size = 0;
  bool has_session_jit_stacks = false;
  bool has_relocatable_jit_stacks = false;
  std::string build_tag;
};

inline XsavMetadata ExtractXsavMetadata(const XsavEnvelopeHeader& hdr) {
  XsavMetadata meta{};
  meta.has_title_id = (hdr.flags & kXsavFlagHasTitleId) != 0u;
  meta.title_id = hdr.title_id;
  meta.format_version = hdr.format_version;
  meta.saved_timestamp_unix = hdr.saved_timestamp_unix;
  meta.session_code_cookie = hdr.session_code_cookie;
  meta.total_size = hdr.total_size;
  meta.has_session_jit_stacks =
      (hdr.flags & kXsavFlagHasSessionJitStacks) != 0u;
  meta.has_relocatable_jit_stacks =
      (hdr.flags & kXsavFlagRelocatableJitStacks) != 0u;
  size_t tag_len = 0;
  while (tag_len < sizeof(hdr.build_tag) && hdr.build_tag[tag_len] != '\0') {
    ++tag_len;
  }
  meta.build_tag.assign(hdr.build_tag, tag_len);
  return meta;
}

template <typename HashFn>
inline XsavValidationStatus ReadXsavMetadataFromBuffer(
    const uint8_t* data, size_t size, HashFn&& hash_fn,
    XsavMetadata* out_meta) {
  if (!out_meta) {
    return XsavValidationStatus::kInvalidHeader;
  }
  *out_meta = XsavMetadata{};
  if (!data || size < sizeof(XsavEnvelopeHeader)) {
    return XsavValidationStatus::kTruncated;
  }
  XsavEnvelopeHeader hdr{};
  std::memcpy(&hdr, data, sizeof(hdr));
  if (hdr.magic != kXsavMagic) {
    return XsavValidationStatus::kInvalidMagic;
  }
  if (hdr.format_version != kXsavFormatVersion) {
    return XsavValidationStatus::kUnsupportedFormatVersion;
  }
  if (hdr.header_size != sizeof(XsavEnvelopeHeader)) {
    return XsavValidationStatus::kInvalidHeader;
  }
  if (hash_fn(data, offsetof(XsavEnvelopeHeader, header_xxh3)) !=
      hdr.header_xxh3) {
    return XsavValidationStatus::kHeaderChecksumMismatch;
  }
  *out_meta = ExtractXsavMetadata(hdr);
  return XsavValidationStatus::kOk;
}

// Validates build ABI tag and cross-session JIT stack compatibility BEFORE
// pausing or mutating live emulator state:
//  - Non-empty expected_build_tag must match hdr.build_tag exactly.
//  - Snapshots without captured JIT stacks are always cross-session compatible.
//  - Same-session snapshots (matching non-zero session_code_cookie) take the
//    zero-overhead direct-copy fast path.
//  - Cross-session cold-start snapshots (different process ASLR) with captured
//    A64 JIT stacks are accepted iff kXsavFlagRelocatableJitStacks is set so
//    A64Backend::RelocatePureJitStack can re-resolve every return PC safely.
inline bool ValidateXsavSessionCompatibility(
    const XsavEnvelopeHeader& hdr, uint64_t current_session_cookie,
    std::string_view expected_build_tag = "xendroid-xsav-v3") {
  if (!expected_build_tag.empty()) {
    size_t tag_len = 0;
    while (tag_len < sizeof(hdr.build_tag) && hdr.build_tag[tag_len] != '\0') {
      ++tag_len;
    }
    if (std::string_view(hdr.build_tag, tag_len) != expected_build_tag) {
      return false;
    }
  }
  if ((hdr.flags & kXsavFlagHasSessionJitStacks) == 0u) {
    return true;
  }
  if (current_session_cookie != 0u &&
      hdr.session_code_cookie == current_session_cookie) {
    return true;
  }
  return (hdr.flags & kXsavFlagRelocatableJitStacks) != 0u;
}

// Identifies mutable content:/cache: paths that may be purged or absent across
// cold-start sessions/APKs and are safe to recreate via kOpenIf when opened for
// writing during XFile::Restore.
inline bool IsColdStartRecreateablePath(std::string_view abs_path) {
  if (abs_path.empty()) {
    return false;
  }
  std::string lower;
  lower.reserve(abs_path.size());
  for (char c : abs_path) {
    if (c >= 'A' && c <= 'Z') {
      lower.push_back(static_cast<char>(c - 'A' + 'a'));
    } else if (c == '/') {
      lower.push_back('\\');
    } else {
      lower.push_back(c);
    }
  }
  return lower.starts_with("\\cache\\") ||
         lower.starts_with("\\device\\cache") ||
         lower.starts_with("\\device\\harddisk0\\partition1\\content\\") ||
         lower.starts_with("cache:") || lower.starts_with("content:");
}

// Thread-safe in-memory XSAV slot store with a dedicated "Undo Last Load"
// backup slot (PPSSPP-style foundation ready for future JNI binding).
// Copies data out under mutex so callers never hold the store lock while
// running Pause()/SaveToStream()/RestoreFromStream().
class XsavMemorySlotStore {
 public:
  void StorePrimary(std::vector<uint8_t>&& data) {
    std::lock_guard<std::mutex> lock(mutex_);
    primary_slot_ = std::move(data);
  }

  bool CopyPrimary(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (primary_slot_.empty()) {
      out.clear();
      return false;
    }
    out = primary_slot_;
    return true;
  }

  bool HasPrimary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !primary_slot_.empty();
  }

  size_t PrimarySize() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return primary_slot_.size();
  }

  void StoreUndo(std::vector<uint8_t>&& data) {
    std::lock_guard<std::mutex> lock(mutex_);
    undo_slot_ = std::move(data);
  }

  bool CopyUndo(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (undo_slot_.empty()) {
      out.clear();
      return false;
    }
    out = undo_slot_;
    return true;
  }

  bool HasUndo() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !undo_slot_.empty();
  }

  size_t UndoSize() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return undo_slot_.size();
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    primary_slot_.clear();
    undo_slot_.clear();
  }

 private:
  mutable std::mutex mutex_;
  std::vector<uint8_t> primary_slot_;
  std::vector<uint8_t> undo_slot_;
};

// Structured XSAV operation status contract shared between xe::Emulator and
// the Android JNI bridge (Track H2 / Wave 7 Onda 5 Save States UI).
enum class XsavOpStatus : int32_t {
  kOk = 0,
  kNotReady = 1,
  kInvalidPath = 2,
  kUnsupportedResolutionScale = 3,
  kTitleMismatch = 4,
  kCorruptOrTruncated = 5,
  kUnrelocatableColdStart = 6,
  kAudioPauseTimeout = 7,
  kIoOrInternalError = 8,
};

inline XsavOpStatus MapGpuRejectReasonToXsavOpStatus(
    std::string_view reject_reason) {
  if (reject_reason.find("draw_resolution_scale") != std::string_view::npos) {
    return XsavOpStatus::kUnsupportedResolutionScale;
  }
  return XsavOpStatus::kNotReady;
}

template <typename HashFn>
inline XsavOpStatus PrevalidateXsavRestoreBuffer(
    const uint8_t* data, size_t size, HashFn&& hash_fn,
    bool current_has_title_id, uint32_t current_title_id,
    uint64_t current_session_cookie, XsavParsedEnvelope* out_parsed = nullptr,
    XsavValidationStatus* out_validation = nullptr) {
  XsavParsedEnvelope local{};
  XsavParsedEnvelope& parsed = out_parsed ? *out_parsed : local;
  const XsavValidationStatus validation =
      PrevalidateXsavEnvelope(data, size, hash_fn, &parsed);
  if (out_validation) {
    *out_validation = validation;
  }
  if (validation != XsavValidationStatus::kOk) {
    return XsavOpStatus::kCorruptOrTruncated;
  }
  const bool snap_has_title_id =
      (parsed.header.flags & kXsavFlagHasTitleId) != 0u;
  if (current_has_title_id != snap_has_title_id ||
      (snap_has_title_id && parsed.header.title_id != current_title_id)) {
    return XsavOpStatus::kTitleMismatch;
  }
  if (!ValidateXsavSessionCompatibility(parsed.header,
                                        current_session_cookie)) {
    return XsavOpStatus::kUnrelocatableColdStart;
  }
  return XsavOpStatus::kOk;
}

// ============================================================================
// Fiber host-side crash symbolization helpers (#160, pure-logic for unit tests)
// ============================================================================

struct FiberCrashSymbolInfo {
  std::string module_basename;
  uint64_t module_offset = 0;
  std::string symbol_name;
  uint64_t symbol_offset = 0;
};

// Returns the filename component after the last '/' or '\\' so absolute
// Android APK/library paths (e.g. /data/app/.../libxendroid.so) never leak
// into diagnostic logs.
inline const char* ExtractModuleBasename(const char* path) {
  if (!path || !path[0]) {
    return "";
  }
  const char* last_sep = nullptr;
  for (const char* p = path; *p; ++p) {
    if (*p == '/' || *p == '\\') {
      last_sep = p;
    }
  }
  return last_sep ? (last_sep + 1) : path;
}

// Computes ASLR-independent module and symbol offsets from a raw host PC and
// platform symbol metadata (dladdr on Android/Linux, GetModuleHandle on Win32).
inline FiberCrashSymbolInfo ResolveFiberCrashSymbolInfo(
    uint64_t host_pc, uint64_t module_base, const char* module_path,
    uint64_t symbol_addr = 0, const char* symbol_name = nullptr) {
  FiberCrashSymbolInfo out;
  if (module_base && host_pc >= module_base) {
    out.module_offset = host_pc - module_base;
  }
  const char* base = ExtractModuleBasename(module_path);
  if (base && base[0]) {
    out.module_basename = base;
  }
  if (symbol_name && symbol_name[0]) {
    out.symbol_name = symbol_name;
    if (symbol_addr && host_pc >= symbol_addr) {
      out.symbol_offset = host_pc - symbol_addr;
    }
  }
  return out;
}

// Formats optional lib basename and symbol info appended inside the existing
// "(module+0x{:X}, guest lr 0x{:08X}{})" parenthetical without breaking
// existing log parsers.
inline std::string FormatFiberCrashSymbolDetails(
    const FiberCrashSymbolInfo& info) {
  std::string out;
  if (!info.module_basename.empty()) {
    out += ", lib=";
    out += info.module_basename;
  }
  if (!info.symbol_name.empty()) {
    out += ", sym=";
    out += info.symbol_name;
    if (info.symbol_offset != 0) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "+0x%llX",
                    static_cast<unsigned long long>(info.symbol_offset));
      out += buf;
    }
  }
  return out;
}

}  // namespace xe

#ifndef XENIA_EMULATOR_PURE_LOGIC_ONLY

#include <atomic>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "xenia/apu/audio_media_player.h"
#include "xenia/base/delegate.h"
#include "xenia/base/exception_handler.h"
#include "xenia/base/threading.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/game_info_database.h"
#include "xenia/kernel/util/xlast.h"
#include "xenia/memory.h"
#include "xenia/patcher/patcher.h"
#include "xenia/patcher/plugin_loader.h"
#include "xenia/ui/immediate_drawer.h"
#include "xenia/vfs/device.h"
#include "xenia/vfs/virtual_file_system.h"
#include "xenia/xbox.h"

namespace xe {
namespace apu {
class AudioSystem;
}  // namespace apu
namespace cpu {
class ExportResolver;
class Processor;
class ThreadState;
}  // namespace cpu
namespace gpu {
class GraphicsSystem;
}  // namespace gpu
namespace hid {
class InputDriver;
class InputSystem;
}  // namespace hid
namespace ui {
class ImGuiDrawer;
class Window;
}  // namespace ui
}  // namespace xe

namespace xe {

constexpr fourcc_t kEmulatorSaveSignature = make_fourcc("XSAV");
constexpr uint32_t kEmulatorSaveVersion = kXsavFormatVersion;
static_assert(kEmulatorSaveSignature == kXsavMagic);
static constexpr std::string_view kDefaultGameSymbolicLink = "GAME:";
static constexpr std::string_view kDefaultPartitionSymbolicLink = "D:";
static constexpr std::string_view kDefaultUpdateSymbolicLink = "UPDATE:";

// The main type that runs the whole emulator.
// This is responsible for initializing and managing all the various subsystems.
class Emulator {
 public:
  // This is the class for the top-level callbacks. They may be called in an
  // undefined order, so among them there must be no dependencies on each other,
  // especially hierarchical ones. If hierarchical handling is needed, for
  // instance, if a specific implementation of a subsystem needs to handle
  // changes, but the entire implementation must be reloaded, the implementation
  // in this example _must not_ register / unregister its own callback - rather,
  // the proper ordering and hierarchy should be constructed in a single
  // callback (in this example, for the whole subsystem).
  //
  explicit Emulator(const std::filesystem::path& command_line,
                    const std::filesystem::path& storage_root,
                    const std::filesystem::path& content_root,
                    const std::filesystem::path& cache_root);
  ~Emulator();

  // Full command line used when launching the process.
  const std::filesystem::path& command_line() const { return command_line_; }

  // Folder persistent internal emulator data is stored in.
  const std::filesystem::path& storage_root() const { return storage_root_; }

  // Folder guest content is stored in.
  const std::filesystem::path& content_root() const { return content_root_; }

  // Folder files safe to remove without significant side effects are stored in.
  const std::filesystem::path& cache_root() const { return cache_root_; }

  // Host path of the most recently launched title.
  const std::filesystem::path& last_launch_path() const {
    return last_launch_path_;
  }

  // Name of the title in the default language.
  const std::string& title_name() const { return title_name_; }

  // Version of the title as a string.
  const std::string& title_version() const { return title_version_; }

  // Currently running title ID
  uint32_t title_id() const {
    return !title_id_.has_value() ? 0 : title_id_.value();
  }

  // Are we currently running a title?
  bool is_title_open() const { return title_id_.has_value(); }

  uint32_t main_thread_id();

  // Window used for displaying graphical output. Can be null.
  ui::Window* display_window() const { return display_window_; }

  // ImGui drawer for various kinds of dialogs requested by the guest. Can be
  // null.
  ui::ImGuiDrawer* imgui_drawer() const { return imgui_drawer_; }

  // Guest memory system modelling the RAM (both virtual and physical) of the
  // system.
  Memory* memory() const { return memory_.get(); }

  // Virtualized processor that can execute PPC code.
  cpu::Processor* processor() const { return processor_.get(); }

  // Audio hardware emulation for decoding and playback.
  apu::AudioSystem* audio_system() const { return audio_system_.get(); }

  // Xbox media player (XMP) emulation for WMA and MP3 playback.
  apu::AudioMediaPlayer* audio_media_player() const {
    return audio_media_player_.get();
  }

  // GPU emulation for command list processing.
  gpu::GraphicsSystem* graphics_system() const {
    return graphics_system_.get();
  }

  // Human-interface Device (HID) adapters for controllers.
  hid::InputSystem* input_system() const { return input_system_.get(); }

  // Kernel function export table used to resolve exports when JITing code.
  cpu::ExportResolver* export_resolver() const {
    return export_resolver_.get();
  }

  // File systems mapped to disc images, folders, etc for games and save data.
  vfs::VirtualFileSystem* file_system() const { return file_system_.get(); }

  // The 'kernel', tracking all kernel objects and other state.
  // This is effectively the guest operating system.
  kernel::KernelState* kernel_state() const { return kernel_state_.get(); }

  patcher::Patcher* patcher() const { return patcher_.get(); }

  patcher::PluginLoader* plugin_loader() const { return plugin_loader_.get(); }

  kernel::util::GameInfoDatabase* game_info_database() const {
    return game_info_database_.get();
  }
  // Bare-essentials init: memory, cpu, vfs, kernel state, input system shell.
  // Stores the subsystem factories but does not create graphics/audio or
  // attach input drivers — call SetupSubsystems for that, after any per-game
  // cvar overrides are in place.
  X_STATUS Setup(
      ui::Window* display_window, ui::ImGuiDrawer* imgui_drawer,
      bool require_cpu_backend,
      std::function<std::unique_ptr<apu::AudioSystem>(cpu::Processor*)>
          audio_system_factory,
      std::function<std::unique_ptr<gpu::GraphicsSystem>()>
          graphics_system_factory,
      std::function<std::vector<std::unique_ptr<hid::InputDriver>>(ui::Window*)>
          input_driver_factory);

  // Creates and starts graphics_system + audio_system from stored factories,
  // and attaches input drivers. Call after Setup and after any per-game cvar
  // overrides have been loaded.
  X_STATUS SetupSubsystems();

  // Tears down graphics_system, audio_system, and input drivers. The bare
  // emulator (kernel, vfs, input_system shell) stays alive.
  void ShutdownSubsystems();

  // gpu/apu cvar values the live subsystems were built with; empty before
  // first SetupSubsystems. Used to detect a backend change driven by per-game
  // overrides so the next launch can route through a fresh process.
  const std::string& active_gpu_backend() const { return active_gpu_backend_; }
  const std::string& active_apu_backend() const { return active_apu_backend_; }

  // Tears down all subsystems. Called by the destructor and by RelaunchTitle.
  void Shutdown();

  // Mounts scratch, cache, and devkit drives based on cvars.
  void MountStandardDrives();

  // Terminates the currently running title.
  X_STATUS TerminateTitle();

  const std::unique_ptr<vfs::Device> CreateVfsDevice(
      const std::filesystem::path& path, const std::string_view mount_path);

  X_STATUS MountPath(const std::filesystem::path& path,
                     const std::string_view mount_path);

  enum class FileSignatureType {
    XEX1,
    XEX2,
    ELF,
    CON,
    LIVE,
    PIRS,
    XISO,
    ZAR,
    EXE,
    Unknown
  };

  // Determine the executable signature
  FileSignatureType GetFileSignature(const std::filesystem::path& path);

  // Launches a game from the given file path.
  // This will attempt to infer the type of the given file (such as an iso, etc)
  // using heuristics.
  X_STATUS LaunchPath(const std::filesystem::path& path);

  // Launches a game from a .xex file by mounting the containing folder as if it
  // was an extracted STFS container.
  X_STATUS LaunchXexFile(const std::filesystem::path& path);

  // Launches a game from a disc image file (.iso, etc).
  X_STATUS LaunchDiscImage(const std::filesystem::path& path);

  // Launches a game from a disc archive file (.zar, etc).
  X_STATUS LaunchDiscArchive(const std::filesystem::path& path);

  // Launches a game from an STFS container file.
  X_STATUS LaunchStfsContainer(const std::filesystem::path& path);

  X_STATUS LaunchDefaultModule(const std::filesystem::path& path);
  enum class InstallState : uint8_t {
    preparing,
    pending,
    installing,
    installed,
    failed
  };

  constexpr static std::string_view installStateStringName[5] = {
      "Preparing", "Pending", "Installing", "Success", "Failed"};

  struct ContentInstallEntry {
    ContentInstallEntry(std::filesystem::path path) : path_(path) {};

    // Move constructor
    ContentInstallEntry(ContentInstallEntry&& other) noexcept
        : name_(std::move(other.name_)),
          path_(std::move(other.path_)),
          data_installation_path_(std::move(other.data_installation_path_)),
          header_installation_path_(std::move(other.header_installation_path_)),
          content_size_(other.content_size_.load()),
          currently_installed_size_(other.currently_installed_size_.load()),
          content_type_(other.content_type_),
          installation_state_(other.installation_state_),
          installation_result_(other.installation_result_),
          installation_error_message_(
              std::move(other.installation_error_message_)),
          icon_data_(std::move(other.icon_data_)),
          cancelled_(other.cancelled_.load()),
          mutex_(std::move(other.mutex_)) {}

    // Move assignment
    ContentInstallEntry& operator=(ContentInstallEntry&& other) noexcept {
      if (this != &other) {
        name_ = std::move(other.name_);
        path_ = std::move(other.path_);
        data_installation_path_ = std::move(other.data_installation_path_);
        header_installation_path_ = std::move(other.header_installation_path_);
        content_size_.store(other.content_size_.load());
        currently_installed_size_.store(other.currently_installed_size_.load());
        content_type_ = other.content_type_;
        installation_state_ = other.installation_state_;
        installation_result_ = other.installation_result_;
        installation_error_message_ =
            std::move(other.installation_error_message_);
        icon_data_ = std::move(other.icon_data_);
        cancelled_.store(other.cancelled_.load());
        mutex_ = std::move(other.mutex_);
      }
      return *this;
    }

    // Delete copy constructor and copy assignment
    ContentInstallEntry(const ContentInstallEntry&) = delete;
    ContentInstallEntry& operator=(const ContentInstallEntry&) = delete;

    std::string name_{};
    std::filesystem::path path_;
    std::filesystem::path data_installation_path_;
    std::filesystem::path header_installation_path_;

    std::atomic<uint64_t> content_size_{0};
    std::atomic<uint64_t> currently_installed_size_{0};
    XContentType content_type_{};

    InstallState installation_state_{};
    X_STATUS installation_result_{};
    std::string installation_error_message_{};

    std::vector<uint8_t> icon_data_;
    std::atomic<bool> cancelled_{false};

    // Guards every non-atomic field the install thread writes and Tick reads.
    std::unique_ptr<std::mutex> mutex_ = std::make_unique<std::mutex>();
  };

  // Migrates data from content to content/xuid with respect to common data.
  X_STATUS DataMigration(const uint64_t xuid);

  X_STATUS ProcessContentPackageHeader(const std::filesystem::path& path,
                                       ContentInstallEntry& installation_info);

  // Extract content of package to content specific directory.
  X_STATUS InstallContentPackage(const std::filesystem::path& path,
                                 ContentInstallEntry& installation_info);

#if XE_PLATFORM_xendroid
  // Walk an already-mounted disc device's VFS and pack every file/dir straight
  // into a verified .zar at outputFile (no host temp extraction). The caller
  // (JNI layer) owns the device + its backing real-path mmap lifetime.
  // Returns X_STATUS_SUCCESS only if the archive was created AND verified; on
  // any failure the (possibly partial) .zar is removed so the SAFE-replace gate
  // never sees a bad archive.
  // progress_total/progress_done (if given) are filled for a determinate UI bar:
  // total = sum of the disc's file bytes (set up front), done = bytes packed so far.
  X_STATUS CompressDiscToZarchive(vfs::Device* device,
                                  const std::filesystem::path& outputFile,
                                  std::atomic<uint64_t>* progress_done = nullptr,
                                  std::atomic<uint64_t>* progress_total = nullptr);

  struct PackContext {
    std::filesystem::path outputFilePath;
    std::ofstream currentOutputFile;
    bool hasError{false};
  };
#endif

  using XsavOpStatus = ::xe::XsavOpStatus;

  void Pause();
  void Resume();
  bool is_paused() const { return paused_; }
  XsavOpStatus CanSaveOrRestoreStateStatus() const;
  bool SaveToStream(ByteStream* stream);
  bool RestoreFromStream(ByteStream* stream);
  bool SaveToMemory();
  bool RestoreFromMemory(bool capture_undo = false);
  bool SaveUndoSnapshot();
  bool UndoLastRestore();
  void ClearInMemorySaves();
  bool has_in_memory_save() const { return xsav_slots_.HasPrimary(); }
  bool has_undo_save() const { return xsav_slots_.HasUndo(); }
  bool SaveToFile(const std::filesystem::path& path);
  XsavOpStatus SaveToFileWithStatus(const std::filesystem::path& path);
  bool RestoreFromFile(const std::filesystem::path& path);
  XsavOpStatus RestoreFromFileWithUndo(const std::filesystem::path& path,
                                       bool save_undo_before_restore);
  XsavOpStatus UndoLastRestoreWithStatus();
  bool ReadXsavFileMetadata(const std::filesystem::path& path,
                            XsavMetadata* out) const;
  uint64_t xsav_session_cookie() const { return xsav_session_cookie_; }
  void EnqueueXsavCommand(const char* raw_cmd);
  void EnqueueMarkPause(const char* latched_mark);

  // Full in-process relaunch: terminates threads, Shutdown(), Setup(),
  // then launches with new params. Must be called from a non-guest thread.
  void RelaunchTitle(const std::string& host_path,
                     const std::string& launch_module, uint32_t launch_flags,
                     std::vector<uint8_t> launch_data
#if XE_PLATFORM_xendroid
                     ,
                     // thread_id of the parked guest caller (the XThread that
                     // called XamLoaderLaunchTitle and now sleeps forever). The
                     // join barrier must skip it — GetCurrentThread() is null on
                     // this detached thread so it can't be self-discovered.
                     uint32_t caller_thread_id = 0
#endif
  );

  // Stops the current title and returns the kernel to a fresh, idle state
  // (no title loaded). Must be called from a non-guest thread.
  void ResetTitle();

  struct TitleDisc {
    std::string label;
    std::filesystem::path path;
  };
  // The app sets these so the core can reach the game library it can't include.
  using DiscProvider = std::function<std::vector<TitleDisc>(uint32_t title_id)>;
  void set_disc_provider(DiscProvider provider) {
    disc_provider_ = std::move(provider);
  }

  using DiscRecorder =
      std::function<void(uint32_t title_id, const std::string& label,
                         const std::filesystem::path& path)>;
  void set_disc_recorder(DiscRecorder recorder) {
    disc_recorder_ = std::move(recorder);
  }
  void RecordDisc(uint32_t title_id, const std::string& label,
                  const std::filesystem::path& path) {
    if (disc_recorder_) {
      disc_recorder_(title_id, label, path);
    }
  }

  // The game can request another title to be loaded. requested_disc_number is
  // passed through only so a host panel can name the disc.
  const std::filesystem::path GetNewDiscPath(std::string window_message = "",
                                             uint32_t requested_disc_number = 0);

  // Which disc is mounted now; the boot XEX header is never rewritten.
  uint32_t current_disc_number() const { return current_disc_number_; }
  void set_current_disc_number(uint32_t disc_number) {
    current_disc_number_ = disc_number;
  }

  void WaitUntilExit();

 public:
  xe::Delegate<uint32_t, const std::string_view> on_launch;
  xe::Delegate<bool> on_shader_storage_initialization;
  xe::Delegate<> on_patch_apply;
  xe::Delegate<> on_terminate;
  xe::Delegate<> on_exit;

  // Fired before Shutdown() during relaunch, while subsystems are still alive.
  xe::Delegate<> on_before_shutdown;

  // Called when XamLoaderLaunchTitle requests launching a new title.
  // The callback should spawn a new process with the given parameters.
  // Parameters: host_path, launch_module, launch_flags, launch_data (hex)
  using LaunchNewTitleCallback = std::function<void(
      const std::string&, const std::string&, uint32_t, const std::string&)>;
  LaunchNewTitleCallback on_launch_new_title() const {
    return on_launch_new_title_;
  }
  void set_on_launch_new_title(LaunchNewTitleCallback callback) {
    on_launch_new_title_ = std::move(callback);
  }

  // Called when the game requests an exit to the dashboard. Returns true if
  // the title is being reset in-process (the calling guest thread is about to
  // be terminated), false if process exit was scheduled instead.
  using ExitToDashboardCallback = std::function<bool()>;
  ExitToDashboardCallback on_exit_to_dashboard() const {
    return on_exit_to_dashboard_;
  }
  void set_on_exit_to_dashboard(ExitToDashboardCallback callback) {
    on_exit_to_dashboard_ = std::move(callback);
  }

  // Called when XamSwapDisc successfully swaps to a new disc.
  // Parameters: new_disc_number
  using DiscSwapCallback = std::function<void(uint8_t)>;
  DiscSwapCallback on_disc_swap() const { return on_disc_swap_; }
  void set_on_disc_swap(DiscSwapCallback callback) {
    on_disc_swap_ = std::move(callback);
  }

 private:
  enum : uint64_t { EmulatorFlagDisclaimerAcknowledged = 1ULL << 0 };
  static uint64_t GetPersistentEmulatorFlags();
  static void SetPersistentEmulatorFlags(uint64_t new_flags);
  static bool ExceptionCallbackThunk(Exception* ex, void* data);
  bool ExceptionCallback(Exception* ex);

  std::string RemountAndResolveLaunchPath(const std::string& launch_path);
  std::string FindLaunchModule();

  // Applies the media_type cvar override, if any.
  void SetDeploymentType(XDeploymentType detected_type);

  // Empties the title's cache: volume when it formats a cache partition.
  void EmptyTitleCache();

  // Returns the next sibling disc image candidate when auto_disc_swap is
  // enabled, or an empty path once candidates are exhausted.
  std::filesystem::path NextSiblingDiscCandidate(
      const std::string& window_message);

  X_STATUS CompleteLaunch(const std::filesystem::path& path,
                          const std::string_view module_path);

  void StartJitProfileSession(kernel::UserModule* module);
  void StopJitProfileSession(bool flush);

  std::filesystem::path command_line_;
  std::filesystem::path last_launch_path_;  // persists across relaunch
  DiscProvider disc_provider_;
  std::vector<std::filesystem::path> auto_disc_candidates_;
  size_t auto_disc_candidate_index_ = 0;
  uint32_t current_disc_number_ = 0;
  DiscRecorder disc_recorder_;
  std::filesystem::path storage_root_;
  std::filesystem::path content_root_;
  std::filesystem::path cache_root_;

  std::string title_name_;
  std::string title_version_;

  ui::Window* display_window_ = nullptr;
  ui::ImGuiDrawer* imgui_drawer_ = nullptr;

  std::unique_ptr<Memory> memory_;

  std::unique_ptr<cpu::Processor> processor_;
  std::unique_ptr<apu::AudioSystem> audio_system_;
  std::unique_ptr<apu::AudioMediaPlayer> audio_media_player_;
  std::unique_ptr<gpu::GraphicsSystem> graphics_system_;
  std::unique_ptr<hid::InputSystem> input_system_;

  std::unique_ptr<cpu::ExportResolver> export_resolver_;
  std::unique_ptr<vfs::VirtualFileSystem> file_system_;
  std::unique_ptr<patcher::Patcher> patcher_;
  std::unique_ptr<patcher::PluginLoader> plugin_loader_;

  std::unique_ptr<kernel::KernelState> kernel_state_;

  kernel::object_ref<kernel::XThread> main_thread_;
  kernel::object_ref<kernel::XHostThread> plugin_loader_thread_;
  std::optional<uint32_t> title_id_;  // Currently running title ID
  std::unique_ptr<kernel::util::GameInfoDatabase> game_info_database_;

  mutable std::recursive_mutex state_transition_mutex_;
  std::atomic<bool> shutting_down_{false};
  XsavOpStatus last_xsav_op_status_ = XsavOpStatus::kOk;
  std::atomic<bool> paused_;
  std::atomic<bool> restoring_{false};
  bool relaunching_ = false;
  threading::Fence restore_fence_;  // Fired on restore finish.
  std::unique_ptr<threading::Event> restore_wake_event_;
  std::mutex exit_wait_mutex_;
  std::condition_variable exit_wait_cv_;
  bool in_main_wait_ = false;
  uint64_t restore_epoch_ = 0;

  void StartXsavWorker();
  void StopXsavWorker();
  void XsavWorkerLoop();

  uint64_t xsav_session_cookie_ = 0;
  XsavMemorySlotStore xsav_slots_;
  std::mutex xsav_cmd_mutex_;
  std::condition_variable xsav_cmd_cv_;
  std::vector<std::string> xsav_cmd_queue_;
  std::optional<std::string> pending_mark_pause_;
  std::string last_xsav_cmd_;
  bool xsav_cmd_stop_ = false;
  bool xsav_paused_ = false;
  std::thread xsav_worker_thread_;

  // Persisted across Shutdown/Setup for relaunch.
  bool require_cpu_backend_ = false;
  std::function<std::unique_ptr<apu::AudioSystem>(cpu::Processor*)>
      audio_system_factory_;
  std::function<std::unique_ptr<gpu::GraphicsSystem>()>
      graphics_system_factory_;
  std::function<std::vector<std::unique_ptr<hid::InputDriver>>(ui::Window*)>
      input_driver_factory_;

  std::string active_gpu_backend_;
  std::string active_apu_backend_;

  LaunchNewTitleCallback on_launch_new_title_;
  ExitToDashboardCallback on_exit_to_dashboard_;
  DiscSwapCallback on_disc_swap_;

  std::mutex jprof_session_mutex_;
  std::condition_variable jprof_session_cv_;
  std::atomic<bool> jprof_stop_requested_{false};
  bool jprof_session_active_ = false;
  bool jprof_dirty_ = false;
  std::thread jprof_thread_;
  std::filesystem::path jprof_path_;
  uint32_t jprof_title_id_ = 0;
  uint64_t jprof_module_hash_ = 0;
  std::vector<uint32_t> jprof_known_addresses_;
};

}  // namespace xe

#endif  // !XENIA_EMULATOR_PURE_LOGIC_ONLY

#endif  // XENIA_EMULATOR_H_
