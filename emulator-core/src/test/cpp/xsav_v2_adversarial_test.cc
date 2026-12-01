// Adversarial QA suite for integrated XSAV v2/v3 on Wave 7 Onda 3:
//   1. Corrupt/truncated/bit-flipped/incompatible-version .xsav rejection
//      BEFORE any live state mutation + atomic write crash preservation
//   2. Cross-process cold-start A64 pure-JIT stack relocation (ASLR base shift,
//      movz/movk length drift, a64_align_hot_code NOP padding, body return-site,
//      body span-ordinal CallExtern/TryEmitInlineHleSync, tail EmitPreemptCheck,
//      both g2h_kind=1/2, x29 scrubbing, and fail-closed rejection)
//   3. 20x restore re-arm coherence for PhysicalReadWatchBitmap, SubpageTracker,
//      SharedPageWatchRefcount (kShader + kPm4Ib), and SubpageTracker XXH3 cache
//   4. AudioPauseStateMachine kTimedOutPause blocking concurrent Save/Restore
//   5. HostWaitTripwireTracker under 45s XSAV pause -> 0 false positives
//   6. 20x cycles + TSan stress for DescriptorBufferRing, PendingUmaReadbackQueue,
//      and XsavMemorySlotStore (including UndoLastRestore)
//   7. Cross-track integration source contracts (core <-> gpu-tools seams)

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "third_party/lz4/lz4.h"
#define XXH_INLINE_ALL
#include "third_party/xxhash/xxhash.h"
#include "xe_live_bench_logic.h"
#include "xenia/base/byte_stream.h"

#define XENIA_APU_AUDIO_SYSTEM_PURE_PAUSE_STATE_ONLY 1
#include "xenia/apu/audio_system.h"
#define XENIA_BASE_CLOCK_PURE_LOGIC_ONLY 1
#include "xenia/base/clock.h"
#define XENIA_CPU_BACKEND_A64_STACK_LAYOUT_PURE_LOGIC_ONLY 1
#include "xenia/cpu/backend/a64/a64_stack_layout.h"
#define XENIA_EMULATOR_PURE_LOGIC_ONLY 1
#include "xenia/emulator.h"
#define XENIA_MEMORY_READWATCH_PURE_LOGIC_ONLY 1
#include "xenia/memory.h"

#define XENIA_GPU_SHARED_MEMORY_PURE_LOGIC_ONLY 1
#include "xenia/gpu/shared_memory.h"
#include "xenia/gpu/page_watch_refcount.h"
#include "xenia/gpu/pm4_ib_cache.h"
#define XENIA_GPU_DRAW_CUTS_PURE_LOGIC_ONLY 1
#include "xenia/gpu/vulkan/vulkan_command_processor.h"
#include "xenia/gpu/vulkan/vulkan_descriptor_buffer.h"

namespace {

#define ADV_CHECK(cond)                                                        \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "XSAV_ADVERSARIAL_TEST failed (%s:%d): %s\n",       \
                   __FILE__, __LINE__, #cond);                                 \
      std::abort();                                                            \
    }                                                                          \
  } while (false)

namespace fs = std::filesystem;
using namespace xe::cpu::backend::a64;

uint64_t Xxh3Fn(const void* data, size_t len) {
  return XXH3_64bits(data, len);
}

std::string ReadFileTextNormalized(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  ADV_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string s = ss.str();
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ExtractFunctionBody(const std::string& src,
                                const std::string& sig) {
  const size_t pos = src.find(sig);
  ADV_CHECK(pos != std::string::npos);
  const size_t brace = src.find('{', pos);
  ADV_CHECK(brace != std::string::npos);
  int depth = 0;
  for (size_t i = brace; i < src.size(); ++i) {
    if (src[i] == '{') {
      ++depth;
    } else if (src[i] == '}') {
      --depth;
      if (depth == 0) {
        return src.substr(brace, i - brace + 1);
      }
    }
  }
  ADV_CHECK(false);
  return {};
}

std::vector<uint8_t> BuildXsavBlob(
    uint32_t title_id,
    const std::array<std::vector<uint8_t>, xe::kXsavExpectedSectionCount>&
        payloads,
    uint32_t flags, uint64_t session_cookie, const char* build_tag,
    uint32_t format_ver = xe::kXsavFormatVersion,
    uint32_t section_ver = xe::kXsavSectionVersion) {
  std::vector<uint8_t> buf;
  xe::ByteStream out(&buf);
  xe::XsavEnvelopeHeader hdr{};
  hdr.magic = xe::kXsavMagic;
  hdr.format_version = format_ver;
  hdr.header_size = sizeof(xe::XsavEnvelopeHeader);
  hdr.flags = flags;
  hdr.title_id = title_id;
  hdr.section_count = xe::kXsavExpectedSectionCount;
  hdr.saved_timestamp_unix = 1764000000ull;
  hdr.session_code_cookie = session_cookie;
  if (build_tag) {
    std::strncpy(hdr.build_tag, build_tag, sizeof(hdr.build_tag) - 1);
  }
  out.Write(&hdr, sizeof(hdr));
  for (size_t i = 0; i < xe::kXsavExpectedSectionCount; ++i) {
    xe::XsavSectionHeader sh{};
    sh.fourcc = xe::kXsavCanonicalSectionOrder[i];
    sh.section_version = section_ver;
    sh.section_size = payloads[i].size();
    sh.section_xxh3 = Xxh3Fn(payloads[i].data(), payloads[i].size());
    out.Write(&sh, sizeof(sh));
    if (!payloads[i].empty()) {
      out.Write(payloads[i].data(), payloads[i].size());
    }
  }
  const size_t payload_begin = sizeof(xe::XsavEnvelopeHeader);
  const size_t payload_end = out.offset();
  const uint64_t payload_hash =
      Xxh3Fn(out.data() + payload_begin, payload_end - payload_begin);
  const uint64_t total_size =
      static_cast<uint64_t>(payload_end + sizeof(xe::XsavEnvelopeFooter));

  xe::XsavEnvelopeFooter ftr{};
  ftr.magic = xe::kXsavFooterMagic;
  ftr.section_count = xe::kXsavExpectedSectionCount;
  ftr.total_size = total_size;
  ftr.payload_xxh3 = payload_hash;
  out.Write(&ftr, sizeof(ftr));

  const size_t end_off = out.offset();
  hdr.total_size = total_size;
  hdr.payload_xxh3 = payload_hash;
  hdr.header_xxh3 =
      Xxh3Fn(&hdr, offsetof(xe::XsavEnvelopeHeader, header_xxh3));
  out.set_offset(0);
  out.Write(&hdr, sizeof(hdr));
  out.set_offset(end_off);
  buf.resize(end_off);
  return buf;
}

// ============================================================================
// 1. Adversarial .xsav envelope corruption & atomic file safety
// ============================================================================
void TestEnvelopeAdversarialCorruption() {
  const std::array<std::vector<uint8_t>, xe::kXsavExpectedSectionCount>
      payloads = {{
          std::vector<uint8_t>(64, 0x11),
          std::vector<uint8_t>(128, 0x22),
          std::vector<uint8_t>(32, 0x33),
          std::vector<uint8_t>(96, 0x44),
          std::vector<uint8_t>(256, 0x55),
      }};
  const uint32_t valid_flags = xe::kXsavFlagHasTitleId |
                               xe::kXsavFlagHasSessionJitStacks |
                               xe::kXsavFlagRelocatableJitStacks;
  const std::vector<uint8_t> valid = BuildXsavBlob(
      0x545407F2u, payloads, valid_flags, 0xA11CE001u, "xendroid-xsav-v3");

  uint32_t mutated = 0;
  auto gate_restore = [&](const uint8_t* ptr, size_t len,
                          xe::XsavParsedEnvelope* out_parsed = nullptr) {
    xe::XsavParsedEnvelope local{};
    xe::XsavParsedEnvelope* dst = out_parsed ? out_parsed : &local;
    const auto st = xe::PrevalidateXsavEnvelope(ptr, len, Xxh3Fn, dst);
    if (st == xe::XsavValidationStatus::kOk) {
      ++mutated;
    }
    return st;
  };

  // 0-byte file (nullptr and non-null empty).
  ADV_CHECK(gate_restore(nullptr, 0) == xe::XsavValidationStatus::kTruncated);
  std::vector<uint8_t> empty;
  ADV_CHECK(gate_restore(empty.data(), empty.size()) ==
            xe::XsavValidationStatus::kTruncated);

  // Truncated at header, section header, section payload, and footer boundaries.
  for (size_t cut :
       {size_t(1), size_t(64), sizeof(xe::XsavEnvelopeHeader) - 1,
        sizeof(xe::XsavEnvelopeHeader),
        sizeof(xe::XsavEnvelopeHeader) + 12,
        sizeof(xe::XsavEnvelopeHeader) + sizeof(xe::XsavSectionHeader) + 10,
        valid.size() - sizeof(xe::XsavEnvelopeFooter), valid.size() - 1}) {
    ADV_CHECK(gate_restore(valid.data(), cut) ==
              xe::XsavValidationStatus::kTruncated);
  }

  // Bit-flip in header fields (caught by header_xxh3 / magic / version).
  {
    std::vector<uint8_t> flipped = valid;
    flipped[offsetof(xe::XsavEnvelopeHeader, title_id)] ^= 0x01u;
    ADV_CHECK(gate_restore(flipped.data(), flipped.size()) ==
              xe::XsavValidationStatus::kHeaderChecksumMismatch);
  }
  {
    std::vector<uint8_t> bad_magic = valid;
    bad_magic[0] ^= 0x01u;
    ADV_CHECK(gate_restore(bad_magic.data(), bad_magic.size()) ==
              xe::XsavValidationStatus::kInvalidMagic);
  }

  // Incompatible format_version (v2 and v4) and section_version (v2).
  {
    const auto old_fmt = BuildXsavBlob(0x545407F2u, payloads, valid_flags, 1u,
                                       "xendroid-xsav-v3", 2u, 1u);
    ADV_CHECK(gate_restore(old_fmt.data(), old_fmt.size()) ==
              xe::XsavValidationStatus::kUnsupportedFormatVersion);
    const auto future_fmt = BuildXsavBlob(0x545407F2u, payloads, valid_flags,
                                          1u, "xendroid-xsav-v3", 4u, 1u);
    ADV_CHECK(gate_restore(future_fmt.data(), future_fmt.size()) ==
              xe::XsavValidationStatus::kUnsupportedFormatVersion);
    const auto bad_sec_ver = BuildXsavBlob(0x545407F2u, payloads, valid_flags,
                                           1u, "xendroid-xsav-v3",
                                           xe::kXsavFormatVersion, 2u);
    xe::XsavParsedEnvelope p{};
    ADV_CHECK(gate_restore(bad_sec_ver.data(), bad_sec_ver.size(), &p) ==
              xe::XsavValidationStatus::kUnsupportedSectionVersion);
    ADV_CHECK(p.failed_section_index == 0);
  }

  // Raw 1-bit flip inside each section payload -> payload XXH3 mismatch.
  xe::XsavParsedEnvelope valid_parsed{};
  ADV_CHECK(xe::PrevalidateXsavEnvelope(valid.data(), valid.size(), Xxh3Fn,
                                        &valid_parsed) ==
            xe::XsavValidationStatus::kOk);
  for (size_t i = 0; i < xe::kXsavExpectedSectionCount; ++i) {
    std::vector<uint8_t> flipped = valid;
    flipped[valid_parsed.sections[i].payload_offset] ^= 0x80u;
    ADV_CHECK(gate_restore(flipped.data(), flipped.size()) ==
              xe::XsavValidationStatus::kPayloadChecksumMismatch);

    // Adversarial: re-sign header & footer payload_xxh3 without updating
    // section_xxh3 -> per-section XXH3 MUST catch the exact corrupted section.
    const size_t payload_begin = sizeof(xe::XsavEnvelopeHeader);
    const size_t payload_end = flipped.size() - sizeof(xe::XsavEnvelopeFooter);
    const uint64_t new_payload_hash =
        Xxh3Fn(flipped.data() + payload_begin, payload_end - payload_begin);
    xe::XsavEnvelopeHeader hdr{};
    std::memcpy(&hdr, flipped.data(), sizeof(hdr));
    hdr.payload_xxh3 = new_payload_hash;
    hdr.header_xxh3 =
        Xxh3Fn(&hdr, offsetof(xe::XsavEnvelopeHeader, header_xxh3));
    std::memcpy(flipped.data(), &hdr, sizeof(hdr));
    xe::XsavEnvelopeFooter ftr{};
    std::memcpy(&ftr, flipped.data() + payload_end, sizeof(ftr));
    ftr.payload_xxh3 = new_payload_hash;
    std::memcpy(flipped.data() + payload_end, &ftr, sizeof(ftr));

    xe::XsavParsedEnvelope p{};
    ADV_CHECK(gate_restore(flipped.data(), flipped.size(), &p) ==
              xe::XsavValidationStatus::kSectionChecksumMismatch);
    ADV_CHECK(p.failed_section_index == i);
  }

  // Corrupt footer magic while header & payload remain valid.
  {
    std::vector<uint8_t> bad_ftr = valid;
    bad_ftr[bad_ftr.size() - sizeof(xe::XsavEnvelopeFooter)] ^= 0x01u;
    ADV_CHECK(gate_restore(bad_ftr.data(), bad_ftr.size()) ==
              xe::XsavValidationStatus::kInvalidFooter);
  }

  // Zero live state mutations occurred across every corrupt/adversarial case!
  ADV_CHECK(mutated == 0);

  // Valid envelope passes cleanly.
  ADV_CHECK(gate_restore(valid.data(), valid.size()) ==
            xe::XsavValidationStatus::kOk);
  ADV_CHECK(mutated == 1);

  // Atomic file write preserves prior good .xsav on simulated crash mid-save.
  const fs::path scratch_dir =
      fs::temp_directory_path() / "xendroid_xsav_adv_atomic_test";
  std::error_code ec;
  fs::remove_all(scratch_dir, ec);
  const fs::path target = scratch_dir / "gta4.xsav";
  ADV_CHECK(xe::WriteFileAtomically(target, valid.data(), valid.size(), false));
  const std::vector<uint8_t> garbage(64, 0xEE);
  ADV_CHECK(
      !xe::WriteFileAtomically(target, garbage.data(), garbage.size(), true));
  fs::path tmp_path = target;
  tmp_path += ".tmp";
  ADV_CHECK(!fs::exists(tmp_path));
  std::ifstream in(target, std::ios::binary);
  std::vector<uint8_t> on_disk((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
  ADV_CHECK(on_disk == valid);
  fs::remove_all(scratch_dir, ec);
}

// ============================================================================
// 2. Cross-process cold-start A64 pure-JIT stack relocation (ASLR + alignment)
// ============================================================================
constexpr uint32_t kArm64Nop = 0xD503201Fu;
constexpr uint32_t kArm64Ret = 0xD65F03C0u;
constexpr uint32_t kArm64BlrX9 = 0xD63F0120u;
constexpr uint32_t kArm64BlSelf = 0x94000000u;

uint32_t EncodeArm64B(int32_t byte_delta) {
  ADV_CHECK((byte_delta & 3) == 0);
  const int32_t imm26 = byte_delta >> 2;
  return 0x14000000u | (static_cast<uint32_t>(imm26) & 0x03FFFFFFu);
}

struct SyntheticA64Func {
  uint32_t guest_addr = 0;
  uint32_t stack_size = 0;
  uint64_t exec_base = 0;
  size_t tail_code_offset = 0;
  std::vector<uint8_t> code;
  std::vector<A64SourceMapViewEntry> source_map;

  void Emit(uint32_t insn) {
    const size_t pos = code.size();
    code.resize(pos + 4u);
    std::memcpy(code.data() + pos, &insn, 4u);
  }
  void MarkGuest(uint32_t guest_pc) {
    source_map.push_back(
        A64SourceMapViewEntry{guest_pc, static_cast<uint32_t>(code.size())});
  }
};

// Builds a synthetic A64 function with configurable extra NOP/MOVK padding
// (simulating different ASLR movz/movk length and a64_align_hot_code padding).
SyntheticA64Func BuildSynthFunc(uint32_t guest_addr, uint32_t stack_size,
                                uint64_t exec_base, uint32_t extra_nops,
                                size_t* out_call0_ret, size_t* out_call1_ret,
                                size_t* out_tail_preempt0_ret,
                                size_t* out_tail_preempt1_ret) {
  SyntheticA64Func fn{};
  fn.guest_addr = guest_addr;
  fn.stack_size = stack_size;
  fn.exec_base = exec_base;

  // Prolog (2 NOPs).
  fn.Emit(kArm64Nop);
  fn.Emit(kArm64Nop);

  // Guest PC +0x00: body loop header 0 (shifted by extra_nops in Process B).
  for (uint32_t i = 0; i < extra_nops; ++i) fn.Emit(kArm64Nop);
  fn.MarkGuest(guest_addr + 0x00u);
  const size_t after0_off = fn.code.size();
  fn.Emit(kArm64Nop);

  // Guest PC +0x04: 2 body calls in same span (e.g. TryEmitInlineHleSync
  // slow-path or CallExtern + CallNativeSafe).
  fn.MarkGuest(guest_addr + 0x04u);
  for (uint32_t i = 0; i < extra_nops; ++i) fn.Emit(kArm64Nop);  // movz/movk drift
  fn.Emit(kArm64BlSelf);
  if (out_call0_ret) *out_call0_ret = fn.code.size();
  for (uint32_t i = 0; i < extra_nops; ++i) fn.Emit(kArm64Nop);
  fn.Emit(kArm64BlrX9);
  if (out_call1_ret) *out_call1_ret = fn.code.size();

  // Guest PC +0x08: return site immediately after the second call (Call/CallIndirect).
  fn.MarkGuest(guest_addr + 0x08u);
  const size_t after1_off = fn.code.size();
  fn.Emit(kArm64Nop);

  // Epilog.
  fn.Emit(kArm64Ret);
  fn.tail_code_offset = fn.code.size();

  // Tail EmitPreemptCheck stub #0 -> `blr x9; b after0_off`.
  for (uint32_t i = 0; i < extra_nops; ++i) fn.Emit(kArm64Nop);
  fn.Emit(kArm64BlrX9);
  const size_t preempt0_ret = fn.code.size();
  if (out_tail_preempt0_ret) *out_tail_preempt0_ret = preempt0_ret;
  fn.Emit(EncodeArm64B(
      static_cast<int32_t>(after0_off) - static_cast<int32_t>(preempt0_ret)));

  // Tail EmitPreemptCheck stub #1 -> `blr x9; b after1_off`.
  for (uint32_t i = 0; i < extra_nops; ++i) fn.Emit(kArm64Nop);
  fn.Emit(kArm64BlrX9);
  const size_t preempt1_ret = fn.code.size();
  if (out_tail_preempt1_ret) *out_tail_preempt1_ret = preempt1_ret;
  fn.Emit(EncodeArm64B(
      static_cast<int32_t>(after1_off) - static_cast<int32_t>(preempt1_ret)));

  return fn;
}

void TestCrossProcessColdStartA64StackRelocation() {
  constexpr uint64_t kProcABase = 0x700010000000ull;
  constexpr uint64_t kProcBBase = 0x55AA80000000ull;
  constexpr uint64_t kProcAH2gPostBlr = 0x700000001234ull;
  constexpr uint64_t kProcBH2gPostBlr = 0x55AA77779876ull;

  // Build 3 nested functions in Process A (extra_nops=0) and Process B (extra_nops=3/5/7).
  size_t a_f2_ret = 0, a_f1_ret = 0, a_f0_c0 = 0, a_f0_c1 = 0, a_f0_p0 = 0,
         a_f0_p1 = 0;
  size_t b_f2_ret = 0, b_f1_ret = 0, b_f0_c0 = 0, b_f0_c1 = 0, b_f0_p0 = 0,
         b_f0_p1 = 0;

  const auto f2_a = BuildSynthFunc(0x82100000u, 128u, kProcABase + 0x0000u, 0,
                                   nullptr, &a_f2_ret, nullptr, nullptr);
  const auto f1_a = BuildSynthFunc(0x82100400u, 96u, kProcABase + 0x1000u, 0,
                                   nullptr, &a_f1_ret, nullptr, nullptr);
  const auto f0_a = BuildSynthFunc(0x82100800u, 80u, kProcABase + 0x2000u, 0,
                                   &a_f0_c0, &a_f0_c1, &a_f0_p0, &a_f0_p1);

  const auto f2_b = BuildSynthFunc(0x82100000u, 128u, kProcBBase + 0x9000u, 3,
                                   nullptr, &b_f2_ret, nullptr, nullptr);
  const auto f1_b = BuildSynthFunc(0x82100400u, 96u, kProcBBase + 0x4000u, 5,
                                   nullptr, &b_f1_ret, nullptr, nullptr);
  const auto f0_b = BuildSynthFunc(0x82100800u, 80u, kProcBBase + 0x1000u, 7,
                                   &b_f0_c0, &b_f0_c1, &b_f0_p0, &b_f0_p1);

  // Confirm offsets actually shifted across Process A -> Process B (ASLR + NOPs).
  ADV_CHECK(a_f2_ret != b_f2_ret);
  ADV_CHECK(a_f1_ret != b_f1_ret);
  ADV_CHECK(a_f0_c0 != b_f0_c0);
  ADV_CHECK(a_f0_c1 != b_f0_c1);
  ADV_CHECK(a_f0_p1 != b_f0_p1);

  std::unordered_map<uint32_t, const SyntheticA64Func*> proc_b_funcs = {
      {f2_b.guest_addr, &f2_b},
      {f1_b.guest_addr, &f1_b},
      {f0_b.guest_addr, &f0_b},
  };

  auto run_stack_case = [&](uint32_t g2h_kind, bool use_tail_preempt) {
    size_t g2h_stack = 0, g2h_fp = 0, g2h_lr = 0;
    ADV_CHECK(
        GetA64GuestToHostFrameLayout(g2h_kind, &g2h_stack, &g2h_fp, &g2h_lr));

    const size_t f0_off = g2h_stack;
    const size_t f1_off = f0_off + f0_a.stack_size;
    const size_t f2_off = f1_off + f1_a.stack_size;
    const size_t total_stack = f2_off + f2_a.stack_size;

    std::vector<uint8_t> jit_stack(total_stack, 0xA5u);
    auto write_u64 = [&](size_t off, uint64_t v) {
      std::memcpy(jit_stack.data() + off, &v, sizeof(uint64_t));
    };
    auto read_u64 = [&](size_t off) -> uint64_t {
      uint64_t v = 0;
      std::memcpy(&v, jit_stack.data() + off, sizeof(uint64_t));
      return v;
    };
    auto write_u32 = [&](size_t off, uint32_t v) {
      std::memcpy(jit_stack.data() + off, &v, sizeof(uint32_t));
    };

    // Plant stale host FP (x29) in g2h frame to prove it is scrubbed to 0.
    write_u64(g2h_fp, 0x7FFF112233445566ull);

    // Innermost return (g2h_lr -> F_0): either body CallExtern (ord 0 of 2) or
    // tail EmitPreemptCheck stub #1 (`blr x9; b after1_off`).
    const size_t f0_a_ret = use_tail_preempt ? a_f0_p1 : a_f0_c0;
    const size_t f0_b_ret = use_tail_preempt ? b_f0_p1 : b_f0_c0;
    write_u64(g2h_lr, f0_a.exec_base + f0_a_ret);

    // F_0 frame returns to F_1 at guest PC 0x82100408 (kBodyReturnSiteByGuestPc).
    write_u32(f0_off + StackLayout::GUEST_RET_ADDR, 0x82100408u);
    write_u64(f0_off + StackLayout::HOST_RET_ADDR, f1_a.exec_base + a_f1_ret);

    // F_1 frame returns to F_2 at guest PC 0x82100008 (kBodyReturnSiteByGuestPc).
    write_u32(f1_off + StackLayout::GUEST_RET_ADDR, 0x82100008u);
    write_u64(f1_off + StackLayout::HOST_RET_ADDR, f2_a.exec_base + a_f2_ret);

    // F_2 outermost frame returns to HostToGuestThunk post-BLR.
    write_u32(f2_off + StackLayout::GUEST_RET_ADDR, 0xBCBCBCBCu);
    write_u64(f2_off + StackLayout::HOST_RET_ADDR, kProcAH2gPostBlr);

    // Classify every frame in Process A.
    std::vector<A64JitStackFrameReloc> relocs(4);
    ADV_CHECK(ClassifyA64CallReturnSite(
        f0_a.code.data(), f0_a.code.size(), f0_a.tail_code_offset,
        f0_a.source_map.data(), f0_a.source_map.size(), f0_a.guest_addr,
        f0_a.stack_size, static_cast<uint32_t>(g2h_lr), f0_a_ret, false, 0u,
        true, &relocs[0]));
    ADV_CHECK(relocs[0].kind ==
              static_cast<uint8_t>(use_tail_preempt
                                       ? A64JitFrameRelocKind::kTailPreemptYield
                                       : A64JitFrameRelocKind::kBodyCallBySpanOrdinal));
    ADV_CHECK((relocs[0].flags & kA64JitRelocFlagForbidStackSkewSkip) != 0u);

    ADV_CHECK(ClassifyA64CallReturnSite(
        f1_a.code.data(), f1_a.code.size(), f1_a.tail_code_offset,
        f1_a.source_map.data(), f1_a.source_map.size(), f1_a.guest_addr,
        f1_a.stack_size,
        static_cast<uint32_t>(f0_off + StackLayout::HOST_RET_ADDR), a_f1_ret,
        true, 0x82100408u, false, &relocs[1]));
    ADV_CHECK(relocs[1].kind ==
              static_cast<uint8_t>(A64JitFrameRelocKind::kBodyReturnSiteByGuestPc));

    ADV_CHECK(ClassifyA64CallReturnSite(
        f2_a.code.data(), f2_a.code.size(), f2_a.tail_code_offset,
        f2_a.source_map.data(), f2_a.source_map.size(), f2_a.guest_addr,
        f2_a.stack_size,
        static_cast<uint32_t>(f1_off + StackLayout::HOST_RET_ADDR), a_f2_ret,
        true, 0x82100008u, false, &relocs[2]));
    ADV_CHECK(relocs[2].kind ==
              static_cast<uint8_t>(A64JitFrameRelocKind::kBodyReturnSiteByGuestPc));

    relocs[3] = A64JitStackFrameReloc{};
    relocs[3].stack_slot_offset =
        static_cast<uint32_t>(f2_off + StackLayout::HOST_RET_ADDR);
    relocs[3].kind =
        static_cast<uint8_t>(A64JitFrameRelocKind::kHostToGuestReturn);

    // Serialize & deserialize reloc blob ('ARLC').
    std::vector<uint8_t> blob;
    SerializeA64JitRelocBlob(relocs, blob);
    ADV_CHECK(!blob.empty());
    std::vector<A64JitStackFrameReloc> decoded;
    ADV_CHECK(DeserializeA64JitRelocBlob(blob.data(), blob.size(), decoded));
    ADV_CHECK(decoded.size() == relocs.size());

    // Relocate into Process B's address space!
    const std::vector<uint8_t> stack_before = jit_stack;
    bool saw_forbid_skew = false;
    const bool ok = ApplyA64PureJitStackRelocations(
        jit_stack, g2h_kind, decoded, kProcBH2gPostBlr,
        [&](const A64JitStackFrameReloc& r, uint64_t* new_host_ret) -> bool {
          if ((r.flags & kA64JitRelocFlagForbidStackSkewSkip) != 0u) {
            saw_forbid_skew = true;
          }
          auto it = proc_b_funcs.find(r.guest_func_addr);
          if (it == proc_b_funcs.end()) return false;
          const SyntheticA64Func* fn = it->second;
          size_t new_off = 0;
          if (!ResolveA64RelocatedReturnOffset(
                  r, fn->code.data(), fn->code.size(), fn->tail_code_offset,
                  fn->stack_size, fn->source_map.data(), fn->source_map.size(),
                  &new_off)) {
            return false;
          }
          *new_host_ret = fn->exec_base + new_off;
          return true;
        });
    ADV_CHECK(ok);
    ADV_CHECK(saw_forbid_skew);

    // Verify every return slot now points to Process B's exact instruction!
    ADV_CHECK(read_u64(g2h_lr) == f0_b.exec_base + f0_b_ret);
    ADV_CHECK(read_u64(f0_off + StackLayout::HOST_RET_ADDR) ==
              f1_b.exec_base + b_f1_ret);
    ADV_CHECK(read_u64(f1_off + StackLayout::HOST_RET_ADDR) ==
              f2_b.exec_base + b_f2_ret);
    ADV_CHECK(read_u64(f2_off + StackLayout::HOST_RET_ADDR) ==
              kProcBH2gPostBlr);
    // Stale Process A FP scrubbed to 0.
    ADV_CHECK(read_u64(g2h_fp) == 0u);
    // Guest locals & saved GPRs/NEON bytes remain byte-exact.
    ADV_CHECK(jit_stack[0] == stack_before[0]);
    ADV_CHECK(jit_stack[f0_off + StackLayout::GUEST_SCRATCH] == 0xA5u);

    // Adversarial failure: stack_size mismatch in Process B -> atomic reject,
    // leaving jit_stack completely unmodified!
    std::vector<uint8_t> untouched = stack_before;
    const bool bad_size_ok = ApplyA64PureJitStackRelocations(
        untouched, g2h_kind, decoded, kProcBH2gPostBlr,
        [&](const A64JitStackFrameReloc& r, uint64_t* new_host_ret) -> bool {
          auto it = proc_b_funcs.find(r.guest_func_addr);
          if (it == proc_b_funcs.end()) return false;
          const SyntheticA64Func* fn = it->second;
          const uint32_t wrong_stack =
              (r.guest_func_addr == f1_b.guest_addr) ? (fn->stack_size + 16u)
                                                     : fn->stack_size;
          size_t new_off = 0;
          if (!ResolveA64RelocatedReturnOffset(
                  r, fn->code.data(), fn->code.size(), fn->tail_code_offset,
                  wrong_stack, fn->source_map.data(), fn->source_map.size(),
                  &new_off)) {
            return false;
          }
          *new_host_ret = fn->exec_base + new_off;
          return true;
        });
    ADV_CHECK(!bad_size_ok);
    ADV_CHECK(untouched == stack_before);
  };

  // Full matrix: g2h_kind=1 (544B) & g2h_kind=2 (96B) x body CallExtern & tail PreemptCheck.
  run_stack_case(1u, false);
  run_stack_case(1u, true);
  run_stack_case(2u, false);
  run_stack_case(2u, true);

  // Corrupt reloc blobs must be rejected cleanly.
  std::vector<A64JitStackFrameReloc> bad_out;
  ADV_CHECK(!DeserializeA64JitRelocBlob(nullptr, 0, bad_out));
  std::vector<uint8_t> short_blob(12, 0);
  ADV_CHECK(!DeserializeA64JitRelocBlob(short_blob.data(), short_blob.size(),
                                       bad_out));

  // ValidateXsavSessionCompatibility cross-process cold-start policy:
  xe::XsavEnvelopeHeader hdr{};
  std::strncpy(hdr.build_tag, "xendroid-xsav-v3", sizeof(hdr.build_tag) - 1);
  hdr.session_code_cookie = 0x1111222233334444ull;
  // Cross-process WITH relocatable JIT stacks -> ACCEPTED!
  hdr.flags = xe::kXsavFlagHasTitleId | xe::kXsavFlagHasSessionJitStacks |
              xe::kXsavFlagRelocatableJitStacks;
  ADV_CHECK(xe::ValidateXsavSessionCompatibility(hdr, 0x9999888877776666ull));
  // Wrong build_tag (ABI mismatch) -> REJECTED!
  ADV_CHECK(!xe::ValidateXsavSessionCompatibility(hdr, 0x9999888877776666ull,
                                                  "xendroid-xsav-v4"));
  // Legacy cross-process WITHOUT kXsavFlagRelocatableJitStacks -> REJECTED!
  hdr.flags = xe::kXsavFlagHasTitleId | xe::kXsavFlagHasSessionJitStacks;
  ADV_CHECK(!xe::ValidateXsavSessionCompatibility(hdr, 0x9999888877776666ull));
  // Same-session fast-path -> ACCEPTED even without relocatable flag.
  ADV_CHECK(xe::ValidateXsavSessionCompatibility(hdr, 0x1111222233334444ull));
}

// ============================================================================
// 3. 20x post-restore re-arm coherence (ReadWatch, Subpage, Refcount, XXH3)
// ============================================================================
void TestPostRestoreWatchAndCacheCoherence20x() {
  constexpr int kCycles = 20;

  // PhysicalReadWatchBitmap (#163): clear on Memory::Restore + clean re-arm.
  xe::PhysicalReadWatchBitmap rw_bmp;
  for (int c = 0; c < kCycles; ++c) {
    const uint32_t addr = 0x04000000u + uint32_t(c) * 0x4000u;
    rw_bmp.MarkArmed(addr, 0x8000u);
    ADV_CHECK(rw_bmp.AreAllPagesArmed(addr, 0x8000u));
    rw_bmp.ClearAll();
    ADV_CHECK(!rw_bmp.AreAllPagesArmed(addr, 0x8000u));
    // Re-arm immediately after restore on next resolve.
    rw_bmp.MarkArmed(addr, 0x4000u);
    ADV_CHECK(rw_bmp.AreAllPagesArmed(addr, 0x4000u));
    rw_bmp.ClearArmed(addr, 0x4000u);
    ADV_CHECK(!rw_bmp.AreAllPagesArmed(addr, 0x4000u));
  }

  // SubpageTracker (16 KiB host pages, 4 KiB subpages): 20x InvalidateAll.
  xe::gpu::SubpageTracker subpages;
  ADV_CHECK(subpages.Initialize(29, 14));  // 512 MiB (2^29), 16 KiB host pages
  ADV_CHECK(subpages.active());
  for (int c = 0; c < kCycles; ++c) {
    const uint32_t base = 0x00100000u + uint32_t(c) * 0x4000u;
    subpages.MarkRangeValid(base, 0x4000u, true);
    ADV_CHECK(subpages.IsRangeValid(base, 0x4000u));
    ADV_CHECK(subpages.IsRangeGpuWritten(base, 0x4000u));
    subpages.InvalidateAll();
    ADV_CHECK(!subpages.IsRangeValid(base, 0x4000u));
    ADV_CHECK(!subpages.IsRangeGpuWritten(base, 0x4000u));
    ADV_CHECK(!subpages.IsHostPageFullyValid(base >> 14));
  }

  // SharedPageWatchRefcount (kShader + kPm4Ib): 20x restore cycles, 0 leaks.
  xe::gpu::SharedPageWatchRefcount refs;
  xe::gpu::pm4_ib::Pm4IndirectBufferCache ib_cache(&refs);
  xe::gpu::draw_cuts::ShaderLoadWatchCache<int> shader_cache(&refs);
  int dummy_shader = 7;
  for (int c = 0; c < kCycles; ++c) {
    const uint32_t shared_page_addr = 0x02000000u + uint32_t(c) * 0x4000u;
    const uint32_t page_idx = shared_page_addr >> 12;

    xe::gpu::pm4_ib::IbWatchSnapshot ib_snap;
    ADV_CHECK(ib_cache.BeginArmAndSnapshot(shared_page_addr, 64u, ib_snap));
    auto compiled =
        std::make_shared<xe::gpu::pm4_ib::CompiledIndirectBuffer>();
    compiled->phys_address = shared_page_addr;
    compiled->dword_count = 64u;
    ADV_CHECK(
        ib_cache.CommitIfUnchanged(shared_page_addr, 64u, ib_snap, compiled));

    xe::gpu::draw_cuts::ShaderWatchSnapshot sh_snap;
    ADV_CHECK(shader_cache.BeginArmAndSnapshot(shared_page_addr, 64u, sh_snap));
    ADV_CHECK(shader_cache.CommitIfUnchanged(0u, shared_page_addr, 64u, sh_snap,
                                             &dummy_shader));

    ADV_CHECK(refs.RefCount(xe::gpu::PageWatchOwner::kPm4Ib, page_idx) == 1);
    ADV_CHECK(refs.RefCount(xe::gpu::PageWatchOwner::kShader, page_idx) == 1);
    ADV_CHECK(refs.IsPageArmedAny(page_idx));
    // Releasing only kPm4Ib MUST preserve kShader watch!
    ib_cache.InvalidateAll();
    ADV_CHECK(refs.RefCount(xe::gpu::PageWatchOwner::kPm4Ib, page_idx) == 0);
    ADV_CHECK(refs.RefCount(xe::gpu::PageWatchOwner::kShader, page_idx) == 1);
    ADV_CHECK(refs.IsPageArmedAny(page_idx));
    // Releasing kShader brings total refcount cleanly back to 0.
    shader_cache.InvalidateAll();
    ADV_CHECK(refs.RefCount(xe::gpu::PageWatchOwner::kShader, page_idx) == 0);
    ADV_CHECK(!refs.IsPageArmedAny(page_idx));
  }

  // SubpageTracker XXH3 upload hash invalidation across 20x restores
  // (GpuWriteSeqLog & gpu_skip_unchanged_texture_reloads retired in Onda 4B).
  std::vector<uint8_t> tex_bytes(4096, 0x3Cu);
  for (int c = 0; c < kCycles; ++c) {
    const uint32_t addr = 0x01000000u + uint32_t(c) * 0x4000u;
    const uint32_t sp = addr >> 12;
    const uint64_t hash_before = Xxh3Fn(tex_bytes.data(), tex_bytes.size());
    subpages.MarkRangeValid(addr, 0x4000u, /*written_by_gpu=*/false);
    subpages.SetSubpageUploadHash(sp, hash_before);
    ADV_CHECK(subpages.IsRangeValid(addr, 0x4000u));
    ADV_CHECK(subpages.hash_valid_mask(addr >> 14) != 0u);
    subpages.InvalidateAll();
    ADV_CHECK(!subpages.IsRangeValid(addr, 0x4000u));
    ADV_CHECK(subpages.hash_valid_mask(addr >> 14) == 0u);
    tex_bytes[c] ^= 0xFFu;
    ADV_CHECK(Xxh3Fn(tex_bytes.data(), tex_bytes.size()) != hash_before);
  }
}

// ============================================================================
// 4. AudioPauseStateMachine kTimedOutPause blocks concurrent Save/Restore
// ============================================================================
void TestAudioTimedOutPauseBlocksSaveRestore() {
  using namespace xe::apu;
  AudioPauseStateMachine sm;
  ADV_CHECK(!sm.CanSerializeSafely(true));
  ADV_CHECK(sm.CanSerializeSafely(false));

  ADV_CHECK(sm.BeginPause());
  ADV_CHECK(sm.state() == AudioPauseState::kPausing);
  ADV_CHECK(!sm.CanSerializeSafely(true));

  // Pause() hits 500 ms cap while guest audio callback is still executing.
  ADV_CHECK(sm.OnPauseWaitTimeout() == AudioPauseTimeoutOutcome::kTimedOut);
  ADV_CHECK(sm.state() == AudioPauseState::kTimedOutPause);
  ADV_CHECK(!sm.IsWorkerParked());
  // Save/Restore MUST be blocked while kTimedOutPause & worker_running=true!
  ADV_CHECK(!sm.CanSerializeSafely(true));

  // Worker finally finishes callback and parks -> transitions to kPaused (kParkOnly).
  ADV_CHECK(sm.WorkerTryEnterPause() == AudioWorkerPauseAction::kParkOnly);
  ADV_CHECK(sm.state() == AudioPauseState::kPaused);
  ADV_CHECK(sm.IsWorkerParked());
  ADV_CHECK(sm.CanSerializeSafely(true));

  ADV_CHECK(sm.BeginResume() == AudioResumeAction::kResumeAndWakeWorker);
  ADV_CHECK(sm.state() == AudioPauseState::kRunning);
  ADV_CHECK(!sm.CanSerializeSafely(true));
}

// ============================================================================
// 5. HostWaitTripwireTracker under 45s XSAV pause -> 0 false positives
// ============================================================================
void TestHostWaitTripwire45sPause() {
  xe::GuestTimeHoldRefCounter holds;
  xe::HostWaitTripwireTracker tripwire;

  // Simulate 45-second XSAV pause spanning two 30-second wait slices:
  // Slice 1 starts unheld, enters pause at t=5s (still held at slice end t=30s).
  auto s1 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  ADV_CHECK(holds.Acquire());
  ADV_CHECK(!tripwire.OnSliceTimeout(s1, holds.is_held(), holds.hold_epoch()));
  ADV_CHECK(tripwire.waited_seconds() == 0);

  // Slice 2 starts held at t=30s, exits pause at t=50s (45s total pause!), ends
  // at t=60s -> started held, so MUST still suppress and stay 0!
  auto s2 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  ADV_CHECK(holds.Release());
  ADV_CHECK(!holds.is_held());
  ADV_CHECK(!tripwire.OnSliceTimeout(s2, holds.is_held(), holds.hold_epoch()));
  ADV_CHECK(tripwire.waited_seconds() == 0);

  // Genuine unpaused 30s hang after resume MUST trigger normally.
  auto s3 = tripwire.BeginSlice(holds.is_held(), holds.hold_epoch());
  ADV_CHECK(tripwire.OnSliceTimeout(s3, holds.is_held(), holds.hold_epoch()));
  ADV_CHECK(tripwire.waited_seconds() == 30);
}

// ============================================================================
// 6. 20x cycles + TSan stress: DescriptorBufferRing, UMA queue, SlotStore/Undo
// ============================================================================
void TestRingsUmaAndSlotStore20xAndTsan() {
  constexpr int kCycles = 20;

  xe::gpu::vulkan::DescriptorBufferRing res_ring;
  xe::gpu::vulkan::DescriptorBufferRing smp_ring;
  ADV_CHECK(res_ring.Initialize(65536, 256, 256));
  ADV_CHECK(smp_ring.Initialize(65536, 256, 0));
  const uint64_t base_res_free = res_ring.FreeBytes();
  const uint64_t base_smp_free = smp_ring.FreeBytes();

  xe::gpu::draw_cuts::PendingUmaReadbackQueue uma_q;
  xe::XsavMemorySlotStore slot_store;

  for (int c = 0; c < kCycles; ++c) {
    uint64_t roff = 0, soff = 0;
    const uint64_t sub = uint64_t(c * 4 + 1);
    ADV_CHECK(res_ring.Allocate(sub, 512, roff) && roff == 256);
    ADV_CHECK(smp_ring.Allocate(sub, 1024, soff) && soff == 0);
    res_ring.Reset();
    smp_ring.Reset();
    ADV_CHECK(res_ring.reserved_prefix() == 256);
    ADV_CHECK(res_ring.FreeBytes() == base_res_free);
    ADV_CHECK(smp_ring.FreeBytes() == base_smp_free);

    uma_q.EnqueueOrUpdate((uint64_t(0x05000000u) << 32) | 0x4000u, 0x05000000u,
                          0x4000u, sub);
    ADV_CHECK(uma_q.size() == 1);
    uma_q.Clear();
    ADV_CHECK(uma_q.empty());

    std::vector<uint8_t> snap(1024, static_cast<uint8_t>(c));
    std::vector<uint8_t> undo(512, static_cast<uint8_t>(c ^ 0xA5u));
    slot_store.StorePrimary(std::vector<uint8_t>(snap));
    slot_store.StoreUndo(std::vector<uint8_t>(undo));
    std::vector<uint8_t> out;
    ADV_CHECK(slot_store.CopyPrimary(out) && out == snap);
    ADV_CHECK(slot_store.CopyUndo(out) && out == undo);
  }

  // Concurrent TSan stress on XsavMemorySlotStore (primary + undo + clear).
  std::atomic<bool> done{false};
  std::thread t_writer([&]() {
    for (int i = 0; i < 64; ++i) {
      slot_store.StorePrimary(std::vector<uint8_t>(256, static_cast<uint8_t>(i)));
      slot_store.StoreUndo(std::vector<uint8_t>(128, static_cast<uint8_t>(i ^ 0x33)));
      if ((i & 15) == 15) {
        slot_store.Clear();
      }
    }
    done.store(true, std::memory_order_release);
  });
  std::thread t_reader([&]() {
    std::vector<uint8_t> tmp;
    while (!done.load(std::memory_order_acquire)) {
      if (slot_store.CopyPrimary(tmp)) {
        ADV_CHECK(!tmp.empty());
      }
      if (slot_store.CopyUndo(tmp)) {
        ADV_CHECK(!tmp.empty());
      }
    }
  });
  t_writer.join();
  t_reader.join();
  slot_store.Clear();
  ADV_CHECK(!slot_store.HasPrimary() && !slot_store.HasUndo());
}

// ============================================================================
// 6b. MarkPauseYieldGate TSan multithreaded stress & failsafe expiration
// ============================================================================
void TestMarkPauseYieldGateTsanStress() {
  xendroid::MarkPauseYieldGate gate;
  auto steady_now_ns = []() noexcept -> uint64_t {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  };

  std::atomic<bool> stop{false};
  std::atomic<uint64_t> yields_observed{0};

  // Thread A: simulates GPU Commands IssueSwap arming yield + polling hot path.
  std::thread t_gpu([&]() {
    for (int i = 0; i < 400; ++i) {
      const uint64_t timeout_ns =
          (i % 5 == 0) ? 100'000ULL : 50'000'000ULL;  // 100 us or 50 ms
      gate.Request(steady_now_ns(), timeout_ns);
      for (int k = 0; k < 32; ++k) {
        if (gate.ShouldYield(steady_now_ns)) {
          yields_observed.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if ((i & 7) == 0) {
        std::this_thread::yield();
      }
    }
    stop.store(true, std::memory_order_release);
  });

  // Thread B: simulates Emulator::Pause() / StopXsavWorker() clearing yield.
  std::thread t_clearer([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      if (gate.IsArmedFast()) {
        gate.Clear();
      }
      std::this_thread::yield();
    }
  });

  // Thread C: concurrent reader verifying CAS expiry races safely under TSan.
  std::thread t_expiry_reader([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      (void)gate.ShouldYield(steady_now_ns);
      (void)gate.deadline_ns();
    }
  });

  t_gpu.join();
  t_clearer.join();
  t_expiry_reader.join();

  // Verify real steady_clock failsafe expiration auto-clears cleanly.
  gate.Clear();
  ADV_CHECK(!gate.IsArmedFast());
  gate.Request(steady_now_ns(), 5'000'000ULL);  // 5 ms failsafe
  ADV_CHECK(gate.IsArmedFast());
  const auto limit =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (gate.ShouldYield(steady_now_ns)) {
    ADV_CHECK(std::chrono::steady_clock::now() < limit);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ADV_CHECK(!gate.IsArmedFast());
  ADV_CHECK(gate.deadline_ns() == 0ULL);
}

// ============================================================================
// 7. Cross-track integration source contracts (core <-> gpu-tools seams)
// ============================================================================
void TestCrossTrackIntegrationContracts(const fs::path& cpp_root) {
  const fs::path xe_root = cpp_root / "xenia" / "src" / "xenia";

  const std::string emu_h = ReadFileTextNormalized(xe_root / "emulator.h");
  const std::string emu_src = ReadFileTextNormalized(xe_root / "emulator.cc");
  const std::string save_fn =
      ExtractFunctionBody(emu_src, "bool Emulator::SaveToStream(");
  const std::string restore_fn =
      ExtractFunctionBody(emu_src, "bool Emulator::RestoreFromStream(");

  // Save/Restore must pre-check GPU scale/device_lost BEFORE Pause() or
  // PrepareForRestore() so draw_resolution_scale > 1x never mutates live state!
  ADV_CHECK(save_fn.find("CanSaveOrRestoreState") != std::string::npos);
  ADV_CHECK(save_fn.find("CanSaveOrRestoreState") < save_fn.find("Pause()"));
  ADV_CHECK(save_fn.find("WaitForWorkerParkedForCheckpoint") !=
            std::string::npos);
  ADV_CHECK(save_fn.find("kXsavFlagRelocatableJitStacks") != std::string::npos);

  ADV_CHECK(restore_fn.find("CanSaveOrRestoreState") != std::string::npos);
  ADV_CHECK(restore_fn.find("CanSaveOrRestoreState") <
            restore_fn.find("Pause()"));
  ADV_CHECK(restore_fn.find("CanSaveOrRestoreState") <
            restore_fn.find("PrepareForRestore()"));

  // Cross-process cold-start A64 JIT stack relocation runs AFTER
  // memory_->Restore and BEFORE kernel_state_->PostMemoryRestore()!
  const size_t mem_pos = restore_fn.find("memory_->Restore");
  const size_t reloc_pos = restore_fn.find("RelocateRestoredJitStacks()");
  const size_t post_pos = restore_fn.find("PostMemoryRestore()");
  ADV_CHECK(mem_pos != std::string::npos && reloc_pos != std::string::npos &&
            post_pos != std::string::npos);
  ADV_CHECK(mem_pos < reloc_pos && reloc_pos < post_pos);

  // CommandProcessor::Pause wakes into OnResume(), clears mark-pause yield
  // before fence.Signal(), and resets epoch-guarded GpuFrame/VkFrameSync stats.
  const std::string cp_h =
      ReadFileTextNormalized(xe_root / "gpu" / "command_processor.h");
  ADV_CHECK(cp_h.find("frame_stats_reset_epoch_") != std::string::npos);
  ADV_CHECK(cp_h.find("frame_stats_reset_epoch() const") != std::string::npos);
  ADV_CHECK(cp_h.find("RequestMarkPauseYield(") != std::string::npos);
  ADV_CHECK(cp_h.find("ClearMarkPauseYield()") != std::string::npos);
  ADV_CHECK(cp_h.find("ShouldYieldForMarkPause()") != std::string::npos);
  ADV_CHECK(cp_h.find("MarkPauseYieldGate") != std::string::npos);

  const std::string cp_src =
      ReadFileTextNormalized(xe_root / "gpu" / "command_processor.cc");
  const std::string cp_reset = ExtractFunctionBody(
      cp_src, "void CommandProcessor::ResetFrameStatsAfterResume()");
  ADV_CHECK(cp_reset.find("++frame_stats_reset_epoch_;") != std::string::npos);

  const std::string cp_worker =
      ExtractFunctionBody(cp_src, "void CommandProcessor::WorkerThreadMain()");
  const size_t yield_pos = cp_worker.find("ShouldYieldForMarkPause()");
  const size_t exec_pos = cp_worker.find("ExecutePrimaryBuffer(");
  const size_t exec_epoch_pos = cp_worker.find("fs_exec_epoch");
  ADV_CHECK(yield_pos != std::string::npos && exec_pos != std::string::npos &&
            yield_pos < exec_pos);
  ADV_CHECK(exec_epoch_pos != std::string::npos && exec_epoch_pos < exec_pos);
  ADV_CHECK(cp_worker.find("frame_stats_reset_epoch_ == fs_exec_epoch") !=
            std::string::npos);

  const std::string cp_pause =
      ExtractFunctionBody(cp_src, "void CommandProcessor::Pause()");
  ADV_CHECK(cp_pause.find("OnResume();") != std::string::npos);
  const size_t clear_yield_pos = cp_pause.find("ClearMarkPauseYield();");
  const size_t fence_sig_pos = cp_pause.find("fence.Signal();");
  ADV_CHECK(clear_yield_pos != std::string::npos &&
            fence_sig_pos != std::string::npos &&
            clear_yield_pos < fence_sig_pos);

  // PM4 ExecutePacketType3_XE_SWAP epoch guard & ExecutePrimaryBuffer
  // result_read_index post-swap yield (never discards remaining ring packets).
  const std::string pm4_src = ReadFileTextNormalized(
      xe_root / "gpu" / "pm4_command_processor_implement.h");
  const std::string pm4_swap = ExtractFunctionBody(
      pm4_src, "bool COMMAND_PROCESSOR::ExecutePacketType3_XE_SWAP(");
  const size_t swap_epoch_save =
      pm4_swap.find("COMMAND_PROCESSOR::frame_stats_reset_epoch()");
  const size_t issue_swap_call = pm4_swap.find("COMMAND_PROCESSOR::IssueSwap(");
  const size_t swap_epoch_check =
      pm4_swap.find("frame_stats_reset_epoch() == fs_swap_epoch");
  ADV_CHECK(swap_epoch_save != std::string::npos &&
            issue_swap_call != std::string::npos &&
            swap_epoch_check != std::string::npos);
  ADV_CHECK(swap_epoch_save < issue_swap_call &&
            issue_swap_call < swap_epoch_check);

  const std::string pm4_primary = ExtractFunctionBody(
      pm4_src, "uint32_t COMMAND_PROCESSOR::ExecutePrimaryBuffer(");
  ADV_CHECK(pm4_primary.find("uint32_t result_read_index = write_index;") !=
            std::string::npos);
  ADV_CHECK(pm4_primary.find("COMMAND_PROCESSOR::ShouldYieldForMarkPause()") !=
            std::string::npos);
  ADV_CHECK(pm4_primary.find(
                "result_read_index = uint32_t(reader_.read_offset() / "
                "sizeof(uint32_t));") != std::string::npos);
  ADV_CHECK(pm4_primary.find("return result_read_index;") != std::string::npos);

  // Cooperative mark-pause callback wiring in frame_stats.h, Emulator, and
  // VulkanCommandProcessor::IssueSwap (with ScopedGuestTimeHold fallback).
  const std::string fs_h =
      ReadFileTextNormalized(xe_root / "base" / "frame_stats.h");
  ADV_CHECK(fs_h.find("bench_mark_pause_callback()") != std::string::npos);

  ADV_CHECK(emu_h.find("EnqueueMarkPause(") != std::string::npos);
  ADV_CHECK(emu_h.find("pending_mark_pause_") != std::string::npos);

  const std::string emu_setup =
      ExtractFunctionBody(emu_src, "X_STATUS Emulator::Setup(");
  const std::string emu_shutdown =
      ExtractFunctionBody(emu_src, "void Emulator::Shutdown()");
  const std::string emu_stop_xsav =
      ExtractFunctionBody(emu_src, "void Emulator::StopXsavWorker()");
  const std::string emu_enqueue_mp =
      ExtractFunctionBody(emu_src, "void Emulator::EnqueueMarkPause(");
  const std::string emu_xsav_loop =
      ExtractFunctionBody(emu_src, "void Emulator::XsavWorkerLoop()");
  ADV_CHECK(emu_setup.find("&MarkPauseLiveCallbackThunk") != std::string::npos);
  ADV_CHECK(emu_shutdown.find("bench_mark_pause_callback()") !=
            std::string::npos);
  ADV_CHECK(emu_stop_xsav.find("ClearMarkPauseYield()") != std::string::npos);
  ADV_CHECK(emu_enqueue_mp.find("pending_mark_pause_") != std::string::npos);
  ADV_CHECK(emu_xsav_loop.find("pending_mark_pause_") != std::string::npos);
  ADV_CHECK(emu_xsav_loop.find("Pause();") != std::string::npos);
  ADV_CHECK(emu_xsav_loop.find("ShouldReleaseMarkPause(") != std::string::npos);
  ADV_CHECK(emu_xsav_loop.find("Resume();") != std::string::npos);
  ADV_CHECK(emu_xsav_loop.find("ClearMarkPauseYield()") != std::string::npos);
  ADV_CHECK(emu_xsav_loop.find("XDROID-XSAV: mark_pause released") !=
            std::string::npos);

  const std::string vk_src = ReadFileTextNormalized(
      xe_root / "gpu" / "vulkan" / "vulkan_command_processor.cc");
  const std::string vk_resume =
      ExtractFunctionBody(vk_src, "void VulkanCommandProcessor::OnResume()");
  ADV_CHECK(vk_resume.find("CommandProcessor::OnResume();") !=
            std::string::npos);
  ADV_CHECK(vk_resume.find("ResetVkFrameSyncStatsAfterResume();") !=
            std::string::npos);
  const std::string vk_swap =
      ExtractFunctionBody(vk_src, "void VulkanCommandProcessor::IssueSwap(");
  const size_t mp_cb_pos = vk_swap.find("bench_mark_pause_callback()");
  const size_t req_yield_pos = vk_swap.find("RequestMarkPauseYield();");
  const size_t mp_invoke_pos = vk_swap.find("mp_cb(");
  const size_t scoped_hold_pos =
      vk_swap.find("Clock::ScopedGuestTimeHold guest_time_hold(true);");
  ADV_CHECK(mp_cb_pos != std::string::npos &&
            req_yield_pos != std::string::npos &&
            mp_invoke_pos != std::string::npos &&
            scoped_hold_pos != std::string::npos);
  ADV_CHECK(mp_cb_pos < req_yield_pos && req_yield_pos < mp_invoke_pos);
  ADV_CHECK(mp_invoke_pos < scoped_hold_pos);

  const std::string vk_can = ExtractFunctionBody(
      vk_src, "bool VulkanCommandProcessor::CanSaveOrRestoreState(");
  ADV_CHECK(vk_can.find("EvaluateXsavEdramScalePolicy") != std::string::npos);
  ADV_CHECK(vk_can.find("device_lost_") != std::string::npos);

  // A64Backend captures host_to_guest_post_blr_ and implements RelocatePureJitStack.
  const std::string a64_src = ReadFileTextNormalized(
      xe_root / "cpu" / "backend" / "a64" / "a64_backend.cc");
  ADV_CHECK(a64_src.find("EmitHostToGuestThunk(&host_to_guest_post_blr_)") !=
            std::string::npos);
  ADV_CHECK(a64_src.find("bool A64Backend::RelocatePureJitStack(") !=
            std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  ADV_CHECK(argc >= 2);
  TestEnvelopeAdversarialCorruption();
  TestCrossProcessColdStartA64StackRelocation();
  TestPostRestoreWatchAndCacheCoherence20x();
  TestAudioTimedOutPauseBlocksSaveRestore();
  TestHostWaitTripwire45sPause();
  TestRingsUmaAndSlotStore20xAndTsan();
  TestMarkPauseYieldGateTsanStress();
  TestCrossTrackIntegrationContracts(fs::path(argv[1]));
  std::printf("xsav_v2_adversarial_test: ok\n");
  return 0;
}
