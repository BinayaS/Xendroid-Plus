// SPDX-License-Identifier: BSD-3-Clause
// Unit tests for Wave 7 Onda 5B (Track 5B — Engine P2 Polish):
// - Task 5B.1 (P2-7 / RF-4): ZeroFG FP16 postprocess parity via shared
//   GetGuestOutputFragmentSpirv helper + CAS FP16 5-tap green-channel docs.
// - Task 5B.2 (P2-3 / RF-5): 'ARLC' V2 (16B) A64 codegen fingerprint header
//   with full V1 (12B) backwards compatibility and cross-config diagnostics.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define XENIA_UI_VULKAN_PRESENTER_PURE_LOGIC_ONLY
#define XENIA_CPU_BACKEND_A64_STACK_LAYOUT_PURE_LOGIC_ONLY
#include "xenia/cpu/backend/a64/a64_stack_layout.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"

namespace {

#define W7_5B_CHECK(cond)                                                 \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "W7_5B check failed (%s:%d): %s\n", __FILE__,  \
                   __LINE__, #cond);                                      \
      std::abort();                                                       \
    }                                                                     \
  } while (false)

namespace fs = std::filesystem;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_5B_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string ToLowerAscii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return s;
}

void AssertCleanRoomHygiene(const fs::path& path) {
  const std::string lower = ToLowerAscii(ReadSourceText(path));
  const std::string kForbiddenPrefix = std::string("ki") + "wi_";
  const std::string kForbiddenLicense = std::string("poly") + "form";
  W7_5B_CHECK(lower.find(kForbiddenPrefix) == std::string::npos);
  W7_5B_CHECK(lower.find(kForbiddenLicense) == std::string::npos);
}

std::string ExtractBraceBlock(const std::string& text,
                              const std::string& anchor) {
  const size_t pos = text.find(anchor);
  W7_5B_CHECK(pos != std::string::npos);
  const size_t open_brace = text.find('{', pos);
  W7_5B_CHECK(open_brace != std::string::npos);
  int depth = 0;
  for (size_t i = open_brace; i < text.size(); ++i) {
    if (text[i] == '{') {
      ++depth;
    } else if (text[i] == '}') {
      if (--depth == 0) {
        return text.substr(open_brace, i - open_brace + 1);
      }
    }
  }
  W7_5B_CHECK(false);
  return {};
}

// ============================================================================
// Task 5B.1 (P2-7 / RF-4): ZeroFG FP16 Parity + CAS FP16 5-Tap Documentation
// ============================================================================

void TestZeroFgFp16AlignmentAndCas5TapDocs(const fs::path& xenia_src) {
  using xe::ui::vulkan::PostprocessEffectSlot;
  using xe::ui::vulkan::PostprocessShaderVariant;
  using xe::ui::vulkan::SelectPostprocessShaderVariant;

  // 1. Pure-logic check: FP16 shader variant selection covers the exact 6
  //    CAS + base SGSR slots and leaves every other slot on kDefault.
  size_t fp16_count = 0;
  for (uint32_t i = 0; i < uint32_t(PostprocessEffectSlot::kCount); ++i) {
    const auto slot = PostprocessEffectSlot(i);
    W7_5B_CHECK(SelectPostprocessShaderVariant(slot, false) ==
                PostprocessShaderVariant::kDefault);
    if (SelectPostprocessShaderVariant(slot, true) ==
        PostprocessShaderVariant::kFp16Relaxed) {
      ++fp16_count;
    }
  }
  W7_5B_CHECK(fp16_count == 6u);

  // 2. Source contract checks for vulkan_presenter.cc,
  //    vulkan_presenter_zerofg_device_context.inc, and
  //    guest_output_ffx_cas_fp16_common.glsli.
  const fs::path presenter_cc_path =
      xenia_src / "ui" / "vulkan" / "vulkan_presenter.cc";
  const fs::path zerofg_inc_path =
      xenia_src / "ui" / "vulkan" /
      "vulkan_presenter_zerofg_device_context.inc";
  const fs::path cas_fp16_glsli_path =
      xenia_src / "ui" / "shaders" / "guest_output_ffx_cas_fp16_common.glsli";

  AssertCleanRoomHygiene(presenter_cc_path);
  AssertCleanRoomHygiene(zerofg_inc_path);
  AssertCleanRoomHygiene(cas_fp16_glsli_path);

  const std::string presenter_cc = ReadSourceText(presenter_cc_path);
  const std::string zerofg_inc = ReadSourceText(zerofg_inc_path);
  const std::string cas_glsli = ReadSourceText(cas_fp16_glsli_path);

  // CVar default is promoted to true (Wave 7 Onda 5 Gate O5-3 N=8 PASS) while
  // keeping boot prop override, ZERO UPDATE_from_*, and documenting the 5-tap
  // green-channel CAS FP16 approximation + ZeroFG applicability.
  const size_t cvar_pos = presenter_cc.find("vulkan_postprocess_fp16, true");
  W7_5B_CHECK(cvar_pos != std::string::npos);
  const size_t cvar_end = presenter_cc.find(");", cvar_pos);
  W7_5B_CHECK(cvar_end != std::string::npos);
  const std::string cvar_decl =
      presenter_cc.substr(cvar_pos, cvar_end - cvar_pos);
  W7_5B_CHECK(cvar_decl.find("5-tap") != std::string::npos);
  W7_5B_CHECK(cvar_decl.find("ZeroFG") != std::string::npos);
  W7_5B_CHECK(cvar_decl.find("debug.xendroid.postprocess_fp16") !=
              std::string::npos);
  W7_5B_CHECK(presenter_cc.find("UPDATE_from_bool(vulkan_postprocess_fp16") ==
              std::string::npos);

  // Shared helper GetGuestOutputFragmentSpirv MUST be defined AFTER
  // `namespace shaders` and BEFORE `#include
  // "xenia/ui/vulkan/vulkan_presenter_zerofg_device_context.inc"`.
  const size_t shaders_ns_pos = presenter_cc.find("namespace shaders {");
  const size_t helper_def_pos =
      presenter_cc.find("bool GetGuestOutputFragmentSpirv(");
  const size_t zerofg_include_pos = presenter_cc.find(
      "#include \"xenia/ui/vulkan/vulkan_presenter_zerofg_device_context.inc\"");
  W7_5B_CHECK(shaders_ns_pos != std::string::npos);
  W7_5B_CHECK(helper_def_pos != std::string::npos);
  W7_5B_CHECK(zerofg_include_pos != std::string::npos);
  W7_5B_CHECK(shaders_ns_pos < helper_def_pos);
  W7_5B_CHECK(helper_def_pos < zerofg_include_pos);

  const std::string helper_body =
      ExtractBraceBlock(presenter_cc, "bool GetGuestOutputFragmentSpirv(");
  W7_5B_CHECK(helper_body.find("SelectPostprocessShaderVariant(") !=
              std::string::npos);
  for (const char* fp16_sym : {
           "guest_output_ffx_cas_sharpen_fp16_ps",
           "guest_output_ffx_cas_sharpen_fp16_dither_ps",
           "guest_output_ffx_cas_resample_fp16_ps",
           "guest_output_ffx_cas_resample_fp16_dither_ps",
           "guest_output_sgsr_fp16_ps",
           "guest_output_sgsr_fp16_dither_ps",
       }) {
    W7_5B_CHECK(helper_body.find(fp16_sym) != std::string::npos);
  }

  // Primary presenter InitializeSurfaceIndependent() MUST delegate to
  // GetGuestOutputFragmentSpirv rather than maintaining a duplicated switch.
  const std::string init_vk_body = ExtractBraceBlock(
      presenter_cc, "bool VulkanPresenter::InitializeSurfaceIndependent()");
  W7_5B_CHECK(init_vk_body.find("IsPostprocessFp16EnabledForPresenter()") !=
              std::string::npos);
  W7_5B_CHECK(init_vk_body.find("GetGuestOutputFragmentSpirv(") !=
              std::string::npos);
  W7_5B_CHECK(init_vk_body.find("guest_output_ffx_cas_sharpen_fp16_ps") ==
              std::string::npos);
  W7_5B_CHECK(init_vk_body.find("guest_output_sgsr_fp16_ps") ==
              std::string::npos);

  // ZeroFG InitializeZeroFGDeviceContext() MUST invoke
  // IsPostprocessFp16EnabledForPresenter() and GetGuestOutputFragmentSpirv(),
  // log FP16 activation, and have ZERO duplicated FP32-only CAS/SGSR switch.
  const std::string init_zfg_body = ExtractBraceBlock(
      zerofg_inc, "bool VulkanPresenter::InitializeZeroFGDeviceContext()");
  W7_5B_CHECK(init_zfg_body.find("IsPostprocessFp16EnabledForPresenter()") !=
              std::string::npos);
  W7_5B_CHECK(init_zfg_body.find("GetGuestOutputFragmentSpirv(") !=
              std::string::npos);
  W7_5B_CHECK(
      init_zfg_body.find(
          "VulkanPresenter (ZeroFG): vulkan_postprocess_fp16 enabled") !=
      std::string::npos);
  W7_5B_CHECK(init_zfg_body.find("guest_output_ffx_cas_sharpen_ps") ==
              std::string::npos);
  W7_5B_CHECK(init_zfg_body.find("guest_output_sgsr_ps") == std::string::npos);

  // CAS FP16 GLSLI comments MUST explicitly document the green-channel 5-tap
  // approximation vs 9-tap per-channel RGB of ffx_cas.h while keeping all
  // precision invariants intact.
  W7_5B_CHECK(cas_glsli.find("5-tap") != std::string::npos);
  W7_5B_CHECK(cas_glsli.find("9-tap") != std::string::npos);
  W7_5B_CHECK(cas_glsli.find("green-channel") != std::string::npos ||
              cas_glsli.find("green channel") != std::string::npos);
  W7_5B_CHECK(cas_glsli.find("ffx_cas.h") != std::string::npos);
  W7_5B_CHECK(cas_glsli.find("precision mediump float;") != std::string::npos);
  W7_5B_CHECK(cas_glsli.find("precision highp int;") != std::string::npos);
  const size_t dither_pos = cas_glsli.find("#include \"dither_8bpc.xesli\"");
  const size_t mediump_pos = cas_glsli.find("precision mediump float;");
  W7_5B_CHECK(dither_pos != std::string::npos && dither_pos < mediump_pos);
  W7_5B_CHECK(cas_glsli.find("highp vec2(") == std::string::npos);
  W7_5B_CHECK(cas_glsli.find("highp ivec2(") == std::string::npos);
}

// ============================================================================
// Task 5B.2 (P2-3 / RF-5): 'ARLC' V2 (16B) Codegen Fingerprint + V1 (12B)
// ============================================================================

void TestArlcV2CodegenFingerprintAndV1Compat(const fs::path& xenia_src) {
  using namespace xe::cpu::backend::a64;

  // 1. Version constants & header sizes.
  static_assert(kA64JitRelocVersionV1 == 1u);
  static_assert(kA64JitRelocVersionV2 == 2u);
  static_assert(kA64JitRelocVersion == kA64JitRelocVersionV2);
  static_assert(kA64JitRelocHeaderSizeV1 == 12u);
  static_assert(kA64JitRelocHeaderSizeV2 == 16u);
  static_assert(sizeof(A64JitStackFrameReloc) == 24u);

  // 2. Distinct bitmask mapping for all 4 A64 codegen flags.
  W7_5B_CHECK(MakeA64CodegenFingerprint(false, false, false, false) ==
              kA64CodegenBitNone);
  const A64CodegenFingerprint b_dyn =
      MakeA64CodegenFingerprint(true, false, false, false);
  const A64CodegenFingerprint b_dir =
      MakeA64CodegenFingerprint(false, true, false, false);
  const A64CodegenFingerprint b_pic =
      MakeA64CodegenFingerprint(false, false, true, false);
  const A64CodegenFingerprint b_tail =
      MakeA64CodegenFingerprint(false, false, false, true);

  W7_5B_CHECK(b_dyn == kA64CodegenBitDynamicReturnSiteHelper);
  W7_5B_CHECK(b_dir == kA64CodegenBitDirectCalls);
  W7_5B_CHECK(b_pic == kA64CodegenBitIndirectCallPic);
  W7_5B_CHECK(b_tail == kA64CodegenBitTailBranchNoStackpoint);

  // All 4 bits are non-zero and pairwise disjoint.
  W7_5B_CHECK(b_dyn != 0u && b_dir != 0u && b_pic != 0u && b_tail != 0u);
  W7_5B_CHECK((b_dyn & b_dir) == 0u);
  W7_5B_CHECK((b_dyn & b_pic) == 0u);
  W7_5B_CHECK((b_dyn & b_tail) == 0u);
  W7_5B_CHECK((b_dir & b_pic) == 0u);
  W7_5B_CHECK((b_dir & b_tail) == 0u);
  W7_5B_CHECK((b_pic & b_tail) == 0u);

  // 3-arg default assumes tail_branch_no_stackpoint = true.
  W7_5B_CHECK(MakeA64CodegenFingerprint(false, false, false) == b_tail);

  // Full 16-state truth table produces 16 distinct fingerprints.
  bool seen[16] = {};
  for (uint32_t m = 0; m < 16u; ++m) {
    const uint32_t fp = MakeA64CodegenFingerprint(
        (m & 1u) != 0u, (m & 2u) != 0u, (m & 4u) != 0u, (m & 8u) != 0u);
    W7_5B_CHECK(fp < 16u);
    W7_5B_CHECK(!seen[fp]);
    seen[fp] = true;
  }

  // 3. FormatA64CodegenFingerprintDiff: identical -> "none", each bit in both
  //    directions (1->0 and 0->1), multi-bit diff, and unknown high bits.
  const uint32_t all_bits = b_dyn | b_dir | b_pic | b_tail;
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(0u, 0u) == "none");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(all_bits, all_bits) == "none");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(b_dyn, 0u) ==
              "a64_dynamic_return_site_helper(1->0)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(0u, b_dyn) ==
              "a64_dynamic_return_site_helper(0->1)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(b_dir, 0u) ==
              "a64_direct_calls(1->0)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(0u, b_dir) ==
              "a64_direct_calls(0->1)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(b_pic, 0u) ==
              "a64_indirect_call_pic(1->0)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(0u, b_pic) ==
              "a64_indirect_call_pic(0->1)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(b_tail, 0u) ==
              "a64_tail_branch_no_stackpoint(1->0)");
  W7_5B_CHECK(FormatA64CodegenFingerprintDiff(0u, b_tail) ==
              "a64_tail_branch_no_stackpoint(0->1)");

  const std::string multi_diff = FormatA64CodegenFingerprintDiff(
      MakeA64CodegenFingerprint(true, false, true, true),
      MakeA64CodegenFingerprint(false, true, true, false));
  W7_5B_CHECK(multi_diff ==
              "a64_dynamic_return_site_helper(1->0), a64_direct_calls(0->1), "
              "a64_tail_branch_no_stackpoint(1->0)");

  const std::string unknown_diff =
      FormatA64CodegenFingerprintDiff(0u, (1u << 16));
  W7_5B_CHECK(unknown_diff != "none" && !unknown_diff.empty());
  W7_5B_CHECK(unknown_diff.find("unknown_bits(0x") != std::string::npos);

  // Sample relocation entries for V1 and V2 round-trip tests.
  A64JitStackFrameReloc r0{};
  r0.stack_slot_offset = 0x218u;
  r0.frame_stack_size = 0x80u;
  r0.guest_func_addr = 0x82104000u;
  r0.guest_target_pc = 0x8210402Cu;
  r0.call_ordinal = 1u;
  r0.total_calls = 3u;
  r0.kind = static_cast<uint8_t>(A64JitFrameRelocKind::kBodyCallBySpanOrdinal);
  r0.flags = kA64JitRelocFlagForbidStackSkewSkip;

  A64JitStackFrameReloc r1{};
  r1.stack_slot_offset = 0x260u;
  r1.frame_stack_size = 0u;
  r1.guest_func_addr = 0u;
  r1.guest_target_pc = 0u;
  r1.kind = static_cast<uint8_t>(A64JitFrameRelocKind::kHostToGuestReturn);
  r1.flags = kA64JitRelocFlagNone;

  const std::vector<A64JitStackFrameReloc> sample_relocs = {r0, r1};

  // 4. V2 (16B) round-trip + raw header layout check.
  const uint32_t expected_fp =
      MakeA64CodegenFingerprint(true, true, false, true);
  std::vector<uint8_t> v2_blob;
  SerializeA64JitRelocBlob(sample_relocs, v2_blob, expected_fp);
  W7_5B_CHECK(v2_blob.size() ==
              16u + sample_relocs.size() * sizeof(A64JitStackFrameReloc));
  {
    uint32_t magic = 0, version = 0, count = 0, fp = 0;
    std::memcpy(&magic, v2_blob.data() + 0u, 4u);
    std::memcpy(&version, v2_blob.data() + 4u, 4u);
    std::memcpy(&count, v2_blob.data() + 8u, 4u);
    std::memcpy(&fp, v2_blob.data() + 12u, 4u);
    W7_5B_CHECK(magic == kA64JitRelocMagic);
    W7_5B_CHECK(version == kA64JitRelocVersionV2);
    W7_5B_CHECK(count == 2u);
    W7_5B_CHECK(fp == expected_fp);
  }
  {
    std::vector<A64JitStackFrameReloc> decoded;
    uint32_t decoded_fp = 0xDEADBEEFu;
    bool has_fp = false;
    W7_5B_CHECK(DeserializeA64JitRelocBlob(v2_blob.data(), v2_blob.size(),
                                          decoded, &decoded_fp, &has_fp));
    W7_5B_CHECK(has_fp);
    W7_5B_CHECK(decoded_fp == expected_fp);
    W7_5B_CHECK(decoded.size() == sample_relocs.size());
    W7_5B_CHECK(std::memcmp(decoded.data(), sample_relocs.data(),
                            sample_relocs.size() *
                                sizeof(A64JitStackFrameReloc)) == 0);
  }

  // Legacy 2-arg Serialize / 3-arg Deserialize compatibility (used by existing
  // callers such as xsav_v2_adversarial_test).
  {
    std::vector<uint8_t> default_blob;
    SerializeA64JitRelocBlob(sample_relocs, default_blob);
    W7_5B_CHECK(default_blob.size() ==
                16u + sample_relocs.size() * sizeof(A64JitStackFrameReloc));
    std::vector<A64JitStackFrameReloc> decoded;
    W7_5B_CHECK(DeserializeA64JitRelocBlob(default_blob.data(),
                                          default_blob.size(), decoded));
    W7_5B_CHECK(decoded.size() == 2u);
    uint32_t decoded_fp = 99u;
    bool has_fp = false;
    W7_5B_CHECK(DeserializeA64JitRelocBlob(default_blob.data(),
                                          default_blob.size(), decoded,
                                          &decoded_fp, &has_fp));
    W7_5B_CHECK(has_fp);
    W7_5B_CHECK(decoded_fp == 0u);
  }

  // 5. Frozen V1 (12B header, 60B total for 2 entries) backwards compatibility.
  std::vector<uint8_t> v1_blob(12u + 2u * sizeof(A64JitStackFrameReloc), 0u);
  {
    const uint32_t magic = kA64JitRelocMagic;
    const uint32_t version_v1 = 1u;
    const uint32_t count = 2u;
    std::memcpy(v1_blob.data() + 0u, &magic, 4u);
    std::memcpy(v1_blob.data() + 4u, &version_v1, 4u);
    std::memcpy(v1_blob.data() + 8u, &count, 4u);
    std::memcpy(v1_blob.data() + 12u, sample_relocs.data(),
                2u * sizeof(A64JitStackFrameReloc));
    W7_5B_CHECK(v1_blob.size() == 60u);

    std::vector<A64JitStackFrameReloc> decoded;
    uint32_t decoded_fp = 0xDEADBEEFu;
    bool has_fp = true;
    W7_5B_CHECK(DeserializeA64JitRelocBlob(v1_blob.data(), v1_blob.size(),
                                          decoded, &decoded_fp, &has_fp));
    W7_5B_CHECK(!has_fp);
    W7_5B_CHECK(decoded_fp == 0u);
    W7_5B_CHECK(decoded.size() == 2u);
    W7_5B_CHECK(std::memcmp(decoded.data(), sample_relocs.data(),
                            2u * sizeof(A64JitStackFrameReloc)) == 0);
  }

  // 6. Adversarial / boundary rejection cases (truncation, size/version
  //    mismatch, count == 0, count > max, overflow, bad magic).
  auto expect_reject = [](const uint8_t* data, size_t size) {
    std::vector<A64JitStackFrameReloc> out(1);
    uint32_t fp = 0xCAFEBABEu;
    bool has_fp = true;
    W7_5B_CHECK(!DeserializeA64JitRelocBlob(data, size, out, &fp, &has_fp));
    W7_5B_CHECK(out.empty());
    W7_5B_CHECK(!has_fp);
    W7_5B_CHECK(fp == 0u);
  };

  expect_reject(nullptr, 0u);
  expect_reject(v2_blob.data(), 0u);
  expect_reject(v2_blob.data(), 11u);
  // Truncated V2 headers (12B and 15B).
  expect_reject(v2_blob.data(), 12u);
  expect_reject(v2_blob.data(), 15u);
  // V2 header with V1 payload total size (12 + 2 * 24 = 60B).
  expect_reject(v2_blob.data(), 12u + 2u * sizeof(A64JitStackFrameReloc));
  // V2 missing 1 byte or having 1 extra trailing byte.
  expect_reject(v2_blob.data(), v2_blob.size() - 1u);
  {
    std::vector<uint8_t> v2_extra = v2_blob;
    v2_extra.push_back(0xAAu);
    expect_reject(v2_extra.data(), v2_extra.size());
  }
  // V1 header with V2 total size (16 + 2 * 24 = 64B).
  {
    std::vector<uint8_t> v1_padded = v1_blob;
    v1_padded.resize(16u + 2u * sizeof(A64JitStackFrameReloc), 0u);
    expect_reject(v1_padded.data(), v1_padded.size());
  }
  // Bad magic.
  {
    std::vector<uint8_t> bad_magic = v2_blob;
    bad_magic[0] ^= 0xFFu;
    expect_reject(bad_magic.data(), bad_magic.size());
  }
  // Unsupported versions (0, 3, 0xFFFFFFFF).
  for (uint32_t bad_ver : {0u, 3u, 0xFFFFFFFFu}) {
    std::vector<uint8_t> bad = v2_blob;
    std::memcpy(bad.data() + 4u, &bad_ver, 4u);
    expect_reject(bad.data(), bad.size());
  }
  // count == 0 for both V1 and V2.
  {
    uint32_t hdr_v1[3] = {kA64JitRelocMagic, 1u, 0u};
    expect_reject(reinterpret_cast<const uint8_t*>(hdr_v1), sizeof(hdr_v1));
    uint32_t hdr_v2[4] = {kA64JitRelocMagic, 2u, 0u, expected_fp};
    expect_reject(reinterpret_cast<const uint8_t*>(hdr_v2), sizeof(hdr_v2));
  }
  // count > kA64MaxJitRelocFrames and uint32 overflow count == 0xFFFFFFFF.
  for (uint32_t bad_cnt : {kA64MaxJitRelocFrames + 1u, 0xFFFFFFFFu}) {
    std::vector<uint8_t> bad = v2_blob;
    std::memcpy(bad.data() + 8u, &bad_cnt, 4u);
    expect_reject(bad.data(), bad.size());
  }
  // Serialize rejects empty or > kA64MaxJitRelocFrames cleanly.
  {
    std::vector<uint8_t> out = {1u, 2u, 3u};
    SerializeA64JitRelocBlob({}, out, expected_fp);
    W7_5B_CHECK(out.empty());
    std::vector<A64JitStackFrameReloc> too_many(kA64MaxJitRelocFrames + 1u);
    out = {1u};
    SerializeA64JitRelocBlob(too_many, out, expected_fp);
    W7_5B_CHECK(out.empty());
  }

  // 7. Contract verification in a64_backend.cc.
  const fs::path a64_backend_path =
      xenia_src / "cpu" / "backend" / "a64" / "a64_backend.cc";
  AssertCleanRoomHygiene(a64_backend_path);
  const std::string a64_cc = ReadSourceText(a64_backend_path);

  const std::string fp_fn =
      ExtractBraceBlock(a64_cc, "CurrentA64CodegenFingerprint()");
  W7_5B_CHECK(fp_fn.find("MakeA64CodegenFingerprint(") != std::string::npos);
  W7_5B_CHECK(fp_fn.find("cvars::a64_dynamic_return_site_helper") !=
              std::string::npos);
  W7_5B_CHECK(fp_fn.find("cvars::a64_direct_calls") != std::string::npos);
  W7_5B_CHECK(fp_fn.find("cvars::a64_indirect_call_pic") != std::string::npos);
  W7_5B_CHECK(fp_fn.find("cvars::a64_tail_branch_no_stackpoint") !=
              std::string::npos);

  const std::string capture_body =
      ExtractBraceBlock(a64_cc, "bool A64Backend::CapturePureJitStack(");
  W7_5B_CHECK(capture_body.find("SerializeA64JitRelocBlob(") !=
              std::string::npos);
  W7_5B_CHECK(capture_body.find("CurrentA64CodegenFingerprint()") !=
              std::string::npos);

  const std::string relocate_body =
      ExtractBraceBlock(a64_cc, "bool A64Backend::RelocatePureJitStack(");
  W7_5B_CHECK(relocate_body.find("DeserializeA64JitRelocBlob(") !=
              std::string::npos);
  W7_5B_CHECK(relocate_body.find("CurrentA64CodegenFingerprint()") !=
              std::string::npos);
  W7_5B_CHECK(relocate_body.find("FormatA64CodegenFingerprintDiff(") !=
              std::string::npos);
  W7_5B_CHECK(relocate_body.find("XELOGW(") != std::string::npos);
  W7_5B_CHECK(relocate_body.find("XELOGE(") != std::string::npos);
  W7_5B_CHECK(relocate_body.find("ResolveA64RelocatedReturnOffset(") !=
              std::string::npos);
  W7_5B_CHECK(relocate_body.find("ApplyA64PureJitStackRelocations(") !=
              std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  fs::path cpp_dir;
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    const fs::path arg(argv[1]);
    if (fs::exists(arg / "xenia" / "src" / "xenia")) {
      cpp_dir = arg;
    } else if (fs::exists(arg / "emulator-core" / "src" / "main" / "cpp" /
                          "xenia" / "src" / "xenia")) {
      cpp_dir = arg / "emulator-core" / "src" / "main" / "cpp";
    } else {
      cpp_dir = arg;
    }
  } else {
    cpp_dir = fs::path(__FILE__).parent_path().parent_path().parent_path() /
              "main" / "cpp";
  }
  const fs::path xenia_src = cpp_dir / "xenia" / "src" / "xenia";

  TestZeroFgFp16AlignmentAndCas5TapDocs(xenia_src);
  TestArlcV2CodegenFingerprintAndV1Compat(xenia_src);

  std::printf("wave7_onda5b_engine_p2_test: PASS\n");
  return 0;
}
