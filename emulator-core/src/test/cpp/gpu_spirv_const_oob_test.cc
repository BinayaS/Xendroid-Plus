// SPDX-License-Identifier: BSD-3-Clause
// Unit & source-contract tests for WWE 2K15 (#174, 0x545408B6):
// 1. Dynamic float-constant UBO bounds check (a0 / aL) matching Xenos / D3D12
//    CBV hardware (OOB reads clamp access index to 0 and select vec4(0.0) using
//    a bvec4 condition for SPIR-V 1.3 / Mali Valhall compatibility).
// 2. WriteFrameDumpVertexScans reads index buffers via
//    memory_->TranslatePhysical() (avoiding valid=0 preswap false positives)
//    and captures VertexFormat::k_8_8_8_8 byte min/max diagnostics.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "xenia/gpu/gpu_spirv_wave7_helpers.h"

namespace {

namespace fs = std::filesystem;
using xe::gpu::wave7_spirv::EvaluateDynamicFloatConstantIndex;

#define OOB_CHECK(cond)                                                     \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "gpu_spirv_const_oob_test failed (%s:%d): %s\n", \
                   __FILE__, __LINE__, #cond);                              \
      std::abort();                                                         \
    }                                                                       \
  } while (false)

fs::path ResolveCppDir(int argc, char** argv) {
  auto is_cpp_dir = [](const fs::path& p) {
    std::error_code ec;
    return fs::exists(p / "xenia/src/xenia/gpu/spirv_shader_translator.cc", ec);
  };
  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    fs::path arg(argv[1]);
    if (is_cpp_dir(arg)) {
      return arg;
    }
    if (is_cpp_dir(arg / "emulator-core/src/main/cpp")) {
      return arg / "emulator-core/src/main/cpp";
    }
  }
  fs::path cur = fs::current_path();
  for (int depth = 0; depth < 8; ++depth) {
    if (is_cpp_dir(cur)) {
      return cur;
    }
    if (is_cpp_dir(cur / "emulator-core/src/main/cpp")) {
      return cur / "emulator-core/src/main/cpp";
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) {
      break;
    }
    cur = cur.parent_path();
  }
  std::fprintf(stderr, "Could not locate emulator-core/src/main/cpp\n");
  std::abort();
}

std::string ReadNormalizedFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  OOB_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string raw = ss.str();
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if (c != '\r') {
      out.push_back(c);
    }
  }
  return out;
}

void TestDynamicFloatConstantBoundsSemantics() {
  // Mock 256-entry UBO containing non-zero data at every entry.
  std::array<std::array<float, 4>, 256> ubo{};
  for (uint32_t i = 0; i < 256u; ++i) {
    ubo[i] = {float(i + 1), float(i + 2), float(i + 3), float(i + 4)};
  }
  auto load_const = [&](int32_t storage_index, int32_t a0,
                        uint32_t float_count) -> std::array<float, 4> {
    uint32_t safe_idx = 999u;
    const bool in_bounds = EvaluateDynamicFloatConstantIndex(
        storage_index, a0, float_count, &safe_idx);
    OOB_CHECK(safe_idx < float_count);
    const auto loaded = ubo[safe_idx];
    return in_bounds ? loaded : std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f};
  };

  // In-bounds lower edge: c[76 + 0] = c[76].
  {
    uint32_t safe_idx = 0u;
    OOB_CHECK(EvaluateDynamicFloatConstantIndex(76, 0, 256u, &safe_idx));
    OOB_CHECK(safe_idx == 76u);
    const auto v = load_const(76, 0, 256u);
    OOB_CHECK(v[0] == 77.0f && v[3] == 80.0f);
  }

  // In-bounds upper edge: c[76 + 179] = c[255].
  {
    uint32_t safe_idx = 0u;
    OOB_CHECK(EvaluateDynamicFloatConstantIndex(76, 179, 256u, &safe_idx));
    OOB_CHECK(safe_idx == 255u);
    const auto v = load_const(76, 179, 256u);
    OOB_CHECK(v[0] == 256.0f && v[3] == 259.0f);
  }

  // First OOB index: c[76 + 180] = c[256] -> clamped access to 0, returns vec4(0).
  {
    uint32_t safe_idx = 999u;
    OOB_CHECK(!EvaluateDynamicFloatConstantIndex(76, 180, 256u, &safe_idx));
    OOB_CHECK(safe_idx == 0u);
    const auto v = load_const(76, 180, 256u);
    OOB_CHECK(v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f && v[3] == 0.0f);
  }

  // WWE 2K15 sentinel bone 0xFF: maxas clamps 3*255 -> a0=255 -> c[76+255]=c[331]
  // and c[78+255]=c[333], both OOB -> vec4(0.0).
  for (int32_t base : {76, 77, 78}) {
    uint32_t safe_idx = 999u;
    OOB_CHECK(!EvaluateDynamicFloatConstantIndex(base, 255, 256u, &safe_idx));
    OOB_CHECK(safe_idx == 0u);
    const auto v = load_const(base, 255, 256u);
    OOB_CHECK(v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f && v[3] == 0.0f);
  }

  // Negative index via maxa (e.g. c[10 + (-20)] = c[-10] -> 0xFFFFFFF6u >= 256u).
  {
    uint32_t safe_idx = 999u;
    OOB_CHECK(!EvaluateDynamicFloatConstantIndex(10, -20, 256u, &safe_idx));
    OOB_CHECK(safe_idx == 0u);
    const auto v = load_const(10, -20, 256u);
    OOB_CHECK(v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f && v[3] == 0.0f);
  }
  {
    uint32_t safe_idx = 999u;
    OOB_CHECK(!EvaluateDynamicFloatConstantIndex(0, -1, 256u, &safe_idx));
    OOB_CHECK(safe_idx == 0u);
  }

  // Smaller constant array (e.g. packed / partial float_count).
  {
    uint32_t safe_idx = 999u;
    OOB_CHECK(EvaluateDynamicFloatConstantIndex(0, 0, 1u, &safe_idx));
    OOB_CHECK(safe_idx == 0u);
    OOB_CHECK(!EvaluateDynamicFloatConstantIndex(0, 1, 1u, &safe_idx));
    OOB_CHECK(safe_idx == 0u);
  }
}

void TestSpirvOobSourceContract(const fs::path& cpp_dir) {
  const fs::path gpu_dir = cpp_dir / "xenia/src/xenia/gpu";
  const std::string translator_cc =
      ReadNormalizedFile(gpu_dir / "spirv_shader_translator.cc");

  const auto fn_pos =
      translator_cc.find("spv::Id SpirvShaderTranslator::LoadOperandStorage(");
  OOB_CHECK(fn_pos != std::string::npos);
  const auto case_pos = translator_cc.find(
      "case InstructionStorageSource::kConstantFloat:", fn_pos);
  OOB_CHECK(case_pos != std::string::npos);
  const auto end_pos = translator_cc.find("default:", case_pos);
  OOB_CHECK(end_pos != std::string::npos);
  const std::string body = translator_cc.substr(case_pos, end_pos - case_pos);

  // Guard applies only to relative addressing (a0 / aL) and exposes the
  // default-true spirv_bounds_check_float_constants kill-switch, leaving
  // kAbsolute static constant accesses zero-overhead.
  const auto cvar_guard =
      body.find("cvars::spirv_bounds_check_float_constants");
  OOB_CHECK(cvar_guard != std::string::npos);
  const auto rel_guard =
      body.find("operand.storage_addressing_mode !=", cvar_guard);
  OOB_CHECK(rel_guard != std::string::npos);
  OOB_CHECK(body.find("InstructionStorageAddressingMode::kAbsolute",
                      rel_guard) != std::string::npos);

  const std::string gpu_flags_h = ReadNormalizedFile(gpu_dir / "gpu_flags.h");
  const std::string gpu_flags_cc = ReadNormalizedFile(gpu_dir / "gpu_flags.cc");
  OOB_CHECK(gpu_flags_h.find("DECLARE_bool(spirv_bounds_check_float_constants);") !=
            std::string::npos);
  OOB_CHECK(gpu_flags_cc.find("spirv_bounds_check_float_constants, true,") !=
            std::string::npos);

  // Uses actual UBO array length (constant_register_map().float_count).
  OOB_CHECK(body.find("current_shader().constant_register_map().float_count") !=
            std::string::npos);

  // SPIR-V typed unsigned bounds check + clamped access index + bvec4 OpSelect.
  const auto bitcast_pos =
      body.find("builder_->createUnaryOp(spv::OpBitcast, type_uint_, index)");
  const auto uless_pos = body.find("spv::OpULessThan, type_bool_, index_uint");
  const auto safe_idx_pos = body.find(
      "spv::OpSelect, type_uint_, in_bounds, index_uint, const_uint_0_");
  const auto ac_pos = body.find("id_vector_temp_util_.push_back(safe_index);");
  const auto load_pos =
      body.find("spv::Id loaded = builder_->createLoad(vec4_pointer");
  const auto select_vec_pos = body.find("spv::OpSelect, type_float4_,");
  const auto smear_pos = body.find(
      "builder_->smearScalar(spv::NoPrecision, in_bounds, type_bool4_)");
  const auto zero_pos = body.find("loaded, const_float4_0_)");

  OOB_CHECK(bitcast_pos != std::string::npos);
  OOB_CHECK(uless_pos != std::string::npos && uless_pos > bitcast_pos);
  OOB_CHECK(safe_idx_pos != std::string::npos && safe_idx_pos > uless_pos);
  OOB_CHECK(ac_pos != std::string::npos && ac_pos > safe_idx_pos);
  OOB_CHECK(load_pos != std::string::npos && load_pos > ac_pos);
  OOB_CHECK(select_vec_pos != std::string::npos && select_vec_pos > load_pos);
  OOB_CHECK(smear_pos != std::string::npos && smear_pos > select_vec_pos);
  OOB_CHECK(zero_pos != std::string::npos && zero_pos > smear_pos);

  // Never emit a scalar-condition OpSelect on type_float4_ (invalid in
  // SPIR-V 1.3 / Mali Valhall SDEN-3735689).
  OOB_CHECK(body.find("spv::OpSelect, type_float4_, in_bounds,") ==
            std::string::npos);
}

void TestFrameDumpVertexScansSourceContract(const fs::path& cpp_dir) {
  const fs::path vcp_path =
      cpp_dir / "xenia/src/xenia/gpu/vulkan/vulkan_command_processor.cc";
  const std::string vcp = ReadNormalizedFile(vcp_path);

  const auto fn_pos =
      vcp.find("void VulkanCommandProcessor::WriteFrameDumpVertexScans()");
  OOB_CHECK(fn_pos != std::string::npos);
  const auto fn_end = vcp.find("void VulkanCommandProcessor::PollFrameDump()", fn_pos);
  OOB_CHECK(fn_end != std::string::npos);
  const std::string fn_body = vcp.substr(fn_pos, fn_end - fn_pos);

  // Index buffers must be read via memory_->TranslatePhysical(), never
  // shared_memory_->ReadHostMapped() (which breaks on preswap_16bit_indices).
  OOB_CHECK(fn_body.find("memory_->TranslatePhysical(uint32_t(base))") !=
            std::string::npos);
  OOB_CHECK(fn_body.find("read_indices(") != std::string::npos);
  OOB_CHECK(fn_body.find("read(scan.index_base") == std::string::npos);

  // Diagnostic scan supports VertexFormat::k_8_8_8_8 (1-word 4-byte min/max).
  OOB_CHECK(fn_body.find("attribute.format == xenos::VertexFormat::k_8_8_8_8") !=
            std::string::npos);
  OOB_CHECK(fn_body.find(":u8[{}-{},{}-{},{}-{},{}-{}]") != std::string::npos);

  // DumpFrameDraw attribute capture switch includes k_8_8_8_8.
  const auto cap_pos = vcp.find("case xenos::VertexFormat::k_16_16_16_16_FLOAT:", fn_end);
  OOB_CHECK(cap_pos != std::string::npos);
  const std::string cap_slice = vcp.substr(cap_pos, 300);
  OOB_CHECK(cap_slice.find("case xenos::VertexFormat::k_8_8_8_8:") !=
            std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestDynamicFloatConstantBoundsSemantics();
  const fs::path cpp_dir = ResolveCppDir(argc, argv);
  TestSpirvOobSourceContract(cpp_dir);
  TestFrameDumpVertexScansSourceContract(cpp_dir);
  std::puts("gpu_spirv_const_oob_test: PASS");
  return 0;
}
