// SPDX-License-Identifier: BSD-3-Clause
// Unit & source-contract tests for Forza Horizon 1 & 2 (#65, merge_tiling_bands):
// 1. TilingBandDrawSet stores first_band per slot (preserved across rehash!)
//    and returns InsertResult::{kNew, kSameBand, kEarlierBand} so intra-band
//    replays in Band 0, Band 1, and Band 2 execute cleanly while earlier-band
//    duplicates are skipped.
// 2. Epoch Clear() and UINT32_MAX wraparound invalidate prior keys cleanly.
// 3. PM4_SET_BIN_SELECT (64-bit) calls OnBinSelectWritten() in both
//    IbOpKind::kBinSelect (cached IB replay) and ExecutePacketType3.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "xenia/gpu/tiling_band_draw_set.h"

namespace {

namespace fs = std::filesystem;
using xe::gpu::TilingBandDrawSet;
using Result = TilingBandDrawSet::InsertResult;

#define TBM_CHECK(cond)                                                       \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "gpu_tiling_band_merge_test failed (%s:%d): %s\n", \
                   __FILE__, __LINE__, #cond);                                \
      std::abort();                                                           \
    }                                                                         \
  } while (false)

fs::path ResolveCppDir(int argc, char** argv) {
  auto is_cpp_dir = [](const fs::path& p) {
    std::error_code ec;
    return fs::exists(p / "xenia/src/xenia/gpu/command_processor.cc", ec);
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
  TBM_CHECK(in.good());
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

// Mirrors CommandProcessor::PrepareTilingBandDraw() execution policy.
struct DrawDecision {
  bool should_draw = false;
  bool from_later_band = false;
  Result insert_result = Result::kNew;
};

DrawDecision DecideBandDraw(TilingBandDrawSet& set, uint64_t key,
                            uint32_t band) {
  const Result r = set.Insert(key, band);
  if (r == Result::kEarlierBand) {
    return DrawDecision{false, false, r};
  }
  return DrawDecision{true, band > 0u, r};
}

void TestBand0ReplayAllowed() {
  TilingBandDrawSet set;
  constexpr uint64_t kKey = 0x8000000012340004ull;

  const auto d1 = DecideBandDraw(set, kKey, 0u);
  const auto d2 = DecideBandDraw(set, kKey, 0u);
  const auto d3 = DecideBandDraw(set, kKey, 0u);

  TBM_CHECK(d1.insert_result == Result::kNew && d1.should_draw &&
            !d1.from_later_band);
  TBM_CHECK(d2.insert_result == Result::kSameBand && d2.should_draw &&
            !d2.from_later_band);
  TBM_CHECK(d3.insert_result == Result::kSameBand && d3.should_draw &&
            !d3.from_later_band);
  TBM_CHECK(set.count == 1u);
}

void TestBand1SkipsBand0Key() {
  TilingBandDrawSet set;
  constexpr uint64_t kKey = 0x00100020ull;

  const auto b0 = DecideBandDraw(set, kKey, 0u);
  TBM_CHECK(b0.insert_result == Result::kNew && b0.should_draw &&
            !b0.from_later_band);

  const auto b1 = DecideBandDraw(set, kKey, 1u);
  TBM_CHECK(b1.insert_result == Result::kEarlierBand && !b1.should_draw);

  const auto b2 = DecideBandDraw(set, kKey, 2u);
  TBM_CHECK(b2.insert_result == Result::kEarlierBand && !b2.should_draw);
}

// Primary regression test for Bug #1: 2-pass / 3-pass intra-band replay of an
// object that first appears in Band 1 (absent from Band 0) MUST execute all
// passes in Band 1 with from_later_band == true, then skip in Band 2.
void TestBand1ReplayAllowedFixesLaterBandDrop() {
  TilingBandDrawSet set;
  constexpr uint64_t kKey = 0x80000000DEADBEEFull;

  // 3 replays within Band 1 (e.g. 2-pass stencil shadow volume or 2-pass glass).
  const auto b1_1 = DecideBandDraw(set, kKey, 1u);
  const auto b1_2 = DecideBandDraw(set, kKey, 1u);
  const auto b1_3 = DecideBandDraw(set, kKey, 1u);
  TBM_CHECK(b1_1.insert_result == Result::kNew && b1_1.should_draw &&
            b1_1.from_later_band);
  TBM_CHECK(b1_2.insert_result == Result::kSameBand && b1_2.should_draw &&
            b1_2.from_later_band);
  TBM_CHECK(b1_3.insert_result == Result::kSameBand && b1_3.should_draw &&
            b1_3.from_later_band);

  // Same key encountered again in Band 2 -> skipped as kEarlierBand.
  const auto b2 = DecideBandDraw(set, kKey, 2u);
  TBM_CHECK(b2.insert_result == Result::kEarlierBand && !b2.should_draw);
}

void TestBand2ReplayAllowed() {
  TilingBandDrawSet set;
  constexpr uint64_t kKey = 0x80000000CAFEBABEull;

  const auto b2_1 = DecideBandDraw(set, kKey, 2u);
  const auto b2_2 = DecideBandDraw(set, kKey, 2u);
  TBM_CHECK(b2_1.insert_result == Result::kNew && b2_1.should_draw &&
            b2_1.from_later_band);
  TBM_CHECK(b2_2.insert_result == Result::kSameBand && b2_2.should_draw &&
            b2_2.from_later_band);
}

void TestRehashPreservesFirstBand() {
  TilingBandDrawSet set;
  // Insert 4096 keys in Band 0 (initial capacity = 8192 -> exactly half load).
  constexpr uint32_t kBand0Count = 4096u;
  constexpr uint32_t kBand1Count = 128u;
  for (uint32_t i = 0; i < kBand0Count; ++i) {
    const uint64_t key = 0x10000000ull + uint64_t(i) * 4u;
    TBM_CHECK(set.Insert(key, 0u) == Result::kNew);
  }
  TBM_CHECK(set.slots.size() == 8192u);
  TBM_CHECK(set.count == kBand0Count);

  // Inserting new keys during Band 1 triggers growth (8192 -> 16384).
  for (uint32_t i = 0; i < kBand1Count; ++i) {
    const uint64_t key = 0x20000000ull + uint64_t(i) * 4u;
    TBM_CHECK(set.Insert(key, 1u) == Result::kNew);
  }
  TBM_CHECK(set.slots.size() == 16384u);
  TBM_CHECK(set.count == kBand0Count + kBand1Count);

  // Every original Band 0 key MUST still report kEarlierBand in Band 1 (never
  // corrupted to first_band = 1 during rehash!).
  for (uint32_t i = 0; i < kBand0Count; ++i) {
    const uint64_t key = 0x10000000ull + uint64_t(i) * 4u;
    TBM_CHECK(set.Insert(key, 1u) == Result::kEarlierBand);
  }

  // Every Band 1 key MUST report kSameBand in Band 1 and kEarlierBand in Band 2.
  for (uint32_t i = 0; i < kBand1Count; ++i) {
    const uint64_t key = 0x20000000ull + uint64_t(i) * 4u;
    TBM_CHECK(set.Insert(key, 1u) == Result::kSameBand);
    TBM_CHECK(set.Insert(key, 2u) == Result::kEarlierBand);
  }
}

void TestEpochClearAndWrap() {
  TilingBandDrawSet set;
  constexpr uint64_t kKey = 0x00400010ull;

  TBM_CHECK(set.Insert(kKey, 0u) == Result::kNew);
  TBM_CHECK(set.Insert(kKey, 1u) == Result::kEarlierBand);

  // Normal O(1) Clear invalidates prior sequence.
  set.Clear();
  TBM_CHECK(set.count == 0u);
  TBM_CHECK(set.Insert(kKey, 1u) == Result::kNew);
  TBM_CHECK(set.Insert(kKey, 1u) == Result::kSameBand);

  // Epoch wraparound UINT32_MAX -> 0 -> 1 zeroes slot epochs cleanly.
  set.epoch = UINT32_MAX;
  TBM_CHECK(set.Insert(0x00800004ull, 0u) == Result::kNew);
  set.Clear();
  TBM_CHECK(set.epoch == 1u);
  TBM_CHECK(set.count == 0u);
  TBM_CHECK(set.Insert(0x00800004ull, 0u) == Result::kNew);
  TBM_CHECK(set.Insert(kKey, 0u) == Result::kNew);
}

void TestSourceContracts(const fs::path& cpp_dir) {
  const fs::path gpu_dir = cpp_dir / "xenia/src/xenia/gpu";
  const std::string cp_h = ReadNormalizedFile(gpu_dir / "command_processor.h");
  const std::string cp_cc = ReadNormalizedFile(gpu_dir / "command_processor.cc");
  const std::string pm4_h =
      ReadNormalizedFile(gpu_dir / "pm4_command_processor_implement.h");

  // Fix #1: command_processor.{h,cc} uses TilingBandDrawSet::InsertResult.
  TBM_CHECK(cp_h.find("#include \"xenia/gpu/tiling_band_draw_set.h\"") !=
            std::string::npos);
  const auto prep_pos =
      cp_cc.find("bool CommandProcessor::PrepareTilingBandDraw()");
  TBM_CHECK(prep_pos != std::string::npos);
  const auto prep_end = cp_cc.find("\n}", prep_pos);
  TBM_CHECK(prep_end != std::string::npos);
  const std::string prep_body = cp_cc.substr(prep_pos, prep_end - prep_pos);
  TBM_CHECK(prep_body.find("TilingBandDrawSet::InsertResult::kEarlierBand") !=
            std::string::npos);
  TBM_CHECK(prep_body.find("tiling_band_draw_from_later_band_ = band > 0;") !=
            std::string::npos);
  TBM_CHECK(prep_body.find("return tiling_band_ == 0;") == std::string::npos);

  // Fix #2: OnBinSelectWritten() called in BOTH IbOpKind::kBinSelect and
  // PM4_SET_BIN_SELECT (64-bit).
  {
    const auto ib_pos = pm4_h.find("case IbOpKind::kBinSelect:");
    TBM_CHECK(ib_pos != std::string::npos);
    const auto ib_end = pm4_h.find("break;", ib_pos);
    TBM_CHECK(ib_end != std::string::npos);
    const std::string ib_body = pm4_h.substr(ib_pos, ib_end - ib_pos);
    TBM_CHECK(ib_body.find("COMMAND_PROCESSOR::OnBinSelectWritten();") !=
              std::string::npos);
  }
  {
    const auto pkt_pos = pm4_h.find("case PM4_SET_BIN_SELECT: {");
    TBM_CHECK(pkt_pos != std::string::npos);
    const auto pkt_end = pm4_h.find("} break;", pkt_pos);
    TBM_CHECK(pkt_end != std::string::npos);
    const std::string pkt_body = pm4_h.substr(pkt_pos, pkt_end - pkt_pos);
    TBM_CHECK(pkt_body.find("COMMAND_PROCESSOR::OnBinSelectWritten();") !=
              std::string::npos);
  }
}

}  // namespace

int main(int argc, char** argv) {
  TestBand0ReplayAllowed();
  TestBand1SkipsBand0Key();
  TestBand1ReplayAllowedFixesLaterBandDrop();
  TestBand2ReplayAllowed();
  TestRehashPreservesFirstBand();
  TestEpochClearAndWrap();
  TestSourceContracts(ResolveCppDir(argc, argv));
  std::puts("gpu_tiling_band_merge_test: PASS");
  return 0;
}
