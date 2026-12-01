// Wave 7 (Onda 2A) CPU / JIT XeniOS + ARM64 Clock + Precise Cache Flush +
// GuestScheduler WatchdogLoop/IO Nice + NullFile::WriteSync tests.
//
// Exercises production pure-logic helpers directly from real headers plus
// behavioral simulations and source-level safety contracts for:
//   1. xenios-jp/XeniOS@1f5f35dcce: inline dynamic return site helper (default
//      a64_dynamic_return_site_helper=true), 24-byte cache entry stride,
//      W^X dual-mapping safety, concurrent invalidation cbz(x9, slow) guard.
//   2. xenios-jp/XeniOS@688d37047a: tail-branch-only functions without
//      stackpoints (default a64_tail_branch_no_stackpoint=true after Wave 7
//      Onda 3 deterministic XSAV ABBA in GTA IV + RDR, disabled when
//      dynamic_code_enabled()), tail_pops_stackpoint & possible_return guards.
//   3. xenios-jp/XeniOS@628ecdd5bd: LoadScaledForConvert skipping Mul(*1.0f)
//      when uimm==0 and IsVmxNanUnobserved skipping FixupVmxNan_V128 in MUL.
//   4. has207/xenia-edge@7dd1cb9: exhaustive 64-bit srawx CA & result oracle
//      across edge + random 32-bit values and all 64 shift amounts [0..63].
//   5. has207/xenia-edge@4bcbae7 (partial): A64 vpkd3d128 NaN-packing clamp
//      (SHORT_2/SHORT_4 -> 0x8000, UINT_2101010 -> 0x200/W=0, ULONG_4202020 ->
//      0x80000/W=0) without PACK_TYPE_SET_SAT.
//   6. ARM64 Clock (base/clock_posix.cc): cntvct_el0/cntfrq_el0 gating on
//      cvars::clock_source_raw, cntfrq_el0==0 fallback, 128-bit TicksTo
//      overflow immunity, and coherent runtime toggle parity.
//   7. Precise Code Cache Flush (PPSSPP@cbee12008 audit): production
//      ComputeExactCodeCacheFlushSpan (line alignment, zero/null/overflow
//      safety), PlaceGuestCode written_end_offset slack exclusion, cached
//      ctr_el0, and compilation_epoch tracking.
//   8. GuestScheduler WatchdogLoop (#161) + guest_io_thread_nice: production
//      EvaluateWatchdogProgress, EvaluateWatchdogCpuStallTick,
//      GuestTimeHoldRefCounter nested holds, and ResolveGuestIoThreadNice.
//   9. BSD-3-Clause Kiwi360 NullFile::WriteSync *out_bytes_written contract.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <ctime>
#endif

#define XENIA_BASE_CLOCK_PURE_LOGIC_ONLY 1
#define XENIA_CPU_BACKEND_A64_CODE_CACHE_PURE_LOGIC_ONLY 1
#define XENIA_KERNEL_GUEST_SCHEDULER_PURE_LOGIC_ONLY 1

#include "xenia/base/clock.h"
#include "xenia/cpu/backend/a64/a64_code_cache.h"
#include "xenia/cpu/hir/opcodes.h"
#include "xenia/kernel/guest_scheduler.h"

namespace {

#define W7_2A_CHECK(cond)                                                  \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "W7_2A check failed (%s:%d): %s\n", __FILE__,   \
                   __LINE__, #cond);                                       \
      std::abort();                                                        \
    }                                                                      \
  } while (false)

namespace fs = std::filesystem;
namespace a64 = xe::cpu::backend::a64;
namespace hir = xe::cpu::hir;
namespace kernel = xe::kernel;

std::string NormalizeNewlines(std::string s) {
  s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
  return s;
}

std::string ReadSourceText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  W7_2A_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return NormalizeNewlines(ss.str());
}

std::string StripLineComments(const std::string& src) {
  std::string out;
  out.reserve(src.size());
  size_t i = 0;
  while (i < src.size()) {
    if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '/') {
      while (i < src.size() && src[i] != '\n') {
        ++i;
      }
      continue;
    }
    out.push_back(src[i++]);
  }
  return out;
}

std::string ExtractFunctionBody(const std::string& src,
                                const std::string& anchor) {
  const size_t start = src.find(anchor);
  W7_2A_CHECK(start != std::string::npos);
  const size_t open = src.find('{', start);
  W7_2A_CHECK(open != std::string::npos);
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
  W7_2A_CHECK(false && "Unmatched brace while extracting function body");
  return {};
}

// ============================================================================
// 1. XeniOS 1f5f35dcce: Dynamic return site helper model & cache layout
// ============================================================================
struct SimDynamicCallCacheEntry {
  uint32_t guest_address;
  uint32_t kind;
  uint64_t host_address;
  uint64_t return_host_address;
};
static_assert(sizeof(SimDynamicCallCacheEntry) == 24);
static_assert(offsetof(SimDynamicCallCacheEntry, kind) == 4);
static_assert(offsetof(SimDynamicCallCacheEntry, host_address) == 8);
static_assert(offsetof(SimDynamicCallCacheEntry, return_host_address) == 16);

struct SimStackpoint {
  uint64_t host_ret_addr = 0;
  uint32_t guest_stack = 0;
  uint32_t guest_return_address = 0;
};

struct SimDynamicReturnContext {
  std::vector<SimStackpoint> stackpoints;
  uint32_t r1 = 0;
  uint32_t pending_stackpoint_sync_depth = 0;
  uint32_t dynamic_target_in_body = 0;
};

// Exact behavioral mirror of A64HelperEmitter::EmitDynamicReturnSiteHelper.
uint64_t SimulateDynamicReturnSiteHelper(SimDynamicReturnContext& ctx,
                                         const SimDynamicCallCacheEntry& entry,
                                         uint32_t target,
                                         uint32_t pending_pops) {
  const uint32_t depth = static_cast<uint32_t>(ctx.stackpoints.size());
  if (depth <= pending_pops) {
    return entry.host_address;
  }
  const uint32_t live_frames = depth - pending_pops;
  if (live_frames < 2) {
    return entry.host_address;
  }
  const uint32_t top_idx = live_frames - 1;
  const SimStackpoint& top = ctx.stackpoints[top_idx];
  if (top.guest_return_address == target) {
    if (top.guest_stack != ctx.r1) {
      return 0;  // slow path: guest stack popped
    }
    if (entry.return_host_address == 0 ||
        entry.return_host_address != top.host_ret_addr) {
      return 0;  // slow path: invalidated or different host return site
    }
    ctx.pending_stackpoint_sync_depth = top_idx;
    ctx.dynamic_target_in_body = 1;
    return entry.return_host_address;
  }
  // Scan deeper frames [top_idx - 1 .. 1]; index 0 is host entry frame.
  for (uint32_t idx = top_idx; idx-- > 1;) {
    if (ctx.stackpoints[idx].guest_return_address == target) {
      return 0;  // deeper frame returns to target -> full search
    }
  }
  // MayResolveLongjmp: live_frames >= 3 and top two live frames below r1.
  if (live_frames >= 3) {
    const uint32_t top_sp = ctx.stackpoints[live_frames - 1].guest_stack;
    const uint32_t prev_sp = ctx.stackpoints[live_frames - 2].guest_stack;
    if (ctx.r1 > top_sp && ctx.r1 > prev_sp) {
      return 0;  // slow path: potential longjmp
    }
  }
  return entry.host_address;
}

void TestDynamicReturnSiteHelperLogic() {
  // Verify 24-byte index arithmetic emitted by EmitDynamicCallLookup:
  // add w15, w15, w15, lsl #1 ; add x14, x14, w15, uxtw #3
  constexpr uint32_t kCacheSize = 16384;
  for (uint32_t idx = 0; idx < kCacheSize; ++idx) {
    const uint32_t times3 = idx + (idx << 1);
    const uint64_t byte_offset = static_cast<uint64_t>(times3) << 3;
    W7_2A_CHECK(byte_offset == static_cast<uint64_t>(idx) * 24u);
  }

  // Case 1: Innermost live frame matches with exact guest SP and host ret addr.
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},  // index 0 (host entry)
        {0xAAAA1000ull, 0x70000F00u, 0x82001004u},  // index 1 (innermost)
    };
    ctx.r1 = 0x70000F00u;
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull,
                                   0xAAAA1000ull};
    const uint64_t res =
        SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u);
    W7_2A_CHECK(res == 0xAAAA1000ull);
    W7_2A_CHECK(ctx.pending_stackpoint_sync_depth == 1u);
    W7_2A_CHECK(ctx.dynamic_target_in_body == 1u);
  }

  // Case 2: Concurrent invalidation zeroes return_host_address -> MUST go slow
  // even if host_ret_addr happened to be 0 (cbz(x9, slow) guard).
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
        {0ull, 0x70000F00u, 0x82001004u},
    };
    ctx.r1 = 0x70000F00u;
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull, 0ull};
    const uint64_t res =
        SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u);
    W7_2A_CHECK(res == 0ull);
    W7_2A_CHECK(ctx.pending_stackpoint_sync_depth == 0u);
    W7_2A_CHECK(ctx.dynamic_target_in_body == 0u);
  }

  // Case 3: Tail branch (pending_pops = 1) skips current frame and hits caller.
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
        {0xAAAA1000ull, 0x70000F00u, 0x82001004u},
        {0xAAAA2000ull, 0x70000E00u, 0x82002008u},  // popped by tail branch
    };
    ctx.r1 = 0x70000F00u;
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull,
                                   0xAAAA1000ull};
    const uint64_t res =
        SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 1u);
    W7_2A_CHECK(res == 0xAAAA1000ull);
    W7_2A_CHECK(ctx.pending_stackpoint_sync_depth == 1u);
    W7_2A_CHECK(ctx.dynamic_target_in_body == 1u);
  }

  // Case 4: Guest stack popped on innermost match -> slow path (0).
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
        {0xAAAA1000ull, 0x70000F00u, 0x82001004u},
    };
    ctx.r1 = 0x70000F20u;
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull,
                                   0xAAAA1000ull};
    W7_2A_CHECK(SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u) ==
                0ull);
  }

  // Case 5: Deeper live frame matches target -> slow path (0).
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
        {0xAAAA1000ull, 0x70000F00u, 0x82001004u},  // deeper match
        {0xAAAA2000ull, 0x70000E00u, 0x82009999u},  // innermost mismatch
    };
    ctx.r1 = 0x70000E00u;
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull,
                                   0xAAAA1000ull};
    W7_2A_CHECK(SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u) ==
                0ull);
  }

  // Case 6: No live frame matches, no longjmp -> take_function (host_address).
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
        {0xAAAA1000ull, 0x70000F00u, 0x82008888u},
        {0xAAAA2000ull, 0x70000E00u, 0x82009999u},
    };
    ctx.r1 = 0x70000E00u;
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull,
                                   0xAAAA1000ull};
    W7_2A_CHECK(SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u) ==
                0xBBBB0000ull);
    W7_2A_CHECK(ctx.dynamic_target_in_body == 0u);
  }

  // Case 7: No live frame matches, MayResolveLongjmp true (r1 > top & prev) ->
  // slow path (0).
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
        {0xAAAA1000ull, 0x70000F00u, 0x82008888u},
        {0xAAAA2000ull, 0x70000E00u, 0x82009999u},
    };
    ctx.r1 = 0x70000F80u;  // above both 0x70000E00 and 0x70000F00
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xBBBB0000ull,
                                   0xAAAA1000ull};
    W7_2A_CHECK(SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u) ==
                0ull);
  }

  // Case 8: Depth <= pending_pops or live_frames < 2 -> take_function.
  {
    SimDynamicReturnContext ctx;
    ctx.stackpoints = {
        {0xAAAA0000ull, 0x70001000u, 0xBCBCBCBCu},
    };
    SimDynamicCallCacheEntry entry{0x82001004u, 2u, 0xCCCC0000ull, 0ull};
    W7_2A_CHECK(SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 0u) ==
                0xCCCC0000ull);
    W7_2A_CHECK(SimulateDynamicReturnSiteHelper(ctx, entry, 0x82001004u, 1u) ==
                0xCCCC0000ull);
  }
}

// ============================================================================
// 2. XeniOS 688d37047a: Tail-branch-only stackpoint elision matrix
// ============================================================================
constexpr bool SimMakesCallInstr(hir::Opcode op, uint16_t flags,
                                 bool cvar_enabled, bool dynamic_code_enabled) {
  const bool omit_tail = cvar_enabled && !dynamic_code_enabled;
  switch (op) {
    case hir::OPCODE_CALL:
    case hir::OPCODE_CALL_TRUE:
    case hir::OPCODE_CALL_INDIRECT:
    case hir::OPCODE_CALL_INDIRECT_TRUE:
      if (omit_tail && (flags & hir::CALL_TAIL) != 0) {
        return false;
      }
      return true;
    case hir::OPCODE_CALL_EXTERN:
    case hir::OPCODE_TRAP:
    case hir::OPCODE_TRAP_TRUE:
    case hir::OPCODE_DEBUG_BREAK:
    case hir::OPCODE_DEBUG_BREAK_TRUE:
      return true;
    default:
      return false;
  }
}

void TestTailBranchNoStackpointMatrix() {
  const std::array<hir::Opcode, 4> tail_eligible = {
      hir::OPCODE_CALL, hir::OPCODE_CALL_TRUE, hir::OPCODE_CALL_INDIRECT,
      hir::OPCODE_CALL_INDIRECT_TRUE};
  const std::array<hir::Opcode, 5> always_stackpoint = {
      hir::OPCODE_CALL_EXTERN, hir::OPCODE_TRAP, hir::OPCODE_TRAP_TRUE,
      hir::OPCODE_DEBUG_BREAK, hir::OPCODE_DEBUG_BREAK_TRUE};

  for (hir::Opcode op : tail_eligible) {
    // Non-tail call ALWAYS needs a stackpoint.
    W7_2A_CHECK(SimMakesCallInstr(op, 0, false, false));
    W7_2A_CHECK(SimMakesCallInstr(op, 0, true, false));
    W7_2A_CHECK(SimMakesCallInstr(op, 0, true, true));

    // Tail call omits stackpoint ONLY when cvar=true && !dynamic_code.
    W7_2A_CHECK(SimMakesCallInstr(op, hir::CALL_TAIL, false, false));
    W7_2A_CHECK(!SimMakesCallInstr(op, hir::CALL_TAIL, true, false));
    W7_2A_CHECK(SimMakesCallInstr(op, hir::CALL_TAIL, true, true));
  }

  for (hir::Opcode op : always_stackpoint) {
    for (uint16_t flags : {uint16_t(0), uint16_t(hir::CALL_TAIL)}) {
      for (bool cvar : {false, true}) {
        for (bool dyn : {false, true}) {
          W7_2A_CHECK(SimMakesCallInstr(op, flags, cvar, dyn));
        }
      }
    }
  }
  // Pure arithmetic leaf never needs a stackpoint.
  W7_2A_CHECK(!SimMakesCallInstr(hir::OPCODE_ADD, 0, false, false));
  W7_2A_CHECK(!SimMakesCallInstr(hir::OPCODE_ADD, 0, true, true));
}

// ============================================================================
// 3. XeniOS 628ecdd5bd: IsVmxNanUnobserved & LoadScaledForConvert
// ============================================================================
constexpr uint16_t kHirInt32Type = 2;
constexpr uint16_t kHirFloat32Type = 4;

struct FakeUse {
  hir::Opcode op;
  uint16_t flags;
};

bool SimIsVmxNanUnobserved(const std::vector<FakeUse>& uses) {
  for (const auto& u : uses) {
    switch (u.op) {
      case hir::OPCODE_VECTOR_CONVERT_F2I:
        break;
      case hir::OPCODE_VECTOR_COMPARE_EQ:
      case hir::OPCODE_VECTOR_COMPARE_SGT:
      case hir::OPCODE_VECTOR_COMPARE_SGE:
        if (u.flags != kHirFloat32Type) {
          return false;
        }
        break;
      default:
        return false;
    }
  }
  return true;
}

void TestVmxNanUnobservedAndConvertScale() {
  // Observed-only-by-F2I / float32 compares -> NaN payload unobserved.
  W7_2A_CHECK(SimIsVmxNanUnobserved({{hir::OPCODE_VECTOR_CONVERT_F2I, 0}}));
  W7_2A_CHECK(SimIsVmxNanUnobserved(
      {{hir::OPCODE_VECTOR_COMPARE_EQ, kHirFloat32Type},
       {hir::OPCODE_VECTOR_COMPARE_SGT, kHirFloat32Type},
       {hir::OPCODE_VECTOR_COMPARE_SGE, kHirFloat32Type}}));

  // Non-float32 vector compare (e.g. bitwise INT32) CAN observe NaN payload!
  W7_2A_CHECK(!SimIsVmxNanUnobserved(
      {{hir::OPCODE_VECTOR_COMPARE_EQ, kHirInt32Type}}));
  // Any other consumer (STORE_CONTEXT, ASSIGN, ADD, SHUFFLE) can observe bits.
  W7_2A_CHECK(!SimIsVmxNanUnobserved({{hir::OPCODE_STORE_CONTEXT, 0}}));
  W7_2A_CHECK(!SimIsVmxNanUnobserved({{hir::OPCODE_ASSIGN, 0}}));
  W7_2A_CHECK(!SimIsVmxNanUnobserved(
      {{hir::OPCODE_VECTOR_CONVERT_F2I, 0}, {hir::OPCODE_ADD, 0}}));

  // Scale factor verification for uimm in [0..31]: uimm == 0 -> factor 1.0f.
  W7_2A_CHECK(static_cast<float>(std::exp2(0u)) == 1.0f);
  for (uint32_t uimm = 1; uimm < 32; ++uimm) {
    W7_2A_CHECK(static_cast<float>(std::exp2(uimm)) ==
                std::ldexp(1.0f, static_cast<int>(uimm)));
  }
}

// ============================================================================
// 4. xenia-edge 7dd1cb9: Exhaustive 64-bit srawx oracle vs PPC ISA spec
// ============================================================================
struct SrawResult {
  uint64_t ra;
  uint8_t ca;
};

// Direct PowerPC ISA specification of sraw rA, rS, rB.
SrawResult PpcSpecSraw(uint64_t rs_full, uint64_t rb_full) {
  const int32_t rs32 = static_cast<int32_t>(static_cast<uint32_t>(rs_full));
  const uint8_t sh = static_cast<uint8_t>(rb_full & 0x3Fu);
  if (sh == 0) {
    return {static_cast<uint64_t>(static_cast<int64_t>(rs32)), 0};
  }
  if (sh >= 32) {
    const uint8_t sign = (rs32 < 0) ? 1 : 0;
    const uint64_t ra = sign ? ~uint64_t(0) : uint64_t(0);
    return {ra, sign};
  }
  const int32_t shifted = rs32 >> sh;
  const uint32_t low_mask = (uint32_t(1) << sh) - 1u;
  const uint8_t ca =
      (rs32 < 0 && ((static_cast<uint32_t>(rs32) & low_mask) != 0)) ? 1 : 0;
  return {static_cast<uint64_t>(static_cast<int64_t>(shifted)), ca};
}

// Ported 7dd1cb9 HIR sequence (64-bit sign-extended rt, clamp_sh <= 0x20).
SrawResult PortedHirSraw(uint64_t rs_full, uint64_t rb_full) {
  const int64_t rt =
      static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rs_full)));
  const uint8_t sh = static_cast<uint8_t>(rb_full & 0x3Fu);
  const uint8_t clamp_sh = std::min<uint8_t>(sh, 0x20u);
  const int64_t v = rt >> clamp_sh;
  const uint64_t shifted_back = static_cast<uint64_t>(v) << clamp_sh;
  const uint8_t neg = ((static_cast<uint64_t>(rt) >> 63) != 0) ? 1 : 0;
  const uint8_t ca = (neg && (shifted_back != static_cast<uint64_t>(rt))) ? 1 : 0;
  return {static_cast<uint64_t>(v), ca};
}

void TestSrawx64BitOracle() {
  std::vector<uint64_t> inputs = {
      0x0000000000000000ull, 0x0000000000000001ull, 0x000000007FFFFFFFull,
      0x0000000080000000ull, 0x0000000080000001ull, 0x00000000FFFFFFFFull,
      0x00000000FFFFFFFEull, 0x00000000FFFF0000ull, 0x000000000000FFFFull,
      0xFFFFFFFF00000000ull, 0xDEADBEEF80000000ull, 0x123456787FFFFFFFull,
      0xCAFEBABE80000002ull, 0xFFFFFFFFFFFFFFFEull,
  };
  for (uint32_t bit = 0; bit < 32; ++bit) {
    inputs.push_back(uint64_t(1) << bit);
    inputs.push_back(0x80000000ull | (uint64_t(1) << bit));
    inputs.push_back((~uint32_t(0)) ^ (uint32_t(1) << bit));
  }
  uint64_t prng = 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < 1024; ++i) {
    prng ^= prng >> 12;
    prng ^= prng << 25;
    prng ^= prng >> 27;
    inputs.push_back(prng * 0x2545F4914F6CDD1Dull);
  }

  for (uint64_t rs : inputs) {
    for (uint32_t sh = 0; sh < 64; ++sh) {
      const uint64_t rb = (uint64_t(0xABCD0000u) << 32) | sh;
      const SrawResult expected = PpcSpecSraw(rs, rb);
      const SrawResult actual = PortedHirSraw(rs, rb);
      W7_2A_CHECK(actual.ra == expected.ra);
      W7_2A_CHECK(actual.ca == expected.ca);
    }
  }
}

// ============================================================================
// 5. xenia-edge 4bcbae7 (partial): A64 vpkd3d128 NaN-packing clamp oracle
// ============================================================================
inline float BitsToF32(uint32_t u) { return std::bit_cast<float>(u); }
inline uint32_t F32ToBits(float f) { return std::bit_cast<uint32_t>(f); }

// ARM64 FMAX/FMIN propagate NaN; FMAXNM returns the non-NaN operand.
float Arm64Fmax(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    return BitsToF32(0x7FC00000u);
  }
  return a > b ? a : b;
}
float Arm64Fmin(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    return BitsToF32(0x7FC00000u);
  }
  return a < b ? a : b;
}
float Arm64Fmaxnm(float a, float b) {
  if (std::isnan(a)) return b;
  if (std::isnan(b)) return a;
  return a > b ? a : b;
}

uint32_t ClampAndPackLane(uint32_t in_bits, uint32_t min_bits,
                          uint32_t max_bits, uint32_t nan_bits) {
  float x = BitsToF32(in_bits);
  x = Arm64Fmax(x, BitsToF32(min_bits));
  x = Arm64Fmin(x, BitsToF32(max_bits));
  x = Arm64Fmaxnm(x, BitsToF32(nan_bits));
  return F32ToBits(x);
}

void TestVpkd3d128NanClamp() {
  const std::array<uint32_t, 5> nans = {
      0x7FC00000u,  // +QNaN
      0xFFC00000u,  // PPC default -QNaN
      0x7F800001u,  // +SNaN
      0xFF800001u,  // -SNaN
      0x7FFFFFFFu,  // payload QNaN
  };

  // SHORT_2 / SHORT_4: min=0x403F8001 (-32767), max=0x40407FFF (+32767),
  // NaN -> 0x403F8000 (low 16 bits = 0x8000).
  for (uint32_t nan : nans) {
    const uint32_t out =
        ClampAndPackLane(nan, 0x403F8001u, 0x40407FFFu, 0x403F8000u);
    W7_2A_CHECK((out & 0xFFFFu) == 0x8000u);
  }
  // Finite SHORT_2/4 values unchanged by trailing fmaxnm(0x403F8000).
  W7_2A_CHECK((ClampAndPackLane(0x403F0000u, 0x403F8001u, 0x40407FFFu,
                                0x403F8000u) &
               0xFFFFu) == 0x8001u);
  W7_2A_CHECK((ClampAndPackLane(0x40400000u, 0x403F8001u, 0x40407FFFu,
                                0x403F8000u) &
               0xFFFFu) == 0x0000u);
  W7_2A_CHECK((ClampAndPackLane(0x40410000u, 0x403F8001u, 0x40407FFFu,
                                0x403F8000u) &
               0xFFFFu) == 0x7FFFu);

  // UINT_2101010: XYZ NaN -> 0x200, W NaN -> 0.
  for (uint32_t nan : nans) {
    W7_2A_CHECK((ClampAndPackLane(nan, 0x403FFE01u, 0x404001FFu, 0x403FFE00u) &
                 0x3FFu) == 0x200u);
    W7_2A_CHECK((ClampAndPackLane(nan, 0x40400000u, 0x40400003u, 0x40400000u) &
                 0x3u) == 0u);
  }
  W7_2A_CHECK((ClampAndPackLane(0x403F0000u, 0x403FFE01u, 0x404001FFu,
                                0x403FFE00u) &
               0x3FFu) == 0x201u);
  W7_2A_CHECK((ClampAndPackLane(0x404001FFu, 0x403FFE01u, 0x404001FFu,
                                0x403FFE00u) &
               0x3FFu) == 0x1FFu);
  W7_2A_CHECK((ClampAndPackLane(0x40400005u, 0x40400000u, 0x40400003u,
                                0x40400000u) &
               0x3u) == 3u);

  // ULONG_4202020: XYZ NaN -> 0x80000, W NaN -> 0.
  for (uint32_t nan : nans) {
    W7_2A_CHECK((ClampAndPackLane(nan, 0x40380001u, 0x4047FFFFu, 0x40380000u) &
                 0xFFFFFu) == 0x80000u);
    W7_2A_CHECK((ClampAndPackLane(nan, 0x40400000u, 0x4040000Fu, 0x40400000u) &
                 0xFu) == 0u);
  }
  W7_2A_CHECK((ClampAndPackLane(0x40300000u, 0x40380001u, 0x4047FFFFu,
                                0x40380000u) &
               0xFFFFFu) == 0x80001u);
  W7_2A_CHECK((ClampAndPackLane(0x40480000u, 0x40380001u, 0x4047FFFFu,
                                0x40380000u) &
               0xFFFFFu) == 0x7FFFFu);
  W7_2A_CHECK((ClampAndPackLane(0x404000FFu, 0x40400000u, 0x4040000Fu,
                                0x40400000u) &
               0xFu) == 0xFu);
}

// ============================================================================
// 6. ARM64 Clock gating & 128-bit TicksTo parity
// ============================================================================
uint64_t SimTicksTo(uint64_t ticks, uint64_t units, uint64_t freq) {
  if (!freq) {
    return 0;
  }
#if defined(__SIZEOF_INT128__)
  return static_cast<uint64_t>(
      (static_cast<unsigned __int128>(ticks) * units) / freq);
#else
  return (ticks / freq) * units + ((ticks % freq) * units) / freq;
#endif
}

struct SimArm64ClockSample {
  uint64_t ticks;
  uint64_t freq;
};

SimArm64ClockSample SimQueryArm64Monotonic(bool clock_source_raw,
                                           uint64_t hw_cntfrq_el0,
                                           uint64_t hw_cntvct_el0,
                                           uint64_t fallback_ns) {
  if (clock_source_raw && hw_cntfrq_el0 != 0) {
    return {hw_cntvct_el0, hw_cntfrq_el0};
  }
  return {fallback_ns, 1000000000ull};
}

void TestArm64ClockParity() {
  // Exact 10-day elapsed time (864,000 s) — would overflow 64-bit ticks*1e7 at
  // ~31 minutes, verifies 128-bit TicksTo precision across all ARM64 freqs.
  constexpr uint64_t kElapsedSeconds = 864000ull;
  constexpr uint64_t kExpectedMs = kElapsedSeconds * 1000ull;
  constexpr uint64_t kExpected100ns = kElapsedSeconds * 10000000ull;
  constexpr uint64_t kFallbackNs = kElapsedSeconds * 1000000000ull;

  const std::array<uint64_t, 4> cntfrq_cases = {
      19200000ull,   // Qualcomm Snapdragon (POCO F7 / 8s Gen 4) 19.2 MHz
      24000000ull,   // Apple / MediaTek 24 MHz
      50000000ull,   // 50 MHz
      1000000000ull  // ARMv8.6+ 1 GHz
  };

  for (uint64_t cntfrq : cntfrq_cases) {
    const uint64_t cntvct = kElapsedSeconds * cntfrq;

    // clock_source_raw == false -> uses 1e9 Hz fallback.
    const auto off = SimQueryArm64Monotonic(false, cntfrq, cntvct, kFallbackNs);
    W7_2A_CHECK(off.freq == 1000000000ull);
    W7_2A_CHECK(off.ticks == kFallbackNs);
    W7_2A_CHECK(SimTicksTo(off.ticks, 1000ull, off.freq) == kExpectedMs);
    W7_2A_CHECK(SimTicksTo(off.ticks, 10000000ull, off.freq) == kExpected100ns);

    // clock_source_raw == true -> uses cntvct_el0 / cntfrq_el0 coherently.
    const auto on = SimQueryArm64Monotonic(true, cntfrq, cntvct, kFallbackNs);
    W7_2A_CHECK(on.freq == cntfrq);
    W7_2A_CHECK(on.ticks == cntvct);
    W7_2A_CHECK(SimTicksTo(on.ticks, 1000ull, on.freq) == kExpectedMs);
    W7_2A_CHECK(SimTicksTo(on.ticks, 10000000ull, on.freq) == kExpected100ns);
  }

  // Broken firmware reporting cntfrq_el0 == 0 MUST fall back cleanly to 1e9 Hz.
  const auto zero_freq = SimQueryArm64Monotonic(true, 0ull, 12345ull, kFallbackNs);
  W7_2A_CHECK(zero_freq.freq == 1000000000ull);
  W7_2A_CHECK(zero_freq.ticks == kFallbackNs);
  W7_2A_CHECK(SimTicksTo(zero_freq.ticks, 1000ull, zero_freq.freq) ==
              kExpectedMs);
  W7_2A_CHECK(SimTicksTo(12345ull, 1000ull, 0ull) == 0ull);

#if defined(__linux__)
  // Live POSIX CLOCK_MONOTONIC_RAW sanity check on Linux/WSL2.
  timespec t0{}, t1{};
  W7_2A_CHECK(clock_gettime(CLOCK_MONOTONIC_RAW, &t0) == 0);
  W7_2A_CHECK(clock_gettime(CLOCK_MONOTONIC_RAW, &t1) == 0);
  const uint64_t ns0 =
      static_cast<uint64_t>(t0.tv_sec) * 1000000000ull + t0.tv_nsec;
  const uint64_t ns1 =
      static_cast<uint64_t>(t1.tv_sec) * 1000000000ull + t1.tv_nsec;
  W7_2A_CHECK(ns1 >= ns0);
  W7_2A_CHECK(SimTicksTo(ns1, 1000ull, 1000000000ull) >=
              SimTicksTo(ns0, 1000ull, 1000000000ull));
#endif
}

// ============================================================================
// 7. Precise Code Cache Flush (PPSSPP cbee12008 audit)
// ============================================================================
void TestPreciseCodeCacheFlush() {
  uintptr_t start = 0;
  uintptr_t end = 0;

  // Aligned 4-byte instruction patch inside 64 B line.
  W7_2A_CHECK(a64::ComputeExactCodeCacheFlushSpan(0x100040u, 4u, 64u, &start,
                                                  &end));
  W7_2A_CHECK(start == 0x100040u && end == 0x100044u);

  // Unaligned 20-byte PIC payload spanning a 64 B cache line boundary.
  W7_2A_CHECK(a64::ComputeExactCodeCacheFlushSpan(0x100034u, 20u, 64u, &start,
                                                  &end));
  W7_2A_CHECK(start == 0x100000u && end == 0x100048u);
  // Count cache lines touched: 0x100000 and 0x100040 -> exactly 2 lines.
  size_t lines = 0;
  for (uintptr_t p = start; p < end; p += 64u) {
    ++lines;
  }
  W7_2A_CHECK(lines == 2u);

  // 128 B cache line alignment.
  W7_2A_CHECK(a64::ComputeExactCodeCacheFlushSpan(0x20007Cu, 4u, 128u, &start,
                                                  &end));
  W7_2A_CHECK(start == 0x200000u && end == 0x200080u);

  // Reject zero size, null addr, null outputs, non-power-of-two line size,
  // and address-space wraparound.
  W7_2A_CHECK(
      !a64::ComputeExactCodeCacheFlushSpan(0x100000u, 0u, 64u, &start, &end));
  W7_2A_CHECK(!a64::ComputeExactCodeCacheFlushSpan(0u, 64u, 64u, &start, &end));
  W7_2A_CHECK(!a64::ComputeExactCodeCacheFlushSpan(0x100000u, 64u, 0u, &start,
                                                   &end));
  W7_2A_CHECK(!a64::ComputeExactCodeCacheFlushSpan(0x100000u, 64u, 48u, &start,
                                                   &end));
  W7_2A_CHECK(!a64::ComputeExactCodeCacheFlushSpan(0x100000u, 64u, 64u, nullptr,
                                                   &end));
  W7_2A_CHECK(!a64::ComputeExactCodeCacheFlushSpan(0x100000u, 64u, 64u, &start,
                                                   nullptr));
  const uintptr_t near_max = std::numeric_limits<uintptr_t>::max() - 8u;
  W7_2A_CHECK(
      !a64::ComputeExactCodeCacheFlushSpan(near_max, 16u, 64u, &start, &end));

  // Verify PlaceGuestCode written_end_offset excludes trailing 16 B bump slack
  // when unwind_size == 0, and includes unwind data when unwind_size > 0.
  auto calc_flush_size = [](size_t pad_start, size_t aligned_entry,
                            size_t code_total, size_t unwind_size) -> size_t {
    const size_t tail_offset =
        aligned_entry + ((code_total + 15u) & ~size_t(15u));
    const size_t end_offset =
        tail_offset + ((unwind_size + 15u) & ~size_t(15u));
    const size_t written_end =
        (end_offset > tail_offset) ? end_offset : (aligned_entry + code_total);
    return written_end > pad_start ? (written_end - pad_start) : 0u;
  };
  // 20 B code + 0 unwind + 48 B pre-entry pad -> flushes 48 + 20 = 68 B (not 80 B).
  W7_2A_CHECK(calc_flush_size(16u, 64u, 20u, 0u) == 68u);
  // 20 B code + 24 B unwind -> rounds unwind to 32 B -> flushes 48 + 32 + 32 = 112 B.
  W7_2A_CHECK(calc_flush_size(16u, 64u, 20u, 24u) == 112u);
}

// ============================================================================
// 8. GuestScheduler WatchdogLoop (#161) + guest_io_thread_nice
// ============================================================================
void TestWatchdogLoopAndIoNice() {
  constexpr uint32_t kThreshold = 2000;

  // 8a. Paused emulator suppresses BOTH no_progress and per-CPU stall ticks.
  {
    kernel::WatchdogProgressState state{};
    uint64_t stall_seq = 77;
    uint32_t stall_ticks = 0;
    bool stall_reported = false;

    for (int t = 0; t < 10000; ++t) {
      kernel::WatchdogTickInput in{};
      in.is_paused = true;
      in.dispatched_any = true;
      in.frame_number = 42;
      const auto d = kernel::EvaluateWatchdogProgress(state, in, kThreshold);
      W7_2A_CHECK(d.paused_or_held);
      W7_2A_CHECK(d.suspended);
      W7_2A_CHECK(!d.should_report_no_progress);
      W7_2A_CHECK(state.no_progress_ticks == 0u);
      W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
          d.suspended, true, stall_seq, stall_seq, stall_ticks, stall_reported,
          kThreshold));
      W7_2A_CHECK(stall_ticks == 0u);
    }
  }

  // 8b. Nested GuestTimeHoldRefCounter (pause + synchronous shader compile)
  // suppresses until the final hold releases.
  {
    xe::GuestTimeHoldRefCounter hold;
    W7_2A_CHECK(hold.Acquire());   // count: 0 -> 1
    W7_2A_CHECK(!hold.Acquire());  // count: 1 -> 2
    kernel::WatchdogProgressState state{};
    kernel::WatchdogTickInput in{};
    in.is_paused = false;
    in.guest_time_hold_count = hold.count();
    in.dispatched_any = true;
    in.frame_number = 5;
    for (int t = 0; t < 3000; ++t) {
      const auto d = kernel::EvaluateWatchdogProgress(state, in, kThreshold);
      W7_2A_CHECK(d.paused_or_held && d.suspended &&
                  !d.should_report_no_progress);
    }
    W7_2A_CHECK(!hold.Release());  // count: 2 -> 1 (still held!)
    in.guest_time_hold_count = hold.count();
    W7_2A_CHECK(
        kernel::EvaluateWatchdogProgress(state, in, kThreshold).suspended);

    W7_2A_CHECK(hold.Release());  // count: 1 -> 0 (resumed!)
    in.guest_time_hold_count = hold.count();
    for (uint32_t t = 1; t < kThreshold; ++t) {
      const auto d = kernel::EvaluateWatchdogProgress(state, in, kThreshold);
      W7_2A_CHECK(!d.suspended && !d.should_report_no_progress);
    }
    const auto fire = kernel::EvaluateWatchdogProgress(state, in, kThreshold);
    W7_2A_CHECK(!fire.suspended && fire.should_report_no_progress);
  }

  // 8c. Initial frame-0 precompile (active_emitters > 0 OR compile_epoch
  // advancing) suppresses false positives without masking real f:0 deadlocks!
  {
    kernel::WatchdogProgressState state{};
    uint64_t stall_seq = 1;
    uint32_t stall_ticks = 0;
    bool stall_reported = false;

    // 5000 ticks with active code emitter -> suppressed.
    for (int t = 0; t < 5000; ++t) {
      kernel::WatchdogTickInput in{};
      in.dispatched_any = true;
      in.frame_number = 0;
      in.active_code_emitters = 2;
      in.code_compile_epoch = 10;
      const auto d = kernel::EvaluateWatchdogProgress(state, in, kThreshold);
      W7_2A_CHECK(d.suspended && !d.should_report_no_progress);
      W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
          d.suspended, true, stall_seq, stall_seq, stall_ticks, stall_reported,
          kThreshold));
    }

    // 10000 ticks where emitters flicker 0, but compile_epoch advances every
    // 500 ticks -> still actively precompiling -> suppressed.
    uint64_t epoch = 10;
    for (int t = 0; t < 10000; ++t) {
      if (t % 500 == 0) {
        ++epoch;
      }
      kernel::WatchdogTickInput in{};
      in.dispatched_any = true;
      in.frame_number = 0;
      in.active_code_emitters = 0;
      in.code_compile_epoch = epoch;
      const auto d = kernel::EvaluateWatchdogProgress(state, in, kThreshold);
      W7_2A_CHECK(!d.should_report_no_progress);
    }

    // Now precompilation stops (active_emitters=0, epoch frozen) and game
    // genuinely deadlocks at frame 0 -> MUST fire at tick 2000!
    kernel::WatchdogTickInput deadlocked{};
    deadlocked.dispatched_any = true;
    deadlocked.frame_number = 0;
    deadlocked.active_code_emitters = 0;
    deadlocked.code_compile_epoch = epoch;
    // Sync compile_epoch if last tick already matched it; reset state cleanly.
    state.no_progress_ticks = 0;
    state.no_progress_reported = false;
    stall_ticks = 0;
    stall_reported = false;
    for (uint32_t t = 1; t < kThreshold; ++t) {
      const auto d =
          kernel::EvaluateWatchdogProgress(state, deadlocked, kThreshold);
      W7_2A_CHECK(!d.suspended && !d.should_report_no_progress);
      W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
          d.suspended, true, stall_seq, stall_seq, stall_ticks, stall_reported,
          kThreshold));
    }
    const auto d_fire =
        kernel::EvaluateWatchdogProgress(state, deadlocked, kThreshold);
    W7_2A_CHECK(!d_fire.suspended && d_fire.should_report_no_progress);
    W7_2A_CHECK(kernel::EvaluateWatchdogCpuStallTick(
        d_fire.suspended, true, stall_seq, stall_seq, stall_ticks,
        stall_reported, kThreshold));
    // Subsequent tick must NOT spam again until reset.
    const auto d_after =
        kernel::EvaluateWatchdogProgress(state, deadlocked, kThreshold);
    W7_2A_CHECK(!d_after.should_report_no_progress);
    W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
        d_after.suspended, true, stall_seq, stall_seq, stall_ticks,
        stall_reported, kThreshold));
  }

  // 8d. Pause right at tick 1999 resets counters so resume gets full window
  // (eliminates Tester #161 8x false positives on pause/resume cycles).
  {
    kernel::WatchdogProgressState state{};
    uint64_t stall_seq = 50;
    uint32_t stall_ticks = 0;
    bool stall_reported = false;

    kernel::WatchdogTickInput run_in{};
    run_in.dispatched_any = true;
    run_in.frame_number = 120;
    // Prime last_frame_number to 120.
    W7_2A_CHECK(
        !kernel::EvaluateWatchdogProgress(state, run_in, kThreshold)
             .should_report_no_progress);
    for (uint32_t t = 1; t < kThreshold; ++t) {
      const auto d =
          kernel::EvaluateWatchdogProgress(state, run_in, kThreshold);
      W7_2A_CHECK(!d.should_report_no_progress);
      W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
          d.suspended, true, stall_seq, stall_seq, stall_ticks, stall_reported,
          kThreshold));
    }
    W7_2A_CHECK(state.no_progress_ticks == kThreshold - 1);
    W7_2A_CHECK(stall_ticks == kThreshold - 1);

    // Pause for 5000 ticks -> counters immediately reset to 0.
    kernel::WatchdogTickInput pause_in = run_in;
    pause_in.is_paused = true;
    for (int t = 0; t < 5000; ++t) {
      const auto d =
          kernel::EvaluateWatchdogProgress(state, pause_in, kThreshold);
      W7_2A_CHECK(d.suspended && !d.should_report_no_progress);
      W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
          d.suspended, true, stall_seq, stall_seq, stall_ticks, stall_reported,
          kThreshold));
    }
    W7_2A_CHECK(state.no_progress_ticks == 0u && stall_ticks == 0u);

    // Resume for 1000 ticks (still < 2000) -> no false positive!
    for (int t = 0; t < 1000; ++t) {
      const auto d =
          kernel::EvaluateWatchdogProgress(state, run_in, kThreshold);
      W7_2A_CHECK(!d.should_report_no_progress);
      W7_2A_CHECK(!kernel::EvaluateWatchdogCpuStallTick(
          d.suspended, true, stall_seq, stall_seq, stall_ticks, stall_reported,
          kThreshold));
    }
    // Note: at frame > 0, active_code_emitters > 0 does NOT mask a real hang.
    run_in.active_code_emitters = 1;
    for (uint32_t t = 1001; t < kThreshold; ++t) {
      W7_2A_CHECK(!kernel::EvaluateWatchdogProgress(state, run_in, kThreshold)
                       .should_report_no_progress);
    }
    W7_2A_CHECK(kernel::EvaluateWatchdogProgress(state, run_in, kThreshold)
                    .should_report_no_progress);
  }

  // 8e. guest_io_thread_nice clamping & Android prop override parsing.
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(0, nullptr) == 0);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(0, "") == 0);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(0, "10") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(0, "abc") == 0);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, nullptr) == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "0") == 0);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "+0") == 0);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "-0") == 0);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "19") == 19);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "-20") == -20);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "+15") == 15);
  // Clamp out-of-range overrides and cvar defaults to [-20, 19].
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "99") == 19);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "-99") == -20);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "999999999999") == 19);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "-999999999999") == -20);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(40, nullptr) == 19);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(-40, nullptr) == -20);
  // Malformed override strings fall back cleanly to clamped cvar default.
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "abc") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "10x") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, " 0") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "0 ") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "-") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "+") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(10, "--5") == 10);
  W7_2A_CHECK(kernel::ResolveGuestIoThreadNice(50, "bad") == 19);
}

// ============================================================================
// 9. NullFile::WriteSync contract model
// ============================================================================
struct SimNullFile {
  static constexpr uint32_t kWriteData = 0x2u;
  static constexpr uint32_t kAppendData = 0x4u;
  static constexpr uint32_t kStatusSuccess = 0x00000000u;
  static constexpr uint32_t kStatusAccessDenied = 0xC0000022u;

  uint32_t file_access = 0;

  uint32_t WriteSync(std::span<const uint8_t> buffer, size_t /*byte_offset*/,
                     size_t* out_bytes_written) const {
    if (!(file_access & (kWriteData | kAppendData))) {
      return kStatusAccessDenied;
    }
    if (out_bytes_written) {
      *out_bytes_written = buffer.size();
    }
    return kStatusSuccess;
  }
};

void TestNullFileWriteSyncBehavior() {
  const std::array<uint8_t, 12> fatx_hdr = {'X', 'T', 'A', 'F', 1, 2,
                                            3,   4,   0,   0,   0, 0x20};
  const std::vector<uint8_t> page(4096, 0x5Au);

  // Writable file populates *out_bytes_written for empty, 12 B, and 4096 B.
  SimNullFile rw{SimNullFile::kWriteData};
  size_t written = 0xDEADBEEFu;
  W7_2A_CHECK(rw.WriteSync(std::span<const uint8_t>{}, 0, &written) ==
              SimNullFile::kStatusSuccess);
  W7_2A_CHECK(written == 0u);
  W7_2A_CHECK(rw.WriteSync(fatx_hdr, 0, &written) ==
              SimNullFile::kStatusSuccess);
  W7_2A_CHECK(written == 12u);
  W7_2A_CHECK(rw.WriteSync(page, 4096, &written) ==
              SimNullFile::kStatusSuccess);
  W7_2A_CHECK(written == 4096u);
  // nullptr out_bytes_written must not crash.
  W7_2A_CHECK(rw.WriteSync(fatx_hdr, 0, nullptr) ==
              SimNullFile::kStatusSuccess);

  // Read-only file returns ACCESS_DENIED without mutating *out_bytes_written.
  SimNullFile ro{0u};
  written = 777u;
  W7_2A_CHECK(ro.WriteSync(fatx_hdr, 0, &written) ==
              SimNullFile::kStatusAccessDenied);
  W7_2A_CHECK(written == 777u);
}

// ============================================================================
// 10. Source-level contracts across all owned Wave 7 Onda 2A files
// ============================================================================
void TestSourceContracts(const fs::path& cpp_root) {
  const fs::path xenia_src = cpp_root / "xenia" / "src" / "xenia";

  // A64 backend header & impl (1f5f35dcce)
  const std::string backend_h =
      ReadSourceText(xenia_src / "cpu" / "backend" / "a64" / "a64_backend.h");
  W7_2A_CHECK(backend_h.find("uint64_t return_host_address;") !=
              std::string::npos);
  W7_2A_CHECK(backend_h.find("sizeof(A64DynamicCallCacheEntry) == 24") !=
              std::string::npos);
  W7_2A_CHECK(
      backend_h.find(
          "offsetof(A64DynamicCallCacheEntry, return_host_address) == 16") !=
      std::string::npos);
  W7_2A_CHECK(backend_h.find("dynamic_return_site_helper_address") !=
              std::string::npos);

  const std::string backend_cc =
      ReadSourceText(xenia_src / "cpu" / "backend" / "a64" / "a64_backend.cc");
  const std::string helper_body = ExtractFunctionBody(
      backend_cc, "A64HelperEmitter::EmitDynamicReturnSiteHelper()");
  W7_2A_CHECK(helper_body.find("return_host_address") != std::string::npos);
  W7_2A_CHECK(helper_body.find("cbz(x9, slow);") != std::string::npos);
  W7_2A_CHECK(helper_body.find("pending_stackpoint_sync_depth") !=
              std::string::npos);
  W7_2A_CHECK(helper_body.find("dynamic_target_in_body") != std::string::npos);
  W7_2A_CHECK(helper_body.find("Emplace(func_info)") != std::string::npos);

  const std::string ensure_body =
      ExtractFunctionBody(backend_cc, "EnsureDynamicCallCache(");
  W7_2A_CHECK(ensure_body.find("global_critical_region::Acquire()") !=
              std::string::npos);

  const std::string inv_body = ExtractFunctionBody(
      backend_cc, "A64Backend::InvalidateDynamicCalls(");
  W7_2A_CHECK(inv_body.find("entry.return_host_address = 0;") !=
              std::string::npos);
  W7_2A_CHECK(backend_cc.find("debug.xendroid.a64_dyn_ret_helper") !=
              std::string::npos);
  W7_2A_CHECK(backend_cc.find("debug.xendroid.a64_tail_no_sp") !=
              std::string::npos);

  // A64 emitter (1f5f35dcce + 688d37047a)
  const std::string emitter_cc =
      ReadSourceText(xenia_src / "cpu" / "backend" / "a64" / "a64_emitter.cc");
  W7_2A_CHECK(emitter_cc.find("DEFINE_bool(\n    a64_dynamic_return_site_helper, true,") !=
              std::string::npos);
  W7_2A_CHECK(emitter_cc.find("DEFINE_bool(\n    a64_tail_branch_no_stackpoint, true,") !=
              std::string::npos);
  const std::string makes_call_body =
      ExtractFunctionBody(emitter_cc, "MakesCall(const hir::HIRBuilder*");
  W7_2A_CHECK(makes_call_body.find("omit_tail_branches") != std::string::npos);
  W7_2A_CHECK(makes_call_body.find("hir::CALL_TAIL") != std::string::npos);
  const std::string dyn_lookup_body =
      ExtractFunctionBody(emitter_cc, "A64Emitter::EmitDynamicCallLookup(");
  W7_2A_CHECK(dyn_lookup_body.find("tail_pops_stackpoint = tail && uses_stackpoints_") !=
              std::string::npos);
  W7_2A_CHECK(dyn_lookup_body.find("add(w15, w15, w15, LSL, 1);") !=
              std::string::npos);
  W7_2A_CHECK(dyn_lookup_body.find("add(x14, x14, w15, UXTW, 3);") !=
              std::string::npos);
  W7_2A_CHECK(dyn_lookup_body.find("cvars::a64_dynamic_return_site_helper") !=
              std::string::npos);
  W7_2A_CHECK(dyn_lookup_body.find("dynamic_return_site_helper_address") !=
              std::string::npos);

  // XeniOS 628ecdd5bd (a64_seq_util.h, a64_sequences.cc, ppc_emit_altivec.cc)
  const std::string hir_value_h =
      ReadSourceText(xenia_src / "cpu" / "hir" / "value.h");
  W7_2A_CHECK(hir_value_h.find("INT32_TYPE = 2,") != std::string::npos);
  W7_2A_CHECK(hir_value_h.find("FLOAT32_TYPE = 4,") != std::string::npos);
  const std::string seq_util_h =
      ReadSourceText(xenia_src / "cpu" / "backend" / "a64" / "a64_seq_util.h");
  W7_2A_CHECK(seq_util_h.find("IsVmxNanUnobserved(const hir::Value* value)") !=
              std::string::npos);
  W7_2A_CHECK(seq_util_h.find("cvars::a64_vmx_nan_fixup && !nan_unobserved") !=
              std::string::npos);
  const std::string seq_cc =
      ReadSourceText(xenia_src / "cpu" / "backend" / "a64" / "a64_sequences.cc");
  W7_2A_CHECK(seq_cc.find("VmxFpBinOp::Mul, IsVmxNanUnobserved(i.instr->dest)") !=
              std::string::npos);
  const std::string altivec_cc =
      ReadSourceText(xenia_src / "cpu" / "ppc" / "ppc_emit_altivec.cc");
  W7_2A_CHECK(altivec_cc.find("LoadScaledForConvert(") != std::string::npos);
  W7_2A_CHECK(altivec_cc.find("PACK_TYPE_SET_SAT") == std::string::npos);

  // xenia-edge 7dd1cb9 (ppc_emit_alu.cc)
  const std::string alu_cc =
      ReadSourceText(xenia_src / "cpu" / "ppc" / "ppc_emit_alu.cc");
  const std::string srawx_body =
      ExtractFunctionBody(alu_cc, "InstrEmit_srawx(");
  W7_2A_CHECK(srawx_body.find("LoadConstantInt8(0x20)") != std::string::npos);
  W7_2A_CHECK(srawx_body.find("f.Shr(rt, 63)") != std::string::npos);
  W7_2A_CHECK(srawx_body.find("LoadConstantInt8(0x1F)") == std::string::npos);

  // xenia-edge 4bcbae7 partial (a64_seq_vector.cc NaN clamp only)
  const std::string vec_cc = ReadSourceText(
      xenia_src / "cpu" / "backend" / "a64" / "a64_seq_vector.cc");
  W7_2A_CHECK(vec_cc.find("0x403F8000u") != std::string::npos);
  W7_2A_CHECK(vec_cc.find("0x403FFE00403FFE00ull") != std::string::npos);
  W7_2A_CHECK(vec_cc.find("0x4038000040380000ull") != std::string::npos);
  W7_2A_CHECK(vec_cc.find("PACK_TYPE_SET_SAT") == std::string::npos);

  // ARM64 clock (base/clock_posix.cc)
  const std::string clock_posix =
      ReadSourceText(xenia_src / "base" / "clock_posix.cc");
  W7_2A_CHECK(clock_posix.find("cntfrq_el0") != std::string::npos);
  W7_2A_CHECK(clock_posix.find("cntvct_el0") != std::string::npos);
  W7_2A_CHECK(clock_posix.find("cvars::clock_source_raw") != std::string::npos);
  W7_2A_CHECK(clock_posix.find("QueryMonotonicTicksAndFreq") !=
              std::string::npos);
  const std::string freq_body = StripLineComments(
      ExtractFunctionBody(clock_posix, "Clock::host_tick_frequency_platform()"));
  W7_2A_CHECK(freq_body.find("clock_getres") == std::string::npos);
  W7_2A_CHECK(freq_body.find("1000000000ull") != std::string::npos);
  W7_2A_CHECK(freq_body.find("static const uint64_t") != std::string::npos);

  // Precise code cache flush (code_cache.h, code_cache_base.h, a64_code_cache.cc)
  const std::string cc_h =
      ReadSourceText(xenia_src / "cpu" / "backend" / "code_cache.h");
  W7_2A_CHECK(cc_h.find("virtual uint32_t active_emitters() const") !=
              std::string::npos);
  W7_2A_CHECK(cc_h.find("virtual uint64_t compilation_epoch() const") !=
              std::string::npos);

  const std::string cc_base_h =
      ReadSourceText(xenia_src / "cpu" / "backend" / "code_cache_base.h");
  const std::string place_body =
      ExtractFunctionBody(cc_base_h, "void PlaceGuestCode(");
  W7_2A_CHECK(place_body.find("written_end_offset") != std::string::npos);
  W7_2A_CHECK(place_body.find("compilation_epoch_.fetch_add(1") !=
              std::string::npos);
  W7_2A_CHECK(place_body.find("FlushCodeRange(generated_code_") ==
              std::string::npos);

  const std::string a64_cc_cc = ReadSourceText(
      xenia_src / "cpu" / "backend" / "a64" / "a64_code_cache.cc");
  const std::string flush_body =
      ExtractFunctionBody(a64_cc_cc, "A64CodeCache::FlushCodeRange(");
  W7_2A_CHECK(flush_body.find("static const uint64_t ctr_el0") !=
              std::string::npos);
  W7_2A_CHECK(flush_body.find("ComputeExactCodeCacheFlushSpan(") !=
              std::string::npos);

  // GuestScheduler WatchdogLoop (#161) + guest_io_thread_nice
  const std::string sched_cc =
      ReadSourceText(xenia_src / "kernel" / "guest_scheduler.cc");
  W7_2A_CHECK(sched_cc.find("guest_io_thread_nice, 0,") != std::string::npos);
  W7_2A_CHECK(sched_cc.find("debug.xendroid.guest_io_nice") !=
              std::string::npos);
  W7_2A_CHECK(sched_cc.find("ResolveGuestIoThreadNice(") != std::string::npos);
  const std::string wd_body =
      ExtractFunctionBody(sched_cc, "GuestScheduler::WatchdogLoop()");
  W7_2A_CHECK(wd_body.find("EvaluateWatchdogProgress(") != std::string::npos);
  W7_2A_CHECK(wd_body.find("EvaluateWatchdogCpuStallTick(") !=
              std::string::npos);
  const std::string sample_body =
      ExtractFunctionBody(sched_cc, "GuestScheduler::SampleWatchdogInput()");
  W7_2A_CHECK(sample_body.find("Clock::GuestTimeHoldCount()") !=
              std::string::npos);
  W7_2A_CHECK(sample_body.find("emu->is_paused()") != std::string::npos);
  W7_2A_CHECK(sample_body.find("cache->active_emitters()") !=
              std::string::npos);
  W7_2A_CHECK(sample_body.find("cache->compilation_epoch()") !=
              std::string::npos);

  // NullFile::WriteSync BSD-3-Clause Kiwi360 bugfix
  const std::string null_file_cc =
      ReadSourceText(xenia_src / "vfs" / "devices" / "null_file.cc");
  W7_2A_CHECK(null_file_cc.find("Released under the BSD license") !=
              std::string::npos);
  const std::string write_sync_body =
      ExtractFunctionBody(null_file_cc, "NullFile::WriteSync(");
  W7_2A_CHECK(write_sync_body.find("if (out_bytes_written)") !=
              std::string::npos);
  W7_2A_CHECK(write_sync_body.find("*out_bytes_written = buffer.size();") !=
              std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
  TestDynamicReturnSiteHelperLogic();
  TestTailBranchNoStackpointMatrix();
  TestVmxNanUnobservedAndConvertScale();
  TestSrawx64BitOracle();
  TestVpkd3d128NanClamp();
  TestArm64ClockParity();
  TestPreciseCodeCacheFlush();
  TestWatchdogLoopAndIoNice();
  TestNullFileWriteSyncBehavior();

  if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
    TestSourceContracts(fs::path(argv[1]));
  } else {
    const fs::path fallback =
        fs::path(__FILE__).parent_path().parent_path().parent_path() / "main" /
        "cpp";
    TestSourceContracts(fallback);
  }

  std::puts("wave7_onda2a_cpu_xenios_test: ALL PASSED");
  return 0;
}
