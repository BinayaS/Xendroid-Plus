/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_BACKEND_A64_A64_STACK_LAYOUT_H_
#define XENIA_CPU_BACKEND_A64_A64_STACK_LAYOUT_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(XENIA_CPU_BACKEND_A64_STACK_LAYOUT_PURE_LOGIC_ONLY)
#include "xenia/base/vec128.h"
#endif

namespace xe {
namespace cpu {
namespace backend {
namespace a64 {

class StackLayout {
 public:
  /**
   * ARM64 Thunk Stack Layout (HostToGuest)
   * NOTE: stack must always be 16-byte aligned.
   *
   *  +------------------+
   *  | x19, x20         | sp + 0x000
   *  | x21, x22         | sp + 0x010
   *  | x23, x24         | sp + 0x020
   *  | x25, x26         | sp + 0x030
   *  | x27, x28         | sp + 0x040
   *  | x29 (fp), x30    | sp + 0x050
   *  | q8, q9           | sp + 0x060  (full 128-bit, used by JIT)
   *  | q10, q11         | sp + 0x080
   *  | q12, q13         | sp + 0x0A0
   *  | q14, q15         | sp + 0x0C0
   *  | host FPCR        | sp + 0x0E0  (HostToGuestThunk, 8 bytes)
   *  | prev h2g_sp      | sp + 0x0E8  (HostToGuestThunk, 8 bytes)
   *  +------------------+
   *  Total: 0xF0 = 240 bytes (16-byte aligned)
   */
  static constexpr size_t THUNK_STACK_SIZE = 240;
  static constexpr size_t THUNK_HOST_FPCR = 0xE0;
  static constexpr size_t THUNK_PREV_HOST_TO_GUEST_SP = 0xE8;

  /**
   * ARM64 Guest Stack Layout
   *  +------------------+
   *  | scratch, 48b     | sp + 0x000  (3 x Q for VMX FP scratch)
   *  | guest ret addr   | sp + 0x030  (guest PPC return address)
   *  | call ret addr    | sp + 0x038  (next call's guest PPC return addr)
   *  | host ret addr    | sp + 0x040  (host x30/LR, for ret instruction)
   *  | reserved         | sp + 0x048
   *  |  ... locals ...  |
   *  +------------------+
   *
   * Minimum size: 80 bytes (aligned to 16).
   *
   * Convention: at guest function entry, x0 holds the guest PPC return
   * address. The prolog stores it to GUEST_RET_ADDR and saves x30 (host
   * LR) to HOST_RET_ADDR.
   */
  static constexpr size_t GUEST_STACK_SIZE = 80;  // 16-byte aligned
  static constexpr size_t GUEST_SCRATCH = 0;      // 48 bytes (3 x Q)
  static constexpr size_t GUEST_RET_ADDR = 48;
  static constexpr size_t GUEST_CALL_RET_ADDR = 56;
  static constexpr size_t HOST_RET_ADDR = 64;
  // Reserved padding. Longjmp detection state lives in A64BackendContext so it
  // can be checked even when native SP still points at a skipped frame.
  static constexpr size_t GUEST_RESERVED = 72;

  // The guest-to-host thunks save x30 in the top 8 bytes of their frames, so
  // the host address a guest frame's call into host code returns to sits this
  // far below that frame.
  static constexpr size_t THUNK_CALLER_RET_ADDR = 8;

  // GuestToHostThunk frame layouts (see a64_backend.cc).
  static constexpr size_t G2H_FULL_STACK_SIZE = 544;
  static constexpr size_t G2H_FULL_FP_OFFSET = 0x210;
  static constexpr size_t G2H_FULL_LR_OFFSET = 0x218;
  static constexpr size_t G2H_NOVEC_STACK_SIZE = 96;
  static constexpr size_t G2H_NOVEC_FP_OFFSET = 0x50;
  static constexpr size_t G2H_NOVEC_LR_OFFSET = 0x58;
};

// ============================================================================
// Cross-process cold-start A64 pure-JIT stack return-address relocation
// ============================================================================
// Pure-logic framing & ARM64 instruction classifiers shared by A64Backend and
// host/WSL2/TSan unit tests. Relocates every saved host return address inside a
// captured cooperative-fiber JIT stack [guest_to_host_sp .. host_to_guest_sp)
// across ASLR / cold-launch process restarts by re-resolving each frame's
// A64Function by guest entry PC and locating the exact post-BL/BLR return PC.

constexpr uint32_t kA64JitRelocMagic =
    (uint32_t('A') << 24) | (uint32_t('R') << 16) | (uint32_t('L') << 8) |
    uint32_t('C');
constexpr uint32_t kA64JitRelocVersionV1 = 1u;  // 12B header (legacy)
constexpr uint32_t kA64JitRelocVersionV2 = 2u;  // 16B header (+ fingerprint)
constexpr uint32_t kA64JitRelocVersion = kA64JitRelocVersionV2;
constexpr size_t kA64JitRelocHeaderSizeV1 = 12u;
constexpr size_t kA64JitRelocHeaderSizeV2 = 16u;
constexpr uint32_t kA64MaxJitRelocFrames = 4096u;

using A64CodegenFingerprint = uint32_t;

enum A64JitCodegenFingerprintBits : uint32_t {
  kA64CodegenBitNone = 0u,
  kA64CodegenBitDynamicReturnSiteHelper = 1u << 0,
  kA64CodegenBitDirectCalls = 1u << 1,
  kA64CodegenBitIndirectCallPic = 1u << 2,
  kA64CodegenBitTailBranchNoStackpoint = 1u << 3,
  kA64CodegenKnownBitsMask = kA64CodegenBitDynamicReturnSiteHelper |
                             kA64CodegenBitDirectCalls |
                             kA64CodegenBitIndirectCallPic |
                             kA64CodegenBitTailBranchNoStackpoint,
};

inline constexpr A64CodegenFingerprint MakeA64CodegenFingerprint(
    bool dynamic_return_site_helper, bool direct_calls, bool indirect_call_pic,
    bool tail_branch_no_stackpoint = true) {
  A64CodegenFingerprint fp = kA64CodegenBitNone;
  if (dynamic_return_site_helper) {
    fp |= kA64CodegenBitDynamicReturnSiteHelper;
  }
  if (direct_calls) {
    fp |= kA64CodegenBitDirectCalls;
  }
  if (indirect_call_pic) {
    fp |= kA64CodegenBitIndirectCallPic;
  }
  if (tail_branch_no_stackpoint) {
    fp |= kA64CodegenBitTailBranchNoStackpoint;
  }
  return fp;
}

inline std::string FormatA64CodegenFingerprintDiff(uint32_t saved_fp,
                                                   uint32_t current_fp) {
  const uint32_t diff = saved_fp ^ current_fp;
  if (diff == 0u) {
    return "none";
  }
  struct FlagEntry {
    uint32_t bit;
    const char* name;
  };
  static constexpr FlagEntry kFlags[] = {
      {kA64CodegenBitDynamicReturnSiteHelper, "a64_dynamic_return_site_helper"},
      {kA64CodegenBitDirectCalls, "a64_direct_calls"},
      {kA64CodegenBitIndirectCallPic, "a64_indirect_call_pic"},
      {kA64CodegenBitTailBranchNoStackpoint, "a64_tail_branch_no_stackpoint"},
  };
  std::string out;
  for (const FlagEntry& f : kFlags) {
    if ((diff & f.bit) == 0u) {
      continue;
    }
    if (!out.empty()) {
      out += ", ";
    }
    out += f.name;
    out += ((saved_fp & f.bit) != 0u) ? "(1->0)" : "(0->1)";
  }
  const uint32_t unknown_diff = diff & ~kA64CodegenKnownBitsMask;
  if (unknown_diff != 0u) {
    if (!out.empty()) {
      out += ", ";
    }
    out += "unknown_bits(0x";
    static constexpr char kHexDigits[] = "0123456789ABCDEF";
    bool started = false;
    for (int shift = 28; shift >= 0; shift -= 4) {
      const uint32_t nibble = (unknown_diff >> shift) & 0xFu;
      if (nibble != 0u || started || shift == 0) {
        out.push_back(kHexDigits[nibble]);
        started = true;
      }
    }
    out.push_back(')');
  }
  return out;
}

enum class A64JitFrameRelocKind : uint8_t {
  kNone = 0,
  // Outermost guest frame's HOST_RET_ADDR -> current process's
  // HostToGuestThunk post-BLR return address.
  kHostToGuestReturn = 1,
  // Body guest-to-guest return site where
  // fn->MapGuestAddressToMachineCode(guest_target_pc) == host_ret_addr.
  kBodyReturnSiteByGuestPc = 2,
  // Body BL/BLR (e.g. CallExtern, TryEmitInlineHleSync fallback, CallNativeSafe,
  // or end-of-function call) identified by owning source_map guest_call_pc and
  // call_ordinal / total_calls among all BL/BLR instructions in that span.
  kBodyCallBySpanOrdinal = 3,
  // EmitPreemptCheck tail stub (`blr x9; b after_body`) identified by
  // after_guest_pc (mapped from decoded `b` target) + ordinal/total among
  // matching tail preempt stubs in the function.
  kTailPreemptYield = 4,
};

enum A64JitFrameRelocFlags : uint8_t {
  kA64JitRelocFlagNone = 0u,
  kA64JitRelocFlagForbidStackSkewSkip = 1u << 0,
};

struct A64JitStackFrameReloc {
  uint32_t stack_slot_offset = 0;
  uint32_t frame_stack_size = 0;
  uint32_t guest_func_addr = 0;
  uint32_t guest_target_pc = 0;
  uint16_t call_ordinal = 0;
  uint16_t total_calls = 0;
  uint8_t kind = 0;
  uint8_t flags = 0;
  uint16_t reserved = 0;
};
static_assert(std::is_trivially_copyable_v<A64JitStackFrameReloc>);
static_assert(sizeof(A64JitStackFrameReloc) == 24);

struct A64SourceMapViewEntry {
  uint32_t guest_address = 0;
  uint32_t code_offset = 0;
};

inline constexpr bool IsArm64Bl(uint32_t insn) {
  return (insn & 0xFC000000u) == 0x94000000u;
}

inline constexpr bool IsArm64Blr(uint32_t insn) {
  return (insn & 0xFFFFFC1Fu) == 0xD63F0000u;
}

inline constexpr bool IsArm64BlOrBlr(uint32_t insn) {
  return IsArm64Bl(insn) || IsArm64Blr(insn);
}

inline constexpr bool IsArm64BlrX9(uint32_t insn) {
  return insn == 0xD63F0120u;
}

inline constexpr bool DecodeArm64UnconditionalBTarget(uint64_t insn_addr,
                                                      uint32_t insn,
                                                      uint64_t* target_out) {
  if (!target_out || (insn & 0xFC000000u) != 0x14000000u) {
    return false;
  }
  int32_t imm26 = static_cast<int32_t>(insn & 0x03FFFFFFu);
  if (imm26 & 0x02000000) {
    imm26 |= static_cast<int32_t>(0xFC000000u);
  }
  const int64_t delta = static_cast<int64_t>(imm26) * 4;
  if (delta < 0 && static_cast<uint64_t>(-delta) > insn_addr) {
    return false;
  }
  *target_out = static_cast<uint64_t>(static_cast<int64_t>(insn_addr) + delta);
  return true;
}

inline bool GetA64GuestToHostFrameLayout(uint32_t g2h_kind,
                                         size_t* out_stack_size,
                                         size_t* out_fp_offset,
                                         size_t* out_lr_offset) {
  if (g2h_kind == 1u) {
    if (out_stack_size) *out_stack_size = StackLayout::G2H_FULL_STACK_SIZE;
    if (out_fp_offset) *out_fp_offset = StackLayout::G2H_FULL_FP_OFFSET;
    if (out_lr_offset) *out_lr_offset = StackLayout::G2H_FULL_LR_OFFSET;
    return true;
  }
  if (g2h_kind == 2u) {
    if (out_stack_size) *out_stack_size = StackLayout::G2H_NOVEC_STACK_SIZE;
    if (out_fp_offset) *out_fp_offset = StackLayout::G2H_NOVEC_FP_OFFSET;
    if (out_lr_offset) *out_lr_offset = StackLayout::G2H_NOVEC_LR_OFFSET;
    return true;
  }
  return false;
}

inline uint32_t LookupA64GuestPcForCodeOffset(
    const A64SourceMapViewEntry* entries, size_t count, uint32_t code_offset,
    uint32_t fallback_guest_addr) {
  if (!entries || count == 0) {
    return fallback_guest_addr;
  }
  for (size_t i = count; i-- > 0;) {
    if (entries[i].code_offset <= code_offset) {
      return entries[i].guest_address;
    }
  }
  return entries[0].guest_address;
}

inline bool FindA64CodeOffsetForGuestPc(const A64SourceMapViewEntry* entries,
                                        size_t count, uint32_t guest_pc,
                                        uint32_t* out_code_offset) {
  if (!entries || !out_code_offset) {
    return false;
  }
  for (size_t i = 0; i < count; ++i) {
    if (entries[i].guest_address == guest_pc) {
      *out_code_offset = entries[i].code_offset;
      return true;
    }
  }
  return false;
}

inline uint32_t ReadA64InsnAt(const uint8_t* code, size_t offset) {
  uint32_t insn = 0;
  std::memcpy(&insn, code + offset, sizeof(uint32_t));
  return insn;
}

// Classifies a saved return address |ret_offset| inside a compiled A64Function
// [0, code_size) with tail code starting at |tail_code_offset| so Process B can
// relocate it across ASLR / alignment / movz-movk length differences.
inline bool ClassifyA64CallReturnSite(
    const uint8_t* code, size_t code_size, size_t tail_code_offset,
    const A64SourceMapViewEntry* source_map, size_t source_map_count,
    uint32_t guest_func_addr, uint32_t frame_stack_size,
    uint32_t stack_slot_offset, size_t ret_offset, bool has_callee_guest_ret,
    uint32_t callee_guest_ret, bool forbid_stack_skew_skip,
    A64JitStackFrameReloc* out_reloc) {
  if (!code || !out_reloc || code_size < 4u || (code_size & 3u) != 0u ||
      ret_offset < 4u || ret_offset > code_size || (ret_offset & 3u) != 0u) {
    return false;
  }
  const size_t call_offset = ret_offset - 4u;
  const uint32_t call_insn = ReadA64InsnAt(code, call_offset);
  if (!IsArm64BlOrBlr(call_insn)) {
    return false;
  }

  const size_t body_limit =
      (tail_code_offset <= code_size) ? tail_code_offset : code_size;

  A64JitStackFrameReloc r{};
  r.stack_slot_offset = stack_slot_offset;
  r.frame_stack_size = frame_stack_size;
  r.guest_func_addr = guest_func_addr;
  r.flags = forbid_stack_skew_skip ? kA64JitRelocFlagForbidStackSkewSkip
                                   : kA64JitRelocFlagNone;

  // 1. Tail code call site: EmitPreemptCheck (`blr x9; b <after_in_body>`).
  if (call_offset >= body_limit) {
    if (!IsArm64BlrX9(call_insn) || ret_offset + 4u > code_size) {
      return false;
    }
    const uint32_t next_insn = ReadA64InsnAt(code, ret_offset);
    uint64_t after_off = 0;
    if (!DecodeArm64UnconditionalBTarget(static_cast<uint64_t>(ret_offset),
                                         next_insn, &after_off) ||
        after_off >= body_limit) {
      return false;
    }
    const uint32_t after_guest_pc = LookupA64GuestPcForCodeOffset(
        source_map, source_map_count, static_cast<uint32_t>(after_off),
        guest_func_addr);
    uint32_t ordinal = 0;
    uint32_t total = 0;
    bool found = false;
    for (size_t off = body_limit; off + 8u <= code_size; off += 4u) {
      if (!IsArm64BlrX9(ReadA64InsnAt(code, off))) {
        continue;
      }
      uint64_t target_off = 0;
      if (!DecodeArm64UnconditionalBTarget(static_cast<uint64_t>(off + 4u),
                                           ReadA64InsnAt(code, off + 4u),
                                           &target_off) ||
          target_off >= body_limit) {
        continue;
      }
      const uint32_t target_guest_pc = LookupA64GuestPcForCodeOffset(
          source_map, source_map_count, static_cast<uint32_t>(target_off),
          guest_func_addr);
      if (target_guest_pc != after_guest_pc) {
        continue;
      }
      if (off == call_offset) {
        ordinal = total;
        found = true;
      }
      ++total;
    }
    if (!found || total == 0 || total > 0xFFFFu) {
      return false;
    }
    r.kind = static_cast<uint8_t>(A64JitFrameRelocKind::kTailPreemptYield);
    r.guest_target_pc = after_guest_pc;
    r.call_ordinal = static_cast<uint16_t>(ordinal);
    r.total_calls = static_cast<uint16_t>(total);
    *out_reloc = r;
    return true;
  }

  // 2. Guest-to-guest call return site matching callee's saved GUEST_RET_ADDR.
  if (has_callee_guest_ret && callee_guest_ret != 0u) {
    uint32_t mapped_off = 0;
    if (FindA64CodeOffsetForGuestPc(source_map, source_map_count,
                                    callee_guest_ret, &mapped_off) &&
        static_cast<size_t>(mapped_off) == ret_offset) {
      r.kind =
          static_cast<uint8_t>(A64JitFrameRelocKind::kBodyReturnSiteByGuestPc);
      r.guest_target_pc = callee_guest_ret;
      r.call_ordinal = 0;
      r.total_calls = 1;
      *out_reloc = r;
      return true;
    }
  }

  // 3. General body call site (CallExtern, TryEmitInlineHleSync fallback,
  //    CallNativeSafe, or end-of-function Call): locate owning source_map span
  //    and record the exact BL/BLR ordinal within [span_start, span_end).
  size_t span_start = 0;
  size_t span_end = body_limit;
  uint32_t owner_guest_pc = guest_func_addr;
  if (source_map && source_map_count > 0) {
    size_t owner_idx = 0;
    for (size_t i = source_map_count; i-- > 0;) {
      if (source_map[i].code_offset <= call_offset) {
        owner_idx = i;
        break;
      }
    }
    owner_guest_pc = source_map[owner_idx].guest_address;
    span_start = std::min<size_t>(source_map[owner_idx].code_offset, body_limit);
    // Advance past duplicate source_map entries at the exact same guest PC.
    size_t next_idx = owner_idx + 1;
    while (next_idx < source_map_count &&
           source_map[next_idx].code_offset <= span_start) {
      ++next_idx;
    }
    if (next_idx < source_map_count) {
      span_end = std::min<size_t>(source_map[next_idx].code_offset, body_limit);
    }
    if (call_offset < span_start || call_offset >= span_end) {
      span_start = 0;
      span_end = body_limit;
    }
  }

  uint32_t ordinal = 0;
  uint32_t total = 0;
  bool found = false;
  for (size_t off = span_start; off + 4u <= span_end; off += 4u) {
    if (!IsArm64BlOrBlr(ReadA64InsnAt(code, off))) {
      continue;
    }
    if (off == call_offset) {
      ordinal = total;
      found = true;
    }
    ++total;
  }
  if (!found || total == 0 || total > 0xFFFFu) {
    return false;
  }
  r.kind = static_cast<uint8_t>(A64JitFrameRelocKind::kBodyCallBySpanOrdinal);
  r.guest_target_pc = owner_guest_pc;
  r.call_ordinal = static_cast<uint16_t>(ordinal);
  r.total_calls = static_cast<uint16_t>(total);
  *out_reloc = r;
  return true;
}

// Resolves a serialized A64JitStackFrameReloc against a recompiled A64Function
// in the target process, returning the relocated byte offset |out_ret_offset|
// relative to the recompiled function's machine_code base.
inline bool ResolveA64RelocatedReturnOffset(
    const A64JitStackFrameReloc& reloc, const uint8_t* code, size_t code_size,
    size_t tail_code_offset, uint32_t actual_frame_stack_size,
    const A64SourceMapViewEntry* source_map, size_t source_map_count,
    size_t* out_ret_offset) {
  if (!code || !out_ret_offset || code_size < 4u || (code_size & 3u) != 0u) {
    return false;
  }
  if (actual_frame_stack_size != reloc.frame_stack_size) {
    return false;
  }
  const size_t body_limit =
      (tail_code_offset <= code_size) ? tail_code_offset : code_size;
  const auto kind = static_cast<A64JitFrameRelocKind>(reloc.kind);

  if (kind == A64JitFrameRelocKind::kBodyReturnSiteByGuestPc) {
    uint32_t mapped_off = 0;
    if (!FindA64CodeOffsetForGuestPc(source_map, source_map_count,
                                     reloc.guest_target_pc, &mapped_off)) {
      return false;
    }
    if (mapped_off < 4u || static_cast<size_t>(mapped_off) > body_limit ||
        (mapped_off & 3u) != 0u) {
      return false;
    }
    if (!IsArm64BlOrBlr(ReadA64InsnAt(code, mapped_off - 4u))) {
      return false;
    }
    *out_ret_offset = static_cast<size_t>(mapped_off);
    return true;
  }

  if (kind == A64JitFrameRelocKind::kTailPreemptYield) {
    if (reloc.total_calls == 0 || reloc.call_ordinal >= reloc.total_calls) {
      return false;
    }
    size_t matched_ret_off = 0;
    bool matched = false;
    uint32_t total = 0;
    for (size_t off = body_limit; off + 8u <= code_size; off += 4u) {
      if (!IsArm64BlrX9(ReadA64InsnAt(code, off))) {
        continue;
      }
      uint64_t target_off = 0;
      if (!DecodeArm64UnconditionalBTarget(static_cast<uint64_t>(off + 4u),
                                           ReadA64InsnAt(code, off + 4u),
                                           &target_off) ||
          target_off >= body_limit) {
        continue;
      }
      const uint32_t target_guest_pc = LookupA64GuestPcForCodeOffset(
          source_map, source_map_count, static_cast<uint32_t>(target_off),
          reloc.guest_func_addr);
      if (target_guest_pc != reloc.guest_target_pc) {
        continue;
      }
      if (total == reloc.call_ordinal) {
        matched_ret_off = off + 4u;
        matched = true;
      }
      ++total;
    }
    if (!matched || total != reloc.total_calls) {
      return false;
    }
    *out_ret_offset = matched_ret_off;
    return true;
  }

  if (kind == A64JitFrameRelocKind::kBodyCallBySpanOrdinal) {
    if (reloc.total_calls == 0 || reloc.call_ordinal >= reloc.total_calls) {
      return false;
    }
    size_t span_start = 0;
    size_t span_end = body_limit;
    if (source_map && source_map_count > 0) {
      size_t owner_idx = source_map_count;
      for (size_t i = 0; i < source_map_count; ++i) {
        if (source_map[i].guest_address == reloc.guest_target_pc) {
          owner_idx = i;
          break;
        }
      }
      if (owner_idx < source_map_count) {
        span_start =
            std::min<size_t>(source_map[owner_idx].code_offset, body_limit);
        size_t next_idx = owner_idx + 1;
        while (next_idx < source_map_count &&
               source_map[next_idx].code_offset <= span_start) {
          ++next_idx;
        }
        if (next_idx < source_map_count) {
          span_end =
              std::min<size_t>(source_map[next_idx].code_offset, body_limit);
        }
      } else if (reloc.guest_target_pc != reloc.guest_func_addr) {
        return false;
      }
    }
    size_t matched_ret_off = 0;
    bool matched = false;
    uint32_t total = 0;
    for (size_t off = span_start; off + 4u <= span_end; off += 4u) {
      if (!IsArm64BlOrBlr(ReadA64InsnAt(code, off))) {
        continue;
      }
      if (total == reloc.call_ordinal) {
        matched_ret_off = off + 4u;
        matched = true;
      }
      ++total;
    }
    if (!matched || total != reloc.total_calls) {
      return false;
    }
    *out_ret_offset = matched_ret_off;
    return true;
  }

  return false;
}

inline void SerializeA64JitRelocBlob(
    const std::vector<A64JitStackFrameReloc>& relocs,
    std::vector<uint8_t>& out_blob,
    uint32_t codegen_fingerprint = kA64CodegenBitNone) {
  out_blob.clear();
  if (relocs.empty() || relocs.size() > kA64MaxJitRelocFrames) {
    return;
  }
  const uint32_t count = static_cast<uint32_t>(relocs.size());
  const uint32_t version = kA64JitRelocVersionV2;
  const size_t payload_bytes = size_t(count) * sizeof(A64JitStackFrameReloc);
  out_blob.resize(kA64JitRelocHeaderSizeV2 + payload_bytes);
  std::memcpy(out_blob.data() + 0u, &kA64JitRelocMagic, 4u);
  std::memcpy(out_blob.data() + 4u, &version, 4u);
  std::memcpy(out_blob.data() + 8u, &count, 4u);
  std::memcpy(out_blob.data() + 12u, &codegen_fingerprint, 4u);
  std::memcpy(out_blob.data() + kA64JitRelocHeaderSizeV2, relocs.data(),
              payload_bytes);
}

inline bool DeserializeA64JitRelocBlob(
    const uint8_t* data, size_t size,
    std::vector<A64JitStackFrameReloc>& out_relocs,
    uint32_t* out_codegen_fingerprint = nullptr,
    bool* out_has_fingerprint = nullptr) {
  out_relocs.clear();
  if (out_codegen_fingerprint) {
    *out_codegen_fingerprint = kA64CodegenBitNone;
  }
  if (out_has_fingerprint) {
    *out_has_fingerprint = false;
  }
  if (!data || size < kA64JitRelocHeaderSizeV1) {
    return false;
  }
  uint32_t magic = 0;
  uint32_t version = 0;
  uint32_t count = 0;
  std::memcpy(&magic, data + 0u, 4u);
  std::memcpy(&version, data + 4u, 4u);
  std::memcpy(&count, data + 8u, 4u);
  if (magic != kA64JitRelocMagic || count == 0u ||
      count > kA64MaxJitRelocFrames) {
    return false;
  }
  size_t header_size = 0;
  uint32_t fingerprint = kA64CodegenBitNone;
  bool has_fingerprint = false;
  if (version == kA64JitRelocVersionV1) {
    header_size = kA64JitRelocHeaderSizeV1;
  } else if (version == kA64JitRelocVersionV2) {
    if (size < kA64JitRelocHeaderSizeV2) {
      return false;
    }
    header_size = kA64JitRelocHeaderSizeV2;
    std::memcpy(&fingerprint, data + 12u, 4u);
    has_fingerprint = true;
  } else {
    return false;
  }
  const size_t payload_bytes = size_t(count) * sizeof(A64JitStackFrameReloc);
  if (size < header_size || size - header_size != payload_bytes) {
    return false;
  }
  out_relocs.resize(count);
  std::memcpy(out_relocs.data(), data + header_size, payload_bytes);
  if (out_codegen_fingerprint) {
    *out_codegen_fingerprint = fingerprint;
  }
  if (out_has_fingerprint) {
    *out_has_fingerprint = has_fingerprint;
  }
  return true;
}

// Applies parsed relocations onto |jit_stack| using caller-provided
// |resolve_fn(const A64JitStackFrameReloc&, uint64_t* new_host_ret)| and
// |host_to_guest_post_blr|. Validates exact stack layout coverage from
// g2h_stack up to jit_stack.size() before committing any writes to |jit_stack|.
template <typename ResolveFn>
inline bool ApplyA64PureJitStackRelocations(
    std::vector<uint8_t>& jit_stack, uint32_t g2h_kind,
    const std::vector<A64JitStackFrameReloc>& relocs,
    uint64_t host_to_guest_post_blr, ResolveFn&& resolve_fn) {
  size_t g2h_stack = 0;
  size_t g2h_fp_off = 0;
  size_t g2h_lr_off = 0;
  if (!GetA64GuestToHostFrameLayout(g2h_kind, &g2h_stack, &g2h_fp_off,
                                    &g2h_lr_off)) {
    return false;
  }
  if (jit_stack.size() < g2h_stack || (jit_stack.size() & 15u) != 0u ||
      relocs.empty() || host_to_guest_post_blr == 0u) {
    return false;
  }

  std::vector<std::pair<uint32_t, uint64_t>> patches;
  patches.reserve(relocs.size());

  size_t expected_slot = g2h_lr_off;
  size_t cursor = g2h_stack;
  bool saw_h2g_terminator = false;

  for (size_t i = 0; i < relocs.size(); ++i) {
    const auto& r = relocs[i];
    if (saw_h2g_terminator || r.stack_slot_offset != expected_slot ||
        size_t(r.stack_slot_offset) + sizeof(uint64_t) > jit_stack.size()) {
      return false;
    }
    const auto kind = static_cast<A64JitFrameRelocKind>(r.kind);
    if (kind == A64JitFrameRelocKind::kHostToGuestReturn) {
      if (cursor != jit_stack.size() || i + 1 != relocs.size()) {
        return false;
      }
      patches.emplace_back(r.stack_slot_offset, host_to_guest_post_blr);
      saw_h2g_terminator = true;
      break;
    }
    if (r.frame_stack_size < StackLayout::GUEST_STACK_SIZE ||
        (r.frame_stack_size & 15u) != 0u ||
        cursor + r.frame_stack_size > jit_stack.size()) {
      return false;
    }
    uint64_t new_host_ret = 0;
    if (!resolve_fn(r, &new_host_ret) || new_host_ret == 0u) {
      return false;
    }
    patches.emplace_back(r.stack_slot_offset, new_host_ret);
    expected_slot = cursor + StackLayout::HOST_RET_ADDR;
    cursor += r.frame_stack_size;
  }

  if (!saw_h2g_terminator || cursor != jit_stack.size()) {
    return false;
  }

  // Commit all patched return slots atomically only after every frame resolved.
  for (const auto& p : patches) {
    std::memcpy(jit_stack.data() + p.first, &p.second, sizeof(uint64_t));
  }
  // Scrub stale host FP (x29) saved in the GuestToHostThunk frame (JIT does not
  // read x29; HostToGuestThunk epilog restores the new process's x29).
  const uint64_t zero_fp = 0;
  std::memcpy(jit_stack.data() + g2h_fp_off, &zero_fp, sizeof(uint64_t));
  return true;
}

}  // namespace a64
}  // namespace backend
}  // namespace cpu
}  // namespace xe

#endif  // XENIA_CPU_BACKEND_A64_A64_STACK_LAYOUT_H_
