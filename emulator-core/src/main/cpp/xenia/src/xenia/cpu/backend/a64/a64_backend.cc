/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/cpu/backend/a64/a64_backend.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <utility>

#include "third_party/lz4/lz4.h"
#include "xenia/base/assert.h"
#include "xenia/base/atomic.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/exception_handler.h"
#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/base/platform.h"
#if XE_PLATFORM_WIN32
#include "xenia/base/platform_win.h"
#endif
#if XE_ARCH_ARM64 && XE_COMPILER_MSVC
#include <intrin.h>
#endif
#if XE_PLATFORM_MAC
#include <pthread.h>
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#include "xenia/cpu/backend/a64/a64_assembler.h"
#include "xenia/cpu/backend/a64/a64_code_cache.h"
#include "xenia/cpu/backend/a64/a64_direct_call.h"
#include "xenia/cpu/backend/a64/a64_emitter.h"
#include "xenia/cpu/backend/a64/a64_function.h"
#include "xenia/cpu/backend/a64/a64_sequences.h"
#include "xenia/cpu/backend/a64/a64_stack_layout.h"
#include "xenia/cpu/backend/a64/a64_tracers.h"
#include "xenia/cpu/breakpoint.h"
#include "xenia/cpu/mmio_handler.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/ppc/ppc_frontend.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/stack_walker.h"
#include "xenia/cpu/test_module.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/cpu/xex_module.h"

DEFINE_int64(a64_max_stackpoints, 65536,
             "Max number of host->guest stack mappings we can record.", "a64");

DEFINE_bool(a64_enable_host_guest_stack_synchronization, true,
            "Records entries for guest/host stack mappings at function starts "
            "and checks for reentry at return sites. Has slight performance "
            "impact, but fixes crashes in games that use setjmp/longjmp.",
            "a64");

DECLARE_bool(a64_inline_hle_sync);
DECLARE_bool(a64_indirect_call_pic);
DECLARE_bool(a64_align_hot_code);
DECLARE_bool(a64_lrcpc_tso);
DECLARE_bool(a64_skip_low_addr_skew_fixup);
DECLARE_bool(a64_dynamic_return_site_helper);
DECLARE_bool(a64_tail_branch_no_stackpoint);

DECLARE_bool(record_mmio_access_exceptions);

DEFINE_bool(a64_fpu_nan_fixup, false,
            "Emulate PPC NaN propagation on scalar FPU arithmetic (add, sub, "
            "mul, div, fused multiply-add): the first NaN operand by "
            "position is returned, quieted; generated NaNs become the PPC "
            "default NaN. Costs a NaN check before and after each operation. "
            "When disabled, the host's NaN rules are used, like "
            "a64_vmx_nan_fixup for vectors and like the x64 backend. Off for "
            "every title since 2026-10-07 (Forza Horizon and Forza Horizon 2 "
            "had it off as a quirk).",
            "a64");
UPDATE_from_bool(a64_fpu_nan_fixup, 2026, 10, 7, 12, true);

DEFINE_bool(a64_fpu_nan_fixup_result_check, true,
            "With a64_fpu_nan_fixup: check only the result of a scalar FPU "
            "operation for NaN (a NaN input always gives a NaN result) and "
            "pick the PPC NaN out of line, instead of checking the inputs "
            "before and the result after - the same results with 2 instead "
            "of 5 extra instructions per operation (3 when the destination "
            "register is also an input, which is copied first).",
            "a64");

DEFINE_bool(a64_near_branches, true,
            "Emit the conditional branches of guest functions (b.cond, cbz, "
            "cbnz) direct. They reach +/-1 MiB, so a function they don't "
            "reach across is emitted again with each one routed through an "
            "unconditional branch. The long-range form costs an extra "
            "instruction where the branch is taken and a taken branch where "
            "a direct one falls through: direct, the code is 4-9% smaller and "
            "Forza Horizon's busiest guest thread takes 3-7% fewer cycles on "
            "the POCO F7 (S65, S67, 2026-10-02).",
            "a64");

DEFINE_bool(a64_vmx_nan_fixup, false,
            "Emulate PPC NaN propagation on VMX float ops: the first NaN "
            "operand (by position) is returned, quieted; generated NaNs "
            "become the PPC default NaN (0xFFC00000). When disabled, the "
            "IEEE/NEON default NaN behavior is used instead, which matches "
            "the x64 backend and is faster; rare titles that hash or compare "
            "raw float bits may behave differently. Off for every title since "
            "2026-10-07 (Forza Horizon and Forza Horizon 2 had it off as a "
            "quirk).",
            "a64");
UPDATE_from_bool(a64_vmx_nan_fixup, 2026, 10, 7, 11, true);

DEFINE_bool(
    a64_direct_calls, true,
    "Emit single-instruction bl/b <rel26> direct calls with atomic "
    "back-patching for targets within +-128 MiB.",
    "CPU");

namespace xe {
namespace cpu {
namespace backend {
namespace a64 {

// Resolve a guest function at runtime. Called by the resolve thunk when
// a guest address has not yet been compiled.
uint64_t ResolveFunction(void* raw_context, uint64_t target_address);
uint64_t PatchAndResolveDirectCall(void* raw_context, uint64_t target_address,
                                   uintptr_t call_site_rx);
uint64_t PatchAndResolveIndirectCallPic(void* raw_context,
                                        uint64_t target_address,
                                        uintptr_t gate_rx);
uint64_t ResolveFunctionWithoutStackSkewSkip(void* raw_context,
                                             uint64_t target_address);
uint64_t ResolveDynamicCall(void* raw_context, uint64_t target_address);

uint32_t FindStackpointSyncDepth(const A64BackendStackpoint* stackpoints,
                                 uint32_t current_depth, uint32_t guest_sp) {
  if (!stackpoints || current_depth == 0) {
    return 0;
  }

  uint32_t idx = current_depth - 1;
  uint32_t frames_skipped = 0;
  while (idx != 0xFFFFFFFFu && guest_sp > stackpoints[idx].guest_stack_) {
    --idx;
    ++frames_skipped;
  }

  // >1 frames skipped = real longjmp, not an early SP restore.
  if (idx == 0xFFFFFFFFu || frames_skipped <= 1) {
    return 0;
  }
  return idx + 1;
}

// ==========================================================================
// A64HelperEmitter — generates thunks using xbyak_aarch64.
// ==========================================================================
class A64HelperEmitter : public A64Emitter {
 public:
  A64HelperEmitter(A64Backend* backend, XbyakA64Allocator* allocator);

  HostToGuestThunk EmitHostToGuestThunk(void** out_post_blr = nullptr);
  HostToGuestResumeThunk EmitHostToGuestResumeThunk(void* post_call_full,
                                                     void* post_call_novec);
  GuestToHostThunk EmitGuestToHostThunk(void** out_post_call = nullptr);
  GuestToHostThunk EmitGuestToHostThunkNoVec(void** out_post_call = nullptr);
  ResolveFunctionThunk EmitResolveFunctionThunk();
  void* EmitPatchDirectCallThunk();
  void* EmitPatchIndirectCallPicThunk();
  void* EmitReemitWithoutStackSkewThunk();
  void* EmitGuestAndHostSynchronizeStackHelper();
  void* EmitReturnToHostHelper();
  void* EmitDynamicReturnSiteHelper();
  void* EmitVRsqrtefpHelper(void** out_vector_entry);
  void* EmitFrsqrteHelper();
  void* EmitTryAcquireReservationHelper();
  void* EmitReservedStoreHelper(bool bit64, ReservedStoreFaultSite& fault_site);
  ReservedStoreThunk EmitReservedStoreThunk(void* helper);

 private:
  // Around a host call from guest code: host C code runs with the AAPCS64
  // default FPCR, and the guest scalar FPCR comes back after it.
  void EmitEnterHostFpcr();
  void EmitRestoreGuestFpcr();
};

A64HelperEmitter::A64HelperEmitter(A64Backend* backend,
                                   XbyakA64Allocator* allocator)
    : A64Emitter(backend, allocator) {}

void A64HelperEmitter::EmitEnterHostFpcr() {
  Xbyak_aarch64::Label host_fpcr_ready;
  mrs(x11, 3, 3, 4, 4, 0);  // mrs x11, FPCR
  cbz(x11, host_fpcr_ready);
  msr(3, 3, 4, 4, 0, xzr);
  L(host_fpcr_ready);
}

void A64HelperEmitter::EmitRestoreGuestFpcr() {
  // x19 (backend context) is callee-saved, so it survives the host call. The
  // FPCR write is skipped when nothing changed it, as it costs more than the
  // read.
  Xbyak_aarch64::Label guest_fpcr_ready;
  ldr(w11,
      ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext, fpcr_fpu))));
  mrs(x12, 3, 3, 4, 4, 0);  // mrs x12, FPCR
  cmp(x11, x12);
  b(Xbyak_aarch64::EQ, guest_fpcr_ready);
  msr(3, 3, 4, 4, 0, x11);
  L(guest_fpcr_ready);
}

// --------------------------------------------------------------------------
// HostToGuestThunk
// --------------------------------------------------------------------------
// Called from host C++ code to enter JIT'd guest code.
//   x0 = target machine code address
//   x1 = PPCContext* (arg0)
//   x2 = return address value (arg1)
//
// ARM64 AAPCS64 calling convention:
//   Caller-saved: x0-x18, v0-v7, v16-v31
//   Callee-saved: x19-x28, x29(FP), x30(LR), d8-d15
//
// We save all callee-saved regs, set up context (x20) and membase (x21),
// then call the target. On return, restore and return to host.
HostToGuestThunk A64HelperEmitter::EmitHostToGuestThunk(void** out_post_blr) {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  // Allocate thunk stack frame.
  // Save x29(FP) and x30(LR) first, then callee-saved GPRs and NEON regs.
  const size_t thunk_stack = StackLayout::THUNK_STACK_SIZE;

  // sub sp, sp, #thunk_stack
  sub(sp, sp, static_cast<uint32_t>(thunk_stack));
  code_offsets.prolog_stack_alloc = getSize();

  // Save callee-saved GPRs: x19-x28, x29, x30
  stp(x19, x20, ptr(sp, 0x00));
  stp(x21, x22, ptr(sp, 0x10));
  stp(x23, x24, ptr(sp, 0x20));
  stp(x25, x26, ptr(sp, 0x30));
  stp(x27, x28, ptr(sp, 0x40));
  stp(x29, x30, ptr(sp, 0x50));

  // Save callee-saved NEON regs: full q8-q15 (JIT uses all 128 bits).
  stp(Xbyak_aarch64::QReg(8), Xbyak_aarch64::QReg(9), ptr(sp, 0x60));
  stp(Xbyak_aarch64::QReg(10), Xbyak_aarch64::QReg(11), ptr(sp, 0x80));
  stp(Xbyak_aarch64::QReg(12), Xbyak_aarch64::QReg(13), ptr(sp, 0xA0));
  stp(Xbyak_aarch64::QReg(14), Xbyak_aarch64::QReg(15), ptr(sp, 0xC0));

  code_offsets.body = getSize();

  // Set up guest execution state.
  // x20 = context (PPCContext*)
  mov(x20, x1);
  // x19 = backend context (immediately before PPCContext in memory)
  sub(x19, x20, static_cast<uint32_t>(sizeof(A64BackendContext)));
  // x21 = virtual_membase (loaded from context)
  ldr(x21, ptr(x20, static_cast<int32_t>(
                        offsetof(ppc::PPCContext, virtual_membase))));
  // Keep the host FPCR for the return, and enter in the guest's scalar mode.
  mrs(x12, 3, 3, 4, 4, 0);  // mrs x12, FPCR
  str(x12, ptr(sp, static_cast<uint32_t>(StackLayout::THUNK_HOST_FPCR)));
  // Record pure-JIT stack boundary for cooperative fiber XSAV capture.
  ldr(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_sp))));
  str(x10, ptr(sp, static_cast<uint32_t>(
                       StackLayout::THUNK_PREV_HOST_TO_GUEST_SP)));
  add(x10, sp, 0);
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_sp))));
  ldr(w10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_nest_depth))));
  add(w10, w10, 1);
  str(w10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_nest_depth))));
  ldr(w11,
      ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext, fpcr_fpu))));
  msr(3, 3, 4, 4, 0, x11);
  // x0 still holds target, x2 holds return address.
  // The guest function's prolog stores x0 to GUEST_RET_ADDR on its stack
  // frame. Move the target to a scratch reg and put the guest return
  // address into x0.
  mov(x9, x0);  // x9 = target (scratch reg)
  // Pass guest return address in x0 (convention for guest function entry).
  mov(x0, x2);  // x0 = guest return address

  // Call the guest function.
  blr(x9);
  const size_t post_blr_offset = getSize();

  // Restore previous host_to_guest_sp & decrement nest depth.
  ldr(w10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_nest_depth))));
  sub(w10, w10, 1);
  str(w10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_nest_depth))));
  ldr(x10, ptr(sp, static_cast<uint32_t>(
                       StackLayout::THUNK_PREV_HOST_TO_GUEST_SP)));
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_sp))));

  // Host code after the guest returns runs in the host's FPCR, not the guest's.
  Xbyak_aarch64::Label host_fpcr_restored;
  ldr(x11, ptr(sp, static_cast<uint32_t>(StackLayout::THUNK_HOST_FPCR)));
  mrs(x12, 3, 3, 4, 4, 0);  // mrs x12, FPCR
  cmp(x11, x12);
  b(Xbyak_aarch64::EQ, host_fpcr_restored);
  msr(3, 3, 4, 4, 0, x11);
  L(host_fpcr_restored);

  code_offsets.epilog = getSize();

  // Restore callee-saved NEON regs (full q8-q15).
  ldp(Xbyak_aarch64::QReg(14), Xbyak_aarch64::QReg(15), ptr(sp, 0xC0));
  ldp(Xbyak_aarch64::QReg(12), Xbyak_aarch64::QReg(13), ptr(sp, 0xA0));
  ldp(Xbyak_aarch64::QReg(10), Xbyak_aarch64::QReg(11), ptr(sp, 0x80));
  ldp(Xbyak_aarch64::QReg(8), Xbyak_aarch64::QReg(9), ptr(sp, 0x60));

  // Restore callee-saved GPRs.
  ldp(x29, x30, ptr(sp, 0x50));
  ldp(x27, x28, ptr(sp, 0x40));
  ldp(x25, x26, ptr(sp, 0x30));
  ldp(x23, x24, ptr(sp, 0x20));
  ldp(x21, x22, ptr(sp, 0x10));
  ldp(x19, x20, ptr(sp, 0x00));

  // Deallocate stack.
  add(sp, sp, static_cast<uint32_t>(thunk_stack));
  ret();

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = thunk_stack;
  func_info.lr_save_offset = 0x058;  // stp x29, x30, [sp, #0x50]

  void* fn = Emplace(func_info);
  if (out_post_blr) {
    *out_post_blr = reinterpret_cast<uint8_t*>(fn) + post_blr_offset;
  }
  return reinterpret_cast<HostToGuestThunk>(fn);
}

// --------------------------------------------------------------------------
// GuestToHostThunk
// --------------------------------------------------------------------------
// Called from guest JIT code to transition into a host (C++) function.
//   x0 = target host function
//   x1 = arg0
//   x2 = arg1
//
// We save volatile guest registers that we need to preserve across the
// host call, then call the host function with context as the first arg.
GuestToHostThunk A64HelperEmitter::EmitGuestToHostThunk(void** out_post_call) {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  // The guest JIT uses v4-v15, v16-v31 as allocatable VEC regs, and x22-x28 as
  // callee-saved GPRs. Save all of them in this frame so cooperative fiber XSAV
  // stack capture [guest_to_host_sp .. host_to_guest_sp) owns the complete live
  // JIT register state across checkpoint/restore.
  //
  // Stack layout:
  //   q4..q31      sp + 0x000 .. 0x1BF (448 bytes)
  //   x22, x23     sp + 0x1C0
  //   x24, x25     sp + 0x1D0
  //   x26, x27     sp + 0x1E0
  //   x28, prev_sp sp + 0x1F0
  //   prev_kind    sp + 0x200 (16 bytes slot)
  //   x29, x30     sp + 0x210
  //   Total: 0x220 = 544 bytes (16-byte aligned)
  const size_t g2h_stack = 544;
  constexpr int32_t lr_offset = 0x218;
  static_assert(g2h_stack - lr_offset == StackLayout::THUNK_CALLER_RET_ADDR);
  sub(sp, sp, static_cast<uint32_t>(g2h_stack));
  code_offsets.prolog_stack_alloc = getSize();

  // Save guest-allocated VEC regs (full Q = 128-bit).
  stp(Xbyak_aarch64::QReg(4), Xbyak_aarch64::QReg(5), ptr(sp, 0x000));
  stp(Xbyak_aarch64::QReg(6), Xbyak_aarch64::QReg(7), ptr(sp, 0x020));
  stp(Xbyak_aarch64::QReg(8), Xbyak_aarch64::QReg(9), ptr(sp, 0x040));
  stp(Xbyak_aarch64::QReg(10), Xbyak_aarch64::QReg(11), ptr(sp, 0x060));
  stp(Xbyak_aarch64::QReg(12), Xbyak_aarch64::QReg(13), ptr(sp, 0x080));
  stp(Xbyak_aarch64::QReg(14), Xbyak_aarch64::QReg(15), ptr(sp, 0x0A0));
  stp(Xbyak_aarch64::QReg(16), Xbyak_aarch64::QReg(17), ptr(sp, 0x0C0));
  stp(Xbyak_aarch64::QReg(18), Xbyak_aarch64::QReg(19), ptr(sp, 0x0E0));
  stp(Xbyak_aarch64::QReg(20), Xbyak_aarch64::QReg(21), ptr(sp, 0x100));
  stp(Xbyak_aarch64::QReg(22), Xbyak_aarch64::QReg(23), ptr(sp, 0x120));
  stp(Xbyak_aarch64::QReg(24), Xbyak_aarch64::QReg(25), ptr(sp, 0x140));
  stp(Xbyak_aarch64::QReg(26), Xbyak_aarch64::QReg(27), ptr(sp, 0x160));
  stp(Xbyak_aarch64::QReg(28), Xbyak_aarch64::QReg(29), ptr(sp, 0x180));
  stp(Xbyak_aarch64::QReg(30), Xbyak_aarch64::QReg(31), ptr(sp, 0x1A0));
  // Save JIT callee-saved GPRs x22-x28 + previous guest_to_host state.
  stp(x22, x23, ptr(sp, 0x1C0));
  stp(x24, x25, ptr(sp, 0x1D0));
  stp(x26, x27, ptr(sp, 0x1E0));
  ldr(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  ldr(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_kind))));
  stp(x28, x10, ptr(sp, 0x1F0));
  str(w11, ptr(sp, 0x200));
  // Save x29/x30 (FP/LR). Offset 0x210 exceeds AArch64 64-bit stp signed
  // imm7*8 range (max 0x1F8), so emit unsigned-offset str instructions.
  str(x29, ptr(sp, static_cast<uint32_t>(lr_offset - 8)));
  str(x30, ptr(sp, static_cast<uint32_t>(lr_offset)));

  code_offsets.body = getSize();

  add(x10, sp, 0);
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  mov(w11, 1);
  str(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_kind))));

  // Host C code runs with the AAPCS64 default FPCR (round to nearest, no
  // flush-to-zero), not the guest's scalar mode: mtfsf can put rounding
  // controls or FPSCR.NI (FZ) in fpcr_fpu, which host code must not inherit.
  EmitEnterHostFpcr();

  // Call host function.
  // AAPCS64: x0=first arg. We set x0=context (from x20).
  mov(x9, x0);   // x9 = target function (scratch)
  mov(x0, x20);  // x0 = PPCContext* (our context reg)
  // x1, x2, x3 already hold args from the caller.
  blr(x9);

  const size_t post_call_offset = getSize();

  // Host callbacks may change FPCR. Restore the guest scalar FPCR before
  // resuming the JIT so later guest ops observe the cached PPC mode.
  EmitRestoreGuestFpcr();

  code_offsets.epilog = getSize();

  ldr(x10, ptr(sp, 0x1F8));
  ldr(w11, ptr(sp, 0x200));
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  str(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_kind))));

  // Restore. Offset 0x210 exceeds AArch64 64-bit ldp signed imm7*8 range
  // (max 0x1F8), so emit unsigned-offset ldr instructions.
  ldr(x29, ptr(sp, static_cast<uint32_t>(lr_offset - 8)));
  ldr(x30, ptr(sp, static_cast<uint32_t>(lr_offset)));
  ldr(x28, ptr(sp, 0x1F0));
  ldp(x26, x27, ptr(sp, 0x1E0));
  ldp(x24, x25, ptr(sp, 0x1D0));
  ldp(x22, x23, ptr(sp, 0x1C0));
  ldp(Xbyak_aarch64::QReg(30), Xbyak_aarch64::QReg(31), ptr(sp, 0x1A0));
  ldp(Xbyak_aarch64::QReg(28), Xbyak_aarch64::QReg(29), ptr(sp, 0x180));
  ldp(Xbyak_aarch64::QReg(26), Xbyak_aarch64::QReg(27), ptr(sp, 0x160));
  ldp(Xbyak_aarch64::QReg(24), Xbyak_aarch64::QReg(25), ptr(sp, 0x140));
  ldp(Xbyak_aarch64::QReg(22), Xbyak_aarch64::QReg(23), ptr(sp, 0x120));
  ldp(Xbyak_aarch64::QReg(20), Xbyak_aarch64::QReg(21), ptr(sp, 0x100));
  ldp(Xbyak_aarch64::QReg(18), Xbyak_aarch64::QReg(19), ptr(sp, 0x0E0));
  ldp(Xbyak_aarch64::QReg(16), Xbyak_aarch64::QReg(17), ptr(sp, 0x0C0));
  ldp(Xbyak_aarch64::QReg(14), Xbyak_aarch64::QReg(15), ptr(sp, 0x0A0));
  ldp(Xbyak_aarch64::QReg(12), Xbyak_aarch64::QReg(13), ptr(sp, 0x080));
  ldp(Xbyak_aarch64::QReg(10), Xbyak_aarch64::QReg(11), ptr(sp, 0x060));
  ldp(Xbyak_aarch64::QReg(8), Xbyak_aarch64::QReg(9), ptr(sp, 0x040));
  ldp(Xbyak_aarch64::QReg(6), Xbyak_aarch64::QReg(7), ptr(sp, 0x020));
  ldp(Xbyak_aarch64::QReg(4), Xbyak_aarch64::QReg(5), ptr(sp, 0x000));

  add(sp, sp, static_cast<uint32_t>(g2h_stack));
  ret();

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = g2h_stack;
  func_info.lr_save_offset = lr_offset;

  void* fn = Emplace(func_info);
  if (out_post_call) {
    *out_post_call = reinterpret_cast<uint8_t*>(fn) + post_call_offset;
  }
  return reinterpret_cast<GuestToHostThunk>(fn);
}

// --------------------------------------------------------------------------
// GuestToHostThunkNoVec
// --------------------------------------------------------------------------
// GuestToHostThunk without the q4-q31 save/restore, for CallExtern. No HIR
// value is in a vector register across CALL_EXTERN: it ends its block
// (HIRBuilder::CallExtern; ControlFlowSimplificationPass merges no block after
// a volatile tail), registers hold values only within a block, and
// ContextPromotionPass stops at volatile instructions. CallExtern's check
// (FpValueLiveAcross) only guards a call in the middle of a block, which
// nothing emits now. CallNativeSafe, which sequences emit with operands in
// flight, always takes the full thunk.
GuestToHostThunk A64HelperEmitter::EmitGuestToHostThunkNoVec(
    void** out_post_call) {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  // Save x22-x28 + previous guest_to_host state + x29/x30.
  const size_t g2h_stack = 96;
  constexpr int32_t lr_offset = 0x58;
  static_assert(g2h_stack - lr_offset == StackLayout::THUNK_CALLER_RET_ADDR);
  sub(sp, sp, static_cast<uint32_t>(g2h_stack));
  code_offsets.prolog_stack_alloc = getSize();
  stp(x22, x23, ptr(sp, 0x00));
  stp(x24, x25, ptr(sp, 0x10));
  stp(x26, x27, ptr(sp, 0x20));
  ldr(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  ldr(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_kind))));
  stp(x28, x10, ptr(sp, 0x30));
  str(w11, ptr(sp, 0x40));
  stp(x29, x30, ptr(sp, lr_offset - 8));

  code_offsets.body = getSize();

  add(x10, sp, 0);
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  mov(w11, 2);
  str(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_kind))));

  // The FPCR handling of GuestToHostThunk.
  EmitEnterHostFpcr();

  mov(x9, x0);   // x9 = target function (scratch)
  mov(x0, x20);  // x0 = PPCContext* (our context reg)
  blr(x9);

  const size_t post_call_offset = getSize();

  EmitRestoreGuestFpcr();

  code_offsets.epilog = getSize();

  ldr(x10, ptr(sp, 0x38));
  ldr(w11, ptr(sp, 0x40));
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  str(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_kind))));

  ldp(x29, x30, ptr(sp, lr_offset - 8));
  ldr(x28, ptr(sp, 0x30));
  ldp(x26, x27, ptr(sp, 0x20));
  ldp(x24, x25, ptr(sp, 0x10));
  ldp(x22, x23, ptr(sp, 0x00));
  add(sp, sp, static_cast<uint32_t>(g2h_stack));
  ret();

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = g2h_stack;
  func_info.lr_save_offset = lr_offset;

  void* fn = Emplace(func_info);
  if (out_post_call) {
    *out_post_call = reinterpret_cast<uint8_t*>(fn) + post_call_offset;
  }
  return reinterpret_cast<GuestToHostThunk>(fn);
}

HostToGuestResumeThunk A64HelperEmitter::EmitHostToGuestResumeThunk(
    void* post_call_full, void* post_call_novec) {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  const size_t thunk_stack = StackLayout::THUNK_STACK_SIZE;
  sub(sp, sp, static_cast<uint32_t>(thunk_stack));
  code_offsets.prolog_stack_alloc = getSize();

  // Exact match to HostToGuestThunk frame layout so DWARF unwinding & final
  // outermost JIT return work identically.
  stp(x19, x20, ptr(sp, 0x00));
  stp(x21, x22, ptr(sp, 0x10));
  stp(x23, x24, ptr(sp, 0x20));
  stp(x25, x26, ptr(sp, 0x30));
  stp(x27, x28, ptr(sp, 0x40));
  stp(x29, x30, ptr(sp, 0x50));
  stp(QReg(8), QReg(9), ptr(sp, 0x60));
  stp(QReg(10), QReg(11), ptr(sp, 0x80));
  stp(QReg(12), QReg(13), ptr(sp, 0xA0));
  stp(QReg(14), QReg(15), ptr(sp, 0xC0));

  code_offsets.body = getSize();

  // x0 = PPCContext*, x1 = saved_stack, x2 = saved_stack_size,
  // w3 = g2h_kind (1=full, 2=no_vec), x4 = old_host_to_guest_sp
  mov(x20, x0);
  sub(x19, x20, static_cast<uint32_t>(sizeof(A64BackendContext)));
  ldr(x21, ptr(x20, static_cast<int32_t>(
                        offsetof(ppc::PPCContext, virtual_membase))));
  mrs(x12, 3, 3, 4, 4, 0);  // mrs x12, FPCR
  str(x12, ptr(sp, static_cast<uint32_t>(StackLayout::THUNK_HOST_FPCR)));

  ldr(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_sp))));
  str(x10, ptr(sp, static_cast<uint32_t>(
                       StackLayout::THUNK_PREV_HOST_TO_GUEST_SP)));
  add(x10, sp, 0);
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_sp))));
  ldr(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_nest_depth))));
  add(w11, w11, 1);
  str(w11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_to_guest_nest_depth))));

  // Relocate stackpoints[0..current_stackpoint_depth - 1].host_stack_ by
  // delta = new_h2g_sp - old_h2g_sp (x10 - x4).
  Label reloc_loop, reloc_done;
  sub(x10, x10, x4);
  ldr(w11, ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext,
                                                   current_stackpoint_depth))));
  cbz(w11, reloc_done);
  ldr(x12, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, stackpoints))));
  cbz(x12, reloc_done);
  L(reloc_loop);
  ldr(x13, ptr(x12));
  add(x13, x13, x10);
  str(x13, ptr(x12));
  add(x12, x12, static_cast<uint32_t>(sizeof(A64BackendStackpoint)));
  sub(w11, w11, 1);
  cbnz(w11, reloc_loop);
  L(reloc_done);

  // Copy saved pure-JIT stack [guest_to_host_sp .. host_to_guest_sp).
  Label copy_loop, copy_done;
  cbz(x2, copy_done);
  sub(sp, sp, x2, UXTX);
  add(x10, sp, 0);
  mov(x11, x1);
  mov(x12, x2);
  L(copy_loop);
  ldp(x13, x14, ptr(x11));
  add(x11, x11, 16);
  stp(x13, x14, ptr(x10));
  add(x10, x10, 16);
  sub(x12, x12, 16);
  cbnz(x12, copy_loop);
  L(copy_done);

  add(x10, sp, 0);
  str(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, guest_to_host_sp))));
  str(w3, ptr(x19, static_cast<uint32_t>(
                       offsetof(A64BackendContext, guest_to_host_kind))));

  Label jump_novec;
  cmp(w3, 2);
  b(EQ, jump_novec);
  mov(x9, reinterpret_cast<uint64_t>(post_call_full));
  mov(x0, 0);
  br(x9);
  L(jump_novec);
  mov(x9, reinterpret_cast<uint64_t>(post_call_novec));
  mov(x0, 0);
  br(x9);

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = thunk_stack;
  func_info.lr_save_offset = 0x058;

  void* fn = Emplace(func_info);
  return reinterpret_cast<HostToGuestResumeThunk>(fn);
}

// --------------------------------------------------------------------------
// ResolveFunctionThunk
// --------------------------------------------------------------------------
// Called when guest code calls an unresolved function address.
// The indirection table initially points all entries here.
// We call ResolveFunction to compile/lookup the target, then jump to it.
//
// On entry from the indirection table:
//   w16 = guest PPC address (loaded by the call sequence)
//   x20 = context
//   x30 = return address (from the BLR that got us here)
ResolveFunctionThunk A64HelperEmitter::EmitResolveFunctionThunk() {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  const size_t thunk_stack = StackLayout::THUNK_STACK_SIZE;
  sub(sp, sp, static_cast<uint32_t>(thunk_stack));
  code_offsets.prolog_stack_alloc = getSize();

  // Save x29/x30 and x0 (guest return address, needed by the resolved
  // function's prolog). x19 is callee-saved so it survives the C call.
  stp(x29, x30, ptr(sp, 0x50));
  stp(x0, x19, ptr(sp, 0x00));  // save x0 (guest ret addr) and x19

  code_offsets.body = getSize();

  // Call ResolveFunction(context, target_address).
  mov(x0, x20);  // x0 = PPCContext*
  mov(x1, x16);  // x1 = guest address (32-bit in w16)
  // Load address of ResolveFunction.
  mov(x9, reinterpret_cast<uint64_t>(&ResolveFunction));
  blr(x9);
  // x0 now holds the resolved host machine code address.
  mov(x9, x0);

  code_offsets.epilog = getSize();

  // Restore x0 (guest return address) and saved regs.
  ldp(x0, x19, ptr(sp, 0x00));
  ldp(x29, x30, ptr(sp, 0x50));
  add(sp, sp, static_cast<uint32_t>(thunk_stack));

  cbz(x9, 8);   // skip br x9 if null, fall through to brk
  br(x9);       // Jump to the resolved function (tail call — preserves LR).
  brk(0xF000);  // Resolution failed — trap for debugging.

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = thunk_stack;
  func_info.lr_save_offset = 0x058;  // stp x29, x30, [sp, #0x50]

  void* fn = Emplace(func_info);
  return reinterpret_cast<ResolveFunctionThunk>(fn);
}

// --------------------------------------------------------------------------
// PatchDirectCallThunk
// --------------------------------------------------------------------------
// Called from an unpatched direct-call tail stub (bl <tail_stub>):
//   w16 = guest PPC target address
//   x20 = PPCContext*
//   x30 = call_site_rx + 4
// Resolves the target and atomically patches the caller's bl instruction
// unless the target is a longjmp mid-body reentry or out of +-128 MiB range.
void* A64HelperEmitter::EmitPatchDirectCallThunk() {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  const size_t thunk_stack = StackLayout::THUNK_STACK_SIZE;
  sub(sp, sp, static_cast<uint32_t>(thunk_stack));
  code_offsets.prolog_stack_alloc = getSize();

  // Save x29/x30 (call_site_rx + 4) and x0 (guest return address) / x19.
  stp(x29, x30, ptr(sp, 0x50));
  stp(x0, x19, ptr(sp, 0x00));

  code_offsets.body = getSize();

  // PatchAndResolveDirectCall(context, target_address, call_site_rx).
  mov(x0, x20);     // x0 = PPCContext*
  mov(w1, w16);     // x1 = guest address (zero-extended 32->64)
  sub(x2, x30, 4);  // x2 = call_site_rx = x30 - 4
  mov(x9, reinterpret_cast<uint64_t>(&PatchAndResolveDirectCall));
  blr(x9);
  mov(x9, x0);

  code_offsets.epilog = getSize();

  // Restore x0 (guest return address) and saved regs (preserving x30).
  ldp(x0, x19, ptr(sp, 0x00));
  ldp(x29, x30, ptr(sp, 0x50));
  add(sp, sp, static_cast<uint32_t>(thunk_stack));

  cbz(x9, 8);
  br(x9);
  brk(0xF000);

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = thunk_stack;
  func_info.lr_save_offset = 0x058;  // stp x29, x30, [sp, #0x50]

  return Emplace(func_info);
}

// --------------------------------------------------------------------------
// PatchIndirectCallPicThunk
// --------------------------------------------------------------------------
// Called from an uninitialized CallIndirect PIC miss stub:
//   w16 = guest PPC target address
//   x17 = gate_rx of the PIC site
//   x20 = PPCContext*
//   x0  = guest return address (GUEST_CALL_RET_ADDR or caller's GUEST_RET_ADDR)
//   x30 = host return address (pic_done or caller's HOST_RET_ADDR)
// Resolves the target and populates the 1-slot monomorphic PIC via 2-stage
// 1-word atomic CMODX publication (or retires gate to fallback if out of range).
void* A64HelperEmitter::EmitPatchIndirectCallPicThunk() {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  const size_t thunk_stack = StackLayout::THUNK_STACK_SIZE;
  sub(sp, sp, static_cast<uint32_t>(thunk_stack));
  code_offsets.prolog_stack_alloc = getSize();

  stp(x29, x30, ptr(sp, 0x50));
  stp(x0, x19, ptr(sp, 0x00));

  code_offsets.body = getSize();

  EmitEnterHostFpcr();
  // PatchAndResolveIndirectCallPic(context, target_address, gate_rx).
  mov(x0, x20);  // x0 = PPCContext*
  mov(w1, w16);  // x1 = guest address (zero-extended 32->64)
  mov(x2, x17);  // x2 = gate_rx
  mov(x9, reinterpret_cast<uint64_t>(&PatchAndResolveIndirectCallPic));
  blr(x9);
  mov(x9, x0);
  EmitRestoreGuestFpcr();

  code_offsets.epilog = getSize();

  ldp(x0, x19, ptr(sp, 0x00));
  ldp(x29, x30, ptr(sp, 0x50));
  add(sp, sp, static_cast<uint32_t>(thunk_stack));

  cbz(x9, 8);
  br(x9);
  brk(0xF000);

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = thunk_stack;
  func_info.lr_save_offset = 0x058;  // stp x29, x30, [sp, #0x50]

  return Emplace(func_info);
}

// --------------------------------------------------------------------------
// ReemitWithoutStackSkewThunk
// --------------------------------------------------------------------------
// Called from the prolog r1 range guard cold tail stub when entry r1 is outside
// [0x70000000, 0x7F000000). Frame has already been popped by the stub.
//   w16 = guest PPC function address
//   x20 = PPCContext*
//   x0  = guest return address
//   x30 = host return address
void* A64HelperEmitter::EmitReemitWithoutStackSkewThunk() {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();

  const size_t thunk_stack = StackLayout::THUNK_STACK_SIZE;
  sub(sp, sp, static_cast<uint32_t>(thunk_stack));
  code_offsets.prolog_stack_alloc = getSize();

  stp(x29, x30, ptr(sp, 0x50));
  stp(x0, x19, ptr(sp, 0x00));

  code_offsets.body = getSize();

  EmitEnterHostFpcr();
  mov(x0, x20);  // x0 = PPCContext*
  mov(w1, w16);  // w1 = guest function address
  mov(x9, reinterpret_cast<uint64_t>(&ResolveFunctionWithoutStackSkewSkip));
  blr(x9);
  mov(x9, x0);
  EmitRestoreGuestFpcr();

  code_offsets.epilog = getSize();

  ldp(x0, x19, ptr(sp, 0x00));
  ldp(x29, x30, ptr(sp, 0x50));
  add(sp, sp, static_cast<uint32_t>(thunk_stack));

  cbz(x9, 8);
  br(x9);
  brk(0xF000);

  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = thunk_stack;
  func_info.lr_save_offset = 0x058;  // stp x29, x30, [sp, #0x50]

  return Emplace(func_info);
}

// --------------------------------------------------------------------------
// GuestAndHostSynchronizeStackHelper
// --------------------------------------------------------------------------
// Called when ResolveFunction detected a longjmp return-site reentry. Restores
// the host SP for the existing frame and jumps back to the caller.
//
// On entry (set by the tail-emitted sync check in the guest function):
//   x8  = return address (where to jump after fixup)
//   x19 = A64BackendContext*
void* A64HelperEmitter::EmitGuestAndHostSynchronizeStackHelper() {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  // x19 = backend context pointer (already set up by HostToGuestThunk)

  // x10 = stackpoints array pointer
  ldr(x10, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, stackpoints))));
  // w11 = current_stackpoint_depth
  ldr(w11, ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext,
                                                   current_stackpoint_depth))));

  // w13 = target depth computed by ResolveFunction.
  ldr(w13, ptr(x19, static_cast<uint32_t>(offsetof(
                        A64BackendContext, pending_stackpoint_sync_depth))));
  auto& underflow = NewCachedLabel();

  cbz(x10, underflow);
  // A zero target means this helper was called without a pending repair.
  cbz(w13, underflow);
  // The pending target must not be deeper than the current live depth.
  cmp(w13, w11);
  b(HI, underflow);

  // x14 = &stackpoints[target_depth - 1]
  sub(w13, w13, 1);

  mov(w14, static_cast<uint32_t>(sizeof(A64BackendStackpoint)));
  umull(x14, w13, w14);
  add(x14, x10, x14);

  // Restore host SP from stackpoints[index].host_stack_. A64 stackpoints are
  // recorded after the function frame allocation, so this is already the SP
  // expected by the return-site code.
  ldr(x16, ptr(x14, static_cast<uint32_t>(
                        offsetof(A64BackendStackpoint, host_stack_))));
  mov(sp, x16);

  // Update current_stackpoint_depth = index + 1
  // (the entry we restored to has been consumed)
  add(w13, w13, 1);
  str(w13, ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext,
                                                   current_stackpoint_depth))));
  mov(w15, 0);
  str(w15, ptr(x19, static_cast<uint32_t>(offsetof(
                        A64BackendContext, pending_stackpoint_sync_depth))));

  // Jump back to the caller.
  br(x8);

  L(underflow);
  // Should be impossible — stackpoint array underflowed.
  brk(0xF001);  // assertion failure

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  return Emplace(func_info);
}

// --------------------------------------------------------------------------
// ReturnToHostHelper
// --------------------------------------------------------------------------
// Branched to in place of a dynamic code target that is the host return
// address. ResolveHostReturn recorded the frame host code entered, which
// returns there as its epilog would.
void* A64HelperEmitter::EmitReturnToHostHelper() {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  ldr(w9, ptr(x19, static_cast<uint32_t>(offsetof(
                       A64BackendContext, host_return_stackpoint_depth))));
  str(w9, ptr(x19, static_cast<uint32_t>(
                       offsetof(A64BackendContext, current_stackpoint_depth))));
  ldr(x30, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, host_return_address))));
  ldr(x9, ptr(x19, static_cast<uint32_t>(
                       offsetof(A64BackendContext, host_return_stack))));
  mov(sp, x9);
  ret();

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  return Emplace(func_info);
}

// --------------------------------------------------------------------------
// DynamicReturnSiteHelper
// --------------------------------------------------------------------------
// What ResolveCachedReturnSite answers for most branches to a return site, in
// a few instructions rather than a host call with two searches of the code
// cache: the innermost live frame returns to the target with nothing popped,
// or no live frame returns there and the function entered at it is taken.
// Anything else is left to ResolveCachedReturnSite.
//
// In: x14 = the target's dynamic call cache entry, of the return site kind;
// w16 = the target; w17 = the stackpoints the branch still pops, as
// FindLiveReturn's pending_pops. Out: x9 = where the branch continues, or 0
// for ResolveCachedReturnSite to decide. Uses x10-x13 and x15.
void* A64HelperEmitter::EmitDynamicReturnSiteHelper() {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  static_assert(sizeof(A64BackendStackpoint) == 16);
  const uint32_t guest_stack_offset =
      static_cast<uint32_t>(offsetof(A64BackendStackpoint, guest_stack_));
  const uint32_t guest_return_offset = static_cast<uint32_t>(
      offsetof(A64BackendStackpoint, guest_return_address_));
  Label scan;
  Label scan_done;
  Label slow;
  Label take_function;

  // w10 = the live frames, FindLiveReturn's live_frames.
  ldr(w10, ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext,
                                                   current_stackpoint_depth))));
  subs(w10, w10, w17);
  b(LS, take_function);
  // Index 0 was entered from host code and is no frame to return into.
  cmp(w10, 2);
  b(LO, take_function);
  ldr(x11, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, stackpoints))));
  ldr(w12, ptr(x20, static_cast<uint32_t>(offsetof(ppc::PPCContext, r[1]))));
  // x13 = the innermost live frame's stackpoint, the first FindLiveReturn
  // looks at.
  sub(w13, w10, 1);
  add(x13, x11, w13, UXTW, 4);
  ldr(w15, ptr(x13, guest_return_offset));
  cmp(w15, w16);
  b(NE, scan);
  // It returns to the target. With the guest stack where its call left it,
  // nothing was popped and FindLiveReturn stops at this frame, once the host
  // return address is the code the target continues at.
  ldr(w15, ptr(x13, guest_stack_offset));
  cmp(w15, w12);
  b(NE, slow);
  ldr(x15, ptr(x13, static_cast<uint32_t>(
                        offsetof(A64BackendStackpoint, host_stack_))));
  ldr(x15, ptr(x15, static_cast<uint32_t>(StackLayout::HOST_RET_ADDR)));
  ldr(x9, ptr(x14, static_cast<uint32_t>(offsetof(A64DynamicCallCacheEntry,
                                                  return_host_address))));
  cbz(x9, slow);
  cmp(x9, x15);
  b(NE, slow);
  // As FindLiveReturn and its caller leave them: the stack synchronization
  // helper at the target restores the calling frame.
  sub(w13, w10, 1);
  str(w13, ptr(x19, static_cast<uint32_t>(offsetof(
                        A64BackendContext, pending_stackpoint_sync_depth))));
  mov(w13, 1);
  str(w13, ptr(x19, static_cast<uint32_t>(
                        offsetof(A64BackendContext, dynamic_target_in_body))));
  ret();

  // Any deeper frame that returns to the target takes the full search.
  L(scan);
  sub(x13, x13, static_cast<uint32_t>(sizeof(A64BackendStackpoint)));
  cmp(x13, x11);
  b(LS, scan_done);
  ldr(w15, ptr(x13, guest_return_offset));
  cmp(w15, w16);
  b(NE, scan);
  L(slow);
  mov(x9, 0);
  ret();

  // No live frame returns to the target, so FindLiveReturn finds none. The
  // function is taken unless MayResolveLongjmp: the top two live frames below
  // the guest stack.
  L(scan_done);
  cmp(w10, 3);
  b(LO, take_function);
  sub(w13, w10, 2);
  add(x13, x11, w13, UXTW, 4);
  ldr(w15, ptr(x13, static_cast<uint32_t>(sizeof(A64BackendStackpoint)) +
                        guest_stack_offset));
  cmp(w12, w15);
  b(LS, take_function);
  ldr(w15, ptr(x13, guest_stack_offset));
  cmp(w12, w15);
  b(HI, slow);
  // 0 while no function was resolved at the target.
  L(take_function);
  ldr(x9, ptr(x14, static_cast<uint32_t>(
                       offsetof(A64DynamicCallCacheEntry, host_address))));
  ret();

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  return Emplace(func_info);
}

// --------------------------------------------------------------------------
// vrsqrtefp
// --------------------------------------------------------------------------
// One blob with two entry points:
//   scalar (the returned pointer): w0 = float bits in, w0 = result out
//   vector (*out_vector_entry):    v0.4s in, v0.4s out
//
// The scalar entry clobbers w0-w5 and touches no vector register; the vector
// entry adds v0-v2 and x10. Both stay inside the scratch set the register
// allocator never hands out (x0-x18, v0-v3), so guest values in v4-v31 survive
// without EmitGuestToHostThunk's 28-register spill.
void* A64HelperEmitter::EmitVRsqrtefpHelper(void** out_vector_entry) {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  Label interpolate, interpolate_setup, slow, exp_nonzero, check_negative;
  Label signed_inf, quiet_nan, ret_qnan, oddball, table;
  Label lane;

  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  L(lane);
  // Positive normals need none of the classification below, so derive the
  // interpolation's three inputs directly and rejoin at the table lookup.
  ubfx(w1, w0, 23, 9);  // sign:exponent
  sub(w1, w1, 1);
  cmp(w1, 253);
  b(HI, slow);
  // coefficient index = ((exponent & 1) << 4) | (mantissa >> 19)
  ubfx(w1, w0, 19, 4);
  ubfx(w2, w0, 23, 1);
  orr(w1, w1, w2, LSL, 4);
  // interpolation factor
  ubfx(w2, w0, 9, 10);
  // result exponent term, (127 - exponent) >> 1
  mov(w3, 63);
  sub(w3, w3, w0, LSR, 24);
  b(interpolate);

  L(slow);
  and_(w1, w0, 0x7FFFFF);  // mantissa
  ubfx(w2, w0, 23, 8);     // biased exponent
  cbnz(w2, exp_nonzero);
  cbz(w1, signed_inf);  // +-0 -> +-inf
  // Denormal. With NJM on it flushes to +-0 first and takes the same path.
  ldr(w3, ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext, flags))));
  tbnz(w3, kA64BackendNJMOn, signed_inf);
  eor(w3, w1, 0x400000);
  cbz(w3, oddball);
  tbnz(w0, 31, ret_qnan);
  // Renormalize into the same (mantissa, biased exponent) form a normal has.
  clz(w3, w1);
  sub(w4, w3, 8);
  lsl(w1, w0, w4);
  and_(w1, w1, 0x7FFFFE);
  mov(w4, 9);
  sub(w2, w4, w3);
  b(interpolate_setup);

  L(exp_nonzero);
  cmp(w2, 255);
  b(NE, check_negative);
  cbnz(w1, quiet_nan);     // NaN -> quiet it, keeping sign and payload
  tbnz(w0, 31, ret_qnan);  // -inf -> QNaN
  mov(w0, 0);              // +inf -> +0
  ret();

  L(check_negative);
  tbnz(w0, 31, ret_qnan);
  // Positive normals took the fast path above, so nothing reaches the fall
  // through; it computes the same result they would.

  L(interpolate_setup);
  // w1 = mantissa, w2 = biased exponent (<= 0 once renormalized)
  ubfx(w4, w1, 19, 4);
  and_(w5, w2, 1);
  mov(w3, 127);
  sub(w3, w3, w2);
  asr(w3, w3, 1);
  ubfx(w2, w1, 9, 10);
  orr(w1, w4, w5, LSL, 4);

  L(interpolate);
  // w1 = coefficient index, w2 = interpolation factor, w3 = exponent term.
  adr(x4, table);
  ldr(w4, ptr(x4, x1, LSL, 2));
  lsr(w5, w4, 16);  // slope
  mul(w2, w2, w5);
  lsl(w4, w4, 10);
  and_(w4, w4, 0x3FFFC00);  // base
  sub(w4, w4, w2);
  // The interpolated estimate is always within [2^24, 2^26), so normalizing it
  // is a one-bit shift and needs no leading zero count.
  tst(w4, 0x2000000);
  lsl(w5, w4, 1);
  csel(w4, w4, w5, NE);
  sub(w3, w3, 1);
  cinc(w3, w3, NE);
  // Round up by 4 when bit 1 and either bit 0 or bit 2 is set.
  orr(w5, w4, w4, LSR, 2);
  and_(w5, w5, w4, LSR, 1);
  and_(w5, w5, 1);
  add(w4, w4, w5, LSL, 2);
  // Every input reaching here yields a biased exponent of 63..201 and a clear
  // sign, so the result can never be denormal and needs no flush.
  lsl(w3, w3, 23);
  mov(w5, 0x3F800000);
  add(w3, w3, w5);
  ubfx(w4, w4, 2, 23);
  orr(w0, w3, w4);
  ret();

  L(signed_inf);
  and_(w0, w0, 0x80000000);
  orr(w0, w0, 0x7F800000);
  ret();

  L(quiet_nan);
  orr(w0, w0, 0x400000);
  ret();

  L(oddball);
  tbnz(w0, 31, ret_qnan);
  mov(w0, 0x5F34FD00);
  ret();

  L(ret_qnan);
  mov(w0, 0x7FC00000);
  ret();

  const size_t vector_entry_offset = getSize();
  // bl reaches the lane routine because both live in this one blob; the code
  // cache is far larger than its +-128 MiB range.
  mov(x10, x30);
  mov(VReg(1).b16, VReg(0).b16);
  for (uint32_t element = 0; element < 4; ++element) {
    umov(w0, VReg(1).s4[element]);
    bl(lane);
    ins(VReg(2).s4[element], w0);
  }
  mov(VReg(0).b16, VReg(2).b16);
  mov(x30, x10);
  ret();

  L(table);
  static constexpr uint32_t kCoefficients[32] = {
      0x0568B4FD, 0x04F3AF97, 0x048DAAA5, 0x0435A618, 0x03E7A1E4, 0x03A29DFE,
      0x03659A5C, 0x032E96F8, 0x02FC93CA, 0x02D090CE, 0x02A88DFE, 0x02838B57,
      0x026188D4, 0x02438673, 0x02268431, 0x020B820B, 0x03D27FFA, 0x03807C29,
      0x033878AA, 0x02F97572, 0x02C27279, 0x02926FB7, 0x02666D26, 0x023F6AC0,
      0x021D6881, 0x01FD6665, 0x01E16468, 0x01C76287, 0x01AF60C1, 0x01995F12,
      0x01855D79, 0x01735BF4,
  };
  for (uint32_t coefficient : kCoefficients) {
    dd(coefficient);
  }

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  void* fn = Emplace(func_info);
  *out_vector_entry =
      fn ? static_cast<uint8_t*>(fn) + vector_entry_offset : nullptr;
  return fn;
}

// --------------------------------------------------------------------------
// frsqrte
// --------------------------------------------------------------------------
// x0 = double bits in, x0 = result out. Clobbers x0-x5 and no vector register,
// so it needs no guest->host thunk.
void* A64HelperEmitter::EmitFrsqrteHelper() {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};

  Label exp_nonmax, check_negative, compute;
  Label signed_inf, quiet_nan, ret_qnan, table;

  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  ubfx(x1, x0, 52, 11);              // biased exponent
  and_(x2, x0, 0xFFFFFFFFFFFFFULL);  // mantissa
  cmp(x1, 0x7FF);
  b(NE, exp_nonmax);
  cbnz(x2, quiet_nan);     // NaN -> quiet it, keeping sign and payload
  tbnz(x0, 63, ret_qnan);  // -inf -> QNaN
  mov(x0, 0);              // +inf -> +0
  ret();

  L(exp_nonmax);
  cbnz(x1, check_negative);
  cbz(x2, signed_inf);  // +-0 -> +-inf
  // Denormal. Non-IEEE mode flushes it to +-0 and takes the same path.
  ldr(w3, ptr(x19, static_cast<uint32_t>(offsetof(A64BackendContext, flags))));
  tbnz(w3, kA64BackendNonIEEEMode, signed_inf);
  tbnz(x0, 63, ret_qnan);
  // Renormalize; the implicit 1 lands at bit 52 and the index masks it off.
  clz(x3, x2);
  sub(x4, x3, 11);
  lsl(x2, x2, x4);
  mov(w4, 12);
  sub(w1, w4, w3);
  b(compute);

  L(check_negative);
  tbnz(x0, 63, ret_qnan);

  L(compute);
  // index = (((exponent & 1) << 3) | (mantissa >> 49)) ^ 8
  ubfx(x4, x2, 49, 3);
  and_(w5, w1, 1);
  orr(w4, w4, w5, LSL, 3);
  eor(w4, w4, 8);
  adr(x5, table);
  ldrb(w4, ptr(x5, x4));
  // result exponent = 1022 - ((exponent - 1023) >> 1)
  sub(w1, w1, 1023);
  asr(w1, w1, 1);
  mov(w5, 1022);
  sub(w1, w5, w1);
  lsl(x1, x1, 52);
  lsl(x4, x4, 44);
  orr(x0, x1, x4);
  ret();

  L(signed_inf);
  and_(x0, x0, 0x8000000000000000ULL);
  orr(x0, x0, 0x7FF0000000000000ULL);
  ret();

  L(quiet_nan);
  orr(x0, x0, 1ULL << 51);
  ret();

  L(ret_qnan);
  mov(x0, 0x7FF8000000000000ULL);
  ret();

  L(table);
  static constexpr uint8_t kEstimates[16] = {
      241, 216, 192, 168, 152, 136, 128, 112, 96, 76, 60, 48, 32, 24, 16, 8};
  for (uint32_t word = 0; word < 4; ++word) {
    dd(kEstimates[word * 4] | (kEstimates[word * 4 + 1] << 8) |
       (kEstimates[word * 4 + 2] << 16) | (kEstimates[word * 4 + 3] << 24));
  }

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  return Emplace(func_info);
}

// GPR-only leaf helper for RESERVED_LOAD when inline native ops are off or on
// possible MMIO instructions. Reached by plain BLR (no 448 B q4-q31 spill or
// FPCR restore); only tail-calls AwaitReservation via GuestToHostThunk when a
// concurrent stwcx. currently holds the granule claim (odd generation).
// w1 = guest effective address (32-bit), x19 = A64BackendContext*.
void* A64HelperEmitter::EmitTryAcquireReservationHelper() {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};
  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  auto bctx = [this](size_t offset) {
    return ptr(x19, static_cast<uint32_t>(offset));
  };
  constexpr uint64_t kReserveFlagBit = uint64_t(1) << kA64BackendHasReserveBit;
  Label claimed;

  ldr(x8, bctx(offsetof(A64BackendContext, reserve_helper_)));
  ubfx(w9, w1, A64_RESERVE_GRANULE_SHIFT, A64_RESERVE_ENTRY_BITS);
  add(x8, x8, x9, LSL, 2);
  ldar(w10, ptr(x8));
  str(w1, bctx(offsetof(A64BackendContext, reserve_address)));
  ldr(w11, bctx(offsetof(A64BackendContext, flags)));
  orr(w11, w11, kReserveFlagBit);
  str(w11, bctx(offsetof(A64BackendContext, flags)));
  tbnz(w10, 0, claimed);
  str(w10, bctx(offsetof(A64BackendContext, reserve_generation)));
  mov(w0, 1);
  ret();

  L(claimed);
  // Tail-call A64Backend::AwaitReservation(context, w1) via GuestToHostThunk,
  // preserving x30 so GuestToHostThunk returns straight back to our caller.
  mov(x0, reinterpret_cast<uint64_t>(&A64Backend::AwaitReservation));
  ldr(x9, bctx(offsetof(A64BackendContext, guest_to_host_thunk_address)));
  br(x9);

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  return Emplace(func_info);
}

// w12 = guest address, x1 = host address, x2 = value
// w0 = 1 if the store landed. Clobbers x0-x3, x8-x17 and the flags.
void* A64HelperEmitter::EmitReservedStoreHelper(
    bool bit64, ReservedStoreFaultSite& fault_site) {
  using namespace Xbyak_aarch64;
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};
  code_offsets.prolog = getSize();
  code_offsets.prolog_stack_alloc = getSize();
  code_offsets.body = getSize();

  auto bctx = [this](size_t offset) {
    return ptr(x19, static_cast<uint32_t>(offset));
  };
  constexpr uint32_t kReserveFlagBit = 1u << kA64BackendHasReserveBit;
  const bool lse = IsFeatureEnabled(kA64EmitLSE);
  Label fail, release_fail, claim_mismatch, value_mismatch;

  // stwcx. always clears the reservation, stored or not
  ldr(w8, bctx(offsetof(A64BackendContext, flags)));
  and_(w9, w8, static_cast<uint64_t>(~kReserveFlagBit));
  str(w9, bctx(offsetof(A64BackendContext, flags)));
  tst(w8, static_cast<uint64_t>(kReserveFlagBit));
  b(EQ, fail);

  // the reservation must be for the address we're storing to
  ldr(w10, bctx(offsetof(A64BackendContext, reserve_address)));
  cmp(w10, w12);
  b(NE, fail);

  ldr(x11, bctx(offsetof(A64BackendContext, reserve_helper_)));
  ubfx(w13, w12, A64_RESERVE_GRANULE_SHIFT, A64_RESERVE_ENTRY_BITS);
  add(x11, x11, x13, LSL, 2);
  // claim the generation (even to odd) so no other store can land until we
  // publish the next even value, odd snapshots always fail
  ldr(w15, bctx(offsetof(A64BackendContext, reserve_generation)));
  tbnz(w15, 0, fail);
  add(w17, w15, 1);

  // a fault here leaves the claim in x11 and w17 for the handler
  size_t first_access;
  size_t last_access;
  if (lse) {
    mov(w14, w15);
    casal(w14, w17, ptr(x11));
    cmp(w14, w15);
    b(NE, fail);

    ldr(x16, bctx(offsetof(A64BackendContext, cached_reserve_value_)));
    // casal returns the old value in the compare register, so keep a copy
    mov(x3, x16);
    first_access = getSize();
    last_access = first_access;
    if (bit64) {
      casal(x16, x2, ptr(x1));
      cmp(x16, x3);
    } else {
      casal(w16, w2, ptr(x1));
      cmp(w16, w3);
    }
    b(NE, release_fail);
  } else {
    Label claim_retry, cas_retry;
    L(claim_retry);
    ldaxr(w14, ptr(x11));
    cmp(w14, w15);
    b(NE, claim_mismatch);
    stlxr(w13, w17, ptr(x11));
    cbnz(w13, claim_retry);

    ldr(x16, bctx(offsetof(A64BackendContext, cached_reserve_value_)));
    L(cas_retry);
    first_access = getSize();
    if (bit64) {
      ldaxr(x14, ptr(x1));
      cmp(x14, x16);
      b(NE, value_mismatch);
      last_access = getSize();
      stlxr(w15, x2, ptr(x1));
    } else {
      ldaxr(w14, ptr(x1));
      cmp(w14, w16);
      b(NE, value_mismatch);
      last_access = getSize();
      stlxr(w15, w2, ptr(x1));
    }
    cbnz(w15, cas_retry);
  }

  add(w17, w17, 1);
  stlr(w17, ptr(x11));
  mov(w0, 1);
  ret();

  if (!lse) {
    // ldaxr compare failed, drop the exclusive monitor
    L(claim_mismatch);
    clrex(15);
    b(fail);
    L(value_mismatch);
    clrex(15);
  }
  // claimed, so publish even on failure
  L(release_fail);
  add(w17, w17, 1);
  stlr(w17, ptr(x11));
  const size_t fail_offset = getSize();
  L(fail);
  mov(w0, 0);
  ret();

  code_offsets.epilog = getSize();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 0;

  auto helper = reinterpret_cast<uint8_t*>(Emplace(func_info));
  fault_site.first_access = reinterpret_cast<uint64_t>(helper + first_access);
  fault_site.last_access = reinterpret_cast<uint64_t>(helper + last_access);
  fault_site.fail = reinterpret_cast<uint64_t>(helper + fail_offset);
  return helper;
}

// Puts host arguments where the stwcx. helper takes them, so a fault in a host
// store is released the same way as one in guest code.
// w0 = guest address, x1 = context, x2 = value, x3 = host address
ReservedStoreThunk A64HelperEmitter::EmitReservedStoreThunk(void* helper) {
  struct {
    size_t prolog;
    size_t prolog_stack_alloc;
    size_t body;
    size_t epilog;
    size_t tail;
  } code_offsets = {};
  code_offsets.prolog = getSize();
  sub(sp, sp, static_cast<uint32_t>(16));
  code_offsets.prolog_stack_alloc = getSize();
  stp(x19, x30, ptr(sp, 0x00));
  code_offsets.body = getSize();

  sub(x19, x1, static_cast<uint32_t>(sizeof(A64BackendContext)));
  mov(w12, w0);
  mov(x1, x3);
  mov(x9, reinterpret_cast<uint64_t>(helper));
  blr(x9);

  code_offsets.epilog = getSize();
  ldp(x19, x30, ptr(sp, 0x00));
  add(sp, sp, static_cast<uint32_t>(16));
  ret();
  code_offsets.tail = getSize();

  EmitFunctionInfo func_info = {};
  func_info.code_size.total = getSize();
  func_info.code_size.prolog = code_offsets.body - code_offsets.prolog;
  func_info.code_size.body = code_offsets.epilog - code_offsets.body;
  func_info.code_size.epilog = code_offsets.tail - code_offsets.epilog;
  func_info.code_size.tail = getSize() - code_offsets.tail;
  func_info.prolog_stack_alloc_offset =
      code_offsets.prolog_stack_alloc - code_offsets.prolog;
  func_info.stack_size = 16;

  return reinterpret_cast<ReservedStoreThunk>(Emplace(func_info));
}

// ==========================================================================
// Reservation helpers. A global per-granule generation counter so
// cross-thread stores invalidate other threads' reservations.
// ==========================================================================
namespace {

A64BackendContext* BackendContextFromRawContext(void* raw_context) {
  return reinterpret_cast<A64BackendContext*>(
      reinterpret_cast<uint8_t*>(raw_context) - sizeof(A64BackendContext));
}

std::atomic<uint32_t>& ReserveGranule(ReserveHelper* reserve_helper,
                                      uint32_t guest_address) {
  const uint32_t granule = guest_address >> A64_RESERVE_GRANULE_SHIFT;
  return reserve_helper->generations[granule & A64_RESERVE_ENTRY_MASK];
}

extern "C" uint64_t TryAcquireReservationHelper(void* raw_context,
                                                uint64_t guest_address) {
  auto* bctx = BackendContextFromRawContext(raw_context);
  // snapshot the generation first, the acquire pins the value read after
  bctx->reserve_generation = AwaitReserveGranule(
      ReserveGranule(bctx->reserve_helper_, uint32_t(guest_address)));
  bctx->reserve_address = uint32_t(guest_address);
  // lwarx replaces any reservation this thread already held
  bctx->flags |= 1u << kA64BackendHasReserveBit;
  return 1;
}

template <typename T>
T ReservedLoadImpl(ppc::PPCContext* context, uint32_t address) {
  T* host_address = context->TranslateVirtual<T*>(address);
  TryAcquireReservationHelper(context, address);
  auto* bctx = BackendContextFromRawContext(context);
  const T raw = *host_address;
  bctx->cached_reserve_value_ = static_cast<uint64_t>(raw);
  return xe::byte_swap(raw);
}

}  // namespace

uint64_t A64Backend::AwaitReservation(void* raw_context,
                                      uint64_t guest_address) {
  auto* bctx = BackendContextFromRawContext(raw_context);
  bctx->reserve_generation = AwaitReserveGranule(
      ReserveGranule(bctx->reserve_helper_, uint32_t(guest_address)));
  return 0;
}

uint64_t A64Backend::ReleaseFaultingReservedStore(void* data, Exception* ex) {
  auto* backend = reinterpret_cast<A64Backend*>(data);
  for (const auto& site : backend->reserved_store_fault_sites_) {
    if (ex->pc() < site.first_access || ex->pc() > site.last_access) {
      continue;
    }
    // x11 = the claimed granule, w17 = its odd generation
    const HostThreadContext& context = *ex->thread_context();
    reinterpret_cast<std::atomic<uint32_t>*>(context.x[11])
        ->store(uint32_t(context.x[17]) + 1, std::memory_order_release);
    return site.fail;
  }
  return 0;
}

bool A64Backend::IsReservedStoreFaultPc(void* data, uint64_t pc) {
  auto* backend = reinterpret_cast<A64Backend*>(data);
  for (const auto& site : backend->reserved_store_fault_sites_) {
    if (pc >= site.first_access && pc <= site.last_access) {
      return true;
    }
  }
  return false;
}

uint32_t A64Backend::ReservedLoad32(ppc::PPCContext* context,
                                    uint32_t address) {
  return ReservedLoadImpl<uint32_t>(context, address);
}

uint64_t A64Backend::ReservedLoad64(ppc::PPCContext* context,
                                    uint32_t address) {
  return ReservedLoadImpl<uint64_t>(context, address);
}

bool A64Backend::ReservedStore32(ppc::PPCContext* context, uint32_t address,
                                 uint32_t value) {
  return reserved_store_32_thunk_(
             address, context, xe::byte_swap(value),
             context->TranslateVirtual<uint32_t*>(address)) != 0;
}

bool A64Backend::ReservedStore64(ppc::PPCContext* context, uint32_t address,
                                 uint64_t value) {
  return reserved_store_64_thunk_(
             address, context, xe::byte_swap(value),
             context->TranslateVirtual<uint64_t*>(address)) != 0;
}

// ==========================================================================
// ResolveFunction — runtime function resolution.
// ==========================================================================

// The function the live frame stackpoints[index] runs, from the address its
// call into the next frame returns to, or else its call into host code.
static A64Function* LookupFrameFunction(A64Backend* backend,
                                        const A64BackendStackpoint* stackpoints,
                                        uint32_t index, uint32_t depth) {
  auto* code_cache = backend->code_cache();
  if (index + 1 < depth) {
    // The next frame's prolog saved it, unless host code entered that frame.
    if (auto* function = static_cast<A64Function*>(
            code_cache->LookupFunction(*reinterpret_cast<const uint64_t*>(
                stackpoints[index + 1].host_stack_ +
                StackLayout::HOST_RET_ADDR)))) {
      return function;
    }
  }
  // Otherwise the frame is in a call through a thunk, which saved x30 below it.
  return static_cast<A64Function*>(code_cache->LookupFunction(
      *reinterpret_cast<const uint64_t*>(stackpoints[index].host_stack_ -
                                         StackLayout::THUNK_CALLER_RET_ADDR)));
}

// Where a return site in an already translated function continues, when the
// guest is unwinding to it past more than one frame, or 0. The caller decides
// that |target_address| is a return site. |pending_pops| is how many
// stackpoints the branch still pops after resolving, which the stack
// synchronization helper will not see.
static uint64_t ResolveLongjmp(ppc::PPCContext* guest_context,
                               uint32_t target_address, uint32_t pending_pops) {
  auto* processor = guest_context->processor;
  auto* backend = static_cast<A64Backend*>(processor->backend());
  auto* backend_context = backend->BackendContextForGuestContext(guest_context);
  if (backend_context->current_stackpoint_depth <= pending_pops) {
    return 0;
  }
  const uint32_t live_frames =
      backend_context->current_stackpoint_depth - pending_pops;
  const A64BackendStackpoint* stackpoints = backend_context->stackpoints;
  const uint32_t stack_pointer = static_cast<uint32_t>(guest_context->r[1]);
  const uint32_t sync_depth =
      FindStackpointSyncDepth(stackpoints, live_frames, stack_pointer);
  if (!sync_depth) {
    return 0;
  }
  // The target's code only fits the frame of the function it was translated
  // in. r1 alone can name the wrong frame: a callee entered at the stack
  // pointer longjmp restores records the same r1 as its caller runs at, and
  // XeFu's generated code keeps the x86 stack pointer in r1.
  for (uint32_t i = sync_depth; i-- > 0;) {
    // The frame longjmp returns to made a call, so it runs below the stack
    // pointer it was entered with.
    if (stackpoints[i].guest_stack_ <= stack_pointer) {
      continue;
    }
    auto* function = LookupFrameFunction(backend, stackpoints, i, live_frames);
    // Landing on a function's first instruction would skip its prolog.
    if (!function || function->address() == target_address) {
      continue;
    }
    // A function's range can hold unreachable instructions it has no code for.
    if (const uintptr_t host_address =
            function->MapGuestAddressToMachineCode(target_address)) {
      // Whether a title ever needs the synchronization (its cost is up to a
      // quarter of hot call-heavy guest functions).
      static std::atomic<uint32_t> reentries_logged{0};
      if (reentries_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        XELOGI(
            "A64Backend: longjmp re-entry into {:08X} (stackpoint depth {} -> "
            "{})",
            target_address, backend_context->current_stackpoint_depth, i + 1);
      }
      // The stack synchronization helper at the target restores this frame.
      backend_context->pending_stackpoint_sync_depth = i + 1;
      return host_address;
    }
  }
  return 0;
}

uint64_t ResolveFunction(void* raw_context, uint64_t target_address) {
  auto guest_context = reinterpret_cast<ppc::PPCContext*>(raw_context);
  auto thread_state = guest_context->thread_state;
  assert_not_zero(target_address);

  auto* processor = thread_state->processor();
  if (cvars::a64_enable_host_guest_stack_synchronization &&
      target_address <= 0xFFFFFFFFu) {
    auto* module_for_address =
        processor->LookupModule(static_cast<uint32_t>(target_address));
    auto* xexmod = dynamic_cast<XexModule*>(module_for_address);
    if (xexmod) {
      InfoCacheFlags* flags = xexmod->GetInstructionAddressFlags(
          static_cast<uint32_t>(target_address));
      if (flags && flags->is_return_site) {
        if (uint64_t host_address = ResolveLongjmp(
                guest_context, static_cast<uint32_t>(target_address), 0)) {
          return host_address;
        }
      }
    }
  }

  uint32_t address = static_cast<uint32_t>(target_address);
  auto fn = processor->ResolveCallTarget(guest_context, &address);
  if (!fn) {
    XELOGE("No guest code at {:08X} for a call", address);
    return 0;
  }

  auto guest_fn = static_cast<GuestFunction*>(fn);
  auto code = guest_fn->machine_code();
  if (!code) {
    return 0;
  }
  return reinterpret_cast<uint64_t>(code);
}

uint64_t PatchAndResolveDirectCall(void* raw_context, uint64_t target_address,
                                   uintptr_t call_site_rx) {
  auto guest_context = reinterpret_cast<ppc::PPCContext*>(raw_context);
  auto thread_state = guest_context->thread_state;
  assert_not_zero(target_address);

  auto* processor = thread_state->processor();
  if (cvars::a64_enable_host_guest_stack_synchronization &&
      target_address <= 0xFFFFFFFFu) {
    auto* module_for_address =
        processor->LookupModule(static_cast<uint32_t>(target_address));
    auto* xexmod = dynamic_cast<XexModule*>(module_for_address);
    if (xexmod) {
      InfoCacheFlags* flags = xexmod->GetInstructionAddressFlags(
          static_cast<uint32_t>(target_address));
      if (flags && flags->is_return_site) {
        if (uint64_t host_address = ResolveLongjmp(
                guest_context, static_cast<uint32_t>(target_address), 0)) {
          // Do not patch the direct-call site for a mid-body longjmp reentry.
          return host_address;
        }
      }
    }
  }

  const uint64_t sweep_count = processor->code_sweep_count();
  uint32_t address = static_cast<uint32_t>(target_address);
  auto fn = processor->ResolveCallTarget(guest_context, &address);
  if (!fn) {
    XELOGE("No guest code at {:08X} for a direct call", address);
    return 0;
  }

  auto guest_fn = static_cast<GuestFunction*>(fn);
  auto code = guest_fn->machine_code();
  if (!code) {
    return 0;
  }

  if (cvars::a64_direct_calls &&
      address == static_cast<uint32_t>(target_address)) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (processor->code_sweep_count() == sweep_count) {
      auto* backend = static_cast<A64Backend*>(processor->backend());
      if (auto* code_cache = backend->code_cache()) {
        code_cache->TryPatchDirectCallSite(address, call_site_rx, code);
      }
    }
  }
  return reinterpret_cast<uint64_t>(code);
}

uint64_t PatchAndResolveIndirectCallPic(void* raw_context,
                                        uint64_t target_address,
                                        uintptr_t gate_rx) {
  auto guest_context = reinterpret_cast<ppc::PPCContext*>(raw_context);
  auto thread_state = guest_context->thread_state;
  assert_not_zero(target_address);

  auto* processor = thread_state->processor();
  auto* backend = static_cast<A64Backend*>(processor->backend());
  auto* code_cache = backend ? backend->code_cache() : nullptr;

  if (cvars::a64_enable_host_guest_stack_synchronization &&
      target_address <= 0xFFFFFFFFu) {
    auto* module_for_address =
        processor->LookupModule(static_cast<uint32_t>(target_address));
    auto* xexmod = dynamic_cast<XexModule*>(module_for_address);
    if (xexmod) {
      InfoCacheFlags* flags = xexmod->GetInstructionAddressFlags(
          static_cast<uint32_t>(target_address));
      if (flags && flags->is_return_site) {
        if (uint64_t host_address = ResolveLongjmp(
                guest_context, static_cast<uint32_t>(target_address), 0)) {
          // Do not patch a PIC site for a mid-body longjmp reentry.
          return host_address;
        }
      }
    }
  }

  const uint32_t requested_address = static_cast<uint32_t>(target_address);
  if (processor->dynamic_code_enabled() && code_cache &&
      !code_cache->HasIndirectionSlot(requested_address)) {
    code_cache->FallbackIndirectCallPicSite(gate_rx);
    const uint64_t dynamic_host =
        ResolveDynamicCall(raw_context, target_address);
    if (auto* bctx = backend->BackendContextForGuestContext(raw_context)) {
      bctx->dynamic_target_in_body = 0;
    }
    return dynamic_host;
  }

  const uint64_t sweep_count = processor->code_sweep_count();
  uint32_t address = requested_address;
  auto fn = processor->ResolveCallTarget(guest_context, &address);
  if (!fn) {
    XELOGE("No guest code at {:08X} for an indirect call PIC", address);
    return 0;
  }

  auto guest_fn = static_cast<GuestFunction*>(fn);
  auto code = guest_fn->machine_code();
  if (!code) {
    return 0;
  }

  if (cvars::a64_indirect_call_pic && code_cache) {
    if (address != requested_address) {
      code_cache->FallbackIndirectCallPicSite(gate_rx);
    } else {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if (processor->code_sweep_count() == sweep_count) {
        code_cache->TryPatchIndirectCallPicSite(gate_rx, address, code);
      }
    }
  }
  return reinterpret_cast<uint64_t>(code);
}

uint64_t ResolveFunctionWithoutStackSkewSkip(void* raw_context,
                                             uint64_t target_address) {
  auto* guest_context = reinterpret_cast<ppc::PPCContext*>(raw_context);
  if (!guest_context || !guest_context->processor) {
    return 0;
  }
  auto* processor = guest_context->processor;
  auto* backend = static_cast<A64Backend*>(processor->backend());
  const uint32_t address = static_cast<uint32_t>(target_address);

  std::lock_guard<std::mutex> reemit_lock(backend->stack_skew_reemit_mutex());

  Function* fn = processor->QueryFunction(address);
  if (backend->IsStackSkewSkipForbidden(address) && fn && fn->is_guest()) {
    auto* a64_fn = static_cast<A64Function*>(fn);
    if (a64_fn->forbid_stack_skew_skip()) {
      if (uint8_t* code = a64_fn->machine_code()) {
        return reinterpret_cast<uint64_t>(code);
      }
    }
  }

  backend->MarkForbidStackSkewSkip(address);

  if (!fn || !fn->is_guest()) {
    fn = processor->ResolveFunction(address);
    if (!fn || !fn->is_guest()) {
      return 0;
    }
    auto* a64_fn = static_cast<A64Function*>(fn);
    if (a64_fn->forbid_stack_skew_skip()) {
      return reinterpret_cast<uint64_t>(a64_fn->machine_code());
    }
  }

  auto* a64_fn = static_cast<A64Function*>(fn);
  a64_fn->set_forbid_stack_skew_skip(true);

  // Revert any patched direct call sites / dynamic call cache entries pointing
  // to the guarded code so callers route to the unguarded re-emit once
  // BackpatchDirectCallSites runs inside A64Assembler::Assemble.
  backend->processor()->BumpCodeSweepCount();
  backend->InvalidateDynamicCalls(address, address);

  Module* module = a64_fn->module();
  if (dynamic_cast<TestModule*>(module)) {
    module->ForgetSymbol(address);
    processor->RemoveFunctionByAddress(address);
    Function* recompiled = processor->ResolveFunction(address);
    if (!recompiled || !recompiled->is_guest()) {
      return 0;
    }
    return reinterpret_cast<uint64_t>(
        static_cast<A64Function*>(recompiled)->machine_code());
  }

  if (!processor->frontend()->DefineFunction(a64_fn, 0)) {
    XELOGE("A64Backend: failed to re-emit {:08X} without stack skew skip",
           address);
    return 0;
  }
  return reinterpret_cast<uint64_t>(a64_fn->machine_code());
}

// Where a dynamic code branch to kHostReturnAddress continues, or 0. Guest code
// can divert its return and branch to the saved address from deeper frames, as
// XeFu's trap handler does, so the branch returns to host code from the
// innermost frame host code entered. That can be the frame a tail branch is
// about to pop, which returning pops anyway.
static uint64_t ResolveHostReturn(ppc::PPCContext* guest_context) {
  auto* backend = static_cast<A64Backend*>(guest_context->processor->backend());
  auto* backend_context = backend->BackendContextForGuestContext(guest_context);
  const uint32_t depth = backend_context->current_stackpoint_depth;
  for (uint32_t i = depth; i-- > 0;) {
    const uint64_t frame = backend_context->stackpoints[i].host_stack_;
    // A tail call passes the address on to the function taking the frame.
    if (*reinterpret_cast<const uint32_t*>(
            frame + StackLayout::GUEST_RET_ADDR) != kHostReturnAddress) {
      continue;
    }
    auto* function =
        LookupFrameFunction(backend, backend_context->stackpoints, i, depth);
    if (!function) {
      return 0;
    }
    backend_context->host_return_stackpoint_depth = i;
    backend_context->host_return_stack = frame + function->stack_size();
    backend_context->host_return_address =
        *reinterpret_cast<const uint64_t*>(frame + StackLayout::HOST_RET_ADDR);
    return reinterpret_cast<uint64_t>(backend->return_to_host_helper());
  }
  return 0;
}

static uint32_t DynamicCallCacheIndex(uint32_t guest_address) {
  return ((guest_address >> 2) ^ (guest_address >> 14)) &
         (kA64DynamicCallCacheSize - 1);
}

// The thread's dynamic call cache, allocated by the first resolve that has
// something to keep. Published filled under the global critical region that
// InvalidateDynamicCalls walks backend_contexts_ with.
static A64DynamicCallCacheEntry* EnsureDynamicCallCache(
    A64BackendContext* backend_context) {
  if (!backend_context->dynamic_call_cache) {
    auto cache = new A64DynamicCallCacheEntry[kA64DynamicCallCacheSize];
    for (uint32_t i = 0; i < kA64DynamicCallCacheSize; ++i) {
      cache[i] = {UINT32_MAX, kA64DynamicCallAny, 0, 0};
    }
    auto global_lock = xe::global_critical_region::Acquire();
    backend_context->dynamic_call_cache = cache;
  }
  return backend_context->dynamic_call_cache;
}

// Keeps what FindLiveReturn matched for the dynamic return site helper:
// |host_address| is the code |guest_address| continues at in the function
// that called from it. A matched return address proves the address follows a
// call, so an entry of another kind becomes a return site's.
static void RecordLiveReturn(A64BackendContext* backend_context,
                             uint32_t guest_address, uint64_t host_address) {
  auto& entry = EnsureDynamicCallCache(
      backend_context)[DynamicCallCacheIndex(guest_address)];
  if (entry.guest_address != guest_address) {
    // No function is known at the address yet. The lookups take a zero
    // address as a miss.
    entry.host_address = 0;
    entry.guest_address = guest_address;
  }
  entry.kind = kA64DynamicCallReturnSite;
  entry.return_host_address = host_address;
}

// The host address in a live frame that a dynamic code branch to the
// instruction after its call returns to, or 0. The branch returns there however
// many frames it skips or bytes the callee popped. The stack synchronization
// helper at the target restores the calling frame recorded here.
// |pending_pops| is how many stackpoints the branch still pops after resolving.
static uint64_t FindLiveReturn(ppc::PPCContext* guest_context,
                               uint32_t target_address, uint32_t pending_pops) {
  auto* backend = static_cast<A64Backend*>(guest_context->processor->backend());
  auto* backend_context = backend->BackendContextForGuestContext(guest_context);
  const uint32_t depth = backend_context->current_stackpoint_depth;
  const uint32_t live_frames = depth > pending_pops ? depth - pending_pops : 0;
  const uint32_t stack_pointer = static_cast<uint32_t>(guest_context->r[1]);
  // A live frame matches only once the guest stack is back at or above its call
  // point, which a nested call never reaches. The difference is what the callee
  // popped from the caller's own frame, so the smallest one is the frame
  // returned to, which a recursive caller can have several of.
  uint32_t found_index = 0;
  uint32_t found_popped = UINT32_MAX;
  uint64_t found_host_address = 0;
  // Index 0 was entered from host code, which has no frame to return into.
  for (uint32_t i = live_frames; i-- > 1;) {
    const A64BackendStackpoint& stackpoint = backend_context->stackpoints[i];
    if (stackpoint.guest_return_address_ != target_address ||
        stackpoint.guest_stack_ > stack_pointer ||
        stack_pointer - stackpoint.guest_stack_ >= found_popped) {
      continue;
    }
    // The host call that entered the frame returns to the translated target.
    const uint64_t host_return = *reinterpret_cast<const uint64_t*>(
        stackpoint.host_stack_ + StackLayout::HOST_RET_ADDR);
    auto function = backend->code_cache()->LookupFunction(host_return);
    if (!function ||
        function->MapGuestAddressToMachineCode(target_address) != host_return) {
      continue;
    }
    found_index = i;
    found_popped = stack_pointer - stackpoint.guest_stack_;
    found_host_address = host_return;
    if (!found_popped) {
      break;
    }
  }
  if (found_host_address) {
    // The helper restores stackpoints[depth - 1], so this names the calling
    // frame, whose record is the host stack it called with because a64 records
    // one after the prolog allocation.
    backend_context->pending_stackpoint_sync_depth = found_index;
    RecordLiveReturn(backend_context, target_address, found_host_address);
  }
  return found_host_address;
}

// Where a dynamic code branch to the instruction after a call continues in
// translated code, or 0. While the frame of that call is live, the branch
// returns into it. Once the call has returned, as for setjmp, the guest stack
// decides how far to unwind. |pending_pops| is as for FindLiveReturn and
// |out_is_return_site| tells the caller whether the target follows a call.
static uint64_t ResolveDynamicReturn(ppc::PPCContext* guest_context,
                                     uint32_t target_address,
                                     uint32_t pending_pops,
                                     bool* out_is_return_site) {
  *out_is_return_site = false;
  if (!cvars::a64_enable_host_guest_stack_synchronization) {
    return 0;
  }
  if (target_address == kHostReturnAddress) {
    return ResolveHostReturn(guest_context);
  }
  if (uint64_t host_address =
          FindLiveReturn(guest_context, target_address, pending_pops)) {
    // Matching a recorded return address proves the target follows a call.
    *out_is_return_site = true;
    return host_address;
  }
  auto* processor = guest_context->processor;

  // Dynamic code has no instruction flags, so recognize the call before it.
  if (target_address < 4) {
    return 0;
  }
  auto module = processor->LookupModule(target_address - 4);
  if (!module) {
    return 0;
  }
  const uint32_t previous =
      xe::load_and_swap<uint32_t>(module->TranslateCode(target_address - 4));
  const bool is_return_site = ((previous & 0xFC000001) == 0x48000001) ||
                              ((previous & 0xFC000001) == 0x40000001) ||
                              ((previous & 0xFC0007FF) == 0x4C000421) ||
                              ((previous & 0xFC0007FF) == 0x4C000021);
  *out_is_return_site = is_return_site;
  if (!is_return_site) {
    return 0;
  }
  return ResolveLongjmp(guest_context, target_address, pending_pops);
}

// Resolves a target without an indirection slot and caches it per thread. A
// direct bl is never a return and skips the return site checks.
static uint64_t ResolveDynamicFunction(void* raw_context,
                                       uint64_t target_address,
                                       uint32_t pending_pops,
                                       bool direct = false) {
  auto guest_context = reinterpret_cast<ppc::PPCContext*>(raw_context);
  bool is_return_site = false;
  if (!direct) {
    if (uint64_t return_address = ResolveDynamicReturn(
            guest_context, static_cast<uint32_t>(target_address), pending_pops,
            &is_return_site)) {
      static_cast<A64Backend*>(guest_context->processor->backend())
          ->BackendContextForGuestContext(raw_context)
          ->dynamic_target_in_body = 1;
      return return_address;
    }
  }
  const uint64_t sweep_count = guest_context->processor->code_sweep_count();
  uint32_t address = static_cast<uint32_t>(target_address);
  auto function =
      guest_context->processor->ResolveCallTarget(guest_context, &address);
  if (!function) {
    XELOGE("No guest code at {:08X} for a dynamic call", address);
    return 0;
  }
  const uint64_t host_address = reinterpret_cast<uint64_t>(
      static_cast<A64Function*>(function)->machine_code());
  // A redirect isn't cached, since the checks above were for the original
  // target.
  if (address != static_cast<uint32_t>(target_address)) {
    return host_address;
  }
  auto backend = static_cast<A64Backend*>(guest_context->processor->backend());
  auto bctx = backend->BackendContextForGuestContext(raw_context);
  // An unwind lands at an address only valid for the frame it found and is
  // never cached as the target. A return site's entry has a branch look for a
  // live frame first.
  auto& entry = EnsureDynamicCallCache(bctx)[DynamicCallCacheIndex(
      static_cast<uint32_t>(target_address))];
  if (entry.guest_address != static_cast<uint32_t>(target_address)) {
    entry.return_host_address = 0;
  }
  entry.host_address = host_address;
  entry.kind = direct           ? kA64DynamicCallDirectOnly
               : is_return_site ? kA64DynamicCallReturnSite
                                : kA64DynamicCallAny;
  entry.guest_address = static_cast<uint32_t>(target_address);
  // A sweep since the resolve began may have dropped the function before the
  // entry was there for it to clear. The fence pairs with the sweep's count
  // bump before it clears entries.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (guest_context->processor->code_sweep_count() != sweep_count) {
    entry.host_address = 0;
    entry.return_host_address = 0;
    entry.guest_address = UINT32_MAX;
  }
  return host_address;
}

uint64_t ResolveDynamicCall(void* raw_context, uint64_t target_address) {
  return ResolveDynamicFunction(raw_context, target_address, 0);
}

uint64_t ResolveDirectDynamicCall(void* raw_context, uint64_t target_address) {
  return ResolveDynamicFunction(raw_context, target_address, 0, true);
}

// A tail branch pops the current function's stackpoint after resolving.
uint64_t ResolveDynamicTailCall(void* raw_context, uint64_t target_address) {
  return ResolveDynamicFunction(raw_context, target_address, 1);
}

// Whether ResolveLongjmp could land a branch inside a function body, which
// takes the top two live frames being below r1.
static bool MayResolveLongjmp(ppc::PPCContext* guest_context,
                              uint32_t pending_pops) {
  auto bctx = static_cast<A64Backend*>(guest_context->processor->backend())
                  ->BackendContextForGuestContext(guest_context);
  const uint32_t depth = bctx->current_stackpoint_depth;
  if (depth < pending_pops + 3) {
    return false;
  }
  const uint32_t top = depth - pending_pops - 1;
  const uint32_t stack_pointer = static_cast<uint32_t>(guest_context->r[1]);
  return stack_pointer > bctx->stackpoints[top].guest_stack_ &&
         stack_pointer > bctx->stackpoints[top - 1].guest_stack_;
}

// A branch to a return site with a cached function takes the function unless
// a live frame returns there or a longjmp could land in a body, which the full
// resolve handles.
static uint64_t ResolveCachedReturnSite(void* raw_context,
                                        uint64_t target_address,
                                        uint32_t pending_pops) {
  auto guest_context = reinterpret_cast<ppc::PPCContext*>(raw_context);
  auto bctx = static_cast<A64Backend*>(guest_context->processor->backend())
                  ->BackendContextForGuestContext(raw_context);
  const uint32_t target = static_cast<uint32_t>(target_address);
  if (uint64_t host_address =
          FindLiveReturn(guest_context, target, pending_pops)) {
    bctx->dynamic_target_in_body = 1;
    return host_address;
  }
  // Read once, as another thread can invalidate the entry meanwhile.
  const auto& entry = bctx->dynamic_call_cache[DynamicCallCacheIndex(target)];
  const uint64_t cached_address = entry.host_address;
  if (MayResolveLongjmp(guest_context, pending_pops) ||
      entry.guest_address != target ||
      entry.kind != kA64DynamicCallReturnSite || !cached_address) {
    return ResolveDynamicFunction(raw_context, target_address, pending_pops);
  }
  return cached_address;
}

uint64_t ResolveCachedReturnSiteCall(void* raw_context,
                                     uint64_t target_address) {
  return ResolveCachedReturnSite(raw_context, target_address, 0);
}

uint64_t ResolveCachedReturnSiteTail(void* raw_context,
                                     uint64_t target_address) {
  return ResolveCachedReturnSite(raw_context, target_address, 1);
}

// ==========================================================================
// A64Backend
// ==========================================================================

// ARM64 guest trampoline template.
// Loads proc, userdata1, userdata2 into x0-x2, then jumps to guest_to_host
// thunk via x9.  Each 64-bit immediate uses movz + 3x movk (16 bytes).
// Total: 4 registers × 16 bytes + 4 bytes (br x9) = 68 bytes.
//
// Template layout (offsets where 64-bit immediates are patched):
//   +0x00: movz x0, #imm16; movk x0, ..., lsl 16/32/48  -> proc
//   +0x10: movz x1, #imm16; movk x1, ..., lsl 16/32/48  -> userdata1
//   +0x20: movz x2, #imm16; movk x2, ..., lsl 16/32/48  -> userdata2
//   +0x30: movz x9, #imm16; movk x9, ..., lsl 16/32/48  -> g2h thunk
//   +0x40: br x9
//
// ARM64 encoding helpers:
//   movz xN, #imm16          = 0xD2800000 | (imm16 << 5) | N
//   movk xN, #imm16, lsl #S  = 0xF2800000 | (hw << 21) | (imm16 << 5) | N
//     where hw = S/16 (0,1,2,3)
static void EncodeMovImm64(uint32_t* out, uint32_t reg, uint64_t imm) {
  out[0] = 0xD2800000 | (static_cast<uint32_t>(imm & 0xFFFF) << 5) | reg;
  out[1] =
      0xF2A00000 | (static_cast<uint32_t>((imm >> 16) & 0xFFFF) << 5) | reg;
  out[2] =
      0xF2C00000 | (static_cast<uint32_t>((imm >> 32) & 0xFFFF) << 5) | reg;
  out[3] =
      0xF2E00000 | (static_cast<uint32_t>((imm >> 48) & 0xFFFF) << 5) | reg;
}

static constexpr size_t kGuestTrampolineSize = 68;  // 17 instructions × 4
static constexpr uint32_t kTrampolineOffsetProc = 0x00;
static constexpr uint32_t kTrampolineOffsetArg1 = 0x10;
static constexpr uint32_t kTrampolineOffsetArg2 = 0x20;
static constexpr uint32_t kTrampolineOffsetThunk = 0x30;

static void BuildGuestTrampoline(uint8_t* buf, void* proc, void* userdata1,
                                 void* userdata2, void* g2h_thunk) {
  auto* code = reinterpret_cast<uint32_t*>(buf);
  // x0 = proc (target function for guest-to-host thunk)
  EncodeMovImm64(&code[0], 0, reinterpret_cast<uint64_t>(proc));
  // x1 = userdata1
  EncodeMovImm64(&code[4], 1, reinterpret_cast<uint64_t>(userdata1));
  // x2 = userdata2
  EncodeMovImm64(&code[8], 2, reinterpret_cast<uint64_t>(userdata2));
  // x9 = guest_to_host_thunk
  EncodeMovImm64(&code[12], 9, reinterpret_cast<uint64_t>(g2h_thunk));
  // br x9
  code[16] = 0xD61F0120;  // br x9
}

A64Backend::A64Backend() {
  code_cache_ = A64CodeCache::Create();

  const size_t trampoline_total_size =
      xe::round_up(kGuestTrampolineSize * MAX_GUEST_TRAMPOLINES,
                   memory::allocation_granularity());
  guest_trampoline_mapping_size_ = trampoline_total_size;

  const bool wx_preferred = memory::IsWritableExecutableMemoryPreferred();
  void* exec_buf = nullptr;
  void* write_buf = nullptr;

  if (!wx_preferred) {
    guest_trampoline_mapping_name_ =
        fmt::format("xenia_trampolines_{}", Clock::QueryHostTickCount());
    guest_trampoline_mapping_ = memory::CreateFileMappingHandle(
        guest_trampoline_mapping_name_, trampoline_total_size,
        memory::PageAccess::kExecuteReadWrite, false);
    if (guest_trampoline_mapping_ != memory::kFileMappingHandleInvalid) {
#if !XE_PLATFORM_MAC
      if (A64CodeCache::execute_address_high() == 0) {
        for (uint32_t base_address = 0x10000; base_address < 0x80000000;
             base_address += 65536) {
          exec_buf = memory::MapFileView(
              guest_trampoline_mapping_,
              reinterpret_cast<void*>(static_cast<uintptr_t>(base_address)),
              trampoline_total_size, memory::PageAccess::kExecuteReadOnly, 0);
          if (exec_buf) {
            break;
          }
        }
      }
#endif
      if (!exec_buf) {
        exec_buf = memory::MapFileView(
            guest_trampoline_mapping_, nullptr, trampoline_total_size,
            memory::PageAccess::kExecuteReadOnly, 0);
      }
      if (exec_buf) {
        write_buf = memory::MapFileView(guest_trampoline_mapping_, nullptr,
                                        trampoline_total_size,
                                        memory::PageAccess::kReadWrite, 0);
      }
      if (!exec_buf || !write_buf) {
        if (write_buf) {
          memory::UnmapFileView(guest_trampoline_mapping_, write_buf,
                                trampoline_total_size);
        }
        if (exec_buf) {
          memory::UnmapFileView(guest_trampoline_mapping_, exec_buf,
                                trampoline_total_size);
        }
        memory::CloseFileMappingHandle(guest_trampoline_mapping_,
                                       guest_trampoline_mapping_name_);
        guest_trampoline_mapping_ = memory::kFileMappingHandleInvalid;
        exec_buf = nullptr;
        write_buf = nullptr;
      }
    }
  }

  if (!exec_buf) {
    // Prefer a sub-2GB slot so fast indirection (rel32) is usable; fall back
    // to an OS-chosen address if none is available. macOS rejects fixed
    // PROT_EXEC mappings in this range, so skip the scan entirely there.
#if !XE_PLATFORM_MAC
    for (uint32_t base_address = 0x10000; base_address < 0x80000000;
         base_address += 65536) {
      exec_buf = memory::AllocFixed(
          reinterpret_cast<void*>(static_cast<uintptr_t>(base_address)),
          trampoline_total_size, xe::memory::AllocationType::kReserveCommit,
          xe::memory::PageAccess::kExecuteReadWrite);
      if (exec_buf) {
        break;
      }
    }
#endif
    if (!exec_buf) {
      exec_buf = memory::AllocFixed(nullptr, trampoline_total_size,
                                    xe::memory::AllocationType::kReserveCommit,
                                    xe::memory::PageAccess::kExecuteReadWrite);
    }
    write_buf = exec_buf;
  }

  xenia_assert(exec_buf && write_buf);
  guest_trampoline_execute_memory_ = reinterpret_cast<uint8_t*>(exec_buf);
  guest_trampoline_write_memory_ = reinterpret_cast<uint8_t*>(write_buf);
  guest_trampolines_sub4gb_ =
      reinterpret_cast<uintptr_t>(exec_buf) < 0x100000000ull;
  guest_trampoline_address_bitmap_.Resize(MAX_GUEST_TRAMPOLINES);
}

A64Backend::~A64Backend() {
  ExceptionHandler::Uninstall(&ExceptionCallbackThunk, this);
  // gone if Memory was torn down first
  if (auto mmio_handler = MMIOHandler::global_handler()) {
    mmio_handler->SetReservedStoreFaultCallback(nullptr, nullptr, nullptr);
  }
  if (guest_trampoline_mapping_ != memory::kFileMappingHandleInvalid) {
    if (guest_trampoline_write_memory_ &&
        guest_trampoline_write_memory_ != guest_trampoline_execute_memory_) {
      memory::UnmapFileView(guest_trampoline_mapping_,
                            guest_trampoline_write_memory_,
                            guest_trampoline_mapping_size_);
    }
    if (guest_trampoline_execute_memory_) {
      memory::UnmapFileView(guest_trampoline_mapping_,
                            guest_trampoline_execute_memory_,
                            guest_trampoline_mapping_size_);
    }
    memory::CloseFileMappingHandle(guest_trampoline_mapping_,
                                   guest_trampoline_mapping_name_);
    guest_trampoline_mapping_ = memory::kFileMappingHandleInvalid;
    guest_trampoline_execute_memory_ = nullptr;
    guest_trampoline_write_memory_ = nullptr;
  } else if (guest_trampoline_execute_memory_) {
    memory::DeallocFixed(guest_trampoline_execute_memory_,
                         guest_trampoline_mapping_size_,
                         memory::DeallocationType::kRelease);
    guest_trampoline_execute_memory_ = nullptr;
    guest_trampoline_write_memory_ = nullptr;
  }
}

static void ForwardMMIOAccessForRecording(void* context, void* hostaddr) {
  reinterpret_cast<A64Backend*>(context)
      ->RecordMMIOExceptionForGuestInstruction(hostaddr);
}

bool A64Backend::Initialize(Processor* processor) {
  if (!Backend::Initialize(processor)) {
    return false;
  }

#if defined(__ANDROID__)
  {
    char inline_sync_prop[PROP_VALUE_MAX] = {};
    if (__system_property_get("debug.xendroid.inline_hle_sync",
                              inline_sync_prop) > 0) {
      if (std::strcmp(inline_sync_prop, "0") == 0 ||
          std::strcmp(inline_sync_prop, "false") == 0) {
        cvars::a64_inline_hle_sync = false;
        XELOGI("debug.xendroid.inline_hle_sync: a64_inline_hle_sync = false");
      } else if (std::strcmp(inline_sync_prop, "1") == 0 ||
                 std::strcmp(inline_sync_prop, "true") == 0) {
        cvars::a64_inline_hle_sync = true;
        XELOGI("debug.xendroid.inline_hle_sync: a64_inline_hle_sync = true");
      }
    }
    auto apply_strict_bool_prop = [](const char* prop_name, bool& target,
                                     const char* cvar_name) {
      char prop_val[PROP_VALUE_MAX] = {};
      if (__system_property_get(prop_name, prop_val) > 0) {
        bool parsed = false;
        if (xe::memory::ParseStrictBoolProp(prop_val, &parsed)) {
          target = parsed;
          XELOGI("{}: {} = {}", prop_name, cvar_name,
                 parsed ? "true" : "false");
        }
      }
    };
    apply_strict_bool_prop("debug.xendroid.a64_indirect_call_pic",
                           cvars::a64_indirect_call_pic,
                           "a64_indirect_call_pic");
    apply_strict_bool_prop("debug.xendroid.a64_align_hot_code",
                           cvars::a64_align_hot_code, "a64_align_hot_code");
    apply_strict_bool_prop("debug.xendroid.a64_lrcpc_tso",
                           cvars::a64_lrcpc_tso, "a64_lrcpc_tso");
    apply_strict_bool_prop("debug.xendroid.a64_low_addr_skew",
                           cvars::a64_skip_low_addr_skew_fixup,
                           "a64_skip_low_addr_skew_fixup");
    apply_strict_bool_prop("debug.xendroid.a64_dyn_ret_helper",
                           cvars::a64_dynamic_return_site_helper,
                           "a64_dynamic_return_site_helper");
    apply_strict_bool_prop("debug.xendroid.a64_tail_no_sp",
                           cvars::a64_tail_branch_no_stackpoint,
                           "a64_tail_branch_no_stackpoint");
  }
#endif

  // Fast indirection is only viable if trampolines made it under 4GB.
  code_cache_->set_allow_fast_indirection(guest_trampolines_sub4gb_);
  if (!code_cache_->Initialize()) {
    XELOGE("A64Backend: Failed to initialize code cache");
    return false;
  }

  // Expose the code cache to the base Backend class.
  Backend::code_cache_ = code_cache_.get();

  // Set up machine info for the register allocator.
  machine_info_.supports_extended_load_store = true;
  // GPR set: x22-x28 (callee-saved) + x5-x13 (call-aware volatile GPRs).
  // x19=backend ctx, x20=context, x21=membase; x0-x4 and x14-x17 stay scratch.
  auto& gpr_set = machine_info_.register_sets[0];
  gpr_set.id = 0;
  std::strcpy(gpr_set.name, "gpr");
  gpr_set.types = MachineInfo::RegisterSet::INT_TYPES;
  gpr_set.count = A64Emitter::GPR_COUNT;
  gpr_set.volatile_mask = A64Emitter::kVolatileGprMask;
  // VEC set: v4-v15, v16-v31 (28 registers, v0-v3 scratch)
  auto& vec_set = machine_info_.register_sets[1];
  vec_set.id = 1;
  std::strcpy(vec_set.name, "vec");
  vec_set.types = MachineInfo::RegisterSet::FLOAT_TYPES |
                  MachineInfo::RegisterSet::VEC_TYPES;
  vec_set.count = A64Emitter::VEC_COUNT;

  // Generate thunks using ARM64 assembler.
  XbyakA64Allocator allocator;
  A64HelperEmitter thunk_emitter(this, &allocator);

  // First, at offset 0 of the code cache, so that an encoded slot of 0 names
  // it: the table reads zero where nothing wrote a slot, as for code the guest
  // writes at run time, which no module commits a range for.
  resolve_function_thunk_ = thunk_emitter.EmitResolveFunctionThunk();
  patch_direct_call_thunk_ = thunk_emitter.EmitPatchDirectCallThunk();
  patch_indirect_call_pic_thunk_ =
      thunk_emitter.EmitPatchIndirectCallPicThunk();
  reemit_without_stack_skew_thunk_ =
      thunk_emitter.EmitReemitWithoutStackSkewThunk();
  void* g2h_post_call_full = nullptr;
  void* g2h_post_call_novec = nullptr;
  host_to_guest_thunk_ =
      thunk_emitter.EmitHostToGuestThunk(&host_to_guest_post_blr_);
  guest_to_host_thunk_ =
      thunk_emitter.EmitGuestToHostThunk(&g2h_post_call_full);
  guest_to_host_thunk_no_vec_ =
      thunk_emitter.EmitGuestToHostThunkNoVec(&g2h_post_call_novec);
  host_to_guest_resume_thunk_ = thunk_emitter.EmitHostToGuestResumeThunk(
      g2h_post_call_full, g2h_post_call_novec);

  if (!host_to_guest_thunk_ || !host_to_guest_resume_thunk_ ||
      !guest_to_host_thunk_ || !guest_to_host_thunk_no_vec_ ||
      !resolve_function_thunk_ || !patch_direct_call_thunk_ ||
      !patch_indirect_call_pic_thunk_ || !reemit_without_stack_skew_thunk_) {
    XELOGE("A64Backend: Failed to generate thunks");
    return false;
  }

  if (cvars::a64_enable_host_guest_stack_synchronization) {
    synchronize_guest_and_host_stack_helper_ =
        thunk_emitter.EmitGuestAndHostSynchronizeStackHelper();
    return_to_host_helper_ = thunk_emitter.EmitReturnToHostHelper();
    dynamic_return_site_helper_ = thunk_emitter.EmitDynamicReturnSiteHelper();
  }

  // Wire up reservation helpers used by RESERVED_LOAD/STORE codegen.
  try_acquire_reservation_helper_ =
      thunk_emitter.EmitTryAcquireReservationHelper();
  reserved_store_32_helper = thunk_emitter.EmitReservedStoreHelper(
      false, reserved_store_fault_sites_[0]);
  reserved_store_64_helper = thunk_emitter.EmitReservedStoreHelper(
      true, reserved_store_fault_sites_[1]);
  reserved_store_32_thunk_ =
      thunk_emitter.EmitReservedStoreThunk(reserved_store_32_helper);
  reserved_store_64_thunk_ =
      thunk_emitter.EmitReservedStoreThunk(reserved_store_64_helper);
  if (!try_acquire_reservation_helper_ || !reserved_store_32_helper ||
      !reserved_store_64_helper || !reserved_store_32_thunk_ ||
      !reserved_store_64_thunk_) {
    XELOGE("A64Backend: Failed to generate the reservation helpers");
    return false;
  }
  vrsqrtefp_scalar_helper_ =
      thunk_emitter.EmitVRsqrtefpHelper(&vrsqrtefp_vector_helper_);
  frsqrte_helper_ = thunk_emitter.EmitFrsqrteHelper();
  if (!vrsqrtefp_scalar_helper_ || !vrsqrtefp_vector_helper_ ||
      !frsqrte_helper_) {
    XELOGE("A64Backend: Failed to generate the rsqrte helpers");
    return false;
  }

  // Set the indirection table default to point at the resolve thunk.
  // Use 64-bit encoding: the resolve thunk address is encoded as a rel32
  // offset if it lands inside the code cache, or as a tagged external-table
  // index otherwise.
  static_cast<A64CodeCache*>(code_cache_.get())
      ->set_indirection_default_64(
          reinterpret_cast<uint64_t>(resolve_function_thunk_));
  // A slot nothing wrote reads 0, which has to name the resolve thunk.
  if (code_cache_->encoded_indirection() &&
      reinterpret_cast<uint64_t>(resolve_function_thunk_) !=
          code_cache_->execute_base_address()) {
    XELOGE(
        "A64Backend: the resolve thunk is not at the start of the code cache, "
        "calls to code with no module would jump astray");
  }

  // Commit the indirection table range used by guest trampolines.
  code_cache_->CommitExecutableRange(GUEST_TRAMPOLINE_BASE,
                                     GUEST_TRAMPOLINE_END);

  // Commit special indirection ranges (force return address, etc.).
  code_cache_->CommitExecutableRange(0x9FFF0000, 0x9FFFFFFF);

  // Register exception handler for MMIO access from JIT code.
  ExceptionHandler::Install(ExceptionCallbackThunk, this);
  if (auto mmio_handler = MMIOHandler::global_handler()) {
    mmio_handler->SetReservedStoreFaultCallback(
        ReleaseFaultingReservedStore, this, IsReservedStoreFaultPc);
  }

  // Lets the memory system tell us which guest instructions faulted on MMIO,
  // so they get recompiled into a direct call instead of taking the signal
  // handler on every access.
  if (cvars::record_mmio_access_exceptions) {
    processor->memory()->SetMMIOExceptionRecordingCallback(
        ForwardMMIOAccessForRecording, this);
  }

  return true;
}

void A64Backend::CommitExecutableRange(uint32_t guest_low,
                                       uint32_t guest_high) {
  code_cache_->CommitExecutableRange(guest_low, guest_high);
}

bool A64Backend::IsStackSkewSkipForbidden(uint32_t guest_address) const {
  std::lock_guard<std::mutex> lock(stack_skew_forbid_mutex_);
  return forbid_stack_skew_skip_addresses_.count(guest_address) != 0;
}

void A64Backend::MarkForbidStackSkewSkip(uint32_t guest_address) {
  std::lock_guard<std::mutex> lock(stack_skew_forbid_mutex_);
  forbid_stack_skew_skip_addresses_.insert(guest_address);
}

std::unique_ptr<Assembler> A64Backend::CreateAssembler() {
  return std::make_unique<A64Assembler>(this);
}

std::unique_ptr<GuestFunction> A64Backend::CreateGuestFunction(
    Module* module, uint32_t address) {
  return std::make_unique<A64Function>(module, address);
}

uint64_t A64Backend::CalculateNextHostInstruction(ThreadDebugInfo* thread_info,
                                                  uint64_t current_pc) {
  // ARM64 instructions are fixed 4 bytes.
  return current_pc + 4;
}

// ARM64 BRK #0 encoding (4 bytes, fixed-width instruction).
static constexpr uint32_t kArm64Brk0 = 0xD4200000;

void A64Backend::InstallBreakpoint(Breakpoint* breakpoint) {
  breakpoint->ForEachHostAddress([this, breakpoint](uint64_t host_address) {
    uint32_t* rw_slot =
        code_cache_
            ? code_cache_->WriteSlotForExecuteAddress(
                  static_cast<uintptr_t>(host_address))
            : nullptr;
    if (!rw_slot) {
      XELOGE(
          "A64Backend: cannot install breakpoint at 0x{:016X} (no RW slot)",
          host_address);
      return;
    }
    auto original_bytes = xe::load<uint32_t>(rw_slot);
    assert_true(original_bytes != kArm64Brk0);
    if (PatchA64InstructionAtomic(rw_slot, kArm64Brk0)) {
      code_cache_->FlushPatchedInstruction(
          rw_slot, reinterpret_cast<void*>(host_address));
      breakpoint->backend_data().emplace_back(host_address, original_bytes);
    }
  });
}

void A64Backend::InstallBreakpoint(Breakpoint* breakpoint, Function* fn) {
  assert_true(breakpoint->address_type() == Breakpoint::AddressType::kGuest);
  assert_true(fn->is_guest());
  auto guest_function = reinterpret_cast<cpu::GuestFunction*>(fn);
  auto host_address =
      guest_function->MapGuestAddressToMachineCode(breakpoint->guest_address());
  if (!host_address) {
    assert_always();
    return;
  }

  uint32_t* rw_slot =
      code_cache_
          ? code_cache_->WriteSlotForExecuteAddress(
                static_cast<uintptr_t>(host_address))
          : nullptr;
  if (!rw_slot) {
    XELOGE("A64Backend: cannot install breakpoint at 0x{:016X} (no RW slot)",
           host_address);
    return;
  }
  auto original_bytes = xe::load<uint32_t>(rw_slot);
  assert_true(original_bytes != kArm64Brk0);
  if (PatchA64InstructionAtomic(rw_slot, kArm64Brk0)) {
    code_cache_->FlushPatchedInstruction(
        rw_slot, reinterpret_cast<void*>(host_address));
    breakpoint->backend_data().emplace_back(host_address, original_bytes);
  }
}

void A64Backend::UninstallBreakpoint(Breakpoint* breakpoint) {
  for (auto& pair : breakpoint->backend_data()) {
    uint32_t* rw_slot =
        code_cache_
            ? code_cache_->WriteSlotForExecuteAddress(
                  static_cast<uintptr_t>(pair.first))
            : nullptr;
    if (!rw_slot) {
      continue;
    }
    auto instruction_bytes = xe::load<uint32_t>(rw_slot);
    assert_true(instruction_bytes == kArm64Brk0);
    if (PatchA64InstructionAtomic(rw_slot, static_cast<uint32_t>(pair.second))) {
      code_cache_->FlushPatchedInstruction(
          rw_slot, reinterpret_cast<void*>(pair.first));
    }
  }
  breakpoint->backend_data().clear();
}

void A64Backend::InitializeBackendContext(void* ctx) {
  auto* a64_ctx = BackendContextForGuestContext(ctx);
  std::memset(a64_ctx, 0, sizeof(A64BackendContext));
  a64_ctx->reserve_helper_ = &reserve_helper_;
  a64_ctx->Ox1000 = 0x1000;
  a64_ctx->fpcr_fpu = DEFAULT_FPU_FPCR;
  a64_ctx->fpcr_vmx = DEFAULT_VMX_FPCR;
  a64_ctx->flags = (1U << kA64BackendNJMOn);  // NJM on by default
  a64_ctx->guest_tick_count = Clock::GetGuestTickCountPointer();
  a64_ctx->guest_to_host_thunk_address =
      reinterpret_cast<uint64_t>(guest_to_host_thunk_);
  a64_ctx->guest_to_host_thunk_no_vec_address =
      reinterpret_cast<uint64_t>(guest_to_host_thunk_no_vec_);
  a64_ctx->dynamic_return_site_helper_address =
      reinterpret_cast<uint64_t>(dynamic_return_site_helper_);
  a64_ctx->try_acquire_reservation_helper_address =
      reinterpret_cast<uint64_t>(try_acquire_reservation_helper_);
  a64_ctx->reserved_store_32_helper_address =
      reinterpret_cast<uint64_t>(reserved_store_32_helper);
  a64_ctx->reserved_store_64_helper_address =
      reinterpret_cast<uint64_t>(reserved_store_64_helper);
  if (code_cache_ && code_cache_->encoded_indirection()) {
    a64_ctx->indirection_table_base_bias =
        code_cache_->indirection_table_base_bias();
    a64_ctx->code_cache_execute_base = code_cache_->execute_base_address();
    a64_ctx->external_indirection_table_base =
        code_cache_->external_indirection_table_base_address();
  }

  a64_ctx->stackpoints = AllocStackpoints();
  a64_ctx->dynamic_call_cache = nullptr;
  {
    auto global_lock = global_critical_region_.Acquire();
    backend_contexts_.push_back(ctx);
  }

  // Reset the live host FPCR for a fresh PPC context so one test's rounding
  // state does not leak into the next on the shared PPC test runner thread.
  SetGuestRoundingMode(ctx, 0);
}

void A64Backend::DeinitializeBackendContext(void* ctx) {
  auto* a64_ctx = BackendContextForGuestContext(ctx);
  if (a64_ctx->stackpoints) {
    delete[] a64_ctx->stackpoints;
    a64_ctx->stackpoints = nullptr;
  }
  auto global_lock = global_critical_region_.Acquire();
  backend_contexts_.erase(
      std::remove(backend_contexts_.begin(), backend_contexts_.end(), ctx),
      backend_contexts_.end());
  // InvalidateDynamicCalls walks a registered context's cache under the lock.
  delete[] a64_ctx->dynamic_call_cache;
  a64_ctx->dynamic_call_cache = nullptr;
}

void A64Backend::InvalidateDynamicCalls(uint32_t start, uint32_t end) {
  if (code_cache_) {
    code_cache_->RevertDirectCallSitesInRange(start, end);
    if (start == end &&
        !(start >= GUEST_TRAMPOLINE_BASE && start < GUEST_TRAMPOLINE_END) &&
        !(start >= 0x9FFF0000u && start <= 0x9FFFFFFFu)) {
      code_cache_->ResetIndirection(start);
    }
  }
  auto global_lock = global_critical_region_.Acquire();
  // A range with fewer instructions than the cache has slots only checks the
  // slots those hash to.
  const bool targeted = end - start < kA64DynamicCallCacheSize * 4;
  auto invalidate = [start, end](A64DynamicCallCacheEntry& entry) {
    if (entry.guest_address >= start && entry.guest_address <= end) {
      // The lookup only rejects an entry whose host address is zero.
      entry.host_address = 0;
      entry.return_host_address = 0;
      entry.guest_address = UINT32_MAX;
    }
  };
  for (void* ctx : backend_contexts_) {
    A64BackendContext* bctx = BackendContextForGuestContext(ctx);
    if (!bctx->dynamic_call_cache) {
      continue;
    }
    if (targeted) {
      for (uint64_t address = start & ~uint32_t(3); address <= end;
           address += 4) {
        invalidate(bctx->dynamic_call_cache[DynamicCallCacheIndex(
            static_cast<uint32_t>(address))]);
      }
    } else {
      for (uint32_t i = 0; i < kA64DynamicCallCacheSize; ++i) {
        invalidate(bctx->dynamic_call_cache[i]);
      }
    }
  }
}

void A64Backend::ClearAllDynamicCallCaches() {
  auto global_lock = global_critical_region_.Acquire();
  for (void* ctx : backend_contexts_) {
    A64BackendContext* bctx = BackendContextForGuestContext(ctx);
    if (!bctx->dynamic_call_cache) {
      continue;
    }
    for (uint32_t i = 0; i < kA64DynamicCallCacheSize; ++i) {
      auto& entry = bctx->dynamic_call_cache[i];
      entry.host_address = 0;
      entry.return_host_address = 0;
      entry.guest_address = UINT32_MAX;
    }
  }
}

void A64Backend::OnPostMemoryRestore(bool dynamic_code_enabled) {
  // Always flush per-thread dynamic call / return-site caches (including
  // return_host_address used by a64_dynamic_return_site_helper=true) across
  // every active context so no stale entry survives restore. When dynamic code
  // is enabled, Processor::Restore already invalidated each dynamic code
  // function's direct-call/PIC sites and indirection entries.
  (void)dynamic_code_enabled;
  ClearAllDynamicCallCaches();
}

void A64Backend::PrepareForReentry(void* ctx) {
  auto* a64_ctx = BackendContextForGuestContext(ctx);
  a64_ctx->current_stackpoint_depth = 0;
  a64_ctx->pending_stackpoint_sync_depth = 0;
  a64_ctx->host_to_guest_sp = 0;
  a64_ctx->guest_to_host_sp = 0;
  a64_ctx->guest_to_host_kind = 0;
  a64_ctx->host_to_guest_nest_depth = 0;
}

bool A64Backend::Save(ByteStream* stream) {
  constexpr uint32_t kReserveSaveMagic = make_fourcc('A', 'R', 'S', '4');
  stream->Write<uint32_t>(kReserveSaveMagic);
  stream->Write<uint32_t>(A64_RESERVE_NUM_ENTRIES);
  std::vector<uint32_t> raw(A64_RESERVE_NUM_ENTRIES);
  for (uint32_t i = 0; i < A64_RESERVE_NUM_ENTRIES; ++i) {
    raw[i] = reserve_helper_.generations[i].load(std::memory_order_relaxed);
  }
  const int raw_bytes =
      static_cast<int>(A64_RESERVE_NUM_ENTRIES * sizeof(uint32_t));
  const int max_comp = LZ4_compressBound(raw_bytes);
  std::vector<char> comp(static_cast<size_t>(max_comp));
  const int comp_size = LZ4_compress_default(
      reinterpret_cast<const char*>(raw.data()), comp.data(), raw_bytes,
      max_comp);
  if (comp_size > 0 && comp_size < raw_bytes) {
    stream->Write<uint32_t>(static_cast<uint32_t>(comp_size));
    stream->Write(comp.data(), static_cast<size_t>(comp_size));
  } else {
    stream->Write<uint32_t>(0);
    stream->Write(raw.data(), static_cast<size_t>(raw_bytes));
  }
  return true;
}

bool A64Backend::Restore(ByteStream* stream) {
  constexpr uint32_t kReserveSaveMagic = make_fourcc('A', 'R', 'S', '4');
  if (stream->Read<uint32_t>() != kReserveSaveMagic || stream->has_error()) {
    XELOGE("A64Backend::Restore: bad ReserveHelper magic");
    return false;
  }
  const uint32_t count = stream->Read<uint32_t>();
  if (stream->has_error() || count != A64_RESERVE_NUM_ENTRIES) {
    XELOGE("A64Backend::Restore: ReserveHelper count mismatch {} != {}", count,
           A64_RESERVE_NUM_ENTRIES);
    return false;
  }
  const size_t raw_bytes = size_t(A64_RESERVE_NUM_ENTRIES) * sizeof(uint32_t);
  std::vector<uint32_t> raw(A64_RESERVE_NUM_ENTRIES);
  const uint32_t comp_size = stream->Read<uint32_t>();
  if (stream->has_error()) {
    XELOGE("A64Backend::Restore: truncated ReserveHelper header");
    return false;
  }
  if (comp_size == 0) {
    if (raw_bytes > stream->remaining()) {
      XELOGE("A64Backend::Restore: truncated raw ReserveHelper payload");
      stream->set_error();
      return false;
    }
    stream->Read(raw.data(), raw_bytes);
    if (stream->has_error()) {
      return false;
    }
  } else {
    if (comp_size > stream->remaining() || comp_size >= raw_bytes) {
      XELOGE("A64Backend::Restore: invalid ReserveHelper comp_size {}",
             comp_size);
      stream->set_error();
      return false;
    }
    std::vector<char> comp(comp_size);
    stream->Read(comp.data(), comp_size);
    if (stream->has_error()) {
      return false;
    }
    const int decoded = LZ4_decompress_safe(
        comp.data(), reinterpret_cast<char*>(raw.data()),
        static_cast<int>(comp_size), static_cast<int>(raw_bytes));
    if (decoded != static_cast<int>(raw_bytes)) {
      XELOGE("A64Backend::Restore: LZ4 decode failed");
      return false;
    }
  }
  for (uint32_t i = 0; i < A64_RESERVE_NUM_ENTRIES; ++i) {
    reserve_helper_.generations[i].store(raw[i] & ~1u,
                                         std::memory_order_relaxed);
  }
  ClearAllDynamicCallCaches();
  return stream->ok();
}

bool A64Backend::SaveThreadContext(ByteStream* stream, void* ctx) {
  auto* bctx = BackendContextForGuestContext(ctx);
  constexpr uint32_t kCtxMagic = make_fourcc('A', 'B', 'C', 'X');
  stream->Write<uint32_t>(kCtxMagic);
  stream->Write<uint32_t>(bctx->flags);
  stream->Write<uint32_t>(bctx->fpcr_fpu);
  stream->Write<uint32_t>(bctx->fpcr_vmx);
  stream->Write<uint32_t>(bctx->reserve_address);
  stream->Write<uint32_t>(bctx->reserve_generation);
  stream->Write<uint64_t>(bctx->cached_reserve_value_);
  stream->Write<int64_t>(bctx->spin_park_episode_start_ns);
  stream->Write<int64_t>(bctx->spin_park_last_ns);
  stream->Write<uint32_t>(bctx->spin_park_last_generation);
  stream->Write<uint32_t>(bctx->dynamic_target_in_body);
  const uint32_t depth = bctx->stackpoints ? bctx->current_stackpoint_depth : 0;
  stream->Write<uint32_t>(depth);
  stream->Write<uint32_t>(bctx->pending_stackpoint_sync_depth);
  if (depth > 0) {
    stream->Write(bctx->stackpoints, depth * sizeof(A64BackendStackpoint));
  }
  return true;
}

bool A64Backend::RestoreThreadContext(ByteStream* stream, void* ctx) {
  auto* bctx = BackendContextForGuestContext(ctx);
  constexpr uint32_t kCtxMagic = make_fourcc('A', 'B', 'C', 'X');
  if (stream->Read<uint32_t>() != kCtxMagic || stream->has_error()) {
    XELOGE("A64Backend::RestoreThreadContext: bad magic");
    return false;
  }
  bctx->flags = stream->Read<uint32_t>();
  bctx->fpcr_fpu = stream->Read<uint32_t>();
  bctx->fpcr_vmx = stream->Read<uint32_t>();
  bctx->reserve_address = stream->Read<uint32_t>();
  bctx->reserve_generation = stream->Read<uint32_t>();
  bctx->cached_reserve_value_ = stream->Read<uint64_t>();
  bctx->spin_park_episode_start_ns = stream->Read<int64_t>();
  bctx->spin_park_last_ns = stream->Read<int64_t>();
  bctx->spin_park_last_generation = stream->Read<uint32_t>();
  bctx->dynamic_target_in_body = stream->Read<uint32_t>();
  const uint32_t depth = stream->Read<uint32_t>();
  const uint32_t pending_sync_depth = stream->Read<uint32_t>();
  if (stream->has_error()) {
    XELOGE("A64Backend::RestoreThreadContext: truncated context fields");
    return false;
  }
  if (depth > 0) {
    const uint32_t max_depth =
        cvars::a64_max_stackpoints > 0
            ? static_cast<uint32_t>(cvars::a64_max_stackpoints)
            : 0u;
    const size_t stackpoint_bytes = size_t(depth) * sizeof(A64BackendStackpoint);
    if (!bctx->stackpoints || depth > max_depth ||
        pending_sync_depth > depth || stackpoint_bytes > stream->remaining()) {
      XELOGE(
          "A64Backend::RestoreThreadContext: invalid stackpoint depth={} "
          "pending={} max={} rem={}",
          depth, pending_sync_depth, max_depth, stream->remaining());
      stream->set_error();
      return false;
    }
    stream->Read(bctx->stackpoints, stackpoint_bytes);
    if (stream->has_error()) {
      return false;
    }
    bctx->current_stackpoint_depth = depth;
    bctx->pending_stackpoint_sync_depth = pending_sync_depth;
  } else {
    bctx->current_stackpoint_depth = 0;
    bctx->pending_stackpoint_sync_depth = 0;
  }
  return stream->ok();
}

uint32_t A64Backend::HostToGuestNestDepth(void* ctx) const {
  if (!ctx) {
    return 0;
  }
  auto* bctx = const_cast<A64Backend*>(this)->BackendContextForGuestContext(ctx);
  return bctx->host_to_guest_nest_depth;
}

namespace {
A64CodegenFingerprint CurrentA64CodegenFingerprint() {
  return MakeA64CodegenFingerprint(
      cvars::a64_dynamic_return_site_helper, cvars::a64_direct_calls,
      cvars::a64_indirect_call_pic, cvars::a64_tail_branch_no_stackpoint);
}
}  // namespace

bool A64Backend::CapturePureJitStack(
    void* ctx, std::vector<uint8_t>& out_stack, uint32_t& out_g2h_kind,
    uint64_t& out_old_h2g_sp, std::vector<uint8_t>* out_reloc_blob) const {
  if (out_reloc_blob) {
    out_reloc_blob->clear();
  }
  if (!ctx) {
    return false;
  }
  auto* bctx = const_cast<A64Backend*>(this)->BackendContextForGuestContext(ctx);
  if (bctx->host_to_guest_nest_depth == 0) {
    out_stack.clear();
    out_g2h_kind = 0;
    out_old_h2g_sp = 0;
    return true;
  }
  if (bctx->host_to_guest_nest_depth != 1 || !bctx->guest_to_host_sp ||
      bctx->host_to_guest_sp <= bctx->guest_to_host_sp ||
      (bctx->guest_to_host_kind != 1 && bctx->guest_to_host_kind != 2)) {
    XELOGE(
        "A64Backend::CapturePureJitStack: invalid state nest={} h2g={:X} "
        "g2h={:X} kind={}",
        bctx->host_to_guest_nest_depth, bctx->host_to_guest_sp,
        bctx->guest_to_host_sp, bctx->guest_to_host_kind);
    return false;
  }
  const uint64_t span = bctx->host_to_guest_sp - bctx->guest_to_host_sp;
  if ((span & 15u) != 0 || span > 8ull * 1024ull * 1024ull) {
    XELOGE("A64Backend::CapturePureJitStack: invalid span {}", span);
    return false;
  }
  out_stack.resize(static_cast<size_t>(span));
  std::memcpy(out_stack.data(),
              reinterpret_cast<const void*>(bctx->guest_to_host_sp),
              static_cast<size_t>(span));
  out_g2h_kind = bctx->guest_to_host_kind;
  out_old_h2g_sp = bctx->host_to_guest_sp;

  // Build cross-process cold-start relocation table walking every captured
  // frame from GuestToHostThunk up to HostToGuestThunk. Failure to classify
  // any frame leaves |out_reloc_blob| empty (same-session restore still works;
  // cross-session restore will detect non-relocatable cleanly).
  if (out_reloc_blob && code_cache_ && host_to_guest_post_blr_) {
    size_t g2h_stack = 0;
    size_t g2h_lr_off = 0;
    if (GetA64GuestToHostFrameLayout(out_g2h_kind, &g2h_stack, nullptr,
                                     &g2h_lr_off) &&
        out_stack.size() >= g2h_stack) {
      std::vector<A64JitStackFrameReloc> relocs;
      std::vector<A64SourceMapViewEntry> sm_view;
      size_t slot_off = g2h_lr_off;
      size_t cursor = g2h_stack;
      bool has_callee_guest_ret = false;
      uint32_t callee_guest_ret = 0;
      bool all_ok = false;
      const uint64_t expected_h2g_ret =
          reinterpret_cast<uint64_t>(host_to_guest_post_blr_);

      for (uint32_t frame_idx = 0; frame_idx < kA64MaxJitRelocFrames;
           ++frame_idx) {
        if (slot_off + sizeof(uint64_t) > out_stack.size()) {
          break;
        }
        uint64_t host_ret = 0;
        std::memcpy(&host_ret, out_stack.data() + slot_off, sizeof(uint64_t));
        if (cursor == out_stack.size()) {
          if (host_ret == expected_h2g_ret) {
            A64JitStackFrameReloc term{};
            term.stack_slot_offset = static_cast<uint32_t>(slot_off);
            term.kind =
                static_cast<uint8_t>(A64JitFrameRelocKind::kHostToGuestReturn);
            relocs.push_back(term);
            all_ok = true;
          }
          break;
        }
        if (host_ret < 4u) {
          break;
        }
        auto* fn =
            static_cast<A64Function*>(code_cache_->LookupFunction(host_ret - 4));
        if (!fn) {
          break;
        }
        const uint8_t* fn_code = fn->machine_code();
        const size_t fn_size = fn->machine_code_length();
        const size_t fn_stack = fn->stack_size();
        const uintptr_t fn_base = reinterpret_cast<uintptr_t>(fn_code);
        if (!fn_code || fn_size < 4u || fn_stack < StackLayout::GUEST_STACK_SIZE ||
            (fn_stack & 15u) != 0u || cursor + fn_stack > out_stack.size() ||
            host_ret < fn_base + 4u || host_ret > fn_base + fn_size) {
          break;
        }
        sm_view.clear();
        {
          std::lock_guard<std::mutex> sm_lock(fn->source_map_mutex());
          const auto& sm = fn->source_map();
          sm_view.reserve(sm.size());
          for (const auto& entry : sm) {
            sm_view.push_back(
                A64SourceMapViewEntry{entry.guest_address, entry.code_offset});
          }
        }
        A64JitStackFrameReloc entry{};
        if (!ClassifyA64CallReturnSite(
                fn_code, fn_size, fn->tail_code_offset(), sm_view.data(),
                sm_view.size(), fn->address(),
                static_cast<uint32_t>(fn_stack),
                static_cast<uint32_t>(slot_off),
                static_cast<size_t>(host_ret - fn_base), has_callee_guest_ret,
                callee_guest_ret, fn->forbid_stack_skew_skip(), &entry)) {
          break;
        }
        relocs.push_back(entry);

        uint32_t this_guest_ret = 0;
        std::memcpy(&this_guest_ret,
                    out_stack.data() + cursor + StackLayout::GUEST_RET_ADDR,
                    sizeof(uint32_t));
        slot_off = cursor + StackLayout::HOST_RET_ADDR;
        callee_guest_ret = this_guest_ret;
        has_callee_guest_ret = true;
        cursor += fn_stack;
      }

      if (all_ok) {
        SerializeA64JitRelocBlob(relocs, *out_reloc_blob,
                                 CurrentA64CodegenFingerprint());
      } else {
        XELOGW(
            "A64Backend::CapturePureJitStack: unable to classify frame at "
            "cursor={}/{} (snapshot will remain same-session only)",
            cursor, out_stack.size());
      }
    }
  }

  return true;
}

bool A64Backend::RelocatePureJitStack(std::vector<uint8_t>& jit_stack,
                                      uint32_t g2h_kind,
                                      const std::vector<uint8_t>& reloc_blob) {
  if (jit_stack.empty()) {
    return true;
  }
  if (!processor_ || !host_to_guest_post_blr_) {
    XELOGE("A64Backend::RelocatePureJitStack: backend not initialized");
    return false;
  }
  std::vector<A64JitStackFrameReloc> relocs;
  uint32_t saved_codegen_fp = kA64CodegenBitNone;
  bool has_saved_codegen_fp = false;
  if (!DeserializeA64JitRelocBlob(reloc_blob.data(), reloc_blob.size(), relocs,
                                  &saved_codegen_fp, &has_saved_codegen_fp)) {
    XELOGE(
        "A64Backend::RelocatePureJitStack: missing or corrupt relocation "
        "table (blob_size={})",
        reloc_blob.size());
    return false;
  }
  const uint32_t current_codegen_fp = CurrentA64CodegenFingerprint();
  const bool codegen_fp_mismatch =
      has_saved_codegen_fp && saved_codegen_fp != current_codegen_fp;
  if (codegen_fp_mismatch) {
    XELOGW(
        "A64Backend::RelocatePureJitStack: A64 codegen config changed since "
        "snapshot (saved=0x{:X}, current=0x{:X}, changed=[{}]); attempting "
        "fail-closed return-site relocation",
        saved_codegen_fp, current_codegen_fp,
        FormatA64CodegenFingerprintDiff(saved_codegen_fp, current_codegen_fp));
  }

  std::vector<A64SourceMapViewEntry> sm_view;
  const bool ok = ApplyA64PureJitStackRelocations(
      jit_stack, g2h_kind, relocs,
      reinterpret_cast<uint64_t>(host_to_guest_post_blr_),
      [&](const A64JitStackFrameReloc& r, uint64_t* new_host_ret) -> bool {
        if ((r.flags & kA64JitRelocFlagForbidStackSkewSkip) != 0u) {
          MarkForbidStackSkewSkip(r.guest_func_addr);
        }
        Function* base_fn = processor_->ResolveFunction(r.guest_func_addr);
        if (!base_fn || !base_fn->is_guest()) {
          XELOGE(
              "A64Backend::RelocatePureJitStack: ResolveFunction({:08X}) "
              "failed",
              r.guest_func_addr);
          return false;
        }
        auto* fn = static_cast<A64Function*>(base_fn);
        const uint8_t* fn_code = fn->machine_code();
        const size_t fn_size = fn->machine_code_length();
        const size_t fn_stack = fn->stack_size();
        if (!fn_code || fn_size < 4u) {
          XELOGE(
              "A64Backend::RelocatePureJitStack: {:08X} has no machine code",
              r.guest_func_addr);
          return false;
        }
        sm_view.clear();
        {
          std::lock_guard<std::mutex> sm_lock(fn->source_map_mutex());
          const auto& sm = fn->source_map();
          sm_view.reserve(sm.size());
          for (const auto& entry : sm) {
            sm_view.push_back(
                A64SourceMapViewEntry{entry.guest_address, entry.code_offset});
          }
        }
        size_t new_ret_off = 0;
        if (!ResolveA64RelocatedReturnOffset(
                r, fn_code, fn_size, fn->tail_code_offset(),
                static_cast<uint32_t>(fn_stack), sm_view.data(), sm_view.size(),
                &new_ret_off)) {
          XELOGE(
              "A64Backend::RelocatePureJitStack: failed to match return site "
              "in {:08X} (kind={}, target_pc={:08X}, ord={}/{}, "
              "stack_size={}/{})",
              r.guest_func_addr, static_cast<unsigned>(r.kind),
              r.guest_target_pc, r.call_ordinal, r.total_calls, fn_stack,
              r.frame_stack_size);
          return false;
        }
        *new_host_ret =
            reinterpret_cast<uint64_t>(fn_code) + static_cast<uint64_t>(new_ret_off);
        return true;
      });
  if (!ok) {
    if (codegen_fp_mismatch) {
      XELOGE(
          "A64Backend::RelocatePureJitStack: cold-start relocation failed "
          "after A64 codegen config change (saved=0x{:X}, current=0x{:X}, "
          "changed=[{}])",
          saved_codegen_fp, current_codegen_fp,
          FormatA64CodegenFingerprintDiff(saved_codegen_fp,
                                          current_codegen_fp));
    } else {
      XELOGE("A64Backend::RelocatePureJitStack: stack relocation failed");
    }
  }
  return ok;
}

void A64Backend::ResumePureJitStack(void* ctx, const void* saved_stack,
                                    size_t saved_stack_size, uint32_t g2h_kind,
                                    uint64_t old_h2g_sp) {
  assert_not_null(host_to_guest_resume_thunk_);
  host_to_guest_resume_thunk_(ctx, saved_stack, saved_stack_size, g2h_kind,
                              old_h2g_sp);
}

A64BackendStackpoint* A64Backend::AllocStackpoints() {
  if (!cvars::a64_enable_host_guest_stack_synchronization ||
      cvars::a64_max_stackpoints <= 0) {
    return nullptr;
  }
  return new A64BackendStackpoint[cvars::a64_max_stackpoints]();
}

namespace {
struct A64StackpointState {
  A64BackendStackpoint* stackpoints = nullptr;
  unsigned int depth = 0;
};
}  // namespace

void* A64Backend::CreateStackpointState() {
  auto state = new A64StackpointState();
  state->stackpoints = AllocStackpoints();
  return state;
}

void A64Backend::DestroyStackpointState(void* state) {
  if (!state) {
    return;
  }
  auto stackpoint_state = static_cast<A64StackpointState*>(state);
  delete[] stackpoint_state->stackpoints;
  delete stackpoint_state;
}

void A64Backend::SwapStackpointState(void* ctx, void* state) {
  if (!state) {
    return;
  }
  A64BackendContext* bctx = BackendContextForGuestContext(ctx);
  auto stackpoint_state = static_cast<A64StackpointState*>(state);
  std::swap(bctx->stackpoints, stackpoint_state->stackpoints);
  std::swap(bctx->current_stackpoint_depth, stackpoint_state->depth);
  // A pending sync names the host stack being swapped out.
  bctx->pending_stackpoint_sync_depth = 0;
}

uint32_t A64Backend::CreateGuestTrampoline(GuestTrampolineProc proc,
                                           void* userdata1, void* userdata2,
                                           bool long_term) {
  size_t new_index;
  if (long_term) {
    new_index = guest_trampoline_address_bitmap_.AcquireFromBack();
  } else {
    new_index = guest_trampoline_address_bitmap_.Acquire();
  }
  xenia_assert(new_index != static_cast<size_t>(-1));

  const size_t offset = kGuestTrampolineSize * new_index;
  uint8_t* write_pos = &guest_trampoline_write_memory_[offset];
  uint8_t* exec_pos = &guest_trampoline_execute_memory_[offset];

#if XE_PLATFORM_MAC
  const bool jit_write_toggle =
      guest_trampoline_execute_memory_ == guest_trampoline_write_memory_;
  if (jit_write_toggle) {
    pthread_jit_write_protect_np(0);
  }
#endif
  BuildGuestTrampoline(write_pos, reinterpret_cast<void*>(proc), userdata1,
                       userdata2,
                       reinterpret_cast<void*>(guest_to_host_thunk_));
#if XE_PLATFORM_MAC
  if (jit_write_toggle) {
    pthread_jit_write_protect_np(1);
  }
#endif

  // Flush D-cache on RW view and I-cache on RX view (W^X-safe).
  code_cache()->FlushCodeRange(write_pos, exec_pos, kGuestTrampolineSize);

  uint32_t indirection_guest_addr =
      GUEST_TRAMPOLINE_BASE +
      (static_cast<uint32_t>(new_index) * GUEST_TRAMPOLINE_MIN_LEN);

  code_cache()->AddIndirection64(indirection_guest_addr,
                                 reinterpret_cast<uint64_t>(exec_pos));

  return indirection_guest_addr;
}

void A64Backend::FreeGuestTrampoline(uint32_t trampoline_addr) {
  xenia_assert(trampoline_addr >= GUEST_TRAMPOLINE_BASE &&
               trampoline_addr < GUEST_TRAMPOLINE_END);
  size_t index =
      (trampoline_addr - GUEST_TRAMPOLINE_BASE) / GUEST_TRAMPOLINE_MIN_LEN;
  guest_trampoline_address_bitmap_.Release(index);
}

bool A64Backend::trace_instr_available() const { return IsTracingInstr(); }
bool A64Backend::trace_data_available() const { return IsTracingData(); }
bool A64Backend::trace_func_available() const { return IsTracingFunc(); }
bool A64Backend::trace_instr_enabled() const { return GetTraceInstrEnabled(); }
void A64Backend::set_trace_instr_enabled(bool value) {
  SetTraceInstrEnabled(value);
}
bool A64Backend::trace_data_enabled() const { return GetTraceDataEnabled(); }
void A64Backend::set_trace_data_enabled(bool value) {
  SetTraceDataEnabled(value);
}
bool A64Backend::trace_func_enabled() const { return GetTraceFuncEnabled(); }
void A64Backend::set_trace_func_enabled(bool value) {
  SetTraceFuncEnabled(value);
}

// PPC rounding mode (3-bit) to ARM64 FPCR value.
// Same table as in a64_sequences.cc SET_ROUNDING_MODE.
static constexpr uint32_t fpcr_table[8] = {
    (0b00 << 22),              // PPC 0: nearest, IEEE
    (0b11 << 22),              // PPC 1: toward zero, IEEE
    (0b01 << 22),              // PPC 2: toward +inf, IEEE
    (0b10 << 22),              // PPC 3: toward -inf, IEEE
    (0b00 << 22) | (1 << 24),  // PPC 4: nearest, flush-to-zero
    (0b11 << 22) | (1 << 24),  // PPC 5: toward zero, flush-to-zero
    (0b01 << 22) | (1 << 24),  // PPC 6: toward +inf, flush-to-zero
    (0b10 << 22) | (1 << 24),  // PPC 7: toward -inf, flush-to-zero
};

void A64Backend::SetGuestRoundingMode(void* ctx, unsigned int mode) {
  A64BackendContext* bctx = BackendContextForGuestContext(ctx);
  uint32_t control = mode & 7;
  uint32_t fpcr_val = fpcr_table[control];
#if XE_COMPILER_MSVC
  // MSVC ARM64 intrinsic: ARM64_FPCR = register ID 0x5A20.
  _WriteStatusReg(0x5A20, static_cast<uint64_t>(fpcr_val));
#else
  __asm__ volatile("msr fpcr, %0" : : "r"(static_cast<uint64_t>(fpcr_val)));
#endif
  bctx->fpcr_fpu = fpcr_val;
  if (control & 0b100) {
    bctx->flags |= (1u << kA64BackendNonIEEEMode);
  } else {
    bctx->flags &= ~(1u << kA64BackendNonIEEEMode);
  }
  auto ppc_context = reinterpret_cast<ppc::PPCContext*>(ctx);
  ppc_context->fpscr.bits.rn = control;
  ppc_context->fpscr.bits.ni = control >> 2;
}

bool A64Backend::PopulatePseudoStacktrace(GuestPseudoStackTrace* st) {
  if (!cvars::a64_enable_host_guest_stack_synchronization) {
    return false;
  }

  ThreadState* thrd_state = ThreadState::Get();
  if (!thrd_state) {
    return false;
  }
  ppc::PPCContext* ctx = thrd_state->context();
  A64BackendContext* backend_ctx = BackendContextForGuestContext(ctx);

  if (!backend_ctx->stackpoints || backend_ctx->current_stackpoint_depth < 2) {
    return false;
  }
  uint32_t depth = backend_ctx->current_stackpoint_depth - 1;
  uint32_t num_entries_to_populate =
      std::min(MAX_GUEST_PSEUDO_STACKTRACE_ENTRIES, depth);

  st->count = num_entries_to_populate;
  st->truncated_flag = num_entries_to_populate < depth ? 1 : 0;

  A64BackendStackpoint* current_stackpoint =
      &backend_ctx->stackpoints[backend_ctx->current_stackpoint_depth - 1];

  for (uint32_t stp_index = 0; stp_index < num_entries_to_populate;
       ++stp_index) {
    st->return_addrs[stp_index] = current_stackpoint->guest_return_address_;
    current_stackpoint--;
  }
  return true;
}

void A64Backend::RecordMMIOExceptionForGuestInstruction(void* host_address) {
  uint64_t host_addr_u64 = reinterpret_cast<uint64_t>(host_address);
  auto fnfor = code_cache()->LookupFunction(host_addr_u64);
  if (fnfor) {
    uint32_t guestaddr = fnfor->MapMachineCodeToGuestAddress(host_addr_u64);
    Module* guest_module = fnfor->module();
    if (guest_module) {
      XexModule* xex_guest_module = dynamic_cast<XexModule*>(guest_module);
      if (xex_guest_module) {
        cpu::InfoCacheFlags* icf =
            xex_guest_module->GetInstructionAddressFlags(guestaddr);
        if (icf) {
          cpu::InfoCacheFlags bits{};
          bits.accessed_mmio = true;
          cpu::AtomicSetInfoCacheFlags(icf, bits);
        }
      }
    }
  }
}

bool A64Backend::ExceptionCallbackThunk(Exception* ex, void* data) {
  auto* backend = reinterpret_cast<A64Backend*>(data);
  return backend->ExceptionCallback(ex);
}

bool A64Backend::ExceptionCallback(Exception* ex) {
  if (ex->code() == Exception::Code::kAccessViolation) {
    auto* guest_function = code_cache_->LookupFunction(ex->pc());
    return processor()->HandleGuestDataFault(ex, guest_function);
  }
  if (ex->code() != Exception::Code::kIllegalInstruction) {
    return false;
  }

  // Verify it's our BRK #0 instruction.
  auto instruction_bytes =
      xe::load<uint32_t>(reinterpret_cast<void*>(ex->pc()));
  if (instruction_bytes != kArm64Brk0) {
    return false;
  }

  return processor()->OnThreadBreakpointHit(ex);
}

}  // namespace a64
}  // namespace backend
}  // namespace cpu
}  // namespace xe
