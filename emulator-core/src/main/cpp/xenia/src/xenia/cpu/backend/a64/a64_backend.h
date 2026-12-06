/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_BACKEND_A64_A64_BACKEND_H_
#define XENIA_CPU_BACKEND_A64_A64_BACKEND_H_

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "xenia/base/bit_map.h"
#include "xenia/base/cvar.h"
#include "xenia/base/memory.h"
#include "xenia/base/mutex.h"
#include "xenia/cpu/backend/backend.h"

namespace xe {
class Exception;
}  // namespace xe

namespace xe {
namespace cpu {
namespace backend {
namespace a64 {

class A64CodeCache;

typedef void* (*HostToGuestThunk)(void* target, void* arg0, void* arg1);
typedef void (*HostToGuestResumeThunk)(void* context, const void* saved_stack,
                                       size_t saved_stack_size,
                                       uint32_t g2h_kind,
                                       uint64_t old_host_to_guest_sp);
typedef void* (*GuestToHostThunk)(void* target, void* arg0, void* arg1);
typedef void (*ResolveFunctionThunk)();
// Host entry to a stwcx. helper, returns 1 if the store landed. The value is
// guest endian.
typedef uint32_t (*ReservedStoreThunk)(uint32_t guest_address,
                                       ppc::PPCContext* context, uint64_t value,
                                       void* host_address);

// Place guest trampolines in an address range that the HV normally occupies.
static constexpr uint32_t GUEST_TRAMPOLINE_BASE = 0x80000000;
static constexpr uint32_t GUEST_TRAMPOLINE_END = 0x80040000;
static constexpr uint32_t GUEST_TRAMPOLINE_MIN_LEN = 8;
static constexpr uint32_t MAX_GUEST_TRAMPOLINES =
    (GUEST_TRAMPOLINE_END - GUEST_TRAMPOLINE_BASE) / GUEST_TRAMPOLINE_MIN_LEN;

// Xenon reservation granule is one 128 byte cache line.
static constexpr uint32_t A64_RESERVE_GRANULE_SHIFT = 7;
// A generation counter per granule, hashed. stwcx. bumps its granule to kill
// other threads' reservations. Colliding granules only cost a spurious failure.
static constexpr uint32_t A64_RESERVE_ENTRY_BITS = 20;
static constexpr uint32_t A64_RESERVE_NUM_ENTRIES =
    1u << A64_RESERVE_ENTRY_BITS;
static constexpr uint32_t A64_RESERVE_ENTRY_MASK = A64_RESERVE_NUM_ENTRIES - 1;

struct ReserveHelper {
  std::atomic<uint32_t> generations[A64_RESERVE_NUM_ENTRIES];

  ReserveHelper() {
    for (auto& generation : generations) {
      generation.store(0, std::memory_order_relaxed);
    }
  }
};

struct A64BackendStackpoint {
  uint64_t host_stack_;
  unsigned guest_stack_;
  // Guest lr at the prolog, which a dynamic code return matches against.
  unsigned guest_return_address_;
};
static_assert(sizeof(A64BackendStackpoint) == 16);
static_assert(offsetof(A64BackendStackpoint, host_stack_) == 0);

// The guest return address host code enters guest code with.
constexpr uint32_t kHostReturnAddress = 0xBCBCBCBC;

// Which lookups take a dynamic call cache entry.
enum A64DynamicCallCacheKind : uint32_t {
  kA64DynamicCallAny = 0,
  // Cached by a direct call, which skips the return site checks a branch to
  // the same address needs.
  kA64DynamicCallDirectOnly = 1,
  // The address follows a call. A branch returns into a live frame that
  // returns there, and takes the function entered at the address only when
  // there is none and MayResolveLongjmp rules out a longjmp.
  kA64DynamicCallReturnSite = 2,
};
// A resolved guest address that has no indirection slot.
struct A64DynamicCallCacheEntry {
  uint32_t guest_address;
  uint32_t kind;
  // The function entered at the address. 0 for a return site no function was
  // resolved at yet.
  uint64_t host_address;
  // For a return site, the code the address continues at in the function
  // that called from it, once FindLiveReturn has matched the two, else 0.
  // Code is never freed, so a frame whose host return address is this one
  // returns to the guest address with no further lookup.
  uint64_t return_host_address;
};
constexpr uint32_t kA64DynamicCallCacheSize = 16384;
// EmitDynamicCallLookup and the dynamic return site helper index and load
// these themselves.
static_assert(sizeof(A64DynamicCallCacheEntry) == 24);
static_assert(offsetof(A64DynamicCallCacheEntry, kind) == 4);
static_assert(offsetof(A64DynamicCallCacheEntry, host_address) == 8);
static_assert(offsetof(A64DynamicCallCacheEntry, return_host_address) == 16);
static_assert((kA64DynamicCallCacheSize & (kA64DynamicCallCacheSize - 1)) == 0);

uint32_t FindStackpointSyncDepth(const A64BackendStackpoint* stackpoints,
                                 uint32_t current_depth, uint32_t guest_sp);

enum : uint32_t {
  kA64BackendFPCRModeBit = 0,
  kA64BackendHasReserveBit = 1,
  kA64BackendNJMOn = 2,
  kA64BackendNonIEEEMode = 3,
};

// Located prior to the context register (x20) in memory.
struct A64BackendContext {
  // Scratch vectors for helper routines.
  // Using uint8_t[16] instead of NEON intrinsic types to avoid including
  // arm_neon.h in the header.
  alignas(16) uint8_t helper_scratch_v128s[4][16];
  union {
    uint64_t helper_scratch_u64s[8];
    uint32_t helper_scratch_u32s[16];
  };
  ReserveHelper* reserve_helper_;
  uint64_t cached_reserve_value_;
  uint64_t* guest_tick_count;
  A64BackendStackpoint* stackpoints;
  // allocated by the first dynamic call resolve on this thread
  A64DynamicCallCacheEntry* dynamic_call_cache;
  // address of the live reservation, and its granule generation when taken
  uint32_t reserve_address;
  uint32_t reserve_generation;
  unsigned int current_stackpoint_depth;
  unsigned int pending_stackpoint_sync_depth;
  unsigned int fpcr_fpu;
  unsigned int fpcr_vmx;
  // bit 0 = 0 if fpcr is fpu, else it is vmx
  // bit 1 = got reserve
  unsigned int flags;
  unsigned int Ox1000;  // constant 0x1000
  // The current spin_park_guest_functions wait of this guest thread (see
  // SpinWaitParkThunk). Kept per guest thread rather than thread_local:
  // fibers share and migrate between host threads, and a thread-local address
  // taken before a fiber yield is still used after it.
  int64_t spin_park_episode_start_ns;
  int64_t spin_park_last_ns;
  uint32_t spin_park_last_generation;
  // The guest-to-host thunks, at one address for the life of the process:
  // one ldr from here instead of building the address as an immediate.
  uint64_t guest_to_host_thunk_address;
  uint64_t guest_to_host_thunk_no_vec_address;
  // Answers a branch to a cached return site without a host call. Null unless
  // --a64_enable_host_guest_stack_synchronization.
  uint64_t dynamic_return_site_helper_address;
  uint64_t try_acquire_reservation_helper_address;
  uint64_t reserved_store_32_helper_address;
  uint64_t reserved_store_64_helper_address;
  // The encoded indirection table (A64CodeCache), the same way: its bias,
  // the code cache base and the external side table.
  uint64_t indirection_table_base_bias;
  uint64_t code_cache_execute_base;
  uint64_t external_indirection_table_base;
  // Set by a dynamic call resolve that continues inside a function rather than
  // at its entry. Emitted code clears it before a lookup and reads it after.
  unsigned int dynamic_target_in_body;
  // The stackpoint depth, host stack pointer and return address of the frame
  // host code entered, which the return to host helper restores.
  unsigned int host_return_stackpoint_depth;
  uint64_t host_return_stack;
  uint64_t host_return_address;
  // Pure-JIT stack span boundaries for cooperative fiber XSAV capture/restore.
  uint64_t host_to_guest_sp;
  uint64_t guest_to_host_sp;
  uint32_t guest_to_host_kind;
  uint32_t host_to_guest_nest_depth;
};
// Lives in the bytes that cpu/thread_state.cc allocates before each
// PPCContext.
static_assert(sizeof(A64BackendContext) <= kBackendContextReserve);

// Default FPCR for FPU mode (round to nearest, no flush to zero).
constexpr unsigned int DEFAULT_FPU_FPCR = 0;
// Default FPCR for VMX mode (flush to zero, preserve NaN payloads).
constexpr unsigned int DEFAULT_VMX_FPCR = (1 << 24);  // FZ

class A64Backend : public Backend {
 public:
  static constexpr uint32_t kForceReturnAddress = 0x9FFF0000u;

  explicit A64Backend();
  ~A64Backend() override;

  A64CodeCache* code_cache() const { return code_cache_.get(); }
  void* return_to_host_helper() const { return return_to_host_helper_; }
  void* dynamic_return_site_helper() const {
    return dynamic_return_site_helper_;
  }
  uintptr_t emitter_data() const { return emitter_data_; }

  std::string name() const override { return "a64"; }

  HostToGuestThunk host_to_guest_thunk() const { return host_to_guest_thunk_; }
  HostToGuestResumeThunk host_to_guest_resume_thunk() const {
    return host_to_guest_resume_thunk_;
  }
  GuestToHostThunk guest_to_host_thunk() const { return guest_to_host_thunk_; }
  // Without the q4-q31 save, for CallExtern where no float or vector value is
  // live across the call.
  GuestToHostThunk guest_to_host_thunk_no_vec() const {
    return guest_to_host_thunk_no_vec_;
  }
  ResolveFunctionThunk resolve_function_thunk() const {
    return resolve_function_thunk_;
  }
  void* patch_direct_call_thunk() const { return patch_direct_call_thunk_; }
  void* patch_indirect_call_pic_thunk() const {
    return patch_indirect_call_pic_thunk_;
  }
  void* reemit_without_stack_skew_thunk() const {
    return reemit_without_stack_skew_thunk_;
  }
  bool IsStackSkewSkipForbidden(uint32_t guest_address) const;
  void MarkForbidStackSkewSkip(uint32_t guest_address);
  std::mutex& stack_skew_reemit_mutex() { return stack_skew_reemit_mutex_; }
  void* synchronize_guest_and_host_stack_helper() const {
    return synchronize_guest_and_host_stack_helper_;
  }
  void* vrsqrtefp_scalar_helper() const { return vrsqrtefp_scalar_helper_; }
  void* vrsqrtefp_vector_helper() const { return vrsqrtefp_vector_helper_; }
  void* frsqrte_helper() const { return frsqrte_helper_; }

  bool Initialize(Processor* processor) override;

  void CommitExecutableRange(uint32_t guest_low, uint32_t guest_high) override;

  std::unique_ptr<Assembler> CreateAssembler() override;

  std::unique_ptr<GuestFunction> CreateGuestFunction(Module* module,
                                                     uint32_t address) override;

  uint64_t CalculateNextHostInstruction(ThreadDebugInfo* thread_info,
                                        uint64_t current_pc) override;

  void InstallBreakpoint(Breakpoint* breakpoint) override;
  void InstallBreakpoint(Breakpoint* breakpoint, Function* fn) override;
  void UninstallBreakpoint(Breakpoint* breakpoint) override;
  void InitializeBackendContext(void* ctx) override;
  void DeinitializeBackendContext(void* ctx) override;
  void PrepareForReentry(void* ctx) override;
  bool Save(ByteStream* stream) override;
  bool Restore(ByteStream* stream) override;
  bool SaveThreadContext(ByteStream* stream, void* ctx) override;
  bool RestoreThreadContext(ByteStream* stream, void* ctx) override;
  uint32_t HostToGuestNestDepth(void* ctx) const override;
  bool CapturePureJitStack(
      void* ctx, std::vector<uint8_t>& out_stack, uint32_t& out_g2h_kind,
      uint64_t& out_old_h2g_sp,
      std::vector<uint8_t>* out_reloc_blob = nullptr) const override;
  bool RelocatePureJitStack(std::vector<uint8_t>& jit_stack, uint32_t g2h_kind,
                            const std::vector<uint8_t>& reloc_blob) override;
  void ResumePureJitStack(void* ctx, const void* saved_stack,
                          size_t saved_stack_size, uint32_t g2h_kind,
                          uint64_t old_h2g_sp) override;
  void InvalidateDynamicCalls(uint32_t start, uint32_t end) override;
  void OnPostMemoryRestore(bool dynamic_code_enabled) override;
  static A64BackendStackpoint* AllocStackpoints();
  void* CreateStackpointState() override;
  void DestroyStackpointState(void* state) override;
  void SwapStackpointState(void* ctx, void* state) override;

  A64BackendContext* BackendContextForGuestContext(void* ctx) {
    return reinterpret_cast<A64BackendContext*>(
        reinterpret_cast<intptr_t>(ctx) - sizeof(A64BackendContext));
  }
  // lwarx found the granule claimed, refreshes the generation it took.
  static uint64_t AwaitReservation(void* raw_context, uint64_t guest_address);

  uint32_t CreateGuestTrampoline(GuestTrampolineProc proc, void* userdata1,
                                 void* userdata2, bool long_term) override;
  void FreeGuestTrampoline(uint32_t trampoline_addr) override;
  void SetGuestRoundingMode(void* ctx, unsigned int mode) override;
  bool PopulatePseudoStacktrace(GuestPseudoStackTrace* st) override;

  uint32_t ReservedLoad32(ppc::PPCContext* context, uint32_t address) override;
  uint64_t ReservedLoad64(ppc::PPCContext* context, uint32_t address) override;
  bool ReservedStore32(ppc::PPCContext* context, uint32_t address,
                       uint32_t value) override;
  bool ReservedStore64(ppc::PPCContext* context, uint32_t address,
                       uint64_t value) override;

  bool trace_instr_available() const override;
  bool trace_data_available() const override;
  bool trace_func_available() const override;
  bool trace_instr_enabled() const override;
  void set_trace_instr_enabled(bool value) override;
  bool trace_data_enabled() const override;
  void set_trace_data_enabled(bool value) override;
  bool trace_func_enabled() const override;
  void set_trace_func_enabled(bool value) override;

  void RecordMMIOExceptionForGuestInstruction(void* host_address);

 private:
  void ClearAllDynamicCallCaches();
  static bool ExceptionCallbackThunk(Exception* ex, void* data);
  bool ExceptionCallback(Exception* ex);
  static uint64_t ReleaseFaultingReservedStore(void* data, Exception* ex);
  static bool IsReservedStoreFaultPc(void* data, uint64_t pc);

  uintptr_t capstone_handle_ = 0;

  // Every live guest context, so code the guest overwrites can be forgotten on
  // the threads that cached it rather than only on the one that wrote it.
  xe::global_critical_region global_critical_region_;
  std::vector<void*> backend_contexts_;

  std::unique_ptr<A64CodeCache> code_cache_;
  uintptr_t emitter_data_ = 0;

  HostToGuestThunk host_to_guest_thunk_ = nullptr;
  void* host_to_guest_post_blr_ = nullptr;
  HostToGuestResumeThunk host_to_guest_resume_thunk_ = nullptr;
  GuestToHostThunk guest_to_host_thunk_ = nullptr;
  GuestToHostThunk guest_to_host_thunk_no_vec_ = nullptr;
  ResolveFunctionThunk resolve_function_thunk_ = nullptr;
  void* patch_direct_call_thunk_ = nullptr;
  void* patch_indirect_call_pic_thunk_ = nullptr;
  void* reemit_without_stack_skew_thunk_ = nullptr;
  void* synchronize_guest_and_host_stack_helper_ = nullptr;
  void* return_to_host_helper_ = nullptr;
  void* dynamic_return_site_helper_ = nullptr;
  void* vrsqrtefp_scalar_helper_ = nullptr;
  void* vrsqrtefp_vector_helper_ = nullptr;
  void* frsqrte_helper_ = nullptr;
  ReservedStoreThunk reserved_store_32_thunk_ = nullptr;
  ReservedStoreThunk reserved_store_64_thunk_ = nullptr;
  ReservedStoreFaultSite reserved_store_fault_sites_[2] = {};

 public:
  void* try_acquire_reservation_helper_ = nullptr;
  void* reserved_store_32_helper = nullptr;
  void* reserved_store_64_helper = nullptr;

 private:
  alignas(64) ReserveHelper reserve_helper_;
  BitMap guest_trampoline_address_bitmap_;
  xe::memory::FileMappingHandle guest_trampoline_mapping_ =
      xe::memory::kFileMappingHandleInvalid;
  std::filesystem::path guest_trampoline_mapping_name_;
  size_t guest_trampoline_mapping_size_ = 0;
  uint8_t* guest_trampoline_execute_memory_ = nullptr;
  uint8_t* guest_trampoline_write_memory_ = nullptr;
  bool guest_trampolines_sub4gb_ = false;
  mutable std::mutex stack_skew_forbid_mutex_;
  std::unordered_set<uint32_t> forbid_stack_skew_skip_addresses_;
  std::mutex stack_skew_reemit_mutex_;
};

}  // namespace a64
}  // namespace backend
}  // namespace cpu
}  // namespace xe

#endif  // XENIA_CPU_BACKEND_A64_A64_BACKEND_H_
