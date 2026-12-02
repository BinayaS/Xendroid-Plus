/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/cpu/processor.h"

#include <algorithm>
#include <thread>

#include "xenia/base/assert.h"
#include "xenia/base/atomic.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/cvar.h"
#include "xenia/base/debugging.h"
#include "xenia/base/exception_handler.h"
#include "xenia/base/literals.h"
#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/base/platform.h"
#include "xenia/base/profiling.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/breakpoint.h"
#include "xenia/cpu/cpu_flags.h"
#include "xenia/cpu/export_resolver.h"
#include "xenia/cpu/module.h"
#include "xenia/cpu/ppc/ppc_decode_data.h"
#include "xenia/cpu/ppc/ppc_frontend.h"
#include "xenia/cpu/stack_walker.h"
#include "xenia/cpu/thread.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/cpu/xex_module.h"

// TODO(benvanik): based on compiler support
#if XE_ARCH_AMD64
#include "xenia/cpu/backend/x64/x64_backend.h"
#elif XE_ARCH_ARM64
#include "xenia/cpu/backend/a64/a64_backend.h"
#endif

#if 0 && DEBUG
#define DEFAULT_DEBUG_FLAG true
#else
#define DEFAULT_DEBUG_FLAG false
#endif

DEFINE_bool(debug, DEFAULT_DEBUG_FLAG,
            "Allow debugging and retain debug information.", "General");
DEFINE_path(trace_function_data_path, "", "File to write trace data to.",
            "CPU");
DEFINE_bool(break_on_start, false, "Break into the debugger on startup.",
            "CPU");
DEFINE_bool(
    vscr_sat_census, true,
    "Elide AltiVec VSCR[SAT] updates when static module census proves no "
    "loaded module executes mfvscr and dynamic code is disabled. Set false "
    "to always track VSCR[SAT].",
    "CPU");

namespace xe {
namespace kernel {
class XThread;
}  // namespace kernel

namespace cpu {

using xe::cpu::ppc::PPCOpcode;
using xe::kernel::XThread;

using namespace xe::literals;

class BuiltinModule : public Module {
 public:
  explicit BuiltinModule(Processor* processor)
      : Module(processor), name_("builtin") {}

  const std::string& name() const override { return name_; }
  bool is_executable() const override { return false; }

  bool ContainsAddress(uint32_t address) override {
    return (address & 0xFFFFFFF0) == 0xFFFFFFF0;
  }

 protected:
  std::unique_ptr<Function> CreateFunction(uint32_t address) override {
    return std::unique_ptr<Function>(new BuiltinFunction(this, address));
  }

 private:
  std::string name_;
};

class DynamicCodeModule : public Module {
 public:
  explicit DynamicCodeModule(Processor* processor)
      : Module(processor), name_("dynamic") {}

  const std::string& name() const override { return name_; }
  bool is_executable() const override { return false; }

  // User mode addresses alias physical memory, so ask about the kernel address.
  bool ContainsAddress(uint32_t address) override {
    const uint32_t kernel_address = memory_->UserModeKernelAddress(address);
    auto heap = memory_->LookupHeap(kernel_address);
    if (!heap) {
      return false;
    }
    uint32_t protect = 0;
    if (heap->QueryProtect(kernel_address, &protect) &&
        (protect & kMemoryProtectRead)) {
      return true;
    }
    // The physical windows alias each other, the parent heap records them all.
    if (heap->heap_type() != HeapType::kGuestPhysical) {
      return false;
    }
    auto parent = static_cast<PhysicalHeap*>(heap)->parent_heap();
    const uint32_t physical_address =
        memory_->GetPhysicalAddress(kernel_address);
    protect = 0;
    return parent && physical_address != UINT32_MAX &&
           parent->QueryProtect(physical_address, &protect) &&
           (protect & kMemoryProtectRead);
  }

  // A physical window's view keeps the protection last set through that
  // window, but the physical view keeps the latest set through any of them,
  // which is what ContainsAddress checks. So read code through that.
  const uint8_t* TranslateCode(uint32_t address) const override {
    const uint32_t kernel_address = memory_->UserModeKernelAddress(address);
    auto heap = memory_->LookupHeap(kernel_address);
    if (heap && heap->heap_type() == HeapType::kGuestPhysical) {
      return memory_->TranslatePhysical<const uint8_t*>(
          static_cast<PhysicalHeap*>(heap)->GetPhysicalAddress(kernel_address));
    }
    return memory_->TranslateVirtual<const uint8_t*>(kernel_address);
  }

 protected:
  std::unique_ptr<Function> CreateFunction(uint32_t address) override {
    auto function = processor_->backend()->CreateGuestFunction(this, address);
    // Dynamic code has no .pdata so only the swept range bounds the scan. It's
    // used only where the range ends on an unconditional branch. A range that
    // covers part of a function, like a patch or an old sweep of reused
    // memory, rarely does and doesn't cut the function off. A branch that
    // links counts too: XeFu ends its blocks with a bl that never returns.
    const uint32_t end = function ? processor_->SweptCodeEnd(address) : 0;
    const uint32_t last = ((end + 3) & ~uint32_t(3)) - 4;
    if (end && last > address && ContainsAddress(last) &&
        IsUnconditionalBranch(
            xe::load_and_swap<uint32_t>(TranslateCode(last)))) {
      function->set_end_address(last);
    }
    return function;
  }

 private:
  // b, blr or bctr, with or without link.
  static bool IsUnconditionalBranch(uint32_t code) {
    switch (code >> 26) {
      case 18:
        return true;
      case 19: {
        const uint32_t extended = (code >> 1) & 0x3FF;
        const uint32_t bo = (code >> 21) & 0x1F;
        return (extended == 16 || extended == 528) && (bo & 0x14) == 0x14;
      }
      default:
        return false;
    }
  }

  std::string name_;
};

Processor::Processor(xe::Memory* memory, ExportResolver* export_resolver)
    : memory_(memory), export_resolver_(export_resolver) {}

Processor::~Processor() {
  {
    auto global_lock = global_critical_region_.Acquire();
    modules_.clear();
    dynamic_code_module_.reset();
  }

  frontend_.reset();
  backend_.reset();

  if (functions_trace_file_) {
    functions_trace_file_->Flush();
    functions_trace_file_.reset();
  }
}

bool Processor::Setup(std::unique_ptr<backend::Backend> backend) {
  // TODO(benvanik): query mode from debugger?
  debug_info_flags_ = 0;

  auto frontend = std::make_unique<ppc::PPCFrontend>(this);
  // TODO(benvanik): set options/etc.

  // Must be initialized by subclass before calling into this.
  assert_not_null(memory_);

  std::unique_ptr<Module> builtin_module(new BuiltinModule(this));
  builtin_module_ = builtin_module.get();
  modules_.push_back(std::move(builtin_module));

  if (frontend_ || backend_) {
    return false;
  }

  if (!backend) {
    return false;
  }
  if (!backend->Initialize(this)) {
    return false;
  }
  if (!frontend->Initialize()) {
    return false;
  }

  backend_ = std::move(backend);
  frontend_ = std::move(frontend);

  // Stack walker is used when profiling, debugging, and dumping.
  // Note that creation may fail, in which case we'll have to disable those
  // features.
  // The code cache may be unavailable in case of a "null" backend.
  cpu::backend::CodeCache* code_cache = backend_->code_cache();
  if (code_cache) {
    stack_walker_ = StackWalker::Create(code_cache);
  }
  if (!stack_walker_) {
    // TODO(benvanik): disable features.
    if (cvars::debug) {
      XELOGW("Disabling --debug due to lack of stack walker");
      cvars::debug = false;
    }
  }

  // Open the trace data path, if requested.
  functions_trace_path_ = cvars::trace_function_data_path;
  if (!functions_trace_path_.empty()) {
    functions_trace_file_ =
        ChunkedMappedMemoryWriter::Open(functions_trace_path_, 32_MiB, true);
  }

  return true;
}

void Processor::PreLaunch() {
  if (cvars::break_on_start) {
    // Start paused.
    XELOGI("Breaking into debugger because of --break_on_start...");
    execution_state_ = ExecutionState::kRunning;
    Pause();
  } else {
    // Start running.
    execution_state_ = ExecutionState::kRunning;
  }
}

namespace {
bool IsKernelTrampolineModule(const Module* module) {
  constexpr std::string_view kTrampolineSuffix = "_trampoline";
  const std::string& mod_name = module->name();
  return !module->is_executable() &&
         mod_name.size() >= kTrampolineSuffix.size() &&
         mod_name.compare(mod_name.size() - kTrampolineSuffix.size(),
                          kTrampolineSuffix.size(), kTrampolineSuffix) == 0;
}
}  // namespace

bool Processor::AddModule(std::unique_ptr<Module> module) {
  if (!module) {
    return false;
  }
  Module* added = module.get();
  bool triggers_vscr_observable = false;
  {
    auto global_lock = global_critical_region_.Acquire();
    modules_.push_back(std::move(module));
    if (added != builtin_module_) {
      if (auto* xex = dynamic_cast<XexModule*>(added)) {
        if (!xex->is_patch() && xex->ReadsVscr()) {
          triggers_vscr_observable = true;
        }
      } else if (!IsKernelTrampolineModule(added)) {
        // Any non-XEX module (e.g. ElfModule, executable RawModule, late
        // runtime module) cannot be statically proven free of mfvscr.
        triggers_vscr_observable = true;
      }
    }
  }
  if (triggers_vscr_observable) {
    OnModuleReadsVscr();
  }
  return true;
}

void Processor::RemoveModule(const Module* module) {
  auto global_lock = global_critical_region_.Acquire();

  // A title update has the same name as the module it patches.
  auto itr = std::find_if(
      modules_.cbegin(), modules_.cend(),
      [module](std::unique_ptr<xe::cpu::Module> const& entry) {
        return entry.get() == module;
      });

  if (itr != modules_.cend()) {
    const std::vector<uint32_t> addressed_functions =
        (*itr)->GetAddressedFunctions();

    modules_.erase(itr);

    for (const uint32_t entry : addressed_functions) {
      RemoveFunctionByAddress(entry);
    }
  }
}

Module* Processor::GetModule(const std::string_view name) {
  auto global_lock = global_critical_region_.Acquire();
  for (const auto& module : modules_) {
    if (module->name() == name) {
      return module.get();
    }
  }
  return nullptr;
}

std::vector<Module*> Processor::GetModules() {
  auto global_lock = global_critical_region_.Acquire();
  std::vector<Module*> clone;
  clone.reserve(modules_.size());
  for (const auto& module : modules_) {
    clone.push_back(module.get());
  }
  return clone;
}

Function* Processor::DefineBuiltin(const std::string_view name,
                                   BuiltinFunction::Handler handler, void* arg0,
                                   void* arg1) {
  uint32_t address = next_builtin_address_;
  next_builtin_address_ += 4;

  Function* function;
  builtin_module_->DeclareFunction(address, &function);
  function->set_end_address(address + 4);
  function->set_name(name);

  auto builtin_function = static_cast<BuiltinFunction*>(function);
  builtin_function->SetupBuiltin(handler, arg0, arg1);

  function->set_status(Symbol::Status::kDeclared);
  return function;
}

Function* Processor::QueryFunction(uint32_t address) {
  auto entry = entry_table_.Get(address);
  if (!entry) {
    return nullptr;
  }
  return entry->function;
}

std::vector<Function*> Processor::FindFunctionsWithAddress(uint32_t address) {
  return entry_table_.FindWithAddress(address);
}

void Processor::RemoveFunctionByAddress(uint32_t address) {
  entry_table_.Delete(address);
}

template <typename Callback>
void Processor::ForEachCodePiece(uint64_t start, uint64_t end,
                                 Callback&& callback) {
  for (uint64_t piece = start; piece < end;) {
    const uint64_t piece_end =
        std::min<uint64_t>((piece & ~uint64_t(0xFFF)) + 0x1000, end);
    const uint64_t key = CodeRangeKey(uint32_t(piece));
    callback(key, key + (piece_end - piece));
    piece = piece_end;
  }
}

template <typename Callback>
void Processor::ForEachCodePiece(const Function* function,
                                 Callback&& callback) {
  const uint64_t start = function->address();
  // The end address is the last instruction's.
  const uint64_t end = std::max<uint64_t>(function->end_address(), start) + 4;
  ForEachCodePiece(start, end, callback);
}

void Processor::InvalidateCodeRange(uint32_t address, uint32_t length) {
  if (!length) {
    return;
  }
  const uint32_t end = address + length - 1;
  auto global_lock = global_critical_region_.Acquire();
  const uint64_t sweep_count = code_sweep_count_.fetch_add(1) + 1;
  RecordSweptCode(address, length);
  auto forget = [this, address, end](Function* function) {
    if (!function) {
      return;
    }
    // The entry is what a call looks up, but the module would hand back the
    // same already defined symbol and never compile the new code.
    if (function->module()) {
      function->module()->ForgetSymbol(function->address());
    }
    // The dynamic call cache keys a function by its entry, which the range
    // misses for a patch inside it or code compiled under another name.
    if (function->address() < address || function->address() > end) {
      backend_->InvalidateDynamicCalls(function->address(),
                                       function->address());
    }
  };
  for (Function* function : entry_table_.DeleteRange(address, end)) {
    forget(function);
  }
  // Dynamic code compiled under another name for the same memory, and the
  // swept keys for compiles in flight to check.
  const bool compiling = !compile_sweep_counts_.empty();
  if (compiling || !dynamic_code_pieces_.empty()) {
    auto sweep_piece = [&](uint64_t key, uint64_t end_key) {
      if (compiling) {
        if (!compile_sweeps_.empty() &&
            compile_sweeps_.back().count == sweep_count &&
            compile_sweeps_.back().end_key == key) {
          compile_sweeps_.back().end_key = end_key;
        } else {
          compile_sweeps_.push_back({sweep_count, key, end_key});
        }
      }
      // No piece crosses a page, which makes the page's first key the lowest
      // that can overlap.
      auto it = dynamic_code_pieces_.lower_bound(key & ~uint64_t(0xFFF));
      while (it != dynamic_code_pieces_.end() && it->first < end_key) {
        if (it->second.end_key <= key) {
          ++it;
          continue;
        }
        const uint32_t function_address = it->second.function_address;
        it = dynamic_code_pieces_.erase(it);
        for (Function* function :
             entry_table_.DeleteRange(function_address, function_address)) {
          forget(function);
        }
      }
    };
    ForEachCodePiece(address, uint64_t(end) + 1, sweep_piece);
  }
  backend_->InvalidateDynamicCalls(address, end);
}

void Processor::RecordDynamicCode(const Function* function) {
  auto global_lock = global_critical_region_.Acquire();
  ForEachCodePiece(function, [&](uint64_t key, uint64_t end_key) {
    // A recompile of the same function reuses its piece rather than piling up.
    auto [first, last] = dynamic_code_pieces_.equal_range(key);
    auto same = std::find_if(first, last, [function](const auto& existing) {
      return existing.second.function_address == function->address();
    });
    if (same != last) {
      same->second.end_key = std::max(same->second.end_key, end_key);
    } else {
      dynamic_code_pieces_.emplace(
          key, DynamicCodePiece{end_key, function->address()});
    }
  });
}

uint64_t Processor::BeginCompile() {
  const uint64_t sweep_count = code_sweep_count_.load();
  compile_sweep_counts_.insert(sweep_count);
  return sweep_count;
}

void Processor::EndCompile(uint64_t sweep_count) {
  compile_sweep_counts_.erase(compile_sweep_counts_.find(sweep_count));
  // Only sweeps after the oldest compile still in flight began can matter.
  const uint64_t oldest = compile_sweep_counts_.empty()
                              ? UINT64_MAX
                              : *compile_sweep_counts_.begin();
  while (!compile_sweeps_.empty() && compile_sweeps_.front().count <= oldest) {
    compile_sweeps_.pop_front();
  }
}

bool Processor::SweptSince(const Function* function, uint64_t sweep_count) {
  if (compile_sweeps_.empty() || compile_sweeps_.back().count <= sweep_count) {
    return false;
  }
  bool swept = false;
  ForEachCodePiece(function, [&](uint64_t key, uint64_t end_key) {
    // The log is in count order, so only its tail is newer.
    for (auto sweep = compile_sweeps_.rbegin();
         !swept && sweep != compile_sweeps_.rend() &&
         sweep->count > sweep_count;
         ++sweep) {
      swept = sweep->start_key < end_key && key < sweep->end_key;
    }
  });
  return swept;
}

void Processor::RecordSweptCode(uint32_t address, uint32_t length) {
  if (!dynamic_code_enabled_.load()) {
    // Only dynamic code is bounded this way, and nothing prunes the map.
    return;
  }
  // Spans are keyed by physical address, so a range whose pages aren't
  // physically contiguous would claim someone else's memory.
  const uint64_t span_start = CodeRangeKey(address);
  const uint64_t span_end = span_start + length;
  if (CodeRangeKey(address + length - 1) != span_end - 1) {
    return;
  }
  // Spans stay exact rather than merging, since back-to-back blocks must not
  // bound each other. A sweep replaces any span it overlaps, except a single
  // instruction patched past a span's start, which keeps the block's end.
  auto range = swept_code_ranges_.lower_bound(span_start);
  if (range != swept_code_ranges_.begin()) {
    auto previous = range;
    --previous;
    if (previous->second > span_start) {
      if (length == 4 && previous->second >= span_end) {
        return;
      }
      range = previous;
    }
  }
  while (range != swept_code_ranges_.end() && range->first < span_end) {
    range = swept_code_ranges_.erase(range);
  }
  swept_code_ranges_.emplace(span_start, span_end);
}

uint64_t Processor::CodeRangeKey(uint32_t address) {
  const uint32_t kernel_address = memory_->UserModeKernelAddress(address);
  auto heap = memory_->LookupHeap(kernel_address);
  if (heap && heap->heap_type() == HeapType::kGuestPhysical) {
    const uint32_t physical_address =
        memory_->GetPhysicalAddress(kernel_address);
    if (physical_address != UINT32_MAX) {
      return kPhysicalCodeKey | physical_address;
    }
  }
  return kernel_address;
}

uint32_t Processor::SweptCodeEnd(uint32_t address) {
  auto global_lock = global_critical_region_.Acquire();
  const uint64_t key = CodeRangeKey(address);
  auto range = swept_code_ranges_.upper_bound(key);
  if (range == swept_code_ranges_.begin()) {
    return 0;
  }
  --range;
  if (key >= range->second) {
    return 0;
  }
  // The range may be keyed by another address for the same memory, so convert
  // back to this one.
  return address + uint32_t(range->second - key);
}

namespace {
struct PendingDataFault {
  Processor* processor;
  uint32_t pc;
  bool is_store;
  uint32_t address;
  uint64_t host_address;
};
thread_local PendingDataFault pending_data_fault;

[[noreturn]] void GuestDataFaultThunk() {
  const PendingDataFault fault = pending_data_fault;
  auto* thread_state = ThreadState::Get();
  auto* processor = fault.processor;
  if (thread_state && processor) {
    auto* context = thread_state->context();
    if (auto hook = processor->data_fault_hook()) {
      const uint32_t resume_address =
          hook(context, fault.pc, fault.is_store, fault.address);
      if (resume_address) {
        processor->ExecuteRaw(thread_state, resume_address);
        XELOGE(
            "Guest access violation at {:08X}: the code the handler continued "
            "at, {:08X}, returned",
            fault.pc, resume_address);
      }
    }
    if (auto crash_hook = processor->guest_crash_hook()) {
      crash_hook(fault.pc, fault.is_store, fault.host_address);
    }
  }
  while (true) {
    xe::threading::NanoSleep(int64_t(1'000'000'000));
  }
}
}  // namespace

bool Processor::HandleGuestDataFault(Exception* ex,
                                     GuestFunction* guest_function) {
  if (!ex || ex->code() != Exception::Code::kAccessViolation ||
      !guest_function || !data_fault_hook() || !ThreadState::Get()) {
    return false;
  }
  if (is_debugger_attached() || debugging::IsDebuggerAttached()) {
    return false;
  }
  const uint64_t fault_offset =
      ex->fault_address() -
      reinterpret_cast<uint64_t>(memory()->virtual_membase());
  if (fault_offset > UINT32_MAX) {
    return false;
  }
  const uint32_t pc = guest_function->MapMachineCodeToGuestAddress(ex->pc());
  const bool is_store = ex->access_violation_operation() ==
                        Exception::AccessViolationOperation::kWrite;
  XELOGW("Guest {} at {:08X} faulted at {:08X}, delivering it to the guest",
         is_store ? "store" : "load", pc, uint32_t(fault_offset));
  pending_data_fault = {this, pc, is_store, uint32_t(fault_offset),
                        ex->fault_address()};
  DivertToThunk(ex, &GuestDataFaultThunk);
  return true;
}

Function* Processor::ResolveCallTarget(ppc::PPCContext* context,
                                       uint32_t* address) {
  Function* function = ResolveFunction(*address);
  while (!function || !function->is_guest()) {
    const CodeFaultHook hook = code_fault_hook();
    const uint32_t resume_address = hook ? hook(context, *address) : 0;
    if (!resume_address) {
      return nullptr;
    }
    *address = resume_address;
    function = ResolveFunction(*address);
  }
  return function;
}

size_t Processor::ResolveFunctionsInParallel(
    const std::vector<uint32_t>& addresses) {
  if (addresses.empty()) {
    return 0;
  }
  const uint32_t hw_threads = std::thread::hardware_concurrency();
  const size_t worker_count = std::min<size_t>(
      addresses.size(),
      std::clamp<uint32_t>(hw_threads ? hw_threads : 4u, 1u, 8u));
  if (worker_count <= 1 || addresses.size() < 8) {
    size_t resolved = 0;
    for (uint32_t addr : addresses) {
      if (ResolveFunction(addr)) {
        ++resolved;
      }
    }
    return resolved;
  }
  std::atomic<size_t> next_index{0};
  std::atomic<size_t> resolved_count{0};
  auto worker_fn = [&]() {
    while (true) {
      const size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
      if (idx >= addresses.size()) {
        break;
      }
      if (ResolveFunction(addresses[idx])) {
        resolved_count.fetch_add(1, std::memory_order_relaxed);
      }
    }
  };
  std::vector<std::thread> workers;
  workers.reserve(worker_count - 1);
  for (size_t w = 1; w < worker_count; ++w) {
    workers.emplace_back(worker_fn);
  }
  worker_fn();
  for (auto& w : workers) {
    w.join();
  }
  return resolved_count.load(std::memory_order_relaxed);
}

void Processor::SetJitProfileFilter(const Module* module, uint32_t low_address,
                                    uint32_t high_address) {
  std::lock_guard<std::mutex> lock(jprof_mutex_);
  jprof_module_ = module;
  jprof_low_addr_ = low_address;
  jprof_high_addr_ = high_address;
  if (!module) {
    jprof_pending_addresses_.clear();
  }
  jprof_filter_active_.store(module != nullptr && low_address < high_address,
                             std::memory_order_release);
}

void Processor::DrainJitProfileAddresses(std::vector<uint32_t>& out) {
  std::lock_guard<std::mutex> lock(jprof_mutex_);
  if (jprof_pending_addresses_.empty()) {
    return;
  }
  out.insert(out.end(), jprof_pending_addresses_.begin(),
             jprof_pending_addresses_.end());
  jprof_pending_addresses_.clear();
}

Function* Processor::ResolveFunction(uint32_t address) {
  Entry* entry;
  Entry::Status status = entry_table_.GetOrCreate(address, &entry);
  if (status == Entry::STATUS_NEW) {
    // Needs to be generated. We have the 'lock' on it and must do so now.
    Module* module = LookupModule(address);
    // A sweep of dynamic code while it compiles means the compile may have
    // read the old code, so it runs again. Code of a loaded module doesn't,
    // since its loader set up some of its symbols and a new symbol would lack
    // that.
    const bool dynamic = module && module == dynamic_code_module_.get();
    uint64_t sweep_count = 0;
    if (dynamic) {
      auto global_lock = global_critical_region_.Acquire();
      sweep_count = BeginCompile();
    }
    constexpr uint32_t kMaxCompileAttempts = 4;
    for (uint32_t attempt = 1;; ++attempt) {
      const bool vscr_at_start = vscr_sat_observable();
      // Grab symbol declaration.
      auto function = module ? LookupFunction(module, address) : nullptr;
      const bool defined = function && DemandFunction(function);

      if (defined) {
        // only add it to the list of resolved functions if resolving succeeded
        auto xexmod = dynamic_cast<XexModule*>(module);
        if (xexmod) {
          auto addr_flags = xexmod->GetInstructionAddressFlags(address);
          if (addr_flags) {
            InfoCacheFlags bits{};
            bits.was_resolved = 1;
            AtomicSetInfoCacheFlags(addr_flags, bits);
          }
        }
      }

      // A sweep must not land between the check and the publish, nor find
      // dynamic code ready before its pieces are recorded.
      auto global_lock = global_critical_region_.Acquire();
      bool swept = false;
      if (dynamic) {
        swept = defined && SweptSince(function, sweep_count);
        EndCompile(sweep_count);
      }
      const bool vscr_stale =
          defined && !vscr_at_start && vscr_sat_observable();
      if (!defined) {
        entry_table_.MarkFailed(entry);
        return nullptr;
      }
      if (swept || vscr_stale) {
        // The module would hand back the same already defined symbol.
        module->ForgetSymbol(address);
        if (attempt < kMaxCompileAttempts) {
          if (dynamic) {
            sweep_count = BeginCompile();
          }
          continue;
        }
        // Code the guest keeps rewriting runs once for the callers waiting on
        // it, and the next call compiles it again. The count tells those that
        // cache it to drop it.
        entry_table_.MarkReady(entry, function, function->end_address());
        entry_table_.Delete(address);
        code_sweep_count_.fetch_add(1);
        return function;
      }
      entry_table_.MarkReady(entry, function, function->end_address());
      if (dynamic) {
        RecordDynamicCode(function);
      } else if (jprof_filter_active_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> jprof_lock(jprof_mutex_);
        if (module == jprof_module_ && !(address & 3) &&
            address >= jprof_low_addr_ && address < jprof_high_addr_) {
          jprof_pending_addresses_.push_back(address);
        }
      }
      return function;
    }
  }
  if (status == Entry::STATUS_READY) {
    // Ready to use.
    return entry->function;
  } else {
    // Failed or bad state.
    return nullptr;
  }
}
Module* Processor::LookupModule(uint32_t address) {
  auto global_lock = global_critical_region_.Acquire();
  // TODO(benvanik): sort by code address (if contiguous) so can bsearch.
  // TODO(benvanik): cache last module low/high, as likely to be in there.
  for (const auto& module : modules_) {
    if (module->ContainsAddress(address)) {
      return module.get();
    }
  }
  if (dynamic_code_module_ && dynamic_code_module_->ContainsAddress(address)) {
    return dynamic_code_module_.get();
  }
  return nullptr;
}

void Processor::InvalidateCompiledFunctionsForVscr() {
  std::vector<uint32_t> forgotten_addresses;
  {
    auto global_lock = global_critical_region_.Acquire();
    code_sweep_count_.fetch_add(1, std::memory_order_seq_cst);
    for (Function* function : entry_table_.DeleteRange(0u, 0xFFFFFFFFu)) {
      if (!function || !function->is_guest()) {
        continue;
      }
      if (function->module() && function->module() != builtin_module_) {
        function->module()->ForgetSymbol(function->address());
        forgotten_addresses.push_back(function->address());
      }
    }
  }
  if (backend_ && !forgotten_addresses.empty()) {
    for (uint32_t addr : forgotten_addresses) {
      backend_->InvalidateDynamicCalls(addr, addr);
    }
  }
  if (!forgotten_addresses.empty()) {
    XELOGI(
        "Processor: invalidated {} compiled guest function(s) after late "
        "VSCR[SAT] observability transition",
        forgotten_addresses.size());
  }
}

void Processor::OnModuleReadsVscr() {
  bool need_invalidation = false;
  {
    auto global_lock = global_critical_region_.Acquire();
    need_invalidation =
        !vscr_sat_observable_.exchange(true, std::memory_order_acq_rel);
  }
  if (need_invalidation) {
    InvalidateCompiledFunctionsForVscr();
  }
}

void Processor::EnableDynamicCode() {
  bool need_invalidation = false;
  {
    auto global_lock = global_critical_region_.Acquire();
    if (!dynamic_code_module_) {
      dynamic_code_module_ = std::make_unique<DynamicCodeModule>(this);
    }
    const bool was_dynamic_code_enabled =
        dynamic_code_enabled_.exchange(true, std::memory_order_acq_rel);
    const bool was_vscr_observable =
        vscr_sat_observable_.load(std::memory_order_acquire);
    vscr_sat_observable_.store(true, std::memory_order_release);
    // Invalidate pre-compiled guest functions (e.g. tail-only A64 functions
    // compiled with uses_stackpoints_=false) on dynamic_code_enabled_:
    // false -> true regardless of whether vscr_sat_observable_ was already
    // true (P2-2).
    need_invalidation = !was_dynamic_code_enabled || !was_vscr_observable;
  }
  if (need_invalidation) {
    InvalidateCompiledFunctionsForVscr();
  }
}

void Processor::BeginVscrSatCensus() {
  vscr_sat_observable_.store(true, std::memory_order_release);
}

void Processor::FinishVscrSatCensus() {
  auto global_lock = global_critical_region_.Acquire();
  bool observable = !cvars::vscr_sat_census ||
                    dynamic_code_enabled_.load(std::memory_order_acquire);
  bool saw_xex = false;
  if (!observable) {
    constexpr std::string_view kTrampolineSuffix = "_trampoline";
    for (const auto& module : modules_) {
      if (module.get() == builtin_module_) {
        continue;
      }
      if (auto* xex = dynamic_cast<XexModule*>(module.get())) {
        if (xex->is_patch()) {
          continue;
        }
        saw_xex = true;
        if (xex->ReadsVscr()) {
          observable = true;
          break;
        }
        continue;
      }
      // KernelModule registers non-executable "*_trampoline" RawModules that
      // only emit `sc; blr` import stubs and never execute guest mfvscr.
      // Any other non-XEX module (e.g. ElfModule or executable RawModule)
      // remains conservative.
      const std::string& mod_name = module->name();
      const bool is_kernel_trampoline =
          !module->is_executable() &&
          mod_name.size() >= kTrampolineSuffix.size() &&
          mod_name.compare(mod_name.size() - kTrampolineSuffix.size(),
                           kTrampolineSuffix.size(), kTrampolineSuffix) == 0;
      if (is_kernel_trampoline) {
        continue;
      }
      observable = true;
      break;
    }
    if (!saw_xex) {
      observable = true;
    }
  }
  vscr_sat_observable_.store(observable, std::memory_order_release);
  XELOGI("Processor: VSCR[SAT] census complete (observable={}, census={})",
         observable ? "true" : "false",
         cvars::vscr_sat_census ? "on" : "off");
}

Function* Processor::LookupFunction(uint32_t address) {
  // TODO(benvanik): fast reject invalid addresses/log errors.

  // Find the module that contains the address.
  Module* code_module = LookupModule(address);

  if (!code_module) {
    // No module found that could contain the address.
    return nullptr;
  }

  return LookupFunction(code_module, address);
}

Function* Processor::LookupFunction(Module* module, uint32_t address) {
  // Atomic create/lookup symbol in module.
  // If we get back the NEW flag we must declare it now.
  Function* function = nullptr;
  auto symbol_status = module->DeclareFunction(address, &function);
  if (symbol_status == Symbol::Status::kNew) {
    // Symbol is undeclared, so declare now.
    assert_true(function->is_guest());
    if (!frontend_->DeclareFunction(static_cast<GuestFunction*>(function))) {
      function->set_status(Symbol::Status::kFailed);
      return nullptr;
    }
    function->set_status(Symbol::Status::kDeclared);
  }
  return function;
}

bool Processor::DemandFunction(Function* function) {
  // Lock function for generation. If it's already being generated
  // by another thread this will block and return DECLARED.
  auto module = function->module();
  auto symbol_status = module->DefineFunction(function);
  if (symbol_status == Symbol::Status::kNew) {
    // Symbol is undefined, so define now.
    assert_true(function->is_guest());
    if (!frontend_->DefineFunction(static_cast<GuestFunction*>(function),
                                   debug_info_flags_)) {
      function->set_status(Symbol::Status::kFailed);
      return false;
    }

    // Before we give the symbol back to the rest, let the debugger know.
    OnFunctionDefined(function);

    function->set_status(Symbol::Status::kDefined);
    symbol_status = function->status();
  }

  if (symbol_status == Symbol::Status::kFailed) {
    // Symbol likely failed.
    return false;
  }

  return true;
}

bool Processor::Execute(ThreadState* thread_state, uint32_t address) {
  SCOPE_profile_cpu_f("cpu");

  // Attempt to get the function.
  auto function = ResolveFunction(address);
  if (!function) {
    // Symbol not found in any module.
    XELOGCPU("Execute({:08X}): failed to find function", address);
    return false;
  }

  auto context = thread_state->context();

  // Pad out stack a bit, as some games seem to overwrite the caller by about
  // 16 to 32b.
  context->r[1] -= 64 + 112;

  // This could be set to anything to give us a unique identifier to track
  // re-entrancy/etc.
  uint64_t previous_lr = context->lr;
  context->lr = 0xBCBCBCBC;

  // Execute the function.
  auto result = function->Call(thread_state, uint32_t(context->lr));

  context->lr = previous_lr;
  context->r[1] += 64 + 112;

  return result;
}

bool Processor::ExecuteRaw(ThreadState* thread_state, uint32_t address) {
  SCOPE_profile_cpu_f("cpu");

  // Attempt to get the function.
  auto function = ResolveFunction(address);
  if (!function) {
    // Symbol not found in any module.
    XELOGCPU("Execute({:08X}): failed to find function", address);
    return false;
  }

  return function->Call(thread_state, 0xBCBCBCBC);
}

uint64_t Processor::Execute(ThreadState* thread_state, uint32_t address,
                            uint64_t args[], size_t arg_count) {
  SCOPE_profile_cpu_f("cpu");

  auto context = thread_state->context();
  for (size_t i = 0; i < std::min(arg_count, static_cast<size_t>(8)); ++i) {
    context->r[3 + i] = args[i];
  }

  if (arg_count > 7) {
    // Rest of the arguments go on the stack.
    // FIXME: This assumes arguments are 32 bits!
    auto stack_arg_base =
        memory()->TranslateVirtual((uint32_t)context->r[1] + 0x54 - (64 + 112));
    for (size_t i = 0; i < arg_count - 8; i++) {
      xe::store_and_swap<uint32_t>(stack_arg_base + (i * 8),
                                   (uint32_t)args[i + 8]);
    }
  }

  if (!Execute(thread_state, address)) {
    return 0xDEADBABE;
  }
  return context->r[3];
}

bool Processor::Save(ByteStream* stream) {
  stream->Write(kProcessorSaveSignature);
  if (backend_ && !backend_->Save(stream)) {
    return false;
  }
  return true;
}

bool Processor::Restore(ByteStream* stream) {
  if (stream->Read<uint32_t>() != kProcessorSaveSignature ||
      stream->has_error()) {
    XELOGE("Processor::Restore - Invalid magic value!");
    return false;
  }
  if (backend_ && !backend_->Restore(stream)) {
    XELOGE("Processor::Restore - Backend restore failed!");
    return false;
  }

  {
    auto global_lock = global_critical_region_.Acquire();
    // Invalidate any compiled dynamic-code functions before Memory::Restore
    // overwrites guest RAM so stale JIT code, indirection slots, and patched
    // direct-call / PIC sites targeting or owned by dynamic code are never
    // executed post-restore. Runs in O(|dynamic_code_pieces_|) and leaves
    // static XEX PIC sites warm when dynamic code is not in use.
    if (dynamic_code_enabled_.load(std::memory_order_acquire) ||
        !dynamic_code_pieces_.empty()) {
      code_sweep_count_.fetch_add(1, std::memory_order_seq_cst);
      std::vector<uint32_t> dynamic_addrs;
      dynamic_addrs.reserve(dynamic_code_pieces_.size());
      for (const auto& kv : dynamic_code_pieces_) {
        dynamic_addrs.push_back(kv.second.function_address);
      }
      dynamic_code_pieces_.clear();
      swept_code_ranges_.clear();
      std::sort(dynamic_addrs.begin(), dynamic_addrs.end());
      dynamic_addrs.erase(std::unique(dynamic_addrs.begin(),
                                      dynamic_addrs.end()),
                          dynamic_addrs.end());
      for (uint32_t addr : dynamic_addrs) {
        for (Function* function : entry_table_.DeleteRange(addr, addr)) {
          if (function && function->module()) {
            function->module()->ForgetSymbol(function->address());
          }
        }
        if (backend_) {
          backend_->InvalidateDynamicCalls(addr, addr);
        }
      }
    }

    // Clear cached thread data for zombie threads.
    std::vector<uint32_t> to_delete;
    for (auto& it : thread_debug_infos_) {
      if (it.second->state == ThreadDebugInfo::State::kZombie) {
        it.second->thread_handle = 0;
        to_delete.push_back(it.first);
      }
    }
    for (uint32_t thread_id : to_delete) {
      thread_debug_infos_.erase(thread_id);
    }
  }

  return stream->ok();
}

uint8_t* Processor::AllocateFunctionTraceData(size_t size) {
  if (!functions_trace_file_) {
    return nullptr;
  }
  return functions_trace_file_->Allocate(size);
}

void Processor::OnFunctionDefined(Function* function) {
  auto global_lock = global_critical_region_.Acquire();
  for (auto breakpoint : breakpoints_) {
    if (breakpoint->address_type() == Breakpoint::AddressType::kGuest) {
      if (function->ContainsAddress(breakpoint->guest_address())) {
        if (breakpoint->is_installed()) {
          backend_->InstallBreakpoint(breakpoint, function);
        }
      }
    }
  }
}

void Processor::OnThreadCreated(uint32_t thread_handle,
                                ThreadState* thread_state, Thread* thread) {
  auto global_lock = global_critical_region_.Acquire();
  auto thread_info = std::make_unique<ThreadDebugInfo>();
  thread_info->thread_id = thread_state->thread_id();
  thread_info->thread = thread;
  thread_info->state = ThreadDebugInfo::State::kAlive;
  thread_info->suspended = false;
  thread_info->thread_handle = thread_handle;
  thread_debug_infos_.emplace(thread_info->thread_id, std::move(thread_info));
}

void Processor::OnThreadExit(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  auto it = thread_debug_infos_.find(thread_id);
  if (it == thread_debug_infos_.end()) {
    XELOGW("Processor::OnThreadExit ignored unknown thread {:08X}", thread_id);
    return;
  }
  auto thread_info = it->second.get();
  thread_info->state = ThreadDebugInfo::State::kExited;
}

void Processor::OnThreadDestroyed(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  auto it = thread_debug_infos_.find(thread_id);
  if (it == thread_debug_infos_.end()) {
    XELOGW("Processor::OnThreadDestroyed ignored unknown thread {:08X}",
           thread_id);
    return;
  }
  it->second->thread_handle = 0;
  thread_debug_infos_.erase(it);
}

void Processor::OnThreadEnteringWait(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  auto it = thread_debug_infos_.find(thread_id);
  assert_true(it != thread_debug_infos_.end());
  auto thread_info = it->second.get();
  thread_info->state = ThreadDebugInfo::State::kWaiting;
}

void Processor::OnThreadLeavingWait(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  auto it = thread_debug_infos_.find(thread_id);
  assert_true(it != thread_debug_infos_.end());
  auto thread_info = it->second.get();
  if (thread_info->state == ThreadDebugInfo::State::kWaiting) {
    thread_info->state = ThreadDebugInfo::State::kAlive;
  }
}

std::vector<ThreadDebugInfo*> Processor::QueryThreadDebugInfos() {
  auto global_lock = global_critical_region_.Acquire();
  std::vector<ThreadDebugInfo*> result;
  for (auto& it : thread_debug_infos_) {
    result.push_back(it.second.get());
  }
  return result;
}

ThreadDebugInfo* Processor::QueryThreadDebugInfo(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  const auto& it = thread_debug_infos_.find(thread_id);
  if (it == thread_debug_infos_.end()) {
    return nullptr;
  }
  return it->second.get();
}

void Processor::AddBreakpoint(Breakpoint* breakpoint) {
  auto global_lock = global_critical_region_.Acquire();

  // Add to breakpoints map.
  breakpoints_.push_back(breakpoint);

  if (execution_state_ == ExecutionState::kRunning) {
    breakpoint->Resume();
  }
}

void Processor::RemoveBreakpoint(Breakpoint* breakpoint) {
  auto global_lock = global_critical_region_.Acquire();

  // Uninstall (if needed).
  if (execution_state_ == ExecutionState::kRunning) {
    breakpoint->Suspend();
  }

  // Remove from breakpoint map.
  auto it = std::find(breakpoints_.begin(), breakpoints_.end(), breakpoint);
  breakpoints_.erase(it);
}

Breakpoint* Processor::FindBreakpoint(uint32_t address) {
  auto global_lock = global_critical_region_.Acquire();
  for (auto breakpoint : breakpoints_) {
    if (breakpoint->address() == address) {
      return breakpoint;
    }
  }
  return nullptr;
}

void Processor::set_debug_listener(DebugListener* debug_listener) {
  if (debug_listener == debug_listener_) {
    return;
  }
  if (debug_listener_) {
    // Detach old debug listener.
    debug_listener_->OnDetached();
    debug_listener_ = nullptr;
  }
  if (debug_listener) {
    debug_listener_ = debug_listener;
  } else {
    if (execution_state_ == ExecutionState::kPaused) {
      XELOGI("Debugger detaching while execution is paused; continuing...");
      Continue();
    }
  }
}

void Processor::DemandDebugListener() {
  if (debug_listener_) {
    // Already present.
    debug_listener_->OnFocus();
    return;
  }
  if (!debug_listener_handler_) {
    XELOGE("Debugger demanded a listener but no handler was registered.");
    xe::debugging::Break();
    return;
  }
  set_debug_listener(debug_listener_handler_(this));
}

bool Processor::OnThreadBreakpointHit(Exception* ex) {
  auto global_lock = global_critical_region_.Acquire();

  // Suspend all threads (but ourselves).
  SuspendAllThreads();

  // Lookup thread info block.
  auto it = thread_debug_infos_.find(ThreadState::GetThreadID());
  if (it == thread_debug_infos_.end()) {
    // Not found - exception on a thread we don't know about?
    assert_always("UD2 on a thread we don't track");
    return false;
  }
  auto thread_info = it->second.get();

  // Run through and uninstall all breakpoint UD2s to get us back to a clean
  // state.
  if (execution_state_ != ExecutionState::kStepping) {
    SuspendAllBreakpoints();
  }

  // Update all thread states with their latest values, using the context we
  // got from the exception instead of a sampled value (as it would just show
  // the exception handler).
  UpdateThreadExecutionStates(thread_info->thread_id, ex->thread_context());

  // Walk the captured thread stack and look for breakpoints at any address in
  // the stack. We just look for the first one.
  Breakpoint* breakpoint = nullptr;
  for (size_t i = 0; i < thread_info->frames.size(); ++i) {
    auto& frame = thread_info->frames[i];
    for (auto scan_breakpoint : breakpoints_) {
      if ((scan_breakpoint->address_type() == Breakpoint::AddressType::kGuest &&
           scan_breakpoint->guest_address() == frame.guest_pc) ||
          (scan_breakpoint->address_type() == Breakpoint::AddressType::kHost &&
           scan_breakpoint->host_address() == frame.host_pc) ||
          scan_breakpoint->ContainsHostAddress(frame.host_pc)) {
        breakpoint = scan_breakpoint;
        break;
      }
    }
    if (breakpoint) {
      breakpoint->OnHit(thread_info, frame.host_pc);
      break;
    }
  }

  // We are waiting on the debugger now. Either wait for it to continue, add a
  // new step, or direct us somewhere else.
  // The debugger will ResumeAllThreads or just resume us (depending on what
  // it wants to do).
  execution_state_ = ExecutionState::kPaused;
  thread_info->suspended = true;

  // Must unlock, or we will deadlock.
  global_lock.unlock();

  if (debug_listener_) {
    debug_listener_->OnExecutionPaused();
  }

  thread_info->thread->thread()->Suspend();

  // Apply thread context changes.
  // TODO(benvanik): apply to all threads?
#if XE_ARCH_AMD64
  ex->set_resume_pc(thread_info->host_context.rip);
#elif XE_ARCH_ARM64
  ex->set_resume_pc(thread_info->host_context.pc);
#else
#error Instruction pointer not specified for the target CPU architecture.
#endif  // XE_ARCH

  // Resume execution.
  return true;
}

void Processor::OnStepCompleted(ThreadDebugInfo* thread_info) {
  auto global_lock = global_critical_region_.Acquire();
  execution_state_ = ExecutionState::kPaused;

  // Unlock before notifying to avoid deadlock with debugger stub.
  global_lock.unlock();

  if (debug_listener_) {
    debug_listener_->OnExecutionPaused();
  }

  // Note that we stay suspended.
}

bool Processor::OnUnhandledException(Exception* ex) {
  // If we have no listener return right away.
  // TODO(benvanik): DemandDebugListener()?
  if (!debug_listener_) {
    return false;
  }

  // Only pause on exceptions when debugging is explicitly enabled.
  // Without --debug flag, let the exception propagate normally.
  if (!cvars::debug) {
    return false;
  }

  // If this isn't a managed thread, fail - let VS handle it for now.
  if (!Thread::IsInThread()) {
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // Suspend all guest threads (but this one).
  SuspendAllThreads();

  UpdateThreadExecutionStates(Thread::GetCurrentThreadId(),
                              ex->thread_context());

  // Stop and notify the listener.
  if (execution_state_ != ExecutionState::kRunning) {
    global_lock.unlock();
    Thread::GetCurrentThread()->thread()->Suspend();
    return true;
  }
  execution_state_ = ExecutionState::kPaused;

  // Notify debugger that execution stopped.
  debug_listener_->OnUnhandledException(ex);
  debug_listener_->OnExecutionPaused();

  // Unlock before suspending to avoid deadlock with debugger stub.
  global_lock.unlock();
  Thread::GetCurrentThread()->thread()->Suspend();

  return true;
}

void Processor::ShowDebugger() {
  if (debug_listener_) {
    debug_listener_->OnFocus();
  } else {
    DemandDebugListener();
  }
}

bool Processor::SuspendAllThreads() {
  auto global_lock = global_critical_region_.Acquire();
  for (auto& it : thread_debug_infos_) {
    auto thread_info = it.second.get();
    if (thread_info->suspended) {
      // Already suspended - ignore.
      continue;
    } else if (thread_info->state == ThreadDebugInfo::State::kZombie ||
               thread_info->state == ThreadDebugInfo::State::kExited) {
      // Thread is dead and cannot be suspended - ignore.
      continue;
    } else if (Thread::IsInThread() &&
               thread_info->thread_id == Thread::GetCurrentThreadId()) {
      // Can't suspend ourselves.
      continue;
    }
    auto thread = thread_info->thread;
    if (!thread->can_debugger_suspend()) {
      // Thread is a host thread, and we aren't suspending those (for now).
      continue;
    }
    bool did_suspend = thread->thread()->Suspend(nullptr);
    assert_true(did_suspend);
    thread_info->suspended = true;
  }
  return true;
}

bool Processor::ResumeThread(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  auto it = thread_debug_infos_.find(thread_id);
  if (it == thread_debug_infos_.end()) {
    return false;
  }
  auto thread_info = it->second.get();
  assert_true(thread_info->suspended);
  assert_false(thread_info->state == ThreadDebugInfo::State::kExited ||
               thread_info->state == ThreadDebugInfo::State::kZombie);
  thread_info->suspended = false;
  auto thread = thread_info->thread;
  return thread->thread()->Resume();
}

bool Processor::ResumeAllThreads() {
  auto global_lock = global_critical_region_.Acquire();
  for (auto& it : thread_debug_infos_) {
    auto thread_info = it.second.get();
    if (!thread_info->suspended) {
      // Not suspended by us - ignore.
      continue;
    } else if (thread_info->state == ThreadDebugInfo::State::kZombie ||
               thread_info->state == ThreadDebugInfo::State::kExited) {
      // Thread is dead and cannot be resumed - ignore.
      continue;
    } else if (Thread::IsInThread() &&
               thread_info->thread_id == Thread::GetCurrentThreadId()) {
      // Can't resume ourselves.
      continue;
    }
    auto thread = thread_info->thread;
    if (!thread->can_debugger_suspend()) {
      // Thread is a host thread, and we aren't suspending those (for now).
      continue;
    }
    thread_info->suspended = false;
    bool did_resume = thread->thread()->Resume();
    assert_true(did_resume);
  }
  return true;
}

void Processor::UpdateThreadExecutionStates(
    uint32_t override_thread_id, HostThreadContext* override_context) {
  auto global_lock = global_critical_region_.Acquire();
  uint64_t frame_host_pcs[64];
  xe::cpu::StackFrame cpu_frames[64];
  for (auto& it : thread_debug_infos_) {
    auto thread_info = it.second.get();
    auto thread = thread_info->thread;
    if (!thread) {
      continue;
    }

    // Grab PPC context.
    // Note that this is only up to date if --store_all_context_values is
    // enabled (or --debug).
    if (thread->can_debugger_suspend()) {
      std::memcpy(&thread_info->guest_context,
                  thread->thread_state()->context(),
                  sizeof(thread_info->guest_context));
    }

    // Grab stack trace and X64 context then resolve all symbols.
    uint64_t hash;
    HostThreadContext* in_host_context = nullptr;
    if (override_thread_id == thread_info->thread_id) {
      // If we were passed an override context we use that. Otherwise, ask the
      // stack walker for a new context.
      in_host_context = override_context;
    }
    size_t count = stack_walker_->CaptureStackTrace(
        thread->thread()->native_handle(), frame_host_pcs, 0,
        xe::countof(frame_host_pcs), in_host_context,
        &thread_info->host_context, &hash);
    stack_walker_->ResolveStack(frame_host_pcs, cpu_frames, count);
    thread_info->frames.resize(count);
    for (size_t i = 0; i < count; ++i) {
      auto& cpu_frame = cpu_frames[i];
      auto& frame = thread_info->frames[i];
      frame.host_pc = cpu_frame.host_pc;
      frame.host_function_address = cpu_frame.host_symbol.address;
      frame.guest_pc = cpu_frame.guest_pc;
      frame.guest_function_address = 0;
      frame.guest_function = nullptr;
      auto function = cpu_frame.guest_symbol.function;
      if (cpu_frame.type == cpu::StackFrame::Type::kGuest && function) {
        frame.guest_function_address = function->address();
        frame.guest_function = function;
      } else {
        std::strncpy(frame.name, cpu_frame.host_symbol.name,
                     xe::countof(frame.name));
        frame.name[xe::countof(frame.name) - 1] = 0;
      }
    }
  }
}

void Processor::SuspendAllBreakpoints() {
  auto global_lock = global_critical_region_.Acquire();
  for (auto breakpoint : breakpoints_) {
    breakpoint->Suspend();
  }
}

void Processor::ResumeAllBreakpoints() {
  auto global_lock = global_critical_region_.Acquire();
  for (auto breakpoint : breakpoints_) {
    breakpoint->Resume();
  }
}

void Processor::Pause() {
  {
    auto global_lock = global_critical_region_.Acquire();
    assert_true(execution_state_ == ExecutionState::kRunning);
    SuspendAllThreads();
    SuspendAllBreakpoints();
    UpdateThreadExecutionStates();
    execution_state_ = ExecutionState::kPaused;
    if (debug_listener_) {
      debug_listener_->OnExecutionPaused();
    }
  }
  DemandDebugListener();
}

void Processor::Continue() {
  auto global_lock = global_critical_region_.Acquire();
  if (execution_state_ == ExecutionState::kRunning) {
    return;
  } else if (execution_state_ == ExecutionState::kStepping) {
    assert_always("cancel stepping not done yet");
  }
  execution_state_ = ExecutionState::kRunning;
  ResumeAllBreakpoints();
  ResumeAllThreads();

  if (debug_listener_) {
    debug_listener_->OnExecutionContinued();
  }
}

void Processor::StepHostInstruction(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  assert_true(execution_state_ == ExecutionState::kPaused);
  execution_state_ = ExecutionState::kStepping;

  auto thread_info = QueryThreadDebugInfo(thread_id);
  uint64_t new_host_pc = backend_->CalculateNextHostInstruction(
      thread_info, thread_info->frames[0].host_pc);

  assert_null(thread_info->step_breakpoint.get());
  thread_info->step_breakpoint.reset(
      new Breakpoint(this, Breakpoint::AddressType::kHost, new_host_pc,
                     [this, thread_info](Breakpoint* breakpoint,
                                         ThreadDebugInfo* breaking_thread_info,
                                         uint64_t host_address) {
                       if (thread_info != breaking_thread_info) {
                         assert_always("Step in another thread?");
                       }
                       // Our step request has completed. Remove the breakpoint
                       // and fire event.
                       breakpoint->Suspend();
                       RemoveBreakpoint(breakpoint);
                       thread_info->step_breakpoint.reset();
                       OnStepCompleted(thread_info);
                     }));

  // Add to front of breakpoints map, so this should get evaluated first
  breakpoints_.insert(breakpoints_.begin(), thread_info->step_breakpoint.get());

  thread_info->step_breakpoint->Resume();

  // ResumeAllBreakpoints();
  ResumeThread(thread_id);
}

void Processor::StepGuestInstruction(uint32_t thread_id) {
  auto global_lock = global_critical_region_.Acquire();
  assert_true(execution_state_ == ExecutionState::kPaused);
  execution_state_ = ExecutionState::kStepping;

  auto thread_info = QueryThreadDebugInfo(thread_id);

  uint32_t next_pc = CalculateNextGuestInstruction(
      thread_info, thread_info->frames[0].guest_pc);

  assert_null(thread_info->step_breakpoint.get());
  thread_info->step_breakpoint.reset(
      new Breakpoint(this, Breakpoint::AddressType::kGuest, next_pc,
                     [this, thread_info](Breakpoint* breakpoint,
                                         ThreadDebugInfo* breaking_thread_info,
                                         uint64_t host_address) {
                       if (thread_info != breaking_thread_info) {
                         assert_always("Step in another thread?");
                       }
                       // Our step request has completed. Remove the breakpoint
                       // and fire event.
                       breakpoint->Suspend();
                       RemoveBreakpoint(breakpoint);
                       thread_info->step_breakpoint.reset();
                       OnStepCompleted(thread_info);
                     }));

  // Add to front of breakpoints map, so this should get evaluated first
  breakpoints_.insert(breakpoints_.begin(), thread_info->step_breakpoint.get());

  thread_info->step_breakpoint->Resume();

  // ResumeAllBreakpoints();
  ResumeThread(thread_id);
}

bool Processor::StepToGuestAddress(uint32_t thread_id, uint32_t pc) {
  auto functions = FindFunctionsWithAddress(pc);
  if (functions.empty()) {
    // Function hasn't been generated yet. Generate it.
    if (!ResolveFunction(pc)) {
      XELOGE(
          "Processor::StepToAddress({:08X}) - Function could not be resolved",
          pc);
      return false;
    }
  }

  // Instruct the thread to step forwards.
  threading::Fence fence;
  cpu::Breakpoint bp(
      this, Breakpoint::AddressType::kGuest, pc,
      [&fence](Breakpoint* breakpoint, ThreadDebugInfo* thread_info,
               uint64_t host_address) { fence.Signal(); });
  bp.Resume();

  // HACK
  auto thread_info = QueryThreadDebugInfo(thread_id);
  uint32_t suspend_count = 1;
  while (suspend_count) {
    thread_info->thread->thread()->Resume(&suspend_count);
  }

  fence.Wait();
  bp.Suspend();

  return true;
}

uint32_t Processor::StepIntoGuestBranchTarget(uint32_t thread_id, uint32_t pc) {
  xe::cpu::ppc::PPCDecodeData d;
  d.address = pc;
  d.code = xe::load_and_swap<uint32_t>(memory()->TranslateVirtual(d.address));
  auto opcode = xe::cpu::ppc::LookupOpcode(d.code);

  // Must be on a branch.
  assert_true(xe::cpu::ppc::GetOpcodeInfo(opcode).group ==
              xe::cpu::ppc::PPCOpcodeGroup::kB);

  auto thread_info = QueryThreadDebugInfo(thread_id);
  auto thread = thread_info->thread;
  auto context = thread->thread_state()->context();

  if (d.code == 0x4E800020) {
    // blr
    uint32_t nia = uint32_t(context->lr);
    StepToGuestAddress(thread_id, nia);
    pc = nia;
  } else if (d.code == 0x4E800420) {
    // bctr
    uint32_t nia = uint32_t(context->ctr);
    StepToGuestAddress(thread_id, nia);
    pc = nia;
  } else if (opcode == PPCOpcode::bx) {
    // bx
    uint32_t nia = d.I.ADDR();
    StepToGuestAddress(thread_id, nia);
    pc = nia;
  } else if (opcode == PPCOpcode::bcx || opcode == PPCOpcode::bcctrx ||
             opcode == PPCOpcode::bclrx) {
    threading::Fence fence;
    auto callback = [&fence, &pc](Breakpoint* breakpoint,
                                  ThreadDebugInfo* thread_info,
                                  uint64_t host_address) {
      pc = breakpoint->guest_address();
      fence.Signal();
    };

    cpu::Breakpoint bpf(this, Breakpoint::AddressType::kGuest, pc + 4,
                        callback);
    bpf.Resume();

    uint32_t nia = 0;
    if (opcode == PPCOpcode::bcx) {
      // bcx
      nia = d.B.ADDR();
    } else if (opcode == PPCOpcode::bcctrx) {
      // bcctrx
      nia = uint32_t(context->ctr);
    } else if (opcode == PPCOpcode::bclrx) {
      // bclrx
      nia = uint32_t(context->lr);
    }

    cpu::Breakpoint bpt(this, Breakpoint::AddressType::kGuest, nia, callback);
    bpt.Resume();

    // HACK
    uint32_t suspend_count = 1;
    while (suspend_count) {
      thread->thread()->Resume(&suspend_count);
    }

    fence.Wait();
    bpt.Suspend();
    bpf.Suspend();
  }

  return pc;
}

uint32_t Processor::StepToGuestSafePoint(uint32_t thread_id, bool ignore_host) {
  // This cannot be done if we're the calling thread!
  if (thread_id == ThreadState::GetThreadID()) {
    assert_always(
        "Processor::StepToSafePoint(): target thread is the calling thread!");
    return 0;
  }
  auto thread_info = QueryThreadDebugInfo(thread_id);
  if (!thread_info || !thread_info->thread) {
    return 0;
  }
  auto thread = thread_info->thread;
  if (!thread->thread()) {
    // Cooperative fiber threads have no underlying OS Thread*;
    // GuestScheduler::Pause() already parked them at a safepoint or yield.
    auto* ctx =
        thread->thread_state() ? thread->thread_state()->context() : nullptr;
    if (!ctx) {
      return 0;
    }
    return ctx->last_safepoint_pc ? ctx->last_safepoint_pc : uint32_t(ctx->lr);
  }

  // Now the fun part begins: Registers are only guaranteed to be synchronized
  // with the PPC context at a basic block boundary. Unfortunately, we most
  // likely stopped the thread at some point other than a boundary. We need to
  // step forward until we reach a boundary, and then perform the save.
  uint64_t frame_host_pcs[64];
  cpu::StackFrame cpu_frames[64];
  size_t count = stack_walker_->CaptureStackTrace(
      thread->thread()->native_handle(), frame_host_pcs, 0,
      xe::countof(frame_host_pcs), nullptr, nullptr);
  stack_walker_->ResolveStack(frame_host_pcs, cpu_frames, count);
  if (count == 0) {
    return 0;
  }

  auto& first_frame = cpu_frames[0];
  if (ignore_host) {
    for (size_t i = 0; i < count; i++) {
      if (cpu_frames[i].type == cpu::StackFrame::Type::kGuest &&
          cpu_frames[i].guest_pc) {
        first_frame = cpu_frames[i];
        break;
      }
    }
  }

  // Check if we're in guest code or host code.
  uint32_t pc = 0;
  if (first_frame.type == cpu::StackFrame::Type::kGuest) {
    auto& frame = first_frame;
    if (!frame.guest_pc) {
      // Lame. The guest->host thunk is a "guest" function.
      frame = cpu_frames[1];
    }

    pc = frame.guest_pc;

    // We're in guest code.
    // First: Find a synchronizing instruction and go to it.
    xe::cpu::ppc::PPCDecodeData d;
    const xe::cpu::ppc::PPCOpcodeInfo* sync_info = nullptr;
    d.address = cpu_frames[0].guest_pc - 4;
    do {
      d.address += 4;
      d.code =
          xe::load_and_swap<uint32_t>(memory()->TranslateVirtual(d.address));
      auto& opcode_info = xe::cpu::ppc::LookupOpcodeInfo(d.code);
      if (opcode_info.type == cpu::ppc::PPCOpcodeType::kSync) {
        sync_info = &opcode_info;
        break;
      }
    } while (true);

    if (d.address != pc) {
      StepToGuestAddress(thread_id, d.address);
      pc = d.address;
    }

    // Okay. Now we're on a synchronizing instruction but we need to step
    // past it in order to get a synchronized context.
    // If we're on a branching instruction, it's guaranteed only going to have
    // two possible targets. For non-branching instructions, we can just step
    // over them.
    if (sync_info->group == xe::cpu::ppc::PPCOpcodeGroup::kB) {
      pc = StepIntoGuestBranchTarget(thread_id, d.address);
    }
  } else {
    // We're in host code. Search backwards til we can get an idea of where
    // we are.
    cpu::GuestFunction* thunk_func = nullptr;
    cpu::Export* export_data = nullptr;
    uint32_t first_pc = 0;
    for (int i = 0; i < count; i++) {
      auto& frame = cpu_frames[i];
      if (frame.type == cpu::StackFrame::Type::kGuest && frame.guest_pc) {
        auto func = frame.guest_symbol.function;
        assert_true(func->is_guest());

        if (!first_pc) {
          first_pc = frame.guest_pc;
        }

        thunk_func = reinterpret_cast<cpu::GuestFunction*>(func);
        export_data = thunk_func->export_data();
        if (export_data) {
          break;
        }
      }
    }

    // If the export is blocking, we wrap up and save inside the export thunk.
    // When we're restored, we'll call the blocking export again.
    // Otherwise, we return from the thunk and save.
    if (export_data && export_data->tags & cpu::ExportTag::kBlocking) {
      pc = thunk_func->address();
    } else if (export_data) {
      // Non-blocking. Run until we return from the thunk.
      pc = static_cast<uint32_t>(thread->thread_state()->context()->lr);
      StepToGuestAddress(thread_id, pc);
    } else if (first_pc) {
      // We're in the MMIO handler/mfmsr/something calling out of the guest
      // that doesn't use an export. If the current instruction is
      // synchronizing, we can just save here. Otherwise, step forward
      // (and call ourselves again so we run the correct logic).
      uint32_t code =
          xe::load_and_swap<uint32_t>(memory()->TranslateVirtual(first_pc));
      auto& opcode_info = xe::cpu::ppc::LookupOpcodeInfo(code);
      if (opcode_info.type == xe::cpu::ppc::PPCOpcodeType::kSync) {
        // Good to go.
        pc = first_pc;
      } else {
        // Step forward and run this logic again.
        StepToGuestAddress(thread_id, first_pc + 4);
        return StepToGuestSafePoint(thread_id, true);
      }
    } else {
      // We've managed to catch a thread before it called into the guest.
      // Set a breakpoint on its startup procedure and capture it there.
      // TODO(DrChat): Reimplement
      assert_always("Unimplemented");
      /*
      auto creation_params = thread->creation_params();
      pc = creation_params->xapi_thread_startup
               ? creation_params->xapi_thread_startup
               : creation_params->start_address;
      StepToGuestAddress(thread_id, pc);
      */
    }
  }

  return pc;
}

bool TestPpcCondition(const xe::cpu::ppc::PPCContext* context, uint32_t bo,
                      uint32_t bi, bool check_ctr, bool check_cond) {
  bool ctr_ok = true;
  if (check_ctr) {
    if (select_bits(bo, 2, 2)) {
      ctr_ok = true;
    } else {
      uint32_t new_ctr_value = static_cast<uint32_t>(context->ctr - 1);
      if (select_bits(bo, 1, 1)) {
        ctr_ok = new_ctr_value == 0;
      } else {
        ctr_ok = new_ctr_value != 0;
      }
    }
  }
  bool cond_ok = true;
  if (check_cond) {
    if (select_bits(bo, 4, 4)) {
      cond_ok = true;
    } else {
      uint8_t cr = *(reinterpret_cast<const uint8_t*>(&context->cr0) +
                     (4 * (bi >> 2)) + (bi & 3));
      if (select_bits(bo, 3, 3)) {
        cond_ok = cr != 0;
      } else {
        cond_ok = cr == 0;
      }
    }
  }
  return ctr_ok && cond_ok;
}

uint32_t Processor::CalculateNextGuestInstruction(ThreadDebugInfo* thread_info,
                                                  uint32_t current_pc) {
  xe::cpu::ppc::PPCDecodeData d;
  d.address = current_pc;
  d.code = xe::load_and_swap<uint32_t>(memory_->TranslateVirtual(d.address));
  auto opcode = xe::cpu::ppc::LookupOpcode(d.code);
  if (d.code == 0x4E800020) {
    // blr -- unconditional branch to LR.
    uint32_t target_pc = static_cast<uint32_t>(thread_info->guest_context.lr);
    return target_pc;
  } else if (d.code == 0x4E800420) {
    // bctr -- unconditional branch to CTR.
    uint32_t target_pc = static_cast<uint32_t>(thread_info->guest_context.ctr);
    return target_pc;
  } else if (opcode == PPCOpcode::bx) {
    // b/ba/bl/bla
    uint32_t target_pc = d.I.ADDR();
    return target_pc;
  } else if (opcode == PPCOpcode::bcx) {
    // bc/bca/bcl/bcla
    uint32_t target_pc = d.B.ADDR();
    bool test_passed = TestPpcCondition(&thread_info->guest_context, d.B.BO(),
                                        d.B.BI(), true, true);
    return test_passed ? target_pc : current_pc + 4;
  } else if (opcode == PPCOpcode::bclrx) {
    // bclr/bclrl
    uint32_t target_pc = static_cast<uint32_t>(thread_info->guest_context.lr);
    bool test_passed = TestPpcCondition(&thread_info->guest_context, d.XL.BO(),
                                        d.XL.BI(), true, true);
    return test_passed ? target_pc : current_pc + 4;
  } else if (opcode == PPCOpcode::bcctrx) {
    // bcctr/bcctrl
    uint32_t target_pc = static_cast<uint32_t>(thread_info->guest_context.ctr);
    bool test_passed = TestPpcCondition(&thread_info->guest_context, d.XL.BO(),
                                        d.XL.BI(), false, true);
    return test_passed ? target_pc : current_pc + 4;
  } else {
    return current_pc + 4;
  }
}
// These run a real lwarx/stwcx. loop, so they cancel any guest thread's
// reservation on the same granule. Each returns the pre-update value.
// context must be the calling thread's, it holds the reservation.
uint32_t Processor::GuestAtomicIncrement32(ppc::PPCContext* context,
                                           uint32_t guest_address) {
  uint32_t result;
  do {
    result = backend()->ReservedLoad32(context, guest_address);
  } while (!backend()->ReservedStore32(context, guest_address, result + 1));
  return result;
}
uint32_t Processor::GuestAtomicDecrement32(ppc::PPCContext* context,
                                           uint32_t guest_address) {
  uint32_t result;
  do {
    result = backend()->ReservedLoad32(context, guest_address);
  } while (!backend()->ReservedStore32(context, guest_address, result - 1));
  return result;
}

uint32_t Processor::GuestAtomicOr32(ppc::PPCContext* context,
                                    uint32_t guest_address, uint32_t mask) {
  uint32_t result;
  do {
    result = backend()->ReservedLoad32(context, guest_address);
  } while (!backend()->ReservedStore32(context, guest_address, result | mask));
  return result;
}
uint32_t Processor::GuestAtomicXor32(ppc::PPCContext* context,
                                     uint32_t guest_address, uint32_t mask) {
  uint32_t result;
  do {
    result = backend()->ReservedLoad32(context, guest_address);
  } while (!backend()->ReservedStore32(context, guest_address, result ^ mask));
  return result;
}
uint32_t Processor::GuestAtomicAnd32(ppc::PPCContext* context,
                                     uint32_t guest_address, uint32_t mask) {
  uint32_t result;
  do {
    result = backend()->ReservedLoad32(context, guest_address);
  } while (!backend()->ReservedStore32(context, guest_address, result & mask));
  return result;
}

// Does not retry. A lost reservation reports a failed exchange, which is what
// a guest compare-exchange loop sees.
bool Processor::GuestAtomicCAS32(ppc::PPCContext* context, uint32_t old_value,
                                 uint32_t new_value, uint32_t guest_address) {
  if (backend()->ReservedLoad32(context, guest_address) != old_value) {
    return false;
  }
  return backend()->ReservedStore32(context, guest_address, new_value);
}
}  // namespace cpu
}  // namespace xe
