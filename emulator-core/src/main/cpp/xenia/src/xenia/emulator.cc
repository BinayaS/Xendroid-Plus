/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2023 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <ranges>

#include "xenia/emulator.h"

#include "../../../xe_live_bench_logic.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <unordered_set>
#if XE_PLATFORM_LINUX
#include <fstream>
#endif
#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID
#include <dlfcn.h>
#include <sys/resource.h>
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#if XE_PLATFORM_xendroid
#include <queue>
#endif
#include "config.h"
#include "third_party/fmt/include/fmt/format.h"
#include "third_party/xxhash/xxhash.h"
#include "xenia/apu/audio_system.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/debugging.h"
#include "xenia/base/exception_handler.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/frame_stats.h"
#include "xenia/base/literals.h"
#include "xenia/base/logging.h"
#include "xenia/base/mapped_memory.h"
#include "xenia/base/platform.h"
#include "xenia/base/string.h"
#include "xenia/base/system.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/backend/code_cache.h"
#include "xenia/cpu/backend/null_backend.h"
#include "xenia/cpu/cpu_flags.h"
#include "xenia/cpu/jit_profile_file.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/cpu/xex_module.h"
#include "xenia/gpu/command_processor.h"
#include "xenia/gpu/graphics_system.h"
#include "xenia/hid/input_driver.h"
#include "xenia/hid/input_system.h"
#include "xenia/kernel/guest_scheduler.h"
#include "xenia/kernel/hle_census.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/title_id_utils.h"
#include "xenia/kernel/user_module.h"
#include "xenia/kernel/xam/achievement_manager.h"
#include "xenia/kernel/xam/ui/disc_swap_ui.h"
#include "xenia/kernel/xam/xam_module.h"
#include "xenia/kernel/xam/xdbf/spa_info.h"
#include "xenia/kernel/xbdm/xbdm_module.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_module.h"
#include "xenia/kernel/xthread.h"
#include "xenia/memory.h"
#include "xenia/ui/file_picker.h"
#include "xenia/ui/host_disc_swap.h"
#include "xenia/ui/imgui_dialog.h"
#include "xenia/ui/imgui_drawer.h"
#include "xenia/ui/imgui_host_notification.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"
#include "xenia/vfs/content_install_standalone.h"
#include "xenia/vfs/device.h"
#include "xenia/vfs/devices/disc_image_device.h"
#include "xenia/vfs/devices/disc_zarchive_device.h"
#include "xenia/vfs/devices/host_path_device.h"
#include "xenia/vfs/devices/null_device.h"
#include "xenia/vfs/devices/xcontent_container_device.h"
#include "xenia/vfs/entry.h"
#include "xenia/vfs/file.h"
#include "xenia/vfs/virtual_file_system.h"
#include "xenia/vfs/xex_metadata.h"
#if XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
#include "xenia/vfs/saf_tree_device.h"
#endif

#if XE_PLATFORM_xendroid
#include "third_party/zarchive/include/zarchive/zarchivecommon.h"
#include "third_party/zarchive/include/zarchive/zarchivereader.h"
#include "third_party/zarchive/include/zarchive/zarchivewriter.h"
#include "third_party/zarchive/src/sha_256.h"
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#endif

#if XE_ARCH_AMD64
#include "xenia/cpu/backend/x64/x64_backend.h"
#elif XE_ARCH_ARM64
#include "xenia/cpu/backend/a64/a64_backend.h"
#include "xenia/cpu/backend/a64/a64_tracers.h"
#endif  // XE_ARCH

DEFINE_double(time_scalar, 1.0,
              "Scalar used to speed or slow time (1x, 2x, 1/2x, etc).",
              "General");

DEFINE_bool(
    auto_reset_event_handoff, false,
    "Strict NT SetEvent semantics for auto-reset events (directed FIFO "
    "hand-off to a parked waiter). Can regress synchronization timing, so it "
    "is off by default; the handshake deadlock it was added for is fixed by "
    "the scheduler's targeted wakes instead.",
    "Kernel");

DEFINE_string(
    launch_module, "",
    "Executable to launch from the .iso or the package instead of default.xex "
    "or the module specified by the game. Leave blank to launch the default "
    "module.",
    "General");

DEFINE_CVar(launch_flags, 0,
            "Launch flags passed from a title restart request. "
            "Used internally for title-to-title launches.",
            "General", true, uint32_t);

DEFINE_CVar(launch_data, "",
            "Hex-encoded launch data passed from a title restart request. "
            "Used internally for title-to-title launches.",
            "General", true, std::string);

DEFINE_bool(dump_xex, false, "Dump the main XEX to current directory on launch",
            "General");

DEFINE_string(media_type, "auto",
              "Media the title is told it runs from. Use: [auto, hdd, odd]. "
              "auto matches the launched image - ODD for iso/zar, HDD for a "
              "directly launched default.xex, and STFS containers report "
              "their type based on whether they are disc or digital dumps. "
              "This should mostly be fine, but some disc dumps want to run "
              "as HDD to avoid unnecessary file installs, while others may "
              "need to run as ODD to force those installs.",
              "Content");

DEFINE_bool(allow_game_relative_writes, false,
            "Not useful to non-developers. Allows code to write to paths "
            "relative to game://. Used for "
            "generating test data to compare with original hardware. ",
            "General");

DEFINE_bool(guest_crash_is_fatal, true,
            "When a guest thread crashes (unhandled access violation or "
            "illegal instruction in JIT'd guest code), log a full crash report "
            "and terminate the emulator instead of silently parking the "
            "faulted thread - which starves the rest of the guest and shows up "
            "as a hang. Disable to keep the thread parked for post-mortem "
            "inspection.",
            "General");

DECLARE_string(gpu);
DECLARE_string(apu);
DECLARE_bool(gpu_headless);

DECLARE_bool(allow_plugins);

DECLARE_bool(mount_scratch);
DECLARE_bool(mount_cache);
DECLARE_bool(mount_memory_unit);
DECLARE_bool(force_mount_devkit);

DEFINE_int32(priority_class, 0,
             "Forces Xenia to use different process priority than default one. "
             "It might affect performance and cause unexpected bugs. Possible "
             "values: 0 - Normal, 1 - Above normal, 2 - High",
             "General");

DEFINE_bool(
    auto_disc_swap, false,
    "Automatically try sibling disc images (.iso, .xiso, .zar) in the "
    "current game's folder when a title requests a disc swap before falling "
    "back to the manual disc swap prompt.",
    "Storage");

DECLARE_int32(console_type);

namespace xe {
using namespace xe::literals;

namespace {
std::atomic<Emulator*> g_active_xsav_emulator{nullptr};
void XsavLiveCallbackThunk(const char* raw_cmd) {
  if (Emulator* emu = g_active_xsav_emulator.load(std::memory_order_acquire)) {
    emu->EnqueueXsavCommand(raw_cmd);
  }
}
void MarkPauseLiveCallbackThunk(const char* latched_mark) {
  if (Emulator* emu = g_active_xsav_emulator.load(std::memory_order_acquire)) {
    emu->EnqueueMarkPause(latched_mark);
  }
}
}  // namespace

Emulator::Emulator(const std::filesystem::path& command_line,
                   const std::filesystem::path& storage_root,
                   const std::filesystem::path& content_root,
                   const std::filesystem::path& cache_root)
    : on_launch(),
      on_terminate(),
      on_exit(),
      command_line_(command_line),
      storage_root_(storage_root),
      content_root_(content_root),
      cache_root_(cache_root),
      title_name_(),
      title_version_(),
      display_window_(nullptr),
      memory_(),
      audio_system_(),
      audio_media_player_(),
      graphics_system_(),
      input_system_(),
      export_resolver_(),
      file_system_(),
      kernel_state_(),
      main_thread_(),
      title_id_(std::nullopt),
      game_info_database_(),
      paused_(false),
      restoring_(false),
      restore_fence_(),
      restore_wake_event_(xe::threading::Event::CreateAutoResetEvent(false)) {
  {
    const uint64_t cookie_seed[3] = {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this)),
        static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()),
        static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(&XsavLiveCallbackThunk)),
    };
    const uint64_t h = XXH3_64bits(cookie_seed, sizeof(cookie_seed));
    xsav_session_cookie_ = h ? h : 1u;
  }
  if (cvars::priority_class != 0) {
    if (SetProcessPriorityClass(cvars::priority_class)) {
      XELOGI("Higher priority class request: Successful. New priority: {}",
             cvars::priority_class);
    }
  }

#if XE_PLATFORM_WIN32 == 1
  // Show a disclaimer that links to the quickstart
  // guide the first time they ever open the emulator
  uint64_t persistent_flags = GetPersistentEmulatorFlags();
  if (!(persistent_flags & EmulatorFlagDisclaimerAcknowledged)) {
    if ((MessageBoxW(
             nullptr,
             L"DISCLAIMER: Xenia is not for enabling illegal activity, and "
             "support is unavailable for illegally obtained software.\n\n"
             "Please respect this policy as no further reminders will be "
             "given.\n\nThe quickstart guide explains how to use digital or "
             "physical games from your Xbox 360 console.\n\nWould you like "
             "to open it?",
             L"Xenia", MB_YESNO | MB_ICONQUESTION) == IDYES)) {
      LaunchWebBrowser(
          "https://github.com/xenia-canary/xenia-canary/wiki/"
          "Quickstart#how-to-rip-games");
    }
    SetPersistentEmulatorFlags(persistent_flags |
                               EmulatorFlagDisclaimerAcknowledged);
  }
#endif
}

Emulator::~Emulator() { Shutdown(); }

void Emulator::Shutdown() {
  XELOGI("Emulator::Shutdown: starting teardown");

  shutting_down_.store(true, std::memory_order_release);

  Emulator* expected = this;
  if (g_active_xsav_emulator.compare_exchange_strong(
          expected, nullptr, std::memory_order_acq_rel)) {
    xe::internal::xsav_live_callback().store(nullptr,
                                             std::memory_order_release);
    xe::internal::bench_mark_pause_callback().store(nullptr,
                                                    std::memory_order_release);
  }
  StopXsavWorker();

  // Shutdown barrier: wait for any in-flight Pause/Resume/XSAV operation to
  // exit cleanly, ensure shutting_down_ is published under the transition lock,
  // and release guest time hold early if the emulator was paused (P0-2/P2-4).
  {
    std::lock_guard<std::recursive_mutex> transition_lock(
        state_transition_mutex_);
    shutting_down_.store(true, std::memory_order_release);
    if (paused_.exchange(false, std::memory_order_acq_rel)) {
      Clock::HoldGuestTime(false);
    }
  }
  xsav_slots_.Clear();

  // During relaunch, notify listeners before teardown so they can disconnect
  // UI resources while subsystems are still alive. Skip during normal
  // destructor — the UI loop may not be running.
  if (relaunching_) {
    on_before_shutdown();
#if XE_PLATFORM_xendroid
    XELOGI("Emulator::Shutdown: on_before_shutdown fired (relaunch teardown)");
#endif
  }

  // Stop and flush the .jprof warmup/checkpoint session before tearing down
  // kernel_state_ (which owns UserModule/XexModule) or processor_.
  StopJitProfileSession(true);

  // Note that we delete things in the reverse order they were initialized.

  // Give the systems time to shutdown before we delete them.
  if (graphics_system_) {
    graphics_system_->Shutdown();
  }
  if (audio_system_) {
    audio_system_->Shutdown();
  }

  main_thread_ = nullptr;

  // Keep input_system_ alive across relaunch — it's bound to the persistent
  // window and SDL requires init/quit on the same thread.
  if (!relaunching_) {
    input_system_.reset();
  }
  graphics_system_.reset();
  audio_system_.reset();
  audio_media_player_.reset();

  kernel_state_.reset();
  kernel::ShutdownHleCensus();
  file_system_.reset();
  patcher_.reset();
  plugin_loader_.reset();

  processor_.reset();
  export_resolver_.reset();
  memory_.reset();

  ExceptionHandler::Uninstall(Emulator::ExceptionCallbackThunk, this);

  title_id_ = std::nullopt;
  internal::active_title_id_atomic().store(0, std::memory_order_relaxed);
  title_name_.clear();
  title_version_.clear();
  game_info_database_.reset();
  paused_.store(false, std::memory_order_release);

  XELOGI("Emulator::Shutdown: teardown complete");
}

uint32_t Emulator::main_thread_id() {
  return main_thread_ ? main_thread_->thread_id() : 0;
}

X_STATUS Emulator::Setup(
    ui::Window* display_window, ui::ImGuiDrawer* imgui_drawer,
    bool require_cpu_backend,
    std::function<std::unique_ptr<apu::AudioSystem>(cpu::Processor*)>
        audio_system_factory,
    std::function<std::unique_ptr<gpu::GraphicsSystem>()>
        graphics_system_factory,
    std::function<std::vector<std::unique_ptr<hid::InputDriver>>(ui::Window*)>
        input_driver_factory) {
  X_STATUS result = X_STATUS_UNSUCCESSFUL;

  // Store parameters for reuse across Shutdown/Setup cycles.
  // Only overwrite if non-null so re-calls after Shutdown keep prior values.
  if (display_window) {
    display_window_ = display_window;
  }
  if (imgui_drawer) {
    imgui_drawer_ = imgui_drawer;
  }
  require_cpu_backend_ = require_cpu_backend;
  if (audio_system_factory) {
    audio_system_factory_ = audio_system_factory;
  }
  if (graphics_system_factory) {
    graphics_system_factory_ = graphics_system_factory;
  }
  if (input_driver_factory) {
    input_driver_factory_ = input_driver_factory;
  }

  // Initialize clock.
  // 360 uses a 50MHz clock.
  Clock::set_guest_tick_frequency(50000000);
  // We could reset this with save state data/constant value to help replays.
  Clock::SetGuestSystemTime(Clock::QueryHostSystemTime());
  // This can be adjusted dynamically, as well.
  Clock::set_guest_time_scalar(cvars::time_scalar);

  // Before we can set thread affinity we must enable the process to use all
  // logical processors.
  xe::threading::EnableAffinityConfiguration();

  XELOGI("{}: Initializing Memory...", __func__);
  // Create memory system first, as it is required for other systems.
  memory_ = std::make_unique<Memory>();
  if (!memory_->Initialize()) {
    XELOGE("{}: Cannot initalize memory!", __func__);
    return result;
  }

  XELOGI("{}: Initializing Exports...", __func__);
  // Shared export resolver used to attach and query for HLE exports.
  export_resolver_ = std::make_unique<xe::cpu::ExportResolver>();

  std::unique_ptr<xe::cpu::backend::Backend> backend;
#if XE_ARCH_AMD64
  if (cvars::cpu == "x64") {
    backend.reset(new xe::cpu::backend::x64::X64Backend());
  }
#elif XE_ARCH_ARM64
  if (cvars::cpu == "a64") {
    backend.reset(new xe::cpu::backend::a64::A64Backend());
  }
#endif  // XE_ARCH
  if (cvars::cpu == "any") {
    if (!backend) {
#if XE_ARCH_AMD64
      backend.reset(new xe::cpu::backend::x64::X64Backend());
#elif XE_ARCH_ARM64
      backend.reset(new xe::cpu::backend::a64::A64Backend());
#endif  // XE_ARCH
    }
  }
  if (!backend && !require_cpu_backend_) {
    backend.reset(new xe::cpu::backend::NullBackend());
  }

  XELOGI("{}: Initializing Processor...", __func__);
  // Initialize the CPU.
  processor_ = std::make_unique<xe::cpu::Processor>(memory_.get(),
                                                    export_resolver_.get());
  if (!processor_->Setup(std::move(backend))) {
    XELOGE("{}: Cannot initalize processor!", __func__);
    return X_STATUS_UNSUCCESSFUL;
  }

  // Input system persists across relaunch — SDL requires init/quit on the
  // same thread, so drivers are attached here on the emulator thread.
  if (!input_system_) {
    XELOGI("{}: Initializing HID...", __func__);
    input_system_ = std::make_unique<xe::hid::InputSystem>(display_window_);
    if (!input_system_) {
      XELOGE("{}: Cannot initalize input_system!", __func__);
      return X_STATUS_NOT_IMPLEMENTED;
    }
    if (input_driver_factory_) {
      auto input_drivers = input_driver_factory_(display_window_);
      for (size_t i = 0; i < input_drivers.size(); ++i) {
        input_system_->AddDriver(std::move(input_drivers[i]));
      }
    }
    result = input_system_->Setup();
    if (result) {
      return result;
    }
  }

  // Add inputSystem to UI (if imgui is enabled)
  if (imgui_drawer_) {
    imgui_drawer_->LoadInputSystem(input_system_.get());
  }

  XELOGI("{}: Initializing VFS...", __func__);
  // Bring up the virtual filesystem used by the kernel.
  file_system_ = std::make_unique<xe::vfs::VirtualFileSystem>();

  patcher_ = std::make_unique<xe::patcher::Patcher>(storage_root_ / "patches");

  XELOGI("{}: Initializing Kernel...", __func__);
  // Shared kernel state.
  kernel_state_ = std::make_unique<xe::kernel::KernelState>(this);
#define LOAD_KERNEL_MODULE(t) \
  static_cast<void>(kernel_state_->LoadKernelModule<kernel::t>())
  // HLE kernel modules.
  LOAD_KERNEL_MODULE(xboxkrnl::XboxkrnlModule);
  LOAD_KERNEL_MODULE(xam::XamModule);

  // 415608C3 anti-cheat checks if XDBM is loaded.
  if (cvars::console_type >= 0) {
    LOAD_KERNEL_MODULE(xbdm::XbdmModule);
  }
#undef LOAD_KERNEL_MODULE
  kernel::InstallHleCensus(export_resolver_.get());
  plugin_loader_ = std::make_unique<xe::patcher::PluginLoader>(
      kernel_state_.get(), storage_root() / "plugins");

  ExceptionHandler::Install(Emulator::ExceptionCallbackThunk, this);

  {
    std::lock_guard<std::recursive_mutex> transition_lock(
        state_transition_mutex_);
    shutting_down_.store(false, std::memory_order_release);
    last_xsav_op_status_ = XsavOpStatus::kOk;
  }

  g_active_xsav_emulator.store(this, std::memory_order_release);
  xe::internal::xsav_live_callback().store(&XsavLiveCallbackThunk,
                                           std::memory_order_release);
  xe::internal::bench_mark_pause_callback().store(&MarkPauseLiveCallbackThunk,
                                                  std::memory_order_release);
  StartXsavWorker();

#if XE_PLATFORM_xendroid
  // On in-process relaunch, input_system_ persists across Shutdown/Setup (see
  // the `if (!input_system_)` guard above), so the only success assignment on
  // the first-boot path — `result = input_system_->Setup()` — is skipped,
  // leaving `result` at its initial X_STATUS_UNSUCCESSFUL. Edge discards
  // Setup()'s return on relaunch so this was latent; RelaunchTitle's status
  // check (added for Android) surfaced it as a false abort. Every failure path
  // above returns early, so reaching here means Setup genuinely succeeded.
  result = X_STATUS_SUCCESS;
#endif

  return result;
}

X_STATUS Emulator::SetupSubsystems() {
  X_STATUS result = X_STATUS_SUCCESS;

  if (audio_system_factory_ && !audio_system_) {
    XELOGI("{}: Initializing Audio...", __func__);
    audio_system_ = audio_system_factory_(processor_.get());
    if (!audio_system_) {
      XELOGE("{}: Cannot initalize audio_system!", __func__);
      return X_STATUS_NOT_IMPLEMENTED;
    }
  }

  if (graphics_system_factory_ && !graphics_system_) {
    XELOGI("{}: Initializing Graphics...", __func__);
    graphics_system_ = graphics_system_factory_();
    if (!graphics_system_) {
      XELOGE("{}: Cannot initalize graphics_system!", __func__);
      return X_STATUS_NOT_IMPLEMENTED;
    }
  }

  if (graphics_system_) {
    XELOGI("{}: Starting graphics_system...", __func__);
    bool trace_bench_active = false;
    if (cvar::ConfigVars) {
      auto it = cvar::ConfigVars->find("gpu_trace_bench");
      if (it != cvar::ConfigVars->end() && it->second) {
        const std::string val = it->second->effective_value();
        trace_bench_active = !val.empty() && val != "\"\"";
      }
    }
    const bool with_presentation =
        (!cvars::gpu_headless && display_window_ != nullptr) ||
        trace_bench_active;
    result = graphics_system_->Setup(
        processor_.get(), kernel_state_.get(),
        display_window_ ? &display_window_->app_context() : nullptr,
        with_presentation);
    if (result) {
      XELOGE("{}: Failed to setup graphics_system!", __func__);
      return result;
    }
  }

  if (audio_system_) {
    XELOGI("{}: Starting audio_system...", __func__);
    result = audio_system_->Setup(kernel_state_.get());
    if (result) {
      XELOGE("{}: Failed to setup audio_system!", __func__);
      return result;
    }
    audio_media_player_ = std::make_unique<apu::AudioMediaPlayer>(
        audio_system_.get(), kernel_state_.get());
    audio_media_player_->Setup();
  }

  active_gpu_backend_ = cvars::gpu;
  active_apu_backend_ = cvars::apu;
  return result;
}

void Emulator::ShutdownSubsystems() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  // Dependents first: media player holds audio_system_, presenter holds the
  // graphics_system_ provider.
  audio_media_player_.reset();
  if (audio_system_) {
    audio_system_->Shutdown();
    audio_system_.reset();
  }
  if (graphics_system_) {
    graphics_system_->Shutdown();
    graphics_system_.reset();
  }
}

X_STATUS Emulator::TerminateTitle() {
  if (!is_title_open()) {
    return X_STATUS_UNSUCCESSFUL;
  }

  StopJitProfileSession(true);
  kernel_state_->TerminateTitle();
  title_id_ = std::nullopt;
  title_name_ = "";
  title_version_ = "";
  on_terminate();
  return X_STATUS_SUCCESS;
}

const std::unique_ptr<vfs::Device> Emulator::CreateVfsDevice(
    const std::filesystem::path& path, const std::string_view mount_path) {
  std::unique_ptr<vfs::Device> device;
  // Must check if the type has changed e.g. XamSwapDisc
  switch (GetFileSignature(path)) {
    case FileSignatureType::XEX1:
    case FileSignatureType::XEX2:
    case FileSignatureType::ELF: {
#if XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
      const std::string path_utf8 = xe::path_to_utf8(path);
      if (vfs::saf::IsSafContentUri(path_utf8)) {
        std::string parent_doc_id;
        std::string leaf_name;
        const bool has_parent = vfs::saf::DeriveSafParentDocumentId(
            path_utf8, parent_doc_id, leaf_name);
        auto xex = has_parent ? vfs::ExtractXexMetadata(path) : std::nullopt;
        device = std::make_unique<vfs::SafTreeDevice>(
            mount_path, path_utf8, has_parent ? parent_doc_id : std::string(),
            xex && xex->RunsFromPackageOnly() ? "STFS" : "GDFX");
        break;
      }
      std::error_code dir_ec;
      if (std::filesystem::is_directory(path, dir_ec)) {
        const auto default_xex = path / "default.xex";
        auto xex = vfs::ExtractXexMetadata(default_xex);
        device = std::make_unique<vfs::HostPathDevice>(
            mount_path, path, !cvars::allow_game_relative_writes, false,
            xex && xex->RunsFromPackageOnly() ? "STFS" : "GDFX");
        break;
      }
#endif
      // An unpacked package's executable says where it came from, wherever
      // the files now are.
      auto xex = vfs::ExtractXexMetadata(path);
      device = std::make_unique<vfs::HostPathDevice>(
          mount_path, path.parent_path(), !cvars::allow_game_relative_writes,
          false, xex && xex->RunsFromPackageOnly() ? "STFS" : "GDFX");
    } break;
    case FileSignatureType::LIVE:
    case FileSignatureType::CON:
    case FileSignatureType::PIRS: {
      device =
          vfs::XContentContainerDevice::CreateContentDevice(mount_path, path);
    } break;
    case FileSignatureType::XISO: {
      device = std::make_unique<vfs::DiscImageDevice>(mount_path, path);
    } break;
    case FileSignatureType::ZAR: {
      device = std::make_unique<vfs::DiscZarchiveDevice>(mount_path, path);
    } break;
    case FileSignatureType::EXE:
    case FileSignatureType::Unknown:
    default:
      return nullptr;
      break;
  }

  // The launched title's own storage, and the only mount given request timing,
  // since nothing streams content through the save, profile or cache mounts.
  if (device) {
    device->drive_timing().Configure();
  }
  return device;
}

uint64_t Emulator::GetPersistentEmulatorFlags() {
#if XE_PLATFORM_WIN32 == 1
  uint64_t value = 0;
  DWORD value_size = sizeof(value);
  HKEY xenia_hkey = nullptr;
  LSTATUS lstat =
      RegOpenKeyA(HKEY_CURRENT_USER, "SOFTWARE\\Xenia", &xenia_hkey);
  if (!xenia_hkey) {
    // let the Set function create the key and initialize it to 0
    SetPersistentEmulatorFlags(0ULL);
    return 0ULL;
  }

  lstat = RegQueryValueExA(xenia_hkey, "XEFLAGS", 0, NULL,
                           reinterpret_cast<LPBYTE>(&value), &value_size);
  RegCloseKey(xenia_hkey);
  if (lstat) {
    return 0ULL;
  }
  return value;
#else
  return EmulatorFlagDisclaimerAcknowledged;
#endif
}
void Emulator::SetPersistentEmulatorFlags(uint64_t new_flags) {
#if XE_PLATFORM_WIN32 == 1
  uint64_t value = new_flags;
  DWORD value_size = sizeof(value);
  HKEY xenia_hkey = nullptr;
  LSTATUS lstat =
      RegOpenKeyA(HKEY_CURRENT_USER, "SOFTWARE\\Xenia", &xenia_hkey);
  if (!xenia_hkey) {
    lstat = RegCreateKeyA(HKEY_CURRENT_USER, "SOFTWARE\\Xenia", &xenia_hkey);
  }

  lstat = RegSetValueExA(xenia_hkey, "XEFLAGS", 0, REG_QWORD,
                         reinterpret_cast<const BYTE*>(&value), 8);
  RegFlushKey(xenia_hkey);
  RegCloseKey(xenia_hkey);
#endif
}

X_STATUS Emulator::MountPath(const std::filesystem::path& path,
                             const std::string_view mount_path) {
  auto device = CreateVfsDevice(path, mount_path);
  if (!device || !device->Initialize()) {
    XELOGE(
        "Unable to mount the selected file, it is an unsupported format or "
        "corrupted.");
    return X_STATUS_NO_SUCH_FILE;
  }
  if (!file_system_->RegisterDevice(std::move(device))) {
    XELOGE("Unable to register the input file to {}.", mount_path);
    return X_STATUS_NO_SUCH_FILE;
  }

  file_system_->UnregisterSymbolicLink(kDefaultPartitionSymbolicLink);
  file_system_->UnregisterSymbolicLink(kDefaultGameSymbolicLink);
  file_system_->UnregisterSymbolicLink("plugins:");

  // Create symlinks to the device.
  file_system_->RegisterSymbolicLink(kDefaultGameSymbolicLink, mount_path);
  file_system_->RegisterSymbolicLink(kDefaultPartitionSymbolicLink, mount_path);
  kernel_state_->title_mount_path_ = mount_path;

  return X_STATUS_SUCCESS;
}

Emulator::FileSignatureType Emulator::GetFileSignature(
    const std::filesystem::path& path) {
  constexpr int64_t header_size = 4;
  char file_magic[header_size] = {};
  char tail_magic[header_size] = {};
  bool have_tail_magic = false;

#if XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
  const std::string path_utf8 = xe::path_to_utf8(path);
  if (vfs::saf::IsSafContentUri(path_utf8)) {
    const int fd = vfs::saf::OpenUriReadFd(path_utf8);
    if (fd >= 0) {
      struct stat st {};
      const bool ok_stat = (::fstat(fd, &st) == 0 && !S_ISDIR(st.st_mode) &&
                            st.st_size >= header_size);
      bool ok_head = false;
      if (ok_stat) {
        ok_head = (::pread64(fd, file_magic, header_size, 0) == header_size);
        if (::pread64(fd, tail_magic, header_size,
                      static_cast<off64_t>(st.st_size - header_size)) ==
            header_size) {
          have_tail_magic = true;
        }
      }
      ::close(fd);
      if (ok_head) {
        fourcc_t magic_value = make_fourcc(file_magic[0], file_magic[1],
                                           file_magic[2], file_magic[3]);
        switch (magic_value) {
          case xe::cpu::kXEX1Signature:
            return FileSignatureType::XEX1;
          case xe::cpu::kXEX2Signature:
            return FileSignatureType::XEX2;
          case xe::vfs::kCONSignature:
            return FileSignatureType::CON;
          case xe::vfs::kLIVESignature:
            return FileSignatureType::LIVE;
          case xe::vfs::kPIRSSignature:
            return FileSignatureType::PIRS;
          case xe::vfs::kXSFSignature:
            return FileSignatureType::XISO;
          case xe::cpu::kElfSignature:
            return FileSignatureType::ELF;
          default:
            break;
        }
        if (xe::kernel::kEXESignature ==
            make_fourcc(file_magic[0], file_magic[1], 0, 0)) {
          return FileSignatureType::EXE;
        }
        if (have_tail_magic &&
            xe::vfs::kZarMagic == make_fourcc(tail_magic[0], tail_magic[1],
                                              tail_magic[2], tail_magic[3])) {
          return FileSignatureType::ZAR;
        }
        auto disc_dev = std::make_unique<vfs::DiscImageDevice>("", path);
        if (disc_dev->Initialize()) {
          return FileSignatureType::XISO;
        }
        return FileSignatureType::Unknown;
      }
    }
    // SAF directory tree URI: probe for default.xex or any .xex at tree root.
    auto children = vfs::saf::ListTreeChildren(path_utf8);
    for (const auto& item : children) {
      if (!item.is_directory &&
          (utf8::equal_case(item.name, "default.xex") ||
           (item.name.size() > 4 &&
            utf8::equal_case(item.name.substr(item.name.size() - 4), ".xex")))) {
        return FileSignatureType::XEX2;
      }
    }
    return FileSignatureType::Unknown;
  }

  std::error_code dir_ec;
  if (std::filesystem::is_directory(path, dir_ec)) {
    const auto default_xex = path / "default.xex";
    if (std::filesystem::exists(default_xex, dir_ec)) {
      return GetFileSignature(default_xex);
    }
    return FileSignatureType::Unknown;
  }
#endif

  FILE* file = xe::filesystem::OpenFile(path, "rb");

  if (!file) {
    return FileSignatureType::Unknown;
  }

  std::error_code fs_ec;
  const uint64_t file_size = std::filesystem::file_size(path, fs_ec);

  if (fs_ec || file_size < header_size) {
    fclose(file);
    return FileSignatureType::Unknown;
  }

  fread(file_magic, sizeof(file_magic), 1, file);

  fourcc_t magic_value =
      make_fourcc(file_magic[0], file_magic[1], file_magic[2], file_magic[3]);

  fclose(file);

  switch (magic_value) {
    case xe::cpu::kXEX1Signature:
      return FileSignatureType::XEX1;
    case xe::cpu::kXEX2Signature:
      return FileSignatureType::XEX2;
    case xe::vfs::kCONSignature:
      return FileSignatureType::CON;
    case xe::vfs::kLIVESignature:
      return FileSignatureType::LIVE;
    case xe::vfs::kPIRSSignature:
      return FileSignatureType::PIRS;
    case xe::vfs::kXSFSignature:
      return FileSignatureType::XISO;
    case xe::cpu::kElfSignature:
      return FileSignatureType::ELF;
    default:
      break;
  }

  magic_value = make_fourcc(file_magic[0], file_magic[1], 0, 0);

  if (xe::kernel::kEXESignature == magic_value) {
    return FileSignatureType::EXE;
  }

  file = xe::filesystem::OpenFile(path, "rb");
  xe::filesystem::Seek(file, -header_size, SEEK_END);
  fread(file_magic, 1, header_size, file);
  fclose(file);

  magic_value =
      make_fourcc(file_magic[0], file_magic[1], file_magic[2], file_magic[3]);

  if (xe::vfs::kZarMagic == magic_value) {
    return FileSignatureType::ZAR;
  }

  // Check if XISO
  std::unique_ptr<vfs::Device> device =
      std::make_unique<vfs::DiscImageDevice>("", path);

  XELOGI("Checking for XISO");

  if (device->Initialize()) {
    return FileSignatureType::XISO;
  }

  XELOGE("{}: {} ({:08X})", __func__, path.extension(), magic_value);
  return FileSignatureType::Unknown;
}

X_STATUS Emulator::LaunchPath(const std::filesystem::path& path) {
  // Remember for relaunch fallback
  if (!path.empty()) {
    last_launch_path_ = path;
  }

  X_STATUS mount_result = X_STATUS_SUCCESS;

  switch (GetFileSignature(path)) {
    case FileSignatureType::XEX1:
    case FileSignatureType::XEX2:
    case FileSignatureType::ELF: {
      mount_result = MountPath(path, "\\Device\\Package_0");
      return mount_result ? mount_result : LaunchXexFile(path);
    } break;
    case FileSignatureType::LIVE:
    case FileSignatureType::CON:
    case FileSignatureType::PIRS: {
      mount_result = MountPath(path, "\\Device\\Package_0");
      return mount_result ? mount_result : LaunchStfsContainer(path);
    } break;
    case FileSignatureType::XISO: {
      mount_result = MountPath(path, "\\Device\\Cdrom0");
      return mount_result ? mount_result : LaunchDiscImage(path);
    } break;
    case FileSignatureType::ZAR: {
      mount_result = MountPath(path, "\\Device\\Cdrom0");
      return mount_result ? mount_result : LaunchDiscArchive(path);
    } break;
    case FileSignatureType::EXE:
    case FileSignatureType::Unknown:
    default:
      return X_STATUS_NOT_SUPPORTED;
      break;
  }
}

void Emulator::SetDeploymentType(XDeploymentType detected_type) {
  XDeploymentType type = detected_type;
  if (cvars::media_type == "hdd") {
    // kDownload is already an HDD device, and says more about the title.
    if (detected_type != XDeploymentType::kDownload) {
      type = XDeploymentType::kInstalledToHDD;
    }
  } else if (cvars::media_type == "odd") {
    type = XDeploymentType::kOpticalDisc;
  } else if (cvars::media_type != "auto") {
    XELOGW("Unknown media_type '{}', using auto", cvars::media_type);
  }

  if (type != detected_type) {
    XELOGI("Deployment type overridden to {}", cvars::media_type);
  }
  kernel_state_->deployment_type_ = type;
}

X_STATUS Emulator::LaunchXexFile(const std::filesystem::path& path) {
  // We create a virtual filesystem pointing to its directory and symlink
  // that to the game filesystem.
  // e.g., /my/files/foo.xex will get a local fs at:
  // \\Device\\Package_0
  // and then get that symlinked to game:\, so
  // -> game:\foo.xex
  // Get just the filename (foo.xex).
  std::string file_name_utf8 = xe::path_to_utf8(path.filename());
#if XE_PLATFORM_ANDROID || XE_PLATFORM_xendroid
  const std::string path_utf8 = xe::path_to_utf8(path);
  if (vfs::saf::IsSafContentUri(path_utf8)) {
    std::string parent_doc_id;
    std::string leaf_name;
    if (vfs::saf::DeriveSafParentDocumentId(path_utf8, parent_doc_id,
                                            leaf_name) &&
        !leaf_name.empty()) {
      file_name_utf8 = leaf_name;
    } else {
      file_name_utf8 =
          cvars::launch_module.empty() ? "default.xex" : cvars::launch_module;
    }
  } else {
    std::error_code dir_ec;
    if (std::filesystem::is_directory(path, dir_ec)) {
      file_name_utf8 =
          cvars::launch_module.empty() ? "default.xex" : cvars::launch_module;
    }
  }
#endif

  // Launch the game.
  auto fs_path =
      fmt::format("{}\\{}", kDefaultGameSymbolicLink, file_name_utf8);
  X_STATUS result = CompleteLaunch(path, fs_path);

  if (XFAILED(result)) {
    return result;
  }

  SetDeploymentType(XDeploymentType::kInstalledToHDD);

  if (!kernel::IsSystemTitle(kernel_state_->title_id())) {
    return result;
  }

  const std::string mount_path =
      utf8::find_base_guest_path(kernel_state_->GetExecutableModule()->path());

  // System related symlinks. This should point to dashboard location in the
  // future.
  file_system_->RegisterSymbolicLink("\\SystemRoot", mount_path);

  auto module = kernel_state_->LoadUserModule("xam.xex");

  if (!module) {
    module = kernel_state_->LoadUserModule("$flash_xam.xex");
  }

  if (module) {
    result = kernel_state_->FinishLoadingUserModule(module, false);
  }

  return result;
}

X_STATUS Emulator::LaunchDiscImage(const std::filesystem::path& path) {
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (result == X_STATUS_NOT_FOUND && !cvars::launch_module.empty()) {
    return LaunchDefaultModule(path);
  }
  SetDeploymentType(XDeploymentType::kOpticalDisc);
  return result;
}

X_STATUS Emulator::LaunchDiscArchive(const std::filesystem::path& path) {
  std::string module_path = FindLaunchModule();
  XELOGI("LaunchDiscArchive: FindLaunchModule returned '{}'", module_path);
  X_STATUS result = CompleteLaunch(path, module_path);
  XELOGI("LaunchDiscArchive: CompleteLaunch returned {:08X}", result);

  if (result == X_STATUS_NOT_FOUND && !cvars::launch_module.empty()) {
    return LaunchDefaultModule(path);
  }
  SetDeploymentType(XDeploymentType::kOpticalDisc);
  return result;
}

X_STATUS Emulator::LaunchStfsContainer(const std::filesystem::path& path) {
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (result == X_STATUS_NOT_FOUND && !cvars::launch_module.empty()) {
    return LaunchDefaultModule(path);
  }

  auto* container = dynamic_cast<vfs::XContentContainerDevice*>(
      file_system_->GetDevice("\\Device\\Package_0"));
  const uint32_t content_type = container ? container->content_type() : 0;
  // A disc rip installed to the HDD still runs as a disc title.
  const bool is_disc_content =
      content_type == static_cast<uint32_t>(XContentType::kInstalledGame);
  SetDeploymentType(is_disc_content ? XDeploymentType::kOpticalDisc
                                    : XDeploymentType::kDownload);
  XELOGI("LaunchStfsContainer: content type {:08X}, running as {}",
         content_type, is_disc_content ? "optical disc" : "download");
  return result;
}

X_STATUS Emulator::LaunchDefaultModule(const std::filesystem::path& path) {
  cvars::launch_module = "";
  std::string module_path = FindLaunchModule();
  X_STATUS result = CompleteLaunch(path, module_path);

  if (XSUCCEEDED(result)) {
    // No media info on this path, so assume a disc unless it's a system title.
    SetDeploymentType(kernel::IsSystemTitle(kernel_state_->title_id())
                          ? XDeploymentType::kInstalledToHDD
                          : XDeploymentType::kOpticalDisc);
  }
  return result;
}
X_STATUS Emulator::DataMigration(const uint64_t xuid) {
  uint32_t failure_count = 0;
  const std::string xuid_string = fmt::format("{:016X}", xuid);
  const std::string common_xuid_string = fmt::format("{:016X}", 0);
  const std::filesystem::path path_to_profile_data =
      content_root_ / xuid_string / "FFFE07D1" / "00010000" / xuid_string;
  // Filter directories inside. First we need to find any content type
  // directories.
  // Savefiles must go to user specific directory
  // Everything else goes to common
  const auto titles_to_move = xe::filesystem::FilterByName(
      xe::filesystem::ListDirectories(content_root_),
      std::regex("[A-F0-9]{8}"));

  for (const auto& title : titles_to_move) {
    if (xe::path_to_utf8(title.name) == "FFFE07D1" ||
        xe::path_to_utf8(title.name) == "00000000") {
      // SKip any dashboard/profile related data that was previously installed
      continue;
    }

    const auto content_type_dirs = xe::filesystem::FilterByName(
        xe::filesystem::ListDirectories(title.path / title.name),
        std::regex("[A-F0-9]{8}"));

    for (const auto& content_type : content_type_dirs) {
      const std::string used_xuid =
          xe::path_to_utf8(content_type.name) == "00000001"
              ? xuid_string
              : common_xuid_string;

      const auto previous_path = content_root_ / title.name / content_type.name;
      const auto path = content_root_ / used_xuid / title.name;

      std::error_code ec;
      std::filesystem::create_directories(path, ec);
      if (!ec) {
        std::filesystem::rename(previous_path, path / content_type.name, ec);
      }

      if (ec) {
        failure_count++;
        XELOGW("{}: Moving from: {} to: {} failed! Error message: {} ({:08X})",
               __func__, previous_path, path / content_type.name, ec.message(),
               ec.value());
      }
    }
    // Other directories:
    // Headers - Just copy everything to both common and xuid locations
    // profile - ?
    std::error_code exists_error;
    const auto headers_path = title.path / title.name / "Headers";
    if (std::filesystem::exists(headers_path, exists_error)) {
      // Copies the headers to |path|, counting a failure if it can't.
      auto copy_headers = [&,
                           func = __func__](const std::filesystem::path& path) {
        std::error_code ec;
        std::filesystem::create_directories(path, ec);
        if (!ec) {
          std::filesystem::copy(
              headers_path, path,
              std::filesystem::copy_options::recursive |
                  std::filesystem::copy_options::skip_existing,
              ec);
        }
        if (ec) {
          failure_count++;
          XELOGW(
              "{}: Copying from: {} to: {} failed! Error message: {} ({:08X})",
              func, headers_path, path, ec.message(), ec.value());
          return false;
        }
        return true;
      };

      // Copy to specific user
      bool copied =
          copy_headers(content_root_ / xuid_string / title.name / "Headers");

      const auto header_types = xe::filesystem::ListDirectories(headers_path);

      // Copy to common, skip cases where only savefile header is available
      if (!(header_types.size() == 1 &&
            header_types.at(0).name == "00000001")) {
        if (!copy_headers(content_root_ / common_xuid_string / title.name /
                          "Headers")) {
          copied = false;
        }
      }

      // The originals go only once every copy of them exists.
      if (copied) {
        std::error_code ec;
        std::filesystem::remove_all(headers_path, ec);
      }
    }

    if (std::filesystem::exists(title.path / title.name / "profile",
                                exists_error)) {
      // Find directory with previous username. There should be only one!
      const auto old_profile_data =
          xe::filesystem::ListDirectories(title.path / title.name / "profile");

      xe::filesystem::FileInfo entry_to_copy = xe::filesystem::FileInfo();
      if (old_profile_data.size() != 1) {
        for (const auto& entry : old_profile_data) {
          if (entry.name == "User") {
            entry_to_copy = entry;
          }
        }
      } else {
        entry_to_copy = old_profile_data.front();
      }

      const auto path_from =
          title.path / title.name / "profile" / entry_to_copy.name;
      std::error_code ec;
      // Move files from inside to outside for convenience
      std::filesystem::rename(path_from, path_to_profile_data / title.name, ec);
      if (ec) {
        failure_count++;
        XELOGW("{}: Moving from: {} to: {} failed! Error message: {} ({:08X})",
               __func__, path_from, path_to_profile_data / title.name,
               ec.message(), ec.value());
      } else {
        std::error_code ec;
        std::filesystem::remove_all(title.path / title.name / "profile", ec);
      }
    }

    const auto remaining_file_list =
        xe::filesystem::ListDirectories(title.path / title.name);

    if (remaining_file_list.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(title.path / title.name, ec);
    }
  }

  std::string migration_status_message =
      fmt::format("Migration finished with {} {}.", failure_count,
                  failure_count == 1 ? "error" : "errors");

  if (failure_count) {
    migration_status_message.append(
        " For more information check xenia.log file.");
  }
  new xe::ui::HostNotificationWindow(imgui_drawer_, "Migration Status",
                                     migration_status_message, 0);
  return X_STATUS_SUCCESS;
}

X_STATUS Emulator::ProcessContentPackageHeader(
    const std::filesystem::path& path, ContentInstallEntry& installation_info) {
  installation_info.name_ = "Invalid Content Package!";
  installation_info.content_type_ = XContentType::kInvalid;
  installation_info.data_installation_path_ = xe::path_to_utf8(path.filename());

  const auto header = vfs::XContentContainerDevice::ReadContainerHeader(path);

  if (!header || !header->content_header.is_magic_valid()) {
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_result_ = X_STATUS_INVALID_PARAMETER;
    installation_info.installation_error_message_ = "Invalid Package Type!";
    XELOGE("Failed to initialize device");
    return X_STATUS_INVALID_PARAMETER;
  }

  // Always install savefiles to user signed to slot 0.
  const auto profile =
      kernel_state_->xam_state()->profile_manager()->GetProfile(
          static_cast<uint8_t>(0));

  uint64_t xuid = header->content_metadata.profile_id;
  if (header->content_metadata.content_type == XContentType::kSavedGame &&
      profile) {
    xuid = profile->xuid();
  }

  installation_info.data_installation_path_ = fmt::format(
      "{:016X}/{:08X}/{:08X}/{}", xuid,
      header->content_metadata.execution_info.title_id.get(),
      static_cast<uint32_t>(header->content_metadata.content_type.get()),
      path.filename());

  installation_info.header_installation_path_ = fmt::format(
      "{:016X}/{:08X}/Headers/{:08X}/{}", xuid,
      header->content_metadata.execution_info.title_id.get(),
      static_cast<uint32_t>(header->content_metadata.content_type.get()),
      path.filename());

  installation_info.name_ =
      xe::to_utf8(header->content_metadata.display_name(XLanguage::kEnglish));
  installation_info.content_type_ =
      static_cast<XContentType>(header->content_metadata.content_type);
  installation_info.content_size_ = header->content_metadata.content_size;
  installation_info.installation_state_ = InstallState::pending;

  if (header->content_metadata.title_thumbnail_size > 0 &&
      header->content_metadata.title_thumbnail_size <=
          vfs::XContentMetadata::kThumbLengthV1) {
    installation_info.icon_data_.assign(
        header->content_metadata.title_thumbnail,
        header->content_metadata.title_thumbnail +
            header->content_metadata.title_thumbnail_size);
  }

  return X_STATUS_SUCCESS;
}

X_STATUS Emulator::InstallContentPackage(
    const std::filesystem::path& path, ContentInstallEntry& installation_info) {
  {
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_state_ = InstallState::preparing;
  }

  // Check if installation was cancelled before starting
  if (installation_info.cancelled_.load()) {
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_error_message_ = "Installation cancelled";
    installation_info.installation_result_ = X_ERROR_CANCELLED;
    return X_ERROR_CANCELLED;
  }

  std::unique_ptr<vfs::XContentContainerDevice> device =
      vfs::XContentContainerDevice::CreateContentDevice("", path);

  if (!device || !device->Initialize()) {
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_error_message_ =
        "Device initialization failed!";
    installation_info.installation_result_ = X_STATUS_ACCESS_DENIED;
    XELOGE("Failed to initialize device");
    return X_STATUS_INVALID_PARAMETER;
  }

  const std::filesystem::path installation_path =
      content_root() / installation_info.data_installation_path_;

  const std::filesystem::path header_path =
      content_root() / installation_info.header_installation_path_;

  if (!std::filesystem::exists(content_root())) {
    const std::error_code ec = xe::filesystem::CreateFolder(content_root());
    if (ec) {
      std::lock_guard<std::mutex> lock(*installation_info.mutex_);
      installation_info.installation_state_ = InstallState::failed;
      installation_info.installation_error_message_ = ec.message();
      installation_info.installation_result_ = X_STATUS_ACCESS_DENIED;
      return X_STATUS_ACCESS_DENIED;
    }
  }

  const auto disk_space = std::filesystem::space(content_root());
  if (disk_space.available < installation_info.content_size_.load() * 1.1f) {
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_state_ = InstallState::failed;
    installation_info.installation_error_message_ = "Insufficient disk space!";
    installation_info.installation_result_ = X_STATUS_DISK_FULL;
    return X_STATUS_DISK_FULL;
  }

  if (std::filesystem::exists(installation_path)) {
    // TODO(Gliniak): Popup
    // Do you want to overwrite already existing data?
  } else {
    std::error_code error_code;
    std::filesystem::create_directories(installation_path, error_code);
    if (error_code) {
      std::lock_guard<std::mutex> lock(*installation_info.mutex_);
      installation_info.installation_state_ = InstallState::failed;
      installation_info.installation_error_message_ =
          "Cannot Create Content Directory!";
      installation_info.installation_result_ = error_code.value();
      return error_code.value();
    }
  }

  installation_info.content_size_.store(device->data_size());
  {
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_state_ = InstallState::installing;
  }

  vfs::VirtualFileSystem::ExtractContentHeader(device.get(), header_path);

  // Removes the partial install and reports the failure.
  auto cleanup_and_fail = [&](X_STATUS result, std::string_view message) {
    std::error_code ec;
    bool cleanup_failed = false;

    if (std::filesystem::exists(installation_path)) {
      std::filesystem::remove_all(installation_path, ec);
      if (ec) {
        cleanup_failed = true;
      }
    }

    if (std::filesystem::exists(header_path)) {
      std::filesystem::remove(header_path, ec);
      if (ec) {
        cleanup_failed = true;
      }
    }

    // Set state AFTER cleanup is done, so dialog doesn't pop up prematurely
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_result_ = result;
    installation_info.installation_error_message_ =
        cleanup_failed ? fmt::format("{} (cleanup failed)", message)
                       : std::string(message);
    installation_info.installation_state_ = InstallState::failed;
  };

  // Check for cancellation before extracting files
  if (installation_info.cancelled_.load()) {
    cleanup_and_fail(X_ERROR_CANCELLED, "Installation cancelled");
    return X_ERROR_CANCELLED;
  }

  X_STATUS error_code = vfs::VirtualFileSystem::ExtractContentFiles(
      device.get(), installation_path,
      installation_info.currently_installed_size_,
      [&installation_info]() { return installation_info.cancelled_.load(); });

  // Check for cancellation after extraction
  if (installation_info.cancelled_.load() || error_code == X_ERROR_CANCELLED) {
    cleanup_and_fail(X_ERROR_CANCELLED, "Installation cancelled");
    return X_ERROR_CANCELLED;
  }

  // A partial install can't be used.
  if (error_code != X_ERROR_SUCCESS) {
    cleanup_and_fail(error_code, error_code == X_STATUS_END_OF_FILE
                                     ? "Package is damaged!"
                                     : "Failed to extract package!");
    return error_code;
  }

  installation_info.currently_installed_size_.store(
      installation_info.content_size_.load());
  {
    std::lock_guard<std::mutex> lock(*installation_info.mutex_);
    installation_info.installation_state_ = InstallState::installed;
  }
  kernel_state()->BroadcastNotification(kXNotificationLiveContentInstalled, 0);

  if (installation_info.content_type_ == XContentType::kProfile) {
    kernel_state_->xam_state()->profile_manager()->ReloadProfiles();
  }

  return error_code;
}

#if XE_PLATFORM_xendroid
static uint32_t StreamCrc32Update(uint32_t crc, const uint8_t* data, size_t len) {
  crc = ~crc;
#if defined(__ARM_FEATURE_CRC32)
  while (len >= 8) {
    uint64_t word = 0;
    std::memcpy(&word, data, sizeof(word));
    crc = __crc32d(crc, word);
    data += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = __crc32b(crc, *data++);
    --len;
  }
#else
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
  }
#endif
  return ~crc;
}

// Re-open the produced .zar and confirm it reproduces the source disc walk:
// the reader must open, and the enumerated file-count + total uncompressed
// bytes must equal what the pack pass measured. Catches truncation /
// short-write / missing-entry corruption -- the realistic SAFE-replace failure
// modes -- without a (slow on-device) per-file content rehash.
static bool VerifyZarchiveAgainstDevice(const std::filesystem::path& outputFile,
                                        uint64_t expected_files,
                                        uint64_t expected_bytes) {
  ZArchiveReader* reader = ZArchiveReader::OpenFromFile(outputFile);
  if (!reader) {
    return false;  // unreadable / truncated header
  }

  uint64_t got_files = 0;
  uint64_t got_bytes = 0;

  // BFS the archive tree starting at root ("").
  std::queue<std::string> queue;
  queue.push("");
  bool ok = true;

  while (ok && !queue.empty()) {
    std::string path = std::move(queue.front());
    queue.pop();

    ZArchiveNodeHandle node = reader->LookUp(path, true, true);
    if (node == ZARCHIVE_INVALID_NODE) {
      ok = false;
      break;
    }

    if (reader->IsFile(node)) {
      got_bytes += reader->GetFileSize(node);
      ++got_files;
      continue;
    }

    uint32_t count = reader->GetDirEntryCount(node);
    for (uint32_t i = 0; i < count; ++i) {
      ZArchiveReader::DirEntry de;
      if (!reader->GetDirEntry(node, i, de)) {
        ok = false;
        break;
      }
      std::string child = path.empty()
                              ? std::string(de.name)
                              : path + "/" + std::string(de.name);
      queue.push(std::move(child));
    }
  }

  delete reader;
  return ok && got_files == expected_files && got_bytes == expected_bytes;
}

X_STATUS Emulator::CompressDiscToZarchive(
    vfs::Device* device, const std::filesystem::path& outputFile,
    std::atomic<uint64_t>* progress_done, std::atomic<uint64_t>* progress_total) {
  if (!device) {
    return X_STATUS_INVALID_PARAMETER;
  }

  PackContext packContext;
  packContext.outputFilePath = outputFile;

  // ZArchiveWriter streams output through these callbacks; zstd compression
  // happens inside the writer.
  ZArchiveWriter zWriter(
      [](int32_t partIndex, void* ctx) {
        PackContext* packContext = reinterpret_cast<PackContext*>(ctx);
        packContext->currentOutputFile =
            std::ofstream(packContext->outputFilePath, std::ios::binary);
        if (!packContext->currentOutputFile.is_open()) {
          XELOGI("Failed to create output file: {}\n",
                 packContext->outputFilePath.string());
          packContext->hasError = true;
        }
      },
      [](const void* data, size_t length, void* ctx) {
        PackContext* packContext = reinterpret_cast<PackContext*>(ctx);
        packContext->currentOutputFile.write(
            reinterpret_cast<const char*>(data), length);
      },
      &packContext);

  if (packContext.hasError) {
    return X_STATUS_UNSUCCESSFUL;
  }

  std::vector<uint8_t> buffer(4 * 1024 * 1024);  // 4 MiB, matching ZArchiveWriter batch.
  uint64_t total_files = 0;
  uint64_t total_bytes = 0;     // bytes actually read + appended into the archive
  uint64_t expected_bytes = 0;  // sum of the disc's declared file sizes (independent)
  uint32_t source_crc32 = 0;    // hardware ARMv8 CRC32 across all packed stream bytes

  // Breadth-first walk of the mounted disc, mirroring ExtractContentFiles.
  vfs::Entry* root = device->ResolvePath("/");
  if (!root) {
    return X_STATUS_UNSUCCESSFUL;
  }

  // Pre-pass: sum the disc's declared file bytes so the UI can show a determinate
  // progress bar. Metadata only (no reads) -- cheap.
  if (progress_total || progress_done) {
    uint64_t grand_total = 0;
    std::queue<vfs::Entry*> sizeq;
    for (auto& child : root->children()) {
      sizeq.push(child.get());
    }
    while (!sizeq.empty()) {
      vfs::Entry* e = sizeq.front();
      sizeq.pop();
      for (auto& c : e->children()) {
        sizeq.push(c.get());
      }
      if (!(e->attributes() & vfs::kFileAttributeDirectory)) {
        grand_total += e->size();
      }
    }
    if (progress_total) progress_total->store(grand_total);
    if (progress_done) progress_done->store(0);
  }

  std::queue<vfs::Entry*> queue;
  for (auto& child : root->children()) {
    queue.push(child.get());
  }

  while (!queue.empty()) {
    vfs::Entry* entry = queue.front();
    queue.pop();
    for (auto& child : entry->children()) {
      queue.push(child.get());
    }

    // entry->path() is a guest path with backslashes; ZArchiveWriter (and the
    // DiscZarchiveDevice read-back) expect forward-slash RELATIVE paths.
    std::string rel = xe::utf8::fix_path_separators(entry->path(), '/');
    while (!rel.empty() && rel.front() == '/') {
      rel.erase(rel.begin());
    }
    if (rel.empty()) {
      continue;
    }

    if (entry->attributes() & vfs::kFileAttributeDirectory) {
      if (!zWriter.MakeDir(rel.c_str(), false)) {
        XELOGI("Failed to create archive directory {}\n", rel);
        return X_STATUS_UNSUCCESSFUL;
      }
      continue;
    }

    if (!zWriter.StartNewFile(rel.c_str())) {
      XELOGI("Failed to create archive file {}\n", rel);
      return X_STATUS_UNSUCCESSFUL;
    }

    // Prefer streaming ReadSync so multi-GB files inside .iso / SVOD / .xex
    // folders never require contiguous mmap; fall back to OpenMapped only if Open fails.
    vfs::File* in = nullptr;
    if (entry->Open(vfs::FileAccess::kFileReadData, &in) == X_STATUS_SUCCESS && in) {
      size_t remaining = entry->size();
      size_t offset = 0;
      while (remaining > 0) {
        size_t got = 0;
        const size_t ask = std::min<size_t>(buffer.size(), remaining);
        in->ReadSync(std::span<uint8_t>(buffer.data(), ask), offset, &got);
        if (got == 0) {
          break;
        }
        source_crc32 = StreamCrc32Update(source_crc32, buffer.data(), got);
        zWriter.AppendData(buffer.data(), got);
        offset += got;
        remaining -= got;
        total_bytes += got;
        if (progress_done) progress_done->fetch_add(got);
      }
      in->Destroy();
    } else if (entry->can_map()) {
      auto map = entry->OpenMapped(xe::MappedMemory::Mode::kRead);
      if (!map) {
        if (entry->size() != 0) {
          XELOGI("Failed to map archive file {}\n", rel);
          return X_STATUS_UNSUCCESSFUL;
        }
      } else {
        size_t remaining = map->size();
        size_t offset = 0;
        while (remaining > 0) {
          const size_t n = std::min<size_t>(buffer.size(), remaining);
          source_crc32 = StreamCrc32Update(source_crc32, map->data() + offset, n);
          zWriter.AppendData(map->data() + offset, n);
          offset += n;
          remaining -= n;
          total_bytes += n;
          if (progress_done) progress_done->fetch_add(n);
        }
        map->Close();
      }
    } else if (entry->size() != 0) {
      XELOGI("Failed to open archive file {}\n", rel);
      return X_STATUS_UNSUCCESSFUL;
    }

    ++total_files;
    expected_bytes += entry->size();

    if (packContext.hasError) {
      return X_STATUS_UNSUCCESSFUL;
    }
  }

  zWriter.Finalize();
  if (packContext.hasError) {
    return X_STATUS_UNSUCCESSFUL;
  }

  // The reader must see a flushed + closed file.
  packContext.currentOutputFile.flush();
  packContext.currentOutputFile.close();

  // Independent integrity check before declaring success: the bytes we actually
  // read must equal the disc's declared file sizes (catches a short/truncated
  // SOURCE read, which comparing the archive against the appended count alone
  // cannot see), AND the produced .zar must re-open and reproduce that declared
  // file count + byte total.
  if (total_bytes != expected_bytes ||
      !VerifyZarchiveAgainstDevice(outputFile, total_files, expected_bytes)) {
    std::error_code ec;
    std::filesystem::remove(outputFile, ec);  // never leave a bad .zar in place.
    return X_STATUS_UNSUCCESSFUL;
  }

  XELOGI("CompressDiscToZarchive: packed {} files ({} bytes, crc32={:08X}) -> {}",
         total_files, total_bytes, source_crc32, xe::path_to_utf8(outputFile));
  return X_STATUS_SUCCESS;
}
#endif  // XE_PLATFORM_xendroid

void Emulator::Pause() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (shutting_down_.load(std::memory_order_acquire) || !graphics_system_ ||
      !audio_system_) {
    // Lifecycle pause during the boot splash or teardown; nothing to park yet.
    return;
  }
  if (paused_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  // Park the subsystems while the guest clock still runs: the vblank pacer on
  // Android derives its deadlines from QueryGuestTickCount(), and a mid-packet
  // WAIT_REG_MEM in the command processor can only drain while vblanks keep
  // advancing. Two-phase audio pause eliminates the AB-BA deadlock where
  // XmaDecoder::Pause() parks the XMA worker while a guest audio CPU is still
  // blocked in host XmaContext::WaitForKick() (Forza Horizon 4D5309C9):
  // 1. PauseClientWorker() stops new guest audio callbacks & pauses AAudio
  //    while keeping XmaDecoder live.
  // 2. graphics_system_->Pause() drains CP + gates vblank while clock is live.
  // 3. kernel_state_->PauseForCheckpoint() parks all guest CPUs + I/O (any
  //    in-flight WaitForKick completes immediately because XmaDecoder is live).
  // 4. PauseXmaDecoder() parks the XMA worker with zero active guest CPUs.
  audio_system_->PauseClientWorker();
  graphics_system_->Pause();
  if (kernel_state_) {
    kernel_state_->PauseForCheckpoint();
  }
  audio_system_->PauseXmaDecoder();

  // Only once every thread is parked: the guest time must not advance while
  // paused, but it has to advance until the park has actually happened.
  Clock::HoldGuestTime(true);

  XELOGI("! EMULATOR PAUSED !");
}

void Emulator::Resume() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (shutting_down_.load(std::memory_order_acquire) || !graphics_system_ ||
      !audio_system_) {
    return;
  }
  if (!paused_.exchange(false, std::memory_order_acq_rel)) {
    return;
  }
  Clock::HoldGuestTime(false);
  XELOGI("! EMULATOR RESUMED !");

  // Exact reverse of Pause(): wake XmaDecoder BEFORE releasing guest CPUs so
  // the first Context*Kick immediately finds a live XMA worker.
  audio_system_->ResumeXmaDecoder();
  if (kernel_state_) {
    kernel_state_->ResumeFromCheckpoint();
  }
  graphics_system_->Resume();
  audio_system_->ResumeClientWorker();
}

Emulator::XsavOpStatus Emulator::CanSaveOrRestoreStateStatus() const {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (shutting_down_.load(std::memory_order_acquire) || !graphics_system_ ||
      !audio_system_ || !kernel_state_ || !memory_ || !processor_ ||
      !title_id_.has_value()) {
    return XsavOpStatus::kNotReady;
  }
  std::string gpu_reject_reason;
  if (!graphics_system_->CanSaveOrRestoreState(&gpu_reject_reason)) {
    return MapGpuRejectReasonToXsavOpStatus(gpu_reject_reason);
  }
  return XsavOpStatus::kOk;
}

bool Emulator::SaveToStream(ByteStream* stream) {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  last_xsav_op_status_ = XsavOpStatus::kIoOrInternalError;
  if (shutting_down_.load(std::memory_order_acquire) || !stream ||
      !graphics_system_ || !audio_system_ || !kernel_state_ || !memory_ ||
      !processor_) {
    last_xsav_op_status_ = XsavOpStatus::kNotReady;
    return false;
  }
  std::string gpu_reject_reason;
  if (!graphics_system_->CanSaveOrRestoreState(&gpu_reject_reason)) {
    XELOGE("Emulator::SaveToStream: pre-check rejected save: {}",
           gpu_reject_reason);
    last_xsav_op_status_ = MapGpuRejectReasonToXsavOpStatus(gpu_reject_reason);
    return false;
  }
  const bool was_paused = paused_.load(std::memory_order_acquire);
  if (!was_paused) {
    Pause();
  }
  if (!audio_system_->WaitForWorkerParkedForCheckpoint(
          std::chrono::milliseconds(1000))) {
    XELOGE(
        "Emulator::SaveToStream: aborting because audio worker is still active "
        "(pause_state={})",
        static_cast<int>(audio_system_->pause_state()));
    last_xsav_op_status_ = XsavOpStatus::kAudioPauseTimeout;
    if (!was_paused) {
      Resume();
    }
    return false;
  }

  auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
    return XXH3_64bits(data, len);
  };

  const size_t start_offset = stream->offset();
  const Clock::SavedState clock_state = Clock::SaveState();

  bool has_session_jit_stacks = false;
  if (auto* backend = processor_->backend()) {
    auto threads =
        kernel_state_->object_table()->GetObjectsByType<kernel::XThread>();
    for (const auto& thread : threads) {
      if (thread && thread->fiber() &&
          (thread->has_restored_jit_stack() ||
           (thread->is_running() && thread->thread_state() &&
            backend->HostToGuestNestDepth(thread->thread_state()->context()) >
                0u))) {
        has_session_jit_stacks = true;
        break;
      }
    }
  }

  XsavEnvelopeHeader hdr{};
  hdr.magic = kXsavMagic;
  hdr.format_version = kXsavFormatVersion;
  hdr.header_size = sizeof(XsavEnvelopeHeader);
  hdr.flags = (title_id_.has_value() ? kXsavFlagHasTitleId : kXsavFlagNone) |
              (has_session_jit_stacks ? kXsavFlagHasSessionJitStacks
                                      : kXsavFlagNone);
  hdr.title_id = title_id_.value_or(0u);
  hdr.section_count = kXsavExpectedSectionCount;
  const auto unix_sec = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
  hdr.saved_timestamp_unix = unix_sec > 0 ? static_cast<uint64_t>(unix_sec) : 0u;
  hdr.session_code_cookie = xsav_session_cookie_;
  hdr.clock_time_scalar = clock_state.time_scalar;
  hdr.clock_tick_frequency = clock_state.tick_frequency;
  hdr.clock_system_time_base = clock_state.system_time_base;
  hdr.clock_guest_tick_count = clock_state.guest_tick_count;
  static constexpr char kBuildTag[] = "xendroid-xsav-v3";
  std::memcpy(hdr.build_tag, kBuildTag,
              std::min(sizeof(hdr.build_tag) - 1, sizeof(kBuildTag)));
  stream->Write(&hdr, sizeof(hdr));

  // It's important we don't hold the global lock here! XThreads need to step
  // forward (possibly through guarded regions) without worry!
  auto write_section = [&](uint32_t fourcc, auto&& save_fn) -> bool {
    const size_t sec_hdr_off = stream->offset();
    XsavSectionHeader sec_hdr{};
    sec_hdr.fourcc = fourcc;
    sec_hdr.section_version = kXsavSectionVersion;
    stream->Write(&sec_hdr, sizeof(sec_hdr));
    const size_t sec_data_off = stream->offset();
    if (!stream->ok() || !save_fn(stream) || !stream->ok()) {
      return false;
    }
    const size_t sec_end_off = stream->offset();
    const size_t sec_size = sec_end_off - sec_data_off;
    sec_hdr.section_size = static_cast<uint64_t>(sec_size);
    sec_hdr.section_xxh3 =
        xxh3_hash(stream->data() + sec_data_off, sec_size);
    stream->set_offset(sec_hdr_off);
    stream->Write(&sec_hdr, sizeof(sec_hdr));
    stream->set_offset(sec_end_off);
    return stream->ok();
  };

  bool ok = stream->ok();
  if (ok) {
    ok = write_section(kXsavSecProc,
                       [this](ByteStream* s) { return processor_->Save(s); });
  }
  if (ok) {
    ok = write_section(
        kXsavSecGrfx,
        [this](ByteStream* s) { return graphics_system_->Save(s); });
  }
  if (ok) {
    ok = write_section(
        kXsavSecAudi,
        [this](ByteStream* s) { return audio_system_->Save(s); });
  }
  if (ok) {
    ok = write_section(
        kXsavSecKrnl,
        [this](ByteStream* s) { return kernel_state_->Save(s); });
  }
  if (ok) {
    ok = write_section(kXsavSecMemo,
                       [this](ByteStream* s) { return memory_->Save(s); });
  }
  if (ok) {
    const size_t payload_begin = start_offset + sizeof(XsavEnvelopeHeader);
    const size_t payload_end = stream->offset();
    const uint64_t payload_hash =
        xxh3_hash(stream->data() + payload_begin, payload_end - payload_begin);
    const uint64_t total_size = static_cast<uint64_t>(
        (payload_end - start_offset) + sizeof(XsavEnvelopeFooter));

    XsavEnvelopeFooter ftr{};
    ftr.magic = kXsavFooterMagic;
    ftr.section_count = kXsavExpectedSectionCount;
    ftr.total_size = total_size;
    ftr.payload_xxh3 = payload_hash;
    stream->Write(&ftr, sizeof(ftr));

    const size_t end_offset = stream->offset();
    if (!has_session_jit_stacks ||
        kernel_state_->last_save_jit_stacks_relocatable()) {
      hdr.flags |= kXsavFlagRelocatableJitStacks;
    }
    hdr.total_size = total_size;
    hdr.payload_xxh3 = payload_hash;
    hdr.header_xxh3 =
        xxh3_hash(&hdr, offsetof(XsavEnvelopeHeader, header_xxh3));
    stream->set_offset(start_offset);
    stream->Write(&hdr, sizeof(hdr));
    stream->set_offset(end_offset);
    ok = stream->ok();
  }

  last_xsav_op_status_ =
      ok ? XsavOpStatus::kOk : XsavOpStatus::kIoOrInternalError;
  if (!was_paused) {
    Resume();
  }
  return ok;
}

bool Emulator::RestoreFromStream(ByteStream* stream) {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  last_xsav_op_status_ = XsavOpStatus::kIoOrInternalError;
  if (shutting_down_.load(std::memory_order_acquire) || !stream ||
      !graphics_system_ || !audio_system_ || !kernel_state_ || !memory_ ||
      !processor_) {
    last_xsav_op_status_ = XsavOpStatus::kNotReady;
    return false;
  }

  // Pre-validate the ENTIRE XSAV envelope (header, version, section bounds,
  // section versions, footer, and XXH3 checksums) BEFORE pausing or touching
  // any live emulator state.
  auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
    return XXH3_64bits(data, len);
  };
  const size_t base_offset = stream->offset();
  const uint8_t* raw_base = stream->data() + base_offset;
  XsavParsedEnvelope parsed{};
  const XsavValidationStatus validation = PrevalidateXsavEnvelope(
      raw_base, stream->remaining(), xxh3_hash, &parsed);
  if (validation != XsavValidationStatus::kOk) {
    XELOGE(
        "Emulator::RestoreFromStream: pre-validation rejected snapshot "
        "(status={}, failed_section={}, magic={:08X}, ver={}, size={}/{})",
        XsavValidationStatusName(validation), parsed.failed_section_index,
        parsed.header.magic, parsed.header.format_version,
        parsed.header.total_size, stream->remaining());
    last_xsav_op_status_ = XsavOpStatus::kCorruptOrTruncated;
    return false;
  }

  const bool has_title_id =
      (parsed.header.flags & kXsavFlagHasTitleId) != 0u;
  std::optional<uint32_t> title_id;
  if (has_title_id) {
    title_id = parsed.header.title_id;
  }
  if (title_id_ != title_id) {
    // Swapping between titles is unsupported at the moment.
    XELOGE("Emulator::RestoreFromStream: title_id mismatch");
    last_xsav_op_status_ = XsavOpStatus::kTitleMismatch;
    return false;
  }
  if (!ValidateXsavSessionCompatibility(parsed.header, xsav_session_cookie_)) {
    XELOGE(
        "Emulator::RestoreFromStream: rejecting incompatible snapshot "
        "(flags={:08X}, saved_cookie={:016X}, current={:016X})",
        parsed.header.flags, parsed.header.session_code_cookie,
        xsav_session_cookie_);
    last_xsav_op_status_ = XsavOpStatus::kUnrelocatableColdStart;
    return false;
  }
  std::string gpu_reject_reason;
  if (!graphics_system_->CanSaveOrRestoreState(&gpu_reject_reason)) {
    XELOGE("Emulator::RestoreFromStream: pre-check rejected restore before "
           "mutating state: {}",
           gpu_reject_reason);
    last_xsav_op_status_ = MapGpuRejectReasonToXsavOpStatus(gpu_reject_reason);
    return false;
  }
  Clock::SavedState clock_state{};
  clock_state.time_scalar = parsed.header.clock_time_scalar;
  clock_state.tick_frequency = parsed.header.clock_tick_frequency;
  clock_state.system_time_base = parsed.header.clock_system_time_base;
  clock_state.guest_tick_count = parsed.header.clock_guest_tick_count;

  const bool was_paused = paused_.load(std::memory_order_acquire);
  if (!was_paused) {
    Pause();
  }

  // Wait for Audio Worker to park BEFORE acquiring global_critical_region or
  // mutating live emulator state. If Pause() hit the 500 ms kTimedOutPause cap
  // while a guest audio callback was still running, aborting here avoids both
  // a data race on AudioSystem and a half-torn restore.
  if (!audio_system_->WaitForWorkerParkedForCheckpoint(
          std::chrono::milliseconds(1000))) {
    XELOGE(
        "Emulator::RestoreFromStream: aborting because audio worker is still "
        "active (pause_state={})",
        static_cast<int>(audio_system_->pause_state()));
    last_xsav_op_status_ = XsavOpStatus::kAudioPauseTimeout;
    if (!was_paused) {
      Resume();
    }
    return false;
  }

  {
    std::unique_lock<std::mutex> lock(exit_wait_mutex_);
    restoring_.store(true, std::memory_order_release);
    ++restore_epoch_;
    main_thread_.reset();
    if (restore_wake_event_) {
      restore_wake_event_->Set();
    }
    exit_wait_cv_.wait(lock, [this]() { return !in_main_wait_; });
  }

  auto lock = global_critical_region::AcquireDirect();
  kernel_state_->PrepareForRestore();

  bool section_stream_error = false;
  auto restore_section = [&](size_t idx, const char* name,
                             auto&& restore_fn) -> bool {
    const auto& span = parsed.sections[idx];
    ByteStream sec_stream(const_cast<uint8_t*>(raw_base + span.payload_offset),
                          span.payload_size);
    if (!restore_fn(&sec_stream) || sec_stream.has_error()) {
      section_stream_error = section_stream_error || sec_stream.has_error();
      XELOGE("Could not restore {}! (sec_off={}/{})", name, sec_stream.offset(),
             span.payload_size);
      return false;
    }
    return true;
  };

  bool ok = true;
  if (!restore_section(0, "processor",
                       [this](ByteStream* s) { return processor_->Restore(s); })) {
    ok = false;
  }
  if (ok && !restore_section(1, "graphics", [this](ByteStream* s) {
        return graphics_system_->Restore(s);
      })) {
    ok = false;
  }
  if (ok && !restore_section(2, "audio", [this](ByteStream* s) {
        return audio_system_->Restore(s);
      })) {
    ok = false;
  }
  if (ok && !restore_section(3, "kernel", [this](ByteStream* s) {
        return kernel_state_->Restore(s);
      })) {
    ok = false;
  }
  if (ok && !restore_section(4, "memory", [this](ByteStream* s) {
        return memory_->Restore(s);
      })) {
    ok = false;
  }
  if (ok) {
    stream->set_offset(base_offset +
                       static_cast<size_t>(parsed.header.total_size));
  }

  if (!ok) {
    last_xsav_op_status_ = section_stream_error
                               ? XsavOpStatus::kCorruptOrTruncated
                               : XsavOpStatus::kIoOrInternalError;
    {
      std::lock_guard<std::mutex> exit_lock(exit_wait_mutex_);
      restoring_.store(false, std::memory_order_release);
    }
    exit_wait_cv_.notify_all();
    restore_fence_.Signal();
    return false;
  }

  Clock::RestoreState(clock_state);
  if (processor_->backend()) {
    processor_->backend()->OnPostMemoryRestore(
        processor_->dynamic_code_enabled());
  }
  const bool needs_cross_session_jit_reloc =
      (parsed.header.flags & kXsavFlagHasSessionJitStacks) != 0u &&
      (xsav_session_cookie_ == 0u ||
       parsed.header.session_code_cookie != xsav_session_cookie_);
  if (needs_cross_session_jit_reloc &&
      !kernel_state_->RelocateRestoredJitStacks()) {
    XELOGE(
        "Emulator::RestoreFromStream: cross-session A64 JIT stack relocation "
        "failed (saved_cookie={:016X}, current={:016X})",
        parsed.header.session_code_cookie, xsav_session_cookie_);
    last_xsav_op_status_ = XsavOpStatus::kUnrelocatableColdStart;
    {
      std::lock_guard<std::mutex> exit_lock(exit_wait_mutex_);
      restoring_.store(false, std::memory_order_release);
    }
    exit_wait_cv_.notify_all();
    restore_fence_.Signal();
    return false;
  }
  if (graphics_system_->command_processor()) {
    graphics_system_->command_processor()->InvalidateGpuMemory();
  }
  kernel_state_->PostMemoryRestore();
  graphics_system_->RebindHostThreadHandle();
  audio_system_->RebindHostThreadHandle(kernel_state_.get());

  // Update the main thread.
  {
    std::lock_guard<std::mutex> exit_lock(exit_wait_mutex_);
    auto threads =
        kernel_state_->object_table()->GetObjectsByType<kernel::XThread>();
    for (auto& thread : threads) {
      if (thread && thread->main_thread()) {
        main_thread_ = thread;
        break;
      }
    }
  }

  if (auto cb = xe::internal::pad_checkpoint_reset_callback().load(
          std::memory_order_acquire)) {
    cb();
  }

  if (!was_paused) {
    Resume();
  }

  {
    std::lock_guard<std::mutex> exit_lock(exit_wait_mutex_);
    restoring_.store(false, std::memory_order_release);
  }
  exit_wait_cv_.notify_all();
  restore_fence_.Signal();
  last_xsav_op_status_ = XsavOpStatus::kOk;
  return true;
}

bool Emulator::SaveToMemory() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (shutting_down_.load(std::memory_order_acquire)) {
    return false;
  }
  std::vector<uint8_t> buf;
  ByteStream stream(&buf);
  if (!SaveToStream(&stream)) {
    return false;
  }
  buf.resize(stream.offset());
  if (buf.empty()) {
    return false;
  }
  xsav_slots_.StorePrimary(std::move(buf));
  return true;
}

bool Emulator::SaveUndoSnapshot() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (shutting_down_.load(std::memory_order_acquire)) {
    last_xsav_op_status_ = XsavOpStatus::kNotReady;
    return false;
  }
  std::vector<uint8_t> buf;
  ByteStream stream(&buf);
  if (!SaveToStream(&stream)) {
    return false;
  }
  buf.resize(stream.offset());
  if (buf.empty()) {
    last_xsav_op_status_ = XsavOpStatus::kIoOrInternalError;
    return false;
  }
  xsav_slots_.StoreUndo(std::move(buf));
  return true;
}

bool Emulator::RestoreFromMemory(bool capture_undo) {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (shutting_down_.load(std::memory_order_acquire)) {
    return false;
  }
  std::vector<uint8_t> buf;
  if (!xsav_slots_.CopyPrimary(buf)) {
    return false;
  }
  if (capture_undo) {
    const XsavOpStatus ready_status = CanSaveOrRestoreStateStatus();
    if (ready_status != XsavOpStatus::kOk) {
      last_xsav_op_status_ = ready_status;
      return false;
    }
    auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
      return XXH3_64bits(data, len);
    };
    const XsavOpStatus pre_status = PrevalidateXsavRestoreBuffer(
        buf.data(), buf.size(), xxh3_hash, title_id_.has_value(),
        title_id_.value_or(0u), xsav_session_cookie_);
    if (pre_status != XsavOpStatus::kOk) {
      last_xsav_op_status_ = pre_status;
      return false;
    }
    const bool was_paused = paused_.load(std::memory_order_acquire);
    if (!was_paused) {
      Pause();
    }
    if (!audio_system_->WaitForWorkerParkedForCheckpoint(
            std::chrono::milliseconds(1000))) {
      last_xsav_op_status_ = XsavOpStatus::kAudioPauseTimeout;
      if (!was_paused) {
        Resume();
      }
      return false;
    }
    SaveUndoSnapshot();
    ByteStream stream(buf.data(), buf.size());
    const bool restored = RestoreFromStream(&stream);
    if (restored && !was_paused) {
      Resume();
    }
    return restored;
  }
  ByteStream stream(buf.data(), buf.size());
  return RestoreFromStream(&stream);
}

Emulator::XsavOpStatus Emulator::UndoLastRestoreWithStatus() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  const XsavOpStatus ready_status = CanSaveOrRestoreStateStatus();
  if (ready_status != XsavOpStatus::kOk) {
    return ready_status;
  }
  std::vector<uint8_t> buf;
  if (!xsav_slots_.CopyUndo(buf)) {
    return XsavOpStatus::kNotReady;
  }
  ByteStream stream(buf.data(), buf.size());
  if (!RestoreFromStream(&stream)) {
    return last_xsav_op_status_ != XsavOpStatus::kOk
               ? last_xsav_op_status_
               : XsavOpStatus::kIoOrInternalError;
  }
  return XsavOpStatus::kOk;
}

bool Emulator::UndoLastRestore() {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  return UndoLastRestoreWithStatus() == XsavOpStatus::kOk;
}

void Emulator::ClearInMemorySaves() { xsav_slots_.Clear(); }

bool Emulator::SaveToFile(const std::filesystem::path& path) {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (path.empty()) {
    last_xsav_op_status_ = XsavOpStatus::kInvalidPath;
    return false;
  }
  if (shutting_down_.load(std::memory_order_acquire)) {
    last_xsav_op_status_ = XsavOpStatus::kNotReady;
    return false;
  }
  std::vector<uint8_t> buf;
  ByteStream stream(&buf);
  if (!SaveToStream(&stream)) {
    if (last_xsav_op_status_ == XsavOpStatus::kOk) {
      last_xsav_op_status_ = XsavOpStatus::kIoOrInternalError;
    }
    return false;
  }
  buf.resize(stream.offset());
  if (buf.empty() || !WriteFileAtomically(path, buf.data(), buf.size())) {
    XELOGE("Emulator::SaveToFile: atomic write failed for {}",
           xe::path_to_utf8(path));
    last_xsav_op_status_ = XsavOpStatus::kIoOrInternalError;
    return false;
  }
  last_xsav_op_status_ = XsavOpStatus::kOk;
  return true;
}

Emulator::XsavOpStatus Emulator::SaveToFileWithStatus(
    const std::filesystem::path& path) {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (path.empty()) {
    return XsavOpStatus::kInvalidPath;
  }
  const XsavOpStatus ready_status = CanSaveOrRestoreStateStatus();
  if (ready_status != XsavOpStatus::kOk) {
    return ready_status;
  }
  if (!SaveToFile(path)) {
    return last_xsav_op_status_ != XsavOpStatus::kOk
               ? last_xsav_op_status_
               : XsavOpStatus::kIoOrInternalError;
  }
  return XsavOpStatus::kOk;
}

Emulator::XsavOpStatus Emulator::RestoreFromFileWithUndo(
    const std::filesystem::path& path, bool save_undo_before_restore) {
  std::lock_guard<std::recursive_mutex> transition_lock(
      state_transition_mutex_);
  if (path.empty()) {
    return XsavOpStatus::kInvalidPath;
  }
  const XsavOpStatus ready_status = CanSaveOrRestoreStateStatus();
  if (ready_status != XsavOpStatus::kOk) {
    return ready_status;
  }

  std::error_code ec;
  const auto fstatus = std::filesystem::status(path, ec);
  if (ec || !std::filesystem::is_regular_file(fstatus)) {
    return XsavOpStatus::kInvalidPath;
  }
  const uintmax_t file_bytes = std::filesystem::file_size(path, ec);
  if (ec) {
    return XsavOpStatus::kIoOrInternalError;
  }
  if (file_bytes < sizeof(XsavEnvelopeHeader) + sizeof(XsavEnvelopeFooter)) {
    return XsavOpStatus::kCorruptOrTruncated;
  }

  auto map = MappedMemory::Open(path, MappedMemory::Mode::kRead);
  if (!map) {
    return XsavOpStatus::kIoOrInternalError;
  }

  // Pre-validate the entire XSAV envelope, title_id, and session compatibility
  // BEFORE pausing or overwriting the Undo snapshot!
  auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
    return XXH3_64bits(data, len);
  };
  XsavParsedEnvelope parsed{};
  const XsavValidationStatus validation =
      PrevalidateXsavEnvelope(map->data(), map->size(), xxh3_hash, &parsed);
  if (validation != XsavValidationStatus::kOk) {
    XELOGE(
        "Emulator::RestoreFromFileWithUndo: pre-validation rejected '{}' "
        "(status={}, failed_section={})",
        xe::path_to_utf8(path), XsavValidationStatusName(validation),
        parsed.failed_section_index);
    return XsavOpStatus::kCorruptOrTruncated;
  }

  const bool has_title_id = (parsed.header.flags & kXsavFlagHasTitleId) != 0u;
  std::optional<uint32_t> snap_title_id;
  if (has_title_id) {
    snap_title_id = parsed.header.title_id;
  }
  if (title_id_ != snap_title_id) {
    XELOGE("Emulator::RestoreFromFileWithUndo: title_id mismatch");
    return XsavOpStatus::kTitleMismatch;
  }
  if (!ValidateXsavSessionCompatibility(parsed.header, xsav_session_cookie_)) {
    XELOGE(
        "Emulator::RestoreFromFileWithUndo: rejecting incompatible snapshot "
        "(flags={:08X}, saved_cookie={:016X}, current={:016X})",
        parsed.header.flags, parsed.header.session_code_cookie,
        xsav_session_cookie_);
    return XsavOpStatus::kUnrelocatableColdStart;
  }

  // Single Pause -> optional Undo -> Restore -> single Resume window.
  const bool was_paused = paused_.load(std::memory_order_acquire);
  if (!was_paused) {
    Pause();
  }
  if (!audio_system_->WaitForWorkerParkedForCheckpoint(
          std::chrono::milliseconds(1000))) {
    XELOGE(
        "Emulator::RestoreFromFileWithUndo: aborting because audio worker is "
        "still active (pause_state={})",
        static_cast<int>(audio_system_->pause_state()));
    if (!was_paused) {
      Resume();
    }
    return XsavOpStatus::kAudioPauseTimeout;
  }

  if (save_undo_before_restore) {
    if (!SaveUndoSnapshot()) {
      XELOGW(
          "Emulator::RestoreFromFileWithUndo: SaveUndoSnapshot failed "
          "(status={}); continuing restore while preserving previous undo",
          static_cast<int>(last_xsav_op_status_));
    }
  }

  ByteStream stream(const_cast<uint8_t*>(map->data()), map->size());
  const bool restored = RestoreFromStream(&stream);
  const XsavOpStatus restore_status =
      restored ? XsavOpStatus::kOk
               : (last_xsav_op_status_ != XsavOpStatus::kOk
                      ? last_xsav_op_status_
                      : XsavOpStatus::kIoOrInternalError);

  if (restored && !was_paused) {
    Resume();
  }
  return restore_status;
}

bool Emulator::RestoreFromFile(const std::filesystem::path& path) {
  return RestoreFromFileWithUndo(path, false) == XsavOpStatus::kOk;
}

bool Emulator::ReadXsavFileMetadata(const std::filesystem::path& path,
                                    XsavMetadata* out) const {
  if (!out) {
    return false;
  }
  auto map = MappedMemory::Open(path, MappedMemory::Mode::kRead);
  if (!map) {
    return false;
  }
  auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
    return XXH3_64bits(data, len);
  };
  return ReadXsavMetadataFromBuffer(map->data(), map->size(), xxh3_hash, out) ==
         XsavValidationStatus::kOk;
}

void Emulator::StartXsavWorker() {
  std::lock_guard<std::mutex> lock(xsav_cmd_mutex_);
  if (xsav_worker_thread_.joinable()) {
    return;
  }
  xsav_cmd_stop_ = false;
  xsav_worker_thread_ = std::thread(&Emulator::XsavWorkerLoop, this);
}

void Emulator::StopXsavWorker() {
  {
    std::lock_guard<std::mutex> lock(xsav_cmd_mutex_);
    xsav_cmd_stop_ = true;
    xsav_cmd_queue_.clear();
    pending_mark_pause_.reset();
  }
  xsav_cmd_cv_.notify_all();
  if (graphics_system_ && graphics_system_->command_processor()) {
    graphics_system_->command_processor()->ClearMarkPauseYield();
  }
  if (xsav_worker_thread_.joinable()) {
    xsav_worker_thread_.join();
  }
  if (graphics_system_ && graphics_system_->command_processor()) {
    graphics_system_->command_processor()->ClearMarkPauseYield();
  }
}

void Emulator::EnqueueMarkPause(const char* latched_mark) {
  if (!latched_mark || latched_mark[0] == '\0') {
    if (graphics_system_ && graphics_system_->command_processor()) {
      graphics_system_->command_processor()->ClearMarkPauseYield();
    }
    return;
  }
  bool enqueued = false;
  {
    std::lock_guard<std::mutex> lock(xsav_cmd_mutex_);
    if (!xsav_cmd_stop_) {
      pending_mark_pause_ = std::string(latched_mark);
      enqueued = true;
    }
  }
  if (enqueued) {
    xsav_cmd_cv_.notify_one();
  } else if (graphics_system_ && graphics_system_->command_processor()) {
    graphics_system_->command_processor()->ClearMarkPauseYield();
  }
}

void Emulator::EnqueueXsavCommand(const char* raw_cmd) {
  const std::string cmd = raw_cmd ? std::string(raw_cmd) : std::string();
  std::lock_guard<std::mutex> lock(xsav_cmd_mutex_);
  if (cmd.empty()) {
    last_xsav_cmd_.clear();
    return;
  }
  if (cmd == last_xsav_cmd_) {
    return;
  }
  if (cmd.starts_with("save_mem@")) {
    const auto spec = xendroid::ParseXsavCommandSpec(cmd);
    if (spec.valid && xe::logging::GetFrameNumber() < spec.entry_frame) {
      return;
    }
  }
  last_xsav_cmd_ = cmd;
  xsav_cmd_queue_.push_back(cmd);
  xsav_cmd_cv_.notify_one();
}

void Emulator::XsavWorkerLoop() {
  xe::threading::set_name("XSAV Worker");
  auto clear_mark_pause_yield = [this]() {
    if (graphics_system_ && graphics_system_->command_processor()) {
      graphics_system_->command_processor()->ClearMarkPauseYield();
    }
  };
  auto read_bench_mark = []() -> std::string {
#if defined(__ANDROID__)
    char cur_mark[PROP_VALUE_MAX] = {};
    const int cur_len =
        __system_property_get("debug.xendroid.bench_mark", cur_mark);
    return cur_len > 0 ? std::string(cur_mark) : std::string();
#else
    return std::string();
#endif
  };
  while (true) {
    std::string raw_cmd;
    std::string mark_pause_latched;
    {
      std::unique_lock<std::mutex> lock(xsav_cmd_mutex_);
      while (!xsav_cmd_stop_ && !pending_mark_pause_.has_value() &&
             xsav_cmd_queue_.empty()) {
        if (xsav_paused_) {
          xsav_cmd_cv_.wait_for(lock, std::chrono::milliseconds(50), [this]() {
            return xsav_cmd_stop_ || pending_mark_pause_.has_value() ||
                   !xsav_cmd_queue_.empty();
          });
#if defined(__ANDROID__)
          if (!xsav_cmd_stop_ && !pending_mark_pause_.has_value() &&
              xsav_cmd_queue_.empty()) {
            char xsav_cmd_value[PROP_VALUE_MAX] = {};
            const int len = __system_property_get("debug.xendroid.xsav_cmd",
                                                  xsav_cmd_value);
            const std::string polled =
                len > 0 ? std::string(xsav_cmd_value) : std::string();
            if (polled.empty()) {
              last_xsav_cmd_.clear();
            } else if (polled != last_xsav_cmd_) {
              last_xsav_cmd_ = polled;
              xsav_cmd_queue_.push_back(polled);
            }
          }
#endif
        } else {
          xsav_cmd_cv_.wait(lock, [this]() {
            return xsav_cmd_stop_ || pending_mark_pause_.has_value() ||
                   !xsav_cmd_queue_.empty();
          });
        }
      }
      if (xsav_cmd_stop_ && xsav_cmd_queue_.empty()) {
        pending_mark_pause_.reset();
        break;
      }
      if (pending_mark_pause_.has_value()) {
        mark_pause_latched = std::move(*pending_mark_pause_);
        pending_mark_pause_.reset();
      } else {
        raw_cmd = std::move(xsav_cmd_queue_.front());
        xsav_cmd_queue_.erase(xsav_cmd_queue_.begin());
      }
    }

    if (!mark_pause_latched.empty()) {
      if (read_bench_mark() != mark_pause_latched) {
        clear_mark_pause_yield();
        continue;
      }
      const auto freeze_start = std::chrono::steady_clock::now();
      const bool was_already_paused = paused_.load(std::memory_order_acquire);
      if (!was_already_paused) {
        Pause();
      }
      clear_mark_pause_yield();

      while (true) {
        const std::string cur_mark = read_bench_mark();
        const std::string_view cur_sv(cur_mark);
        bool has_pending_xsav_cmd = false;
        bool stop_requested = false;
        {
          std::lock_guard<std::mutex> lock(xsav_cmd_mutex_);
#if defined(__ANDROID__)
          if (!xsav_cmd_stop_ && xsav_cmd_queue_.empty() &&
              cur_sv == mark_pause_latched) {
            char xsav_cmd_value[PROP_VALUE_MAX] = {};
            const int len = __system_property_get("debug.xendroid.xsav_cmd",
                                                  xsav_cmd_value);
            const std::string polled =
                len > 0 ? std::string(xsav_cmd_value) : std::string();
            if (polled.empty()) {
              last_xsav_cmd_.clear();
            } else if (polled != last_xsav_cmd_) {
              const auto polled_spec = xendroid::ParseXsavCommandSpec(polled);
              const bool is_framed_pause =
                  polled_spec.valid &&
                  polled_spec.kind == xendroid::XsavCommandKind::kPause &&
                  polled_spec.has_frame_target;
              if (!is_framed_pause) {
                last_xsav_cmd_ = polled;
                xsav_cmd_queue_.push_back(polled);
              }
            }
          }
#endif
          has_pending_xsav_cmd = !xsav_cmd_queue_.empty();
          stop_requested = xsav_cmd_stop_;
        }
        const uint64_t elapsed_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - freeze_start)
                .count());
        if (xendroid::ShouldReleaseMarkPause(
                mark_pause_latched, cur_sv, has_pending_xsav_cmd,
                !stop_requested, elapsed_ms)) {
          break;
        }
        std::unique_lock<std::mutex> lock(xsav_cmd_mutex_);
        xsav_cmd_cv_.wait_for(lock, std::chrono::milliseconds(4), [this]() {
          return xsav_cmd_stop_ || !xsav_cmd_queue_.empty();
        });
      }

      if (!was_already_paused) {
        Resume();
      }
      clear_mark_pause_yield();

      const double released_elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - freeze_start)
              .count();
      XELOGI("XDROID-XSAV: mark_pause released elapsed_ms={:.1f}",
             released_elapsed_ms);
      xe::FlushLog();
      continue;
    }

    const xendroid::XsavCommandSpec spec =
        xendroid::ParseXsavCommandSpec(raw_cmd);
    if (!spec.valid) {
      XELOGW("XDROID-XSAV: invalid cmd '{}'", raw_cmd);
      continue;
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    const char* status_word = "failed";
    const char* op_name = "unknown";
    std::filesystem::path resolved_path;

    switch (spec.kind) {
      case xendroid::XsavCommandKind::kSaveMem:
        op_name = "save_mem";
        ok = SaveToMemory();
        status_word = ok ? "saved" : "failed";
        break;
      case xendroid::XsavCommandKind::kRestoreMem:
        op_name = "restore_mem";
        ok = RestoreFromMemory();
        if (ok && xsav_paused_) {
          Resume();
          xsav_paused_ = false;
        }
        status_word = ok ? "restored" : "failed";
        break;
      case xendroid::XsavCommandKind::kSaveFile:
        op_name = "save_file";
        if (xendroid::ResolveSafeXsavPath(storage_root_, spec.path,
                                          resolved_path)) {
          ok = SaveToFile(resolved_path);
        }
        status_word = ok ? "saved" : "failed";
        break;
      case xendroid::XsavCommandKind::kRestoreFile:
        op_name = "restore_file";
        if (xendroid::ResolveSafeXsavPath(storage_root_, spec.path,
                                          resolved_path)) {
          ok = RestoreFromFile(resolved_path);
        }
        if (ok && xsav_paused_) {
          Resume();
          xsav_paused_ = false;
        }
        status_word = ok ? "restored" : "failed";
        break;
      case xendroid::XsavCommandKind::kPause:
        op_name = "pause";
        Pause();
        xsav_paused_ = true;
        ok = true;
        status_word = "paused";
        break;
      case xendroid::XsavCommandKind::kResume:
        op_name = "resume";
        if (xsav_paused_ || paused_.load(std::memory_order_acquire)) {
          Resume();
          xsav_paused_ = false;
        }
        ok = true;
        status_word = "resumed";
        break;
      case xendroid::XsavCommandKind::kNone:
      default:
        break;
    }

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    const size_t mem_bytes = xsav_slots_.PrimarySize();
    XELOGI("XDROID-XSAV: {} op={} bytes={} elapsed_ms={:.2f} frame={} nonce={}",
           status_word, op_name, mem_bytes, elapsed_ms,
           xe::logging::GetFrameNumber(), spec.nonce);
    xe::FlushLog();
  }
}

void Emulator::RelaunchTitle(const std::string& host_path,
                             const std::string& launch_module,
                             uint32_t launch_flags,
                             std::vector<uint8_t> launch_data
#if XE_PLATFORM_xendroid
                             ,
                             uint32_t caller_thread_id
#endif
) {
  XELOGI(
      "RelaunchTitle: starting full in-process relaunch, target={}, module={}",
      host_path, launch_module);

  // Tell WaitUntilExit not to fire on_exit when main thread dies.
  relaunching_ = true;

  // Stop the dispatch thread gracefully before force-terminating threads,
  // otherwise TerminateThread corrupts the CV it's blocked on.
  kernel_state_->ShutdownDispatchThread();

  // Stop the GPU command processor before terminating guest threads so its
  // worker can cleanly run ShutdownContext and free its Vulkan resources.
  if (graphics_system_ && graphics_system_->command_processor()) {
    graphics_system_->command_processor()->Shutdown();
  }
  // The other host workers too, as they're not terminated below.
  if (graphics_system_) {
    graphics_system_->StopFrameLimiter();
  }
  if (audio_system_) {
    audio_system_->StopWorker();
  }

#if XE_PLATFORM_xendroid
  // Mirror ResetTitle (emulator.cc:1529): stop the cooperative dispatch threads
  // before tearing down guest threads, whose fibers run on them. No-op if the
  // scheduler never started. Absent here = latent UAF once the guest_scheduler
  // cvar is enabled.
  kernel_state_->guest_scheduler()->Shutdown();
#endif

  // Force-terminate remaining threads.
  {
    auto threads =
        kernel_state()->object_table()->GetObjectsByType<kernel::XThread>(
            kernel::XObject::Type::Thread);
    XELOGI("RelaunchTitle: terminating {} threads", threads.size());
    for (auto thread : threads) {
      // Their owners stop host threads. Killing one could leave a lock it
      // holds taken for good.
      if (thread->is_host_thread()) {
        continue;
      }
      thread->Terminate(0);
    }
  }

  // Terminate only marks fiber-backed threads. Stop the scheduler so no fiber
  // is still executing guest code when the kernel is torn down.
  kernel_state_->guest_scheduler()->Shutdown();

#if XE_PLATFORM_xendroid
  {
    auto live =
        kernel_state()->object_table()->GetObjectsByType<kernel::XThread>(
            kernel::XObject::Type::Thread);
    XELOGI("RelaunchTitle: post-terminate live XThread count={}", live.size());

    // Bounded join barrier: Terminate() above does not block until the OS thread
    // has actually exited, so Shutdown()/Setup() can race the still-live
    // threads (the intermittent C0000001 early-Setup failure). Bounded-wait on
    // each guest thread's wait handle, excluding the parked caller (it sleeps
    // forever and would burn the whole timeout). Best-effort: log + proceed on
    // timeout — the relaunching_ exception guard parks any faulting guest
    // thread in the meantime.
    std::vector<xe::threading::WaitHandle*> handles;
    for (auto& thread : live) {
      if (caller_thread_id && thread->thread_id() == caller_thread_id) {
        continue;  // the parked XamLoaderLaunchTitle caller never signals
      }
      auto* handle = thread->wait_handle();
      if (handle) {
        handles.push_back(handle);
      }
    }
    if (!handles.empty()) {
      XELOGI("RelaunchTitle: joining {} guest threads (caller tid={:08X})",
             handles.size(), caller_thread_id);
      auto result = xe::threading::WaitAll(
          handles.data(), handles.size(), /*is_alertable=*/false,
          std::chrono::milliseconds(2000));
      if (result == xe::threading::WaitResult::kTimeout) {
        XELOGW(
            "RelaunchTitle: join barrier timed out after 2s; proceeding "
            "best-effort");
      } else {
        XELOGI("RelaunchTitle: join barrier complete (result={})",
               static_cast<int>(result));
      }
    }
  }
#endif

  Shutdown();
#if XE_PLATFORM_xendroid
  X_STATUS setup_status =
      Setup(nullptr, nullptr, require_cpu_backend_, nullptr, nullptr, nullptr);
  XELOGI("RelaunchTitle: Setup status={:08X}", setup_status);
  if (XFAILED(setup_status)) {
    XELOGE("RelaunchTitle: Setup failed ({:08X}); aborting relaunch to dashboard",
           setup_status);
    // Clear relaunching_ before the abort so a nested Shutdown can't re-fire
    // on_before_shutdown(). On Android no on_exit_to_dashboard_ handler is
    // registered, so ExitToDashboard() resolves to TerminateTitle() ->
    // quick_exit(): the early return is effectively a clean process kill,
    // which is the intended fail-safe rather than proceeding into LaunchPath()
    // on a half-initialized Memory. (Device-run item: if a dashboard handler is
    // ever wired on Android, revisit — Suspend() on this non-guest thread would
    // assert in GetCurrentThread().)
    relaunching_ = false;
    kernel_state_->ExitToDashboard();
    return;
  }
#else
  Setup(nullptr, nullptr, require_cpu_backend_, nullptr, nullptr, nullptr);
#endif
  MountStandardDrives();
#if XE_PLATFORM_xendroid
  // XenDroid: as Edge, a relaunch whose subsystems fail goes no further. On
  // Android a graphics setup that fails returns its status instead of aborting
  // (VulkanGraphicsSystem::Setup), and LaunchPath() on a graphics system with no
  // command processor would crash later with no reason given: the same
  // dashboard exit as a failed Setup() above.
  if (const X_STATUS subsystems_status = SetupSubsystems();
      XFAILED(subsystems_status)) {
    XELOGE("RelaunchTitle: SetupSubsystems failed ({:08X}); aborting relaunch "
           "to dashboard",
           subsystems_status);
    relaunching_ = false;
    kernel_state_->ExitToDashboard();
    return;
  }
#else
  SetupSubsystems();
#endif
#if XE_PLATFORM_xendroid
  XELOGI("RelaunchTitle: post-subsystems graphics_system={} presenter={}",
         static_cast<void*>(graphics_system()),
         static_cast<void*>(graphics_system() ? graphics_system()->presenter()
                                              : nullptr));
#endif

  // Populate launch data on the fresh xam module.
  auto xam_new =
      kernel_state_->GetKernelModule<kernel::xam::XamModule>("xam.xex");
  if (xam_new) {
    auto& ld = xam_new->loader_data();
    ld.host_path =
        host_path.empty() ? xe::path_to_utf8(command_line_) : host_path;
    ld.launch_flags = launch_flags;
    ld.launch_data = std::move(launch_data);
    ld.launch_data_present = !ld.launch_data.empty();
  }

  // CompleteLaunch reads this cvar to determine the executable module.
  cvars::launch_module = launch_module;

#if XE_PLATFORM_xendroid
  // For the same-disc-new-module case (SCDA SC4_Offline.xex) the requested
  // module name is folded into host_path's filename and launch_module arrives
  // empty (xam_info.cc:322-326). Derive the basename so FindLaunchModule (run
  // by LaunchPath -> the disc Launch* overload) can resolve the sibling off the
  // re-mounted disc. Real-path mode re-opens the title from last_launch_path_
  // (stashed by LaunchPath at boot), so this matches the boot flow.
  if (cvars::launch_module.empty() && !host_path.empty()) {
    cvars::launch_module = xe::path_to_utf8(xe::to_path(host_path).filename());
    XELOGI("RelaunchTitle: derived launch_module='{}' from host_path basename",
           cvars::launch_module);
  }
#endif

  // Fall back to the initial launch path if host_path is empty (command-line
  // launch rather than loader_data-driven). last_launch_path_ is populated by
  // LaunchPath (emulator.cc:686) so the empty-host_path fallback is sound.
  auto launch_target =
      host_path.empty() ? last_launch_path_ : xe::to_path(host_path);
  XELOGI("RelaunchTitle: launching '{}'", xe::path_to_utf8(launch_target));
  LaunchPath(launch_target);

  relaunching_ = false;
  XELOGI("RelaunchTitle: relaunch complete");
}

void Emulator::ResetTitle() {
  XELOGI("ResetTitle: stopping title and resetting kernel");

  relaunching_ = true;

  kernel_state_->ShutdownDispatchThread();

  // Stop the GPU command processor before terminating guest threads so its
  // worker can cleanly run ShutdownContext and free its Vulkan resources.
  if (graphics_system_ && graphics_system_->command_processor()) {
    graphics_system_->command_processor()->Shutdown();
  }
  // The other host workers too, as they're not terminated below.
  if (graphics_system_) {
    graphics_system_->StopFrameLimiter();
  }
  if (audio_system_) {
    audio_system_->StopWorker();
  }

  // Stop the dispatch thread before tearing down guest threads. Their fibers
  // run on it, so terminating one from this host thread while the dispatcher is
  // executing it would free the fiber out from under it. No-op if the scheduler
  // never started.
  kernel_state_->guest_scheduler()->Shutdown();

  {
    auto threads =
        kernel_state()->object_table()->GetObjectsByType<kernel::XThread>(
            kernel::XObject::Type::Thread);
    XELOGI("ResetTitle: terminating {} threads", threads.size());
    for (auto thread : threads) {
      // Their owners stop host threads. Killing one could leave a lock it
      // holds taken for good.
      if (thread->is_host_thread()) {
        continue;
      }
      thread->Terminate(0);
    }
  }

  Shutdown();
  Setup(nullptr, nullptr, require_cpu_backend_, nullptr, nullptr, nullptr);
  MountStandardDrives();

  relaunching_ = false;
  XELOGI("ResetTitle: complete");
}

void Emulator::MountStandardDrives() {
  auto fs = file_system_.get();

  if (cvars::mount_scratch) {
    auto scratch_device = std::make_unique<xe::vfs::HostPathDevice>(
        "\\SCRATCH", storage_root_ / "scratch", false);
    if (!scratch_device->Initialize()) {
      XELOGE("Unable to scan scratch path");
    } else {
      if (!fs->RegisterDevice(std::move(scratch_device))) {
        XELOGE("Unable to register scratch path");
      } else {
        fs->RegisterSymbolicLink("scratch:", "\\SCRATCH");
      }
    }
  }

  if (cvars::mount_cache) {
    auto cache0_device = std::make_unique<xe::vfs::HostPathDevice>(
        "\\CACHE0", storage_root_ / "cache0", false);
    if (!cache0_device->Initialize()) {
      XELOGE("Unable to scan cache0 path");
    } else {
      if (!fs->RegisterDevice(std::move(cache0_device))) {
        XELOGE("Unable to register cache0 path");
      } else {
        fs->RegisterSymbolicLink("cache0:", "\\CACHE0");
      }
    }

    auto cache1_device = std::make_unique<xe::vfs::HostPathDevice>(
        "\\CACHE1", storage_root_ / "cache1", false);
    if (!cache1_device->Initialize()) {
      XELOGE("Unable to scan cache1 path");
    } else {
      if (!fs->RegisterDevice(std::move(cache1_device))) {
        XELOGE("Unable to register cache1 path");
      } else {
        fs->RegisterSymbolicLink("cache1:", "\\CACHE1");
      }
    }
  }

  if (cvars::mount_memory_unit) {
    auto mu_device = std::make_unique<xe::vfs::HostPathDevice>(
        "\\MU", storage_root_ / "mu", false);
    if (!mu_device->Initialize()) {
      XELOGE("Unable to scan MU path");
    } else {
      if (!fs->RegisterDevice(std::move(mu_device))) {
        XELOGE("Unable to register MU path");
      } else {
        fs->RegisterSymbolicLink("MU:", "\\MU");
      }
    }
  }

  if (cvars::force_mount_devkit) {
    auto devkit_device =
        std::make_unique<xe::vfs::HostPathDevice>("\\DEVKIT", "devkit", false);

    if (!devkit_device->Initialize()) {
      XELOGE("Unable to scan devkit path");
    }

    if (!fs->RegisterDevice(std::move(devkit_device))) {
      XELOGE("Unable to register devkit path");
    }

    fs->RegisterSymbolicLink("DEVKIT:", "\\DEVKIT");
    fs->RegisterSymbolicLink("e:", "\\DEVKIT");
  }
}

void Emulator::EmptyTitleCache() {
  auto global_lock = global_critical_region::AcquireDirect();
  vfs::Entry* root = file_system_->ResolvePath("\\CACHE");
  if (!root) {
    return;
  }
  std::vector<vfs::Entry*> children;
  for (const auto& child : root->children()) {
    children.push_back(child.get());
  }
  // Entries the title still has open stay.
  for (vfs::Entry* child : children) {
    if (!root->Delete(child)) {
      XELOGW("Unable to delete cache:\\{} on format", child->name());
    }
  }
}

std::filesystem::path Emulator::NextSiblingDiscCandidate(
    const std::string& window_message) {
  // XamSwapDisc validates the title and disc number of what's returned and
  // asks again with an "ERROR:" message if it's not the requested disc.
  if (window_message.find("ERROR:") == std::string::npos) {
    auto_disc_candidates_.clear();
    auto_disc_candidate_index_ = 0;
    std::filesystem::path current;
    if (kernel_state_) {
      auto xam =
          kernel_state_->GetKernelModule<kernel::xam::XamModule>("xam.xex");
      if (xam) {
        current = xe::to_path(xam->loader_data().host_path);
      }
    }
    std::error_code error;
    std::filesystem::path folder = current.parent_path();
    if (!current.empty() && !folder.empty() &&
        std::filesystem::is_directory(folder, error) && !error) {
      std::vector<std::filesystem::path> dir_entries;
      for (const auto& entry :
           std::filesystem::directory_iterator(folder, error)) {
        if (error) {
          break;
        }
        std::error_code entry_ec;
        if (entry.is_regular_file(entry_ec) && !entry_ec) {
          dir_entries.push_back(entry.path());
        }
      }
      auto_disc_candidates_ =
          CollectSiblingDiscCandidates(current, dir_entries);
    }
    XELOGI("Auto disc swap: {} sibling candidate image(s) in the game's folder",
           auto_disc_candidates_.size());
  }
  if (auto_disc_candidate_index_ >= auto_disc_candidates_.size()) {
    auto_disc_candidates_.clear();
    auto_disc_candidate_index_ = 0;
    return {};
  }
  std::filesystem::path candidate =
      auto_disc_candidates_[auto_disc_candidate_index_++];
  XELOGI("Auto disc swap: trying {}", xe::path_to_utf8(candidate));
  return candidate;
}

const std::filesystem::path Emulator::GetNewDiscPath(
    std::string window_message, uint32_t requested_disc_number) {
  if (cvars::auto_disc_swap) {
    std::filesystem::path candidate = NextSiblingDiscCandidate(window_message);
    if (!candidate.empty()) {
      return candidate;
    }
  }
  std::filesystem::path path = "";

  uint32_t current_title_id = !title_id_.has_value() ? 0 : title_id_.value();
  std::vector<TitleDisc> saved_discs;

  if (current_title_id != 0 && disc_provider_) {
    saved_discs = disc_provider_(current_title_id);
    // Sort discs alphanumerically by label.
    std::sort(saved_discs.begin(), saved_discs.end(),
              [](const TitleDisc& a, const TitleDisc& b) {
                return a.label < b.label;
              });
  }

  // Get the original game launch path from XAM loader data
  std::filesystem::path initial_dir;
  if (kernel_state_) {
    auto xam =
        kernel_state_->GetKernelModule<kernel::xam::XamModule>("xam.xex");
    if (xam) {
      const std::string& host_path = xam->loader_data().host_path;
      if (!host_path.empty()) {
        // Convert the stored host path to a filesystem path and get its parent
        // directory
        std::filesystem::path game_path = xe::to_path(host_path);
        if (std::filesystem::exists(game_path)) {
          initial_dir = game_path.parent_path();
          XELOGI("Setting file picker initial directory to game directory: {}",
                 initial_dir.string().c_str());
        }
      }
    }
  }

  // Check if we need to show the disc selection dialog
  bool show_error = window_message.find("ERROR:") != std::string::npos;
  bool use_file_picker = false;

  // Takes precedence: the ImGui dialog below cannot be dismissed on platforms
  // that never dispatch input into ui::Window.
  if (ui::HasHostDiscSwapProvider()) {
    ui::HostDiscSwapRequest request;
    // Hand the kernel's "ERROR:" retry marker over as a flag.
    request.is_error = show_error;
    request.message = show_error ? window_message.substr(
                                       window_message.find("ERROR:"))
                                 : window_message;
    request.disc_number = requested_disc_number;
    for (const auto& disc : saved_discs) {
      request.discs.push_back({disc.label, disc.path});
    }
    ui::HostDiscSwapResult result;
    if (ui::RequestHostDiscSwap(request, result) && result.accepted &&
        !result.path_utf8.empty()) {
      return xe::to_path(result.path_utf8);
    }
    return "";
  }

  if (display_window_ && imgui_drawer_ &&
      (saved_discs.size() > 1 || show_error)) {
    // Convert saved_discs to DiscSwapUI format
    std::vector<kernel::xam::ui::DiscSwapUI::DiscInfo> disc_infos;
    for (const auto& disc : saved_discs) {
      disc_infos.push_back({disc.label, disc.path});
    }

    // Variables to store dialog result (captured by close callback)
    kernel::xam::ui::DiscSwapResult result =
        kernel::xam::ui::DiscSwapResult::kCancelled;
    std::filesystem::path selected_path;

    // Create the dialog and set up the close callback to capture results
    xe::threading::Fence fence;
    display_window_->app_context().CallInUIThreadSynchronous([&, this]() {
      auto* dialog = new kernel::xam::ui::DiscSwapUI(
          imgui_drawer_, window_message, disc_infos, show_error);
      dialog->set_close_callback([&result, &selected_path, dialog]() {
        result = dialog->result();
        selected_path = dialog->selected_path();
      });
      dialog->Then(&fence);
    });

    // Wait for the dialog to close
    fence.Wait();

    // Process the result
    if (result == kernel::xam::ui::DiscSwapResult::kSelected) {
      path = selected_path;
      XELOGI("GetNewDiscPath: Selected disc from saved paths: {}",
             path.string());
      return path;
    } else if (result == kernel::xam::ui::DiscSwapResult::kBrowse) {
      use_file_picker = true;
    } else {
      // Cancelled - return empty path
      return path;
    }
  } else {
    // No saved discs or no display window - go straight to file picker
    use_file_picker = true;
  }

  // Show file picker if needed
  if (use_file_picker && display_window_) {
    display_window_->app_context().CallInUIThreadSynchronous([&]() {
      auto file_picker = xe::ui::FilePicker::Create();
      file_picker->set_mode(ui::FilePicker::Mode::kOpen);
      file_picker->set_type(ui::FilePicker::Type::kFile);
      file_picker->set_multi_selection(false);

      // Use the message without ERROR: prefix for the title
      std::string picker_title = window_message;
      if (show_error) {
        size_t error_pos = picker_title.find("ERROR:");
        if (error_pos != std::string::npos) {
          picker_title = picker_title.substr(0, error_pos);
        }
      }
      file_picker->set_title(!picker_title.empty() ? picker_title
                                                   : "Select Content Package");

      // Set the initial directory to the game's directory if available
      if (!initial_dir.empty() && std::filesystem::exists(initial_dir)) {
        file_picker->set_initial_directory(initial_dir);
      }

      file_picker->set_extensions({
          {"Supported Files", "*;*.iso;*.xex;*.xcp"},
          {"Disc Image (*.iso)", "*.iso"},
          {"Xbox Executable (*.xex)", "*.xex"},
          {"All Files", "*"},
      });

      if (file_picker->Show(display_window_)) {
        auto selected_files = file_picker->selected_files();
        if (!selected_files.empty()) {
          path = selected_files[0];
        }
      }
    });
  } else if (!display_window_) {
    XELOGE("Cannot show file picker: no display window available");
  }

  return path;
}

bool Emulator::ExceptionCallbackThunk(Exception* ex, void* data) {
  return reinterpret_cast<Emulator*>(data)->ExceptionCallback(ex);
}

// VEH-resume target for a crashed fiber. We can't yield from inside the
// vectored exception handler, so we tell the OS to resume here, then the fiber
// detaches from the scheduler and yields forever. Other fibers keep running,
// only the crashed one is parked.
[[noreturn]] static void HaltCrashedFiberThunk() {
  auto* self = kernel::XThread::GetCurrentFiberThread();
  if (self) {
    self->guest_object<kernel::X_KTHREAD>()->thread_state =
        kernel::KTHREAD_STATE_TERMINATED;
    // The crash may have landed inside a wait poll, which never unwinds, and a
    // dead entry gates every other cooperative waiter on that object.
    kernel::XObject::AbandonCooperativeWait(self);
    auto* scheduler = self->kernel_state()->guest_scheduler();
    scheduler->ForgetThread(self);
    while (true) {
      scheduler->YieldToScheduler();  // never returns
    }
  }
  // Defend against a missing TLS or scheduler, should never happen.
  while (true) {
    xe::threading::NanoSleep(int64_t(1'000'000'000));  // 1 second
  }
}

// Parks a guest thread that faults during an in-process relaunch off the freed
// code; teardown's pending cancel exits it at this NanoSleep.
[[noreturn]] static void HaltDuringRelaunchThunk() {
  while (true) {
    xe::threading::NanoSleep(int64_t(1'000'000'000));
  }
}

bool Emulator::ExceptionCallback(Exception* ex) {
  // In-process relaunch/reset frees state under still-running guest threads;
  // their faults are expected, so park them instead of crashing. The teardown
  // thread isn't a guest thread, so its own faults still surface.
  if (relaunching_ && kernel::XThread::IsInThread()) {
    ex->set_resume_pc(reinterpret_cast<uint64_t>(&HaltDuringRelaunchThunk));
    return true;
  }

  // Check to see if the exception occurred in guest code.
  auto code_cache = processor()->backend()->code_cache();
  auto code_base = code_cache->execute_base_address();
  auto code_end = code_base + code_cache->total_size();

  if (!processor()->is_debugger_attached() && debugging::IsDebuggerAttached()) {
    // If Xenia's debugger isn't attached but another one is, pass it to that
    // debugger.
    return false;
  } else if (processor()->is_debugger_attached()) {
    // Let the debugger handle this exception. It may decide to continue past
    // it (if it was a stepping breakpoint, etc).
    return processor()->OnUnhandledException(ex);
  }

  if (!(ex->pc() >= code_base && ex->pc() < code_end)) {
    // Not in JIT'd guest code. In host-thread mode let the OS default handler
    // deal with it. In fiber mode the faulting thread is the shared dispatch
    // loop, so if a fiber is current halt just that fiber to keep the
    // dispatcher and the other fibers alive.
    if (auto* fiber_self = kernel::XThread::GetCurrentFiberThread()) {
      // ASLR moves the absolute PC each run, so log a stable module offset that
      // resolves against the pdb with "ln xenia_edge+<offset>" (or llvm-symbolizer
      // / addr2line against the reported .so basename on Android/Linux).
      uint64_t module_base = 0;
      const char* module_path = nullptr;
      uint64_t symbol_addr = 0;
      const char* symbol_name = nullptr;
#if XE_PLATFORM_WIN32 == 1
      module_base = reinterpret_cast<uint64_t>(GetModuleHandleW(nullptr));
#elif XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID
      Dl_info info = {};
      if (dladdr(reinterpret_cast<const void*>(ex->pc()), &info) != 0) {
        module_base =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info.dli_fbase));
        module_path = info.dli_fname;
        symbol_addr =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info.dli_saddr));
        symbol_name = info.dli_sname;
      }
#endif
      const FiberCrashSymbolInfo crash_sym = ResolveFiberCrashSymbolInfo(
          ex->pc(), module_base, module_path, symbol_addr, symbol_name);
      const std::string crash_sym_details =
          FormatFiberCrashSymbolDetails(crash_sym);
      // lr names the guest caller that entered the shim.
      uint32_t guest_lr =
          fiber_self->thread_state()
              ? uint32_t(fiber_self->thread_state()->context()->lr)
              : 0;
      XELOGE(
          "Host-side crash on fiber thread (handle 0x{:08X}, guest tid "
          "0x{:08X}) at host PC 0x{:016X} (module+0x{:X}, guest lr 0x{:08X}{}). "
          "Halting fiber to keep the dispatcher alive.",
          fiber_self->handle(), fiber_self->thread_id(), ex->pc(),
          crash_sym.module_offset, guest_lr, crash_sym_details);
      ex->set_resume_pc(reinterpret_cast<uint64_t>(&HaltCrashedFiberThunk));
      return true;
    }
    return false;
  }

  // Within range. Log the crash and suspend the faulting thread.
  // Only pause the entire emulator if debugging is enabled. Pause() can block
  // on subsystem fences (it waits for the audio/XMA workers to ack), so in
  // normal runs we skip it and let the dump/suspend below handle the crash
  // without risking a hang that would swallow the crash dump.
  if (cvars::debug) {
    Pause();
  }

  // Dump information into the log.
  auto current_thread = kernel::XThread::GetCurrentThread();
  assert_not_null(current_thread);

  auto guest_function = code_cache->LookupFunction(ex->pc());

  auto context = current_thread->thread_state()->context();

  // A fault in a JIT thunk has no guest function (release builds drop the
  // assert), so there is no guest PC to map it to.
  const uint32_t guest_pc =
      guest_function ? guest_function->MapMachineCodeToGuestAddress(ex->pc())
                     : 0;
  const uint32_t guest_lr = uint32_t(context->lr);
  const uint32_t guest_ctr = uint32_t(context->ctr);
  const uint32_t guest_sp = uint32_t(context->r[1]);

  // GetExecutableModule() returns a cached ref (no lock), safe from here.
  uint32_t module_base = 0, module_size = 0, title_id = 0;
  std::string module_name = "?";
  if (auto exec_module = kernel_state()->GetExecutableModule()) {
    module_name = exec_module->name();
    title_id = exec_module->title_id();
    if (auto* xex = exec_module->xex_module()) {
      module_base = xex->base_address();
      module_size = xex->image_size();
    }
  }
  auto mod_off = [&](uint32_t addr) -> std::string {
    if (module_base && addr >= module_base &&
        addr < module_base + module_size) {
      return fmt::format("{}+0x{:X}", module_name, addr - module_base);
    }
    return "?";
  };
  // Guarded read so the handler can't fault re-entrantly.
  auto guest_read32 = [&](uint32_t addr, uint32_t* out) -> bool {
    auto* heap = memory()->LookupHeap(addr);
    uint32_t protect = 0;
    if (!heap || !heap->QueryProtect(addr, &protect) ||
        !(protect & kMemoryProtectRead)) {
      return false;
    }
    *out = xe::load_and_swap<uint32_t>(memory()->TranslateVirtual(addr));
    return true;
  };

  std::string crash_msg;
  crash_msg.append("==== CRASH DUMP ====\n");
  crash_msg.append(
      fmt::format("Title: {} ({:08X})\n", module_name, title_id));
  // Fiber-backed guest threads have no host thread, so report 0 for the host id
  // and avoid null-dereferencing thread() inside the crash handler.
  crash_msg.append(fmt::format(
      "Thread: '{}' (Host: 0x{:08X} / Guest: 0x{:08X}, Handle: 0x{:08X})\n",
      current_thread->name(),
      current_thread->thread() ? current_thread->thread()->system_id() : 0,
      current_thread->thread_id(), current_thread->handle()));
  if (guest_function) {
    crash_msg.append(fmt::format("PC:  0x{:08X}  {}\n", guest_pc,
                                 mod_off(guest_pc)));
  } else {
    crash_msg.append(fmt::format(
        "PC:  unavailable (unmapped host JIT address 0x{:016X})\n", ex->pc()));
  }
  // The start of the guest function the PC is in, for dump_functions_at.
  crash_msg.append(
      guest_function
          ? fmt::format("Function: 0x{:08X}\n", guest_function->address())
          : std::string("Function: none (host JIT code outside any guest "
                        "function)\n"));
  crash_msg.append(fmt::format("LR:  0x{:08X}  {}\n", guest_lr,
                               mod_off(guest_lr)));
  crash_msg.append(
      fmt::format("CTR: 0x{:08X}  SP: 0x{:08X}\n", guest_ctr, guest_sp));
  if (ex->code() == Exception::Code::kAccessViolation) {
    const char* op_str = "unknown";
    if (ex->access_violation_operation() ==
        Exception::AccessViolationOperation::kRead) {
      op_str = "read";
    } else if (ex->access_violation_operation() ==
               Exception::AccessViolationOperation::kWrite) {
      op_str = "write";
    }
    crash_msg.append(fmt::format("Access Violation: {} at 0x{:016X}\n", op_str,
                                 ex->fault_address()));
  } else if (ex->code() == Exception::Code::kIllegalInstruction) {
    crash_msg.append("Illegal Instruction\n");
  }
  uint32_t instr_word = 0;
  if (guest_read32(guest_pc, &instr_word)) {
    crash_msg.append(
        fmt::format("Faulting instruction: 0x{:08X}\n", instr_word));
  }

  // Varied guest prologues make a fixed back-chain walk unreliable; scan the
  // stack for words pointing just past a `bl` in the module's code range.
  crash_msg.append("Guest backtrace:\n");
  crash_msg.append(
      fmt::format("  #0  0x{:08X}  {}\n", guest_pc, mod_off(guest_pc)));
  int frame = 1;
  const uint32_t code_lo = module_base ? module_base : 0x82000000u;
  const uint32_t code_hi =
      module_base ? module_base + module_size : 0x90000000u;
  if (guest_lr >= code_lo && guest_lr < code_hi) {
    crash_msg.append(
        fmt::format("  #{}  0x{:08X}  {}  (LR)\n", frame++, guest_lr,
                    mod_off(guest_lr)));
  }
  for (uint32_t off = 0; off <= 0x800 && frame < 40; off += 4) {
    uint32_t w = 0;
    if (!guest_read32(guest_sp + off, &w)) {
      break;  // ran off the mapped stack
    }
    if (w < code_lo || w >= code_hi || w == guest_lr) {
      continue;
    }
    uint32_t prev = 0;
    if (guest_read32(w - 4, &prev) && (prev >> 26) == 18 && (prev & 1)) {
      crash_msg.append(fmt::format("  #{}  0x{:08X}  {}\n", frame++, w,
                                   mod_off(w)));
    }
  }

  crash_msg.append("Registers:\n");
  for (int i = 0; i < 32; i++) {
    crash_msg.append(fmt::format(" r{:<3} = {:016X}\n", i, context->r[i]));
  }
  for (int i = 0; i < 32; i++) {
    crash_msg.append(fmt::format(" f{:<3} = {:016X} = (double){} = (float){}\n",
                                 i,
                                 *reinterpret_cast<uint64_t*>(&context->f[i]),
                                 context->f[i], *(float*)&context->f[i]));
  }
  for (int i = 0; i < 128; i++) {
    crash_msg.append(
        fmt::format(" v{:<3} = [0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}]\n", i,
                    context->v[i].u32[0], context->v[i].u32[1],
                    context->v[i].u32[2], context->v[i].u32[3]));
  }
  XELOGE("{}", crash_msg);
#if XE_ARCH_ARM64
  // The calls leading up to the crash, kept by log_guest_calls_ring.
  xe::cpu::backend::a64::LogGuestCallRing();
#endif  // XE_ARCH_ARM64

  std::string crash_dlg = fmt::format(
      "The guest has crashed.\n\n"
      "Xenia has now paused itself.\n\n"
      "{}",
      crash_msg);
  // Display a dialog telling the user the guest has crashed.
  if (display_window_ && imgui_drawer_) {
    display_window_->app_context().CallInUIThreadSynchronous([this,
                                                              &crash_dlg]() {
      xe::ui::ImGuiDialog::ShowMessageBox(imgui_drawer_, "Uh-oh!", crash_dlg);
    });
  }

  // Parking only the faulted thread starves its dependents and reads as a
  // hang. Terminate instead (FatalError aborts on Android); parking is kept
  // for debugging, where the thread is inspectable.
  if (cvars::guest_crash_is_fatal && !cvars::debug) {
    xe::FatalError(fmt::format(
        "Guest crashed at PC 0x{:08X} ({}). See the log for the full crash "
        "report.",
        guest_pc, mod_off(guest_pc)));
  }

  // Halt the crashed thread without unwinding the rest of the emulator. Host
  // mode suspends self. Fiber mode diverts the resume PC to a halt thunk, since
  // calling Suspend here would yield from inside the exception handler.
  if (current_thread->fiber()) {
    ex->set_resume_pc(reinterpret_cast<uint64_t>(&HaltCrashedFiberThunk));
    return true;
  }
  current_thread->Suspend(nullptr);

  // We should not arrive here!
  assert_always();
  return false;
}

void Emulator::WaitUntilExit() {
  while (true) {
    kernel::object_ref<kernel::XThread> waited_thread;
    uint64_t wait_epoch = 0;
    {
      std::lock_guard<std::mutex> lock(exit_wait_mutex_);
      waited_thread = main_thread_;
      wait_epoch = restore_epoch_;
      if (waited_thread) {
        in_main_wait_ = true;
      }
    }
    if (waited_thread) {
      xe::threading::WaitHandle* handles[2] = {waited_thread->wait_handle(),
                                               restore_wake_event_.get()};
      const size_t count = handles[1] ? 2 : 1;
      xe::threading::WaitAny(handles, count, false);
      waited_thread.reset();
      {
        std::lock_guard<std::mutex> lock(exit_wait_mutex_);
        in_main_wait_ = false;
      }
      exit_wait_cv_.notify_all();
    }

    bool should_continue_after_restore = false;
    {
      std::unique_lock<std::mutex> lock(exit_wait_mutex_);
      if (restoring_.load(std::memory_order_acquire) ||
          restore_epoch_ != wait_epoch) {
        exit_wait_cv_.wait(lock, [this]() {
          return !restoring_.load(std::memory_order_acquire);
        });
        should_continue_after_restore = (main_thread_ != nullptr);
      }
    }
    if (should_continue_after_restore) {
      continue;
    }

    if (relaunching_) {
      // RelaunchTitle is running on another thread - wait for it to finish
      // and set the new main_thread_, then loop back to wait on it.
      while (relaunching_) {
        xe::threading::Sleep(std::chrono::milliseconds(10));
      }
    } else {
      // Not restoring/relaunching and the thread exited. We're finished.
      break;
    }
  }

  on_exit();
}

std::string Emulator::RemountAndResolveLaunchPath(
    const std::string& launch_path) {
  // Normalize path separators for the platform
  std::string normalized_path = launch_path;
#if XE_PLATFORM_LINUX
  // Convert backslashes to forward slashes for consistent paths on Linux
  std::replace(normalized_path.begin(), normalized_path.end(), '\\', '/');
#endif

  if (kernel_state_->title_mount_path_.empty()) {
    return "";
  }

  std::filesystem::path file_path = kernel_state_->title_mount_path_;

  // Remove previous symbolic links.
  // Some titles can provide root within specific directory.
  kernel_state_->file_system()->UnregisterSymbolicLink(
      kDefaultPartitionSymbolicLink);
  kernel_state_->file_system()->UnregisterSymbolicLink(
      kDefaultGameSymbolicLink);

  file_path /= std::filesystem::path(normalized_path);

  // Re-register symbolic links to point to the parent directory of the module
  kernel_state_->file_system()->RegisterSymbolicLink(
      kDefaultPartitionSymbolicLink, xe::path_to_utf8(file_path.parent_path()));
  kernel_state_->file_system()->RegisterSymbolicLink(
      kDefaultGameSymbolicLink, xe::path_to_utf8(file_path.parent_path()));
  kernel_state_->title_mount_path_ = xe::utf8::canonicalize_guest_path(
      xe::path_to_utf8(file_path.parent_path()));

  return xe::path_to_utf8(file_path);
}

std::string Emulator::FindLaunchModule() {
  std::string path(fmt::format("{}\\", kDefaultGameSymbolicLink));

  auto xam = kernel_state()->GetKernelModule<kernel::xam::XamModule>("xam.xex");

  if (!xam->loader_data().launch_path.empty()) {
    std::string result =
        RemountAndResolveLaunchPath(xam->loader_data().launch_path);
    if (!result.empty()) {
      return result;
    }
  }

  if (!cvars::launch_module.empty()) {
    std::string launch_module = cvars::launch_module;
#if XE_PLATFORM_LINUX
    // Convert backslashes to forward slashes for consistent paths on Linux
    std::replace(launch_module.begin(), launch_module.end(), '\\', '/');
#endif

    // If the module is in a subdirectory, remount game:\ to that subdirectory
    std::filesystem::path module_path(launch_module);
    if (module_path.has_parent_path() && module_path.parent_path() != ".") {
      std::string result = RemountAndResolveLaunchPath(launch_module);
      if (!result.empty()) {
        return result;
      }
    }

    // No subdirectory, just return as guest path
    return path + launch_module;
  }

  return path + "default.xex";
}

static std::string format_version(xex2_version version) {
  // fmt::format doesn't like bit fields we use + to bypass it
  return fmt::format("{}.{}.{}.{}", +version.major, +version.minor,
                     +version.build, +version.qfe);
}

X_STATUS Emulator::CompleteLaunch(const std::filesystem::path& path,
                                  const std::string_view module_path) {
  // Making changes to the UI (setting the icon) and executing game config
  // load callbacks which expect to be called from the UI thread.
  // If not on UI thread, dispatch to it synchronously.
  if (!display_window_->app_context().IsInUIThread()) {
    X_STATUS result = X_STATUS_UNSUCCESSFUL;
    display_window_->app_context().CallInUIThreadSynchronous(
        [this, &path, &module_path, &result]() {
          result = CompleteLaunch(path, module_path);
        });
    return result;
  }

  // Expose the HDD content partition. Games that resolve saves/DLC to a raw
  // \Device\Harddisk0\Partition1\Content path via XamContentResolve open it
  // directly, not through the save:/dlc: symlinks. Without this the open lands
  // on the NullDevice below and fails, so a title can never see its own
  // existing content and keeps recreating it.
  auto content_device = std::make_unique<vfs::HostPathDevice>(
      "\\Device\\Harddisk0\\Partition1\\Content", content_root_, false, true);
  if (content_device->Initialize()) {
    file_system_->RegisterDevice(std::move(content_device));
  }

  // Setup NullDevices for raw HDD partition accesses
  // Cache/STFC code baked into games tries reading/writing to these
  // By using a NullDevice that just returns success to all IO requests it
  // should allow games to believe cache/raw disk was accessed successfully

  // NOTE: this should probably be moved to xenia_main.cc, but right now we
  // need to register the \Device\Harddisk0\ NullDevice _after_ the
  // \Device\Harddisk0\Partition1 HostPathDevice, otherwise requests to
  // Partition1 will go to this. Registering during CompleteLaunch allows us
  // to make sure any HostPathDevices are ready beforehand. (see comment above
  // cache:\ device registration for more info about why)
  auto null_paths = {std::string("\\Partition0"), std::string("\\Cache0"),
                     std::string("\\Cache1")};
  auto null_device =
      std::make_unique<vfs::NullDevice>("\\Device\\Harddisk0", null_paths);
  vfs::NullDevice* raw_partitions = nullptr;
  if (null_device->Initialize()) {
    raw_partitions = null_device.get();
    file_system_->RegisterDevice(std::move(null_device));
  }

  // Reset state.
  title_id_ = std::nullopt;
  title_name_ = "";
  title_version_ = "";
  display_window_->SetIcon(nullptr, 0);

  // Allow xam to request module loads.
  auto xam = kernel_state()->GetKernelModule<kernel::xam::XamModule>("xam.xex");

  XELOGI("Loading module {}", module_path);
  auto module = kernel_state_->LoadUserModule(module_path);
  if (!module) {
    XELOGE("Failed to load user module {}", path);
    return X_STATUS_NOT_FOUND;
  }

  if (!module->is_executable()) {
    kernel_state_->UnloadUserModule(module, false);
    XELOGE("Failed to load user module {}", path);
    return X_STATUS_NOT_SUPPORTED;
  }

  // Before the title update and the title's content are looked up.
  vfs::RenameUnusablePackages(content_root_, module->title_id());

  X_RESULT result = kernel_state_->ApplyTitleUpdate(module);
  if (XFAILED(result)) {
    XELOGE("Failed to apply title update! Cannot run module {}", path);
    return result;
  }

  result = kernel_state_->FinishLoadingUserModule(module);
  if (XFAILED(result)) {
    XELOGE("Failed to initialize user module {}", path);
    return result;
  }
  // Grab the current title ID.
  xex2_opt_execution_info* info = nullptr;
  uint32_t workspace_address = 0;
  module->GetOptHeader(XEX_HEADER_EXECUTION_INFO, &info);

  kernel_state_->memory()
      ->LookupHeapByType(false, 0x1000)
      ->Alloc(module->workspace_size(), 0x1000,
              kMemoryAllocationReserve | kMemoryAllocationCommit,
              kMemoryProtectRead | kMemoryProtectWrite, false,
              &workspace_address);

  if (!info) {
    title_id_ = 0;
  } else {
    title_id_ = info->title_id;
    auto title_version = info->version();
    if (title_version.value != 0) {
      title_version_ = format_version(title_version);
    }
  }
  internal::active_title_id_atomic().store(title_id_.value_or(0),
                                           std::memory_order_relaxed);

  // XMountUtilityDrive creates \Device\cacheN on Harddisk0\CacheN and links
  // cache: to it.
  const auto cache_name = fmt::format("{:08X}", title_id_.value_or(0));
  const auto cache_root = storage_root_ / "cache";
  auto cache_device = std::make_unique<vfs::HostPathDevice>(
      "\\CACHE", cache_root / cache_name, false);
  if (cache_device->Initialize()) {
    file_system_->RegisterDevice(std::move(cache_device));
    file_system_->RegisterSymbolicLink("\\Device\\cache0", "\\CACHE");
    file_system_->RegisterSymbolicLink("\\Device\\cache1", "\\CACHE");
  } else {
    XELOGE("Unable to scan the title's cache path");
  }
  // The cache table and cluster sizes sit beside the folder, as content
  // package headers do.
  if (raw_partitions) {
    raw_partitions->LoadCacheHeader(cache_root / "Headers" /
                                    (cache_name + ".header"));
    raw_partitions->set_cache_format_handler([this]() { EmptyTitleCache(); });
  }

  // Before guest threads exist; quirks + per-game config already applied.
  xe::threading::SetAutoResetEventHandoff(cvars::auto_reset_event_handoff);
  if (cvars::auto_reset_event_handoff) {
    XELOGI("Auto-reset event hand-off enabled for title {:08X}",
           title_id_.value_or(0));
  }

  // Try and load the resource database (xex only).
  if (module->title_id()) {
    auto title_id = fmt::format("{:08X}", module->title_id());

    const auto db = kernel_state_->module_xdbf(module);

    game_info_database_ =
        std::make_unique<kernel::util::GameInfoDatabase>(db.get());
    kernel_state_->xam_state()->LoadSpaInfo(db.get());

    if (game_info_database_->IsValid()) {
      title_name_ = game_info_database_->GetTitleName(static_cast<XLanguage>(
          kernel_state_->xconfig()->ReadSetting<uint32_t>(
              kernel::XCONFIG_USER_CATEGORY, kernel::XCONFIG_USER_LANGUAGE)));
      XELOGI("Title name: {}", title_name_);

      // Show achievments data
      const std::vector<kernel::util::GameInfoDatabase::Achievement>
          achievement_list = game_info_database_->GetAchievements();
      {
        std::string body;
        for (const kernel::util::GameInfoDatabase::Achievement& entry :
             achievement_list) {
          body += fmt::format("  [{}] {} ({}g) — {}: {}\n", entry.id,
                              entry.label, entry.gamerscore,
                              GetAchievementTypeName(
                                  kernel::xam::GetAchievementType(entry.flags)),
                              entry.description);
        }
        XELOGI("-- ACHIEVEMENTS ({}) --\n{}", achievement_list.size(), body);
      }

      const std::vector<kernel::util::GameInfoDatabase::Property>
          properties_list = game_info_database_->GetProperties();
      {
        // 4D5307DC SPA contains a lot of properties, limit to log.
        const auto properties_list_limit =
            properties_list | std::views::take(150);
        std::string body;
        for (const kernel::util::GameInfoDatabase::Property& entry :
             properties_list_limit) {
          body += fmt::format(
              "  {:08X} [{} bytes{}] {}\n", entry.id, entry.data_size,
              entry.is_matchmaking ? ", matchmaking" : "",
              string_util::remove_eol(string_util::trim(entry.description)));
        }
        XELOGI("-- PROPERTIES ({}{}) --\n{}", properties_list_limit.size(),
               properties_list.size() > properties_list_limit.size()
                   ? fmt::format(" of {}", properties_list.size())
                   : "",
               body);
      }

      const std::vector<kernel::util::GameInfoDatabase::Context> contexts_list =
          game_info_database_->GetContexts();
      {
        std::string body;
        for (const kernel::util::GameInfoDatabase::Context& entry :
             contexts_list) {
          body += fmt::format(
              "  {:08X} [default={}, max={}{}] {}\n", entry.id,
              entry.default_value, entry.max_value,
              entry.is_matchmaking ? ", matchmaking" : "",
              string_util::remove_eol(string_util::trim(entry.description)));
        }
        XELOGI("-- CONTEXTS ({}) --\n{}", contexts_list.size(), body);
      }

      const std::vector<kernel::util::GameInfoDatabase::StatsView> stats_views =
          game_info_database_->GetStatsViews();
      {
        // 4D5307EA SPA contains a lot of stats, limit to log.
        const auto stats_views_limit = stats_views | std::views::take(100);
        std::string body;
        for (const kernel::util::GameInfoDatabase::StatsView& entry :
             stats_views_limit) {
          std::string flags;
          auto add = [&](bool b, const char* tag) {
            if (b) {
              if (!flags.empty()) {
                flags += ",";
              }
              flags += tag;
            }
          };
          add(entry.view.skilled, "skilled");
          add(entry.view.arbitrated, "arbitrated");
          add(entry.view.hidden, "hidden");
          add(entry.view.team_view, "team");
          add(entry.view.online_only, "online_only");
          body += fmt::format(
              "  {:08X} [{}{}{}] {}\n", entry.view.id,
              kernel::xam::GetViewTypeName(entry.view.view_type),
              flags.empty() ? "" : ", ", flags,
              string_util::remove_eol(string_util::trim(entry.view.name)));
        }
        XELOGI("-- STATS VIEWS ({}{}) --\n{}", stats_views_limit.size(),
               stats_views.size() > stats_views_limit.size()
                   ? fmt::format(" of {}", stats_views.size())
                   : "",
               body);
      }

      const std::vector<kernel::util::GameInfoDatabase::PresenceMode>
          presence_modes = game_info_database_->GetPresenceModes();
      {
        std::string body;
        for (const kernel::util::GameInfoDatabase::PresenceMode& entry :
             presence_modes) {
          body += fmt::format("  ctx={}: {} contexts, {} properties\n",
                              entry.context_value,
                              entry.property_bag.contexts.size(),
                              entry.property_bag.properties.size());
        }
        XELOGI("-- PRESENCE MODES ({}) --\n{}", presence_modes.size(), body);
      }

      auto icon_block = game_info_database_->GetIcon();
      if (!icon_block.empty()) {
        display_window_->SetIcon(icon_block.data(), icon_block.size());
      }
    }
  }

  // Asynchronous, completing while the guest boots. Not blocking: the launch
  // runs on the UI thread, which this call's blocking mode would park on the
  // command processor while the command processor still needs it serviced.
  if (graphics_system_) {
    on_shader_storage_initialization(true);
    graphics_system_->InitializeShaderStorage(
        cache_root_, title_id_.value(), false,
        [this]() { on_shader_storage_initialization(false); });
  }

  if (processor_) {
    processor_->BeginVscrSatCensus();
  }
  auto main_thread = kernel_state_->LaunchModule(module);
  if (!main_thread) {
    return X_STATUS_UNSUCCESSFUL;
  }
  main_thread_ = main_thread;
  on_launch(title_id_.value(), title_name_);

  // Plugins must be loaded after calling LaunchModule() and
  // FinishLoadingUserModule() which will apply TUs and patching to the main
  // xex.
  if (cvars::allow_plugins) {
    if (plugin_loader_->IsAnyPluginForTitleAvailable(title_id_.value(),
                                                     module->hash().value())) {
      plugin_loader_->LoadTitlePlugins(title_id_.value(),
                                       module->hash().value());
    }
  }

  // After patches and plugins, before precompilation and .jprof warmup.
  if (processor_) {
    processor_->FinishVscrSatCensus();
  }

  // After plugins, which patch code in place.
  if (module->xex_module()) {
    module->xex_module()->PrecompileStaticInitializers();
  }

  // Arm the .jprof JIT profile filter and warmup worker before resuming the
  // guest main thread so cold-boot resolutions are never missed.
  StartJitProfileSession(module.get());

  // Resume the main thread now.
  // If the debugger has requested a suspend this will just decrement the
  // suspend count without resuming it until the debugger wants.
  main_thread_->Resume();

  return X_STATUS_SUCCESS;
}

void Emulator::StartJitProfileSession(kernel::UserModule* module) {
  StopJitProfileSession(false);

  if (!cvars::jit_warmup_jprof || !processor_ || !module ||
      !module->xex_module() || !title_id_.has_value() || cache_root_.empty()) {
    return;
  }

  cpu::XexModule* xex = module->xex_module();
  const uint32_t low = xex->low_address();
  const uint32_t high = xex->high_address();
  if (low >= high) {
    return;
  }

  const uint32_t title_id = title_id_.value();
  const uint64_t module_hash = module->hash().value_or(0);
  const std::filesystem::path jprof_path =
      cache_root_ / "jit_profiles" / fmt::format("{:08X}.jprof", title_id);

  auto loaded = cpu::jit_profile_file::Load(jprof_path, title_id, module_hash);
  if (loaded.status != cpu::jit_profile_file::LoadStatus::kMissing &&
      loaded.status != cpu::jit_profile_file::LoadStatus::kLoaded) {
    XELOGW("JitProfile: discarding {} ({})", xe::path_to_utf8(jprof_path),
           cpu::jit_profile_file::LoadStatusName(loaded.status));
  }

  std::vector<uint32_t> seeded_known;
  std::vector<uint32_t> to_precompile;
  if (loaded.status == cpu::jit_profile_file::LoadStatus::kLoaded) {
    seeded_known.reserve(loaded.addresses.size());
    to_precompile.reserve(loaded.addresses.size());
    for (uint32_t addr : loaded.addresses) {
      if (!xex->IsCodeAddress(addr)) {
        continue;
      }
      seeded_known.push_back(addr);
      auto* sym = xex->LookupSymbol(addr, false);
      if (!sym || sym->status() != cpu::Symbol::Status::kDefined) {
        to_precompile.push_back(addr);
      }
    }
  }

  processor_->SetJitProfileFilter(xex, low, high);

  jprof_path_ = jprof_path;
  jprof_title_id_ = title_id;
  jprof_module_hash_ = module_hash;
  jprof_known_addresses_ = std::move(seeded_known);
  jprof_dirty_ = false;
  jprof_stop_requested_.store(false, std::memory_order_release);
  jprof_session_active_ = true;

  cpu::Processor* proc = processor_.get();
  jprof_thread_ = std::thread(
      [this, proc, to_precompile = std::move(to_precompile)]() mutable {
        xe::threading::set_name("JitProfileWarmup");
#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID
        (void)setpriority(PRIO_PROCESS, 0, 5);
#endif
        std::unordered_set<uint32_t> known_set(jprof_known_addresses_.begin(),
                                               jprof_known_addresses_.end());

        if (!to_precompile.empty() &&
            !jprof_stop_requested_.load(std::memory_order_acquire)) {
          const auto warmup_start = std::chrono::steady_clock::now();
          const uint32_t requested = cvars::jit_warmup_jprof_threads;
          const size_t worker_count = std::min<size_t>(
              to_precompile.size(),
              std::clamp<uint32_t>(requested == 0 ? 1u : requested, 1u, 4u));
          std::atomic<size_t> next_index{0};
          std::atomic<size_t> compiled_count{0};

          auto worker_fn = [&]() {
            xe::threading::set_name("JitProfileWorker");
#if XE_PLATFORM_LINUX || XE_PLATFORM_ANDROID
            (void)setpriority(PRIO_PROCESS, 0, 5);
#endif
            while (!jprof_stop_requested_.load(std::memory_order_acquire)) {
              const size_t idx =
                  next_index.fetch_add(1, std::memory_order_relaxed);
              if (idx >= to_precompile.size()) {
                break;
              }
              if (proc->ResolveFunction(to_precompile[idx])) {
                compiled_count.fetch_add(1, std::memory_order_relaxed);
              }
            }
          };

          std::vector<std::thread> workers;
          if (worker_count > 1) {
            workers.reserve(worker_count - 1);
            for (size_t w = 1; w < worker_count; ++w) {
              workers.emplace_back(worker_fn);
            }
          }
          worker_fn();
          for (auto& w : workers) {
            w.join();
          }

          const auto elapsed_ms =
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - warmup_start)
                  .count();
          XELOGI("JitProfile: pre-translated {}/{} functions in {} ms ({} "
                 "thread(s))",
                 compiled_count.load(std::memory_order_relaxed),
                 to_precompile.size(), elapsed_ms, worker_count);
        }

        size_t pending_new = 0;
        auto last_save = std::chrono::steady_clock::now();
        std::vector<uint32_t> drained;

        while (!jprof_stop_requested_.load(std::memory_order_acquire)) {
          const uint32_t interval_ms = std::clamp<uint32_t>(
              cvars::jit_warmup_jprof_save_interval_ms, 250u, 60000u);
          const uint32_t save_batch =
              std::max<uint32_t>(cvars::jit_warmup_jprof_save_batch, 1u);

          {
            std::unique_lock<std::mutex> lock(jprof_session_mutex_);
            jprof_session_cv_.wait_for(
                lock, std::chrono::milliseconds(interval_ms), [this]() {
                  return jprof_stop_requested_.load(std::memory_order_acquire);
                });
          }
          if (jprof_stop_requested_.load(std::memory_order_acquire)) {
            break;
          }

          drained.clear();
          proc->DrainJitProfileAddresses(drained);
          for (uint32_t addr : drained) {
            if (addr != 0u && (addr & 3u) == 0u &&
                known_set.insert(addr).second) {
              jprof_known_addresses_.push_back(addr);
              jprof_dirty_ = true;
              ++pending_new;
            }
          }

          const auto now = std::chrono::steady_clock::now();
          const bool interval_elapsed =
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  now - last_save)
                  .count() >= static_cast<int64_t>(interval_ms);
          if (jprof_dirty_ &&
              (pending_new >= save_batch || interval_elapsed)) {
            if (cpu::jit_profile_file::WriteAtomically(
                    jprof_path_, jprof_title_id_, jprof_module_hash_,
                    jprof_known_addresses_)) {
              jprof_dirty_ = false;
              pending_new = 0;
              last_save = now;
            }
          }
        }
      });
}

void Emulator::StopJitProfileSession(bool flush) {
  jprof_stop_requested_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(jprof_session_mutex_);
    jprof_session_cv_.notify_all();
  }
  if (jprof_thread_.joinable()) {
    jprof_thread_.join();
  }
  if (!jprof_session_active_) {
    if (processor_) {
      processor_->SetJitProfileFilter(nullptr, 0, 0);
    }
    return;
  }

  if (processor_) {
    std::vector<uint32_t> drained;
    processor_->DrainJitProfileAddresses(drained);
    if (!drained.empty()) {
      std::unordered_set<uint32_t> known_set(jprof_known_addresses_.begin(),
                                             jprof_known_addresses_.end());
      for (uint32_t addr : drained) {
        if (addr != 0u && (addr & 3u) == 0u &&
            known_set.insert(addr).second) {
          jprof_known_addresses_.push_back(addr);
          jprof_dirty_ = true;
        }
      }
    }
    processor_->SetJitProfileFilter(nullptr, 0, 0);
  }

  if (flush && jprof_dirty_ && !jprof_path_.empty() &&
      !jprof_known_addresses_.empty()) {
    if (cpu::jit_profile_file::WriteAtomically(
            jprof_path_, jprof_title_id_, jprof_module_hash_,
            jprof_known_addresses_)) {
      XELOGI("JitProfile: saved {} functions to {}",
             jprof_known_addresses_.size(), xe::path_to_utf8(jprof_path_));
    } else {
      XELOGW("JitProfile: failed to save {}", xe::path_to_utf8(jprof_path_));
    }
  }

  jprof_known_addresses_.clear();
  jprof_path_.clear();
  jprof_title_id_ = 0;
  jprof_module_hash_ = 0;
  jprof_dirty_ = false;
  jprof_session_active_ = false;
}

}  // namespace xe
