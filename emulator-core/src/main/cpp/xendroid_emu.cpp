/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <jni.h>

#include <android/asset_manager.h>
#include <android/configuration.h>
#include <android/looper.h>
#include <android/native_window_jni.h>
#include <android/log.h>
#include <jni.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <errno.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <system_error>
#include <sys/prctl.h>
#include <thread>

#include "xenia/apu/nop/nop_audio_system.h"
#include "xenia/base/cvar.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/profiling.h"
#include "xenia/config.h"
#include "xenia/emulator.h"
#include "third_party/xxhash/xxhash.h"
#include "xenia/patcher/patcher.h"
#include "xenia/gpu/command_processor.h"
#include "xenia/gpu/graphics_system.h"
#include "xenia/gpu/trace_bench_runner.h"
#include "xenia/gpu/trace_writer.h"
#include "xenia/gpu/null/null_graphics_system.h"
#include "xenia/gpu/vulkan/vulkan_graphics_system.h"
#include "xenia/hid/nop/nop_hid.h"
#include "xenia/kernel/xam/xam_module.h"
#include "xenia/vfs/devices/host_path_device.h"

#include "emulator.h"
#include "emulator_xendroid.h"

#include "xe_android_hid.h"
#include "xe_android_input_driver.h"
#include "xe_android_disc_swap.h"
#include "xe_android_message_box.h"
#include "xe_android_text_input.h"
#include "xe_opensles_audio_system.h"
#include "xe_aaudio_audio_system.h"

#include "xendroid_emu.h"
#include "xe_changed_settings_cvars.h"
#include "xe_pad_script.h"
#include "xe_xsav_jni_guard.h"
//#include "nlohmann/json.hpp"

#define LOG_TAG "xendroid_native"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG,__VA_ARGS__);

DEFINE_string(apu, "aaudio", "Audio system. Use: [any, nop, opensles, aaudio]", "APU");
DEFINE_string(gpu, "vulkan", "Graphics system. Use: [vulkan, null]",
              "GPU");
DEFINE_bool(android_soft_keyboard, true,
            "Show the Android keyboard when a game asks for text input, "
            "instead of answering the prompt with its default text.",
            "UI");
DEFINE_bool(android_disc_swap, true,
            "Ask which disc to insert when a multi-disc game requests one, "
            "instead of leaving the drive empty.",
            "UI");
DEFINE_bool(android_message_box, true,
            "Show a game's message boxes as an Android dialog, instead of "
            "answering them with the button the game pre-selected.",
            "UI");
DEFINE_string(hid, "android", "Input system. Use: [android, nop]",
              "HID");
DEFINE_bool(show_touch_overlay, true,
            "Draw the on-screen controller. Seeded on first launch from whether "
            "a physical controller was attached, and honoured as-is after that.",
            "HID");

DEFINE_path(
        storage_root, "",
        "Root path for persistent internal data storage (config, etc.), or empty "
        "to use the path preferred for the OS, such as the documents folder, or "
        "the emulator executable directory if portable.txt is present in it.",
        "Storage");
DEFINE_path(
        content_root, "",
        "Root path for guest content storage (saves, etc.), or empty to use the "
        "content folder under the storage root.",
        "Storage");
DEFINE_path(
        cache_root, "",
        "Root path for files used to speed up certain parts of the emulator or the "
        "game. These files may be persistent, but they can be deleted without "
        "major side effects such as progress loss. If empty, the cache folder "
        "under the storage root, or, if available, the cache directory preferred "
        "for the OS, will be used.",
        "Storage");

DEFINE_bool(mount_scratch, false, "Enable scratch mount", "Storage");
DEFINE_bool(mount_cache, false, "Enable cache mount", "Storage");
DEFINE_bool(mount_memory_unit, false, "Enable memory unit (MU) mount",
            "Storage");

DECLARE_bool(force_mount_devkit);
DEFINE_transient_path(target, "",
                      "Specifies the target .xex or .iso to execute.",
                      "General");
DEFINE_transient_bool(portable, false,
                      "Specifies if Xenia should run in portable mode.",
                      "General");

DECLARE_bool(debug);
// Defined in xenia/ui/presenter.cc. On Android this MUST be true: when false the
// Presenter routes to kUIThreadOnRequest (presenter.cc), whose fire-and-forget
// request_paint() never wakes the UI loop here, so guest frames never present
// (black screen with working CPU/audio). We force it true after config load so a
// stale/edited global config can't black-screen the app.
DECLARE_bool(host_present_from_non_ui_thread);
DECLARE_string(vulkan_lib_path);
DECLARE_bool(gpu_headless);

DEFINE_bool(discord, false, "Enable Discord rich presence", "General");

extern JavaVM* g_jvm;
namespace ae{
    extern std::unique_ptr<xe::ui::WindowedApp> g_windowed_app;

    // Why the core gave up before the title ran, for the app's failure
    // screen: empty while it hasn't.
    static std::mutex boot_failure_mutex;
    static std::string boot_failure_reason;
    // Set once the subsystems are up. Before that, and after a boot that failed, the audio
    // system has no worker to signal its pause fence, and the graphics system may have no
    // command processor: pause() and resume() wait for it.
    static std::atomic<bool> subsystems_ready{false};
    static std::atomic<bool> shutting_down{false};
    // Serializes lifecycle Pause/Resume, XSAV file/undo JNI ops, and ae::shutdown()
    // strictly before Emulator::state_transition_mutex_ to prevent P0-2 races.
    static std::mutex xsav_op_mutex;
    static std::mutex xsav_storage_root_mutex;
    static std::filesystem::path g_xsav_storage_root;

    static void set_xsav_storage_root(const std::filesystem::path& root) {
        std::lock_guard<std::mutex> lk(xsav_storage_root_mutex);
        g_xsav_storage_root = root;
    }

    static std::filesystem::path get_xsav_storage_root() {
        std::lock_guard<std::mutex> lk(xsav_storage_root_mutex);
        return g_xsav_storage_root;
    }
    static void set_boot_failure(std::string reason){
        std::lock_guard<std::mutex> lock(boot_failure_mutex);
        boot_failure_reason=std::move(reason);
    }
    std::string boot_failure(){
        std::lock_guard<std::mutex> lock(boot_failure_mutex);
        return boot_failure_reason;
    }

    // UI-thread ANR timeout budgets (well below Android's 5 s ANR window).
    constexpr int64_t kSurfaceDetachTimeoutMs = 2500;
    constexpr int64_t kLifecyclePauseTimeoutMs = 2000;

    static std::atomic<clockid_t> g_ui_cond_clock_id{CLOCK_REALTIME};

    thread_local int64_t g_ui_notify_timeout_ms = 0;
    thread_local bool g_ui_notify_timed_out = false;

    struct ScopedUiNotifyTimeout {
        int64_t prev_timeout_ms;
        bool prev_timed_out;
        explicit ScopedUiNotifyTimeout(int64_t timeout_ms)
            : prev_timeout_ms(g_ui_notify_timeout_ms),
              prev_timed_out(g_ui_notify_timed_out) {
            g_ui_notify_timeout_ms = timeout_ms;
            g_ui_notify_timed_out = false;
        }
        ~ScopedUiNotifyTimeout() {
            g_ui_notify_timeout_ms = prev_timeout_ms;
            g_ui_notify_timed_out = prev_timed_out;
        }
        bool timed_out() const { return g_ui_notify_timed_out; }
    };

    // Serializes Emulator::Pause()/Resume() off the Android UI thread so a
    // slow audio/GPU fence can never trigger a 5 s UI-thread ANR while
    // guaranteeing Pause and Resume execute strictly in FIFO order without racing.
    class LifecyclePauseController {
     public:
        static LifecyclePauseController& Instance() {
            // Immortal singleton matching single-session emulator lifetime.
            static LifecyclePauseController* instance = []() {
                auto* created = new LifecyclePauseController();
                instance_ptr_.store(created, std::memory_order_release);
                return created;
            }();
            return *instance;
        }

        static LifecyclePauseController* InstanceIfCreated() {
            return instance_ptr_.load(std::memory_order_acquire);
        }

        // Returns the latest queued paused target while any command is still
        // pending or executing on the serialized worker, preventing
        // ae::is_paused() from returning stale state after a UI-thread timeout.
        std::optional<bool> PendingDesiredPaused() {
            std::lock_guard<std::mutex> lk(mutex_);
            if (completed_seq_ < enqueued_seq_) {
                return last_enqueued_paused_;
            }
            return std::nullopt;
        }

        bool Request(xe::Emulator* emu, bool pause, int64_t timeout_ms) {
            if (!emu) return true;
            uint64_t ticket = 0;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                ticket = ++enqueued_seq_;
                last_enqueued_paused_ = pause;
                queue_.push_back(Command{emu, pause, ticket});
            }
            worker_cv_.notify_one();

            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(timeout_ms);
            std::unique_lock<std::mutex> lk(mutex_);
            const bool done = done_cv_.wait_until(
                lk, deadline, [&]() { return completed_seq_ >= ticket; });
            if (!done) {
                XELOGW(
                    "ae::{}: timed out after {} ms waiting for Emulator::{} "
                    "(ticket={}, completed={}); continuing asynchronously to "
                    "avoid Android UI-thread ANR",
                    pause ? "pause" : "resume", timeout_ms,
                    pause ? "Pause" : "Resume", ticket, completed_seq_);
                __android_log_print(
                    ANDROID_LOG_WARN, "XendroidLifecycle",
                    "ae::%s timed out after %lld ms (ticket=%llu completed=%llu)",
                    pause ? "pause" : "resume", static_cast<long long>(timeout_ms),
                    static_cast<unsigned long long>(ticket),
                    static_cast<unsigned long long>(completed_seq_));
            }
            return done;
        }

     private:
        struct Command {
            xe::Emulator* emu;
            bool pause;
            uint64_t seq;
        };

        LifecyclePauseController() {
            std::thread([this]() { WorkerLoop(); }).detach();
        }

        void WorkerLoop() {
            prctl(PR_SET_NAME, "xe_lifecycle", 0, 0, 0);
            for (;;) {
                Command cmd = {};
                {
                    std::unique_lock<std::mutex> lk(mutex_);
                    worker_cv_.wait(lk, [&]() { return !queue_.empty(); });
                    cmd = queue_.front();
                    queue_.pop_front();
                }
                {
                    std::lock_guard<std::mutex> op_lk(xsav_op_mutex);
                    if (!shutting_down.load(std::memory_order_acquire) &&
                        subsystems_ready.load(std::memory_order_acquire)) {
                        if (cmd.pause) {
                            cmd.emu->Pause();
                        } else {
                            cmd.emu->Resume();
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    completed_seq_ = cmd.seq;
                }
                done_cv_.notify_all();
            }
        }

        static inline std::atomic<LifecyclePauseController*> instance_ptr_{nullptr};
        std::mutex mutex_;
        std::condition_variable worker_cv_;
        std::condition_variable done_cv_;
        std::deque<Command> queue_;
        uint64_t enqueued_seq_ = 0;
        uint64_t completed_seq_ = 0;
        bool last_enqueued_paused_ = false;
    };
}
void AndroidWindowedAppContext::NotifyUILoopOfPendingFunctions() {
    // Only ever called from non-UI threads (emu_thr at boot, binder/UI thread
    // for surface ops) -- NEVER the GPU present thread -- so blocking here
    // cannot recreate the request_paint() AB-BA deadlock. Preserves the fork's
    // synchronous CallInUIThread contract that boot relies on, while bounding
    // wait duration when the caller sets ScopedUiNotifyTimeout (surface
    // lifecycle paths on the Android UI thread) so main_thr stalls never cause
    // a 5 s Android ANR.
    assert(WindowedAppContext::ui_thread_id_!=std::this_thread::get_id());
    const int64_t timeout_ms = ae::g_ui_notify_timeout_ms;
    pthread_mutex_lock(&mutex);
    uint64_t ticket = ++exec_requested;
    pending_events |= EVENT_EXECUTE_PENDING_FUNCTIONS;
    if (timeout_ms <= 0) {
        while(exec_completed < ticket && !ui_loop_exited){
            pthread_cond_wait(&cond, &mutex);
        }
    } else {
        const auto start = std::chrono::steady_clock::now();
        while(exec_completed < ticket && !ui_loop_exited){
            const int64_t elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count();
            if (elapsed_ms >= timeout_ms) {
                ae::g_ui_notify_timed_out = true;
                XELOGW(
                    "AndroidWindowedAppContext::NotifyUILoopOfPendingFunctions: "
                    "timed out after {} ms (budget={} ms, ticket={}, "
                    "exec_completed={})",
                    elapsed_ms, timeout_ms, ticket, exec_completed);
                __android_log_print(
                    ANDROID_LOG_WARN, "XendroidLifecycle",
                    "NotifyUILoopOfPendingFunctions timed out after %lld ms "
                    "(ticket=%llu exec_completed=%llu)",
                    static_cast<long long>(elapsed_ms),
                    static_cast<unsigned long long>(ticket),
                    static_cast<unsigned long long>(exec_completed));
                break;
            }
            const int64_t remaining_ms = timeout_ms - elapsed_ms;
            struct timespec ts = {};
            clock_gettime(ae::g_ui_cond_clock_id.load(std::memory_order_acquire),
                          &ts);
            ts.tv_sec += remaining_ms / 1000;
            ts.tv_nsec += (remaining_ms % 1000) * 1000000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += ts.tv_nsec / 1000000000L;
                ts.tv_nsec %= 1000000000L;
            }
            int rc = pthread_cond_timedwait(&cond, &mutex, &ts);
            if (rc != 0 && rc != ETIMEDOUT && rc != EINTR) {
                ae::g_ui_notify_timed_out = true;
                XELOGW(
                    "AndroidWindowedAppContext::NotifyUILoopOfPendingFunctions: "
                    "pthread_cond_timedwait failed with rc={}",
                    rc);
                break;
            }
        }
    }
    pthread_mutex_unlock(&mutex);
}

void AndroidWindowedAppContext::PlatformQuitFromUIThread() {
    if(WindowedAppContext::ui_thread_id_==std::this_thread::get_id()){
        pthread_mutex_lock(&mutex);
        pending_events |= EVENT_QUIT;
        pthread_mutex_unlock(&mutex);
        return;
    }
    pthread_mutex_lock(&mutex);
    pending_events |= EVENT_QUIT;
    while((pending_events & EVENT_QUIT) && !ui_loop_exited){
        pthread_cond_wait(&cond, &mutex);
    }
    pthread_mutex_unlock(&mutex);
}

void AndroidWindowedAppContext::request_paint(bool force) {
    // FIRE-AND-FORGET. Must NEVER block: the GPU present thread calls this from
    // Presenter::PaintAndPresent while holding paint_mode_mutex_. Blocking here
    // (the old behavior) is the AB-BA deadlock -- main_thr would wait on the
    // pump while the GPU thread waits on main_thr holding paint_mode_mutex_.
    pthread_mutex_lock(&mutex);
    pending_events |= EVENT_PAINT;
    if (force) pending_events |= EVENT_FORCE_PAINT;
    pthread_mutex_unlock(&mutex);
}

void AndroidWindowedAppContext::setup_ui_thr_id(std::thread::id id){
    WindowedAppContext::ui_thread_id_=id;
}

void AndroidWindowedAppContext::main_loop(){
    assert(WindowedAppContext::ui_thread_id_==std::this_thread::get_id());
    while(!WindowedAppContext::HasQuitFromUIThread()){
        // Snapshot the pending bits, then run all work UNLOCKED. Holding `mutex`
        // across ExecutePendingFunctions / Paint would self-deadlock: those can
        // call request_paint() -> pthread_mutex_lock(&mutex) on this same thread.
        pthread_mutex_lock(&mutex);
        uint32_t ev = pending_events;
        // PAINT is fire-and-forget; consume it now. EXECUTE is consumed here too
        // but its waiters block on exec_completed, signalled AFTER the run below.
        pending_events &= ~(EVENT_PAINT | EVENT_FORCE_PAINT | EVENT_EXECUTE_PENDING_FUNCTIONS);
        uint64_t exec_to = exec_requested;
        pthread_mutex_unlock(&mutex);

        if(ev == 0){
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        if(ev & EVENT_EXECUTE_PENDING_FUNCTIONS){
            WindowedAppContext::ExecutePendingFunctionsFromUIThread();
            // Release every producer whose ticket was taken before this drain.
            pthread_mutex_lock(&mutex);
            exec_completed = exec_to;
            pthread_cond_broadcast(&cond);
            pthread_mutex_unlock(&mutex);
        }

        if(ev & EVENT_PAINT){
            EmulatorApp* app=reinterpret_cast<EmulatorApp*>(ae::g_windowed_app.get());
            // emu_window is an EmulatorWindow, NOT an AndroidWindow -- the real
            // ui::Window (the AndroidWindow that SetPresenter() was called on) is
            // emu_window->window(). A reinterpret_cast here would read presenter_ at
            // the wrong offset (latent UB), so go through emu_window->window().
            AndroidWindow* win = app->emu_window
                ? static_cast<AndroidWindow*>(app->emu_window->window()) : nullptr;
            if(win) win->Paint((ev & EVENT_FORCE_PAINT) != 0);
        }

        if(ev & EVENT_QUIT){
            // Drain remaining queued functions, then fall through to the
            // shutdown epilogue (which releases any stranded synchronous waiter).
            WindowedAppContext::QuitFromUIThread();
            break;
        }
    }

    // Loop is exiting (quit). Release every producer still blocked in
    // NotifyUILoopOfPendingFunctions / PlatformQuitFromUIThread so a synchronous
    // surface_detach (or any CallInUIThread) can't hang forever during teardown --
    // their closures were already drained by QuitFromUIThread or a prior iteration.
    // (Guards against a lost wakeup when quit races a synchronous detach.)
    pthread_mutex_lock(&mutex);
    ui_loop_exited = true;
    exec_completed = exec_requested;
    pthread_cond_broadcast(&cond);
    pthread_mutex_unlock(&mutex);
}

AndroidWindowedAppContext::AndroidWindowedAppContext() {
    pthread_mutex_init(&mutex, nullptr);
    pthread_condattr_t cond_attr;
    if (pthread_condattr_init(&cond_attr) == 0) {
        if (pthread_condattr_setclock(&cond_attr, CLOCK_MONOTONIC) == 0) {
            ae::g_ui_cond_clock_id.store(CLOCK_MONOTONIC,
                                         std::memory_order_release);
        } else {
            ae::g_ui_cond_clock_id.store(CLOCK_REALTIME,
                                         std::memory_order_release);
        }
        pthread_cond_init(&cond, &cond_attr);
        pthread_condattr_destroy(&cond_attr);
    } else {
        ae::g_ui_cond_clock_id.store(CLOCK_REALTIME, std::memory_order_release);
        pthread_cond_init(&cond, nullptr);
    }
}

AndroidWindowedAppContext::~AndroidWindowedAppContext(){
    pthread_cond_destroy(&cond);
    pthread_mutex_destroy(&mutex);
}

AndroidWindow::AndroidWindow(xe::ui::WindowedAppContext& app_context, const std::string_view title,
                             uint32_t desired_logical_width, uint32_t desired_logical_height)
                             : Window(app_context, title, desired_logical_width, desired_logical_height) {}

bool AndroidWindow::OpenImpl() {
    XELOGI("Opening Android window...");
    return true;
}

void AndroidWindow::RequestCloseImpl() {
    XELOGI("Requesting Android window close...");
}

std::unique_ptr<xe::ui::Surface> AndroidWindow::CreateSurfaceImpl(xe::ui::Surface::TypeFlags allowed_types) {
    XELOGI("Creating Android surface...");
    if(allowed_types&xe::ui::Surface::kTypeFlag_AndroidNativeWindow) {
        std::lock_guard<std::mutex> lk(ae::window_mutex);
        ANativeWindow *window = ae::window;
        if (!window) {
            XELOGW(
                "AndroidWindow::CreateSurfaceImpl: ae::window is null "
                "(surface detached before UpdateSurface ran); skipping surface "
                "creation");
            return nullptr;
        }
        return std::make_unique<xe::ui::AndroidNativeWindowSurface>(window);
    }
    return nullptr;
}

void AndroidWindow::RequestPaintImpl() {
    // Every frame: at info level it was over a quarter of a long session's log.
    XELOGD("Requesting Android window paint...");
    AndroidWindowedAppContext* context=static_cast<AndroidWindowedAppContext*>(&app_context());
    context->request_paint();
}

void AndroidWindow::UpdateSurface(){
    // Detach the old presenter surface (if any) and create+attach a new one
    // from ae::window. All GPU drain + swapchain rebuild happens inside
    // Presenter::SetWindowSurfaceFromUIThread. UI-thread only.
    OnSurfaceChanged(true);
}

void AndroidWindow::DetachSurface(){
    // Detach the presenter from the current surface WITHOUT creating a new one
    // (drains the GPU + destroys swapchain/VkSurfaceKHR). UI-thread only.
    OnSurfaceChanged(false);
}

void AndroidWindow::Paint(bool force){
    OnPaint(force);
}

std::unique_ptr<xe::ui::Window> xe::ui::Window::Create(WindowedAppContext& app_context,
                                                       const std::string_view title,
                                                       uint32_t desired_logical_width,
                                                       uint32_t desired_logical_height) {
    return std::make_unique<AndroidWindow>(
            app_context, title, desired_logical_width, desired_logical_height);
}

android_menu_item::android_menu_item(Type type, const std::string& text, const std::string& hotkey,
                                     std::function<void()> callback)
        : MenuItem(type, text, hotkey, callback) {
    LOGW("android_menu_item: %d %s %s",static_cast<int>(type),text.c_str(),hotkey.c_str());
}

std::unique_ptr<xe::ui::MenuItem> xe::ui::MenuItem::Create(Type type,
                                                   const std::string& text,
                                                   const std::string& hotkey,
                                                   std::function<void()> callback) {
    return std::make_unique<android_menu_item>(type, text, hotkey, callback);
}


std::unique_ptr<xe::ui::WindowedApp> EmulatorApp::create(xe::ui::WindowedAppContext& app_context) {
    return std::unique_ptr<xe::ui::WindowedApp>(new EmulatorApp(app_context));
}

EmulatorApp::EmulatorApp(xe::ui::WindowedAppContext& app_context)
        : WindowedApp(app_context,"ax36e") {
}

bool EmulatorApp::OnInitialize() {

    xe::Profiler::Initialize();
    xe::Profiler::ThreadEnter("Main");

    std::filesystem::path storage_root=cvars::storage_root;

    storage_root = std::filesystem::absolute(storage_root);
    ae::set_xsav_storage_root(storage_root);
    XELOGI("Storage root: {}", storage_root.c_str());

    config::SetupConfig(storage_root);

    // Apply the per-game config overlay (config/<TITLEID>.config.toml) onto the live cvars, like
    // desktop's launch path (xenia_main.cc). Must run after the global load and before any cvar is
    // read; the present-mode force below runs after, so it still wins.
    if (!cvars::target.empty()) {
        std::string game_path = cvars::target;
        config::LoadGameConfigForFile(
            std::filesystem::absolute(std::filesystem::u8path(game_path)));
    }

    // The settings away from the core's defaults, first in the log (global config
    // and this game's own), so a log alone says what the run was set to; the run
    // record gets the same list (Emulator.changed_settings).
    {
        const auto changed = xendroid::RecordBootSettings();
        XELOGI("Settings changed from defaults: {}", changed.size());
        for (const auto& line : changed) {
            XELOGI("  {}", line);
        }
    }

    // Android has no UI-thread paint pump that the kUIThreadOnRequest present mode
    // needs, so this must be true regardless of what the (possibly stale/edited)
    // global config says -- otherwise nothing presents (black screen, audio/input OK).
    cvars::host_present_from_non_ui_thread = true;

    xendroid::PadScriptInstallCallbacks();
    xendroid::PadScriptStart(storage_root, cvars::pad_script);
    xendroid::PadRecordStart(storage_root, cvars::pad_record);

    // Must precede any title boot: without a provider XamShowKeyboardUI answers
    // itself with the title's own default text.
    if (cvars::android_soft_keyboard) {
        xendroid::InstallTextInputProvider();
    }
    // Likewise for XamSwapDisc: with no provider the ImGui dialog is drawn but
    // can never be dismissed, because Android never dispatches input into
    // ui::Window.
    if (cvars::android_disc_swap) {
        xendroid::InstallDiscSwapProvider();
    }
    // Otherwise headless silently answers with the game's own default button.
    if (cvars::android_message_box) {
        xendroid::InstallMessageBoxProvider();
    }

#if XE_ARCH_AMD64 == 1
    xe::amd64::InitFeatureFlags();
#elif XE_ARCH_ARM64 == 1
    xe::arm64::InitFeatureFlags();
#endif

    std::filesystem::path content_root = cvars::content_root;
    if (content_root.empty()) {
        content_root = storage_root / "content";
    } else {
        // If content root isn't an absolute path, then it should be relative to the
        // storage root.
        if (!content_root.is_absolute()) {
            content_root = storage_root / content_root;
        }
    }
    content_root = std::filesystem::absolute(content_root);
    XELOGI("Content root: {}", content_root.c_str());

    std::filesystem::path cache_root = cvars::cache_root;
    if (cache_root.empty()) {
        cache_root = storage_root / "cache";
        // TODO(Triang3l): Point to the app's external storage "cache" directory on
        // Android.
    } else {
        // If content root isn't an absolute path, then it should be relative to the
        // storage root.
        if (!cache_root.is_absolute()) {
            cache_root = storage_root / cache_root;
        }
    }
    cache_root = std::filesystem::absolute(cache_root);
    XELOGI("Host cache root: {}", cache_root);

    // Create the emulator but don't initialize so we can setup the window.
    emu =
            std::make_unique<xe::Emulator>("", storage_root, content_root, cache_root);

    // Window size comes from the actual Android surface (set via
    // ANativeWindow_getWidth/Height in emulator.cpp); the fork-side
    // GraphicsSystem::GetInternalDisplayResolution() was dropped in favor of
    // upstream's XConfig-based GetResolution().

    // Main emulator display window. Snapshot the surface dimensions under the
    // window guard -- the binder thread can write them via surface_attach/resize.
    int boot_w, boot_h;
    {
        std::lock_guard<std::mutex> lk(ae::window_mutex);
        boot_w = ae::window_width;
        boot_h = ae::window_height;
    }
    emu_window = xe::app::EmulatorWindow::Create(emu.get(), app_context(),
                                                 boot_w, boot_h);

    if (!emu_window) {
        XELOGE("Failed to create the main emulator window");
        return false;
    }

    emu_thr_quit_requested.store(false, std::memory_order_relaxed);
    emu_thr_event = xe::threading::Event::CreateAutoResetEvent(false);
    assert_not_null(emu_thr_event);
    emu_thr = std::thread(&EmulatorApp::emu_thr_main, this);

    return true;
}

std::unique_ptr<xe::apu::AudioSystem> EmulatorApp::create_audio_system(xe::cpu::Processor* processor) {
    Factory<xe::apu::AudioSystem, xe::cpu::Processor*> factory;
    factory.Add<xe::apu::nop::NopAudioSystem>("nop");
#if XE_PLATFORM_xendroid
    factory.Add<xe::apu::opensles::OpenSLESAudioSystem>("opensles");
    factory.Add<xe::apu::aaudio::AAudioAudioSystem>("aaudio");
#endif
    return factory.Create(cvars::apu, processor);
}

std::unique_ptr<xe::gpu::GraphicsSystem> EmulatorApp::create_graphics_system() {
    Factory<xe::gpu::GraphicsSystem> factory;
    factory.Add<xe::gpu::vulkan::VulkanGraphicsSystem>("vulkan");
    factory.Add<xe::gpu::null::NullGraphicsSystem>("null");
    return factory.Create(cvars::gpu);
}


std::vector<std::unique_ptr<xe::hid::InputDriver>> EmulatorApp::create_input_drivers(xe::ui::Window* window) {
    std::vector<std::unique_ptr<xe::hid::InputDriver>> drivers;
    if (cvars::hid.compare("nop") == 0) {
        drivers.emplace_back(xe::hid::nop::Create(window, xe::app::EmulatorWindow::kZOrderHidInput));
    }
    else {
        Factory<xe::hid::InputDriver, xe::ui::Window *, size_t> factory;
        factory.Add("android", xe::hid::android::Create);

        for (auto &driver: factory.CreateAll(cvars::hid, window,
                                             xe::app::EmulatorWindow::kZOrderHidInput)) {
            if (XSUCCEEDED(driver->Setup())) {
                drivers.emplace_back(std::move(driver));
            }
        }
    }
    if (drivers.empty()) {
        // Fallback to nop if none created.
        drivers.emplace_back(
                xe::hid::nop::Create(window, xe::app::EmulatorWindow::kZOrderHidInput));
    }
    return drivers;
}

void EmulatorApp::emu_thr_main() {
    assert_not_null(emu_thr_event);

    JNIEnv *env;
    g_jvm->AttachCurrentThread(&env, nullptr);
    // XenDroid: every way out of this thread detaches it from the JVM, the early returns of
    // a failed boot too: a native thread that ends attached can abort the process (CheckJNI,
    // some ART versions), as the relaunch thread in xam_info.cc notes.
    struct JvmDetach { ~JvmDetach() { g_jvm->DetachCurrentThread(); } } jvm_detach;

    xe::threading::set_name("Emulator");
    xe::Profiler::ThreadEnter("Emulator");

    // Setup and initialize all subsystems. If we can't do something
    // (unsupported system, memory issues, etc) this will fail early.
    xe::X_STATUS result = emu->Setup(
            emu_window->window(), emu_window->imgui_drawer(), true,
            create_audio_system, create_graphics_system, create_input_drivers);
    if (XFAILED(result)) {
        XELOGE("Failed to setup emulator: {:08X}", result);
        ae::set_boot_failure(fmt::format("setup {:08X}", result));
        app_context().RequestDeferredQuit();
        return;
    }
    // XenDroid: edge split subsystem creation (audio/graphics/input) out of
    // Setup() into SetupSubsystems(), which the desktop app (xenia_main.cc) runs
    // at first title launch. Bring the subsystems up here, before wiring the
    // presenter and launching the title -- otherwise graphics_system_ stays null
    // and the first Vd* kernel call (e.g. VdSetGraphicsInterruptCallback) crashes.
    if (XFAILED(result = emu->SetupSubsystems())) {
        XELOGE("Failed to setup subsystems: {:08X}", result);
        // A graphics system without a provider: Vulkan didn't start, as with
        // a custom driver that has no device for this GPU. "graphics custom" when
        // the driver it tried is a custom one (from the global or the game's
        // config, or the launch sheet), which the system driver may replace;
        // VulkanInstance takes the system driver when that file is missing.
        xe::gpu::GraphicsSystem* graphics = emu->graphics_system();
        std::error_code exists_error;
        const bool custom_driver =
            !cvars::vulkan_lib_path.empty() &&
            std::filesystem::exists(cvars::vulkan_lib_path, exists_error);
        ae::set_boot_failure(
            graphics && !graphics->provider()
                ? std::string(custom_driver ? "graphics custom" : "graphics")
                : fmt::format("subsystems {:08X}", result));
        app_context().RequestDeferredQuit();
        return;
    }
    ae::subsystems_ready.store(true, std::memory_order_release);
    if (!cvars::gpu_headless) {
        app_context().CallInUIThread(
                [this]() { emu_window->SetupGraphicsSystemPresenterPainting(); });
    }
    if (!cvars::gpu_trace_bench.empty()) {
        xe::gpu::RunTraceBench(emu->graphics_system(), emu->storage_root());
        xendroid::PadScriptShutdown();
        app_context().RequestDeferredQuit();
        return;
    }
    const auto fs = emu->file_system();

    if (cvars::mount_scratch) {
        auto scratch_device = std::make_unique<xe::vfs::HostPathDevice>(
                "\\SCRATCH", emu->storage_root() / "scratch", false);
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
                "\\CACHE0", emu->storage_root() / "cache0", false);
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
                "\\CACHE1", emu->storage_root() / "cache1", false);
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

    if (cvars::mount_memory_unit) {
        auto mu_device =
                std::make_unique<xe::vfs::HostPathDevice>("\\MU", "MU", false);

        if (!mu_device->Initialize()) {
            XELOGE("Unable to scan MU path");
        }

        if (!fs->RegisterDevice(std::move(mu_device))) {
            XELOGE("Unable to register MU path");
        }

        fs->RegisterSymbolicLink("MU:", "\\MU");
    }

// Set a debug handler.
// This will respond to debugging requests so we can open the debug UI.
    /*if (cvars::debug) {
        emulator_->processor()->set_debug_listener_request_handler(
                [this](xe::cpu::Processor* processor) {
                    if (debug_window_) {
                        return debug_window_.get();
                    }
                    app_context().CallInUIThreadSynchronous([this]() {
                        debug_window_ = xe::debug::ui::DebugWindow::Create(emulator_.get(),
                                                                           app_context());
                        debug_window_->window()->AddListener(
                                &debug_window_closed_listener_);
                    });
                    // If failed to enqueue the UI thread call, this will just be null.
                    return debug_window_.get();
                });
    }*/
    emu->on_before_shutdown.AddListener([this]() {
        // Mirror desktop xenia_main.cc:753 — null the persistent window's
        // presenter BEFORE the graphics system (and its Presenter) is freed in
        // Shutdown() (emulator.cc:212), so the EVENT_PAINT pump cannot paint
        // through a dangling pointer. Must be synchronous: it has to complete
        // before Shutdown() proceeds past on_before_shutdown() (emulator.cc:192).
        // Mark subsystems unavailable lock-free (Emulator::Shutdown already holds
        // state_transition_mutex_, so do not acquire xsav_op_mutex here).
        ae::subsystems_ready.store(false, std::memory_order_release);
        XELOGI("on_before_shutdown[android]: tearing down presenter painting");
        app_context().CallInUIThreadSynchronous(
                [this]() { emu_window->ShutdownGraphicsSystemPresenterPainting(); });
    });
#if 1
    emu->on_launch.AddListener([&](auto title_id, const auto& game_title) {
        XELOGI("on_launch {}",
               game_title.empty() ? "Unknown Title" : std::string(game_title));
        ae::subsystems_ready.store(true, std::memory_order_release);
        // Mirror desktop xenia_main.cc:722-731 — re-bind the presenter to the
        // persistent ANativeWindow after a new graphics system is built (first
        // boot OR in-process relaunch). Async mirrors the boot path (:448-449);
        // the synchronous on_before_shutdown teardown already left the window
        // presenter-less, so paint ticks before the re-bind are safe no-ops.
        app_context().CallInUIThread(
                [this]() { emu_window->SetupGraphicsSystemPresenterPainting(); });
        app_context().CallInUIThread([this]() { emu_window->UpdateTitle(); });
        emu_thr_event->Set();
    });
#else
    emu->on_launch.AddListener([&](auto title_id, const auto& game_title) {
        /*nlohmann::json json;
        if(std::filesystem::exists(g_uri_info_list_file_path)){
            std::ifstream json_file(g_uri_info_list_file_path);
            json = nlohmann::json::parse(json_file);
            json_file.close();
        }
        if(!game_title.empty()){
            nlohmann::json info;
            info["name"] = game_title;

            json[cvars::target.string()]=info;
        }
        std::ofstream json_file(g_uri_info_list_file_path);
        json_file << json;
        json_file.close();

        emu_thr_event->Set();*/
    });
#endif
    emu->on_shader_storage_initialization.AddListener(
            [this](bool initializing) {
                XELOGI("Shader storage initialization: {}", initializing);
                app_context().CallInUIThread([this, initializing]() {
                    emu_window->SetInitializingShaderStorage(initializing);

                });

            });

    emu->on_patch_apply.AddListener([this]() {
        app_context().CallInUIThread([this]() { emu_window->UpdateTitle(); });
    });

    emu->on_terminate.AddListener([]() {
        XELOGI("Emulator terminated");
    });

    // Enable emulator input now that the emulator is properly loaded.
    app_context().CallInUIThread(
            [this]() { emu_window->OnEmulatorInitialized(); });

    // Grab path from the flag or unnamed argument.
    std::string path;
    if (!cvars::target.empty()) {
        path = cvars::target;
    }

    if (!path.empty()) {
        // Real-path mode (All Files Access): `path` is an absolute host path.
        // LaunchPath does GetFileSignature + MountPath + the correct real-path
        // Launch* overload by extension, and stashes last_launch_path_ for
        // relaunch.
        std::filesystem::path abs = std::filesystem::u8path(path);
        result = app_context().CallInUIThread(
                [this, abs]() { return emu->LaunchPath(abs); });

        if (XFAILED(result)) {
            xe::FatalError(fmt::format("Failed to launch target: {:08X}", result));
            app_context().RequestDeferredQuit();
            return;
        }
    }

    // Unowned: this frame lives as long as the process, past every relaunch,
    // and a reference would keep the first session's XamModule alive.
    auto* xam = emu->kernel_state()
                        ->GetKernelModule<xe::kernel::xam::XamModule>("xam.xex")
                        .get();

    if (xam) {
        // XenDroid: edge removed XamModule::LoadLoaderData(); loader_data_ is now populated
        // directly by the xam content/launch handlers (see xam_content.cc).
        if (xam->loader_data().launch_data_present) {
            const std::filesystem::path host_path = xam->loader_data().host_path;
            app_context().CallInUIThread([this, host_path]() {
                return emu_window->RunTitle(host_path);
            });
        }
    }

    // Now, we're going to use this thread to drive events related to emulation.
    /*while (!emu_thr_quit_requested.load(std::memory_order_relaxed)) {
        xe::threading::Wait(emu_thr_event.get(), false);
        emu->WaitUntilExit();
    }*/
    while (!emu_thr_quit_requested.load(std::memory_order_relaxed)) {
        xe::threading::Wait(emu_thr_event.get(), false);
        emu->WaitUntilExit();
    }

    XELOGI("QUIT");
    xendroid::PadScriptShutdown();
    ae::shutdown();
    app_context().QuitFromUIThread();
}

XE_DEFINE_WINDOWED_APP(ax36e,EmulatorApp::create);

namespace ae{

    int boot_type;

    std::string boot_game_path;
    int boot_game_fd;

    ANativeWindow* window;
    int window_width;
    int window_height;
    std::mutex window_mutex;
    // Set once in main_thr; null before boot. Used to marshal surface ops.
    AndroidWindowedAppContext* g_app_context = nullptr;
    // Published once and never destroyed before process exit. JNI requests
    // wake only the owner loop; it performs the reconnect and GPU teardown.
    static std::atomic<AndroidWindowedAppContext*> g_presentation_context{nullptr};
    void RequestPresentationRefresh() {
        if (auto* context = g_presentation_context.load(std::memory_order_acquire))
            context->request_paint(true);
    }

    std::string game_id;

     std::unique_ptr<xe::ui::WindowedApp> g_windowed_app;
     EmulatorApp* g_windowed_app_ref;

    // n->[n]
    static std::array<xe::ui::VirtualKey,24> key_maps={
            xe::ui::VirtualKey::kXInputPadDpadLeft,
            xe::ui::VirtualKey::kXInputPadDpadUp,
            xe::ui::VirtualKey::kXInputPadDpadRight,
            xe::ui::VirtualKey::kXInputPadDpadDown,
            xe::ui::VirtualKey::kXInputPadA,
            xe::ui::VirtualKey::kXInputPadB,
            xe::ui::VirtualKey::kXInputPadX,
            xe::ui::VirtualKey::kXInputPadY,
            xe::ui::VirtualKey::kXInputPadBack,
            xe::ui::VirtualKey::kXInputPadStart,

            xe::ui::VirtualKey::kXInputPadLShoulder,
            xe::ui::VirtualKey::kXInputPadRShoulder,
            xe::ui::VirtualKey::kXInputPadLThumbPress,
            xe::ui::VirtualKey::kXInputPadRThumbPress,
            xe::ui::VirtualKey::kXInputPadLTrigger,
            xe::ui::VirtualKey::kXInputPadRTrigger,

            xe::ui::VirtualKey::kXInputPadLThumbLeft,
            xe::ui::VirtualKey::kXInputPadLThumbUp,
            xe::ui::VirtualKey::kXInputPadLThumbRight,
            xe::ui::VirtualKey::kXInputPadLThumbDown,
            xe::ui::VirtualKey::kXInputPadRThumbLeft,
            xe::ui::VirtualKey::kXInputPadRThumbUp,
            xe::ui::VirtualKey::kXInputPadRThumbRight,
            xe::ui::VirtualKey::kXInputPadRThumbDown
    };

    void main_thr(){

        std::string tid=[]{
            std::stringstream ss;
            ss<<std::this_thread::get_id();
            return ss.str();
        }();
        LOGW("new thr: %s",tid.c_str());

        prctl(PR_SET_TIMERSLACK,1,0,0,0);

        // Never destroyed: when the core gives up before the game runs, the loop
        // quits and this thread ends, but the app's surface calls still reach
        // the context through g_app_context (and the app through its
        // reference) until the process goes.
        AndroidWindowedAppContext& wnd_ctx=*new AndroidWindowedAppContext();
        wnd_ctx.setup_ui_thr_id(std::this_thread::get_id());
        g_app_context=&wnd_ctx;
        g_presentation_context.store(&wnd_ctx, std::memory_order_release);
        g_windowed_app=xe::ui::GetWindowedAppCreator()(wnd_ctx);
        g_windowed_app_ref=dynamic_cast<EmulatorApp*>(g_windowed_app.get());

        std::vector<char*> args;
        args.push_back(NULL);
        for(auto& i:g_launch_args){
            args.push_back((char*)i.c_str());
        }
        // Real-path mode (All Files Access) feeds an absolute host path to the
        // target cvar parser.
        static std::string boot_target=std::string("--target=")+ae::boot_game_path;
        args.push_back((char*)boot_target.c_str());

        int argc=args.size();
        char** argv=args.data();

        cvar::ParseLaunchArguments(argc, argv, g_windowed_app->GetPositionalOptionsUsage(),
                                   g_windowed_app->GetPositionalOptions());
        xe::InitializeLogging(g_windowed_app->GetName());
        if(g_windowed_app->OnInitialize()){
            wnd_ctx.main_loop();
        }

    }

    // The Android input driver, or null while the detached boot thread is still building
    // the emulator: input arrives in that window (a controller press on the boot splash,
    // the touch overlay releasing its keys as it leaves composition).
    static xe::hid::android::AndroidInputDriver* android_input_driver(){
        static const bool is_android=cvars::hid=="android";
        if(!is_android) return nullptr;
        if(!g_windowed_app_ref || !g_windowed_app_ref->emu) return nullptr;
        xe::hid::InputSystem* input_system=g_windowed_app_ref->emu->input_system();
        // driver(0) indexes the vector, so the count must be checked, not the pointer.
        if(!input_system || input_system->driver_count()==0) return nullptr;
        return reinterpret_cast<xe::hid::android::AndroidInputDriver*>(input_system->driver(0));
    }

    void key_event(int key_code,bool pressed,int value){
        key_event_slot(0,key_code,pressed,value);
    }

    void key_event_slot(int slot,int key_code,bool pressed,int value){
        // The index comes from Java (keymaps, editable touch layouts) and indexes the
        // driver's fixed key table.
        if(key_code<0 || key_code>=static_cast<int>(key_maps.size())) return;
        if(slot<0 || slot>=static_cast<int>(xe::hid::android::AndroidInputDriver::kSlotCount)) return;
        if(auto* driver=android_input_driver()) driver->OnKey(size_t(slot),key_code,pressed,value);
    }

    void set_slot_connected(int slot,bool connected,const std::string& name){
        if(slot<0 || slot>=static_cast<int>(xe::hid::android::AndroidInputDriver::kSlotCount)) return;
        if(auto* driver=android_input_driver()) driver->SetSlotConnected(size_t(slot),connected,name);
    }

    uint32_t slot_rumble(int slot){
        if(slot<0) return 0;
        auto* driver=android_input_driver();
        return driver ? driver->Rumble(size_t(slot)) : 0;
    }
    bool is_running(){
        if(!g_windowed_app_ref || !g_windowed_app_ref->emu) return false;
        return !g_windowed_app_ref->emu->is_paused();
    }
    void flush_gpu_caches(){
        if(!g_windowed_app_ref) return;
        xe::Emulator* e = g_windowed_app_ref->emu.get();
        if(!e) return;
        xe::gpu::GraphicsSystem* gs = e->graphics_system();
        if(!gs) return;
        // TODO: re-enable once the persistent VkPipelineCache flush is available
        // (GraphicsSystem::FlushPipelineCache is not present on this baseline).
        // gs->FlushPipelineCache(/*timeout_ms=*/1500);
        (void)gs;
    }
    bool frame_trace_available(){
        return XE_ENABLE_TRACE_WRITER_INSTRUMENTATION == 1;
    }
    bool request_frame_trace(){
#if XE_ENABLE_TRACE_WRITER_INSTRUMENTATION == 1
        if(!g_windowed_app_ref || !g_windowed_app_ref->emu) return false;
        xe::Emulator* e = g_windowed_app_ref->emu.get();
        xe::gpu::GraphicsSystem* gs = e->graphics_system();
        xe::gpu::CommandProcessor* cp = gs ? gs->command_processor() : nullptr;
        if(!cp) return false;
        // Made here, where a failure is a return value: the trace writer's own
        // create_directories throws on the GPU thread when it fails.
        std::filesystem::path dir = e->storage_root() / "traces";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if(ec){
            XELOGE("GPU trace: can't create {}: {}", xe::path_to_utf8(dir), ec.message());
            return false;
        }
        // The request's state belongs to the GPU thread; the trace starts at
        // its next swap and ends at the one after.
        cp->CallInThread([cp, dir]() { cp->RequestFrameTrace(dir); });
        return true;
#else
        return false;
#endif
    }
    bool is_paused(){
        if(!g_windowed_app_ref || !g_windowed_app_ref->emu) return false;
        if (auto* ctrl = LifecyclePauseController::InstanceIfCreated()) {
            if (auto pending = ctrl->PendingDesiredPaused(); pending.has_value()) {
                return *pending;
            }
        }
        return g_windowed_app_ref->emu->is_paused();
    }
    uint32_t active_title_id() {
        // Same single-session lifetime as pause/is_paused: the host only queries
        // after boot; destruction terminates this process instead of freeing a
        // live emulator underneath a JNI call. Do not trust launch-intent extras.
        if (!g_windowed_app_ref || !g_windowed_app_ref->emu) return 0;
        const auto* emulator = g_windowed_app_ref->emu.get();
        return emulator->is_title_open() ? emulator->title_id() : 0;
    }
    std::vector<uint64_t> module_hashes() {
        // Same lifetime rule as active_title_id.
        if (!g_windowed_app_ref || !g_windowed_app_ref->emu) return {};
        auto* emulator = g_windowed_app_ref->emu.get();
        if (!emulator->is_title_open() || !emulator->patcher()) return {};
        return emulator->patcher()->ModuleHashes(emulator->title_id());
    }
    void pause(){
        // Serialized off-UI-thread pause with a bounded ANR-safe timeout
        // (kLifecyclePauseTimeoutMs). The dedicated worker is never the audio
        // worker, GPU worker, or a guest XThread, and executes Pause/Resume in
        // strict FIFO order serialized with xsav_op_mutex so an async pause
        // can never race with Resume(), XSAV save/restore, or ae::shutdown().
        if(g_windowed_app_ref && g_windowed_app_ref->emu &&
           !shutting_down.load(std::memory_order_acquire) &&
           subsystems_ready.load(std::memory_order_acquire)) {
            LifecyclePauseController::Instance().Request(
                g_windowed_app_ref->emu.get(), true, kLifecyclePauseTimeoutMs);
        }
    }
    void resume(){
        if(g_windowed_app_ref && g_windowed_app_ref->emu &&
           !shutting_down.load(std::memory_order_acquire) &&
           subsystems_ready.load(std::memory_order_acquire)) {
            LifecyclePauseController::Instance().Request(
                g_windowed_app_ref->emu.get(), false, kLifecyclePauseTimeoutMs);
        }
    }
    void shutdown(){
        const bool already = shutting_down.exchange(true, std::memory_order_acq_rel);
        subsystems_ready.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(xsav_op_mutex);
        if (!already && g_windowed_app_ref && g_windowed_app_ref->emu) {
            g_windowed_app_ref->emu->Shutdown();
        }
    }
    void quit(){
        shutdown();
    }

    void init(){
    }

    void surface_detach(){
        ANativeWindow* old = nullptr;
        {
            std::lock_guard<std::mutex> lk(window_mutex);
            old = window;
            // Clear window immediately so no concurrent surface query or
            // re-attach can grab the dying ANativeWindow.
            window = nullptr;
        }
        // Marshal the teardown to main_thr with a bounded ANR-safe wait
        // (kSurfaceDetachTimeoutMs). Retain an extra ANativeWindow reference
        // inside the queued closure so that even if the UI thread returns on
        // timeout before main_thr finishes GPU drain + vkDestroySurfaceKHR,
        // the ANativeWindow stays alive until async detach actually completes
        // (zero use-after-free, zero leak).
        if(g_app_context && g_windowed_app_ref){
            // The real AndroidWindow is emu_window->window() (emu_window is an
            // EmulatorWindow, not an AndroidWindow). See the EVENT_PAINT note above.
            AndroidWindow* win = g_windowed_app_ref->emu_window
                ? static_cast<AndroidWindow*>(g_windowed_app_ref->emu_window->window()) : nullptr;
            if(win){
                std::shared_ptr<ANativeWindow> async_window_ref;
                if (old) {
                    ANativeWindow_acquire(old);
                    async_window_ref.reset(old, [](ANativeWindow* w) {
                        if (w) {
                            XELOGI("ae::surface_detach: async ANativeWindow_release ({})",
                                   static_cast<void*>(w));
                            ANativeWindow_release(w);
                        }
                    });
                }
                XELOGI("ae::surface_detach: marshalling DetachSurface to main_thr (timeout={} ms)",
                       kSurfaceDetachTimeoutMs);
                ScopedUiNotifyTimeout timeout_guard(kSurfaceDetachTimeoutMs);
                g_app_context->CallInUIThread(
                    [win, retained = std::move(async_window_ref)]() mutable {
                        win->DetachSurface();
                        retained.reset();
                    });
                if (timeout_guard.timed_out()) {
                    XELOGW(
                        "ae::surface_detach: timed out after {} ms waiting for "
                        "main_thr DetachSurface; retaining ANativeWindow {} "
                        "until async completion",
                        kSurfaceDetachTimeoutMs, static_cast<void*>(old));
                    __android_log_print(
                        ANDROID_LOG_WARN, "XendroidLifecycle",
                        "ae::surface_detach timed out after %lld ms; retaining "
                        "ANativeWindow %p until async detach completes",
                        static_cast<long long>(kSurfaceDetachTimeoutMs),
                        static_cast<void*>(old));
                }
            }
        }
        if(old){
            XELOGI("ae::surface_detach: caller ANativeWindow_release ({})",
                   static_cast<void*>(old));
            ANativeWindow_release(old);
        }
    }

    void surface_attach(ANativeWindow* w, int width, int height){
        // Defensive: if a surface is somehow still attached (no prior detach),
        // tear it down first so we never leak the old ANativeWindow.
        bool had_old;
        { std::lock_guard<std::mutex> lk(window_mutex); had_old = (window != nullptr); }
        if(had_old){
            XELOGW("ae::surface_attach: previous surface still attached; detaching first");
            surface_detach();
        }
        {
            std::lock_guard<std::mutex> lk(window_mutex);
            window = w;
            window_width = width;
            window_height = height;
        }
        // Pre-boot: just stash the window; main_thr snapshots it during
        // SetupGraphicsSystemPresenterPainting. Post-boot: marshal a recreate
        // with a bounded ANR-safe wait (pending_functions_ is FIFO so any
        // prior in-flight DetachSurface finishes before UpdateSurface runs).
        if(!g_app_context || !g_windowed_app_ref) return;
        // The real AndroidWindow is emu_window->window() (emu_window is an
        // EmulatorWindow, not an AndroidWindow). See the EVENT_PAINT note above.
        AndroidWindow* win = g_windowed_app_ref->emu_window
            ? static_cast<AndroidWindow*>(g_windowed_app_ref->emu_window->window()) : nullptr;
        if(!win) return;
        XELOGI("ae::surface_attach: marshalling UpdateSurface to main_thr (timeout={} ms)",
               kSurfaceDetachTimeoutMs);
        ScopedUiNotifyTimeout timeout_guard(kSurfaceDetachTimeoutMs);
        g_app_context->CallInUIThread([win]{ win->UpdateSurface(); });
        if (timeout_guard.timed_out()) {
            XELOGW(
                "ae::surface_attach: timed out after {} ms waiting for "
                "main_thr UpdateSurface; continuing asynchronously",
                kSurfaceDetachTimeoutMs);
        }
    }

    void surface_resize(int width, int height){
        std::lock_guard<std::mutex> lk(window_mutex);
        window_width = width;
        window_height = height;
        // Size is re-queried from the live ANativeWindow on swapchain recreate,
        // so no separate resize marshal is needed here.
    }

    bool xsav_read_metadata(const std::string& path, XsavInfoResult* out) {
        if (!out) return false;
        *out = XsavInfoResult{};
        if (path.empty()) return false;

        // Pre-boot safe: when storage_root is initialized, enforce containment
        // under <storage_root>/(savestates|xsav); before boot, still require an
        // absolute regular non-symlink non-FIFO .xsav file and open O_NONBLOCK.
        const std::filesystem::path storage_root = get_xsav_storage_root();
        std::filesystem::path safe_path;
        if (!xendroid::ValidateXsavJniPath(path, storage_root,
                                           /*require_root=*/!storage_root.empty(),
                                           /*for_read=*/true, &safe_path)) {
            return false;
        }

        std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> hdr_bytes{};
        if (!xendroid::ReadXsavHeaderBytesSafe(safe_path, hdr_bytes.data(),
                                               hdr_bytes.size())) {
            return false;
        }

        xe::XsavMetadata meta{};
        auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
            return XXH3_64bits(data, len);
        };
        if (xe::ReadXsavMetadataFromBuffer(hdr_bytes.data(), hdr_bytes.size(),
                                           xxh3_hash, &meta) !=
            xe::XsavValidationStatus::kOk) {
            return false;
        }

        out->format_version = meta.format_version;
        out->has_title_id = meta.has_title_id;
        out->title_id = meta.title_id;
        out->saved_timestamp_unix = meta.saved_timestamp_unix;
        out->total_size = meta.total_size;
        out->relocatable =
            (!meta.has_session_jit_stacks) || meta.has_relocatable_jit_stacks;
        out->build_tag = std::move(meta.build_tag);
        return true;
    }

    int32_t xsav_can_save_state() {
        std::lock_guard<std::mutex> lk(xsav_op_mutex);
        if (shutting_down.load(std::memory_order_acquire) ||
            !subsystems_ready.load(std::memory_order_acquire) ||
            !g_windowed_app_ref || !g_windowed_app_ref->emu) {
            return XSAV_NOT_READY;
        }
        xe::Emulator* emu = g_windowed_app_ref->emu.get();
        if (!emu || !emu->is_title_open()) return XSAV_NOT_READY;
        return static_cast<int32_t>(emu->CanSaveOrRestoreStateStatus());
    }

    int32_t xsav_save_file(const std::string& path) {
        if (path.empty()) return XSAV_INVALID_PATH;
        std::lock_guard<std::mutex> lk(xsav_op_mutex);
        if (shutting_down.load(std::memory_order_acquire) ||
            !subsystems_ready.load(std::memory_order_acquire) ||
            !g_windowed_app_ref || !g_windowed_app_ref->emu) {
            return XSAV_NOT_READY;
        }
        xe::Emulator* emu = g_windowed_app_ref->emu.get();
        if (!emu || !emu->is_title_open()) return XSAV_NOT_READY;
        std::filesystem::path safe_path;
        if (!xendroid::ValidateXsavJniPath(path, emu->storage_root(),
                                           /*require_root=*/true,
                                           /*for_read=*/false, &safe_path)) {
            return XSAV_INVALID_PATH;
        }
        return static_cast<int32_t>(emu->SaveToFileWithStatus(safe_path));
    }

    int32_t xsav_restore_file(const std::string& path) {
        if (path.empty()) return XSAV_INVALID_PATH;
        std::lock_guard<std::mutex> lk(xsav_op_mutex);
        if (shutting_down.load(std::memory_order_acquire) ||
            !subsystems_ready.load(std::memory_order_acquire) ||
            !g_windowed_app_ref || !g_windowed_app_ref->emu) {
            return XSAV_NOT_READY;
        }
        xe::Emulator* emu = g_windowed_app_ref->emu.get();
        if (!emu || !emu->is_title_open()) return XSAV_NOT_READY;
        std::filesystem::path safe_path;
        if (!xendroid::ValidateXsavJniPath(path, emu->storage_root(),
                                           /*require_root=*/true,
                                           /*for_read=*/true, &safe_path)) {
            return XSAV_INVALID_PATH;
        }
        const int32_t can_status =
            static_cast<int32_t>(emu->CanSaveOrRestoreStateStatus());
        if (can_status != XSAV_OK) {
            return can_status;
        }
        // Fast non-blocking 128-byte header validation before touching undo/state.
        std::array<uint8_t, sizeof(xe::XsavEnvelopeHeader)> hdr_bytes{};
        if (!xendroid::ReadXsavHeaderBytesSafe(safe_path, hdr_bytes.data(),
                                               hdr_bytes.size())) {
            return XSAV_CORRUPT_OR_TRUNCATED;
        }
        xe::XsavMetadata meta{};
        auto xxh3_hash = [](const void* data, size_t len) -> uint64_t {
            return XXH3_64bits(data, len);
        };
        if (xe::ReadXsavMetadataFromBuffer(hdr_bytes.data(), hdr_bytes.size(),
                                           xxh3_hash, &meta) !=
            xe::XsavValidationStatus::kOk) {
            return XSAV_CORRUPT_OR_TRUNCATED;
        }
        if (meta.has_title_id && meta.title_id != emu->title_id()) {
            return XSAV_TITLE_MISMATCH;
        }
        // Single pause window with full XXH3 + compatibility pre-validation
        // before capturing Undo and restoring.
        return static_cast<int32_t>(
            emu->RestoreFromFileWithUndo(safe_path, true));
    }

    int32_t xsav_undo_restore() {
        std::lock_guard<std::mutex> lk(xsav_op_mutex);
        if (shutting_down.load(std::memory_order_acquire) ||
            !subsystems_ready.load(std::memory_order_acquire) ||
            !g_windowed_app_ref || !g_windowed_app_ref->emu) {
            return XSAV_NOT_READY;
        }
        xe::Emulator* emu = g_windowed_app_ref->emu.get();
        if (!emu || !emu->is_title_open() || !emu->has_undo_save()) {
            return XSAV_NOT_READY;
        }
        return static_cast<int32_t>(emu->UndoLastRestoreWithStatus());
    }

    bool xsav_has_undo() {
        std::lock_guard<std::mutex> lk(xsav_op_mutex);
        if (shutting_down.load(std::memory_order_acquire) ||
            !subsystems_ready.load(std::memory_order_acquire) ||
            !g_windowed_app_ref || !g_windowed_app_ref->emu) {
            return false;
        }
        xe::Emulator* emu = g_windowed_app_ref->emu.get();
        return emu && emu->is_title_open() && emu->has_undo_save();
    }

}
