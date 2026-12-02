// SPDX-License-Identifier: WTFPL

#ifndef APS3E_EMULATOR_H
#define APS3E_EMULATOR_H

#include <android/native_window_jni.h>
#include <mutex>
#include <string>
#include <cstdint>
#include <vector>

namespace ae{
    constexpr int BOOT_TYPE_WITH_PATH=1;
    constexpr int BOOT_TYPE_WITH_FD=2;
    extern int boot_type;

    extern std::string boot_game_path;
    extern int boot_game_fd;

    extern ANativeWindow* window;       // guarded by window_mutex
    extern int window_width;            // guarded by window_mutex
    extern int window_height;           // guarded by window_mutex
    extern std::mutex window_mutex;

    // Surface lifecycle entry points (called from the JNI/binder thread).
    // attach: take ownership of `w` (one ref from ANativeWindow_fromSurface),
    //         stash it, and -- once booted -- marshal a recreate to main_thr.
    // detach: SYNCHRONOUSLY marshal a teardown to main_thr (blocks until the
    //         GPU drain completes), then release the window.
    // resize: update the cached size (swapchain re-queries size on recreate).
    extern void surface_attach(ANativeWindow* w, int width, int height);
    extern void surface_detach();
    extern void surface_resize(int width, int height);
    // Fire-and-forget forced paint, including while the guest is paused.
    extern void RequestPresentationRefresh();

    extern void main_thr();
    extern void key_event(int key_code,bool pressed,int value);
    // Player slots P2-P4 (P1 = key_event): input, controller hotplug and guest rumble.
    extern void key_event_slot(int slot,int key_code,bool pressed,int value);
    extern void set_slot_connected(int slot,bool connected,const std::string& name);
    extern uint32_t slot_rumble(int slot);
    extern bool is_running();
    extern bool is_paused();
    extern uint32_t active_title_id();
    // L10: the active title's module hashes as its patches were matched (main executable first).
    extern std::vector<uint64_t> module_hashes();
    extern void pause();
    extern void resume();
    extern void quit();
    extern void shutdown();
    extern void flush_gpu_caches();
    // The diagnostic build's "Capture frame" (XENIA_ENABLE_GPU_TRACE): the
    // next whole frame goes to <storage root>/traces/<title>_<frame>.xtr,
    // in Xenia Edge's trace format. available() is false in a
    // normal build, and request() fails there and before the GPU runs.
    extern bool frame_trace_available();
    extern bool request_frame_trace();
    // Why the core gave up before the title ran, empty while it hasn't:
    // "graphics" (Vulkan didn't start), "setup XXXXXXXX" or
    // "subsystems XXXXXXXX" (the failing X_STATUS).
    extern std::string boot_failure();

    // XSAV v3 save-state JNI bridge (blocking ops serialized off the UI thread).
    // Status codes mirror xe::Emulator::XsavOpStatus (0..8).
    constexpr int32_t XSAV_OK = 0;
    constexpr int32_t XSAV_NOT_READY = 1;
    constexpr int32_t XSAV_INVALID_PATH = 2;
    constexpr int32_t XSAV_UNSUPPORTED_RESOLUTION_SCALE = 3;
    constexpr int32_t XSAV_TITLE_MISMATCH = 4;
    constexpr int32_t XSAV_CORRUPT_OR_TRUNCATED = 5;
    constexpr int32_t XSAV_UNRELOCATABLE_COLD_START = 6;
    constexpr int32_t XSAV_AUDIO_PAUSE_TIMEOUT = 7;
    constexpr int32_t XSAV_IO_OR_INTERNAL_ERROR = 8;

    struct XsavInfoResult {
        uint32_t format_version = 0;
        bool has_title_id = false;
        uint32_t title_id = 0;
        uint64_t saved_timestamp_unix = 0;
        uint64_t total_size = 0;
        bool relocatable = false;
        std::string build_tag;
    };
    extern int32_t xsav_can_save_state();
    extern int32_t xsav_save_file(const std::string& path);
    extern int32_t xsav_restore_file(const std::string& path);
    extern int32_t xsav_undo_restore();
    extern bool xsav_has_undo();
    extern bool xsav_read_metadata(const std::string& path, XsavInfoResult* out);
}
#endif //APS3E_EMULATOR_H
