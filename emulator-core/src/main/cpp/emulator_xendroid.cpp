// SPDX-License-Identifier: WTFPL
#include <vector>
#include "emulator_xendroid.h"
#include "emulator.h"
#include "xendroid_emu.h"
#include "xe_changed_settings_cvars.h"
#include "xe_android_disc_swap.h"
#include "xe_android_message_box.h"
#include "xe_android_text_input.h"

#include <atomic>   // single-xe::Memory-per-process guard in extract_xex_meta
#include <mutex>    // one device report at a time (j_simple_device_info)
#include <filesystem>  // std::filesystem::path/u8path for the zar extract/create JNI bridge

#include "xenia/app/emulator_window.h"
#include "xenia/emulator.h"
#include "xenia/apu/nop/nop_audio_system.h"
#include "xenia/gpu/null/null_graphics_system.h"
#include "xenia/hid/nop/nop_hid.h"
#include "xenia/base/logging.h"
#include "xenia/vfs/devices/stfs_xbox.h"
#include "xenia/base/mapped_memory.h"
#include "xenia/base/cvar.h"
#include "xenia/base/android_thermal.h"
#include "xenia/base/frame_stats.h"
#include "xenia/ui/presentation_runtime.h"
#include "xenia/ui/vulkan/vulkan_present_timing.h"
#include "xenia/ui/vulkan/zerofg_config.h"
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#include "xenia/gpu/gpu_live_options.h"
#include "xenia/gpu/texture_cache.h"
#include "third_party/lsfg/lsfg_dll.h"
#include "xenia/apu/apu_flags.h"
#include "audio_runtime.h"
#include "xe_fatal_report.h"
#include "xenia/base/shader_compile_counter.h"

#include "xenia/cpu/xex_module.h"             // XexModule::GetOptHeader, kXEX2Signature/kXEX1Signature
#include "xenia/kernel/util/xex2_info.h"      // xex2_header, xex2_opt_execution_info, XEX_HEADER_EXECUTION_INFO
#include "xenia/memory.h"                      // xe::Memory standalone guest address space
#include "xenia/cpu/processor.h"               // xe::cpu::Processor (bare, for XexModule ctor)
#include "xenia/kernel/xam/xdbf/spa_info.h"    // xe::kernel::xam::SpaInfo + title_icon()

#include "xenia/vfs/devices/disc_image_device.h"     // real-path DiscImageDevice (ISO)
#include "xenia/vfs/devices/disc_zarchive_device.h"  // real-path DiscZarchiveDevice (.zar)
#include "xenia/vfs/devices/host_path_device.h"      // extracted .xex folder -> .zar
#include "xenia/vfs/devices/xcontent_container_device.h" // GOD / SVOD / STFS -> .zar
#include "xenia/vfs/file.h"                           // vfs::File::ReadSync
#include "xenia/vfs/iso_metadata.h"                   // ExtractIsoMetadata(path)
#include "xenia/vfs/zar_metadata.h"                   // ExtractZarMetadata(path)
#include "xenia/vfs/xex_metadata.h"                   // ExtractXexMetadata(path)
#include "xenia/vfs/stfs_metadata.h"                  // ExtractStfsMetadata(path)
#include "xenia/vfs/content_install_standalone.h"     // InstallContentPackageStandalone
#include "xenia/vfs/fatx_package_name.h"              // FatxPackageName
#include "xenia/vfs/saf_tree_device.h"                // Android SAF tree + document FD VFS
#include "xenia/kernel/xam/profile_standalone.h"       // CreateStandaloneProfile / ListStandaloneProfiles / RenameStandaloneProfile

#include <cstdio>
#include <dlfcn.h>

#include "cpuinfo.h"
#include "vkapi.h"
#include "vkutil.h"
#include "third_party/libadrenotools/include/adrenotools/driver.h"

//#include "cpptoml/include/cpptoml.h"

jclass g_class_Emulator;

jobject g_context;

// Title-id format codes -- MUST match GameFormat.titleIdCode in Kotlin.
enum : jint { TID_FMT_ISO = 0, TID_FMT_XEX_FOLDER = 1, TID_FMT_ZAR = 2 };

std::vector<std::string> g_launch_args;
std::string g_uri_info_list_file_path;
std::string g_native_lib_dir;
static void j_setup_context(JNIEnv* env,jobject self,jobject context ){
    xe::vfs::saf::ScopedJniEnv::SetJavaVmFromEnv(env);
    g_context = env->NewGlobalRef(context);
    //getApplicationInfo().nativeLibraryDir;
    jmethodID mid_get_application_info = env->GetMethodID(env->GetObjectClass(context), "getApplicationInfo", "()Landroid/content/pm/ApplicationInfo;");
    jobject app_info = env->CallObjectMethod(context, mid_get_application_info);
    jfieldID mid_native_library_dir = env->GetFieldID(env->GetObjectClass(app_info), "nativeLibraryDir", "Ljava/lang/String;");
    jstring native_library_dir = (jstring)env->GetObjectField(app_info, mid_native_library_dir);
    const char* native_library_dir_c_str=env->GetStringUTFChars(native_library_dir,NULL);
    g_native_lib_dir=native_library_dir_c_str;
    env->ReleaseStringUTFChars(native_library_dir,native_library_dir_c_str);
}

//public native void setup_launch_args(String[] args);
static void j_setup_launch_args(JNIEnv* env,jobject self,jobjectArray args ){
    g_launch_args.clear();
    for(int i=0;i<env->GetArrayLength(args);i++){
        jstring arg=(jstring)env->GetObjectArrayElement(args,i);
        g_launch_args.push_back(env->GetStringUTFChars(arg,NULL) );
    }
}


static jstring j_simple_device_info(JNIEnv* env, jobject thiz)
{
    // The report loads the Vulkan loader's entry points and unloads them when done: two reports
    // at once (About asks for the device rows and the full report as it opens) had one unload the
    // entry points while the other called vkCreateInstance through them, a jump to 0.
    static std::mutex report_mutex;
    std::lock_guard<std::mutex> report_lock(report_mutex);
    std::string info;

    auto get_gpu_info=[]()->std::string {
        std::pair<std::string,bool> lib_info={"libvulkan.so",false};
        vk_load(lib_info.first.c_str(),lib_info.second);

        struct clean_t{
            std::vector<std::function<void()>> funcs;
            ~clean_t(){
                for(auto it=funcs.rbegin();it!=funcs.rend();it++){
                    (*it)();
                }
            }
        }clean;

        clean.funcs.push_back([](){
            vk_unload();
        });

        std::optional<VkInstance> inst=vk_create_instance("compose-gpu_info");
        if(!inst) {
            return "GPU: no Vulkan instance\n";
        }

        clean.funcs.push_back([=](){
            vk_destroy_instance(*inst);
        });

        if(int count=vk_get_physical_device_count(*inst);count!=1) {

            if(count<1){
                return "GPU: no Vulkan device\n";
            }
            if(count>1){
                return "GPU: more than one Vulkan device\n";
            }
        }
        if(auto pdev=vk_get_physical_device(*inst);pdev) {
            std::string gpu_name=vk_get_physical_device_properties(*pdev).deviceName;
            std::string gpu_vk_ver=[](uint32_t v) {
                std::ostringstream oss;
                oss << (v >> 22) << "." << ((v >> 12) & 0x3ff) << "." << (v & 0xfff);
                return oss.str();
            }(vk_get_physical_device_properties(*pdev).apiVersion);

            std::string gpu_ext=[&]() {
                std::ostringstream oss;
                for (auto ext : vk_get_physical_device_extension_properties(*pdev)) {
                    oss <<"    * " << ext.extensionName << "\n";
                }
                return oss.str();
            }();
            return "GPU [" + gpu_name +"(Vulkan: "+gpu_vk_ver+ ")]:\n" + gpu_ext;

        }
        return "GPU: the Vulkan device could not be read\n";
    };

    auto get_cpu_info=[]()->std::string {

        std::vector<core_info_t> core_info=cpu_get_core_info();
        // cpu_get_simple_info and the features below read the first core.
        if(core_info.empty()) {
            return "CPU: /proc/cpuinfo could not be read\n";
        }
        std::string cpu_name=cpu_get_simple_info(core_info);
        std::string cpu_features=[&](){
            std::ostringstream oss;
            for(const auto& feature : core_info[0].features){
                oss <<"    * " << feature << "\n";
            }
            return oss.str();
        }();
        return "CPU [" + cpu_name + "]:\n" + cpu_features;
    };

    info+=get_cpu_info();
    info+="\n"+get_gpu_info();

    return env->NewStringUTF(info.c_str());
}

// Light, boot-free XEX2 header walk -> execution_info.title_id.
// data/size span at least the first header_size bytes of the .xex (the whole
// mmap is fine). Returns false (and leaves *out untouched) on any malformed /
// missing-header case. Mirrors XexModule::GetOptHeader offset semantics for the
// EXECUTION_INFO (0x00040006, low-byte 0x06 -> offset) optional header.
// NOTE: the xex2_* structs live in namespace xe (xex2_info.h), while XexModule /
// kXEX*Signature live in xe::cpu (xex_module.h).
static bool read_xex_title_id(const uint8_t* data, size_t size, uint32_t* out,
                              uint32_t* media_id_out = nullptr,
                              uint32_t* disc_number_out = nullptr,
                              uint32_t* disc_count_out = nullptr) {
    using namespace xe;            // xex2_header, xex2_opt_*, XEX_HEADER_EXECUTION_INFO
    using namespace xe::cpu;       // XexModule, kXEX2Signature, kXEX1Signature

    if (!data || size < sizeof(xex2_header)) return false;
    auto* h = reinterpret_cast<const xex2_header*>(data);
    const uint32_t magic = h->magic.get();
    if (magic != kXEX2Signature && magic != kXEX1Signature) return false;

    // Bound the optional-header directory inside the buffer (0x18 fixed header,
    // then header_count entries of sizeof(xex2_opt_header) each).
    const uint32_t count = h->header_count.get();
    if (0x18ull + uint64_t(count) * sizeof(xex2_opt_header) > size) return false;

    // Use the non-templated void** overload directly: the templated form casts
    // away const on the out pointer, which the compiler rejects. GetOptHeader only
    // does pointer arithmetic off `h`, never writes through it.
    void* exec_raw = nullptr;
    if (!XexModule::GetOptHeader(h, XEX_HEADER_EXECUTION_INFO, &exec_raw))
        return false;              // title lacks execution_info
    if (!exec_raw) return false;

    // GetOptHeader's default branch computes header + offset with no bounds check
    // on offset, so this guard is load-bearing for untrusted files.
    const auto* p = reinterpret_cast<const uint8_t*>(exec_raw);
    if (p < data || p + sizeof(xex2_opt_execution_info) > data + size) return false;

    auto* exec_info = reinterpret_cast<const xex2_opt_execution_info*>(p);
    *out = exec_info->title_id.get();
    if (media_id_out) *media_id_out = exec_info->media_id.get();
    // Raw uint8_t, 1-based, 0 = not stated.
    if (disc_number_out) *disc_number_out = exec_info->disc_number;
    if (disc_count_out) *disc_count_out = exec_info->disc_count;
    return true;
}

// Combined name+icon (+title_id) result for the single-decompress scan path.
struct XexMeta {
    std::string name;            // "" if absent / unreadable / failed charset validation
    std::vector<uint8_t> icon;   // empty if absent / unreadable
    uint32_t title_id = 0;       // 0 if unreadable
    uint32_t media_id = 0;       // 0 if unreadable
    uint32_t disc_number = 0;    // 1-based; 0 if not stated
    uint32_t disc_count = 0;     // 0 if not stated
};

// Lightweight, allocation-free structural validation that accepts only well-formed,
// BMP-only (1-3 byte) UTF-8 -- the subset JNI NewStringUTF can consume. Rejects
// embedded NUL, overlong-2, lone continuations, and ALL 4-byte (supplementary-plane)
// sequences. We do NOT use xe::to_utf8 here: that overload only takes
// std::u16string_view (xenia/base/string.h) and is for the UTF-16 GOD title; the SPA
// title is already a raw std::string of (Xbox-convention) UTF-8/ASCII bytes.
static bool is_well_formed_utf8(const std::string& s) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = p[i];
        if (c == 0x00) return false;              // embedded NUL -> reject
        size_t extra;
        if (c < 0x80) { extra = 0; }
        else if ((c & 0xE0) == 0xC0) { if (c < 0xC2) return false; extra = 1; }  // reject overlong 2-byte
        else if ((c & 0xF0) == 0xE0) { extra = 2; }
        // Reject ALL 4-byte leads: JNI NewStringUTF consumes MODIFIED UTF-8, which has
        // no 4-byte form (supplementary chars are CESU-8 surrogate pairs). Game titles
        // are effectively always BMP, so a 4-byte char -> reject -> filename fallback
        // rather than feed NewStringUTF a form it cannot represent.
        else { return false; }                    // 4-byte (0xF0-0xF7), lone cont. (0x80-0xBF), 0xF8-0xFF
        if (i + extra >= n) return false;          // truncated multibyte
        for (size_t k = 1; k <= extra; k++) {
            if ((p[i + k] & 0xC0) != 0x80) return false;  // bad continuation
        }
        i += extra + 1;
    }
    return true;
}

// BOUNDED title-name read for ONE language from an already-parsed XDBF/SPA. Does NOT
// call spa.Load(): SpaInfo::LoadLanguageData (spa_info.cc:50-83) walks the XSTR string
// table with `ptr += string_length + 4` and NO clamp to section->data.size(), so a
// crafted SPA can OOB-read -> host SIGSEGV the caller's try/catch cannot intercept.
// Here we walk the SAME section ourselves, clamping every read to the bounded
// section->data vector (a real memcpy'd copy of size info.size, xdbf_io.h:156-160), so
// the worst crafted input yields "" instead of a crash.
//
// Section keying mirrors LoadLanguageData/title_name: the kStringTable (0x0003) section
// is keyed by the LANGUAGE NUMBER; the per-string id is matched on
// XdbfStringTableEntry.id == kXdbfIdTitle (0x8000). GetEntry(uint16,uint64) const is
// PUBLIC (xdbf_io.h:175) so no Load()/const_cast is needed.
static std::string read_spa_title_for_language(
        const xe::kernel::xam::SpaInfo& spa, xe::XLanguage lang) {
    using namespace xe::kernel::xam;

    const Entry* section = spa.GetEntry(
        static_cast<uint16_t>(SpaSection::kStringTable),
        static_cast<uint64_t>(lang));
    if (!section) return "";

    const uint8_t* const begin = section->data.data();
    const size_t avail = section->data.size();
    if (avail < sizeof(XdbfSectionHeaderEx)) return "";

    const auto* header = reinterpret_cast<const XdbfSectionHeaderEx*>(begin);
    if (header->magic != kXdbfSignatureXstr) return "";  // not a string table

    const uint8_t* ptr = begin + sizeof(XdbfSectionHeaderEx);
    const uint8_t* const end = begin + avail;
    const uint16_t count = header->count;

    for (uint16_t i = 0; i < count; i++) {
        // Need the 4-byte entry header.
        if (ptr + sizeof(XdbfStringTableEntry) > end) return "";
        const auto* entry = reinterpret_cast<const XdbfStringTableEntry*>(ptr);
        const uint16_t str_len = entry->string_length;
        const uint8_t* str_ptr = ptr + sizeof(XdbfStringTableEntry);
        // Need str_len payload bytes (no wrap: str_ptr <= end already, str_len<=0xFFFF).
        if (str_ptr + str_len > end) return "";

        if (entry->id == static_cast<uint16_t>(kXdbfIdTitle)) {
            std::string result(reinterpret_cast<const char*>(str_ptr), str_len);
            // Cut at first embedded NUL (Modified-UTF-8/NewStringUTF mis-handles it).
            const size_t nul = result.find('\0');
            if (nul != std::string::npos) result.resize(nul);
            if (result.empty() || !is_well_formed_utf8(result)) return "";
            return result;  // valid UTF-8 title
        }
        ptr = str_ptr + str_len;
    }
    return "";  // title id not present in this language's table
}

// PREFER the ENGLISH title so a game authored for another region still shows its
// English name in the library; fall back to the game's default language only when an
// English string table is absent (e.g. a Japan-only release), so we still show
// *something* rather than the filename.
static std::string read_spa_title_name_bounded(
        const xe::kernel::xam::SpaInfo& spa) {
    std::string name = read_spa_title_for_language(spa, xe::XLanguage::kEnglish);
    if (!name.empty()) return name;

    const xe::XLanguage def = spa.default_language();  // public; ctor-parsed, no Load()
    if (def != xe::XLanguage::kEnglish) {
        name = read_spa_title_for_language(spa, def);
    }
    return name;
}

// Decompress default.xex into a transient guest address space and pull BOTH the
// XDBF/SPA title NAME and title icon PNG out of its title-id resource section, plus
// the title id (free, already computed). Returns a XexMeta with any subset of fields
// populated; empty/zero on failure. base/size must span the full .xex image.
// SAFETY: three guards on the decompress path (single-Memory atomic guard,
// resource-header bounds, res-span image-extent clamp). The NAME is read via the
// BOUNDED read_spa_title_name_bounded (no spa.Load(), no OOB-walk).
static XexMeta extract_xex_meta(const uint8_t* base, size_t size) {
    using namespace xe;            // xe::Memory, xex2_* structs, XEX_HEADER_RESOURCE_INFO
    using namespace xe::cpu;       // XexModule, Processor, kXEX*Signature

    XexMeta out;
    if (!base || size < sizeof(xex2_header)) return out;

    // Quick magic pre-check so we don't stand up a 4GB mapping for non-XEX data.
    auto* hdr = reinterpret_cast<const xex2_header*>(base);
    const uint32_t magic = hdr->magic.get();
    if (magic != kXEX2Signature && magic != kXEX1Signature) return out;
    // header_size must be inside the buffer (Load memcpy's header_size bytes).
    if (hdr->header_size.get() > size) return out;

    // xe::Memory owns a PROCESS-GLOBAL singleton (active_memory_) and, on
    // XE_PLATFORM_xendroid, a single FIXED host-base mapping -- so only ONE may be
    // alive per process at a time. The only caller is the library scan, which runs
    // in the main/library process and never boots a game in-process (the emulator
    // runs in the separate :emu process, with its own per-process active_memory_),
    // so it never collides with a live game's Memory. This guard ADDITIONALLY
    // enforces that invariant within this process: if a Memory is already standing
    // (a concurrent/re-entrant scan), bail with no icon rather than letting a second
    // ctor silently corrupt the active_memory_ singleton in release builds.
    static std::atomic<bool> s_memory_in_use{false};
    bool expected = false;
    if (!s_memory_in_use.compare_exchange_strong(expected, true)) return out;
    struct MemoryGuard { ~MemoryGuard() { s_memory_in_use.store(false); } } mem_guard;

    // Transient guest address space + bare processor. RAII frees both on scope
    // exit; ~Memory unmaps the fixed-base views. processor must outlive xex_module
    // (XexModule holds memory_ = processor->memory()); declare in that order so
    // destruction is xex_module -> processor -> memory.
    xe::Memory memory;
    if (!memory.Initialize()) return out;
    xe::cpu::Processor processor(&memory, nullptr /*export_resolver*/);

    // kernel_state may be null: Load()/ReadImage never dereference it (only
    // LoadContinue/import-resolution do, which we deliberately skip).
    auto xex_module = std::make_unique<XexModule>(&processor, nullptr);

    // Wrap in a try/catch: ReadImage hits assert_*/may throw on crafted inputs
    // in debug; in release asserts are off but keep the guard for any std throw.
    bool loaded = false;
    try {
        loaded = xex_module->Load("default", "default.xex", base, size);
    } catch (...) {
        loaded = false;
    }
    if (!loaded) return out;  // bad magic / all keys failed / no valid PE

    // Replicate UserModule::GetSection (user_module.cc:281-302) to find the title's
    // resource section. The resource directory is an optional header that lives
    // UNCOMPRESSED in the XEX header region (the first header_size bytes), so read it
    // straight from the raw file with the SAME load-bearing bounds guard as
    // read_xex_title_id -- GetOptHeader's default branch computes header+offset with
    // NO validation, so a crafted resource offset could otherwise point anywhere.
    void* res_raw = nullptr;
    if (!XexModule::GetOptHeader(hdr, XEX_HEADER_RESOURCE_INFO, &res_raw) || !res_raw)
        return out;  // no resources
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(res_raw);
    if (rp < base || rp + sizeof(xex2_opt_resource_info) > base + size) return out;
    auto* res_hdr = reinterpret_cast<const xex2_opt_resource_info*>(rp);
    const uint32_t res_blob_size = res_hdr->size.get();
    if (res_blob_size < 4) return out;
    const uint32_t count = (res_blob_size - 4) / uint32_t(sizeof(xex2_resource));
    // Bound the full resources[count] array inside the file before iterating it.
    if (uint64_t(rp - base) + 4 + uint64_t(count) * sizeof(xex2_resource) > size)
        return out;

    // The title-id resource is named with the 8-char uppercase-hex title id.
    // Pull the title id straight from the header (reuse read_xex_title_id).
    uint32_t title_id = 0;
    uint32_t media_id = 0;
    uint32_t disc_number = 0, disc_count = 0;
    if (!read_xex_title_id(base, size, &title_id, &media_id, &disc_number,
                           &disc_count) ||
        title_id == 0)
        return out;
    out.title_id = title_id;                                   // capture (free)
    out.media_id = media_id;
    out.disc_number = disc_number;
    out.disc_count = disc_count;
    const std::string res_name = fmt::format("{:08X}", title_id);  // exactly 8 chars

    uint32_t res_addr = 0, res_size = 0;
    for (uint32_t i = 0; i < count; i++) {
        const xex2_resource& r = res_hdr->resources[i];
        if (std::memcmp(r.name, res_name.data(), 8) == 0) {
            res_addr = r.address.get();
            res_size = r.size.get();
            break;
        }
    }
    if (res_addr == 0 || res_size == 0) return out;  // no title resource

    // Validate [res_addr, res_addr+res_size) lies WHOLLY inside the loaded image
    // extent [base_address, base_address+image_size) before handing it to the parser.
    // res_addr/res_size come from the untrusted header, so this keeps the resource
    // span backed by real, decompressed image bytes.
    if (uint64_t(res_addr) + res_size < res_addr) return out;            // wrap
    const uint32_t img_base = xex_module->base_address();
    const uint64_t img_end = uint64_t(img_base) + xex_module->image_size();
    if (res_addr < img_base || uint64_t(res_addr) + res_size > img_end) return out;
    if (!memory.LookupHeap(res_addr)) return out;
    uint8_t* res_ptr = memory.TranslateVirtual(res_addr);
    if (!res_ptr) return out;

    // Parse XDBF/SPA once: icon via ctor-parsed title_icon(); name via the BOUNDED
    // reader (NO spa.Load()). Both copied out BEFORE memory unmaps. The bounded name
    // reader cannot OOB, but title_icon() and the SpaInfo ctor (Entry memcpy, no
    // offset/size clamp -- xdbf_io.h:156-160) carry a residual XDBF-trust risk on a
    // crafted-but-loadable XEX, the same one the upstream module_xdbf path carries;
    // the try/catch below only catches std throws, not a SIGSEGV from that parser.
    try {
        xe::kernel::xam::SpaInfo spa(std::span<uint8_t>(res_ptr, res_size));
        std::span<const uint8_t> icon = spa.title_icon();
        if (!icon.empty()) {
            out.icon.assign(icon.begin(), icon.end());  // copy out BEFORE memory unmaps
        }
        out.name = read_spa_title_name_bounded(spa);  // "" on any failure
    } catch (...) {
        out.icon.clear();
        out.name.clear();
    }
    return out;  // memory/processor/xex_module torn down here
}

// nullptr jstring (treated as "unavailable") if title_id == 0 or unreadable.
static jstring make_title_id_jstring(JNIEnv* env, bool ok, uint32_t title_id) {
    if (!ok || title_id == 0) return nullptr;
    return env->NewStringUTF(fmt::format("{:08X}", title_id).c_str());
}

static jstring make_media_id_jstring(JNIEnv* env, bool ok, uint32_t media_id) {
    if (!ok || media_id == 0) return nullptr;
    return env->NewStringUTF(fmt::format("{:08X}", media_id).c_str());
}

// ===========================================================================
// All-Files-Access (real-path) scan natives.
//
// These mount the core's REAL-PATH devices (DiscImageDevice / DiscZarchiveDevice)
// or call the header-only Extract*Metadata(path) helpers from a std::filesystem
// path -- no Context, no ContentResolver, no /proc/self/fd. Used when the user
// has granted MANAGE_EXTERNAL_STORAGE (the only games path).
// format codes match TID_FMT_* / GameFormat.titleIdCode (0=ISO,1=XEX_FOLDER,2=ZAR).
// ===========================================================================

// Read a single VFS entry fully into a buffer via Open/ReadSync (decompresses
// .zar; reads disc extents). Empty on any failure. Shared by the ISO + ZAR
// real-path metadata routes (real-path DiscImageEntry exposes no public
// mmap/offset accessor, unlike the SAF entry, so go through the File API).
static std::vector<uint8_t> read_vfs_entry_bytes(xe::vfs::Entry* e) {
    using namespace xe;
    std::vector<uint8_t> out;
    if (!e) return out;
    vfs::File* in = nullptr;
    if (e->Open(vfs::FileAccess::kFileReadData, &in) != X_STATUS_SUCCESS || !in) {
        return out;
    }
    const size_t size = e->size();
    out.resize(size);
    size_t total = 0;
    while (total < size) {
        size_t got = 0;
        if (in->ReadSync(std::span<uint8_t>(out.data() + total, size - total),
                         total, &got) != X_STATUS_SUCCESS ||
            got == 0) {
            break;
        }
        total += got;
    }
    in->Destroy();
    out.resize(total);  // trim to bytes actually read
    return out;
}

// Read default.xex out of a real-path ISO / .zar into a buffer (empty on
// failure), mounting the core's real-path DiscImageDevice / DiscZarchiveDevice.
static std::vector<uint8_t> read_disc_default_xex(const std::filesystem::path& p,
                                                  jint format) {
    using namespace xe;
    std::vector<uint8_t> out;
    if (format == TID_FMT_ISO) {
        vfs::DiscImageDevice dev("\\Device\\Cdrom0", p);
        if (!dev.Initialize()) return out;             // not XDVDFS / corrupt
        out = read_vfs_entry_bytes(dev.ResolvePath("default.xex"));
    } else if (format == TID_FMT_ZAR) {
        vfs::DiscZarchiveDevice dev("\\Device\\Cdrom0", p);
        if (!dev.Initialize()) return out;             // not a valid .zar
        out = read_vfs_entry_bytes(dev.ResolvePath("default.xex"));
    }
    return out;  // dev (mmap / ZArchiveReader) freed here
}

// public native String title_id_from_path(String path, int format)
// Header-only title-id read from a real host path (no XDBF decompress). Returns
// an 8-char uppercase-hex id, or null for unsupported/unreadable/00000000.
static jstring j_title_id_from_path(JNIEnv* env, jobject self,
                                    jstring path_str, jint format) {
    if (!path_str) return nullptr;
    const char* path_c = env->GetStringUTFChars(path_str, nullptr);
    if (!path_c) return nullptr;
    std::filesystem::path p = std::filesystem::u8path(path_c);
    env->ReleaseStringUTFChars(path_str, path_c);

    std::optional<xe::vfs::XexMetadata> meta;
    switch (format) {
        case TID_FMT_ISO:
            meta = xe::vfs::ExtractIsoMetadata(p);
            break;
        case TID_FMT_XEX_FOLDER:
            meta = xe::vfs::ExtractXexMetadata(p);  // p == default.xex
            break;
        case TID_FMT_ZAR:
            meta = xe::vfs::ExtractZarMetadata(p);
            break;
        default:
            break;  // GOD not routed here
    }

    if (!meta) return nullptr;
    return make_title_id_jstring(env, true, meta->title_id);
}

// public native GameInfo meta_from_path(String path, int format)
// ISO (0): path = ISO container; XEX_FOLDER (1): path = default.xex; ZAR (2):
// path = .zar container. Returns a GameInfo {name, titleId, icon} from a SINGLE
// default.xex decompress, or null when nothing was readable. uri field echoes
// the input path string (the launch + cache key in real-path mode).
static jobject j_meta_from_path(JNIEnv* env, jobject self,
                                jstring path_str, jint format) {
    if (!path_str) return nullptr;
    const char* path_c = env->GetStringUTFChars(path_str, nullptr);
    if (!path_c) return nullptr;
    std::filesystem::path p = std::filesystem::u8path(path_c);
    env->ReleaseStringUTFChars(path_str, path_c);

    XexMeta meta;  // name/icon empty, title_id 0 on failure

    switch (format) {
        case TID_FMT_XEX_FOLDER: {
            const std::string p_utf8 = xe::path_to_utf8(p);
            if (xe::vfs::saf::IsSafContentUri(p_utf8)) {
                int fd = xe::vfs::saf::OpenUriReadFd(p_utf8);
                if (fd >= 0) {
                    auto mmap = xe::MappedMemory::OpenForUnixFd(fd);
                    if (mmap) {
                        meta = extract_xex_meta(mmap->data(), mmap->size());
                    }
                } else {
                    xe::vfs::SafTreeDevice dev("\\Device\\Package_0", p_utf8);
                    if (dev.Initialize()) {
                        auto xex = read_vfs_entry_bytes(dev.ResolvePath("default.xex"));
                        if (!xex.empty()) meta = extract_xex_meta(xex.data(), xex.size());
                    }
                }
                break;
            }
            // path already points at default.xex; mmap its bytes directly.
            std::unique_ptr<xe::MappedMemory> mmap =
                    xe::MappedMemory::Open(p, xe::MappedMemory::Mode::kRead);
            if (!mmap) break;
            meta = extract_xex_meta(mmap->data(), mmap->size());
            break;  // mmap freed here
        }
        case TID_FMT_ISO:
        case TID_FMT_ZAR: {
            std::vector<uint8_t> xex = read_disc_default_xex(p, format);
            if (!xex.empty()) meta = extract_xex_meta(xex.data(), xex.size());
            break;
        }
        default:
            break;  // GOD not routed here
    }

    // extract_xex_meta yields the NAME + ICON but its title-id parse may bail
    // before it (e.g. no resources) even when the header carries a valid id.
    // Backfill the title-id from the header-only Extract*Metadata(path) so the
    // per-game config stem is still populated (matches the SAF fallback intent).
    if (meta.title_id == 0) {
        std::optional<xe::vfs::XexMetadata> hdr;
        switch (format) {
            case TID_FMT_ISO:        hdr = xe::vfs::ExtractIsoMetadata(p); break;
            case TID_FMT_XEX_FOLDER: hdr = xe::vfs::ExtractXexMetadata(p); break;
            case TID_FMT_ZAR:        hdr = xe::vfs::ExtractZarMetadata(p); break;
            default: break;
        }
        if (hdr) {
            meta.title_id = hdr->title_id;
            meta.media_id = hdr->media_id;
            meta.disc_number = hdr->disc_number;
            meta.disc_count = hdr->disc_count;
        }
    }

    // Nothing readable at all -> null (Kotlin keeps the filename name, no icon).
    if (meta.name.empty() && meta.icon.empty() && meta.title_id == 0) {
        return nullptr;
    }

    jclass cls = env->FindClass("xendroid/compose/Emulator$GameInfo");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jfieldID fid_name = env->GetFieldID(cls, "name", "Ljava/lang/String;");
    jfieldID fid_uri = env->GetFieldID(cls, "uri", "Ljava/lang/String;");
    jfieldID fid_title_id = env->GetFieldID(cls, "titleId", "Ljava/lang/String;");
    jfieldID fid_media_id = env->GetFieldID(cls, "mediaId", "Ljava/lang/String;");
    jfieldID fid_disc_number = env->GetFieldID(cls, "discNumber", "I");
    jfieldID fid_disc_count = env->GetFieldID(cls, "discCount", "I");
    jfieldID fid_icon = env->GetFieldID(cls, "icon", "[B");

    jobject game_info = env->NewObject(cls, ctor);
    // uri echoes the input path string (the launch + cache key), mirroring how
    // the SAF version echoes the content:// uri.
    env->SetObjectField(game_info, fid_uri, path_str);

    // NAME: bounded reader already NUL-cut + UTF-8-validated. Empty -> leave
    // null so Kotlin uses the filename fallback (do NOT set "").
    if (!meta.name.empty()) {
        jstring name_j = env->NewStringUTF(meta.name.c_str());
        env->SetObjectField(game_info, fid_name, name_j);
    }

    // TITLE_ID: reuse the 8-hex helper (null when 0).
    env->SetObjectField(game_info, fid_title_id,
                        make_title_id_jstring(env, meta.title_id != 0, meta.title_id));

    env->SetObjectField(game_info, fid_media_id,
                        make_media_id_jstring(env, meta.media_id != 0, meta.media_id));
    env->SetIntField(game_info, fid_disc_number, (jint)meta.disc_number);
    env->SetIntField(game_info, fid_disc_count, (jint)meta.disc_count);

    // ICON: PNG bytes, or leave null.
    if (!meta.icon.empty()) {
        jbyteArray icon = env->NewByteArray(static_cast<jsize>(meta.icon.size()));
        if (icon) {
            env->SetByteArrayRegion(icon, 0, static_cast<jsize>(meta.icon.size()),
                                    reinterpret_cast<const jbyte*>(meta.icon.data()));
            env->SetObjectField(game_info, fid_icon, icon);
        }
    }
    return game_info;
}

// public native GameInfo meta_info_from_god_path(String path)
// GOD container header read from a real host path. ExtractStfsMetadata(path) carries
// title_name / title_id / icon_data directly (no header-fd memcpy). Returns null
// when the STFS header is unreadable.
static jobject j_meta_info_from_god_path(JNIEnv* env, jobject self,
                                         jstring path_str) {
    if (!path_str) return nullptr;
    const char* path_c = env->GetStringUTFChars(path_str, nullptr);
    if (!path_c) return nullptr;
    std::filesystem::path p = std::filesystem::u8path(path_c);
    env->ReleaseStringUTFChars(path_str, path_c);

    std::optional<xe::vfs::StfsMetadata> meta =
            xe::vfs::ExtractStfsMetadata(p, xe::XLanguage::kEnglish);
    if (!meta) return nullptr;

    jclass cls = env->FindClass("xendroid/compose/Emulator$GameInfo");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jfieldID fid_name = env->GetFieldID(cls, "name", "Ljava/lang/String;");
    jfieldID fid_uri = env->GetFieldID(cls, "uri", "Ljava/lang/String;");
    jfieldID fid_title_id = env->GetFieldID(cls, "titleId", "Ljava/lang/String;");
    jfieldID fid_media_id = env->GetFieldID(cls, "mediaId", "Ljava/lang/String;");
    jfieldID fid_disc_number = env->GetFieldID(cls, "discNumber", "I");
    jfieldID fid_disc_count = env->GetFieldID(cls, "discCount", "I");
    jfieldID fid_icon = env->GetFieldID(cls, "icon", "[B");

    jobject game_info = env->NewObject(cls, ctor);
    env->SetObjectField(game_info, fid_uri, path_str);

    // NAME: title_name (STFS). Empty -> leave null (Kotlin filename fallback).
    const std::string& name = !meta->title_name.empty() ? meta->title_name
                                                         : meta->display_name;
    if (!name.empty()) {
        env->SetObjectField(game_info, fid_name, env->NewStringUTF(name.c_str()));
    }

    // TITLE_ID: 8-char uppercase hex for the per-game config stem (null when 0).
    env->SetObjectField(game_info, fid_title_id,
                        make_title_id_jstring(env, meta->title_id != 0, meta->title_id));

    env->SetObjectField(game_info, fid_media_id,
                        make_media_id_jstring(env, meta->media_id != 0, meta->media_id));
    env->SetIntField(game_info, fid_disc_number, (jint)meta->disc_number);
    env->SetIntField(game_info, fid_disc_count, (jint)meta->disc_count);

    // ICON: embedded title_thumbnail PNG, or leave null.
    if (!meta->icon_data.empty()) {
        jbyteArray icon = env->NewByteArray(static_cast<jsize>(meta->icon_data.size()));
        if (icon) {
            env->SetByteArrayRegion(
                    icon, 0, static_cast<jsize>(meta->icon_data.size()),
                    reinterpret_cast<const jbyte*>(meta->icon_data.data()));
            env->SetObjectField(game_info, fid_icon, icon);
        }
    }
    return game_info;
}

static const std::string gen_skips[]={
        //"CPU",
        "Config",
        "a64",
        "Profiles",
        "Vulkan|vulkan_device",

        "Storage|cache_root",
        "Storage|content_root",
        "Storage|storage_root",
        "Kernel|kernel_display_gamma_power",
        "Kernel|cl",
        "Kernel|kernel_build_version",
        "Kernel|default_achievements_backend",

        "Display|postprocess_ffx_cas_additional_sharpness",
        "Display|present_safe_area_y",
        "Display|postprocess_ffx_fsr_max_upsampling_passes",
        "Display|present_safe_area_x",
        "Display|postprocess_ffx_fsr_sharpness_reduction",


        "GPU|dump_shaders",
        "GPU|draw_resolution_scale_x",
        "GPU|primitive_processor_cache_min_indices",
        "GPU|query_occlusion_fake_sample_count",
        "GPU|texture_cache_memory_limit_soft_lifetime",
        "GPU|draw_resolution_scale_y",
        "GPU|trace_gpu_prefix",
        "GPU|texture_cache_memory_limit_render_to_texture",

        "GPU|query_occlusion_sample_lower_threshold",
        "GPU|query_occlusion_sample_upper_threshold",
        "GPU|framerate_limit",

        "CPU|pvr",
        "CPU|load_module_map",
         "CPU|break_condition_op",
         "CPU|trace_function_data",
         "CPU|trace_function_data_path",
          "CPU|break_condition_value",
           "CPU|break_on_instruction",
            "CPU|break_condition_gpr",

        "Logging|log_file",
        "Logging|log_mask",

        "Video|internal_display_resolution_x",
        "Video|internal_display_resolution_y",

        "HID|left_stick_deadzone_percentage",
        "HID|right_stick_deadzone_percentage",
        "HID|vibration",

        "XConfig|audio_flag",

        "General|notification_sound_path",
        "General|launch_module",


};
using entries=std::vector<std::string>;
static const std::pair<std::string,entries> gen_list[]={
        //str
        {"APU|apu",{"nop","aaudio","opensles"}},
        {"Display|postprocess_antialiasing",{"none", "fxaa", "fxaa_extreme"}},
        {"Display|postprocess_scaling_and_sharpening",{"bilinear", "cas", "fsr", "sgsr", "lanczos", "crt", "sgsr_edge"}},
        {"GPU|gpu",{"vulkan", "null"}},
        {"GPU|render_target_path_vulkan",{"any", "fbo","fsi"}},
        {"HID|hid",{"android", "nop"}},
        {"CPU|cpu",{"any","a64"}},

        //int
        {"Content|license_mask",{"disable@0","first@1","all@-1"}},
        {"XConfig|user_country",{"AE@1","AL@2", "AM@3", "AR@4", "AT@5", "AU@6", "AZ@7", "BE@8", "BG@9"
                                 , "BH@10", "BN@11", "BO@12", "BR@13", "BY@14", "BZ@15", "CA@16", "CH@18", "CL@19"
                                 , "CN@20", "CO@21", "CR@22", "CZ@23", "DE@24", "DK@25", "DO@26", "DZ@27", "EC@28"
                                 , "EE@29", "EG@30", "ES@31", "FI@32", "FO@33", "FR@34", "GB@35", "GE@36", "GR@37"
                                 , "GT@38", "HK@39", "HN@40", "HR@41", "HU@42", "ID@43", "IE@44", "IL@45", "IN@46"
                                 , "IQ@47", "IR@48", "IS@49", "IT@50", "JM@51", "JO@52", "JP@53", "KE@54", "KG@55"
                                 , "KR@56", "KW@57", "KZ@58", "LB@59", "LI@60", "LT@61", "LU@62", "LV@63", "LY@64"
                                 , "MA@65", "MC@66", "MK@67", "MN@68", "MO@69", "MV@70", "MX@71", "MY@72", "NI@73"
                                 , "NL@74", "NO@75", "NZ@76", "OM@77", "PA@78", "PE@79", "PH@80", "PK@81", "PL@82"
                                 , "PR@83", "PT@84", "PY@85", "QA@86", "RO@87", "RU@88", "SA@89", "SE@90", "SG@91"
                                 , "SI@92", "SK@93", "SV@95", "SY@96", "TH@97", "TN@98", "TR@99", "TT@100","TW@101"
                                 , "UA@102", "US@103", "UY@104", "UZ@105", "VE@106", "VN@107", "YE@108", "ZA@109"
                                 }},
        {"XConfig|user_language",{"en@1","ja@2","de@3","fr@4","es@5","it@6","ko@7","zh@8"
                                 ,"pt@9","pl@11","ru@12","sv@13","tr@14","nb@15","nl@16","zh@17"}},
        {"Vulkan|vulkan_debug_utils_messenger_severity",{"error@0","warning@1","info@2","verbose@3"}},

        {"Kernel|kernel_display_gamma_type",{"linear@0","sRGB(CRT)@1","BT.709(HDTV)@2",/*kernel_display_gamma_power@3*/}},
        {"Logging|log_level",{"error@0","warning@1","info@2","debug@3",}},
        /*
                                                  	#  0 = PAL-60 Component (SD)
                                                  	#  1 = Unused
                                                  	#  2 = PAL-60 SCART
                                                  	#  3 = 480p Component (HD)
                                                  	#  4 = HDMI+A
                                                  	#  5 = PAL-60 Composite/S-Video
                                                  	#  6 = VGA
                                                  	#  7 = TV PAL-60
                                                  	#  8 = HDMI (default)*/
        {"Video|avpack",{"PAL-60 Component (SD)@0", "Unused@1","PAL-60 SCART@2","480p Component (HD)@3","HDMI+A@4","PAL-60 Composite/S-Video@5","VGA@6","TV PAL-60@7","HDMI@8"}},
        /*#    1=NTSC
                                                  	#    2=NTSC-J
                                                  	#    3=PAL*/
        {"Video|video_standard",{ "NTSC@1","NTSC-J@2","PAL-60@3"}},
/*#    0=640x480
                                                  	#    1=640x576
                                                  	#    2=720x480
                                                  	#    3=720x576
                                                  	#    4=800x600
                                                  	#    5=848x480
                                                  	#    6=1024x768
                                                  	#    7=1152x864
                                                  	#    8=1280x720 (Default)
                                                  	#    9=1280x768
                                                  	#    10=1280x960
                                                  	#    11=1280x1024
                                                  	#    12=1360x768
                                                  	#    13=1440x900
                                                  	#    14=1680x1050
                                                  	#    15=1920x540
                                                  	#    16=1920x1080*/
        {"Video|internal_display_resolution",{ "640x480@0","640x576@1","720x480@2","720x576@3","800x600@4","848x480@5","1024x768@6","1152x864@7","1280x720@8"
                                               ,"1280x768@9","1280x960@10","1280x1024@11","1360x768@12","1440x900@13", "1680x1050@14","1920x540@15","1920x1080@16"}},
                                               /*Kernel = 1, Apu = 2, Cpu = 4.*/
        //{"Logging|log_file"}

};

using range=std::pair<int,int>;
static const std::pair<std::string,range> gen_seekbar[]={
        {"GPU|texture_cache_memory_limit_hard",{512,4096}},
        {"GPU|texture_cache_memory_limit_soft",{512,4096}},
        {"Memory|mmap_address_high",{2,63}},
        {"APU|apu_max_queued_frames",{4,64}},
        {"APU|xmp_default_volume",{0,100}},
        {"General|time_scalar",{1,8}},
        //{"Video|internal_display_resolution_x",{1,1920}},
        //{"Video|internal_display_resolution_y",{1,1080}},
};

#define SEEKBAR_PREF_TAG "xendroid.preference.SeekBarPreference"
#define CHECKBOX_PREF_TAG "xendroid.preference.CheckBoxPreference"
#define LIST_PREF_TAG "xendroid.preference.ListPreference"
#if 1

static jstring generate_config_xml(JNIEnv* env,jobject self,jstring toml_path){
    return env->NewStringUTF("out.str().c_str()");
}
#else
static jstring generate_config_xml(JNIEnv* env,jobject self,jstring toml_path){

    jboolean is_copy=false;
    const char* path=env->GetStringUTFChars(toml_path,&is_copy);

    std::shared_ptr<cpptoml::table> toml=cpptoml::parse_file(path);
    env->ReleaseStringUTFChars(toml_path,path);

    std::ostringstream out;
    out<<R"(
<?xml version="1.0" encoding="utf-8"?>
<PreferenceScreen
    xmlns:android="http://schemas.android.com/apk/res/android"
    xmlns:app="http://schemas.android.com/apk/res-auto">
    )";

    for(auto table_iter=toml->begin() ;table_iter!=toml->end();table_iter++){
        const std::string& table_name=table_iter->first;
        if(std::find(std::begin(gen_skips),std::end(gen_skips),table_name)!=std::end(gen_skips))
            continue;
        std::string table_name_l=table_name; std::transform(table_name_l.begin(),table_name_l.end(),table_name_l.begin(),::tolower);
        std::shared_ptr<cpptoml::table> table=table_iter->second->as_table();
        out<<"<PreferenceScreen app:title=\"@string/es_"<<table_name_l<<"\" \n";
        out<<"app:key=\""<<table_name<<"\" >\n";

        for(auto iter=table->begin();iter!=table->end();iter++){
            const std::string& key_name=iter->first;
            const std::string find_key=table_name+"|"+key_name;
            if(std::find(std::begin(gen_skips),std::end(gen_skips),find_key)!=std::end(gen_skips))
                continue;

            {
                auto find_iter=std::begin(gen_list);
                find_iter=std::find_if(find_iter,std::end(gen_list),[&find_key](const std::pair<std::string,entries>& entry){
                    return entry.first==find_key;
                });
                if(find_iter!=std::end(gen_list)){
                    out<<"<" LIST_PREF_TAG " app:title=\"@string/es_"<<table_name_l<<"_"<<key_name<<"\" \n";
                    if(std::find(std::begin(find_iter->second[0]),std::end(find_iter->second[0]),'@')!=std::end(find_iter->second[0])){
                        out<<"app:entryValues=\"@array/es_arr_v_"<<table_name_l<<"_"<<key_name<<"\" \n";
                    }
                    else{
                        out<<"app:entryValues=\"@array/es_arr_"<<table_name_l<<"_"<<key_name<<"\" \n";
                    }
                    out<<"app:entries=\"@array/es_arr_"<<table_name_l<<"_"<<key_name<<"\" \n";
                    out<<"app:key=\""<<table_name<<"|"<<key_name<<"\" />\n";
                    continue;
                }
            }

            {
                auto find_iter=std::begin(gen_seekbar);
                find_iter=std::find_if(find_iter,std::end(gen_seekbar),[&find_key](const std::pair<std::string,range>& entry){
                    return entry.first==find_key;
                });
                if(find_iter!=std::end(gen_seekbar)){
                    out<<"<" SEEKBAR_PREF_TAG " app:title=\"@string/es_"<<table_name_l<<"_"<<key_name<<"\" \n";
                    out<<"app:min=\""<<find_iter->second.first<<"\"\n";
                    out<<"android:max=\""<<find_iter->second.second<<"\"\n";
                    out<<"app:showSeekBarValue=\"true\"\n";
                    out<<"app:key=\""<<table_name<<"|"<<key_name<<"\" />\n";
                    continue;
                }
            }

            if(const auto val=table->get_as<bool>(key_name);val){
                std::string val_str=*val?"true":"false";
                out<<"<" CHECKBOX_PREF_TAG " app:title=\"@string/es_"<<table_name_l<<"_"<<key_name<<"\" \n";
                out<<"app:key=\""<<table_name<<"|"<<key_name<<"\" />\n";
            }
            /*else if(const auto val=table->get_as<int>(key_name);val){
                out<<"<" SEEKBAR_PREF_TAG " app:title=\"@string/es_"<<table_name_l<<"_"<<key_name<<"\" \n";
                out<<"app:showSeekBarValue=\"true\"\n";
                out<<"app:key=\""<<table_name<<"|"<<key_name<<"\" />\n";
            }*/
            else if(const auto val=table->get_as<double>(key_name);val){
                //FIXME
                out<<"<PreferenceScreen app:title=\"@string/es_"<<table_name_l<<"_"<<key_name<<"\" \n";
                out<<"app:key=\""<<table_name<<"|"<<key_name<<"\" />\n";
            }
            else if(const auto val=table->get_as<std::string>(key_name);val){
                //FIXME
                out<<"<PreferenceScreen app:title=\"@string/es_"<<table_name_l<<"_"<<key_name<<"\" \n";
                out<<"app:key=\""<<table_name<<"|"<<key_name<<"\" />\n";
            }
        }

        out<<"</PreferenceScreen>\n";
    }

    out<<"</PreferenceScreen>\n";

    //JAVA const String[]
    out<<"\n\n\n\n";

    out<<"final String[] BOOL_KEYS={\n";
    for(auto table_iter=toml->begin() ;table_iter!=toml->end();table_iter++){
        const std::string& table_name=table_iter->first;
        std::shared_ptr<cpptoml::table> table=table_iter->second->as_table();
        if(std::find(std::begin(gen_skips),std::end(gen_skips),table_name)!=std::end(gen_skips))
            continue;
        for(auto iter=table->begin();iter!=table->end();iter++){
            const std::string& key_name=iter->first;
            const std::string find_key=table_name+"|"+key_name;
            if(std::find(std::begin(gen_skips),std::end(gen_skips),find_key)!=std::end(gen_skips))
                continue;
                if(const auto val=table->get_as<bool>(key_name);val){
                    out<<"\""<<table_name<<"|"<<key_name<<"\",\n";
                }
        }
    }
    out<<"};\n";

    out<<"final String[] INT_KEYS={\n";
    for(auto table_iter=toml->begin() ;table_iter!=toml->end();table_iter++){
        const std::string& table_name=table_iter->first;
        std::shared_ptr<cpptoml::table> table=table_iter->second->as_table();
        if(std::find(std::begin(gen_skips),std::end(gen_skips),table_name)!=std::end(gen_skips))
            continue;
        for(auto iter=table->begin();iter!=table->end();iter++){
            const std::string& key_name=iter->first;
            const std::string find_key=table_name+"|"+key_name;
            if(std::find(std::begin(gen_skips),std::end(gen_skips),find_key)!=std::end(gen_skips))
                continue;
            {
                auto find_iter=std::begin(gen_seekbar);
                find_iter=std::find_if(find_iter,std::end(gen_seekbar),[&find_key](const std::pair<std::string,range>& entry){
                    return entry.first==find_key;
                });
                if(find_iter!=std::end(gen_seekbar)){
                    out<<"\""<<table_name<<"|"<<key_name<<"\",\n";
                }
            }

        }
    }
    out<<"};\n";
    out<<"final String[] STRING_ARR_KEYS={\n";
    for(auto table_iter=toml->begin() ;table_iter!=toml->end();table_iter++){
        const std::string& table_name=table_iter->first;
        std::shared_ptr<cpptoml::table> table=table_iter->second->as_table();
        if(std::find(std::begin(gen_skips),std::end(gen_skips),table_name)!=std::end(gen_skips))
            continue;
            for(auto iter=table->begin();iter!=table->end();iter++){
                const std::string& key_name=iter->first;
                const std::string find_key=table_name+"|"+key_name;
                if(std::find(std::begin(gen_skips),std::end(gen_skips),find_key)!=std::end(gen_skips))
                    continue;
                {
                    auto find_iter=std::begin(gen_list);
                    find_iter=std::find_if(find_iter,std::end(gen_list),[&find_key](const std::pair<std::string,entries>& entry){
                        return entry.first==find_key;
                    });
                    if(find_iter!=std::end(gen_list)){
                        out<<"\""<<table_name<<"|"<<key_name<<"\",\n";
                    }
                }
            }
    }
    out<<"};\n";

#if 0
    //STRING XML
    out<<"\n\n\n\n";

    auto convert_to_name=[](const std::string& key){
        std::string result=key;
        replace(result.begin(),result.end(),'_',' ');
        result[0]=toupper(result[0]);
        for(int i=1;i<result.size();i++){
            if(result[i]==' '){
                if(i+1<result.size())
                    result[i+1]=toupper(result[i+1]);
            }
        }
        return result;
    };

    for(auto table_iter=toml->begin() ;table_iter!=toml->end();table_iter++){
        const std::string& table_name=table_iter->first;
        std::string table_name_l=table_name;
        std::transform(table_name_l.begin(),table_name_l.end(),table_name_l.begin(),::tolower);
        out<<"<string name=\"es_"<<table_name_l<<"\">"<<table_name<<"</string>\n";

        std::shared_ptr<cpptoml::table> table=table_iter->second->as_table();
        for(auto iter=table->begin();iter!=table->end();iter++){
            const std::string& key_name=iter->first;
            out<<"<string name=\"es_"<<table_name_l<<"_"<<key_name<<"\">"<<convert_to_name(key_name)<<"</string>\n";
        }
    }

#endif
#if 0
    //STRING ARRAY XML
    out<<"\n\n\n\n";

    for(auto table_iter=toml->begin() ;table_iter!=toml->end();table_iter++){
        const std::string& table_name=table_iter->first;
        std::string table_name_l=table_name;
        std::transform(table_name_l.begin(),table_name_l.end(),table_name_l.begin(),::tolower);

        std::shared_ptr<cpptoml::table> table=table_iter->second->as_table();
        for(auto iter=table->begin();iter!=table->end();iter++){
            const std::string& key_name=iter->first;
            auto find_iter=std::begin(gen_list);
            find_iter=std::find_if(find_iter,std::end(gen_list),[&table_name,&key_name](const std::pair<std::string,entries>& entry){
                return entry.first==table_name+"|"+key_name;
            });
            if(find_iter!=std::end(gen_list)){
                auto list=find_iter->second;
                if(std::find(std::begin(list[0]),std::end(list[0]),'@')!=std::end(list[0])){
                    out<<"<string-array name=\"es_arr_v_"<<table_name_l<<"_"<<key_name<<"\">\n";
                    for(auto entry:list){
                        int pos=entry.find("@");
                        std::string entry_str=entry.substr(pos+1);
                        out<<"<item>"<<entry_str<<"</item>\n";
                    }
                    out<<"</string-array>\n";
                    out<<"<string-array name=\"es_arr_"<<table_name_l<<"_"<<key_name<<"\">\n";
                    for(auto entry:list){
                        int pos=entry.find("@");
                        std::string entry_str=entry.substr(0,pos);
                        out<<"<item>"<<entry_str<<"</item>\n";
                    }
                    out<<"</string-array>\n";
                }
                else{
                    out<<"<string-array name=\"es_arr_"<<table_name_l<<"_"<<key_name<<"\">\n";
                    for(auto entry:list){
                        out<<"<item>"<<entry<<"</item>\n";
                    }
                    out<<"</string-array>\n";
                }
            }
        }
    }
#endif
    return env->NewStringUTF(out.str().c_str());
}
#endif
#undef SEEKBAR_PREF_TAG
#undef CHECKBOX_PREF_TAG
#undef LIST_PREF_TAG

//public  native void setup_uri_info_list_file(String path);
static void j_setup_uri_info_list_file(JNIEnv* env,jobject self,jstring jpath ){
    const char* path = env->GetStringUTFChars(jpath,NULL);
    g_uri_info_list_file_path=path;
    env->ReleaseStringUTFChars(jpath,path);
}

// Toggled by the "Display|show_debug_overlay" cvar (defined in presenter.cc).
DECLARE_bool(show_debug_overlay);
DECLARE_bool(show_touch_overlay);

// Returns the formatted overlay text, or null when the overlay is disabled so
// the Java side can simply hide the view. Polled (~4 Hz) from the UI thread;
// reads lock-free atomics published by the GPU command-processor thread.
static jstring j_debug_overlay_text(JNIEnv* env, jobject thiz) {
    if (!cvars::show_debug_overlay) {
        return nullptr;
    }
    float instant_ms = 0.f, avg_ms = 0.f, fps = 0.f;
    xe::GetFrameStats(instant_ms, avg_ms, fps);
    uint32_t compiling = xe::shader_compiles_in_flight_count();

    char buf[256];
    int n = std::snprintf(buf, sizeof(buf), "FPS %.0f\n%.1f ms (avg %.1f ms)",
                          fps, instant_ms, avg_ms);
    if (compiling > 0 && n > 0 && n < (int)sizeof(buf)) {
        std::snprintf(buf + n, sizeof(buf) - n, "\ncompiling %u", compiling);
    }
    return env->NewStringUTF(buf);
}

// Last presented guest-frame interval in ms (the raw present-to-present delta,
// NOT the 120-frame average). 0 before the first present, right after a pause and
// once a second passes without a guest frame (frame_stats.h).
// Backed by the same lock-free atomic RecordGuestPresent() publishes; safe from
// any thread. Independent of the show_debug_overlay cvar (the Compose overlay
// owns its own visibility), unlike debug_overlay_text().
static jdouble j_last_frame_time_ms(JNIEnv* env, jobject thiz) {
    float instant_ms = 0.f, avg_ms = 0.f, fps = 0.f;
    xe::GetFrameStats(instant_ms, avg_ms, fps);
    return (jdouble)instant_ms;
}

// INSTANT fps = 1000/last-frame-ms (derived from frame_instant_ms), distinct from
// the smoothed average fps that debug_overlay_text() / frame_fps report. Returns 0
// when no valid frame has been timed yet (instant_ms <= 0).
static jdouble j_instant_fps(JNIEnv* env, jobject thiz) {
    float instant_ms = 0.f, avg_ms = 0.f, fps = 0.f;
    xe::GetFrameStats(instant_ms, avg_ms, fps);
    return instant_ms > 0.f ? (jdouble)(1000.0 / (double)instant_ms) : (jdouble)0.0;
}

// RenderDoc-style average fps over a ~1s window; 0 after a second without a guest frame.
static jdouble j_average_fps(JNIEnv* env, jobject thiz) {
    float instant_ms = 0.f, avg_ms = 0.f, fps = 0.f;
    xe::GetFrameStats(instant_ms, avg_ms, fps);
    return (jdouble)fps;
}

// Number of Vulkan present submissions accepted in this process, including UI-only
// repaints. A successful vkQueuePresentKHR is NOT proof of display scanout.
static jlong j_host_present_submission_count(JNIEnv* env, jobject thiz) {
    return static_cast<jlong>(xe::GetHostPresentSubmissionCount());
}

static void j_set_presentation_mode(JNIEnv* env, jobject thiz, jint mode) {
    if (mode >= -1 && mode <= 3) xe::ui::RuntimePresentation().display_mode = mode;
}
static void j_set_scaling_effect(JNIEnv* env, jobject thiz, jint effect) {
    if (effect >= -1 && effect <= 6) xe::ui::RuntimePresentation().scaling_effect = effect;
}
// The in-game menu's Image options (negative: the Settings value), from the next frame.
static void j_set_image_tuning(JNIEnv* env, jobject thiz, jint antialiasing, jfloat cas_sharpness,
                               jfloat fsr_sharpness_reduction, jint dither) {
    auto& runtime = xe::ui::RuntimePresentation();
    runtime.antialiasing = antialiasing >= 0 && antialiasing <= 2 ? int(antialiasing) : -1;
    runtime.cas_sharpness = cas_sharpness >= 0.0f ? std::min(float(cas_sharpness), 1.0f) : -1.0f;
    runtime.fsr_sharpness_reduction = fsr_sharpness_reduction >= 0.0f ? std::min(float(fsr_sharpness_reduction), 2.0f) : -1.0f;
    runtime.dither = dither >= 0 ? (dither != 0 ? 1 : 0) : -1;
}
static void j_set_color_filter(JNIEnv* env, jobject thiz, jint mode) {
    auto& runtime = xe::ui::RuntimePresentation();
    runtime.color_filter_error = 0; runtime.color_filter = std::clamp(int(mode), 0, 4);
}
static jstring j_active_gpu_label(JNIEnv* env, jobject thiz) {
    auto& runtime = xe::ui::RuntimePresentation();
    std::lock_guard<std::mutex> lock(runtime.configuration_mutex);
    return env->NewStringUTF(runtime.gpu_label.c_str());
}
// Cumulative per-frame guest frame-time counts (1 ms buckets, last = longer); the
// caller takes deltas between snapshots.
static jlongArray j_guest_frame_time_histogram(JNIEnv* env, jobject thiz) {
    constexpr jsize kCount = jsize(xe::kFrameTimeBuckets);
    jlong values[kCount];
    const auto* buckets = xe::GuestFrameTimeHistogram();
    for (jsize i = 0; i < kCount; ++i) values[i] = jlong(buckets[i].load(std::memory_order_relaxed));
    auto array = env->NewLongArray(kCount);
    if (array) env->SetLongArrayRegion(array, 0, kCount, values);
    return array;
}
// Player slots P2-P4 (P1 stays on key_event): input of a controller assigned to a slot.
static void j_key_event_slot(JNIEnv* env, jobject thiz, jint slot, jint key_code, jboolean pressed, jint value) {
    ae::key_event_slot(slot, key_code, pressed, value);
}
// A controller took (or left) a slot; the guest sees the pad connect or disconnect.
static void j_set_slot_connected(JNIEnv* env, jobject thiz, jint slot, jboolean connected, jstring name) {
    std::string label;
    if (name) {
        if (const char* chars = env->GetStringUTFChars(name, nullptr)) {
            label = chars;
            env->ReleaseStringUTFChars(name, chars);
        }
    }
    ae::set_slot_connected(slot, connected, label);
}
// Guest rumble per slot P1..P4: left motor << 16 | right motor (0..65535 each).
static jlongArray j_rumble_state(JNIEnv* env, jobject thiz) {
    const jlong values[] = {jlong(ae::slot_rumble(0)), jlong(ae::slot_rumble(1)),
                            jlong(ae::slot_rumble(2)), jlong(ae::slot_rumble(3))};
    auto array = env->NewLongArray(4);
    if (array) env->SetLongArrayRegion(array, 0, 4, values);
    return array;
}
// {backend (0 none yet, 1 AAudio, 2 OpenSL ES), blocks played, blocks concealed
// because the emulator was late, device xruns} since the process started.
static jlongArray j_audio_run_stats(JNIEnv* env, jobject thiz) {
    auto& stats = ae::RunStats();
    const jlong values[] = {
        jlong(stats.backend.load(std::memory_order_relaxed)),
        jlong(stats.blocks.load(std::memory_order_relaxed)),
        jlong(stats.concealed.load(std::memory_order_relaxed)),
        jlong(stats.device_xruns.load(std::memory_order_relaxed))};
    auto array = env->NewLongArray(4);
    if (array) env->SetLongArrayRegion(array, 0, 4, values);
    return array;
}
// Where a fatal error's message goes before the abort (see xe_fatal_report.h).
static void j_set_fatal_report_path(JNIEnv* env, jobject thiz, jstring path) {
    if (!path) {
        xe::SetFatalReportPath({});
        return;
    }
    const char* chars = env->GetStringUTFChars(path, nullptr);
    if (!chars) return;
    xe::SetFatalReportPath(chars);
    env->ReleaseStringUTFChars(path, chars);
}
// {pipeline creations so far, nanoseconds spent creating them, creations in flight}.
static jlongArray j_shader_compile_stats(JNIEnv* env, jobject thiz) {
    const jlong values[] = {
        jlong(xe::shader_compiles_total().load(std::memory_order_relaxed)),
        jlong(xe::shader_compile_ns_total().load(std::memory_order_relaxed)),
        jlong(xe::shader_compiles_in_flight_count())};
    auto array = env->NewLongArray(3);
    if (array) env->SetLongArrayRegion(array, 0, 3, values);
    return array;
}
// "key=value;..." identity of the Vulkan driver in use; empty before the presenter starts.
static jstring j_active_driver_identity(JNIEnv* env, jobject thiz) {
    auto& runtime = xe::ui::RuntimePresentation();
    std::lock_guard<std::mutex> lock(runtime.configuration_mutex);
    return env->NewStringUTF(runtime.driver_identity.c_str());
}
static jlongArray j_presenter_work(JNIEnv* env, jobject thiz) {
    const auto& runtime = xe::ui::RuntimePresentation();
    const jlong values[] = {runtime.presenter_tid.load(), runtime.presenter_work_ns.load(),
        static_cast<jlong>(runtime.presenter_work_sequence.load(std::memory_order_acquire)),
        runtime.presenter_adpf_state.load(std::memory_order_relaxed)};
    auto array = env->NewLongArray(4);
    if (array) env->SetLongArrayRegion(array, 0, 4, values);
    return array;
}
static void j_set_presenter_adpf_target(JNIEnv* env, jobject thiz, jlong target_ns) {
    auto& runtime = xe::ui::RuntimePresentation();
    const int64_t clamped = target_ns > 0 ? int64_t(target_ns) : 0;
    runtime.presenter_adpf_target_ns.store(clamped, std::memory_order_relaxed);
    void (*sync)(int64_t) = nullptr;
    {
        std::lock_guard<std::mutex> lock(runtime.configuration_mutex);
        sync = runtime.presenter_adpf_sync;
    }
    if (sync) sync(clamped);
}
DECLARE_bool(vulkan_auto_vrs_headroom);
static void j_set_system_headroom(JNIEnv* env, jobject thiz, jfloat cpu_headroom, jfloat gpu_headroom) {
    bool enabled = cvars::vulkan_auto_vrs_headroom;
#if defined(__ANDROID__)
    char prop[PROP_VALUE_MAX] = {};
    if (__system_property_get("debug.xendroid.auto_vrs_headroom", prop) > 0) {
        xe::ui::vulkan::ParseStrictBoolProperty(prop, enabled);
    }
#endif
    xe::SetAndroidComputeHeadroomEnabled(enabled);
    xe::SetAndroidComputeHeadroom(static_cast<float>(cpu_headroom),
                                  static_cast<float>(gpu_headroom),
                                  xe::AndroidThermalMonotonicMs());
}
static void j_trim_memory(JNIEnv* env, jobject thiz, jint level) {
    xe::gpu::TextureCache::RequestAndroidMemoryTrim(static_cast<int>(level));
}
// The diagnostic build's "Capture frame" (ae::request_frame_trace).
static jboolean j_frame_trace_available(JNIEnv* env, jobject thiz) { return ae::frame_trace_available(); }
static jboolean j_request_frame_trace(JNIEnv* env, jobject thiz) { return ae::request_frame_trace(); }
// The in-game menu's GPU options (gpu_live_options.h), from the command
// processor's next frame.
static void j_set_live_option(JNIEnv* env, jobject thiz, jint option, jint value) {
    if (option >= 0 && option < jint(xe::gpu::LiveOption::kCount)) {
        xe::gpu::LiveOptionValue(xe::gpu::LiveOption(option)).store(int32_t(value), std::memory_order_relaxed);
    }
}
static void j_set_audio_volume(JNIEnv* env, jobject thiz, jint percent) {
    ae::SetSessionVolume(percent);
}
static jint j_audio_volume(JNIEnv* env, jobject thiz) { return ae::EffectiveVolume(); }
static void j_set_frame_generation(JNIEnv* env, jobject thiz, jboolean enabled, jint preset, jfloat hz) {
    if (enabled) xe::ui::vulkan::RequestZeroFGMode(0);
    auto& runtime = xe::ui::RuntimePresentation();
    runtime.frame_generation_engine = 0;
    runtime.frame_generation_multiplier = 2;
    runtime.display_hz = std::clamp(float(hz), 24.0f, 360.0f);
    runtime.frame_generation_preset = std::clamp(int(preset), 0, 2);
    runtime.frame_generation_error = 0;
    runtime.generation_gpu_ms = -1.0;
    runtime.configuration_epoch.fetch_add(1);
    runtime.frame_generation_state = enabled ? int(xe::ui::FrameGenerationState::kWarmingUp) : 0;
    runtime.frame_generation_requested = enabled;
    ae::RequestPresentationRefresh();
    XELOGI("Frame generation: Win-FG {} from the app, preset {}, display {:.1f} Hz", enabled ? "requested" : "off",
           runtime.frame_generation_preset.load(), runtime.display_hz.load());
}
// A request only: the presenter owns draining the previous mode and rebuilding it.
static void j_set_zerofg_mode(JNIEnv* env, jobject thiz, jint mode) {
    const uint32_t requested = uint32_t(std::clamp(int(mode), 0, 2));
    if (requested != 0) {
        auto& runtime = xe::ui::RuntimePresentation();
        runtime.frame_generation_requested = false;
        runtime.frame_generation_state = 0;
        runtime.frame_generation_error = 0;
        runtime.generation_gpu_ms = -1.0;
        runtime.configuration_epoch.fetch_add(1);
    }
    xe::ui::vulkan::RequestZeroFGMode(requested);
    ae::RequestPresentationRefresh();
    XELOGI("ZeroFG: mode {} requested from the app", requested);
}

// MFG: the multiplier ceiling (2, 3 or 4). The presenter reads it at its next reanchor (zerofg_independent_presenter, MfgNForPeriod).
static void j_set_zerofg_multiplier(JNIEnv* env, jobject thiz, jint n) {
    cvars::zerofg_multiplier = uint32_t(std::clamp(int(n), 2, 4));
    XELOGI("ZeroFG: multiplier x{} requested from the app", cvars::zerofg_multiplier);
}

static jint j_zerofg_multiplier(JNIEnv* env, jobject thiz) {
    return jint(cvars::zerofg_multiplier);
}


static jint j_zerofg_mode(JNIEnv* env, jobject thiz) {
    return jint(xe::ui::vulkan::RequestedZeroFGMode());
}

static jboolean j_zerofg_main_surface_active(JNIEnv* env, jobject thiz) {
    return xe::IsZeroFGMainSurfaceActive() ? JNI_TRUE : JNI_FALSE;
}

static jdouble j_output_fps(JNIEnv* env, jobject thiz) {
    const float fps = xe::GetOutputFps();
    if (xe::IsZeroFGMainSurfaceActive()) {
        // Compare the exact JNI result with the presenter's existing summary.
        // A single atomic claim bounds diagnostics across all polling callers.
        static std::atomic<uint64_t> next_log_ns{0};
        const uint64_t now_ns = xe::internal::FrameTelemetryNowNs();
        uint64_t next = next_log_ns.load(std::memory_order_relaxed);
        if (now_ns >= next && next_log_ns.compare_exchange_strong(
                next, now_ns + 5000000000ull, std::memory_order_relaxed)) {
            const uint64_t reset_generation = xe::internal::frame_telemetry_reset_generation().load(
                std::memory_order_acquire);
            const auto& ring = xe::internal::final_output_telemetry_ring();
            const uint64_t sequence = ring.sequence.load(std::memory_order_acquire);
            uint64_t newest_sequence = 0, newest_generation = 0, newest_timestamp_ns = 0;
            bool newest_consistent = false;
            if (sequence) {
                const auto& slot = ring.slots[(sequence - 1) % xe::internal::kFrameTelemetrySampleCapacity];
                newest_sequence = slot.sequence.load(std::memory_order_acquire);
                newest_generation = slot.generation.load(std::memory_order_relaxed);
                newest_timestamp_ns = slot.timestamp_ns.load(std::memory_order_relaxed);
                newest_consistent = newest_sequence != 0 && newest_sequence == sequence &&
                    slot.sequence.load(std::memory_order_acquire) == newest_sequence;
            }
            XELOGI(
                "ZeroFGOutputTelemetry observer=JNI fps={:.2f} reset_generation={} sequence={} "
                "newest_sequence={} newest_generation={} newest_timestamp_ns={} newest_age_us={} "
                "newest_future={} newest_consistent={}",
                fps, reset_generation, sequence, newest_sequence, newest_generation, newest_timestamp_ns,
                newest_timestamp_ns && now_ns >= newest_timestamp_ns ? (now_ns - newest_timestamp_ns) / 1000 : 0,
                newest_timestamp_ns > now_ns, newest_consistent);
        }
    }
    return jdouble(fps);
}

static jlongArray j_presentation_state(JNIEnv* env, jobject thiz) {
    const auto& runtime = xe::ui::RuntimePresentation();
    jlong values[] = {runtime.display_mode.load(), runtime.frame_generation_requested.load() ? 1 : 0,
        runtime.frame_generation_state.load(), runtime.frame_generation_error.load(),
        static_cast<jlong>(runtime.generated_submissions.load()),
        static_cast<jlong>(runtime.generation_gpu_ms.load() * 1000000.0),
        static_cast<jlong>(runtime.dropped_guest_notifications.load()),
        static_cast<jlong>(runtime.display_hz.load() * 1000.0), runtime.frame_generation_engine.load(),
        runtime.color_filter.load(), runtime.color_filter_error.load(), runtime.frame_generation_multiplier.load(),
        static_cast<jlong>(runtime.late_synthetic_skips.load()),
        static_cast<jlong>(runtime.synthetic_slots.load())};
    constexpr jsize kCount = jsize(sizeof(values) / sizeof(values[0]));
    auto array = env->NewLongArray(kCount);
    if (array) env->SetLongArrayRegion(array, 0, kCount, values);
    return array;
}

// F08: GPU time per measured frame-generation pass, 0.25 ms buckets (the last one is
// 16 ms and more), then the passes that could not be timed. Cumulative per process.
static jlongArray j_frame_generation_gpu_histogram(JNIEnv* env, jobject thiz) {
    const auto& runtime = xe::ui::RuntimePresentation();
    constexpr jsize kCount = jsize(xe::ui::kGenerationGpuBuckets) + 1;
    jlong values[kCount];
    for (size_t i = 0; i < xe::ui::kGenerationGpuBuckets; ++i) {
        values[i] = jlong(runtime.generation_gpu_histogram[i].load(std::memory_order_relaxed));
    }
    values[kCount - 1] = jlong(runtime.generation_gpu_unavailable.load(std::memory_order_relaxed));
    auto array = env->NewLongArray(kCount);
    if (array) env->SetLongArrayRegion(array, 0, kCount, values);
    return array;
}

static jstring j_active_title_id(JNIEnv* env, jobject thiz) {
    const uint32_t id = ae::active_title_id();
    if (!id) return nullptr;
    char text[9];
    std::snprintf(text, sizeof(text), "%08X", id);
    return env->NewStringUTF(text);
}

// L10: the active title's module hashes as its patches were matched (main executable
// first); empty before a title loads.
static jlongArray j_module_hashes(JNIEnv* env, jobject thiz) {
    const std::vector<uint64_t> hashes = ae::module_hashes();
    auto array = env->NewLongArray(jsize(hashes.size()));
    if (array && !hashes.empty()) {
        const std::vector<jlong> values(hashes.begin(), hashes.end());
        env->SetLongArrayRegion(array, 0, jsize(values.size()), values.data());
    }
    return array;
}

// C06: the settings away from the core's defaults as this run booted (game config
// applied; no profiles, storage or paths), one line each; empty before boot.
static jobjectArray j_changed_settings(JNIEnv* env, jobject thiz) {
    const std::vector<std::string> lines = xendroid::BootSettings();
    jclass string_class = env->FindClass("java/lang/String");
    if (!string_class) return nullptr;
    jobjectArray array = env->NewObjectArray(jsize(lines.size()), string_class, nullptr);
    if (!array) return nullptr;
    for (size_t i = 0; i < lines.size(); ++i) {
        jstring line = env->NewStringUTF(lines[i].c_str());
        if (!line) return nullptr;
        env->SetObjectArrayElement(array, jsize(i), line);
        env->DeleteLocalRef(line);
    }
    return array;
}

static jint j_build_lsfg_cache(JNIEnv* env, jobject thiz, jstring dll, jstring cache) {
    if (!dll || !cache) return int(lsfg::DllStatus::UnreadableFile);
    const char* dll_chars = env->GetStringUTFChars(dll, nullptr);
    const char* cache_chars = env->GetStringUTFChars(cache, nullptr);
    if (!dll_chars || !cache_chars) {
        if (dll_chars) env->ReleaseStringUTFChars(dll, dll_chars);
        if (cache_chars) env->ReleaseStringUTFChars(cache, cache_chars);
        return int(lsfg::DllStatus::UnreadableFile);
    }
    const std::string dll_path(dll_chars), cache_path(cache_chars);
    env->ReleaseStringUTFChars(dll, dll_chars); env->ReleaseStringUTFChars(cache, cache_chars);
    return int(lsfg::buildCache(dll_path, cache_path, true));
}
static void j_set_lsfg(JNIEnv* env, jobject thiz, jboolean enabled, jstring cache, jfloat hz, jint multiplier) {
    if (!cache) return;
    const char* chars = env->GetStringUTFChars(cache, nullptr);
    if (!chars) return;
    auto& runtime = xe::ui::RuntimePresentation();
    {
        std::lock_guard<std::mutex> lock(runtime.configuration_mutex);
        runtime.lsfg_cache = chars;
    }
    env->ReleaseStringUTFChars(cache, chars);
    if (enabled) xe::ui::vulkan::RequestZeroFGMode(0);
    runtime.frame_generation_requested = false;
    runtime.frame_generation_engine = 1;
    runtime.frame_generation_multiplier = std::clamp(int(multiplier), 2, 4);
    runtime.display_hz = std::clamp(float(hz), 24.0f, 360.0f);
    runtime.frame_generation_state = enabled ? int(xe::ui::FrameGenerationState::kWarmingUp) : 0;
    runtime.frame_generation_error = 0;
    runtime.generation_gpu_ms = -1.0;
    runtime.configuration_epoch.fetch_add(1);
    runtime.frame_generation_requested = enabled;
    ae::RequestPresentationRefresh();
    XELOGI("Frame generation: LSFG {} from the app, {}x, display {:.1f} Hz", enabled ? "requested" : "off",
           runtime.frame_generation_multiplier.load(), runtime.display_hz.load());
}

// EFFECTIVE Display|show_debug_overlay, i.e. the live cvar AFTER any per-game config
// overlay. xenia's LoadGameConfig applies a game-specific override into this cvar
// during module load (on the detached boot thread), so the Compose overlay gate must
// POLL this post-boot instead of reading the global TOML file once at onCreate --
// otherwise a game-specific override (global off, per-game on) is never seen. Cheap
// read-only bool; safe from any thread.
static jboolean j_show_debug_overlay_enabled(JNIEnv* env, jobject thiz) {
    return cvars::show_debug_overlay ? JNI_TRUE : JNI_FALSE;
}

// EFFECTIVE HID|show_touch_overlay, polled like show_debug_overlay above so a per-game
// override applied during module load is seen after boot.
static jboolean j_show_touch_overlay_enabled(JNIEnv* env, jobject thiz) {
    return cvars::show_touch_overlay ? JNI_TRUE : JNI_FALSE;
}

// Flips the live cvar so the pause-menu toggle takes effect on the next poll; the caller
// persists it to the config separately.
static void j_set_show_touch_overlay(JNIEnv* env, jobject thiz, jboolean value) {
    cvars::show_touch_overlay = value == JNI_TRUE;
}
//public native int compressIsoToZar(String isoPath,String outZarPath);
// Mount the ISO at isoPath (a real host path == game.launchUri), walk its
// filesystem and pack it into a VERIFIED .zar at outZarPath (a real host path,
// e.g. app cache/files dir). Returns X_STATUS (0 == success). The archive is
// only declared good after it re-opens and matches the source disc walk
// (file-count + total bytes); on any failure the partial .zar is removed and a
// non-zero status is returned, so the Kotlin SAFE-replace path keeps the ISO.
// Blocking VFS walk + zstd compression + verify -- the Kotlin caller MUST
// dispatch this off the main thread (Dispatchers.IO).
#if XE_PLATFORM_xendroid
// Live ISO->.zar compress progress (file-static so the progress getter can read it
// while j_compressIsoToZar blocks on another thread). Bytes packed / total bytes.
static std::atomic<uint64_t> g_zar_progress_done{0};
static std::atomic<uint64_t> g_zar_progress_total{0};
#endif

// Fraction 0..1 of the in-flight ISO->.zar compression (0 if none / not started).
static jfloat j_compressProgress(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    const uint64_t total = g_zar_progress_total.load();
    if (!total) return 0.0f;
    return (jfloat)((double)g_zar_progress_done.load() / (double)total);
#else
    return 0.0f;
#endif
}

static jint j_compressIsoToZar(JNIEnv* env, jobject self, jstring isoPath,
                               jstring outZarPath) {
#if XE_PLATFORM_xendroid
    using namespace xe;  // X_STATUS (xbox.h) so the X_STATUS_* macros resolve.
    if (!isoPath || !outZarPath) return (jint)X_STATUS_INVALID_PARAMETER;

    const char* ip = env->GetStringUTFChars(isoPath, nullptr);
    const char* op = env->GetStringUTFChars(outZarPath, nullptr);
    std::filesystem::path in = std::filesystem::u8path(ip);
    std::filesystem::path out = std::filesystem::u8path(op);
    env->ReleaseStringUTFChars(isoPath, ip);
    env->ReleaseStringUTFChars(outZarPath, op);

    // Multi-format VFS mount for .zar compression:
    // 1) Extracted .xex folder (directory path, path to default.xex, or SAF tree)
    // 2) GOD / SVOD / STFS container (XContentContainerDevice)
    // 3) .iso / XISO disc image (DiscImageDevice via pread64)
    std::unique_ptr<xe::vfs::Device> dev;
    const std::string in_utf8 = xe::path_to_utf8(in);
    std::error_code in_ec;

    if (xe::vfs::saf::IsSafContentUri(in_utf8)) {
        if (xe::vfs::XContentContainerDevice::IsContainerFile(in)) {
            dev = xe::vfs::XContentContainerDevice::CreateContentDevice("\\Device\\Cdrom0", in);
            if (dev && !dev->Initialize()) dev.reset();
        }
        if (!dev) {
            auto iso_dev = std::make_unique<xe::vfs::DiscImageDevice>("\\Device\\Cdrom0", in);
            if (iso_dev->Initialize()) {
                dev = std::move(iso_dev);
            }
        }
        if (!dev) {
            std::string parent_doc_id;
            std::string leaf_name;
            const bool has_parent = xe::vfs::saf::DeriveSafParentDocumentId(
                    in_utf8, parent_doc_id, leaf_name);
            auto saf_dev = std::make_unique<xe::vfs::SafTreeDevice>(
                    "\\Device\\Cdrom0", in_utf8, has_parent ? parent_doc_id : std::string());
            if (saf_dev->Initialize()) {
                dev = std::move(saf_dev);
            }
        }
    } else if (std::filesystem::is_directory(in, in_ec)) {
        auto host_dev = std::make_unique<xe::vfs::HostPathDevice>("\\Device\\Cdrom0", in, true);
        if (host_dev->Initialize()) {
            dev = std::move(host_dev);
        }
    } else {
        if (xe::utf8::equal_case(xe::path_to_utf8(in.extension()), ".xex")) {
            auto host_dev = std::make_unique<xe::vfs::HostPathDevice>(
                    "\\Device\\Cdrom0", in.parent_path(), true);
            if (host_dev->Initialize()) {
                dev = std::move(host_dev);
            }
        } else if (xe::vfs::XContentContainerDevice::IsContainerFile(in)) {
            dev = xe::vfs::XContentContainerDevice::CreateContentDevice("\\Device\\Cdrom0", in);
            if (dev && !dev->Initialize()) dev.reset();
        } else {
            auto iso_dev = std::make_unique<xe::vfs::DiscImageDevice>("\\Device\\Cdrom0", in);
            if (iso_dev->Initialize()) {
                dev = std::move(iso_dev);
            }
        }
    }

    if (!dev) return (jint)X_STATUS_UNSUCCESSFUL;

    // Transient emulator: the zar ops touch no runtime state -- same pattern as
    // the metadata probes. It never boots a title.
    auto emulator = std::make_unique<xe::Emulator>("", "", "", "");
    g_zar_progress_total.store(0);
    g_zar_progress_done.store(0);
    xe::X_STATUS s = emulator->CompressDiscToZarchive(
            dev.get(), out, &g_zar_progress_done, &g_zar_progress_total);
    return (jint)s;
#else
    return (jint)X_STATUS_UNSUCCESSFUL;
#endif
}

#if XE_PLATFORM_xendroid
// Live standalone content-install progress (file-static so j_installProgress can
// read it while j_install_content blocks on another thread). Bytes / total.
static xe::vfs::ContentProgress g_content_progress;
#endif

// public native float installProgress();
// Fraction 0..1 of the in-flight content install (0 when none / not started).
static jfloat j_installProgress(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    const uint64_t total = g_content_progress.total.load();
    if (!total) return 0.0f;
    return (jfloat)((double)g_content_progress.current.load() / (double)total);
#else
    return 0.0f;
#endif
}

// public native int install_content(String srcPath, String contentRoot);
// Extract an STFS/SVOD package into contentRoot. The standalone helper places it
// by content type: profiles under their account XUID, everything else under XUID
// 0. Returns X_STATUS (0 == success). Blocking VFS walk -- off the main thread.
static jint j_install_content(JNIEnv* env, jobject self, jstring srcPath,
                              jstring contentRoot) {
#if XE_PLATFORM_xendroid
    using namespace xe;  // X_STATUS (xbox.h) so the X_STATUS_* macros resolve.
    if (!srcPath || !contentRoot) return (jint)X_STATUS_INVALID_PARAMETER;

    const char* sp = env->GetStringUTFChars(srcPath, nullptr);
    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    std::filesystem::path src = std::filesystem::u8path(sp);
    std::filesystem::path root = std::filesystem::u8path(cr);
    env->ReleaseStringUTFChars(srcPath, sp);
    env->ReleaseStringUTFChars(contentRoot, cr);

    g_content_progress.current.store(0);
    g_content_progress.total.store(0);
    xe::X_STATUS s = xe::vfs::InstallContentPackageStandalone(
            src, root, g_content_progress);
    return (jint)s;
#else
    return (jint)X_STATUS_UNSUCCESSFUL;
#endif
}

// public native Emulator.DiscContentItem[] list_disc_content(String discPath);
// Enumerate the installable packages a disc image carries under \content\ (the
// payload a mandatory-install title copies to the HDD). Off-main (disc walk).
static jobjectArray j_list_disc_content(JNIEnv* env, jobject self,
                                        jstring discPath) {
#if XE_PLATFORM_xendroid
    if (!discPath) return nullptr;
    const char* dp = env->GetStringUTFChars(discPath, nullptr);
    std::filesystem::path disc = std::filesystem::u8path(dp);
    env->ReleaseStringUTFChars(discPath, dp);

    std::vector<xe::vfs::DiscContentItem> items = xe::vfs::ListDiscContent(disc);

    jclass cls = env->FindClass("xendroid/compose/Emulator$DiscContentItem");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jfieldID fid_inner = env->GetFieldID(cls, "innerPath", "Ljava/lang/String;");
    jfieldID fid_name = env->GetFieldID(cls, "displayName", "Ljava/lang/String;");
    jfieldID fid_title = env->GetFieldID(cls, "titleId", "I");
    jfieldID fid_type = env->GetFieldID(cls, "contentType", "I");
    jfieldID fid_size = env->GetFieldID(cls, "size", "J");

    jobjectArray arr = env->NewObjectArray((jsize)items.size(), cls, nullptr);
    for (jsize i = 0; i < (jsize)items.size(); ++i) {
        jobject obj = env->NewObject(cls, ctor);
        env->SetObjectField(obj, fid_inner, env->NewStringUTF(items[i].inner_path.c_str()));
        env->SetObjectField(obj, fid_name, env->NewStringUTF(items[i].display_name.c_str()));
        env->SetIntField(obj, fid_title, (jint)items[i].title_id);
        env->SetIntField(obj, fid_type, (jint)items[i].content_type);
        env->SetLongField(obj, fid_size, (jlong)items[i].size);
        env->SetObjectArrayElement(arr, i, obj);
        env->DeleteLocalRef(obj);
    }
    return arr;
#else
    return nullptr;
#endif
}

// public native int install_disc_content(String discPath, String innerPath,
//                                        String contentRoot, String scratchDir);
// Install one package named by list_disc_content. Shares installProgress with the
// standalone installer. Returns X_STATUS (0 == success). Off the main thread.
static jint j_install_disc_content(JNIEnv* env, jobject self, jstring discPath,
                                   jstring innerPath, jstring contentRoot,
                                   jstring scratchDir) {
#if XE_PLATFORM_xendroid
    using namespace xe;
    if (!discPath || !innerPath || !contentRoot || !scratchDir) {
        return (jint)X_STATUS_INVALID_PARAMETER;
    }
    const char* dp = env->GetStringUTFChars(discPath, nullptr);
    const char* ip = env->GetStringUTFChars(innerPath, nullptr);
    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    const char* sd = env->GetStringUTFChars(scratchDir, nullptr);
    std::filesystem::path disc = std::filesystem::u8path(dp);
    std::string inner = ip;
    std::filesystem::path root = std::filesystem::u8path(cr);
    std::filesystem::path scratch = std::filesystem::u8path(sd);
    env->ReleaseStringUTFChars(discPath, dp);
    env->ReleaseStringUTFChars(innerPath, ip);
    env->ReleaseStringUTFChars(contentRoot, cr);
    env->ReleaseStringUTFChars(scratchDir, sd);

    g_content_progress.current.store(0);
    g_content_progress.total.store(0);
    xe::X_STATUS s = xe::vfs::InstallDiscContentPackage(
            disc, inner, root, scratch, g_content_progress);
    return (jint)s;
#else
    return (jint)X_STATUS_UNSUCCESSFUL;
#endif
}

// public native ContentInfo content_header(String srcPath);
// Header-only probe of an STFS/SVOD package: title_id, content_type,
// content_size, display_name, icon, and the folder name install_content gives
// it. Returns null for a non-CON/unreadable container. ExtractStfsMetadata
// carries content_type, which the existing GameInfo bridge drops -- hence the
// dedicated ContentInfo class.
static jobject j_content_header(JNIEnv* env, jobject self, jstring srcPath) {
    if (!srcPath) return nullptr;
    const char* sp = env->GetStringUTFChars(srcPath, nullptr);
    if (!sp) return nullptr;
    std::filesystem::path p = std::filesystem::u8path(sp);
    env->ReleaseStringUTFChars(srcPath, sp);

    std::optional<xe::vfs::StfsMetadata> meta =
            xe::vfs::ExtractStfsMetadata(p, xe::XLanguage::kEnglish);
    if (!meta) return nullptr;

    jclass cls = env->FindClass("xendroid/compose/Emulator$ContentInfo");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jfieldID fid_title_id = env->GetFieldID(cls, "titleId", "I");
    jfieldID fid_type = env->GetFieldID(cls, "contentType", "I");
    jfieldID fid_size = env->GetFieldID(cls, "contentSize", "J");
    jfieldID fid_name = env->GetFieldID(cls, "displayName", "Ljava/lang/String;");
    jfieldID fid_icon = env->GetFieldID(cls, "icon", "[B");
    jfieldID fid_package = env->GetFieldID(cls, "packageName", "Ljava/lang/String;");

    jobject info = env->NewObject(cls, ctor);
    env->SetIntField(info, fid_title_id, (jint)meta->title_id);
    env->SetIntField(info, fid_type, (jint)meta->content_type);
    env->SetLongField(info, fid_size, (jlong)meta->content_size);

    const std::string& name = !meta->display_name.empty() ? meta->display_name
                                                          : meta->title_name;
    if (!name.empty()) {
        env->SetObjectField(info, fid_name, env->NewStringUTF(name.c_str()));
    }
    if (!meta->icon_data.empty()) {
        jbyteArray icon = env->NewByteArray((jsize)meta->icon_data.size());
        if (icon) {
            env->SetByteArrayRegion(
                    icon, 0, (jsize)meta->icon_data.size(),
                    reinterpret_cast<const jbyte*>(meta->icon_data.data()));
            env->SetObjectField(info, fid_icon, icon);
        }
    }
    const std::string package_name =
            xe::vfs::FatxPackageName(p.filename().string());
    env->SetObjectField(info, fid_package, env->NewStringUTF(package_name.c_str()));
    return info;
}

#if XE_PLATFORM_xendroid
static bool parse_title_id_hex(const char* s, uint32_t& out) {
    if (!s) return false;
    return sscanf(s, "%8x", &out) == 1;
}
#endif

// public native Emulator.ContentItem[] list_content(String contentRoot, String titleId, int contentType);
// Enumerate installed packages of contentType (DLC 0x2, Title Update 0xB0000) for
// titleId under the content tree rooted at contentRoot. Off-main (filesystem walk).
static jobjectArray j_list_content(JNIEnv* env, jobject self, jstring contentRoot,
                                   jstring titleId, jint contentType) {
#if XE_PLATFORM_xendroid
    if (!contentRoot || !titleId) return nullptr;

    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    const char* ti = env->GetStringUTFChars(titleId, nullptr);
    std::filesystem::path root = std::filesystem::u8path(cr);
    uint32_t tid = 0;
    bool ok = parse_title_id_hex(ti, tid);
    env->ReleaseStringUTFChars(contentRoot, cr);
    env->ReleaseStringUTFChars(titleId, ti);
    if (!ok) return nullptr;

    std::vector<xe::vfs::InstalledContentItem> items =
            xe::vfs::ListInstalledContent(root, tid, (uint32_t)contentType);

    jclass cls = env->FindClass("xendroid/compose/Emulator$ContentItem");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jfieldID fid_pkg = env->GetFieldID(cls, "pkgDir", "Ljava/lang/String;");
    jfieldID fid_name = env->GetFieldID(cls, "displayName", "Ljava/lang/String;");
    jfieldID fid_size = env->GetFieldID(cls, "size", "J");

    jobjectArray arr = env->NewObjectArray((jsize)items.size(), cls, nullptr);
    for (jsize i = 0; i < (jsize)items.size(); ++i) {
        jobject obj = env->NewObject(cls, ctor);
        env->SetObjectField(obj, fid_pkg, env->NewStringUTF(items[i].pkg_dir.c_str()));
        env->SetObjectField(obj, fid_name, env->NewStringUTF(items[i].display_name.c_str()));
        env->SetLongField(obj, fid_size, (jlong)items[i].size);
        env->SetObjectArrayElement(arr, i, obj);
        env->DeleteLocalRef(obj);
    }
    return arr;
#else
    return nullptr;
#endif
}

// public native int delete_content(String contentRoot, String titleId, int contentType, String pkgDir);
// Remove one installed package of contentType (data dir + .header sidecar).
// Returns X_STATUS.
static jint j_delete_content(JNIEnv* env, jobject self, jstring contentRoot,
                             jstring titleId, jint contentType, jstring pkgDir) {
#if XE_PLATFORM_xendroid
    using namespace xe;  // X_STATUS (xbox.h) so the X_STATUS_* macros resolve.
    if (!contentRoot || !titleId || !pkgDir) return (jint)X_STATUS_INVALID_PARAMETER;

    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    const char* ti = env->GetStringUTFChars(titleId, nullptr);
    const char* pd = env->GetStringUTFChars(pkgDir, nullptr);
    std::filesystem::path root = std::filesystem::u8path(cr);
    uint32_t tid = 0;
    bool ok = parse_title_id_hex(ti, tid);
    std::string pkg = pd ? pd : "";
    env->ReleaseStringUTFChars(contentRoot, cr);
    env->ReleaseStringUTFChars(titleId, ti);
    env->ReleaseStringUTFChars(pkgDir, pd);
    if (!ok) return (jint)X_STATUS_INVALID_PARAMETER;

    return (jint)xe::vfs::DeleteInstalledContent(root, tid, (uint32_t)contentType, pkg);
#else
    return (jint)X_STATUS_UNSUCCESSFUL;
#endif
}

#if XE_PLATFORM_xendroid
static bool parse_xuid_hex(const char* s, uint64_t& out) {
    if (!s) return false;
    return sscanf(s, "%16llx", (unsigned long long*)&out) == 1;
}
#endif

static jstring j_create_profile(JNIEnv* env, jobject self, jstring contentRoot,
                                jstring gamertag, jint language, jint country) {
#if XE_PLATFORM_xendroid
    if (!contentRoot || !gamertag) return nullptr;

    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    const char* gt = env->GetStringUTFChars(gamertag, nullptr);
    std::filesystem::path root = std::filesystem::u8path(cr);
    std::string tag = gt ? gt : "";
    env->ReleaseStringUTFChars(contentRoot, cr);
    env->ReleaseStringUTFChars(gamertag, gt);

    std::string xuid = xe::kernel::xam::CreateStandaloneProfile(
            root, tag, (uint32_t)language, (uint32_t)country);
    if (xuid.empty()) return nullptr;
    return env->NewStringUTF(xuid.c_str());
#else
    return nullptr;
#endif
}

static jobjectArray j_list_profiles(JNIEnv* env, jobject self, jstring contentRoot) {
#if XE_PLATFORM_xendroid
    if (!contentRoot) return nullptr;

    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    std::filesystem::path root = std::filesystem::u8path(cr);
    env->ReleaseStringUTFChars(contentRoot, cr);

    std::vector<xe::kernel::xam::StandaloneProfile> profiles =
            xe::kernel::xam::ListStandaloneProfiles(root);

    jclass cls = env->FindClass("xendroid/compose/Emulator$ProfileInfo");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jfieldID fid_xuid = env->GetFieldID(cls, "xuid", "Ljava/lang/String;");
    jfieldID fid_tag = env->GetFieldID(cls, "gamertag", "Ljava/lang/String;");
    jfieldID fid_lang = env->GetFieldID(cls, "language", "I");
    jfieldID fid_country = env->GetFieldID(cls, "country", "I");
    jfieldID fid_avatar = env->GetFieldID(cls, "hasAvatar", "Z");

    jobjectArray arr = env->NewObjectArray((jsize)profiles.size(), cls, nullptr);
    for (jsize i = 0; i < (jsize)profiles.size(); ++i) {
        jobject obj = env->NewObject(cls, ctor);
        std::string xuid = fmt::format("{:016X}", profiles[i].xuid);
        env->SetObjectField(obj, fid_xuid, env->NewStringUTF(xuid.c_str()));
        env->SetObjectField(obj, fid_tag, env->NewStringUTF(profiles[i].gamertag.c_str()));
        env->SetIntField(obj, fid_lang, (jint)profiles[i].language);
        env->SetIntField(obj, fid_country, (jint)profiles[i].country);
        env->SetBooleanField(obj, fid_avatar, (jboolean)profiles[i].has_avatar);
        env->SetObjectArrayElement(arr, i, obj);
        env->DeleteLocalRef(obj);
    }
    return arr;
#else
    return nullptr;
#endif
}

static jint j_rename_profile(JNIEnv* env, jobject self, jstring contentRoot,
                             jstring xuidStr, jstring gamertag, jint language,
                             jint country) {
#if XE_PLATFORM_xendroid
    using namespace xe;  // X_STATUS (xbox.h) so the X_STATUS_* macros resolve.
    if (!contentRoot || !xuidStr || !gamertag) return (jint)X_STATUS_INVALID_PARAMETER;

    const char* cr = env->GetStringUTFChars(contentRoot, nullptr);
    const char* xs = env->GetStringUTFChars(xuidStr, nullptr);
    const char* gt = env->GetStringUTFChars(gamertag, nullptr);
    std::filesystem::path root = std::filesystem::u8path(cr);
    uint64_t xuid = 0;
    bool ok = parse_xuid_hex(xs, xuid);
    std::string tag = gt ? gt : "";
    env->ReleaseStringUTFChars(contentRoot, cr);
    env->ReleaseStringUTFChars(xuidStr, xs);
    env->ReleaseStringUTFChars(gamertag, gt);
    if (!ok) return (jint)X_STATUS_INVALID_PARAMETER;

    return (jint)xe::kernel::xam::RenameStandaloneProfile(
            root, xuid, tag, (uint32_t)language, (uint32_t)country);
#else
    return (jint)X_STATUS_UNSUCCESSFUL;
#endif
}

// Guest text entry. UTF-16 throughout: the modified-UTF-8 accessors mangle
// characters guest strings routinely contain.
static jobject j_keyboard_request(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    xendroid::PendingTextInput req;
    if (!xendroid::PeekTextInputRequest(req)) return nullptr;

    jclass cls = env->FindClass("xendroid/compose/Emulator$KeyboardRequest");
    if (!cls) return nullptr;
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jobject o = env->NewObject(cls, ctor);
    if (!o) return nullptr;

    auto set_string = [&](const char* field, const std::string& utf8) {
        std::u16string u16 = xe::to_utf16(utf8);
        jstring s = env->NewString(reinterpret_cast<const jchar*>(u16.data()),
                                   (jsize)u16.size());
        env->SetObjectField(o, env->GetFieldID(cls, field, "Ljava/lang/String;"), s);
        env->DeleteLocalRef(s);
    };

    env->SetLongField(o, env->GetFieldID(cls, "id", "J"), (jlong)req.id);
    set_string("title", req.title);
    set_string("description", req.description);
    set_string("defaultText", req.default_text);
    env->SetIntField(o, env->GetFieldID(cls, "maxLength", "I"), (jint)req.max_length);
    env->SetIntField(o, env->GetFieldID(cls, "flags", "I"), (jint)req.flags);
    return o;
#else
    return nullptr;
#endif
}

static void j_keyboard_submit(JNIEnv* env, jobject self, jlong id,
                              jboolean accepted, jstring text) {
#if XE_PLATFORM_xendroid
    std::string utf8;
    if (text) {
        const jchar* chars = env->GetStringChars(text, nullptr);
        jsize count = env->GetStringLength(text);
        if (chars) {
            utf8 = xe::to_utf8(std::u16string_view(
                    reinterpret_cast<const char16_t*>(chars), (size_t)count));
            env->ReleaseStringChars(text, chars);
        }
    }
    xendroid::SubmitTextInput((uint64_t)id, accepted == JNI_TRUE, utf8);
#endif
}

static void j_keyboard_cancel_all(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    xendroid::CancelAllTextInput();
#endif
}

static jobject j_msgbox_request(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    xendroid::PendingMessageBox req;
    if (!xendroid::PeekMessageBoxRequest(req)) return nullptr;

    jclass cls = env->FindClass("xendroid/compose/Emulator$MessageBoxRequest");
    if (!cls) return nullptr;
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jobject o = env->NewObject(cls, ctor);
    if (!o) return nullptr;

    // UTF-16: the modified-UTF-8 accessors mangle guest strings.
    auto set_string = [&](const char* field, const std::string& utf8) {
        std::u16string u16 = xe::to_utf16(utf8);
        jstring v = env->NewString(reinterpret_cast<const jchar*>(u16.data()),
                                   (jsize)u16.size());
        env->SetObjectField(o, env->GetFieldID(cls, field, "Ljava/lang/String;"), v);
        env->DeleteLocalRef(v);
    };

    env->SetLongField(o, env->GetFieldID(cls, "id", "J"), (jlong)req.id);
    set_string("title", req.title);
    set_string("text", req.text);

    jclass string_cls = env->FindClass("java/lang/String");
    jobjectArray arr = env->NewObjectArray((jsize)req.buttons.size(), string_cls, nullptr);
    for (size_t i = 0; i < req.buttons.size(); ++i) {
        std::u16string u16 = xe::to_utf16(req.buttons[i]);
        jstring v = env->NewString(reinterpret_cast<const jchar*>(u16.data()),
                                   (jsize)u16.size());
        env->SetObjectArrayElement(arr, (jsize)i, v);
        env->DeleteLocalRef(v);
    }
    env->SetObjectField(o, env->GetFieldID(cls, "buttons", "[Ljava/lang/String;"), arr);
    env->DeleteLocalRef(arr);

    env->SetIntField(o, env->GetFieldID(cls, "activeButton", "I"),
                     (jint)req.active_button);
    env->SetIntField(o, env->GetFieldID(cls, "flags", "I"), (jint)req.flags);
    return o;
#else
    return nullptr;
#endif
}

static void j_msgbox_submit(JNIEnv* env, jobject self, jlong id, jint button) {
#if XE_PLATFORM_xendroid
    xendroid::SubmitMessageBox((uint64_t)id, (uint32_t)button);
#endif
}

static void j_msgbox_cancel_all(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    xendroid::CancelAllMessageBox();
#endif
}

static jobject j_disc_request(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    xendroid::PendingDiscSwap req;
    if (!xendroid::PeekDiscSwapRequest(req)) return nullptr;

    jclass cls = env->FindClass("xendroid/compose/Emulator$DiscSwapRequest");
    if (!cls) return nullptr;
    jmethodID ctor = env->GetMethodID(cls, "<init>", "()V");
    jobject o = env->NewObject(cls, ctor);
    if (!o) return nullptr;

    // UTF-16: the modified-UTF-8 accessors mangle guest strings.
    auto set_string = [&](const char* field, const std::string& utf8) {
        std::u16string u16 = xe::to_utf16(utf8);
        jstring v = env->NewString(reinterpret_cast<const jchar*>(u16.data()),
                                   (jsize)u16.size());
        env->SetObjectField(o, env->GetFieldID(cls, field, "Ljava/lang/String;"), v);
        env->DeleteLocalRef(v);
    };
    auto set_array = [&](const char* field, const std::vector<std::string>& in) {
        jclass string_cls = env->FindClass("java/lang/String");
        jobjectArray arr = env->NewObjectArray((jsize)in.size(), string_cls, nullptr);
        for (size_t i = 0; i < in.size(); ++i) {
            std::u16string u16 = xe::to_utf16(in[i]);
            jstring v = env->NewString(reinterpret_cast<const jchar*>(u16.data()),
                                       (jsize)u16.size());
            env->SetObjectArrayElement(arr, (jsize)i, v);
            env->DeleteLocalRef(v);
        }
        env->SetObjectField(o, env->GetFieldID(cls, field, "[Ljava/lang/String;"), arr);
        env->DeleteLocalRef(arr);
    };

    env->SetLongField(o, env->GetFieldID(cls, "id", "J"), (jlong)req.id);
    set_string("message", req.message);
    env->SetBooleanField(o, env->GetFieldID(cls, "isError", "Z"),
                         req.is_error ? JNI_TRUE : JNI_FALSE);
    env->SetIntField(o, env->GetFieldID(cls, "discNumber", "I"),
                     (jint)req.disc_number);
    set_array("discLabels", req.disc_labels);
    set_array("discPaths", req.disc_paths);
    return o;
#else
    return nullptr;
#endif
}

static void j_disc_submit(JNIEnv* env, jobject self, jlong id,
                          jboolean accepted, jstring path) {
#if XE_PLATFORM_xendroid
    std::string utf8;
    if (path) {
        const jchar* chars = env->GetStringChars(path, nullptr);
        jsize count = env->GetStringLength(path);
        if (chars) {
            utf8 = xe::to_utf8(std::u16string_view(
                    reinterpret_cast<const char16_t*>(chars), (size_t)count));
            env->ReleaseStringChars(path, chars);
        }
    }
    xendroid::SubmitDiscSwap((uint64_t)id, accepted == JNI_TRUE, utf8);
#endif
}

static void j_disc_cancel_all(JNIEnv* env, jobject self) {
#if XE_PLATFORM_xendroid
    xendroid::CancelAllDiscSwap();
#endif
}

static void j_disc_set_known(JNIEnv* env, jobject self, jobjectArray labels,
                             jobjectArray paths) {
#if XE_PLATFORM_xendroid
    auto read = [&](jobjectArray arr) {
        std::vector<std::string> out;
        if (!arr) return out;
        jsize n = env->GetArrayLength(arr);
        for (jsize i = 0; i < n; ++i) {
            auto v = (jstring)env->GetObjectArrayElement(arr, i);
            if (!v) { out.emplace_back(); continue; }
            const jchar* chars = env->GetStringChars(v, nullptr);
            jsize count = env->GetStringLength(v);
            out.push_back(chars ? xe::to_utf8(std::u16string_view(
                    reinterpret_cast<const char16_t*>(chars), (size_t)count))
                                : std::string());
            if (chars) env->ReleaseStringChars(v, chars);
            env->DeleteLocalRef(v);
        }
        return out;
    };
    xendroid::SetKnownDiscs(read(labels), read(paths));
#endif
}

// Isolated `:driver_probe` process probe: opens a custom Vulkan ICD via
// libadrenotools (on Adreno KGSL / namespace-isolated loaders) with fallback
// to direct dlopen (for Arm Mali PanVK and Samsung Xclipse ICDs), and exercises
// vkCreateInstance -> vkEnumeratePhysicalDevices -> vkCreateDevice -> teardown.
extern "C" JNIEXPORT jstring JNICALL
Java_xendroid_compose_driver_DriverProbeActivity_nativeProbeVulkanDriver(
    JNIEnv* env, jclass /*cls*/, jstring j_driver_path,
    jstring j_native_lib_dir) {
    if (!j_driver_path) {
        return env->NewStringUTF("ERR|Missing driver library path");
    }
    const char* raw_chars = env->GetStringUTFChars(j_driver_path, nullptr);
    if (!raw_chars) {
        return env->NewStringUTF("ERR|Out of memory reading driver path");
    }
    std::string custom_path(raw_chars);
    env->ReleaseStringUTFChars(j_driver_path, raw_chars);

    std::string passed_native_dir;
    if (j_native_lib_dir) {
        if (const char* nd = env->GetStringUTFChars(j_native_lib_dir, nullptr)) {
            passed_native_dir = nd;
            env->ReleaseStringUTFChars(j_native_lib_dir, nd);
        }
    }

    if (custom_path.empty() || !std::filesystem::exists(custom_path)) {
        return env->NewStringUTF("ERR|Driver shared library does not exist");
    }

    const size_t slash = custom_path.find_last_of('/');
    if (slash == std::string::npos) {
        return env->NewStringUTF("ERR|Invalid driver path");
    }
    std::string custom_dir = custom_path.substr(0, slash + 1);
    std::string custom_name = custom_path.substr(slash + 1);
    const std::string& resolved_native_dir =
        !passed_native_dir.empty() ? passed_native_dir : g_native_lib_dir;
    std::string hook_dir = resolved_native_dir.empty()
                               ? custom_dir
                               : (resolved_native_dir.back() == '/'
                                      ? resolved_native_dir
                                      : (resolved_native_dir + '/'));

    const bool has_kgsl = std::filesystem::exists("/dev/kgsl-3d0");
    int driver_flags = ADRENOTOOLS_DRIVER_CUSTOM;
    if (has_kgsl) {
        driver_flags |= ADRENOTOOLS_DRIVER_CONTEXT_PRIORITY;
    }

    // Attempt libadrenotools namespace-bridged loading first across all mobile
    // GPU vendors (Adreno Turnip, Mali PanVK, Samsung Xclipse), matching
    // VulkanInstance::Create, then fall back to direct dlopen.
    void* handle = adrenotools_open_libvulkan(
        RTLD_NOW, driver_flags, nullptr, hook_dir.c_str(),
        custom_dir.c_str(), custom_name.c_str(), nullptr, nullptr);
    if (!handle) {
        handle = dlopen(custom_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!handle) {
        const char* err = dlerror();
        std::string msg = std::string("ERR|dlopen failed: ") + (err ? err : "unknown error");
        return env->NewStringUTF(msg.c_str());
    }

    auto close_handle = [&]() {
        if (handle) {
            dlclose(handle);
            handle = nullptr;
        }
    };

    auto get_inst_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(handle, "vkGetInstanceProcAddr"));
    if (!get_inst_proc) {
        get_inst_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(handle, "vk_icdGetInstanceProcAddr"));
    }
    auto create_inst = get_inst_proc
        ? reinterpret_cast<PFN_vkCreateInstance>(get_inst_proc(VK_NULL_HANDLE, "vkCreateInstance"))
        : nullptr;
    if (!create_inst) {
        create_inst = reinterpret_cast<PFN_vkCreateInstance>(dlsym(handle, "vkCreateInstance"));
    }
    if (!create_inst || !get_inst_proc) {
        close_handle();
        return env->NewStringUTF("ERR|Missing vkGetInstanceProcAddr / vkCreateInstance entry point");
    }

    VkApplicationInfo app_info = {};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "xendroid-driver-probe";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "xendroid";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo inst_ci = {};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = create_inst(&inst_ci, nullptr, &instance);
    if (res != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        close_handle();
        std::string msg = "ERR|vkCreateInstance failed (VkResult " + std::to_string(int(res)) + ")";
        return env->NewStringUTF(msg.c_str());
    }

    auto destroy_inst = reinterpret_cast<PFN_vkDestroyInstance>(
        get_inst_proc(instance, "vkDestroyInstance"));
    auto enum_pdevs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        get_inst_proc(instance, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_inst_proc(instance, "vkGetPhysicalDeviceProperties"));
    auto get_qprops = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        get_inst_proc(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto create_dev = reinterpret_cast<PFN_vkCreateDevice>(
        get_inst_proc(instance, "vkCreateDevice"));
    auto get_dev_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        get_inst_proc(instance, "vkGetDeviceProcAddr"));

    if (!enum_pdevs || !get_props || !get_qprops || !create_dev) {
        if (destroy_inst) destroy_inst(instance, nullptr);
        close_handle();
        return env->NewStringUTF("ERR|Incomplete Vulkan 1.0 instance dispatch table");
    }

    uint32_t pdev_count = 0;
    if (enum_pdevs(instance, &pdev_count, nullptr) != VK_SUCCESS || pdev_count == 0) {
        if (destroy_inst) destroy_inst(instance, nullptr);
        close_handle();
        return env->NewStringUTF("ERR|No compatible Vulkan physical device reported by driver");
    }
    std::vector<VkPhysicalDevice> pdevs(pdev_count);
    if (enum_pdevs(instance, &pdev_count, pdevs.data()) != VK_SUCCESS || pdevs.empty()) {
        if (destroy_inst) destroy_inst(instance, nullptr);
        close_handle();
        return env->NewStringUTF("ERR|vkEnumeratePhysicalDevices failed");
    }

    VkPhysicalDevice pdev = pdevs[0];
    VkPhysicalDeviceProperties props = {};
    get_props(pdev, &props);

    uint32_t qcount = 0;
    get_qprops(pdev, &qcount, nullptr);
    if (qcount == 0) {
        if (destroy_inst) destroy_inst(instance, nullptr);
        close_handle();
        return env->NewStringUTF("ERR|Driver reported zero Vulkan queue families");
    }
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    get_qprops(pdev, &qcount, qprops.data());

    uint32_t chosen_q = 0;
    for (uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) &&
            qprops[i].queueCount > 0) {
            chosen_q = i;
            break;
        }
    }

    const float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = chosen_q;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dev_ci = {};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &qci;

    VkDevice device = VK_NULL_HANDLE;
    VkResult dev_res = create_dev(pdev, &dev_ci, nullptr, &device);
    if (dev_res != VK_SUCCESS || device == VK_NULL_HANDLE) {
        if (destroy_inst) destroy_inst(instance, nullptr);
        close_handle();
        std::string msg = "ERR|vkCreateDevice failed (VkResult " + std::to_string(int(dev_res)) + ")";
        return env->NewStringUTF(msg.c_str());
    }

    PFN_vkDestroyDevice destroy_dev = nullptr;
    if (get_dev_proc) {
        destroy_dev = reinterpret_cast<PFN_vkDestroyDevice>(
            get_dev_proc(device, "vkDestroyDevice"));
    }
    if (!destroy_dev) {
        destroy_dev = reinterpret_cast<PFN_vkDestroyDevice>(
            get_inst_proc(instance, "vkDestroyDevice"));
    }
    if (destroy_dev) {
        destroy_dev(device, nullptr);
    }
    if (destroy_inst) {
        destroy_inst(instance, nullptr);
    }
    close_handle();

    std::string device_name(props.deviceName);
    for (char& ch : device_name) {
        if (ch == '|' || ch == '\n' || ch == '\r') ch = ' ';
    }
    if (!is_well_formed_utf8(device_name)) {
        device_name = "Vulkan GPU";
    }
    std::ostringstream ver;
    ver << VK_VERSION_MAJOR(props.apiVersion) << "."
        << VK_VERSION_MINOR(props.apiVersion) << "."
        << VK_VERSION_PATCH(props.apiVersion);
    std::string reply = "OK|" + device_name + "|" + ver.str();
    return env->NewStringUTF(reply.c_str());
}

static jclass g_class_XsavInfo = nullptr;
static jmethodID g_ctor_XsavInfo = nullptr;
static jfieldID g_fid_XsavInfo_formatVersion = nullptr;
static jfieldID g_fid_XsavInfo_titleId = nullptr;
static jfieldID g_fid_XsavInfo_savedTimestampUnix = nullptr;
static jfieldID g_fid_XsavInfo_totalSize = nullptr;
static jfieldID g_fid_XsavInfo_relocatable = nullptr;
static jfieldID g_fid_XsavInfo_buildTag = nullptr;

static void cache_xsav_info_jni_ids(JNIEnv* env) {
    if (g_class_XsavInfo) return;
    jclass local_cls = env->FindClass("xendroid/compose/Emulator$XsavInfo");
    if (!local_cls || env->ExceptionCheck()) {
        if (local_cls) env->DeleteLocalRef(local_cls);
        env->ExceptionClear();
        return;
    }
    jclass global_cls = static_cast<jclass>(env->NewGlobalRef(local_cls));
    env->DeleteLocalRef(local_cls);
    if (!global_cls || env->ExceptionCheck()) {
        if (global_cls) env->DeleteGlobalRef(global_cls);
        env->ExceptionClear();
        return;
    }
    jmethodID ctor = env->GetMethodID(global_cls, "<init>", "()V");
    jfieldID fid_version = (ctor && !env->ExceptionCheck())
        ? env->GetFieldID(global_cls, "formatVersion", "I") : nullptr;
    jfieldID fid_title = (fid_version && !env->ExceptionCheck())
        ? env->GetFieldID(global_cls, "titleId", "Ljava/lang/String;") : nullptr;
    jfieldID fid_ts = (fid_title && !env->ExceptionCheck())
        ? env->GetFieldID(global_cls, "savedTimestampUnix", "J") : nullptr;
    jfieldID fid_size = (fid_ts && !env->ExceptionCheck())
        ? env->GetFieldID(global_cls, "totalSize", "J") : nullptr;
    jfieldID fid_reloc = (fid_size && !env->ExceptionCheck())
        ? env->GetFieldID(global_cls, "relocatable", "Z") : nullptr;
    jfieldID fid_tag = (fid_reloc && !env->ExceptionCheck())
        ? env->GetFieldID(global_cls, "buildTag", "Ljava/lang/String;") : nullptr;
    if (!fid_tag || env->ExceptionCheck()) {
        env->ExceptionClear();
        env->DeleteGlobalRef(global_cls);
        return;
    }
    g_class_XsavInfo = global_cls;
    g_ctor_XsavInfo = ctor;
    g_fid_XsavInfo_formatVersion = fid_version;
    g_fid_XsavInfo_titleId = fid_title;
    g_fid_XsavInfo_savedTimestampUnix = fid_ts;
    g_fid_XsavInfo_totalSize = fid_size;
    g_fid_XsavInfo_relocatable = fid_reloc;
    g_fid_XsavInfo_buildTag = fid_tag;
}

static jint j_xsav_can_save_state(JNIEnv* env, jobject self) {
    (void)env;
    (void)self;
    return static_cast<jint>(ae::xsav_can_save_state());
}

static jint j_xsav_save_file(JNIEnv* env, jobject self, jstring path) {
    (void)self;
    if (!path) return static_cast<jint>(ae::XSAV_INVALID_PATH);
    const char* raw = env->GetStringUTFChars(path, nullptr);
    if (!raw || env->ExceptionCheck()) {
        if (raw) env->ReleaseStringUTFChars(path, raw);
        env->ExceptionClear();
        return static_cast<jint>(ae::XSAV_IO_OR_INTERNAL_ERROR);
    }
    std::string p(raw);
    env->ReleaseStringUTFChars(path, raw);
    return static_cast<jint>(ae::xsav_save_file(p));
}

static jint j_xsav_restore_file(JNIEnv* env, jobject self, jstring path) {
    (void)self;
    if (!path) return static_cast<jint>(ae::XSAV_INVALID_PATH);
    const char* raw = env->GetStringUTFChars(path, nullptr);
    if (!raw || env->ExceptionCheck()) {
        if (raw) env->ReleaseStringUTFChars(path, raw);
        env->ExceptionClear();
        return static_cast<jint>(ae::XSAV_IO_OR_INTERNAL_ERROR);
    }
    std::string p(raw);
    env->ReleaseStringUTFChars(path, raw);
    return static_cast<jint>(ae::xsav_restore_file(p));
}

static jint j_xsav_undo_restore(JNIEnv* env, jobject self) {
    (void)env;
    (void)self;
    return static_cast<jint>(ae::xsav_undo_restore());
}

static jboolean j_xsav_has_undo(JNIEnv* env, jobject self) {
    (void)env;
    (void)self;
    return ae::xsav_has_undo() ? JNI_TRUE : JNI_FALSE;
}

static jobject j_xsav_read_metadata(JNIEnv* env, jobject self, jstring path) {
    (void)self;
    if (!path) return nullptr;
    const char* raw = env->GetStringUTFChars(path, nullptr);
    if (!raw || env->ExceptionCheck()) {
        if (raw) env->ReleaseStringUTFChars(path, raw);
        env->ExceptionClear();
        return nullptr;
    }
    std::string p(raw);
    env->ReleaseStringUTFChars(path, raw);

    ae::XsavInfoResult info{};
    if (!ae::xsav_read_metadata(p, &info)) return nullptr;

    if (!g_class_XsavInfo || !g_ctor_XsavInfo ||
        !g_fid_XsavInfo_formatVersion || !g_fid_XsavInfo_titleId ||
        !g_fid_XsavInfo_savedTimestampUnix || !g_fid_XsavInfo_totalSize ||
        !g_fid_XsavInfo_relocatable || !g_fid_XsavInfo_buildTag) {
        return nullptr;
    }

    jobject obj = env->NewObject(g_class_XsavInfo, g_ctor_XsavInfo);
    if (!obj || env->ExceptionCheck()) {
        if (obj) env->DeleteLocalRef(obj);
        env->ExceptionClear();
        return nullptr;
    }

    env->SetIntField(obj, g_fid_XsavInfo_formatVersion, static_cast<jint>(info.format_version));
    std::string title_str = info.has_title_id ? fmt::format("{:08X}", info.title_id) : "";
    jstring j_title = env->NewStringUTF(title_str.c_str());
    if (!j_title || env->ExceptionCheck()) {
        if (j_title) env->DeleteLocalRef(j_title);
        env->ExceptionClear();
        env->DeleteLocalRef(obj);
        return nullptr;
    }
    env->SetObjectField(obj, g_fid_XsavInfo_titleId, j_title);
    env->DeleteLocalRef(j_title);

    env->SetLongField(obj, g_fid_XsavInfo_savedTimestampUnix, static_cast<jlong>(info.saved_timestamp_unix));
    env->SetLongField(obj, g_fid_XsavInfo_totalSize, static_cast<jlong>(info.total_size));
    env->SetBooleanField(obj, g_fid_XsavInfo_relocatable, info.relocatable ? JNI_TRUE : JNI_FALSE);

    std::string safe_tag = is_well_formed_utf8(info.build_tag) ? info.build_tag : "";
    jstring j_tag = env->NewStringUTF(safe_tag.c_str());
    if (!j_tag || env->ExceptionCheck()) {
        if (j_tag) env->DeleteLocalRef(j_tag);
        env->ExceptionClear();
        env->DeleteLocalRef(obj);
        return nullptr;
    }
    env->SetObjectField(obj, g_fid_XsavInfo_buildTag, j_tag);
    env->DeleteLocalRef(j_tag);

    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        env->DeleteLocalRef(obj);
        return nullptr;
    }
    return obj;
}

int register_xendroid_Emulator(JNIEnv* env){
    xe::vfs::saf::ScopedJniEnv::SetJavaVmFromEnv(env);

    g_class_Emulator = env->FindClass("xendroid/compose/Emulator");
    g_class_Emulator = (jclass)env->NewGlobalRef(g_class_Emulator);

    static const JNINativeMethod methods[] = {
            { "setup_context", "(Landroid/content/Context;)V", (void *) j_setup_context },
            { "setup_launch_args", "([Ljava/lang/String;)V", (void *) j_setup_launch_args },
            { "title_id_from_path", "(Ljava/lang/String;I)Ljava/lang/String;", (void *) j_title_id_from_path },
            { "meta_from_path", "(Ljava/lang/String;I)Lxendroid/compose/Emulator$GameInfo;", (void *) j_meta_from_path },
            { "meta_info_from_god_path", "(Ljava/lang/String;)Lxendroid/compose/Emulator$GameInfo;", (void *) j_meta_info_from_god_path },
            { "setup_uri_info_list_file", "(Ljava/lang/String;)V", (void *) j_setup_uri_info_list_file },
            {"simple_device_info", "()Ljava/lang/String;", (void *) j_simple_device_info}
            ,{"generate_config_xml", "(Ljava/lang/String;)Ljava/lang/String;", (void *) generate_config_xml}
            ,{"debug_overlay_text", "()Ljava/lang/String;", (void *) j_debug_overlay_text}
            ,{"instant_fps", "()D", (void *) j_instant_fps}
            ,{"average_fps", "()D", (void *) j_average_fps}
            ,{"host_present_submission_count", "()J", (void *) j_host_present_submission_count}
            ,{"active_title_id", "()Ljava/lang/String;", (void *) j_active_title_id}
            ,{"module_hashes", "()[J", (void *) j_module_hashes}
            ,{"changed_settings", "()[Ljava/lang/String;", (void *) j_changed_settings}
            ,{"set_presentation_mode", "(I)V", (void *) j_set_presentation_mode}
            ,{"set_scaling_effect", "(I)V", (void *) j_set_scaling_effect}
            ,{"set_live_option", "(II)V", (void *) j_set_live_option}
            ,{"set_color_filter", "(I)V", (void *) j_set_color_filter}
            ,{"set_image_tuning", "(IFFI)V", (void *) j_set_image_tuning}
            ,{"active_gpu_label", "()Ljava/lang/String;", (void *) j_active_gpu_label}
            ,{"active_driver_identity", "()Ljava/lang/String;", (void *) j_active_driver_identity}
            ,{"guest_frame_time_histogram", "()[J", (void *) j_guest_frame_time_histogram}
            ,{"shader_compile_stats", "()[J", (void *) j_shader_compile_stats}
            ,{"audio_run_stats", "()[J", (void *) j_audio_run_stats}
            ,{"key_event_slot", "(IIZI)V", (void *) j_key_event_slot}
            ,{"set_slot_connected", "(IZLjava/lang/String;)V", (void *) j_set_slot_connected}
            ,{"rumble_state", "()[J", (void *) j_rumble_state}
            ,{"set_fatal_report_path", "(Ljava/lang/String;)V", (void *) j_set_fatal_report_path}
            ,{"frame_trace_available", "()Z", (void *) j_frame_trace_available}
            ,{"request_frame_trace", "()Z", (void *) j_request_frame_trace}
            ,{"presenter_work", "()[J", (void *) j_presenter_work}
            ,{"set_presenter_adpf_target", "(J)V", (void *) j_set_presenter_adpf_target}
            ,{"set_system_headroom", "(FF)V", (void *) j_set_system_headroom}
            ,{"trim_memory", "(I)V", (void *) j_trim_memory}
            ,{"set_frame_generation", "(ZIF)V", (void *) j_set_frame_generation}
            ,{"set_zerofg_mode", "(I)V", (void *) j_set_zerofg_mode}
            ,{"zerofg_mode", "()I", (void *) j_zerofg_mode}
            ,{"set_zerofg_multiplier", "(I)V", (void *) j_set_zerofg_multiplier}
            ,{"zerofg_multiplier", "()I", (void *) j_zerofg_multiplier}
            ,{"zerofg_main_surface_active", "()Z", (void *) j_zerofg_main_surface_active}
            ,{"output_fps", "()D", (void *) j_output_fps}
            ,{"presentation_state", "()[J", (void *) j_presentation_state}
            ,{"frame_generation_gpu_histogram", "()[J", (void *) j_frame_generation_gpu_histogram}
            ,{"build_lsfg_cache", "(Ljava/lang/String;Ljava/lang/String;)I", (void *) j_build_lsfg_cache}
            ,{"set_lsfg", "(ZLjava/lang/String;FI)V", (void *) j_set_lsfg}
            ,{"set_audio_volume", "(I)V", (void *) j_set_audio_volume}
            ,{"audio_volume", "()I", (void *) j_audio_volume}
            ,{"last_frame_time_ms", "()D", (void *) j_last_frame_time_ms}
            ,{"show_debug_overlay_enabled", "()Z", (void *) j_show_debug_overlay_enabled}
            ,{"show_touch_overlay_enabled", "()Z", (void *) j_show_touch_overlay_enabled}
            ,{"set_show_touch_overlay", "(Z)V", (void *) j_set_show_touch_overlay}
            ,{"compressIsoToZar", "(Ljava/lang/String;Ljava/lang/String;)I", (void *) j_compressIsoToZar}
            ,{"compressProgress", "()F", (void *) j_compressProgress}
            ,{"install_content", "(Ljava/lang/String;Ljava/lang/String;)I", (void *) j_install_content}
            ,{"list_disc_content", "(Ljava/lang/String;)[Lxendroid/compose/Emulator$DiscContentItem;", (void *) j_list_disc_content}
            ,{"install_disc_content", "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)I", (void *) j_install_disc_content}
            ,{"installProgress", "()F", (void *) j_installProgress}
            ,{"content_header", "(Ljava/lang/String;)Lxendroid/compose/Emulator$ContentInfo;", (void *) j_content_header}
            ,{"list_content", "(Ljava/lang/String;Ljava/lang/String;I)[Lxendroid/compose/Emulator$ContentItem;", (void *) j_list_content}
            ,{"delete_content", "(Ljava/lang/String;Ljava/lang/String;ILjava/lang/String;)I", (void *) j_delete_content}
            ,{"create_profile", "(Ljava/lang/String;Ljava/lang/String;II)Ljava/lang/String;", (void *) j_create_profile}
            ,{"list_profiles", "(Ljava/lang/String;)[Lxendroid/compose/Emulator$ProfileInfo;", (void *) j_list_profiles}
            ,{"rename_profile", "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;II)I", (void *) j_rename_profile}
            ,{"keyboard_request", "()Lxendroid/compose/Emulator$KeyboardRequest;", (void *) j_keyboard_request}
            ,{"keyboard_submit", "(JZLjava/lang/String;)V", (void *) j_keyboard_submit}
            ,{"keyboard_cancel_all", "()V", (void *) j_keyboard_cancel_all}
            ,{"msgbox_request", "()Lxendroid/compose/Emulator$MessageBoxRequest;", (void *) j_msgbox_request}
            ,{"msgbox_submit", "(JI)V", (void *) j_msgbox_submit}
            ,{"msgbox_cancel_all", "()V", (void *) j_msgbox_cancel_all}
            ,{"disc_request", "()Lxendroid/compose/Emulator$DiscSwapRequest;", (void *) j_disc_request}
            ,{"disc_submit", "(JZLjava/lang/String;)V", (void *) j_disc_submit}
            ,{"disc_cancel_all", "()V", (void *) j_disc_cancel_all}
            ,{"disc_set_known", "([Ljava/lang/String;[Ljava/lang/String;)V", (void *) j_disc_set_known}
            ,{"xsav_can_save_state", "()I", (void *) j_xsav_can_save_state}
            ,{"xsav_save_file", "(Ljava/lang/String;)I", (void *) j_xsav_save_file}
            ,{"xsav_restore_file", "(Ljava/lang/String;)I", (void *) j_xsav_restore_file}
            ,{"xsav_undo_restore", "()I", (void *) j_xsav_undo_restore}
            ,{"xsav_has_undo", "()Z", (void *) j_xsav_has_undo}
            ,{"xsav_read_metadata", "(Ljava/lang/String;)Lxendroid/compose/Emulator$XsavInfo;", (void *) j_xsav_read_metadata}
    };
    const int rc = env->RegisterNatives(g_class_Emulator,methods, sizeof(methods)/sizeof(methods[0]));
    if (rc == JNI_OK) {
        cache_xsav_info_jni_ids(env);
    }
    return rc;
}
