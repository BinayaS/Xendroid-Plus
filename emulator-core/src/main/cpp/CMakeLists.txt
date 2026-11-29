
# Native build for compose (arm64-v8a only). See ../../../BUILD.md for the
# toolchain requirements (CMake version is pinned via cmake.dir in
# local.properties and selected by the Gradle externalNativeBuild block).
cmake_minimum_required(VERSION 3.30.3)

project(xendroid LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Global compile options applied to every target in this build.
# Default ARMv8.0-A ("armv8-a" + -moutline-atomics) so Cortex-A73/A53 devices
# (e.g. Snapdragon 680, #122) do not fault with SIGILL on static/library load.
# Opt-in "armv8.2-a" emits inline LSE atomics (-mno-outline-atomics) for
# dedicated ARMv8.2+ ABBA/dual-APK builds.
set(XENDROID_ARM64_MARCH "armv8-a" CACHE STRING
    "ARM64 ISA target for host C++ code: armv8-a (default, ARMv8.0-safe) or armv8.2-a (opt-in inline LSE)")
set_property(CACHE XENDROID_ARM64_MARCH PROPERTY STRINGS armv8-a armv8.2-a)
if(XENDROID_ARM64_MARCH STREQUAL "" OR XENDROID_ARM64_MARCH STREQUAL "armv8-a")
  add_compile_options(-march=armv8-a -moutline-atomics)
  message(STATUS "XenDroid ARM64 ISA target: armv8-a (-moutline-atomics, ARMv8.0-safe default)")
elseif(XENDROID_ARM64_MARCH STREQUAL "armv8.2-a")
  add_compile_options("-march=${XENDROID_ARM64_MARCH}" -mno-outline-atomics)
  add_compile_definitions(XENDROID_REQUIRES_ARMV82_LSE=1)
  message(STATUS "XenDroid ARM64 ISA target: ${XENDROID_ARM64_MARCH} (-mno-outline-atomics, XENDROID_REQUIRES_ARMV82_LSE=1)")
else()
  message(FATAL_ERROR
      "Invalid XENDROID_ARM64_MARCH='${XENDROID_ARM64_MARCH}' (expected 'armv8-a' or 'armv8.2-a')")
endif()
add_compile_options(-stdlib=libc++)
add_compile_options(-fno-omit-frame-pointer)
add_compile_options(-funwind-tables)

# Cross-TU ThinLTO for Release and RelWithDebInfo builds.
option(XENDROID_ENABLE_THINLTO "Enable ThinLTO in Release and RelWithDebInfo" ON)
if(XENDROID_ENABLE_THINLTO)
  add_compile_options($<$<CONFIG:Release,RelWithDebInfo>:-flto=thin>)
  add_link_options(
    $<$<CONFIG:Release,RelWithDebInfo>:-flto=thin>
    $<$<CONFIG:Release,RelWithDebInfo>:-fuse-ld=lld>
  )
endif()

# 16 KB max page size: required for Android 15+ on arm64.
add_link_options(-Wl,-z,max-page-size=16384)

# GPU trace capture in Release (XENIA_ENABLE_GPU_TRACE, read by xenia/ too; the
# diagnostic build, XENDROID_GPU_TRACE=true for Gradle).
# The trace writer is a member of the command processor, so the JNI code here
# needs the same definition as the core, or the two disagree on its layout.
option(XENIA_ENABLE_GPU_TRACE "Enable GPU trace capture in Release" OFF)
if(XENIA_ENABLE_GPU_TRACE)
  add_compile_definitions(XE_OPTION_GPU_TRACE=1)
endif()

add_library(hardware_ProcessorInfo SHARED hardware_ProcessorInfo.cpp)
# Always pin hardware_ProcessorInfo to ARMv8.0-A regardless of
# XENDROID_ARM64_MARCH so startup CPU/GPU probes never SIGILL on ARMv8.0 CPUs.
target_compile_options(hardware_ProcessorInfo PRIVATE -march=armv8-a -moutline-atomics -UXENDROID_REQUIRES_ARMV82_LSE)
target_link_libraries(hardware_ProcessorInfo PRIVATE vulkan)

# Optional Release Profile-Guided Optimization (PGO). Default OFF so standard
# :app:assembleRelease and Debug builds stay 100% unchanged.
set(XENDROID_PGO_MODE "OFF" CACHE STRING "Optional Release PGO mode: OFF, GENERATE, USE")
set_property(CACHE XENDROID_PGO_MODE PROPERTY STRINGS OFF GENERATE USE)
set(XENDROID_PGO_PROFILE "" CACHE FILEPATH "Path to merged .profdata file when XENDROID_PGO_MODE=USE")
set(XENDROID_PGO_PROFILE_DIR "/data/local/tmp/xendroid-pgo" CACHE STRING
    "Default runtime .profraw output dir when XENDROID_PGO_MODE=GENERATE (overridden by LLVM_PROFILE_FILE)")

string(TOUPPER "${XENDROID_PGO_MODE}" _xe_pgo_mode)
if(_xe_pgo_mode STREQUAL "OFF" OR _xe_pgo_mode STREQUAL "")
  # Default path: zero changes to :app:assembleRelease or configureCMakeDebug.
elseif(_xe_pgo_mode STREQUAL "GENERATE")
  add_compile_options(
    $<$<CONFIG:Release,RelWithDebInfo>:-fprofile-generate=${XENDROID_PGO_PROFILE_DIR}>
  )
  add_link_options(
    $<$<CONFIG:Release,RelWithDebInfo>:-fprofile-generate=${XENDROID_PGO_PROFILE_DIR}>
  )
  message(STATUS "XenDroid Release PGO: GENERATE -> ${XENDROID_PGO_PROFILE_DIR}")
elseif(_xe_pgo_mode STREQUAL "USE")
  if(NOT XENDROID_PGO_PROFILE)
    message(FATAL_ERROR "XENDROID_PGO_MODE=USE requires -DXENDROID_PGO_PROFILE=<path/to/default.profdata>")
  endif()
  if(NOT EXISTS "${XENDROID_PGO_PROFILE}" OR IS_DIRECTORY "${XENDROID_PGO_PROFILE}")
    message(FATAL_ERROR "XENDROID_PGO_PROFILE does not exist or is a directory: '${XENDROID_PGO_PROFILE}'")
  endif()
  add_compile_options(
    $<$<CONFIG:Release,RelWithDebInfo>:-fprofile-use=${XENDROID_PGO_PROFILE}>
    $<$<CONFIG:Release,RelWithDebInfo>:-Wno-backend-plugin>
    $<$<CONFIG:Release,RelWithDebInfo>:-Wno-profile-instr-unprofiled>
    $<$<CONFIG:Release,RelWithDebInfo>:-Wno-profile-instr-out-of-date>
  )
  # ThinLTO (-flto=thin) defers optimization/inlining to lld at link time,
  # so lld also needs -fprofile-use and the -Wno-* flags under -Werror.
  add_link_options(
    $<$<CONFIG:Release,RelWithDebInfo>:-fprofile-use=${XENDROID_PGO_PROFILE}>
    $<$<CONFIG:Release,RelWithDebInfo>:-Wno-backend-plugin>
    $<$<CONFIG:Release,RelWithDebInfo>:-Wno-profile-instr-unprofiled>
    $<$<CONFIG:Release,RelWithDebInfo>:-Wno-profile-instr-out-of-date>
  )
  message(STATUS "XenDroid Release PGO: USE -> ${XENDROID_PGO_PROFILE}")
else()
  message(FATAL_ERROR "Invalid XENDROID_PGO_MODE='${XENDROID_PGO_MODE}' (expected OFF, GENERATE, or USE)")
endif()

add_library(emu SHARED)
set_target_properties(emu PROPERTIES OUTPUT_NAME "e")

# Hide the static dependencies' symbols; only the JNI entry points are exported.
target_link_options(emu PRIVATE -Wl,--exclude-libs,ALL)

target_sources(emu
        PRIVATE
        aarch64_disasm.cpp
        xendroid.cpp
        xendroid_emu.cpp
        emulator.cpp
        emulator_xendroid.cpp
        xe_aaudio_audio_driver.cpp
        xe_aaudio_audio_system.cpp
        xe_android_disc_swap.cpp
        xe_android_hid.cpp
        xe_android_input_driver.cpp
        xe_android_message_box.cpp
        xe_android_text_input.cpp
        xe_android_util.cpp
        xe_opensles_audio_driver.cpp
        xe_opensles_audio_system.cpp
        xe_pad_script.cpp
        xe_crash_record.cpp
        xe_system_xendroid.cpp
        xenia/src/xenia/app/emulator_window.cc
        xenia/src/xenia/ui/file_picker_android.cc
        xenia/src/xenia/ui/surface_android.cc
        cpuinfo.cpp
        vkapi.cpp
        vkutil.cpp
)

# Pre-flight: the GPU/UI shaders are compiled to SPIR-V at build time by
# xenia/tools/build/compile_shader_spirv.py, which needs these host tools.
# Validate them at configure time so a missing dependency is a clear, actionable
# error instead of a confusing Python failure deep inside the Ninja build.
set(_xe_vk_hint_dirs)
if(DEFINED ENV{VULKAN_SDK})
    list(APPEND _xe_vk_hint_dirs "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
endif()
foreach(_tool glslangValidator spirv-opt spirv-dis)
    string(MAKE_C_IDENTIFIER "XE_TOOL_${_tool}" _tool_var)
    find_program(${_tool_var} NAMES ${_tool} HINTS ${_xe_vk_hint_dirs})
    if(NOT ${_tool_var})
        message(FATAL_ERROR
            "Shader toolchain: '${_tool}' not found.\n"
            "  It compiles the GPU/UI shaders to SPIR-V at build time.\n"
            "  Windows/macOS: install the Vulkan SDK (https://vulkan.lunarg.com) -- "
            "it sets VULKAN_SDK and ships glslangValidator/spirv-opt/spirv-dis.\n"
            "  Linux (Debian/Ubuntu): sudo apt install glslang-tools spirv-tools\n"
            "  Then ensure the tools are on PATH or under $VULKAN_SDK/bin. See BUILD.md.")
    endif()
endforeach()

# Regenerate the Vulkan SPIR-V shader bytecode at configure time. Edge's in-tree
# shader pipeline (xenia-shader-cc + slangc) can't run in the arm64 NDK cross
# build, so gpu/vulkan and ui/vulkan have their edge shader rules guarded off on
# Android (see those CMakeLists) and consume bytecode produced here by the host
# Python + system glslang toolchain validated just above. Incremental, so it is
# a near no-op once generated. Output dirs are git-ignored generated headers.
find_program(XE_PYTHON3 NAMES python3 python)
if(NOT XE_PYTHON3)
    message(FATAL_ERROR "python3 not found; required to generate SPIR-V shader bytecode.")
endif()
set(_xe_shader_root "${CMAKE_CURRENT_SOURCE_DIR}/xenia/src/xenia")
# Reconfigure when UI shader entries or shared bodies change. Keep generated
# bytecode out of this list so generation does not retrigger itself.
file(GLOB _xe_ui_shader_inputs CONFIGURE_DEPENDS
    "${_xe_shader_root}/ui/shaders/*.slang"
    "${_xe_shader_root}/ui/shaders/*.xesl"
    "${_xe_shader_root}/ui/shaders/*.xesli"
    "${_xe_shader_root}/ui/shaders/*.glsl"
    "${_xe_shader_root}/ui/shaders/*.glsli"
    "${_xe_shader_root}/ui/shaders/*.hlsli")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${_xe_ui_shader_inputs})
execute_process(
    COMMAND "${XE_PYTHON3}"
            "${CMAKE_CURRENT_SOURCE_DIR}/xenia/tools/build/gen_android_spirv.py"
            "${_xe_shader_root}/gpu/shaders"
            "${_xe_shader_root}/ui/shaders"
    RESULT_VARIABLE _xe_spirv_result
    OUTPUT_VARIABLE _xe_spirv_out)
message(STATUS "XenDroid SPIR-V shader bytecode: ${_xe_spirv_out}")
if(NOT _xe_spirv_result EQUAL 0)
    message(FATAL_ERROR "SPIR-V shader bytecode generation failed (exit ${_xe_spirv_result}).")
endif()

# Pinned ZeroFG source and shipped SPIR-V; no build-time download or loader link.
set(ZEROFG_VULKAN_HEADERS_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/xenia/third_party/Vulkan-Headers/include")
set(ZEROFG_PREBUILT_SHADERS ON CACHE STRING "Use ZeroFG's qualified shipped SPIR-V")
add_subdirectory(zerofg EXCLUDE_FROM_ALL)

add_subdirectory(xenia EXCLUDE_FROM_ALL)

target_sources(xenia-ui-vulkan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/winfg/src/framegen.cpp")
target_include_directories(xenia-ui-vulkan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
add_subdirectory(third_party/lsfg-dxbc)
add_subdirectory(third_party/lsfg)
target_link_libraries(xenia-ui-vulkan PRIVATE xendroid-lsfg)
target_link_libraries(emu PRIVATE xendroid-lsfg)
find_program(XENDROID_GLSLANG glslangValidator REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(XENDROID_COLOR_SPV "${CMAKE_CURRENT_BINARY_DIR}/xendroid_color_filter.spv")
set(XENDROID_COLOR_HEADER "${CMAKE_CURRENT_BINARY_DIR}/xendroid_color_filter.inc")
add_custom_command(OUTPUT "${XENDROID_COLOR_HEADER}"
    COMMAND "${XENDROID_GLSLANG}" -V --target-env vulkan1.0
        "${CMAKE_CURRENT_SOURCE_DIR}/xenia/src/xenia/ui/vulkan/shaders/xendroid_color_filter.comp" -o "${XENDROID_COLOR_SPV}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/spirv-to-header.py"
        "${XENDROID_COLOR_SPV}" "${XENDROID_COLOR_HEADER}" xendroid_color_filter_spv
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/xenia/src/xenia/ui/vulkan/shaders/xendroid_color_filter.comp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/spirv-to-header.py")
add_custom_target(xendroid-color-shader DEPENDS "${XENDROID_COLOR_HEADER}")
add_dependencies(xenia-ui-vulkan xendroid-color-shader)
target_include_directories(xenia-ui-vulkan PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

add_subdirectory(xenia/third_party/libadrenotools EXCLUDE_FROM_ALL)

target_include_directories(emu PRIVATE
        xenia
        xenia/src
        xenia/third_party
        xenia/..
)

target_link_libraries(emu
        PRIVATE
        xenia-apu
        xenia-apu-nop
        xenia-base
        xenia-core
        xenia-cpu
        xenia-cpu-backend-a64
        xenia-gpu
        xenia-gpu-null
        xenia-gpu-vulkan
        xenia-hid
        xenia-hid-nop
        xenia-kernel
        xenia-ui
        xenia-ui-vulkan
        xenia-vfs
        capstone
        fmt
        dxbc
        discord-rpc
        glslang-spirv
        imgui
        libavcodec
        libavutil
        libavformat
        mspack
        lz4
        snappy
        xxhash
        android
        dl
        log
        vulkan
        OpenSLES
        aaudio
        z
        pugixml
        xenia-patcher
        adrenotools
)

# Optional, on-device regression tool. Translates cached guest pixel shaders
# through both alpha variants without needing to boot a game or create a GPU.
option(XENDROID_BUILD_SHADER_REGRESSION "Build the SPIR-V alpha regression tool" OFF)
if(XENDROID_BUILD_SHADER_REGRESSION)
    add_executable(xendroid-shader-regression
            ../../../../tools/spirv_alpha_regression.cc)
    target_include_directories(xendroid-shader-regression PRIVATE
            xenia xenia/src xenia/third_party
            xenia/third_party/glslang
            xenia/third_party/Vulkan-Headers/include)
    target_link_libraries(xendroid-shader-regression PRIVATE
            xenia-gpu xenia-ui-vulkan android log)
endif()
