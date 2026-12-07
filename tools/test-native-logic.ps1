# Native Windows host runner (MinGW g++ / clang++) for pure C++20 logic tests
# in emulator-core/src/test/cpp/, avoiding any dependency on WSL.
param(
  [string]$Compiler = $(if ($env:CXX) { $env:CXX } else { "g++" }),
  [string]$BuildDir = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $BuildDir) {
  $BuildDir = Join-Path $Root "build\native-logic-tests-win"
}
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Cpp = Join-Path $Root "emulator-core\src\main\cpp"
$TestDir = Join-Path $Root "emulator-core\src\test\cpp"
$Stubs = Join-Path $TestDir "stubs"
$Xenia = Join-Path $Cpp "xenia"
$XeniaSrc = Join-Path $Xenia "src"

$CommonFlags = @(
  "-std=c++20", "-O1", "-Wall", "-Wextra",
  "-Wno-unused-parameter", "-Wno-missing-field-initializers", "-Wno-attributes",
  "-mssse3",
  '-D_load_be_u32(p)=__builtin_bswap32(*(const unsigned int*)(p))',
  '-Dposix_memalign(p,a,s)=(((*(p))=_aligned_malloc((s),(a)))==nullptr?12:0)',
  "-I", $Cpp,
  "-I", $Xenia,
  "-I", $XeniaSrc,
  "-I", $Stubs
)

$PureTests = @(
  "presentation_runtime_test",
  "pipeline_cache_file_test",
  "vblank_pacer_test",
  "changed_settings_test",
  "frame_stats_test",
  "audio_buffer_tuner_test",
  "audio_block_renderer_test",
  "xex_header_test",
  "fatx_package_name_test",
  "socket_option_test",
  "xnet_startup_test",
  "structured_jumps_test",
  "draw_export_tracker_test",
  "gpu_compat_perf_test",
  "xam_live_signin_test",
  "jit_frame_start_test"
)

if (Test-Path (Join-Path $TestDir "bench_tools_logic_test.cc")) {
  $PureTests += "bench_tools_logic_test"
}

$Passed = 0
foreach ($Name in $PureTests) {
  $Src = Join-Path $TestDir "$Name.cc"
  if (-not (Test-Path $Src)) { continue }
  $Exe = Join-Path $BuildDir "$Name.exe"
  & $Compiler @CommonFlags $Src -o $Exe
  if ($LASTEXITCODE -ne 0) {
    throw "Compile failed for $Name"
  }
  if ($Name -eq "pipeline_cache_file_test") {
    $Scratch = Join-Path $BuildDir "pipeline-cache-scratch"
    & $Exe $Scratch
  } else {
    & $Exe
  }
  if ($LASTEXITCODE -ne 0) {
    throw "Test failed: $Name"
  }
  $Passed++
}

# string_key_test links utf8.cc
$StringKeyExe = Join-Path $BuildDir "string_key_test.exe"
& $Compiler @CommonFlags (Join-Path $TestDir "string_key_test.cc") (Join-Path $XeniaSrc "xenia\base\utf8.cc") -o $StringKeyExe
if ($LASTEXITCODE -ne 0) { throw "Compile failed for string_key_test" }
& $StringKeyExe
if ($LASTEXITCODE -ne 0) { throw "Test failed: string_key_test" }
$Passed++

# Source-inspection tests (lote16_upstream_test, shader_translation_wait_test, hotfix_032_test, wave1_native_port_opts_test)
$Lote16Exe = Join-Path $BuildDir "lote16_upstream_test.exe"
& $Compiler @CommonFlags (Join-Path $TestDir "lote16_upstream_test.cc") (Join-Path $XeniaSrc "xenia\base\string.cc") (Join-Path $XeniaSrc "xenia\base\utf8.cc") -o $Lote16Exe
if ($LASTEXITCODE -ne 0) { throw "Compile failed for lote16_upstream_test" }
& $Lote16Exe (Join-Path $XeniaSrc "xenia\cpu\backend\a64")
if ($LASTEXITCODE -ne 0) { throw "Test failed: lote16_upstream_test" }
$Passed++

foreach ($Pair in @(
  @("shader_translation_wait_test", (Join-Path $XeniaSrc "xenia")),
  @("hotfix_032_test", $Cpp),
  @("wave1_native_port_opts_test", $Cpp),
  @("wave2_native_port_opts_test", $Cpp),
  @("wave3_jit_hle_logic_test", $Cpp),
  @("wave5_universal_perf_test", $Cpp),
  @("gpu_pipeline_async_test", $Cpp),
  @("gpu_zerocopy_upload_test", $Cpp),
  @("gpu_draw_cuts_test", $Cpp),
  @("wave6_cpu_kernel_edge_test", $Cpp),
  @("audio_adpf_logic_test", $Cpp),
  @("gpu_resolve_opts_test", $Cpp),
  @("gpu_submit_worker_test", $Cpp),
  @("gpu_pm4_ib_cache_test", $Cpp),
  @("wave6_onda4a_rt_quirks_test", $Cpp),
  @("wave6_onda4b_wx_a64_test", $Cpp),
  @("wave7_onda1a_gpu_p0_test", $Cpp),
  @("wave7_onda1b_cpu_wx_test", $Cpp),
  @("wave7_onda2a_cpu_xenios_test", $Cpp),
  @("wave7_onda2b_gpu_spirv_test", $Root),
  @("wave7_onda3a_vk_desc_rings_test", $Cpp),
  @("wave7_onda3b_mem_watch_tex_test", $Cpp),
  @("wave7_onda3c_ram_d24_arch_test", $Root),
  @("wave7_onda3d_content_disc_test", $Root),
  @("wave7_onda3e_pause_guard_test", $Root),
  @("wave7_onda3f_readback_fix_test", $Root),
  @("wave7_onda4a_gpu_mobile_test", $Cpp),
  @("wave7_onda4b_ram_pause_fix_test", $Root),
  @("wave7_onda4c_xsav_jni_contract_test", $Root),
  @("wave7_onda5b_engine_p2_test", $Cpp),
  @("fiber_crash_dladdr_test", $Cpp),
  @("gpu_float24_sample_rate_test", $Cpp),
  @("gpu_spirv_const_oob_test", $Cpp),
  @("gpu_tiling_band_merge_test", $Cpp),
  @("pixel8a_mali_g715_test", $XeniaSrc)
)) {
  $TName = $Pair[0]
  $TArg = $Pair[1]
  $TSrc = Join-Path $TestDir "$TName.cc"
  if (-not (Test-Path $TSrc)) { continue }
  $TExe = Join-Path $BuildDir "$TName.exe"
  & $Compiler @CommonFlags $TSrc -o $TExe
  if ($LASTEXITCODE -ne 0) { throw "Compile failed for $TName" }
  & $TExe $TArg
  if ($LASTEXITCODE -ne 0) { throw "Test failed: $TName" }
  $Passed++
}

# Wave 6 Onda 4C (VK_EXT_present_timing + late-swap + Android 16 Headroom VRS)
$Onda4cSrc = Join-Path $TestDir "wave6_onda4c_platform_test.cc"
if (Test-Path $Onda4cSrc) {
  $Onda4cExe = Join-Path $BuildDir "wave6_onda4c_platform_test.exe"
  $VulkanHeadersInc = Join-Path $Xenia "third_party\Vulkan-Headers\include"
  & $Compiler @CommonFlags "-I" $VulkanHeadersInc "-DXE_DISABLE_ANDROID_DLOPEN=1" $Onda4cSrc -o $Onda4cExe
  if ($LASTEXITCODE -ne 0) { throw "Compile failed for wave6_onda4c_platform_test" }
  & $Onda4cExe $Cpp
  if ($LASTEXITCODE -ne 0) { throw "Test failed: wave6_onda4c_platform_test" }
  $Passed++
}

# Wave 7 Onda 1C (Android 17 BTI linker-ns + VK_EXT_present_timing 6 risks + CVar parity)
$Onda1cSrc = Join-Path $TestDir "wave7_onda1c_platform_present_test.cc"
if (Test-Path $Onda1cSrc) {
  $Onda1cExe = Join-Path $BuildDir "wave7_onda1c_platform_present_test.exe"
  $VulkanHeadersInc = Join-Path $Xenia "third_party\Vulkan-Headers\include"
  & $Compiler @CommonFlags "-I" $VulkanHeadersInc "-DXE_DISABLE_ANDROID_DLOPEN=1" $Onda1cSrc -o $Onda1cExe
  if ($LASTEXITCODE -ne 0) { throw "Compile failed for wave7_onda1c_platform_present_test" }
  & $Onda1cExe $Root
  if ($LASTEXITCODE -ne 0) { throw "Test failed: wave7_onda1c_platform_present_test" }
  $Passed++
}

# Wave 7 Onda 2C (Clean-room present pre-rotation + Adreno detection + Android 15 platform hygiene)
$Onda2cSrc = Join-Path $TestDir "wave7_onda2c_platform_hygiene_test.cc"
if (Test-Path $Onda2cSrc) {
  $Onda2cExe = Join-Path $BuildDir "wave7_onda2c_platform_hygiene_test.exe"
  $VulkanHeadersInc = Join-Path $Xenia "third_party\Vulkan-Headers\include"
  & $Compiler @CommonFlags "-I" $VulkanHeadersInc "-DXE_DISABLE_ANDROID_DLOPEN=1" $Onda2cSrc -o $Onda2cExe
  if ($LASTEXITCODE -ne 0) { throw "Compile failed for wave7_onda2c_platform_hygiene_test" }
  Push-Location $Root
  try {
    & $Onda2cExe
    $Onda2cRc = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  if ($Onda2cRc -ne 0) { throw "Test failed: wave7_onda2c_platform_hygiene_test" }
  $Passed++
}

# RC 0.5.0 root fix: XmaContextNew concurrency/atomics/parser & GuestScheduler XMA fiber fairness (#66/#167/COD).
foreach ($XmaSchedName in @("xma_context_concurrency_test", "guest_scheduler_fairness_xma_test")) {
  $XmaSchedSrc = Join-Path $TestDir "$XmaSchedName.cc"
  if (Test-Path $XmaSchedSrc) {
    $XmaSchedExe = Join-Path $BuildDir "$XmaSchedName.exe"
    & $Compiler @CommonFlags "-pthread" $XmaSchedSrc -o $XmaSchedExe
    if ($LASTEXITCODE -ne 0) { throw "Compile failed for $XmaSchedName" }
    & $XmaSchedExe $Cpp
    if ($LASTEXITCODE -ne 0) { throw "Test failed: $XmaSchedName" }
    $Passed++
  }
}

# XSAV v2/v3 logic & adversarial tests (links lz4.c + byte_stream.cc + xxhash header-only)
foreach ($XsavName in @("xsav_v2_logic_test", "xsav_v2_adversarial_test")) {
  $XsavSrc = Join-Path $TestDir "$XsavName.cc"
  if (Test-Path $XsavSrc) {
    $XsavExe = Join-Path $BuildDir "$XsavName.exe"
    & $Compiler @CommonFlags "-pthread" `
      $XsavSrc `
      (Join-Path $XeniaSrc "xenia\base\byte_stream.cc") `
      (Join-Path $Xenia "third_party\lz4\lz4.c") `
      -o $XsavExe
    if ($LASTEXITCODE -ne 0) { throw "Compile failed for $XsavName" }
    & $XsavExe $Cpp
    if ($LASTEXITCODE -ne 0) { throw "Test failed: $XsavName" }
    $Passed++
  }
}

Write-Output "test-native-logic.ps1: PASS ($Passed suite(s) passed on Windows host via $Compiler)"
