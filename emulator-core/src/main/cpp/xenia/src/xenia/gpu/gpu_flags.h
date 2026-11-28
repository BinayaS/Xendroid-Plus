/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_GPU_FLAGS_H_
#define XENIA_GPU_GPU_FLAGS_H_
#include "xenia/base/cvar.h"

DECLARE_path(trace_gpu_prefix);
DECLARE_bool(trace_gpu_stream);

DECLARE_path(dump_shaders);

DECLARE_bool(guest_display_refresh_cap);

DECLARE_bool(wait_reg_mem_backoff);
DECLARE_int32(wait_reg_mem_backoff_max_us);

DECLARE_uint32(framerate_limit);

void SetGuestDisplayRefreshCap(bool value);
void SetFramerateLimit(uint32_t value);

DECLARE_bool(gpu_allow_invalid_fetch_constants);

DECLARE_bool(shared_memory_zero_copy);

DECLARE_bool(memexport_await_fences);
DECLARE_bool(memexport_await_pixel_exports);
DECLARE_bool(memexport_await_vertex_exports);

DECLARE_bool(non_seamless_cube_map);

DECLARE_bool(half_pixel_offset);

DECLARE_string(occlusion_query);

DECLARE_int32(occlusion_query_fake_lower_threshold);

DECLARE_int32(occlusion_query_fake_upper_threshold);

DECLARE_bool(occlusion_query_log);

DECLARE_bool(occlusion_query_viz);

DECLARE_int32(occlusion_query_querybatch_range);

DECLARE_double(occlusion_query_saturation);

// Returns the guest vblank rate in Hz (50 for PAL, 60 for NTSC).
// Based on use_50Hz_mode cvar.
uint32_t GetGuestVblankRateHz();

DECLARE_int32(anisotropic_override);
DECLARE_int32(gpu_texture_lod_bias);

DECLARE_bool(disassemble_pm4);

DECLARE_bool(gpu_debug_markers);

// Returns true if GPU debug markers should be enabled.
// Checks the CVAR and also detects if RenderDoc is attached.
// Result is cached after first call for efficiency.
bool IsGpuDebugMarkersEnabled();

DECLARE_string(render_target_path);

DECLARE_bool(no_discard_stencil_in_transfer_pipelines);

DECLARE_bool(submit_on_primary_buffer_end);

DECLARE_bool(async_shader_compilation);
DECLARE_bool(async_shader_vs_interpreter);
DECLARE_bool(async_shader_vs_interpreter_debug_color);
DECLARE_bool(async_shader_skip_draws);

DECLARE_bool(shader_profiling);

DECLARE_bool(readback_resolve_half_pixel_offset);
DECLARE_bool(readback_resolve_sync);

DECLARE_bool(gpu_3d_to_2d_texture);

DECLARE_bool(use_fuzzy_alpha_epsilon);

DECLARE_bool(texture_gradient_exp_bias);

DECLARE_bool(alu_round_toward_zero);
DECLARE_bool(spirv_rtz_software_emulation);
DECLARE_bool(vulkan_spirv_structured_forward_cf);
DECLARE_bool(vulkan_clamp_7e3_render_targets);
DECLARE_bool(vulkan_cache_constant_descriptor_sets);
DECLARE_bool(vulkan_rasterizer_discard_minimal_pass);
DECLARE_bool(vulkan_skip_aniso_without_mipmaps);
DECLARE_bool(vulkan_skip_unobservable_draws);
DECLARE_uint32(vulkan_max_render_passes_per_submission);
DECLARE_uint32(vulkan_texture_cache_budget_mb);

DECLARE_bool(texture_point_snap);

DECLARE_bool(force_depth_clamp);

DECLARE_bool(spirv_texture_iscale_specialization);

DECLARE_bool(vulkan_fable2_float24_depth);

DECLARE_bool(vulkan_shared_memory_bda);

#define XE_GPU_FINE_GRAINED_DRAW_SCOPES 1

#endif  // XENIA_GPU_GPU_FLAGS_H_
