#version 450
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require

#define XE_CAS_RESAMPLE 1
#define XE_GUEST_OUTPUT_DITHER 1
#include "guest_output_ffx_cas_fp16_common.glsli"
